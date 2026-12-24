//! examples/cubyz/world_list.zig - the worlds one can play: the rows of "Singleplayer Worlds", the name under which
//! each is saved, and which of them have been saved.
//!
//! `ClientApp` (`cubyz.zig`) opens the worlds and saves them, in the browser's storage or among the program's files,
//! and `game_ui.zig` shows the rows. Neither of them runs in the tests, so what can go wrong with names is kept here.
//!
//! Part of the Cubyz example, licensed under GNU GPLv3 (see `examples/cubyz/LICENSE`).

const std = @import("std");
const world_sim = @import("world_sim.zig");

const Crc32 = std.hash.Crc32;
const bufPrint = std.fmt.bufPrint;
const endsWith = std.mem.endsWith;
const eqlIgnoreCase = std.ascii.eqlIgnoreCase;
const expect = std.testing.expect;
const expectEqual = std.testing.expectEqual;
const expectEqualStrings = std.testing.expectEqualStrings;
const splitScalar = std.mem.splitScalar;
const startsWith = std.mem.startsWith;
const trim = std.mem.trim;

/// The longest name of a world, in bytes.
pub const longest_name: usize = 48;
/// Where a device keeps the saves.
pub const folder: []const u8 = "worlds/";
/// How the name of a save ends.
pub const ending: []const u8 = ".cubyzsave";
/// The longest path of a save, in bytes.
pub const longest_path: usize = folder.len + longest_name + ending.len;
const most_worlds: usize = 16;
/// The room for the paths of all saves, one a line, in bytes.
pub const longest_listing: usize = most_worlds * (longest_path + 1);

/// Where a device keeps the save of the world of that name.
pub fn savePath(world_name: []const u8, room: *[longest_path]u8) []const u8 {
    const name: []const u8 = world_name[0..@min(world_name.len, longest_name)];
    return bufPrint(room, "{s}{s}{s}", .{ folder, name, ending }) catch (folder ++ "world" ++ ending);
}

/// One world of the list. It lies in the list itself, so nothing is allocated for it.
pub const WorldSummary = struct {
    name_buf: [longest_name]u8 = @splat(0),
    name_len: usize = 0,
    seed: u64 = 0x5A17_C0B12,
    gamemode: world_sim.Gamemode = .survival,
    /// Whether this device keeps what was done in it.
    is_saved: bool = false,
    /// Only its save was found, under this name. The seed and the mode are in the save, and known once it was opened.
    is_only_a_name: bool = false,
    /// The checksum of its save, as this program last read or wrote it. Any other save is somebody else's.
    save_mark: ?u32 = null,

    fn setName(world: *WorldSummary, name: []const u8) void {
        world.name_len = @min(name.len, longest_name);
        @memcpy(world.name_buf[0..world.name_len], name[0..world.name_len]);
    }

    /// A world of that name, or of its first 48 bytes.
    pub fn fromName(
        name: []const u8,
        seed: u64,
        gamemode: world_sim.Gamemode,
    ) WorldSummary {
        var world: WorldSummary = .{ .seed = seed, .gamemode = gamemode };
        world.setName(name);
        return world;
    }

    pub fn nameSlice(world: *const WorldSummary) []const u8 {
        return world.name_buf[0..world.name_len];
    }

    /// Remembers what was just read or written as the save of the world.
    pub fn noteSave(world: *WorldSummary, save: []const u8) void {
        world.save_mark = Crc32.hash(save);
        world.is_saved = true;
    }

    /// Whether this program was the last to write that save, or has read it.
    pub fn knowsSave(world: *const WorldSummary, save: []const u8) bool {
        return world.save_mark == Crc32.hash(save);
    }
};

pub const WorldList = struct {
    rows: [most_worlds]WorldSummary = undefined,
    count: usize = 0,

    pub fn all(list: *const WorldList) []const WorldSummary {
        return list.rows[0..list.count];
    }

    /// The world in a row, if there is one.
    pub fn at(list: *WorldList, row: ?usize) ?*WorldSummary {
        const wanted: usize = row orelse return null;
        return if (wanted < list.count) &list.rows[wanted] else null;
    }

    /// The row of the world of that name. Capitals make no difference, for to Windows they make none in the name of a
    /// file either.
    pub fn find(list: *const WorldList, name: []const u8) ?usize {
        return for (list.all(), 0..) |*world, row| {
            if (eqlIgnoreCase(world.nameSlice(), name)) {
                break row;
            }
        } else null;
    }

    /// Puts a world at the end of the list and returns its row, or null where the list is full.
    pub fn add(list: *WorldList, world: WorldSummary) ?usize {
        if (list.count == most_worlds) {
            return null;
        }
        list.rows[list.count] = world;
        list.count += 1;
        return list.count - 1;
    }

    /// Takes a world out of the list. Those below it move up.
    pub fn remove(list: *WorldList, row: usize) void {
        if (row >= list.count) {
            return;
        }
        for (row + 1..list.count) |below| {
            list.rows[below - 1] = list.rows[below];
        }
        list.count -= 1;
    }

    /// The name for a new world: `wanted`, with a number behind it if the list has a world of that name. A world is
    /// saved under its name, so two of the same name would overwrite each other.
    pub fn freeName(
        list: *const WorldList,
        wanted: []const u8,
        room: *[longest_name]u8,
    ) []const u8 {
        var number: usize = 1;
        while (true) : (number += 1) {
            var tail_room: [24]u8 = undefined;
            const tail: []const u8 = if (number == 1) "" else bufPrint(&tail_room, " {d}", .{number}) catch "";
            const stem: []const u8 = wanted[0..@min(wanted.len, longest_name - tail.len)];
            const name: []const u8 = bufPrint(room, "{s}{s}", .{ stem, tail }) catch stem;
            if (list.find(name) == null) {
                return name;
            }
        }
    }

    /// Takes in what a device has saved, by the paths of the saves, one a line: marks the worlds of the list that are
    /// among them, and puts the others at its end, as long as there is room.
    pub fn takeIn(list: *WorldList, listing: []const u8) void {
        var lines = splitScalar(u8, listing, '\n');
        while (lines.next()) |line| {
            const path: []const u8 = trim(u8, line, " \t\r");
            const is_save: bool = startsWith(u8, path, folder) and endsWith(u8, path, ending);
            if (!is_save or path.len <= folder.len + ending.len or path.len > longest_path) {
                continue;
            }
            const name: []const u8 = path[folder.len .. path.len - ending.len];
            if (list.find(name)) |row| {
                list.rows[row].is_saved = true;
                continue;
            }
            var world: WorldSummary = .fromName(name, 0, .survival);
            world.is_saved = true;
            world.is_only_a_name = true;
            _ = list.add(world);
        }
    }

    /// Leaves the name of a world to a save that somebody else has put there, and gives the world another. The other's
    /// save gets a row of its own, if there is room.
    pub fn makeWay(list: *WorldList, row: usize) void {
        const world: *WorldSummary = list.at(row) orelse return;
        var path_room: [longest_path]u8 = undefined;
        const path: []const u8 = savePath(world.nameSlice(), &path_room);
        var name_room: [longest_name]u8 = undefined;
        world.setName(list.freeName(world.nameSlice(), &name_room));
        world.is_saved = false;
        world.save_mark = null;
        list.takeIn(path);
    }

    /// The paths of all saves, one a line, as `takeIn` reads them: for a device that cannot tell what it keeps.
    pub fn savedPaths(list: *const WorldList, room: *[longest_listing]u8) []const u8 {
        var length: usize = 0;
        for (list.all()) |*world| {
            if (world.is_saved) {
                var path_room: [longest_path]u8 = undefined;
                const path: []const u8 = savePath(world.nameSlice(), &path_room);
                const line: []const u8 = bufPrint(room[length..], "{s}\n", .{path}) catch break;
                length += line.len;
            }
        }
        return room[0..length];
    }
};

/// A list of worlds that were never saved, for the tests.
fn listOf(names: []const []const u8) WorldList {
    var list: WorldList = .{};
    for (names, 0..) |name, seed| {
        _ = list.add(.fromName(name, seed, .survival));
    }
    return list;
}

test "a new world gets a name that no other has" {
    const long: []const u8 = "A valley with a very long name indeed, 48 bytes.";
    const list: WorldList = listOf(&.{ "New Frontier", "New Frontier 2", long });
    var room: [longest_name]u8 = undefined;
    try expectEqualStrings("Camp", list.freeName("Camp", &room));
    try expectEqualStrings("New Frontier 3", list.freeName("New Frontier", &room));
    // Windows would write the one over the other.
    try expectEqualStrings("new frontier 3", list.freeName("new frontier", &room));
    try expectEqualStrings(long[0..46] ++ " 2", list.freeName(long, &room));
}

test "what a device has saved is in the list when the game starts again, each world once" {
    var before: WorldList = listOf(&.{ "Emerald Valley", "Creative Citadel", "Camp", "A/b.cubyzsave" });
    for ([_]usize{ 0, 2, 3 }) |row| {
        before.at(row).?.is_saved = true;
    }
    var room: [longest_listing]u8 = undefined;
    const listing: []const u8 = before.savedPaths(&room);

    var after: WorldList = listOf(&.{ "Emerald Valley", "Creative Citadel" });
    after.takeIn(listing);
    try expectEqual(@as(usize, 4), after.count);
    after.takeIn(listing);
    // Other files that lie there, and lines that are none.
    after.takeIn("worlds/.cubyzsave\nworlds/notes of the day.txt\n\nCamp by the lake.cubyzsave\nworlds/");
    try expectEqual(@as(usize, 4), after.count);
    for (before.all(), after.all(), 0..) |*was, *is, row| {
        try expectEqualStrings(was.nameSlice(), is.nameSlice());
        try expectEqual(was.is_saved, is.is_saved);
        // Of the first two, the game knows more than the name.
        try expectEqual(row >= 2, is.is_only_a_name);
    }
}

test "a list that is full takes nothing more in, and has room for the paths of all its worlds" {
    var list: WorldList = .{};
    for (0..most_worlds) |number| {
        var name: [longest_name]u8 = @splat('x');
        name[0] = @intCast('a' + number);
        _ = list.add(.fromName(&name, number, .survival));
        list.at(number).?.is_saved = true;
    }
    try expectEqual(@as(?usize, null), list.add(.fromName("One more", 1, .survival)));
    list.takeIn("worlds/One more.cubyzsave");
    try expectEqual(most_worlds, list.count);
    try expectEqual(@as(?usize, null), list.find("One more"));
    var room: [longest_listing]u8 = undefined;
    try expectEqual(longest_listing, list.savedPaths(&room).len);
}

test "a world that makes way for another's save keeps its row and what is known of it" {
    var list: WorldList = listOf(&.{ "Meadow", "Camp", "Camp 2" });
    const camp: *WorldSummary = list.at(1).?;
    try expect(!camp.knowsSave("a tent"));
    camp.noteSave("a tent");
    try expect(camp.knowsSave("a tent") and !camp.knowsSave("a tent and a cabin"));
    camp.gamemode = .creative;
    list.makeWay(1);
    list.makeWay(7);
    try expectEqualStrings("Camp 3", camp.nameSlice());
    try expect(!camp.is_saved and !camp.knowsSave("a tent") and camp.gamemode == .creative);
    try expectEqual(@as(u64, 1), camp.seed);
    try expectEqual(@as(usize, 4), list.count);
    const others: *const WorldSummary = list.at(3).?;
    try expectEqualStrings("Camp", others.nameSlice());
    try expect(others.is_saved and others.is_only_a_name and !others.knowsSave("a tent"));
}

test "a world that is deleted leaves the others in their order" {
    var list: WorldList = listOf(&.{ "a", "b", "c", "d" });
    list.remove(1);
    list.remove(7);
    try expectEqual(@as(usize, 3), list.count);
    for ([_][]const u8{ "a", "c", "d" }, [_]u64{ 0, 2, 3 }, 0..) |name, seed, row| {
        try expectEqualStrings(name, list.at(row).?.nameSlice());
        try expectEqual(seed, list.at(row).?.seed);
    }
    list.remove(2);
    try expect(list.at(2) == null and list.at(null) == null);
}
