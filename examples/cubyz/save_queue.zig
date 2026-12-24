//! examples/cubyz/save_queue.zig - the way of the worlds into the browser's storage: one change after the other, and
//! no save over another that this page knows nothing of.
//!
//! A browser takes its time to write a file, and of two at once the older might be the last. The same page may also be
//! open twice, with one world in both. So a save first looks at what lies under its name. What this page has neither
//! read nor written there was saved by somebody else: it stays, and the world goes on under another name.
//!
//! `ClientApp` (`cubyz.zig`) holds the one queue, hands its orders to the browser, and brings back what became of them.
//! A desktop writes a file at once, and needs no queue.
//!
//! Part of the Cubyz example, licensed under GNU GPLv3 (see `examples/cubyz/LICENSE`).

const std = @import("std");
const world_list = @import("world_list.zig");

const Allocator = std.mem.Allocator;
const ArenaAllocator = std.heap.ArenaAllocator;
const ArrayList = std.ArrayList;
const eql = std.mem.eql;
const expect = std.testing.expect;
const expectEqual = std.testing.expectEqual;
const expectEqualSlices = std.testing.expectEqualSlices;
const expectEqualStrings = std.testing.expectEqualStrings;
const testing_allocator = std.testing.allocator;
const savePath = world_list.savePath;

/// What the browser is to do with the file under a path.
pub const Order = struct {
    what: enum { read, write, remove },
    path: []const u8,
    /// What to write there.
    save: []const u8 = "",
};

/// What became of an order.
pub const Outcome = enum { done, nothing_there, failed };

/// What the player may want to hear of.
pub const News = struct {
    what: enum { kept, not_kept, renamed },
    /// The world's row in the list.
    row: usize,
    /// Nobody had asked for that save.
    is_quiet: bool,
};

/// A save to be written, or one to be taken away.
const Change = struct {
    name_buf: [world_list.longest_name]u8 = @splat(0),
    name_len: usize = 0,
    /// The packed world, which belongs to the queue, or null to take away what is there.
    save: ?[]u8 = null,
    is_quiet: bool = true,

    fn name(change: *const Change) []const u8 {
        return change.name_buf[0..change.name_len];
    }

    fn setName(change: *Change, new_name: []const u8) void {
        change.name_len = @min(new_name.len, change.name_buf.len);
        @memcpy(change.name_buf[0..change.name_len], new_name[0..change.name_len]);
    }
};

pub const SaveQueue = struct {
    allocator: Allocator,
    /// In the order in which they are made. The two flags tell how far the first of them is.
    changes: ArrayList(Change) = .empty,
    /// The browser is at work on it.
    is_ordered: bool = false,
    /// It may be written over what lies there.
    is_place_free: bool = false,

    pub fn init(allocator: Allocator) SaveQueue {
        return .{ .allocator = allocator };
    }

    pub fn deinit(queue: *SaveQueue) void {
        for (queue.changes.items) |change| {
            queue.allocator.free(change.save orelse &.{});
        }
        queue.changes.deinit(queue.allocator);
    }

    /// Whether the browser has done all that it was to do.
    pub fn isEmpty(queue: *const SaveQueue) bool {
        return queue.changes.items.len == 0;
    }

    /// The save of a world that the browser has not been told of yet.
    fn waitingSave(queue: *SaveQueue, world_name: []const u8) ?*Change {
        const waiting: []Change = queue.changes.items[@intFromBool(queue.is_ordered)..];
        return for (waiting) |*change| {
            if (change.save != null and eql(u8, change.name(), world_name)) {
                break change;
            }
        } else null;
    }

    /// Has the browser keep `save`, of which the queue takes a copy, as the world of that name. `is_quiet` where nobody
    /// has asked for it. Of several that wait, only the last is written.
    pub fn keep(
        queue: *SaveQueue,
        world_name: []const u8,
        save: []const u8,
        is_quiet: bool,
    ) Allocator.Error!void {
        const copy: []u8 = try queue.allocator.dupe(u8, save);
        if (queue.waitingSave(world_name)) |older| {
            queue.allocator.free(older.save.?);
            older.save = copy;
            older.is_quiet = older.is_quiet and is_quiet;
            return;
        }
        errdefer queue.allocator.free(copy);
        var change: Change = .{ .save = copy, .is_quiet = is_quiet };
        change.setName(world_name);
        try queue.changes.append(queue.allocator, change);
    }

    /// Has the browser take away what it keeps of the world of that name. The world has left the list by then, so
    /// `takeOutcome` drops the saves of it that still wait.
    pub fn remove(queue: *SaveQueue, world_name: []const u8) Allocator.Error!void {
        var change: Change = .{};
        change.setName(world_name);
        try queue.changes.append(queue.allocator, change);
    }

    /// What the browser is to do next, or null where nothing is left to do. What becomes of it goes to `takeOutcome`,
    /// before the next order.
    pub fn nextOrder(queue: *SaveQueue, path_room: *[world_list.longest_path]u8) ?Order {
        if (queue.isEmpty()) {
            return null;
        }
        queue.is_ordered = true;
        const change: *const Change = &queue.changes.items[0];
        const path: []const u8 = savePath(change.name(), path_room);
        const save: []const u8 = change.save orelse return .{ .what = .remove, .path = path };
        return .{ .what = if (queue.is_place_free) .write else .read, .path = path, .save = save };
    }

    /// Goes on after the last order. `found` is what was read. Returns what there is to tell the player.
    pub fn takeOutcome(
        queue: *SaveQueue,
        worlds: *world_list.WorldList,
        outcome: Outcome,
        found: []const u8,
    ) ?News {
        queue.is_ordered = false;
        const first: *const Change = &queue.changes.items[0];
        const has_only_looked: bool = first.save != null and !queue.is_place_free;
        // A world that was deleted in the meantime has no row any more, and nothing is written of it.
        const row: ?usize = worlds.find(first.name());
        if (has_only_looked and outcome != .failed and row != null) {
            const world: *world_list.WorldSummary = worlds.at(row).?;
            queue.is_place_free = outcome == .nothing_there or world.knowsSave(found);
            if (queue.is_place_free) {
                return null;
            }
            const taken: world_list.WorldSummary = world.*;
            worlds.makeWay(row.?);
            for (queue.changes.items) |*change| {
                if (change.save != null and eql(u8, change.name(), taken.nameSlice())) {
                    change.setName(world.nameSlice());
                }
            }
            return .{ .what = .renamed, .row = row.?, .is_quiet = false };
        }

        queue.is_place_free = false;
        const change: Change = queue.changes.orderedRemove(0);
        const save: []u8 = change.save orelse return null;
        defer queue.allocator.free(save);
        const world: *world_list.WorldSummary = worlds.at(row) orelse return null;
        // Where the browser has only looked, that has failed, or it would have gone on above.
        const is_kept: bool = outcome == .done;
        if (is_kept) {
            world.noteSave(save);
        }
        return .{ .what = if (is_kept) .kept else .not_kept, .row = row.?, .is_quiet = change.is_quiet };
    }
};

/// A browser with its storage, for the tests. It keeps what it is given, in the order in which it is given.
const TestBrowser = struct {
    allocator: Allocator,
    paths: ArrayList([]const u8) = .empty,
    saves: ArrayList([]const u8) = .empty,
    /// How often it has written a file.
    writes: usize = 0,
    /// It neither reads nor writes any more.
    is_broken: bool = false,

    fn find(browser: *const TestBrowser, path: []const u8) ?usize {
        return for (browser.paths.items, 0..) |known, file| {
            if (eql(u8, known, path)) {
                break file;
            }
        } else null;
    }

    fn put(browser: *TestBrowser, path: []const u8, save: []const u8) !void {
        const copy: []const u8 = try browser.allocator.dupe(u8, save);
        if (browser.find(path)) |file| {
            browser.saves.items[file] = copy;
            return;
        }
        try browser.paths.append(browser.allocator, try browser.allocator.dupe(u8, path));
        try browser.saves.append(browser.allocator, copy);
    }

    /// What it keeps under that name, or "nothing".
    fn kept(browser: *const TestBrowser, world_name: []const u8) []const u8 {
        var room: [world_list.longest_path]u8 = undefined;
        const file: usize = browser.find(savePath(world_name, &room)) orelse return "nothing";
        return browser.saves.items[file];
    }

    /// Does the next thing that the queue wants of it, and returns whether there was one.
    fn work(
        browser: *TestBrowser,
        queue: *SaveQueue,
        worlds: *world_list.WorldList,
        out_news: *ArrayList(News),
    ) !bool {
        var room: [world_list.longest_path]u8 = undefined;
        const order: Order = queue.nextOrder(&room) orelse return false;
        const file: ?usize = browser.find(order.path);
        var outcome: Outcome = if (browser.is_broken) .failed else .done;
        var found: []const u8 = "";
        if (!browser.is_broken) {
            switch (order.what) {
                .read => if (file) |there| {
                    found = browser.saves.items[there];
                } else {
                    outcome = .nothing_there;
                },
                .write => {
                    try browser.put(order.path, order.save);
                    browser.writes += 1;
                },
                .remove => if (file) |there| {
                    _ = browser.paths.orderedRemove(there);
                    _ = browser.saves.orderedRemove(there);
                },
            }
        }
        if (queue.takeOutcome(worlds, outcome, found)) |news| {
            try out_news.append(browser.allocator, news);
        }
        return true;
    }

    fn workUntilDone(
        browser: *TestBrowser,
        queue: *SaveQueue,
        worlds: *world_list.WorldList,
        out_news: *ArrayList(News),
    ) !void {
        // No test has that much to do: a queue with more goes round in a circle.
        for (0..100) |_| {
            if (!try browser.work(queue, worlds, out_news)) {
                return;
            }
        }
        return error.TestNeverEnds;
    }
};

test "a world is written over its own save, and the player hears only of what was asked for" {
    var arena: ArenaAllocator = .init(testing_allocator);
    defer arena.deinit();
    var browser: TestBrowser = .{ .allocator = arena.allocator() };
    var worlds: world_list.WorldList = .{};
    _ = worlds.add(.fromName("Camp", 1, .survival));
    var queue: SaveQueue = .init(testing_allocator);
    defer queue.deinit();
    var news: ArrayList(News) = .empty;

    try queue.keep("Camp", "a tent", false);
    try browser.workUntilDone(&queue, &worlds, &news);
    try expectEqualStrings("a tent", browser.kept("Camp"));
    try expect(worlds.at(0).?.is_saved);
    try queue.keep("Camp", "a tent and a fire", true);
    try browser.workUntilDone(&queue, &worlds, &news);
    try expectEqualStrings("a tent and a fire", browser.kept("Camp"));
    try expectEqualSlices(News, &.{
        .{ .what = .kept, .row = 0, .is_quiet = false },
        .{ .what = .kept, .row = 0, .is_quiet = true },
    }, news.items);
    try expectEqual(@as(usize, 1), worlds.count);
}

test "what somebody else has saved stays, and the world goes on under another name" {
    var arena: ArenaAllocator = .init(testing_allocator);
    defer arena.deinit();
    var browser: TestBrowser = .{ .allocator = arena.allocator() };
    var worlds: world_list.WorldList = .{};
    _ = worlds.add(.fromName("Meadow", 1, .survival));
    _ = worlds.add(.fromName("Camp", 2, .creative));
    var queue: SaveQueue = .init(testing_allocator);
    defer queue.deinit();
    var news: ArrayList(News) = .empty;

    // This page has opened the world as it was, and another page has gone on with it.
    worlds.at(1).?.noteSave("a tent");
    try browser.put("worlds/Camp.cubyzsave", "a tent and a cabin");
    // Not in the list of this page, for it was saved after the page had begun.
    try browser.put("worlds/Camp 2.cubyzsave", "a boat");
    // That the place of the first world is free says nothing of the second.
    try queue.keep("Meadow", "a flower", true);
    try browser.workUntilDone(&queue, &worlds, &news);
    try queue.keep("Camp", "a tent and a fire", true);
    // The browser looks at what is there, while the player asks for a save too.
    try expect(try browser.work(&queue, &worlds, &news));
    try queue.keep("Camp 2", "a tent and two fires", false);
    try browser.workUntilDone(&queue, &worlds, &news);

    try expectEqualStrings("a tent and a cabin", browser.kept("Camp"));
    try expectEqualStrings("a boat", browser.kept("Camp 2"));
    const own: *const world_list.WorldSummary = worlds.at(1).?;
    try expectEqualStrings("Camp 2 2", own.nameSlice());
    try expectEqualStrings("a tent and two fires", browser.kept("Camp 2 2"));
    try expectEqual(@as(usize, 4), browser.paths.items.len);
    try expect(own.is_saved and own.gamemode == .creative and own.seed == 2);
    // The other two are in the list as well now.
    try expect(worlds.at(worlds.find("Camp")).?.is_saved and worlds.at(worlds.find("Camp 2")).?.is_saved);
    try expectEqualSlices(News, &.{
        .{ .what = .kept, .row = 0, .is_quiet = true },
        .{ .what = .renamed, .row = 1, .is_quiet = false },
        .{ .what = .renamed, .row = 1, .is_quiet = false },
        .{ .what = .kept, .row = 1, .is_quiet = false },
    }, news.items);
}

test "of the saves that wait only the last is written, and a world that is deleted stays deleted" {
    var arena: ArenaAllocator = .init(testing_allocator);
    defer arena.deinit();
    var browser: TestBrowser = .{ .allocator = arena.allocator() };
    var worlds: world_list.WorldList = .{};
    _ = worlds.add(.fromName("Camp", 1, .survival));
    _ = worlds.add(.fromName("Meadow", 2, .survival));
    var queue: SaveQueue = .init(testing_allocator);
    defer queue.deinit();
    var news: ArrayList(News) = .empty;
    var room: [world_list.longest_path]u8 = undefined;

    try queue.keep("Camp", "one", true);
    try expect(try browser.work(&queue, &worlds, &news));
    // The browser is at work on the first of these, so it is too late to change it.
    try expectEqualStrings("one", queue.nextOrder(&room).?.save);
    try queue.keep("Camp", "two", false);
    try queue.keep("Meadow", "a flower", true);
    try queue.keep("Camp", "three", true);
    try browser.put("worlds/Camp.cubyzsave", "one");
    try expectEqual(News{ .what = .kept, .row = 0, .is_quiet = true }, queue.takeOutcome(&worlds, .done, "").?);
    try browser.workUntilDone(&queue, &worlds, &news);
    try expectEqualStrings("three", browser.kept("Camp"));
    try expectEqualStrings("a flower", browser.kept("Meadow"));
    try expectEqual(@as(usize, 2), browser.writes);
    // The player had asked for one of those two, and hears that it went well.
    try expectEqual(News{ .what = .kept, .row = 0, .is_quiet = false }, news.items[0]);

    // One save is under way and one waits, when the world is deleted, and a new one gets its name.
    try queue.keep("Camp", "four", true);
    try expect(try browser.work(&queue, &worlds, &news));
    _ = queue.nextOrder(&room);
    try queue.keep("Camp", "five", true);
    worlds.remove(0);
    try queue.remove("Camp");
    const news_before: usize = news.items.len;
    try expectEqual(@as(?News, null), queue.takeOutcome(&worlds, .done, ""));
    try browser.workUntilDone(&queue, &worlds, &news);
    try expectEqualStrings("nothing", browser.kept("Camp"));
    try expectEqual(news_before, news.items.len);

    try queue.remove("Camp");
    _ = worlds.add(.fromName("Camp", 3, .survival));
    try queue.keep("Camp", "a new tent", false);
    try browser.put("worlds/Camp.cubyzsave", "five");
    try browser.workUntilDone(&queue, &worlds, &news);
    try expectEqualStrings("a new tent", browser.kept("Camp"));
}

test "a browser that keeps nothing is told of, and does not hold up the rest" {
    var arena: ArenaAllocator = .init(testing_allocator);
    defer arena.deinit();
    var browser: TestBrowser = .{ .allocator = arena.allocator(), .is_broken = true };
    var worlds: world_list.WorldList = .{};
    _ = worlds.add(.fromName("Camp", 1, .survival));
    _ = worlds.add(.fromName("Meadow", 2, .survival));
    var queue: SaveQueue = .init(testing_allocator);
    defer queue.deinit();
    var news: ArrayList(News) = .empty;

    try queue.keep("Camp", "a tent", true);
    try queue.keep("Meadow", "a flower", false);
    try expect(try browser.work(&queue, &worlds, &news));
    browser.is_broken = false;
    // It can look, but not write.
    try expect(try browser.work(&queue, &worlds, &news));
    browser.is_broken = true;
    try browser.workUntilDone(&queue, &worlds, &news);
    try expectEqualSlices(News, &.{
        .{ .what = .not_kept, .row = 0, .is_quiet = true },
        .{ .what = .not_kept, .row = 1, .is_quiet = false },
    }, news.items);
    try expect(!worlds.at(0).?.is_saved and !worlds.at(1).?.is_saved);
    try expect(queue.isEmpty());
    // What is still in the queue at the end is given back.
    try queue.keep("Camp", "a tent", true);
}
