//! examples/cubyz/saved_player.zig - what a saved game keeps of its player: the place, the look, the pack, the signs.
//!
//! A save holds the land in regions (`world_sim.zig`), the camp in `backcountry.bin`, and this in `player.bin`.
//! `ClientApp` (`cubyz.zig`) writes it with "Save World", and reads it before the world opens again. Items go by their
//! names, for their numbers change whenever a new one is registered.
//!
//! Part of the Cubyz example, licensed under GNU GPLv3 (see `examples/cubyz/LICENSE`).

const std = @import("std");
const zm = @import("zm");
const _f64 = zm._f64;
const isFinite = zm.isFinite;
const inf = zm.inf;
const nan = zm.nan;
const items = @import("items.zig");
const voxel = @import("voxel.zig");
const world_sim = @import("world_sim.zig");

const Allocator = std.mem.Allocator;
const ArrayList = std.ArrayList;
const Crc32 = std.hash.Crc32;
const eql = std.mem.eql;
const expect = std.testing.expect;
const expectEqual = std.testing.expectEqual;
const expectEqualStrings = std.testing.expectEqualStrings;
const expectError = std.testing.expectError;
const fromInt = std.enums.fromInt;
const readInt = std.mem.readInt;
const testing_allocator = std.testing.allocator;
const writeInt = std.mem.writeInt;

/// Its name among the files of a save.
pub const file_name: []const u8 = "player.bin";

const magic: [4]u8 = .{ 'O', 'F', 'T', 'P' };
const version: u32 = 1;
/// The magic, the version and the checksum of all that follows.
const header_bytes: usize = 12;
/// No pack has more slots.
const most_slots: usize = 64;
/// Nobody is farther from the middle of the world, in meters: a save may come from anybody.
const farthest_m: f64 = _f64(world_sim.Edit.farthest) / voxel.blocks_per_m;

pub const SavedPlayer = struct {
    gamemode: world_sim.Gamemode,
    /// The middle of the body, in meters.
    position: [3]f64,
    look_yaw: f32,
    look_pitch: f32,
    is_flying: bool,
    /// The slot of the pack that is in hand.
    slot_in_hand: u8,
};

pub const DecodeError = Allocator.Error || error{InvalidSavedPlayer};

const SlotKind = enum(u8) { empty = 0, item = 1, tool = 2 };

/// The bytes of a save as they come together.
const Writing = struct {
    gpa: Allocator,
    bytes: ArrayList(u8) = .empty,

    fn int(self: *Writing, comptime T: type, value: T) Allocator.Error!void {
        var bytes: [@sizeOf(T)]u8 = undefined;
        writeInt(T, &bytes, value, .little);
        try self.bytes.appendSlice(self.gpa, &bytes);
    }

    /// At most 255 bytes of it.
    fn text(self: *Writing, words: []const u8) Allocator.Error!void {
        const kept: []const u8 = words[0..@min(words.len, 255)];
        try self.int(u8, @intCast(kept.len));
        try self.bytes.appendSlice(self.gpa, kept);
    }
};

/// The bytes of a save as they are taken apart.
const Reading = struct {
    bytes: []const u8,
    next: usize = 0,

    fn take(self: *Reading, count: usize) error{InvalidSavedPlayer}![]const u8 {
        if (count > self.bytes.len - self.next) {
            return error.InvalidSavedPlayer;
        }
        defer self.next += count;
        return self.bytes[self.next..][0..count];
    }

    fn int(self: *Reading, comptime T: type) error{InvalidSavedPlayer}!T {
        const bytes: []const u8 = try self.take(@sizeOf(T));
        return readInt(T, bytes[0..@sizeOf(T)], .little);
    }

    fn text(self: *Reading) error{InvalidSavedPlayer}![]const u8 {
        return self.take(try self.int(u8));
    }

    /// The number of the item of that name. A name that nobody knows any more reads as nothing.
    fn item(self: *Reading, item_registry: *const items.ItemRegistry) error{InvalidSavedPlayer}!?items.ItemId {
        return item_registry.findByName(try self.text());
    }
};

/// The file for a player with `pack`, in a world with `signs`.
pub fn encode(
    allocator: Allocator,
    player: SavedPlayer,
    pack: *const items.Inventory,
    item_registry: *const items.ItemRegistry,
    signs: *const items.BlockEntityStore,
) Allocator.Error![]u8 {
    var file: Writing = .{ .gpa = allocator };
    errdefer file.bytes.deinit(allocator);
    try file.bytes.appendSlice(allocator, &magic);
    try file.int(u32, version);
    // The checksum comes at the end.
    try file.int(u32, 0);

    try file.int(u8, @backingInt(player.gamemode));
    for (player.position) |along| {
        try file.int(u64, @bitCast(along));
    }
    try file.int(u32, @bitCast(player.look_yaw));
    try file.int(u32, @bitCast(player.look_pitch));
    try file.int(u8, @intFromBool(player.is_flying));
    try file.int(u8, player.slot_in_hand);

    const slots: []const items.ItemStack = pack.slots[0..@min(pack.slots.len, most_slots)];
    try file.int(u8, @intCast(slots.len));
    for (slots) |slot| {
        switch (slot.payload) {
            .empty => try file.int(u8, @backingInt(SlotKind.empty)),
            .base_item => |item_id| {
                try file.int(u8, @backingInt(SlotKind.item));
                try file.text(item_registry.specOf(item_id).id);
                try file.int(u16, slot.count);
            },
            .procedural_tool => |tool| {
                try file.int(u8, @backingInt(SlotKind.tool));
                try file.int(u32, tool.seed);
                try file.text(item_registry.specOf(tool.head_item_id).id);
                try file.text(item_registry.specOf(tool.handle_item_id).id);
                try file.text(item_registry.specOf(tool.binding_item_id).id);
                try file.int(u32, tool.durability);
            },
        }
    }

    var sign_count: u32 = 0;
    const sign_count_at: usize = file.bytes.items.len;
    try file.int(u32, 0);
    var each: std.hash_map.Auto([3]i32, items.BlockEntityData).Iterator = signs.entities.iterator();
    while (each.next()) |entry| {
        switch (entry.value_ptr.*) {
            .sign => |sign| {
                for (entry.key_ptr.*) |along| {
                    try file.int(i32, along);
                }
                try file.text(sign.text[0..sign.text_len]);
                sign_count += 1;
            },
            .chest => {},
        }
    }
    writeInt(u32, file.bytes.items[sign_count_at..][0..4], sign_count, .little);
    writeInt(u32, file.bytes.items[8..12], Crc32.hash(file.bytes.items[header_bytes..]), .little);
    return file.bytes.toOwnedSlice(allocator);
}

/// Reads such a file, and puts what the pack held into `out_pack` and the signs into `out_signs`. A file that is not
/// whole changes neither.
pub fn decode(
    bytes: []const u8,
    item_registry: *const items.ItemRegistry,
    out_pack: *items.Inventory,
    out_signs: *items.BlockEntityStore,
) DecodeError!SavedPlayer {
    var file: Reading = .{ .bytes = bytes };
    const starts_well: bool = eql(u8, try file.take(4), &magic) and try file.int(u32) == version;
    if (!starts_well or try file.int(u32) != Crc32.hash(bytes[header_bytes..])) {
        return error.InvalidSavedPlayer;
    }
    var player: SavedPlayer = .{
        .gamemode = fromInt(world_sim.Gamemode, try file.int(u8)) orelse return error.InvalidSavedPlayer,
        .position = undefined,
        .look_yaw = undefined,
        .look_pitch = undefined,
        .is_flying = undefined,
        .slot_in_hand = undefined,
    };
    for (&player.position) |*along| {
        along.* = @bitCast(try file.int(u64));
    }
    player.look_yaw = @bitCast(try file.int(u32));
    player.look_pitch = @bitCast(try file.int(u32));
    player.is_flying = try file.int(u8) != 0;
    player.slot_in_hand = try file.int(u8);
    const is_somewhere: bool = for (player.position) |along| {
        if (!isFinite(along) or @abs(along) > farthest_m) {
            break false;
        }
    } else isFinite(player.look_yaw) and isFinite(player.look_pitch);
    if (!is_somewhere) {
        return error.InvalidSavedPlayer;
    }

    const slot_count: usize = try file.int(u8);
    if (slot_count > most_slots) {
        return error.InvalidSavedPlayer;
    }
    var slots: [most_slots]items.ItemStack = @splat(.empty);
    for (slots[0..slot_count]) |*slot| {
        const kind: SlotKind = fromInt(SlotKind, try file.int(u8)) orelse return error.InvalidSavedPlayer;
        switch (kind) {
            .empty => {},
            .item => {
                const item_id: ?items.ItemId = try file.item(item_registry);
                const count: u16 = try file.int(u16);
                if (item_id) |known| {
                    slot.* = .fromBaseItem(known, @min(count, item_registry.specOf(known).max_stack_size));
                }
            },
            .tool => {
                const seed: u32 = try file.int(u32);
                const head: ?items.ItemId = try file.item(item_registry);
                const handle: ?items.ItemId = try file.item(item_registry);
                const binding: ?items.ItemId = try file.item(item_registry);
                const durability: u32 = try file.int(u32);
                if (head != null and handle != null and binding != null) {
                    var tool: items.ProceduralTool = item_registry.forgeTool(seed, head.?, handle.?, binding.?);
                    tool.durability = @min(durability, tool.max_durability);
                    slot.* = .fromTool(tool);
                }
            },
        }
    }

    // All signs are there, or none is put up.
    const signs_from: Reading = file;
    for ([_]bool{ false, true }) |puts_up| {
        file = signs_from;
        for (0..try file.int(u32)) |_| {
            const place: [3]i32 = .{ try file.int(i32), try file.int(i32), try file.int(i32) };
            const words: []const u8 = try file.text();
            if (puts_up) {
                try out_signs.putSign(place, words);
            }
        }
    }
    for (out_pack.slots, 0..) |*slot, which| {
        slot.* = if (which < slot_count) slots[which] else .empty;
    }
    return player;
}

/// A pack with all kinds of things in it, for the tests.
fn fillTestPack(registry: *const items.ItemRegistry, out_slots: *[9]items.ItemStack) void {
    const built_ins: *const items.BuiltInItems = &registry.built_ins;
    var pickaxe: items.ProceduralTool =
        registry.forgeTool(77, built_ins.iron_ingot, built_ins.stick, built_ins.pine_log);
    pickaxe.durability -= 11;
    out_slots.* = @splat(.empty);
    out_slots[0] = .fromBaseItem(built_ins.machete, 1);
    out_slots[2] = .fromBaseItem(built_ins.matches, 29);
    out_slots[5] = .fromTool(pickaxe);
    out_slots[8] = .fromBaseItem(built_ins.dead_log, 64);
}

const test_player: SavedPlayer = .{
    .gamemode = .creative,
    .position = .{ -419.25, 1.0e7 + 0.125, 23.16 },
    .look_yaw = 4.17,
    .look_pitch = -0.31,
    .is_flying = true,
    .slot_in_hand = 5,
};

test "a player comes back with the pack, the look and the signs, also where items have other numbers" {
    var blocks: voxel.BlockRegistry = try .initDefault(testing_allocator);
    defer blocks.deinit();
    var before: items.ItemRegistry = try .initDefault(testing_allocator, &blocks);
    defer before.deinit();
    // A later game, in which every item has another number.
    var after: items.ItemRegistry = .init(testing_allocator);
    defer after.deinit();
    _ = try after.registerItem(.{ .id = "cubyz:canoe", .display_name = "Canoe" });
    try after.registerBuiltInItems(&blocks);

    var slots: [9]items.ItemStack = undefined;
    fillTestPack(&before, &slots);
    var signs: items.BlockEntityStore = .init(testing_allocator);
    defer signs.deinit();
    try signs.putSign(.{ -3, 70, 66 }, "Camp");
    try signs.putSign(.{ 1_000_000, -2, -9 }, "");
    const file: []u8 = try encode(testing_allocator, test_player, &.{ .slots = &slots }, &before, &signs);
    defer testing_allocator.free(file);

    var slots_after: [12]items.ItemStack = @splat(.fromBaseItem(after.built_ins.dirt, 3));
    var pack: items.Inventory = .{ .slots = &slots_after };
    var signs_after: items.BlockEntityStore = .init(testing_allocator);
    defer signs_after.deinit();
    try expectEqual(test_player, try decode(file, &after, &pack, &signs_after));

    var expected: [9]items.ItemStack = undefined;
    fillTestPack(&after, &expected);
    try expect(before.built_ins.machete != after.built_ins.machete);
    for (expected, slots_after[0..9]) |slot, slot_after| {
        try expectEqual(slot, slot_after);
    }
    for (slots_after[9..]) |slot| {
        try expect(slot.isEmpty());
    }
    try expectEqual(@as(u32, 2), signs_after.entities.count());
    const sign: items.BlockEntityData = signs_after.get(.{ -3, 70, 66 }).?;
    try expectEqualStrings("Camp", sign.sign.text[0..sign.sign.text_len]);
}

test "a file that is cut off or changed at any place is refused, and nothing is changed by it" {
    var blocks: voxel.BlockRegistry = try .initDefault(testing_allocator);
    defer blocks.deinit();
    var registry: items.ItemRegistry = try .initDefault(testing_allocator, &blocks);
    defer registry.deinit();
    var slots: [9]items.ItemStack = undefined;
    fillTestPack(&registry, &slots);
    var signs: items.BlockEntityStore = .init(testing_allocator);
    defer signs.deinit();
    try signs.putSign(.{ -3, 70, 66 }, "Camp");
    try signs.putSign(.{ 40, 70, 66 }, "Lake");
    const file: []u8 = try encode(testing_allocator, test_player, &.{ .slots = &slots }, &registry, &signs);
    defer testing_allocator.free(file);

    const mine: items.ItemStack = .fromBaseItem(registry.built_ins.dirt, 3);
    var slots_after: [9]items.ItemStack = @splat(mine);
    var pack: items.Inventory = .{ .slots = &slots_after };
    var signs_after: items.BlockEntityStore = .init(testing_allocator);
    defer signs_after.deinit();
    for (0..file.len) |length| {
        try expectError(error.InvalidSavedPlayer, decode(file[0..length], &registry, &pack, &signs_after));
        // With a checksum that fits, as a writer with a fault would leave it.
        if (length > header_bytes) {
            const cut: []u8 = try testing_allocator.dupe(u8, file[0..length]);
            defer testing_allocator.free(cut);
            writeInt(u32, cut[8..12], Crc32.hash(cut[header_bytes..]), .little);
            try expectError(error.InvalidSavedPlayer, decode(cut, &registry, &pack, &signs_after));
        }
        file[length] ^= 0x10;
        try expectError(error.InvalidSavedPlayer, decode(file, &registry, &pack, &signs_after));
        file[length] ^= 0x10;
    }
    for ([_]f64{ 1.0e12, -1.0e300, inf(f64), nan(f64) }) |nowhere| {
        var lost: SavedPlayer = test_player;
        lost.position[1] = nowhere;
        const file_of_lost: []u8 = try encode(testing_allocator, lost, &.{ .slots = &slots }, &registry, &signs);
        defer testing_allocator.free(file_of_lost);
        try expectError(error.InvalidSavedPlayer, decode(file_of_lost, &registry, &pack, &signs_after));
    }
    for (slots_after) |slot| {
        try expectEqual(mine, slot);
    }
    try expectEqual(@as(u32, 0), signs_after.entities.count());
    _ = try decode(file, &registry, &pack, &signs_after);
}

test "nobody gets more of a thing into one slot than fits there" {
    var blocks: voxel.BlockRegistry = try .initDefault(testing_allocator);
    defer blocks.deinit();
    var registry: items.ItemRegistry = try .initDefault(testing_allocator, &blocks);
    defer registry.deinit();
    const log: items.ItemId = registry.built_ins.firewood_log;
    var slots: [1]items.ItemStack = .{.fromBaseItem(log, 60_000)};
    var pack: items.Inventory = .{ .slots = &slots };
    var signs: items.BlockEntityStore = .init(testing_allocator);
    defer signs.deinit();
    const file: []u8 = try encode(testing_allocator, test_player, &pack, &registry, &signs);
    defer testing_allocator.free(file);
    _ = try decode(file, &registry, &pack, &signs);
    try expectEqual(registry.maxStackSize(slots[0]), slots[0].count);
}
