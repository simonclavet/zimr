//! examples/cubyz/streaming.zig - which columns of chunks are there around the player, and which of them are drawn.
//!
//! The land is loaded in columns, each with all the layers of chunks that show its ground. There are six levels of
//! detail. A voxel of one level is as wide as two of the level below it, and so is a column: one column covers the four
//! finer ones that lie in its place, its children, and is their parent.
//!
//! Every level is a square around the player, made of whole parents, and lies inside the next coarser one:
//!
//!     level                      0      1      2      3      4       5
//!     width of a voxel, m      1/3    2/3    4/3    8/3   16/3    32/3
//!     nearest end of it, m      32     64    128    256    512    1024
//!
//! Each place is drawn once, in the finest detail that is there for its whole parent. So a column stays until all of
//! its four children have come, and is back as soon as one of them goes.
//!
//! This file decides; `Land` (`land.zig`) does what it says. It knows neither blocks nor meshes, so its tests run a
//! whole hike in no time.

const std = @import("std");
const zm = @import("zm");
const voxel = @import("voxel.zig");
const _f32 = zm._f32;
const _i32 = zm._i32;
const ceili = zm.ceili;
const floori = zm.floori;
const _usize = zm._usize;
const Allocator = std.mem.Allocator;
const ArrayList = std.ArrayList;
const clamp = zm.clamp;
const cosRad = zm.cosRad;
const sinRad = zm.sinRad;
const _u32 = zm._u32;
const pdq = std.sort.pdq;
const expect = std.testing.expect;
const expectEqual = std.testing.expectEqual;
const testing_allocator = std.testing.allocator;
const Random = std.Random;

pub const level_count: usize = 6;

/// So many parents of a level are loaded on each side of the corner between parents that is nearest to the player.
const reach_in_parents: i32 = 2;
/// A column goes when it lies this many parents farther out: so a player who walks to and fro does not load the same
/// land again and again.
const parents_kept_beyond: i32 = 1;

/// The deeper layers that are built in one go.
const most_layers_at_once: i32 = 4;
/// The player has so many layers of ground under the layer of the feet.
const layers_under_feet: i32 = 2;

/// Where the view ends at the slider's smallest setting, in meters. The largest is four times that.
const nearest_view_m: f32 = 486.4;
/// The ground is there this much farther than the view, for the time that the next columns take: almost two seconds of
/// flight at full speed.
const ahead_of_view_m: f32 = 50.0;

/// How far the player sees, in meters, at a setting of 4 to 16: `renderWorld` completes the distance fog here and draws
/// nothing beyond. The loaded ground always goes on past it, so it is never seen to end.
pub fn viewDistanceM(render_distance: f32) f32 {
    return nearest_view_m * clamp(render_distance, 4.0, 16.0) / 4.0;
}

/// How wide a column of a level is, in blocks.
fn columnWidth(level: usize) i32 {
    return @as(i32, voxel.chunk_size) << @intCast(level);
}

fn levelOf(column: voxel.ChunkPosition) usize {
    return @ctz(column.voxel_size);
}

/// The column of `level` that holds the block (`world_x`, `world_y`).
fn columnAt(level: usize, world_x: i32, world_y: i32) voxel.ChunkPosition {
    const width: i32 = columnWidth(level);
    return .{
        .world_x = @divFloor(world_x, width) * width,
        .world_y = @divFloor(world_y, width) * width,
        .world_z = 0,
        .voxel_size = @as(u31, 1) << @intCast(level),
    };
}

/// A column that is there.
const Column = struct {
    /// Its layers of chunks, in chunks of its size from the world's zero: from `first_layer` up to but not including
    /// `past_layer`, without a gap.
    first_layer: i32,
    past_layer: i32,
    /// The lowest layer that came with the ground. All below it lie in the dark.
    ground_layer: i32,
    is_drawn: bool = false,
    /// Whether a coarser column is drawn in its place.
    is_covered: bool = false,
};

/// What is to be built next: a column of land that is not there yet, or more layers under one that is.
pub const Wish = struct {
    column: voxel.ChunkPosition,
    /// The layers wanted under the ground, as in `Column`. The two are equal where the column itself is wanted.
    first_layer: i32 = 0,
    past_layer: i32 = 0,

    pub fn isUnderGround(self: Wish) bool {
        return self.first_layer != self.past_layer;
    }
};

/// A column that is not there yet, and how many times its own width it lies away from the player.
const Missing = struct {
    column: voxel.ChunkPosition,
    widths_away: f32,

    /// The nearest last, where it is taken from the list first; at the same distance the finest.
    fn isLater(_: void, first: Missing, second: Missing) bool {
        if (first.widths_away != second.widths_away) {
            return first.widths_away > second.widths_away;
        }
        return first.column.voxel_size > second.column.voxel_size;
    }
};

const Level = struct {
    const ColumnMap = std.hash_map.Custom(voxel.ChunkPosition, Column, voxel.ChunkPosition.HashContext, 80);

    /// The corner between parents that is nearest to the player, counted in parents, and how many of them are wanted on
    /// each side of it.
    corner: [2]i32 = .{ 0, 0 },
    reach: i32 = 0,
    columns: ColumnMap = .empty,

    /// Whether `column` lies within so many parents of the corner.
    fn holds(self: *const Level, column: voxel.ChunkPosition, reach: i32) bool {
        const parent_width: i32 = 2 * @as(i32, column.chunkWidthBlocks());
        const parent_x: i32 = @divFloor(column.world_x, parent_width);
        const parent_y: i32 = @divFloor(column.world_y, parent_width);
        return parent_x >= self.corner[0] - reach and parent_x < self.corner[0] + reach and
            parent_y >= self.corner[1] - reach and parent_y < self.corner[1] + reach;
    }
};

pub const Streaming = struct {
    allocator: Allocator,
    levels: [level_count]Level = @splat(.{}),
    /// The block the player was in when `missing` was put in order.
    player_block: [3]i32 = .{ 0, 0, 0 },
    /// What is wanted and was not there then, the most urgent last.
    missing: ArrayList(Missing) = .empty,
    /// What is being built, by its column.
    in_flight: ArrayList(voxel.ChunkPosition) = .empty,
    /// What is no longer needed.
    leaving: ArrayList(voxel.ChunkPosition) = .empty,
    is_order_old: bool = true,
    are_choices_old: bool = true,

    pub fn init(allocator: Allocator) Streaming {
        return .{ .allocator = allocator };
    }

    pub fn deinit(self: *Streaming) void {
        for (&self.levels) |*level| {
            level.columns.deinit(self.allocator);
        }
        self.missing.deinit(self.allocator);
        self.in_flight.deinit(self.allocator);
        self.leaving.deinit(self.allocator);
    }

    /// Takes note of where the player is, in blocks, and how far the view goes. Called every frame.
    pub fn follow(
        self: *Streaming,
        player_block: [3]i32,
        view_m: f32,
    ) Allocator.Error!void {
        for (&self.levels, 0..) |*level, index| {
            const parent_width: i32 = 2 * columnWidth(index);
            const corner: [2]i32 = .{
                @divFloor(player_block[0] + @divExact(parent_width, 2), parent_width),
                @divFloor(player_block[1] + @divExact(parent_width, 2), parent_width),
            };
            var reach: i32 = reach_in_parents;
            if (index == level_count - 1) {
                // The player is up to half a parent off the corner.
                const parents_needed: f32 =
                    (view_m + ahead_of_view_m) / (_f32(parent_width) * voxel.block_m) + 0.5;
                reach = @max(reach, ceili(i32, parents_needed));
            }
            if (corner[0] != level.corner[0] or corner[1] != level.corner[1] or reach != level.reach) {
                level.corner = corner;
                level.reach = reach;
                self.is_order_old = true;
                self.are_choices_old = true;
            }
        }
        const moved_x: i32 = player_block[0] - self.player_block[0];
        const moved_y: i32 = player_block[1] - self.player_block[1];
        if (@max(@abs(moved_x), @abs(moved_y)) >= voxel.chunk_size) {
            self.is_order_old = true;
        }
        if (self.is_order_old) {
            self.player_block[0] = player_block[0];
            self.player_block[1] = player_block[1];
            try self.listMissing();
            self.is_order_old = false;
        }
        self.player_block[2] = player_block[2];
    }

    fn listMissing(self: *Streaming) Allocator.Error!void {
        self.missing.clearRetainingCapacity();
        for (&self.levels, 0..) |*level, index| {
            const width: i32 = columnWidth(index);
            const first_x: i32 = (level.corner[0] - level.reach) * 2 * width;
            const first_y: i32 = (level.corner[1] - level.reach) * 2 * width;
            const across: usize = _usize(4 * level.reach);
            for (0..across * across) |which| {
                const column: voxel.ChunkPosition = .{
                    .world_x = first_x + _i32(which / across) * width,
                    .world_y = first_y + _i32(which % across) * width,
                    .world_z = 0,
                    .voxel_size = @as(u31, 1) << @intCast(index),
                };
                if (level.columns.contains(column) or self.isInFlight(column)) {
                    continue;
                }
                const away_x: i32 =
                    @max(0, column.world_x - self.player_block[0], self.player_block[0] - column.world_x - width + 1);
                const away_y: i32 =
                    @max(0, column.world_y - self.player_block[1], self.player_block[1] - column.world_y - width + 1);
                try self.missing.append(self.allocator, .{
                    .column = column,
                    .widths_away = _f32(@max(away_x, away_y)) / _f32(width),
                });
            }
        }
        pdq(Missing, self.missing.items, {}, Missing.isLater);
    }

    fn isInFlight(self: *const Streaming, column: voxel.ChunkPosition) bool {
        return for (self.in_flight.items) |busy| {
            if (busy.eqlPos(column)) {
                break true;
            }
        } else false;
    }

    /// The most urgent thing to build now, or null when all is there. Whoever takes it calls `land` with the result, or
    /// `giveUp`.
    pub fn nextWish(self: *Streaming) Allocator.Error!?Wish {
        if (self.layersWanted()) |wish| {
            try self.in_flight.append(self.allocator, wish.column);
            return wish;
        }
        if (self.missing.items.len == 0) {
            return null;
        }
        try self.in_flight.ensureUnusedCapacity(self.allocator, 1);
        const wish: Wish = .{ .column = self.missing.pop().?.column };
        self.in_flight.appendAssumeCapacity(wish.column);
        return wish;
    }

    /// The layers under a column of full detail that are wanted most, if any are. The player has ground under the feet,
    /// to dig in, for a column around. From under the ground, the look goes down the cave as far as this level does.
    fn layersWanted(self: *const Streaming) ?Wish {
        const finest: *const Level = &self.levels[0];
        const feet_layer: i32 = @divFloor(self.player_block[2], voxel.chunk_size);
        const middle: voxel.ChunkPosition = columnAt(0, self.player_block[0], self.player_block[1]);
        const here: Column = finest.columns.get(middle) orelse return null;
        const is_player_under_ground: bool = feet_layer < here.ground_layer;
        const columns_around: i32 = if (is_player_under_ground) 2 * reach_in_parents else 1;
        var ring: i32 = 0;
        while (ring <= columns_around) : (ring += 1) {
            const lowest_wanted: i32 = feet_layer - layers_under_feet;
            var aside_x: i32 = -ring;
            while (aside_x <= ring) : (aside_x += 1) {
                var aside_y: i32 = -ring;
                while (aside_y <= ring) : (aside_y += 1) {
                    if (@max(@abs(aside_x), @abs(aside_y)) != ring) {
                        continue;
                    }
                    const column: voxel.ChunkPosition = middle.beside(.{ aside_x, aside_y, 0 });
                    const found: Column = finest.columns.get(column) orelse continue;
                    if (found.first_layer > lowest_wanted and !self.isInFlight(column)) {
                        return .{
                            .column = column,
                            .first_layer = @max(lowest_wanted, found.first_layer - most_layers_at_once),
                            .past_layer = found.first_layer,
                        };
                    }
                }
            }
        }
        return null;
    }

    /// Takes the column out of the order, to have it built on the spot. False where it is there or not wanted.
    pub fn takeWish(self: *Streaming, column: voxel.ChunkPosition) Allocator.Error!bool {
        const which: usize = for (self.missing.items, 0..) |missing, index| {
            if (missing.column.eqlPos(column)) {
                break index;
            }
        } else return false;
        try self.in_flight.append(self.allocator, column);
        _ = self.missing.orderedRemove(which);
        return true;
    }

    fn endFlight(self: *Streaming, column: voxel.ChunkPosition) void {
        for (self.in_flight.items, 0..) |busy, index| {
            if (busy.eqlPos(column)) {
                _ = self.in_flight.swapRemove(index);
                return;
            }
        }
    }

    /// What `wish` asked for could not be built. It will be asked for again.
    pub fn giveUp(self: *Streaming, wish: Wish) void {
        self.endFlight(wish.column);
        self.is_order_old = true;
    }

    /// Whether what was built for `wish` is still of use. The player may have gone away in the meantime.
    pub fn isStillWanted(self: *const Streaming, wish: Wish) bool {
        const level: *const Level = &self.levels[levelOf(wish.column)];
        if (wish.isUnderGround()) {
            const found: Column = level.columns.get(wish.column) orelse return false;
            return found.first_layer == wish.past_layer;
        }
        return level.holds(wish.column, level.reach + parents_kept_beyond);
    }

    /// What `wish` asked for is there now, with these layers.
    pub fn land(
        self: *Streaming,
        wish: Wish,
        first_layer: i32,
        past_layer: i32,
    ) Allocator.Error!void {
        const level: *Level = &self.levels[levelOf(wish.column)];
        if (wish.isUnderGround()) {
            if (level.columns.getPtr(wish.column)) |column| {
                column.first_layer = first_layer;
            }
        } else {
            try level.columns.put(
                self.allocator,
                wish.column,
                .{ .first_layer = first_layer, .past_layer = past_layer, .ground_layer = first_layer },
            );
            self.are_choices_old = true;
        }
        self.endFlight(wish.column);
    }

    /// Whether the land is there, in full detail, down to the block at `place`. A body that moved on before would fall
    /// through where the ground is yet to come.
    pub fn isThereDownTo(self: *const Streaming, place: [3]i32) bool {
        const column: Column = self.levels[0].columns.get(columnAt(0, place[0], place[1])) orelse return false;
        return column.first_layer <= @divFloor(place[2], voxel.chunk_size);
    }

    /// Whether the column that `chunk_pos` lies in is there.
    pub fn isThere(self: *const Streaming, chunk_pos: voxel.ChunkPosition) bool {
        return self.levels[levelOf(chunk_pos)].columns.contains(chunk_pos.column());
    }

    /// Whether the column that `chunk_pos` lies in is the one to be drawn in its place.
    pub fn isDrawn(self: *const Streaming, chunk_pos: voxel.ChunkPosition) bool {
        const column: Column = self.levels[levelOf(chunk_pos)].columns.get(chunk_pos.column()) orelse return false;
        return column.is_drawn;
    }

    fn haveAllChildrenCome(self: *const Streaming, column: voxel.ChunkPosition) bool {
        const level: usize = levelOf(column);
        if (level == 0) {
            return false;
        }
        const half: i32 = columnWidth(level - 1);
        for (0..4) |which| {
            const child: voxel.ChunkPosition = columnAt(
                level - 1,
                column.world_x + half * _i32(which / 2),
                column.world_y + half * _i32(which % 2),
            );
            if (!self.levels[level - 1].columns.contains(child)) {
                return false;
            }
        }
        return true;
    }

    /// Whether a column that is coarser than `column` is drawn in its place.
    fn isParentDrawn(self: *const Streaming, column: voxel.ChunkPosition) bool {
        for (levelOf(column) + 1..level_count) |level| {
            const over: Column =
                self.levels[level].columns.get(columnAt(level, column.world_x, column.world_y)) orelse continue;
            return over.is_drawn or over.is_covered;
        }
        return false;
    }

    /// Chooses anew which columns are drawn and which may go, if any came or went or the player went on. Returns
    /// whether it did: then the meshes have to be told (`isDrawn`).
    pub fn choose(self: *Streaming) Allocator.Error!bool {
        if (!self.are_choices_old) {
            return false;
        }
        self.are_choices_old = false;
        self.leaving.clearRetainingCapacity();
        // From the coarsest level down, for each asks the one above it.
        var level_index: usize = level_count;
        while (level_index > 0) {
            level_index -= 1;
            const level: *Level = &self.levels[level_index];
            var column_iter: Level.ColumnMap.Iterator = level.columns.iterator();
            while (column_iter.next()) |entry| {
                const pos: voxel.ChunkPosition = entry.key_ptr.*;
                entry.value_ptr.is_covered = self.isParentDrawn(pos);
                entry.value_ptr.is_drawn = !entry.value_ptr.is_covered and !self.haveAllChildrenCome(pos);
                if (level.holds(pos, level.reach + parents_kept_beyond)) {
                    continue;
                }
                // It stays while nothing is there that could be drawn in its place.
                if (level_index + 1 < level_count) {
                    const parent: voxel.ChunkPosition = columnAt(level_index + 1, pos.world_x, pos.world_y);
                    const above: *const Level = &self.levels[level_index + 1];
                    if (above.holds(parent, above.reach) and !above.columns.contains(parent)) {
                        continue;
                    }
                }
                try self.leaving.append(self.allocator, pos);
            }
        }
        return true;
    }

    /// The next column that is no longer needed, or null. It is not there any more from now on.
    pub fn nextToLeave(self: *Streaming) ?voxel.ChunkPosition {
        while (self.leaving.pop()) |column| {
            if (self.levels[levelOf(column)].columns.remove(column)) {
                self.are_choices_old = true;
                return column;
            }
        }
        return null;
    }

    pub fn columnCount(self: *const Streaming) usize {
        var count: usize = 0;
        for (&self.levels) |*level| {
            count += level.columns.count();
        }
        return count;
    }
};

// ============================================================================
// Tests
// ============================================================================

/// Lets everything land that is wished for, up to `most` columns, over ground that lies in the layers 0 and 1.
fn landWishes(streaming: *Streaming, most: usize) !usize {
    for (0..most) |count| {
        const wish: Wish = (try streaming.nextWish()) orelse return count;
        if (!streaming.isStillWanted(wish)) {
            streaming.giveUp(wish);
        } else if (wish.isUnderGround()) {
            try streaming.land(wish, wish.first_layer, wish.past_layer);
        } else {
            try streaming.land(wish, 0, 2);
        }
    }
    return most;
}

/// The widths, in blocks, of the voxels that are drawn at a place, added up: 1 is full detail alone, 32 the coarsest
/// alone, 5 two levels on top of each other.
fn widthsDrawnAt(streaming: *const Streaming, world_x: i32, world_y: i32) i32 {
    var widths: i32 = 0;
    for (0..level_count) |level| {
        const column: voxel.ChunkPosition = columnAt(level, world_x, world_y);
        if (streaming.isDrawn(column)) {
            widths += column.voxel_size;
        }
    }
    return widths;
}

test "at every moment each place is drawn once, by the coarsest column that is not whole yet" {
    var streaming: Streaming = .init(testing_allocator);
    defer streaming.deinit();
    const player: [3]i32 = .{ -960, 864, 33 };
    try streaming.follow(player, viewDistanceM(8.0));
    // In no order at all.
    var rng: Random.DefaultPrng = .init(0x57E4);
    rng.random().shuffle(Missing, streaming.missing.items);
    var landed: usize = 0;
    while (try landWishes(&streaming, 1) > 0) : (landed += 1) {
        _ = try streaming.choose();
        for (0..60) |which| {
            // From the player's feet out to the horizon.
            const away: f32 = 2900.0 * _f32(which * which) / 3600.0;
            const turn: f32 = _f32(which) * 2.4 + _f32(landed);
            const world_x: i32 = player[0] + floori(i32, away * cosRad(turn));
            const world_y: i32 = player[1] + floori(i32, away * sinRad(turn));
            var expected: i32 = 0;
            for (0..level_count) |level| {
                const column: voxel.ChunkPosition = columnAt(level, world_x, world_y);
                var children: usize = 0;
                for (0..4) |which_child| {
                    if (level > 0) {
                        const half: i32 = columnWidth(level) >> 1;
                        const child: voxel.ChunkPosition = .{
                            .world_x = column.world_x + if (which_child < 2) 0 else half,
                            .world_y = column.world_y + if (which_child % 2 == 0) 0 else half,
                            .world_z = 0,
                            .voxel_size = column.voxel_size >> 1,
                        };
                        children += @intFromBool(streaming.isThere(child));
                    }
                }
                if (streaming.isThere(column) and children < 4) {
                    expected = column.voxel_size;
                }
            }
            try expectEqual(expected, widthsDrawnAt(&streaming, world_x, world_y));
        }
    }
    // Six levels of eight by eight columns, and what lies under the player's feet.
    try expectEqual(6 * 64, streaming.columnCount());
    try expect(landed >= 6 * 64);

    // In the end each place is drawn as finely as its distance allows.
    const finest_to: [level_count]i32 = .{ 32 * 3, 64 * 3, 128 * 3, 256 * 3, 512 * 3, 1024 * 3 };
    for (0..400) |which| {
        const away: f32 = 3071.0 * _f32(which * which) / 160_000.0;
        const turn: f32 = _f32(which) * 2.4;
        const world_x: i32 = player[0] + floori(i32, away * cosRad(turn));
        const world_y: i32 = player[1] + floori(i32, away * sinRad(turn));
        const drawn: i32 = widthsDrawnAt(&streaming, world_x, world_y);
        for (finest_to, 0..) |end, level| {
            if (away < _f32(end)) {
                try expect(drawn >= 1 and drawn <= @as(i32, 1) << @intCast(level));
                break;
            }
        }
    }
}

test "on a hike the land ahead is always there, and what lies behind goes" {
    var streaming: Streaming = .init(testing_allocator);
    defer streaming.deinit();
    const view_m: f32 = viewDistanceM(8.0);
    try streaming.follow(.{ 0, 0, 20 }, view_m);
    _ = try landWishes(&streaming, 1000);
    _ = try streaming.choose();
    // Two kilometers at a run of 9 m/s and 60 frames a second, on a slant; one column a frame has time to land.
    var most_there: usize = 0;
    var came: usize = 0;
    for (0..13_300) |frame| {
        const way: f32 = _f32(frame) * 0.45;
        const player: [3]i32 = .{ @floor(way * 0.8), @floor(way * -0.6), 20 };
        try streaming.follow(player, view_m);
        came += try landWishes(&streaming, 1);
        _ = try streaming.choose();
        while (streaming.nextToLeave()) |column| {
            try expect(!streaming.isThere(column));
        }
        _ = try streaming.choose();
        most_there = @max(most_there, streaming.columnCount());
        try expect(streaming.isThereDownTo(.{ player[0], player[1], 0 }));
        // Full detail around the feet, something everywhere up to the view's end, nothing twice.
        try expectEqual(1, widthsDrawnAt(&streaming, player[0] + 60, player[1] - 60));
        for (0..8) |which| {
            const turn: f32 = _f32(which) * 0.7854 + way;
            const away: f32 = view_m * voxel.blocks_per_m * _f32(which + 1) / 8.0;
            const world_x: i32 = player[0] + floori(i32, away * cosRad(turn));
            const world_y: i32 = player[1] + floori(i32, away * sinRad(turn));
            const drawn: i32 = widthsDrawnAt(&streaming, world_x, world_y);
            try expect(drawn > 0 and @popCount(_u32(drawn)) == 1);
        }
    }
    try expect(came > 2000 and came < 6000);
    try expect(most_there < 6 * 144);

    // Somewhere else all at once: nothing of the old land is left.
    try streaming.follow(.{ 400_000, 400_000, 20 }, view_m);
    try expect(!streaming.isThereDownTo(.{ 400_000, 400_000, 500 }));
    _ = try landWishes(&streaming, 1000);
    for (0..3) |_| {
        _ = try streaming.choose();
        while (streaming.nextToLeave()) |_| {}
    }
    try expectEqual(6 * 64, streaming.columnCount());
}

test "the nearest land comes first, no column is asked for twice, and one that failed is asked for again" {
    var streaming: Streaming = .init(testing_allocator);
    defer streaming.deinit();
    const player: [3]i32 = .{ 5, 5, 20 };
    try streaming.follow(player, viewDistanceM(8.0));
    var wishes: [level_count * 64]Wish = undefined;
    for (&wishes) |*wish| {
        wish.* = (try streaming.nextWish()).?;
    }
    try expectEqual(null, try streaming.nextWish());
    // The player's own columns, from the finest to the coarsest, then the ones around.
    for (wishes[0..level_count], 0..) |wish, level| {
        try expect(wish.column.eqlPos(columnAt(level, player[0], player[1])));
    }
    for (wishes, 0..) |wish, index| {
        for (wishes[0..index]) |earlier| {
            try expect(!wish.column.eqlPos(earlier.column));
        }
    }
    // Asked for once more where nothing came of it, and not where it did.
    streaming.giveUp(wishes[7]);
    try streaming.land(wishes[8], 0, 1);
    try streaming.follow(player, viewDistanceM(8.0));
    try expect((try streaming.nextWish()).?.column.eqlPos(wishes[7].column));
    try expectEqual(null, try streaming.nextWish());

    // Built on the spot, it is not asked for either.
    streaming.giveUp(wishes[30]);
    streaming.giveUp(wishes[31]);
    try streaming.follow(player, viewDistanceM(8.0));
    try expect(try streaming.takeWish(wishes[30].column));
    try expect(!try streaming.takeWish(wishes[30].column));
    try expect(!try streaming.takeWish(wishes[8].column));
    try expect((try streaming.nextWish()).?.column.eqlPos(wishes[31].column));
    try expectEqual(null, try streaming.nextWish());
}

test "there is ground under the feet, and in a cave all around, without a gap up to the daylight" {
    var streaming: Streaming = .init(testing_allocator);
    defer streaming.deinit();
    const finest: *const Level = &streaming.levels[0];
    const view_m: f32 = viewDistanceM(8.0);
    // On the ground, which lies in layer 0.
    try streaming.follow(.{ 5, 5, 20 }, view_m);
    _ = try landWishes(&streaming, 1000);
    var column_iter: Level.ColumnMap.Iterator = finest.columns.iterator();
    while (column_iter.next()) |entry| {
        const is_near: bool = @abs(entry.key_ptr.world_x) <= 32 and @abs(entry.key_ptr.world_y) <= 32;
        try expectEqual(@as(i32, if (is_near) -2 else 0), entry.value_ptr.first_layer);
    }
    try expect(streaming.isThereDownTo(.{ 5, 5, -64 }) and !streaming.isThereDownTo(.{ 5, 5, -65 }));
    try expect(streaming.isThereDownTo(.{ 100, 5, 0 }) and !streaming.isThereDownTo(.{ 100, 5, -1 }));
    // Down a shaft, ten meters at a time, to two hundred meters under it.
    var player_z: i32 = 20;
    while (player_z > -600) : (player_z -= 30) {
        try streaming.follow(.{ 5, 5, player_z }, view_m);
        while (try streaming.nextWish()) |wish| {
            const found: Column = finest.columns.get(wish.column).?;
            try expectEqual(found.first_layer, wish.past_layer);
            try expect(wish.past_layer - wish.first_layer <= most_layers_at_once);
            try streaming.land(wish, wish.first_layer, wish.past_layer);
        }
    }
    const feet_layer: i32 = @divFloor(player_z + 30, voxel.chunk_size);
    column_iter = finest.columns.iterator();
    while (column_iter.next()) |entry| {
        try expectEqual(feet_layer - 2, entry.value_ptr.first_layer);
        try expectEqual(2, entry.value_ptr.past_layer);
    }
}

test "the view ends before the loaded ground does, at every setting and wherever the player stands" {
    var streaming: Streaming = .init(testing_allocator);
    defer streaming.deinit();
    const width: i32 = columnWidth(level_count - 1);
    var quarter_steps: u32 = 0;
    while (quarter_steps <= 48) : (quarter_steps += 1) {
        const view_m: f32 = viewDistanceM(4.0 + 0.25 * _f32(quarter_steps));
        // Around the places where the level goes on by a parent.
        for ([_]i32{ 0, width - 1, width, width + 1, 2 * width - 1 }) |player_x| {
            try streaming.follow(.{ player_x, 5, 20 }, view_m);
            const outermost: *const Level = &streaming.levels[level_count - 1];
            const west: i32 = player_x - (outermost.corner[0] - outermost.reach) * 2 * width;
            const east: i32 = (outermost.corner[0] + outermost.reach) * 2 * width - player_x;
            try expect(view_m <= _f32(@min(west, east)) * voxel.block_m - 49.0);
        }
    }
    // The slider keeps its meaning: a longer render distance is a longer view, over its whole range.
    try expect(viewDistanceM(8.0) > viewDistanceM(4.0) + 400.0);
    try expect(viewDistanceM(16.0) > viewDistanceM(8.0) + 900.0);
}
