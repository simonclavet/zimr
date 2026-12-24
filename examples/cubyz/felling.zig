//! A tree that is cut through falls (`examples/cubyz/felling.zig`).
//!
//! A tree is no thing of its own among the blocks: it is what the generator grows in one square meter, as far as its
//! blocks still stand there. Once a trunk has lost its last block at some height, `ServerWorld.looseTreeAt` finds that
//! nothing holds what is above. All of it leaves the world with one edit (`Edit.fell`), in the world of every player
//! alike, and goes on as a `Fall`: the same blocks, turning around the edge of the stump, slowly at first, until the
//! trunk meets the ground. There it opens the growth it fell on and breaks up into logs, branches and twigs
//! (`stepFalls` in `cubyz.zig`).
//!
//! A fall is a picture and nothing more: it pushes nobody, and nothing stops it but the ground. Whoever leaves the
//! world while a tree falls finds no wood of it.
//!
//! Part of the Cubyz example, licensed under GNU GPLv3 (see `examples/cubyz/LICENSE`).

const std = @import("std");
const zm = @import("zm");
const backcountry = @import("backcountry.zig");
const entities_fx = @import("entities_fx.zig");
const flora = @import("flora.zig");
const items = @import("items.zig");
const terrain = @import("terrain.zig");
const voxel = @import("voxel.zig");
const world_sim = @import("world_sim.zig");
const growth_tone = @import("shaders/growth_tone.zig");

const Allocator = std.mem.Allocator;
const ArrayList = std.ArrayList;
const Quat = zm.Quat;
const Vec = zm.Vec;
const Vec3 = zm.Vec3;
const _f32 = zm._f32;
const _f64 = zm._f64;
const _i32 = zm._i32;
const _usize = zm._usize;
const atan2Rad = zm.atan2Rad;
const clamp01 = zm.clamp01;
const pi = zm.pi;
const qmul = zm.qmul;
const quatFromAxisAngle = zm.quatFromAxisAngle;
const rotate = zm.rotate;
const vec = zm.vec;
const eql = std.mem.eql;
const expect = std.testing.expect;
const expectApproxEqAbs = std.testing.expectApproxEqAbs;
const expectEqual = std.testing.expectEqual;
const testing_allocator = std.testing.allocator;

/// Trees fall as they do on earth, in meters per second squared. Only the hiker comes down faster, for a brisk jump.
const gravity: f32 = 9.81;
/// A tree that comes loose leans a little already, and moves: it would stand for ever otherwise.
const first_lean_rad: f32 = 0.03;
const first_lean_speed: f32 = 0.05;
/// Over the edge of a cliff a tree hangs down this far, in radians from upright.
const farthest_lean_rad: f32 = 2.4;
/// How long a tree lies there whole, and how long its blocks then take to shrink away, in seconds.
const lies_s: f32 = 0.6;
const fades_s: f32 = 0.7;

/// The most logs, and the most branches and twigs together, that one tree breaks up into.
const most_logs: usize = 6;
const most_sticks: usize = 6;
pub const most_pieces: usize = most_logs + most_sticks;

/// A piece of firewood that comes out of a tree.
pub const Piece = struct {
    size: backcountry.FirewoodSize,
    /// Its middle, in meters from the world's corner.
    place: [3]f64,
    rot: Quat,
};

/// One block of a tree that falls, seen from one side at least.
const Cube = struct {
    /// From the stump's edge to the block's middle while the tree stood, in meters.
    from_hinge: Vec3,
    tint: [3]f32,
    layer: f32,
};

/// Which places around a trunk the tree fills, from the cut up.
const Filled = struct {
    const reach: i32 = 12;
    const width: usize = 2 * reach + 1;
    const height: usize = 52;

    /// The block of the trunk's axis at the cut.
    cut: [3]i32,
    places: [width][width][height]bool = @splat(@splat(@splat(false))),

    fn placeOf(self: *Filled, block: [3]i32) *bool {
        const east: usize = _usize(block[0] - self.cut[0] + reach);
        const north: usize = _usize(block[1] - self.cut[1] + reach);
        const up: usize = _usize(block[2] - self.cut[2] + 1);
        return &self.places[east][north][up];
    }

    /// Whether all six sides of `block` are hidden by others.
    fn isInside(self: *Filled, block: [3]i32) bool {
        return for (voxel.Neighbor.all) |side| {
            const step: [3]i32 = side.delta();
            if (!self.placeOf(.{ block[0] + step[0], block[1] + step[1], block[2] + step[2] }).*) {
                break false;
            }
        } else true;
    }

    /// How much of what surrounds `block` is filled, from 0 to 1: little light gets to a block deep in the crown.
    fn closenessAt(self: *Filled, block: [3]i32) f32 {
        var count: u32 = 0;
        for (0..27) |which| {
            const step: [3]i32 = .{ _i32(which % 3) - 1, _i32((which / 3) % 3) - 1, _i32(which / 9) - 1 };
            const beside: [3]i32 = .{ block[0] + step[0], block[1] + step[1], block[2] + step[2] };
            count += @intFromBool(self.placeOf(beside).*);
        }
        return _f32(count - 1) / 26.0;
    }
};

/// How far a trunk of `length_m` that turns around `hinge` toward `toward` leans when it meets the ground, or what
/// somebody built, in radians. It goes through growth and past other trunks: a tree that hangs in another one helps
/// nobody.
fn restingLean(
    world: *const world_sim.ServerWorld,
    hinge: [3]f64,
    toward: [2]f32,
    length_m: f32,
) f32 {
    var lean_rad: f32 = 0.5;
    while (lean_rad < farthest_lean_rad) : (lean_rad += 0.02) {
        // The ground right at the stump does not count: the trunk lies on the stump there.
        var along_m: f32 = @min(1.5, 0.5 * length_m);
        while (along_m <= length_m) : (along_m += 0.25) {
            const out_m: f32 = along_m * @sin(lean_rad);
            const place: [3]f64 = .{
                hinge[0] + _f64(toward[0] * out_m),
                hinge[1] + _f64(toward[1] * out_m),
                hinge[2] + _f64(along_m * @cos(lean_rad)),
            };
            if (world.isFirm(voxel.blockAt(place))) {
                return lean_rad;
            }
        }
    }
    return farthest_lean_rad;
}

/// A tree on its way down, or on the ground.
pub const Fall = struct {
    /// The block of the trunk's axis where the tree came loose.
    cut: [3]i32,
    /// The edge of the stump that the tree turns around, in meters from the world's corner.
    hinge: [3]f64,
    /// The way it falls, along the ground: a step of one meter to the east and to the north.
    toward: [2]f32,
    /// From the stump to the top of the tree, to the end of its trunk, and to its lowest leaves, in meters.
    height_m: f32,
    trunk_m: f32,
    bare_m: f32,
    /// How far it leans once it has met the ground.
    resting_lean_rad: f32,
    /// Its blocks that can be seen. The list of falls frees them.
    cubes: []const Cube,
    /// What its crown is made of. A dead tree has none: for it this is its wood, which is dry.
    leaves: u16,
    is_dead: bool = false,
    /// It was felled here: this player's game opens the growth under it and brings its wood into the world.
    is_ours: bool = false,
    lean_rad: f32 = first_lean_rad,
    lean_speed: f32 = first_lean_speed,
    /// For how long it has lain on the ground, in seconds; null while it falls.
    down_s: ?f32 = null,
    opened_count: u32 = 0,
    has_left_wood: bool = false,

    /// Moves the tree on by one frame. Returns whether it has met the ground in this one.
    pub fn step(self: *Fall, delta_seconds: f32) bool {
        if (self.down_s) |*down_s| {
            down_s.* += delta_seconds;
            return false;
        }
        // A rod that stands on its end and tips over. In short steps, so that it takes as long at any frame rate.
        const longest_step_s: f32 = 0.01;
        const step_count: usize = @ceil(delta_seconds / longest_step_s);
        const step_s: f32 = delta_seconds / _f32(@max(step_count, 1));
        for (0..step_count) |_| {
            self.lean_speed += 1.5 * gravity / self.height_m * @sin(self.lean_rad) * step_s;
            self.lean_rad += self.lean_speed * step_s;
        }
        if (self.lean_rad < self.resting_lean_rad) {
            return false;
        }
        self.lean_rad = self.resting_lean_rad;
        self.down_s = 0.0;
        return true;
    }

    pub fn isDown(self: *const Fall) bool {
        return self.down_s != null;
    }

    fn isGone(self: *const Fall) bool {
        return if (self.down_s) |down_s| down_s > lies_s + fades_s else false;
    }

    /// The place `along_m` from the stump on the side of the trunk that comes to lie on the ground, in meters from the
    /// world's corner.
    pub fn placeAlong(self: *const Fall, along_m: f32) [3]f64 {
        const out_m: f32 = along_m * @sin(self.lean_rad);
        return .{
            self.hinge[0] + _f64(self.toward[0] * out_m),
            self.hinge[1] + _f64(self.toward[1] * out_m),
            self.hinge[2] + _f64(along_m * @cos(self.lean_rad)),
        };
    }

    /// The next place where the trunk breaks a way through the growth it fell on, as the middle of a swath; null while
    /// it falls, and when the way is open as far as the top of the tree.
    pub fn nextToOpen(self: *Fall) ?[3]i32 {
        const apart_m: f32 = 1.2;
        const along_m: f32 = apart_m * _f32(self.opened_count + 1);
        if (!self.isDown() or along_m > self.height_m) {
            return null;
        }
        self.opened_count += 1;
        const place: [3]f64 = self.placeAlong(along_m);
        return voxel.blockAt(.{ place[0], place[1], place[2] + 0.4 });
    }

    /// What wood comes out of the tree, where it lies: thick logs from the trunk, end to end, and out of the crown
    /// branches and twigs to both sides of it. The longer the tree, the more.
    pub fn breakUp(self: *const Fall, out_pieces: *[most_pieces]Piece) []const Piece {
        const heading: f32 = atan2Rad(self.toward[1], self.toward[0]);
        const upward: Vec = vec(0.0, 0.0, 1.0);
        const flat: Quat = quatFromAxisAngle(upward, heading);
        const along_trunk: Quat = qmul(flat, quatFromAxisAngle(vec(0.0, 1.0, 0.0), self.lean_rad - 0.5 * pi));
        var count: usize = 0;

        const log_m: f32 = 1.4;
        const log_count: usize = @min(zm.floori(usize, self.trunk_m / log_m), most_logs);
        for (0..log_count) |which| {
            const place: [3]f64 = self.placeAlong((_f32(which) + 0.5) * log_m);
            out_pieces[count] = .{
                .size = .log,
                .place = .{ place[0], place[1], place[2] + 0.25 },
                .rot = along_trunk,
            };
            count += 1;
        }

        const crown_m: f32 = @max(self.height_m - self.bare_m, 0.0);
        const stick_count: usize = @min(zm.ceili(usize, 0.6 * crown_m), most_sticks);
        for (0..stick_count) |which| {
            const is_left: bool = which % 2 == 0;
            const aside_m: f32 = (if (is_left) @as(f32, 1.0) else -1.0) * (0.4 + 0.15 * _f32(which % 3));
            const place: [3]f64 = self.placeAlong(self.bare_m + (_f32(which) + 0.5) * crown_m / _f32(stick_count));
            const askew: Quat = quatFromAxisAngle(upward, if (is_left) 0.9 else -0.9);
            out_pieces[count] = .{
                .size = if (which % 2 == 0) .branch else .twig,
                .place = .{
                    place[0] - _f64(self.toward[1] * aside_m),
                    place[1] + _f64(self.toward[0] * aside_m),
                    place[2] + 0.45,
                },
                .rot = qmul(askew, flat),
            };
            count += 1;
        }
        return out_pieces[0..count];
    }

    /// How the tree is turned from how it stood.
    fn turned(self: *const Fall) Quat {
        return quatFromAxisAngle(vec(-self.toward[1], self.toward[0], 0.0), self.lean_rad);
    }

    /// How large its blocks are still: 1 until they begin to go, then down to 0.
    fn sizeLeft(self: *const Fall) f32 {
        const down_s: f32 = self.down_s orelse return 1.0;
        return clamp01(1.0 - (down_s - lies_s) / fades_s);
    }
};

/// All trees that are falling.
pub const Falls = struct {
    allocator: Allocator,
    list: ArrayList(Fall) = .empty,

    pub fn init(allocator: Allocator) Falls {
        return .{ .allocator = allocator };
    }

    pub fn deinit(self: *Falls) void {
        self.clear();
        self.list.deinit(self.allocator);
    }

    /// Forgets them all, as when the world is left.
    pub fn clear(self: *Falls) void {
        for (self.list.items) |fall| {
            self.allocator.free(fall.cubes);
        }
        self.list.clearRetainingCapacity();
    }

    /// Forgets the trees of which nothing is left to be seen.
    pub fn forgetGone(self: *Falls) void {
        var which: usize = 0;
        while (which < self.list.items.len) {
            if (self.list.items[which].isGone()) {
                self.allocator.free(self.list.swapRemove(which).cubes);
            } else {
                which += 1;
            }
        }
    }

    /// Begins the fall that `edit` sets off, which is still to be done: the blocks of the tree are in the world yet.
    /// Returns whether there is any: over a stump nothing falls.
    pub fn begin(
        self: *Falls,
        world: *const world_sim.ServerWorld,
        edit: world_sim.Edit,
    ) Allocator.Error!bool {
        const cut: [3]i32 = edit.box.low;
        const built_ins: *const voxel.BuiltInBlocks = &world.block_registry.built_ins;
        var blocks: ArrayList(world_sim.TreeBlock) = .empty;
        defer blocks.deinit(self.allocator);
        try world.gatherTree(self.allocator, cut, &blocks);
        // Leaves that a neighbor has as well are still there after a tree has gone.
        const is_any_leaving: bool = for (blocks.items) |block| {
            if (!block.stays) {
                break true;
            }
        } else false;
        if (!is_any_leaving) {
            return false;
        }

        // The tree turns around the edge of its stump. Of a trunk two blocks wide, the cut is the block in the corner.
        const tree: flora.Plant = world.terrain_generator.treeAt(cut) orelse return false;
        const is_thick: bool = flora.isThickAt(tree, (_f32(cut[2] - tree.foot[2]) + 0.5) * voxel.block_m);
        const half_width_m: f32 = if (is_thick) voxel.block_m else 0.5 * voxel.block_m;
        const to_middle_m: f32 = half_width_m - 0.5 * voxel.block_m;
        const yaw_rad: f32 = edit.fallYaw();
        const toward: [2]f32 = .{ @sin(yaw_rad), @cos(yaw_rad) };
        const corner: [3]f64 = voxel.floorOf(cut);
        const hinge: [3]f64 = .{
            corner[0] + _f64(to_middle_m + toward[0] * half_width_m),
            corner[1] + _f64(to_middle_m + toward[1] * half_width_m),
            corner[2],
        };
        var filled: Filled = .{ .cut = cut };
        for (blocks.items) |block| {
            filled.placeOf(block.at).* = true;
        }

        var cubes: ArrayList(Cube) = .empty;
        errdefer cubes.deinit(self.allocator);
        var highest: i32 = cut[2];
        var highest_wood: i32 = cut[2];
        var lowest_leaves: i32 = cut[2] + _i32(Filled.height);
        var leaves: u16 = blocks.items[0].typ;
        for (blocks.items) |block| {
            highest = @max(highest, block.at[2]);
            if (built_ins.isTrunk(block.typ)) {
                highest_wood = @max(highest_wood, block.at[2]);
            } else {
                lowest_leaves = @min(lowest_leaves, block.at[2]);
                leaves = block.typ;
            }
            if (filled.isInside(block.at)) {
                continue;
            }
            const middle: [3]f64 = voxel.middleOf(block.at);
            const visual: entities_fx.BoxVisual =
                entities_fx.boxVisualForFace(world.block_registry, block.typ, .pos_x);
            // As green as it stood there, and darker inside the crown.
            const tone: Vec3 = if (built_ins.isLeaves(block.typ)) growth_tone.toneAt(.{
                @floatCast(@mod(middle[0], growth_tone.turn_m)),
                @floatCast(@mod(middle[1], growth_tone.turn_m)),
            }) else @splat(1.0);
            const shade: f32 = 1.0 - 0.45 * filled.closenessAt(block.at);
            try cubes.append(self.allocator, .{
                .from_hinge = .{
                    @floatCast(middle[0] - hinge[0]),
                    @floatCast(middle[1] - hinge[1]),
                    @floatCast(middle[2] - hinge[2]),
                },
                .tint = .{ tone[0] * shade, tone[1] * shade, tone[2] * shade },
                .layer = visual.layer,
            });
        }

        const trunk_m: f32 = _f32(highest_wood + 1 - cut[2]) * voxel.block_m;
        const drawn: []Cube = try cubes.toOwnedSlice(self.allocator);
        errdefer self.allocator.free(drawn);
        try self.list.append(self.allocator, .{
            .cut = cut,
            .hinge = hinge,
            .toward = toward,
            .height_m = _f32(highest + 1 - cut[2]) * voxel.block_m,
            .trunk_m = trunk_m,
            .bare_m = _f32(@min(lowest_leaves, highest) - cut[2]) * voxel.block_m,
            .resting_lean_rad = restingLean(world, hinge, toward, trunk_m),
            .cubes = drawn,
            .leaves = leaves,
            .is_dead = tree.kind == .dead_tree,
        });
        return true;
    }

    /// Makes the tree that came loose at `cut` this player's own.
    pub fn claim(self: *Falls, cut: [3]i32) void {
        for (self.list.items) |*fall| {
            if (eql(i32, &fall.cut, &cut)) {
                fall.is_ours = true;
            }
        }
    }

    /// Adds the blocks of all these trees to `out_boxes`, from `io_count` on, at places counted from `floating_origin`.
    pub fn emitBoxes(
        self: *const Falls,
        floating_origin: [3]i32,
        out_boxes: []entities_fx.OrientedBoxInstance,
        io_count: *usize,
    ) void {
        for (self.list.items) |*fall| {
            const turned: Quat = fall.turned();
            const half_m: f32 = 0.5 * voxel.block_m * fall.sizeLeft();
            const hinge: Vec = vec(
                @floatCast(fall.hinge[0] - _f64(floating_origin[0])),
                @floatCast(fall.hinge[1] - _f64(floating_origin[1])),
                @floatCast(fall.hinge[2] - _f64(floating_origin[2])),
            );
            for (fall.cubes) |cube| {
                if (io_count.* >= out_boxes.len) {
                    return;
                }
                const out: Vec = rotate(turned, vec(cube.from_hinge[0], cube.from_hinge[1], cube.from_hinge[2]));
                out_boxes[io_count.*] = .fromQuat(
                    .{ hinge[0] + out[0], hinge[1] + out[1], hinge[2] + out[2] },
                    @splat(half_m),
                    turned,
                    cube.tint,
                    cube.layer,
                );
                io_count.* += 1;
            }
        }
    }
};

/// Which way the tree falls that comes loose at `cut`, as the yaw of a view: straight away from `from`, where the
/// player stands, or as near to that as it finds a way between the other trunks.
pub fn wayDown(world: *const world_sim.ServerWorld, cut: [3]i32, from: [3]f64) f32 {
    const stump: [3]f64 = voxel.floorOf(cut);
    const away_east_m: f32 = @floatCast(stump[0] - from[0]);
    const away_north_m: f32 = @floatCast(stump[1] - from[1]);
    const away_rad: f32 = atan2Rad(away_east_m, away_north_m);
    const generator: *const terrain.TerrainGenerator = &world.terrain_generator;
    const tree: flora.Plant = generator.treeAt(cut) orelse return away_rad;
    const length_m: f32 = tree.length_m;

    // Straight away first, then by turns a little farther to the right and to the left, up to 55 degrees.
    const way_count: usize = 13;
    var ways: [way_count]f32 = undefined;
    for (&ways, 0..) |*way, which| {
        const aside_rad: f32 = 0.16 * _f32((which + 1) / 2);
        way.* = away_rad + (if (which % 2 == 0) aside_rad else -aside_rad);
    }
    var free_m: [way_count]f32 = @splat(length_m);
    var near: [256]flora.Plant = undefined;
    for (generator.treesAround(tree, zm.ceili(i32, length_m) + 1, &near)) |other| {
        // The generator knows nothing of what was felled already.
        const chest_height: i32 = other.foot[2] + voxel.blocks_per_m;
        const there: voxel.Block =
            world.getLoadedBlock(other.foot[0], other.foot[1], chest_height) orelse continue;
        if (!world.block_registry.built_ins.isTrunk(there.typ)) {
            continue;
        }
        const east_m: f32 = _f32(other.foot[0] - tree.foot[0]) * voxel.block_m;
        const north_m: f32 = _f32(other.foot[1] - tree.foot[1]) * voxel.block_m;
        for (ways, &free_m) |way, *free| {
            const ahead_m: f32 = east_m * @sin(way) + north_m * @cos(way);
            const aside_m: f32 = @abs(east_m * @cos(way) - north_m * @sin(way));
            if (ahead_m > 0.0 and aside_m < 0.6) {
                free.* = @min(free.*, ahead_m);
            }
        }
    }
    var best: usize = 0;
    for (free_m, 0..) |free, which| {
        if (free > free_m[best]) {
            best = which;
        }
    }
    return ways[best];
}

// ============================================================================
// Unit Tests
// ============================================================================

/// A world in which some trees have grown, each with the land around it.
const Woods = struct {
    blocks: voxel.BlockRegistry,
    item_reg: items.ItemRegistry,
    vfs: world_sim.VirtualFs,
    world: world_sim.ServerWorld,
    /// The square meter where the search for the next tree goes on.
    next_cell: i32 = 0,

    /// Where this world's trails start, in meters: in the woods around it grow trees of all kinds, young and old.
    const middle_m: [2]i32 = .{ -419, -361 };
    const side_m: i32 = 128;

    fn init(self: *Woods) !void {
        self.* = .{
            .blocks = try .initDefault(testing_allocator),
            .item_reg = items.ItemRegistry.init(testing_allocator),
            .vfs = .initMemory(testing_allocator),
            .world = undefined,
        };
        // It points at the two registries where they lie now.
        self.world = world_sim.ServerWorld.init(testing_allocator, 0x5A17_C0B12, &self.blocks, &self.item_reg);
    }

    fn deinit(self: *Woods) void {
        self.world.deinit();
        self.vfs.deinit();
        self.item_reg.deinit();
        self.blocks.deinit();
    }

    /// The next tree there, of `kind` or of any, with its land brought in.
    fn next(self: *Woods, kind: ?flora.Kind) !flora.Plant {
        while (self.next_cell < side_m * side_m) {
            const x_m: i32 = middle_m[0] - side_m / 2 + @rem(self.next_cell, side_m);
            const y_m: i32 = middle_m[1] - side_m / 2 + @divFloor(self.next_cell, side_m);
            self.next_cell += 1;
            const tree: flora.Plant = self.world.terrain_generator.plantAt(x_m, y_m, false) orelse continue;
            if (kind != null and kind != tree.kind) {
                continue;
            }
            // The next one is to stand somewhere else.
            self.next_cell += 97;
            const foot: [3]i32 = tree.foot;
            const low: voxel.ChunkPosition = .fromWorldPos(.{ foot[0] - 11, foot[1] - 11, foot[2] - 6 }, .lod_1);
            const high: voxel.ChunkPosition = .fromWorldPos(.{ foot[0] + 11, foot[1] + 11, foot[2] + 45 }, .lod_1);
            var chunk_pos: voxel.ChunkPosition = low;
            while (chunk_pos.world_x <= high.world_x) : (chunk_pos.world_x += voxel.chunk_size) {
                chunk_pos.world_y = low.world_y;
                while (chunk_pos.world_y <= high.world_y) : (chunk_pos.world_y += voxel.chunk_size) {
                    chunk_pos.world_z = low.world_z;
                    while (chunk_pos.world_z <= high.world_z) : (chunk_pos.world_z += voxel.chunk_size) {
                        _ = try self.world.getOrGenerateChunk(&self.vfs, chunk_pos);
                    }
                }
            }
            return tree;
        }
        return error.NoMoreTrees;
    }

    fn typeAt(self: *const Woods, at: [3]i32) u16 {
        const block: voxel.Block = self.world.getLoadedBlock(at[0], at[1], at[2]) orelse return 0;
        return block.typ;
    }

    /// The place of the block that comes `which`-th in `box`.
    fn placeIn(_: *const Woods, box: voxel.BlockBox, which: usize) [3]i32 {
        const across_y: usize = _usize(box.high[1] - box.low[1] + 1);
        const across_z: usize = _usize(box.high[2] - box.low[2] + 1);
        return .{
            box.low[0] + _i32(which / (across_y * across_z)),
            box.low[1] + _i32((which / across_z) % across_y),
            box.low[2] + _i32(which % across_z),
        };
    }

    /// All blocks of `box`, for the caller to free.
    fn typesIn(self: *const Woods, box: voxel.BlockBox) ![]const u16 {
        var count: usize = 1;
        for (box.low, box.high) |low, high| {
            count *= _usize(high - low + 1);
        }
        const types: []u16 = try testing_allocator.alloc(u16, count);
        for (types, 0..) |*typ, which| {
            typ.* = self.typeAt(self.placeIn(box, which));
        }
        return types;
    }

    /// The blocks of wood in one layer of a trunk.
    fn trunkBlocks(
        self: *const Woods,
        tree: flora.Plant,
        layer: i32,
        out_blocks: *[9][3]i32,
    ) []const [3]i32 {
        var count: usize = 0;
        for (0..9) |which| {
            const at: [3]i32 = .{ tree.foot[0] + _i32(which % 3) - 1, tree.foot[1] + _i32(which / 3) - 1, layer };
            if (self.blocks.built_ins.isTrunk(self.typeAt(at))) {
                out_blocks[count] = at;
                count += 1;
            }
        }
        return out_blocks[0..count];
    }

    /// Whether the ground, or a rock on it, touches the trunk from the side at `layer` or a little higher, as on a
    /// slope.
    fn isHeldBeside(self: *const Woods, tree: flora.Plant, layer: i32) bool {
        return for (0..75) |which| {
            const at: [3]i32 = .{
                tree.foot[0] + _i32(which % 5) - 2,
                tree.foot[1] + _i32((which / 5) % 5) - 2,
                layer + _i32(which / 25),
            };
            if (self.world.isFirm(at)) {
                break true;
            }
        } else false;
    }

    /// Takes a trunk's layer away, block by block, and sees to it that the tree stands until the last is gone. Returns
    /// where it came loose.
    fn cutThrough(self: *Woods, tree: flora.Plant, layer: i32) ![3]i32 {
        var buffer: [9][3]i32 = undefined;
        const wood: []const [3]i32 = self.trunkBlocks(tree, layer, &buffer);
        try expect(wood.len == 1 or wood.len == 4);
        for (wood, 1..) |at, taken| {
            const stroke: world_sim.Edit = self.world.strokeAt(at).?;
            try expectEqual(1, try self.world.apply(&self.vfs, stroke));
            const loose: ?[3]i32 = self.world.looseTreeAt(at);
            try expectEqual(taken == wood.len, loose != null);
        }
        return self.world.looseTreeAt(wood[0]).?;
    }
};

test "a tree stands by the last block of its trunk, and all of it comes down with that" {
    var woods: Woods = undefined;
    try woods.init();
    defer woods.deinit();
    var most_kept: u32 = 0;
    var tried: i32 = 0;
    var thick_count: u32 = 0;
    for (std.enums.values(flora.Kind)) |kind| {
        if (!kind.isTree()) {
            continue;
        }
        woods.next_cell = 0;
        var felled: u32 = 0;
        while (felled < 4) : (tried += 1) {
            const tree: flora.Plant = try woods.next(kind);
            // Every other one right at the ground, where nothing is left of the trunk.
            const layer: i32 = tree.foot[2] + (if (@mod(tried, 2) == 0) 0 else @mod(tried, 5));
            if (woods.isHeldBeside(tree, layer)) {
                continue;
            }
            felled += 1;
            thick_count += @intFromBool(tree.is_thick);
            const cut: [3]i32 = try woods.cutThrough(tree, layer);
            try expectEqual([3]i32{ tree.foot[0], tree.foot[1], layer }, cut);

            // All that this tree has over the cut goes, but for the leaves that a tree beside it has as well. The stump
            // stays, and so does every other block.
            const fell: world_sim.Edit = .fell(cut, woods.blocks.built_ins.oak_log, 1.0);
            const box: voxel.BlockBox = woods.world.reachOf(fell);
            const before: []const u16 = try woods.typesIn(box);
            defer testing_allocator.free(before);
            const gone: u32 = try woods.world.apply(&woods.vfs, fell);
            const after: []const u16 = try woods.typesIn(box);
            defer testing_allocator.free(after);
            const built_ins: *const voxel.BuiltInBlocks = &woods.blocks.built_ins;
            var gone_wood: u32 = 0;
            var gone_leaves: u32 = 0;
            var kept_leaves: u32 = 0;
            for (before, after, 0..) |was, is, place| {
                const at: [3]i32 = woods.placeIn(box, place);
                const part: flora.Part = if (at[2] >= layer) terrain.partAt(tree, at) else .nothing;
                if (part == .nothing or was == 0) {
                    try expectEqual(was, is);
                } else if (part == .wood) {
                    try expectEqual(0, is);
                    gone_wood += 1;
                } else if (is == 0) {
                    try expect(built_ins.isLeaves(was));
                    gone_leaves += 1;
                } else {
                    try expectEqual(was, is);
                    kept_leaves += @intFromBool(built_ins.isLeaves(is));
                }
            }
            try expectEqual(gone, gone_wood + gone_leaves);
            try expect(gone_wood >= 12);
            try expect(if (kind == .dead_tree) gone_leaves == 0 else gone_leaves >= 250);
            most_kept = @max(most_kept, kept_leaves);
            // A stump is no tree: another stroke lets nothing fall.
            try expectEqual(0, try woods.world.apply(&woods.vfs, fell));
        }
    }
    // Thin trunks and thick ones, of the seven kinds.
    try expect(thick_count >= 8 and thick_count <= 20);
    // Among so many, some crowns meet.
    try expect(most_kept > 20);
}

test "a trunk cut slantwise falls as well, and what somebody built of wood stays up" {
    var woods: Woods = undefined;
    try woods.init();
    defer woods.deinit();
    const wood: u16 = woods.blocks.built_ins.oak_log;
    var tree: flora.Plant = try woods.next(null);
    while (!flora.isThickAt(tree, 2.0) or woods.isHeldBeside(tree, tree.foot[2] + 3)) {
        tree = try woods.next(null);
    }
    // The western half of the trunk goes one layer higher than the eastern one: no layer is empty.
    const layer: i32 = tree.foot[2] + 3;
    var last: ?[3]i32 = null;
    var struck_count: u32 = 0;
    for ([_]i32{ layer, layer + 1 }) |up| {
        var buffer: [9][3]i32 = undefined;
        for (woods.trunkBlocks(tree, up, &buffer)) |at| {
            const is_western: bool = at[0] == tree.foot[0];
            if (is_western == (up == layer + 1)) {
                try expectEqual(null, if (last) |struck| woods.world.looseTreeAt(struck) else null);
                _ = try woods.world.apply(&woods.vfs, woods.world.strokeAt(at).?);
                last = at;
                struck_count += 1;
            }
        }
    }
    try expectEqual(4, struck_count);
    try expect(woods.world.looseTreeAt(last.?) != null);

    // Four blocks of wood in the air over the start, as somebody left them who took the lower ones away.
    const high_up: [3]i32 = .{ tree.foot[0], tree.foot[1], 900 };
    for (0..4) |which| {
        try woods.world.setBlock(&woods.vfs, high_up[0], high_up[1], high_up[2] + _i32(which), .fromType(wood));
    }
    _ = try woods.world.apply(&woods.vfs, woods.world.strokeAt(high_up).?);
    try expectEqual(null, woods.world.looseTreeAt(high_up));
}

test "a tree falls alike on a server that has none of its land loaded yet" {
    var near: Woods = undefined;
    try near.init();
    defer near.deinit();
    var far: Woods = undefined;
    try far.init();
    defer far.deinit();
    const tree: flora.Plant = try near.next(.oak);
    const cut: [3]i32 = .{ tree.foot[0], tree.foot[1], tree.foot[2] + 3 };
    const fell: world_sim.Edit = .fell(cut, near.blocks.built_ins.oak_log, 0.0);
    const gone: u32 = try near.world.apply(&near.vfs, fell);
    try expect(gone > 150);
    try expectEqual(gone, try far.world.apply(&far.vfs, fell));
}

test "a tree turns around the edge of its own stump, and a dead one is dry" {
    var woods: Woods = undefined;
    try woods.init();
    defer woods.deinit();
    var falls: Falls = .init(testing_allocator);
    defer falls.deinit();
    var is_met: [2]bool = .{ false, false };
    while (!is_met[0] or !is_met[1]) {
        const tree: flora.Plant = try woods.next(null);
        const cut: [3]i32 = .{ tree.foot[0], tree.foot[1], tree.foot[2] + 1 };
        var buffer: [9][3]i32 = undefined;
        const wood: []const [3]i32 = woods.trunkBlocks(tree, cut[2], &buffer);
        is_met[@intFromBool(wood.len == 4)] = true;
        // It falls to the north: over the middle of the trunk's northern side.
        try expect(try falls.begin(&woods.world, .fell(cut, woods.typeAt(cut), 0.0)));
        const hinge: [3]f64 = falls.list.items[falls.list.items.len - 1].hinge;
        const far_corner: [3]f64 = voxel.floorOf(wood[wood.len - 1]);
        try expectApproxEqAbs(0.5 * (voxel.floorOf(cut)[0] + far_corner[0]), hinge[0], 0.01);
        try expectApproxEqAbs(far_corner[1] + 0.5 * voxel.block_m, hinge[1], 0.01);
        try expectApproxEqAbs(voxel.heightOf(cut[2]), hinge[2], 0.01);
    }
    woods.next_cell = 0;
    const dead: flora.Plant = try woods.next(.dead_tree);
    try expect(try falls.begin(&woods.world, .fell(dead.foot, woods.typeAt(dead.foot), 0.0)));
    const fall: *const Fall = &falls.list.items[falls.list.items.len - 1];
    try expect(fall.is_dead and !falls.list.items[0].is_dead);
    try expectEqual(woods.blocks.built_ins.dead_log, fall.leaves);
    var pieces: [most_pieces]Piece = undefined;
    try expect(fall.breakUp(&pieces).len >= 3);
}

/// A floor of stone high up in the air, along +y from (0, 0), whose top is at 300 m.
fn layFloor(woods: *Woods, length: i32) !void {
    var y: i32 = -3;
    while (y < length) : (y += 1) {
        var x: i32 = -2;
        while (x <= 2) : (x += 1) {
            try woods.world.setBlock(&woods.vfs, x, y, 899, .fromType(woods.blocks.built_ins.stone));
        }
    }
}

test "a trunk comes to rest on the ground, in three seconds or so, at any frame rate" {
    var woods: Woods = undefined;
    try woods.init();
    defer woods.deinit();
    try layFloor(&woods, 40);
    // From a stump of one meter, a trunk of eight meters touches the ground with its end.
    const north: [2]f32 = .{ 0.0, 1.0 };
    const lean_rad: f32 = restingLean(&woods.world, .{ 0.0, 0.0, 301.0 }, north, 8.0);
    try expectApproxEqAbs(0.5 * pi + 0.125, lean_rad, 0.05);
    // Where the ground ends it hangs down.
    try expectEqual(farthest_lean_rad, restingLean(&woods.world, .{ 0.0, 0.0, 301.0 }, .{ 0.0, -1.0 }, 8.0));

    var times_s: [2]f32 = undefined;
    for ([_]f32{ 1.0 / 144.0, 1.0 / 15.0 }, &times_s) |frame_s, *time_s| {
        var fall: Fall = .{
            .cut = .{ 0, 0, 903 },
            .hinge = .{ 0.0, 0.0, 301.0 },
            .toward = north,
            .height_m = 9.0,
            .trunk_m = 8.0,
            .bare_m = 1.5,
            .resting_lean_rad = lean_rad,
            .cubes = &.{},
            .leaves = woods.blocks.built_ins.oak_leaves,
        };
        var frames: u32 = 0;
        try expectEqual(null, fall.nextToOpen());
        while (!fall.step(frame_s)) : (frames += 1) {
            try expect(frames < 2000);
        }
        time_s.* = _f32(frames + 1) * frame_s;
        try expect(fall.isDown());
        try expect(!fall.step(frame_s));

        // The way is open from the stump to the top, and all wood lies along it, over the ground.
        var opened: usize = 0;
        while (fall.nextToOpen()) |place| : (opened += 1) {
            try expect(place[2] >= 899 and place[2] <= 906);
            try expect(place[1] > 0 and place[1] < 30);
        }
        try expect(opened == 7);
        var pieces: [most_pieces]Piece = undefined;
        const wood: []const Piece = fall.breakUp(&pieces);
        try expect(wood.len >= 8);
        for (wood) |piece| {
            try expect(piece.place[2] > 300.0 and piece.place[2] < 302.0);
            try expect(piece.place[1] > 0.0 and piece.place[1] < 9.5);
            try expect(@abs(piece.place[0]) < 0.8);
            // The logs lie as the trunk does: nearly level, and toward the north.
            if (piece.size == .log) {
                const end: Vec = rotate(piece.rot, vec(1.0, 0.0, 0.0));
                try expect(end[1] > 0.98 and @abs(end[0]) < 0.01);
            }
        }
    }
    try expect(times_s[0] > 2.0 and times_s[0] < 4.5);
    try expectApproxEqAbs(times_s[0], times_s[1], 0.1);
}

test "the taller the tree, the more wood" {
    var counts: [3]usize = undefined;
    for ([_]f32{ 4.0, 7.0, 11.0 }, &counts) |length_m, *count| {
        const fall: Fall = .{
            .cut = .{ 0, 0, 0 },
            .hinge = .{ 0.0, 0.0, 0.0 },
            .toward = .{ 1.0, 0.0 },
            .height_m = length_m + 1.0,
            .trunk_m = length_m,
            .bare_m = 1.0,
            .resting_lean_rad = 1.6,
            .cubes = &.{},
            .leaves = 0,
        };
        var pieces: [most_pieces]Piece = undefined;
        count.* = fall.breakUp(&pieces).len;
    }
    try expect(counts[0] < counts[1] and counts[1] < counts[2]);
}

test "a tree falls away from whoever felled it, where the other trunks leave room" {
    var woods: Woods = undefined;
    try woods.init();
    defer woods.deinit();
    var straight: u32 = 0;
    var free: u32 = 0;
    const tries: usize = 24;
    for (0..tries) |which| {
        const tree: flora.Plant = try woods.next(null);
        const layer: i32 = tree.foot[2] + 3;
        const stump: [3]f64 = voxel.floorOf(.{ tree.foot[0], tree.foot[1], layer });
        const from_rad: f32 = _f32(which) * 2.0 * pi / _f32(tries);
        const from: [3]f64 = .{
            stump[0] - _f64(1.5 * @sin(from_rad)),
            stump[1] - _f64(1.5 * @cos(from_rad)),
            stump[2],
        };
        const way_rad: f32 = wayDown(&woods.world, .{ tree.foot[0], tree.foot[1], layer }, from);
        // Never back over whoever stands there.
        const aside: f32 = @cos(way_rad - from_rad);
        try expect(aside > 0.55);
        straight += @intFromBool(aside > 0.999);
        // On the way to where the tip will lie stands no wood, as far as the land there is loaded.
        var is_free: bool = true;
        var along_m: f32 = 1.2;
        while (along_m < tree.length_m) : (along_m += 0.3) {
            const at: [3]i32 = voxel.blockAt(.{
                stump[0] + _f64(along_m * @sin(way_rad)),
                stump[1] + _f64(along_m * @cos(way_rad)),
                stump[2],
            });
            is_free = is_free and !woods.blocks.built_ins.isTrunk(woods.typeAt(at));
        }
        free += @intFromBool(is_free);
    }
    try expect(straight >= 2 and straight < tries);
    try expect(free >= tries * 3 / 4);
}

test "a tree that falls is drawn from its own blocks, first where they stood, then on the ground" {
    var woods: Woods = undefined;
    try woods.init();
    defer woods.deinit();
    const tree: flora.Plant = try woods.next(.oak);
    const cut: [3]i32 = .{ tree.foot[0], tree.foot[1], tree.foot[2] + 3 };
    const fell: world_sim.Edit = .fell(cut, woods.blocks.built_ins.oak_log, 0.7);
    var falls: Falls = .init(testing_allocator);
    defer falls.deinit();
    try expect(try falls.begin(&woods.world, fell));
    const gone: u32 = try woods.world.apply(&woods.vfs, fell);
    try expect(!try falls.begin(&woods.world, fell));

    const fall: *Fall = &falls.list.items[0];
    fall.lean_rad = 0.0;
    var boxes: [3000]entities_fx.OrientedBoxInstance = undefined;
    var count: usize = 0;
    const origin_m: [3]i32 = .{
        @divFloor(cut[0], voxel.blocks_per_m),
        @divFloor(cut[1], voxel.blocks_per_m),
        @divFloor(cut[2], voxel.blocks_per_m),
    };
    falls.emitBoxes(origin_m, &boxes, &count);
    // The inside of the crown is left out.
    try expect(count > 200 and gone > 100);
    var empty_count: u32 = 0;
    for (boxes[0..count]) |box| {
        const middle: Vec3 = .{ box.center_pad[0], box.center_pad[1], box.center_pad[2] };
        const at: [3]i32 = voxel.blockAtLocal(origin_m, middle);
        // It stood in the middle of a block that is empty now, but for leaves that another tree has there as well.
        try expect(zm.distance(voxel.localMiddleOf(origin_m, at), middle) < 0.01);
        const is_empty: bool = woods.typeAt(at) == 0;
        try expect(is_empty or woods.blocks.built_ins.isLeaves(woods.typeAt(at)));
        empty_count += @intFromBool(is_empty);
        try expect(at[2] >= cut[2]);
    }
    try expect(empty_count > 100);

    falls.claim(cut);
    try expect(fall.is_ours);
    while (!fall.step(0.02)) {}
    count = 0;
    falls.emitBoxes(origin_m, &boxes, &count);
    var highest_m: f32 = -100.0;
    for (boxes[0..count]) |box| {
        highest_m = @max(highest_m, box.center_pad[2]);
    }
    try expect(highest_m < 5.0);
    // Then it goes, and nothing of it is kept.
    _ = fall.step(lies_s + fades_s + 0.1);
    falls.forgetGone();
    try expectEqual(0, falls.list.items.len);
}
