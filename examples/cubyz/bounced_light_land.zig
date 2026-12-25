//! examples/cubyz/bounced_light_land.zig - the game's land, as the rays of the light that bounces read it.
//!
//! Those rays (`src/forest_light.zig`) walk through a copy of the land in which a cube is open, stops light, or is
//! leaves, which let a part of it through. This file keeps the copy in step with what is DRAWN, so that the light and
//! the picture never contradict each other: it has each column of chunks in the detail that its meshes are drawn in,
//! and follows them with every change, a few chunks a frame, the nearest first.
//!
//! A chunk's cubes are read back from its faces, for of coarser land the main thread has nothing else. That works
//! because the mesher leaves out no face between two cubes of a chunk that differ: where there is none, two cubes side
//! by side are alike.
//!
//! PLACES. The light counts in blocks of full detail, from a block of the world that `zero` names: far from the world's
//! middle an f32 would no longer tell one block from the next.
//!
//! Nothing here asks the GPU, so the tests run without one.
//!
//! Part of the Cubyz example, licensed under GNU GPLv3 (see `examples/cubyz/LICENSE`).

const std = @import("std");
const Io = std.Io;
const Allocator = std.mem.Allocator;
const ArenaAllocator = std.heap.ArenaAllocator;
const ArrayList = std.ArrayList;
const Writer = Io.Writer;
const expect = std.testing.expect;
const expectEqual = std.testing.expectEqual;
const pdq = std.sort.pdq;
const testing_allocator = std.testing.allocator;
const Random = std.Random;

const cubyz_opts = @import("cubyz_opts");
const zm = @import("zm");
const _f32 = zm._f32;
const _i32 = zm._i32;
const _u32 = zm._u32;
const _usize = zm._usize;
const sqrt = zm.sqrt;
const Vec = zm.Vec;
const splat = zm.splat;
const vec = zm.vec;
const Vec3 = zm.Vec3;

const column_kernel = @import("column_kernel.zig");
const items = @import("items.zig");
const land_file = @import("land.zig");
const meshing = @import("meshing.zig");
const streaming = @import("streaming.zig");
const terrain = @import("terrain.zig");
const voxel = @import("voxel.zig");
const world_sim = @import("world_sim.zig");
/// The light's copy of the land. The client has it with all of the light, a test alone.
const copy = if (cubyz_opts.enable_client) @import("forest_light_host").land_copy else @import("forest_light_land");
const vr = copy.voxel_ray;

const BlockTextureLayer = meshing.BlockTextureLayer;
const CubeBox = copy.CubeBox;
const FaceData = meshing.FaceData;
const Kind = vr.Kind;
const Place = vr.Place;

/// The light has the five finest of the game's six levels of detail: 512 m around the player and more. Its rays go
/// 200 m, from places up to 170 m away.
pub const ring_count: u32 = 5;
/// Room for so many chunks that are neither all open nor all solid: twice as many as were ever needed. In six places,
/// woods, mountains and lakes, seen as far as the game goes, there were 324 to 471 (Dec 25).
const most_records: u32 = 1024;

/// The place from which the light counts is a whole number of the coarsest ring's chunks, and of the points of every
/// level, so that all begin there.
const zero_step: i32 = 1024;
/// So many blocks from there, an f32 still tells places apart that lie a hundredth of a block from each other.
const farthest_from_zero: i32 = 1 << 16;

const side: usize = voxel.chunk_size;
/// The chunks that a ring's table has room for: along x and y, and one over another.
const chunks_across: i32 = vr.table_width;
const layers: i32 = vr.table_height;
const columns_per_ring: usize = vr.table_width * vr.table_width;

/// What light does at a block, by its picture.
fn kindOf(layer: BlockTextureLayer) Kind {
    return switch (layer) {
        .water, .glass, .torch => .open,
        .oak_leaves, .spruce_needles, .birch_leaves, .pine_needles, .maple_leaves => .leaves,
        .berry_bush, .fern, .reed, .reed_tips, .oak_fence => .leaves,
        else => .solid,
    };
}

// ---- A chunk's cubes, read back from its faces ----

/// The cubes of a chunk that have something in common: a row along x in each number, by z and y.
const Cubes = [side][side]u32;
const no_cubes: Cubes = @splat(@splat(0));

/// `seeds`, and all cubes of a row that can be reached from them through those in `through`.
fn spreadAlongRow(seeds: u32, through: u32) u32 {
    var upward: u32 = seeds;
    var downward: u32 = seeds;
    var free_upward: u32 = through;
    var free_downward: u32 = through;
    inline for (.{ 1, 2, 4, 8, 16 }) |step| {
        upward |= free_upward & (upward << step);
        downward |= free_downward & (downward >> step);
        free_upward &= free_upward << step;
        free_downward &= free_downward >> step;
    }
    return upward | downward;
}

/// Lets `cubes` spread from cube to cube to all in `through` that they can reach.
fn spread(cubes: *Cubes, through: *const Cubes) void {
    var has_grown: bool = true;
    while (has_grown) {
        has_grown = false;
        for (0..2 * side * side) |step| {
            // Once from the lowest row to the highest, once back.
            const goes_back: bool = step >= side * side;
            const row: usize = if (goes_back) 2 * side * side - 1 - step else step;
            const z: usize = row / side;
            const y: usize = row % side;
            const old: u32 = cubes[z][y];
            var seeds: u32 = old;
            if (goes_back) {
                seeds |= if (z + 1 < side) cubes[z + 1][y] & through[z][y] else 0;
                seeds |= if (y + 1 < side) cubes[z][y + 1] & through[z][y] else 0;
            } else {
                seeds |= if (z > 0) cubes[z - 1][y] & through[z][y] else 0;
                seeds |= if (y > 0) cubes[z][y - 1] & through[z][y] else 0;
            }
            if (seeds != 0) {
                cubes[z][y] = spreadAlongRow(seeds, through[z][y]);
                has_grown = has_grown or cubes[z][y] != old;
            }
        }
    }
}

/// The mean color of each picture that a face may have, by its layer: red, green and blue, as linear light.
pub const LayerColors = [BlockTextureLayer.layer_count]Vec;

/// WHAT A CHUNK'S FACES SAY of its cubes, and of the colors of its blocks.
const Reading = struct {
    /// The cubes that have a face, by what light does there.
    solid: Cubes,
    leaves: Cubes,
    open: Cubes,
    /// The cubes before a face of something that stops light: no such thing themselves.
    before_solid: Cubes,
    /// The cubes before any other face: where they have no face of their own, there is air.
    before_clear: Cubes,
    /// The cubes of the lowest layer whose underside is seen.
    undersides: [side]u32,
    /// The colors of the faces in each block of 4 x 4 x 4 cubes, added up, and how many those are.
    color_sums: [vr.blocks_per_chunk]Vec,
    face_counts: [vr.blocks_per_chunk]f32,

    kinds: [vr.cubes_per_chunk]Kind,
    colors: [vr.blocks_per_chunk]u32,
    /// Whether there is something solid right under the chunk, as far as it can tell.
    is_solid_under: bool,

    /// Fills `kinds`, `colors` and `is_solid_under` from a mesh that has a face.
    fn read(
        self: *Reading,
        mesh: *const meshing.ChunkMeshEntry,
        colors: *const LayerColors,
    ) void {
        self.solid = no_cubes;
        self.leaves = no_cubes;
        self.open = no_cubes;
        self.before_solid = no_cubes;
        self.before_clear = no_cubes;
        self.undersides = @splat(0);
        self.color_sums = @splat(@splat(0.0));
        self.face_counts = @splat(0.0);
        for (mesh.opaque_faces.items) |face| {
            self.note(face, colors);
        }
        for (mesh.transparent_faces.items) |face| {
            self.note(face, colors);
        }

        // What no face tells anything of is like the cube beside it.
        var untold: Cubes = undefined;
        for (0..side) |z| {
            for (0..side) |y| {
                const told: u32 = self.solid[z][y] | self.leaves[z][y] | self.open[z][y];
                untold[z][y] = ~(told | self.before_solid[z][y] | self.before_clear[z][y]);
            }
        }
        spread(&self.solid, &untold);
        for (0..side) |z| {
            for (0..side) |y| {
                const air: u32 = self.open[z][y] | (self.before_clear[z][y] & ~self.leaves[z][y]);
                untold[z][y] = (untold[z][y] | self.before_solid[z][y]) & ~(self.solid[z][y] | air);
            }
        }
        spread(&self.leaves, &untold);

        for (&self.kinds, 0..) |*kind, index| {
            const row: usize = index / side;
            const cube: u32 = @as(u32, 1) << @intCast(index % side);
            const is_solid: bool = self.solid[row / side][row % side] & cube != 0;
            const is_leaves: bool = self.leaves[row / side][row % side] & cube != 0;
            kind.* = if (is_solid) .solid else if (is_leaves) .leaves else .open;
        }
        self.is_solid_under = for (self.solid[0], self.undersides) |lowest, seen| {
            if (lowest & ~seen != 0) {
                break true;
            }
        } else false;
        self.writeColors();
    }

    fn note(self: *Reading, face: FaceData, colors: *const LayerColors) void {
        const layer: BlockTextureLayer = @fromBackingInt(face.unpackTextureLayer());
        const kind: Kind = kindOf(layer);
        const color: Vec = colors[@backingInt(layer)];
        const corner: [3]u5 = face.unpackLocalPos();
        const quad: [2]u5 = face.unpackQuadSize();
        const direction: voxel.Neighbor = face.unpackDir();
        const delta: [3]i32 = direction.delta();
        // How many cubes the face covers along x, y and z.
        const extent: [3]u32 = switch (direction) {
            .up, .down => .{ quad[0], quad[1], 1 },
            .pos_x, .neg_x => .{ 1, quad[0], quad[1] },
            .pos_y, .neg_y => .{ quad[0], 1, quad[1] },
        };
        const row: u32 = ((@as(u32, 1) << @intCast(extent[0])) - 1) << corner[0];
        const row_before: u32 = switch (direction) {
            .pos_x => row << 1,
            .neg_x => row >> 1,
            else => row,
        };
        const same_kind: *Cubes = switch (kind) {
            .solid => &self.solid,
            .leaves => &self.leaves,
            .open => &self.open,
        };
        const before: *Cubes = if (kind == .solid) &self.before_solid else &self.before_clear;
        for (0..extent[2]) |up| {
            for (0..extent[1]) |along_y| {
                const z: usize = corner[2] + up;
                const y: usize = corner[1] + along_y;
                same_kind[z][y] |= row;
                const z_before: i32 = _i32(z) + delta[2];
                const y_before: i32 = _i32(y) + delta[1];
                const is_inside: bool = @min(z_before, y_before) >= 0 and @max(z_before, y_before) < side;
                if (is_inside) {
                    before[_usize(z_before)][_usize(y_before)] |= row_before;
                } else if (direction == .down) {
                    self.undersides[y] |= row;
                }
                for (0..extent[0]) |along_x| {
                    const block: u32 = vr.blockIndex(_u32(corner[0] + along_x), _u32(y), _u32(z));
                    self.color_sums[block] += color;
                    self.face_counts[block] += 1.0;
                }
            }
        }
    }

    /// A block has the mean color of its faces. One without a face is not seen from this chunk; from another, whose
    /// mesh has none either there, it has the chunk's mean color.
    fn writeColors(self: *Reading) void {
        var sum: Vec = @splat(0.0);
        var count: f32 = 0.0;
        for (self.color_sums, self.face_counts) |block_sum, block_count| {
            sum += block_sum;
            count += block_count;
        }
        const mean: u32 = vr.packColor(sum * splat(1.0 / count));
        for (&self.colors, self.color_sums, self.face_counts) |*color, block_sum, block_count| {
            color.* = if (block_count > 0.0) vr.packColor(block_sum * splat(1.0 / block_count)) else mean;
        }
    }
};

// ---- The land around the player ----

/// A column of chunks of one ring, in the copy and among the meshes.
const Column = struct {
    /// Where it lies, in chunks of its ring from the light's zero.
    x: i32 = 0,
    y: i32 = 0,
    /// Whether the copy has it, and the revisions of the meshes it was made from: by a layer's place in the ring's
    /// table, 0 for one that had no mesh.
    is_there: bool = false,
    revisions: [vr.table_height]u64 = @splat(0),
    /// Of the same layers, those that are solid right under their lowest cubes.
    solid_under: u32 = 0,

    /// What the last look at the meshes found: whether it is drawn, and its lowest chunk.
    is_drawn: bool = false,
    lowest_layer: i32 = 0,
    /// Whether the copy has to be brought up to date.
    is_stale: bool = false,
};

/// A column that is stale, and how far from the player its middle lies, in blocks.
const Work = struct {
    ring: u32,
    number: usize,
    away: f32,

    fn isFarther(_: void, first: Work, second: Work) bool {
        return first.away > second.away;
    }
};

/// A layer's place in a ring's table.
fn placeInTable(layer: i32) u5 {
    return @intCast(layer & (layers - 1));
}

/// The number of the column at `x` and `y` among those of its ring.
fn numberOf(x: i32, y: i32) usize {
    return _usize((x & (chunks_across - 1)) + chunks_across * (y & (chunks_across - 1)));
}

/// Whether the column at `x` and `y` has a place in the table of a ring that begins at `first`.
fn isInWindow(first: Place, x: i32, y: i32) bool {
    return x >= first.x and x < first.x + chunks_across and y >= first.y and y < first.y + chunks_across;
}

/// The first of `count` chunks around `at`, a place in blocks: their middle lies between two groups of `step`, where
/// that is nearest.
fn windowStart(at: i32, width: i32, step: i32, count: i32) i32 {
    const group: i32 = width * step;
    return @divFloor(at + @divExact(group, 2), group) * step - @divExact(count, 2);
}

/// The cubes of some chunks, from the lowest to the highest.
fn cubesOf(lowest: Place, highest: Place) CubeBox {
    const width: i32 = voxel.chunk_size;
    return .{
        .low = .{ .x = lowest.x * width, .y = lowest.y * width, .z = lowest.z * width },
        .high = .{
            .x = highest.x * width + width - 1,
            .y = highest.y * width + width - 1,
            .z = highest.z * width + width - 1,
        },
    };
}

/// The cubes of the finest ring in the place of some cubes of `ring`.
fn inFinest(ring: u32, box: CubeBox) CubeBox {
    const shift: u5 = @intCast(ring);
    const last: i32 = (@as(i32, 1) << shift) - 1;
    const drop: i32 = vr.ringDrop(ring);
    return .{
        .low = .{
            .x = box.low.x << shift,
            .y = box.low.y << shift,
            .z = (box.low.z << shift) - drop,
        },
        .high = .{
            .x = (box.high.x << shift) + last,
            .y = (box.high.y << shift) + last,
            .z = (box.high.z << shift) + last - drop,
        },
    };
}

pub const LightLand = struct {
    gpa: Allocator,
    /// The copy itself. Its `writes` are what the GPU does not have yet.
    land: copy.Land,
    layer_colors: LayerColors,
    /// The block of the world from which the light counts.
    zero: [3]i32 = .{ 0, 0, 0 },
    /// By ring, and by y and x as in the ring's table.
    columns: *[ring_count][columns_per_ring]Column,
    /// The stale columns, the nearest last.
    work: ArrayList(Work) = .empty,
    /// `MeshStorage.next_revision` at the last look at the meshes.
    seen_revision: u64 = 0,
    reading: *Reading,
    /// WHERE CUBES CAME OR WENT, in cubes of the finest ring, and where land came into sight that no ring had. Whoever
    /// has told the light of it empties the list.
    changes: ArrayList(CubeBox) = .empty,
    /// Whether the copy has had all that is drawn, since it began or since the player came to another land. Until then
    /// the light has little to go by, and nothing is told as a change.
    is_whole: bool = false,
    /// Whether some land had no room.
    is_full: bool = false,
    /// Whether the copy has a column that is not drawn any more.
    has_leaving: bool = false,

    pub fn init(gpa: Allocator, layer_colors: LayerColors) Allocator.Error!LightLand {
        var land: copy.Land = try .init(gpa, .{ .ring_count = ring_count, .most_records = most_records });
        errdefer land.deinit();
        const columns: *[ring_count][columns_per_ring]Column = try gpa.create([ring_count][columns_per_ring]Column);
        errdefer gpa.destroy(columns);
        columns.* = @splat(@splat(.{}));
        const reading: *Reading = try gpa.create(Reading);
        return .{ .gpa = gpa, .land = land, .layer_colors = layer_colors, .columns = columns, .reading = reading };
    }

    pub fn deinit(self: *LightLand) void {
        self.gpa.destroy(self.reading);
        self.gpa.destroy(self.columns);
        self.changes.deinit(self.gpa);
        self.work.deinit(self.gpa);
        self.land.deinit();
        self.* = undefined;
    }

    /// Brings the copy nearer to what is drawn: columns are read, the nearest first, until `most_chunks` chunks have
    /// been, or a few more. One takes 0.06 to 0.09 ms on Simon's laptop. Called once a frame, after `Land.tidy`, which
    /// says what is drawn. `eye` is the block that the player's eye is in.
    pub fn follow(
        self: *LightLand,
        meshes: *const meshing.MeshStorage,
        eye: [3]i32,
        most_chunks: u32,
    ) Allocator.Error!void {
        const is_far_from_zero: bool =
            @max(@abs(eye[0] - self.zero[0]), @abs(eye[1] - self.zero[1])) > farthest_from_zero;
        if (is_far_from_zero) {
            try self.countFrom(.{
                @divFloor(eye[0], zero_step) * zero_step,
                @divFloor(eye[1], zero_step) * zero_step,
                0,
            });
        }
        const has_moved: bool = try self.moveWindows(eye);
        if (has_moved and !self.hasColumn()) {
            self.is_whole = false;
        }
        if (has_moved or meshes.next_revision != self.seen_revision) {
            try self.look(meshes, eye);
            self.seen_revision = meshes.next_revision;
        }

        var chunks_left: u32 = most_chunks;
        while (chunks_left > 0) {
            const next: Work = self.work.pop() orelse break;
            const chunks_read: u32 = self.bringUpToDate(meshes, next) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.LandFull => {
                    // All that is left lies farther away.
                    self.is_full = true;
                    try self.forget(next.ring, next.number);
                    self.work.clearRetainingCapacity();
                    break;
                },
            };
            chunks_left -|= @max(chunks_read, 1);
        }
        // What is drawn no longer goes only now, when what is drawn in its place is there.
        if (self.has_leaving and self.work.items.len == 0) {
            for (self.columns, 0..) |*ring_columns, ring| {
                for (ring_columns, 0..) |*column, number| {
                    if (column.is_there and !column.is_drawn) {
                        try self.forget(_u32(ring), number);
                    }
                }
            }
            self.has_leaving = false;
        }
        if (!self.is_whole) {
            self.is_whole = self.work.items.len == 0 and self.hasColumn();
        }
    }

    /// THE WAY FROM THE GAME'S PLACES TO THE LIGHT'S: a place in meters from the floating origin, times the blocks in a
    /// meter, and this added.
    pub fn offsetFrom(self: *const LightLand, floating_origin: [3]i32) Vec {
        return vec(
            _f32(floating_origin[0] * voxel.blocks_per_m - self.zero[0]),
            _f32(floating_origin[1] * voxel.blocks_per_m - self.zero[1]),
            _f32(floating_origin[2] * voxel.blocks_per_m - self.zero[2]),
        );
    }

    fn hasColumn(self: *const LightLand) bool {
        for (self.columns) |*ring_columns| {
            for (ring_columns) |*column| {
                if (column.is_there) {
                    return true;
                }
            }
        }
        return false;
    }

    /// Lets the light count from another block, and begins the copy anew.
    fn countFrom(self: *LightLand, zero: [3]i32) Allocator.Error!void {
        for (self.columns, 0..) |*ring_columns, ring| {
            for (ring_columns, 0..) |*column, number| {
                if (column.is_there) {
                    try self.forget(_u32(ring), number);
                }
            }
        }
        self.zero = zero;
    }

    fn forget(self: *LightLand, ring: u32, number: usize) Allocator.Error!void {
        const column: *Column = &self.columns[ring][number];
        const first_layer: i32 = self.land.firstChunk(ring).z;
        for (0..vr.table_height) |layer| {
            try self.land.forgetChunk(ring, .{ .x = column.x, .y = column.y, .z = first_layer + _i32(layer) });
        }
        column.* = .{};
    }

    /// Lets every ring's table go with the player, as the levels of the land do (`Streaming.follow`). Returns whether
    /// one has moved.
    fn moveWindows(self: *LightLand, eye: [3]i32) Allocator.Error!bool {
        const at: [3]i32 = .{ eye[0] - self.zero[0], eye[1] - self.zero[1], eye[2] - self.zero[2] };
        var has_moved: bool = false;
        for (self.columns, 0..) |*ring_columns, ring| {
            const width: i32 = @as(i32, voxel.chunk_size) << @intCast(ring);
            const old: Place = self.land.firstChunk(_u32(ring));
            const first: Place = .{
                .x = windowStart(at[0], width, 2, chunks_across),
                .y = windowStart(at[1], width, 2, chunks_across),
                .z = windowStart(at[2], width, 4, layers),
            };
            if (first.eql(old)) {
                continue;
            }
            has_moved = true;
            try self.land.moveWindow(_u32(ring), first);
            for (ring_columns) |*column| {
                if (!column.is_there) {
                    continue;
                }
                if (!isInWindow(first, column.x, column.y)) {
                    column.* = .{};
                } else if (first.z != old.z) {
                    // Some layers have gone; others have come and are not in the copy yet.
                    for (0..vr.table_height) |layer| {
                        const layer_now: i32 = first.z + _i32(layer);
                        if (layer_now < old.z or layer_now >= old.z + layers) {
                            column.revisions[placeInTable(layer_now)] = 0;
                        }
                    }
                    column.is_stale = true;
                }
            }
        }
        return has_moved;
    }

    /// Where a chunk of the world lies, in chunks of its ring from the light's zero.
    fn chunkAt(self: *const LightLand, pos: voxel.ChunkPosition) Place {
        const width: i32 = pos.chunkWidthBlocks();
        return .{
            .x = @divExact(pos.world_x - self.zero[0], width),
            .y = @divExact(pos.world_y - self.zero[1], width),
            .z = @divExact(pos.world_z - self.zero[2], width),
        };
    }

    fn positionOf(self: *const LightLand, ring: u32, chunk: Place) voxel.ChunkPosition {
        const voxel_size: u31 = @as(u31, 1) << @intCast(ring);
        const width: i32 = @as(i32, voxel.chunk_size) * voxel_size;
        return .{
            .world_x = self.zero[0] + chunk.x * width,
            .world_y = self.zero[1] + chunk.y * width,
            .world_z = self.zero[2] + chunk.z * width,
            .voxel_size = voxel_size,
        };
    }

    /// Finds out which columns are drawn, and which of them the copy does not have as they are.
    fn look(
        self: *LightLand,
        meshes: *const meshing.MeshStorage,
        eye: [3]i32,
    ) Allocator.Error!void {
        for (self.columns) |*ring_columns| {
            for (ring_columns) |*column| {
                column.is_drawn = false;
            }
        }
        var entry_iter: meshing.MeshStorage.EntryMap.ValueIterator = meshes.entries.valueIterator();
        while (entry_iter.next()) |entry_ptr| {
            const mesh: *const meshing.ChunkMeshEntry = entry_ptr.*;
            const ring: u32 = @ctz(mesh.pos.voxel_size);
            if (mesh.is_hidden or ring >= ring_count) {
                continue;
            }
            const chunk: Place = self.chunkAt(mesh.pos);
            const first: Place = self.land.firstChunk(ring);
            if (!isInWindow(first, chunk.x, chunk.y)) {
                continue;
            }
            const column: *Column = &self.columns[ring][numberOf(chunk.x, chunk.y)];
            column.lowest_layer = if (column.is_drawn) @min(column.lowest_layer, chunk.z) else chunk.z;
            column.is_drawn = true;
            column.x = chunk.x;
            column.y = chunk.y;
            const has_place: bool = chunk.z >= first.z and chunk.z < first.z + layers;
            if (has_place and column.revisions[placeInTable(chunk.z)] != mesh.revision) {
                column.is_stale = true;
            }
        }

        self.work.clearRetainingCapacity();
        self.has_leaving = false;
        for (self.columns, 0..) |*ring_columns, ring| {
            const half: i32 = @divExact(@as(i32, voxel.chunk_size), 2) << @intCast(ring);
            for (ring_columns, 0..) |*column, number| {
                if (!column.is_drawn) {
                    self.has_leaving = self.has_leaving or column.is_there;
                    column.is_stale = false;
                    continue;
                }
                if (column.is_stale or !column.is_there) {
                    const off_x: f32 = _f32((2 * column.x + 1) * half + self.zero[0] - eye[0]);
                    const off_y: f32 = _f32((2 * column.y + 1) * half + self.zero[1] - eye[1]);
                    const away: f32 = sqrt(off_x * off_x + off_y * off_y);
                    try self.work.append(self.gpa, .{ .ring = _u32(ring), .number = number, .away = away });
                }
            }
        }
        pdq(Work, self.work.items, {}, Work.isFarther);
    }

    /// Whether another ring has the land in the middle of a column.
    fn isInOtherRing(self: *const LightLand, ring: u32, column: *const Column) bool {
        const half: i32 = @divExact(@as(i32, voxel.chunk_size), 2) << @intCast(ring);
        for (self.columns, 0..) |*ring_columns, other| {
            const width: i32 = @as(i32, voxel.chunk_size) << @intCast(other);
            const x: i32 = @divFloor((2 * column.x + 1) * half, width);
            const y: i32 = @divFloor((2 * column.y + 1) * half, width);
            const there: *const Column = &ring_columns[numberOf(x, y)];
            if (other != ring and there.is_there and there.x == x and there.y == y) {
                return true;
            }
        }
        return false;
    }

    /// Gives the copy a column as it is drawn now, and returns how many of its chunks had to be read.
    fn bringUpToDate(
        self: *LightLand,
        meshes: *const meshing.MeshStorage,
        work: Work,
    ) copy.Error!u32 {
        const ring: u32 = work.ring;
        const column: *Column = &self.columns[ring][work.number];
        const comes_into_sight: bool = !column.is_there and !self.isInOtherRing(ring, column);
        const first_layer: i32 = self.land.firstChunk(ring).z;
        var highest_layer: ?i32 = null;
        var chunks_read: u32 = 0;
        var is_solid_over: bool = false;
        var layer: i32 = first_layer + layers;
        while (layer > first_layer) {
            layer -= 1;
            const chunk: Place = .{ .x = column.x, .y = column.y, .z = layer };
            const place: u5 = placeInTable(layer);
            const bit: u32 = @as(u32, 1) << place;
            const mesh: ?*const meshing.ChunkMeshEntry = meshes.entries.get(self.positionOf(ring, chunk));
            const has_faces: bool = if (mesh) |found|
                found.opaque_faces.items.len + found.transparent_faces.items.len > 0
            else
                false;
            if (!has_faces) {
                // All of it is alike, and like what lies over it. Under the lowest chunk nobody has looked: ground.
                const is_solid: bool = is_solid_over or layer < column.lowest_layer;
                const whole: u32 = if (is_solid) vr.entry_solid else vr.entry_open;
                const known: u32 = self.land.entry(ring, chunk);
                if (known == vr.entry_absent) {
                    try self.land.setWhole(ring, chunk, whole);
                } else if (known != whole) {
                    @memset(&self.reading.kinds, if (is_solid) .solid else .open);
                    try self.setChunk(ring, chunk);
                }
                column.solid_under = if (is_solid) column.solid_under | bit else column.solid_under & ~bit;
            } else if (column.revisions[place] != mesh.?.revision) {
                self.reading.read(mesh.?, &self.layer_colors);
                highest_layer = highest_layer orelse layer;
                try self.setChunk(ring, chunk);
                const is_solid_under: bool = self.reading.is_solid_under;
                column.solid_under = if (is_solid_under) column.solid_under | bit else column.solid_under & ~bit;
                chunks_read += 1;
            }
            column.revisions[place] = if (mesh) |found| found.revision else 0;
            is_solid_over = column.solid_under & bit != 0;
        }
        column.is_there = true;
        column.is_stale = false;
        if (comes_into_sight and self.is_whole) {
            const lowest: Place = .{ .x = column.x, .y = column.y, .z = column.lowest_layer };
            const highest: Place = .{ .x = column.x, .y = column.y, .z = highest_layer orelse column.lowest_layer };
            try self.changes.append(self.gpa, inFinest(ring, cubesOf(lowest, highest)));
        }
        return chunks_read;
    }

    /// Puts what was read into the copy, and notes which cubes have come or gone. A chunk that was not in the copy is
    /// no change: its land was there all along, in another detail or out of reach.
    fn setChunk(self: *LightLand, ring: u32, chunk: Place) copy.Error!void {
        const reading: *const Reading = self.reading;
        const difference: CubeBox =
            try self.land.setChunk(ring, chunk, &reading.kinds, &reading.colors) orelse return;
        try self.changes.append(self.gpa, inFinest(ring, difference));
    }
};

// ============================================================================
// Tests
// ============================================================================

const test_seed: u64 = 0x5A17_C0B12;
/// Where the known world starts, in blocks.
const test_start = [2]i32{ -304 * voxel.blocks_per_m, 304 * voxel.blocks_per_m };

/// Each picture has a color of its own, whose roots are whole bytes, so that the copy keeps it as it is.
fn testColor(layer: usize) u32 {
    return 0x01_0000 * _u32(5 * layer + 3) + 0x100 * _u32(3 * layer + 40) + _u32(250 - 6 * layer);
}

fn testColors() LayerColors {
    var colors: LayerColors = undefined;
    for (&colors, 0..) |*color, layer| {
        color.* = vr.unpackColor(testColor(layer));
    }
    return colors;
}

/// The blocks of a box, one after another.
const BlocksOf = struct {
    box: voxel.BlockBox,
    number: i32 = 0,

    fn next(self: *BlocksOf) ?[3]i32 {
        const wide: i32 = self.box.high[0] - self.box.low[0] + 1;
        const deep: i32 = self.box.high[1] - self.box.low[1] + 1;
        const x: i32 = @mod(self.number, wide);
        const y: i32 = @mod(@divFloor(self.number, wide), deep);
        const z: i32 = @divFloor(self.number, wide * deep);
        if (self.box.low[2] + z > self.box.high[2]) {
            return null;
        }
        self.number += 1;
        return .{ self.box.low[0] + x, self.box.low[1] + y, self.box.low[2] + z };
    }
};

/// The land around a player as `ClientApp` keeps it, and the light's copy of it.
const Hike = struct {
    blocks: voxel.BlockRegistry,
    item_reg: items.ItemRegistry,
    vfs: world_sim.VirtualFs,
    world: world_sim.ServerWorld,
    meshes: meshing.MeshStorage,
    land: land_file.Land,
    light_land: LightLand,
    room: []u8,
    eye: [3]i32 = .{ 0, 0, 0 },

    fn init(self: *Hike) !void {
        var blocks: voxel.BlockRegistry = try .initDefault(testing_allocator);
        errdefer blocks.deinit();
        var meshes: meshing.MeshStorage = try .init(testing_allocator);
        errdefer meshes.deinit();
        var light_land: LightLand = try .init(testing_allocator, testColors());
        errdefer light_land.deinit();
        self.* = .{
            .blocks = blocks,
            .item_reg = items.ItemRegistry.init(testing_allocator),
            .vfs = .initMemory(testing_allocator),
            .world = undefined,
            .meshes = meshes,
            .land = land_file.Land.init(testing_allocator),
            .light_land = light_land,
            .room = try testing_allocator.alloc(u8, column_kernel.most_output),
        };
        // It points at the two registries where they lie now.
        self.world = world_sim.ServerWorld.init(testing_allocator, test_seed, &self.blocks, &self.item_reg);
    }

    fn deinit(self: *Hike) void {
        testing_allocator.free(self.room);
        self.light_land.deinit();
        self.land.deinit();
        self.meshes.deinit();
        self.world.deinit();
        self.vfs.deinit();
        self.item_reg.deinit();
        self.blocks.deinit();
    }

    /// Lets the player stand at a place, with the land right around it, and the copy follow.
    fn arriveAt(self: *Hike, place: [2]i32) !void {
        const ground: i32 = self.world.terrain_generator.sampleColumn(place[0], place[1]).surface_height;
        self.eye = .{ place[0], place[1], ground + 5 };
        try self.land.columns.follow(self.eye, 500.0);
        try self.land.tidy(&self.world, &self.vfs, &self.meshes);
        try self.land.buildAtOnce(&self.world, &self.vfs, &self.meshes, place[0], place[1], self.room);
        try self.catchUp();
    }

    /// Builds one column and hands it over.
    fn bring(self: *Hike, column: voxel.ChunkPosition) !void {
        try expect(try self.land.columns.takeWish(column));
        const wish: streaming.Wish = .{ .column = column };
        var arena_state: ArenaAllocator = .init(testing_allocator);
        defer arena_state.deinit();
        var writer: Writer = .fixed(self.room);
        try column_kernel.buildColumn(arena_state.allocator(), land_file.headerOf(test_seed, wish), &.{}, &writer);
        try expect(try self.land.settle(&self.world, &self.vfs, &self.meshes, wish, writer.buffered()));
        try self.catchUp();
    }

    /// Whether some ring has the land where the eye is.
    fn hasLandAtEye(self: *const Hike) bool {
        const place: Place = self.placeOf(self.eye);
        return for (0..ring_count) |ring| {
            const shift: u5 = @intCast(ring);
            const cube: Place = .{ .x = place.x >> shift, .y = place.y >> shift, .z = place.z >> shift };
            if (self.light_land.land.kindAt(_u32(ring), cube) != null) {
                break true;
            }
        } else false;
    }

    /// Lets frames go by until the meshes fit the land, and the copy the meshes. In none of them is the land gone.
    fn catchUp(self: *Hike) !void {
        const had_land: bool = self.hasLandAtEye();
        var frames: u32 = 0;
        while (frames < 400) : (frames += 1) {
            try self.land.tidy(&self.world, &self.vfs, &self.meshes);
            try self.light_land.follow(&self.meshes, self.eye, 1);
            try expect(!had_land or self.hasLandAtEye());
            if (self.meshes.stale.items.len == 0 and self.light_land.work.items.len == 0) {
                return;
            }
        }
        return error.TestNeverDone;
    }

    fn kindOfBlock(self: *const Hike, block: voxel.Block) Kind {
        const built_ins: voxel.BuiltInBlocks = self.blocks.built_ins;
        const lets_all_through: bool = block.typ == built_ins.air or block.typ == built_ins.water or
            block.typ == built_ins.glass or block.typ == built_ins.torch;
        if (lets_all_through) {
            return .open;
        }
        return if (self.blocks.blockSpec(block.typ).transparent) .leaves else .solid;
    }

    /// Asks the copy for every cube of all that is drawn, and compares it with the blocks themselves: of coarser land
    /// the generator's. What is not drawn must not be in it. Returns how many cubes of each kind there were.
    fn expectSame(self: *Hike) ![3]usize {
        for (self.light_land.columns, 0..) |*ring_columns, ring| {
            const first: Place = self.light_land.land.firstChunk(_u32(ring));
            for (0..columns_per_ring) |which| {
                const chunk: Place = .{
                    .x = first.x + @mod(_i32(which), chunks_across),
                    .y = first.y + @divFloor(_i32(which), chunks_across),
                    .z = first.z + layers / 2,
                };
                const column: *const Column = &ring_columns[numberOf(chunk.x, chunk.y)];
                const is_known: bool = self.light_land.land.entry(_u32(ring), chunk) != vr.entry_absent;
                try expectEqual(column.is_drawn, is_known);
            }
        }
        var counts: [3]usize = @splat(0);
        var entry_iter: meshing.MeshStorage.EntryMap.ValueIterator = self.meshes.entries.valueIterator();
        while (entry_iter.next()) |entry_ptr| {
            const pos: voxel.ChunkPosition = entry_ptr.*.pos;
            const ring: u32 = @ctz(pos.voxel_size);
            if (entry_ptr.*.is_hidden) {
                continue;
            }
            var generated: voxel.Chunk = try .init(testing_allocator, pos);
            defer generated.deinit(testing_allocator);
            if (ring > 0) {
                _ = try terrain.generateChunk(&self.world.terrain_generator, testing_allocator, &generated);
            }
            const chunk: *const voxel.Chunk = if (ring > 0) &generated else self.world.loaded_chunks.get(pos).?;
            const at: Place = self.light_land.chunkAt(pos);
            for (0..voxel.chunk_volume) |index| {
                const local: voxel.LocalBlockPos = .fromIndex(@intCast(index));
                const expected: Kind = self.kindOfBlock(chunk.voxels.getBlock(local));
                counts[@backingInt(expected)] += 1;
                try expectEqual(expected, self.light_land.land.kindAt(ring, .{
                    .x = at.x * voxel.chunk_size + local.x,
                    .y = at.y * voxel.chunk_size + local.y,
                    .z = at.z * voxel.chunk_size + local.z,
                }).?);
            }
        }
        return counts;
    }

    /// Where a block of the world lies for the light.
    fn placeOf(self: *const Hike, block: [3]i32) Place {
        const zero: [3]i32 = self.light_land.zero;
        return .{ .x = block[0] - zero[0], .y = block[1] - zero[1], .z = block[2] - zero[2] };
    }

    /// The box, for the light, from the lowest chunk of a column to the highest that has a face, by the meshes alone.
    fn boxOfColumn(self: *Hike, column: voxel.ChunkPosition) !CubeBox {
        const wide: i32 = column.chunkWidthBlocks();
        // A coarse voxel ends below where the finest one has the top of the land.
        const drop: i32 = column.voxel_size - 1;
        var box: ?CubeBox = null;
        var entry_iter: meshing.MeshStorage.EntryMap.ValueIterator = self.meshes.entries.valueIterator();
        while (entry_iter.next()) |entry_ptr| {
            const mesh: *const meshing.ChunkMeshEntry = entry_ptr.*;
            const is_of_column: bool = mesh.pos.voxel_size == column.voxel_size and
                mesh.pos.world_x == column.world_x and mesh.pos.world_y == column.world_y;
            if (is_of_column) {
                const low: Place = self.placeOf(.{ mesh.pos.world_x, mesh.pos.world_y, mesh.pos.world_z - drop });
                const has_faces: bool = mesh.opaque_faces.items.len + mesh.transparent_faces.items.len > 0;
                const chunk: CubeBox = .{
                    .low = low,
                    .high = .{
                        .x = low.x + wide - 1,
                        .y = low.y + wide - 1,
                        .z = low.z + if (has_faces) wide - 1 else 0,
                    },
                };
                box = if (box) |sum| sum.with(chunk) else chunk;
            }
        }
        return box orelse error.TestNoColumn;
    }

    /// The kind that the copy has for a block of the world, in full detail.
    fn kindAt(self: *const Hike, block: [3]i32) ?Kind {
        return self.light_land.land.kindAt(0, self.placeOf(block));
    }

    /// Does an edit and lets the copy follow. What it tells of has to be the box around exactly those cubes that are
    /// others than before.
    fn expectToldOf(self: *Hike, edit: world_sim.Edit) !void {
        var around: voxel.BlockBox = self.world.reachOf(edit);
        for (&around.low, &around.high) |*low, *high| {
            low.* -= 3;
            high.* += 3;
        }
        var before: ArrayList(Kind) = .empty;
        defer before.deinit(testing_allocator);
        var blocks_before: BlocksOf = .{ .box = around };
        while (blocks_before.next()) |block| {
            try before.append(testing_allocator, self.kindAt(block).?);
        }
        self.light_land.changes.clearRetainingCapacity();
        try expect(try self.land.apply(&self.world, &self.vfs, &self.meshes, edit) > 0);
        try self.catchUp();

        var expected: ?CubeBox = null;
        var blocks_after: BlocksOf = .{ .box = around };
        for (before.items) |old| {
            const block: [3]i32 = blocks_after.next().?;
            if (self.kindAt(block).? != old) {
                const place: Place = self.placeOf(block);
                const alone: CubeBox = .{ .low = place, .high = place };
                expected = if (expected) |box| box.with(alone) else alone;
            }
        }
        var told: CubeBox = self.light_land.changes.items[0];
        for (self.light_land.changes.items) |change| {
            told = told.with(change);
        }
        try expectEqual(expected.?, told);
    }

    /// A block of wood low in a tree whose land is all there.
    fn trunkNear(self: *Hike, place: [2]i32) ![3]i32 {
        const built_ins: voxel.BuiltInBlocks = self.blocks.built_ins;
        const start: voxel.ChunkPosition = .fromWorldPos(.{ place[0], place[1], 0 }, .lod_1);
        for (0..voxel.chunk_size * voxel.chunk_size) |which| {
            const x: i32 = start.world_x + _i32(which / voxel.chunk_size);
            const y: i32 = start.world_y + _i32(which % voxel.chunk_size);
            const ground: i32 = self.world.terrain_generator.sampleColumn(x, y).surface_height;
            const at: [3]i32 = .{ x, y, ground + 3 };
            const block: voxel.Block = self.world.getLoadedBlock(x, y, at[2]) orelse continue;
            const is_wood: bool = block.typ == built_ins.oak_log or block.typ == built_ins.birch_log or
                block.typ == built_ins.pine_log or block.typ == built_ins.spruce_log;
            if (is_wood and self.world.terrain_generator.treeAt(at) != null) {
                return at;
            }
        }
        return error.TestNoTree;
    }
};

test "the copy has every cube as the world has it, in each detail that is drawn" {
    var hike: Hike = undefined;
    try hike.init();
    defer hike.deinit();
    // What the light begins with is no change.
    try expect(!hike.light_land.is_whole);
    try hike.arriveAt(test_start);
    try expect(hike.light_land.is_whole);
    try expectEqual(0, hike.light_land.changes.items.len);
    // Farther out, a column of each coarser ring comes into sight, and that is told.
    const levels = [_]voxel.LodLevel{ .lod_2, .lod_4, .lod_8, .lod_16 };
    for (levels, [_]i32{ 130, 260, 520, 1100 }) |level, off| {
        const column: voxel.ChunkPosition =
            voxel.ChunkPosition.fromWorldPos(.{ test_start[0] + off, test_start[1], 0 }, level).column();
        try hike.bring(column);
        try expectEqual(1, hike.light_land.changes.items.len);
        try expectEqual(try hike.boxOfColumn(column), hike.light_land.changes.items[0]);
        hike.light_land.changes.clearRetainingCapacity();
    }
    const counts: [3]usize = try hike.expectSame();
    for (counts) |count| {
        try expect(count > 10_000);
    }
    // Over the land all is open, under it all is solid. The table goes along when the player climbs.
    for ([_]i32{ 0, 300, -100 }) |climb| {
        hike.eye[2] += climb;
        try hike.land.columns.follow(hike.eye, 500.0);
        try hike.catchUp();
        for ([_]i32{ 440, 200, -200, -440 }) |off| {
            const block: [3]i32 = .{ hike.eye[0], hike.eye[1], hike.eye[2] + off };
            const ground: i32 = hike.world.terrain_generator.sampleColumn(block[0], block[1]).surface_height;
            if (@abs(block[2] - ground) > 90) {
                const expected: Kind = if (block[2] > ground) .open else .solid;
                try expectEqual(expected, hike.kindAt(block).?);
            }
        }
        _ = try hike.expectSame();
    }
    try expectEqual(0, hike.light_land.changes.items.len);
    // From so high that the finest table ends over the ground, nothing is left to do either.
    hike.eye[2] += 900;
    try hike.catchUp();
    hike.light_land.seen_revision = 0;
    try hike.light_land.follow(&hike.meshes, hike.eye, 0);
    try expectEqual(0, hike.light_land.work.items.len);
}

test "what spreads comes round every corner, and through no wall" {
    var random_state: Random.DefaultPrng = .init(11);
    const random: Random = random_state.random();
    var most_rounds: usize = 0;
    // From loose to so dense that the ways through wind and end.
    for ([_]f32{ 0.9, 0.5, 0.36, 0.33 }) |share| {
        var through: Cubes = undefined;
        for (&through) |*layer| {
            for (layer) |*row| {
                row.* = 0;
                for (0..side) |x| {
                    row.* |= @as(u32, @intFromBool(random.float(f32) < share)) << @intCast(x);
                }
            }
        }
        var cubes: Cubes = no_cubes;
        cubes[16][16] = 1 << 16;
        cubes[3][29] = 1;
        var expected: Cubes = cubes;
        spread(&cubes, &through);

        // A step from every cube to its six neighbours, until nothing comes of it.
        var rounds: usize = 0;
        var has_grown: bool = true;
        while (has_grown) : (rounds += 1) {
            has_grown = false;
            const old: Cubes = expected;
            for (0..side) |z| {
                for (0..side) |y| {
                    var beside: u32 = (old[z][y] << 1) | (old[z][y] >> 1);
                    beside |= if (z > 0) old[z - 1][y] else 0;
                    beside |= if (z + 1 < side) old[z + 1][y] else 0;
                    beside |= if (y > 0) old[z][y - 1] else 0;
                    beside |= if (y + 1 < side) old[z][y + 1] else 0;
                    expected[z][y] |= beside & through[z][y];
                    has_grown = has_grown or expected[z][y] != old[z][y];
                }
            }
        }
        most_rounds = @max(most_rounds, rounds);
        try expectEqual(expected, cubes);
    }
    // The longest way was far longer than the chunk is wide.
    try expect(most_rounds > 3 * side);
}

test "a block has the mean color of its faces, and one without a face the chunk's" {
    const colors: LayerColors = testColors();
    const reading: *Reading = try testing_allocator.create(Reading);
    defer testing_allocator.destroy(reading);
    var mesh: meshing.ChunkMeshEntry = .{ .pos = .{ .world_x = 0, .world_y = 0, .world_z = 0 } };
    defer mesh.deinit(testing_allocator);
    const Faces = struct {
        fn of(
            corner: [3]u5,
            direction: voxel.Neighbor,
            layer: BlockTextureLayer,
            quad: [2]u5,
        ) FaceData {
            const tint: meshing.FaceTintKind = .none;
            return .packGreedy(
                corner[0],
                corner[1],
                corner[2],
                direction,
                @splat(0),
                15,
                tint,
                @backingInt(layer),
                @splat(0),
                0,
                quad[0],
                quad[1],
            );
        }
    };
    // Sand over the first block and the next along x, and three cubes of its side of stone.
    try mesh.opaque_faces.append(testing_allocator, Faces.of(.{ 0, 0, 3 }, .up, .sand, .{ 8, 4 }));
    try mesh.opaque_faces.append(testing_allocator, Faces.of(.{ 0, 1, 2 }, .neg_x, .stone, .{ 3, 1 }));
    reading.read(&mesh, &colors);
    const sand: Vec = colors[@backingInt(BlockTextureLayer.sand)];
    const stone: Vec = colors[@backingInt(BlockTextureLayer.stone)];
    try expectEqual(testColor(@backingInt(BlockTextureLayer.sand)), reading.colors[vr.blockIndex(4, 0, 0)]);
    const mixed: Vec = (sand * splat(16.0) + stone * splat(3.0)) / splat(19.0);
    try expectEqual(vr.packColor(mixed), reading.colors[vr.blockIndex(0, 0, 0)]);
    const all: Vec = (sand * splat(32.0) + stone * splat(3.0)) / splat(35.0);
    try expectEqual(vr.packColor(all), reading.colors[vr.blockIndex(20, 20, 20)]);
}

test "cubes of a coarse ring are so many of the finest in the same place" {
    const TestWalk = vr.Walk(struct {
        pub inline fn word(_: u32) u32 {
            return 0;
        }
    });
    for (0..ring_count) |ring| {
        const box: CubeBox = .{ .low = .{ .x = -3, .y = 5, .z = -7 }, .high = .{ .x = 2, .y = 5, .z = 4 } };
        const fine: CubeBox = inFinest(_u32(ring), box);
        try expectEqual(box.low, TestWalk.cubeAt(_u32(ring), fine.low));
        try expectEqual(box.high, TestWalk.cubeAt(_u32(ring), fine.high));
        const before: Place = .{ .x = fine.low.x - 1, .y = fine.low.y - 1, .z = fine.low.z - 1 };
        try expectEqual(Place{ .x = -4, .y = 4, .z = -8 }, TestWalk.cubeAt(_u32(ring), before));
        const beyond: Place = .{ .x = fine.high.x + 1, .y = fine.high.y + 1, .z = fine.high.z + 1 };
        try expectEqual(Place{ .x = 3, .y = 6, .z = 5 }, TestWalk.cubeAt(_u32(ring), beyond));
    }
}

test "a tree that is felled leaves the copy too, which tells where it stood" {
    var hike: Hike = undefined;
    try hike.init();
    defer hike.deinit();
    try hike.arriveAt(test_start);
    const cut: [3]i32 = try hike.trunkNear(test_start);
    const wood: u16 = hike.world.getLoadedBlock(cut[0], cut[1], cut[2]).?.typ;
    try hike.expectToldOf(.fell(cut, wood, 0.0));
    _ = try hike.expectSame();
    // One that was not there any more changes nothing.
    hike.light_land.changes.clearRetainingCapacity();
    try hike.catchUp();
    try expectEqual(0, hike.light_land.changes.items.len);
}

test "what is dug and built is told, also where no face was before" {
    var hike: Hike = undefined;
    try hike.init();
    defer hike.deinit();
    try hike.arriveAt(test_start);
    const ground: [3]i32 = .{ test_start[0], test_start[1], hike.eye[2] - 5 };
    try hike.expectToldOf(hike.world.strokeAt(ground).?);
    // Planks high in the air, over the highest chunk: under them it stays open, though a chunk ends there.
    const planks: voxel.Block = .fromType(hike.blocks.built_ins.oak_planks);
    const in_air: [3]i32 = .{ ground[0], ground[1], @divFloor(ground[2] + 150, voxel.chunk_size) * voxel.chunk_size };
    try hike.expectToldOf(.setDown(in_air, planks));
    try expectEqual(Kind.solid, hike.kindAt(in_air).?);
    try expectEqual(Kind.open, hike.kindAt(.{ in_air[0], in_air[1], in_air[2] - 1 }).?);
    try expectEqual(Kind.open, hike.kindAt(.{ in_air[0], in_air[1], in_air[2] - 40 }).?);
    // A hole through the floor of the lowest chunk, into ground that nobody has looked at.
    const lowest: i32 = for (&hike.light_land.columns[0]) |column| {
        const middle: Place = hike.placeOf(ground);
        if (column.is_there and column.x == middle.x >> 5 and column.y == middle.y >> 5) {
            break column.lowest_layer;
        }
    } else unreachable;
    const deep: [3]i32 = .{ ground[0], ground[1], lowest * voxel.chunk_size + hike.light_land.zero[2] };
    try hike.expectToldOf(hike.world.strokeAt(deep).?);
    try expectEqual(Kind.open, hike.kindAt(deep).?);
    _ = try hike.expectSame();
}

test "while coarse land gives way to finer, every place is in the copy, and none of it has changed" {
    var hike: Hike = undefined;
    try hike.init();
    defer hike.deinit();
    hike.eye = .{ test_start[0], test_start[1], 30 };
    try hike.land.columns.follow(hike.eye, 500.0);
    const coarse: voxel.ChunkPosition = .fromWorldPos(.{ test_start[0], test_start[1], 0 }, .lod_2);
    const first: voxel.ChunkPosition = .{ .world_x = coarse.world_x, .world_y = coarse.world_y, .world_z = 0 };
    try hike.bring(coarse);
    try expect(hike.light_land.is_whole);
    const Seen = struct {
        fn columnsOf(light_land: *const LightLand, ring: usize) usize {
            var count: usize = 0;
            for (&light_land.columns[ring]) |*column| {
                count += @intFromBool(column.is_there);
            }
            return count;
        }
    };
    for ([_][2]i32{ .{ 0, 0 }, .{ 1, 0 }, .{ 0, 1 }, .{ 1, 1 } }) |steps| {
        try expectEqual(0, Seen.columnsOf(&hike.light_land, 0));
        try expectEqual(1, Seen.columnsOf(&hike.light_land, 1));
        try hike.bring(first.beside(.{ steps[0], steps[1], 0 }));
    }
    try expectEqual(4, Seen.columnsOf(&hike.light_land, 0));
    try expectEqual(0, Seen.columnsOf(&hike.light_land, 1));
    _ = try hike.expectSame();

    // Two kilometers away nothing of it is left.
    hike.eye[0] += 6000;
    try hike.land.columns.follow(hike.eye, 500.0);
    try hike.catchUp();
    for (0..ring_count) |ring| {
        try expectEqual(0, Seen.columnsOf(&hike.light_land, ring));
    }
    try expectEqual(0, hike.light_land.land.recordCount());
    try expectEqual(0, hike.light_land.changes.items.len);
    // It is not whole again before some of the other land is there, which is no change either.
    try expect(!hike.light_land.is_whole);
    const there: voxel.ChunkPosition = .fromWorldPos(.{ hike.eye[0], hike.eye[1], 0 }, .lod_2);
    try hike.bring(there.column());
    try expect(hike.light_land.is_whole);
    try expectEqual(0, hike.light_land.changes.items.len);
}

test "a place in the game is in the same block for the light, wherever the floating origin is" {
    var hike: Hike = undefined;
    try hike.init();
    defer hike.deinit();
    // So far out that the light counts from another block than the world does.
    try hike.arriveAt(.{ -90_000, 70_000 });
    try expect(hike.light_land.zero[0] != 0 and hike.light_land.zero[1] != 0);
    const east_m: i32 = @divFloor(hike.eye[0], voxel.blocks_per_m);
    const north_m: i32 = @divFloor(hike.eye[1], voxel.blocks_per_m);
    for ([_][3]i32{ .{ east_m, north_m, 0 }, .{ east_m - 96, north_m + 33, 16 } }) |floating_origin| {
        const offset: Vec = hike.light_land.offsetFrom(floating_origin);
        var solid_count: usize = 0;
        var open_count: usize = 0;
        for (0..1000) |number| {
            const block: [3]i32 = .{
                hike.eye[0] - 5 + _i32(number % 10),
                hike.eye[1] - 5 + _i32((number / 10) % 10),
                hike.eye[2] - 9 + _i32(number / 100),
            };
            const middle_m: Vec3 = voxel.localMiddleOf(floating_origin, block);
            const place: Vec =
                vec(middle_m[0], middle_m[1], middle_m[2]) * splat(_f32(voxel.blocks_per_m)) + offset;
            const kind: Kind = hike.light_land.land.kindAt(0, vr.fineCubeAt(place)).?;
            try expectEqual(hike.kindOfBlock(hike.world.getLoadedBlock(block[0], block[1], block[2]).?), kind);
            solid_count += @intFromBool(kind == .solid);
            open_count += @intFromBool(kind == .open);
        }
        try expect(solid_count > 100 and open_count > 100);
    }
}

test "only a few chunks are read in a frame, the nearest first" {
    var hike: Hike = undefined;
    try hike.init();
    defer hike.deinit();
    try hike.arriveAt(test_start);
    // All of it once more, in single steps.
    for (0..columns_per_ring) |number| {
        if (hike.light_land.columns[0][number].is_there) {
            try hike.light_land.forget(0, number);
        }
    }
    hike.light_land.seen_revision = 0;
    try hike.light_land.follow(&hike.meshes, hike.eye, 0);
    try expectEqual(9, hike.light_land.work.items.len);
    var last_away: f32 = 0.0;
    while (hike.light_land.work.getLastOrNull()) |next| {
        const left: usize = hike.light_land.work.items.len;
        try expect(next.away >= last_away);
        last_away = next.away;
        try hike.light_land.follow(&hike.meshes, hike.eye, 1);
        try expectEqual(left - 1, hike.light_land.work.items.len);
    }
    _ = try hike.expectSame();
}
