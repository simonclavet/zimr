//! Makes the lab's land a column of chunks at a time, so that no frame has to wait for all of it: the finest ring
//! first, then each coarser one around it.

const std = @import("std");
const Allocator = std.mem.Allocator;

const zm = @import("zm");
const vr = @import("forest_light_kernels").voxel_ray;
const forest_file = @import("forest.zig");

const Forest = forest_file.Forest;
const Kind = vr.Kind;
const Material = forest_file.Material;
const Place = vr.Place;
const Vec = zm.Vec;
const _i32 = zm._i32;
const cosTurns = zm.cosTurns;
const sinTurns = zm.sinTurns;

/// How many columns of chunks a ring has along x and y; the finer ring takes the middle quarter of them.
pub const ring_columns: i32 = 8;

/// The chunks a ring's table covers: around the middle of the world, half of them below z = 0.
pub const table_first: Place = .{
    .x = -_i32(vr.table_width / 2),
    .y = -_i32(vr.table_width / 2),
    .z = -_i32(vr.table_height / 2),
};

pub const LandMaker = struct {
    forest: Forest,
    ring_count: u32,
    /// The next column: its ring, and its number in the ring.
    next_ring: u32 = 0,
    next_column: i32 = 0,
    materials: *[vr.cubes_per_chunk]Material,
    kinds: *[vr.cubes_per_chunk]Kind,

    pub fn init(
        gpa: Allocator,
        forest: Forest,
        ring_count: u32,
    ) Allocator.Error!LandMaker {
        const materials: *[vr.cubes_per_chunk]Material = try gpa.create([vr.cubes_per_chunk]Material);
        errdefer gpa.destroy(materials);
        const kinds: *[vr.cubes_per_chunk]Kind = try gpa.create([vr.cubes_per_chunk]Kind);
        return .{ .forest = forest, .ring_count = ring_count, .materials = materials, .kinds = kinds };
    }

    pub fn deinit(maker: *LandMaker, gpa: Allocator) void {
        gpa.destroy(maker.materials);
        gpa.destroy(maker.kinds);
        maker.* = undefined;
    }

    pub fn isDone(maker: *const LandMaker) bool {
        return maker.next_ring >= maker.ring_count;
    }

    /// Makes the next column that is this ring's to have. `land` is a `forest_light_land.Land`; `sink.putLooks` gets
    /// what the cubes of each record are made of.
    pub fn makeColumn(maker: *LandMaker, land: anytype, sink: anytype) !void {
        while (!maker.isDone()) {
            const ring: u32 = maker.next_ring;
            const x: i32 = @mod(maker.next_column, ring_columns) - ring_columns / 2;
            const y: i32 = @divFloor(maker.next_column, ring_columns) - ring_columns / 2;
            maker.next_column += 1;
            if (maker.next_column == ring_columns * ring_columns) {
                maker.next_column = 0;
                maker.next_ring += 1;
            }
            const quarter: i32 = ring_columns / 4;
            const is_finer_there: bool = ring > 0 and x >= -quarter and x < quarter and y >= -quarter and y < quarter;
            if (!is_finer_there) {
                return maker.makeChunks(ring, x, y, land, sink);
            }
        }
    }

    fn makeChunks(
        maker: *LandMaker,
        ring: u32,
        x: i32,
        y: i32,
        land: anytype,
        sink: anytype,
    ) !void {
        const layers: [2]i32 = maker.forest.layersOf(ring, x, y);
        const first_z: i32 = land.firstChunk(ring).z;
        for (0..vr.table_height) |layer| {
            const chunk: Place = .{ .x = x, .y = y, .z = first_z + _i32(layer) };
            if (chunk.z < layers[0]) {
                try land.setWhole(ring, chunk, vr.entry_solid);
                continue;
            }
            if (chunk.z > layers[1]) {
                try land.setWhole(ring, chunk, vr.entry_open);
                continue;
            }
            var colors: [vr.blocks_per_chunk]u32 = undefined;
            maker.forest.fillChunk(ring, chunk, maker.materials);
            forest_file.describeChunk(maker.materials, maker.kinds, &colors);
            _ = try land.setChunk(ring, chunk, maker.kinds, &colors);
            if (land.recordOf(ring, chunk)) |record| {
                sink.putLooks(record, maker.materials);
            }
        }
    }
};

fn isOpenAround(land: anytype, middle: Place) bool {
    var z: i32 = -2;
    while (z <= 2) : (z += 1) {
        var y: i32 = -4;
        while (y <= 4) : (y += 1) {
            var x: i32 = -4;
            while (x <= 4) : (x += 1) {
                const cube: Place = .{ .x = middle.x + x, .y = middle.y + y, .z = middle.z + z };
                const kind: Kind = land.kindAt(0, cube) orelse .open;
                if (kind != .open) {
                    return false;
                }
            }
        }
    }
    return true;
}

/// The place nearest to (x, y), `height` above the ground, that has open air around it for an eye. `land` is a
/// `forest_light_land.Land`.
pub fn openPlaceNear(
    forest: Forest,
    land: anytype,
    x: f32,
    y: f32,
    height: f32,
) Vec {
    var turn: f32 = 0.0;
    var off: f32 = 0.0;
    for (0..400) |_| {
        const at_x: f32 = x + off * cosTurns(turn);
        const at_y: f32 = y + off * sinTurns(turn);
        const at: Vec = .{ at_x, at_y, forest.groundAt(at_x, at_y) + height, 0.0 };
        if (isOpenAround(land, vr.fineCubeAt(at))) {
            return at;
        }
        turn += 0.381966;
        off += 0.12;
    }
    return .{ x, y, forest.groundAt(x, y) + height, 0.0 };
}
