//! height_map_pack - packs the heights of a land for a program (`src/height_map.zig`, which also reads them).
//!
//!     zig build height-map-pack          once, to build it into zig-out/bin
//!     height_map_pack <out.pack> <heights.raw> <detail.raw> <tiles x> <tiles y> <cell m> <first x m> <first y m>
//!
//! `heights.raw` has an i16 for each height, little endian, in steps of 1/16 m, row after row over the whole land.
//! There are 64 heights along each side of a tile. The lowest i16 says that there is no ground, for a whole tile.
//! `detail.raw` has a byte for each tile: 6 to keep all its heights, 5 for every second along each side, 4 for every
//! fourth. The place of the very first height is given last.
//!
//! What makes the two raw files, out of a survey or a drawing, belongs to the land and not to the engine. After
//! packing, the tool reads the land again and says how large it became and how far its heights are off.

const std = @import("std");
const height_map = @import("height_map");
const zm = @import("zm");

const Allocator = std.mem.Allocator;
const ArenaAllocator = std.heap.ArenaAllocator;
const Io = std.Io;
const _f32 = zm._f32;
const _f64 = zm._f64;
const sqrt = zm.sqrt;
const parseFloat = std.fmt.parseFloat;
const parseInt = std.fmt.parseInt;
const readInt = std.mem.readInt;

/// How far the packed heights are from those that went in.
const Errors = struct {
    usual_m: f32,
    largest_m: f32,
};

fn errorsOf(source: height_map.Source, bytes: []const u8) !Errors {
    const land: height_map.Pack = try .init(bytes);
    var tile: height_map.Tile = undefined;
    var sum_of_squares: f64 = 0.0;
    var count: usize = 0;
    var largest_m: f32 = 0.0;
    const row_length: usize = source.tiles_x * height_map.tile_side;
    for (0..source.tiles_y) |tile_y| {
        for (0..source.tiles_x) |tile_x| {
            if (!land.unpackTile(@intCast(tile_x), @intCast(tile_y), height_map.halvings, &tile)) {
                continue;
            }
            for (tile, 0..) |height, index| {
                const row: usize = tile_y * height_map.tile_side + index / height_map.tile_side;
                const column: usize = tile_x * height_map.tile_side + index % height_map.tile_side;
                const wanted: f32 = _f32(source.heights[row * row_length + column]);
                const error_m: f32 = @abs(wanted - _f32(height)) * height_map.unit_m;
                sum_of_squares += error_m * error_m;
                largest_m = @max(largest_m, error_m);
                count += 1;
            }
        }
    }
    const mean_square: f64 = sum_of_squares / _f64(@max(count, 1));
    return .{ .usual_m = @floatCast(sqrt(mean_square)), .largest_m = largest_m };
}

pub fn main(init: std.process.Init) !void {
    var arena_state: ArenaAllocator = .init(init.gpa);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    const args: []const [:0]const u8 = try init.minimal.args.toSlice(arena);
    if (args.len != 9) {
        std.log.err("height_map_pack <out.pack> <heights.raw> <detail.raw> <tiles x> <tiles y> <cell m> " ++
            "<first x m> <first y m>", .{});
        return error.WrongArguments;
    }
    const folder: Io.Dir = .cwd();
    const raw_heights: []const u8 = try folder.readFileAlloc(init.io, args[2], arena, .unlimited);
    const raw_detail: []const u8 = try folder.readFileAlloc(init.io, args[3], arena, .unlimited);
    const heights: []i16 = try arena.alloc(i16, raw_heights.len / 2);
    for (heights, 0..) |*height, index| {
        height.* = readInt(i16, raw_heights[2 * index ..][0..2], .little);
    }
    const detail: []u3 = try arena.alloc(u3, raw_detail.len);
    for (detail, raw_detail) |*kept, byte| {
        kept.* = @intCast(@min(byte, height_map.halvings));
    }
    const source: height_map.Source = .{
        .tiles_x = try parseInt(usize, args[4], 10),
        .tiles_y = try parseInt(usize, args[5], 10),
        .cell_m = try parseFloat(f32, args[6]),
        .first_x_m = try parseFloat(f32, args[7]),
        .first_y_m = try parseFloat(f32, args[8]),
        .heights = heights,
        .detail = detail,
    };
    const bytes: []const u8 = try height_map.pack(arena, source);
    try folder.writeFile(init.io, .{ .sub_path = args[1], .data = bytes });
    const errors: Errors = try errorsOf(source, bytes);
    std.log.info("{s}: {d} bytes; heights are off by {d:.2} m as a rule, by {d:.2} m at most", .{
        args[1],
        bytes.len,
        errors.usual_m,
        errors.largest_m,
    });
}
