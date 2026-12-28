//! land_map_pack - packs the heights and the water of a land for a program (`src/land_map.zig`, which also reads them).
//!
//!     zig build land-map-pack          once, to build it into zig-out/bin
//!     land_map_pack heights <out.pack> <heights.raw> <detail.raw> <tiles x> <tiles y> <cell m> <first x m> <first y m>
//!     land_map_pack waters <out.pack> <lines.raw>
//!
//! What makes the raw files, out of a survey or a drawing, belongs to the land and not to the engine. All numbers in
//! them are little endian.
//!
//! `heights.raw` has an i16 for each height, in steps of 1/16 m, row after row over the whole land. There are 64
//! heights along each side of a tile. The lowest i16 says that there is no ground, for a whole tile. `detail.raw` has a
//! byte for each tile: 6 to keep all its heights, 5 for every second along each side, 4 for every fourth. The place of
//! the very first height is given last. After packing, the tool reads the land again and says how large it became and
//! how far its heights are off.
//!
//! `lines.raw` has line after line: a u32 for its kind (`land_map.LineKind`), an f32 for its width, a u32 for how many
//! points it has, and three f32 for each: x, y and the level of the water, in meters.

const std = @import("std");
const land_map = @import("land_map");
const zm = @import("zm");

const Allocator = std.mem.Allocator;
const ArenaAllocator = std.heap.ArenaAllocator;
const ArrayList = std.ArrayList;
const Io = std.Io;
const eql = std.mem.eql;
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

fn errorsOf(source: land_map.HeightSource, bytes: []const u8) !Errors {
    const land: land_map.Heights = try .init(bytes);
    var tile: land_map.Tile = undefined;
    var sum_of_squares: f64 = 0.0;
    var count: usize = 0;
    var largest_m: f32 = 0.0;
    const row_length: usize = source.tiles_x * land_map.tile_side;
    for (0..source.tiles_y) |tile_y| {
        for (0..source.tiles_x) |tile_x| {
            if (!land.unpackTile(@intCast(tile_x), @intCast(tile_y), land_map.halvings, &tile)) {
                continue;
            }
            for (tile, 0..) |height, index| {
                const row: usize = tile_y * land_map.tile_side + index / land_map.tile_side;
                const column: usize = tile_x * land_map.tile_side + index % land_map.tile_side;
                const wanted: f32 = _f32(source.heights[row * row_length + column]);
                const error_m: f32 = @abs(wanted - _f32(height)) * land_map.unit_m;
                sum_of_squares += error_m * error_m;
                largest_m = @max(largest_m, error_m);
                count += 1;
            }
        }
    }
    const mean_square: f64 = sum_of_squares / _f64(@max(count, 1));
    return .{ .usual_m = @floatCast(sqrt(mean_square)), .largest_m = largest_m };
}

/// Reads a file of numbers of 32 bits, one after the other.
const Words = struct {
    bytes: []const u8,
    at_byte: usize = 0,

    fn next(self: *Words) u32 {
        const word: u32 = readInt(u32, self.bytes[self.at_byte..][0..4], .little);
        self.at_byte += 4;
        return word;
    }
};

fn packLines(init: std.process.Init, arena: Allocator, args: []const [:0]const u8) !void {
    const folder: Io.Dir = .cwd();
    const raw: []const u8 = try folder.readFileAlloc(init.io, args[1], arena, .unlimited);
    var lines: ArrayList(land_map.LineSource) = .empty;
    var words: Words = .{ .bytes = raw };
    while (words.at_byte < raw.len) {
        const kind: land_map.LineKind = @fromBackingInt(@as(u2, @intCast(words.next())));
        const width_m: f32 = @bitCast(words.next());
        const points: []land_map.WaterPoint = try arena.alloc(land_map.WaterPoint, words.next());
        for (points) |*point| {
            const x_m: f32 = @bitCast(words.next());
            const y_m: f32 = @bitCast(words.next());
            const level_m: f32 = @bitCast(words.next());
            point.* = .{ .x_m = x_m, .y_m = y_m, .level_m = level_m };
        }
        try lines.append(arena, .{ .kind = kind, .width_m = width_m, .points = points });
    }
    const bytes: []const u8 = try land_map.packWaters(arena, lines.items);
    try folder.writeFile(init.io, .{ .sub_path = args[0], .data = bytes });
    const waters: land_map.Waters = try .unpack(arena, bytes);
    std.log.info("{s}: {d} bytes, {d} lines, {d} points", .{
        args[0],
        bytes.len,
        waters.lines.len,
        waters.points.len,
    });
}

fn packGround(
    init: std.process.Init,
    arena: Allocator,
    args: []const [:0]const u8,
) !void {
    const folder: Io.Dir = .cwd();
    const raw_heights: []const u8 = try folder.readFileAlloc(init.io, args[1], arena, .unlimited);
    const raw_detail: []const u8 = try folder.readFileAlloc(init.io, args[2], arena, .unlimited);
    const heights: []i16 = try arena.alloc(i16, raw_heights.len / 2);
    for (heights, 0..) |*height, index| {
        height.* = readInt(i16, raw_heights[2 * index ..][0..2], .little);
    }
    const detail: []u3 = try arena.alloc(u3, raw_detail.len);
    for (detail, raw_detail) |*kept, byte| {
        kept.* = @intCast(@min(byte, land_map.halvings));
    }
    const source: land_map.HeightSource = .{
        .tiles_x = try parseInt(usize, args[3], 10),
        .tiles_y = try parseInt(usize, args[4], 10),
        .cell_m = try parseFloat(f32, args[5]),
        .first_x_m = try parseFloat(f32, args[6]),
        .first_y_m = try parseFloat(f32, args[7]),
        .heights = heights,
        .detail = detail,
    };
    const bytes: []const u8 = try land_map.packHeights(arena, source);
    try folder.writeFile(init.io, .{ .sub_path = args[0], .data = bytes });
    const errors: Errors = try errorsOf(source, bytes);
    std.log.info("{s}: {d} bytes; heights are off by {d:.2} m as a rule, by {d:.2} m at most", .{
        args[0],
        bytes.len,
        errors.usual_m,
        errors.largest_m,
    });
}

pub fn main(init: std.process.Init) !void {
    var arena_state: ArenaAllocator = .init(init.gpa);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    const args: []const [:0]const u8 = try init.minimal.args.toSlice(arena);
    const packs_heights: bool = args.len == 10 and eql(u8, args[1], "heights");
    const packs_waters: bool = args.len == 4 and eql(u8, args[1], "waters");
    if (packs_heights) {
        return packGround(init, arena, args[2..]);
    }
    if (packs_waters) {
        return packLines(init, arena, args[2..]);
    }
    std.log.err("land_map_pack heights <out.pack> <heights.raw> <detail.raw> <tiles x> <tiles y> <cell m> " ++
        "<first x m> <first y m>, or land_map_pack waters <out.pack> <lines.raw>", .{});
    return error.WrongArguments;
}
