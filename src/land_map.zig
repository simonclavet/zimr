//! land_map.zig - A real or a drawn land in little room: its heights, and its lakes and streams.
//!
//! HEIGHTS. They are packed into a fifth of their size and read a place at a time. Fourteen kilometers of mountains
//! with a height every 8 or 16 meters take half a megabyte.
//!
//! `packHeights` makes the bytes, which a program embeds or loads. A `Reader` answers how high the ground is at a
//! place. `Heights.unpackTile` gives a whole tile of heights at once, also a coarse one, for a mesh of land far away.
//!
//!     const land: land_map.Heights = try .init(@embedFile("land_heights"));
//!     var reader: land_map.Reader = .{ .heights = land };
//!     const ground_m: f32 = reader.heightAt(120.0, -40.0) orelse 0.0;
//!
//! TILES. The land is cut into tiles of 64 by 64 heights. Each is packed by itself, so whoever needs one place unpacks
//! one tile, and four at a tile's corner. A tile without ground is left out. A tile may hold only every second or
//! fourth of its heights, where a land needs less detail; the reader fills in the rest, smoothly.
//!
//! FROM COARSE TO FINE. Neighboring heights are much alike, so most of a height can be guessed from those that are
//! known already, and only the small error of the guess is stored. The order in which the heights come makes the guess
//! good. First comes the height in the tile's corner. Then the distance between known heights, the stride, is halved
//! again and again: 64, 32, 16, 8, 4, 2, 1. Each halving has two halves:
//!
//!        o   o        o   o        o x o x
//!                     x   x        o x o x        o  known before
//!        o   o   ->   o   o   ->   o x o x        x  new: first those between rows, then those between columns
//!                     x   x        o x o x
//!
//! A new height lies in the middle between two known ones, `b` and `c`, with one more known on each side. The curve
//! through all four gives the guess:
//!
//!        a       b   x   c       d            x = (9 (b + c) - (a + d)) / 16
//!
//! A hillside or a round hilltop is guessed nearly right this way. At a tile's edge a straight line through the last
//! two known heights gives what is missing. This order also gives coarse land for little work: whoever stops halfway
//! has a whole tile of heights that lie farther apart.
//!
//! STEPS. Heights are whole numbers of `unit_m`. In rough ground the errors are large, and nobody sees the last few
//! centimeters of them. There an error is stored in steps of 2, 4, 8 or 16 units. The packer sees the same rounded
//! heights that the reader will see when it makes its next guess, so the rounding never adds up: no height is off by
//! more than half a step.
//!
//! BITS. An error is written in the code of Golomb and Rice. The number is folded so that small ones of either sign
//! come first (0, -1, 1, -2, ... become 0, 1, 2, 3, ...) and divided by a power of two. The quotient is written as so
//! many ones and a zero, the rest in plain bits. Each half of a halving has the power of two that suits it best, or a
//! mark that all its guesses are right. So a level tile takes a dozen bytes.
//!
//! THE FILE, little endian:
//!
//!     "ZHEIGHT1"
//!     u32 u32            how many tiles there are along x and along y
//!     f32                how far one height is from the next, in meters
//!     f32 f32            the place of the very first height, in meters
//!     each tile          u32: where its bits begin, counted in bytes from the first tile's, or `no_tile`
//!     each tile's bits   from the lowest bit of a byte to the highest:
//!                            16     the height in its corner
//!                             3     how many halvings are stored
//!                            each half of a halving: 4 for the power of two, 3 for the step, then the errors;
//!                            or 15 in the first 4, and nothing more
//!
//! All sums are of whole numbers, and `heightAt` uses only plus, minus and times. So every machine gets the same bits.
//!
//! WATER. A grid of heights is too coarse for a shore, and a brook would fall between its points. So water is kept as
//! lines. A lake or a wide river is a closed line around it, its shore, with the level of the water at each point; an
//! island is one more closed line. A stream is the line of its middle, from its spring down to where it ends, with a
//! level at each point and a width. The `current` is the same line inside a lake or a wide river: it says which way the
//! water goes there. A `path` is the line of a way that feet have worn, with a width and no level: it lies on the same
//! ground, and whoever builds that asks for both at once.
//!
//!     var waters: land_map.Waters = try .unpack(gpa, @embedFile("land_waters"));
//!     defer waters.deinit(gpa);
//!     try waters.gather(gpa, .{ 0.0, 0.0 }, .{ 32.0, 32.0 }, 24.0, &nearby);
//!     const water: land_map.WaterHere = nearby.at(.{ 10.0, 12.0 });
//!
//! A web worker has no map. `Cutout.cut` puts all that is known about one box into a run of bytes, to send along with
//! the work, and `Cutout.init` reads it there.
//!
//! INSIDE OR OUTSIDE. A place lies in a lake when a way from outside crosses shores an odd number of times. That way
//! would be long. So the land is cut into squares, and for the corner of each it is known whether it lies in water, and
//! how high that stands. From there to the place are at most two short steps, one along x and one along y, and only the
//! shores that touch the square can be crossed.
//!
//!          corner o---->.        crossed once: the place lies in the water, if the corner does not
//!                 |     |
//!                 |  ~~~|~~~
//!                 |     v
//!                 |     x
//!
//! HOW HIGH the water stands at a place is what the nearest shore says. In the middle of a large lake no shore is near.
//! There it is what the last shore says that was crossed on the way from the corner, or the corner itself.
//!
//! THE FILE of the waters, little endian: "ZWATERS1", u32 how many lines, u32 how many points, then bits as above. A
//! line has 2 bits for its kind, 8 for its width in quarters of a meter, 16 for how many points, 16 and 16 for its
//! first place in steps of `place_unit_m`, 16 for its first level, and 4 and 4 for the powers of two of its places and
//! levels. Each further point has the change of its step along x and along y, for a line goes on much as it came, and
//! how many units it lies lower. A stream never rises, so there that number has no sign.

const std = @import("std");
const zm = @import("zm");

const Allocator = std.mem.Allocator;
const ArrayList = std.ArrayList;
const allEqual = std.mem.allEqual;
const Random = std.Random;
const _f32 = zm._f32;
const _i32 = zm._i32;
const asBytes = std.mem.asBytes;
const bytesAsSlice = std.mem.bytesAsSlice;
const bytesToValue = std.mem.bytesToValue;
const sliceAsBytes = std.mem.sliceAsBytes;
const floori = zm.floori;
const cast = zm.cast;
const assert = zm.assert;
const clamp = zm.clamp;
const clamp01 = zm.clamp01;
const eql = std.mem.eql;
const floatMax = zm.floatMax;
const expect = std.testing.expect;
const expectApproxEqAbs = std.testing.expectApproxEqAbs;
const expectEqual = std.testing.expectEqual;
const expectError = std.testing.expectError;
const maxInt = zm.maxInt;
const minInt = zm.minInt;
const readInt = std.mem.readInt;
const roundi = zm.roundi;
const sinRad = zm.sinRad;
const sqrt = zm.sqrt;
const _usize = zm._usize;
const testing_allocator = std.testing.allocator;

/// One step of a height, in meters. 16 bits reach 2 km up and down with it.
pub const unit_m: f32 = 1.0 / 16.0;
/// So many heights lie along each side of a tile.
pub const tile_side: usize = 64;
/// So often is the stride halved until every height is there.
pub const halvings: u3 = 6;
/// A height that stands for: here is no ground.
pub const no_ground: i16 = minInt(i16);

/// The heights of a tile in units, row after row, each row along x.
pub const Tile = [tile_side * tile_side]i16;

const magic: []const u8 = "ZHEIGHT1";
const water_magic: []const u8 = "ZWATERS1";
const head_bytes: usize = magic.len + 5 * 4;
const no_tile: u32 = maxInt(u32);
/// A quotient of so many ones means that the number follows whole, in 16 bits.
const most_ones: u32 = 24;
const largest_step_power: u3 = 4;
const largest_rice_power: u4 = 12;
/// Stands in the place of the power of two where every guess of a half is right. No errors follow.
const no_errors: u4 = 15;

/// The new heights of one half of a halving: `lines` lines of `count` heights. Along a line the known ones lie two
/// strides apart, and the new ones in the middles.
const Half = struct {
    stride: usize,
    /// How far apart two heights of a line are in the tile when they are one stride apart in the land.
    along: usize,
    /// How far the next line is in the tile.
    across: usize,
    lines: usize,
    count: usize,

    fn init(stride: usize, is_between_rows: bool) Half {
        const count: usize = tile_side / (2 * stride);
        if (is_between_rows) {
            return .{
                .stride = stride,
                .along = stride * tile_side,
                .across = 2 * stride,
                .lines = count,
                .count = count,
            };
        }
        return .{
            .stride = stride,
            .along = stride,
            .across = stride * tile_side,
            .lines = 2 * count,
            .count = count,
        };
    }

    fn place(self: Half, line: usize, index: usize) usize {
        return line * self.across + (2 * index + 1) * self.along;
    }

    /// What the known heights of the line say about a new one.
    fn guess(self: Half, tile: *const Tile, line: usize, index: usize) i32 {
        const first: usize = line * self.across;
        const step: usize = 2 * self.along;
        const last: usize = self.count - 1;
        const before: i32 = tile[first + index * step];
        if (index == last) {
            // Nothing is known beyond: the ground goes on as it came.
            const one_farther_back: i32 = tile[first + (index -| 1) * step];
            return before + ((before - one_farther_back) >> 1);
        }
        const behind: i32 = tile[first + (index + 1) * step];
        // Where a tile ends, a straight line goes on for the height that is missing.
        const one_farther_back: i32 = if (index > 0) tile[first + (index - 1) * step] else 2 * before - behind;
        const one_farther_on: i32 = if (index + 1 < last) tile[first + (index + 2) * step] else 2 * behind - before;
        return (9 * (before + behind) - (one_farther_back + one_farther_on) + 8) >> 4;
    }
};

/// The halves of a halving, in their order.
fn halvesOf(halving: usize) [2]Half {
    const stride: usize = tile_side >> @intCast(halving + 1);
    return .{ Half.init(stride, true), Half.init(stride, false) };
}

fn folded(number: i32) u32 {
    return @bitCast((number << 1) ^ (number >> 31));
}

fn unfolded(number: u32) i32 {
    const half: i32 = @intCast(number >> 1);
    return if (number & 1 == 0) half else -half - 1;
}

/// The number whose 16 bits these are, with its sign.
fn signed16(bits: u32) i32 {
    const small: u16 = @intCast(bits);
    const number: i16 = @bitCast(small);
    return number;
}

const BitReader = struct {
    bytes: []const u8,
    at_byte: usize = 0,
    /// Bits that are read from the bytes and not yet taken, the next one lowest.
    waiting: u64 = 0,
    waiting_count: u7 = 0,

    /// Behind the end come zeros.
    fn fill(self: *BitReader) void {
        while (self.waiting_count <= 56) {
            const byte: u64 = if (self.at_byte < self.bytes.len) self.bytes[self.at_byte] else 0;
            self.waiting |= byte << @intCast(self.waiting_count);
            self.waiting_count += 8;
            self.at_byte += 1;
        }
    }

    fn take(self: *BitReader, count: u5) u32 {
        self.fill();
        const mask: u64 = (@as(u64, 1) << count) - 1;
        const bits: u32 = @intCast(self.waiting & mask);
        self.waiting >>= count;
        self.waiting_count -= count;
        return bits;
    }

    fn takeRice(self: *BitReader, power: u4) u32 {
        self.fill();
        const ones: u32 = @ctz(~self.waiting);
        if (ones >= most_ones) {
            _ = self.take(@intCast(most_ones));
            return self.take(17);
        }
        _ = self.take(@intCast(ones + 1));
        return (ones << power) | self.take(power);
    }
};

/// Fills in the heights of one half that a tile does not hold.
fn fillByGuess(half: Half, tile: *Tile) void {
    for (0..half.lines) |line| {
        for (0..half.count) |index| {
            tile[half.place(line, index)] = @truncate(half.guess(tile, line, index));
        }
    }
}

/// The bytes of a packed land. It owns nothing.
pub const Heights = struct {
    tiles_x: usize,
    tiles_y: usize,
    /// How far one height is from the next.
    cell_m: f32,
    /// The place of the very first height.
    first_x_m: f32,
    first_y_m: f32,
    offsets: []const u8,
    bits: []const u8,

    pub fn init(bytes: []const u8) error{NoHeightMap}!Heights {
        if (bytes.len < head_bytes or !eql(u8, bytes[0..magic.len], magic)) {
            return error.NoHeightMap;
        }
        var numbers: [5]u32 = undefined;
        for (&numbers, 0..) |*number, index| {
            number.* = readInt(u32, bytes[magic.len + 4 * index ..][0..4], .little);
        }
        const tiles_x: usize = numbers[0];
        const tiles_y: usize = numbers[1];
        const offset_bytes: usize = 4 * tiles_x * tiles_y;
        if (bytes.len < head_bytes + offset_bytes) {
            return error.NoHeightMap;
        }
        return .{
            .tiles_x = tiles_x,
            .tiles_y = tiles_y,
            .cell_m = @bitCast(numbers[2]),
            .first_x_m = @bitCast(numbers[3]),
            .first_y_m = @bitCast(numbers[4]),
            .offsets = bytes[head_bytes..][0..offset_bytes],
            .bits = bytes[head_bytes + offset_bytes ..],
        };
    }

    fn bitsOf(self: Heights, tile_x: i32, tile_y: i32) ?[]const u8 {
        if (tile_x < 0 or tile_y < 0 or tile_x >= self.tiles_x or tile_y >= self.tiles_y) {
            return null;
        }
        const row: usize = @intCast(tile_y);
        const column: usize = @intCast(tile_x);
        const offset: u32 = readInt(u32, self.offsets[4 * (row * self.tiles_x + column) ..][0..4], .little);
        if (offset == no_tile or offset > self.bits.len) {
            return null;
        }
        return self.bits[offset..];
    }

    pub fn hasTile(self: Heights, tile_x: i32, tile_y: i32) bool {
        return self.bitsOf(tile_x, tile_y) != null;
    }

    /// Unpacks a tile, `false` where there is none. After `wanted` halvings the heights that lie `tile_side >> wanted`
    /// apart are there, and the others in `out_tile` are left as they were. All of them are there after `halvings`.
    pub fn unpackTile(
        self: Heights,
        tile_x: i32,
        tile_y: i32,
        wanted: u3,
        out_tile: *Tile,
    ) bool {
        const bytes: []const u8 = self.bitsOf(tile_x, tile_y) orelse {
            return false;
        };
        var reader: BitReader = .{ .bytes = bytes };
        const corner: u16 = @intCast(reader.take(16));
        out_tile[0] = @bitCast(corner);
        const stored: u32 = reader.take(3);
        for (0..@min(wanted, halvings)) |halving| {
            for (halvesOf(halving)) |half| {
                if (halving >= stored) {
                    fillByGuess(half, out_tile);
                    continue;
                }
                const rice_power: u4 = @intCast(reader.take(4));
                if (rice_power == no_errors) {
                    fillByGuess(half, out_tile);
                    continue;
                }
                const step_power: u5 = @intCast(reader.take(3));
                for (0..half.lines) |line| {
                    for (0..half.count) |index| {
                        const err: i32 = unfolded(reader.takeRice(rice_power)) << step_power;
                        out_tile[half.place(line, index)] = @truncate(half.guess(out_tile, line, index) + err);
                    }
                }
            }
        }
        return true;
    }
};

/// How much each of four heights in a row counts at `part` of the way from the second to the third.
fn curveWeights(part: f32) [4]f32 {
    const squared: f32 = part * part;
    const cubed: f32 = squared * part;
    return .{
        0.5 * (2.0 * squared - cubed - part),
        0.5 * (3.0 * cubed - 5.0 * squared + 2.0),
        0.5 * (4.0 * squared - 3.0 * cubed + part),
        0.5 * (cubed - squared),
    };
}

/// The smooth surface through four by four heights, at a place between the middle ones.
fn smoothUnits(around: [4][4]f32, part_x: f32, part_y: f32) f32 {
    const weights_x: [4]f32 = curveWeights(part_x);
    const weights_y: [4]f32 = curveWeights(part_y);
    var units: f32 = 0.0;
    for (weights_y, around) |weight_y, row| {
        var in_row: f32 = 0.0;
        for (weights_x, row) |weight_x, height| {
            in_row += weight_x * height;
        }
        units += weight_y * in_row;
    }
    return units;
}

/// Reads heights at any place, and keeps the tiles it has unpacked last. It is large (130 KB), so it lies in an
/// allocation or in a global, never on a stack. Two threads need two of them.
pub const Reader = struct {
    heights: Heights,
    /// A tile's slot follows from its number, so the four tiles around any corner have a slot each.
    kept: [slots_along * slots_along]Slot = @splat(.{}),

    const slots_along: usize = 4;

    const Slot = struct {
        tile_x: i32 = minInt(i32),
        tile_y: i32 = minInt(i32),
        has_ground: bool = false,
        tile: Tile = undefined,
    };

    /// The height with this number, counted from the pack's first along x and along y, in units.
    pub fn cell(self: *Reader, x: i32, y: i32) ?i16 {
        const side: i32 = tile_side;
        const tile_x: i32 = @divFloor(x, side);
        const tile_y: i32 = @divFloor(y, side);
        const slot_x: usize = @intCast(@mod(tile_x, _i32(slots_along)));
        const slot_y: usize = @intCast(@mod(tile_y, _i32(slots_along)));
        const slot: *Slot = &self.kept[slot_y * slots_along + slot_x];
        if (slot.tile_x != tile_x or slot.tile_y != tile_y) {
            slot.tile_x = tile_x;
            slot.tile_y = tile_y;
            slot.has_ground = self.heights.unpackTile(tile_x, tile_y, halvings, &slot.tile);
        }
        if (!slot.has_ground) {
            return null;
        }
        const in_tile_x: usize = @intCast(x - tile_x * side);
        const in_tile_y: usize = @intCast(y - tile_y * side);
        return slot.tile[in_tile_y * tile_side + in_tile_x];
    }

    /// How high the ground is at a place, in meters, or null where the land has no ground.
    ///
    /// Between the heights of the map runs a smooth surface that goes through all of them: the cubic curve of Catmull
    /// and Rom through four heights along x, four times, and one through the four results along y. Its slope has no
    /// jump, so no crease of the grid shows on a hillside.
    pub fn heightAt(self: *Reader, x_m: f32, y_m: f32) ?f32 {
        const along_x: f32 = (x_m - self.heights.first_x_m) / self.heights.cell_m;
        const along_y: f32 = (y_m - self.heights.first_y_m) / self.heights.cell_m;
        const x: i32 = @floor(along_x);
        const y: i32 = @floor(along_y);
        const here: i16 = self.cell(x, y) orelse {
            return null;
        };
        var around: [4][4]f32 = undefined;
        for (&around, 0..) |*row_units, row| {
            for (row_units, 0..) |*units, column| {
                // Over the rim of the land the ground goes on level.
                units.* = _f32(self.cell(x + _i32(column) - 1, y + _i32(row) - 1) orelse here);
            }
        }
        return smoothUnits(around, along_x - _f32(x), along_y - _f32(y)) * unit_m;
    }
};

// ---- Packing ----

/// What `packHeights` packs.
pub const HeightSource = struct {
    tiles_x: usize,
    tiles_y: usize,
    cell_m: f32,
    first_x_m: f32,
    first_y_m: f32,
    /// In units, row after row over the whole land: `tiles_x * tile_side` in a row. A tile of nothing but `no_ground`
    /// is left out, and no other tile may have any.
    heights: []const i16,
    /// For each tile how many halvings are stored: `halvings` for all its heights, one less for every second.
    detail: []const u3,
    /// How coarse an error may be stored: its step is at most the usual size of the errors times this.
    step_share: f32 = 1.0,
};

const BitWriter = struct {
    bytes: *ArrayList(u8),
    waiting: u64 = 0,
    waiting_count: u7 = 0,

    fn put(self: *BitWriter, gpa: Allocator, bits: u32, count: u6) !void {
        self.waiting |= @as(u64, bits) << @intCast(self.waiting_count);
        self.waiting_count += count;
        while (self.waiting_count >= 8) {
            try self.bytes.append(gpa, @truncate(self.waiting));
            self.waiting >>= 8;
            self.waiting_count -= 8;
        }
    }

    fn putRice(self: *BitWriter, gpa: Allocator, number: u32, power: u4) !void {
        const ones: u32 = number >> power;
        if (ones >= most_ones) {
            try self.put(gpa, (@as(u32, 1) << @intCast(most_ones)) - 1, @intCast(most_ones));
            try self.put(gpa, number, 17);
            return;
        }
        try self.put(gpa, (@as(u32, 1) << @intCast(ones)) - 1, @intCast(ones + 1));
        const rest_mask: u32 = (@as(u32, 1) << power) - 1;
        try self.put(gpa, number & rest_mask, power);
    }

    fn finish(self: *BitWriter, gpa: Allocator) !void {
        if (self.waiting_count > 0) {
            try self.bytes.append(gpa, @truncate(self.waiting));
        }
        self.waiting = 0;
        self.waiting_count = 0;
    }
};

fn riceBits(numbers: []const u32, power: u4) usize {
    var bits: usize = 0;
    for (numbers) |number| {
        const ones: u32 = number >> power;
        bits += if (ones >= most_ones) most_ones + 17 else ones + 1 + power;
    }
    return bits;
}

fn bestRicePower(numbers: []const u32) u4 {
    var best: u4 = 0;
    var fewest_bits: usize = maxInt(usize);
    for (0..largest_rice_power + 1) |power| {
        const bits: usize = riceBits(numbers, @intCast(power));
        if (bits < fewest_bits) {
            fewest_bits = bits;
            best = @intCast(power);
        }
    }
    return best;
}

/// The step in which the errors of one half are stored, as a power of two.
fn stepPowerOf(
    half: Half,
    wanted: *const Tile,
    known: *const Tile,
    step_share: f32,
) u3 {
    var sum_of_squares: f32 = 0.0;
    for (0..half.lines) |line| {
        for (0..half.count) |index| {
            const err: f32 = _f32(wanted[half.place(line, index)] - half.guess(known, line, index));
            sum_of_squares += err * err;
        }
    }
    const usual_error: f32 = sqrt(sum_of_squares / _f32(half.lines * half.count));
    var power: u3 = 0;
    while (power < largest_step_power and _f32(@as(u32, 2) << power) <= usual_error * step_share) {
        power += 1;
    }
    return power;
}

fn packTile(
    gpa: Allocator,
    wanted: *const Tile,
    detail: u3,
    step_share: f32,
    out_bytes: *ArrayList(u8),
) !void {
    // What the reader will have at this point of its work.
    var known: Tile = @splat(0);
    known[0] = wanted[0];
    var writer: BitWriter = .{ .bytes = out_bytes };
    const corner: u16 = @bitCast(wanted[0]);
    try writer.put(gpa, corner, 16);
    try writer.put(gpa, detail, 3);
    var errors: [tile_side * tile_side / 2]u32 = undefined;
    for (0..detail) |halving| {
        for (halvesOf(halving)) |half| {
            const step_power: u3 = stepPowerOf(half, wanted, &known, step_share);
            const half_a_step: i32 = (@as(i32, 1) << step_power) >> 1;
            var count: usize = 0;
            for (0..half.lines) |line| {
                for (0..half.count) |index| {
                    const place: usize = half.place(line, index);
                    const guess: i32 = half.guess(&known, line, index);
                    const steps: i32 = (@as(i32, wanted[place]) - guess + half_a_step) >> step_power;
                    known[place] = @intCast(guess + (steps << step_power));
                    errors[count] = folded(steps);
                    count += 1;
                }
            }
            if (allEqual(u32, errors[0..count], 0)) {
                try writer.put(gpa, no_errors, 4);
                continue;
            }
            const rice_power: u4 = bestRicePower(errors[0..count]);
            try writer.put(gpa, rice_power, 4);
            try writer.put(gpa, step_power, 3);
            for (errors[0..count]) |number| {
                try writer.putRice(gpa, number, rice_power);
            }
        }
    }
    try writer.finish(gpa);
}

fn appendNumber(gpa: Allocator, bytes: *ArrayList(u8), number: u32) !void {
    try bytes.appendSlice(gpa, &std.mem.toBytes(std.mem.nativeToLittle(u32, number)));
}

/// Packs a land. The caller owns the bytes.
pub fn packHeights(gpa: Allocator, source: HeightSource) ![]u8 {
    const tile_count: usize = source.tiles_x * source.tiles_y;
    if (source.heights.len != tile_count * tile_side * tile_side or source.detail.len != tile_count) {
        return error.WrongCount;
    }
    var offsets: ArrayList(u8) = .empty;
    defer offsets.deinit(gpa);
    var bits: ArrayList(u8) = .empty;
    defer bits.deinit(gpa);
    const row_length: usize = source.tiles_x * tile_side;
    for (0..source.tiles_y) |tile_y| {
        for (0..source.tiles_x) |tile_x| {
            var tile: Tile = undefined;
            var empty_count: usize = 0;
            for (0..tile_side) |row| {
                const first: usize = (tile_y * tile_side + row) * row_length + tile_x * tile_side;
                for (tile[row * tile_side ..][0..tile_side], source.heights[first..][0..tile_side]) |*to, height| {
                    to.* = height;
                    empty_count += @intFromBool(height == no_ground);
                }
            }
            if (empty_count == tile.len) {
                try appendNumber(gpa, &offsets, no_tile);
                continue;
            }
            if (empty_count > 0) {
                return error.HoleInATile;
            }
            try appendNumber(gpa, &offsets, @intCast(bits.items.len));
            const detail: u3 = @min(source.detail[tile_y * source.tiles_x + tile_x], halvings);
            try packTile(gpa, &tile, detail, source.step_share, &bits);
        }
    }
    var out: ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    try out.appendSlice(gpa, magic);
    try appendNumber(gpa, &out, @intCast(source.tiles_x));
    try appendNumber(gpa, &out, @intCast(source.tiles_y));
    for ([_]f32{ source.cell_m, source.first_x_m, source.first_y_m }) |number| {
        try appendNumber(gpa, &out, @bitCast(number));
    }
    try out.appendSlice(gpa, offsets.items);
    try out.appendSlice(gpa, bits.items);
    return out.toOwnedSlice(gpa);
}

// ---- Water ----

/// One step of a place on a line of water, in meters. 16 bits reach 16 km to each side with it.
pub const place_unit_m: f32 = 0.5;

pub const LineKind = enum(u32) {
    /// A closed line around a lake or a wide river, or around an island in one.
    shore,
    /// The middle of a stream, downward.
    stream,
    /// The middle of the water that runs through a lake or a wide river, downward.
    current,
    /// The middle of a path that feet have worn into the ground, from one end to the other. It is no water, but it lies
    /// on the same land and is asked for at the same places.
    path,

    pub fn isClosed(self: LineKind) bool {
        return self == .shore;
    }
};

pub const WaterLine = struct {
    kind: LineKind,
    width_m: f32,
    first_point: u32,
    point_count: u32,
};

pub const WaterPoint = extern struct {
    x_m: f32,
    y_m: f32,
    level_m: f32,
};

/// A straight piece of a line. In a closed one the last point is followed by the first.
pub const Piece = struct {
    line: u32,
    from: u32,
    to: u32,
};

/// What water there is at a place.
pub const WaterHere = struct {
    /// How far it is to the nearest shore: over zero in the water, under zero on land. Beyond the reach of
    /// `gather` it is the reach.
    in_shore_m: f32,
    /// How high the water stands, at that shore or at the place itself.
    shore_level_m: f32,
    /// How far it is to the middle of the nearest stream, or the reach.
    to_stream_m: f32,
    stream_width_m: f32,
    stream_level_m: f32,
    /// Which way that stream or current runs, one meter long, or zero without one.
    downstream: [2]f32,
    /// How far it is to the middle of the path whose edge is nearest, or the reach, and how wide that path is.
    to_path_m: f32,
    path_width_m: f32,
};

/// A straight piece of a line of water, with all that belongs to it.
pub const NearPiece = extern struct {
    from: WaterPoint,
    to: WaterPoint,
    kind: LineKind,
    width_m: f32,
};

/// The squares over a land, `count_x` along x.
const Squares = struct {
    low_x_m: f32,
    low_y_m: f32,
    count_x: usize,
    count_y: usize,

    const side_m: f32 = 64.0;

    fn along(place_m: f32, low_m: f32, count: usize) usize {
        const square: f32 = @floor((place_m - low_m) / side_m);
        return @trunc(clamp(square, 0.0, _f32(count - 1)));
    }

    fn alongX(self: Squares, x_m: f32) usize {
        return along(x_m, self.low_x_m, self.count_x);
    }

    fn alongY(self: Squares, y_m: f32) usize {
        return along(y_m, self.low_y_m, self.count_y);
    }

    /// All squares that the box around two places touches: the first and the last along x, then along y.
    fn touched(self: Squares, from: WaterPoint, to: WaterPoint) [4]usize {
        return .{
            self.alongX(@min(from.x_m, to.x_m)),
            self.alongX(@max(from.x_m, to.x_m)),
            self.alongY(@min(from.y_m, to.y_m)),
            self.alongY(@max(from.y_m, to.y_m)),
        };
    }
};

/// Whether the corner of a square lies in water, and how high that stands.
const Corner = extern struct {
    is_wet: u32 = 0,
    level_m: f32 = 0.0,
};

/// The corners of some squares next to each other, row after row. It owns nothing.
const Corners = struct {
    low_x_m: f32,
    low_y_m: f32,
    count_x: usize,
    count_y: usize,
    all: []align(1) const Corner,
};

/// Pieces of water around one part of the land. It owns nothing.
const WaterView = struct {
    pieces: []align(1) const NearPiece,
    corners: Corners,
    reach_m: f32,

    fn at(self: WaterView, place: [2]f32) WaterHere {
        const reach_squared: f32 = self.reach_m * self.reach_m;
        const corners: Corners = self.corners;
        const column: usize = Squares.along(place[0], corners.low_x_m, corners.count_x);
        const row: usize = Squares.along(place[1], corners.low_y_m, corners.count_y);
        const square_corner: Corner = corners.all[row * corners.count_x + column];
        const corner: [2]f32 = .{
            corners.low_x_m + Squares.side_m * _f32(column),
            corners.low_y_m + Squares.side_m * _f32(row),
        };
        var is_wet: bool = square_corner.is_wet != 0;
        // How far on the way from the corner the last shore was crossed, and its level.
        var crossed_after_m: f32 = 0.0;
        var crossed_level_m: f32 = square_corner.level_m;
        var shore_squared: f32 = reach_squared;
        var shore_level_m: f32 = 0.0;
        var stream_squared: f32 = reach_squared;
        var current_squared: f32 = reach_squared;
        var to_path_m: f32 = self.reach_m;
        var path_width_m: f32 = 0.0;
        var stream_width_m: f32 = 0.0;
        var stream_level_m: f32 = 0.0;
        var stream_step: [2]f32 = .{ 0.0, 0.0 };
        var current_step: [2]f32 = .{ 0.0, 0.0 };
        for (self.pieces) |piece| {
            const step: [2]f32 = .{ piece.to.x_m - piece.from.x_m, piece.to.y_m - piece.from.y_m };
            const away: [2]f32 = .{ place[0] - piece.from.x_m, place[1] - piece.from.y_m };
            const length_squared: f32 = step[0] * step[0] + step[1] * step[1];
            const along: f32 = away[0] * step[0] + away[1] * step[1];
            const part: f32 = if (length_squared > 0.0) clamp01(along / length_squared) else 0.0;
            const beside: [2]f32 = .{ away[0] - part * step[0], away[1] - part * step[1] };
            const squared: f32 = beside[0] * beside[0] + beside[1] * beside[1];
            const level_m: f32 = piece.from.level_m + part * (piece.to.level_m - piece.from.level_m);
            switch (piece.kind) {
                .shore => {
                    for (crossingsOf(piece, corner, place)) |crossing| {
                        const after_m: f32 = crossing orelse continue;
                        is_wet = !is_wet;
                        if (after_m >= crossed_after_m) {
                            crossed_after_m = after_m;
                            crossed_level_m = piece.from.level_m;
                        }
                    }
                    if (squared < shore_squared) {
                        shore_squared = squared;
                        shore_level_m = level_m;
                    }
                },
                .stream => {
                    if (squared < stream_squared) {
                        stream_squared = squared;
                        stream_width_m = piece.width_m;
                        stream_level_m = level_m;
                        stream_step = step;
                    }
                },
                .current => {
                    if (squared < current_squared) {
                        current_squared = squared;
                        current_step = step;
                    }
                },
                .path => {
                    // Where a narrow path meets a wide one, the wide one goes on.
                    const middle_m: f32 = sqrt(squared);
                    if (middle_m - 0.5 * piece.width_m < to_path_m - 0.5 * path_width_m) {
                        to_path_m = middle_m;
                        path_width_m = piece.width_m;
                    }
                },
            }
        }
        const has_current: bool = current_step[0] != 0.0 or current_step[1] != 0.0;
        const shore_m: f32 = sqrt(shore_squared);
        const runs_as: [2]f32 = if (is_wet and has_current) current_step else stream_step;
        const run_length: f32 = sqrt(runs_as[0] * runs_as[0] + runs_as[1] * runs_as[1]);
        const per_length: f32 = if (run_length > 0.0) 1.0 / run_length else 0.0;
        return .{
            .in_shore_m = if (is_wet) shore_m else -shore_m,
            .shore_level_m = if (is_wet and shore_squared >= reach_squared) crossed_level_m else shore_level_m,
            .to_stream_m = sqrt(stream_squared),
            .stream_width_m = stream_width_m,
            .stream_level_m = stream_level_m,
            .downstream = .{ runs_as[0] * per_length, runs_as[1] * per_length },
            .to_path_m = to_path_m,
            .path_width_m = path_width_m,
        };
    }

    /// Where the way from the corner along x, and then along y to the place, crosses a piece of a shore: after how many
    /// meters. Each end of a piece belongs to one side of the way only, so a way through a point where two pieces meet
    /// counts them once.
    fn crossingsOf(piece: NearPiece, corner: [2]f32, place: [2]f32) [2]?f32 {
        var crossings: [2]?f32 = .{ null, null };
        // Along x, at the corner's y.
        if ((piece.from.y_m > corner[1]) != (piece.to.y_m > corner[1])) {
            const part: f32 = (corner[1] - piece.from.y_m) / (piece.to.y_m - piece.from.y_m);
            const x_m: f32 = piece.from.x_m + part * (piece.to.x_m - piece.from.x_m);
            if ((x_m > corner[0]) != (x_m > place[0])) {
                crossings[0] = @abs(x_m - corner[0]);
            }
        }
        // Along y, at the place's x.
        if ((piece.from.x_m > place[0]) != (piece.to.x_m > place[0])) {
            const part: f32 = (place[0] - piece.from.x_m) / (piece.to.x_m - piece.from.x_m);
            const y_m: f32 = piece.from.y_m + part * (piece.to.y_m - piece.from.y_m);
            if ((y_m > corner[1]) != (y_m > place[1])) {
                crossings[1] = @abs(place[0] - corner[0]) + @abs(y_m - corner[1]);
            }
        }
        return crossings;
    }
};

/// The water around one part of the land. The caller owns its memory and frees it with `deinit`.
pub const Nearby = struct {
    pieces: ArrayList(NearPiece) = .empty,
    /// The corners of all squares that the box touches: the place of the first, and how many there are along x.
    corners: ArrayList(Corner) = .empty,
    low_x_m: f32 = 0.0,
    low_y_m: f32 = 0.0,
    count_x: usize = 0,
    reach_m: f32 = 0.0,

    pub fn deinit(self: *Nearby, gpa: Allocator) void {
        self.pieces.deinit(gpa);
        self.corners.deinit(gpa);
    }

    /// What water there is at a place of the box that was gathered for.
    pub fn at(self: *const Nearby, place: [2]f32) WaterHere {
        const view: WaterView = .{
            .pieces = self.pieces.items,
            .corners = .{
                .low_x_m = self.low_x_m,
                .low_y_m = self.low_y_m,
                .count_x = self.count_x,
                .count_y = self.corners.items.len / self.count_x,
                .all = self.corners.items,
            },
            .reach_m = self.reach_m,
        };
        return view.at(place);
    }
};

/// How many straight pieces a line has.
fn pieceCount(line: WaterLine) u32 {
    return if (line.kind.isClosed()) line.point_count else line.point_count -| 1;
}

fn pieceOf(line: WaterLine, number: u32, index: u32) Piece {
    const next: u32 = if (index + 1 == line.point_count) 0 else index + 1;
    return .{ .line = number, .from = line.first_point + index, .to = line.first_point + next };
}

/// Squares that reach over all points, with a dry margin on the side of the least x and y.
fn squaresAround(points: []const WaterPoint) Squares {
    var low: [2]f32 = .{ 0.0, 0.0 };
    var high: [2]f32 = .{ 0.0, 0.0 };
    for (points) |point| {
        low = .{ @min(low[0], point.x_m), @min(low[1], point.y_m) };
        high = .{ @max(high[0], point.x_m), @max(high[1], point.y_m) };
    }
    const low_x_m: f32 = (@floor(low[0] / Squares.side_m) - 1.0) * Squares.side_m;
    const low_y_m: f32 = (@floor(low[1] / Squares.side_m) - 1.0) * Squares.side_m;
    const across_x: f32 = @ceil((high[0] - low_x_m) / Squares.side_m);
    const across_y: f32 = @ceil((high[1] - low_y_m) / Squares.side_m);
    return .{
        .low_x_m = low_x_m,
        .low_y_m = low_y_m,
        .count_x = @trunc(across_x + 1.0),
        .count_y = @trunc(across_y + 1.0),
    };
}

/// Whether the corner of each square lies in the water. Along the lower side of each row of squares every shore that
/// is crossed turns water into land, or land into water, for all corners behind it, and the last one before a corner
/// says how high the water stands there. The caller owns the answer.
fn cornersOf(
    gpa: Allocator,
    squares: Squares,
    lines: []const WaterLine,
    points: []const WaterPoint,
) Allocator.Error![]Corner {
    const square_count: usize = squares.count_x * squares.count_y;
    const corners: []Corner = try gpa.alloc(Corner, square_count);
    errdefer gpa.free(corners);
    @memset(corners, .{});
    // Between each corner and the one before it: where the last shore is crossed.
    const last_x_m: []f32 = try gpa.alloc(f32, square_count);
    defer gpa.free(last_x_m);
    @memset(last_x_m, -floatMax(f32));
    for (lines, 0..) |line, number| {
        if (!line.kind.isClosed()) {
            continue;
        }
        for (0..pieceCount(line)) |index| {
            const piece: Piece = pieceOf(line, @intCast(number), @intCast(index));
            const from: WaterPoint = points[piece.from];
            const to: WaterPoint = points[piece.to];
            const touched: [4]usize = squares.touched(from, to);
            for (touched[2]..touched[3] + 1) |row| {
                const corner_y_m: f32 = squares.low_y_m + Squares.side_m * _f32(row);
                if ((from.y_m > corner_y_m) == (to.y_m > corner_y_m)) {
                    continue;
                }
                const part: f32 = (corner_y_m - from.y_m) / (to.y_m - from.y_m);
                const x_m: f32 = from.x_m + part * (to.x_m - from.x_m);
                const behind: usize = @ceil((x_m - squares.low_x_m) / Squares.side_m);
                if (behind < squares.count_x) {
                    const square: usize = row * squares.count_x + behind;
                    corners[square].is_wet ^= 1;
                    if (x_m > last_x_m[square]) {
                        last_x_m[square] = x_m;
                        corners[square].level_m = from.level_m;
                    }
                }
            }
        }
    }
    for (0..squares.count_y) |row| {
        var before: Corner = .{};
        const first: usize = row * squares.count_x;
        for (corners[first..][0..squares.count_x], last_x_m[first..][0..squares.count_x]) |*corner, crossed_x_m| {
            const is_crossed: bool = crossed_x_m > -floatMax(f32);
            corner.* = .{
                .is_wet = before.is_wet ^ corner.is_wet,
                .level_m = if (is_crossed) corner.level_m else before.level_m,
            };
            before = corner.*;
        }
    }
    return corners;
}

/// The lines of all water of a land, and which of them are where. It owns its memory.
pub const Waters = struct {
    lines: []WaterLine,
    points: []WaterPoint,
    squares: Squares,
    /// Where the pieces of each square begin in `pieces`, and behind the last square's the end.
    first_piece: []u32,
    pieces: []Piece,
    corners: []Corner,

    /// Notes for each square which pieces touch it. The first round counts them, the second puts them in their places.
    /// The waters take over `lines` and `points`, which `gpa` made.
    fn sorted(
        gpa: Allocator,
        lines: []WaterLine,
        points: []WaterPoint,
    ) Allocator.Error!Waters {
        const squares: Squares = squaresAround(points);
        const square_count: usize = squares.count_x * squares.count_y;
        const first_piece: []u32 = try gpa.alloc(u32, square_count + 1);
        errdefer gpa.free(first_piece);
        @memset(first_piece, 0);
        for (lines, 0..) |line, number| {
            for (0..pieceCount(line)) |index| {
                const piece: Piece = pieceOf(line, @intCast(number), @intCast(index));
                const touched: [4]usize = squares.touched(points[piece.from], points[piece.to]);
                for (touched[2]..touched[3] + 1) |row| {
                    for (touched[0]..touched[1] + 1) |column| {
                        first_piece[row * squares.count_x + column] += 1;
                    }
                }
            }
        }
        var before: u32 = 0;
        for (first_piece) |*first| {
            const count: u32 = first.*;
            first.* = before;
            before += count;
        }
        const pieces: []Piece = try gpa.alloc(Piece, before);
        errdefer gpa.free(pieces);
        // While the pieces are put in, each square's beginning moves on to its end, which is the next one's beginning.
        for (lines, 0..) |line, number| {
            for (0..pieceCount(line)) |index| {
                const piece: Piece = pieceOf(line, @intCast(number), @intCast(index));
                const touched: [4]usize = squares.touched(points[piece.from], points[piece.to]);
                for (touched[2]..touched[3] + 1) |row| {
                    for (touched[0]..touched[1] + 1) |column| {
                        const next: *u32 = &first_piece[row * squares.count_x + column];
                        pieces[next.*] = piece;
                        next.* += 1;
                    }
                }
            }
        }
        var square: usize = square_count;
        while (square > 0) : (square -= 1) {
            first_piece[square] = first_piece[square - 1];
        }
        first_piece[0] = 0;
        return .{
            .lines = lines,
            .points = points,
            .squares = squares,
            .first_piece = first_piece,
            .pieces = pieces,
            .corners = try cornersOf(gpa, squares, lines, points),
        };
    }

    /// Unpacks what `packWaters` packed.
    pub fn unpack(gpa: Allocator, bytes: []const u8) (Allocator.Error || error{NoWaters})!Waters {
        const water_head_bytes: usize = water_magic.len + 8;
        if (bytes.len < water_head_bytes or !eql(u8, bytes[0..water_magic.len], water_magic)) {
            return error.NoWaters;
        }
        const line_count: u32 = readInt(u32, bytes[water_magic.len..][0..4], .little);
        const point_count: u32 = readInt(u32, bytes[water_magic.len + 4 ..][0..4], .little);
        const lines: []WaterLine = try gpa.alloc(WaterLine, line_count);
        errdefer gpa.free(lines);
        const points: []WaterPoint = try gpa.alloc(WaterPoint, point_count);
        errdefer gpa.free(points);
        var reader: BitReader = .{ .bytes = bytes[water_head_bytes..] };
        var next_point: u32 = 0;
        for (lines) |*line| {
            const kind: LineKind = @fromBackingInt(reader.take(2));
            const width_m: f32 = 0.25 * _f32(reader.take(8));
            const count: u32 = reader.take(16);
            if (count == 0 or count > point_count - next_point) {
                return error.NoWaters;
            }
            line.* = .{ .kind = kind, .width_m = width_m, .first_point = next_point, .point_count = count };
            var place: [2]i32 = .{ signed16(reader.take(16)), signed16(reader.take(16)) };
            var level: i32 = signed16(reader.take(16));
            const place_power: u4 = @intCast(reader.take(4));
            const level_power: u4 = @intCast(reader.take(4));
            var step: [2]i32 = .{ 0, 0 };
            for (points[next_point..][0..count], 0..) |*point, index| {
                if (index > 0) {
                    for (&step, &place) |*along, *coordinate| {
                        along.* += unfolded(reader.takeRice(place_power));
                        coordinate.* += along.*;
                    }
                    const drop: u32 = reader.takeRice(level_power);
                    level -= if (kind.isClosed()) unfolded(drop) else @intCast(drop);
                }
                point.* = .{
                    .x_m = _f32(place[0]) * place_unit_m,
                    .y_m = _f32(place[1]) * place_unit_m,
                    .level_m = _f32(level) * unit_m,
                };
            }
            next_point += count;
        }
        if (next_point != point_count) {
            return error.NoWaters;
        }
        return sorted(gpa, lines, points);
    }

    pub fn deinit(self: *Waters, gpa: Allocator) void {
        gpa.free(self.lines);
        gpa.free(self.points);
        gpa.free(self.first_piece);
        gpa.free(self.pieces);
        gpa.free(self.corners);
        self.* = undefined;
    }

    /// Collects the pieces that lie within `reach_m` of the box from `low` to `high`, for `Nearby.at`.
    /// `gpa` holds what `out_nearby` collects, which stays its caller's.
    pub fn gather(
        self: *const Waters,
        gpa: Allocator,
        low: [2]f32,
        high: [2]f32,
        reach_m: f32,
        out_nearby: *Nearby,
    ) Allocator.Error!void {
        out_nearby.pieces.clearRetainingCapacity();
        out_nearby.reach_m = reach_m;
        const squares: Squares = self.squares;
        const first_x: usize = squares.alongX(low[0] - reach_m);
        const last_x: usize = squares.alongX(high[0] + reach_m);
        const first_y: usize = squares.alongY(low[1] - reach_m);
        const last_y: usize = squares.alongY(high[1] + reach_m);
        const first_corner_x: usize = squares.alongX(low[0]);
        const first_corner_y: usize = squares.alongY(low[1]);
        const corner_count_x: usize = squares.alongX(high[0]) - first_corner_x + 1;
        out_nearby.low_x_m = squares.low_x_m + Squares.side_m * _f32(first_corner_x);
        out_nearby.low_y_m = squares.low_y_m + Squares.side_m * _f32(first_corner_y);
        out_nearby.count_x = corner_count_x;
        out_nearby.corners.clearRetainingCapacity();
        for (first_corner_y..squares.alongY(high[1]) + 1) |row| {
            const first: usize = row * squares.count_x + first_corner_x;
            try out_nearby.corners.appendSlice(gpa, self.corners[first..][0..corner_count_x]);
        }
        for (first_y..last_y + 1) |row| {
            for (first_x..last_x + 1) |column| {
                const square: usize = row * squares.count_x + column;
                for (self.pieces[self.first_piece[square]..self.first_piece[square + 1]]) |piece| {
                    // A piece that touches several squares counts once: in the first of them that is looked at.
                    const from: WaterPoint = self.points[piece.from];
                    const to: WaterPoint = self.points[piece.to];
                    const touched: [4]usize = squares.touched(from, to);
                    if (column != @max(touched[0], first_x) or row != @max(touched[2], first_y)) {
                        continue;
                    }
                    const line: WaterLine = self.lines[piece.line];
                    try out_nearby.pieces.append(gpa, .{
                        .from = from,
                        .to = to,
                        .kind = line.kind,
                        .width_m = line.width_m,
                    });
                }
            }
        }
    }
};

/// All that is known about a box of the land, in one run of bytes: for a thread that has no map of its own, as a web
/// worker. `cut` makes the bytes, `init` reads them, and the answers are the same as from the whole map. It owns
/// nothing.
pub const Cutout = struct {
    head: Head,
    /// Row after row, `head.count_x` in a row.
    heights: []align(1) const i16,
    corners: []align(1) const Corner,
    waters: []align(1) const NearPiece,

    const Head = extern struct {
        /// The number of its first height along x and y, and how many there are.
        first_x: i32,
        first_y: i32,
        count_x: u32,
        count_y: u32,
        water_count: u32,
        corner_count_x: u32,
        corner_count_y: u32,
        cell_m: f32,
        map_x_m: f32,
        map_y_m: f32,
        reach_m: f32,
        first_corner: [2]f32,
        low: [2]f32,
        high: [2]f32,
    };

    /// Cuts out the box from `low` to `high`, with the water up to `reach_m` around it. The caller owns the bytes.
    pub fn cut(
        gpa: Allocator,
        reader: *Reader,
        waters: *const Waters,
        low: [2]f32,
        high: [2]f32,
        reach_m: f32,
    ) Allocator.Error![]u8 {
        const heights: Heights = reader.heights;
        var nearby: Nearby = .{};
        defer nearby.deinit(gpa);
        try waters.gather(gpa, low, high, reach_m, &nearby);
        // The curve through four heights needs one more before the box and two behind it.
        const first_x: i32 = floori(i32, (low[0] - heights.first_x_m) / heights.cell_m) - 1;
        const first_y: i32 = floori(i32, (low[1] - heights.first_y_m) / heights.cell_m) - 1;
        const last_x: i32 = floori(i32, (high[0] - heights.first_x_m) / heights.cell_m) + 2;
        const last_y: i32 = floori(i32, (high[1] - heights.first_y_m) / heights.cell_m) + 2;
        const head: Head = .{
            .first_x = first_x,
            .first_y = first_y,
            .count_x = @intCast(last_x - first_x + 1),
            .count_y = @intCast(last_y - first_y + 1),
            .water_count = @intCast(nearby.pieces.items.len),
            .corner_count_x = @intCast(nearby.count_x),
            .corner_count_y = @intCast(nearby.corners.items.len / nearby.count_x),
            .cell_m = heights.cell_m,
            .map_x_m = heights.first_x_m,
            .map_y_m = heights.first_y_m,
            .reach_m = reach_m,
            .first_corner = .{ nearby.low_x_m, nearby.low_y_m },
            .low = low,
            .high = high,
        };
        const height_count: usize = @as(usize, head.count_x) * head.count_y;
        const corner_bytes: []const u8 = sliceAsBytes(nearby.corners.items);
        const water_bytes: []const u8 = sliceAsBytes(nearby.pieces.items);
        const byte_count: usize =
            @sizeOf(Head) + height_count * @sizeOf(i16) + corner_bytes.len + water_bytes.len;
        var bytes: ArrayList(u8) = try .initCapacity(gpa, byte_count);
        errdefer bytes.deinit(gpa);
        bytes.appendSliceAssumeCapacity(asBytes(&head));
        for (0..head.count_y) |row| {
            for (0..head.count_x) |column| {
                const height: i16 = reader.cell(first_x + _i32(column), first_y + _i32(row)) orelse no_ground;
                bytes.appendSliceAssumeCapacity(asBytes(&height));
            }
        }
        bytes.appendSliceAssumeCapacity(corner_bytes);
        bytes.appendSliceAssumeCapacity(water_bytes);
        return bytes.toOwnedSlice(gpa);
    }

    /// Reads what `cut` made. All our targets keep numbers in memory the same way round.
    pub fn init(bytes: []const u8) error{NoCutout}!Cutout {
        if (bytes.len < @sizeOf(Head)) {
            return error.NoCutout;
        }
        const head: Head = bytesToValue(Head, bytes[0..@sizeOf(Head)]);
        const height_bytes: usize = @as(usize, head.count_x) * head.count_y * @sizeOf(i16);
        const corner_bytes: usize = @as(usize, head.corner_count_x) * head.corner_count_y * @sizeOf(Corner);
        const water_bytes: usize = @as(usize, head.water_count) * @sizeOf(NearPiece);
        const corners_at: usize = @sizeOf(Head) + height_bytes;
        const waters_at: usize = corners_at + corner_bytes;
        if (bytes.len != waters_at + water_bytes) {
            return error.NoCutout;
        }
        return .{
            .head = head,
            .heights = bytesAsSlice(i16, bytes[@sizeOf(Head)..corners_at]),
            .corners = bytesAsSlice(Corner, bytes[corners_at..waters_at]),
            .waters = bytesAsSlice(NearPiece, bytes[waters_at..]),
        };
    }

    /// The height with this number, counted as in the whole map, or null outside of the piece and of the land.
    fn cell(self: *const Cutout, x: i32, y: i32) ?i16 {
        const column: i32 = x - self.head.first_x;
        const row: i32 = y - self.head.first_y;
        if (column < 0 or row < 0 or column >= self.head.count_x or row >= self.head.count_y) {
            return null;
        }
        const place: usize = _usize(row) * self.head.count_x + _usize(column);
        const height: i16 = self.heights[place];
        return if (height == no_ground) null else height;
    }

    /// Whether a place lies in the box. Of any other, nothing is known: to ask for it is a mistake, and stops a program
    /// with checks.
    pub fn holds(self: *const Cutout, place: [2]f32) bool {
        const low: [2]f32 = self.head.low;
        const high: [2]f32 = self.head.high;
        return place[0] >= low[0] and place[1] >= low[1] and place[0] <= high[0] and place[1] <= high[1];
    }

    /// As `Reader.heightAt`, for a place in the box.
    pub fn heightAt(self: *const Cutout, x_m: f32, y_m: f32) ?f32 {
        assert(self.holds(.{ x_m, y_m }), @src());
        const along_x: f32 = (x_m - self.head.map_x_m) / self.head.cell_m;
        const along_y: f32 = (y_m - self.head.map_y_m) / self.head.cell_m;
        const x: i32 = @floor(along_x);
        const y: i32 = @floor(along_y);
        const here: i16 = self.cell(x, y) orelse {
            return null;
        };
        var around: [4][4]f32 = undefined;
        for (&around, 0..) |*row_units, row| {
            for (row_units, 0..) |*units, column| {
                units.* = _f32(self.cell(x + _i32(column) - 1, y + _i32(row) - 1) orelse here);
            }
        }
        return smoothUnits(around, along_x - _f32(x), along_y - _f32(y)) * unit_m;
    }

    fn allCorners(self: *const Cutout) Corners {
        return .{
            .low_x_m = self.head.first_corner[0],
            .low_y_m = self.head.first_corner[1],
            .count_x = self.head.corner_count_x,
            .count_y = self.head.corner_count_y,
            .all = self.corners,
        };
    }

    /// What water there is at a place of the box.
    pub fn waterAt(self: *const Cutout, place: [2]f32) WaterHere {
        assert(self.holds(place), @src());
        const view: WaterView = .{
            .pieces = self.waters,
            .corners = self.allCorners(),
            .reach_m = self.head.reach_m,
        };
        return view.at(place);
    }

    /// Collects the water around a smaller box in this one, as `Waters.gather` does. A question there looks at every
    /// piece of water it is given, so whoever asks for a thousand places close together gathers their water first.
    /// `gpa` holds what `out_nearby` collects, which stays its caller's.
    pub fn gather(
        self: *const Cutout,
        gpa: Allocator,
        low: [2]f32,
        high: [2]f32,
        out_nearby: *Nearby,
    ) Allocator.Error!void {
        const reach_m: f32 = self.head.reach_m;
        out_nearby.pieces.clearRetainingCapacity();
        out_nearby.reach_m = reach_m;
        const corners: Corners = self.allCorners();
        const first_x: usize = Squares.along(low[0], corners.low_x_m, corners.count_x);
        const last_x: usize = Squares.along(high[0], corners.low_x_m, corners.count_x);
        const first_y: usize = Squares.along(low[1], corners.low_y_m, corners.count_y);
        const last_y: usize = Squares.along(high[1], corners.low_y_m, corners.count_y);
        out_nearby.low_x_m = corners.low_x_m + Squares.side_m * _f32(first_x);
        out_nearby.low_y_m = corners.low_y_m + Squares.side_m * _f32(first_y);
        out_nearby.count_x = last_x - first_x + 1;
        out_nearby.corners.clearRetainingCapacity();
        for (first_y..last_y + 1) |row| {
            for (first_x..last_x + 1) |column| {
                try out_nearby.corners.append(gpa, corners.all[row * corners.count_x + column]);
            }
        }
        // The way from a square's corner to a place in the box may lead through land that lies before the box.
        const from_x_m: f32 = @min(low[0] - reach_m, out_nearby.low_x_m);
        const from_y_m: f32 = @min(low[1] - reach_m, out_nearby.low_y_m);
        for (self.waters) |piece| {
            const is_beside: bool = @max(piece.from.x_m, piece.to.x_m) < from_x_m or
                @min(piece.from.x_m, piece.to.x_m) > high[0] + reach_m or
                @max(piece.from.y_m, piece.to.y_m) < from_y_m or
                @min(piece.from.y_m, piece.to.y_m) > high[1] + reach_m;
            if (!is_beside) {
                try out_nearby.pieces.append(gpa, piece);
            }
        }
    }
};

/// A line for `packWaters`.
pub const LineSource = struct {
    kind: LineKind,
    width_m: f32,
    points: []const WaterPoint,
};

fn steppedPlace(point: WaterPoint) [2]i32 {
    return .{ @round(point.x_m / place_unit_m), @round(point.y_m / place_unit_m) };
}

/// Packs the water of a land. The caller owns the bytes.
pub fn packWaters(gpa: Allocator, lines: []const LineSource) ![]u8 {
    var out: ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    var point_count: u32 = 0;
    for (lines) |line| {
        if (line.points.len == 0 or line.points.len > maxInt(u16)) {
            return error.WrongCount;
        }
        point_count += @intCast(line.points.len);
    }
    try out.appendSlice(gpa, water_magic);
    try appendNumber(gpa, &out, @intCast(lines.len));
    try appendNumber(gpa, &out, point_count);
    var turns: ArrayList(u32) = .empty;
    defer turns.deinit(gpa);
    var drops: ArrayList(u32) = .empty;
    defer drops.deinit(gpa);
    var writer: BitWriter = .{ .bytes = &out };
    for (lines) |line| {
        turns.clearRetainingCapacity();
        drops.clearRetainingCapacity();
        const first: [2]i32 = steppedPlace(line.points[0]);
        const first_level: i32 = @round(line.points[0].level_m / unit_m);
        var before: [2]i32 = first;
        var step: [2]i32 = .{ 0, 0 };
        var level: i32 = first_level;
        for (line.points[1..]) |point| {
            const here: [2]i32 = steppedPlace(point);
            for (&step, &before, here) |*along, *coordinate, next| {
                const new_step: i32 = next - coordinate.*;
                try turns.append(gpa, folded(new_step - along.*));
                along.* = new_step;
                coordinate.* = next;
            }
            // In a stream a level that would rise stays. A path has none.
            const wanted_level: i32 = @round(point.level_m / unit_m);
            const next_level: i32 = if (line.kind.isClosed()) wanted_level else @min(level, wanted_level);
            const drop: i32 = level - next_level;
            try drops.append(gpa, if (line.kind.isClosed()) folded(drop) else @intCast(drop));
            level = next_level;
        }
        const place_power: u4 = bestRicePower(turns.items);
        const level_power: u4 = bestRicePower(drops.items);
        try writer.put(gpa, @backingInt(line.kind), 2);
        try writer.put(gpa, @round(clamp(line.width_m * 4.0, 0.0, 255.0)), 8);
        try writer.put(gpa, @intCast(line.points.len), 16);
        for ([_]i32{ first[0], first[1], first_level }) |number| {
            const small: i16 = cast(i16, number) orelse {
                return error.TooFar;
            };
            const bits: u16 = @bitCast(small);
            try writer.put(gpa, bits, 16);
        }
        try writer.put(gpa, place_power, 4);
        try writer.put(gpa, level_power, 4);
        for (drops.items, 0..) |drop, index| {
            try writer.putRice(gpa, turns.items[2 * index], place_power);
            try writer.putRice(gpa, turns.items[2 * index + 1], place_power);
            try writer.putRice(gpa, drop, level_power);
        }
    }
    try writer.finish(gpa);
    return out.toOwnedSlice(gpa);
}

// ---- Tests ----

const test_tiles: usize = 2;
const test_side: usize = test_tiles * tile_side;

/// Hills of a few hundred meters with rough ground on them, over two by two tiles. The caller owns them.
fn testHeights(gpa: Allocator, roughness_units: i32) ![]i16 {
    const heights: []i16 = try gpa.alloc(i16, test_side * test_side);
    var random_state: Random.DefaultPrng = .init(7);
    const random: Random = random_state.random();
    for (heights, 0..) |*height, index| {
        const x: f32 = _f32(index % test_side);
        const y: f32 = _f32(index / test_side);
        const hill_units: f32 = 3000.0 * sinRad(0.045 * x) * sinRad(0.031 * y + 0.4);
        const rough_units: i32 = random.intRangeAtMost(i32, -roughness_units, roughness_units);
        height.* = @intCast(roundi(i32, hill_units) + rough_units);
    }
    return heights;
}

fn testSource(heights: []const i16, detail: []const u3) HeightSource {
    return .{
        .tiles_x = test_tiles,
        .tiles_y = test_tiles,
        .cell_m = 8.0,
        .first_x_m = -100.0,
        .first_y_m = 40.0,
        .heights = heights,
        .detail = detail,
    };
}

test "every number comes back from its bits, small ones and those that are written whole" {
    var bytes: ArrayList(u8) = .empty;
    defer bytes.deinit(testing_allocator);
    const numbers = [_]i32{ 0, -1, 1, 7, -300, 65535, -65535, 3 };
    var writer: BitWriter = .{ .bytes = &bytes };
    for (numbers) |number| {
        try writer.putRice(testing_allocator, folded(number), 2);
    }
    try writer.finish(testing_allocator);
    var reader: BitReader = .{ .bytes = bytes.items };
    for (numbers) |number| {
        try expectEqual(number, unfolded(reader.takeRice(2)));
    }
}

test "without coarse steps every height comes back as it was, and smooth land takes a quarter of the room" {
    const heights: []i16 = try testHeights(testing_allocator, 0);
    defer testing_allocator.free(heights);
    const full: [4]u3 = @splat(halvings);
    var source: HeightSource = testSource(heights, &full);
    source.step_share = 0.0;
    const bytes: []u8 = try packHeights(testing_allocator, source);
    defer testing_allocator.free(bytes);
    try expect(bytes.len < heights.len * 2 / 4);

    const reader: *Reader = try testing_allocator.create(Reader);
    defer testing_allocator.destroy(reader);
    reader.* = .{ .heights = try Heights.init(bytes) };
    for (heights, 0..) |height, index| {
        try expectEqual(height, reader.cell(_i32(index % test_side), _i32(index / test_side)).?);
    }
}

test "in rough ground a height is off by half a step at most" {
    const heights: []i16 = try testHeights(testing_allocator, 40);
    defer testing_allocator.free(heights);
    const full: [4]u3 = @splat(halvings);
    const bytes: []u8 = try packHeights(testing_allocator, testSource(heights, &full));
    defer testing_allocator.free(bytes);
    const land: Heights = try .init(bytes);
    var tile: Tile = undefined;
    var largest_error: i32 = 0;
    for (0..4) |number| {
        const tile_x: usize = number % 2;
        const tile_y: usize = number / 2;
        try expect(land.unpackTile(@intCast(tile_x), @intCast(tile_y), halvings, &tile));
        for (tile, 0..) |height, index| {
            const row: usize = tile_y * tile_side + index / tile_side;
            const wanted: i32 = heights[row * test_side + tile_x * tile_side + index % tile_side];
            const err: i32 = wanted - height;
            largest_error = @max(largest_error, if (err < 0) -err else err);
        }
    }
    try expect(largest_error > 0);
    try expect(largest_error <= (@as(i32, 1) << largest_step_power) / 2);
}

test "a coarse tile has the same heights as the whole one, and a tile stored coarse is filled in" {
    const heights: []i16 = try testHeights(testing_allocator, 0);
    defer testing_allocator.free(heights);
    const detail: [4]u3 = .{ halvings, halvings - 1, halvings, halvings };
    var source: HeightSource = testSource(heights, &detail);
    source.step_share = 0.0;
    const bytes: []u8 = try packHeights(testing_allocator, source);
    defer testing_allocator.free(bytes);
    const land: Heights = try .init(bytes);

    var whole: Tile = undefined;
    var coarse: Tile = @splat(0);
    try expect(land.unpackTile(0, 0, halvings, &whole));
    try expect(land.unpackTile(0, 0, 3, &coarse));
    const stride: usize = tile_side >> 3;
    for (0..tile_side / stride) |row| {
        for (0..tile_side / stride) |column| {
            const place: usize = row * stride * tile_side + column * stride;
            try expectEqual(whole[place], coarse[place]);
        }
    }

    // Only every second height of the tile beside it is stored. The others are guessed, and the hills are smooth.
    try expect(land.unpackTile(1, 0, halvings, &whole));
    for (0..tile_side - 4) |column| {
        const wanted_m: f32 = _f32(heights[5 * test_side + tile_side + column]) * unit_m;
        try expectApproxEqAbs(wanted_m, _f32(whole[5 * tile_side + column]) * unit_m, 0.2);
    }
}

test "a level land takes a dozen bytes a tile" {
    const heights: []i16 = try testing_allocator.alloc(i16, test_side * test_side);
    defer testing_allocator.free(heights);
    @memset(heights, 321);
    const full: [4]u3 = @splat(halvings);
    const bytes: []u8 = try packHeights(testing_allocator, testSource(heights, &full));
    defer testing_allocator.free(bytes);
    try expect(bytes.len <= head_bytes + 4 * (4 + 12));
    var tile: Tile = undefined;
    const land: Heights = try .init(bytes);
    try expect(land.unpackTile(1, 1, halvings, &tile));
    try expect(allEqual(i16, &tile, 321));
}

test "the ground is smooth between the heights, goes through them, and ends where the land ends" {
    const heights: []i16 = try testHeights(testing_allocator, 0);
    defer testing_allocator.free(heights);
    // The last tile has no ground.
    for (tile_side..test_side) |row| {
        @memset(heights[row * test_side + tile_side ..][0..tile_side], no_ground);
    }
    const full: [4]u3 = @splat(halvings);
    var source: HeightSource = testSource(heights, &full);
    source.step_share = 0.0;
    const bytes: []u8 = try packHeights(testing_allocator, source);
    defer testing_allocator.free(bytes);
    const reader: *Reader = try testing_allocator.create(Reader);
    defer testing_allocator.destroy(reader);
    reader.* = .{ .heights = try Heights.init(bytes) };

    const x_m: f32 = source.first_x_m + 70.0 * source.cell_m;
    const y_m: f32 = source.first_y_m + 20.0 * source.cell_m;
    try expectEqual(_f32(heights[20 * test_side + 70]) * unit_m, reader.heightAt(x_m, y_m).?);
    // A step of 10 cm changes the height by less than the steepest slope of these hills allows, across a tile's edge.
    var before_m: f32 = reader.heightAt(source.first_x_m + 480.0, y_m).?;
    for (1..600) |step| {
        const here_m: f32 = reader.heightAt(source.first_x_m + 480.0 + 0.1 * _f32(step), y_m).?;
        try expectApproxEqAbs(before_m, here_m, 0.12);
        before_m = here_m;
    }
    try expectEqual(null, reader.heightAt(source.first_x_m - 1.0, y_m));
    try expectEqual(null, reader.heightAt(x_m, source.first_y_m + 100.0 * source.cell_m));
    try expect(!reader.heights.hasTile(1, 1));
    try expect(reader.heights.hasTile(0, 1));
}

test "what is no height map is refused, and so is a tile with a hole" {
    try expectError(error.NoHeightMap, Heights.init("ZHEIGHT"));
    try expectError(error.NoHeightMap, Heights.init("something else, long enough to hold a head"));
    const heights: []i16 = try testHeights(testing_allocator, 0);
    defer testing_allocator.free(heights);
    heights[9] = no_ground;
    const full: [4]u3 = @splat(halvings);
    try expectError(error.HoleInATile, packHeights(testing_allocator, testSource(heights, &full)));
}

/// A lake of 200 by 200 m with an island in it, a brook that falls into it from the north, and its way on through the
/// lake to the south.
const test_lake = [_]WaterPoint{
    .{ .x_m = 0.0, .y_m = 0.0, .level_m = 12.0 },
    .{ .x_m = 200.0, .y_m = 0.0, .level_m = 12.0 },
    .{ .x_m = 200.0, .y_m = 200.0, .level_m = 12.0 },
    .{ .x_m = 0.0, .y_m = 200.0, .level_m = 12.0 },
};
const test_island = [_]WaterPoint{
    .{ .x_m = 90.0, .y_m = 90.0, .level_m = 12.0 },
    .{ .x_m = 130.0, .y_m = 90.0, .level_m = 12.0 },
    .{ .x_m = 110.0, .y_m = 130.0, .level_m = 12.0 },
};
const test_brook = [_]WaterPoint{
    .{ .x_m = 50.0, .y_m = 400.0, .level_m = 40.0 },
    .{ .x_m = 60.0, .y_m = 300.0, .level_m = 22.0 },
    .{ .x_m = 60.0, .y_m = 200.0, .level_m = 12.0 },
};
const test_current = [_]WaterPoint{
    .{ .x_m = 60.0, .y_m = 200.0, .level_m = 12.0 },
    .{ .x_m = 60.0, .y_m = 0.0, .level_m = 12.0 },
};
/// A path that crosses the brook.
const test_path = [_]WaterPoint{
    .{ .x_m = 20.0, .y_m = 260.0, .level_m = 0.0 },
    .{ .x_m = 90.0, .y_m = 260.0, .level_m = 0.0 },
};

fn testWaters(gpa: Allocator) !Waters {
    const bytes: []u8 = try packWaters(gpa, &.{
        .{ .kind = .shore, .width_m = 0.0, .points = &test_lake },
        .{ .kind = .shore, .width_m = 0.0, .points = &test_island },
        .{ .kind = .stream, .width_m = 3.25, .points = &test_brook },
        .{ .kind = .current, .width_m = 0.0, .points = &test_current },
        .{ .kind = .path, .width_m = 1.25, .points = &test_path },
    });
    defer gpa.free(bytes);
    return Waters.unpack(gpa, bytes);
}

/// What water a place has, gathered for a small box around it.
fn testWaterAt(waters: *const Waters, nearby: *Nearby, place: [2]f32) !WaterHere {
    const low: [2]f32 = .{ place[0] - 5.0, place[1] - 3.0 };
    const high: [2]f32 = .{ place[0] + 4.0, place[1] + 6.0 };
    try waters.gather(testing_allocator, low, high, 24.0, nearby);
    return nearby.at(place);
}

test "lines of water come back from their bits" {
    var waters: Waters = try testWaters(testing_allocator);
    defer waters.deinit(testing_allocator);
    try expectEqual(5, waters.lines.len);
    try expectEqual(LineKind.stream, waters.lines[2].kind);
    try expectEqual(3.25, waters.lines[2].width_m);
    for (test_brook, waters.points[waters.lines[2].first_point..][0..test_brook.len]) |wanted, point| {
        try expectEqual(wanted, point);
    }
    try expectError(error.NoWaters, Waters.unpack(testing_allocator, "ZWATERS"));
}

test "a lake is wet inside its shore and dry on its island, wherever one asks" {
    var waters: Waters = try testWaters(testing_allocator);
    defer waters.deinit(testing_allocator);
    var nearby: Nearby = .{};
    defer nearby.deinit(testing_allocator);
    var random_state: Random.DefaultPrng = .init(3);
    const random: Random = random_state.random();
    for (0..2000) |_| {
        const place: [2]f32 = .{ 260.0 * random.float(f32) - 30.0, 260.0 * random.float(f32) - 30.0 };
        const is_in_lake: bool = @min(place[0], place[1]) > 0.0 and @max(place[0], place[1]) < 200.0;
        // The island is a triangle with a level south side and its point in the north.
        const up: f32 = place[1] - 90.0;
        const is_on_island: bool = up > 0.0 and @abs(place[0] - 110.0) < 20.0 - 0.5 * up;
        const water: WaterHere = try testWaterAt(&waters, &nearby, place);
        try expectEqual(is_in_lake and !is_on_island, water.in_shore_m > 0.0);
    }
    const by_the_shore: WaterHere = try testWaterAt(&waters, &nearby, .{ 190.0, 60.0 });
    try expectApproxEqAbs(10.0, by_the_shore.in_shore_m, 1.0e-3);
    try expectEqual(12.0, by_the_shore.shore_level_m);
    // In the middle no shore is near, and the water stands as high.
    const in_the_middle: WaterHere = try testWaterAt(&waters, &nearby, .{ 60.0, 60.0 });
    try expectEqual(24.0, in_the_middle.in_shore_m);
    try expectEqual(12.0, in_the_middle.shore_level_m);
    const far_out: WaterHere = try testWaterAt(&waters, &nearby, .{ -29.0, 60.0 });
    try expectEqual(-24.0, far_out.in_shore_m);
}

test "beside a brook one knows how far it is, how high it stands and which way it runs" {
    var waters: Waters = try testWaters(testing_allocator);
    defer waters.deinit(testing_allocator);
    var nearby: Nearby = .{};
    defer nearby.deinit(testing_allocator);
    const water: WaterHere = try testWaterAt(&waters, &nearby, .{ 67.0, 250.0 });
    try expectApproxEqAbs(7.0, water.to_stream_m, 1.0e-3);
    try expectApproxEqAbs(17.0, water.stream_level_m, 1.0e-3);
    try expectEqual(3.25, water.stream_width_m);
    try expectEqual([2]f32{ 0.0, -1.0 }, water.downstream);
    try expect(water.in_shore_m < 0.0);
    // The path ten meters to the north, and none in the middle of the lake.
    try expectApproxEqAbs(10.0, water.to_path_m, 1.0e-3);
    try expectEqual(1.25, water.path_width_m);
    try expectEqual(24.0, (try testWaterAt(&waters, &nearby, .{ 60.0, 60.0 })).to_path_m);
    // In the lake the current goes on.
    const in_the_lake: WaterHere = try testWaterAt(&waters, &nearby, .{ 64.0, 100.0 });
    try expectEqual([2]f32{ 0.0, -1.0 }, in_the_lake.downstream);
    try expectEqual(24.0, in_the_lake.to_stream_m);
}

test "a piece that is cut out of the land gives the same answers as the whole" {
    const heights: []i16 = try testHeights(testing_allocator, 5);
    defer testing_allocator.free(heights);
    const full: [4]u3 = @splat(halvings);
    const height_bytes: []u8 = try packHeights(testing_allocator, testSource(heights, &full));
    defer testing_allocator.free(height_bytes);
    const reader: *Reader = try testing_allocator.create(Reader);
    defer testing_allocator.destroy(reader);
    reader.* = .{ .heights = try Heights.init(height_bytes) };
    var waters: Waters = try testWaters(testing_allocator);
    defer waters.deinit(testing_allocator);
    var nearby: Nearby = .{};
    defer nearby.deinit(testing_allocator);

    const low: [2]f32 = .{ 40.0, 150.0 };
    const high: [2]f32 = .{ 110.0, 230.0 };
    const bytes: []u8 = try Cutout.cut(testing_allocator, reader, &waters, low, high, 24.0);
    defer testing_allocator.free(bytes);
    const piece: Cutout = try .init(bytes);
    var random_state: Random.DefaultPrng = .init(11);
    const random: Random = random_state.random();
    for (0..500) |_| {
        const place: [2]f32 = .{
            low[0] + (high[0] - low[0]) * random.float(f32),
            low[1] + (high[1] - low[1]) * random.float(f32),
        };
        try expectEqual(reader.heightAt(place[0], place[1]), piece.heightAt(place[0], place[1]));
        try expectEqual(try testWaterAt(&waters, &nearby, place), piece.waterAt(place));
    }
    // The water around a small box in it.
    var closer: Nearby = .{};
    defer closer.deinit(testing_allocator);
    const small_low: [2]f32 = .{ 60.0, 170.0 };
    const small_high: [2]f32 = .{ 90.0, 200.0 };
    try piece.gather(testing_allocator, small_low, small_high, &closer);
    try expect(closer.pieces.items.len < piece.waters.len);
    for (0..500) |_| {
        const place: [2]f32 = .{
            small_low[0] + (small_high[0] - small_low[0]) * random.float(f32),
            small_low[1] + (small_high[1] - small_low[1]) * random.float(f32),
        };
        try expectEqual(piece.waterAt(place), closer.at(place));
    }
    try expect(!piece.holds(.{ 0.0, 0.0 }));
    try expectError(error.NoCutout, Cutout.init(bytes[1..]));
}
