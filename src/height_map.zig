//! height_map.zig - The heights of a real or a drawn land, packed into a tenth of their size, and read a place at a
//! time. Thirteen kilometers of mountains with a height every 8 meters take well under a megabyte.
//!
//! `pack` makes the bytes, which a program embeds or loads. A `Reader` answers how high the ground is at a place.
//! `Pack.unpackTile` gives a whole tile of heights at once, also a coarse one, for a mesh of land far away.
//!
//!     const land: height_map.Pack = try .init(@embedFile("land_heights"));
//!     var reader: height_map.Reader = .{ .pack = land };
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
//! many ones and a zero, the rest in plain bits. Each half of a halving has the power of two that suits it best.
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
//!                            each half of a halving: 4 for the power of two, 3 for the step, then the errors
//!
//! All sums are of whole numbers, and `heightAt` uses only plus, minus and times. So every machine gets the same bits.

const std = @import("std");
const zm = @import("zm");

const Allocator = std.mem.Allocator;
const ArrayList = std.ArrayList;
const Random = std.Random;
const _f32 = zm._f32;
const _i32 = zm._i32;
const eql = std.mem.eql;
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
const head_bytes: usize = magic.len + 5 * 4;
const no_tile: u32 = maxInt(u32);
/// A quotient of so many ones means that the number follows whole, in 16 bits.
const most_ones: u32 = 24;
const largest_step_power: u3 = 4;
const largest_rice_power: u4 = 12;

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
pub const Pack = struct {
    tiles_x: usize,
    tiles_y: usize,
    /// How far one height is from the next.
    cell_m: f32,
    /// The place of the very first height.
    first_x_m: f32,
    first_y_m: f32,
    offsets: []const u8,
    bits: []const u8,

    pub fn init(bytes: []const u8) error{NoHeightMap}!Pack {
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

    fn bitsOf(self: Pack, tile_x: i32, tile_y: i32) ?[]const u8 {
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

    pub fn hasTile(self: Pack, tile_x: i32, tile_y: i32) bool {
        return self.bitsOf(tile_x, tile_y) != null;
    }

    /// Unpacks a tile, `false` where there is none. After `wanted` halvings the heights that lie `tile_side >> wanted`
    /// apart are there, and the others in `out_tile` are left as they were. All of them are there after `halvings`.
    pub fn unpackTile(
        self: Pack,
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

/// Reads heights at any place, and keeps the tiles it has unpacked last. It is large (130 KB), so it lies in an
/// allocation or in a global, never on a stack. Two threads need two of them.
pub const Reader = struct {
    pack: Pack,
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
            slot.has_ground = self.pack.unpackTile(tile_x, tile_y, halvings, &slot.tile);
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
        const along_x: f32 = (x_m - self.pack.first_x_m) / self.pack.cell_m;
        const along_y: f32 = (y_m - self.pack.first_y_m) / self.pack.cell_m;
        const x: i32 = @floor(along_x);
        const y: i32 = @floor(along_y);
        const here: i16 = self.cell(x, y) orelse {
            return null;
        };
        const weights_x: [4]f32 = curveWeights(along_x - _f32(x));
        const weights_y: [4]f32 = curveWeights(along_y - _f32(y));
        var units: f32 = 0.0;
        for (weights_y, 0..) |weight_y, row| {
            var in_row: f32 = 0.0;
            for (weights_x, 0..) |weight_x, column| {
                const around: ?i16 = self.cell(x + _i32(column) - 1, y + _i32(row) - 1);
                // Over the rim of the land the ground goes on level.
                in_row += weight_x * _f32(around orelse here);
            }
            units += weight_y * in_row;
        }
        return units * unit_m;
    }
};

// ---- Packing ----

/// What `pack` packs.
pub const Source = struct {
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
            var rice_power: u4 = 0;
            var fewest_bits: usize = maxInt(usize);
            for (0..largest_rice_power + 1) |power| {
                const bits: usize = riceBits(errors[0..count], @intCast(power));
                if (bits < fewest_bits) {
                    fewest_bits = bits;
                    rice_power = @intCast(power);
                }
            }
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
pub fn pack(gpa: Allocator, source: Source) ![]u8 {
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

fn testSource(heights: []const i16, detail: []const u3) Source {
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
    var source: Source = testSource(heights, &full);
    source.step_share = 0.0;
    const bytes: []u8 = try pack(testing_allocator, source);
    defer testing_allocator.free(bytes);
    try expect(bytes.len < heights.len * 2 / 4);

    const reader: *Reader = try testing_allocator.create(Reader);
    defer testing_allocator.destroy(reader);
    reader.* = .{ .pack = try Pack.init(bytes) };
    for (heights, 0..) |height, index| {
        try expectEqual(height, reader.cell(_i32(index % test_side), _i32(index / test_side)).?);
    }
}

test "in rough ground a height is off by half a step at most" {
    const heights: []i16 = try testHeights(testing_allocator, 40);
    defer testing_allocator.free(heights);
    const full: [4]u3 = @splat(halvings);
    const bytes: []u8 = try pack(testing_allocator, testSource(heights, &full));
    defer testing_allocator.free(bytes);
    const land: Pack = try .init(bytes);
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
    var source: Source = testSource(heights, &detail);
    source.step_share = 0.0;
    const bytes: []u8 = try pack(testing_allocator, source);
    defer testing_allocator.free(bytes);
    const land: Pack = try .init(bytes);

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

test "the ground is smooth between the heights, goes through them, and ends where the land ends" {
    const heights: []i16 = try testHeights(testing_allocator, 0);
    defer testing_allocator.free(heights);
    // The last tile has no ground.
    for (tile_side..test_side) |row| {
        @memset(heights[row * test_side + tile_side ..][0..tile_side], no_ground);
    }
    const full: [4]u3 = @splat(halvings);
    var source: Source = testSource(heights, &full);
    source.step_share = 0.0;
    const bytes: []u8 = try pack(testing_allocator, source);
    defer testing_allocator.free(bytes);
    const reader: *Reader = try testing_allocator.create(Reader);
    defer testing_allocator.destroy(reader);
    reader.* = .{ .pack = try Pack.init(bytes) };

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
    try expect(!reader.pack.hasTile(1, 1));
    try expect(reader.pack.hasTile(0, 1));
}

test "what is no height map is refused, and so is a tile with a hole" {
    try expectError(error.NoHeightMap, Pack.init("ZHEIGHT"));
    try expectError(error.NoHeightMap, Pack.init("something else, long enough to hold a head"));
    const heights: []i16 = try testHeights(testing_allocator, 0);
    defer testing_allocator.free(heights);
    heights[9] = no_ground;
    const full: [4]u3 = @splat(halvings);
    try expectError(error.HoleInATile, pack(testing_allocator, testSource(heights, &full)));
}
