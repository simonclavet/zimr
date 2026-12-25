//! Rays through a world of cubes: the copy of the cubes that a ray reads, and its walk through them. One source for the
//! browser, the native GPU and the processor; it reaches the copy only through the functions its user hands it, so a
//! compute kernel, a fragment shader and a test can all use it.
//!
//! WHAT THE COPY KNOWS OF A CUBE: it is open, it stops light, or it is leaves, which let a part of the light through.
//!
//!     cube     1            the finest are a third of a metre wide in the game this was made for
//!     block    4 x 4 x 4    two words say which of its cubes are not open, two which of them are leaves
//!     group    4 x 4 x 4 blocks, 16 cubes wide: two words say which of its blocks hold anything
//!     chunk    2 x 2 x 2 groups, 32 cubes wide: all open, all solid, or a record of 10,304 bytes
//!     region   4 x 4 x 4 chunks, 128 cubes wide: one bit says that not all of them are open
//!     ring     a table of 16 x 16 x 32 chunks; each ring has cubes twice as wide as the one before, and reaches
//!              twice as far around the player
//!
//! A chunk's place in its ring's table is its own position modulo 16, 16 and 32, so nothing moves when the player does.
//! z is up. A place is given in cubes of the finest ring.
//!
//! THE WALK leaps over what is open: a region, a chunk, 16 cubes, 8, 4, 2 or one. It counts cells in whole numbers and
//! takes a fraction only to find where it leaves a cell, so it never skips a cube at an edge and never stands still,
//! however the numbers are rounded. A ray that goes up ends above the highest thing in the land.

const std = @import("std");
const zm = @import("zm");

const Vec = zm.Vec;
const clamp = zm.clamp;
const exp = zm.exp;
const max = zm.max;
const min = zm.min;
const _f32 = zm._f32;
const _i32 = zm._i32;
const clamp01 = zm.clamp01;
const sqrt = zm.sqrt;

// ---- The copy ----

/// How wide a chunk is, in cubes, and the same as a shift.
pub const chunk_side: u32 = 32;
pub const chunk_shift: u5 = 5;
pub const cubes_per_chunk: u32 = chunk_side * chunk_side * chunk_side;
pub const blocks_per_chunk: u32 = cubes_per_chunk / 64;

/// The chunks a ring's table has room for: along x and y, and along z.
pub const table_width: u32 = 16;
pub const table_height: u32 = 32;
pub const table_words: u32 = table_width * table_width * table_height;

/// What a ring's table says of a chunk. Any other word is where its record begins.
pub const entry_open: u32 = 0;
pub const entry_solid: u32 = 1;
/// The chunk is not in this ring: another one draws the land there.
pub const entry_absent: u32 = 2;
pub const entry_first_record: u32 = 3;

/// A record's parts, in words from its beginning.
pub const record_groups: u32 = 0;
pub const record_blocks: u32 = 16;
pub const record_colors: u32 = record_blocks + 4 * blocks_per_chunk;
pub const record_words: u32 = record_colors + blocks_per_chunk;

/// How wide a region is, in chunks, and how many of them a table has.
pub const region_side: u32 = 4;
pub const regions_per_table: u32 = table_words / (region_side * region_side * region_side);

/// The most rings a world has.
pub const most_rings: u32 = 6;

/// The copy begins with a header: how many rings there are, where the first record begins, the height above which
/// nothing stands in any ring (in cubes of the finest, `header_roof`) and a word that waits for a use; then for each
/// ring where its table begins, the first chunk that covers, and a bit for each region of it.
pub const ring_header_words: u32 = 4 + regions_per_table / 32;
pub const header_words: u32 = 4 + ring_header_words * most_rings;
pub const header_roof: u32 = 2;

pub inline fn ringHeader(ring: u32) u32 {
    return 4 + ring_header_words * ring;
}

/// Where a ring's region bits begin.
pub inline fn ringRegions(ring: u32) u32 {
    return ringHeader(ring) + 4;
}

pub const Kind = enum(u8) {
    open = 0,
    /// It stops light: ground, stone, wood.
    solid = 1,
    /// Leaves: they let a part of the light through.
    leaves = 2,
};

/// A cube of some ring, counted in that ring's cubes, or a chunk of it, counted in chunks.
pub const Place = struct {
    x: i32,
    y: i32,
    z: i32,

    pub fn eql(a: Place, b: Place) bool {
        return a.x == b.x and a.y == b.y and a.z == b.z;
    }
};

/// Where a ring's table begins in the copy, and the lowest chunk of the 16 x 16 x 32 it covers.
pub const Table = struct {
    start: u32,
    first: Place,
};

/// How much lower a ring's cubes lie than their places say, in cubes of the finest ring: by their width less one, so
/// that the top of the land is never above where the finest cubes have it.
pub inline fn ringDrop(ring: u32) i32 {
    return (@as(i32, 1) << @intCast(ring)) - 1;
}

/// Where a chunk's word lies in its ring's table.
pub inline fn tableIndex(chunk_x: i32, chunk_y: i32, chunk_z: i32) u32 {
    const column_x: u32 = @as(u32, @bitCast(chunk_x)) & (table_width - 1);
    const column_y: u32 = @as(u32, @bitCast(chunk_y)) & (table_width - 1);
    const layer: u32 = @as(u32, @bitCast(chunk_z)) & (table_height - 1);
    return column_x + table_width * (column_y + table_width * layer);
}

/// Which of its table's regions a chunk lies in.
pub inline fn regionIndex(chunk: Place) u32 {
    const x: u32 = @as(u32, @bitCast(chunk.x >> 2)) & 3;
    const y: u32 = @as(u32, @bitCast(chunk.y >> 2)) & 3;
    const z: u32 = @as(u32, @bitCast(chunk.z >> 2)) & 7;
    return x | (y << 2) | (z << 4);
}

/// Which block of its chunk a cube lies in, from the cube's place in the chunk: the group first (0 to 7), then the
/// block in the group (0 to 63), so the 64 blocks of a group lie side by side.
pub inline fn blockIndex(local_x: u32, local_y: u32, local_z: u32) u32 {
    const group: u32 = (local_x >> 4) | ((local_y >> 4) << 1) | ((local_z >> 4) << 2);
    const block: u32 = ((local_x >> 2) & 3) | (((local_y >> 2) & 3) << 2) | (((local_z >> 2) & 3) << 4);
    return group * 64 + block;
}

/// The place in its chunk of a block's lowest cube: `blockIndex` the other way round.
pub fn blockCorner(block: u32) [3]u32 {
    return .{
        ((block & 3) << 2) | (((block >> 6) & 1) << 4),
        (((block >> 2) & 3) << 2) | (((block >> 7) & 1) << 4),
        (((block >> 4) & 3) << 2) | ((block >> 8) << 4),
    };
}

/// A cube's place in its chunk, along one axis.
pub inline fn localPlace(cube: i32) u32 {
    return @as(u32, @bitCast(cube)) & (chunk_side - 1);
}

/// Which bit of its block a cube has.
pub inline fn cubeBit(local_x: u32, local_y: u32, local_z: u32) u32 {
    return (local_x & 3) | ((local_y & 3) << 2) | ((local_z & 3) << 4);
}

/// Where a cube lies in a chunk's list of kinds, as `packChunk` takes it.
pub inline fn kindIndex(local_x: usize, local_y: usize, local_z: usize) usize {
    return local_x + chunk_side * (local_y + chunk_side * local_z);
}

/// `entry_open` or `entry_solid` for a chunk that is all one, null for one that needs a record.
pub fn wholeOf(kinds: *const [cubes_per_chunk]Kind) ?u32 {
    const first: Kind = kinds[0];
    if (first == .leaves or !std.mem.allEqual(Kind, kinds, first)) {
        return null;
    }
    return if (first == .open) entry_open else entry_solid;
}

/// Writes a chunk's record from the kinds of its cubes. The colours stay as they are: they are the caller's.
pub fn packChunk(kinds: *const [cubes_per_chunk]Kind, out_record: *[record_words]u32) void {
    @memset(out_record[0..record_colors], 0);
    for (0..chunk_side) |z| {
        for (0..chunk_side) |y| {
            for (0..chunk_side) |x| {
                const kind: Kind = kinds[kindIndex(x, y, z)];
                if (kind == .open) {
                    continue;
                }
                const block: u32 = blockIndex(@intCast(x), @intCast(y), @intCast(z));
                const bit: u32 = cubeBit(@intCast(x), @intCast(y), @intCast(z));
                const in_half: u32 = @as(u32, 1) << @intCast(bit & 31);
                const half_at: u32 = record_blocks + 4 * block + (bit >> 5);
                out_record[record_groups + (block >> 5)] |= @as(u32, 1) << @intCast(block & 31);
                out_record[half_at] |= in_half;
                if (kind == .leaves) {
                    out_record[half_at + 2] |= in_half;
                }
            }
        }
    }
}

// ---- The walk ----

/// How a ray takes leaves.
pub const LeafRule = enum {
    /// They stop it, as they stop the eye.
    stop,
    /// They dim it, a part on each cube of them it crosses.
    dim,
};

pub const CubeRay = struct {
    /// In cubes of the finest ring.
    origin: Vec,
    /// One long.
    direction: Vec,
    /// How far it goes, in cubes of the finest ring.
    farthest: f32,
    /// How much of its light it loses on the width of a finest cube of leaves: the natural logarithm of what goes in
    /// over what comes out. 0 for clear glass.
    leaf_loss: f32 = 0.0,
    /// It gives up once this share of its light is left.
    least_light: f32 = 0.01,
    /// The ring and the cube of it where the ray begins: the open cube before the face it leaves (`startCube` finds
    /// it for a ray that begins in the air).
    ring: u32,
    cube: Place,
};

pub const Outcome = enum(u32) {
    /// It left the land, or went as far as it was to go.
    nothing = 0,
    solid = 1,
    leaves = 2,
    /// Leaves took its light.
    spent = 3,
    /// It took more steps than a ray may: never seen, and never endless.
    lost = 4,
};

/// A cube's sides: 0 and 1 look along x, up and down it; 2 and 3 along y; 4 and 5 along z, so 4 looks up.
pub const side_up: u32 = 4;
pub const side_down: u32 = 5;
pub const side_none: u32 = 6;

/// What a ray met, and what was left of it.
pub const Meeting = struct {
    outcome: Outcome = .nothing,
    /// How far away, in cubes of the finest ring. Of a ray that met nothing: how far it was followed.
    distance: f32 = 0.0,
    /// The ring and the cube it met.
    ring: u32 = 0,
    cube: Place = .{ .x = 0, .y = 0, .z = 0 },
    /// The side of the cube it came in by (`sideNormal`), or `side_none` when it began inside.
    side: u32 = side_none,
    /// The share of its light that leaves let through.
    light: f32 = 1.0,
    steps: u32 = 0,
    words_read: u32 = 0,
};

/// The way a side looks.
pub inline fn sideNormal(side: u32) Vec {
    const along: f32 = if ((side & 1) == 0) 1.0 else -1.0;
    const axis: u32 = side >> 1;
    return .{
        if (axis == 0) along else 0.0,
        if (axis == 1) along else 0.0,
        if (axis == 2) along else 0.0,
        0.0,
    };
}

/// The cube beyond a side.
pub inline fn beyondSide(cube: Place, side: u32) Place {
    const along: i32 = if ((side & 1) == 0) 1 else -1;
    const axis: u32 = side >> 1;
    return .{
        .x = cube.x + (if (axis == 0) along else 0),
        .y = cube.y + (if (axis == 1) along else 0),
        .z = cube.z + (if (axis == 2) along else 0),
    };
}

/// More steps than any ray needs through six rings.
pub const most_steps: u32 = 768;

/// How many cubes a ray that goes up may pass through right after it came into a ring from another one, until it is
/// out in the open. Two rings do not draw the ground at quite the same height: without this, a seam between them
/// would cast a shadow. A ray that goes down stops there: the ground is where it was going.
const seam_cubes: u32 = 8;

/// A block of leaves without a gap.
const all_bits: u32 = 0xFFFF_FFFF;
/// The bits of a 2 x 2 x 2 corner of a block, or of a group, in its half of the 64: the corner at the origin.
pub const corner_bits: u32 = 0x0033_0033;

/// One over `x`, with a very large number for 0: a ray that runs along an axis never reaches the planes across it.
inline fn inverseOf(x: f32) f32 {
    const is_flat: bool = @abs(x) < 1.0e-12;
    return if (is_flat) (if (x < 0.0) -1.0e12 else 1.0e12) else 1.0 / x;
}

/// How wide the open cell around a bit is, as a power of two times the width of what a bit stands for: the bit's
/// whole 2 x 2 x 2 corner where that is open too.
inline fn openWidth(half: u32, x: u32, y: u32) i32 {
    const shift: u5 = @intCast((x & 2) + (y & 2) * 4);
    return if (((half >> shift) & corner_bits) == 0) 2 else 1;
}

/// THE WALK over a copy, whose words `World.word(index: u32) u32` gives. Its functions are inlined into the kernel that
/// calls them.
pub fn Walk(comptime World: type) type {
    return struct {
        pub inline fn ringCount() u32 {
            return World.word(0);
        }

        /// Where a ring's table is, and which chunks it covers.
        pub inline fn tableAt(ring: u32) Table {
            const header: u32 = ringHeader(ring);
            return .{
                .start = World.word(header),
                .first = .{
                    .x = @bitCast(World.word(header + 1)),
                    .y = @bitCast(World.word(header + 2)),
                    .z = @bitCast(World.word(header + 3)),
                },
            };
        }

        /// Whether a chunk lies beside what a table covers.
        inline fn isBeside(table: Table, chunk: Place) bool {
            const column_x: u32 = @bitCast(chunk.x - table.first.x);
            const column_y: u32 = @bitCast(chunk.y - table.first.y);
            return column_x >= table_width or column_y >= table_width;
        }

        /// What a table says of a chunk. Beside it the land is another ring's, above it all is open, below it solid.
        inline fn entryOf(table: Table, chunk: Place) u32 {
            const layer: i32 = chunk.z - table.first.z;
            if (isBeside(table, chunk)) {
                return entry_absent;
            }
            if (layer < 0) {
                return entry_solid;
            }
            if (layer >= _i32(table_height)) {
                return entry_open;
            }
            return World.word(table.start + tableIndex(chunk.x, chunk.y, chunk.z));
        }

        /// The finest ring that has the land at a cube of the finest ring, or `ringCount()` where none has. Every ring
        /// is asked, from the coarsest to the finest, without a loop: from one that ran through the rings, NVIDIA's
        /// compiler (driver 596.13) made a shader that lost what it had found.
        pub inline fn ringAt(fine: Place) u32 {
            const ring_count: u32 = ringCount();
            var found: u32 = ring_count;
            inline for (0..most_rings) |nth| {
                const ring: u32 = most_rings - 1 - nth;
                const has_land: bool = ring < ring_count and entryAt(ring, cubeAt(ring, fine)) != entry_absent;
                found = if (has_land) ring else found;
            }
            return found;
        }

        /// The cube of `ring` that a cube of the finest ring lies in.
        pub inline fn cubeAt(ring: u32, fine: Place) Place {
            const shift: u5 = @intCast(ring);
            return .{ .x = fine.x >> shift, .y = fine.y >> shift, .z = (fine.z + ringDrop(ring)) >> shift };
        }

        /// What the ring's table says of the chunk a cube lies in.
        pub inline fn entryAt(ring: u32, cube: Place) u32 {
            return entryOf(tableAt(ring), .{
                .x = cube.x >> chunk_shift,
                .y = cube.y >> chunk_shift,
                .z = cube.z >> chunk_shift,
            });
        }

        /// What a cube is, and whether the ring has it at all: where it does not, the cube counts as open.
        pub inline fn kindAt(ring: u32, cube: Place) Kind {
            const entry: u32 = entryAt(ring, cube);
            var kind: Kind = if (entry == entry_solid) .solid else .open;
            if (entry >= entry_first_record) {
                const x: u32 = localPlace(cube.x);
                const y: u32 = localPlace(cube.y);
                const z: u32 = localPlace(cube.z);
                const bit: u32 = cubeBit(x, y, z);
                const half_at: u32 = entry + record_blocks + 4 * blockIndex(x, y, z) + (bit >> 5);
                const in_half: u5 = @intCast(bit & 31);
                if (((World.word(half_at) >> in_half) & 1) != 0) {
                    const is_leaves: bool = ((World.word(half_at + 2) >> in_half) & 1) != 0;
                    kind = if (is_leaves) .leaves else .solid;
                }
            }
            return kind;
        }

        /// The colour of the block a cube lies in (`unpackColor`), or `otherwise` where there is no record.
        pub inline fn colorAt(ring: u32, cube: Place, otherwise: u32) u32 {
            const entry: u32 = entryAt(ring, cube);
            if (entry < entry_first_record) {
                return otherwise;
            }
            const block: u32 = blockIndex(localPlace(cube.x), localPlace(cube.y), localPlace(cube.z));
            return World.word(entry + record_colors + block);
        }

        /// WHERE A RAY GOES, from the open cube it begins in.
        pub inline fn trace(comptime leaf_rule: LeafRule, ray: CubeRay) Meeting {
            const inverse_x: f32 = inverseOf(ray.direction[0]);
            const inverse_y: f32 = inverseOf(ray.direction[1]);
            const inverse_z: f32 = inverseOf(ray.direction[2]);
            const goes_up_x: bool = inverse_x > 0.0;
            const goes_up_y: bool = inverse_y > 0.0;
            const goes_up_z: bool = inverse_z > 0.0;
            const ring_count: u32 = ringCount();
            const roof: i32 = @bitCast(World.word(header_roof));

            // Where it is: a cube of a ring, and how far along the ray, in that ring's cubes.
            var ring: u32 = ray.ring;
            var width: f32 = _f32(@as(i32, 1) << @intCast(ring));
            var origin_x: f32 = ray.origin[0] / width;
            var origin_y: f32 = ray.origin[1] / width;
            var origin_z: f32 = (ray.origin[2] + (width - 1.0)) / width;
            var cube_x: i32 = ray.cube.x;
            var cube_y: i32 = ray.cube.y;
            var cube_z: i32 = ray.cube.z;
            var along: f32 = 0.0;

            // What it holds of the copy: the chunk it is in, the group and the block it last read.
            var chunk: Place = .{ .x = cube_x >> chunk_shift, .y = cube_y >> chunk_shift, .z = cube_z >> chunk_shift };
            var table: Table = tableAt(ring);
            var entry: u32 = entryOf(table, chunk);
            var held_group: u32 = 0;
            var group_low: u32 = 0;
            var group_high: u32 = 0;
            var held_block: u32 = 0;
            var stops_low: u32 = 0;
            var stops_high: u32 = 0;
            var leaves_low: u32 = 0;
            var leaves_high: u32 = 0;

            var out: Meeting = .{};
            out.words_read = 1;
            var side: u32 = side_none;
            var seam_left: u32 = 0;
            // Whether it looks for the ring that has the land where it is: it asks one ring in each step.
            var is_searching: bool = false;
            var goes_on: bool = true;
            while (goes_on) {
                out.steps += 1;
                if (out.steps > most_steps) {
                    // Asked in every step, whatever the copy says: a walk without an end would stop the whole GPU.
                    out.outcome = .lost;
                    goes_on = false;
                } else if (entry == entry_absent) {
                    // The land goes on in another ring, or ends here. A ring's table covers what the finer ones cover:
                    // beside it only the coarser are left to ask; in a gap of the table the finest comes first.
                    const is_past_finer: bool = is_searching or isBeside(table, chunk);
                    const next_ring: u32 = if (is_past_finer) ring + 1 else 0;
                    is_searching = true;
                    const shift: u5 = @intCast(ring);
                    const last: i32 = (@as(i32, 1) << shift) - 1;
                    const low_x: i32 = cube_x << shift;
                    const low_y: i32 = cube_y << shift;
                    const low_z: i32 = (cube_z << shift) - last;
                    const at_x: i32 = @floor(ray.origin[0] + ray.direction[0] * (along * width));
                    const at_y: i32 = @floor(ray.origin[1] + ray.direction[1] * (along * width));
                    const at_z: i32 = @floor(ray.origin[2] + ray.direction[2] * (along * width));
                    const fine: Place = .{
                        .x = clamp(at_x, low_x, low_x + last),
                        .y = clamp(at_y, low_y, low_y + last),
                        .z = clamp(at_z, low_z, low_z + last),
                    };
                    if (next_ring >= ring_count) {
                        goes_on = false;
                    } else {
                        const old_width: f32 = width;
                        ring = next_ring;
                        width = _f32(@as(i32, 1) << @intCast(ring));
                        origin_x = ray.origin[0] / width;
                        origin_y = ray.origin[1] / width;
                        origin_z = (ray.origin[2] + (width - 1.0)) / width;
                        along = along * old_width / width;
                        const cube: Place = cubeAt(ring, fine);
                        cube_x = cube.x;
                        cube_y = cube.y;
                        cube_z = cube.z;
                        chunk = .{ .x = cube_x >> chunk_shift, .y = cube_y >> chunk_shift, .z = cube_z >> chunk_shift };
                        table = tableAt(ring);
                        entry = entryOf(table, chunk);
                        out.words_read += 1;
                        held_group = 0;
                        held_block = 0;
                        seam_left = if (goes_up_z) seam_cubes else 0;
                    }
                } else {
                    is_searching = false;
                    // How wide a cell around this cube is all alike; and is it open, or leaves, or does it stop light?
                    var cell: i32 = 1;
                    var is_open: bool = false;
                    var is_leaves: bool = false;
                    var is_above_all: bool = false;
                    if (entry == entry_open) {
                        const region: u32 = regionIndex(chunk);
                        const regions: u32 = World.word(ringRegions(ring) + (region >> 5));
                        const is_region_open: bool = ((regions >> @as(u5, @intCast(region & 31))) & 1) == 0;
                        out.words_read += 1;
                        cell = if (is_region_open) _i32(region_side * chunk_side) else _i32(chunk_side);
                        is_open = true;
                        is_above_all = goes_up_z and (cube_z << @as(u5, @intCast(ring))) - ringDrop(ring) >= roof;
                    } else if (entry >= entry_first_record) {
                        const local_x: u32 = localPlace(cube_x);
                        const local_y: u32 = localPlace(cube_y);
                        const local_z: u32 = localPlace(cube_z);
                        const block: u32 = blockIndex(local_x, local_y, local_z);
                        const group_at: u32 = entry + record_groups + 2 * (block >> 6);
                        if (group_at != held_group) {
                            held_group = group_at;
                            group_low = World.word(group_at);
                            group_high = World.word(group_at + 1);
                            out.words_read += 2;
                        }
                        const block_half: u32 = if ((block & 32) == 0) group_low else group_high;
                        if ((group_low | group_high) == 0) {
                            cell = 16;
                            is_open = true;
                        } else if (((block_half >> @as(u5, @intCast(block & 31))) & 1) == 0) {
                            cell = 4 * openWidth(block_half, local_x >> 2, local_y >> 2);
                            is_open = true;
                        } else {
                            const block_at: u32 = entry + record_blocks + 4 * block;
                            if (block_at != held_block) {
                                held_block = block_at;
                                stops_low = World.word(block_at);
                                stops_high = World.word(block_at + 1);
                                leaves_low = World.word(block_at + 2);
                                leaves_high = World.word(block_at + 3);
                                out.words_read += 4;
                            }
                            const bit: u32 = cubeBit(local_x, local_y, local_z);
                            const in_half: u5 = @intCast(bit & 31);
                            const stops: u32 = if (bit < 32) stops_low else stops_high;
                            const leaves: u32 = if (bit < 32) leaves_low else leaves_high;
                            if (((stops >> in_half) & 1) == 0) {
                                cell = openWidth(stops, local_x, local_y);
                                is_open = true;
                            } else if (((leaves >> in_half) & 1) != 0) {
                                is_leaves = true;
                                const is_full: bool = leaves_low == all_bits and leaves_high == all_bits;
                                cell = if (is_full) 4 else 1;
                            }
                        }
                    }

                    if (is_open) {
                        seam_left = 0;
                    }
                    const passes_seam: bool = !is_open and !is_leaves and seam_left > 0;
                    const passes_leaves: bool = leaf_rule == .dim and is_leaves;
                    if (is_above_all) {
                        goes_on = false;
                    } else if (!is_open and !passes_seam and !passes_leaves) {
                        out.outcome = if (is_leaves) .leaves else .solid;
                        goes_on = false;
                    } else {
                        if (passes_seam) {
                            seam_left -= 1;
                            cell = 1;
                        }
                        // Out of the cell by the plane that is met first.
                        const low_x: i32 = cube_x & -cell;
                        const low_y: i32 = cube_y & -cell;
                        const low_z: i32 = cube_z & -cell;
                        const plane_x: i32 = if (goes_up_x) low_x + cell else low_x;
                        const plane_y: i32 = if (goes_up_y) low_y + cell else low_y;
                        const plane_z: i32 = if (goes_up_z) low_z + cell else low_z;
                        const out_x: f32 = (_f32(plane_x) - origin_x) * inverse_x;
                        const out_y: f32 = (_f32(plane_y) - origin_y) * inverse_y;
                        const out_z: f32 = (_f32(plane_z) - origin_z) * inverse_z;
                        const leaves_at: f32 = max(min(out_x, min(out_y, out_z)), along);

                        if (passes_leaves) {
                            const crossed: f32 = (leaves_at - along) * width;
                            out.light *= exp(-ray.leaf_loss * crossed);
                        }

                        const last: i32 = cell - 1;
                        const at_x: i32 = @floor(origin_x + ray.direction[0] * leaves_at);
                        const at_y: i32 = @floor(origin_y + ray.direction[1] * leaves_at);
                        const at_z: i32 = @floor(origin_z + ray.direction[2] * leaves_at);
                        cube_x = clamp(at_x, low_x, low_x + last);
                        cube_y = clamp(at_y, low_y, low_y + last);
                        cube_z = clamp(at_z, low_z, low_z + last);
                        if (out_x <= out_y and out_x <= out_z) {
                            cube_x = if (goes_up_x) low_x + cell else low_x - 1;
                            side = if (goes_up_x) 1 else 0;
                        } else if (out_y <= out_z) {
                            cube_y = if (goes_up_y) low_y + cell else low_y - 1;
                            side = if (goes_up_y) 3 else 2;
                        } else {
                            cube_z = if (goes_up_z) low_z + cell else low_z - 1;
                            side = if (goes_up_z) 5 else 4;
                        }
                        along = leaves_at;

                        const next: Place = .{
                            .x = cube_x >> chunk_shift,
                            .y = cube_y >> chunk_shift,
                            .z = cube_z >> chunk_shift,
                        };
                        if (!chunk.eql(next)) {
                            chunk = next;
                            entry = entryOf(table, chunk);
                            out.words_read += 1;
                        }
                        if (along * width >= ray.farthest) {
                            goes_on = false;
                        } else if (leaf_rule == .dim and out.light < ray.least_light) {
                            out.outcome = .spent;
                            goes_on = false;
                        }
                    }
                }
            }
            out.distance = min(along * width, ray.farthest);
            out.ring = ring;
            out.cube = .{ .x = cube_x, .y = cube_y, .z = cube_z };
            out.side = side;
            return out;
        }
    };
}

/// The cube of the finest ring at a place given in such cubes.
pub inline fn fineCubeAt(at: Vec) Place {
    return .{ .x = @floor(at[0]), .y = @floor(at[1]), .z = @floor(at[2]) };
}

// ---- Colours ----

/// A colour in one word, 8 bits a channel, by its square roots: the dark ones keep more steps that way.
pub inline fn packColor(color: Vec) u32 {
    const roots: Vec = sqrt(clamp01(color));
    const red: u32 = @trunc(roots[0] * 255.0 + 0.5);
    const green: u32 = @trunc(roots[1] * 255.0 + 0.5);
    const blue: u32 = @trunc(roots[2] * 255.0 + 0.5);
    return red | (green << 8) | (blue << 16);
}

pub inline fn unpackColor(word: u32) Vec {
    const roots: Vec = .{
        _f32(word & 0xFF) / 255.0,
        _f32((word >> 8) & 0xFF) / 255.0,
        _f32((word >> 16) & 0xFF) / 255.0,
        0.0,
    };
    return roots * roots;
}
