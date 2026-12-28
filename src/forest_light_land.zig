//! THE COPY OF THE CUBES THAT LIGHT's RAYS READ, on the processor's side: which chunk of which ring is in it, where
//! its record lies, and which of its words the GPU does not have yet. `gpu/voxel_ray.zig` lays it out and walks
//! through it.
//!
//!     var land = try Land.init(gpa, .{ .ring_count = 6, .most_records = 1024 });
//!     land.moveWindow(ring, first_chunk);              the 16 x 16 x 32 chunks a ring's table covers from now on
//!     const changed = try land.setChunk(ring, chunk, kinds, colors);   a chunk came, or it changed: where?
//!     land.forgetChunk(ring, chunk);                   it is gone, or another ring draws the land there now
//!     land.joinWrites();                               what to send, once a frame: each word once
//!     for (land.writes.items) |write| ...
//!     land.writes.clearRetainingCapacity();
//!
//! The words, from the first: `header_words` (what is known of the whole land and of each ring), the rings' tables, the
//! records.
//!
//! TWO RULES for whoever fills it, which the rays count on. A ring's table covers at least what the finer rings' tables
//! cover: a ray that comes out of a table looks for the land in the coarser rings only. And each column of the land is
//! in one ring: where a coarse one stands in for finer ones that have not come yet, those are forgotten there.

const std = @import("std");
const Allocator = std.mem.Allocator;
const ArrayList = std.ArrayList;
const eql = std.mem.eql;
const sortSlice = std.mem.sort;

const zm = @import("zm");
const kernels = @import("forest_light_kernels");
/// The rings, the chunks and their records.
pub const voxel_ray = kernels.voxel_ray;
const vr = voxel_ray;

const Kind = vr.Kind;
const Place = vr.Place;
const _i32 = zm._i32;
const _u32 = zm._u32;
const assertf = zm.assertf;

/// A run of words the GPU does not have yet.
pub const Write = struct {
    first: u32,
    count: u32,

    fn end(write: Write) u32 {
        return write.first + write.count;
    }

    fn isBefore(_: void, write: Write, other: Write) bool {
        return write.first < other.first;
    }
};

pub const Error = Allocator.Error || error{
    /// Every record is taken: the chunk stays what it was.
    LandFull,
};

/// Some cubes of a ring, from `low` to `high`, both among them.
pub const CubeBox = struct {
    low: Place,
    high: Place,

    /// The two boxes in one.
    pub fn with(box: CubeBox, other: CubeBox) CubeBox {
        return .{
            .low = .{
                .x = @min(box.low.x, other.low.x),
                .y = @min(box.low.y, other.low.y),
                .z = @min(box.low.z, other.low.z),
            },
            .high = .{
                .x = @max(box.high.x, other.high.x),
                .y = @max(box.high.y, other.high.y),
                .z = @max(box.high.z, other.high.z),
            },
        };
    }
};

/// The roof of a land that has nothing in it.
const lowest_roof: i32 = -(1 << 24);

/// How big a copy is.
pub const Size = struct {
    ring_count: u32,
    /// The most chunks that need a record at one time.
    most_records: u32,

    pub fn words(size: Size) u32 {
        return size.recordsStart() + size.most_records * vr.record_words;
    }

    /// Where the first record begins: past the header and every table.
    fn recordsStart(size: Size) u32 {
        return vr.header_words + size.ring_count * vr.table_words;
    }
};

pub const Land = struct {
    gpa: Allocator,
    size: Size,
    words: []u32,
    /// The records no chunk has, by number. It has room for all of them, so giving one back cannot fail.
    free_records: ArrayList(u32),
    writes: ArrayList(Write) = .empty,
    /// How many chunks of each layer of each ring hold land, by the layer's place in the ring's table.
    layer_counts: [vr.most_rings][vr.table_height]u32 = @splat(@splat(0)),

    /// A copy that has no chunk yet: its rays go through nothing.
    pub fn init(gpa: Allocator, size: Size) Allocator.Error!Land {
        const is_ring_count_fine: bool = size.ring_count >= 1 and size.ring_count <= vr.most_rings;
        assertf(is_ring_count_fine, @src(), "a land of {d} rings", .{size.ring_count});
        const words: []u32 = try gpa.alloc(u32, size.words());
        errdefer gpa.free(words);
        var free_records: ArrayList(u32) = try .initCapacity(gpa, size.most_records);
        errdefer free_records.deinit(gpa);
        var record: u32 = size.most_records;
        while (record > 0) {
            record -= 1;
            free_records.appendAssumeCapacity(record);
        }
        @memset(words, 0);
        words[0] = size.ring_count;
        words[1] = size.recordsStart();
        words[vr.header_roof] = @bitCast(lowest_roof);
        @memset(words[vr.header_words..size.recordsStart()], vr.entry_absent);
        for (0..size.ring_count) |ring| {
            words[vr.ringHeader(_u32(ring))] = vr.header_words + _u32(ring) * vr.table_words;
            @memset(words[vr.ringRegions(_u32(ring))..][0 .. vr.regions_per_table / 32], 0xFFFF_FFFF);
        }
        var land: Land = .{ .gpa = gpa, .size = size, .words = words, .free_records = free_records };
        errdefer land.writes.deinit(gpa);
        try land.writes.append(gpa, .{ .first = 0, .count = size.recordsStart() });
        return land;
    }

    pub fn deinit(land: *Land) void {
        land.gpa.free(land.words);
        land.free_records.deinit(land.gpa);
        land.writes.deinit(land.gpa);
        land.* = undefined;
    }

    /// The lowest chunk a ring's table covers.
    pub fn firstChunk(land: *const Land, ring: u32) Place {
        const header: u32 = vr.ringHeader(ring);
        return .{
            .x = @bitCast(land.words[header + 1]),
            .y = @bitCast(land.words[header + 2]),
            .z = @bitCast(land.words[header + 3]),
        };
    }

    fn covers(first: Place, chunk: Place) bool {
        return chunk.x >= first.x and chunk.x < first.x + _i32(vr.table_width) and
            chunk.y >= first.y and chunk.y < first.y + _i32(vr.table_width) and
            chunk.z >= first.z and chunk.z < first.z + _i32(vr.table_height);
    }

    /// Where the word of a chunk lies.
    fn entryAt(land: *const Land, ring: u32, chunk: Place) u32 {
        const first: Place = land.firstChunk(ring);
        assertf(covers(first, chunk), @src(), "chunk {d} {d} {d} is outside ring {d}'s, from {d} {d} {d} on", .{
            chunk.x, chunk.y, chunk.z, ring, first.x, first.y, first.z,
        });
        return land.words[vr.ringHeader(ring)] + vr.tableIndex(chunk.x, chunk.y, chunk.z);
    }

    /// What the copy says of a chunk: `entry_open`, `entry_solid`, `entry_absent`, or where its record begins.
    pub fn entry(land: *const Land, ring: u32, chunk: Place) u32 {
        return land.words[land.entryAt(ring, chunk)];
    }

    /// The number of a chunk's record, or null for a chunk that has none.
    pub fn recordOf(land: *const Land, ring: u32, chunk: Place) ?u32 {
        const at: u32 = land.entry(ring, chunk);
        return if (at < vr.entry_first_record) null else (at - land.size.recordsStart()) / vr.record_words;
    }

    /// What a cube of a ring is, or null where the ring does not have the land.
    pub fn kindAt(land: *const Land, ring: u32, cube: Place) ?Kind {
        const chunk: Place = .{ .x = cube.x >> 5, .y = cube.y >> 5, .z = cube.z >> 5 };
        if (!covers(land.firstChunk(ring), chunk)) {
            return null;
        }
        const at: u32 = land.entry(ring, chunk);
        if (at < vr.entry_first_record) {
            return switch (at) {
                vr.entry_open => .open,
                vr.entry_solid => .solid,
                else => null,
            };
        }
        const x: u32 = @intCast(cube.x & 31);
        const y: u32 = @intCast(cube.y & 31);
        const z: u32 = @intCast(cube.z & 31);
        const bit: u32 = vr.cubeBit(x, y, z);
        const half_at: u32 = at + vr.record_blocks + 4 * vr.blockIndex(x, y, z) + (bit >> 5);
        const in_half: u5 = @intCast(bit & 31);
        if ((land.words[half_at + 2] >> in_half) & 1 != 0) {
            return .leaves;
        }
        return if ((land.words[half_at] >> in_half) & 1 != 0) .solid else .open;
    }

    /// Makes one run of those that share a word or touch, so that no word is sent twice: the header's word for the roof
    /// is noted again with every chunk that raises it, and right after `init` a run over the whole header waits anyway.
    pub fn joinWrites(land: *Land) void {
        const runs: []Write = land.writes.items;
        sortSlice(Write, runs, {}, Write.isBefore);
        var joined_count: usize = 0;
        for (runs) |run| {
            if (joined_count > 0 and run.first <= runs[joined_count - 1].end()) {
                const last: *Write = &runs[joined_count - 1];
                last.count = @max(last.end(), run.end()) - last.first;
            } else {
                runs[joined_count] = run;
                joined_count += 1;
            }
        }
        land.writes.shrinkRetainingCapacity(joined_count);
    }

    fn setWord(land: *Land, index: u32, value: u32) Allocator.Error!void {
        if (land.words[index] != value) {
            try land.writes.append(land.gpa, .{ .first = index, .count = 1 });
            land.words[index] = value;
        }
    }

    /// Changes what the table says of a chunk, and with it what the header says of its region and of the whole land.
    fn setEntry(land: *Land, ring: u32, chunk: Place, value: u32) Allocator.Error!void {
        const at: u32 = land.entryAt(ring, chunk);
        const old_entry: u32 = land.words[at];
        try land.setWord(at, value);
        if (holdsLand(old_entry) != holdsLand(value)) {
            const layer: *u32 = &land.layer_counts[ring][_u32(chunk.z & _i32(vr.table_height - 1))];
            if (holdsLand(value)) {
                layer.* += 1;
            } else {
                layer.* -= 1;
            }
            try land.setWord(vr.header_roof, @bitCast(land.roof()));
        }
        if ((old_entry == vr.entry_open) != (value == vr.entry_open)) {
            try land.updateRegion(ring, chunk);
        }
    }

    fn holdsLand(entry_word: u32) bool {
        return entry_word == vr.entry_solid or entry_word >= vr.entry_first_record;
    }

    /// The height above which nothing stands in any ring, in cubes of the finest.
    fn roof(land: *const Land) i32 {
        var highest: i32 = lowest_roof;
        for (0..land.size.ring_count) |ring| {
            const first_z: i32 = land.firstChunk(_u32(ring)).z;
            var layer: i32 = _i32(vr.table_height);
            while (layer > 0) {
                layer -= 1;
                const place: u32 = _u32((first_z + layer) & _i32(vr.table_height - 1));
                if (land.layer_counts[ring][place] > 0) {
                    const top: i32 = (first_z + layer + 1) * _i32(vr.chunk_side);
                    highest = @max(highest, top << @as(u5, @intCast(ring)));
                    break;
                }
            }
        }
        return highest;
    }

    /// A region's bit says that not all of its 64 chunks are open. One that the edge of the table cuts counts as such:
    /// its entries are of chunks that lie far apart.
    fn updateRegion(land: *Land, ring: u32, chunk: Place) Allocator.Error!void {
        const side: i32 = _i32(vr.region_side);
        const low: Place = .{ .x = chunk.x & -side, .y = chunk.y & -side, .z = chunk.z & -side };
        const high: Place = .{ .x = low.x + side - 1, .y = low.y + side - 1, .z = low.z + side - 1 };
        const first: Place = land.firstChunk(ring);
        var is_open: bool = covers(first, low) and covers(first, high);
        const table: u32 = land.words[vr.ringHeader(ring)];
        var number: i32 = 0;
        while (is_open and number < side * side * side) : (number += 1) {
            const x: i32 = low.x + (number & 3);
            const y: i32 = low.y + ((number >> 2) & 3);
            const z: i32 = low.z + (number >> 4);
            is_open = land.words[table + vr.tableIndex(x, y, z)] == vr.entry_open;
        }
        const region: u32 = vr.regionIndex(chunk);
        const word: u32 = vr.ringRegions(ring) + (region >> 5);
        const bit: u32 = @as(u32, 1) << @as(u5, @intCast(region & 31));
        try land.setWord(word, if (is_open) land.words[word] & ~bit else land.words[word] | bit);
    }

    fn giveBack(land: *Land, old_entry: u32) void {
        if (old_entry >= vr.entry_first_record) {
            land.free_records.appendAssumeCapacity((old_entry - land.size.recordsStart()) / vr.record_words);
        }
    }

    /// Moves the chunks a ring's table covers; it forgets the ones that are outside from now on.
    pub fn moveWindow(land: *Land, ring: u32, first: Place) Allocator.Error!void {
        const old: Place = land.firstChunk(ring);
        if (old.eql(first)) {
            return;
        }
        for (0..vr.table_height) |z| {
            for (0..vr.table_width) |y| {
                for (0..vr.table_width) |x| {
                    const chunk: Place = .{ .x = old.x + _i32(x), .y = old.y + _i32(y), .z = old.z + _i32(z) };
                    if (!covers(first, chunk)) {
                        try land.forgetChunk(ring, chunk);
                    }
                }
            }
        }
        const header: u32 = vr.ringHeader(ring);
        try land.setWord(header + 1, @bitCast(first.x));
        try land.setWord(header + 2, @bitCast(first.y));
        try land.setWord(header + 3, @bitCast(first.z));
        // Which regions the edge of the table cuts is another matter now.
        for (0..vr.regions_per_table) |number| {
            const region: i32 = _i32(number);
            const side: i32 = _i32(vr.region_side);
            try land.updateRegion(ring, .{
                .x = inWindow(first.x, (region & 3) * side, _i32(vr.table_width)),
                .y = inWindow(first.y, ((region >> 2) & 3) * side, _i32(vr.table_width)),
                .z = inWindow(first.z, (region >> 4) * side, _i32(vr.table_height)),
            });
        }
        try land.setWord(vr.header_roof, @bitCast(land.roof()));
    }

    /// The chunk of a window from `first` on whose place modulo `width` is `place`.
    fn inWindow(first: i32, place: i32, width: i32) i32 {
        return first + ((place - first) & (width - 1));
    }

    /// A chunk that is not in this ring, or no longer.
    pub fn forgetChunk(land: *Land, ring: u32, chunk: Place) Allocator.Error!void {
        try land.setWhole(ring, chunk, vr.entry_absent);
    }

    /// A chunk that is all one: `entry_open`, `entry_solid`, or `entry_absent`.
    pub fn setWhole(
        land: *Land,
        ring: u32,
        chunk: Place,
        whole: u32,
    ) Allocator.Error!void {
        assertf(whole < vr.entry_first_record, @src(), "a chunk that is all one is no record: {d}", .{whole});
        const old_entry: u32 = land.entry(ring, chunk);
        try land.setEntry(ring, chunk, whole);
        land.giveBack(old_entry);
    }

    /// A chunk came, or it changed. `colors` has a colour for each block of 4 x 4 x 4 cubes, by `vr.blockIndex`.
    /// Returns the box around the cubes that are not what they were: null where none is, and for a chunk that came.
    pub fn setChunk(
        land: *Land,
        ring: u32,
        chunk: Place,
        kinds: *const [vr.cubes_per_chunk]Kind,
        colors: *const [vr.blocks_per_chunk]u32,
    ) Error!?CubeBox {
        const old_entry: u32 = land.entry(ring, chunk);
        const has_record: bool = old_entry >= vr.entry_first_record;
        var record: [vr.record_words]u32 = undefined;
        vr.packChunk(kinds, &record);
        @memcpy(record[vr.record_colors..], colors);
        const difference: ?CubeBox = land.differenceFrom(old_entry, chunk, &record);
        if (vr.wholeOf(kinds)) |whole| {
            try land.setWhole(ring, chunk, whole);
            return difference;
        }
        if (!has_record and land.free_records.items.len == 0) {
            return error.LandFull;
        }
        const record_at: u32 = if (has_record)
            old_entry
        else
            land.size.recordsStart() + land.free_records.getLast() * vr.record_words;
        const kept: *[vr.record_words]u32 = land.words[record_at..][0..vr.record_words];
        if (!has_record or !eql(u32, kept, &record)) {
            try land.writes.append(land.gpa, .{ .first = record_at, .count = vr.record_words });
            kept.* = record;
        }
        if (!has_record) {
            _ = land.free_records.pop();
            try land.setEntry(ring, chunk, record_at);
        }
        return difference;
    }

    /// The box around the cubes of a chunk that `record` has otherwise than the copy, where `old_entry` is what its
    /// table says of the chunk.
    fn differenceFrom(
        land: *const Land,
        old_entry: u32,
        chunk: Place,
        record: *const [vr.record_words]u32,
    ) ?CubeBox {
        if (old_entry == vr.entry_absent) {
            return null;
        }
        var found: ?CubeBox = null;
        for (0..vr.blocks_per_chunk) |block| {
            var differs: u64 = 0;
            for (0..4) |number| {
                const at: u32 = vr.record_blocks + 4 * _u32(block) + _u32(number);
                const old: u32 = if (old_entry >= vr.entry_first_record)
                    land.words[old_entry + at]
                else if (old_entry == vr.entry_solid and number < 2) 0xFFFF_FFFF else 0;
                differs |= @as(u64, old ^ record[at]) << @as(u6, @intCast(32 * (number & 1)));
            }
            const corner: [3]u32 = vr.blockCorner(_u32(block));
            while (differs != 0) : (differs &= differs - 1) {
                const bit: u32 = @ctz(differs);
                const cube: Place = .{
                    .x = chunk.x * _i32(vr.chunk_side) + _i32(corner[0] + (bit & 3)),
                    .y = chunk.y * _i32(vr.chunk_side) + _i32(corner[1] + ((bit >> 2) & 3)),
                    .z = chunk.z * _i32(vr.chunk_side) + _i32(corner[2] + (bit >> 4)),
                };
                const alone: CubeBox = .{ .low = cube, .high = cube };
                found = if (found) |box| box.with(alone) else alone;
            }
        }
        return found;
    }

    /// How many chunks have a record.
    pub fn recordCount(land: *const Land) u32 {
        return land.size.most_records - _u32(land.free_records.items.len);
    }
};
