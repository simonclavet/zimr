//! SnugArena - AN ARENA THAT TAKES HARDLY MORE THAN IT IS ASKED FOR, and keeps all of it at a reset.
//!
//! std's arena takes half as much again as it already has and is asked for, so that a frame's many small pieces cost
//! it few blocks. Where something large lies in it that half is large too, and an arena inside another one does it
//! twice; its reset makes one block of all it had, which is one more. On a page nothing of it ever goes back to the
//! browser (`page_heap.zig`). In the game's walker three such arenas lie in one another - his robot's data in his
//! character's, that in his show's - and they held 24 MB for 5 that were asked of them.
//!
//! Here:
//! - a large piece has a block to itself, as large as it is;
//! - small ones share blocks of `shared_bytes`;
//! - `reset` empties the blocks and keeps them. Whoever then asks for the same pieces in the same order gets each where
//!   it was, and nobody is asked for memory. In a native debug build it gives them back instead: on the heap that
//!   checks (`checked_heap.zig`) a pointer kept past the reset then stops the program, as it does with a `FrameArena`.
//!
//! For what is made together and goes together. One thread at a time; std's arena serves several.
const std = @import("std");
const builtin = @import("builtin");

const Alignment = std.mem.Alignment;
const Allocator = std.mem.Allocator;
const Random = std.Random;
const expect = std.testing.expect;
const expectEqual = std.testing.expectEqual;
const testing_allocator = std.testing.allocator;

/// Whether a reset gives the blocks back (`SnugArena.reset`): in a debug build with addresses to spare, which wasm has
/// not.
// lint:off arch-check: a fact of the memory, not of the host
const gives_back_at_reset: bool = builtin.mode == .debug and !builtin.cpu.arch.isWasm();

pub const SnugArena = struct {
    child_allocator: Allocator,
    /// Its blocks, in the order that they were asked for.
    first: ?*Block = null,
    last: ?*Block = null,
    /// The first block that is not full: no piece is looked for a place in those before it.
    open: ?*Block = null,

    /// A block of small pieces: what a page's heap hands out at once, less what that heap and a few arenas inside one
    /// another keep of it for themselves.
    pub const shared_bytes: usize = 64 * 1024 - 256;
    /// A piece larger than this has a block to itself.
    pub const small_bytes: usize = 8 * 1024;
    /// A block with less room than this is full.
    const full_bytes: usize = 64;

    /// The head of a block, at its beginning.
    const Block = struct {
        next: ?*Block,
        /// The whole block, and what of it is taken, both with this head.
        size: usize,
        used: usize,

        fn bytes(block: *Block) []u8 {
            const whole: [*]u8 = @ptrCast(block);
            return whole[0..block.size];
        }

        /// Room for `length` bytes, or null where the block has no such room left.
        fn take(block: *Block, length: usize, alignment: Alignment) ?[*]u8 {
            const base: usize = @intFromPtr(block);
            const from: usize = alignment.forward(base + block.used) - base;
            const is_room: bool = from <= block.size and length <= block.size - from;
            if (!is_room) {
                return null;
            }
            block.used = from + length;
            return block.bytes()[from..].ptr;
        }

        /// Whether `piece` is the one that was taken last.
        fn endsWith(block: *Block, piece: []u8) bool {
            return @intFromPtr(piece.ptr) + piece.len == @intFromPtr(block) + block.used;
        }
    };

    pub fn init(child: Allocator) SnugArena {
        return .{ .child_allocator = child };
    }

    pub fn deinit(arena: *SnugArena) void {
        arena.giveBack();
        arena.* = undefined;
    }

    /// All that was taken is gone, and its memory is there for who comes next.
    pub fn reset(arena: *SnugArena) void {
        if (gives_back_at_reset) {
            arena.giveBack();
        } else {
            arena.empty();
        }
    }

    fn giveBack(arena: *SnugArena) void {
        var maybe_block: ?*Block = arena.first;
        while (maybe_block) |block| {
            maybe_block = block.next;
            arena.child_allocator.rawFree(block.bytes(), .of(Block), @returnAddress());
        }
        arena.* = SnugArena.init(arena.child_allocator);
    }

    fn empty(arena: *SnugArena) void {
        var maybe_block: ?*Block = arena.first;
        while (maybe_block) |block| : (maybe_block = block.next) {
            block.used = @sizeOf(Block);
        }
        arena.open = arena.first;
    }

    /// The bytes that it holds of its child's.
    pub fn queryCapacity(arena: *const SnugArena) usize {
        var capacity: usize = 0;
        var maybe_block: ?*Block = arena.first;
        while (maybe_block) |block| : (maybe_block = block.next) {
            capacity += block.size;
        }
        return capacity;
    }

    pub fn allocator(arena: *SnugArena) Allocator {
        return .{ .ptr = arena, .vtable = &.{ .alloc = alloc, .resize = resize, .remap = keepPlace, .free = free } };
    }

    fn alloc(
        context: *anyopaque,
        length: usize,
        alignment: Alignment,
        return_address: usize,
    ) ?[*]u8 {
        const arena: *SnugArena = @ptrCast(@alignCast(context));
        while (arena.open) |block| : (arena.open = block.next) {
            if (block.size - block.used >= full_bytes) {
                break;
            }
        }
        var maybe_block: ?*Block = arena.open;
        while (maybe_block) |block| : (maybe_block = block.next) {
            if (block.take(length, alignment)) |place| {
                return place;
            }
        }
        const added: *Block = arena.addBlock(length, alignment, return_address) orelse return null;
        return added.take(length, alignment);
    }

    /// One more block, with room for a piece that no other had room for.
    fn addBlock(
        arena: *SnugArena,
        length: usize,
        alignment: Alignment,
        return_address: usize,
    ) ?*Block {
        const needed: usize = @sizeOf(Block) + (alignment.toByteUnits() - 1) + length;
        const size: usize = if (needed > small_bytes) needed else shared_bytes;
        const bytes: [*]u8 = arena.child_allocator.rawAlloc(size, .of(Block), return_address) orelse return null;
        const block: *Block = @ptrCast(@alignCast(bytes));
        block.* = .{ .next = null, .size = size, .used = @sizeOf(Block) };
        if (arena.last) |last| {
            last.next = block;
        } else {
            arena.first = block;
        }
        arena.last = block;
        arena.open = arena.open orelse block;
        return block;
    }

    /// The block whose last piece is `piece`; null where another was taken after it.
    fn blockEndingWith(arena: *SnugArena, piece: []u8) ?*Block {
        var maybe_block: ?*Block = arena.first;
        while (maybe_block) |block| : (maybe_block = block.next) {
            if (block.endsWith(piece)) {
                return block;
            }
        }
        return null;
    }

    fn resize(
        context: *anyopaque,
        piece: []u8,
        _: Alignment,
        new_length: usize,
        _: usize,
    ) bool {
        const arena: *SnugArena = @ptrCast(@alignCast(context));
        const block: *Block = arena.blockEndingWith(piece) orelse return new_length <= piece.len;
        const from: usize = block.used - piece.len;
        const is_room: bool = new_length <= block.size - from;
        if (is_room) {
            block.used = from + new_length;
        }
        return is_room;
    }

    fn keepPlace(
        context: *anyopaque,
        piece: []u8,
        alignment: Alignment,
        new_length: usize,
        return_address: usize,
    ) ?[*]u8 {
        return if (resize(context, piece, alignment, new_length, return_address)) piece.ptr else null;
    }

    /// The piece that a block was asked for last goes back to it; any other goes with the arena.
    fn free(
        context: *anyopaque,
        piece: []u8,
        _: Alignment,
        _: usize,
    ) void {
        const arena: *SnugArena = @ptrCast(@alignCast(context));
        const block: *Block = arena.blockEndingWith(piece) orelse return;
        block.used -= piece.len;
        arena.open = arena.first;
    }
};

test "SnugArena: a large piece takes what it needs, small ones share a block" {
    var arena: SnugArena = .init(testing_allocator);
    defer arena.deinit();
    const gpa: Allocator = arena.allocator();
    for (0..100) |_| {
        _ = try gpa.alloc(f32, 20);
    }
    try expectEqual(SnugArena.shared_bytes, arena.queryCapacity());
    const large_bytes: usize = 3 << 20;
    _ = try gpa.alloc(u8, large_bytes);
    const taken: usize = arena.queryCapacity() - SnugArena.shared_bytes;
    try expect(taken >= large_bytes and taken < large_bytes + 64);
    // The small ones after it go where the small ones are.
    _ = try gpa.alloc(f32, 20);
    try expectEqual(SnugArena.shared_bytes + taken, arena.queryCapacity());
}

/// Pieces of all sizes, in an order that is the same each time.
fn takePieces(gpa: Allocator, places: *[200]usize) !void {
    for (places, 0..) |*place, index| {
        const length: usize = 1 + (index * 7919) % (if (index % 9 == 0) @as(usize, 90_000) else 900);
        const piece: []align(16) u8 = try gpa.alignedAlloc(u8, .@"16", length);
        place.* = @intFromPtr(piece.ptr);
    }
}

test "SnugArena: emptied, the same pieces lie where they lay, one arena inside another too" {
    var outer: SnugArena = .init(testing_allocator);
    defer outer.deinit();
    var places: [2][200]usize = undefined;
    var held: [2]usize = undefined;
    for (&places, &held) |*mine, *held_bytes| {
        outer.empty();
        var inner: SnugArena = .init(outer.allocator());
        defer inner.deinit();
        try takePieces(inner.allocator(), mine);
        held_bytes.* = outer.queryCapacity();
    }
    try expectEqual(places[0], places[1]);
    try expectEqual(held[0], held[1]);
}

test "SnugArena: what grows, shrinks and goes leaves the others alone" {
    var arena: SnugArena = .init(testing_allocator);
    defer arena.deinit();
    const gpa: Allocator = arena.allocator();
    var random: Random.DefaultPrng = .init(1);
    const dice: Random = random.random();
    var pieces: [24][]u8 = @splat(&.{});
    for (0..4000) |_| {
        const which: usize = dice.uintLessThan(usize, pieces.len);
        const mark: u8 = @intCast(which + 1);
        for (pieces[which]) |byte| {
            try expectEqual(mark, byte);
        }
        const length: usize = dice.uintLessThan(usize, if (dice.boolean()) 20_000 else 200);
        const kept: usize = @min(length, pieces[which].len);
        pieces[which] = try gpa.realloc(pieces[which], length);
        for (pieces[which][0..kept]) |byte| {
            try expectEqual(mark, byte);
        }
        @memset(pieces[which], mark);
    }
}

test "SnugArena: a piece taken and given back again and again takes no more" {
    var arena: SnugArena = .init(testing_allocator);
    defer arena.deinit();
    const gpa: Allocator = arena.allocator();
    _ = try gpa.alloc(u8, SnugArena.shared_bytes / 2);
    var held: usize = 0;
    for (0..50) |round| {
        const small: []u8 = try gpa.alloc(u8, 100);
        const large: []u8 = try gpa.alloc(u8, 100_000);
        gpa.free(large);
        gpa.free(small);
        if (round == 0) {
            held = arena.queryCapacity();
        }
    }
    try expectEqual(held, arena.queryCapacity());
}

test "SnugArena: reset and filled again it holds as much as before, whether it kept its blocks or gave them back" {
    var arena: SnugArena = .init(testing_allocator);
    defer arena.deinit();
    var places: [200]usize = undefined;
    try takePieces(arena.allocator(), &places);
    const held: usize = arena.queryCapacity();
    for (0..3) |_| {
        arena.reset();
        try takePieces(arena.allocator(), &places);
        try expectEqual(held, arena.queryCapacity());
    }
}
