//! PageHeap - WHAT SOMETHING TAKES OF A PAGE's MEMORY, WEIGHED ON ANY MACHINE.
//!
//! A page's heap is std's `wasm_allocator`. It hands out powers of two, from 64 KB on whole ones; nothing ever goes
//! back to the browser, and what is given back serves only pieces of its own size again. So a page grows by more than
//! what is asked of it, and by how much depends on the sizes and on the order. A phone's browser puts a tab away that
//! has grown too large.
//!
//! This one counts by the same rules over any allocator, so that a test on the desk can say how far something makes a
//! page grow, and hold it there.
const std = @import("std");
const zm = @import("zm");

const Alignment = std.mem.Alignment;
const Allocator = std.mem.Allocator;
const expectEqual = std.testing.expectEqual;
const testing_allocator = std.testing.allocator;

pub const PageHeap = struct {
    child: Allocator,
    /// How far the page has grown for it.
    grown_bytes: usize = 0,
    /// What is in use now, as it was asked for.
    live_bytes: usize = 0,
    /// The free places of each power of two.
    free_places: [@bitSizeOf(usize)]usize = @splat(0),

    /// What a page grows by at least.
    const block_bytes: usize = 64 * 1024;
    /// What the heap keeps in each place for itself: an address on a page.
    const address_bytes: usize = 4;

    pub fn allocator(heap: *PageHeap) Allocator {
        return .{ .ptr = heap, .vtable = &.{ .alloc = alloc, .resize = resize, .remap = keepPlace, .free = free } };
    }

    /// The place that a piece has, a power of two.
    fn placeBytes(length: usize, alignment: Alignment) usize {
        const largest: usize = 1 << (@bitSizeOf(usize) - 1);
        return zm.ceilPowerOfTwo(usize, @max(length + address_bytes, alignment.toByteUnits())) catch largest;
    }

    fn alloc(
        context: *anyopaque,
        length: usize,
        alignment: Alignment,
        return_address: usize,
    ) ?[*]u8 {
        const heap: *PageHeap = @ptrCast(@alignCast(context));
        const place_bytes: usize = placeBytes(length, alignment);
        const piece: [*]u8 = heap.child.rawAlloc(length, alignment, return_address) orelse return null;
        const free_places: *usize = &heap.free_places[@ctz(place_bytes)];
        if (free_places.* == 0) {
            const added_bytes: usize = @max(place_bytes, block_bytes);
            heap.grown_bytes += added_bytes;
            free_places.* = added_bytes / place_bytes;
        }
        free_places.* -= 1;
        heap.live_bytes += length;
        return piece;
    }

    fn resize(
        context: *anyopaque,
        piece: []u8,
        alignment: Alignment,
        new_length: usize,
        return_address: usize,
    ) bool {
        const heap: *PageHeap = @ptrCast(@alignCast(context));
        const stays: bool = placeBytes(new_length, alignment) == placeBytes(piece.len, alignment) and
            heap.child.rawResize(piece, alignment, new_length, return_address);
        if (stays) {
            heap.live_bytes = heap.live_bytes - piece.len + new_length;
        }
        return stays;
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

    fn free(
        context: *anyopaque,
        piece: []u8,
        alignment: Alignment,
        return_address: usize,
    ) void {
        const heap: *PageHeap = @ptrCast(@alignCast(context));
        heap.free_places[@ctz(placeBytes(piece.len, alignment))] += 1;
        heap.live_bytes -= piece.len;
        heap.child.rawFree(piece, alignment, return_address);
    }
};

test "PageHeap: a page grows by powers of two, and only for a size that it has no place for" {
    var heap: PageHeap = .{ .child = testing_allocator };
    const gpa: Allocator = heap.allocator();
    // A thousand small ones: 64 places of 1 KB in each block of 64 KB.
    var small: [1000][]u8 = undefined;
    for (&small) |*piece| {
        piece.* = try gpa.alloc(u8, 1000);
    }
    const for_the_small: usize = 16 * 64 * 1024;
    try expectEqual(for_the_small, heap.grown_bytes);
    // A megabyte has no room in a megabyte: the heap's own four bytes lie beside it.
    const megabyte: usize = 1 << 20;
    const exact: []u8 = try gpa.alloc(u8, megabyte);
    try expectEqual(for_the_small + 2 * megabyte, heap.grown_bytes);
    gpa.free(exact);
    // Its place serves whoever needs as much, and nobody who needs less.
    const as_large: []u8 = try gpa.alloc(u8, megabyte + 9);
    try expectEqual(for_the_small + 2 * megabyte, heap.grown_bytes);
    gpa.free(as_large);
    const smaller: []u8 = try gpa.alloc(u8, megabyte - 9);
    try expectEqual(for_the_small + 3 * megabyte, heap.grown_bytes);
    gpa.free(smaller);
    for (small) |piece| {
        gpa.free(piece);
    }
    try expectEqual(@as(usize, 0), heap.live_bytes);
}
