//! FrameArena - an `ArenaAllocator` that enforces its own per-frame reset.
//!
//! A plain arena used as a per-frame scratch has an unwritten contract: reset
//! it every frame or it grows without bound. On wasm32 that contract failing is
//! lethal and silent - linear memory only ever grows, so a forgotten reset
//! climbs straight into the ~2GB trap (this is exactly how the UI `frame_arena`
//! leak hid for so long). FrameArena turns that silent climb into a located
//! panic: the reset contract becomes part of the type instead of a comment.
//!
//! How it works: every `alloc` adds to a `live_bytes` tally; `reset` zeroes it.
//! If the tally crosses `ceiling` - set generously above one honest frame's
//! needs and far below the wall - `alloc` trips `assertf`. The check lives in
//! `alloc` (which always runs) rather than `reset` (which a forgotten reset
//! never calls), so "never reset" is caught within the first few frames. The
//! panic names the arena via `label` (the only localisation: an `@src()` here
//! resolves to this file, not the owner's frame loop).
//!
//! And in a native debug build it finds the other mistake an arena invites: A POINTER KEPT PAST THE RESET. std's arena
//! keeps its memory and hands it out again, so such a pointer reads what the next frame wrote there, and nothing
//! stops. There every allocation is a block of its own instead (`ApartArena`), freed at the reset: on the heap that
//! checks (`checked_heap.zig`) the first access through the pointer stops the program, and the report says where that
//! memory was made and which reset freed it. A list that grew in the arena leaves its old place freed as well.
//!
//! It is a drop-in for `std.heap.ArenaAllocator` at the call sites that matter:
//! `allocator()`, `reset(mode)` and `deinit()` mirror the arena, so only the
//! `init` site changes.
const std = @import("std");
const builtin = @import("builtin");
const expect = std.testing.expect;
const expectEqual = std.testing.expectEqual;
const zm = @import("zm");
const assertf = zm.assertf;
const Allocator = std.mem.Allocator;
const Alignment = std.mem.Alignment;
const ArenaAllocator = std.heap.ArenaAllocator;
const testing_allocator = std.testing.allocator;
const ArrayList = std.ArrayList;
const AutoHashMapUnmanaged = std.AutoHashMapUnmanaged;

/// Whether each allocation is a block of its own (`ApartArena`): in a debug build with addresses to spare, which wasm
/// has not.
// lint:off arch-check: a fact of the memory, not of the host
const is_apart: bool = builtin.mode == .debug and !builtin.cpu.arch.isWasm();

/// The arena of a native debug build: every allocation is a block of its own from the heap below, given back at the
/// reset, or as soon as it is freed or outgrown. It answers as `ArenaAllocator` does.
const ApartArena = struct {
    child_allocator: Allocator,
    /// The blocks held, by their addresses.
    blocks: AutoHashMapUnmanaged(usize, Held) = .empty,
    /// The bytes of all of them.
    held_bytes: usize = 0,

    const Held = struct {
        length: usize,
        alignment: Alignment,
    };

    const vtable: Allocator.VTable = .{ .alloc = alloc, .resize = keepLength, .remap = keepPlace, .free = free };

    fn init(child: Allocator) ApartArena {
        return .{ .child_allocator = child };
    }

    fn deinit(self: *ApartArena) void {
        self.giveBackAll(@returnAddress());
        self.blocks.deinit(self.child_allocator);
    }

    /// Gives every block back, whatever the mode: keeping them is what would hide a pointer kept past this.
    fn reset(self: *ApartArena, _: ArenaAllocator.ResetMode) bool {
        self.giveBackAll(@returnAddress());
        return true;
    }

    fn giveBackAll(self: *ApartArena, return_address: usize) void {
        var held_blocks: @TypeOf(self.blocks).Iterator = self.blocks.iterator();
        while (held_blocks.next()) |entry| {
            const start: [*]u8 = @ptrFromInt(entry.key_ptr.*);
            const held: Held = entry.value_ptr.*;
            self.child_allocator.rawFree(start[0..held.length], held.alignment, return_address);
        }
        self.blocks.clearRetainingCapacity();
        self.held_bytes = 0;
    }

    fn queryCapacity(self: *const ApartArena) usize {
        return self.held_bytes;
    }

    fn allocator(self: *ApartArena) Allocator {
        return .{ .ptr = self, .vtable = &vtable };
    }

    fn alloc(
        context: *anyopaque,
        length: usize,
        alignment: Alignment,
        return_address: usize,
    ) ?[*]u8 {
        const self: *ApartArena = @ptrCast(@alignCast(context));
        self.blocks.ensureUnusedCapacity(self.child_allocator, 1) catch return null;
        const start: [*]u8 = self.child_allocator.rawAlloc(length, alignment, return_address) orelse return null;
        self.blocks.putAssumeCapacity(@intFromPtr(start), .{ .length = length, .alignment = alignment });
        self.held_bytes += length;
        return start;
    }

    /// Nothing grows in place, so that a pointer into what outgrew its room is found the first time.
    fn keepLength(
        _: *anyopaque,
        _: []u8,
        _: Alignment,
        _: usize,
        _: usize,
    ) bool {
        return false;
    }

    fn keepPlace(
        _: *anyopaque,
        _: []u8,
        _: Alignment,
        _: usize,
        _: usize,
    ) ?[*]u8 {
        return null;
    }

    fn free(
        context: *anyopaque,
        memory: []u8,
        alignment: Alignment,
        return_address: usize,
    ) void {
        const self: *ApartArena = @ptrCast(@alignCast(context));
        if (self.blocks.remove(@intFromPtr(memory.ptr))) {
            self.held_bytes -= memory.len;
        }
        self.child_allocator.rawFree(memory, alignment, return_address);
    }
};

const Backing = if (is_apart) ApartArena else ArenaAllocator;

pub const FrameArena = struct {
    /// The ceiling where there is no reason for another: far above what a frame takes, far below wasm's wall.
    pub const usual_ceiling: usize = 256 * 1024 * 1024;

    arena: Backing,
    /// Bytes requested since the last reset. A forgotten per-frame reset makes
    /// this climb without bound - the tripwire below watches it.
    live_bytes: usize = 0,
    /// Panic ceiling. Pick it well above one legitimate frame and far below the
    /// wasm32 ~2GB wall, so it only ever fires on genuine runaway growth.
    ceiling: usize,
    /// Names the offending arena in the panic message.
    label: []const u8,

    pub fn init(
        child: Allocator,
        ceiling_bytes: usize,
        label: []const u8,
    ) FrameArena {
        return .{
            .arena = Backing.init(child),
            .ceiling = ceiling_bytes,
            .label = label,
        };
    }

    pub fn deinit(self: *FrameArena) void {
        self.arena.deinit();
    }

    /// Drop-in for `ArenaAllocator.reset`. Clears the live-byte tally, then
    /// resets the wrapped arena. Keep `.retain_capacity` in the hot path so
    /// wasm memory plateaus at one frame's high-water instead of re-growing.
    pub fn reset(self: *FrameArena, mode: ArenaAllocator.ResetMode) bool {
        self.live_bytes = 0;
        return self.arena.reset(mode);
    }

    pub fn queryCapacity(self: *FrameArena) usize {
        return self.arena.queryCapacity();
    }

    pub fn allocator(self: *FrameArena) Allocator {
        return .{ .ptr = self, .vtable = &vtable };
    }

    const vtable: Allocator.VTable = .{
        .alloc = allocImpl,
        .resize = resizeImpl,
        .remap = remapImpl,
        .free = freeImpl,
    };

    fn trip(self: *FrameArena) void {
        assertf(
            self.live_bytes <= self.ceiling,
            @src(),
            "FrameArena '{s}' reached {d} bytes since its last reset (ceiling {d}). " ++
                "A per-frame arena is not being reset every frame — check its owner's " ++
                "frame loop for a missing reset().",
            .{ self.label, self.live_bytes, self.ceiling },
        );
    }

    fn allocImpl(
        ctx: *anyopaque,
        len: usize,
        alignment: Alignment,
        ret_addr: usize,
    ) ?[*]u8 {
        const self: *FrameArena = @ptrCast(@alignCast(ctx));
        const child: Allocator = self.arena.allocator();
        const p: [*]u8 = child.vtable.alloc(child.ptr, len, alignment, ret_addr) orelse return null;
        self.live_bytes += len;
        self.trip();
        return p;
    }

    fn resizeImpl(
        ctx: *anyopaque,
        buf: []u8,
        alignment: Alignment,
        new_len: usize,
        ret_addr: usize,
    ) bool {
        const self: *FrameArena = @ptrCast(@alignCast(ctx));
        const child: Allocator = self.arena.allocator();
        if (child.vtable.resize(child.ptr, buf, alignment, new_len, ret_addr) == false) {
            return false;
        }
        if (new_len > buf.len) {
            self.live_bytes += new_len - buf.len;
            self.trip();
        }
        return true;
    }

    fn remapImpl(
        ctx: *anyopaque,
        buf: []u8,
        alignment: Alignment,
        new_len: usize,
        ret_addr: usize,
    ) ?[*]u8 {
        const self: *FrameArena = @ptrCast(@alignCast(ctx));
        const child: Allocator = self.arena.allocator();
        const p: ?[*]u8 = child.vtable.remap(child.ptr, buf, alignment, new_len, ret_addr);
        if (p != null and new_len > buf.len) {
            self.live_bytes += new_len - buf.len;
            self.trip();
        }
        return p;
    }

    fn freeImpl(
        ctx: *anyopaque,
        buf: []u8,
        alignment: Alignment,
        ret_addr: usize,
    ) void {
        const self: *FrameArena = @ptrCast(@alignCast(ctx));
        const child: Allocator = self.arena.allocator();
        child.vtable.free(child.ptr, buf, alignment, ret_addr);
    }
};

test "FrameArena resets the tally and stays under ceiling" {
    var fa: FrameArena = .init(testing_allocator, 1 << 20, "test");
    defer fa.deinit();
    const a: Allocator = fa.allocator();
    var f: u32 = 0;
    while (f < 1000) : (f += 1) {
        const buf: []u8 = try a.alloc(u8, 256);
        _ = buf;
        _ = fa.reset(.retain_capacity);
        try expectEqual(@as(usize, 0), fa.live_bytes);
    }
}

test "FrameArena: lists that grow, frees out of order and a reset in between leave nothing behind" {
    var arena: FrameArena = .init(testing_allocator, 1 << 20, "test");
    defer arena.deinit();
    const gpa: Allocator = arena.allocator();
    for (0..3) |_| {
        var numbers: ArrayList(u32) = .empty;
        const kept: []u8 = try gpa.alloc(u8, 7);
        const dropped: []u8 = try gpa.alloc(u8, 9);
        for (0..200) |number| {
            try numbers.append(gpa, @intCast(number));
        }
        gpa.free(dropped);
        @memset(kept, 1);
        try expectEqual(@as(u32, 199), numbers.items[199]);
        try expect(arena.queryCapacity() >= 200 * @sizeOf(u32) + kept.len);
        try expect(arena.reset(.retain_capacity));
        try expectEqual(@as(usize, 0), arena.live_bytes);
    }
}
