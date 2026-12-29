//! THE CHECKED HEAP - the heap of a debug build (`host.heap`): a pointer kept too long stops the program at the line
//! that uses it.
//!
//! Zig checks every index into a slice, but not that the memory behind the slice is still the one it was made from. On
//! a fast heap the freed memory stays readable and is soon handed out again, so a pointer kept too long reads another
//! owner's values, and the program goes wrong later and somewhere else. Rust refuses to compile such a program. Here it
//! runs, and stops at the first wrong access:
//!
//!     every block has PAGES OF ITS OWN     freeing it closes them, so that the processor itself refuses the next
//!                                          access, a read as well as a write: no check is compiled into the program
//!     every block ENDS AT A CLOSED PAGE    reading or writing past its end stops at once, by one byte as by a thousand
//!     an address is NEVER HANDED OUT TWICE a pointer kept too long never finds a newer block in its place
//!     a block NEVER GROWS IN PLACE         a list that grows moves, every time: a pointer into it that was kept past
//!                                          an `append` is found on the first run and not on the unlucky one
//!     every block knows WHERE it was made and freed - the call stacks, which the report prints beside the access
//!
//!     | closed | ..start [ block ] | closed | ..start [        block        ] | closed |     freed: closed as well
//!              ^ its pages         ^        ^ its pages                      ^
//!
//! What it finds: use after free, double free, a free with another length or from another heap, writing or reading past
//! either end, and leaks (`logLeaks`). What it cannot see, because no heap is involved: a pointer to a function's own
//! variable kept past its return, which `-Dsanitize=address` finds (`address_checks.zig`), and two threads using the
//! same memory, which `-Dsanitize=thread` finds.
//!
//! In front of a block, and between its end and the closed page when its alignment leaves a few bytes there, bytes are
//! marked instead, and the marks looked at when it is freed: such a write is found then, a read there never.
//!
//! THE REPORT comes in two ways. What a call to the heap finds (a double free, a mark overwritten) is printed there.
//! What the processor finds arrives as a segmentation fault: the program's root hands it to `handleSegfault`, which
//! says which block the address belonged to. Both end the program. Two crashes that have nothing to do with a block
//! come there too, and std says little of them: a stack that is used up, and `undefined` used as a pointer.
//!
//! THE COST: a page a block, and a system call each time one is made or freed - about a microsecond each. Only a debug
//! build pays it, or one built with `-Dheap=checked`: every other build never refers to this file.
//!
//! HOW PAGES ARE CLOSED. Windows: a block's pages are committed when it is made and decommitted when it is freed, in a
//! stretch of reserved addresses. Linux: the stretch is usable as a whole, and pages are closed by a guard
//! (`MADV_GUARD_INSTALL`, Linux 6.13 and newer), which gives their memory back too. Taking them out of the mapping
//! instead splits it, and Linux allows a program 65,530 pieces - too few for a game's blocks. So on an older Linux this
//! heap checks nothing: it says so once and hands out std's.

const builtin = @import("builtin");
const std = @import("std");

const Io = std.Io;
const Allocator = std.mem.Allocator;
const Alignment = std.mem.Alignment;
const ArrayList = std.ArrayList;
const Terminal = Io.Terminal;
const windows = std.os.windows;
const linux = std.os.linux;
const alignForward = std.mem.alignForward;
const alignBackward = std.mem.alignBackward;
const eql = std.mem.eql;
const startsWith = std.mem.startsWith;
const sortSlice = std.mem.sort;
const expect = std.testing.expect;
const expectEqual = std.testing.expectEqual;
const plain_heap: Allocator = std.heap.smp_allocator;

const is_windows: bool = builtin.os.tag == .windows;
const is_linux: bool = builtin.os.tag == .linux;
/// Whether this heap is written for the program's system: it needs addresses to spare, and pages it can close.
pub const is_supported: bool = (is_windows or is_linux) and @sizeOf(usize) == 8;

/// The unit memory is given and taken in: a page of the largest size the processor may use.
const page_bytes: usize = std.heap.page_size_max;
/// The address space reserved at a time - addresses only, which cost nothing until used - and how often: together the
/// addresses for two billion small blocks, freed ones included.
const region_bytes: usize = 1 << 42;
const region_capacity: usize = 4;
const region_pages: usize = region_bytes / page_bytes;
/// The bytes marked in front of and behind a block, at most, and what they are marked with.
const mark_bytes: usize = 64;
const mark_byte: u8 = 0xc5;

/// The calls kept of a call stack.
const trace_depth: usize = 14;
/// The different call stacks kept. A program has some thousands; what comes after them is reported without a stack.
const trace_capacity: u32 = 1 << 18;
const trace_slot_count: u32 = trace_capacity * 2;
/// A call stack, by its place in `Traces`: 0 is none.
const TraceId = u32;

const Trace = struct {
    hash: u64,
    length: usize,
    return_addresses: [trace_depth]usize,
};

/// The different call stacks blocks were made and freed at, each kept once: `slots` finds one by its hash.
const Traces = struct {
    all: [*]Trace,
    slots: [*]TraceId,
    count: u32,
    opened_bytes: usize,
};

fn pagesFor(length: usize) usize {
    return (length + page_bytes - 1) / page_bytes;
}

const BlockState = enum(u8) {
    /// No block begins in this page.
    none,
    living,
    /// Freed: its pages are closed, and an access to them stops the program.
    freed,
};

/// What is known of the block that begins in a page. Kept beside the pages, not in them: it outlives the block.
const Block = struct {
    /// The length the program asked for.
    length: usize,
    made_at: TraceId,
    freed_at: TraceId,
    made_by_thread: u32,
    freed_by_thread: u32,
    alignment: Alignment,
    state: BlockState,

    fn pageCount(block: Block) usize {
        return pagesFor(block.length);
    }

    /// Where in its first page it starts: as far behind as its alignment lets it, so that it ends at the closed page.
    fn startInPage(block: Block) usize {
        const room: usize = block.pageCount() * page_bytes - block.length;
        return alignBackward(usize, room, @min(block.alignment.toByteUnits(), page_bytes));
    }
};

/// A stretch of reserved addresses, handed out from its start to its end and never again.
const Region = struct {
    base: usize,
    /// The block that begins in each page (`Block.state` says whether one does).
    blocks: [*]Block,
    /// How far `blocks` is usable, in bytes.
    opened_block_bytes: usize,
    /// The first page not handed out yet.
    next_page: usize,
};

const Phase = enum(u8) {
    /// No block made yet.
    unstarted,
    checking,
    /// The system has no way to close pages (an older Linux): every call goes to std's heap.
    plain,
};

/// The heap's counts since the program began.
pub const Counts = struct {
    /// Blocks ever made, blocks living now, and the most that lived at once.
    made: u64 = 0,
    living: usize = 0,
    most_living: usize = 0,
    /// The bytes the living ones were asked for, now and at most.
    living_bytes: usize = 0,
    most_living_bytes: usize = 0,
};

const Heap = struct {
    mutex: std.atomic.Mutex = .unlocked,
    phase: Phase = .unstarted,
    regions: [region_capacity]Region = undefined,
    region_count: usize = 0,
    traces: Traces = undefined,
    counts: Counts = .{},

    fn lock(heap: *Heap) void {
        var tries: u32 = 0;
        while (!heap.mutex.tryLock()) {
            tries += 1;
            const has_waited_long: bool = tries % 64 == 0;
            if (has_waited_long) {
                std.Thread.yield() catch {}; // lint:off catch-suppression: then it waits without giving way
            } else {
                std.atomic.spinLoopHint();
            }
        }
    }

    fn unlock(heap: *Heap) void {
        heap.mutex.unlock();
    }
};

// lint:off module-var: a program has one heap, and a segmentation fault reaches it from nowhere else
var the_heap: Heap = .{};

// ---- The system's memory: addresses reserved, then opened and closed page by page ----

pub const Memory = struct {
    /// Linux's name for a page that cannot be reached and costs the mapping no piece: `madvise` with it.
    const guard_install: u32 = 102;
    /// How much of a table Windows is asked for at a time.
    const table_step_bytes: usize = 1 << 20;

    /// `bytes` of addresses that nothing else will use; null when the system refuses. On Linux their pages can be used
    /// at once and take memory when they are, on Windows each has to be opened first.
    pub fn reserve(bytes: usize) ?usize {
        if (comptime is_windows) {
            var base: ?*anyopaque = null;
            var size: windows.SIZE_T = bytes;
            const status: windows.NTSTATUS = windows.ntdll.NtAllocateVirtualMemory(
                windows.GetCurrentProcess(),
                @ptrCast(&base),
                0,
                &size,
                .{ .RESERVE = true },
                .{ .NOACCESS = true },
            );
            return if (status == .SUCCESS) @intFromPtr(base) else null;
        }
        const access: linux.PROT = .{ .READ = true, .WRITE = true };
        const flags: linux.MAP = .{ .TYPE = .PRIVATE, .ANONYMOUS = true, .NORESERVE = true };
        const base: usize = linux.mmap(null, bytes, access, flags, -1, 0);
        if (linux.errno(base) != .SUCCESS) {
            return null;
        }
        // Small pages only: a large one, given for the first byte written, would take 2 MB for one small block. And
        // no part of it in a core dump, which would walk through every address.
        _ = linux.madvise(@ptrFromInt(base), bytes, linux.MADV.NOHUGEPAGE);
        _ = linux.madvise(@ptrFromInt(base), bytes, linux.MADV.DONTDUMP);
        return base;
    }

    /// Windows: makes reserved pages usable, their bytes zero. Whether the system could.
    pub fn commit(address: usize, bytes: usize) bool {
        if (comptime !is_windows) {
            return true;
        }
        var base: ?*anyopaque = @ptrFromInt(address);
        var size: windows.SIZE_T = bytes;
        const status: windows.NTSTATUS = windows.ntdll.NtAllocateVirtualMemory(
            windows.GetCurrentProcess(),
            @ptrCast(&base),
            0,
            &size,
            .{ .COMMIT = true },
            .{ .READWRITE = true },
        );
        return status == .SUCCESS;
    }

    /// Gives pages back to the system and keeps their addresses: the next access to them is a segmentation fault.
    /// Whether the system could.
    fn close(address: usize, bytes: usize) bool {
        if (comptime is_windows) {
            var base: ?*anyopaque = @ptrFromInt(address);
            var size: windows.SIZE_T = bytes;
            const status: windows.NTSTATUS = windows.ntdll.NtFreeVirtualMemory(
                windows.GetCurrentProcess(),
                @ptrCast(&base),
                &size,
                .{ .DECOMMIT = true },
            );
            return status == .SUCCESS;
        }
        return linux.errno(linux.madvise(@ptrFromInt(address), bytes, guard_install)) == .SUCCESS;
    }

    /// Makes a new block's pages usable and the page behind them not.
    fn openBlock(address: usize, bytes: usize) bool {
        if (comptime is_windows) {
            return commit(address, bytes);
        }
        return close(address + bytes, page_bytes);
    }

    /// Makes a table that begins at `address` usable up to `wanted_bytes`; `opened_bytes` is how far it is now.
    fn growTable(address: usize, opened_bytes: *usize, wanted_bytes: usize) bool {
        if (wanted_bytes <= opened_bytes.*) {
            return true;
        }
        const open_to: usize = alignForward(usize, wanted_bytes, table_step_bytes);
        if (!commit(address + opened_bytes.*, open_to - opened_bytes.*)) {
            return false;
        }
        opened_bytes.* = open_to;
        return true;
    }
};

// ---- Call stacks ----

fn threadNumber() u32 {
    return @intCast(std.Thread.getCurrentId());
}

/// The addresses of a thread's own stack that are known to be readable.
const ReadableStack = struct {
    from: usize,
    to: usize,
};

// lint:off module-var: each thread's own, so that a page of its stack is asked for once
threadlocal var readable_stack: ReadableStack = .{ .from = 0, .to = 0 };

/// Whether eight bytes can be read at `address`, asked of the system: a call it must refuse because its first argument
/// makes no sense says which of the two is wrong - the address first.
fn isReadable(address: usize) bool {
    const no_such_way: usize = ~@as(usize, 0);
    const answer: usize = linux.syscall4(.rt_sigprocmask, no_such_way, address, 0, 8);
    return linux.errno(answer) != .FAULT;
}

/// Whether the two words of a saved frame at `frame` can be read. `below` is in this thread's stack and lower; the
/// pages between the two are asked for, each once.
fn isFrameReadable(frame: usize, below: usize) bool {
    const is_known_stack: bool = below >= readable_stack.from and below <= readable_stack.to;
    if (!is_known_stack) {
        const page: usize = alignBackward(usize, below, page_bytes);
        readable_stack = .{ .from = page, .to = page };
    }
    while (readable_stack.to < frame + 2 * @sizeOf(usize)) {
        if (!isReadable(readable_stack.to)) {
            return false;
        }
        readable_stack.to += page_bytes;
    }
    return true;
}

/// The largest stack frame a walk steps over.
const largest_frame_bytes: usize = 1 << 20;

/// The return addresses from the caller of the heap - `first_address`, which `Allocator` passes down - outward, into
/// `out`; how many. Linux: from saved frame to saved frame, a few nanoseconds each, where the program keeps them
/// (`builtin.omit_frame_pointer`). Windows: by the system's own reader of the tables every function has.
noinline fn captureTrace(out: *[trace_depth]usize, first_address: usize) []const usize {
    out[0] = first_address;
    if (comptime is_windows) {
        const own_calls_room: usize = 12;
        var addresses: [trace_depth + own_calls_room]usize = undefined;
        const found: usize = windows.ntdll.RtlCaptureStackBackTrace(0, addresses.len, @ptrCast(&addresses), null);
        var count: usize = 0;
        for (addresses[0..found]) |address| {
            const is_outside_the_heap: bool = count > 0 or address == first_address;
            // The outermost call may come as an address of 0, which nothing can be said about.
            if (is_outside_the_heap and address != 0 and count < trace_depth) {
                out[count] = address;
                count += 1;
            }
        }
        return out[0..@max(count, 1)];
    }
    if (comptime builtin.omit_frame_pointer) {
        return out[0..1];
    }
    var frame: usize = @frameAddress();
    var below: usize = frame;
    var count: usize = 0;
    while (count < trace_depth) {
        const may_be_frame: bool = frame >= below and frame - below <= largest_frame_bytes and
            frame % @alignOf(usize) == 0;
        if (!may_be_frame or !isFrameReadable(frame, below)) {
            break;
        }
        const saved: *const [2]usize = @ptrFromInt(frame);
        const return_address: usize = saved[1];
        const is_outermost: bool = return_address <= 1;
        if (is_outermost) {
            break;
        }
        const is_outside_the_heap: bool = count > 0 or return_address == first_address;
        if (is_outside_the_heap) {
            out[count] = return_address;
            count += 1;
        }
        below = frame + 2 * @sizeOf(usize);
        frame = saved[0];
    }
    return out[0..@max(count, 1)];
}

/// The number of a call stack, the same for the same calls; 0 once no more can be kept.
fn traceId(traces: *Traces, return_addresses: []const usize) TraceId {
    var hash: u64 = 0x9e3779b97f4a7c15;
    for (return_addresses) |address| {
        hash = (hash ^ address) *% 0xff51afd7ed558ccd;
        hash ^= hash >> 32;
    }
    var slot: u32 = @intCast(hash % trace_slot_count);
    while (traces.slots[slot] != 0) {
        const known: *const Trace = &traces.all[traces.slots[slot]];
        const is_the_same: bool = known.hash == hash and
            eql(usize, known.return_addresses[0..known.length], return_addresses);
        if (is_the_same) {
            return traces.slots[slot];
        }
        slot = (slot + 1) % trace_slot_count;
    }
    const id: TraceId = traces.count + 1;
    if (id == trace_capacity) {
        return 0;
    }
    if (!Memory.growTable(@intFromPtr(traces.all), &traces.opened_bytes, (@as(usize, id) + 1) * @sizeOf(Trace))) {
        return 0;
    }
    traces.count = id;
    const trace: *Trace = &traces.all[id];
    trace.hash = hash;
    trace.length = return_addresses.len;
    @memcpy(trace.return_addresses[0..return_addresses.len], return_addresses);
    traces.slots[slot] = id;
    return id;
}

// ---- Blocks, and the pages they have ----

/// A block and where it is.
const Found = struct {
    region: *Region,
    first_page: usize,
    block: *Block,

    fn pagesAddress(found: Found) usize {
        return found.region.base + found.first_page * page_bytes;
    }

    fn pagesEnd(found: Found) usize {
        return found.pagesAddress() + found.block.pageCount() * page_bytes;
    }

    fn startAddress(found: Found) usize {
        return found.pagesAddress() + found.block.startInPage();
    }

    fn endAddress(found: Found) usize {
        return found.startAddress() + found.block.length;
    }

    /// The marked bytes in front of the block.
    fn marksBefore(found: Found) []u8 {
        const length: usize = @min(found.block.startInPage(), mark_bytes);
        const marks: [*]u8 = @ptrFromInt(found.startAddress() - length);
        return marks[0..length];
    }

    /// The marked bytes between the block's end and the closed page.
    fn marksBehind(found: Found) []u8 {
        const length: usize = @min(found.pagesEnd() - found.endAddress(), mark_bytes);
        const marks: [*]u8 = @ptrFromInt(found.endAddress());
        return marks[0..length];
    }
};

/// The last block that begins at `address` or before it: the one whose pages, or the closed page behind them, the
/// address is in. Null for an address the heap never handed out. The caller has the heap's lock, but for a crash, which
/// may have come while it was held.
fn blockAt(address: usize) ?Found {
    for (the_heap.regions[0..the_heap.region_count]) |*region| {
        const is_outside: bool = address < region.base or address - region.base >= region_bytes;
        if (is_outside) {
            continue;
        }
        var page: usize = (address - region.base) / page_bytes;
        if (page >= region.next_page) {
            return null;
        }
        while (region.blocks[page].state == .none) {
            if (page == 0) {
                return null;
            }
            page -= 1;
        }
        return .{ .region = region, .first_page = page, .block = &region.blocks[page] };
    }
    return null;
}

/// The block that begins in the page behind `found`'s closed one, if one does.
fn blockBehind(found: Found) ?Found {
    const page: usize = found.first_page + found.block.pageCount() + 1;
    const is_block: bool = page < found.region.next_page and found.region.blocks[page].state != .none;
    return if (is_block)
        .{ .region = found.region, .first_page = page, .block = &found.region.blocks[page] }
    else
        null;
}

/// A new stretch of addresses, once the last one is used up. Its first page is closed and never handed out.
fn addRegion(heap: *Heap) ?*Region {
    if (heap.region_count == region_capacity) {
        return null;
    }
    const base: usize = Memory.reserve(region_bytes) orelse return null;
    const blocks: usize = Memory.reserve(region_pages * @sizeOf(Block)) orelse return null;
    if (comptime is_linux) {
        if (!Memory.close(base, page_bytes)) {
            return null;
        }
    }
    const region: *Region = &heap.regions[heap.region_count];
    region.* = .{ .base = base, .blocks = @ptrFromInt(blocks), .opened_block_bytes = 0, .next_page = 1 };
    heap.region_count += 1;
    return region;
}

/// The next page of a region that begins at a multiple of `alignment`.
fn firstPageFor(region: *const Region, alignment: Alignment) usize {
    const next_address: usize = region.base + region.next_page * page_bytes;
    const address: usize = alignForward(usize, next_address, @max(alignment.toByteUnits(), page_bytes));
    return (address - region.base) / page_bytes;
}

/// Where a new block goes: pages never used before, the first at a multiple of `alignment`, and a closed one behind
/// them. Null when the system has no more to give.
fn takePages(heap: *Heap, length: usize, alignment: Alignment) ?Found {
    const page_count: usize = pagesFor(length);
    const pages_wanted: usize = page_count + 1;
    if (pages_wanted > region_pages / 2) {
        return null;
    }
    var region: *Region = &heap.regions[heap.region_count - 1];
    var first_page: usize = firstPageFor(region, alignment);
    if (first_page + pages_wanted > region_pages) {
        region = addRegion(heap) orelse return null;
        first_page = firstPageFor(region, alignment);
    }
    const next_page: usize = first_page + pages_wanted;
    const wanted_block_bytes: usize = next_page * @sizeOf(Block);
    if (!Memory.growTable(@intFromPtr(region.blocks), &region.opened_block_bytes, wanted_block_bytes)) {
        return null;
    }
    region.next_page = next_page;
    return .{ .region = region, .first_page = first_page, .block = &region.blocks[first_page] };
}

// ---- The report ----

/// A report on its way to the screen, which no other thread writes to until the program ends. What cannot be written
/// is left out: there is nobody to tell.
pub const Report = struct {
    terminal: Terminal,

    pub fn begin(buffer: []u8, headline: []const u8) Report {
        std.Options.debug_io.vtable.crashHandler(std.Options.debug_io.userdata);
        var report: Report = .{ .terminal = std.debug.lockStderr(buffer).terminal() };
        tell(report.terminal.updateStyle(.{ .weight = .bold }));
        report.print("\n{s}\n", .{headline});
        tell(report.terminal.setStyle(.reset));
        return report;
    }

    fn tell(written: anyerror!void) void {
        written catch {}; // lint:off catch-suppression: nobody is left to hear that the report can't be written
    }

    pub fn print(report: *Report, comptime text: []const u8, args: anytype) void {
        tell(report.terminal.writer.print(text, args));
    }

    /// The calls of a stack as it is, from the place that `options` name.
    pub fn stack(report: *Report, options: std.debug.StackUnwindOptions) void {
        tell(std.debug.writeCurrentStackTrace(options, &report.terminal));
    }

    /// The calls of a stack that was kept.
    pub fn trace(report: *Report, kept: *const std.debug.StackTrace) void {
        tell(std.debug.writeStackTrace(kept, &report.terminal));
    }

    /// The calls at which a block was made or freed.
    fn calls(report: *Report, id: TraceId) void {
        if (id == 0) {
            report.print("(the calls were not kept: {d} different ones are)\n", .{trace_capacity - 1});
            return;
        }
        const kept: *Trace = &the_heap.traces.all[id];
        report.trace(&.{ .return_addresses = kept.return_addresses[0..kept.length], .skipped = .none });
    }

    /// Where a block was made, and freed if it was.
    fn history(report: *Report, block: *const Block) void {
        if (block.state == .freed) {
            report.print("\nit was freed here, by thread {d}:\n", .{block.freed_by_thread});
            report.calls(block.freed_at);
        }
        report.print("\nit was made here, by thread {d}:\n", .{block.made_by_thread});
        report.calls(block.made_at);
    }

    pub fn end(_: *Report) noreturn {
        std.debug.unlockStderr();
        std.process.abort();
    }
};

/// What a call to free a block can get wrong.
const FreeMistake = enum {
    not_this_heap,
    freed_twice,
    not_the_start,
    another_length,
    another_alignment,
    written_before,
    written_behind,

    fn headline(mistake: FreeMistake) []const u8 {
        return switch (mistake) {
            .not_this_heap => "MEMORY FREED, BUT NEVER MADE BY THIS HEAP",
            .freed_twice => "MEMORY FREED TWICE",
            .not_the_start => "MEMORY FREED BY A POINTER INTO THE MIDDLE OF A BLOCK",
            .another_length => "MEMORY FREED WITH ANOTHER LENGTH THAN IT WAS MADE WITH",
            .another_alignment => "MEMORY FREED WITH ANOTHER ALIGNMENT THAN IT WAS MADE WITH",
            .written_before => "MEMORY WRITTEN IN FRONT OF ITS START",
            .written_behind => "MEMORY WRITTEN PAST ITS END",
        };
    }
};

/// Which of the marked bytes were written, and with what: the values often say who wrote them.
fn reportMarks(report: *Report, marks: []const u8, place: []const u8) void {
    var first: usize = 0;
    while (marks[first] == mark_byte) {
        first += 1;
    }
    var last: usize = marks.len - 1;
    while (marks[last] == mark_byte) {
        last -= 1;
    }
    report.print(": of the {d} bytes {s}, {d} to {d} now hold {x}", .{
        marks.len,
        place,
        first,
        last,
        marks[first..][0..@min(last + 1 - first, 16)],
    });
}

noinline fn reportFree(
    mistake: FreeMistake,
    memory: []const u8,
    found: ?Found,
    return_address: usize,
) noreturn {
    @branchHint(.cold);
    var buffer: [512]u8 = undefined;
    var report: Report = .begin(&buffer, mistake.headline());
    const address: usize = @intFromPtr(memory.ptr);
    report.print("{d} bytes at 0x{x}", .{ memory.len, address });
    if (found) |near| {
        const block: *const Block = near.block;
        switch (mistake) {
            .not_the_start => report.print(": byte {d} of a block of {d} bytes", .{
                address -% near.startAddress(),
                block.length,
            }),
            .another_length => report.print(": the block has {d}", .{block.length}),
            .another_alignment => report.print(": the block was aligned to {d}", .{block.alignment.toByteUnits()}),
            .written_before => reportMarks(&report, near.marksBefore(), "in front of it"),
            .written_behind => reportMarks(&report, near.marksBehind(), "behind it"),
            .freed_twice, .not_this_heap => {},
        }
    }
    report.print("\n\nthe call to free it, by thread {d}:\n", .{threadNumber()});
    report.stack(.{ .first_address = return_address, .allow_unsafe_unwind = true });
    if (found) |near| {
        report.history(near.block);
    }
    report.end();
}

fn reportAccess(
    address: usize,
    found: Found,
    context: ?std.debug.CpuContextPtr,
) noreturn {
    const block: *const Block = found.block;
    const is_past_end: bool = address >= found.endAddress();
    const headline: []const u8 = if (block.state == .freed)
        "MEMORY USED AFTER IT WAS FREED"
    else if (is_past_end)
        "MEMORY USED PAST ITS END"
    else
        "MEMORY USED WHERE IT IS CLOSED";
    var buffer: [512]u8 = undefined;
    var report: Report = .begin(&buffer, headline);
    report.print("address 0x{x} is ", .{address});
    if (is_past_end) {
        report.print("byte {d} past the end", .{address - found.endAddress() + 1});
    } else {
        report.print("byte {d}", .{address -% found.startAddress()});
    }
    const life: []const u8 = if (block.state == .freed) "freed " else "";
    report.print(" of a {s}block of {d} bytes\n", .{ life, block.length });
    if (is_past_end) {
        if (blockBehind(found)) |next| {
            const distance: usize = next.startAddress() - address;
            const is_nearer: bool = distance < address - found.endAddress();
            if (is_nearer) {
                report.print("(or {d} bytes in front of the next block, of {d} bytes)\n", .{
                    distance,
                    next.block.length,
                });
            }
        }
    }
    report.print("\nthe access, by thread {d}:\n", .{threadNumber()});
    if (context) |registers| {
        report.stack(.{ .context = registers, .allow_unsafe_unwind = true });
    }
    report.history(block);
    report.end();
}

// ---- The heap's four calls ----

fn setUp(heap: *Heap) bool {
    const slot_bytes: usize = trace_slot_count * @sizeOf(TraceId);
    const traces: usize = Memory.reserve(trace_capacity * @sizeOf(Trace)) orelse return false;
    const slots: usize = Memory.reserve(slot_bytes) orelse return false;
    if (!Memory.commit(slots, slot_bytes)) {
        return false;
    }
    heap.traces = .{ .all = @ptrFromInt(traces), .slots = @ptrFromInt(slots), .count = 0, .opened_bytes = 0 };
    return addRegion(heap) != null;
}

/// Whether the heap checks, after setting it up at the program's first allocation.
fn isChecking(heap: *Heap) bool {
    const phase: Phase = @atomicLoad(Phase, &heap.phase, .acquire);
    if (phase != .unstarted) {
        return phase == .checking;
    }
    heap.lock();
    defer heap.unlock();
    if (heap.phase == .unstarted) {
        const is_set_up: bool = setUp(heap);
        if (!is_set_up) {
            std.log.scoped(.heap).warn(
                "memory is not checked: this system can't close single pages (Linux 6.13 or newer can)",
                .{},
            );
        }
        @atomicStore(Phase, &heap.phase, if (is_set_up) .checking else .plain, .release);
    }
    return heap.phase == .checking;
}

fn make(
    _: *anyopaque,
    length: usize,
    alignment: Alignment,
    return_address: usize,
) ?[*]u8 {
    const heap: *Heap = &the_heap;
    if (!isChecking(heap)) {
        return plain_heap.rawAlloc(length, alignment, return_address);
    }
    var addresses: [trace_depth]usize = undefined;
    const trace: []const usize = captureTrace(&addresses, return_address);
    const thread: u32 = threadNumber();
    const made: Found = place: {
        heap.lock();
        defer heap.unlock();
        const made: Found = takePages(heap, length, alignment) orelse return null;
        made.block.* = .{
            .length = length,
            .made_at = traceId(&heap.traces, trace),
            .freed_at = 0,
            .made_by_thread = thread,
            .freed_by_thread = 0,
            .alignment = alignment,
            .state = .living,
        };
        const counts: *Counts = &heap.counts;
        counts.made += 1;
        counts.living += 1;
        counts.most_living = @max(counts.most_living, counts.living);
        counts.living_bytes += length;
        counts.most_living_bytes = @max(counts.most_living_bytes, counts.living_bytes);
        break :place made;
    };
    // The addresses are this call's alone from here on, so the system is asked outside the lock.
    if (!Memory.openBlock(made.pagesAddress(), made.pagesEnd() - made.pagesAddress())) {
        heap.lock();
        defer heap.unlock();
        made.block.state = .freed;
        heap.counts.living -= 1;
        heap.counts.living_bytes -= length;
        return null;
    }
    @memset(made.marksBefore(), mark_byte);
    @memset(made.marksBehind(), mark_byte);
    return @ptrFromInt(made.startAddress());
}

/// A block never changes its length in place: what grows or shrinks moves.
fn resize(
    _: *anyopaque,
    memory: []u8,
    alignment: Alignment,
    new_length: usize,
    return_address: usize,
) bool {
    if (isChecking(&the_heap)) {
        return false;
    }
    return plain_heap.rawResize(memory, alignment, new_length, return_address);
}

fn remap(
    _: *anyopaque,
    memory: []u8,
    alignment: Alignment,
    new_length: usize,
    return_address: usize,
) ?[*]u8 {
    if (isChecking(&the_heap)) {
        return null;
    }
    return plain_heap.rawRemap(memory, alignment, new_length, return_address);
}

fn isMarked(marks: []const u8) bool {
    return std.mem.allEqual(u8, marks, mark_byte);
}

/// What is wrong with freeing `memory`, which lies in the block `found`; null when nothing is.
fn mistakeOf(found: Found, memory: []const u8, alignment: Alignment) ?FreeMistake {
    const block: *const Block = found.block;
    if (block.state == .freed) {
        return .freed_twice;
    }
    if (@intFromPtr(memory.ptr) != found.startAddress()) {
        return .not_the_start;
    }
    if (memory.len != block.length) {
        return .another_length;
    }
    if (alignment != block.alignment) {
        return .another_alignment;
    }
    if (!isMarked(found.marksBefore())) {
        return .written_before;
    }
    if (!isMarked(found.marksBehind())) {
        return .written_behind;
    }
    return null;
}

fn free(_: *anyopaque, memory: []u8, alignment: Alignment, return_address: usize) void {
    const heap: *Heap = &the_heap;
    if (!isChecking(heap)) {
        return plain_heap.rawFree(memory, alignment, return_address);
    }
    var addresses: [trace_depth]usize = undefined;
    const trace: []const usize = captureTrace(&addresses, return_address);
    const thread: u32 = threadNumber();
    const found: Found = freed: {
        heap.lock();
        defer heap.unlock();
        const found: Found = blockAt(@intFromPtr(memory.ptr)) orelse {
            reportFree(.not_this_heap, memory, null, return_address);
        };
        if (mistakeOf(found, memory, alignment)) |mistake| {
            reportFree(mistake, memory, found, return_address);
        }
        const block: *Block = found.block;
        block.state = .freed;
        block.freed_at = traceId(&heap.traces, trace);
        block.freed_by_thread = thread;
        heap.counts.living -= 1;
        heap.counts.living_bytes -= block.length;
        break :freed found;
    };
    if (!Memory.close(found.pagesAddress(), found.pagesEnd() - found.pagesAddress())) {
        @panic("the system refused to close a freed block's pages");
    }
}

/// The heap as Zig passes one around. It is the same for the whole program.
pub const allocator: Allocator = .{
    .ptr = undefined,
    .vtable = &.{ .alloc = make, .resize = resize, .remap = remap, .free = free },
};

/// The heap's counts now.
// lint:off dead-code: public heap diagnostic API
pub fn currentCounts() Counts {
    the_heap.lock();
    defer the_heap.unlock();
    return the_heap.counts;
}

// ---- Crashes ----

/// The crash of a thread that has no stack left. std names one function for it at best, and on Windows says nothing.
const UsedUpStack = struct {
    registers: std.debug.CpuContextPtr,
    thread: u32,

    const Registers = std.debug.cpu_context.Native;

    /// Windows says itself what the crash was. On Linux it was an address just below the stack pointer.
    fn isCrash(
        address: ?usize,
        name: []const u8,
        registers: std.debug.CpuContextPtr,
    ) bool {
        if (startsWith(u8, name, "Stack overflow")) {
            return true;
        }
        if (comptime builtin.cpu.arch != .x86_64) {
            return false;
        }
        const place: usize = address orelse return false;
        const largest_function_stack: usize = 1 << 26;
        const stack_pointer: usize = registers.gprs.get(.rsp);
        return place < stack_pointer + page_bytes and stack_pointer -| place < largest_function_stack;
    }

    fn report(used_up: *const UsedUpStack) noreturn {
        if (comptime is_windows) {
            used_up.reportFromNewThread();
        }
        used_up.write();
    }

    fn write(used_up: *const UsedUpStack) noreturn {
        var buffer: [512]u8 = undefined;
        var out: Report = .begin(&buffer, "THE STACK IS USED UP");
        out.print("too deep a recursion, or too large a variable in a function\n", .{});
        out.print("\nthe last calls, by thread {d}:\n", .{used_up.thread});
        const registers: Registers = leaveProbe(used_up.registers.*);
        var addresses: [trace_depth]usize = undefined;
        // A trace holds the addresses after the calls, and std adds one to where the registers stand, to be alike.
        const first_address: usize = registers.getPc() + 1;
        const calls: std.debug.StackTrace = if (comptime is_windows)
            walkOtherStack(&registers, first_address, &addresses)
        else
            std.debug.captureCurrentStackTrace(
                .{ .context = &registers, .first_address = first_address, .allow_unsafe_unwind = true },
                &addresses,
            );
        out.trace(&calls);
        out.end();
    }

    /// `registers`, or its caller's where they are of the probe: a small function of Zig's that touches the stack page
    /// by page before a function with large variables uses it. It keeps no record by which a trace could leave it.
    fn leaveProbe(registers: Registers) Registers {
        if (comptime builtin.cpu.arch != .x86_64) {
            return registers;
        }
        const probe: *const anyopaque = @extern(*const anyopaque, .{
            .name = if (is_windows) "___chkstk_ms" else "__zig_probe_stack",
        });
        const probe_length: usize = 96;
        const is_in_probe: bool = registers.gprs.get(.rip) -% @intFromPtr(probe) < probe_length;
        if (!is_in_probe) {
            return registers;
        }
        // What lies below its caller's address: on Windows two registers; on Linux one, and all that it has stepped
        // down so far of the bytes asked for in `rax`, with `rcx` left.
        const asked: usize = registers.gprs.get(.rax);
        const left: usize = registers.gprs.get(.rcx);
        const step_bytes: usize = 4096;
        const pushed: usize = if (is_windows)
            2 * @sizeOf(usize)
        else if (left > step_bytes)
            @sizeOf(usize) + asked - left + step_bytes
        else
            @sizeOf(usize) + asked;
        const caller: *const usize = @ptrFromInt(registers.gprs.get(.rsp) + pushed);
        var outside: Registers = registers;
        outside.gprs.set(.rip, caller.*);
        outside.gprs.set(.rsp, @intFromPtr(caller) + @sizeOf(usize));
        return outside;
    }

    // ---- Windows ----
    //
    // The thread that has to report is left a page or two of its stack, far too little for a report: the program would
    // end without a word. So every thread keeps some back from its start on, enough to start another one, and that one
    // reports, on a stack of its own. Linux gives a crash its own stack.

    const kept_back_bytes: u32 = 1 << 16;
    const no_timeout: windows.DWORD = 0xffff_ffff;

    extern "kernel32" fn SetThreadStackGuarantee(bytes: *u32) callconv(.winapi) windows.BOOL;
    extern "kernel32" fn CreateThread(
        attributes: ?*anyopaque,
        stack_bytes: usize,
        start: *const fn (*const UsedUpStack) callconv(.winapi) windows.DWORD,
        argument: *const UsedUpStack,
        flags: windows.DWORD,
        id: ?*windows.DWORD,
    ) callconv(.winapi) ?windows.HANDLE;
    extern "kernel32" fn WaitForSingleObject(
        handle: windows.HANDLE,
        milliseconds: windows.DWORD,
    ) callconv(.winapi) windows.DWORD;

    /// Windows calls what stands in this section as the program starts, and in each thread that it starts later.
    const keep_back_first: windows.PIMAGE_TLS_CALLBACK = &keepBack;

    /// Puts that call into the program: std's own callbacks stand in the same section.
    fn catchThem() void {
        comptime {
            @export(&keep_back_first, .{ .name = "zimr_keep_stack_back_first", .section = ".CRT$XLC" });
        }
    }

    fn keepBack(
        _: windows.PVOID,
        reason: windows.DWORD,
        _: windows.PVOID,
    ) callconv(.winapi) void {
        const program_starts: windows.DWORD = 1;
        const thread_starts: windows.DWORD = 2;
        if (reason == program_starts or reason == thread_starts) {
            var bytes: u32 = kept_back_bytes;
            _ = SetThreadStackGuarantee(&bytes);
        }
    }

    /// The calls of the thread that `registers` are of. std's own walk ends where the stack is not the one it runs on.
    fn walkOtherStack(
        registers: *const Registers,
        first_address: usize,
        addresses: []usize,
    ) std.debug.StackTrace {
        var walk: std.debug.SelfInfo.UnwindContext = .init(registers);
        var count: usize = 0;
        var address: usize = first_address;
        while (count < addresses.len and address != 0) {
            addresses[count] = address;
            count += 1;
            var image_base: usize = undefined;
            const function: *windows.RUNTIME_FUNCTION =
                windows.ntdll.RtlLookupFunctionEntry(address - 1, &image_base, &walk.history_table) orelse break;
            var handler_data: ?*anyopaque = null;
            var frame: usize = undefined;
            _ = windows.ntdll.RtlVirtualUnwind(
                windows.UNW_FLAG_NHANDLER,
                image_base,
                walk.cur.getRegs().ip,
                function,
                &walk.cur,
                &handler_data,
                &frame,
                null,
            );
            address = walk.cur.getRegs().ip;
        }
        return .{ .return_addresses = addresses[0..count], .skipped = if (address == 0) .none else .unknown };
    }

    /// Ends the program with the report, or returns when no thread can be started.
    fn reportFromNewThread(used_up: *const UsedUpStack) void {
        const thread: windows.HANDLE = CreateThread(null, 0, &writeFromNewThread, used_up, 0, null) orelse return;
        _ = WaitForSingleObject(thread, no_timeout);
    }

    fn writeFromNewThread(used_up: *const UsedUpStack) callconv(.winapi) windows.DWORD {
        used_up.write();
    }
};

/// Memory read before it was given a value, which a debug build fills with 0xaa, and used as a pointer: a crash that
/// std reports without an address. Returns when no register holds such a value.
fn reportUndefinedPointer(registers: std.debug.CpuContextPtr) void {
    if (comptime builtin.cpu.arch != .x86_64) {
        return;
    }
    const largest_offset: u64 = 1 << 24;
    const never_written: u64 = 0xaaaa_aaaa_aaaa_aaaa;
    for (registers.gprs.values, 0..) |value, index| {
        const is_never_written: bool = value -% never_written < largest_offset;
        if (is_never_written) {
            const register: @TypeOf(registers.gprs).Key = @fromBackingInt(@intCast(index));
            var buffer: [512]u8 = undefined;
            var report: Report = .begin(&buffer, "MEMORY USED BEFORE IT WAS GIVEN A VALUE");
            report.print("register {t} holds 0x{x}: `undefined` used as a pointer\n", .{ register, value });
            report.print("\nthe access, by thread {d}:\n", .{threadNumber()});
            report.stack(.{ .context = registers, .allow_unsafe_unwind = true });
            report.end();
        }
    }
}

// lint:off module-var: set by the first crash, so that one inside the report goes to std's handler
var is_reporting: bool = false;

/// What a program's root hands its crashes to (`pub const debug = struct { pub const handleSegfault = ...; };`): when
/// the address was a block's, it says which, what happened to it and where. It knows a used-up stack too, and a pointer
/// that was never given a value; everything else goes on to std's handler.
pub fn handleSegfault(
    address: ?usize,
    name: []const u8,
    context: ?std.debug.CpuContextPtr,
) noreturn {
    @branchHint(.cold);
    if (comptime is_windows) {
        UsedUpStack.catchThem();
    }
    const is_second_crash: bool = @atomicRmw(bool, &is_reporting, .Xchg, true, .acq_rel);
    if (is_second_crash) {
        std.debug.defaultHandleSegfault(address, name, context);
    }
    const found: ?Found = if (address) |place| blockAt(place) else null;
    if (found) |near| {
        reportAccess(address.?, near, context);
    }
    if (context) |registers| {
        if (UsedUpStack.isCrash(address, name, registers)) {
            const used_up: UsedUpStack = .{ .registers = registers, .thread = threadNumber() };
            used_up.report();
        }
        reportUndefinedPointer(registers);
    }
    std.debug.defaultHandleSegfault(address, name, context);
}

// ---- Leaks ----

/// What is still living of the blocks made at one place.
const Leak = struct {
    trace: TraceId,
    count: usize,
    bytes: usize,

    fn isLarger(_: void, one: Leak, other: Leak) bool {
        return one.bytes > other.bytes;
    }
};

/// What a counted word ends with: 1 block, 2 blocks.
fn pluralEnding(count: usize) []const u8 {
    return if (count == 1) "" else "s";
}

/// Lists the blocks that are still living, by the place they were made at, the most bytes first; how many there are.
/// A program calls it once everything it holds is freed: what is left was forgotten.
pub fn logLeaks() usize {
    const heap: *Heap = &the_heap;
    if (@atomicLoad(Phase, &heap.phase, .acquire) != .checking) {
        return 0;
    }
    const largest_listed: usize = 8;
    heap.lock();
    defer heap.unlock();
    if (heap.counts.living == 0) {
        return 0;
    }
    const leak_bytes: usize = trace_capacity * @sizeOf(Leak);
    const table: usize = Memory.reserve(leak_bytes) orelse return heap.counts.living;
    if (!Memory.commit(table, leak_bytes)) {
        return heap.counts.living;
    }
    const all_leaks: [*]Leak = @ptrFromInt(table);
    const leaks: []Leak = all_leaks[0 .. heap.traces.count + 1];
    for (leaks, 0..) |*leak, id| {
        leak.* = .{ .trace = @intCast(id), .count = 0, .bytes = 0 };
    }
    for (heap.regions[0..heap.region_count]) |*region| {
        var page: usize = 1;
        while (page < region.next_page) {
            const block: *const Block = &region.blocks[page];
            if (block.state == .living) {
                leaks[block.made_at].count += 1;
                leaks[block.made_at].bytes += block.length;
            }
            page += if (block.state == .none) 1 else block.pageCount() + 1;
        }
    }
    sortSlice(Leak, leaks, {}, Leak.isLarger);
    var place_count: usize = 0;
    while (place_count < leaks.len and leaks[place_count].count > 0) {
        place_count += 1;
    }

    var buffer: [512]u8 = undefined;
    var report: Report = .{ .terminal = std.debug.lockStderr(&buffer).terminal() };
    defer std.debug.unlockStderr();
    report.print("\nMEMORY NEVER FREED: {d} block{s}, {d} bytes, made at {d} place{s}\n", .{
        heap.counts.living,
        pluralEnding(heap.counts.living),
        heap.counts.living_bytes,
        place_count,
        pluralEnding(place_count),
    });
    for (leaks[0..@min(place_count, largest_listed)]) |leak| {
        report.print("\n{d} block{s}, {d} bytes, made here:\n", .{ leak.count, pluralEnding(leak.count), leak.bytes });
        report.calls(leak.trace);
    }
    return heap.counts.living;
}

// ---- Tests ----
//
// What ends the program - the reports - is checked from outside: `zig build memory-bugs` runs a program for each kind
// of mistake (tools/memory_bugs.zig) and reads what it says.

test "a block ends at a closed page, starts where it must, and holds what is written" {
    if (comptime !is_supported) {
        return error.SkipZigTest;
    }
    const alignments: []const Alignment = &.{ .@"1", .@"4", .@"16", .@"64", .fromByteUnits(4 * page_bytes) };
    const lengths: []const usize = &.{ 1, 3, 16, 100, page_bytes - 1, page_bytes, page_bytes + 1, 5 * page_bytes + 7 };
    for (alignments) |alignment| {
        for (lengths) |length| {
            const start: [*]u8 = allocator.rawAlloc(length, alignment, @returnAddress()).?;
            const memory: []u8 = start[0..length];
            const address: usize = @intFromPtr(start);
            try expect(alignment.check(address));
            const found: Found = blockAt(address).?;
            try expectEqual(address, found.startAddress());
            // Nothing but what the alignment asks for lies between the block and the closed page.
            const gap: usize = found.pagesEnd() - found.endAddress();
            try expect(gap < @min(alignment.toByteUnits(), page_bytes));
            @memset(memory, 0x3c);
            try expectEqual(null, mistakeOf(found, memory, alignment));
            allocator.rawFree(memory, alignment, @returnAddress());
            try expectEqual(FreeMistake.freed_twice, mistakeOf(found, memory, alignment));
        }
    }
}

test "an address is not handed out again" {
    if (comptime !is_supported) {
        return error.SkipZigTest;
    }
    const first: *u64 = try allocator.create(u64);
    const first_address: usize = @intFromPtr(first);
    allocator.destroy(first);
    for (0..100) |_| {
        const later: *u64 = try allocator.create(u64);
        try expect(@intFromPtr(later) != first_address);
        allocator.destroy(later);
    }
    try expectEqual(first_address, blockAt(first_address).?.startAddress());
}

test "each way to free a block wrongly has its name" {
    if (comptime !is_supported) {
        return error.SkipZigTest;
    }
    const memory: []align(16) u8 = try allocator.alignedAlloc(u8, .@"16", 29);
    defer allocator.free(memory);
    const found: Found = blockAt(@intFromPtr(memory.ptr)).?;
    try expectEqual(FreeMistake.not_the_start, mistakeOf(found, memory[4..], .@"16"));
    try expectEqual(FreeMistake.another_length, mistakeOf(found, memory[0..20], .@"16"));
    try expectEqual(FreeMistake.another_alignment, mistakeOf(found, memory, .@"8"));
    const marks_behind: []u8 = found.marksBehind();
    try expectEqual(3, marks_behind.len);
    marks_behind[2] = 0;
    try expectEqual(FreeMistake.written_behind, mistakeOf(found, memory, .@"16"));
    marks_behind[2] = mark_byte;
    const marks_before: []u8 = found.marksBefore();
    try expectEqual(mark_bytes, marks_before.len);
    marks_before[mark_bytes - 1] = 0;
    try expectEqual(FreeMistake.written_before, mistakeOf(found, memory, .@"16"));
    marks_before[mark_bytes - 1] = mark_byte;
}

test "a list that grows moves every time, and threads take blocks side by side" {
    if (comptime !is_supported or builtin.single_threaded) {
        return error.SkipZigTest;
    }
    const Worker = struct {
        fn growLists(sum: *u64) void {
            for (0..50) |round| {
                var numbers: ArrayList(u64) = .empty;
                defer numbers.deinit(allocator);
                for (0..300) |number| {
                    numbers.append(allocator, number + round) catch return;
                }
                for (numbers.items) |number| {
                    sum.* += number;
                }
            }
        }
    };
    const living_before: usize = currentCounts().living;
    var sums: [4]u64 = @splat(0);
    var threads: [4]std.Thread = undefined;
    for (&threads, &sums) |*thread, *sum| {
        thread.* = try std.Thread.spawn(.{}, Worker.growLists, .{sum});
    }
    for (threads) |thread| {
        thread.join();
    }
    for (sums) |sum| {
        try expectEqual(sums[0], sum);
    }
    try expectEqual(living_before, currentCounts().living);
}
