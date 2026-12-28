//! THE ADDRESS CHECKS - what stands behind `-Dsanitize=address`: a pointer to a function's own variable, used after the
//! function returned, stops the program at the line that uses it.
//!
//! The heap that checks (`checked_heap.zig`) watches the heap's blocks. A function's own variables lie on the stack,
//! which nobody frees: the next call writes its variables over them, and a pointer kept too long reads those. The usual
//! way to make one is a value that points into itself - it holds an arena and that arena's allocator, or a buffer and a
//! slice of it - and is then returned or copied: the pointer still points to where the value was made.
//!
//! So here the program itself looks before every access. LLVM's AddressSanitizer compiles that in; Zig has no switch
//! for it, and the build takes a way around (build.zig, `sanitizedExe`). What the compiled-in half calls is this file,
//! linked beside the program: GCC and clang bring a C++ library for it, and with ours there is nothing to install, on
//! Linux or on Windows, and a report reads like the heap's.
//!
//! A BYTE OF SHADOW STANDS FOR EIGHT BYTES OF MEMORY and says how many of them may be used. It lies at a place that is
//! worked out from the address alone, `address / 8 + shadowBase()`, so that a check is a few instructions:
//!
//!     0             all eight
//!     1 to 7        the first so many
//!     0x80 and up   none, and the value says why (`Closed`)
//!
//! Memory that nobody marks has zeros there, and may be used: the C library's, the graphics driver's.
//!
//! A FUNCTION WHOSE VARIABLES ARE POINTED TO gets a frame for them away from the stack (`Frames`), with closed bytes
//! between them. When it returns, the whole frame is closed, and stays so until another call is given the same one -
//! which comes late, for the frames of a size are taken in turn, thousands of them:
//!
//!     | header | closed | variable | closed | variable | closed |    returned:    | closed ................ |
//!
//! What it finds, beside a pointer kept past its function's return: a pointer kept past the end of a variable's scope,
//! and an access past the end of a variable, or - on Linux - of a global. What it does not: a frame larger than 64 KB
//! stays on the stack, where returning closes nothing.
//!
//! THE COST: building takes about twice as long. The program runs as fast as a plain debug build, or faster, for LLVM
//! optimizes it as it puts the checks in.

const builtin = @import("builtin");
const std = @import("std");
const checked_heap = @import("checked_heap.zig");

const Memory = checked_heap.Memory;
const Report = checked_heap.Report;
const windows = std.os.windows;
const linux = std.os.linux;
const alignBackward = std.mem.alignBackward;
const indexOfScalar = std.mem.indexOfScalar;
const parseInt = std.fmt.parseInt;

const is_windows: bool = builtin.os.tag == .windows;

// ---- The shadow ----

/// The bytes one byte of shadow stands for.
const granule_bytes: usize = 8;
/// The shadow of every address a program can have.
const shadow_bytes: usize = 1 << 44;
/// Where LLVM's checks look for the shadow on Linux: the number is compiled into them.
const linux_shadow_base: usize = 0x7fff_8000;
// lint:off module-var: read by every check compiled into a Windows program, under LLVM's name for it
var windows_shadow_base: usize = 0;

fn shadowBase() usize {
    return if (is_windows) windows_shadow_base else linux_shadow_base;
}

fn shadowOf(address: usize) *u8 {
    return @ptrFromInt(address / granule_bytes + shadowBase());
}

/// The shadow of `length` bytes from `address`, which must be more than none.
fn shadowRange(address: usize, length: usize) []u8 {
    const first: [*]u8 = @ptrCast(shadowOf(address));
    return first[0 .. (address + length - 1) / granule_bytes - address / granule_bytes + 1];
}

/// Why the bytes behind a shadow value of 0x80 and up may not be used: LLVM's numbers.
const Closed = enum(u8) {
    before_variables = 0xf1,
    between_variables = 0xf2,
    behind_variables = 0xf3,
    returned = 0xf5,
    out_of_scope = 0xf8,
    behind_global = 0xf9,
    _,

    fn headline(closed: Closed) []const u8 {
        return switch (closed) {
            .returned => "MEMORY USED AFTER ITS FUNCTION RETURNED",
            .out_of_scope => "MEMORY USED AFTER ITS SCOPE ENDED",
            .before_variables, .between_variables, .behind_variables => "MEMORY USED BESIDE A VARIABLE",
            .behind_global => "MEMORY USED PAST THE END OF A GLOBAL",
            _ => "MEMORY USED WHERE IT IS CLOSED",
        };
    }
};

fn isByteOpen(address: usize) bool {
    const shadow: u8 = shadowOf(address).*;
    return shadow == 0 or (shadow < granule_bytes and address % granule_bytes < shadow);
}

/// Whether all of `length` bytes from `address` may be used.
fn isOpen(address: usize, length: usize) bool {
    if (length == 0) {
        return true;
    }
    const shadow: []const u8 = shadowRange(address, length);
    return std.mem.allEqual(u8, shadow[0 .. shadow.len - 1], 0) and isByteOpen(address + length - 1);
}

// ---- Frames ----

/// LLVM asks for frames in eleven sizes, from 64 bytes to 64 KB, each twice the one before.
const class_count: usize = 11;
const smallest_frame_bytes: usize = 64;
/// The room of all frames of one size: 65,536 of the smallest, 64 of the largest.
const class_bytes: usize = 1 << 22;
// lint:off module-var: where the frames of every size lie, one size behind the other; 0 before `openShadow`
var frames_base: usize = 0;

/// The frames of one size. The program calls `take` as a function begins, and `giveBack` as it returns; for the five
/// smallest sizes `giveBack` is compiled into the function instead.
fn Frames(comptime class: usize) type {
    return struct {
        const frame_bytes: usize = smallest_frame_bytes << class;
        const frame_count: usize = class_bytes / frame_bytes;
        comptime {
            if (@popCount(frame_count) != 1) {
                @compileError("frames are counted off with a mask, so their number must be a power of two");
            }
        }

        // lint:off module-var: which frames have a function in them, set back to 0 by the function's own code
        var is_taken: [frame_count]u8 = @splat(0);
        // lint:off module-var: each thread's own, so that threads take frames without waiting for each other
        threadlocal var taken_count: usize = 0;

        /// A frame for a function's variables, its shadow open; 0 when none is free, and the function uses the stack.
        fn take(_: usize) callconv(.c) usize {
            const most_tries: usize = 64;
            // Threads begin at different places: their copies of `taken_count` lie at different addresses.
            const first_index: usize = (@intFromPtr(&taken_count) *% 0x9e37_79b9_7f4a_7c15) >> 40;
            for (0..most_tries) |_| {
                const index: usize = (first_index +% taken_count) % frame_count;
                taken_count +%= 1;
                if (@cmpxchgStrong(u8, &is_taken[index], 0, 1, .acquire, .monotonic) != null) {
                    continue;
                }
                const frame: usize = frames_base + class * class_bytes + index * frame_bytes;
                @memset(shadowRange(frame, frame_bytes), 0);
                // The function finds the byte that frees its frame here, in the frame's last eight bytes.
                const flag_address: *usize = @ptrFromInt(frame + frame_bytes - @sizeOf(usize));
                flag_address.* = @intFromPtr(&is_taken[index]);
                return frame;
            }
            return 0;
        }

        fn giveBack(frame: usize, _: usize) callconv(.c) void {
            @memset(shadowRange(frame, frame_bytes), @backingInt(Closed.returned));
            const index: usize = (frame - frames_base - class * class_bytes) / frame_bytes;
            @atomicStore(u8, &is_taken[index], 0, .release);
        }
    };
}

/// What a function writes at the start of its frame.
const FrameHeader = extern struct {
    magic: usize,
    /// How many variables, then for each its offset, length, the length of its name, and its name.
    variables: [*:0]const u8,
    function: usize,

    const living: usize = 0x41b5_8ab3;
    const returned: usize = 0x45e0_360e;
};

fn headerAt(address: usize) ?*const FrameHeader {
    const header: *const FrameHeader = @ptrFromInt(address);
    const is_header: bool = header.magic == FrameHeader.living or header.magic == FrameHeader.returned;
    return if (is_header) header else null;
}

/// The frame `address` lies in: one of `Frames`, or one on the stack, whose start is looked for downward; null when
/// there is none.
fn frameAt(address: usize) ?*const FrameHeader {
    const in_frames: usize = address -% frames_base;
    if (in_frames < class_count * class_bytes) {
        const frame_bytes: usize = smallest_frame_bytes << @intCast(in_frames / class_bytes);
        return headerAt(alignBackward(usize, address, frame_bytes));
    }
    const farthest: usize = 1 << 24;
    var place: usize = alignBackward(usize, address, granule_bytes);
    const lowest: usize = place - @min(place, farthest);
    while (place > lowest and shadowOf(place).* != @backingInt(Closed.before_variables)) {
        place -= granule_bytes;
    }
    while (place > lowest and shadowOf(place - granule_bytes).* == @backingInt(Closed.before_variables)) {
        place -= granule_bytes;
    }
    return if (place > lowest) headerAt(place) else null;
}

const Variable = struct {
    offset: usize,
    length: usize,
    /// Its name and, behind a colon, the line it is declared on.
    name: []const u8,

    /// How many bytes `offset` is away from the variable; 0 inside it.
    fn distanceFrom(variable: Variable, offset: usize) usize {
        if (offset < variable.offset) {
            return variable.offset - offset;
        }
        return (offset + 1) -| (variable.offset + variable.length);
    }
};

/// The number `rest` begins with, taken off it with the space behind it.
fn takeNumber(rest: *[]const u8) ?usize {
    const end: usize = indexOfScalar(u8, rest.*, ' ') orelse rest.len;
    const number: usize = parseInt(usize, rest.*[0..end], 10) catch return null;
    rest.* = rest.*[@min(end + 1, rest.len)..];
    return number;
}

/// The variable of a frame at `offset`, or the nearest one.
fn variableAt(header: *const FrameHeader, offset: usize) ?Variable {
    var rest: []const u8 = std.mem.span(header.variables);
    const count: usize = takeNumber(&rest) orelse return null;
    var nearest: ?Variable = null;
    for (0..count) |_| {
        const variable_offset: usize = takeNumber(&rest) orelse break;
        const length: usize = takeNumber(&rest) orelse break;
        const name_length: usize = takeNumber(&rest) orelse break;
        if (name_length > rest.len) {
            break;
        }
        const variable: Variable = .{
            .offset = variable_offset,
            .length = length,
            .name = rest[0..name_length],
        };
        rest = rest[@min(name_length + 1, rest.len)..];
        const is_nearer: bool = if (nearest) |best|
            variable.distanceFrom(offset) < best.distanceFrom(offset)
        else
            true;
        if (is_nearer) {
            nearest = variable;
        }
    }
    return nearest;
}

// ---- Globals ----

/// A global as LLVM describes it.
const Global = extern struct {
    address: usize,
    length: usize,
    /// Its length and the closed bytes behind it.
    length_with_room: usize,
    name: [*:0]const u8,
    module_name: [*:0]const u8,
    has_dynamic_init: usize,
    location: usize,
    odr_indicator: usize,
};

// lint:off module-var: the program's globals, given once by its constructor and read by a report
var globals: []const Global = &.{};

/// Closes the bytes behind each global. The program has one list of them, and `is_registered` beside it.
fn registerGlobals(
    is_registered: *usize,
    first: [*]const Global,
    end: [*]const Global,
) callconv(.c) void {
    if (is_registered.* != 0) {
        return;
    }
    is_registered.* = 1;
    globals = first[0 .. end - first];
    for (globals) |*global| {
        const room_begin: usize = std.mem.alignForward(usize, global.address + global.length, granule_bytes);
        const room_end: usize = global.address + global.length_with_room;
        const bytes_in_last: usize = global.length % granule_bytes;
        if (bytes_in_last != 0) {
            shadowOf(global.address + global.length).* = @intCast(bytes_in_last);
        }
        if (room_end > room_begin) {
            @memset(shadowRange(room_begin, room_end - room_begin), @backingInt(Closed.behind_global));
        }
    }
}

fn unregisterGlobals(
    _: *usize,
    _: [*]const Global,
    _: [*]const Global,
) callconv(.c) void {}

// ---- The start ----

/// Windows gives a program no memory on its first write: the shadow is asked for as the program runs into a part of it
/// that is not there, 64 KB each time.
fn commitShadow(info: *windows.EXCEPTION_POINTERS) callconv(.winapi) c_long {
    const continue_execution: c_long = -1;
    const step_bytes: usize = 1 << 16;
    const record: *windows.EXCEPTION_RECORD = info.ExceptionRecord;
    if (record.ExceptionCode != windows.EXCEPTION_ACCESS_VIOLATION) {
        return windows.EXCEPTION_CONTINUE_SEARCH;
    }
    const address: usize = record.ExceptionInformation[1];
    const is_shadow: bool = address -% windows_shadow_base < shadow_bytes;
    if (!is_shadow or !Memory.commit(alignBackward(usize, address, step_bytes), step_bytes)) {
        return windows.EXCEPTION_CONTINUE_SEARCH;
    }
    return continue_execution;
}

/// Sets the whole shadow up, before the program's first check. Its addresses take memory as they are written.
fn openShadow() callconv(.c) void {
    if (frames_base != 0) {
        return;
    }
    if (comptime is_windows) {
        windows_shadow_base = Memory.reserve(shadow_bytes) orelse @panic("no addresses left for the shadow");
        _ = windows.ntdll.RtlAddVectoredExceptionHandler(1, commitShadow);
    } else {
        const access: linux.PROT = .{ .READ = true, .WRITE = true };
        const flags: linux.MAP = .{
            .TYPE = .PRIVATE,
            .ANONYMOUS = true,
            .NORESERVE = true,
            .FIXED_NOREPLACE = true,
        };
        const base: usize = linux.mmap(@ptrFromInt(linux_shadow_base), shadow_bytes, access, flags, -1, 0);
        if (base != linux_shadow_base) {
            @panic("the shadow's addresses are taken");
        }
        _ = linux.madvise(@ptrFromInt(base), shadow_bytes, linux.MADV.DONTDUMP);
    }
    const frames: usize = Memory.reserve(class_count * class_bytes) orelse @panic("no addresses left for the frames");
    if (!Memory.commit(frames, class_count * class_bytes)) {
        @panic("no memory left for the frames");
    }
    frames_base = frames;
}

fn openShadowFirst(
    _: windows.PVOID,
    _: windows.DWORD,
    _: windows.PVOID,
) callconv(.winapi) void {
    openShadow();
}

/// Windows calls what stands in this section before the program's first line, where Linux's C library calls LLVM's own
/// `__asan_init`.
const open_shadow_first: windows.PIMAGE_TLS_CALLBACK = &openShadowFirst;

// ---- The report ----

const Access = enum { read, write };

/// Which variable of which function `place` belongs to.
fn describeVariable(report: *Report, place: usize, reason: Closed) void {
    const header: *const FrameHeader = frameAt(place) orelse {
        report.print("\n", .{});
        return;
    };
    const offset: usize = place - @intFromPtr(header);
    if (variableAt(header, offset)) |variable| {
        const is_inside: bool = variable.distanceFrom(offset) == 0;
        if (is_inside) {
            report.print(", byte {d} of", .{offset - variable.offset});
        } else if (offset < variable.offset) {
            report.print(", {d} bytes in front of", .{variable.offset - offset});
        } else {
            report.print(", byte {d} past the end of", .{offset + 1 - variable.offset - variable.length});
        }
        report.print(" a variable of {d} bytes", .{variable.length});
        // Its name and line, where the optimizer left them: `name:line`, either part of which may be missing.
        if (variable.name.len > 0) {
            report.print(", {s}", .{variable.name});
        }
    }
    report.print("\n\nthe variable is of the function\n", .{});
    // A trace steps back from a return address into the call before it: one byte into the function is its first line.
    var function_address: [1]usize = .{header.function + 1};
    const function: std.debug.StackTrace = .{ .return_addresses = &function_address, .skipped = .none };
    report.trace(&function);
    if (reason == .returned) {
        report.print("which has returned. The pointer was kept too long, or lies in a value that was copied.\n", .{});
    }
}

fn describeGlobal(report: *Report, place: usize) void {
    for (globals) |*global| {
        const is_behind: bool = place >= global.address + global.length and
            place < global.address + global.length_with_room;
        if (is_behind) {
            report.print(", byte {d} past the end of the {d} bytes of `{s}`\n", .{
                place + 1 - global.address - global.length,
                global.length,
                global.name,
            });
            return;
        }
    }
    report.print("\n", .{});
}

/// Prints what is known of an access that a check refused, and ends the program.
noinline fn reportAccess(
    address: usize,
    length: usize,
    access: Access,
    return_address: usize,
) noreturn {
    @branchHint(.cold);
    var place: usize = address;
    while (isByteOpen(place) and place + 1 < address + length) {
        place += 1;
    }
    // Eight bytes that are open in part do not say why the rest is closed; the next eight do.
    const own_shadow: u8 = shadowOf(place).*;
    const telling_shadow: u8 = if (own_shadow < granule_bytes) shadowOf(place + granule_bytes).* else own_shadow;
    const reason: Closed = @fromBackingInt(telling_shadow);

    var buffer: [512]u8 = undefined;
    var report: Report = .begin(&buffer, reason.headline());
    report.print("{d} bytes {s} at 0x{x}", .{
        length,
        @as([]const u8, if (access == .read) "read" else "written"),
        address,
    });
    switch (reason) {
        .returned, .out_of_scope, .before_variables, .between_variables, .behind_variables => {
            describeVariable(&report, place, reason);
        },
        .behind_global => describeGlobal(&report, place),
        _ => report.print("\n", .{}),
    }
    report.print("\nthe access, by thread {d}:\n", .{std.Thread.getCurrentId()});
    report.stack(.{ .first_address = return_address, .allow_unsafe_unwind = true });
    report.end();
}

// ---- What the program calls ----

/// The calls for an access of a length known as the program was compiled.
fn AccessOf(comptime access: Access, comptime length: usize) type {
    return struct {
        /// The compiled-in check found the access closed.
        fn report(address: usize) callconv(.c) noreturn {
            reportAccess(address, length, access, @returnAddress());
        }

        /// A function with very many accesses calls this for each instead of looking by itself.
        fn check(address: usize) callconv(.c) void {
            if (!isOpen(address, length)) {
                reportAccess(address, length, access, @returnAddress());
            }
        }
    };
}

/// The same for an access of any length.
fn AccessOfAny(comptime access: Access) type {
    return struct {
        fn report(address: usize, length: usize) callconv(.c) noreturn {
            reportAccess(address, length, access, @returnAddress());
        }

        fn check(address: usize, length: usize) callconv(.c) void {
            if (!isOpen(address, length)) {
                reportAccess(address, length, access, @returnAddress());
            }
        }
    };
}

fn copy(to: [*]u8, from: [*]const u8, length: usize) callconv(.c) [*]u8 {
    if (!isOpen(@intFromPtr(from), length)) {
        reportAccess(@intFromPtr(from), length, .read, @returnAddress());
    }
    if (!isOpen(@intFromPtr(to), length)) {
        reportAccess(@intFromPtr(to), length, .write, @returnAddress());
    }
    @memmove(to[0..length], from[0..length]);
    return to;
}

fn fill(to: [*]u8, value: c_int, length: usize) callconv(.c) [*]u8 {
    if (!isOpen(@intFromPtr(to), length)) {
        reportAccess(@intFromPtr(to), length, .write, @returnAddress());
    }
    @memset(to[0..length], @truncate(@as(c_uint, @bitCast(value))));
    return to;
}

/// Writes one value into a stretch of the shadow, given by its own address.
fn SetShadow(comptime value: u8) type {
    return struct {
        fn set(shadow: [*]u8, length: usize) callconv(.c) void {
            @memset(shadow[0..length], value);
        }
    };
}

/// A call that never returns leaves the functions it was made in without closing them. In a Zig program that is a
/// panic, after which none of them goes on, so there is nothing to tidy up.
fn leaveFunctions() callconv(.c) void {}
/// The name says which version of LLVM's checks the program has: linking fails when it is not the one this file is for.
fn isVersion8() callconv(.c) void {}
// lint:off module-var: LLVM's switch, which every function reads: whether its variables get a frame of `Frames`
var uses_frames: c_int = 1;

comptime {
    if (builtin.cpu.arch != .x86_64) {
        @compileError("the address checks are written for x86-64");
    }
    @export(&openShadow, .{ .name = "__asan_init" });
    @export(&isVersion8, .{ .name = "__asan_version_mismatch_check_v8" });
    @export(&uses_frames, .{ .name = "__asan_option_detect_stack_use_after_return" });
    @export(&leaveFunctions, .{ .name = "__asan_handle_no_return" });
    @export(&registerGlobals, .{ .name = "__asan_register_elf_globals" });
    @export(&unregisterGlobals, .{ .name = "__asan_unregister_elf_globals" });
    @export(&copy, .{ .name = "__asan_memcpy" });
    @export(&copy, .{ .name = "__asan_memmove" });
    @export(&fill, .{ .name = "__asan_memset" });
    if (is_windows) {
        @export(&windows_shadow_base, .{ .name = "__asan_shadow_memory_dynamic_address" });
        @export(&open_shadow_first, .{ .name = "zimr_open_shadow_first", .section = ".CRT$XLB" });
    }
    for (.{ Access.read, Access.write }, .{ "load", "store" }) |access, name| {
        for (.{ 1, 2, 4, 8, 16 }) |length| {
            const Calls: type = AccessOf(access, length);
            @export(&Calls.report, .{ .name = std.fmt.comptimePrint("__asan_report_{s}{d}", .{ name, length }) });
            @export(&Calls.check, .{ .name = std.fmt.comptimePrint("__asan_{s}{d}", .{ name, length }) });
        }
        const Calls: type = AccessOfAny(access);
        @export(&Calls.report, .{ .name = std.fmt.comptimePrint("__asan_report_{s}_n", .{name}) });
        @export(&Calls.check, .{ .name = std.fmt.comptimePrint("__asan_{s}N", .{name}) });
    }
    for (0..class_count) |class| {
        const Class: type = Frames(class);
        @export(&Class.take, .{ .name = std.fmt.comptimePrint("__asan_stack_malloc_{d}", .{class}) });
        @export(&Class.giveBack, .{ .name = std.fmt.comptimePrint("__asan_stack_free_{d}", .{class}) });
    }
    for (.{ 0, 1, 2, 3, 4, 5, 6, 7, 0xf1, 0xf2, 0xf3, 0xf5, 0xf8 }) |value| {
        @export(&SetShadow(value).set, .{ .name = std.fmt.comptimePrint("__asan_set_shadow_{x:0>2}", .{value}) });
    }
}
