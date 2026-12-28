//! tools/memory_bugs - THE MEMORY BUGS, one planted of every kind, and the check that each is found: `memory-bugs`.
//!
//! This program is built three times: on the heap that checks (`src/checked_heap.zig`, every debug build's), with the
//! address checks beside it (`-Dsanitize=address`, `src/address_checks.zig`), and with the thread sanitizer
//! (`-Dsanitize=thread`). Each build plants the bugs it should find, one a process, for the first wrong access ends the
//! program. The check passes when the report names the right mistake, and the very line: the one marked `the bug`.
//!
//!     zig build memory-bugs                             every bug, in every build that should find it
//!     zig build memory-bugs -- pointer_into_grown_list  that one alone, and the reports as a person reads them
//!     zig build memory-bugs -- list                     their names, and which build finds which
//!
//! `nothing_wrong` plants none and must end without a word: a check that cries at good code is a check turned off.
//!
//! What none of them finds is at the end of the list: a value read before it was given one. Zig fills such memory with
//! 0xaa in a debug build, so a pointer read from it does stop the program (`undefined_pointer`), and a number reads as
//! an odd one. Valgrind finds those (`-Dheap=libc`, and `-Dcpu=x86_64_v2` where Valgrind lacks the newer instructions).

const builtin = @import("builtin");
const std = @import("std");
const checked_heap = @import("checked_heap");
const FrameArena = @import("frame_arena").FrameArena;

const Io = std.Io;
const Allocator = std.mem.Allocator;
const ArenaAllocator = std.heap.ArenaAllocator;
const ArrayList = std.ArrayList;
const eql = std.mem.eql;
const startsWith = std.mem.startsWith;
const containsAtLeast = std.mem.containsAtLeast;
const allocPrint = std.fmt.allocPrint;
const doNotOptimizeAway = std.mem.doNotOptimizeAway;
const AutoHashMapUnmanaged = std.AutoHashMapUnmanaged;

/// The thread sanitizer watches the C library's heap; the other two builds are on the one that checks.
const program_heap: Allocator = if (builtin.sanitize_thread) std.heap.c_allocator else checked_heap.allocator;

/// Where std hands a crash.
pub const debug = if (builtin.sanitize_thread) struct {} else struct {
    pub const handleSegfault = checked_heap.handleSegfault;
};

const Build = enum { heap, address, thread };

const Bug = struct {
    name: []const u8,
    plant: *const fn (Allocator) anyerror!void,
    /// What the report begins with, in the builds that see the bug.
    heap: ?[]const u8 = null,
    address: ?[]const u8 = null,
    thread: ?[]const u8 = null,
    /// Whether the report shows the wrong line: not where the bug is known only at the program's end, or has none.
    has_line: bool = true,

    /// What `build` must say of the bug; null when it cannot see it. The build with the address checks has the heap
    /// too.
    fn headline(bug: *const Bug, build: Build) ?[]const u8 {
        return switch (build) {
            .heap => bug.heap,
            .address => bug.address orelse bug.heap,
            .thread => bug.thread,
        };
    }
};

const used_after_free: []const u8 = "MEMORY USED AFTER IT WAS FREED";
const used_past_end: []const u8 = "MEMORY USED PAST ITS END";
const used_after_return: []const u8 = "MEMORY USED AFTER ITS FUNCTION RETURNED";

// ---- The bugs ----

// lint:off module-var: what a planted bug reads ends up here, so that the optimizer keeps the reading
var sink: u32 = 0;

/// `number`, which the optimizer must read to know: it would leave out an access that it knows to be wrong.
fn unknown(number: usize) usize {
    var place: usize = number;
    const read: *volatile usize = &place;
    return read.*;
}

fn readAfterFree(gpa: Allocator) !void {
    const numbers: []u32 = try gpa.alloc(u32, 8);
    @memset(numbers, 7);
    gpa.free(numbers);
    sink = numbers[unknown(3)]; // the bug
}

fn writeAfterFree(gpa: Allocator) !void {
    const numbers: []u32 = try gpa.alloc(u32, 1 << 18);
    gpa.free(numbers);
    numbers[unknown(3)] = 9; // the bug
}

fn freedTwice(gpa: Allocator) !void {
    const numbers: []u32 = try gpa.alloc(u32, 8);
    gpa.free(numbers);
    gpa.free(numbers); // the bug
}

const Row = struct { id: u32, weight: f32 };

/// The one a borrow checker is known for: the list moves as it grows, and the pointer stays.
fn pointerIntoGrownList(gpa: Allocator) !void {
    var rows: ArrayList(Row) = .empty;
    defer rows.deinit(gpa);
    try rows.append(gpa, .{ .id = 1, .weight = 0.5 });
    const first: *const Row = &rows.items[0];
    for (2..40) |id| {
        try rows.append(gpa, .{ .id = @intCast(id), .weight = 0.5 });
    }
    sink = first.id; // the bug
}

fn pointerIntoGrownMap(gpa: Allocator) !void {
    var rows: AutoHashMapUnmanaged(u32, Row) = .empty;
    defer rows.deinit(gpa);
    try rows.put(gpa, 1, .{ .id = 1, .weight = 0.5 });
    const first: *const Row = rows.getPtr(1).?;
    for (2..40) |id| {
        try rows.put(gpa, @intCast(id), .{ .id = @intCast(id), .weight = 0.5 });
    }
    sink = first.id; // the bug
}

/// The frame's arena hands its memory out again after the reset.
fn keptPastTheFrame(gpa: Allocator) !void {
    var arena: FrameArena = .init(gpa, 1 << 20, "a frame");
    defer arena.deinit();
    const label: []u32 = try arena.allocator().alloc(u32, 8);
    @memset(label, 7);
    _ = arena.reset(.retain_capacity);
    sink = label[unknown(3)]; // the bug
}

/// Lists its own `count`, which is gone once it returns, instead of the one the caller has.
noinline fn watch(watched: *ArrayList(*const u32), gpa: Allocator, count: u32) !void {
    const own_count: u32 = count + 1;
    try watched.append(gpa, &own_count);
}

fn pointerToOwnVariable(gpa: Allocator) !void {
    var watched: ArrayList(*const u32) = .empty;
    defer watched.deinit(gpa);
    try watch(&watched, gpa, 41);
    sink = watched.items[0].*; // the bug
}

const Holder = struct {
    values: [4]u32,
    view: []const u32,

    noinline fn init(value: u32) Holder {
        var holder: Holder = .{ .values = @splat(value), .view = &.{} };
        // lint:off returned-stack-reference: planted, and so found before the program is even built
        holder.view = &holder.values; // this function's `holder`, not the one its caller gets
        return holder;
    }
};

fn valueThatPointsIntoItself(_: Allocator) !void {
    const holder: Holder = .init(@intCast(unknown(7)));
    sink = holder.view[unknown(2)]; // the bug
}

/// An arena's allocator points at the arena, so the two can't be returned together: this one cost zimr two sessions.
const Workshop = struct {
    arena: ArenaAllocator,
    allocator: Allocator,

    noinline fn init(gpa: Allocator) Workshop {
        var workshop: Workshop = .{ .arena = ArenaAllocator.init(gpa), .allocator = undefined };
        // lint:off returned-stack-reference: planted, and so found before the program is even built
        workshop.allocator = workshop.arena.allocator();
        return workshop;
    }
};

fn arenaThatWasCopied(gpa: Allocator) !void {
    var workshop: Workshop = .init(gpa);
    defer workshop.arena.deinit();
    const numbers: []u32 = try workshop.allocator.alloc(u32, 8); // the bug
    sink = numbers[unknown(0)];
}

fn readPastTheEnd(gpa: Allocator) !void {
    const numbers: []u32 = try gpa.alloc(u32, 8);
    defer gpa.free(numbers);
    @memset(numbers, 7);
    sink = numbers.ptr[unknown(8)]; // the bug
}

fn writePastTheEnd(gpa: Allocator) !void {
    const numbers: []u32 = try gpa.alloc(u32, 8);
    defer gpa.free(numbers);
    numbers.ptr[unknown(8)] = 42; // the bug
}

/// Three bytes that the block's alignment leaves between its end and the closed page.
fn writePastAnOddEnd(gpa: Allocator) !void {
    const bytes: []align(16) u8 = try gpa.alignedAlloc(u8, .@"16", 29);
    bytes.ptr[unknown(30)] = 42;
    gpa.free(bytes);
}

fn writeBeforeTheStart(gpa: Allocator) !void {
    const numbers: []u32 = try gpa.alloc(u32, 8);
    (numbers.ptr - unknown(1))[0] = 42;
    gpa.free(numbers);
}

fn pastAVariable(_: Allocator) !void {
    var numbers: [6]u32 = @splat(7);
    doNotOptimizeAway(&numbers);
    const all: [*]const u32 = &numbers;
    sink = all[unknown(6)]; // the bug
}

// lint:off module-var: the global whose end is read past
var table = [_]u32{ 1, 2, 3, 4, 5 };

fn pastAGlobal(_: Allocator) !void {
    const all: [*]const u32 = &table;
    sink = all[unknown(5)]; // the bug
}

fn freeTheMiddle(gpa: Allocator) !void {
    const numbers: []u32 = try gpa.alloc(u32, 8);
    gpa.free(numbers[unknown(2)..]); // the bug
}

fn freeAPart(gpa: Allocator) !void {
    const numbers: []u32 = try gpa.alloc(u32, 8);
    gpa.free(numbers[0..unknown(6)]); // the bug
}

fn neverFreed(gpa: Allocator) !void {
    const numbers: []u32 = try gpa.alloc(u32, 8); // the bug
    sink = numbers[0];
}

const Node = struct { next: *Node, value: u32 };

fn undefinedPointer(gpa: Allocator) !void {
    const node: *Node = try gpa.create(Node);
    defer gpa.destroy(node);
    node.* = .{ .next = undefined, .value = 3 };
    sink = node.next.value; // the bug
}

noinline fn deeper(depth: usize) usize {
    var room: [4096]u8 = undefined;
    room[depth % room.len] = 1;
    doNotOptimizeAway(&room);
    if (depth == unknown(1 << 40)) {
        return 0;
    }
    return deeper(depth + 1) + room[depth % room.len]; // the bug
}

fn endlessRecursion(_: Allocator) !void {
    sink = @truncate(deeper(0));
}

const Tally = struct {
    count: u64 = 0,

    fn add(tally: *Tally) void {
        for (0..10_000) |_| {
            tally.count += 1;
        }
    }
};

fn twoThreadsOneNumber(gpa: Allocator) !void {
    const tally: *Tally = try gpa.create(Tally);
    defer gpa.destroy(tally);
    tally.* = .{};
    const first: std.Thread = try .spawn(.{}, Tally.add, .{tally});
    const second: std.Thread = try .spawn(.{}, Tally.add, .{tally});
    first.join();
    second.join();
    sink = @truncate(tally.count);
}

fn undefinedNumber(gpa: Allocator) !void {
    const numbers: []u32 = try gpa.alloc(u32, 8);
    defer gpa.free(numbers);
    if (numbers[unknown(1)] > 1000) {
        sink = 1;
    }
}

/// What the tools must leave alone: memory used up to its very ends, lists and maps that grow, a frame's arena, a
/// pointer to a variable that is still there, threads that take turns.
fn nothingWrong(gpa: Allocator) !void {
    for ([_]usize{ 1, 7, 29, 4096, 70_000 }) |length| {
        const bytes: []align(16) u8 = try gpa.alignedAlloc(u8, .@"16", length);
        defer gpa.free(bytes);
        @memset(bytes, 1);
        sink +%= bytes[0] + bytes[length - 1];
    }
    var rows: std.array_hash_map.Auto(u32, Row) = .empty;
    defer rows.deinit(gpa);
    for (0..1000) |id| {
        try rows.put(gpa, @intCast(id), .{ .id = @intCast(id), .weight = 0.5 });
    }
    var arena: FrameArena = .init(gpa, 1 << 20, "a frame");
    defer arena.deinit();
    for (0..3) |frame| {
        const text: []const u8 = try allocPrint(arena.allocator(), "frame {d} of {d} rows", .{ frame, rows.count() });
        sink +%= @intCast(text.len);
        _ = arena.reset(.retain_capacity);
    }
    var tally: Tally = .{};
    for (0..4) |_| {
        const turn: std.Thread = try .spawn(.{}, Tally.add, .{&tally});
        turn.join();
    }
    sink +%= @truncate(tally.count);
}

// ---- What each is called, and what finds it ----

const bugs = [_]Bug{
    // A pointer kept too long: what Rust's borrow checker refuses to compile.
    .{ .name = "read_after_free", .plant = readAfterFree, .heap = used_after_free },
    .{ .name = "write_after_free", .plant = writeAfterFree, .heap = used_after_free },
    .{ .name = "freed_twice", .plant = freedTwice, .heap = used_after_free },
    .{ .name = "pointer_into_grown_list", .plant = pointerIntoGrownList, .heap = used_after_free },
    .{ .name = "pointer_into_grown_map", .plant = pointerIntoGrownMap, .heap = used_after_free },
    .{ .name = "kept_past_the_frame", .plant = keptPastTheFrame, .heap = used_after_free },
    .{
        .name = "pointer_to_own_variable",
        .plant = pointerToOwnVariable,
        .address = used_after_return,
    },
    .{
        .name = "value_that_points_into_itself",
        .plant = valueThatPointsIntoItself,
        .address = used_after_return,
    },
    .{ .name = "arena_that_was_copied", .plant = arenaThatWasCopied, .address = used_after_return },
    // Past an end: what a slice's own check cannot see, because the length is wrong or gone.
    .{ .name = "read_past_the_end", .plant = readPastTheEnd, .heap = used_past_end },
    .{ .name = "write_past_the_end", .plant = writePastTheEnd, .heap = used_past_end },
    .{
        .name = "write_past_an_odd_end",
        .plant = writePastAnOddEnd,
        .heap = "MEMORY WRITTEN PAST ITS END",
        .has_line = false,
    },
    .{
        .name = "write_before_the_start",
        .plant = writeBeforeTheStart,
        .heap = "MEMORY WRITTEN IN FRONT OF ITS START",
        .has_line = false,
    },
    .{ .name = "past_a_variable", .plant = pastAVariable, .address = "MEMORY USED BESIDE A VARIABLE" },
    .{
        .name = "past_a_global",
        .plant = pastAGlobal,
        // On Windows the globals have no closed bytes behind them (`src/address_checks.zig`).
        .address = if (builtin.os.tag == .windows) null else "MEMORY USED PAST THE END OF A GLOBAL",
    },
    // Freed wrongly, or never.
    .{
        .name = "free_the_middle",
        .plant = freeTheMiddle,
        .heap = "MEMORY FREED BY A POINTER INTO THE MIDDLE OF A BLOCK",
    },
    .{ .name = "free_a_part", .plant = freeAPart, .heap = "MEMORY FREED WITH ANOTHER LENGTH THAN IT WAS MADE WITH" },
    .{ .name = "never_freed", .plant = neverFreed, .heap = "MEMORY NEVER FREED: 1 block, 32 bytes, made at 1 place" },
    // The rest.
    .{ .name = "undefined_pointer", .plant = undefinedPointer, .heap = "MEMORY USED BEFORE IT WAS GIVEN A VALUE" },
    .{ .name = "endless_recursion", .plant = endlessRecursion, .heap = "THE STACK IS USED UP" },
    .{
        .name = "two_threads_one_number",
        .plant = twoThreadsOneNumber,
        .thread = "WARNING: ThreadSanitizer: data race",
        .has_line = false,
    },
    .{ .name = "undefined_number", .plant = undefinedNumber },
};

/// Plants the bug `name` in this process. Reaching the end says that nothing stopped it.
fn plant(name: []const u8) !u8 {
    if (eql(u8, name, "nothing_wrong")) {
        try nothingWrong(program_heap);
    }
    for (bugs) |bug| {
        if (eql(u8, name, bug.name)) {
            try bug.plant(program_heap);
        }
    }
    const has_leak: bool = !builtin.sanitize_thread and checked_heap.logLeaks() != 0;
    return if (has_leak) 1 else 0;
}

// ---- The check ----

/// One bug in one build: what was run, and what came of it.
const Trial = struct {
    name: []const u8,
    build: Build,
    program: []const u8,
    /// What the report must begin with; null when the program must end without one.
    headline: ?[]const u8,
    has_line: bool = false,
    /// What the program wrote, for the check to free.
    report: []const u8 = "",
    is_passed: bool = false,

    fn run(trial: *Trial, gpa: Allocator, io: Io) void {
        const result: std.process.RunResult = std.process.run(gpa, io, .{
            .argv = &.{ trial.program, "plant", trial.name },
        }) catch |err| {
            trial.report = gpa.dupe(u8, @errorName(err)) catch "";
            return;
        };
        gpa.free(result.stdout);
        trial.report = result.stderr;
        const is_clean_end: bool = result.term.eql(.success);
        const headline: []const u8 = trial.headline orelse {
            trial.is_passed = is_clean_end and result.stderr.len == 0;
            return;
        };
        const names_line: bool = !trial.has_line or containsAtLeast(u8, result.stderr, 1, "// the bug");
        trial.is_passed = !is_clean_end and containsAtLeast(u8, result.stderr, 1, headline) and names_line;
    }
};

/// The trials that are left, taken one by one by a few threads.
const Queue = struct {
    trials: []Trial,
    next: std.atomic.Value(usize) = .init(0),
    gpa: Allocator,
    io: Io,

    fn work(queue: *Queue) void {
        while (true) {
            const index: usize = queue.next.fetchAdd(1, .monotonic);
            if (index >= queue.trials.len) {
                return;
            }
            queue.trials[index].run(queue.gpa, queue.io);
        }
    }
};

/// Each bug, and what finds it.
fn writeList(out: *Io.Writer) !void {
    try out.print("{s:<32}{s:<8}{s:<10}{s}\n", .{ "", "heap", "address", "thread" });
    for (&bugs) |*bug| {
        try out.print("{s:<32}{s:<8}{s:<10}{s}\n", .{
            bug.name,
            if (bug.heap != null) "found" else "-",
            if (bug.address != null or bug.heap != null) "found" else "-",
            if (bug.thread != null) "found" else "-",
        });
    }
}

pub fn main(init: std.process.Init) !u8 {
    const arena: Allocator = init.arena.allocator();
    const args: []const [:0]const u8 = try init.minimal.args.toSlice(arena);
    if (args.len == 3 and eql(u8, args[1], "plant")) {
        return plant(args[2]);
    }

    var programs: std.EnumArray(Build, ?[]const u8) = .initFill(null);
    var wanted: ?[]const u8 = null;
    for (args[1..]) |arg| {
        const is_program: bool = for (std.enums.values(Build)) |build| {
            const prefix: []const u8 = try allocPrint(arena, "--{t}=", .{build});
            if (startsWith(u8, arg, prefix)) {
                programs.set(build, arg[prefix.len..]);
                break true;
            }
        } else false;
        if (!is_program) {
            wanted = arg;
        }
    }

    var stdout_buffer: [4096]u8 = undefined;
    var stdout: Io.File.Writer = Io.File.stdout().writerStreaming(init.io, &stdout_buffer);
    const out: *Io.Writer = &stdout.interface;
    defer out.flush() catch {}; // lint:off catch-suppression: nobody is left to tell
    if (wanted) |name| {
        if (eql(u8, name, "list")) {
            try writeList(out);
            return 0;
        }
    }

    var trials: ArrayList(Trial) = .empty;
    for (std.enums.values(Build)) |build| {
        const program: []const u8 = programs.get(build) orelse continue;
        try trials.append(arena, .{ .name = "nothing_wrong", .build = build, .program = program, .headline = null });
        for (&bugs) |*bug| {
            const is_wanted: bool = if (wanted) |name| eql(u8, name, bug.name) else true;
            const headline: []const u8 = bug.headline(build) orelse continue;
            if (is_wanted) {
                try trials.append(arena, .{
                    .name = bug.name,
                    .build = build,
                    .program = program,
                    .headline = headline,
                    .has_line = bug.has_line,
                });
            }
        }
    }
    defer for (trials.items) |trial| {
        init.gpa.free(trial.report);
    };
    var queue: Queue = .{ .trials = trials.items, .gpa = init.gpa, .io = init.io };
    var workers: [4]std.Thread = undefined;
    for (&workers) |*worker| {
        worker.* = try std.Thread.spawn(.{}, Queue.work, .{&queue});
    }
    for (workers) |worker| {
        worker.join();
    }

    var failed_count: usize = 0;
    for (trials.items) |trial| {
        const is_shown: bool = !trial.is_passed or (wanted != null and trial.headline != null);
        if (is_shown) {
            try out.print("---- {s}, by {t}: {s}\n{s}\n", .{
                trial.name,
                trial.build,
                if (trial.is_passed) "found" else "NOT AS IT SHOULD BE",
                trial.report,
            });
        }
        failed_count += @intFromBool(!trial.is_passed);
    }
    if (failed_count > 0) {
        try out.print("{d} of {d} planted bugs were not reported as they should be\n", .{
            failed_count,
            trials.items.len,
        });
        return 1;
    }
    return 0;
}
