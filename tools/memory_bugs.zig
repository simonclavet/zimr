//! tools/memory_bugs - THE CHECK OF WHAT FINDS BUGS: `memory-bugs`.
//!
//! It plants the bugs of `examples/planted_bugs/bugs.zig` and a few more kinds of the same (`extras`), each in a
//! process of its own, for a bug ends the program that has it. This file is built four times (`bug_builds` in
//! build.zig): as every debug build is, with the address checks, with the thread sanitizer, and as a ship. The debug
//! one runs all four.
//!
//!     zbuild memory-bugs                      all of them, in every build
//!     zbuild memory-bugs -- grown_list        that one alone, and its reports as a person reads them
//!     zbuild memory-bugs -- list              their names, and who finds them
//!
//! It passes when
//! - the wrong side of each bug stops, or is reported, in every build that can find it, with the words and the very
//!   line that its facts name;
//! - the same side ends well in ship, without a report, and says what its facts say;
//! - the right side is silent in every build. A check that cries at good code is a check turned off.

const builtin = @import("builtin");
const std = @import("std");
const z = @import("zimr");
const planted = @import("planted_bugs");
const build_options = @import("build_options");

const Io = std.Io;
const Allocator = std.mem.Allocator;
const ArenaAllocator = std.heap.ArenaAllocator;
const ArrayList = std.ArrayList;
const eql = std.mem.eql;
const startsWith = std.mem.startsWith;
const containsAtLeast = std.mem.containsAtLeast;
const allocPrint = std.fmt.allocPrint;
const doNotOptimizeAway = std.mem.doNotOptimizeAway;

pub const std_options: std.Options = z.std_options;
/// Where std hands a crash.
pub const debug = z.host.debug;

/// The builds a bug is tried in.
const Build = enum {
    debug,
    address,
    thread,
    ship,

    /// Whether this build stops at what `finder` finds. The build with the address checks is a debug build as well; it
    /// has no graphics, which would only be the debug build's once more. The one for threads is tried with those alone.
    fn hasFinder(build: Build, finder: planted.Finder) bool {
        return switch (finder) {
            .heap, .zig, .lock => build == .debug or build == .address,
            .address => build == .address,
            .thread => build == .thread,
            .vulkan => build == .debug,
            .nothing => false,
        };
    }

    /// Whether a side that nothing stops is tried in this build.
    fn isSilenceTried(build: Build, finder: planted.Finder) bool {
        return switch (build) {
            .debug, .ship => true,
            .address => finder != .vulkan,
            .thread => finder == .thread,
        };
    }
};

/// A kind of mistake that the example does not show, and that the same tools must find.
const Extra = struct {
    name: []const u8,
    plant: *const fn (Allocator) anyerror!void,
    found_by: planted.Finder = .heap,
    report: []const u8,
    /// Whether the report shows the wrong line: not where the bug is known only later.
    has_line: bool = true,
};

// ---- The other kinds ----

// lint:off module-var: what a planted bug reads ends up here, so that the optimizer keeps the reading
var sink: u32 = 0;

/// `number`, which the optimizer must read to know: it would leave out an access that it knows to be wrong.
fn unknown(number: usize) usize {
    var place: usize = number;
    const read: *volatile usize = &place;
    return read.*;
}

fn writeToALargeBlock(gpa: Allocator) !void {
    const numbers: []u32 = try gpa.alloc(u32, 1 << 18);
    gpa.free(numbers);
    numbers[unknown(3)] = 9; // the bug
}

fn readPastTheEnd(gpa: Allocator) !void {
    const numbers: []u32 = try gpa.alloc(u32, 8);
    defer gpa.free(numbers);
    @memset(numbers, 7);
    sink = numbers.ptr[unknown(8)]; // the bug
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

// lint:off module-var: the global whose end is read past
var table = [_]u32{ 1, 2, 3, 4, 5 };

fn pastAGlobal(_: Allocator) !void {
    const numbers: [*]const u32 = &table;
    sink = numbers[unknown(5)]; // the bug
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

const extras = [_]Extra{
    .{ .name = "write_to_a_large_block", .plant = writeToALargeBlock, .report = "MEMORY USED AFTER IT WAS FREED" },
    .{ .name = "read_past_the_end", .plant = readPastTheEnd, .report = "MEMORY USED PAST ITS END" },
    .{
        .name = "write_past_an_odd_end",
        .plant = writePastAnOddEnd,
        .report = "MEMORY WRITTEN PAST ITS END",
        .has_line = false,
    },
    .{
        .name = "write_before_the_start",
        .plant = writeBeforeTheStart,
        .report = "MEMORY WRITTEN IN FRONT OF ITS START",
        .has_line = false,
    },
    .{
        .name = "arena_that_was_copied",
        .plant = arenaThatWasCopied,
        .found_by = .address,
        .report = "MEMORY USED AFTER ITS FUNCTION RETURNED",
    },
    .{
        .name = "past_a_global",
        .plant = pastAGlobal,
        // On Windows the globals have no closed bytes behind them (`src/address_checks.zig`).
        .found_by = if (builtin.os.tag == .windows) .nothing else .address,
        .report = "MEMORY USED PAST THE END OF A GLOBAL",
    },
    .{ .name = "undefined_pointer", .plant = undefinedPointer, .report = "MEMORY USED BEFORE IT WAS GIVEN A VALUE" },
    .{ .name = "endless_recursion", .plant = endlessRecursion, .report = "THE STACK IS USED UP" },
};

const nothing_wrong: []const u8 = "nothing_wrong";

fn addOne(count: *u64) void {
    count.* += 1;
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
    var names: std.array_hash_map.Auto(u32, u64) = .empty;
    defer names.deinit(gpa);
    for (0..1000) |id| {
        try names.put(gpa, @intCast(id), id);
    }
    var arena: z.FrameArena = .init(gpa, 1 << 20, "a frame");
    defer arena.deinit();
    for (0..3) |frame| {
        const text: []const u8 = try allocPrint(arena.allocator(), "frame {d} of {d} names", .{ frame, names.count() });
        sink +%= @intCast(text.len);
        _ = arena.reset(.retain_capacity);
    }
    var count: u64 = 0;
    for (0..4) |_| {
        const turn: std.Thread = try .spawn(.{}, addOne, .{&count});
        turn.join();
    }
    sink +%= @truncate(count);
}

/// Plants one in this process, and returns what the process ends with.
fn plant(io: Io, name: []const u8, side: planted.Side) !u8 {
    if (eql(u8, name, nothing_wrong)) {
        try nothingWrong(z.host.heap);
        return @intFromBool(!z.host.isHeapEmpty());
    }
    for (extras) |extra| {
        if (eql(u8, name, extra.name)) {
            try extra.plant(z.host.heap);
            return @intFromBool(!z.host.isHeapEmpty());
        }
    }
    return planted.all.plant(build_options.has_graphics, io, name, side);
}

// ---- The check ----

/// What must come of a trial.
const Outcome = union(enum) {
    /// The program ends badly, its report has these words, and the wrong line where one is given.
    found: struct { words: []const u8, line: []const u8 = "" },
    /// It ends well and without a report. These are its words, where they are always the same.
    silent: ?[]const u8,
};

/// One side of one bug in one build: what was run, and what came of it.
const Trial = struct {
    name: []const u8,
    side: planted.Side,
    build: Build,
    program: []const u8,
    wanted: Outcome,
    /// The engine says which graphics card it uses; everything else says nothing unless something is wrong.
    has_engine_log: bool = false,
    /// What the program wrote, for the check to free.
    said: []const u8 = "",
    report: []const u8 = "",
    is_passed: bool = false,

    fn run(trial: *Trial, gpa: Allocator, io: Io) void {
        const result: std.process.RunResult = std.process.run(gpa, io, .{
            .argv = &.{ trial.program, "plant", trial.name, @tagName(trial.side) },
            .timeout = .{ .duration = .{ .raw = .fromSeconds(60), .clock = .awake } },
        }) catch |err| {
            trial.report = gpa.dupe(u8, @errorName(err)) catch "";
            return;
        };
        trial.said = result.stdout;
        trial.report = result.stderr;
        const is_good_end: bool = result.term.eql(.success);
        switch (trial.wanted) {
            .found => |wanted| {
                const has_words: bool = containsAtLeast(u8, trial.report, 1, wanted.words);
                const has_line: bool = wanted.line.len == 0 or containsAtLeast(u8, trial.report, 1, wanted.line);
                trial.is_passed = !is_good_end and has_words and has_line;
            },
            .silent => |words| {
                const is_quiet: bool = trial.report.len == 0 or trial.has_engine_log;
                const said: []const u8 = std.mem.trimEnd(u8, trial.said, "\n");
                trial.is_passed = is_good_end and is_quiet and eql(u8, words orelse said, said);
            },
        }
    }

    /// What was wanted of it, what it said, and its report.
    fn write(trial: *const Trial, out: *Io.Writer) !void {
        try out.print("---- {s}, {t} side, {t} build: {s}\n", .{
            trial.name,
            trial.side,
            trial.build,
            if (trial.is_passed) "as it should be" else "NOT AS IT SHOULD BE",
        });
        if (!trial.is_passed) {
            switch (trial.wanted) {
                .found => |wanted| try out.print("wanted: a report with \"{s}\" and \"{s}\"\n", .{
                    wanted.words,
                    wanted.line,
                }),
                .silent => |words| try out.print("wanted: no report, and \"{s}\"\n", .{words orelse "any words"}),
            }
        }
        try out.print("{s}{s}\n", .{ trial.said, trial.report });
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

/// Adds what is to be tried of the bugs in `build`. `wanted_name` keeps it to one of them.
fn addTrials(
    arena: Allocator,
    trials: *ArrayList(Trial),
    build: Build,
    program: []const u8,
    wanted_name: ?[]const u8,
) !void {
    const base: Trial = .{
        .name = nothing_wrong,
        .side = .right,
        .build = build,
        .program = program,
        .wanted = .{ .silent = null },
    };
    if (wanted_name == null) {
        try trials.append(arena, base);
    }
    for (extras) |extra| {
        const is_wanted: bool = if (wanted_name) |name| eql(u8, name, extra.name) else true;
        if (is_wanted and build.hasFinder(extra.found_by)) {
            var trial: Trial = base;
            trial.name = extra.name;
            trial.side = .wrong;
            trial.wanted = .{ .found = .{ .words = extra.report, .line = if (extra.has_line) "// the bug" else "" } };
            try trials.append(arena, trial);
        }
    }
    for (planted.all.names) |name| {
        const facts: planted.Facts = planted.all.factsOf(name).?;
        const is_wanted: bool = if (wanted_name) |wanted| eql(u8, name, wanted) else true;
        if (!is_wanted) {
            continue;
        }
        var trial: Trial = base;
        trial.name = name;
        trial.has_engine_log = facts.found_by == .vulkan;
        if (build.isSilenceTried(facts.found_by)) {
            trial.wanted = .{ .silent = facts.right };
            try trials.append(arena, trial);
        }
        trial.side = .wrong;
        const is_unseen: bool = build == .ship or facts.found_by == .nothing;
        if (build.hasFinder(facts.found_by)) {
            const bug_line: usize = planted.all.passageOf(name).bug_line;
            const line: []const u8 = if (facts.has_line) try allocPrint(arena, "bugs.zig:{d}:", .{bug_line}) else "";
            trial.wanted = .{ .found = .{ .words = facts.report, .line = line } };
            try trials.append(arena, trial);
        } else if (is_unseen and build.isSilenceTried(facts.found_by)) {
            const is_known: bool = build == .ship and !facts.is_ship_an_example;
            trial.wanted = .{ .silent = if (is_known) facts.ship else null };
            try trials.append(arena, trial);
        }
    }
}

/// Each bug, and who finds it.
fn writeList(out: *Io.Writer) !void {
    for (planted.all.names) |name| {
        try out.print("{s:<28}{t}\n", .{ name, planted.all.factsOf(name).?.found_by });
    }
    for (extras) |extra| {
        try out.print("{s:<28}{t}\n", .{ extra.name, extra.found_by });
    }
}

pub fn main(init: std.process.Init) !u8 {
    const arena: Allocator = init.arena.allocator();
    const args: []const [:0]const u8 = try init.minimal.args.toSlice(arena);
    if (args.len == 4 and eql(u8, args[1], "plant")) {
        return plant(init.io, args[2], std.meta.stringToEnum(planted.Side, args[3]) orelse .wrong);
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
        if (programs.get(build)) |program| {
            try addTrials(arena, &trials, build, program, wanted);
        }
    }
    defer for (trials.items) |trial| {
        init.gpa.free(trial.said);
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
    for (trials.items) |*trial| {
        if (!trial.is_passed or wanted != null) {
            try trial.write(out);
        }
        failed_count += @intFromBool(!trial.is_passed);
    }
    if (failed_count > 0) {
        try out.print("{d} of {d} trials did not end as they should\n", .{ failed_count, trials.items.len });
        return 1;
    }
    if (trials.items.len == 0) {
        try out.print("no bug is called {s}: `list` shows their names\n", .{wanted orelse "that"});
        return 1;
    }
    return 0;
}
