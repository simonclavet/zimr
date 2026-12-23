//! tools/test_times - THE FAST TIER's TESTS AND THEIR TIMES, gathered into one table: `zig build test-times`
//! (build.zig's fast tier; src/notes/test_build_everything_plan.md, section 9).
//!
//! Every fast root's run writes its shard's tests and the nanoseconds each took into a file the build keeps with the
//! run (`src/test_runner.zig`, `--timing-out=`). This reads them all and prints each root - its tests, its shards, the
//! time of all its tests, its longest shard - longest first; then every test over the quick tier's budget, slowest
//! first, with its root and its shard. A run the build found in its cache keeps the file of the run that made it, so
//! after a `test-fast` the table costs the reading alone; a table read after changes says the times of each root's
//! last run.
//!
//!     test_times --budget-ms=<milliseconds> <root> <times file> [<root> <times file> ...]
//!
//! A times file: a first line `<shard> <shards> <tests>`, then a line a test - its nanoseconds, a tab, its name.
const std = @import("std");

const Io = std.Io;
const Allocator = std.mem.Allocator;
const ArrayList = std.ArrayList;
const eql = std.mem.eql;
const startsWith = std.mem.startsWith;
const parseInt = std.fmt.parseInt;
const sortSlice = std.mem.sort;
const splitScalar = std.mem.splitScalar;
const tokenizeScalar = std.mem.tokenizeScalar;
const indexOfScalar = std.mem.indexOfScalar;
const allocPrint = std.fmt.allocPrint;

/// What the table is asked for: the quick tier's budget a test (`--budget-ms=`), and how many of the tests over it
/// are listed one by one - the rest counted with them.
const TableShape = struct {
    budget_ns: u64,
    listed_tests: usize = 60,
};

/// One test, as a times file gives it: the root and the shard that ran it, its name, how long it took.
const TestTime = struct {
    root: []const u8,
    shard: []const u8,
    name: []const u8,
    nanoseconds: u64,

    /// The slower of two tests first.
    fn isSlower(_: void, test_time: TestTime, other: TestTime) bool {
        return test_time.nanoseconds > other.nanoseconds;
    }
};

/// One root's runs gathered: its tests, its shards, all its tests' time and its longest shard's.
const RootTimes = struct {
    root: []const u8,
    tests: usize = 0,
    shards: usize = 0,
    total_ns: u64 = 0,
    longest_shard_ns: u64 = 0,

    /// The root whose tests took longer in all first.
    fn isLonger(_: void, root_times: RootTimes, other: RootTimes) bool {
        return root_times.total_ns > other.total_ns;
    }
};

/// Seconds from nanoseconds, for printing.
fn seconds(nanoseconds: u64) f64 {
    const nanoseconds_float: f64 = @floatFromInt(nanoseconds);
    return nanoseconds_float / std.time.ns_per_s;
}

/// The times file of one of `root`'s runs, `text`, read: its tests appended to `tests` and its shard counted into the
/// root's line of `roots`, made if it is the root's first. Its strings are `text`'s, so `text` outlives them.
fn readTimes(
    arena: Allocator,
    root: []const u8,
    text: []const u8,
    tests: *ArrayList(TestTime),
    roots: *ArrayList(RootTimes),
) !void {
    var lines = splitScalar(u8, text, '\n');
    const header: []const u8 = lines.next() orelse return error.EmptyTimesFile;
    var header_fields = tokenizeScalar(u8, header, ' ');
    const shard_index_text: []const u8 = header_fields.next() orelse return error.BadTimesHeader;
    const shard_count_text: []const u8 = header_fields.next() orelse return error.BadTimesHeader;
    const shard_count: u32 = try parseInt(u32, shard_count_text, 10);
    const shard: []const u8 = if (shard_count > 1)
        try allocPrint(arena, "{s}/{s}", .{ shard_index_text, shard_count_text })
    else
        "";
    // The root's line, found or made.
    const root_times: *RootTimes = for (roots.items) |*made| {
        if (eql(u8, made.root, root)) {
            break made;
        }
    } else made: {
        try roots.append(arena, .{ .root = root });
        break :made &roots.items[roots.items.len - 1];
    };
    var shard_ns: u64 = 0;
    while (lines.next()) |line| {
        if (line.len == 0) {
            continue;
        }
        const tab: usize = indexOfScalar(u8, line, '\t') orelse return error.BadTimesLine;
        const nanoseconds: u64 = try parseInt(u64, line[0..tab], 10);
        const name: []const u8 = line[tab + 1 ..];
        try tests.append(arena, .{ .root = root, .shard = shard, .name = name, .nanoseconds = nanoseconds });
        root_times.tests += 1;
        shard_ns += nanoseconds;
    }
    root_times.shards += 1;
    root_times.total_ns += shard_ns;
    root_times.longest_shard_ns = @max(root_times.longest_shard_ns, shard_ns);
}

/// The table: every root, longest first, and their sum; then the tests over the budget, slowest first.
fn writeTable(
    out: *Io.Writer,
    roots: []const RootTimes,
    tests: []const TestTime,
    shape: TableShape,
) !void {
    try out.writeAll("The fast tier's tests, as each root's last run took them (zig build test-times)\n\n");
    try out.print("{s:<40} {s:>6} {s:>7} {s:>15} {s:>15}\n", .{
        "root",
        "tests",
        "shards",
        "all its tests",
        "longest shard",
    });
    var all_tests: usize = 0;
    var all_shards: usize = 0;
    var all_ns: u64 = 0;
    for (roots) |root_times| {
        try out.print("{s:<40} {d:>6} {d:>7} {d:>13.1} s {d:>13.1} s\n", .{
            root_times.root,
            root_times.tests,
            root_times.shards,
            seconds(root_times.total_ns),
            seconds(root_times.longest_shard_ns),
        });
        all_tests += root_times.tests;
        all_shards += root_times.shards;
        all_ns += root_times.total_ns;
    }
    try out.print("{s:<40} {d:>6} {d:>7} {d:>13.1} s\n\n", .{ "every root", all_tests, all_shards, seconds(all_ns) });
    // The tests over the budget: `tests` is sorted slowest first, so they lead it.
    var over_count: usize = 0;
    var over_ns: u64 = 0;
    for (tests) |test_time| {
        if (test_time.nanoseconds <= shape.budget_ns) {
            break;
        }
        over_count += 1;
        over_ns += test_time.nanoseconds;
    }
    if (over_count == 0) {
        try out.print("No test over the quick tier's budget of {d:.2} s.\n", .{seconds(shape.budget_ns)});
        return;
    }
    const listed_count: usize = @min(over_count, shape.listed_tests);
    try out.print("Over the quick tier's budget of {d:.2} s: {d} of {d} tests, {d:.1} s between them; the slowest " ++
        "{d}:\n", .{ seconds(shape.budget_ns), over_count, all_tests, seconds(over_ns), listed_count });
    for (tests[0..listed_count]) |test_time| {
        const shard_gap: []const u8 = if (test_time.shard.len > 0) " " else "";
        try out.print("{d:>9.2} s  {s}{s}{s}  {s}\n", .{
            seconds(test_time.nanoseconds),
            test_time.root,
            shard_gap,
            test_time.shard,
            test_time.name,
        });
    }
}

pub fn main(init: std.process.Init) !void {
    const io: Io = init.io;
    const arena: Allocator = init.arena.allocator();
    const arguments: []const [:0]const u8 = try init.minimal.args.toSlice(arena);
    // The budget first, then the roots and their files in pairs.
    const budget_prefix: []const u8 = "--budget-ms=";
    const has_budget: bool = arguments.len >= 2 and startsWith(u8, arguments[1], budget_prefix);
    if (!has_budget) {
        return error.WantsBudgetFirst;
    }
    const budget_ms: u64 = try parseInt(u64, arguments[1][budget_prefix.len..], 10);
    const shape: TableShape = .{ .budget_ns = budget_ms * std.time.ns_per_ms };
    const pairs: []const [:0]const u8 = arguments[2..];
    if (pairs.len % 2 != 0) {
        return error.WantsRootAndFilePairs;
    }
    var tests: ArrayList(TestTime) = .empty;
    var roots: ArrayList(RootTimes) = .empty;
    const cwd: Io.Dir = .cwd();
    var pair: usize = 0;
    while (pair < pairs.len) : (pair += 2) {
        const root: []const u8 = pairs[pair];
        const path: []const u8 = pairs[pair + 1];
        const text: []const u8 = try cwd.readFileAlloc(io, path, arena, .unlimited);
        try readTimes(arena, root, text, &tests, &roots);
    }
    sortSlice(RootTimes, roots.items, {}, RootTimes.isLonger);
    sortSlice(TestTime, tests.items, {}, TestTime.isSlower);
    var out_buffer: [4096]u8 = undefined;
    var out_writer: Io.File.Writer = Io.File.stdout().writerStreaming(io, &out_buffer);
    const out: *Io.Writer = &out_writer.interface;
    try writeTable(out, roots.items, tests.items, shape);
    try out.flush();
}
