//! examples/motion_matching/kernels_tests.zig - the page's job against the page's own reading, bit for bit
//! (`zbuild test-motion-matching-job`): MM2v's test, a take prepared in a job equals one prepared inline. Built from
//! the modules the kernel wasm is built from (build.zig's `JobKernelModules`), so the job is checked as a worker runs
//! it; natively, as here, `jobs` runs it on a thread of its own. The tests of the page's own rules for the hands
//! (`steering.zig`) run with it.

const std = @import("std");
const Io = std.Io;
const z = @import("zimr");
const zm = @import("zm");
const assets = @import("assets");
const kernels = @import("kernels.zig");

const jobs = z.jobs;
const mm = z.motion_matching;
const Allocator = std.mem.Allocator;
const Writer = Io.Writer;
const Vec = zm.Vec;
const length3 = zm.length3;
const eql = std.mem.eql;
const sliceAsBytes = std.mem.sliceAsBytes;
const yield = std.Thread.yield;
const testing_allocator = std.testing.allocator;
const expect = std.testing.expect;
const expectEqual = std.testing.expectEqual;
const expectError = std.testing.expectError;
const expectApproxEqAbs = std.testing.expectApproxEqAbs;

/// The result of a job once it has landed - on a thread here, waited for with yields - or its failure.
fn landedBytes(job: *jobs.Job) ![]const u8 {
    var tries: u64 = 0;
    while (tries < 1_000_000_000) : (tries += 1) {
        if (try job.poll()) |bytes| {
            return bytes;
        }
        // lint:off catch-suppression: a yield that fails only spins the loop once more
        yield() catch {};
    }
    return error.JobNeverLanded;
}

/// The page's own reading of `bytes`, made inline, as bytes (`mm.writeDropReading`): what the job must hand back. Its
/// choices are written out here, not taken from `DropHeader.choices`, which the job uses: a choice lost there shows.
fn inlineReadingBytes(
    gpa: Allocator,
    bytes: []const u8,
    header: kernels.DropHeader,
) ![]u8 {
    var reading: mm.DropReading = try mm.readDrop(gpa, bytes, .{
        .units = header.units,
        .up = header.up,
        .preparation = .{ .anchor = .steady(header.aim_from), .aim_from = header.aim_from },
    });
    defer reading.deinit(gpa);
    var allocating: Writer.Allocating = .init(gpa);
    errdefer allocating.deinit();
    try mm.writeDropReading(reading, &allocating.writer);
    return allocating.toOwnedSlice();
}

/// `bytes` read in a job with `header`, then inline, expected the same to the byte; the job's reading, read back,
/// is the caller's (`mm.DropReading.deinit`).
fn expectJobReadsAsInline(
    gpa: Allocator,
    bytes: []const u8,
    header: kernels.DropHeader,
) !mm.DropReading {
    var job: jobs.Job = try kernels.registry.submit(gpa, kernels.readDropJob, header, bytes);
    defer job.deinit();
    const job_bytes: []const u8 = try landedBytes(&job);
    const inline_bytes: []u8 = try inlineReadingBytes(gpa, bytes, header);
    defer gpa.free(inline_bytes);
    try expectEqual(inline_bytes.len, job_bytes.len);
    try expect(eql(u8, inline_bytes, job_bytes));
    return mm.readDropReading(gpa, job_bytes);
}

test "motion_matching job: the walk read and prepared in a job is the walk read inline, bit for bit" {
    const gpa: Allocator = testing_allocator;
    // LAFAN1's walk on Geno, baked by the asset pipeline (row `walk`): a drop like any other.
    const header: kernels.DropHeader = .{ .units = .auto, .up = .auto, .aim_from = .hips };
    var reading: mm.DropReading = try expectJobReadsAsInline(gpa, assets.walk.bytes(), header);
    defer reading.deinit(gpa);
    try expectEqual(@as(usize, 1200), reading.character.prepared.frame_count);
    try expectEqual(@as(usize, 1200), reading.character.roled.take.frame_count);
}

test "motion_matching job: the unit asked of the job is the unit it reads in" {
    const gpa: Allocator = testing_allocator;
    const header: kernels.DropHeader = .{ .units = .centimetres, .up = .auto, .aim_from = .hips };
    var reading: mm.DropReading = try expectJobReadsAsInline(gpa, assets.walk.bytes(), header);
    defer reading.deinit(gpa);
    try expectEqual(@as(f32, 100), reading.character.units_per_metre);
}

test "motion_matching job: the aim asked of the job is the aim it prepares: the hips', or from the head to the hand" {
    const gpa: Allocator = testing_allocator;
    var first_aims: [2]Vec = undefined;
    for ([_]mm.AimSource{ .hips, .head_to_right_hand }, &first_aims) |aim_from, *first_aim| {
        const header: kernels.DropHeader = .{ .units = .auto, .up = .auto, .aim_from = aim_from };
        var reading: mm.DropReading = try expectJobReadsAsInline(gpa, assets.walk.bytes(), header);
        defer reading.deinit(gpa);
        const preparation: mm.TakePreparation = reading.character.prepared.preparation;
        try expectEqual(aim_from, preparation.aim_from);
        // the anchor turns halfway toward the hand only where the aim is the hand's (F21)
        const share_toward_the_hand: f32 = if (aim_from == .hips) 0 else 0.5;
        try expectEqual(share_toward_the_hand, preparation.anchor.facing_share);
        first_aim.* = reading.character.prepared.motion.aim_directions[0];
    }
    try expect(length3(first_aims[0] - first_aims[1]) > 0.1);
}

test "motion_matching job: the search tree built in a job is the database's own, bit for bit, and a page can use it" {
    const gpa: Allocator = testing_allocator;
    var reading: mm.DropReading = try mm.readDrop(gpa, assets.walk.bytes(), .{});
    defer reading.character.roled.deinit(gpa);
    var database: mm.Database = .{ .features = .{} };
    defer database.deinit(gpa);
    database.addTake(gpa, reading.character.prepared) catch |err| {
        reading.character.prepared.deinit(gpa);
        return err;
    };
    var allocating: Writer.Allocating = .init(gpa);
    defer allocating.deinit();
    try mm.writeSearchTree(database.tables[0].tree.?, &allocating.writer);
    const header: kernels.TreeHeader = .{ .row_width = @intCast(database.features.rowWidth()) };
    const row_bytes: []const u8 = sliceAsBytes(database.tables[0].rows);
    var job: jobs.Job = try kernels.registry.submit(gpa, kernels.buildTreeJob, header, row_bytes);
    defer job.deinit();
    const tree_bytes: []const u8 = try landedBytes(&job);
    try expect(eql(u8, allocating.written(), tree_bytes));
    // the page's step after it: read back, and taken by the database whose rows it is of
    var tree: mm.SearchTree = try mm.readSearchTree(gpa, tree_bytes);
    var is_the_databases: bool = false;
    defer {
        if (!is_the_databases) {
            tree.deinit(gpa);
        }
    }
    is_the_databases = database.tables[0].installTree(gpa, tree, database.tables[0].version);
    try expect(is_the_databases);
    // rows that are not whole numbers, and numbers that are not whole rows
    for ([_]usize{ 7, 4 }) |cut| {
        var bad_job: jobs.Job = try kernels.registry.submit(gpa, kernels.buildTreeJob, header, row_bytes[0..cut]);
        defer bad_job.deinit();
        try expectError(error.KernelFailed, landedBytes(&bad_job));
    }
}

test "motion_matching job: a file that is no capture comes back refused, with the reader's reason" {
    const gpa: Allocator = testing_allocator;
    const header: kernels.DropHeader = .{ .units = .auto, .up = .auto, .aim_from = .hips };
    var reading: mm.DropReading = try expectJobReadsAsInline(gpa, "not a capture at all", header);
    defer reading.deinit(gpa);
    try expect(reading.unreadable.errorName().len > 0);
}

/// One of the page's starter takes, with the frames that `assets/mocap/lafan1/starter/README.md` gives it.
const ExpectedStarter = struct {
    bytes: []const u8,
    frame_count: usize,
};

test "motion_matching page: its starter takes are characters of one skeleton and one unit, moving from first to last" {
    const gpa: Allocator = testing_allocator;
    const expected_starters = [_]ExpectedStarter{
        .{ .bytes = assets.starter_walk_from_3s.bytes(), .frame_count = 900 },
        .{ .bytes = assets.starter_walk_from_45s.bytes(), .frame_count = 2700 },
        .{ .bytes = assets.starter_run_from_15s.bytes(), .frame_count = 900 },
        .{ .bytes = assets.starter_run_from_120s.bytes(), .frame_count = 900 },
    };
    const header: kernels.DropHeader = .{ .units = .auto, .up = .auto, .aim_from = .hips };
    const choices: mm.DropChoices = header.choices();
    var database: mm.Database = .{ .features = .{} };
    defer database.deinit(gpa);
    for (expected_starters) |expected| {
        var reading: mm.DropReading = try mm.readDrop(gpa, expected.bytes, choices);
        const is_a_character: bool = reading == .character;
        if (!is_a_character) {
            reading.deinit(gpa);
            return error.StarterIsNoCharacter;
        }
        var roled: mm.RoledTake = reading.character.roled;
        defer roled.deinit(gpa);
        var prepared: mm.PreparedTake = reading.character.prepared;
        // A take of another skeleton is refused here: the four are one character's.
        database.addTake(gpa, prepared) catch |err| {
            prepared.deinit(gpa);
            return err;
        };
        try expectEqual(expected.frame_count, prepared.frame_count);
        try expectApproxEqAbs(@as(f32, 1.0 / 30.0), prepared.frame_seconds, 1.0e-5);
        // Geno is modelled in centimetres, and is not quite 1.8 m tall.
        try expectApproxEqAbs(@as(f32, 98.5), reading.character.units_per_metre, 0.1);
        // No window opens on its capture's binding pose.
        try expectEqual(@as(usize, 0), prepared.motion_frames.first);
        try expectEqual(expected.frame_count, prepared.motion_frames.end);
    }
    // From a stroll to a run: the fast end of it is the stick's full speed on the page.
    const fast_speed: f32 = try database.movingSpeed(gpa, 0, 0.95) orelse 0;
    try expectApproxEqAbs(@as(f32, 2.75), fast_speed, 0.25);
}

test {
    _ = @import("steering.zig");
}
