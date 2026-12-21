//! examples/motion_matching/kernels_tests.zig - the page's job against the page's own reading, bit for bit
//! (`zbuild test-motion-matching-job`): MM2v's test, a take prepared in a job equals one prepared inline. Built from
//! the modules the kernel wasm is built from (build.zig's `JobKernelModules`), so the job is checked as a worker runs
//! it; natively, as here, `jobs` runs it on a thread of its own.

const std = @import("std");
const Io = std.Io;
const z = @import("zimr");
const assets = @import("assets");
const kernels = @import("kernels.zig");

const jobs = z.jobs;
const mm = z.motion_matching;
const Allocator = std.mem.Allocator;
const Writer = Io.Writer;
const eql = std.mem.eql;
const yield = std.Thread.yield;
const testing_allocator = std.testing.allocator;
const expect = std.testing.expect;
const expectEqual = std.testing.expectEqual;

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

/// The page's own reading of `bytes`, made inline, as bytes (`mm.writeDropReading`): what the job must hand back.
fn inlineReadingBytes(
    gpa: Allocator,
    bytes: []const u8,
    header: kernels.DropHeader,
) ![]u8 {
    var reading: mm.DropReading = try mm.readDrop(gpa, bytes, .{ .units = header.units, .up = header.up });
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
    // The page's own walk - the baked take it reads on arrival, as a drop.
    const header: kernels.DropHeader = .{ .units = .auto, .up = .auto };
    var reading: mm.DropReading = try expectJobReadsAsInline(gpa, assets.walk.bytes(), header);
    defer reading.deinit(gpa);
    try expectEqual(@as(usize, 1200), reading.character.prepared.frame_count);
    try expectEqual(@as(usize, 1200), reading.character.roled.take.frame_count);
}

test "motion_matching job: the unit asked of the job is the unit it reads in" {
    const gpa: Allocator = testing_allocator;
    const header: kernels.DropHeader = .{ .units = .centimetres, .up = .auto };
    var reading: mm.DropReading = try expectJobReadsAsInline(gpa, assets.walk.bytes(), header);
    defer reading.deinit(gpa);
    try expectEqual(@as(f32, 100), reading.character.units_per_metre);
}

test "motion_matching job: a file that is no capture comes back refused, with the reader's reason" {
    const gpa: Allocator = testing_allocator;
    const header: kernels.DropHeader = .{ .units = .auto, .up = .auto };
    var reading: mm.DropReading = try expectJobReadsAsInline(gpa, "not a capture at all", header);
    defer reading.deinit(gpa);
    try expect(reading.unreadable.errorName().len > 0);
}
