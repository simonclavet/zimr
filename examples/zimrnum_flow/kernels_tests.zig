//! examples/zimrnum_flow/kernels_tests.zig - THE JOB's CHECKS (`src/notes/zimrnum_flow_plan.md`, 4.8, S2c), run by
//! `zig build test-zimrnum-flow-job` on the build's machine, compiled from the modules the kernel wasm is compiled
//! from (build.zig's `JobKernelModules`): the job as a worker runs it - the kit's CPU twin, with no host.
//!
//! As zimrnum_fit's job checks: every run is made one after the other on the twin, whose buffers are ONE set, shared by
//! every CPU pipe of the module (claude.md, "TWO CPU PIPES OF ONE MODULE ARE ONE SET OF BUFFERS"). So every buffer is
//! poisoned with NaN before each run - a run reading anything it neither wrote nor was given shows it - and what is
//! compared are the bytes each run sent back, copies, never the buffers.

const std = @import("std");
const Io = std.Io;
const z = @import("zimr");
const zm = @import("zm");
const zn_mlp = @import("zn_mlp");
const kernels = @import("kernels.zig");
const network = @import("network.zig");
const target = @import("target.zig");

const Allocator = std.mem.Allocator;
const ArenaAllocator = std.heap.ArenaAllocator;
const Writer = Io.Writer;
const asBytes = std.mem.asBytes;
const sliceAsBytes = std.mem.sliceAsBytes;
const expect = std.testing.expect;
const expectEqual = std.testing.expectEqual;
const expectEqualSlices = std.testing.expectEqualSlices;
const testing_allocator = std.testing.allocator;
const nan = zm.nan;
const kit_mlp = z.kit_mlp;

/// The steps each check takes, and the chunk of the grid its jobs read after them: enough steps for Adam's
/// corrections and SGD's velocity to matter, a chunk past the first.
const step_count: u32 = 4;
const chunk_read: u32 = 1;
/// The room a result is written into: far more than the checks' network sends back.
const result_room: usize = 1 << 20;
/// The longest of the twin's buffers, for one poison that covers them all.
const poison_length: usize = @max(zn_mlp.acts_len, zn_mlp.dacts_len, zn_mlp.config.max);

/// One training a check runs: the network and how it learns, and the pairing - Adam over tanh with pairs at random,
/// SGD with momentum over relu with sorted pairs: each of the header's choices both ways.
const Case = struct {
    settings: network.Settings,
    pairs_are_sorted: bool,
};

const cases = [_]Case{
    .{
        .settings = .{ .hidden_layer_count = 2, .hidden_width = 16, .activation = .tanh, .optimizer = .adam },
        .pairs_are_sorted = false,
    },
    .{
        .settings = .{
            .hidden_layer_count = 2,
            .hidden_width = 16,
            .activation = .relu,
            .optimizer = .sgd,
            .rate = 0.01,
            .momentum = 0.9,
        },
        .pairs_are_sorted = true,
    },
};

/// A job header for `steps` steps of a case's network, reading the checks' chunk.
fn caseHeader(
    check_case: Case,
    steps: u32,
    starts_fresh: bool,
    steps_taken: u32,
) kernels.TrainHeader {
    const train_header: kernels.TrainHeader = .{
        .step_count = steps,
        .settings = check_case.settings,
        .starts_fresh = starts_fresh,
        .steps_taken = steps_taken,
        .pairs_are_sorted = check_case.pairs_are_sorted,
        .chunk = chunk_read,
    };
    return train_header;
}

/// NaN over every buffer of the kit's CPU twin that a job reads or writes.
fn poisonTheTwin(pipe: *network.Pipe, poison: []const f32) void {
    pipe.upload(.acts, poison[0..zn_mlp.acts_len]);
    pipe.upload(.dacts, poison[0..zn_mlp.dacts_len]);
    pipe.upload(.params, poison[0..zn_mlp.config.max]);
    pipe.upload(.grads, poison[0..zn_mlp.config.max]);
    pipe.upload(.adam_m, poison[0..zn_mlp.config.max]);
    pipe.upload(.adam_v, poison[0..zn_mlp.config.max]);
    pipe.upload(.loss, poison[0..zn_mlp.config.max]);
}

/// The job run as a page runs it on its own thread: an arena, a fixed writer. Returns a copy of what it wrote, owned
/// by the caller.
fn runJob(gpa: Allocator, train_header: kernels.TrainHeader, payload: []const u8) ![]u8 {
    var job_arena: ArenaAllocator = .init(gpa);
    defer job_arena.deinit();
    const room: []u8 = try job_arena.allocator().alloc(u8, result_room);
    var result_writer: Writer = .fixed(room);
    try kernels.trainSteps(job_arena.allocator(), train_header, payload, &result_writer);
    return gpa.dupe(u8, result_writer.buffered());
}

/// A result's head.
fn resultHead(result: []const u8) kernels.TrainResultHead {
    var head: kernels.TrainResultHead = undefined;
    @memcpy(asBytes(&head), result[0..@sizeOf(kernels.TrainResultHead)]);
    return head;
}

/// A result's training state - the weights and both moments - as bytes.
fn stateBytes(result: []const u8) []const u8 {
    const head: kernels.TrainResultHead = resultHead(result);
    const state_byte_count: usize = 3 * @as(usize, head.parameter_count) * @sizeOf(f32);
    return result[@sizeOf(kernels.TrainResultHead)..][0..state_byte_count];
}

/// A job's payload as a page builds it: the state the last job sent back - unless there is none and the job starts
/// fresh - then the quantile table's knots in f32.
fn payloadFrom(
    gpa: Allocator,
    last_result: ?[]const u8,
    table: *const target.QuantileTable,
) ![]u8 {
    const state_bytes: []const u8 = if (last_result) |result| stateBytes(result) else &.{};
    var knots: [target.quantile_knot_count]f32 = undefined;
    for (&knots, table.knots) |*knot, table_knot| {
        knot.* = @floatCast(table_knot);
    }
    const knot_bytes: []const u8 = sliceAsBytes(&knots);
    const payload: []u8 = try gpa.alloc(u8, state_bytes.len + knot_bytes.len);
    @memcpy(payload[0..state_bytes.len], state_bytes);
    @memcpy(payload[state_bytes.len..], knot_bytes);
    return payload;
}

/// The two bumps' quantile table, the drawing the checks train on.
fn twoBumpsTable() !target.QuantileTable {
    const mixture: target.Mixture = target.Mixture.of(.twoBumps()) orelse return error.NothingDrawn;
    return .of(mixture);
}

test "zimrnum_flow's job: its steps and its chunk are the trainer's own on the twin, bit for bit" {
    // The job, fresh, takes `step_count` steps and reads its chunk; then the trainer, made straight from the case's
    // settings on a `.cpu` pipe, does as much on the same table and pairing. What the job sends back must be the
    // trainer's own to the bit: the steps taken, the parameter count, the chunk and its rows, the loss, the weights,
    // both moments and the chunk's velocities.
    const gpa: Allocator = testing_allocator;
    var pipe: network.Pipe = .initCpu();
    const poison: []f32 = try gpa.alloc(f32, poison_length);
    defer gpa.free(poison);
    @memset(poison, nan(f32));
    const table: target.QuantileTable = try twoBumpsTable();
    for (cases) |check_case| {
        poisonTheTwin(&pipe, poison);
        const payload: []u8 = try payloadFrom(gpa, null, &table);
        defer gpa.free(payload);
        const job_result: []u8 = try runJob(gpa, caseHeader(check_case, step_count, true, 0), payload);
        defer gpa.free(job_result);

        poisonTheTwin(&pipe, poison);
        var direct_arena: ArenaAllocator = .init(gpa);
        defer direct_arena.deinit();
        const arena: Allocator = direct_arena.allocator();
        var trainer: network.Trainer = try .init(arena, &pipe, check_case.settings, network.cpu_chunk_rows);
        trainer.setTable(&table);
        trainer.pairs_are_sorted = check_case.pairs_are_sorted;
        trainer.next_chunk = chunk_read;
        const direct_chunk: u32 = trainer.recordBatch(step_count);
        const parameter_count: usize = trainer.network.param_count;
        const result_float_count: usize = kernels.resultFloatCount(parameter_count, trainer.chunk_rows);
        const direct_floats: []f32 = try arena.alloc(f32, result_float_count);
        var state: kit_mlp.TrainingState = .{
            .weights = direct_floats[0..parameter_count],
            .first_moments = direct_floats[parameter_count..][0..parameter_count],
            .second_moments = direct_floats[2 * parameter_count ..][0..parameter_count],
            .step_count = 0,
        };
        var state_request: network.Network.StateRequest = try trainer.network.requestState(arena);
        try expect(state_request.collect(&state));
        var chunk_request: network.Pipe.RangeRequest(.acts) = try trainer.network.requestFieldOutputs(arena);
        try expect(network.collectChunk(&chunk_request, direct_floats[3 * parameter_count ..]));
        var loss_request: network.Pipe.RangeRequest(.loss) = try trainer.requestLoss(arena);
        var loss: [1]f32 = undefined;
        try expect(loss_request.collect(&loss));

        const job_head: kernels.TrainResultHead = resultHead(job_result);
        try expectEqual(state.step_count, job_head.steps_taken);
        try expectEqual(parameter_count, job_head.parameter_count);
        try expectEqual(direct_chunk, job_head.chunk);
        try expectEqual(trainer.chunk_rows, job_head.chunk_rows);
        try expectEqual(@as(u32, @bitCast(loss[0])), @as(u32, @bitCast(job_head.loss)));
        const job_floats: []const u8 = job_result[@sizeOf(kernels.TrainResultHead)..];
        try expectEqualSlices(u8, sliceAsBytes(direct_floats), job_floats);
    }
}

test "zimrnum_flow's job: one job of K steps is K jobs of one, the state and the pairs carried in the bytes" {
    // As a page chains them: each job of one step is given the state the last one sent back and the steps it has
    // taken - Adam's corrections read them, and each step's pairs are drawn under its own number. Had any of the
    // training lived outside those bytes - a moment, the step count, the draws - or had a job read anything it was not
    // given, the chain would part from the one long job.
    const gpa: Allocator = testing_allocator;
    var pipe: network.Pipe = .initCpu();
    const poison: []f32 = try gpa.alloc(f32, poison_length);
    defer gpa.free(poison);
    @memset(poison, nan(f32));
    const table: target.QuantileTable = try twoBumpsTable();
    const fresh_payload: []u8 = try payloadFrom(gpa, null, &table);
    defer gpa.free(fresh_payload);
    for (cases) |check_case| {
        poisonTheTwin(&pipe, poison);
        const long_job: []u8 = try runJob(gpa, caseHeader(check_case, step_count, true, 0), fresh_payload);
        defer gpa.free(long_job);

        poisonTheTwin(&pipe, poison);
        var chained: []u8 = try runJob(gpa, caseHeader(check_case, 1, true, 0), fresh_payload);
        defer gpa.free(chained);
        for (1..step_count) |_| {
            poisonTheTwin(&pipe, poison);
            const payload: []u8 = try payloadFrom(gpa, chained, &table);
            defer gpa.free(payload);
            const steps_taken: u32 = resultHead(chained).steps_taken;
            const next: []u8 = try runJob(gpa, caseHeader(check_case, 1, false, steps_taken), payload);
            gpa.free(chained);
            chained = next;
        }
        try expectEqual(step_count, resultHead(chained).steps_taken);
        try expectEqualSlices(u8, long_job, chained);
    }
}
