//! examples/zimrnum_flow/kernels.zig - THE PAGE's JOB (`src/notes/zimrnum_flow_plan.md`, 4.8, S2c): the network's
//! training on the GPU learning kit's own kernels, run by their CPU twin, off the frame's thread - zimrnum_fit's job
//! (examples/zimrnum_fit/kernels.zig) around the flow's trainer (`network.Trainer`).
//!
//! Compiled TWICE, as every example's `kernels.zig` is: into the app, which takes its registry and its types, and into
//! the kernel wasm a Web Worker instantiates - a wasm that imports nothing, which the build asserts. A job is
//! STATELESS - a worker keeps nothing from one job to the next - so the page holds the training's state between jobs
//! and ships it in and out with each. A breakpoint in any kernel it runs - `line_flow_rows`, `dense_fwd_tiled`,
//! `adam`, in src/gpu/zn_mlp.zig - stops inside this job: on the job's thread, natively (the plan's G10).

const std = @import("std");
const z = @import("zimr");
const zn_mlp = @import("zn_mlp");
const exact = @import("exact.zig");
const network = @import("network.zig");
const target = @import("target.zig");

const Allocator = std.mem.Allocator;
const Io = std.Io;
const asBytes = std.mem.asBytes;
const sliceAsBytes = std.mem.sliceAsBytes;
const jobs = z.jobs;
const kit_mlp = z.kit_mlp;

/// The most weights the kit holds - each of its parameter buffers is this long - so the most a state carries: three
/// buffers of them, what the page keeps room for.
const most_parameters: usize = zn_mlp.config.max;
pub const most_state_floats: usize = 3 * most_parameters;

/// WHAT A TRAINING JOB IS ASKED TO DO - numbers alone, as a header must be (`jobs`): no pointer crosses into a worker.
pub const TrainHeader = extern struct {
    /// Steps to take, at least one.
    step_count: u32,
    /// The network and how it learns, as the panel sets them; its seed draws a fresh start's weights and every
    /// step's pairs.
    settings: network.Settings,
    /// Whether the job starts the network afresh - the first job, a fresh start, a new shape - or goes on from the
    /// state at the head of the payload.
    starts_fresh: bool,
    /// The steps the state has taken: Adam's corrections read them, and each step's pairs are drawn under its own
    /// number (`network.Trainer.recordPairs`) - so a network handed between machines draws on as it would have.
    steps_taken: u32,
    /// Whether each noise is paired with its own landing - the sorted pairing - rather than with a draw of its own.
    pairs_are_sorted: bool,
    /// Where the pairs are not sorted, the size of the groups whose noises and draws are paired by rank (minibatch
    /// OT): 1 to `network.most_pair_group_size`, 1 a draw of each noise's own.
    pair_group_size: u32,
    /// The chunk of the field the network is read on after the steps (`network.fieldLine`), and the step row the
    /// probe's chord ends on, which the field's chord lines jump to.
    chunk: u32,
    chord_end_row: u32,
};

/// WHAT A TRAINING JOB SENDS BACK before its numbers: the steps its state has taken now, how many parameters each of
/// the state's three buffers holds, the chunk it read and that chunk's rows, and the loss of its last step's pairs.
pub const TrainResultHead = extern struct {
    steps_taken: u32,
    parameter_count: u32,
    chunk: u32,
    chunk_rows: u32,
    loss: f32,
};

/// The floats of a job's payload: the state - unless the job starts fresh - then the drawing's quantile table, then
/// the places the jumps' triangle is read at (`network.TrianglePlaces.startPlaces`).
pub fn payloadFloatCount(parameter_count: usize, starts_fresh: bool) usize {
    const state_floats: usize = if (starts_fresh) 0 else 3 * parameter_count;
    return state_floats + target.quantile_knot_count + network.triangle_start_place_count;
}

/// The floats after a result's head: the weights, the first and the second moments, then the chunk's velocities - the
/// page's, e - x, through network.zig's door (`network.collectChunk`) - then the last step's shown rows' inputs, the
/// batch on the board (`network.takeShownBatchRows`).
pub fn resultFloatCount(parameter_count: usize, chunk_rows: usize) usize {
    return 3 * parameter_count + chunk_rows + network.shown_batch_floats;
}

/// THE JOB: `step_count` steps of the network on the drawing's pairs, then the network read on one chunk of the grid -
/// the page's own trainer (`network.Trainer.recordBatch`) on a `.cpu` pipe, the kit's twin.
///
///     payload   the state - weights | first moments | second moments - unless the job starts fresh; then the
///               quantile table's knots; then the jumps' triangle's places
///     out       a `TrainResultHead`, the state after the steps, the chunk's velocities and the last step's shown rows
///
/// In a browser the twin's buffers are the worker's own; natively they are the program's, lent to this one job
/// (`registry`). A shape the page does not offer, or one too big for the kit, is refused by name: inside a worker an
/// assert is a bare trap.
pub fn trainSteps(
    gpa: Allocator,
    header: TrainHeader,
    payload: []const u8,
    out: *Io.Writer,
) !void {
    const has_steps: bool = header.step_count >= 1;
    if (!has_steps) {
        return error.NoSteps;
    }
    _ = try network.fieldChunkRows(gpa, header.settings);
    var pipe: network.Pipe = .initCpu();
    var trainer: network.Trainer = try .init(gpa, &pipe, header.settings, network.cpu_chunk_rows);
    defer trainer.deinit();
    const chunk_is_on_the_grid: bool = header.chunk < trainer.chunkCount();
    if (!chunk_is_on_the_grid) {
        return error.ChunkOffTheGrid;
    }
    const parameter_count: usize = trainer.network.param_count;
    const payload_float_count: usize = payloadFloatCount(parameter_count, header.starts_fresh);
    const payload_fits: bool = payload.len == payload_float_count * @sizeOf(f32);
    if (!payload_fits) {
        return error.PayloadDoesNotFitTheNetwork;
    }
    // The payload's numbers, copied out: its bytes carry no alignment.
    const payload_floats: []f32 = try gpa.alloc(f32, payload_float_count);
    defer gpa.free(payload_floats);
    @memcpy(sliceAsBytes(payload_floats), payload);
    const state_float_count: usize =
        payload_float_count - target.quantile_knot_count - network.triangle_start_place_count;
    if (!header.starts_fresh) {
        trainer.network.putState(.{
            .weights = payload_floats[0..parameter_count],
            .first_moments = payload_floats[parameter_count..][0..parameter_count],
            .second_moments = payload_floats[2 * parameter_count ..][0..parameter_count],
            .step_count = header.steps_taken,
        });
    }
    // The knots, f32 on the way in as on the pipe: widened here, narrowed back exactly by `setTable`.
    var table: target.QuantileTable = .{ .knots = undefined, .version = 0 };
    const payload_knots: []const f32 = payload_floats[state_float_count..][0..target.quantile_knot_count];
    for (&table.knots, payload_knots) |*knot, payload_knot| {
        knot.* = payload_knot;
    }
    trainer.setTable(&table);
    const triangle_places_at: usize = state_float_count + target.quantile_knot_count;
    trainer.setTriangleStartPlaces(payload_floats[triangle_places_at..][0..network.triangle_start_place_count]);
    trainer.pairs_are_sorted = header.pairs_are_sorted;
    const group_is_offered: bool = header.pair_group_size >= 1 and
        header.pair_group_size <= network.most_pair_group_size;
    if (!group_is_offered) {
        return error.PairGroupOffTheChoices;
    }
    trainer.pair_group_size = header.pair_group_size;
    trainer.next_chunk = header.chunk;
    const chord_end_is_on_the_grid: bool = header.chord_end_row <= exact.step_rows;
    if (!chord_end_is_on_the_grid) {
        return error.ChordEndOffTheGrid;
    }
    trainer.chord_end_row = header.chord_end_row;
    const chunk_read: u32 = trainer.recordBatch(header.step_count);

    // Back: the state after the steps, the chunk and the loss - on the twin every request lands at once.
    const chunk_rows: usize = trainer.chunk_rows;
    const result_floats: []f32 = try gpa.alloc(f32, resultFloatCount(parameter_count, chunk_rows));
    defer gpa.free(result_floats);
    var state: kit_mlp.TrainingState = .{
        .weights = result_floats[0..parameter_count],
        .first_moments = result_floats[parameter_count..][0..parameter_count],
        .second_moments = result_floats[2 * parameter_count ..][0..parameter_count],
        .step_count = 0,
    };
    var state_request: network.Network.StateRequest = try trainer.network.requestState(gpa);
    const state_has_landed: bool = state_request.collect(&state);
    const chunk_velocities: []f32 = result_floats[3 * parameter_count ..][0..chunk_rows];
    var chunk_request: network.Pipe.RangeRequest(.acts) = try trainer.network.requestFieldOutputs(gpa);
    const chunk_has_landed: bool = network.collectChunk(&chunk_request, chunk_velocities);
    var loss_request: network.LossRequest = try trainer.requestLoss(gpa);
    var loss: f32 = undefined;
    const loss_has_landed: bool = loss_request.collect(&loss);
    if (!loss_has_landed) {
        loss_request.discard();
    }
    const step_inputs: []f32 = try gpa.alloc(f32, network.rows_per_step * network.input_count);
    defer gpa.free(step_inputs);
    var rows_request: network.Pipe.RangeRequest(.acts) = try trainer.requestStepRows(gpa);
    const rows_have_landed: bool = rows_request.collect(step_inputs);
    if (rows_have_landed) {
        const shown_at: usize = 3 * parameter_count + chunk_rows;
        network.takeShownBatchRows(step_inputs, result_floats[shown_at..][0..network.shown_batch_floats]);
    } else {
        rows_request.discard();
    }
    const readbacks_have_landed: bool = state_has_landed and chunk_has_landed and loss_has_landed and
        rows_have_landed;
    if (!readbacks_have_landed) {
        return error.ReadbackDidNotLand;
    }
    const head: TrainResultHead = .{
        .steps_taken = state.step_count,
        .parameter_count = @intCast(parameter_count),
        .chunk = chunk_read,
        .chunk_rows = @intCast(chunk_rows),
        .loss = loss,
    };
    try out.writeAll(asBytes(&head));
    try out.writeAll(sliceAsBytes(result_floats));
}

/// The kernel table, exposed as every example's is, so that a page bundling several (the launcher) can merge them -
/// its job named for this page, `trainFlowSteps`: a merged kernel wasm exports each job by its name, and zimrnum_fit's
/// is `trainSteps`.
pub const job_kernels = .{
    .{ "trainFlowSteps", trainSteps },
};

/// THE PAGE's REGISTRY. Its jobs work in the kit's CPU-twin buffers - the kernel module's globals - and the page LENDS
/// them: its frame never dispatches on a CPU pipe of the kit while a job runs, and its GPU pipe writes only the
/// device's buffers. So natively its jobs run on a thread, one at a time (`jobs.Globals.lent_to_one_job`); in a
/// browser each worker has buffers of its own. Its bounds: the largest state the kit holds and the table in, the
/// largest state and the largest chunk out.
pub const registry = jobs.Registry(job_kernels, .{
    .max_input = @sizeOf(TrainHeader) + payloadFloatCount(most_parameters, false) * @sizeOf(f32),
    .max_output = @sizeOf(TrainResultHead) + resultFloatCount(most_parameters, network.most_chunk_rows) * @sizeOf(f32),
    .globals = .lent_to_one_job,
});
