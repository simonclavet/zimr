//! examples/zimrnum_flow/network.zig - THE NETWORK LEARNING THE FLOW (`src/notes/zimrnum_flow_plan.md`, 4.8): the GPU
//! learning kit's MLP u(z, s, h) - its inputs a place, a time and a jump, its output a velocity - trained by flow
//! matching: counting, with a network for the table.
//!
//!   * EACH STEP DRAWS ITS OWN PAIRS, on the machine that trains it (`zn_mlp.line_flow_rows`): a noise e, an end x
//!     through the drawing's quantile table - or, sorted, e's own landing - and a time s in the kit's convention; the
//!     inputs the point [(1 - s) e + s x, s, 0] on the pair's straight line, the target its slope there, x - e. Then
//!     the kit's own step on them (`KitMlp.recordStep`): the squared error, its gradient, Adam or SGD. Many lines pass
//!     through each point and the network gives one answer there: the answer that errs least is their average - the
//!     velocity field, the average counting takes cell by cell.
//!   * EACH BATCH ENDS BY READING THE NETWORK on the board's grid - the exact tables' 64 step rows by 256 columns, at
//!     h = 0 - one chunk of it a batch, in turn, for the field the particles cross.
//!
//! THE DOOR BETWEEN TWO CONVENTIONS (the plan's D14). The page runs in the papers' (exact.zig's header): the noise at
//! t = 1, the data at t = 0, the velocity e - x. The kit - the robot's kernels, this network's - runs in its own: the
//! noise at s = 0, the data at s = 1, the velocity x - e. The same flow, relabelled: s = 1 - t and every velocity the
//! other's negative; the loss is one number in both, (v - (e - x))^2 = (-v - (x - e))^2. This file alone crosses, in
//! two places: the time it lays in the grid's inputs (`kitTime`) and the velocities it brings back (`collectChunk`).
//!
//! One set of calls for both machines: a pipe on the GPU, or a `.cpu` pipe over the kernels' twin (the plan's S2c).

const std = @import("std");
const z = @import("zimr");
const zm = @import("zm");
const zn_mlp = @import("zn_mlp");
const exact = @import("exact.zig");
const particles = @import("particles.zig");
const target = @import("target.zig");

const Allocator = std.mem.Allocator;
const assertf = zm.assertf;
const sqrt = zm.sqrt;
const kit_mlp = z.kit_mlp;
const latStepSeed = zn_mlp.latStepSeed;

/// The kit's kernels on a pipe - a device's, or their CPU twin - and its MLP on them.
pub const Pipe = z.Compute(zn_mlp);
pub const Network = kit_mlp.KitMlp(zn_mlp);

/// A row's inputs, as the pairs' kernel lays them: [z, s, h] - the place, the kit's time and the jump.
pub const input_count: u32 = zn_mlp.line_flow_row_width;
/// Pairs drawn a step (the plan's 4.8).
pub const rows_per_step: u32 = 1024;
/// THE GRID the network is read on: the exact tables' step rows by their columns, so that the network's field and the
/// exact one meet cell for cell - grid row g is step row g / columns, at column g mod columns.
pub const grid_rows: u32 = exact.step_rows * exact.columns;
/// A CHUNK of the grid, what a batch reads: a power of two of whole step rows, so that the chunks tile the grid - at
/// most 4,096 grid rows (the plan's 4.8; the room a job's result keeps, kernels.zig), at least one step row.
pub const most_chunk_rows: u32 = 4096;
const fewest_chunk_rows: u32 = exact.columns;
/// THE CPU's CHUNK (the plan's 9.9, D27): one step row. The twin reads a 4,096-row chunk in about the time of a step,
/// so a job of the GPU's chunk carried one step; a step row's leaves the job its steps, and the grid comes back in 64
/// jobs - a couple of seconds - instead of 4.
pub const cpu_chunk_rows: u32 = fewest_chunk_rows;
/// The most hidden layers the panel offers.
pub const most_hidden_layers: u32 = 4;

pub const Activation = enum(u32) { relu = 0, tanh = 1 };
pub const Optimizer = enum(u32) { adam = 0, sgd = 1 };

/// The network and how it learns, as the panel sets them - the plan's defaults (4.8): 3 x 64 tanh, Adam at 3e-3.
/// Numbers alone, so that a job's header can carry them whole (the plan's S2c).
pub const Settings = extern struct {
    hidden_layer_count: u32 = 3,
    hidden_width: u32 = 64,
    activation: Activation = .tanh,
    optimizer: Optimizer = .adam,
    rate: f32 = 3.0e-3,
    /// SGD's momentum; Adam keeps the kit's betas.
    momentum: f32 = 0.9,
    /// The weights' first values come from it, and so do every step's pairs (`Trainer.recordPairs`).
    seed: u32 = 1,
};

/// THE NETWORK OF `settings` AS THE KIT's `Spec`, reading `field_rows` grid rows a batch and holding the quantile
/// table - built here alone, so that the page's network and S2c's job are one network. `hidden_widths` holds the
/// layers' widths, and outlives the spec.
pub fn networkSpec(
    settings: Settings,
    field_rows: u32,
    hidden_widths: *[most_hidden_layers]u32,
) kit_mlp.Spec {
    hidden_widths.* = @splat(settings.hidden_width);
    const activation: kit_mlp.DenseActivation = switch (settings.activation) {
        .relu => .relu,
        .tanh => .tanh,
    };
    const optimizer: kit_mlp.MlpOptimizer = switch (settings.optimizer) {
        .adam => .adam,
        .sgd => .{ .sgd = .{ .momentum = settings.momentum } },
    };
    const spec: kit_mlp.Spec = .{
        .inputs = input_count,
        .hidden = hidden_widths[0..settings.hidden_layer_count],
        .outputs = 1,
        .act = activation,
        .rows = rows_per_step,
        .field_rows = field_rows,
        .table_floats = target.quantile_knot_count,
        .optimizer = optimizer,
        .rate = settings.rate,
        .seed = settings.seed,
    };
    return spec;
}

/// THE GRID ROWS A BATCH READS for `settings`' network: the most the kit's buffers hold beside its training - 4,096 at
/// the default size, fewer for a wider network (`KitMlp.fits`) - as few as one step row, which fits or names the buffer
/// it overflows. A shape the panel does not offer is refused.
pub fn fieldChunkRows(gpa: Allocator, settings: Settings) !u32 {
    const layers_are_offered: bool = settings.hidden_layer_count >= 1 and
        settings.hidden_layer_count <= most_hidden_layers;
    if (!layers_are_offered or settings.hidden_width == 0) {
        return error.ShapeOutOfRange;
    }
    var hidden_widths: [most_hidden_layers]u32 = undefined;
    var chunk_rows: u32 = most_chunk_rows;
    while (chunk_rows > fewest_chunk_rows) : (chunk_rows /= 2) {
        const spec: kit_mlp.Spec = networkSpec(settings, chunk_rows, &hidden_widths);
        const chunk_fits: bool = if (Network.fits(gpa, spec)) true else |_| false;
        if (chunk_fits) {
            return chunk_rows;
        }
    }
    try Network.fits(gpa, networkSpec(settings, fewest_chunk_rows, &hidden_widths));
    return fewest_chunk_rows;
}

/// THE MOST STEPS A BATCH HOLDS for `settings`' network, so that it stays one submission (`Pipe.recording_slots`): a
/// step dispatches its pairs, every layer forward, the loss and its gradient, up to three kernels a layer backward and
/// the optimiser; then the batch reads the grid, every layer forward once more.
pub fn mostStepsPerBatch(settings: Settings) u32 {
    const layer_count: u32 = settings.hidden_layer_count + 1;
    const dispatches_per_step: u32 = 4 * layer_count + 4;
    return @max((Pipe.recording_slots - layer_count) / dispatches_per_step, 1);
}

/// THE KIT's TIME FOR THE PAGE's `time` (the door, in): the kit runs from the noise at 0 to the data at 1, the papers'
/// time backward - so step row j, at t = 1 - j / 64 on the page, is at j / 64 for the network.
pub fn kitTime(time: f64) f64 {
    return 1.0 - time;
}

/// THE PAGE's VELOCITIES FROM A CHUNK THE NETWORK READ (the door, out), collected from `request` into
/// `out_velocities`: the network answers in the kit's convention, x - e, and the page's velocity is e - x - each its
/// negative. Says whether the chunk has landed; until it has, `out_velocities` is left as it was.
pub fn collectChunk(request: *Pipe.RangeRequest(.acts), out_velocities: []f32) bool {
    const has_landed: bool = request.collect(out_velocities);
    if (!has_landed) {
        return false;
    }
    for (out_velocities) |*velocity| {
        velocity.* = -velocity.*;
    }
    return true;
}

/// THE NETWORK's FIELD AGAINST THE EXACT ONE (the plan's 4.7): the RMS of their difference over the grid's cells - the
/// network's velocities grid row by grid row, as the chunks bring them back (`collectChunk`) - each cell weighted by
/// the exact density there, as counting's gap is (`counting.fieldGap`).
pub fn fieldGap(grid_velocities: []const f32, tables: *const exact.Tables) f64 {
    const is_whole_grid: bool = grid_velocities.len == grid_rows;
    assertf(is_whole_grid, @src(), "a grid of {d} velocities, wanted {d}", .{ grid_velocities.len, grid_rows });
    var weighted_square_sum: f64 = 0.0;
    var weight_sum: f64 = 0.0;
    for (tables.rows[0..exact.step_rows], 0..) |*exact_row, step_row| {
        const row_velocities: []const f32 = grid_velocities[step_row * exact.columns ..][0..exact.columns];
        for (row_velocities, exact_row.velocities, exact_row.densities) |network_velocity, exact_velocity, density| {
            const network_value: f64 = network_velocity;
            const gap: f64 = network_value - exact_velocity;
            weighted_square_sum += density * gap * gap;
            weight_sum += density;
        }
    }
    return sqrt(weighted_square_sum / weight_sum);
}

/// THE NETWORK's FIELD FOR K EULER STEPS, from its grid: step k reads the grid's step row k (64 / K), as counting's
/// does (`counting.eulerFieldFromCounts`). Euler alone until S3: the average velocity over a step is what a mean flow
/// learns, and this network is read at h = 0.
pub fn eulerFieldFromGrid(
    grid_velocities: []const f32,
    steps: particles.Steps,
    out_field: *particles.StepField,
) void {
    const step_count: usize = steps.count();
    const row_stride: usize = exact.step_rows / step_count;
    out_field.step_count = step_count;
    for (0..step_count) |step_index| {
        const step_row: usize = step_index * row_stride;
        const row_velocities: []const f32 = grid_velocities[step_row * exact.columns ..][0..exact.columns];
        for (&out_field.velocities[step_index], row_velocities) |*velocity, grid_velocity| {
            velocity.* = grid_velocity;
        }
    }
}

/// THE TRAINER: the network on its pipe, how its pairs are made, and which chunk of the grid the next batch reads.
pub const Trainer = struct {
    gpa: Allocator,
    network: *Network,
    /// Whether a noise is paired with its own landing, T(e) - the sorted pairing (the plan's D7) - rather than with
    /// a draw of its own. Read as each step is recorded.
    pairs_are_sorted: bool,
    /// The seed of every step's pairs, drawn with the step's number (`recordPairs`).
    draw_seed: u32,
    /// The drawing's version whose quantile table is on the pipe - null before the first (`setTable`).
    table_version: ?u32,
    /// Grid rows a batch reads (`fieldChunkRows`), the chunk the next batch reads, and its inputs, laid on the host.
    chunk_rows: u32,
    next_chunk: u32,
    chunk_inputs: []f32,

    /// A fresh network for `settings` on `pipe`, its chunk as large as the kit's buffers allow, and no larger than
    /// `most_rows` - `most_chunk_rows` on the GPU, `cpu_chunk_rows` in the CPU's job.
    pub fn init(
        gpa: Allocator,
        pipe: *Pipe,
        settings: Settings,
        most_rows: u32,
    ) !Trainer {
        const chunk_rows: u32 = @min(try fieldChunkRows(gpa, settings), most_rows);
        var hidden_widths: [most_hidden_layers]u32 = undefined;
        const network: *Network = try Network.init(gpa, pipe, networkSpec(settings, chunk_rows, &hidden_widths));
        errdefer network.deinit();
        const chunk_inputs: []f32 = try gpa.alloc(f32, chunk_rows * input_count);
        const trainer: Trainer = .{
            .gpa = gpa,
            .network = network,
            .pairs_are_sorted = false,
            .draw_seed = settings.seed,
            .table_version = null,
            .chunk_rows = chunk_rows,
            .next_chunk = 0,
            .chunk_inputs = chunk_inputs,
        };
        return trainer;
    }

    pub fn deinit(trainer: *Trainer) void {
        trainer.gpa.free(trainer.chunk_inputs);
        trainer.network.deinit();
    }

    /// The chunks the grid is read in, one a batch.
    pub fn chunkCount(trainer: *const Trainer) u32 {
        return grid_rows / trainer.chunk_rows;
    }

    /// THE PANEL's LIVE SETTINGS, taken up before a batch: the rate and SGD's momentum are the network's spec, which
    /// each step reads as it is recorded (`KitMlp.recordStep`). The shape, the activation and the optimiser are not:
    /// a change of those makes a fresh network.
    pub fn takeLiveSettings(trainer: *Trainer, settings: Settings) void {
        trainer.network.spec.rate = settings.rate;
        const is_sgd: bool = settings.optimizer == .sgd;
        if (is_sgd) {
            trainer.network.spec.optimizer = .{ .sgd = .{ .momentum = settings.momentum } };
        }
    }

    /// THE DRAWING's QUANTILE TABLE PUT ON THE PIPE, in f32, where the pairs' kernel reads it: before a recording
    /// begins, as `KitMlp.setBatch` is - an upload inside one lands before all of it - and again only when the drawing
    /// changes.
    pub fn setTable(
        trainer: *Trainer,
        table: *const target.QuantileTable,
    ) void {
        var knots: [target.quantile_knot_count]f32 = undefined;
        for (&knots, table.knots) |*knot, table_knot| {
            knot.* = @floatCast(table_knot);
        }
        trainer.network.pipe.uploadAt(.acts, trainer.network.table_offset, &knots);
        trainer.table_version = table.version;
    }

    /// The next chunk's inputs, laid on the host: each grid row's place and its step row's time - the kit's
    /// (`kitTime`) - at h = 0.
    fn layChunkInputs(trainer: *Trainer) void {
        const first_grid_row: u32 = trainer.next_chunk * trainer.chunk_rows;
        for (0..trainer.chunk_rows) |chunk_row| {
            const grid_row: usize = first_grid_row + chunk_row;
            const step_row: usize = grid_row / exact.columns;
            const column_index: usize = grid_row % exact.columns;
            const row_inputs: *[input_count]f32 = trainer.chunk_inputs[chunk_row * input_count ..][0..input_count];
            const network_time: f64 = kitTime(exact.rowTime(step_row));
            row_inputs.* = .{ @floatCast(exact.columnX(column_index)), @floatCast(network_time), 0.0 };
        }
    }

    /// ONE STEP's PAIRS, into the open recording (`zn_mlp.line_flow_rows`), laid where the kit's step reads its batch:
    /// the inputs at the batch's inputs, the targets at its targets. Drawn under the step's own number, so that no two
    /// steps draw alike, and a network handed to the other machine goes on drawing as it would have.
    fn recordPairs(trainer: *Trainer) void {
        const network: *Network = trainer.network;
        network.pipe.params = .{
            .rows = rows_per_step,
            .lat_seed = latStepSeed(trainer.draw_seed, network.adam_step),
            .x_off = network.table_offset,
            .count = target.quantile_knot_count,
            .y_off = network.inputs_offset,
            .t_off = network.targets_offset,
            .line_flow_sorted = @intFromBool(trainer.pairs_are_sorted),
        };
        network.pipe.run("line_flow_rows", rows_per_step);
    }

    /// A BATCH, recorded as one submission: `step_count` steps - each its own pairs, then the kit's step on them - and
    /// then the network read on the next chunk of the grid, on the weights the steps leave. Nothing is read back here
    /// (`requestLoss`, `KitMlp.requestFieldOutputs`). Returns the chunk it read. The table must be on the pipe.
    pub fn recordBatch(trainer: *Trainer, step_count: u32) u32 {
        const has_table: bool = trainer.table_version != null;
        assertf(has_table, @src(), "no quantile table on the pipe: setTable before a batch", .{});
        const network: *Network = trainer.network;
        const chunk_read: u32 = trainer.next_chunk;
        trainer.layChunkInputs();
        network.setFieldInputs(trainer.chunk_inputs);
        network.pipe.beginRecording();
        for (0..step_count) |_| {
            trainer.recordPairs();
            network.recordStep();
        }
        network.recordFieldForward();
        network.pipe.submitRecording();
        trainer.next_chunk = (chunk_read + 1) % trainer.chunkCount();
        return chunk_read;
    }

    /// ASK FOR THE LOSS of the last step submitted: its pairs' mean squared error, before its update (`mse_value`).
    pub fn requestLoss(
        trainer: *Trainer,
        gpa: Allocator,
    ) Allocator.Error!Pipe.RangeRequest(.loss) {
        return trainer.network.pipe.requestRange(gpa, .loss, 0, 1);
    }
};
