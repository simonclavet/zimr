//! examples/zimrnum_flow/network_tests.zig - THE TRAINER's CHECKS ON THE CPU TWIN (`src/notes/zimrnum_flow_plan.md`,
//! 4.11, S2b-ii): network.zig on a `.cpu` pipe - the GPU learning kit's kernels, run as plain loops - built from the
//! modules a job's kernel wasm is built from, as test-zimrnum-fit is. `zig build test-zimrnum-flow-network` runs the
//! grid's check, a quick one; `zig build test-zimrnum-flow-learning` the learning check, some 15 s of the twin in
//! Debug - the slow tier, `test-everything`. Each check's expected value comes from outside the trainer: the grid by
//! inverting the inputs it laid, and the learning check's field and loss floor in closed form - the Gaussian's, where
//! both are known exactly.

const std = @import("std");
const zm = @import("zm");
const exact = @import("exact.zig");
const network = @import("network.zig");
const target = @import("target.zig");

const expectApproxEqAbs = std.testing.expectApproxEqAbs;
const expectEqual = std.testing.expectEqual;
const testing_allocator = std.testing.allocator;
const exp = zm.exp;
const _f64 = zm._f64;
const pi = zm.pi;
const sqrt = zm.sqrt;

/// THE NETWORK THE CHECKS TRAIN: small, so that the twin - the kernels as plain loops, in Debug - takes seconds rather
/// than minutes; Adam's rate high enough to learn within the check's steps.
const check_settings: network.Settings = .{ .hidden_layer_count = 2, .hidden_width = 16, .rate = 1.0e-2 };
/// THE LEARNING CHECK's TRAINING: batches of steps, and how many of the last batches' losses are averaged.
const learning_batches: u32 = 32;
const steps_per_batch: u32 = 16;
const loss_window: u32 = 16;
/// A BATCH's LOSS SCATTERS: near the floor a row's error is Gaussian, of variance 2 / (1 + u^2) at u = 2t - 1, so its
/// square's variance is about 5.2 over the times, a batch's mean of 1,024 scatters by 0.07 and the window's average
/// by 0.018. The check allows a little over three times that. (The first run's window, Dec 8: 1.41 to 1.72, 0.08.)
const loss_tolerance: f64 = 0.06;
/// THE BARS ON THE LEARNED FIELD: its gap to the Gaussian's field under a quarter of the untrained network's, and under
/// `learned_gap_bar`. The first run, Dec 8 - the twin seeded, so every run's the same: 0.781 untrained, 0.129 learned,
/// a sixth. The bar is that and a quarter more: room for a change to the kit that moves the training's path, not for
/// the trainers broken on purpose - pairs of the other pairing kept 0.84 of the untrained gap, and the same pairs at
/// every step reached 0.172 (their loss under the floor's line besides: the network memorised its one batch).
const learned_share_bar: f64 = 0.25;
const learned_gap_bar: f64 = 0.16;
/// The page's readout of the gap, from the exact tables, against the closed form's: the tables are the mixture's, the
/// closed form a Gaussian's of the mixture's variance, and the two fields part only where the drawing's ends cut the
/// tails - a far smaller gap.
const readout_tolerance: f64 = 2.0e-3;

/// The page's Gaussian preset - N(0, 1) drawn at every sample - as its mixture.
fn gaussianPreset() !target.Mixture {
    var drawing: target.Drawing = .twoBumps();
    drawing.drawGaussian();
    return target.Mixture.of(drawing) orelse error.NothingDrawn;
}

/// The mixture's variance, s^2: its atoms' second moment about 0 - the preset's mean - and one atom's width squared.
/// A little under 1: the board's ends cut off the tails.
fn mixtureVariance(mixture: target.Mixture) f64 {
    var second_moment: f64 = 0.0;
    for (mixture.weights, 0..) |weight, atom_index| {
        const atom_x: f64 = target.sampleX(atom_index);
        second_moment += weight * atom_x * atom_x;
    }
    return second_moment + target.Mixture.atom_width * target.Mixture.atom_width;
}

/// The path's variance at `time`, sigma_t^2 = t^2 + (1 - t)^2 s^2: the noise's share and the target's, independent -
/// in the papers' convention, as the page is (exact.zig's header).
fn pathVariance(time: f64, target_variance: f64) f64 {
    return time * time + (1.0 - time) * (1.0 - time) * target_variance;
}

/// THE GAUSSIAN's FIELD: z_t and e - x are jointly Gaussian, of mean 0, so the average of e - x where z_t = z is their
/// covariance, t - (1 - t) s^2, over z_t's variance, times z - a straight line through 0 at every time.
fn gaussianVelocity(x: f64, time: f64, target_variance: f64) f64 {
    const covariance: f64 = time - (1.0 - time) * target_variance;
    return covariance / pathVariance(time, target_variance) * x;
}

/// The path's density at x: N(0, sigma_t^2).
fn gaussianPathDensity(x: f64, time: f64, target_variance: f64) f64 {
    const variance: f64 = pathVariance(time, target_variance);
    return exp(-0.5 * x * x / variance) / sqrt(2.0 * pi * variance);
}

/// THE GAP between a grid of velocities - grid row g at step row g / columns, column g mod columns - and the Gaussian's
/// field: their RMS difference over the cells, each weighted by the path's density there.
fn gapToGaussianField(grid: []const f32, target_variance: f64) f64 {
    var weighted_square_sum: f64 = 0.0;
    var weight_sum: f64 = 0.0;
    for (0..exact.step_rows) |step_row| {
        const time: f64 = exact.rowTime(step_row);
        for (0..exact.columns) |column_index| {
            const x: f64 = exact.columnX(column_index);
            const grid_velocity: f64 = grid[step_row * exact.columns + column_index];
            const gap: f64 = grid_velocity - gaussianVelocity(x, time, target_variance);
            const density: f64 = gaussianPathDensity(x, time, target_variance);
            weighted_square_sum += density * gap * gap;
            weight_sum += density;
        }
    }
    return sqrt(weighted_square_sum / weight_sum);
}

/// The chunk a batch read, brought back into the grid where its rows sit - through the door, as the page's are
/// (`network.collectChunk`): the page's velocities.
fn readChunk(trainer: *network.Trainer, chunk_read: u32, out_grid: []f32) !void {
    var request: network.Pipe.RangeRequest(.acts) = try trainer.network.requestFieldOutputs(testing_allocator);
    const chunk_start: usize = chunk_read * trainer.chunk_rows;
    const has_landed: bool = network.collectChunk(&request, out_grid[chunk_start..][0..trainer.chunk_rows]);
    if (!has_landed) {
        request.discard();
        return error.ChunkDidNotLand;
    }
}

/// The loss of the last step a batch took, brought back.
fn readLoss(trainer: *network.Trainer) !f64 {
    var request: network.Pipe.RangeRequest(.loss) = try trainer.requestLoss(testing_allocator);
    var loss: [1]f32 = undefined;
    const has_landed: bool = request.collect(&loss);
    if (!has_landed) {
        request.discard();
        return error.LossDidNotLand;
    }
    return loss[0];
}

/// The exact tables of `mixture`, every row fresh, on the heap: 400 KB, more than a test's stack should hold.
fn freshTables(mixture: target.Mixture) !*exact.Tables {
    const tables: *exact.Tables = try testing_allocator.create(exact.Tables);
    tables.* = .{ .rows = undefined, .row_versions = @splat(null), .next_row = 0 };
    while (tables.refreshStalestRow(mixture)) {}
    return tables;
}

test "zimrnum_flow network: each batch reads the grid's next chunk, row by row in the grid's order, once a round" {
    var pipe: network.Pipe = .initCpu();
    defer pipe.deinit();
    var trainer: network.Trainer = try .init(testing_allocator, &pipe, check_settings, network.most_chunk_rows);
    defer trainer.deinit();
    const quantile_table: target.QuantileTable = .of(try gaussianPreset());
    trainer.setTable(&quantile_table);
    var times_read: [network.grid_rows]u8 = @splat(0);
    for (0..trainer.chunkCount()) |expected_chunk| {
        const chunk_read: u32 = trainer.recordBatch(0);
        try expectEqual(expected_chunk, chunk_read);
        for (0..trainer.chunk_rows) |chunk_row| {
            const row_inputs: *const [network.input_count]f32 =
                trainer.chunk_inputs[chunk_row * network.input_count ..][0..network.input_count];
            // Where the row's place and time put it on the grid - found by inverting them, not by the trainer's sum.
            // The time is the kit's, from the noise at 0 to the data at 1 (network.zig's door): step row j at j / 64.
            const place_x: f64 = row_inputs[0];
            const kit_time: f64 = row_inputs[1];
            const column_position: f64 = (place_x - target.lowest_x) / exact.column_spacing;
            const step_position: f64 = kit_time * _f64(exact.step_rows);
            const column_index: usize = @round(column_position);
            const step_row: usize = @round(step_position);
            try expectApproxEqAbs(_f64(column_index), column_position, 1.0e-3);
            try expectApproxEqAbs(_f64(step_row), step_position, 1.0e-3);
            try expectEqual(0.0, row_inputs[2]);
            // ... and where the page puts the row's velocity when the chunk comes back (`collectBatch`): its place in
            // the chunk, past the chunks before it.
            const grid_row: usize = step_row * exact.columns + column_index;
            try expectEqual(expected_chunk * trainer.chunk_rows + chunk_row, grid_row);
            times_read[grid_row] += 1;
        }
    }
    for (times_read) |read_count| {
        try expectEqual(1, read_count);
    }
    // Round again: the next batch reads the first chunk.
    try expectEqual(0, trainer.recordBatch(0));
}

test "zimrnum_flow network: learning the Gaussian, its field nears c(t) z and its loss the floor, pi / 2" {
    const mixture: target.Mixture = try gaussianPreset();
    const target_variance: f64 = mixtureVariance(mixture);
    const quantile_table: target.QuantileTable = .of(mixture);
    var pipe: network.Pipe = .initCpu();
    defer pipe.deinit();
    var trainer: network.Trainer = try .init(testing_allocator, &pipe, check_settings, network.most_chunk_rows);
    defer trainer.deinit();
    trainer.setTable(&quantile_table);
    const grid: []f32 = try testing_allocator.alloc(f32, network.grid_rows);
    defer testing_allocator.free(grid);
    // Untrained: every chunk read once, before any step.
    for (0..trainer.chunkCount()) |_| {
        try readChunk(&trainer, trainer.recordBatch(0), grid);
    }
    const untrained_gap: f64 = gapToGaussianField(grid, target_variance);
    // Trained: the field from the last batches' chunks - every chunk is read again in turn - and the window's losses.
    var window_loss_sum: f64 = 0.0;
    for (0..learning_batches) |batch_index| {
        try readChunk(&trainer, trainer.recordBatch(steps_per_batch), grid);
        const is_in_window: bool = batch_index >= learning_batches - loss_window;
        if (is_in_window) {
            window_loss_sum += try readLoss(&trainer);
        }
    }
    const learned_gap: f64 = gapToGaussianField(grid, target_variance);
    const window_loss: f64 = window_loss_sum / _f64(loss_window);
    try expectApproxEqAbs(0.0, learned_gap / untrained_gap, learned_share_bar);
    try expectApproxEqAbs(0.0, learned_gap, learned_gap_bar);
    // WHAT LEARNING REMOVES IS THE EXCESS OVER THE FLOOR (the plan's 1.7): E (u - y)^2 = E Var(y | z_t) + E (u - v)^2,
    // the floor - pi / 2 for N(0, 1) to N(0, 1), within 1e-3 for the drawn one - and the field's error squared.
    const loss_floor: f64 = pi / 2.0;
    try expectApproxEqAbs(loss_floor + learned_gap * learned_gap, window_loss, loss_tolerance);
    // The page's readout of the same gap, from the exact tables (`network.fieldGap`).
    const tables: *exact.Tables = try freshTables(mixture);
    defer testing_allocator.destroy(tables);
    try expectApproxEqAbs(learned_gap, network.fieldGap(grid, tables), readout_tolerance);
}
