//! examples/zimrnum_flow/network_tests.zig - THE TRAINER's CHECKS ON THE CPU TWIN (`src/notes/zimrnum_flow_plan.md`,
//! 4.11, S2b-ii): network.zig on a `.cpu` pipe - the GPU learning kit's kernels, run as plain loops - built from the
//! modules a job's kernel wasm is built from, as test-zimrnum-fit is. `zig build test-zimrnum-flow-network` runs the
//! quick checks ("zimrnum_flow network: ..."), `zig build test-zimrnum-flow-learning` the learning checks
//! ("zimrnum_flow network learning: ..."), a minute and more of the twin in Debug - the slow tier, `test-everything`.
//! Each check's expected value comes from outside the trainer: the grid by inverting the inputs it laid, its lines
//! counted out, a mean flow's derivative by central differences of the network's own forward, and the learning checks'
//! fields, map and loss floor in closed form or from the exact tables - Gaussians', where they are known exactly.

const std = @import("std");
const zm = @import("zm");
const choices = @import("choices.zig");
const exact = @import("exact.zig");
const network = @import("network.zig");
const particles = @import("particles.zig");
const target = @import("target.zig");
const tour = @import("tour.zig");
const zn_mlp = @import("zn_mlp");

const Random = std.Random;
const indexOfScalar = std.mem.indexOfScalar;
const sliceAsBytes = std.mem.sliceAsBytes;
const expect = std.testing.expect;
const expectApproxEqAbs = std.testing.expectApproxEqAbs;
const expectEqual = std.testing.expectEqual;
const expectEqualSlices = std.testing.expectEqualSlices;
const testing_allocator = std.testing.allocator;
const sortSlice = std.mem.sort;
const exp = zm.exp;
const nan = zm.nan;
const _f32 = zm._f32;
const _f64 = zm._f64;
const pi = zm.pi;
const sqrt = zm.sqrt;
const clamp01 = zm.clamp01;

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
    var request: network.LossRequest = try trainer.requestLoss(testing_allocator);
    var loss: f32 = undefined;
    const has_landed: bool = request.collect(&loss);
    if (!has_landed) {
        request.discard();
        return error.LossDidNotLand;
    }
    return loss;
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

test "zimrnum_flow network learning: the Gaussian, its field nears c(t) z and its loss the floor, pi / 2" {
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

/// THE MEAN FLOW THE CHECKS TRAIN: the small network, iMF's share and its floor.
const mean_flow_settings: network.Settings = .{
    .hidden_layer_count = 2,
    .hidden_width = 16,
    .rate = 1.0e-2,
    .method = .improved_mean_flow,
};

/// The two bumps' mixture: a posterior with two modes, where the average velocity and the instant's part most.
fn twoBumpsMixture() !target.Mixture {
    return target.Mixture.of(.twoBumps()) orelse error.NothingDrawn;
}

/// THE TRIANGLE's START PLACES THE CHECKS SET: each telling its start and its rank, k + i / 100 for place i of
/// t = k / 16 - so that a row laid from the wrong start or the wrong rank shows.
fn tellingStartPlaces() [network.triangle_start_place_count]f32 {
    var start_places: [network.triangle_start_place_count]f32 = undefined;
    for (0..network.triangle_steps) |start_index| {
        for (0..network.triangle_places) |place_index| {
            const telling_place: f32 = _f32(start_index + 1) + _f32(place_index) / 100.0;
            start_places[start_index * network.triangle_places + place_index] = telling_place;
        }
    }
    return start_places;
}

test "zimrnum_flow network: the field's lines - the grid's, each K's jumps, the chord's, the triangle's, once a round" {
    // The lines a mean flow's network is read on, counted out here: step row j at the kit's j / 64 with no jump; then
    // for K = 1, 2, 4 .. 64 each step k of K, from the kit's k / K jumping 1/K; then one spare line; then step row j
    // again, jumping to the chord's end - row 40 here, r = 1 - 40 / 64 - and not at all from row 40 on; then the jumps'
    // triangle, every jump from t = k / 16 back to r = m / 16 < t, each at its start's 64 places, and rows of nothing
    // to the block's end. A round of chunks reads every row of them once, in that order - and the sampler's K jumps
    // read K's own lines.
    var pipe: network.Pipe = .initCpu();
    defer pipe.deinit();
    var trainer: network.Trainer = try .init(testing_allocator, &pipe, mean_flow_settings, network.most_chunk_rows);
    defer trainer.deinit();
    const quantile_table: target.QuantileTable = .of(try twoBumpsMixture());
    trainer.setTable(&quantile_table);
    const chord_end_row: usize = 40;
    trainer.chord_end_row = chord_end_row;
    var expected_lines: [network.most_field_lines]network.FieldLine = undefined;
    var first_lines: [particles.step_choice_count]usize = undefined;
    var line_count: usize = 0;
    for (0..exact.step_rows) |step_row| {
        expected_lines[line_count] = .{ .kit_time = _f64(step_row) / _f64(exact.step_rows), .jump = 0.0 };
        line_count += 1;
    }
    for (0..particles.step_choice_count) |choice_index| {
        const step_count: usize = @as(usize, 1) << @intCast(choice_index);
        first_lines[choice_index] = line_count;
        for (0..step_count) |step_index| {
            const jump: f64 = 1.0 / _f64(step_count);
            expected_lines[line_count] = .{ .kit_time = _f64(step_index) * jump, .jump = jump };
            line_count += 1;
        }
    }
    const spare_line: usize = line_count;
    line_count += 1;
    for (0..exact.step_rows) |step_row| {
        const row_spacing: f64 = 1.0 / _f64(exact.step_rows);
        const jump: f64 = if (step_row < chord_end_row) _f64(chord_end_row - step_row) * row_spacing else 0.0;
        expected_lines[line_count] = .{ .kit_time = _f64(step_row) * row_spacing, .jump = jump };
        line_count += 1;
    }
    const start_places: [network.triangle_start_place_count]f32 = tellingStartPlaces();
    trainer.setTriangleStartPlaces(&start_places);
    const first_triangle_row: usize = line_count * exact.columns;
    const triangle_block_rows: usize = network.triangle_lines * exact.columns;
    const expected_triangle_rows: [][network.input_count]f32 =
        try testing_allocator.alloc([network.input_count]f32, triangle_block_rows);
    defer testing_allocator.free(expected_triangle_rows);
    @memset(expected_triangle_rows, .{ 0.0, 0.0, 0.0 });
    var triangle_row_count: usize = 0;
    const triangle_steps: f64 = _f64(network.triangle_steps);
    for (1..network.triangle_steps + 1) |time_step| {
        for (0..time_step) |landing_step| {
            for (0..network.triangle_places) |place_index| {
                expected_triangle_rows[triangle_row_count] = .{
                    start_places[(time_step - 1) * network.triangle_places + place_index],
                    _f32(1.0 - _f64(time_step) / triangle_steps),
                    _f32(_f64(time_step - landing_step) / triangle_steps),
                };
                triangle_row_count += 1;
            }
        }
    }
    try expectEqual(network.triangle_rows, triangle_row_count);
    line_count += network.triangle_lines;
    try expectEqual(network.most_field_lines, line_count);
    try expectEqual(network.most_field_lines * exact.columns, trainer.chunkCount() * trainer.chunk_rows);
    var times_read: [network.most_field_rows]u8 = @splat(0);
    for (0..trainer.chunkCount()) |expected_chunk| {
        try expectEqual(expected_chunk, trainer.recordBatch(0));
        for (0..trainer.chunk_rows) |chunk_row| {
            const field_row: usize = expected_chunk * trainer.chunk_rows + chunk_row;
            const line_index: usize = field_row / exact.columns;
            const row_inputs: *const [network.input_count]f32 =
                trainer.chunk_inputs[chunk_row * network.input_count ..][0..network.input_count];
            times_read[field_row] += 1;
            const is_a_triangle_row: bool = field_row >= first_triangle_row;
            if (is_a_triangle_row) {
                const triangle_row: usize = field_row - first_triangle_row;
                try expectEqualSlices(f32, &expected_triangle_rows[triangle_row], row_inputs);
                continue;
            }
            const column_x: f32 = @floatCast(exact.columnX(field_row % exact.columns));
            try expectEqual(column_x, row_inputs[0]);
            const is_the_spare: bool = line_index == spare_line;
            if (!is_the_spare) {
                const line: network.FieldLine = expected_lines[line_index];
                try expectEqual(_f32(line.kit_time), row_inputs[1]);
                try expectEqual(_f32(line.jump), row_inputs[2]);
            }
        }
    }
    for (times_read) |read_count| {
        try expectEqual(1, read_count);
    }
    // The sampler's K jumps: step k reads K's line k - each line's velocities its own index here.
    const field: []f32 = try testing_allocator.alloc(f32, network.most_field_rows);
    defer testing_allocator.free(field);
    for (field, 0..) |*velocity, field_row| {
        velocity.* = _f32(field_row / exact.columns);
    }
    const step_field: *particles.StepField = try testing_allocator.create(particles.StepField);
    defer testing_allocator.destroy(step_field);
    for (first_lines, 0..) |first_line, choice_index| {
        const steps: particles.Steps = @fromBackingInt(@intCast(choice_index));
        network.jumpFieldFromLines(field, steps, step_field);
        try expectEqual(steps.count(), step_field.step_count);
        for (0..steps.count()) |step_index| {
            try expectEqual(_f64(first_line + step_index), step_field.velocities[step_index][17]);
        }
    }
}

/// THE TRIANGLE's PLACES AGAINST THEIR RANKS (U9): the tables' quantiles, read straight between two columns, against
/// the closed form's cumulative at them. The first run, Dec 19, two bumps: off by 2.4e-4 at worst; the bar twice that.
const triangle_rank_tolerance: f64 = 5.0e-4;
/// THE TRIANGLE's TWO ROADS TO u (U9): one rank's places at t and at r from the tables, their gap over t - r, against
/// `exact.averageVelocity`'s bisection of the closed form from the place at t. The first run, Dec 19, two bumps: 0.0082
/// at worst, every gap past 0.004 a jump of 1/16 (one of 1/8), most at the tails' ranks - a place off by about 5e-4,
/// the tables' resolution, over the shortest jump; a step row's slip would read 0.5. The bar twice the worst, under
/// the triangle's dimmest colour (0.01).
const triangle_velocity_tolerance: f64 = 0.016;
/// The places of each cell the two roads are held together at: the two tails' and two between.
const triangle_checked_places = [_]usize{ 0, 21, 42, 63 };

test "zimrnum_flow network: the jumps' triangle - its cells in order, its places p_t's quantiles, u by two roads" {
    // Its cells counted out: for t = k / 16, k from 1 to 16, every r = m / 16 before it, in that order - each with its
    // index both ways - and the one jump, (r, t) = (0, 1), among them. Its places on the two bumps: at every time,
    // rising with the rank and each where the closed form's cumulative reaches its rank (`exact.answerAt`). Its exact
    // u - one rank's places at t and at r, their gap over t - r - against `exact.averageVelocity`, which bisects the
    // closed form from the place at t back to r: two roads to u, at every cell.
    var cell_index: u32 = 0;
    const triangle_steps: f64 = _f64(network.triangle_steps);
    for (1..network.triangle_steps + 1) |time_step| {
        for (0..time_step) |landing_step| {
            const cell: network.TriangleCell = network.triangleCell(cell_index);
            try expectEqual(time_step, cell.time_step);
            try expectEqual(landing_step, cell.landing_step);
            try expectEqual(_f64(time_step) / triangle_steps, cell.time);
            try expectEqual(_f64(landing_step) / triangle_steps, cell.landing_time);
            try expectEqual(cell_index, network.triangleCellIndex(cell.landing_step, cell.time_step));
            cell_index += 1;
        }
    }
    try expectEqual(network.triangle_cells, cell_index);
    const one_jump: network.TriangleCell = network.triangleCell(network.triangleCellIndex(0, network.triangle_steps));
    try expectEqual(0.0, one_jump.landing_time);
    try expectEqual(1.0, one_jump.time);

    const mixture: target.Mixture = try twoBumpsMixture();
    const tables: *exact.Tables = try freshTables(mixture);
    defer testing_allocator.destroy(tables);
    const triangle: *network.TrianglePlaces = try testing_allocator.create(network.TrianglePlaces);
    defer testing_allocator.destroy(triangle);
    triangle.* = .of(tables);
    var worst_rank_gap: f64 = 0.0;
    for (triangle.places, 0..) |step_places, time_step| {
        const time: f64 = _f64(time_step) / triangle_steps;
        for (step_places, 0..) |place, place_index| {
            const is_above_the_last: bool = place_index == 0 or place > step_places[place_index - 1];
            try expect(is_above_the_last);
            const rank: f64 = (_f64(place_index) + 0.5) / _f64(network.triangle_places);
            const closed_form_rank: f64 = exact.answerAt(mixture, time, place).cumulative;
            worst_rank_gap = @max(worst_rank_gap, @abs(closed_form_rank - rank));
        }
    }
    try expectApproxEqAbs(0.0, worst_rank_gap, triangle_rank_tolerance);
    var worst_velocity_gap: f64 = 0.0;
    for (0..network.triangle_cells) |checked_cell| {
        const cell: network.TriangleCell = network.triangleCell(@intCast(checked_cell));
        for (triangle_checked_places) |place_index| {
            const start_place: f64 = triangle.places[cell.time_step][place_index];
            const closed_form: f64 = exact.averageVelocity(mixture, cell.time, start_place, cell.landing_time);
            const gap: f64 = triangle.exactVelocity(cell, place_index) - closed_form;
            worst_velocity_gap = @max(worst_velocity_gap, @abs(gap));
        }
    }
    try expectApproxEqAbs(0.0, worst_velocity_gap, triangle_velocity_tolerance);
}

/// THE BATCH CHECK's STEPS: each a batch of one step whose rows are read back - at iMF's share 512 jump rows a step,
/// 32,768 in all: the chi-squared's cells expect 128 or 256 of them each, the flow rows' sixteenths 2,048.
const batch_check_steps: u32 = 64;
/// The sixteenths a draw's share is binned in.
const share_bins: usize = 16;

/// THE CHI-SQUARED's 99th PERCENTILE for `degrees` degrees of freedom - the line a statistic passes 1% of the time -
/// by Wilson and Hilferty's cube root of a normal (1931): k (1 - 2/(9k) + z sqrt(2/(9k)))^3, z the normal's 99th
/// percentile; within a tenth of a percent from a dozen degrees up.
fn chiSquaredPercentile99(degrees: f64) f64 {
    const normal_percentile_99: f64 = 2.3263478740;
    const spread: f64 = 2.0 / (9.0 * degrees);
    const root: f64 = 1.0 - spread + normal_percentile_99 * sqrt(spread);
    return degrees * root * root * root;
}

/// A share's sixteenth: 0 to 15, a share of 1 in the last.
fn shareBin(share: f64) usize {
    const bin: usize = @floor(clamp01(share) * _f64(share_bins));
    return @min(bin, share_bins - 1);
}

test "zimrnum_flow network: the batch's rows read back - jump rows first, (r, t) iMF's ordered logit-normal pair" {
    // Each step's rows as its kernel laid them, read back (`requestStepRows`) and read through the door
    // (`batchRowOf`): the step's first `jumpRows` rows jump, r <= t, and the rest are flow matching's, r = t. The jump
    // rows' (r, t) through G, each draw's cumulative (`jumpTimeShare`), are uniform on the triangle G(r) <= G(t):
    // binned in sixteenths of each - 136 cells, 2/256 of the rows expected in each but the diagonal's 1/256 - their
    // counts are held to chi-squared at 1%, as are the flow rows' t, uniform, in sixteenths. The shown rows are every
    // 16th of a step's, in order (`takeShownBatchRows`), the jump rows among them first.
    var pipe: network.Pipe = .initCpu();
    defer pipe.deinit();
    var trainer: network.Trainer = try .init(testing_allocator, &pipe, mean_flow_settings, network.cpu_chunk_rows);
    defer trainer.deinit();
    const quantile_table: target.QuantileTable = .of(try twoBumpsMixture());
    trainer.setTable(&quantile_table);
    const jump_rows: u32 = mean_flow_settings.jumpRows();
    const step_inputs: []f32 = try testing_allocator.alloc(f32, network.rows_per_step * network.input_count);
    defer testing_allocator.free(step_inputs);
    var jump_counts: [share_bins][share_bins]u32 = @splat(@splat(0));
    var flow_counts: [share_bins]u32 = @splat(0);
    for (0..batch_check_steps) |_| {
        _ = trainer.recordBatch(1);
        var request: network.Pipe.RangeRequest(.acts) = try trainer.requestStepRows(testing_allocator);
        try expect(request.collect(step_inputs));
        for (0..network.rows_per_step) |row_index| {
            const row_inputs: *const [network.input_count]f32 =
                step_inputs[row_index * network.input_count ..][0..network.input_count];
            const row: network.BatchRow = network.batchRowOf(row_inputs);
            const is_a_jump_row: bool = row_index < jump_rows;
            if (!is_a_jump_row) {
                try expectEqual(row.time, row.landing_time);
                flow_counts[shareBin(row.time)] += 1;
                continue;
            }
            try expect(row.landing_time <= row.time);
            const landing_bin: usize = shareBin(network.jumpTimeShare(row.landing_time));
            const time_bin: usize = shareBin(network.jumpTimeShare(row.time));
            jump_counts[landing_bin][time_bin] += 1;
        }
    }
    const jump_total: f64 = _f64(jump_rows * batch_check_steps);
    const bin_share: f64 = 1.0 / _f64(share_bins);
    var jump_statistic: f64 = 0.0;
    for (0..share_bins) |landing_bin| {
        for (0..share_bins) |time_bin| {
            const observed: f64 = _f64(jump_counts[landing_bin][time_bin]);
            const is_below_the_diagonal: bool = landing_bin > time_bin;
            if (is_below_the_diagonal) {
                try expectEqual(0.0, observed);
                continue;
            }
            const is_on_the_diagonal: bool = landing_bin == time_bin;
            const cell_share: f64 = if (is_on_the_diagonal) bin_share * bin_share else 2.0 * bin_share * bin_share;
            const expected: f64 = cell_share * jump_total;
            jump_statistic += (observed - expected) * (observed - expected) / expected;
        }
    }
    const jump_cells: f64 = _f64(share_bins * (share_bins + 1) / 2);
    try expect(jump_statistic < chiSquaredPercentile99(jump_cells - 1.0));
    const flow_expected: f64 = _f64((network.rows_per_step - jump_rows) * batch_check_steps) * bin_share;
    var flow_statistic: f64 = 0.0;
    for (flow_counts) |count| {
        const observed: f64 = _f64(count);
        flow_statistic += (observed - flow_expected) * (observed - flow_expected) / flow_expected;
    }
    try expect(flow_statistic < chiSquaredPercentile99(_f64(share_bins - 1)));
    var shown_inputs: [network.shown_batch_floats]f32 = undefined;
    network.takeShownBatchRows(step_inputs, &shown_inputs);
    var shown_jump_rows: u32 = 0;
    for (0..network.shown_batch_rows) |shown_index| {
        const step_row: usize = shown_index * network.shown_batch_row_stride;
        const width: usize = network.input_count;
        const step_row_inputs: *const [network.input_count]f32 = step_inputs[step_row * width ..][0..width];
        const shown_row_inputs: *const [network.input_count]f32 = shown_inputs[shown_index * width ..][0..width];
        try expectEqualSlices(f32, step_row_inputs, shown_row_inputs);
        const row: network.BatchRow = network.batchRowOf(shown_row_inputs);
        const shows_a_jump: bool = row.landing_time < row.time;
        shown_jump_rows += @intFromBool(shows_a_jump);
    }
    try expectEqual(jump_rows / network.shown_batch_row_stride, shown_jump_rows);
}

test "zimrnum_flow network: the tour - each stop's board the panel's own values, the same each time it is asked" {
    // Every stop, in the order "Next" takes them from the first (`tour.next`), once each: its board a pure function -
    // asked twice, the same - and nothing on it the panel would not set by hand: the probe on the board, between its
    // earliest time and t = 1, as a drag leaves it; r at or before t and on the 64ths, where the handle snaps; jumps
    // only through a field that has them (`choices.jumpsAreOffered`) - the network's only when the stop sets its
    // method, and to a mean flow's - and a method's output with it; noise in the steps only where the panel offers it
    // (`choices.noiseIsOffered`), and within its slider; a training set only of a size the panel offers; the exact
    // field only for pairs with a closed form (D39). Each with its title, figure and paragraph.
    var stop: ?tour.Stop = .pairs;
    var stops_taken: usize = 0;
    while (stop) |current| : (stop = tour.next(current)) {
        try expectEqual(stops_taken, @backingInt(current));
        stops_taken += 1;
        const board: tour.Board = tour.board(current);
        try expect(std.meta.eql(board, tour.board(current)));
        const time_is_on_the_board: bool = board.probe_time >= choices.probe_earliest_time and board.probe_time <= 1.0;
        try expect(time_is_on_the_board);
        const place_is_on_the_board: bool = board.probe_place >= target.lowest_x and
            board.probe_place <= target.highest_x;
        try expect(place_is_on_the_board);
        const landing_is_before_the_point: bool = board.probe_landing_time >= 0.0 and
            board.probe_landing_time <= board.probe_time;
        try expect(landing_is_before_the_point);
        try expect(choices.isOnTheSixtyFourths(board.probe_landing_time));
        const network_learns_a_mean_flow: bool = if (board.method) |method| method.isAMeanFlow() else false;
        const jumps: bool = board.along == .average_velocity;
        if (jumps) {
            try expect(choices.jumpsAreOffered(board.source, network_learns_a_mean_flow));
        }
        const steps_carry_noise: bool = board.noise_scale > 0.0;
        if (steps_carry_noise) {
            try expect(choices.noiseIsOffered(board.along));
            try expect(board.noise_scale <= particles.most_noise_scale);
        }
        if (board.training_set_size) |size| {
            const size_is_offered: bool = indexOfScalar(u32, &target.training_set_sizes, size) != null;
            try expect(size_is_offered);
        }
        const reads_the_exact_field: bool = board.source == .exact;
        if (reads_the_exact_field) {
            try expect(choices.pairingHasClosedForm(board.pairing));
        }
        const reads_the_network: bool = board.source == .network;
        if (reads_the_network) {
            try expect(board.method != null);
        }
        try expectEqual(board.method == null, board.output == null);
        try expect(tour.title(current).len > 0);
        try expect(tour.figure(current).len > 0);
        try expect(tour.paragraph(current).len > 0);
    }
    try expectEqual(tour.stop_count, stops_taken);
}

test "zimrnum_flow network: a mean flow at a share of 0 lays flow matching's rows, bit for bit (D18)" {
    // Flow matching's step and a mean flow's at a share of 0, one after the other on the twin - whose buffers are one
    // set: copies taken between - from the same seed: their rows' inputs and targets the same to the bit.
    var mean_flow_at_zero: network.Settings = mean_flow_settings;
    mean_flow_at_zero.jump_share = 0.0;
    const quantile_table: target.QuantileTable = .of(try twoBumpsMixture());
    var copies: [2][]f32 = undefined;
    for ([2]network.Settings{ check_settings, mean_flow_at_zero }, &copies) |settings, *copy| {
        var pipe: network.Pipe = .initCpu();
        defer pipe.deinit();
        var trainer: network.Trainer = try .init(testing_allocator, &pipe, settings, network.most_chunk_rows);
        defer trainer.deinit();
        trainer.setTable(&quantile_table);
        pipe.element_count = trainer.network.layout.largestBuffer();
        _ = trainer.recordBatch(1);
        const acts: []const f32 = pipe.readLatest(.acts) orelse return error.NoReadback;
        const input_floats: usize = network.rows_per_step * network.input_count;
        copy.* = try testing_allocator.alloc(f32, input_floats + network.rows_per_step);
        @memcpy(copy.*[0..input_floats], acts[trainer.network.inputs_offset..][0..input_floats]);
        @memcpy(copy.*[input_floats..], acts[trainer.network.targets_offset..][0..network.rows_per_step]);
    }
    defer for (copies) |copy| testing_allocator.free(copy);
    try expectEqualSlices(u8, sliceAsBytes(copies[0]), sliceAsBytes(copies[1]));
}

/// The time left to the data of an input row [z, s, h], 1 - s, floored at the conversion's 1/64.
fn hostTimeLeft(input_row: []const f32) f64 {
    return @max(1.0 - _f64(input_row[1]), _f64(network.landing_time_floor));
}

/// A NETWORK's OUTPUT READ AS A VELOCITY on the host, in f64, for its input row [z, s, h]: itself, or a landing's -
/// (x_hat - z) / max(1 - s, 1/64), the page's conversion (the plan's 1.12) written apart from the kernels.
fn hostVelocity(
    output: network.Output,
    raw_output: f32,
    input_row: []const f32,
) f64 {
    const value: f64 = raw_output;
    return switch (output) {
        .velocity => value,
        .landing => (value - _f64(input_row[0])) / hostTimeLeft(input_row),
    };
}

/// ONE STEP OF A MEAN FLOW AT A RATE OF 0 - `method`'s, iMF's or the original MeanFlow's, its network outputting
/// `output` - so the weights it read are the weights after it - then, row by row, against the network's forward on
/// inputs laid here (`KitMlp.forward`, the twin), each output read as a velocity on the host (`hostVelocity`) for its
/// own inputs:
///   a jump row's direction (v^, 1, -1): iMF's v^ the forward at the row's start with no jump - the boundary pass's;
///   MeanFlow's the row's own x - e, the target the rows' kernel laid in the activations, with no boundary pass
///   dispatched (`Pipe.dispatchesOf`);
///   every row's error V - (x - e): V = u - h u', u the forward at the row, u' the CENTRAL DIFFERENCE of the forward
///   along the direction - the network's own derivative, not the tangent's kernels - and x - e the target;
///   the gradient at the output from that error, 2 e / (rows (e^2 + c)) - a landing's divided by its time left;
///   the loss, the errors' mean square.
/// A jump row whose time left lies within a step of the conversion's floor is not differenced: the floor's corner
/// would sit inside the difference.
fn checkMeanFlowStep(method: network.Method, output: network.Output) !void {
    const mixture: target.Mixture = try twoBumpsMixture();
    const quantile_table: target.QuantileTable = .of(mixture);
    var settings: network.Settings = mean_flow_settings;
    settings.method = method;
    settings.rate = 0.0;
    settings.loss_floor_log10 = -1.0;
    settings.output = output;
    var pipe: network.Pipe = .initCpu();
    defer pipe.deinit();
    var trainer: network.Trainer = try .init(testing_allocator, &pipe, settings, network.most_chunk_rows);
    defer trainer.deinit();
    trainer.setTable(&quantile_table);
    pipe.element_count = trainer.network.layout.largestBuffer();
    _ = trainer.recordBatch(1);
    const direction_is_the_target: bool = method == .original_mean_flow;
    const boundary_passes: u32 = if (direction_is_the_target) 0 else 1;
    try expectEqual(boundary_passes, pipe.dispatchesOf("mean_flow_boundary"));
    try expectEqual(1, pipe.dispatchesOf("mean_flow_tangent_rows"));
    const regions: network.MeanFlowRegions = trainer.mean_flow.?;
    const rows: usize = network.rows_per_step;
    const jump_rows: usize = trainer.jump_rows;
    try expectEqual(@as(usize, rows / 2), jump_rows);
    const width: usize = network.input_count;
    // The step's numbers, copied before the forwards below write over the twin's buffers.
    const acts: []const f32 = pipe.readLatest(.acts) orelse return error.NoReadback;
    const dacts: []const f32 = pipe.readLatest(.dacts) orelse return error.NoReadback;
    const row_inputs: []f32 = try testing_allocator.dupe(f32, acts[trainer.network.inputs_offset..][0 .. rows * width]);
    defer testing_allocator.free(row_inputs);
    const directions: []f32 = try testing_allocator.dupe(f32, acts[regions.directions..][0 .. jump_rows * width]);
    defer testing_allocator.free(directions);
    const row_targets: []f32 = try testing_allocator.dupe(f32, acts[trainer.network.targets_offset..][0..rows]);
    defer testing_allocator.free(row_targets);
    const row_errors: []f32 = try testing_allocator.dupe(f32, dacts[regions.targets..][0..rows]);
    defer testing_allocator.free(row_errors);
    const gradients_at: u32 = trainer.network.outputs_gradient_offset;
    const row_gradients: []f32 = try testing_allocator.dupe(f32, dacts[gradients_at..][0..rows]);
    defer testing_allocator.free(row_gradients);
    var loss_request: network.LossRequest = try trainer.requestLoss(testing_allocator);
    var loss: f32 = undefined;
    try expect(loss_request.collect(&loss));
    // The forwards, each on its own inputs: each row as it is, each jump row at its start with no jump, and a step
    // along its direction each way.
    const step: f32 = 1.0 / 256.0;
    var inputs: [4][]f32 = undefined;
    var outputs: [4][]f32 = undefined;
    for (&inputs, &outputs) |*forward_inputs, *forward_outputs| {
        forward_inputs.* = try testing_allocator.dupe(f32, row_inputs);
        forward_outputs.* = try testing_allocator.alloc(f32, rows);
    }
    defer for (inputs, outputs) |forward_inputs, forward_outputs| {
        testing_allocator.free(forward_inputs);
        testing_allocator.free(forward_outputs);
    };
    for (0..jump_rows) |row| {
        inputs[1][row * width + 2] = 0.0;
        for (0..width) |column| {
            inputs[2][row * width + column] += step * directions[row * width + column];
            inputs[3][row * width + column] -= step * directions[row * width + column];
        }
    }
    for (inputs, outputs) |forward_inputs, forward_outputs| {
        try trainer.network.forward(forward_inputs, forward_outputs);
    }
    const loss_floor: f64 = settings.lossFloor();
    var square_sum: f64 = 0.0;
    var rows_differenced: usize = 0;
    for (0..rows) |row| {
        const is_a_jump_row: bool = row < jump_rows;
        const input_row: []const f32 = row_inputs[row * width ..][0..width];
        const jump: f64 = input_row[2];
        try expect(is_a_jump_row == (jump > 0.0));
        const row_error: f64 = row_errors[row];
        const velocity: f64 = hostVelocity(output, outputs[0][row], input_row);
        const time_left: f64 = 1.0 - _f64(input_row[1]);
        const is_near_the_floor: bool = @abs(time_left - _f64(network.landing_time_floor)) <= _f64(step);
        const is_differenced: bool = output == .velocity or !is_near_the_floor;
        if (is_a_jump_row) {
            if (direction_is_the_target) {
                try expectEqual(row_targets[row], directions[row * width]);
            } else {
                const start_inputs: []const f32 = inputs[1][row * width ..][0..width];
                const start_velocity: f64 = hostVelocity(output, outputs[1][row], start_inputs);
                const tolerance: f64 = 1.0e-5 * (1.0 + @abs(start_velocity));
                try expectApproxEqAbs(start_velocity, _f64(directions[row * width]), tolerance);
            }
            try expectEqual(1.0, directions[row * width + 1]);
            try expectEqual(-1.0, directions[row * width + 2]);
        }
        if (is_differenced) {
            var derivative: f64 = 0.0;
            if (is_a_jump_row) {
                const ahead: f64 = hostVelocity(output, outputs[2][row], inputs[2][row * width ..][0..width]);
                const behind: f64 = hostVelocity(output, outputs[3][row], inputs[3][row * width ..][0..width]);
                derivative = (ahead - behind) / (2.0 * _f64(step));
                rows_differenced += 1;
            }
            const expected_error: f64 = velocity - jump * derivative - _f64(row_targets[row]);
            try expectApproxEqAbs(expected_error, row_error, 2.0e-3 * (1.0 + @abs(expected_error)));
        }
        const velocity_gradient: f64 = 2.0 * row_error / (_f64(rows) * (row_error * row_error + loss_floor));
        const expected_gradient: f64 = switch (output) {
            .velocity => velocity_gradient,
            .landing => velocity_gradient / hostTimeLeft(input_row),
        };
        try expectApproxEqAbs(expected_gradient, _f64(row_gradients[row]), 1.0e-5 * (1.0 + @abs(expected_gradient)));
        square_sum += row_error * row_error;
    }
    try expect(rows_differenced > jump_rows * 9 / 10);
    try expectApproxEqAbs(square_sum / _f64(rows), _f64(loss), 1.0e-6 * square_sum / _f64(rows));
}

test "zimrnum_flow network: a mean flow's step - directions, tangent and gradient against the network's own forward" {
    try checkMeanFlowStep(.improved_mean_flow, .velocity);
}

test "zimrnum_flow network: pMF's step - a landing network's mean flow, its conversions against its own forward" {
    // The same check with the network outputting landings (the plan's 1.12, pMF): every pass's landings read as
    // velocities, the tangent's too, and the gradient at the output made the landings' - each against the host's
    // conversion of the network's own forward.
    try checkMeanFlowStep(.improved_mean_flow, .landing);
}

test "zimrnum_flow network: MeanFlow's step - each pair's own x - e its direction, no boundary pass, its gradient" {
    // The original MeanFlow (the plan's 1.11, U8): each jump row's direction its own x - e, the target the rows'
    // kernel laid, and no boundary pass; its error and the gradient at the outputs against the host's, u' the central
    // difference of the network's own forward along that direction - MeanFlow's loss, (u - sg(u_tgt))^2, is the
    // compound's. With a landing out too: the v^ it keeps is then x - e, the move its tangent was taken along.
    try checkMeanFlowStep(.original_mean_flow, .velocity);
    try checkMeanFlowStep(.original_mean_flow, .landing);
}

/// A LANDING NETWORK's FLOW MATCHING STEP, at a rate of 0: the trainer for `settings` on `pipe`, one step taken, and
/// copies of what it laid and made - the rows' inputs and targets, the outputs as the step left them, the gradient
/// at the outputs, the loss. Owned by the caller (`LandingStep.deinit`).
const LandingStep = struct {
    inputs: []f32,
    targets: []f32,
    outputs: []f32,
    gradients: []f32,
    loss: f32,

    fn take(settings: network.Settings, quantile_table: *const target.QuantileTable) !LandingStep {
        var pipe: network.Pipe = .initCpu();
        defer pipe.deinit();
        var trainer: network.Trainer = try .init(testing_allocator, &pipe, settings, network.most_chunk_rows);
        defer trainer.deinit();
        trainer.setTable(quantile_table);
        pipe.element_count = trainer.network.layout.largestBuffer();
        _ = trainer.recordBatch(1);
        const acts: []const f32 = pipe.readLatest(.acts) orelse return error.NoReadback;
        const dacts: []const f32 = pipe.readLatest(.dacts) orelse return error.NoReadback;
        const rows: usize = network.rows_per_step;
        const network_state: *network.Network = trainer.network;
        var loss_request: network.LossRequest = try trainer.requestLoss(testing_allocator);
        var loss: f32 = undefined;
        try expect(loss_request.collect(&loss));
        const step: LandingStep = .{
            .inputs = try testing_allocator.dupe(
                f32,
                acts[network_state.inputs_offset..][0 .. rows * network.input_count],
            ),
            .targets = try testing_allocator.dupe(f32, acts[network_state.targets_offset..][0..rows]),
            .outputs = try testing_allocator.dupe(f32, acts[network_state.application.outputsOffset()..][0..rows]),
            .gradients = try testing_allocator.dupe(f32, dacts[network_state.outputs_gradient_offset..][0..rows]),
            .loss = loss,
        };
        return step;
    }

    fn deinit(step: LandingStep) void {
        testing_allocator.free(step.inputs);
        testing_allocator.free(step.targets);
        testing_allocator.free(step.outputs);
        testing_allocator.free(step.gradients);
    }
};

test "zimrnum_flow network: a landing network's two losses - DynaFlow+'s is t^2 times JiT's, row by row" {
    // Two landing networks of one seed - so the same weights and the same rows - one step each at a rate of 0, one
    // after the other on the twin (copies between): DynaFlow+'s loss on landings, its rows' targets the data x and its
    // outputs left as they are; JiT's on velocities, its targets x - e and its outputs read as velocities. On every
    // pair's line x - z = t (x - e), so x_hat - x = t (u - (x - e)) with t = 1 - s: each row's squared error of the
    // one is t^2 times the other's - two code paths, the rows' target kind and the conversion - wherever t lies above
    // the conversion's floor. And each loss is its rows' mean square.
    const quantile_table: target.QuantileTable = .of(try twoBumpsMixture());
    var settings: network.Settings = check_settings;
    settings.rate = 0.0;
    settings.output = .landing;
    settings.loss_on = .landings;
    const on_landings: LandingStep = try .take(settings, &quantile_table);
    defer on_landings.deinit();
    settings.loss_on = .velocities;
    const on_velocities: LandingStep = try .take(settings, &quantile_table);
    defer on_velocities.deinit();
    try expectEqualSlices(f32, on_landings.inputs, on_velocities.inputs);
    const width: usize = network.input_count;
    var landing_square_sum: f64 = 0.0;
    var velocity_square_sum: f64 = 0.0;
    var rows_above_the_floor: usize = 0;
    for (0..network.rows_per_step) |row| {
        const input_row: []const f32 = on_landings.inputs[row * width ..][0..width];
        const landing_error: f64 = _f64(on_landings.outputs[row]) - _f64(on_landings.targets[row]);
        const velocity_error: f64 = _f64(on_velocities.outputs[row]) - _f64(on_velocities.targets[row]);
        landing_square_sum += landing_error * landing_error;
        velocity_square_sum += velocity_error * velocity_error;
        const time_left: f64 = 1.0 - _f64(input_row[1]);
        const is_above_the_floor: bool = time_left > _f64(network.landing_time_floor);
        if (is_above_the_floor) {
            rows_above_the_floor += 1;
            const scaled: f64 = time_left * time_left * velocity_error * velocity_error;
            try expectApproxEqAbs(scaled, landing_error * landing_error, 1.0e-5 * (1.0e-3 + scaled));
        }
    }
    try expect(rows_above_the_floor > network.rows_per_step * 9 / 10);
    const rows: f64 = _f64(network.rows_per_step);
    try expectApproxEqAbs(landing_square_sum / rows, _f64(on_landings.loss), 1.0e-5 * landing_square_sum / rows);
    try expectApproxEqAbs(velocity_square_sum / rows, _f64(on_velocities.loss), 1.0e-5 * velocity_square_sum / rows);
}

test "zimrnum_flow network: JiT's step and field - its gradient and its chunk against the host's conversion" {
    // A landing network with the loss on velocities, one step at a rate of 0, against its own forward on the step's
    // rows read as velocities on the host (`hostVelocity`): the gradient at each output, 2 (u - (x - e)) / rows,
    // divided by the row's time left. And its field's chunk - read as velocities on the machine before it comes back -
    // against the forward on the chunk's inputs read as velocities on the host: a CPU chunk, so that its rows fit a
    // forward.
    const quantile_table: target.QuantileTable = .of(try twoBumpsMixture());
    var settings: network.Settings = check_settings;
    settings.rate = 0.0;
    settings.output = .landing;
    var pipe: network.Pipe = .initCpu();
    defer pipe.deinit();
    var trainer: network.Trainer = try .init(testing_allocator, &pipe, settings, network.cpu_chunk_rows);
    defer trainer.deinit();
    trainer.setTable(&quantile_table);
    pipe.element_count = trainer.network.layout.largestBuffer();
    trainer.next_chunk = 9;
    _ = trainer.recordBatch(1);
    const rows: usize = network.rows_per_step;
    const width: usize = network.input_count;
    const acts: []const f32 = pipe.readLatest(.acts) orelse return error.NoReadback;
    const dacts: []const f32 = pipe.readLatest(.dacts) orelse return error.NoReadback;
    const network_state: *network.Network = trainer.network;
    const row_inputs: []f32 = try testing_allocator.dupe(f32, acts[network_state.inputs_offset..][0 .. rows * width]);
    defer testing_allocator.free(row_inputs);
    const row_targets: []f32 = try testing_allocator.dupe(f32, acts[network_state.targets_offset..][0..rows]);
    defer testing_allocator.free(row_targets);
    const gradients_at: u32 = network_state.outputs_gradient_offset;
    const row_gradients: []f32 = try testing_allocator.dupe(f32, dacts[gradients_at..][0..rows]);
    defer testing_allocator.free(row_gradients);
    const chunk_velocities: []f32 = try testing_allocator.alloc(f32, trainer.chunk_rows);
    defer testing_allocator.free(chunk_velocities);
    var chunk_request: network.Pipe.RangeRequest(.acts) = try network_state.requestFieldOutputs(testing_allocator);
    try expect(chunk_request.collect(chunk_velocities));
    const chunk_inputs: []f32 = try testing_allocator.dupe(f32, trainer.chunk_inputs);
    defer testing_allocator.free(chunk_inputs);
    const raw_outputs: []f32 = try testing_allocator.alloc(f32, rows);
    defer testing_allocator.free(raw_outputs);
    try network_state.forward(row_inputs, raw_outputs);
    for (0..rows) |row| {
        const input_row: []const f32 = row_inputs[row * width ..][0..width];
        const velocity: f64 = hostVelocity(.landing, raw_outputs[row], input_row);
        const velocity_gradient: f64 = 2.0 * (velocity - _f64(row_targets[row])) / _f64(rows);
        const expected_gradient: f64 = velocity_gradient / hostTimeLeft(input_row);
        try expectApproxEqAbs(expected_gradient, _f64(row_gradients[row]), 1.0e-5 * (1.0 + @abs(expected_gradient)));
    }
    const chunk_raw: []f32 = try testing_allocator.alloc(f32, trainer.chunk_rows);
    defer testing_allocator.free(chunk_raw);
    try network_state.forward(chunk_inputs, chunk_raw);
    for (chunk_velocities, chunk_raw, 0..) |kit_velocity, raw_output, chunk_row| {
        const input_row: []const f32 = chunk_inputs[chunk_row * width ..][0..width];
        const velocity: f64 = hostVelocity(.landing, raw_output, input_row);
        try expectApproxEqAbs(velocity, _f64(kit_velocity), 1.0e-5 * (1.0 + @abs(velocity)));
    }
}

/// THE MEAN FLOW LEARNING CHECK's TRAINING: 192 batches of 16 steps - 3,072 steps, six times flow matching's, a jump
/// being slower to learn than an instant - at the page's rate.
const mean_flow_learning_batches: u32 = 192;
const mean_flow_learning_rate: f32 = 3.0e-3;
/// THE BARS ON THE ONE JUMP (the first run, Dec 19 - the twin seeded, so every run's the same): untrained 1.34, after
/// 3,072 steps 0.057, a 24th; along the way it falls unevenly, 0.18 at 512 steps, 0.13 at 2,048, 0.14 at 2,560. The
/// bars leave room for a change that moves the training's path, not for a network that ignores its jump: read at
/// h = 0 its one-jump line would be the instant's velocity at the noise, z - E[x], 0.5 from the map's (RMS over the
/// noise) - and a step whose tangent is u itself, not u', ended at 3.77, worse than untrained (seen to fail, Dec 19).
const learned_jump_share_bar: f64 = 0.15;
const learned_jump_gap_bar: f64 = 0.2;
/// And on the field at h = 0, which the rows of flow matching - half the batch - teach as S2's do: 1.52 untrained,
/// 0.153 after 3,072 steps.
const learned_mean_flow_field_bar: f64 = 0.25;

/// THE ONE JUMP's GAP: the K = 1 line of the field - the network's average velocity over the whole way, from the noise
/// at each column's place, in the page's convention - against the exact one, z - T(z), T the transport map
/// (`exact.Tables.transportMap`): the RMS of their difference over the columns, each weighted by the noise's density.
fn oneJumpGap(field: []const f32, tables: *const exact.Tables) f64 {
    const line: usize = network.firstJumpLine(.one);
    const line_velocities: []const f32 = field[line * exact.columns ..][0..exact.columns];
    var weighted_square_sum: f64 = 0.0;
    var weight_sum: f64 = 0.0;
    for (line_velocities, 0..) |line_velocity, column_index| {
        const x: f64 = exact.columnX(column_index);
        const gap: f64 = _f64(line_velocity) - (x - tables.transportMap(x));
        const density: f64 = exp(-0.5 * x * x);
        weighted_square_sum += density * gap * gap;
        weight_sum += density;
    }
    return sqrt(weighted_square_sum / weight_sum);
}

/// Every chunk of the field read once, on the weights as they are.
fn readTheWholeField(trainer: *network.Trainer, out_field: []f32) !void {
    for (0..trainer.chunkCount()) |_| {
        try readChunk(trainer, trainer.recordBatch(0), out_field);
    }
}

/// A GAUSSIAN DRAWN AWAY FROM THE NOISE, N(1, 0.5^2): its map T(z) = 1 + z / 2 moves every particle, and its
/// posterior has one mode - where iMF's weight does not lean (the plan's 1.6) and the map has no cliff. (On the two
/// bumps, at c = 0.01, the field at h = 0 stays near 0.8 from the exact one: the lean, which the page shows.)
fn movedGaussian() !target.Mixture {
    var drawing: target.Drawing = .twoBumps();
    const mean: f64 = 1.0;
    const spread: f64 = 0.5;
    for (&drawing.heights, 0..) |*height, sample_index| {
        const standard: f64 = (target.sampleX(sample_index) - mean) / spread;
        height.* = exp(-0.5 * standard * standard);
    }
    drawing.version +%= 1;
    return target.Mixture.of(drawing) orelse error.NothingDrawn;
}

test "zimrnum_flow network learning: iMF on N(1, 0.5^2), its one jump nears the map T(z) = 1 + z / 2" {
    // iMF as the panel sets it - half the rows jumping, c = 0.01 - at the page's rate: what its one jump from the
    // noise lands on, against the transport map from the exact tables (`exact.Tables.transportMap`), and its field at
    // h = 0 against the exact field - each against the untrained network's and under a bar.
    const mixture: target.Mixture = try movedGaussian();
    const quantile_table: target.QuantileTable = .of(mixture);
    const tables: *exact.Tables = try freshTables(mixture);
    defer testing_allocator.destroy(tables);
    var settings: network.Settings = mean_flow_settings;
    settings.rate = mean_flow_learning_rate;
    var pipe: network.Pipe = .initCpu();
    defer pipe.deinit();
    var trainer: network.Trainer = try .init(testing_allocator, &pipe, settings, network.most_chunk_rows);
    defer trainer.deinit();
    trainer.setTable(&quantile_table);
    const field: []f32 = try testing_allocator.alloc(f32, network.most_field_rows);
    defer testing_allocator.free(field);
    try readTheWholeField(&trainer, field);
    const untrained_jump_gap: f64 = oneJumpGap(field, tables);
    for (0..mean_flow_learning_batches) |_| {
        _ = trainer.recordBatch(steps_per_batch);
    }
    try readTheWholeField(&trainer, field);
    const learned_jump_gap: f64 = oneJumpGap(field, tables);
    const learned_field_gap: f64 = network.fieldGap(field[0..network.grid_rows], tables);
    try expectApproxEqAbs(0.0, learned_jump_gap / untrained_jump_gap, learned_jump_share_bar);
    try expectApproxEqAbs(0.0, learned_jump_gap, learned_jump_gap_bar);
    try expectApproxEqAbs(0.0, learned_field_gap, learned_mean_flow_field_bar);
}

/// P-A's MEASUREMENT (the plan's 1.13, U8): batches between two readings, and readings in a run - 3,072 steps, the
/// mean flow learning check's.
const measure_batches_per_reading: u32 = 16;
const measure_readings: u32 = 12;

/// A MEAN FLOW THE MEASUREMENT TRAINS: its method and its knobs.
const MeasuredMeanFlow = struct {
    name: []const u8,
    method: network.Method,
    knobs: network.Method.PapersKnobs,
};

test "zimrnum_flow measurement: P-A - each mean flow's loss beside its one jump, as it learns" {
    // A MEASUREMENT, asserting nothing: no default step's filter reaches it - run it by name,
    // `zbuild test-zimrnum-flow-learning "-Dtest-filter=zimrnum_flow measurement"`. The check's small network at the
    // page's rate, by iMF and by the original MeanFlow with their papers' knobs, and MeanFlow at iMF's knobs (the
    // direction alone changed), on the two bumps - where the jump's stretch A is large over the gap - and on
    // N(1, 0.5^2), where A < 1 everywhere; every 256 steps, the loss - the mean of the batches' last steps' since the
    // reading before, unweighted, the page's - beside W1 of the page's 512 noises in one jump (the chart's rose line).
    const mixtures = [_]target.Mixture{ try twoBumpsMixture(), try movedGaussian() };
    const mixture_names = [_][]const u8{ "two bumps", "N(1, 0.5^2)" };
    const mean_flows = [_]MeasuredMeanFlow{
        .{ .name = "iMF", .method = .improved_mean_flow, .knobs = network.Method.improved_mean_flow.papersKnobs().? },
        .{
            .name = "MeanFlow",
            .method = .original_mean_flow,
            .knobs = network.Method.original_mean_flow.papersKnobs().?,
        },
        .{
            .name = "MeanFlow at iMF's knobs",
            .method = .original_mean_flow,
            .knobs = network.Method.improved_mean_flow.papersKnobs().?,
        },
    };
    const step_field: *particles.StepField = try testing_allocator.create(particles.StepField);
    defer testing_allocator.destroy(step_field);
    var starts: [particles.measure_start_count]f64 = undefined;
    particles.measureStarts(&starts);
    var scratch: [particles.measure_start_count]f64 = undefined;
    const field: []f32 = try testing_allocator.alloc(f32, network.most_field_rows);
    defer testing_allocator.free(field);
    for (mixtures, mixture_names) |mixture, mixture_name| {
        const quantile_table: target.QuantileTable = .of(mixture);
        const tables: *exact.Tables = try freshTables(mixture);
        defer testing_allocator.destroy(tables);
        for (mean_flows) |mean_flow| {
            var settings: network.Settings = mean_flow_settings;
            settings.method = mean_flow.method;
            settings.rate = mean_flow_learning_rate;
            settings.jump_share = mean_flow.knobs.jump_share;
            settings.loss_floor_log10 = mean_flow.knobs.loss_floor_log10;
            var pipe: network.Pipe = .initCpu();
            defer pipe.deinit();
            var trainer: network.Trainer = try .init(testing_allocator, &pipe, settings, network.most_chunk_rows);
            defer trainer.deinit();
            trainer.setTable(&quantile_table);
            try readTheWholeField(&trainer, field);
            network.jumpFieldFromLines(field, .one, step_field);
            const untrained_jump: f64 = particles.distanceAfterSteps(step_field, &starts, tables, &scratch);
            std.debug.print("\n{s}, {s}: untrained one jump {d:.4}\n", .{
                mixture_name,
                mean_flow.name,
                untrained_jump,
            });
            for (0..measure_readings) |reading_index| {
                var loss_sum: f64 = 0.0;
                for (0..measure_batches_per_reading) |_| {
                    _ = trainer.recordBatch(steps_per_batch);
                    loss_sum += try readLoss(&trainer);
                }
                try readTheWholeField(&trainer, field);
                network.jumpFieldFromLines(field, .one, step_field);
                const one_jump: f64 = particles.distanceAfterSteps(step_field, &starts, tables, &scratch);
                const steps_taken: usize = (reading_index + 1) * measure_batches_per_reading * steps_per_batch;
                const loss: f64 = loss_sum / _f64(measure_batches_per_reading);
                std.debug.print("  {d:5} steps  loss {d:8.3}  one jump {d:.4}\n", .{ steps_taken, loss, one_jump });
            }
        }
    }
}

/// P-A's DRIFT, A SETTING THE MEASUREMENT TRAINS iMF AT: its floor c's log10, its rate, and its readings, every 256
/// steps.
const DriftSetting = struct {
    name: []const u8,
    loss_floor_log10: f32,
    rate: f32,
    readings: u32,
};

/// THE TRIANGLE's ERROR OVER A BAND OF JUMPS: the RMS of its cells' errors (`network.triangleErrors`) whose jump, in
/// sixteenths, lies from `fewest_steps` to `most_steps` - the short jumps beside the diagonal, or the long ones near
/// the one jump.
fn triangleBandError(
    cell_errors: *const [network.triangle_cells]f64,
    fewest_steps: u32,
    most_steps: u32,
) f64 {
    var square_sum: f64 = 0.0;
    var cell_count: usize = 0;
    for (cell_errors, 0..) |cell_error, cell_index| {
        const cell: network.TriangleCell = network.triangleCell(@intCast(cell_index));
        const jump_steps: u32 = cell.time_step - cell.landing_step;
        const is_in_the_band: bool = jump_steps >= fewest_steps and jump_steps <= most_steps;
        if (!is_in_the_band) {
            continue;
        }
        square_sum += cell_error * cell_error;
        cell_count += 1;
    }
    return sqrt(square_sum / _f64(cell_count));
}

/// THE TRIANGLE's JUMPS OF ONE SIXTEENTH, BY START TIME, printed: the error of the cell from t = k / 16 back to
/// (k - 1) / 16, for k = 1 to 16 - where along the board the short jumps' error lives, by the data or by the noise.
fn printOneSixteenthJumps(cell_errors: *const [network.triangle_cells]f64) void {
    std.debug.print("    one-sixteenth jumps, t from 1/16 to 1:", .{});
    for (1..network.triangle_steps + 1) |time_step| {
        const start_step: u32 = @intCast(time_step);
        const cell_index: u32 = network.triangleCellIndex(start_step - 1, start_step);
        std.debug.print(" {d:.2}", .{cell_errors[cell_index]});
    }
    std.debug.print("\n", .{});
}

test "zimrnum_flow measurement: P-A's drift - iMF's one jump on the two bumps, at its c and rate and others" {
    // A MEASUREMENT, asserting nothing, run by name: `zbuild test-zimrnum-flow-learning
    // "-Dtest-filter=zimrnum_flow measurement: P-A's drift"`. U8 found every method's one jump on the two bumps
    // improving for about 768 steps and then drifting back up. iMF on the two bumps, P-A's network and steps, at its
    // paper's floor c = 0.01 and rate 3e-3 - the drift's own setting - then c = 1 and c = 10^4 (plain squared error,
    // where the weight's lean toward the heavier bump is gone, the plan's 1.6) - for three times the steps, whether
    // its long jumps are lost later - and its c at a third of the rate for three times the steps: as far as the
    // rate's run goes, if the drift is a matter of how far it has learned. Every 256 steps: the loss, the one jump's
    // W1, and the triangle's error over the short jumps (a sixteenth or two) and the long ones (half the board and
    // more) - whether the long jumps are lost while the short ones gain; at the end, the one-sixteenth jumps' errors
    // along t, where the lean should sit.
    const settings_measured = [_]DriftSetting{
        .{
            .name = "iMF, c 0.01, rate 3e-3 (its paper's)",
            .loss_floor_log10 = -2.0,
            .rate = 3.0e-3,
            .readings = measure_readings,
        },
        .{ .name = "iMF, c 1, rate 3e-3", .loss_floor_log10 = 0.0, .rate = 3.0e-3, .readings = measure_readings },
        .{
            .name = "iMF, c 10^4 (plain squares), rate 3e-3, three times the steps",
            .loss_floor_log10 = 4.0,
            .rate = 3.0e-3,
            .readings = 3 * measure_readings,
        },
        .{
            .name = "iMF, c 0.01, rate 1e-3, three times the steps",
            .loss_floor_log10 = -2.0,
            .rate = 1.0e-3,
            .readings = 3 * measure_readings,
        },
    };
    const mixture: target.Mixture = try twoBumpsMixture();
    const quantile_table: target.QuantileTable = .of(mixture);
    const tables: *exact.Tables = try freshTables(mixture);
    defer testing_allocator.destroy(tables);
    const triangle: *network.TrianglePlaces = try testing_allocator.create(network.TrianglePlaces);
    defer testing_allocator.destroy(triangle);
    triangle.* = .of(tables);
    var start_places: [network.triangle_start_place_count]f32 = undefined;
    triangle.startPlaces(&start_places);
    const step_field: *particles.StepField = try testing_allocator.create(particles.StepField);
    defer testing_allocator.destroy(step_field);
    var starts: [particles.measure_start_count]f64 = undefined;
    particles.measureStarts(&starts);
    var scratch: [particles.measure_start_count]f64 = undefined;
    const field: *[network.most_field_rows]f32 = try testing_allocator.create([network.most_field_rows]f32);
    defer testing_allocator.destroy(field);
    var cell_errors: [network.triangle_cells]f64 = undefined;
    const short_jump_most_steps: u32 = 2;
    const long_jump_fewest_steps: u32 = network.triangle_steps / 2;
    for (settings_measured) |measured| {
        var settings: network.Settings = mean_flow_settings;
        settings.method = .improved_mean_flow;
        settings.rate = measured.rate;
        settings.jump_share = network.imf_jump_share;
        settings.loss_floor_log10 = measured.loss_floor_log10;
        var pipe: network.Pipe = .initCpu();
        defer pipe.deinit();
        var trainer: network.Trainer = try .init(testing_allocator, &pipe, settings, network.most_chunk_rows);
        defer trainer.deinit();
        trainer.setTable(&quantile_table);
        trainer.setTriangleStartPlaces(&start_places);
        std.debug.print("\n{s}\n", .{measured.name});
        for (0..measured.readings) |reading_index| {
            var loss_sum: f64 = 0.0;
            for (0..measure_batches_per_reading) |_| {
                _ = trainer.recordBatch(steps_per_batch);
                loss_sum += try readLoss(&trainer);
            }
            try readTheWholeField(&trainer, field);
            network.jumpFieldFromLines(field, .one, step_field);
            const one_jump: f64 = particles.distanceAfterSteps(step_field, &starts, tables, &scratch);
            network.triangleErrors(field, triangle, &cell_errors);
            const short_jumps: f64 = triangleBandError(&cell_errors, 1, short_jump_most_steps);
            const long_jumps: f64 = triangleBandError(&cell_errors, long_jump_fewest_steps, network.triangle_steps);
            const steps_taken: usize = (reading_index + 1) * measure_batches_per_reading * steps_per_batch;
            const loss: f64 = loss_sum / _f64(measure_batches_per_reading);
            std.debug.print("  {d:5} steps  loss {d:8.3}  one jump {d:.4}  short jumps {d:.4}  long jumps {d:.4}\n", .{
                steps_taken,
                loss,
                one_jump,
                short_jumps,
                long_jumps,
            });
        }
        printOneSixteenthJumps(&cell_errors);
    }
}

test "zimrnum_flow network: the rows' times under iMF - the jump rows' start law against draws of it" {
    // A mean flow's jump row starts at the earlier of two draws sigmoid(0.4 + N(0, 1)) (`zn_mlp.meanFlowRow`). The
    // weights the loss's floor averages over (`network.rowTimeWeights`) put the jump rows' share there - so at a share
    // of 1 their mean start must be the draws' own: 200,000 pairs drawn here, with std's generator, against the
    // weights' mean over the rows. Under flow matching the weights are the trapezoid's, uniform in time.
    var settings: network.Settings = mean_flow_settings;
    settings.jump_share = 1.0;
    var weights: [exact.time_rows]f64 = undefined;
    network.rowTimeWeights(settings, &weights);
    var weight_sum: f64 = 0.0;
    var weighted_start: f64 = 0.0;
    for (weights, 0..) |weight, row_index| {
        weight_sum += weight;
        weighted_start += weight * network.kitTime(exact.rowTime(row_index));
    }
    try expectApproxEqAbs(1.0, weight_sum, 1.0e-12);
    var generator: Random.DefaultPrng = .init(19);
    const random: Random = generator.random();
    const draw_count: usize = 200_000;
    var start_sum: f64 = 0.0;
    for (0..draw_count) |_| {
        const first: f64 = 1.0 / (1.0 + exp(-(0.4 + random.floatNorm(f64))));
        const second: f64 = 1.0 / (1.0 + exp(-(0.4 + random.floatNorm(f64))));
        start_sum += @min(first, second);
    }
    // The draws' mean scatters by about 4e-4; the 65 rows' quadrature of the law errs by a little more.
    try expectApproxEqAbs(start_sum / _f64(draw_count), weighted_start, 3.0e-3);
    network.rowTimeWeights(check_settings, &weights);
    for (weights, 0..) |weight, row_index| {
        const is_end_row: bool = row_index == 0 or row_index == exact.step_rows;
        const trapezoid_share: f64 = if (is_end_row) 0.5 else 1.0;
        try expectEqual(trapezoid_share / _f64(exact.step_rows), weight);
    }
}

test "zimrnum_flow network: the probe's reading - u to r from the chord's lines, v at and after r, du/dt on its path" {
    // A made-up field, each line known: the grid's v = 0.5 + 0.1 z; the chord's lines u = 0.3 t + 0.2 z, read for a
    // chord ending on row 40 (r = 0.375); the jumps' block NaN, never to be read. Both are straight in t and z, so the
    // reading's straight lines between rows and columns are exact, and so is the difference along the path:
    // du/dt = 0.3 + 0.2 dz/dt = 0.3 + 0.2 v^. Before r the chord's lines are read; at and after r, v.
    const field: *[network.most_field_rows]f32 = try testing_allocator.create([network.most_field_rows]f32);
    defer testing_allocator.destroy(field);
    @memset(field, nan(f32));
    for (0..exact.step_rows) |step_row| {
        const time: f64 = exact.rowTime(step_row);
        for (0..exact.columns) |column_index| {
            const place: f64 = exact.columnX(column_index);
            field[step_row * exact.columns + column_index] = @floatCast(0.5 + 0.1 * place);
            const chord_row: usize = network.first_chord_line + step_row;
            field[chord_row * exact.columns + column_index] = @floatCast(0.3 * time + 0.2 * place);
        }
    }
    const chord_end_row: u32 = 40;
    const landing_time: f64 = exact.rowTime(chord_end_row);
    const before_r: network.ProbePoint = .{ .time = 0.8, .place = 0.3, .landing_time = landing_time };
    const chord: network.NetworkChord = network.chordAt(field, chord_end_row, before_r);
    const velocity: f64 = 0.5 + 0.1 * before_r.place;
    const average_velocity: f64 = 0.3 * before_r.time + 0.2 * before_r.place;
    const rate_along_path: f64 = 0.3 + 0.2 * velocity;
    const chord_length: f64 = before_r.time - landing_time;
    try expectApproxEqAbs(velocity, chord.velocity, 1.0e-6);
    try expectApproxEqAbs(average_velocity, chord.average_velocity, 1.0e-6);
    try expectApproxEqAbs(rate_along_path, chord.rate_along_path, 1.0e-5);
    try expectApproxEqAbs(before_r.place - chord_length * average_velocity, chord.landing, 1.0e-6);
    try expectApproxEqAbs(before_r.place - before_r.time * average_velocity, chord.foot, 1.0e-6);
    try expectApproxEqAbs(average_velocity + chord_length * rate_along_path, chord.compound_velocity, 1.0e-5);
    // At and after r the network's u is its v: far past r, and between the end's row and the next - where a rule a
    // row off would read a chord line.
    const row_spacing: f64 = 1.0 / _f64(exact.step_rows);
    for ([2]f64{ 0.2, landing_time - 0.5 * row_spacing }) |time_after| {
        const place: f64 = -0.7;
        const after: f64 = network.fieldValueAt(field, chord_end_row, .{ time_after, place }, true);
        try expectApproxEqAbs(0.5 + 0.1 * place, after, 1.0e-6);
    }
    // And between the row before the end and the end's: half the chord line's u, half v.
    const time_across: f64 = landing_time + 0.5 * row_spacing;
    const across: f64 = network.fieldValueAt(field, chord_end_row, .{ time_across, 0.4 }, true);
    const chord_side: f64 = 0.3 * exact.rowTime(chord_end_row - 1) + 0.2 * 0.4;
    try expectApproxEqAbs(0.5 * (chord_side + (0.5 + 0.1 * 0.4)), across, 1.0e-6);
}

/// THE MIXTURE's MEAN AND VARIANCE: its atoms' first two moments, and one atom's width squared.
const MixtureMoments = struct {
    mean: f64,
    variance: f64,
};

fn mixtureMoments(mixture: target.Mixture) MixtureMoments {
    var first_moment: f64 = 0.0;
    var second_moment: f64 = 0.0;
    for (mixture.weights, 0..) |weight, atom_index| {
        const atom_x: f64 = target.sampleX(atom_index);
        first_moment += weight * atom_x;
        second_moment += weight * atom_x * atom_x;
    }
    const atom_variance: f64 = target.Mixture.atom_width * target.Mixture.atom_width;
    return .{ .mean = first_moment, .variance = second_moment - first_moment * first_moment + atom_variance };
}

/// THE DENOISER's GAP: a grid of velocities read as landings, x_hat = z - t v - the point each one's tangent meets at
/// t = 0 - against the Gaussian's denoiser in closed form (the plan's 9.10, U7),
/// E[x | z_t] = m + (1 - t) s^2 (z - (1 - t) m) / ((1 - t)^2 s^2 + t^2): the RMS of their difference over the cells,
/// each weighted by the path's density there, N((1 - t) m, (1 - t)^2 s^2 + t^2).
fn denoiserGap(grid: []const f32, moments: MixtureMoments) f64 {
    var weighted_square_sum: f64 = 0.0;
    var weight_sum: f64 = 0.0;
    for (0..exact.step_rows) |step_row| {
        const time: f64 = exact.rowTime(step_row);
        const data_share: f64 = 1.0 - time;
        const path_mean: f64 = data_share * moments.mean;
        const path_variance: f64 = data_share * data_share * moments.variance + time * time;
        for (0..exact.columns) |column_index| {
            const place: f64 = exact.columnX(column_index);
            const landing: f64 = place - time * _f64(grid[step_row * exact.columns + column_index]);
            const denoised: f64 = moments.mean + data_share * moments.variance * (place - path_mean) / path_variance;
            const gap: f64 = landing - denoised;
            const standard: f64 = (place - path_mean) / sqrt(path_variance);
            const density: f64 = exp(-0.5 * standard * standard) / sqrt(path_variance);
            weighted_square_sum += density * gap * gap;
            weight_sum += density;
        }
    }
    return sqrt(weighted_square_sum / weight_sum);
}

/// A LANDING NETWORK's LOSS and the bar on its denoiser's gap after the learning check's steps.
const LandingLossBar = struct {
    loss_on: network.LossOn,
    learned_gap_bar: f64,
};

/// THE LANDING NETWORK's LEARNING CHECK (the first runs, Dec 19 - the twin seeded, so every run's the same), 512 steps
/// of the small network at flow matching's check's rate: the denoiser's gap untrained 1.368 - each loss's network
/// starts from the same weights - after 512 steps 0.060 under DynaFlow+'s loss, which compares the landing itself,
/// and 0.565 under JiT's, whose loss on velocities divides each row's landing error by t - the rows near the data, up
/// to 64 times, drown the rest (0.43 at 1,024 steps, 0.25 at 2,048). Each bar is its first run and a quarter more.
const landing_loss_bars = [2]LandingLossBar{
    .{ .loss_on = .landings, .learned_gap_bar = 0.075 },
    .{ .loss_on = .velocities, .learned_gap_bar = 0.71 },
};

test "zimrnum_flow network learning: a landing network on N(1, 0.5^2), its x-hat nears the denoiser E[x | z_t]" {
    // A landing network (the plan's 1.12, U7) under each of its two losses, 512 steps on N(1, 0.5^2) - drawn in the
    // check - from the same weights: its field, read as velocities on the machine, read back as landings,
    // x_hat = z - t v, against the Gaussian's denoiser in closed form (`denoiserGap`) - under the untrained network's
    // and under each loss's bar.
    const mixture: target.Mixture = try movedGaussian();
    const moments: MixtureMoments = mixtureMoments(mixture);
    const quantile_table: target.QuantileTable = .of(mixture);
    const grid: []f32 = try testing_allocator.alloc(f32, network.grid_rows);
    defer testing_allocator.free(grid);
    for (landing_loss_bars) |loss_bar| {
        var settings: network.Settings = check_settings;
        settings.output = .landing;
        settings.loss_on = loss_bar.loss_on;
        var pipe: network.Pipe = .initCpu();
        defer pipe.deinit();
        var trainer: network.Trainer = try .init(testing_allocator, &pipe, settings, network.most_chunk_rows);
        defer trainer.deinit();
        trainer.setTable(&quantile_table);
        for (0..trainer.chunkCount()) |_| {
            try readChunk(&trainer, trainer.recordBatch(0), grid);
        }
        const untrained_gap: f64 = denoiserGap(grid, moments);
        for (0..learning_batches) |_| {
            try readChunk(&trainer, trainer.recordBatch(steps_per_batch), grid);
        }
        const learned_gap: f64 = denoiserGap(grid, moments);
        try expect(learned_gap < untrained_gap);
        try expectApproxEqAbs(0.0, learned_gap, loss_bar.learned_gap_bar);
    }
}

/// THE ROWS KERNEL's CHECKS (`zn_mlp.line_flow_rows`, the plan's 10.7): a drawing's quantile table bent like a cubic,
/// x = c^3 + c / 2 over c from -1 to 1, so that every knot interval has a slope of its own; laid at acts 0, the rows
/// past it, their targets past the rows, and a sentinel in every place the kernel may write.
const pairing_knot_count: u32 = 1025;
const pairing_rows_at: u32 = 2048;
const pairing_seed: u32 = 2026;
const pairing_sentinel: f32 = -77.0;

fn pairingKnots() [pairing_knot_count]f32 {
    var knots: [pairing_knot_count]f32 = undefined;
    for (&knots, 0..) |*knot, knot_index| {
        const centred: f32 = 2.0 * _f32(knot_index) / _f32(pairing_knot_count - 1) - 1.0;
        knot.* = centred * centred * centred + 0.5 * centred;
    }
    return knots;
}

/// THE TABLE READ AT `share`, written out as the independent pairing defines it: straight between the two knots around
/// the share, in f32, as the kit's own read does.
fn tableAtShare(knots: *const [pairing_knot_count]f32, share: f32) f32 {
    const last_knot: u32 = pairing_knot_count - 1;
    const position: f32 = clamp01(share) * _f32(last_knot);
    const knot_at_or_below: u32 = @trunc(position);
    const lower_knot: u32 = @min(knot_at_or_below, last_knot - 1);
    const along: f32 = position - _f32(lower_knot);
    return knots[lower_knot] + (knots[lower_knot + 1] - knots[lower_knot]) * along;
}

/// THE ROWS THE KERNEL LAYS for `row_count` rows under the pairing word `pairing_word` and the seed `seed`, their
/// targets the data x1: copies, never the twin's buffers - each row's inputs [x_t | t | h], then each row's data, then
/// the row past the last and its target as the kernel left them.
fn laidPairs(
    knots: *const [pairing_knot_count]f32,
    row_count: u32,
    pairing_word: u32,
    seed: u32,
) ![]f32 {
    const width: u32 = network.input_count;
    const targets_at: u32 = pairing_rows_at + (row_count + 1) * width;
    const place_count: u32 = targets_at + row_count + 1;
    const host_acts: []f32 = try testing_allocator.alloc(f32, place_count);
    defer testing_allocator.free(host_acts);
    @memset(host_acts, pairing_sentinel);
    @memcpy(host_acts[0..pairing_knot_count], knots);
    var pipe: network.Pipe = .initCpu();
    defer pipe.deinit();
    pipe.element_count = place_count;
    pipe.upload(.acts, host_acts);
    pipe.params = .{
        .rows = row_count,
        .lat_seed = seed,
        .x_off = 0,
        .count = pairing_knot_count,
        .y_off = pairing_rows_at,
        .t_off = targets_at,
        .line_flow_sorted = pairing_word,
        .line_flow_target = 1,
    };
    pipe.run("line_flow_rows", row_count + 1);
    const acts: []const f32 = pipe.readLatest(.acts) orelse return error.NoReadback;
    const laid: []f32 = try testing_allocator.alloc(f32, (row_count + 1) * (width + 1));
    @memcpy(laid[0 .. (row_count + 1) * width], acts[pairing_rows_at..][0 .. (row_count + 1) * width]);
    @memcpy(laid[(row_count + 1) * width ..], acts[targets_at..][0 .. row_count + 1]);
    return laid;
}

/// Row `row`'s own draws under the checks' seed, as the kit draws them: its noise (sub-seed 7), its share of the
/// drawing's mass (8) and its time (9).
const OwnDraws = struct {
    noise: f32,
    share: f32,
    time: f32,
};

fn ownDraws(row: u32) OwnDraws {
    const draws: OwnDraws = .{
        .noise = zn_mlp.latGaussian(zn_mlp.latStepSeed(pairing_seed, 7), row, 0),
        .share = zn_mlp.latUniform(zn_mlp.latStepSeed(pairing_seed, 8), row),
        .time = zn_mlp.latUniform(zn_mlp.latStepSeed(pairing_seed, 9), row),
    };
    return draws;
}

/// A row and its own draws; two rows by their noises - a tie by row, as the kernel ranks them.
const OwnRow = struct {
    row: u32,
    draws: OwnDraws,
};

fn noiseIsBelow(_: void, left: OwnRow, right: OwnRow) bool {
    return left.draws.noise < right.draws.noise or (left.draws.noise == right.draws.noise and left.row < right.row);
}

test "zimrnum_flow network: the rows kernel pairs by rank within groups of B - one a group, the pairs at random" {
    // The plan's 10.7 (V5), against the pairs written out here from each row's own draws (`ownDraws`): under the
    // pairing word 0 each row's data is the table at its own share - the independent pairing, bit for bit; under
    // B = 16 and 64, a group's rows sorted by their noises take the group's own shares sorted, one each - every share
    // once, by rank. Every row's point on its own pair's line at its own time, its jump 0, all to the bit; a step of
    // 1,000 rows under 64 pairs its last 40 among themselves; and the row past the last is left as it was.
    const knots: [pairing_knot_count]f32 = pairingKnots();
    const width: usize = network.input_count;
    const Setting = struct { row_count: u32, pairing_word: u32, group_size: u32 };
    for ([_]Setting{
        .{ .row_count = 1024, .pairing_word = 0, .group_size = 1 },
        .{ .row_count = 1024, .pairing_word = 16, .group_size = 16 },
        .{ .row_count = 1024, .pairing_word = 64, .group_size = 64 },
        .{ .row_count = 1000, .pairing_word = 64, .group_size = 64 },
    }) |setting| {
        const laid: []f32 = try laidPairs(&knots, setting.row_count, setting.pairing_word, pairing_seed);
        defer testing_allocator.free(laid);
        const rows: usize = setting.row_count;
        const data_xs: []const f32 = laid[(rows + 1) * width ..];
        var group_start: usize = 0;
        while (group_start < rows) : (group_start += setting.group_size) {
            const group_end: usize = @min(group_start + setting.group_size, rows);
            var group_rows: [64]OwnRow = undefined;
            var group_shares: [64]f32 = undefined;
            const members: usize = group_end - group_start;
            for (group_rows[0..members], group_shares[0..members], group_start..) |*own_row, *share, row| {
                own_row.* = .{ .row = @intCast(row), .draws = ownDraws(@intCast(row)) };
                share.* = own_row.draws.share;
            }
            sortSlice(OwnRow, group_rows[0..members], {}, noiseIsBelow);
            sortSlice(f32, group_shares[0..members], {}, std.sort.asc(f32));
            for (group_rows[0..members], group_shares[0..members]) |own_row, share_of_its_rank| {
                const data: f32 = tableAtShare(&knots, share_of_its_rank);
                const row: usize = own_row.row;
                try expectEqual(data, data_xs[row]);
                const time: f32 = own_row.draws.time;
                try expectEqual((1.0 - time) * own_row.draws.noise + time * data, laid[row * width]);
                try expectEqual(time, laid[row * width + 1]);
                try expectEqual(@as(f32, 0.0), laid[row * width + 2]);
            }
        }
        for (laid[rows * width ..][0..width]) |left_alone| {
            try expectEqual(pairing_sentinel, left_alone);
        }
        try expectEqual(pairing_sentinel, data_xs[rows]);
    }
}

/// THE STEP's RANK CORRELATION UNDER MINIBATCH OT: noises and draws sorted together within groups of B, a step's pairs
/// keep Spearman's rho = (B - 1) / (B + 1) - within a group the ranks agree, and the k-th of B uniforms lies at
/// k / (B + 1) on average: 12 (E[(k / (B + 1))^2] - 1/4) over k from 1 to B. Measured Dec 20 over 16 seeds of 1,024
/// rows, its gap to that, RMS: 0.033 at B = 1 (1 / sqrt(1024)), 0.014 at 16, 0.007 at 64 - each bar five of those.
const RankBar = struct { pairing_word: u32, group_size: f64, gap_bar: f64 };
const rank_bars = [_]RankBar{
    .{ .pairing_word = 0, .group_size = 1.0, .gap_bar = 0.17 },
    .{ .pairing_word = 16, .group_size = 16.0, .gap_bar = 0.07 },
    .{ .pairing_word = 64, .group_size = 64.0, .gap_bar = 0.036 },
};

test "zimrnum_flow network: a step's pairs under minibatch OT keep the rank correlation (B - 1) / (B + 1)" {
    // The plan's 10.7: the pairs' order across a whole step of 1,024 rows - the noises against their partners - read by
    // the page's own Spearman (`particles.rankCorrelation`), against its closed form above: none at B = 1, the pairs
    // at random; 0.88 at 16; 0.97 at 64, nearly the sorted pairing's 1.
    const knots: [pairing_knot_count]f32 = pairingKnots();
    const landings: *particles.Landings = try testing_allocator.create(particles.Landings);
    defer testing_allocator.destroy(landings);
    const room: *particles.RankRoom = try testing_allocator.create(particles.RankRoom);
    defer testing_allocator.destroy(room);
    const rows: u32 = network.rows_per_step;
    for (rank_bars) |bar| {
        const laid: []f32 = try laidPairs(&knots, rows, bar.pairing_word, pairing_seed);
        defer testing_allocator.free(laid);
        const data_xs: []const f32 = laid[(rows + 1) * network.input_count ..];
        landings.clear();
        for (0..rows) |row| {
            landings.noises[row] = ownDraws(@intCast(row)).noise;
            landings.landed_xs[row] = data_xs[row];
        }
        landings.count = rows;
        const closed_form: f64 = (bar.group_size - 1.0) / (bar.group_size + 1.0);
        const rank_correlation: f64 = particles.rankCorrelation(landings, room);
        try expectApproxEqAbs(closed_form, rank_correlation, bar.gap_bar);
    }
}
