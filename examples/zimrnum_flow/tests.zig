//! examples/zimrnum_flow/tests.zig - THE CHECKS OF THE PAGE's PURE FILES (`src/notes/zimrnum_flow_plan.md`, 4.11), run
//! by `zig build test-zimrnum-flow`: built for the build's machine from the example's own files with `zm` alone, as
//! test-goban is, so nothing of the engine compiles. Each check's expected value comes from outside the code it checks
//! - a closed form, a number worked out by hand, or a second way of computing the same thing (claude.md, "A CHECK MUST
//! NOT TAKE ITS ANSWER FROM THE VALUE IT CHECKS"). In the papers' convention, as the files are (exact.zig's header): x
//! the data, e the noise, z_t = (1 - t) x + t e, the noise at t = 1 and the data at t = 0, the velocity e - x.

const std = @import("std");
const zm = @import("zm");
const counting = @import("counting.zig");
const exact = @import("exact.zig");
const particles = @import("particles.zig");
const target = @import("target.zig");

const Random = std.Random;
const sortSlice = std.mem.sort;
const expect = std.testing.expect;
const testing_allocator = std.testing.allocator;
const clamp = zm.clamp;
const _f64 = zm._f64;
const inf = zm.inf;
const pi = zm.pi;
const isNan = zm.isNan;
const sqrt = zm.sqrt;

const Drawing = target.Drawing;
const Mixture = target.Mixture;
const QuantileTable = target.QuantileTable;

/// The two bumps' mixture, which most checks read.
fn twoBumpsMixture() !Mixture {
    return Mixture.of(.twoBumps()) orelse error.NothingDrawn;
}

/// THE GAUSSIAN TARGET of the exact tables' checks, N(0.5, 0.3^2), drawn at the samples within six spreads of its mean:
/// a target whose every exact quantity has a closed form of its own. Its mixture is the drawn Gaussian widened by one
/// atom (the plan's 1.3), so its spread is sqrt(0.3^2 + sigma_d^2) - `gaussianSpread`.
const gaussian_mean: f64 = 0.5;
const drawn_spread: f64 = 0.3;

fn gaussianMixture() !Mixture {
    var drawing: Drawing = .{ .heights = undefined, .version = 1 };
    for (&drawing.heights, 0..) |*height, sample_index| {
        const standardised: f64 = (target.sampleX(sample_index) - gaussian_mean) / drawn_spread;
        const is_near_mean: bool = @abs(standardised) <= 6.0;
        height.* = if (is_near_mean) target.normalDensity(standardised) / drawn_spread else 0.0;
    }
    return Mixture.of(drawing) orelse error.NothingDrawn;
}

/// The Gaussian target's own spread, s: the drawn spread widened by one atom.
fn gaussianSpread() f64 {
    return sqrt(drawn_spread * drawn_spread + Mixture.atom_width * Mixture.atom_width);
}

/// The Gaussian target's path spread, z_t ~ N((1 - t) mu, sigma_t^2) with sigma_t = sqrt(t^2 + (1 - t)^2 s^2): the
/// noise's share and the target's, added as independent Gaussians - written here, apart from exact.zig.
fn gaussianPathSpread(time: f64) f64 {
    const spread: f64 = gaussianSpread();
    return sqrt(time * time + (1.0 - time) * (1.0 - time) * spread * spread);
}

/// The exact tables of `mixture`, every row fresh, on the heap: 400 KB, more than a test's stack should hold.
fn freshTables(mixture: Mixture) !*exact.Tables {
    const tables: *exact.Tables = try testing_allocator.create(exact.Tables);
    tables.* = .{ .rows = undefined, .row_versions = @splat(null), .next_row = 0 };
    while (tables.refreshStalestRow(mixture)) {}
    return tables;
}

/// v at row `row_index`, read straight between the table's two columns around x.
fn tableVelocity(tables: *const exact.Tables, row_index: usize, x: f64) f64 {
    const last_column: f64 = _f64(exact.columns - 1);
    const position: f64 = clamp((x - target.lowest_x) / exact.column_spacing, 0.0, last_column);
    const left_column: usize = @min(zm.floori(usize, position), exact.columns - 2);
    const along: f64 = position - _f64(left_column);
    const velocities: *const [exact.columns]f64 = &tables.rows[row_index].velocities;
    return velocities[left_column] + (velocities[left_column + 1] - velocities[left_column]) * along;
}

/// Exact tables with their first and last rows alone, the noise's t = 1 and the data's t = 0 - all that one step, one
/// jump and the readout read - on the heap.
fn endRowsTables(mixture: Mixture) !*exact.Tables {
    const tables: *exact.Tables = try testing_allocator.create(exact.Tables);
    tables.* = .{ .rows = undefined, .row_versions = @splat(null), .next_row = 0 };
    exact.computeRow(mixture, 1.0, &tables.rows[0]);
    exact.computeRow(mixture, 0.0, &tables.rows[exact.step_rows]);
    return tables;
}

/// THE CLOUD ON `field` FOR TWO CROSSINGS, every particle landed at least once, its steps' noise at `noise_scale` (the
/// plan's 10.4.2) - on the heap: 160 KB.
fn crossTwiceWithNoise(field: *const particles.StepField, noise_scale: f64) !*particles.Cloud {
    const cloud: *particles.Cloud = try testing_allocator.create(particles.Cloud);
    const no_landings: particles.Landings = .{
        .noises = undefined,
        .landed_xs = undefined,
        .count = 0,
        .next_index = 0,
    };
    cloud.* = .{ .particles = undefined, .landings = no_landings };
    var generator: Random.DefaultPrng = .init(7);
    cloud.restart(field, noise_scale, generator.random(), 0.0);
    cloud.advance(field, noise_scale, generator.random(), 2.0 * particles.crossing_seconds);
    return cloud;
}

/// THE CLOUD ON `field` FOR TWO CROSSINGS without noise.
fn crossTwice(field: *const particles.StepField) !*particles.Cloud {
    return crossTwiceWithNoise(field, 0.0);
}

/// An empty step field, on the heap: 128 KB.
fn emptyStepField() !*particles.StepField {
    const field: *particles.StepField = try testing_allocator.create(particles.StepField);
    field.* = .{ .step_count = 0, .velocities = undefined };
    return field;
}

/// Where a particle at `start_x` on row `first_row` (an even one) lands, carried by the table's velocity, dz/dt = v, by
/// RK4 from that row's time back to 0 - each step two rows long, so that its middle is a row of its own, and negative:
/// the time runs back.
fn landingByRk4From(tables: *const exact.Tables, first_row: usize, start_x: f64) f64 {
    const time_step: f64 = -2.0 / _f64(exact.step_rows);
    var x: f64 = start_x;
    var row_index: usize = first_row;
    while (row_index < exact.step_rows) : (row_index += 2) {
        const start_slope: f64 = tableVelocity(tables, row_index, x);
        const middle_slope: f64 = tableVelocity(tables, row_index + 1, x + 0.5 * time_step * start_slope);
        const middle_slope_again: f64 = tableVelocity(tables, row_index + 1, x + 0.5 * time_step * middle_slope);
        const end_slope: f64 = tableVelocity(tables, row_index + 2, x + time_step * middle_slope_again);
        x += time_step * (start_slope + 2.0 * middle_slope + 2.0 * middle_slope_again + end_slope) / 6.0;
    }
    return x;
}

test "the two bumps hold a mass of 1 and a mean of 0.51, in the gap between them" {
    const drawing: Drawing = .twoBumps();
    var area: f64 = 0.0;
    var tallest: f64 = 0.0;
    for (drawing.heights) |height| {
        area += height * target.sample_spacing;
        tallest = @max(tallest, height);
    }
    // Both bumps lie more than seven spreads inside the board, so what its ends cut off is under 1e-11.
    try expect(@abs(area - 1.0) < 1.0e-6);
    const mixture: Mixture = try twoBumpsMixture();
    // 0.3 x -1.8 + 0.7 x 1.5, worked out by hand.
    try expect(@abs(mixture.mean() - 0.51) < 1.0e-6);
    const height_at_mean: f64 = drawing.heights[target.nearestSample(0.51)];
    try expect(height_at_mean < 0.01 * tallest);
}

test "the mixture's cumulative, summed over the atoms near each point, is its sum over every atom" {
    const mixture: Mixture = try twoBumpsMixture();
    for (0..901) |point_index| {
        const x: f64 = -4.5 + 0.01 * _f64(point_index);
        var over_every_atom: f64 = 0.0;
        for (mixture.weights, 0..) |weight, atom_index| {
            const standardised: f64 = (x - target.sampleX(atom_index)) / Mixture.atom_width;
            over_every_atom += weight * target.normalCumulative(standardised);
        }
        try expect(@abs(mixture.cumulative(x) - over_every_atom) < 1.0e-12);
    }
}

test "every knot of the quantile table sits where the mixture's cumulative reaches its share" {
    const mixture: Mixture = try twoBumpsMixture();
    const table: QuantileTable = .of(mixture);
    const last_knot: usize = target.quantile_knot_count - 1;
    // The ends are the support's: the cumulative is all but 0 at the first and all but 1 at the last.
    try expect(mixture.cumulative(table.knots[0]) < 1.0e-9);
    try expect(mixture.cumulative(table.knots[last_knot]) > 1.0 - 1.0e-9);
    // Inside, each knot within 1e-5 of its share - where a knot one sweep step off would miss it by up to the
    // drawing's tallest height times the step, about 2e-3 - and never before the knot below it.
    for (1..last_knot) |knot_index| {
        const share: f64 = _f64(knot_index) / _f64(last_knot);
        try expect(@abs(mixture.cumulative(table.knots[knot_index]) - share) < 1.0e-5);
        try expect(table.knots[knot_index] >= table.knots[knot_index - 1]);
    }
}

test "a draw is the quantile table read straight between two knots, clamped to its ends" {
    const mixture: Mixture = try twoBumpsMixture();
    const table: QuantileTable = .of(mixture);
    const last_knot: usize = target.quantile_knot_count - 1;
    const knot_span: f64 = 1.0 / _f64(last_knot);
    // A share of exactly knot k's draws knot k; halfway to the next knot's, halfway between the two.
    for ([_]usize{ 0, 1, 300, 512, 1023 }) |knot_index| {
        const knot_share: f64 = _f64(knot_index) * knot_span;
        const halfway_x: f64 = 0.5 * (table.knots[knot_index] + table.knots[knot_index + 1]);
        try expect(@abs(table.draw(knot_share) - table.knots[knot_index]) < 1.0e-12);
        try expect(@abs(table.draw(knot_share + 0.5 * knot_span) - halfway_x) < 1.0e-12);
    }
    // At or past either end, that end.
    try expect(@abs(table.draw(1.0) - table.knots[last_knot]) < 1.0e-12);
    try expect(@abs(table.draw(1.5) - table.knots[last_knot]) < 1.0e-12);
    try expect(table.draw(-0.5) == table.knots[0]);
}

test "a stroke sets the samples between its ends on its straight line, clamped to 0 and the tallest height" {
    const two_bumps: Drawing = .twoBumps();
    var drawing: Drawing = two_bumps;
    // From (-1, 0.5) to (1, 1.5): the line's height is 0.5 + (x + 1) / 2 - past the tallest height from x = 0 on.
    drawing.paintSegment(.{ .x = -1.0, .height = 0.5 }, .{ .x = 1.0, .height = 1.5 });
    const first_index: usize = target.nearestSample(-1.0);
    const last_index: usize = target.nearestSample(1.0);
    // The two end samples sit within half a spacing of the stroke's ends, where it clamps; between them, the line.
    for (first_index + 1..last_index) |sample_index| {
        const line_height: f64 = 0.5 + 0.5 * (target.sampleX(sample_index) + 1.0);
        const expected_height: f64 = clamp(line_height, 0.0, target.largest_height);
        try expect(@abs(drawing.heights[sample_index] - expected_height) < 1.0e-12);
    }
    // Just outside the stroke, the two bumps as they were; and the version has moved on.
    try expect(drawing.heights[first_index - 1] == two_bumps.heights[first_index - 1]);
    try expect(drawing.heights[last_index + 1] == two_bumps.heights[last_index + 1]);
    try expect(drawing.version != two_bumps.version);
}

test "at t = 1 the exact row is the noise's own, and its velocity z - E[x] - one Euler step lands on the mean" {
    const mixture: Mixture = try twoBumpsMixture();
    var row: exact.Row = undefined;
    exact.computeRow(mixture, 1.0, &row);
    // E[x], summed here from the weights rather than read from the row. z_1 is the noise itself, which knows nothing
    // of the data, so E[e - x | z_1 = z] = z - E[x]: one step back to t = 0, z - v, lands on E[x].
    var mean_by_hand: f64 = 0.0;
    for (mixture.weights, 0..) |weight, atom_index| {
        mean_by_hand += weight * target.sampleX(atom_index);
    }
    for (0..exact.columns) |column_index| {
        const x: f64 = exact.columnX(column_index);
        try expect(@abs(row.densities[column_index] - target.normalDensity(x)) < 1.0e-12);
        try expect(@abs(row.cumulatives[column_index] - target.normalCumulative(x)) < 1.0e-12);
        try expect(@abs(row.velocities[column_index] - (x - mean_by_hand)) < 1.0e-9);
    }
}

test "the exact velocity is -d_t F / p by central differences in t, wherever the path has mass" {
    // Why: the mass left of z changes only by what crosses z, p v a unit of time, so d_t F_t(z) = -p_t(z) v(z, t) -
    // the continuity equation, integrated up to z. A second road to v, apart from `computeRow`'s posterior mean.
    const mixture: Mixture = try twoBumpsMixture();
    // The step's own error is under 1e-5 here. zimrmath's erfc is good to 1.2e-7 and smooth in its argument, which
    // moves the difference by about 2e-4 at most where the density is 0.05.
    const time_step: f64 = 1.0e-4;
    for ([_]f64{ 0.1, 0.3, 0.5, 0.7, 0.9 }) |time| {
        var row: exact.Row = undefined;
        var earlier_row: exact.Row = undefined;
        var later_row: exact.Row = undefined;
        exact.computeRow(mixture, time, &row);
        exact.computeRow(mixture, time - time_step, &earlier_row);
        exact.computeRow(mixture, time + time_step, &later_row);
        for (0..exact.columns) |column_index| {
            const density: f64 = row.densities[column_index];
            const has_mass: bool = density > 0.05;
            if (!has_mass) {
                continue;
            }
            const cumulative_change: f64 = later_row.cumulatives[column_index] - earlier_row.cumulatives[column_index];
            const velocity_from_cumulative: f64 = -cumulative_change / (2.0 * time_step) / density;
            try expect(@abs(row.velocities[column_index] - velocity_from_cumulative) < 1.0e-3);
        }
    }
}

test "a Gaussian target's exact paths, jumps and velocity follow its closed forms to its affine transport map" {
    const mixture: Mixture = try gaussianMixture();
    const tables: *exact.Tables = try freshTables(mixture);
    defer testing_allocator.destroy(tables);
    const spread: f64 = gaussianSpread();
    // The iso-quantile line of the noise e is (1 - t) mu + sigma_t e at every row: its rank kept (the plan's 1.2). The
    // columns' straight lines between them cost up to 1e-3 where the path is narrowest.
    for ([_]f64{ -1.5, -0.5, 0.0, 0.7, 1.2 }) |noise| {
        const share: f64 = target.normalCumulative(noise);
        for (&tables.rows, 0..) |*row, row_index| {
            const time: f64 = exact.rowTime(row_index);
            const expected_x: f64 = (1.0 - time) * gaussian_mean + gaussianPathSpread(time) * noise;
            try expect(@abs(exact.quantileOfRow(row, share) - expected_x) < 2.0e-3);
        }
        // Carried by the velocity alone, the same noise lands on the transport map T(e) = mu + s e.
        try expect(@abs(landingByRk4From(tables, 0, noise) - (gaussian_mean + spread * noise)) < 1.0e-3);
    }
    // One jump from t = 1 to 0 lands on T; one from row 16, t = 3/4, to row 48, t = 1/4, keeps its standardised place.
    const half_jump_start: f64 = 0.75;
    const half_jump_end: f64 = 0.25;
    for (0..exact.columns) |column_index| {
        const x: f64 = exact.columnX(column_index);
        const is_in_bulk: bool = @abs(x) <= 2.0;
        if (is_in_bulk) {
            const whole_jump: f64 = tables.jumpLanding(0, exact.step_rows, column_index);
            try expect(@abs(whole_jump - (gaussian_mean + spread * x)) < 2.0e-3);
        }
        const start_center: f64 = (1.0 - half_jump_start) * gaussian_mean;
        const standardised: f64 = (x - start_center) / gaussianPathSpread(half_jump_start);
        const is_in_start_bulk: bool = @abs(standardised) <= 2.0;
        if (is_in_start_bulk) {
            const half_jump: f64 = tables.jumpLanding(16, 48, column_index);
            const end_center: f64 = (1.0 - half_jump_end) * gaussian_mean;
            const expected_landing: f64 = end_center + gaussianPathSpread(half_jump_end) * standardised;
            try expect(@abs(half_jump - expected_landing) < 2.0e-3);
        }
    }
}

test "a Gaussian target's loss floor is the integral over t of its conditional variance" {
    const mixture: Mixture = try gaussianMixture();
    const tables: *exact.Tables = try freshTables(mixture);
    defer testing_allocator.destroy(tables);
    const spread: f64 = gaussianSpread();
    // Var(e - x | z_t) = 1 + s^2 - (t - (1 - t) s^2)^2 / sigma_t^2 for a Gaussian target, integrated by Simpson's
    // rule over 1,000 steps. The tables' trapezoid over 64 rows, and the noise's tails past the board, which they
    // leave out, keep the two about 2e-4 apart.
    const step_count: usize = 1000;
    var simpson_sum: f64 = 0.0;
    for (0..step_count + 1) |step_index| {
        const time: f64 = _f64(step_index) / _f64(step_count);
        const covariance: f64 = time - (1.0 - time) * spread * spread;
        const path_spread: f64 = gaussianPathSpread(time);
        const conditional_variance: f64 = 1.0 + spread * spread - covariance * covariance / (path_spread * path_spread);
        const is_end: bool = step_index == 0 or step_index == step_count;
        const is_odd: bool = step_index % 2 == 1;
        const simpson_weight: f64 = if (is_end) 1.0 else if (is_odd) 4.0 else 2.0;
        simpson_sum += simpson_weight * conditional_variance;
    }
    const integral: f64 = simpson_sum / (3.0 * _f64(step_count));
    try expect(@abs(tables.lossFloor(mixture) - integral) < 1.0e-3);
}

test "one Euler step of the exact field lands every particle on E[x]: a spike, W1 from the drawing as E|X - E[x]|" {
    const mixture: Mixture = try twoBumpsMixture();
    const tables: *exact.Tables = try endRowsTables(mixture);
    defer testing_allocator.destroy(tables);
    const field: *particles.StepField = try testing_allocator.create(particles.StepField);
    defer testing_allocator.destroy(field);
    field.* = .{ .step_count = 0, .velocities = undefined };
    particles.fieldFromExact(tables, .one, .velocity, field);
    const cloud: *particles.Cloud = try crossTwice(field);
    defer testing_allocator.destroy(cloud);
    // E[x], and the spike's distance to the drawing, E|X - E[x]|, summed here from the atoms: no atom sits within a
    // width of the gap, so each one's own spread changes it by nothing worth counting.
    var mean_by_hand: f64 = 0.0;
    for (mixture.weights, 0..) |weight, atom_index| {
        mean_by_hand += weight * target.sampleX(atom_index);
    }
    var spike_distance: f64 = 0.0;
    for (mixture.weights, 0..) |weight, atom_index| {
        spike_distance += weight * @abs(target.sampleX(atom_index) - mean_by_hand);
    }
    // A noise past the board reads the board's edge column, so only those inside are held to the spike.
    var inside_count: u32 = 0;
    const landings: *const particles.Landings = &cloud.landings;
    for (landings.noises[0..landings.count], landings.landed_xs[0..landings.count]) |noise, landed_x| {
        const is_inside: bool = @abs(noise) < target.highest_x;
        if (is_inside) {
            inside_count += 1;
            try expect(@abs(landed_x - mean_by_hand) < 1.0e-9);
        }
    }
    try expect(inside_count > 1900);
    const scratch: []f64 = try testing_allocator.alloc(f64, particles.landing_capacity);
    defer testing_allocator.free(scratch);
    var readout: particles.Readout = undefined;
    particles.readLandings(landings, tables, scratch[0..particles.landing_capacity], &readout);
    try expect(readout.bin_counts[particles.binOf(mean_by_hand)] >= inside_count);
    try expect(@abs(readout.distance_to_drawing - spike_distance) < 3.0e-3);
}

test "the sampler's measure at one Euler step reads the drawing's mean absolute deviation, E|X - E[x]|" {
    // Every start lands on E[x] (the check above): the measure is then the drawing's quantiles' mean distance from
    // E[x], its mean absolute deviation. Worked out here from each atom's Gaussian, of width sigma_d:
    // E|X - m| = sum_a w_a (2 sigma_d phi(d_a) + (mu_a - m)(2 Phi(d_a) - 1)), d_a = (mu_a - m) / sigma_d.
    // For the Gaussian target the same is s sqrt(2 / pi), s its spread.
    const field: *particles.StepField = try emptyStepField();
    defer testing_allocator.destroy(field);
    var starts: [particles.measure_start_count]f64 = undefined;
    particles.measureStarts(&starts);
    var scratch: [particles.measure_start_count]f64 = undefined;

    const bumps: Mixture = try twoBumpsMixture();
    const bump_tables: *exact.Tables = try endRowsTables(bumps);
    defer testing_allocator.destroy(bump_tables);
    particles.fieldFromExact(bump_tables, .one, .velocity, field);
    var bumps_mean: f64 = 0.0;
    for (bumps.weights, 0..) |weight, atom_index| {
        bumps_mean += weight * target.sampleX(atom_index);
    }
    const atom_width: f64 = Mixture.atom_width;
    var bumps_deviation: f64 = 0.0;
    for (bumps.weights, 0..) |weight, atom_index| {
        const offset: f64 = target.sampleX(atom_index) - bumps_mean;
        const standardised: f64 = offset / atom_width;
        const atom_deviation: f64 = 2.0 * atom_width * target.normalDensity(standardised) +
            offset * (2.0 * target.normalCumulative(standardised) - 1.0);
        bumps_deviation += weight * atom_deviation;
    }
    // The 512 starts' midpoint sum stands for the integral over the drawing's ranks; where the gap is, the drawing's
    // quantile leaps about 3.3 within one rank's cell, and a cell's sum can then miss by half the leap over the cell's
    // width, 3.3 / 2 / 512 = 3.2e-3. Between columns its quantile is read straight, a further 1e-4.
    const bumps_measure: f64 = particles.distanceAfterSteps(field, &starts, bump_tables, &scratch);
    try expect(@abs(bumps_measure - bumps_deviation) < 4.0e-3);

    const gaussian: Mixture = try gaussianMixture();
    const gaussian_tables: *exact.Tables = try endRowsTables(gaussian);
    defer testing_allocator.destroy(gaussian_tables);
    particles.fieldFromExact(gaussian_tables, .one, .velocity, field);
    const gaussian_deviation: f64 = gaussianSpread() * sqrt(2.0 / pi);
    // A smooth quantile: the midpoint sum's error falls as 1 / n^2, the tails' as log n / n^2.
    const gaussian_measure: f64 = particles.distanceAfterSteps(field, &starts, gaussian_tables, &scratch);
    try expect(@abs(gaussian_measure - gaussian_deviation) < 1.0e-3);
}

test "the sampler's measure under four exact jumps lands every start on its quantile: W1 at the grid's resolution" {
    const mixture: Mixture = try gaussianMixture();
    const tables: *exact.Tables = try freshTables(mixture);
    defer testing_allocator.destroy(tables);
    const field: *particles.StepField = try emptyStepField();
    defer testing_allocator.destroy(field);
    particles.fieldFromExact(tables, .four, .average_velocity, field);
    var starts: [particles.measure_start_count]f64 = undefined;
    particles.measureStarts(&starts);
    var scratch: [particles.measure_start_count]f64 = undefined;
    // Each jump lands on its path to within the 2e-3 of the sampler's path check; four of them, and the drawing's own
    // quantiles read the same way, against a deviation of 0.24 at one Euler step.
    try expect(particles.distanceAfterSteps(field, &starts, tables, &scratch) < 4.0e-3);
}

test "R8 on the exact field: Euler's distance halves as its steps double; jumps land at every K" {
    const mixture: Mixture = try twoBumpsMixture();
    const tables: *exact.Tables = try freshTables(mixture);
    defer testing_allocator.destroy(tables);
    const field: *particles.StepField = try emptyStepField();
    defer testing_allocator.destroy(field);
    var starts: [particles.measure_start_count]f64 = undefined;
    particles.measureStarts(&starts);
    var scratch: [particles.measure_start_count]f64 = undefined;
    var euler_distances: [particles.step_choice_count]f64 = undefined;
    particles.exactDistancesOverSteps(tables, tables, .velocity, &starts, field, &scratch, &euler_distances);
    // Euler's global error is first order in the step: past the first doublings, each doubling of K halves it. From
    // K = 2 on, each K's distance within [0.4, 0.6] of the one before - measured 0.46 to 0.53 on Dec 19; one step to
    // two is the collapse onto the mean undone, no halving.
    for (2..particles.step_choice_count) |choice_index| {
        const ratio: f64 = euler_distances[choice_index] / euler_distances[choice_index - 1];
        try expect(ratio > 0.4 and ratio < 0.6);
    }
    // The exact jumps land on the drawing's quantiles at every K, to the grid's resolution: the gap's leap read
    // straight between two columns, under 1e-2 - against Euler's 1.39 at one step.
    var jump_distances: [particles.step_choice_count]f64 = undefined;
    particles.exactDistancesOverSteps(tables, tables, .average_velocity, &starts, field, &scratch, &jump_distances);
    for (jump_distances) |jump_distance| {
        try expect(jump_distance < 1.0e-2);
    }
}

test "the cumulative gap of landings shifted by d is at most zero, and its area is d - W1 by a second road" {
    // Landings at the drawing's own quantiles moved up by d: W1 (4.7) is d exactly, and the area between the two
    // cumulatives is d too - for any increasing F, the area between F(x - d) and F(x) is d.
    const mixture: Mixture = try twoBumpsMixture();
    const tables: *exact.Tables = try endRowsTables(mixture);
    defer testing_allocator.destroy(tables);
    const end_row: *const exact.Row = &tables.rows[exact.step_rows];
    const shift: f64 = 0.05;
    const landings: []f64 = try testing_allocator.alloc(f64, particles.landing_capacity);
    defer testing_allocator.free(landings);
    for (landings, 0..) |*landing, landing_index| {
        const rank: f64 = (_f64(landing_index) + 0.5) / _f64(particles.landing_capacity);
        landing.* = exact.quantileOfRow(end_row, rank) + shift;
    }
    const place_count: usize = 1 << 16;
    const xs: []f64 = try testing_allocator.alloc(f64, place_count);
    defer testing_allocator.free(xs);
    const gaps: []f64 = try testing_allocator.alloc(f64, place_count);
    defer testing_allocator.free(gaps);
    const place_step: f64 = (target.highest_x - target.lowest_x) / _f64(place_count - 1);
    for (xs, 0..) |*x, place_index| {
        x.* = target.lowest_x + place_step * _f64(place_index);
    }
    particles.cumulativeGap(landings, end_row, xs, gaps);
    // Moved up, the landings are never more below a place than the drawing is - give or take one landing's share.
    const one_landing: f64 = 1.0 / _f64(particles.landing_capacity);
    var area: f64 = 0.0;
    for (gaps) |gap| {
        try expect(gap <= one_landing + 1.0e-12);
        area += @abs(gap) * place_step;
    }
    // The landings' steps against a smooth F add up to half a landing's share where the two cumulatives meet, over
    // the board's width 8: 8 / (2 x 4,096), about 1e-3 at most.
    try expect(@abs(area - shift) < 2.0e-3);
}

/// Where the exact field's own velocity carries (`time`, `place`) back to `landing_time`: RK4 on `exact.answerAt`'s
/// closed-form v, 400 steps a unit of time - a road to the path's place that bisects nothing.
fn landingByRk4OnClosedForm(
    mixture: Mixture,
    time: f64,
    place: f64,
    landing_time: f64,
) f64 {
    const step_count: usize = @max(1, zm.ceili(usize, (time - landing_time) * 400.0));
    const time_step: f64 = (landing_time - time) / _f64(step_count);
    var x: f64 = place;
    var at_time: f64 = time;
    for (0..step_count) |_| {
        const start_slope: f64 = exact.answerAt(mixture, at_time, x).velocity;
        const middle_time: f64 = at_time + 0.5 * time_step;
        const middle_slope: f64 = exact.answerAt(mixture, middle_time, x + 0.5 * time_step * start_slope).velocity;
        const middle_again: f64 = exact.answerAt(mixture, middle_time, x + 0.5 * time_step * middle_slope).velocity;
        const end_slope: f64 = exact.answerAt(mixture, at_time + time_step, x + time_step * middle_again).velocity;
        x += time_step * (start_slope + 2.0 * middle_slope + 2.0 * middle_again + end_slope) / 6.0;
        at_time += time_step;
    }
    return x;
}

/// The chord checks' points - few, each a few hundred bisections of a 512-atom cumulative: times from the noise in,
/// landing times as shares of each, and places at the path's own quantiles at that time - in both bumps' mass. Not at
/// rank 0.3, the left bump's whole share: that path is the one that divides the bumps, landing in the gap, where the
/// landing map leaps by the gap's width over a hair of place - its stretch in the thousands, its rates beyond what
/// finite differences can hold (found Dec 19: every failure of these checks' first run lay on it, none elsewhere).
const chord_times = [_]f64{ 1.0, 0.5 };
const chord_landing_shares = [_]f64{ 0.0, 0.6 };
const chord_ranks = [_]f64{ 0.1, 0.45, 0.9 };

test "the chord's slope u lands where RK4 carries the point on the exact v, and the chord shrinks to the tangent" {
    const mixture: Mixture = try twoBumpsMixture();
    for (chord_times) |time| {
        for (chord_landing_shares) |landing_share| {
            const landing_time: f64 = landing_share * time;
            for (chord_ranks) |rank| {
                const place: f64 = exact.placeOfRank(mixture, time, rank);
                const average_velocity: f64 = exact.averageVelocity(mixture, time, place, landing_time);
                const landing_by_rk4: f64 = landingByRk4OnClosedForm(mixture, time, place, landing_time);
                const landing_by_chord: f64 = place - (time - landing_time) * average_velocity;
                try expect(@abs(landing_by_chord - landing_by_rk4) < 1.0e-4);
            }
        }
        // The boundary: a chord of 1e-4 is the tangent, to its curvature times its length.
        for (chord_ranks) |rank| {
            const place: f64 = exact.placeOfRank(mixture, time, rank);
            const short_chord: f64 = exact.averageVelocity(mixture, time, place, time - 1.0e-4);
            try expect(@abs(short_chord - exact.answerAt(mixture, time, place).velocity) < 1.0e-3);
        }
    }
}

test "the chord's rectangle has the area under v along the path, and v = u + (t - r) du/dt: MeanFlow's identity" {
    const mixture: Mixture = try twoBumpsMixture();
    var scratch_pairs: exact.PairsThrough = undefined;
    for (chord_times) |time| {
        for (chord_landing_shares) |landing_share| {
            const landing_time: f64 = landing_share * time;
            for (chord_ranks) |rank| {
                const place: f64 = exact.placeOfRank(mixture, time, rank);
                const chord: exact.ChordAnswer = exact.chordAnswer(mixture, time, place, landing_time, &scratch_pairs);
                // The area under v along the closed-form path, by the trapezoid rule over 200 times: its error goes
                // as the step squared, (0.005)^2 times v's curvature along the path.
                const interval_count: usize = 200;
                const time_step: f64 = (time - landing_time) / _f64(interval_count);
                var area: f64 = 0.0;
                var previous_velocity: f64 = chord.velocity;
                for (1..interval_count + 1) |interval_index| {
                    const along_time: f64 = time - time_step * _f64(interval_index);
                    const path_place: f64 = exact.placeOfRank(mixture, along_time, rank);
                    const path_velocity: f64 = exact.answerAt(mixture, along_time, path_place).velocity;
                    area += 0.5 * (previous_velocity + path_velocity) * time_step;
                    previous_velocity = path_velocity;
                }
                try expect(@abs(area - (time - landing_time) * chord.average_velocity) < 1.0e-4);
                // The identity, with du/dt measured along the path - and the JVP's two legs adding up to it.
                const identity_side: f64 = chord.average_velocity + (time - landing_time) * chord.rate_along_path;
                try expect(@abs(chord.velocity - identity_side) < 1.0e-3);
                const by_the_legs: f64 = chord.time_rate + chord.velocity * chord.place_rate;
                try expect(@abs(chord.rate_along_path - by_the_legs) < 1.0e-3 * (1.0 + @abs(by_the_legs)));
            }
        }
    }
}

test "the chord's foot at r = t is the denoiser, the pairs' mean data end; the stretch is the landing's dZ/dz" {
    const mixture: Mixture = try twoBumpsMixture();
    var scratch_pairs: exact.PairsThrough = undefined;
    var pairs: exact.PairsThrough = undefined;
    for (chord_times) |time| {
        for (chord_ranks) |rank| {
            const place: f64 = exact.placeOfRank(mixture, time, rank);
            const at_the_boundary: exact.ChordAnswer = exact.chordAnswer(mixture, time, place, time, &scratch_pairs);
            exact.pairsThrough(mixture, time, place, &pairs);
            var posterior_mean: f64 = 0.0;
            for (pairs.shares, pairs.data_xs) |share, data_x| {
                posterior_mean += share * data_x;
            }
            try expect(@abs(at_the_boundary.foot - posterior_mean) < 1.0e-9);
            const landing_time: f64 = 0.4 * time;
            const chord: exact.ChordAnswer = exact.chordAnswer(mixture, time, place, landing_time, &scratch_pairs);
            const place_step: f64 = 1.0e-4;
            const landing_above: f64 = exact.pathPlace(mixture, time, place + place_step, landing_time);
            const landing_below: f64 = exact.pathPlace(mixture, time, place - place_step, landing_time);
            const stretch_by_difference: f64 = (landing_above - landing_below) / (2.0 * place_step);
            try expect(@abs(chord.stretch - stretch_by_difference) < 1.0e-4 * (1.0 + chord.stretch));
        }
    }
}

test "the explainer's three bumps read as the explainer reads them: v, u and the JVP's term at three probes" {
    // Numbers from Simon's explainer ("Improved Mean Flows explained"), its own closed form and RK4, run in node on
    // Dec 19 (the plan's journal): (t, r, z) -> v, u, (t - r) du/dt. The page's drawing widens each bump by one atom,
    // sigma_d = 8 / 511 - under 0.5% of the narrowest's spread - so the two agree to 5e-3.
    const ExplainerProbe = struct { time: f64, landing_time: f64, place: f64, v: f64, u: f64, jvp_term: f64 };
    const probes = [_]ExplainerProbe{
        .{ .time = 1.0, .landing_time = 0.0, .place = 0.55, .v = 0.594, .u = -0.698092, .jvp_term = 1.29209 },
        .{ .time = 0.7, .landing_time = 0.3, .place = 0.2, .v = 0.007129, .u = -0.84742, .jvp_term = 0.854552 },
        .{ .time = 0.5, .landing_time = 0.0, .place = -1.0, .v = 0.92741, .u = 1.468611, .jvp_term = -0.541205 },
    };
    const mixture: Mixture = Mixture.of(.threeBumps()) orelse return error.NothingDrawn;
    var scratch_pairs: exact.PairsThrough = undefined;
    for (probes) |probe| {
        const chord: exact.ChordAnswer = exact.chordAnswer(
            mixture,
            probe.time,
            probe.place,
            probe.landing_time,
            &scratch_pairs,
        );
        try expect(@abs(chord.velocity - probe.v) < 5.0e-3);
        try expect(@abs(chord.average_velocity - probe.u) < 5.0e-3);
        const jvp_term: f64 = (probe.time - probe.landing_time) * chord.rate_along_path;
        try expect(@abs(jvp_term - probe.jvp_term) < 5.0e-3);
    }
}

test "the label's spread, by the posterior, integrates to the second moment of e - x: 1.7's floor by a second road" {
    // E (e - x)^2 = 1 + E x^2 (e independent, of mean 0) is the label's second moment, Var(e - x | z) + v^2, averaged
    // over z ~ p_t and t: summed here with `lossFloor`'s own quadrature - each row's columns by their spacing, the rows
    // by the trapezoid - so the two roads differ in their integrands alone. At t = 0 the noise is free of the data:
    // the label's variance there is the noise's, 1.
    const mixture: Mixture = try twoBumpsMixture();
    const tables: *exact.Tables = try freshTables(mixture);
    defer testing_allocator.destroy(tables);
    var scratch_pairs: exact.PairsThrough = undefined;
    var target_second_moment: f64 = 0.0;
    for (mixture.weights, 0..) |weight, atom_index| {
        const atom_x: f64 = target.sampleX(atom_index);
        target_second_moment += weight * (atom_x * atom_x + Mixture.atom_width * Mixture.atom_width);
    }
    var time_average: f64 = 0.0;
    for (&tables.rows, 0..) |*row, row_index| {
        const time: f64 = exact.rowTime(row_index);
        var row_sum: f64 = 0.0;
        for (row.densities, row.velocities, 0..) |density, velocity, column_index| {
            const is_the_data: bool = time == 0.0;
            const spread: f64 = if (is_the_data) 1.0 else exact.labelSpread(
                mixture,
                time,
                exact.columnX(column_index),
                &scratch_pairs,
            );
            row_sum += density * (spread * spread + velocity * velocity) * exact.column_spacing;
        }
        const is_end_row: bool = row_index == 0 or row_index == exact.step_rows;
        const trapezoid_weight: f64 = if (is_end_row) 0.5 else 1.0;
        time_average += trapezoid_weight * row_sum / _f64(exact.step_rows);
    }
    // The columns' sum against the features' widths (0.3, sampled every 0.031) and the board's cut tails (1e-4).
    try expect(@abs(time_average - (1.0 + target_second_moment)) < 2.0e-3);
}

test "MeanFlow's errors through a point, from 10,000 drawn pairs, average to zero: its aim is iMF's, only noisier" {
    // 1.11: MeanFlow's compound error for a pair is [u + (t - r) d_t u] - A (e - x), A = 1 - (t - r) d_z u. Drawn
    // here from the posterior itself - an atom by its share, then x about its posterior mean - not from 1.11's
    // algebra: their mean is zero within three standard errors.
    const mixture: Mixture = try twoBumpsMixture();
    var scratch_pairs: exact.PairsThrough = undefined;
    var pairs: exact.PairsThrough = undefined;
    var generator: Random.DefaultPrng = .init(19);
    const random: Random = generator.random();
    for ([_][2]f64{ .{ 1.0, 0.0 }, .{ 0.7, 0.3 }, .{ 0.5, 0.0 } }) |times| {
        const time: f64 = times[0];
        const landing_time: f64 = times[1];
        const place: f64 = exact.placeOfRank(mixture, time, 0.6);
        const chord: exact.ChordAnswer = exact.chordAnswer(mixture, time, place, landing_time, &scratch_pairs);
        const chord_length: f64 = time - landing_time;
        const place_free_part: f64 = chord.average_velocity + chord_length * chord.time_rate;
        const stretch: f64 = 1.0 - chord_length * chord.place_rate;
        exact.pairsThrough(mixture, time, place, &pairs);
        const posterior_spread: f64 = Mixture.atom_width * time / exact.pathSpread(time);
        const draw_count: usize = 10_000;
        var error_sum: f64 = 0.0;
        var error_square_sum: f64 = 0.0;
        for (0..draw_count) |_| {
            const share_drawn: f64 = random.float(f64);
            var cumulative_share: f64 = 0.0;
            var atom_mean: f64 = pairs.data_xs[0];
            for (pairs.shares, pairs.data_xs) |share, data_x| {
                cumulative_share += share;
                atom_mean = data_x;
                if (cumulative_share >= share_drawn) {
                    break;
                }
            }
            const data_x: f64 = atom_mean + posterior_spread * random.floatNorm(f64);
            const noise_x: f64 = (place - (1.0 - time) * data_x) / time;
            const mean_flow_error: f64 = place_free_part - stretch * (noise_x - data_x);
            error_sum += mean_flow_error;
            error_square_sum += mean_flow_error * mean_flow_error;
        }
        const count: f64 = _f64(draw_count);
        const error_mean: f64 = error_sum / count;
        const error_spread: f64 = sqrt(@max(0.0, error_square_sum / count - error_mean * error_mean));
        try expect(@abs(error_mean) < 3.0 * error_spread / sqrt(count) + 1.0e-3);
    }
}

test "a row's landings on another are its ranks' places there, as the row's own quantiles read them" {
    const mixture: Mixture = try twoBumpsMixture();
    const tables: *exact.Tables = try freshTables(mixture);
    defer testing_allocator.destroy(tables);
    var places: [exact.columns]f64 = undefined;
    for ([_][2]usize{ .{ 0, 64 }, .{ 16, 40 }, .{ 32, 33 }, .{ 50, 64 } }) |rows| {
        exact.rowLandings(&tables.rows[rows[0]], &tables.rows[rows[1]], &places);
        for (tables.rows[rows[0]].cumulatives, places) |rank, place| {
            try expect(@abs(place - exact.quantileOfRow(&tables.rows[rows[1]], rank)) < 1.0e-12);
        }
    }
}

test "particles far behind the clock start again at their old places in the stream, not all at once" {
    const mixture: Mixture = try gaussianMixture();
    const tables: *exact.Tables = try endRowsTables(mixture);
    defer testing_allocator.destroy(tables);
    const field: *particles.StepField = try testing_allocator.create(particles.StepField);
    defer testing_allocator.destroy(field);
    field.* = .{ .step_count = 0, .velocities = undefined };
    particles.fieldFromExact(tables, .one, .average_velocity, field);
    const cloud: *particles.Cloud = try crossTwice(field);
    defer testing_allocator.destroy(cloud);
    // Ten seconds unseen - four crossings, a hidden tab - then one advance: every particle is far behind.
    var generator: Random.DefaultPrng = .init(19);
    cloud.advance(field, 0.0, generator.random(), 2.0 * particles.crossing_seconds + 10.0);
    // The starts still spread over a whole crossing, as `restart` spread them; all at once they would not spread at
    // all.
    var earliest_start: f64 = cloud.particles[0].start_seconds;
    var latest_start: f64 = earliest_start;
    for (cloud.particles) |particle| {
        earliest_start = @min(earliest_start, particle.start_seconds);
        latest_start = @max(latest_start, particle.start_seconds);
    }
    try expect(latest_start - earliest_start > 0.9 * particles.crossing_seconds);
}

test "one exact jump lands every particle on the transport map, the landings' ranks in order across the bins" {
    const mixture: Mixture = try gaussianMixture();
    const tables: *exact.Tables = try endRowsTables(mixture);
    defer testing_allocator.destroy(tables);
    const field: *particles.StepField = try testing_allocator.create(particles.StepField);
    defer testing_allocator.destroy(field);
    field.* = .{ .step_count = 0, .velocities = undefined };
    particles.fieldFromExact(tables, .one, .average_velocity, field);
    const cloud: *particles.Cloud = try crossTwice(field);
    defer testing_allocator.destroy(cloud);
    // The chord of every path, taken whole, ends on T(e) = mu + s e - the Gaussian's map in closed form.
    const spread: f64 = gaussianSpread();
    const landings: *const particles.Landings = &cloud.landings;
    for (landings.noises[0..landings.count], landings.landed_xs[0..landings.count]) |noise, landed_x| {
        const is_in_bulk: bool = @abs(noise) <= 2.5;
        if (is_in_bulk) {
            try expect(@abs(landed_x - (gaussian_mean + spread * noise)) < 2.0e-3);
        }
    }
    const scratch: []f64 = try testing_allocator.alloc(f64, particles.landing_capacity);
    defer testing_allocator.free(scratch);
    var readout: particles.Readout = undefined;
    particles.readLandings(landings, tables, scratch[0..particles.landing_capacity], &readout);
    // No landing passes another, so each bin's ranks all lie above the bin before's: their means rise.
    var previous_mean_rank: f64 = -1.0;
    for (readout.bin_counts, readout.bin_rank_sums) |landed_in_bin, rank_sum| {
        const is_empty: bool = landed_in_bin == 0;
        if (is_empty) {
            continue;
        }
        const mean_rank: f64 = rank_sum / _f64(landed_in_bin);
        try expect(mean_rank > previous_mean_rank);
        previous_mean_rank = mean_rank;
    }
    // The readout's map gap agrees, in rank: F_0 from the exact t = 0 row, each rank Phi in closed form - neither the
    // jump the field was made from. And two thousand true draws of the target sit a few thousandths from it in W1.
    try expect(readout.map_rank_gap < 2.0e-3);
    try expect(readout.distance_to_drawing < 0.02);
}

test "the noise floor of W1 is the binomial's mean distance from F, summed across the drawing" {
    const mixture: Mixture = try gaussianMixture();
    const tables: *exact.Tables = try endRowsTables(mixture);
    defer testing_allocator.destroy(tables);
    const scratch: *[particles.landing_capacity]f64 = try testing_allocator.create([particles.landing_capacity]f64);
    defer testing_allocator.destroy(scratch);
    var generator: Random.DefaultPrng = .init(11);
    const floor_draw_count: usize = 100;
    var floor_sum: f64 = 0.0;
    for (0..floor_draw_count) |_| {
        floor_sum += particles.noiseFloor(tables, generator.random(), scratch);
    }
    const floor_mean: f64 = floor_sum / _f64(floor_draw_count);
    // Of n true draws, the share below x is Binomial(n, F(x)) / n, whose mean distance from F(x) is
    // sqrt(2 F (1 - F) / (pi n)) - so W1, that distance's integral over x, is on average sqrt(2 / (pi n)) times the
    // integral of sqrt(F (1 - F)): for N(mu, s^2), s times N(0, 1)'s own, taken by Simpson's rule over 16 spreads. One
    // set of draws strays from the mean by about 40%, so a hundred sets' mean by 4%: the bar is 15%.
    const step_count: usize = 1600;
    const step: f64 = 16.0 / _f64(step_count);
    var simpson_sum: f64 = 0.0;
    for (0..step_count + 1) |step_index| {
        const share_below: f64 = target.normalCumulative(-8.0 + step * _f64(step_index));
        const is_end: bool = step_index == 0 or step_index == step_count;
        const is_odd: bool = step_index % 2 == 1;
        const simpson_weight: f64 = if (is_end) 1.0 else if (is_odd) 4.0 else 2.0;
        simpson_sum += simpson_weight * sqrt(share_below * (1.0 - share_below));
    }
    const standard_integral: f64 = simpson_sum * step / 3.0;
    const draw_count: f64 = _f64(particles.landing_capacity);
    const expected_floor: f64 = sqrt(2.0 / (pi * draw_count)) * gaussianSpread() * standard_integral;
    try expect(@abs(floor_mean - expected_floor) < 0.15 * expected_floor);
}

test "the map's line is the Gaussian's transport map in closed form, mu + s e" {
    const mixture: Mixture = try gaussianMixture();
    const tables: *exact.Tables = try endRowsTables(mixture);
    defer testing_allocator.destroy(tables);
    var map_line: [exact.columns]f64 = undefined;
    particles.mapLine(tables, &map_line);
    for (map_line, 0..) |landed_x, column_index| {
        const noise: f64 = exact.columnX(column_index);
        const is_in_bulk: bool = @abs(noise) <= 2.5;
        if (is_in_bulk) {
            try expect(@abs(landed_x - (gaussian_mean + gaussianSpread() * noise)) < 2.0e-3);
        }
    }
}

test "a drawing with no height anywhere has no mixture" {
    var drawing: Drawing = .twoBumps();
    drawing.paintSegment(.{ .x = target.lowest_x, .height = 0.0 }, .{ .x = target.highest_x, .height = 0.0 });
    try expect(Mixture.of(drawing) == null);
}

/// An empty counting table, on the heap: 128 KB.
fn emptyCountingTable() !*counting.Table {
    const table: *counting.Table = try testing_allocator.create(counting.Table);
    table.* = .{ .counts = @splat(@splat(0.0)), .sums = @splat(@splat(0.0)) };
    return table;
}

test "a pair splats into the two columns around its point at each row's time, its shares times e - x into the sums" {
    const table: *counting.Table = try emptyCountingTable();
    defer testing_allocator.destroy(table);
    // The noise a quarter of a spacing past column 100, the data on column 140: at row 0, t = 1, the point is the
    // noise - three quarters to column 100, a quarter to 101 - and at t = 1/2, row 32, it is at column 120 and an
    // eighth.
    const noise_x: f64 = exact.columnX(100) + 0.25 * exact.column_spacing;
    const data_x: f64 = exact.columnX(140);
    const pair_velocity: f64 = noise_x - data_x;
    table.splatPair(noise_x, data_x);
    try expect(@abs(table.counts[0][100] - 0.75) < 1.0e-6);
    try expect(@abs(table.counts[0][101] - 0.25) < 1.0e-6);
    try expect(@abs(table.counts[32][120] - 0.875) < 1.0e-6);
    try expect(@abs(table.counts[32][121] - 0.125) < 1.0e-6);
    // Every row counts the one pair whole, and sums its velocity whole.
    for (table.counts, table.sums) |count_row, sum_row| {
        var row_count: f64 = 0.0;
        var row_sum: f64 = 0.0;
        for (count_row, sum_row) |count, sum| {
            row_count += @as(f64, count);
            row_sum += @as(f64, sum);
        }
        try expect(@abs(row_count - 1.0) < 1.0e-6);
        try expect(@abs(row_sum - pair_velocity) < 1.0e-5);
    }
}

test "an empty cell reads its row's nearest counted cell, the left one on a tie; a row counting nothing reads zero" {
    const table: *counting.Table = try emptyCountingTable();
    defer testing_allocator.destroy(table);
    // Row 0 counted at two columns alone: 10, its velocity 1, and 20, its velocity 3.
    table.counts[0][10] = 2.0;
    table.sums[0][10] = 2.0;
    table.counts[0][20] = 0.5;
    table.sums[0][20] = 1.5;
    var velocities: [exact.columns]f64 = undefined;
    counting.rowVelocities(table, 0, &velocities);
    try expect(velocities[0] == 1.0);
    try expect(velocities[15] == 1.0);
    try expect(velocities[16] == 3.0);
    try expect(velocities[exact.columns - 1] == 3.0);
    // Under a hundredth of a pair is no count: column 12's own velocity, 20,000, is not read.
    table.counts[0][12] = 0.005;
    table.sums[0][12] = 100.0;
    counting.rowVelocities(table, 0, &velocities);
    try expect(velocities[12] == 1.0);
    counting.rowVelocities(table, 1, &velocities);
    for (velocities) |velocity| {
        try expect(velocity == 0.0);
    }
}

test "counting a million pairs of two bumps finds the exact field, within the noise of what each cell counted" {
    const mixture: Mixture = try twoBumpsMixture();
    const tables: *exact.Tables = try freshTables(mixture);
    defer testing_allocator.destroy(tables);
    const quantile_table: QuantileTable = .of(mixture);
    const table: *counting.Table = try emptyCountingTable();
    defer testing_allocator.destroy(table);
    var generator: Random.DefaultPrng = .init(13);
    const random: Random = generator.random();
    const pair_count: usize = 1_000_000;
    for (0..pair_count) |_| {
        table.splatPair(random.floatNorm(f64), quantile_table.draw(random.float(f64)));
    }
    // The gap is the cells' sampling noise: a cell's mean of e - x strays by Var(e - x | z_t) over its count, about
    // N p h, so a row's density-weighted mean square is the sum of Var over its cells, over N. At t = 1 that is
    // the drawing's own variance, 2.4, on 256 cells: 6e-4; later rows hold fewer cells, and only the stretch where the
    // flow decides between the bumps runs higher. Worked through, about 5e-4 a row, an RMS of 0.022: the bar is 0.05.
    try expect(counting.fieldGap(table, tables) < 0.05);
    // The counted density: a cell's count strays by its own root, so the density by sqrt(p / (N h)) - over a row's
    // cells an RMS of sqrt(1 / (256 N h^2)), 0.002 - and splitting each point between two columns smooths p by
    // h^2 p'' / 12, under 0.001 at the bumps' peaks. The RMS over every step row's cells: the bar is 0.01.
    var squared_gap_sum: f64 = 0.0;
    for (tables.rows[0..exact.step_rows], 0..) |*exact_row, row_index| {
        var counted_densities: [exact.columns]f64 = undefined;
        counting.rowDensities(table, row_index, &counted_densities);
        for (counted_densities, exact_row.densities) |counted_density, exact_density| {
            const gap: f64 = counted_density - exact_density;
            squared_gap_sum += gap * gap;
        }
    }
    const cell_count: f64 = _f64(exact.step_rows * exact.columns);
    try expect(sqrt(squared_gap_sum / cell_count) < 0.01);
}

test "a hundred thousand draws through the quantile table follow the drawing's cumulative, by Kolmogorov-Smirnov" {
    const mixture: Mixture = try twoBumpsMixture();
    const quantile_table: QuantileTable = .of(mixture);
    const draws: []f64 = try testing_allocator.alloc(f64, 100_000);
    defer testing_allocator.free(draws);
    var generator: Random.DefaultPrng = .init(17);
    const random: Random = generator.random();
    for (draws) |*draw| {
        draw.* = quantile_table.draw(random.float(f64));
    }
    sortSlice(f64, draws, {}, std.sort.asc(f64));
    // The largest distance between the draws' own cumulative and the drawing's, F_1. KS's bar for n true draws, at
    // 0.1%, is 1.949 / sqrt(n); the table adds its own stray, at most the 1024th of the mass one knot spans - smeared
    // across the gap between the bumps.
    const draw_count: f64 = _f64(draws.len);
    var largest_distance: f64 = 0.0;
    for (draws, 0..) |draw, draw_index| {
        const share: f64 = mixture.cumulative(draw);
        const share_below: f64 = _f64(draw_index) / draw_count;
        const share_at: f64 = _f64(draw_index + 1) / draw_count;
        largest_distance = @max(largest_distance, @max(@abs(share - share_below), @abs(share_at - share)));
    }
    const knot_share: f64 = 1.0 / _f64(target.quantile_knot_count - 1);
    try expect(largest_distance < 1.949 / sqrt(draw_count) + knot_share);
}

/// The sorted pairing's tables, made from `independent`'s t = 0 row, on the heap: 400 KB.
fn sortedTablesOf(independent: *const exact.Tables) !*exact.Tables {
    const sorted: *exact.Tables = try testing_allocator.create(exact.Tables);
    sorted.* = .{ .rows = undefined, .row_versions = @splat(null), .next_row = 0 };
    exact.computeSortedRows(independent, sorted);
    return sorted;
}

test "sorted pairs go straight: a Gaussian target's sorted field is its affine map's own, (1 - s) e - mu" {
    const mixture: Mixture = try gaussianMixture();
    const tables: *exact.Tables = try endRowsTables(mixture);
    defer testing_allocator.destroy(tables);
    const sorted: *exact.Tables = try sortedTablesOf(tables);
    defer testing_allocator.destroy(sorted);
    // Paired with its own landing T(e) = mu + s e, a noise's line is z = (1 - t) mu + (t + (1 - t) s) e: straight, its
    // spread going straight from s to 1 - the independent pairing's goes as sqrt(t^2 + (1 - t)^2 s^2) - and its
    // velocity e - T(e) = (1 - s) e - mu. T read from the t = 0 row is good to about 1e-3 at 2.5 spreads, and the
    // velocity's error is that over the path's spread, t + (1 - t) s - at t = 0, over s: the bar is 4e-3, and 2e-3 for
    // the rank.
    const spread: f64 = gaussianSpread();
    for ([_]usize{ 0, 16, 32, 48, 64 }) |row_index| {
        const time: f64 = exact.rowTime(row_index);
        const path_spread: f64 = time + (1.0 - time) * spread;
        const row: *const exact.Row = &sorted.rows[row_index];
        for (row.velocities, row.cumulatives, 0..) |velocity, cumulative, column_index| {
            const noise_x: f64 = (exact.columnX(column_index) - (1.0 - time) * gaussian_mean) / path_spread;
            const is_in_bulk: bool = @abs(noise_x) <= 2.5;
            if (!is_in_bulk) {
                continue;
            }
            try expect(@abs(velocity - ((1.0 - spread) * noise_x - gaussian_mean)) < 4.0e-3);
            try expect(@abs(cumulative - target.normalCumulative(noise_x)) < 2.0e-3);
        }
    }
}

test "sorted pairs leave the noise where it is: with N(0, 1) drawn, nothing moves" {
    var drawing: Drawing = .twoBumps();
    drawing.drawGaussian();
    const mixture: Mixture = Mixture.of(drawing) orelse return error.NothingDrawn;
    const tables: *exact.Tables = try endRowsTables(mixture);
    defer testing_allocator.destroy(tables);
    const sorted: *exact.Tables = try sortedTablesOf(tables);
    defer testing_allocator.destroy(sorted);
    // T is the identity, so every line stands still and every velocity is zero - where independent pairs, on the same
    // target, narrow the cloud to 0.71 and widen it back (1.2's gotcha). The board's ends cut 3e-5 of the noise's mass
    // from each tail of the drawing, which moves T by 3e-5 / phi(x): within two spreads, under 6e-4.
    for ([_]usize{ 0, 16, 32, 48, 64 }) |row_index| {
        for (sorted.rows[row_index].velocities, 0..) |velocity, column_index| {
            const is_in_bulk: bool = @abs(exact.columnX(column_index)) <= 2.0;
            if (is_in_bulk) {
                try expect(@abs(velocity) < 2.0e-3);
            }
        }
    }
}

test "the pairs through a point average to its velocity: the posterior's means against the regression's brackets" {
    const mixture: Mixture = try twoBumpsMixture();
    const pairs: *exact.PairsThrough = try testing_allocator.create(exact.PairsThrough);
    defer testing_allocator.destroy(pairs);
    // From the noise's end to a row from the data's, in the bumps, the gap and past the path's mass - where the
    // nearest atom answers alone: each pair's slope (z - x_a) / t averaged by its share, against `answerAt`'s
    // brackets averaged by their atoms' densities - one quantity, two roads.
    for ([_]f64{ 1.0, 0.75, 0.5, 0.25, 1.0 / 64.0 }) |time| {
        for ([_]f64{ -3.0, -1.8, 0.0, 0.51, 1.5, 3.5 }) |place| {
            exact.pairsThrough(mixture, time, place, pairs);
            const exact_velocity: f64 = exact.answerAt(mixture, time, place).velocity;
            try expect(@abs(pairs.averageSlope() - exact_velocity) < 1.0e-9);
        }
    }
}

test "at t = 1 the pairs through a point run from the drawing's quantiles, and theirs rise with the share" {
    const mixture: Mixture = try twoBumpsMixture();
    const quantile_table: QuantileTable = .of(mixture);
    const pairs: *exact.PairsThrough = try testing_allocator.create(exact.PairsThrough);
    defer testing_allocator.destroy(pairs);
    // At t = 1 the point is the noise itself, which knows nothing of the data: every x pairs with it, as likely as it
    // is drawn. So the pairs' data ends at a share are the drawing's quantiles - within an atom's width and the step
    // of one atom's weight, against the table's smooth inverse. Away from the bumps' gap, where the quantile jumps.
    exact.pairsThrough(mixture, 1.0, 0.5, pairs);
    for ([_]f64{ 0.1, 0.2, 0.5, 0.7, 0.9 }) |share_below| {
        try expect(@abs(pairs.quantileDataX(share_below) - quantile_table.draw(share_below)) < 0.03);
    }
    // At any time, a higher share's data end lies no lower.
    exact.pairsThrough(mixture, 0.4, 0.2, pairs);
    var previous_x: f64 = -inf(f64);
    for (0..13) |pair_index| {
        const share_below: f64 = (_f64(pair_index) + 0.5) / 13.0;
        const data_x: f64 = pairs.quantileDataX(share_below);
        try expect(data_x >= previous_x);
        previous_x = data_x;
    }
}

test "a probe's chord lands where its path does: its rank's landing against RK4 run back from the point" {
    const mixture: Mixture = try gaussianMixture();
    const tables: *exact.Tables = try freshTables(mixture);
    defer testing_allocator.destroy(tables);
    // The chord ends where the point's rank reaches t = 0 (`Tables.landingOfRank`); the path, followed through the
    // field from the point back to t = 0 by RK4, must end there too - at the noise's row and two later ones, in the
    // Gaussian's bulk.
    for ([_]usize{ 0, 16, 32 }) |start_row| {
        const time: f64 = exact.rowTime(start_row);
        for ([_]f64{ -1.0, 0.2, 1.1 }) |place| {
            const rank: f64 = exact.answerAt(mixture, time, place).cumulative;
            const chord_landing: f64 = tables.landingOfRank(rank);
            try expect(@abs(landingByRk4From(tables, start_row, place) - chord_landing) < 1.0e-3);
        }
    }
}

test "the sampler's path at one Euler step runs from its start at t = 1 straight to the drawing's mean at t = 0" {
    const mixture: Mixture = try twoBumpsMixture();
    const tables: *exact.Tables = try endRowsTables(mixture);
    defer testing_allocator.destroy(tables);
    const field: *particles.StepField = try emptyStepField();
    defer testing_allocator.destroy(field);
    particles.fieldFromExact(tables, .one, .velocity, field);
    // E[x], summed here from the atoms: one step from the noise's row, z - (z - E[x]), lands there from anywhere.
    var mean_by_hand: f64 = 0.0;
    for (mixture.weights, 0..) |weight, atom_index| {
        mean_by_hand += weight * target.sampleX(atom_index);
    }
    var vertices: [2]particles.BoardPoint = undefined;
    for ([_]f64{ -2.5, -1.0, 0.0, 0.7, 2.2 }) |start_x| {
        particles.samplerPath(field, start_x, &vertices);
        try expect(vertices[0].time == 1.0 and vertices[0].x == start_x);
        try expect(vertices[1].time == 0.0);
        try expect(@abs(vertices[1].x - mean_by_hand) < 1.0e-9);
    }
}

test "the sampler's path under jumps puts every vertex on the exact path of its rank, at its step's time" {
    const mixture: Mixture = try gaussianMixture();
    const tables: *exact.Tables = try freshTables(mixture);
    defer testing_allocator.destroy(tables);
    const field: *particles.StepField = try emptyStepField();
    defer testing_allocator.destroy(field);
    particles.fieldFromExact(tables, .four, .average_velocity, field);
    // Four jumps from the noise: vertex k at t = 1 - k / 4, row 16 k, where the exact path of the start's rank is the
    // row's quantile at that rank - each landing read between two columns of the jump field, the Gaussian's smooth
    // map's, good to the 2e-3 of the one-jump check.
    const rows_per_step: usize = exact.step_rows / 4;
    var vertices: [5]particles.BoardPoint = undefined;
    for ([_]f64{ -1.5, -0.5, 0.0, 0.7, 1.2 }) |noise| {
        const rank: f64 = target.normalCumulative(noise);
        particles.samplerPath(field, noise, &vertices);
        for (vertices, 0..) |vertex, vertex_index| {
            const row_index: usize = vertex_index * rows_per_step;
            try expect(vertex.time == exact.rowTime(row_index));
            try expect(@abs(vertex.x - exact.quantileOfRow(&tables.rows[row_index], rank)) < 2.0e-3);
        }
    }
}

/// THE CLOSED FORM's SCORE OF p_t at `place` (the plan's 10.4.1), written here apart from the tables: every atom of
/// the mixture, at mu_a with weight w_a, moves as z = (1 - t) x + t e to N((1 - t) mu_a, s_t^2), s_t^2 the atom's
/// width shrunk by 1 - t plus the noise's t^2 - one spread for all of them. So p_t is their weighted sum of Gaussians
/// and d log p_t / dz is the sum of each one's slope, -(z - (1 - t) mu_a) / s_t^2 times its density, over p_t - with
/// p_t itself into `out_density`.
fn closedFormScore(mixture: Mixture, time: f64, place: f64, out_density: *f64) f64 {
    const atom_width: f64 = Mixture.atom_width;
    const path_variance: f64 = (1.0 - time) * (1.0 - time) * atom_width * atom_width + time * time;
    const path_spread: f64 = sqrt(path_variance);
    var density: f64 = 0.0;
    var density_slope: f64 = 0.0;
    for (mixture.weights, 0..) |weight, atom_index| {
        const offset: f64 = place - (1.0 - time) * target.sampleX(atom_index);
        const atom_density: f64 = weight * target.normalDensity(offset / path_spread) / path_spread;
        density += atom_density;
        density_slope -= atom_density * offset / path_variance;
    }
    out_density.* = density;
    return density_slope / density;
}

/// DOTS CARRIED BY `field`'s FIRST `steps_taken` STEPS from the noise at t = 1, each step's noise at `noise_scale` -
/// the cloud's own step (`particles.noisyStepEnd`, or `StepField.stepEnd` without noise), without its clock - into
/// `out_places`, sorted.
fn carryDots(
    field: *const particles.StepField,
    steps_taken: usize,
    noise_scale: f64,
    seed: u64,
    out_places: []f64,
) void {
    var generator: Random.DefaultPrng = .init(seed);
    const random: Random = generator.random();
    const has_noise: bool = noise_scale > 0.0;
    for (out_places) |*place| {
        var x: f64 = random.floatNorm(f64);
        for (0..steps_taken) |step_index| {
            x = if (has_noise)
                particles.noisyStepEnd(field, step_index, x, noise_scale, random.floatNorm(f64))
            else
                field.stepEnd(step_index, x);
        }
        place.* = x;
    }
    sortSlice(f64, out_places, {}, std.sort.asc(f64));
}

/// W1 BETWEEN `sorted_places` AND THE DRAWING, the exact t = 0 row's quantiles at (i + 1/2) / n - written here, as the
/// page's readout reads it.
fn distanceToTheDrawing(sorted_places: []const f64, tables: *const exact.Tables) f64 {
    const end_row: *const exact.Row = &tables.rows[exact.step_rows];
    var distance_sum: f64 = 0.0;
    for (sorted_places, 0..) |place, place_index| {
        const rank: f64 = (_f64(place_index) + 0.5) / _f64(sorted_places.len);
        distance_sum += @abs(place - exact.quantileOfRow(end_row, rank));
    }
    return distance_sum / _f64(sorted_places.len);
}

/// THE DOTS CHECKED FOR THE NOISE's MARGINALS AND ITS DISTANCE: enough that a Kolmogorov-Smirnov distance strays by
/// about 0.01, and W1 by a few thousandths.
const dot_count: usize = 20_000;

test "noise in the steps: none is the deterministic sampler to the bit - every landing where its path ends" {
    // At eta = 0 a step is `StepField.stepEnd`'s own and takes no draw, so each landing of the cloud is where the
    // sampler's path from its noise ends (`samplerPath`, a second road through the same steps): equal to the bit.
    const mixture: Mixture = try twoBumpsMixture();
    const tables: *exact.Tables = try freshTables(mixture);
    defer testing_allocator.destroy(tables);
    const field: *particles.StepField = try emptyStepField();
    defer testing_allocator.destroy(field);
    particles.fieldFromExact(tables, .eight, .velocity, field);
    const cloud: *particles.Cloud = try crossTwiceWithNoise(field, 0.0);
    defer testing_allocator.destroy(cloud);
    const landings: *const particles.Landings = &cloud.landings;
    try expect(landings.count > 1900);
    var vertices: [9]particles.BoardPoint = undefined;
    for (landings.noises[0..landings.count], landings.landed_xs[0..landings.count]) |noise, landed_x| {
        particles.samplerPath(field, noise, &vertices);
        try expect(vertices[8].x == landed_x);
    }
}

/// The score's worst gap the check below allows, relative to 1 + |s|: measured Dec 20 at 3.2e-12 over 10,812 places -
/// an identity, so rounding's alone.
const score_gap_bar: f64 = 1.0e-9;

test "the score read from the exact field's velocity is the closed form's, the mixture's d log p_t / dz" {
    // 10.4.1's identity, s = -(z + (1 - t) v) / t, on the tables' v at their own columns, against the score summed over
    // the mixture's Gaussians here (`closedFormScore`), at every row but the data's - wherever p_t holds mass.
    const mixture: Mixture = try twoBumpsMixture();
    const tables: *exact.Tables = try freshTables(mixture);
    defer testing_allocator.destroy(tables);
    var worst_gap: f64 = 0.0;
    var places_checked: usize = 0;
    for (0..exact.step_rows) |row_index| {
        const time: f64 = exact.rowTime(row_index);
        for (tables.rows[row_index].velocities, 0..) |velocity, column_index| {
            const place: f64 = exact.columnX(column_index);
            var density: f64 = undefined;
            const expected_score: f64 = closedFormScore(mixture, time, place, &density);
            const place_holds_mass: bool = density > 1.0e-3;
            if (!place_holds_mass) {
                continue;
            }
            const score: f64 = particles.scoreFromVelocity(place, time, velocity);
            worst_gap = @max(worst_gap, @abs(score - expected_score) / (1.0 + @abs(expected_score)));
            places_checked += 1;
        }
    }
    try expect(places_checked > 10_000);
    const is_close: bool = worst_gap < score_gap_bar;
    if (!is_close) {
        std.debug.print("the score's worst gap {e} over {d} places\n", .{ worst_gap, places_checked });
    }
    try expect(is_close);
}

/// The halfway check's bar: measured Dec 20 at 0.0114 without noise and 0.0124 with, against the 0.01 or so that
/// 20,000 true draws stray by.
const halfway_distance_bar: f64 = 0.02;

/// THE DOTS' CUMULATIVE AT t = 1/2 AGAINST p_(1/2)'s (the plan's 10.5's check, T6's probe line): `dot_count` noises
/// carried by the exact field's 64 Euler steps from t = 1 to t = 1/2 - row 32 - each step's noise at `noise_scale`;
/// their Kolmogorov-Smirnov distance to the exact row's cumulative.
fn halfwayDistance(
    tables: *const exact.Tables,
    field: *const particles.StepField,
    noise_scale: f64,
) !f64 {
    const halfway_steps: usize = exact.step_rows / 2;
    const places: []f64 = try testing_allocator.alloc(f64, dot_count);
    defer testing_allocator.free(places);
    carryDots(field, halfway_steps, noise_scale, 23, places);
    const halfway_row: *const exact.Row = &tables.rows[halfway_steps];
    var worst_gap: f64 = 0.0;
    for (places, 0..) |place, place_index| {
        const expected_share: f64 = particles.readColumns(&halfway_row.cumulatives, place);
        const share_before: f64 = _f64(place_index) / _f64(dot_count);
        const share_after: f64 = _f64(place_index + 1) / _f64(dot_count);
        worst_gap = @max(worst_gap, @max(@abs(expected_share - share_before), @abs(expected_share - share_after)));
    }
    return worst_gap;
}

test "noise in the steps keeps the marginals: dots carried to t = 1/2 spread as p_(1/2) does, with noise or without" {
    // The SDE's drift holds the score's pull (10.4.2), which keeps p_t where the noise alone would widen it: with eta
    // at 1 the dots at t = 1/2 follow the exact row's cumulative as closely as the ODE's do.
    const mixture: Mixture = try twoBumpsMixture();
    const tables: *exact.Tables = try freshTables(mixture);
    defer testing_allocator.destroy(tables);
    const field: *particles.StepField = try emptyStepField();
    defer testing_allocator.destroy(field);
    particles.fieldFromExact(tables, .sixty_four, .velocity, field);
    const without_noise: f64 = try halfwayDistance(tables, field, 0.0);
    const with_noise: f64 = try halfwayDistance(tables, field, 1.0);
    const both_are_close: bool = without_noise < halfway_distance_bar and with_noise < halfway_distance_bar;
    if (!both_are_close) {
        std.debug.print("halfway distances: {d:.4} without noise, {d:.4} with\n", .{ without_noise, with_noise });
    }
    try expect(both_are_close);
}

/// The counted field's halfway bar: measured Dec 20 at 0.0119 without noise and 0.0123 with eta 1 - the exact field's
/// 0.0114 and 0.0124 - so the exact field's bar.
const counted_halfway_distance_bar: f64 = halfway_distance_bar;

test "noise through the counted field keeps the marginals too: its score read from the counts' own velocities" {
    // V2 offers the noise over every field: through counting, the score's pull is read from counted velocities -
    // each cell's mean of e - x, a million pairs' worth (the counting check above: within 0.05 of the exact field) -
    // and the dots at t = 1/2 must still follow p_(1/2), with eta at 1 as without.
    const mixture: Mixture = try twoBumpsMixture();
    const tables: *exact.Tables = try freshTables(mixture);
    defer testing_allocator.destroy(tables);
    const quantile_table: QuantileTable = .of(mixture);
    const table: *counting.Table = try emptyCountingTable();
    defer testing_allocator.destroy(table);
    var generator: Random.DefaultPrng = .init(13);
    const random: Random = generator.random();
    for (0..1_000_000) |_| {
        table.splatPair(random.floatNorm(f64), quantile_table.draw(random.float(f64)));
    }
    const field: *particles.StepField = try emptyStepField();
    defer testing_allocator.destroy(field);
    counting.eulerFieldFromCounts(table, .sixty_four, field);
    const without_noise: f64 = try halfwayDistance(tables, field, 0.0);
    const with_noise: f64 = try halfwayDistance(tables, field, 1.0);
    const both_are_close: bool = without_noise < counted_halfway_distance_bar and
        with_noise < counted_halfway_distance_bar;
    if (!both_are_close) {
        std.debug.print("counted halfway distances: {d:.4} without noise, {d:.4} with\n", .{
            without_noise,
            with_noise,
        });
    }
    try expect(both_are_close);
}

test "noise in the steps corrects Euler's error: through 16 steps of two bumps, eta 1 lands under half as far" {
    // Measured Dec 20 over 20,000 dots: W1 to the drawing 0.0748 by the ODE's 16 Euler steps, 0.0214 with eta at 1 -
    // the score's pull draws back what each long step overshoots, as stochastic samplers are known to (true draws
    // read 0.006). A drift of the wrong sign, or no pull at all, would land further than the ODE.
    const mixture: Mixture = try twoBumpsMixture();
    const tables: *exact.Tables = try freshTables(mixture);
    defer testing_allocator.destroy(tables);
    const field: *particles.StepField = try emptyStepField();
    defer testing_allocator.destroy(field);
    particles.fieldFromExact(tables, .sixteen, .velocity, field);
    const places: []f64 = try testing_allocator.alloc(f64, dot_count);
    defer testing_allocator.free(places);
    carryDots(field, field.step_count, 0.0, 31, places);
    const without_noise: f64 = distanceToTheDrawing(places, tables);
    carryDots(field, field.step_count, 1.0, 31, places);
    const with_noise: f64 = distanceToTheDrawing(places, tables);
    const noise_lands_nearer: bool = with_noise < 0.5 * without_noise;
    if (!noise_lands_nearer) {
        std.debug.print("16 Euler steps: W1 {d:.4} without noise, {d:.4} with\n", .{ without_noise, with_noise });
    }
    try expect(noise_lands_nearer);
}

/// The cloud's readouts, measured Dec 20 over ten seeds of about 2,000 landings each: W1 at most 0.0545 without noise
/// and 0.0687 with eta at 1 - two bumps far apart, where the share landed on each side of the gap strays by a percent
/// and W1 with it by about 0.02 - and the order exactly 1 without noise, at most 0.48 with it.
const cloud_distance_bar: f64 = 0.08;
const noisy_order_bar: f64 = 0.6;

test "noise in the steps, eta 1 through 64 steps of two bumps: the cloud lands on the drawing, its order lost" {
    // The page's readouts on the cloud's own landings (`readLandings`, `rankCorrelation`): without noise every dot
    // keeps its rank, the correlation 1; with eta at 1 the order falls far under 1 while W1 stays within the landings'
    // scatter of the ODE's.
    const mixture: Mixture = try twoBumpsMixture();
    const tables: *exact.Tables = try freshTables(mixture);
    defer testing_allocator.destroy(tables);
    const field: *particles.StepField = try emptyStepField();
    defer testing_allocator.destroy(field);
    particles.fieldFromExact(tables, .sixty_four, .velocity, field);
    const scratch: []f64 = try testing_allocator.alloc(f64, particles.landing_capacity);
    defer testing_allocator.free(scratch);
    const room: *particles.RankRoom = try testing_allocator.create(particles.RankRoom);
    defer testing_allocator.destroy(room);
    var readouts: [2]particles.Readout = undefined;
    var orders: [2]f64 = undefined;
    for ([_]f64{ 0.0, 1.0 }, &readouts, &orders) |noise_scale, *readout, *order| {
        const cloud: *particles.Cloud = try crossTwiceWithNoise(field, noise_scale);
        defer testing_allocator.destroy(cloud);
        particles.readLandings(&cloud.landings, tables, scratch[0..particles.landing_capacity], readout);
        order.* = particles.rankCorrelation(&cloud.landings, room);
    }
    const results_are_as_said: bool = orders[0] > 0.99999 and orders[1] < noisy_order_bar and
        readouts[0].distance_to_drawing < cloud_distance_bar and readouts[1].distance_to_drawing < cloud_distance_bar;
    if (!results_are_as_said) {
        std.debug.print("eta 0: W1 {d:.4}, order {d:.5}; eta 1: W1 {d:.4}, order {d:.5}\n", .{
            readouts[0].distance_to_drawing,
            orders[0],
            readouts[1].distance_to_drawing,
            orders[1],
        });
    }
    try expect(results_are_as_said);
}

test "the rank correlation of hand-built landings: 1 in order, -1 reversed, ties at their mean rank, none on a point" {
    const room: *particles.RankRoom = try testing_allocator.create(particles.RankRoom);
    defer testing_allocator.destroy(room);
    var landings: particles.Landings = .{ .noises = undefined, .landed_xs = undefined, .count = 4, .next_index = 0 };
    landings.noises[0..4].* = .{ -1.0, 0.5, -0.2, 2.0 };
    // In order: the places rise with the noises (ranks 1, 3, 2, 4 both ways).
    landings.landed_xs[0..4].* = .{ 3.0, 7.0, 5.0, 9.0 };
    try expect(@abs(particles.rankCorrelation(&landings, room) - 1.0) < 1.0e-12);
    landings.landed_xs[0..4].* = .{ 9.0, 5.0, 7.0, 3.0 };
    try expect(@abs(particles.rankCorrelation(&landings, room) + 1.0) < 1.0e-12);
    // Two places shared: the noises' ranks 1, 3, 2, 4 against 1.5, 3.5, 1.5, 3.5 - by hand, offsets from 2.5 of
    // (-1.5, 0.5, -0.5, 1.5) and (-1, 1, -1, 1): a sum of products 4 over sqrt(5 * 4), 2 / sqrt(5).
    landings.landed_xs[0..4].* = .{ 1.0, 2.0, 1.0, 2.0 };
    try expect(@abs(particles.rankCorrelation(&landings, room) - 2.0 / sqrt(5.0)) < 1.0e-12);
    // Every landing on one place, as one Euler step leaves them - a hair apart by rounding: no order to read.
    landings.landed_xs[0..4].* = .{ 0.51, 0.51 + 1.0e-12, 0.51, 0.51 - 1.0e-12 };
    try expect(isNan(particles.rankCorrelation(&landings, room)));
}

/// HOW FAR `place` IS FROM THE NEAREST POINT of the training set `set` - a sample a draw fell on.
fn distanceToTheSet(set: *const Drawing, place: f64) f64 {
    var nearest: f64 = inf(f64);
    for (set.heights, 0..) |draws_here, sample_index| {
        const has_a_draw: bool = draws_here > 0.0;
        if (has_a_draw) {
            nearest = @min(nearest, @abs(place - target.sampleX(sample_index)));
        }
    }
    return nearest;
}

test "a training set: draws of the drawing, the same for one seed and size, another for another seed, all N counted" {
    const drawing_mixture: Mixture = try twoBumpsMixture();
    for (target.training_set_sizes) |size| {
        const set: Drawing = target.trainingSet(drawing_mixture, size, 1, 7);
        // Every draw counted, and each where the drawing has mass: none on an atom weighing under 1e-6 of it - the
        // quantile table read between its knots put one of 16 draws at 0.07, in the gap, where it weighs 1.7e-7.
        var draws_counted: f64 = 0.0;
        for (set.heights, drawing_mixture.weights) |draws_here, drawing_weight| {
            draws_counted += draws_here;
            const has_a_draw: bool = draws_here > 0.0;
            if (has_a_draw) {
                try expect(drawing_weight >= 1.0e-6);
            }
        }
        try expect(draws_counted == _f64(size));
        try expect(set.version == 7);
        try expect(std.meta.eql(set.heights, target.trainingSet(drawing_mixture, size, 1, 7).heights));
    }
    const first_set: Drawing = target.trainingSet(drawing_mixture, 16, 1, 7);
    const second_set: Drawing = target.trainingSet(drawing_mixture, 16, 2, 7);
    try expect(!std.meta.eql(first_set.heights, second_set.heights));
    // The draws are the drawing's: the largest set's cumulative against the drawing's own (`Mixture.cumulative`), by
    // Kolmogorov-Smirnov under 1.95 / sqrt(512) = 0.086, the 0.1% level for 512 draws - each draw a sample's
    // spacing from where it fell, a shift far under that.
    const largest_size: u32 = target.training_set_sizes[target.training_set_sizes.len - 1];
    const largest_set: Drawing = target.trainingSet(drawing_mixture, largest_size, 1, 7);
    var draws_below: f64 = 0.0;
    var worst_gap: f64 = 0.0;
    for (largest_set.heights, 0..) |draws_here, sample_index| {
        const has_a_draw: bool = draws_here > 0.0;
        if (!has_a_draw) {
            continue;
        }
        const drawn_share: f64 = drawing_mixture.cumulative(target.sampleX(sample_index));
        const share_before: f64 = draws_below / _f64(largest_size);
        draws_below += draws_here;
        const share_after: f64 = draws_below / _f64(largest_size);
        worst_gap = @max(worst_gap, @max(@abs(drawn_share - share_before), @abs(drawn_share - share_after)));
    }
    try expect(worst_gap < 1.95 / sqrt(_f64(largest_size)));
}

test "a training set switched off gives back the drawing's exact tables, bit for bit" {
    // The plan's 10.6: the page's tables, refreshed as its frames refresh them (`refreshStalestRow`, each row stamped
    // with the version it was made for), go from the drawing to its set and back - each switch moving the version on,
    // as the panel's `fieldDrawingHasChanged` does - and end where tables made for the drawing alone begin: nothing
    // of the set left in any row. Between, they are the set's: a row that kept the drawing's numbers would pass the
    // first comparison and fail this one.
    const drawing_mixture: Mixture = try twoBumpsMixture();
    const drawing_tables: *exact.Tables = try freshTables(drawing_mixture);
    defer testing_allocator.destroy(drawing_tables);
    const switched_tables: *exact.Tables = try freshTables(drawing_mixture);
    defer testing_allocator.destroy(switched_tables);
    var set: Drawing = target.trainingSet(drawing_mixture, 16, 1, drawing_mixture.version +% 1);
    const set_mixture: Mixture = Mixture.of(set) orelse return error.TestUnexpectedResult;
    while (switched_tables.refreshStalestRow(set_mixture)) {}
    const set_tables: *exact.Tables = try freshTables(set_mixture);
    defer testing_allocator.destroy(set_tables);
    for (switched_tables.rows, set_tables.rows) |switched_row, set_row| {
        try expect(std.meta.eql(switched_row, set_row));
    }
    set.version +%= 1;
    var drawing_again: Mixture = drawing_mixture;
    drawing_again.version = set.version;
    while (switched_tables.refreshStalestRow(drawing_again)) {}
    try expect(switched_tables.freshRowCount(drawing_again.version) == exact.time_rows);
    for (switched_tables.rows, drawing_tables.rows) |switched_row, drawing_row| {
        try expect(std.meta.eql(switched_row, drawing_row));
    }
}

/// THE TRAINING SET's LANDINGS, measured Dec 20 over 20,000 dots through 64 Euler steps of two bumps' set of 16 draws
/// (15 points): 94.6% within two atom widths of a point and 99.9% within four - each point an atom one sample wide,
/// a Gaussian, holds 95.4% of itself within two of its widths and all but 0.006% within four - where the drawing's
/// own field lands 59.6% within four of those points.
const set_landing_reach: f64 = 4.0 * Mixture.atom_width;
const set_landing_share_bar: f64 = 0.99;
const drawing_landing_share_bar: f64 = 0.75;

/// THE SHARE OF `sorted_places` within `set_landing_reach` of one of the training set `set`'s points.
fn shareNearTheSet(set: *const Drawing, sorted_places: []const f64) f64 {
    var near_count: usize = 0;
    for (sorted_places) |place| {
        const is_near: bool = distanceToTheSet(set, place) <= set_landing_reach;
        if (is_near) {
            near_count += 1;
        }
    }
    return _f64(near_count) / _f64(sorted_places.len);
}

test "the training set's exact field lands its dots on the set's points, where the drawing's field does not" {
    // The plan's 10.4.4: N draws of the drawing are a mixture of N atoms, and the closed forms give its field - which
    // lands every dot on a training point, as a Gaussian atom spreads it: 99% within four atom widths of one, while
    // the drawing's own field lands far fewer there. The page's readout of that share (`particles.shareOnPoints`,
    // one walk over places and points in order) agrees with the count here, each place against every point.
    const drawing_mixture: Mixture = try twoBumpsMixture();
    const set: Drawing = target.trainingSet(drawing_mixture, 16, 1, 0);
    const set_mixture: Mixture = Mixture.of(set) orelse return error.TestUnexpectedResult;
    const set_tables: *exact.Tables = try freshTables(set_mixture);
    defer testing_allocator.destroy(set_tables);
    const drawing_tables: *exact.Tables = try freshTables(drawing_mixture);
    defer testing_allocator.destroy(drawing_tables);
    const field: *particles.StepField = try emptyStepField();
    defer testing_allocator.destroy(field);
    const places: []f64 = try testing_allocator.alloc(f64, dot_count);
    defer testing_allocator.free(places);
    particles.fieldFromExact(set_tables, .sixty_four, .velocity, field);
    carryDots(field, field.step_count, 0.0, 41, places);
    const set_share: f64 = shareNearTheSet(&set, places);
    try expect(particles.shareOnPoints(&set, places) == set_share);
    particles.fieldFromExact(drawing_tables, .sixty_four, .velocity, field);
    carryDots(field, field.step_count, 0.0, 41, places);
    const drawing_share: f64 = shareNearTheSet(&set, places);
    try expect(particles.shareOnPoints(&set, places) == drawing_share);
    const shares_are_as_said: bool = set_share >= set_landing_share_bar and drawing_share <= drawing_landing_share_bar;
    if (!shares_are_as_said) {
        std.debug.print("near the set's points: {d:.4} by its field, {d:.4} by the drawing's\n", .{
            set_share,
            drawing_share,
        });
    }
    try expect(shares_are_as_said);
}

test "minibatch OT's pairs: a group of one is the pair at random, draw for draw; a group pairs its own draws by rank" {
    // The plan's 10.7: `counting.minibatchPairs` against the page's pair at random written out - a noise, then a share,
    // the drawing at the share - from a second generator of the same seed: a group of one the same numbers; a group of
    // 64 the same 64 noises and 64 draws, each put in order, the k-th noise with the k-th draw.
    const quantile_table: QuantileTable = .of(try twoBumpsMixture());
    var generator: Random.DefaultPrng = .init(17);
    var written_generator: Random.DefaultPrng = .init(17);
    const random: Random = generator.random();
    const written_random: Random = written_generator.random();
    var noise: [1]f64 = undefined;
    var data_x: [1]f64 = undefined;
    for (0..100) |_| {
        counting.minibatchPairs(random, &quantile_table, &noise, &data_x);
        const written_noise: f64 = written_random.floatNorm(f64);
        const written_data_x: f64 = quantile_table.draw(written_random.float(f64));
        try expect(noise[0] == written_noise);
        try expect(data_x[0] == written_data_x);
    }
    var noises: [64]f64 = undefined;
    var data_xs: [64]f64 = undefined;
    counting.minibatchPairs(random, &quantile_table, &noises, &data_xs);
    var written_noises: [64]f64 = undefined;
    var written_shares: [64]f64 = undefined;
    for (&written_noises, &written_shares) |*written_noise, *written_share| {
        written_noise.* = written_random.floatNorm(f64);
        written_share.* = written_random.float(f64);
    }
    sortSlice(f64, &written_noises, {}, std.sort.asc(f64));
    sortSlice(f64, &written_shares, {}, std.sort.asc(f64));
    for (noises, data_xs, written_noises, written_shares) |group_noise, group_data_x, written_noise, written_share| {
        try expect(group_noise == written_noise);
        try expect(group_data_x == quantile_table.draw(written_share));
    }
}

/// COUNTING BY MINIBATCH OT, measured Dec 20 on two bumps with a million pairs: its field's gap to the sorted
/// pairing's exact field 0.85 at B = 1, 0.39 at 4, 0.18 at 16 and 0.089 at 64 - about 1 / sqrt(B) - where the sorted
/// pairs, counted, leave 0.025, counting's own noise. The bar at 64 is 0.15.
const minibatch_sorted_gap_bar: f64 = 0.15;

test "counting by minibatch OT tends to the sorted pairing's field as its groups grow" {
    // The plan's 10.7: a million pairs counted in groups of B (`counting.minibatchPairs`), each B's field against the
    // sorted pairing's exact one (`exact.computeSortedRows`, from the drawing's closed forms): its gap shrinking at
    // every B from 1 to 64, and at 64 under the bar - a tenth of the pairs at random's.
    const mixture: Mixture = try twoBumpsMixture();
    const tables: *exact.Tables = try freshTables(mixture);
    defer testing_allocator.destroy(tables);
    const sorted: *exact.Tables = try sortedTablesOf(tables);
    defer testing_allocator.destroy(sorted);
    const quantile_table: QuantileTable = .of(mixture);
    const table: *counting.Table = try emptyCountingTable();
    defer testing_allocator.destroy(table);
    var noises: [64]f64 = undefined;
    var data_xs: [64]f64 = undefined;
    var gap_before: f64 = inf(f64);
    for ([_]usize{ 1, 4, 16, 64 }) |group_size| {
        table.clear();
        var generator: Random.DefaultPrng = .init(13);
        const random: Random = generator.random();
        var pairs_counted: usize = 0;
        while (pairs_counted < 1_000_000) : (pairs_counted += group_size) {
            counting.minibatchPairs(random, &quantile_table, noises[0..group_size], data_xs[0..group_size]);
            for (noises[0..group_size], data_xs[0..group_size]) |noise_x, data_x| {
                table.splatPair(noise_x, data_x);
            }
        }
        const sorted_gap: f64 = counting.fieldGap(table, sorted);
        try expect(sorted_gap < gap_before);
        gap_before = sorted_gap;
    }
    try expect(gap_before < minibatch_sorted_gap_bar);
}
