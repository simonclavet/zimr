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
const float64 = zm.float64;
const inf = zm.inf;
const pi = zm.pi;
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
    const last_column: f64 = float64(exact.columns - 1);
    const position: f64 = clamp((x - target.lowest_x) / exact.column_spacing, 0.0, last_column);
    const left_column: usize = @min(zm.floori(usize, position), exact.columns - 2);
    const along: f64 = position - float64(left_column);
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

/// THE CLOUD ON `field` FOR TWO CROSSINGS, every particle landed at least once - on the heap: 160 KB.
fn crossTwice(field: *const particles.StepField) !*particles.Cloud {
    const cloud: *particles.Cloud = try testing_allocator.create(particles.Cloud);
    const no_landings: particles.Landings = .{
        .noises = undefined,
        .landed_xs = undefined,
        .count = 0,
        .next_index = 0,
    };
    cloud.* = .{ .particles = undefined, .landings = no_landings };
    var generator: Random.DefaultPrng = .init(7);
    cloud.restart(field, generator.random(), 0.0);
    cloud.advance(field, generator.random(), 2.0 * particles.crossing_seconds);
    return cloud;
}

/// Where a particle at `start_x` on row `first_row` (an even one) lands, carried by the table's velocity, dz/dt = v, by
/// RK4 from that row's time back to 0 - each step two rows long, so that its middle is a row of its own, and negative:
/// the time runs back.
fn landingByRk4From(tables: *const exact.Tables, first_row: usize, start_x: f64) f64 {
    const time_step: f64 = -2.0 / float64(exact.step_rows);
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
        const x: f64 = -4.5 + 0.01 * float64(point_index);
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
        const share: f64 = float64(knot_index) / float64(last_knot);
        try expect(@abs(mixture.cumulative(table.knots[knot_index]) - share) < 1.0e-5);
        try expect(table.knots[knot_index] >= table.knots[knot_index - 1]);
    }
}

test "a draw is the quantile table read straight between two knots, clamped to its ends" {
    const mixture: Mixture = try twoBumpsMixture();
    const table: QuantileTable = .of(mixture);
    const last_knot: usize = target.quantile_knot_count - 1;
    const knot_span: f64 = 1.0 / float64(last_knot);
    // A share of exactly knot k's draws knot k; halfway to the next knot's, halfway between the two.
    for ([_]usize{ 0, 1, 300, 512, 1023 }) |knot_index| {
        const knot_share: f64 = float64(knot_index) * knot_span;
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
        const time: f64 = float64(step_index) / float64(step_count);
        const covariance: f64 = time - (1.0 - time) * spread * spread;
        const path_spread: f64 = gaussianPathSpread(time);
        const conditional_variance: f64 = 1.0 + spread * spread - covariance * covariance / (path_spread * path_spread);
        const is_end: bool = step_index == 0 or step_index == step_count;
        const is_odd: bool = step_index % 2 == 1;
        const simpson_weight: f64 = if (is_end) 1.0 else if (is_odd) 4.0 else 2.0;
        simpson_sum += simpson_weight * conditional_variance;
    }
    const integral: f64 = simpson_sum / (3.0 * float64(step_count));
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
    cloud.advance(field, generator.random(), 2.0 * particles.crossing_seconds + 10.0);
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
        const mean_rank: f64 = rank_sum / float64(landed_in_bin);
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
    const floor_mean: f64 = floor_sum / float64(floor_draw_count);
    // Of n true draws, the share below x is Binomial(n, F(x)) / n, whose mean distance from F(x) is
    // sqrt(2 F (1 - F) / (pi n)) - so W1, that distance's integral over x, is on average sqrt(2 / (pi n)) times the
    // integral of sqrt(F (1 - F)): for N(mu, s^2), s times N(0, 1)'s own, taken by Simpson's rule over 16 spreads. One
    // set of draws strays from the mean by about 40%, so a hundred sets' mean by 4%: the bar is 15%.
    const step_count: usize = 1600;
    const step: f64 = 16.0 / float64(step_count);
    var simpson_sum: f64 = 0.0;
    for (0..step_count + 1) |step_index| {
        const share_below: f64 = target.normalCumulative(-8.0 + step * float64(step_index));
        const is_end: bool = step_index == 0 or step_index == step_count;
        const is_odd: bool = step_index % 2 == 1;
        const simpson_weight: f64 = if (is_end) 1.0 else if (is_odd) 4.0 else 2.0;
        simpson_sum += simpson_weight * sqrt(share_below * (1.0 - share_below));
    }
    const standard_integral: f64 = simpson_sum * step / 3.0;
    const draw_count: f64 = float64(particles.landing_capacity);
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
    const cell_count: f64 = float64(exact.step_rows * exact.columns);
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
    const draw_count: f64 = float64(draws.len);
    var largest_distance: f64 = 0.0;
    for (draws, 0..) |draw, draw_index| {
        const share: f64 = mixture.cumulative(draw);
        const share_below: f64 = float64(draw_index) / draw_count;
        const share_at: f64 = float64(draw_index + 1) / draw_count;
        largest_distance = @max(largest_distance, @max(@abs(share - share_below), @abs(share_at - share)));
    }
    const knot_share: f64 = 1.0 / float64(target.quantile_knot_count - 1);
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
        const share_below: f64 = (float64(pair_index) + 0.5) / 13.0;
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

/// An empty step field, on the heap: 128 KB.
fn emptyStepField() !*particles.StepField {
    const field: *particles.StepField = try testing_allocator.create(particles.StepField);
    field.* = .{ .step_count = 0, .velocities = undefined };
    return field;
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
