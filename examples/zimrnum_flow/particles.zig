//! examples/zimrnum_flow/particles.zig - THE CLOUD (`src/notes/zimrnum_flow_plan.md`, 4.6): particles drawn from the
//! noise at t = 1 and carried across the board to the drawing at t = 0 in K steps of 1/K - each along the instant's
//! velocity (Euler) or along the average velocity over the step (a jump), as the field says - and their landings
//! kept, each beside the noise it started from, for the bins, the map and the readouts. Pure: the page says what time
//! it is, and which field. In the papers' convention (exact.zig's header): a step back in time from t to t - 1/K takes
//! z to z - v / K. An Euler step may carry noise (the plan's 10.4, T1): the score read from v, the marginals kept, the
//! order lost - `noisyStepEnd`, and the order the landings kept, `rankCorrelation`.

const std = @import("std");
const zm = @import("zm");
const exact = @import("exact.zig");
const target = @import("target.zig");

const Random = std.Random;
const sortSlice = std.mem.sort;
const assertf = zm.assertf;
const clamp = zm.clamp;
const _f64 = zm._f64;
const _u32 = zm._u32;
const nan = zm.nan;
const sqrt = zm.sqrt;

/// Particles in the air at once: a steady stream, each crossing the board in `crossing_seconds`.
pub const particle_count: usize = 2000;
pub const crossing_seconds: f64 = 2.5;
/// Landings kept: the newest `landing_capacity`, each new one over the oldest.
pub const landing_capacity: usize = 4096;
/// A particle more than this many crossings behind the clock - the page paused, a tab hidden - starts afresh rather
/// than taking every step it missed: from fresh noise, but at its old place in the stream, so that the particles still
/// start one after another rather than all at once.
const crossings_behind_to_skip: f64 = 2.0;

/// THE SAMPLER's STEP COUNTS, K: the powers of two from 1 to 64 - each divides the tables' 64 step rows, so every
/// step starts on a row.
pub const Steps = enum(u3) {
    one,
    two,
    four,
    eight,
    sixteen,
    thirty_two,
    sixty_four,

    pub fn count(steps: Steps) usize {
        return @as(usize, 1) << @backingInt(steps);
    }
};

/// A ROW OF VALUES OVER THE EXACT TABLES' COLUMNS READ AT x, straight between the two columns around it - past the
/// board, its edge column's.
pub fn readColumns(values: *const [exact.columns]f64, x: f64) f64 {
    const last_column: f64 = _f64(exact.columns - 1);
    const position: f64 = clamp((x - exact.columnX(0)) / exact.column_spacing, 0.0, last_column);
    const left_column: usize = @min(zm.floori(usize, position), exact.columns - 2);
    const along: f64 = position - _f64(left_column);
    return values[left_column] + (values[left_column + 1] - values[left_column]) * along;
}

/// THE FIELD THE SAMPLER READS, one row of velocities a step over the exact tables' columns: for Euler, the instant's
/// velocity at the step's start time, t_k = 1 - k / K; for jumps, the average velocity over the step - the slope of
/// the chord from the path at t_k to the path at t_k - 1/K. Rows 0 to `step_count` - 1.
pub const StepField = struct {
    step_count: usize,
    velocities: [exact.step_rows][exact.columns]f64,

    /// Step `step_index`'s velocity at x (`readColumns`).
    pub fn velocityAt(field: *const StepField, step_index: usize, x: f64) f64 {
        return readColumns(&field.velocities[step_index], x);
    }

    /// WHERE STEP `step_index` TAKES A PARTICLE STARTING AT `start_x`: a step of 1/K back in time, from t_k to
    /// t_k - 1/K, takes z to z - v / K - the velocity is dz/dt, and the time runs back.
    pub fn stepEnd(field: *const StepField, step_index: usize, start_x: f64) f64 {
        const step_velocity: f64 = field.velocityAt(step_index, start_x);
        return start_x - step_velocity / _f64(field.step_count);
    }
};

/// THE SCORE FROM THE VELOCITY (the plan's 10.4.1): with z = (1 - t) x + t e and v = E[e - x | z], E[e | z] is
/// z + (1 - t) v, and Tweedie's formula makes the score of p_t, d log p_t / dz, -E[e | z] / t. Every source has v on
/// its time rows, so every source has the score. Not at t = 0, where p_t is the drawing itself.
pub fn scoreFromVelocity(place: f64, time: f64, velocity: f64) f64 {
    return -(place + (1.0 - time) * velocity) / time;
}

/// THE NOISE IN THE STEPS (the plan's 10.4.2, D34): its scale eta runs from 0 - the ODE, the page's Euler step - to
/// this.
pub const most_noise_scale: f64 = 2.0;

/// WHERE AN EULER STEP WITH NOISE TAKES A PARTICLE STARTING AT `start_x` (the plan's 10.4.2): the reverse of
/// dz = (v + g^2 s / 2) dt + g dW, whose marginals are p_t for any g, from t_k back to t_k - h -
/// z - h (v - g^2 s / 2) + g sqrt(h) xi, `standard_draw` its xi ~ N(0, 1). The noise's variance a unit of time is
/// g^2 = 2 eta t (D34): s grows as 1 / t near the data, and g^2 s / 2 = -eta (z + (1 - t) v) stays bounded where it
/// does not, while the noise itself dies at the data. Euler's field alone: under jumps the velocity is an average over
/// the step, which says nothing of the score (D35) - the page gives jumps no noise.
pub fn noisyStepEnd(
    field: *const StepField,
    step_index: usize,
    start_x: f64,
    noise_scale: f64,
    standard_draw: f64,
) f64 {
    const step_length: f64 = 1.0 / _f64(field.step_count);
    const start_time: f64 = 1.0 - _f64(step_index) * step_length;
    const velocity: f64 = field.velocityAt(step_index, start_x);
    const score: f64 = scoreFromVelocity(start_x, start_time, velocity);
    // g^2 / 2 at the step's start, g^2 = 2 eta t.
    const half_variance_rate: f64 = noise_scale * start_time;
    const drift: f64 = velocity - half_variance_rate * score;
    const spread: f64 = sqrt(2.0 * half_variance_rate * step_length);
    return start_x - drift * step_length + spread * standard_draw;
}

/// A STEP OF `field` FROM `start_x` with the noise at `noise_scale`: at 0 none - `StepField.stepEnd`'s own step, and no
/// draw taken, so that a cloud without noise is the deterministic sampler's to the bit.
fn stepFrom(
    field: *const StepField,
    step_index: usize,
    start_x: f64,
    noise_scale: f64,
    random: Random,
) f64 {
    const has_noise: bool = noise_scale > 0.0;
    if (!has_noise) {
        return field.stepEnd(step_index, start_x);
    }
    return noisyStepEnd(field, step_index, start_x, noise_scale, random.floatNorm(f64));
}

/// A place on the board, for drawing: its time - 1 at the noise, 0 at the drawing - and where across.
pub const BoardPoint = struct {
    time: f64,
    x: f64,
};

/// ONE PARTICLE: the noise it started from, its rank there, Phi(e) - its colour - when it started, and the step it is
/// in, from where to where.
pub const Particle = struct {
    noise: f64,
    rank: f64,
    start_seconds: f64,
    step_index: usize,
    step_start_x: f64,
    step_end_x: f64,

    /// WHERE the particle IS at `now_seconds`, for drawing - null before it starts - its time running from 1 at its
    /// start to 0 at its landing. Between two steps it is on the straight line from one to the next: at 64 steps
    /// a curve, at one a single straight jump.
    pub fn boardPoint(
        particle: *const Particle,
        step_count: usize,
        now_seconds: f64,
    ) ?BoardPoint {
        const progress: f64 = (now_seconds - particle.start_seconds) / crossing_seconds;
        const has_started: bool = progress >= 0.0;
        if (!has_started) {
            return null;
        }
        const steps_taken: f64 = progress * _f64(step_count) - _f64(particle.step_index);
        const step_progress: f64 = clamp(steps_taken, 0.0, 1.0);
        const x: f64 = particle.step_start_x + (particle.step_end_x - particle.step_start_x) * step_progress;
        return .{ .time = 1.0 - @min(progress, 1.0), .x = x };
    }
};

/// THE LANDINGS: where each particle started and where it landed, the newest `landing_capacity` of them.
pub const Landings = struct {
    noises: [landing_capacity]f64,
    landed_xs: [landing_capacity]f64,
    count: usize,
    next_index: usize,

    pub fn clear(landings: *Landings) void {
        landings.count = 0;
        landings.next_index = 0;
    }

    fn add(landings: *Landings, noise: f64, landed_x: f64) void {
        landings.noises[landings.next_index] = noise;
        landings.landed_xs[landings.next_index] = landed_x;
        landings.next_index = (landings.next_index + 1) % landing_capacity;
        landings.count = @min(landings.count + 1, landing_capacity);
    }
};

/// A particle's new start at `start_seconds`: fresh noise, and its first step's end from `field`, with the noise in the
/// steps at `noise_scale`.
fn launch(
    particle: *Particle,
    field: *const StepField,
    noise_scale: f64,
    random: Random,
    start_seconds: f64,
) void {
    const noise: f64 = random.floatNorm(f64);
    particle.* = .{
        .noise = noise,
        .rank = target.normalCumulative(noise),
        .start_seconds = start_seconds,
        .step_index = 0,
        .step_start_x = noise,
        .step_end_x = stepFrom(field, 0, noise, noise_scale, random),
    };
}

/// THE SAMPLER's PATH FROM `start_x` (the plan's section 8, R3b; the explainer's Figure 3): where the dots' own steps
/// (`StepField.stepEnd`) take a particle that starts there at t = 1, into `out_vertices` - K + 1 of them, the start
/// first, vertex k at t = 1 - k / K. Under Euler at one step the path runs straight to the drawing's mean; under jumps
/// its vertices sit on the exact path of its rank at every K.
pub fn samplerPath(
    field: *const StepField,
    start_x: f64,
    out_vertices: []BoardPoint,
) void {
    const step_count: usize = field.step_count;
    const has_room: bool = out_vertices.len == step_count + 1;
    assertf(has_room, @src(), "a path of {d} steps into room for {d} vertices", .{ step_count, out_vertices.len });
    out_vertices[0] = .{ .time = 1.0, .x = start_x };
    for (0..step_count) |step_index| {
        const step_end_time: f64 = 1.0 - _f64(step_index + 1) / _f64(step_count);
        const step_end_x: f64 = field.stepEnd(step_index, out_vertices[step_index].x);
        out_vertices[step_index + 1] = .{ .time = step_end_time, .x = step_end_x };
    }
}

/// THE CLOUD: the particles and their landings - the dots on the board.
pub const Cloud = struct {
    particles: [particle_count]Particle,
    landings: Landings,

    /// START AFRESH: every particle's start spread over the next crossing, so the stream is steady from its first
    /// second, and the landings emptied - they belong to another field, another K, or another noise.
    pub fn restart(
        cloud: *Cloud,
        field: *const StepField,
        noise_scale: f64,
        random: Random,
        now_seconds: f64,
    ) void {
        for (&cloud.particles, 0..) |*particle, particle_index| {
            const stagger: f64 = crossing_seconds * _f64(particle_index) / _f64(particle_count);
            launch(particle, field, noise_scale, random, now_seconds + stagger);
        }
        cloud.landings.clear();
    }

    /// ADVANCE TO `now_seconds`: each particle takes every step it has reached, its next step's end read from `field`,
    /// with the noise in the steps at `noise_scale` (`noisyStepEnd`; 0 under jumps); past its last step it lands - its
    /// noise and landing kept - and starts again from new noise one crossing later.
    pub fn advance(
        cloud: *Cloud,
        field: *const StepField,
        noise_scale: f64,
        random: Random,
        now_seconds: f64,
    ) void {
        const step_count: f64 = _f64(field.step_count);
        for (&cloud.particles) |*particle| {
            const crossings_behind: f64 = (now_seconds - particle.start_seconds) / crossing_seconds;
            const is_far_behind: bool = crossings_behind > crossings_behind_to_skip;
            if (is_far_behind) {
                const skipped_crossings: f64 = @floor(crossings_behind);
                const restart_seconds: f64 = particle.start_seconds + crossing_seconds * skipped_crossings;
                launch(particle, field, noise_scale, random, restart_seconds);
            }
            while (true) {
                const reached_step: f64 = step_count * (now_seconds - particle.start_seconds) / crossing_seconds;
                const has_finished_step: bool = reached_step >= _f64(particle.step_index + 1);
                if (!has_finished_step) {
                    break;
                }
                particle.step_index += 1;
                particle.step_start_x = particle.step_end_x;
                const has_landed: bool = particle.step_index >= field.step_count;
                if (has_landed) {
                    cloud.landings.add(particle.noise, particle.step_start_x);
                    launch(particle, field, noise_scale, random, particle.start_seconds + crossing_seconds);
                    continue;
                }
                particle.step_end_x = stepFrom(field, particle.step_index, particle.step_start_x, noise_scale, random);
            }
        }
    }
};

/// THE EXACT FIELD FOR K EULER STEPS: step k reads the instant's velocity at t = 1 - k / K - row k (64 / K) of the
/// tables.
fn eulerFieldFromExact(
    tables: *const exact.Tables,
    steps: Steps,
    out_field: *StepField,
) void {
    const step_count: usize = steps.count();
    const rows_per_step: usize = exact.step_rows / step_count;
    out_field.step_count = step_count;
    for (0..step_count) |step_index| {
        out_field.velocities[step_index] = tables.rows[step_index * rows_per_step].velocities;
    }
}

/// THE EXACT FIELD FOR K JUMPS: step k's average velocity at each column, (z - landing) K, the landing the exact jump
/// F_(t_(k+1))^-1(F_(t_k)(z)) from t_k back to t_(k+1) = t_k - 1/K - the slope of the chord of the true path over
/// the step (the plan's 1.5), so that `StepField.stepEnd` lands on the path.
fn jumpFieldFromExact(
    tables: *const exact.Tables,
    steps: Steps,
    out_field: *StepField,
) void {
    const step_count: usize = steps.count();
    const rows_per_step: usize = exact.step_rows / step_count;
    out_field.step_count = step_count;
    for (0..step_count) |step_index| {
        const from_row: usize = step_index * rows_per_step;
        for (&out_field.velocities[step_index], 0..) |*average_velocity, column_index| {
            const landing: f64 = tables.jumpLanding(from_row, from_row + rows_per_step, column_index);
            average_velocity.* = (exact.columnX(column_index) - landing) * _f64(step_count);
        }
    }
}

/// HOW A STEP IS TAKEN (the plan's 4.6): along the instant's velocity at the step's start - Euler, which at one step
/// lands every particle on E[x], since v(z, 1) = z - E[x] - or along the average velocity over the whole step, a jump:
/// the chord of the true path, which lands where the path does at any K.
pub const Along = enum {
    velocity,
    average_velocity,
};

/// THE EXACT FIELD FOR THE SAMPLER: K steps along the velocity or along the average velocity.
pub fn fieldFromExact(
    tables: *const exact.Tables,
    steps: Steps,
    along: Along,
    out_field: *StepField,
) void {
    switch (along) {
        .velocity => eulerFieldFromExact(tables, steps, out_field),
        .average_velocity => jumpFieldFromExact(tables, steps, out_field),
    }
}

/// Bins of the landings across the board.
pub const bin_count: usize = 64;
pub const bin_width: f64 = (target.highest_x - target.lowest_x) / _f64(bin_count);

/// The bin of `x` - the first or the last for an `x` past the board.
pub fn binOf(x: f64) usize {
    const position: f64 = clamp((x - target.lowest_x) / bin_width, 0.0, _f64(bin_count - 1));
    return zm.floori(usize, position);
}

/// THE LANDINGS READ (the plan's 4.7): each bin's count and its landings' summed rank - their mean is the colour the
/// bin is drawn in - the landings' distance to the drawing, W1, and the map's gap in rank, the RMS of
/// F_0(x) - Phi(e): x = T(e) says exactly that a landing's share of the drawing below it is its noise's rank. And
/// the cumulative gap at each of the exact tables' columns (`cumulativeGap`, the plan's 9.8).
pub const Readout = struct {
    bin_counts: [bin_count]u32,
    bin_rank_sums: [bin_count]f64,
    distance_to_drawing: f64,
    map_rank_gap: f64,
    cumulative_gaps: [exact.columns]f64,
};

/// THE CUMULATIVE GAP (the plan's 9.8, U2): at each of `xs` - in increasing order - the share of the landings at or
/// below it less the drawing's, F_landed(x) - F_drawn(x), into `out_gaps`; F_drawn is the exact t = 0 row's
/// cumulative, `end_row`. Zero everywhere for landings that are the drawing; its area is W1 (in one dimension W1 is
/// the area between the two cumulatives); a plateau between two bumps says a share landed on the wrong side of the
/// gap - positive, too much below. `sorted_landings` in increasing order.
pub fn cumulativeGap(
    sorted_landings: []const f64,
    end_row: *const exact.Row,
    xs: []const f64,
    out_gaps: []f64,
) void {
    const lengths_agree: bool = xs.len == out_gaps.len;
    assertf(lengths_agree, @src(), "{d} places into room for {d} gaps", .{ xs.len, out_gaps.len });
    const landing_count: f64 = _f64(sorted_landings.len);
    var landings_at_or_below: usize = 0;
    for (xs, out_gaps) |x, *gap| {
        while (landings_at_or_below < sorted_landings.len and sorted_landings[landings_at_or_below] <= x) {
            landings_at_or_below += 1;
        }
        const landed_share: f64 = _f64(landings_at_or_below) / landing_count;
        gap.* = landed_share - readColumns(&end_row.cumulatives, x);
    }
}

/// W1 BETWEEN `sorted_xs` AND THE DRAWING: in one dimension, the mean distance between the i-th smallest and the
/// drawing's quantile at (i + 1/2) / n - the exact t = 0 row's, `end_row` - its tables' drawing, or with a training set
/// on (the plan's 10.6), the set's or the drawing's own.
pub fn distanceToDrawing(sorted_xs: []const f64, end_row: *const exact.Row) f64 {
    var distance_sum: f64 = 0.0;
    const count: f64 = _f64(sorted_xs.len);
    for (sorted_xs, 0..) |x, rank_index| {
        const rank: f64 = (_f64(rank_index) + 0.5) / count;
        distance_sum += @abs(x - exact.quantileOfRow(end_row, rank));
    }
    return distance_sum / count;
}

/// READ THE LANDINGS against the exact answer, into `out_readout`: the drawing's quantiles and its cumulative F_0 are
/// the exact t = 0 row's, and each noise's rank is Phi in closed form. The map's gap is taken in rank, not in x: where
/// the drawing has an empty stretch, T jumps across it, and a landing just past the jump - a noise a hair from where
/// the jump lands - is off by the whole stretch in x but by almost nothing in rank. (Read in x with T straight between
/// columns, the one column across two bumps' gap alone gives perfect landings a gap of about 0.08, worked out by hand.)
/// `scratch` holds the landings sorted. Only the t = 0 row is read: it must be fresh.
pub fn readLandings(
    landings: *const Landings,
    tables: *const exact.Tables,
    scratch: *[landing_capacity]f64,
    out_readout: *Readout,
) void {
    out_readout.* = .{
        .bin_counts = @splat(0),
        .bin_rank_sums = @splat(0.0),
        .distance_to_drawing = 0.0,
        .map_rank_gap = 0.0,
        .cumulative_gaps = @splat(0.0),
    };
    const count: usize = landings.count;
    const has_landings: bool = count > 0;
    if (!has_landings) {
        return;
    }
    const end_row: *const exact.Row = &tables.rows[exact.step_rows];
    var squared_gap_sum: f64 = 0.0;
    for (landings.noises[0..count], landings.landed_xs[0..count]) |noise, landed_x| {
        const rank: f64 = target.normalCumulative(noise);
        const bin_index: usize = binOf(landed_x);
        out_readout.bin_counts[bin_index] += 1;
        out_readout.bin_rank_sums[bin_index] += rank;
        const rank_gap: f64 = readColumns(&end_row.cumulatives, landed_x) - rank;
        squared_gap_sum += rank_gap * rank_gap;
    }
    out_readout.map_rank_gap = sqrt(squared_gap_sum / _f64(count));
    const sorted_xs: []f64 = scratch[0..count];
    @memcpy(sorted_xs, landings.landed_xs[0..count]);
    sortSlice(f64, sorted_xs, {}, std.sort.asc(f64));
    out_readout.distance_to_drawing = distanceToDrawing(sorted_xs, end_row);
    var column_xs: [exact.columns]f64 = undefined;
    for (&column_xs, 0..) |*column_x, column_index| {
        column_x.* = exact.columnX(column_index);
    }
    cumulativeGap(sorted_xs, end_row, &column_xs, &out_readout.cumulative_gaps);
}

/// THE ROOM THE RANK CORRELATION WORKS IN (`rankCorrelation`): the landings in order, and their ranks by noise and by
/// place - 80 KB, kept beside the page's other rooms.
pub const RankRoom = struct {
    order: [landing_capacity]u32,
    noise_ranks: [landing_capacity]f64,
    landing_ranks: [landing_capacity]f64,
};

/// Landings this close together, every one, have collapsed onto one place - one Euler step lands every particle on the
/// drawing's mean (the plan's 1.5) - and keep no order to read: they differ by rounding alone.
const collapsed_spread: f64 = 1.0e-9;

/// The order `averageRanks` sorts by: the value at one index below the value at the other.
fn valueIsLess(values: []const f64, left_index: u32, right_index: u32) bool {
    return values[left_index] < values[right_index];
}

/// THE AVERAGE RANKS OF `values`, 1 to n, into `out_ranks` - a run of equal values sharing its run's mean rank -
/// `order` the room the values' indices are sorted in.
fn averageRanks(values: []const f64, order: []u32, out_ranks: []f64) void {
    for (order, 0..) |*value_index, position| {
        value_index.* = _u32(position);
    }
    sortSlice(u32, order, values, valueIsLess);
    var run_start: usize = 0;
    while (run_start < order.len) {
        var run_end: usize = run_start + 1;
        while (run_end < order.len and values[order[run_end]] == values[order[run_start]]) {
            run_end += 1;
        }
        const run_mean_rank: f64 = 0.5 * (_f64(run_start) + _f64(run_end - 1)) + 1.0;
        for (order[run_start..run_end]) |value_index| {
            out_ranks[value_index] = run_mean_rank;
        }
        run_start = run_end;
    }
}

/// THE ORDER THE LANDINGS KEPT (the plan's 10.4.3, T1): Spearman's rank correlation between their noises and their
/// places - the Pearson correlation of their ranks, a run of equal values sharing its average rank. 1 for any map that
/// keeps the order, the flow's quantile map among them (the plan's 1.2); lower as noise in the steps mixes the dots,
/// or as one long Euler step carries some past others (R6). NaN for fewer than two landings, or for landings collapsed
/// onto one place.
pub fn rankCorrelation(landings: *const Landings, room: *RankRoom) f64 {
    const count: usize = landings.count;
    const has_two_landings: bool = count >= 2;
    if (!has_two_landings) {
        return nan(f64);
    }
    const noises: []const f64 = landings.noises[0..count];
    const landed_xs: []const f64 = landings.landed_xs[0..count];
    var lowest_landing: f64 = landed_xs[0];
    var highest_landing: f64 = landed_xs[0];
    for (landed_xs) |landed_x| {
        lowest_landing = @min(lowest_landing, landed_x);
        highest_landing = @max(highest_landing, landed_x);
    }
    const landings_have_collapsed: bool = highest_landing - lowest_landing < collapsed_spread;
    if (landings_have_collapsed) {
        return nan(f64);
    }
    averageRanks(noises, room.order[0..count], room.noise_ranks[0..count]);
    averageRanks(landed_xs, room.order[0..count], room.landing_ranks[0..count]);
    const mean_rank: f64 = 0.5 * (_f64(count) + 1.0);
    var product_sum: f64 = 0.0;
    var noise_square_sum: f64 = 0.0;
    var landing_square_sum: f64 = 0.0;
    for (room.noise_ranks[0..count], room.landing_ranks[0..count]) |noise_rank, landing_rank| {
        const noise_offset: f64 = noise_rank - mean_rank;
        const landing_offset: f64 = landing_rank - mean_rank;
        product_sum += noise_offset * landing_offset;
        noise_square_sum += noise_offset * noise_offset;
        landing_square_sum += landing_offset * landing_offset;
    }
    return product_sum / sqrt(noise_square_sum * landing_square_sum);
}

/// HOW NEAR A LANDING IS TO A TRAINING POINT TO BE ON IT (the plan's 10.6): four atom widths - each point an atom one
/// sample wide, a Gaussian, holding all but 0.006% of itself within four of its widths.
pub const point_reach: f64 = 4.0 * target.Mixture.atom_width;

/// The first sample at or after `start_index` that `points` puts a draw on - `target.sample_count` when none does.
fn nextPointFrom(points: *const target.Drawing, start_index: usize) usize {
    var sample_index: usize = start_index;
    while (sample_index < target.sample_count and points.heights[sample_index] == 0.0) {
        sample_index += 1;
    }
    return sample_index;
}

/// THE SHARE OF `sorted_places` ON A POINT of `points` - a training set, a drawing of spikes (`target.trainingSet`) -
/// within `point_reach` of one (the plan's 10.6): one walk over the places and the points together, each place's
/// nearest point the last at or below it or the first above it. 0 for no places.
pub fn shareOnPoints(points: *const target.Drawing, sorted_places: []const f64) f64 {
    const has_places: bool = sorted_places.len > 0;
    if (!has_places) {
        return 0.0;
    }
    var on_count: usize = 0;
    var point_below: ?f64 = null;
    var next_point: usize = nextPointFrom(points, 0);
    for (sorted_places) |place| {
        while (next_point < target.sample_count and target.sampleX(next_point) <= place) {
            point_below = target.sampleX(next_point);
            next_point = nextPointFrom(points, next_point + 1);
        }
        const below_is_near: bool = if (point_below) |below| place - below <= point_reach else false;
        const above_is_near: bool = next_point < target.sample_count and
            target.sampleX(next_point) - place <= point_reach;
        const is_on_a_point: bool = below_is_near or above_is_near;
        if (is_on_a_point) {
            on_count += 1;
        }
    }
    return _f64(on_count) / _f64(sorted_places.len);
}

/// THE NOISE FLOOR OF W1 (the plan's 4.7): the distance to the drawing of `landing_capacity` true draws of it, each the
/// exact t = 0 row's quantile at a uniform share - what perfect landings read, give or take: one set of draws strays
/// from another by tens of percent. `scratch` holds the draws sorted.
pub fn noiseFloor(
    tables: *const exact.Tables,
    random: Random,
    scratch: *[landing_capacity]f64,
) f64 {
    const end_row: *const exact.Row = &tables.rows[exact.step_rows];
    for (scratch) |*draw| {
        draw.* = exact.quantileOfRow(end_row, random.float(f64));
    }
    sortSlice(f64, scratch, {}, std.sort.asc(f64));
    return distanceToDrawing(scratch, end_row);
}

/// THE SAMPLER's MEASURE (the plan's S3c and 9.8): W1 between the drawing and where `measure_start_count` fixed noises
/// land - the noise's own quantiles, Phi^-1((i + 1/2) / n) - each carried through a field's K steps by the dots' own
/// step (`StepField.stepEnd`). No ring of landings and no clock: the number moves only when the field does, so it can
/// be charted as a network learns, and set against the steps' count (R8).
pub const measure_start_count: usize = 512;

/// Halvings of the board's width 8 in a bisection: under 1e-14 of a unit.
const bisection_halvings: usize = 50;

/// The noise's quantile at `rank`: Phi^-1 by bisection on `target.normalCumulative` over the board's places, where
/// every rank the measure asks for lies (the outermost, 1/1024, is at -3.1).
fn noiseQuantile(rank: f64) f64 {
    var low: f64 = target.lowest_x;
    var high: f64 = target.highest_x;
    for (0..bisection_halvings) |_| {
        const middle: f64 = 0.5 * (low + high);
        const middle_is_below: bool = target.normalCumulative(middle) < rank;
        if (middle_is_below) {
            low = middle;
        } else {
            high = middle;
        }
    }
    return 0.5 * (low + high);
}

/// THE MEASURE's STARTS, made once: noise quantile i at the rank (i + 1/2) / n.
pub fn measureStarts(out_starts: *[measure_start_count]f64) void {
    for (out_starts, 0..) |*start, start_index| {
        const rank: f64 = (_f64(start_index) + 0.5) / _f64(measure_start_count);
        start.* = noiseQuantile(rank);
    }
}

/// THE MEASURE ITSELF: every start carried through `field`'s K steps, the landings sorted into `scratch`, and their W1
/// to the drawing - the exact t = 0 row's quantiles (`distanceToDrawing`, as the ring's readout). Only that row of
/// `tables` is read: it must be fresh.
pub fn distanceAfterSteps(
    field: *const StepField,
    starts: *const [measure_start_count]f64,
    tables: *const exact.Tables,
    scratch: *[measure_start_count]f64,
) f64 {
    for (scratch, starts) |*landing, start| {
        var x: f64 = start;
        for (0..field.step_count) |step_index| {
            x = field.stepEnd(step_index, x);
        }
        landing.* = x;
    }
    sortSlice(f64, scratch, {}, std.sort.asc(f64));
    return distanceToDrawing(scratch, &tables.rows[exact.step_rows]);
}

/// THE STEPS' COUNTS R8 READS, K = 1 to 64 - every `Steps` - in order.
pub const step_choice_count: usize = 7;

/// R8 FOR THE EXACT FIELD (the plan's S3c, 9.8): the sampler's measure at every K, along the velocity or the average
/// velocity of `field_tables` - the pairing's - against the drawing of `drawing_tables` - the independent pairs', whose
/// t = 0 row is the drawing's own (the sorted pairing's is made from lines) - into `out_distances`, K = 2^i at index
/// i. `field` and `scratch` are rooms it works in.
pub fn exactDistancesOverSteps(
    field_tables: *const exact.Tables,
    drawing_tables: *const exact.Tables,
    along: Along,
    starts: *const [measure_start_count]f64,
    field: *StepField,
    scratch: *[measure_start_count]f64,
    out_distances: *[step_choice_count]f64,
) void {
    for (out_distances, 0..) |*distance, choice_index| {
        const steps: Steps = @fromBackingInt(@intCast(choice_index));
        fieldFromExact(field_tables, steps, along, field);
        distance.* = distanceAfterSteps(field, starts, drawing_tables, scratch);
    }
}

/// THE TRANSPORT MAP's LINE, for the map plot: T(e) (`exact.Tables.transportMap`) at each column's e. Where the
/// drawing has an empty stretch, T jumps across it between two columns.
pub fn mapLine(tables: *const exact.Tables, out_landed_xs: *[exact.columns]f64) void {
    for (out_landed_xs, 0..) |*landed_x, column_index| {
        landed_x.* = tables.transportMap(exact.columnX(column_index));
    }
}
