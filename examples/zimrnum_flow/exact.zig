//! examples/zimrnum_flow/exact.zig - THE EXACT ANSWER (`src/notes/zimrnum_flow_plan.md`, 1.2, 1.3, 1.7 and 4.4): for
//! the drawing's mixture, on a grid of times and places, the path of densities p_t, its cumulative F_t and the velocity
//! v(z, t) = E[e - x | z_t = z], each in closed form - what moves the particles in the exact mode, and what counting
//! and the networks are measured against. In f64. A row costs milliseconds, so the page refreshes the stalest rows a
//! few a frame (`Tables.refreshStalestRow`), never the whole grid at once. The sorted pairing's rows
//! (`computeSortedRows`) cost little: they follow from its straight lines alone.
//!
//! THE PAPERS' CONVENTION - MeanFlow's and iMF's (the plan's section 8, D14): x a draw of the drawing - the data - and
//! e a draw of the noise, N(0, 1); z_t = (1 - t) x + t e the point at time t on their straight line, the data at t = 0
//! and the noise at t = 1; its velocity dz_t/dt = e - x. The sampler runs back from t = 1 to 0. The board's place - z
//! in the formulas - is `x` in the code, the plots' axis: at t = 0 it holds the data's x, at t = 1 the noise's e.

const zm = @import("zm");
const target = @import("target.zig");

const assertf = zm.assertf;
const _f64 = zm._f64;
const inf = zm.inf;
const sqrt = zm.sqrt;

const Mixture = target.Mixture;

/// The grid's times, t_j = 1 - j / 64 for j from 0 to 64: the sampler's step times from the noise's own, t = 1 -
/// every K it offers divides 64 - then t = 0, the data's own.
pub const step_rows: usize = 64;
pub const time_rows: usize = step_rows + 1;
/// The grid's places: x evenly over the board, both ends included.
pub const columns: usize = 256;
pub const column_spacing: f64 = (target.highest_x - target.lowest_x) / _f64(columns - 1);
/// Past this many spreads from x, an atom's density is under 1e-14 of its peak, and its cumulative is 0 or 1.
const reach_in_spreads: f64 = 8.0;

pub fn rowTime(row_index: usize) f64 {
    return 1.0 - _f64(row_index) / _f64(step_rows);
}

pub fn columnX(column_index: usize) f64 {
    return target.lowest_x + column_spacing * _f64(column_index);
}

/// THE PATH's SPREAD GIVEN AN ATOM, S_t = sqrt(t^2 + (1 - t)^2 sigma_d^2): the noise's share, t, shrinking as the
/// atom's own width grows in (the plan's 1.3) - 1 at t = 1, sigma_d at t = 0, never 0.
pub fn pathSpread(time: f64) f64 {
    const noise_share: f64 = time;
    const atom_share: f64 = (1.0 - time) * Mixture.atom_width;
    return sqrt(noise_share * noise_share + atom_share * atom_share);
}

/// One row of the exact answer, at one time: p_t, F_t and v at each column.
pub const Row = struct {
    densities: [columns]f64,
    cumulatives: [columns]f64,
    velocities: [columns]f64,
};

/// THE EXACT ANSWER AT ONE POINT of the board: p_t(z), F_t(z) and v(z, t) - a column of `computeRow`'s, or the probe's
/// point.
pub const PointAnswer = struct {
    density: f64,
    cumulative: f64,
    velocity: f64,
};

/// THE ANSWER AT `place` z AND `time` t for `mixture` (the plan's 1.3). Over the atoms a, with
/// u_a = (z - (1 - t) mu_a) / S_t:
///
///     p_t(z)  = sum_a w_a phi(u_a) / S_t
///     F_t(z)  = sum_a w_a Phi(u_a)
///     v(z, t) = sum_a w_a phi(u_a) [c_t (z - (1 - t) mu_a) - mu_a] / sum_a w_a phi(u_a)
///     c_t     = (t - (1 - t) sigma_d^2) / S_t^2
///
/// WHY: given the atom, x ~ N(mu_a, sigma_d^2) and e ~ N(0, 1) are independent Gaussians, so e - x and
/// z_t = (1 - t) x + t e are jointly Gaussian - and the mean of one given the other is a straight line in it: the
/// bracket, E[e - x | z_t = z, a], through their means, -mu_a and (1 - t) mu_a, its slope c_t their covariance over
/// z_t's variance, t - (1 - t) sigma_d^2 over S_t^2. The velocity averages the brackets, each atom weighted by how
/// likely it is to have put the particle at z - its share of the density there. An atom past `reach_in_spreads` counts
/// whole in the cumulative when below z, not at all when above, and nothing in the density. Where no atom is in reach,
/// the velocity is the nearest atom's bracket: the posterior's limit there.
pub fn answerAt(mixture: Mixture, time: f64, place: f64) PointAnswer {
    const spread: f64 = pathSpread(time);
    const data_share: f64 = 1.0 - time;
    const regression_slope: f64 = (time - data_share * Mixture.atom_width * Mixture.atom_width) / (spread * spread);
    var weighted_density: f64 = 0.0;
    var cumulative: f64 = 0.0;
    var weighted_velocity: f64 = 0.0;
    var nearest_in_spreads: f64 = inf(f64);
    var nearest_bracket: f64 = 0.0;
    for (mixture.weights, 0..) |weight, atom_index| {
        const has_weight: bool = weight > 0.0;
        if (!has_weight) {
            continue;
        }
        const atom_x: f64 = target.sampleX(atom_index);
        const path_center: f64 = data_share * atom_x;
        const standardised: f64 = (place - path_center) / spread;
        const bracket: f64 = regression_slope * (place - path_center) - atom_x;
        const distance_in_spreads: f64 = @abs(standardised);
        if (distance_in_spreads < nearest_in_spreads) {
            nearest_in_spreads = distance_in_spreads;
            nearest_bracket = bracket;
        }
        const is_in_reach: bool = distance_in_spreads <= reach_in_spreads;
        if (!is_in_reach) {
            const lies_below_place: bool = standardised > 0.0;
            if (lies_below_place) {
                cumulative += weight;
            }
            continue;
        }
        const atom_density: f64 = weight * target.normalDensity(standardised);
        weighted_density += atom_density;
        cumulative += weight * target.normalCumulative(standardised);
        weighted_velocity += atom_density * bracket;
    }
    const has_density: bool = weighted_density > 0.0;
    const answer: PointAnswer = .{
        .density = weighted_density / spread,
        .cumulative = cumulative,
        .velocity = if (has_density) weighted_velocity / weighted_density else nearest_bracket,
    };
    return answer;
}

/// THE ROW AT `time` for `mixture`: the exact answer at every column's place (`answerAt`).
pub fn computeRow(mixture: Mixture, time: f64, out_row: *Row) void {
    for (0..columns) |column_index| {
        const answer: PointAnswer = answerAt(mixture, time, columnX(column_index));
        out_row.densities[column_index] = answer.density;
        out_row.cumulatives[column_index] = answer.cumulative;
        out_row.velocities[column_index] = answer.velocity;
    }
}

/// THE PAIRS THROUGH A POINT (the plan's section 8, R3a; the explainer's Figure 2): every pair (x, e) whose straight
/// line passes through (t, z) - (1 - t) x + t e = z - weighed by how likely it is to pass there: the posterior of x
/// given z_t = z. Atom by atom, its share r_a - its weight times its path's density at z, as `answerAt` weighs the
/// atoms, over their sum - and its data end, the atom's posterior mean,
///
///     x_a = mu_a + (1 - t) sigma_d^2 (z - (1 - t) mu_a) / S_t^2
///
/// its noise end e_a = (z - (1 - t) x_a) / t, its slope e_a - x_a = (z - x_a) / t. The slope is straight in x, so
/// the shares' average of the slopes is the posterior's: E[e - x | z_t = z] = v(z, t), flow matching's definition
/// pair by pair - a second road to `answerAt`'s velocity. The atoms stay in their order, and so do their data ends:
/// x_a rises with mu_a, at t^2 / S_t^2. Where no atom is in reach, the nearest one alone. The time must be past 0: at
/// t = 0 every noise passes through z, and its pairs say nothing.
pub const PairsThrough = struct {
    time: f64,
    place: f64,
    shares: [target.sample_count]f64,
    data_xs: [target.sample_count]f64,

    /// The noise end of the pair through the point from `data_x`.
    pub fn noiseEnd(pairs: *const PairsThrough, data_x: f64) f64 {
        return (pairs.place - (1.0 - pairs.time) * data_x) / pairs.time;
    }

    /// The pairs' average slope, e - x, each by its share: the velocity at the point.
    // lint:off dead-code: analytical property verified by zimrnum_flow tests
    pub fn averageSlope(pairs: *const PairsThrough) f64 {
        var slope_sum: f64 = 0.0;
        for (pairs.shares, pairs.data_xs) |share, data_x| {
            slope_sum += share * (pairs.noiseEnd(data_x) - data_x);
        }
        return slope_sum;
    }

    /// THE DATA END AT A SHARE of the pairs from below, `share_below` in (0, 1): the first atom whose cumulative share
    /// reaches it - the posterior's quantile, for the lines the probe draws.
    pub fn quantileDataX(pairs: *const PairsThrough, share_below: f64) f64 {
        var cumulative_share: f64 = 0.0;
        var last_with_share: usize = 0;
        for (pairs.shares, 0..) |share, atom_index| {
            const has_share: bool = share > 0.0;
            if (!has_share) {
                continue;
            }
            last_with_share = atom_index;
            cumulative_share += share;
            const reaches_share: bool = cumulative_share >= share_below;
            if (reaches_share) {
                return pairs.data_xs[atom_index];
            }
        }
        return pairs.data_xs[last_with_share];
    }
};

/// THE PAIRS THROUGH (`time`, `place`) for `mixture`, into `out_pairs` (`PairsThrough`).
pub fn pairsThrough(
    mixture: Mixture,
    time: f64,
    place: f64,
    out_pairs: *PairsThrough,
) void {
    const time_is_past_zero: bool = time > 0.0;
    assertf(time_is_past_zero, @src(), "the pairs through a point at t = {d}: every noise passes there", .{time});
    out_pairs.* = .{ .time = time, .place = place, .shares = @splat(0.0), .data_xs = @splat(0.0) };
    const spread: f64 = pathSpread(time);
    const data_share: f64 = 1.0 - time;
    const posterior_gain: f64 = data_share * Mixture.atom_width * Mixture.atom_width / (spread * spread);
    var share_sum: f64 = 0.0;
    var nearest_in_spreads: f64 = inf(f64);
    var nearest_atom: usize = 0;
    for (mixture.weights, &out_pairs.shares, &out_pairs.data_xs, 0..) |weight, *share, *data_x, atom_index| {
        const atom_x: f64 = target.sampleX(atom_index);
        const path_center: f64 = data_share * atom_x;
        data_x.* = atom_x + posterior_gain * (place - path_center);
        const has_weight: bool = weight > 0.0;
        if (!has_weight) {
            continue;
        }
        const standardised: f64 = (place - path_center) / spread;
        const distance_in_spreads: f64 = @abs(standardised);
        if (distance_in_spreads < nearest_in_spreads) {
            nearest_in_spreads = distance_in_spreads;
            nearest_atom = atom_index;
        }
        const is_in_reach: bool = distance_in_spreads <= reach_in_spreads;
        if (is_in_reach) {
            share.* = weight * target.normalDensity(standardised);
            share_sum += share.*;
        }
    }
    const has_shares: bool = share_sum > 0.0;
    if (!has_shares) {
        out_pairs.shares[nearest_atom] = 1.0;
        return;
    }
    for (&out_pairs.shares) |*share| {
        share.* /= share_sum;
    }
}

/// THE BISECTION's REACH for a rank's place: the board's places and the noise's reach past them - a rank of the
/// noise's own far tail, at t = 1, lies past the board - halved until the step is under 1e-14.
const lowest_bisected_place: f64 = target.lowest_x - 2.0;
const highest_bisected_place: f64 = target.highest_x + 2.0;
const place_halvings: usize = 50;

/// THE PLACE OF A RANK AT ANY TIME (the plan's 1.8): F_t^-1(rank), by bisection on the closed form's cumulative
/// (`answerAt`) - exact at any time, a row's or not, where a row's quantile (`quantileOfRow`) reads straight between
/// two columns.
pub fn placeOfRank(mixture: Mixture, time: f64, rank: f64) f64 {
    var low: f64 = lowest_bisected_place;
    var high: f64 = highest_bisected_place;
    for (0..place_halvings) |_| {
        const middle: f64 = 0.5 * (low + high);
        const middle_is_below: bool = answerAt(mixture, time, middle).cumulative < rank;
        if (middle_is_below) {
            low = middle;
        } else {
            high = middle;
        }
    }
    return 0.5 * (low + high);
}

/// THE PATH THROUGH (`time`, `place`) AT `other_time`: the particle keeps its rank (the plan's 1.2), so it is at
/// F_other^-1(F_time(place)) - Z_(t->r)(z) in the plan's 1.8, for any two times.
pub fn pathPlace(mixture: Mixture, time: f64, place: f64, other_time: f64) f64 {
    const rank: f64 = answerAt(mixture, time, place).cumulative;
    return placeOfRank(mixture, other_time, rank);
}

/// Below this length a chord is its tangent: u(z, t, t) = v(z, t), the boundary (the plan's 1.8).
const shortest_chord: f64 = 1.0e-9;

/// THE AVERAGE VELOCITY u(z, r, t) (the plan's 1.8): the slope of the chord from the point (t, z) back to where its
/// path is at time r <= t - (z - Z) / (t - r) - and, as the chord shrinks to nothing, the tangent's, v.
pub fn averageVelocity(mixture: Mixture, time: f64, place: f64, landing_time: f64) f64 {
    const chord_length: f64 = time - landing_time;
    const is_the_boundary: bool = chord_length < shortest_chord;
    if (is_the_boundary) {
        return answerAt(mixture, time, place).velocity;
    }
    const landing: f64 = pathPlace(mixture, time, place, landing_time);
    return (place - landing) / chord_length;
}

/// THE LABEL's SPREAD AT A POINT (the plan's 1.11): sd(e - x | z_t = z), how far the pairs' slopes through the point
/// scatter about their average, v. On a pair's line e - x = (z - x) / t, so Var(e - x | z) = Var(x | z) / t^2; given
/// its atom, x's posterior is a Gaussian of variance sigma_d^2 t^2 / S_t^2 about the atom's posterior mean x_a
/// (`pairsThrough`'s data end), so Var(x | z) = sum_a r_a (sigma_d^2 t^2 / S_t^2 + x_a^2) - (sum_a r_a x_a)^2, r_a the
/// atoms' shares. The time must be past 0.
pub fn labelSpread(
    mixture: Mixture,
    time: f64,
    place: f64,
    scratch_pairs: *PairsThrough,
) f64 {
    pairsThrough(mixture, time, place, scratch_pairs);
    const spread: f64 = pathSpread(time);
    const atom_posterior_variance: f64 = Mixture.atom_width * Mixture.atom_width * time * time / (spread * spread);
    var mean: f64 = 0.0;
    var second_moment: f64 = 0.0;
    for (scratch_pairs.shares, scratch_pairs.data_xs) |share, data_x| {
        mean += share * data_x;
        second_moment += share * (atom_posterior_variance + data_x * data_x);
    }
    // A difference of two near sums can round below zero.
    const data_variance: f64 = @max(0.0, second_moment - mean * mean);
    return sqrt(data_variance) / time;
}

/// WHAT THE EXACT FIELD SAYS OF THE CHORD from the point (t, z) back to time r <= t (the plan's 1.8 to 1.12, the
/// probe of 9.5): the tangent's slope v; where the path is at r, Z; the chord's slope u; where the chord, prolonged,
/// meets t = 0 - the landing the field predicts, x_hat = z - t u (pMF's denoised field: the denoiser E[x | z_t] at
/// r = t, the landing itself at r = 0); u's rate along the path with r held, du/dt - by central differences of u at
/// the path's own places, never from the identity it is set against - and its two legs, d_t u at z held and d_z u at
/// t held (their sum d_t u + v d_z u is du/dt by the chain rule: the JVP); the jump's stretch A = p_t(z) / p_r(Z); and
/// the label's spread through the point.
pub const ChordAnswer = struct {
    velocity: f64,
    landing: f64,
    average_velocity: f64,
    foot: f64,
    rate_along_path: f64,
    time_rate: f64,
    place_rate: f64,
    stretch: f64,
    label_spread: f64,
};

/// The step of the chord's difference quotients: small beside every time the probe takes (1/64 at least), large
/// beside the bisection's 1e-14 - an error of about 1e-9 on a rate.
const rate_step: f64 = 1.0e-4;

/// u ALONG THE PATH at the time `along_time`, r held: the average velocity from the path's place then.
fn averageVelocityOnPath(
    mixture: Mixture,
    time: f64,
    place: f64,
    landing_time: f64,
    along_time: f64,
) f64 {
    const path_place: f64 = pathPlace(mixture, time, place, along_time);
    return averageVelocity(mixture, along_time, path_place, landing_time);
}

/// A RATE IN TIME from `value_at`'s values about `time` - a central difference where both sides lie in
/// [`earliest`, 1], else one-sided and second order on the side that does, else nothing (zero) - so no quotient reads
/// u before its own landing time, or past the noise.
fn rateInTime(
    comptime Context: type,
    context: Context,
    comptime value_at: fn (Context, f64) f64,
    time: f64,
    earliest: f64,
) f64 {
    const has_later: bool = time + rate_step <= 1.0;
    const has_earlier: bool = time - rate_step >= earliest;
    if (has_later and has_earlier) {
        return (value_at(context, time + rate_step) - value_at(context, time - rate_step)) / (2.0 * rate_step);
    }
    const has_two_earlier: bool = time - 2.0 * rate_step >= earliest;
    if (has_two_earlier) {
        const now: f64 = value_at(context, time);
        const back: f64 = value_at(context, time - rate_step);
        const back_twice: f64 = value_at(context, time - 2.0 * rate_step);
        return (3.0 * now - 4.0 * back + back_twice) / (2.0 * rate_step);
    }
    const has_two_later: bool = time + 2.0 * rate_step <= 1.0;
    if (has_two_later) {
        const now: f64 = value_at(context, time);
        const ahead: f64 = value_at(context, time + rate_step);
        const ahead_twice: f64 = value_at(context, time + 2.0 * rate_step);
        return (-3.0 * now + 4.0 * ahead - ahead_twice) / (2.0 * rate_step);
    }
    return 0.0;
}

/// The chord's point and its landing time, which `rateInTime`'s values read.
const ChordPoint = struct {
    mixture: *const Mixture,
    time: f64,
    place: f64,
    landing_time: f64,
};

fn averageVelocityAlongPath(point: ChordPoint, along_time: f64) f64 {
    return averageVelocityOnPath(point.mixture.*, point.time, point.place, point.landing_time, along_time);
}

fn averageVelocityAtPlaceHeld(point: ChordPoint, other_time: f64) f64 {
    return averageVelocity(point.mixture.*, other_time, point.place, point.landing_time);
}

/// THE CHORD's ANSWER at (`time`, `place`) back to `landing_time` <= `time` (`ChordAnswer`). About twenty bisections:
/// the page asks it again only when the probe moves (`readTheProbe`). `scratch_pairs` is the room the label's spread
/// works in.
pub fn chordAnswer(
    mixture: Mixture,
    time: f64,
    place: f64,
    landing_time: f64,
    scratch_pairs: *PairsThrough,
) ChordAnswer {
    const lands_no_later: bool = landing_time <= time;
    assertf(lands_no_later, @src(), "a chord from t = {d} back to r = {d}", .{ time, landing_time });
    const point_answer: PointAnswer = answerAt(mixture, time, place);
    const landing: f64 = pathPlace(mixture, time, place, landing_time);
    const average_velocity: f64 = averageVelocity(mixture, time, place, landing_time);
    const point: ChordPoint = .{
        .mixture = &mixture,
        .time = time,
        .place = place,
        .landing_time = landing_time,
    };
    const rate_along_path: f64 = rateInTime(ChordPoint, point, averageVelocityAlongPath, time, landing_time);
    const time_rate: f64 = rateInTime(ChordPoint, point, averageVelocityAtPlaceHeld, time, landing_time);
    const place_above: f64 = averageVelocity(mixture, time, place + rate_step, landing_time);
    const place_below: f64 = averageVelocity(mixture, time, place - rate_step, landing_time);
    const landing_density: f64 = answerAt(mixture, landing_time, landing).density;
    const has_landing_density: bool = landing_density > 0.0;
    const answer: ChordAnswer = .{
        .velocity = point_answer.velocity,
        .landing = landing,
        .average_velocity = average_velocity,
        .foot = place - time * average_velocity,
        .rate_along_path = rate_along_path,
        .time_rate = time_rate,
        .place_rate = (place_above - place_below) / (2.0 * rate_step),
        .stretch = if (has_landing_density) point_answer.density / landing_density else inf(f64),
        .label_spread = labelSpread(mixture, time, place, scratch_pairs),
    };
    return answer;
}

/// THE LANDINGS OF A ROW ON ANOTHER (the plan's 9.6, the backgrounds): for each column of `from_row`, where its path
/// is at `to_row`'s time - the place in `to_row` of the column's rank - into `out_places`. The ranks rise along a row,
/// so one walk up `to_row`'s cumulatives finds them all, straight between two columns as `quantileOfRow` reads them.
pub fn rowLandings(
    from_row: *const Row,
    to_row: *const Row,
    out_places: *[columns]f64,
) void {
    var to_column: usize = 1;
    for (from_row.cumulatives, out_places) |rank, *place| {
        const is_below_board: bool = rank <= to_row.cumulatives[0];
        if (is_below_board) {
            place.* = target.lowest_x;
            continue;
        }
        while (to_column < columns and to_row.cumulatives[to_column] < rank) {
            to_column += 1;
        }
        const is_past_board: bool = to_column == columns;
        if (is_past_board) {
            place.* = target.highest_x;
            continue;
        }
        const previous: f64 = to_row.cumulatives[to_column - 1];
        const cumulative: f64 = to_row.cumulatives[to_column];
        const along: f64 = (rank - previous) / (cumulative - previous);
        place.* = columnX(to_column - 1) + column_spacing * along;
    }
}

/// THE QUANTILE OF A ROW: the z whose rank in the row - the share of the mass to its left, F_t(z) - is `rank`, on the
/// straight line between the two columns around it. In one dimension paths cannot cross, so the mass to a particle's
/// left never changes: a particle keeps its rank from the noise to the data, and the quantiles of one rank, row after
/// row, are its path - an iso-quantile line (the plan's 1.2). A rank at or below the first column's cumulative answers
/// the board's left end, one above the last column's its right end.
pub fn quantileOfRow(row: *const Row, rank: f64) f64 {
    const is_below_board: bool = rank <= row.cumulatives[0];
    if (is_below_board) {
        return target.lowest_x;
    }
    for (1..columns) |column_index| {
        const cumulative: f64 = row.cumulatives[column_index];
        const is_crossed: bool = cumulative >= rank;
        if (is_crossed) {
            const previous: f64 = row.cumulatives[column_index - 1];
            const along: f64 = (rank - previous) / (cumulative - previous);
            return columnX(column_index - 1) + column_spacing * along;
        }
    }
    return target.highest_x;
}

/// THE EXACT ANSWER ON THE WHOLE GRID, each row stamped with the version of the drawing it was computed for: the page
/// refreshes the stale rows a few a frame, and the others stay as they were meanwhile.
pub const Tables = struct {
    rows: [time_rows]Row,
    /// The drawing's version each row was computed for; null for a row never computed.
    row_versions: [time_rows]?u32,
    /// Where the round of refreshes goes on from: rows are refreshed in turn, so that a drawing that keeps changing
    /// still has every row brought up to date, one after another.
    next_row: usize,

    /// Every row stale, the round back at the first row: before the first refresh. The rows' numbers are left
    /// unwritten; nothing reads a row before it is refreshed.
    pub fn reset(tables: *Tables) void {
        tables.row_versions = @splat(null);
        tables.next_row = 0;
    }

    fn isRowFresh(tables: *const Tables, row_index: usize, version: u32) bool {
        const row_version: ?u32 = tables.row_versions[row_index];
        return row_version != null and row_version.? == version;
    }

    /// REFRESH ONE STALE ROW for `mixture` - the first stale one from where the round left off - and say whether there
    /// was one: false when every row is fresh, and the page's frame can stop refreshing.
    pub fn refreshStalestRow(tables: *Tables, mixture: Mixture) bool {
        for (0..time_rows) |offset| {
            const row_index: usize = (tables.next_row + offset) % time_rows;
            if (tables.isRowFresh(row_index, mixture.version)) {
                continue;
            }
            computeRow(mixture, rowTime(row_index), &tables.rows[row_index]);
            tables.row_versions[row_index] = mixture.version;
            tables.next_row = (row_index + 1) % time_rows;
            return true;
        }
        return false;
    }

    /// How many rows are fresh for `version`: the panel's workings line, "exact field: 41 of 65 time rows".
    pub fn freshRowCount(tables: *const Tables, version: u32) usize {
        var fresh_count: usize = 0;
        for (0..time_rows) |row_index| {
            if (tables.isRowFresh(row_index, version)) {
                fresh_count += 1;
            }
        }
        return fresh_count;
    }

    /// THE EXACT JUMP from column `column_index` of row `from_row` to row `to_row` (the plan's 1.5): a particle keeps
    /// its rank (`quantileOfRow`), so the one standing there lands where the row it jumps to reaches the cumulative
    /// its own row has at z - F_to^-1(F_from(z)), the end of the chord across its curved path.
    pub fn jumpLanding(
        tables: *const Tables,
        from_row: usize,
        to_row: usize,
        column_index: usize,
    ) f64 {
        const rank: f64 = tables.rows[from_row].cumulatives[column_index];
        return quantileOfRow(&tables.rows[to_row], rank);
    }

    /// THE OPTIMAL TRANSPORT MAP T (the plan's 1.2): a noise e carried to the drawing's x of the same rank,
    /// T(e) = F_0^-1(Phi(e)) - the one increasing map that turns the noise into the drawing, and in one dimension
    /// the optimal one for any convex cost. The exact flow lands every particle there. F_0 is the last row's.
    pub fn transportMap(tables: *const Tables, noise_x: f64) f64 {
        return tables.landingOfRank(target.normalCumulative(noise_x));
    }

    /// WHERE A PARTICLE OF `rank` LANDS: the t = 0 row's quantile there - the end of its path, wherever on it it
    /// stands (the probe's chord, `transportMap` from the noise).
    pub fn landingOfRank(tables: *const Tables, rank: f64) f64 {
        return quantileOfRow(&tables.rows[step_rows], rank);
    }

    /// THE FLOW MATCHING LOSS's FLOOR (the plan's 1.7), E (e - x)^2 - E_t E_(z ~ p_t) v^2: 1 + E x^2, less the time
    /// average of each row's sum of p v^2 over the columns - the rows from t = 1 to 0 by the trapezoid rule, the
    /// columns a column's width each. What the board's ends cut off of the noise's tails is left out (about 1e-4 of
    /// the floor). Meaningful once every row is fresh.
    // lint:off dead-code: analytical property verified by zimrnum_flow tests
    pub fn lossFloor(tables: *const Tables, mixture: Mixture) f64 {
        var trapezoid_weights: [time_rows]f64 = undefined;
        for (&trapezoid_weights, 0..) |*weight, row_index| {
            const is_end_row: bool = row_index == 0 or row_index == step_rows;
            const trapezoid_share: f64 = if (is_end_row) 0.5 else 1.0;
            weight.* = trapezoid_share / _f64(step_rows);
        }
        return tables.lossFloorOverTimes(mixture, &trapezoid_weights);
    }

    /// THE LOSS's FLOOR OVER A LAW OF TIMES (the plan's 1.7 and 1.11): each row's floor - E (e - x)^2 = 1 + E x^2, less
    /// its sum of p v^2 over the columns, the field's own share - weighted by `row_weights`, the rows' shares of the
    /// times a batch's rows are drawn at. Flow matching draws them uniformly (`lossFloor`); a mean flow's jump rows
    /// from their start's law, and V = u - h u' of the exact u is the row's velocity at its start, so the same floor
    /// holds there - for a loss of squares, c large. Weights summing to other than 1 weigh the rows' floors so: a loss
    /// on landings weighs each row's by its t^2.
    pub fn lossFloorOverTimes(
        tables: *const Tables,
        mixture: Mixture,
        row_weights: *const [time_rows]f64,
    ) f64 {
        var target_second_moment: f64 = 0.0;
        for (mixture.weights, 0..) |weight, atom_index| {
            const atom_x: f64 = target.sampleX(atom_index);
            target_second_moment += weight * (atom_x * atom_x + Mixture.atom_width * Mixture.atom_width);
        }
        const pairs_square: f64 = 1.0 + target_second_moment;
        var weighted_floor: f64 = 0.0;
        for (&tables.rows, row_weights) |*row, row_weight| {
            var field_square: f64 = 0.0;
            for (row.densities, row.velocities) |density, velocity| {
                field_square += density * velocity * velocity * column_spacing;
            }
            weighted_floor += row_weight * (pairs_square - field_square);
        }
        return weighted_floor;
    }
};

/// THE SORTED PAIRING's LINES: this many noises e evenly over the board - eight to a column's spacing - each with
/// its rank Phi(e) and its line's velocity, e - T(e).
const sorted_line_count: usize = 8 * (columns - 1) + 1;

/// ONE ROW OF THE SORTED PAIRING at `time` (`computeSortedRows`). The lines' points there, z_t = e - (1 - t) v with
/// v = e - T(e) - the noise, carried back from t = 1 by its line's velocity - rise with e, so one walk up the columns
/// and the lines together finds the two lines around each column: the column takes their rank and their velocity,
/// straight between them, and its density is the mass between them over the room between them. A column below every
/// line or above it holds no mass, and takes the nearest line's velocity.
fn sortedRow(
    time: f64,
    noise_xs: *const [sorted_line_count]f64,
    ranks: *const [sorted_line_count]f64,
    velocities: *const [sorted_line_count]f64,
    out_row: *Row,
) void {
    const data_share: f64 = 1.0 - time;
    const last_line: usize = sorted_line_count - 1;
    var line_index: usize = 0;
    for (0..columns) |column_index| {
        const x: f64 = columnX(column_index);
        while (line_index < last_line and noise_xs[line_index + 1] - data_share * velocities[line_index + 1] <= x) {
            line_index += 1;
        }
        const lower_point: f64 = noise_xs[line_index] - data_share * velocities[line_index];
        const is_below_every_line: bool = x < lower_point;
        const is_above_every_line: bool = line_index == last_line;
        if (is_below_every_line or is_above_every_line) {
            out_row.densities[column_index] = 0.0;
            out_row.cumulatives[column_index] = ranks[line_index];
            out_row.velocities[column_index] = velocities[line_index];
            continue;
        }
        const upper_point: f64 = noise_xs[line_index + 1] - data_share * velocities[line_index + 1];
        const room: f64 = upper_point - lower_point;
        const along: f64 = (x - lower_point) / room;
        const rank_gap: f64 = ranks[line_index + 1] - ranks[line_index];
        const velocity_gap: f64 = velocities[line_index + 1] - velocities[line_index];
        out_row.densities[column_index] = rank_gap / room;
        out_row.cumulatives[column_index] = ranks[line_index] + rank_gap * along;
        out_row.velocities[column_index] = velocities[line_index] + velocity_gap * along;
    }
}

/// THE SORTED PAIRING's EXACT ANSWER (the plan's 4.4, D7): every noise e paired with its own landing T(e), not with a
/// random draw - minibatch optimal transport, which in one dimension is a sort. T is increasing, so the pairs' straight
/// lines z_t = (1 - t) T(e) + t e never cross: each point of the board at each time lies on one line, its velocity
/// e - T(e) the field's there - no average needed - and its rank Phi(e) the cumulative. The lines are the paths, and
/// straight: one Euler step lands exactly. T comes from `independent`'s t = 0 row, which must be computed; every row
/// of `out_sorted` is made, and stamped with that row's version.
pub fn computeSortedRows(independent: *const Tables, out_sorted: *Tables) void {
    var noise_xs: [sorted_line_count]f64 = undefined;
    var ranks: [sorted_line_count]f64 = undefined;
    var velocities: [sorted_line_count]f64 = undefined;
    const line_spacing: f64 = (target.highest_x - target.lowest_x) / _f64(sorted_line_count - 1);
    for (&noise_xs, &ranks, &velocities, 0..) |*noise_x, *rank, *velocity, line_index| {
        noise_x.* = target.lowest_x + line_spacing * _f64(line_index);
        rank.* = target.normalCumulative(noise_x.*);
        velocity.* = noise_x.* - independent.transportMap(noise_x.*);
    }
    for (&out_sorted.rows, 0..) |*row, row_index| {
        sortedRow(rowTime(row_index), &noise_xs, &ranks, &velocities, row);
    }
    out_sorted.row_versions = @splat(independent.row_versions[step_rows]);
    out_sorted.next_row = 0;
}
