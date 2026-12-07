//! examples/zimrnum_flow/exact.zig - THE EXACT ANSWER (`src/notes/zimrnum_flow_plan.md`, 1.2, 1.3, 1.7 and 4.4): for
//! the drawing's mixture, on a grid of times and places, the path of densities p_t, its cumulative F_t and the velocity
//! v(x, t) = E[x1 - x0 | x_t = x], each in closed form - what moves the particles in the exact mode, and what counting
//! and the networks are measured against. In f64. A row costs milliseconds, so the page refreshes the stalest rows a
//! few a frame (`Tables.refreshStalestRow`), never the whole grid at once. The sorted pairing's rows
//! (`computeSortedRows`) cost little: they follow from its straight lines alone.

const zm = @import("zm");
const target = @import("target.zig");

const float64 = zm.float64;
const inf = zm.inf;
const sqrt = zm.sqrt;

const Mixture = target.Mixture;

/// The grid's times, t_j = j / 64 for j from 0 to 64: the sampler's step times - every K it offers divides 64 - then
/// t = 1, the data's own.
pub const step_rows: usize = 64;
pub const time_rows: usize = step_rows + 1;
/// The grid's places: x evenly over the board, both ends included.
pub const columns: usize = 256;
pub const column_spacing: f64 = (target.highest_x - target.lowest_x) / float64(columns - 1);
/// Past this many spreads from x, an atom's density is under 1e-14 of its peak, and its cumulative is 0 or 1.
const reach_in_spreads: f64 = 8.0;

pub fn rowTime(row_index: usize) f64 {
    return float64(row_index) / float64(step_rows);
}

pub fn columnX(column_index: usize) f64 {
    return target.lowest_x + column_spacing * float64(column_index);
}

/// THE PATH's SPREAD GIVEN AN ATOM, S_t = sqrt((1 - t)^2 + t^2 sigma_d^2): the noise's share shrinking as the atom's
/// own width grows in (the plan's 1.3) - 1 at t = 0, sigma_d at t = 1, never 0.
pub fn pathSpread(time: f64) f64 {
    const noise_share: f64 = 1.0 - time;
    const atom_share: f64 = time * Mixture.atom_width;
    return sqrt(noise_share * noise_share + atom_share * atom_share);
}

/// One row of the exact answer, at one time: p_t, F_t and v at each column.
pub const Row = struct {
    densities: [columns]f64,
    cumulatives: [columns]f64,
    velocities: [columns]f64,
};

/// THE ROW AT `time` for `mixture` (the plan's 1.3). At each column x, over the atoms a, with z_a = (x - t mu_a) / S_t:
///
///     p_t(x)  = sum_a w_a phi(z_a) / S_t
///     F_t(x)  = sum_a w_a Phi(z_a)
///     v(x, t) = sum_a w_a phi(z_a) [mu_a + c_t (x - t mu_a)] / sum_a w_a phi(z_a)
///     c_t     = (t sigma_d^2 - (1 - t)) / S_t^2
///
/// WHY: given the atom, x0 ~ N(0, 1) and x1 ~ N(mu_a, sigma_d^2) are independent Gaussians, so x1 - x0 and
/// x_t = (1 - t) x0 + t x1 are jointly Gaussian - and the mean of one given the other is a straight line in it: the
/// bracket, E[x1 - x0 | x_t = x, a], whose slope c_t is their covariance over x_t's variance, t sigma_d^2 - (1 - t)
/// over S_t^2. The velocity averages the brackets, each atom weighted by how likely it is to have put the particle at
/// x - its share of the density there. An atom past `reach_in_spreads` counts whole in the cumulative when below x,
/// not at all when above, and nothing in the density. Where no atom is in reach, the velocity is the nearest atom's
/// bracket: the posterior's limit there.
pub fn computeRow(mixture: Mixture, time: f64, out_row: *Row) void {
    const spread: f64 = pathSpread(time);
    const regression_slope: f64 = (time * Mixture.atom_width * Mixture.atom_width - (1.0 - time)) / (spread * spread);
    for (0..columns) |column_index| {
        const x: f64 = columnX(column_index);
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
            const path_center: f64 = time * atom_x;
            const standardised: f64 = (x - path_center) / spread;
            const bracket: f64 = atom_x + regression_slope * (x - path_center);
            const distance_in_spreads: f64 = @abs(standardised);
            if (distance_in_spreads < nearest_in_spreads) {
                nearest_in_spreads = distance_in_spreads;
                nearest_bracket = bracket;
            }
            const is_in_reach: bool = distance_in_spreads <= reach_in_spreads;
            if (!is_in_reach) {
                const lies_below_x: bool = standardised > 0.0;
                if (lies_below_x) {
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
        out_row.densities[column_index] = weighted_density / spread;
        out_row.cumulatives[column_index] = cumulative;
        out_row.velocities[column_index] = if (has_density) weighted_velocity / weighted_density else nearest_bracket;
    }
}

/// THE QUANTILE OF A ROW: the x whose rank in the row - the share of the mass to its left, F_t(x) - is `rank`, on the
/// straight line between the two columns around it. In one dimension paths cannot cross, so the mass to a particle's
/// left never changes: a particle keeps its rank all the way down, and the quantiles of one rank, row after row, are
/// its path - an iso-quantile line (the plan's 1.2). A rank at or below the first column's cumulative answers the
/// board's left end, one above the last column's its right end.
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
    /// its rank (`quantileOfRow`), so the one standing there lands where the later row's cumulative reaches the
    /// earlier row's at x - F_to^-1(F_from(x)), the end of the chord across its curved path.
    pub fn jumpLanding(
        tables: *const Tables,
        from_row: usize,
        to_row: usize,
        column_index: usize,
    ) f64 {
        const rank: f64 = tables.rows[from_row].cumulatives[column_index];
        return quantileOfRow(&tables.rows[to_row], rank);
    }

    /// THE OPTIMAL TRANSPORT MAP T (the plan's 1.2): a noise x0 carried to the drawing's x of the same rank,
    /// T(x0) = F_1^-1(Phi(x0)) - the one increasing map that turns the noise into the drawing, and in one dimension
    /// the optimal one for any convex cost. The exact flow lands every particle there.
    pub fn transportMap(tables: *const Tables, noise_x: f64) f64 {
        return quantileOfRow(&tables.rows[step_rows], target.normalCumulative(noise_x));
    }

    /// THE FLOW MATCHING LOSS's FLOOR (the plan's 1.7), E (x1 - x0)^2 - E_t E_(x ~ p_t) v^2: 1 + E x1^2, less the time
    /// average of each row's sum of p v^2 over the columns - the rows from t = 0 to 1 by the trapezoid rule, the
    /// columns a column's width each. What the board's ends cut off of the noise's tails is left out (about 1e-4 of
    /// the floor). Meaningful once every row is fresh.
    pub fn lossFloor(tables: *const Tables, mixture: Mixture) f64 {
        var target_second_moment: f64 = 0.0;
        for (mixture.weights, 0..) |weight, atom_index| {
            const atom_x: f64 = target.sampleX(atom_index);
            target_second_moment += weight * (atom_x * atom_x + Mixture.atom_width * Mixture.atom_width);
        }
        var time_average: f64 = 0.0;
        for (&tables.rows, 0..) |*row, row_index| {
            var row_sum: f64 = 0.0;
            for (row.densities, row.velocities) |density, velocity| {
                row_sum += density * velocity * velocity * column_spacing;
            }
            const is_end_row: bool = row_index == 0 or row_index == step_rows;
            const trapezoid_weight: f64 = if (is_end_row) 0.5 else 1.0;
            time_average += trapezoid_weight * row_sum / float64(step_rows);
        }
        return 1.0 + target_second_moment - time_average;
    }
};

/// THE SORTED PAIRING's LINES: this many noises x0 evenly over the board - eight to a column's spacing - each with
/// its rank Phi(x0) and its line's slope T(x0) - x0.
const sorted_line_count: usize = 8 * (columns - 1) + 1;

/// ONE ROW OF THE SORTED PAIRING at `time` (`computeSortedRows`). The lines' points there, x0 + t (T(x0) - x0), rise
/// with x0, so one walk up the columns and the lines together finds the two lines around each column: the column
/// takes their rank and their slope, straight between them, and its density is the mass between them over the room
/// between them. A column below every line or above it holds no mass, and takes the nearest line's slope.
fn sortedRow(
    time: f64,
    noise_xs: *const [sorted_line_count]f64,
    ranks: *const [sorted_line_count]f64,
    slopes: *const [sorted_line_count]f64,
    out_row: *Row,
) void {
    const last_line: usize = sorted_line_count - 1;
    var line_index: usize = 0;
    for (0..columns) |column_index| {
        const x: f64 = columnX(column_index);
        while (line_index < last_line and noise_xs[line_index + 1] + time * slopes[line_index + 1] <= x) {
            line_index += 1;
        }
        const lower_point: f64 = noise_xs[line_index] + time * slopes[line_index];
        const is_below_every_line: bool = x < lower_point;
        const is_above_every_line: bool = line_index == last_line;
        if (is_below_every_line or is_above_every_line) {
            out_row.densities[column_index] = 0.0;
            out_row.cumulatives[column_index] = ranks[line_index];
            out_row.velocities[column_index] = slopes[line_index];
            continue;
        }
        const upper_point: f64 = noise_xs[line_index + 1] + time * slopes[line_index + 1];
        const room: f64 = upper_point - lower_point;
        const along: f64 = (x - lower_point) / room;
        const rank_gap: f64 = ranks[line_index + 1] - ranks[line_index];
        const slope_gap: f64 = slopes[line_index + 1] - slopes[line_index];
        out_row.densities[column_index] = rank_gap / room;
        out_row.cumulatives[column_index] = ranks[line_index] + rank_gap * along;
        out_row.velocities[column_index] = slopes[line_index] + slope_gap * along;
    }
}

/// THE SORTED PAIRING's EXACT ANSWER (the plan's 4.4, D7): every noise x0 paired with its own landing T(x0), not with
/// a random draw - minibatch optimal transport, which in one dimension is a sort. T is increasing, so the pairs'
/// straight lines x_t = x0 + t (T(x0) - x0) never cross: each point of the board at each time lies on one line, its
/// slope there the velocity - no average needed - and its rank Phi(x0) the cumulative. The lines are the paths, and
/// straight: one Euler step lands exactly. T comes from `independent`'s t = 1 row, which must be computed; every row
/// of `out_sorted` is made, and stamped with that row's version.
pub fn computeSortedRows(independent: *const Tables, out_sorted: *Tables) void {
    var noise_xs: [sorted_line_count]f64 = undefined;
    var ranks: [sorted_line_count]f64 = undefined;
    var slopes: [sorted_line_count]f64 = undefined;
    const line_spacing: f64 = (target.highest_x - target.lowest_x) / float64(sorted_line_count - 1);
    for (&noise_xs, &ranks, &slopes, 0..) |*noise_x, *rank, *slope, line_index| {
        noise_x.* = target.lowest_x + line_spacing * float64(line_index);
        rank.* = target.normalCumulative(noise_x.*);
        slope.* = independent.transportMap(noise_x.*) - noise_x.*;
    }
    for (&out_sorted.rows, 0..) |*row, row_index| {
        sortedRow(rowTime(row_index), &noise_xs, &ranks, &slopes, row);
    }
    out_sorted.row_versions = @splat(independent.row_versions[step_rows]);
    out_sorted.next_row = 0;
}
