//! examples/zimrnum_flow/target.zig - THE DRAWING AND ITS MIXTURE (`src/notes/zimrnum_flow_plan.md`, 1.3 and 4.3): the
//! density you draw, kept as a height at each of `sample_count` x values evenly over the board, and the same drawing
//! read as a mixture of narrow Gaussians - an atom at each sample, weighted by its height - which every mode of the
//! page carries the noise to. Its quantile table turns a uniform number into a draw of the drawing, and a training set
//! of N such draws is a drawing of its own (the plan's 10.4.4, `trainingSet`).
//!
//! Pure - no engine, no allocator - so that the page, the exact tables and the checks all read one drawing.

const std = @import("std");
const zm = @import("zm");

const Random = std.Random;

const clamp = zm.clamp;
const exp = zm.exp;
const _f64 = zm._f64;
const sqrt1_2 = zm.sqrt1_2;

/// The board's x range: the noise, N(0, 1), within it to four deviations either way, and the drawing anywhere in it.
pub const lowest_x: f64 = -4.0;
pub const highest_x: f64 = 4.0;
/// Samples of the drawing - and so atoms of its mixture.
pub const sample_count: usize = 512;
/// The distance between two neighbouring samples, and the width of every atom.
pub const sample_spacing: f64 = (highest_x - lowest_x) / _f64(sample_count - 1);
/// The tallest a drawn height may be: the bins' plot's top. Heights are in a density's units, so a drawing whose area
/// is 1 is a density as it stands - the presets are.
pub const largest_height: f64 = 1.0;

/// 1 / sqrt(2 pi): the standard normal's density at its mean.
const normal_peak: f64 = 0.3989422804014327;

/// THE STANDARD NORMAL's DENSITY, phi(z) = exp(-z^2 / 2) / sqrt(2 pi).
pub fn normalDensity(z: f64) f64 {
    return normal_peak * exp(-0.5 * z * z);
}

/// THE STANDARD NORMAL's CUMULATIVE, Phi(z) = erfc(-z / sqrt 2) / 2 - zimrmath's `erfc`, to 1.2e-7 relative, a product
/// in either tail, so nothing cancels where Phi is tiny.
pub fn normalCumulative(z: f64) f64 {
    return 0.5 * zm.erfc(-z * sqrt1_2);
}

/// Where sample `sample_index` sits.
pub fn sampleX(sample_index: usize) f64 {
    return lowest_x + sample_spacing * _f64(sample_index);
}

/// The sample nearest `x` - the first or the last for an `x` past the board.
pub fn nearestSample(x: f64) usize {
    const last_index: f64 = _f64(sample_count - 1);
    const position: f64 = clamp((x - lowest_x) / sample_spacing, 0.0, last_index);
    return zm.roundi(usize, position);
}

/// A point of a stroke, in the board's units: where along x, and how tall there.
pub const PenPoint = struct {
    x: f64,
    height: f64,
};

/// THE DRAWING: a height at each sample, from 0 to `largest_height`.
pub const Drawing = struct {
    heights: [sample_count]f64,
    /// Moves on with every change, so that whatever was built from the heights can tell it is stale.
    version: u32,

    /// TWO BUMPS, the page's first drawing: 0.3 of the mass at -1.8 and 0.7 at 1.5, each of spread 0.3. Their mean,
    /// 0.51, is in the gap between them - the drawing there is under 1% of its tallest - and a single Euler step lands
    /// every particle on it (the plan's 1.5).
    pub fn drawTwoBumps(drawing: *Drawing) void {
        const spread: f64 = 0.3;
        for (&drawing.heights, 0..) |*height, sample_index| {
            const x: f64 = sampleX(sample_index);
            const left_bump: f64 = 0.3 * normalDensity((x + 1.8) / spread) / spread;
            const right_bump: f64 = 0.7 * normalDensity((x - 1.5) / spread) / spread;
            height.* = left_bump + right_bump;
        }
        drawing.version +%= 1;
    }

    /// THE EXPLAINER's THREE BUMPS (the plan's 9.9, D31): Simon's "Improved Mean Flows explained" draws its toy flow
    /// from weights 0.32, 0.22 and 0.46 at -1.7, -0.55 and 1.35, of spreads 0.22, 0.16 and 0.30 - drawn here, so the
    /// page's numbers can be laid beside the explainer's own.
    pub fn drawThreeBumps(drawing: *Drawing) void {
        const weights = [_]f64{ 0.32, 0.22, 0.46 };
        const means = [_]f64{ -1.7, -0.55, 1.35 };
        const spreads = [_]f64{ 0.22, 0.16, 0.30 };
        for (&drawing.heights, 0..) |*height, sample_index| {
            const x: f64 = sampleX(sample_index);
            var density: f64 = 0.0;
            for (weights, means, spreads) |weight, mean, spread| {
                density += weight * normalDensity((x - mean) / spread) / spread;
            }
            height.* = density;
        }
        drawing.version +%= 1;
    }

    /// The explainer's three bumps (`drawThreeBumps`), as a fresh drawing.
    // lint:off dead-code: verified by zimrnum_flow tests
    pub fn threeBumps() Drawing {
        var drawing: Drawing = .{ .heights = undefined, .version = 0 };
        drawing.drawThreeBumps();
        return drawing;
    }

    /// The page's first drawing (`drawTwoBumps`).
    pub fn twoBumps() Drawing {
        var drawing: Drawing = .{ .heights = undefined, .version = 0 };
        drawing.drawTwoBumps();
        return drawing;
    }

    /// THE GAUSSIAN: the noise's own N(0, 1). Nothing needs to move - and the cloud still breathes (the plan's 1.2).
    pub fn drawGaussian(drawing: *Drawing) void {
        for (&drawing.heights, 0..) |*height, sample_index| {
            height.* = normalDensity(sampleX(sample_index));
        }
        drawing.version +%= 1;
    }

    /// PAINT one segment of a stroke, from where the pointer was to where it is: every sample between the two x takes
    /// the straight line's height there, clamped to [0, largest_height] - so a fast stroke, its frames far apart,
    /// leaves no gap (zimrnum_fit's `sketch.zig`).
    pub fn paintSegment(drawing: *Drawing, from: PenPoint, to: PenPoint) void {
        const first_index: usize = nearestSample(@min(from.x, to.x));
        const last_index: usize = nearestSample(@max(from.x, to.x));
        const span: f64 = to.x - from.x;
        const is_vertical: bool = @abs(span) < 1.0e-9;
        for (first_index..last_index + 1) |sample_index| {
            const along: f64 = if (is_vertical) 1.0 else clamp((sampleX(sample_index) - from.x) / span, 0.0, 1.0);
            const height: f64 = from.height + (to.height - from.height) * along;
            drawing.heights[sample_index] = clamp(height, 0.0, largest_height);
        }
        drawing.version +%= 1;
    }
};

/// THE DRAWING AS A MIXTURE (the plan's 1.3): an atom at each sample, at the sample's x, its weight the sample's height
/// over all the heights, its width one sample's spacing - the drawn curve, smoothed by one sample. Every exact quantity
/// of the page is a sum over these atoms. The width matters: atoms that were points would shrink every path's spread
/// S_t to nothing at t = 0, and the velocity near the end, (z - mu_a) / t, would grow without bound; one sample's
/// width keeps every row finite. `weights_below` holds the weight of all the atoms before each one, so that
/// the cumulative at a point sums only the atoms near it.
pub const Mixture = struct {
    weights: [sample_count]f64,
    /// weights_below[a] is the sum of weights[0..a]; the last entry, the whole, is 1.
    weights_below: [sample_count + 1]f64,
    /// The version of the drawing it was made from.
    version: u32,

    /// Every atom's width, sigma_d.
    pub const atom_width: f64 = sample_spacing;
    /// How far from an atom, in its widths, its share of the cumulative is all or nothing: past eight widths, Phi is
    /// within 1e-15 of 0 or of 1.
    const reach_in_widths: usize = 8;

    /// The mixture of `drawing` - or null when nothing is drawn: no mass to carry the noise to.
    pub fn of(drawing: Drawing) ?Mixture {
        var total_height: f64 = 0.0;
        for (drawing.heights) |height| {
            total_height += height;
        }
        const has_mass: bool = total_height > 0.0;
        if (!has_mass) {
            return null;
        }
        var mixture: Mixture = .{ .weights = undefined, .weights_below = undefined, .version = drawing.version };
        var running_weight: f64 = 0.0;
        for (drawing.heights, &mixture.weights, 0..) |height, *weight, atom_index| {
            mixture.weights_below[atom_index] = running_weight;
            weight.* = height / total_height;
            running_weight += weight.*;
        }
        mixture.weights_below[sample_count] = running_weight;
        return mixture;
    }

    /// THE ATOM HOLDING SHARE `share` OF THE MASS, from 0 up to the whole: the one whose weights below are at or
    /// under the share and whose weights below its successor are over it - by halving, the weights below being
    /// ordered. An atom of no weight holds no share, so it is never the one.
    pub fn atomAt(mixture: Mixture, share: f64) usize {
        var low_atom: usize = 0;
        var high_atom: usize = sample_count;
        while (high_atom - low_atom > 1) {
            const middle_atom: usize = (low_atom + high_atom) / 2;
            const middle_is_at_or_under: bool = mixture.weights_below[middle_atom] <= share;
            if (middle_is_at_or_under) {
                low_atom = middle_atom;
            } else {
                high_atom = middle_atom;
            }
        }
        return low_atom;
    }

    /// E[x] - where a single Euler step lands every particle (the plan's 1.5).
    pub fn mean(mixture: Mixture) f64 {
        var weighted_sum: f64 = 0.0;
        for (mixture.weights, 0..) |weight, atom_index| {
            weighted_sum += weight * sampleX(atom_index);
        }
        return weighted_sum;
    }

    /// THE CUMULATIVE AT x, F_1(x) = sum_a w_a Phi((x - mu_a) / sigma_d): the atoms more than `reach_in_widths` below
    /// x counted whole (`weights_below`), those as far above it not at all, the ones between through Phi.
    pub fn cumulative(mixture: Mixture, x: f64) f64 {
        const nearest_atom: usize = nearestSample(x);
        const first_near_atom: usize = nearest_atom -| reach_in_widths;
        const last_near_atom: usize = @min(nearest_atom + reach_in_widths, sample_count - 1);
        var share_below: f64 = mixture.weights_below[first_near_atom];
        for (first_near_atom..last_near_atom + 1) |atom_index| {
            const standardised: f64 = (x - sampleX(atom_index)) / atom_width;
            share_below += mixture.weights[atom_index] * normalCumulative(standardised);
        }
        return share_below;
    }
};

/// Knots of the quantile table: the drawing's x at the shares 0, 1/1024, 2/1024 ... 1 of its mass.
pub const quantile_knot_count: usize = 1025;

/// THE QUANTILE TABLE, x = Q(u) (the plan's 4.3): the mixture's cumulative inverted at `quantile_knot_count` evenly
/// spaced shares of its mass, straight between them. What turns a uniform number into a draw of the drawing - the
/// counting's data now, and the network's later (S2), so that both draw one distribution. Read at u = Phi(e) it is
/// the optimal transport map T(e) itself (the plan's 1.2). Its ends are the mixture's support:
/// `Mixture.reach_in_widths` atom widths past its outermost atoms. Where the drawing has a gap, the share of the mass
/// one knot spans - a 1024th - is smeared across it: below the bins' noise. A training set (10.6) has a gap between
/// every two points, each a knot's share or two: measured Dec 20 on two bumps' sets of 4 to 512 draws, 0.3% to 0.6%
/// of a million draws fell over four atom widths from every point - the floor of the share off the points that its
/// counting and its network can reach, where its exact field reaches 0.1%.
pub const QuantileTable = struct {
    knots: [quantile_knot_count]f64,
    /// The version of the drawing it was made from.
    version: u32,

    /// Steps of the sweep that inverts the cumulative, per atom width.
    const sweep_steps_per_width: f64 = 8.0;

    /// Knot `knot_index`'s share of the mass.
    fn knotShare(knot_index: usize) f64 {
        return _f64(knot_index) / _f64(quantile_knot_count - 1);
    }

    /// The table of `mixture`: ONE SWEEP over its support in steps of an eighth of an atom's width, each knot placed
    /// where the cumulative crosses its share, on the straight line between the sweep's two points around it. A knot's
    /// share is always above the cumulative at the step before it - every share at or below was placed there - so the
    /// line between the two points is never flat.
    pub fn of(mixture: Mixture) QuantileTable {
        var first_atom: usize = 0;
        while (mixture.weights[first_atom] == 0.0) : (first_atom += 1) {}
        var last_atom: usize = sample_count - 1;
        while (mixture.weights[last_atom] == 0.0) : (last_atom -= 1) {}
        const reach: f64 = _f64(Mixture.reach_in_widths) * Mixture.atom_width;
        const support_start: f64 = sampleX(first_atom) - reach;
        const support_end: f64 = sampleX(last_atom) + reach;
        const sweep_step: f64 = Mixture.atom_width / sweep_steps_per_width;
        var table: QuantileTable = .{ .knots = undefined, .version = mixture.version };
        table.knots[0] = support_start;
        const last_knot: usize = quantile_knot_count - 1;
        var knot_index: usize = 1;
        var previous_x: f64 = support_start;
        var previous_share: f64 = mixture.cumulative(support_start);
        while (previous_x < support_end and knot_index < last_knot) {
            const x: f64 = previous_x + sweep_step;
            const share: f64 = mixture.cumulative(x);
            while (knot_index < last_knot and knotShare(knot_index) <= share) : (knot_index += 1) {
                const along: f64 = (knotShare(knot_index) - previous_share) / (share - previous_share);
                table.knots[knot_index] = previous_x + sweep_step * along;
            }
            previous_x = x;
            previous_share = share;
        }
        // The last knot is the support's end, and so is any share the sweep's rounding left unreached before it.
        while (knot_index < quantile_knot_count) : (knot_index += 1) {
            table.knots[knot_index] = support_end;
        }
        return table;
    }

    /// A DRAW of the drawing from `uniform`, a number in [0, 1]: the table read straight between its two knots.
    pub fn draw(table: QuantileTable, uniform: f64) f64 {
        const last_knot: f64 = _f64(quantile_knot_count - 1);
        const position: f64 = clamp(uniform, 0.0, 1.0) * last_knot;
        const lower_knot: usize = @min(zm.floori(usize, position), quantile_knot_count - 2);
        const along: f64 = position - _f64(lower_knot);
        const lower_x: f64 = table.knots[lower_knot];
        return lower_x + (table.knots[lower_knot + 1] - lower_x) * along;
    }
};

/// THE TRAINING SET's SIZES (the plan's 10.6, D36): 4 to 512 draws, in powers of two.
pub const training_set_sizes = [_]u32{ 4, 8, 16, 32, 64, 128, 256, 512 };

/// A TRAINING SET OF `size` DRAWS of `mixture`'s drawing, `seed` choosing them (the plan's 10.4.4): each draw an atom
/// of the mixture - a sample - chosen with its weight (`Mixture.atomAt`), so a draw falls only where the drawing has
/// mass. (A draw through the quantile table, read straight between its knots, can fall in an empty gap: the one knot
/// interval that straddles it spans the gap - two bumps' set of 16 drew a point at 0.07, where the drawing weighs
/// 1.7e-7.) The set is kept as a drawing of spikes - each sample's height the number of draws on it - so that its
/// mixture (`Mixture.of`) holds N atoms one sample wide, a draw's weight 1 / N, and every closed form of the page
/// (1.3) gives the set's own exact field unchanged. Its version is `version`, the drawing's it was drawn from.
pub fn trainingSet(mixture: Mixture, size: u32, seed: u64, version: u32) Drawing {
    var set: Drawing = .{ .heights = @splat(0.0), .version = version };
    var generator: Random.DefaultPrng = .init(seed);
    const random: Random = generator.random();
    const whole_mass: f64 = mixture.weights_below[sample_count];
    for (0..size) |_| {
        const share: f64 = random.float(f64) * whole_mass;
        set.heights[mixture.atomAt(share)] += 1.0;
    }
    return set;
}
