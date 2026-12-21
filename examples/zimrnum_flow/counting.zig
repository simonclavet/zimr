//! examples/zimrnum_flow/counting.zig - COUNTING (`src/notes/zimrnum_flow_plan.md`, 1.4 and 4.5): flow matching with a
//! table for a network. Each pair - a noise e and a draw x of the drawing - visits every step row's time t; its point
//! there, z_t = (1 - t) x + t e, is split between the two columns around it, the count C taking each share and the sum
//! S each share times e - x, the velocity of the pair's straight path (exact.zig's header: the papers' convention).
//!
//! WHY THIS IS FLOW MATCHING: the loss is the sum of (v - (e - x))^2 over the pairs, and a table holds one v per cell.
//! The v that minimises a cell's part, the sum of share (v - (e - x))^2, is the weighted mean S / C: the loss solved
//! exactly, cell by cell, where a network (S2) takes gradient steps on the same sum. As the pairs grow and the cells
//! shrink, S / C tends to E[e - x | z_t], the exact field; C, normalised, is the density. Faded every frame,
//! both become running means, so a new stroke is counted in within seconds. Pure: the page draws the pairs - at random,
//! sorted, or by rank within groups (`minibatchPairs`, minibatch OT) - and says when to fade.

const std = @import("std");
const zm = @import("zm");
const exact = @import("exact.zig");
const particles = @import("particles.zig");
const target = @import("target.zig");

const Random = std.Random;
const sortSlice = std.mem.sort;
const _f64 = zm._f64;
const sqrt = zm.sqrt;

/// A cell that has counted less than this share of a pair has no velocity of its own (the plan's 4.5): it reads its
/// row's nearest counted cell, as a particle straying into it does.
pub const least_count: f32 = 0.01;
/// A cell faded below this is emptied: it counts nothing that matters, and numbers that small only slow the
/// arithmetic.
const faded_out_count: f32 = 1.0e-6;

/// THE COUNTING TABLE: per step row and column, the count C and the sum S - in f32, half f64's room; a sum of a
/// million shares keeps every digit that shows.
pub const Table = struct {
    counts: [exact.step_rows][exact.columns]f32,
    sums: [exact.step_rows][exact.columns]f32,

    /// COUNT AFRESH: every cell empty.
    pub fn clear(table: *Table) void {
        table.counts = @splat(@splat(0.0));
        table.sums = @splat(@splat(0.0));
    }

    /// THE MEMORY: every count and sum times `factor`, under one; a cell faded to almost nothing is emptied.
    pub fn fade(table: *Table, factor: f32) void {
        for (&table.counts, &table.sums) |*count_row, *sum_row| {
            for (count_row, sum_row) |*count, *sum| {
                count.* *= factor;
                sum.* *= factor;
                const is_faded_out: bool = count.* < faded_out_count;
                if (is_faded_out) {
                    count.* = 0.0;
                    sum.* = 0.0;
                }
            }
        }
    }

    /// ONE PAIR SPLATTED into every step row (1.4): at row j's time t its point z_t = (1 - t) x + t e, split between
    /// the two columns around it - each share added to the count, and the share times e - x to the sum. A point past
    /// the board is not counted.
    pub fn splatPair(table: *Table, noise_x: f64, data_x: f64) void {
        const straight_path_velocity: f64 = noise_x - data_x;
        const last_column: f64 = _f64(exact.columns - 1);
        for (&table.counts, &table.sums, 0..) |*count_row, *sum_row, row_index| {
            const time: f64 = exact.rowTime(row_index);
            const point: f64 = (1.0 - time) * data_x + time * noise_x;
            const position: f64 = (point - exact.columnX(0)) / exact.column_spacing;
            const is_on_board: bool = position >= 0.0 and position <= last_column;
            if (!is_on_board) {
                continue;
            }
            const left_column: usize = @min(zm.floori(usize, position), exact.columns - 2);
            const right_share: f64 = position - _f64(left_column);
            const left_share: f64 = 1.0 - right_share;
            // Worked out in f64, kept in the table's f32.
            const left_count: f32 = @floatCast(left_share);
            const right_count: f32 = @floatCast(right_share);
            const left_sum: f32 = @floatCast(left_share * straight_path_velocity);
            const right_sum: f32 = @floatCast(right_share * straight_path_velocity);
            count_row[left_column] += left_count;
            count_row[left_column + 1] += right_count;
            sum_row[left_column] += left_sum;
            sum_row[left_column + 1] += right_sum;
        }
    }
};

/// A GROUP's PAIRS BY RANK - MINIBATCH OT (the plan's 10.4.5 and 10.7): `out_noises.len` noises, and as many shares of
/// the drawing's mass, both put in order and paired by rank - the k-th noise with the drawing at the k-th share,
/// through `table`: in one dimension, the optimal transport between the group's noises and its draws. Drawn a noise
/// then a share at a time, so that a group of one is the page's pair at random, draw for draw.
pub fn minibatchPairs(
    random: Random,
    table: *const target.QuantileTable,
    out_noises: []f64,
    out_data_xs: []f64,
) void {
    for (out_noises, out_data_xs) |*noise, *share| {
        noise.* = random.floatNorm(f64);
        share.* = random.float(f64);
    }
    sortSlice(f64, out_noises, {}, std.sort.asc(f64));
    sortSlice(f64, out_data_xs, {}, std.sort.asc(f64));
    for (out_data_xs) |*data_x| {
        data_x.* = table.draw(data_x.*);
    }
}

/// The nearer of an empty cell's nearest counted cells, to its left and to its right - the left one on a tie. At least
/// one of the two exists.
fn nearerCounted(
    column_index: usize,
    left_counted: ?usize,
    right_counted: ?usize,
) usize {
    const left: usize = left_counted orelse return right_counted.?;
    const right: usize = right_counted orelse return left;
    const left_is_nearer: bool = column_index - left <= right - column_index;
    return if (left_is_nearer) left else right;
}

/// THE COUNTED VELOCITY OF ONE ROW at every column: S / C where the cell has counted `least_count` or more, elsewhere
/// the velocity of the row's nearest counted cell (`nearerCounted`) - what a particle straying into an empty cell
/// reads (4.5). A row with nothing counted reads zero everywhere.
pub fn rowVelocities(
    table: *const Table,
    row_index: usize,
    out_velocities: *[exact.columns]f64,
) void {
    var is_counted: [exact.columns]bool = undefined;
    var has_a_counted_cell: bool = false;
    const counts: *const [exact.columns]f32 = &table.counts[row_index];
    const sums: *const [exact.columns]f32 = &table.sums[row_index];
    for (out_velocities, &is_counted, counts, sums) |*velocity, *counted, count, sum| {
        counted.* = count >= least_count;
        velocity.* = if (counted.*) @as(f64, sum) / @as(f64, count) else 0.0;
        has_a_counted_cell = has_a_counted_cell or counted.*;
    }
    if (!has_a_counted_cell) {
        return;
    }
    // Each cell's nearest counted cell to its left, in one sweep rightward...
    var left_counted: [exact.columns]?usize = undefined;
    var last_counted: ?usize = null;
    for (&left_counted, is_counted, 0..) |*left, counted, column_index| {
        if (counted) {
            last_counted = column_index;
        }
        left.* = last_counted;
    }
    // ...then, sweeping back leftward with the nearest to the right, each empty cell takes the nearer one's velocity.
    var right_counted: ?usize = null;
    var column_index: usize = exact.columns;
    while (column_index > 0) {
        column_index -= 1;
        if (is_counted[column_index]) {
            right_counted = column_index;
            continue;
        }
        const source: usize = nearerCounted(column_index, left_counted[column_index], right_counted);
        out_velocities[column_index] = out_velocities[source];
    }
}

/// THE COUNTED DENSITY OF ONE ROW at every column: the counts over their sum times the column spacing, so that the row
/// integrates to one as p_t does. A row counting nothing reads zero.
pub fn rowDensities(
    table: *const Table,
    row_index: usize,
    out_densities: *[exact.columns]f64,
) void {
    const counts: *const [exact.columns]f32 = &table.counts[row_index];
    var count_sum: f64 = 0.0;
    for (counts) |count| {
        count_sum += @as(f64, count);
    }
    const has_counts: bool = count_sum > 0.0;
    for (out_densities, counts) |*density, count| {
        density.* = if (has_counts) @as(f64, count) / (count_sum * exact.column_spacing) else 0.0;
    }
}

/// THE COUNTED FIELD FOR K EULER STEPS: step k reads row k (64 / K)'s counted velocities. Counting has no jumps: an
/// average velocity over a step follows the field's curved paths, which no pair's straight segment knows.
pub fn eulerFieldFromCounts(
    table: *const Table,
    steps: particles.Steps,
    out_field: *particles.StepField,
) void {
    const step_count: usize = steps.count();
    const rows_per_step: usize = exact.step_rows / step_count;
    out_field.step_count = step_count;
    for (0..step_count) |step_index| {
        rowVelocities(table, step_index * rows_per_step, &out_field.velocities[step_index]);
    }
}

/// THE COUNTED FIELD's GAP TO THE EXACT ONE (the plan's 4.7): the RMS of their difference over every step row's cells,
/// each weighted by the exact density there - the counted field as the particles read it, empty cells and all.
pub fn fieldGap(table: *const Table, tables: *const exact.Tables) f64 {
    var weighted_square_sum: f64 = 0.0;
    var weight_sum: f64 = 0.0;
    for (tables.rows[0..exact.step_rows], 0..) |*exact_row, row_index| {
        var counted_velocities: [exact.columns]f64 = undefined;
        rowVelocities(table, row_index, &counted_velocities);
        for (counted_velocities, exact_row.velocities, exact_row.densities) |counted, exact_velocity, density| {
            const gap: f64 = counted - exact_velocity;
            weighted_square_sum += density * gap * gap;
            weight_sum += density;
        }
    }
    return sqrt(weighted_square_sum / weight_sum);
}
