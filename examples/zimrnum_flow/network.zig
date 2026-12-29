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
//!   * OR BY IMPROVED MEAN FLOWS (the plan's 4.9 and 9.7): a share of each step's rows JUMP - from a start s to a
//!     landing s + h, both drawn from iMF's logit-normal - and the network learns u(z, s, h), the average velocity
//!     over the jump, through the identity v = u - h du/ds: its compound velocity V = u - h sg(u') regressed onto the
//!     pair's velocity, u' the network's own derivative along its own path (`recordTangent`), each row weighted
//!     1 / (|e|^2 + c). The robot's three mean flow kernels do the arithmetic (`zn_mlp.mean_flow_boundary`,
//!     `mean_flow_tangent_rows`, `mean_flow_gradient`), on the page's rows [z | s | h].
//!   * OR BY THE ORIGINAL MEANFLOW (the plan's 1.11 and U8): iMF's step with u' taken along each pair's own straight
//!     velocity x - e - the label, not the network's answer for it (`zn_mlp.Params.mean_flow_direction_source`) - so
//!     with no boundary pass. Its paper's loss, (u - sg(u_tgt))^2, is the compound's with that direction, in value and
//!     in gradient: the same kernels serve both.
//!   * EACH BATCH ENDS BY READING THE NETWORK on the board's lines (`fieldLine`) - the exact tables' 64 step rows at
//!     h = 0, and under a mean flow every K's jumps, the probe's chord and the jumps' triangle (`TrianglePlaces`) -
//!     256 rows a line, one chunk of lines a batch, in turn, for the field the particles cross. The last step's rows
//!     can be read back as its kernel laid them (`Trainer.requestStepRows`): the batch on the board.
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
const clamp = zm.clamp;
const clamp01 = zm.clamp01;
const pow = zm.pow;
const ln = zm.ln;
const _f32 = zm._f32;
const _f64 = zm._f64;
const _u32 = zm._u32;
const kit_mlp = z.kit_mlp;
const latStepSeed = zn_mlp.latStepSeed;

/// The kit's kernels on a pipe - a device's, or their CPU twin - and its MLP on them.
pub const Pipe = z.Compute(zn_mlp);
pub const Network = kit_mlp.KitMlp(zn_mlp);

/// A row's inputs, as the pairs' kernel lays them: [z, s, h] - the place, the kit's time and the jump.
pub const input_count: u32 = zn_mlp.line_flow_row_width;
/// Where in a row the kit's mean flow kernels find the time (`zn_mlp.Params.flow_time_column`); the jump follows it.
const time_column: u32 = 1;
/// Pairs drawn a step (the plan's 4.8).
pub const rows_per_step: u32 = 1024;
/// MINIBATCH OT's LARGEST GROUP (the plan's 10.7, D37): pairs made by rank within groups of up to 64 rows - past it the
/// sorted pairing already shows where the pairs tend.
pub const most_pair_group_size: u32 = 64;
/// THE GRID the network is read on: the exact tables' step rows by their columns, so that the network's field and the
/// exact one meet cell for cell - grid row g is step row g / columns, at column g mod columns. The field's first lines
/// (`fieldLine`).
pub const grid_rows: u32 = exact.step_rows * exact.columns;
/// THE FIELD's LINES (`fieldLine`): the grid's 64 at h = 0; then, under a mean flow, the jumps' block - every K's
/// steps, 1 + 2 + .. + 64 = 127 lines, and one spare - the chord's block, the grid's rows each jumping to the probe's
/// r, and the jumps' triangle's block (`triangle_lines`): 304 lines, so that every chunk tiles them.
pub const velocity_lines: u32 = exact.step_rows;
pub const jump_lines: u32 = 2 * exact.step_rows;
pub const chord_lines: u32 = exact.step_rows;
pub const first_chord_line: u32 = velocity_lines + jump_lines;
/// A CHUNK of the field, what a batch reads: a power of two of whole lines, so that the chunks tile the field - at
/// most 4,096 rows (the plan's 4.8; the room a job's result keeps, kernels.zig), at least one line.
pub const most_chunk_rows: u32 = 4096;
const fewest_chunk_rows: u32 = exact.columns;
/// THE JUMPS' TRIANGLE (the plan's 9.8, U9): the plane of jumps from t back to r < t, in sixteenths - every jump from
/// t = k / 16 to r = m / 16, m < k (`triangleCell`): 136 cells, the one jump (0, 1) at its corner and every jump the
/// sampler takes for K up to 16 among them. Each cell is read at 64 places, at p_t's quantiles (`TrianglePlaces`), so
/// that its error counts where the mass is: 8,704 rows after the chord's - 34 lines, the block 48, whole chunks of the
/// most rows.
pub const triangle_steps: u32 = 16;
pub const triangle_cells: u32 = triangle_steps * (triangle_steps + 1) / 2;
pub const triangle_places: u32 = 64;
pub const triangle_rows: u32 = triangle_cells * triangle_places;
pub const first_triangle_line: u32 = first_chord_line + chord_lines;
pub const triangle_cell_lines: u32 = (triangle_rows + exact.columns - 1) / exact.columns;
const lines_a_chunk: u32 = most_chunk_rows / exact.columns;
pub const triangle_lines: u32 = (triangle_cell_lines + lines_a_chunk - 1) / lines_a_chunk * lines_a_chunk;
/// The places the network reads the triangle at: each of its 16 start times' 64 (`TrianglePlaces.startPlaces`).
pub const triangle_start_place_count: u32 = triangle_steps * triangle_places;
pub const most_field_lines: u32 = first_triangle_line + triangle_lines;
pub const most_field_rows: u32 = most_field_lines * exact.columns;
/// THE CPU's CHUNK (the plan's 9.9, D27): one step row. The twin reads a 4,096-row chunk in about the time of a step,
/// so a job of the GPU's chunk carried one step; a step row's leaves the job its steps, and the grid comes back in 64
/// jobs - a couple of seconds - instead of 4.
pub const cpu_chunk_rows: u32 = fewest_chunk_rows;
/// The most hidden layers the panel offers.
pub const most_hidden_layers: u32 = 4;

pub const Activation = enum(u32) { relu = 0, tanh = 1 };
pub const Optimizer = enum(u32) { adam = 0, sgd = 1 };

/// iMF's SHARE OF ROWS THAT JUMP, r != t - its paper's 50% - which the panel sets when the method is chosen.
pub const imf_jump_share: f32 = 0.5;
/// iMF's FLOOR c under a row's weight, 1 / (|e|^2 + c), as its log10: its code's 0.01.
pub const imf_loss_floor_log10: f32 = -2.0;
/// THE ORIGINAL MEANFLOW's SHARE OF ROWS THAT JUMP: its paper's 25%, the best of its Table 1a (61.06 FID, against
/// 63.14 at 50% and 67.32 at 100%).
pub const original_mean_flow_jump_share: f32 = 0.25;
/// THE ORIGINAL MEANFLOW's FLOOR c, as its log10: its paper's 10^-3 (section 4.3), under the weight's power p = 1, its
/// final configuration's (Table 4).
pub const original_mean_flow_loss_floor_log10: f32 = -3.0;
/// The lowest c the panel offers: the smallest a paper uses, MeanFlow's.
pub const lowest_loss_floor_log10: f32 = original_mean_flow_loss_floor_log10;

/// HOW THE NETWORK LEARNS (the plan's 9.7): flow matching - every row at h = 0, u regressed onto its pair's velocity -
/// or a mean flow, a share of the rows jumping (4.9): Improved Mean Flows, its derivative taken along the network's
/// own velocity, or the original MeanFlow, along each pair's own (1.11).
pub const Method = enum(u32) {
    flow_matching = 0,
    improved_mean_flow = 1,
    original_mean_flow = 2,

    /// A MEAN FLOW's KNOBS AS ITS PAPER SETS THEM: the share of rows that jump, r != t, and the log10 of the floor c
    /// under each row's weight 1 / (e^2 + c) - the weight's power 1 in both papers, as the kit's kernel has it.
    pub const PapersKnobs = struct {
        jump_share: f32,
        loss_floor_log10: f32,
    };

    /// Whether `method` learns a mean flow - jump rows, u(z, s, h) - rather than the velocity alone.
    pub fn isAMeanFlow(method: Method) bool {
        return method != .flow_matching;
    }

    /// `method`'s paper's knobs - none for flow matching, which jumps no rows and weighs none.
    pub fn papersKnobs(method: Method) ?PapersKnobs {
        return switch (method) {
            .flow_matching => null,
            .improved_mean_flow => .{ .jump_share = imf_jump_share, .loss_floor_log10 = imf_loss_floor_log10 },
            .original_mean_flow => .{
                .jump_share = original_mean_flow_jump_share,
                .loss_floor_log10 = original_mean_flow_loss_floor_log10,
            },
        };
    }
};
/// WHAT THE NETWORK OUTPUTS (the plan's 1.12, 9.7): a velocity, or a LANDING - x-prediction: the point on the data's
/// axis where its chord, prolonged, arrives (JiT's, DynaFlow+'s X1-hat, pMF's) - read as a velocity wherever one is
/// wanted, u = (x_hat - z) / max(1 - s, 1/64) in the kit's time (`zn_mlp.landing_to_velocity`).
pub const Output = enum(u32) { velocity = 0, landing = 1 };
/// WHAT A LANDING NETWORK's FLOW MATCHING LOSS COMPARES (D24): velocities - its landing converted, JiT's - or the
/// landings themselves against the data - DynaFlow+'s, the velocity loss with each row weighted by t^2. A mean flow's
/// loss is on velocities whatever the output (pMF's).
pub const LossOn = enum(u32) { velocities = 0, landings = 1 };

/// THE FLOOR UNDER THE TIME LEFT where a landing is read as a velocity (`zn_mlp.landing_time_floor`): 1/64, the
/// sampler's finest step - JiT clips its own at 0.05 - alike in training and in use.
pub const landing_time_floor: f32 = zn_mlp.landing_time_floor; // lint:off dead-code: verified by zimrnum_flow tests

/// THE MEAN FLOWS' TIME LAW in the kit's convention (`zn_mlp.meanFlowRow`), iMF's and MeanFlow's alike: each of a jump
/// row's two times sigmoid(0.4 + 1 x N(0, 1)) - the papers' logit-normal(-0.4, 1) with the noise at 0, as the robot's
/// kernels draw it.
pub const mean_flow_time_location: f32 = 0.4;
pub const mean_flow_time_scale: f32 = 1.0;

/// The network and how it learns, as the panel sets them - the plan's defaults (4.8): 3 x 64 tanh, Adam at 3e-3, by
/// flow matching. Numbers alone, so that a job's header can carry them whole (the plan's S2c).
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
    method: Method = .flow_matching,
    /// Under a mean flow, the share of a step's rows that jump (`jumpRows`); the rest are flow matching's.
    jump_share: f32 = imf_jump_share,
    /// Under a mean flow, log10 of the floor c under each row's weight: from MeanFlow's -3 and iMF's -2 up to 4, where
    /// the weight is all but constant and Adam's step ignores it - plain squared error.
    loss_floor_log10: f32 = imf_loss_floor_log10,
    output: Output = .velocity,
    /// A landing network's flow matching loss: on velocities, or on landings (`lossIsOnLandings`).
    loss_on: LossOn = .velocities,

    /// Whether the loss compares landings: flow matching's landing network with DynaFlow+'s loss, alone.
    pub fn lossIsOnLandings(settings: Settings) bool {
        return settings.method == .flow_matching and settings.output == .landing and settings.loss_on == .landings;
    }

    /// The rows of a step that jump: none under flow matching; the share's of `rows_per_step`, rounded.
    pub fn jumpRows(settings: Settings) u32 {
        const is_a_mean_flow: bool = settings.method.isAMeanFlow();
        if (!is_a_mean_flow) {
            return 0;
        }
        const share: f32 = clamp01(settings.jump_share);
        return @round(share * _f32(rows_per_step));
    }

    /// The floor c itself.
    pub fn lossFloor(settings: Settings) f32 {
        return pow(10.0, settings.loss_floor_log10);
    }

    /// THE SETTINGS WITH THEIR METHOD's PAPER's KNOBS (`Method.papersKnobs`): a mean flow's share of jump rows and its
    /// floor c as its paper has them, set whenever the method is chosen - by the panel's switch or the tour's stop;
    /// flow matching's settings as they are.
    pub fn withPapersKnobs(settings: Settings) Settings {
        var with_knobs: Settings = settings;
        if (settings.method.papersKnobs()) |knobs| {
            with_knobs.jump_share = knobs.jump_share;
            with_knobs.loss_floor_log10 = knobs.loss_floor_log10;
        }
        return with_knobs;
    }

    /// The lines the network is read on: the grid alone, or the grid and the two blocks of jumps (`fieldLine`).
    pub fn fieldLineCount(settings: Settings) u32 {
        const is_a_mean_flow: bool = settings.method.isAMeanFlow();
        return if (is_a_mean_flow) most_field_lines else velocity_lines;
    }
};

/// THE KIT's TIME FOR THE PAGE's `time` (the door, in): the kit runs from the noise at 0 to the data at 1, the papers'
/// time backward - so step row j, at t = 1 - j / 64 on the page, is at j / 64 for the network.
pub fn kitTime(time: f64) f64 {
    return 1.0 - time;
}

/// THE LOG10 OF c FROM WHICH A MEAN FLOW's LOSS IS READ AGAINST ITS FLOOR: at c = 100 a row's weight, 1 / (e^2 + c),
/// moves by under a tenth across the errors a batch holds - the loss all but a plain mean of squares. Below it the
/// weighted loss is another quantity, with no floor of this kind (the plan's 9.8).
pub const floor_shown_from_log10: f32 = 2.0;

/// A MEAN FLOW's JUMP ROW STARTS at the earlier of two draws of iMF's logit-normal (`zn_mlp.meanFlowRow`): of density
/// 2 f(s) (1 - F(s)) at the kit's time s, f and F the logit-normal's - N(location, scale^2) in logit(s).
fn jumpStartDensity(kit_time: f64) f64 {
    const is_inside: bool = kit_time > 0.0 and kit_time < 1.0;
    if (!is_inside) {
        return 0.0;
    }
    const scale: f64 = mean_flow_time_scale;
    const standard: f64 = (ln(kit_time / (1.0 - kit_time)) - mean_flow_time_location) / scale;
    const density: f64 = target.normalDensity(standard) / (scale * kit_time * (1.0 - kit_time));
    return 2.0 * density * (1.0 - target.normalCumulative(standard));
}

/// THE STANDARD NORMAL's DRAW THAT PUTS A JUMP ROW's TIME AT `time` ON THE PAGE: the kit draws each of a jump row's
/// two times as sigmoid(0.4 + n) in its own time (`zn_mlp.meanFlowRow`), which is t = 1 - that = sigmoid(-0.4 - n)
/// on the page - the papers' logit-normal(-0.4, 1). So -n = (logit(t) + 0.4) / 1, itself a standard normal's draw,
/// rising with t: G(t) = Phi of it.
fn jumpTimeStandard(time: f64) f64 {
    return (ln(time / (1.0 - time)) + mean_flow_time_location) / mean_flow_time_scale;
}

/// G(t): the share of a jump row's draws of time at or before `time`, on the page (`jumpTimeStandard`). The earlier
/// of two draws is the row's r, the later its t: under G, each draw is uniform, and the pair (G(r), G(t)) uniform on
/// the triangle G(r) < G(t) - the law the batch's rows are held to (the plan's U9).
pub fn jumpTimeShare(time: f64) f64 {
    if (time <= 0.0) {
        return 0.0;
    }
    if (time >= 1.0) {
        return 1.0;
    }
    return target.normalCumulative(jumpTimeStandard(time));
}

/// g(t) = G'(t), the density of one draw of a jump row's time on the page: a row's (r, t), the earlier and the later
/// of two, has the density 2 g(r) g(t) on r < t - the triangle's contours (the plan's 9.8).
pub fn jumpTimeDensity(time: f64) f64 {
    const is_inside: bool = time > 0.0 and time < 1.0;
    if (!is_inside) {
        return 0.0;
    }
    const slope_of_the_logit: f64 = 1.0 / (time * (1.0 - time));
    return target.normalDensity(jumpTimeStandard(time)) * slope_of_the_logit / mean_flow_time_scale;
}

/// THE ROWS' TIMES UNDER `settings`' METHOD, as weights over the exact tables' rows - row j at the kit's j / 64 -
/// for the loss's floor (`exact.Tables.lossFloorOverTimes`): flow matching's rows uniform in time, the trapezoid's
/// weights; a mean flow's jump rows, their share of the batch, at their start's law (`jumpStartDensity`) - read at
/// each row and normalised over the rows. They sum to 1 - but for a loss on landings (DynaFlow+'s), whose rows each
/// weigh their velocity's error by t^2 (the plan's 1.12): each row's weight times its own t^2.
pub fn rowTimeWeights(settings: Settings, out_weights: *[exact.time_rows]f64) void {
    const jump_share: f64 = _f64(settings.jumpRows()) / _f64(rows_per_step);
    var density_sum: f64 = 0.0;
    for (0..exact.time_rows) |row_index| {
        density_sum += jumpStartDensity(kitTime(exact.rowTime(row_index)));
    }
    for (out_weights, 0..) |*weight, row_index| {
        const is_end_row: bool = row_index == 0 or row_index == exact.step_rows;
        const trapezoid_share: f64 = if (is_end_row) 0.5 else 1.0;
        const uniform_weight: f64 = trapezoid_share / _f64(exact.step_rows);
        const jump_weight: f64 = jumpStartDensity(kitTime(exact.rowTime(row_index))) / density_sum;
        weight.* = (1.0 - jump_share) * uniform_weight + jump_share * jump_weight;
        if (settings.lossIsOnLandings()) {
            const row_time: f64 = exact.rowTime(row_index);
            weight.* *= row_time * row_time;
        }
    }
}

/// A LINE OF THE FIELD: 256 places, one kit time and one jump.
pub const FieldLine = struct {
    kit_time: f64,
    jump: f64,
};

/// FIELD LINE `line`, for the probe's chord ending on step row `chord_end_row` (the page's r = 1 - e / 64). The grid's
/// first: step row j at h = 0, at the kit's time j / 64 (`kitTime`). Then the jumps' block: step k of K from the
/// kit's k / K, jumping 1/K - K's lines from the block's line K - 1, so the K that holds block line b is the largest
/// power of two at or below b + 1; its last line, K = 128's first, is the spare. Then the chord's block: step row j
/// jumping to the chord's end, (e - j) / 64 - none at or past it, where the row's own time is r and u is v (the plan's
/// 9.6).
pub fn fieldLine(line: u32, chord_end_row: u32) FieldLine {
    const is_on_the_grid: bool = line < velocity_lines;
    if (is_on_the_grid) {
        return .{ .kit_time = kitTime(exact.rowTime(line)), .jump = 0.0 };
    }
    const is_a_chord_line: bool = line >= first_chord_line;
    if (is_a_chord_line) {
        const step_row: u32 = line - first_chord_line;
        const rows_to_the_end: u32 = chord_end_row -| step_row;
        const row_spacing: f64 = 1.0 / _f64(exact.step_rows);
        return .{ .kit_time = kitTime(exact.rowTime(step_row)), .jump = _f64(rows_to_the_end) * row_spacing };
    }
    const block_line: u32 = line - velocity_lines;
    const step_count: u32 = @as(u32, 1) << @intCast(31 - @clz(block_line + 1));
    const step_index: u32 = block_line + 1 - step_count;
    return .{ .kit_time = _f64(step_index) / _f64(step_count), .jump = 1.0 / _f64(step_count) };
}

/// The field's line where K = `steps`' jumps begin, one line a step.
pub fn firstJumpLine(steps: particles.Steps) u32 {
    return velocity_lines + _u32(steps.count()) - 1;
}

/// The field line holding the network's value at step row `step_row`: its velocity, or - `reads_the_chord` - its u
/// to the chord's end, a chord line before the end row and its velocity at and after it (u is v there).
fn lineOf(
    step_row: usize,
    chord_end_row: u32,
    reads_the_chord: bool,
) usize {
    const is_before_the_end: bool = step_row < chord_end_row;
    return if (reads_the_chord and is_before_the_end) first_chord_line + step_row else step_row;
}

/// THE NETWORK's VALUE AT (`time`, `place`) from its field's lines, `field_velocities` as the chunks bring them back
/// (`collectChunk`) - its velocity, or its u to the chord's end - straight between the two step rows around the time
/// and the two columns around the place (`particles.readColumns`).
pub fn fieldValueAt(
    field_velocities: *const [most_field_rows]f32,
    chord_end_row: u32,
    point: [2]f64,
    reads_the_chord: bool,
) f64 {
    const position: f64 = clamp((1.0 - point[0]) * _f64(exact.step_rows), 0.0, _f64(exact.step_rows - 1));
    const lower_row: usize = @min(zm.floori(usize, position), exact.step_rows - 2);
    const along: f64 = position - _f64(lower_row);
    var row_values: [2]f64 = undefined;
    for (&row_values, 0..) |*row_value, row_offset| {
        const line: usize = lineOf(lower_row + row_offset, chord_end_row, reads_the_chord);
        var line_values: [exact.columns]f64 = undefined;
        for (&line_values, field_velocities[line * exact.columns ..][0..exact.columns]) |*value, field_value| {
            value.* = field_value;
        }
        row_value.* = particles.readColumns(&line_values, point[1]);
    }
    return row_values[0] + (row_values[1] - row_values[0]) * along;
}

/// A PROBE's POINT, in the page's convention: its time, its place, and the time r its chord runs back to.
pub const ProbePoint = struct {
    time: f64,
    place: f64,
    landing_time: f64,
};

/// THE NETWORK's CHORD AT A POINT (the plan's 9.5, U6), read from its field: its own velocity there, v^; its u to r,
/// and where it lands at r and at t = 0; du/dt as the point rides the network's OWN path - moved along v^, r held, by
/// differences a step row apart, one-sided at t = 1 and at r - the derivative iMF takes; V = u + (t - r) du/dt, which
/// its loss regresses; the identity's residual is V - v^, what its training drives to zero there.
pub const NetworkChord = struct {
    velocity: f64,
    average_velocity: f64,
    landing: f64,
    foot: f64,
    rate_along_path: f64,
    compound_velocity: f64,
};

/// The network's chord at `probe`, from `field_velocities` read for the chord ending on `chord_end_row`.
pub fn chordAt(
    field_velocities: *const [most_field_rows]f32,
    chord_end_row: u32,
    probe: ProbePoint,
) NetworkChord {
    const point: [2]f64 = .{ probe.time, probe.place };
    const velocity: f64 = fieldValueAt(field_velocities, chord_end_row, point, false);
    const average_velocity: f64 = fieldValueAt(field_velocities, chord_end_row, point, true);
    const row_spacing: f64 = 1.0 / _f64(exact.step_rows);
    const later_time: f64 = @min(probe.time + row_spacing, 1.0);
    const earlier_time: f64 = @max(probe.time - row_spacing, probe.landing_time);
    const has_room: bool = later_time > earlier_time;
    const rate_along_path: f64 = if (has_room) rate: {
        const later_point: [2]f64 = .{ later_time, probe.place + velocity * (later_time - probe.time) };
        const earlier_point: [2]f64 = .{ earlier_time, probe.place + velocity * (earlier_time - probe.time) };
        const later: f64 = fieldValueAt(field_velocities, chord_end_row, later_point, true);
        const earlier: f64 = fieldValueAt(field_velocities, chord_end_row, earlier_point, true);
        break :rate (later - earlier) / (later_time - earlier_time);
    } else 0.0;
    const chord_length: f64 = probe.time - probe.landing_time;
    const chord: NetworkChord = .{
        .velocity = velocity,
        .average_velocity = average_velocity,
        .landing = probe.place - chord_length * average_velocity,
        .foot = probe.place - probe.time * average_velocity,
        .rate_along_path = rate_along_path,
        .compound_velocity = average_velocity + chord_length * rate_along_path,
    };
    return chord;
}

/// THE PAGE's OWN REGIONS FOR A MEAN FLOW in the kit's buffers (the plan's 4.9): in acts after the quantile table's
/// knots - so that the kit's `fits` counts them - and in dacts the caller's own (`KitMlp.caller_dacts_offset`). Room
/// for every row to jump, so that the share moves freely.
pub const MeanFlowRegions = struct {
    /// acts: the code's spread, one number, 1 - the page's places are their own unit - which the kernels multiply by.
    spread: u32,
    /// acts: each row's data x, where the direction's kernel reads a row's code (`zn_mlp.codePathPoint`).
    data: u32,
    /// acts: the jump rows' directions, [rows, 3] - each row's input moving with its start, its landing held.
    directions: u32,
    /// acts: two regions of [rows, widest layer] the tangent passes from layer to layer (`Trainer.recordTangent`).
    tangents: [2]u32,
    /// acts: each jump row's own velocity v^, packed - the directions' first column, kept for the landing's tangent
    /// read as a velocity's (`zn_mlp.landing_tangent_to_velocity`), after the pass over every row has overwritten
    /// the boundary pass's outputs. Under the original MeanFlow, each row's x - e: the move its tangent is taken along.
    boundary_velocities: u32,
    /// dacts: each row's target, the pair's velocity x - e - then its error, V - (x - e) (`zn_mlp.mean_flow_gradient`).
    targets: u32,

    /// The acts they take after the knots, for a network of `settings`' width.
    fn actsFloats(settings: Settings) u32 {
        const tangent_floats: u32 = 2 * rows_per_step * settings.hidden_width;
        return 1 + rows_per_step + rows_per_step * input_count + tangent_floats + rows_per_step;
    }

    /// The regions of `settings`' network, from the acts after its knots and its own dacts.
    fn at(
        settings: Settings,
        acts_after_knots: u32,
        caller_dacts: u32,
    ) MeanFlowRegions {
        const spread: u32 = acts_after_knots;
        const data: u32 = spread + 1;
        const directions: u32 = data + rows_per_step;
        const first_tangent: u32 = directions + rows_per_step * input_count;
        const second_tangent: u32 = first_tangent + rows_per_step * settings.hidden_width;
        const boundary_velocities: u32 = second_tangent + rows_per_step * settings.hidden_width;
        const regions: MeanFlowRegions = .{
            .spread = spread,
            .data = data,
            .directions = directions,
            .tangents = .{ first_tangent, second_tangent },
            .boundary_velocities = boundary_velocities,
            .targets = caller_dacts,
        };
        return regions;
    }
};

/// THE NETWORK OF `settings` AS THE KIT's `Spec`, reading `field_rows` grid rows a batch and holding the quantile
/// table - and under a mean flow its own regions (`MeanFlowRegions`) - built here alone, so that the page's network and
/// S2c's job are one network. `hidden_widths` holds the layers' widths, and outlives the spec. Under flow matching the
/// spec is S2's, every offset as it was.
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
    const is_a_mean_flow: bool = settings.method.isAMeanFlow();
    const mean_flow_acts: u32 = if (is_a_mean_flow) MeanFlowRegions.actsFloats(settings) else 0;
    const mean_flow_dacts: u32 = if (is_a_mean_flow) rows_per_step else 0;
    const spec: kit_mlp.Spec = .{
        .inputs = input_count,
        .hidden = hidden_widths[0..settings.hidden_layer_count],
        .outputs = 1,
        .act = activation,
        .rows = rows_per_step,
        .field_rows = field_rows,
        .table_floats = _u32(target.quantile_knot_count) + mean_flow_acts,
        .caller_dacts_floats = mean_flow_dacts,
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
/// step of flow matching dispatches its pairs, every layer forward, the loss and its gradient, up to three kernels a
/// layer backward and the optimiser; a mean flow's besides the direction and two kernels a layer along it
/// (`Trainer.recordMeanFlowStep`), and iMF's alone the boundary and a forward of every layer over the jump rows; a
/// landing network's besides its conversions - two for flow matching, four for a mean flow, and iMF's boundary's.
/// Then the batch reads the field, every layer forward once more, and a landing network converts it.
pub fn mostStepsPerBatch(settings: Settings) u32 {
    const layer_count: u32 = settings.hidden_layer_count + 1;
    const is_a_mean_flow: bool = settings.method.isAMeanFlow();
    const takes_the_boundary_pass: bool = settings.method == .improved_mean_flow;
    const outputs_landings: bool = settings.output == .landing;
    const conversions: u32 = if (!outputs_landings) 0 else if (is_a_mean_flow) 4 else 2;
    const boundary_conversions: u32 = @intFromBool(outputs_landings);
    const boundary_dispatches: u32 = if (takes_the_boundary_pass) 1 + layer_count + boundary_conversions else 0;
    const step_dispatches: u32 = if (is_a_mean_flow) 6 * layer_count + 3 else 4 * layer_count + 4;
    const dispatches_per_step: u32 = conversions + boundary_dispatches + step_dispatches;
    const field_dispatches: u32 = layer_count + 1;
    return @max((Pipe.recording_slots - field_dispatches) / dispatches_per_step, 1);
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

/// `fieldGap` over the step rows from `first_step_row` on.
fn fieldGapOverRows(
    grid_velocities: []const f32,
    tables: *const exact.Tables,
    first_step_row: usize,
) f64 {
    const is_whole_grid: bool = grid_velocities.len == grid_rows;
    assertf(is_whole_grid, @src(), "a grid of {d} velocities, wanted {d}", .{ grid_velocities.len, grid_rows });
    var weighted_square_sum: f64 = 0.0;
    var weight_sum: f64 = 0.0;
    for (tables.rows[first_step_row..exact.step_rows], first_step_row..) |*exact_row, step_row| {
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

/// THE NETWORK's FIELD AGAINST THE EXACT ONE (the plan's 4.7): the RMS of their difference over the grid's cells - the
/// network's velocities grid row by grid row, as the chunks bring them back (`collectChunk`) - each cell weighted by
/// the exact density there, as counting's gap is (`counting.fieldGap`).
pub fn fieldGap(grid_velocities: []const f32, tables: *const exact.Tables) f64 {
    return fieldGapOverRows(grid_velocities, tables, 0);
}

/// THE FIRST STEP ROW NEAR THE DATA, t <= 1/4 (the plan's 1.13, P-B): there the exact velocity in the gaps between
/// bumps grows like 1/t, which a velocity network must output and a landing network need not.
pub const first_row_near_the_data: usize = exact.step_rows * 3 / 4;

/// THE FIELD's GAP NEAR THE DATA (P-B): `fieldGap` over the step rows from t = 1/4 on.
pub fn fieldGapNearTheData(grid_velocities: []const f32, tables: *const exact.Tables) f64 {
    return fieldGapOverRows(grid_velocities, tables, first_row_near_the_data);
}

/// THE NETWORK's FIELD FOR K EULER STEPS, from its grid: step k reads the grid's step row k (64 / K), as counting's
/// does (`counting.eulerFieldFromCounts`) - the network's velocity, read at h = 0.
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

/// THE NETWORK's FIELD FOR K JUMPS, from the field's jumps' block (`fieldLine`): step k reads K's line k, the network's
/// average velocity over the step from t_k = 1 - k / K to t_k - 1/K - in the page's convention, as the field's chunks
/// come back (`collectChunk`). A mean flow's alone: flow matching's network reads no jumps' lines.
pub fn jumpFieldFromLines(
    field_velocities: []const f32,
    steps: particles.Steps,
    out_field: *particles.StepField,
) void {
    const has_jump_lines: bool = field_velocities.len == most_field_rows;
    const message: []const u8 = "a field of {d} velocities, wanted {d}";
    assertf(has_jump_lines, @src(), message, .{ field_velocities.len, most_field_rows });
    const step_count: usize = steps.count();
    const first_line: usize = firstJumpLine(steps);
    out_field.step_count = step_count;
    for (0..step_count) |step_index| {
        const line: usize = first_line + step_index;
        const line_velocities: []const f32 = field_velocities[line * exact.columns ..][0..exact.columns];
        for (&out_field.velocities[step_index], line_velocities) |*velocity, line_velocity| {
            velocity.* = line_velocity;
        }
    }
}

/// A CELL OF THE JUMPS' TRIANGLE: the jump from `time` t back to `landing_time` r, in the page's convention - and
/// the two times' places among the triangle's sixteenths, k and m (`TrianglePlaces`).
pub const TriangleCell = struct {
    landing_time: f64,
    time: f64,
    landing_step: u32,
    time_step: u32,
};

/// THE TRIANGLE's CELL `cell_index`: the cells of t = 1/16 first, then of 2/16, and on - each start time's from
/// r = 0 up to the sixteenth before it - so that the cells of t = k / 16 begin at k (k - 1) / 2.
pub fn triangleCell(cell_index: u32) TriangleCell {
    const is_a_cell: bool = cell_index < triangle_cells;
    assertf(is_a_cell, @src(), "cell {d} of a triangle of {d}", .{ cell_index, triangle_cells });
    var time_step: u32 = 1;
    while (cell_index >= time_step * (time_step + 1) / 2) {
        time_step += 1;
    }
    const landing_step: u32 = cell_index - time_step * (time_step - 1) / 2;
    const step_length: f64 = 1.0 / _f64(triangle_steps);
    const cell: TriangleCell = .{
        .landing_time = _f64(landing_step) * step_length,
        .time = _f64(time_step) * step_length,
        .landing_step = landing_step,
        .time_step = time_step,
    };
    return cell;
}

/// THE INDEX OF THE CELL jumping from t = `time_step` / 16 back to r = `landing_step` / 16 (`triangleCell`'s order).
pub fn triangleCellIndex(landing_step: u32, time_step: u32) u32 {
    const is_a_jump: bool = landing_step < time_step and time_step <= triangle_steps;
    assertf(is_a_jump, @src(), "no cell jumps from {d} back to {d} sixteenths", .{ time_step, landing_step });
    return time_step * (time_step - 1) / 2 + landing_step;
}

/// THE TRIANGLE's PLACES (the plan's 9.8, U9): at each of its 17 times t = k / 16 - from the data's, k = 0, to the
/// noise's, k = 16 - the 64 places at p_t's quantiles (i + 1/2) / 64, from the pairing's exact tables
/// (`exact.quantileOfRow` on row 64 - 4k). A particle keeps its rank (the plan's 1.2), so place i at one time and
/// place i at another lie on one path, and the exact u of the jump between them is their gap over its length
/// (`exactVelocity`) - one road to it; `exact.averageVelocity`, a bisection of the closed form, is the other.
pub const TrianglePlaces = struct {
    places: [triangle_steps + 1][triangle_places]f64,

    /// The places of `tables`, every row of whose that the triangle reads must be computed.
    pub fn of(tables: *const exact.Tables) TrianglePlaces {
        var triangle: TrianglePlaces = undefined;
        const rows_a_step: usize = exact.step_rows / triangle_steps;
        for (&triangle.places, 0..) |*step_places, time_step| {
            const row: *const exact.Row = &tables.rows[exact.step_rows - rows_a_step * time_step];
            for (step_places, 0..) |*place, place_index| {
                const rank: f64 = (_f64(place_index) + 0.5) / _f64(triangle_places);
                place.* = exact.quantileOfRow(row, rank);
            }
        }
        return triangle;
    }

    /// THE EXACT u OF `cell` AT ITS PLACE `place_index`: from place i at t back to place i at r - one path - their gap
    /// over the jump's length.
    pub fn exactVelocity(
        triangle: *const TrianglePlaces,
        cell: TriangleCell,
        place_index: usize,
    ) f64 {
        const start: f64 = triangle.places[cell.time_step][place_index];
        const landing: f64 = triangle.places[cell.landing_step][place_index];
        return (start - landing) / (cell.time - cell.landing_time);
    }

    /// THE PLACES THE NETWORK IS READ AT, into `out_start_places`: each start time's 64 - t = 1/16 to 1, the cells'
    /// starts - in f32, as the trainer lays them (`Trainer.setTriangleStartPlaces`) and the CPU's job carries them.
    pub fn startPlaces(
        triangle: *const TrianglePlaces,
        out_start_places: *[triangle_start_place_count]f32,
    ) void {
        for (triangle.places[1..], 0..) |*step_places, start_index| {
            for (step_places, out_start_places[start_index * triangle_places ..][0..triangle_places]) |place, *out| {
                out.* = @floatCast(place);
            }
        }
    }
};

/// THE TRIANGLE's ERRORS (the plan's 9.8, U9): each cell's RMS of the network's u against the exact u over its 64
/// places, from the network's field as the chunks bring it back (`collectChunk`) - the page's u, e - x, on the
/// triangle's lines - into `out_errors`, cell by cell.
pub fn triangleErrors(
    field_velocities: *const [most_field_rows]f32,
    triangle: *const TrianglePlaces,
    out_errors: *[triangle_cells]f64,
) void {
    const first_row: usize = first_triangle_line * exact.columns;
    for (out_errors, 0..) |*cell_error, cell_index| {
        const cell: TriangleCell = triangleCell(_u32(cell_index));
        const cell_first_row: usize = first_row + cell_index * triangle_places;
        const cell_rows: []const f32 = field_velocities[cell_first_row..][0..triangle_places];
        var square_sum: f64 = 0.0;
        for (cell_rows, 0..) |network_velocity, place_index| {
            const gap: f64 = network_velocity - triangle.exactVelocity(cell, place_index);
            square_sum += gap * gap;
        }
        cell_error.* = sqrt(square_sum / _f64(triangle_places));
    }
}

/// THE BATCH ON THE BOARD (the plan's 9.8, U9; D29): of the last step's rows as its kernel laid them, read back, every
/// 16th - 64 of the 1,024, the jump rows and the flow rows in their shares: a step lays its jump rows first
/// (`zn_mlp.line_flow_rows`), so its first 64 would all jump. Read back, never drawn again on the host: a host copy of
/// the kernel's draws would be a second definition of them (claude.md: a transcription drifts).
pub const shown_batch_rows: u32 = 64;
pub const shown_batch_row_stride: u32 = rows_per_step / shown_batch_rows;
pub const shown_batch_floats: u32 = shown_batch_rows * input_count;

/// A ROW OF A BATCH in the page's convention: its place, its time t and the time r it jumps back to - its own t for a
/// row of flow matching.
pub const BatchRow = struct {
    place: f64,
    time: f64,
    landing_time: f64,
};

/// A ROW's INPUTS [z, s, h] READ THROUGH THE DOOR (out): the place as it is - one point of the pair's line in either
/// convention; t = 1 - s; the jump lands at the kit's s + h, the page's r = 1 - (s + h) = t - h.
pub fn batchRowOf(row_inputs: *const [input_count]f32) BatchRow {
    const kit_time: f64 = row_inputs[time_column];
    const jump: f64 = row_inputs[time_column + 1];
    const time: f64 = 1.0 - kit_time;
    const row: BatchRow = .{ .place = row_inputs[0], .time = time, .landing_time = time - jump };
    return row;
}

/// THE SHOWN ROWS' INPUTS from a step's, [rows_per_step, 3] (`Trainer.requestStepRows`): every
/// `shown_batch_row_stride`-th row, in order, into `out_shown_inputs` - by the page and by the CPU's job alike.
pub fn takeShownBatchRows(
    step_inputs: []const f32,
    out_shown_inputs: *[shown_batch_floats]f32,
) void {
    const step_floats: usize = rows_per_step * input_count;
    const is_a_step: bool = step_inputs.len == step_floats;
    assertf(is_a_step, @src(), "a step of {d} inputs, wanted {d}", .{ step_inputs.len, step_floats });
    for (0..shown_batch_rows) |shown_index| {
        const step_row: usize = shown_index * shown_batch_row_stride;
        const row_inputs: *const [input_count]f32 = step_inputs[step_row * input_count ..][0..input_count];
        out_shown_inputs[shown_index * input_count ..][0..input_count].* = row_inputs.*;
    }
}

/// THE LOSS OF A BATCH's LAST STEP on its way back (`Trainer.requestLoss`): flow matching's mean squared error, which
/// `mse_value` sums on the machine; or a mean flow's rows' errors, V - (x - e), each written by `mean_flow_gradient`,
/// whose mean square is taken here - the loss unweighted, whose floor is a field's (the plan's 1.11).
pub const LossRequest = union(enum) {
    squared_error: Pipe.RangeRequest(.loss),
    mean_flow_errors: MeanFlowErrors,

    pub const MeanFlowErrors = struct {
        request: Pipe.RangeRequest(.dacts),
        gpa: Allocator,
        errors: []f32,
    };

    /// The loss into `out_loss` once it has landed - true - or false at once, `out_loss` left as it was.
    pub fn collect(loss_request: *LossRequest, out_loss: *f32) bool {
        switch (loss_request.*) {
            .squared_error => |*request| {
                var loss: [1]f32 = undefined;
                const has_landed: bool = request.collect(&loss);
                if (has_landed) {
                    out_loss.* = loss[0];
                }
                return has_landed;
            },
            .mean_flow_errors => |*errors| {
                const has_landed: bool = errors.request.collect(errors.errors);
                if (!has_landed) {
                    return false;
                }
                var square_sum: f64 = 0.0;
                for (errors.errors) |row_error| {
                    const error_value: f64 = row_error;
                    square_sum += error_value * error_value;
                }
                out_loss.* = @floatCast(square_sum / _f64(errors.errors.len));
                errors.gpa.free(errors.errors);
                return true;
            },
        }
    }

    /// The request given up, if it has not landed.
    pub fn discard(loss_request: *LossRequest) void {
        switch (loss_request.*) {
            .squared_error => |*request| request.discard(),
            .mean_flow_errors => |*errors| {
                errors.request.discard();
                errors.gpa.free(errors.errors);
            },
        }
    }
};

/// THE TRAINER: the network on its pipe, how its pairs are made, and which chunk of the field the next batch reads.
pub const Trainer = struct {
    gpa: Allocator,
    network: *Network,
    /// Whether a noise is paired with its own landing, T(e) - the sorted pairing (the plan's D7) - rather than with
    /// a draw of its own. Read as each step is recorded.
    pairs_are_sorted: bool,
    /// Where the pairs are not sorted, the size of the groups of rows whose noises and draws are paired by rank -
    /// minibatch OT (the plan's 10.7, D37), from 1, a draw of each noise's own, to `most_pair_group_size`. Read as each
    /// step is recorded.
    pair_group_size: u32,
    /// The step row the probe's chord ends on, which the chord's block of the field jumps to (`fieldLine`): the
    /// page's, before each batch - r = 0, the one jump, until it says.
    chord_end_row: u32,
    /// The seed of every step's pairs, drawn with the step's number (`recordPairs`).
    draw_seed: u32,
    /// The drawing's version whose quantile table is on the pipe - null before the first (`setTable`).
    table_version: ?u32,
    /// Field rows a batch reads (`fieldChunkRows`), the lines it reads in turn (`fieldLine`), the chunk the next batch
    /// reads, and its inputs, laid on the host.
    chunk_rows: u32,
    field_line_count: u32,
    next_chunk: u32,
    chunk_inputs: []f32,
    /// A mean flow's regions (`MeanFlowRegions`), and the rows of each step that jump and the floor under a row's
    /// weight, as the panel last set them (`takeLiveSettings`) - null under flow matching.
    mean_flow: ?MeanFlowRegions,
    jump_rows: u32,
    loss_floor: f32,
    /// What the network outputs, and whether its loss compares landings (`Settings.lossIsOnLandings`) - for its
    /// life: another output is another network.
    output: Output,
    loss_is_on_landings: bool,
    /// Whether a mean flow's derivative is taken along each pair's own straight velocity x - e - the original
    /// MeanFlow's direction, which needs no boundary pass - rather than along the network's own velocity, iMF's: for
    /// the network's life, as its method is.
    direction_is_the_target: bool,
    /// THE TRIANGLE's PLACES the network is read at (`TrianglePlaces.startPlaces`): each start time's 64, as the page
    /// last set them (`setTriangleStartPlaces`) - 0 before, a place like any other.
    triangle_start_places: [triangle_start_place_count]f32,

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
        const is_a_mean_flow: bool = settings.method.isAMeanFlow();
        const knots_end: u32 = network.table_offset + _u32(target.quantile_knot_count);
        const mean_flow: ?MeanFlowRegions = if (is_a_mean_flow)
            .at(settings, knots_end, network.caller_dacts_offset)
        else
            null;
        if (mean_flow) |regions| {
            pipe.uploadAt(.acts, regions.spread, &[1]f32{1.0});
        }
        const trainer: Trainer = .{
            .gpa = gpa,
            .network = network,
            .pairs_are_sorted = false,
            .pair_group_size = 1,
            .chord_end_row = exact.step_rows,
            .draw_seed = settings.seed,
            .table_version = null,
            .chunk_rows = chunk_rows,
            .field_line_count = settings.fieldLineCount(),
            .next_chunk = 0,
            .chunk_inputs = chunk_inputs,
            .mean_flow = mean_flow,
            .jump_rows = settings.jumpRows(),
            .loss_floor = settings.lossFloor(),
            .output = settings.output,
            .loss_is_on_landings = settings.lossIsOnLandings(),
            .direction_is_the_target = settings.method == .original_mean_flow,
            .triangle_start_places = @splat(0.0),
        };
        return trainer;
    }

    pub fn deinit(trainer: *Trainer) void {
        trainer.gpa.free(trainer.chunk_inputs);
        trainer.network.deinit();
    }

    /// The chunks the field is read in, one a batch.
    pub fn chunkCount(trainer: *const Trainer) u32 {
        return trainer.field_line_count * _u32(exact.columns) / trainer.chunk_rows;
    }

    /// THE PANEL's LIVE SETTINGS, taken up before a batch: the rate and SGD's momentum are the network's spec, which
    /// each step reads as it is recorded (`KitMlp.recordStep`); a mean flow's share of jump rows and its floor c are
    /// read as each step is recorded (`recordMeanFlowStep`) - the network means the same with either. The shape, the
    /// activation, the optimiser and the method are not: a change of those makes a fresh network.
    pub fn takeLiveSettings(trainer: *Trainer, settings: Settings) void {
        trainer.network.spec.rate = settings.rate;
        const is_sgd: bool = settings.optimizer == .sgd;
        if (is_sgd) {
            trainer.network.spec.optimizer = .{ .sgd = .{ .momentum = settings.momentum } };
        }
        if (trainer.mean_flow != null) {
            trainer.jump_rows = settings.jumpRows();
            trainer.loss_floor = settings.lossFloor();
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

    /// THE TRIANGLE's PLACES SET, the places its cells are read at (`TrianglePlaces.startPlaces`): laid with each chunk
    /// of its lines on the host (`fieldRowInputs`), as a batch or a job records it.
    pub fn setTriangleStartPlaces(
        trainer: *Trainer,
        start_places: *const [triangle_start_place_count]f32,
    ) void {
        trainer.triangle_start_places = start_places.*;
    }

    /// FIELD ROW `field_row`'s INPUTS [z, s, h]: on the board's lines its column's place, and its line's kit time and
    /// jump (`fieldLine`); on the triangle's, its cell's (`triangleCell`) - one of its start time's 64 places, that
    /// time and the jump - and past the last cell, the noise's centre at h = 0: read, never used.
    fn fieldRowInputs(trainer: *const Trainer, field_row: u32) [input_count]f32 {
        const columns: u32 = _u32(exact.columns);
        const line_index: u32 = field_row / columns;
        const is_a_triangle_line: bool = line_index >= first_triangle_line;
        if (!is_a_triangle_line) {
            const line: FieldLine = fieldLine(line_index, trainer.chord_end_row);
            const place_x: f64 = exact.columnX(field_row % columns);
            return .{ @floatCast(place_x), @floatCast(line.kit_time), @floatCast(line.jump) };
        }
        const triangle_row: u32 = field_row - first_triangle_line * columns;
        const is_a_cell_row: bool = triangle_row < triangle_rows;
        if (!is_a_cell_row) {
            return .{ 0.0, 0.0, 0.0 };
        }
        const cell: TriangleCell = triangleCell(triangle_row / triangle_places);
        const place_index: u32 = triangle_row % triangle_places;
        const place: f32 = trainer.triangle_start_places[(cell.time_step - 1) * triangle_places + place_index];
        return .{ place, @floatCast(kitTime(cell.time)), @floatCast(cell.time - cell.landing_time) };
    }

    /// The next chunk's inputs, laid on the host (`fieldRowInputs`).
    fn layChunkInputs(trainer: *Trainer) void {
        const first_field_row: u32 = trainer.next_chunk * trainer.chunk_rows;
        for (0..trainer.chunk_rows) |chunk_row| {
            const row_inputs: *[input_count]f32 = trainer.chunk_inputs[chunk_row * input_count ..][0..input_count];
            row_inputs.* = trainer.fieldRowInputs(first_field_row + _u32(chunk_row));
        }
    }

    /// THE PAIRING AS THE KIT's ROWS KERNEL READS IT (`zn_mlp.Params.line_flow_sorted`, `lineFlowGroupSize`): 1 for the
    /// sorted pairing; otherwise the groups' size B from 2 up - and a group of one, the independent pairing, 0.
    fn pairingWord(trainer: *const Trainer) u32 {
        if (trainer.pairs_are_sorted) {
            return 1;
        }
        const pairs_are_grouped: bool = trainer.pair_group_size > 1;
        return if (pairs_are_grouped) trainer.pair_group_size else 0;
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
            .line_flow_sorted = trainer.pairingWord(),
            .line_flow_target = @intFromBool(trainer.loss_is_on_landings),
        };
        network.pipe.run("line_flow_rows", rows_per_step);
    }

    /// THE LANDINGS AT `outputs_at` READ AS VELOCITIES, in place (`zn_mlp.landing_to_velocity`): `row_count` rows,
    /// each against its own input row at `inputs_at` - its place and its time - u = (x_hat - z) / max(1 - s, 1/64).
    fn recordLandingsAsVelocities(
        trainer: *Trainer,
        outputs_at: u32,
        inputs_at: u32,
        row_count: u32,
    ) void {
        const pipe: *Pipe = trainer.network.pipe;
        pipe.params = .{
            .rows = row_count,
            .in_dim = 1,
            .stride = input_count,
            .y_off = inputs_at,
            .x_off = outputs_at,
            .flow_time_column = time_column,
        };
        pipe.run("landing_to_velocity", row_count);
    }

    /// THE OUTPUTS' GRADIENT, a velocity's, MADE A LANDING's, in place (`zn_mlp.landing_gradient`): dL/dx_hat =
    /// dL/du / max(1 - s, 1/64), every row of the batch, against its input row.
    fn recordVelocityGradientAsLandings(trainer: *Trainer) void {
        const network: *Network = trainer.network;
        network.pipe.params = .{
            .rows = rows_per_step,
            .in_dim = 1,
            .stride = input_count,
            .y_off = network.inputs_offset,
            .dx_off = network.outputs_gradient_offset,
            .flow_time_column = time_column,
        };
        network.pipe.run("landing_gradient", rows_per_step);
    }

    /// ONE STEP OF A LANDING NETWORK's FLOW MATCHING WITH THE LOSS ON VELOCITIES (JiT's), into the open recording,
    /// after its pairs (`recordPairs`): the forward, its landings read as velocities (`recordLandingsAsVelocities`),
    /// the squared error against the pairs' velocities and its gradient - `KitMlp.recordStep`'s - that gradient made
    /// the landings' (`recordVelocityGradientAsLandings`), the backward and the optimiser's step. The output layer is
    /// linear: its backward reads none of the outputs the conversion wrote over.
    fn recordLandingStep(trainer: *Trainer) void {
        const network: *Network = trainer.network;
        const pipe: *Pipe = network.pipe;
        network.adam_step += 1;
        const outputs_at: u32 = network.application.outputsOffset();
        network.application.forward(pipe, network.inputs_offset, 0);
        trainer.recordLandingsAsVelocities(outputs_at, network.inputs_offset, rows_per_step);
        pipe.params = .{
            .rows = rows_per_step,
            .out_dim = 1,
            .y_off = outputs_at,
            .t_off = network.targets_offset,
        };
        pipe.run("mse_value", 1);
        pipe.params = .{
            .rows = rows_per_step,
            .out_dim = 1,
            .y_off = outputs_at,
            .t_off = network.targets_offset,
            .dy_off = network.outputs_gradient_offset,
        };
        pipe.run("mse_bwd", rows_per_step);
        trainer.recordVelocityGradientAsLandings();
        network.application.backward(
            pipe,
            rows_per_step,
            network.inputs_offset,
            0,
            network.outputs_gradient_offset,
            .overwrite,
        );
        network.recordOptimizerStep();
    }

    /// ONE STEP OF IMPROVED MEAN FLOWS, into the open recording (the plan's 4.9; the robot's own recipe,
    /// `ChunkCodeFlow.recordMeanFlowGradient`, on the page's rows):
    ///
    ///     the rows        `line_flow_rows` in a mean flow's batch: the first `jump_rows` rows jumping from s to
    ///                     s + h, their two times iMF's logit-normal; the rest flow matching's, h = 0, s uniform; each
    ///                     row's velocity x - e at the targets, its data x kept
    ///     the boundary    the jump rows' h set to 0, the network over them alone: each one's velocity at its start, v^
    ///     the direction   each jump row's input moving as its start moves along its path at v^, its landing held -
    ///                     (v^, 1, -1) - and its h given back
    ///     the pass        the network over every row: u(z, s, h), its values kept for the backward
    ///     the tangent     u' along the directions on the jump rows (`recordTangent`)
    ///     the gradient    V = u - h u', its error against x - e, each row weighted 1 / (|e|^2 + c), at the outputs
    ///     the rest        the backward through u alone - the tangent is data - and the optimiser's step
    ///
    /// A LANDING NETWORK's (pMF's): each pass's landings read as velocities where they are made - the boundary's, the
    /// pass's (`recordLandingsAsVelocities`) - the tangent's as a velocity's (`zn_mlp.landing_tangent_to_velocity`,
    /// from each jump row's v^, kept packed from its direction), and the gradient at the outputs made the landings'.
    /// THE ORIGINAL MEANFLOW's (the plan's 1.11, U8): no boundary pass - the direction (x - e, 1, -1), each jump row's
    /// own straight velocity, read from its target (`mean_flow_direction_source`); the rest as iMF's, a landing's v^
    /// kept then its x - e, the move the tangent was taken along. Its paper's loss, (u - sg(u_tgt))^2 with
    /// u_tgt = (x - e) + h u', is V's error squared: one kernel's value and gradient.
    /// Under the step's own seed, which every kernel of the step reads alike.
    fn recordMeanFlowStep(trainer: *Trainer, regions: MeanFlowRegions) void {
        const network: *Network = trainer.network;
        const pipe: *Pipe = network.pipe;
        // Drawn under the steps taken before this one, as flow matching's pairs are (`recordPairs`, then the kit's
        // step counts it): a share of 0 lays flow matching's rows to the bit.
        const step_seed: u32 = latStepSeed(trainer.draw_seed, network.adam_step);
        network.adam_step += 1;
        const jump_rows: u32 = trainer.jump_rows;
        const has_jump_rows: bool = jump_rows > 0;
        const outputs_landings: bool = trainer.output == .landing;
        const outputs_at: u32 = network.application.outputsOffset();
        const step_params: zn_mlp.Params = .{
            .rows = rows_per_step,
            .lat_seed = step_seed,
            .in_dim = 1,
            .stride = input_count,
            .flow_time_column = time_column,
            .flow_mean = 1,
            .flow_mean_jump_rows = jump_rows,
            .flow_mean_time_location = mean_flow_time_location,
            .flow_mean_time_scale = mean_flow_time_scale,
            .flow_mean_loss_floor = trainer.loss_floor,
        };
        pipe.params = step_params;
        pipe.params.x_off = network.table_offset;
        pipe.params.count = target.quantile_knot_count;
        pipe.params.y_off = network.inputs_offset;
        pipe.params.t_off = network.targets_offset;
        pipe.params.z_off = regions.data;
        pipe.params.dy_off = regions.targets;
        pipe.params.line_flow_sorted = trainer.pairingWord();
        pipe.run("line_flow_rows", rows_per_step);
        if (has_jump_rows) {
            const takes_the_boundary_pass: bool = !trainer.direction_is_the_target;
            if (takes_the_boundary_pass) {
                pipe.params = step_params;
                pipe.params.y_off = network.inputs_offset;
                pipe.run("mean_flow_boundary", jump_rows);
                network.application.forwardRows(pipe, jump_rows, network.inputs_offset, 0);
                if (outputs_landings) {
                    trainer.recordLandingsAsVelocities(outputs_at, network.inputs_offset, jump_rows);
                }
            }
            pipe.params = step_params;
            pipe.params.y_off = network.inputs_offset;
            pipe.params.u_off = regions.directions;
            pipe.params.z_off = outputs_at;
            pipe.params.l_off = regions.spread;
            pipe.params.x_off = regions.data;
            pipe.params.dy_off = regions.targets;
            pipe.params.mean_flow_direction_source = @intFromBool(trainer.direction_is_the_target);
            pipe.run("mean_flow_tangent_rows", jump_rows * input_count);
            if (outputs_landings) {
                trainer.recordBoundaryVelocitiesKept(regions, jump_rows);
            }
        }
        network.application.forward(pipe, network.inputs_offset, 0);
        if (outputs_landings) {
            trainer.recordLandingsAsVelocities(outputs_at, network.inputs_offset, rows_per_step);
        }
        const output_tangents_at: u32 = if (has_jump_rows) trainer.recordTangent(regions, jump_rows) else outputs_at;
        if (outputs_landings and has_jump_rows) {
            pipe.params = .{
                .rows = jump_rows,
                .in_dim = 1,
                .stride = input_count,
                .y_off = network.inputs_offset,
                .x_off = outputs_at,
                .z_off = output_tangents_at,
                .t_off = regions.boundary_velocities,
                .flow_time_column = time_column,
            };
            pipe.run("landing_tangent_to_velocity", jump_rows);
        }
        pipe.params = step_params;
        pipe.params.x_off = outputs_at;
        pipe.params.z_off = output_tangents_at;
        pipe.params.l_off = regions.spread;
        pipe.params.y_off = network.inputs_offset;
        pipe.params.dy_off = regions.targets;
        pipe.params.dx_off = network.outputs_gradient_offset;
        pipe.run("mean_flow_gradient", rows_per_step);
        if (outputs_landings) {
            trainer.recordVelocityGradientAsLandings();
        }
        network.application.backward(
            pipe,
            rows_per_step,
            network.inputs_offset,
            0,
            network.outputs_gradient_offset,
            .overwrite,
        );
        network.recordOptimizerStep();
    }

    /// EACH JUMP ROW's OWN VELOCITY v^ KEPT, packed (`MeanFlowRegions.boundary_velocities`): its direction's first
    /// column (`zn_mlp.copy_columns`) - the move the tangent is taken along - before the pass over every row writes
    /// over the boundary pass's outputs.
    fn recordBoundaryVelocitiesKept(
        trainer: *Trainer,
        regions: MeanFlowRegions,
        jump_rows: u32,
    ) void {
        const pipe: *Pipe = trainer.network.pipe;
        pipe.params = .{
            .rows = jump_rows,
            .count = 1,
            .x_off = regions.directions,
            .stride = input_count,
            .col = 0,
            .y_off = regions.boundary_velocities,
            .destination_stride = 1,
            .destination_column = 0,
        };
        pipe.run("copy_columns", jump_rows);
    }

    /// THE NETWORK's MOVE ALONG THE JUMP ROWS' DIRECTIONS (the plan's S3a-ii), u' = du/ds with the landing held, one
    /// layer after another from the directions: each layer's linear part along the direction, y' = x' W - the blocked
    /// forward with `dense_along_direction`, no bias - then its activation's slope at the pass's kept outputs
    /// (`act_tangent`; the output layer is linear). Reads the pass just recorded over every row - the jump rows its
    /// first - and writes the tangent's regions alone, two in turn, so the backward reads the pass as it was. Returns
    /// where the output's move is, [jump rows, 1].
    fn recordTangent(
        trainer: *Trainer,
        regions: MeanFlowRegions,
        jump_rows: u32,
    ) u32 {
        const network: *Network = trainer.network;
        const pipe: *Pipe = network.pipe;
        var layer_moves_at: u32 = regions.directions;
        const layers: []const kit_mlp.KitLayer = network.network.layers;
        for (layers, network.application.layer_regions, 0..) |layer, layer_regions, layer_index| {
            const moves_at: u32 = regions.tangents[layer_index % 2];
            pipe.params = .{
                .rows = jump_rows,
                .in_dim = layer.input_width,
                .out_dim = layer.output_width,
                .act = @backingInt(zn_mlp.Act.linear),
                .x_off = layer_moves_at,
                .y_off = moves_at,
                .w_off = layer.weights_offset,
                .dense_along_direction = 1,
            };
            pipe.run("dense_fwd_tiled", zn_mlp.denseTiledInvocations(jump_rows, layer.output_width));
            const has_activation: bool = layer.kind != .plain;
            if (has_activation) {
                pipe.params = .{
                    .rows = jump_rows,
                    .out_dim = layer.output_width,
                    .act = layer.kind.fusedActivation(zn_mlp),
                    .x_off = layer_regions.linear_outputs,
                    .z_off = moves_at,
                    .y_off = moves_at,
                };
                pipe.run("act_tangent", jump_rows * layer.output_width);
            }
            layer_moves_at = moves_at;
        }
        return layer_moves_at;
    }

    /// A BATCH, recorded as one submission: `step_count` steps - each its own pairs, then the kit's step on them, or a
    /// mean flow's (`recordMeanFlowStep`) - and then the network read on the next chunk of the field, on the weights
    /// the steps leave. Nothing is read back here (`requestLoss`, `KitMlp.requestFieldOutputs`). Returns the chunk it
    /// read. The table must be on the pipe.
    pub fn recordBatch(trainer: *Trainer, step_count: u32) u32 {
        const has_table: bool = trainer.table_version != null;
        assertf(has_table, @src(), "no quantile table on the pipe: setTable before a batch", .{});
        const network: *Network = trainer.network;
        const chunk_read: u32 = trainer.next_chunk;
        trainer.layChunkInputs();
        network.setFieldInputs(trainer.chunk_inputs);
        network.pipe.beginRecording();
        // A landing network's flow matching: JiT's step on velocities, or the kit's own against the data - its pairs'
        // targets the landings (`recordPairs`) - DynaFlow+'s.
        const takes_landing_steps: bool = trainer.output == .landing and !trainer.loss_is_on_landings;
        for (0..step_count) |_| {
            if (trainer.mean_flow) |regions| {
                trainer.recordMeanFlowStep(regions);
            } else if (takes_landing_steps) {
                trainer.recordPairs();
                trainer.recordLandingStep();
            } else {
                trainer.recordPairs();
                network.recordStep();
            }
        }
        network.recordFieldForward();
        // The field read as velocities whatever the output, so that the page's copies of it hold velocities.
        if (trainer.output == .landing) {
            const field_outputs_at: u32 = network.field_application.?.outputsOffset();
            trainer.recordLandingsAsVelocities(field_outputs_at, network.field_inputs_offset, trainer.chunk_rows);
        }
        network.pipe.submitRecording();
        trainer.next_chunk = (chunk_read + 1) % trainer.chunkCount();
        return chunk_read;
    }

    /// ASK FOR THE LOSS of the last step submitted, before its update: its pairs' mean squared error (`mse_value`), or
    /// a mean flow's rows' errors, to be squared and averaged as they land (`LossRequest`).
    pub fn requestLoss(
        trainer: *Trainer,
        gpa: Allocator,
    ) Allocator.Error!LossRequest {
        const pipe: *Pipe = trainer.network.pipe;
        const regions: MeanFlowRegions = trainer.mean_flow orelse {
            return .{ .squared_error = try pipe.requestRange(gpa, .loss, 0, 1) };
        };
        const errors: []f32 = try gpa.alloc(f32, rows_per_step);
        errdefer gpa.free(errors);
        const request: Pipe.RangeRequest(.dacts) = try pipe.requestRange(gpa, .dacts, regions.targets, rows_per_step);
        return .{ .mean_flow_errors = .{ .request = request, .gpa = gpa, .errors = errors } };
    }

    /// ASK FOR THE LAST STEP's ROWS as its kernel laid them (the batch on the board, `takeShownBatchRows`): the batch's
    /// inputs [z, s, h], every row, the jump rows first. Each step of a batch lays its rows in the same place, and a
    /// mean flow's gives each jump row back its h before the pass over every row (`mean_flow_tangent_rows`), so the
    /// last step's rows are what is there once the batch has run.
    pub fn requestStepRows(
        trainer: *Trainer,
        gpa: Allocator,
    ) Allocator.Error!Pipe.RangeRequest(.acts) {
        const network: *Network = trainer.network;
        return network.pipe.requestRange(gpa, .acts, network.inputs_offset, rows_per_step * input_count);
    }
};
