//! zimrnum_flow - draw a density and watch the noise flow into it (`src/notes/zimrnum_flow_plan.md`).
//!
//! A Galton board you program by drawing the pile you want: particles fall from the noise, N(0, 1), through a velocity
//! field into bins under your drawing. Being written stage by stage - today (S1c-ii) the fall through the exact answer
//! (`exact.zig`) or through counting (`counting.zig`, flow matching with a table for a network), in 1 to 64 steps,
//! each along the velocity (Euler) or, for the exact answer, the average velocity (a jump) (`falling.zig`), over the
//! field's density or velocity and the exact paths: drag across the bins to reshape the drawing, and the bars of the
//! landings follow it, coloured by where each particle started - blue at the noise's left, red at its right - while
//! the map, under the panel's readouts, sets each landing against the transport map. The exact answer is kept up with
//! the drawing a few rows a frame, within a budget, so the frame never waits for the whole grid.

const std = @import("std");
const z = @import("zimr");
const zm = @import("zm");
const common = @import("example_common");
const counting = @import("counting.zig");
const exact = @import("exact.zig");
const falling = @import("falling.zig");
const target = @import("target.zig");

/// A wasm safety trap is a bare `RuntimeError: unreachable` without this - no message, no line (claude.md).
pub const panic = std.debug.FullPanic(common.reportPanic);

const Allocator = std.mem.Allocator;
const Random = std.Random;
const Color = zm.Color;
const Vec2 = zm.Vec2;
const clamp = zm.clamp;
const exp = zm.exp;
const float = zm.float;
const float64 = zm.float64;
const lerp = zm.lerp;
const sqrt = zm.sqrt;
const plot_ui = z.plot_ui;
const ui = z.ui;

const atkinson_mono_ttf = @embedFile("atkinson_mono_ttf");

/// The frame's share for refreshing the exact answer (the plan's 4.4): a row costs milliseconds, the whole grid far
/// more than a frame.
const exact_budget_ms: f64 = 3.0;
/// The landings are read against the exact answer every this many frames: a reading sorts them and inverts a row for
/// each, a few milliseconds.
const frames_per_readout: u32 = 6;
/// W1's noise floor is the mean of this many sets of true draws, a set a reading once the exact answer is fresh: one
/// set strays from the mean by tens of percent, too far to be a floor alone.
const floor_draw_count: u32 = 64;
/// COUNTING (the plan's 4.5): pairs splatted a frame - 131,072 splats over the 64 rows, about a millisecond - and the
/// memory, in seconds: each frame fades the table by exp(-frame seconds / memory), so a stroke is counted in within a
/// few of them.
const pairs_per_frame: usize = 2048;
const counting_memory_seconds: f64 = 2.0;
/// The board's height given to the fall; the bins have the rest.
const fall_share: f32 = 0.62;
/// The fall's time axis: the plot's y is -t, so t runs down from 0 at the top; its ticks are relabelled.
const time_tick_values = [_]f64{ 0.0, -0.25, -0.5, -0.75, -1.0 };
const time_tick_labels = [_][]const u8{ "0", "1/4", "1/2", "3/4", "1" };
/// K's choices as the panel lists them, in the order of `falling.Steps`: the list's index is the enum's.
const step_labels = [_][]const u8{ "1", "2", "4", "8", "16", "32", "64" };
const particle_radius: f32 = 2.0;
/// THE FALL's BACKGROUND: its strongest cell's alpha - the particles stay brighter than anything behind them - and the
/// speed that colours a velocity cell fully, half the board's width a unit of time.
const background_alpha: f64 = 120.0;
const velocity_scale: f64 = 4.0;
/// THE EXACT PATHS: this many iso-quantile lines, their quantiles evenly spread from the lowest share to the highest.
const path_count: usize = 21;
const path_lowest_share: f64 = 0.025;
const path_highest_share: f64 = 0.975;
const path_alpha: u8 = 150;
/// The bars let the drawing's curve show through them.
const bar_alpha: u8 = 150;
/// The frames' average follows each new frame by this share; a gap past `dropped_frame_ms` is a dropped frame at 60 Hz
/// (the plan's G1: no frame past 21 ms).
const frame_average_rate: f32 = 0.05;
const dropped_frame_ms: f32 = 21.0;
/// The drawing's colour, as zimrnum_fit's.
const drawing_color: Color = .{ .r = 96, .g = 165, .b = 250, .a = 255 };

/// WHAT THE FALL SHOWS BEHIND ITS PARTICLES of the field it reads (the plan's 4.2).
const Background = enum(i32) { density = 0, velocity = 1, none = 2 };
/// WHERE THE FALL's FIELD COMES FROM (the plan's 4.10): the exact answer, or counting.
const FieldSource = enum(i32) { exact = 0, counted = 1 };

const State = struct {
    font: z.Font,
    ui_host: z.UiHost,
    /// The drawing, and its mixture: the last one with any mass - a drawing wiped to nothing keeps the one before.
    drawing: target.Drawing,
    mixture: target.Mixture,
    /// The exact answer, refreshed a few rows a frame (`keepExactFresh`).
    tables: exact.Tables,
    /// THE FALL (`falling.zig`): its field - 64 Euler steps through the exact answer - its particles and landings, and
    /// the generator of their noise. It starts once every row of the exact answer has been computed: before that,
    /// rows hold no numbers at all.
    field: falling.StepField,
    fall: falling.Fall,
    fall_has_started: bool,
    generator: Random.DefaultPrng,
    /// THE SAMPLER the field is made for - K steps, along the velocity or the average velocity - and the one the
    /// panel wants, taken up by `runTheFall` on the next frame: a change starts the fall afresh.
    steps: falling.Steps,
    along: falling.Along,
    wanted_steps: falling.Steps,
    wanted_along: falling.Along,
    /// The field's source, and the panel's wish for it, taken up as the sampler's is.
    source: FieldSource,
    wanted_source: FieldSource,
    /// COUNTING (`counting.zig`), always under way: the table, the quantile table its pairs draw the drawing through -
    /// made again whenever the drawing has changed - and the counted field's gap to the exact one, read with the
    /// landings.
    counting_table: counting.Table,
    quantile_table: target.QuantileTable,
    field_gap: f64,
    /// What the fall shows behind its particles, and whether it draws the exact paths.
    background: Background,
    shows_exact_paths: bool,
    /// The landings read against the exact answer (`falling.readLandings`), the room it sorts them in, and the frames
    /// since the last reading.
    readout: falling.Readout,
    readout_scratch: [falling.landing_capacity]f64,
    frames_since_readout: u32,
    /// W1's NOISE FLOOR (`measureTheFloor`): its sets of true draws summed, and their squares, how many, and for which
    /// drawing - their mean is what a perfect fall reads, their spread how far one reading wanders from it.
    floor_sum: f64,
    floor_square_sum: f64,
    floor_count: u32,
    floor_version: u32,
    /// The plots' views, held still - they are drawn on, not panned - and the drawing's x at each sample.
    fall_plot_state: plot_ui.PlotState,
    bins_plot_state: plot_ui.PlotState,
    map_plot_state: plot_ui.PlotState,
    sample_xs: [target.sample_count]f64,
    /// Where the pointer was on the frame before, while a stroke lasts.
    stroke_last: target.PenPoint,
    /// The frames' time, averaged, and the worst gap since the fall started: the budget's measure (the plan's G1).
    average_frame_ms: f32,
    worst_frame_ms: f32,
};

fn initState(gpa: Allocator, f: *z.Frame, s: *State) !void {
    const font: z.Font = try z.loadFont(f, gpa, atkinson_mono_ttf, 20);
    const drawing: target.Drawing = .twoBumps();
    const mixture: target.Mixture = target.Mixture.of(drawing) orelse return error.NothingDrawn;
    var sample_xs: [target.sample_count]f64 = undefined;
    for (&sample_xs, 0..) |*sample_x, sample_index| {
        sample_x.* = target.sampleX(sample_index);
    }
    // The noise's generator, seeded by the day the page was begun: every run falls alike.
    const generator: Random.DefaultPrng = .init(20261206);
    const quantile_table: target.QuantileTable = .of(mixture);
    s.* = .{
        .font = font,
        .ui_host = z.UiHost.init(gpa, font),
        .drawing = drawing,
        .mixture = mixture,
        .tables = undefined,
        .field = undefined,
        .fall = undefined,
        .fall_has_started = false,
        .generator = generator,
        .steps = .sixty_four,
        .along = .velocity,
        .wanted_steps = .sixty_four,
        .wanted_along = .velocity,
        .source = .exact,
        .wanted_source = .exact,
        .counting_table = undefined,
        .quantile_table = quantile_table,
        .field_gap = 0.0,
        .background = .density,
        .shows_exact_paths = true,
        .readout = .{
            .bin_counts = @splat(0),
            .bin_rank_sums = @splat(0.0),
            .distance_to_drawing = 0.0,
            .map_rank_gap = 0.0,
        },
        .readout_scratch = undefined,
        .frames_since_readout = 0,
        .floor_sum = 0.0,
        .floor_square_sum = 0.0,
        .floor_count = 0,
        .floor_version = 0,
        .fall_plot_state = .{
            .x = .{ .min = target.lowest_x, .max = target.highest_x },
            .y = .{ .min = -1.0, .max = 0.0 },
            .fitted = true,
        },
        .bins_plot_state = .{
            .x = .{ .min = target.lowest_x, .max = target.highest_x },
            .y = .{ .min = 0.0, .max = target.largest_height },
            .fitted = true,
        },
        .map_plot_state = .{
            .x = .{ .min = target.lowest_x, .max = target.highest_x },
            .y = .{ .min = target.lowest_x, .max = target.highest_x },
            .fitted = true,
        },
        .sample_xs = sample_xs,
        .stroke_last = .{ .x = 0.0, .height = 0.0 },
        .average_frame_ms = 0.0,
        .worst_frame_ms = 0.0,
    };
    s.tables.reset();
    s.counting_table.clear();
}

fn deinit(gpa: Allocator, s: *State) void {
    s.ui_host.deinit();
    z.unloadFont(gpa, s.font);
}

/// THE EXACT ANSWER KEPT UP (the plan's 4.4): the mixture made again when the drawing has changed - unless nothing is
/// left drawn, when the last one stays - then the stalest rows refreshed until the frame's budget is spent. Says
/// whether any row changed.
fn keepExactFresh(s: *State) bool {
    const drawing_has_changed: bool = s.drawing.version != s.mixture.version;
    if (drawing_has_changed) {
        if (target.Mixture.of(s.drawing)) |mixture| {
            s.mixture = mixture;
        }
    }
    var has_refreshed: bool = false;
    const budget_start_ms: f64 = z.wgpu.nowMs();
    while (z.wgpu.nowMs() - budget_start_ms < exact_budget_ms) {
        const has_refreshed_a_row: bool = s.tables.refreshStalestRow(s.mixture);
        if (!has_refreshed_a_row) {
            break;
        }
        has_refreshed = true;
    }
    return has_refreshed;
}

/// COUNTING EACH FRAME (the plan's 4.5): the table faded by the frame's share of its memory, then `pairs_per_frame`
/// fresh pairs splatted - a noise, and a draw of the drawing through the quantile table, made again first if the
/// drawing has changed. Always under way, so that a switch to the counted field finds it counted.
fn countPairs(s: *State, frame_seconds: f32) void {
    const quantile_table_is_stale: bool = s.quantile_table.version != s.mixture.version;
    if (quantile_table_is_stale) {
        s.quantile_table = .of(s.mixture);
    }
    const fade_factor: f32 = float(exp(-float64(frame_seconds) / counting_memory_seconds));
    s.counting_table.fade(fade_factor);
    const random: Random = s.generator.random();
    for (0..pairs_per_frame) |_| {
        s.counting_table.splatPair(random.floatNorm(f64), s.quantile_table.draw(random.float(f64)));
    }
}

/// W1's NOISE FLOOR MEASURED (the plan's 4.7): while every exact row is fresh for the drawing, one more set of true
/// draws a reading, `floor_draw_count` sets in all; a new drawing starts the count afresh.
fn measureTheFloor(s: *State) void {
    const every_row_is_fresh: bool = s.tables.freshRowCount(s.mixture.version) == exact.time_rows;
    if (!every_row_is_fresh) {
        return;
    }
    const is_for_another_drawing: bool = s.floor_version != s.mixture.version;
    if (is_for_another_drawing) {
        s.floor_sum = 0.0;
        s.floor_square_sum = 0.0;
        s.floor_count = 0;
        s.floor_version = s.mixture.version;
    }
    const has_every_set: bool = s.floor_count >= floor_draw_count;
    if (has_every_set) {
        return;
    }
    const set_floor: f64 = falling.noiseFloor(&s.tables, s.generator.random(), &s.readout_scratch);
    s.floor_sum += set_floor;
    s.floor_square_sum += set_floor * set_floor;
    s.floor_count += 1;
}

/// THE FIELD THE FALL READS, made from its source: the exact answer, along the velocity or the average velocity; or
/// the counts, along the velocity alone.
fn makeTheField(s: *State) void {
    switch (s.source) {
        .exact => falling.fieldFromExact(&s.tables, s.steps, s.along, &s.field),
        .counted => counting.eulerFieldFromCounts(&s.counting_table, s.steps, &s.field),
    }
}

/// THE FALL RUN (the plan's 4.6): started once every exact row has been computed for the drawing - before that, rows
/// hold no numbers - and started afresh when the panel wants another sampler or source, as the landings belong to
/// the old one; its field made again whenever its source has changed - an exact row refreshed, or a frame counted;
/// every particle advanced to `now_seconds`; the landings read every few frames.
fn runTheFall(s: *State, rows_have_changed: bool, now_seconds: f64) void {
    const every_row_is_computed: bool = s.tables.freshRowCount(s.mixture.version) == exact.time_rows;
    const sampler_is_wanted_otherwise: bool = s.wanted_steps != s.steps or s.wanted_along != s.along;
    const fall_is_wanted_otherwise: bool = sampler_is_wanted_otherwise or s.wanted_source != s.source;
    const is_time_to_start: bool = !s.fall_has_started and every_row_is_computed;
    const is_time_to_restart: bool = s.fall_has_started and fall_is_wanted_otherwise;
    const field_has_changed: bool = rows_have_changed or s.source == .counted;
    if (is_time_to_start or is_time_to_restart) {
        s.steps = s.wanted_steps;
        s.along = s.wanted_along;
        s.source = s.wanted_source;
        makeTheField(s);
        s.fall.restart(&s.field, s.generator.random(), now_seconds);
        s.fall_has_started = true;
        // The worst frame since the sampler changed, as zimrnum_fit's since its box changed: a hitch before the
        // change says nothing about this sampler.
        s.worst_frame_ms = 0.0;
    } else if (s.fall_has_started and field_has_changed) {
        makeTheField(s);
    }
    if (!s.fall_has_started) {
        return;
    }
    s.fall.advance(&s.field, s.generator.random(), now_seconds);
    s.frames_since_readout += 1;
    const is_time_to_read: bool = s.frames_since_readout >= frames_per_readout;
    if (is_time_to_read) {
        falling.readLandings(&s.fall.landings, &s.tables, &s.readout_scratch, &s.readout);
        measureTheFloor(s);
        const is_counted: bool = s.source == .counted;
        if (is_counted) {
            s.field_gap = counting.fieldGap(&s.counting_table, &s.tables);
        }
        s.frames_since_readout = 0;
    }
}

/// THE FRAMES: their time averaged, and the worst gap since the fall started.
fn measureFrame(s: *State, frame_seconds: f32) void {
    const frame_ms: f32 = frame_seconds * 1000.0;
    s.average_frame_ms = lerp(s.average_frame_ms, frame_ms, frame_average_rate);
    if (s.fall_has_started) {
        s.worst_frame_ms = @max(s.worst_frame_ms, frame_ms);
    }
}

/// A rank's colour, Phi(x0) from 0 to 1: blue at the noise's left, red at its right.
fn rankColor(rank: f64) Color {
    return z.plot_core.sampleBuiltinColormap(.jet, @floatCast(rank));
}

const Layout = struct {
    board_position: Vec2,
    board_size: Vec2,
    panel_position: Vec2,
    panel_size: Vec2,
    panel_characters: f32,
};

/// Wide, the board on the left and the panel on the right; narrow (a phone), the board on top and the panel under it.
fn pageLayout(viewport_width: f32, viewport_height: f32) Layout {
    const margin: f32 = 8.0;
    const is_narrow: bool = ui.Ui.isNarrow(viewport_width);
    if (is_narrow) {
        const board_height: f32 = viewport_height * 0.55;
        const narrow_layout: Layout = .{
            .board_position = .{ margin, margin },
            .board_size = .{ viewport_width - 2.0 * margin, board_height },
            .panel_position = .{ margin, board_height + 2.0 * margin },
            .panel_size = .{ viewport_width - 2.0 * margin, viewport_height - board_height - 3.0 * margin },
            .panel_characters = 30.0,
        };
        return narrow_layout;
    }
    const panel_width: f32 = @min(460.0, viewport_width * 0.34);
    const wide_layout: Layout = .{
        .board_position = .{ margin, margin },
        .board_size = .{ viewport_width - panel_width - 3.0 * margin, viewport_height - 2.0 * margin },
        .panel_position = .{ viewport_width - panel_width - margin, margin },
        .panel_size = .{ panel_width, viewport_height - 2.0 * margin },
        .panel_characters = 28.0,
    };
    return wide_layout;
}

/// A CELL's COLOUR in the fall's background: the density as a light fog, its square root against the largest in the
/// tables, so the noise's spread at the top still shows beside the drawing's peaks; or the velocity, warm where it
/// carries rightward and cool where leftward, full at `velocity_scale`.
fn backgroundColor(
    background: Background,
    density: f64,
    largest_density: f64,
    velocity: f64,
) Color {
    switch (background) {
        .density => {
            var fog: Color = z.colors.slate_200;
            fog.a = @round(background_alpha * sqrt(density / largest_density));
            return fog;
        },
        .velocity => {
            const is_rightward: bool = velocity > 0.0;
            var flow: Color = if (is_rightward) z.colors.amber_400 else z.colors.sky_400;
            const speed_share: f64 = @min(@abs(velocity) / velocity_scale, 1.0);
            flow.a = @round(background_alpha * speed_share);
            return flow;
        },
        // Never drawn: the fall skips its background.
        .none => return .{ .r = 0, .g = 0, .b = 0, .a = 0 },
    }
}

/// ONE STEP ROW OF THE FIELD THE FALL READS, its density and its velocity at every column: the exact answer's, or the
/// counts'.
fn sourceRow(
    s: *const State,
    row_index: usize,
    out_densities: *[exact.columns]f64,
    out_velocities: *[exact.columns]f64,
) void {
    switch (s.source) {
        .exact => {
            out_densities.* = s.tables.rows[row_index].densities;
            out_velocities.* = s.tables.rows[row_index].velocities;
        },
        .counted => {
            counting.rowDensities(&s.counting_table, row_index, out_densities);
            counting.rowVelocities(&s.counting_table, row_index, out_velocities);
        },
    }
}

/// THE FALL's BACKGROUND (the plan's 4.2): the field the fall reads, behind the particles - a cell for each step row's
/// span of time and each column, coloured by `backgroundColor`; a cell with nothing to show is not drawn. Its rows
/// are read twice, once for the largest density and once to draw, rather than all held at once.
fn drawFallBackground(u: ui.Ui, s: *const State, draw_list: *ui.DrawList) void {
    var densities: [exact.columns]f64 = undefined;
    var velocities: [exact.columns]f64 = undefined;
    var largest_density: f64 = 0.0;
    for (0..exact.step_rows) |row_index| {
        sourceRow(s, row_index, &densities, &velocities);
        for (densities) |density| {
            largest_density = @max(largest_density, density);
        }
    }
    const has_mass: bool = largest_density > 0.0;
    if (!has_mass) {
        return;
    }
    // The cells' edges in pixels: a column's cell runs half a spacing to each side of it, cut at the board's ends;
    // step row j's runs from t_j down to t_(j+1).
    var column_edges: [exact.columns + 1]f32 = undefined;
    for (&column_edges, 0..) |*column_edge, edge_index| {
        const half_spacing_aside: f64 = exact.columnX(0) + exact.column_spacing * (float64(edge_index) - 0.5);
        const edge_x: f64 = clamp(half_spacing_aside, target.lowest_x, target.highest_x);
        const edge_pixel: Vec2 = s.fall_plot_state.plotToPixels(.{ edge_x, 0.0 });
        column_edge.* = edge_pixel[0];
    }
    var row_edges: [exact.step_rows + 1]f32 = undefined;
    for (&row_edges, 0..) |*row_edge, edge_index| {
        const edge_pixel: Vec2 = s.fall_plot_state.plotToPixels(.{ 0.0, -exact.rowTime(edge_index) });
        row_edge.* = edge_pixel[1];
    }
    for (0..exact.step_rows) |row_index| {
        sourceRow(s, row_index, &densities, &velocities);
        for (densities, velocities, 0..) |density, velocity, column_index| {
            const color: Color = backgroundColor(s.background, density, largest_density, velocity);
            const is_invisible: bool = color.a == 0;
            if (is_invisible) {
                continue;
            }
            const cell: z.Rectangle = .{
                .x = column_edges[column_index],
                .y = row_edges[row_index],
                .width = column_edges[column_index + 1] - column_edges[column_index],
                .height = row_edges[row_index + 1] - row_edges[row_index],
            };
            draw_list.addRectFilled(u.drawListAllocator(), cell, color.toWire());
        }
    }
}

/// THE EXACT PATHS (the plan's 4.4): `path_count` iso-quantile lines, each the noise's quantile q carried down -
/// F_t^-1(q) at every row - the road the exact flow takes a particle of rank q along. Drawn under the particles: at
/// 64 steps they ride the roads; at one jump each takes the chord, leaving its road and meeting it again at the end.
fn drawExactPaths(u: ui.Ui, s: *const State, draw_list: *ui.DrawList) void {
    var path_color: Color = z.colors.slate_200;
    path_color.a = path_alpha;
    const share_step: f64 = (path_highest_share - path_lowest_share) / float64(path_count - 1);
    for (0..path_count) |path_index| {
        const share: f64 = path_lowest_share + share_step * float64(path_index);
        const start_x: f64 = exact.quantileOfRow(&s.tables.rows[0], share);
        var previous_pixel: Vec2 = s.fall_plot_state.plotToPixels(.{ start_x, 0.0 });
        for (1..exact.time_rows) |row_index| {
            const path_x: f64 = exact.quantileOfRow(&s.tables.rows[row_index], share);
            const pixel: Vec2 = s.fall_plot_state.plotToPixels(.{ path_x, -exact.rowTime(row_index) });
            draw_list.addLine(u.drawListAllocator(), previous_pixel, pixel, path_color.toWire(), 1.0);
            previous_pixel = pixel;
        }
    }
}

/// THE FALL's PLOT: x across, time down from 0 at the top to 1 at the bottom; behind the particles the exact answer's
/// density or velocity and its paths, as the panel's Show asks; each particle a dot in its rank's colour - all drawn
/// into the window's draw list over the plot.
fn drawFall(u: ui.Ui, s: *State, size: Vec2, now_seconds: f64) void {
    // An untitled plot's hit target has one id; the bins' plot has it, so this one is pushed apart (zimrnum_fit's).
    u.pushId("the fall");
    defer u.popId();
    plot_ui.show(u, &s.fall_plot_state, size, &.{}, .{
        .interactive = false,
        .y_label = "time",
        .y_tick_values = &time_tick_values,
        .y_tick_labels = &time_tick_labels,
    });
    const draw_list: *ui.DrawList = u.getDrawList() orelse return;
    if (!s.fall_has_started) {
        return;
    }
    const shows_background: bool = s.background != .none;
    if (shows_background) {
        drawFallBackground(u, s, draw_list);
    }
    if (s.shows_exact_paths) {
        drawExactPaths(u, s, draw_list);
    }
    for (&s.fall.particles) |*particle| {
        if (particle.boardPoint(s.field.step_count, now_seconds)) |board_point| {
            const pixel: Vec2 = s.fall_plot_state.plotToPixels(.{ board_point.x, -board_point.time });
            const color: Color = rankColor(particle.rank);
            draw_list.addCircleFilled(u.drawListAllocator(), pixel, particle_radius, color.toWire(), 6);
        }
    }
}

/// THE STROKE (zimrnum_fit's): while the bins' plot is held, the drawing takes the straight line from where the pointer
/// was to where it is; a stroke starts where the pointer IS on the press frame. Called right after the plot, whose hit
/// target is then the last item.
fn drawWithThePointer(u: ui.Ui, s: *State) void {
    const plot_is_held: bool = u.isItemActive();
    const stroke_starts: bool = u.isItemActivated();
    const pointer: [2]f64 = s.bins_plot_state.getPlotMousePos();
    const pen_point: target.PenPoint = .{ .x = pointer[0], .height = pointer[1] };
    if (stroke_starts) {
        s.drawing.paintSegment(pen_point, pen_point);
    } else if (plot_is_held) {
        s.drawing.paintSegment(s.stroke_last, pen_point);
    }
    s.stroke_last = pen_point;
}

/// THE LANDINGS' BARS over the drawing: each bin's share of the landings as a density, scaled by the drawing's own
/// area - so a fall that lands as drawn fills the curve - in the colour of its landings' mean rank. A bar taller than
/// the plot is cut at its top.
fn drawLandingBars(u: ui.Ui, s: *const State) void {
    var landed_total: u32 = 0;
    for (s.readout.bin_counts) |landed_in_bin| {
        landed_total += landed_in_bin;
    }
    const has_landings: bool = landed_total > 0;
    const draw_list: *ui.DrawList = u.getDrawList() orelse return;
    if (!has_landings) {
        return;
    }
    var drawing_area: f64 = 0.0;
    for (s.drawing.heights) |height| {
        drawing_area += height * target.sample_spacing;
    }
    for (s.readout.bin_counts, s.readout.bin_rank_sums, 0..) |landed_in_bin, rank_sum, bin_index| {
        const is_empty: bool = landed_in_bin == 0;
        if (is_empty) {
            continue;
        }
        const bin_left: f64 = target.lowest_x + falling.bin_width * float64(bin_index);
        const landed_share: f64 = float64(landed_in_bin) / float64(landed_total);
        const bar_height: f64 = @min(drawing_area * landed_share / falling.bin_width, target.largest_height);
        const top_left: Vec2 = s.bins_plot_state.plotToPixels(.{ bin_left, bar_height });
        const bottom_right: Vec2 = s.bins_plot_state.plotToPixels(.{ bin_left + falling.bin_width, 0.0 });
        const bar: z.Rectangle = .{
            .x = top_left[0],
            .y = top_left[1],
            .width = bottom_right[0] - top_left[0],
            .height = bottom_right[1] - top_left[1],
        };
        var color: Color = rankColor(rank_sum / float64(landed_in_bin));
        color.a = bar_alpha;
        draw_list.addRectFilled(u.drawListAllocator(), bar, color.toWire());
    }
}

/// THE BINS' PLOT: your drawing as a curve, drawn on by dragging across it (not interactive: no pan or zoom), and the
/// landings' bars over it.
fn drawBins(u: ui.Ui, s: *State, size: Vec2) void {
    const drawing_series = [_]plot_ui.Series{
        .{
            .xs = &s.sample_xs,
            .ys = &s.drawing.heights,
            .spec = .{ .color = drawing_color, .thickness = 3.0 },
            .label = "your drawing",
        },
    };
    plot_ui.show(u, &s.bins_plot_state, size, &drawing_series, .{
        .interactive = false,
        .x_label = "x - drag across to draw",
        .y_label = "density",
    });
    drawWithThePointer(u, s);
    drawLandingBars(u, s);
}

/// THE BOARD: the fall over the bins, on one x axis.
fn drawBoard(u: ui.Ui, s: *State, layout: Layout, now_seconds: f64) void {
    u.setNextWindowPos(layout.board_position, .{});
    u.setNextWindowSize(layout.board_size, .{});
    const board_flags: ui.WindowFlags = .{ .no_title_bar = true, .no_move = true, .no_resize = true };
    const window: ui.WindowHandle = u.window("the board", .{ .flags = board_flags }) orelse return;
    defer window.close();
    const available: Vec2 = u.getContentRegionAvail();
    const spacing: f32 = u.style().item_spacing[1];
    // A short window leaves the plots no height rather than a negative one.
    const fall_height: f32 = @max(0.0, (available[1] - spacing) * fall_share);
    const bins_height: f32 = @max(0.0, available[1] - fall_height - spacing);
    drawFall(u, s, .{ available[0], fall_height }, now_seconds);
    drawBins(u, s, .{ available[0], bins_height });
}

/// THE MAP's PLOT (the plan's 4.2), under the panel's readouts: each landing in the ring at (x0, x1), a dot in its
/// rank's colour, and the exact transport map T as a line over the dots - a fall that carries each noise where T says
/// puts every dot on the line. Square, as wide as the panel when the panel has the height.
fn drawMap(u: ui.Ui, s: *State) void {
    const available: Vec2 = u.getContentRegionAvail();
    const shorter_side: f32 = @min(available[0], available[1]);
    // A panel already full leaves the map no room rather than a negative one.
    const side: f32 = @max(0.0, shorter_side);
    plot_ui.show(u, &s.map_plot_state, .{ side, side }, &.{}, .{
        .interactive = false,
        .x_label = "x0, the noise",
        .y_label = "x1, the landing",
    });
    const draw_list: *ui.DrawList = u.getDrawList() orelse return;
    if (!s.fall_has_started) {
        return;
    }
    const landings: *const falling.Landings = &s.fall.landings;
    for (landings.noises[0..landings.count], landings.landed_xs[0..landings.count]) |noise, landed_x| {
        const is_on_the_plot: bool = @abs(noise) < target.highest_x;
        if (!is_on_the_plot) {
            continue;
        }
        const pixel: Vec2 = s.map_plot_state.plotToPixels(.{ noise, landed_x });
        const landing_dot: z.Rectangle = .{ .x = pixel[0] - 1.0, .y = pixel[1] - 1.0, .width = 2.0, .height = 2.0 };
        const color: Color = rankColor(target.normalCumulative(noise));
        draw_list.addRectFilled(u.drawListAllocator(), landing_dot, color.toWire());
    }
    var map_line: [exact.columns]f64 = undefined;
    falling.mapLine(&s.tables, &map_line);
    var previous_pixel: Vec2 = s.map_plot_state.plotToPixels(.{ exact.columnX(0), map_line[0] });
    for (1..exact.columns) |column_index| {
        const pixel: Vec2 = s.map_plot_state.plotToPixels(.{ exact.columnX(column_index), map_line[column_index] });
        draw_list.addLine(u.drawListAllocator(), previous_pixel, pixel, z.colors.slate_200.toWire(), 1.5);
        previous_pixel = pixel;
    }
}

/// THE SAMPLER's CONTROLS (the plan's 4.10): K from a list of the powers of two - a slider would show the power, not K,
/// as `SliderOpts.fmt` is not honoured, and seven radio buttons would not fit across the panel - and the step along
/// the velocity or the average velocity. Only a wish: `runTheFall` takes it up on the next frame.
fn drawSampler(u: ui.Ui, s: *State) void {
    u.separatorText("Sampler");
    var steps_index: i32 = @backingInt(s.wanted_steps);
    if (u.combo("steps", &steps_index, &step_labels, .{})) {
        s.wanted_steps = @fromBackingInt(@intCast(steps_index));
    }
    var along_choice: i32 = @backingInt(s.wanted_along);
    _ = u.radioButton("Euler (velocity)", &along_choice, @backingInt(falling.Along.velocity));
    // Counting keeps no average velocity: jumps are the exact answer's alone.
    const jumps_are_offered: bool = s.wanted_source == .exact;
    u.beginDisabled(!jumps_are_offered);
    _ = u.radioButton("jumps (average velocity)", &along_choice, @backingInt(falling.Along.average_velocity));
    u.endDisabled();
    if (!jumps_are_offered) {
        along_choice = @backingInt(falling.Along.velocity);
    }
    s.wanted_along = @fromBackingInt(@intCast(along_choice));
}

/// THE FIELD's SOURCE (the plan's 4.10): the exact answer or counting - a change starts the fall afresh - and, while
/// counted, the table emptied on asking.
fn drawFieldSource(u: ui.Ui, s: *State) void {
    u.separatorText("Field");
    var source_choice: i32 = @backingInt(s.wanted_source);
    _ = u.radioButton("exact", &source_choice, @backingInt(FieldSource.exact));
    u.sameLine(.{});
    _ = u.radioButton("counted", &source_choice, @backingInt(FieldSource.counted));
    s.wanted_source = @fromBackingInt(source_choice);
    const is_counted: bool = s.wanted_source == .counted;
    if (is_counted) {
        if (u.button("Count afresh", .{})) {
            s.counting_table.clear();
        }
    }
}

/// WHAT THE FALL SHOWS (the plan's 4.10): behind the particles, the exact answer's density, its velocity - with which
/// colour carries which way - or nothing; and the exact paths, or not.
fn drawShow(u: ui.Ui, s: *State) void {
    u.separatorText("Show");
    var background_choice: i32 = @backingInt(s.background);
    _ = u.radioButton("density", &background_choice, @backingInt(Background.density));
    u.sameLine(.{});
    _ = u.radioButton("velocity", &background_choice, @backingInt(Background.velocity));
    u.sameLine(.{});
    _ = u.radioButton("none", &background_choice, @backingInt(Background.none));
    s.background = @fromBackingInt(background_choice);
    const shows_velocity: bool = s.background == .velocity;
    if (shows_velocity) {
        u.textColored(z.colors.amber_400, "  rightward", .{});
        u.sameLine(.{});
        u.textColored(z.colors.sky_400, "leftward", .{});
    }
    _ = u.checkbox("exact paths", &s.shows_exact_paths);
}

fn drawPanel(u: ui.Ui, s: *State, layout: Layout) void {
    u.setNextWindowPos(layout.panel_position, .{});
    u.setNextWindowSize(layout.panel_size, .{});
    const panel_flags: ui.WindowFlags = .{ .no_move = true, .no_resize = true };
    const panel_title: []const u8 = "zimrnum flow - noise into your drawing";
    const window: ui.WindowHandle = u.window(panel_title, .{ .flags = panel_flags }) orelse return;
    defer window.close();
    drawFieldSource(u, s);
    u.separatorText("Drawing");
    if (u.button("Two bumps", .{})) {
        s.drawing.drawTwoBumps();
    }
    u.sameLine(.{});
    if (u.button("Gaussian", .{})) {
        s.drawing.drawGaussian();
    }
    // `keepExactFresh` ran this frame: a drawing it found no mass in is still ahead of the mixture.
    const nothing_is_drawn: bool = s.drawing.version != s.mixture.version;
    if (nothing_is_drawn) {
        u.textColored(z.colors.amber_400, "nothing drawn: the last drawing stays", .{});
    }
    drawSampler(u, s);
    drawShow(u, s);
    u.separatorText("Exact answer");
    const fresh_rows: usize = s.tables.freshRowCount(s.mixture.version);
    u.text("rows fresh {d} of {d}", .{ fresh_rows, exact.time_rows });
    const is_counted: bool = s.source == .counted;
    if (is_counted) {
        u.text("the counted field off by {d:.4}", .{s.field_gap});
    }
    u.separatorText("Landings");
    if (s.fall_has_started) {
        const step_noun: []const u8 = switch (s.along) {
            .velocity => "Euler steps",
            .average_velocity => "jumps",
        };
        u.text("{d} landed, {d} {s}", .{ s.fall.landings.count, s.field.step_count, step_noun });
        u.text("from the drawing: W1 {d:.4}", .{s.readout.distance_to_drawing});
        const floor_is_measured: bool = s.floor_count >= 2 and s.floor_version == s.mixture.version;
        if (floor_is_measured) {
            const set_count: f64 = float64(s.floor_count);
            const floor_mean: f64 = s.floor_sum / set_count;
            // A difference of two near sums can round below zero.
            const floor_variance: f64 = @max(0.0, s.floor_square_sum / set_count - floor_mean * floor_mean);
            u.text("  a perfect fall: {d:.4} +- {d:.4}", .{ floor_mean, sqrt(floor_variance) });
        } else {
            u.textColored(z.colors.slate_400, "  a perfect fall: measuring", .{});
        }
        u.text("from the transport map: {d:.4} in rank", .{s.readout.map_rank_gap});
    } else {
        u.textColored(z.colors.slate_400, "the fall starts once every exact row is computed", .{});
    }
    const frames_are_smooth: bool = s.worst_frame_ms < dropped_frame_ms;
    const frames_tint: Color = if (frames_are_smooth) z.colors.emerald_400 else z.colors.red_400;
    u.textColored(frames_tint, "frames {d:.1} ms, worst {d:.0} ms", .{ s.average_frame_ms, s.worst_frame_ms });
    u.separatorText("The map: each noise to its landing");
    drawMap(u, s);
}

fn update(f: *z.Frame, s: *State) void {
    measureFrame(s, f.time.delta_time);
    const now_seconds: f64 = z.wgpu.nowMs() / 1000.0;
    const rows_have_changed: bool = keepExactFresh(s);
    countPairs(s, f.time.delta_time);
    runTheFall(s, rows_have_changed, now_seconds);
    z.clearViewport(f, z.colors.slate_900);
    const u: ui.Ui = s.ui_host.begin(f);
    const layout: Layout = pageLayout(f.window.widthf(), f.window.heightf());
    _ = u.scaleToViewport(layout.panel_size[0], layout.panel_characters);
    drawBoard(u, s, layout, now_seconds);
    drawPanel(u, s, layout);
    s.ui_host.render(f);
    z.endDrawing(f.gl);
}

pub const app: z.AppSpec(State) = .{
    .config = .{
        .window = .{
            .title = "zimr - zimrnum flow",
            .width = 1200,
            .height = 800,
            .scale_mode = .responsive,
            .depth_format = null,
        },
    },
    .init = initState,
    .memory = .managed,
    .deinit = deinit,
    .update = update,
};
