//! zimrnum_flow - FLOW MATCHING, SEEN IN ONE DIMENSION (`src/notes/zimrnum_flow_plan.md`).
//!
//! The papers' picture (the plan's section 8): time across, the place z up, so that a path's slope is its velocity.
//!   - dots start on the right, t = 1, as draws of the noise N(0, 1), and travel left to t = 0 through a velocity
//!     field - the papers' convention (exact.zig's header), the network's own behind network.zig's door;
//!   - they land in bars beside the density you draw, in a strip left of t = 0 - the field is right when the bars
//!     fill it - and a press in that strip draws;
//!   - a dot's colour is where it started, and the colours land in order: the optimal transport map;
//!   - the field is worked out exactly, counted from noise-to-data pairs - flow matching with a table for a network -
//!     or learned by a network from the same pairs, on the GPU; and crossed in 1 to 64 Euler steps, or exact jumps.
//! The files: `target.zig` the drawing and its mixture; `exact.zig` the exact field; `counting.zig` the counted one;
//! `network.zig` the network's trainer; `falling.zig` the dots, the sampler and the readouts; this file the page. The
//! exact field is kept up with the drawing a few rows a frame, within a budget, so a frame never waits for the whole
//! grid; the network trains in batches the frame never waits for.

const std = @import("std");
const z = @import("zimr");
const zm = @import("zm");
const common = @import("example_common");
const counting = @import("counting.zig");
const exact = @import("exact.zig");
const falling = @import("falling.zig");
const network = @import("network.zig");
const target = @import("target.zig");

/// A wasm safety trap is a bare `RuntimeError: unreachable` without this - no message, no line (claude.md).
pub const panic = std.debug.FullPanic(common.reportPanic);

const Allocator = std.mem.Allocator;
const Random = std.Random;
const Color = zm.Color;
const Vec2 = zm.Vec2;
const clamp = zm.clamp;
const exp = zm.exp;
const exp10 = zm.exp10;
const float = zm.float;
const float64 = zm.float64;
const lerp = zm.lerp;
const log10 = zm.log10;
const nan = zm.nan;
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
/// THE PAIRS ON SHOW: this many of the newest counted pairs drawn as straight lines, a few of each frame's taken in -
/// so a line stays about half a second instead of flickering away every frame - faint behind the dots.
const shown_pair_capacity: usize = 256;
const pairs_shown_per_frame: usize = 8;
const pair_alpha: u8 = 70;
/// THE BOARD's STRIPS (the plan's section 8, R2): left of t = 0 the drawing, a fifth of the board's width - a quarter
/// on a phone, for a finger - and right of t = 1 the noise, a tenth; its peak fills most of its strip. Their names sit
/// this far above the board's lowest place.
const drawing_strip_share: f64 = 0.2;
const drawing_strip_share_narrow: f64 = 0.25;
const noise_strip_share: f64 = 0.1;
const noise_strip_fill: f64 = 0.85;
const strip_name_lift: f64 = 0.35;
/// The board's time axis: ticks between the strips alone, and a label with the drawing's hint - shorter on a phone,
/// where the long one is cut at both ends.
const time_tick_values = [_]f64{ 0.0, 0.25, 0.5, 0.75, 1.0 };
const time_tick_labels = [_][]const u8{ "0", "1/4", "1/2", "3/4", "1" };
const time_label: []const u8 = "time t - drag in your drawing's strip to draw; its bars: where the dots landed";
const time_label_narrow: []const u8 = "time t - drag in the left strip to draw";
/// K's choices as the panel lists them, in the order of `falling.Steps`: the list's index is the enum's.
const step_labels = [_][]const u8{ "1", "2", "4", "8", "16", "32", "64" };
const particle_radius: f32 = 2.0;
/// THE BOARD's BACKGROUND: its strongest cell's alpha - the particles stay brighter than anything behind them - and the
/// speed that colours a velocity cell fully, half the board's height a unit of time.
const background_alpha: f64 = 120.0;
const velocity_scale: f64 = 4.0;
/// THE EXACT PATHS: this many iso-quantile lines, their ranks evenly spread from the lowest to the highest.
const path_count: usize = 21;
const path_lowest_rank: f64 = 0.025;
const path_highest_rank: f64 = 0.975;
const path_alpha: u8 = 150;
/// The bars let the drawing's curve show through them.
const bar_alpha: u8 = 150;
/// The frames' average follows each new frame by this share; a gap past `dropped_frame_ms` is a dropped frame at 60 Hz
/// (the plan's G1: no frame past 21 ms).
const frame_average_rate: f32 = 0.05;
const dropped_frame_ms: f32 = 21.0;
/// THE GPU's KERNELS (the plan's 4.8): zimrnum_fit's dense path, loss and both optimisers, and the pairs' kernel - this
/// page's entries in build.zig, each translated for the device: WGSL in a browser, the kernel file's SPIR-V natively.
const gpu_kernel_names = [_][:0]const u8{
    "dense_fwd_tiled",
    "act_bwd",
    "dense_bwd_w_tiled",
    "dense_bwd_x_tiled",
    "mse_bwd",
    "mse_value",
    "adam",
    "sgd",
    "line_flow_rows",
};
const gpu_kernels: [gpu_kernel_names.len]network.Pipe.KernelWgsl = kernel_table: {
    var table: [gpu_kernel_names.len]network.Pipe.KernelWgsl = undefined;
    for (gpu_kernel_names, 0..) |name, index| {
        table[index] = .{ .name = name, .wgsl = @embedFile(name ++ "_wgsl") };
    }
    break :kernel_table table;
};
/// THE GPU's BATCH, STEERED ON THE FRAMES (`steerStepsPerBatch`, zimrnum_fit's): natively a batch grows while every
/// frame during it stays under `quick_frame_ms`, in a browser while it comes back within `batch_target_seconds`; it
/// is halved when a frame was late or it took past `longest_batch_seconds`.
const quick_frame_ms: f32 = 12.5;
const batch_target_seconds: f32 = 2.0 / 60.0;
const longest_batch_seconds: f32 = 4.0 / 60.0;
/// THE NETWORK's PANEL (zimrnum_fit's knobs): the hidden widths it offers, the rate's slider over its log10 from 1e-5
/// to about 0.3, the loss chart's room in points, its height and the least loss its log axis shows, how often the
/// steps a second are renewed, and the loss's colour - the network's orange, as zimrnum_fit's.
const narrowest_layer: u32 = 4;
const widest_layer: u32 = 256;
const smallest_rate_exponent: f32 = -5.0;
const largest_rate_exponent: f32 = -0.5;
const loss_room: usize = 1024;
const loss_chart_height: f32 = 110.0;
const smallest_loss_shown: f64 = 1.0e-6;
const speed_window_seconds: f64 = 1.0;
const network_color: Color = .{ .r = 251, .g = 146, .b = 60, .a = 255 };
const activation_names = [_][]const u8{ "relu", "tanh" };
const optimizer_names = [_][]const u8{ "Adam", "SGD" };
/// The drawing's colour, as zimrnum_fit's.
const drawing_color: Color = .{ .r = 96, .g = 165, .b = 250, .a = 255 };
/// THE GUIDE's TEXT (`drawGuide`): what the board shows, why the colours matter, what flow matching is, what to try.
const guide_the_fall: []const u8 = "Each dot starts on the right (t = 1) as a random draw of the bell curve " ++
    "N(0, 1) - the noise, in the right strip - and travels left to t = 0, carried up or down by a velocity field: " ++
    "a path's slope is its velocity. The bars in the left strip, beside your drawing, are where the dots land: the " ++
    "field is right when they fill your curve. Drag in that strip to draw.";
const guide_the_colours: []const u8 = "A dot's colour is where it started: blue at the noise's bottom, red at its " ++
    "top. No dot ever passes another, so the colours land in order - in one dimension that order is the optimal " ++
    "transport map, plotted at the bottom.";
const guide_flow_matching: []const u8 = "Flow matching makes the field from pairs: a start e from the noise and " ++
    "an end x from your drawing, joined by a straight line - tick 'the pairs' to see some. The velocity at a point " ++
    "is the average slope e - x of the lines through it. The lines cross freely; the flow they average never " ++
    "lets one dot pass another. Exact works that average out; counted averages random pairs in a grid; the " ++
    "network learns it from the same pairs, its squared error at its least where it gives their average.";
const guide_what_to_try: []const u8 = "Try 1 step with Euler: every dot lands on your drawing's mean. Then jumps: " ++
    "each lands where it should. Then sort the pairs: the paths go straight, and even 1 Euler step lands right.";

/// WHAT THE FALL SHOWS BEHIND ITS PARTICLES of the field it reads (the plan's 4.2).
const Background = enum(i32) { density = 0, velocity = 1, none = 2 };
/// WHERE THE FALL's FIELD COMES FROM (the plan's 4.10): the exact answer, counting, or the network.
const FieldSource = enum(i32) { exact = 0, counted = 1, network = 2 };
/// HOW THE PAIRS ARE MADE (the plan's 4.4, D7): each start with any end of the drawing - flow matching as it is
/// trained - or with its own landing, T(e).
const Pairing = enum(i32) { independent = 0, sorted = 1 };

/// THE BATCH IN FLIGHT ON THE GPU (`submitBatch`, `collectBatch`): the chunk of the grid it read, its two readbacks -
/// each null once it has landed - its steps, and when it went.
const Batch = struct {
    chunk: u32,
    chunk_request: ?network.Pipe.RangeRequest(.acts),
    loss_request: ?network.Pipe.RangeRequest(.loss),
    steps: u32,
    submitted_ms: f64,
};

const State = struct {
    gpa: Allocator,
    font: z.Font,
    ui_host: z.UiHost,
    /// The drawing, and its mixture: the last one with any mass - a drawing wiped to nothing keeps the one before, and
    /// says so (`keepExactFresh` sets the flag; a stroke later in the frame does not move it).
    drawing: target.Drawing,
    mixture: target.Mixture,
    drawing_is_empty: bool,
    /// The exact answer, refreshed a few rows a frame (`keepExactFresh`) - and the sorted pairing's, made whole from
    /// its t = 0 row whenever that row changes (`keepSortedFresh`).
    tables: exact.Tables,
    sorted_tables: exact.Tables,
    /// THE FALL (`falling.zig`): its field - K steps through the field's source - its particles and landings, and the
    /// generator of their noise. It starts once every row of the exact answer has been computed: before that, rows
    /// hold no numbers at all.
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
    /// The field's source and the pairing, and the panel's wishes for them, taken up as the sampler's is.
    source: FieldSource,
    wanted_source: FieldSource,
    pairing: Pairing,
    wanted_pairing: Pairing,
    /// COUNTING (`counting.zig`), always under way: the table, the quantile table its pairs draw the drawing through -
    /// made again whenever the drawing has changed - and the counted field's gap to the exact one, read with the
    /// landings.
    counting_table: counting.Table,
    quantile_table: target.QuantileTable,
    field_gap: f64,
    /// What the fall shows behind its particles, whether it draws the exact paths, and whether the guide is open.
    background: Background,
    shows_exact_paths: bool,
    shows_guide: bool,
    /// THE PAIRS ON SHOW: the newest few counted pairs' e and x, in a ring - the next slot is the number taken so
    /// far, modulo the ring's size - and whether to draw them.
    shown_noise_xs: [shown_pair_capacity]f64,
    shown_data_xs: [shown_pair_capacity]f64,
    shown_pairs_taken: usize,
    shows_pairs: bool,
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
    /// The plots' views, held still - they are drawn on, not panned - the drawing's place at each sample, and where
    /// each sample's height reaches across the drawing's strip, left of t = 0 (`drawBoardPlot`).
    board_plot_state: plot_ui.PlotState,
    map_plot_state: plot_ui.PlotState,
    sample_xs: [target.sample_count]f64,
    strip_xs: [target.sample_count]f64,
    /// Where the pointer was on the frame before, and whether the press it belongs to draws: a press keeps the role
    /// of the place it started in to its release (`drawWithThePointer`).
    stroke_last: target.PenPoint,
    press_draws: bool,
    /// The frames' time, averaged, and the worst gap since the fall started: the budget's measure (the plan's G1).
    average_frame_ms: f32,
    worst_frame_ms: f32,
    /// THE NETWORK ON THE GPU (the plan's 4.8): the kit's kernels on the device - their pipelines made in the
    /// background; no pipe where the device would not make one - the trainer, made once they are, and its settings.
    gpu_pipe: ?network.Pipe,
    trainer: ?network.Trainer,
    network_settings: network.Settings,
    /// The batch in flight, the steps a batch takes (`steerStepsPerBatch`), the worst frame while the last one was in
    /// flight, and how long it took to come back.
    batch: ?Batch,
    steps_per_batch: u32,
    batch_worst_frame_ms: f32,
    last_batch_seconds: f32,
    /// THE NETWORK's FIELD: its velocities on the grid as the chunks have brought them back - whole once every chunk
    /// has landed - the chunks landed, its last loss, its steps, and the error that stopped it, if one did.
    network_grid: [network.grid_rows]f32,
    chunks_landed: u32,
    network_loss: f32,
    network_steps: u64,
    network_failure: ?[]const u8,
    /// THE NETWORK's PANEL: paused or not, a fresh start asked for - made once no batch is in flight - the rate's
    /// slider over its log10, why the kit refused the last shape asked for, and whether the section is open.
    network_paused: bool,
    network_fresh_start_due: bool,
    rate_exponent: f32,
    shape_notice: ?[]const u8,
    shows_network: bool,
    /// THE LOSS CHART: when the page started, then a point per `loss_stride`-th landed batch - its seconds and its
    /// loss (`recordLoss`) - and the floor's line across them (`drawLossChart`).
    started_ms: f64,
    loss_seconds: [loss_room]f64,
    loss_values: [loss_room]f64,
    loss_count: usize,
    loss_stride: u32,
    batches_since_loss_point: u32,
    floor_line_xs: [2]f64,
    floor_line_ys: [2]f64,
    loss_plot_state: plot_ui.PlotState,
    /// The steps a second, renewed every `speed_window_seconds` from the batches landed meanwhile.
    steps_per_second: f32,
    speed_window_start_ms: f64,
    speed_window_steps: u64,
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
    // The GPU's pipe, its pipelines made in the background: the page runs at once, and the network trains once they are
    // all made (`trainTheNetwork`).
    const gpu_pipe: ?network.Pipe = network.Pipe.initGpuInBackground(
        gpa,
        f.gpu.device,
        f.gpu.queue,
        &gpu_kernels,
    ) catch |err| no_pipe: {
        std.log.warn("zimrnum_flow: no pipe on the GPU ({s}): no network", .{@errorName(err)});
        break :no_pipe null;
    };
    const network_settings: network.Settings = .{};
    s.* = .{
        .gpa = gpa,
        .font = font,
        .ui_host = z.UiHost.init(gpa, font),
        .drawing = drawing,
        .mixture = mixture,
        .drawing_is_empty = false,
        .tables = undefined,
        .sorted_tables = undefined,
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
        .pairing = .independent,
        .wanted_pairing = .independent,
        .counting_table = undefined,
        .quantile_table = quantile_table,
        .field_gap = 0.0,
        .background = .density,
        .shows_exact_paths = true,
        .shows_guide = true,
        .shown_noise_xs = undefined,
        .shown_data_xs = undefined,
        .shown_pairs_taken = 0,
        .shows_pairs = false,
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
        // The board's time range follows its strips, set every frame (`drawBoardPlot`).
        .board_plot_state = .{
            .x = .{ .min = 0.0, .max = 1.0 },
            .y = .{ .min = target.lowest_x, .max = target.highest_x },
            .fitted = true,
        },
        .map_plot_state = .{
            .x = .{ .min = target.lowest_x, .max = target.highest_x },
            .y = .{ .min = target.lowest_x, .max = target.highest_x },
            .fitted = true,
        },
        .sample_xs = sample_xs,
        .strip_xs = @splat(0.0),
        .stroke_last = .{ .x = 0.0, .height = 0.0 },
        .press_draws = false,
        .average_frame_ms = 0.0,
        .worst_frame_ms = 0.0,
        .gpu_pipe = gpu_pipe,
        .trainer = null,
        .network_settings = network_settings,
        .batch = null,
        .steps_per_batch = 1,
        .batch_worst_frame_ms = 0.0,
        .last_batch_seconds = 0.0,
        .network_grid = @splat(0.0),
        .chunks_landed = 0,
        .network_loss = 0.0,
        .network_steps = 0,
        .network_failure = null,
        .network_paused = false,
        .network_fresh_start_due = false,
        .rate_exponent = log10(network_settings.rate),
        .shape_notice = null,
        .shows_network = true,
        .started_ms = z.wgpu.nowMs(),
        .loss_seconds = @splat(0.0),
        .loss_values = @splat(0.0),
        .loss_count = 0,
        .loss_stride = 1,
        .batches_since_loss_point = 0,
        .floor_line_xs = @splat(0.0),
        .floor_line_ys = @splat(0.0),
        .loss_plot_state = .{},
        .steps_per_second = 0.0,
        .speed_window_start_ms = z.wgpu.nowMs(),
        .speed_window_steps = 0,
    };
    s.tables.reset();
    s.sorted_tables.reset();
    s.counting_table.clear();
}

/// A batch's readbacks given up, each one that has not landed: its buffers wait for the device.
fn discardBatch(batch: *Batch) void {
    if (batch.chunk_request) |*request| {
        request.discard();
    }
    if (batch.loss_request) |*request| {
        request.discard();
    }
}

fn deinit(gpa: Allocator, s: *State) void {
    // The GPU's readbacks given up, then the trainer, then the pipe under it.
    if (s.batch) |*batch| {
        discardBatch(batch);
    }
    if (s.trainer) |*trainer| {
        trainer.deinit();
    }
    if (s.gpu_pipe) |*pipe| {
        pipe.deinit();
    }
    s.ui_host.deinit();
    z.unloadFont(gpa, s.font);
}

/// THE EXACT ANSWER KEPT UP (the plan's 4.4): the mixture made again when the drawing has changed - unless nothing is
/// left drawn, when the last one stays - then the stalest rows refreshed until the frame's budget is spent. Says
/// whether any row changed.
fn keepExactFresh(s: *State) bool {
    const drawing_has_changed: bool = s.drawing.version != s.mixture.version;
    if (drawing_has_changed) {
        const new_mixture: ?target.Mixture = target.Mixture.of(s.drawing);
        s.drawing_is_empty = new_mixture == null;
        if (new_mixture) |mixture| {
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

/// THE SORTED PAIRING KEPT UP: its rows made again, all at once - they follow from straight lines and cost little -
/// whenever the exact answer's t = 0 row, the T they read, is newer than the one they were made from. Says whether
/// they were.
fn keepSortedFresh(s: *State) bool {
    const end_version: ?u32 = s.tables.row_versions[exact.step_rows];
    const sorted_version: ?u32 = s.sorted_tables.row_versions[exact.step_rows];
    const has_end_row: bool = end_version != null;
    if (!has_end_row) {
        return false;
    }
    const is_fresh: bool = sorted_version != null and sorted_version.? == end_version.?;
    if (is_fresh) {
        return false;
    }
    exact.computeSortedRows(&s.tables, &s.sorted_tables);
    return true;
}

/// THE EXACT ANSWER FOR THE PAIRING the fall reads: the independent pairs' or the sorted pairs'.
fn pairingTables(s: *const State) *const exact.Tables {
    return switch (s.pairing) {
        .independent => &s.tables,
        .sorted => &s.sorted_tables,
    };
}

/// COUNTING EACH FRAME (the plan's 4.5): the table faded by the frame's share of its memory, then `pairs_per_frame`
/// fresh pairs splatted - a noise, and a draw of the drawing through the quantile table, made again first if the
/// drawing has changed; sorted, the noise's own landing instead - the first few of them also kept on show. Always
/// under way, so that a switch to the counted field finds it counted.
fn countPairs(s: *State, frame_seconds: f32) void {
    const quantile_table_is_stale: bool = s.quantile_table.version != s.mixture.version;
    if (quantile_table_is_stale) {
        s.quantile_table = .of(s.mixture);
    }
    const elapsed_seconds: f64 = frame_seconds;
    const fade_factor: f32 = @floatCast(exp(-elapsed_seconds / counting_memory_seconds));
    s.counting_table.fade(fade_factor);
    const random: Random = s.generator.random();
    for (0..pairs_per_frame) |pair_index| {
        const noise_x: f64 = random.floatNorm(f64);
        // The data a noise is paired with: a draw of its own, or - sorted - its own landing, T(e) = Q(Phi(e)).
        const data_rank: f64 = switch (s.pairing) {
            .independent => random.float(f64),
            .sorted => target.normalCumulative(noise_x),
        };
        const data_x: f64 = s.quantile_table.draw(data_rank);
        s.counting_table.splatPair(noise_x, data_x);
        const is_shown: bool = pair_index < pairs_shown_per_frame;
        if (is_shown) {
            const slot: usize = s.shown_pairs_taken % shown_pair_capacity;
            s.shown_noise_xs[slot] = noise_x;
            s.shown_data_xs[slot] = data_x;
            s.shown_pairs_taken += 1;
        }
    }
}

/// The network stopped by an error, kept to be drawn: nothing more is submitted.
fn stopTheNetwork(s: *State, err: anyerror) void {
    s.network_failure = @errorName(err);
}

/// Whether the GPU's pipelines are all made - asked every frame: a pipe made in the background dispatches only then.
fn gpuIsReady(s: *State) bool {
    const pipe: *network.Pipe = if (s.gpu_pipe) |*made| made else return false;
    return pipe.pipelineProgress().isComplete();
}

/// STEPS PER BATCH, steered on the frames that passed while it was in flight (zimrnum_fit's): halved when one was late
/// or the batch took past four frames to come back; grown natively while every frame stayed quick - there the frame
/// waits for the device - and in a browser, whose frames go on whatever the device does, while it came back within two
/// frames. Never past what one recording holds (`network.mostStepsPerBatch`).
fn steerStepsPerBatch(s: *State) void {
    const a_frame_was_late: bool = s.batch_worst_frame_ms > dropped_frame_ms;
    const came_back_late: bool = s.last_batch_seconds > longest_batch_seconds;
    const has_room_to_grow: bool = if (z.host.is_browser)
        s.last_batch_seconds <= batch_target_seconds
    else
        s.batch_worst_frame_ms < quick_frame_ms;
    if (a_frame_was_late or came_back_late) {
        s.steps_per_batch = @max(s.steps_per_batch / 2, 1);
    } else if (has_room_to_grow) {
        s.steps_per_batch = @min(s.steps_per_batch * 2, network.mostStepsPerBatch(s.network_settings));
    }
}

/// ONE POINT OF THE LOSS CHART for the batch just landed: every `loss_stride`-th is kept, and when the room is full
/// every other point goes and the stride doubles - the whole run stays in view, in a room that never grows
/// (zimrnum_fit's).
fn recordLoss(s: *State) void {
    s.batches_since_loss_point += 1;
    const is_kept: bool = s.batches_since_loss_point >= s.loss_stride;
    if (!is_kept) {
        return;
    }
    s.batches_since_loss_point = 0;
    const room_is_full: bool = s.loss_count == loss_room;
    if (room_is_full) {
        for (0..loss_room / 2) |kept_index| {
            s.loss_seconds[kept_index] = s.loss_seconds[2 * kept_index + 1];
            s.loss_values[kept_index] = s.loss_values[2 * kept_index + 1];
        }
        s.loss_count = loss_room / 2;
        s.loss_stride *= 2;
    }
    const loss: f64 = s.network_loss;
    s.loss_seconds[s.loss_count] = (z.wgpu.nowMs() - s.started_ms) / 1000.0;
    s.loss_values[s.loss_count] = @max(loss, smallest_loss_shown);
    s.loss_count += 1;
}

/// THE STEPS A SECOND, renewed every `speed_window_seconds` from the steps of the batches landed meanwhile.
fn renewSpeed(s: *State, landed_steps: u32) void {
    s.speed_window_steps += landed_steps;
    const window_seconds: f64 = (z.wgpu.nowMs() - s.speed_window_start_ms) / 1000.0;
    const window_is_over: bool = window_seconds >= speed_window_seconds;
    if (!window_is_over) {
        return;
    }
    s.steps_per_second = @floatCast(float64(s.speed_window_steps) / window_seconds);
    s.speed_window_steps = 0;
    s.speed_window_start_ms = z.wgpu.nowMs();
}

/// THE NEXT BATCH ON THE GPU: the drawing's quantile table put on the pipe if the drawing has changed, the pairing the
/// fall's, the panel's rate, then `steps_per_batch` steps and the grid's next chunk recorded as one submission
/// (`network.Trainer.recordBatch`), the chunk and the loss asked back. The frame never waits for them.
fn submitBatch(s: *State, trainer: *network.Trainer) void {
    const table_is_fresh: bool = trainer.table_version != null and trainer.table_version.? == s.quantile_table.version;
    if (!table_is_fresh) {
        trainer.setTable(&s.quantile_table);
    }
    trainer.pairs_are_sorted = s.pairing == .sorted;
    trainer.takeLiveSettings(s.network_settings);
    const chunk_read: u32 = trainer.recordBatch(s.steps_per_batch);
    var chunk_request: network.Pipe.RangeRequest(.acts) = trainer.network.requestFieldOutputs(s.gpa) catch |err| {
        stopTheNetwork(s, err);
        return;
    };
    const loss_request: network.Pipe.RangeRequest(.loss) = trainer.requestLoss(s.gpa) catch |err| {
        chunk_request.discard();
        stopTheNetwork(s, err);
        return;
    };
    s.batch = .{
        .chunk = chunk_read,
        .chunk_request = chunk_request,
        .loss_request = loss_request,
        .steps = s.steps_per_batch,
        .submitted_ms = z.wgpu.nowMs(),
    };
    s.batch_worst_frame_ms = 0.0;
}

/// THE BATCH's READBACKS, polled every frame, each taken as it lands: the chunk straight into the network's grid, the
/// loss beside it. Once both have, the batch is done: its steps counted, the next one steered.
fn collectBatch(s: *State) void {
    const batch: *Batch = if (s.batch) |*in_flight| in_flight else return;
    if (batch.chunk_request) |*request| {
        const chunk_rows: u32 = s.trainer.?.chunk_rows;
        const chunk_velocities: []f32 = s.network_grid[batch.chunk * chunk_rows ..][0..chunk_rows];
        const chunk_has_landed: bool = network.collectChunk(request, chunk_velocities);
        if (chunk_has_landed) {
            batch.chunk_request = null;
            s.chunks_landed += 1;
        }
    }
    if (batch.loss_request) |*request| {
        var loss: [1]f32 = undefined;
        const loss_has_landed: bool = request.collect(&loss);
        if (loss_has_landed) {
            s.network_loss = loss[0];
            batch.loss_request = null;
        }
    }
    const batch_has_landed: bool = batch.chunk_request == null and batch.loss_request == null;
    if (!batch_has_landed) {
        return;
    }
    const landed_steps: u32 = batch.steps;
    s.network_steps += landed_steps;
    s.last_batch_seconds = @floatCast((z.wgpu.nowMs() - batch.submitted_ms) / 1000.0);
    s.batch = null;
    steerStepsPerBatch(s);
    recordLoss(s);
    renewSpeed(s, landed_steps);
}

/// Whether the network's field is whole: every chunk of the grid read back at least once.
fn networkFieldIsWhole(s: *const State) bool {
    const trainer: *const network.Trainer = if (s.trainer) |*made| made else return false;
    return s.chunks_landed >= trainer.chunkCount();
}

/// THE NETWORK RELEASED FOR A FRESH START: its trainer, its field - emptied, so that its choice waits for the new
/// network's every chunk - its steps, its loss chart, and the batch's steering, as a new shape holds other batches.
fn releaseTheNetwork(s: *State) void {
    if (s.trainer) |*trainer| {
        trainer.deinit();
    }
    s.trainer = null;
    s.network_grid = @splat(0.0);
    s.chunks_landed = 0;
    s.network_steps = 0;
    s.network_loss = 0.0;
    s.loss_count = 0;
    s.loss_stride = 1;
    s.batches_since_loss_point = 0;
    s.steps_per_batch = 1;
}

/// NEW SETTINGS FOR THE NETWORK, if the kit can hold their shape: a fresh network with them, once no batch is in
/// flight. A shape that does not fit is refused with the buffer it would overflow, and the settings stay as they were.
fn takeNetworkSettings(s: *State, wanted: network.Settings) void {
    _ = network.fieldChunkRows(s.gpa, wanted) catch |err| {
        s.shape_notice = @errorName(err);
        return;
    };
    s.network_settings = wanted;
    s.shape_notice = null;
    s.network_fresh_start_due = true;
}

/// THE NETWORK TRAINED ON THE GPU (the plan's 4.8): the batch in flight collected; a fresh start made once it has
/// landed; once the GPU's pipelines are made, the trainer made - a fresh network for the settings - and the next batch
/// submitted whenever none is in flight, unless paused. Always under way, as counting is, so that a switch to the
/// network's field finds it learned.
fn trainTheNetwork(s: *State) void {
    const has_stopped: bool = s.network_failure != null;
    if (has_stopped) {
        return;
    }
    collectBatch(s);
    const restarts_now: bool = s.network_fresh_start_due and s.batch == null;
    if (restarts_now) {
        releaseTheNetwork(s);
        s.network_fresh_start_due = false;
    }
    const gpu_is_ready: bool = gpuIsReady(s);
    if (!gpu_is_ready) {
        return;
    }
    if (s.trainer == null) {
        s.trainer = network.Trainer.init(s.gpa, &s.gpu_pipe.?, s.network_settings) catch |err| {
            stopTheNetwork(s, err);
            return;
        };
    }
    const may_submit: bool = s.batch == null and !s.network_paused and !s.network_fresh_start_due;
    if (may_submit) {
        submitBatch(s, &s.trainer.?);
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

/// THE FIELD THE FALL READS, made from its source: the exact answer for the pairing, along the velocity or the average
/// velocity; or the counts, or the network's grid, along the velocity alone.
fn makeTheField(s: *State) void {
    switch (s.source) {
        .exact => falling.fieldFromExact(pairingTables(s), s.steps, s.along, &s.field),
        .counted => counting.eulerFieldFromCounts(&s.counting_table, s.steps, &s.field),
        .network => network.eulerFieldFromGrid(&s.network_grid, s.steps, &s.field),
    }
}

/// THE FALL RUN (the plan's 4.6): started once every exact row has been computed for the drawing - before that, rows
/// hold no numbers - and started afresh when the panel wants another sampler, source or pairing, as the landings
/// belong to the old one; its field made again whenever its source has changed - an exact row refreshed, or a frame
/// counted; every particle advanced to `now_seconds`; the landings read every few frames.
fn runTheFall(s: *State, rows_have_changed: bool, now_seconds: f64) void {
    const every_row_is_computed: bool = s.tables.freshRowCount(s.mixture.version) == exact.time_rows;
    const sampler_is_wanted_otherwise: bool = s.wanted_steps != s.steps or s.wanted_along != s.along;
    const field_is_wanted_otherwise: bool = s.wanted_source != s.source or s.wanted_pairing != s.pairing;
    const fall_is_wanted_otherwise: bool = sampler_is_wanted_otherwise or field_is_wanted_otherwise;
    const is_time_to_start: bool = !s.fall_has_started and every_row_is_computed;
    const is_time_to_restart: bool = s.fall_has_started and fall_is_wanted_otherwise;
    // A counted or learned field moves every frame: the counts fade and fill, the network's chunks land.
    const source_keeps_learning: bool = s.source == .counted or s.source == .network;
    const field_has_changed: bool = rows_have_changed or source_keeps_learning;
    if (is_time_to_start or is_time_to_restart) {
        // The other pairing's counts would linger for the memory's seconds: count afresh.
        const pairing_has_changed: bool = s.wanted_pairing != s.pairing;
        if (pairing_has_changed) {
            s.counting_table.clear();
        }
        s.steps = s.wanted_steps;
        s.along = s.wanted_along;
        s.source = s.wanted_source;
        s.pairing = s.wanted_pairing;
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
        switch (s.source) {
            .exact => {},
            .counted => s.field_gap = counting.fieldGap(&s.counting_table, pairingTables(s)),
            .network => s.field_gap = network.fieldGap(&s.network_grid, pairingTables(s)),
        }
        s.frames_since_readout = 0;
    }
}

/// THE FRAMES: their time averaged, the worst gap since the fall started, and the worst while the GPU's batch is in
/// flight - what steers the batch (`steerStepsPerBatch`).
fn measureFrame(s: *State, frame_seconds: f32) void {
    const frame_ms: f32 = frame_seconds * 1000.0;
    s.average_frame_ms = lerp(s.average_frame_ms, frame_ms, frame_average_rate);
    if (s.fall_has_started) {
        s.worst_frame_ms = @max(s.worst_frame_ms, frame_ms);
    }
    const batch_is_in_flight: bool = s.batch != null;
    if (batch_is_in_flight) {
        s.batch_worst_frame_ms = @max(s.batch_worst_frame_ms, frame_ms);
    }
}

/// A rank's colour, Phi(e) from 0 to 1: blue at the noise's bottom, red at its top.
fn rankColor(rank: f64) Color {
    return z.plot_core.sampleBuiltinColormap(.jet, @floatCast(rank));
}

const Layout = struct {
    board_position: Vec2,
    board_size: Vec2,
    panel_position: Vec2,
    panel_size: Vec2,
    panel_characters: f32,
    /// A phone's: its drawing strip is wider, for a finger.
    is_narrow: bool,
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
            .is_narrow = true,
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
        .is_narrow = false,
    };
    return wide_layout;
}

/// THE STRIPS' WIDTHS IN UNITS OF TIME: the middle, t from 0 to 1, is one unit, so each strip is its share of the
/// board over the middle's share.
const Strips = struct {
    drawing_width: f64,
    noise_width: f64,
};

fn boardStrips(is_narrow: bool) Strips {
    const drawing_share: f64 = if (is_narrow) drawing_strip_share_narrow else drawing_strip_share;
    const middle_share: f64 = 1.0 - drawing_share - noise_strip_share;
    const strips: Strips = .{
        .drawing_width = drawing_share / middle_share,
        .noise_width = noise_strip_share / middle_share,
    };
    return strips;
}

/// A CELL's COLOUR in the board's background: the density as a light fog, its square root against the largest in the
/// tables, so the noise's spread on the right still shows beside the drawing's peaks; or the velocity, warm where
/// v > 0 - where the paths rise to the right, their slope dz/dt the velocity - and cool where they sink, full at
/// `velocity_scale`.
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
            const paths_rise: bool = velocity > 0.0;
            var flow: Color = if (paths_rise) z.colors.amber_400 else z.colors.sky_400;
            const speed_share: f64 = @min(@abs(velocity) / velocity_scale, 1.0);
            flow.a = @round(background_alpha * speed_share);
            return flow;
        },
        // Never drawn: the fall skips its background.
        .none => return .{ .r = 0, .g = 0, .b = 0, .a = 0 },
    }
}

/// ONE STEP ROW OF THE FIELD THE FALL READS, its density and its velocity at every column: the exact answer's for the
/// pairing, the counts', or the network's velocity - over the exact density, as a network learns no density.
fn sourceRow(
    s: *const State,
    row_index: usize,
    out_densities: *[exact.columns]f64,
    out_velocities: *[exact.columns]f64,
) void {
    switch (s.source) {
        .exact => {
            out_densities.* = pairingTables(s).rows[row_index].densities;
            out_velocities.* = pairingTables(s).rows[row_index].velocities;
        },
        .counted => {
            counting.rowDensities(&s.counting_table, row_index, out_densities);
            counting.rowVelocities(&s.counting_table, row_index, out_velocities);
        },
        .network => {
            out_densities.* = pairingTables(s).rows[row_index].densities;
            const grid_row: *const [exact.columns]f32 = s.network_grid[row_index * exact.columns ..][0..exact.columns];
            for (out_velocities, grid_row) |*velocity, grid_velocity| {
                velocity.* = grid_velocity;
            }
        },
    }
}

/// THE BOARD's BACKGROUND (the plan's 4.2): the field the dots read, behind them - a cell for each step row's span of
/// time and each column, coloured by `backgroundColor`; a cell with nothing to show is not drawn. Its rows are read
/// twice, once for the largest density and once to draw, rather than all held at once.
fn drawBackgroundCells(u: ui.Ui, s: *const State, draw_list: *ui.DrawList) void {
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
    // The cells' edges in pixels: a column's cell runs half a spacing above and below its place, cut at the board's
    // ends, a higher place a smaller pixel; step row j's runs from t_(j+1) = t_j - 1/64 on its left to t_j on its
    // right.
    var column_edges: [exact.columns + 1]f32 = undefined;
    for (&column_edges, 0..) |*column_edge, edge_index| {
        const half_spacing_aside: f64 = exact.columnX(0) + exact.column_spacing * (float64(edge_index) - 0.5);
        const edge_x: f64 = clamp(half_spacing_aside, target.lowest_x, target.highest_x);
        const edge_pixel: Vec2 = s.board_plot_state.plotToPixels(.{ 0.0, edge_x });
        column_edge.* = edge_pixel[1];
    }
    var row_edges: [exact.step_rows + 1]f32 = undefined;
    for (&row_edges, 0..) |*row_edge, edge_index| {
        const edge_pixel: Vec2 = s.board_plot_state.plotToPixels(.{ exact.rowTime(edge_index), 0.0 });
        row_edge.* = edge_pixel[0];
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
                .x = row_edges[row_index + 1],
                .y = column_edges[column_index + 1],
                .width = row_edges[row_index] - row_edges[row_index + 1],
                .height = column_edges[column_index] - column_edges[column_index + 1],
            };
            draw_list.addRectFilled(u.drawListAllocator(), cell, color.toWire());
        }
    }
}

/// THE EXACT PATHS (the plan's 4.4): `path_count` iso-quantile lines, each the noise's quantile q carried from t = 1
/// on the right to t = 0 on the left - F_t^-1(q) at every row - the road the exact flow takes a particle of rank q
/// along; sorted, the pairs' own straight lines. Drawn under the particles: at 64 steps they ride the roads; at one
/// jump each takes the chord, leaving its road and meeting it again at the end.
fn drawExactPaths(u: ui.Ui, s: *const State, draw_list: *ui.DrawList) void {
    var path_color: Color = z.colors.slate_200;
    path_color.a = path_alpha;
    const rank_step: f64 = (path_highest_rank - path_lowest_rank) / float64(path_count - 1);
    for (0..path_count) |path_index| {
        const rank: f64 = path_lowest_rank + rank_step * float64(path_index);
        const start_x: f64 = exact.quantileOfRow(&pairingTables(s).rows[0], rank);
        var previous_pixel: Vec2 = s.board_plot_state.plotToPixels(.{ exact.rowTime(0), start_x });
        for (1..exact.time_rows) |row_index| {
            const path_x: f64 = exact.quantileOfRow(&pairingTables(s).rows[row_index], rank);
            const pixel: Vec2 = s.board_plot_state.plotToPixels(.{ exact.rowTime(row_index), path_x });
            draw_list.addLine(u.drawListAllocator(), previous_pixel, pixel, path_color.toWire(), 1.0);
            previous_pixel = pixel;
        }
    }
}

/// THE PAIRS (the plan's 4.2): the newest counted pairs as straight lines from the noise's e on the right, t = 1, to
/// the drawing's x on the left, t = 0, each faint in its start's colour - the lines whose average slope, e - x, is the
/// velocity. They cross one another freely; the flow they average never lets one dot pass another.
fn drawPairs(u: ui.Ui, s: *const State, draw_list: *ui.DrawList) void {
    const shown_count: usize = @min(s.shown_pairs_taken, shown_pair_capacity);
    for (s.shown_noise_xs[0..shown_count], s.shown_data_xs[0..shown_count]) |noise_x, data_x| {
        const is_on_the_board: bool = @abs(noise_x) < target.highest_x;
        if (!is_on_the_board) {
            continue;
        }
        const start: Vec2 = s.board_plot_state.plotToPixels(.{ 1.0, noise_x });
        const end: Vec2 = s.board_plot_state.plotToPixels(.{ 0.0, data_x });
        var color: Color = rankColor(target.normalCumulative(noise_x));
        color.a = pair_alpha;
        draw_list.addLine(u.drawListAllocator(), start, end, color.toWire(), 1.0);
    }
}

/// A RECTANGLE ON THE BOARD, in pixels, from its edges in the board's data: two times, left and right, and two places,
/// low and high.
fn boardRectangle(
    s: *const State,
    left_time: f64,
    right_time: f64,
    low_place: f64,
    high_place: f64,
) z.Rectangle {
    const top_left: Vec2 = s.board_plot_state.plotToPixels(.{ left_time, high_place });
    const bottom_right: Vec2 = s.board_plot_state.plotToPixels(.{ right_time, low_place });
    const rectangle: z.Rectangle = .{
        .x = top_left[0],
        .y = top_left[1],
        .width = bottom_right[0] - top_left[0],
        .height = bottom_right[1] - top_left[1],
    };
    return rectangle;
}

/// THE POINTER ON THE BOARD (the plan's section 8): a press takes the role of the place it starts in and keeps it to
/// its release. Started in the drawing's strip, left of t = 0, it draws - zimrnum_fit's stroke: the drawing takes the
/// straight line from where the pointer was to where it is, the pointer's height on the board the place and its reach
/// left of t = 0 the density, the strip's whole width the tallest height. Started anywhere else it does nothing yet:
/// R3a's probe will take it. Called right after the board's plot, whose hit target is then the last item.
fn drawWithThePointer(u: ui.Ui, s: *State, drawing_width: f64) void {
    const board_is_held: bool = u.isItemActive();
    const press_starts: bool = u.isItemActivated();
    const pointer: [2]f64 = s.board_plot_state.getPlotMousePos();
    const pointer_time: f64 = pointer[0];
    const pen_point: target.PenPoint = .{
        .x = pointer[1],
        .height = -pointer_time / drawing_width * target.largest_height,
    };
    if (press_starts) {
        s.press_draws = pointer_time < 0.0;
        if (s.press_draws) {
            s.drawing.paintSegment(pen_point, pen_point);
        }
    } else if (board_is_held and s.press_draws) {
        s.drawing.paintSegment(s.stroke_last, pen_point);
    }
    s.stroke_last = pen_point;
}

/// THE LANDINGS' BARS in the drawing's strip, beside its curve: each bin's share of the landings as a density, scaled
/// by the drawing's own area - so a fall that lands as drawn fills the curve - reaching left from t = 0 as the curve
/// does, in the colour of its landings' mean rank. A bar longer than the strip is cut at its edge.
fn drawLandingBars(
    u: ui.Ui,
    s: *const State,
    drawing_width: f64,
    draw_list: *ui.DrawList,
) void {
    var landed_total: u32 = 0;
    for (s.readout.bin_counts) |landed_in_bin| {
        landed_total += landed_in_bin;
    }
    const has_landings: bool = landed_total > 0;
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
        const bin_low: f64 = target.lowest_x + falling.bin_width * float64(bin_index);
        const landed_share: f64 = float64(landed_in_bin) / float64(landed_total);
        const bar_density: f64 = @min(drawing_area * landed_share / falling.bin_width, target.largest_height);
        const bar_reach: f64 = bar_density / target.largest_height * drawing_width;
        const bar: z.Rectangle = boardRectangle(s, -bar_reach, 0.0, bin_low, bin_low + falling.bin_width);
        var color: Color = rankColor(rank_sum / float64(landed_in_bin));
        color.a = bar_alpha;
        draw_list.addRectFilled(u.drawListAllocator(), bar, color.toWire());
    }
}

/// THE NOISE's STRIP, right of t = 1: N(0, 1) growing rightward, a bar a bin, each in its rank's colour - where the
/// dots of each colour start. Its peak fills `noise_strip_fill` of the strip; a bar under a pixel wide, far in the
/// tails, is left out rather than drawn as a hairline along t = 1.
fn drawNoiseStrip(
    u: ui.Ui,
    s: *const State,
    noise_width: f64,
    draw_list: *ui.DrawList,
) void {
    const peak_density: f64 = target.normalDensity(0.0);
    for (0..falling.bin_count) |bin_index| {
        const bin_low: f64 = target.lowest_x + falling.bin_width * float64(bin_index);
        const bin_middle: f64 = bin_low + 0.5 * falling.bin_width;
        const density_share: f64 = target.normalDensity(bin_middle) / peak_density;
        const bar_reach: f64 = noise_strip_fill * noise_width * density_share;
        const bar: z.Rectangle = boardRectangle(s, 1.0, 1.0 + bar_reach, bin_low, bin_low + falling.bin_width);
        const is_visible: bool = bar.width >= 1.0;
        if (!is_visible) {
            continue;
        }
        var color: Color = rankColor(target.normalCumulative(bin_middle));
        color.a = bar_alpha;
        draw_list.addRectFilled(u.drawListAllocator(), bar, color.toWire());
    }
}

/// THE BOARD's PLOT (the plan's section 8): the papers' picture - time across, the drawing's t = 0 on the left and the
/// noise's t = 1 on the right, the place z up, so that a path's slope is its velocity. Left of t = 0 the drawing's
/// strip: its curve, drawn by a press there (`drawWithThePointer`), and the landings' bars, both reaching leftward;
/// right of t = 1 the noise's strip. Between them, behind the dots, the field's density or velocity, the exact paths
/// and the pairs, as the panel's "Behind the dots" asks; each dot in its rank's colour, travelling from the noise on
/// the right to the drawing on the left - all drawn into the window's draw list over the plot.
fn drawBoardPlot(
    u: ui.Ui,
    s: *State,
    size: Vec2,
    is_narrow: bool,
    now_seconds: f64,
) void {
    const strips: Strips = boardStrips(is_narrow);
    s.board_plot_state.x = .{ .min = -strips.drawing_width, .max = 1.0 + strips.noise_width };
    for (&s.strip_xs, s.drawing.heights) |*strip_x, height| {
        strip_x.* = -height / target.largest_height * strips.drawing_width;
    }
    const drawing_series = [_]plot_ui.Series{
        .{ .xs = &s.strip_xs, .ys = &s.sample_xs, .spec = .{ .color = drawing_color, .thickness = 3.0 } },
    };
    const strip_name_place: f64 = target.lowest_x + strip_name_lift;
    const strip_names = [_]plot_ui.Overlay{
        .{ .text = "your drawing", .x = -0.5 * strips.drawing_width, .y = strip_name_place },
        .{ .text = "the noise", .x = 1.0 + 0.5 * strips.noise_width, .y = strip_name_place },
    };
    plot_ui.show(u, &s.board_plot_state, size, &drawing_series, .{
        .interactive = false,
        .x_label = if (is_narrow) time_label_narrow else time_label,
        .y_label = "z",
        .x_tick_values = &time_tick_values,
        .x_tick_labels = &time_tick_labels,
        .overlays = &strip_names,
    });
    drawWithThePointer(u, s, strips.drawing_width);
    const draw_list: *ui.DrawList = u.getDrawList() orelse return;
    drawLandingBars(u, s, strips.drawing_width, draw_list);
    drawNoiseStrip(u, s, strips.noise_width, draw_list);
    if (!s.fall_has_started) {
        return;
    }
    const shows_background: bool = s.background != .none;
    if (shows_background) {
        drawBackgroundCells(u, s, draw_list);
    }
    if (s.shows_exact_paths) {
        drawExactPaths(u, s, draw_list);
    }
    if (s.shows_pairs) {
        drawPairs(u, s, draw_list);
    }
    for (&s.fall.particles) |*particle| {
        if (particle.boardPoint(s.field.step_count, now_seconds)) |board_point| {
            const pixel: Vec2 = s.board_plot_state.plotToPixels(.{ board_point.time, board_point.x });
            const color: Color = rankColor(particle.rank);
            draw_list.addCircleFilled(u.drawListAllocator(), pixel, particle_radius, color.toWire(), 6);
        }
    }
}

/// THE BOARD: its one plot (`drawBoardPlot`), filling its window.
fn drawBoard(u: ui.Ui, s: *State, layout: Layout, now_seconds: f64) void {
    u.setNextWindowPos(layout.board_position, .{});
    u.setNextWindowSize(layout.board_size, .{});
    const board_flags: ui.WindowFlags = .{ .no_title_bar = true, .no_move = true, .no_resize = true };
    const window: ui.WindowHandle = u.window("the board", .{ .flags = board_flags }) orelse return;
    defer window.close();
    // A short window leaves the plot no height rather than a negative one.
    const available: Vec2 = u.getContentRegionAvail();
    const plot_size: Vec2 = .{ available[0], @max(0.0, available[1]) };
    drawBoardPlot(u, s, plot_size, layout.is_narrow, now_seconds);
}

/// THE MAP's PLOT (the plan's 4.2), under the panel's readouts: each landing in the ring at (e, x), a dot in its
/// rank's colour, and the exact transport map T as a line over the dots - a fall that carries each noise where T says
/// puts every dot on the line. Square, as wide as the panel when the panel has the height.
fn drawMap(u: ui.Ui, s: *State) void {
    const available: Vec2 = u.getContentRegionAvail();
    const shorter_side: f32 = @min(available[0], available[1]);
    // A panel already full leaves the map no room rather than a negative one.
    const side: f32 = @max(0.0, shorter_side);
    plot_ui.show(u, &s.map_plot_state, .{ side, side }, &.{}, .{
        .interactive = false,
        .x_label = "e, the noise",
        .y_label = "x, the landing",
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

/// HOW THE DOTS CROSS - the sampler (the plan's 4.10): K steps from a list of the powers of two - a slider would show
/// the power, not K, as `SliderOpts.fmt` is not honoured, and seven radio buttons would not fit across the panel -
/// each along the velocity or the average velocity, with a line saying which. Only a wish: `runTheFall` takes it up
/// on the next frame.
fn drawSampler(u: ui.Ui, s: *State) void {
    u.separatorText("How the dots cross");
    var steps_index: i32 = @backingInt(s.wanted_steps);
    if (u.combo("steps", &steps_index, &step_labels, .{})) {
        s.wanted_steps = @fromBackingInt(@intCast(steps_index));
    }
    u.setItemTooltip("how many steps each dot takes from t = 1 to t = 0", .{});
    var along_choice: i32 = @backingInt(s.wanted_along);
    _ = u.radioButton("Euler", &along_choice, @backingInt(falling.Along.velocity));
    u.setItemTooltip("each step follows the velocity at the step's start: few steps cut the corners", .{});
    u.sameLine(.{});
    // Counting keeps no average velocity: jumps are the exact field's alone.
    const jumps_are_offered: bool = s.wanted_source == .exact;
    u.beginDisabled(!jumps_are_offered);
    _ = u.radioButton("jumps", &along_choice, @backingInt(falling.Along.average_velocity));
    u.endDisabled();
    u.setItemTooltip("each step goes straight to where the exact path is at the step's end: the average velocity " ++
        "over the step, what mean flows learn", .{});
    if (!jumps_are_offered) {
        along_choice = @backingInt(falling.Along.velocity);
    }
    s.wanted_along = @fromBackingInt(@intCast(along_choice));
    const along_hint: []const u8 = if (!jumps_are_offered)
        "Euler only: jumps need the exact field"
    else switch (s.wanted_along) {
        .velocity => "each step: the velocity at its start",
        .average_velocity => "each step lands on the true path",
    };
    u.textDisabled("{s}", .{along_hint});
}

/// THE NETWORK's STATE, a dim line under its choice: its kernels being made, no GPU, how far it has learned - its steps
/// and its last loss - or the error that stopped it.
fn drawNetworkStatus(u: ui.Ui, s: *State) void {
    if (s.network_failure) |failure_name| {
        u.textColored(z.colors.red_400, "  the network stopped: {s}", .{failure_name});
        return;
    }
    const pipe: *network.Pipe = if (s.gpu_pipe) |*made| made else {
        u.textDisabled("  no GPU here: no network", .{});
        return;
    };
    const progress: network.Pipe.PipelineProgress = pipe.pipelineProgress();
    const is_preparing: bool = !progress.isComplete();
    if (is_preparing) {
        u.textDisabled("  preparing the GPU's kernels {d}/{d}", .{ progress.ready, progress.total });
        return;
    }
    u.textDisabled("  step {d}, loss {d:.3}", .{ s.network_steps, s.network_loss });
}

/// THE VELOCITY FIELD's SOURCE (the plan's 4.10): worked out exactly, counted from pairs, or learned by the network -
/// offered once its field is whole - the pairs made at random or sorted - either change starts the fall afresh - and,
/// while counted or learned, how far the field is from the exact one; while counted, a button to empty the counts.
fn drawFieldSource(u: ui.Ui, s: *State) void {
    u.separatorText("Velocity field");
    var source_choice: i32 = @backingInt(s.wanted_source);
    _ = u.radioButton("exact (worked out)", &source_choice, @backingInt(FieldSource.exact));
    u.setItemTooltip("the average slope E[e - x | z_t = z] of the pairs' lines, worked out in closed form", .{});
    _ = u.radioButton("counted (from pairs)", &source_choice, @backingInt(FieldSource.counted));
    u.setItemTooltip("2,048 random pairs a frame splatted into a 64 x 256 grid, each cell the mean slope of the " ++
        "lines through it: flow matching with one number per cell instead of a network", .{});
    // Before every chunk of the grid has come back, part of the network's field is zeros.
    const network_is_offered: bool = networkFieldIsWhole(s);
    u.beginDisabled(!network_is_offered);
    _ = u.radioButton("network (learned)", &source_choice, @backingInt(FieldSource.network));
    u.endDisabled();
    u.setItemTooltip("an MLP u(x, t) trained on the GPU by flow matching: the same random pairs, the squared error " ++
        "to their slopes - its field read back over the grid as it learns", .{});
    drawNetworkStatus(u, s);
    s.wanted_source = @fromBackingInt(source_choice);
    var pairing_choice: i32 = @backingInt(s.wanted_pairing);
    _ = u.radioButton("pairs at random", &pairing_choice, @backingInt(Pairing.independent));
    u.setItemTooltip("each start e joined to any point x of your drawing: flow matching as it is trained", .{});
    u.sameLine(.{});
    _ = u.radioButton("sorted", &pairing_choice, @backingInt(Pairing.sorted));
    u.setItemTooltip("each start joined to its own landing T(e) - minibatch optimal transport, in one dimension a " ++
        "sort: the lines never cross, so they are the paths - straight, and one Euler step lands right", .{});
    s.wanted_pairing = @fromBackingInt(pairing_choice);
    const is_learned: bool = s.source != .exact;
    if (is_learned) {
        const learned_name: []const u8 = if (s.source == .counted) "counted" else "network";
        u.text("  {s} vs exact: {d:.4}", .{ learned_name, s.field_gap });
        u.setItemTooltip("the RMS distance between this velocity and the exact one, weighted by where the dots " ++
            "are: it falls as the field learns", .{});
    }
    const is_counted: bool = s.source == .counted;
    if (is_counted) {
        if (u.button("Clear the counts", .{})) {
            s.counting_table.clear();
        }
        u.setItemTooltip("empty the grid: the dots fall straight down until it fills again", .{});
    }
}

/// THE FLOW MATCHING LOSS's FLOOR for the pairing the network trains on (the plan's 1.7): pairs at random, the exact
/// tables' - once every row is worked out; null before - and sorted pairs, 0: their lines never cross, so one line
/// passes through each point and nothing is averaged.
fn networkLossFloor(s: *const State) ?f64 {
    switch (s.pairing) {
        .sorted => return 0.0,
        .independent => {
            const every_row_is_fresh: bool = s.tables.freshRowCount(s.mixture.version) == exact.time_rows;
            if (!every_row_is_fresh) {
                return null;
            }
            return s.tables.lossFloor(s.mixture);
        },
    }
}

/// THE LOSS OVER THE SECONDS, on a log scale - a point per kept batch (`recordLoss`) - and the floor across it: what
/// learning removes is the loss's excess over the floor. Sorted pairs' floor, 0, is off a log scale: no line then.
fn drawLossChart(u: ui.Ui, s: *State) void {
    const has_a_line: bool = s.loss_count >= 2;
    if (!has_a_line) {
        return;
    }
    const loss_floor: f64 = networkLossFloor(s) orelse 0.0;
    const floor_is_drawn: bool = loss_floor > 0.0;
    s.floor_line_xs = .{ s.loss_seconds[0], s.loss_seconds[s.loss_count - 1] };
    s.floor_line_ys = @splat(if (floor_is_drawn) loss_floor else nan(f64));
    const loss_series = [_]plot_ui.Series{
        .{
            .xs = s.loss_seconds[0..s.loss_count],
            .ys = s.loss_values[0..s.loss_count],
            .spec = .{ .color = network_color, .thickness = 2.0 },
            .label = "loss",
        },
        .{
            .xs = &s.floor_line_xs,
            .ys = &s.floor_line_ys,
            .spec = .{ .color = z.colors.slate_400, .thickness = 1.0 },
            .label = "floor",
        },
    };
    const available: Vec2 = u.getContentRegionAvail();
    // An untitled plot's hit target has one id, which the board's plots have: this one is pushed apart.
    u.pushId("loss chart");
    defer u.popId();
    plot_ui.show(u, &s.loss_plot_state, .{ available[0], loss_chart_height }, &loss_series, .{
        .interactive = false,
        .auto_fit = true,
        .y_log = true,
        .x_label = "seconds",
        .y_label = "loss",
    });
}

/// THE NETWORK's READOUT: its loss against the floor, its steps a second and a batch's, and the loss chart.
fn drawNetworkReadout(u: ui.Ui, s: *State) void {
    const has_trained: bool = s.network_steps > 0;
    if (!has_trained) {
        return;
    }
    if (networkLossFloor(s)) |loss_floor| {
        u.text("loss {d:.3}, its floor {d:.3}", .{ s.network_loss, loss_floor });
    } else {
        u.text("loss {d:.3}, its floor: working it out", .{s.network_loss});
    }
    u.setItemTooltip("the floor: the pairs' slopes scatter around their average, so no field's squared error gets " ++
        "under it - sorted pairs never cross, and theirs is 0. What learning removes is the excess over it: the " ++
        "field's error, squared", .{});
    u.textDisabled("  {d:.0} steps a second, {d} a batch", .{ s.steps_per_second, s.steps_per_batch });
    drawLossChart(u, s);
}

/// THE NETWORK's SECTION (the plan's 4.10): train or pause, start afresh; its shape, activation and optimiser - a
/// change of any makes a fresh network, if the kit can hold its shape - its rate and SGD's momentum, which the next
/// batch takes up; then its readout.
fn drawNetworkSection(u: ui.Ui, s: *State) void {
    const is_open: bool = u.collapsingHeader("The network", &s.shows_network);
    if (!is_open) {
        return;
    }
    const pause_label: []const u8 = if (s.network_paused) "Train" else "Pause";
    if (u.button(pause_label, .{})) {
        s.network_paused = !s.network_paused;
    }
    u.sameLine(.{});
    if (u.button("Start afresh", .{})) {
        s.network_fresh_start_due = true;
    }
    u.setItemTooltip("new random weights: watch the field learn again from nothing", .{});
    var wanted: network.Settings = s.network_settings;
    const layers_range: ui.SliderOpts = .{ .min = 1.0, .max = float(network.most_hidden_layers) };
    const layers_moved: bool = u.slider("hidden layers", &wanted.hidden_layer_count, layers_range);
    const width_range: ui.SliderOpts = .{ .min = float(narrowest_layer), .max = float(widest_layer) };
    const width_moved: bool = u.slider("width", &wanted.hidden_width, width_range);
    var activation_index: i32 = @intCast(@backingInt(wanted.activation));
    const activation_moved: bool = u.combo("activation", &activation_index, &activation_names, .{});
    wanted.activation = @fromBackingInt(@intCast(activation_index));
    var optimizer_index: i32 = @intCast(@backingInt(wanted.optimizer));
    const optimizer_moved: bool = u.combo("optimiser", &optimizer_index, &optimizer_names, .{});
    wanted.optimizer = @fromBackingInt(@intCast(optimizer_index));
    const network_is_other: bool = layers_moved or width_moved or activation_moved or optimizer_moved;
    if (network_is_other) {
        takeNetworkSettings(s, wanted);
    }
    if (s.shape_notice) |notice| {
        u.textColored(z.colors.red_400, "the kit refused that shape: {s}", .{notice});
    }
    const rate_range: ui.SliderOpts = .{ .min = smallest_rate_exponent, .max = largest_rate_exponent };
    const rate_moved: bool = u.slider("log10 of the rate", &s.rate_exponent, rate_range);
    if (rate_moved) {
        s.network_settings.rate = exp10(s.rate_exponent);
    }
    u.textDisabled("  rate {d:.5}", .{s.network_settings.rate});
    const is_sgd: bool = s.network_settings.optimizer == .sgd;
    u.beginDisabled(!is_sgd);
    _ = u.slider("momentum", &s.network_settings.momentum, .{ .min = 0.0, .max = 0.99 });
    u.endDisabled();
    drawNetworkReadout(u, s);
}

/// BEHIND THE DOTS (the plan's 4.10): the field's density, its velocity - with which colour carries which way - or
/// nothing; the exact paths, or not; the pairs, or not.
fn drawShow(u: ui.Ui, s: *State) void {
    u.separatorText("Behind the dots");
    var background_choice: i32 = @backingInt(s.background);
    _ = u.radioButton("density", &background_choice, @backingInt(Background.density));
    u.setItemTooltip("p_t: where the dots should be at each time", .{});
    u.sameLine(.{});
    _ = u.radioButton("velocity", &background_choice, @backingInt(Background.velocity));
    u.setItemTooltip("v = dz/dt: which way, and how fast, the field carries a dot - a path's slope", .{});
    u.sameLine(.{});
    _ = u.radioButton("none", &background_choice, @backingInt(Background.none));
    s.background = @fromBackingInt(background_choice);
    const shows_velocity: bool = s.background == .velocity;
    if (shows_velocity) {
        u.textColored(z.colors.amber_400, "  v > 0: paths rise", .{});
        u.sameLine(.{});
        u.textColored(z.colors.sky_400, "v < 0: paths sink", .{});
    }
    _ = u.checkbox("exact paths", &s.shows_exact_paths);
    u.setItemTooltip("the road the exact flow takes the dots of 21 ranks along: a dot never changes rank", .{});
    u.sameLine(.{});
    _ = u.checkbox("the pairs", &s.shows_pairs);
    u.setItemTooltip("some of the newest random pairs, e from the noise to x from your drawing, as straight " ++
        "lines: the velocity is their average slope. They cross; the flow they average never does", .{});
}

/// WHAT YOU SEE (for a learner): what the board shows and what to try first, at the top of the panel - open until
/// closed.
fn drawGuide(u: ui.Ui, s: *State) void {
    const is_open: bool = u.collapsingHeader("What you see", &s.shows_guide);
    if (!is_open) {
        return;
    }
    u.textWrapped("{s}", .{guide_the_fall});
    u.textWrapped("{s}", .{guide_the_colours});
    u.textWrapped("{s}", .{guide_flow_matching});
    u.textWrapped("{s}", .{guide_what_to_try});
}

/// YOUR DRAWING: the presets - or drag in its strip - and a word when the drawing has been wiped to nothing.
fn drawDrawingChoices(u: ui.Ui, s: *State) void {
    u.separatorText("Your drawing");
    if (u.button("Two bumps", .{})) {
        s.drawing.drawTwoBumps();
    }
    u.setItemTooltip("two bumps holding 30% and 70% of the mass, an empty gap between them", .{});
    u.sameLine(.{});
    if (u.button("N(0, 1)", .{})) {
        s.drawing.drawGaussian();
    }
    u.setItemTooltip("the noise itself: nothing needs to move, yet the cloud narrows and widens on the way across - " ++
        "the pairs join each start to any end, not to itself. Sort the pairs, and nothing moves", .{});
    u.textDisabled("or drag in its strip, left of the board, to draw", .{});
    if (s.drawing_is_empty) {
        u.textColored(z.colors.amber_400, "nothing drawn: the last drawing stays", .{});
    }
}

/// HOW WELL THE DOTS LANDED (the plan's 4.7): W1 beside what true samples score, and the rank gap to the optimal map -
/// once the ring holds `landing_capacity` landings: fewer would read W1 high against a floor measured on that many.
fn drawReadouts(u: ui.Ui, s: *const State) void {
    u.separatorText("How well they landed");
    if (!s.fall_has_started) {
        u.textDisabled("the dots fall once the field is ready", .{});
        return;
    }
    const landed_count: usize = s.fall.landings.count;
    const ring_is_full: bool = landed_count >= falling.landing_capacity;
    if (!ring_is_full) {
        u.textDisabled("landing: {d} of {d}", .{ landed_count, falling.landing_capacity });
        return;
    }
    u.text("distance to your drawing (W1): {d:.4}", .{s.readout.distance_to_drawing});
    u.setItemTooltip("how far, on average, the last 4,096 landings would have to move to match your drawing " ++
        "exactly", .{});
    const floor_is_measured: bool = s.floor_count >= 2 and s.floor_version == s.mixture.version;
    if (floor_is_measured) {
        const set_count: f64 = float64(s.floor_count);
        const floor_mean: f64 = s.floor_sum / set_count;
        // A difference of two near sums can round below zero.
        const floor_variance: f64 = @max(0.0, s.floor_square_sum / set_count - floor_mean * floor_mean);
        u.text("  true samples score: {d:.4} +- {d:.4}", .{ floor_mean, sqrt(floor_variance) });
    } else {
        u.textDisabled("  true samples score: measuring", .{});
    }
    u.setItemTooltip("what 4,096 true samples of your drawing score, and how much one set of them wanders: a " ++
        "perfect field reads about this, never zero", .{});
    u.text("off the optimal map: {d:.4}", .{s.readout.map_rank_gap});
    u.setItemTooltip("how far each landing's rank in your drawing is from its start's rank in the noise (RMS): 0 " ++
        "when every dot keeps its place - the optimal transport map", .{});
}

/// THE PAGE's WORKINGS, dim: how much of the exact field is worked out for this drawing, and the frames' time.
fn drawWorkings(u: ui.Ui, s: *const State) void {
    u.separatorText("Workings");
    const fresh_rows: usize = s.tables.freshRowCount(s.mixture.version);
    u.textDisabled("exact field: {d} of {d} time rows", .{ fresh_rows, exact.time_rows });
    u.setItemTooltip("after a stroke the exact field catches up a few time rows a frame", .{});
    const frames_are_smooth: bool = s.worst_frame_ms < dropped_frame_ms;
    const frames_tint: Color = if (frames_are_smooth) z.colors.emerald_400 else z.colors.red_400;
    u.textColored(frames_tint, "frames {d:.1} ms, worst {d:.0} ms", .{ s.average_frame_ms, s.worst_frame_ms });
    u.setItemTooltip("a frame past 21 ms is a dropped frame at 60 Hz; the worst since the dots last restarted", .{});
}

/// THE PANEL, in the order a learner meets things: what you see, your drawing, how the field is made, the network that
/// learns it, how the dots cross, what is behind them, how well they landed, the workings, and the map last - it
/// takes the height left.
fn drawPanel(u: ui.Ui, s: *State, layout: Layout) void {
    u.setNextWindowPos(layout.panel_position, .{});
    u.setNextWindowSize(layout.panel_size, .{});
    const panel_flags: ui.WindowFlags = .{ .no_move = true, .no_resize = true };
    const panel_title: []const u8 = "Flow matching: noise into your drawing";
    const window: ui.WindowHandle = u.window(panel_title, .{ .flags = panel_flags }) orelse return;
    defer window.close();
    drawGuide(u, s);
    drawDrawingChoices(u, s);
    drawFieldSource(u, s);
    drawNetworkSection(u, s);
    drawSampler(u, s);
    drawShow(u, s);
    drawReadouts(u, s);
    drawWorkings(u, s);
    u.separatorText("Noise e vs landing x");
    u.textDisabled("line: the optimal transport map", .{});
    drawMap(u, s);
}

fn update(f: *z.Frame, s: *State) void {
    measureFrame(s, f.time.delta_time);
    const now_seconds: f64 = z.wgpu.nowMs() / 1000.0;
    const rows_have_changed: bool = keepExactFresh(s);
    const sorted_rows_have_changed: bool = keepSortedFresh(s);
    countPairs(s, f.time.delta_time);
    trainTheNetwork(s);
    runTheFall(s, rows_have_changed or sorted_rows_have_changed, now_seconds);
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
