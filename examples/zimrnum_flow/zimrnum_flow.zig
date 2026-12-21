//! zimrnum_flow - FLOW MATCHING, SEEN IN ONE DIMENSION (`src/notes/zimrnum_flow_plan.md`).
//!
//! The papers' picture (the plan's section 8): time across, the place z up, so that a path's slope is its velocity.
//!   - dots start on the right, t = 1, as draws of the noise N(0, 1), and travel left to t = 0 through a velocity
//!     field - the papers' convention (exact.zig's header), the network's own behind network.zig's door;
//!   - they land in bars beside the density you draw, in a strip left of t = 0 - the field is right when the bars
//!     fill it - and a press in that strip draws;
//!   - a dot's colour is where it started, and the colours land in order: the optimal transport map;
//!   - the field is worked out exactly, counted from noise-to-data pairs - flow matching with a table for a network -
//!     or learned by a network from the same pairs, on the CPU or the GPU; and crossed in 1 to 64 Euler steps, or exact
//!     jumps.
//! The files: `target.zig` the drawing and its mixture; `exact.zig` the exact field; `counting.zig` the counted one;
//! `network.zig` the network's trainer; `kernels.zig` its job on the CPU; `particles.zig` the dots, the sampler and the
//! readouts; this file the page. The exact field is kept up with the drawing a few rows a frame, within a budget, so a
//! frame never waits for the whole grid; the network trains in jobs or batches the frame never waits for.

const std = @import("std");
const z = @import("zimr");
const zm = @import("zm");
const common = @import("example_common");
const choices = @import("choices.zig");
const counting = @import("counting.zig");
const exact = @import("exact.zig");
const kernels = @import("kernels.zig");
const particles = @import("particles.zig");
const network = @import("network.zig");
const target = @import("target.zig");
const tour = @import("tour.zig");

/// A wasm safety trap is a bare `RuntimeError: unreachable` without this - no message, no line (claude.md).
pub const panic = std.debug.FullPanic(common.reportPanic);

const Allocator = std.mem.Allocator;
const Random = std.Random;
const Color = zm.Color;
const Vec2 = zm.Vec2;
const assertf = zm.assertf;
const clamp = zm.clamp;
const exp = zm.exp;
const exp10 = zm.exp10;
const _f32 = zm._f32;
const _f64 = zm._f64;
const _u32 = zm._u32;
const isNan = zm.isNan;
const lerp = zm.lerp;
const maxInt = zm.maxInt;
const log10 = zm.log10;
const nan = zm.nan;
const sqrt = zm.sqrt;
const asBytes = std.mem.asBytes;
const sliceAsBytes = std.mem.sliceAsBytes;
const indexOfScalar = std.mem.indexOfScalar;
const jobs = z.jobs;
const kit_mlp = z.kit_mlp;
const plot_ui = z.plot_ui;
const ui = z.ui;

const atkinson_mono_ttf = @embedFile("atkinson_mono_ttf");

/// The panel's choices, read by its tour as well (`choices.zig`).
const Background = choices.Background;
const FieldSource = choices.FieldSource;
const Pairing = choices.Pairing;
const background_names = choices.background_names;
const probe_earliest_time: f64 = choices.probe_earliest_time;
const chord_end_steps: f64 = choices.chord_end_steps;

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
/// A PHONE's BOARD: this share of the page's height, the panel under it the rest - half, so that a section of the
/// panel stays within a few heights of its window (U10; 0.55 until then).
const narrow_board_share: f32 = 0.5;
/// The board's time axis: ticks between the strips alone, and a label with the drawing's hint - shorter on a phone,
/// where the long one is cut at both ends.
const time_tick_values = [_]f64{ 0.0, 0.25, 0.5, 0.75, 1.0 };
const time_tick_labels = [_][]const u8{ "0", "1/4", "1/2", "3/4", "1" };
const time_label: []const u8 = "time t - drag in your drawing's strip to draw; its bars: where the dots landed";
const time_label_narrow: []const u8 = "time t - drag in the left strip to draw";
/// THE PROBE (the plan's section 8, R3a): where it starts - on the noise, the explainer's opening picture - how many of
/// the pairs through it are drawn, and its colours: the path white, the tangent - the velocity, where one Euler step
/// lands - green, the chord - the average velocity to t = 0, where one jump lands - pink, the pairs violet, faint. The
/// earliest time it is dragged to is the panel's (`choices.probe_earliest_time`). The path is thick, over a wider dark
/// edge, so that it reads apart from the faint exact paths it runs beside and crosses (Simon, Dec 20) - as the
/// triangle's contours do over its colours.
const probe_start_time: f64 = 1.0;
const probe_start_place: f64 = 0.5;
const probe_pair_count: usize = 13;
const probe_path_color: Color = z.colors.white;
const probe_path_thickness: f32 = 4.0;
const probe_path_edge_thickness: f32 = 7.0;
const probe_path_edge_color: Color = .{ .r = 15, .g = 23, .b = 42, .a = 190 };
const tangent_color: Color = z.colors.emerald_400;
const chord_color: Color = z.colors.pink_400;
const probe_pair_alpha: u8 = 170;
const probe_pair_thickness: f32 = 1.5;
const probe_line_thickness: f32 = 2.5;
const probe_marker_radius: f32 = 5.0;
/// Where one jump and one Euler step land together, the jump's marker rings the step's.
const jump_marker_radius: f32 = 7.0;
/// THE CHORD's END (the plan's 9.5, P1): a press this near its handle, in pixels, drags it; it snaps to the board's
/// 64ths (`choices.chord_end_steps`). The chord prolonged to t = 0 is drawn in this many dashes, its foot a diamond
/// this wide (P1b); the derivative's legs (P4) this long in time; the identity's third term - (t - r) du/dt, the
/// JVP's - in plum, the explainer's colour for it.
const chord_grab_radius: f32 = 16.0;
const foot_dash_count: usize = 12;
const foot_marker_radius: f32 = 6.0;
const leg_length: f64 = 0.08;
const jvp_color: Color = .{ .r = 207, .g = 108, .b = 196, .a = 255 };
/// THE STRIP (the plan's 9.5, P2 and P3): under the board, this share of its height, a gap above it; the area under v
/// cut in this many slices; the sliver's dt, larger than life; the shading's alphas; the share of its height left free
/// above and below the values.
const strip_share: f32 = 0.2;
const strip_gap: f32 = 6.0;
const strip_slice_count: usize = 128;
const sliver_time: f64 = 1.0 / 32.0;
const area_alpha: u8 = 70;
const rectangle_alpha: u8 = 45;
const sliver_alpha: u8 = 220;
const strip_headroom: f64 = 0.12;
/// THE TWO WIRES' PLOT (the plan's 9.5, P5): its height, its two rows - iMF's errors and MeanFlow's - and their names.
const wires_plot_height: f32 = 76.0;
const wire_rows = [_]f64{ 0.0, 1.0 };
const wire_row_names = [_][]const u8{ "iMF", "MF" };
/// The identity's top strip, (t - r) du, is du tall - a pixel or two at dt = 1/32 - so it is drawn at least this many
/// pixels tall, larger than life as the sliver is, and said so.
const least_top_strip_pixels: f32 = 4.0;
/// K's choices as the panel lists them, in the order of `particles.Steps`: the list's index is the enum's.
const step_labels = [_][]const u8{ "1", "2", "4", "8", "16", "32", "64" };
const particle_radius: f32 = 2.0;
/// THE BOARD's BACKGROUND: its strongest cell's alpha - the particles stay brighter than anything behind them - and the
/// speed that colours a velocity cell fully, half the board's height a unit of time.
const background_alpha: f64 = 120.0;
const velocity_scale: f64 = 4.0;
/// THE CHORD's BACKGROUNDS (the plan's 9.6): the stretch is full at this many times stretched (or squeezed), plum
/// stretched as the explainer's Figure 7, teal squeezed. Where it lands is coloured alike everywhere: the dots cover
/// the mass, and the colours of the paths' bands show around them.
const stretch_full_scale: f64 = 30.0;
const squeeze_color: Color = .{ .r = 45, .g = 212, .b = 191, .a = 255 };
/// THE NETWORK's ERROR BACKGROUND (the plan's 9.6): |u_network - u_exact| in rose, full at this many units of
/// velocity, and dimmed where the dots are not - by the square root of p_t against its largest.
const network_error_scale: f64 = 1.0;
const network_error_color: Color = z.colors.rose_400;
/// No chord end yet: a chord line not read, or no batch sent.
const no_chord_end_row: u32 = maxInt(u32);
/// THE EXACT PATHS: this many iso-quantile lines, their ranks evenly spread from the lowest to the highest.
const path_count: usize = 21;
const path_lowest_rank: f64 = 0.025;
const path_highest_rank: f64 = 0.975;
const path_alpha: u8 = 150;
/// THE SAMPLER's PATHS (R3b): from the exact paths' ranks, thin, in the ranks' colours, under the dots.
const sampler_path_alpha: u8 = 200;
const sampler_path_thickness: f32 = 1.5;
/// THE RESULT AREA (the plan's 9.9, D26): the map's square takes this share of the panel's width, the numbers the
/// rest; a heading's line and the window's padding add this much height; under them the cumulative gap's plot
/// (U2), with a line naming it.
const map_share: f32 = 0.45;
const results_extra_height: f32 = 56.0;
const gap_plot_height: f32 = 64.0;
const gap_label_height: f32 = 24.0;
const cumulative_gap_color: Color = z.colors.amber_400;
/// The gap between the map and its column of numbers.
const results_gap: f32 = 10.0;
/// The bars let the drawing's curve show through them.
const bar_alpha: u8 = 150;
/// The frames' average follows each new frame by this share; a gap past `dropped_frame_ms` is a dropped frame at 60 Hz
/// (the plan's G1: no frame past 21 ms).
const frame_average_rate: f32 = 0.05;
const dropped_frame_ms: f32 = 21.0;
/// THE GPU's KERNELS (the plan's 4.8, 4.9 and 1.12): zimrnum_fit's dense path, loss and both optimisers, the pairs'
/// kernel, a mean flow's - the robot's three and the dense layers' tangent - and a landing network's - the column copy
/// and the three conversions - this page's entries in build.zig, each translated for the device: WGSL in a browser,
/// the kernel file's SPIR-V natively.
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
    "mean_flow_boundary",
    "mean_flow_tangent_rows",
    "mean_flow_gradient",
    "act_tangent",
    "copy_columns",
    "landing_to_velocity",
    "landing_tangent_to_velocity",
    "landing_gradient",
};
const gpu_kernels: [gpu_kernel_names.len]network.Pipe.KernelWgsl = kernel_table: {
    var table: [gpu_kernel_names.len]network.Pipe.KernelWgsl = undefined;
    for (gpu_kernel_names, 0..) |name, index| {
        table[index] = .{ .name = name, .wgsl = @embedFile(name ++ "_wgsl") };
    }
    break :kernel_table table;
};
/// THE GPU's BATCH, STEERED ON THE FRAMES (`steerStepsPerBatch`): a batch grows while it comes back within
/// `batch_target_seconds`, and is halved when a frame was late or it took past `longest_batch_seconds`.
const batch_target_seconds: f32 = 2.0 / 60.0;
const longest_batch_seconds: f32 = 4.0 / 60.0;
/// THE CPU's JOB, STEERED ON ITS TIME (`steerStepsPerJob`, zimrnum_fit's): a job is timed from its submit to its
/// landing - the kernel has no clock - and its steps doubled when it lands within one frame, halved past four. A CPU
/// pipe records nothing, so no submission bounds a job's steps: zimrnum_fit's ceiling bounds them.
const job_target_seconds: f32 = 2.0 / 60.0;
const most_steps_per_job: u32 = 4096;
/// THE NETWORK's PANEL (zimrnum_fit's knobs): the hidden widths it offers, the rate's slider over its log10 from 1e-5
/// to about 0.3, how often the steps a second are renewed, and the network's colour - orange, as zimrnum_fit's.
const narrowest_layer: u32 = 4;
const widest_layer: u32 = 256;
const smallest_rate_exponent: f32 = -5.0;
const largest_rate_exponent: f32 = -0.5;
const speed_window_seconds: f64 = 1.0;
const network_color: Color = .{ .r = 251, .g = 146, .b = 60, .a = 255 };
/// THE LEARNING CHART (the plan's 9.8, D25): its room in points, its height, the least number its log axis shows, and
/// how many switches of machine it marks. Its lines: the field's gap in the network's orange, the sampler's measure in
/// sky blue, the run before in faint grey, and a switch of machine as a violet line across.
const chart_room: usize = 1024;
const chart_height: f32 = 140.0;
/// A phone's learning chart and jumps' triangle, smaller: there one section and the panel's headers share a few
/// heights of its small window (`keepOneSectionOpen`).
const chart_height_narrow: f32 = 100.0;
const triangle_widest_side_narrow: f32 = 180.0;
const smallest_measure_shown: f64 = 1.0e-4;
const most_switches_shown: usize = 32;
const field_gap_color: Color = network_color;
const distance_color: Color = z.colors.sky_400;
const previous_run_color: Color = .{ .r = 148, .g = 163, .b = 184, .a = 110 };
const switch_color: Color = z.colors.violet_400;
/// A mean flow's one jump - W1 of the noise carried to the drawing in a single jump through the network's u - in rose,
/// on the learning chart and as R8's network jumps.
const one_jump_color: Color = z.colors.rose_400;
/// A MEAN FLOW's LOSS on the learning chart, in yellow beside its one jump: each point the last batches' mean
/// (`averageLoss`) - where the plan's P-A is read, whether MeanFlow's loss stays flat while its one jump improves and
/// iMF's falls (1.13). Flow matching's loss stays a number (D25).
const loss_color: Color = z.colors.amber_300;
/// A TRAINING SET's SHARE OFF ITS POINTS on the learning chart (V4), white, as the set's ticks.
const off_point_share_color: Color = z.colors.white;
/// THE JUMPS' TRIANGLE (the plan's 9.8, U9): its square's widest side, and the colorbar's strip plot_ui keeps right of
/// it; a cell's RMS error on a log scale through a colormap, from `triangle_least_error` to `triangle_most_error` - a
/// jump's error spans decades, from the diagonal's short jumps to the one jump of a network that has just begun - its
/// colorbar's ticks a decade apart; the jump rows' contours in white over a dark edge, so that they show over every
/// colour, at the levels inside which these shares of them fall, traced once over a grid this fine, in this many
/// segments at most.
const triangle_widest_side: f32 = 240.0;
const colorbar_width: f32 = 64.0;
const triangle_least_error: f64 = 0.01;
const triangle_most_error: f64 = 10.0;
const triangle_colormap: z.plot.Colormap = .plasma;
const contour_shares = [_]f64{ 0.25, 0.5, 0.75 };
const contour_grid: usize = 64;
const contour_halvings: usize = 40;
const most_contour_segments: usize = 1024;
const contour_color: Color = .{ .r = 248, .g = 250, .b = 252, .a = 220 };
const contour_edge_color: Color = .{ .r = 15, .g = 23, .b = 42, .a = 170 };
const triangle_tick_values = [_]f64{ 0.0, 0.5, 1.0 };
const triangle_tick_labels = [_][]const u8{ "0", "1/2", "1" };
/// No triangle line read yet, or none at the places as they are.
const no_triangle_version: u32 = maxInt(u32);
/// THE BATCH ON THE BOARD (the plan's 9.8, U9): faint behind the dots - a flow row's dot this wide, in white; a jump
/// row's bracket, its ends this tall, in the chord's pink - a jump row is a chord from t back to r, as the probe's is.
const batch_color: Color = .{ .r = 226, .g = 232, .b = 240, .a = 120 };
const batch_jump_color: Color = .{ .r = 244, .g = 114, .b = 182, .a = 150 };
const batch_dot_radius: f32 = 2.5;
const batch_tick_pixels: f32 = 4.0;
/// R8 (the plan's S3c, 9.8): refreshed at most this often - a refresh carries 512 starts through 127 steps for each
/// of three fields - its plot's height, its x the steps' count's log2 (1 to 64 as 0 to 6), and its lines' colours:
/// the exact field white, the counts green, the network orange; the sampler's own K a grey line across.
const r8_refresh_ms: f64 = 500.0;
const r8_height: f32 = 120.0;
const r8_xs = [particles.step_choice_count]f64{ 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0 };
const r8_exact_color: Color = z.colors.slate_200;
const r8_counted_color: Color = z.colors.emerald_400;
const r8_network_color: Color = network_color;
const r8_network_jumps_color: Color = one_jump_color;
const r8_marker_color: Color = z.colors.slate_500;
/// THE LOSS's READOUT AVERAGES this many of the last batches (`averageLoss`): one batch's loss scatters by about 0.08
/// and read under its floor (the plan's journal, Dec 8); the mean of sixteen scatters by about 0.02. The chart keeps
/// each batch's.
const loss_average_batches: usize = 16;
const activation_names = [_][]const u8{ "relu", "tanh" };
const optimizer_names = [_][]const u8{ "Adam", "SGD" };
/// The drawing's colour, as zimrnum_fit's.
const drawing_color: Color = .{ .r = 96, .g = 165, .b = 250, .a = 255 };
/// THE TRAINING SET (the plan's 10.6): its sizes as the panel lists them, in `target.training_set_sizes`' order; the
/// one it starts at, 16 - the tour's; its points marked in the drawing's strip by ticks this share of the strip long,
/// white over the bars.
const training_set_size_labels = [_][]const u8{ "4", "8", "16", "32", "64", "128", "256", "512" };
const default_training_set_size_index: i32 = 2;
const training_tick_share: f64 = 0.25;
const training_tick_color: Color = z.colors.white;
/// MINIBATCH OT's B as the panel lists it (`choices.minibatch_sizes`' order, the plan's 10.7), and the one it starts
/// at, 16.
const minibatch_size_labels = [_][]const u8{ "2", "4", "8", "16", "32", "64" };
const default_minibatch_size_index: i32 = 3;
/// A pairing's name, as R8's legend gives the run before's (`pairingName`): minibatch OT's with its B.
const minibatch_pairing_names = [_][]const u8{
    "minibatch OT of 2",
    "minibatch OT of 4",
    "minibatch OT of 8",
    "minibatch OT of 16",
    "minibatch OT of 32",
    "minibatch OT of 64",
};
/// THE GUIDE's TEXT (`drawGuide`, U10): what the board shows and what the field is, in two short paragraphs - the
/// tour carries the rest, a stop at a time, and a phone's panel has little room.
const guide_the_board: []const u8 = "Each dot starts on the right as a draw of the noise and travels left to " ++
    "t = 0 through a velocity field, into the bars beside your drawing - drag there to draw. Its colour is where " ++
    "it started: no dot passes another, so the colours land in order - the optimal transport map.";
const guide_the_field: []const u8 = "Flow matching makes the field from straight noise-to-data pairs, as their " ++
    "average slope; a mean flow learns the average velocity over a whole jump, so that one jump crosses the " ++
    "board. Take the tour, or drag the white probe and its pink handle.";

/// WHAT A PRESS ON THE BOARD DOES, decided where it starts (`drawWithThePointer`): in the drawing's strip it draws,
/// between t = 0 and 1 it moves the probe - or, on its chord's handle, the chord's end - in the noise's strip
/// nothing.
const PressRole = enum { draws, moves_probe, moves_chord_end, nothing };
/// WHICH MACHINE TRAINS THE NETWORK (the plan's D8, S2c): the GPU's pipe, or the kit's CPU twin in a job - a Web
/// Worker, or a thread natively (`kernels.trainSteps`) - the same kernels either way.
const Machine = enum(i32) { cpu = 0, gpu = 1 };

/// THE BATCH IN FLIGHT ON THE GPU (`submitBatch`, `collectBatch`): the chunk of the grid it read, its three readbacks -
/// the chunk, the loss and the last step's rows, each null once it has landed - its steps, and when it went.
const Batch = struct {
    chunk: u32,
    /// The step row the probe's chord ended on when the batch read its chunk (`network.fieldLine`), and the version of
    /// the triangle's places it was read at (`State.triangle_version`).
    chord_end_row: u32,
    triangle_version: u32,
    chunk_request: ?network.Pipe.RangeRequest(.acts),
    loss_request: ?network.LossRequest,
    rows_request: ?network.Pipe.RangeRequest(.acts),
    steps: u32,
    submitted_ms: f64,
};

/// WHAT A CHORD's ANSWER WAS WORKED OUT FOR: the probe's point, its chord's end, the drawing's version and the
/// pairing - the answer stands while none of them changes.
const ChordKey = struct {
    time: f64,
    place: f64,
    landing_time: f64,
    drawing_version: u32,
    pairing: Pairing,
};

/// WHAT THE TRIANGLE's PLACES WERE WORKED OUT FOR (`keepTrianglePlacesFresh`): the drawing's version and the pairing.
const TriangleKey = struct {
    drawing_version: u32,
    pairing: Pairing,
};

/// A PIECE OF THE JUMP ROWS' CONTOURS on the triangle (`jumpRowContours`): its two ends, each (t, r).
const ContourSegment = struct {
    from: [2]f64,
    to: [2]f64,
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
    /// THE TRAINING SET (the plan's 10.6, T2): whether the field is made for N draws of the drawing rather than for
    /// the drawing - the exact field, counting and the network all reading the set - their count's index in
    /// `target.training_set_sizes`, the seed that draws them, and the set itself, a drawing of spikes made for the
    /// drawing's version (`fieldMixture`). A change to any of them moves the drawing's version, so that everything
    /// made from the field's drawing is made again.
    uses_training_set: bool,
    training_set_size_index: i32,
    training_set_seed: u64,
    training_set: target.Drawing,
    /// Whether the mixture is the training set's (V4): the panel's choice when the mixture was last made - kept with
    /// it, as a drawing wiped to nothing keeps the mixture before (`keepExactFresh`). Then the set and the drawing's
    /// own t = 0 row are the mixture's: W1 to the drawing while the field is the set's.
    field_is_training_set: bool,
    drawing_end_row: exact.Row,
    /// The exact answer, refreshed a few rows a frame (`keepExactFresh`) - and the sorted pairing's, made whole from
    /// its t = 0 row whenever that row changes (`keepSortedFresh`).
    tables: exact.Tables,
    sorted_tables: exact.Tables,
    /// THE CLOUD (`particles.zig`): its field - K steps through the field's source - its particles and landings, and
    /// the generator of their noise. It starts once every row of the exact answer has been computed: before that,
    /// rows hold no numbers at all.
    field: particles.StepField,
    cloud: particles.Cloud,
    cloud_has_started: bool,
    generator: Random.DefaultPrng,
    /// THE SAMPLER the field is made for - K steps, along the velocity or the average velocity, the noise in the steps
    /// (the plan's 10.4.2: eta, 0 the ODE) - and the one the panel wants, taken up by `runTheCloud` on the next frame:
    /// a change starts the cloud afresh. The noise wanted is the slider's; the noise taken, 0 wherever the panel does
    /// not offer it (`wantedNoiseScale`).
    steps: particles.Steps,
    along: particles.Along,
    noise_scale: f64,
    wanted_steps: particles.Steps,
    wanted_along: particles.Along,
    wanted_noise_scale: f64,
    /// The field's source and the pairing, and the panel's wishes for them, taken up as the sampler's is.
    source: FieldSource,
    wanted_source: FieldSource,
    pairing: Pairing,
    wanted_pairing: Pairing,
    /// MINIBATCH OT's B (the plan's 10.7, D37): its index in `choices.minibatch_sizes` - the size of the groups whose
    /// noises and draws are paired by rank under the minibatch pairing, counting's and the network's alike - and the
    /// panel's wish, taken up with the pairing's (`pairGroupSize`).
    minibatch_size_index: i32,
    wanted_minibatch_size_index: i32,
    /// COUNTING (`counting.zig`), always under way: the table, the quantile table its pairs draw the drawing through -
    /// made again whenever the drawing has changed - and the counted field's gap to the exact one, read with the
    /// landings.
    counting_table: counting.Table,
    quantile_table: target.QuantileTable,
    field_gap: f64,
    /// What the board shows behind the dots, whether it draws the exact paths and the sampler's, and whether the guide
    /// is open.
    background: Background,
    shows_exact_paths: bool,
    shows_sampler_paths: bool,
    shows_guide: bool,
    /// THE PANEL's SECTIONS (the plan's D26), each open or shut, one at a time (`keepOneSectionOpen`) - the network's
    /// is `shows_network`, the result area's a phone's alone - and THE TOUR's stop (`tour.zig`), none while it is not
    /// running.
    shows_results_section: bool,
    shows_drawing_section: bool,
    shows_field_section: bool,
    shows_sampler_section: bool,
    shows_probe_section: bool,
    shows_behind_section: bool,
    shows_learning_section: bool,
    shows_workings_section: bool,
    tour_stop: ?tour.Stop,
    /// Whether the panel is a phone's, under the board (`Layout.is_narrow`): set as it is drawn, read by the tour.
    panel_is_narrow: bool,
    /// THE PAIRS ON SHOW: the newest few counted pairs' e and x, in a ring - the next slot is the number taken so
    /// far, modulo the ring's size - and whether to draw them.
    shown_noise_xs: [shown_pair_capacity]f64,
    shown_data_xs: [shown_pair_capacity]f64,
    shown_pairs_taken: usize,
    shows_pairs: bool,
    /// The landings read against the exact answer (`particles.readLandings`), the room it sorts them in, and the frames
    /// since the last reading; the order they kept (`particles.rankCorrelation`, the plan's 10.4.3) and its room.
    readout: particles.Readout,
    readout_scratch: [particles.landing_capacity]f64,
    frames_since_readout: u32,
    rank_correlation: f64,
    rank_room: particles.RankRoom,
    /// With a training set on (the plan's 10.6, V4): the landings' W1 to the drawing itself and their share on a
    /// training point (`particles.shareOnPoints`), read with the landings.
    readout_drawing_distance: f64,
    readout_point_share: f64,
    /// W1's NOISE FLOOR (`measureTheFloor`): its sets of true draws summed, and their squares, how many, and for which
    /// drawing - their mean is what perfect landings read, their spread how far one reading wanders from it.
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
    /// Where the pointer was on the frame before, and what the press it belongs to does: a press keeps the role of
    /// the place it started in to its release (`drawWithThePointer`).
    stroke_last: target.PenPoint,
    press_role: PressRole,
    /// THE PROBE (the plan's section 8, R3a): its point on the board, whether it shows, and the pairs through it - made
    /// again from the drawing's mixture each frame it shows (`drawProbe`).
    probe_time: f64,
    probe_place: f64,
    shows_probe: bool,
    probe_pairs: exact.PairsThrough,
    /// THE CHORD's END (the plan's 9.5, P1): the time r the probe's chord runs back to, at or before its point's t - 0,
    /// one jump, at the start - and the exact field's answer for the chord (`exact.chordAnswer`), kept with what it was
    /// worked out for (`ChordKey`): about twenty bisections, asked again only when one of those changes
    /// (`keepTheChordFresh`). Whether the identity's sliver and the derivative's legs are drawn (P3, P4).
    probe_landing_time: f64,
    chord: exact.ChordAnswer,
    chord_key: ?ChordKey,
    shows_identity: bool,
    /// THE TWO WIRES (the plan's 9.5, P5): whether the pairs' errors under iMF and under MeanFlow are shown, and their
    /// plot.
    shows_wires: bool,
    wires_plot_state: plot_ui.PlotState,
    /// The frames' time, averaged, and the worst gap since the cloud started: the budget's measure (the plan's G1).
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
    /// THE MACHINE THAT TRAINS THE NETWORK (the plan's D8) and the one the panel asks for, taken up once no work is in
    /// flight (`switchMachines`), and the GPU's state asked back while the network is handed to the CPU.
    machine: Machine,
    wanted_machine: Machine,
    state_request: ?network.Network.StateRequest,
    /// THE START's HAND-OVER (the plan's 9.9, D27): due until the network has moved to the GPU once its pipelines are
    /// made - or until the visitor chooses a machine, whose choice then stands.
    start_hand_over_is_due: bool,
    /// THE CPU's JOB (`kernels.trainSteps`), one in flight at most: the job, its steps, when it went, the steps a job
    /// takes (`steerStepsPerJob`) and how long the last one took to land.
    job: jobs.Job,
    job_steps: u32,
    /// The step row the probe's chord ended on when the job in flight was sent, and the version of the triangle's
    /// places it carried.
    job_chord_end_row: u32,
    job_triangle_version: u32,
    job_submitted_ms: f64,
    steps_per_job: u32,
    last_job_seconds: f32,
    /// THE CPU's NETWORK BETWEEN JOBS - a job keeps nothing: the state the last one sent back (the weights, the first
    /// and the second moments), its parameter count - none before the first, so the next job starts fresh - the steps
    /// it has taken, and the chunk the next job reads. Then the job's payload and its result, each a buffer owned once.
    cpu_state: []f32,
    cpu_parameter_count: u32,
    cpu_steps_taken: u32,
    cpu_next_chunk: u32,
    job_payload: []u8,
    job_result: []u8,
    /// The name of the error that stopped the CPU's job, copied out of the job before it is released.
    job_failure_buffer: [64]u8,
    /// THE NETWORK's FIELD: its velocities on the grid as the chunks have brought them back, the grid rows landed so
    /// far - whole once they reach the grid's, a chunk's rows counted as it lands, whichever machine's chunk it was
    /// (the CPU's is one step row, the GPU's sixteen) - its last loss, its steps, and the error that stopped it, if one
    /// did.
    network_field: [network.most_field_rows]f32,
    field_rows_landed: u32,
    /// THE CHORD's LINES of the field (`network.fieldLine`): the step row the chord ended on when each was read - so
    /// that they are used only while it still does - and the end the last batch or job was sent for, which brings
    /// the chord's lines forward when the probe's r moves.
    chord_line_end_rows: [network.chord_lines]u32,
    chord_end_row_sent: u32,
    /// THE JUMPS' TRIANGLE (the plan's 9.8, U9): its places for the drawing and the pairing as they are
    /// (`keepTrianglePlacesFresh`), what they were worked out for, their version - counted up each time they are - and
    /// in f32, as the network is read at them; the version each of its lines was read at, so that a cell is compared
    /// only with the exact u at the places it was read at; the jump rows' contours, traced once
    /// (`jumpRowContours`); its plot.
    triangle_places: network.TrianglePlaces,
    triangle_key: ?TriangleKey,
    triangle_version: u32,
    triangle_start_places: [network.triangle_start_place_count]f32,
    triangle_line_versions: [network.triangle_cell_lines]u32,
    contour_segments: [most_contour_segments]ContourSegment,
    contour_segment_count: usize,
    triangle_plot_state: plot_ui.PlotState,
    /// THE BATCH ON THE BOARD (the plan's 9.8, U9): the last step's rows as the GPU sends them back, whole; every 16th
    /// of them as either machine sent them (`network.takeShownBatchRows`); whether any have landed; whether the board
    /// shows them.
    step_row_inputs: [network.rows_per_step * network.input_count]f32,
    shown_batch_inputs: [network.shown_batch_floats]f32,
    has_shown_batch: bool,
    shows_batch: bool,
    network_loss: f32,
    network_steps: u64,
    network_failure: ?[]const u8,
    /// THE LOSS's LAST BATCHES, a ring the readouts average (`keepLoss`, `averageLoss`): how many it holds, up to its
    /// size, and where the next one goes.
    recent_losses: [loss_average_batches]f32,
    recent_loss_count: usize,
    next_recent_loss: usize,
    /// THE NETWORK's PANEL: paused or not, a fresh start asked for - made once no work is in flight - the rate's
    /// slider over its log10, why the kit refused the last shape asked for, and whether the section is open.
    network_paused: bool,
    network_fresh_start_due: bool,
    rate_exponent: f32,
    shape_notice: ?[]const u8,
    shows_network: bool,
    /// THE LEARNING CHART (the plan's 9.8, D25): when the run began - the page's start, or the last fresh start - then,
    /// once the network's field is whole, a point per `chart_stride`-th landed batch or job: its seconds into the run,
    /// the field's gap to the exact one and the sampler's measure through the network's field (`recordChartPoint`).
    /// The seconds at which the machine switched, and the run before's points, kept faint for the comparison.
    run_started_ms: f64,
    chart_seconds: [chart_room]f64,
    chart_gaps: [chart_room]f64,
    chart_distances: [chart_room]f64,
    /// Each point's field's gap near the data (`network.fieldGapNearTheData`, P-B), shown as a number.
    chart_gaps_near_the_data: [chart_room]f64,
    /// Under a mean flow, each point's one jump (`NetworkMeasures.one_jump`), and whether the run has them.
    chart_one_jumps: [chart_room]f64,
    /// Each point's loss, the last batches' mean (`averageLoss`) - drawn for a mean flow's run, beside its one jump.
    chart_losses: [chart_room]f64,
    chart_has_jumps: bool,
    /// With a training set on (the plan's 10.6, V4), each point's share of the fixed noises landing OFF the set's
    /// points (one less `NetworkMeasures.point_share`) - falling as the network learns to repeat the set, as the
    /// chart's other lines fall toward the field it learns - and whether the run has them.
    chart_off_point_shares: [chart_room]f64,
    chart_has_point_shares: bool,
    /// The network the chart's run is of, and the run before's - their names label the lines (`networkName`).
    chart_run_settings: network.Settings,
    previous_run_settings: network.Settings,
    chart_count: usize,
    chart_stride: u32,
    landed_since_chart_point: u32,
    switch_seconds: [most_switches_shown]f64,
    switch_count: usize,
    previous_seconds: [chart_room]f64,
    previous_gaps: [chart_room]f64,
    previous_distances: [chart_room]f64,
    previous_one_jumps: [chart_room]f64,
    previous_losses: [chart_room]f64,
    previous_had_jumps: bool,
    previous_off_point_shares: [chart_room]f64,
    previous_had_point_shares: bool,
    previous_count: usize,
    chart_plot_state: plot_ui.PlotState,
    /// THE SAMPLER's MEASURE (`particles.distanceAfterSteps`): its starts, made once, the room it sorts in, and the
    /// network's field it is taken through.
    measure_starts: [particles.measure_start_count]f64,
    measure_scratch: [particles.measure_start_count]f64,
    measure_field: particles.StepField,
    /// R8 (the plan's S3c, 9.8): the sampler's measure at every K, 1 to 64 - Euler on the exact field, on the counts
    /// and on the network's field - refreshed at most `r8_refresh_ms` apart (`refreshR8`): when it last was, what
    /// that cost, whether it ever has, whether the network's line was measured (its field whole), and its plot.
    r8_exact_distances: [particles.step_choice_count]f64,
    r8_counted_distances: [particles.step_choice_count]f64,
    r8_network_distances: [particles.step_choice_count]f64,
    /// Under a mean flow, the network's jumps at every K (`network.jumpFieldFromLines`), and whether measured.
    r8_network_jump_distances: [particles.step_choice_count]f64,
    r8_has_network_jumps: bool,
    /// R8's RUN BEFORE (the plan's 10.7): its counted line, and its network's where it had one, as they stood when the
    /// pairs last changed, with the pairing and B they were measured under - kept faint beside the run's own: the
    /// straighter the pairs, the fewer the steps.
    r8_previous_counted_distances: [particles.step_choice_count]f64,
    r8_previous_network_distances: [particles.step_choice_count]f64,
    r8_previous_has_network: bool,
    r8_has_previous: bool,
    r8_previous_pairing: Pairing,
    r8_previous_minibatch_size_index: i32,
    r8_refreshed_ms: f64,
    r8_cost_ms: f64,
    r8_has_measured: bool,
    r8_has_network: bool,
    r8_marker_xs: [1]f64,
    r8_plot_state: plot_ui.PlotState,
    /// THE CUMULATIVE GAP's PLOT (the plan's 9.8): the columns' places it is drawn over, and the plot.
    column_xs: [exact.columns]f64,
    gap_plot_state: plot_ui.PlotState,
    /// The steps a second, renewed every `speed_window_seconds` from the batches landed meanwhile.
    steps_per_second: f32,
    speed_window_start_ms: f64,
    speed_window_steps: u64,
};

/// THE SHARE OF THE JUMP ROWS ABOVE `level`: over the contours' grid's cells - each at its centre's density, g(t) g(r)
/// from `centre_densities`, the density g at each centre - the mass of the cells whose density passes `level`, over
/// all of it. g(t) g(r) is half a jump row's 2 g(r) g(t) on r < t, mirrored across r = t: the same shares.
fn jumpShareAbove(centre_densities: *const [contour_grid]f64, level: f64) f64 {
    var mass_above: f64 = 0.0;
    var mass: f64 = 0.0;
    for (centre_densities) |time_density| {
        for (centre_densities) |landing_density| {
            const density: f64 = time_density * landing_density;
            mass += density;
            if (density > level) {
                mass_above += density;
            }
        }
    }
    return mass_above / mass;
}

/// THE CONTOUR's LEVEL holding `share` of the jump rows: the density whose upper set holds it, by bisection on
/// `jumpShareAbove` - which falls as the level rises - between 0 and the density's top, on the diagonal.
fn contourLevel(centre_densities: *const [contour_grid]f64, share: f64) f64 {
    var low: f64 = 0.0;
    var high: f64 = 0.0;
    for (centre_densities) |density| {
        high = @max(high, density * density);
    }
    for (0..contour_halvings) |_| {
        const middle: f64 = 0.5 * (low + high);
        const holds_too_much: bool = jumpShareAbove(centre_densities, middle) > share;
        if (holds_too_much) {
            low = middle;
        } else {
            high = middle;
        }
    }
    return 0.5 * (low + high);
}

/// Where a level crosses the grid's edge from `from` to `to`, (t, r) each, their densities `from_density` and
/// `to_density` on either side of it - straight between them.
fn levelCrossing(
    from: [2]f64,
    to: [2]f64,
    from_density: f64,
    to_density: f64,
    level: f64,
) [2]f64 {
    const along: f64 = (level - from_density) / (to_density - from_density);
    return .{ from[0] + (to[0] - from[0]) * along, from[1] + (to[1] - from[1]) * along };
}

/// THE JUMP ROWS' CONTOURS (the plan's 9.8, U9) into `out_segments`, returning how many: the levels of the density
/// that hold a quarter, a half and three quarters of the jump rows (`contourLevel`), traced by marching squares over a
/// `contour_grid`-square grid of the plane (t, r) - in each square, the points where the level crosses its edges
/// joined two by two; at a saddle, the two crossings each side of the corners the square's centre parts from the
/// others - and of the plane's lines, symmetric about r = t, the triangle's half kept. Made once: the law never
/// changes. More pieces than `most_contour_segments` is refused - none is dropped without a word.
fn jumpRowContours(out_segments: *[most_contour_segments]ContourSegment) usize {
    const cell_length: f64 = 1.0 / _f64(contour_grid);
    // g at the grid's cell centres, for the levels, and at its corners, for the squares: g(t) g(r) is all either reads.
    var centre_densities: [contour_grid]f64 = undefined;
    for (&centre_densities, 0..) |*density, centre_index| {
        density.* = network.jumpTimeDensity((_f64(centre_index) + 0.5) * cell_length);
    }
    var corner_densities: [contour_grid + 1]f64 = undefined;
    for (&corner_densities, 0..) |*density, corner_index| {
        density.* = network.jumpTimeDensity(_f64(corner_index) * cell_length);
    }
    var segment_count: usize = 0;
    for (contour_shares) |share| {
        const level: f64 = contourLevel(&centre_densities, share);
        for (0..contour_grid) |time_index| {
            for (0..contour_grid) |landing_index| {
                // The square's corners counter-clockwise from (t, r) at its lower left; its edges, each from one corner
                // to the next.
                const time: f64 = _f64(time_index) * cell_length;
                const landing_time: f64 = _f64(landing_index) * cell_length;
                const corners = [4][2]f64{
                    .{ time, landing_time },
                    .{ time + cell_length, landing_time },
                    .{ time + cell_length, landing_time + cell_length },
                    .{ time, landing_time + cell_length },
                };
                const corner_indices = [4][2]usize{
                    .{ time_index, landing_index },
                    .{ time_index + 1, landing_index },
                    .{ time_index + 1, landing_index + 1 },
                    .{ time_index, landing_index + 1 },
                };
                var densities: [4]f64 = undefined;
                for (&densities, corner_indices) |*density, corner_index| {
                    density.* = corner_densities[corner_index[0]] * corner_densities[corner_index[1]];
                }
                var crossings: [4][2]f64 = undefined;
                var crossing_count: usize = 0;
                for (0..4) |edge_index| {
                    const next_corner: usize = (edge_index + 1) % 4;
                    const is_crossed: bool = (densities[edge_index] > level) != (densities[next_corner] > level);
                    if (!is_crossed) {
                        continue;
                    }
                    crossings[crossing_count] = levelCrossing(
                        corners[edge_index],
                        corners[next_corner],
                        densities[edge_index],
                        densities[next_corner],
                        level,
                    );
                    crossing_count += 1;
                }
                var pieces: [2]ContourSegment = undefined;
                var piece_count: usize = 0;
                if (crossing_count == 2) {
                    pieces[0] = .{ .from = crossings[0], .to = crossings[1] };
                    piece_count = 1;
                } else if (crossing_count == 4) {
                    // A saddle: the centre's side says which corners stand apart - the first corner and the third
                    // with their two edges, or the second and the fourth.
                    const centre_density: f64 = 0.25 * (densities[0] + densities[1] + densities[2] + densities[3]);
                    const centre_is_above: bool = centre_density > level;
                    const first_corner_is_above: bool = densities[0] > level;
                    const parts_the_first_corner: bool = centre_is_above != first_corner_is_above;
                    if (parts_the_first_corner) {
                        pieces[0] = .{ .from = crossings[3], .to = crossings[0] };
                        pieces[1] = .{ .from = crossings[1], .to = crossings[2] };
                    } else {
                        pieces[0] = .{ .from = crossings[0], .to = crossings[1] };
                        pieces[1] = .{ .from = crossings[2], .to = crossings[3] };
                    }
                    piece_count = 2;
                }
                for (pieces[0..piece_count]) |piece| {
                    const middle_time: f64 = 0.5 * (piece.from[0] + piece.to[0]);
                    const middle_landing_time: f64 = 0.5 * (piece.from[1] + piece.to[1]);
                    const is_in_the_triangle: bool = middle_landing_time < middle_time;
                    if (!is_in_the_triangle) {
                        continue;
                    }
                    const has_room: bool = segment_count < most_contour_segments;
                    assertf(has_room, @src(), "the contours pass {d} pieces", .{most_contour_segments});
                    out_segments[segment_count] = piece;
                    segment_count += 1;
                }
            }
        }
    }
    return segment_count;
}

fn initState(gpa: Allocator, f: *z.Frame, s: *State) !void {
    // The CPU's job's buffers, owned once: the network's state between jobs, then the payload and the result.
    const cpu_state: []f32 = try gpa.alloc(f32, kernels.most_state_floats);
    errdefer gpa.free(cpu_state);
    const job_payload: []u8 = try gpa.alloc(u8, kernels.registry.max_input);
    errdefer gpa.free(job_payload);
    const job_result: []u8 = try gpa.alloc(u8, kernels.registry.max_output);
    errdefer gpa.free(job_result);
    const font: z.Font = try z.loadFont(f, gpa, atkinson_mono_ttf, 20);
    const drawing: target.Drawing = .twoBumps();
    const mixture: target.Mixture = target.Mixture.of(drawing) orelse return error.NothingDrawn;
    var sample_xs: [target.sample_count]f64 = undefined;
    for (&sample_xs, 0..) |*sample_x, sample_index| {
        sample_x.* = target.sampleX(sample_index);
    }
    // The noise's generator, seeded by the day the page was begun: every run goes alike.
    const generator: Random.DefaultPrng = .init(20261206);
    const quantile_table: target.QuantileTable = .of(mixture);
    // The GPU's pipe, its pipelines made in the background: the page runs at once, the network on the CPU, and the GPU
    // is offered once they are all made (`drawMachine`).
    const gpu_pipe: ?network.Pipe = network.Pipe.initGpuInBackground(
        gpa,
        f.gpu.device,
        f.gpu.queue,
        &gpu_kernels,
    ) catch |err| no_pipe: {
        std.log.warn("zimrnum_flow: no pipe on the GPU ({s}): the network trains on the CPU", .{@errorName(err)});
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
        .uses_training_set = false,
        .training_set_size_index = default_training_set_size_index,
        .training_set_seed = 1,
        .training_set = .{ .heights = @splat(0.0), .version = 0 },
        .field_is_training_set = false,
        .drawing_end_row = undefined,
        .tables = undefined,
        .sorted_tables = undefined,
        .field = undefined,
        .cloud = undefined,
        .cloud_has_started = false,
        .generator = generator,
        .steps = .sixty_four,
        .along = .velocity,
        .noise_scale = 0.0,
        .wanted_steps = .sixty_four,
        .wanted_along = .velocity,
        .wanted_noise_scale = 0.0,
        .source = .exact,
        .wanted_source = .exact,
        .pairing = .independent,
        .wanted_pairing = .independent,
        .minibatch_size_index = default_minibatch_size_index,
        .wanted_minibatch_size_index = default_minibatch_size_index,
        .counting_table = undefined,
        .quantile_table = quantile_table,
        .field_gap = 0.0,
        .background = .density,
        .shows_exact_paths = true,
        .shows_sampler_paths = false,
        .shows_guide = true,
        .shows_results_section = false,
        .shows_drawing_section = false,
        .shows_field_section = false,
        .shows_sampler_section = false,
        .shows_probe_section = false,
        .shows_behind_section = false,
        .shows_learning_section = false,
        .shows_workings_section = false,
        .tour_stop = null,
        .panel_is_narrow = false,
        .shown_noise_xs = undefined,
        .shown_data_xs = undefined,
        .shown_pairs_taken = 0,
        .shows_pairs = false,
        .readout = .{
            .bin_counts = @splat(0),
            .bin_rank_sums = @splat(0.0),
            .distance_to_drawing = 0.0,
            .map_rank_gap = 0.0,
            .cumulative_gaps = @splat(0.0),
        },
        .readout_scratch = undefined,
        .frames_since_readout = 0,
        .rank_correlation = nan(f64),
        .rank_room = undefined,
        .readout_drawing_distance = 0.0,
        .readout_point_share = 0.0,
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
        .press_role = .nothing,
        .probe_time = probe_start_time,
        .probe_place = probe_start_place,
        .shows_probe = true,
        .probe_pairs = undefined,
        .probe_landing_time = 0.0,
        .chord = undefined,
        .chord_key = null,
        .shows_identity = false,
        .shows_wires = false,
        .wires_plot_state = .{},
        .average_frame_ms = 0.0,
        .worst_frame_ms = 0.0,
        .gpu_pipe = gpu_pipe,
        .trainer = null,
        .network_settings = network_settings,
        .batch = null,
        .steps_per_batch = 1,
        .batch_worst_frame_ms = 0.0,
        .last_batch_seconds = 0.0,
        .machine = .cpu,
        .wanted_machine = .cpu,
        .state_request = null,
        .start_hand_over_is_due = true,
        .job = .{},
        .job_steps = 0,
        .job_chord_end_row = exact.step_rows,
        .job_triangle_version = no_triangle_version,
        .job_submitted_ms = 0.0,
        .steps_per_job = 1,
        .last_job_seconds = 0.0,
        .cpu_state = cpu_state,
        .cpu_parameter_count = 0,
        .cpu_steps_taken = 0,
        .cpu_next_chunk = 0,
        .job_payload = job_payload,
        .job_result = job_result,
        .job_failure_buffer = undefined,
        .network_field = @splat(0.0),
        .field_rows_landed = 0,
        .chord_line_end_rows = @splat(no_chord_end_row),
        .chord_end_row_sent = no_chord_end_row,
        .triangle_places = undefined,
        .triangle_key = null,
        .triangle_version = 0,
        .triangle_start_places = @splat(0.0),
        .triangle_line_versions = @splat(no_triangle_version),
        .contour_segments = undefined,
        .contour_segment_count = 0,
        .triangle_plot_state = .{
            .x = .{ .min = 0.0, .max = 1.0 },
            .y = .{ .min = 0.0, .max = 1.0 },
            .fitted = true,
        },
        .step_row_inputs = undefined,
        .shown_batch_inputs = undefined,
        .has_shown_batch = false,
        .shows_batch = false,
        .network_loss = 0.0,
        .network_steps = 0,
        .network_failure = null,
        .recent_losses = @splat(0.0),
        .recent_loss_count = 0,
        .next_recent_loss = 0,
        .network_paused = false,
        .network_fresh_start_due = false,
        .rate_exponent = log10(network_settings.rate),
        .shape_notice = null,
        .shows_network = false,
        .run_started_ms = z.wgpu.nowMs(),
        .chart_seconds = @splat(0.0),
        .chart_gaps = @splat(0.0),
        .chart_distances = @splat(0.0),
        .chart_gaps_near_the_data = @splat(0.0),
        .chart_one_jumps = @splat(0.0),
        .chart_losses = @splat(0.0),
        .chart_has_jumps = false,
        .chart_off_point_shares = @splat(0.0),
        .chart_has_point_shares = false,
        .chart_run_settings = network_settings,
        .previous_run_settings = network_settings,
        .chart_count = 0,
        .chart_stride = 1,
        .landed_since_chart_point = 0,
        .switch_seconds = @splat(0.0),
        .switch_count = 0,
        .previous_seconds = @splat(0.0),
        .previous_gaps = @splat(0.0),
        .previous_distances = @splat(0.0),
        .previous_one_jumps = @splat(0.0),
        .previous_losses = @splat(0.0),
        .previous_had_jumps = false,
        .previous_off_point_shares = @splat(0.0),
        .previous_had_point_shares = false,
        .previous_count = 0,
        .chart_plot_state = .{},
        .measure_starts = undefined,
        .measure_scratch = undefined,
        .measure_field = undefined,
        .r8_exact_distances = @splat(0.0),
        .r8_counted_distances = @splat(0.0),
        .r8_network_distances = @splat(0.0),
        .r8_network_jump_distances = @splat(0.0),
        .r8_has_network_jumps = false,
        .r8_previous_counted_distances = @splat(0.0),
        .r8_previous_network_distances = @splat(0.0),
        .r8_previous_has_network = false,
        .r8_has_previous = false,
        .r8_previous_pairing = .independent,
        .r8_previous_minibatch_size_index = default_minibatch_size_index,
        .r8_refreshed_ms = 0.0,
        .r8_cost_ms = 0.0,
        .r8_has_measured = false,
        .r8_has_network = false,
        .r8_marker_xs = @splat(0.0),
        .r8_plot_state = .{},
        .column_xs = undefined,
        .gap_plot_state = .{},
        .steps_per_second = 0.0,
        .speed_window_start_ms = z.wgpu.nowMs(),
        .speed_window_steps = 0,
    };
    s.tables.reset();
    s.sorted_tables.reset();
    s.counting_table.clear();
    s.contour_segment_count = jumpRowContours(&s.contour_segments);
    particles.measureStarts(&s.measure_starts);
    for (&s.column_xs, 0..) |*column_x, column_index| {
        column_x.* = exact.columnX(column_index);
    }
}

/// A batch's readbacks given up, each one that has not landed: its buffers wait for the device.
fn discardBatch(batch: *Batch) void {
    if (batch.chunk_request) |*request| {
        request.discard();
    }
    if (batch.loss_request) |*request| {
        request.discard();
    }
    if (batch.rows_request) |*request| {
        request.discard();
    }
}

fn deinit(gpa: Allocator, s: *State) void {
    // The CPU's job cancelled if it is still in flight - a thread's is reclaimed once it lands, from a copy of its
    // input - and its buffers freed.
    s.job.deinit();
    gpa.free(s.cpu_state);
    gpa.free(s.job_payload);
    gpa.free(s.job_result);
    // The GPU's readbacks given up, then the trainer, then the pipe under it.
    if (s.batch) |*batch| {
        discardBatch(batch);
    }
    if (s.state_request) |*request| {
        request.discard();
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

/// THE TRAINING SET's SIZE, N (the plan's 10.6): the panel's choice of `target.training_set_sizes`.
fn trainingSetSize(s: *const State) u32 {
    return target.training_set_sizes[@intCast(s.training_set_size_index)];
}

/// THE MIXTURE THE FIELD IS MADE FOR (the plan's 10.6): the drawing's - or, with a training set on, the set's, drawn
/// afresh from the drawing with the set's size and seed (`target.trainingSet`) and kept for its ticks and the share
/// landed on its points, beside the drawing's own t = 0 row for W1 to the drawing (V4) - null when nothing is drawn.
/// The set carries the drawing's version, so the mixture's version is the drawing's either way.
fn fieldMixture(s: *State) ?target.Mixture {
    const drawing_mixture: target.Mixture = target.Mixture.of(s.drawing) orelse return null;
    if (!s.uses_training_set) {
        return drawing_mixture;
    }
    s.training_set = target.trainingSet(drawing_mixture, trainingSetSize(s), s.training_set_seed, s.drawing.version);
    exact.computeRow(drawing_mixture, 0.0, &s.drawing_end_row);
    return target.Mixture.of(s.training_set);
}

/// THE FIELD's DRAWING CHANGED BY THE PANEL, not by a stroke - a training set on or off, another size or another
/// seed: the drawing's version moved on, so that the mixture, the exact tables, counting's quantile table and the
/// network's pairs are all made again for it - and the network starts afresh (V4), so that its chart is a run on the
/// set alone.
fn fieldDrawingHasChanged(s: *State) void {
    s.drawing.version +%= 1;
    s.network_fresh_start_due = true;
}

/// THE EXACT ANSWER KEPT UP (the plan's 4.4): the mixture made again when the drawing has changed - the drawing's, or
/// its training set's (`fieldMixture`) - unless nothing is left drawn, when the last one stays; then the stalest rows
/// refreshed until the frame's budget is spent. Says whether any row changed.
fn keepExactFresh(s: *State) bool {
    const drawing_has_changed: bool = s.drawing.version != s.mixture.version;
    if (drawing_has_changed) {
        const new_mixture: ?target.Mixture = fieldMixture(s);
        s.drawing_is_empty = new_mixture == null;
        if (new_mixture) |mixture| {
            s.mixture = mixture;
            s.field_is_training_set = s.uses_training_set;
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

/// THE EXACT ANSWER FOR THE PAIRING the dots read: the independent pairs' or the sorted pairs' - and under minibatch
/// OT, which has none, the sorted pairs', the limit its groups tend to: read there only by the field's gap, said to be
/// "vs sorted" (D39); every other exact layer is off (`pairingHasClosedForm`).
fn pairingTables(s: *const State) *const exact.Tables {
    return switch (s.pairing) {
        .independent => &s.tables,
        .sorted, .minibatch => &s.sorted_tables,
    };
}

/// Whether the pairing the dots read has a closed form - at random and sorted - so that the board's exact layers are
/// drawn (D39).
fn pairingHasClosedForm(s: *const State) bool {
    return choices.pairingHasClosedForm(s.pairing);
}

/// THE PAIRS' GROUP SIZE (the plan's 10.7): minibatch OT's B under the minibatch pairing, else 1 - a draw of each
/// noise's own, or, sorted, its own landing.
fn pairGroupSize(s: *const State) u32 {
    const is_minibatch: bool = s.pairing == .minibatch;
    return if (is_minibatch) choices.minibatch_sizes[@intCast(s.minibatch_size_index)] else 1;
}

/// THE TRIANGLE's PLACES KEPT UP (the plan's 9.8, U9): worked out again from the pairing's tables
/// (`network.TrianglePlaces.of`) - a thousand quantiles, well under a millisecond - once every row of theirs is fresh
/// for a drawing or a pairing they were not worked out for; their version counted up, so that the triangle's lines
/// read at the places before are known for stale.
fn keepTrianglePlacesFresh(s: *State) void {
    const key: TriangleKey = .{ .drawing_version = s.mixture.version, .pairing = s.pairing };
    const is_current: bool = if (s.triangle_key) |made_for| std.meta.eql(made_for, key) else false;
    if (is_current) {
        return;
    }
    const tables: *const exact.Tables = pairingTables(s);
    const every_row_is_fresh: bool = tables.freshRowCount(s.mixture.version) == exact.time_rows;
    if (!every_row_is_fresh) {
        return;
    }
    s.triangle_places = .of(tables);
    s.triangle_places.startPlaces(&s.triangle_start_places);
    s.triangle_key = key;
    s.triangle_version +%= 1;
}

/// COUNTING EACH FRAME (the plan's 4.5): the table faded by the frame's share of its memory, then `pairs_per_frame`
/// fresh pairs splatted, a group at a time - noises, and draws of the drawing through the quantile table, made again
/// first if the drawing has changed: within a group of B the two paired by rank (`counting.minibatchPairs`, minibatch
/// OT; the plan's 10.7), a group of one at random; sorted, each noise with its own landing. The first few groups each
/// keep one pair on show, at ranks spread across the group - a sorted group's first pairs are its lowest.
fn countPairs(s: *State, frame_seconds: f32) void {
    const quantile_table_is_stale: bool = s.quantile_table.version != s.mixture.version;
    if (quantile_table_is_stale) {
        s.quantile_table = .of(s.mixture);
    }
    const elapsed_seconds: f64 = frame_seconds;
    const fade_factor: f32 = @floatCast(exp(-elapsed_seconds / counting_memory_seconds));
    s.counting_table.fade(fade_factor);
    const random: Random = s.generator.random();
    const group_size: usize = pairGroupSize(s);
    var noise_xs: [network.most_pair_group_size]f64 = undefined;
    var data_xs: [network.most_pair_group_size]f64 = undefined;
    const group_noise_xs: []f64 = noise_xs[0..group_size];
    const group_data_xs: []f64 = data_xs[0..group_size];
    var groups_counted: usize = 0;
    while (groups_counted * group_size < pairs_per_frame) : (groups_counted += 1) {
        switch (s.pairing) {
            .independent, .minibatch => {
                counting.minibatchPairs(random, &s.quantile_table, group_noise_xs, group_data_xs);
            },
            // Its own landing, T(e) = Q(Phi(e)).
            .sorted => {
                group_noise_xs[0] = random.floatNorm(f64);
                group_data_xs[0] = s.quantile_table.draw(target.normalCumulative(group_noise_xs[0]));
            },
        }
        for (group_noise_xs, group_data_xs) |noise_x, data_x| {
            s.counting_table.splatPair(noise_x, data_x);
        }
        const is_shown: bool = groups_counted < pairs_shown_per_frame;
        if (is_shown) {
            const shown_rank: usize = groups_counted * group_size / pairs_shown_per_frame;
            const slot: usize = s.shown_pairs_taken % shown_pair_capacity;
            s.shown_noise_xs[slot] = group_noise_xs[shown_rank];
            s.shown_data_xs[slot] = group_data_xs[shown_rank];
            s.shown_pairs_taken += 1;
        }
    }
}

/// The network stopped by an error, kept to be drawn: nothing more is submitted.
fn stopTheNetwork(s: *State, err: anyerror) void {
    s.network_failure = @errorName(err);
}

/// The network stopped by an error known by its name alone - a job's, which lives in the job - the name copied into the
/// page's own buffer first: nothing more is submitted.
fn stopTheNetworkNamed(s: *State, failure_name: []const u8) void {
    const kept_length: usize = @min(failure_name.len, s.job_failure_buffer.len);
    @memcpy(s.job_failure_buffer[0..kept_length], failure_name[0..kept_length]);
    s.network_failure = s.job_failure_buffer[0..kept_length];
}

/// Whether the GPU's pipelines are all made - asked every frame: a pipe made in the background dispatches only then.
fn gpuIsReady(s: *State) bool {
    const pipe: *network.Pipe = if (s.gpu_pipe) |*made| made else return false;
    return pipe.pipelineProgress().isComplete();
}

/// STEPS PER BATCH, steered on the frames that passed while it was in flight: halved when one was late or the batch
/// took past four frames to come back; grown while it came back within two frames - natively as in a browser (the
/// plan's 9.9). zimrnum_fit grows a native batch only while every frame stays under 12.5 ms, but a display's frames
/// are 16.7 ms apart at 60 Hz: natively that left this page's batch at one step a frame. A frame the device's work
/// makes late halves the batch whichever rule grows it. Never past what one recording holds
/// (`network.mostStepsPerBatch`).
fn steerStepsPerBatch(s: *State) void {
    const a_frame_was_late: bool = s.batch_worst_frame_ms > dropped_frame_ms;
    const came_back_late: bool = s.last_batch_seconds > longest_batch_seconds;
    const has_room_to_grow: bool = s.last_batch_seconds <= batch_target_seconds;
    if (a_frame_was_late or came_back_late) {
        s.steps_per_batch = @max(s.steps_per_batch / 2, 1);
    } else if (has_room_to_grow) {
        s.steps_per_batch = @min(s.steps_per_batch * 2, network.mostStepsPerBatch(s.network_settings));
    }
}

/// A LANDED BATCH's LOSS: kept as the last - the chart's next point - and put in the readouts' ring over the oldest.
fn keepLoss(s: *State, loss: f32) void {
    s.network_loss = loss;
    s.recent_losses[s.next_recent_loss] = loss;
    s.next_recent_loss = (s.next_recent_loss + 1) % loss_average_batches;
    s.recent_loss_count = @min(s.recent_loss_count + 1, loss_average_batches);
}

/// THE LOSS THE READOUTS SHOW: the mean of the last batches' (`recent_losses`) - zero before the first lands.
fn averageLoss(s: *const State) f64 {
    const has_losses: bool = s.recent_loss_count > 0;
    if (!has_losses) {
        return 0.0;
    }
    var loss_sum: f64 = 0.0;
    for (s.recent_losses[0..s.recent_loss_count]) |loss| {
        loss_sum += loss;
    }
    return loss_sum / _f64(s.recent_loss_count);
}

/// Whether the network's field is whole: as many rows landed as its lines hold (`network.fieldLine`) - the chunks go
/// round the field in turn, on either machine, so by then every row has been read back at least once.
fn networkFieldIsWhole(s: *const State) bool {
    return s.field_rows_landed >= s.network_settings.fieldLineCount() * exact.columns;
}

/// The network's grid: the field's first lines, its velocities at h = 0.
fn networkGrid(s: *const State) []const f32 {
    return s.network_field[0..network.grid_rows];
}

/// Seconds since the network's run began: the learning chart's time.
fn runSeconds(s: *const State) f64 {
    return (z.wgpu.nowMs() - s.run_started_ms) / 1000.0;
}

/// THE NETWORK's MEASURES, each deterministic - no batch's draws in any: the field's gap to the exact one, RMS
/// weighted by where the dots are (`network.fieldGap`); the sampler's measure through the network's field - W1 of
/// fixed noises carried by the sampler's K steps (`particles.distanceAfterSteps`), Euler or, under a mean flow, jumps
/// as the sampler takes them - the number the bins would read without the ring's scatter; and under a mean flow the
/// same in ONE jump, through u(z, 1, 0): what one-step generation lands on (the plan's 9.8). With a training set on,
/// the share of the sampler's landings on the set's points (`particles.shareOnPoints`; V4).
const NetworkMeasures = struct {
    field_gap: f64,
    field_gap_near_the_data: f64,
    distance: f64,
    one_jump: ?f64,
    point_share: ?f64,
};

/// Whether the network learns a mean flow, iMF or MeanFlow, so its field holds the jumps' lines.
fn networkHasJumps(s: *const State) bool {
    return s.network_settings.method.isAMeanFlow();
}

/// The network's field for `steps`, as the sampler takes them - into `out_field`.
fn networkStepField(
    s: *const State,
    steps: particles.Steps,
    along: particles.Along,
    out_field: *particles.StepField,
) void {
    const jumps_are_wanted: bool = along == .average_velocity and networkHasJumps(s);
    if (jumps_are_wanted) {
        network.jumpFieldFromLines(&s.network_field, steps, out_field);
    } else {
        network.eulerFieldFromGrid(networkGrid(s), steps, out_field);
    }
}

fn measureTheNetwork(s: *State) NetworkMeasures {
    networkStepField(s, s.steps, s.along, &s.measure_field);
    const distance: f64 =
        particles.distanceAfterSteps(&s.measure_field, &s.measure_starts, &s.tables, &s.measure_scratch);
    // The landings stand sorted in the scratch until the one jump's take it.
    const point_share: ?f64 = if (s.field_is_training_set)
        particles.shareOnPoints(&s.training_set, &s.measure_scratch)
    else
        null;
    var one_jump: ?f64 = null;
    if (networkHasJumps(s)) {
        network.jumpFieldFromLines(&s.network_field, .one, &s.measure_field);
        one_jump = particles.distanceAfterSteps(&s.measure_field, &s.measure_starts, &s.tables, &s.measure_scratch);
    }
    const measures: NetworkMeasures = .{
        .field_gap = network.fieldGap(networkGrid(s), pairingTables(s)),
        .field_gap_near_the_data = network.fieldGapNearTheData(networkGrid(s), pairingTables(s)),
        .distance = distance,
        .one_jump = one_jump,
        .point_share = point_share,
    };
    return measures;
}

/// ONE POINT OF THE LEARNING CHART for the batch or job just landed, once the network's field is whole and the exact
/// answer it is measured against fresh: every `chart_stride`-th is kept, and when the room is full every other point
/// goes and the stride doubles - the whole run stays in view, in a room that never grows (zimrnum_fit's).
fn recordChartPoint(s: *State) void {
    const every_row_is_fresh: bool = s.tables.freshRowCount(s.mixture.version) == exact.time_rows;
    const can_measure: bool = networkFieldIsWhole(s) and every_row_is_fresh;
    if (!can_measure) {
        return;
    }
    s.landed_since_chart_point += 1;
    const is_kept: bool = s.landed_since_chart_point >= s.chart_stride;
    if (!is_kept) {
        return;
    }
    s.landed_since_chart_point = 0;
    const room_is_full: bool = s.chart_count == chart_room;
    if (room_is_full) {
        for (0..chart_room / 2) |kept_index| {
            s.chart_seconds[kept_index] = s.chart_seconds[2 * kept_index + 1];
            s.chart_gaps[kept_index] = s.chart_gaps[2 * kept_index + 1];
            s.chart_distances[kept_index] = s.chart_distances[2 * kept_index + 1];
            s.chart_gaps_near_the_data[kept_index] = s.chart_gaps_near_the_data[2 * kept_index + 1];
            s.chart_one_jumps[kept_index] = s.chart_one_jumps[2 * kept_index + 1];
            s.chart_losses[kept_index] = s.chart_losses[2 * kept_index + 1];
            s.chart_off_point_shares[kept_index] = s.chart_off_point_shares[2 * kept_index + 1];
        }
        s.chart_count = chart_room / 2;
        s.chart_stride *= 2;
    }
    const measures: NetworkMeasures = measureTheNetwork(s);
    s.chart_seconds[s.chart_count] = runSeconds(s);
    s.chart_gaps[s.chart_count] = @max(measures.field_gap, smallest_measure_shown);
    s.chart_distances[s.chart_count] = @max(measures.distance, smallest_measure_shown);
    s.chart_gaps_near_the_data[s.chart_count] = measures.field_gap_near_the_data;
    s.chart_losses[s.chart_count] = @max(averageLoss(s), smallest_measure_shown);
    if (measures.one_jump) |one_jump| {
        s.chart_one_jumps[s.chart_count] = @max(one_jump, smallest_measure_shown);
        s.chart_has_jumps = true;
    }
    if (measures.point_share) |point_share| {
        s.chart_off_point_shares[s.chart_count] = @max(1.0 - point_share, smallest_measure_shown);
        s.chart_has_point_shares = true;
    }
    s.chart_count += 1;
}

/// A SWITCH OF MACHINE marked on the learning chart, at the run's seconds - the first `most_switches_shown` of a run.
fn markSwitch(s: *State) void {
    const has_room: bool = s.switch_count < most_switches_shown;
    if (!has_room) {
        return;
    }
    s.switch_seconds[s.switch_count] = runSeconds(s);
    s.switch_count += 1;
}

/// THE STEPS A SECOND, renewed every `speed_window_seconds` from the steps of the batches landed meanwhile.
fn renewSpeed(s: *State, landed_steps: u32) void {
    s.speed_window_steps += landed_steps;
    const window_seconds: f64 = (z.wgpu.nowMs() - s.speed_window_start_ms) / 1000.0;
    const window_is_over: bool = window_seconds >= speed_window_seconds;
    if (!window_is_over) {
        return;
    }
    s.steps_per_second = @floatCast(_f64(s.speed_window_steps) / window_seconds);
    s.speed_window_steps = 0;
    s.speed_window_start_ms = z.wgpu.nowMs();
}

/// THE ROW OF THE TABLES THE CHORD's BACKGROUNDS LAND ON: the probe's chord end r, to the nearest row.
fn chordEndRow(s: *const State) usize {
    const position: f64 = (1.0 - s.probe_landing_time) * _f64(exact.step_rows);
    return @min(zm.roundi(usize, position), exact.step_rows);
}

/// Whether the probe's chord has moved to another step row since the last batch or job was sent - under a mean flow,
/// whose field holds the chord's lines: then the next one reads them first.
fn chordEndHasMoved(s: *const State, chord_end_row: u32) bool {
    return networkHasJumps(s) and chord_end_row != s.chord_end_row_sent;
}

/// THE CHORD's LINES in the `row_count` field rows from `first_row` that just landed, marked as read for the chord
/// ending on `chord_end_row`.
fn markChordLines(
    s: *State,
    first_row: u32,
    row_count: u32,
    chord_end_row: u32,
) void {
    const columns: u32 = _u32(exact.columns);
    // The chord's block lies between the jumps' and the triangle's (`network.fieldLine`): a chunk past it marks none.
    const chord_lines_end: u32 = network.first_chord_line + network.chord_lines;
    const line_end: u32 = @min((first_row + row_count) / columns, chord_lines_end);
    var line: u32 = @max(first_row / columns, network.first_chord_line);
    while (line < line_end) : (line += 1) {
        s.chord_line_end_rows[line - network.first_chord_line] = chord_end_row;
    }
}

/// Whether every chord line has landed once, for any chord's end: the network's u to r, whole if not yet current.
fn chordLinesHaveLanded(s: *const State) bool {
    for (s.chord_line_end_rows) |line_end_row| {
        if (line_end_row == no_chord_end_row) {
            return false;
        }
    }
    return true;
}

/// Whether every chord line was read for the chord's end as it is: the network's u to r, whole and current.
fn chordLinesAreFresh(s: *const State) bool {
    const chord_end_row: u32 = _u32(chordEndRow(s));
    for (s.chord_line_end_rows) |line_end_row| {
        if (line_end_row != chord_end_row) {
            return false;
        }
    }
    return true;
}

/// THE TRIANGLE's LINES in the `row_count` field rows from `first_row` that just landed - those holding its cells -
/// marked as read at the places of `version`.
fn markTriangleLines(
    s: *State,
    first_row: u32,
    row_count: u32,
    version: u32,
) void {
    const columns: u32 = _u32(exact.columns);
    const cell_lines_end: u32 = network.first_triangle_line + network.triangle_cell_lines;
    const line_end: u32 = @min((first_row + row_count) / columns, cell_lines_end);
    var line: u32 = @max(first_row / columns, network.first_triangle_line);
    while (line < line_end) : (line += 1) {
        s.triangle_line_versions[line - network.first_triangle_line] = version;
    }
}

/// Whether every cell of the triangle was read at its places as they are: its errors whole and current.
fn triangleIsFresh(s: *const State) bool {
    const has_places: bool = s.triangle_key != null;
    if (!has_places) {
        return false;
    }
    for (s.triangle_line_versions) |line_version| {
        if (line_version != s.triangle_version) {
            return false;
        }
    }
    return true;
}

/// THE NEXT BATCH ON THE GPU: the drawing's quantile table put on the pipe if the drawing has changed, the pairing the
/// dots', the panel's rate, the triangle's places, then `steps_per_batch` steps and the grid's next chunk recorded as
/// one submission (`network.Trainer.recordBatch`), the chunk, the loss and the last step's rows asked back. The frame
/// never waits for them.
fn submitBatch(s: *State, trainer: *network.Trainer) void {
    const table_is_fresh: bool = trainer.table_version != null and trainer.table_version.? == s.quantile_table.version;
    if (!table_is_fresh) {
        trainer.setTable(&s.quantile_table);
    }
    trainer.pairs_are_sorted = s.pairing == .sorted;
    trainer.pair_group_size = pairGroupSize(s);
    trainer.takeLiveSettings(s.network_settings);
    trainer.setTriangleStartPlaces(&s.triangle_start_places);
    const chord_end_row: u32 = _u32(chordEndRow(s));
    if (chordEndHasMoved(s, chord_end_row)) {
        trainer.next_chunk = network.first_chord_line * _u32(exact.columns) / trainer.chunk_rows;
    }
    trainer.chord_end_row = chord_end_row;
    s.chord_end_row_sent = chord_end_row;
    const chunk_read: u32 = trainer.recordBatch(s.steps_per_batch);
    var chunk_request: network.Pipe.RangeRequest(.acts) = trainer.network.requestFieldOutputs(s.gpa) catch |err| {
        stopTheNetwork(s, err);
        return;
    };
    var loss_request: network.LossRequest = trainer.requestLoss(s.gpa) catch |err| {
        chunk_request.discard();
        stopTheNetwork(s, err);
        return;
    };
    const rows_request: network.Pipe.RangeRequest(.acts) = trainer.requestStepRows(s.gpa) catch |err| {
        chunk_request.discard();
        loss_request.discard();
        stopTheNetwork(s, err);
        return;
    };
    s.batch = .{
        .chunk = chunk_read,
        .chord_end_row = chord_end_row,
        .triangle_version = s.triangle_version,
        .chunk_request = chunk_request,
        .loss_request = loss_request,
        .rows_request = rows_request,
        .steps = s.steps_per_batch,
        .submitted_ms = z.wgpu.nowMs(),
    };
    s.batch_worst_frame_ms = 0.0;
}

/// THE BATCH's READBACKS, polled every frame, each taken as it lands: the chunk straight into the network's grid, the
/// loss beside it, the last step's rows - every 16th kept for the board. Once all three have, the batch is done: its
/// steps counted, the next one steered.
fn collectBatch(s: *State) void {
    const batch: *Batch = if (s.batch) |*in_flight| in_flight else return;
    if (batch.chunk_request) |*request| {
        const chunk_rows: u32 = s.trainer.?.chunk_rows;
        const chunk_velocities: []f32 = s.network_field[batch.chunk * chunk_rows ..][0..chunk_rows];
        const chunk_has_landed: bool = network.collectChunk(request, chunk_velocities);
        if (chunk_has_landed) {
            batch.chunk_request = null;
            s.field_rows_landed +|= chunk_rows;
            markChordLines(s, batch.chunk * chunk_rows, chunk_rows, batch.chord_end_row);
            markTriangleLines(s, batch.chunk * chunk_rows, chunk_rows, batch.triangle_version);
        }
    }
    if (batch.loss_request) |*request| {
        var loss: f32 = undefined;
        const loss_has_landed: bool = request.collect(&loss);
        if (loss_has_landed) {
            keepLoss(s, loss);
            batch.loss_request = null;
        }
    }
    if (batch.rows_request) |*request| {
        const rows_have_landed: bool = request.collect(&s.step_row_inputs);
        if (rows_have_landed) {
            network.takeShownBatchRows(&s.step_row_inputs, &s.shown_batch_inputs);
            s.has_shown_batch = true;
            batch.rows_request = null;
        }
    }
    const batch_has_landed: bool = batch.chunk_request == null and batch.loss_request == null and
        batch.rows_request == null;
    if (!batch_has_landed) {
        return;
    }
    const landed_steps: u32 = batch.steps;
    s.network_steps += landed_steps;
    s.last_batch_seconds = @floatCast((z.wgpu.nowMs() - batch.submitted_ms) / 1000.0);
    s.batch = null;
    steerStepsPerBatch(s);
    recordChartPoint(s);
    renewSpeed(s, landed_steps);
}

/// STEPS PER JOB, steered so that a job lasts about two frames (zimrnum_fit's): the kernel has no clock, so a job is
/// timed from its submit to its landing - its steps doubled when it lands within one frame, halved past four.
fn steerStepsPerJob(s: *State) void {
    const landed_soon: bool = s.last_job_seconds < 0.5 * job_target_seconds;
    const landed_late: bool = s.last_job_seconds > 2.0 * job_target_seconds;
    if (landed_soon) {
        s.steps_per_job = @min(s.steps_per_job * 2, most_steps_per_job);
    } else if (landed_late) {
        s.steps_per_job = @max(s.steps_per_job / 2, 1);
    }
}

/// THE NEXT JOB ON THE CPU (`kernels.trainSteps`): `steps_per_job` steps of the panel's network - fresh from its seed
/// before the first job, else from the state the last one sent back, with its steps taken - on pairs made as the
/// dots' are, from the drawing as it is now; then the grid's next chunk read. A Web Worker runs it, or a thread
/// natively, or this thread where neither can be had (`jobs`).
fn submitJob(s: *State) void {
    const starts_fresh: bool = s.cpu_parameter_count == 0;
    const state_float_count: usize = if (starts_fresh) 0 else 3 * @as(usize, s.cpu_parameter_count);
    const state_byte_count: usize = state_float_count * @sizeOf(f32);
    @memcpy(s.job_payload[0..state_byte_count], sliceAsBytes(s.cpu_state[0..state_float_count]));
    // The knots in f32, as the GPU's trainer puts them on its pipe (`network.Trainer.setTable`).
    var knots: [target.quantile_knot_count]f32 = undefined;
    for (&knots, s.quantile_table.knots) |*knot, table_knot| {
        knot.* = @floatCast(table_knot);
    }
    const knot_bytes: []const u8 = sliceAsBytes(&knots);
    @memcpy(s.job_payload[state_byte_count..][0..knot_bytes.len], knot_bytes);
    const place_bytes: []const u8 = sliceAsBytes(&s.triangle_start_places);
    @memcpy(s.job_payload[state_byte_count + knot_bytes.len ..][0..place_bytes.len], place_bytes);
    const chord_end_row: u32 = _u32(chordEndRow(s));
    if (chordEndHasMoved(s, chord_end_row)) {
        s.cpu_next_chunk = network.first_chord_line * _u32(exact.columns) / network.cpu_chunk_rows;
    }
    s.chord_end_row_sent = chord_end_row;
    const header: kernels.TrainHeader = .{
        .step_count = s.steps_per_job,
        .settings = s.network_settings,
        .starts_fresh = starts_fresh,
        .steps_taken = s.cpu_steps_taken,
        .pairs_are_sorted = s.pairing == .sorted,
        .pair_group_size = pairGroupSize(s),
        .chunk = s.cpu_next_chunk,
        .chord_end_row = chord_end_row,
    };
    const payload: []const u8 = s.job_payload[0 .. state_byte_count + knot_bytes.len + place_bytes.len];
    s.job = kernels.registry.submit(s.gpa, kernels.trainSteps, header, payload) catch |err| {
        stopTheNetwork(s, err);
        return;
    };
    s.job_steps = s.steps_per_job;
    s.job_chord_end_row = chord_end_row;
    s.job_triangle_version = s.triangle_version;
    s.job_submitted_ms = z.wgpu.nowMs();
}

/// THE JOB's RESULT TAKEN IN: its head checked against the page's room, the state kept for the next job, the chunk's
/// velocities - already the page's, e - x - put in the network's grid at their place, the last step's shown rows and
/// the loss kept; then the job's steps counted and the next one steered.
fn takeJobResult(s: *State, result: []const u8) void {
    const head_byte_count: usize = @sizeOf(kernels.TrainResultHead);
    const has_head: bool = result.len >= head_byte_count;
    if (!has_head) {
        stopTheNetworkNamed(s, "ResultTooShort");
        return;
    }
    var head: kernels.TrainResultHead = undefined;
    @memcpy(asBytes(&head), result[0..head_byte_count]);
    const state_float_count: usize = 3 * @as(usize, head.parameter_count);
    const chunk_rows: usize = head.chunk_rows;
    const result_float_count: usize = kernels.resultFloatCount(head.parameter_count, chunk_rows);
    const chunk_end: usize = (@as(usize, head.chunk) + 1) * chunk_rows;
    const field_rows: usize = s.network_settings.fieldLineCount() * exact.columns;
    const chunk_is_on_the_field: bool = chunk_rows > 0 and chunk_end <= field_rows;
    const result_fits: bool = result.len == head_byte_count + result_float_count * @sizeOf(f32) and
        state_float_count <= s.cpu_state.len and chunk_is_on_the_field;
    if (!result_fits) {
        stopTheNetworkNamed(s, "ResultDoesNotFit");
        return;
    }
    const numbers: []const u8 = result[head_byte_count..];
    const state_byte_count: usize = state_float_count * @sizeOf(f32);
    @memcpy(sliceAsBytes(s.cpu_state[0..state_float_count]), numbers[0..state_byte_count]);
    const chunk_velocities: []f32 = s.network_field[chunk_end - chunk_rows .. chunk_end];
    const chunk_byte_count: usize = chunk_rows * @sizeOf(f32);
    @memcpy(sliceAsBytes(chunk_velocities), numbers[state_byte_count..][0..chunk_byte_count]);
    const shown_bytes: []u8 = sliceAsBytes(&s.shown_batch_inputs);
    @memcpy(shown_bytes, numbers[state_byte_count + chunk_byte_count ..][0..shown_bytes.len]);
    s.has_shown_batch = true;
    s.cpu_parameter_count = head.parameter_count;
    s.cpu_steps_taken = head.steps_taken;
    s.cpu_next_chunk = @intCast((head.chunk + 1) % (field_rows / chunk_rows));
    s.field_rows_landed +|= head.chunk_rows;
    markChordLines(s, head.chunk * head.chunk_rows, head.chunk_rows, s.job_chord_end_row);
    markTriangleLines(s, head.chunk * head.chunk_rows, head.chunk_rows, s.job_triangle_version);
    keepLoss(s, head.loss);
    s.network_steps += s.job_steps;
    s.last_job_seconds = @floatCast((z.wgpu.nowMs() - s.job_submitted_ms) / 1000.0);
    steerStepsPerJob(s);
    recordChartPoint(s);
    renewSpeed(s, s.job_steps);
}

/// THE JOB POLLED every frame, without waiting - the same whether a worker, a thread or this thread ran it - its
/// result taken once it has landed, and the job released, landed or failed, so that the next can go.
fn collectJob(s: *State) void {
    const landed: ?[]const u8 = s.job.pollInto(s.job_result) catch |err| {
        const job_error_name: []const u8 = s.job.errorName();
        const has_job_error_name: bool = job_error_name.len > 0;
        stopTheNetworkNamed(s, if (has_job_error_name) job_error_name else @errorName(err));
        s.job.deinit();
        return;
    };
    const result: []const u8 = landed orelse return;
    takeJobResult(s, result);
    s.job.deinit();
}

/// THE LEARNING CHART STARTED AFRESH with the network: the run's points kept as the run before - when it drew a line -
/// and the new run's time from now.
fn startTheChartAfresh(s: *State) void {
    const has_a_line: bool = s.chart_count >= 2;
    if (has_a_line) {
        s.previous_seconds = s.chart_seconds;
        s.previous_gaps = s.chart_gaps;
        s.previous_distances = s.chart_distances;
        s.previous_one_jumps = s.chart_one_jumps;
        s.previous_losses = s.chart_losses;
        s.previous_had_jumps = s.chart_has_jumps;
        s.previous_off_point_shares = s.chart_off_point_shares;
        s.previous_had_point_shares = s.chart_has_point_shares;
        s.previous_run_settings = s.chart_run_settings;
        s.previous_count = s.chart_count;
    }
    s.chart_has_jumps = false;
    s.chart_has_point_shares = false;
    s.chart_run_settings = s.network_settings;
    s.chart_count = 0;
    s.chart_stride = 1;
    s.landed_since_chart_point = 0;
    s.switch_count = 0;
    s.run_started_ms = z.wgpu.nowMs();
}

/// THE NETWORK RELEASED FOR A FRESH START: its trainer on the GPU and its state on the CPU - the next job starts
/// afresh - its field - emptied, so that its choice waits for the new network's every chunk, the triangle's lines
/// with it - its batch on the board, its steps, its loss chart, and the steering of batches and jobs, as a new shape
/// holds other ones.
fn releaseTheNetwork(s: *State) void {
    if (s.state_request) |*request| {
        request.discard();
    }
    s.state_request = null;
    if (s.trainer) |*trainer| {
        trainer.deinit();
    }
    s.trainer = null;
    s.cpu_parameter_count = 0;
    s.cpu_steps_taken = 0;
    s.cpu_next_chunk = 0;
    s.steps_per_job = 1;
    s.network_field = @splat(0.0);
    s.field_rows_landed = 0;
    s.chord_line_end_rows = @splat(no_chord_end_row);
    s.chord_end_row_sent = no_chord_end_row;
    s.triangle_line_versions = @splat(no_triangle_version);
    s.has_shown_batch = false;
    s.network_steps = 0;
    s.network_loss = 0.0;
    s.recent_loss_count = 0;
    s.next_recent_loss = 0;
    s.steps_per_batch = 1;
    startTheChartAfresh(s);
}

/// NEW SETTINGS FOR THE NETWORK, if the kit can hold their shape: a fresh network with them, once no work is in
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

/// CPU TO GPU, once the job in flight has landed and the GPU's pipelines are made: the GPU's trainer - made if there is
/// none - takes the state the last job sent back (`putState`) with its steps taken, and reads on from the CPU's next
/// chunk. Before the first job has landed there is no state, and the GPU starts afresh, as the CPU would have.
fn takeTheGpu(s: *State) void {
    const gpu_is_ready: bool = gpuIsReady(s);
    if (!gpu_is_ready) {
        return;
    }
    if (s.trainer == null) {
        const most_rows: u32 = network.most_chunk_rows;
        s.trainer = network.Trainer.init(s.gpa, &s.gpu_pipe.?, s.network_settings, most_rows) catch |err| {
            stopTheNetwork(s, err);
            return;
        };
    }
    const trainer: *network.Trainer = &s.trainer.?;
    const parameter_count: usize = s.cpu_parameter_count;
    const carries_the_state: bool = parameter_count > 0;
    if (carries_the_state) {
        // A new shape starts the network afresh on both machines (`releaseTheNetwork`): a trainer kept from before is
        // always the shape the CPU trains.
        const shapes_agree: bool = parameter_count == trainer.network.param_count;
        assertf(shapes_agree, @src(), "the CPU's {d} parameters onto the GPU's {d}", .{
            parameter_count,
            trainer.network.param_count,
        });
        trainer.network.putState(.{
            .weights = s.cpu_state[0..parameter_count],
            .first_moments = s.cpu_state[parameter_count..][0..parameter_count],
            .second_moments = s.cpu_state[2 * parameter_count ..][0..parameter_count],
            .step_count = s.cpu_steps_taken,
        });
        // The two machines read chunks of different sizes: the GPU goes on from the chunk holding the CPU's next row.
        const next_field_row: u32 = s.cpu_next_chunk * network.cpu_chunk_rows;
        trainer.next_chunk = (next_field_row / trainer.chunk_rows) % trainer.chunkCount();
    }
    s.machine = .gpu;
    markSwitch(s);
}

/// GPU TO CPU, once the batch in flight has landed: the GPU's state asked back (`requestState`) into the page's - the
/// weights, both moments and the steps taken - and once it has landed, the next job goes on from it and from the
/// GPU's next chunk. With no network on the GPU yet there is nothing to hand over.
fn takeTheCpu(s: *State) void {
    const trainer: *network.Trainer = if (s.trainer) |*made| made else {
        s.machine = .cpu;
        return;
    };
    if (s.state_request == null) {
        s.state_request = trainer.network.requestState(s.gpa) catch |err| {
            stopTheNetwork(s, err);
            return;
        };
    }
    const parameter_count: usize = trainer.network.param_count;
    var state: kit_mlp.TrainingState = .{
        .weights = s.cpu_state[0..parameter_count],
        .first_moments = s.cpu_state[parameter_count..][0..parameter_count],
        .second_moments = s.cpu_state[2 * parameter_count ..][0..parameter_count],
        .step_count = 0,
    };
    const state_has_landed: bool = s.state_request.?.collect(&state);
    if (!state_has_landed) {
        return;
    }
    s.state_request = null;
    s.cpu_parameter_count = @intCast(parameter_count);
    s.cpu_steps_taken = state.step_count;
    s.cpu_next_chunk = trainer.next_chunk * trainer.chunk_rows / network.cpu_chunk_rows;
    s.machine = .cpu;
    markSwitch(s);
}

/// THE TOGGLE (the plan's G9, zimrnum_fit's shape): the machine the panel asks for takes the network over once the
/// work in flight has landed - its weights, both moments and its steps handed across, so that it learns on as if
/// nothing had changed. Nothing is submitted while a switch is under way (`trainTheNetwork`), so no step is lost on
/// either side. A toggle turned back before the GPU's state has landed gives the request up: the GPU trains on, and a
/// later switch asks again - never for a state some batches old.
fn switchMachines(s: *State) void {
    const switch_is_pending: bool = s.wanted_machine != s.machine;
    if (!switch_is_pending) {
        if (s.state_request) |*request| {
            request.discard();
            s.state_request = null;
        }
        return;
    }
    switch (s.wanted_machine) {
        .gpu => takeTheGpu(s),
        .cpu => takeTheCpu(s),
    }
}

/// THE START's HAND-OVER (the plan's 9.9, D27): the page trains on the CPU from its first frame - a job needs no
/// pipelines - and asks for the GPU by itself the first time the GPU's pipelines are all made, the network handed over
/// as the toggle hands it (`switchMachines`). Once only, and never after the visitor has chosen a machine.
fn takeTheGpuOnceReady(s: *State) void {
    const is_ready_to_hand_over: bool = s.start_hand_over_is_due and gpuIsReady(s);
    if (!is_ready_to_hand_over) {
        return;
    }
    s.start_hand_over_is_due = false;
    s.wanted_machine = .gpu;
}

/// THE NEXT BATCH ON THE GPU, once its pipelines are made: its trainer made first if there is none - a fresh network
/// for the settings.
fn submitToTheGpu(s: *State) void {
    const gpu_is_ready: bool = gpuIsReady(s);
    if (!gpu_is_ready) {
        return;
    }
    if (s.trainer == null) {
        const most_rows: u32 = network.most_chunk_rows;
        s.trainer = network.Trainer.init(s.gpa, &s.gpu_pipe.?, s.network_settings, most_rows) catch |err| {
            stopTheNetwork(s, err);
            return;
        };
    }
    submitBatch(s, &s.trainer.?);
}

/// THE NETWORK TRAINED (the plan's 4.8) on the machine the panel chose: the work in flight collected - the GPU's batch,
/// the CPU's job; once none is in flight, a fresh start or a switch of machines made, then the next batch or job
/// submitted, unless paused. Always under way, as counting is, so that a switch to the network's field finds it
/// learned.
fn trainTheNetwork(s: *State) void {
    collectBatch(s);
    collectJob(s);
    const has_stopped: bool = s.network_failure != null;
    const work_is_in_flight: bool = s.batch != null or s.job.inFlight();
    if (has_stopped or work_is_in_flight) {
        return;
    }
    if (s.network_fresh_start_due) {
        releaseTheNetwork(s);
        s.network_fresh_start_due = false;
    }
    takeTheGpuOnceReady(s);
    switchMachines(s);
    const switch_is_pending: bool = s.wanted_machine != s.machine;
    if (s.network_paused or switch_is_pending) {
        return;
    }
    switch (s.machine) {
        .cpu => submitJob(s),
        .gpu => submitToTheGpu(s),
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
    const set_floor: f64 = particles.noiseFloor(&s.tables, s.generator.random(), &s.readout_scratch);
    s.floor_sum += set_floor;
    s.floor_square_sum += set_floor * set_floor;
    s.floor_count += 1;
}

/// THE FIELD THE DOTS READ, made from its source: the exact answer for the pairing, along the velocity or the average
/// velocity; or the counts, or the network's grid, along the velocity alone.
fn makeTheField(s: *State) void {
    switch (s.source) {
        .exact => particles.fieldFromExact(pairingTables(s), s.steps, s.along, &s.field),
        .counted => counting.eulerFieldFromCounts(&s.counting_table, s.steps, &s.field),
        .network => networkStepField(s, s.steps, s.along, &s.field),
    }
}

/// THE NOISE THE STEPS WILL CARRY (the plan's 10.4.2): the slider's, where the panel offers noise for the sampler it
/// wants (`choices.noiseIsOffered`: Euler's); under jumps none - the slider keeps its place for when it is offered
/// again.
fn wantedNoiseScale(s: *const State) f64 {
    const noise_is_offered: bool = choices.noiseIsOffered(s.wanted_along);
    return if (noise_is_offered) s.wanted_noise_scale else 0.0;
}

/// R8's LINES KEPT AS THE RUN BEFORE as the pairs change (the plan's 10.7): the counted line, and the network's where
/// it had one, with the pairing and B they were measured under - once R8 has measured anything.
fn keepR8AsTheRunBefore(s: *State) void {
    if (!s.r8_has_measured) {
        return;
    }
    s.r8_previous_counted_distances = s.r8_counted_distances;
    s.r8_previous_network_distances = s.r8_network_distances;
    s.r8_previous_has_network = s.r8_has_network;
    s.r8_previous_pairing = s.pairing;
    s.r8_previous_minibatch_size_index = s.minibatch_size_index;
    s.r8_has_previous = true;
}

/// THE CLOUD RUN (the plan's 4.6): started once every exact row has been computed for the drawing - before that, rows
/// hold no numbers - and started afresh when the panel wants another sampler, noise, source or pairing, as the
/// landings belong to the old one; its field made again whenever its source has changed - an exact row refreshed, or a
/// frame counted; every particle advanced to `now_seconds`; the landings read every few frames, with the order they
/// kept.
fn runTheCloud(s: *State, rows_have_changed: bool, now_seconds: f64) void {
    const every_row_is_computed: bool = s.tables.freshRowCount(s.mixture.version) == exact.time_rows;
    const wanted_noise_scale: f64 = wantedNoiseScale(s);
    const sampler_is_wanted_otherwise: bool = s.wanted_steps != s.steps or s.wanted_along != s.along or
        wanted_noise_scale != s.noise_scale;
    const pairs_are_wanted_otherwise: bool = s.wanted_pairing != s.pairing or
        s.wanted_minibatch_size_index != s.minibatch_size_index;
    const field_is_wanted_otherwise: bool = s.wanted_source != s.source or pairs_are_wanted_otherwise;
    const cloud_is_wanted_otherwise: bool = sampler_is_wanted_otherwise or field_is_wanted_otherwise;
    const is_time_to_start: bool = !s.cloud_has_started and every_row_is_computed;
    const is_time_to_restart: bool = s.cloud_has_started and cloud_is_wanted_otherwise;
    // A counted or learned field moves every frame: the counts fade and fill, the network's chunks land.
    const source_keeps_learning: bool = s.source == .counted or s.source == .network;
    const field_has_changed: bool = rows_have_changed or source_keeps_learning;
    if (is_time_to_start or is_time_to_restart) {
        // The other pairs' counts would linger for the memory's seconds: count afresh - R8's lines kept as the run
        // before.
        if (pairs_are_wanted_otherwise) {
            s.counting_table.clear();
            keepR8AsTheRunBefore(s);
        }
        s.steps = s.wanted_steps;
        s.along = s.wanted_along;
        s.noise_scale = wanted_noise_scale;
        s.source = s.wanted_source;
        s.pairing = s.wanted_pairing;
        s.minibatch_size_index = s.wanted_minibatch_size_index;
        makeTheField(s);
        s.cloud.restart(&s.field, s.noise_scale, s.generator.random(), now_seconds);
        s.cloud_has_started = true;
        // The worst frame since the sampler changed, as zimrnum_fit's since its box changed: a hitch before the
        // change says nothing about this sampler.
        s.worst_frame_ms = 0.0;
    } else if (s.cloud_has_started and field_has_changed) {
        makeTheField(s);
    }
    if (!s.cloud_has_started) {
        return;
    }
    s.cloud.advance(&s.field, s.noise_scale, s.generator.random(), now_seconds);
    s.frames_since_readout += 1;
    const is_time_to_read: bool = s.frames_since_readout >= frames_per_readout;
    if (is_time_to_read) {
        particles.readLandings(&s.cloud.landings, &s.tables, &s.readout_scratch, &s.readout);
        s.rank_correlation = particles.rankCorrelation(&s.cloud.landings, &s.rank_room);
        // With a training set, the landings - left sorted in the scratch - against the drawing itself too, and their
        // share on the set's points (V4); before the floor's draws take the scratch.
        const landed_count: usize = s.cloud.landings.count;
        const can_read_the_set: bool = s.field_is_training_set and landed_count > 0;
        if (can_read_the_set) {
            const sorted_landings: []const f64 = s.readout_scratch[0..landed_count];
            s.readout_drawing_distance = particles.distanceToDrawing(sorted_landings, &s.drawing_end_row);
            s.readout_point_share = particles.shareOnPoints(&s.training_set, sorted_landings);
        }
        measureTheFloor(s);
        switch (s.source) {
            .exact => {},
            .counted => s.field_gap = counting.fieldGap(&s.counting_table, pairingTables(s)),
            .network => s.field_gap = network.fieldGap(networkGrid(s), pairingTables(s)),
        }
        s.frames_since_readout = 0;
    }
}

/// A LEARNED FIELD: the counts', or the network's - stepped by Euler, or under a mean flow by its jumps.
const LearnedSource = enum { counted, network, network_jumps };

/// THE SAMPLER's MEASURE AT EVERY K for a learned field, by Euler, into `out_distances`; against the drawing's own
/// exact row.
fn learnedDistancesOverSteps(
    s: *State,
    source: LearnedSource,
    out_distances: *[particles.step_choice_count]f64,
) void {
    for (out_distances, 0..) |*distance, choice_index| {
        const steps: particles.Steps = @fromBackingInt(@intCast(choice_index));
        switch (source) {
            .counted => counting.eulerFieldFromCounts(&s.counting_table, steps, &s.measure_field),
            .network => network.eulerFieldFromGrid(networkGrid(s), steps, &s.measure_field),
            .network_jumps => network.jumpFieldFromLines(&s.network_field, steps, &s.measure_field),
        }
        distance.* = particles.distanceAfterSteps(&s.measure_field, &s.measure_starts, &s.tables, &s.measure_scratch);
    }
}

/// R8 REFRESHED (the plan's S3c, 9.8), at most `r8_refresh_ms` apart and once every exact row is fresh: the measure at
/// every K for the exact field's Euler steps - the best any field learned by flow matching can do at K steps - for the
/// counts and, once its field is whole, for the network. Its cost kept for the workings line.
fn refreshR8(s: *State) void {
    const now_ms: f64 = z.wgpu.nowMs();
    const every_row_is_fresh: bool = s.tables.freshRowCount(s.mixture.version) == exact.time_rows;
    const is_due: bool = !s.r8_has_measured or now_ms - s.r8_refreshed_ms >= r8_refresh_ms;
    if (!every_row_is_fresh or !is_due) {
        return;
    }
    particles.exactDistancesOverSteps(
        pairingTables(s),
        &s.tables,
        .velocity,
        &s.measure_starts,
        &s.measure_field,
        &s.measure_scratch,
        &s.r8_exact_distances,
    );
    learnedDistancesOverSteps(s, .counted, &s.r8_counted_distances);
    s.r8_has_network = networkFieldIsWhole(s);
    if (s.r8_has_network) {
        learnedDistancesOverSteps(s, .network, &s.r8_network_distances);
    }
    s.r8_has_network_jumps = s.r8_has_network and networkHasJumps(s);
    if (s.r8_has_network_jumps) {
        learnedDistancesOverSteps(s, .network_jumps, &s.r8_network_jump_distances);
    }
    s.r8_has_measured = true;
    s.r8_refreshed_ms = z.wgpu.nowMs();
    s.r8_cost_ms = s.r8_refreshed_ms - now_ms;
}

/// THE FRAMES: their time averaged, the worst gap since the cloud started, and the worst while the GPU's batch is in
/// flight - what steers the batch (`steerStepsPerBatch`).
fn measureFrame(s: *State, frame_seconds: f32) void {
    const frame_ms: f32 = frame_seconds * 1000.0;
    s.average_frame_ms = lerp(s.average_frame_ms, frame_ms, frame_average_rate);
    if (s.cloud_has_started) {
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
    /// THE RESULT AREA (the plan's 9.9, D26): its own window above the panel when the page is wide, so the map and the
    /// landing's numbers stay in view while the panel scrolls; none on a phone, where they lead the panel instead.
    results_position: ?Vec2,
    results_size: Vec2,
    panel_position: Vec2,
    panel_size: Vec2,
    panel_characters: f32,
    /// A phone's: its drawing strip is wider, for a finger.
    is_narrow: bool,
};

/// THE RESULT AREA's HEIGHT for a panel `panel_width` wide: the map's square - `map_share` of the width - a line of
/// heading and the window's padding above and below it, and the cumulative gap's plot with its name.
fn resultsHeight(panel_width: f32) f32 {
    return map_share * panel_width + results_extra_height + gap_label_height + gap_plot_height;
}

/// Wide, the board on the left, and on the right the result area over the panel; narrow (a phone), the board on top
/// and the panel under it, the result area its first rows.
fn pageLayout(viewport_width: f32, viewport_height: f32) Layout {
    const margin: f32 = 8.0;
    const is_narrow: bool = ui.Ui.isNarrow(viewport_width);
    if (is_narrow) {
        const board_height: f32 = viewport_height * narrow_board_share;
        const panel_width: f32 = viewport_width - 2.0 * margin;
        const narrow_layout: Layout = .{
            .board_position = .{ margin, margin },
            .board_size = .{ viewport_width - 2.0 * margin, board_height },
            .results_position = null,
            .results_size = .{ panel_width, resultsHeight(panel_width) },
            .panel_position = .{ margin, board_height + 2.0 * margin },
            .panel_size = .{ panel_width, viewport_height - board_height - 3.0 * margin },
            .panel_characters = 30.0,
            .is_narrow = true,
        };
        return narrow_layout;
    }
    const panel_width: f32 = @min(460.0, viewport_width * 0.34);
    const results_height: f32 = resultsHeight(panel_width);
    const panel_x: f32 = viewport_width - panel_width - margin;
    const panel_y: f32 = 2.0 * margin + results_height;
    const wide_layout: Layout = .{
        .board_position = .{ margin, margin },
        .board_size = .{ viewport_width - panel_width - 3.0 * margin, viewport_height - 2.0 * margin },
        .results_position = .{ panel_x, margin },
        .results_size = .{ panel_width, results_height },
        .panel_position = .{ panel_x, panel_y },
        .panel_size = .{ panel_width, @max(0.0, viewport_height - panel_y - margin) },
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

/// A VELOCITY's COLOUR - v's or u's: warm where it is positive, the paths rising to the right, cool where they sink,
/// full at `velocity_scale`.
fn flowColor(velocity: f64) Color {
    const paths_rise: bool = velocity > 0.0;
    var flow: Color = if (paths_rise) z.colors.amber_400 else z.colors.sky_400;
    const speed_share: f64 = @min(@abs(velocity) / velocity_scale, 1.0);
    flow.a = @round(background_alpha * speed_share);
    return flow;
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
        .velocity => return flowColor(velocity),
        // The chord's backgrounds come from the chord's own rows (`chordRowColors`); none is never drawn.
        .average_velocity, .landing, .stretch, .network_error, .none => return .{ .r = 0, .g = 0, .b = 0, .a = 0 },
    }
}

/// THE EXACT CHORD ALONG EDGE ROW `edge_index`, the exact field's for the pairing: at each column, the chord from
/// (t_j, z) back to r - row `end_row_index` - where the path is then, Z (`exact.rowLandings`, one walk a row), and from
/// it u = (z - Z) / (t_j - r) and the stretch A = p_t(z) / p_r(Z). Where the row's time is at or before r, r is the
/// row's own time - the boundary: u is v and A is 1 - so every cell has an answer.
fn exactChordRow(
    tables: *const exact.Tables,
    edge_index: usize,
    end_row_index: usize,
    out_velocities: *[exact.columns]f64,
    out_stretches: *[exact.columns]f64,
) void {
    const row: *const exact.Row = &tables.rows[edge_index];
    const is_at_or_before_the_end: bool = edge_index >= end_row_index;
    if (is_at_or_before_the_end) {
        out_velocities.* = row.velocities;
        out_stretches.* = @splat(1.0);
        return;
    }
    var landings: [exact.columns]f64 = undefined;
    exact.rowLandings(row, &tables.rows[end_row_index], &landings);
    const chord_length: f64 = exact.rowTime(edge_index) - exact.rowTime(end_row_index);
    const end_densities: *const [exact.columns]f64 = &tables.rows[end_row_index].densities;
    for (out_velocities, out_stretches, landings, row.densities, 0..) |*velocity, *stretch, landing, density, column| {
        velocity.* = (exact.columnX(column) - landing) / chord_length;
        const landing_density: f64 = particles.readColumns(end_densities, landing);
        const has_landing_density: bool = landing_density > 0.0;
        stretch.* = if (has_landing_density) density / landing_density else stretch_full_scale;
    }
}

/// THE NETWORK's CHORD ALONG EDGE ROW `edge_index`, into `out_velocities` and `out_stretches` - or false where the
/// network has none: under a mean flow, its chord lines (`network.fieldLine`) before r, its own velocity at and after
/// r - u is v there - once every chord line has landed (after a move of r, the lines read for the old one stand until
/// they are read again, which is next); under flow matching, which learns no jump, false. The edge row at t = 0 takes
/// the last step row's, as the network's background does. Its stretch from the identity of the jump's landing,
/// Z = z - (t - r) u: A = dZ/dz = 1 - (t - r) du/dz, du/dz by differences across the columns.
fn networkChordRow(
    s: *const State,
    edge_index: usize,
    end_row_index: usize,
    out_velocities: *[exact.columns]f64,
    out_stretches: *[exact.columns]f64,
) bool {
    const every_chord_line_has_landed: bool = chordLinesHaveLanded(s);
    if (!networkHasJumps(s) or !every_chord_line_has_landed) {
        return false;
    }
    const step_row: usize = @min(edge_index, exact.step_rows - 1);
    const is_at_or_before_the_end: bool = edge_index >= end_row_index;
    const line: usize = if (is_at_or_before_the_end) step_row else network.first_chord_line + step_row;
    const line_velocities: []const f32 = s.network_field[line * exact.columns ..][0..exact.columns];
    for (out_velocities, line_velocities) |*velocity, line_velocity| {
        velocity.* = line_velocity;
    }
    if (is_at_or_before_the_end) {
        out_stretches.* = @splat(1.0);
        return true;
    }
    const chord_length: f64 = exact.rowTime(edge_index) - exact.rowTime(end_row_index);
    for (out_stretches, 0..) |*stretch, column| {
        const below: usize = column -| 1;
        const above: usize = @min(column + 1, exact.columns - 1);
        const place_rise: f64 = (out_velocities[above] - out_velocities[below]) /
            (exact.columnX(above) - exact.columnX(below));
        stretch.* = 1.0 - chord_length * place_rise;
    }
    return true;
}

/// ONE EDGE ROW OF THE CHORD's BACKGROUNDS (the plan's 9.6), into `out_colors`: the chord back to the probe's r from
/// every point of the row, r clamped to the row's own time - the network's where the dots read it and it has one
/// (`networkChordRow`), the exact field's otherwise (`exactChordRow`): u, coloured as a velocity; the landing it
/// predicts, x_hat = z - t_j u, by its rank in the drawing; the stretch A, plum stretched and teal squeezed on a log
/// scale - so moving r sweeps the board between the denoiser's blur (r = 1) and the transport (r = 0). And the
/// network's error, |u_network - u_exact|, in rose, dimmed where p_t is small; under flow matching, whose network has
/// no u, its velocity's error, r at the cell's own time.
fn chordRowColors(
    s: *const State,
    edge_index: usize,
    largest_density: f64,
    out_colors: *[exact.columns]Color,
) void {
    const tables: *const exact.Tables = pairingTables(s);
    const end_row_index: usize = chordEndRow(s);
    const row_time: f64 = exact.rowTime(edge_index);
    const drawing_row: *const exact.Row = &tables.rows[exact.step_rows];
    const row_densities: *const [exact.columns]f64 = &tables.rows[edge_index].densities;
    var exact_velocities: [exact.columns]f64 = undefined;
    var exact_stretches: [exact.columns]f64 = undefined;
    var network_velocities: [exact.columns]f64 = undefined;
    var network_stretches: [exact.columns]f64 = undefined;
    const shows_the_network: bool = s.source == .network or s.background == .network_error;
    const has_network_chord: bool = shows_the_network and
        networkChordRow(s, edge_index, end_row_index, &network_velocities, &network_stretches);
    // Without a chord, the network's error is its velocity's: the exact field's taken with r at every cell's own time
    // - the chord's end put on the first row, so every row is at or after it and u is v.
    const compares_velocities: bool = !has_network_chord and s.background == .network_error;
    const exact_end_row: usize = if (compares_velocities) 0 else end_row_index;
    exactChordRow(tables, edge_index, exact_end_row, &exact_velocities, &exact_stretches);
    if (compares_velocities) {
        const step_row: usize = @min(edge_index, exact.step_rows - 1);
        for (&network_velocities, s.network_field[step_row * exact.columns ..][0..exact.columns]) |*velocity, grid| {
            velocity.* = grid;
        }
    }
    const reads_the_network: bool = s.source == .network and has_network_chord;
    const velocities: *const [exact.columns]f64 = if (reads_the_network) &network_velocities else &exact_velocities;
    const stretches: *const [exact.columns]f64 = if (reads_the_network) &network_stretches else &exact_stretches;
    for (out_colors, velocities, stretches, 0..) |*color, average_velocity, stretch, column_index| {
        const place: f64 = exact.columnX(column_index);
        color.* = switch (s.background) {
            .average_velocity => flowColor(average_velocity),
            .landing => landing_color: {
                const foot: f64 = place - row_time * average_velocity;
                var foot_color: Color = rankColor(particles.readColumns(&drawing_row.cumulatives, foot));
                foot_color.a = @round(background_alpha);
                break :landing_color foot_color;
            },
            .stretch => stretch_color: {
                const is_stretched: bool = stretch >= 1.0;
                var stretch_tint: Color = if (is_stretched) jvp_color else squeeze_color;
                const stretch_share: f64 = @min(@abs(log10(@max(stretch, 1.0e-6))) / log10(stretch_full_scale), 1.0);
                stretch_tint.a = @round(background_alpha * stretch_share);
                break :stretch_color stretch_tint;
            },
            .network_error => error_color: {
                const network_error: f64 = @abs(network_velocities[column_index] - exact_velocities[column_index]);
                const error_share: f64 = @min(network_error / network_error_scale, 1.0);
                const mass_share: f64 = sqrt(row_densities[column_index] / largest_density);
                var error_tint: Color = network_error_color;
                error_tint.a = @round(background_alpha * error_share * mass_share);
                break :error_color error_tint;
            },
            .density, .velocity, .none => .{ .r = 0, .g = 0, .b = 0, .a = 0 },
        };
    }
}

/// ONE STEP ROW OF THE FIELD THE DOTS READ, its density and its velocity at every column: the exact answer's for the
/// pairing, the counts', or the network's velocity - over the exact density, as a network learns no density; under
/// minibatch OT, which has none, over the counted one, its pairs counted alike (D39).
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
            if (pairingHasClosedForm(s)) {
                out_densities.* = pairingTables(s).rows[row_index].densities;
            } else {
                counting.rowDensities(&s.counting_table, row_index, out_densities);
            }
            const grid_row: *const [exact.columns]f32 = s.network_field[row_index * exact.columns ..][0..exact.columns];
            for (out_velocities, grid_row) |*velocity, grid_velocity| {
                velocity.* = grid_velocity;
            }
        },
    }
}

/// ONE EDGE ROW OF THE BACKGROUND's GRID, its density and velocity at every column: step row `edge_index` of the
/// source (`sourceRow`), and past the last, the data's row at t = 0 - the exact answer's own, where the source has
/// one; the counts and the network keep none, and their last step row stands in for it, as it does for the dots.
fn backgroundEdgeRow(
    s: *const State,
    edge_index: usize,
    out_densities: *[exact.columns]f64,
    out_velocities: *[exact.columns]f64,
) void {
    const is_a_step_row: bool = edge_index < exact.step_rows;
    if (is_a_step_row) {
        sourceRow(s, edge_index, out_densities, out_velocities);
        return;
    }
    switch (s.source) {
        .exact => {
            out_densities.* = pairingTables(s).rows[exact.step_rows].densities;
            out_velocities.* = pairingTables(s).rows[exact.step_rows].velocities;
        },
        .counted, .network => sourceRow(s, exact.step_rows - 1, out_densities, out_velocities),
    }
}

/// ONE EDGE ROW OF THE BACKGROUND's COLOURS, into `out_colors`: the chord's backgrounds from the chord's rows
/// (`chordRowColors`), the density and the velocity from the source's (`backgroundEdgeRow`, `backgroundColor`).
fn edgeRowColors(
    s: *const State,
    edge_index: usize,
    largest_density: f64,
    out_colors: *[exact.columns]Color,
) void {
    const is_a_chord_background: bool = switch (s.background) {
        .average_velocity, .landing, .stretch, .network_error => true,
        .density, .velocity, .none => false,
    };
    if (is_a_chord_background) {
        chordRowColors(s, edge_index, largest_density, out_colors);
        return;
    }
    var densities: [exact.columns]f64 = undefined;
    var velocities: [exact.columns]f64 = undefined;
    backgroundEdgeRow(s, edge_index, &densities, &velocities);
    for (out_colors, densities, velocities) |*color, density, velocity| {
        color.* = backgroundColor(s.background, density, largest_density, velocity);
    }
}

/// Whether the board's background is drawn: any but none where the pairs have a closed form; under minibatch OT the
/// density and the velocity alone, the source's own - the chord's layers are worked out from the exact answer (D39).
fn backgroundIsDrawn(s: *const State) bool {
    const reads_the_source: bool = s.background == .density or s.background == .velocity;
    return s.background != .none and (reads_the_source or pairingHasClosedForm(s));
}

/// THE BOARD's BACKGROUND (the plan's 4.2, 9.9): the field the dots read, behind them, drawn smooth - each patch
/// between two edge rows' times and two columns' places takes the colours of its four corners (`backgroundColor`),
/// which the device blends across it, so the 64 rows shade into one another rather than standing as stripes (D28). A
/// patch whose four corners show nothing is not drawn. The edge rows are read twice, once for the largest density
/// and once to draw, two at a time rather than all held at once.
fn drawBackgroundCells(u: ui.Ui, s: *const State, draw_list: *ui.DrawList) void {
    var densities: [exact.columns]f64 = undefined;
    var velocities: [exact.columns]f64 = undefined;
    var largest_density: f64 = 0.0;
    for (0..exact.time_rows) |edge_index| {
        backgroundEdgeRow(s, edge_index, &densities, &velocities);
        for (densities) |density| {
            largest_density = @max(largest_density, density);
        }
    }
    const has_mass: bool = largest_density > 0.0;
    if (!has_mass) {
        return;
    }
    // The corners in pixels: a column's place, a higher place a smaller pixel; an edge row's time, t_j = 1 - j / 64.
    var column_pixels: [exact.columns]f32 = undefined;
    for (&column_pixels, 0..) |*column_pixel, column_index| {
        column_pixel.* = s.board_plot_state.plotToPixels(.{ 0.0, exact.columnX(column_index) })[1];
    }
    var left_edge_colors: [exact.columns]u32 = undefined;
    var right_edge_colors: [exact.columns]u32 = undefined;
    var right_edge_alphas: [exact.columns]u8 = undefined;
    var left_edge_alphas: [exact.columns]u8 = undefined;
    var edge_colors: [exact.columns]Color = undefined;
    for (0..exact.time_rows) |edge_index| {
        edgeRowColors(s, edge_index, largest_density, &edge_colors);
        for (&left_edge_colors, &left_edge_alphas, edge_colors) |*wire, *alpha, color| {
            wire.* = color.toWire();
            alpha.* = color.a;
        }
        // The first edge row is t = 1, the board's right edge: each later one is the left edge of a patch whose right
        // edge is the row before.
        const has_a_patch_to_the_right: bool = edge_index > 0;
        if (has_a_patch_to_the_right) {
            const right_pixel: f32 = s.board_plot_state.plotToPixels(.{ exact.rowTime(edge_index - 1), 0.0 })[0];
            const left_pixel: f32 = s.board_plot_state.plotToPixels(.{ exact.rowTime(edge_index), 0.0 })[0];
            for (0..exact.columns - 1) |column_index| {
                const above: usize = column_index + 1;
                const shows_nothing: bool = right_edge_alphas[column_index] == 0 and right_edge_alphas[above] == 0 and
                    left_edge_alphas[column_index] == 0 and left_edge_alphas[above] == 0;
                if (shows_nothing) {
                    continue;
                }
                const patch: z.Rectangle = .{
                    .x = left_pixel,
                    .y = column_pixels[above],
                    .width = right_pixel - left_pixel,
                    .height = column_pixels[column_index] - column_pixels[above],
                };
                // Corners clockwise from the top left: this edge row on the left - the smaller t - and the higher
                // place on top.
                draw_list.addRectFilledMultiColor(
                    u.drawListAllocator(),
                    patch,
                    left_edge_colors[above],
                    right_edge_colors[above],
                    right_edge_colors[column_index],
                    left_edge_colors[column_index],
                );
            }
        }
        right_edge_colors = left_edge_colors;
        right_edge_alphas = left_edge_alphas;
    }
}

/// THE EXACT PATHS (the plan's 4.4): `path_count` iso-quantile lines, each the noise's quantile q carried from t = 1
/// on the right to t = 0 on the left - F_t^-1(q) at every row - the road the exact flow takes a particle of rank q
/// along; sorted, the pairs' own straight lines. Drawn under the particles: at 64 steps they ride the roads; at one
/// jump each takes the chord, leaving its road and meeting it again at the end.
fn drawExactPaths(u: ui.Ui, s: *const State, draw_list: *ui.DrawList) void {
    var path_color: Color = z.colors.slate_200;
    path_color.a = path_alpha;
    const rank_step: f64 = (path_highest_rank - path_lowest_rank) / _f64(path_count - 1);
    for (0..path_count) |path_index| {
        const rank: f64 = path_lowest_rank + rank_step * _f64(path_index);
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

/// THE SAMPLER's PATHS (the plan's section 8, R3b; the explainer's Figure 3): from the exact paths' ranks on the
/// noise, the polylines the sampler's K steps make through the field the dots read (`particles.samplerPath`, the dots'
/// own step), thin, each in its rank's colour - beside its grey exact path, the gap between the two the sampler's
/// error. At 64 steps they lie on the exact paths; at 1 Euler step they all run straight to the drawing's mean; under
/// jumps their vertices sit on the exact paths, chords of the curves.
fn drawSamplerPaths(u: ui.Ui, s: *const State, draw_list: *ui.DrawList) void {
    const step_count: usize = s.field.step_count;
    const rank_step: f64 = (path_highest_rank - path_lowest_rank) / _f64(path_count - 1);
    var vertices: [exact.step_rows + 1]particles.BoardPoint = undefined;
    for (0..path_count) |path_index| {
        const rank: f64 = path_lowest_rank + rank_step * _f64(path_index);
        const start_x: f64 = exact.quantileOfRow(&pairingTables(s).rows[0], rank);
        const path_vertices: []particles.BoardPoint = vertices[0 .. step_count + 1];
        particles.samplerPath(&s.field, start_x, path_vertices);
        var color: Color = rankColor(rank);
        color.a = sampler_path_alpha;
        var previous_pixel: Vec2 = s.board_plot_state.plotToPixels(.{ path_vertices[0].time, path_vertices[0].x });
        for (path_vertices[1..]) |vertex| {
            const pixel: Vec2 = s.board_plot_state.plotToPixels(.{ vertex.time, vertex.x });
            draw_list.addLine(u.drawListAllocator(), previous_pixel, pixel, color.toWire(), sampler_path_thickness);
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

/// WHERE THE CHORD's HANDLE IS, in pixels: its end, at the time r on the probe's path (`State.chord`).
fn chordEndPixel(s: *const State) Vec2 {
    return s.board_plot_state.plotToPixels(.{ s.probe_landing_time, s.chord.landing });
}

/// THE POINTER ON THE BOARD (the plan's section 8): a press takes the role of the place it starts in (`PressRole`)
/// and keeps it to its release. In the drawing's strip, left of t = 0, it draws - zimrnum_fit's stroke: the drawing
/// takes the straight line from where the pointer was to where it is, the pointer's height on the board the place and
/// its reach left of t = 0 the density, the strip's whole width the tallest height. Between t = 0 and 1 it carries the
/// probe, and shows it - or, started on the chord's handle, the chord's end along the probe's path. Called right after
/// the board's plot, whose hit target is then the last item.
fn drawWithThePointer(u: ui.Ui, s: *State, drawing_width: f64) void {
    const board_is_held: bool = u.isItemActive();
    const press_starts: bool = u.isItemActivated();
    const pointer: [2]f64 = s.board_plot_state.getPlotMousePos();
    const pointer_time: f64 = pointer[0];
    const pointer_place: f64 = pointer[1];
    const pen_point: target.PenPoint = .{
        .x = pointer_place,
        .height = -pointer_time / drawing_width * target.largest_height,
    };
    if (press_starts) {
        const starts_in_drawing_strip: bool = pointer_time < 0.0;
        const starts_before_noise_strip: bool = pointer_time <= 1.0;
        const pointer_pixel: Vec2 = s.board_plot_state.plotToPixels(.{ pointer_time, pointer_place });
        const starts_on_chord_end: bool = s.shows_probe and s.chord_key != null and
            zm.distance(pointer_pixel, chordEndPixel(s)) <= chord_grab_radius;
        // The handle first: at r = 0 it sits on t = 0, half over the drawing's strip, and a press on it moves r.
        const role_between_strips: PressRole = if (starts_before_noise_strip) .moves_probe else .nothing;
        const role_off_the_handle: PressRole = if (starts_in_drawing_strip) .draws else role_between_strips;
        s.press_role = if (starts_on_chord_end) .moves_chord_end else role_off_the_handle;
    }
    const press_acts: bool = press_starts or board_is_held;
    if (press_acts) {
        switch (s.press_role) {
            .draws => {
                const stroke_start: target.PenPoint = if (press_starts) pen_point else s.stroke_last;
                s.drawing.paintSegment(stroke_start, pen_point);
            },
            .moves_probe => {
                s.probe_time = clamp(pointer_time, probe_earliest_time, 1.0);
                s.probe_place = clamp(pointer_place, target.lowest_x, target.highest_x);
                s.shows_probe = true;
            },
            .moves_chord_end => {
                // The end snaps to the board's 64ths, and stays at or before the point: there the chord is the tangent.
                const snapped_time: f64 = @round(pointer_time * chord_end_steps) / chord_end_steps;
                s.probe_landing_time = clamp(snapped_time, 0.0, s.probe_time);
            },
            .nothing => {},
        }
    }
    s.stroke_last = pen_point;
}

/// THE STEP ROWS AROUND A TIME: row j at t = 1 - j / 64, so `time` lies between `earlier_row` and the row after it,
/// `along` of the way - the last stretch, from t = 1/64 to 0, its own.
const RowSpan = struct {
    earlier_row: usize,
    along: f64,
};

fn rowSpanAt(time: f64) RowSpan {
    const last_step_row: f64 = _f64(exact.step_rows);
    const position: f64 = clamp((1.0 - time) * last_step_row, 0.0, last_step_row);
    const earlier_row: usize = @min(zm.floori(usize, position), exact.step_rows - 1);
    const span: RowSpan = .{ .earlier_row = earlier_row, .along = position - _f64(earlier_row) };
    return span;
}

/// Straight between two values, `along` of the way - in f64, which `lerp`'s f32 share would round.
fn between(earlier: f64, later: f64, along: f64) f64 {
    return earlier + (later - earlier) * along;
}

/// THE PAIRING's EXACT ANSWER AT A POINT, from its tables: the rows around `time`, each read at `place`
/// (`particles.readColumns`), and straight between them.
fn tablesAnswerAt(tables: *const exact.Tables, time: f64, place: f64) exact.PointAnswer {
    const span: RowSpan = rowSpanAt(time);
    const earlier: *const exact.Row = &tables.rows[span.earlier_row];
    const later: *const exact.Row = &tables.rows[span.earlier_row + 1];
    const earlier_density: f64 = particles.readColumns(&earlier.densities, place);
    const earlier_cumulative: f64 = particles.readColumns(&earlier.cumulatives, place);
    const earlier_velocity: f64 = particles.readColumns(&earlier.velocities, place);
    const answer: exact.PointAnswer = .{
        .density = between(earlier_density, particles.readColumns(&later.densities, place), span.along),
        .cumulative = between(earlier_cumulative, particles.readColumns(&later.cumulatives, place), span.along),
        .velocity = between(earlier_velocity, particles.readColumns(&later.velocities, place), span.along),
    };
    return answer;
}

/// THE FIELD THE DOTS READ, AT A POINT: the source's velocity rows around `time` (`sourceRow`), each read at `place`,
/// and straight between them. The counts and the network keep no row at t = 0: on the last stretch the last step
/// row stands alone, as it does for the dots.
fn sourceVelocityAt(s: *const State, time: f64, place: f64) f64 {
    const span: RowSpan = rowSpanAt(time);
    const later_row: usize = @min(span.earlier_row + 1, exact.step_rows - 1);
    var densities: [exact.columns]f64 = undefined;
    var earlier_velocities: [exact.columns]f64 = undefined;
    var later_velocities: [exact.columns]f64 = undefined;
    sourceRow(s, span.earlier_row, &densities, &earlier_velocities);
    sourceRow(s, later_row, &densities, &later_velocities);
    const earlier: f64 = particles.readColumns(&earlier_velocities, place);
    const later: f64 = particles.readColumns(&later_velocities, place);
    return between(earlier, later, span.along);
}

/// THE CHORD OF A STRAIGHT PATH, the sorted pairing's: each pair's line is its own path, so the chord at every r lies
/// on the path, its slope is v, and u does not change along it; nothing is averaged, so nothing scatters. Its legs are
/// not worked out (NaN): the readout says the path is straight instead.
fn straightChord(s: *const State) exact.ChordAnswer {
    const point_answer: exact.PointAnswer = tablesAnswerAt(&s.sorted_tables, s.probe_time, s.probe_place);
    const velocity: f64 = point_answer.velocity;
    const landing: f64 = s.probe_place - (s.probe_time - s.probe_landing_time) * velocity;
    const landing_density: f64 = tablesAnswerAt(&s.sorted_tables, s.probe_landing_time, landing).density;
    const has_landing_density: bool = landing_density > 0.0;
    const chord: exact.ChordAnswer = .{
        .velocity = velocity,
        .landing = landing,
        .average_velocity = velocity,
        .foot = s.probe_place - s.probe_time * velocity,
        .rate_along_path = 0.0,
        .time_rate = nan(f64),
        .place_rate = nan(f64),
        .stretch = if (has_landing_density) point_answer.density / landing_density else nan(f64),
        .label_spread = 0.0,
    };
    return chord;
}

/// THE CHORD's ANSWER KEPT FRESH (the plan's 9.5): its end held at or before the point's time; worked out again -
/// from the drawing's closed form for pairs at random (`exact.chordAnswer`), from the straight lines for sorted pairs
/// (`straightChord`) - only when the point, the end, the drawing or the pairing has changed. Nothing while the probe
/// is hidden, the dots have not started, or the pairs have no closed form (minibatch OT, D39).
fn keepTheChordFresh(s: *State) void {
    s.probe_landing_time = @min(s.probe_landing_time, s.probe_time);
    const is_needed: bool = s.shows_probe and s.cloud_has_started and pairingHasClosedForm(s);
    if (!is_needed) {
        return;
    }
    const key: ChordKey = .{
        .time = s.probe_time,
        .place = s.probe_place,
        .landing_time = s.probe_landing_time,
        .drawing_version = s.mixture.version,
        .pairing = s.pairing,
    };
    const is_fresh: bool = if (s.chord_key) |stored| std.meta.eql(stored, key) else false;
    if (is_fresh) {
        return;
    }
    s.chord = switch (s.pairing) {
        .independent => exact.chordAnswer(s.mixture, s.probe_time, s.probe_place, s.probe_landing_time, &s.probe_pairs),
        .sorted, .minibatch => straightChord(s),
    };
    s.chord_key = key;
}

/// The network's chord at the probe (`network.chordAt`) - null unless the dots read the network and it learns a mean
/// flow whose chord lines have landed (`networkChordRow`'s rule).
fn networkChordAtTheProbe(s: *const State) ?network.NetworkChord {
    const every_chord_line_has_landed: bool = chordLinesHaveLanded(s);
    const has_a_chord: bool = s.source == .network and networkHasJumps(s) and every_chord_line_has_landed;
    if (!has_a_chord) {
        return null;
    }
    const probe: network.ProbePoint = .{
        .time = s.probe_time,
        .place = s.probe_place,
        .landing_time = s.probe_landing_time,
    };
    return network.chordAt(&s.network_field, _u32(chordEndRow(s)), probe);
}

/// WHAT THE PROBE READS at its point (t, z): the rank of the exact path through it, for drawing the path; v, the
/// velocity of the field the dots read - the tangent's slope; and the exact field's chord back to r (`State.chord`,
/// kept fresh by `keepTheChordFresh`): its own v, where the path is at r, the chord's slope u, its foot, du/dt and
/// its legs, the stretch.
const ProbeReading = struct {
    rank: f64,
    velocity: f64,
    chord: exact.ChordAnswer,
};

fn readTheProbe(s: *const State) ProbeReading {
    const tables: *const exact.Tables = pairingTables(s);
    const exact_answer: exact.PointAnswer = tablesAnswerAt(tables, s.probe_time, s.probe_place);
    const reading: ProbeReading = .{
        .rank = exact_answer.cumulative,
        .velocity = sourceVelocityAt(s, s.probe_time, s.probe_place),
        .chord = s.chord,
    };
    return reading;
}

/// A STRAIGHT LINE ON THE BOARD from `start` to `end`, each (time, place), cut where it leaves the board's places - a
/// pair through a point near t = 0 reaches far past them.
fn drawBoardLine(
    u: ui.Ui,
    s: *const State,
    draw_list: *ui.DrawList,
    start: [2]f64,
    end: [2]f64,
    color: Color,
    thickness: f32,
) void {
    var first_share: f64 = 0.0;
    var last_share: f64 = 1.0;
    const place_change: f64 = end[1] - start[1];
    const is_level: bool = place_change == 0.0;
    if (is_level) {
        const is_on_board: bool = start[1] >= target.lowest_x and start[1] <= target.highest_x;
        if (!is_on_board) {
            return;
        }
    } else {
        // Where the line crosses the board's lowest and highest places: it enters at the earlier, leaves at the later.
        const share_at_lowest: f64 = (target.lowest_x - start[1]) / place_change;
        const share_at_highest: f64 = (target.highest_x - start[1]) / place_change;
        const entering_share: f64 = @min(share_at_lowest, share_at_highest);
        const leaving_share: f64 = @max(share_at_lowest, share_at_highest);
        first_share = @max(first_share, entering_share);
        last_share = @min(last_share, leaving_share);
    }
    const has_a_stretch_on_board: bool = first_share < last_share;
    if (!has_a_stretch_on_board) {
        return;
    }
    const first: Vec2 = s.board_plot_state.plotToPixels(.{
        between(start[0], end[0], first_share),
        between(start[1], end[1], first_share),
    });
    const last: Vec2 = s.board_plot_state.plotToPixels(.{
        between(start[0], end[0], last_share),
        between(start[1], end[1], last_share),
    });
    draw_list.addLine(u.drawListAllocator(), first, last, color.toWire(), thickness);
}

/// A DASHED LINE ON THE BOARD from `start` to `end`, each (time, place): `foot_dash_count` dashes, every other stretch
/// of the line drawn (`drawBoardLine`, which cuts each where it leaves the board's places).
fn drawDashedBoardLine(
    u: ui.Ui,
    s: *const State,
    draw_list: *ui.DrawList,
    start: [2]f64,
    end: [2]f64,
    color: Color,
) void {
    const stretch_count: usize = 2 * foot_dash_count - 1;
    for (0..foot_dash_count) |dash_index| {
        const first_share: f64 = _f64(2 * dash_index) / _f64(stretch_count);
        const last_share: f64 = _f64(2 * dash_index + 1) / _f64(stretch_count);
        const dash_start: [2]f64 = .{ between(start[0], end[0], first_share), between(start[1], end[1], first_share) };
        const dash_end: [2]f64 = .{ between(start[0], end[0], last_share), between(start[1], end[1], last_share) };
        drawBoardLine(u, s, draw_list, dash_start, dash_end, color, probe_pair_thickness);
    }
}

/// THE CHORD's FOOT (the plan's 9.5, P1b): a diamond at (0, x_hat) - where the chord, prolonged, meets t = 0 - in
/// `color`: the exact chord's, or the network's.
fn drawFootDiamond(
    u: ui.Ui,
    s: *const State,
    draw_list: *ui.DrawList,
    foot: f64,
    color: Color,
) void {
    const is_on_board: bool = foot >= target.lowest_x and foot <= target.highest_x;
    if (!is_on_board) {
        return;
    }
    const center: Vec2 = s.board_plot_state.plotToPixels(.{ 0.0, foot });
    const radius: f32 = foot_marker_radius;
    draw_list.addQuadFilled(
        u.drawListAllocator(),
        .{ center[0], center[1] - radius },
        .{ center[0] + radius, center[1] },
        .{ center[0], center[1] + radius },
        .{ center[0] - radius, center[1] },
        color.toWire(),
    );
}

/// THE DERIVATIVE's TWO LEGS (the plan's 9.5, P4; the explainer's Figure 6), at the probe's point, while "the
/// identity" is ticked: a move back along the tangent by `leg_length` in time splits into its time leg and its place
/// leg, v times the time leg - u changes by d_t u over the one and d_z u over the other, and their sum is du/dt.
fn drawDerivativeLegs(
    u: ui.Ui,
    s: *const State,
    draw_list: *ui.DrawList,
    velocity: f64,
) void {
    const corner: [2]f64 = .{ s.probe_time - leg_length, s.probe_place };
    const along_tangent: [2]f64 = .{ corner[0], s.probe_place - leg_length * velocity };
    drawBoardLine(u, s, draw_list, .{ s.probe_time, s.probe_place }, corner, probe_path_color, 1.0);
    drawBoardLine(u, s, draw_list, corner, along_tangent, probe_path_color, 1.0);
}

/// THE PROBE ON THE BOARD (the plan's section 8, R3a; 9.5; the explainer's Figures 1 and 2), at its point: the pairs
/// through it - `probe_pair_count` straight lines from the drawing to the noise at the posterior's quantiles
/// (`exact.PairsThrough`), whose average slope is the exact velocity; under the sorted pairing one line, the path
/// itself, so none drawn apart. The exact path through it: its rank's quantile at every row. The tangent, the field
/// the dots read carried on from the point to t = 0, where one Euler step from it lands. The chord back to its end
/// at r, on the path - where one jump to r lands - its handle there, pink; past the handle, dashed, the chord
/// prolonged to t = 0, and a diamond at its foot: the landing the field predicts (x-prediction's picture, P1b). At r
/// = 0 the handle is the landing and the foot is under it; at r = t the chord is the tangent, its foot the denoiser's
/// E[x | z_t]. While "the identity" is ticked, the derivative's legs at the point. The point in white.
fn drawProbe(u: ui.Ui, s: *State, draw_list: *ui.DrawList) void {
    const has_chord: bool = s.chord_key != null;
    if (!has_chord) {
        return;
    }
    const reading: ProbeReading = readTheProbe(s);
    const point: [2]f64 = .{ s.probe_time, s.probe_place };
    const pairs_are_independent: bool = s.pairing == .independent;
    if (pairs_are_independent) {
        exact.pairsThrough(s.mixture, s.probe_time, s.probe_place, &s.probe_pairs);
        var pair_color: Color = z.colors.violet_400;
        pair_color.a = probe_pair_alpha;
        for (0..probe_pair_count) |pair_index| {
            const share_below: f64 = (_f64(pair_index) + 0.5) / _f64(probe_pair_count);
            const data_x: f64 = s.probe_pairs.quantileDataX(share_below);
            const noise_x: f64 = s.probe_pairs.noiseEnd(data_x);
            drawBoardLine(u, s, draw_list, .{ 0.0, data_x }, .{ 1.0, noise_x }, pair_color, probe_pair_thickness);
        }
    }
    const tables: *const exact.Tables = pairingTables(s);
    var path_pixels: [exact.time_rows]Vec2 = undefined;
    for (&path_pixels, 0..) |*path_pixel, row_index| {
        const path_x: f64 = exact.quantileOfRow(&tables.rows[row_index], reading.rank);
        path_pixel.* = s.board_plot_state.plotToPixels(.{ exact.rowTime(row_index), path_x });
    }
    // The whole edge first, then the white over it: drawn a segment at a time, each edge would cover its neighbour's
    // white at the bends.
    const allocator: Allocator = u.drawListAllocator();
    const path_is_closed: bool = false;
    const edge_wire: u32 = probe_path_edge_color.toWire();
    draw_list.addPolyline(allocator, &path_pixels, edge_wire, probe_path_edge_thickness, path_is_closed);
    draw_list.addPolyline(allocator, &path_pixels, probe_path_color.toWire(), probe_path_thickness, path_is_closed);
    const chord: exact.ChordAnswer = reading.chord;
    const chord_end: [2]f64 = .{ s.probe_landing_time, chord.landing };
    const euler_landing: [2]f64 = .{ 0.0, s.probe_place - s.probe_time * reading.velocity };
    // The chord under the tangent; its prolongation to the foot only where the chord stops short of t = 0.
    drawBoardLine(u, s, draw_list, point, chord_end, chord_color, probe_line_thickness);
    const chord_stops_short: bool = s.probe_landing_time > 0.0;
    if (chord_stops_short) {
        drawDashedBoardLine(u, s, draw_list, chord_end, .{ 0.0, chord.foot }, chord_color);
    }
    drawFootDiamond(u, s, draw_list, chord.foot, chord_color);
    if (networkChordAtTheProbe(s)) |network_chord| {
        const network_chord_end: [2]f64 = .{ s.probe_landing_time, network_chord.landing };
        drawDashedBoardLine(u, s, draw_list, point, network_chord_end, network_color);
        if (chord_stops_short) {
            drawDashedBoardLine(u, s, draw_list, network_chord_end, .{ 0.0, network_chord.foot }, network_color);
        }
        drawFootDiamond(u, s, draw_list, network_chord.foot, network_color);
    }
    drawBoardLine(u, s, draw_list, point, euler_landing, tangent_color, probe_line_thickness);
    if (s.shows_identity) {
        drawDerivativeLegs(u, s, draw_list, chord.velocity);
    }
    // The chord's handle - where a jump to r lands - under the Euler step's landing marker: where the two coincide,
    // at r = 0, the pink rings the green.
    draw_list.addCircleFilled(u.drawListAllocator(), chordEndPixel(s), jump_marker_radius, chord_color.toWire(), 12);
    const euler_place: f64 = euler_landing[1];
    const euler_landing_is_on_board: bool = euler_place >= target.lowest_x and euler_place <= target.highest_x;
    if (euler_landing_is_on_board) {
        const euler_pixel: Vec2 = s.board_plot_state.plotToPixels(euler_landing);
        draw_list.addCircleFilled(u.drawListAllocator(), euler_pixel, probe_marker_radius, tangent_color.toWire(), 12);
    }
    const point_pixel: Vec2 = s.board_plot_state.plotToPixels(point);
    draw_list.addCircleFilled(u.drawListAllocator(), point_pixel, probe_marker_radius, probe_path_color.toWire(), 12);
}

/// THE LANDINGS' BARS in the drawing's strip, beside its curve: each bin's share of the landings as a density, scaled
/// by the drawing's own area - so dots that land as drawn fill the curve - reaching left from t = 0 as the curve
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
        const bin_low: f64 = target.lowest_x + particles.bin_width * _f64(bin_index);
        const landed_share: f64 = _f64(landed_in_bin) / _f64(landed_total);
        const bar_density: f64 = @min(drawing_area * landed_share / particles.bin_width, target.largest_height);
        const bar_reach: f64 = bar_density / target.largest_height * drawing_width;
        const bar: z.Rectangle = boardRectangle(s, -bar_reach, 0.0, bin_low, bin_low + particles.bin_width);
        var color: Color = rankColor(rank_sum / _f64(landed_in_bin));
        color.a = bar_alpha;
        draw_list.addRectFilled(u.drawListAllocator(), bar, color.toWire());
    }
}

/// THE TRAINING SET's POINTS (the plan's 10.6) in the drawing's strip: a white tick at each sample a draw of the set
/// fell on, reaching left from t = 0 over the bars - where its exact field lands every dot.
fn drawTrainingTicks(
    u: ui.Ui,
    s: *const State,
    drawing_width: f64,
    draw_list: *ui.DrawList,
) void {
    if (!s.uses_training_set) {
        return;
    }
    const tick_wire: u32 = training_tick_color.toWire();
    const tick_reach: f64 = training_tick_share * drawing_width;
    for (s.training_set.heights, 0..) |draws_here, sample_index| {
        const has_a_draw: bool = draws_here > 0.0;
        if (!has_a_draw) {
            continue;
        }
        const place: f64 = target.sampleX(sample_index);
        const tick_start: Vec2 = s.board_plot_state.plotToPixels(.{ -tick_reach, place });
        const tick_end: Vec2 = s.board_plot_state.plotToPixels(.{ 0.0, place });
        draw_list.addLine(u.drawListAllocator(), tick_start, tick_end, tick_wire, 2.0);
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
    for (0..particles.bin_count) |bin_index| {
        const bin_low: f64 = target.lowest_x + particles.bin_width * _f64(bin_index);
        const bin_middle: f64 = bin_low + 0.5 * particles.bin_width;
        const density_share: f64 = target.normalDensity(bin_middle) / peak_density;
        const bar_reach: f64 = noise_strip_fill * noise_width * density_share;
        const bar: z.Rectangle = boardRectangle(s, 1.0, 1.0 + bar_reach, bin_low, bin_low + particles.bin_width);
        const is_visible: bool = bar.width >= 1.0;
        if (!is_visible) {
            continue;
        }
        var color: Color = rankColor(target.normalCumulative(bin_middle));
        color.a = bar_alpha;
        draw_list.addRectFilled(u.drawListAllocator(), bar, color.toWire());
    }
}

/// THE BATCH ON THE BOARD (the plan's 9.8, U9): the last step's shown rows as either machine sent them back
/// (`network.takeShownBatchRows`), faint behind the dots - a flow row a dot at (t, z), a jump row a bracket from t back
/// to r at its height: what the network was shown last.
fn drawBatch(u: ui.Ui, s: *const State, draw_list: *ui.DrawList) void {
    if (!s.has_shown_batch) {
        return;
    }
    const flow_wire: u32 = batch_color.toWire();
    const jump_wire: u32 = batch_jump_color.toWire();
    const tick: Vec2 = .{ 0.0, batch_tick_pixels };
    for (0..network.shown_batch_rows) |shown_index| {
        const row_inputs: *const [network.input_count]f32 =
            s.shown_batch_inputs[shown_index * network.input_count ..][0..network.input_count];
        const row: network.BatchRow = network.batchRowOf(row_inputs);
        const start_pixel: Vec2 = s.board_plot_state.plotToPixels(.{ row.time, row.place });
        const jumps: bool = row.landing_time < row.time;
        if (!jumps) {
            draw_list.addCircleFilled(u.drawListAllocator(), start_pixel, batch_dot_radius, flow_wire, 6);
            continue;
        }
        const landing_pixel: Vec2 = s.board_plot_state.plotToPixels(.{ row.landing_time, row.place });
        draw_list.addLine(u.drawListAllocator(), start_pixel, landing_pixel, jump_wire, 1.0);
        draw_list.addLine(u.drawListAllocator(), start_pixel - tick, start_pixel + tick, jump_wire, 1.0);
        draw_list.addLine(u.drawListAllocator(), landing_pixel - tick, landing_pixel + tick, jump_wire, 1.0);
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
    drawTrainingTicks(u, s, strips.drawing_width, draw_list);
    drawNoiseStrip(u, s, strips.noise_width, draw_list);
    if (!s.cloud_has_started) {
        return;
    }
    const shows_background: bool = backgroundIsDrawn(s);
    if (shows_background) {
        drawBackgroundCells(u, s, draw_list);
    }
    if (s.shows_exact_paths and pairingHasClosedForm(s)) {
        drawExactPaths(u, s, draw_list);
    }
    if (s.shows_sampler_paths) {
        drawSamplerPaths(u, s, draw_list);
    }
    if (s.shows_pairs) {
        drawPairs(u, s, draw_list);
    }
    if (s.shows_batch) {
        drawBatch(u, s, draw_list);
    }
    for (&s.cloud.particles) |*particle| {
        if (particle.boardPoint(s.field.step_count, now_seconds)) |board_point| {
            const pixel: Vec2 = s.board_plot_state.plotToPixels(.{ board_point.time, board_point.x });
            const color: Color = rankColor(particle.rank);
            draw_list.addCircleFilled(u.drawListAllocator(), pixel, particle_radius, color.toWire(), 6);
        }
    }
    if (s.shows_probe and pairingHasClosedForm(s)) {
        drawProbe(u, s, draw_list);
    }
}

/// THE PROBE's PATH IN TIME (the plan's 9.5, P2): the exact path through the probe - its rank's place in each of the
/// pairing's 65 rows - and the velocity there, row j at t_j = 1 - j / 64, into `out_velocities`.
fn pathVelocities(
    s: *const State,
    rank: f64,
    out_velocities: *[exact.time_rows]f64,
) void {
    const tables: *const exact.Tables = pairingTables(s);
    for (out_velocities, &tables.rows) |*velocity, *row| {
        const path_place: f64 = exact.quantileOfRow(row, rank);
        velocity.* = particles.readColumns(&row.velocities, path_place);
    }
}

/// v ALONG THE PATH AT `time`, straight between the two rows around it.
fn pathVelocityAt(path_velocities: *const [exact.time_rows]f64, time: f64) f64 {
    const span: RowSpan = rowSpanAt(time);
    return between(path_velocities[span.earlier_row], path_velocities[span.earlier_row + 1], span.along);
}

/// THE STRIP's PLACE ON THE SCREEN: its pixels across come from the board's own plot - time t at the board's t - and
/// its height maps the values from `highest` at its top to `lowest` at its bottom.
const StripFrame = struct {
    top: f32,
    height: f32,
    lowest: f64,
    highest: f64,

    fn pixelY(frame: StripFrame, value: f64) f32 {
        const share_from_top: f64 = (frame.highest - value) / (frame.highest - frame.lowest);
        return frame.top + _f32(share_from_top) * frame.height;
    }
};

/// A RECTANGLE IN THE STRIP from two times and two values, either way round, filled with `color`.
fn fillStripRectangle(
    u: ui.Ui,
    s: *const State,
    draw_list: *ui.DrawList,
    frame: StripFrame,
    times: [2]f64,
    values: [2]f64,
    color: Color,
) void {
    const first_x: f32 = s.board_plot_state.plotToPixels(.{ times[0], 0.0 })[0];
    const second_x: f32 = s.board_plot_state.plotToPixels(.{ times[1], 0.0 })[0];
    const first_y: f32 = frame.pixelY(values[0]);
    const second_y: f32 = frame.pixelY(values[1]);
    const rectangle: z.Rectangle = .{
        .x = @min(first_x, second_x),
        .y = @min(first_y, second_y),
        .width = @abs(second_x - first_x),
        .height = @abs(second_y - first_y),
    };
    draw_list.addRectFilled(u.drawListAllocator(), rectangle, color.toWire());
}

/// A LINE IN THE STRIP from (time, value) to (time, value).
fn strokeStripLine(
    u: ui.Ui,
    s: *const State,
    draw_list: *ui.DrawList,
    frame: StripFrame,
    start: [2]f64,
    end: [2]f64,
    color: Color,
    thickness: f32,
) void {
    const start_pixel: Vec2 = .{ s.board_plot_state.plotToPixels(.{ start[0], 0.0 })[0], frame.pixelY(start[1]) };
    const end_pixel: Vec2 = .{ s.board_plot_state.plotToPixels(.{ end[0], 0.0 })[0], frame.pixelY(end[1]) };
    draw_list.addLine(u.drawListAllocator(), start_pixel, end_pixel, color.toWire(), thickness);
}

/// A DASHED LINE IN THE STRIP from (time, value) to (time, value): `foot_dash_count` dashes, every other stretch
/// drawn - the network's lines, beside the exact ones.
fn strokeStripDashedLine(
    u: ui.Ui,
    s: *const State,
    draw_list: *ui.DrawList,
    frame: StripFrame,
    start: [2]f64,
    end: [2]f64,
    color: Color,
) void {
    const stretch_count: usize = 2 * foot_dash_count - 1;
    for (0..foot_dash_count) |dash_index| {
        const first_share: f64 = _f64(2 * dash_index) / _f64(stretch_count);
        const last_share: f64 = _f64(2 * dash_index + 1) / _f64(stretch_count);
        const dash_start: [2]f64 = .{ between(start[0], end[0], first_share), between(start[1], end[1], first_share) };
        const dash_end: [2]f64 = .{ between(start[0], end[0], last_share), between(start[1], end[1], last_share) };
        strokeStripLine(u, s, draw_list, frame, dash_start, dash_end, color, 2.0);
    }
}

/// THE AREA UNDER v ALONG THE PATH from `earlier` to `later`, by the trapezoid rule over the strip's slices - the
/// displacement z - Z, which the chord's rectangle (t - r) u must equal (the plan's 1.9).
fn areaUnderPath(
    path_velocities: *const [exact.time_rows]f64,
    earlier: f64,
    later: f64,
) f64 {
    const slice_time: f64 = (later - earlier) / _f64(strip_slice_count);
    var area: f64 = 0.0;
    for (0..strip_slice_count) |slice_index| {
        const slice_start: f64 = earlier + slice_time * _f64(slice_index);
        const start_velocity: f64 = pathVelocityAt(path_velocities, slice_start);
        const end_velocity: f64 = pathVelocityAt(path_velocities, slice_start + slice_time);
        area += 0.5 * (start_velocity + end_velocity) * slice_time;
    }
    return area;
}

/// THE IDENTITY's SLIVER (the plan's 9.5, P3; the explainer's Figure 5) in the strip: t moved by dt - forward, or back
/// when t is at the noise - the area under v changes by the sliver v dt, the rectangle by u dt on its side and by
/// (t - r) du on its top, du = (du/dt) dt: v dt = u dt + (t - r) du, the identity, in three colours. The top strip is
/// at least `least_top_strip_pixels` tall: du is small beside u.
fn drawSliver(
    u: ui.Ui,
    s: *const State,
    draw_list: *ui.DrawList,
    frame: StripFrame,
    path_velocities: *const [exact.time_rows]f64,
    chord: exact.ChordAnswer,
) void {
    const time: f64 = s.probe_time;
    const moves_forward: bool = time + sliver_time <= 1.0;
    const moved_time: f64 = if (moves_forward) time + sliver_time else time - sliver_time;
    const time_step: f64 = moved_time - time;
    const sliver_velocity: f64 = pathVelocityAt(path_velocities, 0.5 * (time + moved_time));
    var sliver_color: Color = tangent_color;
    sliver_color.a = sliver_alpha;
    fillStripRectangle(u, s, draw_list, frame, .{ time, moved_time }, .{ 0.0, sliver_velocity }, sliver_color);
    var side_color: Color = chord_color;
    side_color.a = sliver_alpha;
    const average_velocity: f64 = chord.average_velocity;
    const side_values: [2]f64 = .{ 0.0, average_velocity };
    // The side strip sits just past the sliver, so both show.
    const side_times: [2]f64 = .{ moved_time, moved_time + time_step };
    fillStripRectangle(u, s, draw_list, frame, side_times, side_values, side_color);
    var top_color: Color = jvp_color;
    top_color.a = sliver_alpha;
    const average_change: f64 = chord.rate_along_path * time_step;
    // At least `least_top_strip_pixels` tall, growing the way du goes.
    const pixels_per_value: f64 = _f64(frame.height) / (frame.highest - frame.lowest);
    const least_change: f64 = _f64(least_top_strip_pixels) / pixels_per_value;
    const shown_change: f64 = if (@abs(average_change) >= least_change)
        average_change
    else if (average_change < 0.0) -least_change else least_change;
    const top_values: [2]f64 = .{ average_velocity, average_velocity + shown_change };
    fillStripRectangle(u, s, draw_list, frame, .{ s.probe_landing_time, time }, top_values, top_color);
}

/// THE STRIP's WORDS, in its left part, under the drawing's strip where it has nothing to show: what its line is, and
/// the area under it from r to t beside the rectangle (t - r) u - one number by two roads.
fn drawStripWords(
    u: ui.Ui,
    s: *const State,
    top_left: Vec2,
    path_velocities: *const [exact.time_rows]f64,
    chord: exact.ChordAnswer,
) void {
    const below_the_strip: Vec2 = u.getCursorPos();
    defer u.setCursorPos(below_the_strip);
    u.setCursorPos(top_left);
    u.textColored(tangent_color, "v along the path", .{});
    const area: f64 = areaUnderPath(path_velocities, s.probe_landing_time, s.probe_time);
    u.textColored(tangent_color, "area r..t {d:.3}", .{area});
    u.setItemTooltip("the area under v along the path, from r to t: how far the path moves - z - Z", .{});
    const rectangle_area: f64 = (s.probe_time - s.probe_landing_time) * chord.average_velocity;
    u.textColored(chord_color, "(t - r) u {d:.3}", .{rectangle_area});
    u.setItemTooltip("the chord's rectangle: its width t - r times its height u - the same area: u is the average " ++
        "of v over the stretch", .{});
}

/// THE STRIP UNDER THE BOARD (the plan's 9.5, P2 and P3; the explainer's Figures 4 and 5), on the board's own time
/// axis: v along the probe's exact path, from the data at t = 0 to the noise at t = 1 (green); between the chord's
/// end r and the point's t the area under it, shaded, and the chord's rectangle - width t - r, height u - outlined in
/// pink: the same area (`areaUnderPath` against (t - r) u, in the readout's words beside it). While "the identity" is
/// ticked, t moved by dt (1/32, larger than life; back, when t is at the noise): the sliver v dt the area gains
/// (green), the strip u dt on the rectangle's side (pink) and (t - r) du on its top (plum) - the identity's three
/// terms as areas.
fn drawStrip(u: ui.Ui, s: *State, size: Vec2) void {
    const top_left: Vec2 = u.getCursorPos();
    u.dummy(size);
    const draw_list: *ui.DrawList = u.getDrawList() orelse return;
    const reading: ProbeReading = readTheProbe(s);
    const chord: exact.ChordAnswer = reading.chord;
    var path_velocities: [exact.time_rows]f64 = undefined;
    pathVelocities(s, reading.rank, &path_velocities);
    var lowest: f64 = @min(0.0, chord.average_velocity);
    var highest: f64 = @max(0.0, chord.average_velocity);
    for (path_velocities) |velocity| {
        lowest = @min(lowest, velocity);
        highest = @max(highest, velocity);
    }
    // The network's, where the dots read a mean flow's: its v along the same exact path, and its u.
    const network_chord: ?network.NetworkChord = networkChordAtTheProbe(s);
    var network_path_velocities: [exact.time_rows]f64 = undefined;
    if (network_chord) |chord_of_the_network| {
        const tables: *const exact.Tables = pairingTables(s);
        for (&network_path_velocities, &tables.rows, 0..) |*velocity, *row, row_index| {
            const path_point: [2]f64 = .{ exact.rowTime(row_index), exact.quantileOfRow(row, reading.rank) };
            velocity.* = network.fieldValueAt(&s.network_field, _u32(chordEndRow(s)), path_point, false);
            lowest = @min(lowest, velocity.*);
            highest = @max(highest, velocity.*);
        }
        lowest = @min(lowest, chord_of_the_network.average_velocity);
        highest = @max(highest, chord_of_the_network.average_velocity);
    }
    const value_span: f64 = @max(highest - lowest, 1.0e-6);
    const frame: StripFrame = .{
        .top = top_left[1],
        .height = size[1],
        .lowest = lowest - strip_headroom * value_span,
        .highest = highest + strip_headroom * value_span,
    };
    const landing_time: f64 = s.probe_landing_time;
    const time: f64 = s.probe_time;
    // The area under v from r to t, in slices.
    var area_color: Color = tangent_color;
    area_color.a = area_alpha;
    const slice_time: f64 = (time - landing_time) / _f64(strip_slice_count);
    for (0..strip_slice_count) |slice_index| {
        const slice_start: f64 = landing_time + slice_time * _f64(slice_index);
        const middle_velocity: f64 = pathVelocityAt(&path_velocities, slice_start + 0.5 * slice_time);
        const slice_times: [2]f64 = .{ slice_start, slice_start + slice_time };
        fillStripRectangle(u, s, draw_list, frame, slice_times, .{ 0.0, middle_velocity }, area_color);
    }
    // The chord's rectangle, faint inside and outlined.
    var rectangle_color: Color = chord_color;
    rectangle_color.a = rectangle_alpha;
    const average_velocity: f64 = chord.average_velocity;
    fillStripRectangle(u, s, draw_list, frame, .{ landing_time, time }, .{ 0.0, average_velocity }, rectangle_color);
    const top_left_corner: [2]f64 = .{ landing_time, average_velocity };
    const top_right_corner: [2]f64 = .{ time, average_velocity };
    strokeStripLine(u, s, draw_list, frame, top_left_corner, top_right_corner, chord_color, 2.0);
    strokeStripLine(u, s, draw_list, frame, .{ landing_time, 0.0 }, top_left_corner, chord_color, 2.0);
    strokeStripLine(u, s, draw_list, frame, .{ time, 0.0 }, top_right_corner, chord_color, 2.0);
    // Zero across the board's times, and v along the whole path over it.
    strokeStripLine(u, s, draw_list, frame, .{ 0.0, 0.0 }, .{ 1.0, 0.0 }, r8_marker_color, 1.0);
    for (1..exact.time_rows) |row_index| {
        const earlier: [2]f64 = .{ exact.rowTime(row_index), path_velocities[row_index] };
        const later: [2]f64 = .{ exact.rowTime(row_index - 1), path_velocities[row_index - 1] };
        strokeStripLine(u, s, draw_list, frame, earlier, later, tangent_color, 2.0);
    }
    // The network's v along the path, dashed a row on and a row off, and its rectangle's top at its u, dashed: where
    // its average misses the truth.
    if (network_chord) |chord_of_the_network| {
        for (1..exact.time_rows) |row_index| {
            const is_a_dash: bool = row_index % 2 == 1;
            if (!is_a_dash) {
                continue;
            }
            const earlier: [2]f64 = .{ exact.rowTime(row_index), network_path_velocities[row_index] };
            const later: [2]f64 = .{ exact.rowTime(row_index - 1), network_path_velocities[row_index - 1] };
            strokeStripLine(u, s, draw_list, frame, earlier, later, network_color, 2.0);
        }
        const network_height: f64 = chord_of_the_network.average_velocity;
        strokeStripDashedLine(u, s, draw_list, frame, .{ landing_time, network_height }, .{
            time,
            network_height,
        }, network_color);
    }
    if (s.shows_identity) {
        drawSliver(u, s, draw_list, frame, &path_velocities, chord);
    }
    drawStripWords(u, s, top_left, &path_velocities, chord);
}

/// THE BOARD: its one plot (`drawBoardPlot`), filling its window - and, while the probe shows, the strip under it
/// (`drawStrip`).
fn drawBoard(u: ui.Ui, s: *State, layout: Layout, now_seconds: f64) void {
    u.setNextWindowPos(layout.board_position, .{});
    u.setNextWindowSize(layout.board_size, .{});
    const board_flags: ui.WindowFlags = .{ .no_title_bar = true, .no_move = true, .no_resize = true };
    const window: ui.WindowHandle = u.window("the board", .{ .flags = board_flags }) orelse return;
    defer window.close();
    // A short window leaves the plot no height rather than a negative one.
    const available: Vec2 = u.getContentRegionAvail();
    const shows_strip: bool = s.shows_probe and s.cloud_has_started and s.chord_key != null and pairingHasClosedForm(s);
    const strip_height: f32 = if (shows_strip) strip_share * available[1] else 0.0;
    const plot_height: f32 = @max(0.0, available[1] - strip_height - if (shows_strip) strip_gap else 0.0);
    drawBoardPlot(u, s, .{ available[0], plot_height }, layout.is_narrow, now_seconds);
    if (shows_strip) {
        drawStrip(u, s, .{ available[0], strip_height });
    }
}

/// THE MAP's PLOT (the plan's 4.2), in the result area: each landing in the ring at (e, x), a dot in its rank's colour,
/// and the exact transport map T as a line over the dots - a sampler that carries each noise where T says puts every
/// dot on the line. A square `side` pixels wide.
fn drawMap(u: ui.Ui, s: *State, side: f32) void {
    plot_ui.show(u, &s.map_plot_state, .{ side, side }, &.{}, .{
        .interactive = false,
        .x_label = "e, the noise",
        .y_label = "x, the landing",
    });
    const draw_list: *ui.DrawList = u.getDrawList() orelse return;
    if (!s.cloud_has_started) {
        return;
    }
    const landings: *const particles.Landings = &s.cloud.landings;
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
    particles.mapLine(&s.tables, &map_line);
    var previous_pixel: Vec2 = s.map_plot_state.plotToPixels(.{ exact.columnX(0), map_line[0] });
    for (1..exact.columns) |column_index| {
        const pixel: Vec2 = s.map_plot_state.plotToPixels(.{ exact.columnX(column_index), map_line[column_index] });
        draw_list.addLine(u.drawListAllocator(), previous_pixel, pixel, z.colors.slate_200.toWire(), 1.5);
        previous_pixel = pixel;
    }
}

/// A PAIRING's NAME, B with minibatch OT's - R8's run before says which pairs its faint lines were measured under.
fn pairingName(pairing: Pairing, minibatch_size_index: i32) []const u8 {
    return switch (pairing) {
        .independent => "pairs at random",
        .sorted => "sorted pairs",
        .minibatch => minibatch_pairing_names[@intCast(minibatch_size_index)],
    };
}

/// R8, THE ONE-STEP STORY IN ONE CHART (the plan's S3c, D16, 9.8): W1 of the sampler's measure against the steps'
/// count, both on log scales - Euler on the exact field, the best a field learned by flow matching can do at K
/// steps; on the counts; on the network - the sampler's K a grey line across. The exact jumps land at every K: their
/// line would lie at the chart's floor, so it is not drawn. The run before's counted and network lines faint beneath -
/// the pairs they were measured under named (the plan's 10.7).
fn drawR8(u: ui.Ui, s: *State) void {
    if (!s.r8_has_measured) {
        return;
    }
    u.text("W1 against the steps", .{});
    u.setItemTooltip("where 512 fixed noises land after K Euler steps, against your drawing, for K from 1 to 64: " ++
        "each doubling of K halves Euler's miss - a field must be followed in many small steps, because its paths " ++
        "curve", .{});
    if (pairingHasClosedForm(s)) {
        u.sameLine(.{});
        u.textColored(r8_exact_color, "exact", .{});
    }
    u.sameLine(.{});
    u.textColored(r8_counted_color, "counted", .{});
    if (s.r8_has_network) {
        u.sameLine(.{});
        const output_name: []const u8 = if (s.network_settings.output == .landing) "landing out" else "velocity out";
        u.textColored(r8_network_color, "network ({s})", .{output_name});
    }
    if (s.r8_has_network_jumps) {
        u.sameLine(.{});
        u.textColored(r8_network_jumps_color, "its jumps", .{});
        u.setItemTooltip("the network's own average velocity over each step: a mean flow's sampler, K jumps", .{});
    }
    if (s.r8_has_previous) {
        const previous_name: []const u8 = pairingName(s.r8_previous_pairing, s.r8_previous_minibatch_size_index);
        u.textDisabled("  grey, the pairs before: {s}", .{previous_name});
        u.setItemTooltip("the counted line - and the network's - as they stood when the pairs last changed: the " ++
            "straighter the pairs, the lower the line at few steps", .{});
    }
    const network_count: usize = if (s.r8_has_network) particles.step_choice_count else 0;
    const network_jumps_count: usize = if (s.r8_has_network_jumps) particles.step_choice_count else 0;
    // Minibatch pairs have no exact field (D39): no exact line.
    const exact_count: usize = if (pairingHasClosedForm(s)) particles.step_choice_count else 0;
    s.r8_marker_xs = .{_f64(@backingInt(s.steps))};
    const previous_count: usize = if (s.r8_has_previous) particles.step_choice_count else 0;
    const previous_network_count: usize = if (s.r8_has_previous and s.r8_previous_has_network) previous_count else 0;
    const r8_series = [_]plot_ui.Series{
        // The run before's, faint and first: under the run's own lines.
        .{
            .xs = r8_xs[0..previous_count],
            .ys = s.r8_previous_counted_distances[0..previous_count],
            .spec = .{ .color = previous_run_color, .thickness = 1.5, .marker = .circle },
        },
        .{
            .xs = r8_xs[0..previous_network_count],
            .ys = s.r8_previous_network_distances[0..previous_network_count],
            .spec = .{ .color = previous_run_color, .thickness = 1.5, .marker = .circle },
        },
        // The exact line last, on top: the counts' lies on it, all but hiding it.
        .{
            .xs = &r8_xs,
            .ys = &s.r8_counted_distances,
            .spec = .{ .color = r8_counted_color, .thickness = 3.0, .marker = .circle },
        },
        .{
            .xs = r8_xs[0..network_count],
            .ys = s.r8_network_distances[0..network_count],
            .spec = .{ .color = r8_network_color, .thickness = 2.0, .marker = .circle },
        },
        .{
            .xs = r8_xs[0..network_jumps_count],
            .ys = s.r8_network_jump_distances[0..network_jumps_count],
            .spec = .{ .color = r8_network_jumps_color, .thickness = 2.0, .marker = .circle },
        },
        .{
            .xs = r8_xs[0..exact_count],
            .ys = s.r8_exact_distances[0..exact_count],
            .spec = .{ .color = r8_exact_color, .thickness = 1.5, .marker = .circle },
        },
        .{
            .kind = .inf_lines,
            .xs = &s.r8_marker_xs,
            .ys = &.{},
            .inflines = .{ .color = r8_marker_color, .thickness = 1.0 },
        },
    };
    const available: Vec2 = u.getContentRegionAvail();
    // An untitled plot's hit target has one id, which the board's plots have: this one is pushed apart.
    u.pushId("R8");
    defer u.popId();
    plot_ui.show(u, &s.r8_plot_state, .{ available[0], r8_height }, &r8_series, .{
        .interactive = false,
        .auto_fit = true,
        .y_log = true,
        .show_legend = false,
        .x_label = "steps K",
        .x_tick_values = &r8_xs,
        .x_tick_labels = &step_labels,
    });
}

/// THE NOISE IN THE STEPS (the plan's 10.5, T1): eta's slider - offered under Euler, through any field
/// (`choices.noiseIsOffered`) - and a line saying what it does.
fn drawNoiseSlider(u: ui.Ui, s: *State) void {
    const noise_is_offered: bool = choices.noiseIsOffered(s.wanted_along);
    u.beginDisabled(!noise_is_offered);
    const noise_range: ui.SliderOpts = .{ .min = 0.0, .max = particles.most_noise_scale };
    _ = u.slider("noise eta", &s.wanted_noise_scale, noise_range);
    u.endDisabled();
    u.setItemTooltip("noise in each Euler step, its variance 2 eta t a unit of time - none left at the data. A pull " ++
        "toward where the dots should be, read from the field's own velocity, keeps every moment's spread as it " ++
        "was: the bins still fill as drawn, but the dots no longer keep their order", .{});
    const steps_carry_noise: bool = noise_is_offered and s.wanted_noise_scale > 0.0;
    const noise_hint: []const u8 = if (!noise_is_offered)
        "no noise under jumps: Euler steps only"
    else if (steps_carry_noise)
        "random steps: the bins hold, the colours mix ('order' in the results)"
    else
        "no noise: every dot keeps its rank";
    u.textDisabled("{s}", .{noise_hint});
}

/// HOW THE DOTS CROSS - the sampler (the plan's 4.10): K steps from a list of the powers of two - a slider would show
/// the power, not K, as `SliderOpts.fmt` is not honoured, and seven radio buttons would not fit across the panel -
/// each along the velocity or the average velocity, with a line saying which. Only a wish: `runTheCloud` takes it up
/// on the next frame.
fn drawSampler(u: ui.Ui, s: *State) void {
    const is_open: bool = u.collapsingHeader("How the dots cross", &s.shows_sampler_section);
    if (!is_open) {
        return;
    }
    var steps_index: i32 = @backingInt(s.wanted_steps);
    if (u.combo("steps", &steps_index, &step_labels, .{})) {
        s.wanted_steps = @fromBackingInt(@intCast(steps_index));
    }
    u.setItemTooltip("how many steps each dot takes from t = 1 to t = 0", .{});
    var along_choice: i32 = @backingInt(s.wanted_along);
    _ = u.radioButton("Euler", &along_choice, @backingInt(particles.Along.velocity));
    u.setItemTooltip("each step follows the velocity at the step's start: few steps cut the corners", .{});
    u.sameLine(.{});
    // Counting keeps no average velocity: jumps are the exact field's, and a mean flow's network's.
    const network_has_jumps: bool = s.wanted_source == .network and networkHasJumps(s);
    const jumps_are_offered: bool = choices.jumpsAreOffered(s.wanted_source, networkHasJumps(s));
    u.beginDisabled(!jumps_are_offered);
    _ = u.radioButton("jumps", &along_choice, @backingInt(particles.Along.average_velocity));
    u.endDisabled();
    u.setItemTooltip("each step goes straight to where the exact path is at the step's end: the average velocity " ++
        "over the step, what mean flows learn", .{});
    if (!jumps_are_offered) {
        along_choice = @backingInt(particles.Along.velocity);
    }
    s.wanted_along = @fromBackingInt(@intCast(along_choice));
    const along_hint: []const u8 = if (!jumps_are_offered)
        "Euler only: jumps need the exact field, or a network learning a mean flow"
    else switch (s.wanted_along) {
        .velocity => "each step: the velocity at its start",
        .average_velocity => if (network_has_jumps)
            "each step: the network's average velocity over it"
        else
            "each step lands on the true path",
    };
    u.textDisabled("{s}", .{along_hint});
    drawNoiseSlider(u, s);
    drawR8(u, s);
}

/// THE NETWORK's STATE, a dim line under its choice: how far it has learned and where - its steps, its machine and its
/// loss - or the error that stopped it.
fn drawNetworkStatus(u: ui.Ui, s: *State) void {
    if (s.network_failure) |failure_name| {
        u.textColored(z.colors.red_400, "  the network stopped: {s}", .{failure_name});
        return;
    }
    const machine_name: []const u8 = if (s.machine == .gpu) "GPU" else "CPU";
    u.textDisabled("  step {d} on the {s}, loss {d:.3}", .{ s.network_steps, machine_name, averageLoss(s) });
}

/// THE VELOCITY FIELD's SOURCE (the plan's 4.10): worked out exactly, counted from pairs, or learned by the network -
/// offered once its field is whole - the pairs made at random or sorted - either change starts the cloud afresh - and,
/// while counted or learned, how far the field is from the exact one; while counted, a button to empty the counts.
fn drawFieldSource(u: ui.Ui, s: *State) void {
    const is_open: bool = u.collapsingHeader("The field", &s.shows_field_section);
    if (!is_open) {
        return;
    }
    var source_choice: i32 = @backingInt(s.wanted_source);
    // Minibatch pairs have no closed form (D39): the exact source is not offered for them, nor they for it.
    const exact_is_offered: bool = choices.pairingHasClosedForm(s.wanted_pairing);
    u.beginDisabled(!exact_is_offered);
    _ = u.radioButton("exact (worked out)", &source_choice, @backingInt(FieldSource.exact));
    u.endDisabled();
    u.setItemTooltip("the average slope E[e - x | z_t = z] of the pairs' lines, worked out in closed form - for " ++
        "pairs at random or sorted; minibatch pairs have none", .{});
    _ = u.radioButton("counted (from pairs)", &source_choice, @backingInt(FieldSource.counted));
    u.setItemTooltip("2,048 random pairs a frame splatted into a 64 x 256 grid, each cell the mean slope of the " ++
        "lines through it: flow matching with one number per cell instead of a network", .{});
    // Before every chunk of the grid has come back, part of the network's field is zeros.
    const network_is_offered: bool = networkFieldIsWhole(s);
    u.beginDisabled(!network_is_offered);
    _ = u.radioButton("network (learned)", &source_choice, @backingInt(FieldSource.network));
    u.endDisabled();
    u.setItemTooltip("an MLP u(x, t) trained by flow matching, on the CPU or the GPU: the same random pairs, the " ++
        "squared error to their slopes - its field read back over the grid as it learns", .{});
    drawNetworkStatus(u, s);
    s.wanted_source = @fromBackingInt(source_choice);
    var pairing_choice: i32 = @backingInt(s.wanted_pairing);
    _ = u.radioButton("pairs at random", &pairing_choice, @backingInt(Pairing.independent));
    u.setItemTooltip("each start e joined to any point x of your drawing: flow matching as it is trained", .{});
    const minibatch_is_offered: bool = s.wanted_source != .exact;
    u.beginDisabled(!minibatch_is_offered);
    _ = u.radioButton("minibatch OT", &pairing_choice, @backingInt(Pairing.minibatch));
    u.endDisabled();
    u.setItemTooltip("B starts and B draws of your drawing, each put in order and paired by rank: optimal transport " ++
        "within each group of B - between the two others, nearer the sorted pairs as B grows. No closed form: " ++
        "counted or learned only", .{});
    _ = u.radioButton("sorted", &pairing_choice, @backingInt(Pairing.sorted));
    u.setItemTooltip("each start joined to its own landing T(e) - optimal transport over all the pairs, in one " ++
        "dimension a sort: the lines never cross, so they are the paths - straight, and one Euler step lands " ++
        "right", .{});
    s.wanted_pairing = @fromBackingInt(pairing_choice);
    const wants_minibatch: bool = s.wanted_pairing == .minibatch;
    if (wants_minibatch) {
        _ = u.combo("B", &s.wanted_minibatch_size_index, &minibatch_size_labels, .{});
        u.setItemTooltip("the group's size: 2 is nearly the pairs at random, 64 nearly the sorted ones - the pairs' " ++
            "rank order, (B - 1) / (B + 1)", .{});
        u.textDisabled("  no closed form: the board's exact layers are off", .{});
    }
    const is_learned: bool = s.source != .exact;
    if (is_learned) {
        const learned_name: []const u8 = if (s.source == .counted) "counted" else "network";
        const reference_name: []const u8 = if (pairingHasClosedForm(s)) "exact" else "sorted";
        u.text("  {s} vs {s}: {d:.4}", .{ learned_name, reference_name, s.field_gap });
        if (pairingHasClosedForm(s)) {
            u.setItemTooltip("the RMS distance between this velocity and the exact one, weighted by where the dots " ++
                "are: it shrinks as the field learns", .{});
        } else {
            u.setItemTooltip("minibatch pairs have no exact field: the RMS distance to the sorted pairs' instead - " ++
                "the map's field, which minibatch OT nears as B grows", .{});
        }
    }
    const is_counted: bool = s.source == .counted;
    if (is_counted) {
        if (u.button("Clear the counts", .{})) {
            s.counting_table.clear();
        }
        u.setItemTooltip("empty the grid: the dots go straight across until it fills again", .{});
    }
}

/// A LOSS's FLOOR: a number; or one still being worked out, the exact rows not all fresh; or none - a mean flow's
/// loss weighted by 1 / (e^2 + c) under a small c, another quantity (the plan's 9.8); or none of the pairs' kind -
/// MeanFlow's, whose rows' errors carry the label's scatter times the jump's stretch A (1.11), which grows as the
/// network learns the long jumps (P-A).
const LossFloor = union(enum) {
    working_it_out,
    none,
    grows_with_the_stretch,
    value: f64,
};

/// THE LOSS's FLOOR for the pairing and the method the network trains with (the plan's 1.7 and 1.11): pairs at random,
/// the exact tables' over the times the rows are drawn at (`network.rowTimeWeights`) - once every row is worked out -
/// and sorted pairs, 0: their lines never cross, so one line passes through each point and nothing is averaged. iMF's
/// loss has the same floor while c is large; under a small c it is weighted, and has none. MeanFlow's has none of this
/// kind at any c: its noise is A times iMF's (the plan's 1.11).
fn networkLossFloor(s: *const State) LossFloor {
    const settings: network.Settings = s.network_settings;
    const is_original_mean_flow: bool = settings.method == .original_mean_flow;
    if (is_original_mean_flow) {
        return .grows_with_the_stretch;
    }
    const is_weighted: bool = networkHasJumps(s) and settings.loss_floor_log10 < network.floor_shown_from_log10;
    if (is_weighted) {
        return .none;
    }
    switch (s.pairing) {
        .sorted => return .{ .value = 0.0 },
        // Minibatch pairs have no closed form (D39).
        .minibatch => return .none,
        .independent => {
            const every_row_is_fresh: bool = s.tables.freshRowCount(s.mixture.version) == exact.time_rows;
            if (!every_row_is_fresh) {
                return .working_it_out;
            }
            var row_weights: [exact.time_rows]f64 = undefined;
            network.rowTimeWeights(settings, &row_weights);
            return .{ .value = s.tables.lossFloorOverTimes(s.mixture, &row_weights) };
        },
    }
}

/// THE LEARNING CHART (the plan's 9.8, D25), against the run's seconds on a log scale: the field's gap to the exact one
/// and the sampler's measure through the network's field - both deterministic, so a line falls only as the network
/// learns, where a batch's loss scatters over its floor. Under a mean flow its one jump, and its loss beside it - P-A's
/// comparison (U8). A switch of machine is a violet line across (no jump at one: the plan's G9); the run before, faint,
/// for the comparison a fresh start makes.
fn drawLearningChart(u: ui.Ui, s: *State) void {
    const has_a_line: bool = s.chart_count >= 2;
    if (!has_a_line) {
        u.textDisabled("  the chart starts once the network's field is whole", .{});
        return;
    }
    const has_previous_run: bool = s.previous_count >= 2;
    const previous_count: usize = if (has_previous_run) s.previous_count else 0;
    const previous_jump_count: usize = if (s.previous_had_jumps) previous_count else 0;
    const jump_count: usize = if (s.chart_has_jumps) s.chart_count else 0;
    const previous_share_count: usize = if (s.previous_had_point_shares) previous_count else 0;
    const share_count: usize = if (s.chart_has_point_shares) s.chart_count else 0;
    const chart_series = [_]plot_ui.Series{
        .{
            .xs = s.previous_seconds[0..previous_count],
            .ys = s.previous_gaps[0..previous_count],
            .spec = .{ .color = previous_run_color, .thickness = 1.5 },
        },
        .{
            .xs = s.previous_seconds[0..previous_count],
            .ys = s.previous_distances[0..previous_count],
            .spec = .{ .color = previous_run_color, .thickness = 1.5 },
        },
        .{
            .xs = s.chart_seconds[0..s.chart_count],
            .ys = s.chart_gaps[0..s.chart_count],
            .spec = .{ .color = field_gap_color, .thickness = 2.0 },
        },
        .{
            .xs = s.chart_seconds[0..s.chart_count],
            .ys = s.chart_distances[0..s.chart_count],
            .spec = .{ .color = distance_color, .thickness = 2.0 },
        },
        .{
            .xs = s.previous_seconds[0..previous_jump_count],
            .ys = s.previous_one_jumps[0..previous_jump_count],
            .spec = .{ .color = previous_run_color, .thickness = 1.5 },
        },
        .{
            .xs = s.chart_seconds[0..jump_count],
            .ys = s.chart_one_jumps[0..jump_count],
            .spec = .{ .color = one_jump_color, .thickness = 2.0 },
        },
        .{
            .xs = s.previous_seconds[0..previous_jump_count],
            .ys = s.previous_losses[0..previous_jump_count],
            .spec = .{ .color = previous_run_color, .thickness = 1.5 },
        },
        .{
            .xs = s.chart_seconds[0..jump_count],
            .ys = s.chart_losses[0..jump_count],
            .spec = .{ .color = loss_color, .thickness = 2.0 },
        },
        .{
            .xs = s.previous_seconds[0..previous_share_count],
            .ys = s.previous_off_point_shares[0..previous_share_count],
            .spec = .{ .color = previous_run_color, .thickness = 1.5 },
        },
        .{
            .xs = s.chart_seconds[0..share_count],
            .ys = s.chart_off_point_shares[0..share_count],
            .spec = .{ .color = off_point_share_color, .thickness = 2.0 },
        },
        .{
            .kind = .inf_lines,
            .xs = s.switch_seconds[0..s.switch_count],
            .ys = &.{},
            .inflines = .{ .color = switch_color, .thickness = 1.0 },
        },
    };
    const available: Vec2 = u.getContentRegionAvail();
    // An untitled plot's hit target has one id, which the board's plots have: this one is pushed apart.
    u.pushId("learning chart");
    defer u.popId();
    // No legend inside: wherever it sat it covered a line. The readout's coloured numbers above name the lines
    // (`drawNetworkReadout`).
    const height: f32 = if (s.panel_is_narrow) chart_height_narrow else chart_height;
    plot_ui.show(u, &s.chart_plot_state, .{ available[0], height }, &chart_series, .{
        .interactive = false,
        .auto_fit = true,
        .y_log = true,
        .show_legend = false,
        .x_label = "seconds",
    });
}

/// A NETWORK's NAME on the chart and in R8's legend (the plan's 9.8, U7): its method and what it outputs - and for flow
/// matching's landing network whose loss.
fn networkName(settings: network.Settings) []const u8 {
    return switch (settings.method) {
        .flow_matching => switch (settings.output) {
            .velocity => "flow matching",
            .landing => switch (settings.loss_on) {
                .velocities => "flow matching, landing out (JiT's loss)",
                .landings => "flow matching, landing out (DynaFlow+'s loss)",
            },
        },
        .improved_mean_flow => switch (settings.output) {
            .velocity => "iMF",
            .landing => "iMF, landing out (pMF)",
        },
        .original_mean_flow => switch (settings.output) {
            .velocity => "MeanFlow",
            .landing => "MeanFlow, landing out",
        },
    };
}

/// A TRIANGLE CELL's COLOUR (`drawTriangle`): the colormap at the place of its RMS error on a log scale, from
/// `triangle_least_error` and below to `triangle_most_error` and above - the colorbar's.
fn triangleCellColor(cell_error: f64) Color {
    const least_log: f64 = log10(triangle_least_error);
    const error_log: f64 = log10(@max(cell_error, triangle_least_error));
    const error_share: f64 = @min((error_log - least_log) / (log10(triangle_most_error) - least_log), 1.0);
    return z.plot_core.sampleBuiltinColormap(triangle_colormap, @floatCast(error_share));
}

/// THE SHARE OF A STEP's JUMP ROWS a cell's square holds (`drawTriangle`): r in its sixteenth from m / 16 and t in its
/// sixteenth up to k / 16 - off the diagonal 2 dG(r) dG(t), the earlier draw in one sixteenth and the later in the
/// other; on it dG^2, both draws in the one sixteenth (`network.jumpTimeShare`).
fn cellJumpShare(cell: network.TriangleCell) f64 {
    const step_length: f64 = 1.0 / _f64(network.triangle_steps);
    const time_share: f64 = network.jumpTimeShare(cell.time) - network.jumpTimeShare(cell.time - step_length);
    const landing_share: f64 =
        network.jumpTimeShare(cell.landing_time + step_length) - network.jumpTimeShare(cell.landing_time);
    const is_on_the_diagonal: bool = cell.landing_step + 1 == cell.time_step;
    return if (is_on_the_diagonal) time_share * landing_share else 2.0 * time_share * landing_share;
}

/// THE CELL UNDER THE POINTER on the triangle's plot, if the pointer is over a jump: t's sixteenth up to k / 16, r's
/// from m / 16, r < t.
fn triangleCellUnderPointer(s: *const State) ?network.TriangleCell {
    const pointer: [2]f64 = s.triangle_plot_state.getPlotMousePos();
    const time: f64 = pointer[0];
    const landing_time: f64 = pointer[1];
    const is_a_jump: bool = landing_time >= 0.0 and landing_time < time and time < 1.0;
    if (!is_a_jump) {
        return null;
    }
    const steps: f64 = _f64(network.triangle_steps);
    const steps_before_the_start: u32 = @floor(time * steps);
    const time_step: u32 = steps_before_the_start + 1;
    const landing_step: u32 = @floor(landing_time * steps);
    return network.triangleCell(network.triangleCellIndex(landing_step, time_step));
}

/// THE JUMPS' TRIANGLE (the plan's 9.8, U9): every jump of the triangle (`network.triangleCell`) - t across as on the
/// board, r up - each cell its RMS error, the network's u against the exact one over the 64 places where p_t's mass is,
/// on a log scale through the colormap, its colorbar beside it (`triangleCellColor`), drawn once every cell was read
/// at the places as they are; over it, white, the lines inside which a quarter, a half and three quarters of a step's
/// jump rows fall (`jumpRowContours`); the diagonal r = t, flow matching's rows; the corner (t, r) = (1, 0), the one
/// jump. Where training draws its rows and where the network is still wrong, read together. A cell under the pointer
/// names its jump, its error and its share of the jump rows.
fn drawTriangle(u: ui.Ui, s: *State) void {
    // Minibatch pairs have no exact jumps to hold the network's against (D39).
    if (!pairingHasClosedForm(s)) {
        u.textDisabled("  its jumps' errors: no closed form for minibatch pairs", .{});
        return;
    }
    const is_fresh: bool = triangleIsFresh(s);
    if (is_fresh) {
        u.textColored(network_error_color, "  its jumps' errors, t back to r", .{});
    } else {
        u.textDisabled("  its jumps' errors, t back to r: being read", .{});
    }
    u.setItemTooltip("every jump from t back to r, in sixteenths: its colour how far the network's u is from the " ++
        "exact one where the dots are (RMS over 64 places) - the colorbar's log10, from 0.01 (dark) to 10 " ++
        "(yellow); the white lines hold a quarter, a half and three quarters of the rows a step jumps; the " ++
        "diagonal r = t is flow matching's rows; the ring at t = 1, r = 0 the one jump. Where training draws its " ++
        "rows, and where the network is still wrong", .{});
    const widest_side: f32 = if (s.panel_is_narrow) triangle_widest_side_narrow else triangle_widest_side;
    const side: f32 = @min(u.getContentRegionAvail()[0] - colorbar_width, widest_side);
    // An untitled plot's hit target has one id, which the board's plots have: this one is pushed apart.
    u.pushId("jumps' triangle");
    defer u.popId();
    plot_ui.show(u, &s.triangle_plot_state, .{ side + colorbar_width, side }, &.{}, .{
        .interactive = false,
        .x_label = "t, the jump's start",
        .y_label = "r, its landing",
        .x_tick_values = &triangle_tick_values,
        .x_tick_labels = &triangle_tick_labels,
        .y_tick_values = &triangle_tick_values,
        .y_tick_labels = &triangle_tick_labels,
        .colorbar = .{
            .cmap = triangle_colormap,
            .min = log10(triangle_least_error),
            .max = log10(triangle_most_error),
            .ticks = 4,
            .label_decimals = 0,
            .label = "log10",
        },
    });
    const is_hovered: bool = u.isItemHovered(.{});
    const draw_list: *ui.DrawList = u.getDrawList() orelse return;
    const plot: *const plot_ui.PlotState = &s.triangle_plot_state;
    var cell_errors: [network.triangle_cells]f64 = undefined;
    if (is_fresh) {
        network.triangleErrors(&s.network_field, &s.triangle_places, &cell_errors);
        const step_length: f64 = 1.0 / _f64(network.triangle_steps);
        for (cell_errors, 0..) |cell_error, cell_index| {
            const cell: network.TriangleCell = network.triangleCell(_u32(cell_index));
            const wire: u32 = triangleCellColor(cell_error).toWire();
            // The cell's square, t its sixteenth up to its own and r its sixteenth from its own - on the diagonal, the
            // half below r = t, where the jumps are.
            const lower_left: Vec2 = plot.plotToPixels(.{ cell.time - step_length, cell.landing_time });
            const lower_right: Vec2 = plot.plotToPixels(.{ cell.time, cell.landing_time });
            const upper_right: Vec2 = plot.plotToPixels(.{ cell.time, cell.landing_time + step_length });
            const is_on_the_diagonal: bool = cell.landing_step + 1 == cell.time_step;
            if (is_on_the_diagonal) {
                draw_list.addTriangleFilled(u.drawListAllocator(), lower_left, lower_right, upper_right, wire);
                continue;
            }
            const square: z.Rectangle = .{
                .x = lower_left[0],
                .y = upper_right[1],
                .width = upper_right[0] - lower_left[0],
                .height = lower_left[1] - upper_right[1],
            };
            draw_list.addRectFilled(u.drawListAllocator(), square, wire);
        }
    }
    // The contours' dark edges first, all of them, then the white lines over them: no edge crosses a line.
    for (s.contour_segments[0..s.contour_segment_count]) |segment| {
        const from: Vec2 = plot.plotToPixels(segment.from);
        const to: Vec2 = plot.plotToPixels(segment.to);
        draw_list.addLine(u.drawListAllocator(), from, to, contour_edge_color.toWire(), 3.5);
    }
    for (s.contour_segments[0..s.contour_segment_count]) |segment| {
        const from: Vec2 = plot.plotToPixels(segment.from);
        const to: Vec2 = plot.plotToPixels(segment.to);
        draw_list.addLine(u.drawListAllocator(), from, to, contour_color.toWire(), 1.5);
    }
    const diagonal_start: Vec2 = plot.plotToPixels(.{ 0.0, 0.0 });
    const diagonal_end: Vec2 = plot.plotToPixels(.{ 1.0, 1.0 });
    draw_list.addLine(u.drawListAllocator(), diagonal_start, diagonal_end, z.colors.slate_400.toWire(), 1.0);
    const one_jump_pixel: Vec2 = plot.plotToPixels(.{ 1.0, 0.0 });
    draw_list.addCircle(u.drawListAllocator(), one_jump_pixel, 5.0, one_jump_color.toWire(), 2.0, 0);
    // A CELL's NUMBERS on two lines under the triangle, not in a tooltip - a phone has no pointer to hover with, and
    // a tooltip by the panel's right edge runs off the window: the cell under the pointer, or else the one jump.
    const steps: u32 = network.triangle_steps;
    const one_jump: network.TriangleCell = network.triangleCell(network.triangleCellIndex(0, steps));
    const pointed_cell: ?network.TriangleCell = if (is_hovered) triangleCellUnderPointer(s) else null;
    const cell: network.TriangleCell = pointed_cell orelse one_jump;
    const is_the_one_jump: bool = cell.landing_step == 0 and cell.time_step == steps;
    if (is_the_one_jump) {
        u.textDisabled("  the one jump, t 1 to r 0", .{});
    } else {
        u.textDisabled("  from t {d}/{d} to r {d}/{d}", .{ cell.time_step, steps, cell.landing_step, steps });
    }
    const share_percent: f64 = 100.0 * cellJumpShare(cell);
    if (is_fresh) {
        const cell_index: u32 = network.triangleCellIndex(cell.landing_step, cell.time_step);
        u.text("  error {d:.3}, {d:.2}% of rows", .{ cell_errors[cell_index], share_percent });
    } else {
        u.text("  {d:.2}% of the jump rows", .{share_percent});
    }
    u.setItemTooltip("the cell's RMS error - the network's u against the exact one over its 64 places - and the " ++
        "share of a step's jump rows drawn in its square: point at a cell to read it", .{});
}

/// THE NETWORK's READOUT: its loss - the last batches' mean - against the floor, as a number; its steps a second and
/// a batch's; the two measures of the chart, now; and the chart.
fn drawNetworkReadout(u: ui.Ui, s: *State) void {
    const has_trained: bool = s.network_steps > 0;
    if (!has_trained) {
        return;
    }
    const loss_average: f64 = averageLoss(s);
    const loss_floor: LossFloor = networkLossFloor(s);
    switch (loss_floor) {
        .value => |floor_value| {
            u.textColored(loss_color, "loss {d:.3}, its floor {d:.3}", .{ loss_average, floor_value });
        },
        .working_it_out => u.textColored(loss_color, "loss {d:.3}, its floor: working it out", .{loss_average}),
        .none => u.textColored(loss_color, "loss {d:.3}, unweighted; no floor while c is small", .{loss_average}),
        .grows_with_the_stretch => {
            u.textColored(loss_color, "loss {d:.3}, unweighted; no floor (P-A)", .{loss_average});
        },
    }
    const has_the_stretched_noise: bool = loss_floor == .grows_with_the_stretch;
    if (has_the_stretched_noise) {
        u.setItemTooltip("the loss: the mean of the last {d} batches'. MeanFlow takes du/dt along each pair's own " ++
            "e - x, so a row's error carries the label's scatter times the jump's stretch A = 1 - (t - r) du/dz " ++
            "(the plan's 1.11): no floor of the pairs' kind, and as the network learns the long jumps, A grows. " ++
            "iMF's paper finds this loss flat while the one jump improves (its Figure 3) - P-A, read on the chart: " ++
            "the yellow line beside the rose one, and iMF's run before, faint", .{loss_average_batches});
    } else {
        u.setItemTooltip("the loss: the mean of the last {d} batches' - one batch's scatters too much to read " ++
            "against the floor. The floor: the pairs' slopes scatter around their average, so no field's squared " ++
            "error gets under it - sorted pairs never cross, and theirs is 0. What learning removes is the excess " ++
            "over it: the field's error, squared - the chart's orange line", .{loss_average_batches});
    }
    const runs_on_the_gpu: bool = s.machine == .gpu;
    const steps_per_submission: u32 = if (runs_on_the_gpu) s.steps_per_batch else s.steps_per_job;
    const submission_name: []const u8 = if (runs_on_the_gpu) "batch" else "job";
    u.textDisabled("  {d:.0} steps a second, {d} a {s}", .{
        s.steps_per_second,
        steps_per_submission,
        submission_name,
    });
    const has_a_point: bool = s.chart_count > 0;
    if (has_a_point) {
        const newest: usize = s.chart_count - 1;
        u.textColored(field_gap_color, "  field's gap {d:.4}", .{s.chart_gaps[newest]});
        u.setItemTooltip("the RMS distance between the network's velocity and the exact one over the board, " ++
            "weighted by where the dots are", .{});
        u.sameLine(.{});
        u.textColored(distance_color, "W1 at {d} steps {d:.4}", .{ s.steps.count(), s.chart_distances[newest] });
        u.setItemTooltip("where 512 fixed noises - the noise's own quantiles - land through the network's field in " ++
            "the sampler's steps, against your drawing: the bins' number, without their scatter", .{});
        if (s.chart_has_jumps) {
            u.textColored(one_jump_color, "  one jump {d:.4}", .{s.chart_one_jumps[newest]});
            u.setItemTooltip("the same 512 noises carried to t = 0 in ONE jump, along the network's u(z, 0, 1): " ++
                "what one-step generation lands on, against your drawing", .{});
            u.sameLine(.{});
        }
        u.textColored(field_gap_color, "  near the data {d:.4}", .{s.chart_gaps_near_the_data[newest]});
        u.setItemTooltip("the field's gap over t from 1/4 to 0 alone: there the exact velocity in the gaps between " ++
            "bumps grows like 1/t, which a velocity network must output and a landing network need not - compare " ++
            "the two outputs' runs (the plan's P-B)", .{});
        if (s.chart_has_point_shares) {
            u.textColored(off_point_share_color, "  off the points {d:.4}", .{s.chart_off_point_shares[newest]});
            u.setItemTooltip("the share of the same 512 noises the sampler's steps land away from every point of " ++
                "the training set: 0 when the network only repeats the set, as the set's exact field does; higher " ++
                "as it fills in between, as your drawing's own field would", .{});
        }
        u.textDisabled("  this run: {s}", .{networkName(s.chart_run_settings)});
        const has_previous_run: bool = s.previous_count >= 2;
        if (has_previous_run) {
            u.textDisabled("  grey, the run before: {s}", .{networkName(s.previous_run_settings)});
        }
        u.textDisabled("  violet: a switch of machine", .{});
    }
    drawLearningChart(u, s);
    if (networkHasJumps(s)) {
        drawTriangle(u, s);
    }
}

/// THE MACHINE (the plan's D8): the CPU - the kit's own kernels on their twin, in a job off the frame's thread - or the
/// GPU, offered once its pipelines are made; where the network trains, and a switch waiting for the work in flight.
fn drawMachine(u: ui.Ui, s: *State) void {
    var machine_choice: i32 = @backingInt(s.wanted_machine);
    const chose_the_cpu: bool = u.radioButton("CPU", &machine_choice, @backingInt(Machine.cpu));
    u.setItemTooltip("the kit's own kernels, run by their CPU twin in a job off the frame's thread: slower, and a " ++
        "breakpoint in any of them stops there", .{});
    u.sameLine(.{});
    const gpu_is_ready: bool = gpuIsReady(s);
    u.beginDisabled(!gpu_is_ready);
    const chose_the_gpu: bool = u.radioButton("GPU", &machine_choice, @backingInt(Machine.gpu));
    u.endDisabled();
    u.setItemTooltip("the same kernels on the device, in batches of steps - the page moves there by itself once " ++
        "they are ready, unless you have chosen", .{});
    s.wanted_machine = @fromBackingInt(machine_choice);
    // A machine the visitor chose stands: the start's hand-over is no longer due.
    if (chose_the_cpu or chose_the_gpu) {
        s.start_hand_over_is_due = false;
    }
    if (s.gpu_pipe) |*pipe| {
        const progress: network.Pipe.PipelineProgress = pipe.pipelineProgress();
        const is_preparing: bool = !progress.isComplete();
        if (is_preparing) {
            u.sameLine(.{});
            u.textDisabled("preparing its kernels {d}/{d}", .{ progress.ready, progress.total });
        }
    } else {
        u.sameLine(.{});
        u.textDisabled("no GPU here", .{});
    }
    const trains_where: []const u8 = switch (s.machine) {
        .gpu => "on the GPU, in batches",
        .cpu => if (!jobs.parallel())
            "on this thread: the frame waits"
        else if (z.host.is_browser)
            "in a Web Worker, in jobs"
        else
            "on a thread of its own, in jobs",
    };
    u.textDisabled("  it trains {s}", .{trains_where});
    const switch_is_pending: bool = s.wanted_machine != s.machine;
    if (switch_is_pending) {
        u.textDisabled("  switching once the work in flight has landed", .{});
    }
}

/// WHAT THE NETWORK OUTPUTS (the plan's 1.12, 9.7, D24): a velocity or a landing - and for flow matching's landing
/// network, which loss. Each a fresh network: its output would mean something else. Says whether either changed.
fn drawOutputChoice(u: ui.Ui, wanted: *network.Settings) bool {
    const output_before: network.Output = wanted.output;
    const loss_before: network.LossOn = wanted.loss_on;
    var output_choice: i32 = @intCast(@backingInt(wanted.output));
    _ = u.radioButton("velocity out", &output_choice, @backingInt(network.Output.velocity));
    u.setItemTooltip("the network outputs a velocity: the field itself", .{});
    u.sameLine(.{});
    _ = u.radioButton("landing out", &output_choice, @backingInt(network.Output.landing));
    u.setItemTooltip("x-prediction: the network outputs the point on your drawing's axis that its chord - or its " ++
        "tangent - is headed for, x-hat, read as a velocity (z - x-hat) / t wherever one is wanted (JiT, " ++
        "DynaFlow+, pMF): a bounded answer, which bump, where a velocity near the data grows like 1/t", .{});
    wanted.output = @fromBackingInt(@intCast(output_choice));
    const offers_the_loss: bool = wanted.method == .flow_matching and wanted.output == .landing;
    if (offers_the_loss) {
        var loss_choice: i32 = @intCast(@backingInt(wanted.loss_on));
        u.textDisabled("  loss on", .{});
        u.sameLine(.{});
        _ = u.radioButton("velocities", &loss_choice, @backingInt(network.LossOn.velocities));
        u.setItemTooltip("JiT's: the landing read as a velocity, against the pair's slope - the same loss as a " ++
            "velocity network's", .{});
        u.sameLine(.{});
        _ = u.radioButton("landings", &loss_choice, @backingInt(network.LossOn.landings));
        u.setItemTooltip("DynaFlow+'s: x-hat against the pair's own x - the velocity's error times t, squared: the " ++
            "rows near the data weigh less", .{});
        wanted.loss_on = @fromBackingInt(@intCast(loss_choice));
    }
    const loss_moved: bool = offers_the_loss and wanted.loss_on != loss_before;
    return wanted.output != output_before or loss_moved;
}

/// HOW THE NETWORK TRAINS (the plan's 9.7): flow matching, Improved Mean Flows or the original MeanFlow. A change makes
/// a fresh network - its output would mean something else - with a mean flow's own share of jump rows and floor c, its
/// paper's (`network.Method.papersKnobs`). Says whether the method changed.
fn drawMethodChoice(u: ui.Ui, wanted: *network.Settings) bool {
    const method_before: network.Method = wanted.method;
    var method_choice: i32 = @intCast(@backingInt(wanted.method));
    _ = u.radioButton("flow matching", &method_choice, @backingInt(network.Method.flow_matching));
    u.setItemTooltip("every row at h = 0: the network learns the velocity, the average of the pairs' slopes", .{});
    // The two mean flows side by side, on a line of their own: the three on one line pass the panel's 28 characters.
    _ = u.radioButton("iMF", &method_choice, @backingInt(network.Method.improved_mean_flow));
    u.setItemTooltip("Improved Mean Flows: half the rows jump from t to an earlier r, and the network learns the " ++
        "average velocity over the jump, u(z, t, t - r), through v = u + (t - r) du/dt - so one jump can cross " ++
        "the board", .{});
    u.sameLine(.{});
    _ = u.radioButton("MeanFlow", &method_choice, @backingInt(network.Method.original_mean_flow));
    u.setItemTooltip("the original MeanFlow: a quarter of the rows jump, and du/dt is taken along each pair's own " ++
        "e - x where iMF takes the network's own velocity - the same aim, through the label's scatter times the " ++
        "jump's stretch (the plan's 1.11): where your drawing has a gap, its loss climbs as it learns (P-A)", .{});
    wanted.method = @fromBackingInt(@intCast(method_choice));
    const method_moved: bool = wanted.method != method_before;
    if (method_moved) {
        wanted.* = wanted.withPapersKnobs();
    }
    return method_moved;
}

/// A MEAN FLOW's KNOBS (the plan's D10), live - the network means the same with any: the share of each step's rows that
/// jump, and the floor c under each row's weight 1 / (|e|^2 + c), on its log10.
fn drawMeanFlowKnobs(u: ui.Ui, s: *State) void {
    _ = u.slider("jump share", &s.network_settings.jump_share, .{ .min = 0.0, .max = 1.0 });
    u.setItemTooltip("the share of each step's rows that jump: the rest learn the velocity, as flow matching does. " ++
        "iMF's paper: a half; MeanFlow's: a quarter", .{});
    const floor_range: ui.SliderOpts = .{ .min = network.lowest_loss_floor_log10, .max = 4.0 };
    _ = u.slider("log10 of c", &s.network_settings.loss_floor_log10, floor_range);
    u.setItemTooltip("the floor c under each row's weight, 1 / (e^2 + c). iMF's 0.01 and MeanFlow's 0.001 weigh " ++
        "every row's error alike - in one dimension that leans the answer toward the posterior's mode, the heavier " ++
        "bump. At 10^4 the weight is a constant: plain squared error, the average", .{});
    u.textDisabled("  {d} of {d} rows jump; c {d:.3}", .{
        s.network_settings.jumpRows(),
        network.rows_per_step,
        s.network_settings.lossFloor(),
    });
}

/// THE NETWORK's SECTION (the plan's 4.10 and 9.7): train or pause, start afresh; its shape, activation, optimiser and
/// method - a change of any makes a fresh network, if the kit can hold its shape - its rate and SGD's momentum, and a
/// mean flow's knobs, which the next batch takes up; then its state in a line - its readout is Learning's (U10).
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
    drawMachine(u, s);
    var wanted: network.Settings = s.network_settings;
    const layers_range: ui.SliderOpts = .{ .min = 1.0, .max = _f32(network.most_hidden_layers) };
    const layers_moved: bool = u.slider("hidden layers", &wanted.hidden_layer_count, layers_range);
    const width_range: ui.SliderOpts = .{ .min = _f32(narrowest_layer), .max = _f32(widest_layer) };
    const width_moved: bool = u.slider("width", &wanted.hidden_width, width_range);
    var activation_index: i32 = @intCast(@backingInt(wanted.activation));
    const activation_moved: bool = u.combo("activation", &activation_index, &activation_names, .{});
    wanted.activation = @fromBackingInt(@intCast(activation_index));
    var optimizer_index: i32 = @intCast(@backingInt(wanted.optimizer));
    const optimizer_moved: bool = u.combo("optimiser", &optimizer_index, &optimizer_names, .{});
    wanted.optimizer = @fromBackingInt(@intCast(optimizer_index));
    const method_moved: bool = drawMethodChoice(u, &wanted);
    const output_moved: bool = drawOutputChoice(u, &wanted);
    const training_moved: bool = method_moved or output_moved;
    const network_is_other: bool = layers_moved or width_moved or activation_moved or optimizer_moved or
        training_moved;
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
    if (networkHasJumps(s)) {
        drawMeanFlowKnobs(u, s);
    }
    drawNetworkStatus(u, s);
}

/// LEARNING (the plan's 9.8, D26): the network's readout - its loss against the floor, its speed, the chart's measures
/// now - the learning chart, and under a mean flow the jumps' triangle; a line until the network has taken a step.
fn drawLearning(u: ui.Ui, s: *State) void {
    const is_open: bool = u.collapsingHeader("Learning", &s.shows_learning_section);
    if (!is_open) {
        return;
    }
    const has_trained: bool = s.network_steps > 0;
    if (!has_trained) {
        u.textDisabled("  the network has not taken a step yet", .{});
        return;
    }
    drawNetworkReadout(u, s);
}

/// THE CHORD's END BUTTONS (the plan's 9.5, P1, as the explainer's): one jump - back to t = 0 - half way, and the
/// boundary - r = t, where the chord is the tangent and u reads v.
fn drawChordEndButtons(u: ui.Ui, s: *State) void {
    if (u.button("one jump", .{})) {
        s.probe_landing_time = 0.0;
    }
    u.setItemTooltip("the chord back to t = 0: one jump from the point lands where its path does", .{});
    u.sameLine(.{});
    if (u.button("half way", .{})) {
        s.probe_landing_time = @round(0.5 * s.probe_time * chord_end_steps) / chord_end_steps;
    }
    u.sameLine(.{});
    if (u.button("the boundary", .{})) {
        s.probe_landing_time = s.probe_time;
    }
    u.setItemTooltip("r = t: the chord shrinks onto the tangent and u reads v - u(z, t, t) = v(z, t), the boundary " ++
        "iMF reads its velocity from", .{});
}

/// THE TWO WIRES AT THE PROBE (the plan's 9.5, P5; 1.11; the explainer's Figures 7 and 8), while "the two wires" is
/// ticked and the pairs are at random: for the probe's pairs - the posterior's quantiles, as the violet lines - each
/// one's error under iMF, v - (e - x), the direction its own velocity; and under MeanFlow, whose direction is the
/// pair's e - x: [u + (t - r) d_t u] - A (e - x), A = 1 - (t - r) d_z u. Both centred on zero - one aim - MeanFlow's
/// scattered |A| times wider: the label's own noise, magnified by the jump's stretch.
fn drawTwoWires(u: ui.Ui, s: *State, chord: exact.ChordAnswer) void {
    exact.pairsThrough(s.mixture, s.probe_time, s.probe_place, &s.probe_pairs);
    const chord_length: f64 = s.probe_time - s.probe_landing_time;
    const place_free_part: f64 = chord.average_velocity + chord_length * chord.time_rate;
    const stretch: f64 = 1.0 - chord_length * chord.place_rate;
    var imf_errors: [probe_pair_count]f64 = undefined;
    var mean_flow_errors: [probe_pair_count]f64 = undefined;
    for (&imf_errors, &mean_flow_errors, 0..) |*imf_error, *mean_flow_error, pair_index| {
        const share_below: f64 = (_f64(pair_index) + 0.5) / _f64(probe_pair_count);
        const data_x: f64 = s.probe_pairs.quantileDataX(share_below);
        const label: f64 = s.probe_pairs.noiseEnd(data_x) - data_x;
        imf_error.* = chord.velocity - label;
        mean_flow_error.* = place_free_part - stretch * label;
    }
    u.textColored(tangent_color, "  iMF's errors: spread {d:.3}", .{chord.label_spread});
    u.setItemTooltip("iMF takes u's derivative along its own velocity, so each pair's error is v - (e - x): the " ++
        "label's own scatter through the point, sd(e - x | z)", .{});
    const mean_flow_spread: f64 = @abs(stretch) * chord.label_spread;
    u.textColored(jvp_color, "  MeanFlow's: {d:.3}, {d:.2} times", .{ mean_flow_spread, @abs(stretch) });
    u.setItemTooltip("MeanFlow (MF) takes the derivative along each pair's own e - x: its error is " ++
        "[u + (t - r) d_t u] - A (e - x), the label's scatter times the jump's stretch A - the same aim. Where the " ++
        "jump squeezes (A < 1) MeanFlow's errors are the narrower; near the path that divides the bumps A is in the " ++
        "thousands - the stretch background shows where", .{});
    var imf_rows: [probe_pair_count]f64 = @splat(wire_rows[0]);
    var mean_flow_rows: [probe_pair_count]f64 = @splat(wire_rows[1]);
    const wire_series = [_]plot_ui.Series{
        .{
            .kind = .scatter,
            .xs = &imf_errors,
            .ys = &imf_rows,
            .spec = .{ .color = tangent_color, .marker = .circle, .markers_only = true },
        },
        .{
            .kind = .scatter,
            .xs = &mean_flow_errors,
            .ys = &mean_flow_rows,
            .spec = .{ .color = jvp_color, .marker = .circle, .markers_only = true },
        },
    };
    const available: Vec2 = u.getContentRegionAvail();
    // An untitled plot's hit target has one id, which the board's plots have: this one is pushed apart.
    u.pushId("two wires");
    defer u.popId();
    plot_ui.show(u, &s.wires_plot_state, .{ available[0], wires_plot_height }, &wire_series, .{
        .interactive = false,
        .auto_fit = true,
        .show_legend = false,
        .x_label = "each pair's error",
        .y_tick_values = &wire_rows,
        .y_tick_labels = &wire_row_names,
    });
}

/// THE PROBE's READOUT (the plan's 9.5), under its box while it shows and the dots run: its point and the chord's end;
/// v of the field the dots read against the exact one; the chord's slope u and where it lands; the foot, x_hat; then,
/// for pairs at random, du/dt with its two legs and MeanFlow's identity - v against u + (t - r) du/dt, each term in its
/// colour - and the jump's stretch; for sorted pairs, that the path is straight. Then the chord's end's buttons and the
/// identity's box.
fn drawProbeReadout(u: ui.Ui, s: *State) void {
    const has_reading: bool = s.shows_probe and s.cloud_has_started and s.chord_key != null;
    if (!has_reading) {
        return;
    }
    if (!pairingHasClosedForm(s)) {
        u.textDisabled("  no closed form for minibatch pairs: no exact chord here", .{});
        return;
    }
    const reading: ProbeReading = readTheProbe(s);
    const chord: exact.ChordAnswer = reading.chord;
    const chord_length: f64 = s.probe_time - s.probe_landing_time;
    u.textDisabled("  at t = {d:.2}, z = {d:.2}, r = {d:.3}:", .{ s.probe_time, s.probe_place, s.probe_landing_time });
    u.textColored(tangent_color, "  v {d:.3}", .{reading.velocity});
    u.setItemTooltip("the velocity of the field the dots read here: the green tangent's slope", .{});
    u.sameLine(.{});
    u.textDisabled("(exact {d:.3})", .{chord.velocity});
    u.setItemTooltip("the exact velocity: the average slope of every pair through the point", .{});
    u.textColored(chord_color, "  u {d:.3}, lands at {d:.3}", .{ chord.average_velocity, chord.landing });
    u.setItemTooltip("the average velocity from here back to r: the pink chord's slope, to where the path is at r - " ++
        "what a mean flow learns. Drag the pink handle along the path to move r", .{});
    u.textColored(chord_color, "  its foot x-hat {d:.3}", .{chord.foot});
    u.setItemTooltip("where the chord, prolonged, meets t = 0: x-hat = z - t u, the landing this chord predicts - " ++
        "what an x-predicting network outputs (pMF). At r = t it is the denoiser, E[x | z_t]; at r = 0 the " ++
        "landing itself", .{});
    if (networkChordAtTheProbe(s)) |network_chord| {
        u.textColored(network_color, "  network: u {d:.3}, lands at {d:.3}, foot {d:.3}", .{
            network_chord.average_velocity,
            network_chord.landing,
            network_chord.foot,
        });
        u.setItemTooltip("the network's own average velocity from here back to r, read from its field - the " ++
            "orange dashed chord - beside the exact one above", .{});
        u.textColored(network_color, "  its V = u + (t - r) du/dt {d:.3}, v-hat {d:.3}", .{
            network_chord.compound_velocity,
            network_chord.velocity,
        });
        u.setItemTooltip("du/dt as the point rides the network's own path, along its v-hat, r held - the " ++
            "derivative iMF takes. V is what its loss regresses onto e - x; where it has learned, V = v-hat: the " ++
            "identity, holding inside the network", .{});
        u.textDisabled("  the identity's residual V - v-hat {d:.3}", .{
            network_chord.compound_velocity - network_chord.velocity,
        });
    }
    const reads_a_landing_network: bool = s.source == .network and s.network_settings.output == .landing;
    if (reads_a_landing_network) {
        const outputs_the_chord_foot: bool = networkHasJumps(s);
        if (outputs_the_chord_foot) {
            u.textDisabled("  the network outputs that foot: the orange diamond", .{});
            u.setItemTooltip("a landing network's own output here, x-hat(z, t, r): where its chord to r, prolonged, " ++
                "meets t = 0 (pMF) - read as its u, (z - x-hat) / t", .{});
        } else {
            const network_landing: f64 = s.probe_place - s.probe_time * reading.velocity;
            u.textColored(network_color, "  the network outputs x-hat {d:.3}", .{network_landing});
            u.setItemTooltip("a landing network's own output here: where its green tangent lands at t = 0 - its " ++
                "denoiser, E[x | z_t], once learned - read as the velocity (z - x-hat) / t", .{});
        }
    }
    switch (s.pairing) {
        .independent => {
            u.textColored(jvp_color, "  du/dt {d:.3} = {d:.3} + {d:.3}", .{
                chord.rate_along_path,
                chord.time_rate,
                chord.velocity * chord.place_rate,
            });
            u.setItemTooltip("u's rate as the point rides its path, r held - measured by differences along the path " ++
                "- and its two legs: d_t u (the place held) plus v d_z u (the time held). Their sum is the JVP " ++
                "iMF takes along its own velocity", .{});
            const identity_side: f64 = chord.average_velocity + chord_length * chord.rate_along_path;
            u.textDisabled("  u + (t - r) du/dt = {d:.3}", .{identity_side});
            u.setItemTooltip("MeanFlow's identity, v = u + (t - r) du/dt: move t by dt and the area under v gains " ++
                "v dt, the chord's rectangle u dt on its side and (t - r) du on its top. The page measured du/dt " ++
                "without it, so this line holding is a check", .{});
            u.sameLine(.{});
            u.textColored(tangent_color, "v {d:.3}", .{chord.velocity});
            u.textDisabled("  stretch A {d:.2}", .{chord.stretch});
            u.setItemTooltip("how much the jump to r magnifies a small move of the point, dZ/dz = p_t(z) / p_r(Z): " ++
                "large where paths fan out to different bumps - there MeanFlow's training noise is A times iMF's", .{});
        },
        .sorted => {
            u.textDisabled("  sorted pairs: the path is straight -", .{});
            u.textDisabled("  its chord at every r, u = v", .{});
        },
        // Returned above: no closed form.
        .minibatch => {},
    }
    drawChordEndButtons(u, s);
    _ = u.checkbox("the identity", &s.shows_identity);
    u.setItemTooltip("the derivative's legs at the point: a move back along the tangent split into its time and its " ++
        "place - u changes over each, and their sum is du/dt", .{});
    const pairs_are_independent: bool = s.pairing == .independent;
    if (pairs_are_independent) {
        u.sameLine(.{});
        _ = u.checkbox("the two wires", &s.shows_wires);
        u.setItemTooltip("each pair's error through the point under iMF - which differentiates along its own " ++
            "velocity - and under MeanFlow - along the pair's e - x: one aim, MeanFlow's scattered by the " ++
            "stretch", .{});
        if (s.shows_wires) {
            drawTwoWires(u, s, chord);
        }
    }
}

/// BEHIND THE DOTS (the plan's 4.10): the field's density, its velocity - with which colour carries which way - the
/// chord's backgrounds, the network's error, or nothing; the exact paths, the pairs, the sampler's paths and the
/// batch, or not.
fn drawShow(u: ui.Ui, s: *State) void {
    const is_open: bool = u.collapsingHeader("Behind the dots", &s.shows_behind_section);
    if (!is_open) {
        return;
    }
    var background_choice: i32 = @backingInt(s.background);
    _ = u.combo("behind", &background_choice, &background_names, .{});
    u.setItemTooltip("density: p_t, where the dots should be. velocity: v, a path's slope. Then the exact field's " ++
        "chord back to the probe's r, at every point - left of r, r is the point's own time: average velocity u " ++
        "(its level lines are u's); where it lands, x-hat = z - t u, coloured by its rank in your drawing - drag r " ++
        "from 1 to 0 and the denoiser's blur turns into the transport; the jump's stretch, dZ/dz. With the network " ++
        "learning a mean flow these three are its own. The network's error: how far its u is from the exact one, " ++
        "bright where the dots pass", .{});
    s.background = @fromBackingInt(background_choice);
    switch (s.background) {
        .velocity, .average_velocity => {
            u.textColored(z.colors.amber_400, "  > 0: paths rise", .{});
            u.sameLine(.{});
            u.textColored(z.colors.sky_400, "< 0: paths sink", .{});
        },
        .landing => u.textDisabled("  colour: where in your drawing it lands", .{}),
        .stretch => {
            u.textColored(jvp_color, "  stretched", .{});
            u.sameLine(.{});
            u.textColored(squeeze_color, "squeezed", .{});
        },
        .network_error => {
            const error_name: []const u8 = if (networkHasJumps(s))
                "  |u - exact u| to r, where the dots are"
            else
                "  |v - exact v|, where the dots are: flow matching learns no u";
            u.textColored(network_error_color, "{s}", .{error_name});
        },
        .density, .none => {},
    }
    const chord_is_being_read: bool = networkHasJumps(s) and !chordLinesAreFresh(s);
    const reads_the_network_chord: bool = s.source == .network or s.background == .network_error;
    if (chord_is_being_read and reads_the_network_chord) {
        u.textDisabled("  the network's u to this r: being read", .{});
    }
    _ = u.checkbox("exact paths", &s.shows_exact_paths);
    u.setItemTooltip("the road the exact flow takes the dots of 21 ranks along: a dot never changes rank", .{});
    u.sameLine(.{});
    _ = u.checkbox("the pairs", &s.shows_pairs);
    u.setItemTooltip("some of the newest random pairs, e from the noise to x from your drawing, as straight " ++
        "lines: the velocity is their average slope. They cross; the flow they average never does", .{});
    _ = u.checkbox("the sampler's paths", &s.shows_sampler_paths);
    u.setItemTooltip("the roads the sampler's K steps take from 21 ranks of the noise, in their colours, beside the " ++
        "grey exact ones: drop the steps to 1 and they run straight to your drawing's mean; under jumps they cut " ++
        "the curves' chords and still land on them", .{});
    _ = u.checkbox("the batch", &s.shows_batch);
    u.setItemTooltip("what the network was shown last: 64 of the last training step's 1,024 rows, read back from " ++
        "the machine that drew them - a white dot at (t, z) for a row of flow matching; under a mean flow, for a " ++
        "row that jumps, a pink bracket from t back to r at the row's height: a chord, as the probe's", .{});
}

/// THE PROBE (the plan's 9.5, D26): shown or not, and its readout - v, u and its landing and foot, the network's, the
/// derivative and the identity - the chord's buttons, the identity's sliver and the two wires.
fn drawProbeSection(u: ui.Ui, s: *State) void {
    const is_open: bool = u.collapsingHeader("The probe", &s.shows_probe_section);
    if (!is_open) {
        return;
    }
    _ = u.checkbox("the probe", &s.shows_probe);
    u.setItemTooltip("a point on the board - press between t = 0 and 1 to move it - with the exact path through " ++
        "it (white), the pairs through it (violet), the velocity v carried on to t = 0 (green: where one Euler step " ++
        "lands) and the chord back to its pink handle on the path at r (the average velocity u: where one jump to r " ++
        "lands) - drag the handle to move r - prolonged to its foot at t = 0, the diamond", .{});
    drawProbeReadout(u, s);
}

/// THE PANEL's SECTIONS, in its order (D26) - the result area among them on a phone, where it leads the panel - each
/// shown or shut by its header, one at a time (`keepOneSectionOpen`).
const PanelSection = enum { results, guide, drawing, field, network, sampler, probe, behind, learning, workings };

/// SECTION `section`'s FLAG in `s`: open or shut.
fn sectionFlag(s: *State, section: PanelSection) *bool {
    return switch (section) {
        .results => &s.shows_results_section,
        .guide => &s.shows_guide,
        .drawing => &s.shows_drawing_section,
        .field => &s.shows_field_section,
        .network => &s.shows_network,
        .sampler => &s.shows_sampler_section,
        .probe => &s.shows_probe_section,
        .behind => &s.shows_behind_section,
        .learning => &s.shows_learning_section,
        .workings => &s.shows_workings_section,
    };
}

/// SECTION `section` OPEN AND EVERY OTHER SHUT - the accordion's rule (`keepOneSectionOpen`), and the tour's for the
/// section a stop is about (`stopSection`).
fn openOnly(s: *State, section: PanelSection) void {
    for (std.enums.values(PanelSection)) |each| {
        sectionFlag(s, each).* = each == section;
    }
}

/// Which sections are open, before the panel's headers are drawn.
fn openSections(s: *State) std.EnumArray(PanelSection, bool) {
    var open: std.EnumArray(PanelSection, bool) = .initFill(false);
    for (std.enums.values(PanelSection)) |section| {
        open.set(section, sectionFlag(s, section).*);
    }
    return open;
}

/// THE ACCORDION (D26, U10): a section opened this frame - its header pressed, or a tour's stop - shuts the others,
/// so that the panel holds one at a time and its content stays within a few heights of its window (the runtime check
/// warns past three: Simon's phone, Dec 19).
fn keepOneSectionOpen(s: *State, open_before: std.EnumArray(PanelSection, bool)) void {
    for (std.enums.values(PanelSection)) |section| {
        const has_opened: bool = sectionFlag(s, section).* and !open_before.get(section);
        if (has_opened) {
            openOnly(s, section);
            return;
        }
    }
}

/// THE SECTION A STOP IS ABOUT, opened as the tour takes it: the probe's, whose readout reads the board's point, at
/// every stop but the network's two - learning's when a network trains, the network's when it predicts landings.
fn stopSection(stop: tour.Stop) PanelSection {
    return switch (stop) {
        .train_it, .training_set => .learning,
        .landing => .network,
        // Where eta's slider is.
        .noise_in_the_steps => .sampler,
        .pairs, .one_euler_step, .one_jump, .boundary, .area, .identity, .two_wires => .probe,
    };
}

/// A STOP's TRAINING SET taken (V4): on with its size and seed, or off - and only where that changes the field's
/// drawing does it move on (`fieldDrawingHasChanged`), so that the stops without a set leave the tables and the
/// network as they were.
fn takeTourTrainingSet(s: *State, board: tour.Board) void {
    const wants_a_set: bool = board.training_set_size != null;
    const wanted_size_index: i32 = if (board.training_set_size) |size|
        @intCast(indexOfScalar(u32, &target.training_set_sizes, size).?)
    else
        s.training_set_size_index;
    const wanted_seed: u64 = if (wants_a_set) board.training_set_seed else s.training_set_seed;
    const set_is_another: bool = wants_a_set != s.uses_training_set or
        wanted_size_index != s.training_set_size_index or wanted_seed != s.training_set_seed;
    if (!set_is_another) {
        return;
    }
    s.uses_training_set = wants_a_set;
    s.training_set_size_index = wanted_size_index;
    s.training_set_seed = wanted_seed;
    fieldDrawingHasChanged(s);
}

/// THE TOUR's STOP `stop` TAKEN (`tour.board`): the probe shown at its point and its r, what is behind the dots and
/// the boxes, as the stop has them; the sampler, the field and the pairing as the panel's wishes, which the next frame
/// takes up as it takes the panel's; the network's method and output, where the stop sets them and they differ, a
/// fresh network with its paper's knobs - as the panel's switches make one; and the section the stop is about opened,
/// the others shut - on a phone, what you see, which holds the stop's paragraph there (`drawGuide`).
fn takeTourStop(s: *State, stop: tour.Stop) void {
    const board: tour.Board = tour.board(stop);
    s.tour_stop = stop;
    s.shows_probe = true;
    s.probe_time = board.probe_time;
    s.probe_place = board.probe_place;
    s.probe_landing_time = board.probe_landing_time;
    s.background = board.background;
    s.wanted_steps = board.steps;
    s.wanted_along = board.along;
    s.wanted_noise_scale = board.noise_scale;
    s.wanted_source = board.source;
    s.wanted_pairing = board.pairing;
    s.shows_exact_paths = board.shows_exact_paths;
    s.shows_pairs = board.shows_pairs;
    s.shows_sampler_paths = board.shows_sampler_paths;
    s.shows_identity = board.shows_identity;
    s.shows_wires = board.shows_wires;
    takeTourTrainingSet(s, board);
    if (board.method) |method| {
        var wanted: network.Settings = s.network_settings;
        wanted.method = method;
        wanted.output = board.output orelse wanted.output;
        const is_another_network: bool = wanted.method != s.network_settings.method or
            wanted.output != s.network_settings.output;
        if (is_another_network) {
            takeNetworkSettings(s, wanted.withPapersKnobs());
        }
    }
    const opened_section: PanelSection = if (s.panel_is_narrow) .guide else stopSection(stop);
    openOnly(s, opened_section);
}

/// A TOUR STOP's FIGURE AND PARAGRAPH: the tour card's on a wide page, what you see's on a phone.
fn drawTourParagraph(u: ui.Ui, stop: tour.Stop) void {
    u.textDisabled("{s}", .{tour.figure(stop)});
    u.textWrapped("{s}", .{tour.paragraph(stop)});
}

/// THE TOUR's CARD, at the panel's head while the tour runs - above the sections, so that it stays in view whichever
/// one a stop opens: which of the eleven, with "Next" - the next stop's board - and "End" beside it, where a finger
/// finds them at every stop whatever the paragraph's length; then the stop's title, and on a wide page the explainer's
/// figure and its paragraph - a phone's panel has room for the paragraph or a section, not both: there what you see
/// holds it (`drawGuide`).
fn drawTourCard(u: ui.Ui, s: *State) void {
    const stop: tour.Stop = s.tour_stop orelse return;
    u.textColored(chord_color, "Stop {d} of {d}", .{ @backingInt(stop) + 1, tour.stop_count });
    if (tour.next(stop)) |next_stop| {
        u.sameLine(.{});
        if (u.button("Next", .{})) {
            takeTourStop(s, next_stop);
        }
        u.setItemTooltip("the next stop: it sets the board for what it shows - play with this one first", .{});
    }
    u.sameLine(.{});
    if (u.button("End", .{})) {
        s.tour_stop = null;
    }
    u.setItemTooltip("the end of the tour - the board as it is", .{});
    u.textWrapped("{s}", .{tour.title(stop)});
    if (!s.panel_is_narrow) {
        drawTourParagraph(u, stop);
    }
    u.separator();
}

/// WHAT YOU SEE (for a learner, U10): the Tour - eleven stops, each setting the board - while it is not running, then
/// what the board shows and what the field is; on a phone while the tour runs, its stop's figure and paragraph
/// instead. Open at the start.
fn drawGuide(u: ui.Ui, s: *State) void {
    const is_open: bool = u.collapsingHeader("What you see", &s.shows_guide);
    if (!is_open) {
        return;
    }
    if (s.tour_stop) |stop| {
        if (s.panel_is_narrow) {
            drawTourParagraph(u, stop);
            return;
        }
    }
    const tour_is_running: bool = s.tour_stop != null;
    if (!tour_is_running) {
        if (u.button("Tour", .{})) {
            takeTourStop(s, .pairs);
        }
        u.setItemTooltip("eleven stops, from the pairs and their average to a network trained on a few points - " ++
            "each sets the board for what it shows, and you may play at any", .{});
    }
    u.textWrapped("{s}", .{guide_the_board});
    u.textWrapped("{s}", .{guide_the_field});
}

/// THE TRAINING SET's CHOICES (the plan's 10.6, T2; D36): on or off - off at the start - its size from 4 to 512 in
/// powers of two, and another set of that size; each a change of the field's drawing (`fieldDrawingHasChanged`).
fn drawTrainingSetChoices(u: ui.Ui, s: *State) void {
    if (u.checkbox("a training set", &s.uses_training_set)) {
        fieldDrawingHasChanged(s);
    }
    u.setItemTooltip("the field made for a few draws of your drawing instead of the drawing itself: the exact field " ++
        "of N points lands every dot on one of them - does a network, shown only those points, do the same?", .{});
    if (!s.uses_training_set) {
        return;
    }
    if (u.combo("draws", &s.training_set_size_index, &training_set_size_labels, .{})) {
        fieldDrawingHasChanged(s);
    }
    u.setItemTooltip("how many draws of your drawing the set holds", .{});
    if (u.button("Another set", .{})) {
        s.training_set_seed +%= 1;
        fieldDrawingHasChanged(s);
    }
    u.setItemTooltip("the same number of draws, drawn again", .{});
    u.textDisabled("its points: the white ticks in your drawing's strip", .{});
}

/// YOUR DRAWING: the presets - or drag in its strip - and a word when the drawing has been wiped to nothing.
fn drawDrawingChoices(u: ui.Ui, s: *State) void {
    const is_open: bool = u.collapsingHeader("Your drawing", &s.shows_drawing_section);
    if (!is_open) {
        return;
    }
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
    u.sameLine(.{});
    if (u.button("Three bumps", .{})) {
        s.drawing.drawThreeBumps();
    }
    u.setItemTooltip("the toy of the explainer 'Improved Mean Flows explained': weights 0.32, 0.22 and 0.46 at " ++
        "-1.7, -0.55 and 1.35 - set the probe at t = 1, z = 0.55 to read its opening numbers", .{});
    u.textDisabled("or drag in its strip, left of the board, to draw", .{});
    if (s.drawing_is_empty) {
        u.textColored(z.colors.amber_400, "nothing drawn: the last drawing stays", .{});
    }
    drawTrainingSetChoices(u, s);
}

/// THE RESULT AREA's LABELS, each padded to the column its numbers start at: the drawing's four; with a training set
/// on (V4) six, W1 said to be the set's beside the drawing's and the share on its points - a wider column for all.
const ResultLabels = struct {
    distance: []const u8,
    floor: []const u8,
    drawing_distance: []const u8,
    point_share: []const u8,
    map: []const u8,
    order: []const u8,
};

const drawing_result_labels: ResultLabels = .{
    .distance = "W1    ",
    .floor = "true  ",
    .drawing_distance = "",
    .point_share = "",
    .map = "map   ",
    .order = "order ",
};

const set_result_labels: ResultLabels = .{
    .distance = "W1 set    ",
    .floor = "true      ",
    .drawing_distance = "W1 drawn  ",
    .point_share = "on points ",
    .map = "map       ",
    .order = "order     ",
};

/// The next line of the result area's numbers at `column_x`, right of the map.
fn atNumberColumn(u: ui.Ui, column_x: f32) void {
    u.setCursorPos(.{ column_x, u.getCursorPos()[1] });
}

/// THE RESULT AREA's NUMBERS, a line each at `column_x`: how to read the map, then W1, true samples' W1, the map's gap
/// and the order the dots kept (the plan's 10.4.3) - with a training set, W1 to the set, its true samples', W1 to the
/// drawing and the share landed on the set's points (V4) before the map's gap and the order.
fn drawResultNumbers(u: ui.Ui, s: *const State, column_x: f32) void {
    for ([_][]const u8{ "noise e across,", "landing x up;", "the line: the", "optimal map" }) |line| {
        atNumberColumn(u, column_x);
        u.textDisabled("{s}", .{line});
    }
    atNumberColumn(u, column_x);
    if (!s.cloud_has_started) {
        u.textDisabled("waiting for the field", .{});
        return;
    }
    const landed_count: usize = s.cloud.landings.count;
    const ring_is_full: bool = landed_count >= particles.landing_capacity;
    if (!ring_is_full) {
        u.textDisabled("landing: {d}", .{landed_count});
        return;
    }
    const labels: *const ResultLabels = if (s.field_is_training_set) &set_result_labels else &drawing_result_labels;
    u.text("{s}{d:.4}", .{ labels.distance, s.readout.distance_to_drawing });
    if (s.field_is_training_set) {
        u.setItemTooltip("how far, on average, the last 4,096 landings would have to move to match the training " ++
            "set exactly - its points as the field has them, each one sample wide (the 1-Wasserstein distance)", .{});
    } else {
        u.setItemTooltip("how far, on average, the last 4,096 landings would have to move to match your drawing " ++
            "exactly (the 1-Wasserstein distance)", .{});
    }
    atNumberColumn(u, column_x);
    const floor_is_measured: bool = s.floor_count >= 2 and s.floor_version == s.mixture.version;
    if (floor_is_measured) {
        const set_count: f64 = _f64(s.floor_count);
        const floor_mean: f64 = s.floor_sum / set_count;
        // A difference of two near sums can round below zero.
        const floor_variance: f64 = @max(0.0, s.floor_square_sum / set_count - floor_mean * floor_mean);
        u.textDisabled("{s}{d:.4}", .{ labels.floor, floor_mean });
        u.setItemTooltip("what 4,096 true samples of the field's drawing score - give or take {d:.4} from one set " ++
            "to the next: a perfect field reads about this, never zero", .{sqrt(floor_variance)});
    } else {
        u.textDisabled("{s}measuring", .{labels.floor});
    }
    if (s.field_is_training_set) {
        atNumberColumn(u, column_x);
        u.text("{s}{d:.4}", .{ labels.drawing_distance, s.readout_drawing_distance });
        u.setItemTooltip("the same landings against your drawing itself. A few draws rarely keep your drawing's " ++
            "shares - one draw too many in a bump moves W1 by tenths across a gap - so a field that repeats the set " ++
            "reads about what the set itself does here; with hundreds of draws it falls", .{});
        atNumberColumn(u, column_x);
        u.text("{s}{d:.4}", .{ labels.point_share, s.readout_point_share });
        u.setItemTooltip("the share of the landings on one of the set's points - within four atom widths of it: " ++
            "1 when the field only repeats its training set, lower as it fills in between", .{});
    }
    atNumberColumn(u, column_x);
    u.text("{s}{d:.4}", .{ labels.map, s.readout.map_rank_gap });
    u.setItemTooltip("off the optimal map: how far each landing's rank in your drawing is from its start's rank " ++
        "in the noise (RMS) - 0 when every dot keeps its place, the optimal transport map", .{});
    atNumberColumn(u, column_x);
    const order_is_read: bool = !isNan(s.rank_correlation);
    if (order_is_read) {
        u.text("{s}{d:.4}", .{ labels.order, s.rank_correlation });
    } else {
        u.textDisabled("{s}-", .{labels.order});
    }
    u.setItemTooltip("the order the dots kept: the rank correlation (Spearman's) between each landing's noise and " ++
        "its place - 1 when no dot passes another, as the flow's map never lets one; lower as noise in the steps " ++
        "mixes them, or as one long Euler step carries some past others. '-' when every dot lands on one place", .{});
}

/// THE CUMULATIVE GAP (the plan's 9.8), under the map: F_landed(x) - F_drawn(x) across the board's places, from the
/// ring's landings, and zero as a line - flat on zero when the dots land as drawn, its area W1. A share landed on the
/// wrong side of a gap stands as a plateau over the gap, that share high; one Euler step's pile at the mean as a step.
fn drawCumulativeGap(u: ui.Ui, s: *State, width: f32) void {
    u.textDisabled("landed minus drawn, cumulative", .{});
    u.setItemTooltip("at each place x, the share of the landings below it less the share of your drawing below it: " ++
        "0 everywhere for a perfect field; the area under it is W1; a bump is mass landed on the wrong side", .{});
    const landed_count: usize = if (s.cloud_has_started) s.cloud.landings.count else 0;
    const ring_is_full: bool = landed_count >= particles.landing_capacity;
    const shown_count: usize = if (ring_is_full) exact.columns else 0;
    const zero_place = [1]f64{0.0};
    const gap_series = [_]plot_ui.Series{
        .{
            .kind = .inf_lines,
            .xs = &zero_place,
            .ys = &.{},
            .inflines = .{ .color = r8_marker_color, .thickness = 1.0, .horizontal = true },
        },
        .{
            .xs = s.column_xs[0..shown_count],
            .ys = s.readout.cumulative_gaps[0..shown_count],
            .spec = .{ .color = cumulative_gap_color, .thickness = 2.0 },
        },
    };
    // An untitled plot's hit target has one id, which the board's plots have: this one is pushed apart.
    u.pushId("cumulative gap");
    defer u.popId();
    plot_ui.show(u, &s.gap_plot_state, .{ width, gap_plot_height }, &gap_series, .{
        .interactive = false,
        .auto_fit = true,
        .show_legend = false,
    });
}

/// HOW WELL THE DOTS LANDED (the plan's 4.7; the result area, 9.9): the map's square, and beside it W1 against what
/// true samples score and the rank gap to the optimal map - once the ring holds `landing_capacity` landings: fewer
/// would read W1 high against a floor measured on that many. Short lines: the tooltips say what each is. The numbers
/// stand in a column right of the map, each line put there (`atNumberColumn`): a group keeps no indent here. Under a
/// heading of its own in its window; on a phone its section's header heads it.
fn drawResults(
    u: ui.Ui,
    s: *State,
    width: f32,
    has_heading: bool,
) void {
    if (has_heading) {
        u.separatorText("How well they landed");
    }
    const map_side: f32 = map_share * width;
    const map_top_left: Vec2 = u.getCursorPos();
    drawMap(u, s, map_side);
    const below_the_map: Vec2 = u.getCursorPos();
    const column_x: f32 = map_top_left[0] + map_side + results_gap;
    u.setCursorPos(.{ column_x, map_top_left[1] });
    drawResultNumbers(u, s, column_x);
    const below_the_numbers: Vec2 = u.getCursorPos();
    u.setCursorPos(.{ map_top_left[0], @max(below_the_map[1], below_the_numbers[1]) });
    drawCumulativeGap(u, s, width);
}

/// THE RESULT AREA's WINDOW, above the panel when the page is wide (`Layout.results_position`).
fn drawResultsWindow(u: ui.Ui, s: *State, layout: Layout) void {
    const results_position: Vec2 = layout.results_position orelse return;
    u.setNextWindowPos(results_position, .{});
    u.setNextWindowSize(layout.results_size, .{});
    const results_flags: ui.WindowFlags = .{
        .no_title_bar = true,
        .no_move = true,
        .no_resize = true,
        .no_scrollbar = true,
    };
    const window: ui.WindowHandle = u.window("how well they landed", .{ .flags = results_flags }) orelse return;
    defer window.close();
    drawResults(u, s, u.getContentRegionAvail()[0], true);
}

/// THE PAGE's WORKINGS, dim: how much of the exact field is worked out for this drawing, and the frames' time.
fn drawWorkings(u: ui.Ui, s: *State) void {
    const is_open: bool = u.collapsingHeader("Workings", &s.shows_workings_section);
    if (!is_open) {
        return;
    }
    const fresh_rows: usize = s.tables.freshRowCount(s.mixture.version);
    u.textDisabled("exact field: {d} of {d} time rows", .{ fresh_rows, exact.time_rows });
    u.setItemTooltip("after a stroke the exact field catches up a few time rows a frame", .{});
    const frames_are_smooth: bool = s.worst_frame_ms < dropped_frame_ms;
    const frames_tint: Color = if (frames_are_smooth) z.colors.emerald_400 else z.colors.red_400;
    u.textColored(frames_tint, "frames {d:.1} ms, worst {d:.0} ms", .{ s.average_frame_ms, s.worst_frame_ms });
    u.setItemTooltip("a frame past 21 ms is a dropped frame at 60 Hz; the worst since the dots last restarted", .{});
    u.textDisabled("W1 against the steps: {d:.1} ms twice a second", .{s.r8_cost_ms});
    u.setItemTooltip("what a refresh of the chart under the sampler costs: 512 noises through 127 steps of each " ++
        "field", .{});
}

/// THE PANEL (D26), its sections in the order a learner meets things - iMF's: what you see, with the tour; your
/// drawing; how the field is made; the network that learns it; how the dots cross; the probe; what is behind the dots;
/// learning; the workings - one open at a time (`keepOneSectionOpen`), what you see at the start; led by the tour's
/// card while it runs, and on a phone by the result area as a section, which a wide page shows in a window of its own
/// above the panel (`drawResultsWindow`).
fn drawPanel(u: ui.Ui, s: *State, layout: Layout) void {
    u.setNextWindowPos(layout.panel_position, .{});
    u.setNextWindowSize(layout.panel_size, .{});
    // A phone's panel spends no line on a title: the board says what the page is, and every line counts there.
    s.panel_is_narrow = layout.is_narrow;
    const panel_flags: ui.WindowFlags = .{ .no_move = true, .no_resize = true, .no_title_bar = layout.is_narrow };
    const panel_title: []const u8 = "Flow matching: noise into your drawing";
    const window: ui.WindowHandle = u.window(panel_title, .{ .flags = panel_flags }) orelse return;
    defer window.close();
    const open_before: std.EnumArray(PanelSection, bool) = openSections(s);
    drawTourCard(u, s);
    const results_lead_the_panel: bool = layout.results_position == null;
    if (results_lead_the_panel) {
        const results_are_open: bool = u.collapsingHeader("How well they landed", &s.shows_results_section);
        if (results_are_open) {
            drawResults(u, s, u.getContentRegionAvail()[0], false);
        }
    }
    drawGuide(u, s);
    drawDrawingChoices(u, s);
    drawFieldSource(u, s);
    drawNetworkSection(u, s);
    drawSampler(u, s);
    drawProbeSection(u, s);
    drawShow(u, s);
    drawLearning(u, s);
    drawWorkings(u, s);
    keepOneSectionOpen(s, open_before);
}

fn update(f: *z.Frame, s: *State) void {
    measureFrame(s, f.time.delta_time);
    const now_seconds: f64 = z.wgpu.nowMs() / 1000.0;
    const rows_have_changed: bool = keepExactFresh(s);
    const sorted_rows_have_changed: bool = keepSortedFresh(s);
    keepTrianglePlacesFresh(s);
    countPairs(s, f.time.delta_time);
    trainTheNetwork(s);
    runTheCloud(s, rows_have_changed or sorted_rows_have_changed, now_seconds);
    refreshR8(s);
    keepTheChordFresh(s);
    z.clearViewport(f, z.colors.slate_900);
    const u: ui.Ui = s.ui_host.begin(f);
    const layout: Layout = pageLayout(f.window.widthf(), f.window.heightf());
    _ = u.scaleToViewport(layout.panel_size[0], layout.panel_characters);
    drawBoard(u, s, layout, now_seconds);
    drawResultsWindow(u, s, layout);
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
