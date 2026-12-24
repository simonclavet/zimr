//! THE KINEMATIC FLOW ON THE GPU KIT: the flow-matching character, trained and sampled on the kit - the first,
//! UNCONDITIONED form of the Control Operators character (Gou, van de Panne and Holden 2025), with no control at all:
//! each frame is drawn from the frame before alone, so a rollout wanders through the motion it was taught - dancing,
//! walking, running, falling and getting up - and branches wherever two of its takes pass close. Every step of it is
//! the reference implementation's (ControlOperators, train.py and controller.py), each number where the reference puts
//! it. It is two networks trained one after the other: an AUTOENCODER that gives every pose a latent, and the FLOW,
//! which learns the next latent from the one before.
//!
//! ---- THE POSE AND ITS LATENT ----
//!
//! Every frame of the takes is a POSE VECTOR (`character_flow.writePoseVector`), normalised - each number less its
//! mean, over its kind's scale - and every number has its SPREAD, its standard deviation once normalised
//! (`character_flow.PoseStatistics`; the reference's Xoffset, Xscale and Xdist). The autoencoder (`PoseAutoencoder`,
//! train.py:695-755) squeezes the 329 numbers into a latent of 256 and back: its encoder 329 -> 512 ELU -> 256, its
//! decoder 256 -> 512 ELU -> 329 times the spreads, trained on pairs of consecutive frames so that what it rebuilds
//! is the frame and the frame's change, and its latents stay small and move smoothly:
//!
//!     loss  =  3 mean(w |x - x'|)  +  15 mean(w |(x1 - x0) - (x1' - x0')|)  +  0.01 mean|z|  +  0.1 mean|z1 - z0|
//!              each number weighed (`character_flow.writePoseWeights`): a hip's error counts, an end joint's barely
//!
//! Every frame is then encoded, and the latents normalised as the poses were (`LatentStatistics`: every number less
//! its mean, over one scale for all of them; each number's spread, its range): the table the flow learns.
//!
//! A second kind of latent stands beside the reference's (`AutoencoderKind.weighted_pca`): the poses' WEIGHTED
//! PRINCIPAL AXES (`PrincipalAxes`) - each number times the square root of its weight in the loss above, the
//! covariance's leading eigenvectors the code. It is the linear autoencoder in closed form: solved once from the
//! frames, never trained, its encoder and decoder one plain layer each, and every pass after the same as the trained
//! one's.
//!
//! ---- WHAT THE FLOW LEARNS ----
//!
//! For every pair of consecutive frames (z_prev, z_next), the distribution of the next frame given the one before, by
//! flow matching on straight paths from a noise of the data's own size (train.py:917-947):
//!
//!     source      z~ = spread e,                 e ~ N(0, I): each number's noise as wide as the number moves
//!     path        z_bar = (1 - t) z~ + t z_next,  t ~ U(0, 1) a row
//!     condition   z_prev + sigma_max u spread e'  u ~ U(0, 1) a row: the previous frame NOISED
//!     loss        mean((spread V(z_bar, condition, t) - (z_next - z~))^2)
//!
//! The network reads the normalised numbers as they are and outputs the velocity in spread units: what it draws and
//! what it outputs are each number's own size, so a number that moves a little is neither drowned in noise nor asked
//! for a large velocity, and a number that never moves (spread 0) gets no noise and no velocity. The NOISE ON THE
//! PREVIOUS FRAME is the reference's stand-in for scheduled sampling: at run time the flow is fed its own outputs, a
//! little off the data, and it has learned that a condition off the data still has a next frame near the data's.
//! Without it a rollout's small errors compound until it leaves the motion. The flow itself is indifferent to what its
//! frames are: poses, or the autoencoder's latents.
//!
//! ---- THE NETWORKS, THE NOISE AND THE OPTIMISER ----
//!
//! The flow's network is the reference's `SkipCatMLP` (`kit_mlp.KitSkipNetwork`): ten hidden layers of 1,024, each
//! reading [LN(h) | input], GELU, PyTorch's initialisation; its input [z_bar | condition | t], the time one column.
//! The autoencoder's two networks are plain ELU layers (`kit_mlp.KitNetwork.initDense`), PyTorch's initialisation too.
//! Every noise is an exact normal draw, as `torch.randn` (`zn_mlp.latGaussian`, by Box-Muller). Each optimiser is
//! AdamW with AMSGrad, its weight decay 0.01 (`kit_mlp.KitAdamW`), the rate linear from 1e-3 toward zero, the gradients
//! unclipped; the two networks take as many steps each, as the reference's do.
//!
//! ---- HOW IT IS SAMPLED ----
//!
//! A frame (controller.py:997-1006): from spread x N(0, I), four Euler steps along the learned velocity - at
//! t = 0, 1/4, 2/4, 3/4, each z += spread V / 4 - then the result clipped into the data's own range number by number,
//! and fed back as the next frame's condition. On the device (`sampleRollouts`), every rollout a row of the network's
//! passes, frame after frame with nothing read back until the last: a minute of eight rollouts is 3,600 frames of four
//! passes of eight rows. The frames are decoded on the device too (`PoseAutoencoder.decodeRows`: the latent
//! un-normalised, the decoder, the spreads), then turned into poses and smoothed on the host (`decodePoseRollout`), as
//! the reference's controller displays them; what the flow is fed is its own sample, never the smoothed pose. The
//! host's sampler (`sampleHost`) is the same frame transcribed for one row, the device's checked against it.
//!
//! ---- THE CHUNK CODE ----
//!
//! A second space for the flow (`ChunkAutoencoder`, `ChunkCodeFlow`): not a frame's latent, but a CHUNK's. A window of
//! a frame x_0 and the C frames after it is compressed into one small code (128 numbers for 8 frames of 329) by an
//! encoder that reads the whole window, and rebuilt by a decoder that reads the code BESIDE x_0 itself:
//!
//!     the window     x_0  x_1  x_2 ... x_C              the frame before, then the chunk
//!     the encoder    [x_0 | x_1 .. x_C]  ->  code       what the chunk does after x_0, in 128 numbers
//!     the decoder    [x_0 | code]        ->  d_1 .. d_C each frame's change from x_0, in the spreads' units
//!     the frames     x'_k = x_0 + s d_k                 s each number's spread; x'_0 is x_0 itself
//!
//! Three things follow from the decoder being given x_0. The code holds only what x_0 does not already say - where
//! the motion goes in the next C frames - so it is small and smooth. A chunk starts exactly at the frame before it,
//! whatever pose that is: no frame is ever encoded on its own, and a pose the takes never hold (a simulated body's
//! lie) is carried as it is rather than as the nearest pose the code knows. And the C frames are made together by one
//! network, their changes trained frame to frame (the pose autoencoder's 15-weighted change loss over the chunk, the
//! first change the seam's), so a chunk is smooth by construction. DART (Zhao, Li and Tang 2024) splits motion the
//! same way - a short history, a primitive of the frames after it, a code for the primitive - and measured its
//! latent model's jerk at a third of the same model's on the raw frames.
//!
//! The flow then learns the code given the frame before and the rise goal, as the frame flow learns a frame given
//! the one before: the code's source spread e (the codes normalised as latents are, `LatentStatistics`), the frame
//! before noised in the pose's spreads, its network the same skip network reading [z_bar | x_0 | goal | t] and
//! writing the code's velocity. A rollout's chunk is drawn in four Euler steps, its code clipped into the codes' range
//! and decoded with the frame before on the device, and the chunk's last frame is the next chunk's frame before:
//!
//!     x_0 --flow--> code_1 --decoder(x_0)--> x_1 .. x_C --flow--> code_2 --decoder(x_C)--> x_(C+1) .. x_(2C) ...
//!
//! A rollout's frames are poses throughout - the starts are poses, the room holds poses - so nothing is decoded after
//! sampling, and the rollouts' room is what the measures and the get-ups read.
//!
//! The kernel module is a comptime parameter (`M`): the trainer's on the device, the tests' twin on the CPU. Each
//! piece reserves its regions in a layout it is handed, so the autoencoder and the flow share the kit's buffers.

const std = @import("std");
const sortSlice = std.mem.sort;
const eql = std.mem.eql;
const zm = @import("zm");
const zn = @import("zn");
const kit_mlp = @import("kit_mlp.zig");
const compute_host = @import("compute_host.zig");
const character_flow = @import("character_flow.zig");
const motion_code = @import("motion_code.zig");

const Allocator = std.mem.Allocator;
const ArrayList = std.ArrayList;
const Random = std.Random;
const MotionCode = motion_code.MotionCode;
const sort = sortSlice;
const assertf = zm.assertf;
const assertUnreachable = zm.assertUnreachable;
const _f32 = zm._f32;
const _f64 = zm._f64;
const _u32 = zm._u32;
const inf = zm.inf;
const clamp = zm.clamp;
const log2Int = zm.log2Int;
const isPowerOfTwo = zm.isPowerOfTwo;

/// The learning rate at update `update` (from 1) of `steps`: linear from `rate` down to nothing at the last step -
/// PyTorch's `LambdaLR` with 1 - i / N, its i counted from 0, as the reference schedules both its networks.
pub fn linearRate(rate: f32, steps: u32, update: u32) f32 {
    const done_share: f32 = _f32(update - 1) / _f32(steps);
    const remaining_share: f32 = @max(1 - done_share, 0);
    return rate * remaining_share;
}

// ------------------------------------------------------------------------------------------------------------------
// THE BATCHES: WINDOWS OF FRAMES, AT RANDOM SPEEDS
// ------------------------------------------------------------------------------------------------------------------

/// A WINDOW OF FRAMES AT ANOTHER SPEED (the kernels' `timescale_rows`, `timescale_goals`): a frame of the examples and
/// the frames after it in its range - one for the autoencoder's pairs, a chunk's for the flow - read as though the
/// motion were played `speed` times as fast. Its first frame is the table's row `first_row`; frame k is the motion
/// k x `speed` frames' time later, between two of the table's frames where that is not whole (the kernels'
/// `WindowFrame`); every velocity of every frame is `speed` times the data's. A window may be PUSHED (`Funnel`): its
/// frames moved `push_share` of the way toward the table's row `push_row` at its first frame, the push eased away
/// after it (the kernels' `timescalePush`); a share of 0 is no push. A window may be PAIRED (`PairedWindow`): its
/// chunk a body's own, lived from a get-up the flow sampled, and `noise_row` the row of the batch's noise table that
/// get-up's chunk was sampled under - the source its flow row is drawn from (the kernels' `flowSourceDraw`); -1, no
/// noise of its own, the source drawn afresh. Five floats, the rows exact integers, laid as the kernels read them.
pub const TimescaledWindow = extern struct {
    first_row: f32,
    speed: f32,
    push_row: f32 = 0,
    push_share: f32 = 0,
    noise_row: f32 = -1,

    /// The windows' numbers as the device reads them: five floats a window, one after another.
    pub fn floatsOf(windows: []const TimescaledWindow) []const f32 {
        const window_floats: usize = @sizeOf(TimescaledWindow) / @sizeOf(f32);
        const floats: [*]const f32 = @ptrCast(windows.ptr);
        return floats[0 .. windows.len * window_floats];
    }
};

/// A WINDOW PAIRED WITH ITS NOISE (`ExampleWindows.pairPool`, a refit paired): a body's own chunk - the table's row
/// `first_row` the frame before it, the chunk the frames after - and the row of the batch's noise table
/// (`ChunkCodeFlow.uploadPairedNoise`) its get-up's chunk was sampled under. Drawn at the data's speed and never
/// pushed: the noise drew the chunk at the speed the body lived it, from the frame it lived before it.
pub const PairedWindow = struct {
    first_row: u32,
    noise_row: u32,

    /// The window as a batch holds it: at the data's speed, unpushed, its noise named.
    pub fn window(paired: PairedWindow) TimescaledWindow {
        const timescaled: TimescaledWindow = .{
            .first_row = _f32(paired.first_row),
            .speed = 1,
            .noise_row = _f32(paired.noise_row),
        };
        return timescaled;
    }
};

/// A WINDOW's SPEED (`ExampleWindows.drawTimescaled`): s = 1 + spread n, n a standard normal drawn again until it
/// lies within two of its deviations - at a spread of 0.1, speeds from 0.8 to 1.2, as the tracker plays its clips
/// (`robot.drawReferenceSpeed`). A spread of 0 is the data's own speed, nothing drawn.
pub fn drawSpeed(random: Random, spread: f32) f32 {
    if (spread == 0) {
        return 1;
    }
    const most_deviations: f32 = 2;
    while (true) {
        const normal: f32 = random.floatNorm(f32);
        if (@abs(normal) <= most_deviations) {
            return 1 + spread * normal;
        }
    }
}

/// THE WINDOWS A BATCH IS DRAWN FROM: the examples' pairs (`character_flow.FlowExamples`) - a range's pairs laid in
/// order, each a frame and the frame after it - read as windows of a first frame and the `chunk_frames` frames after
/// it. Each pair's frames after its first within its range (`frames_after`, counted back from each range's end), and
/// the pairs a window of `chunk_frames` fits after (`eligible`): every pair for the autoencoder's pairs, all but each
/// range's last C - 1 for a flow's chunks of C. The reference draws its pairs uniformly, with replacement
/// (`torch.randint`); a window is drawn so among the eligible pairs - for chunks of one frame, among them all, as the
/// reference draws.
///
/// THE TABLE's LAST ROWS MAY BE A POOL OF THEIR OWN (`poolLastRows`): the eligible pairs from `pool_first` on, whose
/// frames before are the table's rows from a given row on, drawn at a share of every batch whatever their number, the
/// pairs before them at the rest - each side uniformly within itself. Takes laid after all the others (a table lays
/// its ranges in order) are held so at their share: a database the anchor of every batch beside takes far more
/// numerous. Without a pool every pair is drawn alike, as the reference draws. A POOL PAIRED (`pairPool`): its draws
/// are the paired windows instead, each a chunk of the pool's takes with the noise it was sampled under, at the data's
/// speed - the pool's other windows never drawn. A POOL DRAWN WHERE ITS RANGES BEGIN (`drawPoolStarts`): a share of its
/// draws made among its ranges' first windows. Memory: the tables with the `gpa` given to `init`, freed by `deinit`
/// with the same; the examples' rows and the paired windows are borrowed and must outlive it.
pub const ExampleWindows = struct {
    chunk_frames: u32,
    previous_rows: []const u32,
    frames_after: []u32,
    eligible: []u32,
    /// The pool's first place among `eligible`, and the share of windows drawn from it: `eligible`'s length and 0
    /// without a pool.
    pool_first: usize,
    pool_share: f32 = 0,
    /// The paired pool's windows (`pairPool`): none, the pool's eligible pairs drawn as the rest are.
    paired: []const PairedWindow = &.{},
    /// The pool's places whose window begins its range, and the share of the pool's draws made among them
    /// (`drawPoolStarts`): none, the pool drawn evenly.
    pool_starts: []usize = &.{},
    pool_starts_share: f32 = 0,

    /// WHERE A WINDOW IS DRAWN FROM (`drawFrom`): a place among `eligible`, or a paired window of the pool.
    const Draw = union(enum) {
        eligible: usize,
        paired: PairedWindow,
    };

    pub fn init(
        gpa: Allocator,
        examples_previous_rows: []const u32,
        examples_next_rows: []const u32,
        chunk_frames: u32,
    ) !ExampleWindows {
        const pair_count: usize = examples_next_rows.len;
        assertf(chunk_frames >= 1 and examples_previous_rows.len == pair_count, @src(), "{d} and {d} rows, {d}", .{
            examples_previous_rows.len,
            pair_count,
            chunk_frames,
        });
        const frames_after: []u32 = try gpa.alloc(u32, pair_count);
        errdefer gpa.free(frames_after);
        // Back from each range's end: a pair whose successor continues its range has one frame more after it.
        var pair: usize = pair_count;
        while (pair > 0) {
            pair -= 1;
            const next_pair: usize = pair + 1;
            const continues: bool = next_pair < pair_count and
                examples_previous_rows[next_pair] == examples_next_rows[pair];
            frames_after[pair] = if (continues) frames_after[next_pair] + 1 else 1;
        }
        var eligible_count: usize = 0;
        for (frames_after) |after| {
            if (after >= chunk_frames) {
                eligible_count += 1;
            }
        }
        assertf(eligible_count > 0, @src(), "no range holds a window of {d} frames after its first", .{chunk_frames});
        const eligible: []u32 = try gpa.alloc(u32, eligible_count);
        errdefer gpa.free(eligible);
        var eligible_at: usize = 0;
        for (frames_after, 0..) |after, pair_index| {
            if (after >= chunk_frames) {
                eligible[eligible_at] = @intCast(pair_index);
                eligible_at += 1;
            }
        }
        const windows: ExampleWindows = .{
            .chunk_frames = chunk_frames,
            .previous_rows = examples_previous_rows,
            .frames_after = frames_after,
            .eligible = eligible,
            .pool_first = eligible_count,
        };
        return windows;
    }

    /// THE TABLE's ROWS FROM `first_row` ON MADE A POOL drawn at `share` of every batch (`ExampleWindows`): the
    /// eligible pairs are in their rows' order, so the pool is the eligible pairs from the first whose frame before is
    /// at `first_row` or later. Where either side holds no window, every window comes from the other.
    pub fn poolLastRows(windows: *ExampleWindows, first_row: u32, share: f32) void {
        assertf(share > 0 and share < 1, @src(), "a pool's share of {d}: above 0, below 1", .{share});
        var place: usize = 0;
        while (place < windows.eligible.len) : (place += 1) {
            const pair: u32 = windows.eligible[place];
            if (windows.previous_rows[pair] >= first_row) {
                break;
            }
        }
        windows.pool_first = place;
        windows.pool_share = share;
    }

    /// `share` OF THE POOL's DRAWS MADE WHERE ITS RANGES BEGIN. Where each range is one answer - what came next, from a
    /// body he was put on - its first window alone begins on that body, and drawn evenly it is one of as many as the
    /// range is long. The pool must be made first (`poolLastRows`), and is not a paired one.
    pub fn drawPoolStarts(
        windows: *ExampleWindows,
        gpa: Allocator,
        share: f32,
    ) Allocator.Error!void {
        assertf(share > 0 and share < 1, @src(), "{d} of a pool's draws where its ranges begin: above 0, below 1", .{
            share,
        });
        const has_a_pool: bool = windows.pool_share > 0 and windows.paired.len == 0;
        assertf(has_a_pool and windows.pool_starts.len == 0, @src(), "a pool's share of {d}, {d} paired windows, " ++
            "{d} first windows already", .{ windows.pool_share, windows.paired.len, windows.pool_starts.len });
        var starts: ArrayList(usize) = .empty;
        errdefer starts.deinit(gpa);
        for (windows.eligible[windows.pool_first..], windows.pool_first..) |pair, place| {
            // The pair before it is the last of another range: one frame after it, its own.
            const begins_its_range: bool = pair == 0 or windows.frames_after[pair - 1] == 1;
            if (begins_its_range) {
                try starts.append(gpa, place);
            }
        }
        windows.pool_starts = try starts.toOwnedSlice(gpa);
        windows.pool_starts_share = share;
    }

    /// THE POOL's DRAWS MADE THE PAIRED WINDOWS `paired` (`PairedWindow`): a pool's share of every batch drawn
    /// uniformly among them instead of among the pool's eligible pairs, which are then never drawn. The pool must be
    /// made first (`poolLastRows`); its rows are the paired windows' takes.
    pub fn pairPool(windows: *ExampleWindows, paired: []const PairedWindow) void {
        assertf(windows.pool_share > 0 and paired.len > 0, @src(), "{d} paired windows for a pool's share of {d}", .{
            paired.len,
            windows.pool_share,
        });
        windows.paired = paired;
    }

    /// One window drawn (`Draw`): uniformly among the eligible pairs without a pool, or with one in the pool at its
    /// share and else before it - each side uniformly within itself, a paired pool's side its paired windows, a share
    /// of the pool's among its ranges' first windows where that was asked (`drawPoolStarts`). Without a pool the draw
    /// is the reference's, one number drawn a window.
    fn drawFrom(windows: ExampleWindows, random: Random) Draw {
        const eligible_count: usize = windows.eligible.len;
        const pool_first: usize = windows.pool_first;
        const is_paired: bool = windows.paired.len > 0;
        const pool_count: usize = if (is_paired) windows.paired.len else eligible_count - pool_first;
        const has_both_sides: bool = pool_first > 0 and pool_count > 0;
        // With one side alone, every window from it: the pool where nothing lies before it.
        const draws_the_pool: bool = if (has_both_sides) random.float(f32) < windows.pool_share else pool_first == 0;
        if (!draws_the_pool) {
            const side_count: usize = if (has_both_sides) pool_first else eligible_count;
            return .{ .eligible = random.uintLessThan(usize, side_count) };
        }
        const has_starts: bool = windows.pool_starts.len > 0;
        const begins_a_range: bool = has_starts and random.float(f32) < windows.pool_starts_share;
        if (begins_a_range) {
            return .{ .eligible = windows.pool_starts[random.uintLessThan(usize, windows.pool_starts.len)] };
        }
        const pool_place: usize = random.uintLessThan(usize, pool_count);
        if (is_paired) {
            return .{ .paired = windows.paired[pool_place] };
        }
        return .{ .eligible = pool_first + pool_place };
    }

    pub fn deinit(windows: *ExampleWindows, gpa: Allocator) void {
        gpa.free(windows.eligible);
        gpa.free(windows.frames_after);
        gpa.free(windows.pool_starts);
        windows.* = undefined;
    }

    /// A batch's windows at the data's speed: each window's first row, drawn uniformly among the eligible pairs, into
    /// `out_first_rows` - the frames after it the table's rows after it (`KinematicFlow.trainStep`). A paired pool's
    /// windows carry their noise, which a first row alone cannot: such a pool is drawn by `drawTimescaled` alone.
    pub fn drawFirstRows(
        windows: ExampleWindows,
        random: Random,
        out_first_rows: []u32,
    ) void {
        assertf(windows.paired.len == 0, @src(), "{d} paired windows drawn as first rows alone", .{
            windows.paired.len,
        });
        for (out_first_rows) |*first_row| {
            const place: usize = windows.drawFrom(random).eligible;
            first_row.* = windows.previous_rows[windows.eligible[place]];
        }
    }

    /// A BATCH's WINDOWS AT RANDOM SPEEDS, for the data's timescale augmentation: each window's first frame drawn
    /// uniformly among the eligible pairs, then its speed (`drawSpeed`), into `out_windows`. A window whose last
    /// frame would read past its range at that speed - its chunk's k x s reaching beyond the frames after it,
    /// computed in floats as the kernels compute it - is left at the data's speed, which always fits. A batch of a
    /// motion played slower and faster than it was captured, drawn afresh at every update: the networks learn the
    /// poses and the steps of every speed in the range from the one capture, where a table of the takes copied at a few
    /// speeds would hold a few and cost their frames. At a spread of 0, every window at the data's speed. A paired
    /// pool's windows are drawn as they are paired, at the data's speed (`PairedWindow.window`).
    pub fn drawTimescaled(
        windows: ExampleWindows,
        random: Random,
        spread: f32,
        out_windows: []TimescaledWindow,
    ) void {
        const last_frame: f32 = _f32(windows.chunk_frames);
        for (out_windows) |*window| {
            const place: usize = switch (windows.drawFrom(random)) {
                .eligible => |eligible_place| eligible_place,
                .paired => |paired| {
                    window.* = paired.window();
                    continue;
                },
            };
            const pair: u32 = windows.eligible[place];
            const drawn_speed: f32 = drawSpeed(random, spread);
            const reach: f32 = @ceil(last_frame * drawn_speed);
            const fits: bool = reach <= _f32(windows.frames_after[pair]);
            const speed: f32 = if (fits) drawn_speed else 1;
            window.* = .{ .first_row = _f32(windows.previous_rows[pair]), .speed = speed };
        }
    }
};

// ------------------------------------------------------------------------------------------------------------------
// THE FUNNEL: WINDOWS PUSHED OFF THE TAKES, AND THE WAY BACK
// ------------------------------------------------------------------------------------------------------------------

/// HOW A BATCH's WINDOWS ARE PUSHED (`Funnel`; a recipe's `lab.FlowReference.funnel`). A flow draws every chunk after
/// the frame before it as that frame is - a body's own lie, or the flow's own last frame - yet learns only from the
/// takes' frames: a lie no take holds is read by networks that never saw one, and the chunk code's decoder, which adds
/// its changes to the frame before as it is, carries an error in that frame from chunk to chunk, never corrected. So
/// a share of every batch's windows is pushed: the window's frames moved part of the way toward another frame of the
/// table at its first frame, the push eased away after it by a spring released from rest (`zm.restSpringShare`).
/// From such a window the networks learn a way back - from a pose near the takes but not of them onto the takes' own
/// motion, with no jump in velocity - what a game's inertialisation does after a cut, made into data:
///
///     frame       0      1      2      4      6      8      15     30
///     push left   1      0.985  0.946  0.828  0.692  0.561  0.232  0.025       a half-life of 0.15 s at 60 Hz
///
///     share        the share of a batch's windows pushed: 0, none - every batch as without the funnel
///     half_life    the seconds in which a push released from rest is halved (`zm.restSpringRate`): 0.15 s - more
///                  than half of it left at the end of a chunk of 8 frames, a fortieth half a second on
///     most_steps   the furthest a push moves a window's first frame, in the takes' own steps (`Funnel`): 30, the
///                  distance the takes' frames move in half a second, on average
pub const FunnelSettings = struct {
    share: f32 = 0,
    half_life: f32 = 0.15,
    most_steps: f32 = 30,

    /// Whether any window is pushed.
    pub fn isOn(settings: FunnelSettings) bool {
        return settings.share > 0;
    }

    /// The spring's damping times a frame's `frame_seconds` - the kernels' `timescale_push_rate`, the y dt in which a
    /// push still holds (1 + y dt k) e^(-y dt k) of itself at a window's frame k.
    pub fn frameRate(settings: FunnelSettings, frame_seconds: f32) f32 {
        return zm.restSpringRate(f32, settings.half_life) * frame_seconds;
    }
};

/// THE FUNNEL's DRAWS (`FunnelSettings`): which of a batch's windows are pushed, toward which frame, and how far - on
/// the host, after the windows are drawn (`pushWindows`). A pushed window's partner is any frame of the table, drawn
/// uniformly - a lie of another take, a step of a walk, a simulated body's lie among the chosen takes - and its share
/// of the way a uniform draw, cut where the push would carry the window's first frame further than the most:
///
///     lambda = u min(1, most / |x_B - x_A|)         u ~ U(0, 1), A the window's first row, B the partner
///
/// so a near partner may be reached and a far one only leaned toward: every push a step toward a pose the table holds,
/// its size spread evenly up to the most. Sizes are read in the pushed numbers alone (the kernels' `TimescaleColumn`:
/// never the simulation bone's travel nor a toe's, never a contact), each weighed as the autoencoders weigh it
/// (`character_flow.writePoseWeights`) - a hip's difference counts as the hips' do, an end joint's barely - and the
/// most is `most_steps` of the takes' own steps, the mean distance from a frame to the next. Memory: the weights with
/// the `gpa` given to `init`, freed by `deinit`; the examples' table is borrowed and must outlive the funnel.
pub const Funnel = struct {
    settings: FunnelSettings,
    width: usize,
    /// The examples' normalised frames, frame after frame (`character_flow.FlowExamples.normalised`), borrowed.
    table: []const f32,
    /// Each number's weight in a push's size: the autoencoders' weight where the number is pushed, 0 where it never is.
    push_weights: []f32,
    /// The takes' mean step, and the furthest a push moves a first frame - `most_steps` of them - in the weighted
    /// numbers' units.
    mean_step: f32,
    most_distance: f32,

    /// The pairs the mean step is read over at most, spread evenly over the examples': enough for the mean to four
    /// digits, a fraction of a second on the host for a million frames.
    pub const most_step_pairs: usize = 65_536;

    /// The funnel of `settings` over the table of `examples` (its frames laid as `layout` says), each number weighed
    /// as `weights` say, the takes' mean step measured over the examples' pairs.
    pub fn init(
        gpa: Allocator,
        settings: FunnelSettings,
        examples: character_flow.FlowExamples,
        layout: character_flow.PoseLayout,
        weights: []const f32,
    ) !Funnel {
        const width: usize = examples.width;
        const shapes_agree: bool = weights.len == width and layout.width() == width;
        assertf(shapes_agree, @src(), "{d} weights, a layout of {d}, frames of {d}", .{
            weights.len,
            layout.width(),
            width,
        });
        const row_count: usize = examples.frame_count;
        assertf(row_count > 0 and row_count < 1 << 24, @src(), "a funnel over {d} frames: 1 to 2^24, a float's", .{
            row_count,
        });
        const push_weights: []f32 = try gpa.alloc(f32, width);
        @memcpy(push_weights, weights);
        const never_pushed = [4]character_flow.PoseKind{
            .root_velocity,
            .root_angular_velocity,
            .toe_velocities,
            .contacts,
        };
        for (never_pushed) |kind| {
            const range: character_flow.PoseRange = layout.rangeOf(kind);
            @memset(push_weights[range.first..][0..range.count], 0);
        }
        var funnel: Funnel = .{
            .settings = settings,
            .width = width,
            .table = examples.normalised[0 .. row_count * width],
            .push_weights = push_weights,
            .mean_step = 1,
            .most_distance = 0,
        };
        funnel.mean_step = funnel.meanStep(examples.previous_rows, examples.next_rows);
        funnel.most_distance = settings.most_steps * funnel.mean_step;
        return funnel;
    }

    pub fn deinit(funnel: *Funnel, gpa: Allocator) void {
        gpa.free(funnel.push_weights);
        funnel.* = undefined;
    }

    /// The weighted distance between the table's rows `first_row` and `second_row`, over the pushed numbers.
    pub fn distance(funnel: Funnel, first_row: usize, second_row: usize) f32 {
        const width: usize = funnel.width;
        const first: []const f32 = funnel.table[first_row * width ..][0..width];
        const second: []const f32 = funnel.table[second_row * width ..][0..width];
        var squared_sum: f32 = 0;
        for (first, second, funnel.push_weights) |first_number, second_number, weight| {
            const difference: f32 = second_number - first_number;
            squared_sum += weight * difference * difference;
        }
        return @sqrt(squared_sum);
    }

    /// THE TAKES' MEAN STEP: the mean distance (`distance`) between the two frames of each pair of the examples -
    /// `previous_rows` and `next_rows`, a frame and the next of its range - over at most `most_step_pairs` of them,
    /// spread evenly. 1 where there is no pair, or no step.
    fn meanStep(funnel: Funnel, previous_rows: []const u32, next_rows: []const u32) f32 {
        const pair_count: usize = previous_rows.len;
        if (pair_count == 0) {
            return 1;
        }
        const stride: usize = @max(pair_count / most_step_pairs, 1);
        var step_sum: f64 = 0;
        var steps: usize = 0;
        var pair: usize = 0;
        while (pair < pair_count) : (pair += stride) {
            step_sum += funnel.distance(previous_rows[pair], next_rows[pair]);
            steps += 1;
        }
        const mean_step: f64 = step_sum / _f64(steps);
        if (mean_step <= 0) {
            return 1;
        }
        return @floatCast(mean_step);
    }

    /// THE PUSHES OF A BATCH's WINDOWS, drawn from `random` into `windows` once their first rows and speeds are drawn
    /// (`ExampleWindows.drawTimescaled`, which leaves every window unpushed): each window pushed at the settings'
    /// share, toward a partner drawn uniformly over the table, its share of the way lambda as this type's comment
    /// says. A window whose partner is its own pose stays unpushed. Three draws a pushed window, one an unpushed. A
    /// paired window (`PairedWindow`) is never pushed and draws nothing: its noise drew the chunk the body lived.
    pub fn pushWindows(funnel: Funnel, random: Random, windows: []TimescaledWindow) void {
        const row_count: u32 = @intCast(funnel.table.len / funnel.width);
        const share: f32 = funnel.settings.share;
        for (windows) |*window| {
            const is_paired: bool = window.noise_row >= 0;
            if (is_paired) {
                continue;
            }
            const is_pushed: bool = random.float(f32) < share;
            if (!is_pushed) {
                continue;
            }
            const partner: u32 = random.uintLessThan(u32, row_count);
            const drawn: f32 = random.float(f32);
            const first_row: usize = @trunc(window.first_row);
            const way: f32 = funnel.distance(first_row, partner);
            if (way <= 0) {
                continue;
            }
            const reach: f32 = @min(funnel.most_distance / way, 1);
            window.push_row = _f32(partner);
            window.push_share = drawn * reach;
        }
    }
};

/// HIS OWN FRAMES AS STARTS. At play a chunk begins on the last frame played of the chunk before it, read back from a
/// code - and a code gives a motion back a little slower and smaller than it was. A flow taught from the takes' frames
/// alone reads such a frame as what it would be in them, the beginning of a pause, and goes on slower still: a motion
/// that nothing asks for dies down from chunk to chunk (the imagined dance of Dec 24, robotgpu_plan.md 4.26). So a
/// share of the flow's windows begin on frames that its own code gave back, and go on as the takes did from there,
/// what lies between eased away as a push is (`Funnel`; the kernels' `timescalePush`).
///
///     the frames     a chunk's last played, of `chunk_rows` spread evenly over the table, made once the code is
///                    learned (`ChunkAutoencoder.rebuildSpareRows`) and kept in the table's spare rows
///     a window       the takes' frame there, pushed the whole of the way to the one given back
///
/// Memory: `chunk_rows` with the `gpa` given to `init`, freed by `deinit`.
pub const RebuiltStarts = struct {
    /// The share of a batch's windows that begin on one.
    share: f32,
    /// How many frames of a chunk are played before the next begins.
    played_frames: u32,
    /// [start]: the table's row that its chunk came after.
    chunk_rows: []u32,
    /// The table's row that holds the first of them; the others follow.
    first_spare_row: u32,

    /// `count` of them, or as many as there are: each where a stretch of the table holds a chunk's played frames and
    /// the whole of the next chunk.
    pub fn init(
        gpa: Allocator,
        examples: character_flow.FlowExamples,
        chunk_frames: u32,
        played_frames: u32,
        count: u32,
        share: f32,
    ) !RebuiltStarts {
        const is_usable: bool = share > 0 and share <= 1 and count > 0 and played_frames >= 1 and
            played_frames <= chunk_frames;
        assertf(is_usable, @src(), "{d} of the windows on {d} frames, {d} played of a chunk of {d}", .{
            share,
            count,
            played_frames,
            chunk_frames,
        });
        const previous_rows: []const u32 = examples.previous_rows;
        var windows: ExampleWindows =
            try .init(gpa, previous_rows, examples.next_rows, played_frames + chunk_frames);
        defer windows.deinit(gpa);
        const found: u64 = windows.eligible.len;
        assertf(found > 0, @src(), "no stretch of the table holds a chunk's {d} played frames and {d} more", .{
            played_frames,
            chunk_frames,
        });
        const chunk_rows: []u32 = try gpa.alloc(u32, @intCast(@min(count, found)));
        for (chunk_rows, 0..) |*chunk_row, start| {
            const place: usize = @intCast(@as(u64, start) * found / chunk_rows.len);
            chunk_row.* = previous_rows[windows.eligible[place]];
        }
        return .{
            .share = share,
            .played_frames = played_frames,
            .chunk_rows = chunk_rows,
            .first_spare_row = @intCast(examples.frame_count),
        };
    }

    pub fn deinit(starts: *RebuiltStarts, gpa: Allocator) void {
        gpa.free(starts.chunk_rows);
        starts.* = undefined;
    }

    /// `share` of a batch's `windows` made to begin on one, wherever they were drawn and however pushed.
    pub fn beginWindows(
        starts: RebuiltStarts,
        random: Random,
        windows: []TimescaledWindow,
    ) void {
        for (windows) |*window| {
            const begins_on_one: bool = random.float(f32) < starts.share;
            if (!begins_on_one) {
                continue;
            }
            const start: usize = random.uintLessThan(usize, starts.chunk_rows.len);
            window.* = .{
                .first_row = _f32(starts.chunk_rows[start] + starts.played_frames),
                .speed = 1,
                .push_row = _f32(starts.first_spare_row + start),
                .push_share = 1,
            };
        }
    }
};

// ------------------------------------------------------------------------------------------------------------------
// THE AUTOENCODER
// ------------------------------------------------------------------------------------------------------------------

/// WHAT GIVES EVERY POSE ITS LATENT (`AutoencoderSettings.kind`):
///
///     trained        the reference's autoencoder: two networks trained on pairs of frames
///                    (`PoseAutoencoder.trainStep`)
///     weighted_pca   the poses' weighted principal axes (`PrincipalAxes`): the linear autoencoder in closed form, each
///                    network one plain layer whose weights are solved from the frames once, never trained - so the
///                    whole of a budget goes to the flow
pub const AutoencoderKind = enum { trained, weighted_pca };

/// HOW THE POSE AUTOENCODER IS SHAPED AND TRAINED - every number the reference's (train.py:695-755):
///
///     the encoder     the pose -> 512 ELU -> 256, the latent (`networks.MLP` of depth 2: one hidden layer)
///     the decoder     256 -> 512 ELU -> the pose, its output times every number's spread
///     the batch       2,048 pairs of consecutive frames a step: 4,096 frames through each network
///     the loss        3 mean(w |x - x'|) + 15 mean(w |(x1 - x0) - (x1' - x0')|)     the frames rebuilt, their change
///                     + 0.01 mean|z| + 0.1 mean|z1 - z0|                             the latents small and smooth
///     the steps       500,000, the rate 1e-3 linear to zero - a run with a budget in hours fixes the count as the
///                     flow's (geno_trainer)
///     the optimiser   AdamW with AMSGrad over both networks, its weight decay 0.01, PyTorch's default
///
/// Those are the `trained` kind's. A `weighted_pca` reads `latent_width` alone - its axes, each network a plain layer
/// to or from them - and solves its weights (`PrincipalAxes`): the hidden width, the batch, the losses' weights, the
/// steps and the optimiser are a trained autoencoder's only.
pub const AutoencoderSettings = struct {
    kind: AutoencoderKind = .trained,
    latent_width: u32 = 256,
    hidden_width: u32 = 512,
    batch_pairs: u32 = 2048,
    training_steps: u32 = 500_000,
    learning_rate: f32 = 1.0e-3,
    weight_decay: f32 = 0.01,
    frame_weight: f32 = 3,
    frame_change_weight: f32 = 15,
    latent_weight: f32 = 0.01,
    latent_change_weight: f32 = 0.1,
    seed: u32 = 2,

    /// The learning rate at update `update` (from 1): linear to zero over `training_steps` (`linearRate`).
    pub fn rateAt(settings: AutoencoderSettings, update: u32) f32 {
        return linearRate(settings.learning_rate, settings.training_steps, update);
    }

    /// The rows each network's pass holds: both frames of every pair.
    pub fn passRows(settings: AutoencoderSettings) u32 {
        return 2 * settings.batch_pairs;
    }
};

/// THE LATENT's STATISTICS (the reference's Zoffset, Zscale, Zdist, Zmin and Zmax, train.py:810-820) and every frame's
/// latent normalised by them - the table the flow learns. Every number's mean; ONE scale for all of them, the mean of
/// their standard deviations (the reference repeats it a number, and so do `scales`, which the device reads number by
/// number); each normalised number's spread, its lowest and its highest. Every slice is allocated from the `gpa`
/// given to `ofLatents` and freed by `deinit`.
pub const LatentStatistics = struct {
    width: usize,
    frame_count: usize,
    offsets: []f32,
    scales: []f32,
    spreads: []f32,
    lowest: []f32,
    highest: []f32,
    /// Every frame's latent normalised, (z - offset) / scale, frame after frame.
    normalised: []f32,

    /// The statistics of `latents` - frames of `width` numbers, frame after frame, as the encoder writes them
    /// (`PoseAutoencoder.encodeFrames`) - with every sum in f64, and the deviations the population's, as numpy's.
    pub fn ofLatents(
        gpa: Allocator,
        latents: []const f32,
        width: usize,
    ) !LatentStatistics {
        assertf(width > 0 and latents.len > 0 and latents.len % width == 0, @src(), "{d} numbers in frames of {d}", .{
            latents.len,
            width,
        });
        const frame_count: usize = latents.len / width;
        const offsets: []f32 = try gpa.alloc(f32, width);
        errdefer gpa.free(offsets);
        const scales: []f32 = try gpa.alloc(f32, width);
        errdefer gpa.free(scales);
        const spreads: []f32 = try gpa.alloc(f32, width);
        errdefer gpa.free(spreads);
        const lowest: []f32 = try gpa.alloc(f32, width);
        errdefer gpa.free(lowest);
        const highest: []f32 = try gpa.alloc(f32, width);
        errdefer gpa.free(highest);
        const normalised: []f32 = try gpa.alloc(f32, latents.len);
        errdefer gpa.free(normalised);
        const frames: f64 = _f64(frame_count);
        // Every number's mean and deviation; the one scale, the deviations' mean.
        var deviations_sum: f64 = 0;
        for (offsets, 0..) |*offset, number| {
            var sum: f64 = 0;
            for (0..frame_count) |frame| {
                sum += latents[frame * width + number];
            }
            const mean: f64 = sum / frames;
            var squares: f64 = 0;
            for (0..frame_count) |frame| {
                const difference: f64 = latents[frame * width + number] - mean;
                squares += difference * difference;
            }
            offset.* = @floatCast(mean);
            deviations_sum += @sqrt(squares / frames);
        }
        const scale: f64 = deviations_sum / _f64(width);
        assertf(scale > 0, @src(), "latents that never move: no scale to normalise them by", .{});
        @memset(scales, @floatCast(scale));
        // The normalised table, then each normalised number's spread and range, as the reference takes them from it.
        for (normalised, latents, 0..) |*value, latent, index| {
            const offset: f64 = offsets[index % width];
            value.* = @floatCast((latent - offset) / scale);
        }
        for (spreads, lowest, highest, 0..) |*spread, *low, *high, number| {
            var sum: f64 = 0;
            low.* = normalised[number];
            high.* = normalised[number];
            for (0..frame_count) |frame| {
                const value: f32 = normalised[frame * width + number];
                sum += value;
                low.* = @min(low.*, value);
                high.* = @max(high.*, value);
            }
            const mean: f64 = sum / frames;
            var squares: f64 = 0;
            for (0..frame_count) |frame| {
                const difference: f64 = normalised[frame * width + number] - mean;
                squares += difference * difference;
            }
            spread.* = @floatCast(@sqrt(squares / frames));
        }
        const statistics: LatentStatistics = .{
            .width = width,
            .frame_count = frame_count,
            .offsets = offsets,
            .scales = scales,
            .spreads = spreads,
            .lowest = lowest,
            .highest = highest,
            .normalised = normalised,
        };
        return statistics;
    }

    /// Frees every slice (all from the `gpa` given to `ofLatents`).
    pub fn deinit(statistics: *LatentStatistics, gpa: Allocator) void {
        gpa.free(statistics.normalised);
        gpa.free(statistics.highest);
        gpa.free(statistics.lowest);
        gpa.free(statistics.spreads);
        gpa.free(statistics.scales);
        gpa.free(statistics.offsets);
        statistics.* = undefined;
    }

    /// Frame `frame`'s normalised latent.
    pub fn rowOf(statistics: LatentStatistics, frame: usize) []const f32 {
        return statistics.normalised[frame * statistics.width ..][0..statistics.width];
    }

    /// LATENTS FROM ELSEWHERE NORMALISED as the table's are, (z - offset) / scale, number by number: `latents`, rows
    /// of the latent's width one after another, into `out_normalised` - the codes of poses the takes do not hold
    /// (`PoseAutoencoder.encodePoses`: a simulated body's, read back through the copy), made starts the flow can roll
    /// out from (`KinematicFlow.sampleRollouts`). The same arithmetic as the table's, in f32 where the table's is in
    /// f64: a frame of the takes encoded this way lands within rounding of its own row.
    pub fn normaliseLatents(
        statistics: LatentStatistics,
        latents: []const f32,
        out_normalised: []f32,
    ) void {
        const rows_fit: bool = latents.len % statistics.width == 0 and out_normalised.len == latents.len;
        assertf(rows_fit, @src(), "{d} numbers into {d}, in rows of {d}", .{
            latents.len,
            out_normalised.len,
            statistics.width,
        });
        for (out_normalised, latents, 0..) |*normalised, latent, index| {
            const number: usize = index % statistics.width;
            normalised.* = (latent - statistics.offsets[number]) / statistics.scales[number];
        }
    }
};

/// THE POSES' WEIGHTED PRINCIPAL AXES (`AutoencoderKind.weighted_pca`): the linear autoencoder in closed form. Every
/// frame's normalised pose, each number less its mean and times the square root of its weight in the autoencoder's
/// frame loss (`character_flow.writePoseWeights`), and the covariance of those weighted frames:
///
///     y = sqrt(w) (x - mean)               number by number
///     C = mean over the frames of y yT     the weighted covariance, summed in f64
///     C a_k = lambda_k a_k                 its eigenvectors, the axes (`zn.eigh`), the largest variance first
///
/// The first k axes are the k directions that together hold the most of the weighted variance. The code that
/// projects a pose onto them and back,
///
///     z_k = a_k . y          x' = mean + (1 / sqrt(w)) sum over k of z_k a_k
///
/// is the nearest any linear code of k numbers comes to the poses in the autoencoder's own weighting: the frames'
/// mean of sum over numbers of w (x - x')^2 - the reference's frame loss, squared instead of absolute - is exactly the
/// variance of the axes left out (`keptShare`). What it does not have is the trained autoencoder's nonlinear decoder,
/// and its losses on the frames' change and on the latent's smoothness. A STILL number - its spread below
/// `character_flow.PoseStatistics.stillest_spread` - has no variance to keep: it is left out of the covariance, every
/// axis is zero on it, and the decoder gives it its mean. Every slice is allocated from the `gpa` given to `ofFrames`
/// and freed by `deinit`.
pub const PrincipalAxes = struct {
    pose_width: usize,
    axis_count: usize,
    /// Every number's mean over the frames.
    means: []f64,
    /// The axes, the largest variance first: axis k's direction at `k * pose_width`, unit length, number by number.
    axes: []f64,
    /// The weighted variance along each axis, lambda_k.
    variances: []f64,
    /// Every number's weighted variance, summed: C's trace, what the axes' variances are shares of.
    total_variance: f64,

    /// Whether the column `first` of the eigenvalues holds a larger variance than `second` - the axes' order.
    fn largerVariance(eigenvalues: []const f64, first: usize, second: usize) bool {
        return eigenvalues[first] > eigenvalues[second];
    }

    /// THE FIRST `axis_count` AXES of `normalised_frames` - frames of `pose_width` numbers, frame after frame (the
    /// examples' table) - each number weighed by `weights` (`character_flow.writePoseWeights`), the still ones found
    /// by `spreads` (`character_flow.PoseStatistics`'s). An error where more axes are asked for than numbers move.
    pub fn ofFrames(
        gpa: Allocator,
        normalised_frames: []const f32,
        pose_width: usize,
        weights: []const f32,
        spreads: []const f32,
        axis_count: usize,
    ) !PrincipalAxes {
        const holds_frames: bool = pose_width > 0 and normalised_frames.len > 0 and
            normalised_frames.len % pose_width == 0;
        assertf(holds_frames, @src(), "{d} numbers in frames of {d}", .{ normalised_frames.len, pose_width });
        assertf(weights.len == pose_width and spreads.len == pose_width, @src(), "{d} weights, {d} spreads", .{
            weights.len,
            spreads.len,
        });
        assertf(axis_count > 0, @src(), "no axis asked for", .{});
        const frame_count: usize = normalised_frames.len / pose_width;
        const frames: f64 = _f64(frame_count);
        // The numbers that move: those the covariance is over.
        const moving_numbers: []usize = try gpa.alloc(usize, pose_width);
        defer gpa.free(moving_numbers);
        var moving_count: usize = 0;
        for (spreads, 0..) |spread, number| {
            const is_still: bool = spread < character_flow.PoseStatistics.stillest_spread;
            if (is_still) {
                continue;
            }
            moving_numbers[moving_count] = number;
            moving_count += 1;
        }
        if (axis_count > moving_count) {
            return error.MoreAxesThanMovingNumbers;
        }
        const moving: []const usize = moving_numbers[0..moving_count];
        const root_weights: []f64 = try gpa.alloc(f64, moving_count);
        defer gpa.free(root_weights);
        for (root_weights, moving) |*root_weight, number| {
            const weight: f64 = weights[number];
            root_weight.* = @sqrt(weight);
        }
        // Every number's mean.
        const means: []f64 = try gpa.alloc(f64, pose_width);
        errdefer gpa.free(means);
        @memset(means, 0);
        for (0..frame_count) |frame| {
            const row: []const f32 = normalised_frames[frame * pose_width ..][0..pose_width];
            for (means, row) |*mean, value| {
                mean.* += value;
            }
        }
        for (means) |*mean| {
            mean.* /= frames;
        }
        // The weighted frames' covariance over the moving numbers: its upper triangle summed frame by frame, then
        // divided by the frames and mirrored.
        const covariance: []f64 = try gpa.alloc(f64, moving_count * moving_count);
        defer gpa.free(covariance);
        @memset(covariance, 0);
        const weighted: []f64 = try gpa.alloc(f64, moving_count);
        defer gpa.free(weighted);
        for (0..frame_count) |frame| {
            const row: []const f32 = normalised_frames[frame * pose_width ..][0..pose_width];
            for (weighted, moving, root_weights) |*value, number, root_weight| {
                value.* = root_weight * (row[number] - means[number]);
            }
            for (weighted, 0..) |first_value, first| {
                const covariance_row: []f64 = covariance[first * moving_count ..][0..moving_count];
                for (covariance_row[first..], weighted[first..]) |*sum, second_value| {
                    sum.* += first_value * second_value;
                }
            }
        }
        var total_variance: f64 = 0;
        for (0..moving_count) |first| {
            for (first..moving_count) |second| {
                const value: f64 = covariance[first * moving_count + second] / frames;
                covariance[first * moving_count + second] = value;
                covariance[second * moving_count + first] = value;
            }
            total_variance += covariance[first * moving_count + first];
        }
        // Its eigenvectors, the axes, as the columns of `vectors`; the covariance overwritten by its diagonal form.
        const vectors: []f64 = try gpa.alloc(f64, moving_count * moving_count);
        defer gpa.free(vectors);
        const eigenvalues: []f64 = try gpa.alloc(f64, moving_count);
        defer gpa.free(eigenvalues);
        const covariance_matrix: zn.Tensor(f64) = try .fromSlice(covariance, &.{ moving_count, moving_count });
        const vectors_matrix: zn.Tensor(f64) = try .fromSlice(vectors, &.{ moving_count, moving_count });
        try zn.eigh(f64, eigenvalues, vectors_matrix, covariance_matrix);
        // The columns ordered by their variance, the largest first; the first `axis_count` set back into the pose.
        const order: []usize = try gpa.alloc(usize, moving_count);
        defer gpa.free(order);
        for (order, 0..) |*column, index| {
            column.* = index;
        }
        const variances_by_column: []const f64 = eigenvalues;
        sort(usize, order, variances_by_column, largerVariance);
        const axes: []f64 = try gpa.alloc(f64, axis_count * pose_width);
        errdefer gpa.free(axes);
        @memset(axes, 0);
        const variances: []f64 = try gpa.alloc(f64, axis_count);
        errdefer gpa.free(variances);
        for (variances, order[0..axis_count], 0..) |*variance, column, axis| {
            // A variance a rounding below zero is none.
            variance.* = @max(eigenvalues[column], 0);
            const axis_numbers: []f64 = axes[axis * pose_width ..][0..pose_width];
            for (moving, 0..) |number, row| {
                axis_numbers[number] = vectors[row * moving_count + column];
            }
        }
        const principal_axes: PrincipalAxes = .{
            .pose_width = pose_width,
            .axis_count = axis_count,
            .means = means,
            .axes = axes,
            .variances = variances,
            .total_variance = total_variance,
        };
        return principal_axes;
    }

    /// Frees every slice (all from the `gpa` given to `ofFrames`).
    pub fn deinit(principal_axes: *PrincipalAxes, gpa: Allocator) void {
        gpa.free(principal_axes.variances);
        gpa.free(principal_axes.axes);
        gpa.free(principal_axes.means);
        principal_axes.* = undefined;
    }

    /// The share of the weighted variance the axes keep: 1 less the frames' mean weighted error once projected onto
    /// them and back, over the error of a code that kept nothing (every pose its mean).
    pub fn keptShare(principal_axes: PrincipalAxes) f64 {
        if (principal_axes.total_variance <= 0) {
            return 1;
        }
        var kept_variance: f64 = 0;
        for (principal_axes.variances) |variance| {
            kept_variance += variance;
        }
        return kept_variance / principal_axes.total_variance;
    }

    /// THE AXES AS THE TWO NETWORKS' WEIGHTS - one plain layer each (`PoseAutoencoder.init` for a weighted PCA) - into
    /// `host_params` at the layers' own offsets, W input-major as the kit lays it (`kit_mlp.KitLayer`):
    ///
    ///     encoder   z_k = b_k + sum over i of x_i W_ik      W_ik = sqrt(w_i) a_ki
    ///                                                        b_k = -sum over i of W_ik mean_i
    ///     decoder   o_i = b'_i + sum over k of z_k W'_ki    W'_ki = a_ki / (sqrt(w_i) spread_i)
    ///                                                        b'_i = mean_i / spread_i
    ///
    /// The decoder's output in the spreads' units, as the trained decoder's is: `PoseAutoencoder.decodeRows` multiplies
    /// it by the spreads, into x' = mean + (1 / sqrt(w)) sum over k of z_k a_k. A still number's row of the decoder is
    /// zero - times its spread, nothing, which is where its normalised value always is. `weights` and `spreads` are
    /// the ones the axes were found with.
    pub fn writeParams(
        principal_axes: PrincipalAxes,
        encoder_layer: kit_mlp.KitLayer,
        decoder_layer: kit_mlp.KitLayer,
        weights: []const f32,
        spreads: []const f32,
        host_params: []f32,
    ) void {
        const pose_width: usize = principal_axes.pose_width;
        const axis_count: usize = principal_axes.axis_count;
        const encoder_fits: bool = encoder_layer.kind == .plain and encoder_layer.input_width == pose_width and
            encoder_layer.output_width == axis_count;
        const decoder_fits: bool = decoder_layer.kind == .plain and decoder_layer.input_width == axis_count and
            decoder_layer.output_width == pose_width;
        assertf(encoder_fits and decoder_fits, @src(), "layers of {d} -> {d} and {d} -> {d} for {d} axes of {d}", .{
            encoder_layer.input_width,
            encoder_layer.output_width,
            decoder_layer.input_width,
            decoder_layer.output_width,
            axis_count,
            pose_width,
        });
        const matrix_floats: usize = pose_width * axis_count;
        const encoder_at: usize = encoder_layer.weights_offset;
        const decoder_at: usize = decoder_layer.weights_offset;
        const encoder_weights: []f32 = host_params[encoder_at..][0..matrix_floats];
        const encoder_biases: []f32 = host_params[encoder_at + matrix_floats ..][0..axis_count];
        const decoder_weights: []f32 = host_params[decoder_at..][0..matrix_floats];
        const decoder_biases: []f32 = host_params[decoder_at + matrix_floats ..][0..pose_width];
        // The encoder, axis by axis.
        for (encoder_biases, 0..) |*encoder_bias, axis| {
            const axis_numbers: []const f64 = principal_axes.axes[axis * pose_width ..][0..pose_width];
            var bias: f64 = 0;
            for (axis_numbers, weights, principal_axes.means, 0..) |axis_number, weight, mean, number| {
                const wide_weight: f64 = weight;
                const encoder_weight: f64 = @sqrt(wide_weight) * axis_number;
                encoder_weights[number * axis_count + axis] = @floatCast(encoder_weight);
                bias -= encoder_weight * mean;
            }
            encoder_bias.* = @floatCast(bias);
        }
        // The decoder, number by number.
        const means: []const f64 = principal_axes.means;
        for (decoder_biases, weights, spreads, means, 0..) |*decoder_bias, weight, spread, mean, number| {
            const is_still: bool = spread < character_flow.PoseStatistics.stillest_spread;
            const wide_weight: f64 = weight;
            const wide_spread: f64 = spread;
            const unweighting: f64 = if (is_still) 0 else 1 / (@sqrt(wide_weight) * wide_spread);
            for (0..axis_count) |axis| {
                const axis_number: f64 = principal_axes.axes[axis * pose_width + number];
                decoder_weights[axis * pose_width + number] = @floatCast(axis_number * unweighting);
            }
            const mean_in_spreads: f64 = if (is_still) 0 else mean / wide_spread;
            decoder_bias.* = @floatCast(mean_in_spreads);
        }
    }
};

/// The squared distance between two projected poses.
fn squaredDistance(first: []const f32, second: []const f32) f32 {
    var distance: f32 = 0;
    for (first, second) |first_number, second_number| {
        const difference: f32 = first_number - second_number;
        distance += difference * difference;
    }
    return distance;
}

/// THE TAKES SEEN IN THEIR LEADING WEIGHTED PRINCIPAL AXES - where the branches are read (`labelRollouts`) and where
/// the takes pass close to one another (`closestApproaches`). The takes' first `axis_count` axes (`PrincipalAxes`, the
/// autoencoder's weights, so that a hip's difference counts as the hips' do), the projection onto them as one matrix
/// and one offset,
///
///     z_k = c_k + sum over i of P_ki x_i        P_ki = a_ki sqrt(w_i)        c_k = -sum over i of P_ki mean_i
///
/// every take frame projected, each with its label, and the takes' own step: the mean distance from a take frame to
/// the next of the same label. Distances are read in steps - a distance of 2 is two frames' worth of the takes' own
/// motion - so that they mean the same in any number of axes. Every slice from the `gpa` given to `ofTakes`, freed by
/// `deinit`.
pub const TakeProjection = struct {
    pose_width: usize,
    axis_count: usize,
    /// P, axis after axis, and c.
    projection: []f32,
    offsets: []f32,
    /// Every take frame projected, frame after frame, and its label.
    projected_takes: []f32,
    take_labels: []u8,
    /// The takes' mean step, in the projection's units.
    mean_step: f32,

    /// The take frame nearest a pose, and its distance in steps.
    pub const Nearest = struct {
        take_frame: usize,
        steps: f32,
    };

    /// The projection of `take_frames` - the examples' normalised table, frames of `pose_width` - each frame's label
    /// in `take_labels`; the axes found with `weights` and `spreads` (`PrincipalAxes.ofFrames`).
    pub fn ofTakes(
        gpa: Allocator,
        take_frames: []const f32,
        take_labels: []const u8,
        pose_width: usize,
        weights: []const f32,
        spreads: []const f32,
        axis_count: usize,
    ) !TakeProjection {
        const take_count: usize = take_frames.len / pose_width;
        assertf(take_labels.len == take_count, @src(), "{d} labels for {d} take frames", .{
            take_labels.len,
            take_count,
        });
        var principal_axes: PrincipalAxes = try .ofFrames(gpa, take_frames, pose_width, weights, spreads, axis_count);
        defer principal_axes.deinit(gpa);
        const projection: []f32 = try gpa.alloc(f32, axis_count * pose_width);
        errdefer gpa.free(projection);
        const offsets: []f32 = try gpa.alloc(f32, axis_count);
        errdefer gpa.free(offsets);
        for (offsets, 0..) |*offset, axis| {
            var offset_sum: f64 = 0;
            for (weights, principal_axes.means, 0..) |weight, mean, number| {
                const wide_weight: f64 = weight;
                const entry: f64 = principal_axes.axes[axis * pose_width + number] * @sqrt(wide_weight);
                projection[axis * pose_width + number] = @floatCast(entry);
                offset_sum -= entry * mean;
            }
            offset.* = @floatCast(offset_sum);
        }
        const projected_takes: []f32 = try gpa.alloc(f32, take_count * axis_count);
        errdefer gpa.free(projected_takes);
        const labels: []u8 = try gpa.dupe(u8, take_labels);
        var view: TakeProjection = .{
            .pose_width = pose_width,
            .axis_count = axis_count,
            .projection = projection,
            .offsets = offsets,
            .projected_takes = projected_takes,
            .take_labels = labels,
            .mean_step = 1,
        };
        for (0..take_count) |take_frame| {
            const take_pose: []const f32 = take_frames[take_frame * pose_width ..][0..pose_width];
            view.project(take_pose, projected_takes[take_frame * axis_count ..][0..axis_count]);
        }
        // The step: consecutive frames of one label.
        var step_sum: f64 = 0;
        var steps: usize = 0;
        for (1..take_count) |take_frame| {
            if (labels[take_frame] != labels[take_frame - 1]) {
                continue;
            }
            const before: []const f32 = projected_takes[(take_frame - 1) * axis_count ..][0..axis_count];
            const now: []const f32 = projected_takes[take_frame * axis_count ..][0..axis_count];
            step_sum += @sqrt(squaredDistance(before, now));
            steps += 1;
        }
        const mean_step: f64 = step_sum / _f64(@max(steps, 1));
        view.mean_step = @floatCast(@max(mean_step, 1e-12));
        return view;
    }

    pub fn deinit(view: *TakeProjection, gpa: Allocator) void {
        gpa.free(view.take_labels);
        gpa.free(view.projected_takes);
        gpa.free(view.offsets);
        gpa.free(view.projection);
        view.* = undefined;
    }

    /// `pose` projected, into `out_projected` (`axis_count` numbers).
    pub fn project(view: TakeProjection, pose: []const f32, out_projected: []f32) void {
        const pose_width: usize = view.pose_width;
        for (out_projected, view.offsets, 0..) |*value, offset, axis| {
            const axis_row: []const f32 = view.projection[axis * pose_width ..][0..pose_width];
            var sum: f32 = offset;
            for (axis_row, pose) |entry, number| {
                sum += entry * number;
            }
            value.* = sum;
        }
    }

    /// The take frame nearest `pose`, found by exhaustive search, and its distance in steps; `scratch` holds one
    /// projection.
    pub fn nearestTake(view: TakeProjection, pose: []const f32, scratch: []f32) Nearest {
        view.project(pose, scratch);
        const axis_count: usize = view.axis_count;
        var nearest_frame: usize = 0;
        var nearest_squared: f32 = inf(f32);
        for (0..view.take_labels.len) |take_frame| {
            const take_point: []const f32 = view.projected_takes[take_frame * axis_count ..][0..axis_count];
            const squared: f32 = squaredDistance(take_point, scratch);
            if (squared < nearest_squared) {
                nearest_squared = squared;
                nearest_frame = take_frame;
            }
        }
        const nearest: Nearest = .{ .take_frame = nearest_frame, .steps = @sqrt(nearest_squared) / view.mean_step };
        return nearest;
    }

    /// The take frame nearest a pose among a chosen few: its place in their list, and its distance in steps.
    pub const NearestPlace = struct {
        place: usize,
        steps: f32,
    };

    /// THE TAKE FRAME NEAREST `pose` AMONG `take_frames` alone - `nearestTake`'s search over a list of the takes'
    /// frames, as the takes' lying frames are searched for the one most like a body lying where no take lay: its place
    /// in `take_frames` and its distance in steps. `take_frames` holds one frame at least; `scratch` one projection.
    pub fn nearestAmong(
        view: TakeProjection,
        pose: []const f32,
        take_frames: []const usize,
        scratch: []f32,
    ) NearestPlace {
        assertf(take_frames.len > 0, @src(), "a nearest take frame among none", .{});
        view.project(pose, scratch);
        const axis_count: usize = view.axis_count;
        var nearest_place: usize = 0;
        var nearest_squared: f32 = inf(f32);
        for (take_frames, 0..) |take_frame, place| {
            const take_point: []const f32 = view.projected_takes[take_frame * axis_count ..][0..axis_count];
            const squared: f32 = squaredDistance(take_point, scratch);
            if (squared < nearest_squared) {
                nearest_squared = squared;
                nearest_place = place;
            }
        }
        const nearest: NearestPlace = .{ .place = nearest_place, .steps = @sqrt(nearest_squared) / view.mean_step };
        return nearest;
    }

    /// THE BRANCHES' LABELS: every rollout frame given the label of the take frame nearest it - the clip a rollout is
    /// in at each moment, read off the takes themselves (`character_flow.HeldRuns` reads its changes) - and its
    /// distance from that frame in steps: how far the rollout strays there from anything the takes hold.
    /// `rollout_poses` the rollouts' normalised poses, [frame][rollout][number] as they are decoded, `rollout_count`
    /// of them; `out_labels` and `out_steps` [rollout][frame]. Scratch from `gpa`, freed before the return.
    pub fn labelRollouts(
        view: TakeProjection,
        gpa: Allocator,
        rollout_poses: []const f32,
        rollout_count: usize,
        out_labels: []u8,
        out_steps: []f32,
    ) !void {
        const pose_width: usize = view.pose_width;
        const block_floats: usize = rollout_count * pose_width;
        const frame_count: usize = rollout_poses.len / block_floats;
        assertf(out_labels.len == rollout_count * frame_count, @src(), "{d} labels for {d} rollouts of {d}", .{
            out_labels.len,
            rollout_count,
            frame_count,
        });
        assertf(out_steps.len == out_labels.len, @src(), "{d} distances for {d} labels", .{
            out_steps.len,
            out_labels.len,
        });
        const scratch: []f32 = try gpa.alloc(f32, view.axis_count);
        defer gpa.free(scratch);
        for (0..frame_count) |frame| {
            for (0..rollout_count) |rollout| {
                const pose: []const f32 = rollout_poses[frame * block_floats + rollout * pose_width ..][0..pose_width];
                const nearest: Nearest = view.nearestTake(pose, scratch);
                const at: usize = rollout * frame_count + frame;
                out_labels[at] = view.take_labels[nearest.take_frame];
                out_steps[at] = nearest.steps;
            }
        }
    }

    /// WHERE THE TAKES PASS CLOSE: for every pair of labels, the least distance between a take frame of the one and
    /// a take frame of the other, in steps, into `out_steps` (`label_count` x `label_count`, the diagonal 0): two
    /// clips the flow can branch between pass within a few steps of each other.
    pub fn closestApproaches(
        view: TakeProjection,
        label_count: usize,
        out_steps: []f32,
    ) void {
        assertf(out_steps.len == label_count * label_count, @src(), "{d} entries for {d} labels", .{
            out_steps.len,
            label_count,
        });
        const axis_count: usize = view.axis_count;
        const take_count: usize = view.take_labels.len;
        const step: f32 = view.mean_step;
        @memset(out_steps, inf(f32));
        for (0..label_count) |label| {
            out_steps[label * label_count + label] = 0;
        }
        for (0..take_count) |first| {
            const first_label: usize = view.take_labels[first];
            const first_point: []const f32 = view.projected_takes[first * axis_count ..][0..axis_count];
            for (first + 1..take_count) |second| {
                const second_label: usize = view.take_labels[second];
                if (second_label == first_label) {
                    continue;
                }
                const second_point: []const f32 = view.projected_takes[second * axis_count ..][0..axis_count];
                const distance: f32 = @sqrt(squaredDistance(first_point, second_point)) / step;
                const forward_at: usize = first_label * label_count + second_label;
                const backward_at: usize = second_label * label_count + first_label;
                out_steps[forward_at] = @min(out_steps[forward_at], distance);
                out_steps[backward_at] = @min(out_steps[backward_at], distance);
            }
        }
    }
};

/// THE POSE AUTOENCODER over kernel module `M` (this file's head, "THE POSE AND ITS LATENT"): its two networks and
/// their passes over a batch, its optimiser, the normalised frames table, every number's spread and weight resident in
/// the activations, the batch's table and frames, every frame's latent, the latent's statistics for decoding, and the
/// room the flow's samples are decoded into. Reserved in the layout `init` is handed; every offset's memory is the
/// pipe's own. Of the kind its settings say (`AutoencoderKind`): the reference's, trained; or the weighted principal
/// axes, its two networks one plain layer each, solved when it is uploaded - every pass the same, the training's
/// regions reserved and never used.
pub fn PoseAutoencoder(comptime M: type) type {
    return struct {
        const Self = @This();
        pub const Network = kit_mlp.KitNetwork(M);
        pub const Pipe = compute_host.Compute(M);

        comptime {
            if (@sizeOf(TimescaledWindow) != M.timescale_window_floats * @sizeOf(f32)) {
                @compileError("the kernels' window at another speed and the host's are of different widths");
            }
        }

        settings: AutoencoderSettings,
        pose_width: u32,
        frame_count: u32,
        encoder: Network,
        decoder: Network,
        /// The networks' passes over a batch, `AutoencoderSettings.passRows` rows each: the encoder's a fit (its
        /// inputs are data, wanting no gradient), the decoder's forward and back (the latents' losses meet its
        /// gradient at its inputs). The same passes encode every frame and decode the flow's samples, a batch's rows
        /// at a time.
        encoder_pass: Network.Application,
        decoder_pass: Network.Application,
        /// AdamW over both networks: the encoder's parameters, then the decoder's.
        optimizer: kit_mlp.KitAdamW,
        /// In acts: every frame's normalised pose, frame after frame; every number's spread, its weight, and a zero
        /// for each (the pose's offsets in `column_affine`); every number's reading at another speed and, for a
        /// velocity, its offset over its scale (`writeTimescaleReadings`); the batch's pairs - windows of one frame
        /// after the first (`TimescaledWindow`) - and their frames at their speeds, the pairs' first frames, then
        /// their second (`timescale_rows`).
        frames_at: u32,
        spreads_at: u32,
        weights_at: u32,
        zero_offsets_at: u32,
        readings_at: u32,
        velocity_offsets_at: u32,
        pairs_at: u32,
        inputs_at: u32,
        /// In acts: every frame's latent as the encoder writes it (`encodeFrames`); the latent's scales and offsets
        /// (`uploadLatentStatistics`), what a normalised latent is decoded through, and the two that normalise one -
        /// one over each scale, and minus each offset over its scale (`recordTimescaledLatents`).
        latents_at: u32,
        latent_scales_at: u32,
        latent_offsets_at: u32,
        normalising_scales_at: u32,
        normalising_offsets_at: u32,
        /// In acts: the decoder's inputs when it decodes normalised latents (`decodeRows`), and the room for
        /// `decoded_rows` poses it decodes.
        decode_inputs_at: u32,
        decoded_rows: u32,
        decoded_at: u32,
        /// In dacts: the gradient at the decoder's outputs; each (pair, number)'s share of the loss, the frames' then
        /// the latents' - what the loss for the log is summed from.
        reconstruction_gradient_at: u32,
        terms_at: u32,
        /// In params: the last batch's loss, for the log, and the statistic's room.
        loss_at: u32,
        loss_partials: kit_mlp.StatisticPartials,
        /// Updates taken so far.
        updates: u32 = 0,
        /// A weighted PCA's share of the weighted variance its axes keep (`PrincipalAxes.keptShare`), set by
        /// `upload`; 0 for a trained autoencoder.
        pca_variance_kept: f32 = 0,
        /// The spring a pushed window's push eases away by, a frame's share of it (`FunnelSettings.frameRate`, the
        /// kernels' `timescale_push_rate`): set by a trainer whose batches are pushed (`Funnel`); 0 where none is.
        push_rate: f32 = 0,

        /// The autoencoder's regions for `frame_count` frames of `pose_width` numbers, shaped and trained as
        /// `settings` says, with room to decode `decoded_rows` latents - reserved in `layout`. Memory: the networks'
        /// layer lists and the passes' region lists in `arena`.
        pub fn init(
            arena: Allocator,
            layout: *kit_mlp.KitLayout,
            frame_count: u32,
            pose_width: u32,
            settings: AutoencoderSettings,
            decoded_rows: u32,
        ) !Self {
            const latent_width: u32 = settings.latent_width;
            // The reference's one hidden layer each way; a weighted PCA's networks are their linear layer alone.
            const trained_hidden_widths = [1]u32{settings.hidden_width};
            const hidden_widths: []const u32 = switch (settings.kind) {
                .trained => &trained_hidden_widths,
                .weighted_pca => &.{},
            };
            const encoder: Network = try .initDense(arena, layout, pose_width, hidden_widths, latent_width, .elu);
            const decoder: Network = try .initDense(arena, layout, latent_width, hidden_widths, pose_width, .elu);
            const params_start: u32 = encoder.paramsStart();
            const params_count: u32 = decoder.paramsEnd() - params_start;
            const optimizer: kit_mlp.KitAdamW = .reserve(layout, params_start, params_count);
            const rows: u32 = settings.passRows();
            const encoder_pass: Network.Application = try encoder.fitApplication(arena, layout, rows);
            const decoder_pass: Network.Application = try decoder.application(arena, layout, rows);
            const frames_at: u32 = layout.reserveActs(frame_count * pose_width);
            const spreads_at: u32 = layout.reserveActs(pose_width);
            const weights_at: u32 = layout.reserveActs(pose_width);
            const zero_offsets_at: u32 = layout.reserveActs(pose_width);
            const readings_at: u32 = layout.reserveActs(pose_width);
            const velocity_offsets_at: u32 = layout.reserveActs(pose_width);
            const window_floats: u32 = @sizeOf(TimescaledWindow) / @sizeOf(f32);
            const pairs_at: u32 = layout.reserveActs(settings.batch_pairs * window_floats);
            const inputs_at: u32 = layout.reserveActs(rows * pose_width);
            const latents_at: u32 = layout.reserveActs(frame_count * latent_width);
            const latent_scales_at: u32 = layout.reserveActs(latent_width);
            const latent_offsets_at: u32 = layout.reserveActs(latent_width);
            const normalising_scales_at: u32 = layout.reserveActs(latent_width);
            const normalising_offsets_at: u32 = layout.reserveActs(latent_width);
            const decode_inputs_at: u32 = layout.reserveActs(rows * latent_width);
            const decoded_at: u32 = layout.reserveActs(decoded_rows * pose_width);
            const reconstruction_gradient_at: u32 = layout.reserveDacts(rows * pose_width);
            const terms_at: u32 = layout.reserveDacts(settings.batch_pairs * (pose_width + latent_width));
            const loss_at: u32 = layout.reserveParams(1);
            // Room for a thousand chunks' sums, as the flow's loss has.
            const partial_floats: u32 = 1024;
            const partials_at: u32 = layout.reserveParams(partial_floats);
            const autoencoder: Self = .{
                .settings = settings,
                .pose_width = pose_width,
                .frame_count = frame_count,
                .encoder = encoder,
                .decoder = decoder,
                .encoder_pass = encoder_pass,
                .decoder_pass = decoder_pass,
                .optimizer = optimizer,
                .frames_at = frames_at,
                .spreads_at = spreads_at,
                .weights_at = weights_at,
                .zero_offsets_at = zero_offsets_at,
                .readings_at = readings_at,
                .velocity_offsets_at = velocity_offsets_at,
                .pairs_at = pairs_at,
                .inputs_at = inputs_at,
                .latents_at = latents_at,
                .latent_scales_at = latent_scales_at,
                .latent_offsets_at = latent_offsets_at,
                .normalising_scales_at = normalising_scales_at,
                .normalising_offsets_at = normalising_offsets_at,
                .decode_inputs_at = decode_inputs_at,
                .decoded_rows = decoded_rows,
                .decoded_at = decoded_at,
                .reconstruction_gradient_at = reconstruction_gradient_at,
                .terms_at = terms_at,
                .loss_at = loss_at,
                .loss_partials = .{ .at = partials_at, .floats = partial_floats },
            };
            return autoencoder;
        }

        /// THE START, onto `pipe`: a trained autoencoder's first weights drawn from the settings' seed as PyTorch draws
        /// them (`kit_mlp.KitNetwork.writePytorchParams`), a weighted PCA's solved from the frames
        /// (`PrincipalAxes.ofFrames`, `writeParams`; the share it keeps in `pca_variance_kept`); the optimiser's
        /// moments zero, AMSGrad's largest among them; every frame of `normalised_frames` (the examples' table) and
        /// the pose's numbers - their statistics (`statistics`) and weights (`weights`,
        /// `character_flow.writePoseWeights`, `uploadPoseStatistics`) - into the activations. The update count starts
        /// again. Scratch from `gpa`, freed before the return.
        pub fn upload(
            autoencoder: *Self,
            gpa: Allocator,
            pipe: *Pipe,
            normalised_frames: []const f32,
            statistics: character_flow.PoseStatistics,
            weights: []const f32,
        ) !void {
            const pose_width: usize = autoencoder.pose_width;
            const frame_floats: usize = @as(usize, autoencoder.frame_count) * pose_width;
            assertf(normalised_frames.len == frame_floats, @src(), "{d} numbers for {d} frames of {d}", .{
                normalised_frames.len,
                autoencoder.frame_count,
                pose_width,
            });
            const spreads: []const f32 = statistics.spreads;
            assertf(spreads.len == pose_width and weights.len == pose_width, @src(), "{d} spreads, {d} weights", .{
                spreads.len,
                weights.len,
            });
            const params_start: u32 = autoencoder.encoder.paramsStart();
            const params_end: u32 = autoencoder.decoder.paramsEnd();
            const host_params: []f32 = try gpa.alloc(f32, params_end);
            defer gpa.free(host_params);
            switch (autoencoder.settings.kind) {
                .trained => {
                    var generator: Random.DefaultPrng = .init(autoencoder.settings.seed);
                    const random: Random = generator.random();
                    autoencoder.encoder.writePytorchParams(random, host_params);
                    autoencoder.decoder.writePytorchParams(random, host_params);
                    autoencoder.pca_variance_kept = 0;
                },
                .weighted_pca => {
                    const axis_count: usize = autoencoder.settings.latent_width;
                    var principal_axes: PrincipalAxes =
                        try .ofFrames(gpa, normalised_frames, pose_width, weights, spreads, axis_count);
                    defer principal_axes.deinit(gpa);
                    const encoder_layer: kit_mlp.KitLayer = autoencoder.encoder.layers[0];
                    const decoder_layer: kit_mlp.KitLayer = autoencoder.decoder.layers[0];
                    principal_axes.writeParams(encoder_layer, decoder_layer, weights, spreads, host_params);
                    autoencoder.pca_variance_kept = @floatCast(principal_axes.keptShare());
                },
            }
            const own_params: []f32 = host_params[params_start..params_end];
            pipe.uploadAt(.params, params_start, own_params);
            @memset(own_params, 0);
            pipe.uploadAt(.adam_m, params_start, own_params);
            pipe.uploadAt(.adam_v, params_start, own_params);
            pipe.uploadAt(.acts, autoencoder.optimizer.largest_second_moments_at, own_params);
            pipe.uploadAt(.acts, autoencoder.frames_at, normalised_frames);
            try autoencoder.uploadPoseStatistics(gpa, pipe, statistics, weights);
            autoencoder.updates = 0;
        }

        /// THE POSE's NUMBERS BESIDE THE WEIGHTS, onto `pipe`: every number's spread (the pose statistics' - what a
        /// decoded pose is multiplied by), its weight (`weights`, `character_flow.writePoseWeights` - what the losses
        /// weigh it by), a row of zero offsets (the spreads' column affine adds nothing), and how the data at another
        /// speed reads it (`writeTimescaleReadings`). `upload` writes them with the start; an autoencoder with no
        /// frames to learn from, given its weights from a file (`uploadWeights`) to encode and decode alone, needs
        /// them and nothing else. Scratch from `gpa`, freed before the return.
        pub fn uploadPoseStatistics(
            autoencoder: Self,
            gpa: Allocator,
            pipe: *Pipe,
            statistics: character_flow.PoseStatistics,
            weights: []const f32,
        ) !void {
            const pose_width: usize = autoencoder.pose_width;
            const spreads: []const f32 = statistics.spreads;
            assertf(spreads.len == pose_width and weights.len == pose_width, @src(), "{d} spreads, {d} weights", .{
                spreads.len,
                weights.len,
            });
            const zero_offsets: []f32 = try gpa.alloc(f32, pose_width);
            defer gpa.free(zero_offsets);
            @memset(zero_offsets, 0);
            const readings: []f32 = try gpa.alloc(f32, pose_width);
            defer gpa.free(readings);
            const velocity_offsets: []f32 = try gpa.alloc(f32, pose_width);
            defer gpa.free(velocity_offsets);
            writeTimescaleReadings(statistics, readings, velocity_offsets);
            pipe.uploadAt(.acts, autoencoder.spreads_at, spreads);
            pipe.uploadAt(.acts, autoencoder.weights_at, weights);
            pipe.uploadAt(.acts, autoencoder.zero_offsets_at, zero_offsets);
            pipe.uploadAt(.acts, autoencoder.readings_at, readings);
            pipe.uploadAt(.acts, autoencoder.velocity_offsets_at, velocity_offsets);
        }

        /// THE POSE's NUMBERS AS THE DATA AT ANOTHER SPEED READS THEM (`timescale_rows`): each number's reading, the
        /// kernels' `TimescaleColumn` for its kind - a velocity made as fast as the motion, the simulation bone's
        /// velocity and turn so too but never pushed (`travel`: where the body goes is the motion's own, and how his
        /// toes go over the floor), a contact the nearer frame's, every other number read between the frames - as a
        /// float of its value, into `out_readings`; and each velocity's offset over its scale (`statistics`'), what a
        /// normalised velocity moves by when its velocity is multiplied - 0 for every other number - into
        /// `out_velocity_offsets`.
        pub fn writeTimescaleReadings(
            statistics: character_flow.PoseStatistics,
            out_readings: []f32,
            out_velocity_offsets: []f32,
        ) void {
            const layout: character_flow.PoseLayout = statistics.layout;
            const width: usize = layout.width();
            assertf(out_readings.len == width and out_velocity_offsets.len == width, @src(), "{d}, {d} for {d}", .{
                out_readings.len,
                out_velocity_offsets.len,
                width,
            });
            for (std.enums.values(character_flow.PoseKind)) |kind| {
                const reading: M.TimescaleColumn = switch (kind) {
                    .root_velocity, .root_angular_velocity, .toe_velocities => .travel,
                    .hips_velocity, .angular_velocities => .velocity,
                    .hips_position, .rotations, .toe_places, .hand_places => .interpolated,
                    .contacts => .nearest,
                };
                const is_velocity: bool = reading == .velocity or reading == .travel;
                const range: character_flow.PoseRange = layout.rangeOf(kind);
                for (range.first..range.first + range.count) |number| {
                    out_readings[number] = _f32(@backingInt(reading));
                    const offset_share: f32 = statistics.offsets[number] / statistics.scales[number];
                    out_velocity_offsets[number] = if (is_velocity) offset_share else 0;
                }
            }
        }

        /// A BATCH's FRAMES AT THEIR SPEEDS, recorded onto `pipe` in the caller's recording (`timescale_rows`): of the
        /// `window_count` windows at acts `windows_at` (`TimescaledWindow`) - their rows frame by frame, every
        /// window's first frame, then every window's frame 1, and so on - the `row_count` rows from `first_row`, read
        /// from the frames' table with every number's reading (`uploadPoseStatistics`), packed into the encoder's
        /// inputs (`inputs_at`): at most a pass's rows. A pushed window's frames carry its push, eased away at
        /// `push_rate` (`Funnel`).
        pub fn recordTimescaledRows(
            autoencoder: Self,
            pipe: *Pipe,
            windows_at: u32,
            window_count: u32,
            first_row: u32,
            row_count: u32,
        ) void {
            assertf(row_count <= autoencoder.encoder_pass.row_count, @src(), "{d} rows for a pass of {d}", .{
                row_count,
                autoencoder.encoder_pass.row_count,
            });
            const pose_width: u32 = autoencoder.pose_width;
            pipe.params = .{
                .rows = row_count,
                .in_dim = pose_width,
                .x_off = autoencoder.frames_at,
                .t_off = windows_at,
                .u_off = autoencoder.readings_at,
                .l_off = autoencoder.velocity_offsets_at,
                .y_off = autoencoder.inputs_at,
                .timescale_pairs = window_count,
                .timescale_first_row = first_row,
                .timescale_push_rate = autoencoder.push_rate,
            };
            pipe.run("timescale_rows", row_count * pose_width);
        }

        /// ONE UPDATE (train.py:729-751), on `pipe`. `batch_pairs` are the batch's pairs of frames at their speeds -
        /// windows of one frame after the first, `AutoencoderSettings.batch_pairs` of them, drawn by the caller
        /// (`ExampleWindows.drawTimescaled`) and uploaded as they are. Then, in one recording: the frames at their
        /// speeds (`timescale_rows`: the pairs' first frames, then their second), encoded and decoded; the frames'
        /// losses' gradient at the decoder's outputs (`autoencoder_reconstruction_gradient`) and back through the
        /// decoder; the latents' losses' gradient added at the latents (`autoencoder_latent_gradient`) and back
        /// through the encoder; AdamW's step at the update's rate (`AutoencoderSettings.rateAt`). Pairs at the data's
        /// speed are the reference's batch, frame for frame.
        pub fn trainStep(
            autoencoder: *Self,
            pipe: *Pipe,
            batch_pairs: []const TimescaledWindow,
        ) void {
            const settings: AutoencoderSettings = autoencoder.settings;
            const is_trained: bool = settings.kind == .trained;
            assertf(is_trained, @src(), "a weighted PCA's weights are solved (`upload`), not trained", .{});
            const pairs: u32 = settings.batch_pairs;
            const rows: u32 = settings.passRows();
            assertf(batch_pairs.len == pairs, @src(), "{d} pairs for a batch of {d}", .{ batch_pairs.len, pairs });
            pipe.uploadAt(.acts, autoencoder.pairs_at, TimescaledWindow.floatsOf(batch_pairs));
            autoencoder.updates += 1;
            const update: u32 = autoencoder.updates;
            const pose_width: u32 = autoencoder.pose_width;
            const latent_width: u32 = settings.latent_width;
            const latents_at: u32 = autoencoder.encoder_pass.outputsOffset();
            const decoded_at: u32 = autoencoder.decoder_pass.outputsOffset();
            const latent_gradient_at: u32 = autoencoder.decoder_pass.inputsGradientOffset();
            pipe.beginRecording();
            // The batch's frames at their speeds: the pairs' first frames, then their second.
            autoencoder.recordTimescaledRows(pipe, autoencoder.pairs_at, pairs, 0, rows);
            autoencoder.encoder_pass.forward(pipe, autoencoder.inputs_at, 0);
            autoencoder.decoder_pass.forward(pipe, latents_at, 0);
            // The frames' losses, back through the decoder.
            pipe.params = .{
                .rows = pairs,
                .in_dim = pose_width,
                .x_off = autoencoder.inputs_at,
                .z_off = decoded_at,
                .l_off = autoencoder.spreads_at,
                .u_off = autoencoder.weights_at,
                .dx_off = autoencoder.reconstruction_gradient_at,
                .dy_off = autoencoder.terms_at,
                .autoencoder_value_weight = settings.frame_weight,
                .autoencoder_change_weight = settings.frame_change_weight,
            };
            pipe.run("autoencoder_reconstruction_gradient", pairs * pose_width);
            const reconstruction_gradient_at: u32 = autoencoder.reconstruction_gradient_at;
            autoencoder.decoder_pass.backward(pipe, rows, latents_at, 0, reconstruction_gradient_at, .overwrite);
            // The latents' losses added at the latents, then back through the encoder.
            pipe.params = .{
                .rows = pairs,
                .in_dim = latent_width,
                .x_off = latents_at,
                .dx_off = latent_gradient_at,
                .dy_off = autoencoder.terms_at + pairs * pose_width,
                .autoencoder_value_weight = settings.latent_weight,
                .autoencoder_change_weight = settings.latent_change_weight,
            };
            pipe.run("autoencoder_latent_gradient", pairs * latent_width);
            autoencoder.encoder_pass.backward(pipe, rows, autoencoder.inputs_at, 0, latent_gradient_at, .overwrite);
            const adam_settings: kit_mlp.KitAdamW.Settings = .{
                .learning_rate = settings.rateAt(update),
                .weight_decay = settings.weight_decay,
            };
            autoencoder.optimizer.step(M, pipe, adam_settings, update);
            pipe.submitRecording();
        }

        /// THE LAST UPDATE's LOSS, for the log: the shares its two loss kernels left, summed (`stat_sum`) into its
        /// slot (`loss_at`) - recorded after a `trainStep`, read with `readLoss`.
        pub fn recordLoss(autoencoder: Self, pipe: *Pipe) void {
            const pairs: u32 = autoencoder.settings.batch_pairs;
            const term_count: u32 = pairs * (autoencoder.pose_width + autoencoder.settings.latent_width);
            const inputs: M.Params = .{
                .rows = term_count,
                .x_off = autoencoder.terms_at,
                .stat_off = autoencoder.loss_at,
            };
            kit_mlp.runStatistic(M, pipe, "stat_sum", inputs, autoencoder.loss_partials);
        }

        /// The loss `recordLoss` left, read back and waited for: the reference's loss, its four terms' sum. Memory:
        /// the twin's snapshot with `gpa`, freed before the return.
        pub fn readLoss(autoencoder: Self, gpa: Allocator, pipe: *Pipe) !f32 {
            var loss: [1]f32 = undefined;
            var request: Pipe.RangeRequest(.params) = try pipe.requestRange(gpa, .params, autoencoder.loss_at, 1);
            request.wait(&loss);
            return loss[0];
        }

        /// THE TRAINED WEIGHTS of both networks, read back into `out_host_params` - a params array reaching past the
        /// decoder's last - at the networks' own places, so their host passes read them (`KitNetwork.forwardHost`).
        /// Memory: the twin's snapshot with `gpa`, freed before the return.
        pub fn readWeights(
            autoencoder: Self,
            gpa: Allocator,
            pipe: *Pipe,
            out_host_params: []f32,
        ) !void {
            const params_start: u32 = autoencoder.encoder.paramsStart();
            const params_end: u32 = autoencoder.decoder.paramsEnd();
            assertf(out_host_params.len >= params_end, @src(), "{d} params, the decoder's end at {d}", .{
                out_host_params.len,
                params_end,
            });
            const count: u32 = params_end - params_start;
            const own_params: []f32 = out_host_params[params_start..params_end];
            var request: Pipe.RangeRequest(.params) = try pipe.requestRange(gpa, .params, params_start, count);
            request.wait(own_params);
        }

        /// How many weights both networks hold, the encoder's then the decoder's: what `readWeights` reads back
        /// between the encoder's start and the decoder's end, and what `uploadWeights` takes.
        pub fn weightCount(autoencoder: Self) u32 {
            return autoencoder.decoder.paramsEnd() - autoencoder.encoder.paramsStart();
        }

        /// WHAT THE WEIGHTS ARE LAID OUT FOR, as a file keeps it beside them (`kit_mlp.NetworkFile`): the
        /// autoencoder's kind, the pose's width, the hidden layer's - none for a weighted PCA, whose networks are
        /// their plain layer - and the latent's. Weights of another shape are another autoencoder's.
        pub fn weightShape(autoencoder: Self) [4]u32 {
            const settings: AutoencoderSettings = autoencoder.settings;
            const hidden_width: u32 = switch (settings.kind) {
                .trained => settings.hidden_width,
                .weighted_pca => 0,
            };
            const kind: u32 = @backingInt(settings.kind);
            return .{ kind, autoencoder.pose_width, hidden_width, settings.latent_width };
        }

        /// WEIGHTS FROM ELSEWHERE in place of the start's - another run's, read from its file: both networks',
        /// `weightCount` numbers, the encoder's then the decoder's, as `readWeights` lays them between the encoder's
        /// start and the decoder's end. After `upload`, which lays the tables and the optimiser's moments; the update
        /// count is left as it is.
        pub fn uploadWeights(autoencoder: Self, pipe: *Pipe, weights: []const f32) void {
            const count: u32 = autoencoder.weightCount();
            assertf(weights.len == count, @src(), "{d} weights for an autoencoder of {d}", .{ weights.len, count });
            pipe.uploadAt(.params, autoencoder.encoder.paramsStart(), weights);
        }

        /// EVERY FRAME ENCODED (train.py:811-812): the frames table through the encoder a batch's rows at a time, each
        /// chunk's latents copied into the latents' table (`latents_at`), the table read back into `out_latents`
        /// (`frame_count` x `latent_width`): what the flow learns, once normalised (`LatentStatistics`). Memory: the
        /// twin's snapshot with `gpa`, freed before the return.
        pub fn encodeFrames(
            autoencoder: Self,
            gpa: Allocator,
            pipe: *Pipe,
            out_latents: []f32,
        ) !void {
            const latent_width: u32 = autoencoder.settings.latent_width;
            const pose_width: u32 = autoencoder.pose_width;
            const frame_count: u32 = autoencoder.frame_count;
            assertf(out_latents.len == @as(usize, frame_count) * latent_width, @src(), "{d} numbers for {d}", .{
                out_latents.len,
                frame_count * latent_width,
            });
            const chunk_rows: u32 = autoencoder.encoder_pass.row_count;
            const encoded: kit_mlp.RowColumns = .packedRows(autoencoder.encoder_pass.outputsOffset(), latent_width);
            var first: u32 = 0;
            while (first < frame_count) : (first += chunk_rows) {
                const rows: u32 = @min(chunk_rows, frame_count - first);
                const inputs_at: u32 = autoencoder.frames_at + first * pose_width;
                const table_rows_at: u32 = autoencoder.latents_at + first * latent_width;
                const table_rows: kit_mlp.RowColumns = .packedRows(table_rows_at, latent_width);
                pipe.beginRecording();
                autoencoder.encoder_pass.forwardRows(pipe, rows, inputs_at, 0);
                kit_mlp.copyColumns(M, pipe, rows, latent_width, encoded, table_rows);
                pipe.submitRecording();
            }
            const latent_floats: u32 = frame_count * latent_width;
            const latents_at: u32 = autoencoder.latents_at;
            var request: Pipe.RangeRequest(.acts) = try pipe.requestRange(gpa, .acts, latents_at, latent_floats);
            request.wait(out_latents);
        }

        /// POSES FROM ELSEWHERE ENCODED: `normalised_poses` - rows of the pose's width, normalised as the frames
        /// table's are (`character_flow.PoseStatistics.normalise`), poses the takes need not hold, such as a simulated
        /// body's read back through the copy - laid in the decoded room (`decoded_at`, free between decodes), through
        /// the encoder in one pass, and the latents it writes read back into `out_latents` (rows x `latent_width`):
        /// what the flow starts from, once normalised (`LatentStatistics.normaliseLatents`). The encoder is the one
        /// `encodeFrames` runs, so a frame of the takes given here comes back as its row of the latents' table. As many
        /// rows as one pass holds and the decoded room has, at most. Memory: the twin's snapshot with `gpa`, freed
        /// before the return.
        pub fn encodePoses(
            autoencoder: Self,
            gpa: Allocator,
            pipe: *Pipe,
            normalised_poses: []const f32,
            out_latents: []f32,
        ) !void {
            const latent_width: u32 = autoencoder.settings.latent_width;
            const pose_width: u32 = autoencoder.pose_width;
            const row_count: u32 = @intCast(normalised_poses.len / pose_width);
            const rows_fit: bool = row_count >= 1 and normalised_poses.len == @as(usize, row_count) * pose_width and
                row_count <= autoencoder.encoder_pass.row_count and row_count <= autoencoder.decoded_rows;
            assertf(rows_fit, @src(), "{d} numbers of poses of {d}, one pass holding {d} rows, the room {d}", .{
                normalised_poses.len,
                pose_width,
                autoencoder.encoder_pass.row_count,
                autoencoder.decoded_rows,
            });
            assertf(out_latents.len == @as(usize, row_count) * latent_width, @src(), "{d} numbers for {d} latents", .{
                out_latents.len,
                row_count,
            });
            pipe.uploadAt(.acts, autoencoder.decoded_at, normalised_poses);
            pipe.beginRecording();
            autoencoder.encoder_pass.forwardRows(pipe, row_count, autoencoder.decoded_at, 0);
            pipe.submitRecording();
            const encoded_at: u32 = autoencoder.encoder_pass.outputsOffset();
            const latent_floats: u32 = row_count * latent_width;
            var request: Pipe.RangeRequest(.acts) = try pipe.requestRange(gpa, .acts, encoded_at, latent_floats);
            request.wait(out_latents);
        }

        /// THE LATENT's STATISTICS onto `pipe`: every number's scale, then its offset, for decoding (`decodeRows`); and
        /// one over each scale, then minus each offset over its scale, for the latents of the data at another speed,
        /// normalised as they are encoded (`recordTimescaledLatents`). Scratch from `gpa`, freed before the return.
        pub fn uploadLatentStatistics(
            autoencoder: Self,
            gpa: Allocator,
            pipe: *Pipe,
            latent_statistics: LatentStatistics,
        ) !void {
            const latent_width: usize = autoencoder.settings.latent_width;
            assertf(latent_statistics.width == latent_width, @src(), "statistics of {d}", .{latent_statistics.width});
            pipe.uploadAt(.acts, autoencoder.latent_scales_at, latent_statistics.scales);
            pipe.uploadAt(.acts, autoencoder.latent_offsets_at, latent_statistics.offsets);
            const normalising_scales: []f32 = try gpa.alloc(f32, latent_width);
            defer gpa.free(normalising_scales);
            const normalising_offsets: []f32 = try gpa.alloc(f32, latent_width);
            defer gpa.free(normalising_offsets);
            const scales: []const f32 = latent_statistics.scales;
            const offsets: []const f32 = latent_statistics.offsets;
            for (normalising_scales, normalising_offsets, scales, offsets) |*over_scale, *moved, scale, offset| {
                over_scale.* = 1 / scale;
                moved.* = -offset / scale;
            }
            pipe.uploadAt(.acts, autoencoder.normalising_scales_at, normalising_scales);
            pipe.uploadAt(.acts, autoencoder.normalising_offsets_at, normalising_offsets);
        }

        /// A BATCH's FRAMES AT THEIR SPEEDS, ENCODED AND NORMALISED, recorded onto `pipe` in the caller's recording:
        /// the rows of the `window_count` windows at acts `windows_at`, each a first frame and `chunk_frames` after it
        /// (`recordTimescaledRows` - frame by frame, every window's first frame, then every window's frame 1, and so
        /// on), a pass's rows at a time, through the encoder, each pass's latents normalised as the latents' table is
        /// (`column_affine` with `uploadLatentStatistics`' two: z / scale - offset / scale) into rows of the latent's
        /// width packed from acts `out_latents_at`. What a flow over the latent learns from at another speed
        /// (`KinematicFlow.trainStepTimescaled`): the poses of a motion played faster or slower - its velocities with
        /// it - encoded afresh each batch, where the latents' table holds the data's speed alone. A window at the
        /// data's speed comes out as its rows of the normalised table, to rounding.
        pub fn recordTimescaledLatents(
            autoencoder: Self,
            pipe: *Pipe,
            windows_at: u32,
            window_count: u32,
            chunk_frames: u32,
            out_latents_at: u32,
        ) void {
            const latent_width: u32 = autoencoder.settings.latent_width;
            const pass_rows: u32 = autoencoder.encoder_pass.row_count;
            const batch_rows: u32 = (chunk_frames + 1) * window_count;
            const encoded_at: u32 = autoencoder.encoder_pass.outputsOffset();
            var first_row: u32 = 0;
            while (first_row < batch_rows) : (first_row += pass_rows) {
                const rows: u32 = @min(pass_rows, batch_rows - first_row);
                autoencoder.recordTimescaledRows(pipe, windows_at, window_count, first_row, rows);
                autoencoder.encoder_pass.forwardRows(pipe, rows, autoencoder.inputs_at, 0);
                pipe.params = .{
                    .rows = rows,
                    .in_dim = latent_width,
                    .x_off = encoded_at,
                    .u_off = autoencoder.normalising_scales_at,
                    .l_off = autoencoder.normalising_offsets_at,
                    .y_off = out_latents_at + first_row * latent_width,
                };
                pipe.run("column_affine", rows * latent_width);
            }
        }

        /// NORMALISED LATENTS DECODED INTO POSES ON THE DEVICE (controller.py:1012): `row_count` rows of the latent's
        /// width at acts `normalised_latents_at` - a flow's samples - un-normalised by the latent's statistics, z x
        /// Zscale + Zoffset (`column_affine`, `uploadLatentStatistics`), through the decoder, and times the pose's
        /// spreads: normalised poses, a batch's rows at a time into the decoded room, read back once into `out_poses`
        /// (`row_count` x `pose_width`). Memory: the twin's snapshot with `gpa`, freed before the return.
        pub fn decodeRows(
            autoencoder: Self,
            gpa: Allocator,
            pipe: *Pipe,
            normalised_latents_at: u32,
            row_count: u32,
            out_poses: []f32,
        ) !void {
            const latent_width: u32 = autoencoder.settings.latent_width;
            const pose_width: u32 = autoencoder.pose_width;
            assertf(row_count <= autoencoder.decoded_rows, @src(), "{d} rows to decode in room for {d}", .{
                row_count,
                autoencoder.decoded_rows,
            });
            assertf(out_poses.len == @as(usize, row_count) * pose_width, @src(), "{d} numbers for {d} poses", .{
                out_poses.len,
                row_count,
            });
            const chunk_rows: u32 = autoencoder.decoder_pass.row_count;
            const network_outputs_at: u32 = autoencoder.decoder_pass.outputsOffset();
            var first: u32 = 0;
            while (first < row_count) : (first += chunk_rows) {
                const rows: u32 = @min(chunk_rows, row_count - first);
                pipe.beginRecording();
                pipe.params = .{
                    .rows = rows,
                    .in_dim = latent_width,
                    .x_off = normalised_latents_at + first * latent_width,
                    .u_off = autoencoder.latent_scales_at,
                    .l_off = autoencoder.latent_offsets_at,
                    .y_off = autoencoder.decode_inputs_at,
                };
                pipe.run("column_affine", rows * latent_width);
                autoencoder.decoder_pass.forwardRows(pipe, rows, autoencoder.decode_inputs_at, 0);
                pipe.params = .{
                    .rows = rows,
                    .in_dim = pose_width,
                    .x_off = network_outputs_at,
                    .u_off = autoencoder.spreads_at,
                    .l_off = autoencoder.zero_offsets_at,
                    .y_off = autoencoder.decoded_at + first * pose_width,
                };
                pipe.run("column_affine", rows * pose_width);
                pipe.submitRecording();
            }
            const pose_floats: u32 = row_count * pose_width;
            const decoded_at: u32 = autoencoder.decoded_at;
            var request: Pipe.RangeRequest(.acts) = try pipe.requestRange(gpa, .acts, decoded_at, pose_floats);
            request.wait(out_poses);
        }
    };
}

// ------------------------------------------------------------------------------------------------------------------
// THE FLOW
// ------------------------------------------------------------------------------------------------------------------

/// WHAT A FLOW's NETWORK ANSWERS (`KinematicFlowSettings.answers`; the chunk code's flow alone), as the kernels say it
/// (`zn_mlp.FlowAnswer`): the velocity, from the noise to the code - or the clean code itself, its error its own or
/// weighed as a velocity's.
pub const FlowAnswers = enum(u32) {
    velocity,
    clean,
    clean_sharp,

    /// The logit-normal that the times of `clean_sharp` are drawn from (Cohan and van de Panne, "Less Noise, More
    /// Motion", 2026): half of them under 0.31, nearer the noise than the code.
    const sharp_time_location: f32 = -0.8;
    const sharp_time_scale: f32 = 0.8;

    /// THE VELOCITY THAT AN ANSWER SAYS at `point` of the path at `time`, on the host (`zn_mlp.flow_sample_step`):
    /// itself; or, of a clean code, the way there over the time that is left.
    pub fn velocityAt(
        answers: FlowAnswers,
        answer: f32,
        point: f32,
        time: f32,
    ) f32 {
        return switch (answers) {
            .velocity => answer,
            .clean, .clean_sharp => (answer - point) / (1 - time),
        };
    }
};

/// HOW THE KINEMATIC FLOW IS SHAPED AND TRAINED - the reference's numbers (train.py; the annex's D8), and its form:
///
///     the network     `SkipCatMLP` `depth` x `hidden_width`: 10 x 1,024 (`kit_mlp.KitSkipNetwork`)
///     the batch       1,024 rows a step, each a chunk of frames - the reference's 2,048 pairs, halved: a row of six
///                     frames costs about twice a pair's, so a step costs what the reference's did and teaches three
///                     times its frames
///     the steps       500,000 (`--niterations`), the rate 1e-3 decaying linearly to zero over them - a run with a
///                     budget in hours fixes the count from its first steps' time instead (geno_trainer)
///     the optimiser   AdamW with AMSGrad (`kit_mlp.KitAdamW`), its weight decay 0.01 - PyTorch's default, as the
///                     reference leaves it; no gradient clip
///     sigma_max       0.5, the previous frame's noise in the spreads' units
///     Euler steps     4 (the reference's S)
///     the goal        beside the previous frame, the rise goal (`character_flow.RiseGoal`), dropped from a fifth of
///                     the batch's rows - one network that rises when asked and roams free when not
///     the guidance    `goal_guidance`, w: at each Euler step the velocity under the goal and the free one, from the
///                     same network, v = v_free + w (v_goal - v_free) (`zn_mlp.flow_goal_guidance`) - 1, the goal's
///                     velocity as trained and one pass a step; above 1, the goal asked for harder at two passes a
///                     step, the sample's rows and the same rows free side by side in one pass (`sampleRows`)
///     the shortcut    `shortcut_levels`, L - 0, the reference's flow. Above 0, a shortcut model (Frans, Hafner,
///                     Levine and Abbeel, "One Step Diffusion via Shortcut Models", 2025; the chunk code's flow alone):
///                     the network reads, after the time, the step it is asked to take, from the whole way down to
///                     2^-L, and a share of every batch (`shortcut_share`, the paper's quarter) teaches each step from
///                     two steps of half its size, taken by a slowly averaged copy of the network
///                     (`shortcut_target_follow`, the paper's average at 0.999). The rest of the batch is flow matching
///                     at the finest step. A sample may then take as few as one step (`euler_steps`, a power of two up
///                     to 2^L): the network says where the whole way lands, not the way's first direction. The paper's
///                     L is 7, steps down to 1/128
///     the mean flow   `mean_flow` - off, the reference's flow. On, a mean flow ("Improved Mean Flows", Geng, Lu, Wu,
///                     Shechtman, Kolter and He, 2025; the chunk code's flow alone, never with a shortcut): the network
///                     reads, after the time, the jump it is asked for and says the average velocity over it, learned
///                     through v = u - h u' (`zn_mlp.mean_flow_gradient`), u' the network's own derivative along its
///                     path (`kit_mlp.KitSkipNetwork.tangent`) - no averaged copy, no levels. `mean_flow_jump_share`
///                     of each batch (the papers' half) jumps; the rest is flow matching, a jump of none. The rows'
///                     times from the logit-normal at `mean_flow_time_location` and `mean_flow_time_scale` (the
///                     papers' (-0.4, 1), here +0.4 with the noise at time 0), each row's squared error weighted by
///                     1 / (itself + `mean_flow_loss_floor`), the 0.01 of iMF's code. A sample takes `euler_steps`
///                     jumps of equal length - one, the whole way
///     the gain        `goal_gain_column` - off, the guidance by two passes. On, a mean flow's alone, the guidance
///                     learned ("Improved Mean Flows"): the network reads a gain w after the jump, as 1 - 1/w, each
///                     training row's drawn from p(w) ~ w^-`goal_gain_power` on [1, `goal_gain_most`] (the papers' 1
///                     and 8), and is taught the guided field - its target the data's velocity plus (1 - 1/w) times
///                     its own goal velocity less its free one, at a gain of 1 (`zn_mlp.goal_gain_free_target`). A
///                     sample asks for `goal_guidance` (1 to the most) in one pass; a row whose goal is dropped keeps
///                     the free field taught, its target the data's velocity alone
///     the input       `goal_input_numbers` - 0, the reference's flow. Above 0, that many numbers more in every goal,
///                     after the state asked: what a player asks of the character (`character_input.numbersInto`), for
///                     a flow that a stick steers (`robot_imaginer`; the chunk code's flow alone). A row whose goal is
///                     dropped is asked nothing, so that `goal_guidance` pulls toward the stick as it does toward a
///                     rise
///     the answer      `answers` - the velocity, the reference's flow. Or the clean code itself (`FlowAnswers`): for a
///                     code as wide as the network, whose noise it could not carry through (the chunk code's flow
///                     alone, never with a shortcut or a mean flow)
///     the reading     `unit_inputs` - off: a code's number is read as large as it is. On, each at one size, for a
///                     code whose numbers are far from alike: one written by hand (`motion_code`), in metres
///
/// THE FORM, each the reference's at 1, 1 and off:
///
///     chunk_frames        the frames a sample makes from the one frame before, together (6: 0.1 s): fewer hand-overs
///                         for a rollout's errors to compound at, frames that err together rather than one against
///                         the next (the loss's delta term, `flow_chunk_delta_gradient`), a sample's Euler steps
///                         bought once for the chunk
///     projection_frames   K: the flow says each frame's projection, the frame before moved K times as far as the
///                         data moves, and a frame is a K-th of the way to it (`zn_mlp.flowProjection`, 3) - exact on
///                         the data; what the flow gets wrong, and a seam between chunks, enters a frame at a K-th and
///                         fades
///     path_scaling        the path's point given to the network at one size at every time (`zn_mlp.flowPathScale`)
pub const KinematicFlowSettings = struct {
    hidden_width: u32 = 1024,
    depth: u32 = 10,
    euler_steps: u32 = 4,
    batch_rows: u32 = 1024,
    training_steps: u32 = 500_000,
    learning_rate: f32 = 1.0e-3,
    weight_decay: f32 = 0.01,
    previous_pose_noise: f32 = 0.5,
    goal_drop_share: f32 = 0.2,
    chunk_frames: u32 = 6,
    projection_frames: u32 = 3,
    path_scaling: bool = true,
    seed: u32 = 1,
    goal_guidance: f32 = 1,
    shortcut_levels: u32 = 0,
    shortcut_share: f32 = 0.25,
    shortcut_target_follow: f32 = 0.001,
    mean_flow: bool = false,
    mean_flow_jump_share: f32 = 0.5,
    mean_flow_time_location: f32 = 0.4,
    mean_flow_time_scale: f32 = 1,
    mean_flow_loss_floor: f32 = 0.01,
    goal_gain_column: bool = false,
    goal_gain_most: f32 = 8,
    goal_gain_power: f32 = 1,
    goal_input_numbers: u32 = 0,
    answers: FlowAnswers = .velocity,
    unit_inputs: bool = false,

    /// The most numbers a goal may hold: the room a dropped goal's zeros, and the host's kept goal, are given.
    pub const most_goal_width: u32 = 32;

    /// The numbers of a goal in this flow's rows (`zn_mlp.flowGoalWidth`): the kinematic flow's
    /// (`character_flow.FlowGoal`), then the player's input's.
    pub fn goalWidth(settings: KinematicFlowSettings) u32 {
        const kinematic_width: u32 = character_flow.FlowGoal.width;
        const width: u32 = kinematic_width + settings.goal_input_numbers;
        assertf(width <= most_goal_width, @src(), "a goal of {d} numbers, {d} at most", .{ width, most_goal_width });
        return width;
    }

    /// The learning rate at update `update` (from 1): linear to zero over `training_steps` (`linearRate`).
    pub fn rateAt(settings: KinematicFlowSettings, update: u32) f32 {
        return linearRate(settings.learning_rate, settings.training_steps, update);
    }

    /// Whether the flow is a shortcut model (`shortcut_levels` above 0): a step column in its rows after the time.
    pub fn isShortcut(settings: KinematicFlowSettings) bool {
        return settings.shortcut_levels > 0;
    }

    /// Whether the network reads a column after the time: a shortcut's step (`isShortcut`), or a mean flow's jump
    /// (`mean_flow`).
    pub fn hasStepColumn(settings: KinematicFlowSettings) bool {
        return settings.isShortcut() or settings.mean_flow;
    }

    /// THE JUMP ROWS of a training batch of `batch_rows` (`zn_mlp.meanFlowRow`): the share's, rounded - the batch's
    /// first rows, which the tangent pass reads from the forward's start; none for a flow that is no mean flow.
    pub fn meanFlowJumpRows(settings: KinematicFlowSettings, batch_rows: u32) u32 {
        if (!settings.mean_flow) {
            return 0;
        }
        const share_rows: f32 = settings.mean_flow_jump_share * _f32(batch_rows);
        const rounded_rows: u32 = @round(share_rows);
        return rounded_rows;
    }

    /// The finest steps' count, 2^L: the paper's M, 128 at its L of 7 - the most steps a shortcut's sample takes.
    pub fn finestSteps(settings: KinematicFlowSettings) u32 {
        return @as(u32, 1) << @intCast(settings.shortcut_levels);
    }

    /// THE CONSISTENCY ROWS of a training batch of `batch_rows` (`zn_mlp.shortcut_rows`): the share's, rounded - the
    /// batch's last rows; none for a flow with no shortcut.
    pub fn shortcutRows(settings: KinematicFlowSettings, batch_rows: u32) u32 {
        if (!settings.isShortcut()) {
            return 0;
        }
        const share_rows: f32 = settings.shortcut_share * _f32(batch_rows);
        const rounded_rows: u32 = @round(share_rows);
        return rounded_rows;
    }

    /// THE STEP COLUMN a sampler of `euler_steps` writes, as the kernels write it (`zn_mlp.code_sample_begin`): a mean
    /// flow's jump, each step's share of the whole way; a shortcut's level over L - the steps a power of two, 2^level
    /// of them (`zn_mlp.shortcutStepColumn`).
    pub fn sampleStepColumn(settings: KinematicFlowSettings) f32 {
        if (settings.mean_flow) {
            return 1 / _f32(settings.euler_steps);
        }
        const level: u32 = log2Int(u32, settings.euler_steps);
        return _f32(level) / _f32(settings.shortcut_levels);
    }

    /// THE GUIDANCE A SAMPLE's TWO PASSES APPLY (`recordSampleVelocity`): `goal_guidance` - or 1, none, where the
    /// goal's gain is a column of the network's (`goal_gain_column`): its pass is guided already, in one pass.
    pub fn passGuidance(settings: KinematicFlowSettings) f32 {
        if (settings.goal_gain_column) {
            return 1;
        }
        return settings.goal_guidance;
    }

    /// Whether a sample's velocity is guided toward its goal by a second pass (`passGuidance` other than 1): two rows
    /// of the network's pass for each sample.
    pub fn isGuided(settings: KinematicFlowSettings) bool {
        return settings.passGuidance() != 1;
    }

    /// The rows of the network's pass that `rollouts` samples side by side take: one each, or two when guided - the
    /// sample's rows, then the same rows with their goals dropped (`recordSampleVelocity`).
    pub fn sampleRows(settings: KinematicFlowSettings, rollouts: u32) u32 {
        return if (settings.isGuided()) 2 * rollouts else rollouts;
    }
};

/// ONE EULER STEP's VELOCITY FOR `rows` SAMPLES, recorded on `pipe` into the network's outputs (rows of its output
/// width from `network.outputs_at`): the network's pass over the samples' input rows (`input_rows_at`, `input_width`
/// apart, each a sample's [points | condition | goal | time] as both flows lay them, the goal `goal_width` numbers from
/// `goal_column`) -
/// and, where `guidance` is not 1 (`KinematicFlowSettings.goal_guidance`), classifier-free guidance on the rise goal:
/// the rows copied after themselves, the copies' goals dropped - set to the zeros at acts `zero_goal_at`, which no
/// goal is - both halves through one pass of twice the rows, and the guided velocity written over the first half's
/// (`flow_goal_guidance`). The input rows' room and the network's passes hold twice the samples when guided
/// (`KinematicFlowSettings.sampleRows`).
fn recordSampleVelocity(
    comptime M: type,
    pipe: *compute_host.Compute(M),
    network: kit_mlp.KitSkipNetwork,
    rows: u32,
    input_rows_at: u32,
    input_width: u32,
    goal_column: u32,
    goal_width: u32,
    zero_goal_at: u32,
    guidance: f32,
) void {
    const input: kit_mlp.RowColumns = .packedRows(input_rows_at, input_width);
    const is_guided: bool = guidance != 1;
    if (!is_guided) {
        network.forward(M, pipe, rows, input);
        return;
    }
    const free_rows_at: u32 = input_rows_at + rows * input_width;
    const free_rows: kit_mlp.RowColumns = .packedRows(free_rows_at, input_width);
    kit_mlp.copyColumns(M, pipe, rows, input_width, input, free_rows);
    const zero_goal: kit_mlp.RowColumns = .{ .offset = zero_goal_at, .row_stride = 0 };
    const free_goals: kit_mlp.RowColumns = .{
        .offset = free_rows_at,
        .row_stride = input_width,
        .first_column = goal_column,
    };
    kit_mlp.copyColumns(M, pipe, rows, goal_width, zero_goal, free_goals);
    network.forward(M, pipe, 2 * rows, input);
    const output_width: u32 = network.shape.output_width;
    pipe.params = .{
        .rows = rows,
        .in_dim = output_width,
        .x_off = network.outputs_at,
        .flow_goal_guidance = guidance,
    };
    pipe.run("flow_goal_guidance", rows * output_width);
}

/// ONE EULER STEP's VELOCITY ON THE HOST for one sample's input row `input` (`recordSampleVelocity`, transcribed for
/// the host's samplers): the network's velocity on the weights in `host_params`, into `out_velocity` - and where
/// `guidance` is not 1, the velocity with the row's goal dropped (its `goal_width` numbers from `goal_column` zero for
/// the pass, then given back) into `free_velocity`, and the guided velocity v_free + w (v_goal - v_free) left in
/// `out_velocity`.
fn sampleVelocityHost(
    network: kit_mlp.KitSkipNetwork,
    host_params: []const f32,
    input: []f32,
    goal_column: usize,
    goal_width: usize,
    guidance: f32,
    network_scratch: kit_mlp.KitSkipNetwork.HostScratch,
    free_velocity: []f32,
    out_velocity: []f32,
) void {
    network.forwardHost(host_params, input, network_scratch, out_velocity);
    const is_guided: bool = guidance != 1;
    if (!is_guided) {
        return;
    }
    const goal: []f32 = input[goal_column..][0..goal_width];
    var goal_room: [KinematicFlowSettings.most_goal_width]f32 = undefined;
    const kept_goal: []f32 = goal_room[0..goal_width];
    @memcpy(kept_goal, goal);
    @memset(goal, 0);
    network.forwardHost(host_params, input, network_scratch, free_velocity);
    @memcpy(goal, kept_goal);
    for (out_velocity, free_velocity) |*velocity, free| {
        velocity.* = free + guidance * (velocity.* - free);
    }
}

/// THE GOALS OF ROLLOUTS SAMPLED SIDE BY SIDE (`KinematicFlow.sampleRollouts`, `character_flow.FlowGoal`): each
/// rollout's goal at its start, [rollout][goal] - its countdown to the rise in the cap's units and its mask
/// (`RiseGoal.ofSeconds`; none for a rollout left free), then the state it is asked to hold (`BodyState`, one-hot; all
/// zero, none) - how far a countdown runs in a frame, in the same units (`RiseGoal.countdownStep`), and the states
/// asked along the way (`state_changes`): from its frame on, a change's rollout is asked its state - the latest change
/// at or before a frame holds, the start's state before any. A free rollout's goal stays none whatever the step. Where
/// a player asks (`input_numbers`, `KinematicFlowSettings.goal_input_numbers`), a rollout's numbers go on with what
/// they ask, the same at every frame.
pub const RolloutGoals = struct {
    starts: []const f32,
    countdown_step: f32 = 0,
    state_changes: []const StateChange = &.{},
    input_numbers: usize = 0,

    const width: usize = character_flow.FlowGoal.width;

    /// A rollout asked another state from a frame on (`state_changes`): null, none - the free flow's.
    pub const StateChange = struct {
        rollout: u32,
        frame: u32,
        state: ?character_flow.BodyState,
    };

    /// How far every countdown has run at frame `frame` of the rollouts, the start's frame 0 - what the device is
    /// given for that frame (`flow_goal_elapsed`).
    pub fn elapsedAt(goals: RolloutGoals, frame: u32) f32 {
        return _f32(frame) * goals.countdown_step;
    }

    /// How many numbers a rollout's goal holds (`KinematicFlowSettings.goalWidth`).
    pub fn rowWidth(goals: RolloutGoals) usize {
        return width + goals.input_numbers;
    }

    /// Rollout `rollout`'s goal at frame `frame`, as the device writes it (`flow_sample_begin`), what a player asks
    /// apart: the countdown run on, never below zero, its mask, and the state asked at that frame - for the host's
    /// sampler (`KinematicFlow.sampleHost`).
    pub fn goalAt(goals: RolloutGoals, rollout: usize, frame: u32) [width]f32 {
        var goal: [width]f32 = goals.starts[rollout * goals.rowWidth() ..][0..width].*;
        const mask: f32 = goal[1];
        goal[0] = @max(goal[0] - goals.elapsedAt(frame), 0) * mask;
        goals.writeStateAt(rollout, frame, &goal);
        return goal;
    }

    /// EVERY ROLLOUT's GOAL AS THE DEVICE IS GIVEN IT for a chunk whose first frame is `frame`: its start's, with the
    /// state asked at that frame - the countdown the device runs on itself (`flow_goal_elapsed`). Into `out_goals`,
    /// [rollout][goal] as `starts` lies.
    pub fn startsAt(goals: RolloutGoals, frame: u32, out_goals: []f32) void {
        assertf(out_goals.len == goals.starts.len, @src(), "{d} numbers for goals of {d}", .{
            out_goals.len,
            goals.starts.len,
        });
        @memcpy(out_goals, goals.starts);
        const row_width: usize = goals.rowWidth();
        const rollout_count: usize = goals.starts.len / row_width;
        for (0..rollout_count) |rollout| {
            goals.writeStateAt(rollout, frame, out_goals[rollout * row_width ..][0..width]);
        }
    }

    /// The state asked of rollout `rollout` at frame `frame` written into its goal `goal`, where a change has asked
    /// one by then (`state_changes`); left as the start's where none has.
    fn writeStateAt(
        goals: RolloutGoals,
        rollout: usize,
        frame: u32,
        goal: *[width]f32,
    ) void {
        var has_change: bool = false;
        var latest_frame: u32 = 0;
        var latest_state: ?character_flow.BodyState = null;
        for (goals.state_changes) |change| {
            const is_its_change: bool = change.rollout == rollout and change.frame <= frame;
            const is_latest: bool = !has_change or change.frame >= latest_frame;
            const is_latest_of_its: bool = is_its_change and is_latest;
            if (is_latest_of_its) {
                has_change = true;
                latest_frame = change.frame;
                latest_state = change.state;
            }
        }
        if (!has_change) {
            return;
        }
        const state_numbers: *[character_flow.BodyState.count]f32 =
            goal[character_flow.FlowGoal.state_column..][0..character_flow.BodyState.count];
        state_numbers.* = if (latest_state) |state| state.oneHot() else @splat(0);
    }
};

/// THE GOALS THE DEVICE HOLDS WHILE ROLLOUTS ARE SAMPLED (`KinematicFlow.sampleRollouts`,
/// `ChunkCodeFlow.sampleRollouts`): the block last written, and room for the next - so that a chunk's goals are written
/// only where they differ from the last chunk's, as the states asked change between chunks (`RolloutGoals.startsAt`).
const ChunkGoals = struct {
    written: []f32,
    next: []f32,
    has_written: bool = false,

    fn init(gpa: Allocator, goal_floats: usize) !ChunkGoals {
        const written: []f32 = try gpa.alloc(f32, goal_floats);
        errdefer gpa.free(written);
        const next: []f32 = try gpa.alloc(f32, goal_floats);
        return .{ .written = written, .next = next };
    }

    fn deinit(chunk_goals: *ChunkGoals, gpa: Allocator) void {
        gpa.free(chunk_goals.next);
        gpa.free(chunk_goals.written);
    }

    /// The goals for a chunk whose first frame is `first_frame` (`RolloutGoals.startsAt`) - or null where they are the
    /// last written: what the device must be given before the chunk.
    fn changedFor(
        chunk_goals: *ChunkGoals,
        goals: RolloutGoals,
        first_frame: u32,
    ) ?[]const f32 {
        goals.startsAt(first_frame, chunk_goals.next);
        const is_same: bool = chunk_goals.has_written and eql(f32, chunk_goals.next, chunk_goals.written);
        if (is_same) {
            return null;
        }
        @memcpy(chunk_goals.written, chunk_goals.next);
        chunk_goals.has_written = true;
        return chunk_goals.written;
    }
};

/// HOW A ROLLOUT's FRAMES ARE DRAWN AND SHOWN (`KinematicFlow.drawRolloutNoise`, `decodePoseRollout`):
///
///     persistence   each frame's noise an Ornstein-Uhlenbeck step from the last: e' = rho e + sqrt(1 - rho^2) n,
///                   n fresh - still N(0, I) at every frame, but remembered: at rho 0 every frame its own noise (the
///                   reference's), nearer 1 a rollout that keeps to one way through a branch for longer (PRMF's
///                   drifting noise; the annex's KC)
///     smoothing     the reference controller's pose smoothing (`character_flow.advancePoseFrame`): 0.75, 0 for none
///     lock_feet     the reference controller's feet locked and legs reaching them after the smoothing
///                   (`character_flow.lockFeet`) - on the motion shown, never on what the flow is fed
///     lock_release  how far the pose's toe may be from where its locked toe is shown before the lock lets it go
///                   (`character_flow.FootLocking.release_distance`): the reference's 1 cm. A lock that holds a
///                   toe sliding up to 20 cm shows a rollout's feet slipping about as the takes' own do, where the
///                   reference's 1 cm lets every slide through - the seventh night's display measure, its jitter the
///                   same either way; the motion a tracker is given, and the get-ups audited, are the motion shown
pub const RolloutNoise = struct {
    persistence: f32 = 0,
    smoothing: f32 = 0.75,
    lock_feet: bool = true,
    lock_release: f32 = (character_flow.FootLocking{}).release_distance,

    /// The next frame's noise, over the last frame's in `noise`.
    pub fn advance(rollout_noise: RolloutNoise, random: Random, noise: []f32) void {
        const rho: f32 = rollout_noise.persistence;
        const fresh_share: f32 = @sqrt(@max(1 - rho * rho, 0));
        for (noise) |*number| {
            number.* = rho * number.* + fresh_share * random.floatNorm(f32);
        }
    }
};

/// THE ROLLOUTS' SHAPE (`KinematicFlow.sampleRollouts`): how many rollouts are sampled side by side - each a row of the
/// network's passes, so no more than a batch's rows - and how many frames each, its start included. None by default:
/// a flow that is only trained.
pub const RolloutShape = struct {
    rollouts: u32 = 0,
    frames: u32 = 0,
};

/// THE CHUNKS A ROLLOUT IS SAMPLED IN (`KinematicFlow.sampleRollouts`, `ChunkCodeFlow.sampleRollouts`): every frame of
/// `frame_count` after the start's - the start is given - in chunks of `chunk_frames`, the last chunk whole. Twenty
/// frames in chunks of six: nineteen after the start, four chunks, the last one's five frames past the twentieth made
/// and never read.
pub fn rolloutChunks(frame_count: u32, chunk_frames: u32) u32 {
    const frames_after: u32 = frame_count -| 1;
    return (frames_after + chunk_frames - 1) / chunk_frames;
}

/// THE FRAMES A ROLLOUT's ROOM HOLDS for `frame_count` frames (`rolloutChunks`): the start's, then every chunk's whole,
/// twenty-five for twenty frames in chunks of six; none for a rollout of none, a flow that is only trained.
pub fn rolloutRoomFrames(frame_count: u32, chunk_frames: u32) u32 {
    if (frame_count == 0) {
        return 0;
    }
    return 1 + rolloutChunks(frame_count, chunk_frames) * chunk_frames;
}

/// WHAT A NUMBER OF A CODE IS READ TIMES, its spread `spread`, on the host (`zn_mlp.flowInputScale`): 1, or where the
/// flow reads every number at one size (`KinematicFlowSettings.unit_inputs`) one over the spread.
pub fn inputScaleHost(unit_inputs: bool, spread: f32) f32 {
    return if (unit_inputs and spread > 0) 1 / spread else 1;
}

/// THE PATH's POINT AS THE NETWORK READS IT at `time`, on the host (the kernels' `flowPathScale`): times
/// 1 / sqrt(t^2 + (1 - t)^2) where the path is scaled (`KinematicFlowSettings.path_scaling`) - a blend of noise and
/// data, each of the spreads' size, is smaller between them, and the scale gives it one size at every time - else 1.
fn pathScaleHost(path_scaling: bool, time: f32) f32 {
    if (!path_scaling) {
        return 1;
    }
    const rest: f32 = 1 - time;
    return 1 / @sqrt(time * time + rest * rest);
}

/// A FLOW FILE's SHAPE AS ITS COUNTS (`kit_mlp.NetworkFile`'s block shape): `shape`'s fields in their order, each a
/// count. The order is the file's - a count added later is a field at the end, as a block's shape grows - and the
/// names are the code's: a count is never read by its place (B694).
fn shapeCounts(comptime Shape: type, shape: Shape) [@typeInfo(Shape).@"struct".field_names.len]u32 {
    const field_names = @typeInfo(Shape).@"struct".field_names;
    var counts: [field_names.len]u32 = undefined;
    inline for (field_names, &counts) |field_name, *count| {
        count.* = @field(shape, field_name);
    }
    return counts;
}

/// WHAT A KINEMATIC FLOW's WEIGHTS ARE LAID OUT FOR AND READ BY, each count by its name (`KinematicFlow.weightShape`):
/// the frames' width and the goal's - the network reads a chunk, the frame before, the goal and the time, and writes
/// the chunk - its hidden width and its depth; then its form (`isReferenceForm`): the chunk's frames, the projection's,
/// and whether the path is scaled (0 or 1). A file keeps it as its counts, in this order (`counts`).
pub const KinematicFlowShape = struct {
    frame_width: u32,
    goal_width: u32,
    hidden_width: u32,
    depth: u32,
    chunk_frames: u32,
    projection_frames: u32,
    path_scaling: u32,

    /// How many counts a file keeps.
    pub const count: usize = @typeInfo(KinematicFlowShape).@"struct".field_names.len;

    /// The counts in the file's order.
    pub fn counts(shape: KinematicFlowShape) [count]u32 {
        return shapeCounts(KinematicFlowShape, shape);
    }
};

/// WHAT A CHUNK CODE FLOW's WEIGHTS ARE LAID OUT FOR AND READ BY, each count by its name (`ChunkCodeFlow.weightShape`):
/// the code's width, the pose's, the goal's - the network reads a code, the frame before, the goal and the time, and
/// writes the code - its hidden width and depth, whether its path is scaled, its shortcut's levels (0 for none),
/// whether it is a mean flow, whether the goal's gain is a column (each switch 0 or 1), what the network answers
/// (`FlowAnswers`), and whether it reads every number of a code at one size. A file keeps it as its counts, in this
/// order (`counts`).
pub const CodeFlowShape = struct {
    code_width: u32,
    pose_width: u32,
    goal_width: u32,
    hidden_width: u32,
    depth: u32,
    path_scaling: u32,
    shortcut_levels: u32,
    mean_flow: u32,
    goal_gain_column: u32,
    answers: u32,
    unit_inputs: u32,

    /// How many counts a file keeps.
    pub const count: usize = @typeInfo(CodeFlowShape).@"struct".field_names.len;

    /// The counts in the file's order.
    pub fn counts(shape: CodeFlowShape) [count]u32 {
        return shapeCounts(CodeFlowShape, shape);
    }
};

/// THE KINEMATIC FLOW over kernel module `M` (this file's head, "WHAT THE FLOW LEARNS"): its network's place in the
/// kit, its optimiser, the normalised frames table, the spreads and the clip's bounds resident in the activations, the
/// batch's two tables, the network's input rows and the targets, the rollouts' room, and the loss's slot for the log.
/// Reserved in the layout `init` is handed; every offset's memory is the pipe's own.
pub fn KinematicFlow(comptime M: type) type {
    return struct {
        const Self = @This();
        pub const Pipe = compute_host.Compute(M);

        settings: KinematicFlowSettings,
        /// The frames' width - a pose's, or a latent's: the flow's sample and its condition alike.
        frame_width: u32,
        frame_count: u32,
        network: kit_mlp.KitSkipNetwork,
        /// The training's optimiser - none for a sampler alone (`initSampler`).
        optimizer: ?kit_mlp.KitAdamW,
        /// In acts: every frame normalised, frame after frame; every frame's rise goal (`character_flow.RiseGoal`,
        /// [frame][goal]); every number's spread; the clip's bounds, every number's lowest then every number's
        /// highest; and the batch's table - each training row's previous frame, as a table row (one float, an exact
        /// integer), its chunk the rows after it.
        frames_at: u32,
        goals_at: u32,
        spreads_at: u32,
        bounds_at: u32,
        previous_rows_at: u32,
        /// In acts: the network's input rows, [z_bar | condition | goal | t] (`inputWidth`) - a batch's in training,
        /// the rollouts' in sampling, twice as many when guided (`KinematicFlowSettings.sampleRows`); and a dropped
        /// goal's zeros, the guided samples' free rows' goal (`recordSampleVelocity`).
        input_rows_at: u32,
        zero_goal_at: u32,
        /// In dacts: each training row's target, its chunk's numbers - then, after the loss's gradient, its error
        /// (`flow_reference_gradient`).
        targets_at: u32,
        /// In acts, for a flow over an autoencoder's latent trained on the data at random speeds
        /// (`trainStepTimescaled`): the batch's windows (`TimescaledWindow`); their frames encoded and normalised,
        /// frame by frame - every window's first, then every window's frame 1, and so on - and their frame 1's goals,
        /// at those frames' rows; and the batch's table over them, uploaded with the start (`upload`): row r's previous
        /// frame row r, its chunk `batch_rows` rows apart from there.
        timescaled_windows_at: u32,
        timescaled_frames_at: u32,
        timescaled_goals_at: u32,
        timescaled_previous_rows_at: u32,
        /// The rollouts sampled side by side (`sampleRollouts`), and their room in acts: their noise, a block of
        /// `rollouts` x `frame_width` for each frame after the start; their frames, a block for each frame, the
        /// starts' first - both to a whole chunk past the last frame asked for (`rolloutRoomFrames`); and each
        /// rollout's goal at its start ([rollout][goal], `RolloutGoals`).
        rollout_shape: RolloutShape,
        rollout_noise_at: u32,
        rollout_frames_at: u32,
        rollout_goals_at: u32,
        /// In params: the root mean square of the last batch's errors, for the log, and the statistic's room.
        loss_at: u32,
        loss_partials: kit_mlp.StatisticPartials,
        /// Updates taken since the optimiser's moments were set to zero (`upload`): Adam's own count.
        updates: u32 = 0,
        /// THE UPDATES AN EARLIER START TOOK (`goOnFrom`; robotgpu_plan.md E9): the schedule and the draws count them,
        /// the optimiser does not - its moments began at zero with this start, and its bias correction counts the
        /// steps since.
        updates_before: u32 = 0,

        /// The goal's numbers in a row (`character_flow.FlowGoal`: the rise goal's, then the state asked), as the
        /// kernels lay them (`flow_goal_width`).
        pub const goal_width: u32 = M.flow_goal_width;
        comptime {
            if (goal_width != character_flow.FlowGoal.width) {
                @compileError("the kernels' goal and the host's are of different widths");
            }
            if (M.flow_goal_state_column != character_flow.FlowGoal.state_column) {
                @compileError("the kernels' goal and the host's hold the state asked at different places");
            }
        }

        /// The network's input width: z_bar, a chunk of `chunk_frames` frames; the condition, a frame; the rise goal;
        /// and the time.
        pub fn inputWidth(frame_width: u32, chunk_frames: u32) u32 {
            return (chunk_frames + 1) * frame_width + goal_width + 1;
        }

        /// The numbers of a chunk: the network's output, and its path.
        pub fn chunkWidth(kinematic_flow: Self) u32 {
            return kinematic_flow.settings.chunk_frames * kinematic_flow.frame_width;
        }

        /// THE FORM's WEIGHTS ARE TRAINED FOR, beside the network's shape (`weightShape`): its chunk, its projection,
        /// and whether its path is scaled - a flow's weights mean nothing sampled in another form. The reference's
        /// form is a chunk of one frame, a projection of one and no scaling.
        pub fn isReferenceForm(kinematic_flow: Self) bool {
            const settings: KinematicFlowSettings = kinematic_flow.settings;
            return settings.chunk_frames == 1 and settings.projection_frames == 1 and !settings.path_scaling;
        }

        /// The flow's regions for `frame_count` frames of `frame_width` numbers, shaped and trained as `settings`
        /// says, with room for the rollouts of `rollout_shape` - reserved in `layout`.
        pub fn init(
            layout: *kit_mlp.KitLayout,
            frame_count: u32,
            frame_width: u32,
            settings: KinematicFlowSettings,
            rollout_shape: RolloutShape,
        ) Self {
            return reserve(layout, frame_count, frame_width, settings, rollout_shape, .training);
        }

        /// THE FLOW AS A SAMPLER ALONE: the network shaped as `settings` says, its passes the rollouts' rows, with room
        /// for the rollouts of `rollout_shape` - and no table of frames, no batch and no optimiser: a flow whose
        /// weights come from elsewhere (`uploadWeights`, `uploadGoallessWeights`) and are never trained, laid where
        /// room is short - beside a tracker's learner. Its spreads and bounds come with `uploadSampling`.
        pub fn initSampler(
            layout: *kit_mlp.KitLayout,
            frame_width: u32,
            settings: KinematicFlowSettings,
            rollout_shape: RolloutShape,
        ) Self {
            var sampler_settings: KinematicFlowSettings = settings;
            sampler_settings.batch_rows = rollout_shape.rollouts;
            return reserve(layout, 0, frame_width, sampler_settings, rollout_shape, .sampling);
        }

        /// What a flow's regions are reserved for: training and sampling, or sampling alone (no optimiser).
        const Purpose = enum { training, sampling };

        fn reserve(
            layout: *kit_mlp.KitLayout,
            frame_count: u32,
            frame_width: u32,
            settings: KinematicFlowSettings,
            rollout_shape: RolloutShape,
            purpose: Purpose,
        ) Self {
            const rows: u32 = settings.batch_rows;
            assertf(rollout_shape.rollouts <= rows, @src(), "{d} rollouts side by side in passes of {d} rows", .{
                rollout_shape.rollouts,
                rows,
            });
            // A row's goal is written by its first threads, one a number (`flow_reference_rows`).
            assertf(frame_width >= goal_width, @src(), "frames of {d} numbers for a goal of {d}", .{
                frame_width,
                goal_width,
            });
            const form_is_valid: bool = settings.chunk_frames >= 1 and settings.projection_frames >= 1;
            assertf(form_is_valid, @src(), "a chunk of {d} frames, a projection of {d}", .{
                settings.chunk_frames,
                settings.projection_frames,
            });
            // A stick steers the flow over chunk codes alone (`ChunkCodeFlow`).
            const input_numbers: u32 = settings.goal_input_numbers;
            assertf(input_numbers == 0, @src(), "{d} numbers of input asked of a kinematic flow", .{input_numbers});
            // The shortcut is the chunk code flow's alone: this flow's rows have no step column, and its kernels
            // (`flow_reference_rows`, `flow_sample_begin`) write none.
            assertf(!settings.isShortcut(), @src(), "a shortcut of {d} levels for the frame latent's flow", .{
                settings.shortcut_levels,
            });
            const chunk_frames: u32 = settings.chunk_frames;
            const chunk_width: u32 = chunk_frames * frame_width;
            const input_width: u32 = inputWidth(frame_width, chunk_frames);
            const shape: kit_mlp.KitSkipNetwork.Shape = .{
                .input_width = input_width,
                .hidden_width = settings.hidden_width,
                .depth = settings.depth,
                .output_width = chunk_width,
            };
            // A pass holds a batch, or the rollouts' rows - twice the rollouts when their velocity is guided.
            const pass_rows: u32 = @max(rows, settings.sampleRows(rollout_shape.rollouts));
            const network: kit_mlp.KitSkipNetwork = .reserve(layout, shape, pass_rows);
            // The optimiser keeps AMSGrad's largest second moments in the activations, a float a weight: a sampler,
            // never trained, keeps none.
            const optimizer: ?kit_mlp.KitAdamW = switch (purpose) {
                .training => .reserve(layout, network.params_start, network.parameter_count),
                .sampling => null,
            };
            const frames_at: u32 = layout.reserveActs(frame_count * frame_width);
            const goals_at: u32 = layout.reserveActs(frame_count * goal_width);
            const spreads_at: u32 = layout.reserveActs(frame_width);
            const bounds_at: u32 = layout.reserveActs(2 * frame_width);
            const previous_rows_at: u32 = layout.reserveActs(rows);
            const input_rows_at: u32 = layout.reserveActs(pass_rows * input_width);
            const targets_at: u32 = layout.reserveDacts(rows * chunk_width);
            // The batch at random speeds: a training flow's alone.
            const timescaled_rows: u32 = switch (purpose) {
                .training => rows,
                .sampling => 0,
            };
            const window_floats: u32 = @sizeOf(TimescaledWindow) / @sizeOf(f32);
            const timescaled_windows_at: u32 = layout.reserveActs(timescaled_rows * window_floats);
            const window_rows: u32 = (chunk_frames + 1) * timescaled_rows;
            const timescaled_frames_at: u32 = layout.reserveActs(window_rows * frame_width);
            const timescaled_goals_at: u32 = layout.reserveActs(2 * timescaled_rows * goal_width);
            const timescaled_previous_rows_at: u32 = layout.reserveActs(timescaled_rows);
            const block_floats: u32 = rollout_shape.rollouts * frame_width;
            // The rollouts' room runs to a whole chunk past their last frame (`rolloutRoomFrames`); a block of noise
            // for every frame of every chunk.
            const room_frames: u32 = rolloutRoomFrames(rollout_shape.frames, chunk_frames);
            const noise_blocks: u32 = rolloutChunks(rollout_shape.frames, chunk_frames) * chunk_frames;
            const rollout_noise_at: u32 = layout.reserveActs(noise_blocks * block_floats);
            const rollout_frames_at: u32 = layout.reserveActs(room_frames * block_floats);
            const rollout_goals_at: u32 = layout.reserveActs(rollout_shape.rollouts * goal_width);
            const zero_goal_at: u32 = layout.reserveActs(goal_width);
            const loss_at: u32 = layout.reserveParams(1);
            // Room for a thousand chunks' sums: a batch's 670,000 errors summed by a thousand threads, then one.
            const partial_floats: u32 = 1024;
            const partials_at: u32 = layout.reserveParams(partial_floats);
            const kinematic_flow: Self = .{
                .settings = settings,
                .frame_width = frame_width,
                .frame_count = frame_count,
                .network = network,
                .optimizer = optimizer,
                .frames_at = frames_at,
                .goals_at = goals_at,
                .spreads_at = spreads_at,
                .bounds_at = bounds_at,
                .previous_rows_at = previous_rows_at,
                .input_rows_at = input_rows_at,
                .zero_goal_at = zero_goal_at,
                .targets_at = targets_at,
                .timescaled_windows_at = timescaled_windows_at,
                .timescaled_frames_at = timescaled_frames_at,
                .timescaled_goals_at = timescaled_goals_at,
                .timescaled_previous_rows_at = timescaled_previous_rows_at,
                .rollout_shape = rollout_shape,
                .rollout_noise_at = rollout_noise_at,
                .rollout_frames_at = rollout_frames_at,
                .rollout_goals_at = rollout_goals_at,
                .loss_at = loss_at,
                .loss_partials = .{ .at = partials_at, .floats = partial_floats },
            };
            return kinematic_flow;
        }

        /// THE START, onto `pipe`: the network's first weights, drawn from the settings' seed as PyTorch draws them
        /// (`kit_mlp.KitSkipNetwork.writeInitialParams`); the optimiser's moments zero, AMSGrad's largest among them;
        /// every frame of `normalised_frames` (`frame_count` x `frame_width`) into the activations with its rise goal
        /// from `goals` (`frame_count` x `goal_width`, `character_flow.writeRiseGoals`), and every number's spread and
        /// the clip's bounds (`lowest`, `highest`). The update count starts again, so the flow can be started over -
        /// after its update has been timed on frames of no matter. Scratch from `gpa`, freed before the return.
        pub fn upload(
            kinematic_flow: *Self,
            gpa: Allocator,
            pipe: *Pipe,
            normalised_frames: []const f32,
            goals: []const f32,
            spreads: []const f32,
            lowest: []const f32,
            highest: []const f32,
        ) !void {
            const frame_width: usize = kinematic_flow.frame_width;
            const frame_floats: usize = @as(usize, kinematic_flow.frame_count) * frame_width;
            assertf(normalised_frames.len == frame_floats, @src(), "{d} numbers for {d} frames of {d}", .{
                normalised_frames.len,
                kinematic_flow.frame_count,
                frame_width,
            });
            const goal_floats: usize = @as(usize, kinematic_flow.frame_count) * goal_width;
            assertf(goals.len == goal_floats, @src(), "{d} numbers for the goals of {d} frames", .{
                goals.len,
                kinematic_flow.frame_count,
            });
            const statistics_fit: bool = spreads.len == frame_width and lowest.len == frame_width and
                highest.len == frame_width;
            assertf(statistics_fit, @src(), "statistics of {d}, {d} and {d} numbers for frames of {d}", .{
                spreads.len,
                lowest.len,
                highest.len,
                frame_width,
            });
            const optimizer: kit_mlp.KitAdamW = kinematic_flow.optimizer orelse {
                assertUnreachable(@src(), "a sampler alone is uploaded by uploadSampling", .{});
                unreachable;
            };
            const network: kit_mlp.KitSkipNetwork = kinematic_flow.network;
            const params_end: u32 = network.params_start + network.parameter_count;
            const host_params: []f32 = try gpa.alloc(f32, params_end);
            defer gpa.free(host_params);
            var generator: Random.DefaultPrng = .init(kinematic_flow.settings.seed);
            network.writeInitialParams(generator.random(), host_params);
            const own_params: []f32 = host_params[network.params_start..params_end];
            pipe.uploadAt(.params, network.params_start, own_params);
            @memset(own_params, 0);
            pipe.uploadAt(.adam_m, network.params_start, own_params);
            pipe.uploadAt(.adam_v, network.params_start, own_params);
            pipe.uploadAt(.acts, optimizer.largest_second_moments_at, own_params);
            pipe.uploadAt(.acts, kinematic_flow.frames_at, normalised_frames);
            pipe.uploadAt(.acts, kinematic_flow.goals_at, goals);
            kinematic_flow.uploadSampling(pipe, spreads, lowest, highest);
            // The batch at random speeds lies frame by frame, as the autoencoder's batch does: row r's window's first
            // frame at row r, its frame k at row k x batch_rows + r.
            const rows: u32 = kinematic_flow.settings.batch_rows;
            const table: []f32 = try gpa.alloc(f32, rows);
            defer gpa.free(table);
            for (table, 0..) |*table_row, row| {
                table_row.* = _f32(row);
            }
            pipe.uploadAt(.acts, kinematic_flow.timescaled_previous_rows_at, table);
            kinematic_flow.updates = 0;
            kinematic_flow.updates_before = 0;
        }

        /// WHAT SAMPLING READS BESIDE THE WEIGHTS, onto `pipe`: every number's spread - the source's scale and the
        /// Euler steps' units - and the clip's bounds, every number's lowest then its highest; and a dropped goal's
        /// zeros, which a guided sample's free rows read (`recordSampleVelocity`). A training flow's `upload` lays
        /// them with its table; a sampler alone (`initSampler`) has them from the phase that trained it.
        pub fn uploadSampling(
            kinematic_flow: Self,
            pipe: *Pipe,
            spreads: []const f32,
            lowest: []const f32,
            highest: []const f32,
        ) void {
            const frame_width: usize = kinematic_flow.frame_width;
            const statistics_fit: bool = spreads.len == frame_width and lowest.len == frame_width and
                highest.len == frame_width;
            assertf(statistics_fit, @src(), "statistics of {d}, {d} and {d} numbers for frames of {d}", .{
                spreads.len,
                lowest.len,
                highest.len,
                frame_width,
            });
            pipe.uploadAt(.acts, kinematic_flow.spreads_at, spreads);
            const highest_at: u32 = kinematic_flow.bounds_at + kinematic_flow.frame_width;
            pipe.uploadAt(.acts, kinematic_flow.bounds_at, lowest);
            pipe.uploadAt(.acts, highest_at, highest);
            const dropped_goal: [goal_width]f32 = @splat(0);
            pipe.uploadAt(.acts, kinematic_flow.zero_goal_at, &dropped_goal);
        }

        /// ONE UPDATE (this file's head) ON THE TABLE's FRAMES AS THEY ARE, on `pipe`. `batch_first_rows` are the
        /// batch's windows, `batch_rows` of them - a table row for each training row's previous frame, its chunk the
        /// rows after it - drawn by the caller (`ExampleWindows.drawFirstRows`); they are uploaded as floats, through
        /// `table_scratch` (`batch_rows`' worth). Then, in one recording, the update (`recordUpdate`). The flow over
        /// the poses themselves trains so; a flow over an autoencoder's latent trains on the data at random speeds
        /// (`trainStepTimescaled`).
        pub fn trainStep(
            kinematic_flow: *Self,
            pipe: *Pipe,
            batch_first_rows: []const u32,
            table_scratch: []f32,
        ) void {
            const optimizer: kit_mlp.KitAdamW = kinematic_flow.optimizer orelse {
                assertUnreachable(@src(), "a sampler alone is never trained", .{});
                unreachable;
            };
            const settings: KinematicFlowSettings = kinematic_flow.settings;
            const rows: u32 = settings.batch_rows;
            assertf(batch_first_rows.len == rows, @src(), "{d} windows for a batch of {d}", .{
                batch_first_rows.len,
                rows,
            });
            const previous_table: []f32 = table_scratch[0..rows];
            for (previous_table, batch_first_rows) |*previous, first_row| {
                previous.* = _f32(first_row);
            }
            pipe.uploadAt(.acts, kinematic_flow.previous_rows_at, previous_table);
            const frame_rows: BatchFrames = .{
                .frames_at = kinematic_flow.frames_at,
                .goals_at = kinematic_flow.goals_at,
                .previous_rows_at = kinematic_flow.previous_rows_at,
                .frame_step = 1,
            };
            pipe.beginRecording();
            kinematic_flow.recordUpdate(pipe, optimizer, frame_rows);
            pipe.submitRecording();
        }

        /// ONE UPDATE ON THE DATA AT RANDOM SPEEDS, for a flow over `autoencoder`'s latent, on `pipe`:
        /// `batch_windows` are the batch's windows at their speeds - a first frame and a chunk after it -
        /// `batch_rows` of them, drawn by the caller (`ExampleWindows.drawTimescaled`, its chunk the flow's) and
        /// uploaded as they are. Then, in one recording: their frames at their speeds encoded and normalised
        /// (`PoseAutoencoder.recordTimescaledLatents`), their frame 1's goals counted down at their speeds
        /// (`timescale_goals`), and the update `trainStep` takes from there - its rows drawn from the batch's frames,
        /// a chunk's frames `batch_rows` rows apart, rather than the table's. The flow learns a motion faster and
        /// slower than it was captured - each step's length with its speed, its velocities with it, a rise sooner or
        /// later - drawn afresh at every update. The autoencoder's latent statistics must be uploaded
        /// (`PoseAutoencoder.uploadLatentStatistics`). Windows at the data's speed are `trainStep`'s rows, to the
        /// rounding of the normalisation.
        pub fn trainStepTimescaled(
            kinematic_flow: *Self,
            pipe: *Pipe,
            autoencoder: *const PoseAutoencoder(M),
            batch_windows: []const TimescaledWindow,
        ) void {
            const optimizer: kit_mlp.KitAdamW = kinematic_flow.optimizer orelse {
                assertUnreachable(@src(), "a sampler alone is never trained", .{});
                unreachable;
            };
            const rows: u32 = kinematic_flow.settings.batch_rows;
            assertf(batch_windows.len == rows, @src(), "{d} windows for a batch of {d}", .{ batch_windows.len, rows });
            const latent_width: u32 = autoencoder.settings.latent_width;
            assertf(latent_width == kinematic_flow.frame_width, @src(), "a flow over {d} numbers, a latent of {d}", .{
                kinematic_flow.frame_width,
                latent_width,
            });
            const windows_at: u32 = kinematic_flow.timescaled_windows_at;
            pipe.uploadAt(.acts, windows_at, TimescaledWindow.floatsOf(batch_windows));
            const frame_rows: BatchFrames = .{
                .frames_at = kinematic_flow.timescaled_frames_at,
                .goals_at = kinematic_flow.timescaled_goals_at,
                .previous_rows_at = kinematic_flow.timescaled_previous_rows_at,
                .frame_step = rows,
            };
            const chunk_frames: u32 = kinematic_flow.settings.chunk_frames;
            const frames_at: u32 = kinematic_flow.timescaled_frames_at;
            pipe.beginRecording();
            autoencoder.recordTimescaledLatents(pipe, windows_at, rows, chunk_frames, frames_at);
            // Frame 1's goals, at frame 1's rows: from row `rows` of the goals laid as the frames.
            pipe.params = .{
                .rows = rows,
                .x_off = kinematic_flow.goals_at,
                .t_off = windows_at,
                .y_off = kinematic_flow.timescaled_goals_at + rows * goal_width,
            };
            pipe.run("timescale_goals", rows);
            kinematic_flow.recordUpdate(pipe, optimizer, frame_rows);
            pipe.submitRecording();
        }

        /// WHERE AN UPDATE's ROWS ARE DRAWN FROM (`recordUpdate`): the frames, normalised, frame after frame; their
        /// goals, [frame][goal]; the batch's table into them, each row's previous frame; and the rows from one of a
        /// row's frames to the next (`flow_frame_step`).
        const BatchFrames = struct {
            frames_at: u32,
            goals_at: u32,
            previous_rows_at: u32,
            frame_step: u32,
        };

        /// THE KERNELS' PARAMETERS FOR THE FLOW's FORM (`KinematicFlowSettings`: its chunk, its projection, its
        /// path's scaling), set on `pipe` after the rest of a kernel's: every kernel of the flow reads them.
        fn setForm(kinematic_flow: Self, pipe: *Pipe) void {
            const settings: KinematicFlowSettings = kinematic_flow.settings;
            pipe.params.flow_chunk_frames = settings.chunk_frames;
            pipe.params.flow_projection = _f32(settings.projection_frames);
            pipe.params.flow_path_scaling = @intFromBool(settings.path_scaling);
        }

        /// THE FLOW GOES ON WHERE AN EARLIER START ENDED, `update` updates into its schedule: called after `upload`,
        /// which begins a schedule from nothing.
        pub fn goOnFrom(kinematic_flow: *Self, update: u32) void {
            kinematic_flow.updates_before = update;
        }

        /// THE UPDATE THE SCHEDULE STANDS AT, from 1: an earlier start's and this one's together.
        pub fn scheduleUpdate(kinematic_flow: Self) u32 {
            return kinematic_flow.updates_before + kinematic_flow.updates;
        }

        /// The learning rate the last update was taken at - the flow's own word, for the log.
        pub fn lastRate(kinematic_flow: Self) f32 {
            return kinematic_flow.settings.rateAt(kinematic_flow.scheduleUpdate());
        }

        /// THE UPDATE ITSELF, recorded onto `pipe` in the caller's recording (`trainStep`, `trainStepTimescaled`):
        /// the training rows under the update's own seed from `frame_rows` (`flow_reference_rows` - each a chunk with
        /// its first frame's rise goal, or none for the settings' share of them), the network's forward pass, the
        /// loss's gradient (`flow_reference_gradient`) with, for a chunk of more than one frame, its delta term
        /// (`flow_chunk_delta_gradient`), the backward pass, and AdamW's step at the update's rate
        /// (`KinematicFlowSettings.rateAt`).
        fn recordUpdate(
            kinematic_flow: *Self,
            pipe: *Pipe,
            optimizer: kit_mlp.KitAdamW,
            frame_rows: BatchFrames,
        ) void {
            const settings: KinematicFlowSettings = kinematic_flow.settings;
            const rows: u32 = settings.batch_rows;
            kinematic_flow.updates += 1;
            const update: u32 = kinematic_flow.scheduleUpdate();
            const network: kit_mlp.KitSkipNetwork = kinematic_flow.network;
            const frame_width: u32 = kinematic_flow.frame_width;
            const input_width: u32 = inputWidth(frame_width, settings.chunk_frames);
            const input: kit_mlp.RowColumns = .packedRows(kinematic_flow.input_rows_at, input_width);
            const value_count: u32 = rows * kinematic_flow.chunkWidth();
            // The rows: the path's points, the noised conditions, the times, the targets.
            pipe.params = .{
                .rows = rows,
                .in_dim = frame_width,
                .x_off = frame_rows.frames_at,
                .t_off = frame_rows.previous_rows_at,
                .l_off = kinematic_flow.spreads_at,
                .y_off = kinematic_flow.input_rows_at,
                .stride = input_width,
                .dx_off = kinematic_flow.targets_at,
                .lat_sigma = settings.previous_pose_noise,
                .lat_seed = M.latStepSeed(settings.seed, update),
                .flow_goal_off = frame_rows.goals_at,
                .flow_goal_drop = settings.goal_drop_share,
                .flow_frame_step = frame_rows.frame_step,
            };
            kinematic_flow.setForm(pipe);
            pipe.run("flow_reference_rows", value_count);
            // The network, its loss's gradient, its backward pass, the step.
            network.forward(M, pipe, rows, input);
            pipe.params = .{
                .rows = rows,
                .in_dim = frame_width,
                .x_off = network.outputs_at,
                .l_off = kinematic_flow.spreads_at,
                .dy_off = kinematic_flow.targets_at,
                .dx_off = network.outputs_gradient_at,
            };
            kinematic_flow.setForm(pipe);
            pipe.run("flow_reference_gradient", value_count);
            if (settings.chunk_frames > 1) {
                pipe.run("flow_chunk_delta_gradient", value_count);
            }
            network.backward(M, pipe, rows, input, .overwrite);
            const adam_settings: kit_mlp.KitAdamW.Settings = .{
                .learning_rate = settings.rateAt(update),
                .weight_decay = settings.weight_decay,
            };
            optimizer.step(M, pipe, adam_settings, kinematic_flow.updates);
        }

        /// THE LAST UPDATE's LOSS, for the log: the root of the mean square of its errors over its rows and its chunks'
        /// numbers (`stat_root_mean_square` over the errors `flow_reference_gradient` left - the frames' term, the
        /// delta term apart), into its slot (`loss_at`) - recorded after a `trainStep`, read with `readLoss`.
        pub fn recordLoss(kinematic_flow: Self, pipe: *Pipe) void {
            const value_count: u32 = kinematic_flow.settings.batch_rows * kinematic_flow.chunkWidth();
            const inputs: M.Params = .{
                .rows = value_count,
                .x_off = kinematic_flow.targets_at,
                .stat_off = kinematic_flow.loss_at,
            };
            kit_mlp.runStatistic(M, pipe, "stat_root_mean_square", inputs, kinematic_flow.loss_partials);
        }

        /// The loss `recordLoss` left, read back - the reference's loss, the mean square, waited for: the device has
        /// finished every update recorded before. A request of the pipe's (`requestRange`, then `wait`), so any pipe
        /// reads it - the trainer's, whose module mirrors its buffers, and the twin. Memory: the twin's snapshot with
        /// `gpa`, freed before the return.
        pub fn readLoss(kinematic_flow: Self, gpa: Allocator, pipe: *Pipe) !f32 {
            var root_mean_square: [1]f32 = undefined;
            var request: Pipe.RangeRequest(.params) = try pipe.requestRange(gpa, .params, kinematic_flow.loss_at, 1);
            request.wait(&root_mean_square);
            return root_mean_square[0] * root_mean_square[0];
        }

        /// THE TRAINED WEIGHTS, read back into `out_host_params` - a params array reaching past the network's last -
        /// at the network's own place, so the host's sampler reads them as the network's (`sampleHost`). Waited for,
        /// as `readLoss` is. Memory: the twin's snapshot with `gpa`, freed before the return.
        pub fn readWeights(
            kinematic_flow: Self,
            gpa: Allocator,
            pipe: *Pipe,
            out_host_params: []f32,
        ) !void {
            const parameters_start: u32 = kinematic_flow.network.params_start;
            const count: u32 = kinematic_flow.network.parameter_count;
            assertf(out_host_params.len >= parameters_start + count, @src(), "{d} params, the network's end at {d}", .{
                out_host_params.len,
                parameters_start + count,
            });
            const network_weights: []f32 = out_host_params[parameters_start..][0..count];
            var request: Pipe.RangeRequest(.params) = try pipe.requestRange(gpa, .params, parameters_start, count);
            request.wait(network_weights);
        }

        /// WHAT THE WEIGHTS ARE LAID OUT FOR AND READ BY (`KinematicFlowShape`), as a file keeps it beside them
        /// (`kit_mlp.NetworkFile`): weights trained in one form sampled in another would be read wrong without a word,
        /// so a file of another form is refused as one of another shape is.
        pub fn weightShape(kinematic_flow: Self) KinematicFlowShape {
            const settings: KinematicFlowSettings = kinematic_flow.settings;
            return .{
                .frame_width = kinematic_flow.frame_width,
                .goal_width = goal_width,
                .hidden_width = settings.hidden_width,
                .depth = settings.depth,
                .chunk_frames = settings.chunk_frames,
                .projection_frames = settings.projection_frames,
                .path_scaling = @intFromBool(settings.path_scaling),
            };
        }

        /// WEIGHTS FROM ELSEWHERE in place of the start's - another run's, read from its file: the network's
        /// `parameter_count` numbers, as `readWeights` lays them from the network's start. After `upload`, which lays
        /// the tables and the optimiser's moments; the update count is left as it is.
        pub fn uploadWeights(
            kinematic_flow: Self,
            pipe: *Pipe,
            weights: []const f32,
        ) void {
            const count: u32 = kinematic_flow.network.parameter_count;
            assertf(weights.len == count, @src(), "{d} weights for a flow of {d}", .{ weights.len, count });
            pipe.uploadAt(.params, kinematic_flow.network.params_start, weights);
        }

        /// THE NETWORK A FLOW WAS BEFORE IT TOOK A GOAL: this one with an input of two frames and the time,
        /// [z_bar | condition | t] - the shape of a file's flow trained before the rise goal.
        fn goallessShape(kinematic_flow: Self) kit_mlp.KitSkipNetwork.Shape {
            var shape: kit_mlp.KitSkipNetwork.Shape = kinematic_flow.network.shape;
            shape.input_width -= goal_width;
            return shape;
        }

        /// WHAT A GOALLESS FLOW's WEIGHTS ARE LAID OUT FOR, as a file kept them: the frames' width, the hidden width,
        /// the depth (`weightShape` before the goal's width joined it).
        pub fn goallessWeightShape(kinematic_flow: Self) [3]u32 {
            const settings: KinematicFlowSettings = kinematic_flow.settings;
            return .{ kinematic_flow.frame_width, settings.hidden_width, settings.depth };
        }

        /// The weights of the goalless network (`goallessShape`): the goal's inputs fewer in every layer.
        pub fn goallessWeightCount(kinematic_flow: Self) u32 {
            return kit_mlp.KitSkipNetwork.parameterCountOf(kinematic_flow.goallessShape());
        }

        /// THE WARM START: WEIGHTS OF A FLOW TRAINED BEFORE IT TOOK A GOAL (`goallessWeightShape`), from a file, in
        /// place of the start's - widened by the goal's inputs, inserted before the time, their weights zero
        /// (`kit_mlp.KitSkipNetwork.widenInputs`). The flow then computes exactly what the file's did, whatever goal
        /// it is given, until training teaches it to read one: the goal is learned without the flow being trained
        /// again from nothing. As `uploadWeights` otherwise. Scratch from `gpa`, freed before the return.
        pub fn uploadGoallessWeights(
            kinematic_flow: Self,
            gpa: Allocator,
            pipe: *Pipe,
            goalless_weights: []const f32,
        ) !void {
            // A goalless file's flow was the reference's form: its weights mean nothing to a flow of another.
            const is_reference_form: bool = kinematic_flow.isReferenceForm();
            assertf(is_reference_form, @src(), "a goalless flow warms a flow of the reference's form", .{});
            const widened: []f32 = try gpa.alloc(f32, kinematic_flow.network.parameter_count);
            defer gpa.free(widened);
            const time_column: u32 = 2 * kinematic_flow.frame_width;
            const goalless_shape: kit_mlp.KitSkipNetwork.Shape = kinematic_flow.goallessShape();
            kit_mlp.KitSkipNetwork.widenInputs(goalless_shape, time_column, goal_width, goalless_weights, widened);
            kinematic_flow.uploadWeights(pipe, widened);
        }

        /// THE NETWORK A FLOW WAS BEFORE IT WAS ASKED STATES (robotgpu_plan.md KL6): this one with the rise goal's two
        /// numbers alone in its goal - the shape of a file's flow trained before Dec 8.
        fn statelessShape(kinematic_flow: Self) kit_mlp.KitSkipNetwork.Shape {
            var shape: kit_mlp.KitSkipNetwork.Shape = kinematic_flow.network.shape;
            shape.input_width -= character_flow.BodyState.count;
            return shape;
        }

        /// WHAT A STATELESS FLOW's WEIGHTS ARE LAID OUT FOR, as a file kept them: `weightShape` with the rise goal's
        /// width for the goal's.
        pub fn statelessWeightShape(kinematic_flow: Self) KinematicFlowShape {
            var shape: KinematicFlowShape = kinematic_flow.weightShape();
            shape.goal_width = character_flow.RiseGoal.width;
            return shape;
        }

        /// The weights of the stateless network (`statelessShape`): the state's three inputs fewer in every layer.
        pub fn statelessWeightCount(kinematic_flow: Self) u32 {
            return kit_mlp.KitSkipNetwork.parameterCountOf(kinematic_flow.statelessShape());
        }

        /// Where the state's inputs sit in the input row [z_bar | condition | goal | t]: after the chunk's frames, the
        /// frame before, and the rise goal's two numbers (`character_flow.FlowGoal.state_column`).
        fn stateInputColumn(kinematic_flow: Self) u32 {
            const goal_column: u32 = (kinematic_flow.settings.chunk_frames + 1) * kinematic_flow.frame_width;
            const state_in_goal: u32 = character_flow.FlowGoal.state_column;
            return goal_column + state_in_goal;
        }

        /// A STATELESS FLOW's WEIGHTS WIDENED (KL6): `stateless_weights` (`statelessWeightCount` of them, as a file of
        /// a flow trained before the states kept them) into `out_weights`, this flow's - the state's three inputs
        /// inserted after the rise goal's, their weights zero (`kit_mlp.KitSkipNetwork.widenInputs`). The flow then
        /// computes what the file's did whatever state it is asked, until training teaches it to read one.
        pub fn widenStatelessWeights(
            kinematic_flow: Self,
            stateless_weights: []const f32,
            out_weights: []f32,
        ) void {
            const stateless_shape: kit_mlp.KitSkipNetwork.Shape = kinematic_flow.statelessShape();
            const state_column: u32 = kinematic_flow.stateInputColumn();
            const state_count: u32 = character_flow.BodyState.count;
            const old_weights: []const f32 = stateless_weights;
            kit_mlp.KitSkipNetwork.widenInputs(stateless_shape, state_column, state_count, old_weights, out_weights);
        }

        /// THE WARM START FROM A FLOW TRAINED BEFORE THE STATES (KL6): `stateless_weights` widened
        /// (`widenStatelessWeights`) in place of the start's, as `uploadWeights`. Of any form: the inserted inputs
        /// change nothing the file's flow computed. Scratch from `gpa`, freed before the return.
        pub fn uploadStatelessWeights(
            kinematic_flow: Self,
            gpa: Allocator,
            pipe: *Pipe,
            stateless_weights: []const f32,
        ) !void {
            const widened: []f32 = try gpa.alloc(f32, kinematic_flow.network.parameter_count);
            defer gpa.free(widened);
            kinematic_flow.widenStatelessWeights(stateless_weights, widened);
            kinematic_flow.uploadWeights(pipe, widened);
        }

        /// The floats of the rollouts' noise for every frame of the shape (`rolloutNoiseFloatsFor`).
        pub fn rolloutNoiseFloats(kinematic_flow: Self) usize {
            return kinematic_flow.rolloutNoiseFloatsFor(kinematic_flow.rollout_shape.frames);
        }

        /// The floats of the rollouts' noise (`drawRolloutNoise`, `sampleRollouts`) for `frame_count` frames, the start
        /// included: a block of `rollouts` x `frame_width` for each frame after the start, to the end of the chunk
        /// that makes the last (`rolloutChunks`).
        pub fn rolloutNoiseFloatsFor(kinematic_flow: Self, frame_count: u32) usize {
            const shape: RolloutShape = kinematic_flow.rollout_shape;
            const block_floats: usize = @as(usize, shape.rollouts) * kinematic_flow.frame_width;
            const chunk_frames: u32 = kinematic_flow.settings.chunk_frames;
            const noise_blocks: usize = rolloutChunks(frame_count, chunk_frames) * chunk_frames;
            return noise_blocks * block_floats;
        }

        /// The floats of the rollouts' frames (`sampleRollouts`): a block for each frame, the start's included.
        pub fn rolloutFramesFloats(kinematic_flow: Self) usize {
            const shape: RolloutShape = kinematic_flow.rollout_shape;
            const block_floats: usize = @as(usize, shape.rollouts) * kinematic_flow.frame_width;
            return @as(usize, shape.frames) * block_floats;
        }

        /// THE ROLLOUTS' NOISE drawn on the host into `out_noise` ([frame - 1][rollout][number]: a block for each
        /// frame after the first, `rolloutNoiseFloats` for every frame of the shape, fewer blocks for the rollouts'
        /// first frames alone): each rollout's chain of standard normals from `random`, rollout after rollout - its
        /// first frame's fresh, each later frame's the one before advanced (`RolloutNoise.advance`): fresh again, or
        /// drifting.
        pub fn drawRolloutNoise(
            kinematic_flow: Self,
            rollout_noise: RolloutNoise,
            random: Random,
            out_noise: []f32,
        ) void {
            const shape: RolloutShape = kinematic_flow.rollout_shape;
            const frame_width: usize = kinematic_flow.frame_width;
            const block_floats: usize = @as(usize, shape.rollouts) * frame_width;
            const most_floats: usize = kinematic_flow.rolloutNoiseFloats();
            const fits: bool = out_noise.len % block_floats == 0 and out_noise.len <= most_floats;
            assertf(fits, @src(), "{d} numbers of noise in blocks of {d}, at most {d}", .{
                out_noise.len,
                block_floats,
                kinematic_flow.rolloutNoiseFloats(),
            });
            const block_count: usize = out_noise.len / block_floats;
            if (block_count == 0) {
                return;
            }
            for (0..shape.rollouts) |rollout| {
                const rollout_at: usize = rollout * frame_width;
                const first: []f32 = out_noise[rollout_at..][0..frame_width];
                for (first) |*number| {
                    number.* = random.floatNorm(f32);
                }
                for (1..block_count) |block| {
                    const before_at: usize = (block - 1) * block_floats + rollout_at;
                    const now_at: usize = block * block_floats + rollout_at;
                    const now: []f32 = out_noise[now_at..][0..frame_width];
                    @memcpy(now, out_noise[before_at..][0..frame_width]);
                    rollout_noise.advance(random, now);
                }
            }
        }

        /// ONE CHUNK OF EVERY ROLLOUT, recorded on `pipe` (`sampleRollouts`; `sampleHost` is the same for one row, on
        /// the host): chunk `chunk`, its first frame f = 1 + `chunk` x the chunk's frames, sampled from the frame
        /// before it - its points' source from the noise of its frames in the frames' spreads, beside them the frame
        /// before and the goal counted down to frame f (`flow_sample_begin`); the network's Euler steps moving the
        /// points from time 0 to 1 (`flow_sample_step`), each step's velocity guided toward the goal where the settings
        /// ask (`recordSampleVelocity`); then each frame a K-th of the way from the frame before to its projection,
        /// clipped into the data's bounds before the next steps from it (`flow_sample_end`). The chunk's frames land in
        /// the rollouts' room after the frame before.
        fn recordChunk(
            kinematic_flow: Self,
            pipe: *Pipe,
            goals: RolloutGoals,
            chunk: u32,
        ) void {
            const rows: u32 = kinematic_flow.rollout_shape.rollouts;
            const frame_width: u32 = kinematic_flow.frame_width;
            const block_floats: u32 = rows * frame_width;
            const chunk_floats: u32 = rows * kinematic_flow.chunkWidth();
            const chunk_frames: u32 = kinematic_flow.settings.chunk_frames;
            const network: kit_mlp.KitSkipNetwork = kinematic_flow.network;
            const input_width: u32 = inputWidth(frame_width, chunk_frames);
            const steps: u32 = kinematic_flow.settings.euler_steps;
            const step_share: f32 = 1 / _f32(steps);
            const first_frame: u32 = 1 + chunk * chunk_frames;
            const noise_at: u32 = kinematic_flow.rollout_noise_at + (first_frame - 1) * block_floats;
            const previous_at: u32 = kinematic_flow.rollout_frames_at + (first_frame - 1) * block_floats;
            const points_at: u32 = kinematic_flow.rollout_frames_at + first_frame * block_floats;
            pipe.params = .{
                .rows = rows,
                .in_dim = frame_width,
                .x_off = noise_at,
                .z_off = previous_at,
                .u_off = points_at,
                .l_off = kinematic_flow.spreads_at,
                .y_off = kinematic_flow.input_rows_at,
                .stride = input_width,
                .flow_time = 0,
                .flow_goal_off = kinematic_flow.rollout_goals_at,
                .flow_goal_elapsed = goals.elapsedAt(first_frame),
            };
            kinematic_flow.setForm(pipe);
            pipe.run("flow_sample_begin", chunk_floats);
            // The goal after the chunk's points and the condition, a frame (`flow_sample_begin`'s row).
            const goal_column: u32 = chunk_frames * frame_width + frame_width;
            var step: u32 = 0;
            while (step < steps) : (step += 1) {
                recordSampleVelocity(
                    M,
                    pipe,
                    network,
                    rows,
                    kinematic_flow.input_rows_at,
                    input_width,
                    goal_column,
                    goal_width,
                    kinematic_flow.zero_goal_at,
                    kinematic_flow.settings.passGuidance(),
                );
                const next_time: f32 = _f32(step + 1) * step_share;
                pipe.params = .{
                    .rows = rows,
                    .in_dim = frame_width,
                    .y_off = kinematic_flow.input_rows_at,
                    .stride = input_width,
                    .z_off = network.outputs_at,
                    .u_off = points_at,
                    .l_off = kinematic_flow.spreads_at,
                    .flow_step = step_share,
                    .flow_time = next_time,
                };
                kinematic_flow.setForm(pipe);
                pipe.run("flow_sample_step", chunk_floats);
            }
            pipe.params = .{
                .rows = rows,
                .in_dim = frame_width,
                .z_off = previous_at,
                .u_off = points_at,
                .l_off = kinematic_flow.bounds_at,
            };
            kinematic_flow.setForm(pipe);
            pipe.run("flow_sample_end", block_floats);
        }

        /// THE ROLLOUTS SAMPLED ON THE DEVICE, side by side (this file's head): `rollout_shape.rollouts` rollouts from
        /// `starts` (a normalised frame each, rollout after rollout), every later chunk of frames sampled from the
        /// frame before it (`recordChunk`) - its points' source from `noise` (`drawRolloutNoise`'s), the network's
        /// Euler steps, each frame a K-th of the way to its projection from the frame before and clipped - its last
        /// frame fed back as the next chunk's condition, a recording a chunk. Each rollout's goal is its own
        /// (`goals`): a countdown to its rise from the start's, run on by a frame's share at each frame - a chunk whose
        /// first frame is f asks for the rise f steps sooner than the start, never sooner than now - or none, the free
        /// flow. The frames stay in the rollouts' room (`rollout_frames_at`: [frame][rollout][number], frame 0 the
        /// starts), where a decoder reads them (`PoseAutoencoder.decodeRows`), and are read back once, at the end,
        /// into `out_frames` - `rolloutFramesFloats` for every frame of the shape, or fewer blocks for the rollouts'
        /// first frames alone - `noise` holding `rolloutNoiseFloatsFor` that many frames. Memory: the twin's snapshot
        /// with `gpa`, freed before the return.
        pub fn sampleRollouts(
            kinematic_flow: Self,
            gpa: Allocator,
            pipe: *Pipe,
            starts: []const f32,
            goals: RolloutGoals,
            noise: []const f32,
            out_frames: []f32,
        ) !void {
            const shape: RolloutShape = kinematic_flow.rollout_shape;
            const frame_width: u32 = kinematic_flow.frame_width;
            const block_floats: u32 = shape.rollouts * frame_width;
            assertf(starts.len == block_floats, @src(), "{d} numbers of starts for {d}", .{ starts.len, block_floats });
            const goal_floats: usize = @as(usize, shape.rollouts) * goal_width;
            assertf(goals.starts.len == goal_floats, @src(), "{d} numbers of goals for {d} rollouts", .{
                goals.starts.len,
                shape.rollouts,
            });
            const frame_count: usize = out_frames.len / block_floats;
            const frames_fit: bool = out_frames.len % block_floats == 0 and frame_count >= 1 and
                frame_count <= shape.frames;
            assertf(frames_fit, @src(), "{d} numbers of frames in blocks of {d}, at most {d} frames", .{
                out_frames.len,
                block_floats,
                shape.frames,
            });
            const noise_floats: usize = kinematic_flow.rolloutNoiseFloatsFor(@intCast(frame_count));
            assertf(noise.len == noise_floats, @src(), "{d} numbers of noise for {d} frames, {d} wanted", .{
                noise.len,
                frame_count,
                noise_floats,
            });
            pipe.uploadAt(.acts, kinematic_flow.rollout_noise_at, noise);
            pipe.uploadAt(.acts, kinematic_flow.rollout_frames_at, starts);
            // Chunk after chunk, a recording each, each from the frame before its first; the last may make frames
            // past the asked (`rolloutChunks`). The goals written before the first, and again before any chunk whose
            // first frame asks a rollout another state (`RolloutGoals.startsAt`).
            var chunk_goals: ChunkGoals = try .init(gpa, goal_floats);
            defer chunk_goals.deinit(gpa);
            const chunk_frames: u32 = kinematic_flow.settings.chunk_frames;
            const chunk_count: u32 = rolloutChunks(@intCast(frame_count), chunk_frames);
            for (0..chunk_count) |chunk_index| {
                const chunk: u32 = @intCast(chunk_index);
                if (chunk_goals.changedFor(goals, 1 + chunk * chunk_frames)) |changed| {
                    pipe.uploadAt(.acts, kinematic_flow.rollout_goals_at, changed);
                }
                pipe.beginRecording();
                kinematic_flow.recordChunk(pipe, goals, chunk);
                pipe.submitRecording();
            }
            const frames_floats: u32 = @intCast(out_frames.len);
            const frames_at: u32 = kinematic_flow.rollout_frames_at;
            var request: Pipe.RangeRequest(.acts) = try pipe.requestRange(gpa, .acts, frames_at, frames_floats);
            request.wait(out_frames);
        }

        /// THE HOST's ROOM FOR A CHUNK's SAMPLE (`sampleHost`): one input row, one velocity and the free one a guided
        /// step reads beside it, the chunk's points, the network's own scratch. Its slices are allocated by `init` from
        /// `gpa` and freed by `deinit`.
        pub const SampleScratch = struct {
            input: []f32,
            velocity: []f32,
            free_velocity: []f32,
            points: []f32,
            network: kit_mlp.KitSkipNetwork.HostScratch,

            pub fn init(gpa: Allocator, kinematic_flow: Self) !SampleScratch {
                const chunk_frames: u32 = kinematic_flow.settings.chunk_frames;
                const input: []f32 = try gpa.alloc(f32, inputWidth(kinematic_flow.frame_width, chunk_frames));
                errdefer gpa.free(input);
                const velocity: []f32 = try gpa.alloc(f32, kinematic_flow.chunkWidth());
                errdefer gpa.free(velocity);
                const free_velocity: []f32 = try gpa.alloc(f32, kinematic_flow.chunkWidth());
                errdefer gpa.free(free_velocity);
                const points: []f32 = try gpa.alloc(f32, kinematic_flow.chunkWidth());
                errdefer gpa.free(points);
                const network: kit_mlp.KitSkipNetwork.HostScratch = try .init(gpa, kinematic_flow.network.shape);
                const scratch: SampleScratch = .{
                    .input = input,
                    .velocity = velocity,
                    .free_velocity = free_velocity,
                    .points = points,
                    .network = network,
                };
                return scratch;
            }

            pub fn deinit(scratch: *SampleScratch, gpa: Allocator) void {
                scratch.network.deinit(gpa);
                gpa.free(scratch.points);
                gpa.free(scratch.free_velocity);
                gpa.free(scratch.velocity);
                gpa.free(scratch.input);
                scratch.* = undefined;
            }
        };

        /// ONE CHUNK SAMPLED ON THE HOST (this file's head) - the device's chunk (`recordChunk`) for one row,
        /// transcribed: from `noise` - N(0, I), the chunk's frames one after another - scaled by `spreads` (a frame's),
        /// the flow's Euler steps for the condition `previous` (the frame before, normalised) and the chunk's rise goal
        /// `goal` (`goal_width` numbers: its countdown at the chunk's first frame and its mask, `RolloutGoals.goalAt`),
        /// on the weights `host_params` (laid out as the kit's, `readWeights`); then each frame a K-th of the way from
        /// the frame before to its projection, clipped into [`lowest`, `highest`] before the next steps from it - into
        /// `out_frames`, the chunk's frames one after another.
        pub fn sampleHost(
            kinematic_flow: Self,
            host_params: []const f32,
            previous: []const f32,
            goal: []const f32,
            noise: []const f32,
            spreads: []const f32,
            lowest: []const f32,
            highest: []const f32,
            scratch: SampleScratch,
            out_frames: []f32,
        ) void {
            const frame_width: usize = kinematic_flow.frame_width;
            const chunk_frames: usize = kinematic_flow.settings.chunk_frames;
            const chunk_width: usize = chunk_frames * frame_width;
            assertf(goal.len == goal_width, @src(), "a goal of {d} numbers, the flow's {d}", .{ goal.len, goal_width });
            assertf(noise.len == chunk_width and out_frames.len == chunk_width, @src(), "{d}, {d} for {d}", .{
                noise.len,
                out_frames.len,
                chunk_width,
            });
            const steps: u32 = kinematic_flow.settings.euler_steps;
            const step_share: f32 = 1 / _f32(steps);
            for (scratch.points, noise, 0..) |*point, draw, number| {
                point.* = spreads[number % frame_width] * draw;
            }
            // The condition beside the chunk's points, then the goal, as the training rows are laid; the time after.
            const goal_column: usize = chunk_width + frame_width;
            @memcpy(scratch.input[chunk_width..][0..frame_width], previous);
            @memcpy(scratch.input[goal_column..][0..goal_width], goal);
            const time_column: usize = goal_column + goal_width;
            const guidance: f32 = kinematic_flow.settings.passGuidance();
            for (0..steps) |step| {
                const time: f32 = _f32(step) * step_share;
                const path_scale: f32 = pathScaleHost(kinematic_flow.settings.path_scaling, time);
                for (scratch.input[0..chunk_width], scratch.points) |*read, point| {
                    read.* = path_scale * point;
                }
                scratch.input[time_column] = time;
                sampleVelocityHost(
                    kinematic_flow.network,
                    host_params,
                    scratch.input,
                    goal_column,
                    goal_width,
                    guidance,
                    scratch.network,
                    scratch.free_velocity,
                    scratch.velocity,
                );
                for (scratch.points, scratch.velocity, 0..) |*point, velocity, number| {
                    point.* += step_share * spreads[number % frame_width] * velocity;
                }
            }
            // Each frame a K-th of the way to its projection from the frame before, clipped.
            const projection: f32 = _f32(kinematic_flow.settings.projection_frames);
            const projection_share: f32 = 1 / projection;
            const kept_share: f32 = 1 - projection_share;
            for (0..frame_width) |column| {
                var frame_value: f32 = previous[column];
                for (0..chunk_frames) |chunk_frame| {
                    const number: usize = chunk_frame * frame_width + column;
                    const stepped: f32 = projection_share * scratch.points[number] + kept_share * frame_value;
                    frame_value = clamp(stepped, lowest[column], highest[column]);
                    out_frames[number] = frame_value;
                }
            }
        }
    };
}

// ------------------------------------------------------------------------------------------------------------------
// THE CHUNK CODE: A CHUNK OF FRAMES IN ONE SMALL CODE, AND A FLOW OVER THE CODES
// ------------------------------------------------------------------------------------------------------------------

/// THE SPACE A FLOW DRAWS IN (this file's head): a latent for each frame, drawn from the latent of the frame before -
/// the reference's (`PoseAutoencoder`, `KinematicFlow`); or a code for each chunk, drawn after the frame before the
/// chunk as it is (`ChunkAutoencoder`, `ChunkCodeFlow`).
pub const FlowSpace = enum { frame_latent, chunk_code };

/// A CODE WRITTEN BY HAND (`motion_code.MotionCode`), as the kit is told of it: how many cosines its numbers are sums
/// with, and how many of its last numbers are the lengths of others.
pub const CodeByHand = struct { cosines: u32, sizes: u32 };

/// ONE OF ITS NUMBERS THAT IS A SUM, as the kernels read it (`zn_mlp.code_cosines`): over a chunk, one of a frame's
/// normalised numbers, `column` - or, where `changes` is 1 and not 0, how much it changed since the frame before -
/// times the cosine `cosine`, all of it times `factor`, and `bias` more. The first three are exact integers.
const CodeRow = extern struct {
    column: f32,
    cosine: f32,
    changes: f32,
    factor: f32,
    bias: f32,

    fn floatsOf(rows: []const CodeRow) []const f32 {
        const floats: [*]const f32 = @ptrCast(rows.ptr);
        return floats[0 .. rows.len * (@sizeOf(CodeRow) / @sizeOf(f32))];
    }
};

/// AND ONE THAT IS THE LENGTH OF OTHERS, as the kernels read it (`zn_mlp.code_sizes`): of the `count` numbers from
/// `first`, all together, times `weight`. The two counts are exact integers.
const CodeSize = extern struct {
    first: f32,
    count: f32,
    weight: f32,

    fn floatsOf(sizes: []const CodeSize) []const f32 {
        const floats: [*]const f32 = @ptrCast(sizes.ptr);
        return floats[0 .. sizes.len * (@sizeOf(CodeSize) / @sizeOf(f32))];
    }
};

/// HOW THE CHUNK AUTOENCODER IS SHAPED AND TRAINED (`ChunkAutoencoder`, this file's head, "THE CHUNK CODE"): a window
/// of a frame x_0 and the `chunk_frames` frames after it, the chunk compressed into a code of `code_width` numbers
/// given the frame before it:
///
///     the encoder     [x_0 | x_1 .. x_C] -> `hidden_layers` of `hidden_width` ELU -> the code
///     the decoder     [x_0 | code] -> `hidden_layers` of `hidden_width` ELU -> d_1 .. d_C, frame k rebuilt as the
///                     change from x_0 in the spreads' units: x'_k = x_0 + s d_k
///     the batch       `batch_windows` windows a step, each at a random speed as the pose autoencoder's pairs are
///     the loss        3 mean(w |x'_k - x_k|) + 15 mean(w |(x'_k - x'_(k-1)) - (x_k - x_(k-1))|)  + 0.01 mean|code|
///                     the frames,             their changes from frame to frame, x'_0 = x_0       the code small
///     the steps       `training_steps`, the rate 1e-3 linear to zero - a run with a budget in hours fixes the count
///                     from its first updates' time; AdamW with AMSGrad, its weight decay 0.01
///
/// The pose autoencoder's losses, weights and optimiser (the reference's) over a chunk, with the code's own small L1.
/// The decoder is given x_0 itself, so the code holds only what x_0 does not already say - where the motion goes
/// next - and a chunk starts exactly where the frame before it is, whatever pose that is: no frame of it is ever
/// encoded alone. DART's motion primitive (Zhao, Li and Tang 2024: a history of two frames, eight frames after them,
/// a code of 256) is the same split, its networks transformers and its code a variational one; here the history is
/// one frame, the pose vector holding its velocities already.
///
/// A CODE WRITTEN BY HAND, `by_hand`, is no network's: its numbers are sums and lengths that two kernels take of a
/// window (`CodeRow`, `CodeSize`), and one plain layer whose weights are given reads it back (`uploadByHand`). Nothing
/// of it is trained, and the layers' counts and widths are not looked at.
pub const ChunkCodeSettings = struct {
    code_width: u32 = 128,
    chunk_frames: u32 = 8,
    hidden_width: u32 = 1024,
    hidden_layers: u32 = 2,
    batch_windows: u32 = 1024,
    training_steps: u32 = 500_000,
    learning_rate: f32 = 1.0e-3,
    weight_decay: f32 = 0.01,
    frame_weight: f32 = 3,
    frame_change_weight: f32 = 15,
    code_weight: f32 = 0.01,
    seed: u32 = 2,
    by_hand: ?CodeByHand = null,

    /// These settings for a code written by hand: its frames, its width, and what it is made of.
    pub fn ofCode(settings: ChunkCodeSettings, code: MotionCode) ChunkCodeSettings {
        var of_code: ChunkCodeSettings = settings;
        of_code.chunk_frames = @intCast(code.chunk_frames);
        of_code.code_width = @intCast(code.width());
        of_code.by_hand = .{
            .cosines = @intCast(code.cosines.values.len / code.chunk_frames),
            .sizes = @intCast(code.sizes.len),
        };
        return of_code;
    }

    /// The learning rate at update `update` (from 1): linear to zero over `training_steps` (`linearRate`).
    pub fn rateAt(settings: ChunkCodeSettings, update: u32) f32 {
        return linearRate(settings.learning_rate, settings.training_steps, update);
    }

    /// The numbers of a window's row, the encoder's input: the frame before and the chunk, `pose_width` a frame.
    pub fn windowWidth(settings: ChunkCodeSettings, pose_width: u32) u32 {
        return (settings.chunk_frames + 1) * pose_width;
    }

    /// The numbers of a chunk, the decoder's output.
    pub fn chunkWidth(settings: ChunkCodeSettings, pose_width: u32) u32 {
        return settings.chunk_frames * pose_width;
    }

    /// The numbers of the decoder's input row: the frame before, then the code.
    pub fn decoderInputWidth(settings: ChunkCodeSettings, pose_width: u32) u32 {
        return pose_width + settings.code_width;
    }
};

/// THE CHUNK AUTOENCODER over kernel module `M` (`ChunkCodeSettings`): its two networks' places in the kit, their
/// passes and optimiser, the normalised frames table and the pose's numbers resident in the activations, a batch's
/// windows and their rows, the codes' statistics, the gradients and the loss's slot. Reserved in the layout `init` is
/// handed; every offset's memory is the pipe's own.
pub fn ChunkAutoencoder(comptime M: type) type {
    return struct {
        const Self = @This();
        pub const Network = kit_mlp.KitNetwork(M);
        pub const Pipe = compute_host.Compute(M);

        settings: ChunkCodeSettings,
        pose_width: u32,
        frame_count: u32,
        /// Rows of the frames' table after the examples', kept free for frames made later (`rebuildSpareRows`).
        spare_rows: u32,
        encoder: Network,
        decoder: Network,
        /// The networks' passes over a batch's windows, `batch_windows` rows each: the encoder's a fit (its inputs
        /// are data, wanting no gradient), the decoder's forward and back (the code's gradient is the decoder's at its
        /// inputs). The same passes encode the windows for the codes' statistics (`encodeWindows`) and for the code
        /// flow's batches (`recordTimescaledCodes`), and decode the flow's samples (`recordDecodeChunk`).
        encoder_pass: Network.Application,
        decoder_pass: Network.Application,
        /// AdamW over both networks: the encoder's parameters, then the decoder's.
        optimizer: kit_mlp.KitAdamW,
        /// In acts: every frame's normalised pose, frame after frame; every number's spread, its weight, its reading at
        /// another speed and, for a velocity, its offset over its scale (`PoseAutoencoder.writeTimescaleReadings`);
        /// the batch's windows (`TimescaledWindow`) and their rows, a window one row [x_0 | x_1 .. x_C]
        /// (`recordWindowRows`) - the encoder's inputs; the decoder's input rows, [x_0 | code].
        frames_at: u32,
        spreads_at: u32,
        weights_at: u32,
        readings_at: u32,
        velocity_offsets_at: u32,
        windows_at: u32,
        window_rows_at: u32,
        decoder_inputs_at: u32,
        /// In acts: the takes' own range of every number of the pose, its lowest then its highest
        /// (`uploadPoseStatistics`) - what a sampled chunk's frames are clipped into (`recordDecodeChunk`;
        /// robotgpu_plan.md K3).
        pose_bounds_at: u32,
        /// In acts: the codes' statistics (`uploadCodeStatistics`) - each number's scale and offset, which a normalised
        /// code is un-normalised by before the decoder reads it; one over each scale and minus each offset over its
        /// scale, which normalise a code as the encoder writes it.
        code_scales_at: u32,
        code_offsets_at: u32,
        normalising_scales_at: u32,
        normalising_offsets_at: u32,
        /// In acts, of a code written by hand (`uploadByHand`): what its numbers are sums of (`CodeRow`), the cosines
        /// they are taken with, [cosine][frame], and what its sizes are the lengths of (`CodeSize`).
        code_rows_at: u32,
        cosines_at: u32,
        sizes_at: u32,
        /// In dacts: the gradient at the decoder's outputs; each (window, number)'s share of the loss, the chunk's
        /// numbers then the code's - what the log's loss is summed from; the gradient at the encoder's outputs.
        reconstruction_gradient_at: u32,
        terms_at: u32,
        code_gradient_at: u32,
        /// In params: the last batch's loss, for the log, and the statistic's room.
        loss_at: u32,
        loss_partials: kit_mlp.StatisticPartials,
        /// Updates taken so far.
        updates: u32 = 0,
        /// The spring a pushed window's push eases away by, a frame's share of it (`FunnelSettings.frameRate`, the
        /// kernels' `timescale_push_rate`): set by a trainer whose batches are pushed (`Funnel`); 0 where none is.
        push_rate: f32 = 0,

        comptime {
            if (@sizeOf(TimescaledWindow) != M.timescale_window_floats * @sizeOf(f32)) {
                @compileError("the kernels' window at another speed and the host's are of different widths");
            }
        }

        /// The chunk autoencoder's regions for `frame_count` frames of `pose_width` numbers, shaped and trained as
        /// `settings` says - reserved in `layout`. Memory: the networks' layer lists, the hidden widths and the
        /// passes' region lists in `arena`.
        pub fn init(
            arena: Allocator,
            layout: *kit_mlp.KitLayout,
            frame_count: u32,
            pose_width: u32,
            settings: ChunkCodeSettings,
        ) !Self {
            return initWithSpareRows(arena, layout, frame_count, 0, pose_width, settings);
        }

        /// As `init`, with room for `spare_rows` frames more after the table's.
        pub fn initWithSpareRows(
            arena: Allocator,
            layout: *kit_mlp.KitLayout,
            frame_count: u32,
            spare_rows: u32,
            pose_width: u32,
            settings: ChunkCodeSettings,
        ) !Self {
            const by_hand: CodeByHand = settings.by_hand orelse .{ .cosines = 0, .sizes = 0 };
            const is_by_hand: bool = settings.by_hand != null;
            const has_its_layers: bool = settings.hidden_layers >= 1 and settings.hidden_width >= 1;
            const shape_is_valid: bool = settings.chunk_frames >= 1 and settings.code_width > by_hand.sizes and
                settings.batch_windows >= 1 and (is_by_hand or has_its_layers);
            assertf(shape_is_valid, @src(), "a chunk of {d}, a code of {d} and {d}, {d} layers of {d}, {d} windows", .{
                settings.chunk_frames,
                settings.code_width,
                by_hand.sizes,
                settings.hidden_layers,
                settings.hidden_width,
                settings.batch_windows,
            });
            const code_width: u32 = settings.code_width;
            const window_width: u32 = settings.windowWidth(pose_width);
            const chunk_width: u32 = settings.chunkWidth(pose_width);
            const decoder_input_width: u32 = settings.decoderInputWidth(pose_width);
            const hidden_widths: []u32 = try arena.alloc(u32, if (is_by_hand) 0 else settings.hidden_layers);
            @memset(hidden_widths, settings.hidden_width);
            // A code written by hand has no encoder. What stands for it never runs: its outputs are the codes' room.
            const encoder_input_width: u32 = if (is_by_hand) 1 else window_width;
            const encoder: Network =
                try .initDense(arena, layout, encoder_input_width, hidden_widths, code_width, .elu);
            const decoder: Network =
                try .initDense(arena, layout, decoder_input_width, hidden_widths, chunk_width, .elu);
            const params_start: u32 = encoder.paramsStart();
            const params_count: u32 = decoder.paramsEnd() - params_start;
            const optimizer: kit_mlp.KitAdamW = .reserve(layout, params_start, params_count);
            const rows: u32 = settings.batch_windows;
            const encoder_pass: Network.Application = try encoder.fitApplication(arena, layout, rows);
            const decoder_pass: Network.Application = try decoder.application(arena, layout, rows);
            const frames_at: u32 = layout.reserveActs((frame_count + spare_rows) * pose_width);
            const spreads_at: u32 = layout.reserveActs(pose_width);
            const weights_at: u32 = layout.reserveActs(pose_width);
            const readings_at: u32 = layout.reserveActs(pose_width);
            const velocity_offsets_at: u32 = layout.reserveActs(pose_width);
            const window_floats: u32 = @sizeOf(TimescaledWindow) / @sizeOf(f32);
            const windows_at: u32 = layout.reserveActs(rows * window_floats);
            const window_rows_at: u32 = layout.reserveActs(rows * window_width);
            const decoder_inputs_at: u32 = layout.reserveActs(rows * decoder_input_width);
            const pose_bounds_at: u32 = layout.reserveActs(2 * pose_width);
            const code_scales_at: u32 = layout.reserveActs(code_width);
            const code_offsets_at: u32 = layout.reserveActs(code_width);
            const normalising_scales_at: u32 = layout.reserveActs(code_width);
            const normalising_offsets_at: u32 = layout.reserveActs(code_width);
            const sum_count: u32 = if (is_by_hand) code_width - by_hand.sizes else 0;
            const code_rows_at: u32 = layout.reserveActs(sum_count * (@sizeOf(CodeRow) / @sizeOf(f32)));
            const cosines_at: u32 = layout.reserveActs(by_hand.cosines * settings.chunk_frames);
            const sizes_at: u32 = layout.reserveActs(by_hand.sizes * (@sizeOf(CodeSize) / @sizeOf(f32)));
            const reconstruction_gradient_at: u32 = layout.reserveDacts(rows * chunk_width);
            const terms_at: u32 = layout.reserveDacts(rows * (chunk_width + code_width));
            const code_gradient_at: u32 = layout.reserveDacts(rows * code_width);
            const loss_at: u32 = layout.reserveParams(1);
            // Room for a thousand chunks' sums, as the other networks' losses have.
            const partial_floats: u32 = 1024;
            const partials_at: u32 = layout.reserveParams(partial_floats);
            const autoencoder: Self = .{
                .settings = settings,
                .pose_width = pose_width,
                .frame_count = frame_count,
                .spare_rows = spare_rows,
                .encoder = encoder,
                .decoder = decoder,
                .encoder_pass = encoder_pass,
                .decoder_pass = decoder_pass,
                .optimizer = optimizer,
                .frames_at = frames_at,
                .spreads_at = spreads_at,
                .weights_at = weights_at,
                .readings_at = readings_at,
                .velocity_offsets_at = velocity_offsets_at,
                .windows_at = windows_at,
                .window_rows_at = window_rows_at,
                .decoder_inputs_at = decoder_inputs_at,
                .pose_bounds_at = pose_bounds_at,
                .code_scales_at = code_scales_at,
                .code_offsets_at = code_offsets_at,
                .normalising_scales_at = normalising_scales_at,
                .normalising_offsets_at = normalising_offsets_at,
                .code_rows_at = code_rows_at,
                .cosines_at = cosines_at,
                .sizes_at = sizes_at,
                .reconstruction_gradient_at = reconstruction_gradient_at,
                .terms_at = terms_at,
                .code_gradient_at = code_gradient_at,
                .loss_at = loss_at,
                .loss_partials = .{ .at = partials_at, .floats = partial_floats },
            };
            return autoencoder;
        }

        /// THE START, onto `pipe`: both networks' first weights drawn from the settings' seed as PyTorch draws them
        /// (`kit_mlp.KitNetwork.writePytorchParams`); the optimiser's moments zero, AMSGrad's largest among them;
        /// every frame of `normalised_frames` (the examples' table) and the pose's numbers - its statistics
        /// (`statistics`) and weights (`weights`, `character_flow.writePoseWeights`) - into the activations
        /// (`uploadPoseStatistics`). The update count starts again. Scratch from `gpa`, freed before the return.
        pub fn upload(
            autoencoder: *Self,
            gpa: Allocator,
            pipe: *Pipe,
            normalised_frames: []const f32,
            statistics: character_flow.PoseStatistics,
            weights: []const f32,
        ) !void {
            const frame_floats: usize = @as(usize, autoencoder.frame_count) * autoencoder.pose_width;
            assertf(normalised_frames.len == frame_floats, @src(), "{d} numbers for {d} frames of {d}", .{
                normalised_frames.len,
                autoencoder.frame_count,
                autoencoder.pose_width,
            });
            const params_start: u32 = autoencoder.encoder.paramsStart();
            const params_end: u32 = autoencoder.decoder.paramsEnd();
            const host_params: []f32 = try gpa.alloc(f32, params_end);
            defer gpa.free(host_params);
            var generator: Random.DefaultPrng = .init(autoencoder.settings.seed);
            const random: Random = generator.random();
            autoencoder.encoder.writePytorchParams(random, host_params);
            autoencoder.decoder.writePytorchParams(random, host_params);
            const own_params: []f32 = host_params[params_start..params_end];
            pipe.uploadAt(.params, params_start, own_params);
            @memset(own_params, 0);
            pipe.uploadAt(.adam_m, params_start, own_params);
            pipe.uploadAt(.adam_v, params_start, own_params);
            pipe.uploadAt(.acts, autoencoder.optimizer.largest_second_moments_at, own_params);
            autoencoder.uploadFrames(pipe, 0, normalised_frames);
            try autoencoder.uploadPoseStatistics(gpa, pipe, statistics, weights);
            autoencoder.updates = 0;
        }

        /// THE EXAMPLES' ROWS FROM `first_row` ON, onto `pipe`: whole frames, normalised as the others are. A lesson
        /// whose last rows are given anew goes on with them.
        pub fn uploadFrames(
            autoencoder: Self,
            pipe: *Pipe,
            first_row: usize,
            normalised_frames: []const f32,
        ) void {
            const pose_width: usize = autoencoder.pose_width;
            const row_count: usize = normalised_frames.len / pose_width;
            const fits: bool = row_count * pose_width == normalised_frames.len and
                first_row + row_count <= autoencoder.frame_count;
            assertf(fits, @src(), "{d} numbers from row {d} of {d}, frames of {d}", .{
                normalised_frames.len,
                first_row,
                autoencoder.frame_count,
                pose_width,
            });
            pipe.uploadAt(.acts, autoencoder.frames_at + first_row * pose_width, normalised_frames);
        }

        /// THE POSE's NUMBERS BESIDE THE WEIGHTS, onto `pipe`: every number's spread - what a decoded change is
        /// multiplied by - its weight in the losses, how the data at another speed reads it
        /// (`PoseAutoencoder.writeTimescaleReadings`), and the takes' own range of it, which a sampled chunk's frames
        /// are clipped into (`pose_bounds_at`, K3). `upload` writes them with the start; an autoencoder given its
        /// weights from a file to decode alone needs them and nothing else. Scratch from `gpa`, freed before the
        /// return.
        pub fn uploadPoseStatistics(
            autoencoder: Self,
            gpa: Allocator,
            pipe: *Pipe,
            statistics: character_flow.PoseStatistics,
            weights: []const f32,
        ) !void {
            const pose_width: usize = autoencoder.pose_width;
            const spreads: []const f32 = statistics.spreads;
            assertf(spreads.len == pose_width and weights.len == pose_width, @src(), "{d} spreads, {d} weights", .{
                spreads.len,
                weights.len,
            });
            const bounds_fit: bool = statistics.lowest.len == pose_width and statistics.highest.len == pose_width;
            assertf(bounds_fit, @src(), "{d} lowest and {d} highest for {d} numbers", .{
                statistics.lowest.len,
                statistics.highest.len,
                pose_width,
            });
            const readings: []f32 = try gpa.alloc(f32, pose_width);
            defer gpa.free(readings);
            const velocity_offsets: []f32 = try gpa.alloc(f32, pose_width);
            defer gpa.free(velocity_offsets);
            PoseAutoencoder(M).writeTimescaleReadings(statistics, readings, velocity_offsets);
            pipe.uploadAt(.acts, autoencoder.spreads_at, spreads);
            pipe.uploadAt(.acts, autoencoder.weights_at, weights);
            pipe.uploadAt(.acts, autoencoder.readings_at, readings);
            pipe.uploadAt(.acts, autoencoder.velocity_offsets_at, velocity_offsets);
            pipe.uploadAt(.acts, autoencoder.pose_bounds_at, statistics.lowest);
            pipe.uploadAt(.acts, autoencoder.pose_bounds_at + autoencoder.pose_width, statistics.highest);
        }

        /// WINDOWS' ROWS AT THEIR SPEEDS, recorded onto `pipe` in the caller's recording (`timescale_rows`, window by
        /// window): of the windows at acts `windows_at` (`TimescaledWindow`), the `window_count` from window
        /// `first_window`, each one row of its frame before and its chunk, [x_0 | x_1 .. x_C], read from the frames'
        /// table with every number's reading (`uploadPoseStatistics`), packed from acts `out_rows_at` - a pushed
        /// window's frames with its push, eased away at `push_rate` (`Funnel`). A window at the data's speed, unpushed,
        /// is its table rows laid side by side.
        pub fn recordWindowRows(
            autoencoder: Self,
            pipe: *Pipe,
            windows_at: u32,
            first_window: u32,
            window_count: u32,
            out_rows_at: u32,
        ) void {
            const pose_width: u32 = autoencoder.pose_width;
            const window_frames: u32 = autoencoder.settings.chunk_frames + 1;
            const frame_rows: u32 = window_count * window_frames;
            pipe.params = .{
                .rows = frame_rows,
                .in_dim = pose_width,
                .x_off = autoencoder.frames_at,
                .t_off = windows_at,
                .u_off = autoencoder.readings_at,
                .l_off = autoencoder.velocity_offsets_at,
                .y_off = out_rows_at,
                .timescale_first_row = first_window * window_frames,
                .timescale_window_frames = window_frames,
                .timescale_push_rate = autoencoder.push_rate,
            };
            pipe.run("timescale_rows", frame_rows * pose_width);
        }

        /// THE DECODER's INPUT ROWS FROM A BATCH's WINDOWS, recorded onto `pipe` in the caller's recording: each
        /// window's frame before, x_0 - the first `pose_width` numbers of its row at acts `window_rows_at` - and its
        /// code, the encoder's outputs, side by side in the decoder's input rows (`decoder_inputs_at`).
        fn recordDecoderInputs(
            autoencoder: Self,
            pipe: *Pipe,
            row_count: u32,
            window_rows_at: u32,
        ) void {
            const pose_width: u32 = autoencoder.pose_width;
            const code_width: u32 = autoencoder.settings.code_width;
            const window_width: u32 = autoencoder.settings.windowWidth(pose_width);
            const decoder_input_width: u32 = autoencoder.settings.decoderInputWidth(pose_width);
            const first_frames: kit_mlp.RowColumns = .{ .offset = window_rows_at, .row_stride = window_width };
            const input_frames: kit_mlp.RowColumns = .packedRows(autoencoder.decoder_inputs_at, decoder_input_width);
            kit_mlp.copyColumns(M, pipe, row_count, pose_width, first_frames, input_frames);
            const codes: kit_mlp.RowColumns = .packedRows(autoencoder.encoder_pass.outputsOffset(), code_width);
            const input_codes: kit_mlp.RowColumns = .{
                .offset = autoencoder.decoder_inputs_at,
                .row_stride = decoder_input_width,
                .first_column = pose_width,
            };
            kit_mlp.copyColumns(M, pipe, row_count, code_width, codes, input_codes);
        }

        /// ONE UPDATE, on `pipe`. `batch_windows` are the batch's windows at their speeds, `batch_windows` of them,
        /// each a frame and the chunk after it - drawn by the caller (`ExampleWindows.drawTimescaled`, its chunk the
        /// settings') and uploaded as they are. Then, in one recording: the windows' rows (`recordWindowRows`)
        /// encoded; each window's x_0 and code given to the decoder; the chunk's losses' gradient at the decoder's
        /// outputs (`chunk_autoencoder_gradient`) and back through the decoder; the code's gradient gathered from the
        /// decoder's at its inputs with the code's own L1 (`chunk_code_gradient`) and back through the encoder;
        /// AdamW's step at the update's rate (`ChunkCodeSettings.rateAt`).
        pub fn trainStep(
            autoencoder: *Self,
            pipe: *Pipe,
            batch_windows: []const TimescaledWindow,
        ) void {
            const settings: ChunkCodeSettings = autoencoder.settings;
            assertf(settings.by_hand == null, @src(), "a code written by hand is never trained", .{});
            const rows: u32 = settings.batch_windows;
            assertf(batch_windows.len == rows, @src(), "{d} windows for a batch of {d}", .{ batch_windows.len, rows });
            pipe.uploadAt(.acts, autoencoder.windows_at, TimescaledWindow.floatsOf(batch_windows));
            autoencoder.updates += 1;
            const update: u32 = autoencoder.updates;
            const pose_width: u32 = autoencoder.pose_width;
            const code_width: u32 = settings.code_width;
            const chunk_width: u32 = settings.chunkWidth(pose_width);
            const decoder_input_width: u32 = settings.decoderInputWidth(pose_width);
            const window_rows_at: u32 = autoencoder.window_rows_at;
            const codes_at: u32 = autoencoder.encoder_pass.outputsOffset();
            const decoded_at: u32 = autoencoder.decoder_pass.outputsOffset();
            const decoder_inputs_gradient_at: u32 = autoencoder.decoder_pass.inputsGradientOffset();
            const reconstruction_gradient_at: u32 = autoencoder.reconstruction_gradient_at;
            pipe.beginRecording();
            autoencoder.recordWindowRows(pipe, autoencoder.windows_at, 0, rows, window_rows_at);
            autoencoder.encoder_pass.forward(pipe, window_rows_at, 0);
            autoencoder.recordDecoderInputs(pipe, rows, window_rows_at);
            autoencoder.decoder_pass.forward(pipe, autoencoder.decoder_inputs_at, 0);
            // The chunk's losses, back through the decoder.
            pipe.params = .{
                .rows = rows,
                .in_dim = pose_width,
                .x_off = window_rows_at,
                .z_off = decoded_at,
                .l_off = autoencoder.spreads_at,
                .u_off = autoencoder.weights_at,
                .dx_off = reconstruction_gradient_at,
                .dy_off = autoencoder.terms_at,
                .autoencoder_value_weight = settings.frame_weight,
                .autoencoder_change_weight = settings.frame_change_weight,
                .flow_chunk_frames = settings.chunk_frames,
            };
            pipe.run("chunk_autoencoder_gradient", rows * chunk_width);
            const decoder_inputs_at: u32 = autoencoder.decoder_inputs_at;
            autoencoder.decoder_pass.backward(pipe, rows, decoder_inputs_at, 0, reconstruction_gradient_at, .overwrite);
            // The code's gradient - the decoder's at its inputs, the code's columns, with the code's own L1 - back
            // through the encoder.
            pipe.params = .{
                .rows = rows,
                .in_dim = code_width,
                .x_off = codes_at,
                .dy_off = decoder_inputs_gradient_at,
                .stride = decoder_input_width,
                .col = pose_width,
                .dx_off = autoencoder.code_gradient_at,
                .autoencoder_value_weight = settings.code_weight,
                .code_terms_off = autoencoder.terms_at + rows * chunk_width,
            };
            pipe.run("chunk_code_gradient", rows * code_width);
            autoencoder.encoder_pass.backward(pipe, rows, window_rows_at, 0, autoencoder.code_gradient_at, .overwrite);
            const adam_settings: kit_mlp.KitAdamW.Settings = .{
                .learning_rate = settings.rateAt(update),
                .weight_decay = settings.weight_decay,
            };
            autoencoder.optimizer.step(M, pipe, adam_settings, update);
            pipe.submitRecording();
        }

        /// THE LAST UPDATE's LOSS, for the log: the shares its two loss kernels left, summed (`stat_sum`) into its
        /// slot (`loss_at`) - recorded after a `trainStep`, read with `readLoss`.
        pub fn recordLoss(autoencoder: Self, pipe: *Pipe) void {
            const settings: ChunkCodeSettings = autoencoder.settings;
            const term_count: u32 = settings.batch_windows * (settings.chunkWidth(autoencoder.pose_width) +
                settings.code_width);
            const inputs: M.Params = .{
                .rows = term_count,
                .x_off = autoencoder.terms_at,
                .stat_off = autoencoder.loss_at,
            };
            kit_mlp.runStatistic(M, pipe, "stat_sum", inputs, autoencoder.loss_partials);
        }

        /// The loss `recordLoss` left, read back and waited for: the three terms' sum. Memory: the twin's snapshot
        /// with `gpa`, freed before the return.
        pub fn readLoss(autoencoder: Self, gpa: Allocator, pipe: *Pipe) !f32 {
            var loss: [1]f32 = undefined;
            var request: Pipe.RangeRequest(.params) = try pipe.requestRange(gpa, .params, autoencoder.loss_at, 1);
            request.wait(&loss);
            return loss[0];
        }

        /// THE TRAINED WEIGHTS of both networks, read back into `out_host_params` - a params array reaching past the
        /// decoder's last - at the networks' own places, so their host passes read them (`KitNetwork.forwardHost`,
        /// `decodeChunkHost`). Memory: the twin's snapshot with `gpa`, freed before the return.
        pub fn readWeights(
            autoencoder: Self,
            gpa: Allocator,
            pipe: *Pipe,
            out_host_params: []f32,
        ) !void {
            const params_start: u32 = autoencoder.encoder.paramsStart();
            const params_end: u32 = autoencoder.decoder.paramsEnd();
            assertf(out_host_params.len >= params_end, @src(), "{d} params, the decoder's end at {d}", .{
                out_host_params.len,
                params_end,
            });
            const count: u32 = params_end - params_start;
            const own_params: []f32 = out_host_params[params_start..params_end];
            var request: Pipe.RangeRequest(.params) = try pipe.requestRange(gpa, .params, params_start, count);
            request.wait(own_params);
        }

        /// How many weights both networks hold, the encoder's then the decoder's: what `readWeights` reads back and
        /// `uploadWeights` takes.
        pub fn weightCount(autoencoder: Self) u32 {
            return autoencoder.decoder.paramsEnd() - autoencoder.encoder.paramsStart();
        }

        /// WHAT THE WEIGHTS ARE LAID OUT FOR, as a file keeps it beside them (`kit_mlp.NetworkFile`): the pose's
        /// width, the chunk's frames, the code's width, the hidden layers' count and width. Weights of another shape
        /// are another autoencoder's.
        pub fn weightShape(autoencoder: Self) [5]u32 {
            const settings: ChunkCodeSettings = autoencoder.settings;
            return .{
                autoencoder.pose_width,
                settings.chunk_frames,
                settings.code_width,
                settings.hidden_layers,
                settings.hidden_width,
            };
        }

        /// WEIGHTS FROM ELSEWHERE in place of the start's - another run's, read from its file: both networks',
        /// `weightCount` numbers, as `readWeights` lays them. After `upload`, which lays the table and the optimiser's
        /// moments; the update count is left as it is.
        pub fn uploadWeights(autoencoder: Self, pipe: *Pipe, weights: []const f32) void {
            const count: u32 = autoencoder.weightCount();
            assertf(weights.len == count, @src(), "{d} weights for an autoencoder of {d}", .{ weights.len, count });
            pipe.uploadAt(.params, autoencoder.encoder.paramsStart(), weights);
        }

        /// A CODE WRITTEN BY HAND PUT ON THE DEVICE (`ChunkCodeSettings.ofCode`), for frames normalised by
        /// `statistics`: what its numbers are sums of and the cosines they are taken with, what its sizes are the
        /// lengths of, and the one layer that reads it back (`MotionCode.writeDecoder`).
        pub fn uploadByHand(
            autoencoder: Self,
            gpa: Allocator,
            pipe: *Pipe,
            code: MotionCode,
            statistics: character_flow.PoseStatistics,
        ) !void {
            const settings: ChunkCodeSettings = autoencoder.settings;
            const is_its_own: bool = std.meta.eql(settings, settings.ofCode(code)) and
                statistics.layout.width() == autoencoder.pose_width;
            assertf(is_its_own, @src(), "a code of {d} numbers and {d} frames, room for one of {d} and {d}", .{
                code.width(),
                code.chunk_frames,
                settings.code_width,
                settings.chunk_frames,
            });
            const rows: []CodeRow = try gpa.alloc(CodeRow, code.rows.len);
            defer gpa.free(rows);
            for (rows, code.rows) |*row, of_code| {
                const sum: MotionCode.Sum = code.sumOf(statistics, of_code);
                row.* = .{
                    .column = _f32(of_code.column),
                    .cosine = _f32(of_code.cosine),
                    .changes = if (of_code.reading == .change) 1 else 0,
                    .factor = sum.factor,
                    .bias = sum.bias,
                };
            }
            const sizes: []CodeSize = try gpa.alloc(CodeSize, code.sizes.len);
            defer gpa.free(sizes);
            for (sizes, code.sizes) |*size, of_code| {
                size.* = .{
                    .first = _f32(of_code.first),
                    .count = _f32(of_code.count),
                    .weight = motion_code.size_weight,
                };
            }
            const chunk_width: usize = settings.chunkWidth(autoencoder.pose_width);
            const weight_count: usize = settings.decoderInputWidth(autoencoder.pose_width) * chunk_width;
            const decoder: []f32 = try gpa.alloc(f32, weight_count + chunk_width);
            defer gpa.free(decoder);
            code.writeDecoder(statistics, decoder[0..weight_count], decoder[weight_count..]);
            pipe.uploadAt(.acts, autoencoder.code_rows_at, CodeRow.floatsOf(rows));
            pipe.uploadAt(.acts, autoencoder.cosines_at, code.cosines.values);
            pipe.uploadAt(.acts, autoencoder.sizes_at, CodeSize.floatsOf(sizes));
            pipe.uploadAt(.params, autoencoder.decoder.paramsStart(), decoder);
        }

        /// THE CODES OF `row_count` WINDOWS, their rows at acts `window_rows_at`, recorded onto `pipe`, where the
        /// encoder's pass leaves its outputs: that pass, or of a code written by hand its sums and then its sizes.
        fn recordEncoded(
            autoencoder: Self,
            pipe: *Pipe,
            row_count: u32,
            window_rows_at: u32,
        ) void {
            const settings: ChunkCodeSettings = autoencoder.settings;
            const by_hand: CodeByHand = settings.by_hand orelse {
                autoencoder.encoder_pass.forwardRows(pipe, row_count, window_rows_at, 0);
                return;
            };
            const codes_at: u32 = autoencoder.encoder_pass.outputsOffset();
            const sum_count: u32 = settings.code_width - by_hand.sizes;
            pipe.params = .{
                .rows = row_count,
                .in_dim = autoencoder.pose_width,
                .out_dim = settings.code_width,
                .count = sum_count,
                .stride = settings.windowWidth(autoencoder.pose_width),
                .flow_chunk_frames = settings.chunk_frames,
                .x_off = window_rows_at,
                .t_off = autoencoder.code_rows_at,
                .u_off = autoencoder.cosines_at,
                .y_off = codes_at,
            };
            pipe.run("code_cosines", row_count * sum_count);
            if (by_hand.sizes == 0) {
                return;
            }
            pipe.params = .{
                .rows = row_count,
                .in_dim = settings.code_width,
                .count = by_hand.sizes,
                .x_off = codes_at,
                .t_off = autoencoder.sizes_at,
            };
            pipe.run("code_sizes", row_count * by_hand.sizes);
        }

        /// WINDOWS AT THE DATA's SPEED ENCODED, for the codes' statistics (`LatentStatistics.ofLatents`): a window
        /// from each of `first_rows` - a table row each, its chunk the rows after it in its range
        /// (`ExampleWindows.eligible`) - through the encoder a pass's windows at a time, each pass's codes read back
        /// into `out_codes` (a code of `code_width` a window, in order). The codes as the encoder writes them, never
        /// normalised. Memory: the windows' scratch and the twin's snapshots with `gpa`, freed before the return.
        pub fn encodeWindows(
            autoencoder: Self,
            gpa: Allocator,
            pipe: *Pipe,
            first_rows: []const u32,
            out_codes: []f32,
        ) !void {
            const code_width: u32 = autoencoder.settings.code_width;
            const window_count: usize = first_rows.len;
            assertf(out_codes.len == window_count * code_width, @src(), "{d} numbers for {d} codes of {d}", .{
                out_codes.len,
                window_count,
                code_width,
            });
            const pass_windows: u32 = autoencoder.settings.batch_windows;
            const host_windows: []TimescaledWindow = try gpa.alloc(TimescaledWindow, pass_windows);
            defer gpa.free(host_windows);
            const codes_at: u32 = autoencoder.encoder_pass.outputsOffset();
            var first_window: usize = 0;
            while (first_window < window_count) : (first_window += pass_windows) {
                const pass_count: u32 = @intCast(@min(pass_windows, window_count - first_window));
                const pass_first_rows: []const u32 = first_rows[first_window..][0..pass_count];
                for (host_windows[0..pass_count], pass_first_rows) |*window, first_row| {
                    window.* = .{ .first_row = _f32(first_row), .speed = 1 };
                }
                const window_floats: []const f32 = TimescaledWindow.floatsOf(host_windows[0..pass_count]);
                pipe.uploadAt(.acts, autoencoder.windows_at, window_floats);
                pipe.beginRecording();
                autoencoder.recordWindowRows(pipe, autoencoder.windows_at, 0, pass_count, autoencoder.window_rows_at);
                autoencoder.recordEncoded(pipe, pass_count, autoencoder.window_rows_at);
                pipe.submitRecording();
                const pass_codes: []f32 = out_codes[first_window * code_width ..][0 .. pass_count * code_width];
                const pass_floats: u32 = pass_count * code_width;
                var request: Pipe.RangeRequest(.acts) = try pipe.requestRange(gpa, .acts, codes_at, pass_floats);
                request.wait(pass_codes);
            }
        }

        /// FRAMES AS THE CODE GIVES THEM BACK, into the table's spare rows, the first after its last frame
        /// (`RebuiltStarts`): of the window at the data's speed from each of `chunk_rows`, encoded and decoded, the
        /// chunk's frame `frame` - from 1, the one after the window's first - as a sampled chunk holds it, x_0 + s d
        /// clipped into the takes' own range. `normalised_frames` is the table and `statistics` its pose's. Memory: a
        /// pass's windows, their decoded chunks and those frames with `gpa`, freed before the return.
        pub fn rebuildSpareRows(
            autoencoder: Self,
            gpa: Allocator,
            pipe: *Pipe,
            normalised_frames: []const f32,
            statistics: character_flow.PoseStatistics,
            chunk_rows: []const u32,
            frame: u32,
        ) !void {
            const settings: ChunkCodeSettings = autoencoder.settings;
            const is_of_the_chunk: bool = frame >= 1 and frame <= settings.chunk_frames;
            const fits: bool = is_of_the_chunk and chunk_rows.len <= autoencoder.spare_rows;
            assertf(fits, @src(), "{d} frames for {d} spare rows, each a chunk of {d}'s frame {d}", .{
                chunk_rows.len,
                autoencoder.spare_rows,
                settings.chunk_frames,
                frame,
            });
            const pose_width: usize = autoencoder.pose_width;
            const chunk_width: usize = settings.chunkWidth(autoencoder.pose_width);
            const pass_windows: u32 = settings.batch_windows;
            const host_windows: []TimescaledWindow = try gpa.alloc(TimescaledWindow, pass_windows);
            defer gpa.free(host_windows);
            const decoded: []f32 = try gpa.alloc(f32, pass_windows * chunk_width);
            defer gpa.free(decoded);
            const rebuilt: []f32 = try gpa.alloc(f32, pass_windows * pose_width);
            defer gpa.free(rebuilt);
            const windows_at: u32 = autoencoder.windows_at;
            const window_rows_at: u32 = autoencoder.window_rows_at;
            const decoded_at: u32 = autoencoder.decoder_pass.outputsOffset();
            const spare_rows_at: usize = autoencoder.frames_at + autoencoder.frame_count * pose_width;
            var first_window: usize = 0;
            while (first_window < chunk_rows.len) : (first_window += pass_windows) {
                const pass_count: u32 = @intCast(@min(pass_windows, chunk_rows.len - first_window));
                const pass_rows: []const u32 = chunk_rows[first_window..][0..pass_count];
                for (host_windows[0..pass_count], pass_rows) |*window, chunk_row| {
                    window.* = .{ .first_row = _f32(chunk_row), .speed = 1 };
                }
                pipe.uploadAt(.acts, windows_at, TimescaledWindow.floatsOf(host_windows[0..pass_count]));
                pipe.beginRecording();
                autoencoder.recordWindowRows(pipe, windows_at, 0, pass_count, window_rows_at);
                autoencoder.recordEncoded(pipe, pass_count, window_rows_at);
                autoencoder.recordDecoderInputs(pipe, pass_count, window_rows_at);
                autoencoder.decoder_pass.forwardRows(pipe, pass_count, autoencoder.decoder_inputs_at, 0);
                pipe.submitRecording();
                const pass_floats: usize = pass_count * chunk_width;
                var request: Pipe.RangeRequest(.acts) =
                    try pipe.requestRange(gpa, .acts, decoded_at, @intCast(pass_floats));
                request.wait(decoded[0..pass_floats]);
                for (pass_rows, 0..) |chunk_row, row| {
                    const before: []const f32 = normalised_frames[chunk_row * pose_width ..][0..pose_width];
                    const change_at: usize = row * chunk_width + (frame - 1) * pose_width;
                    const changes: []const f32 = decoded[change_at..][0..pose_width];
                    const given_back: []f32 = rebuilt[row * pose_width ..][0..pose_width];
                    for (given_back, before, statistics.spreads, changes) |*number, was, spread, change| {
                        number.* = was + spread * change;
                    }
                    statistics.clipNormalised(given_back);
                }
                const put_at: usize = spare_rows_at + first_window * pose_width;
                pipe.uploadAt(.acts, @intCast(put_at), rebuilt[0 .. pass_count * pose_width]);
            }
        }

        /// THE CODES' STATISTICS onto `pipe` (`LatentStatistics.ofLatents` of `encodeWindows`' codes, or 1 and 0 for
        /// an update timed before there are codes): every number's scale, then its offset, for decoding a normalised
        /// code (`recordDecodeChunk`); and one over each scale, then minus each offset over its scale, for the codes of
        /// a batch, normalised as they are encoded (`recordTimescaledCodes`). Scratch from `gpa`, freed before the
        /// return.
        pub fn uploadCodeStatistics(
            autoencoder: Self,
            gpa: Allocator,
            pipe: *Pipe,
            scales: []const f32,
            offsets: []const f32,
        ) !void {
            const code_width: usize = autoencoder.settings.code_width;
            assertf(scales.len == code_width and offsets.len == code_width, @src(), "{d} scales, {d} offsets", .{
                scales.len,
                offsets.len,
            });
            pipe.uploadAt(.acts, autoencoder.code_scales_at, scales);
            pipe.uploadAt(.acts, autoencoder.code_offsets_at, offsets);
            const normalising_scales: []f32 = try gpa.alloc(f32, code_width);
            defer gpa.free(normalising_scales);
            const normalising_offsets: []f32 = try gpa.alloc(f32, code_width);
            defer gpa.free(normalising_offsets);
            for (normalising_scales, normalising_offsets, scales, offsets) |*over_scale, *moved, scale, offset| {
                over_scale.* = 1 / scale;
                moved.* = -offset / scale;
            }
            pipe.uploadAt(.acts, autoencoder.normalising_scales_at, normalising_scales);
            pipe.uploadAt(.acts, autoencoder.normalising_offsets_at, normalising_offsets);
        }

        /// A BATCH's WINDOWS AT THEIR SPEEDS, THEIR ROWS AND THEIR CODES NORMALISED, recorded onto `pipe` in the
        /// caller's recording: the `window_count` windows at acts `windows_at`, a pass's windows at a time - their
        /// rows (`recordWindowRows`) packed from acts `out_window_rows_at`, through the encoder, each pass's codes
        /// normalised as the codes' statistics say (`column_affine` with `uploadCodeStatistics`' two) into rows of the
        /// code's width packed from acts `out_codes_at`. What the code flow learns from (`ChunkCodeFlow.trainStep`):
        /// each window's code, and its frame before beside it in its row.
        pub fn recordTimescaledCodes(
            autoencoder: Self,
            pipe: *Pipe,
            windows_at: u32,
            window_count: u32,
            out_window_rows_at: u32,
            out_codes_at: u32,
        ) void {
            const code_width: u32 = autoencoder.settings.code_width;
            const window_width: u32 = autoencoder.settings.windowWidth(autoencoder.pose_width);
            const pass_windows: u32 = autoencoder.encoder_pass.row_count;
            const encoded_at: u32 = autoencoder.encoder_pass.outputsOffset();
            var first_window: u32 = 0;
            while (first_window < window_count) : (first_window += pass_windows) {
                const pass_count: u32 = @min(pass_windows, window_count - first_window);
                const pass_rows_at: u32 = out_window_rows_at + first_window * window_width;
                autoencoder.recordWindowRows(pipe, windows_at, first_window, pass_count, pass_rows_at);
                autoencoder.recordEncoded(pipe, pass_count, pass_rows_at);
                pipe.params = .{
                    .rows = pass_count,
                    .in_dim = code_width,
                    .x_off = encoded_at,
                    .u_off = autoencoder.normalising_scales_at,
                    .l_off = autoencoder.normalising_offsets_at,
                    .y_off = out_codes_at + first_window * code_width,
                };
                pipe.run("column_affine", pass_count * code_width);
            }
        }

        /// SAMPLED CODES DECODED INTO A CHUNK OF FRAMES, recorded onto `pipe` in the caller's recording: for
        /// `row_count` rollouts, each code - the point at acts `points_at` after the flow's last Euler step - clipped
        /// into the codes' own range (`code_bounds_at`: every number's lowest, then its highest) and un-normalised,
        /// beside the rollout's frame before (packed rows at acts `frames_before_at`), as the decoder's inputs
        /// (`chunk_decoder_inputs`); the decoder; and each frame of the chunk, x_0 + s d_k clipped into the takes' own
        /// range (`pose_bounds_at`; robotgpu_plan.md K3), written into the rollouts' room from acts `out_room_at` - a
        /// block of `row_count` x `pose_width` a frame (`chunk_decode_frames`). At most a pass's rows.
        pub fn recordDecodeChunk(
            autoencoder: Self,
            pipe: *Pipe,
            row_count: u32,
            frames_before_at: u32,
            points_at: u32,
            code_bounds_at: u32,
            out_room_at: u32,
        ) void {
            assertf(row_count <= autoencoder.decoder_pass.row_count, @src(), "{d} rows for a pass of {d}", .{
                row_count,
                autoencoder.decoder_pass.row_count,
            });
            const settings: ChunkCodeSettings = autoencoder.settings;
            const pose_width: u32 = autoencoder.pose_width;
            const code_width: u32 = settings.code_width;
            pipe.params = .{
                .rows = row_count,
                .in_dim = code_width,
                .z_off = frames_before_at,
                .u_off = points_at,
                .l_off = code_bounds_at,
                .x_off = autoencoder.code_scales_at,
                .t_off = autoencoder.code_offsets_at,
                .y_off = autoencoder.decoder_inputs_at,
                .flow_condition_width = pose_width,
            };
            pipe.run("chunk_decoder_inputs", row_count * settings.decoderInputWidth(pose_width));
            autoencoder.decoder_pass.forwardRows(pipe, row_count, autoencoder.decoder_inputs_at, 0);
            pipe.params = .{
                .rows = row_count,
                .in_dim = pose_width,
                .x_off = autoencoder.decoder_pass.outputsOffset(),
                .z_off = frames_before_at,
                .l_off = autoencoder.spreads_at,
                .t_off = autoencoder.pose_bounds_at,
                .u_off = out_room_at,
                .flow_chunk_frames = settings.chunk_frames,
            };
            pipe.run("chunk_decode_frames", row_count * settings.chunkWidth(pose_width));
        }

        /// THE HOST's ROOM FOR A CHUNK's DECODING (`decodeChunkHost`): the decoder's input row, its output, and two of
        /// its widest layer's outputs. Its slices are allocated by `init` from `gpa` and freed by `deinit`.
        pub const DecodeScratch = struct {
            input: []f32,
            output: []f32,
            layers: []f32,

            pub fn init(gpa: Allocator, autoencoder: Self) !DecodeScratch {
                const settings: ChunkCodeSettings = autoencoder.settings;
                const input: []f32 = try gpa.alloc(f32, settings.decoderInputWidth(autoencoder.pose_width));
                errdefer gpa.free(input);
                const output: []f32 = try gpa.alloc(f32, settings.chunkWidth(autoencoder.pose_width));
                errdefer gpa.free(output);
                const layers: []f32 = try gpa.alloc(f32, 2 * autoencoder.decoder.widestOutput());
                const scratch: DecodeScratch = .{ .input = input, .output = output, .layers = layers };
                return scratch;
            }

            pub fn deinit(scratch: *DecodeScratch, gpa: Allocator) void {
                gpa.free(scratch.layers);
                gpa.free(scratch.output);
                gpa.free(scratch.input);
                scratch.* = undefined;
            }
        };

        /// A CHUNK DECODED ON THE HOST - the device's (`recordDecodeChunk`) for one row, transcribed but for its clip:
        /// the decoder on [`frame_before` | `code`] (the code as the encoder writes it, un-normalised), on the weights
        /// `host_params` (laid out as the kit's, `readWeights`), each frame x_0 + s d_k with `spreads` the pose's -
        /// into `out_frames`, the chunk's frames one after another, as the decoder made them. A sampled chunk is then
        /// clipped into the takes' range (`ChunkCodeFlow.sampleChunkHost`); a take's chunk rebuilt is measured as it
        /// is (the trainer's latent fit).
        pub fn decodeChunkHost(
            autoencoder: Self,
            host_params: []const f32,
            frame_before: []const f32,
            code: []const f32,
            spreads: []const f32,
            scratch: DecodeScratch,
            out_frames: []f32,
        ) void {
            const pose_width: usize = autoencoder.pose_width;
            const chunk_width: usize = autoencoder.settings.chunkWidth(autoencoder.pose_width);
            const fits: bool = frame_before.len == pose_width and code.len == autoencoder.settings.code_width and
                out_frames.len == chunk_width;
            assertf(fits, @src(), "a frame of {d}, a code of {d}, {d} numbers out", .{
                frame_before.len,
                code.len,
                out_frames.len,
            });
            @memcpy(scratch.input[0..pose_width], frame_before);
            @memcpy(scratch.input[pose_width..], code);
            autoencoder.decoder.forwardHost(host_params, scratch.input, scratch.layers, scratch.output);
            for (out_frames, scratch.output, 0..) |*frame_number, change, number| {
                const column: usize = number % pose_width;
                frame_number.* = frame_before[column] + spreads[column] * change;
            }
        }
    };
}

/// THE FLOW OVER CHUNK CODES over kernel module `M` (this file's head, "THE CHUNK CODE"): the kinematic flow's
/// network, training and sampler, drawing a chunk's normalised code given the frame before the chunk (a pose,
/// normalised) and the rise goal. What it reads of its `KinematicFlowSettings`:
///
///     read        hidden_width, depth            the skip network's shape
///                 euler_steps                    the sample's steps
///                 batch_rows, training_steps,    the training
///                 learning_rate, weight_decay
///                 previous_pose_noise            sigma_max on the frame before, in the pose's spreads
///                 goal_drop_share                the rows trained free
///                 path_scaling, seed
///                 goal_guidance                  the sample's guidance toward its goal
///                 shortcut_levels,               the shortcut: a step column in every row, the batch's last rows
///                 shortcut_share,                taught by the averaged network's half steps (`averaged`,
///                 shortcut_target_follow         `recordShortcutTargets`)
///                 answers, unit_inputs           what the network answers, and how it reads a code
///     not read    chunk_frames                   the chunk is the autoencoder's (`ChunkCodeSettings`)
///                 projection_frames              a code is drawn as itself, a projection of one
///
/// Its rollouts are poses: each chunk's code decoded on the device (`ChunkAutoencoder.recordDecodeChunk`) into the
/// rollouts' room, the chunk's last frame the next chunk's frame before. Reserved in the layout `init` is handed;
/// every offset's memory is the pipe's own.
pub fn ChunkCodeFlow(comptime M: type) type {
    return struct {
        const Self = @This();
        pub const Pipe = compute_host.Compute(M);
        pub const Autoencoder = ChunkAutoencoder(M);

        settings: KinematicFlowSettings,
        /// The code's width, the pose's, and the chunk's frames - the autoencoder's.
        code_width: u32,
        pose_width: u32,
        chunk_frames: u32,
        /// The frames whose rise goals the flow keeps - the autoencoder's table's; none for a sampler alone.
        frame_count: u32,
        network: kit_mlp.KitSkipNetwork,
        /// The training's optimiser - none for a sampler alone (`initSampler`).
        optimizer: ?kit_mlp.KitAdamW,
        /// A shortcut flow's AVERAGED NETWORK, the network's shape, its passes the consistency rows: its weights a slow
        /// average of the network's, each update moved `shortcut_target_follow` of the way to them, from the same
        /// start (`upload`, `uploadWeights`). The half steps a consistency row is taught by are its
        /// (`recordShortcutTargets`): a target that moves with the network's every update chases itself, one from an
        /// average of its recent weights holds still. None without the shortcut, or for a sampler alone.
        averaged: ?kit_mlp.KitSkipNetwork,
        /// A mean flow's TANGENT PASS's regions (`kit_mlp.KitSkipNetwork.reserveTangent`), and in acts the directions
        /// its jump rows' derivatives are taken in (`zn_mlp.mean_flow_tangent_rows`, input rows of the network's
        /// width, the batch's first `KinematicFlowSettings.meanFlowJumpRows`). None but a training mean flow's.
        tangent: ?kit_mlp.KitSkipNetwork.TangentRegions,
        directions_at: u32,
        /// In acts, where the goal's gain is a column: the batch's free rows, each input row with its goal dropped and
        /// its jump 0 (`zn_mlp.goal_gain_free_rows`). None but a training mean flow's with the gain.
        free_rows_at: u32,
        /// In acts: every frame's rise goal (`character_flow.RiseGoal`, [frame][goal]); every code number's spread;
        /// the codes' bounds, every number's lowest then every number's highest.
        goals_at: u32,
        code_spreads_at: u32,
        code_bounds_at: u32,
        /// In acts, a batch's: its windows (`TimescaledWindow`), their rows (window by window, [x_0 | chunk] a row),
        /// their codes normalised, and their chunks' first frames' goals ([window][goal]).
        windows_at: u32,
        window_rows_at: u32,
        codes_at: u32,
        batch_goals_at: u32,
        /// In acts: the network's input rows, [z_bar | x_0 | goal | t] and a shortcut's step after the time
        /// (`inputWidth`) - a batch's in training, the rollouts' in sampling, twice as many when guided
        /// (`KinematicFlowSettings.sampleRows`); and a dropped goal's zeros, the guided samples' free rows' goal
        /// (`recordSampleVelocity`).
        input_rows_at: u32,
        zero_goal_at: u32,
        /// In dacts: each training row's target, its code's numbers - then, after the loss's gradient, its error.
        targets_at: u32,
        /// The rollouts sampled side by side (`sampleRollouts`), and their room in acts: their noise, a block of
        /// `rollouts` x `code_width` a chunk; their codes' points while the Euler steps move them; their frames, a
        /// block of `rollouts` x `pose_width` a frame, the starts' first, to a whole chunk past the last frame asked
        /// for (`rolloutRoomFrames`); and each rollout's goal at its start ([rollout][goal], `RolloutGoals`).
        rollout_shape: RolloutShape,
        rollout_noise_at: u32,
        rollout_points_at: u32,
        rollout_frames_at: u32,
        rollout_goals_at: u32,
        /// In params: the root mean square of the last batch's errors, for the log, and the statistic's room.
        loss_at: u32,
        loss_partials: kit_mlp.StatisticPartials,
        /// THE PAIRED NOISE (`reservePairedNoise`): in acts, a table of `noise_rows` rows of `code_width` numbers, each
        /// the noise a chunk of a get-up was sampled under, which a paired window names (`PairedWindow`) - none
        /// without one.
        noises_at: u32 = 0,
        noise_rows: u32 = 0,
        /// Updates taken since the optimiser's moments were set to zero (`upload`): Adam's own count.
        updates: u32 = 0,
        /// THE UPDATES AN EARLIER START TOOK (`goOnFrom`; robotgpu_plan.md E9): the schedule and the draws count them,
        /// the optimiser does not - its moments began at zero with this start, and its bias correction counts the
        /// steps since.
        updates_before: u32 = 0,

        /// THE FLOW GOES ON WHERE AN EARLIER START ENDED, `update` updates into its schedule: called after `upload`,
        /// which begins a schedule from nothing.
        pub fn goOnFrom(code_flow: *Self, update: u32) void {
            code_flow.updates_before = update;
        }

        /// THE UPDATE THE SCHEDULE STANDS AT, from 1: an earlier start's and this one's together.
        pub fn scheduleUpdate(code_flow: Self) u32 {
            return code_flow.updates_before + code_flow.updates;
        }

        /// The learning rate the last update was taken at - the flow's own word, for the log.
        pub fn lastRate(code_flow: Self) f32 {
            return code_flow.settings.rateAt(code_flow.scheduleUpdate());
        }

        /// The goal's numbers in a row (`KinematicFlowSettings.goalWidth`), as the kernels lay them
        /// (`zn_mlp.flowGoalWidth`).
        pub fn goalWidth(code_flow: Self) u32 {
            return code_flow.settings.goalWidth();
        }

        /// The network's input width: z_bar, a code; the condition, a pose; the goal; the time; and, as `settings`
        /// says, a shortcut flow's step or a mean flow's jump (`KinematicFlowSettings.hasStepColumn`), then the goal's
        /// gain (`goal_gain_column`).
        pub fn inputWidth(
            code_width: u32,
            pose_width: u32,
            settings: KinematicFlowSettings,
        ) u32 {
            const step_width: u32 = @intFromBool(settings.hasStepColumn());
            const gain_width: u32 = @intFromBool(settings.goal_gain_column);
            return code_width + pose_width + settings.goalWidth() + 1 + step_width + gain_width;
        }

        /// This flow's input width (`inputWidth`).
        pub fn rowWidth(code_flow: Self) u32 {
            return inputWidth(code_flow.code_width, code_flow.pose_width, code_flow.settings);
        }

        /// The flow's regions for `autoencoder`'s codes over its `frame_count` frames, shaped and trained as
        /// `settings` says, with room for the rollouts of `rollout_shape` - reserved in `layout`.
        pub fn init(
            layout: *kit_mlp.KitLayout,
            autoencoder: Autoencoder,
            settings: KinematicFlowSettings,
            rollout_shape: RolloutShape,
        ) Self {
            return reserve(layout, autoencoder, settings, rollout_shape, .training);
        }

        /// THE FLOW AS A SAMPLER ALONE: the network shaped as `settings` says, its passes the rollouts' rows, with room
        /// for the rollouts of `rollout_shape` - no goals table, no batch and no optimiser: a flow whose weights come
        /// from elsewhere (`uploadWeights`) and are never trained. Its code spreads and bounds come with
        /// `uploadSampling`.
        pub fn initSampler(
            layout: *kit_mlp.KitLayout,
            autoencoder: Autoencoder,
            settings: KinematicFlowSettings,
            rollout_shape: RolloutShape,
        ) Self {
            var sampler_settings: KinematicFlowSettings = settings;
            sampler_settings.batch_rows = rollout_shape.rollouts;
            return reserve(layout, autoencoder, sampler_settings, rollout_shape, .sampling);
        }

        /// What a flow's regions are reserved for: training and sampling, or sampling alone (no optimiser).
        const Purpose = enum { training, sampling };

        fn reserve(
            layout: *kit_mlp.KitLayout,
            autoencoder: Autoencoder,
            settings: KinematicFlowSettings,
            rollout_shape: RolloutShape,
            purpose: Purpose,
        ) Self {
            const rows: u32 = settings.batch_rows;
            const sample_rows_fit: bool = rollout_shape.rollouts <= rows and
                rollout_shape.rollouts <= autoencoder.decoder_pass.row_count;
            assertf(sample_rows_fit, @src(), "{d} rollouts in passes of {d} rows, a decoder's pass of {d}", .{
                rollout_shape.rollouts,
                rows,
                autoencoder.decoder_pass.row_count,
            });
            const code_width: u32 = autoencoder.settings.code_width;
            const pose_width: u32 = autoencoder.pose_width;
            const chunk_frames: u32 = autoencoder.settings.chunk_frames;
            const goal_width: u32 = settings.goalWidth();
            const input_width: u32 = inputWidth(code_width, pose_width, settings);
            const shape: kit_mlp.KitSkipNetwork.Shape = .{
                .input_width = input_width,
                .hidden_width = settings.hidden_width,
                .depth = settings.depth,
                .output_width = code_width,
            };
            // A pass holds a batch, or the rollouts' rows - twice the rollouts when their velocity is guided.
            const pass_rows: u32 = @max(rows, settings.sampleRows(rollout_shape.rollouts));
            const network: kit_mlp.KitSkipNetwork = .reserve(layout, shape, pass_rows);
            const optimizer: ?kit_mlp.KitAdamW = switch (purpose) {
                .training => .reserve(layout, network.params_start, network.parameter_count),
                .sampling => null,
            };
            // A shortcut's sample takes steps of a level the network was taught: a power of two of them, the finest
            // steps' count at most (`zn_mlp.shortcutLevelOf`).
            if (settings.isShortcut()) {
                const steps: u32 = settings.euler_steps;
                const steps_fit: bool = isPowerOfTwo(steps) and steps <= settings.finestSteps();
                assertf(steps_fit, @src(), "{d} steps a sample for a shortcut of {d} levels", .{
                    steps,
                    settings.shortcut_levels,
                });
            }
            // The shortcut's averaged network, a training flow's alone: its passes the consistency rows, a row of each
            // level at least (`zn_mlp.shortcutRow`), and a row of flow matching left beside them.
            const consistency_rows: u32 = settings.shortcutRows(rows);
            const has_averaged: bool = purpose == .training and settings.isShortcut();
            if (has_averaged) {
                const rows_fit: bool = consistency_rows >= settings.shortcut_levels and consistency_rows < rows;
                assertf(rows_fit, @src(), "{d} consistency rows of {d} for {d} levels", .{
                    consistency_rows,
                    rows,
                    settings.shortcut_levels,
                });
            }
            const averaged: ?kit_mlp.KitSkipNetwork =
                if (has_averaged) .reserve(layout, shape, consistency_rows) else null;
            // A mean flow's tangent pass and its directions, a training flow's alone: the jump rows' derivative along
            // their paths (`recordMeanFlowGradient`). A flow is a shortcut or a mean flow, never both: both would read
            // the column after the time.
            const both_columns: bool = settings.isShortcut() and settings.mean_flow;
            const levels: u32 = settings.shortcut_levels;
            assertf(!both_columns, @src(), "a flow of {d} shortcut levels and a mean flow", .{levels});
            // Both are taught by velocities, of codes read as they are.
            const is_plain: bool = settings.answers == .velocity and !settings.unit_inputs;
            assertf(is_plain or !settings.hasStepColumn(), @src(), "a step's flow that answers {t}, unit inputs {}", .{
                settings.answers,
                settings.unit_inputs,
            });
            const has_tangent: bool = purpose == .training and settings.mean_flow;
            const direction_rows: u32 = if (has_tangent) settings.meanFlowJumpRows(rows) else 0;
            if (has_tangent) {
                const rows_fit: bool = direction_rows >= 1 and direction_rows < rows;
                assertf(rows_fit, @src(), "{d} jump rows of {d}", .{ direction_rows, rows });
            }
            const tangent: ?kit_mlp.KitSkipNetwork.TangentRegions =
                if (has_tangent) network.reserveTangent(layout) else null;
            const directions_at: u32 = layout.reserveActs(direction_rows * input_width);
            // The goal's gain as a column, a mean flow's alone; and a training flow's free rows for it
            // (`zn_mlp.goal_gain_free_rows`), the whole batch's.
            const gain_without_mean: bool = settings.goal_gain_column and !settings.mean_flow;
            assertf(!gain_without_mean, @src(), "the goal's gain as a column for a flow that is no mean flow", .{});
            const free_rows: u32 = if (has_tangent and settings.goal_gain_column) rows else 0;
            const free_rows_at: u32 = layout.reserveActs(free_rows * input_width);
            // The goals' table and the batch: a training flow's alone.
            const frame_count: u32 = switch (purpose) {
                .training => autoencoder.frame_count,
                .sampling => 0,
            };
            const batch_rows: u32 = switch (purpose) {
                .training => rows,
                .sampling => 0,
            };
            const goals_at: u32 = layout.reserveActs(frame_count * goal_width);
            const code_spreads_at: u32 = layout.reserveActs(code_width);
            const code_bounds_at: u32 = layout.reserveActs(2 * code_width);
            const window_floats: u32 = @sizeOf(TimescaledWindow) / @sizeOf(f32);
            const windows_at: u32 = layout.reserveActs(batch_rows * window_floats);
            const window_width: u32 = autoencoder.settings.windowWidth(pose_width);
            const window_rows_at: u32 = layout.reserveActs(batch_rows * window_width);
            const codes_at: u32 = layout.reserveActs(batch_rows * code_width);
            const batch_goals_at: u32 = layout.reserveActs(batch_rows * goal_width);
            const input_rows_at: u32 = layout.reserveActs(pass_rows * input_width);
            const targets_at: u32 = layout.reserveDacts(batch_rows * code_width);
            // The rollouts' room runs to a whole chunk past their last frame (`rolloutRoomFrames`); a block of noise
            // for each chunk, a code's.
            const rollouts: u32 = rollout_shape.rollouts;
            const room_chunks: u32 = rolloutChunks(rollout_shape.frames, chunk_frames);
            const room_frames: u32 = rolloutRoomFrames(rollout_shape.frames, chunk_frames);
            const rollout_noise_at: u32 = layout.reserveActs(room_chunks * rollouts * code_width);
            const rollout_points_at: u32 = layout.reserveActs(rollouts * code_width);
            const rollout_frames_at: u32 = layout.reserveActs(room_frames * rollouts * pose_width);
            const rollout_goals_at: u32 = layout.reserveActs(rollouts * goal_width);
            const zero_goal_at: u32 = layout.reserveActs(goal_width);
            const loss_at: u32 = layout.reserveParams(1);
            const partial_floats: u32 = 1024;
            const partials_at: u32 = layout.reserveParams(partial_floats);
            const code_flow: Self = .{
                .settings = settings,
                .code_width = code_width,
                .pose_width = pose_width,
                .chunk_frames = chunk_frames,
                .frame_count = frame_count,
                .network = network,
                .optimizer = optimizer,
                .averaged = averaged,
                .tangent = tangent,
                .directions_at = directions_at,
                .free_rows_at = free_rows_at,
                .goals_at = goals_at,
                .code_spreads_at = code_spreads_at,
                .code_bounds_at = code_bounds_at,
                .windows_at = windows_at,
                .window_rows_at = window_rows_at,
                .codes_at = codes_at,
                .batch_goals_at = batch_goals_at,
                .input_rows_at = input_rows_at,
                .zero_goal_at = zero_goal_at,
                .targets_at = targets_at,
                .rollout_shape = rollout_shape,
                .rollout_noise_at = rollout_noise_at,
                .rollout_points_at = rollout_points_at,
                .rollout_frames_at = rollout_frames_at,
                .rollout_goals_at = rollout_goals_at,
                .loss_at = loss_at,
                .loss_partials = .{ .at = partials_at, .floats = partial_floats },
            };
            return code_flow;
        }

        /// THE START, onto `pipe`: the network's first weights, drawn from the settings' seed as PyTorch draws them
        /// (`kit_mlp.KitSkipNetwork.writeInitialParams`), and the averaged network's the same; the optimiser's moments
        /// zero, AMSGrad's largest among them; every frame's rise goal from `goals` (`frame_count` x `goal_width`,
        /// `character_flow.writeRiseGoals`) into the activations, and every code number's spread, lowest and highest
        /// (`uploadSampling`; the codes' `LatentStatistics`, or anything of their width for an update timed before
        /// there are codes). The update count starts again. Scratch from `gpa`, freed before the return.
        pub fn upload(
            code_flow: *Self,
            gpa: Allocator,
            pipe: *Pipe,
            goals: []const f32,
            spreads: []const f32,
            lowest: []const f32,
            highest: []const f32,
        ) !void {
            const goal_floats: usize = @as(usize, code_flow.frame_count) * code_flow.goalWidth();
            assertf(goals.len == goal_floats, @src(), "{d} numbers for the goals of {d} frames", .{
                goals.len,
                code_flow.frame_count,
            });
            const optimizer: kit_mlp.KitAdamW = code_flow.optimizer orelse {
                assertUnreachable(@src(), "a sampler alone is uploaded by uploadSampling", .{});
                unreachable;
            };
            const network: kit_mlp.KitSkipNetwork = code_flow.network;
            const params_end: u32 = network.params_start + network.parameter_count;
            const host_params: []f32 = try gpa.alloc(f32, params_end);
            defer gpa.free(host_params);
            var generator: Random.DefaultPrng = .init(code_flow.settings.seed);
            network.writeInitialParams(generator.random(), host_params);
            const own_params: []f32 = host_params[network.params_start..params_end];
            pipe.uploadAt(.params, network.params_start, own_params);
            if (code_flow.averaged) |averaged| {
                pipe.uploadAt(.params, averaged.params_start, own_params);
            }
            @memset(own_params, 0);
            pipe.uploadAt(.adam_m, network.params_start, own_params);
            pipe.uploadAt(.adam_v, network.params_start, own_params);
            pipe.uploadAt(.acts, optimizer.largest_second_moments_at, own_params);
            code_flow.uploadGoals(pipe, 0, goals);
            code_flow.uploadSampling(pipe, spreads, lowest, highest);
            code_flow.updates = 0;
            code_flow.updates_before = 0;
        }

        /// THE GOALS OF THE EXAMPLES' ROWS FROM `first_row` ON, onto `pipe`, beside their frames
        /// (`ChunkAutoencoder.uploadFrames`).
        pub fn uploadGoals(
            code_flow: Self,
            pipe: *Pipe,
            first_row: usize,
            goals: []const f32,
        ) void {
            const width: usize = code_flow.goalWidth();
            const row_count: usize = goals.len / width;
            const fits: bool = row_count * width == goals.len and first_row + row_count <= code_flow.frame_count;
            assertf(fits, @src(), "{d} numbers from row {d} of {d}, goals of {d}", .{
                goals.len,
                first_row,
                code_flow.frame_count,
                width,
            });
            pipe.uploadAt(.acts, code_flow.goals_at + first_row * width, goals);
        }

        /// The goals of `out_goals`' rows from `first_row` on, as they stand on the device.
        pub fn readGoals(
            code_flow: Self,
            gpa: Allocator,
            pipe: *Pipe,
            first_row: usize,
            out_goals: []f32,
        ) !void {
            const at: u32 = _u32(code_flow.goals_at + first_row * code_flow.goalWidth());
            var request: Pipe.RangeRequest(.acts) = try pipe.requestRange(gpa, .acts, at, _u32(out_goals.len));
            request.wait(out_goals);
        }

        /// WHAT SAMPLING READS BESIDE THE WEIGHTS, onto `pipe`: every code number's spread - the source's scale and
        /// the Euler steps' units - and the codes' bounds, every number's lowest then its highest; and a dropped
        /// goal's zeros, which a guided sample's free rows read (`recordSampleVelocity`).
        pub fn uploadSampling(
            code_flow: Self,
            pipe: *Pipe,
            spreads: []const f32,
            lowest: []const f32,
            highest: []const f32,
        ) void {
            const code_width: usize = code_flow.code_width;
            const statistics_fit: bool = spreads.len == code_width and lowest.len == code_width and
                highest.len == code_width;
            assertf(statistics_fit, @src(), "statistics of {d}, {d} and {d} numbers for codes of {d}", .{
                spreads.len,
                lowest.len,
                highest.len,
                code_width,
            });
            pipe.uploadAt(.acts, code_flow.code_spreads_at, spreads);
            pipe.uploadAt(.acts, code_flow.code_bounds_at, lowest);
            pipe.uploadAt(.acts, code_flow.code_bounds_at + code_flow.code_width, highest);
            const dropped_goal: [KinematicFlowSettings.most_goal_width]f32 = @splat(0);
            pipe.uploadAt(.acts, code_flow.zero_goal_at, dropped_goal[0..code_flow.goalWidth()]);
        }

        /// THE PAIRED NOISE's ROOM, reserved in `layout` for a training flow whose batches hold paired windows
        /// (`PairedWindow`, `ExampleWindows.pairPool`): a table of `rows` rows, a code's numbers each
        /// (`uploadPairedNoise`). Every training row of such a flow reads its window's noise row; a window that names
        /// none draws its source afresh, as every row of a flow without the table does.
        pub fn reservePairedNoise(
            code_flow: *Self,
            layout: *kit_mlp.KitLayout,
            rows: u32,
        ) void {
            const is_training: bool = code_flow.optimizer != null;
            assertf(is_training and rows > 0, @src(), "a paired noise of {d} rows, a training flow's alone", .{rows});
            code_flow.noises_at = layout.reserveActs(rows * code_flow.code_width);
            code_flow.noise_rows = rows;
        }

        /// THE PAIRED NOISE onto `pipe`: `noises`, `noise_rows` rows of the code's numbers, each the N(0, I) a chunk
        /// was sampled under - before the code's spreads, as a sampler draws it (`drawRolloutNoise`).
        pub fn uploadPairedNoise(code_flow: Self, pipe: *Pipe, noises: []const f32) void {
            const floats: usize = @as(usize, code_flow.noise_rows) * code_flow.code_width;
            assertf(noises.len == floats and floats > 0, @src(), "{d} numbers of noise for a table of {d}", .{
                noises.len,
                floats,
            });
            pipe.uploadAt(.acts, code_flow.noises_at, noises);
        }

        /// THE KERNELS' PARAMETERS FOR A FLOW OVER CODES, set on `pipe` after the rest of a kernel's: a code is one
        /// sample (a chunk of one, a projection of one), drawn after a pose (`flow_condition_width`), its path scaled
        /// as the settings say; what the network answers and how it reads a code, with the times of a clean code
        /// answered sharply; a shortcut's levels, and the first of a batch's consistency rows (`firstShortcutRow`);
        /// a mean flow's jump rows, its times' logit-normal and its loss's floor (`zn_mlp.meanFlowRow`); the share of
        /// training rows whose goal is dropped (`zn_mlp.flowGoalDropped`); the goal's gain as a column and the law its
        /// training rows draw it from (`zn_mlp.goalGainColumn`); and, where the flow has a table of paired noise, the
        /// batch's windows and the table (`flowSourceDraw`).
        fn setForm(code_flow: Self, pipe: *Pipe) void {
            const settings: KinematicFlowSettings = code_flow.settings;
            pipe.params.flow_chunk_frames = 1;
            pipe.params.flow_projection = 1;
            pipe.params.flow_path_scaling = @intFromBool(settings.path_scaling);
            pipe.params.flow_condition_width = code_flow.pose_width;
            pipe.params.flow_shortcut_levels = settings.shortcut_levels;
            pipe.params.flow_shortcut_first_row = code_flow.firstShortcutRow();
            const answer: M.FlowAnswer = switch (settings.answers) {
                .velocity => .velocity,
                .clean => .clean,
                .clean_sharp => .clean_sharp,
            };
            const is_sharp: bool = answer == .clean_sharp;
            pipe.params.flow_answer = @backingInt(answer);
            pipe.params.flow_unit_inputs = @intFromBool(settings.unit_inputs);
            pipe.params.flow_mean = @intFromBool(settings.mean_flow);
            pipe.params.flow_mean_jump_rows = settings.meanFlowJumpRows(settings.batch_rows);
            pipe.params.flow_mean_time_location =
                if (is_sharp) FlowAnswers.sharp_time_location else settings.mean_flow_time_location;
            pipe.params.flow_mean_time_scale =
                if (is_sharp) FlowAnswers.sharp_time_scale else settings.mean_flow_time_scale;
            pipe.params.flow_mean_loss_floor = settings.mean_flow_loss_floor;
            pipe.params.flow_goal_drop = settings.goal_drop_share;
            pipe.params.flow_goal_input_numbers = settings.goal_input_numbers;
            pipe.params.flow_goal_gain = @intFromBool(settings.goal_gain_column);
            pipe.params.flow_goal_gain_most = settings.goal_gain_most;
            pipe.params.flow_goal_gain_power = settings.goal_gain_power;
            pipe.params.flow_noise_pairs = @intFromBool(code_flow.noise_rows > 0);
            pipe.params.flow_windows_off = code_flow.windows_at;
            pipe.params.flow_noises_off = code_flow.noises_at;
        }

        /// The first of a training batch's consistency rows: the batch's last `KinematicFlowSettings.shortcutRows`
        /// are taught by the half steps, the rows before them by the data.
        fn firstShortcutRow(code_flow: Self) u32 {
            const rows: u32 = code_flow.settings.batch_rows;
            return rows - code_flow.settings.shortcutRows(rows);
        }

        /// THE SHORTCUT's TARGETS, recorded on `pipe` after `code_flow_rows` laid the batch as flow matching's: the
        /// consistency rows' starts (`zn_mlp.shortcut_rows`: each its level's time, its point there, the half step's
        /// level); the averaged network's first half step from each, and its point moved by it
        /// (`zn_mlp.shortcut_midpoint`); the second half step, and each row's target the two steps' mean, its start
        /// given back (`zn_mlp.shortcut_target`). Then the batch's pass trains every row alike: the rows before the
        /// consistency rows toward the data's velocity, the consistency rows toward their two half steps' landing.
        /// `update_seed` is the update's own (`zn_mlp.latStepSeed`), as `code_flow_rows` was given it: the rows' noise
        /// drawn again as it drew it.
        fn recordShortcutTargets(
            code_flow: Self,
            pipe: *Pipe,
            averaged: kit_mlp.KitSkipNetwork,
            update_seed: u32,
        ) void {
            const rows: u32 = code_flow.settings.batch_rows;
            const code_width: u32 = code_flow.code_width;
            const input_width: u32 = code_flow.rowWidth();
            const first_row: u32 = code_flow.firstShortcutRow();
            const consistency_rows: u32 = rows - first_row;
            const consistency_input_at: u32 = code_flow.input_rows_at + first_row * input_width;
            const consistency_input: kit_mlp.RowColumns = .packedRows(consistency_input_at, input_width);
            const threads: u32 = consistency_rows * code_width;
            const kernel_inputs: M.Params = .{
                .rows = rows,
                .in_dim = code_width,
                .x_off = code_flow.codes_at,
                .z_off = averaged.outputs_at,
                .l_off = code_flow.code_spreads_at,
                .y_off = code_flow.input_rows_at,
                .stride = input_width,
                .dx_off = code_flow.targets_at,
                .lat_seed = update_seed,
            };
            pipe.params = kernel_inputs;
            code_flow.setForm(pipe);
            pipe.run("shortcut_rows", threads);
            averaged.forward(M, pipe, consistency_rows, consistency_input);
            pipe.params = kernel_inputs;
            code_flow.setForm(pipe);
            pipe.run("shortcut_midpoint", threads);
            averaged.forward(M, pipe, consistency_rows, consistency_input);
            pipe.params = kernel_inputs;
            code_flow.setForm(pipe);
            pipe.run("shortcut_target", threads);
        }

        /// THE MEAN FLOW's PASSES AND ITS GRADIENT, recorded on `pipe` after `code_flow_rows` laid the batch - each row
        /// at its start, its jump in the column after the time (`zn_mlp.meanFlowRow`), its target the data's straight
        /// velocity - ending as the plain flow's forward and loss end, the forward's values kept and the gradient at
        /// the outputs, for the backward after:
        ///
        ///     the boundary     the jump rows' jumps set to 0 (`zn_mlp.mean_flow_boundary`) and the network's pass
        ///                      over those rows alone: each row's velocity at its start, v^ = u(z_t, t, 0)
        ///     the direction    each jump row's input moving with its start, its landing held, the point along v^
        ///                      (`zn_mlp.mean_flow_tangent_rows`); the jumps given back
        ///     the pass         the network's forward over the whole batch, u = u(z_t, t, h), its values kept
        ///     the tangent      the jump rows' u' along their directions (`kit_mlp.KitSkipNetwork.tangent`), from
        ///                      the pass's kept values, into the tangent's own regions
        ///     the gradient     V = u - h u', its error against the target, each row's weight
        ///                      (`zn_mlp.mean_flow_gradient`)
        ///
        /// Where the goal's gain is a column (`KinematicFlowSettings.goal_gain_column`), the target is the guided one,
        /// and one pass comes first:
        ///
        ///     the free pass    the batch's rows with their goals dropped and no jump (`zn_mlp.goal_gain_free_rows`):
        ///                      each row's free velocity at its gain, taken from its target times its gain's share
        ///                      (`zn_mlp.goal_gain_free_target`)
        ///
        /// and each row's goal velocity at its gain, times the same share, is added where it is known: the boundary
        /// pass's for a jump row (with its direction), the batch's pass's own for a row of flow matching (with its
        /// gradient). The tangent and every velocity of a target are held as data - the backward goes through u alone.
        /// `update_seed` is the update's own, as `code_flow_rows` was given it: the rows' times, jumps, gains and noise
        /// drawn again as it drew them.
        fn recordMeanFlowGradient(
            code_flow: Self,
            pipe: *Pipe,
            tangent: kit_mlp.KitSkipNetwork.TangentRegions,
            update_seed: u32,
        ) void {
            const settings: KinematicFlowSettings = code_flow.settings;
            const rows: u32 = settings.batch_rows;
            const jump_rows: u32 = settings.meanFlowJumpRows(rows);
            const network: kit_mlp.KitSkipNetwork = code_flow.network;
            const code_width: u32 = code_flow.code_width;
            const input_width: u32 = code_flow.rowWidth();
            const input: kit_mlp.RowColumns = .packedRows(code_flow.input_rows_at, input_width);
            const directions: kit_mlp.RowColumns = .packedRows(code_flow.directions_at, input_width);
            const kernel_inputs: M.Params = .{
                .rows = rows,
                .in_dim = code_width,
                .x_off = code_flow.codes_at,
                .z_off = network.outputs_at,
                .u_off = code_flow.directions_at,
                .l_off = code_flow.code_spreads_at,
                .y_off = code_flow.input_rows_at,
                .stride = input_width,
                .dx_off = code_flow.targets_at,
                .lat_seed = update_seed,
            };
            if (settings.goal_gain_column) {
                const free_rows: kit_mlp.RowColumns = .packedRows(code_flow.free_rows_at, input_width);
                pipe.params = kernel_inputs;
                pipe.params.u_off = code_flow.free_rows_at;
                code_flow.setForm(pipe);
                pipe.run("goal_gain_free_rows", rows * input_width);
                network.forward(M, pipe, rows, free_rows);
                pipe.params = kernel_inputs;
                code_flow.setForm(pipe);
                pipe.run("goal_gain_free_target", rows * code_width);
            }
            pipe.params = kernel_inputs;
            code_flow.setForm(pipe);
            pipe.run("mean_flow_boundary", jump_rows);
            network.forward(M, pipe, jump_rows, input);
            pipe.params = kernel_inputs;
            code_flow.setForm(pipe);
            pipe.run("mean_flow_tangent_rows", jump_rows * input_width);
            network.forward(M, pipe, rows, input);
            network.tangent(M, pipe, jump_rows, directions, tangent);
            pipe.params = .{
                .rows = rows,
                .in_dim = code_width,
                .x_off = network.outputs_at,
                .z_off = tangent.outputs_at,
                .l_off = code_flow.code_spreads_at,
                .y_off = code_flow.input_rows_at,
                .stride = input_width,
                .dy_off = code_flow.targets_at,
                .dx_off = network.outputs_gradient_at,
                .lat_seed = update_seed,
            };
            code_flow.setForm(pipe);
            pipe.run("mean_flow_gradient", rows);
        }

        /// ONE UPDATE, on `pipe`: `batch_windows` are the batch's windows at their speeds, `batch_rows` of them - a
        /// frame and the chunk after it, the autoencoder's chunk - drawn by the caller
        /// (`ExampleWindows.drawTimescaled`) and uploaded as they are. Then, in one recording: their rows and their
        /// codes, normalised (`ChunkAutoencoder.recordTimescaledCodes`); their chunks' first frames' goals counted down
        /// at their speeds (`timescale_goals`); the training rows under the update's own seed (`code_flow_rows`: the
        /// path from the code's spread, the frame before noised in the pose's spreads, the goal or none for the
        /// settings' share, the time - and a mean flow's jump), a shortcut's consistency rows taught by the averaged
        /// network's half steps (`recordShortcutTargets`), the network's forward pass, the loss's gradient
        /// (`flow_reference_gradient` over the code's numbers; a mean flow's passes and gradient instead,
        /// `recordMeanFlowGradient`), the backward pass and AdamW's step at the update's rate - then the averaged
        /// network's follow (`zn_mlp.polyak`). The codes' statistics must be uploaded
        /// (`ChunkAutoencoder.uploadCodeStatistics`).
        pub fn trainStep(
            code_flow: *Self,
            pipe: *Pipe,
            autoencoder: *const Autoencoder,
            batch_windows: []const TimescaledWindow,
        ) void {
            const optimizer: kit_mlp.KitAdamW = code_flow.optimizer orelse {
                assertUnreachable(@src(), "a sampler alone is never trained", .{});
                unreachable;
            };
            const settings: KinematicFlowSettings = code_flow.settings;
            const rows: u32 = settings.batch_rows;
            assertf(batch_windows.len == rows, @src(), "{d} windows for a batch of {d}", .{ batch_windows.len, rows });
            pipe.uploadAt(.acts, code_flow.windows_at, TimescaledWindow.floatsOf(batch_windows));
            code_flow.updates += 1;
            const update: u32 = code_flow.scheduleUpdate();
            const network: kit_mlp.KitSkipNetwork = code_flow.network;
            const code_width: u32 = code_flow.code_width;
            const pose_width: u32 = code_flow.pose_width;
            const input_width: u32 = code_flow.rowWidth();
            const input: kit_mlp.RowColumns = .packedRows(code_flow.input_rows_at, input_width);
            const window_width: u32 = autoencoder.settings.windowWidth(pose_width);
            const update_seed: u32 = M.latStepSeed(settings.seed, update);
            pipe.beginRecording();
            const windows_at: u32 = code_flow.windows_at;
            autoencoder.recordTimescaledCodes(pipe, windows_at, rows, code_flow.window_rows_at, code_flow.codes_at);
            pipe.params = .{
                .rows = rows,
                .x_off = code_flow.goals_at,
                .t_off = windows_at,
                .y_off = code_flow.batch_goals_at,
                .flow_goal_input_numbers = settings.goal_input_numbers,
            };
            pipe.run("timescale_goals", rows);
            pipe.params = .{
                .rows = rows,
                .in_dim = code_width,
                .x_off = code_flow.codes_at,
                .z_off = code_flow.window_rows_at,
                .count = window_width,
                .l_off = code_flow.code_spreads_at,
                .u_off = autoencoder.spreads_at,
                .y_off = code_flow.input_rows_at,
                .stride = input_width,
                .dx_off = code_flow.targets_at,
                .lat_sigma = settings.previous_pose_noise,
                .lat_seed = update_seed,
                .flow_goal_off = code_flow.batch_goals_at,
            };
            code_flow.setForm(pipe);
            pipe.run("code_flow_rows", rows * (code_width + pose_width));
            if (code_flow.averaged) |averaged| {
                code_flow.recordShortcutTargets(pipe, averaged, update_seed);
            }
            if (code_flow.tangent) |tangent| {
                code_flow.recordMeanFlowGradient(pipe, tangent, update_seed);
            } else {
                network.forward(M, pipe, rows, input);
                pipe.params = .{
                    .rows = rows,
                    .in_dim = code_width,
                    .x_off = network.outputs_at,
                    .l_off = code_flow.code_spreads_at,
                    .y_off = code_flow.input_rows_at,
                    .stride = input_width,
                    .dy_off = code_flow.targets_at,
                    .dx_off = network.outputs_gradient_at,
                };
                code_flow.setForm(pipe);
                pipe.run("flow_reference_gradient", rows * code_width);
            }
            network.backward(M, pipe, rows, input, .overwrite);
            const adam_settings: kit_mlp.KitAdamW.Settings = .{
                .learning_rate = settings.rateAt(update),
                .weight_decay = settings.weight_decay,
            };
            optimizer.step(M, pipe, adam_settings, code_flow.updates);
            if (code_flow.averaged) |averaged| {
                pipe.params = .{
                    .count = network.parameter_count,
                    .w_off = averaged.params_start,
                    .v_off = network.params_start,
                    .tau = settings.shortcut_target_follow,
                };
                pipe.run("polyak", network.parameter_count);
            }
            pipe.submitRecording();
        }

        /// THE LAST UPDATE's LOSS, for the log: the root of the mean square of its errors over its rows and their
        /// codes' numbers (`stat_root_mean_square`), into its slot (`loss_at`) - recorded after a `trainStep`, read
        /// with `readLoss`. A shortcut's consistency rows count as the rest do: their errors against their half steps'
        /// landing.
        pub fn recordLoss(code_flow: Self, pipe: *Pipe) void {
            const inputs: M.Params = .{
                .rows = code_flow.settings.batch_rows * code_flow.code_width,
                .x_off = code_flow.targets_at,
                .stat_off = code_flow.loss_at,
            };
            kit_mlp.runStatistic(M, pipe, "stat_root_mean_square", inputs, code_flow.loss_partials);
        }

        /// The loss `recordLoss` left, read back and waited for - the mean square. Memory: the twin's snapshot with
        /// `gpa`, freed before the return.
        pub fn readLoss(code_flow: Self, gpa: Allocator, pipe: *Pipe) !f32 {
            var root_mean_square: [1]f32 = undefined;
            var request: Pipe.RangeRequest(.params) = try pipe.requestRange(gpa, .params, code_flow.loss_at, 1);
            request.wait(&root_mean_square);
            return root_mean_square[0] * root_mean_square[0];
        }

        /// THE TRAINED WEIGHTS, read back into `out_host_params` - a params array reaching past the network's last -
        /// at the network's own place (`sampleChunkHost`). Memory: the twin's snapshot with `gpa`, freed before the
        /// return.
        pub fn readWeights(
            code_flow: Self,
            gpa: Allocator,
            pipe: *Pipe,
            out_host_params: []f32,
        ) !void {
            const parameters_start: u32 = code_flow.network.params_start;
            const count: u32 = code_flow.network.parameter_count;
            assertf(out_host_params.len >= parameters_start + count, @src(), "{d} params, the network's end at {d}", .{
                out_host_params.len,
                parameters_start + count,
            });
            const network_weights: []f32 = out_host_params[parameters_start..][0..count];
            var request: Pipe.RangeRequest(.params) = try pipe.requestRange(gpa, .params, parameters_start, count);
            request.wait(network_weights);
        }

        /// WHAT THE WEIGHTS ARE LAID OUT FOR AND READ BY (`CodeFlowShape`), as a file keeps it beside them
        /// (`kit_mlp.NetworkFile`): a shortcut's network and a mean flow's read a column the others do not, and what
        /// its numbers mean - a level, a jump - is theirs alone; the gain is one column more.
        pub fn weightShape(code_flow: Self) CodeFlowShape {
            const settings: KinematicFlowSettings = code_flow.settings;
            return .{
                .code_width = code_flow.code_width,
                .pose_width = code_flow.pose_width,
                .goal_width = code_flow.goalWidth(),
                .hidden_width = settings.hidden_width,
                .depth = settings.depth,
                .path_scaling = @intFromBool(settings.path_scaling),
                .shortcut_levels = settings.shortcut_levels,
                .mean_flow = @intFromBool(settings.mean_flow),
                .goal_gain_column = @intFromBool(settings.goal_gain_column),
                .answers = @backingInt(settings.answers),
                .unit_inputs = @intFromBool(settings.unit_inputs),
            };
        }

        /// WHAT A PLAIN FLOW's WEIGHTS ARE LAID OUT FOR, as a file kept them (`weightShape` with no shortcut, no mean
        /// flow and no gain): the flow a mean flow may start from (`uploadPlainWeights`).
        pub fn plainWeightShape(code_flow: Self) CodeFlowShape {
            var shape: CodeFlowShape = code_flow.weightShape();
            shape.shortcut_levels = 0;
            shape.mean_flow = 0;
            shape.goal_gain_column = 0;
            return shape;
        }

        /// The network of a plain flow of this flow's widths: its input without the columns after the time - a mean
        /// flow's jump and gain (`inputWidth`).
        pub fn plainShape(code_flow: Self) kit_mlp.KitSkipNetwork.Shape {
            var plain_settings: KinematicFlowSettings = code_flow.settings;
            plain_settings.shortcut_levels = 0;
            plain_settings.mean_flow = false;
            plain_settings.goal_gain_column = false;
            var shape: kit_mlp.KitSkipNetwork.Shape = code_flow.network.shape;
            shape.input_width = inputWidth(code_flow.code_width, code_flow.pose_width, plain_settings);
            return shape;
        }

        /// The weights of the plain flow's network (`plainShape`).
        pub fn plainWeightCount(code_flow: Self) u32 {
            return kit_mlp.KitSkipNetwork.parameterCountOf(code_flow.plainShape());
        }

        /// THE MEAN FLOW's WARM START: A PLAIN FLOW's WEIGHTS (`plainWeightShape`), from a file, in place of the
        /// start's - widened by the columns after the time, the jump and the gain, their weights zero
        /// (`kit_mlp.KitSkipNetwork.widenInputs`). The mean flow then says the plain flow's velocity at every jump and
        /// every gain - exact for a jump of none, the instant's - until training teaches it the jumps and the gains:
        /// the flow is not trained again from nothing. A mean flow's alone; as `uploadWeights` otherwise. Scratch from
        /// `gpa`, freed before the return.
        pub fn uploadPlainWeights(
            code_flow: Self,
            gpa: Allocator,
            pipe: *Pipe,
            plain_weights: []const f32,
        ) !void {
            assertf(code_flow.settings.mean_flow, @src(), "a plain flow's weights warm a mean flow", .{});
            const plain_shape: kit_mlp.KitSkipNetwork.Shape = code_flow.plainShape();
            const added_columns: u32 = code_flow.network.shape.input_width - plain_shape.input_width;
            const widened: []f32 = try gpa.alloc(f32, code_flow.network.parameter_count);
            defer gpa.free(widened);
            const after_the_time: u32 = plain_shape.input_width;
            kit_mlp.KitSkipNetwork.widenInputs(plain_shape, after_the_time, added_columns, plain_weights, widened);
            code_flow.uploadWeights(pipe, widened);
        }

        /// WEIGHTS FROM ELSEWHERE in place of the start's: the network's `parameter_count` numbers, as `readWeights`
        /// lays them - and a shortcut's averaged network's, its average started again from them. After `upload` (or
        /// `uploadSampling`, for a sampler); the update count is left as it is.
        pub fn uploadWeights(code_flow: Self, pipe: *Pipe, weights: []const f32) void {
            const count: u32 = code_flow.network.parameter_count;
            assertf(weights.len == count, @src(), "{d} weights for a flow of {d}", .{ weights.len, count });
            pipe.uploadAt(.params, code_flow.network.params_start, weights);
            if (code_flow.averaged) |averaged| {
                pipe.uploadAt(.params, averaged.params_start, weights);
            }
        }

        /// The floats of the rollouts' noise (`drawRolloutNoise`, `sampleRollouts`) for `frame_count` frames, the
        /// start included: a block of `rollouts` x `code_width` for each chunk.
        pub fn rolloutNoiseFloatsFor(code_flow: Self, frame_count: u32) usize {
            const block_floats: usize = @as(usize, code_flow.rollout_shape.rollouts) * code_flow.code_width;
            const chunk_count: usize = rolloutChunks(frame_count, code_flow.chunk_frames);
            return chunk_count * block_floats;
        }

        /// The floats of the rollouts' noise for every frame of the shape.
        pub fn rolloutNoiseFloats(code_flow: Self) usize {
            return code_flow.rolloutNoiseFloatsFor(code_flow.rollout_shape.frames);
        }

        /// ONE ROLLOUT's NOISE out of the rollouts' (`drawRolloutNoise`'s blocks, [chunk][rollout][number], for every
        /// frame of the shape): rollout `rollout`'s code noise for each chunk, chunk after chunk, into `out_noise` -
        /// `rolloutNoiseFloats` / `rollouts` numbers, the noise its chunks were sampled under.
        pub fn rolloutNoiseOf(
            code_flow: Self,
            noise: []const f32,
            rollout: usize,
            out_noise: []f32,
        ) void {
            const code_width: usize = code_flow.code_width;
            const rollouts: usize = code_flow.rollout_shape.rollouts;
            const block_floats: usize = rollouts * code_width;
            const chunk_count: usize = noise.len / block_floats;
            const fits: bool = noise.len == code_flow.rolloutNoiseFloats() and rollout < rollouts and
                out_noise.len == chunk_count * code_width;
            assertf(fits, @src(), "rollout {d} of {d}: {d} numbers out of {d}", .{
                rollout,
                rollouts,
                out_noise.len,
                noise.len,
            });
            for (0..chunk_count) |chunk| {
                const chunk_noise: []const f32 = noise[chunk * block_floats + rollout * code_width ..][0..code_width];
                @memcpy(out_noise[chunk * code_width ..][0..code_width], chunk_noise);
            }
        }

        /// The floats of the rollouts' frames (`sampleRollouts`): a block of poses for each frame, the start's
        /// included.
        pub fn rolloutFramesFloats(code_flow: Self) usize {
            const shape: RolloutShape = code_flow.rollout_shape;
            return @as(usize, shape.frames) * shape.rollouts * code_flow.pose_width;
        }

        /// THE ROLLOUTS' NOISE drawn on the host into `out_noise` ([chunk][rollout][number]: `rolloutNoiseFloatsFor`
        /// the frames asked): each rollout's chain of standard normals from `random`, rollout after rollout - its first
        /// chunk's fresh, each later chunk's the one before advanced (`RolloutNoise.advance`), fresh again or drifting.
        pub fn drawRolloutNoise(
            code_flow: Self,
            rollout_noise: RolloutNoise,
            random: Random,
            out_noise: []f32,
        ) void {
            const rollouts: usize = code_flow.rollout_shape.rollouts;
            const code_width: usize = code_flow.code_width;
            const block_floats: usize = rollouts * code_width;
            const fits: bool = out_noise.len % block_floats == 0 and out_noise.len <= code_flow.rolloutNoiseFloats();
            assertf(fits, @src(), "{d} numbers of noise in blocks of {d}, at most {d}", .{
                out_noise.len,
                block_floats,
                code_flow.rolloutNoiseFloats(),
            });
            const block_count: usize = out_noise.len / block_floats;
            if (block_count == 0) {
                return;
            }
            for (0..rollouts) |rollout| {
                const rollout_at: usize = rollout * code_width;
                for (out_noise[rollout_at..][0..code_width]) |*number| {
                    number.* = random.floatNorm(f32);
                }
                for (1..block_count) |block| {
                    const before_at: usize = (block - 1) * block_floats + rollout_at;
                    const now: []f32 = out_noise[block * block_floats + rollout_at ..][0..code_width];
                    @memcpy(now, out_noise[before_at..][0..code_width]);
                    rollout_noise.advance(random, now);
                }
            }
        }

        /// ONE CHUNK OF EVERY ROLLOUT, recorded on `pipe` (`sampleRollouts`; `sampleChunkHost` is the same for one row,
        /// on the host): chunk `chunk`, its first frame f = 1 + `chunk` x the chunk's frames, drawn after the frame
        /// before it - its code's source from the chunk's block of noise in the codes' spreads, beside it the frame
        /// before and the goal counted down to frame f (`code_sample_begin`); the network's Euler steps moving the
        /// code's points from time 0 to 1 (`flow_sample_step`), each step's velocity guided toward the goal where the
        /// settings ask (`recordSampleVelocity`) - a shortcut's network told the steps' size, so that one step may
        /// cross the whole way; then the code clipped into the codes' bounds, un-normalised and decoded with the frame
        /// before into the chunk's frames, in the rollouts' room after it (`ChunkAutoencoder.recordDecodeChunk`).
        fn recordChunk(
            code_flow: Self,
            pipe: *Pipe,
            autoencoder: *const Autoencoder,
            goals: RolloutGoals,
            chunk: u32,
        ) void {
            const rows: u32 = code_flow.rollout_shape.rollouts;
            const pose_width: u32 = code_flow.pose_width;
            const code_width: u32 = code_flow.code_width;
            const pose_block_floats: u32 = rows * pose_width;
            const code_block_floats: u32 = rows * code_width;
            const network: kit_mlp.KitSkipNetwork = code_flow.network;
            const input_width: u32 = code_flow.rowWidth();
            const steps: u32 = code_flow.settings.euler_steps;
            const step_share: f32 = 1 / _f32(steps);
            const points_at: u32 = code_flow.rollout_points_at;
            const first_frame: u32 = 1 + chunk * code_flow.chunk_frames;
            const noise_at: u32 = code_flow.rollout_noise_at + chunk * code_block_floats;
            const before_at: u32 = code_flow.rollout_frames_at + (first_frame - 1) * pose_block_floats;
            const room_at: u32 = code_flow.rollout_frames_at + first_frame * pose_block_floats;
            pipe.params = .{
                .rows = rows,
                .in_dim = code_width,
                .x_off = noise_at,
                .z_off = before_at,
                .u_off = points_at,
                .l_off = code_flow.code_spreads_at,
                .y_off = code_flow.input_rows_at,
                .stride = input_width,
                .flow_step = step_share,
                .flow_time = 0,
                .flow_goal_off = code_flow.rollout_goals_at,
                .flow_goal_elapsed = goals.elapsedAt(first_frame),
                .flow_goal_guidance = code_flow.settings.goal_guidance,
            };
            code_flow.setForm(pipe);
            pipe.run("code_sample_begin", rows * (code_width + pose_width));
            const goal_column: u32 = code_width + pose_width;
            var step: u32 = 0;
            while (step < steps) : (step += 1) {
                recordSampleVelocity(
                    M,
                    pipe,
                    network,
                    rows,
                    code_flow.input_rows_at,
                    input_width,
                    goal_column,
                    code_flow.goalWidth(),
                    code_flow.zero_goal_at,
                    code_flow.settings.passGuidance(),
                );
                const next_time: f32 = _f32(step + 1) * step_share;
                pipe.params = .{
                    .rows = rows,
                    .in_dim = code_width,
                    .y_off = code_flow.input_rows_at,
                    .stride = input_width,
                    .z_off = network.outputs_at,
                    .u_off = points_at,
                    .l_off = code_flow.code_spreads_at,
                    .flow_step = step_share,
                    .flow_time = next_time,
                };
                code_flow.setForm(pipe);
                pipe.run("flow_sample_step", code_block_floats);
            }
            autoencoder.recordDecodeChunk(pipe, rows, before_at, points_at, code_flow.code_bounds_at, room_at);
        }

        /// THE ROLLOUTS SAMPLED ON THE DEVICE, side by side: `rollout_shape.rollouts` rollouts from `starts` (a
        /// normalised pose each, rollout after rollout - the frame itself, never encoded), every later chunk drawn
        /// from the frame before it (`recordChunk`): its code's source from `noise` (`drawRolloutNoise`'s), the
        /// network's Euler steps, the code clipped, un-normalised and decoded with the frame before into the chunk's
        /// frames - its last the next chunk's frame before, a recording a chunk. Each rollout's goal is its own
        /// (`goals`), counted down from the start's at each chunk's first frame, or none. The frames stay in the
        /// rollouts' room (`rollout_frames_at`: [frame][rollout][number], frame 0 the starts) and are read back once,
        /// at the end, into `out_frames` - `rolloutFramesFloats` for every frame of the shape, or fewer blocks for the
        /// rollouts' first frames alone - `noise` holding `rolloutNoiseFloatsFor` that many frames. Memory: the
        /// twin's snapshot with `gpa`, freed before the return.
        pub fn sampleRollouts(
            code_flow: Self,
            gpa: Allocator,
            pipe: *Pipe,
            autoencoder: *const Autoencoder,
            starts: []const f32,
            goals: RolloutGoals,
            noise: []const f32,
            out_frames: []f32,
        ) !void {
            const shape: RolloutShape = code_flow.rollout_shape;
            const rows: u32 = shape.rollouts;
            const pose_width: u32 = code_flow.pose_width;
            const pose_block_floats: u32 = rows * pose_width;
            assertf(starts.len == pose_block_floats, @src(), "{d} numbers of starts for {d}", .{
                starts.len,
                pose_block_floats,
            });
            const goals_fit: bool = goals.rowWidth() == code_flow.goalWidth() and
                goals.starts.len == @as(usize, rows) * goals.rowWidth();
            assertf(goals_fit, @src(), "{d} numbers of goals for {d} rollouts, {d} each", .{
                goals.starts.len,
                rows,
                code_flow.goalWidth(),
            });
            const frame_count: usize = out_frames.len / pose_block_floats;
            const frames_fit: bool = out_frames.len % pose_block_floats == 0 and frame_count >= 1 and
                frame_count <= shape.frames;
            assertf(frames_fit, @src(), "{d} numbers of frames in blocks of {d}, at most {d} frames", .{
                out_frames.len,
                pose_block_floats,
                shape.frames,
            });
            const noise_floats: usize = code_flow.rolloutNoiseFloatsFor(@intCast(frame_count));
            assertf(noise.len == noise_floats, @src(), "{d} numbers of noise for {d} frames, {d} wanted", .{
                noise.len,
                frame_count,
                noise_floats,
            });
            pipe.uploadAt(.acts, code_flow.rollout_noise_at, noise);
            pipe.uploadAt(.acts, code_flow.rollout_frames_at, starts);
            // Chunk after chunk, a recording each, each after the frame before its first; the last may make frames
            // past the asked (`rolloutChunks`). The goals written before the first, and again before any chunk whose
            // first frame asks a rollout another state (`RolloutGoals.startsAt`).
            const goal_floats: usize = goals.starts.len;
            var chunk_goals: ChunkGoals = try .init(gpa, goal_floats);
            defer chunk_goals.deinit(gpa);
            const chunk_count: u32 = rolloutChunks(@intCast(frame_count), code_flow.chunk_frames);
            for (0..chunk_count) |chunk_index| {
                const chunk: u32 = @intCast(chunk_index);
                if (chunk_goals.changedFor(goals, 1 + chunk * code_flow.chunk_frames)) |changed| {
                    pipe.uploadAt(.acts, code_flow.rollout_goals_at, changed);
                }
                pipe.beginRecording();
                code_flow.recordChunk(pipe, autoencoder, goals, chunk);
                pipe.submitRecording();
            }
            const frames_floats: u32 = @intCast(out_frames.len);
            const frames_at: u32 = code_flow.rollout_frames_at;
            var request: Pipe.RangeRequest(.acts) = try pipe.requestRange(gpa, .acts, frames_at, frames_floats);
            request.wait(out_frames);
        }

        /// THE HOST's ROOM FOR A CHUNK's SAMPLE (`sampleChunkHost`): one input row, one velocity and the free one a
        /// guided step reads beside it, the code's points and its un-normalised value, the network's own scratch. Its
        /// slices are allocated by `init` from `gpa` and freed by `deinit`.
        pub const SampleScratch = struct {
            input: []f32,
            velocity: []f32,
            free_velocity: []f32,
            points: []f32,
            code: []f32,
            network: kit_mlp.KitSkipNetwork.HostScratch,

            pub fn init(gpa: Allocator, code_flow: Self) !SampleScratch {
                const input_width: u32 = code_flow.rowWidth();
                const input: []f32 = try gpa.alloc(f32, input_width);
                errdefer gpa.free(input);
                const velocity: []f32 = try gpa.alloc(f32, code_flow.code_width);
                errdefer gpa.free(velocity);
                const free_velocity: []f32 = try gpa.alloc(f32, code_flow.code_width);
                errdefer gpa.free(free_velocity);
                const points: []f32 = try gpa.alloc(f32, code_flow.code_width);
                errdefer gpa.free(points);
                const code: []f32 = try gpa.alloc(f32, code_flow.code_width);
                errdefer gpa.free(code);
                const network: kit_mlp.KitSkipNetwork.HostScratch = try .init(gpa, code_flow.network.shape);
                const scratch: SampleScratch = .{
                    .input = input,
                    .velocity = velocity,
                    .free_velocity = free_velocity,
                    .points = points,
                    .code = code,
                    .network = network,
                };
                return scratch;
            }

            pub fn deinit(scratch: *SampleScratch, gpa: Allocator) void {
                scratch.network.deinit(gpa);
                gpa.free(scratch.code);
                gpa.free(scratch.points);
                gpa.free(scratch.free_velocity);
                gpa.free(scratch.velocity);
                gpa.free(scratch.input);
                scratch.* = undefined;
            }
        };

        /// ONE CHUNK SAMPLED ON THE HOST - the device's chunk (`recordChunk`) for one row, transcribed: from
        /// `noise` - the code's N(0, I) - scaled by the codes' spreads (`code_statistics`), the flow's Euler steps for
        /// the condition `frame_before` (a normalised pose) and the chunk's rise goal `goal`, on the weights
        /// `host_params` (laid out as the kit's: the flow's and the autoencoder's, `readWeights` of each); the code
        /// clipped into the codes' range and un-normalised; and the chunk decoded (`ChunkAutoencoder.decodeChunkHost`,
        /// the spreads of `pose_statistics`) into `out_frames`, the chunk's frames one after another, each clipped into
        /// the takes' own range (`PoseStatistics.clipNormalised`), as the device's are (robotgpu_plan.md K3).
        pub fn sampleChunkHost(
            code_flow: Self,
            autoencoder: Autoencoder,
            host_params: []const f32,
            frame_before: []const f32,
            goal: []const f32,
            noise: []const f32,
            code_statistics: LatentStatistics,
            pose_statistics: character_flow.PoseStatistics,
            scratch: SampleScratch,
            decode_scratch: Autoencoder.DecodeScratch,
            out_frames: []f32,
        ) void {
            const code_width: usize = code_flow.code_width;
            const pose_width: usize = code_flow.pose_width;
            const goal_width: usize = code_flow.goalWidth();
            assertf(goal.len == goal_width, @src(), "a goal of {d} numbers, the flow's {d}", .{ goal.len, goal_width });
            assertf(noise.len == code_width and frame_before.len == pose_width, @src(), "{d}, {d} for {d}, {d}", .{
                noise.len,
                frame_before.len,
                code_width,
                pose_width,
            });
            const spreads: []const f32 = code_statistics.spreads;
            const steps: u32 = code_flow.settings.euler_steps;
            const step_share: f32 = 1 / _f32(steps);
            for (scratch.points, noise, spreads) |*point, draw, spread| {
                point.* = spread * draw;
            }
            // The condition beside the code's points, then the goal, as the training rows are laid; the time after, and
            // a shortcut's step - the level of the sample's steps - or a mean flow's jump, and its gain where the gain
            // is a column, 1 - 1/w (`zn_mlp.code_sample_begin`): the same at each step.
            @memcpy(scratch.input[code_width..][0..pose_width], frame_before);
            @memcpy(scratch.input[code_width + pose_width ..][0..goal_width], goal);
            const goal_column: usize = code_width + pose_width;
            const time_column: usize = goal_column + goal_width;
            if (code_flow.settings.hasStepColumn()) {
                scratch.input[time_column + 1] = code_flow.settings.sampleStepColumn();
            }
            if (code_flow.settings.goal_gain_column) {
                scratch.input[time_column + 2] = 1 - 1 / code_flow.settings.goal_guidance;
            }
            const guidance: f32 = code_flow.settings.passGuidance();
            const answers: FlowAnswers = code_flow.settings.answers;
            const unit_inputs: bool = code_flow.settings.unit_inputs;
            for (0..steps) |step| {
                const time: f32 = _f32(step) * step_share;
                const path_scale: f32 = pathScaleHost(code_flow.settings.path_scaling, time);
                for (scratch.input[0..code_width], scratch.points, spreads) |*read, point, spread| {
                    read.* = path_scale * point * inputScaleHost(unit_inputs, spread);
                }
                scratch.input[time_column] = time;
                sampleVelocityHost(
                    code_flow.network,
                    host_params,
                    scratch.input,
                    goal_column,
                    goal_width,
                    guidance,
                    scratch.network,
                    scratch.free_velocity,
                    scratch.velocity,
                );
                for (scratch.points, scratch.velocity, spreads) |*point, answer, spread| {
                    point.* += step_share * answers.velocityAt(spread * answer, point.*, time);
                }
            }
            const lowest: []const f32 = code_statistics.lowest;
            const highest: []const f32 = code_statistics.highest;
            const scales: []const f32 = code_statistics.scales;
            const offsets: []const f32 = code_statistics.offsets;
            for (scratch.code, scratch.points, 0..) |*code, point, number| {
                const clipped: f32 = clamp(point, lowest[number], highest[number]);
                code.* = clipped * scales[number] + offsets[number];
            }
            const code: []const f32 = scratch.code;
            const pose_spreads: []const f32 = pose_statistics.spreads;
            autoencoder.decodeChunkHost(host_params, frame_before, code, pose_spreads, decode_scratch, out_frames);
            for (0..code_flow.chunk_frames) |chunk_frame| {
                pose_statistics.clipNormalised(out_frames[chunk_frame * pose_width ..][0..pose_width]);
            }
        }
    };
}

/// HOW A ROLLOUT's POSES ARE SHOWN (`decodePoseRollout`) - the reference controller's display: each frame smoothed
/// against the one before by `smoothing` (`character_flow.advancePoseFrame`; 0 for none), then, given a rig in `feet`,
/// its feet locked and its legs reaching them (`character_flow.lockFeet`). `.{}` is the flow's raw output, as the
/// paper measures it.
pub const PoseDisplay = struct {
    smoothing: f32 = 0,
    feet: ?character_flow.FeetRig = null,
};

/// HOW MANY OF A ROLLOUT's FRAMES HOLD A POSE, from its first (`character_flow.PoseStatistics.holdsPose`): rollout
/// `rollout` of `rollout_count` in `pose_frames` ([frame][rollout][number]), over every frame the slice holds - the
/// frames `decodePoseRollout` decodes before it holds the last of them. All of them, for a rollout that never left the
/// takes.
pub fn soundFrameCount(
    statistics: character_flow.PoseStatistics,
    pose_frames: []const f32,
    rollout_count: usize,
    rollout: usize,
) usize {
    const pose_width: usize = statistics.layout.width();
    const block_floats: usize = rollout_count * pose_width;
    const frame_count: usize = pose_frames.len / block_floats;
    for (0..frame_count) |frame| {
        const sampled: []const f32 = pose_frames[frame * block_floats + rollout * pose_width ..][0..pose_width];
        const holds_a_pose: bool = statistics.holdsPose(sampled);
        if (!holds_a_pose) {
            return frame;
        }
    }
    return frame_count;
}

/// A ROLLOUT's POSES MADE A MOTION on the host (the reference controller's display, controller.py:1084-1154, with no
/// control): rollout `rollout` of `rollout_count`'s normalised poses in `pose_frames` ([frame][rollout][number], as the
/// rollouts are sampled: the flow's own frames, or its latents decoded by `PoseAutoencoder.decodeRows`) - the start at
/// the origin (`character_flow.startPoseFrame`), each later frame advanced from the pose before and smoothed
/// (`character_flow.advancePoseFrame`), every frame shown as `display` says - into `motion`, one pose for each of its
/// frames. The feet's locks start afresh with the motion, as the reference's start at a reset. Scratch from `gpa`,
/// freed before the return.
///
/// AS FAR AS IT HOLDS A POSE (`soundFrameCount`; robotgpu_plan.md E8): a rollout that left the takes - a diverging
/// chain's, the eighth night's - is decoded to its last frame that holds one, and that frame, as shown, is held for the
/// rest: the motion stops where the rollout left, finite. Returns how many frames held a pose - all of them for a
/// rollout that never left; a caller counts the others and says so. A rollout whose first frame holds none has nothing
/// to hold (`error.RolloutWithoutPose`).
pub fn decodePoseRollout(
    gpa: Allocator,
    statistics: character_flow.PoseStatistics,
    pose_frames: []const f32,
    rollout_count: usize,
    rollout: usize,
    display: PoseDisplay,
    motion: *character_flow.Motion,
) !usize {
    const bone_count: usize = statistics.layout.bone_count;
    const pose_width: usize = statistics.layout.width();
    const frame_count: usize = motion.frame_count;
    const block_floats: usize = rollout_count * pose_width;
    assertf(motion.bone_count == bone_count, @src(), "a motion of {d} bones for a pose of {d}", .{
        motion.bone_count,
        bone_count,
    });
    assertf(pose_frames.len == frame_count * block_floats, @src(), "{d} numbers for {d} frames of {d} rollouts", .{
        pose_frames.len,
        frame_count,
        rollout_count,
    });
    assertf(rollout < rollout_count, @src(), "rollout {d} of {d}", .{ rollout, rollout_count });
    const sound_frames: usize = soundFrameCount(statistics, pose_frames, rollout_count, rollout);
    if (sound_frames == 0) {
        return error.RolloutWithoutPose;
    }
    var pose: character_flow.PoseFrame = try .init(gpa, bone_count);
    defer pose.deinit(gpa);
    var decoded: character_flow.PoseFrame = try .init(gpa, bone_count);
    defer decoded.deinit(gpa);
    var shown: character_flow.PoseFrame = try .init(gpa, bone_count);
    defer shown.deinit(gpa);
    const pose_scratch: []f32 = try gpa.alloc(f32, pose_width);
    defer gpa.free(pose_scratch);
    var toe_locks: [2]character_flow.ToeLock = .{ .{}, .{} };
    const frame_seconds: f32 = statistics.frame_seconds;
    for (0..sound_frames) |frame| {
        const sampled: []const f32 = pose_frames[frame * block_floats + rollout * pose_width ..][0..pose_width];
        if (frame == 0) {
            character_flow.startPoseFrame(statistics, sampled, pose_scratch, &pose);
        } else {
            character_flow.advancePoseFrame(statistics, sampled, display.smoothing, pose_scratch, &decoded, &pose);
        }
        // What is shown; the pose itself goes on to the next frame.
        const feet: character_flow.FeetRig = display.feet orelse {
            motion.storeFrame(frame, pose);
            continue;
        };
        character_flow.lockFeet(feet, &toe_locks, pose, frame_seconds, &shown);
        motion.storeFrame(frame, shown);
    }
    // The frames past the last that held a pose: that one again, as it was shown.
    const has_feet: bool = display.feet != null;
    const last_shown: character_flow.PoseFrame = if (has_feet) shown else pose;
    for (sound_frames..frame_count) |frame| {
        motion.storeFrame(frame, last_shown);
    }
    return sound_frames;
}
