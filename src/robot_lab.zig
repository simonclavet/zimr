//! robot_lab - the training lab's shared ground: what the trainer, the lab and the pages agree on about a training
//! run of Geno on the dance. In order, each part followed by its tests: PPO's recipe (`PpoRecipe`, and `PpoRun`, the
//! parameters the trainer's PPO path takes); a run's parameters (`GenoRun` - the task every learner shares, the
//! learner with its recipe - SuperTrack's defaults the foundation, `SuperTrackLearner` - the run's controls); the
//! run folder's files (their names, `RunFile`; how its trainer ended,
//! `TrainerExit`; its state as a person or the lab reads it, `RunState`, `RunStatus`; its log and its curves,
//! `RunLog`, `RunCurve`); and the policy a run deploys, whichever learner made it, with its file (`GenoPolicy`,
//! `policyMeanAction`, `PolicyFile`). Geno's body - its model, its bodies, its scales - is `robot_geno`'s; this file
//! builds on it, and nothing in it imports this file.

const std = @import("std");
const sortSlice = std.mem.sort;
const ascending = std.sort.asc;
const zm = @import("zm");
const isFinite = zm.isFinite;
const isPowerOfTwo = zm.isPowerOfTwo;
const tanh = zm.tanh;
const mish = zm.mish;
const silu = zm.silu;
const sinRad = zm.sinRad;
const cosRad = zm.cosRad;
const clamp = zm.clamp;
const assertf = zm.assertf;
const assertUnreachable = zm.assertUnreachable;
const builtin = @import("builtin");
const zrl = @import("zrl");
const zn = @import("zn");
const asBytes = std.mem.asBytes;
const sliceAsBytes = std.mem.sliceAsBytes;
const bytesToValue = std.mem.bytesToValue;
const fromInt = std.enums.fromInt;
const panicf = zm.panicf;
const mulChecked = zm.mulChecked;
const maxInt = zm.maxInt;
const addChecked = zm.addChecked;
const dance = @import("robot_dance.zig");
const latent = @import("robot_latent.zig");
const robot_policy = @import("robot_policy.zig");
const robot_track = @import("robot_track.zig");
const character_flow = @import("character_flow.zig");
const character_flow_kit = @import("character_flow_kit.zig");
const ppo_track = @import("robot_ppo_track.zig");
const rbt = @import("robot");
const Allocator = std.mem.Allocator;
const bufPrint = std.fmt.bufPrint;
const comptimePrint = std.fmt.comptimePrint;
const ArrayList = std.ArrayList;
const Io = std.Io;
const testing_allocator = std.testing.allocator;
const eql = std.mem.eql;
const indexOf = std.mem.indexOf;
const indexOfScalar = std.mem.indexOfScalar;
const ArenaAllocator = std.heap.ArenaAllocator;
const allocPrint = std.fmt.allocPrint;
const expectEqual = std.testing.expectEqual;
const expectEqualStrings = std.testing.expectEqualStrings;
const expectError = std.testing.expectError;
const expectEqualDeep = std.testing.expectEqualDeep;
const startsWith = std.mem.startsWith;
const splitScalar = std.mem.splitScalar;
const stringToEnum = std.meta.stringToEnum;
const expectApproxEqAbs = std.testing.expectApproxEqAbs;
const parseFloat = std.fmt.parseFloat;
const parseInt = std.fmt.parseInt;
const float = zm.float;
const float64 = zm.float64;
const pi = zm.pi;
const nan = zm.nan;
const inf = zm.inf;
const expect = std.testing.expect;
const expectEqualSlices = std.testing.expectEqualSlices;
const writeInt = std.mem.writeInt;
const readInt = std.mem.readInt;
const zeroes = std.mem.zeroes;
const endsWith = std.mem.endsWith;
const EnumArray = std.enums.EnumArray;
const GetUpVerdict = character_flow.GetUpVerdict;
const trimEnd = std.mem.trimEnd;
const tokenizeScalar = std.mem.tokenizeScalar;
const geno = @import("robot_geno.zig");
const codecs = @import("codecs.zig");
const robot_mjcf = @import("robot_mjcf.zig");
const compute_host = @import("compute_host.zig");
const Vec = zm.Vec;
const vec = zm.vec;
const length3 = zm.length3;
const Random = std.Random;
const report = @import("test_report.zig");
const resident = @import("robot_track_resident.zig");
const kit_mlp = @import("kit_mlp.zig");
const latent_kit = @import("robot_latent_kit.zig");
const robot_bmpc = @import("robot_bmpc.zig");
const student_scale = geno.student_scale;
const supertrack_action_scale = geno.supertrack_action_scale;
const tracking_task = geno.tracking_task;
const drecon_bodies = geno.drecon_bodies;

// ==== ONE DEFINITION OF GENO'S TASK ====
//
// Geno's task - its servo, its floor, resets rested on that floor, the gated reward (gravity in the reward: lying
// with the right joint angles must not score) and the task's own failure rule - is ONE typed value, handed
// whole to every fleet and trainer that trains or judges Geno (`.task = geno.tracking_task`). Spelled out field
// by field at each call site, it would drift apart: a trainer or a test would miss the gravity gate or the floor's
// rest.
//
// Not part of it (see `robot_track.Task`): the action scale, which is each learner's (`student_scale`,
// `supertrack_action_scale`), and a run's sizes, episode cap and seed.

/// The motions a run on Geno can train. `getup` and `dance` are both the baked dance clip, getting up from the floor
/// first or not. The others are SEVERAL clips at once, each character keeping one of them
/// (`robot_track.ClipAssignment`): `dance_and_getup` the dance and LAFAN1's whole fall and get-up take (18 s of
/// standing, falling, lying and getting up again); `one_minute` those two, 11 s of walking and 11 s of running - sixty
/// seconds of motion. Several clips are SuperTrack's: PPO and EfficientTDMPC train one, and a run asking them for
/// more is refused by name.
pub const GenoMotion = enum {
    getup,
    dance,
    dance_and_getup,
    one_minute,

    /// The motion's name in files and on screen.
    pub fn label(motion: GenoMotion) []const u8 {
        return switch (motion) {
            .getup => "get-up",
            .dance => "dance",
            .dance_and_getup => "dance and get-up",
            .one_minute => "minute",
        };
    }

    /// The motion's clips, as every judgement and probe line names them - in the order the trainer holds Geno's
    /// clips (the dance, the get-up, walking, running), so a motion's clips are the first of them. One label: one
    /// clip.
    pub fn clipLabels(motion: GenoMotion) []const []const u8 {
        return switch (motion) {
            .getup => &.{"get-up"},
            .dance => &.{"dance"},
            .dance_and_getup => &.{ "dance", "get-up" },
            .one_minute => &.{ "dance", "get-up", "walk", "run" },
        };
    }

    /// What the motion's networks are trained for, carried in their weights file (`ppo_track.Options.tag`): a file
    /// for another motion is refused. The two one-clip motions share the dance clip, and so one tag.
    pub fn tag(motion: GenoMotion) u32 {
        return switch (motion) {
            .getup, .dance => 3,
            .dance_and_getup => 4,
            .one_minute => 5,
        };
    }
};

/// PPO's recipe on Geno: every scalar of the trainer's options (`ppo_track.Options`), each defaulted to the value the
/// training page trains with. `options` joins it to Geno's task and bodies.
///
/// PPO learns in BATCHES. Every character acts for `horizon` decisions with the current policy, sampling its actions
/// around the policy's mean; the batch - `envs` x `horizon` decisions, each with its observation, action, reward and
/// how its episode went on - is turned into ADVANTAGES (how much better each action did than the critic expected,
/// `gamma` and `lambda`), and the policy is updated on it for `epochs` passes of `minibatch` rows. Then the batch is
/// thrown away and the next one collected with the updated policy: PPO learns only from what its current policy did.
pub const PpoRecipe = struct {
    /// Characters acting side by side, each its own episodes - vectorised environments. More characters give each
    /// batch more varied experience (different moments of the clip, different stumbles) and so steadier updates,
    /// for more simulation per batch. Eight keep a batch's decisions inside a phone's frames; a desktop takes many
    /// more.
    envs: u32 = 8,
    /// Decisions each character makes per batch: the rollout's length. With `envs` it sets the batch's size
    /// (8 x 64 = 512 decisions). A longer rollout lets an advantage see further before it must lean on the critic at
    /// the rollout's end, and leaves the data a little staler by the time it is learned from.
    horizon: u32 = 64,
    /// Passes over each batch, and the rows each gradient step of a pass takes. PPO reuses a batch for several
    /// passes - more learning from the same simulation - and its clipped objective keeps every pass's policy close to
    /// the one that collected the data, which is what makes reuse safe.
    epochs: u32 = 4,
    minibatch: u32 = 256,
    /// The DISCOUNT: a reward k decisions ahead counts gamma^k as much as one now. Credit reaches about
    /// 1 / (1 - gamma) decisions ahead: 100 decisions, 3.3 seconds at 30 decisions a second - long enough for a
    /// stumble's cost to reach the decision that caused it.
    gamma: f32 = 0.99,
    /// GAE's lambda (Generalised Advantage Estimation): how an advantage blends the critic's one-step estimate - the
    /// reward now plus the critic's value of the next state, steady but as wrong as the critic (lambda 0) - with the
    /// whole discounted return that followed, right on average but noisy (lambda 1). 0.95 leans toward the return
    /// while cutting most of its noise: the value nearly every PPO uses.
    lambda: f32 = 0.95,
    /// What the clip running out counts as (`ppo_track.ClipEnd`): the end of the story, with nothing after it to
    /// value, or the end of the tape while the character was doing fine, valued as if it went on.
    clip_end: ppo_track.ClipEnd = .terminal,
    /// The width of both networks' two hidden layers - the actor's and the critic's. One clip is a small function;
    /// small networks learn it faster at first (DReCon's figure 8).
    hidden: u32 = 48,
    /// Adam's step size, for both networks.
    learning_rate: f32 = 3.0e-4,
    /// Exploration at the start: log sigma -1.2, a Gaussian of 0.3 action units - 0.36 rad of raw offset at
    /// `student_scale`, 4 degrees at the joint once DReCon's filter has taken its fifth.
    initial_log_std: f32 = -1.2,
    /// Inputs normalised by their running mean and spread (`zrl.ObsNormalizer`, Welford's statistics):
    /// every input a Z-score of the same size, whatever its unit.
    normalize: bool = true,
    /// A CURRICULUM: a helping hand that holds the character's root up, this strong at the first batch and fading to
    /// nothing over `assist_batches`. Early on an untrained policy falls at once and learns little from it; held up,
    /// it lives long enough to learn what tracking is, and the hand fades before it can learn to lean on it.
    assist_start: f32 = 1.0,
    assist_batches: u32 = 300,
    /// Episodes end here even while tracking is fine, in physics steps: longer than the dance's twenty seconds.
    max_episode_steps: u32 = 1300,
    /// Radians of raw pose offset per unit of action (`student_scale`, where the reasoning lives).
    action_scale: f32 = student_scale,
    /// Physics steps a decision is held (30 Hz decisions over 60 Hz physics), and DReCon's filter: the share of
    /// a new action a joint receives each decision.
    decimation: u32 = 2,
    beta: f32 = 0.2,
    seed: u64 = 1,

    /// The trainer's options for `motion`: Geno's task and DReCon bodies, the motion's tag, and every field of this
    /// recipe - each the trainer's option of the same name, copied by one loop, so that a field added to the recipe
    /// reaches the trainer or fails to compile, and is never left behind.
    pub fn options(recipe: PpoRecipe, motion: GenoMotion) ppo_track.Options {
        var trainer_options: ppo_track.Options = .{
            .task = tracking_task,
            .bodies = drecon_bodies,
            .tag = motion.tag(),
        };
        inline for (@typeInfo(PpoRecipe).@"struct".field_names) |field_name| {
            @field(trainer_options, field_name) = @field(recipe, field_name);
        }
        return trainer_options;
    }
};

/// What makes PPO's settings impossible to train, naming the field - `prefix` is where the run file keeps them:
/// `recipe.` in a `PpoRun`, `learner.ppo.` in a `GenoRun` - and the range it must be in; null when they can be
/// trained. ZON checks each value's kind; this checks what the trainer needs of it: at least one character, one
/// decision and one pass per batch, a minibatch no larger than the batch (envs x horizon rows), a network, a discount
/// in its range, a positive and finite step size and action scale. The decision's length and the filter are the
/// task's (`taskProblem`).
fn ppoProblem(comptime prefix: []const u8, recipe: PpoRecipe) ?[]const u8 {
    if (recipe.envs == 0) {
        return prefix ++ "envs: at least 1 character";
    }
    if (recipe.horizon == 0) {
        return prefix ++ "horizon: at least 1 decision per batch";
    }
    if (recipe.epochs == 0) {
        return prefix ++ "epochs: at least 1 pass over each batch";
    }
    if (recipe.hidden == 0) {
        return prefix ++ "hidden: at least 1 unit";
    }
    const batch_rows: u64 = @as(u64, recipe.envs) * recipe.horizon;
    const is_minibatch_in_batch: bool = recipe.minibatch >= 1 and recipe.minibatch <= batch_rows;
    if (!is_minibatch_in_batch) {
        return prefix ++ "minibatch: from 1 to envs x horizon";
    }
    const is_gamma_in_range: bool = recipe.gamma > 0 and recipe.gamma <= 1;
    if (!is_gamma_in_range) {
        return prefix ++ "gamma: above 0, at most 1";
    }
    const is_lambda_in_range: bool = recipe.lambda >= 0 and recipe.lambda <= 1;
    if (!is_lambda_in_range) {
        return prefix ++ "lambda: from 0 to 1";
    }
    const is_learning_rate_usable: bool = recipe.learning_rate > 0 and isFinite(recipe.learning_rate);
    if (!is_learning_rate_usable) {
        return prefix ++ "learning_rate: above 0";
    }
    if (!isFinite(recipe.initial_log_std)) {
        return prefix ++ "initial_log_std: a finite number";
    }
    const is_assist_usable: bool = recipe.assist_start >= 0 and isFinite(recipe.assist_start);
    if (!is_assist_usable) {
        return prefix ++ "assist_start: 0 or more";
    }
    if (recipe.max_episode_steps == 0) {
        return prefix ++ "max_episode_steps: at least 1";
    }
    const is_action_scale_usable: bool = recipe.action_scale > 0 and isFinite(recipe.action_scale);
    if (!is_action_scale_usable) {
        return prefix ++ "action_scale: above 0";
    }
    return null;
}

/// What makes a learner's decision and filter impossible, named under `prefix` (`recipe.` in a `PpoRun`, the learner's
/// path in a `GenoRun`): at least one physics step per decision, and a filter that takes some, and at most all, of
/// each new action.
fn decisionProblem(comptime prefix: []const u8, decimation: u32, beta: f32) ?[]const u8 {
    if (decimation == 0) {
        return prefix ++ "decimation: at least 1 physics step per decision";
    }
    const is_beta_in_range: bool = beta > 0 and beta <= 1;
    if (!is_beta_in_range) {
        return prefix ++ "beta: above 0, at most 1";
    }
    return null;
}

/// WHEN A RUN's NEWEST POLICY IS JUDGED (`judge.csv`, `JudgeLog`): at the iterations of its learner - a PPO run's
/// batches, a SuperTrack run's rounds of training, the warm-up's left out - named in `at_iterations`, and at every
/// multiple of `every_iterations`. By iterations rather than minutes: the published tables a run is read against
/// (BlinkMimic's, SuperMimic's) give their numbers by iteration, and a run's iterations are the same on every machine
/// and at every share of one, where its minutes are not. The defaults are the tables' rows, then every thousand:
///
///     at_iterations      100  200  300  500  1,000  1,300  1,500  2,000  3,000
///     every_iterations   ... 4,000  5,000  6,000 ...  (and the rows that are multiples of it, judged once)
///
/// AND FROM HOW MANY STARTS: a start every `starts_seconds` of each judged clip - the returns' probes' three times as
/// far apart. A judgement's physics is its starts', each lived for seconds on the CPU, so its cost goes as their
/// count: a dry run, whose numbers mean nothing, takes one or two a clip (`GenoRun.dryRun`).
pub const JudgeSchedule = struct {
    at_iterations: []const u64 = &.{ 100, 200, 300, 500, 1_000, 1_300, 1_500, 2_000, 3_000 },
    every_iterations: u64 = 1_000,
    starts_seconds: f32 = 1,

    /// Whether a run is judged at `iteration`: one of the rows, or a multiple of the interval. Never at 0, before any
    /// training.
    pub fn judgesAt(schedule: JudgeSchedule, iteration: u64) bool {
        if (iteration == 0) {
            return false;
        }
        const every: u64 = schedule.every_iterations;
        const is_multiple: bool = every > 0 and iteration % every == 0;
        if (is_multiple) {
            return true;
        }
        for (schedule.at_iterations) |row| {
            if (row == iteration) {
                return true;
            }
        }
        return false;
    }

    /// Whether the run is ever judged: rows to judge at, or an interval.
    pub fn judgesEver(schedule: JudgeSchedule) bool {
        return schedule.every_iterations > 0 or schedule.at_iterations.len > 0;
    }
};

/// Whether a run keeps its policy as a checkpoint at `iteration`: every `every_iterations` of them
/// (`checkpoint_every_iterations`; 0 never), and never at iteration 0, before any training.
pub fn keepsPolicyAt(every_iterations: u64, iteration: u64) bool {
    return every_iterations > 0 and iteration > 0 and iteration % every_iterations == 0;
}

/// What makes a run's controls impossible, named under `prefix` (none in a `PpoRun`, `controls.` in a `GenoRun`): a
/// save interval above zero, the judge's rows past iteration 0, and an hour limit of zero (none) or more.
fn controlsProblem(
    comptime prefix: []const u8,
    save_minutes: f32,
    judge: JudgeSchedule,
    stop_after_hours: f32,
) ?[]const u8 {
    const is_save_interval_usable: bool = save_minutes > 0 and isFinite(save_minutes);
    if (!is_save_interval_usable) {
        return prefix ++ "save_minutes: above 0";
    }
    for (judge.at_iterations) |row| {
        if (row == 0) {
            return prefix ++ "judge.at_iterations: each above 0 - iteration 0 is before any training";
        }
    }
    // A start at least every clip frame apart: a spacing of nothing would be starts without end.
    const least_starts_seconds: f32 = 1.0 / 60.0;
    const is_spacing_usable: bool = judge.starts_seconds >= least_starts_seconds and isFinite(judge.starts_seconds);
    if (!is_spacing_usable) {
        return prefix ++ "judge.starts_seconds: a sixtieth of a second or more";
    }
    const is_hour_limit_usable: bool = stop_after_hours >= 0 and isFinite(stop_after_hours);
    if (!is_hour_limit_usable) {
        return prefix ++ "stop_after_hours: 0 or more";
    }
    return null;
}

/// WHICH KERNELS MAKE THE NETWORKS' DENSE PRODUCTS on a run's device (`GenoControls.dense_products`): the register
/// blocks in f32, on every device; or the tensor cores - bfloat16 operands, f32 sums (`zn_mlp`'s tensor-core products)
/// - where the device offers them and they match their CPU twin at the run's start, the register blocks otherwise. The
/// run's first lines say which, and why.
pub const DenseProducts = enum { f32_blocks, tensor_cores };

/// A training run's parameters, as its run folder's `run.zon` writes them: the motion, the recipe, and the run's own
/// controls. Every field defaulted, so an empty `.{}` is the page's training of the dance, run until stopped.
pub const PpoRun = struct {
    motion: GenoMotion = .dance,
    recipe: PpoRecipe = .{},
    /// The kernels of the networks' dense products (`DenseProducts`): the tensor cores wherever they may run.
    dense_products: DenseProducts = .tensor_cores,
    /// Minutes of training between rewrites of the folder's newest weights: the most work a crash can lose.
    save_minutes: f32 = 2,
    /// The policy and its weights kept every this many batches, as a checkpoint (`policy_i<batch>` beside
    /// `weights_b<batch>`): the lab's timeline of the run. Zero keeps none.
    checkpoint_every_iterations: u64 = 500,
    /// The run stops by itself after this many hours of training, or this many batches; zero is never.
    stop_after_hours: f32 = 0,
    stop_after_batches: u64 = 0,
    /// When the newest policy is judged (`JudgeSchedule`, `JudgeLog`), by batches.
    judge: JudgeSchedule = .{},

    /// What `parse` reports for a file it cannot read: the parser's own description, kept in `arena`.
    pub const ParseFailure = struct {
        description: []const u8,
    };

    /// A run from `run.zon`'s text: the fields it names, every other field its default. A field the run does not
    /// have, a value of the wrong kind, or text that is not ZON fails, with the parser's description of where and
    /// why (`failure`, in `arena`). Memory: two allocators, as the ZON parser takes them - `gpa` its working memory,
    /// freed before it returns; `arena` the run's slices (the judge's rows) and a failure's description, which live as
    /// long as the caller's arena: the run returned points into it, and must not outlive it.
    pub fn parse(
        gpa: Allocator,
        arena: Allocator,
        source: [:0]const u8,
        failure: *ParseFailure,
    ) error{ OutOfMemory, ParseZon }!PpoRun {
        // Filled by the parser when it fails.
        var diagnostics: std.zon.parse.Diagnostics = undefined;
        return std.zon.parse.fromSlice(PpoRun, .{
            .gpa = gpa,
            .arena = arena,
            .source = source,
            .diagnostics = &diagnostics,
        }) catch |err| {
            if (err == error.ParseZon) {
                const described: std.zon.parse.Diagnostics.Formatter = diagnostics.fmt("run.zon");
                failure.description = allocPrint(arena, "{f}", .{described}) catch "unreadable";
            }
            return err;
        };
    }

    /// What makes this run impossible to train, naming the field and the range it must be in - or null when it can
    /// be trained. ZON checks each value's kind; this checks what the trainer needs of it: at least one character,
    /// one decision and one pass per batch, a minibatch no larger than the batch (envs x horizon rows), a network,
    /// a discount and filter in their ranges, a positive and finite step size and action scale.
    pub fn problem(run: PpoRun) ?[]const u8 {
        const recipe: PpoRecipe = run.recipe;
        return ppoProblem("recipe.", recipe) orelse
            decisionProblem("recipe.", recipe.decimation, recipe.beta) orelse
            controlsProblem("", run.save_minutes, run.judge, run.stop_after_hours);
    }

    /// The run as ZON text, every field written: what a run folder's `run.zon` reads back as this run.
    pub fn write(run: PpoRun, writer: *Io.Writer) Io.Writer.Error!void {
        try std.zon.stringify.serialize(run, .{}, writer);
    }
};

// ---- A run's parameters ----
//
// A run file (`run.zon`) says three things: the TASK, the LEARNER with its recipe, and the run's CONTROLS.
//
//   * The task is what every learner shares: the motion, and - Geno's own, not in the file - the failure rule, the
//     physics and the servo. It is held apart from the learners because a comparison between two runs means
//     something only when both learned the same task; how often a learner decides, how it smooths its actions and
//     how far an action reaches are the learner's own, a controller's design, and the judge compares controllers on
//     the task they share.
//   * The learner is one of three, with its recipe: PPO (`PpoLearner`), SuperTrack (`SuperTrackLearner`) or
//     EfficientTDMPC (`TdmpcLearner`). Each keeps the settings its own experiments chose.
//   * The controls are the run's own: when it saves, keeps checkpoints and judges itself, and when it stops.
//
// Every field has a default, so a file names only what it changes - `.{}` is PPO on the dance with every default,
// and `.{ .learner = .{ .efficient_tdmpc = .{ .acting_horizon = 4 } } }` is EfficientTDMPC with one setting changed.
// A file written before this format, a `PpoRun`, reads as the same run with PPO as its learner, so that no older run
// folder is stranded.

/// What every learner's run on Geno shares (`GenoRun`), as its `run.zon` writes it: the motion - with Geno's own
/// failure rule, physics and servo (`tracking_task`), the same for every clip and every learner. That is what the
/// environment and the judge hold the same for a comparison between runs to mean anything. How often a learner
/// decides, how it smooths its actions and how far an action reaches are its own - a controller's design, chosen by
/// its own experiments - and travel with its recipe and its policy.
/// THE CLIPS' VARIANTS a run trains on beside the clips themselves: each clip's mirror image - left for right, baked
/// beside it (`robot_geno.copyMirroredClip`), trained beside its clip and logged as its own - and the speed the
/// references play at, drawn for each training episode between 1 - `speed_range` and 1 + `speed_range`
/// (`robot.drawReferenceSpeed`, the fleet's `reference_speed_range`): 0.2 plays a motion anywhere from 0.8 to 1.2 of
/// its speed, a flight's included, read between two frames of the clip itself (`robot.ReferencePlayhead`). The
/// judgement is the clips' own, at their own speed, never a variant's.
pub const ClipVariants = struct {
    mirrored: bool = false,
    /// How much slower and faster an episode's reference may play: 0 for the clips' own speed, below 0.5.
    speed_range: f32 = 0,

    /// The most clips one of the motion's is trained as: itself and its mirror image.
    pub const most_sides: usize = 2;

    /// How many clips each of the motion's is trained as: itself, then its mirror image when asked.
    pub fn sideCount(variants: ClipVariants) usize {
        return if (variants.mirrored) 2 else 1;
    }

    /// Whether these variants ask for anything beside the clips at their own speed.
    pub fn any(variants: ClipVariants) bool {
        return variants.mirrored or variants.speed_range > 0;
    }

    /// The label a mirror image's lines carry: its clip's, then "mirrored" - "dance mirrored". With `gpa`; the caller
    /// owns it.
    pub fn mirroredLabel(gpa: Allocator, clip_label: []const u8) Allocator.Error![]const u8 {
        return allocPrint(gpa, "{s} mirrored", .{clip_label});
    }

    /// What makes these variants impossible, naming the field by `prefix` and the range it must be in - or null.
    pub fn problem(variants: ClipVariants, comptime prefix: []const u8) ?[]const u8 {
        const range: f32 = variants.speed_range;
        const range_is_valid: bool = isFinite(range) and range >= 0 and range < 0.5;
        if (!range_is_valid) {
            return prefix ++ "speed_range: 0 (the clips' own speed) or more, below 0.5";
        }
        return null;
    }
};

/// Where a run's reference motion comes from (`ReferenceMotion`): the motion's clips, or a kinematic flow's.
pub const ReferenceSource = enum { mocap, kinematic_flow };

/// What a run does after its flow's phase (`FlowReference.then`): SuperMimic on the rollouts (`track_rollouts`); on
/// the motion's own clips (`track_mocap` - the control, its flow trained and written all the same, so that its tracker
/// starts at the same hour and its flow is measured beside the others); or nothing - the run is the flow alone,
/// finished once its rollouts are written (`stop`).
pub const FlowThen = enum { track_rollouts, track_mocap, stop };

/// THE LIVE GET-UPS (`FlowReference.live_getups`): the phase's flow kept beside the tracker - its autoencoder and its
/// flow laid again after the learner's networks on the same pipe, their weights the run's own flow file's - and the
/// tracker's own falls given get-ups sampled from where they lie. Once a round, every character coming back that is
/// down (its head under the ways' rule's share of home's), STILL (its root slower than `still_root_speed` across the
/// floor and every turning rate of its body under `still_turning_speed`) and on no live get-up of its own is offered
/// one - the lane's fallen starts first, then the others: up to `batch` at once, as many as there are free SLOTS. Each
/// body's pose is read back and prepared over its own past (below), its get-up sampled `seconds` long and asked to rise
/// (`character_flow.RiseGoal`) in the seconds the takes' nearest lie took, read from its head, cut once up for the
/// hold, copied onto Geno and audited as the baked get-ups are, written into a slot and begun as the character's way.
/// A slot is a clip of `seconds` past every other clip of the run, rewritten in place; it is busy while its character
/// plays it and for the replay's span after, until no record of it is left. Only `serve_share` of the episodes are
/// offered live get-ups, drawn by world and episode (`robot.DrawPurpose.live_getup_share`): the others keep the ways'
/// rule's rises, the run's own control, and what each kind of rise brings back is counted apart
/// (`robot_track.RiseCounts`). At the tracker's start the sampler is tried on lying frames of the takes, and says how
/// many rose. A batch of 0: no flow beside the tracker.
///
/// HOW EACH ENDS, AND THE CHOSEN. A live get-up ends when its character is found off its slot: RISEN - on another way
/// or home in the same episode, as the ways' rule leaves a rise only once the head is up (`robot_track.WayRule`) - or
/// LOST, its episode ended on it. The first `most_chosen` that rose are kept as the physics chose them, each as two
/// takes on the takes' skeleton in the run's folder of chosen get-ups (`RunFile.chosen_getups`): the get-up as the
/// tracker was given it, and the body's own rise - its poses one a decision, from `past_seconds` before the get-up was
/// given (its fall and its lie settling, as far back as its episode goes) to the round it was found risen, at the
/// decisions' clock it was recorded at - what reads it reads it at the takes' (`character_flow.resampleTake`). Takes
/// another flow can learn from: the first what the flow proposed and the tracker could follow, the second what a
/// simulated body did - from the lie's own approach, as a take's lying frames come after its fall. 0 keeps none.
///
/// THE BODY's OWN PAST. The trainer keeps every character's poses over its last seconds, a ring on the host: what a
/// kept rise begins with, and what a live start is prepared over - the body's own frames, its simulation bone and its
/// contacts read over its real past as a take's lying frame is over the frames before it, rather than its present
/// held. Within its own episode: further back, the episode's first pose is held. The poses are a decision apart, a
/// thirtieth of a second, and the flow's frames - the takes', the minute's - a sixtieth: a frame that falls between two
/// decisions is read between their poses (`robot.interpolatePose`, each joint along its own path, as a clip is played
/// at another speed), so the window's frames keep the takes' clock.
///
/// THE BEST OF SEVERAL. A body given one sample is given the noise's luck. Each body served is sampled `candidates`
/// get-ups side by side from its one start, each under noise of its own - the batch's rows spent on fewer bodies,
/// `batch / candidates` of them at once - and each decoded, read from its head and baked; of those the audit keeps,
/// the one furthest inside its bars is given (`chooseGetUp`): the motion that asks least of the tracker by the
/// measures that say what a tracker cannot follow. A body none of whose candidates rose, or whose risen ones the audit
/// all refused, is counted once, as one that never rose or one refused.
///
/// THE MANY SCREENED. Sampling is cheap - one pass a chunk with a shortcut flow - and baking on Geno is not: with more
/// candidates than `baked`, each is first read on its own decoded motion (`GetUpScreen`: whether its head rose, its
/// planted toes' slip and its fastest joint over the frames a clip would keep), and only the `baked` best of those
/// risen (`screenOrder`) are made clips on Geno and audited, the best of them given. The audit's bars still decide;
/// the screen only says which few are worth the copy.
pub const LiveGetUps = struct {
    batch: u32 = 0,
    seconds: f32 = 8,
    slots: u32 = 0,
    still_root_speed: f32 = 0.3,
    still_turning_speed: f32 = 1.0,
    serve_share: f32 = 1,
    most_chosen: u32 = 2000,
    candidates: u32 = 4,
    baked: u32 = 4,
    past_seconds: f32 = 2,

    /// The most get-ups sampled at once: the sampler's rows, and its room for their frames beside the learner's.
    pub const most_batch: u32 = 64;
    /// The most slots: frames of every table of the run, the learner's and the simulator's, a slot's length each.
    pub const most_slots: u32 = 128;
    /// The most seconds of a body's own past a kept rise begins with: every character's poses over them, on the host.
    pub const most_past_seconds: f32 = 10;

    /// What makes the live get-ups impossible, or null: a batch past the most, candidates none or past the most, no
    /// seconds to a get-up, fewer slots than the batch or more than the most, a batch that holds no body's candidates,
    /// a body's past longer than the most, or a stillness no body could meet.
    pub fn problem(live: LiveGetUps) ?[]const u8 {
        if (live.batch > most_batch) {
            return "task.reference.flow.live_getups.batch: at most 64";
        }
        const candidates_are_valid: bool = live.candidates >= 1 and live.candidates <= most_batch;
        if (!candidates_are_valid) {
            return "task.reference.flow.live_getups.candidates: at least 1, at most 64";
        }
        if (live.baked == 0) {
            return "task.reference.flow.live_getups.baked: at least 1 - a body's best made on Geno";
        }
        if (live.batch == 0) {
            return null;
        }
        if (live.candidates > live.batch) {
            return "task.reference.flow.live_getups.candidates: at most the batch - a body's candidates share it";
        }
        const past_is_valid: bool = live.past_seconds >= 0 and live.past_seconds <= most_past_seconds;
        if (!past_is_valid) {
            return "task.reference.flow.live_getups.past_seconds: from 0 to 10";
        }
        const seconds_are_valid: bool = isFinite(live.seconds) and live.seconds > 0;
        if (!seconds_are_valid) {
            return "task.reference.flow.live_getups.seconds: above 0 - a get-up's length";
        }
        const slots_are_valid: bool = live.slots >= live.batch and live.slots <= most_slots;
        if (!slots_are_valid) {
            return "task.reference.flow.live_getups.slots: at least the batch, at most 128";
        }
        const still_is_valid: bool = isFinite(live.still_root_speed) and live.still_root_speed > 0 and
            isFinite(live.still_turning_speed) and live.still_turning_speed > 0;
        if (!still_is_valid) {
            return "task.reference.flow.live_getups.still_root_speed, still_turning_speed: above 0";
        }
        const share_is_valid: bool = isFinite(live.serve_share) and live.serve_share > 0 and live.serve_share <= 1;
        if (!share_is_valid) {
            return "task.reference.flow.live_getups.serve_share: above 0, at most 1";
        }
        return null;
    }

    /// How many bodies one sampling serves: the batch's rows a body's candidates each.
    pub fn bodiesPerBatch(live: LiveGetUps) u32 {
        return live.batch / live.candidates;
    }

    /// Whether a body's candidates are screened before any is baked (`GetUpScreen`): more of them than `baked`.
    pub fn isScreened(live: LiveGetUps) bool {
        return live.candidates > live.baked;
    }

    /// How many of a body's candidates are made clips on Geno and audited: `baked`, at most every candidate.
    pub fn bakedCount(live: LiveGetUps) u32 {
        return @min(live.baked, live.candidates);
    }

    /// Whether a body whose dofs move at `velocities` - the free root's three rates across, then every turning rate,
    /// the root's own and each joint's - lies STILL: the root slower than the bar, every turning rate under its bar.
    pub fn isStill(live: LiveGetUps, velocities: []const f32) bool {
        const root_velocity: Vec = .{ velocities[0], velocities[1], velocities[2], 0 };
        if (length3(root_velocity) >= live.still_root_speed) {
            return false;
        }
        for (velocities[3..]) |turning_rate| {
            if (@abs(turning_rate) >= live.still_turning_speed) {
                return false;
            }
        }
        return true;
    }
};

/// THE FLOW's TAKES FROM SIMULATED FALLS: `count` limp falls on Geno (`geno.limpFall`), each from a frame of the dance,
/// the walk or the run drawn under `seed`, shoved and tumbled, then left with no force of his own until he lies. Each
/// fall is made a take of the flow's skeleton (`geno.takeOfRagdollPoses`) and carried into an actor's rise
/// (`character_flow.carryIntoTake`): the lying frame of the takes nearest the pose the fall ended in, among those the
/// actor rose from, its take from there to `hold_seconds` past the rise - `most_seconds` at most - the fall's lie
/// fading into it over `blend_seconds`. Learned beside the takes from the fall's last `lie_seconds` on, each with its
/// mirror image: the flow has seen a body lying as the physics leaves one, and rising from there, before it is asked
/// to - where the takes hold only the lies an actor chose. A fall is about eight seconds, most of them the actor's
/// rise learned again from a body's lie: 32 falls and their mirror images are a quarter of the frames beside the
/// twelve-minute database, so the rises they carry into do not crowd out the rest. 0 falls: the takes alone.
pub const FallTakes = struct {
    count: u32 = 32,
    seed: u64 = 11,
    lie_seconds: f32 = 0.5,
    blend_seconds: f32 = 0.5,
    hold_seconds: f32 = 1.5,
    most_seconds: f32 = 8,

    /// The most falls a phase makes: each is a fall simulated on the CPU and a few seconds of frames.
    pub const most_count: u32 = 1024;

    /// What makes these falls impossible, naming the field - or null.
    pub fn problem(falls: FallTakes) ?[]const u8 {
        if (falls.count > most_count) {
            return comptimePrint("task.reference.flow.fall_takes.count: at most {d}", .{most_count});
        }
        // A fall keeps its last second and a half: the lie learned is its last second at most, the simulation bone's
        // window of a second centred on the lie's first frame within what the fall kept.
        const lie_is_valid: bool = isFinite(falls.lie_seconds) and falls.lie_seconds > 0 and falls.lie_seconds <= 1;
        if (!lie_is_valid) {
            return "task.reference.flow.fall_takes.lie_seconds: above 0, at most 1";
        }
        const blend_is_valid: bool = isFinite(falls.blend_seconds) and falls.blend_seconds > 0;
        if (!blend_is_valid) {
            return "task.reference.flow.fall_takes.blend_seconds: above 0";
        }
        const hold_is_valid: bool = isFinite(falls.hold_seconds) and falls.hold_seconds >= 0;
        if (!hold_is_valid) {
            return "task.reference.flow.fall_takes.hold_seconds: 0 or more";
        }
        const most_is_valid: bool = isFinite(falls.most_seconds) and falls.most_seconds >= falls.blend_seconds;
        if (!most_is_valid) {
            return "task.reference.flow.fall_takes.most_seconds: at least blend_seconds";
        }
        return null;
    }
};

/// WHICH TAKE OF EACH CHOSEN PAIR A FLOW LEARNS (`ChosenTakes.kind`, `LiveGetUps`): the body's own rise - the
/// physics' motion, what a simulated body did - the get-up the tracker was given - the flow's motion as it was
/// shown - or both.
pub const ChosenKind = enum { rises, getups, both };

/// THE CHOSEN TAKES A FLOW LEARNS BESIDE THE ACTORS': the takes a tracker's run kept of the live get-ups that brought
/// their bodies back (`LiveGetUps`, its chosen), read from `folders` - each another run's folder of chosen get-ups
/// (`RunFile.chosen_getups`), a path from this run's folder ("../02_live/chosen_getups") - in the order they were
/// kept, folder after folder:
///
///     kind              which take of each pair (`ChosenKind`): the body's own rise by default
///     share             the share of every batch's windows drawn from them, however many frames they hold; the
///                       actors' takes and the falls draw the rest - the database stays the anchor of every batch, so
///                       the flow cannot drift to the tracker's habits alone
///     most_frames       the most of their frames learned, their mirror images counted: the takes read in order until
///                       the next would pass it
///     most_joint_speed  the audit: a take any of whose joints moves faster than this between two frames (m/s) is
///                       refused - a glitch, not motion
///
/// Each is checked against the actors' skeleton, read at their frame time where it was recorded at another - a body's
/// rise is a pose a decision (`character_flow.resampleTake`) - and prepared whole and mirrored as a database take is.
/// They join the training's examples alone: the poses' statistics, the space's, the lying frames, the probes and the
/// rollouts' starts stay the actors' and the falls' - what the flow beside a tracker measures again from its own
/// recipe's takes - so a flow refit on chosen takes (from its first flow, `FlowReference.start_from`) serves a
/// tracker whose recipe names none. A dry run reads each folder's twin in that run's own dry run
/// ("../02_live/dry_run/chosen_getups"), nothing where there is none. The chunk code's flow alone: the frame latent
/// measures its space over every frame it learns. None: the actors' takes and the falls alone.
///
/// PAIRED (`paired`): each body's rise learned with the noise its get-up was sampled under (`ChosenNoise`, kept
/// beside the pair) - chunk by chunk, the body's frame before the chunk and the noise that drew the chunk it was given
/// teaching the chunk the body lived. A reflow with the physics in the loop: the flow learns what this lie and this
/// noise come to on a simulated body, not only the spread of what bodies did. Each rise's chunks are read where the
/// body lived them - its frames shifted by the lag at which they best follow the get-up given, measured on the pair,
/// at most `most_lag_seconds` - and only within the get-up given; a rise without its noise, the frames before its
/// get-up began and the mirror images are not learned. The flow must be the one that drew the get-ups
/// (`FlowReference.start_from`): a noise means a chunk in that flow's code alone.
pub const ChosenTakes = struct {
    folders: []const []const u8 = &.{},
    kind: ChosenKind = .rises,
    share: f32 = 0.5,
    most_frames: u32 = 120_000,
    most_joint_speed: f32 = 15,
    paired: bool = false,
    most_lag_seconds: f32 = 0.25,

    /// The most folders a flow reads its chosen takes from.
    pub const most_folders: usize = 8;

    /// Whether the flow learns any chosen takes: a folder named.
    pub fn isOn(chosen: ChosenTakes) bool {
        return chosen.folders.len > 0;
    }

    /// Whether a chosen file - a body's rise (`is_rise`) or a get-up given - is of this kind.
    pub fn takesFile(chosen: ChosenTakes, is_rise: bool) bool {
        return switch (chosen.kind) {
            .rises => is_rise,
            .getups => !is_rise,
            .both => true,
        };
    }

    /// What makes these takes impossible to read, naming the field - or null.
    pub fn problem(chosen: ChosenTakes) ?[]const u8 {
        if (chosen.folders.len > most_folders) {
            return "task.reference.flow.chosen_takes.folders: at most 8";
        }
        for (chosen.folders) |chosen_folder| {
            if (chosen_folder.len == 0) {
                return "task.reference.flow.chosen_takes.folders: each a folder's path";
            }
        }
        const share_is_valid: bool = isFinite(chosen.share) and chosen.share > 0 and chosen.share < 1;
        if (!share_is_valid) {
            return "task.reference.flow.chosen_takes.share: above 0, below 1 - the actors' takes draw the rest";
        }
        if (chosen.most_frames == 0) {
            return "task.reference.flow.chosen_takes.most_frames: a frame at least";
        }
        const speed_is_valid: bool = isFinite(chosen.most_joint_speed) and chosen.most_joint_speed > 0;
        if (!speed_is_valid) {
            return "task.reference.flow.chosen_takes.most_joint_speed: above 0";
        }
        if (chosen.paired and chosen.kind != .rises) {
            return "task.reference.flow.chosen_takes.paired: the bodies' rises alone (kind = .rises) - the noise " ++
                "drew the get-up, the rise is what the physics made of it";
        }
        const lag_is_valid: bool = isFinite(chosen.most_lag_seconds) and chosen.most_lag_seconds >= 0;
        if (!lag_is_valid) {
            return "task.reference.flow.chosen_takes.most_lag_seconds: 0 or more";
        }
        return null;
    }
};

/// What makes a flow's funnel impossible (`character_flow_kit.FunnelSettings`), naming the field - or null: a share of
/// the windows from none to all, a spring that eases a push away in some time, a push that moves a frame.
pub fn funnelProblem(funnel: character_flow_kit.FunnelSettings) ?[]const u8 {
    const share_is_valid: bool = isFinite(funnel.share) and funnel.share >= 0 and funnel.share <= 1;
    if (!share_is_valid) {
        return "task.reference.flow.funnel.share: 0 (no window pushed) to 1 (every window)";
    }
    const half_life_is_valid: bool = isFinite(funnel.half_life) and funnel.half_life > 0;
    if (!half_life_is_valid) {
        return "task.reference.flow.funnel.half_life: above 0 seconds";
    }
    const most_is_valid: bool = isFinite(funnel.most_steps) and funnel.most_steps > 0;
    if (!most_is_valid) {
        return "task.reference.flow.funnel.most_steps: above 0, in the takes' steps";
    }
    return null;
}

/// What makes a flow's shortcut impossible (`character_flow_kit.KinematicFlowSettings.shortcut_levels`), naming the
/// field - or null: no shortcut at all; or the chunk code's flow in `space`, with steps down to 1/1024 at most - the
/// paper's finest is 1/128 - a sample's steps a level it was taught, a share of every batch that holds a row of each
/// level and leaves rows of flow matching beside them, and an average that follows the network.
pub fn shortcutProblem(
    space: character_flow_kit.FlowSpace,
    network: character_flow_kit.KinematicFlowSettings,
) ?[]const u8 {
    if (!network.isShortcut()) {
        return null;
    }
    if (space != .chunk_code) {
        return "task.reference.flow.network.shortcut_levels: the chunk code's flow alone (space = .chunk_code)";
    }
    const most_levels: u32 = 10;
    if (network.shortcut_levels > most_levels) {
        return "task.reference.flow.network.shortcut_levels: 0 (none) to 10, steps down to 1/1024";
    }
    const steps: u32 = network.euler_steps;
    const steps_are_taught: bool = isPowerOfTwo(steps) and steps <= network.finestSteps();
    if (!steps_are_taught) {
        return "task.reference.flow.network.euler_steps: a power of two, at most 2^shortcut_levels - a step the " ++
            "shortcut was taught";
    }
    const share: f32 = network.shortcut_share;
    const share_is_valid: bool = isFinite(share) and share > 0 and share < 1;
    if (!share_is_valid) {
        return "task.reference.flow.network.shortcut_share: above 0, below 1";
    }
    const consistency_rows: u32 = network.shortcutRows(network.batch_rows);
    const rows_fit: bool = consistency_rows >= network.shortcut_levels and consistency_rows < network.batch_rows;
    if (!rows_fit) {
        return "task.reference.flow.network.shortcut_share: a batch's share a row of each level at least, a row of " ++
            "flow matching left";
    }
    const follow: f32 = network.shortcut_target_follow;
    const follow_is_valid: bool = isFinite(follow) and follow > 0 and follow <= 1;
    if (!follow_is_valid) {
        return "task.reference.flow.network.shortcut_target_follow: above 0, at most 1";
    }
    return null;
}

/// What makes a mean flow impossible (`character_flow_kit.KinematicFlowSettings.mean_flow`), naming the field - or
/// null: no mean flow at all; or the chunk code's flow in `space`, never with a shortcut - both would read the column
/// after the time - a share of every batch that jumps a row at least and leaves a row of flow matching beside them,
/// a logit-normal for the rows' times, a floor above 0 under a row's loss, a sample of one jump or more, and a
/// guidance by its gain column alone (`goalGainProblem`).
pub fn meanFlowProblem(
    space: character_flow_kit.FlowSpace,
    network: character_flow_kit.KinematicFlowSettings,
) ?[]const u8 {
    if (!network.mean_flow) {
        return null;
    }
    if (space != .chunk_code) {
        return "task.reference.flow.network.mean_flow: the chunk code's flow alone (space = .chunk_code)";
    }
    if (network.isShortcut()) {
        return "task.reference.flow.network.mean_flow: a mean flow or a shortcut (shortcut_levels = 0), not both";
    }
    const share: f32 = network.mean_flow_jump_share;
    const share_is_valid: bool = isFinite(share) and share > 0 and share < 1;
    if (!share_is_valid) {
        return "task.reference.flow.network.mean_flow_jump_share: above 0, below 1";
    }
    const jump_rows: u32 = network.meanFlowJumpRows(network.batch_rows);
    const rows_fit: bool = jump_rows >= 1 and jump_rows < network.batch_rows;
    if (!rows_fit) {
        return "task.reference.flow.network.mean_flow_jump_share: a batch's share a row at least, a row of flow " ++
            "matching left";
    }
    if (!isFinite(network.mean_flow_time_location)) {
        return "task.reference.flow.network.mean_flow_time_location: a number - the papers' 0.4 with the noise at 0";
    }
    const scale: f32 = network.mean_flow_time_scale;
    const scale_is_valid: bool = isFinite(scale) and scale > 0;
    if (!scale_is_valid) {
        return "task.reference.flow.network.mean_flow_time_scale: above 0";
    }
    const loss_floor: f32 = network.mean_flow_loss_floor;
    const floor_is_valid: bool = isFinite(loss_floor) and loss_floor > 0;
    if (!floor_is_valid) {
        return "task.reference.flow.network.mean_flow_loss_floor: above 0";
    }
    if (network.euler_steps < 1) {
        return "task.reference.flow.network.euler_steps: a jump at least";
    }
    // Two passes' mix of average velocities is not the guided field's average: a mean flow is guided by its gain.
    const guided_by_passes: bool = network.goal_guidance != 1 and !network.goal_gain_column;
    if (guided_by_passes) {
        return "task.reference.flow.network.goal_guidance: a mean flow is guided by its gain column " ++
            "(goal_gain_column = true), or not at all (1)";
    }
    return null;
}

/// What makes the goal's gain as a column impossible (`character_flow_kit.KinematicFlowSettings.goal_gain_column`),
/// naming the field - or null: no column at all; or a mean flow's, its training rows' gains drawn from a power law of
/// 0 or more on [1, a most above 1], a sample asking for a gain the network was taught, and a share of every batch with
/// its goal dropped - the free field the guided target is weighed against.
pub fn goalGainProblem(network: character_flow_kit.KinematicFlowSettings) ?[]const u8 {
    if (!network.goal_gain_column) {
        return null;
    }
    if (!network.mean_flow) {
        return "task.reference.flow.network.goal_gain_column: a mean flow's alone (mean_flow = true)";
    }
    const most: f32 = network.goal_gain_most;
    const most_is_valid: bool = isFinite(most) and most > 1;
    if (!most_is_valid) {
        return "task.reference.flow.network.goal_gain_most: above 1 - the papers' 8";
    }
    const power: f32 = network.goal_gain_power;
    const power_is_valid: bool = isFinite(power) and power >= 0;
    if (!power_is_valid) {
        return "task.reference.flow.network.goal_gain_power: 0 or above - the papers' 1, more rows near a gain of 1";
    }
    const guidance: f32 = network.goal_guidance;
    const guidance_is_taught: bool = guidance >= 1 and guidance <= most;
    if (!guidance_is_taught) {
        return "task.reference.flow.network.goal_guidance: a gain the network was taught, 1 to goal_gain_most";
    }
    const drop: f32 = network.goal_drop_share;
    const drop_is_valid: bool = isFinite(drop) and drop > 0 and drop < 1;
    if (!drop_is_valid) {
        return "task.reference.flow.network.goal_drop_share: above 0, below 1 - the free field the gain is weighed " ++
            "against";
    }
    return null;
}

/// THE KINEMATIC FLOW's PHASE of a run whose reference is a flow's (`ReferenceMotion`):
///
///     the budget    `hours` of training on the device, for the autoencoder then the flow, each as many updates as
///                   the other (the reference's two networks take as many steps each): the flow's update timed first
///                   over `flow_timing_updates` updates, the autoencoder's over its first `timing_updates`, and the
///                   count then fixed so that both rates' schedules (linear to zero, the reference's) end with the
///                   phase; the settings' `training_steps` are only the counts the first updates' rates are taken over
///     the rollouts  `rollouts` motions of `rollout_seconds` each, every one from a frame of the takes drawn under
///                   `rollout_seed`, sampled as `noise` says (`character_flow_kit.RolloutNoise`) - the tracker's clips
///     the space     `space`: a latent for each frame (`autoencoder`, the reference's), or a code for each chunk
///                   drawn after the frame before it as it is (`chunk_code`) - `character_flow_kit.FlowSpace`
///     the networks  the autoencoder's shape and training (`character_flow_kit.AutoencoderSettings`, or
///                   `character_flow_kit.ChunkCodeSettings` for the chunk code), the flow's
///                   (`character_flow_kit.KinematicFlowSettings`); an autoencoder of the kind `weighted_pca` is the
///                   poses' principal axes, solved and never trained, and the flow takes the whole budget
///     the measures  every rollout's, and the takes' own (`FlowMeasuresLog`); how well the latent rebuilds the takes
///                   (`LatentFitLog`); the rollouts shown each way the display can (`FlowDisplayLog`), their branches
///                   among the clips and their novelty (`FlowBranchesLog`), the branch graph (`FlowTransitionsLog`)
///                   and their pictures; the rollouts audited as clips on Geno beside the minute's (`FlowClipsLog`);
///                   the raw rollouts kept (`FlowRollouts`)
///     the curve     every `curve_minutes` of the flow's training, the same rollouts sampled `curve_seconds` long and
///                   measured raw, their switches and novelty with them (`FlowCurveLog`): what each half hour buys; 0
///                   for none
///     the start     with `start_from`, the networks of another run's flow (`RunFile.flow_networks`) in place of
///                   untrained ones: the autoencoder is taken as it is and trained no further - its latent is the
///                   space the flow was trained in - and the flow takes the whole of `hours`, which may then be 0:
///                   the flow as the file has it, sampled. The file's networks must be shaped as this recipe's - or
///                   its flow as this one before the rise goal, taken with the goal's inputs at zero; or, for a mean
///                   flow, a plain flow, taken with the jump's and the gain's inputs at zero
///     beside        with `live_getups`, the flow kept beside the tracker after the phase (`LiveGetUps`)
///     the takes     the minute's four clips, cut as the tracker's are, the get-up database's takes beyond them
///                   (`GenoRunTask.getup_database`), and falls simulated on Geno carried into the actors' rises
///                   (`fall_takes`), each with its mirror image; every pair of frames read at a random speed
///                   (`timescale_spread`)
///     the chosen    with `chosen_takes`, the takes other runs' trackers kept of their live get-ups, learned at a
///                   share of every batch beside the takes (`ChosenTakes`) - with `start_from` the run's first flow, a
///                   refit on what the physics chose
///     the funnel    with `funnel`, a share of every batch's windows pushed off the takes at their first frame and
///                   eased back onto them (`character_flow_kit.FunnelSettings`): both networks learn the way back from
///                   poses no take holds
pub const FlowReference = struct {
    hours: f32 = 2,
    /// The file of another run's flow this phase starts from, a path from this run's folder
    /// ("../03_week_flow/flow.znet"); empty, the phase trains its networks from nothing. A dry run reads the file of
    /// the same name in the dry run's folder beside it - the networks of that run's own dry run, shaped as a dry run's
    /// are - and starts from nothing where there is none.
    start_from: []const u8 = "",
    then: FlowThen = .track_rollouts,
    rollouts: u32 = 8,
    rollout_seconds: f32 = 60,
    rollout_seed: u64 = 1,
    noise: character_flow_kit.RolloutNoise = .{},
    /// THE SPACE THE FLOW DRAWS IN (`character_flow_kit.FlowSpace`): `frame_latent`, a latent for each frame from the
    /// pose autoencoder (`autoencoder`) - the reference's; or `chunk_code`, a code for each chunk of frames from the
    /// chunk autoencoder (`chunk_code`), its decoder given the frame before the chunk as it is - every rollout begins
    /// at its pose exactly. The flow's network and training (`network`) serve either; its chunk and projection are
    /// the frame latent's form alone - a code is drawn whole, its chunk the chunk code's.
    space: character_flow_kit.FlowSpace = .frame_latent,
    autoencoder: character_flow_kit.AutoencoderSettings = .{},
    chunk_code: character_flow_kit.ChunkCodeSettings = .{},
    network: character_flow_kit.KinematicFlowSettings = .{},
    /// THE DATA AT RANDOM SPEEDS: every window of frames both networks learn from - the autoencoder's pairs, the flow's
    /// frame before and its chunk - at every update, read as the motion played s times as fast - s = 1 + this spread
    /// times a standard normal kept within two of its deviations (`character_flow_kit.drawSpeed`): each later frame
    /// read between frames, every velocity s times the data's, the rise s times as near
    /// (`character_flow_kit.ExampleWindows.drawTimescaled`). The tracker plays its clips from 0.8 to 1.2 times as fast
    /// (`ClipVariants.speed_range`); at 0.1 the flow that gives it get-ups learns the same speeds, drawn afresh at
    /// every update from the one capture, where copies of the takes at a few speeds would hold a few and cost their
    /// frames. 0: the data's speed alone, the reference's batches.
    timescale_spread: f32 = 0.1,
    /// THE TAKES FROM SIMULATED FALLS learned beside the actors' (`FallTakes`).
    fall_takes: FallTakes = .{},
    /// THE CHOSEN TAKES of other runs' live get-ups learned beside the actors' (`ChosenTakes`); none by default.
    chosen_takes: ChosenTakes = .{},
    /// THE FUNNEL (`character_flow_kit.FunnelSettings`, `character_flow_kit.Funnel`): a share of every batch's windows
    /// - the autoencoder's and the flow's alike - pushed part of the way toward another frame of the table at their
    /// first frame, the push eased away after it by a spring, so that the networks learn the way back onto the takes
    /// from poses no take holds: a body's own lie, a rollout's own error. None by default.
    funnel: character_flow_kit.FunnelSettings = .{},
    /// The updates between two lines of each network's log (`FlowLog`): each line reads the loss back, a wait for
    /// the device.
    log_every_updates: u32 = 500,
    /// THE PHASE's PROGRESS ON THE CONSOLE: a line at most every this many minutes of a network's training - its
    /// update, the minutes into the phase, its loss. A night's queue holds a trainer that says nothing for twenty
    /// minutes hung and ends it (geno_trainer's `QueueSettings.most_silent_minutes`): a flow trained for hours must
    /// say where it is well inside that.
    progress_minutes: f32 = 5,
    /// THE FLOW's CHECKPOINTS: while the flow trains, both networks written every this many minutes
    /// (`RunFile.flow_networks`), then the phase's minutes (`RunFile.flow_resume`, `FlowResume`). A start after one
    /// ended mid-training - a lost device, the queue's restart - begins from them: the autoencoder as written, the
    /// flow trained on for what is left of the phase's hours, its logs kept. Without them each start trains again
    /// from nothing.
    checkpoint_minutes: f32 = 20,
    /// The autoencoder's first updates, timed: the count that fits the budget is fixed from their time and the
    /// flow's.
    timing_updates: u32 = 200,
    /// THE PHASE's UPDATES BY COUNT: where above 0, a phase that trains (its `hours` above 0) gives the autoencoder and
    /// the flow this many updates each, whatever time they take, and the hours are then only the clock of its
    /// checkpoints and its curve. A dry run's phase is counted (`dryRun`): the same updates on any machine.
    updates: u32 = 0,
    /// The flow's updates timed before anything trains, on frames of no matter: the flow is started over after them.
    flow_timing_updates: u32 = 20,
    /// The quality curve: the minutes of the phase between two points, and each point's rollouts' length - long enough
    /// for a rollout to branch.
    curve_minutes: f32 = 30,
    curve_seconds: f32 = 20,
    /// THE GET-UPS FROM LYING POSES, after the phase's rollouts (`character_flow.GetUpProbe`): as many rollouts again,
    /// each begun at a lying frame of the takes, read from its head - how many rise, how soon - and measured raw
    /// (`RunFile.flow_getups`); as many again from simulated falls, each begun at a limp fall's last frame on Geno
    /// (`RunFile.flow_fall_getups`); and the lying frames' again, each prepared at its window's edge as a live body's
    /// is (`RunFile.flow_edge_getups`). Each set twice, under the same noise: free, and asked to rise (`rise_goal`).
    getup_probe: character_flow.GetUpProbe = .{},
    /// THE RISE GOAL (`character_flow.RiseGoal`), the flow's condition beside its previous frame: every frame of the
    /// takes given the seconds until its head is up and stays up `hold_seconds`, counted down in units of
    /// `cap_seconds` - none where the rise is further, or not in its range; dropped from a share of each batch's
    /// rows (`network.goal_drop_share`), so the one network rises when asked and roams free when not. The phase's
    /// rollouts and its curve's are free; the get-up probes' asked sets count down from each one's bar. A flow file
    /// trained before the goal (`start_from`) is read with the goal's inputs at zero, the goal learned from there.
    rise_goal: character_flow.RiseGoal = .{},
    /// THE FLOW KEPT BESIDE THE TRACKER for get-ups sampled from its own falls (`LiveGetUps`); none by default.
    live_getups: LiveGetUps = .{},
    /// THE GET-UPS BAKED AS WAYS: each rollout of the simulated falls asked to rise (`rise_goal`) that began lying and
    /// rose, neither too fast nor too late, copied onto Geno as the phase's rollouts are and cut `getup_hold_seconds`
    /// after its head is up - a
    /// clip the run holds past its trained ones, never started on, which the ways' rule may rise by
    /// (`Teacher.rise_from`). A run resumed after its phase reads them back (`RunFile.flowGetUpName`).
    getup_ways: bool = false,
    getup_hold_seconds: f32 = 3,
    /// THE AUDIT A BAKED GET-UP PASSES TO BE A WAY: once on Geno, each is audited as the phase's rollouts are - its
    /// feet's slip while down, by the judge's rule; the largest change of a joint between two frames; the share of its
    /// frames with a hinge past its range - and kept only where each is at most this many times the worst of the
    /// minute's own clips. The motion capture never asks the tracker for skating feet, a snapping joint or a joint
    /// past its stop beyond that; neither may a way. At least 1: the motion capture passes its own audit.
    getup_audit_slack: f32 = 2,

    /// The most rollouts a phase makes: a run tracking them holds them as clips after the motion's own and their
    /// mirror images, and its progress keeps each clip's recent falls.
    pub const most_rollouts: u32 = 24;

    /// The phase at a dry run's size (`GenoRun.dryRun`): a few seconds of two small networks - the flow of two
    /// layers, so that a layer's norm and its joined row are taken too - and the recipe's rollouts, two seconds each:
    /// every step of the phase taken, at no cost, and a tracker after it given as many clips as the night's.
    pub fn dryRun(flow: FlowReference) FlowReference {
        var dry: FlowReference = flow;
        // A phase that only samples a file's flow stays one.
        dry.hours = if (flow.hours > 0) 0.002 else 0;
        dry.rollout_seconds = 2;
        dry.autoencoder.hidden_width = @min(flow.autoencoder.hidden_width, 32);
        dry.autoencoder.latent_width = @min(flow.autoencoder.latent_width, 16);
        dry.autoencoder.batch_pairs = @min(flow.autoencoder.batch_pairs, 32);
        // The chunk autoencoder as small, its chunk the recipe's: a window and its frames read as the night's are.
        dry.chunk_code.hidden_width = @min(flow.chunk_code.hidden_width, 32);
        dry.chunk_code.code_width = @min(flow.chunk_code.code_width, 16);
        dry.chunk_code.batch_windows = @min(flow.chunk_code.batch_windows, 32);
        dry.network.hidden_width = @min(flow.network.hidden_width, 64);
        dry.network.depth = @min(flow.network.depth, 2);
        dry.network.batch_rows = @min(flow.network.batch_rows, 64);
        dry.timing_updates = @min(flow.timing_updates, 20);
        dry.flow_timing_updates = @min(flow.flow_timing_updates, 5);
        // Counted, not timed: as many updates as the timing takes, on any machine.
        dry.updates = dry.timing_updates;
        dry.log_every_updates = @min(flow.log_every_updates, 20);
        // A few falls, each carried into a rise: every step of their making taken.
        dry.fall_takes.count = @min(flow.fall_takes.count, 4);
        // A few chosen takes, where the recipe reads them: every step of their reading taken.
        dry.chosen_takes.most_frames = @min(flow.chosen_takes.most_frames, 2_000);
        // The curve, if it is drawn, a point every three seconds of a second's rollouts.
        dry.curve_minutes = @min(flow.curve_minutes, 0.05);
        dry.curve_seconds = @min(flow.curve_seconds, 1);
        // The get-ups read so that an untrained flow's are baked too, where the phase bakes them or the tracker is
        // given them live - every frame lying, none too fast, no rise too late, no slip or jump too great for the
        // audit: the bake's every step taken. The audit's bar for joints past their range stays the motion capture's -
        // none - whatever the slack.
        const reads_getups: bool = flow.getup_ways or flow.live_getups.batch > 0;
        if (reads_getups) {
            dry.getup_probe.lying_share = 2;
            dry.getup_probe.fastest_share = 0;
            dry.getup_probe.slack_seconds = 1.0e6;
            dry.getup_audit_slack = 1.0e6;
        }
        // The live get-ups few and short, every body down counted still, two candidates a body - two bodies a batch:
        // the loop's every step taken in a dry run's few rounds.
        if (flow.live_getups.batch > 0) {
            dry.live_getups.batch = @min(flow.live_getups.batch, 4);
            dry.live_getups.candidates = @min(flow.live_getups.candidates, 2, dry.live_getups.batch);
            // A screening recipe's screen taken too: its two candidates read, its best one baked.
            if (flow.live_getups.isScreened()) {
                dry.live_getups.baked = 1;
            }
            dry.live_getups.slots = @min(flow.live_getups.slots, 4);
            dry.live_getups.seconds = @min(flow.live_getups.seconds, 2);
            dry.live_getups.still_root_speed = 1.0e6;
            dry.live_getups.still_turning_speed = 1.0e6;
        }
        return dry;
    }

    /// What makes this phase impossible, naming its field - or null.
    pub fn problem(flow: FlowReference) ?[]const u8 {
        // A flow from a file may train no further; a flow from nothing must train.
        const starts_from_a_file: bool = flow.start_from.len > 0;
        const least_hours_met: bool = if (starts_from_a_file) flow.hours >= 0 else flow.hours > 0;
        const has_budget: bool = isFinite(flow.hours) and least_hours_met;
        if (!has_budget) {
            return "task.reference.flow.hours: above 0 - or 0 with start_from, a file's flow sampled as it is";
        }
        const has_rollouts: bool = flow.rollouts > 0 and flow.rollouts <= most_rollouts;
        if (!has_rollouts) {
            return comptimePrint("task.reference.flow.rollouts: 1 to {d}", .{most_rollouts});
        }
        if (flow.network.depth == 0 or flow.network.hidden_width == 0) {
            return "task.reference.flow.network: a hidden layer at least (depth), of a number at least (hidden_width)";
        }
        switch (flow.space) {
            .frame_latent => {
                if (flow.network.chunk_frames == 0 or flow.network.projection_frames == 0) {
                    return "task.reference.flow.network: a frame at least a chunk (chunk_frames) and a projection " ++
                        "(projection_frames)";
                }
                const autoencoder: character_flow_kit.AutoencoderSettings = flow.autoencoder;
                const autoencoder_has_size: bool = autoencoder.latent_width > 0 and autoencoder.hidden_width > 0 and
                    autoencoder.batch_pairs > 0;
                if (!autoencoder_has_size) {
                    return "task.reference.flow.autoencoder: a number at least in its latent, its hidden layer and " ++
                        "its batch";
                }
            },
            .chunk_code => {
                const code: character_flow_kit.ChunkCodeSettings = flow.chunk_code;
                const code_has_size: bool = code.chunk_frames > 0 and code.code_width > 0 and code.hidden_layers > 0 and
                    code.hidden_width > 0;
                if (!code_has_size) {
                    return "task.reference.flow.chunk_code: a frame at least a chunk, and a number at least in its " ++
                        "code, a hidden layer at least of a number at least";
                }
                // The rollouts' chunks are decoded side by side in one of the decoder's passes, a batch's windows. The
                // live get-ups' sampler beside the tracker lays its own passes, the live batch's rows.
                if (flow.rollouts > code.batch_windows) {
                    return "task.reference.flow.rollouts: at most chunk_code.batch_windows, the rows the rollouts' " ++
                        "chunks are decoded in";
                }
            },
        }
        // The rollouts are sampled side by side, each a row of the network's passes: a batch's rows hold them.
        if (flow.rollouts > flow.network.batch_rows) {
            return "task.reference.flow.rollouts: at most network.batch_rows, the rows the rollouts are sampled in";
        }
        const is_long_enough: bool = isFinite(flow.rollout_seconds) and flow.rollout_seconds >= 1;
        if (!is_long_enough) {
            return "task.reference.flow.rollout_seconds: a second at least";
        }
        // A speed within two spreads of 1: a spread of a quarter keeps every speed between a half and one and a half,
        // a window's last frame at most half as far again as at the data's speed.
        const timescale_is_valid: bool = isFinite(flow.timescale_spread) and flow.timescale_spread >= 0 and
            flow.timescale_spread <= 0.25;
        if (!timescale_is_valid) {
            return "task.reference.flow.timescale_spread: 0 (the data's speed alone) to 0.25";
        }
        if (flow.fall_takes.problem()) |why| {
            return why;
        }
        // The chosen takes: in the chunk code's space alone, whose statistics are measured on the takes' windows
        // apart from the table's other rows.
        if (flow.chosen_takes.problem()) |why| {
            return why;
        }
        const paired_from_nothing: bool = flow.chosen_takes.paired and flow.start_from.len == 0;
        if (paired_from_nothing) {
            return "task.reference.flow.chosen_takes.paired: with start_from, the flow that drew the get-ups - a " ++
                "noise means a chunk in its code alone";
        }
        if (flow.chosen_takes.isOn() and flow.space != .chunk_code) {
            return "task.reference.flow.chosen_takes: the chunk code's flow alone (space = .chunk_code) - the frame " ++
                "latent measures its space over every frame it learns";
        }
        if (funnelProblem(flow.funnel)) |why| {
            return why;
        }
        // The guidance's weight (`character_flow_kit.KinematicFlowSettings.goal_guidance`): 1 the goal's velocity as
        // trained, above it the goal asked for harder, below it toward the free flow - never against the free flow.
        const guidance: f32 = flow.network.goal_guidance;
        const guidance_is_valid: bool = isFinite(guidance) and guidance >= 0;
        if (!guidance_is_valid) {
            return "task.reference.flow.network.goal_guidance: 0 or above - 1 the goal's velocity as trained, " ++
                "above 1 guided toward it";
        }
        if (shortcutProblem(flow.space, flow.network)) |why| {
            return why;
        }
        if (meanFlowProblem(flow.space, flow.network)) |why| {
            return why;
        }
        if (goalGainProblem(flow.network)) |why| {
            return why;
        }
        // The get-ups baked as ways are clips past the run's trained ones: beside the motion's own alone, the room its
        // progress keeps for a flow's clips.
        if (flow.getup_ways and flow.then != .track_mocap) {
            return "task.reference.flow.getup_ways: with then = track_mocap - the get-ups beside the motion's clips";
        }
        const hold_is_valid: bool = isFinite(flow.getup_hold_seconds) and flow.getup_hold_seconds >= 0;
        if (!hold_is_valid) {
            return "task.reference.flow.getup_hold_seconds: 0 or more";
        }
        const audit_is_valid: bool = isFinite(flow.getup_audit_slack) and flow.getup_audit_slack >= 1;
        if (!audit_is_valid) {
            return "task.reference.flow.getup_audit_slack: 1 or more - the motion capture passes its own audit";
        }
        // The rise goal: a cap and a hold of some length.
        const goal: character_flow.RiseGoal = flow.rise_goal;
        const goal_is_valid: bool = isFinite(goal.cap_seconds) and goal.cap_seconds > 0 and
            isFinite(goal.hold_seconds) and goal.hold_seconds >= 0;
        if (!goal_is_valid) {
            return "task.reference.flow.rise_goal: a cap above 0 s and a hold of 0 s or more";
        }
        // The live get-ups: a batch the sampler holds, seconds a get-up needs, and a tracker to give them to.
        if (flow.live_getups.problem()) |why| {
            return why;
        }
        if (flow.live_getups.batch > 0 and flow.then == .stop) {
            return "task.reference.flow.live_getups: a flow alone has no tracker to keep it beside (then .stop)";
        }
        // A night's queue ends a trainer silent for twenty minutes: the progress is said well inside that.
        const progress_is_valid: bool = flow.progress_minutes > 0 and flow.progress_minutes <= 10;
        if (!progress_is_valid) {
            return "task.reference.flow.progress_minutes: above 0, at most 10 - a queue ends a trainer silent for 20";
        }
        const checkpoint_is_valid: bool = isFinite(flow.checkpoint_minutes) and flow.checkpoint_minutes > 0;
        if (!checkpoint_is_valid) {
            return "task.reference.flow.checkpoint_minutes: above 0";
        }
        const persistence: f32 = flow.noise.persistence;
        const persistence_is_valid: bool = isFinite(persistence) and persistence >= 0 and persistence < 1;
        if (!persistence_is_valid) {
            return "task.reference.flow.noise.persistence: 0 (fresh noise each frame) or more, below 1";
        }
        const smoothing: f32 = flow.noise.smoothing;
        const smoothing_is_valid: bool = isFinite(smoothing) and smoothing >= 0 and smoothing < 1;
        if (!smoothing_is_valid) {
            return "task.reference.flow.noise.smoothing: 0 (none) or more, below 1";
        }
        const release: f32 = flow.noise.lock_release;
        const release_is_valid: bool = isFinite(release) and release > 0;
        if (!release_is_valid) {
            return "task.reference.flow.noise.lock_release: above 0 - a locked toe released past this distance";
        }
        if (flow.log_every_updates == 0) {
            return "task.reference.flow.log_every_updates: at least 1";
        }
        if (flow.timing_updates == 0 or flow.flow_timing_updates == 0) {
            return "task.reference.flow: an update timed at least, of each network (timing_updates, " ++
                "flow_timing_updates)";
        }
        const curve_minutes_valid: bool = isFinite(flow.curve_minutes) and flow.curve_minutes >= 0;
        if (!curve_minutes_valid) {
            return "task.reference.flow.curve_minutes: 0 (no curve) or more";
        }
        const curve_seconds_valid: bool = isFinite(flow.curve_seconds) and flow.curve_seconds > 0 and
            flow.curve_seconds <= flow.rollout_seconds;
        if (!curve_seconds_valid) {
            return "task.reference.flow.curve_seconds: above 0, at most the rollouts' seconds";
        }
        return null;
    }
};

/// THE KINEMATIC FLOW's LOGS (`RunFile.flow_log`, `RunFile.autoencoder_log`): a line every
/// `FlowReference.log_every_updates` updates - the update, the phase's minutes so far, the loss of that update's
/// batch, and the rate the update was taken at. The flow's loss is the reference's flow matching loss, the mean over a
/// batch's numbers of the square of spread V - (z_next - z~); the autoencoder's its four terms' sum, the frames'
/// errors and their change's, the latents' size and their change's (`character_flow_kit`).
pub const FlowLog = struct {
    pub const header: []const u8 = "update,minutes,loss,rate\n";
};

/// THE KINEMATIC FLOW's MEASURES (`RunFile.flow_measures`, `character_flow.MotionMeasures`): a line for the takes the
/// flow learned - every range, the clips and their mirror images, together (`takes`) - and two for each rollout
/// (`rollout_NN`): its motion as the flow made it, raw (smoothing 0, the feet free), and as the tracker gets it (the
/// rollouts' smoothing, the feet locked if they are); then the same two over every rollout (`rollouts`). Each line:
/// the smoothing and whether the feet were locked; the frames measured; a planted toe's slip a frame and the share of
/// the toes' frames planted; the joints' change of velocity a frame (the jitter); the hips' lowest and highest. The
/// paper's measures are the raw motion's.
pub const FlowMeasuresLog = struct {
    pub const header: []const u8 =
        "motion,smoothing,feet_locked,frames,foot_slip_cm,contact_share,jitter_cm,lowest_hips_m,highest_hips_m\n";
};

/// THE FLOW's GET-UPS (`RunFile.flow_getups` from the takes' lying frames, `RunFile.flow_fall_getups` from simulated
/// falls, `RunFile.flow_edge_getups` from the lying frames prepared at their window's edge - each free, and asked to
/// rise in its `_asked` twin (`RunFile.askedGetUps`); `FlowReference.getup_probe`): a line a rollout - its index; where
/// it began (the start's row of the flow's table, or the fall's number); the head where it began, as its source has it
/// (the take's frame, the fall's last), and at the rollout's own first frame, as shares of the standing head (the
/// second above the lying share: the rollout began standing, its start not held by the pose code); the start's gap -
/// the pose it began from against that first frame, its code decoded - in centimetres a joint; whether its head rose
/// to the rise share (1 or 0) and how many seconds after its start; the rise it is read against (the take's own from
/// the same frame, 0 where the take lies on to its end; for a fall, the take's from the risen lying frame nearest its
/// pose in the takes' leading axes); its highest head, as a share of standing; a planted toe's slip and the jitter,
/// centimetres a frame; its snap - the fastest joint of its first quarter second
/// (`character_flow.GetUpProbe.snap_seconds`), metres a second; and the seconds its goal asked it to rise in
/// (`character_flow.RiseGoal`: its bar's rise, the cap where the bar never rose or rose later; 0 for a free rollout).
/// Then a line `all`, its columns read in turn as: the starts there were to choose from (the lying frames, or the
/// falls), the rollouts that began standing, those that rose at all, those that rose as their bars ask, those that
/// rose too fast, the median rise in seconds, the median highest head, the starts' mean gap in centimetres a joint, the
/// slip and the jitter of them all, and the median snap. Last a line `takes`: every lying frame's take read on from it
/// - how many rose before their range ends, their median rise in seconds, and the median snap of the takes from there.
pub const FlowGetUpsLog = struct {
    pub const header: []const u8 = "rollout,start,source_head_share,start_head_share,start_gap_cm,risen," ++
        "rise_seconds,bar_rise_seconds,highest_head_share,foot_slip_cm,jitter_cm,start_snap_m_s,asked_seconds\n";
};

/// THE FLOW's CHECKPOINT RECORD (`RunFile.flow_resume`, `FlowReference.checkpoint_minutes`): the phase's minutes - its
/// starts' together - when both networks were last written while the flow trained. Written after the networks, so a
/// record always has its networks beside it.
pub const FlowResume = struct {
    minutes: f32,

    /// The record's text, `.{ .minutes = ... }`, into `buffer`.
    pub fn text(record: FlowResume, buffer: []u8) []const u8 {
        // Cannot fail: a number's line is short.
        return bufPrint(buffer, ".{{ .minutes = {d:.3} }}\n", .{record.minutes}) catch
            panicf(@src(), "a checkpoint's record too long", .{});
    }

    /// A record from its file's text; null when the text is not one. `gpa` is the parser's working memory, freed
    /// before it returns.
    pub fn parse(gpa: Allocator, source: [:0]const u8) ?FlowResume {
        var diagnostics: std.zon.parse.Diagnostics = undefined;
        const options: std.zon.parse.Options = .{
            .gpa = gpa,
            .arena = gpa,
            .source = source,
            .diagnostics = &diagnostics,
        };
        const record: FlowResume = std.zon.parse.fromSlice(FlowResume, options) catch return null;
        const is_valid: bool = isFinite(record.minutes) and record.minutes > 0;
        return if (is_valid) record else null;
    }
};

/// THE FLOW's QUALITY CURVE (`RunFile.flow_curve`, `FlowReference.curve_minutes`): a line a point - the update, the
/// phase's minutes, and the same rollouts sampled then, measured raw (`character_flow.MotionMeasures`), their switches
/// between the clips a minute (`FlowBranchesLog`'s rule) and their novelty: a frame's mean distance from the nearest
/// take frame, in the takes' steps (`character_flow_kit.TakeProjection`) - whether the later hours buy cleaner motion
/// or a closer copy of the takes.
pub const FlowCurveLog = struct {
    pub const header: []const u8 = "update,minutes,foot_slip_cm,contact_share,jitter_cm,lowest_hips_m," ++
        "highest_hips_m,switches_a_minute,novelty_steps\n";
};

/// HOW WELL THE LATENT REBUILDS THE TAKES (`RunFile.latent_fit`, `character_flow.jointGap`): one line - its kind and
/// width, the share of the weighted variance a weighted PCA keeps (empty otherwise), the rebuilt frames against the
/// takes' own: the joints' mean gap and the worst frame's, in centimetres; and the rebuilt frames' novelty, in the
/// takes' steps (`FlowBranchesLog`): the floor a rollout's novelty is read against. A frame latent's kind is its
/// autoencoder's (`trained`, `weighted_pca`), every take frame encoded and decoded; the chunk code's is `chunk_code`,
/// its width the code's, windows of the takes spread over them encoded and each chunk decoded from its frame before.
pub const LatentFitLog = struct {
    pub const header: []const u8 =
        "kind,latent_width,variance_kept,mean_joint_cm,worst_frame_cm,rebuilt_novelty_steps\n";
};

/// THE ROLLOUTS SHOWN EVERY WAY (`RunFile.flow_display`): a line a display - its name, the smoothing, whether the feet
/// are locked, the floor's toe height and the lock's release distance - and every rollout shown so, measured together.
/// The tracker's is `reference`; the others are its open questions, answered on the night's own rollouts.
pub const FlowDisplayLog = struct {
    pub const header: []const u8 = "display,smoothing,feet_locked,toe_height_m,release_m,foot_slip_cm," ++
        "contact_share,jitter_cm,lowest_hips_m,highest_hips_m\n";
};

/// THE ROLLOUTS' BRANCHES (`RunFile.flow_branches`): a line a rollout, then one for all of them (`all`) - its frames,
/// its switches between clips (a clip held half a second or more) in all and a minute, the share of its frames
/// nearest each clip, in the minute's order, and its novelty: a frame's mean distance from the nearest take frame, in
/// the takes' steps, and the share of its frames further than the view's `stray_steps` from every take frame. Then
/// its raw motion measured apart on the frames near the takes and on those strayed from them - a planted toe's slip
/// and the jitter, cm a frame (`character_flow.MotionMeasures.addFrames`): new motion, or broken motion.
pub const FlowBranchesLog = struct {
    pub const header: []const u8 = "rollout,frames,switches,switches_a_minute,dance,get_up,walk,run,novelty_steps," ++
        "strayed_share,slip_near_cm,slip_strayed_cm,jitter_near_cm,jitter_strayed_cm\n";
};

/// THE BRANCH GRAPH (`RunFile.flow_transitions`): a line for every pair of clips, from one to the other - the rollouts'
/// switches between them in all and a minute, how close the takes of the two ever come, in steps of the takes' own
/// (`character_flow_kit.TakeProjection.closestApproaches`), and how far from the takes the rollouts were where they
/// switched, in the same steps (empty for a pair never switched): whether the flow takes the branches the data offers,
/// through the poses it offers them at, and which it invents or leaves.
pub const FlowTransitionsLog = struct {
    pub const header: []const u8 = "from,to,switches,switches_a_minute,closest_takes_steps,steps_at_switch\n";
};

/// THE ROLLOUTS AS CLIPS ON GENO (`RunFile.flow_clips`): a line for each of the minute's own clips and each rollout
/// copied onto Geno, then the two together (`clips`, `rollouts`) - its frames; the inverse kinematics' residual, its
/// mean and worst frame, in cm; the frames a hinge is out of its range, and the worst excess in degrees; the
/// quaternions' sign flips; the largest jump of a joint between two frames, in degrees (`robot_dance.auditClip`); and
/// the robot's own feet following it exactly - their slip while they touch the floor, in cm/s, and the share of feet
/// down (the judge's rule, `robot_track.measureQuality`).
pub const FlowClipsLog = struct {
    pub const header: []const u8 = "clip,frames,residual_mean_cm,residual_worst_cm,range_excess_frames," ++
        "range_worst_excess_deg,sign_flips,jump_worst_deg,foot_slip_cm_s,feet_down_share\n";
};

/// THE RAW ROLLOUTS (`RunFile.flow_rollouts`): every frame the flow sampled, decoded into its normalised pose and
/// nothing more - before the smoothing and the feet - so that any display can be re-run on them after the night
/// (`geno_trainer --flow-views`). Little-endian: the magic `ZFROLL01`, the rollouts, the frames and the pose's width
/// (u32 each), a frame's seconds (f32), then the poses, [frame][rollout][number] as f32.
pub const FlowRollouts = struct {
    pub const magic: *const [8]u8 = "ZFROLL01";
    pub const header_bytes: usize = 8 + 4 * 4;

    rollouts: u32,
    frames: u32,
    width: u32,
    frame_seconds: f32,
    /// The poses, [frame][rollout][number].
    poses: []const f32,

    /// The file's bytes. Memory: with `gpa`, the caller's.
    pub fn encode(rollouts: FlowRollouts, gpa: Allocator) ![]u8 {
        const pose_floats: usize = @as(usize, rollouts.rollouts) * rollouts.frames * rollouts.width;
        assertf(rollouts.poses.len == pose_floats, @src(), "{d} numbers for {d}", .{ rollouts.poses.len, pose_floats });
        const bytes: []u8 = try gpa.alloc(u8, header_bytes + 4 * pose_floats);
        @memcpy(bytes[0..8], magic);
        writeInt(u32, bytes[8..12], rollouts.rollouts, .little);
        writeInt(u32, bytes[12..16], rollouts.frames, .little);
        writeInt(u32, bytes[16..20], rollouts.width, .little);
        writeInt(u32, bytes[20..24], @bitCast(rollouts.frame_seconds), .little);
        for (rollouts.poses, 0..) |number, index| {
            const at: usize = header_bytes + 4 * index;
            writeInt(u32, bytes[at..][0..4], @bitCast(number), .little);
        }
        return bytes;
    }

    /// The rollouts of a file's `bytes` - an error where they are not one. Memory: the poses with `gpa`, the caller's
    /// (`deinit`).
    pub fn decode(gpa: Allocator, bytes: []const u8) !FlowRollouts {
        const holds_header: bool = bytes.len >= header_bytes and eql(u8, bytes[0..8], magic);
        if (!holds_header) {
            return error.NotFlowRollouts;
        }
        const rollout_count: u32 = readInt(u32, bytes[8..12], .little);
        const frame_count: u32 = readInt(u32, bytes[12..16], .little);
        const width: u32 = readInt(u32, bytes[16..20], .little);
        const frame_seconds: f32 = @bitCast(readInt(u32, bytes[20..24], .little));
        const pose_floats: usize = @as(usize, rollout_count) * frame_count * width;
        if (bytes.len != header_bytes + 4 * pose_floats) {
            return error.NotFlowRollouts;
        }
        const poses: []f32 = try gpa.alloc(f32, pose_floats);
        for (poses, 0..) |*number, index| {
            const at: usize = header_bytes + 4 * index;
            number.* = @bitCast(readInt(u32, bytes[at..][0..4], .little));
        }
        const rollouts: FlowRollouts = .{
            .rollouts = rollout_count,
            .frames = frame_count,
            .width = width,
            .frame_seconds = frame_seconds,
            .poses = poses,
        };
        return rollouts;
    }

    /// Frees the poses `decode` read (with its `gpa`).
    pub fn deinit(rollouts: *FlowRollouts, gpa: Allocator) void {
        gpa.free(rollouts.poses);
        rollouts.* = undefined;
    }
};

/// WHERE A RUN's REFERENCE MOTION COMES FROM: the motion's own clips, baked from motion capture (`mocap`), or the
/// rollouts of a KINEMATIC FLOW (`kinematic_flow`, `FlowReference`) - the Control Operators character, trained at the
/// run's start on the minute's four takes and their mirror images, each next frame drawn from the frame before alone,
/// its motion copied onto Geno as the baked clips are. The judge judges the motion's own clips either way: the
/// question is the tracker's, on motion capture it was or was not trained on.
pub const ReferenceMotion = struct {
    source: ReferenceSource = .mocap,
    flow: FlowReference = .{},
};

/// THE GET-UP DATABASE: takes beyond the minute's - LaFAN resolved's get-ups, on Geno's skeleton as the minute's takes
/// are - read from `folder` (a path from the run's folder, or a whole path) as `<name>.bvh` (`Take`). Their skeleton
/// and frame time must be the minute's.
///
///     the flow      a kinematic flow learns them as it learns the minute's (`FlowReference`): each prepared whole,
///                   mirrored, its frames added to the flow's examples after the minute's, read as get-ups wherever
///                   the flow's frames are named by clip
///     tracked       with `tracked`, the tracker learns them too: each copied onto Geno as the baked clips are
///                   (`robot_geno.copyClip`), its mirror image beside it (`copyMirroredClip`), rested on the floor
///                   and trained beside the minute's clips, never judged - their lying frames among the fallen
///                   starts', their falls among the motion a character follows
///
/// None: the minute alone.
pub const GetUpDatabase = struct {
    folder: []const u8 = "",
    takes: []const Take = &.{},
    tracked: bool = false,

    /// ONE TAKE OF THE DATABASE: a BVH file in its folder, named without its extension ("fallAndGetUp1_subject1"),
    /// and the frames learned from it - `count` of them from `first`, or every frame from `first` on where `count` is
    /// 0. The flow prepares the whole take, so a cut's first and last frames are smoothed with the frames around them,
    /// as the minute's cuts are; the tracker copies the cut alone.
    pub const Take = struct {
        name: []const u8,
        first: u32 = 0,
        count: u32 = 0,

        /// The most bytes a take's file may hold: LAFAN1's longest takes are some tens of megabytes of text.
        pub const most_bytes: usize = 256 << 20;
    };

    /// The most takes a database holds: a tracked one is twice as many clips with their mirror images, and the
    /// trainer's progress keeps each clip's recent falls.
    pub const most_takes: usize = 16;

    /// What makes the database unusable, or null: takes with no folder to read them from, more takes than it holds, a
    /// take with no name, or a tracked database with no takes.
    pub fn problem(database: GetUpDatabase) ?[]const u8 {
        if (database.takes.len > 0 and database.folder.len == 0) {
            return "task.getup_database.folder: the folder the database's takes are read from";
        }
        if (database.takes.len > most_takes) {
            return "task.getup_database.takes: at most 16";
        }
        for (database.takes) |take| {
            if (take.name.len == 0) {
                return "task.getup_database.takes: every take named, its file's name without .bvh";
            }
        }
        if (database.tracked and database.takes.len == 0) {
            return "task.getup_database.tracked: takes to track";
        }
        return null;
    }
};

/// THE KEPT RISES MADE WAYS: the bodies' own rises an earlier run kept among its chosen get-ups (`LiveGetUps`,
/// `RunFile.chosenRiseName`) - read from `folder`, a run's folder of chosen get-ups told from this run's folder, the
/// newest `most` of them - each copied onto Geno as a take is, with its mirror image where the run trains the motion's,
/// and added past the trained clips as ways alone: never started on, never blended into. The ways' rule rises by them
/// beside the motion capture - the motion's get-up and the database's takes - the lying frame nearest the body among
/// all of them chosen (`robot_track.WayClips.kept_rises`). A kept rise is a reference a tracker has already followed
/// whole, from a lie its body really fell into, and asks only what a body did: the get-up database grown from the
/// tracker's own successes, the motion capture its fallback (self-imitation, Oh et al., ICML 2018, at the level of the
/// references). A rise kept at another clock than the minute's - a body's own, a pose a decision - is read at the
/// minute's first, as a flow reads it (`character_flow.resampleTake`). `most` 0: none.
pub const KeptRises = struct {
    folder: []const u8 = "",
    most: u32 = 0,

    /// The most rises read: each a clip, twice with its mirror image, in every table of the run.
    pub const most_rises: u32 = 64;

    /// Whether any rise is read.
    pub fn isOn(kept: KeptRises) bool {
        return kept.most > 0;
    }

    /// What makes the kept rises unusable, or null: more than the most, or rises with no folder to read them from.
    pub fn problem(kept: KeptRises) ?[]const u8 {
        if (kept.most > most_rises) {
            return "task.kept_rises.most: at most 64";
        }
        if (kept.most > 0 and kept.folder.len == 0) {
            return "task.kept_rises.folder: a run's folder of chosen get-ups, told from this run's folder";
        }
        return null;
    }
};

pub const GenoRunTask = struct {
    motion: GenoMotion = .dance,
    /// The variants trained beside the motion's clips: none by default.
    variants: ClipVariants = .{},
    /// Where the motion the tracker trains on comes from: the motion's own clips by default, or a kinematic flow's
    /// rollouts (`ReferenceMotion`).
    reference: ReferenceMotion = .{},
    /// The get-up takes beyond the minute's, for a flow to learn and, tracked, for the tracker (`GetUpDatabase`).
    getup_database: GetUpDatabase = .{},
    /// The bodies' own rises an earlier run kept, as ways the rule rises by (`KeptRises`).
    kept_rises: KeptRises = .{},
};

/// PPO's recipe in a `GenoRun`: every field of `PpoRecipe`, its decision interval and DReCon's filter included - PPO
/// decides every `decimation` physics steps (DReCon's 30 Hz over Geno's 60 Hz physics), and each decision a joint's
/// target moves the share `beta` of the way to the new action (always 0.2). Defaulted to `PpoRecipe`'s values.
pub const PpoLearner = struct {
    envs: u32 = (PpoRecipe{}).envs,
    horizon: u32 = (PpoRecipe{}).horizon,
    epochs: u32 = (PpoRecipe{}).epochs,
    minibatch: u32 = (PpoRecipe{}).minibatch,
    gamma: f32 = (PpoRecipe{}).gamma,
    lambda: f32 = (PpoRecipe{}).lambda,
    clip_end: ppo_track.ClipEnd = (PpoRecipe{}).clip_end,
    hidden: u32 = (PpoRecipe{}).hidden,
    learning_rate: f32 = (PpoRecipe{}).learning_rate,
    initial_log_std: f32 = (PpoRecipe{}).initial_log_std,
    normalize: bool = (PpoRecipe{}).normalize,
    assist_start: f32 = (PpoRecipe{}).assist_start,
    assist_batches: u32 = (PpoRecipe{}).assist_batches,
    max_episode_steps: u32 = (PpoRecipe{}).max_episode_steps,
    action_scale: f32 = (PpoRecipe{}).action_scale,
    seed: u64 = (PpoRecipe{}).seed,

    /// Physics steps a decision is held for, and DReCon's filter: the share of a new action a joint's target takes
    /// each decision.
    decimation: u32 = (PpoRecipe{}).decimation,
    beta: f32 = (PpoRecipe{}).beta,
    /// The full `PpoRecipe` this learner is: every field, copied by one loop.
    pub fn recipe(learner: PpoLearner) PpoRecipe {
        var full_recipe: PpoRecipe = .{};
        inline for (@typeInfo(PpoLearner).@"struct".field_names) |field_name| {
            @field(full_recipe, field_name) = @field(learner, field_name);
        }
        return full_recipe;
    }
};

// Every field of PPO's recipe is a field of `PpoLearner` with the same type, and every field of the learner is the
// recipe's: checked when the file compiles. The copy between them is a loop over the fields (`PpoLearner.recipe`);
// without this check, a field added to `PpoRecipe` and forgotten in `PpoLearner` would compile, and a run would
// quietly train with its default.
comptime {
    for (@typeInfo(PpoRecipe).@"struct".field_names) |field_name| {
        if (!@hasField(PpoLearner, field_name)) {
            @compileError("PpoRecipe." ++ field_name ++ " is no field of PpoLearner");
        }
        if (@FieldType(PpoLearner, field_name) != @FieldType(PpoRecipe, field_name)) {
            @compileError("PpoRecipe." ++ field_name ++ " has another type in PpoLearner");
        }
    }
    for (@typeInfo(PpoLearner).@"struct".field_names) |field_name| {
        if (!@hasField(PpoRecipe, field_name)) {
            @compileError("PpoLearner." ++ field_name ++ " is no field of PpoRecipe");
        }
    }
}

/// SuperTrack's recipe in a `GenoRun`: the GPU learner's options (`robot_track_resident.Options`) - every one, copied
/// to it by one loop and held to it when the file compiles - defaulted to the values the training page trains with
/// (`examples/geno_train`: networks and windows sized for a phone, the CAPS smoothness price on), and the action scale
/// the page trains under. SuperTrack acts at every physics step on every actuated joint, unfiltered.
/// WHERE A SUPERTRACK RUN's CHARACTERS ARE SIMULATED. On the CPU, a fleet of `characters` (`robot_track.Fleet`): each
/// decision the host steps every character and records its state into the learner's replay. Or on the device
/// (`robotgpu`): the characters are worlds of the GPU's simulator, which acts through the learner's policy, packs each
/// world's record and copies it into the learner's ring on the GPU, the host keeping only the books of which records
/// belong together, from the flags the device reports (`robot_track.KeptBooks`).
pub const TrainingPhysics = enum { cpu_fleet, device };

/// THE PLANNERS' BUDGET: the share of a run's simulated decisions their lookaheads may take (`planningShareOf`), from
/// `least` to `most`. The planners help the policy back from pushes somewhat bigger than it takes alone; a run's
/// get-ups come from the kinematic flow, trained on get-up takes, not from its planners' search. At the budget's
/// middle, a fifth: eight planners of sixteen candidates, each a second ahead every half second, beside 1,024
/// characters.
pub const PlanningBudget = struct {
    least: f32 = 0.1,
    most: f32 = 0.3,
};

/// THE TEACHER OF A SUPERTRACK RUN ON THE DEVICE (`SuperTrackLearner.teacher`): planners among the characters. At
/// every replan each planner's state is copied into a block of candidate worlds, each candidate lives a plan drawn
/// about the policy through the simulator's own physics, and their mean weighed by their scores becomes the
/// planner's plan (`rbt.PlanningOptions.temperature`).
/// What the planners then do is the policy's teacher: the actions they take from their plans are labels the policy
/// is distilled toward (`robot_track_resident.Phases`), and the candidates' lookaheads - many actions from one state
/// - are batches for the world model and the measure of its gate (`robot_track_resident.Gate`). A replan may refine
/// its plans over several rounds (`rbt.PlanningOptions.rounds`).
///
/// THE PLANNERS ALONE (`rbt.PlanningOptions.alone`): every character a planner, acting from its plans and nothing
/// else - the search on the simulator's own physics, with no network acting. What the characters then do is what
/// planning reaches at the run's budget of candidates, rounds and horizon; the policy, learning from the plans'
/// labels in a first phase that lasts the run, is the planners' student.
///
/// The candidates are worlds of the simulator beside the characters: a run with P planners of C candidates simulates
/// P x C worlds more, and each of its replans steps R rounds of them.
pub const Teacher = struct {
    /// How many of the characters plan - the first of them, so that with several clips, each character on the clip
    /// of its index, the planners are spread over the clips. 0: no teacher.
    planners: u32 = 0,
    /// The newest lookaheads the learner keeps of every candidate (`robot_track_resident.CandidateRecording`): what
    /// the world model's batches of candidates are drawn from, and - those no update has drawn yet - its gate's
    /// windows.
    lookaheads_kept: u32 = 8,
    /// How the planners plan (`robot.PlanningOptions`): the candidates each runs ahead, how often it replans, how
    /// often it follows a plan whole, and how its candidates are drawn.
    planning: rbt.PlanningOptions = .{},
    /// THE WAYS BACK (`robotgpu_host.PlannerWays`): a planner whose character is coming back - in an aftermath, or on
    /// a way - gives each of its drawn candidates a way of the run's own clips, chosen by the candidate's noise, and
    /// lives its best candidate whole, its way with it. Needs clips that hold a way: a get-up, a walk or a run.
    ways: bool = false,
    /// How those planners replan their way (`robot_track.WayReplans`): wide at a return's first choice, the rule's
    /// way first; committed after, a switch only by a margin; a stuck return's planner given up.
    way_replans: robot_track.WayReplans = .{},
    /// What the ways' rule rises by (`robot_track.RiseSource`): the motion's get-up (`mocap`), or a kinematic flow's
    /// get-ups baked from simulated falls (`flow`, `both`) - which a run has where its flow bakes them
    /// (`FlowReference.getup_ways`).
    rise_from: robot_track.RiseSource = .mocap,
    /// THE SHARE OF THE SIMULATION THE PLANNERS MAY TAKE (`PlanningBudget`, `planningShareOf`): a recipe outside it
    /// is refused, but for planners that act alone.
    planning_budget: PlanningBudget = .{},
};

/// THE SHARE OF A RUN's SIMULATED DECISIONS ITS PLANNERS' LOOKAHEADS TAKE (`PlanningBudget`): every
/// `replan_interval` decisions each planner runs its candidates through the plan's horizon, once a round, while each
/// character steps one decision.
///
///     the lookaheads' decisions, a decision   planners x candidates x horizon x rounds / replan interval
///     their share                             that / (characters + that)
///
///     8 x 16 x 30 x 1 / 15 = 256 beside 1,024 characters: 256 / 1,280 = 0.2
///
/// The planners counted are those that plan around the policy, the run's long part: the characters chosen by trouble
/// where the run chooses them (`rbt.PlanningOptions.trouble_planners`), else every planner. Decisions, not seconds: a
/// round's time in its replans (`RoundTimeLog`) is what the trainer reports beside it - small blocks of candidates
/// fill the device less than the characters do. No planners: 0.
pub fn planningShareOf(teacher: Teacher, characters: u32) f32 {
    if (teacher.planners == 0) {
        return 0;
    }
    const planning: rbt.PlanningOptions = teacher.planning;
    const planners_planning: u32 = if (planning.trouble_planners > 0) planning.trouble_planners else teacher.planners;
    const replan_interval: f32 = float(@max(planning.replan_interval, 1));
    const candidates: f32 = float(planners_planning) * float(planning.candidates_per_planner);
    const lookahead_decisions: f32 =
        candidates * float(planning.shape.horizon) * float(planning.rounds) / replan_interval;
    return lookahead_decisions / (float(characters) + lookahead_decisions);
}

/// A SUPERTRACK RUN's LEARNER - ITS DEFAULTS ARE THE FOUNDATION, the control every night is measured against, so a
/// night's recipe says only how its runs differ from it:
///
///     the fleet       1,024 characters on the device, a stiffness per limb in the action, a decision every 2
///                     physics steps (30 Hz over 60), episodes of 300 decisions, a replay of 600
///     the starts      pushes from the first round (0.5 a second, 0.5 to 5 m/s, the top reached in 1.5 h, braked),
///                     the reference blended into another moment of any clip every 3 s, a quarter of the episodes
///                     begun lying, on any lying frame of any trained clip; none held for the judged clips; 6 s
///                     lived on after a fall, 0.5 s held for a return, a quarter of the policy's windows inside
///                     returns
///     a round         10 decisions collected, 10 world model updates and 2 policy updates on 1,024 windows each -
///                     the world model's of 8 decisions, 1,024 wide; the policy's of 20, 680 wide - after a warm-up of
///                     256 decisions; both rates 2.83e-4 on a cosine over 500,000 updates
///     the policy      SuperMimic's reward as its loss, no critic; the root target in its goal; Muon on its hidden
///                     matrix; the action filter at 0.25 (0.5 for the stiffnesses); noise of 0.1 acting and imagined;
///                     its slow average at 0.995 is what is judged
///     the teacher     8 planners - the characters in most trouble - of 16 candidates, a replan every 8 decisions,
///                     the ways back of the run's clips; the ways' rule rising by the motion capture; its recorded
///                     actions a tenth of the policy's updates
///
/// The training page's learner, four characters on the CPU sized for a phone, is `phone`; a test that wants a small
/// learner names it, or its own.
pub const SuperTrackLearner = struct {
    /// Radians of joint offset per unit of action (`robot_geno.supertrack_action_scale`).
    action_scale: f32 = supertrack_action_scale,
    /// Characters simulated side by side while collecting, each living its own episodes: the fleet's size.
    characters: u32 = 1024,
    /// Where the characters are simulated (`TrainingPhysics`).
    physics: TrainingPhysics = .device,
    /// Whether the action carries a stiffness per limb after the joints' offsets, each limb's servo at the stiffness
    /// its character's action gives it (`robot_track.Fleet.Options.limb_stiffness`). Off, the action is the offsets
    /// alone and every limb is at the servo's own stiffness.
    limb_stiffness: bool = true,
    /// Decisions each character's replay keeps: what windows are drawn from - 20 s at 30 decisions a second.
    replay_steps: u32 = 600,
    /// THE CLOCK (`robot_track.Fleet.Options.decide_every`): physics steps per decision - 2 for the policy and the
    /// world model at 30 Hz over 60 Hz physics. Every count of steps in a recipe then counts decisions.
    decide_every: u32 = 2,
    /// The longest episode, in decisions (`robot_track.Fleet.Options.max_steps`): 300 at 30 Hz is 10 s.
    max_steps: u32 = 300,
    /// Windows per update, the world model's window, and the policy's horizon (0: the world model's window) - as the
    /// learner's own options say (`resident.Options`).
    rows: u32 = 1024,
    window: u32 = 8,
    policy_window: u32 = 20,
    /// The share of the policy's windows drawn inside returns when the fleet has returns
    /// (`robot_track_resident.Options.return_window_share`).
    return_window_share: f32 = 0.25,
    /// The time-to-return cost's cap far from the reference (`robot_track_resident.Options.return_cost_cap`).
    return_cost_cap: f32 = 0,
    /// THE WAY BACK UNDER THE DISTANCE: the policy's windows inside returns learned under SuperTrack's distance,
    /// bounded far from the reference, at this weight against the reward, and the distance at which its pull stops
    /// growing (`robot_track_resident.Options.return_distance_weight`, `return_distance_scale`). 0: every window under
    /// the reward.
    return_distance_weight: f32 = 0.05,
    return_distance_scale: f32 = (resident.Options{}).return_distance_scale,
    /// The world model's width, and the policy's.
    hidden: u32 = 1024,
    policy_hidden: u32 = 680,
    /// The world model's form - SuperTrack's two tanh layers, or the normed form's SiLU layers, this many of them -
    /// as the learner's own options say (`robot_track_resident.Options.world_form`).
    world_form: resident.WorldModelForm = (resident.Options{}).world_form,
    world_hidden_layers: u32 = (resident.Options{}).world_hidden_layers,
    /// What the world model's output is - the change of the state, or a projected state the next state is the lerp
    /// toward, `projection_steps` decisions on or at each feature's own pace
    /// (`robot_track_resident.Options.world_output`).
    world_output: resident.WorldOutput = (resident.Options{}).world_output,
    /// The world model's updates alone before the policy's first rollout through it
    /// (`robot_track_resident.Options.world_alone_updates`): 0 for none.
    world_alone_updates: u32 = (resident.Options{}).world_alone_updates,
    /// The two networks' step sizes: 4e-4 over the square root of 2, the batches halved from the reference's.
    world_rate: f32 = 2.8284271e-4,
    policy_rate: f32 = 2.8284271e-4,
    /// The policy's optimiser: its gradient's length bound, each number's bound, Adam's second-moment decay - as the
    /// learner's own options say (`resident.Options.policy_gradient_clip`).
    policy_gradient_clip: f32 = 1,
    /// The world model's gradient bound (`robot_track_resident.Options.world_gradient_clip`).
    world_gradient_clip: f32 = (resident.Options{}).world_gradient_clip,
    /// The skip model's span (`robot_track_resident.Options.skip_span`): 0 for none.
    skip_span: u32 = (resident.Options{}).skip_span,
    /// The world model's skip head and its projection (`robot_track_resident.Options.skip_steps`,
    /// `projection_steps`): no skip head by default.
    skip_steps: u32 = (resident.Options{}).skip_steps,
    projection_steps: u32 = (resident.Options{}).projection_steps,
    /// The skip head's share of the world model's updates (`robot_track_resident.Options.skip_batch_share`).
    skip_batch_share: f32 = (resident.Options{}).skip_batch_share,
    /// Muon on the policy's hidden matrix (`robot_track_resident.Options.policy_muon`); the world model's always.
    policy_muon: bool = true,
    /// The root target in the policy's goal (`robot_track_resident.Options.root_target`), on by default - off, its
    /// slots zero, SuperTrack's own goal. With it, the root's cost in the policy's loss, its shares of the bodies'
    /// weight (`robot_track_resident.Options.root_cost`).
    root_target: bool = (resident.Options{}).root_target,
    root_cost: robot_track.RootCostShares = (resident.Options{}).root_cost,
    /// The policy's skip steps after its single ones (`robot_track_resident.Options.policy_skip_steps`).
    policy_skip_steps: u32 = (resident.Options{}).policy_skip_steps,
    /// The skip head's consistency and its target's decay (`robot_track_resident.Options.skip_consistency_share`,
    /// `world_average_decay`).
    skip_consistency_share: f32 = (resident.Options{}).skip_consistency_share,
    world_average_decay: f32 = (resident.Options{}).world_average_decay,
    /// The world model's running statistics: its change's floors, the epsilons its spreads take and its moments'
    /// limit (`robot_track_resident.Options.world_statistics`).
    world_statistics: resident.WorldStatistics = (resident.Options{}).world_statistics,
    policy_element_clip: f32 = 0.1,
    policy_beta2: f32 = 0.95,
    /// The rates' schedule: a cosine over this many of each network's updates down to a floor share (0: constant
    /// rates) - as the learner's own options say (`resident.Options.rate_decay_updates`).
    rate_decay_updates: u32 = 500_000,
    rate_floor_share: f32 = (resident.Options{}).rate_floor_share,
    /// Exploration noise, in units of the policy's raw output, in the simulator while collecting
    /// (`robot_track_resident.Options.sigma`).
    sigma: f32 = (resident.Options{}).sigma,
    /// The noise on the policy's actions in its rollouts through the world model (`robot_track_resident.Options
    /// .rollout_sigma`): the acting noise's 0.1 - XMimic's is 0.
    rollout_sigma: f32 = 0.1,
    /// The exploration noise's filter while collecting (`robot_track_resident.Options.exploration_filter`): the share
    /// of a new draw in each action's noise at a decision - the action filter's noise without its delay of the
    /// action. 1, white noise; below it, on the device alone.
    exploration_filter: f32 = (resident.Options{}).exploration_filter,
    /// The exploration's growth with trouble while collecting (`robot_track_resident.Options.exploration_trouble`):
    /// each character's spread times 1 + this times its trouble, from its bodies' distance from the re-anchored
    /// reference at `trouble_scale` metres. 0, none; above it, on the device alone.
    exploration_trouble: f32 = (resident.Options{}).exploration_trouble,
    trouble_scale: f32 = (resident.Options{}).trouble_scale,
    /// The action filter: the share of the chosen action in the action the fleet is given at each decision, the rest
    /// the action given before (`robot_track_resident.Options.filter`). 1 is no filter.
    filter: f32 = (resident.Options{}).filter,
    /// The action filter's share for the limbs' stiffnesses, as `filter` is the joints' offsets'
    /// (`robot_track_resident.Options.stiffness_filter`). 1 is no filter.
    stiffness_filter: f32 = (resident.Options{}).stiffness_filter,
    /// Whether the policy sees the action applied before its decision (`robot_track_resident.Options.sees_applied`).
    sees_applied: bool = (resident.Options{}).sees_applied,
    /// The price on the raw action's size, and the smoothness price along a window (CAPS): without it the policy's
    /// actions jump by most of their size from one step to the next.
    w_action: f32 = (resident.Options{}).w_action,
    w_smooth: f32 = 1.0,
    /// What the policy's loss scores its rollouts by (`robot_track_resident.PolicyObjective`): SuperMimic's reward -
    /// under which the two prices above are not charged - or SuperTrack's distance.
    policy_objective: resident.PolicyObjective = .super_mimic_reward,
    /// The reward's discount a decision (`robot_track_resident.Options.policy_discount`).
    policy_discount: f32 = (resident.Options{}).policy_discount,
    /// The critic of SuperMimic's reward, under the reward as the loss (`robot_track_resident.Options.
    /// policy_bootstrap`): off by default.
    policy_bootstrap: bool = (resident.Options{}).policy_bootstrap,
    /// The return past the horizon without a critic, as a share of a perfect tracker's
    /// (`robot_track_resident.Options.policy_horizon_share`): the price of a fall anywhere in the policy's window. 0,
    /// none, by default; from 0 to 1, under the reward, with no critic, at a discount below 1.
    policy_horizon_share: f32 = (resident.Options{}).policy_horizon_share,
    /// The failure barrier in the policy's loss (`robot_latent_kit.FailureBarrier`): off - weight 0 - by default; a
    /// run that is to learn recovery gives it a weight, so the policy feels the failure rule's cliff before the fall.
    barrier: @FieldType(resident.Options, "barrier") = .{},
    /// Whether SuperTrack's critic trains, and its settings (`robot_latent_kit.LatentCritic`): off by default.
    train_critic: bool = false,
    critic: @FieldType(resident.Options, "critic") = .{},
    /// The value tail in SuperTrack's policy loss, at its full weight, and the policy updates it ramps up over (it
    /// needs the critic): off - 0 - by default.
    value_tail: f32 = 0,
    value_tail_ramp_updates: u32 = 1000,
    /// The tail's pessimism (beta): the critic's heads' mean plus beta of their spread. 0 reads the plain mean.
    value_tail_pessimism: f32 = 0,
    /// Which policy acts - the Gaussian one, or a flow policy learning through FlowDPG and acting with each
    /// character's drifting noise (`robot_latent_kit.PolicyActor`, `FlowSettings`).
    actor: @FieldType(resident.Options, "actor") = .gaussian,
    flow: @FieldType(resident.Options, "flow") = .{},
    /// Planning for characters in danger (`robot_track_resident.PlanningSettings`); off unless enabled.
    planning: @FieldType(resident.Options, "planning") = .{},
    /// Pushes from outside while collecting (`robot_track.Pushes`): from the first round, half a push a second of 0.5
    /// to 5 m/s, the top speed reached over 1.5 hours and braked while the characters come back too rarely - none,
    /// `.{}`.
    pushes: robot_track.Pushes = .{
        .rate_per_second = 0.5,
        .speed_min = 0.5,
        .speed_max = 5,
        .full_hours = 1.5,
        .brake = .{ .come_back_bar = 0.6 },
    },
    /// The reference's skips while collecting (`robot_track.ReferenceSkips`): none by default; begun with the pushes.
    skips: robot_track.ReferenceSkips = .{},
    /// The reference's blends while collecting (`robot_track.ReferenceBlends`): at random moments the reference blends
    /// into another moment of a clip - across the run's clips where asked - over a fraction of a second, begun with
    /// the pushes: every 3 s a character, over 0.3 s, into any trained clip - none, `.{}`.
    blends: robot_track.ReferenceBlends = .{ .rate_per_second = 0.333, .seconds = 0.3, .across_clips = true },
    /// The drifted starts (`rbt.DriftStarts`, the return lane's): a share of the episodes begin with their reference
    /// moved 1 to 3 m along the floor, so the policy learns to walk back to where its reference is; none by default;
    /// begun with the pushes.
    drift_starts: rbt.DriftStarts = .{},
    /// The fallen starts (`rbt.FallenStarts`, the return lane's): a share of the episodes begin with the character
    /// lying as the run's lying frames lie (the fleet finds them in the clips), its reference an ordinary drawn moment
    /// placed on it, so the policy learns to get up and walk on from the floor; a quarter, begun with the pushes -
    /// none, `.{}`.
    fallen_starts: rbt.FallenStarts = .{ .share = 0.25 },
    /// The share of the starts held for the judged clips - the motion's own and their mirror images - however many
    /// clips the run trains on besides (`robot_track.Fleet.Options.judged_start_share`, `rbt.JudgedStarts`): with a
    /// database tracked they are a few clips among a hundred, and a share of the starts as small, while the judge
    /// reads them alone. 0, none held: every start drawn over the trained clips. A run whose judged clips are judged
    /// alone (it trains on a flow's rollouts) holds none.
    judged_start_share: f32 = 0,
    /// Where new episodes start along each clip (`robot_track.ResetCurriculum`): XMimic's - SuperMimic's curriculum
    /// in bins of a second (half uniform, the rest toward the bins of low return and by their long-run weights), with
    /// BlinkMimic's starts before recent failures over it (three tenths of the starts, a bin before where characters
    /// fail now). The bins' returns are discounted 0.983 a decision: XMimic's 0.99 a step of 50 Hz, in seconds at our
    /// 30 decisions a second, as the policy's own discount is. A bin of 0 seconds starts every episode uniformly along
    /// its clip.
    curriculum: robot_track.ResetCurriculum = .{ .bin_seconds = 1, .discount = 0.983 },
    /// The physics' tasks (`robot_track.Fleet.Options.physics_threads`): the characters' physics steps split over this
    /// many threads, every core with 0 - the run's numbers the same whatever it is.
    physics_threads: u32 = 0,
    /// Decisions a character lives on after its fall, and the share of the fleet's characters that do
    /// (`robot_track.Fleet.Options.aftermath_steps`, `aftermath_share`): 180, 6 s - time to rise and return - for
    /// every character. At least one: the replay records the state each decision starts from, so a character reset at
    /// its fall would leave the state the fall reached unrecorded, and the transition across the limit in no window of
    /// the world model's. Living one decision on records it - flagged after the loss, the last record of its episode -
    /// as XMimic's buffer keeps every transition's next state, the terminal one included. Longer aftermaths give the
    /// world model what follows a fall too. The policy's starts are never after a loss.
    aftermath_steps: u32 = 180,
    aftermath_share: f32 = 1.0,
    /// Steps in a row holding the reference again for a character in its aftermath to have returned, its episode going
    /// on (`robot_track.Fleet.Options.return_steps`): 15, half a second. 0, no returns - every aftermath ends its
    /// episode.
    return_steps: u32 = 15,
    /// The share of the world model's updates on a planner's candidates' lookaheads, while the learner records them
    /// (`robot_track_resident.Options.candidate_batch_share`): none - the lookaheads teach the policy through its
    /// labels, not the world model.
    candidate_batch_share: f32 = 0,
    /// The weight of the policy's distillation toward the planners' labels, beside its rollout's
    /// (`robot_track_resident.Options.label_weight`).
    label_weight: f32 = (resident.Options{}).label_weight,
    /// The policy's slow average's decay (`robot_track_resident.Options.policy_average_decay`): what the judge, the
    /// probes and the policy file read. 0: none.
    policy_average_decay: f32 = 0.995,
    /// The training's two phases (`robot_track_resident.Phases`): here no phase of the teacher alone and no ramp -
    /// the planners' recorded actions a tenth of the policy's updates from the first iteration.
    phases: resident.Phases = .{
        .enabled = true,
        .phase_one_iterations = 0,
        .ramp_iterations = 0,
        .label_share_after_ramp = 0.1,
    },
    /// The teacher's planners, for a run on the device (`Teacher`): the 8 characters in most trouble, 16 candidates
    /// each, a replan every 8 decisions, the plan followed whole after half the replans; a planner coming back gives
    /// each candidate a way of the run's clips, and the ways' rule rises by the motion capture. None, `.{}`.
    teacher: Teacher = .{
        .planners = 8,
        .lookaheads_kept = 4,
        .planning = .{
            .candidates_per_planner = 16,
            .replan_interval = 8,
            .plan_following_share = 0.5,
            .trouble_planners = 8,
        },
        .ways = true,
        .rise_from = .mocap,
    },
    /// THE TRACKER FROM ANOTHER RUN's FILE (`RunFile.tracker_networks`, `tracker.znet`): a path from the run's own
    /// folder, or a whole path - the networks the run starts from, every part this run's learner has a place for, taken
    /// where the file holds it shaped as this learner's (`robot_track_resident.Resident.importTracker`): the world
    /// model, the policy, their averages and the normaliser among them. Taken only at the run's first start; a run
    /// carrying on from its own state takes that. A dry run reads the file of the same name in that run's own dry run,
    /// and starts from nothing where there is none. Empty: the learner as it is made.
    start_from: []const u8 = "",
    /// One round: this many decisions collected, then this many updates of each network.
    collect: u32 = 10,
    world_updates: u32 = 10,
    policy_updates: u32 = 2,
    seed: u64 = (resident.Options{}).seed,
    /// The warm-up: decisions collected before the first update (`robot_track_resident.Options.warmup_decisions`) -
    /// 256; at most the replay's length. 0: none.
    warmup_decisions: u32 = 256,
    /// The policy's rate boost (`robot_track_resident.RateBoost`): XMimic's multiplier 4 for 1,400 rounds, then a ramp
    /// over 300; off by default.
    policy_rate_boost: resident.RateBoost = .{},

    /// THE TRAINING PAGE's LEARNER, sized for a phone: four characters on the CPU fleet - Geno's physics step costs
    /// about 0.6 ms there, and a round of eight characters (16 collected steps each) overran the page's frame budget
    /// before the GPU had done anything - deciding at every physics step, both networks 64 wide on 16 windows, one
    /// update of each a round, SuperTrack's distance as the policy's loss; no pushes, no blends, no starts lying, no
    /// returns, no planners. Every other setting the foundation's; each setting here the fleet's own default or the
    /// device learner's (`robot_track.Fleet.Options`, `robot_track_resident.Options`) where it has one.
    pub const phone: SuperTrackLearner = .{
        .characters = 4,
        .physics = .cpu_fleet,
        .limb_stiffness = false,
        .replay_steps = 256,
        .decide_every = (robot_track.Fleet.Options{}).decide_every,
        .max_steps = (robot_track.Fleet.Options{}).max_steps,
        .rows = 16,
        .policy_window = 0,
        .return_distance_weight = 0,
        .hidden = 64,
        .policy_hidden = 64,
        .world_rate = (resident.Options{}).world_rate,
        .policy_rate = (resident.Options{}).policy_rate,
        .policy_gradient_clip = (resident.Options{}).policy_gradient_clip,
        .policy_muon = (resident.Options{}).policy_muon,
        .policy_element_clip = (resident.Options{}).policy_element_clip,
        .policy_beta2 = (resident.Options{}).policy_beta2,
        .rate_decay_updates = (resident.Options{}).rate_decay_updates,
        .rollout_sigma = (resident.Options{}).rollout_sigma,
        .policy_objective = (resident.Options{}).policy_objective,
        .pushes = .{},
        .blends = .{},
        .fallen_starts = .{},
        .aftermath_steps = 1,
        .return_steps = 0,
        .candidate_batch_share = (resident.Options{}).candidate_batch_share,
        .policy_average_decay = (resident.Options{}).policy_average_decay,
        .phases = .{},
        .teacher = .{},
        .collect = 16,
        .world_updates = 1,
        .policy_updates = 1,
        .warmup_decisions = (resident.Options{}).warmup_decisions,
    };

    /// The GPU learner's options: every field but the fleet's (the action scale, the characters, the replay's length),
    /// copied by one loop.
    pub fn options(learner: SuperTrackLearner) resident.Options {
        var learner_options: resident.Options = .{};
        inline for (@typeInfo(resident.Options).@"struct".field_names) |field_name| {
            @field(learner_options, field_name) = @field(learner, field_name);
        }
        return learner_options;
    }
};

/// The task a SuperTrack learner trains on (`robot_track.Task`): Geno's (`robot_geno.tracking_task`: its servo, its
/// floor and its reward), its episodes ending at SuperMimic's fall alone - the root's height off the reference root's,
/// or its lean from upright, past SuperMimic's limits in Geno's metres (`robot_track.TerminationRule`, the foundation's
/// termination) - not when the character loses the reference by Geno's own rule. No grace after a reset, as in
/// SuperMimic, BlinkMimic and XMimic: the rule is asked from an episode's first decision. A short episode still feeds
/// the learner: a policy's start is any record with a horizon of its clip ahead, wherever its episode ended
/// (`robot_track.Replay.Books.sampleStart`). The judge ends its episodes at the same fall, with Geno's own limits
/// watched beside it (`robot_track.judgeTask`).
pub fn superTrackTrainingTask() robot_track.Task {
    var training_task: robot_track.Task = tracking_task;
    training_task.termination_rule = .super_mimic_fall;
    return training_task;
}

// Every option of the GPU learner is a field of `SuperTrackLearner`, with the same type, and every field of the learner
// but the fleet's (the action scale, the characters and where they are simulated, the limbs' stiffness, the replay's
// length, the pushes, the skips and the blends, the aftermath) and the teacher's planners is an option:
// checked when the file compiles, so that an option added to the learner reaches the run file, and a run file never
// holds a setting nothing reads.
comptime {
    // Every field's name against the fleet's fourteen, character by character: more than the default quota.
    @setEvalBranchQuota(4000);
    for (@typeInfo(resident.Options).@"struct".field_names) |field_name| {
        if (!@hasField(SuperTrackLearner, field_name)) {
            @compileError("robot_track_resident.Options." ++ field_name ++ " is no field of SuperTrackLearner");
        }
        if (@FieldType(SuperTrackLearner, field_name) != @FieldType(resident.Options, field_name)) {
            @compileError("SuperTrackLearner." ++ field_name ++ " has another type than the learner's option");
        }
    }
    for (@typeInfo(SuperTrackLearner).@"struct".field_names) |field_name| {
        const is_fleets: bool = eql(u8, field_name, "action_scale") or eql(u8, field_name, "characters") or
            eql(u8, field_name, "replay_steps") or eql(u8, field_name, "pushes") or eql(u8, field_name, "skips") or
            eql(u8, field_name, "blends") or eql(u8, field_name, "drift_starts") or
            eql(u8, field_name, "fallen_starts") or eql(u8, field_name, "judged_start_share") or
            eql(u8, field_name, "aftermath_steps") or eql(u8, field_name, "aftermath_share") or
            eql(u8, field_name, "return_steps") or eql(u8, field_name, "decide_every") or
            eql(u8, field_name, "max_steps") or
            eql(u8, field_name, "curriculum") or eql(u8, field_name, "physics_threads") or
            eql(u8, field_name, "physics") or eql(u8, field_name, "limb_stiffness") or
            eql(u8, field_name, "teacher");
        // The tracker's start file is the trainer's to read, before the learner's first round.
        const is_trainers: bool = eql(u8, field_name, "start_from");
        if (!is_fleets and !is_trainers and !@hasField(resident.Options, field_name)) {
            @compileError("SuperTrackLearner." ++ field_name ++ " is no option of the GPU learner");
        }
    }
}

/// Which version of the TD-MPC family an EfficientTDMPC run trains (`robot_bmpc.Bmpc(T).Config`): EfficientTDMPC's
/// Table 2, or BMPC's own settings beneath it.
pub const TdmpcPreset = enum {
    efficient_tdmpc,
    bmpc,
};

/// The agent an EfficientTDMPC run trains on Geno: f32 throughout, as its GPU form computes.
pub const TdmpcAgent = robot_bmpc.Bmpc(f32);

/// EfficientTDMPC's recipe in a `GenoRun`: the preset (`TdmpcPreset`), and the settings a run most often changes -
/// each null unless the run changes it, null meaning the preset's own value (`robot_bmpc.Bmpc(T).Config`). So the
/// preset is the one source of its numbers, and a run that chooses BMPC trains BMPC's settings, not EfficientTDMPC's
/// under BMPC's name. The action scale and the seed are the run's own.
///
/// EfficientTDMPC learns a WORLD MODEL in a latent space - an encoder from observations to a latent state, dynamics
/// that predict the next latent state from a state and an action, a reward and a value - and acts by PLANNING in it:
/// at every decision it tries candidate sequences of actions in the model and acts on the best one's first. A policy
/// network learns to imitate the planner, so that it can act on its own and seed the planner's search.
pub const TdmpcLearner = struct {
    preset: TdmpcPreset = .efficient_tdmpc,
    /// Physics steps a decision is held for, and DReCon's filter: EfficientTDMPC acts through DReCon's controller as
    /// PPO does (`robot_track_env.TrackEnv`), at DReCon's values until a measurement chooses its own.
    decimation: u32 = (PpoRecipe{}).decimation,
    beta: f32 = (PpoRecipe{}).beta,
    /// Radians of joint offset per unit of action: PPO's until a measurement chooses its own.
    action_scale: f32 = student_scale,
    /// The latent state's width, and the hidden width of every network that reads or writes it.
    latent_width: ?u32 = null,
    hidden_width: ?u32 = null,
    /// Dynamics heads trained side by side - an ensemble. Where they agree the model is sure; where they disagree
    /// it is guessing, and the planner scores a plan by their average.
    dynamics_heads: ?u32 = null,
    /// Decisions the acting planner looks ahead, and the reanalyze planner - the one that re-plans stored states
    /// with the newest model, to give the policy better targets to imitate.
    acting_horizon: ?u32 = null,
    reanalyze_horizon: ?u32 = null,
    /// PESSIMISM: the standard deviations of the heads' disagreement a reanalyzed plan pays. A plan through states the
    /// model is unsure of is scored down, so the policy learns to stay where the model is right - worth it where the
    /// agent can fail early, as by a fall on the dance (the preset's value there: 10).
    pessimism: ?f32 = null,
    /// Adam's step size, for every network.
    learning_rate: ?f32 = null,
    /// Windows of stored steps each update learns from: the batch, drawn from the replay of everything collected.
    windows: ?u32 = null,
    seed: u64 = 1,
    /// The characters trained side by side, each its own environment (`robot_bmpc_dance.TrackCharacter`).
    characters: u32 = 8,
    /// Physics steps a character lives on after losing the reference before its episode is cut: its fall, rewarded
    /// as the task rewards it, is how the agent learns what losing the reference is worth - it models no termination
    /// (`robot_bmpc.Bmpc(T).EpisodeEnding.terminated`). One second.
    aftermath_steps: u32 = 60,
    /// Physics steps an episode lasts at most - ten seconds, so 300 decisions at DReCon's interval: the agent's
    /// discount comes from that length (`TdmpcLearner.episodeDecisions`, `robot_bmpc.Bmpc(T).discountFor`).
    max_episode_steps: u32 = 600,
    /// Decisions each character's replay keeps: BMPC keeps a million steps of its one environment; eight characters
    /// keep a hundred thousand each.
    replay_steps: u32 = 100_000,
    /// Updates per decision of each character: BMPC's and EfficientTDMPC's one.
    update_to_data: u32 = 1,

    /// The decisions an episode lasts at most: its physics steps over the interval a decision is held for.
    pub fn episodeDecisions(learner: TdmpcLearner) u32 {
        const held_steps: u32 = @max(learner.decimation, 1);
        return learner.max_episode_steps / held_steps;
    }

    /// The agent's whole configuration: the preset's (`TdmpcAgent.Config.efficientTdmpc` with episodes that can end
    /// early - a fall cuts one - or `.bmpc`), its discount from the episode's length, and every setting the run names
    /// in place of the preset's.
    pub fn agentConfig(learner: TdmpcLearner) TdmpcAgent.Config {
        const episode_decisions: usize = learner.episodeDecisions();
        const episodes_can_end_early: bool = true;
        var config: TdmpcAgent.Config = switch (learner.preset) {
            .efficient_tdmpc => .efficientTdmpc(episode_decisions, episodes_can_end_early),
            .bmpc => .bmpc(episode_decisions),
        };
        if (learner.latent_width) |latent_width| {
            config.latent_width = latent_width;
        }
        if (learner.hidden_width) |hidden_width| {
            config.hidden_width = hidden_width;
        }
        if (learner.dynamics_heads) |dynamics_heads| {
            config.dynamics_heads = dynamics_heads;
        }
        if (learner.acting_horizon) |acting_horizon| {
            config.acting.horizon = acting_horizon;
        }
        if (learner.reanalyze_horizon) |reanalyze_horizon| {
            config.reanalyzing.horizon = reanalyze_horizon;
        }
        if (learner.pessimism) |pessimism| {
            config.reanalyzing.pessimism = pessimism;
        }
        if (learner.learning_rate) |learning_rate| {
            config.learning_rate = learning_rate;
        }
        if (learner.windows) |windows| {
            config.windows = windows;
        }
        return config;
    }

    /// The agent's schedule: BMPC's - five episodes of random actions in every character (at least 1000 decisions),
    /// a burst of that many updates, then `update_to_data` updates per character after every decision.
    pub fn schedule(learner: TdmpcLearner) TdmpcAgent.Schedule {
        return .bmpc(learner.characters, learner.episodeDecisions(), learner.update_to_data);
    }
};

/// What makes a teacher's settings impossible (`Teacher`), named under `prefix` (`learner.supertrack.teacher.` in a
/// `GenoRun`) - nothing without planners; with them: no more planners than `characters`, two candidates a planner at
/// least, a replan every decision or less often, a lookahead kept, a following share that is a share, a drawing
/// whose noises are zero or more and whose reach is above zero, a plan of two knots or more over a decision or more, a
/// loss's cost of zero or more, a round at least and a rounds' share that is a share,
/// planners that act alone every character and none chosen by trouble, and planners chosen by trouble no more than
/// the planners, around the policy, their trouble projected zero or more decisions; with ways, one round and
/// planners that do not act alone.
fn teacherProblem(
    comptime prefix: []const u8,
    teacher: Teacher,
    characters: u32,
) ?[]const u8 {
    if (teacher.planners == 0) {
        return null;
    }
    if (teacher.planners > characters) {
        return prefix ++ "planners: at most the characters - a planner is a character";
    }
    const planning: rbt.PlanningOptions = teacher.planning;
    // A planner chooses among its candidates: its warm start, and one drawn about it at least - and the world
    // model's gate measures it on two candidates of one replan.
    if (planning.candidates_per_planner < 2) {
        return prefix ++ "planning.candidates_per_planner: 2 or more - the warm start and a candidate drawn about it";
    }
    if (planning.replan_interval == 0) {
        return prefix ++ "planning.replan_interval: 1 or more decisions";
    }
    if (teacher.lookaheads_kept == 0) {
        return prefix ++ "lookaheads_kept: 1 or more";
    }
    // A way is chosen whole, its planner's best candidate lived: in one round, not refined about a mean - and never by
    // planners acting alone from the servo's first phase, whose whole actions read no way.
    if (teacher.ways and planning.rounds != 1) {
        return prefix ++ "planning.rounds: 1 with ways - a way is chosen whole, in one round";
    }
    if (teacher.ways and planning.alone) {
        return prefix ++ "ways: not with planners alone - the ways are the returns' planners'";
    }
    // A NaN is no share: it fails both comparisons.
    const is_share: bool = planning.plan_following_share >= 0 and planning.plan_following_share <= 1;
    if (!is_share) {
        return prefix ++ "planning.plan_following_share: from 0 to 1";
    }
    const drawing: rbt.PlanDrawing = planning.drawing;
    const noises = [_]f32{ drawing.offset_noise_spreads, drawing.stiffness_noise_spreads };
    const noise_problems = [_][]const u8{
        prefix ++ "planning.drawing.offset_noise_spreads: 0 or more",
        prefix ++ "planning.drawing.stiffness_noise_spreads: 0 or more",
    };
    for (noises, noise_problems) |noise, noise_problem| {
        const is_noise_usable: bool = noise >= 0 and isFinite(noise);
        if (!is_noise_usable) {
            return noise_problem;
        }
    }
    const is_reach_usable: bool = drawing.offset_reach_radians > 0 and isFinite(drawing.offset_reach_radians);
    if (!is_reach_usable) {
        return prefix ++ "planning.drawing.offset_reach_radians: above 0";
    }
    // The candidates' weights read each score's distance from the best in the temperature times their spread: a
    // temperature of 0 would divide by nothing (`robotgpu_host.candidateWeights`).
    const is_temperature_usable: bool = planning.temperature > 0 and isFinite(planning.temperature);
    if (!is_temperature_usable) {
        return prefix ++ "planning.temperature: above 0";
    }
    // The plans' shape: a line of two knots at least, over a decision at least; a loss that costs, never pays.
    if (planning.shape.knot_count < 2) {
        return prefix ++ "planning.shape.knot_count: 2 or more - a plan is a line";
    }
    if (planning.shape.horizon == 0) {
        return prefix ++ "planning.shape.horizon: 1 or more decisions";
    }
    const is_loss_cost_usable: bool = planning.loss_cost >= 0 and isFinite(planning.loss_cost);
    if (!is_loss_cost_usable) {
        return prefix ++ "planning.loss_cost: 0 or more";
    }
    // A replan's rounds: the first at least, each later one at a share of the last's spread that is a share.
    if (planning.rounds == 0) {
        return prefix ++ "planning.rounds: 1 or more - the first round is the replan itself";
    }
    const is_round_share_usable: bool = planning.round_spread_share > 0 and planning.round_spread_share <= 1;
    if (!is_round_share_usable) {
        return prefix ++ "planning.round_spread_share: above 0, at most 1";
    }
    // Planners that act alone are every character, and plan whole actions throughout: none is chosen by trouble,
    // which plans around a policy.
    if (planning.alone and teacher.planners != characters) {
        return prefix ++ "planning.alone: every character a planner (planners as many as the characters)";
    }
    if (planning.alone and planning.trouble_planners > 0) {
        return prefix ++ "planning.alone: no trouble_planners - planners that act alone plan whole actions";
    }
    // The planners chosen by trouble take the blocks of the teacher's planners, and start from the policy itself.
    if (planning.trouble_planners > teacher.planners) {
        return prefix ++ "planning.trouble_planners: at most the planners - each takes a planner's block of candidates";
    }
    const lookahead: f32 = planning.trouble_lookahead_decisions;
    const is_lookahead_usable: bool = lookahead >= 0 and isFinite(lookahead);
    if (!is_lookahead_usable) {
        return prefix ++ "planning.trouble_lookahead_decisions: 0 or more";
    }
    // The returns' first moments, and the potential that ranks them: the way back's three times each divide by a
    // rate, the turn left is blended across a span, and the reward forgone is a finite one.
    const return_seconds: f32 = planning.return_planning_seconds;
    const is_return_seconds_usable: bool = return_seconds >= 0 and isFinite(return_seconds);
    if (!is_return_seconds_usable) {
        return prefix ++ "planning.return_planning_seconds: 0 or more";
    }
    const potential: rbt.ReturnPotential = planning.return_potential;
    const are_rates_usable: bool = potential.rise_height > 0 and potential.walk_speed > 0 and
        potential.turn_rate > 0 and potential.rise_seconds >= 0;
    if (!are_rates_usable) {
        return prefix ++ "planning.return_potential: a rise height, a walk speed and a turn rate above 0";
    }
    const is_blend_usable: bool = potential.near_distance >= 0 and potential.far_distance > potential.near_distance;
    if (!is_blend_usable) {
        return prefix ++ "planning.return_potential: far_distance above near_distance, both 0 or more";
    }
    const is_reward_usable: bool = potential.reward_per_decision > 0 and isFinite(potential.reward_per_decision);
    if (!is_reward_usable) {
        return prefix ++ "planning.return_potential: a finite reward a decision above 0";
    }
    // Rising must always shorten the way back: the rise's time above the quarter turn a body on the floor is counted
    // (`ReturnPotential.secondsToReturn`).
    const quarter_turn_seconds: f32 = 0.5 * pi / potential.turn_rate;
    if (potential.rise_seconds <= quarter_turn_seconds) {
        return prefix ++ "planning.return_potential: rise_seconds above the time of a quarter turn";
    }
    // The plans the flow learns from: a share of them, ranked in a window of at least one.
    const teach_share: f32 = planning.teach_share;
    const is_teach_share_usable: bool = teach_share > 0 and teach_share <= 1;
    if (!is_teach_share_usable) {
        return prefix ++ "planning.teach_share: above 0, at most 1";
    }
    if (planning.teach_window == 0) {
        return prefix ++ "planning.teach_window: at least 1";
    }
    // THE BUDGET, last: the planners' lookaheads' share of the simulation within it (`planningShareOf`) - but for
    // planners that act alone, whose run is the search itself.
    const budget: PlanningBudget = teacher.planning_budget;
    const is_budget_usable: bool = budget.least >= 0 and budget.least <= budget.most and budget.most <= 1;
    if (!is_budget_usable) {
        return prefix ++ "planning_budget: shares from 0 to 1, the least at most the most";
    }
    const share: f32 = planningShareOf(teacher, characters);
    const within_budget: bool = share >= budget.least and share <= budget.most;
    if (!planning.alone and !within_budget) {
        return prefix ++ "planners: their lookaheads' share of the simulation is outside planning_budget - " ++
            "planners, candidates, the horizon or the replan interval to change (the trainer says the share)";
    }
    return null;
}

/// What makes a run's way back under the distance impossible (`SuperTrackLearner.return_distance_weight`), named under
/// `prefix`: a weight of 0 or more and a scale above 0; and, with a weight, windows for it to learn and the loss it
/// learns them from - returns in the fleet (`return_steps`) and a share of the policy's windows drawn inside them
/// (`return_window_share`), SuperMimic's reward as the loss (`policy_objective`), and no critic past the horizon
/// (`policy_bootstrap`), whose bootstrap would reach the windows' last states.
fn returnDistanceProblem(comptime prefix: []const u8, learner: SuperTrackLearner) ?[]const u8 {
    const weight: f32 = learner.return_distance_weight;
    const is_weight: bool = weight >= 0 and isFinite(weight);
    if (!is_weight) {
        return prefix ++ "return_distance_weight: 0 or more";
    }
    const scale: f32 = learner.return_distance_scale;
    const is_scale: bool = scale > 0 and isFinite(scale);
    if (!is_scale) {
        return prefix ++ "return_distance_scale: above 0";
    }
    if (weight == 0) {
        return null;
    }
    const draws_returns: bool = learner.return_steps > 0 and learner.return_window_share > 0;
    if (!draws_returns) {
        return prefix ++ "return_distance_weight: no window is drawn inside a return (return_steps, " ++
            "return_window_share)";
    }
    if (learner.policy_objective != .super_mimic_reward) {
        return prefix ++ "return_distance_weight: only where the loss is the reward (policy_objective)";
    }
    if (learner.policy_bootstrap) {
        return prefix ++ "return_distance_weight: not with the reward's critic (policy_bootstrap)";
    }
    return null;
}

/// What makes a run's return past the horizon without a critic impossible (`SuperTrackLearner.policy_horizon_share`),
/// named under `prefix`: a share from 0 to 1 - its bound a perfect tracker's whole return - and, above 0, the loss it
/// is a return of: SuperMimic's reward as the loss (`policy_objective`), whose survival carries it; no critic past
/// the horizon (`policy_bootstrap`), whose value would take its place; and a discount below 1, under which a perfect
/// tracker's return is a finite sum.
fn horizonShareProblem(comptime prefix: []const u8, learner: SuperTrackLearner) ?[]const u8 {
    const share: f32 = learner.policy_horizon_share;
    const is_share: bool = share >= 0 and share <= 1;
    if (!is_share) {
        return prefix ++ "policy_horizon_share: from 0 to 1";
    }
    if (share == 0) {
        return null;
    }
    if (learner.policy_objective != .super_mimic_reward) {
        return prefix ++ "policy_horizon_share: only where the loss is the reward (policy_objective)";
    }
    if (learner.policy_bootstrap) {
        return prefix ++ "policy_horizon_share: not with the reward's critic, whose value is the return past the " ++
            "horizon (policy_bootstrap)";
    }
    if (!(learner.policy_discount < 1)) {
        return prefix ++ "policy_horizon_share: a perfect tracker's return needs a discount below 1 (policy_discount)";
    }
    return null;
}

/// What makes a run's reference skips impossible (`robot_track.ReferenceSkips`), named under `prefix`: a rate of 0 or
/// more; lengths above 0, the longest no shorter than the shortest; a share of skips back in time from 0 to 1.
fn skipsProblem(comptime prefix: []const u8, skips: robot_track.ReferenceSkips) ?[]const u8 {
    const is_rate: bool = skips.rate_per_second >= 0 and isFinite(skips.rate_per_second);
    if (!is_rate) {
        return prefix ++ "rate_per_second: 0 or more";
    }
    const is_shortest: bool = skips.seconds_min > 0 and isFinite(skips.seconds_min);
    if (!is_shortest) {
        return prefix ++ "seconds_min: above 0";
    }
    const is_longest: bool = skips.seconds_max >= skips.seconds_min and isFinite(skips.seconds_max);
    if (!is_longest) {
        return prefix ++ "seconds_max: at least seconds_min";
    }
    // A NaN is no share: it fails both comparisons.
    const is_share: bool = skips.backward_share >= 0 and skips.backward_share <= 1;
    if (!is_share) {
        return prefix ++ "backward_share: from 0 to 1";
    }
    return null;
}

/// What makes a run's reference blends impossible (`robot_track.ReferenceBlends`), named under `prefix`: a rate of 0
/// or more; a length above 0, at most a second - a blend longer than that is a second motion, not a switch.
fn blendsProblem(comptime prefix: []const u8, blends: robot_track.ReferenceBlends) ?[]const u8 {
    const is_rate: bool = blends.rate_per_second >= 0 and isFinite(blends.rate_per_second);
    if (!is_rate) {
        return prefix ++ "rate_per_second: 0 or more";
    }
    // A NaN is no length: it fails both comparisons.
    const is_length: bool = blends.seconds > 0 and blends.seconds <= 1;
    if (!is_length) {
        return prefix ++ "seconds: above 0, at most 1";
    }
    return null;
}

/// What makes a run's drifted starts impossible (`rbt.DriftStarts`), named under `prefix`: a share from 0 to 1;
/// distances of 0 or more, the least no more than the most.
fn driftStartsProblem(comptime prefix: []const u8, drifts: rbt.DriftStarts) ?[]const u8 {
    // A NaN is no share: it fails both comparisons.
    const is_share: bool = drifts.share >= 0 and drifts.share <= 1;
    if (!is_share) {
        return prefix ++ "share: from 0 to 1";
    }
    const is_range: bool = drifts.metres_min >= 0 and drifts.metres_min <= drifts.metres_max and
        isFinite(drifts.metres_max);
    if (!is_range) {
        return prefix ++ "metres_min, metres_max: 0 or more, the least no more than the most";
    }
    return null;
}

/// What makes a run's fallen starts impossible (`rbt.FallenStarts`), named under `prefix`: shares from 0 to 1 - the
/// episodes begun lying, and the bar on the root's height, of the clip's highest, under which a frame lies.
fn fallenStartsProblem(comptime prefix: []const u8, fallen: rbt.FallenStarts) ?[]const u8 {
    // A NaN is no share: it fails both comparisons.
    const is_share: bool = fallen.share >= 0 and fallen.share <= 1;
    if (!is_share) {
        return prefix ++ "share: from 0 to 1";
    }
    const is_lying_share: bool = fallen.lying_share >= 0 and fallen.lying_share <= 1;
    if (!is_lying_share) {
        return prefix ++ "lying_share: from 0 to 1";
    }
    return null;
}

/// What makes a run's pushes impossible (`robot_track.Pushes`), named under `prefix`: a rate of 0 or more; speeds of
/// 0 or more, the top no lower than the bottom; a line's hours and a take-off's seconds of 0 or more; shares from 0 to
/// 1 - the starts in trouble, the brake's bar and its watched share, which cannot be 0; a watch and a window above 0;
/// and a catch-up pace of 1 or more - slower than the clock's line, a top once held would never be back on it.
fn pushesProblem(comptime prefix: []const u8, pushes: robot_track.Pushes) ?[]const u8 {
    const brake: rbt.PushBrake = pushes.brake;
    const zero_or_more = [_]f32{ pushes.rate_per_second, pushes.speed_min, pushes.full_hours, pushes.take_off_seconds };
    const zero_or_more_problems = [_][]const u8{
        prefix ++ "rate_per_second: 0 or more",
        prefix ++ "speed_min: 0 or more",
        prefix ++ "full_hours: 0 or more",
        prefix ++ "take_off_seconds: 0 or more",
    };
    for (zero_or_more, zero_or_more_problems) |number, number_problem| {
        const is_zero_or_more: bool = number >= 0 and isFinite(number);
        if (!is_zero_or_more) {
            return number_problem;
        }
    }
    const is_top_above_bottom: bool = pushes.speed_max >= pushes.speed_min and isFinite(pushes.speed_max);
    if (!is_top_above_bottom) {
        return prefix ++ "speed_max: at least speed_min";
    }
    const shares = [_]f32{ pushes.start_share, brake.come_back_bar, brake.watched_share };
    const share_problems = [_][]const u8{
        prefix ++ "start_share: from 0 to 1",
        prefix ++ "brake.come_back_bar: from 0 to 1",
        prefix ++ "brake.watched_share: above 0, to 1",
    };
    for (shares, share_problems) |share, share_problem| {
        // A NaN is no share: it fails both comparisons.
        const is_share: bool = share >= 0 and share <= 1;
        if (!is_share) {
            return share_problem;
        }
    }
    if (brake.watched_share == 0) {
        return prefix ++ "brake.watched_share: above 0, to 1";
    }
    const above_zero = [_]f32{ brake.watch_seconds, brake.window_minutes };
    const above_zero_problems = [_][]const u8{
        prefix ++ "brake.watch_seconds: above 0",
        prefix ++ "brake.window_minutes: above 0",
    };
    for (above_zero, above_zero_problems) |number, number_problem| {
        const is_above_zero: bool = number > 0 and isFinite(number);
        if (!is_above_zero) {
            return number_problem;
        }
    }
    const is_pace: bool = brake.catch_up_pace >= 1 and isFinite(brake.catch_up_pace);
    if (!is_pace) {
        return prefix ++ "brake.catch_up_pace: 1 or more";
    }
    return null;
}

/// What makes SuperTrack's settings impossible to train, named under `prefix` (`learner.supertrack.` in a `GenoRun`):
/// a positive, finite action scale and step sizes; noise and prices of zero or more; at least one window per update
/// and one step per window, a unit in each network, a step per round and an update of each network per round.
/// The first of the world model's statistics' numbers that is unusable (`resident.WorldStatistics`), named after
/// `prefix`: every floor, the epsilon and the limit must be finite and above 0. Null when all are.
fn worldStatisticsProblem(comptime prefix: []const u8, statistics: resident.WorldStatistics) ?[]const u8 {
    const number_names = [_][]const u8{
        "position_floor",
        "rotation_floor",
        "up_floor",
        "velocity_floor",
        "angular_velocity_floor",
        "change_epsilon",
        "inputs_epsilon",
        "moments_limit",
    };
    inline for (number_names) |number_name| {
        const number: f32 = @field(statistics, number_name);
        const usable: bool = number > 0 and isFinite(number);
        if (!usable) {
            return prefix ++ number_name ++ ": above 0";
        }
    }
    return null;
}

fn superTrackProblem(comptime prefix: []const u8, learner: SuperTrackLearner) ?[]const u8 {
    const is_action_scale_usable: bool = learner.action_scale > 0 and isFinite(learner.action_scale);
    if (!is_action_scale_usable) {
        return prefix ++ "action_scale: above 0";
    }
    const counts = [_]u32{
        learner.rows,
        learner.window,
        learner.hidden,
        learner.policy_hidden,
        learner.collect,
        learner.world_updates,
        learner.policy_updates,
        learner.characters,
    };
    const count_problems = [_][]const u8{
        prefix ++ "rows: at least 1 window",
        prefix ++ "window: at least 1 step",
        prefix ++ "hidden: at least 1 unit",
        prefix ++ "policy_hidden: at least 1 unit",
        prefix ++ "collect: at least 1 step",
        prefix ++ "world_updates: at least 1",
        prefix ++ "policy_updates: at least 1",
        prefix ++ "characters: at least 1",
    };
    for (counts, count_problems) |count, count_problem| {
        if (count == 0) {
            return count_problem;
        }
    }
    // With the teacher's planners, the world model's gate measures it on pairs of windows - two candidates of one
    // replan - so its rows come in pairs (`resident.CandidateRecording.drawPairStarts`).
    const rows_in_pairs: bool = learner.rows % 2 == 0;
    if (learner.teacher.planners > 0 and !rows_in_pairs) {
        return prefix ++ "rows: an even number with the teacher's planners - the gate's windows come in pairs";
    }
    // A window is drawn from one character's replay, so the replay must hold more than a window.
    if (learner.replay_steps <= learner.window) {
        return prefix ++ "replay_steps: more than window";
    }
    // The warm-up ends when every character's ring holds its decisions: past the replay's length it never would.
    if (learner.warmup_decisions > learner.replay_steps) {
        return prefix ++ "warmup_decisions: at most replay_steps";
    }
    // The boost multiplies the policy's rate: a number above 0 (1 for none).
    const boost_multiplier: f32 = learner.policy_rate_boost.multiplier;
    const boost_usable: bool = boost_multiplier > 0 and isFinite(boost_multiplier);
    if (!boost_usable) {
        return prefix ++ "policy_rate_boost.multiplier: above 0";
    }
    // The action filter's shares - the joints' offsets' and the limbs' stiffnesses' - each a share of the new action;
    // imagination passes its actions through the same filter (the kit's `filter`), so any share trains.
    const filter_in_range: bool = learner.filter > 0.0 and learner.filter <= 1.0;
    if (!filter_in_range) {
        return prefix ++ "filter: above 0, at most 1";
    }
    const stiffness_filter_in_range: bool = learner.stiffness_filter > 0.0 and learner.stiffness_filter <= 1.0;
    if (!stiffness_filter_in_range) {
        return prefix ++ "stiffness_filter: above 0, at most 1";
    }
    // The change's floors are errors no smaller than which a feature is judged, the epsilons what each spread takes
    // for a number that never moves, and the limit how many transitions the moments take: all above 0.
    if (worldStatisticsProblem(prefix ++ "world_statistics.", learner.world_statistics)) |problem| {
        return problem;
    }
    // The heads' projection is at least two decisions on, and at most 20 (two thirds of a second at 30 a second).
    const projection_in_range: bool = learner.projection_steps >= 2 and learner.projection_steps <= 20;
    if (!projection_in_range) {
        return prefix ++ "projection_steps: from 2 to 20 decisions";
    }
    // The skip head's step reaches at most the projection - a lerp toward it, not past it - and is more than one
    // decision, the one-step head's.
    const skip_in_range: bool = learner.skip_steps == 0 or
        (learner.skip_steps >= 2 and learner.skip_steps <= learner.projection_steps);
    if (!skip_in_range) {
        return prefix ++ "skip_steps: 0, or from 2 to projection_steps";
    }
    // The skip head's batches are the world model's windows rolled in its steps: at least one fits.
    if (learner.skip_steps > learner.window) {
        return prefix ++ "skip_steps: at most window - the skip head's batches are its steps over a window";
    }
    const skip_share_in_range: bool = learner.skip_batch_share >= 0 and learner.skip_batch_share <= 1;
    if (!skip_share_in_range) {
        return prefix ++ "skip_batch_share: from 0 to 1";
    }
    // Muon steps the matrices inside the two networks' clipped optimisers.
    // The world model's gradient is always bounded (XMimic's 1); the policy's Muon needs the policy's bound.
    const world_clip_usable: bool = learner.world_gradient_clip > 0 and isFinite(learner.world_gradient_clip);
    if (!world_clip_usable) {
        return prefix ++ "world_gradient_clip: above 0";
    }
    const policy_muon_without_clip: bool = learner.policy_muon and learner.policy_gradient_clip == 0;
    if (policy_muon_without_clip) {
        return prefix ++ "policy_muon: needs policy_gradient_clip above 0";
    }
    // A POSE STUDENT learns beside the policy, from the records' pose commands at the policy's starts, and acts only
    // in its lane: it is not the actor, and it takes no step of its own for teacher 3 to keep.
    if (learner.flow.student) {
        if (learner.actor == .flow) {
            return prefix ++ "flow.student: a student never acts - actor .gaussian, the policy acting beside it";
        }
        if (learner.flow.fpo_rows > 0) {
            return prefix ++ "flow.fpo_rows: a student takes no step of its own - 0 with flow.student";
        }
        const is_lane_share_usable: bool = learner.flow.lane_share >= 0 and learner.flow.lane_share <= 1;
        if (!is_lane_share_usable) {
            return prefix ++ "flow.lane_share: from 0 to 1 - the share of the characters the student acts for";
        }
        // A student's example is a record and the one before it: its pose ring holds two decisions at least.
        if (learner.flow.pose_ring_decisions < 2) {
            return prefix ++ "flow.pose_ring_decisions: 2 or more - a record and the one before it";
        }
        // THE LANE AND THE PLANNERS ARE DIFFERENT CHARACTERS: a lane's character is commanded by pose, and a plan's
        // knots are a tracker's actions, so the lane and the teacher's planners together fit among the characters.
        const lane_characters: u32 = learner.flow.laneCharacters(learner.characters);
        if (lane_characters + learner.teacher.planners > learner.characters) {
            return prefix ++ "flow.lane_share: the lane's characters and teacher.planners together at most " ++
                "characters - a character commanded by pose follows no plan";
        }
    }
    // SuperMimic's reward as the loss: a discount in (0, 1], and none of the parts that score by SuperTrack's distance
    // - the critic's tail, the model's planner, the flow's teachers - nor a policy stepping through skips, since the
    // reward charges every step as one decision. The physics' planners (the teacher) score their candidates by the
    // reward itself (`robotgpu.score_candidates`), and their labels and lookaheads read no distance: they stay. So
    // does a student flow: its one teacher is the policy's own gradient through the rollout - the reward's.
    if (learner.policy_objective == .super_mimic_reward) {
        const is_discount_usable: bool = learner.policy_discount > 0 and learner.policy_discount <= 1;
        if (!is_discount_usable) {
            return prefix ++ "policy_discount: above 0, at most 1";
        }
        const scores_by_distance: bool = learner.value_tail > 0 or learner.planning.enabled or
            learner.actor == .flow;
        if (scores_by_distance) {
            return prefix ++ "policy_objective .super_mimic_reward: no value_tail, planning or flow actor - each " ++
                "scores by SuperTrack's distance";
        }
        if (learner.policy_skip_steps > 0) {
            return prefix ++ "policy_objective .super_mimic_reward: no policy_skip_steps - the reward charges each " ++
                "step as one decision";
        }
    }
    // The kit's blocks are the policy's steps, single and skip together: the world model's window must fit in them.
    if (learner.options().horizon() < learner.window) {
        return prefix ++ "policy_window: its steps and the skip steps (policy_skip_steps) together at least window";
    }
    // The policy steps through the skip head; at most 16 such steps (a horizon of 64 decisions at a skip of 4).
    if (learner.policy_skip_steps > 0 and learner.skip_steps == 0) {
        return prefix ++ "policy_skip_steps: the policy's skip steps need the skip head (skip_steps)";
    }
    if (learner.policy_skip_steps > 16) {
        return prefix ++ "policy_skip_steps: at most 16";
    }
    // The critic's imagined fit reads the policy's rollout one decision a step: not through skips.
    const imagined_through_skips: bool = learner.policy_skip_steps > 0 and learner.critic.imagined_share > 0;
    if (imagined_through_skips) {
        return prefix ++ "critic.imagined_share: 0 when the policy steps through skips (policy_skip_steps)";
    }
    const consistency_in_range: bool = learner.skip_consistency_share >= 0 and learner.skip_consistency_share <= 1;
    if (!consistency_in_range) {
        return prefix ++ "skip_consistency_share: from 0 to 1";
    }
    const world_decay_in_range: bool = learner.world_average_decay >= 0 and learner.world_average_decay < 1;
    if (!world_decay_in_range) {
        return prefix ++ "world_average_decay: 0 or more, below 1";
    }
    // The skip head is a last layer beside the dense world model's.
    if (learner.skip_steps > 0 and learner.world_form != .dense_tanh) {
        return prefix ++ "skip_steps: the skip head needs the dense world model (world_form .dense_tanh)";
    }
    // The skip head learns from the world model's windows: a jump must fit in one, and span more than one step.
    if (learner.skip_span > learner.window) {
        return prefix ++ "skip_span: at most window";
    }
    if (learner.skip_span == 1) {
        return prefix ++ "skip_span: 0 for none, or at least 2 - one step is the world model's own";
    }
    // The skip head reads the dense world model's second hidden layer; the normed form holds 1 to 4 hidden layers.
    if (learner.skip_span > 0 and learner.world_form != .dense_tanh) {
        return prefix ++ "skip_span: 0 with the world model in the normed form - the skip head reads the tanh form";
    }
    const max_hidden_layers: u32 = latent_kit.WorldForm.NormedSilu.max_hidden_layers;
    const hidden_layers: u32 = learner.world_hidden_layers;
    const hidden_layers_fit: bool = hidden_layers >= 1 and hidden_layers <= max_hidden_layers;
    if (learner.world_form == .normed_silu and !hidden_layers_fit) {
        return prefix ++ comptimePrint("world_hidden_layers: 1 to {d} in the normed form", .{max_hidden_layers});
    }
    // A projected state is the normed form's output, read by its running statistics; and until the model has learned
    // to say the state itself its rollouts sink toward the mean state, so it has updates alone before the policy's
    // first rollout through it.
    if (learner.world_output != .change) {
        if (learner.world_form != .normed_silu) {
            return prefix ++ "world_output: a projected state is the normed form's (world_form .normed_silu)";
        }
        if (learner.world_alone_updates == 0) {
            return prefix ++ "world_alone_updates: above 0 with a projected state - the model learns to say the " ++
                "state itself before the policy rolls through it";
        }
    }
    const rates = [_]f32{ learner.world_rate, learner.policy_rate };
    const rate_problems = [_][]const u8{ prefix ++ "world_rate: above 0", prefix ++ "policy_rate: above 0" };
    for (rates, rate_problems) |rate, rate_problem| {
        const is_rate_usable: bool = rate > 0 and isFinite(rate);
        if (!is_rate_usable) {
            return rate_problem;
        }
    }
    const is_average_decay: bool = learner.policy_average_decay >= 0 and learner.policy_average_decay < 1;
    if (!is_average_decay) {
        return prefix ++ "policy_average_decay: 0 or more, below 1";
    }
    const prices = [_]f32{
        learner.sigma,
        learner.rollout_sigma,
        learner.w_action,
        learner.w_smooth,
        learner.label_weight,
    };
    const price_problems = [_][]const u8{
        prefix ++ "sigma: 0 or more",
        prefix ++ "rollout_sigma: 0 or more",
        prefix ++ "w_action: 0 or more",
        prefix ++ "w_smooth: 0 or more",
        prefix ++ "label_weight: 0 or more",
    };
    for (prices, price_problems) |price, price_problem| {
        const is_price_usable: bool = price >= 0 and isFinite(price);
        if (!is_price_usable) {
            return price_problem;
        }
    }
    // The exploration noise's filter: a new draw's share from 0.05 to 1. Below 0.05 the noise is a drift slower than
    // 20 decisions, and each decision's sum longer than 135 draws (`robot.NoiseFilter.ofShare`). A NaN fails both.
    const noise_share: f32 = learner.exploration_filter;
    const is_noise_share: bool = noise_share >= 0.05 and noise_share <= 1;
    if (!is_noise_share) {
        return prefix ++ "exploration_filter: from 0.05 to 1";
    }
    // The exploration's growth with trouble: a gain of 0 or more, at a scale above 0 (`robot.troubleShare` divides
    // by its square).
    const is_trouble_gain: bool = learner.exploration_trouble >= 0 and isFinite(learner.exploration_trouble);
    if (!is_trouble_gain) {
        return prefix ++ "exploration_trouble: 0 or more";
    }
    const is_trouble_scale: bool = learner.trouble_scale > 0 and isFinite(learner.trouble_scale);
    if (!is_trouble_scale) {
        return prefix ++ "trouble_scale: above 0";
    }
    // Shares are from none to all. The phases' rounds are counts, whatever they hold.
    const phases: resident.Phases = learner.phases;
    const shares = [_]f32{
        learner.candidate_batch_share,
        phases.label_share_after_ramp,
        phases.phase_one_candidate_batch_share,
    };
    const share_problems = [_][]const u8{
        prefix ++ "candidate_batch_share: from 0 to 1",
        prefix ++ "phases.label_share_after_ramp: from 0 to 1",
        prefix ++ "phases.phase_one_candidate_batch_share: from 0 to 1",
    };
    for (shares, share_problems) |share, share_problem| {
        // A NaN is no share: it fails both comparisons.
        const is_share: bool = share >= 0 and share <= 1;
        if (!is_share) {
            return share_problem;
        }
    }
    // The gate's bars: an error's share is 0 or more, a cosine from -1 to 1, and a band at least 1 - narrower, it
    // would hold no ratio at all.
    const gate: resident.Gate = phases.gate;
    const is_error_share: bool = gate.state_error_ratio_bar >= 0 and isFinite(gate.state_error_ratio_bar);
    if (!is_error_share) {
        return prefix ++ "phases.gate.state_error_ratio_bar: 0 or more";
    }
    const is_cosine: bool = gate.response_cosine_bar >= -1 and gate.response_cosine_bar <= 1;
    if (!is_cosine) {
        return prefix ++ "phases.gate.response_cosine_bar: from -1 to 1";
    }
    const is_band: bool = gate.response_ratio_band >= 1 and isFinite(gate.response_ratio_band);
    if (!is_band) {
        return prefix ++ "phases.gate.response_ratio_band: 1 or more";
    }
    if (pushesProblem(prefix ++ "pushes.", learner.pushes)) |pushes_problem| {
        return pushes_problem;
    }
    if (skipsProblem(prefix ++ "skips.", learner.skips)) |skips_problem| {
        return skips_problem;
    }
    if (blendsProblem(prefix ++ "blends.", learner.blends)) |blends_problem| {
        return blends_problem;
    }
    if (driftStartsProblem(prefix ++ "drift_starts.", learner.drift_starts)) |drift_problem| {
        return drift_problem;
    }
    if (fallenStartsProblem(prefix ++ "fallen_starts.", learner.fallen_starts)) |fallen_problem| {
        return fallen_problem;
    }
    // A NaN is no share: it fails both comparisons.
    const is_judged_share: bool = learner.judged_start_share >= 0 and learner.judged_start_share <= 1;
    if (!is_judged_share) {
        return prefix ++ "judged_start_share: from 0 to 1";
    }
    if (returnDistanceProblem(prefix, learner)) |distance_problem| {
        return distance_problem;
    }
    if (horizonShareProblem(prefix, learner)) |horizon_problem| {
        return horizon_problem;
    }
    // The critic's two lambdas: a trace's share kept each decision, from 0 to 1. A NaN fails both comparisons.
    const lambdas = [_]f32{ learner.critic.real_lambda, learner.critic.imagined_lambda };
    const lambda_problems = [_][]const u8{
        prefix ++ "critic.real_lambda: from 0 to 1",
        prefix ++ "critic.imagined_lambda: from 0 to 1",
    };
    for (lambdas, lambda_problems) |lambda, lambda_problem| {
        const is_lambda: bool = lambda >= 0 and lambda <= 1;
        if (!is_lambda) {
            return lambda_problem;
        }
    }
    // A candidates' window of the world model is drawn inside one lookahead: the plans' horizon holds the window.
    const has_teacher: bool = learner.teacher.planners > 0;
    if (has_teacher and learner.window > learner.teacher.planning.shape.horizon) {
        return prefix ++ "teacher.planning.shape.horizon: at least the world model's window - a candidates' " ++
            "window lies inside one lookahead";
    }
    return teacherProblem(prefix ++ "teacher.", learner.teacher, learner.characters);
}

/// What makes EfficientTDMPC's settings impossible to train, named under `prefix` (`learner.efficient_tdmpc.` in a
/// `GenoRun`): a positive, finite action scale; each setting the run names - the ones it leaves null are the preset's
/// own - in its range: at least one unit, head, decision and window, pessimism of zero or more, a positive and finite
/// step size; and the run's fleet: a character, an episode of at least one decision, a replay that holds one, an
/// update per decision, and an aftermath at least as long as the acting planner looks ahead - so that wherever a plan
/// from a falling character reaches, the model has seen where a fall leads.
fn tdmpcProblem(comptime prefix: []const u8, learner: TdmpcLearner) ?[]const u8 {
    const is_action_scale_usable: bool = learner.action_scale > 0 and isFinite(learner.action_scale);
    if (!is_action_scale_usable) {
        return prefix ++ "action_scale: above 0";
    }
    const fleet_counts = [_]u32{ learner.characters, learner.episodeDecisions(), learner.update_to_data };
    const fleet_count_problems = [_][]const u8{
        prefix ++ "characters: at least 1",
        prefix ++ "max_episode_steps: at least one decision (decimation steps)",
        prefix ++ "update_to_data: at least 1",
    };
    for (fleet_counts, fleet_count_problems) |count, count_problem| {
        if (count == 0) {
            return count_problem;
        }
    }
    if (learner.replay_steps < learner.episodeDecisions()) {
        return prefix ++ "replay_steps: at least one episode's decisions (max_episode_steps / decimation)";
    }
    const counts = [_]?u32{
        learner.latent_width,
        learner.hidden_width,
        learner.dynamics_heads,
        learner.acting_horizon,
        learner.reanalyze_horizon,
        learner.windows,
    };
    const count_problems = [_][]const u8{
        prefix ++ "latent_width: at least 1 unit",
        prefix ++ "hidden_width: at least 1 unit",
        prefix ++ "dynamics_heads: at least 1 head",
        prefix ++ "acting_horizon: at least 1 decision",
        prefix ++ "reanalyze_horizon: at least 1 decision",
        prefix ++ "windows: at least 1 window",
    };
    for (counts, count_problems) |count, count_problem| {
        if (count) |named_count| {
            if (named_count == 0) {
                return count_problem;
            }
        }
    }
    if (learner.pessimism) |pessimism| {
        const is_pessimism_usable: bool = pessimism >= 0 and isFinite(pessimism);
        if (!is_pessimism_usable) {
            return prefix ++ "pessimism: 0 or more";
        }
    }
    if (learner.learning_rate) |learning_rate| {
        const is_learning_rate_usable: bool = learning_rate > 0 and isFinite(learning_rate);
        if (!is_learning_rate_usable) {
            return prefix ++ "learning_rate: above 0";
        }
    }
    // The aftermath against the acting planner's reach, in physics steps: the planner of the run's own preset, or the
    // horizon the run names.
    const acting_horizon: usize = learner.agentConfig().acting.horizon;
    const held_steps: usize = @max(learner.decimation, 1);
    const acting_reach_steps: usize = acting_horizon * held_steps;
    if (learner.aftermath_steps < acting_reach_steps) {
        return prefix ++ "aftermath_steps: at least the acting planner's reach (acting horizon x decimation)";
    }
    return null;
}

/// The learner a `GenoRun` trains, with its recipe.
pub const GenoLearner = union(enum) {
    ppo: PpoLearner,
    supertrack: SuperTrackLearner,
    efficient_tdmpc: TdmpcLearner,

    /// The physics steps each of this learner's decisions is held for: PPO's and EfficientTDMPC's their recipes',
    /// SuperTrack's one - it acts at every step.
    pub fn decimation(learner: GenoLearner) u32 {
        return switch (learner) {
            .ppo => |ppo_learner| ppo_learner.decimation,
            .supertrack => 1,
            .efficient_tdmpc => |tdmpc_learner| tdmpc_learner.decimation,
        };
    }

    /// One line on what the learner is, for a reader choosing between them (the lab's new-run form).
    pub fn summary(learner: GenoLearner) []const u8 {
        return switch (learner) {
            .ppo => "PPO: on-policy, DReCon's observation, a decision every 2 steps through DReCon's filter",
            .supertrack => "SuperTrack: a world model learned from replay, the policy trained through it, every step",
            .efficient_tdmpc => "EfficientTDMPC: a latent world model and a planner (not in the trainer yet)",
        };
    }

    /// Whether `tools/geno_trainer` trains this learner yet: PPO and SuperTrack; EfficientTDMPC joins later (phase B).
    pub fn isTrainable(learner: GenoLearner) bool {
        return switch (learner) {
            .ppo, .supertrack => true,
            .efficient_tdmpc => false,
        };
    }

    /// What one line of the learner's training log counts: PPO's batches, SuperTrack's rounds, EfficientTDMPC's
    /// updates.
    pub fn unitName(learner: GenoLearner) []const u8 {
        return switch (learner) {
            .ppo => "batch",
            .supertrack => "round",
            .efficient_tdmpc => "update",
        };
    }
};

/// A run's own controls (`GenoRun`): when it saves, keeps checkpoints and judges itself, and when it stops; and which
/// kernels make its networks' dense products - the one control a flow alone reads too.
pub const GenoControls = struct {
    /// The kernels of the networks' dense products (`DenseProducts`): the tensor cores wherever they may run. Every
    /// network of the run - the flow's and the autoencoder's, the world model's, the policy's, the critics' - is
    /// multiplied the same way.
    dense_products: DenseProducts = .tensor_cores,
    /// Minutes of training between rewrites of the folder's newest policy and state: the most work a crash can lose.
    save_minutes: f32 = (PpoRun{}).save_minutes,
    /// The policy kept every this many iterations - a PPO run's batches, a SuperTrack run's rounds of training - as a
    /// checkpoint under its iteration (`policy_i<iteration>`): the lab's timeline of the run. Zero keeps none.
    checkpoint_every_iterations: u64 = (PpoRun{}).checkpoint_every_iterations,
    /// A SuperTrack run's state checkpoints kept at once, the newest, beside its policy checkpoints: each holds every
    /// weight and the optimisers' moments - tens of megabytes for a full recipe - and is what a run goes back to when
    /// its newest state is not the one wanted. Zero keeps the policies alone: the lab's timeline of the run, which
    /// plays policies, is whole without them. At most `most_kept_state_checkpoints`.
    kept_state_checkpoints: u8 = 4,
    /// When the judge's verdicts on the newest policy are written to the folder's judge.csv (`JudgeSchedule`): at
    /// the published tables' rows of iterations, then every thousand.
    judge: JudgeSchedule = .{},
    /// The run stops by itself after this many hours of training, or this many updates; zero is never.
    stop_after_hours: f32 = (PpoRun{}).stop_after_hours,
    stop_after_updates: u64 = (PpoRun{}).stop_after_batches,
    /// A SuperTrack run stops by itself after this many ROUNDS OF TRAINING - each a collection and the updates after
    /// it, the warm-up's rounds left out (`robot_track_resident.Resident.training_rounds`); zero is never. A round of
    /// training is the iteration BlinkMimic's logs are read by, so a run that stops here stops at the same row of
    /// those logs on every machine, where a limit in hours stops at whatever iteration the machine's speed reaches.
    stop_after_training_rounds: u64 = 0,
    /// THE TRAINING CLOCK BY ROUNDS, for a SuperTrack run: where above 0, its training minutes - what its pushes' range
    /// opens by (`robot_track.Fleet.tellTraining`), its saves, its hours' limit, its log's minutes - count its rounds
    /// at this many minutes each instead of the minutes the machine worked. Two runs of one recipe then meet the same
    /// pushes at the same round on any machine, at any share of one, and two runs of one build train alike wherever
    /// the device computes alike - a dry run's clock (`dryRun`). Zero is the working clock.
    minutes_a_round: f32 = 0,
    /// How every judgement's recovery probe pushes and watches (`robot_track.RecoveryProbe`, `recovery.csv`): pushes
    /// of 1 to 5 m/s, each start pushed in four directions against its heading, and a character that loses the
    /// reference followed five seconds for a return to it.
    probe: robot_track.RecoveryProbe = .{ .speeds = &.{ 1, 2, 3, 4, 5 }, .return_seconds = 5 },
    /// TIME EVERY DISPATCH ON THE DEVICE, for a SuperTrack run: each kernel's summed time and count, written to the
    /// folder's `kernel_times.csv` (`KernelTimeLog`) with every save. Off, a run times its rounds by phase alone
    /// (`RoundTimeLog`), with a few timestamps a submission; on, with one a dispatch - a profile's setting, not a
    /// long run's.
    kernel_times: bool = false,

    /// The most state checkpoints a run keeps at once (`kept_state_checkpoints`).
    pub const most_kept_state_checkpoints: u8 = 8;

    /// WHETHER A RUN HAS REACHED ONE OF ITS LIMITS: `hours_trained` hours of training, `policy_updates` updates of its
    /// policy, or `training_rounds` rounds of training (a SuperTrack run's - another learner's is 0). A limit of zero
    /// is none.
    pub fn limitReached(
        controls: GenoControls,
        hours_trained: f32,
        policy_updates: u64,
        training_rounds: u64,
    ) bool {
        const round_limit: u64 = controls.stop_after_training_rounds;
        const is_past_rounds: bool = round_limit > 0 and training_rounds >= round_limit;
        if (is_past_rounds) {
            return true;
        }
        const update_limit: u64 = controls.stop_after_updates;
        const is_past_updates: bool = update_limit > 0 and policy_updates >= update_limit;
        if (is_past_updates) {
            return true;
        }
        const hour_limit: f32 = controls.stop_after_hours;
        const is_past_hours: bool = hour_limit > 0 and hours_trained >= hour_limit;
        return is_past_hours;
    }
};

/// A training run on Geno, as its folder's `run.zon` writes it - learner-neutral (the plan's L1): the task every
/// learner shares, the learner with its recipe, the run's controls. Every field defaulted, so an empty `.{}` is PPO
/// on the dance.
pub const GenoRun = struct {
    task: GenoRunTask = .{},
    learner: GenoLearner = .{ .ppo = .{} },
    controls: GenoControls = .{},

    pub const ParseFailure = PpoRun.ParseFailure;

    /// Whether the run is a kinematic flow alone (`FlowThen.stop`): its flow's phase is the whole run.
    pub fn isFlowAlone(run: GenoRun) bool {
        const reference: ReferenceMotion = run.task.reference;
        return reference.source == .kinematic_flow and reference.flow.then == .stop;
    }

    /// What makes this run impossible to train, naming the field by its path in the run file and the range it must be
    /// in - or null when it can be trained: the learner's own settings, its decision and filter among them, then the
    /// controls. One definition of each check, shared with `PpoRun`, which names the same fields by its own paths.
    pub fn problem(run: GenoRun) ?[]const u8 {
        const controls: GenoControls = run.controls;
        // The get-up database, for the flow and the tracker alike; a tracked one is SuperTrack's to track.
        const database: GetUpDatabase = run.task.getup_database;
        if (database.problem()) |why| {
            return why;
        }
        if (database.tracked and run.learner != .supertrack) {
            return "task.getup_database.tracked: SuperTrack tracks the database's takes (learner.supertrack)";
        }
        // The kept rises are ways: the ways' rule rises by them, the teacher's with planners on the device.
        const kept_rises: KeptRises = run.task.kept_rises;
        if (kept_rises.problem()) |why| {
            return why;
        }
        if (kept_rises.isOn()) {
            const has_ways: bool = run.learner == .supertrack and run.learner.supertrack.teacher.ways and
                run.learner.supertrack.teacher.planners > 0;
            if (!has_ways) {
                return "task.kept_rises: ways the rule rises by - with learner.supertrack.teacher.ways and " ++
                    "teacher.planners above 0";
            }
        }
        // A flow's rollouts are tracked by SuperTrack, the learner whose clips they become; a flow alone is its phase
        // and nothing else - its learner and controls are never read, but for the dense products' kernels.
        const reference: ReferenceMotion = run.task.reference;
        if (reference.source == .kinematic_flow) {
            if (reference.flow.problem()) |why| {
                return why;
            }
            if (run.isFlowAlone()) {
                return null;
            }
            if (run.learner != .supertrack) {
                return "task.reference.source: a flow's rollouts are tracked by SuperTrack (learner.supertrack), " ++
                    "or the flow runs alone (task.reference.flow.then .stop)";
            }
        }
        // The model's planner imagines the reference at the clips' own speed (`zn_mlp.plan_gather`): its rows are the
        // start's row and the decisions after it, not a playhead.
        const plans_with_the_model: bool = run.learner == .supertrack and run.learner.supertrack.planning.enabled;
        if (run.task.variants.speed_range > 0 and plans_with_the_model) {
            return "task.variants.speed_range: the model's planner reads the reference at the clips' own speed - " ++
                "0 with learner.supertrack.planning on";
        }
        // A planning decision is made once a round, at its end (`robot_track_resident.Resident.act`), and its plans
        // are acted on through the next round: plans shorter than a round leave the rest of it unplanned.
        if (run.learner == .supertrack) {
            const settings: SuperTrackLearner = run.learner.supertrack;
            // The rule rises by a flow's get-ups only where the run's flow bakes them.
            const bakes_getups: bool = reference.source == .kinematic_flow and reference.flow.getup_ways;
            if (settings.teacher.rise_from != .mocap and !bakes_getups) {
                return "learner.supertrack.teacher.rise_from: a flow's get-ups are the run's flow's own " ++
                    "(task.reference.flow.getup_ways), or .mocap";
            }
            // A live get-up is a way back, begun and kept as the ways' rule begins and keeps its rises: the ways'
            // machinery is the teacher's, with planners on the device.
            const serves_live_getups: bool = reference.source == .kinematic_flow and
                reference.flow.live_getups.batch > 0;
            const has_ways: bool = settings.teacher.ways and settings.teacher.planners > 0;
            if (serves_live_getups and !has_ways) {
                return "task.reference.flow.live_getups: a live get-up is a way back - with " ++
                    "learner.supertrack.teacher.ways and teacher.planners above 0";
            }
            // Phase 1 is the teacher's labels alone, and labels come from planners, which act on the device.
            if (settings.phases.enabled and settings.physics != .device) {
                return "learner.supertrack.phases.enabled: the teacher's labels come from planners on the device " ++
                    "(physics .device)";
            }
            // A device's worlds carry a stiffness per limb in every action and record (`robotgpu.Counts.action_count`).
            if (settings.physics == .device and !settings.limb_stiffness) {
                return "learner.supertrack.limb_stiffness: a device's actions and records carry a stiffness per " ++
                    "limb (limb_stiffness true with physics .device)";
            }
            // The filtered noise and its growth with trouble are the device's exploration (`robotgpu.explore_actions`);
            // the CPU fleet's is white, at one spread.
            if (settings.exploration_filter != 1 and settings.physics != .device) {
                return "learner.supertrack.exploration_filter: the filtered noise is the device's exploration " ++
                    "(physics .device, or 1)";
            }
            if (settings.exploration_trouble != 0 and settings.physics != .device) {
                return "learner.supertrack.exploration_trouble: the exploration's growth with trouble is the " ++
                    "device's (physics .device, or 0)";
            }
            // The teacher's planners look ahead through the device's physics.
            const has_teacher: bool = settings.teacher.planners > 0;
            if (has_teacher and settings.physics != .device) {
                return "learner.supertrack.teacher.planners: the planners look ahead on the device (physics .device)";
            }
            // Phase 1 is the planners' labels alone: without planners the policy would learn nothing in it.
            if (settings.phases.enabled and !has_teacher) {
                return "learner.supertrack.phases.enabled: phase 1 is the teacher's labels - a run with phases has " ++
                    "planners (teacher.planners above 0)";
            }
            // On the device the search through the world model plans, from phase 2, for the physics' planners - its
            // plans seed theirs (the funnel) - and the characters in most trouble after them, chosen at the teacher's
            // replans, its plans in the flow's place: it needs the teacher, the phases and a flow actor, and room for
            // the physics' planners among its states.
            const plans_on_device: bool = settings.planning.enabled and settings.physics == .device;
            if (plans_on_device) {
                const teacher_planners: u32 = settings.teacher.planners;
                const has_everything: bool = teacher_planners > 0 and settings.phases.enabled and
                    settings.actor == .flow;
                if (!has_everything) {
                    return "learner.planning.enabled: on the device the search through the world model needs the " ++
                        "teacher's planners, the phases and a flow actor (teacher.planners, phases.enabled, " ++
                        "actor .flow)";
                }
                const trouble_planners: u32 = settings.teacher.planning.trouble_planners;
                const phase_two_planners: u32 = if (trouble_planners > 0) trouble_planners else teacher_planners;
                const budget: u32 = settings.planning.flags.budget;
                const budget_fits: bool = budget >= phase_two_planners and budget <= settings.characters;
                if (!budget_fits) {
                    return "learner.planning.flags.budget: at least the physics' planners of phase 2 (the model " ++
                        "plans for them first), at most the characters";
                }
            }
            // On the device the flow corrects every character with its own drifting noise; its third teacher's
            // examples - the real steps of characters in danger - are kept where the CPU fleet acts, so there it has
            // none to learn from: it is turned off by name.
            const flow_on_device: bool = settings.actor == .flow and settings.physics == .device;
            if (flow_on_device and settings.flow.fpo_rows > 0) {
                return "learner.supertrack.flow.fpo_rows: teacher 3's real steps are kept where the CPU fleet " ++
                    "acts - 0 with physics .device";
            }
            // A flow without FlowDPG learns from the plans alone: it needs planners that teach it - the phases' -
            // and, on the device, it has no other teacher.
            const flow_without_dpg: bool = settings.actor == .flow and !settings.flow.flow_dpg;
            if (flow_without_dpg and !settings.phases.enabled) {
                return "learner.supertrack.flow.flow_dpg: off, the flow learns from the planners alone - it needs " ++
                    "the phases";
            }
            // Labels from the flow's main mode: the flow must learn the plans on the device, with the phases.
            const phases: resident.Phases = settings.phases;
            const phase_one_from_flow: bool = phases.phase_one_labels == .flow_mode;
            const labels_from_flow: bool = phase_one_from_flow or phases.phase_two_labels == .flow_mode;
            const flow_learns_plans_on_device: bool = flow_on_device and phases.enabled;
            if (labels_from_flow and !flow_learns_plans_on_device) {
                return "learner.supertrack.phases: labels from the flow's mode need a flow actor learning the " ++
                    "plans - physics .device, the phases on";
            }
            // The flow's base the policy's slow average: there must be one, and the device acts through it.
            const base_on_average: bool = settings.actor == .flow and settings.flow.base == .policy_average;
            const average_kept: bool = settings.policy_average_decay > 0;
            if (base_on_average and !(average_kept and settings.physics == .device)) {
                return "learner.supertrack.flow.base: the policy's average needs policy_average_decay above 0 " ++
                    "and physics .device";
            }
            // On the CPU fleet a planning decision is made once a round; on the device, at every decision.
            const plans_cover_round: bool = settings.planning.horizon >= settings.collect;
            if (settings.planning.enabled and settings.physics != .device and !plans_cover_round) {
                return "learner.planning.horizon: shorter than a round (collect) - plans would cover only its start";
            }
            // A plan's knots must end on its last step: its fine steps, then a knot every span steps.
            const planning: resident.PlanningSettings = settings.planning;
            // A plan's skip steps jump the skip head's decisions: they need the head, and fit inside the horizon.
            const plan_skips_fit: bool = planning.skip_steps <= planning.horizon and
                (planning.skip_steps == 0 or settings.skip_steps > 0);
            if (planning.enabled and !plan_skips_fit) {
                return "learner.planning.skip_steps: at most the horizon, and only with the skip head (skip_steps)";
            }
            if (planning.enabled and !planning.knotsFit()) {
                return "learner.planning.fine_steps, knot_span: the knots do not end on the plan's last step - " ++
                    "(horizon - fine steps) must divide by the span";
            }
            // Windows inside returns carry a body's large distances from its reference, and large gradients with
            // them: a run whose policy learns from returns bounds its gradient's length.
            const policy_learns_from_returns: bool = settings.return_steps > 0 and settings.return_window_share > 0;
            if (policy_learns_from_returns and settings.policy_gradient_clip <= 0) {
                return "learner.policy_gradient_clip: above 0 when the policy learns from returns (return_steps)";
            }
        }
        // Two clips at once are SuperTrack's - and a clip's variants are more clips.
        const is_supertrack: bool = run.learner == .supertrack;
        // Rounds of training are SuperTrack's: another learner never counts one, so its run would never stop there.
        const has_round_limit: bool = controls.stop_after_training_rounds > 0;
        if (has_round_limit and !is_supertrack) {
            return "controls.stop_after_training_rounds: rounds of training are SuperTrack's - 0 for this learner " ++
                "(stop_after_updates counts its updates)";
        }
        const has_several_clips: bool = run.task.motion.clipLabels().len > 1;
        if (has_several_clips and !is_supertrack) {
            return "task.motion: several clips at once, which only SuperTrack's learner trains";
        }
        if (run.task.variants.problem("task.variants.")) |variants_problem| {
            return variants_problem;
        }
        if (run.task.variants.any() and !is_supertrack) {
            return "task.variants: mirror images and references at other speeds are SuperTrack's - none for this " ++
                "learner";
        }
        const learner_problem: ?[]const u8 = switch (run.learner) {
            .ppo => |learner| ppoProblem("learner.ppo.", learner.recipe()) orelse
                decisionProblem("learner.ppo.", learner.decimation, learner.beta),
            .supertrack => |learner| superTrackProblem("learner.supertrack.", learner),
            .efficient_tdmpc => |learner| tdmpcProblem("learner.efficient_tdmpc.", learner) orelse
                decisionProblem("learner.efficient_tdmpc.", learner.decimation, learner.beta),
        };
        if (learner_problem) |found| {
            return found;
        }
        const most_kept: u8 = GenoControls.most_kept_state_checkpoints;
        if (controls.kept_state_checkpoints > most_kept) {
            return comptimePrint("controls.kept_state_checkpoints: 0 to {d}", .{most_kept});
        }
        return controlsProblem("controls.", controls.save_minutes, controls.judge, controls.stop_after_hours);
    }

    /// A run from `run.zon`'s text: the fields it names, every other field its default. A field the run does not
    /// have, a value of the wrong kind, or text that is not ZON fails, with the parser's description of where and why
    /// (`failure`, in `arena`). Memory: two allocators, as the ZON parser takes them - `gpa` its working memory, freed
    /// before it returns; `arena` the run's slices (the judge's rows, the probe's speeds) and a failure's description,
    /// which live as long as the caller's arena: the run returned points into it, and must not outlive it.
    pub fn parse(
        gpa: Allocator,
        arena: Allocator,
        source: [:0]const u8,
        failure: *ParseFailure,
    ) error{ OutOfMemory, ParseZon }!GenoRun {
        // The parser checks at compile time that every field can be read, walking the reference's and every learner's
        // nested structs - more than the default thousand branches, as `write` finds for the serializer.
        @setEvalBranchQuota(10_000);
        var diagnostics: std.zon.parse.Diagnostics = undefined;
        const parsed: GenoRun = std.zon.parse.fromSlice(GenoRun, .{
            .gpa = gpa,
            .arena = arena,
            .source = source,
            .diagnostics = &diagnostics,
        }) catch |err| {
            if (err == error.ParseZon) {
                const described: std.zon.parse.Diagnostics.Formatter = diagnostics.fmt("run.zon");
                failure.description = allocPrint(arena, "{f}", .{described}) catch "unreadable";
            }
            return err;
        };
        return parsed;
    }

    /// THE RUN's DRY RUN (`geno_trainer --dry-run`): the same recipe at sizes that take, within 8 rounds of training,
    /// every path the recipe takes - the warm-up's end, each phase, the planners and the flow, the model planner, a
    /// judgement before the end and one at it, checkpoints, a save every round, and the tripwires' judgement, 6 rounds
    /// after their first reading - so that whether the trainer takes the recipe and runs it is known in minutes, on
    /// any device, before a night is spent on it. What it learns means nothing; that every network due to learn
    /// moves, the tripwires say. A SuperTrack run's sizes come down to a few characters - at least the teacher's
    /// planners and the student's lane beside them - batches of 32 windows, networks 256 wide at most, a warm-up of
    /// two rounds, 4 candidates a planner, 8 a model plan, phase 1 for 3 rounds and phase 2 for 5; another learner's
    /// run is left as it is (the trainer refuses it, as `--layout` does). Whether the recipe's own sizes fit the
    /// build's buffers is `--layout`'s question: the dry run runs in the smallest build's (`-Dtrainer-portable`), on
    /// any device.
    pub fn dryRun(run: GenoRun) GenoRun {
        var dry: GenoRun = run;
        dry.controls.stop_after_training_rounds = 8;
        dry.controls.stop_after_updates = 0;
        dry.controls.stop_after_hours = 0;
        // Judged after its first round of training and at its end; its policy kept every 2 rounds; saved every
        // round - a save interval of a tenth of a second, shorter than any round. EVERY JUDGEMENT AT ITS SMALLEST: a
        // start every half minute of a clip - one or two a clip - and the probe's hardest push alone. Every path of
        // the judge and of each probe is still taken. A judgement lives its episodes on the CPU's physics, whatever
        // the run trains on, and at a recipe's own starts that physics is most of a dry run's time.
        const dry_starts_seconds: f32 = 30;
        dry.controls.judge = .{ .at_iterations = &.{1}, .every_iterations = 0, .starts_seconds = dry_starts_seconds };
        const probe_speeds: []const f32 = run.controls.probe.speeds;
        if (probe_speeds.len > 1) {
            dry.controls.probe.speeds = probe_speeds[probe_speeds.len - 1 ..];
        }
        dry.controls.checkpoint_every_iterations = 2;
        dry.controls.save_minutes = 0.002;
        // THE CLOCK BY ROUNDS, a quarter minute each - about a dry run's round on a software driver: two dry runs of
        // one build then meet the same pushes, and train alike wherever the device computes alike.
        dry.controls.minutes_a_round = 0.25;
        dry.task.reference.flow = run.task.reference.flow.dryRun();
        switch (dry.learner) {
            .supertrack => |*learner| dryRunSuperTrack(learner),
            .ppo, .efficient_tdmpc => {},
        }
        return dry;
    }

    /// A SuperTrack learner at the dry run's sizes (`dryRun`): each size the smaller of its own and the dry run's.
    fn dryRunSuperTrack(learner: *SuperTrackLearner) void {
        const most_characters: u32 = 64;
        const most_rows: u32 = 32;
        const most_width: u32 = 256;
        const warmup_rounds: u32 = 2;
        const most_candidates_per_planner: u32 = 4;
        const most_model_candidates: u32 = 8;
        // Phase 1 for the first 3 rounds of training, phase 2 after them, ramped over 1, the gate measured every
        // round: both phases within the dry run's rounds, phase 1 long enough for the first labels and the flow's
        // first settled examples.
        const small_fleet: u32 = @min(learner.characters, most_characters);
        // At least the teacher's planners, and the student's lane beside them: a planner is a character, and none of
        // the lane's (`superTrackProblem`). The lane counted at the small fleet's size.
        const lane_characters: u32 = learner.flow.laneCharacters(small_fleet);
        learner.characters = @max(small_fleet, learner.teacher.planners + lane_characters);
        // An even number of rows, as the phases' gate takes its windows in pairs.
        learner.rows = @min(learner.rows, most_rows);
        learner.hidden = @min(learner.hidden, most_width);
        learner.policy_hidden = @min(learner.policy_hidden, most_width);
        learner.warmup_decisions = @min(learner.warmup_decisions, warmup_rounds * learner.collect);
        // The policy's first update after the world model's first round, at most.
        learner.world_alone_updates = @min(learner.world_alone_updates, learner.world_updates);
        const teacher_planning: *rbt.PlanningOptions = &learner.teacher.planning;
        const candidates_per_planner: u32 = teacher_planning.candidates_per_planner;
        teacher_planning.candidates_per_planner = @min(candidates_per_planner, most_candidates_per_planner);
        // The planners' budget opened: a few characters beside the recipe's planners are no run's share, and the
        // recipe itself was held to its budget at its own sizes.
        learner.teacher.planning_budget = .{ .least = 0, .most = 1 };
        learner.planning.candidates = @min(learner.planning.candidates, most_model_candidates);
        learner.planning.elites = @min(learner.planning.elites, learner.planning.candidates);
        learner.planning.flow_plans = @min(learner.planning.flow_plans, learner.planning.candidates);
        const phase_one_rounds: u32 = 3;
        learner.phases.phase_one_iterations = @min(learner.phases.phase_one_iterations, phase_one_rounds);
        learner.phases.ramp_iterations = @min(learner.phases.ramp_iterations, 1);
        learner.phases.gate.measure_every_iterations = @min(learner.phases.gate.measure_every_iterations, 1);
        // Half of phase 2's policy updates label updates: the labels' path in phase 2 - the flow's mode where it is
        // the label - beside the rollouts through the world model, within the dry run's rounds.
        learner.phases.label_share_after_ramp = @max(learner.phases.label_share_after_ramp, 0.5);
    }

    /// The run as a `PpoRun` - the parameters the trainer's PPO path takes - or null when its learner is not PPO.
    pub fn toPpoRun(run: GenoRun) ?PpoRun {
        const learner: PpoLearner = switch (run.learner) {
            .ppo => |ppo_learner| ppo_learner,
            .supertrack, .efficient_tdmpc => return null,
        };
        const controls: GenoControls = run.controls;
        const older: PpoRun = .{
            .motion = run.task.motion,
            .recipe = learner.recipe(),
            .dense_products = controls.dense_products,
            .save_minutes = controls.save_minutes,
            .checkpoint_every_iterations = controls.checkpoint_every_iterations,
            .judge = controls.judge,
            .stop_after_hours = controls.stop_after_hours,
            .stop_after_batches = controls.stop_after_updates,
        };
        return older;
    }

    /// HOW MANY OF ITS LOG's STEPS MAKE A SECOND (`RunCurve`, the report): a step of a PPO run's log is a physics step
    /// of its fleet, a step of a SuperTrack run's a decision - `decide_every` physics steps, as the trainer counts its
    /// characters' decisions (`SuperTrackLog.Line.steps_watched`). EfficientTDMPC writes no log yet: counted as PPO's.
    /// `physics_steps_per_second` is the model's own, 60 for Geno.
    pub fn logStepsPerSecond(run: GenoRun, physics_steps_per_second: f32) f32 {
        return switch (run.learner) {
            .ppo, .efficient_tdmpc => physics_steps_per_second,
            .supertrack => |learner| physics_steps_per_second / float(@max(learner.decide_every, 1)),
        };
    }

    /// The run as ZON text, every field written: what a run folder's `run.zon` reads back as this run.
    pub fn write(run: GenoRun, writer: *Io.Writer) Io.Writer.Error!void {
        // The serializer checks at compile time that every field can be written, walking every learner's options
        // through their nested structs - more than the default thousand branches for a run of three learners.
        @setEvalBranchQuota(10_000);
        try std.zon.stringify.serialize(run, .{}, writer);
    }
};

test "GenoRun: an empty file is PPO on the dance; a partial one chooses EfficientTDMPC and changes one setting" {
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    var failure: GenoRun.ParseFailure = .{ .description = "" };
    const empty: GenoRun = try .parse(testing_allocator, arena, ".{}", &failure);
    try expectEqual(GenoMotion.dance, empty.task.motion);
    try expectEqual(@as(u32, 2), empty.learner.ppo.decimation);
    try expectEqual(@as(f32, 0.2), empty.learner.ppo.beta);
    try expect(empty.learner == .ppo);
    try expectEqual((PpoRecipe{}).envs, empty.learner.ppo.envs);
    const partial_source: [:0]const u8 =
        \\.{ .learner = .{ .efficient_tdmpc = .{ .acting_horizon = 4 } }, .controls = .{ .stop_after_hours = 8 } }
    ;
    const partial: GenoRun = try .parse(testing_allocator, arena, partial_source, &failure);
    try expect(partial.learner == .efficient_tdmpc);
    // The one setting it names, and the preset's own for the rest.
    try expectEqual(@as(?u32, 4), partial.learner.efficient_tdmpc.acting_horizon);
    try expectEqual(@as(?u32, null), partial.learner.efficient_tdmpc.dynamics_heads);
    try expectEqual(TdmpcPreset.efficient_tdmpc, partial.learner.efficient_tdmpc.preset);
    try expectEqual(@as(f32, 8), partial.controls.stop_after_hours);
    try expectEqual(@as(u64, 1_000), partial.controls.judge.every_iterations);
}

test "GenoRun: a SuperTrack run is simulated on the device unless it asks for the CPU fleet, which reads back" {
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    var failure: GenoRun.ParseFailure = .{ .description = "" };
    // A SuperTrack run that names no physics: the foundation's, the device, a stiffness per limb in its action.
    const unnamed_source: [:0]const u8 = ".{ .learner = .{ .supertrack = .{} } }";
    const unnamed: GenoRun = try .parse(testing_allocator, arena, unnamed_source, &failure);
    try expectEqual(TrainingPhysics.device, unnamed.learner.supertrack.physics);
    try expect(unnamed.learner.supertrack.limb_stiffness);
    try expect(unnamed.controls.judge.judgesEver());
    try expectEqual(@as(?[]const u8, null), unnamed.problem());
    // Refused by name without a stiffness per limb, which a device's actions and records carry: the trainer exits
    // with `TrainerExit.refused`.
    var without_stiffness: GenoRun = unnamed;
    without_stiffness.learner.supertrack.limb_stiffness = false;
    const why: []const u8 = without_stiffness.problem() orelse return error.TestExpectedRefusal;
    try expect(indexOf(u8, why, "learner.supertrack.limb_stiffness") != null);
    // The training page's learner, on the CPU fleet: written, and read back as itself.
    const on_cpu: GenoRun = .{ .learner = .{ .supertrack = SuperTrackLearner.phone } };
    try expectEqual(@as(?[]const u8, null), on_cpu.problem());
    var written: Io.Writer.Allocating = .init(arena);
    try on_cpu.write(&written.writer);
    const written_source: [:0]const u8 = try arena.dupeSentinel(u8, written.written(), 0);
    const read_back: GenoRun = try .parse(testing_allocator, arena, written_source, &failure);
    try expectEqual(TrainingPhysics.cpu_fleet, read_back.learner.supertrack.physics);
    try expectEqual(@as(u32, 4), read_back.learner.supertrack.characters);
    // The exploration noise filtered: the device's exploration, refused by name on the CPU fleet.
    var filtered_noise: GenoRun = unnamed;
    filtered_noise.learner.supertrack.exploration_filter = 0.25;
    try expectEqual(@as(?[]const u8, null), filtered_noise.problem());
    var filtered_on_cpu: GenoRun = on_cpu;
    filtered_on_cpu.learner.supertrack.exploration_filter = 0.25;
    const why_cpu: []const u8 = filtered_on_cpu.problem() orelse return error.TestExpectedRefusal;
    try expect(startsWith(u8, why_cpu, "learner.supertrack.exploration_filter: the filtered noise is the device's"));
    // So is the exploration's growth with trouble.
    var troubled: GenoRun = unnamed;
    troubled.learner.supertrack.exploration_trouble = 1;
    try expectEqual(@as(?[]const u8, null), troubled.problem());
    var troubled_on_cpu: GenoRun = on_cpu;
    troubled_on_cpu.learner.supertrack.exploration_trouble = 1;
    const why_trouble: []const u8 = troubled_on_cpu.problem() orelse return error.TestExpectedRefusal;
    try expect(startsWith(u8, why_trouble, "learner.supertrack.exploration_trouble: the exploration's growth"));
}

test "GenoRun: a teacher's planners look ahead on the device, phases need them, and a run file keeps them" {
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    var failure: GenoRun.ParseFailure = .{ .description = "" };
    // A run on the device without a teacher - the foundation's taken away, and its phases with it - its policy's loss
    // SuperTrack's distance, as the model planner below needs, and so no way back under the reward: accepted.
    const source: [:0]const u8 = ".{ .learner = .{ .supertrack = .{ .teacher = .{}, .phases = .{}, " ++
        ".policy_objective = .supertrack_distance, .return_distance_weight = 0 } } }";
    const without_teacher: GenoRun = try .parse(testing_allocator, arena, source, &failure);
    try expectEqual(@as(u32, 0), without_teacher.learner.supertrack.teacher.planners);
    try expectEqual(@as(?[]const u8, null), without_teacher.problem());
    // Phases without planners: phase 1 would teach nothing - refused by the phases' name.
    var phases_alone: GenoRun = without_teacher;
    phases_alone.learner.supertrack.phases.enabled = true;
    const why_phases: []const u8 = phases_alone.problem() orelse return error.PhasesWithoutPlannersAccepted;
    try expect(startsWith(u8, why_phases, "learner.supertrack.phases.enabled: phase 1 is the teacher's labels"));
    // With planners the same run is accepted - its planners' budget opened, as a dry run's: two planners of sixteen
    // candidates are no run's share.
    var with_teacher: GenoRun = phases_alone;
    with_teacher.learner.supertrack.teacher.planners = 2;
    with_teacher.learner.supertrack.teacher.planning_budget = .{ .least = 0, .most = 1 };
    try expectEqual(@as(?[]const u8, null), with_teacher.problem());
    // Planners chosen by trouble plan around the policy - from phase 2 with phases, from the first replan without
    // them: accepted either way.
    var by_trouble: GenoRun = with_teacher;
    by_trouble.learner.supertrack.teacher.planning.trouble_planners = 1;
    try expectEqual(@as(?[]const u8, null), by_trouble.problem());
    by_trouble.learner.supertrack.phases.enabled = false;
    try expectEqual(@as(?[]const u8, null), by_trouble.problem());
    // A flow actor on the device: accepted without its third teacher, whose real steps the device does not keep;
    // with it, refused by its name.
    var flow_on_device: GenoRun = with_teacher;
    flow_on_device.learner.supertrack.actor = .flow;
    flow_on_device.learner.supertrack.flow.fpo_rows = 0;
    try expectEqual(@as(?[]const u8, null), flow_on_device.problem());
    flow_on_device.learner.supertrack.flow.fpo_rows = 32;
    const why_flow: []const u8 = flow_on_device.problem() orelse return error.FlowFpoOnDeviceAccepted;
    try expect(startsWith(u8, why_flow, "learner.supertrack.flow.fpo_rows: teacher 3's real steps are kept"));
    flow_on_device.learner.supertrack.flow.fpo_rows = 0;
    // Without FlowDPG and on the policy's average: accepted with the phases and an average; without the phases, or
    // without an average, refused by name.
    var flow_on_plans: GenoRun = flow_on_device;
    flow_on_plans.learner.supertrack.flow.flow_dpg = false;
    flow_on_plans.learner.supertrack.flow.base = .policy_average;
    flow_on_plans.learner.supertrack.policy_average_decay = 0.995;
    try expectEqual(@as(?[]const u8, null), flow_on_plans.problem());
    var plans_without_phases: GenoRun = flow_on_plans;
    plans_without_phases.learner.supertrack.phases.enabled = false;
    const why_no_teacher: []const u8 = plans_without_phases.problem() orelse return error.FlowWithoutTeacherAccepted;
    try expect(startsWith(u8, why_no_teacher, "learner.supertrack.flow.flow_dpg: off, the flow learns"));
    // Labels from the flow's mode: accepted with the flow on the device; with a Gaussian actor, refused by name.
    var labels_from_mode: GenoRun = flow_on_plans;
    labels_from_mode.learner.supertrack.phases.phase_two_labels = .flow_mode;
    try expectEqual(@as(?[]const u8, null), labels_from_mode.problem());
    var mode_without_flow: GenoRun = labels_from_mode;
    mode_without_flow.learner.supertrack.actor = .gaussian;
    mode_without_flow.learner.supertrack.flow.base = .live_policy;
    const why_no_flow: []const u8 = mode_without_flow.problem() orelse return error.ModeWithoutFlowAccepted;
    try expect(startsWith(u8, why_no_flow, "learner.supertrack.phases: labels from the flow's mode need"));
    var base_without_average: GenoRun = flow_on_plans;
    base_without_average.learner.supertrack.policy_average_decay = 0;
    const why_no_average: []const u8 = base_without_average.problem() orelse return error.BaseWithoutAverageAccepted;
    try expect(startsWith(u8, why_no_average, "learner.supertrack.flow.base: the policy's average needs"));
    // The root target: accepted, its drift charged in the policy's loss - the teacher's planners look ahead in the
    // simulator, where a character's slots are filled.
    var with_root_target: GenoRun = flow_on_plans;
    with_root_target.learner.supertrack.root_target = true;
    try expectEqual(@as(?[]const u8, null), with_root_target.problem());
    // The model planner on the device: with the teacher, the phases and the flow, accepted; without the flow, or with
    // more characters than are left beside the teacher's planners, refused by name.
    var model_on_device: GenoRun = flow_on_device;
    model_on_device.learner.supertrack.flow.fpo_rows = 0;
    model_on_device.learner.supertrack.planning.enabled = true;
    model_on_device.learner.supertrack.planning.flags.budget = 3;
    try expectEqual(@as(?[]const u8, null), model_on_device.problem());
    var model_without_flow: GenoRun = model_on_device;
    model_without_flow.learner.supertrack.actor = .gaussian;
    const why_model: []const u8 = model_without_flow.problem() orelse return error.ModelWithoutFlowAccepted;
    try expect(startsWith(u8, why_model, "learner.planning.enabled: on the device the search"));
    var model_too_few: GenoRun = model_on_device;
    model_too_few.learner.supertrack.planning.flags.budget = 1;
    const why_budget: []const u8 = model_too_few.problem() orelse return error.ModelBudgetAccepted;
    try expect(startsWith(u8, why_budget, "learner.planning.flags.budget: at least the physics' planners"));
    // With the root target, accepted: the model planner's rollouts imagine the root as the policy's do.
    var model_with_root: GenoRun = model_on_device;
    model_with_root.learner.supertrack.root_target = true;
    try expectEqual(@as(?[]const u8, null), model_with_root.problem());
    // Planners on the CPU fleet, the training page's learner given two: refused by the planners' name.
    var fleet_learner: SuperTrackLearner = .phone;
    fleet_learner.teacher.planners = 2;
    const planners_on_the_fleet: GenoRun = .{ .learner = .{ .supertrack = fleet_learner } };
    const why_fleet: []const u8 = planners_on_the_fleet.problem() orelse return error.PlannersOnTheFleetAccepted;
    try expect(startsWith(u8, why_fleet, "learner.supertrack.teacher.planners: the planners look ahead on the device"));
    // A run file's teacher, written and read back as itself - a setting of the planning among them.
    with_teacher.learner.supertrack.teacher.lookaheads_kept = 5;
    with_teacher.learner.supertrack.teacher.planning.candidates_per_planner = 6;
    with_teacher.learner.supertrack.teacher.planning.drawing.offset_noise_spreads = 1.5;
    var written: Io.Writer.Allocating = .init(arena);
    try with_teacher.write(&written.writer);
    const written_source: [:0]const u8 = try arena.dupeSentinel(u8, written.written(), 0);
    const read_back: GenoRun = try .parse(testing_allocator, arena, written_source, &failure);
    const teacher_read: Teacher = read_back.learner.supertrack.teacher;
    try expectEqual(@as(u32, 2), teacher_read.planners);
    try expectEqual(@as(u32, 5), teacher_read.lookaheads_kept);
    try expectEqual(@as(u32, 6), teacher_read.planning.candidates_per_planner);
    try expectEqual(@as(f32, 1.5), teacher_read.planning.drawing.offset_noise_spreads);
    // What the run file did not name is the planning's own default.
    const default_planning: rbt.PlanningOptions = .{};
    try expectEqual(default_planning.replan_interval, teacher_read.planning.replan_interval);
}

test "robot_lab: a skip head's step is 0, or from 2 to its projection; the projection from 2 to 20" {
    const prefix: []const u8 = "learner.supertrack.";
    var checks: report.Checks = .{};
    const Case = struct { skip_steps: u32, projection_steps: u32, refused_as: ?[]const u8 };
    const cases = [_]Case{
        .{ .skip_steps = 0, .projection_steps = 6, .refused_as = null },
        .{ .skip_steps = 4, .projection_steps = 6, .refused_as = null },
        .{ .skip_steps = 6, .projection_steps = 6, .refused_as = null },
        .{ .skip_steps = 1, .projection_steps = 6, .refused_as = "skip_steps: 0, or from 2 to projection_steps" },
        .{ .skip_steps = 7, .projection_steps = 6, .refused_as = "skip_steps: 0, or from 2 to projection_steps" },
        .{ .skip_steps = 0, .projection_steps = 1, .refused_as = "projection_steps: from 2 to 20 decisions" },
        .{ .skip_steps = 4, .projection_steps = 21, .refused_as = "projection_steps: from 2 to 20 decisions" },
    };
    for (cases) |case| {
        // The skip head reads the dense world model's second layer: its form named.
        const learner: SuperTrackLearner = .{
            .skip_steps = case.skip_steps,
            .projection_steps = case.projection_steps,
            .world_form = .dense_tanh,
        };
        const problem: ?[]const u8 = superTrackProblem(prefix, learner);
        if (case.refused_as) |expected| {
            const named: bool = problem != null and startsWith(u8, problem.?, prefix) and
                eql(u8, problem.?[prefix.len..], expected);
            checks.holds(named, "skip {d}, projection {d}: '{?s}', not '{s}'\n", .{
                case.skip_steps,
                case.projection_steps,
                problem,
                expected,
            });
        } else {
            checks.holds(problem == null, "skip {d}, projection {d} refused: {?s}\n", .{
                case.skip_steps,
                case.projection_steps,
                problem,
            });
        }
    }
    // With the normed world model: refused by name.
    const normed: SuperTrackLearner = .{ .skip_steps = 4, .world_form = .normed_silu };
    const normed_problem: []const u8 = superTrackProblem(prefix, normed) orelse "accepted";
    const normed_named: bool = startsWith(u8, normed_problem, prefix ++ "skip_steps: the skip head needs the dense");
    checks.holds(normed_named, "a skip head on the normed form: '{s}'\n", .{normed_problem});
    try checks.finish();
}

test "robot_lab: a teacher's settings are in range where it has planners, each refused by its path" {
    const prefix: []const u8 = "learner.supertrack.teacher.";
    // Without planners nothing reads the rest: no setting of it is refused.
    const no_planners: Teacher = .{ .planners = 0, .lookaheads_kept = 0 };
    const characters: u32 = 4;
    if (teacherProblem(prefix, no_planners, characters)) |why| {
        report.failure("a teacher without planners is refused: '{s}'\n", .{why});
        return error.TeacherWithoutPlannersRefused;
    }
    // As many planners as characters: accepted - and so acting alone, over three rounds a replan.
    // (The budget opened: four characters are few beside sixteen candidates a planner.)
    const open_budget: PlanningBudget = .{ .least = 0, .most = 1 };
    const every_character: Teacher = .{ .planners = characters, .planning_budget = open_budget };
    if (teacherProblem(prefix, every_character, characters)) |why| {
        report.failure("as many planners as characters is refused: '{s}'\n", .{why});
        return error.EveryCharacterAPlannerRefused;
    }
    // THE BUDGET's worked example (`planningShareOf`): eight planners of sixteen candidates a second ahead every half
    // second beside 1,024 characters take a fifth, accepted; four times as many take a half, refused; the eight chosen
    // by trouble among the 32 take the fifth again; one planner of two candidates, a decision ahead every 64, too
    // little, refused - and a budget whose least is above its most is no budget.
    const a_fifth: Teacher = .{
        .planners = 8,
        .planning = .{ .candidates_per_planner = 16, .shape = .{ .horizon = 30 }, .replan_interval = 15 },
    };
    const many_characters: u32 = 1024;
    try expectApproxEqAbs(@as(f32, 0.2), planningShareOf(a_fifth, many_characters), 1.0e-6);
    if (teacherProblem(prefix, a_fifth, many_characters)) |why| {
        report.failure("a fifth of the simulation is refused: '{s}'\n", .{why});
        return error.AFifthRefused;
    }
    var a_half: Teacher = a_fifth;
    a_half.planners = 32;
    try expectApproxEqAbs(@as(f32, 0.5), planningShareOf(a_half, many_characters), 1.0e-6);
    var eight_by_trouble: Teacher = a_half;
    eight_by_trouble.planning.trouble_planners = 8;
    try expectApproxEqAbs(@as(f32, 0.2), planningShareOf(eight_by_trouble, many_characters), 1.0e-6);
    const budget_refusal: []const u8 = prefix ++ "planners: their lookaheads' share of the simulation is outside";
    const too_little: Teacher = .{
        .planners = 1,
        .planning = .{ .candidates_per_planner = 2, .shape = .{ .horizon = 1 }, .replan_interval = 64 },
    };
    var no_budget: Teacher = a_fifth;
    no_budget.planning_budget = .{ .least = 0.5, .most = 0.2 };
    const budget_cases = [_]struct { teacher: Teacher, refused_as: []const u8 }{
        .{ .teacher = a_half, .refused_as = budget_refusal },
        .{ .teacher = too_little, .refused_as = budget_refusal },
        .{ .teacher = no_budget, .refused_as = prefix ++ "planning_budget: shares from 0 to 1" },
    };
    for (budget_cases) |case| {
        const why: []const u8 = teacherProblem(prefix, case.teacher, many_characters) orelse
            return error.OutsideTheBudgetAccepted;
        if (!startsWith(u8, why, case.refused_as)) {
            report.failure("refused as '{s}', not '{s}'\n", .{ why, case.refused_as });
            return error.BudgetRefusedOtherwise;
        }
    }
    const alone_in_rounds: Teacher = .{ .planners = characters, .planning = .{ .alone = true, .rounds = 3 } };
    if (teacherProblem(prefix, alone_in_rounds, characters)) |why| {
        report.failure("every character planning alone over three rounds is refused: '{s}'\n", .{why});
        return error.PlannersAloneRefused;
    }
    const Refused = struct { teacher: Teacher, refused_as: []const u8 };
    const not_a_number: f32 = nan(f32);
    const refused = [_]Refused{
        .{ .teacher = .{ .planners = characters + 1 }, .refused_as = "planners: at most the characters" },
        .{
            .teacher = .{ .planners = 2, .planning = .{ .candidates_per_planner = 1 } },
            .refused_as = "planning.candidates_per_planner: 2 or more",
        },
        .{
            .teacher = .{ .planners = 2, .planning = .{ .replan_interval = 0 } },
            .refused_as = "planning.replan_interval: 1 or more",
        },
        .{ .teacher = .{ .planners = 2, .lookaheads_kept = 0 }, .refused_as = "lookaheads_kept: 1 or more" },
        .{
            .teacher = .{ .planners = 2, .ways = true, .planning = .{ .rounds = 2 } },
            .refused_as = "planning.rounds: 1 with ways",
        },
        .{
            .teacher = .{ .planners = 2, .ways = true, .planning = .{ .alone = true } },
            .refused_as = "ways: not with planners alone",
        },
        .{
            .teacher = .{ .planners = 2, .planning = .{ .plan_following_share = 1.5 } },
            .refused_as = "planning.plan_following_share: from 0 to 1",
        },
        .{
            .teacher = .{ .planners = 2, .planning = .{ .plan_following_share = not_a_number } },
            .refused_as = "planning.plan_following_share: from 0 to 1",
        },
        .{
            .teacher = .{ .planners = 2, .planning = .{ .drawing = .{ .offset_noise_spreads = -0.1 } } },
            .refused_as = "planning.drawing.offset_noise_spreads: 0 or more",
        },
        .{
            .teacher = .{ .planners = 2, .planning = .{ .drawing = .{ .stiffness_noise_spreads = not_a_number } } },
            .refused_as = "planning.drawing.stiffness_noise_spreads: 0 or more",
        },
        .{
            .teacher = .{ .planners = 2, .planning = .{ .drawing = .{ .offset_reach_radians = 0 } } },
            .refused_as = "planning.drawing.offset_reach_radians: above 0",
        },
        .{
            .teacher = .{ .planners = 2, .planning = .{ .temperature = 0 } },
            .refused_as = "planning.temperature: above 0",
        },
        .{
            .teacher = .{ .planners = 2, .planning = .{ .shape = .{ .knot_count = 1 } } },
            .refused_as = "planning.shape.knot_count: 2 or more",
        },
        .{
            .teacher = .{ .planners = 2, .planning = .{ .shape = .{ .horizon = 0 } } },
            .refused_as = "planning.shape.horizon: 1 or more",
        },
        .{
            .teacher = .{ .planners = 2, .planning = .{ .loss_cost = not_a_number } },
            .refused_as = "planning.loss_cost: 0 or more",
        },
        .{
            .teacher = .{ .planners = 2, .planning = .{ .rounds = 0 } },
            .refused_as = "planning.rounds: 1 or more",
        },
        .{
            .teacher = .{ .planners = 2, .planning = .{ .round_spread_share = 0 } },
            .refused_as = "planning.round_spread_share: above 0, at most 1",
        },
        .{
            .teacher = .{ .planners = 2, .planning = .{ .round_spread_share = not_a_number } },
            .refused_as = "planning.round_spread_share: above 0, at most 1",
        },
        .{
            .teacher = .{ .planners = 2, .planning = .{ .alone = true } },
            .refused_as = "planning.alone: every character a planner",
        },
        .{
            .teacher = .{ .planners = characters, .planning = .{ .alone = true, .trouble_planners = 1 } },
            .refused_as = "planning.alone: no trouble_planners",
        },
        .{
            .teacher = .{ .planners = 2, .planning = .{ .trouble_planners = 3 } },
            .refused_as = "planning.trouble_planners: at most the planners",
        },
        .{
            .teacher = .{ .planners = 2, .planning = .{ .trouble_planners = 1, .trouble_lookahead_decisions = -1 } },
            .refused_as = "planning.trouble_lookahead_decisions: 0 or more",
        },
        .{
            .teacher = .{ .planners = 2, .planning = .{ .teach_share = 0 } },
            .refused_as = "planning.teach_share: above 0, at most 1",
        },
        .{
            .teacher = .{ .planners = 2, .planning = .{ .teach_window = 0 } },
            .refused_as = "planning.teach_window: at least 1",
        },
    };
    // Every case is gone through, each one that fails named: one run shows them all.
    var cases_failed: u32 = 0;
    for (refused) |case| {
        const why: []const u8 = teacherProblem(prefix, case.teacher, characters) orelse {
            report.failure("a teacher that should be refused as '{s}' is accepted\n", .{case.refused_as});
            cases_failed += 1;
            continue;
        };
        const names_its_path: bool = startsWith(u8, why, prefix) and indexOf(u8, why, case.refused_as) != null;
        if (!names_its_path) {
            report.failure("refused as '{s}', expected '{s}'\n", .{ why, case.refused_as });
            cases_failed += 1;
        }
    }
    try expectEqual(@as(u32, 0), cases_failed);
    // And a learner's check reaches the teacher's: the refusal comes through under the learner's prefix.
    const learner: SuperTrackLearner = .{ .teacher = .{ .planners = 2, .lookaheads_kept = 0 } };
    const through_the_learner: []const u8 =
        superTrackProblem("learner.supertrack.", learner) orelse return error.TeacherNotReachedThroughTheLearner;
    try expect(startsWith(u8, through_the_learner, "learner.supertrack.teacher.lookaheads_kept"));
    // The plans' horizon holds the world model's window: a window of 8 inside a lookahead of 6 is refused.
    const short_lookahead: SuperTrackLearner = .{
        .window = 8,
        .teacher = .{ .planners = 2, .planning = .{ .shape = .{ .knot_count = 3, .horizon = 6 } } },
    };
    const window_refused: []const u8 =
        superTrackProblem("learner.supertrack.", short_lookahead) orelse return error.WindowPastTheLookaheadAccepted;
    try expect(startsWith(u8, window_refused, "learner.supertrack.teacher.planning.shape.horizon"));
}

test "robot_lab: under SuperMimic's reward the physics' planners and a student flow stay; the model's planner goes" {
    const prefix: []const u8 = "learner.supertrack.";
    // The physics' planners score their candidates by the reward itself: a teacher under the reward is accepted, its
    // characters planning alone too.
    const characters: u32 = (SuperTrackLearner{}).characters;
    const with_teacher: SuperTrackLearner = .{
        .policy_objective = .super_mimic_reward,
        .teacher = .{ .planners = characters, .planning = .{ .alone = true, .rounds = 2 } },
    };
    if (superTrackProblem(prefix, with_teacher)) |why| {
        report.failure("a teacher under the reward is refused: '{s}'\n", .{why});
        return error.TeacherUnderTheRewardRefused;
    }
    // A student flow learns from the policy's own gradient - the reward's: accepted.
    const with_student: SuperTrackLearner = .{
        .policy_objective = .super_mimic_reward,
        .flow = .{ .student = true, .fpo_rows = 0 },
    };
    if (superTrackProblem(prefix, with_student)) |why| {
        report.failure("a student flow under the reward is refused: '{s}'\n", .{why});
        return error.StudentUnderTheRewardRefused;
    }
    // The model's planner and the flow actor still score by SuperTrack's distance: refused, by the objective's name.
    const with_model_planner: SuperTrackLearner = .{
        .policy_objective = .super_mimic_reward,
        .planning = .{ .enabled = true },
    };
    const with_flow: SuperTrackLearner = .{ .policy_objective = .super_mimic_reward, .actor = .flow };
    for ([_]SuperTrackLearner{ with_model_planner, with_flow }) |learner| {
        const why: []const u8 = superTrackProblem(prefix, learner) orelse return error.DistancePartAccepted;
        try expect(startsWith(u8, why, prefix ++ "policy_objective .super_mimic_reward: no value_tail"));
    }
}

test "robot_lab: a student flow is refused as the actor and with steps of its own" {
    const prefix: []const u8 = "learner.supertrack.";
    // The training page's learner, its four characters, with a student flow.
    var student: SuperTrackLearner = .phone;
    student.flow = .{ .student = true, .fpo_rows = 0 };
    if (superTrackProblem(prefix, student)) |why| {
        report.failure("a student flow beside the Gaussian policy is refused: '{s}'\n", .{why});
        return error.StudentRefused;
    }
    var acting_student: SuperTrackLearner = student;
    acting_student.actor = .flow;
    var student_with_steps: SuperTrackLearner = student;
    student_with_steps.flow.fpo_rows = 32;
    // THE LANE: its share is a share; and its characters and the teacher's planners are different characters - four
    // characters hold a lane of one and three planners, not a lane of one and four.
    var lane_past_the_fleet: SuperTrackLearner = student;
    lane_past_the_fleet.flow.lane_share = 1.5;
    const open_budget: PlanningBudget = .{ .least = 0, .most = 1 };
    var lane_among_planners: SuperTrackLearner = student;
    lane_among_planners.flow.lane_share = 0.25;
    lane_among_planners.teacher = .{ .planners = lane_among_planners.characters, .planning_budget = open_budget };
    const lane_and_planners: []const u8 = "flow.lane_share: the lane's characters and teacher.planners together";
    const cases = [_]struct { learner: SuperTrackLearner, starts: []const u8 }{
        .{ .learner = acting_student, .starts = prefix ++ "flow.student: a student never acts" },
        .{ .learner = student_with_steps, .starts = prefix ++ "flow.fpo_rows: a student takes no step" },
        .{ .learner = lane_past_the_fleet, .starts = prefix ++ "flow.lane_share: from 0 to 1" },
        .{ .learner = lane_among_planners, .starts = prefix ++ lane_and_planners },
    };
    for (cases) |case| {
        const why: []const u8 = superTrackProblem(prefix, case.learner) orelse return error.StudentProblemAccepted;
        if (!startsWith(u8, why, case.starts)) {
            report.failure("refused as '{s}', want '{s}...'\n", .{ why, case.starts });
            return error.StudentRefusedForAnotherReason;
        }
    }
    // One planner fewer, and the lane's one character and the three planners are the four characters: accepted.
    var lane_beside_planners: SuperTrackLearner = lane_among_planners;
    lane_beside_planners.teacher.planners -= 1;
    try expectEqual(@as(u32, 1), lane_beside_planners.flow.laneCharacters(lane_beside_planners.characters));
    if (superTrackProblem(prefix, lane_beside_planners)) |why| {
        report.failure("a lane of one beside three planners, of four characters, is refused: '{s}'\n", .{why});
        return error.LaneBesidePlannersRefused;
    }
}

test "GenoRun: a misspelt field is refused by name; a file in another layout is refused, not converted" {
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    var failure: GenoRun.ParseFailure = .{ .description = "" };
    const misspelt: [:0]const u8 = ".{ .learnr = .{ .ppo = .{} } }";
    try expectError(error.ParseZon, GenoRun.parse(testing_allocator, arena, misspelt, &failure));
    try expect(indexOf(u8, failure.description, "learnr") != null);
    // A file in PPO's own layout - a motion and a recipe at the top - is no `GenoRun`.
    const other_layout: [:0]const u8 = ".{ .motion = .getup, .recipe = .{ .envs = 16 } }";
    try expectError(error.ParseZon, GenoRun.parse(testing_allocator, arena, other_layout, &failure));
    try expect(indexOf(u8, failure.description, "motion") != null);
}

/// A RECIPE IN THE REPOSITORY, embedded by the build as `embedded_name` (`<its folder>_<its name>`), read as the
/// trainer reads a run folder's `run.zon` - a field renamed or moved since it was written refuses it here, not at the
/// start of a night - and checked as the trainer checks it (`GenoRun.problem`): a SuperTrack run on the device. Memory:
/// the run's strings in `arena`.
fn checkEmbeddedRecipe(
    comptime embedded_name: []const u8,
    arena: Allocator,
    checks: *report.Checks,
) !void {
    var failure: GenoRun.ParseFailure = .{ .description = "" };
    const recipe_source: [:0]const u8 = @embedFile(embedded_name);
    const run: GenoRun = GenoRun.parse(testing_allocator, arena, recipe_source, &failure) catch |err| {
        report.failure("the recipe {s} is refused: {s}\n", .{ embedded_name, failure.description });
        return err;
    };
    const problem: ?[]const u8 = run.problem();
    checks.holds(problem == null, "the trainer refuses the recipe " ++ embedded_name ++ ": {?s}\n", .{problem});
    // A kinematic flow alone trains no tracker: its learner is never read.
    if (run.isFlowAlone()) {
        return;
    }
    const learner: SuperTrackLearner = run.learner.supertrack;
    checks.holds(learner.physics == .device, embedded_name ++ ": not on the device\n", .{});
}

/// A NIGHT's RUN, READ FROM ITS EMBEDDED RECIPE (`third_night_<name>`): its learner, and its controls.
fn embeddedNightRun(
    comptime embedded_name: []const u8,
    arena: Allocator,
) !GenoRun {
    var failure: GenoRun.ParseFailure = .{ .description = "" };
    return GenoRun.parse(testing_allocator, arena, @embedFile(embedded_name), &failure);
}

test "the third night's recipes: every one read as written, the trainer takes it, each the control with one change" {
    // THE THIRD NIGHT (`examples/geno_lab/recipes/third_night/`, each embedded as `third_night_<name>`): the
    // foundation (1) - SuperMimic's whole objective, its reward as the loss and its critic's value past the horizon,
    // on XMimic's action: no filter, the imagined actions without noise, the exploration white - and its second seed
    // (5); the second night's run 3 as it ran (2); the second night's action filter (3); the critic off (4); pushes
    // in training (6); the exploration's noise filtered (7), and white at the filtered noise's size (8); the imagined
    // actions noisy (9); the policy's horizon at 10 and at 26 decisions (10, 11); twice the exploration (12). Read
    // back: the foundation's iteration in XMimic's records, halved - 10 decisions collected, 10 world model updates
    // and 2 policy updates on 1,024 each, 20 decisions of horizon - its replay of 600, its warm-up of 256, the two
    // rates over the square root of 2 and their cosine over 500,000 updates; every run to iteration 1,000, judged at
    // the tables' rows to 1,000 with pushes of 1, 2 and 3 m/s, no returns followed, its policy kept every 500
    // iterations. Then every run against the one it changes, the change put back: the two equal to the last field.
    // Last, the night's profile: run 1's learner for 30 rounds of training, never judged, every dispatch timed.
    const night_recipe_names = [_][]const u8{
        "01_foundation",
        "02_second_night_reward",
        "03_action_filter",
        "04_critic_off",
        "05_foundation_seed_2",
        "06_pushes",
        "07_noise_filtered",
        "08_noise_small",
        "09_rollout_noise",
        "10_horizon_10",
        "11_horizon_26",
        "12_exploration_double",
    };
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    var checks: report.Checks = .{};
    var night_runs: [night_recipe_names.len]GenoRun = undefined;
    inline for (night_recipe_names, &night_runs) |recipe_name, *night_run| {
        try checkEmbeddedRecipe("third_night_" ++ recipe_name, arena, &checks);
        night_run.* = try embeddedNightRun("third_night_" ++ recipe_name, arena);
    }
    const first: GenoRun = night_runs[0];
    const learner: SuperTrackLearner = first.learner.supertrack;
    try expectEqual(@as(u32, 10), learner.collect);
    try expectEqual(@as(u32, 10), learner.world_updates);
    try expectEqual(@as(u32, 2), learner.policy_updates);
    try expectEqual(@as(u32, 1024), learner.rows);
    try expectEqual(@as(u32, 20), learner.policy_window);
    try expectEqual(@as(u32, 600), learner.replay_steps);
    try expectEqual(@as(u32, 256), learner.warmup_decisions);
    try expectEqual(@as(f32, 4), learner.policy_rate_boost.multiplier);
    try expectEqual(@as(u32, 1400), learner.policy_rate_boost.held_rounds);
    try expectEqual(@as(u32, 300), learner.policy_rate_boost.ramp_rounds);
    try expectEqual(@as(u32, 500_000), learner.rate_decay_updates);
    const halved_rate: f32 = 4.0e-4 / @sqrt(@as(f32, 2));
    try expectApproxEqAbs(halved_rate, learner.world_rate, 1e-10);
    try expectApproxEqAbs(halved_rate, learner.policy_rate, 1e-10);
    // The foundation: the reward as the loss, its critic bootstrapping the horizon; XMimic's action - the decision
    // applied at once, the imagined actions without noise, the exploration white at 0.1; no teacher, no phases, the
    // policy's own noise acting, no model planner; judged as its slow average.
    try expect(learner.policy_objective == .super_mimic_reward);
    try expect(learner.policy_bootstrap);
    try expectEqual(@as(f32, 1), learner.filter);
    try expectEqual(@as(f32, 1), learner.stiffness_filter);
    try expectEqual(@as(f32, 0), learner.rollout_sigma);
    try expectEqual(@as(f32, 1), learner.exploration_filter);
    try expectEqual(@as(f32, 0.1), learner.sigma);
    try expectEqual(@as(u32, 0), learner.teacher.planners);
    try expect(!learner.phases.enabled);
    try expect(learner.actor == .gaussian);
    try expect(!learner.planning.enabled);
    try expect(learner.limb_stiffness);
    try expectEqual(@as(f32, 0.995), learner.policy_average_decay);
    try expectEqual(@as(u64, 1), learner.seed);
    // Every run's task and controls the control's: to iteration 1,000, judged at the rows to 1,000 with three pushes.
    const judged_rows = [_]u64{ 100, 200, 300, 500, 1_000 };
    const push_speeds = [_]f32{ 1, 2, 3 };
    for (night_runs) |night_run| {
        try expect(std.meta.eql(first.task, night_run.task));
        const controls: GenoControls = night_run.controls;
        try expectEqualSlices(u64, &judged_rows, controls.judge.at_iterations);
        try expectEqual(@as(u64, 1_000), controls.judge.every_iterations);
        try expectEqualSlices(f32, &push_speeds, controls.probe.speeds);
        try expectEqual(@as(f32, 0), controls.probe.return_seconds);
        try expectEqual(@as(u64, 500), controls.checkpoint_every_iterations);
        try expectEqual(@as(f32, 0), controls.stop_after_hours);
        try expectEqual(@as(u64, 1_000), controls.stop_after_training_rounds);
        try expect(!controls.kernel_times);
    }
    // Each run against the one it changes, the change put back.
    const Learner = SuperTrackLearner;
    const runs: [night_recipe_names.len]Learner = blk: {
        var learners: [night_recipe_names.len]Learner = undefined;
        for (&learners, night_runs) |*one, night_run| {
            one.* = night_run.learner.supertrack;
        }
        break :blk learners;
    };
    // 2, the second night's run 3: no critic, the second night's filter, the imagined actions noisy.
    var second_night: Learner = runs[1];
    try expect(!second_night.policy_bootstrap);
    try expectEqual(@as(f32, 0.25), second_night.filter);
    try expectEqual(@as(f32, 0.5), second_night.stiffness_filter);
    try expectEqual(@as(f32, 0.1), second_night.rollout_sigma);
    second_night.policy_bootstrap = learner.policy_bootstrap;
    second_night.filter = learner.filter;
    second_night.stiffness_filter = learner.stiffness_filter;
    second_night.rollout_sigma = learner.rollout_sigma;
    try expectEqualDeep(learner, second_night);
    // 3, the second night's filter: the offsets a quarter of the way each decision, the stiffnesses half.
    var action_filter: Learner = runs[2];
    try expectEqual(@as(f32, 0.25), action_filter.filter);
    try expectEqual(@as(f32, 0.5), action_filter.stiffness_filter);
    action_filter.filter = learner.filter;
    action_filter.stiffness_filter = learner.stiffness_filter;
    try expectEqualDeep(learner, action_filter);
    // 4, the critic off.
    var critic_off: Learner = runs[3];
    try expect(!critic_off.policy_bootstrap);
    critic_off.policy_bootstrap = learner.policy_bootstrap;
    try expectEqualDeep(learner, critic_off);
    // 5, the seed.
    var seed_two: Learner = runs[4];
    try expectEqual(@as(u64, 2), seed_two.seed);
    seed_two.seed = learner.seed;
    try expectEqualDeep(learner, seed_two);
    // 6, the pushes: one every two seconds a character, from 0.5 m/s to a top opening to 3 m/s over half an hour,
    // braked while fewer than 0.6 of the pushes near it are come back from; a quarter of the new episodes pushed.
    var pushed: Learner = runs[5];
    try expectEqual(@as(f32, 0.5), pushed.pushes.rate_per_second);
    try expectEqual(@as(f32, 0.5), pushed.pushes.speed_min);
    try expectEqual(@as(f32, 3), pushed.pushes.speed_max);
    try expectEqual(@as(f32, 0.5), pushed.pushes.full_hours);
    try expectEqual(@as(f32, 0.6), pushed.pushes.brake.come_back_bar);
    try expectEqual(@as(f32, 0.25), pushed.pushes.start_share);
    pushed.pushes = learner.pushes;
    try expectEqualDeep(learner, pushed);
    // 7, the exploration's noise filtered at 0.25; 8, white at its spread, 0.1 sqrt(0.25 / 1.75).
    var noise_filtered: Learner = runs[6];
    try expectEqual(@as(f32, 0.25), noise_filtered.exploration_filter);
    noise_filtered.exploration_filter = learner.exploration_filter;
    try expectEqualDeep(learner, noise_filtered);
    var noise_small: Learner = runs[7];
    const filtered_spread: f32 = 0.1 * @sqrt(@as(f32, 0.25 / 1.75));
    try expectApproxEqAbs(filtered_spread, noise_small.sigma, 1e-4);
    noise_small.sigma = learner.sigma;
    try expectEqualDeep(learner, noise_small);
    // 9, the imagined actions noisy.
    var rollout_noise: Learner = runs[8];
    try expectEqual(@as(f32, 0.1), rollout_noise.rollout_sigma);
    rollout_noise.rollout_sigma = learner.rollout_sigma;
    try expectEqualDeep(learner, rollout_noise);
    // 10 and 11, the horizon; 12, the exploration doubled.
    const horizons = [2]u32{ 10, 26 };
    for (runs[9..11], horizons) |run, horizon| {
        var with_horizon: Learner = run;
        try expectEqual(horizon, with_horizon.policy_window);
        with_horizon.policy_window = learner.policy_window;
        try expectEqualDeep(learner, with_horizon);
    }
    var doubled: Learner = runs[11];
    try expectEqual(@as(f32, 0.2), doubled.sigma);
    doubled.sigma = learner.sigma;
    try expectEqualDeep(learner, doubled);
    // Each run's dry run is a run the trainer takes, of 8 rounds of training at a few characters.
    for (night_runs, night_recipe_names) |night_run, recipe_name| {
        const dry: GenoRun = night_run.dryRun();
        const dry_problem: ?[]const u8 = dry.problem();
        checks.holds(dry_problem == null, "{s}'s dry run is refused: {?s}\n", .{ recipe_name, dry_problem });
        try expectEqual(@as(u64, 8), dry.controls.stop_after_training_rounds);
        const dry_learner: SuperTrackLearner = dry.learner.supertrack;
        try expect(dry_learner.characters <= 64 and dry_learner.characters >= dry_learner.teacher.planners);
        try expectEqual(@as(u32, 32), dry_learner.rows);
        try expectEqual(@as(u32, 256), dry_learner.hidden);
        try expectEqual(@as(u32, 20), dry_learner.warmup_decisions);
    }
    // The profile: run 1's task and learner, 30 rounds of training, never judged, every dispatch timed.
    try checkEmbeddedRecipe("third_night_profile", arena, &checks);
    const profile: GenoRun = try embeddedNightRun("third_night_profile", arena);
    try expect(std.meta.eql(first.task, profile.task));
    try expectEqualDeep(learner, profile.learner.supertrack);
    const profile_controls: GenoControls = profile.controls;
    try expectEqual(@as(u64, 30), profile_controls.stop_after_training_rounds);
    try expect(!profile_controls.judge.judgesEver());
    try expect(profile_controls.kernel_times);
    try expectEqual(@as(u64, 0), profile_controls.checkpoint_every_iterations);
    try checks.finish();
}

test "the fourth night's recipes: the control the third night's run 2 with a student, each run one change" {
    // THE FOURTH NIGHT (`examples/geno_lab/recipes/fourth_night/`, each embedded as `fourth_night_<name>`), in the
    // queue's order. Its control (1) is the foundation - the third night's run 2, field for field: SuperMimic's reward
    // without its critic, the action filter, the imagined actions noisy - with a student flow riding along. The
    // push control (2) is the control pushed from its take-off, its returns live and learned under the bounded
    // distance, its student kept; the push teacher (3), the push control skipping (4) and the push exploration (5)
    // are the push control with one change each, without its student. Those five train to iteration 3,000. The
    // search's runs: the search's third point as its own folder has it (6, `p0_search`), and the same pushed from the
    // first minute (7). The tweaks, to iteration 1,000: the policy's horizon at 26 (8), the imagined actions without
    // noise (9) and the control's second seed with a student that takes no FlowDPG step (10). Every learning run
    // judged at the tables' rows then every 1,000, with pushes of 1 to 5 m/s, their returns followed 5 s and counted
    // once the reference is held half a second. Last, the night's profile: run 1's learner for 30 rounds, never
    // judged, every dispatch timed.
    const learning_recipe_names = [_][]const u8{
        "01_control",
        "02_push_control",
        "03_push_teacher",
        "04_push_skipping",
        "05_push_exploration",
        "08_horizon_26",
        "09_imagined_noise_off",
        "10_control_seed_2",
    };
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    var checks: report.Checks = .{};
    var learning_runs: [learning_recipe_names.len]GenoRun = undefined;
    inline for (learning_recipe_names, &learning_runs) |recipe_name, *learning_run| {
        try checkEmbeddedRecipe("fourth_night_" ++ recipe_name, arena, &checks);
        learning_run.* = try embeddedNightRun("fourth_night_" ++ recipe_name, arena);
    }
    const control: GenoRun = learning_runs[0];
    const learner: SuperTrackLearner = control.learner.supertrack;
    // The student: a flow of the policy's width, whole actions, a FlowDPG step of 0.1, no steps of its own.
    const student: latent_kit.FlowSettings = learner.flow;
    try expect(student.student);
    try expect(learner.actor == .gaussian);
    try expectEqual(@as(u32, 0), student.fpo_rows);
    try expectEqual(learner.policy_hidden, student.hidden_width);
    try expectEqual(@as(f32, 0.1), student.step_share);
    // The foundation: the third night's run 2, field for field once the student is taken away - with its action
    // filter's values written out.
    const third_night_best: GenoRun = try embeddedNightRun("third_night_02_second_night_reward", arena);
    try expect(std.meta.eql(third_night_best.task, control.task));
    var without_student: SuperTrackLearner = learner;
    without_student.flow = third_night_best.learner.supertrack.flow;
    try expectEqualDeep(third_night_best.learner.supertrack, without_student);
    try expect(learner.policy_objective == .super_mimic_reward);
    try expect(!learner.policy_bootstrap);
    try expectEqual(@as(f32, 0.25), learner.filter);
    try expectEqual(@as(f32, 0.5), learner.stiffness_filter);
    try expectEqual(@as(f32, 0.1), learner.rollout_sigma);
    try expectEqual(@as(f32, 0.1), learner.sigma);
    try expectEqual(@as(u64, 1), learner.seed);
    // Every learning run's task the control's, judged at the tables' rows and every 1,000 iterations, pushed at 1 to
    // 5 m/s and followed 5 s for its returns; the control and the push runs - the first five - to iteration 3,000,
    // the tweaks to 1,000.
    const judged_rows = [_]u64{ 100, 200, 300, 500 };
    const push_speeds = [_]f32{ 1, 2, 3, 4, 5 };
    const two_hour_runs: usize = 5;
    for (learning_runs, 0..) |learning_run, run_index| {
        try expect(std.meta.eql(control.task, learning_run.task));
        const controls: GenoControls = learning_run.controls;
        try expectEqualSlices(u64, &judged_rows, controls.judge.at_iterations);
        try expectEqual(@as(u64, 1_000), controls.judge.every_iterations);
        try expectEqualSlices(f32, &push_speeds, controls.probe.speeds);
        try expectEqual(@as(f32, 5), controls.probe.return_seconds);
        try expectEqual(@as(f32, 0.5), controls.probe.return_hold_seconds);
        try expectEqual(@as(u64, 500), controls.checkpoint_every_iterations);
        const trains_two_hours: bool = run_index < two_hour_runs;
        const training_rounds: u64 = if (trains_two_hours) 3_000 else 1_000;
        try expectEqual(training_rounds, controls.stop_after_training_rounds);
        try expect(!controls.kernel_times);
    }
    // THE PUSH CONTROL against the control, its change put back: pushed from a take-off at 20 s, one push every two
    // seconds a character, 0.5 m/s opening to 5 over an hour and a half, braked at 0.6 come back; the aftermath 2 s, a
    // return held 0.5 s, a quarter of the policy's starts inside returns, learned under the distance at 0.05.
    const push_control: SuperTrackLearner = learning_runs[1].learner.supertrack;
    var pushed: SuperTrackLearner = push_control;
    const pushes: robot_track.Pushes = pushed.pushes;
    try expectEqual(@as(f32, 20), pushes.take_off_seconds);
    try expectEqual(@as(f32, 0.5), pushes.rate_per_second);
    try expectEqual(@as(f32, 0.5), pushes.speed_min);
    try expectEqual(@as(f32, 5), pushes.speed_max);
    try expectEqual(@as(f32, 1.5), pushes.full_hours);
    try expectEqual(@as(f32, 0.6), pushes.brake.come_back_bar);
    try expectEqual(@as(f32, 0), pushes.start_share);
    try expectEqual(@as(u32, 60), pushed.aftermath_steps);
    try expectEqual(@as(u32, 15), pushed.return_steps);
    try expectEqual(@as(f32, 0.25), pushed.return_window_share);
    try expectEqual(@as(f32, 0.05), pushed.return_distance_weight);
    try expect(pushed.flow.student);
    pushed.pushes = learner.pushes;
    pushed.aftermath_steps = learner.aftermath_steps;
    pushed.return_steps = learner.return_steps;
    pushed.return_window_share = learner.return_window_share;
    pushed.return_distance_weight = learner.return_distance_weight;
    try expectEqualDeep(learner, pushed);
    // The push runs against the push control, each change and the student put back. THE PUSH TEACHER: room for 8
    // planners, the 8 in most trouble chosen at each replan, 16 candidates each, a replan every 8 decisions; the
    // labels a tenth of the policy's updates from the first iteration - the phases' second at once, no ramp.
    var teacher: SuperTrackLearner = learning_runs[2].learner.supertrack;
    try expectEqual(@as(u32, 8), teacher.teacher.planners);
    try expectEqual(@as(u32, 4), teacher.teacher.lookaheads_kept);
    const planning: rbt.PlanningOptions = teacher.teacher.planning;
    try expectEqual(@as(u32, 8), planning.trouble_planners);
    try expectEqual(@as(u32, 16), planning.candidates_per_planner);
    try expectEqual(@as(u32, 8), planning.replan_interval);
    try expectEqual(@as(f32, 0.5), planning.plan_following_share);
    try expect(!planning.alone);
    const phases: resident.Phases = teacher.phases;
    try expect(phases.enabled);
    try expectEqual(@as(u32, 0), phases.phase_one_iterations);
    try expectEqual(@as(u32, 0), phases.ramp_iterations);
    try expectEqual(@as(f32, 0.1), phases.label_share_after_ramp);
    try expect(phases.phase_two_labels == .recorded_actions);
    try expect(!teacher.flow.student);
    teacher.teacher = push_control.teacher;
    teacher.phases = push_control.phases;
    teacher.flow = push_control.flow;
    try expectEqualDeep(push_control, teacher);
    // THE PUSH CONTROL SKIPPING: a skip every 4 s a character, 0.1 to 0.4 s, half of them back.
    var skipping: SuperTrackLearner = learning_runs[3].learner.supertrack;
    const skips: robot_track.ReferenceSkips = skipping.skips;
    try expectEqual(@as(f32, 0.25), skips.rate_per_second);
    try expectEqual(@as(f32, 0.1), skips.seconds_min);
    try expectEqual(@as(f32, 0.4), skips.seconds_max);
    try expectEqual(@as(f32, 0.5), skips.backward_share);
    try expect(!skipping.flow.student);
    skipping.skips = push_control.skips;
    skipping.flow = push_control.flow;
    try expectEqualDeep(push_control, skipping);
    // THE PUSH EXPLORATION: the spread grown by trouble at a gain of 1, the trouble's scale 0.1 m.
    var exploring: SuperTrackLearner = learning_runs[4].learner.supertrack;
    try expectEqual(@as(f32, 1), exploring.exploration_trouble);
    try expectEqual(@as(f32, 0.1), exploring.trouble_scale);
    try expect(!exploring.flow.student);
    exploring.exploration_trouble = push_control.exploration_trouble;
    exploring.trouble_scale = push_control.trouble_scale;
    exploring.flow = push_control.flow;
    try expectEqualDeep(push_control, exploring);
    // The tweaks against the control, each change put back: the horizon and the imagined noise, each without a
    // student; the seed and the student's step share of 0.
    var horizon_26: SuperTrackLearner = learning_runs[5].learner.supertrack;
    try expectEqual(@as(u32, 26), horizon_26.policy_window);
    try expect(!horizon_26.flow.student);
    horizon_26.policy_window = learner.policy_window;
    horizon_26.flow = learner.flow;
    try expectEqualDeep(learner, horizon_26);
    var imagined_noise_off: SuperTrackLearner = learning_runs[6].learner.supertrack;
    try expectEqual(@as(f32, 0), imagined_noise_off.rollout_sigma);
    try expect(!imagined_noise_off.flow.student);
    imagined_noise_off.rollout_sigma = learner.rollout_sigma;
    imagined_noise_off.flow = learner.flow;
    try expectEqualDeep(learner, imagined_noise_off);
    var seed_two: SuperTrackLearner = learning_runs[7].learner.supertrack;
    try expectEqual(@as(u64, 2), seed_two.seed);
    try expect(seed_two.flow.student);
    try expectEqual(@as(f32, 0), seed_two.flow.step_share);
    seed_two.seed = learner.seed;
    seed_two.flow.step_share = student.step_share;
    try expectEqualDeep(learner, seed_two);
    // The search's runs: point 3 as its own folder has it, and the same pushed - the pushes put back, the two equal.
    try checkEmbeddedRecipe("fourth_night_06_p0_search", arena, &checks);
    try checkEmbeddedRecipe("fourth_night_07_p0_pushed", arena, &checks);
    const point_three: GenoRun = try embeddedNightRun("p0_search_03_c64_r3_h16", arena);
    const search: GenoRun = try embeddedNightRun("fourth_night_06_p0_search", arena);
    const pushed_search: GenoRun = try embeddedNightRun("fourth_night_07_p0_pushed", arena);
    try expectEqualDeep(point_three.learner.supertrack, search.learner.supertrack);
    try expectEqualDeep(point_three.controls, search.controls);
    var pushed_planners: SuperTrackLearner = pushed_search.learner.supertrack;
    try expectEqual(@as(f32, 0.5), pushed_planners.pushes.rate_per_second);
    try expectEqual(@as(f32, 0.5), pushed_planners.pushes.speed_min);
    try expectEqual(@as(f32, 5), pushed_planners.pushes.speed_max);
    try expectEqual(@as(f32, 0.25), pushed_planners.pushes.full_hours);
    try expectEqual(@as(f32, 0.6), pushed_planners.pushes.brake.come_back_bar);
    pushed_planners.pushes = search.learner.supertrack.pushes;
    try expectEqualDeep(search.learner.supertrack, pushed_planners);
    try expectEqualDeep(search.controls, pushed_search.controls);
    // Each run's dry run is a run the trainer takes.
    var night_runs: [learning_runs.len + 2]GenoRun = undefined;
    @memcpy(night_runs[0..learning_runs.len], &learning_runs);
    night_runs[learning_runs.len] = search;
    night_runs[learning_runs.len + 1] = pushed_search;
    for (night_runs) |night_run| {
        const dry: GenoRun = night_run.dryRun();
        const dry_problem: ?[]const u8 = dry.problem();
        checks.holds(dry_problem == null, "a fourth night's dry run is refused: {?s}\n", .{dry_problem});
    }
    // The profile: run 1's task and learner, 30 rounds of training, never judged, every dispatch timed.
    try checkEmbeddedRecipe("fourth_night_profile", arena, &checks);
    const profile: GenoRun = try embeddedNightRun("fourth_night_profile", arena);
    try expect(std.meta.eql(control.task, profile.task));
    try expectEqualDeep(learner, profile.learner.supertrack);
    const profile_controls: GenoControls = profile.controls;
    try expectEqual(@as(u64, 30), profile_controls.stop_after_training_rounds);
    try expect(!profile_controls.judge.judgesEver());
    try expect(profile_controls.kernel_times);
    try expectEqual(@as(u64, 0), profile_controls.checkpoint_every_iterations);
    try checks.finish();
}

test "the fifth run's recipes: the control with the root target and its student's lane, each run one change" {
    // THE FIFTH RUN (`examples/geno_lab/recipes/fifth_run/`, each embedded as `fifth_run_<name>`), in the queue's
    // order. Its control (1) is the fourth night's push control, changed - pushed from the first round, the
    // reference blended every 3 s across clips, the root target in the goal - its student flow taught at the real
    // starts and acting on a sixteenth of the characters. The plans (2): the control with the teacher's planners, a
    // tenth of the policy's updates their labels, none of their lookaheads in the world model's batches. The lane at a
    // quarter (3): the control's student acting for a quarter of the characters. The long return (4): the control's
    // losses lived on for 6 s. The root target off (5): the control without it. Each trains six hours, judged at 1,000
    // then every 3,000 iterations, pushed at 1 to 4 m/s. Last, the profile: run 2's learner for 30 rounds, never
    // judged, every dispatch timed.
    const recipe_names = [_][]const u8{
        "01_control",
        "02_plans",
        "03_lane_quarter",
        "04_long_return",
        "05_root_target_off",
    };
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    var checks: report.Checks = .{};
    var runs: [recipe_names.len]GenoRun = undefined;
    inline for (recipe_names, &runs) |recipe_name, *run| {
        try checkEmbeddedRecipe("fifth_run_" ++ recipe_name, arena, &checks);
        run.* = try embeddedNightRun("fifth_run_" ++ recipe_name, arena);
    }
    const control: SuperTrackLearner = runs[0].learner.supertrack;
    // THE CONTROL against the fourth night's push control, its changes put back: its pushes from the first round
    // (no take-off), the blends, the root target, the student's lane.
    const push_control: GenoRun = try embeddedNightRun("fourth_night_02_push_control", arena);
    try expect(std.meta.eql(push_control.task, runs[0].task));
    try expectEqual(@as(f32, 0), control.pushes.take_off_seconds);
    const blends: robot_track.ReferenceBlends = control.blends;
    try expectEqual(@as(f32, 0.333), blends.rate_per_second);
    try expectEqual(@as(f32, 0.3), blends.seconds);
    try expect(blends.across_clips);
    try expect(control.root_target);
    try expect(control.flow.student);
    try expectEqual(@as(f32, 0.0625), control.flow.lane_share);
    var as_push_control: SuperTrackLearner = control;
    as_push_control.pushes.take_off_seconds = push_control.learner.supertrack.pushes.take_off_seconds;
    as_push_control.blends = .{};
    as_push_control.flow.lane_share = 0;
    try expectEqualDeep(push_control.learner.supertrack, as_push_control);
    // Every run's task and controls the control's: six hours, judged at 1,000 then every 3,000, pushed at 1 to 4 m/s.
    const push_speeds = [_]f32{ 1, 2, 3, 4 };
    const judged_rows = [_]u64{1000};
    for (runs) |run| {
        try expect(std.meta.eql(runs[0].task, run.task));
        const controls: GenoControls = run.controls;
        try expectEqual(@as(f32, 6), controls.stop_after_hours);
        try expectEqual(@as(u64, 0), controls.stop_after_training_rounds);
        try expectEqualSlices(u64, &judged_rows, controls.judge.at_iterations);
        try expectEqual(@as(u64, 3_000), controls.judge.every_iterations);
        try expectEqualSlices(f32, &push_speeds, controls.probe.speeds);
        try expectEqual(@as(f32, 5), controls.probe.return_seconds);
        try expect(!controls.kernel_times);
    }
    // THE PLANS (2) against the control, their change put back: 8 trouble planners of 16 candidates, a replan every 8
    // decisions, none of their lookaheads in the world model's batches, a tenth of the policy's updates the plans'
    // recorded actions from the first iteration.
    const plans: SuperTrackLearner = runs[1].learner.supertrack;
    try expectEqual(@as(u32, 8), plans.teacher.planners);
    try expectEqual(@as(u32, 8), plans.teacher.planning.trouble_planners);
    try expectEqual(@as(f32, 0), plans.candidate_batch_share);
    try expect(plans.phases.enabled and plans.phases.phase_two_labels == .recorded_actions);
    try expectEqual(@as(f32, 0.1), plans.phases.label_share_after_ramp);
    var plans_put_back: SuperTrackLearner = plans;
    plans_put_back.teacher = control.teacher;
    plans_put_back.candidate_batch_share = control.candidate_batch_share;
    plans_put_back.phases = control.phases;
    try expectEqualDeep(control, plans_put_back);
    // THE LANE AT A QUARTER (3) against the control: the student acting for a quarter of the characters.
    const lane_quarter: SuperTrackLearner = runs[2].learner.supertrack;
    try expectEqual(@as(f32, 0.25), lane_quarter.flow.lane_share);
    var lane_put_back: SuperTrackLearner = lane_quarter;
    lane_put_back.flow.lane_share = control.flow.lane_share;
    try expectEqualDeep(control, lane_put_back);
    // THE LONG RETURN (4) against the control: a lost reference lived on for 180 decisions, 6 s.
    const long_return: SuperTrackLearner = runs[3].learner.supertrack;
    try expectEqual(@as(u32, 180), long_return.aftermath_steps);
    var return_put_back: SuperTrackLearner = long_return;
    return_put_back.aftermath_steps = control.aftermath_steps;
    try expectEqualDeep(control, return_put_back);
    // THE ROOT TARGET OFF (5) against the control.
    const blind: SuperTrackLearner = runs[4].learner.supertrack;
    try expect(!blind.root_target);
    var blind_put_back: SuperTrackLearner = blind;
    blind_put_back.root_target = true;
    try expectEqualDeep(control, blind_put_back);
    // The profile: run 2's learner, 30 rounds, never judged, every dispatch timed.
    try checkEmbeddedRecipe("fifth_run_profile", arena, &checks);
    const profile: GenoRun = try embeddedNightRun("fifth_run_profile", arena);
    try expect(std.meta.eql(runs[1].task, profile.task));
    try expectEqualDeep(plans, profile.learner.supertrack);
    const profile_controls: GenoControls = profile.controls;
    try expectEqual(@as(u64, 30), profile_controls.stop_after_training_rounds);
    try expect(!profile_controls.judge.judgesEver());
    try expect(profile_controls.kernel_times);
    try checks.finish();
}

test "the sixth night's recipes: the flow's motion, the clips, the flow alone - each as the trainer takes it" {
    // THE SIXTH NIGHT (`examples/geno_lab/recipes/sixth_night/`, each embedded as `sixth_night_<name>`), in the
    // queue's order. The flow's motion (1): a kinematic flow trained 2 h, then SuperMimic 3 h on its eight rollouts
    // alone, the takes' mirror images already in them. The clips (2): a flow of the same hours over the poses'
    // weighted principal axes, 128 of them, in place of the autoencoder - its rollouts written and measured beside
    // run 1's - then SuperMimic on the minute's clips and their mirrors. The flow alone (3): run 1's flow for 5 h, no
    // tracker. The two trackers are the fifth run's control without its student; each recipe's dry run is taken too.
    const recipe_names = [_][]const u8{
        "01_flow_motion",
        "02_clips",
        "03_flow_alone",
    };
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    var checks: report.Checks = .{};
    var runs: [recipe_names.len]GenoRun = undefined;
    inline for (recipe_names, &runs) |recipe_name, *run| {
        try checkEmbeddedRecipe("sixth_night_" ++ recipe_name, arena, &checks);
        run.* = try embeddedNightRun("sixth_night_" ++ recipe_name, arena);
        const dry_problem: ?[]const u8 = run.dryRun().problem();
        checks.holds(dry_problem == null, "the dry run of " ++ recipe_name ++ " is refused: {?s}\n", .{dry_problem});
    }
    const flow_motion: GenoRun = runs[0];
    const clips: GenoRun = runs[1];
    const flow_alone: GenoRun = runs[2];
    for (runs) |run| {
        try expectEqual(ReferenceSource.kinematic_flow, run.task.reference.source);
        try expectEqual(GenoMotion.one_minute, run.task.motion);
    }
    try expectEqual(FlowThen.track_rollouts, flow_motion.task.reference.flow.then);
    try expectEqual(FlowThen.track_mocap, clips.task.reference.flow.then);
    try expectEqual(FlowThen.stop, flow_alone.task.reference.flow.then);
    try expectEqual(@as(f32, 2), flow_motion.task.reference.flow.hours);
    try expectEqual(@as(f32, 2), clips.task.reference.flow.hours);
    try expectEqual(@as(f32, 5), flow_alone.task.reference.flow.hours);
    try expect(!flow_motion.task.variants.mirrored);
    try expect(clips.task.variants.mirrored);
    // The same flow in all three: its settings and rollouts but the budget and what follows - and the clips' latent,
    // the weighted principal axes of 128 where the others have the reference's autoencoder.
    const clips_autoencoder: character_flow_kit.AutoencoderSettings = clips.task.reference.flow.autoencoder;
    try expectEqual(character_flow_kit.AutoencoderKind.trained, flow_motion.task.reference.flow.autoencoder.kind);
    try expectEqual(character_flow_kit.AutoencoderKind.weighted_pca, clips_autoencoder.kind);
    try expectEqual(@as(u32, 128), clips_autoencoder.latent_width);
    var flow_of_the_clips: FlowReference = clips.task.reference.flow;
    flow_of_the_clips.then = .track_rollouts;
    flow_of_the_clips.autoencoder = flow_motion.task.reference.flow.autoencoder;
    try expectEqualDeep(flow_motion.task.reference.flow, flow_of_the_clips);
    var flow_of_the_alone: FlowReference = flow_alone.task.reference.flow;
    flow_of_the_alone.then = .track_rollouts;
    flow_of_the_alone.hours = 2;
    try expectEqualDeep(flow_motion.task.reference.flow, flow_of_the_alone);
    // The two trackers alike, and the fifth run's control without its student.
    try expectEqualDeep(flow_motion.learner.supertrack, clips.learner.supertrack);
    try expectEqualDeep(flow_motion.controls, clips.controls);
    const fifth_control: GenoRun = try embeddedNightRun("fifth_run_01_control", arena);
    var control_without_student: SuperTrackLearner = fifth_control.learner.supertrack;
    control_without_student.flow = flow_motion.learner.supertrack.flow;
    try expect(!control_without_student.flow.student);
    try expectEqualDeep(control_without_student, flow_motion.learner.supertrack);
    try expectEqual(@as(f32, 3), flow_motion.controls.stop_after_hours);
    try checks.finish();
}

test "the seventh night's recipes: everything, the flow's get-ups alone, the motion capture's - each as written" {
    // THE SEVENTH NIGHT (`examples/geno_lab/recipes/seventh_night/`, each embedded as `seventh_night_<name>`), in the
    // queue's order. Everything (1): a flow trained 3 h on the minute and the get-up database, its get-ups baked as
    // ways, then SuperMimic 5 h on the minute's clips and the database's takes tracked, the planners at a fifth with
    // their ways, the rule rising by both. The flow's get-ups alone (2): run 1 with run 1's flow read and trained no
    // further, the rule rising by the flow's get-ups, 3 h. The motion capture's alone (3): run 1 with no flow, the
    // rule rising by the motion capture, 3 h. Each read as written and taken by the trainer, its dry run too; the
    // three alike but for those changes.
    const recipe_names = [_][]const u8{
        "01_everything",
        "02_flow_getups",
        "03_mocap_getups",
    };
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    var checks: report.Checks = .{};
    var runs: [recipe_names.len]GenoRun = undefined;
    inline for (recipe_names, &runs) |recipe_name, *run| {
        try checkEmbeddedRecipe("seventh_night_" ++ recipe_name, arena, &checks);
        run.* = try embeddedNightRun("seventh_night_" ++ recipe_name, arena);
        const dry_problem: ?[]const u8 = run.dryRun().problem();
        checks.holds(dry_problem == null, "the dry run of " ++ recipe_name ++ " is refused: {?s}\n", .{dry_problem});
    }
    const everything: GenoRun = runs[0];
    const flow_getups: GenoRun = runs[1];
    const mocap_getups: GenoRun = runs[2];
    // The same database in all three, tracked: five takes, none past the take's still ends.
    for (runs) |run| {
        try expectEqual(GenoMotion.one_minute, run.task.motion);
        try expect(run.task.variants.mirrored);
        try expectEqual(@as(usize, 5), run.task.getup_database.takes.len);
        try expect(run.task.getup_database.tracked);
        try expectEqualDeep(everything.task.getup_database, run.task.getup_database);
    }
    // Run 1's flow: 3 h, its get-ups baked as ways, the motion capture tracked after it; run 2's the same flow read
    // from run 1's file, trained no further; run 3 has none.
    const flow: FlowReference = everything.task.reference.flow;
    try expectEqual(ReferenceSource.kinematic_flow, everything.task.reference.source);
    try expectEqual(@as(f32, 3), flow.hours);
    try expectEqual(FlowThen.track_mocap, flow.then);
    try expect(flow.getup_ways);
    try expectEqual(@as(u32, FlowReference.most_rollouts), flow.rollouts);
    try expectEqual(ReferenceSource.kinematic_flow, flow_getups.task.reference.source);
    var flow_of_run_two: FlowReference = flow_getups.task.reference.flow;
    try expectEqualStrings("../01_everything/flow.znet", flow_of_run_two.start_from);
    try expectEqual(@as(f32, 0), flow_of_run_two.hours);
    flow_of_run_two.start_from = flow.start_from;
    flow_of_run_two.hours = flow.hours;
    try expectEqualDeep(flow, flow_of_run_two);
    try expectEqual(ReferenceSource.mocap, mocap_getups.task.reference.source);
    // The trackers alike but for what the rule rises by, and the hours.
    const teacher: Teacher = everything.learner.supertrack.teacher;
    try expectEqual(robot_track.RiseSource.both, teacher.rise_from);
    try expect(teacher.ways and teacher.planners > 0);
    try expect(everything.learner.supertrack.fallen_starts.share > 0);
    const sources = [2]robot_track.RiseSource{ .flow, .mocap };
    const ablations = [2]GenoRun{ flow_getups, mocap_getups };
    for (ablations, sources) |ablation, source| {
        var as_run_one: SuperTrackLearner = ablation.learner.supertrack;
        try expectEqual(source, as_run_one.teacher.rise_from);
        as_run_one.teacher.rise_from = teacher.rise_from;
        try expectEqualDeep(everything.learner.supertrack, as_run_one);
        try expectEqual(@as(f32, 3), ablation.controls.stop_after_hours);
    }
    try expectEqual(@as(f32, 5), everything.controls.stop_after_hours);
    try checks.finish();
}

test "ChosenTakes: the eighth night's chunk code flow refit on its live run's chosen rises, and what is refused" {
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    const chunk_flow: GenoRun = try embeddedNightRun("eighth_night_01_chunk_flow", arena);
    // The refit: run 1's flow from its file, three hours more on the takes and the live run's chosen rises, half and
    // half of every batch.
    var refit: GenoRun = chunk_flow;
    refit.task.reference.flow.start_from = "../01_chunk_flow/flow.znet";
    refit.task.reference.flow.hours = 3;
    refit.task.reference.flow.chosen_takes = .{ .folders = &.{"../02_live_getups/chosen_getups"} };
    const no_problem: ?[]const u8 = null;
    try expectEqual(no_problem, refit.problem());
    const dry_refit: GenoRun = refit.dryRun();
    try expectEqual(no_problem, dry_refit.problem());
    try expectEqual(@as(u32, 2_000), dry_refit.task.reference.flow.chosen_takes.most_frames);
    try expect(refit.task.reference.flow.chosen_takes.takesFile(true));
    try expect(!refit.task.reference.flow.chosen_takes.takesFile(false));
    // Each refused by name: a share of none or of all, a folder with no path, no speed for the audit, and the frame
    // latent - which measures its space over every frame it learns.
    const chosen_field: []const u8 = "task.reference.flow.chosen_takes";
    var all_share: GenoRun = refit;
    all_share.task.reference.flow.chosen_takes.share = 1;
    try expect(startsWith(u8, all_share.problem().?, chosen_field));
    var no_share: GenoRun = refit;
    no_share.task.reference.flow.chosen_takes.share = 0;
    try expect(startsWith(u8, no_share.problem().?, chosen_field));
    var nameless: GenoRun = refit;
    nameless.task.reference.flow.chosen_takes.folders = &.{""};
    try expect(startsWith(u8, nameless.problem().?, chosen_field));
    var no_speed: GenoRun = refit;
    no_speed.task.reference.flow.chosen_takes.most_joint_speed = 0;
    try expect(startsWith(u8, no_speed.problem().?, chosen_field));
    var frame_latent: GenoRun = refit;
    frame_latent.task.reference.flow.space = .frame_latent;
    try expect(startsWith(u8, frame_latent.problem().?, chosen_field));
}

test "ChosenTakes.paired: the rises from the flow that drew them, and what is refused by name" {
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    const chunk_flow: GenoRun = try embeddedNightRun("eighth_night_01_chunk_flow", arena);
    // The refit paired: run 1's flow - the one that drew the live run's get-ups - on its chosen rises' chunks.
    var paired: GenoRun = chunk_flow;
    paired.task.reference.flow.start_from = "../01_chunk_flow/flow.znet";
    paired.task.reference.flow.hours = 3;
    paired.task.reference.flow.chosen_takes = .{ .folders = &.{"../02_live_getups/chosen_getups"}, .paired = true };
    const no_problem: ?[]const u8 = null;
    try expectEqual(no_problem, paired.problem());
    try expectEqual(no_problem, paired.dryRun().problem());
    // Refused by name: a flow trained from nothing, the get-ups paired in place of the rises, a lag of no length.
    const paired_field: []const u8 = "task.reference.flow.chosen_takes.paired";
    var from_nothing: GenoRun = paired;
    from_nothing.task.reference.flow.start_from = "";
    try expect(startsWith(u8, from_nothing.problem().?, paired_field));
    var getups: GenoRun = paired;
    getups.task.reference.flow.chosen_takes.kind = .getups;
    try expect(startsWith(u8, getups.problem().?, paired_field));
    var no_lag: GenoRun = paired;
    no_lag.task.reference.flow.chosen_takes.most_lag_seconds = nan(f32);
    try expect(startsWith(u8, no_lag.problem().?, "task.reference.flow.chosen_takes.most_lag_seconds"));
}

test "FlowReference.funnel: off by default, a quarter pushed in either space, and what is refused by name" {
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    const chunk_flow: GenoRun = try embeddedNightRun("eighth_night_01_chunk_flow", arena);
    try expect(!chunk_flow.task.reference.flow.funnel.isOn());
    // A quarter of the windows pushed, in the chunk code and in the frame latent, as written and as a dry run.
    var funnel: GenoRun = chunk_flow;
    funnel.task.reference.flow.funnel = .{ .share = 0.25 };
    const no_problem: ?[]const u8 = null;
    try expectEqual(no_problem, funnel.problem());
    try expectEqual(no_problem, funnel.dryRun().problem());
    var frame_funnel: GenoRun = funnel;
    frame_funnel.task.reference.flow.space = .frame_latent;
    try expectEqual(no_problem, frame_funnel.problem());
    // Every window pushed is a recipe; a share past all, a spring that never eases, a push of no size are not.
    var every_window: GenoRun = funnel;
    every_window.task.reference.flow.funnel.share = 1;
    try expectEqual(no_problem, every_window.problem());
    const funnel_field: []const u8 = "task.reference.flow.funnel";
    var past_all: GenoRun = funnel;
    past_all.task.reference.flow.funnel.share = 1.5;
    try expect(startsWith(u8, past_all.problem().?, funnel_field));
    var no_spring: GenoRun = funnel;
    no_spring.task.reference.flow.funnel.half_life = 0;
    try expect(startsWith(u8, no_spring.problem().?, funnel_field));
    var no_push: GenoRun = funnel;
    no_push.task.reference.flow.funnel.most_steps = 0;
    try expect(startsWith(u8, no_push.problem().?, funnel_field));
    var nan_share: GenoRun = funnel;
    nan_share.task.reference.flow.funnel.share = nan(f32);
    try expect(startsWith(u8, nan_share.problem().?, funnel_field));
}

test "FlowReference.network.goal_guidance: as trained by default, guided toward the goal, and what is refused" {
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    const live_getups: GenoRun = try embeddedNightRun("eighth_night_02_live_getups", arena);
    try expect(!live_getups.task.reference.flow.network.isGuided());
    var guided: GenoRun = live_getups;
    guided.task.reference.flow.network.goal_guidance = 2;
    const no_problem: ?[]const u8 = null;
    try expectEqual(no_problem, guided.problem());
    try expectEqual(no_problem, guided.dryRun().problem());
    try expect(guided.task.reference.flow.network.isGuided());
    try expectEqual(@as(u32, 48), guided.task.reference.flow.network.sampleRows(24));
    const guidance_field: []const u8 = "task.reference.flow.network.goal_guidance";
    var against: GenoRun = live_getups;
    against.task.reference.flow.network.goal_guidance = -1;
    try expect(startsWith(u8, against.problem().?, guidance_field));
    var unknown: GenoRun = live_getups;
    unknown.task.reference.flow.network.goal_guidance = nan(f32);
    try expect(startsWith(u8, unknown.problem().?, guidance_field));
}

test "FlowReference.network.shortcut_levels: none by default, the paper's 7 levels in one step, and refusals" {
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    const live_getups: GenoRun = try embeddedNightRun("eighth_night_02_live_getups", arena);
    try expect(!live_getups.task.reference.flow.network.isShortcut());
    // The paper's: steps down to 1/128, a quarter of every batch, its average at 0.999 - sampled in one step.
    var shortcut: GenoRun = live_getups;
    shortcut.task.reference.flow.network.shortcut_levels = 7;
    shortcut.task.reference.flow.network.euler_steps = 1;
    const no_problem: ?[]const u8 = null;
    try expectEqual(no_problem, shortcut.problem());
    try expectEqual(no_problem, shortcut.dryRun().problem());
    const network: character_flow_kit.KinematicFlowSettings = shortcut.task.reference.flow.network;
    try expectEqual(@as(u32, 128), network.finestSteps());
    try expectEqual(@as(u32, 256), network.shortcutRows(1024));
    try expectEqual(@as(f32, 0), network.sampleStepColumn());
    const levels_field: []const u8 = "task.reference.flow.network.shortcut_levels";
    var frame_latent: GenoRun = shortcut;
    frame_latent.task.reference.flow.space = .frame_latent;
    try expect(startsWith(u8, frame_latent.problem().?, levels_field));
    var too_fine: GenoRun = shortcut;
    too_fine.task.reference.flow.network.shortcut_levels = 11;
    try expect(startsWith(u8, too_fine.problem().?, levels_field));
    // Steps the network was never taught: three, or more than the finest's 128.
    const steps_field: []const u8 = "task.reference.flow.network.euler_steps";
    var three_steps: GenoRun = shortcut;
    three_steps.task.reference.flow.network.euler_steps = 3;
    try expect(startsWith(u8, three_steps.problem().?, steps_field));
    var past_finest: GenoRun = shortcut;
    past_finest.task.reference.flow.network.euler_steps = 256;
    try expect(startsWith(u8, past_finest.problem().?, steps_field));
    // A share that leaves a level without its row, or no row of flow matching.
    const share_field: []const u8 = "task.reference.flow.network.shortcut_share";
    var thin_share: GenoRun = shortcut;
    thin_share.task.reference.flow.network.shortcut_share = 0.001;
    try expect(startsWith(u8, thin_share.problem().?, share_field));
    var whole_share: GenoRun = shortcut;
    whole_share.task.reference.flow.network.shortcut_share = 1;
    try expect(startsWith(u8, whole_share.problem().?, share_field));
    var still_average: GenoRun = shortcut;
    still_average.task.reference.flow.network.shortcut_target_follow = 0;
    try expect(startsWith(u8, still_average.problem().?, "task.reference.flow.network.shortcut_target_follow"));
}

test "FlowReference.network.mean_flow: off by default, half of every batch jumping, one jump a sample, and refusals" {
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    const live_getups: GenoRun = try embeddedNightRun("eighth_night_02_live_getups", arena);
    try expect(!live_getups.task.reference.flow.network.mean_flow);
    try expect(!live_getups.task.reference.flow.network.hasStepColumn());
    // The papers' half of every batch jumping, its times from logit-normal(0.4, 1) - sampled in one jump.
    var mean_flow: GenoRun = live_getups;
    mean_flow.task.reference.flow.network.mean_flow = true;
    mean_flow.task.reference.flow.network.euler_steps = 1;
    const no_problem: ?[]const u8 = null;
    try expectEqual(no_problem, mean_flow.problem());
    try expectEqual(no_problem, mean_flow.dryRun().problem());
    const network: character_flow_kit.KinematicFlowSettings = mean_flow.task.reference.flow.network;
    try expect(network.hasStepColumn());
    try expectEqual(@as(u32, 512), network.meanFlowJumpRows(1024));
    try expectEqual(@as(f32, 1), network.sampleStepColumn());
    var two_jumps: character_flow_kit.KinematicFlowSettings = network;
    two_jumps.euler_steps = 2;
    try expectEqual(@as(f32, 0.5), two_jumps.sampleStepColumn());
    const mean_field: []const u8 = "task.reference.flow.network.mean_flow";
    var frame_latent: GenoRun = mean_flow;
    frame_latent.task.reference.flow.space = .frame_latent;
    try expect(startsWith(u8, frame_latent.problem().?, mean_field));
    // A shortcut beside it, its levels the column the jump would be in.
    var with_shortcut: GenoRun = mean_flow;
    with_shortcut.task.reference.flow.network.shortcut_levels = 7;
    try expect(startsWith(u8, with_shortcut.problem().?, mean_field));
    // No jump row, no row of flow matching, or no share at all.
    const share_field: []const u8 = "task.reference.flow.network.mean_flow_jump_share";
    for ([_]f32{ 0, 1, 0.0001, nan(f32) }) |share| {
        var wrong_share: GenoRun = mean_flow;
        wrong_share.task.reference.flow.network.mean_flow_jump_share = share;
        try expect(startsWith(u8, wrong_share.problem().?, share_field));
    }
    var flat_times: GenoRun = mean_flow;
    flat_times.task.reference.flow.network.mean_flow_time_scale = 0;
    try expect(startsWith(u8, flat_times.problem().?, "task.reference.flow.network.mean_flow_time_scale"));
    var no_floor: GenoRun = mean_flow;
    no_floor.task.reference.flow.network.mean_flow_loss_floor = 0;
    try expect(startsWith(u8, no_floor.problem().?, "task.reference.flow.network.mean_flow_loss_floor"));
    var no_jump: GenoRun = mean_flow;
    no_jump.task.reference.flow.network.euler_steps = 0;
    try expect(startsWith(u8, no_jump.problem().?, "task.reference.flow.network.euler_steps"));
}

test "FlowReference.network.goal_gain_column: a mean flow's guidance learned, a sample's one pass, and refusals" {
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    const live_getups: GenoRun = try embeddedNightRun("eighth_night_02_live_getups", arena);
    try expect(!live_getups.task.reference.flow.network.goal_gain_column);
    // The papers' gains, 1 to 8 drawn as w^-1 - a sample asked at 2, in one pass.
    var gained: GenoRun = live_getups;
    gained.task.reference.flow.network.mean_flow = true;
    gained.task.reference.flow.network.euler_steps = 1;
    gained.task.reference.flow.network.goal_gain_column = true;
    gained.task.reference.flow.network.goal_guidance = 2;
    const no_problem: ?[]const u8 = null;
    try expectEqual(no_problem, gained.problem());
    try expectEqual(no_problem, gained.dryRun().problem());
    const network: character_flow_kit.KinematicFlowSettings = gained.task.reference.flow.network;
    try expect(!network.isGuided());
    try expectEqual(@as(f32, 1), network.passGuidance());
    try expectEqual(@as(u32, 24), network.sampleRows(24));
    // A mean flow guided by two passes' mix instead: its jump's average is not the guided field's.
    const guidance_field: []const u8 = "task.reference.flow.network.goal_guidance";
    var two_passes: GenoRun = gained;
    two_passes.task.reference.flow.network.goal_gain_column = false;
    try expect(startsWith(u8, two_passes.problem().?, guidance_field));
    // The column for a flow that is no mean flow.
    var plain: GenoRun = gained;
    plain.task.reference.flow.network.mean_flow = false;
    try expect(startsWith(u8, plain.problem().?, "task.reference.flow.network.goal_gain_column"));
    // No gain to draw, a law against small gains, gains never taught, no free rows to weigh the goal against.
    var no_gains: GenoRun = gained;
    no_gains.task.reference.flow.network.goal_gain_most = 1;
    try expect(startsWith(u8, no_gains.problem().?, "task.reference.flow.network.goal_gain_most"));
    var negative_power: GenoRun = gained;
    negative_power.task.reference.flow.network.goal_gain_power = -1;
    try expect(startsWith(u8, negative_power.problem().?, "task.reference.flow.network.goal_gain_power"));
    for ([_]f32{ 0.5, 9 }) |guidance| {
        var untaught: GenoRun = gained;
        untaught.task.reference.flow.network.goal_guidance = guidance;
        try expect(startsWith(u8, untaught.problem().?, guidance_field));
    }
    var never_free: GenoRun = gained;
    never_free.task.reference.flow.network.goal_drop_share = 0;
    try expect(startsWith(u8, never_free.problem().?, "task.reference.flow.network.goal_drop_share"));
}

test "the eighth night's recipes: two flows, the tracker with live get-ups and its control - each as written" {
    // THE EIGHTH NIGHT (`examples/geno_lab/recipes/eighth_night/`, each embedded as `eighth_night_<name>`), in the
    // queue's order. The chunk code's flow alone (1), 6 h. The tracker with live get-ups (2): the seventh night's run 1
    // from its file, run 1's flow read from its file and kept beside it - shaped as run 1's, so the file is taken -
    // 14 h. Its control (3): the same tracker with no flow, 7 h. The frame latent's flow alone (4): run 1 in the other
    // space, 5.5 h. Each read as written and taken by the trainer, its dry run too. The trackers are the seventh
    // night's run 1 - so its file fills every part of theirs - but for the start, the 6 s after a fall, no rate boost
    // and the rule rising by the motion capture; the two alike but for the flow and the hours.
    const recipe_names = [_][]const u8{
        "01_chunk_flow",
        "02_live_getups",
        "03_mocap_getups",
        "04_frame_flow",
    };
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    var checks: report.Checks = .{};
    var runs: [recipe_names.len]GenoRun = undefined;
    inline for (recipe_names, &runs) |recipe_name, *run| {
        try checkEmbeddedRecipe("eighth_night_" ++ recipe_name, arena, &checks);
        run.* = try embeddedNightRun("eighth_night_" ++ recipe_name, arena);
        const dry_problem: ?[]const u8 = run.dryRun().problem();
        checks.holds(dry_problem == null, "the dry run of " ++ recipe_name ++ " is refused: {?s}\n", .{dry_problem});
    }
    const chunk_flow: GenoRun = runs[0];
    const live_getups: GenoRun = runs[1];
    const mocap_getups: GenoRun = runs[2];
    const frame_flow: GenoRun = runs[3];
    // The seventh night's database in all four, tracked.
    const seventh: GenoRun = try embeddedNightRun("seventh_night_01_everything", arena);
    for (runs) |run| {
        try expectEqual(GenoMotion.one_minute, run.task.motion);
        try expect(run.task.variants.mirrored);
        try expectEqualDeep(seventh.task.getup_database, run.task.getup_database);
    }
    // Run 1: the chunk code, 6 h, alone, its feet released at 20 cm. Run 4: the same flow in the frame latent, 5.5 h.
    const flow: FlowReference = chunk_flow.task.reference.flow;
    try expectEqual(character_flow_kit.FlowSpace.chunk_code, flow.space);
    try expectEqual(@as(f32, 6), flow.hours);
    try expectEqual(FlowThen.stop, flow.then);
    try expectEqual(@as(u32, FlowReference.most_rollouts), flow.rollouts);
    try expectEqual(@as(f32, 0.2), flow.noise.lock_release);
    try expectEqual(@as(u32, 0), flow.live_getups.batch);
    var frame_flow_as_one: FlowReference = frame_flow.task.reference.flow;
    try expectEqual(character_flow_kit.FlowSpace.frame_latent, frame_flow_as_one.space);
    try expectEqual(@as(f32, 5.5), frame_flow_as_one.hours);
    frame_flow_as_one.space = flow.space;
    frame_flow_as_one.hours = flow.hours;
    try expectEqualDeep(flow, frame_flow_as_one);
    // Run 2's flow: run 1's file, trained no further, kept beside the tracker - every shape run 1's.
    var live_flow: FlowReference = live_getups.task.reference.flow;
    try expectEqual(ReferenceSource.kinematic_flow, live_getups.task.reference.source);
    try expectEqualStrings("../01_chunk_flow/flow.znet", live_flow.start_from);
    try expectEqual(@as(f32, 0), live_flow.hours);
    try expectEqual(FlowThen.track_mocap, live_flow.then);
    try expectEqual(@as(u32, 64), live_flow.live_getups.batch);
    try expectEqual(@as(u32, 64), live_flow.live_getups.slots);
    try expect(!live_flow.getup_ways);
    live_flow.start_from = flow.start_from;
    live_flow.hours = flow.hours;
    live_flow.then = flow.then;
    live_flow.live_getups = flow.live_getups;
    try expectEqualDeep(flow, live_flow);
    try expectEqual(ReferenceSource.mocap, mocap_getups.task.reference.source);
    // The trackers: the seventh night's run 1 but for the start, the aftermath, the boost and the rule's rises.
    const tracker: SuperTrackLearner = live_getups.learner.supertrack;
    try expectEqualStrings("../../seventh/tracker.znet", tracker.start_from);
    try expectEqual(@as(u32, 180), tracker.aftermath_steps);
    try expectEqualDeep(@as(resident.RateBoost, .{}), tracker.policy_rate_boost);
    try expectEqual(robot_track.RiseSource.mocap, tracker.teacher.rise_from);
    var as_seventh: SuperTrackLearner = tracker;
    as_seventh.start_from = seventh.learner.supertrack.start_from;
    as_seventh.aftermath_steps = seventh.learner.supertrack.aftermath_steps;
    as_seventh.policy_rate_boost = seventh.learner.supertrack.policy_rate_boost;
    as_seventh.teacher.rise_from = seventh.learner.supertrack.teacher.rise_from;
    try expectEqualDeep(seventh.learner.supertrack, as_seventh);
    try expectEqualDeep(tracker, mocap_getups.learner.supertrack);
    // Judged alike; 14 h against 7.
    var control_as_live: GenoControls = mocap_getups.controls;
    try expectEqual(@as(f32, 14), live_getups.controls.stop_after_hours);
    try expectEqual(@as(f32, 7), control_as_live.stop_after_hours);
    control_as_live.stop_after_hours = live_getups.controls.stop_after_hours;
    try expectEqualDeep(live_getups.controls, control_as_live);
    try checks.finish();
}

test "the foundation: the eighth night's tracker and its control are the learner's defaults, but for their start" {
    // THE FOUNDATION AS THE DEFAULTS (`SuperTrackLearner`): the eighth night's run 2 and run 3 - its control - name
    // every setting of the foundation as they ran; read now, each is the learner's defaults to the last field, but for
    // the tracker's file it starts from. A night after it names only what it changes from them.
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    inline for (.{ "eighth_night_02_live_getups", "eighth_night_03_mocap_getups" }) |name| {
        const run: GenoRun = try embeddedNightRun(name, arena);
        const learner: SuperTrackLearner = run.learner.supertrack;
        try expectEqualStrings("../../seventh/tracker.znet", learner.start_from);
        var foundation: SuperTrackLearner = .{};
        foundation.start_from = learner.start_from;
        try expectEqualDeep(foundation, learner);
    }
}

test "the projection's bench: three recipes the trainer takes, alike but for the world model's output" {
    // THE PROJECTION's BENCH (`examples/geno_lab/recipes/projection_bench/`, each embedded as
    // `projection_bench_<name>`): the world model's output the change (1), a projected state three decisions on (2),
    // a projected state at each feature's own pace (3). Each read as written and taken by the trainer, its dry run
    // too; the three the same run but for the output - and the K run 2 alone reads - and the control the sixth
    // night's tracker on the clips with thirty rounds of the world model alone.
    const recipe_names = [_][]const u8{
        "01_change",
        "02_projected_3",
        "03_own_pace",
    };
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    var checks: report.Checks = .{};
    var runs: [recipe_names.len]GenoRun = undefined;
    inline for (recipe_names, &runs) |recipe_name, *run| {
        try checkEmbeddedRecipe("projection_bench_" ++ recipe_name, arena, &checks);
        run.* = try embeddedNightRun("projection_bench_" ++ recipe_name, arena);
        const dry_problem: ?[]const u8 = run.dryRun().problem();
        checks.holds(dry_problem == null, "the dry run of " ++ recipe_name ++ " is refused: {?s}\n", .{dry_problem});
    }
    const control: SuperTrackLearner = runs[0].learner.supertrack;
    const projected: SuperTrackLearner = runs[1].learner.supertrack;
    const at_own_pace: SuperTrackLearner = runs[2].learner.supertrack;
    try expectEqual(resident.WorldOutput.change, control.world_output);
    try expectEqual(resident.WorldOutput.projected_state, projected.world_output);
    try expectEqual(@as(u32, 3), projected.projection_steps);
    try expectEqual(resident.WorldOutput.projected_at_own_pace, at_own_pace.world_output);
    // One difference: each projected run with the control's output and K is the control.
    const projected_runs = [_]GenoRun{ runs[1], runs[2] };
    for (projected_runs) |projected_run| {
        var as_the_control: SuperTrackLearner = projected_run.learner.supertrack;
        as_the_control.world_output = control.world_output;
        as_the_control.projection_steps = control.projection_steps;
        try expectEqualDeep(control, as_the_control);
        try expectEqualDeep(runs[0].task, projected_run.task);
        try expectEqualDeep(runs[0].controls, projected_run.controls);
    }
    // The control: the sixth night's tracker on the clips, the world model alone for 300 updates, two and a half
    // hours, judged at 1,000, 2,000 and its end.
    const sixth_clips: GenoRun = try embeddedNightRun("sixth_night_02_clips", arena);
    var sixth_tracker: SuperTrackLearner = sixth_clips.learner.supertrack;
    sixth_tracker.world_alone_updates = control.world_alone_updates;
    try expectEqual(@as(u32, 300), control.world_alone_updates);
    try expectEqualDeep(sixth_tracker, control);
    try expectEqual(ReferenceSource.mocap, runs[0].task.reference.source);
    try expectEqual(@as(f32, 2.5), runs[0].controls.stop_after_hours);
    try checks.finish();
}

test "a flow from another run's file: no hours are refused without a file, taken with one, and written as read" {
    // A FLOW's START FROM A FILE (`FlowReference.start_from`). A flow from nothing must train: no hours is refused.
    // A flow from a file may be sampled as the file has it: no hours is taken, and its dry run stays a flow that
    // trains no further, while a flow with hours keeps a few seconds of them. The file's path goes through a run's
    // text and back unchanged.
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    const from_nothing: FlowReference = .{ .hours = 0 };
    try expect(from_nothing.problem() != null);
    const sampled: FlowReference = .{ .hours = 0, .start_from = "../03_week_flow/flow.znet" };
    try expectEqual(@as(?[]const u8, null), sampled.problem());
    try expectEqual(@as(f32, 0), sampled.dryRun().hours);
    try expectEqual(@as(?[]const u8, null), sampled.dryRun().problem());
    const trained_on: FlowReference = .{ .hours = 3, .start_from = "../03_week_flow/flow.znet" };
    try expectEqual(@as(?[]const u8, null), trained_on.problem());
    try expect(trained_on.dryRun().hours > 0);
    const never_negative: FlowReference = .{ .hours = -1, .start_from = "../03_week_flow/flow.znet" };
    try expect(never_negative.problem() != null);
    // Through a run's text: the sixth night's flow alone, started from a file.
    var run: GenoRun = try embeddedNightRun("sixth_night_03_flow_alone", arena);
    run.task.reference.flow.start_from = sampled.start_from;
    run.task.reference.flow.hours = 0;
    try expectEqual(@as(?[]const u8, null), run.problem());
    var text: Io.Writer.Allocating = .init(arena);
    try run.write(&text.writer);
    const written: [:0]const u8 = try arena.dupeSentinel(u8, text.written(), 0);
    var failure: GenoRun.ParseFailure = .{ .description = "" };
    const read_back: GenoRun = try .parse(testing_allocator, arena, written, &failure);
    try expectEqualStrings(sampled.start_from, read_back.task.reference.flow.start_from);
    try expectEqualDeep(run, read_back);
}

test "a tracker from another run's file: none by default, kept by the dry run, and written as read" {
    // THE TRACKER's START FILE (`SuperTrackLearner.start_from`). None by default; a run naming one is taken as it is -
    // the file is read at the run's first start, and a dry run's is resolved by the trainer to that run's own dry run -
    // and the path goes through a run's text and back unchanged.
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    var run: GenoRun = try embeddedNightRun("seventh_night_03_mocap_getups", arena);
    try expectEqualStrings("", run.learner.supertrack.start_from);
    const tracker_path: []const u8 = "../01_everything/tracker.znet";
    run.learner.supertrack.start_from = tracker_path;
    try expectEqual(@as(?[]const u8, null), run.problem());
    try expectEqualStrings(tracker_path, run.dryRun().learner.supertrack.start_from);
    var text: Io.Writer.Allocating = .init(arena);
    try run.write(&text.writer);
    const written: [:0]const u8 = try arena.dupeSentinel(u8, text.written(), 0);
    var failure: GenoRun.ParseFailure = .{ .description = "" };
    const read_back: GenoRun = try .parse(testing_allocator, arena, written, &failure);
    try expectEqualStrings(tracker_path, read_back.learner.supertrack.start_from);
    try expectEqualDeep(run, read_back);
}

test "the clock by rounds: the working clock by default, a dry run's a quarter minute a round, written as read" {
    // THE TRAINING CLOCK BY ROUNDS (`GenoControls.minutes_a_round`) and THE PHASE COUNTED (`FlowReference.updates`).
    // A recipe keeps the working clock and a phase on its budget unless it says otherwise; its dry run counts its
    // rounds a quarter minute each and its flow's updates by its timing's count, so that two dry runs of one build
    // train alike; and both settings go through a run's text and back unchanged.
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    var run: GenoRun = try embeddedNightRun("seventh_night_03_mocap_getups", arena);
    try expectEqual(@as(f32, 0), run.controls.minutes_a_round);
    try expectEqual(@as(u32, 0), run.task.reference.flow.updates);
    const dry: GenoRun = run.dryRun();
    try expectEqual(@as(f32, 0.25), dry.controls.minutes_a_round);
    try expectEqual(dry.task.reference.flow.timing_updates, dry.task.reference.flow.updates);
    run.controls.minutes_a_round = 0.5;
    run.task.reference.flow.updates = 300;
    var text: Io.Writer.Allocating = .init(arena);
    try run.write(&text.writer);
    const written: [:0]const u8 = try arena.dupeSentinel(u8, text.written(), 0);
    var failure: GenoRun.ParseFailure = .{ .description = "" };
    const read_back: GenoRun = try .parse(testing_allocator, arena, written, &failure);
    try expectEqual(@as(f32, 0.5), read_back.controls.minutes_a_round);
    try expectEqual(@as(u32, 300), read_back.task.reference.flow.updates);
    try expectEqualDeep(run, read_back);
}

test "the live get-ups: none by default, a batch past the most refused, never beside a flow alone, written as read" {
    // THE FLOW KEPT BESIDE THE TRACKER (`LiveGetUps`). None by default. A batch of the most is taken and one more
    // refused, as is a batch with no seconds to its get-ups, fewer slots than the batch, more than the most, or a
    // stillness no body meets; a flow alone (`then = .stop`) has no tracker to keep it beside, and a run without the
    // ways' machinery (`teacher.ways` with planners) no way to give a get-up as. A dry run keeps a few short ones,
    // every body down counted still. A run's live get-ups go through its text and back unchanged.
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    const none: LiveGetUps = .{};
    try expectEqual(@as(?[]const u8, null), none.problem());
    const most: LiveGetUps = .{ .batch = LiveGetUps.most_batch, .seconds = 6, .slots = LiveGetUps.most_slots };
    try expectEqual(@as(?[]const u8, null), most.problem());
    const past_most: LiveGetUps = .{ .batch = LiveGetUps.most_batch + 1, .slots = LiveGetUps.most_slots };
    try expect(past_most.problem() != null);
    const no_seconds: LiveGetUps = .{ .batch = 8, .seconds = 0, .slots = 8 };
    try expect(no_seconds.problem() != null);
    const few_slots: LiveGetUps = .{ .batch = 8, .slots = 7 };
    try expect(few_slots.problem() != null);
    const many_slots: LiveGetUps = .{ .batch = 8, .slots = LiveGetUps.most_slots + 1 };
    try expect(many_slots.problem() != null);
    const never_still: LiveGetUps = .{ .batch = 8, .slots = 8, .still_root_speed = 0 };
    try expect(never_still.problem() != null);
    const served_none: LiveGetUps = .{ .batch = 8, .slots = 8, .serve_share = 0 };
    try expect(served_none.problem() != null);
    const half_served: LiveGetUps = .{ .batch = 8, .slots = 8, .serve_share = 0.5 };
    try expectEqual(@as(?[]const u8, null), half_served.problem());
    // The many screened: sixteen candidates a body, the best four baked; every one baked where none is screened; none
    // baked refused.
    const screened: LiveGetUps = .{ .batch = 64, .slots = 64, .candidates = 16, .baked = 4 };
    try expectEqual(@as(?[]const u8, null), screened.problem());
    try expect(screened.isScreened() and screened.bakedCount() == 4 and screened.bodiesPerBatch() == 4);
    const all_baked: LiveGetUps = .{ .batch = 8, .slots = 8, .candidates = 2, .baked = 4 };
    try expect(!all_baked.isScreened() and all_baked.bakedCount() == 2);
    const none_baked: LiveGetUps = .{ .batch = 8, .slots = 8, .baked = 0 };
    try expect(none_baked.problem() != null);
    // Through a run's text: the seventh night's everything, its flow kept beside the tracker.
    var run: GenoRun = try embeddedNightRun("seventh_night_01_everything", arena);
    run.task.reference.flow.live_getups = most;
    try expectEqual(@as(?[]const u8, null), run.problem());
    var text: Io.Writer.Allocating = .init(arena);
    try run.write(&text.writer);
    const written: [:0]const u8 = try arena.dupeSentinel(u8, text.written(), 0);
    var failure: GenoRun.ParseFailure = .{ .description = "" };
    const read_back: GenoRun = try .parse(testing_allocator, arena, written, &failure);
    try expectEqual(most, read_back.task.reference.flow.live_getups);
    try expectEqualDeep(run, read_back);
    // Its dry run: a few short ones, every body down counted still, and still taken.
    const dry: GenoRun = run.dryRun();
    const dry_live: LiveGetUps = dry.task.reference.flow.live_getups;
    try expect(dry_live.batch == 4 and dry_live.slots == 4 and dry_live.seconds <= 2);
    try expect(dry_live.still_root_speed > 1000 and dry_live.still_turning_speed > 1000);
    try expectEqual(@as(?[]const u8, null), dry.problem());
    // A screening run's dry run screens too: its two candidates read, the best one baked.
    var screening_run: GenoRun = run;
    screening_run.task.reference.flow.live_getups = screened;
    const screening_dry: LiveGetUps = screening_run.dryRun().task.reference.flow.live_getups;
    try expect(screening_dry.isScreened() and screening_dry.candidates == 2 and screening_dry.bakedCount() == 1);
    // The same flow alone: refused for its live get-ups.
    var alone: FlowReference = run.task.reference.flow;
    alone.then = .stop;
    alone.getup_ways = false;
    const why: []const u8 = alone.problem() orelse return error.TestUnexpectedResult;
    try expect(indexOf(u8, why, "live_getups") != null);
    // A run whose teacher gives no ways: refused for its live get-ups.
    var wayless: GenoRun = run;
    wayless.learner.supertrack.teacher.ways = false;
    const wayless_why: []const u8 = wayless.problem() orelse return error.TestUnexpectedResult;
    try expect(indexOf(u8, wayless_why, "live_getups") != null);
}

test "the flow's space: the frame latent by default, the chunk code checked, small in a dry run, written as read" {
    // THE SPACE THE FLOW DRAWS IN (`FlowReference.space`). The frame latent by default - the reference's. The seventh
    // night's everything in the chunk code is taken; refused without a frame of chunk, without a number of code, and
    // with more rollouts than one of the decoder's passes holds; taken beside live get-ups at the most batch, whose
    // sampler lays passes of its own. Its dry run keeps the chunk, shrinks the networks, and is taken. It goes through
    // its text and back unchanged.
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    const default_flow: FlowReference = .{};
    try expectEqual(character_flow_kit.FlowSpace.frame_latent, default_flow.space);
    var run: GenoRun = try embeddedNightRun("seventh_night_01_everything", arena);
    run.task.reference.flow.space = .chunk_code;
    run.task.reference.flow.live_getups = .{};
    try expectEqual(@as(?[]const u8, null), run.problem());
    const chunk_flow: FlowReference = run.task.reference.flow;
    var no_chunk: FlowReference = chunk_flow;
    no_chunk.chunk_code.chunk_frames = 0;
    const no_chunk_why: []const u8 = no_chunk.problem() orelse return error.TestUnexpectedResult;
    try expect(indexOf(u8, no_chunk_why, "chunk_code") != null);
    var no_code: FlowReference = chunk_flow;
    no_code.chunk_code.code_width = 0;
    const no_code_why: []const u8 = no_code.problem() orelse return error.TestUnexpectedResult;
    try expect(indexOf(u8, no_code_why, "chunk_code") != null);
    var few_windows: FlowReference = chunk_flow;
    few_windows.chunk_code.batch_windows = chunk_flow.rollouts - 1;
    const few_windows_why: []const u8 = few_windows.problem() orelse return error.TestUnexpectedResult;
    try expect(indexOf(u8, few_windows_why, "batch_windows") != null);
    var live: FlowReference = chunk_flow;
    live.live_getups = .{ .batch = LiveGetUps.most_batch, .seconds = 6, .slots = LiveGetUps.most_slots };
    try expect(live.live_getups.batch > chunk_flow.rollouts);
    try expectEqual(@as(?[]const u8, null), live.problem());
    // Its dry run: the chunk kept, the networks small, and still taken.
    const dry: GenoRun = run.dryRun();
    const dry_code: character_flow_kit.ChunkCodeSettings = dry.task.reference.flow.chunk_code;
    try expectEqual(chunk_flow.chunk_code.chunk_frames, dry_code.chunk_frames);
    try expect(dry_code.hidden_width <= 32 and dry_code.code_width <= 16 and dry_code.batch_windows <= 32);
    try expectEqual(@as(?[]const u8, null), dry.problem());
    // Through a run's text and back.
    var text: Io.Writer.Allocating = .init(arena);
    try run.write(&text.writer);
    const written: [:0]const u8 = try arena.dupeSentinel(u8, text.written(), 0);
    var failure: GenoRun.ParseFailure = .{ .description = "" };
    const read_back: GenoRun = try .parse(testing_allocator, arena, written, &failure);
    try expectEqual(character_flow_kit.FlowSpace.chunk_code, read_back.task.reference.flow.space);
    try expectEqualDeep(run, read_back);
}

test "the get-up database: its folder needed, every take named, tracked by SuperTrack alone, and written as read" {
    // THE GET-UP DATABASE (`GenoRunTask.getup_database`): takes without a folder are refused, a take without a name,
    // and a tracked database without takes; a database with both is taken, a run's dry run keeps it, and it goes
    // through a run's text and back unchanged - a whole take and a cut, tracked.
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    const takes = [_]GetUpDatabase.Take{
        .{ .name = "fallAndGetUp1_subject1" },
        .{ .name = "fallAndGetUp2_subject2", .first = 120, .count = 600 },
    };
    const without_folder: GetUpDatabase = .{ .takes = &takes };
    try expect(without_folder.problem() != null);
    const nameless_takes = [_]GetUpDatabase.Take{.{ .name = "" }};
    const nameless: GetUpDatabase = .{ .folder = "../lafan1", .takes = &nameless_takes };
    try expect(nameless.problem() != null);
    const tracking_nothing: GetUpDatabase = .{ .tracked = true };
    try expect(tracking_nothing.problem() != null);
    const database: GetUpDatabase = .{ .folder = "../lafan1", .takes = &takes, .tracked = true };
    try expectEqual(@as(?[]const u8, null), database.problem());
    // Through a run's text: the sixth night's flow then tracking, with the database tracked.
    var run: GenoRun = try embeddedNightRun("sixth_night_01_flow_motion", arena);
    run.task.getup_database = database;
    try expectEqual(@as(?[]const u8, null), run.problem());
    try expectEqual(takes.len, run.dryRun().task.getup_database.takes.len);
    var text: Io.Writer.Allocating = .init(arena);
    try run.write(&text.writer);
    const written: [:0]const u8 = try arena.dupeSentinel(u8, text.written(), 0);
    var failure: GenoRun.ParseFailure = .{ .description = "" };
    const read_back: GenoRun = try .parse(testing_allocator, arena, written, &failure);
    const read_database: GetUpDatabase = read_back.task.getup_database;
    try expectEqual(takes.len, read_database.takes.len);
    try expectEqualStrings(takes[1].name, read_database.takes[1].name);
    try expectEqual(takes[1].first, read_database.takes[1].first);
    try expectEqual(takes[1].count, read_database.takes[1].count);
    try expect(read_database.tracked);
    try expectEqualDeep(run, read_back);
}

test "the kept rises: at most 64, a folder needed, ways back needed, and written as read" {
    // THE KEPT RISES MADE WAYS (`GenoRunTask.kept_rises`): more than the most are refused, and rises without a
    // folder; a run reading them whose planners choose no ways is refused - the ways' rule is what rises by them; the
    // eighth night's run of the motion capture's get-ups, whose planners choose ways, takes them, and they go through
    // a run's text and back unchanged.
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    const kept_folder: []const u8 = "../02_live_getups/chosen_getups";
    const too_many: KeptRises = .{ .folder = kept_folder, .most = KeptRises.most_rises + 1 };
    try expect(too_many.problem() != null);
    const without_folder: KeptRises = .{ .most = 8 };
    try expect(without_folder.problem() != null);
    const kept: KeptRises = .{ .folder = kept_folder, .most = 32 };
    try expectEqual(@as(?[]const u8, null), kept.problem());
    // Without ways: the sixth night's flow then tracking, its teacher choosing none.
    var without_ways: GenoRun = try embeddedNightRun("sixth_night_01_flow_motion", arena);
    without_ways.task.kept_rises = kept;
    try expect(without_ways.problem() != null);
    // With ways: the eighth night's motion capture's get-ups.
    var run: GenoRun = try embeddedNightRun("eighth_night_03_mocap_getups", arena);
    run.task.kept_rises = kept;
    try expectEqual(@as(?[]const u8, null), run.problem());
    var text: Io.Writer.Allocating = .init(arena);
    try run.write(&text.writer);
    const written: [:0]const u8 = try arena.dupeSentinel(u8, text.written(), 0);
    var failure: GenoRun.ParseFailure = .{ .description = "" };
    const read_back: GenoRun = try .parse(testing_allocator, arena, written, &failure);
    try expectEqualStrings(kept_folder, read_back.task.kept_rises.folder);
    try expectEqual(kept.most, read_back.task.kept_rises.most);
    try expectEqualDeep(run, read_back);
}

test "the search's recipes: every point of the curve read as written, its planners alone, the first with a budget" {
    // THE SEARCH ON THE TRUE PHYSICS (`examples/geno_lab/recipes/p0_search/`, each embedded as `p0_search_<name>`):
    // every character a planner acting from its plans alone, whole actions about the servo scored by SuperMimic's
    // reward with a loss costing 300; the world model and the policy learning from the planners in a first phase that
    // lasts the run, its gate never opening; twenty minutes each, the student judged at the end alone, no pushes.
    // Then every point against the first, its budget - planners, candidates, rounds, horizon, replan interval - put
    // back: the two equal to the last field.
    const search_recipe_names = [_][]const u8{
        "01_c16_r1_h8",
        "02_c64_r1_h8",
        "03_c64_r3_h16",
        "04_c256_r3_h16",
    };
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    var checks: report.Checks = .{};
    var search_runs: [search_recipe_names.len]GenoRun = undefined;
    inline for (search_recipe_names, &search_runs) |recipe_name, *search_run| {
        try checkEmbeddedRecipe("p0_search_" ++ recipe_name, arena, &checks);
        search_run.* = try embeddedNightRun("p0_search_" ++ recipe_name, arena);
    }
    const first: GenoRun = search_runs[0];
    const learner: SuperTrackLearner = first.learner.supertrack;
    const teacher: Teacher = learner.teacher;
    try expectEqual(learner.characters, teacher.planners);
    try expect(teacher.planning.alone);
    try expectEqual(@as(f32, 300), teacher.planning.loss_cost);
    try expectEqual(@as(f32, 1.5), teacher.planning.drawing.offset_noise_spreads);
    try expectEqual(@as(u32, 4), teacher.lookaheads_kept);
    try expect(learner.policy_objective == .super_mimic_reward);
    // The foundation's objective and action: no critic past the horizon; the action filter, which the planners'
    // plans pass through as the policy's choices do; the imagined actions at the collection's noise.
    try expect(!learner.policy_bootstrap);
    try expectEqual(@as(f32, 0.25), learner.filter);
    try expectEqual(@as(f32, 0.5), learner.stiffness_filter);
    try expectEqual(@as(f32, 0.1), learner.rollout_sigma);
    // The first phase lasts the run: its bound past any iteration twenty minutes reach, its gate never opening.
    try expect(learner.phases.enabled);
    try expectEqual(@as(u32, 1_000_000), learner.phases.phase_one_iterations);
    try expectEqual(@as(u32, 0), learner.phases.gate.passes_needed);
    // The budget of the first point: the first night's planners, alone.
    try expectEqual(@as(u32, 32), teacher.planners);
    try expectEqual(@as(u32, 16), teacher.planning.candidates_per_planner);
    try expectEqual(@as(u32, 1), teacher.planning.rounds);
    try expectEqual(@as(u32, 3), teacher.planning.shape.knot_count);
    try expectEqual(@as(u32, 8), teacher.planning.shape.horizon);
    try expectEqual(@as(u32, 4), teacher.planning.replan_interval);
    // Every point's task and controls the first's: twenty minutes, judged at the end alone, no pushes.
    for (search_runs) |search_run| {
        try expect(std.meta.eql(first.task, search_run.task));
        const controls: GenoControls = search_run.controls;
        try expectEqual(@as(f32, 0.33), controls.stop_after_hours);
        try expectEqual(@as(u64, 0), controls.stop_after_training_rounds);
        try expectEqual(@as(usize, 0), controls.judge.at_iterations.len);
        try expectEqual(@as(u64, 1_000_000), controls.judge.every_iterations);
        try expectEqual(@as(usize, 0), controls.probe.speeds.len);
        try expectEqual(@as(u64, 0), controls.checkpoint_every_iterations);
    }
    // Each later point against the first, its budget put back: (P, C, R, knots, H, I).
    const Budget = struct { planners: u32, candidates: u32, rounds: u32, knots: u32, horizon: u32, interval: u32 };
    const budgets = [_]Budget{
        .{ .planners = 32, .candidates = 64, .rounds = 1, .knots = 3, .horizon = 8, .interval = 2 },
        .{ .planners = 32, .candidates = 64, .rounds = 3, .knots = 5, .horizon = 16, .interval = 2 },
        .{ .planners = 8, .candidates = 256, .rounds = 3, .knots = 5, .horizon = 16, .interval = 2 },
    };
    for (search_runs[1..], budgets) |search_run, budget| {
        var point: SuperTrackLearner = search_run.learner.supertrack;
        const planning: rbt.PlanningOptions = point.teacher.planning;
        try expectEqual(budget.planners, point.teacher.planners);
        try expectEqual(budget.planners, point.characters);
        try expectEqual(budget.candidates, planning.candidates_per_planner);
        try expectEqual(budget.rounds, planning.rounds);
        try expectEqual(budget.knots, planning.shape.knot_count);
        try expectEqual(budget.horizon, planning.shape.horizon);
        try expectEqual(budget.interval, planning.replan_interval);
        point.characters = learner.characters;
        point.teacher.planners = teacher.planners;
        point.teacher.planning.candidates_per_planner = teacher.planning.candidates_per_planner;
        point.teacher.planning.rounds = teacher.planning.rounds;
        point.teacher.planning.shape = teacher.planning.shape;
        point.teacher.planning.replan_interval = teacher.planning.replan_interval;
        try expectEqualDeep(learner, point);
    }
    // Each point's dry run is a run the trainer takes: its planners alone still every character.
    for (search_runs, search_recipe_names) |search_run, recipe_name| {
        const dry: GenoRun = search_run.dryRun();
        const dry_problem: ?[]const u8 = dry.problem();
        checks.holds(dry_problem == null, "{s}'s dry run is refused: {?s}\n", .{ recipe_name, dry_problem });
        const dry_learner: SuperTrackLearner = dry.learner.supertrack;
        try expectEqual(dry_learner.characters, dry_learner.teacher.planners);
    }
    try checks.finish();
}

test "JudgeSchedule: the rows and the multiples of the interval, each once; never iteration 0" {
    const schedule: JudgeSchedule = .{};
    const judged_by_default = [_]u64{ 100, 200, 300, 500, 1_000, 1_300, 1_500, 2_000, 3_000, 4_000, 5_000 };
    for (judged_by_default) |iteration| {
        try expect(schedule.judgesAt(iteration));
    }
    const passed_by_default = [_]u64{ 0, 1, 99, 101, 400, 1_200, 2_500, 3_500, 4_001 };
    for (passed_by_default) |iteration| {
        try expect(!schedule.judgesAt(iteration));
    }
    const rows_alone: JudgeSchedule = .{ .at_iterations = &.{ 7, 30 }, .every_iterations = 0 };
    try expect(rows_alone.judgesAt(7) and rows_alone.judgesAt(30) and !rows_alone.judgesAt(60));
    const never: JudgeSchedule = .{ .at_iterations = &.{}, .every_iterations = 0 };
    try expect(!never.judgesEver());
    try expect(!never.judgesAt(1_000));
    // A row at iteration 0 is refused by name, as a run file would have it.
    const zero_row: GenoRun = .{ .controls = .{ .judge = .{ .at_iterations = &.{ 0, 100 } } } };
    const why: []const u8 = zero_row.problem() orelse return error.TestExpectedRefusal;
    try expect(indexOf(u8, why, "controls.judge.at_iterations") != null);
}

test "a run's limits: rounds of training, updates, hours - each ends it alone, 0 is none, rounds are SuperTrack's" {
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    // A recipe's control read back.
    var failure: GenoRun.ParseFailure = .{ .description = "" };
    const source: [:0]const u8 =
        \\.{ .learner = .{ .supertrack = .{} }, .controls = .{ .stop_after_training_rounds = 200 } }
    ;
    const run: GenoRun = try .parse(testing_allocator, arena, source, &failure);
    try expectEqual(@as(u64, 200), run.controls.stop_after_training_rounds);
    try expect(run.problem() == null);
    // No limits: nothing ends the run.
    const no_limits: GenoControls = .{};
    try expect(!no_limits.limitReached(1000, 1_000_000, 1_000_000));
    // Rounds of training: the run goes on through the 199th, and ends at the 200th - whatever its updates and hours.
    const by_rounds: GenoControls = .{ .stop_after_training_rounds = 200 };
    try expect(!by_rounds.limitReached(1000, 1_000_000, 199));
    try expect(by_rounds.limitReached(0, 0, 200));
    // Policy updates, and hours, each alone.
    const by_updates: GenoControls = .{ .stop_after_updates = 50 };
    try expect(!by_updates.limitReached(1000, 49, 1_000_000));
    try expect(by_updates.limitReached(0, 50, 0));
    const by_hours: GenoControls = .{ .stop_after_hours = 0.5 };
    try expect(!by_hours.limitReached(0.49, 1_000_000, 1_000_000));
    try expect(by_hours.limitReached(0.5, 0, 0));
    // Several limits: the first reached ends it.
    const first_check: GenoControls = .{ .stop_after_training_rounds = 200, .stop_after_hours = 0.5 };
    try expect(first_check.limitReached(0.2, 0, 200));
    try expect(first_check.limitReached(0.5, 0, 120));
    try expect(!first_check.limitReached(0.4, 0, 120));
    // Another learner never counts a round of training: its run is refused, naming the field.
    const ppo_run: GenoRun = .{ .controls = .{ .stop_after_training_rounds = 10 } };
    const ppo_problem: []const u8 = ppo_run.problem() orelse return error.RoundLimitAcceptedForPpo;
    try expect(startsWith(u8, ppo_problem, "controls.stop_after_training_rounds"));
}

test "the first run's recipe: read as written, every part on, on the device - and the trainer takes it" {
    // THE RECIPE IN THE REPOSITORY (`examples/geno_lab/recipes/first_run.zon`), read as the trainer reads a run
    // folder's `run.zon`: a field renamed or moved since it was written refuses it here, not at the start of a night.
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    var failure: GenoRun.ParseFailure = .{ .description = "" };
    const recipe_source: [:0]const u8 = @embedFile("first_run_recipe");
    const run: GenoRun = GenoRun.parse(testing_allocator, arena, recipe_source, &failure) catch |err| {
        report.failure("the first run's recipe is refused: {s}\n", .{failure.description});
        return err;
    };
    var checks: report.Checks = .{};
    const problem: ?[]const u8 = run.problem();
    checks.holds(problem == null, "the trainer refuses the first run's recipe: {?s}\n", .{problem});
    // Every part on: the device, the teacher and the phases, the mirror images, the pushes, returns, the critic with
    // its real lambda, the policy's slow average.
    const learner: SuperTrackLearner = run.learner.supertrack;
    checks.holds(learner.physics == .device, "the recipe is not on the device\n", .{});
    checks.holds(learner.teacher.planners > 0, "the recipe has no teacher\n", .{});
    checks.holds(learner.phases.enabled, "the recipe has no phases\n", .{});
    const variants: ClipVariants = run.task.variants;
    checks.holds(variants.mirrored, "the recipe has no mirror images\n", .{});
    checks.holds(learner.pushes.rate_per_second > 0, "the recipe has no pushes\n", .{});
    checks.holds(learner.return_steps > 0, "the recipe has no returns\n", .{});
    const critic_learns_returns: bool = learner.train_critic and learner.critic.real_lambda > 0;
    checks.holds(critic_learns_returns, "the recipe's critic does not fit lambda-returns\n", .{});
    checks.holds(learner.policy_average_decay > 0, "the recipe's policy has no slow average\n", .{});
    checks.holds(learner.skip_steps > 0, "the recipe's world model has no skip head\n", .{});
    checks.holds(learner.policy_skip_steps > 0, "the recipe's policy does not step through skips\n", .{});
    // One planner or more on every clip: the planners are the first characters, each on the clip of its index.
    const clip_count: usize = run.task.motion.clipLabels().len * variants.sideCount();
    const planners: usize = learner.teacher.planners;
    checks.holds(planners >= clip_count, "{d} planners for {d} clips\n", .{ planners, clip_count });
    try checks.finish();
}

test "GenoRun: a run of any learner with its defaults can be trained; a setting out of range is named by its path" {
    const ppo_run: GenoRun = .{};
    const supertrack_run: GenoRun = .{ .learner = .{ .supertrack = .{} } };
    const tdmpc_run: GenoRun = .{ .learner = .{ .efficient_tdmpc = .{} } };
    try expectEqual(@as(?[]const u8, null), ppo_run.problem());
    try expectEqual(@as(?[]const u8, null), supertrack_run.problem());
    try expectEqual(@as(?[]const u8, null), tdmpc_run.problem());
    const out_of_range = [_]GenoRun{
        .{ .learner = .{ .ppo = .{ .beta = 0 } } },
        .{ .learner = .{ .ppo = .{ .envs = 0 } } },
        .{ .learner = .{ .supertrack = .{ .rows = 0 } } },
        .{ .learner = .{ .supertrack = .{ .filter = 0.0 } } },
        .{ .learner = .{ .supertrack = .{ .rollout_sigma = -0.1 } } },
        .{ .learner = .{ .supertrack = .{ .physics = .device, .limb_stiffness = true, .exploration_filter = 0.01 } } },
        .{ .learner = .{ .supertrack = .{ .physics = .device, .limb_stiffness = true, .exploration_trouble = -1 } } },
        .{ .learner = .{ .supertrack = .{ .physics = .device, .limb_stiffness = true, .trouble_scale = 0 } } },
        .{ .learner = .{ .efficient_tdmpc = .{ .dynamics_heads = 0 } } },
        .{ .learner = .{ .efficient_tdmpc = .{ .pessimism = -1 } } },
        .{ .learner = .{ .efficient_tdmpc = .{ .characters = 0 } } },
        .{ .learner = .{ .efficient_tdmpc = .{ .max_episode_steps = 1 } } },
        .{ .learner = .{ .efficient_tdmpc = .{ .update_to_data = 0 } } },
        .{ .learner = .{ .efficient_tdmpc = .{ .replay_steps = 299 } } },
        .{ .learner = .{ .efficient_tdmpc = .{ .aftermath_steps = 11 } } },
        .{ .learner = .{ .efficient_tdmpc = .{ .acting_horizon = 40 } } },
        .{ .controls = .{ .save_minutes = 0 } },
        .{ .controls = .{ .kept_state_checkpoints = 9 } },
    };
    const named = [_][]const u8{
        "learner.ppo.beta: above 0, at most 1",
        "learner.ppo.envs: at least 1 character",
        "learner.supertrack.rows: at least 1 window",
        "learner.supertrack.filter: above 0, at most 1",
        "learner.supertrack.rollout_sigma: 0 or more",
        "learner.supertrack.exploration_filter: from 0.05 to 1",
        "learner.supertrack.exploration_trouble: 0 or more",
        "learner.supertrack.trouble_scale: above 0",
        "learner.efficient_tdmpc.dynamics_heads: at least 1 head",
        "learner.efficient_tdmpc.pessimism: 0 or more",
        "learner.efficient_tdmpc.characters: at least 1",
        "learner.efficient_tdmpc.max_episode_steps: at least one decision (decimation steps)",
        "learner.efficient_tdmpc.update_to_data: at least 1",
        "learner.efficient_tdmpc.replay_steps: at least one episode's decisions (max_episode_steps / decimation)",
        // EfficientTDMPC's acting planner looks 6 decisions ahead, 12 physics steps at DReCon's interval: an
        // aftermath of 11 falls short, and a planner looking 40 decisions ahead needs 80 - more than the default 60.
        "learner.efficient_tdmpc.aftermath_steps: at least the acting planner's reach (acting horizon x decimation)",
        "learner.efficient_tdmpc.aftermath_steps: at least the acting planner's reach (acting horizon x decimation)",
        "controls.save_minutes: above 0",
        "controls.kept_state_checkpoints: 0 to 8",
    };
    for (out_of_range, named) |run, expected| {
        try expect(eql(u8, expected, run.problem().?));
    }
    // At the edge, exactly the planner's reach is enough, and one episode's decisions of replay.
    const edge_learner: TdmpcLearner = .{ .aftermath_steps = 12, .replay_steps = 300 };
    const at_the_edges: GenoRun = .{ .learner = .{ .efficient_tdmpc = edge_learner } };
    try expectEqual(@as(?[]const u8, null), at_the_edges.problem());
    // The older format names the same checks by its own paths.
    const older: PpoRun = .{ .recipe = .{ .beta = 0 } };
    try expect(eql(u8, "recipe.beta: above 0, at most 1", older.problem().?));
}

test "TdmpcLearner: the agent's configuration is the preset's, with the run's settings in place of its own" {
    // EfficientTDMPC's preset on the dance: four dynamics heads, the acting planner six decisions ahead scoring by
    // the mean over its prefixes, pessimism 10 in reanalyze (a fall can cut an episode early), and the discount
    // of an episode of 300 decisions (600 physics steps held 2 each) - BMPC's rule, 0.983.
    const defaults: TdmpcLearner = .{};
    try expectEqual(@as(u32, 300), defaults.episodeDecisions());
    const efficient: TdmpcAgent.Config = defaults.agentConfig();
    try expectEqual(@as(usize, 4), efficient.dynamics_heads);
    try expectEqual(@as(usize, 6), efficient.acting.horizon);
    try expectEqual(zrl.PlanObjective.mean_over_depths, efficient.acting.objective);
    try expectEqual(@as(f32, 10), efficient.reanalyzing.pessimism);
    try expectEqual(TdmpcAgent.discountFor(300), efficient.discount);
    // BMPC's preset beneath it: one head, three decisions ahead, no pessimism.
    const bmpc_learner: TdmpcLearner = .{ .preset = .bmpc };
    const bmpc: TdmpcAgent.Config = bmpc_learner.agentConfig();
    try expectEqual(@as(usize, 1), bmpc.dynamics_heads);
    try expectEqual(@as(usize, 3), bmpc.acting.horizon);
    try expectEqual(@as(f32, 0), bmpc.reanalyzing.pessimism);
    // Every setting a run names replaces the preset's, and nothing else moves.
    const changed: TdmpcLearner = .{
        .latent_width = 32,
        .hidden_width = 48,
        .dynamics_heads = 2,
        .acting_horizon = 4,
        .reanalyze_horizon = 2,
        .pessimism = 2.5,
        .learning_rate = 1e-3,
        .windows = 64,
    };
    const overridden: TdmpcAgent.Config = changed.agentConfig();
    try expectEqual(@as(usize, 32), overridden.latent_width);
    try expectEqual(@as(usize, 48), overridden.hidden_width);
    try expectEqual(@as(usize, 2), overridden.dynamics_heads);
    try expectEqual(@as(usize, 4), overridden.acting.horizon);
    try expectEqual(@as(usize, 2), overridden.reanalyzing.horizon);
    try expectEqual(@as(f32, 2.5), overridden.reanalyzing.pessimism);
    try expectEqual(@as(f32, 1e-3), overridden.learning_rate);
    try expectEqual(@as(usize, 64), overridden.windows);
    try expectEqual(efficient.acting.candidates, overridden.acting.candidates);
    try expectEqual(efficient.encoder_hidden_width, overridden.encoder_hidden_width);
    // BMPC's schedule for eight characters: five episodes of seeding (1500 decisions), a burst of 1500 x 8 updates,
    // then eight updates after every decision.
    const schedule: TdmpcAgent.Schedule = defaults.schedule();
    try expectEqual(@as(usize, 1500), schedule.seed_frames);
    try expectEqual(@as(usize, 12_000), schedule.burst_updates);
    try expectEqual(@as(usize, 8), schedule.updates_per_frame);
}

test "GenoRun: a PPO run as the trainer's PpoRun keeps every value; another learner's run has none" {
    const ppo_run: GenoRun = .{
        .task = .{ .motion = .getup },
        .learner = .{ .ppo = .{ .envs = 32, .gamma = 0.98, .beta = 0.3, .decimation = 3 } },
        .controls = .{
            .save_minutes = 4,
            .judge = .{ .at_iterations = &.{50}, .every_iterations = 70 },
            .stop_after_updates = 900,
            .dense_products = .f32_blocks,
        },
    };
    const as_ppo_run: PpoRun = ppo_run.toPpoRun().?;
    try expectEqual(GenoMotion.getup, as_ppo_run.motion);
    try expectEqual(DenseProducts.f32_blocks, as_ppo_run.dense_products);
    try expectEqual(@as(u32, 32), as_ppo_run.recipe.envs);
    try expectEqual(@as(f32, 0.98), as_ppo_run.recipe.gamma);
    try expectEqual(@as(f32, 0.3), as_ppo_run.recipe.beta);
    try expectEqual(@as(u32, 3), as_ppo_run.recipe.decimation);
    try expectEqual(@as(f32, 4), as_ppo_run.save_minutes);
    try expectEqual(@as(u64, 70), as_ppo_run.judge.every_iterations);
    try expectEqualSlices(u64, &.{50}, as_ppo_run.judge.at_iterations);
    try expectEqual(@as(u64, 900), as_ppo_run.stop_after_batches);
    const supertrack_run: GenoRun = .{ .learner = .{ .supertrack = .{} } };
    try expectEqual(@as(?PpoRun, null), supertrack_run.toPpoRun());
}

test "GenoRun: each learner's run reads back as itself" {
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    const runs = [_]GenoRun{
        .{
            .learner = .{ .ppo = .{ .envs = 32, .learning_rate = 1e-4 } },
            .controls = .{ .judge = .{ .at_iterations = &.{ 7, 30 }, .every_iterations = 3 } },
        },
        .{ .learner = .{ .supertrack = .{ .collect = 32, .w_smooth = 0.5 } } },
        .{ .learner = .{ .efficient_tdmpc = .{ .preset = .bmpc } } },
        .{ .learner = .{ .efficient_tdmpc = .{ .dynamics_heads = 8, .pessimism = 5, .beta = 0.25 } } },
    };
    // SuperTrack's learner gives the GPU learner its options: the two it changes, and the foundation's values for the
    // rest.
    const supertrack_options: resident.Options = runs[1].learner.supertrack.options();
    try expectEqual(@as(u32, 32), supertrack_options.collect);
    try expectEqual(@as(f32, 0.5), supertrack_options.w_smooth);
    try expectEqual(@as(u32, 1024), supertrack_options.rows);
    try expect(supertrack_options.policy_objective == .super_mimic_reward);
    for (runs) |run| {
        var text: Io.Writer.Allocating = .init(arena);
        try run.write(&text.writer);
        const source: [:0]const u8 = try arena.dupeSentinel(u8, text.written(), 0);
        var failure: GenoRun.ParseFailure = .{ .description = "" };
        const read_back: GenoRun = try .parse(testing_allocator, arena, source, &failure);
        try expectEqualDeep(run, read_back);
    }
}

test "PpoRun: an empty file is the page's own training, and the recipe's options are Geno's" {
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    var failure: PpoRun.ParseFailure = .{ .description = "" };
    const run: PpoRun = try .parse(testing_allocator, arena_state.allocator(), ".{}", &failure);
    try expectEqual(GenoMotion.dance, run.motion);
    try expectEqual(@as(u32, 8), run.recipe.envs);
    try expectEqual(student_scale, run.recipe.action_scale);
    const options: ppo_track.Options = run.recipe.options(run.motion);
    try expectEqual(student_scale, options.action_scale);
    try expectEqual(@as(u32, 3), options.tag);
    try expect(options.normalize);
    try expectEqual(tracking_task.floor_friction, options.task.floor_friction);
    try expectEqual(tracking_task.rest_on_floor, options.task.rest_on_floor);
}

test "PpoRun: a file names only what it changes; an unknown field is refused by name" {
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    var failure: PpoRun.ParseFailure = .{ .description = "" };
    const partial_source: [:0]const u8 =
        \\.{
        \\    .motion = .getup,
        \\    .recipe = .{ .envs = 64, .learning_rate = 2e-4 },
        \\    .stop_after_hours = 10,
        \\}
    ;
    const partial: PpoRun = try .parse(testing_allocator, arena, partial_source, &failure);
    try expectEqual(GenoMotion.getup, partial.motion);
    try expectEqual(@as(u32, 64), partial.recipe.envs);
    try expectEqual(@as(f32, 2e-4), partial.recipe.learning_rate);
    try expectEqual(@as(u32, 64), partial.recipe.horizon);
    try expectEqual(@as(f32, 10), partial.stop_after_hours);

    const misspelt_source: [:0]const u8 = ".{ .recipe = .{ .envz = 64 } }";
    try expectError(error.ParseZon, PpoRun.parse(testing_allocator, arena, misspelt_source, &failure));
    try expect(indexOf(u8, failure.description, "envz") != null);
}

test "PpoRun: the defaults can be trained; a value out of its range is named" {
    const defaults: PpoRun = .{};
    try expect(defaults.problem() == null);
    var no_characters: PpoRun = .{};
    no_characters.recipe.envs = 0;
    try expect(startsWith(u8, no_characters.problem().?, "recipe.envs"));
    var minibatch_larger_than_batch: PpoRun = .{};
    minibatch_larger_than_batch.recipe.envs = 2;
    minibatch_larger_than_batch.recipe.horizon = 8;
    try expect(startsWith(u8, minibatch_larger_than_batch.problem().?, "recipe.minibatch"));
    var unfiltered: PpoRun = .{};
    unfiltered.recipe.beta = 0;
    try expect(startsWith(u8, unfiltered.problem().?, "recipe.beta"));
    var never_saves: PpoRun = .{};
    never_saves.save_minutes = nan(f32);
    try expect(startsWith(u8, never_saves.problem().?, "save_minutes"));
}

test "PpoRun: what `write` writes reads back as the same run" {
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    var run: PpoRun = .{ .motion = .getup, .save_minutes = 5, .stop_after_batches = 20_000 };
    run.recipe.hidden = 96;
    run.recipe.clip_end = .bootstrap;
    var text: Io.Writer.Allocating = .init(arena);
    try run.write(&text.writer);
    const written: [:0]const u8 = try arena.dupeSentinel(u8, text.written(), 0);
    var failure: PpoRun.ParseFailure = .{ .description = "" };
    const read_back: PpoRun = try .parse(testing_allocator, arena, written, &failure);
    // Deep: the judge's rows are a slice, read back into the parser's own memory.
    try expectEqualDeep(run, read_back);
}

/// The files of a training run's folder, each by its name there: `tools/geno_trainer.zig` writes them, the training
/// lab (`examples/geno_lab`) reads them - one definition for both.
pub const RunFile = enum {
    /// The run's parameters, `PpoRun` as ZON.
    parameters,
    /// The newest weights (`ppo_track.Trainer.exportWeights`), rewritten whole every few minutes.
    weights,
    /// One line per batch (`RunLog`).
    log,
    /// Where the run is, ZON.
    status,
    /// Present when someone wants the run to stop: the trainer saves everything and exits.
    stop,
    /// One line per judgement of the newest policy, after the servo's (`JudgeLog`).
    judgements,
    /// One line per band of every recovery probe of the newest policy, after the servo's (`RecoveryLog`).
    recoveries,
    /// THE STUDENT FLOW JUDGED ALONE (`robot_latent_kit.FlowSettings.student`): one line per judgement, on the same
    /// clips, starts and iterations as the policy's in `judgements` (`JudgeLog`) - the servo's lines are the policy's
    /// file's alone.
    student_judgements,
    /// One line per band of every recovery probe of the student flow judged alone, as `recoveries` holds the policy's
    /// (`RecoveryLog`).
    student_recoveries,
    /// THE STUDENT FLOW JUDGED ALONE IN ONE EULER STEP: the lines of `student_judgements` - the same clips, starts and
    /// iterations - with the student's flow sampled in one step rather than its own (`JudgeLog`). A flow taught clean
    /// labels learns paths that are nearly straight, and one step of a straight path is exact: the two files alike,
    /// one step is all it needs. Empty where the student's own steps are one.
    student_one_step_judgements,
    /// One line per start of every returns' probe of the newest policy, after the servo's (`ReturnLog`).
    returns,
    /// A SuperTrack run's whole learner (`robot_track_resident.Resident.exportState`), rewritten whole with the policy.
    supertrack_state,
    /// Where each round's time went, one line per round (`RoundTimeLog`).
    times,
    /// Each kernel's time on the device since the run's start, for a run that times every dispatch (`KernelTimeLog`).
    kernel_times,
    /// What the run's trainer said, start after start: kept by the night's queue (`geno_trainer --queue`), which
    /// starts the trainer and passes on its output, each start under a line with its date and time.
    console,
    /// The kinematic flow's phase, one line per few hundred updates (`FlowLog`): a run whose reference is a flow's.
    flow_log,
    /// The flow's autoencoder, trained before it, one line per few hundred updates (`FlowLog`).
    autoencoder_log,
    /// The flow's rollouts measured beside the takes it learned, once they are made (`FlowMeasuresLog`).
    flow_measures,
    /// The flow's quality curve as it trains (`FlowCurveLog`).
    flow_curve,
    /// How well the flow's latent rebuilds the takes (`LatentFitLog`).
    latent_fit,
    /// The rollouts shown every way the display can (`FlowDisplayLog`).
    flow_display,
    /// The rollouts' branches among the clips (`FlowBranchesLog`).
    flow_branches,
    /// The raw rollouts, every frame the flow sampled (`FlowRollouts`).
    flow_rollouts,
    /// The rollouts' branch graph (`FlowTransitionsLog`).
    flow_transitions,
    /// The rollouts copied onto Geno, audited beside the minute's own clips (`FlowClipsLog`).
    flow_clips,
    /// The flow's get-ups from lying poses (`FlowReference.getup_probe`): a line a rollout begun at a lying frame -
    /// whether its head rose, how soon, how high - and a line for all of them (`FlowGetUpsLog`).
    flow_getups,
    /// The flow's get-ups from simulated falls: the same lines, each rollout begun at a limp fall's last frame
    /// (`FlowGetUpsLog`).
    flow_fall_getups,
    /// The flow's get-ups from the same lying frames as `flow_getups`, each prepared at its window's edge as a live
    /// body's is, with the same noise: the same lines (`FlowGetUpsLog`).
    flow_edge_getups,
    /// THE SAME THREE SETS ASKED TO RISE (`character_flow.RiseGoal`): the same starts under the same noise, each
    /// rollout counting down from its bar's rise - the cap where its bar never rose - its line carrying the seconds
    /// asked (`FlowGetUpsLog`, `askedGetUps`). The two files of a set differ by the goal alone.
    flow_getups_asked,
    flow_fall_getups_asked,
    flow_edge_getups_asked,
    /// THE KINEMATIC FLOW's NETWORKS as a file (`kit_mlp.NetworkFile`): the autoencoder's weights and the flow's,
    /// written when the flow's phase has trained them - what another run's flow starts from
    /// (`FlowReference.start_from`) - and while it trains, every `FlowReference.checkpoint_minutes`, beside
    /// `flow_resume`.
    flow_networks,
    /// THE FLOW's CHECKPOINT RECORD (`FlowResume`): the phase's minutes when its networks were last written while the
    /// flow trained - what a start after one ended mid-training resumes from.
    flow_resume,
    /// THE TRACKER's NETWORKS as a file (`kit_mlp.NetworkFile`, `robot_track_resident.Resident.exportTracker`): the
    /// world model, the policy, their slow averages and the normaliser, rewritten whole with the policy - what
    /// another run's tracker starts from.
    tracker_networks,
    /// THE CHOSEN GET-UPS, A FOLDER (`LiveGetUps.most_chosen`): the live get-ups whose character rose on them,
    /// numbered as they rose, each two captures on the takes' skeleton - the get-up the tracker was given
    /// (`chosenGetUpName`) and the body's own rise (`chosenRiseName`).
    chosen_getups,
    /// THE FLOW KEPT FOR GET-UPS AT RUNTIME (`KeptFlow.encodeFile`, `KeptFlowFile`): what sampling a get-up needs
    /// beside the flow's networks - the skeletons, the poses' and the space's statistics, the lies a rise is asked
    /// by, the audit's bars - written wherever a run keeps its flow beside its tracker (`LiveGetUps`), and by
    /// `geno_trainer --keep-flow`: what the lab samples get-ups from.
    kept_flow,
    /// THE KEPT FLOW's BIND CAPTURE (`KeptFlow.encodeBind`): the takes' first frame on their own skeleton, through
    /// which a body's pose is read (`robot_geno.flowPoseOfRagdoll`).
    kept_flow_bind,

    /// The largest run file a reader takes in: a log of a few weeks of batches, weights many times over.
    pub const most_bytes: usize = 64 << 20;
    /// The largest file of networks a reader takes in (`flow_networks`, `tracker_networks`): the reference's flow
    /// and its autoencoder are 63 MB of weights.
    pub const most_network_bytes: usize = 256 << 20;

    /// The file's name in the folder.
    pub fn fileName(file: RunFile) []const u8 {
        return switch (file) {
            .parameters => "run.zon",
            .weights => "weights",
            .log => "log.csv",
            .status => "status.zon",
            .stop => "stop",
            .judgements => "judge.csv",
            .recoveries => "recovery.csv",
            .student_judgements => "student_judge.csv",
            .student_recoveries => "student_recovery.csv",
            .student_one_step_judgements => "student_one_step_judge.csv",
            .returns => "returns.csv",
            .supertrack_state => "supertrack_state",
            .times => "time.csv",
            .kernel_times => "kernel_times.csv",
            .console => "console.txt",
            .flow_log => "flow_log.csv",
            .autoencoder_log => "autoencoder_log.csv",
            .flow_measures => "flow_measures.csv",
            .flow_curve => "flow_curve.csv",
            .latent_fit => "latent_fit.csv",
            .flow_display => "flow_display.csv",
            .flow_branches => "flow_branches.csv",
            .flow_rollouts => "flow_rollouts.bin",
            .flow_transitions => "flow_transitions.csv",
            .flow_clips => "flow_clips.csv",
            .flow_getups => "flow_getups.csv",
            .flow_fall_getups => "flow_fall_getups.csv",
            .flow_edge_getups => "flow_edge_getups.csv",
            .flow_getups_asked => "flow_getups_asked.csv",
            .flow_fall_getups_asked => "flow_fall_getups_asked.csv",
            .flow_edge_getups_asked => "flow_edge_getups_asked.csv",
            .flow_networks => "flow.znet",
            .flow_resume => "flow_resume.zon",
            .tracker_networks => "tracker.znet",
            .chosen_getups => "chosen_getups",
            .kept_flow => "flow_kept.zon",
            .kept_flow_bind => "flow_bind.bvh",
        };
    }

    /// Whether the file is a TABLE OF DIGITS two runs can share (`DigitsComparison`): every table of numbers a run
    /// writes - its log, the judge's, the probes', the kinematic flow's - but the two that are times throughout, the
    /// round's (`times`) and the kernels' (`kernel_times`). A new file has to be placed here: the switch names each.
    pub fn isDigitsTable(file: RunFile) bool {
        return switch (file) {
            .log,
            .judgements,
            .recoveries,
            .student_judgements,
            .student_recoveries,
            .student_one_step_judgements,
            .returns,
            .flow_log,
            .autoencoder_log,
            .flow_measures,
            .flow_curve,
            .latent_fit,
            .flow_display,
            .flow_branches,
            .flow_transitions,
            .flow_clips,
            .flow_getups,
            .flow_fall_getups,
            .flow_edge_getups,
            .flow_getups_asked,
            .flow_fall_getups_asked,
            .flow_edge_getups_asked,
            => true,
            .parameters,
            .weights,
            .status,
            .stop,
            .supertrack_state,
            .times,
            .kernel_times,
            .console,
            .flow_rollouts,
            .flow_networks,
            .flow_resume,
            .tracker_networks,
            .chosen_getups,
            .kept_flow,
            .kept_flow_bind,
            => false,
        };
    }

    /// The file a set of get-up probes asked to rise is written into, beside its free set's: `flow_getups`'s asked
    /// twin is `flow_getups_asked`, and so on; an asked set's is itself. Any other file has no asked twin.
    pub fn askedGetUps(file: RunFile) RunFile {
        return switch (file) {
            .flow_getups, .flow_getups_asked => .flow_getups_asked,
            .flow_fall_getups, .flow_fall_getups_asked => .flow_fall_getups_asked,
            .flow_edge_getups, .flow_edge_getups_asked => .flow_edge_getups_asked,
            else => unreachable,
        };
    }

    /// What every rollout of a run's kinematic flow is named from: `flow_rollout_<index>` with two digits, then the
    /// file's extension - `.zclip` for the rollout copied onto Geno (the clip the tracker trains on, read back by a
    /// resumed run), `.bvh` for its capture, to open in any viewer, `.svg` for its picture, to open in a browser.
    pub const flow_rollout_prefix: []const u8 = "flow_rollout_";
    /// What every get-up a run's flow bakes as a way is named from (`FlowReference.getup_ways`): `flow_getup_<index>`,
    /// as a rollout's.
    pub const flow_getup_prefix: []const u8 = "flow_getup_";

    /// The name of chosen get-up `index`'s capture in the run's folder of them (`chosen_getups`), built into
    /// `buffer`: `chosen_getup_<index>.bvh`, five digits.
    pub fn chosenGetUpName(index: usize, buffer: *NameBuffer) []const u8 {
        // Cannot fail: an index of a few digits more than five at the most, and a short name.
        return bufPrint(buffer, "chosen_getup_{d:0>5}.bvh", .{index}) catch
            panicf(@src(), "a chosen get-up's name too long", .{});
    }

    /// The name of the body's own rise on chosen get-up `index` - the capture beside `chosenGetUpName`'s - built into
    /// `buffer`: `chosen_rise_<index>.bvh`, five digits.
    pub fn chosenRiseName(index: usize, buffer: *NameBuffer) []const u8 {
        // Cannot fail: an index of a few digits more than five at the most, and a short name.
        return bufPrint(buffer, "chosen_rise_{d:0>5}.bvh", .{index}) catch
            panicf(@src(), "a chosen rise's name too long", .{});
    }

    /// The name of the noise chosen get-up `index` was sampled under (`ChosenNoise`) - a file beside its pair, read by
    /// a refit paired (`ChosenTakes.paired`) - built into `buffer`: `chosen_noise_<index>.znet`, five digits. Not a
    /// take: `chosenOfName` knows it as no chosen file.
    pub fn chosenNoiseName(index: usize, buffer: *NameBuffer) []const u8 {
        // Cannot fail: an index of a few digits more than five at the most, and a short name.
        return bufPrint(buffer, "chosen_noise_{d:0>5}.znet", .{index}) catch
            panicf(@src(), "a chosen noise's name too long", .{});
    }

    /// A FILE OF A FOLDER OF CHOSEN GET-UPS, by its name (`chosenOfName`): the get-up's place among the chosen, and
    /// which take of the pair it is.
    pub const ChosenFile = struct {
        index: u32,
        is_rise: bool,

        /// Whether this file comes before `other` in the order the chosen were kept: by their places, and of one
        /// get-up the take given before the body's rise.
        pub fn isBefore(file: ChosenFile, other: ChosenFile) bool {
            if (file.index != other.index) {
                return file.index < other.index;
            }
            return !file.is_rise and other.is_rise;
        }
    };

    /// WHICH CHOSEN FILE `name` IS - `chosen_getup_<index>.bvh` (`chosenGetUpName`) or `chosen_rise_<index>.bvh`
    /// (`chosenRiseName`), its index in decimal digits - or null for any other name.
    pub fn chosenOfName(name: []const u8) ?ChosenFile {
        const getup_prefix: []const u8 = "chosen_getup_";
        const rise_prefix: []const u8 = "chosen_rise_";
        const extension: []const u8 = ".bvh";
        const is_rise: bool = startsWith(u8, name, rise_prefix);
        const is_getup: bool = startsWith(u8, name, getup_prefix);
        if (!is_rise and !is_getup) {
            return null;
        }
        if (!endsWith(u8, name, extension)) {
            return null;
        }
        const prefix_length: usize = if (is_rise) rise_prefix.len else getup_prefix.len;
        if (name.len <= prefix_length + extension.len) {
            return null;
        }
        const digits: []const u8 = name[prefix_length .. name.len - extension.len];
        const index: u32 = parseInt(u32, digits, 10) catch return null;
        const file: ChosenFile = .{ .index = index, .is_rise = is_rise };
        return file;
    }

    /// The name of baked get-up `index`'s file with `extension` (".zclip", ".bvh"), built into `buffer`.
    pub fn flowGetUpName(
        index: usize,
        comptime extension: []const u8,
        buffer: *NameBuffer,
    ) []const u8 {
        // Cannot fail: a get-up's index is two digits or a few more, its extension short.
        const name_format: []const u8 = flow_getup_prefix ++ "{d:0>2}" ++ extension;
        return bufPrint(buffer, name_format, .{index}) catch panicf(@src(), "a get-up's name too long", .{});
    }

    /// The name of rollout `index`'s file with `extension` (".zclip", ".bvh"), built into `buffer` (`NameBuffer`).
    pub fn flowRolloutName(
        index: usize,
        comptime extension: []const u8,
        buffer: *NameBuffer,
    ) []const u8 {
        // Cannot fail: a rollout's index is two digits or a few more, its extension short.
        const name_format: []const u8 = flow_rollout_prefix ++ "{d:0>2}" ++ extension;
        return bufPrint(buffer, name_format, .{index}) catch panicf(@src(), "a rollout's name too long", .{});
    }

    /// The newest policy (`GenoPolicy`, as `PolicyFile` writes it), rewritten whole with the weights.
    pub const policy_name: []const u8 = "policy";

    /// THE DRY RUN's FOLDER inside the run's (`GenoRun.dryRun`, `geno_trainer --dry-run`): made afresh at each dry
    /// run, so that the run's own files are never touched by one.
    pub const dry_run_folder: []const u8 = "dry_run";

    /// What a dry run's trainer said, as the night's queue keeps it, in the run's folder beside the dry run's own.
    pub const dry_run_console: []const u8 = "dry_run_console.txt";

    /// What every policy checkpoint's name starts with.
    pub const policy_checkpoint_prefix: []const u8 = "policy_i";

    /// A policy checkpoint's name: the policy at `iteration` - a PPO run's batch, a SuperTrack run's round of training
    /// (`GenoControls.checkpoint_every_iterations`) - `policy_i<iteration>` with seven digits, so that a folder listed
    /// by name lists them in training order. By iteration, as the run keeps them: the published tables' unit, the same
    /// on every machine, and one name for each.
    pub fn policyCheckpointName(iteration: u64, buffer: *NameBuffer) []const u8 {
        // Cannot fail: the buffer holds the prefix and the digits of any u64 (`name_capacity`).
        const name_format: []const u8 = policy_checkpoint_prefix ++ "{d:0>7}";
        return bufPrint(buffer, name_format, .{iteration}) catch
            panicf(@src(), "a policy checkpoint name too long", .{});
    }

    /// What every SuperTrack state checkpoint's name starts with.
    pub const state_checkpoint_prefix: []const u8 = "supertrack_state_i";

    /// A SuperTrack state checkpoint's name: the learner's whole state at `iteration`, `supertrack_state_i<iteration>`
    /// with seven digits, as `policyCheckpointName` names a policy's - what a run goes back to when the policy files
    /// cannot hold its policy (a flow's) or the newest state is not the one wanted.
    pub fn stateCheckpointName(iteration: u64, buffer: *NameBuffer) []const u8 {
        const name_format: []const u8 = state_checkpoint_prefix ++ "{d:0>7}";
        return bufPrint(buffer, name_format, .{iteration}) catch
            panicf(@src(), "a state checkpoint name too long", .{});
    }

    /// The iteration a policy checkpoint's name says (`policyCheckpointName` the other way); null for any other name.
    pub fn policyCheckpointIteration(name: []const u8) ?u64 {
        if (!startsWith(u8, name, policy_checkpoint_prefix)) {
            return null;
        }
        const digits: []const u8 = name[policy_checkpoint_prefix.len..];
        return parseInt(u64, digits, 10) catch null;
    }

    /// What every checkpoint's name starts with.
    pub const checkpoint_prefix: []const u8 = "weights_b";

    /// The longest name a checkpoint can have: the longest prefix and the twenty digits of the largest u64.
    pub const name_capacity: usize =
        @as(usize, @max(checkpoint_prefix.len, policy_checkpoint_prefix.len, state_checkpoint_prefix.len)) + 20;

    /// A buffer for a checkpoint's name, as long as the longest: a name built into one cannot be cut short, and a
    /// function that asks for one cannot be given a shorter buffer.
    pub const NameBuffer = [name_capacity]u8;

    /// A checkpoint's name in the folder: the weights after batch `batch`, `weights_b<batch>` with seven digits, so
    /// that a folder listed by name lists its checkpoints in training order. Built into `buffer` (`NameBuffer`).
    pub fn checkpointName(batch: u64, buffer: *NameBuffer) []const u8 {
        // Cannot fail: the buffer holds the prefix and the digits of any u64 (`name_capacity`).
        const name_format: []const u8 = checkpoint_prefix ++ "{d:0>7}";
        return bufPrint(buffer, name_format, .{batch}) catch panicf(@src(), "a checkpoint's name too long", .{});
    }

    /// The batch a checkpoint's name says (`checkpointName` the other way); null for any other name.
    pub fn checkpointBatch(name: []const u8) ?u64 {
        if (!startsWith(u8, name, checkpoint_prefix)) {
            return null;
        }
        const digits: []const u8 = name[checkpoint_prefix.len..];
        return parseInt(u64, digits, 10) catch null;
    }
};

/// How the trainer (`tools/geno_trainer.zig`) ends, as its exit code tells whoever started it - a person's shell, or
/// the training lab.
pub const TrainerExit = enum(u8) {
    /// The run ended as asked: its `stop` file, or its limits.
    finished = 0,
    /// The run was refused before training: no folder named, an unreadable or out-of-range `run.zon`, weights that
    /// do not fit, a learner the build's kernel buffers cannot hold.
    refused = 1,
    /// The run failed: the GPU or the robot could not be set up, or a file could not be written.
    failed = 2,
    /// The run was refused at its start because the device's kernels differ from their CPU twin
    /// (`latent_kit.checkKernelsAgainstTwin`): nothing trained. The same run started with `--skip-kernel-check`
    /// trains, its numbers in the doubt the check names. Not 3: a program that aborts ends with 3 on Windows.
    kernels_differ = 4,
    /// Two runs compared (`--compare`, `DigitsComparison`) whose tables of numbers are apart: the first number apart in
    /// each is on the console.
    digits_apart = 5,

    pub fn code(exit: TrainerExit) u8 {
        return @backingInt(exit);
    }

    /// The exit an exit code means, or null for a code the trainer never gives - a program ended from outside.
    pub fn fromCode(exit_code: u32) ?TrainerExit {
        return fromInt(TrainerExit, exit_code);
    }
};

/// Where a run is, as its `status.zon` says.
pub const RunState = enum {
    /// The servo alone is being measured, before any training.
    measuring_servo,
    training,
    /// Its `stop` file appeared.
    stopped,
    /// It reached the hours or the batches its `run.zon` allows.
    finished,
    /// A weight or a device number stopped being finite (`RunStatus.nonfinite` names which): the run stopped before
    /// saving it, its last saved state and checkpoints from before kept.
    failed_nonfinite,
    /// A tripwire against a run that learns nothing fired after its first rounds (`Tripwire`; `RunStatus.tripwire`
    /// names it): the run stopped, its state saved as it stood.
    failed_tripwire,
};

/// WHAT ONE START OF A RUN CAME TO, as the night's queue (`geno_trainer --queue`) reads it from the trainer's exit and
/// the state the run's status says after it (`startVerdict`). The queue's next step follows from it: the next run, the
/// same run again, or the queue's end.
pub const StartVerdict = enum {
    /// Exit 0, the status `finished`: the run reached its limits. The next run.
    finished,
    /// Exit 0, the status `stopped`: its `stop` file - the queue's at its deadline, or a person's. The queue's end
    /// in the first case, the next run in the second.
    stopped,
    /// Exit 1: refused before training, its reason in its console. The next run.
    refused,
    /// Exit 4 (`TrainerExit.kernels_differ`): the device's kernels differ from their CPU twin. The same run again
    /// at once, without the check, the refusal kept in its console - once.
    kernels_differ,
    /// Exit 2, the status naming the run's own failure - a number no longer finite, a tripwire. Started again it
    /// would fail again from the state it saved: the next run.
    failed_itself,
    /// Any other end - exit 2 with the status still training (the device lost, a file that could not be written),
    /// a crash, a signal, a trainer ended by the queue for its silence: the machine's fault rather than the run's.
    /// The same run again after a wait, a few times at most.
    failed_machine,
};

/// THE VERDICT ON A START (`StartVerdict`): from the trainer's exit code - null when it ended without one, by a
/// signal or by the queue - and the state its run's status says after, null when it has none to read. An exit the
/// trainer never gives is the machine's fault, as is a failure whose status does not name the run's own.
pub fn startVerdict(exit_code: ?u8, state_after: ?RunState) StartVerdict {
    const code: u8 = exit_code orelse return .failed_machine;
    const exit: TrainerExit = TrainerExit.fromCode(code) orelse return .failed_machine;
    return switch (exit) {
        .finished => if (state_after == .stopped) .stopped else .finished,
        .refused => .refused,
        .kernels_differ => .kernels_differ,
        .failed => if (state_after == .failed_nonfinite or state_after == .failed_tripwire)
            .failed_itself
        else
            .failed_machine,
        // Only a comparison of two runs ends so, never a run: from a run's trainer, an exit it never gives.
        .digits_apart => .failed_machine,
    };
}

/// What a run's `status.zon` holds: enough for a person, or a program watching the run, to know where it is without
/// reading the log. Times to failure in seconds; null when nothing has failed yet. Written by the trainer, read by the
/// training lab.
/// One clip's line in a run's status (`RunStatus.clips`): its label, and its characters' recent time to failure -
/// null while nothing on it failed in the recent rounds.
pub const ClipStatus = struct {
    clip: []const u8,
    recent_seconds_to_failure: ?f32,
};

pub const RunStatus = struct {
    state: RunState,
    batches: u64,
    steps: u64,
    training_minutes: f32,
    servo_seconds_to_failure: ?f32,
    recent_seconds_to_failure: ?f32,
    assist: f32,
    /// Each clip's own recent time to failure, when the run trains several - a run on the dance and the get-up must
    /// not let the one's numbers hide the other's. Empty for a run of one clip, whose `recent_seconds_to_failure` is
    /// its clip's.
    clips: []const ClipStatus = &.{},
    /// A SuperTrack run's newest numbers a person checks first (0 for a PPO run): the world model's loss, the critic's
    /// error, the policy's gradient length before clipping (`latent_kit.DeviceStats`), and the run's totals of updates
    /// skipped for want of windows and of actions replaced for not being finite - both 0 in a healthy run.
    /// What stopped being finite, in a run that failed so (`RunState.failed_nonfinite`); empty otherwise.
    nonfinite: []const u8 = "",
    /// The tripwire that stopped a run learning nothing (`RunState.failed_tripwire`, `TripwireFired.text`); empty
    /// otherwise.
    tripwire: []const u8 = "",
    /// THE COLLAPSE ALARM: the clip whose policy, once better than the servo, has been judged no better three times
    /// running (`JudgeLog.collapsedClip`); empty while none has. The run goes on - a person decides.
    collapse: []const u8 = "",
    world_model_loss: f32 = 0,
    critic_value_error: f32 = 0,
    policy_gradient_norm: f32 = 0,
    windows_refused: u64 = 0,
    nonfinite_actions: u64 = 0,
    /// A SuperTrack run's SUCCESS by SuperMimic's evaluation (`JudgeLog.superMimicSuccess`): the active training
    /// minutes - the clock less the judging and the checkpoints - and the round of the judgement that made the
    /// success's run of judgements long enough, each with every clip completed and the clips' mean normalised return
    /// at the bar; null until then.
    success_active_minutes: ?f32 = null,
    success_round: ?u64 = null,
    /// When the status was written, in seconds since the Unix epoch by the wall clock; 0 when unknown - a status
    /// written by an older trainer.
    written_at_seconds: i64 = 0,

    /// Whether the run's trainer has gone silent: the status says it trains, but was written longer ago than three
    /// of the run's save intervals (`save_minutes`) - a trainer that died, or a machine that slept, without a word.
    /// A status of unknown age is never judged.
    pub fn isSilent(status: RunStatus, now_seconds: i64, save_minutes: f32) bool {
        const is_training: bool = status.state == .training or status.state == .measuring_servo;
        const has_known_age: bool = status.written_at_seconds > 0;
        if (!is_training or !has_known_age) {
            return false;
        }
        const age_seconds: f32 = float(now_seconds - status.written_at_seconds);
        const allowed_seconds: f32 = 3.0 * 60.0 * save_minutes;
        return age_seconds > allowed_seconds;
    }

    /// A status from its file's text; null when the text is not one - the file of an older trainer, or another
    /// program's. Memory: two allocators, as the ZON parser takes them - `gpa` its working memory, freed before it
    /// returns; `arena` anything the status itself points to, which lives as long as the caller's arena.
    pub fn parse(gpa: Allocator, arena: Allocator, source: [:0]const u8) ?RunStatus {
        // Filled by the parser when it fails; a status that cannot be read is only not shown.
        var diagnostics: std.zon.parse.Diagnostics = undefined;
        const options: std.zon.parse.Options = .{
            .gpa = gpa,
            .arena = arena,
            .source = source,
            .diagnostics = &diagnostics,
        };
        return std.zon.parse.fromSlice(RunStatus, options) catch null;
    }
};

// ------------------------------------------------------------------------------------------------------------------
// THE TRIPWIRES: a run that learns nothing, stopped after its first rounds
// ------------------------------------------------------------------------------------------------------------------

/// THE TRIPWIRES AGAINST A RUN THAT LEARNS NOTHING. "Does not explode" is passed by a learner that does nothing - a
/// teacher whose plans are never acted on, a gradient that never arrives, a rate or a scale of zero - and such a run
/// goes on all night without a sign. So after a run's first rounds the trainer reads, once, what learning leaves
/// behind (`TripwireReading`), and the first miss (`firstTripwire`) ends the run, its tripwire named in `status.zon`
/// (`RunState.failed_tripwire`, `RunStatus.tripwire`) - in the order a learner is fed:
///
///     replay_still         the replay's write head where it was: the learner trains on what it always had
///     labels_absent        planners asked for, and not one record labelled with a planner's action
///     lookaheads_absent    planners asked for, and not one lookahead recorded for the world model
///     weights_unmoved      a network updated since the first reading, its weights as they were - none moved by
///                          more than `TripwireBars.weight_change_floor`
///     gradient_vanished    a network updated since the first reading, its latest gradient of length zero, where it
///                          is measured
///     offsets_dead         the servo's offsets from the policy none past `TripwireBars.dead_offset`: the policy's
///                          choice never reaches a joint
///     offsets_saturated    the typical offset past `TripwireBars.saturated_offset`: every target pinned against
///                          its joint's limit
pub const Tripwire = enum {
    replay_still,
    labels_absent,
    lookaheads_absent,
    weights_unmoved,
    gradient_vanished,
    offsets_dead,
    offsets_saturated,
};

/// The bars the tripwires read against (`firstTripwire`), and when they are read.
pub const TripwireBars = struct {
    /// The rounds from the first reading to the judgement: enough for every network a run trains to have had its
    /// updates - the policy its first labels, the critic its first batches of the characters' own.
    judged_after_rounds: u64 = 6,
    /// The least change of a network's most-moved weight that counts as motion: far below what Adam's steps at any
    /// real rate leave over a few updates (the reference's 2e-4, its cosine's floor 6e-6), far above what a rate of
    /// almost nothing does - a step of 1e-30 on a weight of order 0.1 is lost in its float entirely.
    weight_change_floor: f32 = 1e-6,
    /// The largest offset, in radians, at or below which the policy's choice reaches no joint: a millionth of a
    /// radian moves nothing a body could show - a scale of almost nothing, or a choice of zeros.
    dead_offset: f32 = 1e-6,
    /// The typical (median) offset, in radians, past which the policy is saturated: a quarter turn, where a hinge's
    /// or a ball's target sits on its limit. A policy that tracks moves its joints by tenths of a radian.
    saturated_offset: f32 = 0.5 * pi,
};

/// One network between the tripwires' two readings: its name, whether it had updates due between them - a network not
/// yet trained is not judged: a flow before its first example, a policy waiting out the world model's updates alone,
/// whose gradient was never taken - the largest change of any of its weights, and its latest gradient's length, where
/// it is measured (a run that bounds it).
pub const NetworkMotion = struct {
    name: []const u8,
    updated: bool,
    largest_change: f32,
    gradient_norm: ?f32 = null,
};

/// The servo's offsets from the policy, in radians - each character's applied action times the action's scale, its
/// joints' offsets alone, not their stiffnesses - over every character: the largest magnitude, and the median one.
pub const OffsetMagnitudes = struct {
    largest: f32,
    median: f32,
};

/// The teacher's arrivals since the run's start: records labelled with a planner's action, kept, dropped or not yet
/// settled; and lookaheads recorded whole.
pub const TeacherArrivals = struct {
    labelled_records: u64,
    lookaheads: u64,
};

/// WHAT THE TRIPWIRES READ (`firstTripwire`), once, some rounds after a first reading - each part null where the run
/// has no such thing.
pub const TripwireReading = struct {
    replay_moved: bool,
    teacher: ?TeacherArrivals = null,
    networks: []const NetworkMotion = &.{},
    offsets: ?OffsetMagnitudes = null,
};

/// A tripwire that fired, and the network it names (`weights_unmoved`, `gradient_vanished`) - empty for the others.
pub const TripwireFired = struct {
    tripwire: Tripwire,
    network: []const u8 = "",

    /// The status's words for it: "weights_unmoved: the critic", or the tripwire's name alone. Memory: in `arena`.
    pub fn text(fired: TripwireFired, arena: Allocator) ![]const u8 {
        if (fired.network.len == 0) {
            return @tagName(fired.tripwire);
        }
        return allocPrint(arena, "{s}: {s}", .{ @tagName(fired.tripwire), fired.network });
    }
};

/// THE FIRST TRIPWIRE A READING FIRES (`Tripwire`), in the table's order, or null when every one holds. A number that
/// is not finite fails its bar: the comparisons are written so that NaN reads as a miss.
pub fn firstTripwire(reading: TripwireReading, bars: TripwireBars) ?TripwireFired {
    if (!reading.replay_moved) {
        return .{ .tripwire = .replay_still };
    }
    if (reading.teacher) |arrivals| {
        if (arrivals.labelled_records == 0) {
            return .{ .tripwire = .labels_absent };
        }
        if (arrivals.lookaheads == 0) {
            return .{ .tripwire = .lookaheads_absent };
        }
    }
    for (reading.networks) |network| {
        const moved: bool = network.largest_change > bars.weight_change_floor;
        if (network.updated and !moved) {
            return .{ .tripwire = .weights_unmoved, .network = network.name };
        }
    }
    // A gradient is judged where its network had updates due: one that moved had a gradient taken since the first
    // reading, and one not yet trained may hold none at all.
    for (reading.networks) |network| {
        if (!network.updated) {
            continue;
        }
        const norm: f32 = network.gradient_norm orelse continue;
        if (!(norm > 0)) {
            return .{ .tripwire = .gradient_vanished, .network = network.name };
        }
    }
    const offsets: OffsetMagnitudes = reading.offsets orelse return null;
    if (!(offsets.largest > bars.dead_offset)) {
        return .{ .tripwire = .offsets_dead };
    }
    if (!(offsets.median <= bars.saturated_offset)) {
        return .{ .tripwire = .offsets_saturated };
    }
    return null;
}

/// The largest change between two readings of the same weights - `before` and `after` of one length.
pub fn largestChange(before: []const f32, after: []const f32) f32 {
    assertf(before.len == after.len, @src(), "{d} weights before, {d} after", .{ before.len, after.len });
    var largest: f32 = 0;
    for (before, after) |weight_before, weight_after| {
        const change: f32 = @abs(weight_after - weight_before);
        // A change of NaN counts as none: the watchdog speaks for those.
        if (change > largest) {
            largest = change;
        }
    }
    return largest;
}

/// The offsets' magnitudes as the tripwires read them (`OffsetMagnitudes`): the largest, and the median - the middle
/// one, the upper of the two middle ones for an even count. `scratch`, as long as `offsets`, is overwritten with the
/// sorted magnitudes. No offsets read as none at all.
pub fn offsetMagnitudes(offsets: []const f32, scratch: []f32) OffsetMagnitudes {
    assertf(scratch.len == offsets.len, @src(), "{d} offsets, scratch for {d}", .{ offsets.len, scratch.len });
    if (offsets.len == 0) {
        return .{ .largest = 0, .median = 0 };
    }
    for (offsets, scratch) |offset, *magnitude| {
        magnitude.* = @abs(offset);
    }
    sortSlice(f32, scratch, {}, ascending(f32));
    const middle: usize = scratch.len / 2;
    return .{ .largest = scratch[scratch.len - 1], .median = scratch[middle] };
}

/// A training run's log: one CSV line per batch, of raw counts rather than conclusions, so that any measure - the
/// time to failure over any window, the reward's trend - can be worked out from it afterwards. Written by the
/// trainer and the training page, read by the lab's curves.
pub const RunLog = struct {
    /// How many recent batches a run's time to failure is estimated over - by the trainer's status, the training
    /// page and the lab's curves alike: about two minutes of character-time at eight characters, enough failures to
    /// tell 10 seconds from 20.
    pub const window_batches: usize = 8;

    /// The log's first line: its columns.
    pub const header: []const u8 =
        "batch,training_minutes,steps,steps_watched,failures,mean_reward,episodes,mean_episode_steps,assist\n";

    /// Appends the line of a finished batch: the batches trained, the minutes they took, and the batch's counts.
    pub fn appendLine(
        gpa: Allocator,
        log: *ArrayList(u8),
        batches: u64,
        training_minutes: f32,
        stats: ppo_track.Stats,
    ) !void {
        var line_buffer: [160]u8 = undefined;
        const line: []const u8 = try bufPrint(&line_buffer, "{d},{d:.2},{d},{d},{d},{d:.5},{d},{d:.1},{d:.3}\n", .{
            batches,
            training_minutes,
            stats.steps,
            stats.exposure,
            stats.failures,
            stats.mean_reward,
            stats.episodes,
            stats.mean_episode,
            stats.assist,
        });
        try log.appendSlice(gpa, line);
    }

    /// One batch's line, read back: the fields `appendLine` writes, in its order.
    pub const Line = struct {
        batch: u64,
        training_minutes: f32,
        steps: u64,
        steps_watched: u64,
        failures: u32,
        mean_reward: f32,
        episodes: u32,
        mean_episode_steps: f32,
        assist: f32,
    };

    /// A batch's line read back, without its newline - or null for the header, or for a line that is not one of the
    /// log's: a column missing, one too many, or one that is not a number.
    pub fn parseLine(text: []const u8) ?Line {
        var columns: std.mem.SplitIterator(u8, .scalar) = splitScalar(u8, text, ',');
        const line: Line = .{
            .batch = nextInteger(u64, &columns) orelse return null,
            .training_minutes = nextFloat(&columns) orelse return null,
            .steps = nextInteger(u64, &columns) orelse return null,
            .steps_watched = nextInteger(u64, &columns) orelse return null,
            .failures = nextInteger(u32, &columns) orelse return null,
            .mean_reward = nextFloat(&columns) orelse return null,
            .episodes = nextInteger(u32, &columns) orelse return null,
            .mean_episode_steps = nextFloat(&columns) orelse return null,
            .assist = nextFloat(&columns) orelse return null,
        };
        const has_extra_column: bool = columns.next() != null;
        return if (has_extra_column) null else line;
    }

    /// The next column as an integer of type `Integer`; null when there is none, or it is not one.
    fn nextInteger(comptime Integer: type, columns: *std.mem.SplitIterator(u8, .scalar)) ?Integer {
        const column: []const u8 = columns.next() orelse return null;
        return parseInt(Integer, column, 10) catch null;
    }

    /// The next column as a number; null when there is none, or it is not one.
    fn nextFloat(columns: *std.mem.SplitIterator(u8, .scalar)) ?f32 {
        const column: []const u8 = columns.next() orelse return null;
        return parseFloat(f32, column) catch null;
    }
};

/// A SuperTrack run's training log (`log.csv`, as PPO's is): one line per ROUND - `collect` simulation steps of every
/// character, then `world_updates` and `policy_updates` updates - in raw counts. Its own columns, since a round is not
/// a batch; the columns every learner's log shares, by name, are `training_minutes`, `steps_watched` and `failures`,
/// which is all the lab's curves need (time to failure: steps watched per failure, over a window of lines).
///
///     round              rounds trained so far, this one included
///     training_minutes   minutes of training at the end of the round, over every start of the run
///     steps_watched      physics steps lived by the characters this round, with exploration noise
///     failures           of those steps, the ones at which a character lost the reference
///     world_updates      the world model's updates so far
///     policy_updates     the policy's updates so far
pub const SuperTrackLog = struct {
    /// How many recent rounds a run's time to failure is estimated over - the status's and the lab's curves alike: at
    /// four characters of 16 steps each, 8,192 steps, a little over two minutes of character-time, as PPO's window
    /// of batches is (`RunLog.window_batches`).
    pub const window_rounds: usize = 128;

    /// ONE ROUND'S LINE, and the log's columns: every field a column named by the field, the device's numbers
    /// (`latent_kit.DeviceStats`) flattened into columns of their own names - the header and every line are generated
    /// from this struct, so a number added here reaches the log, and the lab reads the columns by name (`RunCurve`).
    /// Counts are the round's own (the learner's totals' differences), the device's numbers their newest values.
    pub const Line = struct {
        round: u64,
        training_minutes: f32,
        /// THE TIME OF DAY at the round's end: seconds since 1970-01-01 00:00 UTC by the computer's wall clock
        /// (`native_os.wallClockSeconds`). The training clock counts work alone; this one says when, so that a round
        /// can be matched with what the computer did then - a locked screen, an update, another program's work.
        unix_seconds: i64 = 0,
        /// THE ITERATION at the round's end: the learner's rounds of training so far, the warm-up's left out
        /// (`robot_track_resident.Resident.training_rounds`) - what the published tables' rows count, and the judge's
        /// schedule (`JudgeSchedule`). `round` less the warm-up's rounds.
        iteration: u64 = 0,
        steps_watched: u64,
        failures: u64,
        world_updates: u64,
        policy_updates: u64,
        /// THE ACTIVE TRAINING MINUTES (InstantMimic's measure): the training clock less the time spent judging,
        /// probing and checkpointing - what a run's time to success is counted in (`RunStatus.success_active_minutes`).
        active_minutes: f32 = 0,
        /// The round's returns to the reference after a loss (`robot_track.Fleet.Options.return_steps`), and their mean
        /// time from the loss, in seconds.
        returns: u64 = 0,
        return_mean_seconds: f32 = 0,
        /// THE RETURN LANE in the round (`robot.StartKind`): the episodes begun drifted and fallen, and the returns,
        /// among `returns`, made in such episodes.
        drifted_starts: u64 = 0,
        fallen_starts: u64 = 0,
        drifted_returns: u64 = 0,
        fallen_returns: u64 = 0,
        /// THE RULED HALF of the return lane in the round (`robot.ReturnGroup`): its drifted and fallen starts and
        /// their returns, among those above - the planned half's are the rest, less the student's lane's
        /// (`student_lane_fallen_starts` and the three beside it). Alike halves where no planners choose ways.
        ruled_drifted_starts: u64 = 0,
        ruled_fallen_starts: u64 = 0,
        ruled_drifted_returns: u64 = 0,
        ruled_fallen_returns: u64 = 0,
        /// THE RISES BY THEIR ORIGIN in the round (`robot_track.RiseOrigin`, `robot_track.RiseCounts`), on a device
        /// whose host gives ways: those begun from motion capture, from the flow's get-ups baked as ways, live, and
        /// from the kept rises made ways (`KeptRises`); of each origin's, those replaced by another rise before their
        /// character came back, and those it came back after - what each kind of rise brings back is its returns over
        /// its rises less its replaced.
        mocap_rises: u64 = 0,
        mocap_rises_replaced: u64 = 0,
        mocap_rise_returns: u64 = 0,
        flow_rises: u64 = 0,
        flow_rises_replaced: u64 = 0,
        flow_rise_returns: u64 = 0,
        live_rises: u64 = 0,
        live_rises_replaced: u64 = 0,
        live_rise_returns: u64 = 0,
        kept_rises: u64 = 0,
        kept_rises_replaced: u64 = 0,
        kept_rise_returns: u64 = 0,
        /// THE LIVE GET-UPS in the round (`LiveGetUps`): those sampled for a body, those that never rose, those the
        /// audit on Geno refused, and the still bodies that found no room; and the slots free at the round's end.
        live_sampled: u64 = 0,
        live_not_risen: u64 = 0,
        live_refused: u64 = 0,
        live_waited: u64 = 0,
        live_slots_free: u32 = 0,
        /// The live get-ups that ended in the round: their character risen on them, or its episode ended on them.
        live_risen: u64 = 0,
        live_lost: u64 = 0,
        /// The pushes given in the round and their mean speed, in m/s - what the characters actually met.
        pushes: u64 = 0,
        push_mean_speed: f32 = 0,
        /// THE PUSHES' TOP in the round (`robot.PushTop`): the highest speed a push could be drawn at, in m/s, and
        /// where the training clock's line would have it - the two differ while the brake has held the top. Then the
        /// round's watched pushes ended, and those of them the characters came back from (`robot.PushBrake`).
        push_top_speed: f32 = 0,
        push_line_speed: f32 = 0,
        watched_pushes: u64 = 0,
        watched_came_back: u64 = 0,
        /// The round's skips of the reference (`robot_track.ReferenceSkips`), and their mean length, in seconds of
        /// their clips.
        reference_skips: u64 = 0,
        reference_skip_mean_seconds: f32 = 0,
        /// At the round's end: the share of the characters planning, and the characters' mean projected hazard.
        flagged_share: f32 = 0,
        mean_hazard: f32 = 0,
        /// The round's planning decisions (characters deciding), and the share of its exploring steps acted from a
        /// plan.
        planning_decisions: u64 = 0,
        planned_step_share: f32 = 0,
        /// THE TEACHER's part of the round's decisions watched and failures (robotgpu_host's `countTrainerDecisions`):
        /// the decisions where a planner acted from its plan - read against everyone's, whether the teacher's plans
        /// track better than the policy around them.
        planner_steps_watched: u64 = 0,
        planner_failures: u64 = 0,
        /// THE STUDENT's LANE's part of the round's decisions watched and failures (robotgpu_host's
        /// `countTrainerDecisions`): the decisions of the characters the student flow acts for alone - its own time to
        /// failure while it acts, where it is taught (`robot_track_resident.Resident.countLaneDecision`).
        student_lane_steps_watched: u64 = 0,
        student_lane_failures: u64 = 0,
        /// THE STUDENT's LANE's part of the return lane in the round (`robot.ReturnGroup.student`,
        /// `robot_track.Fleet.student_lane`): the lane's characters' drifted and fallen starts and their returns -
        /// the returns the student made, by the rule's way. Among the round's totals, and in neither half.
        student_lane_drifted_starts: u64 = 0,
        student_lane_fallen_starts: u64 = 0,
        student_lane_drifted_returns: u64 = 0,
        student_lane_fallen_returns: u64 = 0,
        /// THE STUDENT's LANE AS THE ROUND's LAST DECISION LEFT IT (robotgpu_host's `Sim.readStudentLane`), on the
        /// device, 0 without a lane. `student_lane_gap`: the root mean square, over the lane's characters and joints,
        /// of the command the student asked less the one its teacher's label asks, in a command's units - how far the
        /// student is from its teacher at the states it reaches itself. Then what the policy read as the action
        /// before: each character's largest joint number in size, averaged over the lane
        /// (`student_lane_action_before`) and over the other characters (`tracker_action_before`) - a lane's far
        /// above the others' is a teacher asked outside the actions it was trained on.
        student_lane_gap: f32 = 0,
        student_lane_action_before: f32 = 0,
        tracker_action_before: f32 = 0,
        /// The lane's command before in its own units (`StudentLaneSnapshot.lane_command_peak`): each lane
        /// character's largest joint number of the pose command it was given, in size, averaged over the lane. Past
        /// 1, commands lie outside their joints' ranges: the servo's targets held at the ranges' ends, the decision
        /// filter's state past them.
        student_lane_command_before: f32 = 0,
        /// THE CHARACTERS' TRACKING at the round's last decision (robotgpu_host's `Sim.readTracking`), on the device:
        /// their mean SuperMimic reward a decision, and the root mean square of their bodies' gaps to the re-anchored
        /// reference, in metres - what planners that act alone are read by beside their failures. 0 on the CPU fleet.
        character_reward: f32 = 0,
        character_body_error: f32 = 0,
        /// THE TEACHER's PLANS AGAINST THEIR BASELINE (robotgpu_host's `Planning.judgePlans`): the round's plans
        /// judged, the share of them that taught, and their mean advantage - a plan's lookahead score less its
        /// baseline's, the servo's as whole actions, the policy's around it. 0 without a baseline.
        teacher_plans: u64 = 0,
        teacher_teaching_share: f32 = 0,
        teacher_mean_advantage: f32 = 0,
        /// Teacher 2's and teacher 3's examples held at the round's end, and the trust in the critic.
        teacher2_examples: u64 = 0,
        teacher3_examples: u64 = 0,
        critic_trust: f32 = 0,
        /// THE TEACHER's PLANNERS (`Teacher`, `robot_track_resident.Phases`): the share of the policy's updates that
        /// are label updates at the round's end - 1 through phase 1, falling over phase 2's ramp, 0 without phases;
        /// the round's label updates, its world-model updates on candidates, the lookaheads it recorded, the labels
        /// its books kept and those they dropped for decisions after a loss (`robot_track.LabelBooks`); and the world
        /// model's gate's passes in a row at its end. The gate's latest measurement is among the device's numbers
        /// (`gate_*`).
        label_share: f32 = 0,
        /// The policy's rate multiplier at the round's end (`robot_track_resident.RateBoost`): 1 without a boost.
        policy_rate_multiplier: f32 = 0,
        label_updates: u64 = 0,
        candidate_world_updates: u64 = 0,
        lookaheads: u64 = 0,
        labels_kept: u64 = 0,
        labels_dropped_after_losses: u64 = 0,
        gate_passes: u32 = 0,
        /// The round's world-model updates on the skip head's schedule (`robot_track_resident.Options.skip_steps`);
        /// the skip head's latest loss is among the device's numbers (`skip_head_loss`).
        skip_world_updates: u64 = 0,
        /// The round's actions replaced for not being finite, weight readbacks refused, and updates skipped for want
        /// of windows - each 0 in a healthy run.
        nonfinite_actions: u64 = 0,
        mirrors_refused: u64 = 0,
        windows_refused: u64 = 0,
        /// Milliseconds of the round: acting (the simulation and the policy on the CPU); training on the CPU's side
        /// (recording the updates, submitting them, taking the readback - the GPU's own time is not seen); and the
        /// judging and probing of the judgement that ended before the round, on its own thread - time the rounds did
        /// not wait for.
        acting_ms: f32 = 0,
        training_ms: f32 = 0,
        judging_ms: f32 = 0,
        /// THE STUDENT AGAINST ITS POLICY at the newest judgement (`robot_track_resident.StudentGaps`): the root mean
        /// square of the student flow's whole action less the policy's raw action, at the states the student is
        /// judged at alone, in action units - in an episode's first second, and after it. 0 without a student.
        student_gap_first_second: f32 = 0,
        student_gap_after: f32 = 0,
        /// The same two with the student sampled in ONE Euler step at the newest judgement
        /// (`RunFile.student_one_step_judgements`): equal to the two above, its flow is as good in one step as in its
        /// own. 0 without a student, and where the student's own steps are one.
        student_one_step_gap_first_second: f32 = 0,
        student_one_step_gap_after: f32 = 0,
        /// The device's numbers, newest (`latent_kit.DeviceStats`).
        device: latent_kit.DeviceStats = .{},
    };

    /// The log's first line: its columns, from `Line`'s fields, the device's flattened.
    pub const header: []const u8 = headerOf();

    fn headerOf() []const u8 {
        comptime var text: []const u8 = "";
        inline for (@typeInfo(Line).@"struct".field_names) |field_name| {
            if (comptime eql(u8, field_name, "device")) {
                inline for (@typeInfo(latent_kit.DeviceStats).@"struct".field_names) |device_field_name| {
                    text = text ++ device_field_name ++ ",";
                }
            } else {
                text = text ++ field_name ++ ",";
            }
        }
        return text[0 .. text.len - 1] ++ "\n";
    }

    /// Appends the line of a finished round - every column in the header's order, each number the shortest decimal
    /// that reads back to it. Memory: `log` grows with `gpa`, as its owner's.
    pub fn appendLine(gpa: Allocator, log: *ArrayList(u8), line: Line) !void {
        var is_first: bool = true;
        var number_buffer: [40]u8 = undefined;
        inline for (@typeInfo(Line).@"struct".field_names) |field_name| {
            if (comptime eql(u8, field_name, "device")) {
                inline for (@typeInfo(latent_kit.DeviceStats).@"struct".field_names) |device_field_name| {
                    const device_value: f32 = @field(line.device, device_field_name);
                    const text: []const u8 = try bufPrint(&number_buffer, "{d}", .{device_value});
                    try appendColumn(gpa, log, &is_first, text);
                }
            } else {
                const text: []const u8 = try bufPrint(&number_buffer, "{d}", .{@field(line, field_name)});
                try appendColumn(gpa, log, &is_first, text);
            }
        }
        try log.append(gpa, '\n');
    }

    /// The number a log holds under the column `name` on the line of round `round` - the header naming the columns -
    /// or null when the log has no such column, no such round, or no number there.
    pub fn numberAtRound(log_text: []const u8, name: []const u8, round: u64) ?f64 {
        var lines: std.mem.SplitIterator(u8, .scalar) = splitScalar(u8, log_text, '\n');
        const header_line: []const u8 = lines.next() orelse return null;
        var names: std.mem.SplitIterator(u8, .scalar) = splitScalar(u8, header_line, ',');
        const wanted_index: usize = found: {
            var index: usize = 0;
            while (names.next()) |column_name| : (index += 1) {
                if (eql(u8, column_name, name)) {
                    break :found index;
                }
            }
            return null;
        };
        while (lines.next()) |text| {
            var columns: std.mem.SplitIterator(u8, .scalar) = splitScalar(u8, text, ',');
            const round_text: []const u8 = columns.next() orelse continue;
            const line_round: u64 = parseInt(u64, round_text, 10) catch continue;
            if (line_round != round) {
                continue;
            }
            if (wanted_index == 0) {
                return float64(line_round);
            }
            var column_now: usize = 1;
            while (columns.next()) |value| : (column_now += 1) {
                if (column_now == wanted_index) {
                    return parseFloat(f64, value) catch null;
                }
            }
            return null;
        }
        return null;
    }

    /// One column's text, after a comma unless it is the line's first.
    fn appendColumn(
        gpa: Allocator,
        log: *ArrayList(u8),
        is_first: *bool,
        text: []const u8,
    ) !void {
        if (!is_first.*) {
            try log.append(gpa, ',');
        }
        is_first.* = false;
        try log.appendSlice(gpa, text);
    }
};

/// A RUN's TIME, ROUND BY ROUND (`time.csv`): where each round's time went - on the device, by the phase its
/// dispatches were for, and on the host, by the phase it was in (`robot.RoundPhase`) - so that the split of a round
/// is measured before any part of it is made faster. One line a round:
///
///     wall_ms             the round, from its first decision to the device's last work of it done
///     between_rounds_ms   before it, since the round before ended: saving, checkpoints, judging, the report
///     rested_ms           the time the round rested the device for the machine's share (`z.MachineShare`) - part
///                         of its wall time and of its phases' host times; 0 for a run that takes the whole machine
///     gpu_busy_ms         the device's time in the round's segments (`Compute.enableTimings`), every phase's
///     gpu_idle_share      the share of the wall time the device was in no segment: waiting for the host
///     gpu_span_ms         from the round's first mark on the device's clock to its last
///     host_wait_ms        the host's time waiting for the device: its spins on readbacks, and the round's end
///     submissions         the dispatches' submissions, both pipes'
///     dispatches          the dispatches, both pipes'
///     untimed_dispatches  dispatches no segment covered - the marks ran out; 0 in a round timed whole
///     <phase>_gpu_ms  <phase>_host_ms  <phase>_wait_ms  <phase>_segments      for each phase, in its order
///
/// THE IDLE SHARE IS THE DEVICE's OWN MEASURE: the wall time less the device's busy time, over the wall time. The
/// host's clock cannot give it - a host encoding commands and a host waiting both leave the device idle, and a host
/// waiting on a readback may be waiting for a device that is busy.
pub const RoundTimeLog = struct {
    /// One phase's part of a round: the device's time in its segments and their count; the host's time in the phase,
    /// and the part of that spent waiting for the device.
    pub const PhaseTimes = struct {
        gpu_ms: f32 = 0,
        host_ms: f32 = 0,
        wait_ms: f32 = 0,
        segments: u32 = 0,
    };

    /// One round, as its line holds it.
    pub const Line = struct {
        round: u64 = 0,
        training_minutes: f32 = 0,
        /// The time of day at the round's end, as the round's line in log.csv has it (`SuperTrackLog.Line`).
        unix_seconds: i64 = 0,
        wall_ms: f32 = 0,
        between_rounds_ms: f32 = 0,
        rested_ms: f32 = 0,
        gpu_busy_ms: f32 = 0,
        gpu_idle_share: f32 = 0,
        gpu_span_ms: f32 = 0,
        host_wait_ms: f32 = 0,
        submissions: u64 = 0,
        dispatches: u64 = 0,
        untimed_dispatches: u64 = 0,
        phases: [rbt.RoundPhase.count]PhaseTimes = @splat(.{}),
    };

    /// WHAT A ROUND MEASURED, as a trainer gathers it: the device's time by phase from its pipes' reads added up
    /// (`Compute.readTimings`), in microseconds, with the reads' span on the device's clock
    /// (`compute_host.timingsSpanMicroseconds`); the host's clock over the round (`robot.PhaseClock`), ended; and the
    /// round's counts.
    pub const Measured = struct {
        round: u64,
        training_minutes: f32,
        unix_seconds: i64,
        between_rounds_ms: f64,
        rested_ms: f64 = 0,
        gpu_microseconds: [rbt.RoundPhase.count]f64,
        gpu_segments: [rbt.RoundPhase.count]u32,
        gpu_span_microseconds: f64,
        clock: rbt.PhaseClock,
        submissions: u64,
        dispatches: u64,
        untimed_dispatches: u64,
    };

    /// The share of a round's wall time its device spent in no segment: 1 less the busy time over the wall time, and
    /// never below 0 - a device timed busier than the wall clock, by the two clocks' rounding, is not idle. A round
    /// of no time has no idle share: 0.
    pub fn idleShare(wall_ms: f64, gpu_busy_ms: f64) f32 {
        if (wall_ms <= 0) {
            return 0;
        }
        const busy_share: f64 = gpu_busy_ms / wall_ms;
        const idle_share: f64 = @max(1.0 - busy_share, 0.0);
        return @floatCast(idle_share);
    }

    /// A round's line from what it measured: the wall time is the host's clock over every phase, the busy time the
    /// device's over every phase, and the idle share theirs (`idleShare`).
    pub fn lineOf(measured: Measured) Line {
        const microseconds_per_millisecond: f64 = 1000.0;
        const wall_ms: f64 = measured.clock.hostTotalMs();
        var line: Line = .{
            .round = measured.round,
            .training_minutes = measured.training_minutes,
            .unix_seconds = measured.unix_seconds,
            .wall_ms = @floatCast(wall_ms),
            .between_rounds_ms = @floatCast(measured.between_rounds_ms),
            .rested_ms = @floatCast(measured.rested_ms),
            .gpu_span_ms = @floatCast(measured.gpu_span_microseconds / microseconds_per_millisecond),
            .host_wait_ms = @floatCast(measured.clock.waitTotalMs()),
            .submissions = measured.submissions,
            .dispatches = measured.dispatches,
            .untimed_dispatches = measured.untimed_dispatches,
        };
        var gpu_busy_ms: f64 = 0;
        for (&line.phases, 0..) |*phase_times, phase| {
            const phase_gpu_ms: f64 = measured.gpu_microseconds[phase] / microseconds_per_millisecond;
            gpu_busy_ms += phase_gpu_ms;
            phase_times.* = .{
                .gpu_ms = @floatCast(phase_gpu_ms),
                .host_ms = @floatCast(measured.clock.host_ms[phase]),
                .wait_ms = @floatCast(measured.clock.wait_ms[phase]),
                .segments = measured.gpu_segments[phase],
            };
        }
        line.gpu_busy_ms = @floatCast(gpu_busy_ms);
        line.gpu_idle_share = idleShare(wall_ms, gpu_busy_ms);
        return line;
    }

    /// The log's first line: its columns - `Line`'s fields, each phase's four under the phase's name.
    pub const header: []const u8 = headerOf();

    fn headerOf() []const u8 {
        comptime var text: []const u8 = "";
        inline for (@typeInfo(Line).@"struct".field_names) |field_name| {
            if (comptime eql(u8, field_name, "phases")) {
                inline for (@typeInfo(rbt.RoundPhase).@"enum".field_names) |phase_name| {
                    inline for (@typeInfo(PhaseTimes).@"struct".field_names) |time_name| {
                        text = text ++ phase_name ++ "_" ++ time_name ++ ",";
                    }
                }
            } else {
                text = text ++ field_name ++ ",";
            }
        }
        return text[0 .. text.len - 1] ++ "\n";
    }

    /// Appends the line of a finished round - every column in the header's order, each number the shortest decimal
    /// that reads back to it. Memory: `log` grows with `gpa`, as its owner's.
    pub fn appendLine(gpa: Allocator, log: *ArrayList(u8), line: Line) !void {
        var is_first: bool = true;
        var number_buffer: [40]u8 = undefined;
        inline for (@typeInfo(Line).@"struct".field_names) |field_name| {
            if (comptime eql(u8, field_name, "phases")) {
                for (line.phases) |phase_times| {
                    inline for (@typeInfo(PhaseTimes).@"struct".field_names) |time_name| {
                        const text: []const u8 = try bufPrint(&number_buffer, "{d}", .{
                            @field(phase_times, time_name),
                        });
                        try appendColumn(gpa, log, &is_first, text);
                    }
                }
            } else {
                const text: []const u8 = try bufPrint(&number_buffer, "{d}", .{@field(line, field_name)});
                try appendColumn(gpa, log, &is_first, text);
            }
        }
        try log.append(gpa, '\n');
    }

    /// One column's text, after a comma unless it is the line's first.
    fn appendColumn(
        gpa: Allocator,
        log: *ArrayList(u8),
        is_first: *bool,
        text: []const u8,
    ) !void {
        if (!is_first.*) {
            try log.append(gpa, ',');
        }
        is_first.* = false;
        try log.appendSlice(gpa, text);
    }
};

/// THE SLOW-ROUND WATCH: which training round took far longer than the rounds before it. A run left alone for hours
/// then says in its console when something else had the computer - another program on the GPU, a driver resetting
/// it, the processor taken by other work - with the time of day, which its log has too.
///
/// A round's WORKING TIME is its time on the clock less the device's rests for the machine's share: what the round
/// itself took. It is compared with the median of the last `rounds` training rounds' working times, and a round past
/// `factor` times that median is slow. The working time catches both kinds of trouble: the device slowed (its time
/// grows) and the host stalled (its waits grow). The device's time alone would miss the second: a host held for
/// minutes - by another program, or by a console window where a click began a selection - leaves the device idle,
/// and the round's device time as short as any other's.
///
/// The first `least_rounds` training rounds set the median before any is judged: the rounds just after the warm-up
/// run kernels for their first time, and are slower than any after. A slow round enters the median as any other, so
/// a slowdown that lasts is said for its first rounds only - until its rounds are half of the latest `rounds` and
/// the median is theirs - not for every round of it.
pub const SlowRoundWatch = struct {
    /// How many of the latest training rounds the median is taken over.
    pub const rounds: usize = 50;

    /// Its two choices.
    pub const Settings = struct {
        /// How many training rounds set the median before a round is judged; at least 1.
        least_rounds: u32 = 20,
        /// How many times the median a slow round's working time passes.
        factor: f32 = 2,
    };

    /// A slow round: its working time, and the median it passed `factor` times.
    pub const Slow = struct {
        working_ms: f32,
        median_ms: f32,
    };

    settings: Settings = .{},
    /// The latest training rounds' working times, a ring: the newest at `(seen - 1) % rounds`.
    working_ms: [rounds]f32 = @splat(0),
    /// How many training rounds have been seen.
    seen: u64 = 0,

    /// The median of the rounds held, at least one: the middle one of them sorted, or the mean of the middle two.
    fn median(watch: *const SlowRoundWatch) f32 {
        const held: usize = @intCast(@min(watch.seen, rounds));
        var sorted: [rounds]f32 = watch.working_ms;
        sortSlice(f32, sorted[0..held], {}, std.sort.asc(f32));
        const middle: usize = held / 2;
        const is_odd: bool = held % 2 == 1;
        if (is_odd) {
            return sorted[middle];
        }
        return (sorted[middle - 1] + sorted[middle]) / 2;
    }

    /// A training round seen: judged against the rounds before it, then held with them. The round, if it was slow.
    pub fn observe(watch: *SlowRoundWatch, working_ms: f32) ?Slow {
        const least_rounds: u64 = @max(watch.settings.least_rounds, 1);
        const is_judged: bool = watch.seen >= least_rounds;
        var slow: ?Slow = null;
        if (is_judged) {
            const median_ms: f32 = watch.median();
            const limit_ms: f32 = watch.settings.factor * median_ms;
            if (working_ms > limit_ms) {
                slow = .{ .working_ms = working_ms, .median_ms = median_ms };
            }
        }
        const slot: usize = @intCast(watch.seen % rounds);
        watch.working_ms[slot] = working_ms;
        watch.seen += 1;
        return slow;
    }
};

/// EACH KERNEL's TIME ON THE DEVICE (`kernel_times.csv`), for a run that times every dispatch
/// (`GenoControls.kernel_times`): the totals since the run's start, one line a kernel that was dispatched, the
/// largest time first - where a faster kernel would buy the most.
///
///     pipe         whose kernel: the learner's networks or the simulator's physics
///     kernel       its name
///     dispatches   how many times it was dispatched and timed
///     gpu_ms       its time on the device, summed
///     gpu_share    that time over every kernel's
pub const KernelTimeLog = struct {
    /// The file's first line: its columns.
    pub const header: []const u8 = "pipe,kernel,dispatches,gpu_ms,gpu_share\n";

    /// One kernel's totals.
    pub const Entry = struct {
        pipe: []const u8,
        kernel: []const u8,
        dispatches: u64,
        gpu_microseconds: f64,
    };

    /// Whether `first` took the device longer than `second`: the file's order.
    fn tookLonger(_: void, first: Entry, second: Entry) bool {
        return first.gpu_microseconds > second.gpu_microseconds;
    }

    /// The whole file into `out`: the header, then `entries` - sorted here, the largest time first - leaving out the
    /// kernels never dispatched. Memory: `out` grows with `gpa`, as its owner's.
    pub fn write(gpa: Allocator, out: *ArrayList(u8), entries: []Entry) !void {
        sortSlice(Entry, entries, {}, tookLonger);
        var total_microseconds: f64 = 0;
        for (entries) |entry| {
            total_microseconds += entry.gpu_microseconds;
        }
        try out.appendSlice(gpa, header);
        for (entries) |entry| {
            if (entry.dispatches == 0) {
                continue;
            }
            const gpu_ms: f64 = entry.gpu_microseconds / 1000.0;
            const gpu_share: f64 = if (total_microseconds > 0) entry.gpu_microseconds / total_microseconds else 0;
            var line_buffer: [240]u8 = undefined;
            const line: []const u8 = try bufPrint(&line_buffer, "{s},{s},{d},{d:.3},{d:.4}\n", .{
                entry.pipe,
                entry.kernel,
                entry.dispatches,
                gpu_ms,
                gpu_share,
            });
            try out.appendSlice(gpa, line);
        }
    }
};

/// The recovery probe's lines (`robot_track.probeRecovery`), one per band - a push speed and a direction against the
/// heading (`robot_track.PushDirection`, by its name) - as `recovery.csv` holds them, read beside `judge.csv`: the
/// judge says how long a policy keeps the reference undisturbed, the probe how it comes back when pushed. Raw counts:
/// the pushes kept and lost by the task's own limits, those SuperMimic's fall caught beside them, the losses returned
/// from and not - the rest unresolved (`robot_track.RecoveryBand.unresolved`).
pub const RecoveryLog = struct {
    /// The file's first line: its columns.
    pub const header: []const u8 = "batch,training_minutes,clip,push_speed,direction,pushes,kept,recovered," ++
        "recovery_steps_sum,fell,lost,returned,return_steps_sum,not_returned,step_seconds,return_fluid_steps," ++
        "return_action_rate_sum,return_jerk_sum\n";

    /// Appends one line per band of a probe of clip `clip` - its label, "dance" or "get-up" - made after `batches`
    /// batches and `training_minutes` minutes of training (both zero for the servo's). Memory: `log` grows with `gpa`,
    /// as its owner's.
    pub fn appendLines(
        gpa: Allocator,
        log: *ArrayList(u8),
        batches: u64,
        training_minutes: f32,
        clip: []const u8,
        bands: []const robot_track.RecoveryBand,
    ) !void {
        for (bands) |band| {
            var line_buffer: [320]u8 = undefined;
            const line_format: []const u8 = "{d},{d},{s},{d},{t},{d},{d},{d},{d},{d},{d},{d},{d},{d},{d},{d},{d},{d}\n";
            const line: []const u8 = try bufPrint(&line_buffer, line_format, .{
                batches,
                training_minutes,
                clip,
                band.speed,
                band.direction,
                band.pushes,
                band.kept,
                band.recovered,
                band.recovery_steps_sum,
                band.fell,
                band.lost,
                band.returned,
                band.return_steps_sum,
                band.not_returned,
                band.step_seconds,
                band.return_fluid_steps,
                band.return_action_rate_sum,
                band.return_jerk_sum,
            });
            try log.appendSlice(gpa, line);
        }
    }

    /// One band of a probe, as the report reads it (`RunsReport`): where in the run it was made, which clip, and the
    /// band itself - its push speed and direction, its counts and its sums as they were written.
    pub const Line = struct {
        batch: u64,
        training_minutes: f32,
        clip: []const u8,
        band: robot_track.RecoveryBand,
    };

    /// A line's every column, in the header's order; null for the header, a line cut short, or a direction no
    /// `robot_track.PushDirection` names. The clip points into `text`. A struct literal's fields are evaluated in the
    /// order written, so each column is read after the one before it.
    pub fn parseLine(text: []const u8) ?Line {
        var columns: std.mem.SplitIterator(u8, .scalar) = splitScalar(u8, text, ',');
        const batch: u64 = RunLog.nextInteger(u64, &columns) orelse return null;
        const training_minutes: f32 = RunLog.nextFloat(&columns) orelse return null;
        const clip: []const u8 = columns.next() orelse return null;
        const speed: f32 = RunLog.nextFloat(&columns) orelse return null;
        const direction_name: []const u8 = columns.next() orelse return null;
        const direction: robot_track.PushDirection = stringToEnum(robot_track.PushDirection, direction_name) orelse
            return null;
        const band: robot_track.RecoveryBand = .{
            .speed = speed,
            .direction = direction,
            .pushes = RunLog.nextInteger(usize, &columns) orelse return null,
            .kept = RunLog.nextInteger(usize, &columns) orelse return null,
            .recovered = RunLog.nextInteger(usize, &columns) orelse return null,
            .recovery_steps_sum = RunLog.nextInteger(usize, &columns) orelse return null,
            .fell = RunLog.nextInteger(usize, &columns) orelse return null,
            .lost = RunLog.nextInteger(usize, &columns) orelse return null,
            .returned = RunLog.nextInteger(usize, &columns) orelse return null,
            .return_steps_sum = RunLog.nextInteger(usize, &columns) orelse return null,
            .not_returned = RunLog.nextInteger(usize, &columns) orelse return null,
            .step_seconds = RunLog.nextFloat(&columns) orelse return null,
            .return_fluid_steps = RunLog.nextInteger(usize, &columns) orelse return null,
            .return_action_rate_sum = RunLog.nextFloat(&columns) orelse return null,
            .return_jerk_sum = RunLog.nextFloat(&columns) orelse return null,
        };
        const line: Line = .{ .batch = batch, .training_minutes = training_minutes, .clip = clip, .band = band };
        return line;
    }
};

/// A run's RETURNS (`returns.csv`): the returns' probe's lines (`robot_track.probeReturns`), one per start - its kind,
/// where it began, how it came back - read beside `judge.csv` and `recovery.csv`: the judge says how long a policy
/// keeps an undisturbed reference, the recovery probe how it comes back from a push, and the returns how it comes back
/// from apart - from the floor, from metres away, from a reference blended into another clip's moment. The line's
/// place, then every field of `robot_track.ReturnLine` as a column of its own name: kinds and directions by their
/// names, flags as `true` or `false`, numbers as the shortest decimal that reads back to the same number. Written by
/// the trainer, read by the lab.
pub const ReturnLog = struct {
    /// The file's first line: its columns.
    pub const header: []const u8 = headerOf();

    /// The columns before a line's fields: its batch, its training's minutes and its clip.
    const place_columns: usize = 3;

    /// How many fields of `robot_track.ReturnLine` a line this build writes holds: every one.
    pub const fields_today: usize = @typeInfo(robot_track.ReturnLine).@"struct".field_names.len;

    /// HOW MANY FIELDS A FILE's LINES HOLD, from the file's own first line: the first n of `robot_track.ReturnLine`'s.
    /// A field is appended to the line when it is added (`live_asked` and `live_given` came after the eighth night's
    /// packing), so a file written before it holds the fields before it, and the rest read as their defaults
    /// (`parseLine`) - a shape grows at its end, as a network file's does (`kit_mlp.NetworkFile.isShapeAskedFor`).
    /// Null where `file_header` is not the beginning of this build's header, column for column: a file whose fields
    /// were reordered or removed since, or one a newer build wrote - refused, never read as another's.
    pub fn fieldsHeld(file_header: []const u8) ?usize {
        const header_today: []const u8 = header[0 .. header.len - 1];
        const begins_today: bool = startsWith(u8, header_today, file_header);
        if (!begins_today) {
            return null;
        }
        const is_whole: bool = file_header.len == header_today.len;
        const ends_at_a_column: bool = is_whole or header_today[file_header.len] == ',';
        if (!ends_at_a_column) {
            return null;
        }
        const columns: usize = std.mem.count(u8, file_header, ",") + 1;
        const holds_the_place: bool = columns >= place_columns;
        if (!holds_the_place) {
            return null;
        }
        return columns - place_columns;
    }

    fn headerOf() []const u8 {
        comptime var text: []const u8 = "batch,training_minutes,clip";
        inline for (@typeInfo(robot_track.ReturnLine).@"struct".field_names) |field_name| {
            text = text ++ "," ++ field_name;
        }
        return text ++ "\n";
    }

    /// Appends one line per start of a probe of clip `clip` - its label - made after `batches` rounds and
    /// `training_minutes` minutes of training (both zero for the servo's). Memory: `log` grows with `gpa`, as its
    /// owner's.
    pub fn appendLines(
        gpa: Allocator,
        log: *ArrayList(u8),
        batches: u64,
        training_minutes: f32,
        clip: []const u8,
        lines: []const robot_track.ReturnLine,
    ) !void {
        var number_buffer: [64]u8 = undefined;
        for (lines) |line| {
            const place: []const u8 = try bufPrint(&number_buffer, "{d},{d},", .{ batches, training_minutes });
            try log.appendSlice(gpa, place);
            try log.appendSlice(gpa, clip);
            inline for (@typeInfo(robot_track.ReturnLine).@"struct".field_names) |field_name| {
                const Field: type = @FieldType(robot_track.ReturnLine, field_name);
                const value: Field = @field(line, field_name);
                const text: []const u8 = switch (@typeInfo(Field)) {
                    .@"enum" => try bufPrint(&number_buffer, ",{t}", .{value}),
                    .bool => try bufPrint(&number_buffer, ",{}", .{value}),
                    else => try bufPrint(&number_buffer, ",{d}", .{value}),
                };
                try log.appendSlice(gpa, text);
            }
            try log.append(gpa, '\n');
        }
    }

    /// One start's line, read back: when it was made, of which clip (a slice of the line's own text), and the line.
    pub const Line = struct {
        batch: u64,
        training_minutes: f32,
        clip: []const u8,
        line: robot_track.ReturnLine,
    };

    /// A line's columns, in the header's order: its place, then the first `fields_held` fields of
    /// `robot_track.ReturnLine` - its file's (`fieldsHeld`), `fields_today` for a line this build wrote - and the
    /// fields past them their defaults. Null for the header, a line cut short or longer than its file's header, or a
    /// column that does not read as its field (`parseColumn`). The clip points into `text`.
    pub fn parseLine(text: []const u8, fields_held: usize) ?Line {
        var columns: std.mem.SplitIterator(u8, .scalar) = splitScalar(u8, text, ',');
        const batch: u64 = RunLog.nextInteger(u64, &columns) orelse return null;
        const training_minutes: f32 = RunLog.nextFloat(&columns) orelse return null;
        const clip: []const u8 = columns.next() orelse return null;
        var line: robot_track.ReturnLine = .{};
        inline for (@typeInfo(robot_track.ReturnLine).@"struct".field_names, 0..) |field_name, field_index| {
            const is_held: bool = field_index < fields_held;
            if (is_held) {
                const Field: type = @FieldType(robot_track.ReturnLine, field_name);
                const column: []const u8 = columns.next() orelse return null;
                @field(line, field_name) = parseColumn(Field, column) orelse return null;
            }
        }
        const has_columns_past_its_fields: bool = columns.next() != null;
        if (has_columns_past_its_fields) {
            return null;
        }
        const read: Line = .{ .batch = batch, .training_minutes = training_minutes, .clip = clip, .line = line };
        return read;
    }

    /// One column read as a field of type `Field`: an enum by its tag's name, a flag from `true` or `false`, a number
    /// as written; null where it does not read.
    fn parseColumn(comptime Field: type, column: []const u8) ?Field {
        switch (@typeInfo(Field)) {
            .@"enum" => return stringToEnum(Field, column),
            .bool => {
                if (eql(u8, column, "true")) {
                    return true;
                }
                if (eql(u8, column, "false")) {
                    return false;
                }
                return null;
            },
            .int => return parseInt(Field, column, 10) catch null,
            .float => return parseFloat(Field, column) catch null,
            else => @compileError("a returns' line field of type " ++ @typeName(Field)),
        }
    }
};

/// A run's judgements (`judge.csv`): a first line for the servo alone, the baseline every judgement is read against,
/// then one line each time the trainer judges its newest policy (`judgePolicy`, at its `JudgeSchedule`'s iterations) on
/// the same fixed starts. Raw counts and sums rather than conclusions, as the training log keeps them (`RunLog`): a
/// line holds every field of `robot_track.Judgement`, so that a reader rebuilds the judgement and asks it for its
/// measures and their standard errors by the same functions the trainer would use. Written by the trainer, read by
/// the lab.
pub const JudgeLog = struct {
    /// The file's first line: its columns - the line's place (`batch`, `iteration`, `training_minutes`, `clip`), then
    /// every field of `robot_track.Judgement` by its name, the quality's sums flattened into columns of their own
    /// names.
    pub const header: []const u8 = headerOf();

    fn headerOf() []const u8 {
        comptime var text: []const u8 = "batch,iteration,training_minutes,clip";
        inline for (@typeInfo(robot_track.Judgement).@"struct".field_names) |field_name| {
            if (comptime eql(u8, field_name, "quality")) {
                inline for (@typeInfo(robot_track.QualitySums).@"struct".field_names) |quality_field_name| {
                    text = text ++ "," ++ quality_field_name;
                }
            } else {
                text = text ++ "," ++ field_name;
            }
        }
        return text ++ "\n";
    }

    /// Appends the line of one judgement of clip `clip` - its label, "dance" or "get-up" - made at the training log's
    /// line `batches` (a PPO run's batches, a SuperTrack run's rounds, its warm-up's among them), at the learner's
    /// `iteration` (a PPO run's batches again, a SuperTrack run's rounds of training - what `JudgeSchedule` counts)
    /// and after `training_minutes` minutes of training (all three zero for the servo's). Every number written as the
    /// shortest decimal that reads back to the same number, so a line read back is the judgement written. Memory:
    /// `log` grows with `gpa`, as its owner's.
    pub fn appendLine(
        gpa: Allocator,
        log: *ArrayList(u8),
        batches: u64,
        iteration: u64,
        training_minutes: f32,
        clip: []const u8,
        judgement: robot_track.Judgement,
    ) !void {
        var number_buffer: [64]u8 = undefined;
        const place_format: []const u8 = "{d},{d},{d},";
        const place: []const u8 = try bufPrint(&number_buffer, place_format, .{ batches, iteration, training_minutes });
        try log.appendSlice(gpa, place);
        try log.appendSlice(gpa, clip);
        inline for (@typeInfo(robot_track.Judgement).@"struct".field_names) |field_name| {
            if (comptime eql(u8, field_name, "quality")) {
                inline for (@typeInfo(robot_track.QualitySums).@"struct".field_names) |quality_field_name| {
                    const QualityNumber: type = @FieldType(robot_track.QualitySums, quality_field_name);
                    const quality_value: QualityNumber = @field(judgement.quality, quality_field_name);
                    const text: []const u8 = try bufPrint(&number_buffer, ",{d}", .{quality_value});
                    try log.appendSlice(gpa, text);
                }
            } else {
                const text: []const u8 = try bufPrint(&number_buffer, ",{d}", .{@field(judgement, field_name)});
                try log.appendSlice(gpa, text);
            }
        }
        try log.append(gpa, '\n');
    }

    /// One judgement's line, read back: when it was made, of which clip (a slice of the line's own text), and the
    /// judgement.
    pub const Line = struct {
        batch: u64,
        iteration: u64,
        training_minutes: f32,
        clip: []const u8,
        judgement: robot_track.Judgement,
    };

    /// A line's fields in `appendLine`'s order; null for the header, a line cut short, or one with a column too many.
    pub fn parseLine(text: []const u8) ?Line {
        var columns: std.mem.SplitIterator(u8, .scalar) = splitScalar(u8, text, ',');
        const batch: u64 = RunLog.nextInteger(u64, &columns) orelse return null;
        const iteration: u64 = RunLog.nextInteger(u64, &columns) orelse return null;
        const training_minutes: f32 = RunLog.nextFloat(&columns) orelse return null;
        const clip: []const u8 = columns.next() orelse return null;
        var judgement: robot_track.Judgement = undefined;
        inline for (@typeInfo(robot_track.Judgement).@"struct".field_names) |field_name| {
            if (comptime eql(u8, field_name, "quality")) {
                inline for (@typeInfo(robot_track.QualitySums).@"struct".field_names) |quality_field_name| {
                    const Number: type = @FieldType(robot_track.QualitySums, quality_field_name);
                    @field(judgement.quality, quality_field_name) = nextNumber(Number, &columns) orelse return null;
                }
            } else {
                const Number: type = @FieldType(robot_track.Judgement, field_name);
                @field(judgement, field_name) = nextNumber(Number, &columns) orelse return null;
            }
        }
        const has_extra_column: bool = columns.next() != null;
        if (has_extra_column) {
            return null;
        }
        const line: Line = .{
            .batch = batch,
            .iteration = iteration,
            .training_minutes = training_minutes,
            .clip = clip,
            .judgement = judgement,
        };
        return line;
    }

    /// The next column as a number of type `Number` - an unsigned integer, an f32 or an f64; null when there is
    /// none, or it is not one.
    fn nextNumber(comptime Number: type, columns: *std.mem.SplitIterator(u8, .scalar)) ?Number {
        const column: []const u8 = columns.next() orelse return null;
        return switch (@typeInfo(Number)) {
            .int => parseInt(Number, column, 10) catch null,
            .float => parseFloat(Number, column) catch null,
            else => @compileError("a judgement's column is an integer or a float, not " ++ @typeName(Number)),
        };
    }

    /// THE COLLAPSE ALARM over a run's judgements (`judge.csv`'s text): the first of `clip_labels` whose policy, once
    /// judged staying up longer than the servo (its time to failure, a time to a fall), has since been judged staying
    /// up no longer than the servo in each of its last `in_a_row` judgements - a policy that was learning and has
    /// fallen apart - or null. Below the servo before ever being above it is not a collapse: an untrained policy starts
    /// there. A clip's servo is its line of batch 0, judged once; the whole history is read each time, so the alarm
    /// holds across a resume.
    pub fn collapsedClip(
        judgements_text: []const u8,
        clip_labels: []const []const u8,
        in_a_row: u32,
    ) ?[]const u8 {
        for (clip_labels) |label| {
            var servo_seconds: ?f32 = null;
            var has_been_above: bool = false;
            var below_streak: u32 = 0;
            var lines: std.mem.SplitIterator(u8, .scalar) = splitScalar(u8, judgements_text, '\n');
            while (lines.next()) |text| {
                const line: Line = parseLine(text) orelse continue;
                if (!eql(u8, line.clip, label)) {
                    continue;
                }
                const seconds: f32 = line.judgement.meanTimeToFailure();
                if (line.batch == 0) {
                    servo_seconds = seconds;
                    continue;
                }
                const servo: f32 = servo_seconds orelse continue;
                if (seconds > servo) {
                    has_been_above = true;
                    below_streak = 0;
                } else if (has_been_above) {
                    below_streak += 1;
                }
            }
            if (has_been_above and below_streak >= in_a_row) {
                return label;
            }
        }
        return null;
    }

    /// THE SUCCESS OF SUPERMIMIC's EVALUATION, as BlinkMimic sets it and XMimic keeps it (`superMimicSuccess`): every
    /// judged clip completed whole and the clips' mean normalised return `normalised_return` or more, at
    /// `judgements_in_a_row` judgements running. XMimic judges four replicas of each clip; the judge here plays a clip
    /// whole once, from its first frame, and nothing in it is random - four replicas would be one episode four times.
    pub const SuccessBar = struct {
        normalised_return: f32 = 0.82,
        judgements_in_a_row: u32 = 3,
    };

    /// A judgement at which a run succeeded (`superMimicSuccess`): its round, its training minutes as the judgement
    /// recorded them, and the clips' mean normalised return there.
    pub const SuperMimicSuccess = struct {
        batch: u64,
        training_minutes: f32,
        mean_normalised_return: f32,
    };

    /// THE JUDGEMENT AT WHICH A RUN SUCCEEDS, by SuperMimic's evaluation (`judge.csv`'s text): of the judgements after
    /// the servo's (batch 0), the one that completes the first run of `bar.judgements_in_a_row` judgements in a row
    /// that each succeed - every clip of `clip_labels` judged whole (its "/whole" line, one start from the clip's first
    /// frame) COMPLETED, run to the clip's end without falling, and the clips' mean normalised return
    /// (`Judgement.superMimicNormalisedReturn` at `scales`) `bar.normalised_return` or more. A judgement that does not
    /// succeed ends the run; so does one missing a clip's whole line. Null while no run is long enough. The whole
    /// history is read, so the answer holds across a resume.
    ///
    /// Worked, three in a row: judgements succeeding at rounds 7 and 9, not at 11, then at 13, 15 and 17 - the success
    /// is round 17's.
    pub fn superMimicSuccess(
        judgements_text: []const u8,
        clip_labels: []const []const u8,
        scales: robot_track.SuperMimicScales,
        bar: SuccessBar,
    ) ?SuperMimicSuccess {
        assertf(clip_labels.len > 0 and clip_labels.len <= 64, @src(), "{d} clips", .{clip_labels.len});
        assertf(bar.judgements_in_a_row > 0, @src(), "a success held {d} times", .{bar.judgements_in_a_row});
        const all_bits: u64 = maxInt(u64);
        const unused_bits: u6 = @intCast(64 - clip_labels.len);
        const every_clip: u64 = all_bits >> unused_bits;
        var judgement: WholeClips = .{};
        var streak: SuccessStreak = .{ .in_a_row = bar.judgements_in_a_row };
        var lines: std.mem.SplitIterator(u8, .scalar) = splitScalar(u8, judgements_text, '\n');
        while (lines.next()) |text| {
            const line: Line = parseLine(text) orelse continue;
            if (line.batch == 0) {
                continue;
            }
            const clip_index: usize = wholeClipIndex(line.clip, clip_labels) orelse continue;
            // A new judgement begins: the one before decided, and the streak with it.
            if (line.batch != judgement.batch) {
                const decided: ?SuperMimicSuccess = judgement.succeeds(every_clip, bar.normalised_return);
                if (streak.after(decided)) |success| {
                    return success;
                }
                judgement = .{ .batch = line.batch, .training_minutes = line.training_minutes };
            }
            const clip_bit: u64 = @as(u64, 1) << @intCast(clip_index);
            const is_new_clip: bool = judgement.clips_seen & clip_bit == 0;
            if (!is_new_clip) {
                continue;
            }
            judgement.clips_seen |= clip_bit;
            const whole: robot_track.Judgement = line.judgement;
            const reached_every_end: bool = whole.reached_end == whole.starts and whole.starts > 0;
            const is_completed: bool = whole.failures == 0 and reached_every_end;
            if (is_completed) {
                judgement.clips_completed |= clip_bit;
            }
            judgement.normalised_return_sum += whole.superMimicNormalisedReturn(scales);
        }
        // The last judgement, decided at the text's end.
        const last: ?SuperMimicSuccess = judgement.succeeds(every_clip, bar.normalised_return);
        return streak.after(last);
    }

    /// The judgements in a row that succeeded, so far (`superMimicSuccess`).
    const SuccessStreak = struct {
        in_a_row: u32,
        length: u32 = 0,

        /// The streak after one more judgement - `decided`, its success, or null where it did not succeed - and the
        /// run's success when that judgement makes the streak long enough.
        fn after(streak: *SuccessStreak, decided: ?SuperMimicSuccess) ?SuperMimicSuccess {
            const success: SuperMimicSuccess = decided orelse {
                streak.length = 0;
                return null;
            };
            streak.length += 1;
            if (streak.length < streak.in_a_row) {
                return null;
            }
            return success;
        }
    };

    /// One judgement's whole-clip lines, gathered (`superMimicSuccess`): which clips were seen and which completed,
    /// as bits by the clip's place in the labels, and their normalised returns' sum.
    const WholeClips = struct {
        batch: u64 = 0,
        training_minutes: f32 = 0,
        clips_seen: u64 = 0,
        clips_completed: u64 = 0,
        normalised_return_sum: f32 = 0,

        fn succeeds(judgement: WholeClips, every_clip: u64, bar: f32) ?SuperMimicSuccess {
            const every_clip_completed: bool = judgement.clips_seen == every_clip and
                judgement.clips_completed == every_clip;
            if (!every_clip_completed) {
                return null;
            }
            const clip_count: f32 = float(@popCount(every_clip));
            const mean_normalised_return: f32 = judgement.normalised_return_sum / clip_count;
            if (mean_normalised_return < bar) {
                return null;
            }
            const success: SuperMimicSuccess = .{
                .batch = judgement.batch,
                .training_minutes = judgement.training_minutes,
                .mean_normalised_return = mean_normalised_return,
            };
            return success;
        }
    };

    /// Which of `clip_labels` a line's clip is the whole-clip judgement of - "dance/whole" for "dance" - or null.
    fn wholeClipIndex(line_clip: []const u8, clip_labels: []const []const u8) ?usize {
        const suffix: []const u8 = "/whole";
        if (!endsWith(u8, line_clip, suffix)) {
            return null;
        }
        const clip: []const u8 = line_clip[0 .. line_clip.len - suffix.len];
        for (clip_labels, 0..) |label, index| {
            if (eql(u8, label, clip)) {
                return index;
            }
        }
        return null;
    }
};

/// A run's learning curve, read from its log as the log grows (`readMore`), whichever learner wrote the log: one point
/// per line - its training minutes, and the time to failure over the window of it and the lines before it, the measure
/// the trainer reports.
///
///     log         line 1: 600 watched, 0 failures      line 2: 600, 1      line 3: 600, 2
///     window      600 / 0                              1200 / 1            1800 / 3
///     point       none failed yet                      20 s                10 s          (at 60 steps a second)
///
/// LOGS ARE READ BY THEIR COLUMNS' NAMES. Each learner keeps its own log (`RunLog` for PPO's batches,
/// `SuperTrackLog` for SuperTrack's rounds), so the curve takes nothing from a column's position: the header names
/// the columns, and the curve finds the three every learner's log has - `training_minutes`, `steps_watched`,
/// `failures` - wherever they are. The first column says what one line is - `batch` or `round` - and so how many lines
/// the window holds (`RunLog.window_batches`, `SuperTrackLog.window_rounds`), each about two minutes of character-time.
/// A log whose header names neither, or lacks a column the curve needs, gives no points; its lines are counted as
/// skipped.
pub const RunCurve = struct {
    pub const Point = struct {
        /// The line's first column: batches trained so far for PPO, rounds for SuperTrack.
        trained_units: u64,
        /// The learner's iteration at the line: its `iteration` column where the log has one (SuperTrack's: its rounds
        /// of training, the warm-up's left out), else its first (PPO's batches) - what a policy checkpoint is named by
        /// (`RunFile.policyCheckpointName`).
        iteration: u64,
        training_minutes: f32,
        /// Null while nothing in the window has failed: no time to failure to tell yet.
        seconds_to_failure: ?f32,
    };

    /// Where the columns the curve needs are, as the log's header names them, and how many lines its window holds.
    pub const Columns = struct {
        column_count: usize,
        training_minutes_at: usize,
        steps_watched_at: usize,
        failures_at: usize,
        /// The `iteration` column, in a log that has one.
        iteration_at: ?usize,
        window_lines: usize,

        /// The columns of a log whose first line is `header_text` (without its newline), or null when it is no header
        /// the curve can read: the first column neither `batch` nor `round`, or a needed column missing.
        pub fn ofHeader(header_text: []const u8) ?Columns {
            var names: std.mem.SplitIterator(u8, .scalar) = splitScalar(u8, header_text, ',');
            const first_name: []const u8 = names.next() orelse return null;
            const window_lines: usize = if (eql(u8, first_name, "batch"))
                RunLog.window_batches
            else if (eql(u8, first_name, "round"))
                SuperTrackLog.window_rounds
            else
                return null;
            var training_minutes_at: ?usize = null;
            var steps_watched_at: ?usize = null;
            var failures_at: ?usize = null;
            var iteration_at: ?usize = null;
            var column_count: usize = 1;
            while (names.next()) |name| {
                const column_index: usize = column_count;
                column_count += 1;
                if (eql(u8, name, "training_minutes")) {
                    training_minutes_at = column_index;
                } else if (eql(u8, name, "iteration")) {
                    iteration_at = column_index;
                } else if (eql(u8, name, "steps_watched")) {
                    steps_watched_at = column_index;
                } else if (eql(u8, name, "failures")) {
                    failures_at = column_index;
                }
            }
            const columns: Columns = .{
                .column_count = column_count,
                .training_minutes_at = training_minutes_at orelse return null,
                .steps_watched_at = steps_watched_at orelse return null,
                .failures_at = failures_at orelse return null,
                .iteration_at = iteration_at,
                .window_lines = window_lines,
            };
            return columns;
        }
    };

    /// The most lines any learner's window holds: the ring's size.
    const most_window_lines: usize = @max(RunLog.window_batches, SuperTrackLog.window_rounds);

    points: ArrayList(Point) = .empty,
    /// How far into the log's text the curve has read: always the end of a whole line.
    bytes_read: usize = 0,
    /// The log's columns, once its header has been read; null before.
    columns: ?Columns = null,
    /// The last lines' steps watched and failures, in a ring.
    window_steps_watched: [most_window_lines]u64 = @splat(0),
    window_failures: [most_window_lines]u64 = @splat(0),
    lines_seen: usize = 0,
    /// Lines that are not the log's - another program's, a damaged file's, or any line of a log whose header the
    /// curve cannot read: skipped, and counted.
    skipped_lines: usize = 0,

    pub fn deinit(self: *RunCurve, gpa: Allocator) void {
        self.points.deinit(gpa);
    }

    /// Reads the log's whole lines past `bytes_read`, `log_text` being the whole log as its file holds it now, each
    /// line's steps counted at `log_steps_per_second` (`GenoRun.logStepsPerSecond`: a SuperTrack log's are decisions).
    /// A last line without its newline - the log being written as it is read - waits for the next read. A log
    /// shorter than what was read - a run carried on from an earlier save - is read again from its start, its header
    /// included.
    pub fn readMore(
        self: *RunCurve,
        gpa: Allocator,
        log_text: []const u8,
        log_steps_per_second: f32,
    ) !void {
        if (log_text.len < self.bytes_read) {
            // A fresh curve, keeping the points' memory: the list is set aside first, since the new value is
            // written straight into `self`.
            var kept_points: ArrayList(Point) = self.points;
            kept_points.clearRetainingCapacity();
            self.* = .{ .points = kept_points };
        }
        const unread: []const u8 = log_text[self.bytes_read..];
        const last_newline: usize = std.mem.lastIndexOfScalar(u8, unread, '\n') orelse return;
        const whole_lines: []const u8 = unread[0..last_newline];
        var lines: std.mem.SplitIterator(u8, .scalar) = splitScalar(u8, whole_lines, '\n');
        while (lines.next()) |line_text| {
            const columns: Columns = self.columns orelse {
                // The first line is the header: it says where the columns are. A log that does not start with one
                // the curve can read has every line skipped.
                self.columns = Columns.ofHeader(line_text);
                if (self.columns == null) {
                    self.skipped_lines += 1;
                }
                continue;
            };
            const point_line: PointLine = parsePointLine(line_text, columns) orelse {
                self.skipped_lines += 1;
                continue;
            };
            try self.addLine(gpa, point_line, columns, log_steps_per_second);
        }
        self.bytes_read += last_newline + 1;
    }

    /// What a line gives the curve.
    const PointLine = struct {
        trained_units: u64,
        iteration: u64,
        training_minutes: f32,
        steps_watched: u64,
        failures: u64,
    };

    /// A line read by `columns`, without its newline - or null when it is not one of the log's: too few or too many
    /// columns, or a needed one that is not a number.
    fn parsePointLine(line_text: []const u8, columns: Columns) ?PointLine {
        var trained_units: ?u64 = null;
        var iteration: ?u64 = null;
        var training_minutes: ?f32 = null;
        var steps_watched: ?u64 = null;
        var failures: ?u64 = null;
        var column_count: usize = 0;
        var values: std.mem.SplitIterator(u8, .scalar) = splitScalar(u8, line_text, ',');
        while (values.next()) |value| {
            const column_index: usize = column_count;
            column_count += 1;
            if (column_index == 0) {
                trained_units = parseInt(u64, value, 10) catch return null;
            } else if (columns.iteration_at == column_index) {
                iteration = parseInt(u64, value, 10) catch return null;
            } else if (column_index == columns.training_minutes_at) {
                training_minutes = parseFloat(f32, value) catch return null;
            } else if (column_index == columns.steps_watched_at) {
                steps_watched = parseInt(u64, value, 10) catch return null;
            } else if (column_index == columns.failures_at) {
                failures = parseInt(u64, value, 10) catch return null;
            }
        }
        if (column_count != columns.column_count) {
            return null;
        }
        const units: u64 = trained_units orelse return null;
        const point_line: PointLine = .{
            .trained_units = units,
            // A log without the column is PPO's, whose iteration is its batch.
            .iteration = iteration orelse units,
            .training_minutes = training_minutes orelse return null,
            .steps_watched = steps_watched orelse return null,
            .failures = failures orelse return null,
        };
        return point_line;
    }

    /// One line into the window, and its point onto the curve.
    fn addLine(
        self: *RunCurve,
        gpa: Allocator,
        line: PointLine,
        columns: Columns,
        log_steps_per_second: f32,
    ) !void {
        const window_lines: usize = columns.window_lines;
        const slot: usize = self.lines_seen % window_lines;
        self.window_steps_watched[slot] = line.steps_watched;
        self.window_failures[slot] = line.failures;
        self.lines_seen += 1;
        const lines_in_window: usize = @min(self.lines_seen, window_lines);
        var steps_watched: u64 = 0;
        var failures: u64 = 0;
        for (0..lines_in_window) |window_slot| {
            steps_watched += self.window_steps_watched[window_slot];
            failures += self.window_failures[window_slot];
        }
        const seconds_to_failure: ?f32 = ppo_track.secondsToFailure(steps_watched, failures, log_steps_per_second);
        try self.points.append(gpa, .{
            .trained_units = line.trained_units,
            .iteration = line.iteration,
            .training_minutes = line.training_minutes,
            .seconds_to_failure = seconds_to_failure,
        });
    }
};

test "RunCurve: a SuperTrack run's log counts decisions - at 30 a second where it decides every 2 physics steps" {
    // A round of 24 characters deciding 16 times: 384 decisions watched, 4 failures - a failure every 96 decisions,
    // 3.2 s at Geno's 30 decisions a second (`GenoRun.logStepsPerSecond`), where a PPO log's steps would be physics
    // steps, 60 a second.
    const supertrack_run: GenoRun = .{ .learner = .{ .supertrack = .{ .decide_every = 2 } } };
    const ppo_run: GenoRun = .{};
    try expectEqual(@as(f32, 30), supertrack_run.logStepsPerSecond(60));
    try expectEqual(@as(f32, 60), ppo_run.logStepsPerSecond(60));
    var log: ArrayList(u8) = .empty;
    defer log.deinit(testing_allocator);
    try log.appendSlice(testing_allocator, SuperTrackLog.header);
    try SuperTrackLog.appendLine(testing_allocator, &log, .{
        .round = 1,
        .training_minutes = 0.1,
        .steps_watched = 384,
        .failures = 4,
        .world_updates = 16,
        .policy_updates = 16,
    });
    var curve: RunCurve = .{};
    defer curve.deinit(testing_allocator);
    try curve.readMore(testing_allocator, log.items, supertrack_run.logStepsPerSecond(60));
    try expectApproxEqAbs(@as(f32, 3.2), curve.points.items[0].seconds_to_failure.?, 1e-5);
}

test "RunFile: a checkpoint's batch reads back from its name; other names have none" {
    var name_buffer: RunFile.NameBuffer = undefined;
    const name: []const u8 = RunFile.checkpointName(1234, &name_buffer);
    try expectEqual(@as(?u64, 1234), RunFile.checkpointBatch(name));
    try expectEqual(@as(?u64, null), RunFile.checkpointBatch("weights"));
    try expectEqual(@as(?u64, null), RunFile.checkpointBatch("weights_bnew"));
    try expectEqual(@as(?u64, null), RunFile.checkpointBatch("log.csv"));
}

test "RunFile: a policy checkpoint's iteration reads back from its name; a weights checkpoint's name has none" {
    var buffer: RunFile.NameBuffer = undefined;
    const name: []const u8 = RunFile.policyCheckpointName(1_500, &buffer);
    try expect(eql(u8, "policy_i0001500", name));
    try expectEqual(@as(?u64, 1_500), RunFile.policyCheckpointIteration(name));
    try expectEqual(@as(?u64, null), RunFile.policyCheckpointIteration("weights_b0001500"));
    try expectEqual(@as(?u64, null), RunFile.policyCheckpointIteration(RunFile.policy_name));
    // The longest prefix with the largest iteration fits the buffer.
    const state_name: []const u8 = RunFile.stateCheckpointName(maxInt(u64), &buffer);
    try expect(startsWith(u8, state_name, RunFile.state_checkpoint_prefix));
}

test "RunStatus: silent when it trains but was written three save intervals ago; never when its age is unknown" {
    const minute: i64 = 60;
    const now: i64 = 1_000_000_000;
    const save_minutes: f32 = 2;
    const recent: RunStatus = .{
        .state = .training,
        .batches = 10,
        .steps = 0,
        .training_minutes = 1,
        .servo_seconds_to_failure = null,
        .recent_seconds_to_failure = null,
        .assist = 0,
        .written_at_seconds = now - 5 * minute,
    };
    try expect(!recent.isSilent(now, save_minutes));
    var old: RunStatus = recent;
    old.written_at_seconds = now - 7 * minute;
    try expect(old.isSilent(now, save_minutes));
    var finished_long_ago: RunStatus = old;
    finished_long_ago.state = .finished;
    try expect(!finished_long_ago.isSilent(now, save_minutes));
    var of_unknown_age: RunStatus = old;
    of_unknown_age.written_at_seconds = 0;
    try expect(!of_unknown_age.isSilent(now, save_minutes));
}

/// A reading of a run learning as it should, around the networks given: the replay moving, the teacher's labels and
/// lookaheads arriving, the offsets a tenth of a radian.
fn healthyTripwireReading(networks: []const NetworkMotion) TripwireReading {
    return .{
        .replay_moved = true,
        .teacher = .{ .labelled_records = 40, .lookaheads = 6 },
        .networks = networks,
        .offsets = .{ .largest = 0.9, .median = 0.1 },
    };
}

test "startVerdict: each exit with the state after it - a run's own failure kept apart from the machine's" {
    const Case = struct { exit_code: ?u8, state_after: ?RunState, verdict: StartVerdict };
    const cases = [_]Case{
        .{ .exit_code = 0, .state_after = .finished, .verdict = .finished },
        .{ .exit_code = 0, .state_after = .stopped, .verdict = .stopped },
        // A run that ended as asked, its status unread: its limits.
        .{ .exit_code = 0, .state_after = null, .verdict = .finished },
        .{ .exit_code = 1, .state_after = null, .verdict = .refused },
        .{ .exit_code = 4, .state_after = .training, .verdict = .kernels_differ },
        .{ .exit_code = 2, .state_after = .failed_nonfinite, .verdict = .failed_itself },
        .{ .exit_code = 2, .state_after = .failed_tripwire, .verdict = .failed_itself },
        // The device lost while training: the status still says it trains.
        .{ .exit_code = 2, .state_after = .training, .verdict = .failed_machine },
        .{ .exit_code = 2, .state_after = null, .verdict = .failed_machine },
        // An abort on Windows, an access violation's low byte, a signal or the queue's own ending.
        .{ .exit_code = 3, .state_after = .training, .verdict = .failed_machine },
        .{ .exit_code = 5, .state_after = .training, .verdict = .failed_machine },
        .{ .exit_code = null, .state_after = .training, .verdict = .failed_machine },
    };
    for (cases) |case| {
        try expectEqual(case.verdict, startVerdict(case.exit_code, case.state_after));
    }
}

test "Tripwire: a run learning as it should fires none; each miss fires its own, in the table's order" {
    const bars: TripwireBars = .{};
    // Both networks updated and moved, their gradients there.
    const moved = [_]NetworkMotion{
        .{ .name = "the world model", .updated = true, .largest_change = 2e-3, .gradient_norm = 3.0 },
        .{ .name = "the policy", .updated = true, .largest_change = 4e-4, .gradient_norm = 0.05 },
    };
    try expect(firstTripwire(healthyTripwireReading(&moved), bars) == null);
    // Each miss alone, and what fires.
    var still: TripwireReading = healthyTripwireReading(&moved);
    still.replay_moved = false;
    try expectEqual(Tripwire.replay_still, firstTripwire(still, bars).?.tripwire);
    var unlabelled: TripwireReading = healthyTripwireReading(&moved);
    unlabelled.teacher = .{ .labelled_records = 0, .lookaheads = 6 };
    try expectEqual(Tripwire.labels_absent, firstTripwire(unlabelled, bars).?.tripwire);
    var unrecorded: TripwireReading = healthyTripwireReading(&moved);
    unrecorded.teacher = .{ .labelled_records = 40, .lookaheads = 0 };
    try expectEqual(Tripwire.lookaheads_absent, firstTripwire(unrecorded, bars).?.tripwire);
    var vanished_gradient: [moved.len]NetworkMotion = moved;
    vanished_gradient[1].gradient_norm = 0;
    const vanished: TripwireReading = healthyTripwireReading(&vanished_gradient);
    const vanished_fired: TripwireFired = firstTripwire(vanished, bars).?;
    try expectEqual(Tripwire.gradient_vanished, vanished_fired.tripwire);
    try expectEqualStrings("the policy", vanished_fired.network);
    var dead: TripwireReading = healthyTripwireReading(&moved);
    dead.offsets = .{ .largest = 0, .median = 0 };
    try expectEqual(Tripwire.offsets_dead, firstTripwire(dead, bars).?.tripwire);
    // A scale of almost nothing: offsets of a billionth of a radian are no action either.
    var faint: TripwireReading = healthyTripwireReading(&moved);
    faint.offsets = .{ .largest = 1e-9, .median = 1e-10 };
    try expectEqual(Tripwire.offsets_dead, firstTripwire(faint, bars).?.tripwire);
    var saturated: TripwireReading = healthyTripwireReading(&moved);
    saturated.offsets = .{ .largest = 9, .median = 2 };
    try expectEqual(Tripwire.offsets_saturated, firstTripwire(saturated, bars).?.tripwire);
    // A NaN fails its bar.
    var not_a_number_gradient: [moved.len]NetworkMotion = moved;
    not_a_number_gradient[0].gradient_norm = nan(f32);
    const not_a_number: TripwireReading = healthyTripwireReading(&not_a_number_gradient);
    try expectEqual(Tripwire.gradient_vanished, firstTripwire(not_a_number, bars).?.tripwire);
    // Without a teacher, nothing is asked of one; a part not measured is not read.
    var unmeasured_gradient: [moved.len]NetworkMotion = moved;
    unmeasured_gradient[0].gradient_norm = null;
    var untaught: TripwireReading = healthyTripwireReading(&unmeasured_gradient);
    untaught.teacher = null;
    untaught.offsets = null;
    try expect(firstTripwire(untaught, bars) == null);
    // The first in the order wins: a still replay before a vanished gradient.
    var both: TripwireReading = vanished;
    both.replay_moved = false;
    try expectEqual(Tripwire.replay_still, firstTripwire(both, bars).?.tripwire);
}

test "Tripwire: a network updated and unmoved is named; one not yet updated is not judged, nor its gradient" {
    const bars: TripwireBars = .{};
    // A rate of almost nothing: the critic's weights moved by less than the floor.
    const frozen_critic = [_]NetworkMotion{
        .{ .name = "the world model", .updated = true, .largest_change = 2e-3 },
        .{ .name = "the critic", .updated = true, .largest_change = 1e-9 },
    };
    const fired: TripwireFired = firstTripwire(healthyTripwireReading(&frozen_critic), bars).?;
    try expectEqual(Tripwire.weights_unmoved, fired.tripwire);
    try expectEqualStrings("the critic", fired.network);
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    try expectEqualStrings("weights_unmoved: the critic", try fired.text(arena_state.allocator()));
    // A flow before its first example: no updates, so no motion is asked of it.
    const untrained_flow = [_]NetworkMotion{
        .{ .name = "the world model", .updated = true, .largest_change = 2e-3 },
        .{ .name = "the flow", .updated = false, .largest_change = 0 },
    };
    try expect(firstTripwire(healthyTripwireReading(&untrained_flow), bars) == null);
    // A policy waiting out the world model's updates alone: its clipped optimiser has measured no gradient yet, and
    // the length it holds is the zero it started at - neither its weights nor that length is judged.
    const waiting_policy = [_]NetworkMotion{
        .{ .name = "the world model", .updated = true, .largest_change = 2e-3, .gradient_norm = 3.0 },
        .{ .name = "the policy", .updated = false, .largest_change = 0, .gradient_norm = 0 },
    };
    try expect(firstTripwire(healthyTripwireReading(&waiting_policy), bars) == null);
}

test "Tripwire: the weights' largest change, and the offsets' largest and median magnitudes" {
    const before = [_]f32{ 0.1, -0.2, 0.3, 0.0 };
    const after = [_]f32{ 0.1, -0.25, 0.31, 0.0 };
    try expectApproxEqAbs(@as(f32, 0.05), largestChange(&before, &after), 1e-6);
    try expectEqual(@as(f32, 0), largestChange(&before, &before));
    // Five offsets: the median is the middle magnitude; four: the upper of the two middle ones.
    const offsets = [_]f32{ -0.4, 0.1, 0.05, -2.0, 0.2 };
    var scratch: [offsets.len]f32 = undefined;
    const magnitudes: OffsetMagnitudes = offsetMagnitudes(&offsets, &scratch);
    try expectEqual(@as(f32, 2.0), magnitudes.largest);
    try expectEqual(@as(f32, 0.2), magnitudes.median);
    const even = [_]f32{ 0.3, -0.1, 0.2, 0.4 };
    var even_scratch: [even.len]f32 = undefined;
    try expectEqual(@as(f32, 0.3), offsetMagnitudes(&even, &even_scratch).median);
}

test "RunLog: a line written reads back as written; the header and a stranger's line do not" {
    var log: ArrayList(u8) = .empty;
    defer log.deinit(testing_allocator);
    const stats: ppo_track.Stats = .{
        .decisions = 64,
        .steps = 1024,
        .mean_reward = 0.25,
        .episodes = 2,
        .mean_episode = 70,
        .exposure = 1000,
        .failures = 3,
        .assist = 0.5,
    };
    try RunLog.appendLine(testing_allocator, &log, 7, 1.5, stats);
    const line_text: []const u8 = trimEnd(u8, log.items, "\n");
    const line: RunLog.Line = RunLog.parseLine(line_text).?;
    try expectEqual(@as(u64, 7), line.batch);
    try expectEqual(@as(f32, 1.5), line.training_minutes);
    try expectEqual(@as(u64, 1024), line.steps);
    try expectEqual(@as(u64, 1000), line.steps_watched);
    try expectEqual(@as(u32, 3), line.failures);
    try expectEqual(@as(f32, 0.25), line.mean_reward);
    try expectEqual(@as(u32, 2), line.episodes);
    try expectEqual(@as(f32, 70), line.mean_episode_steps);
    try expectEqual(@as(f32, 0.5), line.assist);
    const header_line: []const u8 = trimEnd(u8, RunLog.header, "\n");
    try expect(RunLog.parseLine(header_line) == null);
    try expect(RunLog.parseLine("7,1.5,1024") == null);
    try expect(RunLog.parseLine("7,1.5,1024,1000,3,0.25,2,70,0.5,extra") == null);
}

test "JudgeLog: a judgement written reads back as itself; the header and a line too long are no judgement" {
    const gpa: Allocator = testing_allocator;
    var log: ArrayList(u8) = .empty;
    defer log.deinit(gpa);
    const judgement: robot_track.Judgement = .{
        .starts = 120,
        .failures = 37,
        .reached_end = 83,
        .watched_steps = 345_678,
        .reward_sum = 123_456.789,
        .frame_time = 1.0 / 60.0,
        .tracked_steps_squares = 1.234_567_890_123e9,
        .failed_starts_steps = 4321.5,
        .tracked_share_sum = 97.123_456_789,
        .tracked_share_squares = 85.987_654_321,
        .quality = .{
            .steps = 3_456,
            .body_position_error_sum = 0.123_456_789,
            .body_rotation_error_sum = 2.718_281_828,
            .joint_error_sum = 31.415_926_5,
            .foot_steps = 13_824,
            .contacts_agreeing = 10_001,
            .slip_speed_sum = 456.789,
            .penetration_sum = 0.000_123_4,
        },
    };
    try log.appendSlice(gpa, JudgeLog.header);
    try JudgeLog.appendLine(gpa, &log, 4200, 4175, 61.5, "get-up", judgement);
    var lines: std.mem.SplitIterator(u8, .scalar) = splitScalar(u8, log.items, '\n');
    const header_line: []const u8 = lines.next().?;
    try expectEqual(@as(?JudgeLog.Line, null), JudgeLog.parseLine(header_line));
    const judgement_line: []const u8 = lines.next().?;
    const read: JudgeLog.Line = JudgeLog.parseLine(judgement_line).?;
    try expectEqual(@as(u64, 4200), read.batch);
    try expectEqual(@as(u64, 4175), read.iteration);
    try expectEqual(@as(f32, 61.5), read.training_minutes);
    try expectEqualStrings("get-up", read.clip);
    try expect(std.meta.eql(judgement, read.judgement));
    // Its measures, from the line read back, are the judgement's own.
    try expectEqual(judgement.meanTimeToFailureError(), read.judgement.meanTimeToFailureError());
    var too_long: [512]u8 = undefined;
    const longer_line: []const u8 = try bufPrint(&too_long, "{s},7", .{judgement_line});
    try expectEqual(@as(?JudgeLog.Line, null), JudgeLog.parseLine(longer_line));
}

test "RunCurve: a point per batch, the window's time to failure, none where nothing failed" {
    const log_text: []const u8 = RunLog.header ++
        "1,0.10,600,600,0,0.3,1,600.0,1.0\n" ++
        "2,0.20,600,600,1,0.3,1,600.0,1.0\n" ++
        "3,0.30,600,600,2,0.3,2,300.0,1.0\n";
    var curve: RunCurve = .{};
    defer curve.deinit(testing_allocator);
    try curve.readMore(testing_allocator, log_text, 60);
    try expectEqual(@as(usize, 3), curve.points.items.len);
    try expect(curve.points.items[0].seconds_to_failure == null);
    try expectApproxEqAbs(@as(f32, 20), curve.points.items[1].seconds_to_failure.?, 1e-4);
    try expectApproxEqAbs(@as(f32, 10), curve.points.items[2].seconds_to_failure.?, 1e-4);
    try expectEqual(@as(f32, 0.30), curve.points.items[2].training_minutes);
    // A PPO log has no iteration column: its iteration is its batch.
    try expectEqual(@as(u64, 3), curve.points.items[2].iteration);
    try expectEqual(@as(usize, 0), curve.skipped_lines);
}

test "RunCurve: a line still being written waits; a shorter log is read again; a stranger's line is skipped" {
    var curve: RunCurve = .{};
    defer curve.deinit(testing_allocator);
    // The header alone: no points.
    try curve.readMore(testing_allocator, RunLog.header, 60);
    try expectEqual(@as(usize, 0), curve.points.items.len);
    // A last line without its newline waits; once its newline is there, it is read - and only once.
    const partial: []const u8 = RunLog.header ++ "1,0.10,600,600,1,0.3,1,600.0,1.0\n2,0.20,600";
    try curve.readMore(testing_allocator, partial, 60);
    try expectEqual(@as(usize, 1), curve.points.items.len);
    const whole: []const u8 = RunLog.header ++ "1,0.10,600,600,1,0.3,1,600.0,1.0\n2,0.20,600,600,1,0.3,1,600.0,1.0\n";
    try curve.readMore(testing_allocator, whole, 60);
    try expectEqual(@as(usize, 2), curve.points.items.len);
    try expectEqual(@as(u64, 2), curve.points.items[1].trained_units);
    // A shorter log - the run carried on from an earlier save - is read again from its start.
    const shorter: []const u8 = RunLog.header ++ "1,0.10,600,600,1,0.3,1,600.0,1.0\n";
    try curve.readMore(testing_allocator, shorter, 60);
    try expectEqual(@as(usize, 1), curve.points.items.len);
    // A line that is not the log's is skipped, and counted.
    const with_stranger: []const u8 = shorter ++ "not,a,batch\n";
    try curve.readMore(testing_allocator, with_stranger, 60);
    try expectEqual(@as(usize, 1), curve.points.items.len);
    try expectEqual(@as(usize, 1), curve.skipped_lines);
}

test "RunCurve: a SuperTrack log is read by its columns' names, its window in rounds; an unknown header gives nothing" {
    // SuperTrack's columns are not PPO's - the counts sit in other places - and the curve finds them by name.
    var log: ArrayList(u8) = .empty;
    defer log.deinit(testing_allocator);
    try log.appendSlice(testing_allocator, SuperTrackLog.header);
    try SuperTrackLog.appendLine(testing_allocator, &log, .{
        .round = 1,
        .training_minutes = 0.10,
        .steps_watched = 600,
        .failures = 0,
        .world_updates = 1,
        .policy_updates = 0,
    });
    // The second round the first of training: the warm-up's round has no iteration.
    try SuperTrackLog.appendLine(testing_allocator, &log, .{
        .round = 2,
        .training_minutes = 0.20,
        .iteration = 1,
        .steps_watched = 600,
        .failures = 1,
        .world_updates = 2,
        .policy_updates = 1,
    });
    var curve: RunCurve = .{};
    defer curve.deinit(testing_allocator);
    try curve.readMore(testing_allocator, log.items, 60);
    try expectEqual(@as(usize, 2), curve.points.items.len);
    try expectEqual(@as(u64, 2), curve.points.items[1].trained_units);
    try expectEqual(@as(u64, 0), curve.points.items[0].iteration);
    try expectEqual(@as(u64, 1), curve.points.items[1].iteration);
    try expectEqual(@as(f32, 0.20), curve.points.items[1].training_minutes);
    try expectApproxEqAbs(@as(f32, 20), curve.points.items[1].seconds_to_failure.?, 1e-4);
    try expectEqual(SuperTrackLog.window_rounds, curve.columns.?.window_lines);
    // A log whose header names no column the curve knows: every line skipped, no point.
    var stranger: RunCurve = .{};
    defer stranger.deinit(testing_allocator);
    try stranger.readMore(testing_allocator, "step,loss\n1,0.5\n", 60);
    try expectEqual(@as(usize, 0), stranger.points.items.len);
    try expectEqual(@as(usize, 2), stranger.skipped_lines);
}

test "RunLog: a batch's line has a value for every column of the header" {
    var log: ArrayList(u8) = .empty;
    defer log.deinit(testing_allocator);
    try log.appendSlice(testing_allocator, RunLog.header);
    const stats: ppo_track.Stats = .{
        .decisions = 64,
        .steps = 1024,
        .mean_reward = 0.25,
        .episodes = 2,
        .mean_episode = 70,
    };
    try RunLog.appendLine(testing_allocator, &log, 3, 1.5, stats);
    var lines = splitScalar(u8, trimEnd(u8, log.items, "\n"), '\n');
    const header_line: []const u8 = lines.next().?;
    const batch_line: []const u8 = lines.next().?;
    const header_columns: usize = std.mem.count(u8, header_line, ",") + 1;
    const batch_columns: usize = std.mem.count(u8, batch_line, ",") + 1;
    try expectEqual(header_columns, batch_columns);
    try expect(startsWith(u8, batch_line, "3,1.50,1024,"));
}

// ---- The report of a set of runs ----
//
// A NIGHT's RUNS SIDE BY SIDE (`geno_trainer --report=<runs folder>`). A night - or an afternoon - is a set of runs
// that differ from a control in one thing each, and its question is read off them together: did the control learn,
// what did each part add, and was that more than the noise between two runs of one recipe. The report reads the files
// every run folder holds - the run's parameters, its status, its log, its judgements and its recovery probes, and its
// kernels' times where it timed them - and writes, for the set:
//
//   * a line per run: its state, its minutes and rounds, a round's time, the iteration its phase 2 began at;
//   * THE TRAINING BY ITERATION - the report's verdict where the judge saturates: each run's own failures between the
//     judge's iterations, its characters' every decision, marked against the control's in the same bin by the
//     failure rates, beyond the repeats' gap and the counts' errors (`TrainingBin`);
//   * the judge's verdict on each run, its clips' starts pooled, beside the servo's on the same starts, and against the
//     control AT THE SAME ITERATION - the last both were judged at: the difference in judged failure rate - failures a
//     second, the time to failure read the other way up (`AgainstControl`) - measured by two yardsticks - the
//     control's repeats at other seeds (the noise of one recipe run twice) and the two judgements' standard errors
//     together (the noise of the judge's starts). A difference inside either is noise;
//   * the judge by iteration: every run's pooled time to failure at every iteration judged, each marked against the
//     control's at that iteration - the runs' learning curves, compared row by row (the dip, the crossing of the
//     servo, the slope), not only at their ends;
//   * the recovery probe by iteration: the pushes each policy stayed up through, at each push speed, as counts;
//   * each clip's verdict, run by run, at the control's last judgement;
//   * at each run's end, where its learning stood: the world model's loss and its gate's readings, the policy's losses,
//     the imagined root's drift;
//   * the device's time by kernel, for a run that timed every dispatch.
//
// The control is the run named so, or the first in the folder's order; its repeats are the runs whose recipe is the
// control's but for the seed - found by comparing the recipes, not their names. Runs are compared by iteration - a
// PPO run's batches, a SuperTrack run's rounds of training (`JudgeSchedule`) - never by minutes: two runs of a night
// share a GPU but not a speed, and a run planning through its world model takes longer a round than one that does
// not. A run started again after a failure judges an iteration again; its later judgement of each clip stands.

/// A RUN's LOG READ AS A TABLE (the report's): the columns as its header names them, and each line's numbers - every
/// column of a run's log is a number. A line that is not numbers throughout, or not as long as the header, is skipped.
/// Read by name, so a log written by an older trainer, with fewer columns, reads as far as it goes. Memory: the names
/// point into the text; the rows are in `arena`.
pub const NumberTable = struct {
    names: []const []const u8 = &.{},
    rows: []const []const f64 = &.{},

    /// The table of the log `text`: its first line the header.
    pub fn read(arena: Allocator, text: []const u8) !NumberTable {
        var lines: std.mem.SplitIterator(u8, .scalar) = splitScalar(u8, text, '\n');
        const header_line: []const u8 = lines.next() orelse return .{};
        var names: ArrayList([]const u8) = .empty;
        var header_names: std.mem.SplitIterator(u8, .scalar) = splitScalar(u8, header_line, ',');
        while (header_names.next()) |name| {
            try names.append(arena, name);
        }
        var rows: ArrayList([]const f64) = .empty;
        while (lines.next()) |line_text| {
            const row: []f64 = try arena.alloc(f64, names.items.len);
            if (!readNumbers(line_text, row)) {
                continue;
            }
            try rows.append(arena, row);
        }
        const table: NumberTable = .{ .names = names.items, .rows = rows.items };
        return table;
    }

    /// Whether `line_text` is exactly `numbers.len` numbers, written into `numbers`.
    fn readNumbers(line_text: []const u8, numbers: []f64) bool {
        var values: std.mem.SplitIterator(u8, .scalar) = splitScalar(u8, line_text, ',');
        var count: usize = 0;
        while (values.next()) |value| {
            if (count == numbers.len) {
                return false;
            }
            numbers[count] = parseFloat(f64, value) catch return false;
            count += 1;
        }
        return count == numbers.len;
    }

    /// Where the column `name` is, or null when the header has none.
    pub fn columnOf(table: *const NumberTable, name: []const u8) ?usize {
        for (table.names, 0..) |column_name, column| {
            if (eql(u8, column_name, name)) {
                return column;
            }
        }
        return null;
    }

    /// The column `name`'s number on row `row`, or null when the header has no such column.
    pub fn numberAt(table: *const NumberTable, row: usize, name: []const u8) ?f64 {
        const column: usize = table.columnOf(name) orelse return null;
        return table.rows[row][column];
    }

    /// The column `name`'s numbers summed over every row; 0 when the header has no such column.
    pub fn sumOf(table: *const NumberTable, name: []const u8) f64 {
        const column: usize = table.columnOf(name) orelse return 0;
        var sum: f64 = 0;
        for (table.rows) |row| {
            sum += row[column];
        }
        return sum;
    }
};

/// Whether a table's column `name` is a TIME on the wall clock, never the same twice: `unix_seconds`, every column in
/// milliseconds (`..._ms`), and the kinematic flow's phase minutes (`minutes`, `FlowLog`). The run's own clock -
/// `training_minutes`, `active_minutes` - is not one: on the clock by rounds (`GenoControls.minutes_a_round`) it counts
/// rounds, and two runs on the wall clock are not expected to share their digits anyway.
pub fn isTimeColumn(name: []const u8) bool {
    if (eql(u8, name, "unix_seconds")) {
        return true;
    }
    if (eql(u8, name, "minutes")) {
        return true;
    }
    return endsWith(u8, name, "_ms");
}

/// WHERE TWO TABLES PART (`DigitsComparison`): the first field that differs, by its row - from 1, the header not
/// counted - and its column, from 0; the whole row as the first table writes it, to name it by (`rowName`); and the
/// two fields, as written - empty where a row ends before the column. Memory: the texts point into the two tables'.
pub const DigitsDifference = struct {
    row: usize,
    column: usize,
    row_text: []const u8,
    first: []const u8,
    second: []const u8,
};

/// TWO RUNS' DIGITS SIDE BY SIDE (`geno_trainer --compare`): one table of numbers (`RunFile.isDigitsTable`) as two runs
/// wrote it, compared field by field as text - the same number written the same way - but the columns that are times
/// (`isTimeColumn`). Two runs of one recipe and one seed, on the clock by rounds, on a machine that computes
/// repeatably, write the same tables: the first field that differs is where they parted. The rows compared are those
/// both tables hold - two runs stopped on the wall clock end at different rounds; tables whose headers differ are not
/// compared at all.
pub const DigitsComparison = struct {
    /// The header's columns, and how many of them are times, left out.
    columns: usize = 0,
    time_columns: usize = 0,
    /// Each table's rows, the header not counted (empty lines are not rows), and how many were compared: the fewer.
    first_rows: usize = 0,
    second_rows: usize = 0,
    rows_compared: usize = 0,
    /// The headers' first column that differs - then no row is compared - or null.
    header_difference: ?usize = null,
    /// The first field that differs, or null.
    difference: ?DigitsDifference = null,

    /// The comparison of the tables `first_text` and `second_text`, each with its header on its first line.
    pub fn compare(first_text: []const u8, second_text: []const u8) DigitsComparison {
        var comparison: DigitsComparison = .{};
        var first_lines: std.mem.SplitIterator(u8, .scalar) = splitScalar(u8, first_text, '\n');
        var second_lines: std.mem.SplitIterator(u8, .scalar) = splitScalar(u8, second_text, '\n');
        const header: []const u8 = first_lines.next() orelse "";
        const second_header: []const u8 = second_lines.next() orelse "";
        // The headers, column by column: the same names in the same order, or nothing is compared.
        var names: std.mem.SplitIterator(u8, .scalar) = splitScalar(u8, header, ',');
        var second_names: std.mem.SplitIterator(u8, .scalar) = splitScalar(u8, second_header, ',');
        while (true) : (comparison.columns += 1) {
            const name: ?[]const u8 = names.next();
            const second_name: ?[]const u8 = second_names.next();
            if (name == null and second_name == null) {
                break;
            }
            const both_named: bool = name != null and second_name != null;
            if (!both_named or !eql(u8, name.?, second_name.?)) {
                comparison.header_difference = comparison.columns;
                return comparison;
            }
            if (isTimeColumn(name.?)) {
                comparison.time_columns += 1;
            }
        }
        // The rows both hold, in step; then whichever table is longer is counted to its end.
        while (true) {
            const first_line: ?[]const u8 = nextRow(&first_lines);
            const second_line: ?[]const u8 = nextRow(&second_lines);
            if (first_line == null and second_line == null) {
                return comparison;
            }
            if (first_line != null) {
                comparison.first_rows += 1;
            }
            if (second_line != null) {
                comparison.second_rows += 1;
            }
            const both_rows: bool = first_line != null and second_line != null;
            if (!both_rows) {
                continue;
            }
            comparison.rows_compared += 1;
            if (comparison.difference != null) {
                continue;
            }
            var parted: DigitsDifference = rowDifference(header, first_line.?, second_line.?) orelse continue;
            parted.row = comparison.rows_compared;
            comparison.difference = parted;
        }
    }

    /// Whether the two tables share every digit they were compared on: the same header, and no field apart.
    pub fn isSame(comparison: *const DigitsComparison) bool {
        return comparison.header_difference == null and comparison.difference == null;
    }

    /// The next line that is not empty - a table's last line ends in a newline - or null at the table's end.
    fn nextRow(lines: *std.mem.SplitIterator(u8, .scalar)) ?[]const u8 {
        while (lines.next()) |line| {
            if (line.len > 0) {
                return line;
            }
        }
        return null;
    }

    /// The first field of two rows that differs, the time columns of `header` left out - its column, its row's label
    /// and the two fields, the row's number left for the caller - or null when every other field is the same text.
    /// A field one row lacks and the other has differs; one both lack does not.
    fn rowDifference(
        header: []const u8,
        first_line: []const u8,
        second_line: []const u8,
    ) ?DigitsDifference {
        var names: std.mem.SplitIterator(u8, .scalar) = splitScalar(u8, header, ',');
        var first_fields: std.mem.SplitIterator(u8, .scalar) = splitScalar(u8, first_line, ',');
        var second_fields: std.mem.SplitIterator(u8, .scalar) = splitScalar(u8, second_line, ',');
        var column: usize = 0;
        while (true) : (column += 1) {
            const name: ?[]const u8 = names.next();
            const first_field: ?[]const u8 = first_fields.next();
            const second_field: ?[]const u8 = second_fields.next();
            if (name == null and first_field == null and second_field == null) {
                return null;
            }
            const is_time: bool = if (name) |known| isTimeColumn(known) else false;
            if (is_time) {
                continue;
            }
            const both_lack: bool = first_field == null and second_field == null;
            const both_have: bool = first_field != null and second_field != null;
            const both_same: bool = both_have and eql(u8, first_field.?, second_field.?);
            if (both_lack or both_same) {
                continue;
            }
            const parted: DigitsDifference = .{
                .row = 0,
                .column = column,
                .row_text = first_line,
                .first = first_field orelse "",
                .second = second_field orelse "",
            };
            return parted;
        }
    }

    /// A ROW's NAME, for a person to find it by: its first column - the round, the batch, the rollout - then each
    /// column among the next four whose field is a word rather than a number - the clip, the kind of start - each
    /// as its header's name and the row's field: "batch 2, clip dance, kind on_reference". `header` is the table's
    /// first line, without its newline. Memory: in `arena`.
    pub fn rowName(
        arena: Allocator,
        header: []const u8,
        row_text: []const u8,
    ) ![]const u8 {
        const named_columns: usize = 5;
        var name: ArrayList(u8) = .empty;
        var names: std.mem.SplitIterator(u8, .scalar) = splitScalar(u8, header, ',');
        var fields: std.mem.SplitIterator(u8, .scalar) = splitScalar(u8, row_text, ',');
        for (0..named_columns) |column| {
            const column_name: []const u8 = names.next() orelse break;
            const field: []const u8 = fields.next() orelse break;
            const is_number: bool = if (parseFloat(f64, field)) |_| true else |_| false;
            const names_the_row: bool = column == 0 or !is_number;
            if (!names_the_row) {
                continue;
            }
            if (name.items.len > 0) {
                try name.appendSlice(arena, ", ");
            }
            try name.appendSlice(arena, column_name);
            try name.append(arena, ' ');
            try name.appendSlice(arena, field);
        }
        return name.items;
    }
};

test "DigitsComparison: the same but the times, the first field apart named, the rows both hold, a header apart" {
    // Two logs of three rounds, apart only in their times: the same, the two time columns left out.
    const header: []const u8 = "iteration,unix_seconds,loss,acting_ms\n";
    const first_log: []const u8 = header ++ "1,1700000000,0.5,12\n2,1700000060,0.25,11\n3,1700000120,0.125,13\n";
    const second_log: []const u8 = header ++ "1,1800000000,0.5,40\n2,1800000090,0.25,41\n3,1800000150,0.125,39\n";
    const same: DigitsComparison = .compare(first_log, second_log);
    try expect(same.isSame());
    try expectEqual(@as(usize, 4), same.columns);
    try expectEqual(@as(usize, 2), same.time_columns);
    try expectEqual(@as(usize, 3), same.rows_compared);
    // Apart from the second round on: the first field apart named by its row, its column and the row's label - the
    // later difference not reported.
    const parted_log: []const u8 = header ++ "1,1800000000,0.5,40\n2,1800000090,0.2501,41\n3,1800000150,0.126,39\n";
    const parted: DigitsComparison = .compare(first_log, parted_log);
    try expect(!parted.isSame());
    const where: DigitsDifference = parted.difference orelse return error.NoDifference;
    try expectEqual(@as(usize, 2), where.row);
    try expectEqual(@as(usize, 2), where.column);
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    const header_line: []const u8 = header[0 .. header.len - 1];
    try expectEqualStrings("iteration 2", try DigitsComparison.rowName(arena, header_line, where.row_text));
    // A judge's row is named by its batch and its clip; numbers past the first column do not name it.
    const judge_header: []const u8 = "batch,iteration,training_minutes,clip,starts,failures";
    const judge_row_name: []const u8 = try DigitsComparison.rowName(arena, judge_header, "2,1,0.5,dance,1,1");
    try expectEqualStrings("batch 2, clip dance", judge_row_name);
    try expectEqualStrings("0.25", where.first);
    try expectEqualStrings("0.2501", where.second);
    // One run stopped a round earlier: the rows both hold compared, and the same over them.
    const shorter_log: []const u8 = header ++ "1,1800000000,0.5,40\n2,1800000090,0.25,41\n";
    const shorter: DigitsComparison = .compare(first_log, shorter_log);
    try expect(shorter.isSame());
    try expectEqual(@as(usize, 3), shorter.first_rows);
    try expectEqual(@as(usize, 2), shorter.second_rows);
    try expectEqual(@as(usize, 2), shorter.rows_compared);
    // A row that ends early differs at the first field it lacks.
    const cut_log: []const u8 = header ++ "1,1800000000\n";
    const cut: DigitsComparison = .compare(first_log, cut_log);
    const cut_where: DigitsDifference = cut.difference orelse return error.NoDifference;
    try expectEqual(@as(usize, 2), cut_where.column);
    try expectEqualStrings("", cut_where.second);
    // Headers apart - a column renamed: nothing compared.
    const renamed_log: []const u8 = "iteration,unix_seconds,world_loss,acting_ms\n1,1800000000,0.5,40\n";
    const renamed: DigitsComparison = .compare(first_log, renamed_log);
    try expectEqual(@as(?usize, 2), renamed.header_difference);
    try expectEqual(@as(usize, 0), renamed.rows_compared);
    // The run's own clock is compared; the flow phase's minutes are not.
    try expect(!isTimeColumn("training_minutes"));
    try expect(isTimeColumn("minutes"));
    try expect(isTimeColumn("judging_ms"));
}

/// SEVERAL JUDGEMENTS AS ONE (the report's "all clips"): every count and sum added - each clip's starts kept as starts
/// of their own - so that the pooled time to failure, and its standard error, are those of every start together. The
/// judgements must share their step's length (`robot_track.Judgement.frame_time`), as one run's judgements of one
/// policy do.
pub fn pooledJudgement(judgements: []const robot_track.Judgement) robot_track.Judgement {
    var pooled: robot_track.Judgement = zeroes(robot_track.Judgement);
    for (judgements) |judgement| {
        inline for (@typeInfo(robot_track.Judgement).@"struct".field_names) |field_name| {
            if (comptime eql(u8, field_name, "frame_time")) {
                pooled.frame_time = judgement.frame_time;
            } else if (comptime eql(u8, field_name, "quality")) {
                inline for (@typeInfo(robot_track.QualitySums).@"struct".field_names) |quality_field_name| {
                    @field(pooled.quality, quality_field_name) += @field(judgement.quality, quality_field_name);
                }
            } else {
                @field(pooled, field_name) += @field(judgement, field_name);
            }
        }
    }
    return pooled;
}

/// What a run folder holds for the report (`ReportRun.read`): its name, and each file's text - null where the folder
/// has none. `run.zon` and `status.zon` end in a zero, as their parsers read them.
pub const ReportTexts = struct {
    /// THE FLOW's GET-UP PROBES' FILES (`FlowGetUpsLog`), as the report lists them: from the takes' lying frames, from
    /// simulated falls, from the lying frames prepared at their window's edge - each free, then asked to rise - with
    /// the label each line of the report's table carries.
    pub const getup_probe_files = [_]RunFile{
        .flow_getups,
        .flow_getups_asked,
        .flow_fall_getups,
        .flow_fall_getups_asked,
        .flow_edge_getups,
        .flow_edge_getups_asked,
    };
    pub const getup_probe_labels = [getup_probe_files.len][]const u8{
        "lying",
        "lying, asked",
        "falls",
        "falls, asked",
        "edge",
        "edge, asked",
    };

    name: []const u8,
    parameters: ?[:0]const u8 = null,
    status: ?[:0]const u8 = null,
    log: ?[]const u8 = null,
    judgements: ?[]const u8 = null,
    recoveries: ?[]const u8 = null,
    /// The student flow's own judgements and probes (`RunFile.student_judgements`, `student_recoveries`): a run
    /// whose learner has a student (`FlowSettings.student`) writes them beside the policy's.
    student_judgements: ?[]const u8 = null,
    student_recoveries: ?[]const u8 = null,
    kernel_times: ?[]const u8 = null,
    /// A kinematic flow's files (`FlowReference`): its log, its measures, its latent's fit, its curve, its branches and
    /// its displays - each null where the run trained no flow.
    flow_log: ?[]const u8 = null,
    flow_measures: ?[]const u8 = null,
    latent_fit: ?[]const u8 = null,
    flow_curve: ?[]const u8 = null,
    flow_branches: ?[]const u8 = null,
    flow_display: ?[]const u8 = null,
    flow_clips: ?[]const u8 = null,
    /// The flow's get-up probes, in `getup_probe_files`'s order - each null where the run's flow wrote none.
    flow_getup_probes: [getup_probe_files.len]?[]const u8 = @splat(null),
    /// The returns' probe's lines (`RunFile.returns`, `ReturnLog`): null where the run probed none.
    returns: ?[]const u8 = null,
};

/// The field `index` (from 0) of the comma-separated `line`, or null where it has fewer.
fn csvField(line: []const u8, index: usize) ?[]const u8 {
    var fields: std.mem.SplitIterator(u8, .scalar) = splitScalar(u8, line, ',');
    var field_index: usize = 0;
    while (fields.next()) |field| : (field_index += 1) {
        if (field_index == index) {
            return field;
        }
    }
    return null;
}

/// The line of `text` whose first field is `first_field`, its `occurrence`-th (from 0) - or null.
fn csvLineStarting(
    text: []const u8,
    first_field: []const u8,
    occurrence: usize,
) ?[]const u8 {
    var lines: std.mem.SplitIterator(u8, .scalar) = splitScalar(u8, text, '\n');
    var found: usize = 0;
    while (lines.next()) |line| {
        const line_first: []const u8 = csvField(line, 0) orelse continue;
        if (!eql(u8, line_first, first_field)) {
            continue;
        }
        if (found == occurrence) {
            return line;
        }
        found += 1;
    }
    return null;
}

/// How many of `text`'s lines begin with a whole number: a probe's lines, one a rollout, its header and its summing
/// lines (`all`, `takes`) left out.
fn numberedLineCount(text: []const u8) usize {
    var count: usize = 0;
    var lines: std.mem.SplitIterator(u8, .scalar) = splitScalar(u8, text, '\n');
    while (lines.next()) |line| {
        const first: []const u8 = csvField(line, 0) orelse continue;
        _ = parseInt(u32, first, 10) catch continue;
        count += 1;
    }
    return count;
}

/// When a run's phase 2 began (`ReportRun.phaseTwo`), as its log's label share says: 1 through phase 1, which trains
/// the policy on the teacher's labels alone; below 1 from phase 2, as the world model's rollouts are ramped in; 0 all
/// along for a run without phases.
pub const PhaseTwo = union(enum) {
    /// A run without phases: its policy learns through the world model from the first round.
    no_phases,
    /// Phase 1 all run long: the gate never passed, nor a bound came.
    phase_one_throughout,
    /// Phase 2 from this iteration: the round of training whose label share first fell below 1.
    began_at_iteration: u64,
};

/// What a clip's "/whole" line adds to its name: SuperMimic's evaluation of the clip, one start from its first frame.
const whole_clip_suffix: []const u8 = "/whole";

/// A judgement's whole-clip lines together (`ReportRun.wholeReturnAt`).
/// ONE ROW OF THE BAR: BlinkMimic's logs at an iteration - its seed 0, seeds 1 and 2 close at every row - that a run's
/// own numbers are read beside (`RunsReport.writeBar`). The world model's loss in its units at its window's mean step
/// and at its last, step 8; the imagined survival after the horizon; the training episodes' mean length, seconds, and
/// the share of their ends that are terminations; the evaluation's mean normalised return, with the clips of its 40
/// it did not complete.
pub const BarRow = struct {
    iteration: u64,
    world_loss: f32,
    world_loss_last_step: f32,
    survival: f32,
    episode_seconds: f32,
    falls_share: f32,
    normalised_return: f32,
    clips_failing: u32,
};

pub const WholeReturn = struct {
    return_sum: f32 = 0,
    clips: usize = 0,
    completed: usize = 0,

    pub fn meanReturn(whole: WholeReturn) f32 {
        return whole.return_sum / float(@max(whole.clips, 1));
    }
};

/// A RUN AGAINST THE CONTROL (`RunsReport`), by the pooled judged FAILURE RATE - failures a second watched, the time
/// to failure read the other way up (`robot_track.Judgement.failureRate`). The report shows how far the times to
/// failure differ; the verdict reads the rates' difference, against two yardsticks: the control's repeats' largest gap
/// from it in rate, and the two judgements' standard errors combined, sqrt(se_run^2 + se_control^2). Beyond twice the
/// standard errors and beyond the repeats' gap, a difference - fewer failures a second, longer; more, shorter - and
/// inside either, noise: two seeds of one recipe, or two draws of the judge's starts, could give as much.
///
/// WHY THE RATES. A controller that almost never fails has a time to failure that is a ratio over a handful of
/// failures: a control that fails once in 500 s of its starts reads 500 s with an error as large, and every run
/// beside it - one failing twice a second too - is inside that error. Its rate, 0.002 a second, has an error of the
/// same small size (`robot_track.Judgement.failureRateError`), and a run failing twice a second is far beyond it.
pub const AgainstControl = struct {
    /// The run's time to failure less the control's: what the report shows beside the verdict.
    difference_seconds: f32,
    /// The run's failure rate less the control's, failures a second: what the verdict reads - below zero, fewer.
    rate_difference: f32,
    repeats_gap_rate: ?f32,
    standard_error_rate: ?f32,

    pub const Verdict = enum { longer, shorter, within_noise };

    pub fn verdict(against: AgainstControl) Verdict {
        const error_bar: f32 = if (against.standard_error_rate) |standard_error| 2 * standard_error else 0;
        const gap_bar: f32 = against.repeats_gap_rate orelse 0;
        const bar: f32 = @max(error_bar, gap_bar);
        if (against.rate_difference < -bar) {
            return .longer;
        }
        if (against.rate_difference > bar) {
            return .shorter;
        }
        return .within_noise;
    }

    /// The difference between judgements `run` and `control` (`Judged`), with the repeats' gap in rate.
    pub fn of(run: Judged, control: Judged, repeats_gap_rate: ?f32) AgainstControl {
        const both_errors: ?f32 = if (run.rate_error) |run_error|
            if (control.rate_error) |control_error|
                @sqrt(run_error * run_error + control_error * control_error)
            else
                null
        else
            null;
        const against: AgainstControl = .{
            .difference_seconds = run.seconds - control.seconds,
            .rate_difference = run.rate - control.rate,
            .repeats_gap_rate = repeats_gap_rate,
            .standard_error_rate = both_errors,
        };
        return against;
    }

    /// How far the difference is beyond a yardstick, in its multiples, fewer failures above zero - the report's
    /// columns for the repeats' gap and the errors: null without the yardstick, or one of zero.
    pub fn multiplesOf(against: AgainstControl, yardstick: ?f32) ?f32 {
        const yardstick_rate: f32 = yardstick orelse return null;
        if (!(yardstick_rate > 0)) {
            return null;
        }
        return -against.rate_difference / yardstick_rate;
    }

    /// A judgement as the comparison reads it: its time to failure, its failure rate and the rate's standard error
    /// (`robot_track.Judgement.failureRateError`).
    pub const Judged = struct {
        seconds: f32,
        rate: f32,
        rate_error: ?f32,

        pub fn of(judgement: robot_track.Judgement) Judged {
            return .{
                .seconds = judgement.meanTimeToFailure(),
                .rate = judgement.failureRate(),
                .rate_error = judgement.failureRateError(),
            };
        }
    };
};

/// THE TRAINING's OWN FAILURES IN ONE BIN OF ITERATIONS (`ReportRun.trainingBins`): the seconds its characters were
/// watched for over the bin's rounds - every character's decisions or steps, by the log's count - and the failures
/// among them. The training's own measure, and the report's least noisy: ten thousand decisions a round and more,
/// where the judge watches a few dozen starts and saturates once a policy rarely fails them. Its rate's error is a
/// count's, sqrt(max(n, 1)) over the time watched - failures arriving at random, as the judge's floor is
/// (`robot_track.Judgement.failureRateError`).
pub const TrainingBin = struct {
    watched_seconds: f64 = 0,
    failures: u64 = 0,
    /// The log's lines in the bin: 0, nothing watched there.
    rounds: u64 = 0,

    /// Its time to failure, s - the seconds watched over the failures; null without a failure or a round.
    pub fn secondsToFailure(bin: TrainingBin) ?f32 {
        if (bin.failures == 0 or bin.rounds == 0) {
            return null;
        }
        return @floatCast(bin.watched_seconds / float64(bin.failures));
    }

    /// As the comparison with the control reads it (`AgainstControl`): its failure rate, failures a second, and the
    /// rate's error; its time to failure, or the time watched where nothing failed - a bound from below. Null for a bin
    /// with nothing watched.
    pub fn judged(bin: TrainingBin) ?AgainstControl.Judged {
        if (bin.rounds == 0 or !(bin.watched_seconds > 0)) {
            return null;
        }
        const failure_count: f64 = float64(bin.failures);
        const counted_failures: f64 = @max(failure_count, 1.0);
        const seconds: f64 = bin.watched_seconds / counted_failures;
        const comparison: AgainstControl.Judged = .{
            .seconds = @floatCast(seconds),
            .rate = @floatCast(failure_count / bin.watched_seconds),
            .rate_error = @floatCast(@sqrt(counted_failures) / bin.watched_seconds),
        };
        return comparison;
    }
};

/// THE BINS THE TRAINING's FAILURES ARE COUNTED IN (`RunsReport.writeTraining`): between the judge's iterations, the
/// first from iteration 1 to the first judged, each next one from past an iteration judged to the next one judged
/// - so that each bin's training sits beside the judgement that ends it - and, where a run's log goes past the last
/// iteration judged, an open one after it.
pub const TrainingBins = struct {
    /// The iterations judged, in order, each ending a bin.
    ends: []const u64,
    /// Whether a last bin, after the last iteration judged, holds lines.
    open_end: bool,

    pub fn count(bins: TrainingBins) usize {
        return bins.ends.len + @intFromBool(bins.open_end);
    }

    /// The bin iteration `iteration` falls in; null for iteration 0 - the warm-up's, before any training - and past
    /// the last judged without an open end.
    pub fn binOf(bins: TrainingBins, iteration: u64) ?usize {
        if (iteration == 0) {
            return null;
        }
        for (bins.ends, 0..) |end, index| {
            if (iteration <= end) {
                return index;
            }
        }
        return if (bins.open_end) bins.ends.len else null;
    }

    /// Where a bin runs (`span`): past the iteration `after`, through `through` - null for the open end - as the
    /// report labels it: "0-100", "900-".
    pub const Span = struct {
        after: u64,
        through: ?u64,
    };

    /// Where bin `index` runs.
    pub fn span(bins: TrainingBins, index: usize) Span {
        const bin_span: Span = .{
            .after = if (index == 0) 0 else bins.ends[index - 1],
            .through = if (index < bins.ends.len) bins.ends[index] else null,
        };
        return bin_span;
    }
};

/// ONE RUN AS THE REPORT READS IT (`RunsReport`): its recipe, its status, its log as a table, its judgements' lines and
/// its kernels' times - each empty where its folder has none. Memory: everything in the caller's arena, pointing into
/// the texts it was read from, which must outlive it.
pub const ReportRun = struct {
    name: []const u8,
    /// Its recipe; null when its `run.zon` cannot be read.
    run: ?GenoRun,
    status: ?RunStatus,
    log: NumberTable,
    judgements: []const JudgeLog.Line,
    recoveries: []const RecoveryLog.Line,
    /// The student flow's judgements and probes, as `judgements` and `recoveries` hold the policy's - empty for a run
    /// without a student (`studentView`).
    student_judgements: []const JudgeLog.Line = &.{},
    student_recoveries: []const RecoveryLog.Line = &.{},
    /// `kernel_times.csv` as written - the longest kernel first (`KernelTimeLog`) - or empty.
    kernel_times: []const u8,
    /// The kinematic flow's log and curve as tables, its other files as written - each empty for a run with no flow
    /// (`RunsReport.writeFlows`).
    flow_log: NumberTable = .{},
    flow_curve: NumberTable = .{},
    flow_measures: []const u8 = "",
    latent_fit: []const u8 = "",
    flow_branches: []const u8 = "",
    flow_display: []const u8 = "",
    flow_clips: []const u8 = "",
    /// The flow's get-up probes as written, in `ReportTexts.getup_probe_files`'s order - each empty where none.
    flow_getup_probes: [ReportTexts.getup_probe_files.len][]const u8 = @splat(""),
    /// The returns' probe's lines (`ReturnLog`) - empty where the run probed none.
    returns: []const ReturnLog.Line = &.{},

    /// The run in `texts`. Memory: `gpa` the parsers' working memory, freed before it returns; the run in `arena`.
    pub fn read(gpa: Allocator, arena: Allocator, texts: ReportTexts) !ReportRun {
        var failure: GenoRun.ParseFailure = .{ .description = "" };
        const run: ?GenoRun = if (texts.parameters) |source|
            GenoRun.parse(gpa, arena, source, &failure) catch |err| switch (err) {
                error.ParseZon => null,
                else => return err,
            }
        else
            null;
        const status: ?RunStatus = if (texts.status) |source| RunStatus.parse(gpa, arena, source) else null;
        const log: NumberTable = if (texts.log) |text| try .read(arena, text) else .{};
        const flow_log: NumberTable = if (texts.flow_log) |text| try .read(arena, text) else .{};
        const flow_curve: NumberTable = if (texts.flow_curve) |text| try .read(arena, text) else .{};
        var getup_probes: [ReportTexts.getup_probe_files.len][]const u8 = @splat("");
        for (&getup_probes, texts.flow_getup_probes) |*probe_text, text| {
            probe_text.* = text orelse "";
        }
        const read_run: ReportRun = .{
            .name = texts.name,
            .run = run,
            .status = status,
            .log = log,
            .judgements = try readJudgeLines(arena, texts.judgements),
            .recoveries = try readRecoveryLines(arena, texts.recoveries),
            .student_judgements = try readJudgeLines(arena, texts.student_judgements),
            .student_recoveries = try readRecoveryLines(arena, texts.student_recoveries),
            .kernel_times = texts.kernel_times orelse "",
            .flow_log = flow_log,
            .flow_curve = flow_curve,
            .flow_measures = texts.flow_measures orelse "",
            .latent_fit = texts.latent_fit orelse "",
            .flow_branches = texts.flow_branches orelse "",
            .flow_display = texts.flow_display orelse "",
            .flow_clips = texts.flow_clips orelse "",
            .flow_getup_probes = getup_probes,
            .returns = try readReturnLines(arena, texts.returns),
        };
        return read_run;
    }

    /// The lines of a returns' probe's file (`ReturnLog`), read by the file's own first line (`ReturnLog.fieldsHeld`):
    /// an older file's lines hold the fields it was written with, the rest their defaults. Refused - an error, not an
    /// empty probe - where that line is not the beginning of this build's header: read by position, such a file's
    /// lines would be numbers under other names, or dropped one by one and nothing said (the eighth night's, read by
    /// a build two fields longer, until Dec 6).
    fn readReturnLines(arena: Allocator, text: ?[]const u8) ![]const ReturnLog.Line {
        const file_text: []const u8 = text orelse return &.{};
        var lines: std.mem.SplitIterator(u8, .scalar) = splitScalar(u8, file_text, '\n');
        const file_header: []const u8 = lines.next() orelse return &.{};
        const is_empty: bool = file_header.len == 0;
        if (is_empty) {
            return &.{};
        }
        const fields_held: usize = ReturnLog.fieldsHeld(file_header) orelse return error.ReturnsColumnsUnknown;
        var returns: ArrayList(ReturnLog.Line) = .empty;
        while (lines.next()) |line_text| {
            const line: ReturnLog.Line = ReturnLog.parseLine(line_text, fields_held) orelse continue;
            try returns.append(arena, line);
        }
        return returns.items;
    }

    /// Whether its flow probed its get-ups: any of its probes' files holds text.
    pub fn hasGetUpProbes(self: *const ReportRun) bool {
        for (self.flow_getup_probes) |text| {
            if (text.len > 0) {
                return true;
            }
        }
        return false;
    }

    /// The lines of a judgements' file (`JudgeLog`), its header and any line that does not parse left out; none
    /// without a file. Memory: the lines in `arena`.
    fn readJudgeLines(arena: Allocator, text: ?[]const u8) ![]const JudgeLog.Line {
        const file_text: []const u8 = text orelse return &.{};
        var judgements: ArrayList(JudgeLog.Line) = .empty;
        var lines: std.mem.SplitIterator(u8, .scalar) = splitScalar(u8, file_text, '\n');
        while (lines.next()) |line_text| {
            const line: JudgeLog.Line = JudgeLog.parseLine(line_text) orelse continue;
            try judgements.append(arena, line);
        }
        return judgements.items;
    }

    /// The lines of a probes' file (`RecoveryLog`), as `readJudgeLines` reads a judgements' file.
    fn readRecoveryLines(arena: Allocator, text: ?[]const u8) ![]const RecoveryLog.Line {
        const file_text: []const u8 = text orelse return &.{};
        var recoveries: ArrayList(RecoveryLog.Line) = .empty;
        var lines: std.mem.SplitIterator(u8, .scalar) = splitScalar(u8, file_text, '\n');
        while (lines.next()) |line_text| {
            const line: RecoveryLog.Line = RecoveryLog.parseLine(line_text) orelse continue;
            try recoveries.append(arena, line);
        }
        return recoveries.items;
    }

    /// THE RUN AS ITS STUDENT WAS JUDGED: the run with its student flow's judgements and probes in its policy's place,
    /// so that whatever the report reads of a policy - the pooled judgement, the whole clips' return, the half-way
    /// speed - it reads of the student, at the same iterations, on the same clips and starts. Null for a run without a
    /// student. The student's file holds no servo: the servo's lines are the policy's file's alone.
    pub fn studentView(self: *const ReportRun) ?ReportRun {
        if (self.student_judgements.len == 0) {
            return null;
        }
        var view: ReportRun = self.*;
        view.judgements = self.student_judgements;
        view.recoveries = self.student_recoveries;
        return view;
    }

    /// Its training minutes at its log's last line; 0 before any.
    pub fn minutes(self: *const ReportRun) f32 {
        const row_count: usize = self.log.rows.len;
        if (row_count == 0) {
            return 0;
        }
        const last_minutes: f64 = self.log.numberAt(row_count - 1, "training_minutes") orelse return 0;
        return @floatCast(last_minutes);
    }

    /// A round's mean seconds over the run - its acting, its training and the pauses between rounds (saving, judging)
    /// together: its minutes over its rounds. Null before a round.
    pub fn roundSeconds(self: *const ReportRun) ?f32 {
        const round_count: usize = self.log.rows.len;
        if (round_count == 0) {
            return null;
        }
        return self.minutes() * 60.0 / float(round_count);
    }

    /// The column `name`'s mean over the run's rounds; null without rounds or without the column.
    pub fn meanOf(self: *const ReportRun, name: []const u8) ?f64 {
        const round_count: usize = self.log.rows.len;
        if (round_count == 0) {
            return null;
        }
        _ = self.log.columnOf(name) orelse return null;
        return self.log.sumOf(name) / float64(round_count);
    }

    /// The column `name` at the run's last round; null without rounds or without the column.
    pub fn lastOf(self: *const ReportRun, name: []const u8) ?f64 {
        const round_count: usize = self.log.rows.len;
        if (round_count == 0) {
            return null;
        }
        return self.log.numberAt(round_count - 1, name);
    }

    /// WHEN ITS PHASE 2 BEGAN (`PhaseTwo`): the iteration of the first round whose label share fell below 1, after
    /// rounds at 1 - the phases count rounds of training (`resident.Phases`).
    pub fn phaseTwo(self: *const ReportRun) PhaseTwo {
        const share_column: usize = self.log.columnOf("label_share") orelse return .no_phases;
        const iteration_column: usize = self.log.columnOf("iteration") orelse return .no_phases;
        var has_had_phase_one: bool = false;
        for (self.log.rows) |row| {
            const label_share: f64 = row[share_column];
            const is_phase_one: bool = label_share >= 1;
            if (is_phase_one) {
                has_had_phase_one = true;
                continue;
            }
            if (has_had_phase_one) {
                const iteration: u64 = @trunc(row[iteration_column]);
                return .{ .began_at_iteration = iteration };
            }
        }
        return if (has_had_phase_one) .phase_one_throughout else .no_phases;
    }

    /// The log's column its lines' iterations are read from: a SuperTrack run's `iteration` - its rounds of training -
    /// or, without one, a PPO run's `batch` (`JudgeSchedule`'s counts); null without either.
    fn iterationColumn(self: *const ReportRun) ?usize {
        return self.log.columnOf("iteration") orelse self.log.columnOf("batch");
    }

    /// The last iteration its log reached; 0 before any.
    pub fn lastIteration(self: *const ReportRun) u64 {
        const iteration_column: usize = self.iterationColumn() orelse return 0;
        var last: u64 = 0;
        for (self.log.rows) |row| {
            const iteration: u64 = @trunc(@max(row[iteration_column], 0));
            last = @max(last, iteration);
        }
        return last;
    }

    /// The lines of its log within `window` iterations around `iteration`, as a range of iterations: from `iteration`
    /// less half the window up to, not including, `iteration` plus half.
    fn isAround(row_iteration: u64, iteration: u64, window: u64) bool {
        const half: u64 = window / 2;
        const first: u64 = iteration -| half;
        const end: u64 = iteration + half;
        return row_iteration >= first and row_iteration < end;
    }

    /// The mean of its log's column `name` over the lines within `window` iterations around `iteration` (`isAround`);
    /// null without such lines or without the column.
    pub fn meanAround(
        self: *const ReportRun,
        name: []const u8,
        iteration: u64,
        window: u64,
    ) ?f64 {
        const iteration_column: usize = self.iterationColumn() orelse return null;
        const column: usize = self.log.columnOf(name) orelse return null;
        var sum: f64 = 0;
        var count: usize = 0;
        for (self.log.rows) |row| {
            const row_iteration: u64 = @trunc(@max(row[iteration_column], 0));
            if (!isAround(row_iteration, iteration, window)) {
                continue;
            }
            sum += row[column];
            count += 1;
        }
        if (count == 0) {
            return null;
        }
        return sum / float64(count);
    }

    /// Its training's falls a character-second within `window` iterations around `iteration` (`isAround`): the log's
    /// failures over its decisions or steps watched, counted at `log_steps_per_second`; null without such lines, or
    /// with nothing watched.
    pub fn fallsPerSecondAround(
        self: *const ReportRun,
        iteration: u64,
        window: u64,
        log_steps_per_second: f32,
    ) ?f64 {
        const iteration_column: usize = self.iterationColumn() orelse return null;
        const watched_column: usize = self.log.columnOf("steps_watched") orelse return null;
        const failures_column: usize = self.log.columnOf("failures") orelse return null;
        var watched_seconds: f64 = 0;
        var failures: f64 = 0;
        for (self.log.rows) |row| {
            const row_iteration: u64 = @trunc(@max(row[iteration_column], 0));
            if (!isAround(row_iteration, iteration, window)) {
                continue;
            }
            watched_seconds += row[watched_column] / @as(f64, log_steps_per_second);
            failures += @max(row[failures_column], 0);
        }
        if (!(watched_seconds > 0)) {
            return null;
        }
        return failures / watched_seconds;
    }

    /// THE TRAINING's OWN FAILURES IN EACH OF `bins` (`TrainingBin`): every line of its log at an iteration from 1 -
    /// the rounds before its first round of training, the warm-up's, left out - in the bin its iteration falls in, its
    /// decisions or steps watched counted at `log_steps_per_second` (`GenoRun.logStepsPerSecond`). Memory: in
    /// `arena`.
    pub fn trainingBins(
        self: *const ReportRun,
        arena: Allocator,
        bins: TrainingBins,
        log_steps_per_second: f32,
    ) ![]TrainingBin {
        const counted: []TrainingBin = try arena.alloc(TrainingBin, bins.count());
        @memset(counted, .{});
        const iteration_column: usize = self.iterationColumn() orelse return counted;
        const watched_column: usize = self.log.columnOf("steps_watched") orelse return counted;
        const failures_column: usize = self.log.columnOf("failures") orelse return counted;
        for (self.log.rows) |row| {
            const iteration: u64 = @trunc(@max(row[iteration_column], 0));
            const bin_index: usize = bins.binOf(iteration) orelse continue;
            const bin: *TrainingBin = &counted[bin_index];
            bin.watched_seconds += row[watched_column] / @as(f64, log_steps_per_second);
            bin.failures += @trunc(@max(row[failures_column], 0));
            bin.rounds += 1;
        }
        return counted;
    }

    /// THE COLUMN `name` SUMMED IN EACH OF `bins` (`TrainingBins`), as `trainingBins` counts the failures: every line
    /// of its log at an iteration from 1 in the bin its iteration falls in. Zeros where the log has no such column.
    /// Memory: in `arena`.
    pub fn columnInBins(
        self: *const ReportRun,
        arena: Allocator,
        bins: TrainingBins,
        name: []const u8,
    ) ![]f64 {
        const sums: []f64 = try arena.alloc(f64, bins.count());
        @memset(sums, 0);
        const iteration_column: usize = self.iterationColumn() orelse return sums;
        const column: usize = self.log.columnOf(name) orelse return sums;
        for (self.log.rows) |row| {
            const iteration: u64 = @trunc(@max(row[iteration_column], 0));
            const bin_index: usize = bins.binOf(iteration) orelse continue;
            sums[bin_index] += row[column];
        }
        return sums;
    }

    /// The iteration its judgement at the log's line `batch` was made at - the servo's 0 at batch 0 - or null where
    /// none was: a probe's lines name the batch they were made at, as the judgement beside them does.
    fn iterationOfBatch(self: *const ReportRun, batch: u64) ?u64 {
        for (self.judgements) |line| {
            if (line.batch == batch) {
                return line.iteration;
            }
        }
        return null;
    }

    /// ITS PROBE AT ITERATION `iteration` AT `push_speed`: every clip's and direction's band of that speed pooled
    /// (`robot_track.RecoveryBand.pool`), each clip's last in each direction - a run started again after a failure
    /// judges and probes an iteration again, and its later probe stands, as its later judgement does (`linesAt`); null
    /// where there is none. Memory: the clips' lines in `arena`.
    pub fn probeAt(
        self: *const ReportRun,
        arena: Allocator,
        iteration: u64,
        push_speed: f32,
    ) !?robot_track.RecoveryBand {
        var kept: ArrayList(RecoveryLog.Line) = .empty;
        for (self.recoveries) |line| {
            const same_speed: bool = @abs(line.band.speed - push_speed) < 1e-3;
            if (!same_speed) {
                continue;
            }
            const line_iteration: u64 = self.iterationOfBatch(line.batch) orelse continue;
            if (line_iteration != iteration) {
                continue;
            }
            const kept_at: ?usize = for (kept.items, 0..) |kept_line, index| {
                const same_direction: bool = kept_line.band.direction == line.band.direction;
                if (same_direction and eql(u8, kept_line.clip, line.clip)) {
                    break index;
                }
            } else null;
            if (kept_at) |index| {
                kept.items[index] = line;
            } else {
                try kept.append(arena, line);
            }
        }
        if (kept.items.len == 0) {
            return null;
        }
        var pooled: robot_track.RecoveryBand = .{ .speed = push_speed };
        for (kept.items) |line| {
            pooled.pool(line.band);
        }
        return pooled;
    }

    /// Its last judgement's iteration - its policy's, after the servo's at iteration 0 - or null before any.
    pub fn lastJudgedIteration(self: *const ReportRun) ?u64 {
        var last_iteration: ?u64 = null;
        for (self.judgements) |line| {
            if (line.iteration == 0) {
                continue;
            }
            const is_later: bool = if (last_iteration) |iteration| line.iteration > iteration else true;
            if (is_later) {
                last_iteration = line.iteration;
            }
        }
        return last_iteration;
    }

    /// Whether it was judged at iteration `iteration` - the servo at 0.
    pub fn isJudgedAt(self: *const ReportRun, iteration: u64) bool {
        for (self.judgements) |line| {
            if (line.iteration == iteration) {
                return true;
            }
        }
        return false;
    }

    /// The iterations its policy was judged at, from the first - the servo's 0 left out. Memory: in `arena`.
    pub fn judgedIterations(self: *const ReportRun, arena: Allocator) ![]const u64 {
        var iterations: ArrayList(u64) = .empty;
        for (self.judgements) |line| {
            const is_new: bool = line.iteration > 0 and indexOfScalar(u64, iterations.items, line.iteration) == null;
            if (is_new) {
                try iterations.append(arena, line.iteration);
            }
        }
        sortSlice(u64, iterations.items, {}, ascending(u64));
        return iterations.items;
    }

    /// The training minutes its judgement at iteration `iteration` was made at - the later judgement's, for an
    /// iteration judged twice; 0 when it has none.
    pub fn judgedMinutesAt(self: *const ReportRun, iteration: u64) f32 {
        var judged_minutes: f32 = 0;
        for (self.judgements) |line| {
            if (line.iteration == iteration) {
                judged_minutes = line.training_minutes;
            }
        }
        return judged_minutes;
    }

    /// The judgement of clip `clip` at iteration `iteration` - the servo's at 0, the later one for an iteration judged
    /// twice - or null when there is none. A clip's "/whole" line is the clip `<clip>/whole`.
    pub fn judgementOf(
        self: *const ReportRun,
        iteration: u64,
        clip: []const u8,
    ) ?JudgeLog.Line {
        var found: ?JudgeLog.Line = null;
        for (self.judgements) |line| {
            if (line.iteration == iteration and eql(u8, line.clip, clip)) {
                found = line;
            }
        }
        return found;
    }

    /// THE LINES JUDGED AT ITERATION `iteration`, each clip's last: a run started again after a failure carries on
    /// from its last save and judges an iteration again, and its later judgement of each clip stands - pooling both
    /// would count the same policy's starts twice. In the order first judged. Memory: in `arena`.
    fn linesAt(
        self: *const ReportRun,
        arena: Allocator,
        iteration: u64,
    ) ![]const JudgeLog.Line {
        var lines: ArrayList(JudgeLog.Line) = .empty;
        for (self.judgements) |line| {
            if (line.iteration != iteration) {
                continue;
            }
            const kept_at: ?usize = for (lines.items, 0..) |kept, index| {
                if (eql(u8, kept.clip, line.clip)) {
                    break index;
                }
            } else null;
            if (kept_at) |index| {
                lines.items[index] = line;
            } else {
                try lines.append(arena, line);
            }
        }
        return lines.items;
    }

    /// Its clips' starts at iteration `iteration` pooled (`pooledJudgement`): every judged clip's line but the
    /// "/whole" ones (`linesAt`); null when the iteration has none. Memory: the clips' judgements in `arena`.
    pub fn pooledAt(
        self: *const ReportRun,
        arena: Allocator,
        iteration: u64,
    ) !?robot_track.Judgement {
        var gathered: ArrayList(robot_track.Judgement) = .empty;
        for (try self.linesAt(arena, iteration)) |line| {
            const is_whole: bool = endsWith(u8, line.clip, whole_clip_suffix);
            if (is_whole) {
                continue;
            }
            try gathered.append(arena, line.judgement);
        }
        if (gathered.items.len == 0) {
            return null;
        }
        return pooledJudgement(gathered.items);
    }

    /// Its clips' mean normalised return by SuperMimic's evaluation at iteration `iteration` - the "/whole" lines, one
    /// start from each clip's first frame, at Geno's task's scales - and how many of them ran to the clip's end; null
    /// when the iteration has no whole line. Memory: the lines' scratch in `arena`.
    pub fn wholeReturnAt(
        self: *const ReportRun,
        arena: Allocator,
        iteration: u64,
    ) !?WholeReturn {
        var whole_return: WholeReturn = .{};
        for (try self.linesAt(arena, iteration)) |line| {
            const is_whole: bool = endsWith(u8, line.clip, whole_clip_suffix);
            if (!is_whole) {
                continue;
            }
            const judgement: robot_track.Judgement = line.judgement;
            whole_return.return_sum += judgement.superMimicNormalisedReturn(tracking_task.super_mimic);
            whole_return.clips += 1;
            const completed: bool = judgement.failures == 0 and judgement.reached_end == judgement.starts;
            if (completed) {
                whole_return.completed += 1;
            }
        }
        return if (whole_return.clips == 0) null else whole_return;
    }

    /// The judge's clips at iteration `iteration`, in the order judged - the "/whole" lines left out. Memory: in
    /// `arena`.
    pub fn clipsAt(
        self: *const ReportRun,
        arena: Allocator,
        iteration: u64,
    ) ![]const []const u8 {
        var clips: ArrayList([]const u8) = .empty;
        for (try self.linesAt(arena, iteration)) |line| {
            const is_whole: bool = endsWith(u8, line.clip, whole_clip_suffix);
            if (is_whole) {
                continue;
            }
            try clips.append(arena, line.clip);
        }
        return clips.items;
    }
};

/// THE REPORT OF A SET OF RUNS (this section's head), written to a writer section by section (`write` lists them):
/// the runs, their flows and the flows' get-ups, the training by iteration and its rises, the judge against the
/// control at the same iteration and by iteration, the bar beside their logs, the probes of pushes and of returns, the
/// students, clip by clip, where each run's learning stood at its end, and the kernels' times of a run that timed them.
pub const RunsReport = struct {
    runs: []const ReportRun,
    /// The control's place in `runs`, and whether each run is one of its repeats - its recipe but for the seed.
    control: usize,
    is_repeat: []const bool,
    /// The physics steps a second of the runs' model (60 for Geno): what their logs' steps are counted against.
    physics_steps_per_second: f32,
    /// The most iterations a bin of the training's table spans (`trainingBins`): a stretch between two judgements
    /// longer than this is cut into bins of this many, the last shorter - the judge's late rows are far apart (500 and
    /// 1,000), where the training's curve still climbs.
    longest_training_bin: u64 = 200,
    /// THE BAR its runs are read beside (`writeBar`): BlinkMimic's logs at six iterations (`BarRow`).
    bar: []const BarRow = &.{
        .{
            .iteration = 100,
            .world_loss = 0.75,
            .world_loss_last_step = 1.51,
            .survival = 0.64,
            .episode_seconds = 1.0,
            .falls_share = 0.91,
            .normalised_return = 0.003,
            .clips_failing = 40,
        },
        .{
            .iteration = 200,
            .world_loss = 0.41,
            .world_loss_last_step = 0.76,
            .survival = 0.91,
            .episode_seconds = 4.2,
            .falls_share = 0.84,
            .normalised_return = 0.004,
            .clips_failing = 40,
        },
        .{
            .iteration = 300,
            .world_loss = 0.33,
            .world_loss_last_step = 0.60,
            .survival = 0.96,
            .episode_seconds = 9.0,
            .falls_share = 0.06,
            .normalised_return = 0.004,
            .clips_failing = 40,
        },
        .{
            .iteration = 500,
            .world_loss = 0.28,
            .world_loss_last_step = 0.48,
            .survival = 0.99,
            .episode_seconds = 9.6,
            .falls_share = 0.04,
            .normalised_return = 0.56,
            .clips_failing = 16,
        },
        .{
            .iteration = 1_000,
            .world_loss = 0.16,
            .world_loss_last_step = 0.28,
            .survival = 1.00,
            .episode_seconds = 9.2,
            .falls_share = 0.06,
            .normalised_return = 0.77,
            .clips_failing = 6,
        },
        .{
            .iteration = 1_300,
            .world_loss = 0.15,
            .world_loss_last_step = 0.27,
            .survival = 1.00,
            .episode_seconds = 9.6,
            .falls_share = 0.06,
            .normalised_return = 0.83,
            .clips_failing = 1,
        },
    },
    /// The iterations around a row of the bar that a run's log is averaged over (`writeBar`): a round's numbers are
    /// its latest update's, and a hundred rounds read past their noise.
    bar_window_iterations: u64 = 100,

    /// Whether `a` and `b` are one recipe but for their learners' seeds: the two written as `run.zon` with the seeds
    /// made equal, compared. Memory: the two texts in `gpa`, freed before it returns.
    fn sameRecipeButSeed(gpa: Allocator, a: ?GenoRun, b: ?GenoRun) !bool {
        var first: GenoRun = a orelse return false;
        var second: GenoRun = b orelse return false;
        switch (first.learner) {
            inline else => |*learner| learner.seed = 0,
        }
        switch (second.learner) {
            inline else => |*learner| learner.seed = 0,
        }
        var first_text: Io.Writer.Allocating = .init(gpa);
        defer first_text.deinit();
        var second_text: Io.Writer.Allocating = .init(gpa);
        defer second_text.deinit();
        try first.write(&first_text.writer);
        try second.write(&second_text.writer);
        return eql(u8, first_text.written(), second_text.written());
    }

    /// The report of `runs`, the control the one named `control_name` - or, with none so named, the first. Memory:
    /// `gpa` the recipes' comparison's scratch, freed before it returns; the report in `arena`, pointing into `runs`.
    pub fn init(
        gpa: Allocator,
        arena: Allocator,
        runs: []const ReportRun,
        control_name: []const u8,
        physics_steps_per_second: f32,
    ) !RunsReport {
        assertf(runs.len > 0, @src(), "a report of no runs", .{});
        const control: usize = for (runs, 0..) |run, index| {
            if (eql(u8, run.name, control_name)) {
                break index;
            }
        } else 0;
        const is_repeat: []bool = try arena.alloc(bool, runs.len);
        for (runs, is_repeat, 0..) |run, *repeat, index| {
            repeat.* = index != control and try sameRecipeButSeed(gpa, runs[control].run, run.run);
        }
        const runs_report: RunsReport = .{
            .runs = runs,
            .control = control,
            .is_repeat = is_repeat,
            .physics_steps_per_second = physics_steps_per_second,
        };
        return runs_report;
    }

    /// THE ITERATION A RUN IS COMPARED AT: the latest both `run` and the control were judged at - null when they share
    /// none. Memory: the iterations' list in `arena`.
    fn sharedIteration(
        self: *const RunsReport,
        arena: Allocator,
        run: *const ReportRun,
    ) !?u64 {
        const control_run: *const ReportRun = &self.runs[self.control];
        const iterations: []const u64 = try run.judgedIterations(arena);
        var index: usize = iterations.len;
        while (index > 0) {
            index -= 1;
            const iteration: u64 = iterations[index];
            if (control_run.isJudgedAt(iteration)) {
                return iteration;
            }
        }
        return null;
    }

    /// The repeats' largest gap from the control in pooled judged failure rate (`AgainstControl`), failures a second,
    /// each at the iteration it shares with the control (`sharedIteration`); null without a repeat judged. Memory: the
    /// pooled judgements' scratch in `arena`.
    fn repeatsGap(self: *const RunsReport, arena: Allocator) !?f32 {
        const control_run: *const ReportRun = &self.runs[self.control];
        var largest_gap: ?f32 = null;
        for (self.runs, self.is_repeat) |*run, is_repeat| {
            if (!is_repeat) {
                continue;
            }
            const iteration: u64 = try self.sharedIteration(arena, run) orelse continue;
            const judged: robot_track.Judgement = try run.pooledAt(arena, iteration) orelse continue;
            const control_judged: robot_track.Judgement = try control_run.pooledAt(arena, iteration) orelse continue;
            const gap: f32 = @abs(judged.failureRate() - control_judged.failureRate());
            largest_gap = if (largest_gap) |gap_so_far| @max(gap_so_far, gap) else gap;
        }
        return largest_gap;
    }

    /// A MARK AGAINST THE CONTROL, as the night's one screen writes it (`writeOneScreen`): `+` better beyond the
    /// noise, `-` worse, `.` within it, and a space where the run or the control lacks the reading.
    pub const Mark = enum {
        better,
        worse,
        within_noise,
        missing,

        pub fn char(mark: Mark) u8 {
            return switch (mark) {
                .better => '+',
                .worse => '-',
                .within_noise => '.',
                .missing => ' ',
            };
        }

        /// A verdict on failure rates (`AgainstControl`): fewer failures a second - longer - is better.
        pub fn ofVerdict(verdict: AgainstControl.Verdict) Mark {
            return switch (verdict) {
                .longer => .better,
                .shorter => .worse,
                .within_noise => .within_noise,
            };
        }
    };

    /// TWO SHARES, A RUN's AGAINST THE CONTROL's - pushes come back from, starts back - by the two-proportion test:
    /// `part` of `whole` against `control_part` of `control_whole`, their difference against twice its standard error
    /// were the two shares one, sqrt(p (1 - p) (1 / n + 1 / m)) with p the two pooled, and against the control's
    /// repeats' largest gap where there are repeats. A higher share is better; missing where either counted nothing.
    ///
    /// Worked: 0 of 16 against 4 of 16 - p = 4 / 32 = 0.125, the error sqrt(0.125 x 0.875 x 2 / 16) = 0.117 - is 0.25
    /// lower, beyond twice the error: worse. 1 of 16 against 3 of 16, at the same error, is 0.125 lower: within the
    /// noise.
    pub fn shareMark(
        part: f64,
        whole: f64,
        control_part: f64,
        control_whole: f64,
        repeats_gap: ?f64,
    ) Mark {
        const is_counted: bool = whole > 0 and control_whole > 0;
        if (!is_counted) {
            return .missing;
        }
        const difference: f64 = part / whole - control_part / control_whole;
        const pooled: f64 = (part + control_part) / (whole + control_whole);
        const standard_error: f64 = @sqrt(pooled * (1 - pooled) * (1 / whole + 1 / control_whole));
        const bar: f64 = @max(2 * standard_error, repeats_gap orelse 0);
        if (difference > bar) {
            return .better;
        }
        if (difference < -bar) {
            return .worse;
        }
        return .within_noise;
    }

    /// ONE BIN OF THE TRAINING AGAINST THE CONTROL's (`writeTraining`, `writeOneScreen`): the bin's failure rate
    /// against the control's in the same bin (`AgainstControl`), beyond the repeats' gap there; missing where either
    /// watched nothing.
    fn trainingMark(bin: TrainingBin, control_bin: TrainingBin, repeats_gap: ?f32) Mark {
        const judged: AgainstControl.Judged = bin.judged() orelse return .missing;
        const control_judged: AgainstControl.Judged = control_bin.judged() orelse return .missing;
        const against: AgainstControl = .of(judged, control_judged, repeats_gap);
        return .ofVerdict(against.verdict());
    }

    /// The repeats' largest gap from the control in each of the training's bins, in failure rate - the noise of one
    /// recipe run twice - null where no repeat and the control both watched the bin. `counted` holds each run's bins
    /// (`ReportRun.trainingBins`), in the runs' order. Memory: in `arena`.
    fn trainingRepeatsGaps(
        self: *const RunsReport,
        arena: Allocator,
        counted: []const []TrainingBin,
    ) ![]?f32 {
        const control_bins: []const TrainingBin = counted[self.control];
        const repeats_gaps: []?f32 = try arena.alloc(?f32, control_bins.len);
        @memset(repeats_gaps, null);
        for (counted, self.is_repeat) |run_bins, is_repeat| {
            if (!is_repeat) {
                continue;
            }
            for (run_bins, control_bins, repeats_gaps) |bin, control_bin, *gap| {
                const judged: AgainstControl.Judged = bin.judged() orelse continue;
                const control_judged: AgainstControl.Judged = control_bin.judged() orelse continue;
                const bin_gap: f32 = @abs(judged.rate - control_judged.rate);
                gap.* = if (gap.*) |gap_so_far| @max(gap_so_far, bin_gap) else bin_gap;
            }
        }
        return repeats_gaps;
    }

    /// `value` in a field of `width` at `decimals` decimals, or a dash where there is none.
    fn writeOptionalNumber(
        writer: *Io.Writer,
        value: ?f32,
        width: usize,
        decimals: u8,
    ) !void {
        const number: f32 = value orelse {
            try writer.splatByteAll(' ', width - 1);
            try writer.writeAll("-");
            return;
        };
        var number_buffer: [32]u8 = undefined;
        const text: []const u8 = switch (decimals) {
            1 => try bufPrint(&number_buffer, "{d:.1}", .{number}),
            2 => try bufPrint(&number_buffer, "{d:.2}", .{number}),
            else => try bufPrint(&number_buffer, "{d:.3}", .{number}),
        };
        if (text.len < width) {
            try writer.splatByteAll(' ', width - text.len);
        }
        try writer.writeAll(text);
    }

    /// The log's decisions or steps a second for `run` (`GenoRun.logStepsPerSecond`): its recipe's, or the physics'
    /// steps where its recipe cannot be read.
    fn logStepsPerSecond(self: *const RunsReport, run: *const ReportRun) f32 {
        const recipe: GenoRun = run.run orelse return self.physics_steps_per_second;
        return recipe.logStepsPerSecond(self.physics_steps_per_second);
    }

    /// THE RUNS: a line each - state, minutes, rounds, a round's time and its acting's and training's means, the
    /// iteration its phase 2 began at - with the control named and its repeats marked.
    fn writeRuns(self: *const RunsReport, writer: *Io.Writer) !void {
        const control_name: []const u8 = self.runs[self.control].name;
        try writer.print("THE RUNS - {d}; the control {s}", .{ self.runs.len, control_name });
        var has_repeat: bool = false;
        for (self.runs, self.is_repeat) |run, is_repeat| {
            if (!is_repeat) {
                continue;
            }
            const joiner: []const u8 = if (has_repeat) ", " else "; its repeats at other seeds ";
            try writer.print("{s}{s}", .{ joiner, run.name });
            has_repeat = true;
        }
        try writer.print("\n\n{s:<24} {s:<10} {s:>7} {s:>6} {s:>7} {s:>6} {s:>6}  {s}\n", .{
            "run",
            "state",
            "minutes",
            "rounds",
            "s/round",
            "acting",
            "train",
            "phase 2",
        });
        try writer.print("{s:<24} {s:<10} {s:>7} {s:>6} {s:>7} {s:>6} {s:>6}\n", .{ "", "", "", "", "", "s", "s" });
        for (self.runs) |*run| {
            const state_name: []const u8 = if (run.status) |status| @tagName(status.state) else "?";
            var phase_buffer: [32]u8 = undefined;
            const phase_text: []const u8 = switch (run.phaseTwo()) {
                .no_phases => "none: no phases",
                .phase_one_throughout => "never",
                .began_at_iteration => |began| try bufPrint(&phase_buffer, "iteration {d}", .{began}),
            };
            try writer.print("{s:<24} {s:<10} {d:>7.1} {d:>6} ", .{
                run.name,
                state_name,
                run.minutes(),
                run.log.rows.len,
            });
            try writeOptionalNumber(writer, run.roundSeconds(), 7, 2);
            const acting_seconds: ?f32 = if (run.meanOf("acting_ms")) |milliseconds|
                @floatCast(milliseconds / 1000)
            else
                null;
            const training_seconds: ?f32 = if (run.meanOf("training_ms")) |milliseconds|
                @floatCast(milliseconds / 1000)
            else
                null;
            try writer.writeAll(" ");
            try writeOptionalNumber(writer, acting_seconds, 6, 2);
            try writer.writeAll(" ");
            try writeOptionalNumber(writer, training_seconds, 6, 2);
            try writer.print("  {s}\n", .{phase_text});
        }
        try writer.writeAll("\n");
    }

    /// Every iteration any run was judged at, in order, the servo's 0 left out. Memory: in `arena`.
    fn judgedIterations(self: *const RunsReport, arena: Allocator) ![]const u64 {
        var iterations: ArrayList(u64) = .empty;
        for (self.runs) |*run| {
            for (try run.judgedIterations(arena)) |iteration| {
                const is_new: bool = indexOfScalar(u64, iterations.items, iteration) == null;
                if (is_new) {
                    try iterations.append(arena, iteration);
                }
            }
        }
        sortSlice(u64, iterations.items, {}, ascending(u64));
        return iterations.items;
    }

    /// THE BINS OF THE TRAINING's TABLE (`TrainingBins`): ending at every iteration judged (`judgedIterations`), a
    /// stretch between two of them longer than `longest_training_bin` cut into bins of that many, the last shorter;
    /// and an open last bin where a run's log goes past the last iteration judged. Memory: the iterations in `arena`.
    fn trainingBins(self: *const RunsReport, arena: Allocator) !TrainingBins {
        const judged: []const u64 = try self.judgedIterations(arena);
        var ends: ArrayList(u64) = .empty;
        var previous_end: u64 = 0;
        for (judged) |iteration| {
            var cut: u64 = previous_end + self.longest_training_bin;
            while (cut < iteration) : (cut += self.longest_training_bin) {
                try ends.append(arena, cut);
            }
            try ends.append(arena, iteration);
            previous_end = iteration;
        }
        var open_end: bool = false;
        for (self.runs) |*run| {
            open_end = open_end or run.lastIteration() > previous_end;
        }
        const bins: TrainingBins = .{ .ends = ends.items, .open_end = open_end };
        return bins;
    }

    /// The width of the tables' first column: the longest run's name and a space, or 24 at the least.
    fn nameWidth(self: *const RunsReport) usize {
        var width: usize = 24;
        for (self.runs) |run| {
            width = @max(width, run.name.len + 1);
        }
        return width;
    }

    /// `text` left-aligned in a field of `width`.
    fn writePadded(
        writer: *Io.Writer,
        text: []const u8,
        width: usize,
    ) !void {
        try writer.writeAll(text);
        if (text.len < width) {
            try writer.splatByteAll(' ', width - text.len);
        }
    }

    /// One cell of the training's table: `bin`'s time to failure, s - or, where nothing failed in it, the time watched
    /// after a `>`, a bound from below - right-aligned in `cell_width`, then the mark against the control.
    fn writeTrainingCell(
        writer: *Io.Writer,
        bin: TrainingBin,
        mark: u8,
        cell_width: usize,
    ) !void {
        var cell_buffer: [40]u8 = undefined;
        const cell: []const u8 = if (bin.rounds == 0)
            "-"
        else if (bin.secondsToFailure()) |seconds|
            try bufPrint(&cell_buffer, "{d:.1}", .{seconds})
        else
            try bufPrint(&cell_buffer, ">{d:.0}", .{bin.watched_seconds});
        try writer.writeAll(" ");
        if (cell.len < cell_width) {
            try writer.splatByteAll(' ', cell_width - cell.len);
        }
        try writer.writeAll(cell);
        try writer.writeByte(mark);
    }

    /// THE TRAINING BY ITERATION (`TrainingBin`): each run's own time to failure in every bin between the judge's
    /// iterations, marked against the control's in the same bin by the failure rates (`AgainstControl.verdict`) -
    /// beyond the repeats' largest gap there and beyond twice the two counts' errors, `+` fewer failures a second and
    /// `-` more - then its last bin's failures with a count's error. The judge's few dozen starts saturate once a
    /// policy rarely fails them; the training's thousands of decisions a round go on reading the runs apart.
    /// Memory: its scratch in `arena`.
    fn writeTraining(
        self: *const RunsReport,
        arena: Allocator,
        writer: *Io.Writer,
    ) !void {
        const bins: TrainingBins = try self.trainingBins(arena);
        const bin_count: usize = bins.count();
        if (bin_count == 0) {
            return;
        }
        const counted: [][]TrainingBin = try arena.alloc([]TrainingBin, self.runs.len);
        for (self.runs, counted) |*run, *run_bins| {
            run_bins.* = try run.trainingBins(arena, bins, self.logStepsPerSecond(run));
        }
        // The repeats' largest gap from the control in each bin, in rate: the noise of one recipe run twice.
        const control_bins: []const TrainingBin = counted[self.control];
        const repeats_gaps: []const ?f32 = try self.trainingRepeatsGaps(arena, counted);
        try writer.writeAll("THE TRAINING BY ITERATION - each run's own time to failure, s, between the judge's " ++
            "iterations: its characters' decisions\nthere over their failures (> the time watched, where none " ++
            "failed); against the control in the same bin, + fewer failures\na second and - more, beyond the " ++
            "repeats' gap there and twice the counts' errors (a count's: sqrt(n) over the time watched)\n\n");
        const cell_width: usize = 8;
        const name_width: usize = self.nameWidth();
        try writePadded(writer, "iterations", name_width);
        for (0..bin_count) |index| {
            const bin_span: TrainingBins.Span = bins.span(index);
            var label_buffer: [32]u8 = undefined;
            const label: []const u8 = if (bin_span.through) |end|
                try bufPrint(&label_buffer, "{d}-{d}", .{ bin_span.after, end })
            else
                try bufPrint(&label_buffer, "{d}-", .{bin_span.after});
            try writer.print(" {s:>8} ", .{label});
        }
        try writer.writeAll("  failures, its last bin\n");
        for (self.runs, counted, 0..) |*run, run_bins, index| {
            try writePadded(writer, run.name, name_width);
            for (run_bins, control_bins, repeats_gaps) |bin, control_bin, gap| {
                const is_control: bool = index == self.control;
                // Here only a difference is marked: a space within the noise, as where nothing is compared.
                const mark: u8 = if (is_control) ' ' else switch (trainingMark(bin, control_bin, gap)) {
                    .better => '+',
                    .worse => '-',
                    .within_noise, .missing => ' ',
                };
                try writeTrainingCell(writer, bin, mark, cell_width);
            }
            // Its last bin with a round: the failures there, give or take a count's error.
            var last_index: usize = run_bins.len;
            while (last_index > 0 and run_bins[last_index - 1].rounds == 0) {
                last_index -= 1;
            }
            if (last_index > 0) {
                const last_bin: TrainingBin = run_bins[last_index - 1];
                const count_error: f64 = @sqrt(@max(float64(last_bin.failures), 1.0));
                try writer.print("  {d} +- {d:.0}", .{ last_bin.failures, count_error });
            }
            try writer.writeAll("\n");
        }
        try writer.writeAll("\n");
    }

    /// THE RECOVERY PROBE BY ITERATION (`RecoveryLog`, `ReportRun.probeAt`): at each push speed, the pushes each run's
    /// policy came back from - the reference kept, or lost and returned to - of those made, its clips and directions
    /// pooled, at every iteration it was judged at - the servo's first, from the control's. Counts, so that each
    /// carries its own noise: 17 of 33 is a half, give or take a sixth. Memory: its scratch in `arena`.
    fn writeProbe(
        self: *const RunsReport,
        arena: Allocator,
        writer: *Io.Writer,
    ) !void {
        const speeds: []const f32 = try self.probedSpeeds(arena);
        if (speeds.len == 0) {
            return;
        }
        const iterations: []const u64 = try self.judgedIterations(arena);
        const name_width: usize = self.nameWidth();
        const control_run: *const ReportRun = &self.runs[self.control];
        try writer.writeAll("THE RECOVERY PROBE - the pushes each run's policy came back from (the reference kept " ++
            "or returned to), of those\nmade, its clips and directions pooled, at every iteration judged\n\n");
        for (speeds) |speed| {
            var label_buffer: [40]u8 = undefined;
            const label: []const u8 = try bufPrint(&label_buffer, "pushed at {d:.1} m/s", .{speed});
            try writePadded(writer, label, name_width);
            for (iterations) |iteration| {
                try writer.print(" {d:>8}", .{iteration});
            }
            try writer.writeAll("\n");
            if (try control_run.probeAt(arena, 0, speed)) |servo| {
                try writePadded(writer, "the servo", name_width);
                try writeProbeCell(writer, servo);
                try writer.writeAll("\n");
            }
            for (self.runs) |*run| {
                try writePadded(writer, run.name, name_width);
                for (iterations) |iteration| {
                    if (try run.probeAt(arena, iteration, speed)) |count| {
                        try writeProbeCell(writer, count);
                    } else {
                        try writer.print(" {s:>8}", .{"-"});
                    }
                }
                try writer.writeAll("\n");
            }
            try writer.writeAll("\n");
        }
    }

    /// The push speeds any run's probe was made at, from the slowest. Memory: in `arena`.
    fn probedSpeeds(self: *const RunsReport, arena: Allocator) ![]const f32 {
        var speeds: ArrayList(f32) = .empty;
        for (self.runs) |*run| {
            for (run.recoveries) |line| {
                const is_new: bool = for (speeds.items) |speed| {
                    if (@abs(speed - line.band.speed) < 1e-3) {
                        break false;
                    }
                } else true;
                if (is_new) {
                    try speeds.append(arena, line.band.speed);
                }
            }
        }
        sortSlice(f32, speeds.items, {}, ascending(f32));
        return speeds.items;
    }

    /// THE HALF-WAY SPEED BY ITERATION (`robot_track.HalfWaySpeed`): the push speed each run's policy comes back from
    /// half the time - the reference kept, or lost and returned to - read between its probe's bands, its clips pooled,
    /// at every iteration judged; the servo's first, from the control's. A run that grows more robust rises along its
    /// row. Memory: its scratch in `arena`.
    fn writeHalfWay(
        self: *const RunsReport,
        arena: Allocator,
        writer: *Io.Writer,
    ) !void {
        const speeds: []const f32 = try self.probedSpeeds(arena);
        if (speeds.len == 0) {
            return;
        }
        const iterations: []const u64 = try self.judgedIterations(arena);
        const name_width: usize = self.nameWidth();
        const control_run: *const ReportRun = &self.runs[self.control];
        try writer.writeAll("THE HALF-WAY SPEED - the push speed (m/s) each run's policy comes back from half the " ++
            "time, kept or returned, read\nbetween its probe's bands at every iteration judged: '<' below the " ++
            "slowest band, '>' past the fastest\n\n");
        try writePadded(writer, "", name_width);
        for (iterations) |iteration| {
            try writer.print(" {d:>8}", .{iteration});
        }
        try writer.writeAll("\n");
        if (try halfWayAt(arena, control_run, 0, speeds)) |servo| {
            try writePadded(writer, "the servo", name_width);
            try writeHalfWayCell(writer, servo);
            try writer.writeAll("\n");
        }
        for (self.runs) |*run| {
            try writePadded(writer, run.name, name_width);
            for (iterations) |iteration| {
                if (try halfWayAt(arena, run, iteration, speeds)) |half_way| {
                    try writeHalfWayCell(writer, half_way);
                } else {
                    try writer.print(" {s:>8}", .{"-"});
                }
            }
            try writer.writeAll("\n");
        }
        try writer.writeAll("\n");
    }

    /// `run`'s half-way speed at `iteration` over the bands it probed of `speeds`, or null where it probed none there.
    /// Memory: its scratch in `arena`.
    fn halfWayAt(
        arena: Allocator,
        run: *const ReportRun,
        iteration: u64,
        speeds: []const f32,
    ) !?robot_track.HalfWaySpeed {
        var bands: ArrayList(robot_track.RecoveryBand) = .empty;
        for (speeds) |speed| {
            const band: robot_track.RecoveryBand = try run.probeAt(arena, iteration, speed) orelse continue;
            try bands.append(arena, band);
        }
        if (bands.items.len == 0) {
            return null;
        }
        return robot_track.HalfWaySpeed.of(bands.items);
    }

    /// One cell of the half-way table: the speed, or the band it is below or past, right-aligned.
    fn writeHalfWayCell(writer: *Io.Writer, half_way: robot_track.HalfWaySpeed) !void {
        var cell_buffer: [24]u8 = undefined;
        const cell: []const u8 = switch (half_way) {
            .below => |speed| try bufPrint(&cell_buffer, "<{d:.1}", .{speed}),
            .at => |speed| try bufPrint(&cell_buffer, "{d:.2}", .{speed}),
            .above => |speed| try bufPrint(&cell_buffer, ">{d:.1}", .{speed}),
        };
        try writer.print(" {s:>8}", .{cell});
    }

    /// THE RETURNS AT EACH RUN's NEWEST PROBE (`robot_track.RecoveryBand`): at each push speed, its clips and
    /// directions pooled, the pushes made; by the task's own limits those KEPT - the reference never lost within the
    /// watch - those RETURNED to after a loss, those NOT returned within the probe's limit, and those UNRESOLVED, their
    /// clip ending first; those SuperMimic's fall caught in the watch, kept or lost (FELL); the share COME BACK from,
    /// kept or returned; and how the returns went - their mean seconds from the loss to the return, the action's mean
    /// rate of change over them (action units a second) and the root's mean jerk (m/s^3). A fluid return is short, its
    /// rate and its jerk low; a snap back has a high jerk however short it is. The servo's first, from the control's.
    /// Memory: its scratch in `arena`.
    fn writeReturns(
        self: *const RunsReport,
        arena: Allocator,
        writer: *Io.Writer,
    ) !void {
        const speeds: []const f32 = try self.probedSpeeds(arena);
        if (speeds.len == 0) {
            return;
        }
        const name_width: usize = self.nameWidth();
        const control_run: *const ReportRun = &self.runs[self.control];
        try writer.writeAll("THE RETURNS AT EACH RUN's NEWEST PROBE - its clips and directions pooled: the pushes " ++
            "made, those kept (the\nreference never lost by the task's limits), returned to after the loss, not " ++
            "returned within the probe's limit, and\nunresolved (the clip ending first); those SuperMimic's fall " ++
            "caught; the share come back from; the returns' mean\nseconds, the action's rate of change (1/s) and " ++
            "the root's jerk (m/s^3) over them\n\n");
        for (speeds) |speed| {
            var label_buffer: [40]u8 = undefined;
            const label: []const u8 = try bufPrint(&label_buffer, "pushed at {d:.1} m/s", .{speed});
            try writePadded(writer, label, name_width);
            try writer.writeAll(" iteration  made  kept  returned   not  unres  fell  came back  return s  action/s" ++
                "     jerk\n");
            if (try control_run.probeAt(arena, 0, speed)) |servo| {
                try writeReturnsLine(writer, "the servo", name_width, 0, servo);
            }
            for (self.runs) |*run| {
                const iteration: u64 = run.lastJudgedIteration() orelse continue;
                const band: robot_track.RecoveryBand = try run.probeAt(arena, iteration, speed) orelse continue;
                try writeReturnsLine(writer, run.name, name_width, iteration, band);
            }
            try writer.writeAll("\n");
        }
    }

    /// THE STUDENTS AGAINST THEIR POLICIES (`ReportRun.studentView`): for each run with a student flow, at every
    /// iteration its student was judged at, the policy's line and the student's - the judge's numbers of the pooled
    /// starts as the judge's table writes them (`writeJudgedLine`), then the half-way speed of their probes. A student
    /// that tracks as well as its policy, and comes back from pushes as fast, has learned its policy whole; one past it
    /// has learned more than the policy's actions (FlowDPG's step down the world model's gradient). Nothing is written
    /// where no run has a student. Memory: its scratch in `arena`.
    fn writeStudents(
        self: *const RunsReport,
        arena: Allocator,
        writer: *Io.Writer,
    ) !void {
        const has_students: bool = for (self.runs) |*run| {
            if (run.studentView() != null) {
                break true;
            }
        } else false;
        if (!has_students) {
            return;
        }
        const speeds: []const f32 = try self.probedSpeeds(arena);
        try writer.writeAll("THE STUDENTS - each student flow judged alone beside its policy, at every iteration it " ++
            "was judged at, the clips'\nstarts pooled: the time to failure, the share tracked, the bodies' error, " ++
            "the whole clips' return, and the\nhalf-way speed of the probe's pushes (m/s)\n\n");
        try writer.print("{s:<24} {s:>9} {s:>7}  {s:>15}  {s:>7} {s:>6}  {s:>6} {s:>5}  {s:>8}\n", .{
            "run, judged",
            "iteration",
            "minutes",
            "time to failure",
            "tracked",
            "bodies",
            "return",
            "ended",
            "half-way",
        });
        for (self.runs) |*run| {
            const student: ReportRun = run.studentView() orelse continue;
            for (try student.judgedIterations(arena)) |iteration| {
                const judged_minutes: f32 = run.judgedMinutesAt(iteration);
                const sides = [2]*const ReportRun{ run, &student };
                const names = [2][]const u8{ run.name, "  its student" };
                for (sides, names) |side, name| {
                    const judged: robot_track.Judgement = try side.pooledAt(arena, iteration) orelse continue;
                    const whole: ?WholeReturn = try side.wholeReturnAt(arena, iteration);
                    try writeJudgedLine(writer, name, iteration, judged_minutes, judged, whole);
                    try writer.writeAll(" ");
                    if (try halfWayAt(arena, side, iteration, speeds)) |half_way| {
                        try writeHalfWayCell(writer, half_way);
                    } else {
                        try writer.print(" {s:>8}", .{"-"});
                    }
                    try writer.writeAll("\n");
                }
            }
            try writer.writeAll("\n");
        }
    }

    /// One line of the returns' table: `band` probed at `iteration`, its returns' means a dash where none returned.
    fn writeReturnsLine(
        writer: *Io.Writer,
        name: []const u8,
        name_width: usize,
        iteration: u64,
        band: robot_track.RecoveryBand,
    ) !void {
        try writePadded(writer, name, name_width);
        const came_back_percent: f32 = 100 * band.cameBackShare();
        try writer.print(" {d:>9} {d:>5} {d:>5} {d:>9} {d:>5} {d:>6} {d:>5} {d:>9.0}%", .{
            iteration,
            band.pushes,
            band.kept,
            band.returned,
            band.not_returned,
            band.unresolved(),
            band.fell,
            came_back_percent,
        });
        if (band.returned == 0) {
            try writer.print(" {s:>9} {s:>9} {s:>8}\n", .{ "-", "-", "-" });
            return;
        }
        try writer.print(" {d:>9.2} {d:>9.2} {d:>8.0}\n", .{
            band.meanReturnSeconds(),
            band.meanReturnActionRate(),
            band.meanReturnJerk(),
        });
    }

    /// One cell of the probe's table: `band`'s pushes come back from, of those made, right-aligned.
    fn writeProbeCell(writer: *Io.Writer, band: robot_track.RecoveryBand) !void {
        var cell_buffer: [24]u8 = undefined;
        const cell: []const u8 = try bufPrint(&cell_buffer, "{d}/{d}", .{ band.cameBack(), band.pushes });
        try writer.print(" {s:>8}", .{cell});
    }

    /// One run's pooled judgement: its iteration and minutes, time to failure (standard error), tracked share,
    /// bodies' error, the whole clips' mean return and how many ran to their end.
    fn writeJudgedLine(
        writer: *Io.Writer,
        name: []const u8,
        iteration: u64,
        judged_minutes: f32,
        judged: robot_track.Judgement,
        whole: ?WholeReturn,
    ) !void {
        try writer.print("{s:<24} {d:>9} {d:>7.1}  {d:>7.2} ", .{
            name,
            iteration,
            judged_minutes,
            judged.meanTimeToFailure(),
        });
        if (judged.meanTimeToFailureError()) |standard_error| {
            try writer.print("({d:>5.2})", .{standard_error});
        } else {
            try writer.print("{s:>7}", .{"(-)"});
        }
        try writer.print("  {d:>7.2} {d:>6.1}  ", .{ judged.meanTrackedShare(), judged.quality.bodyPositionCm() });
        if (whole) |whole_return| {
            try writer.print("{d:>6.2} {d:>2}/{d:<2}", .{
                whole_return.meanReturn(),
                whole_return.completed,
                whole_return.clips,
            });
        } else {
            try writer.print("{s:>6} {s:>5}", .{ "-", "" });
        }
    }

    /// THE JUDGE, the judge's verdicts: each run's clips pooled at the last iteration it and the control were both
    /// judged at (`sharedIteration`), against the servo's and the control's at that iteration; the control at its last.
    fn writeJudged(self: *const RunsReport, arena: Allocator, writer: *Io.Writer) !void {
        try writer.writeAll("THE JUDGE - each run against the control at the last iteration both were judged at, " ++
            "its clips' starts pooled: the times\nto failure's difference, s, and the failure rates' in multiples " ++
            "of the repeats' gap and of the standard errors, fewer\nfailures above zero - beyond both, longer or " ++
            "shorter; inside either, noise\n\n");
        try writer.print("{s:<24} {s:>9} {s:>7}  {s:>15}  {s:>7} {s:>6}  {s:>6} {s:>5}  {s:>7} {s:>7} {s:>7}  {s}\n", .{
            "run",
            "iteration",
            "minutes",
            "time to failure",
            "tracked",
            "bodies",
            "return",
            "ended",
            "against",
            "x gap",
            "x error",
            "verdict",
        });
        try writer.print("{s:<24} {s:>9} {s:>7}  {s:>15}  {s:>7} {s:>6}  {s:>6} {s:>5}  {s:>7}\n", .{
            "",
            "",
            "",
            "s (std error)",
            "share",
            "cm",
            "whole",
            "",
            "control",
        });
        const repeats_gap: ?f32 = try self.repeatsGap(arena);
        const control_run: *const ReportRun = &self.runs[self.control];
        // The servo, from the control's judgements: every run's first, on the same starts.
        if (try control_run.pooledAt(arena, 0)) |servo| {
            try writeJudgedLine(writer, "the servo", 0, 0, servo, try control_run.wholeReturnAt(arena, 0));
            try writer.writeAll("\n");
        }
        for (self.runs, 0..) |*run, index| {
            const is_control: bool = index == self.control;
            const compared_at: ?u64 = if (is_control)
                run.lastJudgedIteration()
            else
                try self.sharedIteration(arena, run);
            const iteration: u64 = compared_at orelse {
                try writer.print("{s:<24} not judged at an iteration the control was\n", .{run.name});
                continue;
            };
            const judged: robot_track.Judgement = try run.pooledAt(arena, iteration) orelse continue;
            const judged_minutes: f32 = run.judgedMinutesAt(iteration);
            const whole: ?WholeReturn = try run.wholeReturnAt(arena, iteration);
            try writeJudgedLine(writer, run.name, iteration, judged_minutes, judged, whole);
            if (is_control) {
                try writer.writeAll("  the control\n");
                continue;
            }
            const control: robot_track.Judgement = try control_run.pooledAt(arena, iteration) orelse {
                try writer.writeAll("\n");
                continue;
            };
            const against: AgainstControl = .of(.of(judged), .of(control), repeats_gap);
            try writer.print("  {d:>7.2} ", .{against.difference_seconds});
            const gap_ratio: ?f32 = against.multiplesOf(repeats_gap);
            const error_ratio: ?f32 = against.multiplesOf(against.standard_error_rate);
            try writeOptionalNumber(writer, gap_ratio, 7, 1);
            try writer.writeAll(" ");
            try writeOptionalNumber(writer, error_ratio, 7, 1);
            const verdict_text: []const u8 = if (self.is_repeat[index]) "a repeat" else switch (against.verdict()) {
                .longer => "longer",
                .shorter => "shorter",
                .within_noise => "noise",
            };
            try writer.print("  {s}\n", .{verdict_text});
        }
        try writer.writeAll("\n");
    }

    /// One cell of the judge by iteration: `judged`'s pooled time to failure and its standard error, right-aligned in
    /// `cell_width`, then the mark against the control - `+` longer, `-` shorter, a space inside the noise or with no
    /// control to read against.
    fn writeCurveCell(
        writer: *Io.Writer,
        judged: robot_track.Judgement,
        mark: u8,
        cell_width: usize,
    ) !void {
        var cell_buffer: [40]u8 = undefined;
        const seconds: f32 = judged.meanTimeToFailure();
        const cell: []const u8 = if (judged.meanTimeToFailureError()) |standard_error|
            try bufPrint(&cell_buffer, "{d:.2}({d:.2})", .{ seconds, standard_error })
        else
            try bufPrint(&cell_buffer, "{d:.2}(-)", .{seconds});
        try writer.writeAll(" ");
        if (cell.len < cell_width) {
            try writer.splatByteAll(' ', cell_width - cell.len);
        }
        try writer.writeAll(cell);
        try writer.writeByte(mark);
    }

    /// BY ITERATION, the judge's rows: each run's clips pooled at every iteration any run was judged at - its learning
    /// curve, a time to failure with its error bar at each of the judge's rows - each marked against the control's at
    /// the same iteration (`AgainstControl.verdict`). Two runs are compared row by row: the dip after the start, the
    /// crossing of the servo, the slope after it - not only at their ends.
    fn writeCurves(self: *const RunsReport, arena: Allocator, writer: *Io.Writer) !void {
        const iterations: []const u64 = try self.judgedIterations(arena);
        if (iterations.len == 0) {
            return;
        }
        const cell_width: usize = 11;
        try writer.writeAll("BY ITERATION - the judged time to failure, s (standard error), each run's clips' " ++
            "starts pooled at every iteration judged;\nagainst the control at the same iteration, + longer and - " ++
            "shorter beyond the noise\n\n");
        const control_run: *const ReportRun = &self.runs[self.control];
        if (try control_run.pooledAt(arena, 0)) |servo| {
            try writer.print("{s:<24}", .{"the servo"});
            try writeCurveCell(writer, servo, ' ', cell_width);
            try writer.writeAll("\n\n");
        }
        try writer.print("{s:<24}", .{"iteration"});
        for (iterations) |iteration| {
            try writer.print(" {d:>11} ", .{iteration});
        }
        try writer.writeAll("\n");
        const repeats_gap: ?f32 = try self.repeatsGap(arena);
        for (self.runs, 0..) |*run, index| {
            try writer.print("{s:<24}", .{run.name});
            for (iterations) |iteration| {
                const judged: robot_track.Judgement = try run.pooledAt(arena, iteration) orelse {
                    try writer.print(" {s:>11} ", .{"-"});
                    continue;
                };
                const control_judged: ?robot_track.Judgement = if (index == self.control)
                    null
                else
                    try control_run.pooledAt(arena, iteration);
                const mark: u8 = if (control_judged) |control| switch (AgainstControl.of(
                    .of(judged),
                    .of(control),
                    repeats_gap,
                ).verdict()) {
                    .longer => '+',
                    .shorter => '-',
                    .within_noise => ' ',
                } else ' ';
                try writeCurveCell(writer, judged, mark, cell_width);
            }
            try writer.writeAll("\n");
        }
        try writer.writeAll("\n");
    }

    /// One run's line of the bar (`writeBar`) at the bar's row `iteration`: its log's means around it, its training's
    /// falls a second, and its judge's return there with the clips it did not complete - a dash for what it lacks. A
    /// mean of exactly 0 is a number its learner does not measure - the imagined survival of an objective without one
    /// - and reads as a dash too: no world model's loss and no survival is ever exactly 0.
    fn writeBarLine(
        self: *const RunsReport,
        arena: Allocator,
        writer: *Io.Writer,
        run: *const ReportRun,
        iteration: u64,
    ) !void {
        const window: u64 = self.bar_window_iterations;
        try writer.writeAll("           ");
        try writePadded(writer, run.name, self.nameWidth());
        const mean_columns = [3][]const u8{ "world_loss", "world_loss_last_step", "policy_survival" };
        const mean_widths = [3]usize{ 8, 9, 10 };
        for (mean_columns, mean_widths) |column, width| {
            var cell_buffer: [32]u8 = undefined;
            const mean: f64 = run.meanAround(column, iteration, window) orelse 0;
            const cell: []const u8 = if (mean != 0) try bufPrint(&cell_buffer, "{d:.2}", .{mean}) else "-";
            try writer.splatByteAll(' ', width -| cell.len);
            try writer.writeAll(cell);
        }
        var falls_buffer: [32]u8 = undefined;
        const steps_per_second: f32 = self.logStepsPerSecond(run);
        const falls: []const u8 = if (run.fallsPerSecondAround(iteration, window, steps_per_second)) |rate|
            try bufPrint(&falls_buffer, "{d:.3}/s", .{rate})
        else
            "-";
        try writer.splatByteAll(' ', 11 -| falls.len);
        try writer.writeAll(falls);
        var return_buffer: [48]u8 = undefined;
        const judged_return: []const u8 = if (try run.wholeReturnAt(arena, iteration)) |whole| try bufPrint(
            &return_buffer,
            "{d:.3} ({d} of {d})",
            .{ whole.meanReturn(), whole.clips - whole.completed, whole.clips },
        ) else "-";
        try writer.writeAll("   ");
        try writer.writeAll(judged_return);
        try writer.writeAll("\n");
    }

    /// THE BAR (`bar`): BlinkMimic's logs at its rows, and beside each row every run's own - the world model's loss in
    /// its units at its window's mean step and at step 8 and the imagined survival, each its log's mean over the
    /// `bar_window_iterations` around the row; the training's falls a character-second over the same iterations; and
    /// the judge's mean normalised return at the row with the clips it did not complete, where the run was judged
    /// there. The bar's falls are the share of its training episodes' ends that are terminations; read as a rate,
    /// they were about 0.034 a second at iteration 300 and 0.012 at 600. Rows no run has reached are left out.
    /// Memory: its scratch in `arena`.
    fn writeBar(self: *const RunsReport, arena: Allocator, writer: *Io.Writer) !void {
        var last_iteration: u64 = 0;
        for (self.runs) |*run| {
            last_iteration = @max(last_iteration, run.lastIteration());
        }
        if (last_iteration == 0) {
            return;
        }
        try writer.print("THE BAR - BlinkMimic's logs at its rows (its seed 0), each run's own beside them: the " ++
            "world model's loss in its\nunits at its window's mean step and at step 8 and the imagined survival, " ++
            "means over the {d} iterations around\nthe row; the training's falls a character-second over them; the " ++
            "judge's mean normalised return (the clips not\ncompleted). The bar's falls are the share of its " ++
            "episodes' ends that are terminations - as a rate, about 0.034 a\nsecond at 300 and 0.012 at 600\n\n", .{
            self.bar_window_iterations,
        });
        try writer.writeAll("iteration  ");
        try writePadded(writer, "run", self.nameWidth());
        try writer.writeAll("  W loss   W at 8   survival      falls   return (clips failing)\n");
        for (self.bar) |row| {
            if (row.iteration > last_iteration) {
                continue;
            }
            try writer.print("{d:>9}  ", .{row.iteration});
            try writePadded(writer, "the bar", self.nameWidth());
            try writer.print("{d:>8.2}{d:>9.2}{d:>10.2}{d:>10.0}%   {d:.3} ({d})\n", .{
                row.world_loss,
                row.world_loss_last_step,
                row.survival,
                row.falls_share * 100,
                row.normalised_return,
                row.clips_failing,
            });
            for (self.runs) |*run| {
                try self.writeBarLine(arena, writer, run, row.iteration);
            }
        }
        try writer.writeAll("\n");
    }

    /// One line of the clips' table: `run`'s judgement of each of `clips` at iteration `iteration`, time to failure
    /// and standard error.
    fn writeClipLine(
        writer: *Io.Writer,
        run: *const ReportRun,
        name: []const u8,
        iteration: u64,
        clips: []const []const u8,
    ) !void {
        try writer.print("{s:<24}", .{name});
        for (clips) |clip| {
            const line: JudgeLog.Line = run.judgementOf(iteration, clip) orelse {
                try writer.print(" {s:>14}", .{"-"});
                continue;
            };
            const judgement: robot_track.Judgement = line.judgement;
            try writer.print(" {d:>6.2} ", .{judgement.meanTimeToFailure()});
            if (judgement.meanTimeToFailureError()) |standard_error| {
                try writer.print("({d:>5.2})", .{standard_error});
            } else {
                try writer.print("{s:>7}", .{"(-)"});
            }
        }
        try writer.writeAll("\n");
    }

    /// CLIP BY CLIP: each clip's judged time to failure, run by run, the servo's first - the clips of the control's
    /// last judgement, every run at that iteration, a dash for a run not judged there.
    fn writeClips(self: *const RunsReport, arena: Allocator, writer: *Io.Writer) !void {
        const control_run: *const ReportRun = &self.runs[self.control];
        const control_iteration: u64 = control_run.lastJudgedIteration() orelse return;
        const clips: []const []const u8 = try control_run.clipsAt(arena, control_iteration);
        try writer.print("CLIP BY CLIP - the judged time to failure, s, at iteration {d}, the control's last " ++
            "judgement\n\n", .{control_iteration});
        try writer.print("{s:<24}", .{"run"});
        for (clips) |clip| {
            try writer.print(" {s:>14}", .{clip});
        }
        try writer.writeAll("\n");
        try writeClipLine(writer, control_run, "the servo", 0, clips);
        for (self.runs) |*run| {
            try writeClipLine(writer, run, run.name, control_iteration, clips);
        }
        try writer.writeAll("\n");
    }

    /// One column of the runs' ends: its title, the log's column it shows, its decimals - and the log's column that
    /// says the number was measured at all, where one does: shown only where that one is above 0 (the gate's readings,
    /// left at 0 in a run that never measured its gate).
    const EndColumn = struct {
        title: []const u8,
        name: []const u8,
        decimals: u8,
        measured_where: ?[]const u8 = null,
    };

    /// AT EACH RUN's END: where each run's learning stood at its last round, its log's own numbers (`EndColumn`).
    fn writeEnds(self: *const RunsReport, writer: *Io.Writer) !void {
        try writer.writeAll("AT EACH RUN's END - its log's last round: the world model's loss over the round, on " ++
            "the characters' windows and on the\nlookaheads', in its own units and then in the clips', and its " ++
            "gate's readings (an answer to an action, the physics' against\nthe model's, after the first step and " ++
            "the window's last), the policy's losses, the imagined root's drift\n\n");
        // The gate measured at least once: its no-change model's error is above 0 at every measurement.
        const gate_read: []const u8 = "gate_no_change_error";
        const columns = [_]EndColumn{
            .{ .title = "W chars", .name = "world_loss_on_characters", .decimals = 3 },
            .{ .title = "W looks", .name = "world_loss_on_lookaheads", .decimals = 3 },
            .{ .title = "world", .name = "world_model_loss_on_characters", .decimals = 3 },
            .{ .title = "world lk", .name = "world_model_loss_on_lookaheads", .decimals = 3 },
            .{ .title = "cos 1st", .name = "gate_first_response_cosine", .decimals = 2, .measured_where = gate_read },
            .{ .title = "cos last", .name = "gate_last_response_cosine", .decimals = 2, .measured_where = gate_read },
            .{ .title = "len 1st", .name = "gate_first_response_ratio", .decimals = 2, .measured_where = gate_read },
            .{ .title = "len last", .name = "gate_last_response_ratio", .decimals = 2, .measured_where = gate_read },
            .{ .title = "tracking", .name = "policy_tracking_loss", .decimals = 3 },
            .{ .title = "labels", .name = "policy_label_loss", .decimals = 3 },
            .{ .title = "label sh", .name = "label_share", .decimals = 2 },
            .{ .title = "drift m", .name = "policy_root_drift", .decimals = 2 },
            .{ .title = "turn rad", .name = "policy_root_turn", .decimals = 2 },
            .{ .title = "critic", .name = "critic_value_error", .decimals = 2 },
            .{ .title = "planner", .name = "planner_gain", .decimals = 2 },
        };
        try writer.print("{s:<24}", .{"run"});
        for (columns) |column| {
            try writer.print(" {s:>8}", .{column.title});
        }
        try writer.writeAll("\n");
        for (self.runs) |*run| {
            try writer.print("{s:<24}", .{run.name});
            for (columns) |column| {
                try writer.writeAll(" ");
                const measured: bool = if (column.measured_where) |witness|
                    (run.lastOf(witness) orelse 0) > 0
                else
                    true;
                const logged: ?f32 = if (run.lastOf(column.name)) |number| @floatCast(number) else null;
                const value: ?f32 = if (measured) logged else null;
                try writeOptionalNumber(writer, value, 8, column.decimals);
            }
            try writer.writeAll("\n");
        }
        try writer.writeAll("\n");
    }

    /// THE KINEMATIC FLOWS: a line for each run that trained one - its latent and how far the latent's rebuilt takes
    /// are from the takes, a joint's mean in centimetres; the flow's updates and last loss; its rollouts' planted toe's
    /// slip raw and as shown to the tracker, their raw jitter, their switches between clips a minute - and under them
    /// the takes' own slip and jitter. Then THE CURVES, each run's rollouts' raw slip by the phase's minutes; and each
    /// run's displays, every way of showing its rollouts measured. Nothing for a night without a flow.
    fn writeFlows(self: *const RunsReport, writer: *Io.Writer) !void {
        var has_flow: bool = false;
        for (self.runs) |*run| {
            has_flow = has_flow or run.flow_measures.len > 0;
        }
        if (!has_flow) {
            return;
        }
        try writer.writeAll("THE KINEMATIC FLOWS (latent_fit.csv, flow_log.csv, flow_measures.csv, " ++
            "flow_branches.csv; slip and jitter in cm a frame, the paper's; novelty, a frame's distance from the " ++
            "nearest take frame, in the takes' steps, beside its floor: the takes rebuilt through the latent)\n\n");
        const row_format: []const u8 =
            "{s:<20} {s:<16} {s:>8} {s:>9} {s:>8} {s:>9} {s:>10} {s:>9} {s:>12} {s:>8} {s:>6}\n";
        try writer.print(row_format, .{
            "run",
            "latent",
            "joint cm",
            "updates",
            "loss",
            "slip raw",
            "slip shown",
            "jitter",
            "switches/min",
            "novelty",
            "floor",
        });
        var takes_line: []const u8 = "";
        for (self.runs) |*run| {
            if (run.flow_measures.len == 0) {
                continue;
            }
            // The latent's one line, after its header.
            var fit_lines: std.mem.SplitIterator(u8, .scalar) = splitScalar(u8, run.latent_fit, '\n');
            _ = fit_lines.next();
            const fit: []const u8 = fit_lines.next() orelse "";
            var latent_buffer: [32]u8 = undefined;
            const latent_kind: []const u8 = csvField(fit, 0) orelse "?";
            const latent_width: []const u8 = csvField(fit, 1) orelse "?";
            const latent_name: []const u8 = bufPrint(&latent_buffer, "{s} {s}", .{ latent_kind, latent_width }) catch
                latent_kind;
            var updates_buffer: [16]u8 = undefined;
            var loss_buffer: [16]u8 = undefined;
            var updates_text: []const u8 = "-";
            var loss_text: []const u8 = "-";
            const flow_log: *const NumberTable = &run.flow_log;
            if (flow_log.rows.len > 0) {
                const last_row: usize = flow_log.rows.len - 1;
                const updates: f64 = flow_log.numberAt(last_row, "update") orelse 0;
                const loss: f64 = flow_log.numberAt(last_row, "loss") orelse 0;
                updates_text = bufPrint(&updates_buffer, "{d:.0}", .{updates}) catch "-";
                loss_text = bufPrint(&loss_buffer, "{d:.4}", .{loss}) catch "-";
            }
            const raw_line: []const u8 = csvLineStarting(run.flow_measures, "rollouts", 0) orelse "";
            const shown_line: []const u8 = csvLineStarting(run.flow_measures, "rollouts", 1) orelse "";
            const branches_line: []const u8 = csvLineStarting(run.flow_branches, "all", 0) orelse "";
            if (csvLineStarting(run.flow_measures, "takes", 0)) |line| {
                takes_line = line;
            }
            try writer.print(row_format, .{
                run.name,
                latent_name,
                csvField(fit, 3) orelse "-",
                updates_text,
                loss_text,
                csvField(raw_line, 4) orelse "-",
                csvField(shown_line, 4) orelse "-",
                csvField(raw_line, 6) orelse "-",
                csvField(branches_line, 3) orelse "-",
                csvField(branches_line, 8) orelse "-",
                csvField(fit, 5) orelse "-",
            });
        }
        try writer.print("the takes themselves: a planted toe's slip {s} cm a frame, the jitter {s} cm\n\n", .{
            csvField(takes_line, 4) orelse "-",
            csvField(takes_line, 6) orelse "-",
        });
        // The rollouts as clips on Geno, beside the minute's own.
        try writer.writeAll("ON GENO (flow_clips.csv): the clips the tracker follows - the inverse kinematics' fit, " ++
            "cm (mean, worst); frames out of a joint's range; the worst jump, deg; the feet's slip by the judge's " ++
            "rule, cm/s\n\n");
        for (self.runs) |*run| {
            if (run.flow_clips.len == 0) {
                continue;
            }
            for ([2][]const u8{ "rollouts", "clips" }) |kind| {
                const line: []const u8 = csvLineStarting(run.flow_clips, kind, 0) orelse continue;
                const clips_format: []const u8 =
                    "{s:<20} {s:<9} fit {s:>7} / {s:>7}  out of range {s:>6}  jump {s:>7}  slip {s:>7}\n";
                try writer.print(clips_format, .{
                    run.name,
                    kind,
                    csvField(line, 2) orelse "-",
                    csvField(line, 3) orelse "-",
                    csvField(line, 4) orelse "-",
                    csvField(line, 7) orelse "-",
                    csvField(line, 8) orelse "-",
                });
            }
        }
        try writer.writeAll("\n");
        // The curves.
        try writer.writeAll("THE CURVES (flow_curve.csv): the same rollouts' raw slip, cm a frame; their switches " ++
            "between the clips a minute; their novelty, in the takes' steps - by the phase's minutes\n\n");
        const curve_measures: [3][2][]const u8 = .{
            .{ "slip raw", "foot_slip_cm" },
            .{ "switches/min", "switches_a_minute" },
            .{ "novelty", "novelty_steps" },
        };
        for (self.runs) |*run| {
            const curve: *const NumberTable = &run.flow_curve;
            if (curve.rows.len == 0) {
                continue;
            }
            for (curve_measures) |curve_measure| {
                const measure_name: []const u8 = curve_measure[0];
                const column: []const u8 = curve_measure[1];
                if (curve.numberAt(0, column) == null) {
                    continue;
                }
                try writer.print("{s:<20} {s:<13}", .{ run.name, measure_name });
                for (0..curve.rows.len) |row| {
                    const minutes: f64 = curve.numberAt(row, "minutes") orelse 0;
                    const value: f64 = curve.numberAt(row, column) orelse 0;
                    try writer.print(" {d:.0}: {d:.3}", .{ minutes, value });
                }
                try writer.writeAll("\n");
            }
        }
        // The displays.
        try writer.writeAll("\nTHE DISPLAYS (flow_display.csv): every rollout shown each way - slip and jitter, " ++
            "cm a frame\n\n");
        for (self.runs) |*run| {
            if (run.flow_display.len == 0) {
                continue;
            }
            var lines: std.mem.SplitIterator(u8, .scalar) = splitScalar(u8, run.flow_display, '\n');
            _ = lines.next();
            while (lines.next()) |line| {
                if (line.len == 0) {
                    continue;
                }
                const display: []const u8 = csvField(line, 0) orelse continue;
                try writer.print("{s:<20} {s:<28} slip {s:>8}  jitter {s:>8}\n", .{
                    run.name,
                    display,
                    csvField(line, 5) orelse "-",
                    csvField(line, 7) orelse "-",
                });
            }
        }
        try writer.writeAll("\n");
    }

    /// `text` right-aligned in a field of `width`, after a space: one cell of a table.
    fn writeCell(writer: *Io.Writer, text: []const u8, width: usize) !void {
        try writer.writeAll(" ");
        if (text.len < width) {
            try writer.splatByteAll(' ', width - text.len);
        }
        try writer.writeAll(text);
    }

    /// A count's cell, right-aligned in `width`.
    fn writeCountCell(writer: *Io.Writer, count: f64, width: usize) !void {
        var cell_buffer: [32]u8 = undefined;
        const cell: []const u8 = try bufPrint(&cell_buffer, "{d:.0}", .{count});
        try writeCell(writer, cell, width);
    }

    /// A share's cell - `part` of `whole`, a percentage - right-aligned in `width`; a dash where the whole is none.
    fn writeShareCell(writer: *Io.Writer, part: f64, whole: f64, width: usize) !void {
        if (!(whole > 0)) {
            try writeCell(writer, "-", width);
            return;
        }
        var cell_buffer: [32]u8 = undefined;
        const percent: f64 = 100 * part / whole;
        const cell: []const u8 = try bufPrint(&cell_buffer, "{d:.0}%", .{percent});
        try writeCell(writer, cell, width);
    }

    /// THE FIVE VERDICTS OF A GET-UP PROBE's FILE (`character_flow.GetUpVerdict`), counted from its lines - a rollout
    /// each (`FlowGetUpsLog`): each rollout read again from its columns - its head at its first frame, whether its head
    /// rose and how many seconds after its start - against its bar's rise (none where the bar's column is 0), by the
    /// run's probe (`probe`: its lying share, slack and fastest share). The file's `all` line counts three verdicts;
    /// late and lay on are only what it leaves, and their remedies differ - a flow that rises late wants a firmer
    /// goal, a flow that lies on wants more get-ups among its takes - so they are told apart here.
    fn getUpVerdictCounts(text: []const u8, probe: character_flow.GetUpProbe) EnumArray(GetUpVerdict, f64) {
        var counts: EnumArray(GetUpVerdict, f64) = .initFill(0);
        var lines: std.mem.SplitIterator(u8, .scalar) = splitScalar(u8, text, '\n');
        while (lines.next()) |line| {
            const first: []const u8 = csvField(line, 0) orelse continue;
            _ = parseInt(u32, first, 10) catch continue;
            const start_share: f32 = parseFloat(f32, csvField(line, 3) orelse continue) catch continue;
            const risen_text: []const u8 = csvField(line, 5) orelse continue;
            const rise_seconds: f32 = parseFloat(f32, csvField(line, 6) orelse continue) catch continue;
            const bar_rise_seconds: f32 = parseFloat(f32, csvField(line, 7) orelse continue) catch continue;
            const reading: character_flow.GetUpReading = .{
                .start_share = start_share,
                .has_risen = eql(u8, risen_text, "1"),
                .rise_seconds = rise_seconds,
            };
            const bar: character_flow.GetUpReading = .{
                .has_risen = bar_rise_seconds > 0,
                .rise_seconds = bar_rise_seconds,
            };
            counts.getPtr(reading.verdictAgainst(bar, probe)).* += 1;
        }
        return counts;
    }

    /// THE FLOWS' GET-UPS (`FlowGetUpsLog`): for each run whose flow probed its get-ups, a line a probe file
    /// (`ReportTexts.getup_probe_files`) - where its rollouts began, free or asked to rise: the rollouts, and their
    /// five verdicts counted from the rollouts' lines (`getUpVerdictCounts`) - begun standing (their start not held by
    /// the pose code), risen as their bars ask, too fast, late, lain on; then from the file's `all` line those that
    /// rose at all, the median rise, s; the starts' mean gap, cm a joint; the slip and the jitter, cm a frame; the
    /// median snap, m/s. Then the takes' own rise from the same lying frames. What tells two flows' get-ups apart - the
    /// first question asked of a flow meant to get a body up - and what a run that keeps a flow from another run's
    /// file reads of it again.
    fn writeFlowGetUps(self: *const RunsReport, writer: *Io.Writer) !void {
        const has_probes: bool = for (self.runs) |*run| {
            if (run.hasGetUpProbes()) {
                break true;
            }
        } else false;
        if (!has_probes) {
            return;
        }
        try writer.writeAll("THE FLOWS' GET-UPS (flow_getups.csv and its five twins): rollouts begun at lying " ++
            "poses - the takes' lying frames,\nsimulated falls' last frames, the lying frames at their window's " ++
            "edge - free, then asked to rise in their bars'\nseconds: the rollouts; their verdicts - begun " ++
            "standing, risen as their bars ask, too fast, late, lain on;\nrisen at all; the median rise, s; the " ++
            "starts' mean gap, cm a joint; slip and jitter, cm a frame; the median\nsnap, m/s\n\n");
        const name_width: usize = self.nameWidth();
        try writePadded(writer, "run", name_width);
        try writer.writeAll(" starts        rollouts standing as asked too fast  late lay on  rose rise s  gap cm " ++
            "  slip jitter   snap\n");
        // The verdicts in the table's order, each its cell's width.
        const verdicts = [_]GetUpVerdict{ .began_standing, .as_the_bar, .too_fast, .late, .lay_on };
        const verdict_widths = [verdicts.len]usize{ 9, 9, 9, 6, 7 };
        for (self.runs) |*run| {
            if (!run.hasGetUpProbes()) {
                continue;
            }
            const probe: character_flow.GetUpProbe = if (run.run) |recipe|
                recipe.task.reference.flow.getup_probe
            else
                .{};
            for (run.flow_getup_probes, ReportTexts.getup_probe_labels) |text, label| {
                const all_line: []const u8 = csvLineStarting(text, "all", 0) orelse continue;
                try writePadded(writer, run.name, name_width);
                try writer.print(" {s:<14}", .{label});
                try writeCountCell(writer, float64(numberedLineCount(text)), 8);
                const counts: EnumArray(GetUpVerdict, f64) = getUpVerdictCounts(text, probe);
                for (verdicts, verdict_widths) |verdict, width| {
                    try writeCountCell(writer, counts.get(verdict), width);
                }
                const all_widths = [_]usize{ 6, 7, 8, 7, 7, 7 };
                const all_columns = [all_widths.len]usize{ 3, 6, 8, 9, 10, 11 };
                for (all_columns, all_widths) |column, width| {
                    try writeCell(writer, csvField(all_line, column) orelse "-", width);
                }
                try writer.writeAll("\n");
            }
            // The takes from the same lying frames: the lying probe's last line.
            const lying_text: []const u8 = run.flow_getup_probes[0];
            if (csvLineStarting(lying_text, "takes", 0)) |takes_line| {
                try writePadded(writer, run.name, name_width);
                try writer.print(" the takes from the same lying frames: {s} rose before their range ends, the " ++
                    "median rise {s} s\n", .{ csvField(takes_line, 1) orelse "-", csvField(takes_line, 2) orelse "-" });
            }
        }
        try writer.writeAll("\n");
    }

    /// The rises' columns of the round log by their origin (`SuperTrackLog.Line`): each origin's label, then its
    /// rises, those replaced before their character came back, and those it came back after.
    const rise_origins = [_][4][]const u8{
        .{ "mocap", "mocap_rises", "mocap_rises_replaced", "mocap_rise_returns" },
        .{ "flow", "flow_rises", "flow_rises_replaced", "flow_rise_returns" },
        .{ "live", "live_rises", "live_rises_replaced", "live_rise_returns" },
        .{ "kept", "kept_rises", "kept_rises_replaced", "kept_rise_returns" },
    };

    /// THE RISES IN TRAINING (`SuperTrackLog.Line`): for each run whose rounds gave rises, in each bin of the
    /// training's table (`trainingBins`, between the judge's iterations): the fallen starts and the share come back
    /// from; each origin's rises - the motion capture's, the flow's baked as ways, the live get-ups', the kept rises
    /// made ways - and the share that brought their character back, its returns over its rises less those another
    /// rise replaced; then the live
    /// get-ups sampled, never risen, refused by the audit on Geno, the still bodies that waited for a slot, and the
    /// slots free at the bin's rounds' ends, on average. What a run of live get-ups is read by beside its control:
    /// whether the bodies it served came back more often, and what kept the others from being served. Memory: its
    /// scratch in `arena`.
    fn writeRises(self: *const RunsReport, arena: Allocator, writer: *Io.Writer) !void {
        const bins: TrainingBins = try self.trainingBins(arena);
        const bin_count: usize = bins.count();
        if (bin_count == 0) {
            return;
        }
        const rises_of: []bool = try arena.alloc(bool, self.runs.len);
        var has_rises: bool = false;
        for (self.runs, rises_of) |*run, *run_has_rises| {
            var rise_count: f64 = run.log.sumOf("live_sampled");
            for (rise_origins) |origin| {
                rise_count += run.log.sumOf(origin[1]);
            }
            run_has_rises.* = rise_count > 0;
            has_rises = has_rises or run_has_rises.*;
        }
        if (!has_rises) {
            return;
        }
        try writer.writeAll("THE RISES IN TRAINING (log.csv) - in each bin between the judge's iterations: the " ++
            "fallen starts and the share come\nback from; each origin's rises - the motion capture's, the flow's " ++
            "baked, the live ones, the kept ones - and the share\nthat brought their character back; the live " ++
            "get-ups ended with their character risen on them, or lost with its\nepisode; those sampled, never " ++
            "risen, refused by the audit; the still bodies that waited for a slot; the slots\nfree at a round's " ++
            "end, on average\n\n");
        const name_width: usize = self.nameWidth();
        try writePadded(writer, "run", name_width);
        try writer.writeAll(" iterations  fallen  back   mocap  back    flow  back    live  back    kept  back  " ++
            "risen  lost  sampled not risen refused  waited  free\n");
        for (self.runs, rises_of) |*run, run_has_rises| {
            if (!run_has_rises) {
                continue;
            }
            const counted: []const TrainingBin = try run.trainingBins(arena, bins, self.logStepsPerSecond(run));
            const fallen_starts: []const f64 = try run.columnInBins(arena, bins, "fallen_starts");
            const fallen_returns: []const f64 = try run.columnInBins(arena, bins, "fallen_returns");
            var origin_sums: [rise_origins.len][3][]const f64 = undefined;
            for (rise_origins, &origin_sums) |origin, *sums| {
                for (sums, origin[1..]) |*column_sums, column| {
                    column_sums.* = try run.columnInBins(arena, bins, column);
                }
            }
            const live_columns = [_][]const u8{
                "live_risen",
                "live_lost",
                "live_sampled",
                "live_not_risen",
                "live_refused",
                "live_waited",
            };
            var live_sums: [live_columns.len][]const f64 = undefined;
            for (&live_sums, live_columns) |*column_sums, column| {
                column_sums.* = try run.columnInBins(arena, bins, column);
            }
            const slots_free: []const f64 = try run.columnInBins(arena, bins, "live_slots_free");
            for (counted, 0..) |bin, bin_index| {
                if (bin.rounds == 0) {
                    continue;
                }
                const span: TrainingBins.Span = bins.span(bin_index);
                var span_buffer: [40]u8 = undefined;
                const span_text: []const u8 = if (span.through) |through|
                    try bufPrint(&span_buffer, "{d}-{d}", .{ span.after, through })
                else
                    try bufPrint(&span_buffer, "{d}-", .{span.after});
                try writePadded(writer, run.name, name_width);
                try writeCell(writer, span_text, 10);
                try writeCountCell(writer, fallen_starts[bin_index], 7);
                try writeShareCell(writer, fallen_returns[bin_index], fallen_starts[bin_index], 5);
                for (origin_sums) |sums| {
                    const rises: f64 = sums[0][bin_index];
                    const replaced: f64 = sums[1][bin_index];
                    const returns: f64 = sums[2][bin_index];
                    try writeCountCell(writer, rises, 7);
                    try writeShareCell(writer, returns, rises - replaced, 5);
                }
                const live_widths = [live_columns.len]usize{ 6, 5, 8, 9, 7, 7 };
                for (live_sums, live_widths) |column_sums, width| {
                    try writeCountCell(writer, column_sums[bin_index], width);
                }
                const mean_slots_free: f64 = slots_free[bin_index] / float64(bin.rounds);
                var free_buffer: [32]u8 = undefined;
                const free_text: []const u8 = try bufPrint(&free_buffer, "{d:.1}", .{mean_slots_free});
                try writeCell(writer, free_text, 5);
                try writer.writeAll("\n");
            }
        }
        try writer.writeAll("\n");
    }

    /// THE WAY BACK A RETURNS' PROBE's LINE WAS SHOWN, by its label's ending: none - the plain probe; the rule's, the
    /// motion capture's rises among them (" on ways"); or get-ups made for the body's own lie (" on live",
    /// `robot_track.ReturnProbe.live_rises`).
    const ProbeWay = enum {
        none,
        rule,
        live,

        fn ofLabel(label: []const u8) ProbeWay {
            if (endsWith(u8, label, " on ways")) {
                return .rule;
            }
            if (endsWith(u8, label, " on live")) {
                return .live;
            }
            return .none;
        }

        fn text(way: ProbeWay) []const u8 {
            return switch (way) {
                .none => "none",
                .rule => "rule's",
                .live => "live",
            };
        }
    };

    /// THE RETURNS' PROBE's GROUPS (`writeReturnsProbe`): a kind of start, and for a fallen one whether its reference
    /// rises from the very lie - the get-up clip's own lying frame - or stands over the body; null for the others.
    const ProbeGroup = struct {
        label: []const u8,
        kind: robot_track.ReturnKind,
        rising_reference: ?bool,
    };
    const probe_groups = [_]ProbeGroup{
        .{ .label = "fallen, standing reference", .kind = .fallen, .rising_reference = false },
        .{ .label = "fallen, the get-up's own lie", .kind = .fallen, .rising_reference = true },
        .{ .label = "drifted", .kind = .drifted, .rising_reference = null },
        .{ .label = "blended", .kind = .blended, .rising_reference = null },
    };

    /// THE WAYS A RETURNS' PROBE's STARTS ARE SHOWN, in the order the report lists them (`ProbeWay`).
    const probe_ways = [_]ProbeWay{ .none, .rule, .live };

    /// THE COME-BACK CURVE's SECONDS (`ReturnsCount.back_by`): the share of a kind's starts back by each of these - a
    /// survival curve turned over. Two runs' curves side by side say what a mean time hides: one brings half back in
    /// a second and leaves the rest down, another brings all back slowly; the first has the quicker mean, the second
    /// the higher end.
    const come_back_seconds = [_]f64{ 1, 2, 3, 4, 6 };

    /// A RETURNS' PROBE's STARTS COUNTED (`returnsCountAt`): the starts; those up - stayed up, or got up from the
    /// floor; those back - up, in pose and in place at once; the seconds to back, summed over those back; and those
    /// back by each of `come_back_seconds`.
    const ReturnsCount = struct {
        starts: f64 = 0,
        up: f64 = 0,
        back: f64 = 0,
        back_seconds: f64 = 0,
        back_by: [come_back_seconds.len]f64 = @splat(0),
    };

    /// THE STARTS OF `group` SHOWN `way` that `run`'s returns' probe made at `iteration`, its clips pooled
    /// (`writeReturnsProbe`, `writeOneScreen`): a fallen group's split by whether its reference is the get-up clip
    /// rising from the very lie (`ProbeGroup.rising_reference`).
    fn returnsCountAt(
        run: *const ReportRun,
        iteration: u64,
        group: ProbeGroup,
        way: ProbeWay,
    ) ReturnsCount {
        const getup_label: []const u8 = GenoMotion.getup.label();
        var count: ReturnsCount = .{};
        for (run.returns) |read_line| {
            const line_iteration: u64 = run.iterationOfBatch(read_line.batch) orelse continue;
            const line: robot_track.ReturnLine = read_line.line;
            const line_way: ProbeWay = .ofLabel(read_line.clip);
            const is_in_group: bool = line_iteration == iteration and line_way == way and line.kind == group.kind;
            if (!is_in_group) {
                continue;
            }
            if (group.rising_reference) |rising| {
                const is_getup_clip: bool = startsWith(u8, read_line.clip, getup_label);
                if (is_getup_clip != rising) {
                    continue;
                }
            }
            count.starts += 1;
            const is_up: bool = line.stayed_up or line.got_up_steps > 0;
            count.up += float64(@intFromBool(is_up));
            if (line.isBack()) {
                count.back += 1;
                const steps_to_back: f64 = float64(line.back_steps);
                count.back_seconds += steps_to_back * line.step_seconds;
                // Compared in decisions, each mark rounded to a whole one: a return at exactly 4 s is back by 4 s,
                // whatever a decision's seconds round to.
                for (come_back_seconds, &count.back_by) |by_seconds, *back_by| {
                    const by_steps: f64 = @round(by_seconds / line.step_seconds);
                    back_by.* += float64(@intFromBool(steps_to_back <= by_steps));
                }
            }
        }
        return count;
    }

    /// THE RETURNS' PROBE (`ReturnLog`, `robot_track.probeReturns`): for each run that probed its returns, at the
    /// newest iteration it shares with the control and at its own newest, its starts pooled over the clips by group
    /// (`probe_groups`) and by the way back shown (`ProbeWay`): none, the ways' rule's (the lines labelled "<clip> on
    /// ways"), and get-ups made for the body's own lie (the live probe's, "<clip> on live") - the starts; those up -
    /// stayed up, or got up from the floor; those back - up, in pose and in place at once; the mean seconds to back;
    /// and the come-back curve, the share of the starts back by 1, 2, 3, 4 and 6 s (`come_back_seconds`). The judge's
    /// fixed starts: what the training's rises say, read on starts that never change. Memory: its scratch in `arena`.
    fn writeReturnsProbe(
        self: *const RunsReport,
        arena: Allocator,
        writer: *Io.Writer,
    ) !void {
        const has_returns: bool = for (self.runs) |*run| {
            if (run.returns.len > 0) {
                break true;
            }
        } else false;
        if (!has_returns) {
            return;
        }
        try writer.writeAll("THE RETURNS' PROBE (returns.csv) - at the newest iteration each run shares with the " ++
            "control, and at its own newest:\nthe starts of each kind pooled over the clips, with no way, shown " ++
            "the rule's way, and given get-ups from their own lie\n(live); those up (stayed up, or got up from the " ++
            "floor); those back (up, in pose and in place); the mean seconds to\nback; the come-back curve - the " ++
            "share of the starts back by 1, 2, 3, 4 and 6 s\n\n");
        const name_width: usize = self.nameWidth();
        try writePadded(writer, "run", name_width);
        try writer.writeAll(" iteration starts                        way     starts    up  back  back s  by 1s    " ++
            "2s    3s    4s    6s\n");
        for (self.runs) |*run| {
            if (run.returns.len == 0) {
                continue;
            }
            const shared: ?u64 = try self.sharedIteration(arena, run);
            const newest: ?u64 = run.lastJudgedIteration();
            const iterations = [2]?u64{ shared, if (newest == shared) null else newest };
            for (iterations) |maybe_iteration| {
                const iteration: u64 = maybe_iteration orelse continue;
                for (probe_groups) |group| {
                    for (probe_ways) |way| {
                        const count: ReturnsCount = returnsCountAt(run, iteration, group, way);
                        if (count.starts == 0) {
                            continue;
                        }
                        try writePadded(writer, run.name, name_width);
                        var iteration_buffer: [24]u8 = undefined;
                        const iteration_text: []const u8 = try bufPrint(&iteration_buffer, "{d}", .{iteration});
                        try writeCell(writer, iteration_text, 9);
                        try writer.print(" {s:<29} {s:<7}", .{ group.label, way.text() });
                        try writeCountCell(writer, count.starts, 6);
                        try writeCountCell(writer, count.up, 5);
                        try writeCountCell(writer, count.back, 5);
                        if (count.back > 0) {
                            var seconds_buffer: [24]u8 = undefined;
                            const seconds_text: []const u8 =
                                try bufPrint(&seconds_buffer, "{d:.2}", .{count.back_seconds / count.back});
                            try writeCell(writer, seconds_text, 7);
                        } else {
                            try writeCell(writer, "-", 7);
                        }
                        for (count.back_by) |back_by| {
                            try writeShareCell(writer, back_by, count.starts, 6);
                        }
                        try writer.writeAll("\n");
                    }
                }
            }
        }
        try writer.writeAll("\n");
    }

    /// THE DEVICE's TIME BY KERNEL (`kernel_times.csv`): for every run that timed its kernels, the longest few, as the
    /// file has them sorted.
    fn writeKernels(self: *const RunsReport, writer: *Io.Writer) !void {
        const kernels_shown: usize = 16;
        for (self.runs) |*run| {
            if (run.kernel_times.len == 0) {
                continue;
            }
            try writer.print("THE DEVICE's TIME BY KERNEL - {s}, the {d} longest (kernel_times.csv)\n\n", .{
                run.name,
                kernels_shown,
            });
            const title_format: []const u8 = "{s:<12} {s:<36} {s:>10} {s:>12} {s:>7}\n";
            try writer.print(title_format, .{ "pipe", "kernel", "dispatches", "ms", "share" });
            var lines: std.mem.SplitIterator(u8, .scalar) = splitScalar(u8, run.kernel_times, '\n');
            _ = lines.next();
            var shown: usize = 0;
            while (lines.next()) |line_text| {
                if (shown == kernels_shown) {
                    break;
                }
                var fields: std.mem.SplitIterator(u8, .scalar) = splitScalar(u8, line_text, ',');
                const pipe: []const u8 = fields.next() orelse continue;
                const kernel: []const u8 = fields.next() orelse continue;
                const dispatches: []const u8 = fields.next() orelse continue;
                const gpu_ms: []const u8 = fields.next() orelse continue;
                const share: []const u8 = fields.next() orelse continue;
                try writer.print(title_format, .{ pipe, kernel, dispatches, gpu_ms, share });
                shown += 1;
            }
            try writer.writeAll("\n");
        }
    }

    /// A SHARE ON THE ONE SCREEN (`writeOneScreen`): the part of a whole a run is marked by - the pushes it came back
    /// from, of those made; its starts back, of those begun.
    const Share = struct {
        part: f64,
        whole: f64,
    };

    /// WHICH PROBE's SHARE (`probeShareAt`): the recovery probe's pushes come back from at a speed, m/s, or the
    /// returns' probe's starts of a group back, shown a way.
    const ProbeReading = union(enum) {
        pushes: f32,
        returns: ProbeReturns,

        const ProbeReturns = struct {
            group: ProbeGroup,
            way: ProbeWay,
        };
    };

    /// `run`'s share by `reading` at `iteration`, or null where it has none there. Memory: the probe's lines in
    /// `arena`.
    fn probeShareAt(
        run: *const ReportRun,
        arena: Allocator,
        reading: ProbeReading,
        iteration: u64,
    ) !?Share {
        switch (reading) {
            .pushes => |speed| {
                const band: robot_track.RecoveryBand = try run.probeAt(arena, iteration, speed) orelse return null;
                const share: Share = .{ .part = float64(band.cameBack()), .whole = float64(band.pushes) };
                return share;
            },
            .returns => |returns| {
                const count: ReturnsCount = returnsCountAt(run, iteration, returns.group, returns.way);
                if (count.starts == 0) {
                    return null;
                }
                const share: Share = .{ .part = count.back, .whole = count.starts };
                return share;
            },
        }
    }

    /// `run` AGAINST THE CONTROL BY A PROBE (`shareMark`): its share by `reading` at `iteration` against the
    /// control's there, the control's repeats' largest gap from it in the same reading - each repeat at the iteration
    /// it shares with the control - the second yardstick. Memory: the probes' lines in `arena`.
    fn probeMark(
        self: *const RunsReport,
        arena: Allocator,
        run: *const ReportRun,
        reading: ProbeReading,
        iteration: u64,
    ) !Mark {
        const control_run: *const ReportRun = &self.runs[self.control];
        const share: Share = try probeShareAt(run, arena, reading, iteration) orelse return .missing;
        const control_share: Share = try probeShareAt(control_run, arena, reading, iteration) orelse return .missing;
        var repeats_gap: ?f64 = null;
        for (self.runs, self.is_repeat) |*repeat, is_repeat| {
            if (!is_repeat) {
                continue;
            }
            const repeat_iteration: u64 = try self.sharedIteration(arena, repeat) orelse continue;
            const repeat_share: Share = try probeShareAt(repeat, arena, reading, repeat_iteration) orelse continue;
            const control_then: Share = try probeShareAt(control_run, arena, reading, repeat_iteration) orelse continue;
            const both_counted: bool = repeat_share.whole > 0 and control_then.whole > 0;
            if (!both_counted) {
                continue;
            }
            const repeat_rate: f64 = repeat_share.part / repeat_share.whole;
            const control_rate: f64 = control_then.part / control_then.whole;
            const gap: f64 = @abs(repeat_rate - control_rate);
            repeats_gap = if (repeats_gap) |gap_so_far| @max(gap_so_far, gap) else gap;
        }
        return shareMark(share.part, share.whole, control_share.part, control_share.whole, repeats_gap);
    }

    /// THE TRAINING's FALLEN STARTS COME BACK FROM (`writeRises`), run `run_index`'s against the control's, in the
    /// newest bin of the training's table where both had fallen starts (`shareMark`), the repeats' largest gap there
    /// the second yardstick; missing where they shared none. `starts` and `returns` hold each run's sums in each bin
    /// (`ReportRun.columnInBins`), in the runs' order.
    fn fallenMark(
        self: *const RunsReport,
        run_index: usize,
        starts: []const []const f64,
        returns: []const []const f64,
    ) Mark {
        const control: usize = self.control;
        var bin_index: usize = starts[run_index].len;
        while (bin_index > 0) {
            bin_index -= 1;
            const run_starts: f64 = starts[run_index][bin_index];
            const control_starts: f64 = starts[control][bin_index];
            const both_started: bool = run_starts > 0 and control_starts > 0;
            if (!both_started) {
                continue;
            }
            const control_returns: f64 = returns[control][bin_index];
            const control_rate: f64 = control_returns / control_starts;
            var repeats_gap: ?f64 = null;
            for (self.is_repeat, 0..) |is_repeat, repeat_index| {
                const repeat_starts: f64 = starts[repeat_index][bin_index];
                const is_counted: bool = is_repeat and repeat_starts > 0;
                if (!is_counted) {
                    continue;
                }
                const repeat_rate: f64 = returns[repeat_index][bin_index] / repeat_starts;
                const gap: f64 = @abs(repeat_rate - control_rate);
                repeats_gap = if (repeats_gap) |gap_so_far| @max(gap_so_far, gap) else gap;
            }
            const run_returns: f64 = returns[run_index][bin_index];
            return shareMark(run_returns, run_starts, control_returns, control_starts, repeats_gap);
        }
        return .missing;
    }

    /// `run` AGAINST THE CONTROL BY THE JUDGE (`writeJudged`): their pooled judgements at `iteration`
    /// (`AgainstControl`), beyond the repeats' gap; missing without an iteration or a judgement there. Memory: the
    /// judgements' scratch in `arena`.
    fn judgeMark(
        self: *const RunsReport,
        arena: Allocator,
        run: *const ReportRun,
        iteration: ?u64,
        repeats_gap: ?f32,
    ) !Mark {
        const at: u64 = iteration orelse return .missing;
        const control_run: *const ReportRun = &self.runs[self.control];
        const judged: robot_track.Judgement = try run.pooledAt(arena, at) orelse return .missing;
        const control_judged: robot_track.Judgement = try control_run.pooledAt(arena, at) orelse return .missing;
        const against: AgainstControl = .of(.of(judged), .of(control_judged), repeats_gap);
        return .ofVerdict(against.verdict());
    }

    /// `text` as a line: without the spaces at its end, then a newline.
    fn writeTrimmedLine(writer: *Io.Writer, text: []const u8) !void {
        try writer.writeAll(trimEnd(u8, text, " "));
        try writer.writeAll("\n");
    }

    /// WHAT EVERY LINE OF THE ONE SCREEN IS MARKED FROM (`writeOneScreen`): each run's training bins, in the runs'
    /// order (`ReportRun.trainingBins`), and the repeats' gaps in them; each run's fallen starts and their returns in
    /// the same bins; the repeats' gap in the judge's pooled failure rate; the recovery probe's speeds; and whether
    /// any run probed its returns.
    const OneScreenReadings = struct {
        counted: []const []TrainingBin,
        training_gaps: []const ?f32,
        fallen_starts: []const []const f64,
        fallen_returns: []const []const f64,
        judge_gap: ?f32,
        speeds: []const f32,
        has_returns: bool,

        /// The characters the pushes' marks take: a speed's 5 each, and at least the header's 7.
        fn pushesWidth(readings: OneScreenReadings) usize {
            return @max(readings.speeds.len * 5, 7);
        }
    };

    /// ONE RUN's MARKS ON THE ONE SCREEN (`writeOneScreen`), after its name and its iteration, each column as wide as
    /// its header: the training's bins marked better and worse, of those compared - "+3 -0 /12" - in 15 characters;
    /// the fallen starts' mark in 8 and the judge's in 6, each after a space; each speed's in 5, after four spaces;
    /// then the returns' probe's, a kind of start in 10 - its ways' three marks a space apart. A repeat is named at the
    /// line's end. `run_index`: the run's place in the report; `compared_at`: the iteration it shares with the
    /// control, null for none. Memory: its scratch in `arena`.
    fn writeOneScreenMarks(
        self: *const RunsReport,
        arena: Allocator,
        writer: *Io.Writer,
        readings: OneScreenReadings,
        run_index: usize,
        compared_at: ?u64,
    ) !void {
        const run: *const ReportRun = &self.runs[run_index];
        // The training's bins, counted by their marks.
        var better_bins: usize = 0;
        var worse_bins: usize = 0;
        var compared_bins: usize = 0;
        const run_bins: []const TrainingBin = readings.counted[run_index];
        const control_bins: []const TrainingBin = readings.counted[self.control];
        for (run_bins, control_bins, readings.training_gaps) |bin, control_bin, gap| {
            const mark: Mark = trainingMark(bin, control_bin, gap);
            better_bins += @intFromBool(mark == .better);
            worse_bins += @intFromBool(mark == .worse);
            compared_bins += @intFromBool(mark != .missing);
        }
        var training_buffer: [48]u8 = undefined;
        const training_text: []const u8 = if (compared_bins > 0)
            try bufPrint(&training_buffer, "+{d} -{d} /{d}", .{ better_bins, worse_bins, compared_bins })
        else
            "";
        try writer.writeAll("  ");
        try writePadded(writer, training_text, 13);
        const fallen: Mark = self.fallenMark(run_index, readings.fallen_starts, readings.fallen_returns);
        const judge: Mark = try self.judgeMark(arena, run, compared_at, readings.judge_gap);
        try writer.print(" {c}      " ++ " {c}    ", .{ fallen.char(), judge.char() });
        var pushes_text: Io.Writer.Allocating = .init(arena);
        for (readings.speeds) |speed| {
            const mark: Mark = if (compared_at) |iteration|
                try self.probeMark(arena, run, .{ .pushes = speed }, iteration)
            else
                .missing;
            try pushes_text.writer.print("    {c}", .{mark.char()});
        }
        try writePadded(writer, pushes_text.written(), readings.pushesWidth());
        if (readings.has_returns) {
            try writer.writeAll(" ");
            for (probe_groups) |group| {
                try writer.writeAll(" ");
                for (probe_ways, 0..) |way, way_index| {
                    const reading: ProbeReading = .{ .returns = .{ .group = group, .way = way } };
                    const mark: Mark = if (compared_at) |iteration|
                        try self.probeMark(arena, run, reading, iteration)
                    else
                        .missing;
                    const separator: []const u8 = if (way_index + 1 < probe_ways.len) " " else "    ";
                    try writer.print("{c}{s}", .{ mark.char(), separator });
                }
            }
        }
        if (self.is_repeat[run_index]) {
            try writer.writeAll(" a repeat");
        }
    }

    /// THE NIGHT IN ONE SCREEN, the report's first table: a line a run, each reading by which the tables below mark a
    /// run against the control reduced to its marks (`Mark`), so that a phone's screen says which runs moved and in
    /// which reading, and the table that column stands for says why:
    ///
    ///     training   THE TRAINING BY ITERATION   its bins marked better and worse, of those compared
    ///     fallen     THE RISES IN TRAINING       the fallen starts come back from, in the newest bin both had them
    ///     judge      THE JUDGE                   the verdict at the iteration both were last judged at
    ///     pushes     THE RECOVERY PROBE          the pushes come back from at each speed, at that iteration
    ///     returns    THE RETURNS' PROBE          each kind of start back on each way - none, the rule's, live - there
    ///
    /// Each mark is made at about 95%, so among twenty one may be chance; a repeat's marks are the noise itself. The
    /// control's line names it. Memory: its scratch in `arena`.
    fn writeOneScreen(
        self: *const RunsReport,
        arena: Allocator,
        writer: *Io.Writer,
    ) !void {
        const control_run: *const ReportRun = &self.runs[self.control];
        const name_width: usize = self.nameWidth();
        const speeds: []const f32 = try self.probedSpeeds(arena);
        const has_returns: bool = for (self.runs) |*run| {
            if (run.returns.len > 0) {
                break true;
            }
        } else false;
        // The training's bins: every run's counted, the repeats' gaps in them, the fallen starts and their returns.
        const bins: TrainingBins = try self.trainingBins(arena);
        const counted: [][]TrainingBin = try arena.alloc([]TrainingBin, self.runs.len);
        const fallen_starts: [][]const f64 = try arena.alloc([]const f64, self.runs.len);
        const fallen_returns: [][]const f64 = try arena.alloc([]const f64, self.runs.len);
        for (self.runs, counted, fallen_starts, fallen_returns) |*run, *run_bins, *starts, *returns| {
            run_bins.* = try run.trainingBins(arena, bins, self.logStepsPerSecond(run));
            starts.* = try run.columnInBins(arena, bins, "fallen_starts");
            returns.* = try run.columnInBins(arena, bins, "fallen_returns");
        }
        const readings: OneScreenReadings = .{
            .counted = counted,
            .training_gaps = try self.trainingRepeatsGaps(arena, counted),
            .fallen_starts = fallen_starts,
            .fallen_returns = fallen_returns,
            .judge_gap = try self.repeatsGap(arena),
            .speeds = speeds,
            .has_returns = has_returns,
        };
        try writer.print("THE NIGHT IN ONE SCREEN - each run against the control, {s}, at the iteration both " ++
            "were last judged at:\n+ better beyond the noise, - worse, . within it, blank where either lacks the " ++
            "reading - each mark at\nabout 95%, so one in twenty may be chance. The tables below say why: " ++
            "training, THE TRAINING BY ITERATION\n(its bins marked better and worse, of those compared); fallen, " ++
            "THE RISES IN TRAINING (the fallen starts come\nback from, its newest bin); judge, THE JUDGE; pushes, " ++
            "THE RECOVERY PROBE (at each speed, m/s); returns,\nTHE RETURNS' PROBE (each kind of start back, shown " ++
            "no way, the rule's and live)\n", .{control_run.name});
        // Without a repeat the only yardstick left is the counts' error, which a second seed of one recipe exceeds.
        const has_repeat: bool = for (self.is_repeat) |is_repeat| {
            if (is_repeat) {
                break true;
            }
        } else false;
        if (!has_repeat) {
            try writer.writeAll("No repeat of the control: each mark reads the counts' errors alone, which a second " ++
                "seed of one recipe\nexceeds - the training's bins most of all.\n");
        }
        try writer.writeAll("\n");
        // The headers, each column as wide as the marks under it (`writeOneScreenMarks`). Each line is made whole
        // first, so that the spaces of the columns it leaves empty at its end can go.
        const pushes_width: usize = readings.pushesWidth();
        var title_line: Io.Writer.Allocating = .init(arena);
        try writePadded(&title_line.writer, "run", name_width);
        try title_line.writer.writeAll(" iteration" ++ "  training     " ++ " fallen " ++ " judge");
        try writePadded(&title_line.writer, if (speeds.len > 0) " pushes" else "", pushes_width);
        if (has_returns) {
            try title_line.writer.writeAll("  returns' probe, by way");
        }
        try writeTrimmedLine(writer, title_line.written());
        var units_line: Io.Writer.Allocating = .init(arena);
        try writePadded(&units_line.writer, "", name_width);
        try units_line.writer.writeAll("          " ++ "  bins + - /n  " ++ " back   " ++ "      ");
        for (speeds) |speed| {
            try units_line.writer.print(" {d:>4.1}", .{speed});
        }
        if (has_returns) {
            const speeds_width: usize = speeds.len * 5;
            try units_line.writer.splatByteAll(' ', pushes_width - speeds_width);
            try units_line.writer.writeAll("  standing  own lie   drifted   blended");
        }
        try writeTrimmedLine(writer, units_line.written());
        for (self.runs, 0..) |*run, index| {
            var line: Io.Writer.Allocating = .init(arena);
            const line_writer: *Io.Writer = &line.writer;
            try writePadded(line_writer, run.name, name_width);
            const is_control: bool = index == self.control;
            const compared_at: ?u64 = if (is_control)
                run.lastJudgedIteration()
            else
                try self.sharedIteration(arena, run);
            if (compared_at) |iteration| {
                try line_writer.print(" {d:>9}", .{iteration});
            } else {
                try line_writer.print(" {s:>9}", .{"-"});
            }
            if (is_control) {
                try line_writer.writeAll("  the control");
            } else {
                try self.writeOneScreenMarks(arena, line_writer, readings, index, compared_at);
            }
            try writeTrimmedLine(writer, line.written());
        }
        try writer.writeAll("\n");
    }

    /// THE WHOLE REPORT, its sections in the order a reader meets them - each a table, most left out where no run
    /// has what they read:
    ///
    ///     THE NIGHT IN ONE SCREEN     every table's marks           which runs moved, and in which reading
    ///     THE RUNS                    run.zon, status.zon, log.csv  how far each run got, where its time went
    ///     THE KINEMATIC FLOWS         flow_log.csv, latent_fit.csv  each flow's training and its rollouts' motion
    ///     THE FLOWS' GET-UPS          flow_getups.csv, its twins    a flow's get-ups, by their five verdicts
    ///     THE TRAINING BY ITERATION   log.csv                       the training's time to failure, bin by bin
    ///     THE RISES IN TRAINING       log.csv                       the rises the training gave, by origin
    ///     THE JUDGE                   judge.csv                     each run against the control, same iteration
    ///     BY ITERATION                judge.csv                     each run's judged learning curve
    ///     THE BAR                     log.csv, judge.csv            each run beside BlinkMimic's logs
    ///     THE RECOVERY PROBE          recovery.csv                  the pushes each policy came back from
    ///     THE HALF-WAY SPEED          recovery.csv                  the push it comes back from half the time
    ///     THE RETURNS AT THE NEWEST   recovery.csv                  the newest probe's pushes, by their fate
    ///     THE RETURNS' PROBE          returns.csv                   each kind's starts back, and by when
    ///     THE STUDENTS                student_judge.csv             each student flow beside its policy
    ///     CLIP BY CLIP                judge.csv                     each clip's judged time to failure
    ///     AT EACH RUN's END           log.csv                       the log's last round
    ///     THE DEVICE's TIME BY KERNEL kernel_times.csv              the longest kernels
    ///
    /// Every run is read against the control at the same iteration, never the same minute. Memory: its scratch in
    /// `arena`.
    pub fn write(self: *const RunsReport, arena: Allocator, writer: *Io.Writer) !void {
        try self.writeOneScreen(arena, writer);
        try self.writeRuns(writer);
        try self.writeFlows(writer);
        try self.writeFlowGetUps(writer);
        try self.writeTraining(arena, writer);
        try self.writeRises(arena, writer);
        try self.writeJudged(arena, writer);
        try self.writeCurves(arena, writer);
        try self.writeBar(arena, writer);
        try self.writeProbe(arena, writer);
        try self.writeHalfWay(arena, writer);
        try self.writeReturns(arena, writer);
        try self.writeReturnsProbe(arena, writer);
        try self.writeStudents(arena, writer);
        try self.writeClips(arena, writer);
        try self.writeEnds(writer);
        try self.writeKernels(writer);
    }
};

/// A judgement of 20 starts over 2,000 steps of 1/60 s, `failures` of them losing the reference - each failing start
/// after 2,000 / 20 steps, so that its standard error is a number.
fn reportTestJudgement(failures: usize) robot_track.Judgement {
    const starts: usize = 20;
    const watched_steps: usize = 2000;
    const start_steps: f64 = float64(watched_steps) / float64(starts);
    const judgement: robot_track.Judgement = .{
        .starts = starts,
        .failures = failures,
        .reached_end = starts - failures,
        .watched_steps = watched_steps,
        .reward_sum = 0,
        .frame_time = 1.0 / 60.0,
        .tracked_steps_squares = float64(starts) * start_steps * start_steps,
        .failed_starts_steps = float64(failures) * start_steps,
    };
    return judgement;
}

/// One judgement of the report's test: its iteration, how many of each clip's 20 starts lose the reference, and how
/// many of each clip's 16 pushes of 1 m/s its probe keeps the reference through - half as many of its 16 of 2 m/s.
const ReportTestJudged = struct {
    iteration: u64,
    failures: usize,
    kept: u32 = 10,
};

/// A speed's `pushes` of the report's test, `kept` of them kept, as a probe writes them: two directions' bands, ahead
/// and behind, half the pushes each - the odd kept one ahead.
fn reportTestBands(speed: f32, pushes: usize, kept: usize) [2]robot_track.RecoveryBand {
    const kept_behind: usize = kept / 2;
    const bands = [2]robot_track.RecoveryBand{
        .{ .speed = speed, .direction = .ahead, .pushes = pushes / 2, .kept = kept - kept_behind },
        .{ .speed = speed, .direction = .behind, .pushes = pushes / 2, .kept = kept_behind },
    };
    return bands;
}

/// A run's files made for the report's test: its recipe - the control's, or another seed's, or another critic
/// width's - and a log of 40 rounds of training over 10 minutes, 300 decisions watched a round, 10 failures a round in
/// the first 20 and `late_failures` after, its label share 1 until iteration 10, then 0.5; judge.csv's lines for two
/// clips, the servo's at iteration 0 then the policy's at each of `judged` in turn, each clip's starts losing the
/// reference at its `failures` of 20 starts over 2,000 steps; and recovery.csv's, a probe with each judgement in two
/// directions (`reportTestBands`) - the servo keeping its reference through 4 of 16 pushes of 1 m/s and 2 of 2 m/s.
/// Memory: every text in `arena`, zero-ended where its parser asks.
fn reportTestTexts(
    arena: Allocator,
    name: []const u8,
    seed: u64,
    critic_hidden: u32,
    late_failures: u64,
    judged: []const ReportTestJudged,
) !ReportTexts {
    const learner: SuperTrackLearner = .{ .seed = seed, .decide_every = 2, .critic = .{ .hidden = critic_hidden } };
    const run: GenoRun = .{ .learner = .{ .supertrack = learner } };
    var run_text: Io.Writer.Allocating = .init(arena);
    try run.write(&run_text.writer);
    const parameters: [:0]const u8 = try arena.dupeSentinel(u8, run_text.written(), 0);
    var log: ArrayList(u8) = .empty;
    try log.appendSlice(arena, SuperTrackLog.header);
    const rounds: u64 = 40;
    const phase_two_iteration: u64 = 10;
    for (1..rounds + 1) |round| {
        const is_phase_one: bool = round < phase_two_iteration;
        try SuperTrackLog.appendLine(arena, &log, .{
            .round = round,
            .iteration = round,
            .training_minutes = float(round) * 0.25,
            .steps_watched = 300,
            .failures = if (round <= rounds / 2) 10 else late_failures,
            .world_updates = 16,
            .policy_updates = 16,
            .label_share = if (is_phase_one) 1 else 0.5,
            .device = .{ .world_loss = 0.5, .world_loss_last_step = 1.25, .policy_survival = 0.875 },
        });
    }
    var judgements: ArrayList(u8) = .empty;
    try judgements.appendSlice(arena, JudgeLog.header);
    var recoveries: ArrayList(u8) = .empty;
    try recoveries.appendSlice(arena, RecoveryLog.header);
    const clips = [_][]const u8{ "dance", "walk" };
    const servo_failures: usize = 20;
    for (clips) |clip| {
        const servo: robot_track.Judgement = reportTestJudgement(servo_failures);
        try JudgeLog.appendLine(arena, &judgements, 0, 0, 0, clip, servo);
        const servo_bands: [4]robot_track.RecoveryBand = reportTestBands(1, 16, 4) ++ reportTestBands(2, 16, 2);
        try RecoveryLog.appendLines(arena, &recoveries, 0, 0, clip, &servo_bands);
    }
    for (judged) |judgement_made| {
        const judged_minutes: f32 = float(judgement_made.iteration) * 0.25;
        for (clips) |clip| {
            const judgement: robot_track.Judgement = reportTestJudgement(judgement_made.failures);
            const iteration: u64 = judgement_made.iteration;
            try JudgeLog.appendLine(arena, &judgements, iteration, iteration, judged_minutes, clip, judgement);
            const kept: usize = judgement_made.kept;
            const bands: [4]robot_track.RecoveryBand = reportTestBands(1, 16, kept) ++ reportTestBands(2, 16, kept / 2);
            try RecoveryLog.appendLines(arena, &recoveries, iteration, judged_minutes, clip, &bands);
        }
    }
    const texts: ReportTexts = .{
        .name = name,
        .parameters = parameters,
        .log = log.items,
        .judgements = judgements.items,
        .recoveries = recoveries.items,
    };
    return texts;
}

test "RunsReport: each student flow judged beside its policy, at every iteration it was judged at" {
    // A run with a student - its student's files another run's judgements and probes, fewer failures - and a run
    // without one. Two clips of 20 starts over 2,000 steps (33.3 s) each: the policy losing the reference at 18
    // starts of each (36 in 66.7 s, 1.85 s to a failure), its student at 9 and then 4 (8 in 66.7 s, 8.33 s at
    // iteration 40). The students' section holds the first run's policy and student at both iterations, nothing of
    // the second run; a report of runs without students has no such section.
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    var with_student: ReportTexts = try reportTestTexts(arena, "01_control", 1, 170, 5, &.{
        .{ .iteration = 20, .failures = 18 },
        .{ .iteration = 40, .failures = 18 },
    });
    const student_texts: ReportTexts = try reportTestTexts(arena, "its student", 1, 170, 5, &.{
        .{ .iteration = 20, .failures = 9 },
        .{ .iteration = 40, .failures = 4 },
    });
    with_student.student_judgements = student_texts.judgements;
    with_student.student_recoveries = student_texts.recoveries;
    const without_student: ReportTexts = try reportTestTexts(arena, "02_ablation", 1, 64, 2, &.{
        .{ .iteration = 20, .failures = 9 },
        .{ .iteration = 40, .failures = 9 },
    });
    var runs = [2]ReportRun{
        try .read(testing_allocator, arena, with_student),
        try .read(testing_allocator, arena, without_student),
    };
    try expect(runs[0].studentView() != null);
    try expect(runs[1].studentView() == null);
    const runs_report: RunsReport = try .init(testing_allocator, arena, &runs, "01_control", 60);
    var text: Io.Writer.Allocating = .init(arena);
    try runs_report.writeStudents(arena, &text.writer);
    const written: []const u8 = text.written();
    try expect(indexOf(u8, written, "THE STUDENTS") != null);
    try expectEqual(@as(usize, 2), std.mem.count(u8, written, "  its student"));
    try expectEqual(@as(usize, 2), std.mem.count(u8, written, "01_control"));
    try expect(indexOf(u8, written, "02_ablation") == null);
    try expect(indexOf(u8, written, "8.33") != null);
    try expect(indexOf(u8, written, "1.85") != null);
    // Without a student in any run, nothing.
    const plain_report: RunsReport = try .init(testing_allocator, arena, runs[1..], "02_ablation", 60);
    var plain_text: Io.Writer.Allocating = .init(arena);
    try plain_report.writeStudents(arena, &plain_text.writer);
    try expectEqual(@as(usize, 0), plain_text.written().len);
}

/// Whether `text` has a line whose first words - its runs of characters between spaces - are `words`, in order: a
/// table's line read whatever its columns' widths.
fn hasLineBeginning(text: []const u8, words: []const []const u8) bool {
    var lines: std.mem.SplitIterator(u8, .scalar) = splitScalar(u8, text, '\n');
    next_line: while (lines.next()) |line| {
        var line_words: std.mem.TokenIterator(u8, .scalar) = tokenizeScalar(u8, line, ' ');
        for (words) |word| {
            const line_word: []const u8 = line_words.next() orelse continue :next_line;
            if (!eql(u8, line_word, word)) {
                continue :next_line;
            }
        }
        return true;
    }
    return false;
}

test "RunsReport: a flow's get-ups, the rises in training and the returns' probe, each read from its own file" {
    // One run, judged at iteration 2 after the servo. Its log: two rounds, each with 10 fallen starts and 4 of them
    // come back from; 6 rises from the motion capture, 1 replaced, 2 bringing their character back; 4 live, 3 back;
    // 3 live get-ups ended risen and 1 lost; 8 sampled, 2 never risen, 1 refused, 5 bodies waiting, 3 slots free.
    // Both rounds sit in the one bin that ends at iteration 2: the fallen 40% back, the motion capture's 4 of 10
    // (40%), the live 6 of 8 (75%), 3.0 slots free. Its returns' probe at iteration 2: on the dance - a standing
    // reference - two lying starts, one up and back after 4 s; on the get-up clip's own lie one, up and back after
    // 2 s; shown the rule's way on the dance one, never up; given live get-ups on the dance one, up and back after
    // 4 s. Its flow's lying probe: two rollouts, both risen, one as its bar asks.
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    const run: GenoRun = .{ .learner = .{ .supertrack = .{ .decide_every = 2 } } };
    var run_text: Io.Writer.Allocating = .init(arena);
    try run.write(&run_text.writer);
    const parameters: [:0]const u8 = try arena.dupeSentinel(u8, run_text.written(), 0);
    var log: ArrayList(u8) = .empty;
    try log.appendSlice(arena, SuperTrackLog.header);
    for (1..3) |iteration| {
        try SuperTrackLog.appendLine(arena, &log, .{
            .round = iteration,
            .iteration = iteration,
            .training_minutes = float(iteration),
            .steps_watched = 300,
            .failures = 10,
            .world_updates = 16,
            .policy_updates = 16,
            .fallen_starts = 10,
            .fallen_returns = 4,
            .mocap_rises = 6,
            .mocap_rises_replaced = 1,
            .mocap_rise_returns = 2,
            .live_rises = 4,
            .live_rise_returns = 3,
            .live_sampled = 8,
            .live_not_risen = 2,
            .live_refused = 1,
            .live_waited = 5,
            .live_slots_free = 3,
            .live_risen = 3,
            .live_lost = 1,
        });
    }
    var judgements: ArrayList(u8) = .empty;
    try judgements.appendSlice(arena, JudgeLog.header);
    const judgement: robot_track.Judgement = reportTestJudgement(5);
    try JudgeLog.appendLine(arena, &judgements, 0, 0, 0, "dance", judgement);
    try JudgeLog.appendLine(arena, &judgements, 2, 2, 2, "dance", judgement);
    const step_seconds: f32 = 1.0 / 30.0;
    const lying: robot_track.ReturnLine = .{ .kind = .fallen, .step_seconds = step_seconds, .stayed_up = false };
    var risen: robot_track.ReturnLine = lying;
    risen.got_up_steps = 60;
    risen.back_steps = 120;
    var risen_on_its_own_lie: robot_track.ReturnLine = risen;
    risen_on_its_own_lie.back_steps = 60;
    var returns: ArrayList(u8) = .empty;
    try returns.appendSlice(arena, ReturnLog.header);
    try ReturnLog.appendLines(arena, &returns, 2, 2, "dance", &.{ risen, lying });
    try ReturnLog.appendLines(arena, &returns, 2, 2, "get-up", &.{risen_on_its_own_lie});
    try ReturnLog.appendLines(arena, &returns, 2, 2, "dance on ways", &.{lying});
    var risen_live: robot_track.ReturnLine = risen;
    risen_live.live_asked = 2;
    risen_live.live_given = 1;
    try ReturnLog.appendLines(arena, &returns, 2, 2, "dance on live", &.{risen_live});
    const lying_probe: []const u8 = FlowGetUpsLog.header ++
        "0,10,0.2,0.2,0.000,1,3.000,4.000,0.95,1.0,1.0,0.5,0.000\n" ++
        "1,20,0.2,0.2,0.000,1,6.500,4.000,0.95,1.0,1.0,0.5,0.000\n" ++
        "all,40,0,2,1,0,6.500,0.950,0.000,1.0000,1.0000,0.500\n" ++
        "takes,30,5.000,0.400\n";
    var texts: ReportTexts = .{
        .name = "01_live",
        .parameters = parameters,
        .log = log.items,
        .judgements = judgements.items,
        .returns = returns.items,
    };
    texts.flow_getup_probes[0] = lying_probe;
    var runs = [1]ReportRun{try .read(testing_allocator, arena, texts)};
    try expectEqual(@as(usize, 5), runs[0].returns.len);
    try expectEqual(@as(u32, 2), runs[0].returns[4].line.live_asked);
    try expect(runs[0].hasGetUpProbes());
    const runs_report: RunsReport = try .init(testing_allocator, arena, &runs, "01_live", 60);
    var text: Io.Writer.Allocating = .init(arena);
    try runs_report.writeFlowGetUps(&text.writer);
    try runs_report.writeRises(arena, &text.writer);
    try runs_report.writeReturnsProbe(arena, &text.writer);
    const written: []const u8 = text.written();
    // The flow's get-ups: two rollouts, their verdicts by the probe's defaults (a slack of 2 s on a bar of 4 s) - none
    // begun standing, one risen as asked (in 3 s), none too fast, one late (in 6.5 s), none lain on; both risen, a
    // median rise of 6.5 s, no gap; the takes' 30.
    const getups_words = [_][]const u8{ "01_live", "lying", "2", "0", "1", "0", "1", "0", "2", "6.500", "0.000" };
    try expect(hasLineBeginning(written, &getups_words));
    try expect(indexOf(u8, written, "30 rose before their range ends, the median rise 5.000 s") != null);
    // The rises: 20 fallen starts 40% back; the motion capture's 12, 40%; none baked; the live 8, 75%; none kept; 6
    // risen on their get-ups and 2 lost; then 16 sampled, 4 never risen, 2 refused, 10 waiting, 3.0 slots free.
    const rises_words = [_][]const u8{
        "01_live", "0-2", "20", "40%", "12", "40%", "0", "-", "8", "75%", "0", "-", "6", "2", "16", "4", "2", "10",
        "3.0",
    };
    try expect(hasLineBeginning(written, &rises_words));
    // The returns' probe at iteration 2: of two fallen starts under a standing reference, one back, at 4 s - none back
    // by 1, 2 or 3 s, half by 4 s and by 6 s, the come-back curve.
    const standing_words = [_][]const u8{
        "01_live", "2", "fallen,", "standing", "reference", "none", "2", "1", "1", "4.00", "0%", "0%", "0%", "50%",
        "50%",
    };
    const own_lie_words = [_][]const u8{
        "01_live", "2", "fallen,", "the", "get-up's", "own", "lie", "none", "1", "1", "1", "2.00",
    };
    const shown_words = [_][]const u8{
        "01_live", "2", "fallen,", "standing", "reference", "rule's", "1", "0", "0", "-",
    };
    const live_words = [_][]const u8{
        "01_live", "2", "fallen,", "standing", "reference", "live", "1", "1", "1", "4.00",
    };
    try expect(hasLineBeginning(written, &standing_words));
    try expect(hasLineBeginning(written, &own_lie_words));
    try expect(hasLineBeginning(written, &shown_words));
    try expect(hasLineBeginning(written, &live_words));
}

test "RunsReport: the control's repeat sets the noise, an ablation beyond it is longer - judged and in training" {
    // Four runs: the control (seed 1), its repeat at seed 2, an ablation (another critic width) and a run cut short
    // (a third width). Each judgement is of two clips of 20 starts over 2,000 steps (33.3 s) each. The first three are
    // judged at iterations 20 and 40: the control losing the reference at 18 starts of each - 36 failures in 66.7 s,
    // 0.54 a second, a pooled time to failure of 1.85 s - its repeat at 17 (0.51 a second, 1.96 s), the ablation at 9
    // (0.27 a second, 3.70 s). The repeat's gap, 0.03 a second, is the noise; the ablation's 0.27 fewer, beyond it and
    // beyond twice the standard errors (the counts' sqrt(36) and sqrt(18) in 66.7 s, 0.11 a second together), is
    // longer. The control judged iteration 40 twice, as a run started again does - first at no failure - and its
    // later judgement stands. The run cut short, judged at iteration 20 alone, is compared at 20. The repeat is found
    // by its recipe, not its name. THE TRAINING: each log fails 10 times a round in its first 20 rounds - 200 failures
    // in 200 s, 1 s to a failure, in the bin from 0 to the first judged iteration - and after them the control 5 times
    // (100 in 200 s, 2 s), its repeat 6 (120, 1.67 s: a gap of 0.1 a second, inside twice the counts' errors, 0.15),
    // the ablation 2 (40, 5 s: 0.3 fewer a second, beyond both - longer). Phase 2 begins at iteration 10. THE PROBE:
    // with each judgement, two clips of 16 pushes at each of two speeds; the control's later probe of iteration 40
    // stands, as its judgement does.
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    const all_texts = [_]ReportTexts{
        try reportTestTexts(arena, "01_control", 1, 170, 5, &.{
            .{ .iteration = 20, .failures = 18 },
            .{ .iteration = 40, .failures = 0, .kept = 16 },
            .{ .iteration = 40, .failures = 18, .kept = 7 },
        }),
        try reportTestTexts(arena, "02_ablation", 1, 64, 2, &.{
            .{ .iteration = 20, .failures = 9 },
            .{ .iteration = 40, .failures = 9 },
        }),
        try reportTestTexts(arena, "03_again", 2, 170, 6, &.{
            .{ .iteration = 20, .failures = 17 },
            .{ .iteration = 40, .failures = 17 },
        }),
        try reportTestTexts(arena, "04_cut_short", 1, 96, 5, &.{
            .{ .iteration = 20, .failures = 9 },
        }),
    };
    var runs: [all_texts.len]ReportRun = undefined;
    for (&runs, all_texts) |*run, texts| {
        run.* = try .read(testing_allocator, arena, texts);
    }
    const runs_report: RunsReport = try .init(testing_allocator, arena, &runs, "01_control", 60);
    try expectEqual(@as(usize, 0), runs_report.control);
    try expectEqualSlices(bool, &.{ false, false, true, false }, runs_report.is_repeat);
    // The log: phase 2 at iteration 10. The training's bins end at the iterations judged, 20 and 40, the logs ending
    // there too; at 30 decisions a second (decide_every 2), 300 / 10 / 30 = 1 s in the first bin, 2 s in the second.
    const control: *const ReportRun = &runs[0];
    try expectEqual(PhaseTwo{ .began_at_iteration = 10 }, control.phaseTwo());
    const bins: TrainingBins = try runs_report.trainingBins(arena);
    try expectEqualSlices(u64, &.{ 20, 40 }, bins.ends);
    try expect(!bins.open_end);
    try expectEqual(@as(?usize, null), bins.binOf(0));
    try expectEqual(@as(?usize, 0), bins.binOf(20));
    try expectEqual(@as(?usize, 1), bins.binOf(21));
    // A stretch between judgements longer than a bin's most is cut: at 15 iterations at most, 0 to 20 and 20 to 40
    // become 0-15, 15-20, 20-35 and 35-40.
    var finer_report: RunsReport = runs_report;
    finer_report.longest_training_bin = 15;
    const finer_bins: TrainingBins = try finer_report.trainingBins(arena);
    try expectEqualSlices(u64, &.{ 15, 20, 35, 40 }, finer_bins.ends);
    const decisions_a_second: f32 = runs_report.logStepsPerSecond(control);
    try expectApproxEqAbs(@as(f32, 30), decisions_a_second, 1e-6);
    const control_bins: []const TrainingBin = try control.trainingBins(arena, bins, decisions_a_second);
    try expectEqual(@as(u64, 200), control_bins[0].failures);
    try expectApproxEqAbs(@as(f32, 1), control_bins[0].secondsToFailure().?, 1e-5);
    try expectApproxEqAbs(@as(f32, 2), control_bins[1].secondsToFailure().?, 1e-5);
    const repeat_bins: []const TrainingBin = try runs[2].trainingBins(arena, bins, decisions_a_second);
    const ablation_bins: []const TrainingBin = try runs[1].trainingBins(arena, bins, decisions_a_second);
    const control_trained: AgainstControl.Judged = control_bins[1].judged().?;
    const training_gap: f32 = @abs(repeat_bins[1].judged().?.rate - control_trained.rate);
    try expectApproxEqAbs(@as(f32, 0.1), training_gap, 1e-5);
    const repeat_training: AgainstControl = .of(repeat_bins[1].judged().?, control_trained, training_gap);
    try expectEqual(AgainstControl.Verdict.within_noise, repeat_training.verdict());
    const ablation_training: AgainstControl = .of(ablation_bins[1].judged().?, control_trained, training_gap);
    try expectEqual(AgainstControl.Verdict.longer, ablation_training.verdict());
    // The probe: the control's later probe of iteration 40 stands - 7 of 16 at 1 m/s for each clip, 3 of 16 at 2.
    const Probed = struct { iteration: u64, speed: f32, pushes: usize, kept: usize };
    const probed_cases = [_]Probed{
        .{ .iteration = 40, .speed = 1, .pushes = 32, .kept = 14 },
        .{ .iteration = 40, .speed = 2, .pushes = 32, .kept = 6 },
        .{ .iteration = 0, .speed = 1, .pushes = 32, .kept = 8 },
    };
    for (probed_cases) |case| {
        const probed: robot_track.RecoveryBand = (try control.probeAt(arena, case.iteration, case.speed)).?;
        try expectEqual(case.pushes, probed.pushes);
        try expectEqual(case.kept, probed.kept);
    }
    try expect(try runs[3].probeAt(arena, 40, 1) == null);
    // The judge by iteration: the iterations judged, the later judgement of iteration 40 standing alone, each run
    // compared at the last iteration it shares with the control.
    try expectEqualSlices(u64, &.{ 20, 40 }, try control.judgedIterations(arena));
    try expectEqual(@as(?u64, 40), control.lastJudgedIteration());
    const control_judged: robot_track.Judgement = (try control.pooledAt(arena, 40)).?;
    try expectEqual(@as(usize, 40), control_judged.starts);
    try expectApproxEqAbs(@as(f32, 66.6667 / 36.0), control_judged.meanTimeToFailure(), 1e-3);
    try expectEqual(@as(?u64, 40), try runs_report.sharedIteration(arena, &runs[1]));
    try expectEqual(@as(?u64, 20), try runs_report.sharedIteration(arena, &runs[3]));
    // The repeat's gap and the verdicts.
    const gap: f32 = (try runs_report.repeatsGap(arena)).?;
    try expectApproxEqAbs(@as(f32, (36.0 - 34.0) / 66.6667), gap, 1e-4);
    const ablation_judged: robot_track.Judgement = (try runs[1].pooledAt(arena, 40)).?;
    const against: AgainstControl = .of(.of(ablation_judged), .of(control_judged), gap);
    try expectEqual(AgainstControl.Verdict.longer, against.verdict());
    try expectApproxEqAbs(@as(f32, 0.1102), against.standard_error_rate.?, 1e-4);
    const repeat_judged: robot_track.Judgement = (try runs[2].pooledAt(arena, 40)).?;
    const repeat_against: AgainstControl = .of(.of(repeat_judged), .of(control_judged), gap);
    try expectEqual(AgainstControl.Verdict.within_noise, repeat_against.verdict());
    const short_judged: robot_track.Judgement = (try runs[3].pooledAt(arena, 20)).?;
    const control_at_twenty: robot_track.Judgement = (try control.pooledAt(arena, 20)).?;
    const short_against: AgainstControl = .of(.of(short_judged), .of(control_at_twenty), gap);
    try expectEqual(AgainstControl.Verdict.longer, short_against.verdict());
    // And the whole report writes, naming the repeat, the verdicts and the curves.
    var text: Io.Writer.Allocating = .init(testing_allocator);
    defer text.deinit();
    try runs_report.write(arena, &text.writer);
    const written: []const u8 = text.written();
    try expect(indexOf(u8, written, "its repeats at other seeds 03_again") != null);
    try expect(indexOf(u8, written, "longer") != null);
    try expect(indexOf(u8, written, "a repeat") != null);
    try expect(indexOf(u8, written, "BY ITERATION") != null);
    try expect(indexOf(u8, written, "iteration 10") != null);
    try expect(indexOf(u8, written, "THE TRAINING BY ITERATION") != null);
    try expect(indexOf(u8, written, "     5.0+") != null);
    try expect(indexOf(u8, written, "THE RECOVERY PROBE") != null);
    try expect(indexOf(u8, written, "14/32") != null);
    // THE BAR: a run's log's means around a row - every round's 0.5, 1.25 and 0.875 - and its falls a second over the
    // rounds there: from iteration 20, the 100 around it reach every round, 300 failures in 40 rounds of 10 s.
    try expectApproxEqAbs(@as(f64, 0.5), control.meanAround("world_loss", 20, 100).?, 1e-9);
    try expectApproxEqAbs(@as(f64, 0.875), control.meanAround("policy_survival", 20, 100).?, 1e-9);
    try expectEqual(@as(?f64, null), control.meanAround("world_loss", 200, 100));
    try expectApproxEqAbs(@as(f64, 300.0 / 400.0), control.fallsPerSecondAround(20, 100, 30).?, 1e-9);
    // Around iteration 30 by 20 iterations, rounds 20 to 39: 5 failures in each of the 19 after the first 20 rounds'
    // last, which failed 10 - 105 failures in 200 s.
    try expectApproxEqAbs(@as(f64, 105.0 / 200.0), control.fallsPerSecondAround(30, 20, 30).?, 1e-9);
    // A row at iteration 40, where every run was judged: the bar's line, then each run's own.
    var with_bar: RunsReport = runs_report;
    const row_at_forty = [1]BarRow{.{
        .iteration = 40,
        .world_loss = 0.75,
        .world_loss_last_step = 1.51,
        .survival = 0.64,
        .episode_seconds = 1.0,
        .falls_share = 0.91,
        .normalised_return = 0.003,
        .clips_failing = 40,
    }};
    with_bar.bar = &row_at_forty;
    var bar_text: Io.Writer.Allocating = .init(testing_allocator);
    defer bar_text.deinit();
    try with_bar.writeBar(arena, &bar_text.writer);
    const bar_written: []const u8 = bar_text.written();
    try expect(indexOf(u8, bar_written, "THE BAR") != null);
    try expect(indexOf(u8, bar_written, "91%") != null);
    try expect(indexOf(u8, bar_written, "    0.50     1.25") != null);
    // The bar's rows beyond every run's last iteration are left out: at 100 and past, none of these runs' 40.
    var past_text: Io.Writer.Allocating = .init(testing_allocator);
    defer past_text.deinit();
    try runs_report.writeBar(arena, &past_text.writer);
    try expect(indexOf(u8, past_text.written(), "the bar") == null);
}

test "RunsReport: two shares against each other - the two-proportion test, the repeats' gap, nothing counted" {
    const Mark = RunsReport.Mark;
    // 0 of 16 against 4 of 16: p 0.125, the error 0.117, 0.25 lower - beyond twice it. 1 of 16 against 3 of 16: 0.125
    // lower, within it. 30 of 48 against 20 of 48: 0.208 higher, the error 0.102 - just beyond; but within a repeats'
    // gap of 0.3. The same share is within the noise even where the pooled share is 0 or 1 and the error 0.
    try expectEqual(Mark.worse, RunsReport.shareMark(0, 16, 4, 16, null));
    try expectEqual(Mark.better, RunsReport.shareMark(4, 16, 0, 16, null));
    try expectEqual(Mark.within_noise, RunsReport.shareMark(1, 16, 3, 16, null));
    try expectEqual(Mark.better, RunsReport.shareMark(30, 48, 20, 48, null));
    try expectEqual(Mark.within_noise, RunsReport.shareMark(30, 48, 20, 48, 0.3));
    try expectEqual(Mark.within_noise, RunsReport.shareMark(0, 16, 0, 32, null));
    try expectEqual(Mark.within_noise, RunsReport.shareMark(16, 16, 32, 32, null));
    try expectEqual(Mark.better, RunsReport.shareMark(16, 16, 0, 16, null));
    // Nothing counted on either side: no mark.
    try expectEqual(Mark.missing, RunsReport.shareMark(0, 0, 4, 16, null));
    try expectEqual(Mark.missing, RunsReport.shareMark(4, 16, 0, 0, null));
    try expectEqual(@as(u8, '.'), Mark.within_noise.char());
}

test "RunsReport: the night in one screen - each run's marks against the control, a repeat's beside them" {
    // The four runs of the report's test above, the ablation's probe at iteration 40 keeping 16 of each clip's 16
    // pushes at 1 m/s and 8 at 2 m/s - 32 of 32 and 16 of 32, against the control's 14 and 6:
    //   - the ablation, at 40: the training's two bins compared, the second better (2 failures a round against 5);
    //     the judge longer; both speeds better - 0.56 and 0.31 higher, beyond twice their errors (0.112 and 0.119)
    //     and the repeat's gaps (0.19 and 0.13);
    //   - the repeat, at 40: nothing beyond the noise, which its own gaps are; named a repeat;
    //   - the run cut short, at 20: its training as the control's; the judge longer (9 failures against 18); its
    //     probe at 20 the control's, 20 and 10 of 32 each;
    //   - the logs count no fallen start and no run probed its returns: no mark there, and no returns' columns.
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    const all_texts = [_]ReportTexts{
        try reportTestTexts(arena, "01_control", 1, 170, 5, &.{
            .{ .iteration = 20, .failures = 18 },
            .{ .iteration = 40, .failures = 0, .kept = 16 },
            .{ .iteration = 40, .failures = 18, .kept = 7 },
        }),
        try reportTestTexts(arena, "02_ablation", 1, 64, 2, &.{
            .{ .iteration = 20, .failures = 9 },
            .{ .iteration = 40, .failures = 9, .kept = 16 },
        }),
        try reportTestTexts(arena, "03_again", 2, 170, 6, &.{
            .{ .iteration = 20, .failures = 17 },
            .{ .iteration = 40, .failures = 17 },
        }),
        try reportTestTexts(arena, "04_cut_short", 1, 96, 5, &.{
            .{ .iteration = 20, .failures = 9 },
        }),
    };
    var runs: [all_texts.len]ReportRun = undefined;
    for (&runs, all_texts) |*run, texts| {
        run.* = try .read(testing_allocator, arena, texts);
    }
    const runs_report: RunsReport = try .init(testing_allocator, arena, &runs, "01_control", 60);
    var text: Io.Writer.Allocating = .init(testing_allocator);
    defer text.deinit();
    try runs_report.write(arena, &text.writer);
    const written: []const u8 = text.written();
    // First in the report.
    try expect(startsWith(u8, written, "THE NIGHT IN ONE SCREEN - each run against the control, 01_control,"));
    // Each line as wide as its header: the name in 24, the iteration in 10, the training in 15, the fallen starts in
    // 8 (no mark: 8 spaces), the judge in 6 - its mark after a space - and two speeds in 10, each mark after 4 spaces.
    const four: []const u8 = "    ";
    const eight: []const u8 = four ++ four;
    const control_line: []const u8 = "01_control" ++ eight ++ eight ++ "      " ++ "40" ++ "  the control\n";
    const ablation_line: []const u8 = "02_ablation" ++ eight ++ eight ++ "     " ++ "40" ++ "  +1 -0 /2" ++ "     " ++
        eight ++ " +" ++ four ++ four ++ "+" ++ four ++ "+\n";
    const repeat_line: []const u8 = "03_again" ++ eight ++ eight ++ eight ++ "40" ++ "  +0 -0 /2" ++ "     " ++
        eight ++ " ." ++ four ++ four ++ "." ++ four ++ "." ++ " a repeat\n";
    const cut_line: []const u8 = "04_cut_short" ++ eight ++ eight ++ "    " ++ "20" ++ "  +0 -0 /2" ++ "     " ++
        eight ++ " +" ++ four ++ four ++ "." ++ four ++ ".\n";
    const lines = [_][]const u8{ control_line, ablation_line, repeat_line, cut_line };
    var lines_missing: u32 = 0;
    for (lines) |line| {
        if (indexOf(u8, written, line) == null) {
            lines_missing += 1;
            report.failure("the one screen lacks the line '{s}'\n", .{line});
        }
    }
    if (lines_missing > 0) {
        const screen_end: usize = indexOf(u8, written, "THE RUNS") orelse written.len;
        report.failure("the one screen:\n{s}\n", .{written[0..screen_end]});
    }
    try expectEqual(@as(u32, 0), lines_missing);
    try expect(indexOf(u8, written, "returns' probe, by way") == null);
}

// ---- The policy a run deploys ----
//
// A training run produces two different things. Its TRAINING STATE is everything its learner needs to carry on: for
// PPO, both networks (the actor and the critic), Adam's two moments for every parameter, the observation normaliser's
// running statistics and the counters - the run folder's `weights` file. Its POLICY is only what acting needs: the
// function from what the character senses to what it does. The critic, the optimiser's moments and the exploration
// noise are tools of learning; a policy that is deployed - watched in the lab, judged, played in a page - needs none
// of them.
//
// Keeping the two apart is a practice worth its small cost:
//
//   * Every learner is watched and judged the same way. PPO, SuperTrack and EfficientTDMPC keep very different
//     training states, but each deploys a policy of the same form, so one player (`policyMeanAction`), one show
//     (`PolicyShow`) and one judge serve them all, and a comparison between learners compares their policies, not
//     the code paths that happen to run them.
//   * The observation's normalisation travels with the network. A network trained on normalised inputs computes
//     nonsense on raw ones; normalised by statistics other than its own, it computes something subtly wrong - a
//     classic deployment bug, in which a policy that trained well looks broken when it is evaluated. The statistics
//     are frozen into the policy at the moment it is written.
//   * The policy acts by its MEAN action. A stochastic policy explores by sampling around its mean while it learns;
//     shown or judged, it acts deterministically, so that what is measured is what it learned, not its noise.
//   * What turns the network's output into joint targets travels with it as well: the action's limit, its scale
//     (radians per unit) and DReCon's filter. A policy is judged under the controller it was trained under.
//   * So do what it observes and how often it decides. Learners differ in both: PPO's actor reads DReCon's
//     observation and decides every second physics step; SuperTrack's policy reads the character's state and the
//     reference a decision ahead, normalised by the clip's statistics, and decides as often as its learner did. A
//     policy names its observation (`ObservationKind`) and carries its decision interval, and whatever plays it
//     builds the observation it names and decides when it says - nothing about a learner is assumed by the player.
//
// The pipeline a policy applies, from observation to joints (the last two steps are the controller's,
// `robot_policy.Controller`):
//
//     observation -> normalise -> layer 1 -> ... -> layer n -> clamp -> scale -> filter -> joint targets
//
//   observation   the task's own units: angles, heights, velocities (`robot_policy.observeFrom`)
//   normalise     each input: its mean taken away, divided by its deviation, clamped to a few deviations
//   layers        dense: each output its bias plus its weighted inputs, through the layer's activation - for a
//                 NORMED layer, the outputs first layer-normalised together, each then scaled by its gain and
//                 shifted by its bias
//   clamp         the mean action held to the controller's range, plus or minus `action_limit`
//   scale         radians of joint offset per unit of action
//   filter        each decision, a joint's target moves the share `filter_beta` of the way to the new action

/// What a policy's layer applies to its pre-activations (`PolicyLayer`). The values are the file's, so they are
/// written out and never renumbered.
///
///   none                a linear layer, as a PPO actor's last layer is, so that its outputs are the action's mean
///   tanh                each value squashed into (-1, 1), as a PPO actor's hidden layers do (`robot_gym.GpuPpoOn`),
///                       and as EfficientTDMPC's policy squashes its mean
///   layer_norm_mish     TD-MPC2's normed layer (`zimrnum.NormedDense`), ending in Mish: the layer's pre-activations
///                       normalised TOGETHER - their mean taken away, divided by their spread (`zimrnum.layerNormRows`,
///                       epsilon inside the root) - each then times its gain plus its bias, then Mish
///                       (`zimrmath.mish`); the hidden layers of every EfficientTDMPC network
///   layer_norm_simnorm  the same normed layer ending in SimNorm (`zimrnum.simNormRows`): its outputs read as groups,
///                       each group softmaxed into a small probability vector - the encoder's last layer, whose output
///                       is the latent state
///
/// A normed layer's arithmetic after its linear part is zimrnum's own - the same functions the agent's graph runs -
/// so that only the linear part's order of summation can differ from the agent's (see `PolicyLayer`).
pub const PolicyActivation = enum(u8) {
    none = 0,
    tanh = 1,
    layer_norm_mish = 2,
    layer_norm_simnorm = 3,
    /// A flow's hidden layers (`kit_mlp.KitLayerKind.normed_silu`): the norm, then SiLU (`zimrmath.silu`).
    layer_norm_silu = 4,

    /// Whether a layer of this activation is NORMED: its pre-activations layer-normalised, with a gain and a bias per
    /// output, before the activation.
    pub fn isNormed(activation: PolicyActivation) bool {
        return switch (activation) {
            .none, .tanh => false,
            .layer_norm_mish, .layer_norm_simnorm, .layer_norm_silu => true,
        };
    }
};

/// Which observation a policy reads (`PolicyObservation`), as a policy file names it. The values are the file's, so
/// they are written out and never renumbered.
pub const ObservationKind = enum(u32) {
    /// DReCon's observation (`robot_policy.observeFrom`): the watched bodies' positions and velocities and the
    /// reference around the character's frame, in the root's heading frame, and the action being applied - what
    /// PPO's actor reads.
    drecon = 0,
    /// SuperTrack's features (`robot_track.local`): the goal - the reference a decision ahead, then the root target's
    /// slots - then the character's own state, the features each in their root's frame and normalised by the clip's
    /// frozen statistics. What SuperTrack's policy reads (`resident.supertrackFeaturesInto`).
    supertrack_features = 1,
};

/// SUPERTRACK's OBSERVATION as a policy file keeps it (`resident.supertrackFeaturesInto`):
///
///     [ goal's features | root target's slots | state's features ]      2 x features + `rbt.root_target_size`
///
/// the clip's per-feature means and spreads, frozen when the policy was written (`robot_latent.Normalizer`: each
/// feature `(x - mean) / spread`, no clamp) - the goal's features and the state's normalised by the same statistics -
/// and whether the slots hold the root target (`rbt.root_target_size`) or zeros, as the policy was trained.
pub const SuperTrackObservation = struct {
    normalizer: latent.Normalizer,
    root_target: bool,

    /// The observation's width: the goal - the features and the root target's slots - then the state's features.
    pub fn size(observation: SuperTrackObservation) usize {
        const feature_count: usize = observation.normalizer.mean.len;
        return resident.supertrackGoalWidth(feature_count) + feature_count;
    }
};

/// What a policy reads, with what it needs to build it: nothing more for DReCon's observation (its own normaliser,
/// when it has one, is the policy's `normalization`), and for SuperTrack's features its statistics and its root
/// target's switch (`SuperTrackObservation`).
pub const PolicyObservation = union(ObservationKind) {
    drecon,
    supertrack_features: SuperTrackObservation,
};

/// One dense layer of a policy (`GenoPolicy`): its activation, and its weights and biases. How many values it reads
/// and writes are the policy's widths on either side of it (`GenoPolicy.widths`), so that one layer's outputs are the
/// next one's inputs by construction.
///
/// Each output is the activation of its PRE-ACTIVATION: its bias, plus every input times the weight that joins the
/// two, the inputs taken in order. `weights_and_biases` is laid out as the GPU kit lays out a layer (`robot_gym`'s
/// `kitLayer`): first the weight matrix W, a row per input and a column per output, row-major - the weight from input
/// i to output o at `i * output_count + o` - then the bias vector b, one per output. The kit's order of arithmetic is
/// kept too (the bias first, then the inputs in order): floating-point addition is not associative, so the same
/// weights summed in another order give slightly different floats, and a policy played here would no longer act
/// exactly as it acted while it trained.
///
/// A NORMED layer (`PolicyActivation.isNormed`) holds two vectors more after b, one value per output each: the layer
/// norm's gain, then its bias - zimrnum's `NormedDense` order (weight, bias, gain, norm bias). Its epsilon and, for
/// SimNorm, its group are the layer's own settings.
pub const PolicyLayer = struct {
    activation: PolicyActivation,
    weights_and_biases: []f32,
    /// A normed layer's epsilon, added to the variance inside the square root (zimrnum's `LayerNorm.epsilon`, 1e-5 in
    /// TD-MPC2); unused by a layer that is not normed.
    norm_epsilon: f32 = 0,
    /// A SimNorm layer's group - its outputs are softmaxed in consecutive groups of this many; unused otherwise.
    simnorm_group: u32 = 0,

    /// How many floats a layer of this shape and activation holds: W, then b, then - for a normed layer - the norm's
    /// gain and bias.
    pub fn parameterCount(
        activation: PolicyActivation,
        input_count: usize,
        output_count: usize,
    ) usize {
        const weight_count: usize = input_count * output_count;
        const norm_count: usize = if (activation.isNormed()) 2 * output_count else 0;
        return weight_count + output_count + norm_count;
    }
};

/// The action applied before a decision, and the block that reads it (`GenoPolicy.applied_block`).
const AppliedReading = struct {
    action: []const f32,
    block: []const f32,
};

/// THE FLOW's CORRECTION a SuperTrack policy may carry (`GenoPolicy.flow`; robot_latent_kit's `FlowActor`): a velocity
/// network over [observation | point | time features] - its layers as a policy's, the observation SuperTrack's
/// [goal | state] - integrated from zero noise over K Euler steps to the coefficients c, decoded through the synergies
/// B (a row of the action's width per coefficient) and added to the policy's raw action before it is held to the
/// controller's range:
///
///     x_0 = 0
///     x_{s+1} = x_s + v([observation | x_s | sin, cos of pi 2^p t_s]) / K        t_s = s / K, p = 0 .. frequencies - 1
///     raw += B^T x_K
///
/// The flow's MODE, its answer at zero noise: what the judge plays for a flow run, in the host sampler's arithmetic
/// (`kit_mlp.KitFlow.sampleHost`), step for step.
pub const PolicyFlow = struct {
    /// The velocity network's widths, from its input - the observation, the point, the time features - to the
    /// coefficients; a layer between each two, as a policy's (`GenoPolicy.widths`).
    widths: []u32,
    layers: []PolicyLayer,
    euler_steps: u32,
    time_frequencies: u32,
    /// [coefficient][action]: each coefficient's direction in the action.
    synergies: []f32,

    /// How many coefficients the flow gives: its last width.
    pub fn coefficientCount(flow: *const PolicyFlow) usize {
        return flow.widths[flow.widths.len - 1];
    }

    /// Its input's width: the observation, the point - as many numbers as coefficients - and two time features per
    /// frequency.
    pub fn inputWidth(flow: *const PolicyFlow) usize {
        return flow.widths[0];
    }

    /// The widest of its layers' outputs: how wide each of its forward pass's two buffers must be.
    pub fn widestLayer(flow: *const PolicyFlow) usize {
        var widest_layer: usize = 0;
        for (flow.widths[1..]) |width| {
            widest_layer = @max(widest_layer, width);
        }
        return widest_layer;
    }

    /// Frees the flow's arrays, allocated with `gpa`.
    pub fn deinit(flow: *PolicyFlow, gpa: Allocator) void {
        for (flow.layers) |layer| {
            gpa.free(layer.weights_and_biases);
        }
        gpa.free(flow.layers);
        gpa.free(flow.widths);
        gpa.free(flow.synergies);
    }
};

/// A policy as the lab plays it, whichever learner made it - the deployable part of a run (see this section's head):
/// the layers that turn an observation into an action, the observation's normaliser frozen at the moment the policy
/// was written, and what the controller does with the action.
///
/// The observation is normalised by the frozen normaliser, when there is one - zimrrl's `ObsNormalizer`, the very
/// function that normalised every observation the policy trained on, so that training and deployment agree by
/// construction. It then passes through the layers in order. The last layer's outputs, clamped to `action_limit`
/// either side, are the action: the policy's mean action, with no exploration noise. The controller scales it by
/// `action_scale` and low-passes it with `filter_beta`, DReCon's filter.
pub const GenoPolicy = struct {
    /// The network's widths, from input to output: the observation's size, each hidden layer's width, the action's
    /// size - a PPO actor on Geno is `{ observation, 48, 48, actuated joints }`. Layer i maps `widths[i]` values to
    /// `widths[i + 1]`, so there is one more width than there are layers, and the layers are chained by construction.
    widths: []u32,
    layers: []PolicyLayer,
    /// The observation normaliser as it stood when the policy was written (`zrl.ObsNormalizer`: each input's mean and
    /// sum of squared deviations, how many observations they count, the clip), never updated again - or null, when the
    /// policy takes raw observations. A policy only ever applies it (`applyInPlaceF32`).
    normalization: ?zrl.ObsNormalizer,
    /// The largest an action component may be either side of zero: the controller's range.
    action_limit: f32,
    /// Radians of joint offset per unit of action.
    action_scale: f32,
    /// DReCon's filter: the share of the way a joint's target moves toward a new action at each decision.
    filter_beta: f32,
    /// What the policy reads (`PolicyObservation`), and the frozen statistics its observation is built with.
    observation: PolicyObservation,
    /// Physics steps a decision is held for: the policy decides at the first of them, and its action stands for the
    /// rest. PPO's actor on Geno decides every 2 (30 Hz over 60 Hz physics), SuperTrack's policy every step.
    decimation: u32,
    /// THE BLOCK READING THE ACTION APPLIED BEFORE EACH DECISION, a row per action number, a column per first-layer
    /// unit (a SuperTrack policy trained with `sees_applied`): its terms join the first layer's sum after the
    /// observation's, before the activation - the kit's order. Null: the policy reads no applied action.
    applied_block: ?[]f32 = null,
    /// THE LIMBS' STIFFNESSES at the action's end, after the joints' numbers (a SuperTrack policy trained with a
    /// stiffness per limb, `robot_track.Fleet.Options.limb_stiffness`): how many - the model's limbs, or 0 for a
    /// policy whose action is the joints' alone - and the filter's share for them at each decision, as `filter_beta`
    /// is the joints'. A policy with them is played on a fleet whose limbs take the stiffness it gives.
    stiffness_count: u32 = 0,
    stiffness_filter_beta: f32 = 1.0,
    /// THE FLOW CORRECTING THE POLICY's ACTION (a SuperTrack run with a flow actor, `PolicyFlow`), or null: the
    /// policy's action alone.
    flow: ?PolicyFlow = null,

    /// The observation's size: the first width.
    pub fn observationSize(policy: *const GenoPolicy) usize {
        return policy.widths[0];
    }

    /// The action's size - one component per actuated degree of freedom, then one per limb for a policy that gives
    /// the limbs' stiffnesses: the last width.
    pub fn actionSize(policy: *const GenoPolicy) usize {
        return policy.widths[policy.widths.len - 1];
    }

    /// Whether the action carries a stiffness per limb after the joints' numbers.
    pub fn givesLimbStiffness(policy: *const GenoPolicy) bool {
        return policy.stiffness_count > 0;
    }

    /// THE CONTROLLER A POLICY ACTS THROUGH (`robot_policy.Controller`), as the show, the judge and the trainer's play
    /// check make it: the policy's own filter and decision interval, and its limbs' stiffnesses with their share.
    pub fn controllerOptions(policy: *const GenoPolicy) robot_policy.Controller.Options {
        return .{
            .beta = policy.filter_beta,
            .decimation = policy.decimation,
            .stiffness_count = policy.stiffness_count,
            .stiffness_beta = policy.stiffness_filter_beta,
        };
    }

    /// The largest width: how wide each of the forward pass's two buffers must be (`PolicyScratch`).
    pub fn widestLayer(policy: *const GenoPolicy) usize {
        var widest_layer: usize = 0;
        for (policy.widths) |width| {
            widest_layer = @max(widest_layer, width);
        }
        return widest_layer;
    }

    /// Frees the policy's arrays, allocated with `gpa` (`policyOfPpo`, `PolicyFile.decode`). A policy made in an
    /// arena needs no `deinit`: the arena frees it.
    pub fn deinit(policy: *GenoPolicy, gpa: Allocator) void {
        if (policy.flow) |*flow| {
            flow.deinit(gpa);
        }
        if (policy.applied_block) |block| {
            gpa.free(block);
        }
        for (policy.layers) |layer| {
            gpa.free(layer.weights_and_biases);
        }
        gpa.free(policy.layers);
        gpa.free(policy.widths);
        if (policy.normalization) |normalization| {
            gpa.free(normalization.mean);
            gpa.free(normalization.m2);
        }
        switch (policy.observation) {
            .drecon => {},
            .supertrack_features => |observation| {
                gpa.free(observation.normalizer.mean);
                gpa.free(observation.normalizer.spread);
            },
        }
    }

    /// The first layer's reading of `applied`, the action applied before this decision - none for a policy without
    /// the block. A policy with one is given the whole action.
    pub fn appliedReading(policy: *const GenoPolicy, applied: []const f32) ?AppliedReading {
        const block: []const f32 = policy.applied_block orelse return null;
        const whole_action: bool = applied.len == policy.actionSize();
        assertf(whole_action, @src(), "a policy reading its applied action given {d} numbers, wants {d}", .{
            applied.len,
            policy.actionSize(),
        });
        return .{ .action = applied, .block = block };
    }
};

/// The forward pass's two buffers, used PING-PONG: each layer reads its input from one and writes its output into
/// the other, and the next layer the other way round - so a network of any depth runs in two buffers, each as wide as
/// its widest layer (`GenoPolicy.widestLayer`).
pub const PolicyScratch = struct {
    ping: []f32,
    pong: []f32,
    /// A flow's (`GenoPolicy.flow`): its input row, its two layer buffers and its velocity - empty for a policy
    /// without one.
    flow_row: []f32 = &.{},
    flow_ping: []f32 = &.{},
    flow_pong: []f32 = &.{},
    flow_velocity: []f32 = &.{},

    /// The buffers sized for `policy` (`GenoPolicy.widestLayer`, `PolicyFlow`): the scratch's one constructor, so that
    /// no scratch is ever too narrow for its policy. Memory: all in `arena`, the caller's.
    pub fn init(arena: Allocator, policy: *const GenoPolicy) !PolicyScratch {
        const widest_layer: usize = policy.widestLayer();
        const ping: []f32 = try arena.alloc(f32, widest_layer);
        const pong: []f32 = try arena.alloc(f32, widest_layer);
        const flow: *const PolicyFlow = if (policy.flow) |*corrects| corrects else {
            return .{ .ping = ping, .pong = pong };
        };
        const flow_widest: usize = flow.widestLayer();
        const scratch: PolicyScratch = .{
            .ping = ping,
            .pong = pong,
            .flow_row = try arena.alloc(f32, flow.inputWidth()),
            .flow_ping = try arena.alloc(f32, flow_widest),
            .flow_pong = try arena.alloc(f32, flow_widest),
            .flow_velocity = try arena.alloc(f32, flow.coefficientCount()),
        };
        return scratch;
    }
};

/// A normed layer's norm and activation on its pre-activations, in place (`PolicyActivation`): the row
/// layer-normalised (`zimrnum.layerNormRows`), each value times its gain plus its bias, then Mish (`zimrmath.mish`)
/// or SimNorm (`zimrnum.simNormRows`) - zimrnum's own functions, in the order zimrnum's `NormedDense` applies them.
fn applyNorm(
    layer: PolicyLayer,
    input_count: usize,
    values: []f32,
) void {
    const output_count: usize = values.len;
    const gains_start: usize = input_count * output_count + output_count;
    const gains: []const f32 = layer.weights_and_biases[gains_start..][0..output_count];
    const norm_biases: []const f32 = layer.weights_and_biases[gains_start + output_count ..][0..output_count];
    // The values as one row of a tensor, normalised in place: every value is read before any is written.
    const row_shape = [_]usize{ 1, output_count };
    const row: zn.Tensor(f32) = zn.Tensor(f32).fromSlice(values, &row_shape) catch |err| {
        return assertUnreachable(@src(), "applyNorm: a row of {d}: {s}", .{ output_count, @errorName(err) });
    };
    zn.layerNormRows(f32, row, row, layer.norm_epsilon) catch |err| {
        return assertUnreachable(@src(), "applyNorm: the layer norm: {s}", .{@errorName(err)});
    };
    for (values, gains, norm_biases) |*value, gain, norm_bias| {
        const scaled: f32 = value.* * gain;
        value.* = scaled + norm_bias;
    }
    switch (layer.activation) {
        .layer_norm_mish => for (values) |*value| {
            value.* = mish(value.*);
        },
        .layer_norm_silu => for (values) |*value| {
            value.* = silu(value.*);
        },
        .layer_norm_simnorm => zn.simNormRows(f32, row, row, layer.simnorm_group) catch |err| {
            return assertUnreachable(@src(), "applyNorm: SimNorm in groups of {d}: {s}", .{
                layer.simnorm_group,
                @errorName(err),
            });
        },
        .none, .tanh => assertUnreachable(@src(), "applyNorm: a layer that is not normed", .{}),
    }
}

/// One layer of a policy on `layer_input`, written into `layer_output` (`PolicyLayer`): each output's bias, plus each
/// input times its weight in input order, then the layer's activation - for a normed layer, after the norm
/// (`applyNorm`).
fn applyPolicyLayer(
    layer: PolicyLayer,
    layer_input: []const f32,
    applied: ?AppliedReading,
    layer_output: []f32,
) void {
    const input_count: usize = layer_input.len;
    const output_count: usize = layer_output.len;
    const biases_start: usize = input_count * output_count;
    for (0..output_count) |output_index| {
        // The bias first, then every input's contribution in input order: the kit's order of arithmetic.
        var pre_activation: f32 = layer.weights_and_biases[biases_start + output_index];
        for (layer_input, 0..) |input_value, input_index| {
            const weight: f32 = layer.weights_and_biases[input_index * output_count + output_index];
            pre_activation += input_value * weight;
        }
        // The applied action's terms, after the inputs' and before the activation, in the kit's order.
        if (applied) |reading| {
            for (reading.action, 0..) |applied_value, applied_index| {
                const weight: f32 = reading.block[applied_index * output_count + output_index];
                pre_activation += applied_value * weight;
            }
        }
        layer_output[output_index] = switch (layer.activation) {
            .none => pre_activation,
            .tanh => tanh(pre_activation),
            // A normed layer's activation comes after its norm, which needs every pre-activation first.
            .layer_norm_mish, .layer_norm_simnorm, .layer_norm_silu => pre_activation,
        };
    }
    if (layer.activation.isNormed()) {
        applyNorm(layer, input_count, layer_output);
    }
}

/// THE FLOW's CORRECTION added to `action`, the policy's raw action (`PolicyFlow`): its K Euler steps from zero noise
/// with `observation` as their condition - the time features as `kit_mlp.KitFlow.sampleHost` writes them, the layers
/// as a policy's (`applyPolicyLayer`) - then the coefficients decoded through the synergies, coefficient after
/// coefficient, as the learner adds them (`HostPolicy.addCorrection`).
fn addFlowCorrection(
    flow: *const PolicyFlow,
    observation: []const f32,
    scratch: PolicyScratch,
    action: []f32,
) void {
    const condition_width: usize = observation.len;
    const coefficient_count: usize = flow.coefficientCount();
    const time_feature_count: usize = 2 * @as(usize, flow.time_frequencies);
    const row: []f32 = scratch.flow_row[0..flow.inputWidth()];
    @memcpy(row[0..condition_width], observation);
    const point: []f32 = row[condition_width..][0..coefficient_count];
    @memset(point, 0);
    const time_features: []f32 = row[condition_width + coefficient_count ..][0..time_feature_count];
    const step_size: f32 = 1.0 / float(flow.euler_steps);
    const velocity: []f32 = scratch.flow_velocity[0..coefficient_count];
    for (0..flow.euler_steps) |step_index| {
        const step_time: f32 = float(step_index) * step_size;
        for (0..flow.time_frequencies) |pair| {
            const frequency: f32 = @floatFromInt(@as(u32, 1) << @intCast(pair));
            const angle_rad: f32 = pi * frequency * step_time;
            time_features[2 * pair] = sinRad(angle_rad);
            time_features[2 * pair + 1] = cosRad(angle_rad);
        }
        // The velocity network, ping-pong as the policy's layers, its last layer into the velocity.
        var layer_input: []const f32 = row;
        var input_is_in_ping: bool = false;
        for (flow.layers, 0..) |layer, layer_index| {
            const is_last_layer: bool = layer_index + 1 == flow.layers.len;
            const output_count: usize = flow.widths[layer_index + 1];
            const other_buffer: []f32 = if (input_is_in_ping) scratch.flow_pong else scratch.flow_ping;
            const layer_output: []f32 = if (is_last_layer) velocity else other_buffer[0..output_count];
            applyPolicyLayer(layer, layer_input, null, layer_output);
            layer_input = layer_output;
            input_is_in_ping = !input_is_in_ping;
        }
        for (point, velocity) |*point_value, velocity_value| {
            point_value.* += step_size * velocity_value;
        }
    }
    const action_width: usize = action.len;
    for (point, 0..) |coefficient, synergy| {
        const direction: []const f32 = flow.synergies[synergy * action_width ..][0..action_width];
        for (action, direction) |*component, direction_value| {
            component.* += coefficient * direction_value;
        }
    }
}

/// The action `policy` takes for `observation`, written into `action` (`GenoPolicy`): the observation normalised by
/// the frozen normaliser, passed through the layers - `scratch` holding each layer's input and output - and the last
/// layer's outputs clamped to the controller's range. No randomness: the policy's mean action, as the show and the
/// judge act.
pub fn policyMeanAction(
    policy: *const GenoPolicy,
    observation: []const f32,
    applied: []const f32,
    scratch: PolicyScratch,
    action: []f32,
) void {
    const observation_size: usize = policy.observationSize();
    const action_size: usize = policy.actionSize();
    const widest_layer: usize = policy.widestLayer();
    const observation_fits: bool = observation.len == observation_size;
    assertf(observation_fits, @src(), "policyMeanAction: an observation of {d}, the policy takes {d}", .{
        observation.len,
        observation_size,
    });
    assertf(action.len == action_size, @src(), "policyMeanAction: an action of {d}, the policy gives {d}", .{
        action.len,
        action_size,
    });
    const scratch_fits: bool = scratch.ping.len >= widest_layer and scratch.pong.len >= widest_layer;
    assertf(scratch_fits, @src(), "policyMeanAction: scratch of {d} and {d}, the widest layer {d}", .{
        scratch.ping.len,
        scratch.pong.len,
        widest_layer,
    });
    // The observation copied into the ping buffer, and normalised there by the frozen normaliser - the function that
    // normalised every observation the policy trained on.
    const normalized_observation: []f32 = scratch.ping[0..observation_size];
    @memcpy(normalized_observation, observation);
    if (policy.normalization) |normalization| {
        normalization.applyInPlaceF32(normalized_observation) catch {
            assertUnreachable(@src(), "policyMeanAction: a normaliser of another size than the observation", .{});
        };
    }
    // The layers, ping-pong: each reads the buffer the one before it wrote. The last writes straight into `action`.
    var layer_input: []const f32 = normalized_observation;
    var input_is_in_ping: bool = true;
    for (policy.layers, 0..) |layer, layer_index| {
        const is_last_layer: bool = layer_index + 1 == policy.layers.len;
        const output_count: usize = policy.widths[layer_index + 1];
        const other_buffer: []f32 = if (input_is_in_ping) scratch.pong else scratch.ping;
        const layer_output: []f32 = if (is_last_layer) action else other_buffer[0..output_count];
        const is_first_layer: bool = layer_index == 0;
        const reading: ?AppliedReading = if (is_first_layer) policy.appliedReading(applied) else null;
        applyPolicyLayer(layer, layer_input, reading, layer_output);
        layer_input = layer_output;
        input_is_in_ping = !input_is_in_ping;
    }
    // A flow's correction, before the range: added to the raw action as the learner adds it.
    if (policy.flow) |*flow| {
        addFlowCorrection(flow, observation, scratch, action);
    }
    // The mean action, held to the controller's range - and never a non-finite number into the physics: a NaN target
    // makes NaN bodies, which no failure rule ever catches (every comparison with NaN is false). A non-finite component
    // becomes zero, the servo alone on that joint, as the SuperTrack learner does with its own actions. A policy with
    // no limit (SuperTrack's, an infinite `action_limit`) is held by nothing else.
    for (action) |*component| {
        const finite_component: f32 = if (isFinite(component.*)) component.* else 0.0;
        component.* = clamp(finite_component, -policy.action_limit, policy.action_limit);
    }
}

/// The policy file's activation for a kit layer's kind (`PolicyActivation`): the layer computed the same way. A dense
/// ReLU or ELU layer has none - no network a policy file carries uses one (an ELU network is a critic).
fn policyActivationOf(kind: kit_mlp.KitLayerKind) PolicyActivation {
    return switch (kind) {
        .dense_tanh => .tanh,
        .normed_mish => .layer_norm_mish,
        .normed_silu => .layer_norm_silu,
        .normed_simnorm => .layer_norm_simnorm,
        .plain => .none,
        .dense_relu, .dense_elu => {
            const kind_name: []const u8 = @tagName(kind);
            assertUnreachable(@src(), "a policy file carries no {s} layer", .{kind_name});
            return .none;
        },
    };
}

/// A learner's flow as the policy file keeps it (`resident.FlowPolicyParts`, `PolicyFlow`): each layer's parameters
/// copied out of the CPU's copy of the weights - W, b, then a normed layer's gains and norm biases, as the kit lays
/// them - its widths from the layers' own, its sampler's settings and its synergies, for an action of `action_count`.
/// Memory: the flow's arrays allocated with `gpa`, the caller's (`PolicyFlow.deinit`).
fn policyFlowOf(
    gpa: Allocator,
    parts: resident.FlowPolicyParts,
    action_count: usize,
) !PolicyFlow {
    const layer_count: usize = parts.layers.len;
    const widths: []u32 = try gpa.alloc(u32, layer_count + 1);
    errdefer gpa.free(widths);
    widths[0] = parts.layers[0].input_width;
    const layers: []PolicyLayer = try gpa.alloc(PolicyLayer, layer_count);
    var layers_made: usize = 0;
    errdefer {
        for (layers[0..layers_made]) |layer| {
            gpa.free(layer.weights_and_biases);
        }
        gpa.free(layers);
    }
    for (parts.layers, layers, 0..) |kit_layer, *layer, layer_index| {
        const chained: bool = kit_layer.input_width == widths[layer_index];
        assertf(chained, @src(), "policyFlowOf: layer {d} reads {d}, the layer before gives {d}", .{
            layer_index,
            kit_layer.input_width,
            widths[layer_index],
        });
        widths[layer_index + 1] = kit_layer.output_width;
        const kit_parameters: []const f32 =
            parts.parameters[kit_layer.weights_offset..][0..kit_layer.parameterFloats()];
        layer.* = .{
            .activation = policyActivationOf(kit_layer.kind),
            .weights_and_biases = try gpa.dupe(f32, kit_parameters),
            .norm_epsilon = if (kit_layer.kind.isNormed()) kit_layer.norm_epsilon else 0,
            .simnorm_group = if (kit_layer.kind == .normed_simnorm) kit_layer.simnorm_group else 0,
        };
        layers_made += 1;
    }
    const coefficient_count: usize = widths[layer_count];
    const synergy_count: usize = coefficient_count * action_count;
    assertf(parts.synergies.len == synergy_count, @src(), "policyFlowOf: {d} synergy numbers, want {d}", .{
        parts.synergies.len,
        synergy_count,
    });
    const flow: PolicyFlow = .{
        .widths = widths,
        .layers = layers,
        .euler_steps = parts.euler_steps,
        .time_frequencies = parts.time_frequencies,
        .synergies = try gpa.dupe(f32, parts.synergies),
    };
    return flow;
}

/// What a PPO actor is made of, as `robot_gym.GpuPpoOn` and `robot_ppo_track.Trainer` keep it - everything
/// `policyOfPpo` needs, and nothing of the critic or the optimiser.
pub const PpoPolicyParts = struct {
    /// The GPU kit's parameters - both networks and the log-standard-deviations, contiguous - as the weights file
    /// holds them: the latest readback, not the actor's CPU copy, which can lag it by an update.
    kit_parameters: []const f32,
    /// Where each of the actor's three layers starts among them (`GpuPpoOn.p_off`).
    actor_layer_offsets: [3]u32,
    /// The actor's widths: the observation's inputs, its two hidden layers' width, the action's components.
    observation_size: usize,
    hidden_width: usize,
    action_size: usize,
    /// The trainer's observation normaliser (`Trainer.observation_normalizer`), copied into the policy and frozen
    /// there; null when the trainer does not normalise.
    observation_normalizer: ?zrl.ObsNormalizer,
    /// The controller's range, scale and filter (`robot_track_env.Options.action_limit`, `.action_scale`, `.beta`).
    action_limit: f32,
    action_scale: f32,
    filter_beta: f32,
    /// Physics steps a decision is held for (`robot_track_env.Options.decimation`).
    decimation: u32,
};

/// The policy of a PPO actor (`PpoPolicyParts`): its widths, its three layers - tanh, tanh and linear - copied out of
/// the kit's parameters, and a frozen copy of the trainer's normaliser. Memory: the policy's arrays are allocated with
/// `gpa` and are the caller's - `deinit(gpa)` frees them, or, when `gpa` is an arena, the arena does.
pub fn policyOfPpo(gpa: Allocator, parts: PpoPolicyParts) !GenoPolicy {
    const widths: []u32 = try gpa.alloc(u32, 4);
    errdefer gpa.free(widths);
    widths[0] = @intCast(parts.observation_size);
    widths[1] = @intCast(parts.hidden_width);
    widths[2] = @intCast(parts.hidden_width);
    widths[3] = @intCast(parts.action_size);
    const layer_activations = [3]PolicyActivation{ .tanh, .tanh, .none };
    const layers: []PolicyLayer = try gpa.alloc(PolicyLayer, 3);
    var layers_made: usize = 0;
    errdefer {
        for (layers[0..layers_made]) |layer| {
            gpa.free(layer.weights_and_biases);
        }
        gpa.free(layers);
    }
    for (layers, 0..) |*layer, layer_index| {
        const input_count: usize = widths[layer_index];
        const output_count: usize = widths[layer_index + 1];
        const layer_activation: PolicyActivation = layer_activations[layer_index];
        const parameter_count: usize = PolicyLayer.parameterCount(layer_activation, input_count, output_count);
        const layer_start: usize = parts.actor_layer_offsets[layer_index];
        const layer_parameters: []const f32 = parts.kit_parameters[layer_start..][0..parameter_count];
        const weights_and_biases: []f32 = try gpa.dupe(f32, layer_parameters);
        layer.* = .{ .activation = layer_activations[layer_index], .weights_and_biases = weights_and_biases };
        layers_made += 1;
    }
    // The normaliser copied, so that the trainer's next observations cannot move the policy's.
    var normalization: ?zrl.ObsNormalizer = null;
    if (parts.observation_normalizer) |trainer_normalizer| {
        const frozen_mean: []f64 = try gpa.dupe(f64, trainer_normalizer.mean);
        errdefer gpa.free(frozen_mean);
        const frozen_m2: []f64 = try gpa.dupe(f64, trainer_normalizer.m2);
        normalization = .{
            .mean = frozen_mean,
            .m2 = frozen_m2,
            .count = trainer_normalizer.count,
            .clip = trainer_normalizer.clip,
            .epsilon = trainer_normalizer.epsilon,
        };
    }
    const policy: GenoPolicy = .{
        .widths = widths,
        .layers = layers,
        .normalization = normalization,
        .action_limit = parts.action_limit,
        .action_scale = parts.action_scale,
        .filter_beta = parts.filter_beta,
        .observation = .drecon,
        .decimation = parts.decimation,
    };
    return policy;
}

/// The policy of a SuperTrack learner (`robot_track_resident.PolicyParts`): its three layers - tanh, tanh and linear -
/// copied out of the packed weights acting uses, reading SuperTrack's features (the goal then the state, normalised by
/// a frozen copy of the learner's feature statistics), deciding with no limit and through the learner's action filter
/// (`PolicyParts.filter`; the limbs' stiffnesses, where the action carries them, through `stiffness_filter`) -
/// exactly as the learner acts on the fleet, whose action scale is `action_scale`.
///
/// The packed first layer is already a dense layer over `[goal | state]` in `PolicyLayer`'s layout: a row of weights
/// per input, the goal's inputs first, then its biases. So each layer is one slice of the packed weights, in order.
/// Memory: the policy's arrays are allocated with `gpa` and are the caller's - `deinit(gpa)` frees them, or, when
/// `gpa` is an arena, the arena does.
/// `decimation` is the learner's clock (`robot_track.Fleet.Options.decide_every`): the player decides as often as the
/// policy was trained to.
pub fn policyOfSuperTrack(
    gpa: Allocator,
    parts: resident.PolicyParts,
    action_scale: f32,
    decimation: u32,
) !GenoPolicy {
    // The goal - the features and the root target's slots - then the state.
    const observation_size: usize = resident.supertrackGoalWidth(parts.feature_count) + parts.feature_count;
    const widths: []u32 = try gpa.alloc(u32, 4);
    errdefer gpa.free(widths);
    widths[0] = @intCast(observation_size);
    widths[1] = @intCast(parts.hidden_width);
    widths[2] = @intCast(parts.hidden_width);
    widths[3] = @intCast(parts.action_count);
    const layer_activations = [3]PolicyActivation{ .tanh, .tanh, .none };
    const layers: []PolicyLayer = try gpa.alloc(PolicyLayer, 3);
    var layers_made: usize = 0;
    errdefer {
        for (layers[0..layers_made]) |layer| {
            gpa.free(layer.weights_and_biases);
        }
        gpa.free(layers);
    }
    var layer_start: usize = 0;
    for (layers, 0..) |*layer, layer_index| {
        const input_count: usize = widths[layer_index];
        const output_count: usize = widths[layer_index + 1];
        const layer_activation: PolicyActivation = layer_activations[layer_index];
        const parameter_count: usize = PolicyLayer.parameterCount(layer_activation, input_count, output_count);
        const layer_parameters: []const f32 = parts.packed_weights[layer_start..][0..parameter_count];
        const weights_and_biases: []f32 = try gpa.dupe(f32, layer_parameters);
        layer.* = .{ .activation = layer_activations[layer_index], .weights_and_biases = weights_and_biases };
        layers_made += 1;
        layer_start += parameter_count;
    }
    // The block through which a policy reads the action applied before its decision, after the layers: kept when any
    // weight in it is not zero (a policy trained with `sees_applied`); an all-zero block adds exactly nothing, so it is
    // left out and the policy plays as one that reads no applied action.
    const applied_block_size: usize = parts.action_count * parts.hidden_width;
    const packed_block: []const f32 = parts.packed_weights[layer_start..][0..applied_block_size];
    const reads_applied_action: bool = for (packed_block) |weight| {
        if (weight != 0) {
            break true;
        }
    } else false;
    const applied_block: ?[]f32 = if (reads_applied_action) try gpa.dupe(f32, packed_block) else null;
    errdefer if (applied_block) |block| gpa.free(block);
    layer_start += applied_block_size;
    const every_weight_used: bool = layer_start == parts.packed_weights.len;
    assertf(every_weight_used, @src(), "policyOfSuperTrack: the layers hold {d} of {d} packed weights", .{
        layer_start,
        parts.packed_weights.len,
    });
    // The statistics copied, so that the learner's later normaliser - a resumed run measures its own - cannot move
    // the policy's.
    const frozen_means: []f32 = try gpa.dupe(f32, parts.normalizer.mean);
    errdefer gpa.free(frozen_means);
    const frozen_spreads: []f32 = try gpa.dupe(f32, parts.normalizer.spread);
    errdefer gpa.free(frozen_spreads);
    // The flow correcting the policy, when the learner has one: copied out of the CPU's copy of its weights.
    const flow: ?PolicyFlow = if (parts.flow) |flow_parts|
        try policyFlowOf(gpa, flow_parts, parts.action_count)
    else
        null;
    const no_limit: f32 = inf(f32);
    const policy: GenoPolicy = .{
        .widths = widths,
        .layers = layers,
        .normalization = null,
        .action_limit = no_limit,
        .action_scale = action_scale,
        .filter_beta = parts.filter,
        .observation = .{ .supertrack_features = .{
            .normalizer = .{ .mean = frozen_means, .spread = frozen_spreads },
            .root_target = parts.root_target,
        } },
        .decimation = decimation,
        .applied_block = applied_block,
        .stiffness_count = @intCast(parts.stiffness_count),
        .stiffness_filter_beta = parts.stiffness_filter,
        .flow = flow,
    };
    return policy;
}

/// A zimrnum `NormedDense` as the player's layer (`PolicyLayer`): its four tensors in zimrnum's order - the linear
/// part's weight and bias, the norm's gain and bias - and its settings: the norm's epsilon, and SimNorm's group for a
/// layer ending in SimNorm. A layer ending in Mish is `layer_norm_mish`; one ending in SimNorm `layer_norm_simnorm`;
/// EfficientTDMPC's encoder and policy have no other kind. Memory: the layer's numbers from `gpa`, the caller's.
pub fn normedPolicyLayer(gpa: Allocator, normed: zn.NormedDense(f32)) !PolicyLayer {
    const activation: PolicyActivation = switch (normed.activation) {
        .mish => .layer_norm_mish,
        .sim_norm => .layer_norm_simnorm,
        else => {
            const activation_name: []const u8 = @tagName(normed.activation);
            assertUnreachable(@src(), "normedPolicyLayer: a normed layer ending in {s}", .{activation_name});
            return error.PolicyActivationUnknown;
        },
    };
    const simnorm_group: u32 = switch (normed.activation) {
        .sim_norm => |group| @intCast(group),
        else => 0,
    };
    var value_count: usize = 0;
    for (normed.tensors()) |tensor| {
        value_count += tensor.data.len;
    }
    const weights_and_biases: []f32 = try gpa.alloc(f32, value_count);
    var filled: usize = 0;
    for (normed.tensors()) |tensor| {
        @memcpy(weights_and_biases[filled..][0..tensor.data.len], tensor.data);
        filled += tensor.data.len;
    }
    const layer: PolicyLayer = .{
        .activation = activation,
        .weights_and_biases = weights_and_biases,
        .norm_epsilon = normed.norm.epsilon,
        .simnorm_group = simnorm_group,
    };
    return layer;
}

/// The policy an EfficientTDMPC agent deploys (`TdmpcAgent.Networks`), as a `GenoPolicy`. The agent acts by
/// planning; its policy network is what the planner taught, and what the show and the judge run without planning:
///
///     DReCon's observation, as it is - no normaliser in front of the encoder: its first layer's norm stands in for one
///     encoder: normed Mish layers, then a normed SimNorm layer - the latent state
///     policy:  normed Mish layers, then its HEAD - a plain linear layer of 2 x A outputs
///     the mean: tanh of the head's first A outputs
///
/// The head gives a raw centre and a raw spread for each of the A action dimensions (`zimrrl.TanhMeanGaussian`); the
/// mean action is tanh of the centre, so the file keeps the head's first A columns of weights and their biases and
/// drops the spread's - a last layer of A outputs through tanh. Everything else is the learner's controller: DReCon's
/// observation, its decision interval and filter, its action scale; the limit is 1, which tanh never reaches.
/// Memory: the policy's arrays from `gpa`, the caller's (`GenoPolicy.deinit`).
pub fn policyOfTdmpc(
    gpa: Allocator,
    networks: *const TdmpcAgent.Networks,
    learner: TdmpcLearner,
) !GenoPolicy {
    const encoder: zn.Mlp(f32) = networks.encoder;
    const policy_network: zn.Mlp(f32) = networks.policy;
    const encoder_last: zn.NormedDense(f32) = switch (encoder.last) {
        .normed => |normed| normed,
        .plain => {
            assertUnreachable(@src(), "policyOfTdmpc: an encoder without its SimNorm layer", .{});
            return error.PolicyActivationUnknown;
        },
    };
    const head: zn.Dense(f32) = switch (policy_network.last) {
        .plain => |plain| plain,
        .normed => {
            assertUnreachable(@src(), "policyOfTdmpc: a policy whose head is normed", .{});
            return error.PolicyActivationUnknown;
        },
    };
    const head_input_count: usize = head.weight.shape[0];
    const head_output_count: usize = head.weight.shape[1];
    const action_count: usize = head_output_count / 2;
    // The head gives two numbers per action dimension - the centres, then the spreads - so its width is even.
    assertf(head_output_count == 2 * action_count, @src(), "policyOfTdmpc: a head of {d} outputs", .{
        head_output_count,
    });
    // The layers in order: the encoder's hidden ones, its SimNorm layer, the policy's hidden ones, the mean.
    const layer_count: usize = encoder.hidden.len + 1 + policy_network.hidden.len + 1;
    const layers: []PolicyLayer = try gpa.alloc(PolicyLayer, layer_count);
    var layers_made: usize = 0;
    errdefer {
        for (layers[0..layers_made]) |layer| {
            gpa.free(layer.weights_and_biases);
        }
        gpa.free(layers);
    }
    const widths: []u32 = try gpa.alloc(u32, layer_count + 1);
    errdefer gpa.free(widths);
    widths[0] = @intCast(encoder.spec.input);
    const normed_layers_in_order = [_][]const zn.NormedDense(f32){
        encoder.hidden,
        &.{encoder_last},
        policy_network.hidden,
    };
    for (normed_layers_in_order) |normed_layers| {
        for (normed_layers) |normed| {
            layers[layers_made] = try normedPolicyLayer(gpa, normed);
            widths[layers_made + 1] = @intCast(normed.dense.weight.shape[1]);
            layers_made += 1;
        }
    }
    // The mean: the head's first A columns - row i of its weight keeps entries 0 .. A - and their biases, through tanh.
    const mean_values: []f32 = try gpa.alloc(f32, PolicyLayer.parameterCount(.tanh, head_input_count, action_count));
    for (0..head_input_count) |input_index| {
        const head_row: []const f32 = head.weight.data[input_index * head_output_count ..][0..action_count];
        @memcpy(mean_values[input_index * action_count ..][0..action_count], head_row);
    }
    const mean_biases_start: usize = head_input_count * action_count;
    @memcpy(mean_values[mean_biases_start..][0..action_count], head.bias.data[0..action_count]);
    layers[layers_made] = .{ .activation = .tanh, .weights_and_biases = mean_values };
    widths[layers_made + 1] = @intCast(action_count);
    layers_made += 1;
    const policy: GenoPolicy = .{
        .widths = widths,
        .layers = layers,
        .normalization = null,
        .action_limit = 1.0,
        .action_scale = learner.action_scale,
        .filter_beta = learner.beta,
        .observation = .drecon,
        .decimation = learner.decimation,
    };
    return policy;
}

/// A policy file (`GenoPolicy`): a `Header`; an `ObservationHeader`; then each layer - a
/// `LayerHeader` and its weights and biases (f32, W then b, then for a normed layer the norm's gain and bias); then,
/// when the observation is normalised, the frozen normaliser's per-input means and sums of squared deviations (f64
/// each); then, for SuperTrack's features, the clip's per-feature means and spreads (f32 each).
///
///     Header              magic, version, layer count, flags, observation size, limit, scale, filter, normaliser's
///                         count, clip and epsilon
///     ObservationHeader   which observation (`ObservationKind`), the decision interval, the feature count
///     layer 1 .. n        LayerHeader (with a normed layer's SimNorm group and epsilon), then W and b - and the
///                         norm's gain and bias for a normed layer (`PolicyActivation.isNormed`)
///     normaliser          means, sums of squared deviations             when `Flags.normalizes_observations`
///     features            means, spreads                                when the observation is SuperTrack's
///
/// A file of any other version is refused: the layout has one version, its own, and nothing older is kept.
///
/// The header and the layers' headers are written and read as they lie in memory: an `extern struct` has C's layout,
/// the same on every target, so each declaration below IS the file's layout, for writing and for reading alike - there
/// are no two hand-written sequences to keep in step. Every target zimr builds for is little-endian (checked below),
/// so the bytes are the same everywhere.
///
/// A file is the only form a policy has outside a program, so its reader trusts none of it: every count is checked
/// against the bytes left before anything is allocated, with arithmetic that cannot overflow, and a file that is no
/// policy is refused by a name that says why (`ReadError`).
pub const PolicyFile = struct {
    pub const magic: [4]u8 = .{ 'G', 'P', 'O', 'L' };
    /// The layout's version. A file of another is refused (`ReadError.PolicyVersionUnknown`): a file written before
    /// the layout last changed is written again by its trainer, not read in an older form.
    pub const version: u32 = 5;

    /// A file's flags (`Header.flags`), as a bitpack struct: a bit this reader does not know is one field to check.
    pub const Flags = bitpack struct(u32) {
        normalizes_observations: bool,
        /// The file ends with a flow correcting the policy (`FlowHeader`, `GenoPolicy.flow`).
        holds_flow: bool = false,
        unknown: u30 = 0,
    };

    /// The start of every policy file. The frozen normaliser's count, clip and epsilon are zero when the observation is
    /// not normalised.
    pub const Header = extern struct {
        magic: [4]u8,
        version: u32,
        layer_count: u32,
        /// `Flags`, as its backing integer.
        flags: u32,
        observation_size: u32,
        action_limit: f32,
        action_scale: f32,
        filter_beta: f32,
        /// The limbs' stiffnesses at the action's end (`GenoPolicy.stiffness_count`) and their filter's share: 0 and
        /// 1 for a policy whose action is the joints' alone.
        stiffness_filter_beta: f32,
        stiffness_count: u32,
        observations_counted: f64,
        observation_clip: f64,
        observation_epsilon: f64,
    };

    /// What a policy reads and how often it decides, after the `Header`. `feature_count` is the
    /// width of SuperTrack's feature normaliser - the observation is the goal's features and the root target's slots,
    /// then the state's features (`SuperTrackObservation`) - and zero for DReCon's observation.
    pub const ObservationHeader = extern struct {
        /// `ObservationKind`, as its backing integer.
        kind: u32,
        decimation: u32,
        feature_count: u32,
        /// The numbers of the block reading the applied action (`GenoPolicy.applied_block`), written last: 0 for none.
        applied_block_count: u32 = 0,
        /// Whether SuperTrack's goal holds the root target in its slots (1) or zeros (0): 0 for DReCon's observation.
        root_target: u32 = 0,
    };

    /// What precedes each layer's weights and biases: its output count (its input count is the width before it), its
    /// activation (`PolicyActivation`'s backing integer), and a normed layer's settings - its SimNorm group (a SimNorm
    /// layer's, zero for any other) and its norm's epsilon (zero for a layer that is not normed).
    pub const LayerHeader = extern struct {
        output_count: u32,
        activation: u32,
        simnorm_group: u32,
        norm_epsilon: f32,
    };

    /// THE FLOW's SECTION, last in a file that holds one (`Flags.holds_flow`, `PolicyFlow`): this header, then its
    /// layers as the policy's are written - a `LayerHeader` and the parameters each, the first reading the observation,
    /// the point and the time features - then the synergies, [coefficient][action]. Only with SuperTrack's observation,
    /// not normalised by a policy normaliser: the flow's condition is the observation as the layers read it.
    pub const FlowHeader = extern struct {
        layer_count: u32,
        euler_steps: u32,
        time_frequencies: u32,
        coefficient_count: u32,
    };

    /// The most time frequencies a flow's file may say (`FlowHeader.time_frequencies`): 2^p must fit a 32-bit integer.
    const most_time_frequencies: u32 = 24;

    comptime {
        if (builtin.cpu.arch.endian() != .little) {
            @compileError("PolicyFile writes its headers as they lie in memory, which assumes a little-endian target");
        }
        // And as they lie in memory they have no padding: a padding byte would be written as whatever the stack
        // held, and one policy written twice would make two different files.
        const headers = [_]type{ Header, ObservationHeader, LayerHeader, FlowHeader };
        for (headers) |HeaderType| {
            if (!resident.hasNoPadding(HeaderType)) {
                @compileError("PolicyFile's " ++ @typeName(HeaderType) ++ " has padding: its fields do not fill it");
            }
        }
    }

    /// Why a file is no policy: the wrong first bytes, a version this reader does not know, flags it does not know, too
    /// few bytes for what the file says it holds, too many - bytes after its end - no layer, an activation it does not
    /// know, a normed layer's settings that cannot be (an epsilon not positive and finite, a SimNorm group of zero or
    /// one that does not divide the layer's outputs, or settings on a layer that is not normed), or a normaliser that
    /// cannot be (a clip or an epsilon not positive, a statistic not finite, a sum of
    /// squared deviations below zero), an observation it does not know, a decision interval of zero, SuperTrack's
    /// feature statistics that cannot be (not half the observation past the root target's slots, a spread not
    /// positive and finite, a mean not finite), a root target's switch that is neither 0 nor 1 (or not 0 for an
    /// observation without the slots), or a block reading the applied action of a size the first layer cannot read.
    pub const ReadError = error{
        NotAPolicyFile,
        PolicyVersionUnknown,
        PolicyObservationUnknown,
        PolicyDecimationInvalid,
        PolicyStiffnessInvalid,
        PolicyFeaturesInvalid,
        PolicyRootTargetInvalid,
        PolicyFlagsUnknown,
        PolicyTruncated,
        PolicyHasTrailingBytes,
        PolicyHasNoLayers,
        PolicyActivationUnknown,
        PolicyNormInvalid,
        PolicyNormalizationInvalid,
        PolicyFlowInvalid,
        PolicyAppliedBlockInvalid,
        OutOfMemory,
    };

    /// The file's bytes for `policy`, allocated with `gpa` and the caller's to free (or its arena's). The policy must
    /// be one `decode` reads back: a width more than its layers, each layer holding the parameters of its shape, a
    /// normaliser as wide as the observation.
    pub fn encode(gpa: Allocator, policy: *const GenoPolicy) ![]u8 {
        const layer_count: usize = policy.layers.len;
        assertf(layer_count > 0, @src(), "PolicyFile.encode: a policy with no layer", .{});
        assertf(policy.widths.len == layer_count + 1, @src(), "PolicyFile.encode: {d} widths for {d} layers", .{
            policy.widths.len,
            layer_count,
        });
        for (policy.layers, 0..) |layer, layer_index| {
            const parameter_count: usize = PolicyLayer.parameterCount(
                layer.activation,
                policy.widths[layer_index],
                policy.widths[layer_index + 1],
            );
            const holds_its_parameters: bool = layer.weights_and_biases.len == parameter_count;
            assertf(holds_its_parameters, @src(), "PolicyFile.encode: layer {d} holds {d} parameters of {d}", .{
                layer_index,
                layer.weights_and_biases.len,
                parameter_count,
            });
            const output_count: u32 = policy.widths[layer_index + 1];
            const norm_problem: ?ReadError = normProblem(
                layer.activation,
                output_count,
                layer.simnorm_group,
                layer.norm_epsilon,
            );
            assertf(norm_problem == null, @src(), "PolicyFile.encode: layer {d}'s norm settings cannot be read back", .{
                layer_index,
            });
        }
        const normalization: ?zrl.ObsNormalizer = policy.normalization;
        if (normalization) |normalizer| {
            const normalizer_fits: bool = normalizer.mean.len == policy.observationSize() and
                normalizer.m2.len == policy.observationSize();
            assertf(normalizer_fits, @src(), "PolicyFile.encode: a normaliser of {d}, an observation of {d}", .{
                normalizer.mean.len,
                policy.observationSize(),
            });
        }
        assertf(policy.decimation > 0, @src(), "PolicyFile.encode: a decision interval of zero", .{});
        const stiffness_readable: bool =
            stiffnessProblem(policy.stiffness_count, policy.stiffness_filter_beta, policy.actionSize()) == null;
        assertf(stiffness_readable, @src(), "PolicyFile.encode: {d} stiffnesses at a share of {d} in {d} actions", .{
            policy.stiffness_count,
            policy.stiffness_filter_beta,
            policy.actionSize(),
        });
        const feature_count: usize = switch (policy.observation) {
            .drecon => 0,
            .supertrack_features => |observation| observation.normalizer.mean.len,
        };
        const root_target: bool = switch (policy.observation) {
            .drecon => false,
            .supertrack_features => |observation| observation.root_target,
        };
        if (policy.observation == .supertrack_features) {
            const observation: SuperTrackObservation = policy.observation.supertrack_features;
            const features_fit: bool = observation.size() == policy.observationSize() and
                observation.normalizer.spread.len == feature_count;
            assertf(features_fit, @src(), "PolicyFile.encode: {d} features for an observation of {d}", .{
                feature_count,
                policy.observationSize(),
            });
        }
        if (policy.flow) |*flow| {
            assertFlowWritable(policy, flow);
        }
        const flags: Flags = .{
            .normalizes_observations = normalization != null,
            .holds_flow = policy.flow != null,
        };
        const header: Header = .{
            .magic = magic,
            .version = version,
            .layer_count = @intCast(layer_count),
            .flags = @bitCast(flags),
            .observation_size = policy.widths[0],
            .action_limit = policy.action_limit,
            .action_scale = policy.action_scale,
            .filter_beta = policy.filter_beta,
            .stiffness_filter_beta = policy.stiffness_filter_beta,
            .stiffness_count = policy.stiffness_count,
            .observations_counted = if (normalization) |normalizer| normalizer.count else 0,
            .observation_clip = if (normalization) |normalizer| normalizer.clip else 0,
            .observation_epsilon = if (normalization) |normalizer| normalizer.epsilon else 0,
        };
        const observation_kind: ObservationKind = policy.observation;
        const observation_header: ObservationHeader = .{
            .kind = @backingInt(observation_kind),
            .decimation = policy.decimation,
            .feature_count = @intCast(feature_count),
            .applied_block_count = if (policy.applied_block) |block| @intCast(block.len) else 0,
            .root_target = @intFromBool(root_target),
        };
        var bytes: ArrayList(u8) = .empty;
        errdefer bytes.deinit(gpa);
        try bytes.appendSlice(gpa, asBytes(&header));
        try bytes.appendSlice(gpa, asBytes(&observation_header));
        for (policy.layers, 0..) |layer, layer_index| {
            try appendLayer(gpa, &bytes, layer, policy.widths[layer_index + 1]);
        }
        if (normalization) |normalizer| {
            try bytes.appendSlice(gpa, sliceAsBytes(normalizer.mean));
            try bytes.appendSlice(gpa, sliceAsBytes(normalizer.m2));
        }
        switch (policy.observation) {
            .drecon => {},
            .supertrack_features => |observation| {
                try bytes.appendSlice(gpa, sliceAsBytes(observation.normalizer.mean));
                try bytes.appendSlice(gpa, sliceAsBytes(observation.normalizer.spread));
            },
        }
        if (policy.applied_block) |block| {
            try bytes.appendSlice(gpa, sliceAsBytes(block));
        }
        if (policy.flow) |*flow| {
            const flow_header: FlowHeader = .{
                .layer_count = @intCast(flow.layers.len),
                .euler_steps = flow.euler_steps,
                .time_frequencies = flow.time_frequencies,
                .coefficient_count = @intCast(flow.coefficientCount()),
            };
            try bytes.appendSlice(gpa, asBytes(&flow_header));
            for (flow.layers, 0..) |layer, layer_index| {
                try appendLayer(gpa, &bytes, layer, flow.widths[layer_index + 1]);
            }
            try bytes.appendSlice(gpa, sliceAsBytes(flow.synergies));
        }
        return bytes.toOwnedSlice(gpa);
    }

    /// A layer as a file holds it: its `LayerHeader`, then its parameters.
    fn appendLayer(
        gpa: Allocator,
        bytes: *ArrayList(u8),
        layer: PolicyLayer,
        output_count: u32,
    ) !void {
        const layer_header: LayerHeader = .{
            .output_count = output_count,
            .activation = @backingInt(layer.activation),
            .simnorm_group = layer.simnorm_group,
            .norm_epsilon = layer.norm_epsilon,
        };
        try bytes.appendSlice(gpa, asBytes(&layer_header));
        try bytes.appendSlice(gpa, sliceAsBytes(layer.weights_and_biases));
    }

    /// That a policy's flow is one `decode` reads back: SuperTrack's observation, not normalised by a policy
    /// normaliser; an input of the observation, the point and the time features; each layer holding its shape's
    /// parameters and norm settings it can be read with; synergies for every coefficient and action number.
    fn assertFlowWritable(policy: *const GenoPolicy, flow: *const PolicyFlow) void {
        const condition_fits: bool = policy.observation == .supertrack_features and policy.normalization == null;
        assertf(condition_fits, @src(), "PolicyFile.encode: a flow reads SuperTrack's observation as it is", .{});
        const time_feature_count: usize = 2 * @as(usize, flow.time_frequencies);
        const input_width: usize = policy.observationSize() + flow.coefficientCount() + time_feature_count;
        const settings_fit: bool = flow.layers.len > 0 and flow.widths.len == flow.layers.len + 1 and
            flow.euler_steps > 0 and flow.time_frequencies <= most_time_frequencies and
            flow.inputWidth() == input_width;
        assertf(settings_fit, @src(), "PolicyFile.encode: a flow's settings that cannot be read back", .{});
        for (flow.layers, 0..) |layer, layer_index| {
            const input_count: u32 = flow.widths[layer_index];
            const output_count: u32 = flow.widths[layer_index + 1];
            const parameter_count: usize = PolicyLayer.parameterCount(layer.activation, input_count, output_count);
            const norm_problem: ?ReadError =
                normProblem(layer.activation, output_count, layer.simnorm_group, layer.norm_epsilon);
            const layer_fits: bool = layer.weights_and_biases.len == parameter_count and norm_problem == null;
            assertf(layer_fits, @src(), "PolicyFile.encode: the flow's layer {d} cannot be read back", .{layer_index});
        }
        const synergy_count: usize = flow.coefficientCount() * policy.actionSize();
        assertf(flow.synergies.len == synergy_count, @src(), "PolicyFile.encode: {d} synergy numbers, want {d}", .{
            flow.synergies.len,
            synergy_count,
        });
    }

    /// The policy in a file's `bytes` (`encode`). Memory: its arrays are allocated with `gpa` and are the caller's -
    /// `deinit(gpa)` frees them, or, when `gpa` is an arena, the arena does; nothing points into `bytes`.
    pub fn decode(gpa: Allocator, bytes: []const u8) ReadError!GenoPolicy {
        var reader: Reader = .{ .bytes = bytes };
        const first_bytes: []const u8 = try reader.take(magic.len);
        if (!eql(u8, first_bytes, &magic)) {
            return error.NotAPolicyFile;
        }
        reader.at = 0;
        const header: Header = bytesToValue(Header, try reader.take(@sizeOf(Header)));
        if (header.version != version) {
            return error.PolicyVersionUnknown;
        }
        const observation_header: ObservationHeader = bytesToValue(
            ObservationHeader,
            try reader.take(@sizeOf(ObservationHeader)),
        );
        const observation_kind: ObservationKind = fromInt(ObservationKind, observation_header.kind) orelse {
            return error.PolicyObservationUnknown;
        };
        if (observation_header.decimation == 0) {
            return error.PolicyDecimationInvalid;
        }
        // SuperTrack's observation is the goal's features and the root target's slots, then the state's features:
        // past the slots, two halves. Halving what is left rather than doubling the count: a damaged count of four
        // billion doubled would overflow a 32-bit `usize`, the web's.
        const feature_count: usize = observation_header.feature_count;
        const root_target_size: usize = rbt.root_target_size;
        const holds_root_slots: bool = header.observation_size >= root_target_size;
        const observation_features: usize = header.observation_size -| root_target_size;
        const features_are_two_halves: bool = holds_root_slots and observation_features % 2 == 0;
        const features_are_half: bool = features_are_two_halves and feature_count == observation_features / 2;
        const features_match_observation: bool = switch (observation_kind) {
            .drecon => feature_count == 0,
            .supertrack_features => feature_count > 0 and features_are_half,
        };
        if (!features_match_observation) {
            return error.PolicyFeaturesInvalid;
        }
        // The root target's switch: 0 or 1, and 0 for an observation without the slots.
        const root_target_valid: bool = switch (observation_kind) {
            .drecon => observation_header.root_target == 0,
            .supertrack_features => observation_header.root_target <= 1,
        };
        if (!root_target_valid) {
            return error.PolicyRootTargetInvalid;
        }
        const flags: Flags = @bitCast(header.flags);
        if (flags.unknown != 0) {
            return error.PolicyFlagsUnknown;
        }
        const layer_count: usize = header.layer_count;
        if (layer_count == 0) {
            return error.PolicyHasNoLayers;
        }
        // The counts checked against the bytes left before anything is allocated: a damaged count asks for no memory.
        const least_layer_bytes: usize = mulChecked(usize, layer_count, @sizeOf(LayerHeader)) catch {
            return error.PolicyTruncated;
        };
        if (least_layer_bytes > reader.left()) {
            return error.PolicyTruncated;
        }
        const widths: []u32 = try gpa.alloc(u32, layer_count + 1);
        errdefer gpa.free(widths);
        widths[0] = header.observation_size;
        const layers: []PolicyLayer = try gpa.alloc(PolicyLayer, layer_count);
        var layers_read: usize = 0;
        errdefer {
            for (layers[0..layers_read]) |layer| {
                gpa.free(layer.weights_and_biases);
            }
            gpa.free(layers);
        }
        for (layers, 0..) |*layer, layer_index| {
            const read: LayerRead = try readLayer(gpa, &reader, widths[layer_index]);
            layer.* = read.layer;
            widths[layer_index + 1] = read.output_count;
            layers_read += 1;
        }
        var normalization: ?zrl.ObsNormalizer = null;
        errdefer {
            if (normalization) |normalizer| {
                gpa.free(normalizer.mean);
                gpa.free(normalizer.m2);
            }
        }
        if (flags.normalizes_observations) {
            const observation_size: usize = header.observation_size;
            const statistics_bytes: usize = mulChecked(usize, observation_size, 2 * @sizeOf(f64)) catch {
                return error.PolicyTruncated;
            };
            if (statistics_bytes > reader.left()) {
                return error.PolicyTruncated;
            }
            // Once both arrays exist they are the normaliser's, and the cleanup above frees them; until then, this one.
            const mean: []f64 = try gpa.alloc(f64, observation_size);
            errdefer if (normalization == null) gpa.free(mean);
            const m2: []f64 = try gpa.alloc(f64, observation_size);
            normalization = .{
                .mean = mean,
                .m2 = m2,
                .count = header.observations_counted,
                .clip = header.observation_clip,
                .epsilon = header.observation_epsilon,
            };
            @memcpy(sliceAsBytes(mean), try reader.take(observation_size * @sizeOf(f64)));
            @memcpy(sliceAsBytes(m2), try reader.take(observation_size * @sizeOf(f64)));
        }
        if (normalization) |normalizer| {
            if (!normalizerIsUsable(normalizer)) {
                return error.PolicyNormalizationInvalid;
            }
        }
        const observation: PolicyObservation = switch (observation_kind) {
            .drecon => .drecon,
            .supertrack_features => .{ .supertrack_features = .{
                .normalizer = try readFeatureNormalizer(gpa, &reader, feature_count),
                .root_target = observation_header.root_target == 1,
            } },
        };
        errdefer {
            switch (observation) {
                .drecon => {},
                .supertrack_features => |supertrack_observation| {
                    gpa.free(supertrack_observation.normalizer.mean);
                    gpa.free(supertrack_observation.normalizer.spread);
                },
            }
        }
        // The block reading the applied action, last, when the policy has one: a weight for each of the first
        // layer's outputs and each number of the action (`applyPolicyLayer` reads it so) - its count checked, and its
        // bytes against what is left, before it is allocated.
        const action_size: usize = widths[layer_count];
        const block_count: usize = observation_header.applied_block_count;
        if (block_count != 0) {
            const readable_count: usize = mulChecked(usize, widths[1], action_size) catch {
                return error.PolicyAppliedBlockInvalid;
            };
            if (block_count != readable_count) {
                return error.PolicyAppliedBlockInvalid;
            }
            const block_bytes: usize = mulChecked(usize, block_count, @sizeOf(f32)) catch {
                return error.PolicyTruncated;
            };
            if (block_bytes > reader.left()) {
                return error.PolicyTruncated;
            }
        }
        const applied_block: ?[]f32 = if (block_count == 0) null else try gpa.alloc(f32, block_count);
        errdefer if (applied_block) |block| gpa.free(block);
        if (applied_block) |block| {
            @memcpy(sliceAsBytes(block), try reader.take(block_count * @sizeOf(f32)));
        }
        // The flow, last, when the file holds one - only on SuperTrack's observation as it is.
        var flow: ?PolicyFlow = null;
        errdefer if (flow) |*read_flow| read_flow.deinit(gpa);
        if (flags.holds_flow) {
            const condition_fits: bool = observation_kind == .supertrack_features and !flags.normalizes_observations;
            if (!condition_fits) {
                return error.PolicyFlowInvalid;
            }
            flow = try readFlow(gpa, &reader, header.observation_size, action_size);
        }
        if (reader.left() != 0) {
            return error.PolicyHasTrailingBytes;
        }
        if (stiffnessProblem(header.stiffness_count, header.stiffness_filter_beta, action_size)) |problem| {
            return problem;
        }
        const policy: GenoPolicy = .{
            .widths = widths,
            .layers = layers,
            .normalization = normalization,
            .action_limit = header.action_limit,
            .action_scale = header.action_scale,
            .filter_beta = header.filter_beta,
            .observation = observation,
            .decimation = observation_header.decimation,
            .applied_block = applied_block,
            .stiffness_count = header.stiffness_count,
            .stiffness_filter_beta = header.stiffness_filter_beta,
            .flow = flow,
        };
        return policy;
    }

    /// A layer as `readLayer` read it, and how many outputs it has: the next layer's input.
    const LayerRead = struct {
        layer: PolicyLayer,
        output_count: u32,
    };

    /// The next layer of a file, reading `input_count` values (`appendLayer` wrote it): its header checked - its
    /// activation known, its norm settings ones it can have - and its parameters' bytes counted against what is left
    /// before any is allocated. Memory: its parameters allocated with `gpa`, the caller's.
    fn readLayer(gpa: Allocator, reader: *Reader, input_count: u32) ReadError!LayerRead {
        const layer_header: LayerHeader = bytesToValue(LayerHeader, try reader.take(@sizeOf(LayerHeader)));
        const activation: PolicyActivation = fromInt(PolicyActivation, layer_header.activation) orelse {
            return error.PolicyActivationUnknown;
        };
        const norm_problem: ?ReadError = normProblem(
            activation,
            layer_header.output_count,
            layer_header.simnorm_group,
            layer_header.norm_epsilon,
        );
        if (norm_problem) |problem| {
            return problem;
        }
        const output_count: u32 = layer_header.output_count;
        const parameter_count: usize = layerParameterCount(activation, input_count, output_count) orelse {
            return error.PolicyTruncated;
        };
        const parameter_bytes: usize = mulChecked(usize, parameter_count, @sizeOf(f32)) catch {
            return error.PolicyTruncated;
        };
        if (parameter_bytes > reader.left()) {
            return error.PolicyTruncated;
        }
        const weights_and_biases: []f32 = try gpa.alloc(f32, parameter_count);
        @memcpy(sliceAsBytes(weights_and_biases), try reader.take(parameter_bytes));
        const read: LayerRead = .{
            .layer = .{
                .activation = activation,
                .weights_and_biases = weights_and_biases,
                .norm_epsilon = layer_header.norm_epsilon,
                .simnorm_group = layer_header.simnorm_group,
            },
            .output_count = output_count,
        };
        return read;
    }

    /// The flow's section (`FlowHeader`), for a policy observing `observation_size` numbers and acting with
    /// `action_size`: its settings checked - layers, steps, a frequency count whose powers fit, coefficients - its
    /// input the observation, the point and the time features, its last layer giving the coefficients, and every count
    /// checked against the bytes left before anything is allocated. Memory: the flow's arrays allocated with `gpa`,
    /// the caller's.
    fn readFlow(
        gpa: Allocator,
        reader: *Reader,
        observation_size: usize,
        action_size: usize,
    ) ReadError!PolicyFlow {
        const flow_header: FlowHeader = bytesToValue(FlowHeader, try reader.take(@sizeOf(FlowHeader)));
        const settings_fit: bool = flow_header.layer_count > 0 and flow_header.euler_steps > 0 and
            flow_header.time_frequencies <= most_time_frequencies and flow_header.coefficient_count > 0;
        if (!settings_fit) {
            return error.PolicyFlowInvalid;
        }
        const layer_count: usize = flow_header.layer_count;
        const least_layer_bytes: usize = mulChecked(usize, layer_count, @sizeOf(LayerHeader)) catch {
            return error.PolicyTruncated;
        };
        if (least_layer_bytes > reader.left()) {
            return error.PolicyTruncated;
        }
        const coefficient_count: usize = flow_header.coefficient_count;
        const time_feature_count: usize = 2 * @as(usize, flow_header.time_frequencies);
        const input_width: usize = observation_size + coefficient_count + time_feature_count;
        const input_width_fits: bool = input_width <= maxInt(u32);
        if (!input_width_fits) {
            return error.PolicyFlowInvalid;
        }
        const widths: []u32 = try gpa.alloc(u32, layer_count + 1);
        errdefer gpa.free(widths);
        widths[0] = @intCast(input_width);
        const layers: []PolicyLayer = try gpa.alloc(PolicyLayer, layer_count);
        var layers_read: usize = 0;
        errdefer {
            for (layers[0..layers_read]) |layer| {
                gpa.free(layer.weights_and_biases);
            }
            gpa.free(layers);
        }
        for (layers, 0..) |*layer, layer_index| {
            const read: LayerRead = try readLayer(gpa, reader, widths[layer_index]);
            layer.* = read.layer;
            widths[layer_index + 1] = read.output_count;
            layers_read += 1;
        }
        if (widths[layer_count] != coefficient_count) {
            return error.PolicyFlowInvalid;
        }
        const synergy_count: usize = mulChecked(usize, coefficient_count, action_size) catch {
            return error.PolicyTruncated;
        };
        const synergy_bytes: usize = mulChecked(usize, synergy_count, @sizeOf(f32)) catch {
            return error.PolicyTruncated;
        };
        if (synergy_bytes > reader.left()) {
            return error.PolicyTruncated;
        }
        const synergies: []f32 = try gpa.alloc(f32, synergy_count);
        @memcpy(sliceAsBytes(synergies), try reader.take(synergy_bytes));
        const flow: PolicyFlow = .{
            .widths = widths,
            .layers = layers,
            .euler_steps = flow_header.euler_steps,
            .time_frequencies = flow_header.time_frequencies,
            .synergies = synergies,
        };
        return flow;
    }

    /// Why a file's stiffnesses cannot be (`GenoPolicy.stiffness_count`, `stiffness_filter_beta`), or null: the
    /// limbs' stiffnesses follow the joints' numbers, so there are fewer of them than actions; and their filter's
    /// share is above 0 and at most 1, as any filter's - a share of 0 would never let a stiffness move, and a number
    /// that is not finite is no share.
    fn stiffnessProblem(
        stiffness_count: u32,
        stiffness_filter_beta: f32,
        action_size: usize,
    ) ?ReadError {
        if (stiffness_count >= action_size) {
            return error.PolicyStiffnessInvalid;
        }
        const is_share: bool = stiffness_filter_beta > 0 and stiffness_filter_beta <= 1;
        if (!is_share) {
            return error.PolicyStiffnessInvalid;
        }
        return null;
    }

    /// SuperTrack's per-feature means and spreads, `feature_count` of each (f32), read from the file and checked: a
    /// mean must be finite, a spread positive and finite - each feature is divided by its spread. Memory: both arrays
    /// with `gpa`, the caller's; on an error, nothing is left allocated.
    fn readFeatureNormalizer(
        gpa: Allocator,
        reader: *Reader,
        feature_count: usize,
    ) ReadError!latent.Normalizer {
        const statistics_bytes: usize = mulChecked(usize, feature_count, 2 * @sizeOf(f32)) catch {
            return error.PolicyTruncated;
        };
        if (statistics_bytes > reader.left()) {
            return error.PolicyTruncated;
        }
        const means: []f32 = try gpa.alloc(f32, feature_count);
        errdefer gpa.free(means);
        const spreads: []f32 = try gpa.alloc(f32, feature_count);
        errdefer gpa.free(spreads);
        @memcpy(sliceAsBytes(means), try reader.take(feature_count * @sizeOf(f32)));
        @memcpy(sliceAsBytes(spreads), try reader.take(feature_count * @sizeOf(f32)));
        for (means, spreads) |mean, spread| {
            const feature_usable: bool = isFinite(mean) and isFinite(spread) and spread > 0;
            if (!feature_usable) {
                return error.PolicyFeaturesInvalid;
            }
        }
        const feature_normalizer: latent.Normalizer = .{ .mean = means, .spread = spreads };
        return feature_normalizer;
    }

    /// Whether a normaliser read from a file can normalise: a positive, finite clip and epsilon (the epsilon keeps
    /// every deviation above zero), a finite count, and finite statistics, no sum of squared deviations below zero.
    fn normalizerIsUsable(normalizer: zrl.ObsNormalizer) bool {
        const clip_usable: bool = normalizer.clip > 0 and isFinite(normalizer.clip);
        const epsilon_usable: bool = normalizer.epsilon > 0 and isFinite(normalizer.epsilon);
        if (!clip_usable or !epsilon_usable or !isFinite(normalizer.count)) {
            return false;
        }
        for (normalizer.mean, normalizer.m2) |mean, m2| {
            const statistics_usable: bool = isFinite(mean) and isFinite(m2) and m2 >= 0;
            if (!statistics_usable) {
                return false;
            }
        }
        return true;
    }

    /// A layer's parameter count from a file's untrusted shape, W and b (`PolicyLayer.parameterCount`) - null when it
    /// overflows a `usize`: a damaged file, or a 32-bit machine such as the web's.
    fn layerParameterCount(
        activation: PolicyActivation,
        input_count: u32,
        output_count: u32,
    ) ?usize {
        const matrix: usize = mulChecked(usize, input_count, output_count) catch {
            return null;
        };
        const with_biases: usize = addChecked(usize, matrix, output_count) catch {
            return null;
        };
        if (!activation.isNormed()) {
            return with_biases;
        }
        // The norm's gain and bias: two more values per output. The output count is a u32, so twice it fits in a
        // usize of 64 bits; the sum is checked.
        const norm_values: usize = mulChecked(usize, 2, output_count) catch {
            return null;
        };
        return addChecked(usize, with_biases, norm_values) catch null;
    }

    /// Why a layer's norm settings cannot be (`ReadError.PolicyNormInvalid`), or null: a normed layer needs an epsilon
    /// that is positive and finite, a SimNorm layer a group of two or more that divides its outputs into whole groups;
    /// a layer that is not normed has neither (both zero), and a Mish layer no group.
    fn normProblem(
        activation: PolicyActivation,
        output_count: u32,
        simnorm_group: u32,
        norm_epsilon: f32,
    ) ?ReadError {
        const is_epsilon_usable: bool = norm_epsilon > 0 and isFinite(norm_epsilon);
        const is_group_usable: bool = simnorm_group >= 2 and output_count % simnorm_group == 0;
        const settings_fit: bool = switch (activation) {
            .none, .tanh => simnorm_group == 0 and norm_epsilon == 0,
            .layer_norm_mish, .layer_norm_silu => is_epsilon_usable and simnorm_group == 0,
            .layer_norm_simnorm => is_epsilon_usable and is_group_usable,
        };
        return if (settings_fit) null else error.PolicyNormInvalid;
    }

    /// A policy file's bytes read in order; too few left is a truncated file.
    const Reader = struct {
        bytes: []const u8,
        at: usize = 0,

        /// The bytes not read yet.
        fn left(reader: *const Reader) usize {
            return reader.bytes.len - reader.at;
        }

        fn take(reader: *Reader, count: usize) error{PolicyTruncated}![]const u8 {
            if (reader.left() < count) {
                return error.PolicyTruncated;
            }
            const taken: []const u8 = reader.bytes[reader.at..][0..count];
            reader.at += count;
            return taken;
        }
    };
};

// ---- Showing and judging a policy ----
//
// A show runs a policy on characters of its own and lets a viewer draw them, one physics step at a time. The judge
// (`robot_track.judge`) runs a policy from fixed starts spread over the clip, the same starts every time, to say how
// good it is. Both act through one definition of a decision (`PolicyDecider.decide`), so that a run is judged exactly
// as it is shown.
//
// A decision lasts the policy's `decimation` physics steps (PPO's actor on Geno: k = 2, decisions at 30 Hz over Geno's
// 60 Hz physics; SuperTrack's policy: every step). At the first physics step of each, every character observes - its
// simulated state, the reference around its frame, the action its controller is applying - and the policy gives its
// mean action; through the decision's steps the controller blends that action into the joints' targets at the policy's
// filter.
//
// A show counts the way survival analysis counts:
//
//   * EXPOSURE is the time at risk: one unit per character per physics step watched, whatever the character is doing.
//     A character whose episode ends - the reference lost, the clip run out, the cap reached - starts another at once,
//     and its exposure goes on counting, so episodes of every length add up on one clock.
//   * A FAILURE is an event on that clock: a physics step at which the fleet says a character lost the reference.
//
// Their ratio is a rate, failures per step at risk, and its inverse is the policy's mean time to failure:
// `exposure_steps / failure_count` physics steps, or that many timesteps in seconds. Counting this way needs no choice
// of where episodes begin or how long they should last, and a policy that never fails simply has a time to failure
// longer than the show. The judge counts the same way over its fixed starts (`robot_track.Judgement`).
//
// A failure is counted once, at the step the reference is lost: where episodes do not restart
// (`robot_track.Fleet.Options.restarts_episodes` off, a viewer's choice), the fleet judges the reference lost again at
// every step it stays lost, and a character lying on the floor for a second has failed once, not sixty times.

/// What a policy show is started with (`PolicyShow.start`) beyond the policy itself: the run's task, which a policy
/// file does not carry. The policy brings its own action scale, limit, filter and decision interval.
pub const PolicyShowSettings = struct {
    /// Characters shown side by side, each living its own episodes.
    character_count: usize = 1,
    /// The fleet's random stream: where each episode starts on the clip. The same seed gives the same episodes -
    /// `robot_ppo_track.evaluation_seed` to live what PPO's own evaluation lives.
    seed: u64 = ppo_track.evaluation_seed,
    /// Physics steps after which an episode ends even while the character tracks well: a cut, not a failure. The
    /// dance's twenty seconds.
    max_episode_steps: u32 = 1200,
    /// The task the fleet runs (`robot_track.Task`: the servo, the floor, the reward, the failure rule - Geno's is
    /// `robot_geno.tracking_task`), and DReCon's bodies: the ones the policy watches and the joints it nudges.
    task: robot_track.Task = .{},
    bodies: robot_policy.Bodies = .{},
    /// Where the clips the show's episodes start on end (`robot_track.Fleet.Options.trained_clip_end`): the clips
    /// past it - the lab's slot for a live get-up (`robot_track.slotClipOf`) - are a way's alone. Null: every clip.
    trained_clip_end: ?usize = null,
};

/// How the lab shows a run's policy (`PolicyShow`), whichever learner trained it: Geno's task and DReCon's bodies -
/// every learner's run is on them; one character, on the evaluation's seed. What differs between learners - the
/// observation, the decision interval, the controller - is the policy's own.
pub fn genoShowSettings() PolicyShowSettings {
    const settings: PolicyShowSettings = .{
        .task = tracking_task,
        .bodies = drecon_bodies,
    };
    return settings;
}

/// How a policy decides for a fleet's characters (`decide`), with the scratch a decision needs: the joints the policy
/// nudges - DReCon's choice of bodies for DReCon's observation, every actuated joint for SuperTrack's features - and
/// buffers for the observation the policy names and for the policy's layers. One definition, used by the show and by
/// the judge's actor alike.
pub const PolicyDecider = struct {
    /// The robot's model (the caller's).
    model: *rbt.Model,
    subset: robot_policy.Subset,
    /// For DReCon's observation: the reference now and further ahead. For both: a character's simulated state.
    reference_views: robot_policy.Views,
    simulated_state: robot_track.State,
    /// For SuperTrack's features: the scratch the goal's reference is evaluated in, a decision ahead, and one feature
    /// vector before normalising (`robot_track_resident.FeatureScratch`).
    reference: robot_track.ReferenceScratch,
    raw_features: []f32,
    /// The observation itself, and the policy's two layer buffers.
    observation: []f32,
    scratch: PolicyScratch,

    /// A decider for `policy` on `model`, which must give the policy's observation and action sizes: with DReCon's
    /// `bodies` for DReCon's observation (the bodies are not used for SuperTrack's features, which read every body).
    /// Memory: everything in `arena`, the caller's.
    pub fn init(
        arena: Allocator,
        model: *rbt.Model,
        body_names: []const []const u8,
        bodies: robot_policy.Bodies,
        policy: *const GenoPolicy,
    ) !PolicyDecider {
        const subset: robot_policy.Subset = switch (policy.observation) {
            .drecon => try robot_policy.subsetFor(arena, model, body_names, bodies.watched, bodies.actuated),
            .supertrack_features => try robot_policy.everyActuatedJoint(arena, model),
        };
        // The policy must fit the task: an observation of the size it names, an action per joint the subset nudges -
        // and, for a policy that gives the limbs' stiffnesses, one more per limb of the model.
        const feature_count: usize = robot_track.localSize(model.body_count);
        const observation_size: usize = switch (policy.observation) {
            .drecon => robot_policy.observationSize(subset),
            .supertrack_features => resident.supertrackGoalWidth(feature_count) + feature_count,
        };
        const observation_fits: bool = observation_size == policy.observationSize();
        assertf(observation_fits, @src(), "PolicyDecider: observations of {d}, a policy of {d}", .{
            observation_size,
            policy.observationSize(),
        });
        const stiffness_count: usize = policy.stiffness_count;
        const stiffnesses_fit: bool = stiffness_count == 0 or stiffness_count == model.limb_count;
        assertf(stiffnesses_fit, @src(), "PolicyDecider: {d} limbs, a policy of {d} stiffnesses", .{
            model.limb_count,
            stiffness_count,
        });
        const action_fits: bool = subset.dofs + stiffness_count == policy.actionSize();
        assertf(action_fits, @src(), "PolicyDecider: {d} actuated and {d} stiffnesses, a policy of {d} actions", .{
            subset.dofs,
            stiffness_count,
            policy.actionSize(),
        });
        const reference_views: robot_policy.Views = try .init(arena, model);
        const simulated_state: robot_track.State = try .init(arena, model.body_count);
        const reference: robot_track.ReferenceScratch = try .init(arena, model);
        const raw_features: []f32 = try arena.alloc(f32, feature_count);
        const scratch: PolicyScratch = try .init(arena, policy);
        const decider: PolicyDecider = .{
            .model = model,
            .subset = subset,
            .reference_views = reference_views,
            .simulated_state = simulated_state,
            .reference = reference,
            .raw_features = raw_features,
            .observation = try arena.alloc(f32, observation_size),
            .scratch = scratch,
        };
        return decider;
    }

    /// A decision: each of the first `character_count` characters of `fleet` observes what `policy` names - DReCon's
    /// observation (its simulated state, the reference around its frame, the action `controller` is applying to it) or
    /// SuperTrack's features (the goal, then its state) - and `policy` gives its mean action for what it observed, into
    /// `actions` (a row of the action's size per character).
    pub fn decide(
        decider: *PolicyDecider,
        policy: *const GenoPolicy,
        controller: *const robot_policy.Controller,
        fleet: *robot_track.Fleet,
        character_count: usize,
        actions: []f32,
    ) void {
        const action_size: usize = policy.actionSize();
        for (0..character_count) |character| {
            const character_action: []f32 = actions[character * action_size ..][0..action_size];
            switch (policy.observation) {
                .drecon => decider.observeDrecon(controller, fleet, character),
                .supertrack_features => |observation| {
                    decider.observeFeatures(observation, policy.decimation, fleet, character);
                },
            }
            // The action the controller's filter gave this character at its previous decision: the action applied
            // before this one, which a policy trained to see it reads.
            const applied: []const f32 = controller.appliedAction(character);
            policyMeanAction(policy, decider.observation, applied, decider.scratch, character_action);
        }
    }

    /// DReCon's observation of `character`, into `observation` (`robot_policy.observeFrom`).
    fn observeDrecon(
        decider: *PolicyDecider,
        controller: *const robot_policy.Controller,
        fleet: *robot_track.Fleet,
        character: usize,
    ) void {
        const clip: *const dance.Clip = fleet.clips[fleet.clip_of[character]];
        const action_being_applied: []const f32 = controller.lastAction(character);
        robot_track.stateOf(decider.model, &fleet.data[character], &decider.simulated_state);
        robot_policy.observeFrom(
            decider.model,
            decider.subset,
            fleet,
            clip,
            fleet.frame[character],
            decider.simulated_state,
            &decider.reference_views,
            action_being_applied,
            decider.observation,
        );
    }

    /// SuperTrack's features of `character`, into `observation`: the goal - its features and the root target's slots -
    /// then the state, the order the policy's first layer reads them in, through the learner's own definition
    /// (`robot_track_resident.supertrackFeaturesInto`). The goal is the reference where the decision's physics steps
    /// end: the policy decides every `decimation` of the fleet's steps, each of the fleet's own clock.
    fn observeFeatures(
        decider: *PolicyDecider,
        supertrack_observation: SuperTrackObservation,
        decimation: u32,
        fleet: *robot_track.Fleet,
        character: usize,
    ) void {
        const feature_count: usize = decider.raw_features.len;
        const goal_width: usize = resident.supertrackGoalWidth(feature_count);
        const goal: []f32 = decider.observation[0..goal_width];
        const state: []f32 = decider.observation[goal_width..][0..feature_count];
        const feature_scratch: resident.FeatureScratch = .{
            .simulated = &decider.simulated_state,
            .reference = &decider.reference,
            .raw_features = decider.raw_features,
        };
        // The decision's physics steps: `decimation` of the fleet's steps - a player's fleet takes one physics step a
        // step - each `decide_every` physics steps long.
        const decision_steps: u32 = @max(decimation, 1) * fleet.options.decide_every;
        const rule: resident.FeatureRule = .{
            .normalizer = supertrack_observation.normalizer,
            .root_target = supertrack_observation.root_target,
            .decision_steps = decision_steps,
        };
        resident.supertrackFeaturesInto(fleet, character, rule, feature_scratch, goal, state);
    }
};

/// A policy SHOWN, whichever learner made it (`GenoPolicy`; this section's head): characters on a fleet of their own,
/// each decision the policy's mean action through DReCon's filter, one physics step at a time (`step`), counting
/// exposure and failures. It lives what `robot_ppo_track.Trainer.Show` lives for PPO's actor, step for step, with a
/// policy file in place of the trainer - so the lab watches every learner's run one way.
pub const PolicyShow = struct {
    decider: PolicyDecider,
    /// The characters, each tracking the clip on its own floor.
    fleet: *robot_track.Fleet,
    /// Turns a decision into what reaches the joints: the policy's actions scaled, filtered at its `filter_beta`, held
    /// through the decision's physics steps.
    controller: robot_policy.Controller,
    character_count: usize,
    decimation: u32,
    /// The policy's actions, every character's in a row (`character_count` times the action's size), decided at the
    /// first physics step of each decision.
    actions: []f32,
    /// Physics steps left in the current decision; at zero, the next step decides.
    physics_steps_until_decision: u32 = 0,
    /// What the show has lived (this section's head): a unit of exposure per physics step per character, and every
    /// failure - a physics step at which a character lost the reference it held at the step before.
    exposure_steps: u64 = 0,
    failure_count: u32 = 0,
    /// Each character's reference lost at the last step and still lost: a failure already counted, until the
    /// reference is held again or a new episode begins.
    lost_at_last_step: []bool,

    /// A show of `policy` on `clips` (`PolicyShowSettings`). Memory: everything in `arena`, the caller's, which must
    /// outlive the show; `end` releases what the fleet holds beyond its memory.
    pub fn start(
        arena: Allocator,
        model: *rbt.Model,
        body_names: []const []const u8,
        clips: []const *const dance.Clip,
        policy: *const GenoPolicy,
        settings: PolicyShowSettings,
    ) !PolicyShow {
        const character_count: usize = settings.character_count;
        const decider: PolicyDecider = try .init(arena, model, body_names, settings.bodies, policy);
        const fleet: *robot_track.Fleet = try .init(arena, model, clips, .{
            .envs = character_count,
            .capacity = 16,
            .seed = settings.seed,
            .max_steps = settings.max_episode_steps,
            .action_scale = policy.action_scale,
            .task = settings.task,
            .body_names = body_names,
            .limb_stiffness = policy.givesLimbStiffness(),
            .trained_clip_end = settings.trained_clip_end,
        });
        errdefer fleet.deinit();
        const controller: robot_policy.Controller =
            try .init(arena, model, decider.subset, character_count, policy.controllerOptions());
        const actions: []f32 = try arena.alloc(f32, character_count * policy.actionSize());
        @memset(actions, 0.0);
        const lost_at_last_step: []bool = try arena.alloc(bool, character_count);
        @memset(lost_at_last_step, false);
        const show: PolicyShow = .{
            .decider = decider,
            .fleet = fleet,
            .controller = controller,
            .character_count = character_count,
            .decimation = policy.decimation,
            .actions = actions,
            .lost_at_last_step = lost_at_last_step,
        };
        return show;
    }

    /// Releases what the fleet holds beyond its memory; the arena the show was started in frees the rest.
    pub fn end(show: *PolicyShow) void {
        show.fleet.deinit();
    }

    /// Starts `character`'s episode again, now (`robot_track.Fleet.restart`) - as an ended episode starts, its
    /// controller forgetting the action it was applying - and has the policy decide at the next step: what a viewer's
    /// reset does, the fleet restarting nothing itself (`robot_track.Fleet.Options.restarts_episodes`) or not.
    pub fn restart(show: *PolicyShow, character: usize) void {
        show.fleet.restart(character);
        show.controller.forget(character);
        show.lost_at_last_step[character] = false;
        show.physics_steps_until_decision = 0;
    }

    /// One physics step (this section's head): at the first step of a decision every character observes and the
    /// policy decides; then the filtered actions step the fleet, and the show counts what the step lived.
    pub fn step(show: *PolicyShow, policy: *const GenoPolicy) void {
        const fleet: *robot_track.Fleet = show.fleet;
        const decides_now: bool = show.physics_steps_until_decision == 0;
        if (decides_now) {
            show.decider.decide(policy, &show.controller, fleet, show.character_count, show.actions);
            show.physics_steps_until_decision = @max(show.decimation, 1);
        }
        // One physics step under the filtered actions.
        const filtered_actions: []const f32 = show.controller.apply(show.actions);
        _ = fleet.step(filtered_actions);
        show.physics_steps_until_decision -= 1;
        // What the step lived: a unit of exposure per character, and its failures - each counted at the step the
        // reference is lost, not again while it stays lost. A character whose episode ended starts the next one
        // fresh: its controller forgets the action it was applying, and nothing of the last episode's loss is kept.
        for (0..show.character_count) |character| {
            show.exposure_steps += 1;
            const is_lost: bool = fleet.failures[character];
            const is_new_loss: bool = is_lost and !show.lost_at_last_step[character];
            if (is_new_loss) {
                show.failure_count += 1;
            }
            const episode_ended: bool = fleet.dones[character];
            show.lost_at_last_step[character] = is_lost and !episode_ended;
            if (episode_ended) {
                show.controller.forget(character);
            }
        }
    }
};

/// The judge's actor for a policy (`robot_track.Actor`, `robot_track.judge`): the policy's mean action for every
/// character of the judge's fleet, decided every `decimation` physics steps (the policy's own) and filtered by DReCon's
/// controller - what `PolicyShow` does for a viewer, here for the judge, so that any learner's run is judged as it is
/// shown. The judge steps its fleet every physics step with what this actor gives it; a character it restarts begins
/// fresh, its controller forgetting the action it was applying.
pub const PolicyJudgeActor = struct {
    decider: PolicyDecider,
    controller: robot_policy.Controller,
    policy: *const GenoPolicy,
    character_count: usize,
    decimation: u32,
    /// The policy's actions, a row per character, decided at the first physics step of each decision.
    actions: []f32,
    /// Physics steps left in the current decision; at zero, the next step decides.
    physics_steps_until_decision: u32 = 0,

    /// An actor for `policy` on a judged fleet of `character_count` characters - one per start. Memory: everything in
    /// `arena`, the caller's; the actor must not move once its `actor` has been taken.
    pub fn init(
        arena: Allocator,
        model: *rbt.Model,
        body_names: []const []const u8,
        bodies: robot_policy.Bodies,
        policy: *const GenoPolicy,
        character_count: usize,
    ) !PolicyJudgeActor {
        const decider: PolicyDecider = try .init(arena, model, body_names, bodies, policy);
        const controller: robot_policy.Controller =
            try .init(arena, model, decider.subset, character_count, policy.controllerOptions());
        const actions: []f32 = try arena.alloc(f32, character_count * policy.actionSize());
        @memset(actions, 0.0);
        const judge_actor: PolicyJudgeActor = .{
            .decider = decider,
            .controller = controller,
            .policy = policy,
            .character_count = character_count,
            .decimation = policy.decimation,
            .actions = actions,
        };
        return judge_actor;
    }

    /// The actor as the judge takes it: this one's context, and how it acts.
    pub fn actor(judge_actor: *PolicyJudgeActor) robot_track.Actor {
        return .{ .context = judge_actor, .act = actOnJudgedFleet };
    }

    fn actOnJudgedFleet(
        context: *anyopaque,
        fleet: *robot_track.Fleet,
        fleet_actions: []f32,
    ) void {
        const judge_actor: *PolicyJudgeActor = @ptrCast(@alignCast(context));
        // The FLEET'S characters, never more: a fleet may hold fewer than the actor was built for - the recovery
        // probe keeps only the starts with room for a whole push and watch before the clip ends - and acting on the
        // actor's count would read past the fleet's.
        const character_count: usize = fleet.options.envs;
        const fits: bool = character_count <= judge_actor.character_count;
        assertf(fits, @src(), "a judged fleet of {d} characters, an actor for {d}", .{
            character_count,
            judge_actor.character_count,
        });
        // And the fleet's action is the policy's whole action - its joints' numbers, then its limbs' stiffnesses
        // where it gives them: a narrower fleet would be handed each character's numbers at another's place.
        const full_width: usize = judge_actor.controller.fullWidth();
        const same_action: bool = fleet.action_width == full_width;
        assertf(same_action, @src(), "a judged fleet of actions {d} wide, the policy's are {d}", .{
            fleet.action_width,
            full_width,
        });
        // A character whose episode ended at the last step starts fresh.
        for (0..character_count) |character| {
            if (fleet.dones[character]) {
                judge_actor.controller.forget(character);
            }
        }
        const decides_now: bool = judge_actor.physics_steps_until_decision == 0;
        if (decides_now) {
            const policy: *const GenoPolicy = judge_actor.policy;
            judge_actor.decider.decide(policy, &judge_actor.controller, fleet, character_count, judge_actor.actions);
            judge_actor.physics_steps_until_decision = @max(judge_actor.decimation, 1);
        }
        const filtered_actions: []const f32 = judge_actor.controller.apply(judge_actor.actions);
        @memcpy(fleet_actions, filtered_actions[0..fleet_actions.len]);
        judge_actor.physics_steps_until_decision -= 1;
    }
};

/// What a policy is judged on (`judgePolicy`) beyond the policy itself: the starts (frames of the clip - the judge's
/// usual ones are `robot_track.evenStarts`), the task and DReCon's bodies. The decision interval is the policy's.
pub const PolicyJudgeSettings = struct {
    starts: []const usize,
    task: robot_track.Task = .{},
    bodies: robot_policy.Bodies = .{},
};

/// `policy` judged on `clip` (`robot_track.judge`: the same fixed starts every time, every start's first episode
/// counted to its end, nothing random) - or, with no policy, the servo alone on the same starts. Memory: the actor in
/// `arena`, the caller's; the judge's own fleet with `gpa`, freed before it returns.
pub fn judgePolicy(
    gpa: Allocator,
    arena: Allocator,
    model: *rbt.Model,
    body_names: []const []const u8,
    clip: *const dance.Clip,
    policy: ?*const GenoPolicy,
    settings: PolicyJudgeSettings,
) !robot_track.Judgement {
    const servo_scale: f32 = 0.0;
    const action_scale: f32 = if (policy) |judged| judged.action_scale else servo_scale;
    // A policy that gives the limbs' stiffnesses is judged on a fleet whose limbs take them.
    const limb_stiffness: bool = if (policy) |judged| judged.givesLimbStiffness() else false;
    const fleet_options: robot_track.Fleet.Options = .{
        .action_scale = action_scale,
        .task = settings.task,
        .body_names = body_names,
        .limb_stiffness = limb_stiffness,
    };
    const judged_policy: *const GenoPolicy = policy orelse {
        return robot_track.judge(gpa, model, clip, fleet_options, settings.starts, null);
    };
    const character_count: usize = settings.starts.len;
    var judge_actor: PolicyJudgeActor = try .init(
        arena,
        model,
        body_names,
        settings.bodies,
        judged_policy,
        character_count,
    );
    return robot_track.judge(gpa, model, clip, fleet_options, settings.starts, judge_actor.actor());
}

/// `policy` put through the recovery probe on `clip` (`robot_track.probeRecovery`: the judge's starts, each pushed once
/// at every speed in each of the four directions against its heading) - or, with no policy, the servo alone - the
/// probe's bands into `bands` (`robot_track.RecoveryProbe.bandCount`). Memory as `judgePolicy`'s: the actor in
/// `arena`, the probe's fleets with `gpa`, freed before it returns.
pub fn probePolicy(
    gpa: Allocator,
    arena: Allocator,
    model: *rbt.Model,
    body_names: []const []const u8,
    clip: *const dance.Clip,
    policy: ?*const GenoPolicy,
    settings: PolicyJudgeSettings,
    probe: robot_track.RecoveryProbe,
    bands: []robot_track.RecoveryBand,
) !void {
    const servo_scale: f32 = 0.0;
    const action_scale: f32 = if (policy) |judged| judged.action_scale else servo_scale;
    // A policy that gives the limbs' stiffnesses is judged on a fleet whose limbs take them.
    const limb_stiffness: bool = if (policy) |judged| judged.givesLimbStiffness() else false;
    const fleet_options: robot_track.Fleet.Options = .{
        .action_scale = action_scale,
        .task = settings.task,
        .body_names = body_names,
        .limb_stiffness = limb_stiffness,
    };
    const judged_policy: *const GenoPolicy = policy orelse {
        return robot_track.probeRecovery(gpa, model, clip, fleet_options, settings.starts, null, probe, bands);
    };
    // An actor for the probe's characters: four a start, one a direction.
    const character_count: usize = robot_track.RecoveryProbe.charactersFor(settings.starts.len);
    var judge_actor: PolicyJudgeActor = try .init(
        arena,
        model,
        body_names,
        settings.bodies,
        judged_policy,
        character_count,
    );
    const actor: robot_track.Actor = judge_actor.actor();
    return robot_track.probeRecovery(gpa, model, clip, fleet_options, settings.starts, actor, probe, bands);
}

/// THE RETURNS' PROBE of `policy` - or of the servo alone, with none (`robot_track.probeReturns`) - on the judge's task
/// and bodies (`settings`): every clip of `clips` in the probe's fleet, `clips[judged_clip]` judged from the settings'
/// starts, the fallen starts lying as `clips[lying_clip]` lies. The lines are appended to `lines` (`gpa`). Memory: the
/// actor in `arena`; the probe's fleet with `gpa`, freed before it returns.
pub fn probePolicyReturns(
    gpa: Allocator,
    arena: Allocator,
    model: *rbt.Model,
    body_names: []const []const u8,
    clips: []const *const dance.Clip,
    judged_clip: usize,
    lying_clip: ?usize,
    policy: ?*const GenoPolicy,
    settings: PolicyJudgeSettings,
    probe: robot_track.ReturnProbe,
    lines: *ArrayList(robot_track.ReturnLine),
) !void {
    const servo_scale: f32 = 0.0;
    const action_scale: f32 = if (policy) |judged| judged.action_scale else servo_scale;
    // A policy that gives the limbs' stiffnesses is probed on a fleet whose limbs take them.
    const limb_stiffness: bool = if (policy) |judged| judged.givesLimbStiffness() else false;
    const fleet_options: robot_track.Fleet.Options = .{
        .action_scale = action_scale,
        .task = settings.task,
        .body_names = body_names,
        .limb_stiffness = limb_stiffness,
    };
    const starts: []const usize = settings.starts;
    const judged_policy: *const GenoPolicy = policy orelse {
        return robot_track.probeReturns(
            gpa,
            model,
            clips,
            judged_clip,
            lying_clip,
            fleet_options,
            starts,
            null,
            probe,
            lines,
        );
    };
    // An actor for the probe's characters: every variant of every start.
    const character_count: usize = probe.charactersFor(starts.len, lying_clip != null);
    var judge_actor: PolicyJudgeActor = try .init(
        arena,
        model,
        body_names,
        settings.bodies,
        judged_policy,
        character_count,
    );
    const actor: robot_track.Actor = judge_actor.actor();
    return robot_track.probeReturns(
        gpa,
        model,
        clips,
        judged_clip,
        lying_clip,
        fleet_options,
        starts,
        actor,
        probe,
        lines,
    );
}

/// A small policy made by hand for the file's tests: 3 inputs normalised, 4 tanh, 2 out. Its normaliser has counted 10
/// observations, whose deviations are 2, 0.5 and 1.5 (sums of squared deviations 40, 2.5 and 22.5).
fn handMadePolicy(gpa: Allocator) !GenoPolicy {
    const widths: []u32 = try gpa.dupe(u32, &.{ 3, 4, 2 });
    const layers: []PolicyLayer = try gpa.alloc(PolicyLayer, 2);
    const first_weights: []f32 = try gpa.alloc(f32, 3 * 4 + 4);
    for (first_weights, 0..) |*weight, index| {
        weight.* = 0.1 * float(index) - 0.7;
    }
    const second_weights: []f32 = try gpa.alloc(f32, 4 * 2 + 2);
    for (second_weights, 0..) |*weight, index| {
        weight.* = 0.25 - 0.05 * float(index);
    }
    layers[0] = .{ .activation = .tanh, .weights_and_biases = first_weights };
    layers[1] = .{ .activation = .none, .weights_and_biases = second_weights };
    const means: []f64 = try gpa.dupe(f64, &.{ 0.5, -1.0, 2.0 });
    const squared_deviation_sums: []f64 = try gpa.dupe(f64, &.{ 40.0, 2.5, 22.5 });
    const normalization: zrl.ObsNormalizer = .{ .mean = means, .m2 = squared_deviation_sums, .count = 10, .clip = 5 };
    const policy: GenoPolicy = .{
        .widths = widths,
        .layers = layers,
        .normalization = normalization,
        .action_limit = 1.0,
        .action_scale = 0.3,
        .filter_beta = 0.2,
        .observation = .drecon,
        .decimation = 2,
    };
    return policy;
}

test "policyOfTdmpc: the file acts as the agent's policy means to act - to rounding; one weight changed moves it" {
    // A small EfficientTDMPC agent - 12 inputs, 5 actions, latent and hidden widths 16 - whose policy head is scaled
    // up so that its means spread across (-1, 1) instead of sitting near 0. The agent's own mean action, through its
    // graph - the encoder, the policy network, tanh of the head's first half - against the file's, written and read
    // back. Only the order of summation inside each layer's linear part differs, so they agree to rounding.
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    const learner: TdmpcLearner = .{ .latent_width = 16, .hidden_width = 16, .decimation = 3, .beta = 0.25 };
    const observation_width: usize = 12;
    const action_width: usize = 5;
    var networks: TdmpcAgent.Networks = try .init(
        arena,
        zn.Rng.init(7),
        observation_width,
        action_width,
        learner.agentConfig(),
    );
    for (networks.policy.last.plain.weight.data) |*weight| {
        weight.* *= 40;
    }
    const observation = [_]f32{ 0.5, -1.0, 2.0, 0.1, -0.3, 0.9, 1.4, -2.2, 0.0, 0.7, -0.6, 3.0 };
    // The agent's mean, through its graph.
    var graph: zn.Graph(f32) = .init(arena);
    const input_shape = [_]usize{ 1, observation_width };
    const input: zn.Tensor(f32) = try .fromSlice(try arena.dupe(f32, &observation), &input_shape);
    const input_value: zn.Var = try graph.constant(input);
    const encoded: zn.Mlp(f32).Attached = try networks.encoder.attach(&graph, input_value, arena);
    const head: zn.Mlp(f32).Attached = try networks.policy.attach(&graph, encoded.out, arena);
    const head_values: []const f32 = graph.valueOf(head.out).data;
    var agent_mean: [action_width]f32 = undefined;
    for (&agent_mean, head_values[0..action_width]) |*mean, centre| {
        mean.* = tanh(centre);
    }
    // The file's, written and read back.
    var policy: GenoPolicy = try policyOfTdmpc(testing_allocator, &networks, learner);
    defer policy.deinit(testing_allocator);
    const bytes: []u8 = try PolicyFile.encode(testing_allocator, &policy);
    defer testing_allocator.free(bytes);
    var read_back: GenoPolicy = try PolicyFile.decode(testing_allocator, bytes);
    defer read_back.deinit(testing_allocator);
    try expectEqualSlices(u32, &.{ 12, 256, 16, 16, 16, 5 }, read_back.widths);
    try expectEqual(@as(u32, 3), read_back.decimation);
    try expectEqual(@as(f32, 0.25), read_back.filter_beta);
    try expect(read_back.normalization == null);
    const scratch: PolicyScratch = try .init(arena, &read_back);
    var file_mean: [action_width]f32 = undefined;
    policyMeanAction(&read_back, &observation, &.{}, scratch, &file_mean);
    var spread_seen: f32 = 0;
    for (agent_mean, file_mean) |expected, played| {
        try expectApproxEqAbs(expected, played, 1e-5);
        spread_seen = @max(spread_seen, @abs(expected));
    }
    // The means really spread: a test of numbers near zero would pass for many wrong files.
    try expect(spread_seen > 0.3);
    // CONTROL: one weight of the encoder's first layer changed in the file moves the action.
    read_back.layers[0].weights_and_biases[3] += 0.5;
    var moved_mean: [action_width]f32 = undefined;
    policyMeanAction(&read_back, &observation, &.{}, scratch, &moved_mean);
    try expect(!eql(f32, &file_mean, &moved_mean));
}

test "PolicyLayer: a normed layer computes what zimrnum's NormedDense computes - its norm and activation exactly" {
    // Two layers as EfficientTDMPC builds them: 6 inputs to 16 outputs through Mish, and through SimNorm in groups of
    // 8. Their gains and norm biases are set away from 1 and 0, so a layer that skipped them would show. On the SAME
    // pre-activations the player's norm and activation equal the graph's to the bit - they are the same functions;
    // the whole layer agrees to rounding, since only the linear part's order of summation differs.
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    const input_values = [_]f32{ 0.3, -1.2, 0.8, 2.0, -0.4, 0.05 };
    const activations = [_]zn.Activation{ .mish, .{ .sim_norm = 8 } };
    const player_activations = [_]PolicyActivation{ .layer_norm_mish, .layer_norm_simnorm };
    for (activations, player_activations, 0..) |activation, player_activation, layer_seed| {
        const normed: zn.NormedDense(f32) = try .init(
            arena,
            zn.Rng.init(@intCast(31 + layer_seed)),
            input_values.len,
            16,
            .xavier,
            activation,
            0,
        );
        for (normed.norm.gain.data, normed.norm.bias.data, 0..) |*gain, *norm_bias, feature| {
            gain.* = 0.5 + 0.1 * float(feature);
            norm_bias.* = 0.2 - 0.03 * float(feature);
        }
        var graph: zn.Graph(f32) = .init(arena);
        const input: zn.Tensor(f32) = try .fromSlice(try arena.dupe(f32, &input_values), &.{ 1, input_values.len });
        const input_value: zn.Var = try graph.constant(input);
        const through_graph: zn.NormedDense(f32).Attached = try normed.attach(&graph, input_value);
        const linear: zn.Dense(f32).Attached = try normed.dense.attach(&graph, input_value);
        const graph_output: []const f32 = graph.valueOf(through_graph.out).data;
        const graph_linear: []const f32 = graph.valueOf(linear.out).data;
        const layer: PolicyLayer = try normedPolicyLayer(arena, normed);
        try expectEqual(player_activation, layer.activation);
        const parameter_count: usize = PolicyLayer.parameterCount(player_activation, input_values.len, 16);
        try expectEqual(parameter_count, layer.weights_and_biases.len);
        // The norm and the activation, on the graph's own pre-activations: bit for bit.
        const normed_here: []f32 = try arena.dupe(f32, graph_linear);
        applyNorm(layer, input_values.len, normed_here);
        try expectEqualSlices(f32, graph_output, normed_here);
        // The whole layer, from the input: to rounding.
        const whole_layer: []f32 = try arena.alloc(f32, 16);
        applyPolicyLayer(layer, &input_values, null, whole_layer);
        for (graph_output, whole_layer) |expected, played| {
            try expectApproxEqAbs(expected, played, 1e-5);
        }
        // CONTROL: another epsilon, or SimNorm in other groups, gives other numbers - the settings are used.
        var other_layer: PolicyLayer = layer;
        switch (player_activation) {
            .layer_norm_mish => other_layer.norm_epsilon = 0.5,
            else => other_layer.simnorm_group = 4,
        }
        const otherwise: []f32 = try arena.dupe(f32, graph_linear);
        applyNorm(other_layer, input_values.len, otherwise);
        try expect(!eql(f32, graph_output, otherwise));
    }
}

test "GenoPolicy: its file reads back as itself and acts the same; a file that is no policy is refused by name" {
    const gpa: Allocator = testing_allocator;
    var policy: GenoPolicy = try handMadePolicy(gpa);
    defer policy.deinit(gpa);
    const bytes: []u8 = try PolicyFile.encode(gpa, &policy);
    defer gpa.free(bytes);
    var read_back: GenoPolicy = try PolicyFile.decode(gpa, bytes);
    defer read_back.deinit(gpa);
    try expectEqualSlices(u32, policy.widths, read_back.widths);
    for (policy.layers, read_back.layers) |written, read| {
        try expectEqual(written.activation, read.activation);
        try expectEqualSlices(f32, written.weights_and_biases, read.weights_and_biases);
    }
    const written_normalizer: zrl.ObsNormalizer = policy.normalization.?;
    const read_normalizer: zrl.ObsNormalizer = read_back.normalization.?;
    try expectEqualSlices(f64, written_normalizer.mean, read_normalizer.mean);
    try expectEqualSlices(f64, written_normalizer.m2, read_normalizer.m2);
    try expectEqual(written_normalizer.count, read_normalizer.count);
    try expectEqual(written_normalizer.clip, read_normalizer.clip);
    try expectEqual(written_normalizer.epsilon, read_normalizer.epsilon);
    try expectEqual(policy.filter_beta, read_back.filter_beta);
    try expect(read_back.observation == .drecon);
    try expectEqual(policy.decimation, read_back.decimation);
    // The same action, bit for bit, from the policy and from its file.
    var ping: [4]f32 = undefined;
    var pong: [4]f32 = undefined;
    const scratch: PolicyScratch = .{ .ping = &ping, .pong = &pong };
    const observation = [3]f32{ 1.25, -0.5, 9.0 };
    var action: [2]f32 = undefined;
    var action_read_back: [2]f32 = undefined;
    policyMeanAction(&policy, &observation, &.{}, scratch, &action);
    policyMeanAction(&read_back, &observation, &.{}, scratch, &action_read_back);
    try expectEqualSlices(f32, &action, &action_read_back);
    // Not a policy; cut short; and a file of the first version.
    var not_a_policy: [64]u8 = @splat(0);
    try expectError(error.NotAPolicyFile, PolicyFile.decode(gpa, &not_a_policy));
    try expectError(error.PolicyTruncated, PolicyFile.decode(gpa, bytes[0 .. bytes.len - 1]));
    const first_version: []u8 = try gpa.dupe(u8, bytes);
    defer gpa.free(first_version);
    const version_at: usize = @offsetOf(PolicyFile.Header, "version");
    writeInt(u32, first_version[version_at..][0..4], 1, .little);
    try expectError(error.PolicyVersionUnknown, PolicyFile.decode(gpa, first_version));
}

/// A small SuperTrack policy made by hand for the file's tests: 2 features, so 13 inputs (the goal's 2 features and
/// the root target's 9 slots, then the state's 2), 3 tanh, 2 out, deciding at every physics step with no limit on its
/// action - as SuperTrack's policy acts. Its feature statistics: means 0.5 and -1, spreads 2 and 0.25; its root target
/// on.
fn handMadeSuperTrackPolicy(gpa: Allocator) !GenoPolicy {
    const input_count: u32 = 2 * 2 + rbt.root_target_size;
    const widths: []u32 = try gpa.dupe(u32, &.{ input_count, 3, 2 });
    const layers: []PolicyLayer = try gpa.alloc(PolicyLayer, 2);
    const first_weights: []f32 = try gpa.alloc(f32, PolicyLayer.parameterCount(.tanh, input_count, 3));
    for (first_weights, 0..) |*weight, index| {
        weight.* = 0.3 - 0.04 * float(index);
    }
    const second_weights: []f32 = try gpa.alloc(f32, PolicyLayer.parameterCount(.none, 3, 2));
    for (second_weights, 0..) |*weight, index| {
        weight.* = 0.1 * float(index) - 0.4;
    }
    layers[0] = .{ .activation = .tanh, .weights_and_biases = first_weights };
    layers[1] = .{ .activation = .none, .weights_and_biases = second_weights };
    const feature_means: []f32 = try gpa.dupe(f32, &.{ 0.5, -1.0 });
    const feature_spreads: []f32 = try gpa.dupe(f32, &.{ 2.0, 0.25 });
    const policy: GenoPolicy = .{
        .widths = widths,
        .layers = layers,
        .normalization = null,
        .action_limit = inf(f32),
        .action_scale = supertrack_action_scale,
        .filter_beta = 1.0,
        .observation = .{ .supertrack_features = .{
            .normalizer = .{ .mean = feature_means, .spread = feature_spreads },
            .root_target = true,
        } },
        .decimation = 1,
    };
    return policy;
}

/// `handMadeSuperTrackPolicy` with a flow correcting it, made by hand for the file's tests: 2 coefficients, one time
/// frequency - an input of 13 + 2 + 2 - a layer-normed SiLU layer of 4 with weights by a formula of their index, then a
/// last layer of zero weights and biases (0.5, -1): a constant velocity, whatever the hidden layer says. Four Euler
/// steps of a quarter from zero land the point at (0.5, -1) exactly, and the synergies (1, 2) and (-1, 0) add
/// 0.5 (1, 2) - (-1, 0) = (1.5, 1) to the policy's action.
fn handMadeFlowPolicy(gpa: Allocator) !GenoPolicy {
    var policy: GenoPolicy = try handMadeSuperTrackPolicy(gpa);
    const coefficient_count: u32 = 2;
    const time_frequencies: u32 = 1;
    const input_width: u32 = policy.widths[0] + coefficient_count + 2 * time_frequencies;
    const widths: []u32 = try gpa.dupe(u32, &.{ input_width, 4, coefficient_count });
    const layers: []PolicyLayer = try gpa.alloc(PolicyLayer, 2);
    const hidden: []f32 = try gpa.alloc(f32, PolicyLayer.parameterCount(.layer_norm_silu, input_width, 4));
    for (hidden, 0..) |*weight, index| {
        weight.* = 0.05 * float(index % 7) - 0.1;
    }
    const last: []f32 = try gpa.alloc(f32, PolicyLayer.parameterCount(.none, 4, coefficient_count));
    @memset(last, 0);
    last[4 * coefficient_count] = 0.5;
    last[4 * coefficient_count + 1] = -1.0;
    layers[0] = .{ .activation = .layer_norm_silu, .weights_and_biases = hidden, .norm_epsilon = 1e-5 };
    layers[1] = .{ .activation = .none, .weights_and_biases = last };
    policy.flow = .{
        .widths = widths,
        .layers = layers,
        .euler_steps = 4,
        .time_frequencies = time_frequencies,
        .synergies = try gpa.dupe(f32, &.{ 1, 2, -1, 0 }),
    };
    return policy;
}

/// A small policy with EfficientTDMPC's layers, made by hand for the file's tests: 3 inputs, a layer-normed Mish
/// layer of 8, a layer-normed SimNorm layer of 8 in groups of 4, and a tanh mean of 2 - no normaliser, as the agent's
/// encoder takes DReCon's observation raw. Every weight, gain and bias set by a formula of its index.
fn handMadeNormedPolicy(gpa: Allocator) !GenoPolicy {
    const widths: []u32 = try gpa.dupe(u32, &.{ 3, 8, 8, 2 });
    const activations = [_]PolicyActivation{ .layer_norm_mish, .layer_norm_simnorm, .tanh };
    const layers: []PolicyLayer = try gpa.alloc(PolicyLayer, activations.len);
    for (layers, activations, 0..) |*layer, activation, layer_index| {
        const parameter_count: usize = PolicyLayer.parameterCount(
            activation,
            widths[layer_index],
            widths[layer_index + 1],
        );
        const weights_and_biases: []f32 = try gpa.alloc(f32, parameter_count);
        for (weights_and_biases, 0..) |*value, index| {
            value.* = 0.6 - 0.07 * float(index % 17) + 0.01 * float(layer_index);
        }
        layer.* = .{
            .activation = activation,
            .weights_and_biases = weights_and_biases,
            .norm_epsilon = if (activation.isNormed()) 1e-5 else 0,
            .simnorm_group = if (activation == .layer_norm_simnorm) 4 else 0,
        };
    }
    const policy: GenoPolicy = .{
        .widths = widths,
        .layers = layers,
        .normalization = null,
        .action_limit = 1.0,
        .action_scale = 1.2,
        .filter_beta = 0.2,
        .observation = .drecon,
        .decimation = 2,
    };
    return policy;
}

test "GenoPolicy: a normed policy's file reads back and acts the same; norm settings that cannot be are refused" {
    const gpa: Allocator = testing_allocator;
    var policy: GenoPolicy = try handMadeNormedPolicy(gpa);
    defer policy.deinit(gpa);
    const bytes: []u8 = try PolicyFile.encode(gpa, &policy);
    defer gpa.free(bytes);
    var read_back: GenoPolicy = try PolicyFile.decode(gpa, bytes);
    defer read_back.deinit(gpa);
    for (policy.layers, read_back.layers) |written, read| {
        try expectEqual(written.activation, read.activation);
        try expectEqual(written.norm_epsilon, read.norm_epsilon);
        try expectEqual(written.simnorm_group, read.simnorm_group);
        try expectEqualSlices(f32, written.weights_and_biases, read.weights_and_biases);
    }
    // The same action, bit for bit.
    var arena_state: ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    const observation = [_]f32{ 0.4, -1.5, 2.25 };
    var written_action: [2]f32 = undefined;
    var read_action: [2]f32 = undefined;
    const written_scratch: PolicyScratch = try .init(arena, &policy);
    const read_scratch: PolicyScratch = try .init(arena, &read_back);
    policyMeanAction(&policy, &observation, &.{}, written_scratch, &written_action);
    policyMeanAction(&read_back, &observation, &.{}, read_scratch, &read_action);
    try expectEqualSlices(f32, &written_action, &read_action);
    try expect(written_action[0] != written_action[1]);

    // Norm settings that cannot be, each refused by name: an epsilon of zero on the Mish layer, a group of 3 that does
    // not divide the SimNorm layer's 8 outputs, a group on the Mish layer.
    const layers_at: usize = @sizeOf(PolicyFile.Header) + @sizeOf(PolicyFile.ObservationHeader);
    const first_epsilon_at: usize = layers_at + @offsetOf(PolicyFile.LayerHeader, "norm_epsilon");
    const first_group_at: usize = layers_at + @offsetOf(PolicyFile.LayerHeader, "simnorm_group");
    const first_layer_values: usize = policy.layers[0].weights_and_biases.len * @sizeOf(f32);
    const second_layer_at: usize = layers_at + @sizeOf(PolicyFile.LayerHeader) + first_layer_values;
    const second_group_at: usize = second_layer_at + @offsetOf(PolicyFile.LayerHeader, "simnorm_group");
    const damaged: []u8 = try gpa.dupe(u8, bytes);
    defer gpa.free(damaged);
    const zero_epsilon: f32 = 0;
    @memcpy(damaged[first_epsilon_at..][0..4], asBytes(&zero_epsilon));
    try expectError(error.PolicyNormInvalid, PolicyFile.decode(gpa, damaged));
    @memcpy(damaged, bytes);
    writeInt(u32, damaged[second_group_at..][0..4], 3, .little);
    try expectError(error.PolicyNormInvalid, PolicyFile.decode(gpa, damaged));
    @memcpy(damaged, bytes);
    writeInt(u32, damaged[first_group_at..][0..4], 4, .little);
    try expectError(error.PolicyNormInvalid, PolicyFile.decode(gpa, damaged));
}

test "GenoPolicy: a file names its observation and decision interval; another version, or a bad one, is refused" {
    const gpa: Allocator = testing_allocator;
    var policy: GenoPolicy = try handMadePolicy(gpa);
    defer policy.deinit(gpa);
    policy.decimation = 3;
    const bytes: []u8 = try PolicyFile.encode(gpa, &policy);
    defer gpa.free(bytes);
    var read_back: GenoPolicy = try PolicyFile.decode(gpa, bytes);
    defer read_back.deinit(gpa);
    try expect(read_back.observation == .drecon);
    try expectEqual(@as(u32, 3), read_back.decimation);
    // A file of another version - the one before this layout, or any other - is refused, not read in an older form.
    const damaged: []u8 = try gpa.dupe(u8, bytes);
    defer gpa.free(damaged);
    const version_at: usize = @offsetOf(PolicyFile.Header, "version");
    writeInt(u32, damaged[version_at..][0..4], PolicyFile.version - 1, .little);
    try expectError(error.PolicyVersionUnknown, PolicyFile.decode(gpa, damaged));
    // An observation this reader does not know, and a decision interval of zero: each refused by its name.
    @memcpy(damaged, bytes);
    const header_size: usize = @sizeOf(PolicyFile.Header);
    const kind_at: usize = header_size + @offsetOf(PolicyFile.ObservationHeader, "kind");
    const decimation_at: usize = header_size + @offsetOf(PolicyFile.ObservationHeader, "decimation");
    writeInt(u32, damaged[kind_at..][0..4], 7, .little);
    try expectError(error.PolicyObservationUnknown, PolicyFile.decode(gpa, damaged));
    @memcpy(damaged, bytes);
    writeInt(u32, damaged[decimation_at..][0..4], 0, .little);
    try expectError(error.PolicyDecimationInvalid, PolicyFile.decode(gpa, damaged));
}

test "GenoPolicy: a SuperTrack policy's file carries its feature statistics; statistics that cannot be are refused" {
    const gpa: Allocator = testing_allocator;
    var policy: GenoPolicy = try handMadeSuperTrackPolicy(gpa);
    defer policy.deinit(gpa);
    const bytes: []u8 = try PolicyFile.encode(gpa, &policy);
    defer gpa.free(bytes);
    var read_back: GenoPolicy = try PolicyFile.decode(gpa, bytes);
    defer read_back.deinit(gpa);
    const written_observation: SuperTrackObservation = policy.observation.supertrack_features;
    const read_observation: SuperTrackObservation = switch (read_back.observation) {
        .supertrack_features => |observation| observation,
        .drecon => return error.TestExpectedSuperTrackFeatures,
    };
    try expectEqualSlices(f32, written_observation.normalizer.mean, read_observation.normalizer.mean);
    try expectEqualSlices(f32, written_observation.normalizer.spread, read_observation.normalizer.spread);
    try expect(read_observation.root_target);
    try expectEqual(@as(u32, 1), read_back.decimation);
    try expectEqual(inf(f32), read_back.action_limit);
    try expectEqual(@as(f32, 1.0), read_back.filter_beta);
    // A spread of zero - the last four bytes - would divide by zero: refused. So is a feature count that is not half
    // the observation.
    const damaged: []u8 = try gpa.dupe(u8, bytes);
    defer gpa.free(damaged);
    writeInt(u32, damaged[damaged.len - 4 ..][0..4], @bitCast(@as(f32, 0.0)), .little);
    try expectError(error.PolicyFeaturesInvalid, PolicyFile.decode(gpa, damaged));
    @memcpy(damaged, bytes);
    const header_size: usize = @sizeOf(PolicyFile.Header);
    const feature_count_at: usize = header_size + @offsetOf(PolicyFile.ObservationHeader, "feature_count");
    writeInt(u32, damaged[feature_count_at..][0..4], 3, .little);
    try expectError(error.PolicyFeaturesInvalid, PolicyFile.decode(gpa, damaged));
    // A root target's switch neither 0 nor 1 is no switch.
    @memcpy(damaged, bytes);
    const root_target_at: usize = header_size + @offsetOf(PolicyFile.ObservationHeader, "root_target");
    writeInt(u32, damaged[root_target_at..][0..4], 2, .little);
    try expectError(error.PolicyRootTargetInvalid, PolicyFile.decode(gpa, damaged));
}

test "GenoPolicy: a block reading the applied action reads back as written, and its count is checked" {
    // `handMadeSuperTrackPolicy` given a block reading the applied action: a weight for each of its first layer's 3
    // outputs and each of its 2 action numbers. Written and read back, the block is the same, and the action read
    // back is the action written - for an applied action that changes it. A count the first layer cannot read is
    // `PolicyFile.decode`'s refusal (the damaged files' test).
    const gpa: Allocator = testing_allocator;
    var policy: GenoPolicy = try handMadeSuperTrackPolicy(gpa);
    defer policy.deinit(gpa);
    const block_count: usize = policy.widths[1] * policy.actionSize();
    const block: []f32 = try gpa.alloc(f32, block_count);
    for (block, 0..) |*weight, index| {
        weight.* = 0.2 * float(index) - 0.5;
    }
    policy.applied_block = block;
    const bytes: []u8 = try PolicyFile.encode(gpa, &policy);
    defer gpa.free(bytes);
    var read_back: GenoPolicy = try PolicyFile.decode(gpa, bytes);
    defer read_back.deinit(gpa);
    try expectEqualSlices(f32, block, read_back.applied_block orelse return error.TestExpectedAppliedBlock);
    var observation: [2 * 2 + rbt.root_target_size]f32 = undefined;
    for (&observation, 0..) |*number, index| {
        number.* = 0.1 * float(index) - 0.4;
    }
    const applied = [2]f32{ 0.7, -0.3 };
    const scratch: PolicyScratch = try .init(gpa, &read_back);
    defer {
        gpa.free(scratch.ping);
        gpa.free(scratch.pong);
    }
    var written_action: [2]f32 = undefined;
    var read_action: [2]f32 = undefined;
    var without_applied: [2]f32 = undefined;
    policyMeanAction(&policy, &observation, &applied, scratch, &written_action);
    policyMeanAction(&read_back, &observation, &applied, scratch, &read_action);
    policyMeanAction(&read_back, &observation, &.{ 0, 0 }, scratch, &without_applied);
    try expectEqualSlices(f32, &written_action, &read_action);
    try expect(!eql(f32, &read_action, &without_applied));
}

test "GenoPolicy: a flow run's file carries its flow, reads back as written, and adds the flow's mode" {
    // `handMadeFlowPolicy`: the flow's correction (1.5, 1) on top of the policy's own action, whatever the observation.
    const gpa: Allocator = testing_allocator;
    var policy: GenoPolicy = try handMadeFlowPolicy(gpa);
    defer policy.deinit(gpa);
    const bytes: []u8 = try PolicyFile.encode(gpa, &policy);
    defer gpa.free(bytes);
    var read_back: GenoPolicy = try PolicyFile.decode(gpa, bytes);
    defer read_back.deinit(gpa);
    const written_flow: PolicyFlow = policy.flow.?;
    const read_flow: PolicyFlow = read_back.flow orelse return error.TestExpectedFlow;
    try expectEqualSlices(u32, written_flow.widths, read_flow.widths);
    try expectEqual(written_flow.euler_steps, read_flow.euler_steps);
    try expectEqual(written_flow.time_frequencies, read_flow.time_frequencies);
    try expectEqualSlices(f32, written_flow.synergies, read_flow.synergies);
    for (written_flow.layers, read_flow.layers) |written_layer, read_layer| {
        try expectEqual(written_layer.activation, read_layer.activation);
        try expectEqual(written_layer.norm_epsilon, read_layer.norm_epsilon);
        try expectEqualSlices(f32, written_layer.weights_and_biases, read_layer.weights_and_biases);
    }
    // Its action: the policy's own, without the flow, plus (1.5, 1).
    var observation: [2 * 2 + rbt.root_target_size]f32 = undefined;
    for (&observation, 0..) |*number, index| {
        number.* = 0.3 * float(index) - 1.0;
    }
    const scratch: PolicyScratch = try .init(gpa, &read_back);
    defer {
        gpa.free(scratch.ping);
        gpa.free(scratch.pong);
        gpa.free(scratch.flow_row);
        gpa.free(scratch.flow_ping);
        gpa.free(scratch.flow_pong);
        gpa.free(scratch.flow_velocity);
    }
    var corrected: [2]f32 = undefined;
    policyMeanAction(&read_back, &observation, &.{}, scratch, &corrected);
    var without_flow: GenoPolicy = read_back;
    without_flow.flow = null;
    var alone: [2]f32 = undefined;
    policyMeanAction(&without_flow, &observation, &.{}, scratch, &alone);
    try expectApproxEqAbs(alone[0] + 1.5, corrected[0], 1e-6);
    try expectApproxEqAbs(alone[1] + 1.0, corrected[1], 1e-6);
    // Refused: a flow on DReCon's observation (the flag set on a file without the slots), and a flow cut short.
    var drecon_policy: GenoPolicy = try handMadePolicy(gpa);
    defer drecon_policy.deinit(gpa);
    const drecon_bytes: []u8 = try PolicyFile.encode(gpa, &drecon_policy);
    defer gpa.free(drecon_bytes);
    const flags_at: usize = @offsetOf(PolicyFile.Header, "flags");
    const with_flow_flag: PolicyFile.Flags = .{ .normalizes_observations = true, .holds_flow = true };
    writeInt(u32, drecon_bytes[flags_at..][0..4], @bitCast(with_flow_flag), .little);
    try expectError(error.PolicyFlowInvalid, PolicyFile.decode(gpa, drecon_bytes));
    try expectError(error.PolicyTruncated, PolicyFile.decode(gpa, bytes[0 .. bytes.len - 4]));
}

test "GenoPolicy: a file carries the limbs' stiffnesses and their filter's share; ones that cannot be are refused" {
    const gpa: Allocator = testing_allocator;
    var policy: GenoPolicy = try handMadeSuperTrackPolicy(gpa);
    defer policy.deinit(gpa);
    // A policy of the joints alone has none, and its controller none to filter.
    try expectEqual(@as(u32, 0), policy.stiffness_count);
    try expect(!policy.givesLimbStiffness());
    try expectEqual(@as(usize, 0), policy.controllerOptions().stiffness_count);
    // Its two actions made a joint's number and a limb's stiffness, the stiffness filtered at a half.
    policy.stiffness_count = 1;
    policy.stiffness_filter_beta = 0.5;
    const bytes: []u8 = try PolicyFile.encode(gpa, &policy);
    defer gpa.free(bytes);
    var read_back: GenoPolicy = try PolicyFile.decode(gpa, bytes);
    defer read_back.deinit(gpa);
    try expectEqual(@as(u32, 1), read_back.stiffness_count);
    try expectEqual(@as(f32, 0.5), read_back.stiffness_filter_beta);
    try expect(read_back.givesLimbStiffness());
    // The controller the file's policy acts through: its own filter and interval, the stiffnesses and their share.
    const controller_options: robot_policy.Controller.Options = read_back.controllerOptions();
    try expectEqual(policy.filter_beta, controller_options.beta);
    try expectEqual(policy.decimation, controller_options.decimation);
    try expectEqual(@as(usize, 1), controller_options.stiffness_count);
    try expectEqual(@as(f32, 0.5), controller_options.stiffness_beta);
    // As many stiffnesses as actions leaves no joint's number: refused.
    const damaged: []u8 = try gpa.dupe(u8, bytes);
    defer gpa.free(damaged);
    const count_at: usize = @offsetOf(PolicyFile.Header, "stiffness_count");
    const share_at: usize = @offsetOf(PolicyFile.Header, "stiffness_filter_beta");
    writeInt(u32, damaged[count_at..][0..4], 2, .little);
    try expectError(error.PolicyStiffnessInvalid, PolicyFile.decode(gpa, damaged));
    // A share of zero, one above 1, and one that is no number: each refused - every one tried, each read one named.
    const bad_shares = [_]f32{ 0.0, 1.5, nan(f32) };
    var bad_shares_read: u32 = 0;
    for (bad_shares) |bad_share| {
        @memcpy(damaged, bytes);
        @memcpy(damaged[share_at..][0..4], asBytes(&bad_share));
        var accepted: GenoPolicy = PolicyFile.decode(gpa, damaged) catch |err| {
            try expectEqual(@as(PolicyFile.ReadError, error.PolicyStiffnessInvalid), err);
            continue;
        };
        accepted.deinit(gpa);
        report.failure("a stiffness filter's share of {d} is read\n", .{bad_share});
        bad_shares_read += 1;
    }
    try expectEqual(@as(u32, 0), bad_shares_read);
}

test "GenoPolicy: a damaged file is refused before it allocates; its flags, length and normaliser checked" {
    const gpa: Allocator = testing_allocator;
    var policy: GenoPolicy = try handMadePolicy(gpa);
    defer policy.deinit(gpa);
    const bytes: []u8 = try PolicyFile.encode(gpa, &policy);
    defer gpa.free(bytes);
    // Where the fields lie, from the layouts themselves.
    const layer_count_at: usize = @offsetOf(PolicyFile.Header, "layer_count");
    const flags_at: usize = @offsetOf(PolicyFile.Header, "flags");
    const observation_size_at: usize = @offsetOf(PolicyFile.Header, "observation_size");
    const clip_at: usize = @offsetOf(PolicyFile.Header, "observation_clip");
    const layers_at: usize = @sizeOf(PolicyFile.Header) + @sizeOf(PolicyFile.ObservationHeader);
    const first_output_at: usize = layers_at + @offsetOf(PolicyFile.LayerHeader, "output_count");
    const damaged: []u8 = try gpa.dupe(u8, bytes);
    defer gpa.free(damaged);
    // A layer count of four billion: refused as truncated, no allocation tried (the testing allocator would fail).
    @memcpy(damaged, bytes);
    writeInt(u32, damaged[layer_count_at..][0..4], maxInt(u32), .little);
    try expectError(error.PolicyTruncated, PolicyFile.decode(gpa, damaged));
    // A first layer of 65,536 by 65,536: far more parameters than the file holds - refused before allocating.
    @memcpy(damaged, bytes);
    writeInt(u32, damaged[observation_size_at..][0..4], 65_536, .little);
    writeInt(u32, damaged[first_output_at..][0..4], 65_536, .little);
    try expectError(error.PolicyTruncated, PolicyFile.decode(gpa, damaged));
    // No layer; a flag this reader does not know; a byte after the end.
    @memcpy(damaged, bytes);
    writeInt(u32, damaged[layer_count_at..][0..4], 0, .little);
    try expectError(error.PolicyHasNoLayers, PolicyFile.decode(gpa, damaged));
    @memcpy(damaged, bytes);
    const unknown_flag: PolicyFile.Flags = .{ .normalizes_observations = true, .unknown = 1 };
    writeInt(u32, damaged[flags_at..][0..4], @bitCast(unknown_flag), .little);
    try expectError(error.PolicyFlagsUnknown, PolicyFile.decode(gpa, damaged));
    const longer: []u8 = try gpa.alloc(u8, bytes.len + 1);
    defer gpa.free(longer);
    @memcpy(longer[0..bytes.len], bytes);
    longer[bytes.len] = 0;
    try expectError(error.PolicyHasTrailingBytes, PolicyFile.decode(gpa, longer));
    // A normaliser that cannot be: a sum of squared deviations below zero (the last eight bytes), a clip of zero.
    @memcpy(damaged, bytes);
    writeInt(u64, damaged[damaged.len - 8 ..][0..8], @bitCast(@as(f64, -1.0)), .little);
    try expectError(error.PolicyNormalizationInvalid, PolicyFile.decode(gpa, damaged));
    @memcpy(damaged, bytes);
    writeInt(u64, damaged[clip_at..][0..8], @bitCast(@as(f64, 0.0)), .little);
    try expectError(error.PolicyNormalizationInvalid, PolicyFile.decode(gpa, damaged));
    // A block reading the applied action of a size the first layer cannot read - three weights, where it would take
    // one for each of its outputs and each number of the action - and one of four billion: refused, nothing allocated.
    const applied_count_at: usize = @sizeOf(PolicyFile.Header) +
        @offsetOf(PolicyFile.ObservationHeader, "applied_block_count");
    const no_block_bytes: []u8 = try gpa.dupe(u8, bytes);
    defer gpa.free(no_block_bytes);
    writeInt(u32, no_block_bytes[applied_count_at..][0..4], 3, .little);
    try expectError(error.PolicyAppliedBlockInvalid, PolicyFile.decode(gpa, no_block_bytes));
    writeInt(u32, no_block_bytes[applied_count_at..][0..4], maxInt(u32), .little);
    try expectError(error.PolicyAppliedBlockInvalid, PolicyFile.decode(gpa, no_block_bytes));
}

test "GenoPolicy: an action past its limit is held at it; an input past its clip is held at its deviations" {
    const gpa: Allocator = testing_allocator;
    var policy: GenoPolicy = try handMadePolicy(gpa);
    defer policy.deinit(gpa);
    // The last layer made to give 3 and -3 whatever its inputs: weights zero, biases 3 and -3.
    const last: PolicyLayer = policy.layers[1];
    const biases_start: usize = policy.widths[1] * policy.widths[2];
    @memset(last.weights_and_biases, 0);
    last.weights_and_biases[biases_start] = 3.0;
    last.weights_and_biases[biases_start + 1] = -3.0;
    var ping: [4]f32 = undefined;
    var pong: [4]f32 = undefined;
    const scratch: PolicyScratch = .{ .ping = &ping, .pong = &pong };
    var action: [2]f32 = undefined;
    policyMeanAction(&policy, &.{ 0.0, 0.0, 0.0 }, &.{}, scratch, &action);
    try expectEqualSlices(f32, &.{ 1.0, -1.0 }, &action);
    // An input 100 deviations from its mean is held at 5, as one 6 deviations away is: the same action.
    policy.layers[1].weights_and_biases[0] = 1.0;
    var far_action: [2]f32 = undefined;
    var near_action: [2]f32 = undefined;
    policyMeanAction(&policy, &.{ 0.5 + 100.0 * 2.0, -1.0, 2.0 }, &.{}, scratch, &far_action);
    policyMeanAction(&policy, &.{ 0.5 + 6.0 * 2.0, -1.0, 2.0 }, &.{}, scratch, &near_action);
    try expectEqualSlices(f32, &near_action, &far_action);
}

test "robot_lab: two clips at once are SuperTrack's - a PPO or EfficientTDMPC run asking for them is refused by name" {
    // `dance_and_getup` trains two clips at once, which only SuperTrack's learner does: the same task with PPO's
    // learner (the default) names the field and why; with SuperTrack's, the run can be trained.
    const with_ppo: GenoRun = .{ .task = .{ .motion = .dance_and_getup } };
    const refusal: ?[]const u8 = with_ppo.problem();
    try expect(refusal != null);
    try expect(startsWith(u8, refusal.?, "task.motion"));
    const with_supertrack: GenoRun = .{ .task = .{ .motion = .dance_and_getup }, .learner = .{ .supertrack = .{} } };
    try expectEqual(@as(?[]const u8, null), with_supertrack.problem());
}

test "robot_lab: a clip's variants - its mirror image labelled, a speed range in [0, 0.5); SuperTrack's alone" {
    // None asked: the clip alone, nothing beside it. Mirrored: the clip and its mirror image, labelled. A speed range
    // adds no clip - the fleet plays the references at a speed of its own each episode. A range outside [0, 0.5), and
    // variants asked of PPO or a speed range of the model's planner, are refused by name.
    const none: ClipVariants = .{};
    try expectEqual(@as(usize, 1), none.sideCount());
    try expect(!none.any());
    const mirrored: ClipVariants = .{ .mirrored = true };
    try expectEqual(@as(usize, 2), mirrored.sideCount());
    try expect(mirrored.any());
    const speeds: ClipVariants = .{ .speed_range = 0.2 };
    try expectEqual(@as(usize, 1), speeds.sideCount());
    try expect(speeds.any());
    const label: []const u8 = try ClipVariants.mirroredLabel(testing_allocator, "walk");
    defer testing_allocator.free(label);
    try expectEqualStrings("walk mirrored", label);
    const out_of_range = [_]f32{ -0.1, 0.5, nan(f32) };
    for (out_of_range) |range| {
        const refused: GenoRun = .{
            .task = .{ .variants = .{ .speed_range = range } },
            .learner = .{ .supertrack = .{} },
        };
        const range_refusal: ?[]const u8 = refused.problem();
        try expect(range_refusal != null);
        try expect(startsWith(u8, range_refusal.?, "task.variants.speed_range"));
    }
    const with_ppo: GenoRun = .{ .task = .{ .variants = .{ .mirrored = true } } };
    const ppo_refusal: ?[]const u8 = with_ppo.problem();
    try expect(ppo_refusal != null);
    try expect(startsWith(u8, ppo_refusal.?, "task.variants"));
    const both: ClipVariants = .{ .mirrored = true, .speed_range = 0.2 };
    const with_model_planner: GenoRun = .{
        .task = .{ .variants = both },
        .learner = .{ .supertrack = .{ .planning = .{ .enabled = true } } },
    };
    const planner_refusal: ?[]const u8 = with_model_planner.problem();
    try expect(planner_refusal != null);
    try expect(startsWith(u8, planner_refusal.?, "task.variants.speed_range"));
    const with_supertrack: GenoRun = .{ .task = .{ .variants = both }, .learner = .{ .supertrack = .{} } };
    try expectEqual(@as(?[]const u8, null), with_supertrack.problem());
}

test "robot_lab: the normed world model in a recipe - 1 to 4 layers, no skip head beside it, a projected state" {
    // The world model's form reaches the learner by the recipe; in the normed form the kit holds 1 to 4 hidden
    // layers, and the skip head, which reads the tanh form's second layer, is refused by name.
    const prefix: []const u8 = "learner.supertrack.";
    const in_form: SuperTrackLearner = .{
        .world_form = .normed_silu,
        .world_hidden_layers = 3,
        .world_alone_updates = 500,
    };
    try expectEqual(@as(?[]const u8, null), superTrackProblem(prefix, in_form));
    try expectEqual(resident.WorldModelForm.normed_silu, in_form.options().world_form);
    try expectEqual(@as(u32, 500), in_form.options().world_alone_updates);
    const layer_counts = [_]u32{ 0, 5 };
    for (layer_counts) |layer_count| {
        var out_of_range: SuperTrackLearner = in_form;
        out_of_range.world_hidden_layers = layer_count;
        const refusal: []const u8 = superTrackProblem(prefix, out_of_range) orelse return error.Allowed;
        try expect(startsWith(u8, refusal, prefix ++ "world_hidden_layers: 1 to 4"));
    }
    // The dense form reads no layer count: any is allowed beside it.
    var dense: SuperTrackLearner = in_form;
    dense.world_form = .dense_tanh;
    dense.world_hidden_layers = 0;
    try expectEqual(@as(?[]const u8, null), superTrackProblem(prefix, dense));
    var with_skip: SuperTrackLearner = in_form;
    with_skip.skip_span = 4;
    const skip_refusal: []const u8 = superTrackProblem(prefix, with_skip) orelse return error.Allowed;
    try expect(startsWith(u8, skip_refusal, prefix ++ "skip_span: 0 with the world model in the normed form"));
    // THE OUTPUT A PROJECTED STATE: the normed form's, at one K or at each feature's own pace, and reaching the
    // learner by the recipe; refused by name in the dense form, and with no update of the model alone.
    const projected_outputs = [_]resident.WorldOutput{ .projected_state, .projected_at_own_pace };
    for (projected_outputs) |projected_output| {
        var projected: SuperTrackLearner = in_form;
        projected.world_output = projected_output;
        projected.projection_steps = 3;
        try expectEqual(@as(?[]const u8, null), superTrackProblem(prefix, projected));
        try expectEqual(projected_output, projected.options().world_output);
        try expectEqual(@as(u32, 3), projected.options().projection_steps);
        var in_dense_form: SuperTrackLearner = projected;
        in_dense_form.world_form = .dense_tanh;
        const form_refusal: []const u8 = superTrackProblem(prefix, in_dense_form) orelse return error.Allowed;
        try expect(startsWith(u8, form_refusal, prefix ++ "world_output: a projected state is the normed form's"));
        var with_no_wait: SuperTrackLearner = projected;
        with_no_wait.world_alone_updates = 0;
        const wait_refusal: []const u8 = superTrackProblem(prefix, with_no_wait) orelse return error.Allowed;
        try expect(startsWith(u8, wait_refusal, prefix ++ "world_alone_updates: above 0 with a projected state"));
    }
}

test "robot_lab: with planners, a SuperTrack learner's rows come in pairs, and its gate's settings are in range" {
    // The world model's gate measures it on pairs of windows - two candidates of one replan - in every run with the
    // teacher's planners, phases or not, so there an odd number of rows is refused by name, and allowed without them;
    // each of the gate's bars must be in its range.
    // (The planners' budget opened: two planners are no run's share.)
    const with_planners: Teacher = .{ .planners = 2, .planning_budget = .{ .least = 0, .most = 1 } };
    const paired: SuperTrackLearner = .{ .rows = 16, .teacher = with_planners };
    try expectEqual(@as(?[]const u8, null), superTrackProblem("learner.supertrack.", paired));
    const unpaired: SuperTrackLearner = .{ .rows = 15, .teacher = with_planners };
    const unpaired_refusal: []const u8 = superTrackProblem("learner.supertrack.", unpaired) orelse return error.Allowed;
    try expect(startsWith(u8, unpaired_refusal, "learner.supertrack.rows: an even number with the teacher's planners"));
    const unpaired_without_planners: SuperTrackLearner = .{ .rows = 15, .teacher = .{}, .phases = .{} };
    try expectEqual(@as(?[]const u8, null), superTrackProblem("learner.supertrack.", unpaired_without_planners));
    // The gate's bars, each refused by name past its range; at its range's ends, allowed.
    const BarCase = struct { gate: resident.Gate, refused_as: ?[]const u8 };
    const bar_cases = [_]BarCase{
        .{ .gate = .{ .state_error_ratio_bar = -0.1 }, .refused_as = "learner.supertrack.phases.gate.state_error" },
        .{ .gate = .{ .state_error_ratio_bar = 0 }, .refused_as = null },
        .{ .gate = .{ .response_cosine_bar = 1.5 }, .refused_as = "learner.supertrack.phases.gate.response_cosine" },
        .{ .gate = .{ .response_cosine_bar = -1 }, .refused_as = null },
        .{ .gate = .{ .response_ratio_band = 0.9 }, .refused_as = "learner.supertrack.phases.gate.response_ratio" },
        .{ .gate = .{ .response_ratio_band = 1 }, .refused_as = null },
    };
    for (bar_cases) |bar_case| {
        var phases_with_bar: resident.Phases = .{ .enabled = true };
        phases_with_bar.gate = bar_case.gate;
        const learner: SuperTrackLearner = .{ .rows = 16, .phases = phases_with_bar };
        const refusal: ?[]const u8 = superTrackProblem("learner.supertrack.", learner);
        const expected_name: []const u8 = bar_case.refused_as orelse {
            try expectEqual(@as(?[]const u8, null), refusal);
            continue;
        };
        try expect(startsWith(u8, refusal orelse return error.Allowed, expected_name));
    }
}

test "robot_lab: the way back under the distance - refused by name out of range, or with nothing to learn it from" {
    const prefix: []const u8 = "learner.supertrack.";
    // A learner with returns and windows inside them, its loss the reward without a critic: what the weight needs.
    const returning: SuperTrackLearner = .{
        .return_steps = 15,
        .return_window_share = 0.25,
        .policy_objective = .super_mimic_reward,
        .policy_bootstrap = false,
    };
    const Case = struct { learner: SuperTrackLearner, refused_as: ?[]const u8 };
    var weighed: SuperTrackLearner = returning;
    weighed.return_distance_weight = 0.05;
    var negative: SuperTrackLearner = returning;
    negative.return_distance_weight = -0.05;
    var unscaled: SuperTrackLearner = weighed;
    unscaled.return_distance_scale = 0;
    var no_returns: SuperTrackLearner = weighed;
    no_returns.return_steps = 0;
    var no_windows: SuperTrackLearner = weighed;
    no_windows.return_window_share = 0;
    var by_distance: SuperTrackLearner = weighed;
    by_distance.policy_objective = .supertrack_distance;
    var with_critic: SuperTrackLearner = weighed;
    with_critic.policy_bootstrap = true;
    var unweighed_without_returns: SuperTrackLearner = no_returns;
    unweighed_without_returns.return_distance_weight = 0;
    const cases = [_]Case{
        .{ .learner = weighed, .refused_as = null },
        .{ .learner = unweighed_without_returns, .refused_as = null },
        .{ .learner = negative, .refused_as = prefix ++ "return_distance_weight: 0 or more" },
        .{ .learner = unscaled, .refused_as = prefix ++ "return_distance_scale" },
        .{ .learner = no_returns, .refused_as = prefix ++ "return_distance_weight: no window" },
        .{ .learner = no_windows, .refused_as = prefix ++ "return_distance_weight: no window" },
        .{ .learner = by_distance, .refused_as = prefix ++ "return_distance_weight: only where the loss" },
        .{ .learner = with_critic, .refused_as = prefix ++ "return_distance_weight: not with the reward's critic" },
    };
    var cases_judged_wrongly: u32 = 0;
    for (cases, 0..) |case, case_index| {
        const refusal: []const u8 = returnDistanceProblem(prefix, case.learner) orelse "";
        const expected: []const u8 = case.refused_as orelse "";
        const is_allowed_as_expected: bool = expected.len == 0 and refusal.len == 0;
        const is_refused_as_expected: bool = expected.len > 0 and startsWith(u8, refusal, expected);
        if (is_allowed_as_expected or is_refused_as_expected) {
            continue;
        }
        cases_judged_wrongly += 1;
        report.failure("distance case {d}: expected '{s}', found '{s}'\n", .{ case_index, expected, refusal });
    }
    try expectEqual(@as(u32, 0), cases_judged_wrongly);
}

test "robot_lab: the return past the horizon - a share from 0 to 1, refused without the reward or with a critic" {
    const prefix: []const u8 = "learner.supertrack.";
    // Under the reward, no critic, the foundation's discount: what a share needs.
    const rewarded: SuperTrackLearner = .{ .policy_objective = .super_mimic_reward, .policy_bootstrap = false };
    const Case = struct { learner: SuperTrackLearner, refused_as: ?[]const u8 };
    var half: SuperTrackLearner = rewarded;
    half.policy_horizon_share = 0.5;
    var whole: SuperTrackLearner = rewarded;
    whole.policy_horizon_share = 1;
    var beyond: SuperTrackLearner = rewarded;
    beyond.policy_horizon_share = 1.5;
    var negative: SuperTrackLearner = rewarded;
    negative.policy_horizon_share = -0.1;
    var not_a_number: SuperTrackLearner = rewarded;
    not_a_number.policy_horizon_share = nan(f32);
    var by_distance: SuperTrackLearner = half;
    by_distance.policy_objective = .supertrack_distance;
    var with_critic: SuperTrackLearner = half;
    with_critic.policy_bootstrap = true;
    var undiscounted: SuperTrackLearner = half;
    undiscounted.policy_discount = 1;
    var none_by_distance: SuperTrackLearner = by_distance;
    none_by_distance.policy_horizon_share = 0;
    const cases = [_]Case{
        .{ .learner = half, .refused_as = null },
        .{ .learner = whole, .refused_as = null },
        .{ .learner = none_by_distance, .refused_as = null },
        .{ .learner = beyond, .refused_as = prefix ++ "policy_horizon_share: from 0 to 1" },
        .{ .learner = negative, .refused_as = prefix ++ "policy_horizon_share: from 0 to 1" },
        .{ .learner = not_a_number, .refused_as = prefix ++ "policy_horizon_share: from 0 to 1" },
        .{ .learner = by_distance, .refused_as = prefix ++ "policy_horizon_share: only where the loss" },
        .{ .learner = with_critic, .refused_as = prefix ++ "policy_horizon_share: not with the reward's critic" },
        .{ .learner = undiscounted, .refused_as = prefix ++ "policy_horizon_share: a perfect tracker's return" },
    };
    var cases_judged_wrongly: u32 = 0;
    for (cases, 0..) |case, case_index| {
        const refusal: []const u8 = horizonShareProblem(prefix, case.learner) orelse "";
        const expected: []const u8 = case.refused_as orelse "";
        const is_allowed_as_expected: bool = expected.len == 0 and refusal.len == 0;
        const is_refused_as_expected: bool = expected.len > 0 and startsWith(u8, refusal, expected);
        if (is_allowed_as_expected or is_refused_as_expected) {
            continue;
        }
        cases_judged_wrongly += 1;
        report.failure("horizon case {d}: expected '{s}', found '{s}'\n", .{ case_index, expected, refusal });
    }
    try expectEqual(@as(u32, 0), cases_judged_wrongly);
}

test "robot_lab: a recipe's pushes - each setting refused by name out of its range, allowed at its range's end" {
    // The pushes reach the fleet by the recipe (`SuperTrackLearner.pushes`), so they are judged through the learner's
    // settings. Every case is looked at before the test fails, so one run names each setting that is judged wrongly.
    const prefix: []const u8 = "learner.supertrack.";
    const Pushes = robot_track.Pushes;
    const PushesCase = struct { pushes: Pushes, refused_as: ?[]const u8 };
    const a_night: Pushes = .{
        .rate_per_second = 0.5,
        .speed_min = 0.5,
        .speed_max = 5,
        .full_hours = 6,
        .brake = .{ .come_back_bar = 0.6 },
        .start_share = 0.25,
    };
    const cases = [_]PushesCase{
        .{ .pushes = .{}, .refused_as = null },
        .{ .pushes = a_night, .refused_as = null },
        .{ .pushes = .{ .rate_per_second = -0.5 }, .refused_as = prefix ++ "pushes.rate_per_second" },
        .{ .pushes = .{ .speed_min = -1 }, .refused_as = prefix ++ "pushes.speed_min" },
        .{ .pushes = .{ .full_hours = -6 }, .refused_as = prefix ++ "pushes.full_hours" },
        .{ .pushes = .{ .full_hours = inf(f32) }, .refused_as = prefix ++ "pushes.full_hours" },
        .{ .pushes = .{ .take_off_seconds = -20 }, .refused_as = prefix ++ "pushes.take_off_seconds" },
        .{ .pushes = .{ .take_off_seconds = inf(f32) }, .refused_as = prefix ++ "pushes.take_off_seconds" },
        .{ .pushes = .{ .take_off_seconds = 20 }, .refused_as = null },
        .{ .pushes = .{ .speed_min = 2, .speed_max = 1 }, .refused_as = prefix ++ "pushes.speed_max" },
        .{ .pushes = .{ .speed_min = 2, .speed_max = 2 }, .refused_as = null },
        .{ .pushes = .{ .start_share = 1.5 }, .refused_as = prefix ++ "pushes.start_share" },
        .{ .pushes = .{ .start_share = 1 }, .refused_as = null },
        .{ .pushes = .{ .brake = .{ .come_back_bar = 1.5 } }, .refused_as = prefix ++ "pushes.brake.come_back_bar" },
        .{ .pushes = .{ .brake = .{ .come_back_bar = 1 } }, .refused_as = null },
        .{ .pushes = .{ .brake = .{ .watched_share = 0 } }, .refused_as = prefix ++ "pushes.brake.watched_share" },
        .{ .pushes = .{ .brake = .{ .watched_share = 1.5 } }, .refused_as = prefix ++ "pushes.brake.watched_share" },
        .{ .pushes = .{ .brake = .{ .watched_share = 1 } }, .refused_as = null },
        .{ .pushes = .{ .brake = .{ .watch_seconds = 0 } }, .refused_as = prefix ++ "pushes.brake.watch_seconds" },
        .{ .pushes = .{ .brake = .{ .window_minutes = 0 } }, .refused_as = prefix ++ "pushes.brake.window_minutes" },
        .{ .pushes = .{ .brake = .{ .catch_up_pace = 0.5 } }, .refused_as = prefix ++ "pushes.brake.catch_up_pace" },
        .{ .pushes = .{ .brake = .{ .catch_up_pace = 1 } }, .refused_as = null },
    };
    var cases_judged_wrongly: u32 = 0;
    for (cases, 0..) |case, case_index| {
        const learner: SuperTrackLearner = .{ .pushes = case.pushes };
        const refusal: []const u8 = superTrackProblem(prefix, learner) orelse "";
        const expected: []const u8 = case.refused_as orelse "";
        const is_allowed_as_expected: bool = expected.len == 0 and refusal.len == 0;
        const is_refused_as_expected: bool = expected.len > 0 and startsWith(u8, refusal, expected);
        if (is_allowed_as_expected or is_refused_as_expected) {
            continue;
        }
        cases_judged_wrongly += 1;
        report.failure("pushes case {d}: expected '{s}', found '{s}'\n", .{ case_index, expected, refusal });
    }
    try expectEqual(@as(u32, 0), cases_judged_wrongly);
}

test "robot_lab: a recipe's critic lambdas - each refused by name past 0 to 1, allowed at both ends" {
    const prefix: []const u8 = "learner.supertrack.";
    const LambdaCase = struct { real: f32, imagined: f32, refused_as: ?[]const u8 };
    const quiet_nan: f32 = @bitCast(@as(u32, 0x7FC0_0000));
    const cases = [_]LambdaCase{
        .{ .real = 0, .imagined = 0, .refused_as = null },
        .{ .real = 1, .imagined = 1, .refused_as = null },
        .{ .real = 0.5, .imagined = 0.92, .refused_as = null },
        .{ .real = -0.1, .imagined = 0.92, .refused_as = prefix ++ "critic.real_lambda" },
        .{ .real = 1.5, .imagined = 0.92, .refused_as = prefix ++ "critic.real_lambda" },
        .{ .real = quiet_nan, .imagined = 0.92, .refused_as = prefix ++ "critic.real_lambda" },
        .{ .real = 0.5, .imagined = 1.1, .refused_as = prefix ++ "critic.imagined_lambda" },
    };
    var checks: report.Checks = .{};
    for (cases, 0..) |case, case_index| {
        const critic: @FieldType(SuperTrackLearner, "critic") = .{
            .real_lambda = case.real,
            .imagined_lambda = case.imagined,
        };
        const learner: SuperTrackLearner = .{ .critic = critic };
        const refusal: []const u8 = superTrackProblem(prefix, learner) orelse "";
        const expected: []const u8 = case.refused_as orelse "";
        const as_expected: bool = if (expected.len == 0) refusal.len == 0 else startsWith(u8, refusal, expected);
        checks.holds(as_expected, "lambdas case {d}: expected '{s}', found '{s}'\n", .{
            case_index,
            expected,
            refusal,
        });
    }
    try checks.finish();
}

test "SuperTrackLog: the header and every line have the same columns, the device's numbers among them by name" {
    // The log is one definition - the line's fields - so the header's columns and a line's numbers must agree in count
    // and order, every device number a column of its own name, and no name twice.
    const header: []const u8 = SuperTrackLog.header;
    var names = splitScalar(u8, header[0 .. header.len - 1], ',');
    var seen_names: ArrayList([]const u8) = .empty;
    defer seen_names.deinit(testing_allocator);
    while (names.next()) |name| {
        for (seen_names.items) |earlier| {
            try expect(!eql(u8, earlier, name));
        }
        try seen_names.append(testing_allocator, name);
    }
    const header_columns: usize = seen_names.items.len;
    inline for (@typeInfo(latent_kit.DeviceStats).@"struct".field_names) |device_field_name| {
        try expect(indexOf(u8, header, device_field_name) != null);
    }
    var log: ArrayList(u8) = .empty;
    defer log.deinit(testing_allocator);
    try SuperTrackLog.appendLine(testing_allocator, &log, .{
        .round = 3,
        .training_minutes = 0.5,
        .steps_watched = 640,
        .failures = 2,
        .world_updates = 3,
        .policy_updates = 3,
        .pushes = 4,
        .push_mean_speed = 1.25,
        .device = .{ .world_model_loss = 0.125, .critic_value_error = 2.5 },
    });
    const line: []const u8 = log.items[0 .. log.items.len - 1];
    const line_columns: usize = std.mem.count(u8, line, ",") + 1;
    try expectEqual(header_columns, line_columns);
}

/// The number a log's `line` holds under the column `name` of its `header` - both without their line ends.
fn numberUnderColumn(
    header: []const u8,
    line: []const u8,
    name: []const u8,
) !f64 {
    var names = splitScalar(u8, header, ',');
    var values = splitScalar(u8, line, ',');
    while (names.next()) |column_name| {
        const value: []const u8 = values.next() orelse return error.LineShorterThanItsHeader;
        if (eql(u8, column_name, name)) {
            return parseFloat(f64, value);
        }
    }
    return error.NoSuchColumn;
}

test "RecoveryLog: a line has the header's columns, its numbers under their own, and reads back as written" {
    // A band of 4 pushes of 3 m/s to the left, every one lost, 3 of them fallen, 1 returned from and none not: 3
    // unresolved.
    var log: ArrayList(u8) = .empty;
    defer log.deinit(testing_allocator);
    const band: robot_track.RecoveryBand = .{
        .speed = 3,
        .direction = .left,
        .pushes = 4,
        .fell = 3,
        .lost = 4,
        .returned = 1,
        .return_steps_sum = 90,
        .step_seconds = 1.0 / 60.0,
        .return_fluid_steps = 90,
        .return_action_rate_sum = 216,
        .return_jerk_sum = 43200,
    };
    try RecoveryLog.appendLines(testing_allocator, &log, 7, 1.5, "dance", &.{band});
    const header: []const u8 = RecoveryLog.header[0 .. RecoveryLog.header.len - 1];
    const line: []const u8 = log.items[0 .. log.items.len - 1];
    try expectEqual(std.mem.count(u8, header, ","), std.mem.count(u8, line, ","));
    try expectEqual(@as(f64, 90), try numberUnderColumn(header, line, "return_fluid_steps"));
    try expectEqual(@as(f64, 216), try numberUnderColumn(header, line, "return_action_rate_sum"));
    try expectEqual(@as(f64, 43200), try numberUnderColumn(header, line, "return_jerk_sum"));
    try expectEqual(@as(f64, 3), try numberUnderColumn(header, line, "fell"));
    // Read back: the direction by its name, every count as written.
    const read_back: RecoveryLog.Line = RecoveryLog.parseLine(line) orelse return error.LineUnread;
    try expectEqual(robot_track.PushDirection.left, read_back.band.direction);
    try expectEqual(@as(usize, 3), read_back.band.fell);
    try expectEqual(@as(usize, 3), read_back.band.unresolved());
    try expectEqualStrings("dance", read_back.clip);
}

test "ReturnLog: every kind's line has the header's columns and reads back as written" {
    // One start of each kind: the twin back at its hold, a fallen start that never got up, one drifted 2 m to the left
    // that walked back, one blended into the get-up's frame 240 whose pose came back alone.
    const twin: robot_track.ReturnLine = .{
        .kind = .on_reference,
        .start_frame = 61,
        .followed_steps = 180,
        .step_seconds = 1.0 / 30.0,
        .back_steps = 15,
        .got_up_steps = 15,
        .pose_back_steps = 15,
        .place_back_steps = 15,
        .path_metres = 0.625,
        .straight_metres = 0.6,
        .jerk_steps = 178,
        .jerk_sum = 4096,
        .reference_jerk_sum = 2048,
    };
    var fallen: robot_track.ReturnLine = twin;
    fallen.kind = .fallen;
    fallen.lying_frame = 30;
    fallen.stayed_up = false;
    fallen.back_steps = 0;
    fallen.got_up_steps = 0;
    fallen.pose_back_steps = 0;
    fallen.place_back_steps = 0;
    var drifted: robot_track.ReturnLine = twin;
    drifted.kind = .drifted;
    drifted.drift_metres = 2;
    drifted.direction = .left;
    drifted.place_back_steps = 75;
    drifted.back_steps = 75;
    var blended: robot_track.ReturnLine = twin;
    blended.kind = .blended;
    blended.followed_steps = 90;
    blended.arriving_clip = 1;
    blended.arriving_frame = 240;
    blended.place_back_steps = 0;
    blended.back_steps = 0;
    const written = [_]robot_track.ReturnLine{ twin, fallen, drifted, blended };
    var log: ArrayList(u8) = .empty;
    defer log.deinit(testing_allocator);
    try ReturnLog.appendLines(testing_allocator, &log, 12, 2.5, "walk", &written);
    const header: []const u8 = ReturnLog.header[0 .. ReturnLog.header.len - 1];
    try expect(startsWith(u8, header, "batch,training_minutes,clip,kind,start_frame,drift_metres,direction"));
    var line_texts: std.mem.SplitIterator(u8, .scalar) = splitScalar(u8, log.items, '\n');
    for (written) |expected| {
        const line_text: []const u8 = line_texts.next() orelse return error.LineMissing;
        try expectEqual(std.mem.count(u8, header, ","), std.mem.count(u8, line_text, ","));
        const read_back: ReturnLog.Line =
            ReturnLog.parseLine(line_text, ReturnLog.fields_today) orelse return error.LineUnread;
        try expectEqual(@as(u64, 12), read_back.batch);
        try expectEqual(@as(f32, 2.5), read_back.training_minutes);
        try expectEqualStrings("walk", read_back.clip);
        try expectEqual(expected, read_back.line);
        const place_back_steps: f64 = try numberUnderColumn(header, line_text, "place_back_steps");
        try expectEqual(float64(expected.place_back_steps), place_back_steps);
    }
    // The header is no line.
    try expect(ReturnLog.parseLine(header, ReturnLog.fields_today) == null);
}

test "ReturnLog: a file written before a field was appended is read by its own header - the eighth night's own bytes" {
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    // THE EIGHTH NIGHT's CONTROL's returns.csv as the 5070 wrote it (Dec 3): its header and two of its lines, the
    // fields before `live_asked` and `live_given`, which came after the night's packing. Read by position with
    // today's two fields more, every one of its 1,950 lines was cut short and dropped, and the report said nothing.
    const night_header: []const u8 = "batch,training_minutes,clip,kind,start_frame,drift_metres,direction," ++
        "lying_frame,arriving_clip,arriving_frame,followed_steps,step_seconds,stayed_up,back_steps,got_up_steps," ++
        "pose_back_steps,place_back_steps,path_metres,straight_metres,jerk_steps,jerk_sum,reference_jerk_sum";
    const risen_on_its_own_lie: []const u8 = "11851,420.0299,get-up,fallen,1,0,ahead,269,0,0,360,0.016667,false," ++
        "253,253,30,148,0.23985419,0.14102858,358,5394731.5,1581045.1";
    const drifted_on_ways: []const u8 = "11851,420.0299,walk on ways,drifted,1,1,ahead,0,0,0,360,0.016667,true," ++
        "0,30,30,0,1.237058,0.14198491,358,1011871.9,752124.56";
    const fields_held: usize = ReturnLog.fieldsHeld(night_header) orelse return error.HeaderRefused;
    try expectEqual(ReturnLog.fields_today - 2, fields_held);
    const risen: ReturnLog.Line = ReturnLog.parseLine(risen_on_its_own_lie, fields_held) orelse return error.LineUnread;
    try expectEqualStrings("get-up", risen.clip);
    try expectEqual(robot_track.ReturnKind.fallen, risen.line.kind);
    try expectEqual(@as(u32, 269), risen.line.lying_frame);
    try expect(!risen.line.stayed_up);
    try expectEqual(@as(u32, 253), risen.line.back_steps);
    try expectEqual(@as(f32, 1581045.1), risen.line.reference_jerk_sum);
    // The fields the night did not write, at their defaults.
    try expectEqual(@as(u32, 0), risen.line.live_asked);
    try expectEqual(@as(u32, 0), risen.line.live_given);
    const drifted: ReturnLog.Line = ReturnLog.parseLine(drifted_on_ways, fields_held) orelse return error.LineUnread;
    try expectEqualStrings("walk on ways", drifted.clip);
    try expectEqual(robot_track.ReturnKind.drifted, drifted.line.kind);
    try expectEqual(@as(f32, 1), drifted.line.drift_metres);
    // A line is read by its own file's header, never by another's: the night's line under today's header is cut
    // short, and today's line under the night's header runs past it.
    try expect(ReturnLog.parseLine(risen_on_its_own_lie, ReturnLog.fields_today) == null);
    var today_lines: ArrayList(u8) = .empty;
    const default_line: robot_track.ReturnLine = .{};
    try ReturnLog.appendLines(arena, &today_lines, 12, 2.5, "walk", &.{default_line});
    const today_line: []const u8 = today_lines.items[0 .. today_lines.items.len - 1];
    try expect(ReturnLog.parseLine(today_line, fields_held) == null);
    // A header that is not the beginning of today's is refused: two columns swapped, a column's name cut, a header
    // a newer build wrote with a field more. Today's own holds every field.
    const header_today: []const u8 = ReturnLog.header[0 .. ReturnLog.header.len - 1];
    try expect(ReturnLog.fieldsHeld("batch,training_minutes,clip,start_frame,kind") == null);
    try expect(ReturnLog.fieldsHeld("batch,training_minutes,clip,ki") == null);
    try expect(ReturnLog.fieldsHeld(header_today ++ ",a_field_to_come") == null);
    try expectEqual(ReturnLog.fields_today, ReturnLog.fieldsHeld(header_today) orelse return error.HeaderRefused);
    // THE REPORT's READER, as it reads a run's file: the night's whole text, its lines read; a file it cannot place,
    // refused by name - never an empty probe.
    const night_text: []const u8 = night_header ++ "\n" ++ risen_on_its_own_lie ++ "\n" ++ drifted_on_ways ++ "\n";
    const night_lines: []const ReturnLog.Line = try ReportRun.readReturnLines(arena, night_text);
    try expectEqual(@as(usize, 2), night_lines.len);
    try expectEqual(@as(u32, 253), night_lines[0].line.got_up_steps);
    const swapped_text: []const u8 = "batch,training_minutes,clip,start_frame,kind\n1,0,dance,0,fallen\n";
    try expectError(error.ReturnsColumnsUnknown, ReportRun.readReturnLines(arena, swapped_text));
    try expectEqual(@as(usize, 0), (try ReportRun.readReturnLines(arena, "")).len);
}

test "RoundTimeLog: the idle share is the device's own measure, and a line's numbers stand under their columns" {
    // A ROUND OF ONE SECOND, as the course tells it. The host records the acting for 100 ms, waits in the books for
    // 300 ms while the device runs it, records the physics for 100 ms, and does its own work for the 500 ms left -
    // the device running the physics for the first 200 of them:
    //
    //     ms       0        100                   400       500             700              1,000
    //     host     | records |  waits in the books  | records |           its own work              |
    //     device   |  idle   |  acting 300 ms       |  idle   | physics 200 ms |       idle         |
    var clock: rbt.PhaseClock = .{};
    clock.begin(0);
    clock.enter(0, .acting);
    clock.enter(100, .books);
    clock.addWait(300);
    clock.enter(400, .physics);
    clock.enter(500, .other);
    clock.end(1000);
    const acting: usize = @backingInt(rbt.RoundPhase.acting);
    const books: usize = @backingInt(rbt.RoundPhase.books);
    const physics: usize = @backingInt(rbt.RoundPhase.physics);
    const other: usize = @backingInt(rbt.RoundPhase.other);
    var gpu_microseconds: [rbt.RoundPhase.count]f64 = @splat(0);
    var gpu_segments: [rbt.RoundPhase.count]u32 = @splat(0);
    gpu_microseconds[acting] = 300_000;
    gpu_segments[acting] = 9;
    gpu_microseconds[physics] = 200_000;
    gpu_segments[physics] = 1;
    const line: RoundTimeLog.Line = RoundTimeLog.lineOf(.{
        .round = 7,
        .training_minutes = 1.5,
        // 2026-11-23 17:38:05 UTC.
        .unix_seconds = 1_795_455_485,
        .between_rounds_ms = 12,
        // A round that shared the machine: 40 ms of its other work were the device's rest.
        .rested_ms = 40,
        .gpu_microseconds = gpu_microseconds,
        .gpu_segments = gpu_segments,
        // From the acting's first mark, at 100 ms, to the physics' last, at 700.
        .gpu_span_microseconds = 600_000,
        .clock = clock,
        .submissions = 10,
        .dispatches = 78,
        .untimed_dispatches = 3,
    });
    try expectEqual(@as(f32, 1000), line.wall_ms);
    try expectEqual(@as(f32, 500), line.gpu_busy_ms);
    try expectEqual(@as(f32, 300), line.host_wait_ms);
    try expectEqual(@as(f32, 600), line.gpu_span_ms);
    // THE IDLE SHARE: the device was in no segment for 500 of the 1,000 ms. The host's clock gives neither that nor
    // its complement: the host waited 300 ms - a share of 0.3, and 0.7 left.
    try expectApproxEqAbs(@as(f32, 0.5), line.gpu_idle_share, 1.0e-6);
    const acting_times: RoundTimeLog.PhaseTimes = .{ .gpu_ms = 300, .host_ms = 100, .wait_ms = 0, .segments = 9 };
    const books_times: RoundTimeLog.PhaseTimes = .{ .gpu_ms = 0, .host_ms = 300, .wait_ms = 300, .segments = 0 };
    const physics_times: RoundTimeLog.PhaseTimes = .{ .gpu_ms = 200, .host_ms = 100, .wait_ms = 0, .segments = 1 };
    const other_times: RoundTimeLog.PhaseTimes = .{ .gpu_ms = 0, .host_ms = 500, .wait_ms = 0, .segments = 0 };
    try expectEqual(acting_times, line.phases[acting]);
    try expectEqual(books_times, line.phases[books]);
    try expectEqual(physics_times, line.phases[physics]);
    try expectEqual(other_times, line.phases[other]);
    // The share's edges: a round of no time has none, and a device timed busier than the wall clock is not idle.
    try expectEqual(@as(f32, 0), RoundTimeLog.idleShare(0, 5));
    try expectEqual(@as(f32, 0), RoundTimeLog.idleShare(100, 101));
    try expectEqual(@as(f32, 0.25), RoundTimeLog.idleShare(100, 75));
    // THE FILE: as many columns in the line as in the header, and each number under its own name.
    var log: ArrayList(u8) = .empty;
    defer log.deinit(testing_allocator);
    try RoundTimeLog.appendLine(testing_allocator, &log, line);
    const header: []const u8 = RoundTimeLog.header[0 .. RoundTimeLog.header.len - 1];
    const line_text: []const u8 = log.items[0 .. log.items.len - 1];
    const header_columns: usize = std.mem.count(u8, header, ",") + 1;
    const columns_expected: usize = 13 + 4 * rbt.RoundPhase.count;
    try expectEqual(columns_expected, header_columns);
    try expectEqual(header_columns, std.mem.count(u8, line_text, ",") + 1);
    const Column = struct { name: []const u8, number: f64 };
    const columns = [_]Column{
        .{ .name = "round", .number = 7 },
        .{ .name = "training_minutes", .number = 1.5 },
        .{ .name = "unix_seconds", .number = 1_795_455_485 },
        .{ .name = "wall_ms", .number = 1000 },
        .{ .name = "between_rounds_ms", .number = 12 },
        .{ .name = "rested_ms", .number = 40 },
        .{ .name = "gpu_busy_ms", .number = 500 },
        .{ .name = "gpu_idle_share", .number = 0.5 },
        .{ .name = "gpu_span_ms", .number = 600 },
        .{ .name = "host_wait_ms", .number = 300 },
        .{ .name = "submissions", .number = 10 },
        .{ .name = "dispatches", .number = 78 },
        .{ .name = "untimed_dispatches", .number = 3 },
        .{ .name = "acting_gpu_ms", .number = 300 },
        .{ .name = "acting_host_ms", .number = 100 },
        .{ .name = "acting_segments", .number = 9 },
        .{ .name = "books_host_ms", .number = 300 },
        .{ .name = "books_wait_ms", .number = 300 },
        .{ .name = "physics_gpu_ms", .number = 200 },
        .{ .name = "physics_segments", .number = 1 },
        .{ .name = "other_host_ms", .number = 500 },
        .{ .name = "planner_segments", .number = 0 },
    };
    for (columns) |column| {
        try expectEqual(column.number, try numberUnderColumn(header, line_text, column.name));
    }
}

test "SlowRoundWatch: a round past twice the median of the rounds before it is slow - not before the median is set" {
    var watch: SlowRoundWatch = .{};
    // The median's first rounds are never judged, however long: the rounds after the warm-up are the slowest.
    try expect(watch.observe(9000) == null);
    for (1..watch.settings.least_rounds) |_| {
        try expect(watch.observe(1000) == null);
    }
    // Twenty rounds held: nineteen of 1,000 ms and one of 9,000 - a median of 1,000. Under twice it, not slow; past
    // it, slow, with the median it passed.
    try expect(watch.observe(1900) == null);
    const slow: SlowRoundWatch.Slow = watch.observe(2500) orelse return error.SlowRoundNotSeen;
    try expectEqual(@as(f32, 2500), slow.working_ms);
    try expectEqual(@as(f32, 1000), slow.median_ms);
    // A slowdown that lasts is said at its start: once half the rounds held are slow, the median is theirs.
    var slow_rounds_said: u32 = 0;
    for (0..SlowRoundWatch.rounds) |_| {
        if (watch.observe(3000) != null) {
            slow_rounds_said += 1;
        }
    }
    try expect(slow_rounds_said > 0 and slow_rounds_said < SlowRoundWatch.rounds / 2);
    try expect(watch.observe(3000) == null);
    // The ring holds the latest rounds alone: fifty rounds of 3,000 ms later, 1,000 ms is no longer the median.
    try expect(watch.observe(6100) != null);
}

test "KernelTimeLog: the kernels by their time on the device, the largest first, without those never dispatched" {
    // Four kernels of two pipes, in no order, one never dispatched: 10 ms between the three that ran.
    var entries = [_]KernelTimeLog.Entry{
        .{ .pipe = "simulator", .kernel = "dense_fwd", .dispatches = 4, .gpu_microseconds = 1000 },
        .{ .pipe = "simulator", .kernel = "broadphase", .dispatches = 0, .gpu_microseconds = 0 },
        .{ .pipe = "simulator", .kernel = "newton_solve", .dispatches = 2, .gpu_microseconds = 6000 },
        .{ .pipe = "learner", .kernel = "matmul", .dispatches = 8, .gpu_microseconds = 3000 },
    };
    var file: ArrayList(u8) = .empty;
    defer file.deinit(testing_allocator);
    try KernelTimeLog.write(testing_allocator, &file, &entries);
    const expected: []const u8 = "pipe,kernel,dispatches,gpu_ms,gpu_share\n" ++
        "simulator,newton_solve,2,6.000,0.6000\n" ++
        "learner,matmul,8,3.000,0.3000\n" ++
        "simulator,dense_fwd,4,1.000,0.1000\n";
    try expectEqualStrings(expected, file.items);
}

test "JudgeLog.superMimicSuccess: three judgements in a row, each with every clip completed and the mean at the bar" {
    // Two clips. Each judgement writes every clip's line of starts, then its whole line; only the whole lines count,
    // and the servo's (batch 0) never does. Normalised returns by judgement:
    //
    //     batch   dance/whole          get-up/whole          mean    succeeds   in a row
    //     0       1.00, completed      1.00, completed               the servo's: not counted
    //     3       0.90, completed      0.95, fell                    no         0
    //     4       1.00, completed      (no line)                     no         0
    //     5       0.80, completed      0.82, completed       0.81    no         0
    //     7       0.83, completed      0.85, completed       0.84    yes        1
    //     9       0.90, completed      0.90, completed       0.90    yes        2
    //     11      0.86, completed      0.84, fell                    no         0
    //     13      0.88, completed      0.86, completed       0.87    yes        1
    //     15      0.90, completed      0.88, completed       0.89    yes        2
    //     17      0.84, completed      0.84, completed       0.84    yes        3: THE SUCCESS
    //     19      0.95, completed      0.95, completed       0.95    yes        later
    const gpa: Allocator = testing_allocator;
    const scales: robot_track.SuperMimicScales = .{};
    const step_maximum: f64 = scales.maxStepTracking();
    const available_steps: usize = 300;
    const Whole = struct { batch: u64, clip: []const u8, normalised: f64, completed: bool };
    const wholes = [_]Whole{
        .{ .batch = 0, .clip = "dance", .normalised = 1.0, .completed = true },
        .{ .batch = 0, .clip = "get-up", .normalised = 1.0, .completed = true },
        .{ .batch = 3, .clip = "dance", .normalised = 0.9, .completed = true },
        .{ .batch = 3, .clip = "get-up", .normalised = 0.95, .completed = false },
        .{ .batch = 4, .clip = "dance", .normalised = 1.0, .completed = true },
        .{ .batch = 5, .clip = "dance", .normalised = 0.80, .completed = true },
        .{ .batch = 5, .clip = "get-up", .normalised = 0.82, .completed = true },
        .{ .batch = 7, .clip = "dance", .normalised = 0.83, .completed = true },
        .{ .batch = 7, .clip = "get-up", .normalised = 0.85, .completed = true },
        .{ .batch = 9, .clip = "dance", .normalised = 0.90, .completed = true },
        .{ .batch = 9, .clip = "get-up", .normalised = 0.90, .completed = true },
        .{ .batch = 11, .clip = "dance", .normalised = 0.86, .completed = true },
        .{ .batch = 11, .clip = "get-up", .normalised = 0.84, .completed = false },
        .{ .batch = 13, .clip = "dance", .normalised = 0.88, .completed = true },
        .{ .batch = 13, .clip = "get-up", .normalised = 0.86, .completed = true },
        .{ .batch = 15, .clip = "dance", .normalised = 0.90, .completed = true },
        .{ .batch = 15, .clip = "get-up", .normalised = 0.88, .completed = true },
        .{ .batch = 17, .clip = "dance", .normalised = 0.84, .completed = true },
        .{ .batch = 17, .clip = "get-up", .normalised = 0.84, .completed = true },
        .{ .batch = 19, .clip = "dance", .normalised = 0.95, .completed = true },
        .{ .batch = 19, .clip = "get-up", .normalised = 0.95, .completed = true },
    };
    var judgements: ArrayList(u8) = .empty;
    defer judgements.deinit(gpa);
    try judgements.appendSlice(gpa, JudgeLog.header);
    // Where the text ends after batch 15's judgement and after batch 17's, for histories that stop there.
    var length_through_batch_15: usize = 0;
    var length_through_the_success: usize = 0;
    for (wholes) |whole| {
        const minutes: f32 = float(whole.batch) * 2;
        // The clip's line of starts first - a perfect one, which must not count.
        const starts_judgement: robot_track.Judgement = .{
            .starts = 5,
            .failures = 0,
            .reached_end = 5,
            .watched_steps = 1500,
            .reward_sum = 0,
            .frame_time = 1.0 / 30.0,
            .super_mimic_return_sum = step_maximum * 1500,
            .super_mimic_available_steps = 1500,
        };
        try JudgeLog.appendLine(gpa, &judgements, whole.batch, whole.batch, minutes, whole.clip, starts_judgement);
        const whole_judgement: robot_track.Judgement = .{
            .starts = 1,
            .failures = if (whole.completed) 0 else 1,
            .reached_end = if (whole.completed) 1 else 0,
            .watched_steps = available_steps,
            .reward_sum = 0,
            .frame_time = 1.0 / 30.0,
            .super_mimic_return_sum = whole.normalised * step_maximum * float64(available_steps),
            .super_mimic_available_steps = available_steps,
        };
        var label_buffer: [32]u8 = undefined;
        const whole_label: []const u8 = try bufPrint(&label_buffer, "{s}/whole", .{whole.clip});
        try JudgeLog.appendLine(gpa, &judgements, whole.batch, whole.batch, minutes, whole_label, whole_judgement);
        if (whole.batch == 15) {
            length_through_batch_15 = judgements.items.len;
        }
        if (whole.batch == 17) {
            length_through_the_success = judgements.items.len;
        }
    }
    const labels = [_][]const u8{ "dance", "get-up" };
    const bar: JudgeLog.SuccessBar = .{};
    const success: JudgeLog.SuperMimicSuccess =
        JudgeLog.superMimicSuccess(judgements.items, &labels, scales, bar) orelse return error.NoSuccess;
    var checks: report.Checks = .{};
    checks.holds(success.batch == 17, "the success at batch {d}, 17 expected\n", .{success.batch});
    checks.holds(success.training_minutes == 34, "at {d} minutes, 34 expected\n", .{success.training_minutes});
    const mean_is_right: bool = @abs(success.mean_normalised_return - 0.84) <= 1e-5;
    checks.holds(mean_is_right, "a mean of {d}, 0.84 expected\n", .{success.mean_normalised_return});
    // Fewer in a row: the first success alone at batch 7, two in a row at batch 9.
    const SuccessCase = struct { labels: []const []const u8, bar: JudgeLog.SuccessBar, batch: u64 };
    const dance_only = [_][]const u8{"dance"};
    const cases = [_]SuccessCase{
        .{ .labels = &labels, .bar = .{ .judgements_in_a_row = 1 }, .batch = 7 },
        .{ .labels = &labels, .bar = .{ .judgements_in_a_row = 2 }, .batch = 9 },
        // One clip only: dance's first whole judgement past the servo completed at 0.9 - batch 3 - and every one of
        // its judgements after batch 5's succeeds: three in a row at batch 11.
        .{ .labels = &dance_only, .bar = .{ .judgements_in_a_row = 1 }, .batch = 3 },
        .{ .labels = &dance_only, .bar = .{}, .batch = 11 },
        // At the bar itself - the success's own mean - it still succeeds there.
        .{ .labels = &labels, .bar = .{ .normalised_return = success.mean_normalised_return }, .batch = 17 },
        // A low bar, 0.45: batch 4 - dance alone, 1.0 - would clear it as a mean over both clips; a judgement without
        // a clip's whole line cannot succeed, so batch 5 does, and three in a row end at batch 9.
        .{ .labels = &labels, .bar = .{ .normalised_return = 0.45, .judgements_in_a_row = 1 }, .batch = 5 },
        .{ .labels = &labels, .bar = .{ .normalised_return = 0.45 }, .batch = 9 },
    };
    for (cases) |case| {
        const found: ?JudgeLog.SuperMimicSuccess =
            JudgeLog.superMimicSuccess(judgements.items, case.labels, scales, case.bar);
        const found_batch: u64 = if (found) |found_success| found_success.batch else 0;
        checks.holds(found_batch == case.batch, "{d} clips, bar {d}, {d} in a row: batch {d}, {d} expected\n", .{
            case.labels.len,
            case.bar.normalised_return,
            case.bar.judgements_in_a_row,
            found_batch,
            case.batch,
        });
    }
    // A bar above every judgement's mean: none succeeds.
    const above_bar: JudgeLog.SuccessBar = .{ .normalised_return = 0.96, .judgements_in_a_row = 1 };
    const above: ?JudgeLog.SuperMimicSuccess =
        JudgeLog.superMimicSuccess(judgements.items, &labels, scales, above_bar);
    checks.holds(above == null, "a success above every mean\n", .{});
    // A history that ends with the success's judgement: decided at the text's end. One that ends at batch 15: two in a
    // row, not yet a success.
    const history_to_the_success: []const u8 = judgements.items[0..length_through_the_success];
    const last: ?JudgeLog.SuperMimicSuccess =
        JudgeLog.superMimicSuccess(history_to_the_success, &labels, scales, bar);
    const last_batch: u64 = if (last) |found| found.batch else 0;
    checks.holds(last_batch == 17, "a history ending at the success: batch {d}, 17 expected\n", .{last_batch});
    const history_to_batch_15: []const u8 = judgements.items[0..length_through_batch_15];
    const two_in_a_row: ?JudgeLog.SuperMimicSuccess =
        JudgeLog.superMimicSuccess(history_to_batch_15, &labels, scales, bar);
    checks.holds(two_in_a_row == null, "two judgements in a row taken for a success\n", .{});
    try checks.finish();
}

test "SuperTrackLog.numberAtRound: a column's number on a round's line, by the header's names" {
    const gpa: Allocator = testing_allocator;
    var log: ArrayList(u8) = .empty;
    defer log.deinit(gpa);
    try log.appendSlice(gpa, SuperTrackLog.header);
    const rounds = [_]u64{ 1, 2, 3 };
    for (rounds) |round| {
        try SuperTrackLog.appendLine(gpa, &log, .{
            .round = round,
            .training_minutes = float(round),
            .steps_watched = 100,
            .failures = 1,
            .world_updates = round,
            .policy_updates = round,
            .active_minutes = 0.75 * float(round),
        });
    }
    try expectEqual(@as(?f64, 1.5), SuperTrackLog.numberAtRound(log.items, "active_minutes", 2));
    try expectEqual(@as(?f64, 3), SuperTrackLog.numberAtRound(log.items, "training_minutes", 3));
    try expectEqual(@as(?f64, 2), SuperTrackLog.numberAtRound(log.items, "round", 2));
    try expectEqual(@as(?f64, null), SuperTrackLog.numberAtRound(log.items, "active_minutes", 4));
    try expectEqual(@as(?f64, null), SuperTrackLog.numberAtRound(log.items, "no_such_column", 2));
}

test "JudgeLog.collapsedClip: a clip once better than the servo, then no better three times running - and only that" {
    // Judgements of 10 failures each, their times set by the steps watched (60 steps a second): the servo keeps every
    // clip 1 s. The dance's policy starts below it (untrained - not a collapse), rises to 1.5 s, then falls to 0.8 s
    // three judgements running: collapsed. The get-up's never rises above the servo: not learning yet, but no
    // collapse. The walk's rises, then falls only twice: not yet.
    const Judged = struct {
        /// A judgement of 10 starts and 10 failures keeping the reference `seconds` on average.
        fn of(seconds: f32) robot_track.Judgement {
            const frame_time: f32 = 1.0 / 60.0;
            const watched_steps: usize = @round(seconds * 10 / frame_time);
            const judgement: robot_track.Judgement = .{
                .starts = 10,
                .failures = 10,
                .reached_end = 0,
                .watched_steps = watched_steps,
                .reward_sum = 0,
                .tracked_steps_squares = 0,
                .failed_starts_steps = 0,
                .tracked_share_sum = 0,
                .tracked_share_squares = 0,
                .frame_time = frame_time,
            };
            return judgement;
        }
    };
    var text: ArrayList(u8) = .empty;
    defer text.deinit(testing_allocator);
    const clips = [_][]const u8{ "dance", "get-up", "walk" };
    const histories = [_][]const f32{
        &.{ 0.5, 1.5, 0.8, 0.8, 0.8 },
        &.{ 0.5, 0.6, 0.7, 0.8, 0.9 },
        &.{ 1.5, 0.8, 0.8 },
    };
    for (clips) |clip| {
        try JudgeLog.appendLine(testing_allocator, &text, 0, 0, 0, clip, Judged.of(1.0));
    }
    for (clips, histories) |clip, history| {
        for (history, 1..) |seconds, judgement_index| {
            const batch: u64 = judgement_index * 100;
            try JudgeLog.appendLine(testing_allocator, &text, batch, batch, 0, clip, Judged.of(seconds));
        }
    }
    const collapsed: []const u8 = JudgeLog.collapsedClip(text.items, &clips, 3) orelse "";
    try expect(eql(u8, "dance", collapsed));
    // Only the get-up and the walk: neither has collapsed.
    const others = [_][]const u8{ "get-up", "walk" };
    try expectEqual(@as(?[]const u8, null), JudgeLog.collapsedClip(text.items, &others, 3));
}

test "RunFile.chosenOfName: the chosen get-ups' and rises' names read back, in the order they were kept" {
    var buffer: RunFile.NameBuffer = undefined;
    const getup: RunFile.ChosenFile = RunFile.chosenOfName(RunFile.chosenGetUpName(17, &buffer)).?;
    try expectEqual(@as(u32, 17), getup.index);
    try expect(!getup.is_rise);
    const rise: RunFile.ChosenFile = RunFile.chosenOfName(RunFile.chosenRiseName(17, &buffer)).?;
    try expectEqual(@as(u32, 17), rise.index);
    try expect(rise.is_rise);
    // A get-up's pair in order, then the next get-up's.
    try expect(getup.isBefore(rise));
    try expect(!rise.isBefore(getup));
    const next: RunFile.ChosenFile = RunFile.chosenOfName("chosen_getup_00018.bvh").?;
    try expect(rise.isBefore(next));
    // Any other name is no chosen file.
    const no_file: ?RunFile.ChosenFile = null;
    try expectEqual(no_file, RunFile.chosenOfName("chosen_getup_.bvh"));
    try expectEqual(no_file, RunFile.chosenOfName("chosen_rise_00017.zclip"));
    try expectEqual(no_file, RunFile.chosenOfName("chosen_rise_x0017.bvh"));
    try expectEqual(no_file, RunFile.chosenOfName("flow_getup_00.bvh"));
}

// ------------------------------------------------------------------------------------------------------------------
// THE GET-UP AT RUNTIME
// ------------------------------------------------------------------------------------------------------------------
//
// A run's kinematic flow kept for get-ups sampled while a body lies: beside the tracker in the trainer, which serves
// its own falls (`LiveGetUps`) and probes its returns by them, and beside the character the lab shows. Five parts,
// each built on the ones before:
//
//     the audit        a clip's measures - its feet's slip, its worst jump, its joints past their ranges - and the
//                      bars a get-up must pass, set by motion capture known to be trackable (`GetUpAudit`)
//     the baking       a sampled get-up, decoded, cut once its head is up, copied onto Geno, rested on the floor and
//                      audited (`GetUpBaking`, `getUpClipOfMotion`)
//     the kept flow    what sampling needs beside the flow's networks, measured once from the takes - the skeletons,
//                      the poses' and the space's statistics, the lies a rise is asked by, the audit's bars - and
//                      written into the run's folder, so that a reader needs neither the takes nor a pass of the
//                      networks over them (`KeptFlow`, its file `KeptFlowFile`)
//     the sampler      the flow's two networks laid on a pipe after whatever else it holds, sampling a batch of
//                      get-ups side by side from bodies' poses (`LiveFlow`)
//     the making       the host's half around the sampler: a body's start read, each sampled rollout made a
//                      candidate on Geno, and the best of a body's candidates given (`GetUpMaker`, `chooseGetUp`)

/// A CLIP's AUDIT AND ITS FEET BY THE JUDGE's RULE, summed over several clips: frames, the inverse kinematics' residual
/// summed over frames and its worst, the frames out of range and the worst excess, the sign flips, the worst jump; the
/// feet looked at, those down, and their horizontal speeds summed.
pub const ClipAuditSums = struct {
    frames: usize = 0,
    residual_sum: f64 = 0,
    residual_worst: f32 = 0,
    range_excess_frames: u64 = 0,
    range_worst_excess: f32 = 0,
    sign_flips: u64 = 0,
    jump_worst: f32 = 0,
    feet: u64 = 0,
    feet_down: u64 = 0,
    slip_speed_sum: f64 = 0,

    /// One clip's audit added.
    pub fn addAudit(sums: *ClipAuditSums, audit: dance.ClipAudit) void {
        sums.frames += audit.frames;
        sums.residual_sum += @as(f64, audit.residual_mean) * float64(audit.frames);
        sums.residual_worst = @max(sums.residual_worst, audit.residual_worst);
        sums.range_excess_frames += audit.range_excess_frames;
        sums.range_worst_excess = @max(sums.range_worst_excess, audit.range_worst_excess);
        sums.sign_flips += audit.sign_flips;
        sums.jump_worst = @max(sums.jump_worst, audit.jump_worst);
    }

    /// Another's sums added to these.
    pub fn addSums(sums: *ClipAuditSums, other: ClipAuditSums) void {
        sums.frames += other.frames;
        sums.residual_sum += other.residual_sum;
        sums.residual_worst = @max(sums.residual_worst, other.residual_worst);
        sums.range_excess_frames += other.range_excess_frames;
        sums.range_worst_excess = @max(sums.range_worst_excess, other.range_worst_excess);
        sums.sign_flips += other.sign_flips;
        sums.jump_worst = @max(sums.jump_worst, other.jump_worst);
        sums.feet += other.feet;
        sums.feet_down += other.feet_down;
        sums.slip_speed_sum += other.slip_speed_sum;
    }

    /// The line of `FlowClipsLog` these sums make, named `name`, onto `lines`.
    pub fn appendLine(
        sums: ClipAuditSums,
        gpa: Allocator,
        lines: *ArrayList(u8),
        name: []const u8,
    ) !void {
        const centimetres: f64 = 100;
        const degrees: f64 = 180.0 / pi;
        const residual_mean: f64 = sums.residual_sum / float64(@max(sums.frames, 1));
        const slip: f64 = sums.slip_speed_sum / float64(@max(sums.feet_down, 1));
        const down_share: f64 = float64(sums.feet_down) / float64(@max(sums.feet, 1));
        const line: []u8 = try allocPrint(gpa, "{s},{d},{d:.3},{d:.3},{d},{d:.2},{d},{d:.2},{d:.3},{d:.3}\n", .{
            name,
            sums.frames,
            centimetres * residual_mean,
            centimetres * sums.residual_worst,
            sums.range_excess_frames,
            degrees * sums.range_worst_excess,
            sums.sign_flips,
            degrees * sums.jump_worst,
            centimetres * slip,
            down_share,
        });
        defer gpa.free(line);
        try lines.appendSlice(gpa, line);
    }
};

/// A CLIP's FEET BY THE JUDGE's RULE (`robot_track.measureQuality`'s half for the reference), added into `sums`: every
/// frame of `clip` placed on the robot as a fleet places its reference (`robot_track.Fleet.referenceStateInto`: its
/// joints, their velocities from the frame before, forward kinematics), each foot body (`feet`) whose lowest point is
/// under the rule's height counted down and its horizontal speed summed - the slip a policy following the clip exactly
/// would have. `d` and `state` the caller's scratch.
pub fn addClipFeet(
    sums: *ClipAuditSums,
    m: *const rbt.Model,
    d: *rbt.Data,
    state: *robot_track.State,
    clip: *const dance.Clip,
    feet: []const bool,
    rule: robot_track.QualityRule,
) void {
    const root_len: usize = clip.nq - m.coordinate_count;
    for (0..clip.frame_count) |frame| {
        const previous: usize = if (frame == 0) 0 else frame - 1;
        const pose: []const f32 = clip.pose(frame)[root_len..];
        @memcpy(d.joint_positions, pose);
        rbt.differentiatePos(m, d.joint_velocities, clip.pose(previous)[root_len..], pose, clip.frame_time);
        d.stage = .stale;
        rbt.forward(m, d);
        robot_track.stateOf(m, d, state);
        for (feet, 0..) |is_foot, body| {
            if (!is_foot) {
                continue;
            }
            sums.feet += 1;
            if (state.lowest[body] >= rule.contact_height) {
                continue;
            }
            const velocity: Vec = state.velocities[body];
            sums.feet_down += 1;
            sums.slip_speed_sum += @sqrt(velocity[0] * velocity[0] + velocity[1] * velocity[1]);
        }
    }
}

/// THE AUDIT A GET-UP PASSES TO BE A WAY (`FlowReference.getup_audit_slack`): three of the clips' audit's measures
/// (`ClipAuditSums`), each bar the worst of motion capture known to be trackable - the trainer's, the minute's own
/// clips and their mirror images, the motion capture the tracker learns from - times the slack (`ofClips`):
///
///     slip    the feet's mean horizontal speed while down, by the judge's rule (`addClipFeet`): skating feet
///     jump    the largest change of one joint between two frames (`dance.ClipAudit.jump_worst`): a snapping joint
///     range   the hinge-frames past their range, per frame (`dance.ClipAudit.range_excess_frames`): a joint bent
///             past its stop - none in the motion capture, so none in a way
///
/// A way is a reference the tracker is taught to follow from where a body lies; a get-up past one of the bars asks it
/// for what the motion capture never does, and the tracker would learn to skate, to snap or to strain at a stop
/// (`refusalOf`). The copy's gap is left out (`dance.ClipAudit.residual_mean`): the copy's rotations are exact
/// (`robot_geno.copyClip`), and its gap is the takes' skeleton against Geno's bones, much the same for any motion
/// copied - nothing a get-up asks.
pub const GetUpAudit = struct {
    slip_speed: f64,
    jump: f32,
    range_share: f64,

    /// The measure that refused a get-up.
    pub const Refusal = enum(u8) {
        slip,
        jump,
        range,

        pub const count: usize = @typeInfo(Refusal).@"enum".field_names.len;
    };

    /// The three measures of one clip's audit.
    pub fn ofSums(sums: ClipAuditSums) GetUpAudit {
        const measures: GetUpAudit = .{
            .slip_speed = sums.slip_speed_sum / float64(@max(sums.feet_down, 1)),
            .jump = sums.jump_worst,
            .range_share = float64(sums.range_excess_frames) / float64(@max(sums.frames, 1)),
        };
        return measures;
    }

    /// THE BARS: each measure's worst over `clips` on `imported`'s robot, times `slack` - the trainer's are the
    /// minute's own clips and their mirror images. Each clip's feet are its contact-exempt bodies' complement as
    /// Geno's task names them (`robot_geno.tracking_task`), read by the judge's rule. Scratch from `gpa`, freed before
    /// the return.
    pub fn ofClips(
        gpa: Allocator,
        imported: *const robot_mjcf.Imported,
        clips: []const *const dance.Clip,
        slack: f32,
    ) !GetUpAudit {
        const model: *const rbt.Model = &imported.model;
        var scratch_data: rbt.Data = try .init(gpa, model);
        defer scratch_data.deinit();
        var scratch_state: robot_track.State = try .init(gpa, model.body_count);
        defer scratch_state.deinit(gpa);
        const contact_exempt: []const []const u8 = geno.tracking_task.contact_exempt;
        const feet: []bool = try robot_track.contactExemptMask(gpa, model.body_count, contact_exempt, imported.names);
        defer gpa.free(feet);
        const rule: robot_track.QualityRule = .{};
        var worst: GetUpAudit = .{ .slip_speed = 0, .jump = 0, .range_share = 0 };
        for (clips) |clip| {
            var sums: ClipAuditSums = .{};
            sums.addAudit(dance.auditClip(model, clip));
            addClipFeet(&sums, model, &scratch_data, &scratch_state, clip, feet, rule);
            const measures: GetUpAudit = .ofSums(sums);
            worst.slip_speed = @max(worst.slip_speed, measures.slip_speed);
            worst.jump = @max(worst.jump, measures.jump);
            worst.range_share = @max(worst.range_share, measures.range_share);
        }
        const wide_slack: f64 = slack;
        const bars: GetUpAudit = .{
            .slip_speed = wide_slack * worst.slip_speed,
            .jump = slack * worst.jump,
            .range_share = wide_slack * worst.range_share,
        };
        return bars;
    }

    /// HOW CLOSE A CLIP COMES TO THE BARS: the largest of its three measures' shares of their bars (`ofSums`) - 0 for
    /// feet that never slip, joints that never jump and none past its range; 1 at a bar. A bar of 0 (the motion
    /// capture's range: none past its stops) counts a measure of 0 as none of it, and any other as past it. What ranks
    /// a body's candidate get-ups (`chooseGetUp`): the one furthest inside every bar asks least of a tracker by the
    /// measures that say what a tracker cannot follow.
    pub fn barShare(bars: GetUpAudit, sums: ClipAuditSums) f64 {
        const measures: GetUpAudit = .ofSums(sums);
        const slip_share: f64 = shareOfBar(measures.slip_speed, bars.slip_speed);
        const jump_share: f64 = shareOfBar(measures.jump, bars.jump);
        const range_share: f64 = shareOfBar(measures.range_share, bars.range_share);
        return @max(slip_share, @max(jump_share, range_share));
    }

    /// One measure's share of its bar: 0 for none of it, past 1 for any of it under a bar of 0.
    fn shareOfBar(measure: f64, bar: f64) f64 {
        if (measure <= 0) {
            return 0;
        }
        if (bar <= 0) {
            return 2;
        }
        return measure / bar;
    }

    /// The first of a clip's measures (`ofSums`) past its bar - the slip, the jump, the range, in that order - or null
    /// where the clip passes.
    pub fn refusalOf(bars: GetUpAudit, sums: ClipAuditSums) ?Refusal {
        const measures: GetUpAudit = .ofSums(sums);
        if (measures.slip_speed > bars.slip_speed) {
            return .slip;
        }
        if (measures.jump > bars.jump) {
            return .jump;
        }
        if (measures.range_share > bars.range_share) {
            return .range;
        }
        return null;
    }
};

/// GET-UPS MADE CLIPS ON GENO (`getUpClipOfMotion`): Geno and his bind pose, the display a get-up's motion is decoded
/// with (the smoothing, the feet), the takes' skeleton a capture is written on, the seconds a get-up is held once its
/// head is up, the audit's bars (`GetUpAudit`) and the refusals so far by measure, a body's data, state and feet to
/// rest a clip on the floor and audit it with, and - for a caller that keeps what it bakes - the clips made so far
/// with their labels. Memory: the lists, the scratch and the bind pose with the `gpa` given to `init`, freed by
/// `deinit`, with every clip still in the lists; `imported` and the skeleton are the caller's and outlive it.
pub const GetUpBaking = struct {
    imported: *const robot_mjcf.Imported,
    bind: geno.Posed,
    display: character_flow_kit.PoseDisplay,
    take_skeleton: character_flow.Skeleton,
    hold_seconds: f32,
    audit: GetUpAudit,
    refusals: [GetUpAudit.Refusal.count]u32,
    /// The measure that refused the last get-up made (`getUpClipOfMotion`), null where it passed.
    last_refusal: ?GetUpAudit.Refusal = null,
    scratch_data: rbt.Data,
    scratch_state: robot_track.State,
    feet: []bool,
    clips: ArrayList(dance.Clip),
    labels: ArrayList([]const u8),

    /// A baking with no get-up yet, against the bars `audit`.
    pub fn init(
        gpa: Allocator,
        imported: *const robot_mjcf.Imported,
        display: character_flow_kit.PoseDisplay,
        take_skeleton: character_flow.Skeleton,
        hold_seconds: f32,
        audit: GetUpAudit,
    ) !GetUpBaking {
        const model: *const rbt.Model = &imported.model;
        var bind: geno.Posed = try geno.readPose(gpa, geno.bind_bvh);
        errdefer bind.deinit(gpa);
        var scratch_data: rbt.Data = try .init(gpa, model);
        errdefer scratch_data.deinit();
        var scratch_state: robot_track.State = try .init(gpa, model.body_count);
        errdefer scratch_state.deinit(gpa);
        const contact_exempt: []const []const u8 = geno.tracking_task.contact_exempt;
        const feet: []bool = try robot_track.contactExemptMask(gpa, model.body_count, contact_exempt, imported.names);
        errdefer gpa.free(feet);
        const baking: GetUpBaking = .{
            .imported = imported,
            .bind = bind,
            .display = display,
            .take_skeleton = take_skeleton,
            .hold_seconds = hold_seconds,
            .audit = audit,
            .refusals = @splat(0),
            .scratch_data = scratch_data,
            .scratch_state = scratch_state,
            .feet = feet,
            .clips = .empty,
            .labels = .empty,
        };
        return baking;
    }

    /// The get-ups the audit refused, of `refusal`.
    pub fn refusedBy(self: *const GetUpBaking, refusal: GetUpAudit.Refusal) u32 {
        return self.refusals[@backingInt(refusal)];
    }

    pub fn deinit(self: *GetUpBaking, gpa: Allocator) void {
        for (self.clips.items) |*clip| {
            clip.deinit();
        }
        for (self.labels.items) |label| {
            gpa.free(label);
        }
        self.clips.deinit(gpa);
        self.labels.deinit(gpa);
        gpa.free(self.feet);
        self.scratch_state.deinit(gpa);
        self.scratch_data.deinit();
        self.bind.deinit(gpa);
        self.* = undefined;
    }
};

/// A GET-UP MADE A CLIP ON GENO (`getUpClipOfMotion`): the clip, the capture of the takes' skeleton it was copied
/// from, and how close its audit came to the bars (`GetUpAudit.barShare`). The clip and the capture the caller's,
/// freed by `deinit` - or the clip moved out first, its owner then the one it went to.
pub const GetUpClip = struct {
    clip: dance.Clip,
    capture: codecs.bvh.Data,
    bar_share: f64,

    pub fn deinit(made: *GetUpClip) void {
        made.capture.deinit();
        made.clip.deinit();
        made.* = undefined;
    }
};

/// A GET-UP's FRAMES UP TO ITS HOLD: `motion`'s own frames - a view of them, nothing copied - from its first to
/// `hold_seconds` after its head rose (`rise_seconds` in), or its last where it ends sooner: what a clip of it keeps
/// (`getUpClipOfMotion`) and what its cheap reading reads (`GetUpMaker.screenOfRollout`).
pub fn cutAfterRise(
    motion: character_flow.Motion,
    rise_seconds: f32,
    hold_seconds: f32,
) character_flow.Motion {
    const frame_seconds: f32 = motion.frame_seconds;
    const bone_count: usize = motion.bone_count;
    const rise_frame: usize = @round(rise_seconds / frame_seconds);
    const hold_frames: usize = @round(hold_seconds / frame_seconds);
    const cut_frames: usize = @min(motion.frame_count, rise_frame + hold_frames + 1);
    const cut_bones: usize = cut_frames * bone_count;
    const cut: character_flow.Motion = .{
        .bone_count = bone_count,
        .frame_count = cut_frames,
        .frame_seconds = frame_seconds,
        .local_positions = motion.local_positions[0..cut_bones],
        .local_rotations = motion.local_rotations[0..cut_bones],
        .contacts = motion.contacts[0..cut_frames],
    };
    return cut;
}

/// A DECODED GET-UP MADE A CLIP ON GENO (`GetUpBaking`): `motion` - a get-up decoded with the baking's display
/// (`character_flow_kit.decodePoseRollout`: the smoothing, the feet locked) whose head rose `rise_seconds` in - cut
/// `hold_seconds` after the rise, written as a capture of the takes' skeleton (`character_flow.captureOfMotion`),
/// copied onto Geno from his bind pose (`robot_geno.copyClip`) and rested on the floor (`robot_geno.restClipOnFloor`),
/// then audited (`GetUpAudit`): one past a bar is counted among the baking's refusals, and null; one within them is
/// the clip and its capture, the caller's. Scratch from `gpa`, freed before the return.
pub fn getUpClipOfMotion(
    gpa: Allocator,
    baking: *GetUpBaking,
    motion: character_flow.Motion,
    rise_seconds: f32,
) !?GetUpClip {
    const cut: character_flow.Motion = cutAfterRise(motion, rise_seconds, baking.hold_seconds);
    var capture: codecs.bvh.Data = try character_flow.captureOfMotion(gpa, baking.take_skeleton, cut);
    errdefer capture.deinit();
    const model: *const rbt.Model = &baking.imported.model;
    var clip: dance.Clip = try geno.copyClip(gpa, baking.imported, baking.bind, capture);
    errdefer clip.deinit();
    const floor_clearance: f32 = 0.001;
    _ = geno.restClipOnFloor(model, &baking.scratch_data, &clip, floor_clearance);
    // The audit on Geno, as the rollouts': a get-up past a bar is no way.
    var sums: ClipAuditSums = .{};
    sums.addAudit(dance.auditClip(model, &clip));
    const rule: robot_track.QualityRule = .{};
    addClipFeet(&sums, model, &baking.scratch_data, &baking.scratch_state, &clip, baking.feet, rule);
    baking.last_refusal = baking.audit.refusalOf(sums);
    if (baking.last_refusal) |refusal| {
        baking.refusals[@backingInt(refusal)] += 1;
        clip.deinit();
        capture.deinit();
        return null;
    }
    const made: GetUpClip = .{ .clip = clip, .capture = capture, .bar_share = baking.audit.barShare(sums) };
    return made;
}

/// THE BLOCKS OF A FLOW's FILE (`RunFile.flow_networks`, `kit_mlp.NetworkFile`), by name. In the frame latent: the
/// pose autoencoder's two networks, the encoder's weights then the decoder's (`PoseAutoencoder.weightShape`), and the
/// flow's (`KinematicFlow.weightShape`). In the chunk code: the chunk autoencoder's two
/// (`ChunkAutoencoder.weightShape`) and the code flow's (`ChunkCodeFlow.weightShape`) - names of their own, so a file
/// of one space read for the other is refused for the block it lacks.
pub const FlowBlockNames = struct {
    autoencoder: []const u8 = "autoencoder",
    flow: []const u8 = "flow",
    chunk_autoencoder: []const u8 = "chunk_autoencoder",
    code_flow: []const u8 = "code_flow",
};

/// THE NOISE A CHOSEN GET-UP WAS SAMPLED UNDER (`RunFile.chosenNoiseName`), kept beside its pair for a refit paired
/// (`ChosenTakes.paired`): the chunk code flow's noise for each of the get-up's chunks, N(0, I) before the code's
/// spreads as the sampler drew it (`character_flow_kit.ChunkCodeFlow.drawRolloutNoise`), chunk after chunk; and the
/// seconds from the body's rise's first pose to the get-up's first frame - the past its rise begins with. As a file
/// (`kit_mlp.NetworkFile`), two blocks: the noise, shaped by the code's width and the chunk's frames it was drawn for,
/// as many chunks as the get-up's; the start, one number. A refit whose flow draws another code or chunk refuses it.
/// The noise with the `gpa` given to `decode`, freed by `deinit`.
pub const ChosenNoise = struct {
    noise: []f32,
    start_seconds: f32,

    pub const noise_block: []const u8 = "getup_noise";
    pub const start_block: []const u8 = "getup_start";

    /// The file's bytes for `noise` - whole chunks of `code_width` numbers, drawn for chunks of `chunk_frames` frames -
    /// and `start_seconds`. Memory: with `gpa`, the caller's.
    pub fn encode(
        gpa: Allocator,
        noise: []const f32,
        code_width: u32,
        chunk_frames: u32,
        start_seconds: f32,
    ) ![]u8 {
        assertf(code_width > 0 and noise.len % code_width == 0, @src(), "{d} numbers in chunks of {d}", .{
            noise.len,
            code_width,
        });
        const noise_shape = [2]u32{ code_width, chunk_frames };
        const start_shape = [1]u32{1};
        const start = [1]f32{start_seconds};
        const blocks = [2]kit_mlp.NetworkFile.Block{
            .{ .name = noise_block, .shape = &noise_shape, .numbers = noise },
            .{ .name = start_block, .shape = &start_shape, .numbers = &start },
        };
        return kit_mlp.NetworkFile.encode(gpa, &blocks);
    }

    /// The noise and the start read from a file's `bytes`, where its noise was drawn for a code of `code_width` and
    /// chunks of `chunk_frames`; the file's error otherwise (`kit_mlp.NetworkFile.ReadError`) - a noise of another code
    /// or chunk refused as another shape. Memory: the noise with `gpa`, freed by `deinit`.
    pub fn decode(
        gpa: Allocator,
        bytes: []const u8,
        code_width: u32,
        chunk_frames: u32,
    ) !ChosenNoise {
        const NetworkFile = kit_mlp.NetworkFile;
        const noise_shape = [2]u32{ code_width, chunk_frames };
        const noise_count: usize = try NetworkFile.blockNumberCount(bytes, noise_block, &noise_shape);
        if (noise_count == 0 or noise_count % code_width != 0) {
            return error.BlockShapeDiffers;
        }
        const noise: []f32 = try gpa.alloc(f32, noise_count);
        errdefer gpa.free(noise);
        try NetworkFile.readBlock(bytes, noise_block, &noise_shape, noise);
        var start: [1]f32 = undefined;
        const start_shape = [1]u32{1};
        try NetworkFile.readBlock(bytes, start_block, &start_shape, &start);
        const chosen_noise: ChosenNoise = .{ .noise = noise, .start_seconds = start[0] };
        return chosen_noise;
    }

    pub fn deinit(chosen_noise: *ChosenNoise, gpa: Allocator) void {
        gpa.free(chosen_noise.noise);
        chosen_noise.* = undefined;
    }

    /// The chunks the noise holds, `code_width` numbers each.
    pub fn chunkCount(chosen_noise: ChosenNoise, code_width: u32) usize {
        return chosen_noise.noise.len / code_width;
    }
};

test "ChosenNoise: named beside its pair and no take, read back as written - for its own code and chunk alone" {
    var buffer: RunFile.NameBuffer = undefined;
    const noise_name: []const u8 = RunFile.chosenNoiseName(42, &buffer);
    try expectEqualStrings("chosen_noise_00042.znet", noise_name);
    try expect(RunFile.chosenOfName(noise_name) == null);
    const gpa: Allocator = testing_allocator;
    const noise = [6]f32{ 0.5, -1.25, 2, 0.125, -0.75, 1.5 };
    const bytes: []u8 = try ChosenNoise.encode(gpa, &noise, 2, 8, 1.75);
    defer gpa.free(bytes);
    var read: ChosenNoise = try .decode(gpa, bytes, 2, 8);
    defer read.deinit(gpa);
    try expectEqualSlices(f32, &noise, read.noise);
    try expectEqual(@as(f32, 1.75), read.start_seconds);
    try expectEqual(@as(usize, 3), read.chunkCount(2));
    try expectError(error.BlockShapeDiffers, ChosenNoise.decode(gpa, bytes, 3, 8));
    try expectError(error.BlockShapeDiffers, ChosenNoise.decode(gpa, bytes, 2, 6));
}

/// THE KEPT FLOW's NETWORKS (`KeptFlow`), in the space the recipe names (`FlowReference.space`): both networks' weights
/// as the run's flow file holds them (`RunFile.flow_networks`) - the pose autoencoder's then the flow's (the frame
/// latent), or the chunk autoencoder's then the code flow's (the chunk code) - and the statistics of the space the flow
/// draws in (`character_flow_kit.LatentStatistics`). In the frame latent, every frame's latent: a body's pose, encoded,
/// is normalised by them into a start, and they give the flow its spreads and bounds. In the chunk code, every window's
/// code at the data's speed: a drawn code is un-normalised by them before the decoder reads it, and they give the flow
/// its spreads and bounds - while a body's pose is the start itself, never encoded. Memory: each with the `gpa` given
/// to `deinit`.
pub const KeptNetworks = struct {
    autoencoder_weights: []f32,
    flow_weights: []f32,
    space_statistics: character_flow_kit.LatentStatistics,

    pub fn deinit(networks: *KeptNetworks, gpa: Allocator) void {
        networks.space_statistics.deinit(gpa);
        gpa.free(networks.flow_weights);
        gpa.free(networks.autoencoder_weights);
        networks.* = undefined;
    }
};

/// THE KEPT FLOW's FILE (`RunFile.kept_flow`, `KeptFlow.encodeFile`), ZON: the two skeletons, a joint's name, parent
/// and offset each; the poses' statistics, a number each of the pose vector, and the reference positions, a point a
/// bone; the space's statistics, a number each of a latent or a code; the standing head; the trial lies; the rise's
/// lies - the projection onto the takes' leading axes, the risen lying frames' points in it and their readings - and
/// the audit's bars. Points are written as three numbers: what the host holds as four with a zero, the file holds as
/// the three that mean something.
pub const KeptFlowFile = struct {
    take_skeleton: SkeletonRecord,
    prepared_skeleton: SkeletonRecord,
    pose: PoseRecord,
    space: SpaceRecord,
    standing_head: f32,
    trial_poses: []const f32,
    trial_rises: []const f32,
    rise_lies: RiseLiesRecord,
    audit: GetUpAudit,

    /// Points of the host's four numbers as the file's three, in `arena`.
    pub fn pointsOf(arena: Allocator, points: []const Vec) ![]const [3]f32 {
        const written: [][3]f32 = try arena.alloc([3]f32, points.len);
        for (written, points) |*point, host_point| {
            point.* = .{ host_point[0], host_point[1], host_point[2] };
        }
        return written;
    }

    /// A skeleton's joints: each one's name, its parent (-1 for the root) and its offset from its parent, in metres.
    pub const SkeletonRecord = struct {
        names: []const []const u8,
        parents: []const i32,
        offsets: []const [3]f32,

        /// `skeleton`'s joints as the file writes them, in `arena`.
        pub fn ofSkeleton(arena: Allocator, skeleton: character_flow.Skeleton) !SkeletonRecord {
            const record: SkeletonRecord = .{
                .names = skeleton.names,
                .parents = skeleton.parents,
                .offsets = try pointsOf(arena, skeleton.offsets),
            };
            return record;
        }

        /// The skeleton again, every name and list with `gpa`, freed by `Skeleton.deinit`.
        pub fn toSkeleton(record: SkeletonRecord, gpa: Allocator) !character_flow.Skeleton {
            const joint_count: usize = record.names.len;
            const is_whole: bool = record.parents.len == joint_count and record.offsets.len == joint_count;
            if (!is_whole) {
                return error.KeptFlowSkeletonUneven;
            }
            const names: [][]const u8 = try gpa.alloc([]const u8, joint_count);
            var names_made: usize = 0;
            errdefer {
                for (names[0..names_made]) |name| {
                    gpa.free(name);
                }
                gpa.free(names);
            }
            for (names, record.names) |*name, recorded_name| {
                name.* = try gpa.dupe(u8, recorded_name);
                names_made += 1;
            }
            const parents: []i32 = try gpa.dupe(i32, record.parents);
            errdefer gpa.free(parents);
            const offsets: []Vec = try gpa.alloc(Vec, joint_count);
            for (offsets, record.offsets) |*offset, point| {
                offset.* = vec(point[0], point[1], point[2]);
            }
            const made: character_flow.Skeleton = .{ .names = names, .parents = parents, .offsets = offsets };
            return made;
        }
    };

    /// The poses' statistics, a number each of the pose vector, and the reference positions, a point a bone.
    pub const PoseRecord = struct {
        frame_seconds: f32,
        offsets: []const f32,
        scales: []const f32,
        spreads: []const f32,
        lowest: []const f32,
        highest: []const f32,
        reference_positions: []const [3]f32,

        /// The statistics again, their layout `prepared_skeleton`'s, every list with `gpa`, freed by
        /// `PoseStatistics.deinit`.
        pub fn statistics(
            record: PoseRecord,
            gpa: Allocator,
            prepared_skeleton: character_flow.Skeleton,
        ) !character_flow.PoseStatistics {
            const layout: character_flow.PoseLayout = .ofSkeleton(prepared_skeleton);
            const width: usize = layout.width();
            const lists_fit: bool = record.offsets.len == width and record.scales.len == width and
                record.spreads.len == width and record.lowest.len == width and record.highest.len == width and
                record.reference_positions.len == layout.bone_count;
            if (!lists_fit) {
                return error.KeptFlowPoseUneven;
            }
            const offsets: []f32 = try gpa.dupe(f32, record.offsets);
            errdefer gpa.free(offsets);
            const scales: []f32 = try gpa.dupe(f32, record.scales);
            errdefer gpa.free(scales);
            const spreads: []f32 = try gpa.dupe(f32, record.spreads);
            errdefer gpa.free(spreads);
            const lowest: []f32 = try gpa.dupe(f32, record.lowest);
            errdefer gpa.free(lowest);
            const highest: []f32 = try gpa.dupe(f32, record.highest);
            errdefer gpa.free(highest);
            const reference_positions: []Vec = try gpa.alloc(Vec, layout.bone_count);
            for (reference_positions, record.reference_positions) |*position, point| {
                position.* = vec(point[0], point[1], point[2]);
            }
            const made: character_flow.PoseStatistics = .{
                .layout = layout,
                .frame_seconds = record.frame_seconds,
                .offsets = offsets,
                .scales = scales,
                .spreads = spreads,
                .lowest = lowest,
                .highest = highest,
                .reference_positions = reference_positions,
            };
            return made;
        }
    };

    /// The statistics of the space the flow draws in, a number each of a latent or a code, and how many were measured.
    pub const SpaceRecord = struct {
        width: usize,
        frame_count: usize,
        offsets: []const f32,
        scales: []const f32,
        spreads: []const f32,
        lowest: []const f32,
        highest: []const f32,

        /// The statistics again, every list with `gpa`; the frames' normalised latents, which no sampler reads, none.
        pub fn statistics(record: SpaceRecord, gpa: Allocator) !character_flow_kit.LatentStatistics {
            const width: usize = record.width;
            const lists_fit: bool = record.offsets.len == width and record.scales.len == width and
                record.spreads.len == width and record.lowest.len == width and record.highest.len == width;
            if (!lists_fit or width == 0) {
                return error.KeptFlowSpaceUneven;
            }
            const offsets: []f32 = try gpa.dupe(f32, record.offsets);
            errdefer gpa.free(offsets);
            const scales: []f32 = try gpa.dupe(f32, record.scales);
            errdefer gpa.free(scales);
            const spreads: []f32 = try gpa.dupe(f32, record.spreads);
            errdefer gpa.free(spreads);
            const lowest: []f32 = try gpa.dupe(f32, record.lowest);
            errdefer gpa.free(lowest);
            const highest: []f32 = try gpa.dupe(f32, record.highest);
            errdefer gpa.free(highest);
            const normalised: []f32 = try gpa.alloc(f32, 0);
            const made: character_flow_kit.LatentStatistics = .{
                .width = width,
                .frame_count = record.frame_count,
                .offsets = offsets,
                .scales = scales,
                .spreads = spreads,
                .lowest = lowest,
                .highest = highest,
                .normalised = normalised,
            };
            return made;
        }
    };

    /// The rise's lies: the projection onto the takes' leading weighted axes (`TakeProjection`: P axis after axis, and
    /// c), the takes' mean step in its units, and the lying frames the actor rose from - each its point in the
    /// projection and its reading.
    pub const RiseLiesRecord = struct {
        axis_count: usize,
        projection: []const f32,
        offsets: []const f32,
        mean_step: f32,
        points: []const f32,
        readings: []const character_flow.GetUpReading,

        /// The projection again, its take frames the risen lying frames alone, every list with `gpa`, freed by
        /// `TakeProjection.deinit`.
        pub fn projectionOf(
            record: RiseLiesRecord,
            gpa: Allocator,
            pose_width: usize,
        ) !character_flow_kit.TakeProjection {
            const axis_count: usize = record.axis_count;
            const risen_count: usize = record.readings.len;
            const lists_fit: bool = axis_count > 0 and record.projection.len == axis_count * pose_width and
                record.offsets.len == axis_count and record.points.len == risen_count * axis_count;
            if (!lists_fit) {
                return error.KeptFlowRiseLiesUneven;
            }
            const projection: []f32 = try gpa.dupe(f32, record.projection);
            errdefer gpa.free(projection);
            const offsets: []f32 = try gpa.dupe(f32, record.offsets);
            errdefer gpa.free(offsets);
            const projected_takes: []f32 = try gpa.dupe(f32, record.points);
            errdefer gpa.free(projected_takes);
            const take_labels: []u8 = try gpa.alloc(u8, risen_count);
            @memset(take_labels, 0);
            const made: character_flow_kit.TakeProjection = .{
                .pose_width = pose_width,
                .axis_count = axis_count,
                .projection = projection,
                .offsets = offsets,
                .projected_takes = projected_takes,
                .take_labels = take_labels,
                .mean_step = record.mean_step,
            };
            return made;
        }
    };
};

/// THE FLOW KEPT FOR GET-UPS AT RUNTIME (`LiveFlow`, `LiveGetUps`): what sampling get-ups needs, on the host - the
/// takes' skeleton as read (a get-up written as a capture is on it) and as prepared (a decoded motion's: the simulation
/// bone added, the fingers dropped), and their first frame as a capture of the read skeleton (what a body is read back
/// through, `robot_geno.flowPoseOfRagdoll`); their pose statistics and weights (a pose normalised, a rollout decoded);
/// both networks' weights and the statistics of the space the flow draws in (`KeptNetworks`); the takes' standing
/// head, which a get-up's is read against; the lying frames the sampler is first tried on - their poses normalised,
/// and the seconds their takes took to rise from them, the cap where they lay on; what a live start's asked rise is
/// read from - the takes in their leading axes, the lying frames the actor rose from and their readings
/// (`riseSecondsOf`); and the audit's bars a get-up passes to be given (`GetUpAudit`). Built by the trainer from the
/// takes, written into the run's folder (`encodeFile`, `encodeBind`), read back by the lab (`decode`). Memory:
/// everything with the `gpa` given to `deinit`.
pub const KeptFlow = struct {
    take_skeleton: character_flow.Skeleton,
    prepared_skeleton: character_flow.Skeleton,
    bind_capture: codecs.bvh.Data,
    pose_statistics: character_flow.PoseStatistics,
    pose_weights: []f32,
    networks: KeptNetworks,
    standing_head: f32,
    trial_poses: []f32,
    trial_rises: []f32,
    projection: character_flow_kit.TakeProjection,
    risen_rows: []usize,
    risen_readings: []character_flow.GetUpReading,
    audit: GetUpAudit,

    /// The lying frames the sampler beside the tracker is first tried on: at most this many, spread over the takes.
    pub const most_trials: usize = 16;

    pub fn deinit(kept: *KeptFlow, gpa: Allocator) void {
        gpa.free(kept.risen_readings);
        gpa.free(kept.risen_rows);
        kept.projection.deinit(gpa);
        gpa.free(kept.trial_rises);
        gpa.free(kept.trial_poses);
        kept.networks.deinit(gpa);
        gpa.free(kept.pose_weights);
        kept.pose_statistics.deinit(gpa);
        kept.bind_capture.deinit();
        kept.prepared_skeleton.deinit(gpa);
        kept.take_skeleton.deinit(gpa);
        kept.* = undefined;
    }

    /// THE SECONDS A LIVE START IS ASKED TO RISE IN (`character_flow.RiseGoal.ofSeconds`): the rise of the lying frame
    /// the actor rose from that is nearest `pose` - normalised, as the examples' rows are - in the takes' leading axes
    /// (`TakeProjection.nearestAmong`), as a simulated fall's bar is read: a lie on the face asked to rise as an actor
    /// rose from one, a lie on the back as from the back. `cap_seconds` where no lying frame rose. `projected_scratch`
    /// holds one projection.
    pub fn riseSecondsOf(
        kept: *const KeptFlow,
        pose: []const f32,
        cap_seconds: f32,
        projected_scratch: []f32,
    ) f32 {
        if (kept.risen_rows.len == 0) {
            return cap_seconds;
        }
        const nearest: character_flow_kit.TakeProjection.NearestPlace =
            kept.projection.nearestAmong(pose, kept.risen_rows, projected_scratch);
        return kept.risen_readings[nearest.place].rise_seconds;
    }

    /// THE KEPT FLOW AS ITS FILE's TEXT (`KeptFlowFile`, `RunFile.kept_flow`): every number but the networks' weights,
    /// which the run's flow file holds (`RunFile.flow_networks`), and the bind capture, a capture of its own
    /// (`encodeBind`). Of the takes in their leading axes, the risen rows' points alone, in the risen rows' order: all
    /// that a live start's asked rise is read from. Memory: the text with `gpa`, the caller's; scratch freed before the
    /// return.
    pub fn encodeFile(kept: *const KeptFlow, gpa: Allocator) ![]u8 {
        var arena_state: ArenaAllocator = .init(gpa);
        defer arena_state.deinit();
        const arena: Allocator = arena_state.allocator();
        const axis_count: usize = kept.projection.axis_count;
        const risen_points: []f32 = try arena.alloc(f32, kept.risen_rows.len * axis_count);
        for (kept.risen_rows, 0..) |row, place| {
            const point: []const f32 = kept.projection.projected_takes[row * axis_count ..][0..axis_count];
            @memcpy(risen_points[place * axis_count ..][0..axis_count], point);
        }
        const statistics: *const character_flow.PoseStatistics = &kept.pose_statistics;
        const space: *const character_flow_kit.LatentStatistics = &kept.networks.space_statistics;
        const file: KeptFlowFile = .{
            .take_skeleton = try .ofSkeleton(arena, kept.take_skeleton),
            .prepared_skeleton = try .ofSkeleton(arena, kept.prepared_skeleton),
            .pose = .{
                .frame_seconds = statistics.frame_seconds,
                .offsets = statistics.offsets,
                .scales = statistics.scales,
                .spreads = statistics.spreads,
                .lowest = statistics.lowest,
                .highest = statistics.highest,
                .reference_positions = try KeptFlowFile.pointsOf(arena, statistics.reference_positions),
            },
            .space = .{
                .width = space.width,
                .frame_count = space.frame_count,
                .offsets = space.offsets,
                .scales = space.scales,
                .spreads = space.spreads,
                .lowest = space.lowest,
                .highest = space.highest,
            },
            .standing_head = kept.standing_head,
            .trial_poses = kept.trial_poses,
            .trial_rises = kept.trial_rises,
            .rise_lies = .{
                .axis_count = axis_count,
                .projection = kept.projection.projection,
                .offsets = kept.projection.offsets,
                .mean_step = kept.projection.mean_step,
                .points = risen_points,
                .readings = kept.risen_readings,
            },
            .audit = kept.audit,
        };
        var text: Io.Writer.Allocating = .init(gpa);
        errdefer text.deinit();
        try std.zon.stringify.serialize(file, .{}, &text.writer);
        return text.toOwnedSlice();
    }

    /// The bind capture as a BVH file's text (`RunFile.kept_flow_bind`), the caller's.
    pub fn encodeBind(kept: *const KeptFlow, gpa: Allocator) ![]u8 {
        return codecs.bvh.encode(gpa, kept.bind_capture);
    }

    /// What `decode` reports for a file it cannot read: the parser's own description, in the caller's arena.
    pub const ParseFailure = struct {
        description: []const u8,
    };

    /// A KEPT FLOW READ BACK from its file's text (`encodeFile`) and its bind capture's (`encodeBind`): the pose
    /// statistics' layout and the pose weights made again from the prepared skeleton, as the trainer made them; the
    /// projection holding the risen rows' points alone, the risen rows numbered in order; the networks' weights empty -
    /// the caller's to read from the run's flow file, laid out as its sampler lays them (`LiveFlow`). A text that is
    /// not a kept flow's fails with `error.ParseZon`, the parser's description in `failure`. Memory: the kept with
    /// `gpa`, freed by `deinit`; `arena` holds the parser's slices and a failure's description, the caller's.
    pub fn decode(
        gpa: Allocator,
        arena: Allocator,
        file_source: [:0]const u8,
        bind_source: []const u8,
        failure: *ParseFailure,
    ) !KeptFlow {
        var diagnostics: std.zon.parse.Diagnostics = undefined;
        const file: KeptFlowFile = std.zon.parse.fromSlice(KeptFlowFile, .{
            .gpa = gpa,
            .arena = arena,
            .source = file_source,
            .diagnostics = &diagnostics,
        }) catch |err| {
            if (err == error.ParseZon) {
                const described: std.zon.parse.Diagnostics.Formatter = diagnostics.fmt("flow_kept.zon");
                failure.description = allocPrint(arena, "{f}", .{described}) catch "unreadable";
            }
            return err;
        };
        var take_skeleton: character_flow.Skeleton = try file.take_skeleton.toSkeleton(gpa);
        errdefer take_skeleton.deinit(gpa);
        var prepared_skeleton: character_flow.Skeleton = try file.prepared_skeleton.toSkeleton(gpa);
        errdefer prepared_skeleton.deinit(gpa);
        var bind_capture: codecs.bvh.Data = try codecs.bvh.parse(gpa, bind_source, null);
        errdefer bind_capture.deinit();
        var pose_statistics: character_flow.PoseStatistics = try file.pose.statistics(gpa, prepared_skeleton);
        errdefer pose_statistics.deinit(gpa);
        const pose_width: usize = pose_statistics.layout.width();
        const pose_weights: []f32 = try gpa.alloc(f32, pose_width);
        errdefer gpa.free(pose_weights);
        try character_flow.writePoseWeights(pose_statistics.layout, prepared_skeleton.names, pose_weights);
        var space_statistics: character_flow_kit.LatentStatistics = try file.space.statistics(gpa);
        errdefer space_statistics.deinit(gpa);
        const autoencoder_weights: []f32 = try gpa.alloc(f32, 0);
        errdefer gpa.free(autoencoder_weights);
        const flow_weights: []f32 = try gpa.alloc(f32, 0);
        errdefer gpa.free(flow_weights);
        const trial_poses: []f32 = try gpa.dupe(f32, file.trial_poses);
        errdefer gpa.free(trial_poses);
        const trial_rises: []f32 = try gpa.dupe(f32, file.trial_rises);
        errdefer gpa.free(trial_rises);
        var projection: character_flow_kit.TakeProjection = try file.rise_lies.projectionOf(gpa, pose_width);
        errdefer projection.deinit(gpa);
        const risen_count: usize = file.rise_lies.readings.len;
        const risen_rows: []usize = try gpa.alloc(usize, risen_count);
        errdefer gpa.free(risen_rows);
        for (risen_rows, 0..) |*row, place| {
            row.* = place;
        }
        const risen_readings: []character_flow.GetUpReading =
            try gpa.dupe(character_flow.GetUpReading, file.rise_lies.readings);
        const kept: KeptFlow = .{
            .take_skeleton = take_skeleton,
            .prepared_skeleton = prepared_skeleton,
            .bind_capture = bind_capture,
            .pose_statistics = pose_statistics,
            .pose_weights = pose_weights,
            .networks = .{
                .autoencoder_weights = autoencoder_weights,
                .flow_weights = flow_weights,
                .space_statistics = space_statistics,
            },
            .standing_head = file.standing_head,
            .trial_poses = trial_poses,
            .trial_rises = trial_rises,
            .projection = projection,
            .risen_rows = risen_rows,
            .risen_readings = risen_readings,
            .audit = file.audit,
        };
        return kept;
    }
};

/// THE FRAMES OF A LIVE GET-UP (`LiveGetUps.seconds`), `frame_seconds` apart: its start's and `seconds` of them after
/// it - a sampled get-up's, and so a slot's.
pub fn liveGetUpFrames(live: LiveGetUps, frame_seconds: f32) u32 {
    const get_up_frames: u32 = @round(live.seconds / frame_seconds);
    return get_up_frames + 1;
}

/// THE FLOW LAID ON A PIPE FOR GET-UPS AT RUNTIME, over kernel module `M`: the kept flow's autoencoder and flow
/// (`KeptFlow`) laid after everything the pipe already holds - its layout extended, so that whatever is laid later
/// goes after them - their weights and statistics the kept's. It samples `flow.live_getups.batch` get-ups side by
/// side, each `flow.live_getups.seconds` long (`sampleGetUps`). The trainer lays it beside its tracker; the lab on a
/// pipe of its own. Memory: the networks' descriptors in its own arena, freed by `deinit`; the kept is the caller's
/// and outlives it.
pub fn LiveFlow(comptime M: type) type {
    return struct {
        const Self = @This();
        const Pipe = compute_host.Compute(M);
        const PoseAutoencoder = character_flow_kit.PoseAutoencoder(M);
        const ChunkAutoencoder = character_flow_kit.ChunkAutoencoder(M);
        const KinematicFlow = character_flow_kit.KinematicFlow(M);
        const ChunkCodeFlow = character_flow_kit.ChunkCodeFlow(M);

        /// THE TWO NETWORKS LAID OUT, from where a layout stands, in the recipe's space (`FlowReference.space`): a
        /// batch's get-ups side by side, each a live get-up's frames (`liveGetUpFrames`), the layout moved past them.
        ///
        ///     the frame latent   the pose autoencoder with no table of frames, passes of `autoencoder_pass_pairs`
        ///                        pairs and room for the batch's decoded frames; then its flow as a sampler alone
        ///                        (`KinematicFlow.initSampler`: no table, no optimiser), its room the get-ups' latents
        ///     the chunk code     the chunk autoencoder with no table, its passes the batch's rows - a chunk of every
        ///                        get-up decoded in one; then the code flow as a sampler alone
        ///                        (`ChunkCodeFlow.initSampler`), its room the get-ups' poses themselves
        ///
        /// Memory: the networks' layer lists in `arena`.
        pub const Layout = union(character_flow_kit.FlowSpace) {
            frame_latent: FrameLatentSampler,
            chunk_code: ChunkCodeSampler,

            /// The frame latent's two networks.
            pub const FrameLatentSampler = struct {
                autoencoder: PoseAutoencoder,
                kinematic_flow: KinematicFlow,
            };

            /// The chunk code's two networks.
            pub const ChunkCodeSampler = struct {
                autoencoder: ChunkAutoencoder,
                code_flow: ChunkCodeFlow,
            };

            /// The frame latent's autoencoder passes: rows enough for a batch's starts, and its rollouts' frames
            /// decoded in a few dozen passes.
            pub const autoencoder_pass_pairs: u32 = 256;

            pub fn lay(
                arena: Allocator,
                layout: *kit_mlp.KitLayout,
                pose_width: u32,
                frame_seconds: f32,
                flow: FlowReference,
            ) !Layout {
                const live: LiveGetUps = flow.live_getups;
                const frames: u32 = liveGetUpFrames(live, frame_seconds);
                const shape: character_flow_kit.RolloutShape = .{ .rollouts = live.batch, .frames = frames };
                switch (flow.space) {
                    .frame_latent => {
                        var autoencoder_settings: character_flow_kit.AutoencoderSettings = flow.autoencoder;
                        autoencoder_settings.batch_pairs = autoencoder_pass_pairs;
                        const latent_width: u32 = autoencoder_settings.latent_width;
                        const decoded_rows: u32 = live.batch * frames;
                        const autoencoder: PoseAutoencoder =
                            try .init(arena, layout, 0, pose_width, autoencoder_settings, decoded_rows);
                        const kinematic_flow: KinematicFlow = .initSampler(layout, latent_width, flow.network, shape);
                        const sampler: FrameLatentSampler = .{
                            .autoencoder = autoencoder,
                            .kinematic_flow = kinematic_flow,
                        };
                        const laid: Layout = .{ .frame_latent = sampler };
                        return laid;
                    },
                    .chunk_code => {
                        // The chunk autoencoder's passes the batch's rows: each chunk of every get-up decoded in one
                        // pass.
                        var code_settings: character_flow_kit.ChunkCodeSettings = flow.chunk_code;
                        code_settings.batch_windows = live.batch;
                        const autoencoder: ChunkAutoencoder = try .init(arena, layout, 0, pose_width, code_settings);
                        const code_flow: ChunkCodeFlow = .initSampler(layout, autoencoder, flow.network, shape);
                        const sampler: ChunkCodeSampler = .{ .autoencoder = autoencoder, .code_flow = code_flow };
                        const laid: Layout = .{ .chunk_code = sampler };
                        return laid;
                    },
                }
            }

            /// The get-ups' shape: the batch side by side, each a live get-up's frames.
            pub fn rolloutShape(laid: Layout) character_flow_kit.RolloutShape {
                return switch (laid) {
                    .frame_latent => |sampler| sampler.kinematic_flow.rollout_shape,
                    .chunk_code => |sampler| sampler.code_flow.rollout_shape,
                };
            }

            /// How many weights each network's block of the run's flow file holds, as this layout reads them
            /// (`RunFile.flow_networks`): the autoencoder's, then the flow's.
            pub fn weightCounts(laid: Layout) [2]usize {
                return switch (laid) {
                    .frame_latent => |sampler| .{
                        sampler.autoencoder.weightCount(),
                        sampler.kinematic_flow.network.parameter_count,
                    },
                    .chunk_code => |sampler| .{
                        sampler.autoencoder.weightCount(),
                        sampler.code_flow.network.parameter_count,
                    },
                };
            }
        };

        arena_state: ArenaAllocator,
        laid: Layout,
        kept: *const KeptFlow,
        flow: FlowReference,
        random: Random.DefaultPrng,

        /// The flow laid on `pipe` from where `layout` stands, which it extends past its networks, their weights and
        /// statistics the kept's, every buffer checked to fit the kit (`KitLayout.checkFitsKit`). The noise under a
        /// stream of its own, from the flow's rollout seed.
        pub fn init(
            gpa: Allocator,
            pipe: *Pipe,
            layout: *kit_mlp.KitLayout,
            kept: *const KeptFlow,
            flow: FlowReference,
        ) !Self {
            var arena_state: ArenaAllocator = .init(gpa);
            errdefer arena_state.deinit();
            const arena: Allocator = arena_state.allocator();
            const frame_seconds: f32 = kept.pose_statistics.frame_seconds;
            const pose_width: u32 = @intCast(kept.pose_statistics.layout.width());
            const laid: Layout = try .lay(arena, layout, pose_width, frame_seconds, flow);
            try layout.checkFitsKit(M);
            // Each network given the kept's weights, and what it reads beside them: the pose's numbers, the space's
            // statistics - the frame latent's normalise an encoded start, the chunk code's un-normalise a drawn code -
            // and the flow's spreads and bounds in that space.
            const networks: *const KeptNetworks = &kept.networks;
            const space: *const character_flow_kit.LatentStatistics = &networks.space_statistics;
            switch (laid) {
                .frame_latent => |sampler| {
                    const autoencoder: PoseAutoencoder = sampler.autoencoder;
                    try autoencoder.uploadPoseStatistics(gpa, pipe, kept.pose_statistics, kept.pose_weights);
                    autoencoder.uploadWeights(pipe, networks.autoencoder_weights);
                    try autoencoder.uploadLatentStatistics(gpa, pipe, space.*);
                    sampler.kinematic_flow.uploadSampling(pipe, space.spreads, space.lowest, space.highest);
                    sampler.kinematic_flow.uploadWeights(pipe, networks.flow_weights);
                },
                .chunk_code => |sampler| {
                    const autoencoder: ChunkAutoencoder = sampler.autoencoder;
                    try autoencoder.uploadPoseStatistics(gpa, pipe, kept.pose_statistics, kept.pose_weights);
                    autoencoder.uploadWeights(pipe, networks.autoencoder_weights);
                    try autoencoder.uploadCodeStatistics(gpa, pipe, space.scales, space.offsets);
                    sampler.code_flow.uploadSampling(pipe, space.spreads, space.lowest, space.highest);
                    sampler.code_flow.uploadWeights(pipe, networks.flow_weights);
                },
            }
            const noise_stream_offset: u64 = 17;
            const generator: Random.DefaultPrng = .init(flow.rollout_seed +% noise_stream_offset);
            const live_flow: Self = .{
                .arena_state = arena_state,
                .laid = laid,
                .kept = kept,
                .flow = flow,
                .random = generator,
            };
            return live_flow;
        }

        pub fn deinit(live_flow: *Self) void {
            live_flow.arena_state.deinit();
            live_flow.* = undefined;
        }

        /// THE KEPT FLOW's NETWORKS READ from the bytes of the run's flow file (`RunFile.flow_networks`) into `kept`,
        /// whose weights were empty (`KeptFlow.decode`): each block by its name in the recipe's space
        /// (`FlowBlockNames`), laid out as this sampler lays its networks for `flow`. A file that is not one of
        /// networks, or holds no block of the name, or one shaped otherwise, fails with `kit_mlp.NetworkFile`'s error:
        /// a file is never poured into networks shaped otherwise. Memory: the weights with `gpa`, the kept's, freed by
        /// its `deinit`; the empty ones it held freed; the layout's scratch freed before the return.
        pub fn readNetworks(
            gpa: Allocator,
            kept: *KeptFlow,
            flow: FlowReference,
            file_bytes: []const u8,
        ) !void {
            var arena_state: ArenaAllocator = .init(gpa);
            defer arena_state.deinit();
            var layout: kit_mlp.KitLayout = .{};
            const frame_seconds: f32 = kept.pose_statistics.frame_seconds;
            const pose_width: u32 = @intCast(kept.pose_statistics.layout.width());
            const laid: Layout = try .lay(arena_state.allocator(), &layout, pose_width, frame_seconds, flow);
            const counts: [2]usize = laid.weightCounts();
            const autoencoder_weights: []f32 = try gpa.alloc(f32, counts[0]);
            errdefer gpa.free(autoencoder_weights);
            const flow_weights: []f32 = try gpa.alloc(f32, counts[1]);
            errdefer gpa.free(flow_weights);
            const names: FlowBlockNames = .{};
            const NetworkFile = kit_mlp.NetworkFile;
            switch (laid) {
                .frame_latent => |sampler| {
                    const autoencoder_shape: [4]u32 = sampler.autoencoder.weightShape();
                    try NetworkFile.readBlock(file_bytes, names.autoencoder, &autoencoder_shape, autoencoder_weights);
                    const flow_shape: [7]u32 = sampler.kinematic_flow.weightShape();
                    try NetworkFile.readBlock(file_bytes, names.flow, &flow_shape, flow_weights);
                },
                .chunk_code => |sampler| {
                    const autoencoder_shape: [5]u32 = sampler.autoencoder.weightShape();
                    const autoencoder_block: []const u8 = names.chunk_autoencoder;
                    try NetworkFile.readBlock(file_bytes, autoencoder_block, &autoencoder_shape, autoencoder_weights);
                    const flow_shape: [9]u32 = sampler.code_flow.weightShape();
                    try NetworkFile.readBlock(file_bytes, names.code_flow, &flow_shape, flow_weights);
                },
            }
            gpa.free(kept.networks.autoencoder_weights);
            gpa.free(kept.networks.flow_weights);
            kept.networks.autoencoder_weights = autoencoder_weights;
            kept.networks.flow_weights = flow_weights;
        }

        /// The frames of each get-up: the start's and `seconds` of them after it.
        pub fn frameCount(live_flow: *const Self) u32 {
            return live_flow.laid.rolloutShape().frames;
        }

        /// A batch's `noise` copied into `out_noise` where the caller keeps it (`sampleGetUpsUnder`).
        fn keepNoise(noise: []const f32, out_noise: ?[]f32) void {
            const kept: []f32 = out_noise orelse return;
            assertf(kept.len == noise.len, @src(), "room for {d} numbers of noise, {d} drawn", .{
                kept.len,
                noise.len,
            });
            @memcpy(kept, noise);
        }

        /// GET-UPS SAMPLED under the sampler's own stream of noise - the flow's rollout seed's, made at `init` - as
        /// `sampleGetUpsUnder` samples them: the stream the trainer's live get-ups and the lab draw from.
        pub fn sampleGetUps(
            live_flow: *Self,
            gpa: Allocator,
            pipe: *Pipe,
            start_poses: []const f32,
            rise_seconds: []const f32,
            out_poses: []f32,
            out_noise: ?[]f32,
        ) !void {
            const random: Random = live_flow.random.random();
            try live_flow.sampleGetUpsUnder(gpa, pipe, start_poses, rise_seconds, random, out_poses, out_noise);
        }

        /// The floats of a batch's noise (`sampleGetUpsUnder`'s `out_noise`), laid as the space's flow lays it
        /// (`drawRolloutNoise`): a block of the batch's rows for each of a get-up's samples - a chunk's code, or a
        /// frame latent's chunk.
        pub fn noiseFloats(live_flow: *const Self) usize {
            return switch (live_flow.laid) {
                .frame_latent => |sampler| sampler.kinematic_flow.rolloutNoiseFloats(),
                .chunk_code => |sampler| sampler.code_flow.rolloutNoiseFloats(),
            };
        }

        /// GET-UPS SAMPLED: one from each of `start_poses` - a batch's worth of normalised poses, the takes' pose
        /// vectors (a body's read into the flow's space, `robot_geno.flowPoseOfRagdoll`) - each asked to rise in its
        /// `rise_seconds` (`character_flow.RiseGoal.ofSeconds`, counted down a frame's time each frame), sampled side
        /// by side under fresh noise drawn from `random` and read back into `out_poses` ([frame][rollout][number],
        /// `frameCount` frames of the batch), as the probes' rollouts are. In the frame latent each pose is encoded and
        /// normalised into its start, and the latents drawn are decoded after; in the chunk code each pose is its start
        /// as it is - the get-up's first frame the body's own pose exactly - and each chunk's code is decoded as it is
        /// drawn. A caller with a stream of its own - the trainer's live probe, which samples on another thread's
        /// behalf, a seed an ask - draws under it, and leaves the sampler's stream as the live get-ups left it. With
        /// `out_noise` (`noiseFloats`), the noise the batch was drawn under is kept there: the trainer keeps each
        /// chosen get-up's beside it (`ChosenNoise`). Memory: scratch from `gpa`, freed before the return.
        pub fn sampleGetUpsUnder(
            live_flow: *Self,
            gpa: Allocator,
            pipe: *Pipe,
            start_poses: []const f32,
            rise_seconds: []const f32,
            random: Random,
            out_poses: []f32,
            out_noise: ?[]f32,
        ) !void {
            const shape: character_flow_kit.RolloutShape = live_flow.laid.rolloutShape();
            const batch: usize = shape.rollouts;
            const pose_width: usize = live_flow.kept.pose_statistics.layout.width();
            assertf(start_poses.len == batch * pose_width and rise_seconds.len == batch, @src(), "{d} starts and " ++
                "{d} rises for a batch of {d}", .{ start_poses.len / pose_width, rise_seconds.len, batch });
            // Each asked to rise in its own seconds - the goal's numbers laid as both flows' kernels read them.
            const rise_goal: character_flow.RiseGoal = live_flow.flow.rise_goal;
            const goal_width: usize = KinematicFlow.goal_width;
            const goal_starts: []f32 = try gpa.alloc(f32, batch * goal_width);
            defer gpa.free(goal_starts);
            for (rise_seconds, 0..) |seconds, rollout| {
                const goal_numbers: *[character_flow.RiseGoal.width]f32 =
                    goal_starts[rollout * goal_width ..][0..character_flow.RiseGoal.width];
                goal_numbers.* = rise_goal.ofSeconds(seconds);
            }
            const frame_seconds: f32 = live_flow.kept.pose_statistics.frame_seconds;
            const goals: character_flow_kit.RolloutGoals = .{
                .starts = goal_starts,
                .countdown_step = rise_goal.countdownStep(frame_seconds),
            };
            switch (live_flow.laid) {
                .frame_latent => |*sampler| {
                    const kinematic_flow: *const KinematicFlow = &sampler.kinematic_flow;
                    const latent_width: usize = kinematic_flow.frame_width;
                    // The starts in the flow's space: each pose encoded, its latent normalised.
                    const raw_latents: []f32 = try gpa.alloc(f32, batch * latent_width);
                    defer gpa.free(raw_latents);
                    try sampler.autoencoder.encodePoses(gpa, pipe, start_poses, raw_latents);
                    const starts: []f32 = try gpa.alloc(f32, batch * latent_width);
                    defer gpa.free(starts);
                    live_flow.kept.networks.space_statistics.normaliseLatents(raw_latents, starts);
                    const noise: []f32 = try gpa.alloc(f32, kinematic_flow.rolloutNoiseFloats());
                    defer gpa.free(noise);
                    kinematic_flow.drawRolloutNoise(live_flow.flow.noise, random, noise);
                    const latent_frames: []f32 = try gpa.alloc(f32, kinematic_flow.rolloutFramesFloats());
                    defer gpa.free(latent_frames);
                    try kinematic_flow.sampleRollouts(gpa, pipe, starts, goals, noise, latent_frames);
                    const decoded_rows: u32 = @intCast(batch * shape.frames);
                    const latents_at: u32 = kinematic_flow.rollout_frames_at;
                    try sampler.autoencoder.decodeRows(gpa, pipe, latents_at, decoded_rows, out_poses);
                    keepNoise(noise, out_noise);
                },
                .chunk_code => |*sampler| {
                    const code_flow: *const ChunkCodeFlow = &sampler.code_flow;
                    const noise: []f32 = try gpa.alloc(f32, code_flow.rolloutNoiseFloats());
                    defer gpa.free(noise);
                    code_flow.drawRolloutNoise(live_flow.flow.noise, random, noise);
                    try code_flow.sampleRollouts(gpa, pipe, &sampler.autoencoder, start_poses, goals, noise, out_poses);
                    keepNoise(noise, out_noise);
                },
            }
        }
    };
}

/// ONE CANDIDATE GET-UP FOR A BODY (`GetUpMaker.makeOfRollout`): made a clip on Geno within every bar of the audit,
/// with the seconds its head rose in - or why not: its head never rose, or the audit refused it by the measure named.
/// A made one's clip and capture the caller's (`deinit`).
pub const GetUpCandidate = union(enum) {
    made: Made,
    not_risen,
    refused: GetUpAudit.Refusal,

    pub const Made = struct {
        getup: GetUpClip,
        rise_seconds: f32,
    };

    /// A made candidate's clip and capture freed; nothing to free for the others.
    pub fn deinit(candidate: *GetUpCandidate) void {
        switch (candidate.*) {
            .made => |*made| made.getup.deinit(),
            .not_risen, .refused => {},
        }
        candidate.* = undefined;
    }
};

/// WHAT A BODY's CANDIDATES CAME TO (`chooseGetUp`): the one given, by its index among them; or none - none rose, or
/// the audit refused every one that rose, the first refusal named.
pub const GetUpChoice = union(enum) {
    given: usize,
    not_risen,
    refused: GetUpAudit.Refusal,
};

/// THE BEST OF A BODY's CANDIDATES (`LiveGetUps.candidates`): among those made - risen, and within every bar of the
/// audit - the one whose measures sit furthest inside the bars (the lowest `GetUpClip.bar_share`), the first on a
/// tie. With none made: refused where any rose, by the first refusal; else never risen.
pub fn chooseGetUp(candidates: []const GetUpCandidate) GetUpChoice {
    var best: ?usize = null;
    var best_share: f64 = 0;
    var first_refusal: ?GetUpAudit.Refusal = null;
    for (candidates, 0..) |candidate, index| {
        switch (candidate) {
            .made => |made| {
                const share: f64 = made.getup.bar_share;
                const is_better: bool = best == null or share < best_share;
                if (is_better) {
                    best = index;
                    best_share = share;
                }
            },
            .refused => |refusal| {
                if (first_refusal == null) {
                    first_refusal = refusal;
                }
            },
            .not_risen => {},
        }
    }
    if (best) |index| {
        return .{ .given = index };
    }
    if (first_refusal) |refusal| {
        return .{ .refused = refusal };
    }
    return .not_risen;
}

/// Every candidate of `candidates` let go (`GetUpCandidate.deinit`): a made one's clip and capture freed.
pub fn freeCandidates(candidates: []GetUpCandidate) void {
    for (candidates) |*candidate| {
        candidate.deinit();
    }
}

/// A CANDIDATE's CHEAP READING (`GetUpMaker.screenOfRollout`, `LiveGetUps.baked`): what a sampled get-up shows before
/// it is made a clip on Geno, on its own decoded motion - whether its head rose, and, risen, two of the audit's
/// measures over the frames a clip of it would keep (its rise and the hold): its planted toes' slip, in centimetres a
/// frame (`character_flow.MotionMeasures`), and the fastest any joint moves from one frame to the next, in metres a
/// second (`character_flow.fastestJointSpeed`) - the audit's slip and jump before the copy. The joints' ranges are
/// Geno's: no reading of them comes before the copy.
pub const GetUpScreen = struct {
    has_risen: bool,
    slip_centimetres: f64 = 0,
    fastest_joint: f32 = 0,
};

/// Risen candidate `place`'s two ranks among the risen of `screens`: by its slip, then by its fastest joint - how many
/// risen ones read less, or as much and come earlier.
fn screenRanks(screens: []const GetUpScreen, place: usize) [2]usize {
    const own: GetUpScreen = screens[place];
    var ranks: [2]usize = .{ 0, 0 };
    for (screens, 0..) |screen, other| {
        if (!screen.has_risen or other == place) {
            continue;
        }
        const is_earlier: bool = other < place;
        const slips_less: bool = screen.slip_centimetres < own.slip_centimetres or
            (screen.slip_centimetres == own.slip_centimetres and is_earlier);
        const moves_slower: bool = screen.fastest_joint < own.fastest_joint or
            (screen.fastest_joint == own.fastest_joint and is_earlier);
        ranks[0] += @intFromBool(slips_less);
        ranks[1] += @intFromBool(moves_slower);
    }
    return ranks;
}

/// Whether risen candidate `place` comes before `other` in the screened order (`screenOrder`).
fn isScreenedBefore(screens: []const GetUpScreen, place: usize, other: usize) bool {
    const ranks: [2]usize = screenRanks(screens, place);
    const other_ranks: [2]usize = screenRanks(screens, other);
    const worse: usize = @max(ranks[0], ranks[1]);
    const other_worse: usize = @max(other_ranks[0], other_ranks[1]);
    if (worse != other_worse) {
        return worse < other_worse;
    }
    const sum: usize = ranks[0] + ranks[1];
    const other_sum: usize = other_ranks[0] + other_ranks[1];
    if (sum != other_sum) {
        return sum < other_sum;
    }
    return place < other;
}

/// THE SCREENED IN ORDER, best first: the risen of `screens` (`GetUpScreen`), each ranked among them by its slip and
/// by its fastest joint - 0 the least, a tie to the earlier - and ordered by the worse of its two ranks, then by their
/// sum, then by its place: a get-up low on both comes before one lowest on one and high on the other, as the audit's
/// share keeps the worst of its measures (`GetUpAudit.barShare`). Ranks need no bars: the screen only orders a body's
/// candidates, and the audit judges the few it bakes. Their places into `out_order`, the risen's count of them; the
/// rest of `out_order` left as it was.
pub fn screenOrder(screens: []const GetUpScreen, out_order: []usize) usize {
    assertf(out_order.len >= screens.len, @src(), "room for {d} of {d} screened", .{ out_order.len, screens.len });
    var risen_count: usize = 0;
    for (screens, 0..) |screen, place| {
        if (screen.has_risen) {
            out_order[risen_count] = place;
            risen_count += 1;
        }
    }
    const risen: []usize = out_order[0..risen_count];
    sortSlice(usize, risen, screens, isScreenedBefore);
    return risen_count;
}

/// THE HOST's HALF OF A LIVE GET-UP - the pipe's is the sampler (`LiveFlow`): Geno's copy turned around to read a body
/// into the flow's space (`robot_geno.Copier`, over the kept's bind capture), the baking a sampled get-up is made a
/// clip with - the recipe's display, its smoothing and its feet, the recipe's hold, the kept's bars (`GetUpBaking`) -
/// and the scratch. Its steps, each on the host:
///
///     the start      a body's window - its own past where it was recorded, else its present held as a still body's
///                    past (`holdPresent`) - read into the flow's space (`robot_geno.flowPoseOfRagdoll`, prepared as
///                    the takes are), and the seconds it is asked to rise in, as the takes' nearest lie rose
///                    (`KeptFlow.riseSecondsOf`) - `readStart`
///     the making     a sampled rollout decoded with the display, read from its head (`character_flow.readGetUp`),
///                    and, risen, cut once up for the hold, copied onto Geno and audited (`getUpClipOfMotion`) - a
///                    candidate, `makeOfRollout`
///     the choice     the best of a body's candidates given (`chooseGetUp`)
///
/// The trainer's live get-ups, its live probe and the lab all make theirs through it. Memory: with the `gpa` given to
/// `init`, freed by `deinit`; the kept and Geno's import are the caller's and outlive it.
pub const GetUpMaker = struct {
    kept: *const KeptFlow,
    flow: FlowReference,
    copier: geno.Copier,
    baking: GetUpBaking,
    /// The head among the prepared skeleton's joints: what a decoded get-up is read from; and the two toes, whose
    /// slip a screened candidate is read by (`screenOfRollout`).
    head: usize,
    toe_bones: [2]usize,
    /// Geno's joint coordinates: a body's pose's numbers. A sampled get-up's frames (`liveGetUpFrames`).
    coordinate_count: usize,
    frame_count: usize,
    /// The scratch: the window a body's start is prepared over (`window_frames` poses, its own past or its present
    /// held), one projection, one get-up's head heights; a body's candidates' cheap readings and their order
    /// (`makeBest`).
    window: []f32,
    projected_scratch: []f32,
    heights: []f32,
    screens: []GetUpScreen,
    screen_order: []usize,

    /// The frames a body's start is prepared over, oldest first, the last its present: the window a body's frame is
    /// prepared over in the flow's space (`robot_geno.flowPoseOfRagdoll`), longer than the simulation bone's direction
    /// window - as a simulated fall's window is (`robot_geno.LimpFall`). A second and a half at the takes' clock.
    pub const window_frames: usize = 90;

    /// The making for `flow` - the recipe's - and `kept`, on Geno as `imported` holds him: the copy turned around from
    /// his bind pose and the kept's bind capture, the display and the baking as the recipe shows its get-ups.
    pub fn init(
        gpa: Allocator,
        imported: *const robot_mjcf.Imported,
        kept: *const KeptFlow,
        flow: FlowReference,
    ) !GetUpMaker {
        var bind: geno.Posed = try geno.readPose(gpa, geno.bind_bvh);
        defer bind.deinit(gpa);
        var copier: geno.Copier = try .init(gpa, imported, bind, kept.bind_capture);
        errdefer copier.deinit(gpa);
        const prepared_skeleton: character_flow.Skeleton = kept.prepared_skeleton;
        const shown_locking: character_flow.FootLocking = .{ .release_distance = flow.noise.lock_release };
        const feet: character_flow.FeetRig =
            try .ofSkeleton(gpa, prepared_skeleton, geno.bind_bvh, shown_locking);
        const display: character_flow_kit.PoseDisplay = .{
            .smoothing = flow.noise.smoothing,
            .feet = if (flow.noise.lock_feet) feet else null,
        };
        const hold_seconds: f32 = flow.getup_hold_seconds;
        var baking: GetUpBaking = try .init(gpa, imported, display, kept.take_skeleton, hold_seconds, kept.audit);
        errdefer baking.deinit(gpa);
        const head: usize = prepared_skeleton.jointNamed("Head") orelse return error.NoHead;
        const toe_bones: [2]usize = try character_flow.contactBones(prepared_skeleton, .{});
        const coordinate_count: usize = imported.model.coordinate_count;
        const frame_seconds: f32 = kept.pose_statistics.frame_seconds;
        const frame_count: usize = liveGetUpFrames(flow.live_getups, frame_seconds);
        const window: []f32 = try gpa.alloc(f32, window_frames * coordinate_count);
        errdefer gpa.free(window);
        const projected_scratch: []f32 = try gpa.alloc(f32, kept.projection.axis_count);
        errdefer gpa.free(projected_scratch);
        const heights: []f32 = try gpa.alloc(f32, frame_count);
        errdefer gpa.free(heights);
        const candidate_count: usize = flow.live_getups.candidates;
        const screens: []GetUpScreen = try gpa.alloc(GetUpScreen, candidate_count);
        errdefer gpa.free(screens);
        const screen_order: []usize = try gpa.alloc(usize, candidate_count);
        const maker: GetUpMaker = .{
            .kept = kept,
            .flow = flow,
            .copier = copier,
            .baking = baking,
            .head = head,
            .toe_bones = toe_bones,
            .coordinate_count = coordinate_count,
            .frame_count = frame_count,
            .window = window,
            .projected_scratch = projected_scratch,
            .heights = heights,
            .screens = screens,
            .screen_order = screen_order,
        };
        return maker;
    }

    pub fn deinit(self: *GetUpMaker, gpa: Allocator) void {
        gpa.free(self.screen_order);
        gpa.free(self.screens);
        gpa.free(self.heights);
        gpa.free(self.projected_scratch);
        gpa.free(self.window);
        self.baking.deinit(gpa);
        self.copier.deinit(gpa);
        self.* = undefined;
    }

    /// THE PRESENT HELD AS THE PAST: `coordinates` - a body's joint coordinates, Geno's - written into every frame of
    /// the window (`window`), as a still body's past is, where its own past is not known. What `readStart` reads.
    pub fn holdPresent(self: *GetUpMaker, coordinates: []const f32) void {
        const coordinate_count: usize = self.coordinate_count;
        assertf(coordinates.len == coordinate_count, @src(), "a body of {d} coordinates for Geno's {d}", .{
            coordinates.len,
            coordinate_count,
        });
        for (0..window_frames) |frame| {
            @memcpy(self.window[frame * coordinate_count ..][0..coordinate_count], coordinates);
        }
    }

    /// A BODY's START: the window - its last `window_frames` poses, oldest first, the flow's frame time apart, the
    /// last its present; filled by the caller with the body's own past where it was recorded, or the present held
    /// (`holdPresent`) - read into the flow's space into `pose_row` (`robot_geno.flowPoseOfRagdoll`, prepared as the
    /// takes are: its simulation bone smoothed and its contacts voted over the window, as a take's lying frame is
    /// over the frames before it); the seconds it is asked to rise in, as the takes' nearest lie rose
    /// (`KeptFlow.riseSecondsOf`). Scratch from `gpa`, freed before the return.
    pub fn readStart(
        self: *GetUpMaker,
        gpa: Allocator,
        pose_row: []f32,
    ) !f32 {
        const kept: *const KeptFlow = self.kept;
        const statistics: character_flow.PoseStatistics = kept.pose_statistics;
        const coordinate_count: usize = self.coordinate_count;
        const preparation: character_flow.Preparation = .{};
        try geno.flowPoseOfRagdoll(
            gpa,
            self.copier,
            kept.bind_capture,
            kept.take_skeleton,
            self.window,
            coordinate_count,
            statistics.frame_seconds,
            preparation,
            statistics,
            pose_row,
        );
        const cap_seconds: f32 = self.flow.rise_goal.cap_seconds;
        return kept.riseSecondsOf(pose_row, cap_seconds, self.projected_scratch);
    }

    /// ROLLOUT `rollout` OF A SAMPLED BATCH MADE A CANDIDATE: of `poses` - `batch` get-ups side by side, read back as
    /// the sampler reads them ([frame][rollout][number], `LiveFlow.sampleGetUps`) - decoded with the display, read from
    /// its head (`character_flow.readGetUp`) and, risen, made a clip on Geno and audited (`getUpClipOfMotion`). A made
    /// one's clip and capture the caller's (`GetUpCandidate.deinit`); scratch from `gpa`, freed before the return.
    pub fn makeOfRollout(
        self: *GetUpMaker,
        gpa: Allocator,
        poses: []const f32,
        batch: usize,
        rollout: usize,
    ) !GetUpCandidate {
        const statistics: character_flow.PoseStatistics = self.kept.pose_statistics;
        const bone_count: usize = statistics.layout.bone_count;
        var motion: character_flow.Motion = try .init(gpa, bone_count, self.frame_count, statistics.frame_seconds);
        defer motion.deinit(gpa);
        const reading: character_flow.GetUpReading = try self.decodeRollout(gpa, poses, batch, rollout, &motion);
        if (!reading.has_risen) {
            return .not_risen;
        }
        const getup: GetUpClip = try getUpClipOfMotion(gpa, &self.baking, motion, reading.rise_seconds) orelse {
            return .{ .refused = self.baking.last_refusal.? };
        };
        const made: GetUpCandidate.Made = .{ .getup = getup, .rise_seconds = reading.rise_seconds };
        return .{ .made = made };
    }

    /// ROLLOUT `rollout` OF A SAMPLED BATCH DECODED (`makeOfRollout`, `screenOfRollout`): `poses` - `batch` get-ups
    /// side by side ([frame][rollout][number]) - its frames decoded with the display into `motion`
    /// (`character_flow_kit.decodePoseRollout`) and read from its head (`character_flow.readGetUp`): whether it rose,
    /// and when. Scratch from `gpa`, freed before the return.
    fn decodeRollout(
        self: *GetUpMaker,
        gpa: Allocator,
        poses: []const f32,
        batch: usize,
        rollout: usize,
        motion: *character_flow.Motion,
    ) !character_flow.GetUpReading {
        const kept: *const KeptFlow = self.kept;
        const statistics: character_flow.PoseStatistics = kept.pose_statistics;
        const display: character_flow_kit.PoseDisplay = self.baking.display;
        // A get-up that left the takes is decoded to where it left and held there (robotgpu_plan.md E8): read from its
        // head it rose there or never did, and a clip of it goes to the audit, which refuses the jump it holds - never
        // a crash in a tracker's round.
        _ = try character_flow_kit.decodePoseRollout(gpa, statistics, poses, batch, rollout, display, motion);
        const parents: []const i32 = kept.prepared_skeleton.parents;
        try character_flow.headHeights(gpa, motion.*, parents, self.head, self.heights);
        const probe: character_flow.GetUpProbe = self.flow.getup_probe;
        const frame_seconds: f32 = statistics.frame_seconds;
        return character_flow.readGetUp(self.heights, frame_seconds, kept.standing_head, probe);
    }

    /// ROLLOUT `rollout` OF A SAMPLED BATCH READ CHEAPLY (`GetUpScreen`), before any copy onto Geno: decoded as a
    /// candidate is (`decodeRollout`) and, risen, read over the frames its clip would keep (`cutAfterRise`, the hold
    /// the baking's) - its planted toes' slip (`character_flow.MotionMeasures`) and its fastest joint
    /// (`character_flow.fastestJointSpeed`). Scratch from `gpa`, freed before the return.
    pub fn screenOfRollout(
        self: *GetUpMaker,
        gpa: Allocator,
        poses: []const f32,
        batch: usize,
        rollout: usize,
    ) !GetUpScreen {
        const statistics: character_flow.PoseStatistics = self.kept.pose_statistics;
        const bone_count: usize = statistics.layout.bone_count;
        var motion: character_flow.Motion = try .init(gpa, bone_count, self.frame_count, statistics.frame_seconds);
        defer motion.deinit(gpa);
        const reading: character_flow.GetUpReading = try self.decodeRollout(gpa, poses, batch, rollout, &motion);
        if (!reading.has_risen) {
            return .{ .has_risen = false };
        }
        const cut: character_flow.Motion = cutAfterRise(motion, reading.rise_seconds, self.baking.hold_seconds);
        const parents: []const i32 = self.kept.prepared_skeleton.parents;
        var measures: character_flow.MotionMeasures = .{};
        try measures.addMotion(gpa, cut, parents, self.toe_bones);
        const fastest: f32 = try character_flow.fastestJointSpeed(gpa, cut, parents, cut.frame_count);
        const screen: GetUpScreen = .{
            .has_risen = true,
            .slip_centimetres = measures.footSlipCentimetres(),
            .fastest_joint = fastest,
        };
        return screen;
    }

    /// Row `from` of a batch's starts - `pose_width` numbers a row - and its asked seconds copied into the `count`
    /// rows from `to` on: a body's start into its other candidates' rows, or the first row into the rows no body
    /// uses, sampled and never read.
    pub fn copyStartRows(
        start_poses: []f32,
        rise_seconds: []f32,
        pose_width: usize,
        from: usize,
        to: usize,
        count: usize,
    ) void {
        const source: []const f32 = start_poses[from * pose_width ..][0..pose_width];
        for (to..to + count) |row| {
            @memcpy(start_poses[row * pose_width ..][0..pose_width], source);
            rise_seconds[row] = rise_seconds[from];
        }
    }

    /// A BODY's START IN EVERY ROW OF ITS CANDIDATES: the window, as the caller filled it, read as the body's start
    /// (`readStart`) into row `first_row` of a batch's `start_poses`, the seconds it is asked to rise in into
    /// `rise_seconds[first_row]`, then both copied into the `candidate_count - 1` rows after it (`copyStartRows`). The
    /// candidates leave one start; each is sampled under noise of its own. The seconds asked. Scratch from `gpa`, freed
    /// before the return.
    pub fn readStartIntoRows(
        self: *GetUpMaker,
        gpa: Allocator,
        start_poses: []f32,
        rise_seconds: []f32,
        first_row: usize,
        candidate_count: usize,
    ) !f32 {
        const pose_width: usize = self.kept.pose_statistics.layout.width();
        const pose_row: []f32 = start_poses[first_row * pose_width ..][0..pose_width];
        const asked_seconds: f32 = try self.readStart(gpa, pose_row);
        rise_seconds[first_row] = asked_seconds;
        copyStartRows(start_poses, rise_seconds, pose_width, first_row, first_row + 1, candidate_count - 1);
        return asked_seconds;
    }

    /// A BODY's BEST CANDIDATES MADE (`LiveGetUps.candidates`, `LiveGetUps.baked`): of the body's rollouts of `poses` -
    /// `batch` get-ups side by side, as sampled ([frame][rollout][number]) - from `first_rollout` on, those made clips
    /// on Geno and audited (`makeOfRollout`) into `out_candidates`, each one's rollout into `out_rollouts`. Every one,
    /// in order, where the recipe screens none; where it does (`LiveGetUps.isScreened`), each first read cheaply
    /// (`screenOfRollout`) and the `baked` best of those risen made, in their screened order (`screenOrder`). How many
    /// were made - none where none rose. Memory: the made ones' clips and captures the caller's (`freeCandidates` over
    /// the made); where one fails, those made before it are freed.
    pub fn makeBest(
        self: *GetUpMaker,
        gpa: Allocator,
        poses: []const f32,
        batch: usize,
        first_rollout: usize,
        out_candidates: []GetUpCandidate,
        out_rollouts: []usize,
    ) !usize {
        const live: LiveGetUps = self.flow.live_getups;
        const baked_count: usize = live.bakedCount();
        const has_room: bool = out_candidates.len >= baked_count and out_rollouts.len >= baked_count;
        assertf(has_room, @src(), "room for {d} and {d} made, {d} baked", .{
            out_candidates.len,
            out_rollouts.len,
            baked_count,
        });
        var made_count: usize = 0;
        errdefer freeCandidates(out_candidates[0..made_count]);
        // Every candidate made, in order, where none is screened; the screened order's best otherwise.
        const is_screened: bool = live.isScreened();
        if (is_screened) {
            for (self.screens, 0..) |*screen, place| {
                screen.* = try self.screenOfRollout(gpa, poses, batch, first_rollout + place);
            }
        }
        const risen_count: usize = if (is_screened) screenOrder(self.screens, self.screen_order) else baked_count;
        const made_target: usize = @min(risen_count, baked_count);
        for (0..made_target) |made_place| {
            const place: usize = if (is_screened) self.screen_order[made_place] else made_place;
            const rollout: usize = first_rollout + place;
            out_candidates[made_count] = try self.makeOfRollout(gpa, poses, batch, rollout);
            out_rollouts[made_count] = rollout;
            made_count += 1;
        }
        return made_count;
    }
};

/// ONE BODY's GET-UPS AT RUNTIME, over kernel module `M`: a kept flow laid on a pipe for one body at a time, its
/// batch the body's candidates (`LiveFlow`, `LiveGetUps.candidates`), and the host's half beside it (`GetUpMaker`).
/// The trainer's live get-ups' steps, for one body: its start read (`GetUpMaker.readStart`) into every candidate's
/// row, the candidates sampled side by side under the sampler's noise, each made a candidate on Geno
/// (`GetUpMaker.makeOfRollout`) and the best given (`chooseGetUp`). What the lab gives the character it shows a
/// get-up with. Memory: with the `gpa` given to `init`, freed by `deinit`; the kept and Geno's import are the
/// caller's and outlive it.
pub fn BodyGetUps(comptime M: type) type {
    return struct {
        const Self = @This();
        const Pipe = compute_host.Compute(M);
        const Sampler = LiveFlow(M);

        live_flow: Sampler,
        maker: GetUpMaker,
        /// The scratch: the candidates' starts in the flow's space and the seconds they are asked to rise in, their
        /// poses as they are sampled ([frame][candidate][number]), the candidates made and their rollouts
        /// (`GetUpMaker.makeBest`).
        start_poses: []f32,
        rise_seconds: []f32,
        poses: []f32,
        candidates: []GetUpCandidate,
        rollouts: []usize,

        /// WHAT ONE SAMPLING GAVE (`sample`): a get-up made a clip on Geno - the caller's - with the seconds its head
        /// rose in and the seconds it was asked to; or why none: none of the candidates' heads rose, or the audit on
        /// Geno refused every one that rose, by the measure named.
        pub const Outcome = union(enum) {
            given: Given,
            not_risen: f32,
            refused: GetUpAudit.Refusal,

            pub const Given = struct {
                made: GetUpClip,
                rise_seconds: f32,
                asked_seconds: f32,
            };
        };

        /// The flow laid on `pipe` from where `layout` stands (`LiveFlow.init`, which extends it), its batch one body's
        /// candidates, `recipe_flow`'s every other setting kept; the host's half as the trainer's live get-ups make
        /// theirs (`GetUpMaker`).
        pub fn init(
            gpa: Allocator,
            pipe: *Pipe,
            layout: *kit_mlp.KitLayout,
            imported: *const robot_mjcf.Imported,
            kept: *const KeptFlow,
            recipe_flow: FlowReference,
        ) !Self {
            var flow: FlowReference = recipe_flow;
            flow.live_getups.batch = flow.live_getups.candidates;
            var live_flow: Sampler = try .init(gpa, pipe, layout, kept, flow);
            errdefer live_flow.deinit();
            var maker: GetUpMaker = try .init(gpa, imported, kept, flow);
            errdefer maker.deinit(gpa);
            const candidate_count: usize = flow.live_getups.candidates;
            const pose_width: usize = kept.pose_statistics.layout.width();
            const frames: usize = live_flow.frameCount();
            const start_poses: []f32 = try gpa.alloc(f32, candidate_count * pose_width);
            errdefer gpa.free(start_poses);
            const rise_seconds: []f32 = try gpa.alloc(f32, candidate_count);
            errdefer gpa.free(rise_seconds);
            const poses: []f32 = try gpa.alloc(f32, frames * candidate_count * pose_width);
            errdefer gpa.free(poses);
            const candidates: []GetUpCandidate = try gpa.alloc(GetUpCandidate, candidate_count);
            errdefer gpa.free(candidates);
            const rollouts: []usize = try gpa.alloc(usize, candidate_count);
            const body_getups: Self = .{
                .live_flow = live_flow,
                .maker = maker,
                .start_poses = start_poses,
                .rise_seconds = rise_seconds,
                .poses = poses,
                .candidates = candidates,
                .rollouts = rollouts,
            };
            return body_getups;
        }

        pub fn deinit(self: *Self, gpa: Allocator) void {
            gpa.free(self.rollouts);
            gpa.free(self.candidates);
            gpa.free(self.poses);
            gpa.free(self.rise_seconds);
            gpa.free(self.start_poses);
            self.maker.deinit(gpa);
            self.live_flow.deinit();
            self.* = undefined;
        }

        /// A GET-UP FOR A BODY LYING AT `coordinates` - its joint coordinates, Geno's - sampled on `pipe`: its start
        /// read into every candidate's row (`GetUpMaker.readStart`), the candidates sampled side by side under the
        /// sampler's noise, the best of them made candidates on Geno (`GetUpMaker.makeBest`), the best made given
        /// (`chooseGetUp`) and the others let go. Memory: a given clip the caller's (`GetUpClip.deinit`); scratch
        /// from `gpa`, freed before the return.
        pub fn sample(
            self: *Self,
            gpa: Allocator,
            pipe: *Pipe,
            coordinates: []const f32,
        ) !Outcome {
            const candidate_count: usize = self.candidates.len;
            const maker: *GetUpMaker = &self.maker;
            maker.holdPresent(coordinates);
            const asked_seconds: f32 =
                try maker.readStartIntoRows(gpa, self.start_poses, self.rise_seconds, 0, candidate_count);
            try self.live_flow.sampleGetUps(gpa, pipe, self.start_poses, self.rise_seconds, self.poses, null);
            const made_count: usize =
                try maker.makeBest(gpa, self.poses, candidate_count, 0, self.candidates, self.rollouts);
            const made: []GetUpCandidate = self.candidates[0..made_count];
            defer freeCandidates(made);
            const choice: GetUpChoice = chooseGetUp(made);
            switch (choice) {
                .given => |index| {
                    // The given one moved out to the caller; the one left in its place has nothing to free.
                    const given_made: GetUpCandidate.Made = made[index].made;
                    made[index] = .not_risen;
                    const given: Outcome.Given = .{
                        .made = given_made.getup,
                        .rise_seconds = given_made.rise_seconds,
                        .asked_seconds = asked_seconds,
                    };
                    return .{ .given = given };
                },
                .not_risen => return .{ .not_risen = asked_seconds },
                .refused => |refusal| return .{ .refused = refusal },
            }
        }
    };
}

test "KeptFlow: its file and its bind capture read back as the same kept flow, the risen rows' points alone" {
    // A kept flow of two joints read as taken and three prepared (the simulation bone first): the pose statistics of
    // the prepared layout's 23 numbers, a space of 3, two trial lies, a projection onto 2 axes of four take frames of
    // which the second and the fourth rose. Written as its two files and read back: every number the same, the
    // layout and the pose weights made again from the prepared skeleton, the projection holding the two risen points,
    // the risen rows numbered 0 and 1 - and the nearest lie's rise asked the same of both.
    const gpa: Allocator = testing_allocator;
    var arena_state: ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    const bind_text: []const u8 =
        \\HIERARCHY
        \\ROOT Hips
        \\{
        \\  OFFSET 0 1 0
        \\  CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation
        \\  JOINT Head
        \\  {
        \\    OFFSET 0 0.6 0
        \\    CHANNELS 3 Zrotation Xrotation Yrotation
        \\    End Site
        \\    {
        \\      OFFSET 0 0.1 0
        \\    }
        \\  }
        \\}
        \\MOTION
        \\Frames: 1
        \\Frame Time: 0.0333333
        \\0 0.9 0 0 0 0 0 0 0
        \\
    ;
    const take_names = [_][]const u8{ "Hips", "Head" };
    const take_parents = [_]i32{ -1, 0 };
    const take_offsets = [_]Vec{ vec(0, 1, 0), vec(0, 0.6, 0) };
    const prepared_names = [_][]const u8{ character_flow.simulation_bone_name, "Hips", "Head" };
    const prepared_parents = [_]i32{ -1, 0, 1 };
    const prepared_offsets = [_]Vec{ vec(0, 0, 0), vec(0, 1, 0), vec(0, 0.6, 0) };
    const take_skeleton: character_flow.Skeleton = try character_flow.copySkeleton(gpa, .{
        .names = @constCast(&take_names),
        .parents = @constCast(&take_parents),
        .offsets = @constCast(&take_offsets),
    });
    const prepared_skeleton: character_flow.Skeleton = try character_flow.copySkeleton(gpa, .{
        .names = @constCast(&prepared_names),
        .parents = @constCast(&prepared_parents),
        .offsets = @constCast(&prepared_offsets),
    });
    const layout: character_flow.PoseLayout = .ofSkeleton(prepared_skeleton);
    const pose_width: usize = layout.width();
    const statistics_lists: [5][]f32 = .{
        try gpa.alloc(f32, pose_width),
        try gpa.alloc(f32, pose_width),
        try gpa.alloc(f32, pose_width),
        try gpa.alloc(f32, pose_width),
        try gpa.alloc(f32, pose_width),
    };
    for (statistics_lists, 0..) |list, list_index| {
        for (list, 0..) |*number, place| {
            number.* = 0.25 * float(list_index + 1) + 0.01 * float(place);
        }
    }
    const reference_positions: []Vec = try gpa.alloc(Vec, layout.bone_count);
    for (reference_positions, 0..) |*position, bone| {
        position.* = vec(0.1 * float(bone), 0.9, -0.2);
    }
    const space_width: usize = 3;
    const space_lists: [5][]f32 = .{
        try gpa.alloc(f32, space_width),
        try gpa.alloc(f32, space_width),
        try gpa.alloc(f32, space_width),
        try gpa.alloc(f32, space_width),
        try gpa.alloc(f32, space_width),
    };
    for (space_lists, 0..) |list, list_index| {
        for (list, 0..) |*number, place| {
            number.* = -1.5 + 0.5 * float(list_index) + 0.125 * float(place);
        }
    }
    const axis_count: usize = 2;
    const take_frames: usize = 4;
    const projection_numbers: []f32 = try gpa.alloc(f32, axis_count * pose_width);
    for (projection_numbers, 0..) |*number, place| {
        number.* = 0.05 * float(place % 7) - 0.1;
    }
    const projection_offsets: []f32 = try gpa.dupe(f32, &.{ 0.3, -0.4 });
    const projected_takes: []f32 = try gpa.dupe(f32, &.{ 0, 0, 1, 2, 5, 5, -3, 1 });
    const take_labels: []u8 = try gpa.alloc(u8, take_frames);
    @memset(take_labels, 1);
    const bind_capture: codecs.bvh.Data = try codecs.bvh.parse(gpa, bind_text, null);
    var kept: KeptFlow = .{
        .take_skeleton = take_skeleton,
        .prepared_skeleton = prepared_skeleton,
        .bind_capture = bind_capture,
        .pose_statistics = .{
            .layout = layout,
            .frame_seconds = 1.0 / 30.0,
            .offsets = statistics_lists[0],
            .scales = statistics_lists[1],
            .spreads = statistics_lists[2],
            .lowest = statistics_lists[3],
            .highest = statistics_lists[4],
            .reference_positions = reference_positions,
        },
        .pose_weights = try gpa.alloc(f32, pose_width),
        .networks = .{
            .autoencoder_weights = try gpa.dupe(f32, &.{ 1, 2 }),
            .flow_weights = try gpa.dupe(f32, &.{3}),
            .space_statistics = .{
                .width = space_width,
                .frame_count = 9,
                .offsets = space_lists[0],
                .scales = space_lists[1],
                .spreads = space_lists[2],
                .lowest = space_lists[3],
                .highest = space_lists[4],
                .normalised = try gpa.alloc(f32, 0),
            },
        },
        .standing_head = 1.62,
        .trial_poses = try gpa.alloc(f32, 2 * pose_width),
        .trial_rises = try gpa.dupe(f32, &.{ 3.5, 6 }),
        .projection = .{
            .pose_width = pose_width,
            .axis_count = axis_count,
            .projection = projection_numbers,
            .offsets = projection_offsets,
            .projected_takes = projected_takes,
            .take_labels = take_labels,
            .mean_step = 0.75,
        },
        .risen_rows = try gpa.dupe(usize, &.{ 1, 3 }),
        .risen_readings = try gpa.dupe(character_flow.GetUpReading, &.{
            .{ .start_share = 0.2, .has_risen = true, .rise_seconds = 2.5, .highest_share = 0.97 },
            .{ .start_share = 0.15, .has_risen = true, .rise_seconds = 4.25, .highest_share = 0.99 },
        }),
        .audit = .{ .slip_speed = 0.125, .jump = 0.5, .range_share = 0.0625 },
    };
    defer kept.deinit(gpa);
    try character_flow.writePoseWeights(layout, prepared_skeleton.names, kept.pose_weights);
    for (kept.trial_poses, 0..) |*number, place| {
        number.* = 0.5 - 0.02 * float(place);
    }
    const file_text: []u8 = try kept.encodeFile(gpa);
    defer gpa.free(file_text);
    const bind_written: []u8 = try kept.encodeBind(gpa);
    defer gpa.free(bind_written);
    const file_source: [:0]const u8 = try arena.dupeSentinel(u8, file_text, 0);
    var failure: KeptFlow.ParseFailure = .{ .description = "" };
    var read_back: KeptFlow = try .decode(gpa, arena, file_source, bind_written, &failure);
    defer read_back.deinit(gpa);
    // The skeletons, joint by joint.
    const written_skeletons = [2]*const character_flow.Skeleton{ &kept.take_skeleton, &kept.prepared_skeleton };
    const read_skeletons = [2]*const character_flow.Skeleton{ &read_back.take_skeleton, &read_back.prepared_skeleton };
    for (written_skeletons, read_skeletons) |written, read| {
        try expectEqual(written.jointCount(), read.jointCount());
        for (written.names, read.names) |written_name, read_name| {
            try expectEqualStrings(written_name, read_name);
        }
        try expectEqualSlices(i32, written.parents, read.parents);
        for (written.offsets, read.offsets) |written_offset, read_offset| {
            try expectEqual(written_offset, read_offset);
        }
    }
    // The bind capture, its frame and its joints.
    try expectEqual(kept.bind_capture.frame_count, read_back.bind_capture.frame_count);
    try expectEqual(kept.bind_capture.joints.len, read_back.bind_capture.joints.len);
    try expectEqualSlices(f32, kept.bind_capture.motion, read_back.bind_capture.motion);
    // The statistics, the weights made again, the trials.
    const written_pose: character_flow.PoseStatistics = kept.pose_statistics;
    const read_pose: character_flow.PoseStatistics = read_back.pose_statistics;
    try expectEqual(written_pose.layout, read_pose.layout);
    try expectEqual(written_pose.frame_seconds, read_pose.frame_seconds);
    try expectEqualSlices(f32, written_pose.offsets, read_pose.offsets);
    try expectEqualSlices(f32, written_pose.scales, read_pose.scales);
    try expectEqualSlices(f32, written_pose.spreads, read_pose.spreads);
    try expectEqualSlices(f32, written_pose.lowest, read_pose.lowest);
    try expectEqualSlices(f32, written_pose.highest, read_pose.highest);
    for (written_pose.reference_positions, read_pose.reference_positions) |written_position, read_position| {
        try expectEqual(written_position, read_position);
    }
    try expectEqualSlices(f32, kept.pose_weights, read_back.pose_weights);
    const written_space: character_flow_kit.LatentStatistics = kept.networks.space_statistics;
    const read_space: character_flow_kit.LatentStatistics = read_back.networks.space_statistics;
    try expectEqual(written_space.width, read_space.width);
    try expectEqual(written_space.frame_count, read_space.frame_count);
    try expectEqualSlices(f32, written_space.offsets, read_space.offsets);
    try expectEqualSlices(f32, written_space.scales, read_space.scales);
    try expectEqualSlices(f32, written_space.spreads, read_space.spreads);
    try expectEqualSlices(f32, written_space.lowest, read_space.lowest);
    try expectEqualSlices(f32, written_space.highest, read_space.highest);
    try expectEqual(@as(usize, 0), read_back.networks.autoencoder_weights.len);
    try expectEqual(@as(usize, 0), read_back.networks.flow_weights.len);
    try expectEqual(kept.standing_head, read_back.standing_head);
    try expectEqualSlices(f32, kept.trial_poses, read_back.trial_poses);
    try expectEqualSlices(f32, kept.trial_rises, read_back.trial_rises);
    try expectEqualDeep(kept.audit, read_back.audit);
    // The rise's lies: the two risen points alone, numbered in order, and the same rise asked of a pose by both.
    try expectEqualSlices(f32, kept.projection.projection, read_back.projection.projection);
    try expectEqualSlices(f32, kept.projection.offsets, read_back.projection.offsets);
    try expectEqualSlices(f32, &.{ 1, 2, -3, 1 }, read_back.projection.projected_takes);
    try expectEqualSlices(usize, &.{ 0, 1 }, read_back.risen_rows);
    try expectEqualDeep(kept.risen_readings, read_back.risen_readings);
    const scratch: []f32 = try arena.alloc(f32, axis_count);
    const cap_seconds: f32 = 8;
    for (0..3) |pose_index| {
        const pose: []f32 = try arena.alloc(f32, pose_width);
        for (pose, 0..) |*number, place| {
            number.* = float(pose_index) - 0.3 * float(place % 5);
        }
        const asked: f32 = kept.riseSecondsOf(pose, cap_seconds, scratch);
        try expectEqual(asked, read_back.riseSecondsOf(pose, cap_seconds, scratch));
    }
}

test "chooseGetUp: the candidate furthest inside the audit's bars is given; with none made, refused before not risen" {
    // THE BAR SHARE: bars of 0.2 m/s of slip, 0.5 rad of jump and no range at all. A clip slipping 0.1 m/s (half its
    // bar) whose worst jump is 0.4 rad (0.8 of its bar) and no joint past its range comes 0.8 of the way to the bars;
    // one frame past a range, under a bar of none, is past it.
    const bars: GetUpAudit = .{ .slip_speed = 0.2, .jump = 0.5, .range_share = 0 };
    var sums: ClipAuditSums = .{ .frames = 10, .feet = 8, .feet_down = 4, .slip_speed_sum = 0.4, .jump_worst = 0.4 };
    try expectApproxEqAbs(@as(f64, 0.8), bars.barShare(sums), 1.0e-6);
    sums.range_excess_frames = 1;
    try expect(bars.barShare(sums) > 1);
    // THE CHOICE among four: never risen, refused for its slip, and two made - 0.7 and 0.4 of the way to the bars.
    // Only the choice reads a made one's share: its clip and capture are never touched.
    const near_bars: GetUpCandidate = .{ .made = .{
        .getup = .{ .clip = undefined, .capture = undefined, .bar_share = 0.7 },
        .rise_seconds = 2.5,
    } };
    const inside_bars: GetUpCandidate = .{ .made = .{
        .getup = .{ .clip = undefined, .capture = undefined, .bar_share = 0.4 },
        .rise_seconds = 3.5,
    } };
    const refused: GetUpCandidate = .{ .refused = .slip };
    const never_risen: GetUpCandidate = .not_risen;
    const four = [_]GetUpCandidate{ never_risen, near_bars, refused, inside_bars };
    try expectEqual(GetUpChoice{ .given = 3 }, chooseGetUp(&four));
    // With none made, the first refusal; with none risen, none.
    const unmade = [_]GetUpCandidate{ never_risen, refused, .{ .refused = .jump } };
    try expectEqual(GetUpChoice{ .refused = .slip }, chooseGetUp(&unmade));
    const fallen_flat = [_]GetUpCandidate{ never_risen, never_risen };
    try expectEqual(GetUpChoice.not_risen, chooseGetUp(&fallen_flat));
}

test "screenOrder: the risen ordered by the worse of their two ranks, then their sum; the unrisen left out" {
    // Six candidates, one never risen. By slip (cm a frame): 0.5, 2.0, 0.1, 1.0, -, 1.0 - ranks 1, 4, 0, 2, -, 3 (the
    // tie to the earlier). By fastest joint (m/s): 3, 1, 4, 2, -, 0.5 - ranks 3, 1, 4, 2, -, 0. Worse ranks: 3, 4, 4,
    // 2, -, 3; sums 4, 5, 4, 4, -, 3. Order: 3 (worse 2), then 5 (worse 3, sum 3) before 0 (worse 3, sum 4), then 2
    // (worse 4, sum 4) before 1 (worse 4, sum 5).
    const screens = [6]GetUpScreen{
        .{ .has_risen = true, .slip_centimetres = 0.5, .fastest_joint = 3 },
        .{ .has_risen = true, .slip_centimetres = 2.0, .fastest_joint = 1 },
        .{ .has_risen = true, .slip_centimetres = 0.1, .fastest_joint = 4 },
        .{ .has_risen = true, .slip_centimetres = 1.0, .fastest_joint = 2 },
        .{ .has_risen = false },
        .{ .has_risen = true, .slip_centimetres = 1.0, .fastest_joint = 0.5 },
    };
    var order: [6]usize = @splat(99);
    const risen_count: usize = screenOrder(&screens, &order);
    try expectEqual(@as(usize, 5), risen_count);
    try expectEqualSlices(usize, &[5]usize{ 3, 5, 0, 2, 1 }, order[0..risen_count]);
    try expectEqual(@as(usize, 99), order[5]);
    // None risen: none ordered.
    const flat = [2]GetUpScreen{ .{ .has_risen = false }, .{ .has_risen = false } };
    try expectEqual(@as(usize, 0), screenOrder(&flat, &order));
}
