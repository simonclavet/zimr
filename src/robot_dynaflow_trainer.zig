//! robot_dynaflow_trainer - DynaFlow+'s RUN IN THE TRAINER (src/notes/dynaflow_plan.md: DF8): what `tools/geno_trainer`
//! trains in the place of SuperTrack's learner when a recipe turns DynaFlow+ on (`learner.supertrack.dynaflow`). It
//! holds:
//!
//!     THE SWITCH (`Recipe`)          what only DynaFlow+ has, in a SuperTrack recipe: the chunk's length H, the
//!                                    window's chunks, beta and the objective's weights, the window's draws, the
//!                                    condition's times ahead, the judge's sampler
//!     THE SHARED NUMBERS (`Shared`)  N4a's own, read from the same recipe (`learnerOptions`): the window's length, the
//!                                    policy's width, rate and slow average, the exploration, the decision's filter,
//!                                    the discount, the clip, PODS's step, the regression's steps, the root target and
//!                                    the seed - so that between DF8's rungs only the learner changes
//!     THE RUN (`Run`)                the chunk learner on the trainer's fleet, a round at a time (`round`), and its
//!                                    judgement (`judgeClip`): a judged clip from a start every second and whole from
//!                                    its first frame - N4a's starts, N4a's task, N4a's measures - the chunk policy's
//!                                    slow average acting through `ChunkActor`
//!
//! The trainer writes what a run says - its lines, its judge.csv (`robot_lab.JudgeLog`) - and reads SuperMimic's
//! success from that file as it reads N4a's (`robot_lab.JudgeLog.superMimicSuccess`): the two runs' successes are one
//! rule's.
//!
//! WHY A FILE OF ITS OWN (dynaflow_plan.md 5.13). The trainer and the lab are shared with another plan's session: this
//! file holds DynaFlow+'s run, so the trainer only names it (one branch in `runSuperTrack`, and the lines it says) and
//! the lab only holds its switch (one field of `SuperTrackLearner`).
//!
//! ONE DIFFERENCE FROM N4a's JUDGE, KNOWN. N4a's policy is judged on a fleet that steps one physics step at a time, its
//! actor holding each decision for the policy's decimation (`robot_lab.judgePolicy`). A chunk is H decisions of the
//! fleet's own (`ChunkActor`), so DynaFlow+ is judged on a fleet that decides as it trained - `decide_every` physics
//! steps a step. The starts, the task, the fall and the measures are N4a's.

const std = @import("std");
const rbt = @import("robot");
const compute_host = @import("compute_host.zig");
const latent = @import("robot_latent.zig");
const track = @import("robot_track.zig");
const dance = @import("robot_dance.zig");
const dynaflow = @import("robot_dynaflow.zig");
const learner = @import("robot_dynaflow_learner.zig");
const robot_critic = @import("robot_critic.zig");

const Allocator = std.mem.Allocator;

/// DYNAFLOW+ IN A SUPERTRACK RECIPE (DF8): off by default. On, the trainer trains the chunk learner
/// (`robot_dynaflow_learner.Learner`) on the recipe's fleet in the place of SuperTrack's, every number the two share
/// read from the recipe as N4a reads it (`Shared`). Its own numbers: H; the window's chunks - 0, as many as make the
/// recipe's `collect` decisions, rounded up: N4a's window, so that a rung changes the learner and not the window's
/// length (D4's 4 is the paper's, an ablation here); beta, the space's weights and the aux terms' (5.1, 5.5); the
/// window's draws (5.4); the condition's times ahead (F5); and the judge's sampler: tracking's t0 and its Euler steps
/// (5.8), and whether the judge replans every decision. The defaults are the learner's own.
pub const Recipe = struct {
    enabled: bool = false,
    /// THE ACTION's FORM (dynaflow_plan.md 5.3a; `track.CommandForm`): the tracker's offsets on the reference - G1's
    /// rungs 2 and 3, beside N4a's control - or the pose command, the student's form, which the generative regime
    /// needs: its servo's targets stand on no reference. The run's fleet and the judge's are commanded so.
    command: track.CommandForm = .tracker,
    chunk_decisions: u32 = (learner.Options{}).chunk_decisions,
    window_chunks: u32 = 0,
    beta: f32 = (learner.Options{}).beta,
    /// T's FLOOR (`learner.Options.floor_terms`): on. Off is the objective DF8's first runs trained on.
    floor_terms: bool = (learner.Options{}).floor_terms,
    weights: dynaflow.SpaceWeights = (learner.Options{}).weights,
    aux: dynaflow.AuxWeights = (learner.Options{}).aux,
    draws: dynaflow.WindowDraw = (learner.Options{}).draws,
    times_ahead: []const u32 = (learner.Options{}).times_ahead,
    judge_start_time: f32 = (learner.SamplerSettings{}).start_time,
    judge_steps: u32 = (learner.SamplerSettings{}).steps,
    /// THE JUDGE REPLANS EVERY DECISION (`learner.ActorSettings.replan`): each chunk's first choice played alone, a
    /// fresh chunk at every decision - what the policy tracks with its loop closed every decision. Off: H choices a
    /// chunk, as it trains. The recovery probe's actor plays as the judge's.
    judge_replan: bool = false,
    /// A CHUNK POLICY FROM ANOTHER RUN's FILE (`policy_file_name`; `Run.readPolicy`): its path from this run's folder
    /// ("../03_dynaflow_h3/chunk_policy.znet"), read at the run's start - its trained weights trained on, its average
    /// judged - and refused where it was laid out for another policy or commands otherwise. Empty, the policy starts
    /// from its seed. A dry run reads that run's own dry run's file, or starts from its seed where there is none
    /// (geno_trainer's `resolveStartFile`).
    start_from: []const u8 = "",

    /// What makes the switch impossible to train, by its field's name in a recipe - or null.
    pub fn problem(recipe: Recipe) ?[]const u8 {
        if (recipe.chunk_decisions == 0) {
            return "learner.supertrack.dynaflow.chunk_decisions: 1 or more";
        }
        if (recipe.times_ahead.len == 0) {
            return "learner.supertrack.dynaflow.times_ahead: one time ahead at least";
        }
        const start_usable: bool = recipe.judge_start_time >= 0 and recipe.judge_start_time < 1;
        if (!start_usable) {
            return "learner.supertrack.dynaflow.judge_start_time: from 0 to below 1";
        }
        if (recipe.judge_steps == 0) {
            return "learner.supertrack.dynaflow.judge_steps: 1 or more";
        }
        return null;
    }
};

/// WHAT A DYNAFLOW+ RUN's FLEET MAY NOT HAVE YET, by its field's name in a recipe - or null. Two things the chunk
/// learner does not do: it tells its fleet no training hours (`track.Fleet.tellTraining`, N4a's trainer's), so pushes
/// that wait for a take-off or open along a line would wait for ever - and the skips and blends begin with them; and
/// it reads a chunk's X_1 once, at the chunk's first decision (`dynaflow.ChunkTerms.startChunk`), so a reference that
/// skips or blends inside a chunk leaves the chunk's later blocks behind it. Pushes at a rate from the run's start,
/// their range whole, move no reference and wait for nothing: those it takes.
pub fn fleetProblem(
    pushes: track.Pushes,
    skips: track.ReferenceSkips,
    blends: track.ReferenceBlends,
) ?[]const u8 {
    const pushes_wait: bool = pushes.take_off_seconds > 0 or pushes.full_hours > 0;
    if (pushes_wait) {
        return "learner.supertrack.pushes: DynaFlow+ tells its fleet no training hours yet - take_off_seconds 0 " ++
            "and full_hours 0 (pushes from the run's start, their range whole), or none";
    }
    if (skips.rate_per_second > 0) {
        return "learner.supertrack.skips: a chunk's target is read at its first decision, and a skip inside it " ++
            "leaves it behind - rate_per_second 0 with dynaflow";
    }
    if (blends.rate_per_second > 0) {
        return "learner.supertrack.blends: a chunk's target is read at its first decision, and a blend inside it " ++
            "leaves it behind - rate_per_second 0 with dynaflow";
    }
    return null;
}

/// THE NUMBERS N4a's LEARNER AND DYNAFLOW+'s SHARE, as a SuperTrack recipe names them (`robot_lab.SuperTrackLearner`):
/// the window's decisions (`collect`); the policy's hidden width, the regression's rows, the policy's rate and its slow
/// average's decay an update; the exploration's sigma; the decision's filter; the discount; the simulator's gradient's
/// clip, PODS's step, whether survival counts and the regression's steps; whether the features carry the root target;
/// the seed; and the simulator's gradient's critic - whether the window's end is valued by one, and its settings.
pub const Shared = struct {
    collect: u32,
    policy_hidden: u32,
    rows: u32,
    policy_rate: f32,
    policy_average_decay: f32,
    /// N4a's policy's optimiser (`robot_track_resident.Options.policy_gradient_clip` and the three after it): the
    /// chunk policy steps as N4a's does (`learner.PolicyStep`).
    policy_gradient_clip: f32,
    policy_element_clip: f32,
    policy_beta2: f32,
    policy_muon: bool,
    sigma: f32,
    filter: f32,
    stiffness_filter: f32,
    policy_discount: f32,
    clip_ratio: f32,
    target_step: f32,
    counts_survival: bool,
    regression_steps: u32,
    root_target: bool,
    seed: u64,
    critic: bool,
    critic_options: robot_critic.Options,
};

/// THE CHUNK LEARNER's OPTIONS for `recipe` beside N4a's numbers `shared` (this file's head). The window: the recipe's
/// chunks, or as many of H decisions as cover `collect`. The slow average follows once a round, after the regression's
/// steps, warmed up as N4a's is (`learner.PolicySettings.average_warm_decay`): its keep a round the product of its
/// updates' warmed decays - once warm, the decay an update to the power of those steps (`average_keep`), the average
/// of the same last few hundred updates N4a's follows after each of its own.
pub fn learnerOptions(recipe: Recipe, shared: Shared) learner.Options {
    const chunk_decisions: u32 = @max(recipe.chunk_decisions, 1);
    const chunks_for_collect: u32 = (shared.collect + chunk_decisions - 1) / chunk_decisions;
    const window_chunks: u32 = if (recipe.window_chunks > 0) recipe.window_chunks else chunks_for_collect;
    var average_keep: f32 = 1;
    for (0..shared.regression_steps) |_| {
        average_keep *= shared.policy_average_decay;
    }
    const options: learner.Options = .{
        .chunk_decisions = chunk_decisions,
        .window_chunks = @max(window_chunks, 1),
        .beta = recipe.beta,
        .floor_terms = recipe.floor_terms,
        .weights = recipe.weights,
        .aux = recipe.aux,
        .draws = recipe.draws,
        .times_ahead = recipe.times_ahead,
        .exploration = shared.sigma,
        .filter = shared.filter,
        .stiffness_filter = shared.stiffness_filter,
        .discount = shared.policy_discount,
        .counts_survival = shared.counts_survival,
        .clip_ratio = shared.clip_ratio,
        .target_step = shared.target_step,
        .regression_steps = shared.regression_steps,
        .critic = shared.critic,
        .critic_options = shared.critic_options,
        .policy = .{
            .hidden = shared.policy_hidden,
            .rows = shared.rows,
            .rate = shared.policy_rate,
            .average_keep = average_keep,
            .average_warm_decay = shared.policy_average_decay,
            .seed = shared.seed,
            .step = .{
                .beta2 = shared.policy_beta2,
                .clipped = .{
                    .gradient_clip = shared.policy_gradient_clip,
                    .element_clip = shared.policy_element_clip,
                    .muon_hidden = shared.policy_muon,
                },
            },
        },
        .seed = @truncate(shared.seed),
    };
    return options;
}

/// HOW THE JUDGE's ACTOR PLAYS (`learner.ChunkActor`) for `recipe` and the learner's `options`: the recipe's t0 and
/// Euler steps, the learner's decision filter, its condition's times ahead, its seed.
pub fn actorSettings(recipe: Recipe, options: learner.Options) learner.ActorSettings {
    const settings: learner.ActorSettings = .{
        .sampler = .{
            .start_time = recipe.judge_start_time,
            .steps = recipe.judge_steps,
            .shares = .{ .offsets = options.filter, .stiffnesses = options.stiffness_filter },
        },
        .times_ahead = options.times_ahead,
        .seed = options.seed,
        .replan = recipe.judge_replan,
    };
    return settings;
}

/// ONE JUDGED CLIP's JUDGEMENT (`Run.judgeClip`), as N4a's are taken: from its starts, and whole from its first frame.
pub const ClipJudgement = struct {
    starts: track.Judgement,
    whole: track.Judgement,

    /// Whether the clip was completed whole: its one start ran to the clip's end without falling.
    pub fn isCompleted(judged: ClipJudgement) bool {
        const whole: track.Judgement = judged.whole;
        return whole.failures == 0 and whole.reached_end == whole.starts and whole.starts > 0;
    }
};

/// DYNAFLOW+'s RUN (this file's head). Borrowed: the trainer's fleet, its model and the kit's pipe. Owned: the learner.
/// Generic over the kit's kernel module.
/// THE CHUNK POLICY's FILE in a run's folder (`Run.encodePolicy`), written at each judgement of the policy: the
/// trained weights and their slow average, of the round just judged - what another run starts from.
pub const policy_file_name: []const u8 = "chunk_policy.znet";

pub fn Run(comptime M: type) type {
    return struct {
        const Self = @This();
        const Learner = learner.Learner(M);
        const Actor = learner.ChunkActor(M);

        chunk_learner: *Learner,
        model: *rbt.Model,
        recipe: Recipe,
        /// The judge's fleets' options: N4a's judge's - the task, the action's scale, the body names and the limbs'
        /// stiffness - at the training fleet's decision rate (this file's head).
        judge_options: track.Fleet.Options,
        /// The rounds learned, and the decisions acted in them.
        rounds: u64 = 0,
        decisions: u64 = 0,

        /// A run on the trainer's `fleet` - its characters, clips, task and threads as the recipe made them - its
        /// policy on `pipe`; `normalizer` the features' (the clips', as N4a's); `model` the fleet's, which the judge's
        /// fleets share; `judge_task` the task N4a's judge reads (`robot_geno.tracking_task`). Null where the model
        /// lacks a site the condition reads. Memory: `gpa`'s, freed by `deinit`.
        pub fn init(
            gpa: Allocator,
            pipe: *compute_host.Compute(M),
            model: *rbt.Model,
            fleet: *track.Fleet,
            normalizer: latent.Normalizer,
            judge_task: track.Task,
            recipe: Recipe,
            shared: Shared,
        ) !?Self {
            const sites: dynaflow.ConditionSites = dynaflow.ConditionSites.find(fleet.options.body_names) orelse {
                return null;
            };
            const rule: dynaflow.BlockRule = .{
                .normalizer = normalizer,
                .root_target = shared.root_target,
                .decision_steps = fleet.options.decide_every,
            };
            const options: learner.Options = learnerOptions(recipe, shared);
            const chunk_learner: *Learner = try Learner.init(gpa, pipe, fleet, rule, sites, options);
            const judge_options: track.Fleet.Options = .{
                .action_scale = fleet.options.action_scale,
                .task = judge_task,
                .body_names = fleet.options.body_names,
                .limb_stiffness = fleet.options.limb_stiffness,
                .decide_every = fleet.options.decide_every,
                .command = fleet.options.command,
            };
            const run: Self = .{
                .chunk_learner = chunk_learner,
                .model = model,
                .recipe = recipe,
                .judge_options = judge_options,
            };
            return run;
        }

        pub fn deinit(self: *Self) void {
            self.chunk_learner.deinit();
        }

        /// The decisions a round acts: its window's, every character's.
        pub fn decisionsARound(self: *const Self) u64 {
            const chunk_learner: *const Learner = self.chunk_learner;
            return chunk_learner.window.options.decisions * chunk_learner.fleet.options.envs;
        }

        /// THE CHUNK POLICY AS A FILE's BYTES (`robot_dynaflow_learner.ChunkPolicy.encodeFile`), commanding as the
        /// run's fleet does - what the trainer writes at each judgement (`policy_file_name`). Memory: with `gpa`, the
        /// caller's.
        pub fn encodePolicy(self: *const Self, gpa: Allocator) ![]u8 {
            const chunk_learner: *const Learner = self.chunk_learner;
            return chunk_learner.policy.encodeFile(gpa, chunk_learner.fleet.options.command);
        }

        /// START FROM A CHUNK POLICY's FILE (`encodePolicy`'s bytes, of this run or another;
        /// `robot_dynaflow_learner.ChunkPolicy.readFile`), commanding as the run's fleet does. A refused file leaves
        /// the policy as it was. Memory: `gpa` holds the file's numbers while they are checked.
        pub fn readPolicy(self: *Self, gpa: Allocator, bytes: []const u8) !void {
            const chunk_learner: *Learner = self.chunk_learner;
            try chunk_learner.policy.readFile(gpa, bytes, chunk_learner.fleet.options.command);
        }

        /// ONE ROUND (`robot_dynaflow_learner.Learner.learnRound`), counted.
        pub fn round(self: *Self) !learner.RoundMeasures {
            const measures: learner.RoundMeasures = try self.chunk_learner.learnRound();
            self.rounds += 1;
            self.decisions += self.decisionsARound();
            return measures;
        }

        /// THE CHUNK POLICY JUDGED ON `clip` (this file's head): from a start every `start_spacing` of its frames
        /// (`track.evenStarts`) and whole, from frame 1 - the first a start is defined at, where N4a's judge starts
        /// it - the policy's slow average acting through `ChunkActor`, with the recipe's sampler. Memory: the judge's
        /// fleets in `gpa`, freed; the actors and the starts in `arena`.
        pub fn judgeClip(
            self: *Self,
            gpa: Allocator,
            arena: Allocator,
            clip: *const dance.Clip,
            start_spacing: usize,
        ) !ClipJudgement {
            const played: Actor.Played = self.playedPolicy();
            const settings: learner.ActorSettings = actorSettings(self.recipe, self.chunk_learner.options);
            const starts: []usize = try track.evenStarts(arena, clip, start_spacing);
            const options: track.Fleet.Options = self.judge_options;
            const from_starts: track.Judgement =
                try Actor.judge(gpa, arena, self.model, clip, options, starts, played, settings);
            const whole_start = [_]usize{1};
            const whole: track.Judgement =
                try Actor.judge(gpa, arena, self.model, clip, options, &whole_start, played, settings);
            const judged: ClipJudgement = .{ .starts = from_starts, .whole = whole };
            return judged;
        }

        /// WHAT THE JUDGE PLAYS: the chunk policy's slow average (5.6), read with the learner's rule, layout and
        /// sites.
        fn playedPolicy(self: *const Self) Actor.Played {
            const chunk_learner: *const Learner = self.chunk_learner;
            const played: Actor.Played = .{
                .policy = &chunk_learner.policy,
                .weights = chunk_learner.policy.average,
                .rule = chunk_learner.rule,
                .layout = chunk_learner.layout,
                .sites = chunk_learner.sites,
            };
            return played;
        }

        /// THE CHUNK POLICY's ACTOR FOR THE RECOVERY PROBE on `clip` from `start_count` starts (`track.probeRecovery`,
        /// which makes its own fleets on the judge's options): its slow average playing as it is judged, the actor
        /// made for four characters a start (`ChunkActor.initSized`). Memory: the actor in `arena`; its sizing fleet
        /// in `gpa`, freed.
        pub fn probeActor(
            self: *const Self,
            gpa: Allocator,
            arena: Allocator,
            clip: *const dance.Clip,
            start_count: usize,
        ) !track.Actor {
            const settings: learner.ActorSettings = actorSettings(self.recipe, self.chunk_learner.options);
            const characters: usize = track.RecoveryProbe.charactersFor(start_count);
            const chunk_actor: *Actor = try arena.create(Actor);
            chunk_actor.* = try Actor.initSized(
                gpa,
                arena,
                self.model,
                clip,
                self.judge_options,
                characters,
                self.playedPolicy(),
                settings,
            );
            return chunk_actor.actor();
        }

        /// THE SERVO ALONE on `clip`, as `judgeClip` judges the policy: the baseline its judgements are read against.
        pub fn judgeServo(
            self: *const Self,
            gpa: Allocator,
            arena: Allocator,
            clip: *const dance.Clip,
            start_spacing: usize,
        ) !ClipJudgement {
            const starts: []usize = try track.evenStarts(arena, clip, start_spacing);
            const options: track.Fleet.Options = self.judge_options;
            const from_starts: track.Judgement = try track.judge(gpa, self.model, clip, options, starts, null);
            const whole_start = [_]usize{1};
            const whole: track.Judgement = try track.judge(gpa, self.model, clip, options, &whole_start, null);
            const judged: ClipJudgement = .{ .starts = from_starts, .whole = whole };
            return judged;
        }
    };
}
