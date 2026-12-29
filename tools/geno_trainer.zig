//! geno_trainer.zig - Geno trained to track motion, headless, in a run folder: the training that runs for hours, and
//! the queue that runs a night of them.
//!
//! -- THE FILE --
//!
//! What it holds, in order - each name in quotes is a section's banner, to search for:
//!
//!     a run's folder, its files and log           pathIn, readRunParameters        "The run folder"
//!     failures counted, the run's clock, saving   RecentBatches, ClockReading,     "Counting failures", "The run"
//!                                                 saveStatus, saveAll
//!     the recovery and the returns' probes        probeAndRecord,                  "The probes"
//!                                                 probeReturnsAndRecord
//!     a PPO run                                   judgeNewestPolicy, train         "PPO's path"
//!     characters simulated on the device          DeviceCharacters,                "The characters on the device"
//!                                                 initTeacherPlanning
//!     the command line, a folder's runs read,     TrainerArgs, folderNamesInOrder, "The command line and two runs
//!       two runs compared                         compareRuns                      compared"
//!     Geno, the kernels' check, the learner       GenoBody, checkKernelsAtStart,   "A run's start"
//!       chosen                                    runTraining
//!     the clips a run's tracker follows           FlowClips, LiveSlots, RunClips   "The run's clips"
//!     a folder of runs reported, each run's       writeRunsReport, lyingLiesOfRun  "A folder of runs, reported"
//!       lying clip's lies made
//!     a kinematic flow's phase, before the        minute_take_captures,            "The kinematic flow's phase"
//!       tracker: its files                        writeFlowFile
//!       its takes                                 FlowTakes, makeDatabaseClips     "The flow's takes"
//!       its logs and measures                     FlowLogFile, measureChunkFit     "The flow's logs and measures"
//!       its networks                              FrameLatentNetworks,             "The flow's networks"
//!                                                 ChunkCodeNetworks, FlowNetworks
//!       its training                              trainFlowUpdates                 "Training the flow"
//!       its views and audit                       writeFlowViews, auditFlowClips   "The flow's views and its clips'
//!                                                                                  audit"
//!       the falls and the chosen takes            FallMaker, ChosenSet             "The takes' get-ups, the falls ..."
//!       its views again                           runFlowViews                     "The flow's views written again"
//!       the phase                                 runFlowPhase                     "The flow's phase, run"
//!       the flow kept beside a tracker            keptFlowOf, layLiveFlow          "The flow kept beside a tracker"
//!       the live get-ups                          PoseRing, LiveGetUpLoop          "The live get-ups"
//!       a run that is the flow alone              runFlowAlone                     "A run that is the flow alone"
//!     a SuperTrack run: a round's books           RecentRounds, RoundTotals        "SuperTrack's path"
//!       its judgements' books                     JudgedLists, SuperTrackProgress  "SuperTrack's judgements' books"
//!       saving it                                 saveSuperTrack                   "Saving a SuperTrack run"
//!       its judgements, on their thread           judgeSuperTrackSnapshot,         "SuperTrack's judgements, on a
//!                                                 judgeSuperTrackStudent           thread of their own"
//!       resuming it, its tripwires                resumeSuperTrack, judgeTripwires "Resuming a SuperTrack run ..."
//!       a round reported                          superTrackRoundLine              "A SuperTrack round, reported"
//!       its rounds                                trainSuperTrack                  "SuperTrack's rounds"
//!       the run                                   putCharactersOnDevice,           "A SuperTrack run"
//!                                                 runSuperTrack
//!     a night's runs, one after another           runQueue, trainQueuedRun         "The night's queue"
//!     the program                                 makeDryRunFolder, main           "The program"
//!
//! -- A RUN's FOLDER --
//!
//! A run is a folder. The trainer reads the run's parameters from its `run.zon` (`robot_lab.GenoRun`: the task, the
//! learner with its recipe, the run's own controls), trains as
//! fast as the GPU and the CPU allow - no window, no frames - and writes what it learns into the same folder, so that
//! another program can watch the run while it goes. It trains PPO (DReCon's controller) and SuperTrack, each on a
//! path of its own; a run that chose EfficientTDMPC is refused by name. Every file a run may write is named by
//! `robot_lab.RunFile`. A PPO run's folder:
//!
//!     run.zon          the parameters; written with the defaults when the folder has none
//!     weights          the newest weights (`ppo_track.Trainer.exportWeights`), rewritten whole every few minutes
//!     weights_b<N>     a checkpoint: the weights after batch N, kept every so many minutes
//!     policy           the newest policy (`robot_lab.PolicyFile`), written with the weights - what the lab plays
//!     policy_m<N>      a checkpoint: the policy after N minutes of training, kept with the weights' checkpoint
//!     log.csv          one line per batch, raw counts (steps watched, failures, reward, episodes, assist)
//!     status.zon       where the run is: its state, batches, minutes, the servo's and the recent time to failure
//!     stop             created by anyone: the trainer saves everything and exits
//!
//! A SuperTrack run's folder holds the same `run.zon`, `status.zon` and `stop`, with its own state, logs and
//! checkpoints:
//!
//!     supertrack_state       the whole learner (`Resident.exportState`): networks, Adam's moments, counters, random
//!                            stream - rewritten whole every few minutes
//!     supertrack_state_m<N>  a checkpoint of it after N minutes, the newest four of this start kept
//!     tracker.znet           the tracker as a file of networks (`Resident.exportTracker`, `kit_mlp.NetworkFile`):
//!                            named blocks, each with its shape, no optimiser and no counters - what another run
//!                            starts from, written with the state
//!     flow.znet              a kinematic flow's two networks, the same way (`writeFlowFile`): written once the
//!                            flow's phase has trained them, what another run's flow starts from
//!                            (`robot_lab.FlowReference.start_from`)
//!     policy, policy_m<N>    the newest policy and its checkpoints - a flow run's with its flow correcting it
//!     log.csv                one line per round, a column for every number the learner keeps
//!                            (`robot_lab.SuperTrackLog`)
//!     judge.csv              every judgement, a line per clip, the servo's first (`robot_lab.JudgeLog`)
//!     recovery.csv           every judgement's probe, a line per clip, push speed and direction: kept, fell, lost,
//!                            returned (`robot_lab.RecoveryLog`)
//!     returns.csv            every judgement's returns' probe, a line per start - fallen, drifted, blended, or its
//!                            twin left on the reference: stayed up, back, got up, pose back, place back, its path and
//!                            jerk (`robot_lab.ReturnLog`)
//!     status.zon             also says what stopped being finite in a run the watchdog stopped, the tripwire that
//!                            stopped a run learning nothing (`lab.Tripwire`), and the clip whose policy collapsed,
//!                            when one has
//!
//! Every file is written whole to `<name>.new` and renamed over the old one, so a reader never sees half a file and
//! a run stopped in the middle of a write keeps the previous version. Started again on the same folder, the trainer
//! carries on from the folder's weights and log; weights that do not fit the run's network (another width, another
//! motion) are refused, and the folder is left untouched. The run ends when its `stop` file appears, or after the
//! hours or batches `run.zon` allows; then the last weights, the log and the status are written, and the program
//! exits 0. It exits 1 when it refuses the run - an unreadable `run.zon`, a value out of its range
//! (`robot_lab.GenoRun.problem`), weights that do not fit, a learner its kernel buffers cannot hold - and 2 when the
//! run fails: the GPU or the robot cannot be set up, a file cannot be written, something stopped being finite (the
//! watchdog; the status names it, and the state saved before it is kept), or a tripwire fired after the first rounds -
//! a run that learns nothing (the status names it, and the state is saved as it stood). It exits 4 when the device's
//! kernels differ from their CPU twin at the run's start: nothing is trained, and the same run started with
//! `--skip-kernel-check` trains.
//!
//! A run's folder belongs outside the repository: what a run writes is large and is not source. The recipes kept in
//! the repository are `examples/geno_lab/recipes/<name>.zon`, each copied into a new folder as its `run.zon`:
//!
//!     geno_trainer --run=../geno_runs/first_run
//!
//! A night's runs are trained by the queue: one program for all of them, which trains every run folder of a folder in
//! turn, each by a trainer of its own, starts again a run that failed for the machine's sake, keeps what each trainer
//! said in its run's `console.txt`, and at its deadline asks the running trainer to stop (the section "The night's
//! queue"):
//!
//!     geno_trainer --queue=../geno_runs/night --hours=12

const builtin = @import("builtin");
const std = @import("std");
const Allocator = std.mem.Allocator;
const ArenaAllocator = std.heap.ArenaAllocator;
const Io = std.Io;
const bufPrint = std.fmt.bufPrint;
const ArrayList = std.ArrayList;
const sortSlice = std.mem.sort;
const ascending = std.sort.asc;
const lessThan = std.mem.lessThan;
const parseFloat = std.fmt.parseFloat;
const parseInt = std.fmt.parseInt;
const splitScalar = std.mem.splitScalar;
const basename = std.fs.path.basename;
const dirname = std.fs.path.dirname;
const copyForwards = std.mem.copyForwards;
const concat = std.mem.concat;
const allocPrint = std.fmt.allocPrint;
const lastIndexOfScalar = std.mem.lastIndexOfScalar;
const indexOfScalar = std.mem.indexOfScalar;
const indexOf = std.mem.indexOf;
const z = @import("zimr");
const zm = @import("zm");
const maxInt = zm.maxInt;
const assertf = zm.assertf;
const assertUnreachable = zm.assertUnreachable;
const _f32 = zm._f32;
const _f64 = zm._f64;
const pi = zm.pi;
const _u32 = zm._u32;
const cli = @import("cli");
const zn_mlp = @import("zn_mlp");
/// The kernels at the pages' sizes, for their CPU twin alone: the other side of the check at a run's start
/// (`checkKernelsAtStart`).
const zn_mlp_twin = @import("zn_mlp_twin");
const robotgpu = @import("robotgpu");
const robotgpu_host = @import("robotgpu_host");

const wgpu = z.wgpu;
const vulkan_host = wgpu.vulkan_host;
const codecs = z.codecs;
/// The trainer's files from the asset table (assets/assets.zon; its `assets` module in build.zig's addGenoTrainer):
/// the minute's four clips and their mirror images, and the four takes they are cut from, baked.
const assets = @import("assets");
const rbt = z.robot;
const rmj = z.robot_mjcf;
const mjcf = z.mjcf;
const dance = z.robot_dance;
const track = z.robot_track;
const track_gradient = z.robot_track_gradient;
const robot_critic = z.robot_critic;
const dynaflow = z.robot_dynaflow;
const dynaflow_learner = z.robot_dynaflow_learner;
const dynaflow_trainer = z.robot_dynaflow_trainer;
const robot_ground = z.robot_ground;
const robot_stream = z.robot_stream;
const robot_course = z.robot_course;
const Answers = z.robot_imaginer.Answers;
const Imaginer = z.robot_imaginer.Imaginer;
const Leaders = z.robot_imaginer.Leaders;
const WatchedCourse = robot_course.WatchedCourse;
const CharacterInput = z.character_input.CharacterInput;
const DynaFlowRun = dynaflow_trainer.Run(zn_mlp);
const ppo_track = z.robot_ppo_track;
const geno = z.robot_geno;
const lab = z.robot_lab;
const native_os = z.native_os;
const readWhole = native_os.readWhole;
const writeWhole = native_os.writeWhole;
const fileExists = native_os.fileExists;
const Trainer = ppo_track.Trainer(zn_mlp);
const resident = z.robot_track_resident;
const latent = z.robot_latent;
const latent_kit = z.robot_latent_kit;
const SuperTrackLearner = resident.Resident(zn_mlp);
const eql = std.mem.eql;
const startsWith = std.mem.startsWith;
const trimEnd = std.mem.trimEnd;
const testing = std.testing;
const expect = testing.expect;
const expectEqual = testing.expectEqual;
const expectEqualStrings = testing.expectEqualStrings;
const clamp = zm.clamp;
const isFinite = zm.isFinite;
const quantileOfSorted = zm.quantileOfSorted;
const inf = zm.inf;
const Random = std.Random;

/// The network kernels' SPIR-V: one module holding every entry of `zn_mlp`.
const zn_mlp_spirv: []const u8 = @embedFile("zn_mlp_spv");
/// The network kernels' NATIVE module: `zn_mlp`'s native kernels, the dense products on tensor cores - loaded only
/// when one of them is first dispatched, which only a device offering cooperative matrices sees.
const zn_mlp_native_spirv: []const u8 = @embedFile("zn_mlp_native_spv");
/// The simulator's kernels' SPIR-V: one module holding every entry of `robotgpu`, for a run whose characters are
/// simulated on the device (`lab.TrainingPhysics.device`).
const robotgpu_spirv: []const u8 = @embedFile("robotgpu_spv");
/// The dance on Geno, baked (the asset table's `geno_dance`), as the training page embeds it.
const dance_zclip: []const u8 = assets.geno_dance.bytes();
/// LAFAN1's whole fall and get-up take on Geno (`robot_geno`'s bake), the second clip of a `dance_and_getup` run.
const getup_zclip: []const u8 = assets.geno_getup.bytes();
/// Walking and running on Geno (`robot_geno`'s bake): the rest of a `one_minute` run.
const walk_zclip: []const u8 = assets.geno_walk.bytes();
const run_zclip: []const u8 = assets.geno_run.bytes();
/// Each clip's mirror image, baked beside it (`robot_geno.copyMirroredClip`): a run's mirrored variants.
const dance_mirrored_zclip: []const u8 = assets.geno_dance_mirrored.bytes();
const getup_mirrored_zclip: []const u8 = assets.geno_getup_mirrored.bytes();
const walk_mirrored_zclip: []const u8 = assets.geno_walk_mirrored.bytes();
const run_mirrored_zclip: []const u8 = assets.geno_run_mirrored.bytes();

/// How the trainer ends, as its exit code tells whoever started it: `robot_lab`'s, so the training lab reads the
/// code by the same definition.
const Exit = lab.TrainerExit;

// ---- The run folder ----
//
// The folder's files, their names and the log's columns are `robot_lab`'s (`RunFile`, `RunLog`): the training lab
// reads what this program writes, by the same definitions.

const RunFile = lab.RunFile;
const RunLog = lab.RunLog;

const RunState = lab.RunState;
const RunStatus = lab.RunStatus;

/// The path of `name` in the run folder, in `arena`.
fn pathIn(
    arena: Allocator,
    folder: []const u8,
    name: []const u8,
) Allocator.Error![]const u8 {
    return std.fs.path.join(arena, &.{ folder, name });
}

/// A PATH A RECIPE NAMES FROM ITS RUN's FOLDER ("../../getups", "../01_everything/flow.znet"), or a whole path as it
/// is: joined to `folder` and resolved on paper (`std.fs.path.resolveAlloc`) - every "." and every ".." that has a
/// folder to climb out of taken out, no file system asked - so the path a file is opened by never climbs, and opens
/// the same on every system. Memory: the path in `arena`.
fn resolvedPathIn(
    arena: Allocator,
    folder: []const u8,
    named: []const u8,
) Allocator.Error![]const u8 {
    return std.fs.path.resolveAlloc(arena, &.{ folder, named });
}

/// The path of the run file `file` in the run folder, in `arena`.
fn runFilePath(
    arena: Allocator,
    folder: []const u8,
    file: RunFile,
) Allocator.Error![]const u8 {
    return pathIn(arena, folder, file.fileName());
}

/// Prints one line of the run's progress: through a buffer of a usual line's size, written out whenever it fills, so
/// that a longer line - a refusal quoting the run file's fields - is printed whole, in pieces.
fn say(io: Io, comptime format: []const u8, arguments: anytype) void {
    var line_buffer: [512]u8 = undefined;
    var stdout_writer: Io.File.Writer = Io.File.stdout().writerStreaming(io, &line_buffer);
    const writer: *Io.Writer = &stdout_writer.interface;
    writer.print(format ++ "\n", arguments) catch return;
    writer.flush() catch return;
}

/// The run's parameters from the folder's `run.zon` (`lab.GenoRun`) - written
/// there with every default when the folder has none, so that every run folder states what it trains, its learner
/// included. Null, after saying why, when the file cannot be read
/// as a run. Memory: two allocators, as the ZON parser takes them (`lab.GenoRun.parse`) - `gpa` the parser's working
/// memory, freed before it returns; `arena` everything else: the file's text, its path, a default run's text, a
/// refusal's description, and the run's own slices (the judge's rows, the probe's speeds). The run returned points
/// into `arena`, which must last as long as the run is read - the whole training, for the trainer's run.
fn readRunParameters(
    gpa: Allocator,
    arena: Allocator,
    io: Io,
    folder: []const u8,
) !?lab.GenoRun {
    const run_path: []const u8 = try runFilePath(arena, folder, .parameters);
    const source: []u8 = try readWhole(arena, io, run_path, RunFile.most_bytes) orelse {
        const defaults: lab.GenoRun = .{};
        var text: Io.Writer.Allocating = .init(arena);
        try defaults.write(&text.writer);
        try text.writer.writeAll("\n");
        try writeWhole(arena, io, run_path, text.written());
        const run_file_name: []const u8 = RunFile.parameters.fileName();
        say(io, "geno_trainer: no {s} in {s} - wrote one with every default", .{ run_file_name, folder });
        return defaults;
    };
    const terminated_source: [:0]const u8 = try arena.dupeSentinel(u8, source, 0);
    var failure: lab.GenoRun.ParseFailure = .{ .description = "" };
    return lab.GenoRun.parse(gpa, arena, terminated_source, &failure) catch |err| switch (err) {
        error.ParseZon => {
            say(io, "geno_trainer: refused: {s}", .{failure.description});
            return null;
        },
        error.OutOfMemory => err,
    };
}

// ---- Counting failures ----

/// Physics steps per second of the trainer's Geno: what turns steps watched into seconds of character-time.
fn physicsStepsPerSecond(trainer: *const Trainer) f32 {
    return 1.0 / trainer.m.opt.timestep;
}

/// The recent batches' steps watched and failures, kept in a ring.
const RecentBatches = struct {
    /// How many recent batches the recent time to failure is estimated over: the log's own window, the same for the
    /// page and the lab's curves.
    const window_batches: usize = RunLog.window_batches;

    steps_watched: [window_batches]u64 = @splat(0),
    failures: [window_batches]u32 = @splat(0),
    count: usize = 0,

    fn add(self: *RecentBatches, stats: ppo_track.Stats) void {
        const slot: usize = self.count % window_batches;
        self.steps_watched[slot] = stats.exposure;
        self.failures[slot] = stats.failures;
        self.count += 1;
    }

    /// Seconds between failures over the window (`ppo_track.secondsToFailure`); null while nothing in it failed.
    fn secondsToFailure(self: *const RecentBatches, physics_steps_per_second: f32) ?f32 {
        var steps_watched: u64 = 0;
        var failures: u64 = 0;
        const counted: usize = @min(self.count, window_batches);
        for (0..counted) |slot| {
            steps_watched += self.steps_watched[slot];
            failures += self.failures[slot];
        }
        return ppo_track.secondsToFailure(steps_watched, failures, physics_steps_per_second);
    }
};

// ---- The run ----

/// A MOMENT ON A RUN's CLOCK: the wall clock and the time the machine's share has rested the device so far
/// (`z.MachineShare`), read together. Two readings give the working time between them - the wall time less the rests
/// - which is what a run's clock counts: its time limits, its curriculum by hours, its saves and its logged times
/// follow the work done, whatever share of the machine the run had. Without a share no rest is ever taken, and the
/// working time is the wall time.
const ClockReading = struct {
    wall_ms: f64 = 0,
    slept_ms: f64 = 0,

    fn now(machine_share: ?*const z.MachineShare) ClockReading {
        const slept_ms: f64 = if (machine_share) |share| share.slept_ms else 0;
        const reading: ClockReading = .{ .wall_ms = wgpu.nowMs(), .slept_ms = slept_ms };
        return reading;
    }

    /// The working milliseconds from `earlier` to `later`: the wall time between them less the rests in it.
    fn workingMsSince(later: ClockReading, earlier: ClockReading) f64 {
        const wall_ms: f64 = later.wall_ms - earlier.wall_ms;
        const rested_ms: f64 = later.slept_ms - earlier.slept_ms;
        return wall_ms - rested_ms;
    }
};

/// Where a run is between batches: its log, its recent failures, the servo's measure, and when it last saved,
/// checkpointed and reported. Plain state - no allocator, no `Io`, no trainer: the functions below take those, and
/// the run's folder, as their arguments.
const RunProgress = struct {
    /// The run's clip, as the judge's and the probe's lines name it: its motion's label.
    clip_label: []const u8 = "dance",
    log: ArrayList(u8) = .empty,
    recent: RecentBatches = .{},
    servo_seconds_to_failure: ?f32 = null,
    last_stats: ppo_track.Stats = .{ .decisions = 0, .steps = 0, .mean_reward = 0, .episodes = 0, .mean_episode = 0 },
    /// The machine's share the run keeps to, whose rests its clock leaves out (`ClockReading`); null for a run that
    /// takes the whole machine.
    machine_share: ?*const z.MachineShare = null,
    /// The clock when training started, and the minutes trained before it by earlier starts.
    started: ClockReading = .{},
    minutes_before_this_start: f32 = 0,
    /// Whether this start has saved yet: its first batch always does, so that a run restarted by hand shows its new
    /// start at once.
    has_saved_this_start: bool = false,
    /// Whether this start's first policy file was read back and found to play as the trainer acts
    /// (`policyPlaysAsTrained`).
    has_checked_policy_this_start: bool = false,
    saved_at_minutes: f32 = 0,
    /// The batch of the newest checkpoint, so that none is kept twice at one; 0 before any.
    checkpointed_at_iteration: u64 = 0,
    /// The run's judgements as `judge.csv` holds them (`lab.JudgeLog`): the servo's line, then one per judgement of
    /// the newest policy - grown with the program's `gpa`, and freed with the log.
    judgements: ArrayList(u8) = .empty,
    /// The run's recovery probes as `recovery.csv` holds them (`lab.RecoveryLog`): the servo's lines, then one set
    /// per judgement.
    recoveries: ArrayList(u8) = .empty,
    /// The batch of the newest judgement, so that none is made twice at one; 0 before any - no batch 0 is judged.
    judged_at_iteration: u64 = 0,
    /// Wall-clock milliseconds of the last progress line printed (`reportProgress`).
    reported_at_ms: f64 = 0,
};

/// The minutes the run has trained, over every start: working minutes, the machine's share's rests left out.
fn trainingMinutes(progress: *const RunProgress) f32 {
    const elapsed_ms: f64 = ClockReading.now(progress.machine_share).workingMsSince(progress.started);
    const elapsed_minutes: f32 = @floatCast(elapsed_ms / 60_000.0);
    return progress.minutes_before_this_start + elapsed_minutes;
}

/// The folder's `status.zon`: where the run is, written whole.
fn saveStatus(
    arena: Allocator,
    io: Io,
    folder: []const u8,
    trainer: *const Trainer,
    progress: *const RunProgress,
    state: RunState,
) !void {
    const status: RunStatus = .{
        .state = state,
        .batches = trainer.iterations,
        .steps = trainer.steps,
        .training_minutes = trainingMinutes(progress),
        .servo_seconds_to_failure = progress.servo_seconds_to_failure,
        .recent_seconds_to_failure = progress.recent.secondsToFailure(physicsStepsPerSecond(trainer)),
        .assist = progress.last_stats.assist,
        .written_at_seconds = native_os.wallClockSeconds(io),
    };
    var text: Io.Writer.Allocating = .init(arena);
    try std.zon.stringify.serialize(status, .{}, &text.writer);
    try text.writer.writeAll("\n");
    const status_path: []const u8 = try runFilePath(arena, folder, .status);
    try writeWhole(arena, io, status_path, text.written());
}

/// The run's policy (`lab.GenoPolicy`): PPO's actor made from the trainer's latest readback - the parameters the
/// weights file holds, not the actor's CPU copy, which can lag the readback by an update - with its normaliser and
/// the controller's range, scale and filter. Memory: the policy's arrays are in `arena`, the caller's scratch - freed
/// with it, nothing to `deinit`.
fn trainerPolicy(arena: Allocator, trainer: *Trainer) !lab.GenoPolicy {
    const params: []const f32 = trainer.ppo.pipe.readLatest(.params) orelse {
        return error.NoReadback;
    };
    if (params.len < trainer.ppo.param_count) {
        return error.NoReadback;
    }
    const parts: lab.PpoPolicyParts = .{
        .kit_parameters = params,
        .actor_layer_offsets = trainer.ppo.p_off,
        .observation_size = trainer.n_obs,
        .hidden_width = trainer.options.hidden,
        .action_size = trainer.env.subset.dofs,
        .observation_normalizer = if (trainer.options.normalize) trainer.observation_normalizer else null,
        .action_limit = trainer.env.options.action_limit,
        .action_scale = trainer.env.options.action_scale,
        .filter_beta = trainer.env.options.beta,
        .decimation = trainer.env.options.decimation,
    };
    return lab.policyOfPpo(arena, parts);
}

/// The run's policy (`trainerPolicy`) written in the folder under `name` (`lab.PolicyFile`): a new file, renamed over
/// any old one. Memory: the policy, its file's bytes and the path in `arena`, the caller's scratch.
fn savePolicy(
    arena: Allocator,
    io: Io,
    folder: []const u8,
    trainer: *Trainer,
    name: []const u8,
) !void {
    const policy: lab.GenoPolicy = try trainerPolicy(arena, trainer);
    const bytes: []u8 = try lab.PolicyFile.encode(arena, &policy);
    const path: []const u8 = try pathIn(arena, folder, name);
    try writeWhole(arena, io, path, bytes);
}

/// Whether the folder's policy file plays as the trainer acts: read back, decoded, and asked for its action on every
/// environment's observation now, against the trainer's own answer - its normaliser, its actor's mean on the same
/// parameters (the actor's CPU copy brought to the readback first, `syncWeights`), the controller's clamp - bit for
/// bit. Run once a start, after the first save: a policy file that plays otherwise is the program's fault, not the
/// training's, and the run fails rather than leave a file the lab would play wrongly. Memory: the file, the policy
/// and the buffers in `arena`, the caller's scratch.
fn policyPlaysAsTrained(
    arena: Allocator,
    io: Io,
    folder: []const u8,
    trainer: *Trainer,
) !bool {
    _ = trainer.ppo.syncWeights();
    const path: []const u8 = try pathIn(arena, folder, RunFile.policy_name);
    const bytes: []u8 = try native_os.readWhole(arena, io, path, RunFile.most_bytes) orelse {
        return false;
    };
    const policy: lab.GenoPolicy = try lab.PolicyFile.decode(arena, bytes);
    const observation: []f32 = try arena.alloc(f32, trainer.n_obs);
    const normalized: []f32 = try arena.alloc(f32, trainer.n_obs);
    const trainer_action: []f32 = try arena.alloc(f32, trainer.env.subset.dofs);
    const policy_action: []f32 = try arena.alloc(f32, trainer.env.subset.dofs);
    const scratch: lab.PolicyScratch = try .init(arena, &policy);
    const limit: f32 = trainer.env.options.action_limit;
    for (0..trainer.env.options.envs) |env| {
        trainer.env.observe(env, observation);
        @memcpy(normalized, observation);
        trainer.normalizeObservation(normalized);
        trainer.ppo.actMean(normalized, trainer_action);
        for (trainer_action) |*component| {
            component.* = clamp(component.*, -limit, limit);
        }
        lab.policyMeanAction(&policy, observation, &.{}, scratch, policy_action);
        if (!eql(f32, trainer_action, policy_action)) {
            return false;
        }
    }
    return true;
}

/// The newest weights, the policy, the log and the status, each written whole. Memory: all of it in `arena` - the
/// weights' bytes, the policy and its file, the paths - scratch for this save, which the caller resets after it.
fn saveAll(
    arena: Allocator,
    io: Io,
    folder: []const u8,
    trainer: *Trainer,
    progress: *RunProgress,
    state: RunState,
) !void {
    // The parameters read back, and the counters beside them, of the same update.
    trainer.waitForReadback();
    const weights_bytes: []u8 = try trainer.exportWeights(arena);
    const weights_path: []const u8 = try runFilePath(arena, folder, .weights);
    try writeWhole(arena, io, weights_path, weights_bytes);
    try savePolicy(arena, io, folder, trainer, RunFile.policy_name);
    const log_path: []const u8 = try runFilePath(arena, folder, .log);
    try writeWhole(arena, io, log_path, progress.log.items);
    try saveStatus(arena, io, folder, trainer, progress, state);
    progress.has_saved_this_start = true;
    progress.saved_at_minutes = trainingMinutes(progress);
}

/// The weights kept as a checkpoint under the batch that trained them, `weights_b<N>`, and the policy under the same
/// batch - a PPO run's iteration - `policy_i<N>`. Memory: the weights' bytes, the policy and the paths in `arena`, the
/// caller's scratch.
fn saveCheckpoint(
    arena: Allocator,
    io: Io,
    folder: []const u8,
    trainer: *Trainer,
    progress: *RunProgress,
) !void {
    trainer.waitForReadback();
    const weights_bytes: []u8 = try trainer.exportWeights(arena);
    var name_buffer: RunFile.NameBuffer = undefined;
    const name: []const u8 = RunFile.checkpointName(trainer.iterations, &name_buffer);
    const checkpoint_path: []const u8 = try pathIn(arena, folder, name);
    try writeWhole(arena, io, checkpoint_path, weights_bytes);
    var policy_name_buffer: RunFile.NameBuffer = undefined;
    const policy_name: []const u8 = RunFile.policyCheckpointName(trainer.iterations, &policy_name_buffer);
    try savePolicy(arena, io, folder, trainer, policy_name);
    progress.checkpointed_at_iteration = trainer.iterations;
}

/// Whether `folder`'s stop file is there (`RunFile.stop`): a person's, or the queue's at its deadline. Memory: scratch
/// with `gpa`, freed before the return.
fn isStopAsked(gpa: Allocator, io: Io, folder: []const u8) !bool {
    const stop_path: []const u8 = try runFilePath(gpa, folder, .stop);
    defer gpa.free(stop_path);
    return fileExists(io, stop_path);
}

/// Whether the run must end now, and how: its folder's `stop` file, or its limits.
fn endState(
    arena: Allocator,
    io: Io,
    folder: []const u8,
    parameters: lab.PpoRun,
    trainer: *const Trainer,
    progress: *const RunProgress,
) !?RunState {
    const stop_path: []const u8 = try runFilePath(arena, folder, .stop);
    if (fileExists(io, stop_path)) {
        return .stopped;
    }
    const hours_trained: f32 = trainingMinutes(progress) / 60.0;
    const hour_limit: f32 = parameters.stop_after_hours;
    const batch_limit: u64 = parameters.stop_after_batches;
    const is_past_hours: bool = hour_limit > 0 and hours_trained >= hour_limit;
    const is_past_batches: bool = batch_limit > 0 and trainer.iterations >= batch_limit;
    return if (is_past_hours or is_past_batches) .finished else null;
}

/// Column `column_index` (from 0) of the log's last line, or null when the log has no such column - an empty log, or
/// one whose last line is its header.
fn lastLoggedColumn(log_text: []const u8, column_index: usize) ?[]const u8 {
    const trimmed: []const u8 = std.mem.trimEnd(u8, log_text, "\n");
    const last_newline: ?usize = std.mem.lastIndexOfScalar(u8, trimmed, '\n');
    const last_line_start: usize = if (last_newline) |newline| newline + 1 else 0;
    const last_line: []const u8 = trimmed[last_line_start..];
    var columns: std.mem.SplitIterator(u8, .scalar) = splitScalar(u8, last_line, ',');
    for (0..column_index) |_| {
        _ = columns.next() orelse return null;
    }
    return columns.next();
}

/// The training minutes on the log's last line - its second column, in every learner's log - or zero for a log with
/// no lines yet.
fn lastLoggedMinutes(log_text: []const u8) f32 {
    const minutes_text: []const u8 = lastLoggedColumn(log_text, 1) orelse return 0;
    return parseFloat(f32, minutes_text) catch 0;
}

// ---- The probes ----
//
// What every learner's judgement runs beside its judge: the recovery probe (pushes while tracking) and the returns'
// probe (starts apart from the reference, followed back), each written a line a clip into its own file.

/// What a recovery probe (or a judgement) puts through its pushes: the servo alone, a policy file's policy, or a
/// learner's own judging actor - a flow run's (`judgesWithLearnerActor`).
const ProbedController = union(enum) {
    servo,
    policy: *const lab.GenoPolicy,
    learner_actor: LearnerActor,
    /// The student flow alone (`Resident.studentJudgeActor`), on the learner's own fleet as `learner_actor` is.
    student: LearnerActor,

    /// A learner acting itself, and the fleet it is judged on: the judge's task at the learner's own action scale,
    /// clock and action - its limbs' stiffnesses where its run has them (`learnerJudgeFleet`).
    const LearnerActor = struct {
        actor: track.Actor,
        fleet_options: track.Fleet.Options,
    };
};

/// THE FLEET A SUPERTRACK LEARNER IS JUDGED ON WHEN IT ACTS ITSELF (`ProbedController.learner_actor`): the judge's
/// task, and the learner's own action scale, clock and action width - a run whose action carries a stiffness per limb
/// is judged with it, each limb's servo at the stiffness the policy gives. Everything else is a fleet's default: no
/// pushes but the probe's own, no aftermath, no curriculum.
fn learnerJudgeFleet(
    settings: lab.SuperTrackLearner,
    task: track.Task,
    body_names: []const []const u8,
) track.Fleet.Options {
    return .{
        .action_scale = settings.action_scale,
        .task = task,
        .body_names = body_names,
        .decide_every = settings.decide_every,
        .limb_stiffness = settings.limb_stiffness,
    };
}

/// The recovery probe of `policy` - or of the servo alone - on the judge's starts (`lab.probePolicy`, every speed of
/// the probe in its four directions), its lines added to `recoveries` (the header first, when it is empty) and the run
/// file `recoveries_file` - `recovery.csv`, or the student's `student_recovery.csv` - rewritten whole in `folder`
/// (nothing written where it is null: `--judge-saved`), and each speed said, its directions pooled and then apart.
/// Read beside the judge: the judge says how long the policy keeps the reference undisturbed, the probe how it comes
/// back when pushed. Memory: the actor in `arena`; the probe's fleets with `gpa`, freed before it returns; the lines
/// grow in `recoveries` with `gpa`, as its owner's.
fn probeAndRecord(
    gpa: Allocator,
    arena: Allocator,
    io: Io,
    folder: ?[]const u8,
    model: *rbt.Model,
    body_names: []const []const u8,
    clip: *const dance.Clip,
    clip_label: []const u8,
    probed: ProbedController,
    judge_settings: lab.PolicyJudgeSettings,
    probe: track.RecoveryProbe,
    recoveries: *ArrayList(u8),
    recoveries_file: RunFile,
    batches: u64,
    minutes: f32,
) !void {
    const bands: []track.RecoveryBand = try arena.alloc(track.RecoveryBand, probe.bandCount());
    switch (probed) {
        .servo => try lab.probePolicy(gpa, arena, model, body_names, clip, null, judge_settings, probe, bands),
        .policy => |policy| {
            try lab.probePolicy(gpa, arena, model, body_names, clip, policy, judge_settings, probe, bands);
        },
        .learner_actor, .student => |learner_actor| {
            // The learner's own fleet under the judge's task, acted on by the learner itself.
            try track.probeRecovery(
                gpa,
                model,
                clip,
                learner_actor.fleet_options,
                judge_settings.starts,
                learner_actor.actor,
                probe,
                bands,
            );
        },
    }
    if (recoveries.items.len == 0) {
        try recoveries.appendSlice(gpa, lab.RecoveryLog.header);
    }
    try lab.RecoveryLog.appendLines(gpa, recoveries, batches, minutes, clip_label, bands);
    if (folder) |run_folder| {
        const recoveries_path: []const u8 = try runFilePath(arena, run_folder, recoveries_file);
        try writeWhole(arena, io, recoveries_path, recoveries.items);
    }
    const probed_controller: []const u8 = switch (probed) {
        .servo => "the servo",
        .policy => "the policy",
        .learner_actor => "the learner's actor",
        .student => "the student flow",
    };
    for (0..probe.speeds.len) |speed_index| {
        // The speed's four directions pooled, then each direction's share come back from.
        const speed_bands: []track.RecoveryBand = track.RecoveryProbe.speedBands(bands, speed_index);
        const band: track.RecoveryBand = .pooled(speed_bands);
        const probe_format: []const u8 = "recovery probe, {s}: pushed {d:.1} m/s, {d} pushes - kept {d:.2}," ++
            " stayed up {d:.2}, tracking back {d:.2} in {d:.2} s; came back {d:.2} (ahead {d:.2}, left {d:.2}," ++
            " behind {d:.2}, right {d:.2})";
        say(io, probe_format, .{
            probed_controller,
            band.speed,
            band.pushes,
            band.keptShare(),
            band.stayedUpShare(),
            band.recoveryRate(),
            band.meanRecoverySeconds(),
            band.cameBackShare(),
            speed_bands[@backingInt(track.PushDirection.ahead)].cameBackShare(),
            speed_bands[@backingInt(track.PushDirection.left)].cameBackShare(),
            speed_bands[@backingInt(track.PushDirection.behind)].cameBackShare(),
            speed_bands[@backingInt(track.PushDirection.right)].cameBackShare(),
        });
        if (band.returned == 0) {
            continue;
        }
        const return_format: []const u8 = "recovery probe, {s}: pushed {d:.1} m/s - {d} of {d} losses returned, in" ++
            " {d:.2} s, the action changing {d:.2} a second, the root's jerk {d:.0} m/s^3";
        say(io, return_format, .{
            probed_controller,
            band.speed,
            band.returned,
            band.lost,
            band.meanReturnSeconds(),
            band.meanReturnActionRate(),
            band.meanReturnJerk(),
        });
    }
}

/// THE WAYS' CLIPS AMONG A RUN's (`track.WayClips`): the get-up, the walk and the run, found by their labels
/// (`lab.GenoMotion.clipLabels`) among the judged clips, each with its mirror image where the run holds the mirror
/// images after the judged clips - `mirrored_count` of them, every judged clip's (`RunClips`: a judged clip's image at
/// its index plus the judged count). The count is the run's own, never read off the number of clips: a flow's
/// rollouts after the judged clips are no mirror images. Null where the run has neither a get-up nor a walk: a ways'
/// probe would have no way to show.
fn wayClipsOf(judged_labels: []const []const u8, mirrored_count: usize) ?track.WayClips {
    const judged_count: usize = judged_labels.len;
    const has_mirror_images: bool = mirrored_count == judged_count;
    var way_clips: track.WayClips = .{};
    for (judged_labels, 0..) |label, index| {
        const image: ?usize = if (has_mirror_images) judged_count + index else null;
        if (eql(u8, label, "get-up")) {
            way_clips.get_up = index;
            way_clips.get_up_mirrored = image;
        } else if (eql(u8, label, "walk")) {
            way_clips.walk = index;
            way_clips.walk_mirrored = image;
        } else if (eql(u8, label, "run")) {
            way_clips.run = index;
            way_clips.run_mirrored = image;
        }
    }
    const has_a_way: bool = way_clips.get_up != null or way_clips.walk != null;
    return if (has_a_way) way_clips else null;
}

/// THE RETURN's POTENTIAL AT THE CLIPS' OWN RATES: `potential`, a recipe's, with the seconds of its rise and the
/// speed of its walk read from the run's own ways (`track.wayRatesOf` over `fleet`'s clips `way_clips` names) - the
/// two of its numbers that are a motion's own - and said beside the recipe's. A rate no clip gives stays the
/// recipe's; so does a rise too short for the potential to fall as a head rises (`rbt.ReturnPotential.
/// secondsToReturn`: the rise must outlast a quarter turn), which is said too. Memory: the ways' menu with `gpa`,
/// freed before the return.
fn potentialAtTheClipsRates(
    gpa: Allocator,
    io: Io,
    fleet: *track.Fleet,
    way_clips: track.WayClips,
    potential: rbt.ReturnPotential,
) !rbt.ReturnPotential {
    const rule: track.WayRule = .{};
    const probe_shares: track.ReturnProbe = .{};
    const rise_shares: track.RiseShares = .{
        .lying_share = probe_shares.lying_share,
        .standing_share = probe_shares.standing_share,
    };
    var menu: track.WayMenu = try track.wayMenu(gpa, fleet, way_clips, rule, rise_shares.lying_share);
    defer menu.deinit(gpa);
    var rates: track.WayRates = try track.wayRatesOf(gpa, fleet, way_clips, &menu, rise_shares);
    const quarter_turn_seconds: f32 = 0.5 * pi / potential.turn_rate;
    if (rates.rise_seconds) |clip_rise_seconds| {
        if (clip_rise_seconds <= quarter_turn_seconds) {
            say(io, "geno_trainer: the get-up rises in {d:.2} s, no longer than a quarter turn's {d:.2} s - the " ++
                "potential keeps the recipe's rise", .{ clip_rise_seconds, quarter_turn_seconds });
            rates.rise_seconds = null;
        }
    }
    const at_the_clips: rbt.ReturnPotential = rates.appliedTo(potential);
    say(io, "geno_trainer: the return's potential at the clips' rates - a rise of {d:.2} s (the recipe's {d:.2}), " ++
        "a walk of {d:.2} m/s (the recipe's {d:.2})", .{
        at_the_clips.rise_seconds,
        potential.rise_seconds,
        at_the_clips.walk_speed,
        potential.walk_speed,
    });
    return at_the_clips;
}

/// THE WAYS' CODE OF A RUN's BODY (`track.WayCodeDirections`): the four directions of the action's noise a way's code
/// is read along - its side, its kind, its frame, its speed - built on the body's own mirror of an action
/// (`rbt.ActionMirror` of `model`, with a stiffness per limb after the joints' numbers where the run's action
/// carries them) and drawn from the code's own seed (`track.CodedWays.directions_seed`): the same directions for
/// every run of the body, so that whatever is taught under a code in one run reads it alike in another. The errors
/// a body gives are its own - no mirror image of itself (`error.BodyHasNoMirrorImage`), a joint whose mirrored axis
/// its partner cannot turn about (`error.JointAxisNotMirrored`), an action with no side to read
/// (`error.ActionTooPlainForACode`) - and the caller's to say. Memory: the directions' rows from `gpa`, the caller's
/// to free (`deinit`); the mirror is freed before the return.
fn wayCodeDirectionsOf(
    gpa: Allocator,
    model: *const rbt.Model,
    limb_stiffness: bool,
) !track.WayCodeDirections {
    const mirror_settings: rbt.ActionMirror.Settings = .{
        .rest_facing = geno.tracking_task.rest_facing,
        .limb_stiffness = limb_stiffness,
    };
    var mirror: rbt.ActionMirror = try .init(gpa, model, mirror_settings);
    defer mirror.deinit(gpa);
    const coded: track.CodedWays = .{};
    const directions: track.WayCodeDirections = try .init(gpa, mirror, coded.directions_seed);
    return directions;
}

/// THE RETURNS' PROBE's LINES SAID, a line a kind of start its starts pooled (`track.ReturnSummary`): how many came
/// back and when, stayed up, got up, had their pose and their place back, and the path and the jerk on the way -
/// `probed_controller` and `clip_label` naming what was probed where. A kind with no starts is not said.
fn sayReturnSummaries(
    io: Io,
    probed_controller: []const u8,
    clip_label: []const u8,
    lines: []const track.ReturnLine,
) void {
    const kinds = [_]track.ReturnKind{ .fallen, .drifted, .blended, .on_reference };
    for (kinds) |kind| {
        const summary: track.ReturnSummary = .of(lines, kind);
        if (summary.starts == 0) {
            continue;
        }
        const returns_format: []const u8 = "returns' probe, {s}, {s}: {t} - {d} starts, back {d:.2} in {d:.2} s;" ++
            " stayed up {d:.2}, got up {d:.2} in {d:.2} s, pose back {d:.2}, place back {d:.2} in {d:.2} s; the" ++
            " path {d:.2} of the straight line, the jerk {d:.2} of the reference's";
        say(io, returns_format, .{
            probed_controller,
            clip_label,
            kind,
            summary.starts,
            summary.share(summary.back),
            summary.meanSeconds(summary.back_steps_sum, summary.back),
            summary.share(summary.stayed_up),
            summary.share(summary.got_up),
            summary.meanSeconds(summary.got_up_steps_sum, summary.got_up),
            summary.share(summary.pose_back),
            summary.share(summary.place_back),
            summary.meanSeconds(summary.place_back_steps_sum, summary.place_back),
            summary.pathRatio(),
            summary.excessJerk(),
        });
    }
}

/// The returns' probe of `probed` - or of the servo alone - on `clips[judged_clip]` (`lab.probePolicyReturns`,
/// `track.probeReturns`): every clip of `clips` in the probe's fleet, the fallen starts lying as `clips[lying_clip]`
/// lies, from the starts of `judge_settings`. Its lines are added to `returns` (the header first, when it is empty),
/// `returns.csv` rewritten whole in `folder` (nothing written where it is null: `--judge-saved`), and each kind said,
/// its starts pooled (`track.ReturnSummary`). Read beside the judge
/// and the recovery probe: they say how long a policy keeps its reference and how it comes back from a push, the
/// returns how it comes back from apart. Memory: the actor in `arena`; the probe's fleet and its lines with `gpa`,
/// freed before it returns; the text grows in `returns` with `gpa`, as its owner's.
fn probeReturnsAndRecord(
    gpa: Allocator,
    arena: Allocator,
    io: Io,
    folder: ?[]const u8,
    model: *rbt.Model,
    body_names: []const []const u8,
    clips: []const *const dance.Clip,
    judged_clip: usize,
    lying_clip: ?usize,
    clip_label: []const u8,
    probed: ProbedController,
    judge_settings: lab.PolicyJudgeSettings,
    probe: track.ReturnProbe,
    returns: *ArrayList(u8),
    batches: u64,
    minutes: f32,
) !void {
    var lines: ArrayList(track.ReturnLine) = .empty;
    defer lines.deinit(gpa);
    const settings: lab.PolicyJudgeSettings = judge_settings;
    switch (probed) {
        .servo, .policy => {
            // The servo alone, or the policy's file as the lab plays it.
            const policy: ?*const lab.GenoPolicy = if (probed == .policy) probed.policy else null;
            try lab.probePolicyReturns(
                gpa,
                arena,
                model,
                body_names,
                clips,
                judged_clip,
                lying_clip,
                policy,
                settings,
                probe,
                &lines,
            );
        },
        .learner_actor, .student => |learner_actor| {
            // The learner's own fleet under the judge's task, acted on by the learner itself.
            try track.probeReturns(
                gpa,
                model,
                clips,
                judged_clip,
                lying_clip,
                learner_actor.fleet_options,
                settings.starts,
                learner_actor.actor,
                probe,
                &lines,
            );
        },
    }
    if (returns.items.len == 0) {
        try returns.appendSlice(gpa, lab.ReturnLog.header);
    }
    try lab.ReturnLog.appendLines(gpa, returns, batches, minutes, clip_label, lines.items);
    if (folder) |run_folder| {
        const returns_path: []const u8 = try runFilePath(arena, run_folder, .returns);
        try writeWhole(arena, io, returns_path, returns.items);
    }
    const probed_controller: []const u8 = switch (probed) {
        .servo => "the servo",
        .policy => "the policy",
        .learner_actor => "the learner's actor",
        .student => "the student flow",
    };
    sayReturnSummaries(io, probed_controller, clip_label, lines.items);
    // The live probe's get-ups (`track.ReturnProbe.live_rises`): how many its fallen starts asked for, and were given.
    if (probe.live_rises != null) {
        const fallen: track.ReturnSummary = .of(lines.items, .fallen);
        say(io, "returns' probe, {s}, {s}: {d} live get-ups given of {d} asked, for {d} fallen starts", .{
            probed_controller,
            clip_label,
            fallen.live_given,
            fallen.live_asked,
            fallen.starts,
        });
    }
}

/// ONE CLIP's RETURNS' PROBES IN A JUDGEMENT (`judgeSuperTrackSnapshot`): what each of them shares - the run's folder,
/// the model and its bodies, every clip of the run in the probe's fleet, the judged clip and the lying one, the starts
/// - and where their lines go (`returns`, the run's `returns.csv`). The probes differ in their label, what is probed,
/// the probe itself - plain, on ways, on live get-ups - and the round they are recorded at (`record`).
const ClipReturnsProbes = struct {
    /// Null where nothing is written (`JudgementSnapshot.folder`).
    folder: ?[]const u8,
    model: *rbt.Model,
    body_names: []const []const u8,
    clips: []const *const dance.Clip,
    judged_clip: usize,
    lying_clip: ?usize,
    settings: lab.PolicyJudgeSettings,
    returns: *ArrayList(u8),

    /// `probed` under `probe`, its lines labelled `label` and recorded at `rounds` and `minutes`
    /// (`probeReturnsAndRecord`).
    fn record(
        probes: ClipReturnsProbes,
        gpa: Allocator,
        arena: Allocator,
        io: Io,
        label: []const u8,
        probed: ProbedController,
        probe: track.ReturnProbe,
        rounds: u64,
        minutes: f32,
    ) !void {
        try probeReturnsAndRecord(
            gpa,
            arena,
            io,
            probes.folder,
            probes.model,
            probes.body_names,
            probes.clips,
            probes.judged_clip,
            probes.lying_clip,
            label,
            probed,
            probes.settings,
            probe,
            probes.returns,
            rounds,
            minutes,
        );
    }
};

// ---- PPO's path ----
//
// A PPO run (DReCon's controller, `ppo_track.Trainer`): its judgement, its resume from the folder's weights, the servo
// measured before any training, and the loop of batches.

/// The newest policy judged (`lab.judgePolicy`: fixed starts a second apart across the run's clip, the mean action,
/// nothing random), its line added to the run's judgements and `judge.csv` rewritten whole - and, before the first,
/// the servo alone judged on the same starts: the baseline every judgement is read against. Memory: the policy, the
/// judge's actor and the starts in `arena`, the caller's scratch; the judge's fleet with `gpa`, freed before it
/// returns; the judgements' text grows in `progress.judgements` with `gpa`, as `progress` owns it.
fn judgeNewestPolicy(
    gpa: Allocator,
    arena: Allocator,
    io: Io,
    folder: []const u8,
    trainer: *Trainer,
    progress: *RunProgress,
) !void {
    trainer.waitForReadback();
    const fleet: *track.Fleet = trainer.env.fleet;
    const clip: *const dance.Clip = fleet.clips[0];
    const frames_per_second: usize = 60;
    const starts: []usize = try track.evenStarts(arena, clip, frames_per_second);
    const settings: lab.PolicyJudgeSettings = .{
        .starts = starts,
        .task = trainer.options.task,
        .bodies = trainer.options.bodies,
    };
    const body_names: []const []const u8 = fleet.options.body_names;
    const whole_clip_start = [_]usize{1};
    var whole_settings: lab.PolicyJudgeSettings = settings;
    whole_settings.starts = &whole_clip_start;
    var whole_label_buffer: [80]u8 = undefined;
    const whole_label: []const u8 = try bufPrint(&whole_label_buffer, "{s}/whole", .{progress.clip_label});
    if (progress.judgements.items.len == 0) {
        try progress.judgements.appendSlice(gpa, lab.JudgeLog.header);
        const servo: track.Judgement = try lab.judgePolicy(gpa, arena, trainer.m, body_names, clip, null, settings);
        try lab.JudgeLog.appendLine(gpa, &progress.judgements, 0, 0, 0, progress.clip_label, servo);
        // SUPERMIMIC'S EVALUATION: the whole clip from its first frame a start is defined at, one start - recorded as
        // the clip's "/whole" line, from which its normalised return and whether it reached the end are read.
        const servo_whole: track.Judgement =
            try lab.judgePolicy(gpa, arena, trainer.m, body_names, clip, null, whole_settings);
        try lab.JudgeLog.appendLine(gpa, &progress.judgements, 0, 0, 0, whole_label, servo_whole);
        try probeAndRecord(
            gpa,
            arena,
            io,
            folder,
            trainer.m,
            body_names,
            clip,
            progress.clip_label,
            .servo,
            settings,
            (lab.GenoControls{}).probe,
            &progress.recoveries,
            .recoveries,
            0,
            0,
        );
    }
    const policy: lab.GenoPolicy = try trainerPolicy(arena, trainer);
    const judgement: track.Judgement = try lab.judgePolicy(gpa, arena, trainer.m, body_names, clip, &policy, settings);
    const minutes: f32 = trainingMinutes(progress);
    // A PPO run's iteration is its batch: the same number in both columns.
    const batches: u64 = trainer.iterations;
    try lab.JudgeLog.appendLine(gpa, &progress.judgements, batches, batches, minutes, progress.clip_label, judgement);
    const whole: track.Judgement =
        try lab.judgePolicy(gpa, arena, trainer.m, body_names, clip, &policy, whole_settings);
    try lab.JudgeLog.appendLine(gpa, &progress.judgements, batches, batches, minutes, whole_label, whole);
    const recoveries: *ArrayList(u8) = &progress.recoveries;
    try probeAndRecord(
        gpa,
        arena,
        io,
        folder,
        trainer.m,
        body_names,
        clip,
        progress.clip_label,
        .{ .policy = &policy },
        settings,
        (lab.GenoControls{}).probe,
        recoveries,
        .recoveries,
        batches,
        minutes,
    );
    const judgements_path: []const u8 = try runFilePath(arena, folder, .judgements);
    try writeWhole(arena, io, judgements_path, progress.judgements.items);
    progress.judged_at_iteration = trainer.iterations;
    // The judge's falls, and the reference lost by the task's own limits beside them (`track.judgeTask`).
    const error_seconds: f32 = judgement.meanTimeToFailureError() orelse 0;
    say(io, "judged at batch {d}: falls every {d:.2} s (standard error {d:.2} s), {d} of {d} starts; loses the" ++
        " reference every {d:.2} s, {d} of {d}\n", .{
        trainer.iterations,
        judgement.meanTimeToFailure(),
        error_seconds,
        judgement.failures,
        judgement.starts,
        judgement.meanTimeToReferenceLoss(),
        judgement.reference_losses,
        judgement.starts,
    });
}

/// The iteration of the newest judgement in `judgements_text` (`judge.csv`'s `iteration` column: a PPO run's batch, a
/// SuperTrack run's round of training); 0 for a run judged never, or only its servo's line.
fn lastJudgedIteration(judgements_text: []const u8) u64 {
    var last_iteration: u64 = 0;
    var lines: std.mem.SplitIterator(u8, .scalar) = splitScalar(u8, judgements_text, '\n');
    while (lines.next()) |line| {
        const judged: lab.JudgeLog.Line = lab.JudgeLog.parseLine(line) orelse continue;
        last_iteration = judged.iteration;
    }
    return last_iteration;
}

/// Carries the run on from the folder's weights and log, when it has them. False, after saying why, when the weights
/// do not fit this run's network - the run is then refused, and nothing in the folder is overwritten.
/// Memory: two allocators for two lifetimes - the folder's files are read into `arena`, the caller's scratch for
/// this start; the run's log is copied into `progress.log` with `gpa`, which `progress` owns and keeps growing for
/// the rest of the run.
fn resumeFromFolder(
    gpa: Allocator,
    arena: Allocator,
    io: Io,
    folder: []const u8,
    trainer: *Trainer,
    progress: *RunProgress,
) !bool {
    const weights_path: []const u8 = try runFilePath(arena, folder, .weights);
    const weights_bytes: []u8 = try readWhole(arena, io, weights_path, RunFile.most_bytes) orelse return true;
    trainer.importWeights(weights_bytes) catch |err| {
        say(io, "geno_trainer: refused: the folder's weights do not fit this run ({s})", .{@errorName(err)});
        return false;
    };
    const log_path: []const u8 = try runFilePath(arena, folder, .log);
    const judgements_path: []const u8 = try runFilePath(arena, folder, .judgements);
    if (try readWhole(arena, io, judgements_path, RunFile.most_bytes)) |saved_judgements| {
        progress.judgements.clearRetainingCapacity();
        try progress.judgements.appendSlice(gpa, saved_judgements);
        progress.judged_at_iteration = lastJudgedIteration(saved_judgements);
    }
    if (try readWhole(arena, io, log_path, RunFile.most_bytes)) |saved_log| {
        progress.log.clearRetainingCapacity();
        try progress.log.appendSlice(gpa, saved_log);
        // The minutes already trained: the last line's second column.
        progress.minutes_before_this_start = lastLoggedMinutes(saved_log);
    }
    say(io, "geno_trainer: resumed from batch {d}", .{trainer.iterations});
    return true;
}

/// The servo alone, before any training, counted the way the policy is: steps watched against failures, over 96
/// decisions of every character - with the root assist off, which would otherwise hold up characters the servo alone
/// would lose.
fn measureServo(
    trainer: *Trainer,
    physics_steps_per_decision: u32,
    zero_actions: []const f32,
) ?f32 {
    const fleet: *track.Fleet = trainer.env.fleet;
    const scheduled_assist: f32 = fleet.options.task.gains.assist;
    fleet.options.task.gains.assist = 0;
    defer fleet.options.task.gains.assist = scheduled_assist;
    const servo_decisions: u32 = 96;
    var steps_watched: u64 = 0;
    var failures: u64 = 0;
    const servo_physics_steps: usize = servo_decisions * physics_steps_per_decision;
    for (0..servo_physics_steps) |_| {
        _ = fleet.step(zero_actions);
        steps_watched += fleet.failures.len;
        for (fleet.failures) |is_lost| {
            if (is_lost) {
                failures += 1;
            }
        }
    }
    return ppo_track.secondsToFailure(steps_watched, failures, physicsStepsPerSecond(trainer));
}

/// A line of progress, at most every `report_interval_ms` (`--report-seconds`): the run's folder name - several
/// trainers started by the lab share its console -, the batch, the minutes trained, the reward, and the time to
/// failure over the recent window - or that nothing in the window failed.
fn reportProgress(
    io: Io,
    report_interval_ms: f64,
    folder: []const u8,
    trainer: *const Trainer,
    progress: *RunProgress,
    stats: ppo_track.Stats,
) void {
    const now_ms: f64 = wgpu.nowMs();
    const is_first_report: bool = progress.reported_at_ms == 0;
    const since_report_ms: f64 = now_ms - progress.reported_at_ms;
    const is_report_due: bool = is_first_report or since_report_ms >= report_interval_ms;
    if (!is_report_due) {
        return;
    }
    progress.reported_at_ms = now_ms;
    var failure_buffer: [48]u8 = undefined;
    const recent_seconds: ?f32 = progress.recent.secondsToFailure(physicsStepsPerSecond(trainer));
    const failure_text: []const u8 = if (recent_seconds) |seconds|
        bufPrint(&failure_buffer, "loses the reference every {d:.2} s", .{seconds}) catch "?"
    else
        "no losses in the recent batches";
    const run_name: []const u8 = basename(folder);
    say(io, "{s}  batch {d}  {d:.1} min  {d} steps  reward {d:.3}  assist {d:.2}  {s}", .{
        run_name,
        trainer.iterations,
        trainingMinutes(progress),
        trainer.steps,
        stats.mean_reward,
        stats.assist,
        failure_text,
    });
}

/// Trains until the folder's `stop` file appears or the run's limits are reached, saving as it goes; the state it
/// ended in.
fn train(
    gpa: Allocator,
    io: Io,
    report_interval_ms: f64,
    arena_state: *ArenaAllocator,
    folder: []const u8,
    parameters: lab.PpoRun,
    trainer: *Trainer,
    progress: *RunProgress,
) !RunState {
    const decisions_per_collect: u32 = 64;
    const save_minutes: f32 = parameters.save_minutes;
    const checkpoint_every: u64 = parameters.checkpoint_every_iterations;
    const judge: lab.JudgeSchedule = parameters.judge;
    while (true) {
        // Paths and texts of one batch's files are made in the arena, emptied every batch.
        _ = arena_state.reset(.retain_capacity);
        const arena: Allocator = arena_state.allocator();
        if (try endState(arena, io, folder, parameters, trainer, progress)) |end_state| {
            return end_state;
        }
        if (!trainer.collect(decisions_per_collect)) {
            continue;
        }
        const stats: ppo_track.Stats = trainer.learn();
        progress.last_stats = stats;
        progress.recent.add(stats);
        const minutes_trained: f32 = trainingMinutes(progress);
        try RunLog.appendLine(gpa, &progress.log, trainer.iterations, minutes_trained, stats);
        const minutes: f32 = trainingMinutes(progress);
        const minutes_since_save: f32 = minutes - progress.saved_at_minutes;
        const is_save_due: bool = !progress.has_saved_this_start or minutes_since_save >= save_minutes;
        if (is_save_due) {
            try saveAll(arena, io, folder, trainer, progress, .training);
        }
        if (progress.has_saved_this_start and !progress.has_checked_policy_this_start) {
            if (!try policyPlaysAsTrained(arena, io, folder, trainer)) {
                say(io, "the policy file does not play as the trainer acts - the run fails\n", .{});
                return error.PolicyDoesNotPlayAsTrained;
            }
            progress.has_checked_policy_this_start = true;
        }
        // The checkpoints and the judgements by batch, each once at its batch (`lab.JudgeSchedule`).
        const batch: u64 = trainer.iterations;
        const is_checkpoint_due: bool =
            lab.keepsPolicyAt(checkpoint_every, batch) and progress.checkpointed_at_iteration != batch;
        if (is_checkpoint_due) {
            try saveCheckpoint(arena, io, folder, trainer, progress);
        }
        const is_judgement_due: bool = judge.judgesAt(batch) and progress.judged_at_iteration != batch;
        if (is_judgement_due) {
            try judgeNewestPolicy(gpa, arena, io, folder, trainer, progress);
        }
        reportProgress(io, report_interval_ms, folder, trainer, progress, stats);
    }
}

// ---- The characters on the device ----
//
// A run whose characters are simulated on the device (`lab.TrainingPhysics.device`): the simulator's kernels, the
// teacher's planners on its first worlds, and the characters themselves (`DeviceCharacters`).

/// The simulator's entry points, each in the one SPIR-V module (`robotgpu_spirv`), as `kernelEntries` lists the
/// networks'.
fn simulatorKernelEntries() [robotgpu.kernels.len]robotgpu_host.Pipe.KernelWgsl {
    var entries: [robotgpu.kernels.len]robotgpu_host.Pipe.KernelWgsl = undefined;
    inline for (robotgpu.kernels, 0..) |name, index| {
        entries[index] = .{ .name = name, .wgsl = robotgpu_spirv };
    }
    return entries;
}

/// THE TEACHER's PLANNERS FOR A RUN (`lab.Teacher`), on a simulator whose first worlds are their candidates: the
/// first `teacher.planners` characters after the student's lane plan, each with a block of `candidates_per_planner`
/// candidates, planner after planner. Three things are done at once, before the run's first decision:
///
///     the candidates    made copies of their planners (`Sim.copyWorlds`). A candidate is no episode of its own - no
///                       reset, no push, no bin of the curriculum (`robotgpu.isCandidate`) - and it is one from its
///                       first copy on; until then it would be a world like any other, at a state nobody gave it
///     the plans         each planner's action held at every knot (`Sim.startPlansFromActions`): what the first
///                       replan warm-starts from
///     the learner       made to record every replan's lookahead, the newest `teacher.lookaheads_kept` of them
///                       (`Resident.acceptCandidateRecording`): the world model's batches of candidates, and its gate;
///                       and given rows to choose for the candidates in, for the lookaheads around the policy - every
///                       lookahead outside the training's first phase (`Resident.acceptCandidateActing`)
///
/// THE PLANNERS ARE THE FIRST CHARACTERS AFTER THE STUDENT's LANE - every character from the first where the run has
/// no lane (`Resident.studentLaneCount`). A lane's character is commanded by pose, and a plan's knots are a tracker's
/// actions: no character is both, here or where the planners are chosen by trouble instead, around the policy, in
/// the blocks these ones' candidates hold (`Sim.choosePlanners`). With several clips each world keeps the clip of its
/// index (`robotgpu.ClipAssignment.by_character`), so planners side by side are on clips one after another, and the
/// teacher plans on every clip once it has as many planners as there are clips.
///
/// Memory: the planning's buffers, the caller's to free (`Planning.deinit`); the planners' list is this call's
/// scratch, from `gpa`.
fn initTeacherPlanning(
    gpa: Allocator,
    simulator: *robotgpu_host.Sim,
    fleet: *const track.Fleet,
    learner: *SuperTrackLearner,
    teacher: lab.Teacher,
    first_character_world: u32,
) !robotgpu_host.Planning {
    // The first planners are the characters after the student's lane: a lane's world is commanded by pose and
    // follows no plan. The recipe was held to both fitting among the characters (`lab.GenoRun.problem`).
    const lane_characters: u32 = learner.studentLaneCount();
    const character_count: u32 = @intCast(fleet.options.envs);
    const lane_and_planners_fit: bool = lane_characters + teacher.planners <= character_count;
    assertf(lane_and_planners_fit, @src(), "a lane of {d} and {d} planners among {d} characters", .{
        lane_characters,
        teacher.planners,
        character_count,
    });
    const planner_worlds: []u32 = try gpa.alloc(u32, teacher.planners);
    defer gpa.free(planner_worlds);
    for (planner_worlds, 0..) |*planner_world, planner_index| {
        const planner: u32 = @intCast(planner_index);
        planner_world.* = first_character_world + lane_characters + planner;
    }
    const offset_count: u32 = @intCast(rbt.actionSize(fleet.m));
    // The candidates' noise is in units of the characters' own exploration (`rbt.PlanDrawing`).
    const exploration_spread: f32 = learner.options.sigma;
    var planning: robotgpu_host.Planning = try .init(
        gpa,
        simulator.counts,
        simulator.layout,
        planner_worlds,
        offset_count,
        fleet.options.action_scale,
        exploration_spread,
        teacher.planning,
    );
    errdefer planning.deinit(gpa);
    // The layout, held to: the learner's first character is the world after the last candidate.
    const learners_first_world: u32 = learner.device_acting.?.first_world;
    const characters_follow_candidates: bool = learners_first_world == planning.candidateCapacity();
    assertf(characters_follow_candidates, @src(), "the learner's characters from world {d}, after {d} candidates", .{
        learners_first_world,
        planning.candidateCapacity(),
    });
    try simulator.copyWorlds(gpa, planning.copy_sources);
    try simulator.startPlansFromActions(gpa, &planning);
    // The candidates scored as the policy's objective scores: the policy's own discount a decision, and the loss's
    // cost in its place of the critic's forfeited value (`rbt.PlanningOptions.loss_cost`).
    simulator.setPlanScore(
        learner.options.policy_discount,
        teacher.planning.loss_cost,
        teacher.planning.return_potential,
    );
    try learner.acceptCandidateRecording(
        planning.candidateCapacity(),
        teacher.planning.candidates_per_planner,
        planning.horizon,
        teacher.lookaheads_kept,
    );
    try learner.acceptCandidateActing(planning.candidateCapacity());
    return planning;
}

/// A RUN's CHARACTERS ON THE DEVICE (`lab.TrainingPhysics.device`): the simulator, made on the learner's own device,
/// its worlds the learner's characters, and the clips' tables it was made from. The CPU fleet of such a run steps
/// nothing: it describes the task (`Fleet.trackingSettings`), makes the references (`RunTables`), gives the
/// curriculum its first bins, and serves the judge.
///
/// A ROUND's ACTING (`act`) is `Sim.actTrainerOnDevice`: the policy acts on the device, each world's record goes into
/// the learner's ring by a copy on the GPU, and the host keeps the books and the counts from the worlds' flags. THE
/// CLOCK of every draw - exploration, pushes, starts - is the learner's own count of acting steps, which its state
/// file saves: a resumed run draws on from where it stopped. The worlds themselves are not saved: a resumed run's
/// characters begin new episodes, and its curriculum its bins afresh, as a resumed CPU fleet's do.
///
/// WITH A TEACHER (`lab.Teacher.planners` above 0) the simulator's first worlds are the planners' candidates, and
/// the characters follow them: the student's lane first, where the run has one (`Resident.studentLaneCount`; L is 0
/// without), then the first planners (`initTeacherPlanning`), then the others:
///
///     world    0 .. C - 1                           C .. C + L - 1        C + L .. C + L + P - 1    C + L + P ..
///              the candidates, a block a planner    the student's lane    the first planners        the others
///
/// A replan runs at every decision whose number is a multiple of the teacher's replan interval
/// (`Sim.actTrainerOnDevice`): the candidates looked ahead, each planner's best its new plan. The plans and the
/// candidates' recording are not saved either: a resumed run's planners start from their actions held, and its
/// lookaheads from none.
const DeviceCharacters = struct {
    simulator: robotgpu_host.Sim,
    tables: robotgpu_host.RunTables,
    /// The pushes and returns the device's worlds have had, counted from their flags each decision.
    events: robotgpu_host.DeviceEvents = .{},
    /// The teacher's planners and their plans, for a run that has a teacher.
    planning: ?robotgpu_host.Planning = null,
    /// The ways back its planners choose among, for a teacher with ways (`lab.Teacher.ways`).
    ways: ?robotgpu_host.PlannerWays = null,
    /// The stream the replans draw their candidates, and how each planner follows its plan, from.
    planner_stream: Random.DefaultPrng,

    /// The simulator for `fleet`'s task and clips on `device`, `learner` made to act through it, every character's
    /// first episode begun, and the teacher's planners made when `teacher` has any - its window's record keeping
    /// Newton's answers for the walk where `keeps_newton_answers` (`lab.SuperTrackLearner.keeps_newton_answers`, A5).
    /// Refused (`error.WindowLongerThanLookahead`) when the world model's window is longer than a planner's lookahead:
    /// a candidates' window is drawn inside one lookahead, so none could be drawn. Memory: the tables, the simulator's
    /// buffers and the planning's, freed by `deinit`; the learner's books and its candidates' recording are the
    /// learner's.
    fn init(
        gpa: Allocator,
        device: wgpu.DeviceHandle,
        queue: wgpu.QueueHandle,
        fleet: *track.Fleet,
        learner: *SuperTrackLearner,
        teacher: lab.Teacher,
        keeps_newton_answers: bool,
    ) !DeviceCharacters {
        const tables: robotgpu_host.RunTables = try .init(gpa, fleet);
        errdefer tables.deinit(gpa);
        // The candidates first, a block a planner; the characters after them.
        const character_count: u32 = @intCast(fleet.options.envs);
        const candidate_count: u32 = teacher.planners * teacher.planning.candidates_per_planner;
        const first_character_world: u32 = candidate_count;
        const simulated_worlds: u32 = candidate_count + character_count;
        const entries: [robotgpu.kernels.len]robotgpu_host.Pipe.KernelWgsl = simulatorKernelEntries();
        // The planners' plan shape is the simulator's from its start: the knots size every world's plan. A pose
        // student learns from the records' pose commands: the simulator keeps a pose record for each world.
        const has_student: bool = learner.options.flow.student;
        // The simulator's gradient taught through the device (robotgpu_plan.md v8, C3d): each round's window recorded
        // there, its physics steps and its decisions.
        const window_decisions: u32 = if (learner.simulator_teacher) |simulator_teacher|
            simulator_teacher.window.options.decisions
        else
            0;
        const physics_steps: u32 = @intCast(fleet.options.decide_every);
        // Newton's answers kept for the walk (robotgpu_plan.md v9's A5), where there is a window to walk.
        const keeps_answers: bool = keeps_newton_answers and window_decisions > 0;
        const simulator_shape: robotgpu.SimShape = .{
            .plan = teacher.planning.shape,
            .records_pose_commands = has_student,
            .recorded_steps = window_decisions * physics_steps,
            .recorded_decisions = window_decisions,
            .keeps_newton_answers = keeps_answers,
        };
        var simulator: robotgpu_host.Sim = try .initGpuTracking(
            gpa,
            device,
            queue,
            &entries,
            fleet.m,
            simulated_worlds,
            tables.clips,
            simulator_shape,
        );
        errdefer simulator.deinit();
        const has_teacher: bool = teacher.planners > 0;
        const lookahead_decisions: u32 = simulator.counts.plan_horizon;
        if (has_teacher and learner.kit.world_steps > lookahead_decisions) {
            return error.WindowLongerThanLookahead;
        }
        // The fleet's task as one value, with the learner's acting at each decision: the action's filter and its
        // noise's, the exploration's growth with trouble, and the student's lane - its first characters, after the
        // candidates - commanded by pose.
        const lane: rbt.PoseCommandWorlds = .{ .first = first_character_world, .count = learner.studentLaneCount() };
        // The fleet's books told the lane too: its characters' starts and returns are the student's, counted apart
        // from the two halves of the returns.
        fleet.setStudentCharacters(lane.count);
        const trainer_acting: rbt.TrainerActing = .{
            .offsets = learner.options.filter,
            .stiffness = learner.options.stiffness_filter,
            .noise = learner.options.exploration_filter,
            .trouble = .{ .gain = learner.options.exploration_trouble, .scale = learner.options.trouble_scale },
            .pose_lane = lane,
        };
        try simulator.setTracking(gpa, fleet.trackingSettings(trainer_acting));
        try simulator.uploadStartBins(gpa, fleet);
        const arrays: robotgpu.WorldStateLayout = simulator.layout.world_f;
        try learner.acceptDeviceActing(
            first_character_world,
            character_count,
            arrays.policy_inputs.stride,
            arrays.actions.stride,
        );
        const start_clock: robotgpu.DecisionClock = .{
            .number = nextDecisionNumber(learner),
            .push_top_share = fleet.pushTopShare(),
            .pushes_have_begun = fleet.pushesHaveBegun(),
        };
        try simulator.startEveryWorld(gpa, first_character_world, start_clock);
        // The teacher's planners, once their worlds stand at their first episodes' starts.
        var planning: ?robotgpu_host.Planning = null;
        if (has_teacher) {
            planning = try initTeacherPlanning(gpa, &simulator, fleet, learner, teacher, first_character_world);
        }
        // The replans' stream: the run's seed and how far the run has acted, so a resumed run draws on with new
        // candidates rather than its first start's again.
        const planner_stream_seed: u64 = learner.options.seed +% learner.acting_steps;
        const planner_stream: Random.DefaultPrng = .init(planner_stream_seed);
        return .{
            .simulator = simulator,
            .tables = tables,
            .planning = planning,
            .planner_stream = planner_stream,
        };
    }

    fn deinit(characters: *DeviceCharacters, gpa: Allocator) void {
        if (characters.ways) |*ways| {
            ways.deinit(gpa);
        }
        if (characters.planning) |planning| {
            planning.deinit(gpa);
        }
        characters.simulator.deinit();
        characters.tables.deinit(gpa);
    }

    /// THE CHARACTERS' TRACKING as the last decision's judgement left it (`robotgpu_host.Sim.readTracking`): the
    /// learner's characters, the worlds from its first on.
    fn readTracking(
        characters: *DeviceCharacters,
        gpa: Allocator,
        learner: *const SuperTrackLearner,
    ) !robotgpu_host.Sim.TrackingSnapshot {
        const device_acting: SuperTrackLearner.DeviceActing = learner.device_acting.?;
        const first_world: u32 = device_acting.first_world;
        const character_count: u32 = @intCast(device_acting.books.envs);
        return characters.simulator.readTracking(gpa, first_world, character_count);
    }

    /// THE STUDENT's LANE as the last decision left it (`robotgpu_host.Sim.readStudentLane`): the student's gap to
    /// its teacher at its own states, and what the policy read as the action before there - zeros without a lane.
    fn readStudentLane(
        characters: *DeviceCharacters,
        gpa: Allocator,
        learner: *const SuperTrackLearner,
    ) !robotgpu_host.Sim.StudentLaneSnapshot {
        return characters.simulator.readStudentLane(zn_mlp, gpa, learner);
    }

    /// The number of the learner's next decision: one past the acting steps it has taken, as the CPU fleet numbers
    /// its own.
    fn nextDecisionNumber(learner: *const SuperTrackLearner) u32 {
        const steps_taken: u32 = @truncate(learner.acting_steps);
        return steps_taken +% 1;
    }

    /// ONE ROUND's ACTING: `decisions` decisions of every character on the device, the policy explored at
    /// `noise_scale` of its sigma (0: the policy alone, judged) and the teacher's planners replanning on their
    /// interval, then the learner's count of acting steps advanced by them. With `recording`, the poses of the
    /// characters it names kept at every decision (`robotgpu_host.PoseRecording`).
    fn act(
        characters: *DeviceCharacters,
        gpa: Allocator,
        learner: *SuperTrackLearner,
        decisions: u32,
        noise_scale: f32,
        recording: ?*robotgpu_host.PoseRecording,
    ) !void {
        const physics_steps: u32 = @intCast(learner.fleet.options.decide_every);
        const noise: robotgpu_host.ActingNoise = .ofScale(noise_scale, learner.options.sigma);
        const ways: ?*robotgpu_host.PlannerWays = if (characters.ways) |*planner_ways| planner_ways else null;
        const planners: ?robotgpu_host.TrainerPlanners = if (characters.planning) |*planning|
            .{ .planning = planning, .random = characters.planner_stream.random(), .ways = ways }
        else
            null;
        try characters.simulator.actTrainerOnDevice(
            zn_mlp,
            gpa,
            learner,
            decisions,
            nextDecisionNumber(learner),
            physics_steps,
            noise,
            planners,
            &characters.events,
            recording,
        );
        // The simulator's gradient's window, rolled by that call where it explored, walked back on the device.
        const rolled_a_window: bool = learner.simulator_teacher != null and noise_scale != 0;
        if (rolled_a_window) {
            try characters.simulator.walkTrainerWindow(zn_mlp, gpa, learner, physics_steps);
        }
        learner.acting_steps += decisions;
    }
};

/// Every pipeline of `zn_mlp`: its kernels from its SPIR-V module, then its native kernels from theirs. A pipeline is
/// made at its kernel's first dispatch, so the native module is never loaded on a device that runs none of them.
fn kernelEntries() [zn_mlp.kernels.len + zn_mlp.native_kernels.len]z.Compute(zn_mlp).KernelWgsl {
    var table: [zn_mlp.kernels.len + zn_mlp.native_kernels.len]z.Compute(zn_mlp).KernelWgsl = undefined;
    inline for (zn_mlp.kernels, 0..) |name, index| {
        table[index] = .{ .name = name, .wgsl = zn_mlp_spirv };
    }
    inline for (zn_mlp.native_kernels, zn_mlp.kernels.len..) |name, index| {
        table[index] = .{ .name = name, .wgsl = zn_mlp_native_spirv };
    }
    return table;
}

// ---- The command line and two runs compared ----

const TrainerArgs = struct {
    @"--run": []const u8 = "",
    @"--report-seconds": f32 = 10,
    @"--layout": bool = false,
    @"--gradient-probe": bool = false,
    @"--report": []const u8 = "",
    @"--control": []const u8 = "",
    @"--machine-share": f32 = 1,
    @"--skip-kernel-check": bool = false,
    @"--queue": []const u8 = "",
    @"--hours": f32 = 12,
    @"--dry-run": bool = false,
    @"--judge-saved": bool = false,
    @"--policy": []const u8 = "",
    @"--g2-captures": []const u8 = "",
    @"--player": []const u8 = "",
    @"--judge-course": bool = false,
    @"--judge-leader": bool = false,
    @"--course-characters": u32 = 0,
    @"--course-motions": []const u8 = "",
    @"--course-ways": []const u8 = "",
    @"--course-sticks": []const u8 = "",
    @"--course-strayed": f32 = (robot_stream.Together{}).begins_again_metres,
    @"--course-again": f32 = (robot_stream.Together{}).begins_again_seconds,
    @"--course-apart": f32 = (robot_stream.Together{}).begins_again_apart_metres,
    @"--course-gives-way": f32 = (robot_stream.Together{}).gives_way_seconds,
    @"--course-ground": f32 = 0,
    @"--course-wall-grip": f32 = 1,
    @"--course-help": f32 = 0,
    @"--course-help-frequency": f32 = (track.Help{}).frequency,
    @"--course-help-joints": f32 = 0,
    @"--course-help-leaders": f32 = -1,
    @"--course-help-lever": f32 = (track.Help{}).lever,
    @"--course-help-turning": f32 = (track.Help{}).turning_frequency,
    @"--course-saves": f32 = (robot_stream.Together{}).saves_himself_apart_metres,
    @"--course-saves-from": f32 = 0,
    @"--course-saves-steps": u32 = 0,
    @"--course-start-time": f32 = 0,
    @"--course-steps": u32 = 0,
    @"--course-noise": f32 = 1,
    @"--course-shove": f32 = robot_course.Shove.in_a_dance.speed,
    @"--flow-views": []const u8 = "",
    @"--keep-flow": []const u8 = "",
    @"--compare": []const u8 = "",
    @"--with": []const u8 = "",
};

const trainer_cli: cli.Config(TrainerArgs) = .{
    .prog = "geno_trainer",
    .description = "Trains Geno to track the dance with PPO or SuperTrack, headless, in a run folder: reads its " ++
        "run.zon, writes its state, policy, log.csv and status.zon as it goes, carries on from them when started " ++
        "again, and ends when the folder's stop file appears or the run's limits are reached.",
    .args = .{
        .@"--run" = .{ .description = "the run folder (made if missing)" },
        .@"--report-seconds" = .{ .description = "seconds between progress lines, at most" },
        .@"--layout" = .{
            .description = "build the run's SuperTrack learner on the CPU, without a device, report how much of " ++
                "each kernel buffer it needs, and exit: 0 when it fits, 1 when not",
        },
        .@"--gradient-probe" = .{
            .description = "measure the simulator's exact action gradient on the run folder's SuperTrack policy, on " ++
                "the CPU, and beside it its world model's, on the device, where the folder holds the networks " ++
                "(nablamimic_plan.md, N2): windows of 1, 8, 20 and 64 decisions, their norms and tails; nothing " ++
                "trained; gradient_probe.csv and .txt written beside the run",
        },
        .@"--report" = .{
            .description = "read every run folder in this folder - a night's runs - and write their report, " ++
                "beside them as report.txt and on the console; no device, nothing trained",
        },
        .@"--control" = .{ .description = "the report's control: a run folder's name (the first by name if none)" },
        .@"--machine-share" = .{
            .description = "the share of the machine the run takes, above 0 and at most 1: below 1 the trainer " ++
                "runs below the other programs' priority, on that share of the cores at most, and rests the GPU " ++
                "after each submission so it works that share of the time - the run trains as much slower; its " ++
                "clock counts the work, not the rests",
        },
        .@"--skip-kernel-check" = .{
            .description = "start without checking the device's kernels against their CPU twin - for a rerun on " ++
                "a device already checked; without it a run whose kernels differ from the twin is refused",
        },
        .@"--queue" = .{
            .description = "train every run folder in this folder - a night's runs, the folders holding a run.zon - " ++
                "one after another, in the order of their names, each by a trainer of its own with this " ++
                "--machine-share; what each says kept in its console.txt, the starts and ends in queue.txt; a run " ++
                "that failed for the machine's sake started again a minute later, three times at most",
        },
        .@"--hours" = .{
            .description = "with --queue: how long the queue runs, on the wall clock; then the running trainer is " ++
                "asked to stop through its stop file - it saves and ends - and nothing more starts",
        },
        .@"--dry-run" = .{
            .description = "train the run's recipe at a few characters and its smallest batches, 8 rounds of " ++
                "training, in its folder's dry_run folder, made afresh - the run's own files untouched: whether the " ++
                "trainer takes the recipe and runs every path of it, in a minute; with --queue, every run's dry run",
        },
        .@"--judge-saved" = .{
            .description = "judge the run folder's saved SuperTrack state twice and end, nothing trained or saved: " ++
                "its policy's slow average, as every judgement reads it, then its live policy, the weights its " ++
                "characters act with - each judgement's lines on the console; a state saved at a checkpoint is " ++
                "judged by copying it into a folder of its own as its supertrack_state; a folder with no state, " ++
                "the tracker its recipe starts from (start_from). A DynaFlow+ run's: its chunk policy's returns " ++
                "read generating at best of its recipe's return_candidates (1, 8 and 32 where it lists none), each " ++
                "line on the console",
        },
        .@"--policy" = .{
            .description = "with --judge-saved: a policy file judged in place of the saved policy - a checkpoint's, " ++
                "policy_i0003000 - in the training fleet's boxes alone (its judgement in each clip's own is the " ++
                "run's judge.csv), the folder's recipe making the fleet and the judge; for a DynaFlow+ run, a chunk " ++
                "policy's file (chunk_policy.znet)",
        },
        .@"--g2-captures" = .{
            .description = "with --judge-saved on a DynaFlow+ run: a folder (made where missing) for G2's kept " ++
                "rollouts, to be watched - each as a clip of Geno's robot (g2_<play>_NN.zclip) and as a capture on " ++
                "the takes' skeleton (g2_<play>_NN.bvh); without it --judge-saved writes nothing",
        },
        .@"--player" = .{
            .description = "with --judge-saved on a DynaFlow+ run: the player's file written at this path in place " ++
                "of any judgement - the policy a page plays (its slow average, rule and boxes, f32 as trained; " ++
                "robotgpu_plan.md 4.9) - from the policy --judge-saved reads; nothing trained or judged",
        },
        .@"--judge-course" = .{
            .description = "judge a DynaFlow+ run's saved policy, the one --judge-saved reads (--policy), by the " ++
                "course alone (robot_course) and ON THE PROCESSOR ALONE: no device, no learner, the same numbers; " ++
                "nothing trained, the run's folder left as it was",
        },
        .@"--judge-leader" = .{
            .description = "read how a run's leader goes by itself (task.stream), nobody behind it, on the " ++
                "processor alone: motion matching as the recipe has it, behind each of --course-sticks. Whoever " ++
                "follows it goes hardly better, so an idea about it is tried here in seconds, before any training",
        },
        .@"--course-characters" = .{
            .description = "with --judge-course or --judge-leader: how many characters each of its players has; " ++
                "0, as many as the recipe's course (task.stream.course_characters)",
        },
        .@"--course-motions" = .{
            .description = "with a judgement by the course (--judge-course, or --judge-saved on a DynaFlow+ run " ++
                "that has one): the first characters of each of its trials written to this file to be watched - " ++
                "their bodies, motion matching's and what was asked, as JSON (WatchedCourse); one alone is played " ++
                "on after his fall",
        },
        .@"--course-ways" = .{
            .description = "with a judgement by the course: only its trials of these ways, by name, commas " ++
                "between them (robot_course.Way: following, answered, from_noise, imagined, alone); the recipe's " ++
                "where none is named",
        },
        .@"--course-sticks" = .{
            .description = "with a judgement by the course: only its trials behind these players, by name, commas " ++
                "between them (robot_course.Stick: course, gentle, wild, running, dancing, standing, turning, " ++
                "lying, strafing); all of them where none is named",
        },
        .@"--course-apart" = .{
            .description = "with a judgement by the course: a leader begins again from him too once his bodies are " ++
                "farther than this from its, both hips put together, in metres (robot_stream.Together); inf, never",
        },
        .@"--course-again" = .{
            .description = "with a judgement by the course: a leader begins again from him too once it has led him " ++
                "for so long, in seconds (robot_stream.Together); inf, never",
        },
        .@"--course-saves" = .{
            .description = "with a judgement by the course: he saves himself once his bodies are farther than this " ++
                "from his leader's, both hips put together, in metres (robot_stream.Together): from noise, its " ++
                "sites given; inf, never",
        },
        .@"--course-saves-from" = .{
            .description = "with a judgement by the course: the flow time at which a chunk that he saves himself " ++
                "with begins, 0 to 1 - 0, from the noise alone; above it, so much of his leader's chunk is mixed in",
        },
        .@"--course-saves-steps" = .{
            .description = "with a judgement by the course: in how many steps a chunk that he saves himself with is " ++
                "made - the recipe's play_steps where it is 0",
        },
        .@"--course-start-time" = .{
            .description = "with a judgement by the course: the flow time at which a chunk that he is handed " ++
                "begins, 0 to 1 - the recipe's judge_start_time where it is 0",
        },
        .@"--course-noise" = .{
            .description = "with a judgement by the course: how much of the recipe's noise a chunk begins from that " ++
                "is not handed to him; 0, the middle of what he would do",
        },
        .@"--course-shove" = .{
            .description = "with a judgement by the course: how hard whoever is shoved in the middle of a dance is " ++
                "shoved, in m/s; 0, he dances on, and is read as one who was",
        },
        .@"--course-steps" = .{
            .description = "with a judgement by the course: in how many steps a chunk that he is handed is made - " ++
                "the recipe's judge_steps where it is 0",
        },
        .@"--course-gives-way" = .{
            .description = "with a judgement by the course: a leader who begins again from him gives way to him " ++
                "besides, its place over the floor going over to his at this time constant, in seconds " ++
                "(robot_stream.Together); 0, it keeps its place",
        },
        .@"--course-ground" = .{
            .description = "with a judgement by the course: on hills of steps this many times as high as the " ++
                "game's, which are a third of a metre, and other hills than the training's; led by motion matching " ++
                "that begins again from him alone (--course-ways=answered,from_noise). 0, on a flat floor",
        },
        .@"--course-wall-grip" = .{
            .description = "with --course-ground: how much of the floor's friction the steps' walls have",
        },
        .@"--course-help" = .{
            .description = "with a judgement by the course: a force from outside helps him stay up and keep up with " ++
                "his leader, never larger than this share of his weight (robot_track.Help). 0, nobody helps him",
        },
        .@"--course-help-joints" = .{
            .description = "with a judgement by the course: how far his joints aim at his leader's pose instead of " ++
                "at his policy's (robot_track.Help.joints_share). 0, he moves himself; 1, he is a puppet",
        },
        .@"--course-help-leaders" = .{
            .description = "with a judgement by the course: how much he gets of the push that his leader names, a " ++
                "leader who keeps its balance (robot_track.Help.leaders_share). Below 0, as much as in his training",
        },
        .@"--course-help-lever" = .{
            .description = "with --course-help: the lever its turn has, in metres (robot_track.Help.lever)",
        },
        .@"--course-help-turning" = .{
            .description = "with --course-help: the frequency of its turn's spring, in Hz",
        },
        .@"--course-help-frequency" = .{
            .description = "with --course-help: the frequency of its pull's spring, in Hz",
        },
        .@"--course-strayed" = .{
            .description = "with a judgement by the course: a leader begins again from him once he is farther " ++
                "than this from it, in metres (robot_stream.Together)",
        },
        .@"--flow-views" = .{
            .description = "write a run's kinematic flow views again from its kept rollouts (flow_rollouts.bin): " ++
                "every display measured (flow_display.csv), the branches between clips (flow_branches.csv) and the " ++
                "pictures (flow_rollout_NN.svg); no device, nothing trained",
        },
        .@"--keep-flow" = .{
            .description = "write beside a run's kinematic flow what the lab samples get-ups from (flow_kept.zon, " ++
                "flow_bind.bvh) and what a page samples the flow from on a phone (flow_page.zflow: the flow, the " ++
                "kept flow and both networks in bfloat16, read back and checked): its takes read, its networks " ++
                "from flow.znet, the space measured on the device; nothing trained",
        },
        .@"--compare" = .{
            .description = "compare this run folder's tables of numbers with those of the run folder given by " ++
                "--with, field by field but the times, over the rows both hold: the same, or the first number " ++
                "apart named by its file, row and column; no device, nothing trained - for two runs of one recipe " ++
                "and seed on the clock by rounds, or a dry run before and after a change",
        },
        .@"--with" = .{ .description = "with --compare: the second run folder" },
    },
};

/// The text of the file `name` in `folder`, ending in a zero as the ZON parsers read it, or null when there is none.
/// Memory: in `arena`.
fn readTextEndingInZero(
    arena: Allocator,
    io: Io,
    folder: []const u8,
    name: []const u8,
) !?[:0]const u8 {
    const path: []const u8 = try pathIn(arena, folder, name);
    const text: []u8 = try readWhole(arena, io, path, RunFile.most_bytes) orelse return null;
    return try arena.dupeSentinel(u8, text, 0);
}

/// Whether the name `first` sorts before `second`: byte by byte, as run folders are numbered.
fn nameComesFirst(_: void, first: []const u8, second: []const u8) bool {
    return lessThan(u8, first, second);
}

/// The folders inside `folder`, by name: a night's run folders, numbered so that their names give their order. Memory:
/// the names in `arena`; the listing's own in `gpa`, freed before it returns.
fn folderNamesInOrder(
    gpa: Allocator,
    arena: Allocator,
    io: Io,
    folder: []const u8,
) ![]const []const u8 {
    const entries: []native_os.FolderEntry = try native_os.listFolder(gpa, io, folder);
    defer native_os.freeFolderEntries(gpa, entries);
    var names: ArrayList([]const u8) = .empty;
    for (entries) |entry| {
        if (entry.kind == .folder) {
            try names.append(arena, try arena.dupe(u8, entry.name));
        }
    }
    sortSlice([]const u8, names.items, {}, nameComesFirst);
    return names.items;
}

/// The name of column `column` in a table's `header` line, or an empty name past its end.
fn columnName(header: []const u8, column: usize) []const u8 {
    var names: std.mem.SplitIterator(u8, .scalar) = splitScalar(u8, header, ',');
    var index: usize = 0;
    while (names.next()) |name| : (index += 1) {
        if (index == column) {
            return name;
        }
    }
    return "";
}

/// One table's line of a comparison (`compareRuns`): the same over the rows both runs hold, the first number apart -
/// its row by number and by name (`lab.DigitsComparison.rowName`: the batch, the clip), its column by name, the two
/// numbers - or the headers' first column apart; and when one run holds more rows than the other, how many each holds.
/// Memory: the row's name in `arena`.
fn sayDigitsComparison(
    arena: Allocator,
    io: Io,
    name: []const u8,
    comparison: *const lab.DigitsComparison,
    first_text: []const u8,
) !void {
    const header_end: usize = indexOfScalar(u8, first_text, '\n') orelse first_text.len;
    const header: []const u8 = first_text[0..header_end];
    if (comparison.header_difference) |column| {
        say(io, "  {s}: the headers differ from column {d} on", .{ name, column });
        return;
    }
    const same_length: bool = comparison.first_rows == comparison.second_rows;
    if (comparison.difference) |parted| {
        const column_name: []const u8 = columnName(header, parted.column);
        const row_name: []const u8 = try lab.DigitsComparison.rowName(arena, header, parted.row_text);
        say(io, "  {s}: apart at row {d} ({s}), {s}: {s} against {s}", .{
            name,
            parted.row,
            row_name,
            column_name,
            parted.first,
            parted.second,
        });
    } else if (same_length) {
        say(io, "  {s}: the same, {d} rows of {d} columns, {d} times left out", .{
            name,
            comparison.rows_compared,
            comparison.columns,
            comparison.time_columns,
        });
    } else {
        say(io, "  {s}: the same over the {d} rows both hold, {d} columns, {d} times left out", .{
            name,
            comparison.rows_compared,
            comparison.columns,
            comparison.time_columns,
        });
    }
    if (!same_length) {
        say(io, "    the first holds {d} rows, the second {d}", .{ comparison.first_rows, comparison.second_rows });
    }
}

/// TWO RUNS' TABLES OF NUMBERS COMPARED (`--compare=<folder> --with=<folder>`, `lab.DigitsComparison`): every table of
/// numbers a run writes (`lab.RunFile.isDigitsTable`) that either folder holds, read from both and compared field by
/// field, the times left out - a line each on the console (`sayDigitsComparison`), and a table only one folder holds
/// named. Two runs of one recipe and one seed on the clock by rounds (`lab.GenoControls.minutes_a_round`), on a
/// machine that computes repeatably, are the same throughout: so a pair of short runs tells whether a machine repeats
/// itself, and a dry run kept from before a change tells where the change first acts - the first iteration, and the
/// first number, it moved. No device is touched: files are read. Finished when every table is the same over the rows
/// both runs hold; `digits_apart` when one is not. Memory: the files' texts in `arena`.
fn compareRuns(
    arena: Allocator,
    io: Io,
    first_folder: []const u8,
    second_folder: []const u8,
) !Exit {
    say(io, "geno_trainer: {s} against {s}, field by field but the times:", .{ first_folder, second_folder });
    var tables_compared: usize = 0;
    var tables_apart: usize = 0;
    const file_count: usize = @typeInfo(RunFile).@"enum".field_names.len;
    for (0..file_count) |index| {
        const file: RunFile = @fromBackingInt(@intCast(index));
        if (!file.isDigitsTable()) {
            continue;
        }
        const name: []const u8 = file.fileName();
        const first_path: []const u8 = try pathIn(arena, first_folder, name);
        const second_path: []const u8 = try pathIn(arena, second_folder, name);
        const first_text: ?[]u8 = try readWhole(arena, io, first_path, RunFile.most_bytes);
        const second_text: ?[]u8 = try readWhole(arena, io, second_path, RunFile.most_bytes);
        if (first_text == null and second_text == null) {
            continue;
        }
        tables_compared += 1;
        const in_both: bool = first_text != null and second_text != null;
        if (!in_both) {
            const holder: []const u8 = if (first_text != null) "the first" else "the second";
            say(io, "  {s}: only in {s}", .{ name, holder });
            tables_apart += 1;
            continue;
        }
        const comparison: lab.DigitsComparison = .compare(first_text.?, second_text.?);
        try sayDigitsComparison(arena, io, name, &comparison, first_text.?);
        if (!comparison.isSame()) {
            tables_apart += 1;
        }
    }
    if (tables_apart > 0) {
        say(io, "geno_trainer: {d} of {d} tables apart", .{ tables_apart, tables_compared });
        return .digits_apart;
    }
    say(io, "geno_trainer: all {d} tables the same", .{tables_compared});
    return .finished;
}

// ---- A run's start ----
//
// Geno built, the device's kernels checked against their CPU twin, the dense products chosen, and the run handed to
// its learner's path (`runTraining`).

/// Geno as every learner's run builds it, exactly as the training pages do: the model's MJCF, the robot read from it
/// with the flywheels in its ball joints (`geno.Drive`), the physics model on Geno's options, and the dance clip. Built
/// in place (`init`), since the physics model is built from the robot beside it; `deinit` releases all of it.
const GenoBody = struct {
    document: codecs.xml.Document,
    robot: mjcf.Robot,
    imported: rmj.Imported,
    clip: dance.Clip,
    /// The get-up take (`getup_zclip`), walking and running: with the dance, every clip a run can train on, in the
    /// order `lab.GenoMotion.clipLabels` names them.
    getup_clip: dance.Clip,
    walk_clip: dance.Clip,
    run_clip: dance.Clip,
    /// Each clip's mirror image, in the same order: the dance's, the get-up's, walking's and running's.
    mirrored_clips: [4]dance.Clip,

    /// `drive` says how his joints are driven: a run's recipe or, where a saved policy is played, its file.
    fn init(body: *GenoBody, gpa: Allocator, drive: geno.Drive) !void {
        // whole-init-first: the whole struct first, every field named.
        body.* = .{
            .document = undefined,
            .robot = undefined,
            .imported = undefined,
            .clip = undefined,
            .getup_clip = undefined,
            .walk_clip = undefined,
            .run_clip = undefined,
            .mirrored_clips = undefined,
        };
        body.document = try codecs.xml.parse(gpa, z.robot_geno_model, null);
        errdefer body.document.deinit();
        body.robot = try mjcf.readRobot(gpa, &body.document);
        errdefer body.robot.deinit();
        drive.putInto(&body.robot);
        const physics_options: rbt.Options = geno.physicsOptions();
        body.imported = try rmj.build(gpa, &body.robot, physics_options);
        errdefer body.imported.deinit();
        body.clip = try .fromBytes(gpa, dance_zclip);
        errdefer body.clip.deinit();
        body.getup_clip = try .fromBytes(gpa, getup_zclip);
        errdefer body.getup_clip.deinit();
        body.walk_clip = try .fromBytes(gpa, walk_zclip);
        errdefer body.walk_clip.deinit();
        body.run_clip = try .fromBytes(gpa, run_zclip);
        errdefer body.run_clip.deinit();
        const mirrored_bytes = [4][]const u8{
            dance_mirrored_zclip,
            getup_mirrored_zclip,
            walk_mirrored_zclip,
            run_mirrored_zclip,
        };
        var mirrored_loaded: usize = 0;
        errdefer for (body.mirrored_clips[0..mirrored_loaded]) |*mirrored| {
            mirrored.deinit();
        };
        for (mirrored_bytes, &body.mirrored_clips) |bytes, *mirrored| {
            mirrored.* = try .fromBytes(gpa, bytes);
            mirrored_loaded += 1;
        }
    }

    /// Geno's clips in the order `lab.GenoMotion.clipLabels` names them - the dance, the get-up, walking, running -
    /// or their mirror images in the same order.
    fn clipsOf(body: *const GenoBody, mirrored: bool) [4]*const dance.Clip {
        if (mirrored) {
            const images: *const [4]dance.Clip = &body.mirrored_clips;
            return .{ &images[0], &images[1], &images[2], &images[3] };
        }
        return .{ &body.clip, &body.getup_clip, &body.walk_clip, &body.run_clip };
    }

    fn deinit(body: *GenoBody) void {
        for (&body.mirrored_clips) |*mirrored| {
            mirrored.deinit();
        }
        body.run_clip.deinit();
        body.walk_clip.deinit();
        body.getup_clip.deinit();
        body.clip.deinit();
        body.imported.deinit();
        body.robot.deinit();
        body.document.deinit();
    }
};

/// Whether a run's start checks the device's kernels (`checkKernelsAtStart`): always, unless the run is started with
/// `--skip-kernel-check`.
const KernelCheckAtStart = enum { check, skip };

/// WHAT A SUPERTRACK RUN's START DOES: train, as every run does, or judge the folder's saved state and end - nothing
/// trained, nothing saved (`--judge-saved`, `judgeSavedSuperTrack`).
const SuperTrackStart = enum { train, judge_saved };

/// ONE RUN OF THE KERNELS' CHECK against their CPU twin (`latent_kit.checkKernelsAgainstTwin`), from the check's own
/// data: its report, and both pipes given back as they were made (`latent_kit.clearKernelCheckData`) - every number the
/// check wrote set to zero again, the gradients it leaves among them, so a second run starts as the first did.
fn runKernelCheck(
    gpa: Allocator,
    pipe: *z.Compute(zn_mlp),
    twin: *z.Compute(zn_mlp_twin),
    options: latent_kit.KernelCheckOptions,
) !latent_kit.KernelCheckReport {
    const report: latent_kit.KernelCheckReport =
        try latent_kit.checkKernelsAgainstTwin(zn_mlp, zn_mlp_twin, gpa, pipe, twin, options);
    try latent_kit.clearKernelCheckData(zn_mlp, gpa, pipe);
    try latent_kit.clearKernelCheckData(zn_mlp_twin, gpa, twin);
    return report;
}

/// Every sequence of `report` past the bar, said with its worst field and value, after `run_name` ("first",
/// "second"); and a readback that never came.
fn sayKernelCheckFailures(
    io: Io,
    report: latent_kit.KernelCheckReport,
    run_name: []const u8,
) void {
    for (report.measured()) |sequence| {
        const worst: latent_kit.KernelCheckReport.WorstValue = sequence.worst orelse continue;
        say(io, "geno_trainer: the kernels' {s} check, {s}: {s} - {d} values past the bar, the worst at {d}: " ++
            "device {e:.6}, twin {e:.6}", .{
            run_name,
            sequence.name,
            worst.field,
            worst.values_past_bar,
            worst.index,
            worst.device_value,
            worst.twin_value,
        });
    }
    if (!report.complete) {
        say(io, "geno_trainer: the kernels' {s} check: a readback never came", .{run_name});
    }
}

/// THE DEVICE's KERNELS AGAINST THEIR CPU TWIN, AT A RUN's START (`latent_kit.checkKernelsAgainstTwin`). A kernel this
/// device runs wrongly would make every number of the run meaningless, and nothing in the run would say so. So before
/// anything is uploaded the kit's learning sequences and its blocked products run on the learner's own pipe - the very
/// SPIR-V and pipelines the run trains with - and on the CPU twin of the kernels' small build (`zn_mlp_twin`), from the
/// same data, and every value they leave is compared; then every number the check wrote is set back to zero, so the
/// learner finds its pipe as it was made (`runKernelCheck`). A few dispatches of a few thousand numbers each.
///
/// A CHECK THAT FAILS RUNS AGAIN, from the same data on pipes given back as they were made, and the two runs together
/// say what kind of fault it is. Failing again is a kernel this device computes differently from the twin - its
/// arithmetic, its code. Passing the second time is a fault no arithmetic explains: a write the device lost or ran out
/// of order, a fault of synchronisation, which would strike the training as unpredictably. Either way the run is
/// refused, each run's sequences past the bar said with their worst field and value; false then, or when a readback
/// never came.
fn checkKernelsAtStart(
    gpa: Allocator,
    io: Io,
    pipe: *z.Compute(zn_mlp),
    kernel_check: KernelCheckAtStart,
) !bool {
    if (kernel_check == .skip) {
        say(io, "geno_trainer: the device's kernels not checked against their CPU twin (--skip-kernel-check)", .{});
        return true;
    }
    var twin: z.Compute(zn_mlp_twin) = .initCpu();
    defer twin.deinit();
    const options: latent_kit.KernelCheckOptions = .{};
    const started_ms: f64 = wgpu.nowMs();
    const first: latent_kit.KernelCheckReport = try runKernelCheck(gpa, pipe, &twin, options);
    const check_seconds: f64 = (wgpu.nowMs() - started_ms) / 1000;
    const first_passes: bool = first.passes(options.gap_limit);
    if (first_passes) {
        say(io, "geno_trainer: the device's kernels match their CPU twin - {d} sequences, the largest gap {e:.2} " ++
            "(the bar {e:.0}), checked in {d:.1} s", .{
            first.sequence_count,
            first.largestGap(),
            options.gap_limit,
            check_seconds,
        });
        return true;
    }
    sayKernelCheckFailures(io, first, "first");
    const second: latent_kit.KernelCheckReport = try runKernelCheck(gpa, pipe, &twin, options);
    sayKernelCheckFailures(io, second, "second");
    const second_passes: bool = second.passes(options.gap_limit);
    if (second_passes) {
        say(io, "geno_trainer: refused: the kernels' check failed, then passed from the same data - a write this " ++
            "device lost or ran out of order, which no kernel's arithmetic explains and which would strike the " ++
            "training as unpredictably", .{});
        return false;
    }
    say(io, "geno_trainer: refused: this device's kernels differ from their CPU twin twice from the same data - " ++
        "the largest gaps {e:.2} and {e:.2}, the bar {e:.0}: every number trained here would be in doubt", .{
        first.largestGap(),
        second.largestGap(),
        options.gap_limit,
    });
    return false;
}

/// THE DENSE PRODUCTS' KERNELS FOR THIS RUN (`lab.DenseProducts`), chosen once its kernels are checked: the tensor
/// cores where the recipe wants them, the device offers them (`ComputeCapabilities.tensor_products`) and they match
/// their CPU twin from the check's own data (`latent_kit.checkTensorProducts`) - each register-blocked product then run
/// by its tensor-core form wherever a network runs it (`Compute.standIn`); the register blocks otherwise, the reason
/// said. The tensor cores are never used unchecked: a run started with `--skip-kernel-check` keeps the register blocks.
fn chooseDenseProducts(
    gpa: Allocator,
    io: Io,
    pipe: *z.Compute(zn_mlp),
    wanted: lab.DenseProducts,
    kernel_check: KernelCheckAtStart,
) !void {
    const f32_line: []const u8 = "geno_trainer: the dense products on the shader cores, in f32 - ";
    if (wanted == .f32_blocks) {
        say(io, "{s}the recipe's choice (controls.dense_products)", .{f32_line});
        return;
    }
    const capabilities: vulkan_host.ComputeCapabilities = wgpu.computeCapabilities();
    if (capabilities.tensor_products != .offered) {
        say(io, "{s}no tensor cores for them here ({t})", .{ f32_line, capabilities.tensor_products });
        return;
    }
    if (kernel_check == .skip) {
        say(io, "{s}the tensor cores' products are not used unchecked (--skip-kernel-check)", .{f32_line});
        return;
    }
    var twin: z.Compute(zn_mlp_twin) = .initCpu();
    defer twin.deinit();
    const options: latent_kit.KernelCheckOptions = .{};
    const checked: ?latent_kit.KernelCheckReport.Sequence =
        try latent_kit.checkTensorProducts(zn_mlp, zn_mlp_twin, gpa, pipe, &twin, options);
    try latent_kit.clearKernelCheckData(zn_mlp, gpa, pipe);
    try latent_kit.clearKernelCheckData(zn_mlp_twin, gpa, &twin);
    const sequence: latent_kit.KernelCheckReport.Sequence = checked orelse {
        say(io, "{s}the tensor cores' check: a readback never came", .{f32_line});
        return;
    };
    if (sequence.worst) |worst| {
        say(io, "{s}the tensor cores' products differ from their twin: {s}, {d} values past the bar {e:.0}, the " ++
            "worst at {d}: device {e:.6}, twin {e:.6}", .{
            f32_line,
            worst.field,
            worst.values_past_bar,
            options.tensor_gap_limit,
            worst.index,
            worst.device_value,
            worst.twin_value,
        });
        return;
    }
    pipe.standIn("dense_fwd_tiled", "dense_fwd_tensor");
    pipe.standIn("dense_bwd_x_tiled", "dense_bwd_x_tensor");
    pipe.standIn("dense_bwd_w_tiled", "dense_bwd_w_tensor");
    say(io, "geno_trainer: the dense products on tensor cores - bfloat16 operands, f32 sums - within {e:.2} of " ++
        "their twin (the bar {e:.0})", .{ sequence.largest_gap, options.tensor_gap_limit });
}

/// The run, once its parameters are accepted: the GPU and Geno set up, the folder's weights resumed, the servo
/// measured, then training until the run ends, and the last save. An error - the GPU or the robot that cannot be set
/// up, a file that cannot be written - ends the run, as `main` reports (exit 2); the weights that do not fit the run
/// refuse it (exit 1). The networks' pipe keeps to `machine_share`, whose rests the run's clock leaves out.
fn runTraining(
    gpa: Allocator,
    io: Io,
    report_interval_ms: f64,
    arena_state: *ArenaAllocator,
    folder: []const u8,
    parameters: lab.PpoRun,
    machine_share: *z.MachineShare,
    kernel_check: KernelCheckAtStart,
) !Exit {
    const arena: Allocator = arena_state.allocator();
    // A stop left by an earlier run is not this one's.
    const stale_stop_path: []const u8 = try runFilePath(arena, folder, .stop);
    try native_os.deleteFileIfPresent(io, stale_stop_path);

    // The GPU, without a window: the networks train there.
    const screen_side: u32 = 64;
    try vulkan_host.startHeadlessWithScreen(screen_side, screen_side);
    defer _ = vulkan_host.shutdown();
    const device: wgpu.DeviceHandle = wgpu.initDevice();
    const queue: wgpu.QueueHandle = wgpu.getQueue(device);
    var pipe: z.Compute(zn_mlp) = try .initGpu(gpa, device, queue, &kernelEntries());
    defer pipe.deinit();
    if (!try checkKernelsAtStart(gpa, io, &pipe, kernel_check)) {
        return .kernels_differ;
    }
    try chooseDenseProducts(gpa, io, &pipe, parameters.dense_products, kernel_check);
    pipe.shareMachine(machine_share);

    // Geno, exactly as the training page builds it.
    var body: GenoBody = undefined;
    try body.init(gpa, .{});
    defer body.deinit();
    const imported: *rmj.Imported = &body.imported;
    // The motion's one clip, from its place among Geno's four (`lab.GenoMotion.clipPlaces`): until Dec 21 PPO took the
    // dance whatever the motion, so a run on the get-up trained on the dance under the get-up's name (the review).
    const motion_places: []const usize = parameters.motion.clipPlaces();
    assertf(motion_places.len == 1, @src(), "PPO trains one clip, the motion has {d}", .{motion_places.len});
    const clips = [_]*const dance.Clip{body.clipsOf(false)[motion_places[0]]};
    const trainer_options: ppo_track.Options = parameters.recipe.options(parameters.motion);
    const trainer: *Trainer = try .init(gpa, &pipe, &imported.model, imported.names, &clips, trainer_options);
    defer trainer.deinit();

    var progress: RunProgress = .{ .clip_label = parameters.motion.label(), .machine_share = machine_share };
    defer progress.log.deinit(gpa);
    defer progress.judgements.deinit(gpa);
    defer progress.recoveries.deinit(gpa);
    try progress.log.appendSlice(gpa, RunLog.header);
    if (!try resumeFromFolder(gpa, arena, io, folder, trainer, &progress)) {
        return .refused;
    }

    const actions_per_character: usize = track.actionSize(&imported.model);
    const zero_action_count: usize = parameters.recipe.envs * actions_per_character;
    const zero_actions: []f32 = try gpa.alloc(f32, zero_action_count);
    defer gpa.free(zero_actions);
    @memset(zero_actions, 0);
    progress.started = .now(machine_share);
    try saveStatus(arena, io, folder, trainer, &progress, .measuring_servo);
    progress.servo_seconds_to_failure = measureServo(trainer, parameters.recipe.decimation, zero_actions);
    if (progress.servo_seconds_to_failure) |servo_seconds| {
        say(io, "geno_trainer: {s} in {s} - the servo alone loses the reference every {d:.2} s", .{
            parameters.motion.label(),
            folder,
            servo_seconds,
        });
    } else {
        say(io, "geno_trainer: {s} in {s} - the servo alone never lost the reference while measured", .{
            parameters.motion.label(),
            folder,
        });
    }
    progress.started = .now(machine_share);
    progress.saved_at_minutes = progress.minutes_before_this_start;

    const end_state: RunState = try train(
        gpa,
        io,
        report_interval_ms,
        arena_state,
        folder,
        parameters,
        trainer,
        &progress,
    );
    _ = arena_state.reset(.retain_capacity);
    const final_arena: Allocator = arena_state.allocator();
    try saveAll(final_arena, io, folder, trainer, &progress, end_state);
    // The stop is consumed: started again, the run carries on.
    if (end_state == .stopped) {
        const consumed_stop_path: []const u8 = try runFilePath(final_arena, folder, .stop);
        try native_os.deleteFileIfPresent(io, consumed_stop_path);
    }
    say(io, "geno_trainer: {s} at batch {d}, {d:.1} minutes trained", .{
        @tagName(end_state),
        trainer.iterations,
        trainingMinutes(&progress),
    });
    return .finished;
}

// ---- The run's clips ----

/// A KINEMATIC FLOW's ROLLOUTS AS GENO's CLIPS (its phase's, below: `runFlowPhase`) - what the phase leaves the
/// tracker: the clips and the labels their lines carry. Memory: both with `gpa`, freed by `deinit`.
const FlowClips = struct {
    clips: []dance.Clip,
    labels: [][]const u8,

    /// Room for `count` rollouts, none made yet; `deinitMade` frees those made.
    fn init(gpa: Allocator, count: usize) !FlowClips {
        const clips: []dance.Clip = try gpa.alloc(dance.Clip, count);
        errdefer gpa.free(clips);
        const labels: [][]const u8 = try gpa.alloc([]const u8, count);
        const flow_clips: FlowClips = .{ .clips = clips, .labels = labels };
        return flow_clips;
    }

    /// Rollout `index`'s label: "flow rollout NN", as its files are named.
    fn labelOf(gpa: Allocator, index: usize) ![]const u8 {
        return allocPrint(gpa, "flow rollout {d:0>2}", .{index});
    }

    /// The first `made` rollouts freed, then the lists.
    fn deinitMade(self: *FlowClips, gpa: Allocator, made: usize) void {
        for (self.clips[0..made], self.labels[0..made]) |*clip, label| {
            clip.deinit();
            gpa.free(label);
        }
        gpa.free(self.labels);
        gpa.free(self.clips);
        self.* = undefined;
    }

    fn deinit(self: *FlowClips, gpa: Allocator) void {
        self.deinitMade(gpa, self.clips.len);
    }
};

/// WHAT A FLOW's PHASE MAKES (`runFlowPhase`): its rollouts, and its get-ups baked as ways - none unless the phase
/// bakes them (`lab.FlowReference.getup_ways`). Memory: both with `gpa` (`FlowClips`).
const FlowPhaseClips = struct {
    rollouts: FlowClips,
    getups: FlowClips,

    fn deinit(self: *FlowPhaseClips, gpa: Allocator) void {
        self.getups.deinit(gpa);
        self.rollouts.deinit(gpa);
        self.* = undefined;
    }
};

/// The flow's baked get-ups read back from `folder` (`flow_getup_NN.zclip`, `lab.RunFile.flowGetUpName`), from the
/// first on until one is missing - at most `most` - and labelled as they were made. Memory: the clips with `gpa`
/// (`FlowClips`).
fn readFlowGetUpClips(
    gpa: Allocator,
    io: Io,
    folder: []const u8,
    most: usize,
) !FlowClips {
    var clips: ArrayList(dance.Clip) = .empty;
    var labels: ArrayList([]const u8) = .empty;
    errdefer {
        for (clips.items) |*clip| {
            clip.deinit();
        }
        for (labels.items) |label| {
            gpa.free(label);
        }
        clips.deinit(gpa);
        labels.deinit(gpa);
    }
    for (0..most) |index| {
        var name_buffer: lab.RunFile.NameBuffer = undefined;
        const name: []const u8 = lab.RunFile.flowGetUpName(index, ".zclip", &name_buffer);
        const path: []const u8 = try pathIn(gpa, folder, name);
        defer gpa.free(path);
        const bytes: []u8 = try readWhole(gpa, io, path, lab.RunFile.most_bytes) orelse break;
        defer gpa.free(bytes);
        try clips.ensureUnusedCapacity(gpa, 1);
        try labels.ensureUnusedCapacity(gpa, 1);
        var clip: dance.Clip = try .fromBytes(gpa, bytes);
        errdefer clip.deinit();
        const label: []const u8 = try allocPrint(gpa, "flow get-up {d:0>2}", .{index});
        clips.appendAssumeCapacity(clip);
        labels.appendAssumeCapacity(label);
    }
    // Moved whole into the run's lists: nothing after this can fail.
    const getups: FlowClips = try .init(gpa, clips.items.len);
    @memcpy(getups.clips, clips.items);
    @memcpy(getups.labels, labels.items);
    clips.deinit(gpa);
    labels.deinit(gpa);
    return getups;
}

/// THE SLOTS OF THE LIVE GET-UPS (`lab.LiveGetUps.slots`): clips of one length past every other clip of the run, which
/// no character starts on and the ways' rule never offers - each a place a live get-up is written into, its three
/// copies on the device renewed in place (`robotgpu_host.Sim.writeClipFrames`, `Resident.uploadClipTable`,
/// `track.Fleet.refreshClipRoots`). Made holding Geno's reference pose at every frame; a get-up shorter than its slot
/// is held at its last frame to the slot's end (`write`). THE BOOKS, a state a slot:
///
///     free     no character plays it, and the replay's rings hold no record of it: it may be written
///     live     written, and its character on it - in the episode it was given it in
///     aging    its character has left it, at a decision: free once `span_decisions` have passed since, by when
///              every record of it has left the rings
///
/// A record keeps the rows its reference was at among the tables, not their numbers: a slot written again under an
/// old record would give that record another reference than the one it was made with. Memory: the clips and their
/// labels with the `gpa` given to `init`, freed by `deinit`.
const LiveSlots = struct {
    clips: []dance.Clip,
    labels: [][]const u8,
    states: []State,
    /// The first slot's place among the run's clips (`RunClips.firstSlotClip`), set once the run's clips are made.
    first_clip: usize = 0,
    /// The decisions after its character leaves a slot before it is free: the longer of the replay rings' spans,
    /// set once the learner is made (`LiveGetUpLoop.init`).
    span_decisions: u64 = 0,

    const State = union(enum) {
        free,
        live: LiveOn,
        aging: Aging,
    };

    /// A live slot's character: its world, and the episode it was given the slot in.
    const LiveOn = struct {
        world: u32,
        episode: u32,
    };

    /// An aging slot: the decision its character was found to have left it at.
    const Aging = struct {
        since_decision: u64,
    };

    /// HOW A LIVE GET-UP ENDED (`noteStands`), its character found off its slot: risen - on another way or home in
    /// the same episode, as the ways' rule leaves a rise only once the head is up (`track.WayRule`) - or lost, its
    /// episode ended on it.
    const Ending = enum { risen, lost };

    /// A slot whose live get-up ended at the books' last keeping, and how.
    const Ended = struct {
        slot: usize,
        ending: Ending,
    };

    /// `slot_count` slots of `frame_count` frames `frame_seconds` apart, every frame `model`'s reference pose, every
    /// slot free.
    fn init(
        gpa: Allocator,
        model: *const rbt.Model,
        slot_count: usize,
        frame_count: usize,
        frame_seconds: f32,
    ) !LiveSlots {
        const clips: []dance.Clip = try gpa.alloc(dance.Clip, slot_count);
        errdefer gpa.free(clips);
        const labels: [][]const u8 = try gpa.alloc([]const u8, slot_count);
        errdefer gpa.free(labels);
        var made: usize = 0;
        errdefer for (clips[0..made], labels[0..made]) |*clip, label| {
            clip.deinit();
            gpa.free(label);
        };
        for (clips, labels, 0..) |*clip, *label, slot| {
            var slot_clip: dance.Clip = try track.slotClipOf(gpa, model, frame_count, frame_seconds);
            errdefer slot_clip.deinit();
            const slot_label: []const u8 = try allocPrint(gpa, "live get-up slot {d:0>3}", .{slot});
            clip.* = slot_clip;
            label.* = slot_label;
            made += 1;
        }
        const states: []State = try gpa.alloc(State, slot_count);
        @memset(states, .free);
        const slots: LiveSlots = .{ .clips = clips, .labels = labels, .states = states };
        return slots;
    }

    fn deinit(slots: *LiveSlots, gpa: Allocator) void {
        for (slots.clips, slots.labels) |*clip, label| {
            clip.deinit();
            gpa.free(label);
        }
        gpa.free(slots.states);
        gpa.free(slots.labels);
        gpa.free(slots.clips);
        slots.* = undefined;
    }

    /// Slot `slot`'s place among the run's clips.
    fn clipOf(slots: *const LiveSlots, slot: usize) usize {
        return slots.first_clip + slot;
    }

    /// Whether world `world` is on a live get-up of these slots.
    fn isLive(slots: *const LiveSlots, world: u32) bool {
        for (slots.states) |state| {
            const live_on: LiveOn = switch (state) {
                .live => |on| on,
                .free, .aging => continue,
            };
            if (live_on.world == world) {
                return true;
            }
        }
        return false;
    }

    /// The slots free now.
    fn freeCount(slots: *const LiveSlots) usize {
        var free_count: usize = 0;
        for (slots.states) |state| {
            free_count += @intFromBool(state == .free);
        }
        return free_count;
    }

    /// The first free slot, or null where none is.
    fn firstFree(slots: *const LiveSlots) ?usize {
        for (slots.states, 0..) |state, slot| {
            if (state == .free) {
                return slot;
            }
        }
        return null;
    }

    /// THE BOOKS KEPT at decision `decision`, every character standing as `stands` says (the worlds from
    /// `first_character` on, as `robotgpu_host.Sim.readWayStands` reads them): a live slot whose character no longer
    /// plays it - another way, home, or another episode - begins aging there, its get-up ended (`Ending`) and written
    /// into `out_ended`; an aging slot whose span has passed is free. Returns how many ended: at most one a slot.
    fn noteStands(
        slots: *LiveSlots,
        stands: []const robotgpu_host.WayStand,
        first_character: u32,
        decision: u64,
        out_ended: []Ended,
    ) usize {
        assertf(out_ended.len >= slots.states.len, @src(), "room for {d} endings of {d} slots", .{
            out_ended.len,
            slots.states.len,
        });
        var ended_count: usize = 0;
        for (slots.states, 0..) |*state, slot| {
            switch (state.*) {
                .free => {},
                .live => |on| {
                    const stand: robotgpu_host.WayStand = stands[on.world - first_character];
                    const slot_clip: usize = slots.clipOf(slot);
                    const plays_it: bool = if (stand.way_under_way) |way| way.clip == slot_clip else false;
                    const is_same_episode: bool = stand.episode == on.episode;
                    const is_still_on_it: bool = plays_it and is_same_episode;
                    if (!is_still_on_it) {
                        state.* = .{ .aging = .{ .since_decision = decision } };
                        const ended: Ended = .{ .slot = slot, .ending = if (is_same_episode) .risen else .lost };
                        out_ended[ended_count] = ended;
                        ended_count += 1;
                    }
                },
                .aging => |aging| {
                    const has_aged: bool = decision - aging.since_decision >= slots.span_decisions;
                    if (has_aged) {
                        state.* = .free;
                    }
                },
            }
        }
        return ended_count;
    }

    /// GET-UP `getup` WRITTEN INTO SLOT `slot`'s CLIP: its frames from the first, its last held to the slot's end - or
    /// the slot's frames alone, where the get-up is the longer. Renewing the clip's three copies on the device is the
    /// caller's.
    fn write(slots: *LiveSlots, slot: usize, getup: *const dance.Clip) void {
        track.writeSlotClip(&slots.clips[slot], getup);
    }
};

/// THE RUN'S CLIPS, in the order its fleet holds them: the motion's own (`lab.GenoMotion.clipLabels`) - the clips the
/// judge judges - then, with the variants' mirror images on (`lab.ClipVariants`), each one's mirror image, baked,
/// trained and logged but never judged. A speed range adds no clip: the fleet plays every one at an episode's speed.
const RunClips = struct {
    /// Every clip in the fleet's order, and the label its lines carry.
    clips: []*const dance.Clip,
    labels: [][]const u8,
    /// How many of the first clips are the motion's own, the judged.
    judged_count: usize,
    /// How many mirror images follow them, each labelled here (`lab.ClipVariants.mirroredLabel`).
    mirrored_count: usize,
    /// How many of a kinematic flow's rollouts follow those.
    flow_count: usize = 0,
    /// How many clips of the get-up database follow them, where the tracker tracks it (`lab.GetUpDatabase.tracked`).
    database_count: usize = 0,
    /// How many kept rises made ways follow them (`lab.KeptRises`): the first of the ways, past the trained clips.
    kept_count: usize = 0,
    /// How many of a kinematic flow's get-ups baked as ways follow them (`lab.FlowReference.getup_ways`).
    getup_count: usize = 0,
    /// How many slots of the live get-ups follow them, last (`LiveSlots`).
    slot_count: usize = 0,

    /// The first clip the fleet's characters start on (`track.Fleet.Options.first_trained_clip`): a run tracking a
    /// flow's rollouts trains on them alone, the motion capture before them judged; any other run trains on all.
    fn firstTrainedClip(self: *const RunClips) usize {
        if (self.flow_count == 0) {
            return 0;
        }
        return self.judged_count + self.mirrored_count;
    }

    /// The end of the judged clips and their mirror images (`track.Fleet.Options.judged_clip_end`): the clips a start
    /// held for the judged clips is on.
    fn judgedClipEnd(self: *const RunClips) usize {
        return self.judged_count + self.mirrored_count;
    }

    /// The first slot of the live get-ups among the clips: the place past every other clip.
    fn firstSlotClip(self: *const RunClips) usize {
        return self.clips.len - self.slot_count;
    }

    /// Where the trained clips end (`track.Fleet.Options.trained_clip_end`): before the kept rises and the get-ups
    /// baked as ways and the live get-ups' slots, which no character starts on - or null, every clip from the first
    /// trained on, where there are none.
    fn trainedClipEnd(self: *const RunClips) ?usize {
        const way_clip_count: usize = self.kept_count + self.getup_count + self.slot_count;
        if (way_clip_count == 0) {
            return null;
        }
        return self.clips.len - way_clip_count;
    }

    /// The kept rises made ways, as the ways' clips name them (`track.WayClips.kept_rises`): their indices among the
    /// run's clips, into `out_indices` - as many as there are, the slice returned.
    fn keptRiseIndices(self: *const RunClips, out_indices: []usize) []usize {
        const first_kept: usize = self.firstSlotClip() - self.getup_count - self.kept_count;
        const indices: []usize = out_indices[0..self.kept_count];
        for (indices, first_kept..) |*index, clip_index| {
            index.* = clip_index;
        }
        return indices;
    }

    /// The get-ups baked as ways, as the ways' clips name them (`track.WayClips.flow_rises`): their indices among the
    /// run's clips, into `out_indices` - as many as there are, the slice returned.
    fn getUpIndices(self: *const RunClips, out_indices: []usize) []usize {
        const first_getup: usize = self.firstSlotClip() - self.getup_count;
        const indices: []usize = out_indices[0..self.getup_count];
        for (indices, first_getup..) |*index, clip_index| {
            index.* = clip_index;
        }
        return indices;
    }

    /// The get-up database's clips, as the ways' clips name them (`track.WayClips.database_rises`): their indices
    /// among the run's clips, into `out_indices` - as many as there are, the slice returned.
    fn databaseIndices(self: *const RunClips, out_indices: []usize) []usize {
        const first_database: usize = self.firstSlotClip() - self.getup_count - self.kept_count - self.database_count;
        const indices: []usize = out_indices[0..self.database_count];
        for (indices, first_database..) |*index, clip_index| {
            index.* = clip_index;
        }
        return indices;
    }

    /// Memory: `clips` and the labels with `gpa`, released by `deinit` - the list of labels and each mirror image's
    /// label, which is made here (a judged clip's label is the motion's own text, a flow rollout's, a database take's,
    /// a kept rise's or a get-up's its `FlowClips`'s). None of it in the run's arena: the training loop resets that
    /// every round, and the labels are read at every save. A run whose reference is a kinematic flow's has its rollouts
    /// next (`flow_clips`), the clips it is made to track; then the get-up database's takes where it tracks them
    /// (`database`, `makeDatabaseClips`), trained as the motion's own; then the ways, which it never starts on: the
    /// kept rises (`kept_rises`, `makeKeptRiseClips`), the flow's get-ups baked as ways (`getups`), and last the live
    /// get-ups' slots (`slots`, labelled by `LiveSlots`).
    fn init(
        gpa: Allocator,
        body: *const GenoBody,
        motion: lab.GenoMotion,
        variants: lab.ClipVariants,
        flow_clips: ?*const FlowClips,
        database: ?*const FlowClips,
        kept_rises: ?*const FlowClips,
        getups: ?*const FlowClips,
        slots: ?*const LiveSlots,
    ) !RunClips {
        const motion_labels: []const []const u8 = motion.clipLabels();
        // Where each of the motion's clips sits among Geno's four - the get-up alone is the second.
        const motion_places: []const usize = motion.clipPlaces();
        const mirrored_count: usize = if (variants.mirrored) motion_labels.len else 0;
        const flow_count: usize = if (flow_clips) |made| made.clips.len else 0;
        const database_count: usize = if (database) |made| made.clips.len else 0;
        const kept_count: usize = if (kept_rises) |made| made.clips.len else 0;
        const getup_count: usize = if (getups) |made| made.clips.len else 0;
        const slot_count: usize = if (slots) |made| made.clips.len else 0;
        const made_count: usize = flow_count + database_count + kept_count + getup_count + slot_count;
        const clip_count: usize = motion_labels.len + mirrored_count + made_count;
        var self: RunClips = .{
            .clips = try gpa.alloc(*const dance.Clip, clip_count),
            .labels = &.{},
            .judged_count = motion_labels.len,
            .mirrored_count = mirrored_count,
            .flow_count = flow_count,
            .database_count = database_count,
            .kept_count = kept_count,
            .getup_count = getup_count,
            .slot_count = slot_count,
        };
        errdefer gpa.free(self.clips);
        self.labels = try gpa.alloc([]const u8, clip_count);
        errdefer gpa.free(self.labels);
        const own_clips: [4]*const dance.Clip = body.clipsOf(false);
        const mirrored_clips: [4]*const dance.Clip = body.clipsOf(true);
        // The judged clips first: each clip itself, from its place among Geno's four.
        for (motion_labels, motion_places, 0..) |label, place, index| {
            self.clips[index] = own_clips[place];
            self.labels[index] = label;
        }
        // Then each clip's mirror image, labelled as its own.
        var at: usize = motion_labels.len;
        // The mirror images' labels made so far, freed if a later one fails.
        errdefer for (self.labels[motion_labels.len..at]) |mirrored_label| {
            gpa.free(mirrored_label);
        };
        if (variants.mirrored) {
            for (motion_labels, motion_places) |label, place| {
                self.clips[at] = mirrored_clips[place];
                self.labels[at] = try lab.ClipVariants.mirroredLabel(gpa, label);
                at += 1;
            }
        }
        // Then the flow's rollouts, the database's takes, the kept rises, and last the flow's get-ups baked as ways,
        // each labelled by its `FlowClips`.
        const flow_lists = [4]?*const FlowClips{ flow_clips, database, kept_rises, getups };
        for (flow_lists) |maybe_made| {
            const made: *const FlowClips = maybe_made orelse continue;
            for (made.clips, made.labels) |*clip, label| {
                self.clips[at] = clip;
                self.labels[at] = label;
                at += 1;
            }
        }
        // The slots past them all, each labelled by its slots.
        if (slots) |made| {
            for (made.clips, made.labels) |*clip, label| {
                self.clips[at] = clip;
                self.labels[at] = label;
                at += 1;
            }
        }
        return self;
    }

    fn deinit(self: *RunClips, gpa: Allocator) void {
        // The mirror images' labels, after the judged clips' - which are the motion's own text, not this struct's;
        // a flow rollout's label is its `FlowClips`'s.
        const mirrored_labels: [][]const u8 = self.labels[self.judged_count..][0..self.mirrored_count];
        for (mirrored_labels) |mirrored_label| {
            gpa.free(mirrored_label);
        }
        gpa.free(self.labels);
        gpa.free(self.clips);
    }

    /// The frames of every clip together: what the learner's tables hold a row of each.
    fn frameCount(self: *const RunClips) usize {
        var frames: usize = 0;
        for (self.clips) |clip| {
            frames += clip.frame_count;
        }
        return frames;
    }
};

// ---- A run's stream ----

/// WHAT A RUN ON A STREAM TRAINS ON (`robot_stream.Recipe`; robotgpu_plan.md v10): a motion matching character for each
/// of the fleet's, whose slots are the run's trained clips - in a flow's rollouts' place among them (`RunClips`) - and
/// what is measured before the first round, a slot holding one second of motion alone: how the features spread and how
/// far each joint turns. Built in place (`init`): the stream keeps a pointer to its motions.
const RunStream = struct {
    gpa: Allocator,
    recipe: robot_stream.Recipe,
    stage: robot_stream.GenoMotions,
    /// The recipe's, where it names one; and those of the stream's characters it leads, where it leads any.
    imaginer: ?Imaginer,
    leaders: ?Leaders = null,
    stream: *robot_stream.Stream,
    /// The slots as the fleet follows them: the stream's own clips, each with a label.
    slots: FlowClips,
    /// The land's columns, where the recipe has one (`robot_stream.Land`); else none.
    land_heights: []f32 = &.{},
    /// Each character's first rounds, one clip a character, and a pointer to each.
    sample: []dance.Clip,
    sample_pointers: []*const dance.Clip,
    /// What the fleet's joints may turn in, over every take, the sample and Geno's own clips.
    rotation_boxes: []?rbt.RotationBox,
    /// Whether each character is told the input alone in the window about to be acted.
    told_nothing: []bool,
    /// The bodies fallen limp that episodes may begin on: made once the learner is (`runDynaFlow`), in its arena.
    limp_falls: []const track.FallenPose = &.{},
    /// What motion matching answers the policy's bodies with, while the recipe wants more of them kept.
    answers: ?Answers = null,

    /// Where they are written, in the run's folder.
    const answers_file_name: []const u8 = "answers.znet";

    /// The takes of the recipe's folder read, the motions made of them and the stream played its measured rounds. A
    /// take that cannot be read, or an imaginer, is said and refused (`error.RunRefused`).
    fn init(
        run_stream: *RunStream,
        gpa: Allocator,
        io: Io,
        body: *const GenoBody,
        run: lab.GenoRun,
        settings: lab.SuperTrackLearner,
        thread_count: u32,
    ) !void {
        const started_ms: f64 = wgpu.nowMs();
        const recipe: robot_stream.Recipe = run.task.stream;
        var stage: robot_stream.GenoMotions = try readMotions(gpa, io, body, recipe);
        errdefer stage.deinit();
        var imaginer: ?Imaginer = try readImaginer(gpa, io, recipe.imaginer);
        errdefer if (imaginer) |*read| {
            read.deinit();
        };
        const model: *const rbt.Model = &body.imported.model;
        const rotation_boxes: []?rbt.RotationBox = try gpa.alloc(?rbt.RotationBox, model.joint_count);
        errdefer gpa.free(rotation_boxes);
        const told_nothing: []bool = try gpa.alloc(bool, settings.characters);
        @memset(told_nothing, false);
        errdefer gpa.free(told_nothing);
        run_stream.* = .{
            .gpa = gpa,
            .recipe = recipe,
            .stage = stage,
            .imaginer = imaginer,
            .stream = undefined,
            .slots = undefined,
            .sample = undefined,
            .sample_pointers = undefined,
            .rotation_boxes = rotation_boxes,
            .told_nothing = told_nothing,
        };
        // A slot holds the learner's window and what its last sites look ahead at; the player changes his mind where a
        // chunk of the policy's begins.
        const decide_every: u32 = settings.decide_every;
        const window_decisions: u32 = dynaflow_trainer.windowDecisions(settings.dynaflow, settings.collect);
        var ahead_decisions: u32 = 0;
        for (settings.dynaflow.times_ahead) |time_ahead| {
            ahead_decisions = @max(ahead_decisions, time_ahead);
        }
        // What is measured on the stream - the inputs' normaliser, the joints' boxes - is measured before any stand is
        // long, so that a run can begin on the policy of one whose player asked for none.
        var player: robot_stream.PlayerSettings = recipe.player;
        player.chunk_frames = settings.dynaflow.chunk_decisions * decide_every;
        player.long_stand_share = 0;
        const led_count: usize = @round(recipe.imagined_share * _f32(settings.characters));
        if (led_count > 0) {
            // A band a thread: every row of a chunk's draw shares the reading of the network.
            run_stream.leaders = try Leaders.init(gpa, &run_stream.stage, &run_stream.imaginer.?, .{
                .characters = led_count,
                .band_characters = (led_count + thread_count - 1) / thread_count,
            });
        }
        errdefer if (run_stream.leaders) |*leaders| {
            leaders.deinit();
        };
        const stream: *robot_stream.Stream = try .init(gpa, &run_stream.stage, .{
            .characters = settings.characters,
            .shape = .{
                .round_frames = window_decisions * decide_every,
                .ahead_frames = ahead_decisions * decide_every,
            },
            .player = player,
            .body_starts = recipe.body_starts,
            .answers_followers = recipe.answers_followers,
            .answers_apart_metres = recipe.answers_apart_metres,
            .other_leader = if (run_stream.leaders) |*leaders| leaders.asOtherLeader() else null,
            .on_land = recipe.land != null,
            .growth = if (recipe.land) |land| land.growth else .{},
            .threads = thread_count,
            .io = io,
        });
        errdefer stream.deinit();
        run_stream.stream = stream;
        if (recipe.land) |land| {
            run_stream.land_heights = try land.hills.make(gpa);
        }
        errdefer gpa.free(run_stream.land_heights);
        if (recipe.kept_answers > 0) {
            run_stream.answers =
                try Answers.init(gpa, &run_stream.stage, stream.options.shape, recipe.kept_answers);
        }
        errdefer if (run_stream.answers) |*answers| {
            answers.deinit();
        };
        const labels: [][]const u8 = try gpa.alloc([]const u8, stream.clips.len);
        errdefer gpa.free(labels);
        @memset(labels, "stream");
        run_stream.slots = .{ .clips = stream.followed, .labels = labels };
        const sample: []dance.Clip = try stream.sampleClips(gpa, recipe.measured_rounds);
        errdefer deinitClips(gpa, sample);
        run_stream.sample = sample;
        stream.options.player.long_stand_share = recipe.player.long_stand_share;
        // On the land the joints turn farther than on a floor: the sample laid on its highest steps counts as well.
        const land_field: ?robot_ground.Field = run_stream.ground();
        const laid: []dance.Clip = if (land_field) |field| try stream.laidOnTheLand(gpa, sample, field) else &.{};
        defer deinitClips(gpa, laid);
        const own_clips: [4]*const dance.Clip = body.clipsOf(false);
        const measured_on_the_floor: usize = sample.len + own_clips.len;
        const measured: []*const dance.Clip = try gpa.alloc(*const dance.Clip, measured_on_the_floor + laid.len);
        defer gpa.free(measured);
        for (measured[0..sample.len], sample) |*pointer, *clip| {
            pointer.* = clip;
        }
        @memcpy(measured[sample.len..measured_on_the_floor], &own_clips);
        for (measured[measured_on_the_floor..], laid) |*pointer, *clip| {
            pointer.* = clip;
        }
        run_stream.sample_pointers = try gpa.dupe(*const dance.Clip, measured[0..measured_on_the_floor]);
        errdefer gpa.free(run_stream.sample_pointers);
        const margin: f32 = (track.Fleet.Options{}).rotation_box_margin;
        try run_stream.stage.jointBoxes(gpa, measured, margin, rotation_boxes);
        const motions: *const z.matched_character.Motions = &run_stream.stage.motions;
        var sampled_seconds: f32 = 0;
        for (sample) |clip| {
            sampled_seconds += _f32(clip.frame_count) * clip.frame_time;
        }
        say(io, "geno_trainer: the stream - {d} takes on Geno, {d} frames searched, {d} ways down, {d} ways up, {d} " ++
            "pieces of the dance; {d} characters, {d} of them led by the imaginer, a slot of {d} frames each; " ++
            "{d:.1} minutes of it played to measure on; in {d:.1} s", .{
            run_stream.stage.take_names.len,
            motions.database.searchTable(0).frames.len,
            motions.ways_down.items.len,
            motions.ways_up.items.len,
            motions.dance_piece_count,
            stream.clips.len,
            stream.otherLedCount(),
            stream.options.shape.frameCount(),
            sampled_seconds / 60,
            (wgpu.nowMs() - started_ms) / 1000,
        });
    }

    /// The land its characters walk on (`track.Task.ground`); null: a flat floor.
    fn ground(run_stream: *const RunStream) ?robot_ground.Field {
        const land: robot_stream.Land = run_stream.recipe.land orelse return null;
        return .{ .side_bits = land.hills.side_bits, .heights = run_stream.land_heights };
    }

    /// THE TAKES OF `recipe` AS GENO's MOTIONS: what motion matching plays for its stream, and for the course, at its
    /// pace and keeping its balance as the recipe says. A take that cannot be read is said and refused
    /// (`error.RunRefused`).
    fn readMotions(
        gpa: Allocator,
        io: Io,
        body: *const GenoBody,
        recipe: robot_stream.Recipe,
    ) !robot_stream.GenoMotions {
        // The takes' bytes, needed until the motions are made of them.
        var takes_arena: ArenaAllocator = .init(gpa);
        defer takes_arena.deinit();
        var why: []const u8 = "";
        const files: []z.matched_character.TakeFile =
            robot_stream.readTakeFolder(takes_arena.allocator(), io, recipe.folder, &why) catch |err| {
                if (err != error.TakesNotRead) {
                    return err;
                }
                say(io, "geno_trainer: refused: task.stream.folder: {s}", .{why});
                return error.RunRefused;
            };
        for (files) |*file| {
            file.take.pace *= recipe.pace;
        }
        var bind: geno.Posed = try geno.readPose(gpa, geno.bind_bvh);
        defer bind.deinit(gpa);
        var stage: robot_stream.GenoMotions = try .init(gpa, &body.imported, bind, files);
        errdefer stage.deinit();
        if (recipe.balance.is_on) {
            try stage.keepBalance(recipe.balance);
        }
        return stage;
    }

    /// The imaginer kept at `path`; none where that is empty.
    fn readImaginer(gpa: Allocator, io: Io, path: []const u8) !?Imaginer {
        if (path.len == 0) {
            return null;
        }
        var arena_state: ArenaAllocator = .init(gpa);
        defer arena_state.deinit();
        const file: ?[]const u8 = try readWhole(arena_state.allocator(), io, path, RunFile.most_network_bytes);
        const bytes: []const u8 = file orelse {
            say(io, "geno_trainer: refused: task.stream.imaginer: no file {s}", .{path});
            return error.RunRefused;
        };
        const imaginer: Imaginer = Imaginer.init(gpa, bytes, .{}) catch |err| {
            if (err == error.OutOfMemory) {
                return err;
            }
            say(io, "geno_trainer: refused: task.stream.imaginer: {s}: {s}", .{ path, @errorName(err) });
            return error.RunRefused;
        };
        say(io, "geno_trainer: an imaginer read, {d} MB: {s}", .{ bytes.len / 1_000_000, path });
        return imaginer;
    }

    fn deinitClips(gpa: Allocator, clips: []dance.Clip) void {
        for (clips) |*clip| {
            clip.deinit();
        }
        gpa.free(clips);
    }

    fn deinit(run_stream: *RunStream) void {
        const gpa: Allocator = run_stream.gpa;
        gpa.free(run_stream.sample_pointers);
        deinitClips(gpa, run_stream.sample);
        gpa.free(run_stream.slots.labels);
        if (run_stream.answers) |*answers| {
            answers.deinit();
        }
        run_stream.stream.deinit();
        if (run_stream.leaders) |*leaders| {
            leaders.deinit();
        }
        if (run_stream.imaginer) |*imaginer| {
            imaginer.deinit();
        }
        gpa.free(run_stream.land_heights);
        gpa.free(run_stream.told_nothing);
        gpa.free(run_stream.rotation_boxes);
        run_stream.stage.deinit();
        run_stream.* = undefined;
    }

    /// The rounds played before the first, as the features' normaliser is measured on them.
    fn sampleClips(run_stream: *const RunStream) []const *const dance.Clip {
        return run_stream.sample_pointers[0..run_stream.sample.len];
    }

    /// THE STREAM MADE READY FOR THE NEXT ROUND of `chunk_learner` (`robot_stream.Stream.beginRound`): told who is told
    /// the input alone in the window about to be acted.
    fn beginRound(run_stream: *RunStream, chunk_learner: *const DynaFlowRun.Learner) void {
        for (run_stream.told_nothing, 0..) |*told, character| {
            told.* = chunk_learner.toldNoSite(character);
        }
        run_stream.stream.beginRound(chunk_learner.fleet, run_stream.told_nothing, run_stream.limp_falls);
    }

    /// Motion matching's answers of the round just made ready kept (`Recipe.kept_answers`), and written into the run's
    /// `folder` once there are as many as the recipe asks for.
    fn keepAnswers(run_stream: *RunStream, io: Io, folder: []const u8) !void {
        const answers: *Answers = if (run_stream.answers) |*kept| kept else return;
        if (answers.isFull()) {
            return;
        }
        answers.keep(run_stream.stream);
        if (!answers.isFull()) {
            return;
        }
        const gpa: Allocator = run_stream.gpa;
        const bytes: []u8 = try answers.encode(gpa);
        defer gpa.free(bytes);
        const path: []const u8 = try std.fs.path.join(gpa, &.{ folder, answers_file_name });
        defer gpa.free(path);
        try writeWhole(gpa, io, path, bytes);
        say(io, "geno_trainer: {d} of motion matching's answers to the policy's bodies kept, {d} MB: {s}", .{
            answers.count,
            bytes.len / 1_000_000,
            path,
        });
    }

    /// The stream as the learner asks it in the middle of a round, for those who stray and go on - after every
    /// decision, so that it watches them for a fall there too.
    fn answerer(run_stream: *const RunStream) dynaflow_learner.Answerer {
        return .{ .context = run_stream.stream, .answerFn = answerStrayed };
    }

    fn answerStrayed(context: *anyopaque, fleet: *track.Fleet) void {
        const stream: *robot_stream.Stream = @ptrCast(@alignCast(context));
        stream.watchFalls(fleet);
        stream.answerStrayed(fleet);
    }

    /// What the last turns did, what is fallen in, by name, and how steep the land has become.
    fn sayTurns(run_stream: *RunStream, io: Io) void {
        const counts: robot_stream.Stream.TurnCounts = run_stream.stream.takeCounts();
        var falls_buffer: [800]u8 = undefined;
        var falls: Io.Writer = .fixed(&falls_buffer);
        // lint:off catch-suppression: a line cut short says what fits
        run_stream.stream.writeFalls(&falls) catch {};
        const turns: f32 = _f32(@max(counts.turns, 1));
        say(io, "geno_trainer: the stream, a round - {d:.0} characters' motions begun again on their bodies, {d:.0} " ++
            "more where they had strayed, {d:.1} episodes begun on a fallen body, {d:.0} references lost, {d:.0} of " ++
            "them the imaginer's; {s}", .{
            _f32(counts.answered) / turns,
            _f32(counts.answered_midway) / turns,
            _f32(counts.begun_on_bodies) / turns,
            _f32(counts.lost) / turns,
            _f32(counts.lost_by_other) / turns,
            falls.buffered(),
        });
        var fall_counts_buffer: [400]u8 = undefined;
        var fall_counts: Io.Writer = .fixed(&fall_counts_buffer);
        // lint:off catch-suppression: a line cut short says what fits
        counts.writeFallCounts(&fall_counts) catch {};
        say(io, "geno_trainer: of those on their feet - {s}", .{fall_counts.buffered()});
        if (run_stream.recipe.land) |land| {
            const stream: *const robot_stream.Stream = run_stream.stream;
            const whom: []const u8 = if (run_stream.recipe.taken_along.holds()) "of those who go by themselves" else "";
            say(io, "geno_trainer: the land - steps of up to {d:.1} cm; a round, {d:.1} % of those on it go down " ++
                "unpushed, and {d:.1} % of those on the flat floor {s}", .{
                100 * stream.steepness * land.hills.step,
                100 * stream.going_down.on_the_land,
                100 * stream.going_down.on_the_floor,
                whom,
            });
        }
    }
};

/// THE MINUTES A RUN's POLICY IS JUDGED BY (`robot_course`; robotgpu_plan.md v10's section 7): what each player asks,
/// played once by the run's own motion matching, and how the policy did in them at each judgement - a line each, and a
/// row each in the folder's `course_file_name`.
const RunCourse = struct {
    gpa: Allocator,
    minutes: std.EnumArray(robot_course.Stick, robot_course.Minutes),
    /// Who leads where an imaginer does (`robot_course.Way.imagined`); null: those trials are left out.
    imaginer: ?*const Imaginer,
    /// The ways judged, where none are named beside a judgement (`robot_stream.Recipe.course_ways`).
    ways: []const u8,
    rows: ArrayList(u8) = .empty,
    threads: robot_course.Threads,

    const course_file_name: []const u8 = "course.csv";

    /// ONE THING HE IS JUDGED BY.
    const Trial = struct {
        stick: robot_course.Stick,
        way: robot_course.Way,
        shove: ?robot_course.Shove = null,
    };

    const trials = [_]Trial{
        .{ .stick = .gentle, .way = .following },
        .{ .stick = .wild, .way = .following },
        .{ .stick = .course, .way = .following },
        .{ .stick = .gentle, .way = .answered },
        .{ .stick = .wild, .way = .answered },
        .{ .stick = .course, .way = .answered },
        .{ .stick = .gentle, .way = .from_noise },
        .{ .stick = .wild, .way = .from_noise },
        .{ .stick = .course, .way = .from_noise },
        .{ .stick = .gentle, .way = .imagined },
        .{ .stick = .wild, .way = .imagined },
        .{ .stick = .course, .way = .imagined },
        .{ .stick = .course, .way = .alone },
        .{ .stick = .gentle, .way = .alone },
        .{ .stick = .running, .way = .alone, .shove = .{} },
        .{ .stick = .running, .way = .answered, .shove = .{} },
        .{ .stick = .running, .way = .imagined, .shove = .{} },
        .{ .stick = .standing, .way = .alone, .shove = .to_the_floor },
        .{ .stick = .standing, .way = .answered, .shove = .to_the_floor },
        .{ .stick = .standing, .way = .imagined, .shove = .to_the_floor },
        .{ .stick = .dancing, .way = .alone },
        .{ .stick = .dancing, .way = .answered },
        .{ .stick = .dancing, .way = .imagined },
        .{ .stick = .dancing, .way = .answered, .shove = .in_a_dance },
        .{ .stick = .dancing, .way = .imagined, .shove = .in_a_dance },
        .{ .stick = .standing, .way = .from_noise },
        .{ .stick = .standing, .way = .alone },
        .{ .stick = .standing, .way = .answered },
        .{ .stick = .standing, .way = .imagined },
        .{ .stick = .turning, .way = .from_noise },
        .{ .stick = .turning, .way = .alone },
        .{ .stick = .turning, .way = .answered },
        .{ .stick = .turning, .way = .imagined },
        .{ .stick = .lying, .way = .from_noise },
        .{ .stick = .lying, .way = .alone },
        .{ .stick = .lying, .way = .answered },
        .{ .stick = .lying, .way = .imagined },
        .{ .stick = .strafing, .way = .from_noise },
        .{ .stick = .strafing, .way = .alone },
        .{ .stick = .strafing, .way = .answered },
        .{ .stick = .strafing, .way = .imagined },
        .{ .stick = .keys, .way = .from_noise },
        .{ .stick = .keys, .way = .answered },
    };

    /// NO TRIAL IS LEFT OUT WITHOUT A WORD: a run that names a way or a player there is none of, in its recipe or on
    /// its command line (`where`), is said and refused.
    fn refuseUnknown(
        io: Io,
        comptime Named: type,
        names: []const u8,
        where: []const u8,
    ) error{RunRefused}!void {
        const unknown: []const u8 = robot_course.firstUnknown(Named, names) orelse return;
        const known: []const u8 = comptime known: {
            var list: []const u8 = "";
            for (std.enums.values(Named)) |one| {
                list = list ++ " " ++ @tagName(one);
            }
            break :known list;
        };
        say(io, "geno_trainer: refused: {s}: there is no \"{s}\"; there are, commas between them:{s}", .{
            where,
            unknown,
            known,
        });
        return error.RunRefused;
    }

    /// `characters` of each player, on `thread_count` of `io`'s threads, played by `motions` - which, like the
    /// `imaginer`, stay where they are. Refused where `ways`, the recipe's, names one there is none of.
    fn init(
        gpa: Allocator,
        io: Io,
        motions: *const robot_stream.GenoMotions,
        imaginer: ?*const Imaginer,
        ways: []const u8,
        characters: u32,
        chunk_frames: u32,
        thread_count: u32,
    ) !RunCourse {
        try refuseUnknown(io, robot_course.Way, ways, "task.stream.course_ways");
        const started_ms: f64 = wgpu.nowMs();
        var minutes: std.EnumArray(robot_course.Stick, robot_course.Minutes) = .initUndefined();
        var made: usize = 0;
        errdefer for (minutes.values[0..made]) |*one| {
            one.deinit();
        };
        for (std.enums.values(robot_course.Stick)) |stick| {
            minutes.set(stick, try robot_course.Minutes.init(gpa, motions, stick, .{
                .characters = characters,
                .chunk_frames = chunk_frames,
                .threads = thread_count,
                .io = io,
            }));
            made += 1;
        }
        say(io, "geno_trainer: the course and the other players' minutes played by motion matching, {d} characters " ++
            "each, in {d:.1} s", .{ characters, (wgpu.nowMs() - started_ms) / 1000 });
        for ([_]robot_course.Stick{ .gentle, .turning, .strafing }) |stick| {
            const its_own: robot_course.Reading = .ofItsLeader(minutes.getPtrConst(stick));
            say(io, "geno_trainer: motion matching itself, behind {s}: {d:.0}% of the speed asked, facing {d:.0} " ++
                "degrees off", .{ stick.text(), 100 * its_own.speedShare(), its_own.turnedAwayDegrees() });
        }
        const threads: robot_course.Threads = .{ .count = thread_count, .io = io };
        return .{ .gpa = gpa, .minutes = minutes, .imaginer = imaginer, .ways = ways, .threads = threads };
    }

    fn deinit(course: *RunCourse) void {
        for (&course.minutes.values) |*one| {
            one.deinit();
        }
        course.rows.deinit(course.gpa);
        course.* = undefined;
    }

    /// WHAT IS JUDGED TO BE WATCHED (`--judge-saved`, `--judge-course`): its motions written to `motions_path`, where
    /// one is given (`WatchedCourse`); and the trials alone whose ways and players `ways` and `sticks` name, commas
    /// between them, where they name any - `ways` in place of the recipe's own (`robot_stream.Recipe.course_ways`).
    const Watch = struct {
        motions_path: ?[]const u8 = null,
        ways: []const u8 = "",
        sticks: []const u8 = "",
        together: robot_stream.Together = .{},
        /// Where a chunk that he is handed begins, and in how many steps it is made: the recipe's own where 0.
        start_time: f32 = 0,
        steps: u32 = 0,
        /// The same of a chunk that he saves himself with (`robot_course.Judged.saving`).
        saves_from: f32 = 0,
        saves_steps: u32 = 0,
        /// How much of the noise a chunk begins from that is not handed to him (`ActorSettings.noise_share`).
        noise_share: f32 = 1,
        /// How hard whoever is shoved in the middle of a dance is shoved, in m/s.
        dance_shove_speed: f32 = robot_course.Shove.in_a_dance.speed,
        /// How high the steps are that he is judged on, beside the game's (`robot_course.Land`); 0, a flat floor.
        steepness: f32 = 0,
        /// How much of the floor's friction the steps' walls have (`robot_ground.Field.wall_grip`).
        wall_grip: f32 = 1,
        /// The force that helps him: by itself only his leader's push, as much of it as he trained with. A run judges
        /// its policy with this, so that its own lines and `--judge-course`'s tell of the same walker.
        help: track.Help = .{ .leaders_share = as_in_training },

        /// For `help.leaders_share` (`--course-help-leaders`), as any share below 0: the one he trained with.
        const as_in_training: f32 = -1;

        /// The hills he is judged on: not those he was trained on.
        const hills: robot_ground.Hills = .{ .seed = 2 };

        /// The force that helps a policy that got `trained_share` of its leader's push in its training.
        fn helpOf(watch: Watch, trained_share: f32) track.Help {
            var help: track.Help = watch.help;
            if (help.leaders_share < 0) {
                help.leaders_share = trained_share;
            }
            return help;
        }

        /// `trial`'s shove as this judgement gives it.
        fn shoveOf(watch: Watch, trial: Trial) ?robot_course.Shove {
            var shove: robot_course.Shove = trial.shove orelse return null;
            if (trial.stick == .dancing) {
                shove.speed = watch.dance_shove_speed;
            }
            return shove;
        }
    };

    /// Whether `names`, commas between them, holds `name`; where it names none, they are all meant.
    fn areMeant(names: []const u8, name: []const u8) bool {
        var each: std.mem.SplitIterator(u8, .scalar) = splitScalar(u8, names, ',');
        return names.len == 0 or while (each.next()) |one| {
            if (eql(u8, one, name)) {
                break true;
            }
        } else false;
    }

    /// `dynaflow_run`'s policy, its slow average, as the course judges it.
    fn judgedOf(dynaflow_run: *const DynaFlowRun) robot_course.Judged {
        const recipe: dynaflow_trainer.Recipe = dynaflow_run.recipe;
        return robot_course.Judged.init(
            dynaflow_run.model,
            dynaflow_run.judge_options,
            dynaflow_run.playedPolicy(),
            dynaflow_trainer.actorSettings(recipe, dynaflow_run.chunk_learner.options),
            dynaflow_run.playedSettings(recipe.play_steps),
        );
    }

    /// `policy` judged by every trial at `iteration`: said, and written to `folder`'s file where one is given.
    fn judge(
        course: *RunCourse,
        io: Io,
        folder: ?[]const u8,
        policy: robot_course.Judged,
        iteration: u64,
        training_minutes: f32,
        watch: Watch,
    ) !void {
        const gpa: Allocator = course.gpa;
        const started_ms: f64 = wgpu.nowMs();
        var watched_arena: ArenaAllocator = .init(gpa);
        defer watched_arena.deinit();
        var watched: ArrayList(WatchedCourse.Trial) = .empty;
        const watched_characters: usize = WatchedCourse.characters_a_trial;
        const body_count: usize = policy.model.body_count;
        var judged: robot_course.Judged = policy;
        judged.imaginer = course.imaginer;
        judged.together = watch.together;
        if (watch.start_time > 0) {
            judged.following.sampler.start_time = watch.start_time;
        }
        if (watch.steps > 0) {
            judged.following.sampler.steps = watch.steps;
        }
        judged.from_noise.noise_share *= watch.noise_share;
        judged.alone.noise_share *= watch.noise_share;
        var saving: dynaflow_learner.ActorSettings = judged.from_noise;
        saving.sampler.start_time = watch.saves_from;
        if (watch.saves_steps > 0) {
            saving.sampler.steps = watch.saves_steps;
        }
        judged.saving = saving;
        judged.options.task.help = watch.helpOf(judged.options.task.help.leaders_share);
        const is_on_the_land: bool = watch.steepness > 0;
        if (is_on_the_land) {
            const hills: robot_ground.Hills = Watch.hills;
            const heights: []const f32 = try hills.make(watched_arena.allocator());
            const field: robot_ground.Field = .{
                .side_bits = hills.side_bits,
                .heights = heights,
                .wall_grip = watch.wall_grip,
            };
            judged.land = .{ .field = field, .steepness = watch.steepness };
            say(io, "geno_trainer: judged on hills of steps of {d:.0} cm", .{100 * hills.step * watch.steepness});
        }
        const ways: []const u8 = if (watch.ways.len > 0) watch.ways else course.ways;
        if (course.rows.items.len == 0) {
            try course.rows.appendSlice(gpa, robot_course.Reading.csv_header);
        }
        var rows: Io.Writer.Allocating = .fromArrayList(gpa, &course.rows);
        defer course.rows = rows.toArrayList();
        for (trials) |trial| {
            const has_its_leader: bool = trial.way != .imagined or course.imaginer != null;
            const is_asked_for: bool =
                areMeant(ways, @tagName(trial.way)) and areMeant(watch.sticks, @tagName(trial.stick));
            if (!has_its_leader or !is_asked_for) {
                continue;
            }
            const minutes: *const robot_course.Minutes = course.minutes.getPtrConst(trial.stick);
            const own_shove: ?robot_course.Shove = watch.shoveOf(trial);
            // Every body of every character: a trial's are let go before the next one's are kept.
            var trial_arena: ArenaAllocator = .init(gpa);
            defer trial_arena.deinit();
            const recording: ?robot_course.Recording = if (watch.motions_path != null)
                try .init(trial_arena.allocator(), minutes, body_count, judged.options.decide_every)
            else
                null;
            const kept: ?*const robot_course.Recording = if (recording) |*one| one else null;
            const reading: robot_course.Reading =
                try robot_course.judge(gpa, judged, minutes, trial.way, own_shove, course.threads, kept);
            if (kept) |one| {
                const arena: Allocator = watched_arena.allocator();
                try watched.append(arena, .{
                    .stick = trial.stick,
                    .way = trial.way,
                    .is_shoved = own_shove != null,
                    .characters = try WatchedCourse.charactersOf(arena, one, body_count, watched_characters),
                });
            }
            var line_buffer: [1600]u8 = undefined;
            var line: Io.Writer = .fixed(&line_buffer);
            // lint:off catch-suppression: a line cut short says what fits
            reading.write(&line, trial.stick, trial.way) catch {};
            if (own_shove) |shove| {
                // lint:off catch-suppression: a line cut short says what fits
                line.print(", shoved at {d} m/s", .{shove.speed}) catch {};
            }
            say(io, "judged at iteration {d}, {s}", .{ iteration, line.buffered() });
            try rows.writer.print("{d},{d:.2},", .{ iteration, training_minutes });
            try reading.writeRow(&rows.writer, trial.stick, trial.way, own_shove);
        }
        say(io, "geno_trainer: the course judged in {d:.1} s", .{(wgpu.nowMs() - started_ms) / 1000});
        if (folder) |named| {
            var arena_state: ArenaAllocator = .init(gpa);
            defer arena_state.deinit();
            const arena: Allocator = arena_state.allocator();
            try writeWhole(arena, io, try pathIn(arena, named, course_file_name), rows.written());
        }
        if (watch.motions_path) |path| {
            const arena: Allocator = watched_arena.allocator();
            const frame_time: f32 = course.minutes.getPtrConst(.gentle).clips[0].frame_time;
            const watched_course: WatchedCourse = .{
                .seconds_a_moment = track.secondsPerDecision(frame_time, judged.options.decide_every),
                .parents = judged.model.body_parent,
                .trials = watched.items,
            };
            const json: []const u8 = try std.json.Stringify.valueAlloc(arena, watched_course, .{});
            try writeWhole(arena, io, path, json);
            say(io, "geno_trainer: --course-motions: {d} trials, {d} characters each at most, written to be " ++
                "watched: {s}, {d} MB", .{
                watched.items.len,
                watched_characters,
                path,
                json.len / 1_000_000,
            });
        }
    }
};

test "geno_trainer: a run judges its policy with the push it trained with, and another judge with the one he names" {
    const of_the_run: RunCourse.Watch = .{};
    try expectEqual(@as(f32, 1), of_the_run.helpOf(1).leaders_share);
    try expectEqual(@as(f32, 0.5), of_the_run.helpOf(0.5).leaders_share);
    try expect(!of_the_run.helpOf(0).isOn());
    const without_it: RunCourse.Watch = .{ .help = .{ .leaders_share = 0 } };
    try expect(!without_it.helpOf(1).isOn());
}

// ---- A folder of runs, reported ----

/// Whether `run`'s returns' probe began any start lying (`track.ReturnKind.fallen`).
fn hasFallenStarts(run: lab.ReportRun) bool {
    for (run.returns) |read_line| {
        if (read_line.line.kind == .fallen) {
            return true;
        }
    }
    return false;
}

/// THE LIE OF EACH FRAME OF A RUN's LYING CLIP (`--report`, B562): the clip its returns' fallen starts lie as - the
/// first of its motion's judged clips whose pose lies, found as the returns' probe finds it (`track.firstLyingClip`,
/// with the probe's own task and lying share) - each frame's lie read from its root (`track.clipLies`). Empty where the
/// run's recipe did not read, it began no start lying, or no clip of its motion lies. Memory: the table in `arena`;
/// the clips in `gpa`, freed before the return.
fn lyingLiesOfRun(
    gpa: Allocator,
    arena: Allocator,
    body: *GenoBody,
    run: lab.ReportRun,
) ![]const track.Lie {
    const recipe: lab.GenoRun = run.run orelse return &.{};
    if (!hasFallenStarts(run)) {
        return &.{};
    }
    const motion: lab.GenoMotion = recipe.task.motion;
    const variants: lab.ClipVariants = recipe.task.variants;
    var run_clips: RunClips = try .init(gpa, body, motion, variants, null, null, null, null, null);
    defer run_clips.deinit(gpa);
    const judged_clips: []const *const dance.Clip = run_clips.clips[0..run_clips.judged_count];
    const model: *rbt.Model = &body.imported.model;
    const head_options: track.Fleet.Options = .{ .task = geno.tracking_task, .body_names = body.imported.names };
    const lying_share: f32 = (track.ReturnProbe{}).lying_share;
    const lying_clip: usize =
        try track.firstLyingClip(gpa, model, judged_clips, head_options, lying_share) orelse return &.{};
    const lies: []track.Lie =
        try track.clipLies(gpa, model, judged_clips[lying_clip], geno.tracking_task.rest_facing);
    defer gpa.free(lies);
    return arena.dupe(track.Lie, lies);
}

/// THE REPORT OF A FOLDER OF RUNS (`--report=<folder>`, `lab.RunsReport`): every run folder in it, by name, read -
/// its parameters, status, log, judgements, recovery and returns' probes, its student's judgements and probes, its
/// kernels' times, and its flow's files and get-up probes - and the report written beside them as `report.txt` and on
/// the console. No device is touched: files are read - and, for a run whose returns' probe began starts lying, its
/// motion's clips made, so that its fallen starts are counted by how they lie (`lyingLiesOfRun`). The
/// control is the run named `control_name`, or the first. Memory: the files' texts and the report in `arena`; the
/// parsers' scratch in `gpa`.
fn writeRunsReport(
    gpa: Allocator,
    arena: Allocator,
    io: Io,
    runs_folder: []const u8,
    control_name: []const u8,
) !Exit {
    const names: []const []const u8 = try folderNamesInOrder(gpa, arena, io, runs_folder);
    if (names.len == 0) {
        say(io, "geno_trainer: refused: no run folders in {s}", .{runs_folder});
        return .refused;
    }
    var runs: ArrayList(lab.ReportRun) = .empty;
    // Geno's body, made once, at the first run whose lying clip's lies the report needs.
    var body: GenoBody = undefined;
    var body_made: bool = false;
    defer if (body_made) {
        body.deinit();
    };
    for (names) |name| {
        const folder: []const u8 = try pathIn(arena, runs_folder, name);
        var texts: lab.ReportTexts = .{
            .name = name,
            .parameters = try readTextEndingInZero(arena, io, folder, RunFile.parameters.fileName()),
            .status = try readTextEndingInZero(arena, io, folder, RunFile.status.fileName()),
            .log = try readTextEndingInZero(arena, io, folder, RunFile.log.fileName()),
            .judgements = try readTextEndingInZero(arena, io, folder, RunFile.judgements.fileName()),
            .recoveries = try readTextEndingInZero(arena, io, folder, RunFile.recoveries.fileName()),
            .student_judgements = try readTextEndingInZero(arena, io, folder, RunFile.student_judgements.fileName()),
            .student_recoveries = try readTextEndingInZero(arena, io, folder, RunFile.student_recoveries.fileName()),
            .kernel_times = try readTextEndingInZero(arena, io, folder, RunFile.kernel_times.fileName()),
            .flow_log = try readTextEndingInZero(arena, io, folder, RunFile.flow_log.fileName()),
            .flow_measures = try readTextEndingInZero(arena, io, folder, RunFile.flow_measures.fileName()),
            .latent_fit = try readTextEndingInZero(arena, io, folder, RunFile.latent_fit.fileName()),
            .flow_curve = try readTextEndingInZero(arena, io, folder, RunFile.flow_curve.fileName()),
            .flow_branches = try readTextEndingInZero(arena, io, folder, RunFile.flow_branches.fileName()),
            .flow_display = try readTextEndingInZero(arena, io, folder, RunFile.flow_display.fileName()),
            .flow_clips = try readTextEndingInZero(arena, io, folder, RunFile.flow_clips.fileName()),
            .returns = try readTextEndingInZero(arena, io, folder, RunFile.returns.fileName()),
        };
        for (&texts.flow_getup_probes, lab.ReportTexts.getup_probe_files) |*probe_text, file| {
            probe_text.* = try readTextEndingInZero(arena, io, folder, file.fileName());
        }
        // A file the report cannot place - its columns not this build's - is said with its run's name, and the report
        // refused: never a table that leaves a run out unsaid.
        var read_run: lab.ReportRun = lab.ReportRun.read(gpa, arena, texts) catch |err| {
            say(io, "geno_trainer: the report cannot read {s}'s files: {s}", .{ name, @errorName(err) });
            return err;
        };
        const needs_lies: bool = read_run.run != null and hasFallenStarts(read_run);
        if (needs_lies and !body_made) {
            try body.init(gpa, .{});
            body_made = true;
        }
        if (needs_lies) {
            read_run.lying_lies = try lyingLiesOfRun(gpa, arena, &body, read_run);
        }
        try runs.append(arena, read_run);
    }
    const physics_steps_per_second: f32 = 1.0 / geno.physicsOptions().timestep;
    const runs_report: lab.RunsReport = try .init(gpa, arena, runs.items, control_name, physics_steps_per_second);
    var text: Io.Writer.Allocating = .init(arena);
    try runs_report.write(arena, &text.writer);
    const report_path: []const u8 = try pathIn(arena, runs_folder, "report.txt");
    try writeWhole(arena, io, report_path, text.written());
    // Then on the console, a courtesy: the file is written, and a console gone ends nothing but the showing.
    Io.File.stdout().writeStreamingAll(io, text.written()) catch return .finished;
    say(io, "geno_trainer: the report of {d} runs, written to {s}", .{ runs.items.len, report_path });
    return .finished;
}

// ---- The kinematic flow's phase ----
//
// A run whose reference is a kinematic flow's (`lab.ReferenceMotion`) begins with the flow: the Control Operators
// character with no control, trained on the minute's four takes and their mirror images on the learner's device for
// its budget, then rolled out on the host - each rollout from a frame of the takes, every next frame drawn from the
// frame before alone - and each rollout copied onto Geno as the baked clips are (`geno.copyClip`, rested on the
// floor). Those are the clips the tracker trains on. Everything the phase makes is written into the run's folder: its
// log (`flow_log.csv`), and each rollout as a clip (`flow_rollout_NN.zclip`, which a resumed run reads back instead of
// training again) and as a capture (`flow_rollout_NN.bvh`, to open in any viewer).

/// The captures the minute's four clips are cut from, in `geno.minute_cuts`'s order: the asset table's baked takes of
/// the four whole files, embedded. Each makes the take its text made, bit for bit (character_flow's test of the four).
const minute_take_captures = [4][]const u8{
    assets.dance1.bytes(),
    assets.fall_and_get_up.bytes(),
    assets.walk.bytes(),
    assets.run.bytes(),
};

/// The minute's take `index`: its baked capture loaded and made a take, as `readTake` makes one of the text. Allocated
/// from `gpa`, the caller's (`Take.deinit`).
fn readMinuteTake(gpa: Allocator, index: usize) !z.character_flow.Take {
    var capture: codecs.bvh.Data = try codecs.bvh.loadBakedTake(gpa, minute_take_captures[index]);
    defer capture.deinit();
    return z.character_flow.takeFromCapture(gpa, capture, .{});
}

/// The flow and its autoencoder on the learner's device.
const KinematicFlow = z.character_flow_kit.KinematicFlow(zn_mlp);
const PoseAutoencoder = z.character_flow_kit.PoseAutoencoder(zn_mlp);
const ChunkAutoencoder = z.character_flow_kit.ChunkAutoencoder(zn_mlp);
const ChunkCodeFlow = z.character_flow_kit.ChunkCodeFlow(zn_mlp);
const LatentStatistics = z.character_flow_kit.LatentStatistics;
const TimescaledWindow = z.character_flow_kit.TimescaledWindow;
const NetworkFile = z.kit_mlp.NetworkFile;
/// What a flow's file keeps beside its weights: its shape and its form (`KinematicFlow.weightShape`).
const FlowWeightShape = [z.character_flow_kit.KinematicFlowShape.count]u32;
const CodeFlowCounts = [z.character_flow_kit.CodeFlowShape.count]u32;

/// THE BLOCKS OF A FLOW's FILE, by name (`lab.FlowBlockNames`).
const FlowBlockNames = lab.FlowBlockNames;

/// THE FLOW's NETWORKS KEPT (`RunFile.flow_networks`): the two blocks `blocks` - the autoencoder's, then the flow's -
/// written into `folder` as one file of named blocks, each with the shape it was laid out for - what another run's
/// flow starts from (`lab.FlowReference.start_from`), so that a flow is trained once and read by every run after it;
/// said with each block's count. Memory: scratch with `gpa`, freed before the return.
fn writeFlowFile(
    gpa: Allocator,
    io: Io,
    folder: []const u8,
    blocks: *const [2]NetworkFile.Block,
) !void {
    const bytes: []u8 = try NetworkFile.encode(gpa, blocks);
    defer gpa.free(bytes);
    const path: []const u8 = try runFilePath(gpa, folder, .flow_networks);
    defer gpa.free(path);
    try writeWhole(gpa, io, path, bytes);
    say(io, "geno_trainer: the flow's networks kept - the {s}'s {d} weights and the {s}'s {d} ({s})", .{
        blocks[0].name,
        blocks[0].numbers.len,
        blocks[1].name,
        blocks[1].numbers.len,
        lab.RunFile.flow_networks.fileName(),
    });
}

/// THE FLOW's CHECKPOINT RECORD of `folder`, where a start before this one wrote one beside its networks
/// (`writeFlowCheckpoint`) - null where there is none, or none readable. Memory: scratch with `gpa`, freed before the
/// return.
fn readFlowResume(gpa: Allocator, io: Io, folder: []const u8) !?lab.FlowResume {
    const path: []const u8 = try runFilePath(gpa, folder, .flow_resume);
    defer gpa.free(path);
    const bytes: []u8 = try readWhole(gpa, io, path, lab.RunFile.most_bytes) orelse return null;
    defer gpa.free(bytes);
    const source: [:0]u8 = try gpa.dupeSentinel(u8, bytes, 0);
    defer gpa.free(source);
    return lab.FlowResume.parse(gpa, source);
}

/// ANOTHER RUN's FILE OF NETWORKS, read whole for a run that starts from it (`lab.FlowReference.start_from`; `path` as
/// the run's entry resolved it, `resolveStartFile`) - or `error.StartFileRefused`, the reason said. Memory: the bytes
/// in `arena`.
fn readStartFile(arena: Allocator, io: Io, path: []const u8) ![]const u8 {
    const bytes: []u8 = try readWhole(arena, io, path, lab.RunFile.most_network_bytes) orelse {
        say(io, "geno_trainer: refused: no file of networks at {s}", .{path});
        return error.StartFileRefused;
    };
    return bytes;
}

/// ONE BLOCK OF ANOTHER RUN's NETWORKS, from its file's bytes into `out_weights` - where the file holds a block of
/// that name, laid out for `shape` and as many numbers (`kit_mlp.NetworkFile.readBlock`) - or
/// `error.StartFileRefused`, the reason said: a file is never poured into networks shaped otherwise.
fn readStartBlock(
    io: Io,
    file_bytes: []const u8,
    path: []const u8,
    name: []const u8,
    shape: []const u32,
    out_weights: []f32,
) !void {
    NetworkFile.readBlock(file_bytes, name, shape, out_weights) catch |err| {
        const why: []const u8 = switch (err) {
            error.NotANetworkFile => "it is not a file of networks",
            error.BlockMissing => "it holds no block of that name",
            error.BlockShapeDiffers => "the block was laid out for another shape than this run's",
        };
        say(io, "geno_trainer: refused: {s}: the block \"{s}\": {s}", .{ path, name, why });
        return error.StartFileRefused;
    };
}

/// A FILE's FLOW INTO `kinematic_flow` (`lab.FlowReference.start_from`; the file's bytes, read from `path`): its
/// block as this flow lays it out and reads it - shape and form (`KinematicFlow.weightShape`), goal and all; or, for
/// a flow of the reference's form (`KinematicFlow.isReferenceForm`), a flow trained before the rise goal - its block
/// of the goalless shape (`KinematicFlow.goallessWeightShape`) - its weights widened by the goal's inputs at zero, the
/// warm start (`KinematicFlow.uploadGoallessWeights`), said. A block of any other shape or form is refused, said
/// (`readStartBlock`). Memory: scratch with `gpa`, freed before the return.
fn uploadFlowFromFile(
    gpa: Allocator,
    io: Io,
    pipe: *z.Compute(zn_mlp),
    kinematic_flow: *const KinematicFlow,
    file_bytes: []const u8,
    path: []const u8,
) !void {
    const names: FlowBlockNames = .{};
    const weights: []f32 = try gpa.alloc(f32, kinematic_flow.network.parameter_count);
    defer gpa.free(weights);
    const shape: FlowWeightShape = kinematic_flow.weightShape().counts();
    if (NetworkFile.readBlock(file_bytes, names.flow, &shape, weights)) {
        kinematic_flow.uploadWeights(pipe, weights);
        return;
    } else |err| {
        // A missing block, or no file of networks at all, is said as every refusal of a start file is.
        const is_other_shape: bool = err == error.BlockShapeDiffers;
        if (!is_other_shape) {
            return readStartBlock(io, file_bytes, path, names.flow, &shape, weights);
        }
    }
    // A flow trained before the states (KL6): its goal the rise goal's two numbers, widened by the state's at zero.
    const stateless_weights: []f32 = try gpa.alloc(f32, kinematic_flow.statelessWeightCount());
    defer gpa.free(stateless_weights);
    const stateless_shape: FlowWeightShape = kinematic_flow.statelessWeightShape().counts();
    if (NetworkFile.readBlock(file_bytes, names.flow, &stateless_shape, stateless_weights)) {
        try kinematic_flow.uploadStatelessWeights(gpa, pipe, stateless_weights);
        say(io, "geno_trainer: the file's flow was trained before the states - its {d} weights taken with the " ++
            "state's inputs at zero, so it rolls out as it did whatever state it is asked, until training teaches " ++
            "it the states ({s})", .{
            stateless_weights.len,
            path,
        });
        return;
    } else |_| {}
    // A goalless file is said as the refusal it is for a flow of another form than the reference's, which no warm
    // start serves.
    if (!kinematic_flow.isReferenceForm()) {
        return readStartBlock(io, file_bytes, path, names.flow, &shape, weights);
    }
    const goalless_weights: []f32 = try gpa.alloc(f32, kinematic_flow.goallessWeightCount());
    defer gpa.free(goalless_weights);
    const goalless_shape: [3]u32 = kinematic_flow.goallessWeightShape();
    try readStartBlock(io, file_bytes, path, names.flow, &goalless_shape, goalless_weights);
    try kinematic_flow.uploadGoallessWeights(gpa, pipe, goalless_weights);
    say(io, "geno_trainer: the file's flow was trained before the rise goal - its {d} weights taken with the " ++
        "goal's inputs at zero, so it rolls out as it did until training teaches it the goal ({s})", .{
        goalless_weights.len,
        path,
    });
}

/// WHERE A RUN's START FILE IS (`lab.FlowReference.start_from`): `relative` from the run's `folder`. A DRY RUN reads
/// the file of the same name in the dry run's folder beside it - "../03_week_flow/flow.znet" becomes
/// "../03_week_flow/dry_run/flow.znet", the networks that run's own dry run wrote, shaped as a dry run's are - and
/// gets null where there is none: a dry run then starts from nothing, since a night's file is shaped for the night.
/// Memory: the path in `arena`.
fn resolveStartFile(
    arena: Allocator,
    io: Io,
    folder: []const u8,
    relative: []const u8,
    is_dry_run: bool,
) !?[]const u8 {
    if (!is_dry_run) {
        return try resolvedPathIn(arena, folder, relative);
    }
    const source_folder: []const u8 = dirname(relative) orelse "";
    const dry_twin: []const u8 = try std.fs.path.resolveAlloc(arena, &.{
        folder,
        source_folder,
        RunFile.dry_run_folder,
        basename(relative),
    });
    const twin_bytes: ?[]u8 = try readWhole(arena, io, dry_twin, lab.RunFile.most_network_bytes);
    return if (twin_bytes != null) dry_twin else null;
}

// ---- The flow's takes ----
//
// What a flow trains on: the minute's takes, a database's takes, a run's kept rises, and the rise goals read from them.

/// THE CHOSEN TAKES' FOLDERS AS THE TRAINER OPENS THEM (`lab.ChosenTakes.folders`): each a path from the run's
/// `folder`. A DRY RUN reads each one's twin in that run's own dry run, as a start file's (`resolveStartFile`) -
/// "../02_live/chosen_getups" becomes "../02_live/dry_run/chosen_getups", what that run's dry run kept - and leaves out
/// a folder with no twin. A night's run refuses a folder that is not there (`error.ChosenFolderMissing`, said): a
/// mistaken path would otherwise refit the flow on its own takes alone. Memory: the list and its paths in `arena`.
fn chosenFoldersOf(
    arena: Allocator,
    io: Io,
    folder: []const u8,
    chosen: lab.ChosenTakes,
    is_dry_run: bool,
) ![]const []const u8 {
    const resolved: [][]const u8 = try arena.alloc([]const u8, chosen.folders.len);
    var resolved_count: usize = 0;
    for (chosen.folders) |relative| {
        if (!is_dry_run) {
            const path: []const u8 = try resolvedPathIn(arena, folder, relative);
            if (!fileExists(io, path)) {
                say(io, "geno_trainer: refused: task.reference.flow.chosen_takes.folders: {s} is not there", .{path});
                return error.ChosenFolderMissing;
            }
            resolved[resolved_count] = path;
            resolved_count += 1;
            continue;
        }
        const source_folder: []const u8 = dirname(relative) orelse "";
        const dry_twin: []const u8 = try std.fs.path.resolveAlloc(arena, &.{
            folder,
            source_folder,
            RunFile.dry_run_folder,
            basename(relative),
        });
        if (!fileExists(io, dry_twin)) {
            say(io, "geno_trainer: the dry run reads no chosen takes from {s} - no dry run's beside it yet", .{
                relative,
            });
            continue;
        }
        resolved[resolved_count] = dry_twin;
        resolved_count += 1;
    }
    return resolved[0..resolved_count];
}

/// Whether two skeletons have the same joints - their names, in the same order - and so give a pose of one layout.
fn sameJoints(skeleton: z.character_flow.Skeleton, other: z.character_flow.Skeleton) bool {
    if (skeleton.jointCount() != other.jointCount()) {
        return false;
    }
    for (skeleton.names, other.names) |name, other_name| {
        if (!eql(u8, name, other_name)) {
            return false;
        }
    }
    return true;
}

/// THE GET-UP DATABASE's FOLDER as the trainer opens it (`lab.GetUpDatabase.folder`): a path from the run's `folder`,
/// or a whole path as it is (`resolvedPathIn`). Memory: the path in `arena`.
fn databaseFolderOf(
    arena: Allocator,
    folder: []const u8,
    database: lab.GetUpDatabase,
) ![]const u8 {
    const named: []const u8 = database.folder;
    if (named.len == 0) {
        return named;
    }
    return try resolvedPathIn(arena, folder, named);
}

/// ONE TAKE OF THE GET-UP DATABASE's FILE, read whole (`lab.GetUpDatabase.Take`): `<name>.bvh` in `folder`, a path the
/// trainer opens as it is (`databaseFolderOf`). A missing file is said and refused. Memory: the text with `gpa`, the
/// caller's.
fn readDatabaseTake(
    gpa: Allocator,
    io: Io,
    folder: []const u8,
    take: lab.GetUpDatabase.Take,
) ![]u8 {
    const file_name: []const u8 = try allocPrint(gpa, "{s}.bvh", .{take.name});
    defer gpa.free(file_name);
    const path: []const u8 = try std.fs.path.join(gpa, &.{ folder, file_name });
    defer gpa.free(path);
    const most_bytes: usize = lab.GetUpDatabase.Take.most_bytes;
    const source: []u8 = try readWhole(gpa, io, path, most_bytes) orelse {
        say(io, "geno_trainer: the get-up database's take {s} is not there ({s})", .{ take.name, path });
        return error.DatabaseTakeMissing;
    };
    return source;
}

/// THE FRAMES OF A DATABASE TAKE THAT ARE LEARNED (`lab.GetUpDatabase.Take`): `count` from `first`, or every frame from
/// `first` on where the take names no count - checked against the `frame_count` its file holds, at least two frames.
const DatabaseCut = struct {
    first: usize,
    count: usize,

    /// The cut `take` names, in a file of `frame_count` frames; one the file does not hold is said and refused.
    fn ofTake(io: Io, take: lab.GetUpDatabase.Take, frame_count: usize) !DatabaseCut {
        const first: usize = take.first;
        const count: usize = if (take.count > 0) take.count else frame_count -| first;
        const holds_the_cut: bool = count >= 2 and first + count <= frame_count;
        if (!holds_the_cut) {
            say(io, "geno_trainer: the get-up database's take {s} holds {d} frames, not {d} from {d}", .{
                take.name,
                frame_count,
                count,
                first,
            });
            return error.DatabaseTakeCutOutside;
        }
        const cut: DatabaseCut = .{ .first = first, .count = count };
        return cut;
    }
};

/// WHAT THE FLOW's FALLS ARE MADE WITH (`FlowTakes.init`, `FallMaker`): Geno, to fall; the recipe's falls
/// (`lab.FallTakes`); and the get-up probe that names the actors' lying frames and reads their rises
/// (`lab.FlowReference.getup_probe`, `TakesGetUps`).
const FallSource = struct {
    body: *const GenoBody,
    falls: lab.FallTakes,
    probe: z.character_flow.GetUpProbe,

    /// The falls `flow` asks for, made with `body`.
    fn ofFlow(body: *const GenoBody, flow: lab.FlowReference) FallSource {
        const source: FallSource = .{ .body = body, .falls = flow.fall_takes, .probe = flow.getup_probe };
        return source;
    }
};

/// THE TAKES AS THE FLOW LEARNS THEM: the actors' - the minute's four (embedded, cut as the tracker's clips are,
/// `geno.minute_cuts`) and the get-up database's (`lab.GetUpDatabase`, read from its folder) - and the falls
/// simulated on Geno and carried into the actors' rises (`lab.FallTakes`, `FallMaker`). Each read
/// (`character_flow.readTake`) or made, prepared whole (`prepareTake`), its mirror image made and prepared
/// (`mirrorTake`), and its cut taken as a range: every take's range, then every take's mirror image's. So range `r` is
/// of take `r` modulo the takes' count (`takeOf`), a mirror image from the count on (`isMirrorImage`); the minute's
/// four come first, in the clips' order, and the falls last (`isFall`). Every take shares the first's skeleton and
/// frame time - the flow's pose has one layout and one clock. The falls are made from the actors' takes alone, under
/// the recipe's seed, so that every phase that prepares the takes - the flow's training, the flow kept beside the
/// tracker, its views written again - prepares the same. Memory: every slice and take with `gpa`, freed by `deinit`;
/// the ranges point into `prepared`, which stays where it was allocated however the struct moves.
const FlowTakes = struct {
    takes: []z.character_flow.Take,
    prepared: []z.character_flow.PreparedTake,
    ranges: []z.character_flow.TakeRange,
    /// How many of the takes are falls: the last ones.
    fall_count: usize,

    /// The minute's takes, first among the takes.
    const minute_count: usize = geno.minute_cuts.len;

    /// The frames of a take the flow learns from.
    const Cut = struct {
        first: usize,
        count: usize,
    };

    /// Where a row of the flow's table lies: its range, and the range's first row.
    const RowPlace = struct {
        range_index: usize,
        range_start: usize,
    };

    /// The actors' takes: the minute's and `database`'s, its folder a path the trainer can open as it is (the run's
    /// entry settles it, `databaseFolderOf`) - no falls yet (`addFalls`). A database take that is missing, whose
    /// skeleton or frame time is not the minute's, or whose cut it does not hold, is said and refused.
    fn init(gpa: Allocator, io: Io, database: lab.GetUpDatabase) !FlowTakes {
        const database_takes: []const lab.GetUpDatabase.Take = database.takes;
        const actor_count: usize = minute_count + database_takes.len;
        const take_count: usize = actor_count;
        const takes: []z.character_flow.Take = try gpa.alloc(z.character_flow.Take, take_count);
        errdefer gpa.free(takes);
        const cuts: []Cut = try gpa.alloc(Cut, take_count);
        defer gpa.free(cuts);
        var takes_read: usize = 0;
        errdefer for (takes[0..takes_read]) |*take| {
            take.deinit(gpa);
        };
        // The minute's, embedded, each holding its cut.
        for (0..minute_count) |index| {
            const minute_cut: geno.MinuteCut = geno.minute_cuts[index];
            const take: *z.character_flow.Take = &takes[index];
            const cut: *Cut = &cuts[index];
            take.* = try readMinuteTake(gpa, index);
            takes_read += 1;
            const holds_the_cut: bool = minute_cut.first + minute_cut.count <= take.frame_count;
            assertf(holds_the_cut, @src(), "{s}: frames {d} to {d} of {d}", .{
                minute_cut.path,
                minute_cut.first,
                minute_cut.first + minute_cut.count,
                take.frame_count,
            });
            cut.* = .{ .first = minute_cut.first, .count = minute_cut.count };
        }
        // The database's, from their files: each of the minute's skeleton and clock, holding its cut.
        const database_reads: []z.character_flow.Take = takes[minute_count..actor_count];
        const database_cuts: []Cut = cuts[minute_count..actor_count];
        var database_frames: usize = 0;
        for (database_takes, database_reads, database_cuts) |database_take, *take, *cut| {
            const source: []u8 = try readDatabaseTake(gpa, io, database.folder, database_take);
            defer gpa.free(source);
            take.* = try z.character_flow.readTake(gpa, source, .{});
            takes_read += 1;
            const reference: z.character_flow.Take = takes[0];
            if (!sameJoints(take.skeleton, reference.skeleton)) {
                say(io, "geno_trainer: the get-up database's take {s} has a skeleton other than the minute's", .{
                    database_take.name,
                });
                return error.DatabaseTakeSkeletonDiffers;
            }
            const clock_difference: f32 = @abs(take.frame_seconds - reference.frame_seconds);
            if (clock_difference > 1.0e-6) {
                say(io, "geno_trainer: the get-up database's take {s} has frames of {d:.4} s, the minute's {d:.4}", .{
                    database_take.name,
                    take.frame_seconds,
                    reference.frame_seconds,
                });
                return error.DatabaseTakeFrameTimeDiffers;
            }
            const take_cut: DatabaseCut = try .ofTake(io, database_take, take.frame_count);
            cut.* = .{ .first = take_cut.first, .count = take_cut.count };
            database_frames += take_cut.count;
        }
        // Each take prepared whole, so that its cut's edges are smoothed with the frames around them, and its mirror
        // image, the same frames of the mirrored take - `take_count` places after it.
        const prepared: []z.character_flow.PreparedTake = try gpa.alloc(z.character_flow.PreparedTake, 2 * take_count);
        errdefer gpa.free(prepared);
        var prepared_takes: usize = 0;
        errdefer for (0..prepared_takes) |take_index| {
            prepared[take_index].deinit(gpa);
            prepared[take_count + take_index].deinit(gpa);
        };
        for (takes, 0..) |take, take_index| {
            const pair: [2]z.character_flow.PreparedTake = try preparedWithMirrorImage(gpa, take);
            prepared[take_index] = pair[0];
            prepared[take_count + take_index] = pair[1];
            prepared_takes += 1;
        }
        if (database_takes.len > 0) {
            const frame_seconds: f32 = takes[0].frame_seconds;
            say(io, "geno_trainer: the get-up database - {d} takes, {d} frames ({d:.1} min), beside the minute's " ++
                "four, each with its mirror image ({s})", .{
                database_takes.len,
                database_frames,
                _f64(database_frames) * frame_seconds / 60.0,
                database.folder,
            });
        }
        const ranges: []z.character_flow.TakeRange = try gpa.alloc(z.character_flow.TakeRange, 2 * take_count);
        for (ranges, prepared, 0..) |*range, *prepared_take, range_index| {
            const cut: Cut = cuts[range_index % take_count];
            range.* = .{ .prepared = prepared_take, .first = cut.first, .count = cut.count };
        }
        const flow_takes: FlowTakes = .{
            .takes = takes,
            .prepared = prepared,
            .ranges = ranges,
            .fall_count = 0,
        };
        return flow_takes;
    }

    /// A TAKE PREPARED WHOLE AND ITS MIRROR IMAGE (`character_flow.prepareTake`, `mirrorTake`): the take's, then its
    /// mirror image's. Memory: both with `gpa`, the caller's; the mirrored take freed before the return.
    fn preparedWithMirrorImage(gpa: Allocator, take: z.character_flow.Take) ![2]z.character_flow.PreparedTake {
        const preparation: z.character_flow.Preparation = .{};
        var prepared: z.character_flow.PreparedTake = try z.character_flow.prepareTake(gpa, take, preparation);
        errdefer prepared.deinit(gpa);
        var mirrored: z.character_flow.Take = try z.character_flow.mirrorTake(gpa, take);
        defer mirrored.deinit(gpa);
        const prepared_image: z.character_flow.PreparedTake =
            try z.character_flow.prepareTake(gpa, mirrored, preparation);
        return .{ prepared, prepared_image };
    }

    /// THE FALLS ADDED (`lab.FallTakes`, made from these takes by `FallMaker`): `falls`, takes made with `gpa`, each
    /// learned over its cut in `fall_cuts` - prepared whole with their mirror images, and laid after the actors': range
    /// `r` still of take `r` modulo the takes' count, a mirror image from the count on, the falls the last takes
    /// (`isFall`). The arrays made again with room for them, the actors' takes and prepared takes moved into them, not
    /// copied; the falls taken over on success, the caller's still on an error, when the takes are as they were.
    /// Scratch with `gpa`, freed before the return.
    fn addFalls(
        self: *FlowTakes,
        gpa: Allocator,
        falls: []const z.character_flow.Take,
        fall_cuts: []const Cut,
    ) !void {
        assertf(self.fall_count == 0 and falls.len == fall_cuts.len, @src(), "{d} falls, {d} cuts, {d} before", .{
            falls.len,
            fall_cuts.len,
            self.fall_count,
        });
        const actor_count: usize = self.takes.len;
        const fall_count: usize = falls.len;
        const take_count: usize = actor_count + fall_count;
        // The falls prepared, each with its mirror image.
        const fall_prepared: [][2]z.character_flow.PreparedTake =
            try gpa.alloc([2]z.character_flow.PreparedTake, fall_count);
        defer gpa.free(fall_prepared);
        var prepared_falls: usize = 0;
        errdefer for (fall_prepared[0..prepared_falls]) |*pair| {
            pair[0].deinit(gpa);
            pair[1].deinit(gpa);
        };
        for (falls, fall_prepared) |fall, *pair| {
            pair.* = try preparedWithMirrorImage(gpa, fall);
            prepared_falls += 1;
        }
        // The arrays made again; from here on nothing fails.
        const takes: []z.character_flow.Take = try gpa.alloc(z.character_flow.Take, take_count);
        errdefer gpa.free(takes);
        const prepared: []z.character_flow.PreparedTake = try gpa.alloc(z.character_flow.PreparedTake, 2 * take_count);
        errdefer gpa.free(prepared);
        const ranges: []z.character_flow.TakeRange = try gpa.alloc(z.character_flow.TakeRange, 2 * take_count);
        @memcpy(takes[0..actor_count], self.takes);
        @memcpy(takes[actor_count..], falls);
        @memcpy(prepared[0..actor_count], self.prepared[0..actor_count]);
        @memcpy(prepared[take_count..][0..actor_count], self.prepared[actor_count..]);
        for (fall_prepared, actor_count..) |pair, take_index| {
            prepared[take_index] = pair[0];
            prepared[take_count + take_index] = pair[1];
        }
        for (ranges, prepared, 0..) |*range, *prepared_take, range_index| {
            const take_index: usize = range_index % take_count;
            const is_fall: bool = take_index >= actor_count;
            const actor_range: z.character_flow.TakeRange = self.ranges[take_index % actor_count];
            const cut: Cut = if (is_fall)
                fall_cuts[take_index - actor_count]
            else
                .{ .first = actor_range.first, .count = actor_range.count };
            range.* = .{ .prepared = prepared_take, .first = cut.first, .count = cut.count };
        }
        gpa.free(self.ranges);
        gpa.free(self.prepared);
        gpa.free(self.takes);
        self.* = .{ .takes = takes, .prepared = prepared, .ranges = ranges, .fall_count = fall_count };
    }

    /// The take range `range_index` is of.
    fn takeOf(self: *const FlowTakes, range_index: usize) usize {
        return range_index % self.takes.len;
    }

    /// Whether range `range_index` is a mirror image's.
    fn isMirrorImage(self: *const FlowTakes, range_index: usize) bool {
        return range_index >= self.takes.len;
    }

    /// Whether range `range_index` is a fall's (`lab.FallTakes`), or its mirror image's, rather than an actor's.
    fn isFall(self: *const FlowTakes, range_index: usize) bool {
        const actor_count: usize = self.takes.len - self.fall_count;
        return self.takeOf(range_index) >= actor_count;
    }

    /// Whether range `range_index` is a dance's (`lab.BodyStates`), or its mirror image's: an actor's take whose name
    /// says so - the minute's by its capture's path, `database`'s by its name; a fall's never.
    fn isDance(
        self: *const FlowTakes,
        range_index: usize,
        database: lab.GetUpDatabase,
    ) bool {
        if (self.isFall(range_index)) {
            return false;
        }
        const take: usize = self.takeOf(range_index);
        const is_minute_take: bool = take < minute_count;
        const name: []const u8 = if (is_minute_take)
            geno.minute_cuts[take].path
        else
            database.takes[take - minute_count].name;
        return indexOf(u8, name, "dance") != null;
    }

    /// Where row `row` of the flow's table lies: the ranges' frames one after another (`FlowExamples`).
    fn rowPlace(self: *const FlowTakes, row: usize) RowPlace {
        var place: RowPlace = .{ .range_index = 0, .range_start = 0 };
        while (row >= place.range_start + self.ranges[place.range_index].count) {
            place.range_start += self.ranges[place.range_index].count;
            place.range_index += 1;
        }
        return place;
    }

    /// THE ACTORS' STANDING HEAD: the head's height standing (`character_flow.standingHeadHeight`), read from the
    /// frames of the actors' ranges among `heights` - every row's (`rangesHeadHeights`) - the falls' left out: what
    /// a head up is measured against is the actors' standing, whatever the falls add of lying and rising. Scratch
    /// from `gpa`, freed before the return.
    fn standingHead(self: *const FlowTakes, gpa: Allocator, heights: []const f32) !f32 {
        const actor_heights: []f32 = try gpa.alloc(f32, heights.len);
        defer gpa.free(actor_heights);
        var actor_rows: usize = 0;
        var range_start: usize = 0;
        for (self.ranges, 0..) |range, range_index| {
            const range_end: usize = range_start + range.count;
            if (!self.isFall(range_index)) {
                const range_heights: []const f32 = heights[range_start..range_end];
                @memcpy(actor_heights[actor_rows..][0..range.count], range_heights);
                actor_rows += range.count;
            }
            range_start = range_end;
        }
        return z.character_flow.standingHeadHeight(gpa, actor_heights[0..actor_rows]);
    }

    fn deinit(self: *FlowTakes, gpa: Allocator) void {
        gpa.free(self.ranges);
        for (self.prepared) |*prepared| {
            prepared.deinit(gpa);
        }
        gpa.free(self.prepared);
        for (self.takes) |*take| {
            take.deinit(gpa);
        }
        gpa.free(self.takes);
        self.* = undefined;
    }
};

/// THE GET-UP DATABASE TRACKED (`lab.GetUpDatabase.tracked`): each take's cut copied onto Geno from his bind pose as
/// the minute's clips were baked (`geno.copyClip` - the rotations exact, the fingers the copy does not read), rested
/// on the floor (`geno.restClipOnFloor`) at the baked get-ups' clearance, and labelled by its take's name; with
/// `mirrored`, its mirror image after it (`geno.copyMirroredClip`), labelled as a mirror image is
/// (`lab.ClipVariants.mirroredLabel`). Every take is read from the database's folder, a path the trainer opens as it is
/// (`databaseFolderOf`), and must be
/// of the minute's frame time - the tracker's clips share one clock. Memory: the clips and their labels with `gpa`
/// (`FlowClips`, the caller's); each take's text and parse freed once copied.
fn makeDatabaseClips(
    gpa: Allocator,
    io: Io,
    body: *const GenoBody,
    database: lab.GetUpDatabase,
    mirrored: bool,
) !FlowClips {
    const sides: usize = if (mirrored) 2 else 1;
    const clip_count: usize = sides * database.takes.len;
    var made: FlowClips = try .init(gpa, clip_count);
    var made_count: usize = 0;
    errdefer made.deinitMade(gpa, made_count);
    const model: *const rbt.Model = &body.imported.model;
    var bind: geno.Posed = try geno.readPose(gpa, geno.bind_bvh);
    defer bind.deinit(gpa);
    var floor_probe: rbt.Data = try .init(gpa, model);
    defer floor_probe.deinit();
    const floor_clearance: f32 = 0.001;
    const minute_frame_seconds: f32 = body.clipsOf(false)[0].frame_time;
    var frames_made: usize = 0;
    for (database.takes) |take| {
        const source: []u8 = try readDatabaseTake(gpa, io, database.folder, take);
        defer gpa.free(source);
        var capture: codecs.bvh.Data = try codecs.bvh.parse(gpa, source, null);
        defer capture.deinit();
        const clock_difference: f32 = @abs(capture.frame_time - minute_frame_seconds);
        if (clock_difference > 1.0e-6) {
            say(io, "geno_trainer: the get-up database's take {s} has frames of {d:.4} s, the minute's {d:.4}", .{
                take.name,
                capture.frame_time,
                minute_frame_seconds,
            });
            return error.DatabaseTakeFrameTimeDiffers;
        }
        const cut: DatabaseCut = try .ofTake(io, take, capture.frame_count);
        const channels: usize = capture.channel_count;
        var cut_capture: codecs.bvh.Data = capture;
        cut_capture.frame_count = cut.count;
        cut_capture.motion = capture.motion[cut.first * channels ..][0 .. cut.count * channels];
        for (0..sides) |side| {
            const is_mirror_image: bool = side == 1;
            var clip: dance.Clip = if (is_mirror_image)
                try geno.copyMirroredClip(gpa, &body.imported, bind, cut_capture)
            else
                try geno.copyClip(gpa, &body.imported, bind, cut_capture);
            errdefer clip.deinit();
            _ = geno.restClipOnFloor(model, &floor_probe, &clip, floor_clearance);
            const label: []const u8 = if (is_mirror_image)
                try lab.ClipVariants.mirroredLabel(gpa, take.name)
            else
                try gpa.dupe(u8, take.name);
            made.clips[made_count] = clip;
            made.labels[made_count] = label;
            made_count += 1;
            frames_made += clip.frame_count;
        }
    }
    say(io, "geno_trainer: the get-up database tracked - {d} clips of {d} takes{s}, {d} frames ({d:.1} min), " ++
        "trained beside the motion's clips ({s})", .{
        clip_count,
        database.takes.len,
        if (mirrored) " and their mirror images" else "",
        frames_made,
        _f64(frames_made) * minute_frame_seconds / 60.0,
        database.folder,
    });
    return made;
}

/// THE KEPT RISES' FOLDER AS THE TRAINER OPENS IT (`lab.KeptRises.folder`): a path from the run's `folder`. A DRY RUN
/// reads its twin in that run's own dry run, as the chosen takes' folders are (`chosenFoldersOf`), and reads none -
/// null, said - where there is no twin yet. A night's run refuses a folder that is not there
/// (`error.KeptRisesFolderMissing`, said). Memory: the path in `arena`.
fn keptRisesFolderOf(
    arena: Allocator,
    io: Io,
    folder: []const u8,
    relative: []const u8,
    is_dry_run: bool,
) !?[]const u8 {
    if (!is_dry_run) {
        const path: []const u8 = try resolvedPathIn(arena, folder, relative);
        if (!fileExists(io, path)) {
            say(io, "geno_trainer: refused: task.kept_rises.folder: {s} is not there", .{path});
            return error.KeptRisesFolderMissing;
        }
        return path;
    }
    const source_folder: []const u8 = dirname(relative) orelse "";
    const dry_twin: []const u8 = try std.fs.path.resolveAlloc(arena, &.{
        folder,
        source_folder,
        RunFile.dry_run_folder,
        basename(relative),
    });
    if (!fileExists(io, dry_twin)) {
        say(io, "geno_trainer: the dry run reads no kept rises from {s} - no dry run's beside it yet", .{relative});
        return null;
    }
    return dry_twin;
}

/// THE KEPT RISES MADE WAYS (`lab.KeptRises`): the bodies' own rises an earlier run kept among its chosen get-ups,
/// each `chosen_rise_<index>.bvh` in `kept_rises.folder` (`lab.RunFile.chosenOfName`) - the newest `kept_rises.most`
/// of them, by index, the tracker then at its latest - copied onto Geno as a database take is (`geno.copyClip`, the
/// takes' skeleton both), rested on the floor at the same clearance, and labelled "kept rise <index>"; with
/// `mirrored`, its mirror image after it (`geno.copyMirroredClip`). The tracker's clips share one clock, the minute's:
/// a rise written at another - a body's own, recorded a pose a decision, a thirtieth of a second against the minute's
/// sixtieth - is read at the minute's first, as a flow reads it (`character_flow.resampleTake`: every frame between two
/// recorded poses blended from them). Memory: the clips and their labels with `gpa` (`FlowClips`, the caller's); each
/// rise's text, parse and resampled take freed once copied.
fn makeKeptRiseClips(
    gpa: Allocator,
    io: Io,
    body: *const GenoBody,
    kept_rises: lab.KeptRises,
    mirrored: bool,
) !FlowClips {
    // The rises in the folder, the newest first.
    const entries: []native_os.FolderEntry = try native_os.listFolder(gpa, io, kept_rises.folder);
    defer native_os.freeFolderEntries(gpa, entries);
    var indices: ArrayList(u32) = .empty;
    defer indices.deinit(gpa);
    for (entries) |entry| {
        if (entry.kind != .file) {
            continue;
        }
        const chosen: lab.RunFile.ChosenFile = lab.RunFile.chosenOfName(entry.name) orelse continue;
        if (!chosen.is_rise) {
            continue;
        }
        try indices.append(gpa, chosen.index);
    }
    sortSlice(u32, indices.items, {}, std.sort.desc(u32));
    const rise_count: usize = @min(indices.items.len, kept_rises.most);
    const sides: usize = if (mirrored) 2 else 1;
    const clip_count: usize = sides * rise_count;
    var made: FlowClips = try .init(gpa, clip_count);
    var made_count: usize = 0;
    errdefer made.deinitMade(gpa, made_count);
    const model: *const rbt.Model = &body.imported.model;
    var bind: geno.Posed = try geno.readPose(gpa, geno.bind_bvh);
    defer bind.deinit(gpa);
    var floor_probe: rbt.Data = try .init(gpa, model);
    defer floor_probe.deinit();
    const floor_clearance: f32 = 0.001;
    const minute_frame_seconds: f32 = body.clipsOf(false)[0].frame_time;
    var frames_made: usize = 0;
    var resampled_count: usize = 0;
    for (indices.items[0..rise_count]) |index| {
        var name_buffer: lab.RunFile.NameBuffer = undefined;
        const rise_name: []const u8 = lab.RunFile.chosenRiseName(index, &name_buffer);
        const path: []const u8 = try std.fs.path.join(gpa, &.{ kept_rises.folder, rise_name });
        defer gpa.free(path);
        const most_bytes: usize = lab.GetUpDatabase.Take.most_bytes;
        const source: []u8 = try readWhole(gpa, io, path, most_bytes) orelse {
            say(io, "geno_trainer: the kept rise {s} could not be read", .{path});
            return error.KeptRiseMissing;
        };
        defer gpa.free(source);
        var capture: codecs.bvh.Data = try codecs.bvh.parse(gpa, source, null);
        defer capture.deinit();
        // A rise at another clock - a body's, a pose a decision - read at the minute's frames, as a flow reads it.
        const clock_difference: f32 = @abs(capture.frame_time - minute_frame_seconds);
        if (clock_difference > 1.0e-6) {
            var take: z.character_flow.Take = try z.character_flow.readTake(gpa, source, .{});
            defer take.deinit(gpa);
            var resampled: z.character_flow.Take =
                try z.character_flow.resampleTake(gpa, take, minute_frame_seconds);
            defer resampled.deinit(gpa);
            const resampled_capture: codecs.bvh.Data = try z.character_flow.captureOfTake(gpa, resampled);
            capture.deinit();
            capture = resampled_capture;
            resampled_count += 1;
        }
        for (0..sides) |side| {
            const is_mirror_image: bool = side == 1;
            var clip: dance.Clip = if (is_mirror_image)
                try geno.copyMirroredClip(gpa, &body.imported, bind, capture)
            else
                try geno.copyClip(gpa, &body.imported, bind, capture);
            errdefer clip.deinit();
            _ = geno.restClipOnFloor(model, &floor_probe, &clip, floor_clearance);
            const own_label: []const u8 = try allocPrint(gpa, "kept rise {d:0>5}", .{index});
            const label: []const u8 = if (is_mirror_image) mirrored: {
                defer gpa.free(own_label);
                break :mirrored try lab.ClipVariants.mirroredLabel(gpa, own_label);
            } else own_label;
            made.clips[made_count] = clip;
            made.labels[made_count] = label;
            made_count += 1;
            frames_made += clip.frame_count;
        }
    }
    say(io, "geno_trainer: the kept rises made ways - {d} clips of {d} rises{s}, {d} of them read at the " ++
        "minute's clock from another, {d} frames ({d:.1} min), the rule's beside the motion capture ({s})", .{
        clip_count,
        rise_count,
        if (mirrored) " and their mirror images" else "",
        resampled_count,
        frames_made,
        _f64(frames_made) * minute_frame_seconds / 60.0,
        kept_rises.folder,
    });
    return made;
}

/// EVERY ROLLOUT FREE (`character_flow.FlowGoal.none`): the goals of `rollout_count` rollouts where none is asked to
/// rise or to hold a state - the curve's rollouts, which roam the takes as the flow does unasked. Memory: with `gpa`,
/// the caller's.
fn freeRolloutGoals(gpa: Allocator, rollout_count: u32) ![]f32 {
    const goal_floats: usize = @as(usize, rollout_count) * z.character_flow.FlowGoal.width;
    const goals: []f32 = try gpa.alloc(f32, goal_floats);
    @memset(goals, 0);
    return goals;
}

/// THE TAKES' STATES IN THEIR GOALS (`takesFlowGoals`, `lab.BodyStates`): each frame of the flow's table - the
/// takes' ranges, then the chosen takes', their heads at `heights`, each range `range_counts` long - given the state
/// its body is in (`character_flow.writeBodyStates`: a dance take's every frame dance, `FlowTakes.isDance`; the chosen
/// takes' never) and no rise goal, into `out_goals` ([frame][goal]); the counts said. Scratch with `gpa`, freed before
/// the return.
fn writeTakesStates(
    gpa: Allocator,
    io: Io,
    takes: *const FlowTakes,
    database: lab.GetUpDatabase,
    flow: lab.FlowReference,
    heights: []const f32,
    range_counts: []const usize,
    standing_head: f32,
    frame_seconds: f32,
    out_goals: []f32,
) !void {
    const range_is_dance: []bool = try gpa.alloc(bool, range_counts.len);
    defer gpa.free(range_is_dance);
    @memset(range_is_dance, false);
    for (range_is_dance[0..takes.ranges.len], 0..) |*is_dance, range_index| {
        is_dance.* = takes.isDance(range_index, database);
    }
    const states: []z.character_flow.BodyState = try gpa.alloc(z.character_flow.BodyState, heights.len);
    defer gpa.free(states);
    const counts: z.character_flow.BodyStateCounts = z.character_flow.writeBodyStates(
        heights,
        range_counts,
        range_is_dance,
        standing_head,
        flow.getup_probe,
        flow.rise_goal.hold_seconds,
        flow.body_states.lead_seconds,
        frame_seconds,
        states,
    );
    const row_width: usize = z.character_flow.FlowGoal.width;
    for (states, 0..) |state, row| {
        out_goals[row * row_width ..][0..row_width].* = z.character_flow.FlowGoal.ofState(state);
    }
    const by_state: [z.character_flow.BodyState.count]usize = counts.frames;
    say(io, "geno_trainer: the takes' states - {d} frames normal, {d} on the ground, {d} dancing, each the state " ++
        "its head next settles in from {d:.1} s on; no rise goal written, the goal dropped from a share {d:.2} of " ++
        "each batch's rows", .{
        by_state[@backingInt(z.character_flow.BodyState.normal)],
        by_state[@backingInt(z.character_flow.BodyState.ground)],
        by_state[@backingInt(z.character_flow.BodyState.dance)],
        flow.body_states.lead_seconds,
        flow.network.goal_drop_share,
    });
}

/// THE TAKES' GOALS (`character_flow.FlowGoal`): every frame of the flow's table - `frame_count` of them, the takes'
/// ranges one after another, then the chosen takes' (`chosen_ranges`, `ChosenSet`) - given its goal from where its
/// head goes next in its own range: the heads by forward kinematics (`rangesHeadHeights`), the standing head the
/// actors' own (`FlowTakes.standingHead`), a head up as the get-up probe reads it (`lab.FlowReference.getup_probe`).
/// Where the recipe asks states (`lab.BodyStates`), each frame's state (`character_flow.writeBodyStates`: a dance
/// take's every frame dance, `FlowTakes.isDance`) and no rise goal; else the rise goal's countdown, capped and held as
/// the recipe says (`rise_goal`) - `character_flow.writeRiseGoals` - and no state. The counts said. A skeleton with no
/// Head gives every frame none: the free flow. Memory: the goals with `gpa`, the caller's; the heights freed before the
/// return.
fn takesFlowGoals(
    gpa: Allocator,
    io: Io,
    takes: *const FlowTakes,
    chosen_ranges: []const z.character_flow.TakeRange,
    database: lab.GetUpDatabase,
    flow: lab.FlowReference,
    frame_seconds: f32,
    frame_count: usize,
) ![]f32 {
    const goal_width: usize = KinematicFlow.goal_width;
    const goals: []f32 = try gpa.alloc(f32, frame_count * goal_width);
    errdefer gpa.free(goals);
    const skeleton: z.character_flow.Skeleton = takes.prepared[0].skeleton;
    const head: usize = skeleton.jointNamed("Head") orelse {
        @memset(goals, 0);
        say(io, "geno_trainer: the takes' rise goals not read - their skeleton has no Head; every frame free", .{});
        return goals;
    };
    const heights: []f32 = try gpa.alloc(f32, frame_count);
    defer gpa.free(heights);
    var takes_rows: usize = 0;
    for (takes.ranges) |range| {
        takes_rows += range.count;
    }
    try z.character_flow.rangesHeadHeights(gpa, takes.ranges, head, heights[0..takes_rows]);
    try z.character_flow.rangesHeadHeights(gpa, chosen_ranges, head, heights[takes_rows..]);
    const standing_head: f32 = try takes.standingHead(gpa, heights[0..takes_rows]);
    const range_count: usize = takes.ranges.len + chosen_ranges.len;
    const range_counts: []usize = try gpa.alloc(usize, range_count);
    defer gpa.free(range_counts);
    for (takes.ranges, range_counts[0..takes.ranges.len]) |range, *count| {
        count.* = range.count;
    }
    for (chosen_ranges, range_counts[takes.ranges.len..]) |range, *count| {
        count.* = range.count;
    }
    const rise_goal: z.character_flow.RiseGoal = flow.rise_goal;
    const probe: z.character_flow.GetUpProbe = flow.getup_probe;
    if (flow.body_states.on) {
        try writeTakesStates(
            gpa,
            io,
            takes,
            database,
            flow,
            heights,
            range_counts,
            standing_head,
            frame_seconds,
            goals,
        );
        return goals;
    }
    const counts: z.character_flow.RiseGoalCounts =
        z.character_flow.writeRiseGoals(heights, range_counts, standing_head, probe, rise_goal, frame_seconds, goals);
    say(io, "geno_trainer: the takes' rise goals - {d} frames counting down to a rise within {d:.0} s, {d} up and " ++
        "staying up {d:.1} s, {d} with none; the goal dropped from a share {d:.2} of each batch's rows", .{
        counts.rising,
        rise_goal.cap_seconds,
        counts.up,
        rise_goal.hold_seconds,
        counts.none,
        flow.network.goal_drop_share,
    });
    return goals;
}

/// THE PHASE's ROLLOUTS AS ASKED (`sampleFlowRollouts`, `lab.BodyStates`): free where the states are off; where they
/// are on, each rollout's state at its start (`BodyStates.stateOfRollout`) - the ground, then normal again, for every
/// fourth (`BodyStates.switchFrames`). Memory: the goals and the changes with `gpa` (`deinit`).
const AskedRollouts = struct {
    starts: []f32,
    changes: []z.character_flow_kit.RolloutGoals.StateChange,

    fn init(gpa: Allocator, flow: lab.FlowReference, rollout_frames: u32) !AskedRollouts {
        const row_width: usize = z.character_flow.FlowGoal.width;
        const starts: []f32 = try gpa.alloc(f32, @as(usize, flow.rollouts) * row_width);
        errdefer gpa.free(starts);
        @memset(starts, 0);
        var switching: usize = 0;
        for (0..flow.rollouts) |rollout| {
            switching += @intFromBool(lab.BodyStates.switchesState(rollout));
        }
        const is_asked: bool = flow.body_states.on;
        const change_count: usize = if (is_asked) 2 * switching else 0;
        const changes: []z.character_flow_kit.RolloutGoals.StateChange =
            try gpa.alloc(z.character_flow_kit.RolloutGoals.StateChange, change_count);
        if (!is_asked) {
            return .{ .starts = starts, .changes = changes };
        }
        const switch_frames: [2]u32 = lab.BodyStates.switchFrames(rollout_frames);
        var made: usize = 0;
        for (0..flow.rollouts) |rollout| {
            // A free rollout keeps its row of zeros, and never switches.
            const state: ?z.character_flow.BodyState = lab.BodyStates.stateOfRollout(rollout);
            starts[rollout * row_width ..][0..row_width].* = z.character_flow.FlowGoal.ofState(state orelse continue);
            if (!lab.BodyStates.switchesState(rollout)) {
                continue;
            }
            const rollout_index: u32 = @intCast(rollout);
            changes[made] = .{ .rollout = rollout_index, .frame = switch_frames[0], .state = .ground };
            changes[made + 1] = .{ .rollout = rollout_index, .frame = switch_frames[1], .state = .normal };
            made += 2;
        }
        return .{ .starts = starts, .changes = changes };
    }

    fn deinit(asked: *AskedRollouts, gpa: Allocator) void {
        gpa.free(asked.changes);
        gpa.free(asked.starts);
    }

    fn goals(asked: AskedRollouts) z.character_flow_kit.RolloutGoals {
        return .{ .starts = asked.starts, .state_changes = asked.changes };
    }
};

/// One stretch's line of `writeAskedStates`.
fn appendAskedState(
    gpa: Allocator,
    lines: *ArrayList(u8),
    rollout: usize,
    first_frame: u32,
    end_frame: u32,
    state: ?z.character_flow.BodyState,
) !void {
    const state_name: []const u8 = if (state) |asked| @tagName(asked) else "free";
    const line: []u8 = try allocPrint(gpa, "{d},{d},{d},{s}\n", .{ rollout, first_frame, end_frame, state_name });
    defer gpa.free(line);
    try lines.appendSlice(gpa, line);
}

/// THE STATES THE PHASE's ROLLOUTS WERE ASKED (`lab.RunFile.flow_states`, `AskedRollouts`): a line a stretch - the
/// rollout, its first frame and the frame it ended before, the state ("free" where none) - for the judge to read each
/// stretch against. Scratch with `gpa`, freed before the return.
fn writeAskedStates(
    gpa: Allocator,
    io: Io,
    folder: []const u8,
    flow: lab.FlowReference,
    rollout_frames: u32,
) !void {
    var lines: ArrayList(u8) = .empty;
    defer lines.deinit(gpa);
    try lines.appendSlice(gpa, "rollout,first_frame,end_frame,state\n");
    const switch_frames: [2]u32 = lab.BodyStates.switchFrames(rollout_frames);
    for (0..flow.rollouts) |rollout| {
        if (lab.BodyStates.switchesState(rollout)) {
            try appendAskedState(gpa, &lines, rollout, 0, switch_frames[0], .normal);
            try appendAskedState(gpa, &lines, rollout, switch_frames[0], switch_frames[1], .ground);
            try appendAskedState(gpa, &lines, rollout, switch_frames[1], rollout_frames, .normal);
        } else {
            const state: ?z.character_flow.BodyState = lab.BodyStates.stateOfRollout(rollout);
            try appendAskedState(gpa, &lines, rollout, 0, rollout_frames, state);
        }
    }
    const path: []const u8 = try runFilePath(gpa, folder, .flow_states);
    defer gpa.free(path);
    try writeWhole(gpa, io, path, lines.items);
}

/// The flow's rollouts read back from `folder` - every one of the `count` the phase writes (`flow_rollout_NN.zclip`)
/// - or null when any is missing: a run resumed after its phase tracks the rollouts it made, never new ones.
/// Memory: the clips with `gpa` (`FlowClips`).
fn readFlowClips(
    gpa: Allocator,
    io: Io,
    folder: []const u8,
    count: usize,
) !?FlowClips {
    var flow_clips: FlowClips = try .init(gpa, count);
    var made: usize = 0;
    errdefer flow_clips.deinitMade(gpa, made);
    for (0..count) |index| {
        var name_buffer: lab.RunFile.NameBuffer = undefined;
        const name: []const u8 = lab.RunFile.flowRolloutName(index, ".zclip", &name_buffer);
        const path: []const u8 = try pathIn(gpa, folder, name);
        defer gpa.free(path);
        const bytes: []u8 = try readWhole(gpa, io, path, lab.RunFile.most_bytes) orelse {
            flow_clips.deinitMade(gpa, made);
            return null;
        };
        defer gpa.free(bytes);
        flow_clips.clips[index] = try .fromBytes(gpa, bytes);
        errdefer flow_clips.clips[index].deinit();
        flow_clips.labels[index] = try FlowClips.labelOf(gpa, index);
        made += 1;
    }
    return flow_clips;
}

// ---- The flow's logs and measures ----

/// A FLOW's LOG as it is written - a network's (`lab.FlowLog`) or the quality curve's (`lab.FlowCurveLog`): its lines
/// so far, the header first, and the file they are rewritten to with each new one. Memory: the lines and the path
/// with the `gpa` given to `init`, freed by `deinit`.
const FlowLogFile = struct {
    lines: ArrayList(u8),
    path: []const u8,

    /// A log begun with `header` - or, when `keeps_written`, with what the file already holds (a start resumed after
    /// one ended mid-training: the lines of the starts before kept, the new ones after them), the header where the
    /// file holds nothing yet.
    fn init(
        gpa: Allocator,
        io: Io,
        folder: []const u8,
        file: lab.RunFile,
        header: []const u8,
        keeps_written: bool,
    ) !FlowLogFile {
        const path: []const u8 = try runFilePath(gpa, folder, file);
        errdefer gpa.free(path);
        var lines: ArrayList(u8) = .empty;
        errdefer lines.deinit(gpa);
        const written: ?[]u8 = if (keeps_written) try readWhole(gpa, io, path, lab.RunFile.most_bytes) else null;
        if (written) |bytes| {
            defer gpa.free(bytes);
            try lines.appendSlice(gpa, bytes);
        } else {
            try lines.appendSlice(gpa, header);
        }
        const log_file: FlowLogFile = .{ .lines = lines, .path = path };
        return log_file;
    }

    fn deinit(log_file: *FlowLogFile, gpa: Allocator) void {
        gpa.free(log_file.path);
        log_file.lines.deinit(gpa);
        log_file.* = undefined;
    }

    /// One more line - the update, the phase's minutes so far, the loss, the rate - and the file rewritten.
    fn addLine(
        log_file: *FlowLogFile,
        gpa: Allocator,
        io: Io,
        update: u32,
        elapsed_ms: f64,
        loss: f32,
        rate: f32,
    ) !void {
        const minutes: f64 = elapsed_ms / 60000.0;
        const line: []u8 = try allocPrint(gpa, "{d},{d:.2},{d:.5},{e:.3}\n", .{ update, minutes, loss, rate });
        defer gpa.free(line);
        try log_file.appendLine(gpa, io, line);
    }

    /// One more line, `line` as written, and the file rewritten.
    fn appendLine(
        log_file: *FlowLogFile,
        gpa: Allocator,
        io: Io,
        line: []const u8,
    ) !void {
        try log_file.lines.appendSlice(gpa, line);
        try writeWhole(gpa, io, log_file.path, log_file.lines.items);
    }
};

/// WHAT A NETWORK OF THE FLOW's PHASE TRAINS ON (`FlowBatches`): windows of a frame and `chunk_frames` frames after
/// it - 1 for the pose autoencoder's pairs, a chunk for the frame flow and for both of the chunk code's networks -
/// `windows` of them a batch, drawn under `seed`.
const FlowBatchShape = struct {
    chunk_frames: u32,
    windows: u32,
    seed: u64,
};

/// THE TABLE THE PHASE's NETWORKS TRAIN ON: the takes' examples (`character_flow.FlowExamples`) - the actors' takes
/// and the falls, then any chosen takes (`ChosenSet`) - and, with chosen takes, the pool their rows make: the table's
/// rows from `pool_first_row` on, drawn at `pool_share` of every batch (`ExampleWindows.poolLastRows`), its draws the
/// `paired` windows alone where a refit is paired (`ExampleWindows.pairPool`, `ChosenPairs`). A share of 0: no pool,
/// every window drawn alike. With a funnel (`lab.FlowReference.funnel`), its draws over the same table push a share of
/// every batch's windows (`Funnel.pushWindows`) - never a paired one; none, no window pushed.
const TrainingTable = struct {
    examples: z.character_flow.FlowExamples,
    pool_first_row: u32 = 0,
    pool_share: f32 = 0,
    paired: []const z.character_flow_kit.PairedWindow = &.{},
    funnel: ?*const z.character_flow_kit.Funnel = null,
};

/// A NETWORK's BATCHES AS THE PHASE DRAWS THEM: each update's windows of frames at random speeds - pairs for the
/// autoencoder, a first frame and a chunk for the flow (`z.character_flow_kit.ExampleWindows`, the recipe's
/// `timescale_spread`) - drawn on the host under the network's own seed into a batch's room, the table's pool at its
/// share (`TrainingTable`), and the network's update taken on them: the autoencoder's, or the flow's, its frames at
/// their speeds encoded by the autoencoder (`KinematicFlow.trainStepTimescaled`). The flow's timing
/// (`timeFlowUpdate`) takes its updates as its training does. Memory: the windows and their tables with the `gpa`
/// given to `init`, freed by `deinit`; the table's examples must outlive it.
const FlowBatches = struct {
    generator: Random.DefaultPrng,
    example_windows: z.character_flow_kit.ExampleWindows,
    windows: []TimescaledWindow,
    funnel: ?*const z.character_flow_kit.Funnel,

    /// Batches of the windows `shape` says, from `table` - its pool at its share, where it has one.
    fn init(
        gpa: Allocator,
        table: TrainingTable,
        shape: FlowBatchShape,
    ) !FlowBatches {
        const previous_rows: []const u32 = table.examples.previous_rows;
        const next_rows: []const u32 = table.examples.next_rows;
        var example_windows: z.character_flow_kit.ExampleWindows =
            try .init(gpa, previous_rows, next_rows, shape.chunk_frames);
        errdefer example_windows.deinit(gpa);
        if (table.pool_share > 0) {
            example_windows.poolLastRows(table.pool_first_row, table.pool_share);
        }
        if (table.paired.len > 0) {
            example_windows.pairPool(table.paired);
        }
        const windows: []TimescaledWindow = try gpa.alloc(TimescaledWindow, shape.windows);
        const generator: Random.DefaultPrng = .init(shape.seed);
        const batches: FlowBatches = .{
            .generator = generator,
            .example_windows = example_windows,
            .windows = windows,
            .funnel = table.funnel,
        };
        return batches;
    }

    fn deinit(batches: *FlowBatches, gpa: Allocator) void {
        gpa.free(batches.windows);
        batches.example_windows.deinit(gpa);
        batches.* = undefined;
    }

    /// The next batch's windows at their speeds, into `windows` - then a share of them pushed, where the table has a
    /// funnel. Without one the draws are the windows' alone, as they were before the funnel.
    fn draw(batches: *FlowBatches, flow: lab.FlowReference) void {
        const random: Random = batches.generator.random();
        batches.example_windows.drawTimescaled(random, flow.timescale_spread, batches.windows);
        const funnel: *const z.character_flow_kit.Funnel = batches.funnel orelse return;
        funnel.pushWindows(random, batches.windows);
    }
};

/// A NETWORK's PROGRESS SAID ON THE CONSOLE (`lab.FlowReference.progress_minutes`): a line at most every `every_ms`,
/// the first that long after the training's start. A night's queue holds a trainer that says nothing for twenty
/// minutes hung and ends it (`QueueSettings.most_silent_seconds`) - the sixth night's flows, silent for an hour and a
/// half while they trained, were ended every time, and every start trained again from nothing.
const ProgressLines = struct {
    every_ms: f64,
    next_ms: f64,

    fn init(every_minutes: f32, started_ms: f64) ProgressLines {
        const every_ms: f64 = 60000.0 * @as(f64, every_minutes);
        const lines: ProgressLines = .{ .every_ms = every_ms, .next_ms = started_ms + every_ms };
        return lines;
    }

    /// Whether a line is due at `now_ms`; the next one set if it is.
    fn isDue(self: *ProgressLines, now_ms: f64) bool {
        if (now_ms < self.next_ms) {
            return false;
        }
        self.next_ms = now_ms + self.every_ms;
        return true;
    }
};

/// THE REBUILT FRAMES WHOSE NOVELTY THE LATENT's FIT MEASURES (`measureLatentFit`), evenly spread over the takes: each
/// is a search of every take frame, so that every frame was the takes' count squared - LAFAN1's 352,000 frames held one
/// core for a quarter hour and more while the device waited (the ninth night's check, Dec 6). The chunk code's fit
/// samples its windows the same way (`measureChunkFit`).
const latent_fit_novelty_frames: usize = 2048;

/// HOW WELL THE LATENT REBUILDS THE TAKES (`lab.LatentFitLog`, the annex's bar: under 1 cm a joint): every frame of
/// the takes - the examples' table - its latent normalised (`latent_statistics`) decoded back on the device a room's
/// rows at a time (`PoseAutoencoder.decodeRows`), and every joint's gap from the frame itself
/// (`character_flow.jointGap`). And the novelty of `latent_fit_novelty_frames` of the rebuilt frames, evenly spread -
/// each one's distance from the nearest take frame in `projection`, in the takes' steps: what a rollout that only
/// copied the takes would read, every decoded pose
/// carrying the latent's own error - the floor a rollout's novelty is read against. Written into `folder` and said.
/// Memory: scratch with `gpa`, freed before the return.
fn measureLatentFit(
    gpa: Allocator,
    io: Io,
    folder: []const u8,
    pipe: *z.Compute(zn_mlp),
    autoencoder: *const PoseAutoencoder,
    latent_statistics: *const z.character_flow_kit.LatentStatistics,
    examples: z.character_flow.FlowExamples,
    statistics: z.character_flow.PoseStatistics,
    parents: []const i32,
    projection: *const z.character_flow_kit.TakeProjection,
) !void {
    const frame_count: usize = examples.frame_count;
    const pose_width: usize = examples.width;
    const latent_width: usize = latent_statistics.width;
    const rebuilt: []f32 = try gpa.alloc(f32, frame_count * pose_width);
    defer gpa.free(rebuilt);
    pipe.uploadAt(.acts, autoencoder.latents_at, latent_statistics.normalised);
    var first: usize = 0;
    while (first < frame_count) {
        const rows: usize = @min(autoencoder.decoded_rows, frame_count - first);
        const latents_at: u32 = autoencoder.latents_at + _u32(first * latent_width);
        const out_rows: []f32 = rebuilt[first * pose_width ..][0 .. rows * pose_width];
        try autoencoder.decodeRows(gpa, pipe, latents_at, @intCast(rows), out_rows);
        first += rows;
    }
    const takes_frames: []const f32 = examples.normalised;
    const gap: z.character_flow.JointGap =
        try z.character_flow.jointGap(gpa, statistics, parents, takes_frames, rebuilt);
    // The rebuilt takes' novelty, over `latent_fit_novelty_frames` of them evenly spread - each a search of every take
    // frame (`TakeProjection.nearestTake`).
    const scratch: []f32 = try gpa.alloc(f32, projection.axis_count);
    defer gpa.free(scratch);
    const novelty_frames: usize = @min(frame_count, latent_fit_novelty_frames);
    const novelty_stride: usize = @max(frame_count / @max(novelty_frames, 1), 1);
    var rebuilt_steps_sum: f64 = 0;
    var measured_frames: usize = 0;
    var frame: usize = 0;
    while (frame < frame_count and measured_frames < novelty_frames) : (frame += novelty_stride) {
        const rebuilt_pose: []const f32 = rebuilt[frame * pose_width ..][0..pose_width];
        const nearest: z.character_flow_kit.TakeProjection.Nearest = projection.nearestTake(rebuilt_pose, scratch);
        rebuilt_steps_sum += nearest.steps;
        measured_frames += 1;
    }
    const rebuilt_novelty: f64 = rebuilt_steps_sum / _f64(@max(measured_frames, 1));
    const settings: z.character_flow_kit.AutoencoderSettings = autoencoder.settings;
    var kept_buffer: [16]u8 = undefined;
    const kept_text: []const u8 = switch (settings.kind) {
        .trained => "",
        .weighted_pca => try bufPrint(&kept_buffer, "{d:.5}", .{autoencoder.pca_variance_kept}),
    };
    const text: []u8 = try allocPrint(gpa, "{s}{s},{d},{s},{d:.3},{d:.3},{d:.2}\n", .{
        lab.LatentFitLog.header,
        @tagName(settings.kind),
        settings.latent_width,
        kept_text,
        gap.mean_centimetres,
        gap.worst_frame_centimetres,
        rebuilt_novelty,
    });
    defer gpa.free(text);
    const path: []const u8 = try runFilePath(gpa, folder, .latent_fit);
    defer gpa.free(path);
    try writeWhole(gpa, io, path, text);
    say(io, "geno_trainer: the latent ({s}, {d}) rebuilds the takes' poses within {d:.2} cm a joint, the worst " ++
        "frame {d:.2} cm; a rebuilt frame stands {d:.2} steps from the nearest take frame ({s})", .{
        @tagName(settings.kind),
        settings.latent_width,
        gap.mean_centimetres,
        gap.worst_frame_centimetres,
        rebuilt_novelty,
        lab.RunFile.latent_fit.fileName(),
    });
}

/// HOW WELL THE CHUNK CODE REBUILDS THE TAKES (`lab.LatentFitLog`, the frame latent's bar: under 1 cm a joint):
/// `fit_windows` windows of the takes at the data's speed, spread evenly over all of them (`window_first_rows`, their
/// codes `codes` as the encoder wrote them, `ChunkAutoencoder.encodeWindows`) - each chunk decoded on the host from
/// its frame before and its code (`ChunkAutoencoder.decodeChunkHost`, the trained weights read back from `pipe`), and
/// every joint's gap from the takes' own frames (`character_flow.jointGap`). And the rebuilt frames' novelty, as
/// `measureLatentFit` reads it. Written into `folder` and said. Memory: scratch with `gpa`, freed before the return.
fn measureChunkFit(
    gpa: Allocator,
    io: Io,
    folder: []const u8,
    pipe: *z.Compute(zn_mlp),
    autoencoder: *const ChunkAutoencoder,
    window_first_rows: []const u32,
    codes: []const f32,
    fit_windows: usize,
    examples: z.character_flow.FlowExamples,
    statistics: z.character_flow.PoseStatistics,
    parents: []const i32,
    projection: *const z.character_flow_kit.TakeProjection,
) !void {
    const settings: z.character_flow_kit.ChunkCodeSettings = autoencoder.settings;
    const pose_width: usize = examples.width;
    const chunk_frames: usize = settings.chunk_frames;
    const code_width: usize = settings.code_width;
    const chunk_floats: usize = chunk_frames * pose_width;
    const window_count: usize = window_first_rows.len;
    const measured_windows: usize = @min(fit_windows, window_count);
    if (measured_windows == 0) {
        say(io, "geno_trainer: the chunk code's fit not measured - no window of the takes holds a chunk", .{});
        return;
    }
    const host_params: []f32 = try gpa.alloc(f32, autoencoder.decoder.paramsEnd());
    defer gpa.free(host_params);
    try autoencoder.readWeights(gpa, pipe, host_params);
    var scratch: ChunkAutoencoder.DecodeScratch = try .init(gpa, autoencoder.*);
    defer scratch.deinit(gpa);
    const takes_frames: []f32 = try gpa.alloc(f32, measured_windows * chunk_floats);
    defer gpa.free(takes_frames);
    const rebuilt: []f32 = try gpa.alloc(f32, measured_windows * chunk_floats);
    defer gpa.free(rebuilt);
    for (0..measured_windows) |measured| {
        const window: usize = (measured * window_count) / measured_windows;
        const first_row: usize = window_first_rows[window];
        const frame_before: []const f32 = examples.rowOf(first_row);
        const code: []const f32 = codes[window * code_width ..][0..code_width];
        const rebuilt_chunk: []f32 = rebuilt[measured * chunk_floats ..][0..chunk_floats];
        autoencoder.decodeChunkHost(host_params, frame_before, code, statistics.spreads, scratch, rebuilt_chunk);
        // The chunk's own frames: the rows after the first, as the window reads them at the data's speed.
        for (0..chunk_frames) |chunk_frame| {
            const take_frame_at: usize = measured * chunk_floats + chunk_frame * pose_width;
            const take_frame: []f32 = takes_frames[take_frame_at..][0..pose_width];
            @memcpy(take_frame, examples.rowOf(first_row + 1 + chunk_frame));
        }
    }
    const gap: z.character_flow.JointGap =
        try z.character_flow.jointGap(gpa, statistics, parents, takes_frames, rebuilt);
    // The rebuilt chunks' novelty.
    const projected: []f32 = try gpa.alloc(f32, projection.axis_count);
    defer gpa.free(projected);
    const rebuilt_frames: usize = measured_windows * chunk_frames;
    var rebuilt_steps_sum: f64 = 0;
    for (0..rebuilt_frames) |frame| {
        const rebuilt_pose: []const f32 = rebuilt[frame * pose_width ..][0..pose_width];
        const nearest: z.character_flow_kit.TakeProjection.Nearest = projection.nearestTake(rebuilt_pose, projected);
        rebuilt_steps_sum += nearest.steps;
    }
    const rebuilt_novelty: f64 = rebuilt_steps_sum / _f64(rebuilt_frames);
    const text: []u8 = try allocPrint(gpa, "{s}chunk_code,{d},,{d:.3},{d:.3},{d:.2}\n", .{
        lab.LatentFitLog.header,
        code_width,
        gap.mean_centimetres,
        gap.worst_frame_centimetres,
        rebuilt_novelty,
    });
    defer gpa.free(text);
    const path: []const u8 = try runFilePath(gpa, folder, .latent_fit);
    defer gpa.free(path);
    try writeWhole(gpa, io, path, text);
    say(io, "geno_trainer: the chunk code ({d} for {d} frames) rebuilds the takes' chunks within {d:.2} cm a joint, " ++
        "the worst frame {d:.2} cm, over {d} of its {d} windows; a rebuilt frame stands {d:.2} steps from the " ++
        "nearest take frame ({s})", .{
        code_width,
        chunk_frames,
        gap.mean_centimetres,
        gap.worst_frame_centimetres,
        measured_windows,
        window_count,
        rebuilt_novelty,
        lab.RunFile.latent_fit.fileName(),
    });
}

// ---- The flow's networks ----
//
// The flow in either of its spaces - a frame's latent, or a chunk's code - with the autoencoder that makes the space.

/// THE FLOW's NETWORKS IN THE FRAME LATENT (`lab.FlowReference.space`, `.frame_latent`): the reference's - the pose
/// autoencoder, trained or the poses' weighted principal axes solved, and the kinematic flow over its latent, each
/// frame's latent drawn from the latent of the frame before. Its space is made once the autoencoder is: every frame
/// encoded, the latents' statistics (`makeSpace`). A rollout's start pose is encoded on the device and its frames
/// decoded (`samplePoses`). One of the two spaces `FlowNetworks` holds; `ChunkCodeNetworks` answers the same calls.
const FrameLatentNetworks = struct {
    autoencoder: PoseAutoencoder,
    kinematic_flow: KinematicFlow,
    /// Every frame's latent, normalised, and their statistics (`makeSpace`) - none before.
    latent_statistics: ?LatentStatistics = null,

    /// Both networks laid out in `layout`, the autoencoder first, with room to decode every rollout of
    /// `rollout_shape` at once. Memory: the networks' lists in `arena`.
    fn init(
        arena: Allocator,
        layout: *z.kit_mlp.KitLayout,
        frame_count: u32,
        pose_width: u32,
        flow: lab.FlowReference,
        rollout_shape: z.character_flow_kit.RolloutShape,
    ) !FrameLatentNetworks {
        const decoded_rows: u32 = rollout_shape.rollouts * rollout_shape.frames;
        const autoencoder: PoseAutoencoder =
            try .init(arena, layout, frame_count, pose_width, flow.autoencoder, decoded_rows);
        const latent_width: u32 = flow.autoencoder.latent_width;
        const kinematic_flow: KinematicFlow = .init(layout, frame_count, latent_width, flow.network, rollout_shape);
        const networks: FrameLatentNetworks = .{ .autoencoder = autoencoder, .kinematic_flow = kinematic_flow };
        return networks;
    }

    fn deinit(networks: *FrameLatentNetworks, gpa: Allocator) void {
        if (networks.latent_statistics) |*latents| {
            latents.deinit(gpa);
        }
        networks.* = undefined;
    }

    /// The autoencoder's start on `pipe` (`PoseAutoencoder.upload`): its first weights, or the principal axes
    /// solved; the takes' table and the pose's numbers.
    fn uploadStart(
        networks: *FrameLatentNetworks,
        gpa: Allocator,
        pipe: *z.Compute(zn_mlp),
        examples: z.character_flow.FlowExamples,
        statistics: z.character_flow.PoseStatistics,
        weights: []const f32,
    ) !void {
        try networks.autoencoder.upload(gpa, pipe, examples.normalised, statistics, weights);
    }

    /// The phase's networks said: the takes, the autoencoder or the principal axes, the flow over the latent, and
    /// the flow's form.
    fn sayShape(
        networks: FrameLatentNetworks,
        io: Io,
        flow: lab.FlowReference,
        database_takes: usize,
        fall_count: usize,
        frame_count: u32,
        pose_width: u32,
    ) void {
        const autoencoder: PoseAutoencoder = networks.autoencoder;
        const flow_parameters: u32 = networks.kinematic_flow.network.parameter_count;
        const latent_width: u32 = flow.autoencoder.latent_width;
        switch (flow.autoencoder.kind) {
            .trained => {
                const autoencoder_parameters: u32 = autoencoder.decoder.paramsEnd() - autoencoder.encoder.paramsStart();
                say(io, "geno_trainer: the kinematic flow on the minute's takes, the get-up database's ({d}) and " ++
                    "{d} falls, and their mirror images - {d} frames of {d} numbers, read at speeds of spread " ++
                    "{d:.2}; the autoencoder {d} parameters, the flow {d} over its latent of {d}; {d:.2} h", .{
                    database_takes,
                    fall_count,
                    frame_count,
                    pose_width,
                    flow.timescale_spread,
                    autoencoder_parameters,
                    flow_parameters,
                    latent_width,
                    flow.hours,
                });
            },
            .weighted_pca => {
                const kept_percent: f32 = 100 * autoencoder.pca_variance_kept;
                say(io, "geno_trainer: the kinematic flow on the minute's takes, the get-up database's ({d}) and " ++
                    "{d} falls, and their mirror images - {d} frames of {d} numbers, read at speeds of spread " ++
                    "{d:.2}; their {d} weighted principal axes, {d:.3}% of the weighted variance, the flow {d} " ++
                    "parameters over them; {d:.2} h", .{
                    database_takes,
                    fall_count,
                    frame_count,
                    pose_width,
                    flow.timescale_spread,
                    latent_width,
                    kept_percent,
                    flow_parameters,
                    flow.hours,
                });
            },
        }
        // The flow's form (`KinematicFlowSettings`): the frames a sample makes, the share of the way to each frame's
        // projection, the path's point as the network reads it.
        const form: z.character_flow_kit.KinematicFlowSettings = flow.network;
        const path_reading: []const u8 = if (form.path_scaling) "at one size at every time" else "as it is";
        say(io, "geno_trainer: the flow's form - {d} frames a sample, each 1/{d} of the way from the frame before " ++
            "to its projection, the path's point read {s}", .{
            form.chunk_frames,
            form.projection_frames,
            path_reading,
        });
    }

    /// THE AUTOENCODER OF ANOTHER RUN's FILE (`lab.FlowReference.start_from`; `file_bytes` read from `path`) in place
    /// of the start's: taken as it is and trained no further - its latent is the space the file's flow was trained
    /// in. Refused, said, where the file holds no autoencoder of this shape (`readStartBlock`). Memory: scratch with
    /// `gpa`, freed before the return.
    fn readAutoencoderFile(
        networks: *FrameLatentNetworks,
        gpa: Allocator,
        io: Io,
        pipe: *z.Compute(zn_mlp),
        file_bytes: []const u8,
        path: []const u8,
    ) !void {
        const names: FlowBlockNames = .{};
        const file_weights: []f32 = try gpa.alloc(f32, networks.autoencoder.weightCount());
        defer gpa.free(file_weights);
        const shape: [4]u32 = networks.autoencoder.weightShape();
        try readStartBlock(io, file_bytes, path, names.autoencoder, &shape, file_weights);
        networks.autoencoder.uploadWeights(pipe, file_weights);
    }

    /// Whether the autoencoder trains before the flow: a trained one does; the principal axes are solved.
    fn trainsAutoencoder(networks: FrameLatentNetworks) bool {
        return networks.autoencoder.settings.kind == .trained;
    }

    /// The autoencoder's batches: pairs, a frame and the one after it.
    fn autoencoderBatch(networks: FrameLatentNetworks) FlowBatchShape {
        const settings: z.character_flow_kit.AutoencoderSettings = networks.autoencoder.settings;
        return .{ .chunk_frames = 1, .windows = settings.batch_pairs, .seed = settings.seed };
    }

    fn trainAutoencoderStep(
        networks: *FrameLatentNetworks,
        pipe: *z.Compute(zn_mlp),
        windows: []const TimescaledWindow,
    ) void {
        networks.autoencoder.trainStep(pipe, windows);
    }

    /// The last update's loss, recorded and read back: the device has finished every update recorded so far.
    fn readAutoencoderLoss(
        networks: *FrameLatentNetworks,
        gpa: Allocator,
        pipe: *z.Compute(zn_mlp),
    ) !f32 {
        networks.autoencoder.recordLoss(pipe);
        return networks.autoencoder.readLoss(gpa, pipe);
    }

    fn autoencoderRateAt(networks: FrameLatentNetworks, update: u32) f32 {
        return networks.autoencoder.settings.rateAt(update);
    }

    fn autoencoderSteps(networks: FrameLatentNetworks) u32 {
        return networks.autoencoder.settings.training_steps;
    }

    fn setAutoencoderSteps(networks: *FrameLatentNetworks, steps: u32) void {
        networks.autoencoder.settings.training_steps = steps;
    }

    /// THE FLOW STARTED ON FRAMES OF NO MATTER, for its update to be timed before anything trains (`timeFlowUpdate`):
    /// every latent zero, every spread 1, every goal none. The flow is started over on its own frames before it trains
    /// (`uploadFlow`). Memory: scratch with `gpa`, freed before the return.
    fn uploadTimingFlow(
        networks: *FrameLatentNetworks,
        gpa: Allocator,
        pipe: *z.Compute(zn_mlp),
    ) !void {
        const kinematic_flow: *KinematicFlow = &networks.kinematic_flow;
        const width: usize = kinematic_flow.frame_width;
        const frames: []f32 = try gpa.alloc(f32, @as(usize, kinematic_flow.frame_count) * width);
        defer gpa.free(frames);
        @memset(frames, 0);
        const spreads: []f32 = try gpa.alloc(f32, width);
        defer gpa.free(spreads);
        @memset(spreads, 1);
        const bounds: []const f32 = frames[0..width];
        const goals: []f32 = try gpa.alloc(f32, @as(usize, kinematic_flow.frame_count) * KinematicFlow.goal_width);
        defer gpa.free(goals);
        @memset(goals, 0);
        try kinematic_flow.upload(gpa, pipe, frames, goals, spreads, bounds, bounds);
    }

    /// The flow's batches: windows of a frame and its chunk.
    fn flowBatch(networks: FrameLatentNetworks) FlowBatchShape {
        const settings: z.character_flow_kit.KinematicFlowSettings = networks.kinematic_flow.settings;
        return .{ .chunk_frames = settings.chunk_frames, .windows = settings.batch_rows, .seed = settings.seed };
    }

    /// The flow's update on `windows`, encoded by the autoencoder at their speeds
    /// (`KinematicFlow.trainStepTimescaled`).
    fn trainFlowStep(
        networks: *FrameLatentNetworks,
        pipe: *z.Compute(zn_mlp),
        windows: []const TimescaledWindow,
    ) void {
        networks.kinematic_flow.trainStepTimescaled(pipe, &networks.autoencoder, windows);
    }

    /// The last update's loss, recorded and read back: the device has finished every update recorded so far.
    fn readFlowLoss(
        networks: *FrameLatentNetworks,
        gpa: Allocator,
        pipe: *z.Compute(zn_mlp),
    ) !f32 {
        networks.kinematic_flow.recordLoss(pipe);
        return networks.kinematic_flow.readLoss(gpa, pipe);
    }

    fn lastFlowRate(networks: FrameLatentNetworks) f32 {
        return networks.kinematic_flow.lastRate();
    }

    fn goOnFrom(networks: *FrameLatentNetworks, update: u32) void {
        networks.kinematic_flow.goOnFrom(update);
    }

    fn flowSteps(networks: FrameLatentNetworks) u32 {
        return networks.kinematic_flow.settings.training_steps;
    }

    fn setFlowSteps(networks: *FrameLatentNetworks, steps: u32) void {
        networks.kinematic_flow.settings.training_steps = steps;
    }

    fn flowParameterCount(networks: FrameLatentNetworks) u32 {
        return networks.kinematic_flow.network.parameter_count;
    }

    /// THE SPACE MADE, once the autoencoder is trained or read: every frame encoded on `pipe`
    /// (`PoseAutoencoder.encodeFrames`), the latents' statistics kept (`LatentStatistics`) and uploaded for the
    /// flow's batches, and how well the latent rebuilds the takes measured (`measureLatentFit`). Memory: the
    /// statistics with `gpa`, freed by `deinit`; the latents freed before the return.
    fn makeSpace(
        networks: *FrameLatentNetworks,
        gpa: Allocator,
        io: Io,
        folder: []const u8,
        pipe: *z.Compute(zn_mlp),
        examples: z.character_flow.FlowExamples,
        statistics: z.character_flow.PoseStatistics,
        parents: []const i32,
        projection: *const z.character_flow_kit.TakeProjection,
    ) !void {
        const latent_width: u32 = networks.kinematic_flow.frame_width;
        const latents: []f32 = try gpa.alloc(f32, examples.frame_count * latent_width);
        defer gpa.free(latents);
        try networks.autoencoder.encodeFrames(gpa, pipe, latents);
        const latent_statistics: LatentStatistics = try .ofLatents(gpa, latents, latent_width);
        networks.latent_statistics = latent_statistics;
        try networks.autoencoder.uploadLatentStatistics(gpa, pipe, latent_statistics);
        const autoencoder: *const PoseAutoencoder = &networks.autoencoder;
        const kept: *const LatentStatistics = &networks.latent_statistics.?;
        try measureLatentFit(gpa, io, folder, pipe, autoencoder, kept, examples, statistics, parents, projection);
    }

    /// THE FLOW STARTED OVER on its own frames (`KinematicFlow.upload`): every frame's latent, normalised, and its goal
    /// (`flow_goals`); the latents' spreads and bounds. After `makeSpace`.
    fn uploadFlow(
        networks: *FrameLatentNetworks,
        gpa: Allocator,
        pipe: *z.Compute(zn_mlp),
        flow_goals: []const f32,
    ) !void {
        const latents: LatentStatistics = networks.latent_statistics.?;
        const normalised: []const f32 = latents.normalised;
        const spreads: []const f32 = latents.spreads;
        try networks.kinematic_flow.upload(gpa, pipe, normalised, flow_goals, spreads, latents.lowest, latents.highest);
    }

    /// The flow of another run's file in place of the untrained one (`uploadFlowFromFile`: widened to the rise goal
    /// where it was trained before it).
    fn readFlowFile(
        networks: *FrameLatentNetworks,
        gpa: Allocator,
        io: Io,
        pipe: *z.Compute(zn_mlp),
        file_bytes: []const u8,
        path: []const u8,
    ) !void {
        try uploadFlowFromFile(gpa, io, pipe, &networks.kinematic_flow, file_bytes, path);
    }

    /// BOTH NETWORKS KEPT (`writeFlowFile`): their weights read back from `pipe`, each at its own place of one params
    /// array reaching past both; the autoencoder's block, then the flow's. Memory: scratch with `gpa`, freed before
    /// the return.
    fn writeNetworks(
        networks: FrameLatentNetworks,
        gpa: Allocator,
        io: Io,
        folder: []const u8,
        pipe: *z.Compute(zn_mlp),
    ) !void {
        const autoencoder: PoseAutoencoder = networks.autoencoder;
        const kinematic_flow: KinematicFlow = networks.kinematic_flow;
        const autoencoder_start: u32 = autoencoder.encoder.paramsStart();
        const autoencoder_end: u32 = autoencoder.decoder.paramsEnd();
        const flow_start: u32 = kinematic_flow.network.params_start;
        const flow_end: u32 = flow_start + kinematic_flow.network.parameter_count;
        const host_params: []f32 = try gpa.alloc(f32, @max(autoencoder_end, flow_end));
        defer gpa.free(host_params);
        try autoencoder.readWeights(gpa, pipe, host_params);
        try kinematic_flow.readWeights(gpa, pipe, host_params);
        const names: FlowBlockNames = .{};
        const autoencoder_shape: [4]u32 = autoencoder.weightShape();
        const flow_shape: FlowWeightShape = kinematic_flow.weightShape().counts();
        const blocks = [2]NetworkFile.Block{
            .{
                .name = names.autoencoder,
                .shape = &autoencoder_shape,
                .numbers = host_params[autoencoder_start..autoencoder_end],
            },
            .{ .name = names.flow, .shape = &flow_shape, .numbers = host_params[flow_start..flow_end] },
        };
        try writeFlowFile(gpa, io, folder, &blocks);
    }

    fn rolloutShape(networks: FrameLatentNetworks) z.character_flow_kit.RolloutShape {
        return networks.kinematic_flow.rollout_shape;
    }

    fn rolloutNoiseFloatsFor(networks: FrameLatentNetworks, frame_count: u32) usize {
        return networks.kinematic_flow.rolloutNoiseFloatsFor(frame_count);
    }

    fn drawRolloutNoise(
        networks: FrameLatentNetworks,
        rollout_noise: z.character_flow_kit.RolloutNoise,
        random: Random,
        out_noise: []f32,
    ) void {
        networks.kinematic_flow.drawRolloutNoise(rollout_noise, random, out_noise);
    }

    /// ROLLOUTS SAMPLED FROM POSES, read back as poses: each start - a normalised pose, `start_poses` a rollout's after
    /// another - encoded on the device (`PoseAutoencoder.encodePoses`) and normalised as the table's latents are; the
    /// latents sampled side by side (`KinematicFlow.sampleRollouts`, `goals`, `noise` for the frames `out_poses`
    /// holds); every frame decoded on the device (`PoseAutoencoder.decodeRows`) into `out_poses`
    /// ([frame][rollout][number]). A rollout's first frame is its start encoded and decoded - the latent's own
    /// rebuilding of it. After `makeSpace`. Memory: scratch with `gpa`, freed before the return.
    fn samplePoses(
        networks: *FrameLatentNetworks,
        gpa: Allocator,
        pipe: *z.Compute(zn_mlp),
        start_poses: []const f32,
        goals: z.character_flow_kit.RolloutGoals,
        noise: []const f32,
        out_poses: []f32,
    ) !void {
        const latents: LatentStatistics = networks.latent_statistics.?;
        const kinematic_flow: *const KinematicFlow = &networks.kinematic_flow;
        const rollout_count: usize = kinematic_flow.rollout_shape.rollouts;
        const latent_width: usize = kinematic_flow.frame_width;
        const pose_width: usize = start_poses.len / rollout_count;
        const frame_count: usize = out_poses.len / (rollout_count * pose_width);
        const raw_starts: []f32 = try gpa.alloc(f32, rollout_count * latent_width);
        defer gpa.free(raw_starts);
        try networks.autoencoder.encodePoses(gpa, pipe, start_poses, raw_starts);
        const starts: []f32 = try gpa.alloc(f32, rollout_count * latent_width);
        defer gpa.free(starts);
        latents.normaliseLatents(raw_starts, starts);
        const latent_frames: []f32 = try gpa.alloc(f32, frame_count * rollout_count * latent_width);
        defer gpa.free(latent_frames);
        try kinematic_flow.sampleRollouts(gpa, pipe, starts, goals, noise, latent_frames);
        const rows: u32 = @intCast(frame_count * rollout_count);
        try networks.autoencoder.decodeRows(gpa, pipe, kinematic_flow.rollout_frames_at, rows, out_poses);
    }
};

/// EVERY WINDOW OF THE TAKES, by its first row: each pair of `examples` whose range holds a chunk of `chunk_frames`
/// frames after its frame before (`ExampleWindows.eligible`) gives the table row of that frame before. What the chunk
/// code's space is measured over - every window encoded at the data's speed (`ChunkAutoencoder.encodeWindows`), the
/// codes' statistics taken - in the phase (`ChunkCodeNetworks.makeSpace`) and beside the tracker (`keptChunkCodeOf`)
/// alike. Memory: the rows with `gpa`, the caller's; the windows' scratch freed before the return.
fn chunkWindowFirstRows(
    gpa: Allocator,
    examples: z.character_flow.FlowExamples,
    chunk_frames: u32,
) ![]u32 {
    const previous_rows: []const u32 = examples.previous_rows;
    const next_rows: []const u32 = examples.next_rows;
    var windows: z.character_flow_kit.ExampleWindows = try .init(gpa, previous_rows, next_rows, chunk_frames);
    defer windows.deinit(gpa);
    const first_rows: []u32 = try gpa.alloc(u32, windows.eligible.len);
    for (first_rows, windows.eligible) |*first_row, pair| {
        first_row.* = previous_rows[pair];
    }
    return first_rows;
}

/// THE FLOW's NETWORKS IN THE CHUNK CODE (`lab.FlowReference.space`, `.chunk_code`): the chunk autoencoder and the flow
/// over its codes (`character_flow_kit`'s head, "THE CHUNK CODE"), a chunk's code drawn after the frame before the
/// chunk as it is. Its space is made once the autoencoder is trained: every window of the takes encoded, the codes'
/// statistics (`makeSpace`). A rollout begins at its start pose itself, and its chunks are decoded on the device as
/// they are drawn (`samplePoses`). One of the two spaces `FlowNetworks` holds; `FrameLatentNetworks` answers the same
/// calls.
const ChunkCodeNetworks = struct {
    autoencoder: ChunkAutoencoder,
    code_flow: ChunkCodeFlow,
    /// Every window's code at the data's speed and their statistics (`makeSpace`) - none before.
    code_statistics: ?LatentStatistics = null,

    /// The windows `makeSpace` decodes on the host to measure the code's fit (`measureChunkFit`): a few thousand
    /// frames, spread over the takes.
    const fit_windows: usize = 512;

    /// Both networks laid out in `layout`, the chunk autoencoder first, the flow with room for the rollouts of
    /// `rollout_shape`. Memory: the networks' lists in `arena`.
    fn init(
        arena: Allocator,
        layout: *z.kit_mlp.KitLayout,
        frame_count: u32,
        pose_width: u32,
        flow: lab.FlowReference,
        rollout_shape: z.character_flow_kit.RolloutShape,
    ) !ChunkCodeNetworks {
        const autoencoder: ChunkAutoencoder = try .init(arena, layout, frame_count, pose_width, flow.chunk_code);
        const code_flow: ChunkCodeFlow = .init(layout, autoencoder, flow.network, rollout_shape);
        const networks: ChunkCodeNetworks = .{ .autoencoder = autoencoder, .code_flow = code_flow };
        return networks;
    }

    fn deinit(networks: *ChunkCodeNetworks, gpa: Allocator) void {
        if (networks.code_statistics) |*codes| {
            codes.deinit(gpa);
        }
        networks.* = undefined;
    }

    /// The chunk autoencoder's start on `pipe` (`ChunkAutoencoder.upload`): its first weights, the takes' table and
    /// the pose's numbers.
    fn uploadStart(
        networks: *ChunkCodeNetworks,
        gpa: Allocator,
        pipe: *z.Compute(zn_mlp),
        examples: z.character_flow.FlowExamples,
        statistics: z.character_flow.PoseStatistics,
        weights: []const f32,
    ) !void {
        try networks.autoencoder.upload(gpa, pipe, examples.normalised, statistics, weights);
    }

    /// The phase's networks said: the takes, the chunk autoencoder and its code, the flow over the codes, and how a
    /// code is drawn.
    fn sayShape(
        networks: ChunkCodeNetworks,
        io: Io,
        flow: lab.FlowReference,
        database_takes: usize,
        fall_count: usize,
        frame_count: u32,
        pose_width: u32,
    ) void {
        const settings: z.character_flow_kit.ChunkCodeSettings = networks.autoencoder.settings;
        say(io, "geno_trainer: the kinematic flow on the minute's takes, the get-up database's ({d}) and {d} falls, " ++
            "and their mirror images - {d} frames of {d} numbers, read at speeds of spread {d:.2}; the chunk " ++
            "autoencoder {d} parameters, a code of {d} for {d} frames; the flow {d} over the codes; {d:.2} h", .{
            database_takes,
            fall_count,
            frame_count,
            pose_width,
            flow.timescale_spread,
            networks.autoencoder.weightCount(),
            settings.code_width,
            settings.chunk_frames,
            networks.code_flow.network.parameter_count,
            flow.hours,
        });
        const path_reading: []const u8 = if (flow.network.path_scaling) "at one size at every time" else "as it is";
        say(io, "geno_trainer: the flow's form - a chunk's code drawn whole after the frame before it, decoded with " ++
            "it into {d} frames; the path's point read {s}", .{ settings.chunk_frames, path_reading });
    }

    /// THE CHUNK AUTOENCODER OF ANOTHER RUN's FILE (`lab.FlowReference.start_from`; `file_bytes` read from `path`) in
    /// place of the start's: taken as it is and trained no further - its codes are the space the file's flow was
    /// trained in. Refused, said, where the file holds no chunk autoencoder of this shape (`readStartBlock`). Memory:
    /// scratch with `gpa`, freed before the return.
    fn readAutoencoderFile(
        networks: *ChunkCodeNetworks,
        gpa: Allocator,
        io: Io,
        pipe: *z.Compute(zn_mlp),
        file_bytes: []const u8,
        path: []const u8,
    ) !void {
        const names: FlowBlockNames = .{};
        const file_weights: []f32 = try gpa.alloc(f32, networks.autoencoder.weightCount());
        defer gpa.free(file_weights);
        const shape: [5]u32 = networks.autoencoder.weightShape();
        try readStartBlock(io, file_bytes, path, names.chunk_autoencoder, &shape, file_weights);
        networks.autoencoder.uploadWeights(pipe, file_weights);
    }

    /// The chunk autoencoder always trains before the flow.
    fn trainsAutoencoder(networks: ChunkCodeNetworks) bool {
        _ = networks;
        return true;
    }

    /// The autoencoder's batches: windows of a frame and its chunk.
    fn autoencoderBatch(networks: ChunkCodeNetworks) FlowBatchShape {
        const settings: z.character_flow_kit.ChunkCodeSettings = networks.autoencoder.settings;
        return .{ .chunk_frames = settings.chunk_frames, .windows = settings.batch_windows, .seed = settings.seed };
    }

    fn trainAutoencoderStep(
        networks: *ChunkCodeNetworks,
        pipe: *z.Compute(zn_mlp),
        windows: []const TimescaledWindow,
    ) void {
        networks.autoencoder.trainStep(pipe, windows);
    }

    /// The last update's loss, recorded and read back: the device has finished every update recorded so far.
    fn readAutoencoderLoss(
        networks: *ChunkCodeNetworks,
        gpa: Allocator,
        pipe: *z.Compute(zn_mlp),
    ) !f32 {
        networks.autoencoder.recordLoss(pipe);
        return networks.autoencoder.readLoss(gpa, pipe);
    }

    fn autoencoderRateAt(networks: ChunkCodeNetworks, update: u32) f32 {
        return networks.autoencoder.settings.rateAt(update);
    }

    fn autoencoderSteps(networks: ChunkCodeNetworks) u32 {
        return networks.autoencoder.settings.training_steps;
    }

    fn setAutoencoderSteps(networks: *ChunkCodeNetworks, steps: u32) void {
        networks.autoencoder.settings.training_steps = steps;
    }

    /// THE FLOW STARTED ON CODES OF NO MATTER, for its update to be timed before anything trains (`timeFlowUpdate`):
    /// the codes read as the encoder writes them (every scale 1, every offset 0), every code spread 1, every bound 0,
    /// every goal none. The codes' own statistics replace them (`makeSpace`), and the flow is started over before it
    /// trains (`uploadFlow`). Memory: scratch with `gpa`, freed before the return.
    fn uploadTimingFlow(
        networks: *ChunkCodeNetworks,
        gpa: Allocator,
        pipe: *z.Compute(zn_mlp),
    ) !void {
        const code_width: usize = networks.code_flow.code_width;
        const ones: []f32 = try gpa.alloc(f32, code_width);
        defer gpa.free(ones);
        @memset(ones, 1);
        const zeros: []f32 = try gpa.alloc(f32, code_width);
        defer gpa.free(zeros);
        @memset(zeros, 0);
        try networks.autoencoder.uploadCodeStatistics(gpa, pipe, ones, zeros);
        const goal_floats: usize = @as(usize, networks.code_flow.frame_count) * networks.code_flow.goalWidth();
        const goals: []f32 = try gpa.alloc(f32, goal_floats);
        defer gpa.free(goals);
        @memset(goals, 0);
        try networks.code_flow.upload(gpa, pipe, goals, ones, zeros, zeros);
    }

    /// The flow's batches: windows of a frame and its chunk, the chunk the autoencoder's.
    fn flowBatch(networks: ChunkCodeNetworks) FlowBatchShape {
        const settings: z.character_flow_kit.KinematicFlowSettings = networks.code_flow.settings;
        const chunk_frames: u32 = networks.autoencoder.settings.chunk_frames;
        return .{ .chunk_frames = chunk_frames, .windows = settings.batch_rows, .seed = settings.seed };
    }

    /// The flow's update on `windows`, their codes encoded at their speeds (`ChunkCodeFlow.trainStep`).
    fn trainFlowStep(
        networks: *ChunkCodeNetworks,
        pipe: *z.Compute(zn_mlp),
        windows: []const TimescaledWindow,
    ) void {
        networks.code_flow.trainStep(pipe, &networks.autoencoder, windows);
    }

    /// The last update's loss, recorded and read back: the device has finished every update recorded so far.
    fn readFlowLoss(
        networks: *ChunkCodeNetworks,
        gpa: Allocator,
        pipe: *z.Compute(zn_mlp),
    ) !f32 {
        networks.code_flow.recordLoss(pipe);
        return networks.code_flow.readLoss(gpa, pipe);
    }

    fn lastFlowRate(networks: ChunkCodeNetworks) f32 {
        return networks.code_flow.lastRate();
    }

    fn goOnFrom(networks: *ChunkCodeNetworks, update: u32) void {
        networks.code_flow.goOnFrom(update);
    }

    fn flowSteps(networks: ChunkCodeNetworks) u32 {
        return networks.code_flow.settings.training_steps;
    }

    fn setFlowSteps(networks: *ChunkCodeNetworks, steps: u32) void {
        networks.code_flow.settings.training_steps = steps;
    }

    fn flowParameterCount(networks: ChunkCodeNetworks) u32 {
        return networks.code_flow.network.parameter_count;
    }

    /// THE SPACE MADE, once the chunk autoencoder is trained or read: every window of the takes at the data's speed -
    /// each pair's first row whose range holds a chunk after it (`ExampleWindows`) - encoded on `pipe`
    /// (`ChunkAutoencoder.encodeWindows`); the codes' statistics kept (`LatentStatistics`) and uploaded for the flow's
    /// batches and for decoding its samples; and how well the code rebuilds the takes measured (`measureChunkFit`).
    /// Memory: the statistics with `gpa`, freed by `deinit`; the windows and codes freed before the return.
    fn makeSpace(
        networks: *ChunkCodeNetworks,
        gpa: Allocator,
        io: Io,
        folder: []const u8,
        pipe: *z.Compute(zn_mlp),
        examples: z.character_flow.FlowExamples,
        statistics: z.character_flow.PoseStatistics,
        parents: []const i32,
        projection: *const z.character_flow_kit.TakeProjection,
    ) !void {
        const settings: z.character_flow_kit.ChunkCodeSettings = networks.autoencoder.settings;
        const code_width: usize = settings.code_width;
        const first_rows: []u32 = try chunkWindowFirstRows(gpa, examples, settings.chunk_frames);
        defer gpa.free(first_rows);
        const codes: []f32 = try gpa.alloc(f32, first_rows.len * code_width);
        defer gpa.free(codes);
        try networks.autoencoder.encodeWindows(gpa, pipe, first_rows, codes);
        const code_statistics: LatentStatistics = try .ofLatents(gpa, codes, @intCast(code_width));
        networks.code_statistics = code_statistics;
        try networks.autoencoder.uploadCodeStatistics(gpa, pipe, code_statistics.scales, code_statistics.offsets);
        const autoencoder: *const ChunkAutoencoder = &networks.autoencoder;
        try measureChunkFit(
            gpa,
            io,
            folder,
            pipe,
            autoencoder,
            first_rows,
            codes,
            fit_windows,
            examples,
            statistics,
            parents,
            projection,
        );
    }

    /// THE FLOW STARTED OVER (`ChunkCodeFlow.upload`): every frame's goal (`flow_goals`), the codes' spreads and
    /// bounds. After `makeSpace`.
    fn uploadFlow(
        networks: *ChunkCodeNetworks,
        gpa: Allocator,
        pipe: *z.Compute(zn_mlp),
        flow_goals: []const f32,
    ) !void {
        const codes: LatentStatistics = networks.code_statistics.?;
        try networks.code_flow.upload(gpa, pipe, flow_goals, codes.spreads, codes.lowest, codes.highest);
    }

    /// THE FLOW OF ANOTHER RUN's FILE in place of the untrained one: its block as this flow lays it out and reads it
    /// (`ChunkCodeFlow.weightShape`); or, for a mean flow, a plain flow's block (`ChunkCodeFlow.plainWeightShape`) -
    /// its weights widened by the jump's and the gain's columns at zero, the warm start
    /// (`ChunkCodeFlow.uploadPlainWeights`), said. A block of any other shape is refused, said (`readStartBlock`).
    /// Memory: scratch with `gpa`, freed before the return.
    fn readFlowFile(
        networks: *ChunkCodeNetworks,
        gpa: Allocator,
        io: Io,
        pipe: *z.Compute(zn_mlp),
        file_bytes: []const u8,
        path: []const u8,
    ) !void {
        const names: FlowBlockNames = .{};
        const code_flow: ChunkCodeFlow = networks.code_flow;
        const weights: []f32 = try gpa.alloc(f32, code_flow.network.parameter_count);
        defer gpa.free(weights);
        const shape: CodeFlowCounts = code_flow.weightShape().counts();
        if (NetworkFile.readBlock(file_bytes, names.code_flow, &shape, weights)) {
            code_flow.uploadWeights(pipe, weights);
            return;
        } else |err| {
            // A missing block, or no file of networks at all, is said as every refusal of a start file is - and so is
            // a block of another shape for a flow that is no mean flow, which no warm start serves.
            const is_warm_startable: bool = err == error.BlockShapeDiffers and code_flow.settings.mean_flow;
            if (!is_warm_startable) {
                return readStartBlock(io, file_bytes, path, names.code_flow, &shape, weights);
            }
        }
        const plain_weights: []f32 = try gpa.alloc(f32, code_flow.plainWeightCount());
        defer gpa.free(plain_weights);
        const plain_shape: CodeFlowCounts = code_flow.plainWeightShape().counts();
        try readStartBlock(io, file_bytes, path, names.code_flow, &plain_shape, plain_weights);
        try code_flow.uploadPlainWeights(gpa, pipe, plain_weights);
        say(io, "geno_trainer: the file's flow is a plain flow - its {d} weights taken with the mean flow's columns " ++
            "at zero, so it says the plain flow's velocity at every jump until training teaches it the jumps ({s})", .{
            plain_weights.len,
            path,
        });
    }

    /// BOTH NETWORKS KEPT (`writeFlowFile`): their weights read back from `pipe`, each at its own place of one params
    /// array reaching past both; the chunk autoencoder's block, then the code flow's. Memory: scratch with `gpa`,
    /// freed before the return.
    fn writeNetworks(
        networks: ChunkCodeNetworks,
        gpa: Allocator,
        io: Io,
        folder: []const u8,
        pipe: *z.Compute(zn_mlp),
    ) !void {
        const autoencoder: ChunkAutoencoder = networks.autoencoder;
        const code_flow: ChunkCodeFlow = networks.code_flow;
        const autoencoder_start: u32 = autoencoder.encoder.paramsStart();
        const autoencoder_end: u32 = autoencoder.decoder.paramsEnd();
        const flow_start: u32 = code_flow.network.params_start;
        const flow_end: u32 = flow_start + code_flow.network.parameter_count;
        const host_params: []f32 = try gpa.alloc(f32, @max(autoencoder_end, flow_end));
        defer gpa.free(host_params);
        try autoencoder.readWeights(gpa, pipe, host_params);
        try code_flow.readWeights(gpa, pipe, host_params);
        const names: FlowBlockNames = .{};
        const autoencoder_shape: [5]u32 = autoencoder.weightShape();
        const flow_shape: CodeFlowCounts = code_flow.weightShape().counts();
        const blocks = [2]NetworkFile.Block{
            .{
                .name = names.chunk_autoencoder,
                .shape = &autoencoder_shape,
                .numbers = host_params[autoencoder_start..autoencoder_end],
            },
            .{ .name = names.code_flow, .shape = &flow_shape, .numbers = host_params[flow_start..flow_end] },
        };
        try writeFlowFile(gpa, io, folder, &blocks);
    }

    fn rolloutShape(networks: ChunkCodeNetworks) z.character_flow_kit.RolloutShape {
        return networks.code_flow.rollout_shape;
    }

    fn rolloutNoiseFloatsFor(networks: ChunkCodeNetworks, frame_count: u32) usize {
        return networks.code_flow.rolloutNoiseFloatsFor(frame_count);
    }

    fn drawRolloutNoise(
        networks: ChunkCodeNetworks,
        rollout_noise: z.character_flow_kit.RolloutNoise,
        random: Random,
        out_noise: []f32,
    ) void {
        networks.code_flow.drawRolloutNoise(rollout_noise, random, out_noise);
    }

    /// ROLLOUTS SAMPLED FROM POSES, read back as poses (`ChunkCodeFlow.sampleRollouts`): each start - a normalised
    /// pose, `start_poses` a rollout's after another - is its rollout's first frame as it is; every chunk after it is
    /// drawn and decoded on the device, into `out_poses` ([frame][rollout][number]) for the frames it holds, `noise`
    /// and `goals` for them. After `makeSpace`.
    fn samplePoses(
        networks: *ChunkCodeNetworks,
        gpa: Allocator,
        pipe: *z.Compute(zn_mlp),
        start_poses: []const f32,
        goals: z.character_flow_kit.RolloutGoals,
        noise: []const f32,
        out_poses: []f32,
    ) !void {
        try networks.code_flow.sampleRollouts(gpa, pipe, &networks.autoencoder, start_poses, goals, noise, out_poses);
    }
};

/// THE FLOW's NETWORKS, IN THE SPACE ITS RECIPE CHOSE (`lab.FlowReference.space`): the phase trains, keeps and samples
/// them through these calls alone, each passed on to the space's own (`FrameLatentNetworks`, `ChunkCodeNetworks`,
/// which answer the same calls). What the phase does after sampling reads poses, whatever the space.
const FlowNetworks = union(z.character_flow_kit.FlowSpace) {
    frame_latent: FrameLatentNetworks,
    chunk_code: ChunkCodeNetworks,

    /// The space `flow` chose, its networks laid out in `layout` (`FrameLatentNetworks.init`,
    /// `ChunkCodeNetworks.init`). Memory: the networks' lists in `arena`; what the space makes later with the `gpa`
    /// given to it, freed by `deinit`.
    fn init(
        arena: Allocator,
        layout: *z.kit_mlp.KitLayout,
        frame_count: u32,
        pose_width: u32,
        flow: lab.FlowReference,
        rollout_shape: z.character_flow_kit.RolloutShape,
    ) !FlowNetworks {
        switch (flow.space) {
            .frame_latent => {
                const frame_latent: FrameLatentNetworks =
                    try .init(arena, layout, frame_count, pose_width, flow, rollout_shape);
                return .{ .frame_latent = frame_latent };
            },
            .chunk_code => {
                const chunk_code: ChunkCodeNetworks =
                    try .init(arena, layout, frame_count, pose_width, flow, rollout_shape);
                return .{ .chunk_code = chunk_code };
            },
        }
    }

    fn deinit(networks: *FlowNetworks, gpa: Allocator) void {
        switch (networks.*) {
            inline else => |*space| space.deinit(gpa),
        }
    }

    /// THE ROOM OF A REFIT PAIRED's NOISE, `rows` chunks of it, reserved in `layout`
    /// (`ChunkCodeFlow.reservePairedNoise`): the chunk code's alone - the recipe refuses chosen takes in the frame
    /// latent (`lab.FlowReference.problem`).
    fn reservePairedNoise(
        networks: *FlowNetworks,
        layout: *z.kit_mlp.KitLayout,
        rows: u32,
    ) void {
        switch (networks.*) {
            .frame_latent => assertUnreachable(@src(), "a paired noise for the frame latent's flow", .{}),
            .chunk_code => |*space| space.code_flow.reservePairedNoise(layout, rows),
        }
    }

    /// A refit paired's noise onto `pipe` (`ChunkCodeFlow.uploadPairedNoise`), after `reservePairedNoise`.
    fn uploadPairedNoise(
        networks: *const FlowNetworks,
        pipe: *z.Compute(zn_mlp),
        noises: []const f32,
    ) void {
        switch (networks.*) {
            .frame_latent => assertUnreachable(@src(), "a paired noise for the frame latent's flow", .{}),
            .chunk_code => |*space| space.code_flow.uploadPairedNoise(pipe, noises),
        }
    }

    fn uploadStart(
        networks: *FlowNetworks,
        gpa: Allocator,
        pipe: *z.Compute(zn_mlp),
        examples: z.character_flow.FlowExamples,
        statistics: z.character_flow.PoseStatistics,
        weights: []const f32,
    ) !void {
        switch (networks.*) {
            inline else => |*space| try space.uploadStart(gpa, pipe, examples, statistics, weights),
        }
    }

    fn sayShape(
        networks: *const FlowNetworks,
        io: Io,
        flow: lab.FlowReference,
        database_takes: usize,
        fall_count: usize,
        frame_count: u32,
        pose_width: u32,
    ) void {
        switch (networks.*) {
            inline else => |*space| space.sayShape(io, flow, database_takes, fall_count, frame_count, pose_width),
        }
    }

    fn readAutoencoderFile(
        networks: *FlowNetworks,
        gpa: Allocator,
        io: Io,
        pipe: *z.Compute(zn_mlp),
        file_bytes: []const u8,
        path: []const u8,
    ) !void {
        switch (networks.*) {
            inline else => |*space| try space.readAutoencoderFile(gpa, io, pipe, file_bytes, path),
        }
    }

    fn trainsAutoencoder(networks: *const FlowNetworks) bool {
        return switch (networks.*) {
            inline else => |*space| space.trainsAutoencoder(),
        };
    }

    /// The funnel's spring given to the space's autoencoder, whose window rows every network of the space reads
    /// (`PoseAutoencoder.push_rate`, `ChunkAutoencoder.push_rate`): `rate` a frame, 0 where no window is pushed.
    fn setPushRate(networks: *FlowNetworks, rate: f32) void {
        switch (networks.*) {
            inline else => |*space| space.autoencoder.push_rate = rate,
        }
    }

    fn autoencoderBatch(networks: *const FlowNetworks) FlowBatchShape {
        return switch (networks.*) {
            inline else => |*space| space.autoencoderBatch(),
        };
    }

    fn trainAutoencoderStep(
        networks: *FlowNetworks,
        pipe: *z.Compute(zn_mlp),
        windows: []const TimescaledWindow,
    ) void {
        switch (networks.*) {
            inline else => |*space| space.trainAutoencoderStep(pipe, windows),
        }
    }

    fn readAutoencoderLoss(
        networks: *FlowNetworks,
        gpa: Allocator,
        pipe: *z.Compute(zn_mlp),
    ) !f32 {
        return switch (networks.*) {
            inline else => |*space| space.readAutoencoderLoss(gpa, pipe),
        };
    }

    fn autoencoderRateAt(networks: *const FlowNetworks, update: u32) f32 {
        return switch (networks.*) {
            inline else => |*space| space.autoencoderRateAt(update),
        };
    }

    fn autoencoderSteps(networks: *const FlowNetworks) u32 {
        return switch (networks.*) {
            inline else => |*space| space.autoencoderSteps(),
        };
    }

    fn setAutoencoderSteps(networks: *FlowNetworks, steps: u32) void {
        switch (networks.*) {
            inline else => |*space| space.setAutoencoderSteps(steps),
        }
    }

    fn uploadTimingFlow(
        networks: *FlowNetworks,
        gpa: Allocator,
        pipe: *z.Compute(zn_mlp),
    ) !void {
        switch (networks.*) {
            inline else => |*space| try space.uploadTimingFlow(gpa, pipe),
        }
    }

    fn flowBatch(networks: *const FlowNetworks) FlowBatchShape {
        return switch (networks.*) {
            inline else => |*space| space.flowBatch(),
        };
    }

    fn trainFlowStep(
        networks: *FlowNetworks,
        pipe: *z.Compute(zn_mlp),
        windows: []const TimescaledWindow,
    ) void {
        switch (networks.*) {
            inline else => |*space| space.trainFlowStep(pipe, windows),
        }
    }

    fn readFlowLoss(
        networks: *FlowNetworks,
        gpa: Allocator,
        pipe: *z.Compute(zn_mlp),
    ) !f32 {
        return switch (networks.*) {
            inline else => |*space| space.readFlowLoss(gpa, pipe),
        };
    }

    /// The learning rate the flow's last update was taken at, as the flow itself counts (`lastRate`).
    fn lastFlowRate(networks: *const FlowNetworks) f32 {
        return switch (networks.*) {
            inline else => |*space| space.lastFlowRate(),
        };
    }

    /// The flow goes on where an earlier start ended, `update` updates into its schedule (E9): its rate and its draws
    /// from there. After `uploadFlow`, which begins a schedule from nothing.
    fn goOnFrom(networks: *FlowNetworks, update: u32) void {
        switch (networks.*) {
            inline else => |*space| space.goOnFrom(update),
        }
    }

    fn flowSteps(networks: *const FlowNetworks) u32 {
        return switch (networks.*) {
            inline else => |*space| space.flowSteps(),
        };
    }

    fn setFlowSteps(networks: *FlowNetworks, steps: u32) void {
        switch (networks.*) {
            inline else => |*space| space.setFlowSteps(steps),
        }
    }

    fn flowParameterCount(networks: *const FlowNetworks) u32 {
        return switch (networks.*) {
            inline else => |*space| space.flowParameterCount(),
        };
    }

    fn makeSpace(
        networks: *FlowNetworks,
        gpa: Allocator,
        io: Io,
        folder: []const u8,
        pipe: *z.Compute(zn_mlp),
        examples: z.character_flow.FlowExamples,
        statistics: z.character_flow.PoseStatistics,
        parents: []const i32,
        projection: *const z.character_flow_kit.TakeProjection,
    ) !void {
        switch (networks.*) {
            inline else => |*space| {
                try space.makeSpace(gpa, io, folder, pipe, examples, statistics, parents, projection);
            },
        }
    }

    fn uploadFlow(
        networks: *FlowNetworks,
        gpa: Allocator,
        pipe: *z.Compute(zn_mlp),
        flow_goals: []const f32,
    ) !void {
        switch (networks.*) {
            inline else => |*space| try space.uploadFlow(gpa, pipe, flow_goals),
        }
    }

    fn readFlowFile(
        networks: *FlowNetworks,
        gpa: Allocator,
        io: Io,
        pipe: *z.Compute(zn_mlp),
        file_bytes: []const u8,
        path: []const u8,
    ) !void {
        switch (networks.*) {
            inline else => |*space| try space.readFlowFile(gpa, io, pipe, file_bytes, path),
        }
    }

    fn writeNetworks(
        networks: *const FlowNetworks,
        gpa: Allocator,
        io: Io,
        folder: []const u8,
        pipe: *z.Compute(zn_mlp),
    ) !void {
        switch (networks.*) {
            inline else => |*space| try space.writeNetworks(gpa, io, folder, pipe),
        }
    }

    fn rolloutShape(networks: *const FlowNetworks) z.character_flow_kit.RolloutShape {
        return switch (networks.*) {
            inline else => |*space| space.rolloutShape(),
        };
    }

    fn rolloutNoiseFloatsFor(networks: *const FlowNetworks, frame_count: u32) usize {
        return switch (networks.*) {
            inline else => |*space| space.rolloutNoiseFloatsFor(frame_count),
        };
    }

    fn drawRolloutNoise(
        networks: *const FlowNetworks,
        rollout_noise: z.character_flow_kit.RolloutNoise,
        random: Random,
        out_noise: []f32,
    ) void {
        switch (networks.*) {
            inline else => |*space| space.drawRolloutNoise(rollout_noise, random, out_noise),
        }
    }

    fn samplePoses(
        networks: *FlowNetworks,
        gpa: Allocator,
        pipe: *z.Compute(zn_mlp),
        start_poses: []const f32,
        goals: z.character_flow_kit.RolloutGoals,
        noise: []const f32,
        out_poses: []f32,
    ) !void {
        switch (networks.*) {
            inline else => |*space| try space.samplePoses(gpa, pipe, start_poses, goals, noise, out_poses),
        }
    }
};

// ---- Training the flow ----

/// THE FLOW's UPDATE TIMED before anything trains, so that the autoencoder can be given as many updates as the flow
/// will take (`trainAutoencoderForBudget`): the flow started on frames of no matter (`FlowNetworks.uploadTimingFlow`),
/// one update taken - its batch at its speeds encoded by the untrained autoencoder - and waited for (the pipelines'
/// first use), then `flow.flow_timing_updates` more, timed. Returns the milliseconds of one. The flow is started over
/// on its own frames before it trains (`FlowNetworks.uploadFlow`). Memory: scratch with `gpa`, freed before the
/// return.
fn timeFlowUpdate(
    gpa: Allocator,
    pipe: *z.Compute(zn_mlp),
    networks: *FlowNetworks,
    table: TrainingTable,
    flow: lab.FlowReference,
) !f64 {
    try networks.uploadTimingFlow(gpa, pipe);
    var batches: FlowBatches = try .init(gpa, table, networks.flowBatch());
    defer batches.deinit(gpa);
    batches.draw(flow);
    networks.trainFlowStep(pipe, batches.windows);
    _ = try networks.readFlowLoss(gpa, pipe);
    const started_ms: f64 = wgpu.nowMs();
    for (0..flow.flow_timing_updates) |_| {
        batches.draw(flow);
        networks.trainFlowStep(pipe, batches.windows);
    }
    _ = try networks.readFlowLoss(gpa, pipe);
    const elapsed_ms: f64 = wgpu.nowMs() - started_ms;
    return elapsed_ms / _f32(flow.flow_timing_updates);
}

/// A CHECKPOINT OF THE FLOW's TRAINING (`lab.FlowReference.checkpoint_minutes`): both networks kept as at the phase's
/// end (`FlowNetworks.writeNetworks`), then `record` beside them - the phase's minutes and where the flow's schedule
/// stands (`lab.FlowResume`, `lab.RunFile.flow_resume`) - in that order, each file written whole, so a record always
/// has its networks. What a start after this one ended resumes from (`readFlowResume`). Memory: scratch with `gpa`,
/// freed before the return.
fn writeFlowCheckpoint(
    gpa: Allocator,
    io: Io,
    folder: []const u8,
    pipe: *z.Compute(zn_mlp),
    networks: *const FlowNetworks,
    record: lab.FlowResume,
) !void {
    try networks.writeNetworks(gpa, io, folder, pipe);
    var text_buffer: [128]u8 = undefined;
    const text: []const u8 = record.text(&text_buffer);
    const path: []const u8 = try runFilePath(gpa, folder, .flow_resume);
    defer gpa.free(path);
    try writeWhole(gpa, io, path, text);
    say(io, "geno_trainer: the flow's checkpoint at {d:.0} minutes into the phase, update {d} of {d} ({s})", .{
        record.minutes,
        record.updates,
        record.planned,
        lab.RunFile.flow_resume.fileName(),
    });
}

/// THE FLOW's UPDATES PLANNED FROM THEIR TIME (E10, robotgpu_plan.md F16): the `update` updates taken, and as many more
/// as the phase's time left holds - `budget_ms` from `phase_started_ms`, at `now_ms` - at `update_ms` each; the updates
/// taken alone once no time is left. A phase given hours, not a count, fixes its count from updates timed before
/// anything trains (`timeFlowUpdate`, `trainAutoencoderForBudget`), and that time is not the training's - the ninth
/// night's flow was timed at 61 ms and ran at 94, its curve points and checkpoints beside it; the eighth night's
/// autoencoders at 2 to 2.7 times their cost - so the flow sets its count again at each progress line, `update_ms` the
/// mean time its own updates have taken (`trainFlowUpdates`).
fn plannedFlowUpdates(
    update: u32,
    update_ms: f64,
    phase_started_ms: f64,
    budget_ms: f64,
    now_ms: f64,
) u32 {
    const remaining_ms: f64 = @max(budget_ms - (now_ms - phase_started_ms), 0);
    // At most a billion: the count stays a u32 whatever the budget.
    const more_share: f64 = @min(remaining_ms / @max(update_ms, 1.0e-3), 1.0e9);
    const more_updates: u32 = @floor(more_share);
    return update + more_updates;
}

/// THE FLOW's UPDATES FOR A START AFTER ONE ENDED, ITS SCHEDULE KEPT (E9; `lab.FlowResume.hasSchedule`): the count its
/// rate falls to zero over - the record's update alone where its schedule was done (the phase's last checkpoint, at
/// its count or at a stop); the record's own count where the recipe counts its updates (`lab.FlowReference.updates`);
/// else the record's updates and as many more as the phase's time left holds at `flow_update_ms` each (the phase begun
/// at `phase_started_ms`, the starts before this one included) - none more once no time is left. The flow goes on
/// from the record's update (`trainFlowUpdates`), so its rate is where its schedule stood, not at its peak again
/// (robotgpu_plan.md F15).
fn resumedFlowUpdates(
    io: Io,
    flow: lab.FlowReference,
    resumed: lab.FlowResume,
    flow_update_ms: f64,
    phase_started_ms: f64,
) u32 {
    const is_done: bool = resumed.updates >= resumed.planned;
    if (is_done) {
        say(io, "geno_trainer: the flow's schedule was done before this start - update {d}; none more", .{
            resumed.updates,
        });
        return resumed.updates;
    }
    const is_counted: bool = flow.updates > 0;
    const budget_ms: f64 = 3600.0 * 1000.0 * flow.hours;
    const planned: u32 = if (is_counted)
        resumed.planned
    else
        plannedFlowUpdates(resumed.updates, flow_update_ms, phase_started_ms, budget_ms, wgpu.nowMs());
    say(io, "geno_trainer: the flow goes on from update {d} of {d} - its rate where its schedule stood", .{
        resumed.updates,
        planned,
    });
    return planned;
}

/// THE AUTOENCODER TRAINED FOR ITS SHARE OF THE PHASE (`lab.FlowReference.hours`, the phase begun at
/// `phase_started_ms`): update after update on `pipe`, each batch drawn on the host under its seed. Its first
/// `timing_updates` are timed, and the count of updates both networks take then fixed - the reference's two networks
/// take as many steps each - so that the autoencoder's and the flow's, at `flow_update_ms` each, end with the budget:
///
///     N = (the time left + the timed updates' time) / (an autoencoder's update + a flow's update)
///
/// at least the updates already taken - or, for a phase counted by its recipe (`lab.FlowReference.updates`), that
/// count, timed for nothing. The rate's schedule is linear to zero over N. A line of the autoencoder's log
/// every `log_every_updates` (`RunFile.autoencoder_log`), and its progress on the console every `progress_minutes`
/// (`ProgressLines`). The autoencoder is the space's (`FlowNetworks`): the pose autoencoder on pairs, or the chunk
/// autoencoder on windows of a chunk. Returns N - or, where the run's stop file (`RunFile.stop`) appeared at a log
/// line, the updates taken until then (E14). Memory: scratch with `gpa`, freed before the return.
fn trainAutoencoderForBudget(
    gpa: Allocator,
    io: Io,
    folder: []const u8,
    pipe: *z.Compute(zn_mlp),
    networks: *FlowNetworks,
    table: TrainingTable,
    flow: lab.FlowReference,
    flow_update_ms: f64,
    phase_started_ms: f64,
) !u32 {
    const budget_ms: f64 = 3600.0 * 1000.0 * flow.hours;
    const started_ms: f64 = wgpu.nowMs();
    var batches: FlowBatches = try .init(gpa, table, networks.autoencoderBatch());
    defer batches.deinit(gpa);
    var log_file: FlowLogFile = try .init(gpa, io, folder, .autoencoder_log, lab.FlowLog.header, false);
    defer log_file.deinit(gpa);
    const timing_updates: u32 = flow.timing_updates;
    var planned_updates: u32 = @max(networks.autoencoderSteps(), timing_updates);
    // A phase counted by its recipe (`lab.FlowReference.updates`) plans its updates now, and times none for a plan.
    const is_counted: bool = flow.updates > 0;
    if (is_counted) {
        planned_updates = flow.updates;
        networks.setAutoencoderSteps(planned_updates);
        say(io, "geno_trainer: the autoencoder and the flow - {d} updates each, counted", .{planned_updates});
    }
    var progress: ProgressLines = .init(flow.progress_minutes, started_ms);
    var update: u32 = 0;
    while (update < planned_updates) {
        batches.draw(flow);
        networks.trainAutoencoderStep(pipe, batches.windows);
        update += 1;
        const is_timed_end: bool = update == timing_updates and !is_counted;
        const is_log_line: bool = update % flow.log_every_updates == 0 or update == planned_updates;
        if (!is_timed_end and !is_log_line) {
            continue;
        }
        // The loss read back: the device has finished every update recorded so far.
        const loss: f32 = try networks.readAutoencoderLoss(gpa, pipe);
        const now_ms: f64 = wgpu.nowMs();
        if (is_timed_end) {
            const timed_ms: f64 = now_ms - started_ms;
            const update_ms: f64 = timed_ms / _f32(timing_updates);
            const remaining_ms: f64 = @max(budget_ms - (now_ms - phase_started_ms), 0);
            // At most a billion: the count stays a u32 whatever the budget.
            const both_share: f64 = @min((remaining_ms + timed_ms) / (update_ms + flow_update_ms), 1.0e9);
            const both_updates: u32 = @floor(both_share);
            planned_updates = @max(both_updates, timing_updates);
            networks.setAutoencoderSteps(planned_updates);
            say(io, "geno_trainer: the autoencoder - {d:.1} ms an update, the flow {d:.1}; {d} updates each in " ++
                "{d:.2} h", .{
                update_ms,
                flow_update_ms,
                planned_updates,
                flow.hours,
            });
        }
        if (is_log_line) {
            const rate: f32 = networks.autoencoderRateAt(update);
            try log_file.addLine(gpa, io, update, now_ms - phase_started_ms, loss, rate);
        }
        if (progress.isDue(now_ms)) {
            const phase_minutes: f64 = (now_ms - phase_started_ms) / 60000.0;
            say(io, "geno_trainer: the autoencoder - update {d} of {d}, {d:.0} minutes into the phase, the loss " ++
                "{d:.5}", .{
                update,
                planned_updates,
                phase_minutes,
                loss,
            });
        }
        // A STOP ASKED (`RunFile.stop`, E14) ends the autoencoder at this update; the flow then takes as many, the
        // phase's rule, and ends at its own first look at the stop.
        const is_stop_asked: bool = is_log_line and try isStopAsked(gpa, io, folder);
        if (is_stop_asked) {
            say(io, "geno_trainer: the autoencoder stopped by its stop file - update {d} of {d}", .{
                update,
                planned_updates,
            });
            planned_updates = update;
            break;
        }
    }
    const total_minutes: f64 = (wgpu.nowMs() - started_ms) / 60000.0;
    say(io, "geno_trainer: the autoencoder trained - {d} updates in {d:.1} minutes", .{ update, total_minutes });
    return planned_updates;
}

/// THE FLOW's UPDATES WHEN NOTHING TRAINS BEFORE IT - its latent the poses' weighted principal axes
/// (`character_flow_kit.AutoencoderKind.weighted_pca`), solved, not trained: as many updates as the rest of the phase
/// holds at `flow_update_ms` each (`timeFlowUpdate`), one at least - or the recipe's count
/// (`lab.FlowReference.updates`). The rate's schedule is linear to zero over them.
fn flowUpdatesForBudget(
    io: Io,
    flow: lab.FlowReference,
    flow_update_ms: f64,
    phase_started_ms: f64,
) u32 {
    if (flow.updates > 0) {
        say(io, "geno_trainer: no autoencoder to train - the flow {d} updates, counted", .{flow.updates});
        return flow.updates;
    }
    const budget_ms: f64 = 3600.0 * 1000.0 * flow.hours;
    const remaining_ms: f64 = @max(budget_ms - (wgpu.nowMs() - phase_started_ms), 0);
    // At most a billion: the count stays a u32 whatever the budget.
    const update_share: f64 = @min(remaining_ms / flow_update_ms, 1.0e9);
    const fitting_updates: u32 = @floor(update_share);
    const updates: u32 = @max(fitting_updates, 1);
    say(io, "geno_trainer: no autoencoder to train - the flow {d:.1} ms an update, {d} updates in {d:.2} h", .{
        flow_update_ms,
        updates,
        flow.hours,
    });
    return updates;
}

/// One line of the flow's measures (`lab.FlowMeasuresLog`) onto `lines`: the motion's name, how it was shown (its
/// smoothing, its feet locked or not), its frames, and `measures` read as means.
fn appendMeasuresLine(
    gpa: Allocator,
    lines: *ArrayList(u8),
    motion_name: []const u8,
    display: z.character_flow_kit.PoseDisplay,
    frames: usize,
    measures: z.character_flow.MotionMeasures,
) !void {
    const feet_locked: u32 = @intFromBool(display.feet != null);
    const line: []u8 = try allocPrint(gpa, "{s},{d:.2},{d},{d},{d:.4},{d:.3},{d:.4},{d:.3},{d:.3},{d:.4},{d:.3}\n", .{
        motion_name,
        display.smoothing,
        feet_locked,
        frames,
        measures.footSlipCentimetres(),
        measures.contactShare(),
        measures.jitterCentimetres(),
        measures.lowest_hips,
        measures.highest_hips,
        measures.heightSlipCentimetres(),
        measures.heightPlantedShare(),
    });
    defer gpa.free(line);
    try lines.appendSlice(gpa, line);
}

/// What the flow's quality curve measures with (`FlowCurve`), borrowed from the phase, which outlives it: the
/// autoencoder that decodes the samples, the pose's statistics, the prepared skeleton's parents and its toes, the
/// takes' projection the branches are read in and the frames a clip must hold to count.
const CurveInstruments = struct {
    statistics: *const z.character_flow.PoseStatistics,
    parents: []const i32,
    toe_bones: [2]usize,
    projection: *const z.character_flow_kit.TakeProjection,
    hold_frames: usize,
};

/// THE ROLLOUTS THAT LEFT THE TAKES (robotgpu_plan.md E8): of a batch's rollouts - `poses`, [frame][rollout][number] -
/// how many hold a frame that is no pose (`character_flow_kit.soundFrameCount`), and the earliest such frame. Each is
/// decoded to there and held (`character_flow_kit.decodePoseRollout`); the batch says so once, where it is read
/// (`sayIfAny`), and its tables are written as ever.
const DivergedRollouts = struct {
    count: usize = 0,
    earliest_frame: usize = 0,

    fn ofBatch(
        statistics: z.character_flow.PoseStatistics,
        poses: []const f32,
        rollout_count: usize,
    ) DivergedRollouts {
        const pose_width: usize = statistics.layout.width();
        const frame_count: usize = poses.len / (rollout_count * pose_width);
        var diverged: DivergedRollouts = .{ .earliest_frame = frame_count };
        for (0..rollout_count) |rollout| {
            const sound_frames: usize = z.character_flow_kit.soundFrameCount(statistics, poses, rollout_count, rollout);
            const has_left_the_takes: bool = sound_frames < frame_count;
            if (has_left_the_takes) {
                diverged.count += 1;
                diverged.earliest_frame = @min(diverged.earliest_frame, sound_frames);
            }
        }
        return diverged;
    }

    /// The batch's line on the console where any of its rollouts left the takes - `what` names the batch.
    fn sayIfAny(
        diverged: DivergedRollouts,
        io: Io,
        what: []const u8,
        rollout_count: usize,
        frame_seconds: f32,
    ) void {
        if (diverged.count == 0) {
            return;
        }
        // An f32 widens to f64 by itself; `float64` takes integers only.
        const seconds_per_frame: f64 = frame_seconds;
        const earliest_seconds: f64 = _f64(diverged.earliest_frame) * seconds_per_frame;
        say(io, "geno_trainer: {s} - {d} of {d} rollouts left the takes, the first at {d:.2} s: each is decoded to " ++
            "its last pose that holds and held there", .{ what, diverged.count, rollout_count, earliest_seconds });
    }
};

/// THE FLOW's QUALITY CURVE AS IT TRAINS (`lab.FlowReference.curve_minutes`, `lab.FlowCurveLog`): the same rollouts -
/// their starts and noise drawn once, under the seed after the rollouts' own - sampled on the device every so many
/// minutes of the phase and at its end, `curve_seconds` long, as poses (`FlowNetworks.samplePoses`), measured raw
/// (`MotionMeasures`) and their branches between the clips counted: what each half hour of the flow's training buys,
/// on rollouts that change with nothing but the flow. Memory: every slice with the `gpa` given to `init`, freed by
/// `deinit`.
const FlowCurve = struct {
    every_ms: f64,
    next_ms: f64,
    frame_count: u32,
    rollout_count: u32,
    frame_seconds: f32,
    starts: []f32,
    noise: []f32,
    poses: []f32,
    labels: []u8,
    steps: []f32,
    log_file: FlowLogFile,
    instruments: CurveInstruments,

    /// The curve of `flow`'s phase into `folder`: its rollouts' starts frames of the takes (`examples`, normalised
    /// poses) and their noise for the space of `networks`, drawn now. None where the recipe draws no curve.
    fn init(
        gpa: Allocator,
        io: Io,
        folder: []const u8,
        flow: lab.FlowReference,
        networks: *const FlowNetworks,
        examples: z.character_flow.FlowExamples,
        instruments: CurveInstruments,
        keeps_written: bool,
    ) !?FlowCurve {
        if (flow.curve_minutes <= 0) {
            return null;
        }
        const frame_seconds: f32 = instruments.statistics.frame_seconds;
        const rollout_shape: z.character_flow_kit.RolloutShape = networks.rolloutShape();
        const rollout_count: u32 = rollout_shape.rollouts;
        const wanted_frames: u32 = @round(flow.curve_seconds / frame_seconds);
        const frame_count: u32 = clamp(wanted_frames, 2, rollout_shape.frames);
        const pose_width: usize = instruments.statistics.layout.width();
        const starts: []f32 = try gpa.alloc(f32, @as(usize, rollout_count) * pose_width);
        errdefer gpa.free(starts);
        const noise: []f32 = try gpa.alloc(f32, networks.rolloutNoiseFloatsFor(frame_count));
        errdefer gpa.free(noise);
        const poses: []f32 = try gpa.alloc(f32, @as(usize, frame_count) * rollout_count * pose_width);
        errdefer gpa.free(poses);
        const labels: []u8 = try gpa.alloc(u8, @as(usize, frame_count) * rollout_count);
        errdefer gpa.free(labels);
        const steps: []f32 = try gpa.alloc(f32, @as(usize, frame_count) * rollout_count);
        errdefer gpa.free(steps);
        var generator: Random.DefaultPrng = .init(flow.rollout_seed +% 1);
        const random: Random = generator.random();
        for (0..rollout_count) |rollout| {
            const start_row: usize = random.uintLessThan(usize, examples.frame_count);
            @memcpy(starts[rollout * pose_width ..][0..pose_width], examples.rowOf(start_row));
        }
        networks.drawRolloutNoise(flow.noise, random, noise);
        const header: []const u8 = lab.FlowCurveLog.header;
        var log_file: FlowLogFile = try .init(gpa, io, folder, .flow_curve, header, keeps_written);
        errdefer log_file.deinit(gpa);
        const every_ms: f64 = 60.0 * 1000.0 * flow.curve_minutes;
        const curve: FlowCurve = .{
            .every_ms = every_ms,
            .next_ms = every_ms,
            .frame_count = frame_count,
            .rollout_count = rollout_count,
            .frame_seconds = frame_seconds,
            .starts = starts,
            .noise = noise,
            .poses = poses,
            .labels = labels,
            .steps = steps,
            .log_file = log_file,
            .instruments = instruments,
        };
        return curve;
    }

    fn deinit(curve: *FlowCurve, gpa: Allocator) void {
        curve.log_file.deinit(gpa);
        gpa.free(curve.steps);
        gpa.free(curve.labels);
        gpa.free(curve.poses);
        gpa.free(curve.noise);
        gpa.free(curve.starts);
        curve.* = undefined;
    }

    /// Whether a point is due at `elapsed_ms` of the phase - or the phase's last update, `is_last`, has come.
    fn isDue(curve: FlowCurve, elapsed_ms: f64, is_last: bool) bool {
        return is_last or elapsed_ms >= curve.next_ms;
    }

    /// ONE POINT of the curve, after update `update` at `elapsed_ms` of the phase: the rollouts sampled on `pipe` as
    /// poses (`FlowNetworks.samplePoses`, their first frames alone), each made a motion raw and measured; a line of
    /// the log, and the next point a period on.
    fn measure(
        curve: *FlowCurve,
        gpa: Allocator,
        io: Io,
        pipe: *z.Compute(zn_mlp),
        networks: *FlowNetworks,
        update: u32,
        elapsed_ms: f64,
    ) !void {
        const instruments: CurveInstruments = curve.instruments;
        // The curve's rollouts free, as the phase's own: what the flow does unasked, point after point.
        const free_goals: []f32 = try freeRolloutGoals(gpa, curve.rollout_count);
        defer gpa.free(free_goals);
        const goals: z.character_flow_kit.RolloutGoals = .{ .starts = free_goals };
        try networks.samplePoses(gpa, pipe, curve.starts, goals, curve.noise, curve.poses);
        const statistics: z.character_flow.PoseStatistics = instruments.statistics.*;
        const bone_count: usize = statistics.layout.bone_count;
        // A rollout that left the takes is measured to where it left and held there - said, never a crash mid-phase.
        const diverged: DivergedRollouts = .ofBatch(statistics, curve.poses, curve.rollout_count);
        var what_buffer: [64]u8 = undefined;
        const what: []const u8 = try bufPrint(&what_buffer, "the curve at update {d}", .{update});
        diverged.sayIfAny(io, what, curve.rollout_count, curve.frame_seconds);
        var measures: z.character_flow.MotionMeasures = .{};
        for (0..curve.rollout_count) |rollout| {
            var motion: z.character_flow.Motion = try .init(gpa, bone_count, curve.frame_count, curve.frame_seconds);
            defer motion.deinit(gpa);
            const raw: z.character_flow_kit.PoseDisplay = .{};
            const rollouts: usize = curve.rollout_count;
            _ = try z.character_flow_kit.decodePoseRollout(
                gpa,
                statistics,
                curve.poses,
                rollouts,
                rollout,
                raw,
                &motion,
            );
            try measures.addMotion(gpa, motion, instruments.parents, instruments.toe_bones);
        }
        // The branches between the clips, and how far the rollouts stray from the takes.
        const projection: *const z.character_flow_kit.TakeProjection = instruments.projection;
        try projection.labelRollouts(gpa, curve.poses, curve.rollout_count, curve.labels, curve.steps);
        const frame_count: usize = curve.frame_count;
        var switches: usize = 0;
        for (0..curve.rollout_count) |rollout| {
            const rollout_labels: []const u8 = curve.labels[rollout * frame_count ..][0..frame_count];
            switches += z.character_flow.countSwitches(rollout_labels, instruments.hold_frames);
        }
        var steps_sum: f64 = 0;
        for (curve.steps) |frame_steps| {
            steps_sum += frame_steps;
        }
        const novelty: f64 = steps_sum / _f64(@max(curve.steps.len, 1));
        const rollouts_minutes: f64 = _f64(curve.rollout_count * frame_count) * curve.frame_seconds / 60.0;
        const minutes: f64 = elapsed_ms / 60000.0;
        const line: []u8 = try allocPrint(gpa, "{d},{d:.2},{d:.4},{d:.3},{d:.4},{d:.3},{d:.3},{d:.2},{d:.2}\n", .{
            update,
            minutes,
            measures.footSlipCentimetres(),
            measures.contactShare(),
            measures.jitterCentimetres(),
            measures.lowest_hips,
            measures.highest_hips,
            _f64(switches) / rollouts_minutes,
            novelty,
        });
        defer gpa.free(line);
        try curve.log_file.appendLine(gpa, io, line);
        while (curve.next_ms <= elapsed_ms) {
            curve.next_ms += curve.every_ms;
        }
    }
};

/// THE FLOW TRAINED, from update `first_update` - 0, or where a start before this one left its schedule (E9,
/// `resumedFlowUpdates`) - to the flow's `training_steps` on `pipe` (`FlowNetworks.flowSteps`): the count the
/// autoencoder's timing fixed (`trainAutoencoderForBudget`), set again at every progress line where the phase was
/// given hours (`plannedFlowUpdates`, E10). Each batch drawn on the host under the network's seed, the rate linear to
/// zero over the count. A line of the flow's log every `log_every_updates` (`RunFile.flow_log`), the
/// phase's minutes from `phase_started_ms` - its lines from the starts before kept where `keeps_logs`; at those lines,
/// once its period has passed and at the last update, a point of the quality curve where there is one (`curve`), the
/// progress on the console (`ProgressLines`), and both networks written as a checkpoint every `checkpoint_minutes`
/// (`writeFlowCheckpoint`). The run's stop file (`RunFile.stop`) is looked for at every log line, and ends the updates
/// there (E14). Returns the update reached. Memory: scratch with `gpa`, freed before the return.
fn trainFlowUpdates(
    gpa: Allocator,
    io: Io,
    folder: []const u8,
    pipe: *z.Compute(zn_mlp),
    networks: *FlowNetworks,
    table: TrainingTable,
    flow: lab.FlowReference,
    phase_started_ms: f64,
    curve: ?*FlowCurve,
    keeps_logs: bool,
    first_update: u32,
) !u32 {
    const started_ms: f64 = wgpu.nowMs();
    var batches: FlowBatches = try .init(gpa, table, networks.flowBatch());
    defer batches.deinit(gpa);
    var log_file: FlowLogFile = try .init(gpa, io, folder, .flow_log, lab.FlowLog.header, keeps_logs);
    defer log_file.deinit(gpa);
    var planned_updates: u32 = networks.flowSteps();
    // A phase given hours, not a count (`lab.FlowReference.updates`), re-plans its count as it goes (E10).
    const is_timed: bool = flow.updates == 0;
    const budget_ms: f64 = 3600.0 * 1000.0 * flow.hours;
    var progress: ProgressLines = .init(flow.progress_minutes, started_ms);
    var checkpoints: ProgressLines = .init(flow.checkpoint_minutes, started_ms);
    var update: u32 = first_update;
    while (update < planned_updates) {
        batches.draw(flow);
        networks.trainFlowStep(pipe, batches.windows);
        update += 1;
        const is_log_line: bool = update % flow.log_every_updates == 0 or update == planned_updates;
        if (!is_log_line) {
            continue;
        }
        const loss: f32 = try networks.readFlowLoss(gpa, pipe);
        const rate: f32 = networks.lastFlowRate();
        const now_ms: f64 = wgpu.nowMs();
        const elapsed_ms: f64 = now_ms - phase_started_ms;
        try log_file.addLine(gpa, io, update, elapsed_ms, loss, rate);
        // The progress on the console, that a queue watching the trainer hears it at work - and a timed phase's count
        // set again from the time its updates have taken (`plannedFlowUpdates`), the rate's schedule with it.
        if (progress.isDue(now_ms)) {
            if (is_timed) {
                const taken_here: u32 = update - first_update;
                const update_ms: f64 = (now_ms - started_ms) / _f64(@max(taken_here, 1));
                planned_updates = plannedFlowUpdates(update, update_ms, phase_started_ms, budget_ms, now_ms);
                networks.setFlowSteps(planned_updates);
            }
            say(io, "geno_trainer: the flow - update {d} of {d}, {d:.0} minutes into the phase, the loss {d:.5}", .{
                update,
                planned_updates,
                elapsed_ms / 60000.0,
                loss,
            });
        }
        // A STOP ASKED (`RunFile.stop`: a person's, or the queue's at its deadline) ends the training at this update,
        // its curve's last point taken: the phase then keeps both networks and samples what they learned (E14).
        const is_stop_asked: bool = try isStopAsked(gpa, io, folder);
        const is_last: bool = update == planned_updates or is_stop_asked;
        // A checkpoint, that a start after this one ends resumes from it.
        if (checkpoints.isDue(now_ms) and !is_last) {
            const phase_minutes: f32 = @floatCast(elapsed_ms / 60000.0);
            const record: lab.FlowResume = .{ .minutes = phase_minutes, .updates = update, .planned = planned_updates };
            try writeFlowCheckpoint(gpa, io, folder, pipe, networks, record);
        }
        // The quality curve's point, when one is due: the device is idle, the loss just read.
        if (curve) |flow_curve| {
            if (flow_curve.isDue(elapsed_ms, is_last)) {
                try flow_curve.measure(gpa, io, pipe, networks, update, elapsed_ms);
            }
        }
        if (is_stop_asked) {
            say(io, "geno_trainer: the flow stopped by its stop file - update {d} of {d}, {d:.0} minutes into the " ++
                "phase; its networks kept and sampled as they are", .{
                update,
                planned_updates,
                elapsed_ms / 60000.0,
            });
            break;
        }
    }
    const total_minutes: f64 = (wgpu.nowMs() - started_ms) / 60000.0;
    const updates_here: u32 = update - first_update;
    say(io, "geno_trainer: the flow trained - {d} updates in {d:.1} minutes", .{ updates_here, total_minutes });
    return update;
}

// ---- The flow's views and its clips' audit ----

/// How the flow's views are made (`writeFlowViews`): the principal axes the branches are labelled in, the time a clip
/// must hold to count as a branch, the distance from every take frame past which a frame has strayed from the takes -
/// in the takes' steps, past the furthest the minute's clips stand from one another at their closest (2.6) - and the
/// pictures' drawing.
const FlowViewSettings = struct {
    label_axes: usize = 32,
    hold_seconds: f32 = 0.5,
    stray_steps: f32 = 3,
    picture: z.character_flow.PictureStyle = .{},

    /// The frames a clip must hold, at a frame of `frame_seconds`: one at least.
    fn holdFrames(settings: FlowViewSettings, frame_seconds: f32) usize {
        const rounded_hold_frames: usize = @round(settings.hold_seconds / frame_seconds);
        return @max(rounded_hold_frames, 1);
    }
};

/// The minute's four clips as the flow's views name and colour them, in the takes' order (`geno.minute_cuts`), and
/// the frames that stray from the takes (`FlowViewSettings.stray_steps`) as the pictures name and colour them.
const FlowClipNames = struct {
    names: [4][]const u8 = .{ "dance", "get-up", "walk", "run" },
    colours: [4][]const u8 = .{ "#c0392b", "#d68910", "#1e8449", "#2471a3" },
    strayed_name: []const u8 = "away from the takes",
    strayed_colour: []const u8 = "#7f8c8d",
    /// The get-up's place among the names: the get-up database's takes are named so.
    getup_label: u8 = 1,
};

/// Every take frame's clip, in the examples' order (`FlowExamples`: range after range): a minute's take is its clip,
/// a take of the get-up database a get-up and so is a fall carried into a rise (`FlowTakes.isFall`), a mirror image
/// its take's (`FlowTakes.takeOf`). Memory: with `gpa`, the caller's.
fn flowTakeLabels(gpa: Allocator, takes: *const FlowTakes, frame_count: usize) ![]u8 {
    const names: FlowClipNames = .{};
    const take_labels: []u8 = try gpa.alloc(u8, frame_count);
    var label_at: usize = 0;
    for (takes.ranges, 0..) |range, range_index| {
        const take: usize = takes.takeOf(range_index);
        const label: u8 = if (take < FlowTakes.minute_count) @intCast(take) else names.getup_label;
        @memset(take_labels[label_at..][0..range.count], label);
        label_at += range.count;
    }
    assertf(label_at == frame_count, @src(), "{d} frames labelled of {d}", .{ label_at, frame_count });
    return take_labels;
}

/// A way of showing the rollouts that the views measure (`writeFlowViews`): its name in `flow_display.csv`, and the
/// display.
const NamedDisplay = struct {
    name: []const u8,
    display: z.character_flow_kit.PoseDisplay,
};

/// A clip's audit and its feet by the judge's rule (`auditFlowClips`), summed over several clips
/// (`lab.ClipAuditSums`), and a clip's feet added to them (`lab.addClipFeet`).
const ClipAuditSums = lab.ClipAuditSums;
const addClipFeet = lab.addClipFeet;

/// THE ROLLOUTS AS CLIPS ON GENO (`lab.FlowClipsLog`): each of the minute's own clips and their mirror images, then
/// each rollout copied onto Geno (`rollout_clips`), audited (`dance.auditClip`: the inverse kinematics' fit, the
/// joints' ranges, sign flips, jumps) and its feet measured by the judge's rule (`addClipFeet`) - whether the
/// generated references are as trackable, in principle, as the motion capture; written into `folder` and said.
/// Memory: scratch with `gpa`, freed before the return.
fn auditFlowClips(
    gpa: Allocator,
    io: Io,
    folder: []const u8,
    body: *const GenoBody,
    rollout_clips: []const dance.Clip,
) !void {
    const model: *const rbt.Model = &body.imported.model;
    var d: rbt.Data = try .init(gpa, model);
    defer d.deinit();
    var state: track.State = try .init(gpa, model.body_count);
    defer state.deinit(gpa);
    const feet: []bool = try track.contactExemptMask(
        gpa,
        model.body_count,
        geno.tracking_task.contact_exempt,
        body.imported.names,
    );
    defer gpa.free(feet);
    const rule: track.QualityRule = .{};
    var lines: ArrayList(u8) = .empty;
    defer lines.deinit(gpa);
    try lines.appendSlice(gpa, lab.FlowClipsLog.header);
    // The minute's own clips, then their mirror images.
    const names: FlowClipNames = .{};
    const own_clips: [4]*const dance.Clip = .{ &body.clip, &body.getup_clip, &body.walk_clip, &body.run_clip };
    var clips_sums: ClipAuditSums = .{};
    for (0..2) |mirror| {
        for (own_clips, &body.mirrored_clips, names.names) |own_clip, *mirrored_clip, name| {
            const clip: *const dance.Clip = if (mirror == 0) own_clip else mirrored_clip;
            var sums: ClipAuditSums = .{};
            sums.addAudit(dance.auditClip(model, clip));
            addClipFeet(&sums, model, &d, &state, clip, feet, rule);
            var name_buffer: [32]u8 = undefined;
            const suffix: []const u8 = if (mirror == 0) "" else "_mirror";
            const clip_name: []const u8 = try bufPrint(&name_buffer, "{s}{s}", .{ name, suffix });
            try sums.appendLine(gpa, &lines, clip_name);
            clips_sums.addSums(sums);
        }
    }
    // The rollouts.
    var rollouts_sums: ClipAuditSums = .{};
    for (rollout_clips, 0..) |*clip, index| {
        var sums: ClipAuditSums = .{};
        sums.addAudit(dance.auditClip(model, clip));
        addClipFeet(&sums, model, &d, &state, clip, feet, rule);
        var name_buffer: [32]u8 = undefined;
        const rollout_name: []const u8 = try bufPrint(&name_buffer, "rollout_{d:0>2}", .{index});
        try sums.appendLine(gpa, &lines, rollout_name);
        rollouts_sums.addSums(sums);
    }
    try clips_sums.appendLine(gpa, &lines, "clips");
    try rollouts_sums.appendLine(gpa, &lines, "rollouts");
    const path: []const u8 = try runFilePath(gpa, folder, .flow_clips);
    defer gpa.free(path);
    try writeWhole(gpa, io, path, lines.items);
    const centimetres: f64 = 100;
    say(io, "geno_trainer: the rollouts on Geno - the inverse kinematics within {d:.2} cm (the clips' {d:.2}), " ++
        "the feet slipping {d:.1} cm/s (the clips' {d:.1}), {d} frames out of a joint's range (the clips' {d}) " ++
        "({s})", .{
        centimetres * rollouts_sums.residual_sum / _f64(@max(rollouts_sums.frames, 1)),
        centimetres * clips_sums.residual_sum / _f64(@max(clips_sums.frames, 1)),
        centimetres * rollouts_sums.slip_speed_sum / _f64(@max(rollouts_sums.feet_down, 1)),
        centimetres * clips_sums.slip_speed_sum / _f64(@max(clips_sums.feet_down, 1)),
        rollouts_sums.range_excess_frames,
        clips_sums.range_excess_frames,
        lab.RunFile.flow_clips.fileName(),
    });
}

/// THE AUDIT A BAKED GET-UP PASSES TO BE A WAY (`lab.GetUpAudit`), its bars the minute's own clips' (`ownClipsAudit`).
const GetUpAudit = lab.GetUpAudit;

/// THE AUDIT's BARS FOR A RUN's GET-UPS (`lab.GetUpAudit.ofClips`): each measure's worst over the minute's own clips on
/// `body` and their mirror images, times `slack` - motion capture the tracker follows, so a get-up within them is as
/// trackable, by these measures, as the takes. Scratch from `gpa`, freed before the return.
fn ownClipsAudit(gpa: Allocator, body: *const GenoBody, slack: f32) !GetUpAudit {
    const own_clips: [4]*const dance.Clip = .{ &body.clip, &body.getup_clip, &body.walk_clip, &body.run_clip };
    var audited_clips: [2 * own_clips.len]*const dance.Clip = undefined;
    for (own_clips, &body.mirrored_clips, 0..) |own_clip, *mirrored_clip, index| {
        audited_clips[index] = own_clip;
        audited_clips[own_clips.len + index] = mirrored_clip;
    }
    return GetUpAudit.ofClips(gpa, &body.imported, &audited_clips, slack);
}

/// THE RAW ROLLOUTS KEPT (`lab.FlowRollouts`, `RunFile.flow_rollouts`): written into `folder`, for any display to be
/// re-run on them after the night (`--flow-views`). Memory: the file's bytes with `gpa`, freed before the return.
fn writeFlowRollouts(
    gpa: Allocator,
    io: Io,
    folder: []const u8,
    rollouts: lab.FlowRollouts,
) !void {
    const bytes: []u8 = try rollouts.encode(gpa);
    defer gpa.free(bytes);
    const path: []const u8 = try runFilePath(gpa, folder, .flow_rollouts);
    defer gpa.free(path);
    try writeWhole(gpa, io, path, bytes);
}

/// THE FLOW's VIEWS of its raw rollouts `rollouts`, written into `folder`:
///
///   the displays    every rollout shown each way the display can - raw; smoothed; the reference's feet, locked on the
///                   bind pose's floor; the lock released at 20 cm instead of 1; the floor where the takes' planted
///                   toes stand (`character_flow.plantedToeHeight`); both - each measured over every rollout
///                   (`lab.FlowDisplayLog`): the display's open questions, answered on the night's own rollouts
///   the branches    every frame labelled with the clip of its nearest take frame (`TakeProjection.labelRollouts`),
///                   each rollout's switches counted - a clip held `hold_seconds` to count - its frames' shares of
///                   the clips, and its novelty: its frames' distance from the nearest take frame, in the takes'
///                   steps, and the share past `stray_steps` (`lab.FlowBranchesLog`); and the branch graph - the
///                   switches clip to clip and the distance from the takes where they happen, beside how close the
///                   takes of the two clips ever come (`lab.FlowTransitionsLog`)
///   the pictures    each rollout as the tracker gets it, drawn coloured by clip (`flow_rollout_NN.svg`,
///                   `character_flow.pictureOfMotion`)
///
/// `takes`, `statistics` and `projection` the phase's own (`flowTakeLabels`, `TakeProjection.ofTakes`). What the
/// phase writes at its end, and what `--flow-views` writes again from a run's kept rollouts. Scratch from `gpa`, freed
/// before the return.
fn writeFlowViews(
    gpa: Allocator,
    io: Io,
    folder: []const u8,
    takes: *const FlowTakes,
    statistics: z.character_flow.PoseStatistics,
    projection: *const z.character_flow_kit.TakeProjection,
    rollouts: lab.FlowRollouts,
    flow: lab.FlowReference,
    settings: FlowViewSettings,
) !void {
    const skeleton: z.character_flow.Skeleton = takes.prepared[0].skeleton;
    const parents: []const i32 = skeleton.parents;
    const toe_bones: [2]usize = try z.character_flow.contactBones(skeleton, .{});
    const bone_count: usize = statistics.layout.bone_count;
    const rollout_count: usize = rollouts.rollouts;
    const frame_count: usize = rollouts.frames;
    const frame_seconds: f32 = rollouts.frame_seconds;
    // A rollout that left the takes is shown to where it left and held there: said once, for every view below.
    const diverged: DivergedRollouts = .ofBatch(statistics, rollouts.poses, rollout_count);
    diverged.sayIfAny(io, "the flow's views", rollout_count, frame_seconds);
    // The takes' own floor: their planted toes' median height.
    const take_motions: []z.character_flow.Motion = try gpa.alloc(z.character_flow.Motion, takes.ranges.len);
    defer gpa.free(take_motions);
    var motions_made: usize = 0;
    defer for (take_motions[0..motions_made]) |*take_motion| {
        take_motion.deinit(gpa);
    };
    for (take_motions, takes.ranges) |*take_motion, range| {
        take_motion.* = try .ofRange(gpa, range);
        motions_made += 1;
    }
    const takes_floor: f32 = try z.character_flow.plantedToeHeight(gpa, take_motions, parents, toe_bones);
    // The displays.
    const bind_rig: z.character_flow.FeetRig = try .ofSkeleton(gpa, skeleton, geno.bind_bvh, .{});
    const released_locking: z.character_flow.FootLocking = .{ .release_distance = 0.2 };
    var bind_released: z.character_flow.FeetRig = bind_rig;
    bind_released.locking = released_locking;
    const takes_rig: z.character_flow.FeetRig = bind_rig.withToeHeight(takes_floor);
    var takes_released: z.character_flow.FeetRig = takes_rig;
    takes_released.locking = released_locking;
    const smoothing: f32 = flow.noise.smoothing;
    const displays: [6]NamedDisplay = .{
        .{ .name = "raw", .display = .{} },
        .{ .name = "smoothed", .display = .{ .smoothing = smoothing } },
        .{ .name = "reference", .display = .{ .smoothing = smoothing, .feet = bind_rig } },
        .{ .name = "release_20cm", .display = .{ .smoothing = smoothing, .feet = bind_released } },
        .{ .name = "takes_floor", .display = .{ .smoothing = smoothing, .feet = takes_rig } },
        .{ .name = "takes_floor_release_20cm", .display = .{ .smoothing = smoothing, .feet = takes_released } },
    };
    var motion: z.character_flow.Motion = try .init(gpa, bone_count, frame_count, frame_seconds);
    defer motion.deinit(gpa);
    var display_lines: ArrayList(u8) = .empty;
    defer display_lines.deinit(gpa);
    try display_lines.appendSlice(gpa, lab.FlowDisplayLog.header);
    for (displays) |named| {
        var measures: z.character_flow.MotionMeasures = .{};
        for (0..rollout_count) |rollout| {
            const poses: []const f32 = rollouts.poses;
            const display: z.character_flow_kit.PoseDisplay = named.display;
            _ = try z.character_flow_kit.decodePoseRollout(
                gpa,
                statistics,
                poses,
                rollout_count,
                rollout,
                display,
                &motion,
            );
            try measures.addMotion(gpa, motion, parents, toe_bones);
        }
        const feet: ?z.character_flow.FeetRig = named.display.feet;
        const feet_locked: u32 = @intFromBool(feet != null);
        const toe_height: f32 = if (feet) |rig| rig.toe_height else 0;
        const release: f32 = if (feet) |rig| rig.locking.release_distance else 0;
        const line: []u8 = try allocPrint(gpa, "{s},{d:.2},{d},{d:.4},{d:.3},{d:.4},{d:.3},{d:.4},{d:.3},{d:.3}\n", .{
            named.name,
            named.display.smoothing,
            feet_locked,
            toe_height,
            release,
            measures.footSlipCentimetres(),
            measures.contactShare(),
            measures.jitterCentimetres(),
            measures.lowest_hips,
            measures.highest_hips,
        });
        defer gpa.free(line);
        try display_lines.appendSlice(gpa, line);
    }
    const display_path: []const u8 = try runFilePath(gpa, folder, .flow_display);
    defer gpa.free(display_path);
    try writeWhole(gpa, io, display_path, display_lines.items);
    // The branches: every rollout frame labelled with the clip of its nearest take frame.
    const clips: FlowClipNames = .{};
    const clip_names: [4][]const u8 = clips.names;
    const clip_colours: [4][]const u8 = clips.colours;
    const labels: []u8 = try gpa.alloc(u8, rollout_count * frame_count);
    defer gpa.free(labels);
    const steps: []f32 = try gpa.alloc(f32, rollout_count * frame_count);
    defer gpa.free(steps);
    try projection.labelRollouts(gpa, rollouts.poses, rollout_count, labels, steps);
    const hold_frames: usize = settings.holdFrames(frame_seconds);
    const rollout_minutes: f64 = _f64(frame_count) * frame_seconds / 60.0;
    // The branch graph: the switches clip to clip and where they happen, beside where the takes pass close.
    const clip_count: usize = clip_names.len;
    var transitions: [clip_count * clip_count]usize = @splat(0);
    var switch_steps: [clip_count * clip_count]f64 = @splat(0);
    for (0..rollout_count) |rollout| {
        const rollout_labels: []const u8 = labels[rollout * frame_count ..][0..frame_count];
        const rollout_steps: []const f32 = steps[rollout * frame_count ..][0..frame_count];
        z.character_flow.addTransitions(
            rollout_labels,
            rollout_steps,
            hold_frames,
            clip_count,
            &transitions,
            &switch_steps,
        );
    }
    var closest: [clip_count * clip_count]f32 = undefined;
    projection.closestApproaches(clip_count, &closest);
    var transition_lines: ArrayList(u8) = .empty;
    defer transition_lines.deinit(gpa);
    try transition_lines.appendSlice(gpa, lab.FlowTransitionsLog.header);
    const all_rollout_minutes: f64 = rollout_minutes * _f64(rollout_count);
    for (0..clip_count) |from| {
        for (0..clip_count) |to| {
            if (from == to) {
                continue;
            }
            const pair: usize = from * clip_count + to;
            const count: usize = transitions[pair];
            var at_switch_buffer: [32]u8 = undefined;
            const mean_at_switch: f64 = switch_steps[pair] / _f64(@max(count, 1));
            const at_switch: []const u8 = if (count == 0) "" else try bufPrint(&at_switch_buffer, "{d:.2}", .{
                mean_at_switch,
            });
            const line: []u8 = try allocPrint(gpa, "{s},{s},{d},{d:.3},{d:.2},{s}\n", .{
                clip_names[from],
                clip_names[to],
                count,
                _f64(count) / all_rollout_minutes,
                closest[pair],
                at_switch,
            });
            defer gpa.free(line);
            try transition_lines.appendSlice(gpa, line);
        }
    }
    const transitions_path: []const u8 = try runFilePath(gpa, folder, .flow_transitions);
    defer gpa.free(transitions_path);
    try writeWhole(gpa, io, transitions_path, transition_lines.items);
    var branch_lines: ArrayList(u8) = .empty;
    defer branch_lines.deinit(gpa);
    try branch_lines.appendSlice(gpa, lab.FlowBranchesLog.header);
    var all_switches: usize = 0;
    var all_counts: [clip_names.len]usize = @splat(0);
    var all_steps_sum: f64 = 0;
    var all_strayed: usize = 0;
    var all_near_measures: z.character_flow.MotionMeasures = .{};
    var all_strayed_measures: z.character_flow.MotionMeasures = .{};
    const switches: []usize = try gpa.alloc(usize, rollout_count);
    defer gpa.free(switches);
    const near_frames: []bool = try gpa.alloc(bool, frame_count);
    defer gpa.free(near_frames);
    const strayed_frames: []bool = try gpa.alloc(bool, frame_count);
    defer gpa.free(strayed_frames);
    const raw: z.character_flow_kit.PoseDisplay = .{};
    const branch_format: []const u8 =
        "{s},{d},{d},{d:.2},{d:.3},{d:.3},{d:.3},{d:.3},{d:.2},{d:.3},{d:.4},{d:.4},{d:.4},{d:.4}\n";
    for (switches, 0..) |*rollout_switches, rollout| {
        const rollout_labels: []const u8 = labels[rollout * frame_count ..][0..frame_count];
        const rollout_steps: []const f32 = steps[rollout * frame_count ..][0..frame_count];
        rollout_switches.* = z.character_flow.countSwitches(rollout_labels, hold_frames);
        var counts: [clip_names.len]usize = @splat(0);
        for (rollout_labels) |label| {
            counts[label] += 1;
        }
        for (&all_counts, counts) |*all_count, count| {
            all_count.* += count;
        }
        // The novelty: how far each frame is from every take frame.
        var steps_sum: f64 = 0;
        var strayed: usize = 0;
        for (rollout_steps, near_frames, strayed_frames) |frame_steps, *is_near, *has_strayed| {
            has_strayed.* = frame_steps > settings.stray_steps;
            is_near.* = !has_strayed.*;
            steps_sum += frame_steps;
            strayed += @intFromBool(has_strayed.*);
        }
        all_steps_sum += steps_sum;
        all_strayed += strayed;
        all_switches += rollout_switches.*;
        // The raw motion measured apart near the takes and away from them: new motion, or broken motion.
        const kept_poses: []const f32 = rollouts.poses;
        _ = try z.character_flow_kit.decodePoseRollout(
            gpa,
            statistics,
            kept_poses,
            rollout_count,
            rollout,
            raw,
            &motion,
        );
        var near_measures: z.character_flow.MotionMeasures = .{};
        var strayed_measures: z.character_flow.MotionMeasures = .{};
        try near_measures.addFrames(gpa, motion, parents, toe_bones, near_frames);
        try strayed_measures.addFrames(gpa, motion, parents, toe_bones, strayed_frames);
        all_near_measures.addMeasures(near_measures);
        all_strayed_measures.addMeasures(strayed_measures);
        var rollout_buffer: [16]u8 = undefined;
        const rollout_name: []const u8 = try bufPrint(&rollout_buffer, "{d}", .{rollout});
        const frames: f64 = _f64(frame_count);
        const line: []u8 = try allocPrint(gpa, branch_format, .{
            rollout_name,
            frame_count,
            rollout_switches.*,
            _f64(rollout_switches.*) / rollout_minutes,
            _f64(counts[0]) / frames,
            _f64(counts[1]) / frames,
            _f64(counts[2]) / frames,
            _f64(counts[3]) / frames,
            steps_sum / frames,
            _f64(strayed) / frames,
            near_measures.footSlipCentimetres(),
            strayed_measures.footSlipCentimetres(),
            near_measures.jitterCentimetres(),
            strayed_measures.jitterCentimetres(),
        });
        defer gpa.free(line);
        try branch_lines.appendSlice(gpa, line);
    }
    const all_frames: f64 = _f64(rollout_count * frame_count);
    const all_line: []u8 = try allocPrint(gpa, branch_format, .{
        "all",
        rollout_count * frame_count,
        all_switches,
        _f64(all_switches) / (rollout_minutes * _f64(rollout_count)),
        _f64(all_counts[0]) / all_frames,
        _f64(all_counts[1]) / all_frames,
        _f64(all_counts[2]) / all_frames,
        _f64(all_counts[3]) / all_frames,
        all_steps_sum / all_frames,
        _f64(all_strayed) / all_frames,
        all_near_measures.footSlipCentimetres(),
        all_strayed_measures.footSlipCentimetres(),
        all_near_measures.jitterCentimetres(),
        all_strayed_measures.jitterCentimetres(),
    });
    defer gpa.free(all_line);
    try branch_lines.appendSlice(gpa, all_line);
    const branches_path: []const u8 = try runFilePath(gpa, folder, .flow_branches);
    defer gpa.free(branches_path);
    try writeWhole(gpa, io, branches_path, branch_lines.items);
    // The pictures: each rollout as the tracker gets it - its feet released where the recipe says - coloured by clip,
    // grey where it strays from the takes.
    var shown_rig: z.character_flow.FeetRig = bind_rig;
    shown_rig.locking.release_distance = flow.noise.lock_release;
    const shown: z.character_flow_kit.PoseDisplay = .{
        .smoothing = smoothing,
        .feet = if (flow.noise.lock_feet) shown_rig else null,
    };
    var picture_names: [clip_count + 1][]const u8 = undefined;
    var picture_colours: [clip_count + 1][]const u8 = undefined;
    @memcpy(picture_names[0..clip_count], &clip_names);
    @memcpy(picture_colours[0..clip_count], &clip_colours);
    const strayed_label: u8 = clip_count;
    picture_names[strayed_label] = clips.strayed_name;
    picture_colours[strayed_label] = clips.strayed_colour;
    const picture_labels: z.character_flow.PictureLabels = .{ .names = &picture_names, .colours = &picture_colours };
    const frame_labels: []u8 = try gpa.alloc(u8, frame_count);
    defer gpa.free(frame_labels);
    const all_poses: []const f32 = rollouts.poses;
    for (0..rollout_count) |rollout| {
        _ = try z.character_flow_kit.decodePoseRollout(
            gpa,
            statistics,
            all_poses,
            rollout_count,
            rollout,
            shown,
            &motion,
        );
        var shown_measures: z.character_flow.MotionMeasures = .{};
        try shown_measures.addMotion(gpa, motion, parents, toe_bones);
        const rollout_labels: []const u8 = labels[rollout * frame_count ..][0..frame_count];
        const rollout_steps: []const f32 = steps[rollout * frame_count ..][0..frame_count];
        var steps_sum: f64 = 0;
        for (frame_labels, rollout_labels, rollout_steps) |*frame_label, label, frame_steps| {
            const has_strayed: bool = frame_steps > settings.stray_steps;
            frame_label.* = if (has_strayed) strayed_label else label;
            steps_sum += frame_steps;
        }
        var title_buffer: [256]u8 = undefined;
        const title: []const u8 = try bufPrint(&title_buffer, "flow rollout {d:0>2} - {d:.0} s; a planted toe " ++
            "slips {d:.2} cm a frame as shown; {d} switches between clips; {d:.1} steps from the takes", .{
            rollout,
            _f64(frame_count) * frame_seconds,
            shown_measures.footSlipCentimetres(),
            switches[rollout],
            steps_sum / _f64(frame_count),
        });
        const picture: []u8 = try z.character_flow.pictureOfMotion(
            gpa,
            motion,
            parents,
            frame_labels,
            picture_labels,
            title,
            settings.picture,
        );
        defer gpa.free(picture);
        var name_buffer: lab.RunFile.NameBuffer = undefined;
        const picture_name: []const u8 = lab.RunFile.flowRolloutName(rollout, ".svg", &name_buffer);
        const picture_path: []const u8 = try pathIn(gpa, folder, picture_name);
        defer gpa.free(picture_path);
        try writeWhole(gpa, io, picture_path, picture);
    }
    say(io, "geno_trainer: the flow's views - {d:.1} switches between clips a minute; a planted toe's slip by " ++
        "display in {s}; {d} pictures (flow_rollout_NN.svg)", .{
        _f64(all_switches) / (rollout_minutes * _f64(rollout_count)),
        lab.RunFile.flow_display.fileName(),
        rollout_count,
    });
}

// ---- The takes' get-ups, the falls carried into rises, the chosen takes ----

/// THE TAKES' GET-UPS, read once for the flow's get-up probes (`probeFlowGetUps`): every frame's head in the flow's
/// table order (`character_flow.rangesHeadHeights`), the standing head's height (`standingHeadHeight`), the lying
/// frames kept apart (`lyingRows`), and each lying frame's take read on from it to its range's end (`readGetUp`) -
/// how soon the actor rose from there - and the take's snap from there, its fastest joint over the probe's first
/// seconds (`fastestJointSpeed`). Those the actor rose from are listed again with their readings (`risen_rows`): a
/// start no take holds - a simulated fall's - is held to the one of them nearest its pose (`startsAtFalls`). The
/// median of their rises, and of every lying frame's snap, are said beside the probes' own. Every slice from the `gpa`
/// given to `init`, freed by `deinit`.
const TakesGetUps = struct {
    heights: []f32,
    standing_head: f32,
    lying_rows: []usize,
    lying_readings: []z.character_flow.GetUpReading,
    risen_rows: []usize,
    risen_readings: []z.character_flow.GetUpReading,
    risen_count: usize,
    median_rise: f32,
    median_snap: f32,

    fn init(
        gpa: Allocator,
        takes: *const FlowTakes,
        head: usize,
        probe: z.character_flow.GetUpProbe,
        frame_seconds: f32,
    ) !TakesGetUps {
        const range_counts: []usize = try gpa.alloc(usize, takes.ranges.len);
        defer gpa.free(range_counts);
        var frame_total: usize = 0;
        for (takes.ranges, range_counts) |range, *count| {
            count.* = range.count;
            frame_total += range.count;
        }
        const heights: []f32 = try gpa.alloc(f32, frame_total);
        errdefer gpa.free(heights);
        try z.character_flow.rangesHeadHeights(gpa, takes.ranges, head, heights);
        const standing_head: f32 = try takes.standingHead(gpa, heights);
        const spacing_frames: usize = @round(probe.spacing_seconds / frame_seconds);
        const every_row: []usize = try gpa.alloc(usize, frame_total);
        defer gpa.free(every_row);
        const lying_found: usize =
            z.character_flow.lyingRows(heights, range_counts, standing_head, probe, spacing_frames, every_row);
        // The actors' lying frames alone: a fall's lie is a body's, and its rise an actor's carried into it.
        var lying_count: usize = 0;
        for (every_row[0..lying_found]) |row| {
            const place: FlowTakes.RowPlace = takes.rowPlace(row);
            if (takes.isFall(place.range_index)) {
                continue;
            }
            every_row[lying_count] = row;
            lying_count += 1;
        }
        const lying_rows: []usize = try gpa.dupe(usize, every_row[0..lying_count]);
        errdefer gpa.free(lying_rows);
        const lying_readings: []z.character_flow.GetUpReading =
            try gpa.alloc(z.character_flow.GetUpReading, lying_count);
        errdefer gpa.free(lying_readings);
        const rises: []f32 = try gpa.alloc(f32, lying_count);
        defer gpa.free(rises);
        const snaps: []f32 = try gpa.alloc(f32, lying_count);
        defer gpa.free(snaps);
        const snap_frames: usize = @round(probe.snap_seconds / frame_seconds);
        var risen_count: usize = 0;
        for (lying_rows, lying_readings, snaps) |row, *reading, *snap| {
            // The take the row is in, and where in it.
            const place: FlowTakes.RowPlace = takes.rowPlace(row);
            const range_start: usize = place.range_start;
            const range: z.character_flow.TakeRange = takes.ranges[place.range_index];
            const range_end: usize = range_start + range.count;
            reading.* = z.character_flow.readGetUp(heights[row..range_end], frame_seconds, standing_head, probe);
            if (reading.has_risen) {
                rises[risen_count] = reading.rise_seconds;
                risen_count += 1;
            }
            // The take's snap from the row: its first frames from there.
            const offset: usize = row - range_start;
            const snap_range: z.character_flow.TakeRange = .{
                .prepared = range.prepared,
                .first = range.first + offset,
                .count = @min(snap_frames, range.count - offset),
            };
            var snap_motion: z.character_flow.Motion = try .ofRange(gpa, snap_range);
            defer snap_motion.deinit(gpa);
            const parents: []const i32 = range.prepared.skeleton.parents;
            snap.* = try z.character_flow.fastestJointSpeed(gpa, snap_motion, parents, snap_frames);
        }
        sortSlice(f32, rises[0..risen_count], {}, ascending(f32));
        const median_rise: f32 = if (risen_count > 0) rises[risen_count / 2] else 0;
        sortSlice(f32, snaps, {}, ascending(f32));
        const median_snap: f32 = if (lying_count > 0) snaps[lying_count / 2] else 0;
        // The lying frames the actor rose from, with their readings.
        const risen_rows: []usize = try gpa.alloc(usize, risen_count);
        errdefer gpa.free(risen_rows);
        const risen_readings: []z.character_flow.GetUpReading =
            try gpa.alloc(z.character_flow.GetUpReading, risen_count);
        errdefer gpa.free(risen_readings);
        var risen_place: usize = 0;
        for (lying_rows, lying_readings) |row, reading| {
            if (!reading.has_risen) {
                continue;
            }
            risen_rows[risen_place] = row;
            risen_readings[risen_place] = reading;
            risen_place += 1;
        }
        const takes_getups: TakesGetUps = .{
            .heights = heights,
            .standing_head = standing_head,
            .lying_rows = lying_rows,
            .lying_readings = lying_readings,
            .risen_rows = risen_rows,
            .risen_readings = risen_readings,
            .risen_count = risen_count,
            .median_rise = median_rise,
            .median_snap = median_snap,
        };
        return takes_getups;
    }

    fn deinit(takes_getups: *TakesGetUps, gpa: Allocator) void {
        gpa.free(takes_getups.risen_readings);
        gpa.free(takes_getups.risen_rows);
        gpa.free(takes_getups.lying_readings);
        gpa.free(takes_getups.lying_rows);
        gpa.free(takes_getups.heights);
        takes_getups.* = undefined;
    }
};

/// THE FALLS CARRIED INTO THE ACTORS' RISES (`lab.FallTakes`), made one after another (`make`) from the actors' takes -
/// a `FlowTakes` of the actors alone, the falls not yet among them: their pose statistics and table (`PoseStatistics`,
/// `FlowExamples`), the weights the autoencoder weighs a pose's numbers by (`writePoseWeights`), and the lying frames
/// the actors rose from (`TakesGetUps.risen_rows`); and Geno to fall, read back onto the takes' skeleton through the
/// copy turned around (`geno.Copier`, its capture the first take's first frame), as the fall probe's starts are
/// (`startsAtFalls`). Every draw under the recipe's seed: the same recipe makes the same falls. Refused where no actor
/// rose from a lying frame (`error.NoActorRoseForTheFalls`) or the skeleton has no head to read a rise by. Memory:
/// everything with the `gpa` given to `init`, freed by `deinit`.
const FallMaker = struct {
    falls: lab.FallTakes,
    body: *const GenoBody,
    statistics: z.character_flow.PoseStatistics,
    examples: z.character_flow.FlowExamples,
    weights: []f32,
    takes_getups: TakesGetUps,
    bind: geno.Posed,
    bind_capture: codecs.bvh.Data,
    copier: geno.Copier,
    data: rbt.Data,
    /// A fall's last frames, Geno's positions one after another (`geno.limpFall`); its last pose as the flow reads
    /// it, then normalised.
    window: []f32,
    raw_pose: []f32,
    pose: []f32,
    generator: Random.DefaultPrng,

    fn init(gpa: Allocator, actors: *const FlowTakes, source: FallSource) !FallMaker {
        var statistics: z.character_flow.PoseStatistics = try .ofRanges(gpa, actors.ranges);
        errdefer statistics.deinit(gpa);
        var examples: z.character_flow.FlowExamples = try .ofRanges(gpa, statistics, actors.ranges);
        errdefer examples.deinit(gpa);
        const pose_width: usize = examples.width;
        const weights: []f32 = try gpa.alloc(f32, pose_width);
        errdefer gpa.free(weights);
        const prepared_skeleton: z.character_flow.Skeleton = actors.ranges[0].prepared.skeleton;
        try z.character_flow.writePoseWeights(statistics.layout, prepared_skeleton.names, weights);
        const head: usize = prepared_skeleton.jointNamed("Head") orelse return error.NoHead;
        const frame_seconds: f32 = statistics.frame_seconds;
        var takes_getups: TakesGetUps = try .init(gpa, actors, head, source.probe, frame_seconds);
        errdefer takes_getups.deinit(gpa);
        if (takes_getups.risen_count == 0) {
            return error.NoActorRoseForTheFalls;
        }
        var bind: geno.Posed = try geno.readPose(gpa, geno.bind_bvh);
        errdefer bind.deinit(gpa);
        const first_range: z.character_flow.TakeRange = actors.ranges[0];
        const first_frame: z.character_flow.TakeRange = .{
            .prepared = first_range.prepared,
            .first = first_range.first,
            .count = 1,
        };
        var first_motion: z.character_flow.Motion = try .ofRange(gpa, first_frame);
        defer first_motion.deinit(gpa);
        const take_skeleton: z.character_flow.Skeleton = actors.takes[0].skeleton;
        var bind_capture: codecs.bvh.Data = try z.character_flow.captureOfMotion(gpa, take_skeleton, first_motion);
        errdefer bind_capture.deinit();
        var copier: geno.Copier = try .init(gpa, &source.body.imported, bind, bind_capture);
        errdefer copier.deinit(gpa);
        const model: *const rbt.Model = &source.body.imported.model;
        var data: rbt.Data = try .init(gpa, model);
        errdefer data.deinit();
        const fall: geno.LimpFall = .{};
        const window: []f32 = try gpa.alloc(f32, fall.window_frames * model.coordinate_count);
        errdefer gpa.free(window);
        const raw_pose: []f32 = try gpa.alloc(f32, pose_width);
        errdefer gpa.free(raw_pose);
        const pose: []f32 = try gpa.alloc(f32, pose_width);
        errdefer gpa.free(pose);
        const generator: Random.DefaultPrng = .init(source.falls.seed);
        const maker: FallMaker = .{
            .falls = source.falls,
            .body = source.body,
            .statistics = statistics,
            .examples = examples,
            .weights = weights,
            .takes_getups = takes_getups,
            .bind = bind,
            .bind_capture = bind_capture,
            .copier = copier,
            .data = data,
            .window = window,
            .raw_pose = raw_pose,
            .pose = pose,
            .generator = generator,
        };
        return maker;
    }

    fn deinit(maker: *FallMaker, gpa: Allocator) void {
        gpa.free(maker.pose);
        gpa.free(maker.raw_pose);
        gpa.free(maker.window);
        maker.data.deinit();
        maker.copier.deinit(gpa);
        maker.bind_capture.deinit();
        maker.bind.deinit(gpa);
        maker.takes_getups.deinit(gpa);
        gpa.free(maker.weights);
        maker.examples.deinit(gpa);
        maker.statistics.deinit(gpa);
        maker.* = undefined;
    }

    /// THE NEXT FALL CARRIED INTO AN ACTOR's RISE, made into `out_take` (its slices with `gpa`, the caller's), its cut
    /// returned:
    ///
    ///     the fall      Geno at a frame of the dance, the walk or the run, shoved and left limp (`geno.limpFall`);
    ///                   his last frames made a take on the takes' skeleton (`geno.takeOfRagdollPoses`), and its last
    ///                   frame read as the flow's pose - prepared as the takes are, normalised by the actors'
    ///                   statistics
    ///     the rise      the lying frame the actor rose from nearest that pose (`nearestRisen`), and the actor's take
    ///                   from there - its mirror image's for a mirror image's frame - until `hold_seconds` past the
    ///                   rise (`most_seconds` at most, the range's end at the latest)
    ///     the take      the fall carried into the rise (`character_flow.carryIntoTake`), its lie fading over
    ///                   `blend_seconds`; its cut the fall's last `lie_seconds`, then the actor's frames
    ///
    /// The actors' takes are `actors`, the same `init` was given. Scratch with `gpa`, freed before the return.
    fn make(
        maker: *FallMaker,
        gpa: Allocator,
        actors: *const FlowTakes,
        out_take: *z.character_flow.Take,
    ) !FlowTakes.Cut {
        const model: *const rbt.Model = &maker.body.imported.model;
        const coordinate_count: usize = model.coordinate_count;
        const random: Random = maker.generator.random();
        const frame_seconds: f32 = maker.statistics.frame_seconds;
        const falls: lab.FallTakes = maker.falls;
        // The fall, from a frame of a clip Geno stands in: every one but the get-up, whose frames may lie already.
        const clips: [4]*const dance.Clip = maker.body.clipsOf(false);
        const standing_clips = [3]*const dance.Clip{ clips[0], clips[2], clips[3] };
        const clip: *const dance.Clip = standing_clips[random.uintLessThan(usize, standing_clips.len)];
        const clip_frame: usize = 1 + random.uintLessThan(usize, clip.frame_count - 1);
        const fall: geno.LimpFall = .{};
        try geno.limpFall(model, &maker.data, clip, clip_frame, fall, random, frame_seconds, maker.window);
        const take_skeleton: z.character_flow.Skeleton = actors.takes[0].skeleton;
        var lead: z.character_flow.Take = try geno.takeOfRagdollPoses(
            gpa,
            maker.copier,
            maker.bind_capture,
            take_skeleton,
            maker.window,
            coordinate_count,
            frame_seconds,
        );
        defer lead.deinit(gpa);
        const preparation: z.character_flow.Preparation = .{};
        var prepared_lead: z.character_flow.PreparedTake = try z.character_flow.prepareTake(gpa, lead, preparation);
        defer prepared_lead.deinit(gpa);
        z.character_flow.writePoseVector(prepared_lead, prepared_lead.frame_count - 1, maker.raw_pose);
        maker.statistics.normalise(maker.raw_pose, maker.pose);
        // The rise: from the risen lying frame nearest the lie, to the hold past it.
        const place: usize = maker.nearestRisen(maker.pose);
        const row: usize = maker.takes_getups.risen_rows[place];
        const reading: z.character_flow.GetUpReading = maker.takes_getups.risen_readings[place];
        const row_place: FlowTakes.RowPlace = actors.rowPlace(row);
        const range: z.character_flow.TakeRange = actors.ranges[row_place.range_index];
        const take_frame: usize = range.first + (row - row_place.range_start);
        const frames_after: usize = range.first + range.count - 1 - take_frame;
        assertf(frames_after > 0, @src(), "a risen lying frame at its range's end ({d})", .{row});
        const kept_seconds: f32 = @min(reading.rise_seconds + falls.hold_seconds, falls.most_seconds);
        const kept_frames: usize = @round(kept_seconds / frame_seconds);
        const follow_count: usize = clamp(kept_frames, 1, frames_after);
        // The actor's frames from the lying frame on: a window of the raw take - mirrored for a mirror image's frame,
        // as its whole take was.
        const take: z.character_flow.Take = actors.takes[actors.takeOf(row_place.range_index)];
        const joint_count: usize = take.skeleton.jointCount();
        const window_end: usize = take_frame + follow_count + 1;
        const window: z.character_flow.Take = .{
            .skeleton = take.skeleton,
            .frame_count = follow_count + 1,
            .frame_seconds = take.frame_seconds,
            .local_positions = take.local_positions[take_frame * joint_count .. window_end * joint_count],
            .local_rotations = take.local_rotations[take_frame * joint_count .. window_end * joint_count],
        };
        const is_mirror_image: bool = actors.isMirrorImage(row_place.range_index);
        var mirrored: ?z.character_flow.Take =
            if (is_mirror_image) try z.character_flow.mirrorTake(gpa, window) else null;
        defer if (mirrored) |*mirrored_window| {
            mirrored_window.deinit(gpa);
        };
        const follow: z.character_flow.Take = mirrored orelse window;
        const rounded_blend_frames: usize = @round(falls.blend_seconds / frame_seconds);
        const blend_frames: usize = @max(rounded_blend_frames, 1);
        out_take.* = try z.character_flow.carryIntoTake(gpa, lead, follow, 0, follow_count, blend_frames);
        const lie_frames: usize = @round(falls.lie_seconds / frame_seconds);
        const cut: FlowTakes.Cut = .{ .first = lead.frame_count - lie_frames, .count = lie_frames + follow_count };
        return cut;
    }

    /// The place, among the actors' risen lying frames (`TakesGetUps.risen_rows`), of the one nearest `pose` - a
    /// normalised pose - by the weighted distance the autoencoder's loss weighs a pose's numbers by: the sum over
    /// numbers of w (x - y)^2. A face-down lie finds a face-down get-up, a lie on the back one from the back.
    fn nearestRisen(maker: *const FallMaker, pose: []const f32) usize {
        var nearest_place: usize = 0;
        var nearest_squared: f32 = inf(f32);
        for (maker.takes_getups.risen_rows, 0..) |row, place| {
            const row_pose: []const f32 = maker.examples.rowOf(row);
            var squared: f32 = 0;
            for (pose, row_pose, maker.weights) |number, row_number, weight| {
                const gap: f32 = number - row_number;
                squared += weight * gap * gap;
            }
            if (squared < nearest_squared) {
                nearest_squared = squared;
                nearest_place = place;
            }
        }
        return nearest_place;
    }
};

/// THE FLOW's TAKES WITH ITS FALLS: the actors' takes (`FlowTakes.init`), then the falls `fall_source` asks for, made
/// from them (`FallMaker`) and added after them (`FlowTakes.addFalls`). Every phase that prepares the takes - the
/// flow's training, the flow kept beside the tracker, its views written again - prepares them so, and the same recipe
/// makes the same falls in each. Memory: the takes with `gpa` (`FlowTakes.deinit`); scratch freed before the return.
fn flowTakesOf(
    gpa: Allocator,
    io: Io,
    database: lab.GetUpDatabase,
    fall_source: FallSource,
) !FlowTakes {
    var takes: FlowTakes = try .init(gpa, io, database);
    errdefer takes.deinit(gpa);
    const fall_count: usize = fall_source.falls.count;
    if (fall_count == 0) {
        return takes;
    }
    const falls: []z.character_flow.Take = try gpa.alloc(z.character_flow.Take, fall_count);
    defer gpa.free(falls);
    const fall_cuts: []FlowTakes.Cut = try gpa.alloc(FlowTakes.Cut, fall_count);
    defer gpa.free(fall_cuts);
    var made: usize = 0;
    var handed_over: bool = false;
    defer if (!handed_over) {
        for (falls[0..made]) |*fall| {
            fall.deinit(gpa);
        }
    };
    var maker: FallMaker = try .init(gpa, &takes, fall_source);
    defer maker.deinit(gpa);
    var fall_frames: usize = 0;
    for (falls, fall_cuts) |*fall, *cut| {
        cut.* = try maker.make(gpa, &takes, fall);
        made += 1;
        fall_frames += cut.count;
    }
    try takes.addFalls(gpa, falls, fall_cuts);
    handed_over = true;
    const frame_seconds: f32 = takes.takes[0].frame_seconds;
    say(io, "geno_trainer: the flow's falls - {d} simulated on Geno, each carried into the actors' rise nearest its " ++
        "lie: {d} frames ({d:.1} min), each with its mirror image", .{
        fall_count,
        fall_frames,
        _f64(fall_frames) * frame_seconds / 60.0,
    });
    return takes;
}

/// THE PAIRED WINDOWS OF A REFIT PAIRED (`ChosenSet.pairWindows`, `lab.ChosenTakes.paired`): every chunk of the kept
/// rises paired with the noise that drew it (`character_flow_kit.PairedWindow`), the noise table they name - a code's
/// numbers a row, in the windows' order - and each rise's lag, in frames, at which its body followed its get-up. None
/// for a phase not paired. Memory: with the `gpa` given to `deinit`.
const ChosenPairs = struct {
    windows: []z.character_flow_kit.PairedWindow = &.{},
    noises: []f32 = &.{},
    lags: []u32 = &.{},

    fn deinit(pairs: *ChosenPairs, gpa: Allocator) void {
        gpa.free(pairs.lags);
        gpa.free(pairs.noises);
        gpa.free(pairs.windows);
        pairs.* = undefined;
    }

    /// The pairing said: the chunks paired from how many rises, and the lags at which their bodies followed - the
    /// least, the median and the most, in frames and in seconds at `frame_seconds`. Scratch with `gpa`, freed before
    /// the return.
    fn sayPairing(pairs: ChosenPairs, gpa: Allocator, io: Io, frame_seconds: f32) !void {
        if (pairs.lags.len == 0) {
            say(io, "geno_trainer: the chosen takes paired - no rise with its noise and its get-up: none learned", .{});
            return;
        }
        const sorted: []u32 = try gpa.dupe(u32, pairs.lags);
        defer gpa.free(sorted);
        sortSlice(u32, sorted, {}, ascending(u32));
        const median: u32 = sorted[sorted.len / 2];
        say(io, "geno_trainer: the chosen takes paired - {d} chunks of {d} rises, each learned from the noise " ++
            "that drew the chunk its body was given; the bodies followed their get-ups {d} to {d} frames late, {d} " ++
            "at the median ({d:.3} s)", .{
            pairs.windows.len,
            pairs.lags.len,
            sorted[0],
            sorted[sorted.len - 1],
            median,
            _f32(median) * frame_seconds,
        });
    }
};

/// THE CHOSEN TAKES OF A FLOW's PHASE (`lab.ChosenTakes`): every file of the recipe's kind in its folders - each a path
/// the trainer opens as it is, settled at the run's entry (`chosenFoldersOf`) - read in the order the get-ups were kept
/// (`lab.RunFile.chosenOfName`), folder after folder. Each is checked against the actors' skeleton (`reference`), read
/// at their frame time where it was recorded at another - a body's rise is a pose a decision
/// (`character_flow.resampleTake`) - prepared whole with its mirror image (`FlowTakes.preparedWithMirrorImage`) and
/// audited - its fastest joint from frame to frame (`character_flow.fastestJointSpeed`) at most `most_joint_speed` -
/// until the next would pass `most_frames`, its mirror image counted. Their ranges - each take whole, the takes and
/// then their mirror images - follow the actors' and the falls' in the training's table alone (`TrainingTable`). A
/// refit paired reads the rises alone, each with its pairing and no mirror image (`initPaired`, `pairWindows`).
/// Memory: with `gpa`, freed by `deinit`.
const ChosenSet = struct {
    prepared: []z.character_flow.PreparedTake,
    ranges: []z.character_flow.TakeRange,
    counts: Counts,
    /// A REFIT PAIRED's (`lab.ChosenTakes.paired`): for each kept rise, in the ranges' order, the get-up its body was
    /// given and the noise that drew it (`Pairing`) - none otherwise.
    pairings: []Pairing = &.{},

    /// What the reading found: the files of the recipe's kind; those kept, and those of them read at the actors'
    /// frame time from another (`character_flow.resampleTake`); those refused - unreadable, of another skeleton, of
    /// no frame time a body records at, or too short to prepare, and those with a joint too fast; those left out past
    /// the frames' most; the rises a refit paired leaves out for want of their noise or their get-up; and the frames
    /// kept, their mirror images counted.
    const Counts = struct {
        listed: usize = 0,
        kept: usize = 0,
        resampled: usize = 0,
        unlike: usize = 0,
        too_fast: usize = 0,
        left_out: usize = 0,
        unpaired: usize = 0,
        frames: usize = 0,
    };

    /// ONE RISE's PAIRING (`lab.ChosenTakes.paired`): the get-up its body was given, read at the actors' frame time
    /// and prepared, and the noise it was sampled under, with its first frame's place in the rise (`lab.ChosenNoise`).
    const Pairing = struct {
        getup: z.character_flow.PreparedTake,
        noise: lab.ChosenNoise,

        fn deinit(pairing: *Pairing, gpa: Allocator) void {
            pairing.noise.deinit(gpa);
            pairing.getup.deinit(gpa);
            pairing.* = undefined;
        }
    };

    /// A chosen file read at the actors' frame time (`readLikeReference`): the take, the caller's, and whether it was
    /// read from another.
    const ReadTake = struct {
        take: z.character_flow.Take,
        is_resampled: bool,
    };

    /// The longest frame time a chosen take may have: a decision of a few physics steps - longer is no motion
    /// recorded as a body moves.
    const most_frame_seconds: f32 = 0.25;

    /// One file to read: its folder's place among the recipe's, which chosen file it is, and its path.
    const Listed = struct {
        folder: usize,
        file: lab.RunFile.ChosenFile,
        path: []const u8,

        /// The order the chosen were kept in: folder after folder, and in a folder as the get-ups were kept.
        fn isBefore(_: void, listed: Listed, other: Listed) bool {
            if (listed.folder != other.folder) {
                return listed.folder < other.folder;
            }
            return listed.file.isBefore(other.file);
        }
    };

    /// The chosen takes of `chosen`, read against the actors' `reference` take - each with its mirror image, or, for a
    /// refit paired, each rise with its pairing alone (`initPaired`: its noise drawn for the code and the chunk of
    /// `chunk_code`).
    fn init(
        gpa: Allocator,
        io: Io,
        chosen: lab.ChosenTakes,
        reference: z.character_flow.Take,
        chunk_code: z.character_flow_kit.ChunkCodeSettings,
    ) !ChosenSet {
        // Every file of the kind in the folders, in the order they were kept.
        var listed: ArrayList(Listed) = .empty;
        defer {
            for (listed.items) |item| {
                gpa.free(item.path);
            }
            listed.deinit(gpa);
        }
        for (chosen.folders, 0..) |chosen_folder, folder_index| {
            const entries: []native_os.FolderEntry = try native_os.listFolder(gpa, io, chosen_folder);
            defer native_os.freeFolderEntries(gpa, entries);
            for (entries) |entry| {
                if (entry.kind != .file) {
                    continue;
                }
                const file: lab.RunFile.ChosenFile = lab.RunFile.chosenOfName(entry.name) orelse continue;
                if (!chosen.takesFile(file.is_rise)) {
                    continue;
                }
                const path: []u8 = try std.fs.path.join(gpa, &.{ chosen_folder, entry.name });
                errdefer gpa.free(path);
                try listed.append(gpa, .{ .folder = folder_index, .file = file, .path = path });
            }
        }
        sortSlice(Listed, listed.items, {}, Listed.isBefore);
        if (chosen.paired) {
            return initPaired(gpa, io, chosen, reference, chunk_code, listed.items);
        }
        // Each read, checked, prepared and audited in that order, until the frames' most.
        var counts: Counts = .{ .listed = listed.items.len };
        var pairs: ArrayList([2]z.character_flow.PreparedTake) = .empty;
        defer pairs.deinit(gpa);
        errdefer for (pairs.items) |*pair| {
            pair[0].deinit(gpa);
            pair[1].deinit(gpa);
        };
        for (listed.items, 0..) |item, listed_index| {
            const read: ReadTake = try readLikeReference(gpa, io, item.path, reference) orelse {
                counts.unlike += 1;
                continue;
            };
            var take: z.character_flow.Take = read.take;
            defer take.deinit(gpa);
            const is_resampled: bool = read.is_resampled;
            const frames_with_image: usize = 2 * take.frame_count;
            if (counts.frames + frames_with_image > chosen.most_frames) {
                counts.left_out = listed.items.len - listed_index;
                break;
            }
            var pair: [2]z.character_flow.PreparedTake = try FlowTakes.preparedWithMirrorImage(gpa, take);
            const fastest: f32 = fastestJointOf(gpa, &pair[0]) catch |err| {
                pair[0].deinit(gpa);
                pair[1].deinit(gpa);
                return err;
            };
            if (fastest > chosen.most_joint_speed) {
                pair[0].deinit(gpa);
                pair[1].deinit(gpa);
                counts.too_fast += 1;
                continue;
            }
            pairs.append(gpa, pair) catch |err| {
                pair[0].deinit(gpa);
                pair[1].deinit(gpa);
                return err;
            };
            counts.kept += 1;
            counts.resampled += @intFromBool(is_resampled);
            counts.frames += frames_with_image;
        }
        // Laid as the table reads them: the takes, then their mirror images, each range a take whole.
        const kept_count: usize = pairs.items.len;
        const prepared: []z.character_flow.PreparedTake = try gpa.alloc(z.character_flow.PreparedTake, 2 * kept_count);
        errdefer gpa.free(prepared);
        const ranges: []z.character_flow.TakeRange = try gpa.alloc(z.character_flow.TakeRange, 2 * kept_count);
        // From here on nothing fails: the prepared takes move out of the pairs.
        for (pairs.items, 0..) |pair, index| {
            prepared[index] = pair[0];
            prepared[kept_count + index] = pair[1];
        }
        pairs.clearRetainingCapacity();
        for (ranges, prepared) |*range, *prepared_take| {
            range.* = .{ .prepared = prepared_take, .first = 0, .count = prepared_take.frame_count };
        }
        const set: ChosenSet = .{ .prepared = prepared, .ranges = ranges, .counts = counts };
        return set;
    }

    /// THE CHOSEN READ FOR A REFIT PAIRED (`lab.ChosenTakes.paired`): each listed rise (`listed`, in the order kept)
    /// read at the actors' frame time, with its pairing (`readPairing`) - a rise without one is left out, counted -
    /// then prepared whole, audited as the others are, until the next would pass the frames' most. No mirror image:
    /// a noise means a chunk of the code, and a code has no mirror. The ranges each rise whole, the pairings beside
    /// them.
    fn initPaired(
        gpa: Allocator,
        io: Io,
        chosen: lab.ChosenTakes,
        reference: z.character_flow.Take,
        chunk_code: z.character_flow_kit.ChunkCodeSettings,
        listed: []const Listed,
    ) !ChosenSet {
        var counts: Counts = .{ .listed = listed.len };
        var rises: ArrayList(z.character_flow.PreparedTake) = .empty;
        defer rises.deinit(gpa);
        errdefer for (rises.items) |*kept_rise| {
            kept_rise.deinit(gpa);
        };
        var pairings: ArrayList(Pairing) = .empty;
        defer pairings.deinit(gpa);
        errdefer for (pairings.items) |*kept_pairing| {
            kept_pairing.deinit(gpa);
        };
        for (listed, 0..) |item, listed_index| {
            const read: ReadTake = try readLikeReference(gpa, io, item.path, reference) orelse {
                counts.unlike += 1;
                continue;
            };
            var take: z.character_flow.Take = read.take;
            defer take.deinit(gpa);
            if (counts.frames + take.frame_count > chosen.most_frames) {
                counts.left_out = listed.len - listed_index;
                break;
            }
            var pairing: Pairing = try readPairing(gpa, io, chosen, item, reference, chunk_code) orelse {
                counts.unpaired += 1;
                continue;
            };
            errdefer pairing.deinit(gpa);
            var rise: z.character_flow.PreparedTake = try z.character_flow.prepareTake(gpa, take, .{});
            errdefer rise.deinit(gpa);
            const fastest: f32 = try fastestJointOf(gpa, &rise);
            if (fastest > chosen.most_joint_speed) {
                rise.deinit(gpa);
                pairing.deinit(gpa);
                counts.too_fast += 1;
                continue;
            }
            try rises.ensureUnusedCapacity(gpa, 1);
            try pairings.ensureUnusedCapacity(gpa, 1);
            rises.appendAssumeCapacity(rise);
            pairings.appendAssumeCapacity(pairing);
            counts.kept += 1;
            counts.resampled += @intFromBool(read.is_resampled);
            counts.frames += take.frame_count;
        }
        const kept_count: usize = rises.items.len;
        const prepared: []z.character_flow.PreparedTake = try gpa.alloc(z.character_flow.PreparedTake, kept_count);
        errdefer gpa.free(prepared);
        const kept_pairings: []Pairing = try gpa.alloc(Pairing, kept_count);
        errdefer gpa.free(kept_pairings);
        const ranges: []z.character_flow.TakeRange = try gpa.alloc(z.character_flow.TakeRange, kept_count);
        // From here on nothing fails: the rises and their pairings move out of their lists.
        @memcpy(prepared, rises.items);
        @memcpy(kept_pairings, pairings.items);
        rises.clearRetainingCapacity();
        pairings.clearRetainingCapacity();
        for (ranges, prepared) |*range, *prepared_take| {
            range.* = .{ .prepared = prepared_take, .first = 0, .count = prepared_take.frame_count };
        }
        const set: ChosenSet = .{
            .prepared = prepared,
            .ranges = ranges,
            .counts = counts,
            .pairings = kept_pairings,
        };
        return set;
    }

    fn deinit(set: *ChosenSet, gpa: Allocator) void {
        for (set.pairings) |*pairing| {
            pairing.deinit(gpa);
        }
        gpa.free(set.pairings);
        for (set.prepared) |*prepared_take| {
            prepared_take.deinit(gpa);
        }
        gpa.free(set.ranges);
        gpa.free(set.prepared);
        set.* = undefined;
    }

    /// A CHOSEN FILE READ AT THE ACTORS' FRAME TIME (`reference`'s): the take, or null where it is unlike the actors'
    /// takes - unreadable (`readChosenTake`), of other joints, of no frame time a body records at - or too short to
    /// prepare at their frame time (`character_flow.Preparation.leastFrames`, a second). A take at another rate - a
    /// body's rise, a pose a decision - is read at the actors' frames (`character_flow.resampleTake`). The take the
    /// caller's; scratch with `gpa`, freed before the return.
    fn readLikeReference(
        gpa: Allocator,
        io: Io,
        path: []const u8,
        reference: z.character_flow.Take,
    ) !?ReadTake {
        var take: z.character_flow.Take = try readChosenTake(gpa, io, path) orelse return null;
        // The actors' joints, and a motion of two frames at least at a frame time a body records at.
        const has_a_clock: bool = take.frame_seconds > 0 and take.frame_seconds <= most_frame_seconds;
        const is_like: bool = sameJoints(take.skeleton, reference.skeleton) and has_a_clock and
            take.frame_count >= 2;
        if (!is_like) {
            take.deinit(gpa);
            return null;
        }
        const clock_difference: f32 = @abs(take.frame_seconds - reference.frame_seconds);
        const is_resampled: bool = clock_difference > 1.0e-6;
        if (is_resampled) {
            const resampled: z.character_flow.Take =
                try z.character_flow.resampleTake(gpa, take, reference.frame_seconds);
            take.deinit(gpa);
            take = resampled;
        }
        const preparation: z.character_flow.Preparation = .{};
        if (take.frame_count < preparation.leastFrames()) {
            take.deinit(gpa);
            return null;
        }
        const read: ReadTake = .{ .take = take, .is_resampled = is_resampled };
        return read;
    }

    /// THE PAIRING OF RISE `item`, read from its folder beside it: the noise its get-up was sampled under
    /// (`lab.RunFile.chosenNoiseName`, `lab.ChosenNoise`), drawn for the code and the chunk of `chunk_code`, and the
    /// get-up its body was given (`lab.RunFile.chosenGetUpName`), read at the actors' frame time and prepared - or null
    /// where either is missing, unreadable or of another shape. Memory: the pairing with `gpa`, the caller's
    /// (`Pairing.deinit`); scratch freed before the return.
    fn readPairing(
        gpa: Allocator,
        io: Io,
        chosen: lab.ChosenTakes,
        item: Listed,
        reference: z.character_flow.Take,
        chunk_code: z.character_flow_kit.ChunkCodeSettings,
    ) !?Pairing {
        const folder: []const u8 = chosen.folders[item.folder];
        var name_buffer: lab.RunFile.NameBuffer = undefined;
        const noise_name: []const u8 = lab.RunFile.chosenNoiseName(item.file.index, &name_buffer);
        const noise_path: []const u8 = try pathIn(gpa, folder, noise_name);
        defer gpa.free(noise_path);
        const noise_bytes: []u8 = try readWhole(gpa, io, noise_path, lab.RunFile.most_bytes) orelse return null;
        defer gpa.free(noise_bytes);
        const code_width: u32 = chunk_code.code_width;
        const chunk_frames: u32 = chunk_code.chunk_frames;
        var noise: lab.ChosenNoise = lab.ChosenNoise.decode(gpa, noise_bytes, code_width, chunk_frames) catch |err| {
            switch (err) {
                error.OutOfMemory => return err,
                else => return null,
            }
        };
        errdefer noise.deinit(gpa);
        const getup_name: []const u8 = lab.RunFile.chosenGetUpName(item.file.index, &name_buffer);
        const getup_path: []const u8 = try pathIn(gpa, folder, getup_name);
        defer gpa.free(getup_path);
        const read: ReadTake = try readLikeReference(gpa, io, getup_path, reference) orelse {
            noise.deinit(gpa);
            return null;
        };
        var getup_take: z.character_flow.Take = read.take;
        defer getup_take.deinit(gpa);
        const getup: z.character_flow.PreparedTake = try z.character_flow.prepareTake(gpa, getup_take, .{});
        const pairing: Pairing = .{ .getup = getup, .noise = noise };
        return pairing;
    }

    /// THE PAIRED WINDOWS OF A REFIT PAIRED (`lab.ChosenTakes.paired`), and the noise table they name, for the training
    /// table that lays the kept rises from its row `first_row` on, in the ranges' order. For each rise: the frame its
    /// get-up began at, the noise's start at the frames' clock (`frame_seconds`); the lag at which the body followed
    /// the get-up (`character_flow.bestLag`, at most `most_lag_frames`, the poses read by `statistics` and `weights`);
    /// then each chunk k of the get-up - its frames 1 + k C to (k + 1) C, drawn after frame k C under the noise's chunk
    /// k - paired with the rise's frames where the body lived it, from the get-up's first frame plus k C plus the lag:
    /// a window of the frame before and the chunk, inside both the rise and the get-up given. Memory: with `gpa`,
    /// freed by `ChosenPairs.deinit`; scratch freed before the return.
    fn pairWindows(
        set: *const ChosenSet,
        gpa: Allocator,
        statistics: z.character_flow.PoseStatistics,
        weights: []const f32,
        chunk_code: z.character_flow_kit.ChunkCodeSettings,
        first_row: u32,
        frame_seconds: f32,
        most_lag_frames: usize,
    ) !ChosenPairs {
        const chunk_frames: usize = chunk_code.chunk_frames;
        const code_width: usize = chunk_code.code_width;
        var windows: ArrayList(z.character_flow_kit.PairedWindow) = .empty;
        defer windows.deinit(gpa);
        var noises: ArrayList(f32) = .empty;
        defer noises.deinit(gpa);
        const lags: []u32 = try gpa.alloc(u32, set.pairings.len);
        errdefer gpa.free(lags);
        var rise_row: usize = first_row;
        for (set.pairings, set.prepared, lags) |pairing, rise, *rise_lag| {
            defer rise_row += rise.frame_count;
            const start_frame: usize = @round(pairing.noise.start_seconds / frame_seconds);
            const getup: z.character_flow.PreparedTake = pairing.getup;
            const lag: usize =
                try z.character_flow.bestLag(gpa, statistics, weights, getup, rise, start_frame, most_lag_frames);
            rise_lag.* = @intCast(lag);
            const noise_chunks: usize = pairing.noise.chunkCount(@intCast(code_width));
            const getup_chunks: usize = (getup.frame_count - 1) / chunk_frames;
            const chunk_count: usize = @min(noise_chunks, getup_chunks);
            for (0..chunk_count) |chunk| {
                const before_frame: usize = start_frame + lag + chunk * chunk_frames;
                const last_frame: usize = before_frame + chunk_frames;
                if (last_frame >= rise.frame_count) {
                    break;
                }
                const noise_row: usize = noises.items.len / code_width;
                const paired: z.character_flow_kit.PairedWindow = .{
                    .first_row = @intCast(rise_row + before_frame),
                    .noise_row = @intCast(noise_row),
                };
                try windows.append(gpa, paired);
                try noises.appendSlice(gpa, pairing.noise.noise[chunk * code_width ..][0..code_width]);
            }
        }
        const kept_windows: []z.character_flow_kit.PairedWindow = try windows.toOwnedSlice(gpa);
        errdefer gpa.free(kept_windows);
        const kept_noises: []f32 = try noises.toOwnedSlice(gpa);
        const pairs: ChosenPairs = .{ .windows = kept_windows, .noises = kept_noises, .lags = lags };
        return pairs;
    }

    /// A chosen take's file read as a take (`character_flow.readTake`), or null where it cannot be: missing, too
    /// large, or not a capture. Scratch with `gpa`, freed before the return; the take the caller's.
    fn readChosenTake(gpa: Allocator, io: Io, path: []const u8) !?z.character_flow.Take {
        const most_bytes: usize = lab.GetUpDatabase.Take.most_bytes;
        const source: []u8 = try readWhole(gpa, io, path, most_bytes) orelse return null;
        defer gpa.free(source);
        const take: z.character_flow.Take = z.character_flow.readTake(gpa, source, .{}) catch |err| switch (err) {
            error.OutOfMemory => return err,
            else => return null,
        };
        return take;
    }

    /// The fastest any joint of `prepared` moves from one frame to the next, over the whole take
    /// (`character_flow.fastestJointSpeed`), in metres a second. Scratch with `gpa`, freed before the return.
    fn fastestJointOf(gpa: Allocator, prepared: *const z.character_flow.PreparedTake) !f32 {
        const whole: z.character_flow.TakeRange = .{ .prepared = prepared, .first = 0, .count = prepared.frame_count };
        var motion: z.character_flow.Motion = try .ofRange(gpa, whole);
        defer motion.deinit(gpa);
        const parents: []const i32 = prepared.skeleton.parents;
        return z.character_flow.fastestJointSpeed(gpa, motion, parents, motion.frame_count);
    }

    /// What the reading found, said: the takes kept and their frames, the share of every batch they are drawn at, and
    /// those refused or left out.
    fn sayCounts(
        set: *const ChosenSet,
        io: Io,
        chosen: lab.ChosenTakes,
        frame_seconds: f32,
    ) void {
        const counts: Counts = set.counts;
        const images: []const u8 = if (chosen.paired) "paired, no mirror image" else "with their mirror images";
        say(io, "geno_trainer: the chosen takes ({s}) - {d} kept of {d} in {d} folders, {d} of them read at the " ++
            "takes' frame time from another: {d} frames ({d:.1} min) {s}, drawn at {d:.2} of every batch; {d} " ++
            "refused unread or unlike the actors' takes, {d} with a joint faster than {d:.0} m/s, {d} without their " ++
            "noise or their get-up, {d} left out past {d} frames", .{
            @tagName(chosen.kind),
            counts.kept,
            counts.listed,
            chosen.folders.len,
            counts.resampled,
            counts.frames,
            _f64(counts.frames) * frame_seconds / 60.0,
            images,
            chosen.share,
            counts.unlike,
            counts.too_fast,
            chosen.most_joint_speed,
            counts.unpaired,
            counts.left_out,
            chosen.most_frames,
        });
    }
};

// ---- The flow's views written again ----

/// THE FLOW's VIEWS WRITTEN AGAIN (`--flow-views=<run folder>`): a run's kept rollouts (`RunFile.flow_rollouts`) and
/// its recipe read, the takes prepared as its phase prepared them - its falls made again on Geno - and every view
/// written afresh beside them (`writeFlowViews`) - no device, nothing trained: a display tried after the night, on the
/// night's own rollouts. Memory: the recipe in `arena`; every scratch with `gpa`, freed before the return.
fn runFlowViews(gpa: Allocator, arena: Allocator, io: Io, folder: []const u8) !Exit {
    const recipe: lab.GenoRun = try readRunParameters(gpa, arena, io, folder) orelse return .refused;
    const flow: lab.FlowReference = recipe.task.reference.flow;
    var database: lab.GetUpDatabase = recipe.task.getup_database;
    database.folder = try databaseFolderOf(arena, folder, database);
    const path: []const u8 = try runFilePath(gpa, folder, .flow_rollouts);
    defer gpa.free(path);
    const bytes: []u8 = try readWhole(gpa, io, path, lab.RunFile.most_bytes) orelse {
        const file_name: []const u8 = lab.RunFile.flow_rollouts.fileName();
        say(io, "geno_trainer: refused: no kept rollouts in {s} ({s})", .{ folder, file_name });
        return .refused;
    };
    defer gpa.free(bytes);
    var rollouts: lab.FlowRollouts = try .decode(gpa, bytes);
    defer rollouts.deinit(gpa);
    // Geno, to make the falls the phase learned beside the takes.
    var body: GenoBody = undefined;
    try body.init(gpa, .{});
    defer body.deinit();
    var takes: FlowTakes = try flowTakesOf(gpa, io, database, .ofFlow(&body, flow));
    defer takes.deinit(gpa);
    var statistics: z.character_flow.PoseStatistics = try .ofRanges(gpa, takes.ranges);
    defer statistics.deinit(gpa);
    var examples: z.character_flow.FlowExamples = try .ofRanges(gpa, statistics, takes.ranges);
    defer examples.deinit(gpa);
    if (rollouts.width != examples.width) {
        say(io, "geno_trainer: refused: kept rollouts of {d} numbers, the takes' poses {d}", .{
            rollouts.width,
            examples.width,
        });
        return .refused;
    }
    const weights: []f32 = try gpa.alloc(f32, examples.width);
    defer gpa.free(weights);
    try z.character_flow.writePoseWeights(statistics.layout, takes.prepared[0].skeleton.names, weights);
    const view_settings: FlowViewSettings = .{};
    const take_labels: []u8 = try flowTakeLabels(gpa, &takes, examples.frame_count);
    defer gpa.free(take_labels);
    const spreads: []const f32 = statistics.spreads;
    var take_projection: z.character_flow_kit.TakeProjection =
        try .ofTakes(gpa, examples.normalised, take_labels, examples.width, weights, spreads, view_settings.label_axes);
    defer take_projection.deinit(gpa);
    try writeFlowViews(gpa, io, folder, &takes, statistics, &take_projection, rollouts, flow, view_settings);
    say(io, "geno_trainer: the flow's views of {d} kept rollouts written again in {s}", .{ rollouts.rollouts, folder });
    return .finished;
}

/// WHERE A GET-UP PROBE's ROLLOUTS BEGIN (`readFlowGetUps`), one start a rollout: its latent, normalised as the flow's
/// table is - what the rollout begins at; the pose that latent stands for, normalised - what the rollout's decoded
/// first frame is held to; the start's label in the log (its row of the table, or the fall's number); the head's
/// share of standing where the start was taken, as its source has it; and the reading its rise is held to - the
/// take's own from the same frame, or, for a start no take holds, the take's from the risen lying frame most like it.
/// Every slice from the `gpa` given to `init`, freed by `deinit`.
const GetUpStarts = struct {
    poses: []f32,
    labels: []usize,
    source_shares: []f32,
    bars: []z.character_flow.GetUpReading,

    fn init(gpa: Allocator, rollout_count: usize, pose_width: usize) !GetUpStarts {
        const poses: []f32 = try gpa.alloc(f32, rollout_count * pose_width);
        errdefer gpa.free(poses);
        const labels: []usize = try gpa.alloc(usize, rollout_count);
        errdefer gpa.free(labels);
        const source_shares: []f32 = try gpa.alloc(f32, rollout_count);
        errdefer gpa.free(source_shares);
        const bars: []z.character_flow.GetUpReading = try gpa.alloc(z.character_flow.GetUpReading, rollout_count);
        errdefer gpa.free(bars);
        const starts: GetUpStarts = .{
            .poses = poses,
            .labels = labels,
            .source_shares = source_shares,
            .bars = bars,
        };
        return starts;
    }

    fn deinit(starts: *GetUpStarts, gpa: Allocator) void {
        gpa.free(starts.bars);
        gpa.free(starts.source_shares);
        gpa.free(starts.labels);
        gpa.free(starts.poses);
        starts.* = undefined;
    }
};

/// THE TAKES' LYING FRAMES AS STARTS (`GetUpStarts`): one a rollout, spread evenly over all the lying frames; each the
/// frame's own row of the examples' table, held to the take's own rise from it.
fn startsAtLyingFrames(
    takes_getups: TakesGetUps,
    examples: z.character_flow.FlowExamples,
    starts: *GetUpStarts,
) void {
    const rollout_count: usize = starts.labels.len;
    const lying_count: usize = takes_getups.lying_rows.len;
    const pose_width: usize = examples.width;
    for (0..rollout_count) |rollout| {
        const lying: usize = (rollout * lying_count) / rollout_count;
        const row: usize = takes_getups.lying_rows[lying];
        @memcpy(starts.poses[rollout * pose_width ..][0..pose_width], examples.rowOf(row));
        starts.labels[rollout] = row;
        starts.source_shares[rollout] = takes_getups.heights[row] / takes_getups.standing_head;
        starts.bars[rollout] = takes_getups.lying_readings[lying];
    }
}

/// SIMULATED FALLS AS STARTS (`GetUpStarts`): one a rollout - Geno at a frame drawn from the dance, walking or
/// running, shoved and left limp (`geno.limpFall`); his last frames read into the flow's normalised frame through the
/// copy turned around (`geno.flowPoseOfRagdoll`, prepared as the takes are) - the pose each rollout starts from,
/// whatever the flow's space does with it (`FlowNetworks.samplePoses`). The copy's capture is the first take's first
/// frame, on the takes' own skeleton: its joints name the turns read back.
/// No take holds a body that fell this way: each start is held to the rise of the lying frame the actor rose from
/// that is nearest its pose in the takes' leading axes (`TakeProjection.nearestAmong` over `TakesGetUps.risen_rows`) -
/// how soon the actor rose from the lie most like this one, a face-down fall held to a face-down get-up, a fall on the
/// back to one from the back. With no lying frame risen, to no rise: the slack alone. `random` draws the frames, the
/// shoves and the tumbles. Memory: scratch from `gpa`, freed before the return.
fn startsAtFalls(
    gpa: Allocator,
    body: *const GenoBody,
    takes: *const FlowTakes,
    statistics: z.character_flow.PoseStatistics,
    projection: *const z.character_flow_kit.TakeProjection,
    takes_getups: TakesGetUps,
    random: Random,
    starts: *GetUpStarts,
) !void {
    const model: *const rbt.Model = &body.imported.model;
    const coordinate_count: usize = model.coordinate_count;
    const fall: geno.LimpFall = .{};
    const frame_seconds: f32 = statistics.frame_seconds;
    const preparation: z.character_flow.Preparation = .{};
    var bind: geno.Posed = try geno.readPose(gpa, geno.bind_bvh);
    defer bind.deinit(gpa);
    const first_range: z.character_flow.TakeRange = takes.ranges[0];
    const first_frame: z.character_flow.TakeRange = .{
        .prepared = first_range.prepared,
        .first = first_range.first,
        .count = 1,
    };
    var first_motion: z.character_flow.Motion = try .ofRange(gpa, first_frame);
    defer first_motion.deinit(gpa);
    const take_skeleton: z.character_flow.Skeleton = takes.takes[0].skeleton;
    var bind_capture: codecs.bvh.Data = try z.character_flow.captureOfMotion(gpa, take_skeleton, first_motion);
    defer bind_capture.deinit();
    var copier: geno.Copier = try .init(gpa, &body.imported, bind, bind_capture);
    defer copier.deinit(gpa);
    var data: rbt.Data = try .init(gpa, model);
    defer data.deinit();
    const window: []f32 = try gpa.alloc(f32, fall.window_frames * coordinate_count);
    defer gpa.free(window);
    const head_body: u32 = body.imported.bodyIndex("Head") orelse return error.NoHeadBody;
    // The clips a fall begins on: every one but the get-up, whose frames may lie already.
    const clips: [4]*const dance.Clip = body.clipsOf(false);
    const standing_clips = [3]*const dance.Clip{ clips[0], clips[2], clips[3] };
    const pose_width: usize = statistics.layout.width();
    const projected_scratch: []f32 = try gpa.alloc(f32, projection.axis_count);
    defer gpa.free(projected_scratch);
    for (0..starts.labels.len) |rollout| {
        const clip: *const dance.Clip = standing_clips[random.uintLessThan(usize, standing_clips.len)];
        const frame: usize = 1 + random.uintLessThan(usize, clip.frame_count - 1);
        try geno.limpFall(model, &data, clip, frame, fall, random, frame_seconds, window);
        const pose_row: []f32 = starts.poses[rollout * pose_width ..][0..pose_width];
        try geno.flowPoseOfRagdoll(
            gpa,
            copier,
            bind_capture,
            take_skeleton,
            window,
            coordinate_count,
            frame_seconds,
            preparation,
            statistics,
            pose_row,
        );
        starts.labels[rollout] = rollout;
        starts.source_shares[rollout] = data.body_positions[head_body][2] / takes_getups.standing_head;
        // Its bar: the rise from the risen lying frame most like it.
        const risen_rows: []const usize = takes_getups.risen_rows;
        const bar: z.character_flow.GetUpReading = if (risen_rows.len == 0) .{} else nearest: {
            const nearest: z.character_flow_kit.TakeProjection.NearestPlace =
                projection.nearestAmong(pose_row, risen_rows, projected_scratch);
            break :nearest takes_getups.risen_readings[nearest.place];
        };
        starts.bars[rollout] = bar;
    }
}

/// THE TAKES' LYING FRAMES PREPARED AT THE WINDOW's EDGE (`GetUpStarts`): the rows `startsAtLyingFrames` takes, held to
/// the same takes' rises, each prepared as a live body's frame is. A table row was prepared with its whole take, the
/// smoothing filters centred on it, the frames after it known; a live body has only its past. So each start is the
/// window of `window_frames` of the raw take ending at its frame - the mirrored window for a mirror image's row - made
/// a take of its own, prepared (`character_flow.prepareTake`, the filters fitting their one-sided edge at the last
/// frame, as `geno.flowPoseOfRagdoll` prepares a fall's), its last frame written as a pose vector and normalised.
/// Sampled with the centred starts' noise, the two sets differ by the edge alone: whether a live body's preparation
/// moves the get-ups. A row with fewer frames before it than the simulation bone's direction window cannot be prepared
/// so (`error.LyingFrameTooEarly`). Memory: scratch from `gpa`, freed before the return.
fn startsAtLyingEdges(
    gpa: Allocator,
    takes: *const FlowTakes,
    statistics: z.character_flow.PoseStatistics,
    takes_getups: TakesGetUps,
    window_frames: usize,
    starts: *GetUpStarts,
) !void {
    const rollout_count: usize = starts.labels.len;
    const lying_count: usize = takes_getups.lying_rows.len;
    const pose_width: usize = statistics.layout.width();
    const preparation: z.character_flow.Preparation = .{};
    const pose: []f32 = try gpa.alloc(f32, pose_width);
    defer gpa.free(pose);
    for (0..rollout_count) |rollout| {
        const lying: usize = (rollout * lying_count) / rollout_count;
        const row: usize = takes_getups.lying_rows[lying];
        // The range the row is in, and the take's frame it is.
        var range_index: usize = 0;
        var range_start: usize = 0;
        while (row >= range_start + takes.ranges[range_index].count) {
            range_start += takes.ranges[range_index].count;
            range_index += 1;
        }
        const range: z.character_flow.TakeRange = takes.ranges[range_index];
        const frame: usize = range.first + (row - range_start);
        // The raw take's frames up to that one, a window of them - a view, not a copy.
        const take: z.character_flow.Take = takes.takes[takes.takeOf(range_index)];
        const window_end: usize = frame + 1;
        const window_first: usize = window_end -| window_frames;
        if (window_end - window_first < preparation.direction_window) {
            return error.LyingFrameTooEarly;
        }
        const joint_count: usize = take.skeleton.jointCount();
        const window: z.character_flow.Take = .{
            .skeleton = take.skeleton,
            .frame_count = window_end - window_first,
            .frame_seconds = take.frame_seconds,
            .local_positions = take.local_positions[window_first * joint_count .. window_end * joint_count],
            .local_rotations = take.local_rotations[window_first * joint_count .. window_end * joint_count],
        };
        // A mirror image's row: the window mirrored, as its whole take was.
        const is_mirror_image: bool = takes.isMirrorImage(range_index);
        var mirrored: ?z.character_flow.Take =
            if (is_mirror_image) try z.character_flow.mirrorTake(gpa, window) else null;
        defer if (mirrored) |*mirrored_window| {
            mirrored_window.deinit(gpa);
        };
        const windowed: z.character_flow.Take = mirrored orelse window;
        var prepared: z.character_flow.PreparedTake = try z.character_flow.prepareTake(gpa, windowed, preparation);
        defer prepared.deinit(gpa);
        z.character_flow.writePoseVector(prepared, prepared.frame_count - 1, pose);
        statistics.normalise(pose, starts.poses[rollout * pose_width ..][0..pose_width]);
        starts.labels[rollout] = row;
        starts.source_shares[rollout] = takes_getups.heights[row] / takes_getups.standing_head;
        starts.bars[rollout] = takes_getups.lying_readings[lying];
    }
}

/// WHAT A SET OF GET-UP STARTS IS, for its reading (`readFlowGetUps`): the run's file it is written into, its name in
/// the report's line, how many starts there were to choose from (the lying frames, or the falls), the seed of its
/// rollouts' noise, and whether its rollouts are asked to rise (`character_flow.RiseGoal`) - each counting down from
/// its bar's rise - or left free.
const GetUpSource = struct {
    file: lab.RunFile,
    name: []const u8,
    start_count: usize,
    noise_seed: u64,
    asks_rise: bool = false,

    /// The same starts asked to rise, under the same noise, written into the file kept for them
    /// (`lab.RunFile.askedGetUps`): the two sets differ by the goal alone.
    fn asked(source: GetUpSource) GetUpSource {
        var asked_source: GetUpSource = source;
        asked_source.file = source.file.askedGetUps();
        asked_source.asks_rise = true;
        return asked_source;
    }
};

/// THE GET-UPS BAKED AS WAYS (`lab.FlowReference.getup_ways`), and the live ones (`LiveGetUpLoop`), made clips on Geno
/// and audited (`lab.GetUpBaking`, `lab.getUpClipOfMotion`).
const GetUpBaking = lab.GetUpBaking;
const GetUpClip = lab.GetUpClip;
const getUpClipOfMotion = lab.getUpClipOfMotion;

/// The get-ups a baking made, handed over as `FlowClips` (the caller's from then on); the baking keeps none.
fn takeBakedGetUps(baking: *GetUpBaking, gpa: Allocator) !FlowClips {
    const getups: FlowClips = try .init(gpa, baking.clips.items.len);
    @memcpy(getups.clips, baking.clips.items);
    @memcpy(getups.labels, baking.labels.items);
    baking.clips.clearRetainingCapacity();
    baking.labels.clearRetainingCapacity();
    return getups;
}

/// ONE GET-UP BAKED AS A WAY (`GetUpBaking`): rollout `rollout` of `rollout_count`'s decoded poses (`poses`, as the
/// rollouts are decoded: [frame][rollout][number]) made a motion with the tracker's display (`decodePoseRollout` -
/// the smoothing, the feet locked) and made a clip on Geno, cut after its head rose as `reading` read it
/// (`getUpClipOfMotion`): one the audit refuses goes no further; one it keeps has its clip and its capture written
/// into `folder` (`lab.RunFile.flowGetUpName`, numbered among the kept) and is kept, labelled, in the baking's lists.
/// Scratch from `gpa`, freed before the return; the clip and its label the baking's.
fn bakeGetUp(
    gpa: Allocator,
    io: Io,
    folder: []const u8,
    baking: *GetUpBaking,
    statistics: z.character_flow.PoseStatistics,
    poses: []const f32,
    rollout_count: usize,
    rollout: usize,
    reading: z.character_flow.GetUpReading,
) !void {
    const frame_seconds: f32 = statistics.frame_seconds;
    const bone_count: usize = statistics.layout.bone_count;
    const pose_width: usize = statistics.layout.width();
    const frame_count: usize = poses.len / (rollout_count * pose_width);
    var motion: z.character_flow.Motion = try .init(gpa, bone_count, frame_count, frame_seconds);
    defer motion.deinit(gpa);
    const display: z.character_flow_kit.PoseDisplay = baking.display;
    // Its set said already how many of its rollouts left the takes (`readFlowGetUps`): this one is held where it left.
    _ = try z.character_flow_kit.decodePoseRollout(gpa, statistics, poses, rollout_count, rollout, display, &motion);
    var made: GetUpClip = try getUpClipOfMotion(gpa, baking, motion, reading.rise_seconds) orelse return;
    defer made.capture.deinit();
    var clip: dance.Clip = made.clip;
    errdefer clip.deinit();
    const capture: codecs.bvh.Data = made.capture;
    // Into the folder, named by its place among the baked.
    const index: usize = baking.clips.items.len;
    var name_buffer: lab.RunFile.NameBuffer = undefined;
    const clip_bytes: []u8 = try clip.toBytes(gpa);
    defer gpa.free(clip_bytes);
    const clip_name: []const u8 = lab.RunFile.flowGetUpName(index, ".zclip", &name_buffer);
    const clip_path: []const u8 = try pathIn(gpa, folder, clip_name);
    defer gpa.free(clip_path);
    try writeWhole(gpa, io, clip_path, clip_bytes);
    const capture_text: []u8 = try codecs.bvh.encode(gpa, capture);
    defer gpa.free(capture_text);
    const capture_name: []const u8 = lab.RunFile.flowGetUpName(index, ".bvh", &name_buffer);
    const capture_path: []const u8 = try pathIn(gpa, folder, capture_name);
    defer gpa.free(capture_path);
    try writeWhole(gpa, io, capture_path, capture_text);
    try baking.clips.ensureUnusedCapacity(gpa, 1);
    try baking.labels.ensureUnusedCapacity(gpa, 1);
    const label: []const u8 = try allocPrint(gpa, "flow get-up {d:0>2}", .{index});
    baking.clips.appendAssumeCapacity(clip);
    baking.labels.appendAssumeCapacity(label);
}

/// A get-up's verdict against its bar: began standing, lay on, too fast, as the bar, late (`character_flow`).
const GetUpVerdict = z.character_flow.GetUpVerdict;

/// ONE SET OF GET-UP STARTS SAMPLED AND READ (`probeFlowGetUps`): the rollouts sampled from `starts` with noise drawn
/// under the source's seed, decoded on the device as the phase's rollouts are; each read from its head (`readGetUp`)
/// and judged against its bar (`GetUpReading.verdictAgainst`), its start's gap (the pose it began from against
/// its decoded first frame, `character_flow.jointGap`: how well the pose code holds the start), and measured raw
/// (`MotionMeasures`); a line a rollout, one for all and one for the takes written into the source's file
/// (`lab.FlowGetUpsLog`), and the whole said. With `baking`, each rollout that rose as its bar asks is baked as a way
/// (`bakeGetUp`). Memory: every scratch from `gpa`, freed before the return.
fn readFlowGetUps(
    gpa: Allocator,
    io: Io,
    folder: []const u8,
    pipe: *z.Compute(zn_mlp),
    networks: *FlowNetworks,
    statistics: z.character_flow.PoseStatistics,
    skeleton: z.character_flow.Skeleton,
    head: usize,
    takes_getups: TakesGetUps,
    flow: lab.FlowReference,
    source: GetUpSource,
    starts: GetUpStarts,
    baking: ?*GetUpBaking,
) !void {
    const probe: z.character_flow.GetUpProbe = flow.getup_probe;
    const rollout_shape: z.character_flow_kit.RolloutShape = networks.rolloutShape();
    const rollout_count: u32 = rollout_shape.rollouts;
    const rollout_frames: u32 = rollout_shape.frames;
    const frame_seconds: f32 = statistics.frame_seconds;
    const standing_head: f32 = takes_getups.standing_head;
    var generator: Random.DefaultPrng = .init(source.noise_seed);
    const random: Random = generator.random();
    const noise: []f32 = try gpa.alloc(f32, networks.rolloutNoiseFloatsFor(rollout_frames));
    defer gpa.free(noise);
    networks.drawRolloutNoise(flow.noise, random, noise);
    // Each rollout's goal: asked to rise as its bar rose - a bar that never rose asks for the cap - or free. Where the
    // recipe asks states (`lab.BodyStates`), a rise is asked as normal: no rise goal was written.
    const rise_goal: z.character_flow.RiseGoal = flow.rise_goal;
    const goal_width: usize = z.character_flow.FlowGoal.width;
    const goal_starts: []f32 = try gpa.alloc(f32, rollout_count * goal_width);
    defer gpa.free(goal_starts);
    const asked_seconds: []f32 = try gpa.alloc(f32, rollout_count);
    defer gpa.free(asked_seconds);
    for (starts.bars, asked_seconds, 0..) |bar, *asked, rollout| {
        const goal_numbers: *[goal_width]f32 = goal_starts[rollout * goal_width ..][0..goal_width];
        if (!source.asks_rise) {
            asked.* = 0;
            goal_numbers.* = z.character_flow.FlowGoal.none;
            continue;
        }
        const bar_seconds: f32 = if (bar.has_risen) bar.rise_seconds else rise_goal.cap_seconds;
        asked.* = @min(bar_seconds, rise_goal.cap_seconds);
        const rise_asked: [goal_width]f32 = z.character_flow.FlowGoal.ofRise(rise_goal.ofSeconds(bar_seconds));
        const normal_asked: [goal_width]f32 = z.character_flow.FlowGoal.ofState(.normal);
        goal_numbers.* = if (flow.body_states.on) normal_asked else rise_asked;
    }
    const goals: z.character_flow_kit.RolloutGoals = .{
        .starts = goal_starts,
        .countdown_step = rise_goal.countdownStep(frame_seconds),
    };
    const pose_width: usize = statistics.layout.width();
    const decoded_rows: u32 = rollout_count * rollout_frames;
    const poses: []f32 = try gpa.alloc(f32, decoded_rows * pose_width);
    defer gpa.free(poses);
    try networks.samplePoses(gpa, pipe, starts.poses, goals, noise, poses);
    // A rollout that left the takes is read to where it left and held there: said once, for the set.
    const diverged: DivergedRollouts = .ofBatch(statistics, poses, rollout_count);
    var what_buffer: [96]u8 = undefined;
    const what: []const u8 = try bufPrint(&what_buffer, "the flow's get-ups ({s})", .{source.name});
    diverged.sayIfAny(io, what, rollout_count, frame_seconds);
    // Each rollout read from its head and measured, raw: as the flow made it.
    const bone_count: usize = statistics.layout.bone_count;
    const raw: z.character_flow_kit.PoseDisplay = .{};
    const parents: []const i32 = skeleton.parents;
    const toe_bones: [2]usize = try z.character_flow.contactBones(skeleton, .{});
    const rollout_heights: []f32 = try gpa.alloc(f32, rollout_frames);
    defer gpa.free(rollout_heights);
    const rise_seconds: []f32 = try gpa.alloc(f32, rollout_count);
    defer gpa.free(rise_seconds);
    const highest_shares: []f32 = try gpa.alloc(f32, rollout_count);
    defer gpa.free(highest_shares);
    const snaps: []f32 = try gpa.alloc(f32, rollout_count);
    defer gpa.free(snaps);
    const snap_frames: usize = @round(probe.snap_seconds / frame_seconds);
    var risen_count: usize = 0;
    var began_standing: usize = 0;
    var risen_as_the_bars: usize = 0;
    var risen_too_fast: usize = 0;
    var gaps_sum: f64 = 0;
    var all_measures: z.character_flow.MotionMeasures = .{};
    var lines: ArrayList(u8) = .empty;
    defer lines.deinit(gpa);
    try lines.appendSlice(gpa, lab.FlowGetUpsLog.header);
    for (0..rollout_count) |rollout| {
        var motion: z.character_flow.Motion = try .init(gpa, bone_count, rollout_frames, frame_seconds);
        defer motion.deinit(gpa);
        _ = try z.character_flow_kit.decodePoseRollout(gpa, statistics, poses, rollout_count, rollout, raw, &motion);
        try z.character_flow.headHeights(gpa, motion, parents, head, rollout_heights);
        const reading: z.character_flow.GetUpReading =
            z.character_flow.readGetUp(rollout_heights, frame_seconds, standing_head, probe);
        var measures: z.character_flow.MotionMeasures = .{};
        try measures.addMotion(gpa, motion, parents, toe_bones);
        all_measures.addMeasures(measures);
        // Its snap: the fastest joint of its first quarter second, raw.
        const snap: f32 = try z.character_flow.fastestJointSpeed(gpa, motion, parents, snap_frames);
        snaps[rollout] = snap;
        // Its verdict against its bar (`GetUpReading.verdictAgainst`): began standing - its lying start not held by
        // the pose code, no get-up quick or slow - lay on, too fast, as the bar, or late.
        const bar: z.character_flow.GetUpReading = starts.bars[rollout];
        const bar_rise: f32 = if (bar.has_risen) bar.rise_seconds else 0;
        const verdict: GetUpVerdict = reading.verdictAgainst(bar, probe);
        if (reading.has_risen) {
            rise_seconds[risen_count] = reading.rise_seconds;
            risen_count += 1;
        }
        began_standing += @intFromBool(verdict == .began_standing);
        risen_as_the_bars += @intFromBool(verdict == .as_the_bar);
        risen_too_fast += @intFromBool(verdict == .too_fast);
        highest_shares[rollout] = reading.highest_share;
        // The start's gap: the pose it began from against the rollout's first frame - in the frame latent, the start
        // encoded and decoded, the latent's own rebuilding of it; in the chunk code, the start itself, the gap 0.
        const start_pose: []const f32 = starts.poses[rollout * pose_width ..][0..pose_width];
        const first_decoded: []const f32 = poses[rollout * pose_width ..][0..pose_width];
        const gap: z.character_flow.JointGap =
            try z.character_flow.jointGap(gpa, statistics, parents, start_pose, first_decoded);
        gaps_sum += gap.mean_centimetres;
        // A get-up that rose as its bar asks, baked as a way where the phase bakes them.
        if (verdict == .as_the_bar) {
            if (baking) |getup_baking| {
                try bakeGetUp(gpa, io, folder, getup_baking, statistics, poses, rollout_count, rollout, reading);
            }
        }
        const line_format: []const u8 =
            "{d},{d},{d:.3},{d:.3},{d:.3},{d},{d:.3},{d:.3},{d:.3},{d:.4},{d:.4},{d:.3},{d:.3}\n";
        const line: []u8 = try allocPrint(gpa, line_format, .{
            rollout,
            starts.labels[rollout],
            starts.source_shares[rollout],
            reading.start_share,
            gap.mean_centimetres,
            @intFromBool(reading.has_risen),
            reading.rise_seconds,
            bar_rise,
            reading.highest_share,
            measures.footSlipCentimetres(),
            measures.jitterCentimetres(),
            snap,
            asked_seconds[rollout],
        });
        defer gpa.free(line);
        try lines.appendSlice(gpa, line);
    }
    // The whole: how many rose as their bars ask, too fast, and at all; the median rise, the median highest head,
    // the starts' mean gap, the median snap.
    sortSlice(f32, rise_seconds[0..risen_count], {}, ascending(f32));
    sortSlice(f32, highest_shares, {}, ascending(f32));
    sortSlice(f32, snaps, {}, ascending(f32));
    const median_rise: f32 = if (risen_count > 0) rise_seconds[risen_count / 2] else 0;
    const median_highest: f32 = highest_shares[rollout_count / 2];
    const median_snap: f32 = snaps[rollout_count / 2];
    const mean_gap: f64 = gaps_sum / _f64(rollout_count);
    const all_format: []const u8 = "all,{d},{d},{d},{d},{d},{d:.3},{d:.3},{d:.3},{d:.4},{d:.4},{d:.3}\n";
    const all_line: []u8 = try allocPrint(gpa, all_format, .{
        source.start_count,
        began_standing,
        risen_count,
        risen_as_the_bars,
        risen_too_fast,
        median_rise,
        median_highest,
        mean_gap,
        all_measures.footSlipCentimetres(),
        all_measures.jitterCentimetres(),
        median_snap,
    });
    defer gpa.free(all_line);
    try lines.appendSlice(gpa, all_line);
    const takes_risen: usize = takes_getups.risen_count;
    const takes_median_rise: f32 = takes_getups.median_rise;
    const takes_median_snap: f32 = takes_getups.median_snap;
    const takes_line: []u8 =
        try allocPrint(gpa, "takes,{d},{d:.3},{d:.3}\n", .{ takes_risen, takes_median_rise, takes_median_snap });
    defer gpa.free(takes_line);
    try lines.appendSlice(gpa, takes_line);
    const getups_path: []const u8 = try runFilePath(gpa, folder, source.file);
    defer gpa.free(getups_path);
    try writeWhole(gpa, io, getups_path, lines.items);
    const asked_words: []const u8 = if (source.asks_rise) ", asked to rise as their bars rose" else ", free";
    say(io, "geno_trainer: the flow's get-ups from {s}{s} - {d} of {d} rollouts rose as their bars ask (no later " ++
        "than the take from the same lying frame, or from the one most like the fall, and {d:.0} s), {d} too fast, " ++
        "{d} began standing, {d} rose at all (the median rise {d:.1} s; the takes' own {d:.1} s, {d} of {d} lying " ++
        "frames rising); the median highest head {d:.2} of standing ({d:.2} m); the starts rebuilt within {d:.2} cm " ++
        "a joint; the first {d:.2} s's fastest joint {d:.2} m/s (the takes' {d:.2} from their lying frames); a " ++
        "planted toe's slip {d:.3} cm a frame, the jitter {d:.3} cm; {d} starts to choose from ({s})", .{
        source.name,
        asked_words,
        risen_as_the_bars,
        rollout_count,
        probe.slack_seconds,
        risen_too_fast,
        began_standing,
        risen_count,
        median_rise,
        takes_median_rise,
        takes_risen,
        takes_getups.lying_rows.len,
        median_highest,
        standing_head,
        mean_gap,
        probe.snap_seconds,
        median_snap,
        takes_median_snap,
        all_measures.footSlipCentimetres(),
        all_measures.jitterCentimetres(),
        source.start_count,
        source.file.fileName(),
    });
}

/// THE FLOW's GET-UPS (`lab.FlowReference.getup_probe`, `character_flow.GetUpProbe`): what the flow does with a
/// character that lies - the get-up from a perturbed state, asked in the flow's own space, before any physics drives
/// the body. Three times, as many rollouts as the phase's own each time: begun at the takes' lying frames, each held to
/// its take (`startsAtLyingFrames`, `lab.RunFile.flow_getups`); begun at simulated falls - bodies no actor made - each
/// held to the take from the lying frame most like it in the takes' leading axes (`projection`; `startsAtFalls`,
/// `lab.RunFile.flow_fall_getups`); and begun at the takes' lying frames again, each prepared at its window's edge as
/// a live body's frame is, under the first set's noise (`startsAtLyingEdges`, `lab.RunFile.flow_edge_getups`). Each
/// set sampled, decoded and read twice under the same noise (`readFlowGetUps`): free, then asked to rise - each
/// rollout counting down from its bar's rise (`character_flow.RiseGoal`, `GetUpSource.asked`) - into a file of its
/// own (`lab.RunFile.askedGetUps`); the falls' noise under a stream of its own. With `baking`, the asked falls'
/// rollouts that rise as their bar asks are baked as ways (`bakeGetUp`): the get-ups a fall is given are asked for.
/// Memory: every scratch from `gpa`, freed before the return.
fn probeFlowGetUps(
    gpa: Allocator,
    io: Io,
    folder: []const u8,
    pipe: *z.Compute(zn_mlp),
    networks: *FlowNetworks,
    statistics: z.character_flow.PoseStatistics,
    examples: z.character_flow.FlowExamples,
    takes: *const FlowTakes,
    projection: *const z.character_flow_kit.TakeProjection,
    body: *const GenoBody,
    flow: lab.FlowReference,
    baking: ?*GetUpBaking,
) !void {
    const probe: z.character_flow.GetUpProbe = flow.getup_probe;
    const skeleton: z.character_flow.Skeleton = takes.prepared[0].skeleton;
    const head: usize = skeleton.jointNamed("Head") orelse {
        say(io, "geno_trainer: the flow's get-ups not tried - the takes' skeleton has no Head", .{});
        return;
    };
    var takes_getups: TakesGetUps = try .init(gpa, takes, head, probe, statistics.frame_seconds);
    defer takes_getups.deinit(gpa);
    if (takes_getups.lying_rows.len == 0) {
        say(io, "geno_trainer: the flow's get-ups not tried - no frame of the takes lies", .{});
        return;
    }
    const rollout_count: usize = networks.rolloutShape().rollouts;
    const pose_width: usize = statistics.layout.width();
    var lying_starts: GetUpStarts = try .init(gpa, rollout_count, pose_width);
    defer lying_starts.deinit(gpa);
    startsAtLyingFrames(takes_getups, examples, &lying_starts);
    const lying_source: GetUpSource = .{
        .file = .flow_getups,
        .name = "lying poses",
        .start_count = takes_getups.lying_rows.len,
        .noise_seed = flow.rollout_seed +% 1,
    };
    // Each set read twice, under the same noise: free, then asked to rise as its bars rose.
    const lying_sources = [2]GetUpSource{ lying_source, lying_source.asked() };
    for (lying_sources) |source| {
        try readFlowGetUps(
            gpa,
            io,
            folder,
            pipe,
            networks,
            statistics,
            skeleton,
            head,
            takes_getups,
            flow,
            source,
            lying_starts,
            null,
        );
    }
    var fall_starts: GetUpStarts = try .init(gpa, rollout_count, pose_width);
    defer fall_starts.deinit(gpa);
    var fall_generator: Random.DefaultPrng = .init(flow.rollout_seed +% 3);
    const fall_random: Random = fall_generator.random();
    try startsAtFalls(gpa, body, takes, statistics, projection, takes_getups, fall_random, &fall_starts);
    const fall_source: GetUpSource = .{
        .file = .flow_fall_getups,
        .name = "simulated falls",
        .start_count = rollout_count,
        .noise_seed = flow.rollout_seed +% 2,
    };
    // The falls free, then asked to rise: the asked get-ups are the ones baked as ways - the get-ups a live fall will
    // be given are asked for too.
    const fall_sources = [2]GetUpSource{ fall_source, fall_source.asked() };
    const fall_bakings = [2]?*GetUpBaking{ null, baking };
    for (fall_sources, fall_bakings) |source, source_baking| {
        try readFlowGetUps(
            gpa,
            io,
            folder,
            pipe,
            networks,
            statistics,
            skeleton,
            head,
            takes_getups,
            flow,
            source,
            fall_starts,
            source_baking,
        );
    }
    // The lying frames again, each prepared at its window's edge as a live body's is, sampled with the centred
    // starts' noise: the two sets differ by the preparation alone.
    var edge_starts: GetUpStarts = try .init(gpa, rollout_count, pose_width);
    defer edge_starts.deinit(gpa);
    const fall: geno.LimpFall = .{};
    startsAtLyingEdges(gpa, takes, statistics, takes_getups, fall.window_frames, &edge_starts) catch |err| {
        say(io, "geno_trainer: the flow's get-ups from lying poses at the window's edge not tried ({s})", .{
            @errorName(err),
        });
        return;
    };
    const edge_source: GetUpSource = .{
        .file = .flow_edge_getups,
        .name = "lying poses at the window's edge",
        .start_count = takes_getups.lying_rows.len,
        .noise_seed = lying_source.noise_seed,
    };
    const edge_sources = [2]GetUpSource{ edge_source, edge_source.asked() };
    for (edge_sources) |source| {
        try readFlowGetUps(
            gpa,
            io,
            folder,
            pipe,
            networks,
            statistics,
            skeleton,
            head,
            takes_getups,
            flow,
            source,
            edge_starts,
            null,
        );
    }
}

/// THE PHASE's ROLLOUTS SAMPLED (`runFlowPhase`): `flow.rollouts` starts drawn from `examples`' frames under the
/// rollout seed - their normalised poses, their rows into `start_rows` - and the rollouts' noise drawn after them, on
/// the host; then the rollouts sampled on the device - free, the flow roaming the takes unasked as the views read it,
/// or where the recipe asks states, asked them in fours (`AskedRollouts`) - and read back as poses
/// (`FlowNetworks.samplePoses`) into `poses`: `rollout_frames` frames of `flow.rollouts`
/// rollouts side by side. Scratch from `gpa`, freed before the return.
fn sampleFlowRollouts(
    gpa: Allocator,
    io: Io,
    pipe: *z.Compute(zn_mlp),
    networks: *FlowNetworks,
    examples: z.character_flow.FlowExamples,
    flow: lab.FlowReference,
    rollout_frames: u32,
    start_rows: []usize,
    poses: []f32,
) !void {
    const pose_width: usize = examples.width;
    var rollout_generator: Random.DefaultPrng = .init(flow.rollout_seed);
    const rollout_random: Random = rollout_generator.random();
    const starts: []f32 = try gpa.alloc(f32, flow.rollouts * pose_width);
    defer gpa.free(starts);
    for (start_rows, 0..) |*start_row, rollout| {
        start_row.* = rollout_random.uintLessThan(usize, examples.frame_count);
        @memcpy(starts[rollout * pose_width ..][0..pose_width], examples.rowOf(start_row.*));
    }
    const noise: []f32 = try gpa.alloc(f32, networks.rolloutNoiseFloatsFor(rollout_frames));
    defer gpa.free(noise);
    networks.drawRolloutNoise(flow.noise, rollout_random, noise);
    const sampling_started_ms: f64 = wgpu.nowMs();
    var asked: AskedRollouts = try .init(gpa, flow, rollout_frames);
    defer asked.deinit(gpa);
    try networks.samplePoses(gpa, pipe, starts, asked.goals(), noise, poses);
    const sampling_seconds: f64 = (wgpu.nowMs() - sampling_started_ms) / 1000.0;
    say(io, "geno_trainer: the flow's {d} rollouts of {d} frames sampled and decoded on the device in {d:.1} s", .{
        flow.rollouts,
        rollout_frames,
        sampling_seconds,
    });
    if (flow.body_states.on) {
        say(io, "geno_trainer: the rollouts asked in fours - free; normal held; dance held; normal, the ground " ++
            "from a third of the way, normal again from two thirds (flow_states.csv)", .{});
    }
}

/// THE PHASE's ROLLOUTS MADE CLIPS ON GENO (`runFlowPhase`): each rollout of `poses` (`flow.rollouts` of
/// `rollout_frames`, side by side, from the takes' rows `start_rows`) decoded twice - raw, as the flow made it, and as
/// the tracker is shown it (`shown`) - and measured both ways beside the takes' own (every range of `takes`); copied
/// onto Geno from his bind pose, as the baked clips are, and rested on the floor at the baking's clearance
/// (`geno.restClipOnFloor`); written into `folder` as a clip and a capture (`lab.RunFile.flowRolloutName`). Then the
/// measures of each, of all and of the takes written (`lab.RunFile.flow_measures`) and said. Memory: the clips with
/// `gpa` (`FlowClips`, the caller's); every scratch freed before the return.
fn writeRolloutClips(
    gpa: Allocator,
    io: Io,
    folder: []const u8,
    body: *const GenoBody,
    takes: *const FlowTakes,
    statistics: z.character_flow.PoseStatistics,
    shown: z.character_flow_kit.PoseDisplay,
    flow: lab.FlowReference,
    poses: []const f32,
    start_rows: []const usize,
    rollout_frames: u32,
) !FlowClips {
    const skeleton: z.character_flow.Skeleton = takes.prepared[0].skeleton;
    const toe_bones: [2]usize = try z.character_flow.contactBones(skeleton, .{});
    const frame_seconds: f32 = statistics.frame_seconds;
    // A rollout that left the takes is made a clip to where it left and held there - the eighth night's assert, met
    // here as a leg of no length, said instead (robotgpu_plan.md E8).
    const diverged: DivergedRollouts = .ofBatch(statistics, poses, flow.rollouts);
    diverged.sayIfAny(io, "the flow's rollouts", flow.rollouts, frame_seconds);
    var bind: geno.Posed = try geno.readPose(gpa, geno.bind_bvh);
    defer bind.deinit(gpa);
    const model: *const rbt.Model = &body.imported.model;
    var probe: rbt.Data = try .init(gpa, model);
    defer probe.deinit();
    const floor_clearance: f32 = 0.001;
    const bone_count: usize = statistics.layout.bone_count;
    // The takes' own measures, what the rollouts' are read against: every range, the clips and their mirror images.
    var measures_lines: ArrayList(u8) = .empty;
    defer measures_lines.deinit(gpa);
    try measures_lines.appendSlice(gpa, lab.FlowMeasuresLog.header);
    var takes_measures: z.character_flow.MotionMeasures = .{};
    var takes_frames: usize = 0;
    for (takes.ranges) |range| {
        var range_motion: z.character_flow.Motion = try .ofRange(gpa, range);
        defer range_motion.deinit(gpa);
        try takes_measures.addMotion(gpa, range_motion, range.prepared.skeleton.parents, toe_bones);
        takes_frames += range.count;
    }
    const raw: z.character_flow_kit.PoseDisplay = .{};
    try appendMeasuresLine(gpa, &measures_lines, "takes", raw, takes_frames, takes_measures);
    var raw_rollouts_measures: z.character_flow.MotionMeasures = .{};
    var shown_rollouts_measures: z.character_flow.MotionMeasures = .{};
    var flow_clips: FlowClips = try .init(gpa, flow.rollouts);
    var made: usize = 0;
    errdefer flow_clips.deinitMade(gpa, made);
    for (0..flow.rollouts) |index| {
        const start_row: usize = start_rows[index];
        var motion: z.character_flow.Motion = try .init(gpa, bone_count, rollout_frames, frame_seconds);
        defer motion.deinit(gpa);
        _ = try z.character_flow_kit.decodePoseRollout(gpa, statistics, poses, flow.rollouts, index, shown, &motion);
        // Its measures: as the flow made it, raw, and as the tracker gets it.
        var raw_motion: z.character_flow.Motion = try .init(gpa, bone_count, rollout_frames, frame_seconds);
        defer raw_motion.deinit(gpa);
        _ = try z.character_flow_kit.decodePoseRollout(gpa, statistics, poses, flow.rollouts, index, raw, &raw_motion);
        var raw_measures: z.character_flow.MotionMeasures = .{};
        try raw_measures.addMotion(gpa, raw_motion, skeleton.parents, toe_bones);
        var shown_measures: z.character_flow.MotionMeasures = .{};
        try shown_measures.addMotion(gpa, motion, skeleton.parents, toe_bones);
        raw_rollouts_measures.addMeasures(raw_measures);
        shown_rollouts_measures.addMeasures(shown_measures);
        var rollout_name_buffer: [32]u8 = undefined;
        const rollout_name: []const u8 = try bufPrint(&rollout_name_buffer, "rollout_{d:0>2}", .{index});
        try appendMeasuresLine(gpa, &measures_lines, rollout_name, raw, rollout_frames, raw_measures);
        try appendMeasuresLine(gpa, &measures_lines, rollout_name, shown, rollout_frames, shown_measures);
        var capture: codecs.bvh.Data = try z.character_flow.captureOfMotion(gpa, takes.takes[0].skeleton, motion);
        defer capture.deinit();
        var clip: dance.Clip = try geno.copyClip(gpa, &body.imported, bind, capture);
        errdefer clip.deinit();
        _ = geno.restClipOnFloor(model, &probe, &clip, floor_clearance);
        // The clip and the capture into the folder.
        var name_buffer: lab.RunFile.NameBuffer = undefined;
        const clip_bytes: []u8 = try clip.toBytes(gpa);
        defer gpa.free(clip_bytes);
        const clip_name: []const u8 = lab.RunFile.flowRolloutName(index, ".zclip", &name_buffer);
        const clip_path: []const u8 = try pathIn(gpa, folder, clip_name);
        defer gpa.free(clip_path);
        try writeWhole(gpa, io, clip_path, clip_bytes);
        const capture_text: []u8 = try codecs.bvh.encode(gpa, capture);
        defer gpa.free(capture_text);
        const capture_name: []const u8 = lab.RunFile.flowRolloutName(index, ".bvh", &name_buffer);
        const capture_path: []const u8 = try pathIn(gpa, folder, capture_name);
        defer gpa.free(capture_path);
        try writeWhole(gpa, io, capture_path, capture_text);
        flow_clips.labels[index] = try FlowClips.labelOf(gpa, index);
        errdefer gpa.free(flow_clips.labels[index]);
        flow_clips.clips[index] = clip;
        made += 1;
        say(io, "geno_trainer: flow rollout {d:0>2} - {d:.0} s from frame {d} of the takes, copied onto Geno", .{
            index,
            flow.rollout_seconds,
            start_row,
        });
    }
    // Every rollout together, raw then shown, and the measures written.
    const rollouts_frames: usize = @as(usize, flow.rollouts) * rollout_frames;
    try appendMeasuresLine(gpa, &measures_lines, "rollouts", raw, rollouts_frames, raw_rollouts_measures);
    try appendMeasuresLine(gpa, &measures_lines, "rollouts", shown, rollouts_frames, shown_rollouts_measures);
    const measures_path: []const u8 = try runFilePath(gpa, folder, .flow_measures);
    defer gpa.free(measures_path);
    try writeWhole(gpa, io, measures_path, measures_lines.items);
    say(io, "geno_trainer: the rollouts' measures - a planted toe's slip {d:.3} cm a frame raw, {d:.3} shown, the " ++
        "takes' {d:.3}; the jitter {d:.3} cm raw, {d:.3} shown, the takes' {d:.3} ({s})", .{
        raw_rollouts_measures.footSlipCentimetres(),
        shown_rollouts_measures.footSlipCentimetres(),
        takes_measures.footSlipCentimetres(),
        raw_rollouts_measures.jitterCentimetres(),
        shown_rollouts_measures.jitterCentimetres(),
        takes_measures.jitterCentimetres(),
        lab.RunFile.flow_measures.fileName(),
    });
    // The same feet read by their height alone, no contact flag: the rollouts' flags are the flow's own guesses.
    say(io, "geno_trainer: the toes' slip by their height - {d:.3} cm a toe-frame raw, {d:.3} shown, the takes' " ++
        "{d:.3}; planted {d:.0}% raw, the takes' {d:.0}%", .{
        raw_rollouts_measures.heightSlipCentimetres(),
        shown_rollouts_measures.heightSlipCentimetres(),
        takes_measures.heightSlipCentimetres(),
        100.0 * raw_rollouts_measures.heightPlantedShare(),
        100.0 * takes_measures.heightPlantedShare(),
    });
    return flow_clips;
}

/// THE FLOW's GET-UPS (`runFlowPhase`): the phase's flow asked to get a lying character up - from the takes' lying
/// frames, and from simulated falls (`probeFlowGetUps`) - and, where the recipe bakes them (`flow.getup_ways`), those
/// of the falls that rise as their bar asks audited on Geno against the minute's own clips' worst (`ownClipsAudit`) and
/// kept as ways (`GetUpBaking`); the refusals said by their measure. A probe that fails is said, and the run goes on
/// with none. Memory: the baked clips with `gpa` (`FlowClips`, the caller's); every scratch freed before the return.
fn probeAndBakeFlowGetUps(
    gpa: Allocator,
    io: Io,
    folder: []const u8,
    pipe: *z.Compute(zn_mlp),
    networks: *FlowNetworks,
    statistics: z.character_flow.PoseStatistics,
    examples: z.character_flow.FlowExamples,
    takes: *const FlowTakes,
    projection: *const z.character_flow_kit.TakeProjection,
    body: *const GenoBody,
    flow: lab.FlowReference,
    shown: z.character_flow_kit.PoseDisplay,
) !FlowClips {
    const take_skeleton: z.character_flow.Skeleton = takes.takes[0].skeleton;
    const hold_seconds: f32 = flow.getup_hold_seconds;
    const audit_slack: f32 = flow.getup_audit_slack;
    const baking_bars: ?GetUpAudit = if (flow.getup_ways) try ownClipsAudit(gpa, body, audit_slack) else null;
    var baking_state: ?GetUpBaking = if (baking_bars) |audit|
        try GetUpBaking.init(gpa, &body.imported, shown, take_skeleton, hold_seconds, audit)
    else
        null;
    defer if (baking_state) |*getup_baking| {
        getup_baking.deinit(gpa);
    };
    const baking: ?*GetUpBaking = if (baking_state) |*getup_baking| getup_baking else null;
    probeFlowGetUps(
        gpa,
        io,
        folder,
        pipe,
        networks,
        statistics,
        examples,
        takes,
        projection,
        body,
        flow,
        baking,
    ) catch |err| {
        say(io, "geno_trainer: the flow's get-ups failed ({s}); the run goes on", .{@errorName(err)});
    };
    const getup_baking: *GetUpBaking = baking orelse return FlowClips.init(gpa, 0);
    const getups: FlowClips = try takeBakedGetUps(getup_baking, gpa);
    const bars: GetUpAudit = getup_baking.audit;
    const centimetres: f64 = 100;
    const degrees: f32 = 180.0 / pi;
    say(io, "geno_trainer: {d} of the flow's get-ups from simulated falls baked as ways - the clips past the " ++
        "trained ones, which the ways' rule may rise by; refused by the audit on Geno: {d} for their feet's " ++
        "slip (above {d:.1} cm/s), {d} for a joint's jump (above {d:.1} deg), {d} for a joint past its range " ++
        "(above {d:.3} hinge-frames a frame)", .{
        getups.clips.len,
        getup_baking.refusedBy(.slip),
        centimetres * bars.slip_speed,
        getup_baking.refusedBy(.jump),
        degrees * bars.jump,
        getup_baking.refusedBy(.range),
        bars.range_share,
    });
    return getups;
}

// ---- The flow's phase, run ----

/// THE KINEMATIC FLOW's PHASE (the section "The kinematic flow's phase"): the rollouts read back where a resumed run
/// finds them all in `folder` (`readFlowClips`); otherwise the takes prepared - the minute's and `database`'s
/// (`FlowTakes`, its folder as
/// the run's entry settled it) - and the two networks of the recipe's space laid out on `pipe` side by side
/// (`FlowNetworks`: the pose autoencoder and the frame flow, or the chunk autoencoder and the flow over its codes);
/// the flow's update timed (`timeFlowUpdate`), the autoencoder trained for its share of the budget
/// (`trainAutoencoderForBudget`), the space made - every frame or window encoded, normalised, and how well it rebuilds
/// the takes measured (`FlowNetworks.makeSpace`) - the flow started over in it and trained as many updates, its
/// quality curve drawn as it goes (`trainFlowUpdates`, `FlowCurve`), and both networks kept as a file
/// (`FlowNetworks.writeNetworks`) - or, for a flow that starts from another run's (`lab.FlowReference.start_from`, its
/// path as the run's entry settled it), the file's autoencoder taken as it is and its flow trained on for the phase's
/// hours, none at all where they are 0; then `flow.rollouts` rollouts sampled free on the device from frames of the
/// takes (`sampleFlowRollouts`), each made a clip on `body`, written and measured beside the takes
/// (`writeRolloutClips`), kept raw (`writeFlowRollouts`) and viewed (`writeFlowViews`); last, the flow asked to get
/// lying characters up, and those that rise as their bars ask baked as ways where the recipe bakes them
/// (`probeAndBakeFlowGetUps`). Memory: the clips with `gpa` (`FlowClips`); every scratch freed before the return. The
/// pipe's buffers are the phase's until it returns - the learner lays its own out after.
fn runFlowPhase(
    gpa: Allocator,
    io: Io,
    folder: []const u8,
    pipe: *z.Compute(zn_mlp),
    body: *const GenoBody,
    recipe_flow: lab.FlowReference,
    database: lab.GetUpDatabase,
) !FlowPhaseClips {
    if (try readFlowClips(gpa, io, folder, recipe_flow.rollouts)) |read_back| {
        var rollouts: FlowClips = read_back;
        errdefer rollouts.deinit(gpa);
        const getups: FlowClips = if (recipe_flow.getup_ways)
            try readFlowGetUpClips(gpa, io, folder, recipe_flow.rollouts)
        else
            try FlowClips.init(gpa, 0);
        say(io, "geno_trainer: the flow's {d} rollouts and {d} get-ups read back from {s}", .{
            recipe_flow.rollouts,
            getups.clips.len,
            folder,
        });
        const phase_clips: FlowPhaseClips = .{ .rollouts = rollouts, .getups = getups };
        return phase_clips;
    }
    // A START AFTER ONE ENDED MID-TRAINING (`readFlowResume`): the run's own checkpoint in place of the recipe's start,
    // its minutes already the phase's - the autoencoder as written, the flow trained on for what is left of the
    // hours (the phase counted from that many minutes ago), the logs of the starts before kept.
    var flow: lab.FlowReference = recipe_flow;
    var resumed_minutes: f32 = 0;
    // Where the start before left the flow's schedule (E9): none to go on from without a record that says.
    var resumed_schedule: lab.FlowResume = .{ .minutes = 0 };
    const own_networks_path: []const u8 = try runFilePath(gpa, folder, .flow_networks);
    defer gpa.free(own_networks_path);
    if (try readFlowResume(gpa, io, folder)) |record| {
        if (fileExists(io, own_networks_path)) {
            flow.start_from = own_networks_path;
            resumed_minutes = record.minutes;
            resumed_schedule = record;
            say(io, "geno_trainer: the flow resumes from its own checkpoint - {d:.0} of its {d:.0} minutes trained " ++
                "before this start ({s})", .{ resumed_minutes, 60 * flow.hours, own_networks_path });
        }
    }
    const keeps_logs: bool = resumed_minutes > 0;
    const phase_started_ms: f64 = wgpu.nowMs() - 60000.0 * @as(f64, resumed_minutes);
    var takes: FlowTakes = try flowTakesOf(gpa, io, database, .ofFlow(body, flow));
    defer takes.deinit(gpa);
    var statistics: z.character_flow.PoseStatistics = try .ofRanges(gpa, takes.ranges);
    defer statistics.deinit(gpa);
    // THE TRAINING's TABLE (`TrainingTable`): the actors' takes and the falls, then the chosen takes where the recipe
    // reads them (`lab.ChosenTakes`, `ChosenSet`), drawn at their share of every batch. Everything else the phase reads
    // of the takes - the poses' statistics above, the space's, the labels, the rollouts' starts, the probes - is the
    // actors' and the falls' alone: `examples`, the table's first rows.
    var chosen: ChosenSet = try .init(gpa, io, flow.chosen_takes, takes.takes[0], flow.chunk_code);
    defer chosen.deinit(gpa);
    if (flow.chosen_takes.isOn()) {
        chosen.sayCounts(io, flow.chosen_takes, statistics.frame_seconds);
    }
    const training_ranges: []z.character_flow.TakeRange =
        try concat(gpa, z.character_flow.TakeRange, &.{ takes.ranges, chosen.ranges });
    defer gpa.free(training_ranges);
    var training_examples: z.character_flow.FlowExamples = try .ofRanges(gpa, statistics, training_ranges);
    defer training_examples.deinit(gpa);
    var takes_rows: usize = 0;
    for (takes.ranges) |range| {
        takes_rows += range.count;
    }
    const examples: z.character_flow.FlowExamples = training_examples.leading(takes_rows);
    const has_chosen: bool = chosen.ranges.len > 0;
    const frame_count: u32 = @intCast(training_examples.frame_count);
    const pose_width: u32 = @intCast(examples.width);
    const weights: []f32 = try gpa.alloc(f32, pose_width);
    defer gpa.free(weights);
    try z.character_flow.writePoseWeights(statistics.layout, takes.prepared[0].skeleton.names, weights);
    // THE FUNNEL (`lab.FlowReference.funnel`): its draws over the whole training table - a window may be pushed
    // toward a chosen take's simulated lie as well as toward a take's frame.
    var funnel_state: ?z.character_flow_kit.Funnel = null;
    if (flow.funnel.isOn()) {
        const funnel: z.character_flow_kit.Funnel =
            try .init(gpa, flow.funnel, training_examples, statistics.layout, weights);
        funnel_state = funnel;
    }
    defer if (funnel_state) |*funnel| funnel.deinit(gpa);
    // A REFIT PAIRED (`lab.ChosenTakes.paired`): every chunk of the kept rises paired with the noise that drew it, the
    // pool's draws those windows alone - none of them, no pool.
    const frame_seconds: f32 = statistics.frame_seconds;
    var pairs: ChosenPairs = .{};
    if (flow.chosen_takes.paired) {
        const most_lag_frames: usize = @round(flow.chosen_takes.most_lag_seconds / frame_seconds);
        const pool_first_row: u32 = @intCast(takes_rows);
        pairs = try chosen.pairWindows(
            gpa,
            statistics,
            weights,
            flow.chunk_code,
            pool_first_row,
            frame_seconds,
            most_lag_frames,
        );
        try pairs.sayPairing(gpa, io, frame_seconds);
    }
    defer pairs.deinit(gpa);
    const has_pool: bool = has_chosen and (!flow.chosen_takes.paired or pairs.windows.len > 0);
    const table: TrainingTable = .{
        .examples = training_examples,
        .pool_first_row = @intCast(takes_rows),
        .pool_share = if (has_pool) flow.chosen_takes.share else 0,
        .paired = pairs.windows,
        .funnel = if (funnel_state) |*funnel| funnel else null,
    };
    if (funnel_state) |funnel| {
        say(io, "geno_trainer: the funnel - {d:.0}% of every batch's windows pushed, at most {d:.0} of the takes' " ++
            "steps ({d:.4} each), eased away with a half-life of {d:.2} s", .{
            100 * flow.funnel.share,
            flow.funnel.most_steps,
            funnel.mean_step,
            flow.funnel.half_life,
        });
    }
    // The takes seen in their leading weighted principal axes, where the rollouts' branches are read.
    const view_settings: FlowViewSettings = .{};
    const take_labels: []u8 = try flowTakeLabels(gpa, &takes, examples.frame_count);
    defer gpa.free(take_labels);
    const spreads: []const f32 = statistics.spreads;
    const label_axes: usize = view_settings.label_axes;
    const takes_table: []const f32 = examples.normalised;
    var take_projection: z.character_flow_kit.TakeProjection =
        try .ofTakes(gpa, takes_table, take_labels, pose_width, weights, spreads, label_axes);
    defer take_projection.deinit(gpa);
    // The two networks laid out side by side in the recipe's space (`FlowNetworks`): the autoencoder, then the flow -
    // with the room of a refit paired's noise.
    const rollout_frames: u32 = @round(flow.rollout_seconds / frame_seconds);
    const rollout_shape: z.character_flow_kit.RolloutShape = .{ .rollouts = flow.rollouts, .frames = rollout_frames };
    const decoded_rows: u32 = flow.rollouts * rollout_frames;
    var arena_state: ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    var layout: z.kit_mlp.KitLayout = .{};
    var networks: FlowNetworks = try .init(arena, &layout, frame_count, pose_width, flow, rollout_shape);
    defer networks.deinit(gpa);
    const has_pairs: bool = pairs.windows.len > 0;
    if (has_pairs) {
        networks.reservePairedNoise(&layout, @intCast(pairs.windows.len));
    }
    try layout.checkFitsKit(zn_mlp);
    // A DRY RUN's NIGHT, LAID OUT (E15): the networks and the rollouts at the recipe's own sizes, beside the dry run's
    // small ones, against the kit's buffers - so that the dry run refuses what the night's first start would (the
    // form's A/B, Dec 8: a batch of 2,048 frames passed its dry run and failed at its start).
    const is_dry_run: bool = flow.night_sizes != null;
    if (is_dry_run) {
        const night: lab.FlowReference = flow.atNightSizes();
        const night_rollout_frames: u32 = @round(night.rollout_seconds / frame_seconds);
        const night_shape: z.character_flow_kit.RolloutShape = .{
            .rollouts = night.rollouts,
            .frames = night_rollout_frames,
        };
        var night_layout: z.kit_mlp.KitLayout = .{};
        var night_networks: FlowNetworks =
            try .init(arena, &night_layout, frame_count, pose_width, night, night_shape);
        defer night_networks.deinit(gpa);
        night_layout.checkFitsKit(zn_mlp) catch |err| {
            say(io, "geno_trainer: the night's own sizes do not fit the kit's buffers - {s}: {d} floats of " ++
                "activations against {d} (E15)", .{ @errorName(err), night_layout.acts_floats, zn_mlp.acts_len });
            return err;
        };
        say(io, "geno_trainer: the night's own sizes fit the kit's buffers - {d} floats of activations of {d}", .{
            night_layout.acts_floats,
            zn_mlp.acts_len,
        });
    }
    try networks.uploadStart(gpa, pipe, training_examples, statistics, weights);
    if (has_pairs) {
        networks.uploadPairedNoise(pipe, pairs.noises);
    }
    if (flow.funnel.isOn()) {
        networks.setPushRate(flow.funnel.frameRate(frame_seconds));
    }
    networks.sayShape(io, flow, database.takes.len, takes.fall_count, frame_count, pose_width);
    const flow_settings: z.character_flow_kit.KinematicFlowSettings = flow.network;
    if (flow_settings.isShortcut()) {
        say(io, "geno_trainer: the shortcut - steps down to 1/{d}, {d} of every {d} rows taught by the averaged " ++
            "network's half steps (following at {d}), samples of {d} step(s)", .{
            flow_settings.finestSteps(),
            flow_settings.shortcutRows(flow_settings.batch_rows),
            flow_settings.batch_rows,
            flow_settings.shortcut_target_follow,
            flow_settings.euler_steps,
        });
    }
    if (flow_settings.mean_flow) {
        say(io, "geno_trainer: the mean flow - {d} of every {d} rows jumping, the rest flow matching, their times " ++
            "from logit-normal({d}, {d}); samples of {d} jump(s)", .{
            flow_settings.meanFlowJumpRows(flow_settings.batch_rows),
            flow_settings.batch_rows,
            flow_settings.mean_flow_time_location,
            flow_settings.mean_flow_time_scale,
            flow_settings.euler_steps,
        });
    }
    if (flow_settings.goal_gain_column) {
        say(io, "geno_trainer: the goal's gain a column - each row's drawn from w^-{d} on [1, {d}], the guided " ++
            "velocity learned; samples asked at {d}, in one pass", .{
            flow_settings.goal_gain_power,
            flow_settings.goal_gain_most,
            flow_settings.goal_guidance,
        });
    }
    // A FLOW FROM ANOTHER RUN's FILE (`lab.FlowReference.start_from`): its autoencoder's weights in place now, taken
    // as they are and trained no further - its space is the one the file's flow was trained in.
    const start_path: []const u8 = flow.start_from;
    const starts_from_a_file: bool = start_path.len > 0;
    const start_bytes: []const u8 = if (starts_from_a_file) try readStartFile(arena, io, start_path) else "";
    if (starts_from_a_file) {
        try networks.readAutoencoderFile(gpa, io, pipe, start_bytes, start_path);
        say(io, "geno_trainer: the flow starts from {s} - its autoencoder as the file has it", .{start_path});
    }
    // The updates the flow takes: none where a file's flow is only sampled; where a start before this one ended,
    // from where it left the schedule (E9); the whole budget where no autoencoder trains before it; else as many as
    // the autoencoder, which trains first.
    const trains_the_flow: bool = flow.hours > 0;
    const trains_the_autoencoder: bool = !starts_from_a_file and networks.trainsAutoencoder();
    const goes_on_from_its_schedule: bool = resumed_schedule.hasSchedule();
    var updates: u32 = 0;
    var first_update: u32 = 0;
    if (trains_the_flow) {
        const flow_update_ms: f64 = try timeFlowUpdate(gpa, pipe, &networks, table, flow);
        if (goes_on_from_its_schedule) {
            first_update = resumed_schedule.updates;
            updates = resumedFlowUpdates(io, flow, resumed_schedule, flow_update_ms, phase_started_ms);
        } else if (trains_the_autoencoder) {
            updates = try trainAutoencoderForBudget(
                gpa,
                io,
                folder,
                pipe,
                &networks,
                table,
                flow,
                flow_update_ms,
                phase_started_ms,
            );
        } else {
            updates = flowUpdatesForBudget(io, flow, flow_update_ms, phase_started_ms);
        }
    }
    // The space made - every frame (or window) encoded, the statistics normalising it - and how well it rebuilds the
    // takes measured, before the flow learns it (`FlowNetworks.makeSpace`).
    const skeleton: z.character_flow.Skeleton = takes.prepared[0].skeleton;
    const parents: []const i32 = skeleton.parents;
    const toe_bones: [2]usize = try z.character_flow.contactBones(skeleton, .{});
    const projection: *const z.character_flow_kit.TakeProjection = &take_projection;
    try networks.makeSpace(gpa, io, folder, pipe, examples, statistics, parents, projection);
    // Every frame's goal beside it (`takesFlowGoals`): what the flow learns a countdown, or a state, asks for. The
    // flow started over in the space made.
    const flow_goals: []f32 =
        try takesFlowGoals(gpa, io, &takes, chosen.ranges, database, flow, frame_seconds, frame_count);
    defer gpa.free(flow_goals);
    try networks.uploadFlow(gpa, pipe, flow_goals);
    networks.setFlowSteps(updates);
    // Where an earlier start left its schedule, or 0 (E9).
    networks.goOnFrom(first_update);
    // The file's flow in place of the untrained one.
    if (starts_from_a_file) {
        try networks.readFlowFile(gpa, io, pipe, start_bytes, start_path);
        say(io, "geno_trainer: the flow's {d} weights from the file; {d} updates more", .{
            networks.flowParameterCount(),
            updates - first_update,
        });
    }
    // The flow trained, its quality curve drawn as it goes.
    const instruments: CurveInstruments = .{
        .statistics = &statistics,
        .parents = parents,
        .toe_bones = toe_bones,
        .projection = &take_projection,
        .hold_frames = view_settings.holdFrames(frame_seconds),
    };
    var maybe_curve: ?FlowCurve = try .init(gpa, io, folder, flow, &networks, examples, instruments, keeps_logs);
    defer if (maybe_curve) |*curve| curve.deinit(gpa);
    const curve: ?*FlowCurve = if (maybe_curve) |*flow_curve| flow_curve else null;
    var final_record: lab.FlowResume = .{ .minutes = 0 };
    if (trains_the_flow) {
        const update_reached: u32 = try trainFlowUpdates(
            gpa,
            io,
            folder,
            pipe,
            &networks,
            table,
            flow,
            phase_started_ms,
            curve,
            keeps_logs,
            first_update,
        );
        // The schedule done, at its count or at a stop (E14): the record's update its count.
        final_record.updates = update_reached;
        final_record.planned = update_reached;
    }
    // Both networks kept before anything is sampled from them, as a last checkpoint: what the phase learned outlives
    // whatever follows, and a start after one ended from here on - its schedule done - trains no more before it
    // samples (E9).
    final_record.minutes = @floatCast((wgpu.nowMs() - phase_started_ms) / 60000.0);
    try writeFlowCheckpoint(gpa, io, folder, pipe, &networks, final_record);
    // The rollouts: their starts drawn from the takes and sampled on the device - free, or asked the states in fours
    // (`AskedRollouts`, written beside them) - read back as poses.
    const start_rows: []usize = try gpa.alloc(usize, flow.rollouts);
    defer gpa.free(start_rows);
    const poses: []f32 = try gpa.alloc(f32, @as(usize, decoded_rows) * pose_width);
    defer gpa.free(poses);
    try sampleFlowRollouts(gpa, io, pipe, &networks, examples, flow, rollout_frames, start_rows, poses);
    if (flow.body_states.on) {
        try writeAskedStates(gpa, io, folder, flow, rollout_frames);
    }
    // How the tracker's motion is shown: the reference controller's smoothing, and its feet locked on Geno's floor,
    // released where the recipe says (`RolloutNoise.lock_release`).
    const shown_locking: z.character_flow.FootLocking = .{ .release_distance = flow.noise.lock_release };
    const feet: z.character_flow.FeetRig = try .ofSkeleton(gpa, skeleton, geno.bind_bvh, shown_locking);
    const shown: z.character_flow_kit.PoseDisplay = .{
        .smoothing = flow.noise.smoothing,
        .feet = if (flow.noise.lock_feet) feet else null,
    };
    // The raw rollouts kept FIRST, before anything decodes them: whatever a decode below meets, the rollouts are on the
    // disk to be read again (`--flow-views`) - the eighth night's crash left none (robotgpu_plan.md F14, E8).
    const raw_rollouts: lab.FlowRollouts = .{
        .rollouts = flow.rollouts,
        .frames = rollout_frames,
        .width = pose_width,
        .frame_seconds = frame_seconds,
        .poses = poses,
    };
    try writeFlowRollouts(gpa, io, folder, raw_rollouts);
    // Each rollout made a clip on Geno and written, with the measures of each beside the takes'.
    const takes_view: *const FlowTakes = &takes;
    var flow_clips: FlowClips = try writeRolloutClips(
        gpa,
        io,
        folder,
        body,
        takes_view,
        statistics,
        shown,
        flow,
        poses,
        start_rows,
        rollout_frames,
    );
    errdefer flow_clips.deinit(gpa);
    // The views and the audit measure and draw, and nothing reads them back: one that fails is said, and the run goes
    // on to its tracker. The views: every display measured, the branches, the pictures.
    writeFlowViews(gpa, io, folder, takes_view, statistics, projection, raw_rollouts, flow, view_settings) catch |err| {
        say(io, "geno_trainer: the flow's views failed ({s}); the run goes on", .{@errorName(err)});
    };
    // The rollouts as clips on Geno, beside the minute's own.
    auditFlowClips(gpa, io, folder, body, flow_clips.clips) catch |err| {
        say(io, "geno_trainer: the rollouts' audit on Geno failed ({s}); the run goes on", .{@errorName(err)});
    };
    // The flow's get-ups, and those baked as ways where the phase bakes them.
    const getups: FlowClips = try probeAndBakeFlowGetUps(
        gpa,
        io,
        folder,
        pipe,
        &networks,
        statistics,
        examples,
        takes_view,
        projection,
        body,
        flow,
        shown,
    );
    const phase_clips: FlowPhaseClips = .{ .rollouts = flow_clips, .getups = getups };
    return phase_clips;
}

/// THE KEPT FLOW's NETWORKS (`lab.KeptNetworks`) and the flow kept for get-ups at runtime (`lab.KeptFlow`): what the
/// tracker's live get-ups are sampled from, made here from the takes (`keptFlowOf`) and written beside the run's flow
/// for the lab (`writeKeptFlow`).
const KeptNetworks = lab.KeptNetworks;
const FlowKept = lab.KeptFlow;

// ---- The flow kept beside a tracker ----

/// THE FRAME LATENT KEPT (`KeptNetworks`): the pose autoencoder laid on `pipe` from its start with every frame of
/// `examples` - a flow beside it for its shape alone - both networks' weights read from the run's flow file
/// (`file_bytes`, read from `path`), every frame encoded and the latents' statistics taken. A block not shaped as this
/// recipe's networks is refused, as a start file's is (`readStartBlock`). Memory: the kept with `gpa`, the caller's;
/// the networks' lists in `arena`; the latents freed before the return.
fn keptFrameLatentOf(
    gpa: Allocator,
    arena: Allocator,
    io: Io,
    pipe: *z.Compute(zn_mlp),
    flow: lab.FlowReference,
    examples: z.character_flow.FlowExamples,
    pose_statistics: z.character_flow.PoseStatistics,
    pose_weights: []const f32,
    file_bytes: []const u8,
    path: []const u8,
) !KeptNetworks {
    const frame_count: u32 = @intCast(examples.frame_count);
    const pose_width: u32 = @intCast(examples.width);
    var layout: z.kit_mlp.KitLayout = .{};
    const autoencoder_settings: z.character_flow_kit.AutoencoderSettings = flow.autoencoder;
    var autoencoder: PoseAutoencoder = try .init(arena, &layout, frame_count, pose_width, autoencoder_settings, 1);
    const latent_width: u32 = autoencoder_settings.latent_width;
    const shape_only: z.character_flow_kit.RolloutShape = .{ .rollouts = 1, .frames = 1 };
    const flow_shape_of: KinematicFlow = .initSampler(&layout, latent_width, flow.network, shape_only);
    try layout.checkFitsKit(zn_mlp);
    try autoencoder.upload(gpa, pipe, examples.normalised, pose_statistics, pose_weights);
    const block_names: FlowBlockNames = .{};
    const autoencoder_weights: []f32 = try gpa.alloc(f32, autoencoder.weightCount());
    errdefer gpa.free(autoencoder_weights);
    const autoencoder_shape: [4]u32 = autoencoder.weightShape();
    try readStartBlock(io, file_bytes, path, block_names.autoencoder, &autoencoder_shape, autoencoder_weights);
    autoencoder.uploadWeights(pipe, autoencoder_weights);
    const flow_weights: []f32 = try gpa.alloc(f32, flow_shape_of.network.parameter_count);
    errdefer gpa.free(flow_weights);
    const flow_shape: FlowWeightShape = flow_shape_of.weightShape().counts();
    try readStartBlock(io, file_bytes, path, block_names.flow, &flow_shape, flow_weights);
    // Every frame encoded; the latents' statistics.
    const latents: []f32 = try gpa.alloc(f32, @as(usize, frame_count) * latent_width);
    defer gpa.free(latents);
    try autoencoder.encodeFrames(gpa, pipe, latents);
    const latent_statistics: LatentStatistics = try .ofLatents(gpa, latents, latent_width);
    const networks: KeptNetworks = .{
        .autoencoder_weights = autoencoder_weights,
        .flow_weights = flow_weights,
        .space_statistics = latent_statistics,
    };
    return networks;
}

/// THE CHUNK CODE KEPT (`KeptNetworks`): the chunk autoencoder laid on `pipe` from its start with every frame of
/// `examples` - a code flow beside it for its shape alone - both networks' weights read from the run's flow file
/// (`file_bytes`, read from `path`), every window at the data's speed encoded (`chunkWindowFirstRows`) and the codes'
/// statistics taken, as the phase made its space (`ChunkCodeNetworks.makeSpace`). A block not shaped as this recipe's
/// networks is refused, as a start file's is (`readStartBlock`). Memory: the kept with `gpa`, the caller's; the
/// networks' lists in `arena`; the windows and their codes freed before the return.
fn keptChunkCodeOf(
    gpa: Allocator,
    arena: Allocator,
    io: Io,
    pipe: *z.Compute(zn_mlp),
    flow: lab.FlowReference,
    examples: z.character_flow.FlowExamples,
    pose_statistics: z.character_flow.PoseStatistics,
    pose_weights: []const f32,
    file_bytes: []const u8,
    path: []const u8,
) !KeptNetworks {
    const frame_count: u32 = @intCast(examples.frame_count);
    const pose_width: u32 = @intCast(examples.width);
    var layout: z.kit_mlp.KitLayout = .{};
    const code_settings: z.character_flow_kit.ChunkCodeSettings = flow.chunk_code;
    var autoencoder: ChunkAutoencoder = try .init(arena, &layout, frame_count, pose_width, code_settings);
    const shape_only: z.character_flow_kit.RolloutShape = .{ .rollouts = 1, .frames = 1 };
    const code_flow_shape_of: ChunkCodeFlow = .initSampler(&layout, autoencoder, flow.network, shape_only);
    try layout.checkFitsKit(zn_mlp);
    try autoencoder.upload(gpa, pipe, examples.normalised, pose_statistics, pose_weights);
    const block_names: FlowBlockNames = .{};
    const autoencoder_weights: []f32 = try gpa.alloc(f32, autoencoder.weightCount());
    errdefer gpa.free(autoencoder_weights);
    const autoencoder_shape: [5]u32 = autoencoder.weightShape();
    const autoencoder_block: []const u8 = block_names.chunk_autoencoder;
    try readStartBlock(io, file_bytes, path, autoencoder_block, &autoencoder_shape, autoencoder_weights);
    autoencoder.uploadWeights(pipe, autoencoder_weights);
    const flow_weights: []f32 = try gpa.alloc(f32, code_flow_shape_of.network.parameter_count);
    errdefer gpa.free(flow_weights);
    const flow_shape: CodeFlowCounts = code_flow_shape_of.weightShape().counts();
    try readStartBlock(io, file_bytes, path, block_names.code_flow, &flow_shape, flow_weights);
    // Every window at the data's speed encoded; the codes' statistics.
    const first_rows: []u32 = try chunkWindowFirstRows(gpa, examples, code_settings.chunk_frames);
    defer gpa.free(first_rows);
    const code_width: u32 = code_settings.code_width;
    const codes: []f32 = try gpa.alloc(f32, first_rows.len * code_width);
    defer gpa.free(codes);
    try autoencoder.encodeWindows(gpa, pipe, first_rows, codes);
    const code_statistics: LatentStatistics = try .ofLatents(gpa, codes, code_width);
    const networks: KeptNetworks = .{
        .autoencoder_weights = autoencoder_weights,
        .flow_weights = flow_weights,
        .space_statistics = code_statistics,
    };
    return networks;
}

/// THE TRIAL LIES (`lab.KeptFlow.trial_poses`, `trial_rises`; `keptFlowOf`): `out_rises.len` of the takes' lying
/// frames (`TakesGetUps.lying_rows`), spread evenly over them - the k-th of n the lying frame k / n of the way along -
/// each its normalised pose (`examples`' row) into `out_poses` and the seconds its take took to rise from it into
/// `out_rises`, `cap_seconds` where the take lay on to its range's end. What the sampler beside the tracker is first
/// tried on (`tryLiveFlowOnTheTakes`), each asked to rise as its take rose.
fn writeTrialLies(
    takes_getups: *const TakesGetUps,
    examples: z.character_flow.FlowExamples,
    cap_seconds: f32,
    out_poses: []f32,
    out_rises: []f32,
) void {
    const lying_count: usize = takes_getups.lying_rows.len;
    const trial_count: usize = out_rises.len;
    const pose_width: usize = examples.width;
    assertf(out_poses.len == trial_count * pose_width and trial_count <= lying_count, @src(), "{d} trials of " ++
        "{d} numbers into {d}, from {d} lying frames", .{ trial_count, pose_width, out_poses.len, lying_count });
    for (out_rises, 0..) |*rise, trial| {
        const lying: usize = trial * lying_count / trial_count;
        const row: usize = takes_getups.lying_rows[lying];
        @memcpy(out_poses[trial * pose_width ..][0..pose_width], examples.rowOf(row));
        const reading: z.character_flow.GetUpReading = takes_getups.lying_readings[lying];
        rise.* = if (reading.has_risen) reading.rise_seconds else cap_seconds;
    }
}

/// THE FLOW KEPT FROM A RUN's OWN FLOW FILE (`FlowKept`), before the learner lays its networks out: the takes read as
/// the phase read them (`FlowTakes`, `database`), their statistics, both networks read from the run's file in `folder`
/// - which the phase writes before it samples anything, and a resumed run finds as it was - and the space the flow
/// draws in measured on `pipe`, in the recipe's space (`keptFrameLatentOf`, `keptChunkCodeOf`), and the trial lies
/// chosen. A file whose flow is not this recipe's shape is refused, as a start file is (`readStartBlock`). Memory:
/// the kept with `gpa`, the caller's; the pipe's buffers are free again once it returns, for the learner.
fn keptFlowOf(
    gpa: Allocator,
    io: Io,
    folder: []const u8,
    pipe: *z.Compute(zn_mlp),
    body: *const GenoBody,
    flow: lab.FlowReference,
    database: lab.GetUpDatabase,
) !FlowKept {
    // The takes, read and prepared for what is taken from them here - the falls made again as the phase made them -
    // and freed at the return: a database of takes is gigabytes once prepared, and the tracker needs their skeletons
    // and one frame.
    var takes: FlowTakes = try flowTakesOf(gpa, io, database, .ofFlow(body, flow));
    defer takes.deinit(gpa);
    var take_skeleton: z.character_flow.Skeleton = try z.character_flow.copySkeleton(gpa, takes.takes[0].skeleton);
    errdefer take_skeleton.deinit(gpa);
    var prepared_skeleton: z.character_flow.Skeleton =
        try z.character_flow.copySkeleton(gpa, takes.prepared[0].skeleton);
    errdefer prepared_skeleton.deinit(gpa);
    // The takes' first frame, as a capture of the read skeleton: what the copy turned around reads a body through.
    const first_range: z.character_flow.TakeRange = takes.ranges[0];
    const first_frame: z.character_flow.TakeRange = .{
        .prepared = first_range.prepared,
        .first = first_range.first,
        .count = 1,
    };
    var first_motion: z.character_flow.Motion = try .ofRange(gpa, first_frame);
    defer first_motion.deinit(gpa);
    var bind_capture: codecs.bvh.Data = try z.character_flow.captureOfMotion(gpa, take_skeleton, first_motion);
    errdefer bind_capture.deinit();
    var pose_statistics: z.character_flow.PoseStatistics = try .ofRanges(gpa, takes.ranges);
    errdefer pose_statistics.deinit(gpa);
    var examples: z.character_flow.FlowExamples = try .ofRanges(gpa, pose_statistics, takes.ranges);
    defer examples.deinit(gpa);
    const pose_width: u32 = @intCast(examples.width);
    const pose_weights: []f32 = try gpa.alloc(f32, pose_width);
    errdefer gpa.free(pose_weights);
    const skeleton: z.character_flow.Skeleton = takes.prepared[0].skeleton;
    try z.character_flow.writePoseWeights(pose_statistics.layout, skeleton.names, pose_weights);
    // Both networks from the run's own file, and the space the flow draws in measured on the pipe, in the recipe's
    // space: every frame's latent, or every window's code.
    var arena_state: ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    const path: []const u8 = try runFilePath(arena, folder, .flow_networks);
    const file_bytes: []const u8 = try readStartFile(arena, io, path);
    var networks: KeptNetworks = switch (flow.space) {
        .frame_latent => try keptFrameLatentOf(
            gpa,
            arena,
            io,
            pipe,
            flow,
            examples,
            pose_statistics,
            pose_weights,
            file_bytes,
            path,
        ),
        .chunk_code => try keptChunkCodeOf(
            gpa,
            arena,
            io,
            pipe,
            flow,
            examples,
            pose_statistics,
            pose_weights,
            file_bytes,
            path,
        ),
    };
    errdefer networks.deinit(gpa);
    const encoded_count: usize = networks.space_statistics.frame_count;
    const space_said: []const u8 = switch (flow.space) {
        .frame_latent => try allocPrint(arena, "the latents of {d} frames", .{encoded_count}),
        .chunk_code => try allocPrint(arena, "the codes of {d} windows of {d} frames", .{
            encoded_count,
            flow.chunk_code.chunk_frames,
        }),
    };
    // The trial lies: lying frames spread over the takes, each with its take's rise.
    const head: usize = skeleton.jointNamed("Head") orelse return error.NoHead;
    const frame_seconds: f32 = pose_statistics.frame_seconds;
    var takes_getups: TakesGetUps = try .init(gpa, &takes, head, flow.getup_probe, frame_seconds);
    defer takes_getups.deinit(gpa);
    const lying_count: usize = takes_getups.lying_rows.len;
    if (lying_count == 0) {
        return error.NoLyingFrame;
    }
    const trial_count: usize = @min(FlowKept.most_trials, lying_count);
    const trial_poses: []f32 = try gpa.alloc(f32, trial_count * pose_width);
    errdefer gpa.free(trial_poses);
    const trial_rises: []f32 = try gpa.alloc(f32, trial_count);
    errdefer gpa.free(trial_rises);
    writeTrialLies(&takes_getups, examples, flow.rise_goal.cap_seconds, trial_poses, trial_rises);
    // A live start's asked rise: the takes in their leading weighted axes, as the probes see them, and the lying frames
    // the actor rose from with their readings.
    const view_settings: FlowViewSettings = .{};
    const take_labels: []u8 = try flowTakeLabels(gpa, &takes, examples.frame_count);
    defer gpa.free(take_labels);
    const spreads: []const f32 = pose_statistics.spreads;
    const label_axes: usize = view_settings.label_axes;
    var projection: z.character_flow_kit.TakeProjection =
        try .ofTakes(gpa, examples.normalised, take_labels, pose_width, pose_weights, spreads, label_axes);
    errdefer projection.deinit(gpa);
    const risen_rows: []usize = try gpa.dupe(usize, takes_getups.risen_rows);
    errdefer gpa.free(risen_rows);
    const risen_readings: []z.character_flow.GetUpReading =
        try gpa.dupe(z.character_flow.GetUpReading, takes_getups.risen_readings);
    errdefer gpa.free(risen_readings);
    // The audit's bars a live get-up passes to be given, as the phase's baked ones pass theirs.
    const audit: GetUpAudit = try ownClipsAudit(gpa, body, flow.getup_audit_slack);
    say(io, "geno_trainer: the flow kept for the tracker - its networks from {s}, {s}, {d} lying frames to try it " ++
        "on, {d} the actor rose from to ask a live get-up's rise by", .{
        path,
        space_said,
        trial_count,
        risen_rows.len,
    });
    const kept: FlowKept = .{
        .take_skeleton = take_skeleton,
        .prepared_skeleton = prepared_skeleton,
        .bind_capture = bind_capture,
        .pose_statistics = pose_statistics,
        .pose_weights = pose_weights,
        .networks = networks,
        .standing_head = takes_getups.standing_head,
        .trial_poses = trial_poses,
        .trial_rises = trial_rises,
        .projection = projection,
        .risen_rows = risen_rows,
        .risen_readings = risen_readings,
        .audit = audit,
    };
    return kept;
}

/// THE FRAMES OF A LIVE GET-UP (`lab.liveGetUpFrames`) - a sampled get-up's, and so a slot's (`LiveSlots`).
const liveGetUpFrames = lab.liveGetUpFrames;

/// THE HOST's HALF OF A LIVE GET-UP (`lab.GetUpMaker`): a body's start read, a sampled rollout made a candidate on
/// Geno, and the best of a body's candidates chosen (`lab.chooseGetUp`) - the live get-ups' and the live probe's.
const GetUpMaker = lab.GetUpMaker;
const GetUpCandidate = lab.GetUpCandidate;
const chooseGetUp = lab.chooseGetUp;
const freeCandidates = lab.freeCandidates;

/// THE FLOW's POSE AS THE TAKES GIVE IT, for what is measured without the takes read whole (`--layout`): the width of
/// its pose vector (`character_flow.PoseLayout`) and the takes' frame time. Every take the flow reads has the minute's
/// skeleton and clock (`FlowTakes.init` refuses any other), so the minute's first take, read and prepared as the
/// flow's takes are, gives a run's own.
const FlowPoseShape = struct {
    width: u32,
    frame_seconds: f32,

    /// The shape of the minute's first take. Scratch from `gpa`, freed before the return.
    fn ofMinute(gpa: Allocator) !FlowPoseShape {
        var take: z.character_flow.Take = try readMinuteTake(gpa, 0);
        defer take.deinit(gpa);
        const preparation: z.character_flow.Preparation = .{};
        var prepared: z.character_flow.PreparedTake = try z.character_flow.prepareTake(gpa, take, preparation);
        defer prepared.deinit(gpa);
        const pose_layout: z.character_flow.PoseLayout = .ofSkeleton(prepared.skeleton);
        const shape: FlowPoseShape = .{
            .width = @intCast(pose_layout.width()),
            .frame_seconds = take.frame_seconds,
        };
        return shape;
    }
};

/// THE FLOW BESIDE THE TRACKER (`lab.LiveFlow`): the kept flow's autoencoder and flow laid on the learner's pipe after
/// everything the learner uses, sampling a batch of get-ups side by side - its networks laid out
/// (`LiveFlow.Layout`) being what a run lays after its learner's buffers, and what `--layout` measures at the
/// night's sizes.
const LiveFlow = lab.LiveFlow(zn_mlp);
const LiveFlowLayout = LiveFlow.Layout;

/// THE FLOW KEPT, WRITTEN BESIDE THE RUN's FLOW (`lab.RunFile.kept_flow`, `lab.RunFile.kept_flow_bind`): what the lab
/// samples get-ups from without the takes (`lab.KeptFlow.encodeFile`, `encodeBind`) - the networks' weights stay in the
/// run's flow file. Said. Memory: scratch from `gpa`, freed before the return.
fn writeKeptFlow(
    gpa: Allocator,
    io: Io,
    folder: []const u8,
    kept: *const FlowKept,
) !void {
    const file_text: []u8 = try kept.encodeFile(gpa);
    defer gpa.free(file_text);
    const file_path: []const u8 = try runFilePath(gpa, folder, .kept_flow);
    defer gpa.free(file_path);
    try writeWhole(gpa, io, file_path, file_text);
    const bind_text: []u8 = try kept.encodeBind(gpa);
    defer gpa.free(bind_text);
    const bind_path: []const u8 = try runFilePath(gpa, folder, .kept_flow_bind);
    defer gpa.free(bind_path);
    try writeWhole(gpa, io, bind_path, bind_text);
    say(io, "geno_trainer: the flow kept for the lab written beside it ({s}, {s})", .{
        lab.RunFile.kept_flow.fileName(),
        lab.RunFile.kept_flow_bind.fileName(),
    });
}

/// THE LARGEST GAP between each of `kept_weights` and its twin in `read_weights`, in half steps of bfloat16 at the
/// kept weight - 2^-8 of its size, of the smallest normal f32's below it: at most 1 where every weight read is its
/// kept one's nearest bfloat16.
fn largestHalfSteps(kept_weights: []const f32, read_weights: []const f32) f32 {
    const half_step_share: f32 = 1.0 / 256.0;
    const smallest_normal: f32 = zm.floatMin(f32);
    var largest: f32 = 0;
    for (kept_weights, read_weights) |kept_weight, read_weight| {
        const half_step: f32 = half_step_share * @max(@abs(kept_weight), smallest_normal);
        const half_steps: f32 = @abs(read_weight - kept_weight) / half_step;
        largest = @max(largest, half_steps);
    }
    return largest;
}

/// THE PAGE's FILE, WRITTEN BESIDE THE KEPT FLOW (`lab.RunFile.page_flow`, `lab.PageFlowFile`): the run's flow, the
/// kept flow and both networks in bfloat16 (`LiveFlow.encodeNetworks`) - what a page samples the flow from on the
/// phone's own GPU. Before it is written, it is read back as the page reads it (`lab.PageFlowFile.decode`,
/// `LiveFlow.readNetworks`), and every weight checked against the kept's own: within half a bfloat16 step of it
/// (`largestHalfSteps`), or nothing is written and the run refused with `error.PageFlowUnfaithful` - a file that
/// would sample another flow is never left for the phone. Said. Memory: scratch from `gpa`, freed before the return.
fn writePageFlow(
    gpa: Allocator,
    io: Io,
    folder: []const u8,
    kept: *const FlowKept,
    flow: lab.FlowReference,
) !void {
    const network_bytes: []u8 = try LiveFlow.encodeNetworks(gpa, kept, flow, .bfloat16);
    defer gpa.free(network_bytes);
    const page_bytes: []u8 = try lab.PageFlowFile.encode(gpa, flow, kept, network_bytes);
    defer gpa.free(page_bytes);
    // Read back as the page reads it, every weight against the kept's own.
    var arena_state: ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    var failure: FlowKept.ParseFailure = .{ .description = "" };
    var read: lab.PageFlowFile.Read = lab.PageFlowFile.decode(gpa, arena, page_bytes, &failure) catch |err| {
        say(io, "geno_trainer: the page's file not read back - {s}", .{failure.description});
        return err;
    };
    defer read.kept.deinit(gpa);
    try LiveFlow.readNetworks(gpa, &read.kept, read.flow, read.network_bytes);
    const networks: *const lab.KeptNetworks = &kept.networks;
    const read_networks: *const lab.KeptNetworks = &read.kept.networks;
    const autoencoder_steps: f32 =
        largestHalfSteps(networks.autoencoder_weights, read_networks.autoencoder_weights);
    const flow_steps: f32 = largestHalfSteps(networks.flow_weights, read_networks.flow_weights);
    const largest_steps: f32 = @max(autoencoder_steps, flow_steps);
    const is_faithful: bool = largest_steps <= 1;
    if (!is_faithful) {
        say(io, "geno_trainer: refused: the page's file read back {d:.3} half steps of bfloat16 from the kept " ++
            "weights (the autoencoder's {d:.3}, the flow's {d:.3}) - nothing written", .{
            largest_steps,
            autoencoder_steps,
            flow_steps,
        });
        return error.PageFlowUnfaithful;
    }
    const page_path: []const u8 = try runFilePath(gpa, folder, .page_flow);
    defer gpa.free(page_path);
    try writeWhole(gpa, io, page_path, page_bytes);
    const weight_count: usize = networks.autoencoder_weights.len + networks.flow_weights.len;
    say(io, "geno_trainer: the flow for the page written beside it ({s}, {d:.1} MB) - {d} weights in bfloat16, " ++
        "read back as the page reads them, each at most {d:.3} of a half step from the kept one's", .{
        lab.RunFile.page_flow.fileName(),
        _f32(page_bytes.len) / 1.0e6,
        weight_count,
        largest_steps,
    });
}

/// THE FLOW KEPT FOR THE LAB AND THE PAGE, OF A RUN THAT HAS ITS FLOW ALREADY (`--keep-flow`): the run's recipe read,
/// the GPU set up without a window, the flow kept as a run that keeps it beside its tracker keeps it - its takes read,
/// its networks from the run's flow file, the space measured (`keptFlowOf`) - and written beside it: the files the lab
/// samples get-ups from (`writeKeptFlow`), and the one a page samples the flow from (`writePageFlow`). Nothing
/// trained. Memory: scratch with `gpa` and `arena`, freed before the return.
fn runKeepFlow(gpa: Allocator, arena: Allocator, io: Io, folder: []const u8) !Exit {
    const recipe: lab.GenoRun = try readRunParameters(gpa, arena, io, folder) orelse return .refused;
    const reference: lab.ReferenceMotion = recipe.task.reference;
    if (reference.source != .kinematic_flow) {
        say(io, "geno_trainer: refused: the run in {s} has no kinematic flow to keep", .{folder});
        return .refused;
    }
    var database: lab.GetUpDatabase = recipe.task.getup_database;
    database.folder = try databaseFolderOf(arena, folder, database);
    const screen_side: u32 = 64;
    try vulkan_host.startHeadlessWithScreen(screen_side, screen_side);
    defer _ = vulkan_host.shutdown();
    const device: wgpu.DeviceHandle = wgpu.initDevice();
    const queue: wgpu.QueueHandle = wgpu.getQueue(device);
    var pipe: z.Compute(zn_mlp) = try .initGpu(gpa, device, queue, &kernelEntries());
    defer pipe.deinit();
    var body: GenoBody = undefined;
    try body.init(gpa, .{});
    defer body.deinit();
    var kept: FlowKept = try keptFlowOf(gpa, io, folder, &pipe, &body, reference.flow, database);
    defer kept.deinit(gpa);
    try writeKeptFlow(gpa, io, folder, &kept);
    try writePageFlow(gpa, io, folder, &kept, reference.flow);
    return .finished;
}

/// THE FLOW BESIDE THE TRACKER LAID (`LiveFlow.init`) after everything the learner uses (`Resident.buffers_used`,
/// extended past it so that whatever the learner lays out later goes after it), its size said. Memory: as
/// `LiveFlow`'s; the kept is the caller's and outlives it.
fn layLiveFlow(
    gpa: Allocator,
    io: Io,
    pipe: *z.Compute(zn_mlp),
    learner: *SuperTrackLearner,
    kept: *const FlowKept,
    flow: lab.FlowReference,
) !LiveFlow {
    const live: lab.LiveGetUps = flow.live_getups;
    var layout: z.kit_mlp.KitLayout = learner.buffers_used;
    const live_flow: LiveFlow = try .init(gpa, pipe, &layout, kept, flow);
    const added_params: u32 = layout.params_floats - learner.buffers_used.params_floats;
    const added_acts: u32 = layout.acts_floats - learner.buffers_used.acts_floats;
    learner.buffers_used = layout;
    const start_said: []const u8 = switch (flow.space) {
        .frame_latent => "each from its body's pose encoded",
        .chunk_code => "each from its body's pose itself, a chunk's code at a time",
    };
    say(io, "geno_trainer: the flow beside the tracker - {d} get-ups of {d:.1} s side by side, {s}; {d:.1} " ++
        "million parameters and {d:.1} million activations after the learner's", .{
        live.batch,
        live.seconds,
        start_said,
        _f32(added_params) / 1.0e6,
        _f32(added_acts) / 1.0e6,
    });
    return live_flow;
}

/// THE SAMPLER TRIED, at the tracker's start: a batch of get-ups from the kept's trial lies (`FlowKept`) - the lies
/// repeated to fill the batch - each asked to rise as its take rose, read from its head as the probes read theirs
/// (`character_flow.readGetUp`): how many rose, how soon, against their takes, and how long the batch took. What the
/// live get-ups will be given, seen before the first fall asks. Memory: scratch from `gpa`, freed before the return.
fn tryLiveFlowOnTheTakes(
    live_flow: *LiveFlow,
    gpa: Allocator,
    io: Io,
    pipe: *z.Compute(zn_mlp),
) !void {
    const kept: *const FlowKept = live_flow.kept;
    const batch: usize = live_flow.laid.rolloutShape().rollouts;
    const pose_width: usize = kept.pose_statistics.layout.width();
    const trial_count: usize = kept.trial_rises.len;
    const start_poses: []f32 = try gpa.alloc(f32, batch * pose_width);
    defer gpa.free(start_poses);
    const rise_seconds: []f32 = try gpa.alloc(f32, batch);
    defer gpa.free(rise_seconds);
    for (rise_seconds, 0..) |*rise, rollout| {
        const trial: usize = rollout % trial_count;
        const trial_pose: []const f32 = kept.trial_poses[trial * pose_width ..][0..pose_width];
        @memcpy(start_poses[rollout * pose_width ..][0..pose_width], trial_pose);
        rise.* = kept.trial_rises[trial];
    }
    const frames: usize = live_flow.frameCount();
    const poses: []f32 = try gpa.alloc(f32, frames * batch * pose_width);
    defer gpa.free(poses);
    const started_ms: f64 = wgpu.nowMs();
    try live_flow.sampleGetUps(gpa, pipe, start_poses, rise_seconds, poses, null);
    const sampling_seconds: f64 = (wgpu.nowMs() - started_ms) / 1000.0;
    // Each read from its head, as a probe's rollout is.
    const skeleton: z.character_flow.Skeleton = kept.prepared_skeleton;
    const head: usize = skeleton.jointNamed("Head") orelse return error.NoHead;
    const statistics: z.character_flow.PoseStatistics = kept.pose_statistics;
    const bone_count: usize = statistics.layout.bone_count;
    const frame_seconds: f32 = statistics.frame_seconds;
    const heights: []f32 = try gpa.alloc(f32, frames);
    defer gpa.free(heights);
    // A get-up that left the takes is read to where it left and held there: said once, for the batch.
    const diverged: DivergedRollouts = .ofBatch(statistics, poses, batch);
    diverged.sayIfAny(io, "the live flow's trial", batch, frame_seconds);
    var risen: usize = 0;
    var rises_sum: f64 = 0;
    var asked_sum: f64 = 0;
    for (0..batch) |rollout| {
        var motion: z.character_flow.Motion = try .init(gpa, bone_count, frames, frame_seconds);
        defer motion.deinit(gpa);
        const raw: z.character_flow_kit.PoseDisplay = .{};
        _ = try z.character_flow_kit.decodePoseRollout(gpa, statistics, poses, batch, rollout, raw, &motion);
        try z.character_flow.headHeights(gpa, motion, skeleton.parents, head, heights);
        const standing_head: f32 = kept.standing_head;
        const reading: z.character_flow.GetUpReading =
            z.character_flow.readGetUp(heights, frame_seconds, standing_head, live_flow.flow.getup_probe);
        asked_sum += rise_seconds[rollout];
        if (reading.has_risen) {
            risen += 1;
            rises_sum += reading.rise_seconds;
        }
    }
    const mean_rise: f64 = if (risen > 0) rises_sum / _f64(risen) else 0;
    say(io, "geno_trainer: the flow beside the tracker tried on {d} lying frames of the takes - {d} of {d} " ++
        "get-ups rose, in {d:.1} s on average, asked for {d:.1} s; sampled and decoded in {d:.2} s", .{
        trial_count,
        risen,
        batch,
        mean_rise,
        asked_sum / _f64(batch),
        sampling_seconds,
    });
}

// ---- The live get-ups ----

/// THE BODIES' RECENT PAST: every character's pose at each of the last `capacity` decisions, kept on the host as the
/// rounds' acting records them (`robotgpu_host.PoseRecording`, every character named) - a ring, the oldest decision
/// overwritten by the newest. What a kept rise begins with - its body's fall and its lie settling before its get-up
/// was given - and what a live start is prepared over: the body's own frames, rather than its present held. A body's
/// past is only its own episode's decisions (`robotgpu_host.WayStand.episode_decisions`): further back, another
/// episode's body stood elsewhere. Memory: with the `gpa` given to `init`, freed by `deinit`.
const PoseRing = struct {
    /// [decision slot][character][coordinate]: the decision pushed `n`-th in slot `n % capacity`.
    poses: []f32,
    character_count: usize,
    coordinate_count: usize,
    capacity: usize,
    /// The decisions pushed since the run began: the newest in slot `(pushed - 1) % capacity`.
    pushed: u64 = 0,

    /// A ring of `capacity` decisions of `character_count` characters' poses, `coordinate_count` numbers each.
    fn init(
        gpa: Allocator,
        capacity: usize,
        character_count: usize,
        coordinate_count: usize,
    ) !PoseRing {
        const poses: []f32 = try gpa.alloc(f32, capacity * character_count * coordinate_count);
        @memset(poses, 0);
        const ring: PoseRing = .{
            .poses = poses,
            .character_count = character_count,
            .coordinate_count = coordinate_count,
            .capacity = capacity,
        };
        return ring;
    }

    fn deinit(ring: *PoseRing, gpa: Allocator) void {
        gpa.free(ring.poses);
        ring.* = undefined;
    }

    /// One decision's poses - every character's, in order - pushed as the newest, over the oldest once the ring is
    /// full.
    fn push(ring: *PoseRing, decision_poses: []const f32) void {
        const decision_floats: usize = ring.character_count * ring.coordinate_count;
        assertf(decision_poses.len == decision_floats, @src(), "a decision of {d} numbers for {d}", .{
            decision_poses.len,
            decision_floats,
        });
        const slot: usize = @intCast(ring.pushed % ring.capacity);
        @memcpy(ring.poses[slot * decision_floats ..][0..decision_floats], decision_poses);
        ring.pushed += 1;
    }

    /// How far back a character's past reaches in decisions: the decisions its episode has run, as many as the ring
    /// holds.
    fn pastOf(ring: *const PoseRing, episode_decisions: u32) usize {
        const held: usize = @intCast(@min(ring.pushed, ring.capacity));
        return @min(held, @as(usize, episode_decisions));
    }

    /// Character `character`'s pose `back` decisions before the newest - 0 the newest - within what the ring holds.
    fn poseBack(ring: *const PoseRing, character: usize, back: usize) []const f32 {
        const held: usize = @intCast(@min(ring.pushed, ring.capacity));
        assertf(back < held, @src(), "a pose {d} decisions back of {d} held", .{ back, held });
        const decision: u64 = ring.pushed - 1 - back;
        const slot: usize = @intCast(decision % ring.capacity);
        const decision_floats: usize = ring.character_count * ring.coordinate_count;
        const coordinate_count: usize = ring.coordinate_count;
        return ring.poses[slot * decision_floats + character * coordinate_count ..][0..coordinate_count];
    }
};

/// THE LIVE GET-UPS' LOOP (`lab.LiveGetUps`), run once a round before the round's acting (`serveRound`): the tracker's
/// own falls given get-ups the kept flow samples from where they lie, each written into a slot (`LiveSlots`) and
/// begun as its character's way - a rise the ways' rule keeps while the body is down and leaves for a walk or home
/// once it is up (`robotgpu_host.PlannerWays.commitLiveRise`):
///
///     the past        every character's poses the round before recorded, one a decision
///                     (`robotgpu_host.PoseRecording`), pushed on the bodies' recent past (`PoseRing`); each live
///                     slot's character's kept on its slot too: the body's own rise, begun with its past
///     the stands      where every character stands, read back at once (`Sim.readWayStands`); the slots' books kept
///                     by it (`LiveSlots.noteStands`)
///     the endings     each live get-up whose character left its slot ended - risen on it, or lost with its episode -
///                     and each risen one kept among the chosen: the get-up's capture, and the body's rise beside it
///                     (`endGetUps`)
///     the candidates  coming back (in an aftermath or on a way, outside a blend) in an episode drawn among the served
///                     share, followed by no planner, on no live get-up, down as the rule reads one - the lane's
///                     fallen starts first, then the others
///     the still       the candidates' velocities read back: the root slower than the bar, every turning rate under
///                     its bar; as many as the batch holds bodies (`lab.LiveGetUps.bodiesPerBatch`) and the free slots
///                     take, in that order
///     the starts      each body's coordinates read back, prepared over its own past on the ring - the flow's frame
///                     time apart, within its episode (`fillStartWindow`) - read into the flow's frame
///                     (`geno.flowPoseOfRagdoll`), asked to rise in the seconds the actor took from the takes' nearest
///                     lie (`FlowKept.riseSecondsOf`), and copied into the rows of its candidates
///                     (`lab.GetUpMaker.readStart`)
///     the get-ups     the batch sampled and decoded beside the learner (`LiveFlow.sampleGetUps`); each row decoded
///                     with the tracker's display and read from its head (`character_flow.readGetUp`); one that rose
///                     cut once up for the hold, copied onto Geno and audited (`lab.GetUpMaker.makeOfRollout`); the
///                     best of each body's candidates given (`lab.chooseGetUp`)
///     the ways        each one given written into a free slot, its three copies on the device renewed, and begun in
///                     its world from its first frame, placed on the body's own trajectory frame - the frame the
///                     get-up began from is the body's own pose
///
/// The worlds given a way are observed again, so their next decision reads it; the round's acting records every
/// character, one pose a decision, for the next round's past. A body none of whose candidates rose, or was kept by the
/// audit, keeps what the rule gives it at the next replan (`Sim.orderRuledWays`), counted apart.
///
/// THE PIECES THE STEPS DRAW ON, AND WHERE THEY LIVE:
///
///     the recipe          `lab.LiveGetUps`: the batch, the slots, the candidates, the past kept, the still bars
///     the sampler         `lab.LiveFlow`: the kept flow laid on the training's pipe, beside the learner's networks
///     the host's half     `lab.GetUpMaker`: a body's window read as a start; a sampled rollout made a candidate
///     the choice          `lab.chooseGetUp`: the candidate furthest inside the audit's bars
///     the slots           `LiveSlots`: clips past the run's others, rewritten in place - free, live, aging
///     the past            `PoseRing`, filled from `robotgpu_host.PoseRecording`: every body's last poses
///     the way             `robotgpu_host.PlannerWays.commitLiveRise`: a slot begun as a body's way
///     the probe           `LiveProbeRises`, through `LiveRiseDesk`: the same steps for the judge's fallen starts
///     the lab             `lab.BodyGetUps`: the same steps for the one character the lab shows
///
/// Memory: the scratch, the making, the recording and the rises with the `gpa` given to `init`, freed by `deinit`; the
/// flow and the slots are the caller's and outlive it.
const LiveGetUpLoop = struct {
    live_flow: *LiveFlow,
    slots: *LiveSlots,
    live: lab.LiveGetUps,
    /// The host's half of every get-up: a start read, a rollout made a candidate (`lab.GetUpMaker`).
    maker: GetUpMaker,
    /// Per character: where it stands, its world, and - the candidates - the characters in the order they are served.
    stands: []robotgpu_host.WayStand,
    worlds: []u32,
    candidates: []u32,
    /// Per character: since when it is down (`DownSince`), and whether this round found it a candidate.
    down_since: []DownSince,
    down_marks: []bool,
    /// Every character's block of coordinates and of velocities, as the device's world arrays hold them.
    positions: []f32,
    velocities: []f32,
    /// Per body served: who it is for. Per row of the batch: its start and the seconds it is asked to rise in - a
    /// body's candidates' rows side by side; the batch's poses as they are decoded ([frame][rollout][number]); one
    /// body's candidates made and the batch's rows they were sampled in (`lab.GetUpMaker.makeBest`); the ways' orders.
    served: []Served,
    start_poses: []f32,
    rise_seconds: []f32,
    poses: []f32,
    made: []GetUpCandidate,
    made_rollouts: []usize,
    orders: []robotgpu.WorldWayOrder,
    /// THE CHOSEN, per slot: the capture of the get-up written into it, as BVH text - what is kept if its character
    /// rises on it (`endGetUps`); empty for a slot with none. The slots that ended at the books' last keeping. The
    /// folder the chosen are written into (`lab.RunFile.chosen_getups`), its path; null where none are kept.
    captures: [][]const u8,
    ended: []LiveSlots.Ended,
    chosen_folder: ?[]const u8,
    /// THE NOISE OF THE CHOSEN (`lab.ChosenNoise`), where chosen get-ups are kept in the chunk code: the batch's noise
    /// as it was sampled under (`LiveFlow.sampleGetUps`); per slot, its get-up's - the given candidate's row, chunk
    /// after chunk (`ChunkCodeFlow.rolloutNoiseOf`), `slot_noise_floats` a slot - and the seconds from its rise's first
    /// pose to the get-up's first frame: what is written beside the pair if its character rises on it, for a refit
    /// paired (`lab.ChosenTakes.paired`). Empty, and `slot_noise_floats` 0, where none is kept.
    batch_noise: []f32,
    slot_noises: []f32,
    slot_noise_floats: usize,
    rise_starts: []f32,
    /// THE BODIES' PAST AND THEIR OWN RISES: the recording the round's acting keeps (`robotgpu_host.PoseRecording`) -
    /// every character named, in order, in `recorded_worlds` - pushed on the bodies' recent past (`past`); and per slot
    /// the poses its character has had, one a decision (`decision_seconds` apart), from `past_decisions` before its
    /// get-up began - its fall and its lie settling, within its episode - through its rise: what is written beside the
    /// get-up among the chosen if it rises on it, at the decisions' clock it was recorded at. THE TWO CLOCKS: the
    /// flow's frames - the takes', the minute's - are `frame_in_decisions` of a decision apart (a sixtieth of a second
    /// against a thirtieth: half a decision). A live start's past is read at the frames' clock, a frame between two
    /// decisions read between their poses (`poseDecisionsBack`).
    recording: robotgpu_host.PoseRecording,
    recorded_worlds: []u32,
    past: PoseRing,
    past_decisions: usize,
    rises: []ArrayList(f32),
    decision_seconds: f32,
    frame_in_decisions: f32,
    totals: Totals = .{},
    said_at_round: u64 = 0,

    /// A body a row of the batch is sampled for: its character among the learner's, its world, where it stood.
    const Served = struct {
        character: u32,
        world: u32,
        stand: robotgpu_host.WayStand,
    };

    /// THE LOOP's COUNTS since the run's start: the bodies sampled get-ups for, each counted once by what its
    /// candidates came to - given as a way, none whose head rose, every risen one refused by the audit on Geno - and
    /// the still bodies that found no room - no free slot, or past the batch; then those given that ended, their
    /// character risen on them or lost with its episode, and the risen whose captures were written among the chosen.
    const Totals = struct {
        sampled: u64 = 0,
        given: u64 = 0,
        not_risen: u64 = 0,
        refused: u64 = 0,
        waited: u64 = 0,
        risen: u64 = 0,
        lost: u64 = 0,
        chosen: u64 = 0,
        /// THE STILL (B569): the down periods that came still, each counted once, and the decisions they took, summed
        /// (`DownSince`).
        stilled: u64 = 0,
        still_decisions: u64 = 0,
    };

    /// WHEN A BODY WAS FIRST SEEN DOWN (B569): for each character, whether a round found it a candidate - down, of
    /// the served share, free of planners and live get-ups - in which episode and at which decision that round began,
    /// and whether that down period has come still yet: its time from down to still counted once. Down from the first
    /// round the loop found it so, still at the first it read it still - a round is the resolution.
    const DownSince = struct {
        is_down: bool = false,
        /// The episode the period was noted in; none before the first.
        episode: ?u32 = null,
        decision: u64 = 0,
        came_still: bool = false,
    };

    /// The totals said every so many rounds.
    const say_every_rounds: u64 = 200;

    /// The loop for `live_flow`'s get-ups and `slots`, beside `simulator` and `learner` as `teacher` made them: the
    /// slots' span the longer of the replay ring's and the candidates' ring's (a lookahead kept a replan), the making
    /// as the recipe shows its get-ups (`lab.GetUpMaker`: the copy turned around through the kept's capture of the
    /// takes' first frame, the tracker's display, the hold, the audit's bars), every scratch sized for the characters
    /// and the batch, and - where the recipe keeps chosen get-ups - their folder made in the run's `folder`.
    fn init(
        gpa: Allocator,
        io: Io,
        folder: []const u8,
        body: *const GenoBody,
        live_flow: *LiveFlow,
        slots: *LiveSlots,
        learner: *const SuperTrackLearner,
        teacher: lab.Teacher,
        simulator: *const robotgpu_host.Sim,
    ) !LiveGetUpLoop {
        const kept: *const FlowKept = live_flow.kept;
        const flow: lab.FlowReference = live_flow.flow;
        const live: lab.LiveGetUps = flow.live_getups;
        // The slots' span: no record of a slot is left in either ring once it has passed.
        const ring_span: u64 = learner.data.ring.capacity;
        const lookaheads_kept: u64 = if (learner.candidate_recording) |recording| recording.lookaheads_kept else 0;
        const candidates_span: u64 = lookaheads_kept * teacher.planning.replan_interval;
        slots.span_decisions = @max(ring_span, candidates_span);
        // The making, as the phase shows its get-ups.
        var maker: GetUpMaker = try .init(gpa, &body.imported, kept, flow);
        errdefer maker.deinit(gpa);
        // The scratch.
        const device_acting: SuperTrackLearner.DeviceActing = learner.device_acting.?;
        const character_count: usize = device_acting.books.envs;
        const batch: usize = live.batch;
        const pose_width: usize = kept.pose_statistics.layout.width();
        const frames: usize = live_flow.frameCount();
        const coordinate_count: usize = learner.fleet.m.coordinate_count;
        const position_floats: usize = character_count * simulator.worldBlockFloats("joint_positions");
        const velocity_floats: usize = character_count * simulator.worldBlockFloats("joint_velocities");
        const stands: []robotgpu_host.WayStand = try gpa.alloc(robotgpu_host.WayStand, character_count);
        errdefer gpa.free(stands);
        const worlds: []u32 = try gpa.alloc(u32, character_count);
        errdefer gpa.free(worlds);
        const candidates: []u32 = try gpa.alloc(u32, character_count);
        errdefer gpa.free(candidates);
        const down_since: []DownSince = try gpa.alloc(DownSince, character_count);
        errdefer gpa.free(down_since);
        @memset(down_since, .{});
        const down_marks: []bool = try gpa.alloc(bool, character_count);
        errdefer gpa.free(down_marks);
        const positions: []f32 = try gpa.alloc(f32, position_floats);
        errdefer gpa.free(positions);
        const velocities: []f32 = try gpa.alloc(f32, velocity_floats);
        errdefer gpa.free(velocities);
        const served: []Served = try gpa.alloc(Served, batch);
        errdefer gpa.free(served);
        const start_poses: []f32 = try gpa.alloc(f32, batch * pose_width);
        errdefer gpa.free(start_poses);
        const rise_seconds: []f32 = try gpa.alloc(f32, batch);
        errdefer gpa.free(rise_seconds);
        const poses: []f32 = try gpa.alloc(f32, frames * batch * pose_width);
        errdefer gpa.free(poses);
        const made: []GetUpCandidate = try gpa.alloc(GetUpCandidate, live.candidates);
        errdefer gpa.free(made);
        const made_rollouts: []usize = try gpa.alloc(usize, live.candidates);
        errdefer gpa.free(made_rollouts);
        const orders: []robotgpu.WorldWayOrder = try gpa.alloc(robotgpu.WorldWayOrder, batch);
        errdefer gpa.free(orders);
        // The chosen: a capture's room a slot, the endings' a slot, and their folder.
        const slot_count: usize = slots.states.len;
        const captures: [][]const u8 = try gpa.alloc([]const u8, slot_count);
        errdefer gpa.free(captures);
        @memset(captures, &.{});
        const ended: []LiveSlots.Ended = try gpa.alloc(LiveSlots.Ended, slot_count);
        errdefer gpa.free(ended);
        const chosen_folder: ?[]const u8 = if (live.most_chosen > 0) made: {
            const path: []const u8 = try runFilePath(gpa, folder, .chosen_getups);
            errdefer gpa.free(path);
            try Io.Dir.cwd().createDirPath(io, path);
            break :made path;
        } else null;
        errdefer if (chosen_folder) |path| {
            gpa.free(path);
        };
        // The noise of the chosen: the chunk code's, where the chosen are kept.
        const keeps_noise: bool = chosen_folder != null and live_flow.laid == .chunk_code;
        const batch_noise_floats: usize = if (keeps_noise) live_flow.noiseFloats() else 0;
        const slot_noise_floats: usize = batch_noise_floats / batch;
        const batch_noise: []f32 = try gpa.alloc(f32, batch_noise_floats);
        errdefer gpa.free(batch_noise);
        const slot_noises: []f32 = try gpa.alloc(f32, slot_count * slot_noise_floats);
        errdefer gpa.free(slot_noises);
        const rise_starts: []f32 = try gpa.alloc(f32, slot_count);
        errdefer gpa.free(rise_starts);
        @memset(rise_starts, 0);
        // The past and the rises: the recording's room for a round's decisions of every character, each named in it
        // in order; the ring, as long as a kept rise's past and a start's window reach; and a rise a slot.
        const round_decisions: usize = learner.options.collect;
        const recorded_poses: []f32 = try gpa.alloc(f32, round_decisions * character_count * coordinate_count);
        errdefer gpa.free(recorded_poses);
        const recorded_worlds: []u32 = try gpa.alloc(u32, character_count);
        errdefer gpa.free(recorded_worlds);
        for (recorded_worlds, device_acting.first_world..) |*world, character_world| {
            world.* = @intCast(character_world);
        }
        const decision_seconds: f32 = learner.fleet.decisionSeconds();
        const frame_seconds: f32 = kept.pose_statistics.frame_seconds;
        const frame_in_decisions: f32 = frame_seconds / decision_seconds;
        const past_decisions: usize = @round(live.past_seconds / decision_seconds);
        const window_frames_back: f32 = @floatFromInt(GetUpMaker.window_frames - 1);
        const window_decisions: usize = @ceil(window_frames_back * frame_in_decisions);
        const ring_decisions: usize = @max(past_decisions, window_decisions, 1);
        var past: PoseRing = try .init(gpa, ring_decisions, character_count, coordinate_count);
        errdefer past.deinit(gpa);
        const rises: []ArrayList(f32) = try gpa.alloc(ArrayList(f32), slot_count);
        errdefer gpa.free(rises);
        @memset(rises, .empty);
        const recording: robotgpu_host.PoseRecording = .{
            .worlds = recorded_worlds,
            .coordinate_count = @intCast(coordinate_count),
            .poses = recorded_poses,
        };
        // A run started again numbers its chosen on from those its earlier starts wrote.
        var totals: Totals = .{};
        if (chosen_folder) |path| {
            const entries: []native_os.FolderEntry = try native_os.listFolder(gpa, io, path);
            defer native_os.freeFolderEntries(gpa, entries);
            for (entries) |entry| {
                const is_chosen: bool = entry.kind == .file and startsWith(u8, entry.name, "chosen_getup_");
                totals.chosen += @intFromBool(is_chosen);
            }
        }
        const loop: LiveGetUpLoop = .{
            .live_flow = live_flow,
            .slots = slots,
            .live = live,
            .maker = maker,
            .stands = stands,
            .worlds = worlds,
            .candidates = candidates,
            .down_since = down_since,
            .down_marks = down_marks,
            .positions = positions,
            .velocities = velocities,
            .served = served,
            .start_poses = start_poses,
            .rise_seconds = rise_seconds,
            .poses = poses,
            .made = made,
            .made_rollouts = made_rollouts,
            .orders = orders,
            .captures = captures,
            .ended = ended,
            .chosen_folder = chosen_folder,
            .batch_noise = batch_noise,
            .slot_noises = slot_noises,
            .slot_noise_floats = slot_noise_floats,
            .rise_starts = rise_starts,
            .recording = recording,
            .recorded_worlds = recorded_worlds,
            .past = past,
            .past_decisions = past_decisions,
            .rises = rises,
            .decision_seconds = decision_seconds,
            .frame_in_decisions = frame_in_decisions,
            .totals = totals,
        };
        return loop;
    }

    fn deinit(loop: *LiveGetUpLoop, gpa: Allocator) void {
        for (loop.rises) |*rise| {
            rise.deinit(gpa);
        }
        gpa.free(loop.rises);
        loop.past.deinit(gpa);
        gpa.free(loop.recorded_worlds);
        gpa.free(loop.recording.poses);
        gpa.free(loop.rise_starts);
        gpa.free(loop.slot_noises);
        gpa.free(loop.batch_noise);
        if (loop.chosen_folder) |path| {
            gpa.free(path);
        }
        gpa.free(loop.ended);
        for (loop.captures) |capture| {
            gpa.free(capture);
        }
        gpa.free(loop.captures);
        gpa.free(loop.orders);
        gpa.free(loop.made_rollouts);
        gpa.free(loop.made);
        gpa.free(loop.poses);
        gpa.free(loop.rise_seconds);
        gpa.free(loop.start_poses);
        gpa.free(loop.served);
        gpa.free(loop.velocities);
        gpa.free(loop.positions);
        gpa.free(loop.down_marks);
        gpa.free(loop.down_since);
        gpa.free(loop.candidates);
        gpa.free(loop.worlds);
        gpa.free(loop.stands);
        loop.maker.deinit(gpa);
        loop.* = undefined;
    }

    /// THE CANDIDATES into `loop.candidates`, the characters in the order they are served - the lane's fallen starts
    /// first, then the others, each in the characters' order: every character standing as `loop.stands` says (the
    /// worlds from `first_character` on) that comes back, in an episode drawn among the served share
    /// (`lab.LiveGetUps.serve_share`), is followed by none of `planning`'s planners, is on no live get-up, and is down
    /// as `ways`' rule reads one. How many there are.
    fn findCandidates(
        loop: *LiveGetUpLoop,
        ways: *robotgpu_host.PlannerWays,
        planning: *const robotgpu_host.Planning,
        fleet: *const track.Fleet,
        first_character: u32,
    ) usize {
        const planner_worlds: []const u32 = planning.planners();
        var candidate_count: usize = 0;
        const fallen_first = [2]bool{ true, false };
        for (fallen_first) |takes_fallen_starts| {
            for (loop.stands, 0..) |stand, character| {
                const is_fallen_start: bool = fleet.start_kinds[character] == .fallen;
                if (is_fallen_start != takes_fallen_starts) {
                    continue;
                }
                if (!stand.choosesWay()) {
                    continue;
                }
                const world: u32 = first_character + _u32(character);
                const share_draw: f32 = rbt.drawUniform(fleet.draw_seed, world, stand.episode, .live_getup_share, 0);
                if (share_draw >= loop.live.serve_share) {
                    continue;
                }
                if (indexOfScalar(u32, planner_worlds, world) != null) {
                    continue;
                }
                if (loop.slots.isLive(world)) {
                    continue;
                }
                if (!ways.isDown(stand)) {
                    continue;
                }
                loop.candidates[candidate_count] = @intCast(character);
                candidate_count += 1;
            }
        }
        return candidate_count;
    }

    /// THE BODIES DOWN (B569), at the round that begins at `decision`: each of the first `candidate_count` candidates
    /// down since the decision a round first found it so in its episode - noted now where it was not; every other
    /// character no longer down. A FALLEN START's first period down in its episode is the lie it began in (its kind,
    /// `fleet.start_kinds`): at rest from the start, it is noted as come still already, for it says nothing of how
    /// long a body takes to settle after a fall. Its later periods, falls after a rise, are counted as any.
    fn noteDown(
        loop: *LiveGetUpLoop,
        fleet: *const track.Fleet,
        candidate_count: usize,
        decision: u64,
    ) void {
        @memset(loop.down_marks, false);
        for (loop.candidates[0..candidate_count]) |character| {
            loop.down_marks[character] = true;
            const episode: u32 = loop.stands[character].episode;
            const down: *DownSince = &loop.down_since[character];
            const is_new_episode: bool = if (down.episode) |noted_episode| noted_episode != episode else true;
            const is_new_down: bool = !down.is_down or is_new_episode;
            if (is_new_down) {
                const is_start_lie: bool = is_new_episode and fleet.start_kinds[character] == .fallen;
                down.* = .{ .is_down = true, .episode = episode, .decision = decision, .came_still = is_start_lie };
            }
        }
        for (loop.down_since, loop.down_marks) |*down, is_candidate| {
            if (!is_candidate) {
                down.is_down = false;
            }
        }
    }

    /// THE STILL AMONG THE FIRST `candidate_count` CANDIDATES (`isStill`, their velocities read into
    /// `loop.velocities`, `velocity_floats` a character), into `loop.served` in the candidates' order - at most
    /// `room` of them; the still past the room counted as waiting. How many are served. A down period read still for
    /// the first time, at the round that begins at `decision`, is counted with the decisions since it was found down
    /// (`DownSince`, B569).
    fn chooseStill(
        loop: *LiveGetUpLoop,
        candidate_count: usize,
        velocity_floats: usize,
        dof_count: usize,
        first_character: u32,
        room: usize,
        decision: u64,
    ) usize {
        var served_count: usize = 0;
        var still_count: usize = 0;
        for (loop.candidates[0..candidate_count]) |character| {
            const velocities: []const f32 = loop.velocities[character * velocity_floats ..][0..dof_count];
            if (!loop.live.isStill(velocities)) {
                continue;
            }
            still_count += 1;
            const down: *DownSince = &loop.down_since[character];
            const comes_still_now: bool = down.is_down and !down.came_still;
            if (comes_still_now) {
                down.came_still = true;
                loop.totals.stilled += 1;
                loop.totals.still_decisions += decision - down.decision;
            }
            if (served_count == room) {
                continue;
            }
            loop.served[served_count] = .{
                .character = character,
                .world = first_character + character,
                .stand = loop.stands[character],
            };
            served_count += 1;
        }
        loop.totals.waited += still_count - served_count;
        return served_count;
    }

    /// THE BATCH's STARTS: each served body's coordinates (its block of `loop.positions`, `position_floats` a
    /// character, `coordinate_count` of them its pose) its present, prepared over its own past (`fillStartWindow`) and
    /// read as its start into every row of its candidates (`lab.GetUpMaker.readStartIntoRows`); the batch's rows past
    /// the served bodies' the first one's again - sampled, never read. Scratch from `gpa`, freed before the return.
    fn readStarts(
        loop: *LiveGetUpLoop,
        gpa: Allocator,
        served_count: usize,
        position_floats: usize,
        coordinate_count: usize,
    ) !void {
        const pose_width: usize = loop.live_flow.kept.pose_statistics.layout.width();
        const candidate_count: usize = loop.live.candidates;
        const starts: []f32 = loop.start_poses;
        const seconds: []f32 = loop.rise_seconds;
        for (loop.served[0..served_count], 0..) |served, body| {
            const character: usize = served.character;
            const coordinates: []const f32 = loop.positions[character * position_floats ..][0..coordinate_count];
            loop.fillStartWindow(character, served.stand.episode_decisions, coordinates);
            const first_row: usize = body * candidate_count;
            _ = try loop.maker.readStartIntoRows(gpa, starts, seconds, first_row, candidate_count);
        }
        const used_rows: usize = served_count * candidate_count;
        const unused_rows: usize = loop.live.batch - used_rows;
        GetUpMaker.copyStartRows(starts, seconds, pose_width, 0, used_rows, unused_rows);
    }

    /// THE SERVED GET-UPS GIVEN, from the batch's decoded poses: each served body's best candidates made on Geno -
    /// each decoded with the tracker's display, read from its head, risen made a clip and audited, every one or the
    /// best of a cheap reading (`lab.GetUpMaker.makeBest`) - and the best made (`lab.chooseGetUp`) begun in a free slot
    /// as the body's way (`beginInFreeSlot`), its row of the batch with it; a body given none counted by why. How many
    /// ways were ordered, in `loop.orders`. Scratch from `gpa`, freed before the return.
    fn giveGetUps(
        loop: *LiveGetUpLoop,
        gpa: Allocator,
        simulator: *robotgpu_host.Sim,
        ways: *robotgpu_host.PlannerWays,
        learner: *SuperTrackLearner,
        served_count: usize,
    ) !usize {
        const batch: usize = loop.live.batch;
        const candidate_count: usize = loop.live.candidates;
        var order_count: usize = 0;
        for (loop.served[0..served_count], 0..) |served, body| {
            const first_rollout: usize = body * candidate_count;
            const made_count: usize =
                try loop.maker.makeBest(gpa, loop.poses, batch, first_rollout, loop.made, loop.made_rollouts);
            const made_candidates: []GetUpCandidate = loop.made[0..made_count];
            defer freeCandidates(made_candidates);
            const chosen: usize = switch (chooseGetUp(made_candidates)) {
                .given => |index| index,
                .not_risen => {
                    loop.totals.not_risen += 1;
                    continue;
                },
                .refused => {
                    loop.totals.refused += 1;
                    continue;
                },
            };
            const made: *const GetUpClip = &made_candidates[chosen].made.getup;
            const row: usize = loop.made_rollouts[chosen];
            loop.orders[order_count] = try loop.beginInFreeSlot(gpa, simulator, ways, learner, served, made, row);
            order_count += 1;
            loop.totals.given += 1;
        }
        return order_count;
    }

    /// A GIVEN GET-UP BEGUN AS `served`'s WAY: `made` written into a free slot (`LiveSlots.write`) - one is free, the
    /// batch was cut to the free slots - and its capture kept beside it, among the chosen should its character rise
    /// on it (`endGetUps`), with the noise its candidate's row of the batch (`row`) was sampled under where the loop
    /// keeps it; the body's rise begun anew from its own past (`beginRiseWithPast`), the get-up's first frame that
    /// many decisions into it; the slot's clip renewed in the simulator's tables, the learner's and the fleet's roots;
    /// the way committed to - from the clip's first frame, the body's own pose, placed on the body's own trajectory
    /// frame - and the slot live on the body's world. The way's order, for the device. Scratch from `gpa`, freed
    /// before the return.
    fn beginInFreeSlot(
        loop: *LiveGetUpLoop,
        gpa: Allocator,
        simulator: *robotgpu_host.Sim,
        ways: *robotgpu_host.PlannerWays,
        learner: *SuperTrackLearner,
        served: Served,
        made: *const GetUpClip,
        row: usize,
    ) !robotgpu.WorldWayOrder {
        const fleet: *track.Fleet = learner.fleet;
        const slot: usize = loop.slots.firstFree() orelse {
            assertUnreachable(@src(), "a get-up served with no slot free", .{});
            unreachable;
        };
        loop.slots.write(slot, &made.clip);
        if (loop.chosen_folder != null) {
            const capture_text: []u8 = try codecs.bvh.encode(gpa, made.capture);
            gpa.free(loop.captures[slot]);
            loop.captures[slot] = capture_text;
        }
        if (loop.slot_noise_floats > 0) {
            const code_flow: *const ChunkCodeFlow = &loop.live_flow.laid.chunk_code.code_flow;
            code_flow.rolloutNoiseOf(loop.batch_noise, row, loop.slotNoise(slot));
        }
        const past_count: usize =
            try loop.beginRiseWithPast(gpa, slot, served.character, served.stand.episode_decisions);
        loop.rise_starts[slot] = _f32(past_count) * loop.decision_seconds;
        const clip_index: usize = loop.slots.clipOf(slot);
        try simulator.writeClipFrames(gpa, fleet, clip_index);
        try learner.data.uploadClipTable(fleet, clip_index);
        fleet.refreshClipRoots(clip_index);
        const body_trajectory: rbt.Pose = rbt.trajectoryOf(served.stand.body.root);
        const way: rbt.Way = .{
            .clip = @intCast(clip_index),
            .frame = 0,
            .trajectory = .ofFloorPose(body_trajectory),
        };
        const order: robotgpu.WorldWayOrder = ways.commitLiveRise(served.world, served.stand, way);
        loop.slots.states[slot] = .{ .live = .{ .world = served.world, .episode = served.stand.episode } };
        return order;
    }

    /// THE POSES THE ROUND's ACTING RECORDED (`recording`, every character in order): each decision's pushed on the
    /// bodies' recent past (`past`), and each live slot's character's appended to its slot's rise, one a decision in
    /// order - the slots as the round's acting found them, unchanged since - then the recording emptied, so no pose is
    /// kept twice. A character's index is its world's place after `first_character`'s. The rises grow with `gpa`.
    fn keepRecordedPoses(
        loop: *LiveGetUpLoop,
        gpa: Allocator,
        first_character: u32,
    ) !void {
        const recording: *robotgpu_host.PoseRecording = &loop.recording;
        const decision_floats: usize = recording.worlds.len * recording.coordinate_count;
        for (0..recording.decisions_recorded) |decision| {
            const decision_poses: []const f32 = recording.poses[decision * decision_floats ..][0..decision_floats];
            loop.past.push(decision_poses);
        }
        for (loop.slots.states, loop.rises) |state, *rise| {
            const live_on: LiveSlots.LiveOn = switch (state) {
                .live => |on| on,
                .free, .aging => continue,
            };
            const character: usize = live_on.world - first_character;
            for (0..recording.decisions_recorded) |decision| {
                try rise.appendSlice(gpa, recording.poseAt(decision, character));
            }
        }
        recording.decisions_recorded = 0;
    }

    /// A SLOT's RISE BEGUN WITH ITS BODY's PAST: emptied, then `character`'s last `past_decisions` poses on the ring,
    /// oldest first - as many as its episode has run (`episode_decisions`) - its fall and its lie settling before its
    /// get-up was given. The rise goes on, the next decision's pose on, as the rounds record it (`keepRecordedPoses`):
    /// the ring's newest is the decision before the body's present, the recording's first the present - the pose the
    /// get-up's first frame is. How many past poses it begins with: the get-up's first frame's place in the rise.
    /// Grows with `gpa`.
    fn beginRiseWithPast(
        loop: *LiveGetUpLoop,
        gpa: Allocator,
        slot: usize,
        character: usize,
        episode_decisions: u32,
    ) !usize {
        const rise: *ArrayList(f32) = &loop.rises[slot];
        rise.clearRetainingCapacity();
        const past_count: usize = @min(loop.past_decisions, loop.past.pastOf(episode_decisions));
        var back: usize = past_count;
        while (back > 0) {
            back -= 1;
            try rise.appendSlice(gpa, loop.past.poseBack(character, back));
        }
        return past_count;
    }

    /// Slot `slot`'s get-up's noise (`slot_noises`).
    fn slotNoise(loop: *const LiveGetUpLoop, slot: usize) []f32 {
        return loop.slot_noises[slot * loop.slot_noise_floats ..][0..loop.slot_noise_floats];
    }

    /// A BODY's POSE `back` WHOLE DECISIONS BEFORE ITS PRESENT: the present itself (`coordinates`) at 0, else its pose
    /// on the ring (`past`), whose newest is the decision before the present.
    fn pastPose(
        loop: *const LiveGetUpLoop,
        character: usize,
        coordinates: []const f32,
        back: usize,
    ) []const f32 {
        if (back == 0) {
            return coordinates;
        }
        return loop.past.poseBack(character, back - 1);
    }

    /// A BODY's POSE `decisions_back` DECISIONS BEFORE ITS PRESENT, a time that may fall between two decisions: at a
    /// whole number the pose then (`pastPose`); between two, the pose that share of the way from the newer pose to
    /// the older (`rbt.interpolatePose`, each joint along its own path - a ball's turn along the shortest arc). No
    /// further back than the past its episode has on the ring (`episode_reach`, `PoseRing.pastOf`): a time before
    /// that reads the oldest pose of its episode there. Into `out`.
    fn poseDecisionsBack(
        loop: *const LiveGetUpLoop,
        character: usize,
        coordinates: []const f32,
        episode_reach: usize,
        decisions_back: f32,
        out: []f32,
    ) void {
        const reach_decisions: f32 = @floatFromInt(episode_reach);
        const back: f32 = @min(decisions_back, reach_decisions);
        const newer_back: usize = @floor(back);
        const newer_back_decisions: f32 = @floatFromInt(newer_back);
        const share_to_older: f32 = back - newer_back_decisions;
        const newer: []const f32 = loop.pastPose(character, coordinates, newer_back);
        if (share_to_older == 0) {
            @memcpy(out, newer);
            return;
        }
        const older: []const f32 = loop.pastPose(character, coordinates, newer_back + 1);
        const model: *const rbt.Model = &loop.maker.baking.imported.model;
        rbt.interpolatePose(model, newer, older, share_to_older, out);
    }

    /// THE WINDOW A LIVE START IS PREPARED OVER (`GetUpMaker.window`, read by `GetUpMaker.readStart`): its frames the
    /// flow's frame time apart, oldest first, the last the body's present (`coordinates`), each earlier one its pose a
    /// frame's time further back (`frame_in_decisions` decisions, `poseDecisionsBack`) - at a flow frame of half a
    /// decision every second frame a decision's own pose, every other one between two. A frame further back than its
    /// episode reaches on the ring (`episode_decisions`) holds the episode's oldest pose there: a body fallen in the
    /// episode's first second has no earlier motion to read.
    fn fillStartWindow(
        loop: *LiveGetUpLoop,
        character: usize,
        episode_decisions: u32,
        coordinates: []const f32,
    ) void {
        const maker: *GetUpMaker = &loop.maker;
        const coordinate_count: usize = maker.coordinate_count;
        const frame_count: usize = GetUpMaker.window_frames;
        const reach: usize = loop.past.pastOf(episode_decisions);
        for (0..frame_count) |frame| {
            const frame_pose: []f32 = maker.window[frame * coordinate_count ..][0..coordinate_count];
            const frames_back: f32 = @floatFromInt(frame_count - 1 - frame);
            const decisions_back: f32 = frames_back * loop.frame_in_decisions;
            loop.poseDecisionsBack(character, coordinates, reach, decisions_back, frame_pose);
        }
    }

    /// THE BODY's OWN RISE AS BVH TEXT: `poses` - the body's coordinates a decision apart, from its past before its
    /// get-up was given (`beginRiseWithPast`) through its rise - made a take of the flow's skeleton as a start's pose
    /// is read (`geno.takeOfRagdollPoses`, the copy turned around) and written as a capture of it
    /// (`character_flow.captureOfTake`), at the decisions' clock it was recorded at: what reads it reads it at the
    /// takes' (`character_flow.resampleTake`). The text from `gpa`, the caller's; the scratch freed before the return.
    fn riseText(loop: *const LiveGetUpLoop, gpa: Allocator, poses: []const f32) ![]u8 {
        const kept: *const FlowKept = loop.live_flow.kept;
        var take: z.character_flow.Take = try geno.takeOfRagdollPoses(
            gpa,
            loop.maker.copier,
            kept.bind_capture,
            kept.take_skeleton,
            poses,
            loop.recording.coordinate_count,
            loop.decision_seconds,
        );
        defer take.deinit(gpa);
        var capture: codecs.bvh.Data = try z.character_flow.captureOfTake(gpa, take);
        defer capture.deinit();
        const text: []u8 = try codecs.bvh.encode(gpa, capture);
        return text;
    }

    /// `text` written as the file `name` in `folder`. Scratch from `gpa`, freed before the return.
    fn writeInFolder(
        gpa: Allocator,
        io: Io,
        folder: []const u8,
        name: []const u8,
        text: []const u8,
    ) !void {
        const path: []const u8 = try pathIn(gpa, folder, name);
        defer gpa.free(path);
        try writeWhole(gpa, io, path, text);
    }

    /// THE NOISE OF CHOSEN GET-UP `index` written beside its pair in `folder` (`lab.RunFile.chosenNoiseName`,
    /// `lab.ChosenNoise`): slot `slot`'s get-up's noise, drawn for the code flow's code and chunk, and the seconds
    /// into its rise its first frame is - where the loop keeps the noise of the chosen; nothing otherwise. Scratch
    /// from `gpa`, freed before the return.
    fn writeNoise(
        loop: *const LiveGetUpLoop,
        gpa: Allocator,
        io: Io,
        folder: []const u8,
        index: usize,
        slot: usize,
    ) !void {
        if (loop.slot_noise_floats == 0) {
            return;
        }
        const code_flow: *const ChunkCodeFlow = &loop.live_flow.laid.chunk_code.code_flow;
        const start_seconds: f32 = loop.rise_starts[slot];
        const noise: []const f32 = loop.slotNoise(slot);
        const bytes: []u8 =
            try lab.ChosenNoise.encode(gpa, noise, code_flow.code_width, code_flow.chunk_frames, start_seconds);
        defer gpa.free(bytes);
        var name_buffer: lab.RunFile.NameBuffer = undefined;
        const noise_name: []const u8 = lab.RunFile.chosenNoiseName(index, &name_buffer);
        try writeInFolder(gpa, io, folder, noise_name, bytes);
    }

    /// THE LIVE GET-UPS THAT ENDED (`LiveSlots.Ending`), counted: each whose character rose on it kept among the chosen
    /// while the recipe's number is not reached, numbered as they rose - its capture written into the chosen's folder
    /// (`lab.RunFile.chosenGetUpName`) and the body's own rise beside it (`lab.RunFile.chosenRiseName`, `riseText`),
    /// where its poses are at least two, with the noise its get-up was sampled under where the loop keeps it
    /// (`lab.RunFile.chosenNoiseName`, `lab.ChosenNoise`) - and every ended slot's capture and rise let go. Scratch
    /// from `gpa`, freed before the return.
    fn endGetUps(
        loop: *LiveGetUpLoop,
        gpa: Allocator,
        io: Io,
        ended: []const LiveSlots.Ended,
    ) !void {
        const coordinate_count: usize = loop.recording.coordinate_count;
        for (ended) |slot_ended| {
            const slot: usize = slot_ended.slot;
            const capture: []const u8 = loop.captures[slot];
            defer {
                gpa.free(capture);
                loop.captures[slot] = &.{};
                loop.rises[slot].clearRetainingCapacity();
            }
            switch (slot_ended.ending) {
                .lost => loop.totals.lost += 1,
                .risen => {
                    loop.totals.risen += 1;
                    const folder: []const u8 = loop.chosen_folder orelse continue;
                    const has_room: bool = loop.totals.chosen < loop.live.most_chosen;
                    if (!has_room or capture.len == 0) {
                        continue;
                    }
                    const index: usize = loop.totals.chosen;
                    var name_buffer: lab.RunFile.NameBuffer = undefined;
                    const getup_name: []const u8 = lab.RunFile.chosenGetUpName(index, &name_buffer);
                    try writeInFolder(gpa, io, folder, getup_name, capture);
                    const rise_poses: []const f32 = loop.rises[slot].items;
                    const has_motion: bool = rise_poses.len >= 2 * coordinate_count;
                    if (has_motion) {
                        const rise_text: []u8 = try loop.riseText(gpa, rise_poses);
                        defer gpa.free(rise_text);
                        const rise_name: []const u8 = lab.RunFile.chosenRiseName(index, &name_buffer);
                        try writeInFolder(gpa, io, folder, rise_name, rise_text);
                        try loop.writeNoise(gpa, io, folder, index, slot);
                    }
                    loop.totals.chosen += 1;
                },
            }
        }
    }

    /// The loop's totals said, every `say_every_rounds` rounds from `round`.
    fn sayTotals(loop: *LiveGetUpLoop, io: Io, round: u64) void {
        const is_due: bool = round >= loop.said_at_round + say_every_rounds;
        if (!is_due) {
            return;
        }
        loop.said_at_round = round;
        const totals: Totals = loop.totals;
        say(io, "geno_trainer: the live get-ups at round {d} - {d} sampled, {d} given as ways, {d} that never rose, " ++
            "{d} refused by the audit on Geno; {d} times a still body found no room; {d} of {d} slots free; of " ++
            "those given, {d} risen on and {d} lost with their episode, {d} kept among the chosen", .{
            round,
            totals.sampled,
            totals.given,
            totals.not_risen,
            totals.refused,
            totals.waited,
            loop.slots.freeCount(),
            loop.slots.states.len,
            totals.risen,
            totals.lost,
            totals.chosen,
        });
    }

    /// ONE ROUND's LIVE GET-UPS, before the round's acting (`LiveGetUpLoop`), for `characters` on the device and
    /// `learner`'s characters among its worlds, at the run's round `round`. A run with no ways back - none to begin a
    /// live get-up as - serves none. Scratch from `gpa`, freed before the return.
    fn serveRound(
        loop: *LiveGetUpLoop,
        gpa: Allocator,
        io: Io,
        characters: *DeviceCharacters,
        learner: *SuperTrackLearner,
        round: u64,
    ) !void {
        const ways: *robotgpu_host.PlannerWays = if (characters.ways) |*planner_ways| planner_ways else return;
        const planning: *const robotgpu_host.Planning = if (characters.planning) |*made| made else return;
        defer loop.sayTotals(io, round);
        const simulator: *robotgpu_host.Sim = &characters.simulator;
        const fleet: *track.Fleet = learner.fleet;
        const device_acting: SuperTrackLearner.DeviceActing = learner.device_acting.?;
        const first_character: u32 = device_acting.first_world;
        const character_count: u32 = @intCast(device_acting.books.envs);
        const decision: u64 = learner.acting_steps;
        // The poses the round before recorded, on the bodies' past and their slots' rises; then where every character
        // stands, at once, and the slots' books kept by it.
        try loop.keepRecordedPoses(gpa, first_character);
        for (loop.worlds, first_character..) |*world, character_world| {
            world.* = @intCast(character_world);
        }
        try simulator.readWayStands(gpa, fleet, loop.worlds, loop.stands);
        const ended_count: usize = loop.slots.noteStands(loop.stands, first_character, decision, loop.ended);
        try loop.endGetUps(gpa, io, loop.ended[0..ended_count]);
        const room: usize = @min(loop.live.bodiesPerBatch(), loop.slots.freeCount());
        const candidate_count: usize = loop.findCandidates(ways, planning, fleet, first_character);
        loop.noteDown(fleet, candidate_count, decision);
        if (candidate_count == 0) {
            return;
        }
        // The still among them, up to the room.
        try simulator.readWorldBlocks(gpa, "joint_velocities", first_character, character_count, loop.velocities);
        const velocity_floats: usize = simulator.worldBlockFloats("joint_velocities");
        const dof_count: usize = simulator.counts.dof_count;
        const served_count: usize =
            loop.chooseStill(candidate_count, velocity_floats, dof_count, first_character, room, decision);
        if (served_count == 0) {
            return;
        }
        // Their starts, the batch sampled beside the learner, and each get-up read, baked, written and begun.
        try simulator.readWorldBlocks(gpa, "joint_positions", first_character, character_count, loop.positions);
        const position_floats: usize = simulator.worldBlockFloats("joint_positions");
        const coordinate_count: usize = fleet.m.coordinate_count;
        try loop.readStarts(gpa, served_count, position_floats, coordinate_count);
        const kept_noise: ?[]f32 = if (loop.slot_noise_floats > 0) loop.batch_noise else null;
        const pipe: *z.Compute(zn_mlp) = learner.kit.pipe;
        try loop.live_flow.sampleGetUps(gpa, pipe, loop.start_poses, loop.rise_seconds, loop.poses, kept_noise);
        loop.totals.sampled += served_count;
        const order_count: usize = try loop.giveGetUps(gpa, simulator, ways, learner, served_count);
        if (order_count == 0) {
            return;
        }
        simulator.giveWays(loop.orders[0..order_count]);
        simulator.observeWorlds(first_character, first_character + character_count);
    }
};

// ---- A run that is the flow alone ----

/// A RUN THAT IS THE FLOW ALONE (`lab.FlowThen.stop`): the device made and its kernels checked as a learner's run
/// makes them, then the flow's phase (`runFlowPhase`) into `folder` - the whole run. A run started again after its
/// rollouts are written finds them and finishes at once.
fn runFlowAlone(
    gpa: Allocator,
    io: Io,
    folder: []const u8,
    run: lab.GenoRun,
    machine_share: *z.MachineShare,
    kernel_check: KernelCheckAtStart,
) !Exit {
    // A stop left by an earlier start is not this one's: the flow's phase reads the stop file (E14).
    const stale_stop_path: []const u8 = try runFilePath(gpa, folder, .stop);
    defer gpa.free(stale_stop_path);
    try native_os.deleteFileIfPresent(io, stale_stop_path);
    const screen_side: u32 = 64;
    try vulkan_host.startHeadlessWithScreen(screen_side, screen_side);
    defer _ = vulkan_host.shutdown();
    const device: wgpu.DeviceHandle = wgpu.initDevice();
    const queue: wgpu.QueueHandle = wgpu.getQueue(device);
    var pipe: z.Compute(zn_mlp) = try .initGpu(gpa, device, queue, &kernelEntries());
    defer pipe.deinit();
    if (!try checkKernelsAtStart(gpa, io, &pipe, kernel_check)) {
        return .kernels_differ;
    }
    try chooseDenseProducts(gpa, io, &pipe, run.controls.dense_products, kernel_check);
    pipe.shareMachine(machine_share);
    var body: GenoBody = undefined;
    try body.init(gpa, .{});
    defer body.deinit();
    const flow: lab.FlowReference = run.task.reference.flow;
    var phase_clips: FlowPhaseClips = try runFlowPhase(gpa, io, folder, &pipe, &body, flow, run.task.getup_database);
    defer phase_clips.deinit(gpa);
    say(io, "geno_trainer: the flow alone, finished - {d} rollouts and {d} get-ups in {s}", .{
        phase_clips.rollouts.clips.len,
        phase_clips.getups.clips.len,
        folder,
    });
    return .finished;
}

// ---- SuperTrack's path ----
//
// SuperTrack learns in ROUNDS (`robot_track_resident.Resident`): every character acts for the round's decisions with
// exploration noise - simulated on the device (`DeviceCharacters`), or on the CPU's fleet (`lab.TrainingPhysics`) -
// every decision recorded into the ring on the device; then the world model and the policy each take their updates on
// windows the device gathers from that ring. Its run folder holds its own state file (`supertrack_state`: both
// networks, Adam's moments, the counters, the random stream) and its own log (`lab.SuperTrackLog`), beside the files
// every learner's run shares: `policy`, `status.zon`, `stop`.

/// The recent rounds' steps watched and failures, kept in a ring: what the run's recent time to failure is taken
/// over (`lab.SuperTrackLog.window_rounds`).
const RecentRounds = struct {
    const window_rounds: usize = lab.SuperTrackLog.window_rounds;

    steps_watched: [window_rounds]u64 = @splat(0),
    failures: [window_rounds]u64 = @splat(0),
    count: usize = 0,

    fn add(self: *RecentRounds, steps_watched: u64, failures: u64) void {
        const slot: usize = self.count % window_rounds;
        self.steps_watched[slot] = steps_watched;
        self.failures[slot] = failures;
        self.count += 1;
    }

    /// The decisions watched over the window.
    fn watched(self: *const RecentRounds) u64 {
        const counted: usize = @min(self.count, window_rounds);
        var steps_watched: u64 = 0;
        for (self.steps_watched[0..counted]) |round_steps| {
            steps_watched += round_steps;
        }
        return steps_watched;
    }

    /// Seconds between failures over the window (`ppo_track.secondsToFailure`); null while nothing in it failed.
    fn secondsToFailure(self: *const RecentRounds, steps_per_second: f32) ?f32 {
        return combinedSecondsToFailure(&.{self.*}, steps_per_second);
    }

    /// The window's failures as the pushes' beginning reads them (`robot.RecentFailures`): the steps watched made
    /// seconds at `step_seconds` each, the failures among them, and the `characters` they were watched over - what
    /// says how long each lived through the window.
    fn recentFailures(
        self: *const RecentRounds,
        step_seconds: f32,
        characters: u64,
    ) rbt.RecentFailures {
        const counted: usize = @min(self.count, window_rounds);
        var steps_watched: u64 = 0;
        var failures: u64 = 0;
        for (0..counted) |slot| {
            steps_watched += self.steps_watched[slot];
            failures += self.failures[slot];
        }
        const watched_seconds: f64 = _f64(steps_watched) * step_seconds;
        const recent: rbt.RecentFailures = .{
            .watched_seconds = watched_seconds,
            .failures = failures,
            .characters = characters,
        };
        return recent;
    }

    /// Seconds between failures over several clips' windows taken together - their steps watched and failures summed:
    /// a run's variants, as one line reports them.
    fn combinedSecondsToFailure(recents: []const RecentRounds, steps_per_second: f32) ?f32 {
        var steps_watched: u64 = 0;
        var failures: u64 = 0;
        for (recents) |recent| {
            const counted: usize = @min(recent.count, window_rounds);
            for (0..counted) |slot| {
                steps_watched += recent.steps_watched[slot];
                failures += recent.failures[slot];
            }
        }
        return ppo_track.secondsToFailure(steps_watched, failures, steps_per_second);
    }
};

/// The learner's running totals a round's line counts the differences of (`lab.SuperTrackLog.Line`): read before
/// and after each round.
const RoundTotals = struct {
    steps_watched: u64,
    failures: u64,
    /// The teacher's planners' part of the two (`Resident.countPlannerDecision`).
    planner_steps_watched: u64,
    planner_failures: u64,
    /// The student's lane's part of the two (`Resident.countLaneDecision`).
    lane_steps_watched: u64,
    lane_failures: u64,
    pushes: u64,
    push_speed_sum: f64,
    /// The reference's skips and their lengths' sum in frames (`robot_track.ReferenceSkips`).
    skips: u64,
    skip_frames_sum: u64,
    planning_decisions: u64,
    planned_steps: u64,
    nonfinite_actions: u64,
    mirrors_refused: u64,
    windows_refused: u64,
    returns: u64,
    return_steps_sum: u64,
    /// The watched pushes ended, and those the characters came back from (`robot.PushBrake`): the fleet's counts on
    /// both paths - a device's host tells the fleet each one it reads (`Fleet.noteWatchedPush`).
    watched_pushes: u64,
    watched_came_back: u64,
    /// The return lane's starts and returns by kind (`robot.StartKind`): the fleet's counts on both paths - a
    /// device's host draws each new episode's kind again and tells the fleet (`Fleet.noteDeviceStart`).
    drifted_starts: u64,
    fallen_starts: u64,
    drifted_returns: u64,
    fallen_returns: u64,
    /// The ruled half's among them, and the student's lane's (`robot.ReturnGroup`, `Fleet.ruled_lane`,
    /// `Fleet.student_lane`): the planned half's are the rest.
    ruled_lane: track.LaneCounts,
    student_lane: track.LaneCounts,
    /// The teacher's: the policy's updates on the planners' labels, the world model's on their candidates, the
    /// lookaheads recorded whole, the labels the books have kept and those they dropped for decisions after a loss -
    /// each 0 for a run without a teacher.
    label_updates: u64,
    candidate_world_updates: u64,
    lookaheads: u64,
    labels_kept: u64,
    labels_dropped_after_losses: u64,
    /// The world model's updates on the skip head's schedule.
    skip_world_updates: u64,
    /// The teacher's plans judged against their baseline, those that taught and their advantages' sum
    /// (`robotgpu_host.Planning`) - 0 without a device's planning.
    teacher_plans: u64 = 0,
    teacher_teaching_plans: u64 = 0,
    teacher_advantage_sum: f64 = 0,
    /// The rises by their origin (`track.RiseCounts`): the fleet's books, which a device's ways tell each rise.
    rises: track.RiseCounts = .{},
    /// The live get-ups' loop's (`LiveGetUpLoop.Totals`) - none without live get-ups.
    live: LiveGetUpLoop.Totals = .{},

    /// The learner's totals; with `device_characters`, the pushes and the returns are the device's, counted from its
    /// worlds' flags (`robotgpu_host.DeviceEvents`) - the CPU fleet steps nothing in such a run. A device's pushes'
    /// speeds are the host's own: each made again from the push's draw. With `live_loop`, its totals.
    fn of(
        learner: *const SuperTrackLearner,
        device_characters: ?*const DeviceCharacters,
        live_loop: ?*const LiveGetUpLoop,
    ) RoundTotals {
        const lookaheads: u64 = if (learner.candidate_recording) |recording| recording.lookaheads_complete else 0;
        const label_books: ?track.LabelBooks = if (learner.device_acting) |acting| acting.books.labels else null;
        const labels_kept: u64 = if (label_books) |books| books.labels_kept else 0;
        const labels_dropped_after_losses: u64 = if (label_books) |books| books.labels_dropped_after_losses else 0;
        var totals: RoundTotals = .{
            .steps_watched = learner.exposure,
            .failures = learner.failures,
            .planner_steps_watched = learner.planner_exposure,
            .planner_failures = learner.planner_failures,
            .lane_steps_watched = learner.lane_exposure,
            .lane_failures = learner.lane_failures,
            .pushes = learner.fleet.pushes_given,
            .push_speed_sum = learner.fleet.push_speed_sum,
            .skips = learner.fleet.skips_given,
            .skip_frames_sum = learner.fleet.skip_frames_sum,
            .planning_decisions = learner.planning_decisions,
            .planned_steps = learner.planned_steps,
            .nonfinite_actions = learner.nonfinite_actions,
            .mirrors_refused = learner.mirror_rejected,
            .windows_refused = learner.windows_refused,
            .returns = learner.fleet.returns,
            .return_steps_sum = learner.fleet.return_steps_sum,
            .watched_pushes = learner.fleet.watched_pushes_settled,
            .watched_came_back = learner.fleet.watched_pushes_came_back,
            .drifted_starts = learner.fleet.drifted_starts,
            .fallen_starts = learner.fleet.fallen_starts,
            .drifted_returns = learner.fleet.drifted_returns,
            .fallen_returns = learner.fleet.fallen_returns,
            .ruled_lane = learner.fleet.ruled_lane,
            .student_lane = learner.fleet.student_lane,
            .label_updates = learner.label_updates,
            .candidate_world_updates = learner.candidate_world_updates,
            .lookaheads = lookaheads,
            .labels_kept = labels_kept,
            .labels_dropped_after_losses = labels_dropped_after_losses,
            .skip_world_updates = learner.skip_world_updates,
            .rises = learner.fleet.rises,
        };
        if (live_loop) |loop| {
            totals.live = loop.totals;
        }
        if (device_characters) |characters| {
            const events: robotgpu_host.DeviceEvents = characters.events;
            totals.pushes = events.pushes;
            totals.push_speed_sum = events.push_speed_sum;
            totals.skips = events.skips;
            totals.skip_frames_sum = events.skip_frames_sum;
            totals.returns = events.returns;
            totals.return_steps_sum = events.return_decisions * learner.fleet.options.decide_every;
            if (characters.planning) |planning| {
                totals.teacher_plans = planning.judged_plans;
                totals.teacher_teaching_plans = planning.teaching_plans;
                totals.teacher_advantage_sum = planning.advantage_sum;
            }
        }
        return totals;
    }
};

/// THE ROUND's RISES OF ONE ORIGIN (`track.RiseOrigin`): begun, replaced and returned between two readings of the
/// fleet's rise counts (`track.RiseCounts`) - the round's own, as every count of the round's line is.
const RoundRises = struct {
    begun: u64,
    replaced: u64,
    returned: u64,

    fn between(
        before: track.RiseCounts,
        after: track.RiseCounts,
        origin: track.RiseOrigin,
    ) RoundRises {
        const at: usize = @backingInt(origin);
        const rises: RoundRises = .{
            .begun = after.begun[at] - before.begun[at],
            .replaced = after.replaced[at] - before.replaced[at],
            .returned = after.returned[at] - before.returned[at],
        };
        return rises;
    }
};

/// The share of the learner's characters planning at the moment - 0 without planning.
fn flaggedShare(learner: *const SuperTrackLearner) f32 {
    const flags: resident.PlanningFlags = learner.planning_flags orelse return 0;
    var planning: f32 = 0;
    for (flags.slots) |slot| {
        planning += if (slot != null) 1 else 0;
    }
    return planning / _f32(@max(flags.slots.len, 1));
}

/// The characters' mean projected hazard after the latest step - 0 without planning, which alone measures it.
fn meanHazard(learner: *const SuperTrackLearner) f32 {
    if (learner.planning_flags == null) {
        return 0;
    }
    var hazard_sum: f32 = 0;
    for (learner.hazards) |hazard| {
        hazard_sum += hazard;
    }
    return hazard_sum / _f32(@max(learner.hazards.len, 1));
}

/// The physics' tasks a run asks for (`lab.SuperTrackLearner.physics_threads`), within the machine's share of its
/// cores: 0 asks for every core the share allows. Each task runs on a thread of its own while the others run, so the
/// tasks are the cores the physics takes at once - on a machine of 16 cores at a share of a half, 8 at most, the
/// other 8 left to the machine's user. A share of 1 allows every core.
fn physicsThreads(asked: u32, machine_share: f32) u32 {
    const core_count: usize = std.Thread.getCpuCount() catch 1;
    const shared_cores: u32 = @floor(machine_share * _f32(core_count));
    const most_tasks: u32 = @max(shared_cores, 1);
    if (asked > 0) {
        return @min(asked, most_tasks);
    }
    return most_tasks;
}

/// The two pipes of a SuperTrack run whose time is measured (`lab.RoundTimeLog`): the learner's networks, and - for a
/// run whose characters live there - the simulator's physics. Their names are a kernel line's first column
/// (`lab.KernelTimeLog`).
const TimedPipe = enum {
    learner,
    simulator,

    const count: usize = @typeInfo(TimedPipe).@"enum".field_names.len;
};

/// ONE PIPE's KERNELS OVER A RUN, for a run that times every dispatch (`lab.GenoControls.kernel_times`): each
/// kernel's time on the device and its timed dispatches, summed round after round (`Compute.readTimings` adds to
/// them), in the pipe's kernel order, with the kernels' names. Empty for a pipe whose dispatches are not timed one by
/// one.
const KernelTotals = struct {
    names: []const []const u8 = &.{},
    microseconds: []f64 = &.{},
    dispatches: []u64 = &.{},

    /// Totals of zero for a pipe's kernels, `names` - the pipe's own list, which outlives the totals. Memory: the two
    /// lists, the caller's to free (`deinit`).
    fn init(gpa: Allocator, names: []const []const u8) !KernelTotals {
        const microseconds: []f64 = try gpa.alloc(f64, names.len);
        errdefer gpa.free(microseconds);
        const dispatches: []u64 = try gpa.alloc(u64, names.len);
        @memset(microseconds, 0);
        @memset(dispatches, 0);
        return .{ .names = names, .microseconds = microseconds, .dispatches = dispatches };
    }

    fn deinit(totals: KernelTotals, gpa: Allocator) void {
        gpa.free(totals.microseconds);
        gpa.free(totals.dispatches);
    }
};

/// How many dispatches a pipe has made, over its kernels (`Compute.dispatch_counts`).
fn dispatchTotal(dispatch_counts: []const u32) u64 {
    var total: u64 = 0;
    for (dispatch_counts) |count| {
        total += count;
    }
    return total;
}

/// THE WORK A RUN's PIPES HAVE BEEN GIVEN SO FAR: the dispatches' submissions and the dispatches, the learner's pipe's
/// and - with `device_characters` - the simulator's. A round's are the difference of two.
const PipeWork = struct {
    submissions: u64,
    dispatches: u64,

    fn of(learner: *const SuperTrackLearner, device_characters: ?*DeviceCharacters) PipeWork {
        const learner_pipe: *z.Compute(zn_mlp) = learner.kit.pipe;
        var work: PipeWork = .{
            .submissions = learner_pipe.readGeneration().submitted,
            .dispatches = dispatchTotal(&learner_pipe.dispatch_counts),
        };
        if (device_characters) |characters| {
            const simulator_pipe: *robotgpu_host.Pipe = &characters.simulator.pipe;
            work.submissions += simulator_pipe.readGeneration().submitted;
            work.dispatches += dispatchTotal(&simulator_pipe.dispatch_counts);
        }
        return work;
    }
};

/// THE TRIPWIRES' FIRST READING (`lab.Tripwire`), taken at the first round whose end finds the learner's weights read
/// back: every network's weights - [0, `params_end`) of the parameters, in the program's `gpa` - and, then, the
/// learner's counts of updates, the teacher's examples and the replay's write head.
const TripwireStart = struct {
    parameters: []f32,
    round: u64,
    policy_updates: u64,
    critic_updates: u64,
    label_updates: u64,
    flow_examples: u64,
    replay_head: ?u64,
};

// ---- SuperTrack's judgements' books ----

/// Where in the run a judgement is: its round, its iteration of training and its minutes - every judgement line's
/// first three columns.
const JudgedAt = struct {
    rounds: u64,
    iteration: u64,
    minutes: f32,
};

/// THE JUDGED LISTS: the text of the run's six judged files - `judge.csv`, `recovery.csv`, `returns.csv`,
/// `student_judge.csv`, `student_recovery.csv`, `student_one_step_judge.csv` - and the student's gaps to its policy
/// summed over the judgement under way, in its own Euler steps and in one. They are `SuperTrackProgress`'s, LENT to a
/// judgement for as long as it runs (`JudgementJob`): taken from the progress when it starts (`lendJudgedLists`),
/// given back when it ends (`returnJudgedLists`), so that nothing but the judgement touches them meanwhile and no lock
/// is needed. Grown with the program's `gpa`, as the progress owns them.
const JudgedLists = struct {
    judgements: ArrayList(u8) = .empty,
    recoveries: ArrayList(u8) = .empty,
    returns: ArrayList(u8) = .empty,
    student_judgements: ArrayList(u8) = .empty,
    student_recoveries: ArrayList(u8) = .empty,
    student_one_step_judgements: ArrayList(u8) = .empty,
    student_gaps: resident.StudentGaps = .{},
    student_one_step_gaps: resident.StudentGaps = .{},
};

/// THE DESK BETWEEN A JUDGEMENT's THREAD AND THE TRAINING's, for the live probe's get-ups (`LiveProbeRises`). The flow
/// that samples them lives on the training's pipe, which the training's thread alone drives: the judgement's thread
/// leaves its batch here and waits, and the training's samples it between two rounds - or as it waits for the
/// judgement to end (`serveJudgementAsk`). One ask at a time:
///
///     idle       nothing asked                          the judgement's thread fills the ask; then asked
///     asked      the starts, their seconds, the seed    the training's thread samples into the poses; then answered
///     answered   the poses written                      the judgement's thread reads them; then idle
///     closed     the training has left the judgement    every ask fails at once (`error.JudgementAbandoned`)
///
/// Each move is one thread's, made with an atomic exchange or store: what an ask or an answer writes is written before
/// the state that hands it over is stored (release), and read after that state is seen (acquire), so no lock is
/// needed. Nothing moves out of closed: the training's thread closes the desk only to join the judgement's, which must
/// not then wait on it.
const LiveRiseDesk = struct {
    state: std.atomic.Value(State) = .init(.idle),
    start_poses: []const f32 = &.{},
    rise_seconds: []const f32 = &.{},
    noise_seed: u64 = 0,
    poses: []f32 = &.{},

    const State = enum(u8) { idle, asked, answered, closed };

    /// THE JUDGEMENT's ASK, on its thread: `start_poses` and `rise_seconds` - a batch of the training's live flow
    /// (`LiveFlow.sampleGetUpsUnder`) - sampled under noise drawn from `noise_seed` into `poses`, waited for a
    /// millisecond at a time. A desk closed before or while it waits fails it.
    fn sample(
        desk: *LiveRiseDesk,
        io: Io,
        start_poses: []const f32,
        rise_seconds: []const f32,
        noise_seed: u64,
        poses: []f32,
    ) !void {
        desk.start_poses = start_poses;
        desk.rise_seconds = rise_seconds;
        desk.noise_seed = noise_seed;
        desk.poses = poses;
        if (desk.state.cmpxchgStrong(.idle, .asked, .acq_rel, .acquire) != null) {
            return error.JudgementAbandoned;
        }
        while (true) {
            const state: State = desk.state.load(.acquire);
            switch (state) {
                .answered => break,
                .closed => return error.JudgementAbandoned,
                .idle, .asked => try io.sleep(.fromMilliseconds(1), .awake),
            }
        }
        if (desk.state.cmpxchgStrong(.answered, .idle, .acq_rel, .acquire) != null) {
            return error.JudgementAbandoned;
        }
    }

    /// THE ASK SERVED, on the training's thread, if one waits: sampled by `live_flow` on `pipe` under the ask's seed,
    /// then answered. Scratch from `gpa`, freed before the return.
    fn serve(
        desk: *LiveRiseDesk,
        gpa: Allocator,
        live_flow: *LiveFlow,
        pipe: *z.Compute(zn_mlp),
    ) !void {
        if (desk.state.load(.acquire) != .asked) {
            return;
        }
        var generator: Random.DefaultPrng = .init(desk.noise_seed);
        const random: Random = generator.random();
        try live_flow.sampleGetUpsUnder(gpa, pipe, desk.start_poses, desk.rise_seconds, random, desk.poses, null);
        desk.state.store(.answered, .release);
    }

    /// Closed by the training's thread, which leaves the judgement: its asks fail from here on.
    fn close(desk: *LiveRiseDesk) void {
        desk.state.store(.closed, .release);
    }
};

/// WHAT A JUDGEMENT's LIVE PROBE READS (`LiveProbeRises`), for a run with live get-ups: Geno's import, the kept flow
/// and the recipe's flow - the training's, none of which change while it trains - the job's desk, and the seed its
/// noise is drawn from: the flow's rollout seed, moved on by the judged iteration.
const LiveProbeSnapshot = struct {
    imported: *const rmj.Imported,
    kept: *const FlowKept,
    flow: lab.FlowReference,
    desk: *LiveRiseDesk,
    noise_seed: u64,
};

/// THE LIVE PROBE's GET-UPS, MADE ON A JUDGEMENT's THREAD (`track.LiveRises`): each asking body's start read here
/// (`lab.GetUpMaker.readStart`) into the rows of its candidates, the batch sampled on the training's pipe through the
/// desk (`LiveRiseDesk`), then every body's candidates made here and the best written into its slot
/// (`lab.chooseGetUp`, `track.writeSlotClip`) - the training's live get-ups' steps, for the lies the probe gives. As
/// many bodies a sampling as the training's batch holds (`lab.LiveGetUps.bodiesPerBatch`): more asks, more samplings,
/// each under noise of its own - the judgement's seed, moved on by the samplings before it. Memory: the making and the
/// batch's scratch with the `gpa` given to `init`, freed by `deinit`.
const LiveProbeRises = struct {
    maker: GetUpMaker,
    desk: *LiveRiseDesk,
    io: Io,
    live: lab.LiveGetUps,
    pose_width: usize,
    /// The batch: its starts and the seconds each is asked to rise in, its poses as sampled ([frame][rollout][number]);
    /// one body's candidates made and their rows (`lab.GetUpMaker.makeBest`).
    start_poses: []f32,
    rise_seconds: []f32,
    poses: []f32,
    made: []GetUpCandidate,
    made_rollouts: []usize,
    noise_seed: u64,
    samplings: u64 = 0,

    /// The making and the scratch for `live_probe`'s flow - its batch the training's - on `io`.
    fn init(gpa: Allocator, io: Io, live_probe: LiveProbeSnapshot) !LiveProbeRises {
        const kept: *const FlowKept = live_probe.kept;
        const live: lab.LiveGetUps = live_probe.flow.live_getups;
        var maker: GetUpMaker = try .init(gpa, live_probe.imported, kept, live_probe.flow);
        errdefer maker.deinit(gpa);
        const pose_width: usize = kept.pose_statistics.layout.width();
        const batch: usize = live.batch;
        const start_poses: []f32 = try gpa.alloc(f32, batch * pose_width);
        errdefer gpa.free(start_poses);
        const rise_seconds: []f32 = try gpa.alloc(f32, batch);
        errdefer gpa.free(rise_seconds);
        const poses: []f32 = try gpa.alloc(f32, maker.frame_count * batch * pose_width);
        errdefer gpa.free(poses);
        const made: []GetUpCandidate = try gpa.alloc(GetUpCandidate, live.candidates);
        errdefer gpa.free(made);
        const made_rollouts: []usize = try gpa.alloc(usize, live.candidates);
        const rises: LiveProbeRises = .{
            .maker = maker,
            .desk = live_probe.desk,
            .io = io,
            .live = live,
            .pose_width = pose_width,
            .start_poses = start_poses,
            .rise_seconds = rise_seconds,
            .poses = poses,
            .made = made,
            .made_rollouts = made_rollouts,
            .noise_seed = live_probe.noise_seed,
        };
        return rises;
    }

    fn deinit(rises: *LiveProbeRises, gpa: Allocator) void {
        gpa.free(rises.made_rollouts);
        gpa.free(rises.made);
        gpa.free(rises.poses);
        gpa.free(rises.rise_seconds);
        gpa.free(rises.start_poses);
        rises.maker.deinit(gpa);
        rises.* = undefined;
    }

    /// The probe's interface to these get-ups: slots of a sampled get-up's frames, at the flow's frame time.
    fn interface(rises: *LiveProbeRises) track.LiveRises {
        const frame_seconds: f32 = rises.maker.kept.pose_statistics.frame_seconds;
        const source: track.LiveRises = .{
            .context = rises,
            .slot_frames = @intCast(rises.maker.frame_count),
            .frame_seconds = frame_seconds,
            .give = give,
        };
        return source;
    }

    /// `track.LiveRises.give`: the asks served a batch's bodies at a time (`giveBatch`).
    fn give(
        context: *anyopaque,
        gpa: Allocator,
        asks: []track.LiveRiseAsk,
    ) anyerror!void {
        const rises: *LiveProbeRises = @ptrCast(@alignCast(context));
        const bodies_per_batch: usize = rises.live.bodiesPerBatch();
        var first_ask: usize = 0;
        while (first_ask < asks.len) {
            const ask_end: usize = @min(asks.len, first_ask + bodies_per_batch);
            try rises.giveBatch(gpa, asks[first_ask..ask_end]);
            first_ask = ask_end;
        }
    }

    /// ONE BATCH's ASKS SERVED: each body's start read into its candidates' rows, the rows past them the first one's
    /// again; sampled through the desk; each body's best candidates made (`lab.GetUpMaker.makeBest`), the best made
    /// written into its slot - its outcome and its frames on its ask - and every made one let go. Scratch from `gpa`,
    /// freed before the return.
    fn giveBatch(
        rises: *LiveProbeRises,
        gpa: Allocator,
        asks: []track.LiveRiseAsk,
    ) !void {
        const pose_width: usize = rises.pose_width;
        const batch: usize = rises.live.batch;
        const candidate_count: usize = rises.live.candidates;
        const starts: []f32 = rises.start_poses;
        const seconds: []f32 = rises.rise_seconds;
        // A probe's fallen start has no recorded past: its present held over the window, as a still body's.
        for (asks, 0..) |ask, body| {
            rises.maker.holdPresent(ask.coordinates);
            const first_row: usize = body * candidate_count;
            _ = try rises.maker.readStartIntoRows(gpa, starts, seconds, first_row, candidate_count);
        }
        const used_rows: usize = asks.len * candidate_count;
        const unused_rows: usize = batch - used_rows;
        GetUpMaker.copyStartRows(starts, seconds, pose_width, 0, used_rows, unused_rows);
        const sampling_seed: u64 = rises.noise_seed +% rises.samplings;
        rises.samplings += 1;
        try rises.desk.sample(rises.io, rises.start_poses, rises.rise_seconds, sampling_seed, rises.poses);
        for (asks, 0..) |*ask, body| {
            const first_rollout: usize = body * candidate_count;
            const made_count: usize =
                try rises.maker.makeBest(gpa, rises.poses, batch, first_rollout, rises.made, rises.made_rollouts);
            const made_candidates: []GetUpCandidate = rises.made[0..made_count];
            defer freeCandidates(made_candidates);
            switch (chooseGetUp(made_candidates)) {
                .given => |index| {
                    const getup: *const dance.Clip = &made_candidates[index].made.getup.clip;
                    track.writeSlotClip(ask.slot, getup);
                    ask.outcome = .given;
                    ask.frames = @intCast(getup.frame_count);
                },
                .not_risen => ask.outcome = .not_risen,
                .refused => ask.outcome = .refused,
            }
        }
    }
};

/// WHAT A JUDGEMENT JUDGES, taken on the training's thread at the moment it begins (`snapshotSuperTrackJudgement`):
/// everything it reads that the training would go on to change is a copy - the policy's file, decoded, and the
/// learner's judging (`Resident.copyJudging`) - and the rest is the run's and does not change while it trains: the
/// model, the clips and their labels, the bodies' names, the folder, the probes' settings. So the judgement may run on
/// a thread of its own while the training goes on, and judges exactly what it would have judged at once. Its live
/// probe's get-ups, where the run gives live get-ups, are sampled by the training's own pipe through the job's desk
/// (`live_probe`).
const JudgementSnapshot = struct {
    /// The run's folder, where the judgement's lists are written - null where it writes nothing (`--judge-saved`).
    folder: ?[]const u8,
    model: *rbt.Model,
    /// The run's TRAINED clips (`track.Fleet.trainedClipEnd`; the returns' probe walks between them) - never the
    /// get-ups baked as ways, nor the live get-ups' slots, which the training's thread rewrites as it goes - and the
    /// labels of the first - the motion's own, before their variants (`RunClips`) - which are the ones judged; how
    /// many mirror images follow those.
    clips: []const *const dance.Clip,
    judged_labels: []const []const u8,
    mirrored_count: usize,
    body_names: []const []const u8,
    /// The policy's file as the lab plays it, or null for a flow run, whose policy no file holds: then the learner's
    /// judging acts, on a fleet of its own action (`learnerJudgeFleet`).
    policy: ?*lab.GenoPolicy,
    judging: *SuperTrackLearner.Judging,
    learner_fleet: track.Fleet.Options,
    /// Whether the learner has a student flow, judged alone beside the policy.
    has_student: bool,
    probe: track.RecoveryProbe,
    /// A start every this many seconds of each judged clip (`lab.JudgeSchedule.starts_seconds`).
    starts_seconds: f32,
    at: JudgedAt,
    /// The live probe's reading, for a run with live get-ups (`startSuperTrackJudgement`); none without.
    live_probe: ?LiveProbeSnapshot = null,
    /// THE BOXES A TRACKER's TARGETS ARE CLAMPED INTO in the judgement (robotgpu_plan.md v9's D22): the training
    /// fleet's, measured over every clip the run trains on - the servo the policy trained with - or null, each judged
    /// clip's own, where `--judge-saved` reads a policy as its run's judge did before Dec 19
    /// (`SuperTrackProgress.judges_in_clip_boxes`).
    rotation_boxes: ?[]const ?rbt.RotationBox = null,
    /// Whether every clip the run trains on is played whole too (`lab.JudgeSchedule.every_trained_clip`, A1), and every
    /// trained clip's label, in the fleet's order (`SuperTrackProgress.clip_labels`).
    every_trained_clip: bool = false,
    trained_labels: []const []const u8 = &.{},
};

/// A JUDGEMENT OFF THE TRAINING's CLOCK: its snapshot (`JudgementSnapshot`) and the lists it grows, lent by the
/// progress (`JudgedLists`), judged on a thread of its own (`runSuperTrackJudgement`) while the rounds go on. One at a
/// time. Its memory - the snapshot's copies, the starts, the files' text - in its own arena over the program's `gpa`,
/// which is safe across threads; the job itself made with `gpa` too, and both freed when it ends.
const JudgementJob = struct {
    arena_state: ArenaAllocator,
    snapshot: JudgementSnapshot,
    lists: JudgedLists,
    /// Where its live probe's batches wait for the training's pipe (`LiveRiseDesk`).
    desk: LiveRiseDesk = .{},
    /// The clock at its start, and the working milliseconds it took, its thread's to set as it ends.
    started: ClockReading,
    working_ms: f64 = 0,
    result: anyerror!void = {},
    thread: std.Thread,
    /// Set by its thread, last, once everything above is written: the training's thread may then join it at once.
    is_done: std.atomic.Value(bool),
};

/// Where a SuperTrack run is between rounds: its log, its rounds and their recent failures, when it started and last
/// saved. Plain state, as `RunProgress` is for PPO.
const SuperTrackProgress = struct {
    /// The most clips a run holds at once: the minute's four, each with its mirror image (`lab.ClipVariants`), then a
    /// kinematic flow's rollouts and its get-ups baked as ways (`lab.FlowReference.most_rollouts` of each), then the
    /// get-up database's takes, each with its mirror image (`lab.GetUpDatabase.most_takes`), and the live get-ups'
    /// slots (`lab.LiveGetUps.most_slots`).
    const most_clips: usize = 4 * lab.ClipVariants.most_sides + 2 * lab.FlowReference.most_rollouts +
        lab.ClipVariants.most_sides * lab.GetUpDatabase.most_takes + lab.LiveGetUps.most_slots;

    /// The run's clips as the judge's and the probe's lines name them - one per clip of the fleet, in its order - how
    /// many of the first are judged: the motion's own, before their variants (`RunClips`) - and how many mirror images
    /// follow those.
    clip_labels: []const []const u8 = &.{"dance"},
    judged_clip_count: usize = 1,
    /// Whether the next judgement clamps a tracker's targets into each judged clip's own rotation boxes, as every
    /// judgement of a run did before Dec 19, rather than the training fleet's (D22): false in every run;
    /// `--judge-saved` asks it once, of the saved policy's average (`judgeSavedSuperTrack`).
    judges_in_clip_boxes: bool = false,
    /// Whether the judgements write nothing - their lines on the console alone, the run's files untouched: false in
    /// every run; `--judge-saved` asks it (`judgeSavedSuperTrack`).
    judges_without_writing: bool = false,
    /// A policy file judged in place of the learner's own policy (`--judge-saved --policy`): null in every run.
    judged_policy_file: ?*const lab.GenoPolicy = null,
    mirrored_clip_count: usize = 0,
    /// Each clip's recent rounds, and the learner's per-clip counts already taken into them.
    clip_recent: [most_clips]RecentRounds = @splat(.{}),
    clip_exposure_seen: [most_clips]u64 = @splat(0),
    clip_failures_seen: [most_clips]u64 = @splat(0),
    /// The milliseconds the last judgement and its probes took on their own thread - carried into the next round's
    /// line, after the round it ended in.
    pending_judging_ms: f32 = 0,
    /// THE JUDGEMENT UNDER WAY on its own thread (`JudgementJob`), or none; whether one is wanted - due while another
    /// ran - and the iteration the newest was asked for at, so that one iteration asks once.
    judgement_in_flight: ?*JudgementJob = null,
    judgement_wanted: bool = false,
    judgement_asked_at_iteration: u64 = 0,
    /// THE ACTIVE CLOCK (`superTrackActiveMinutes`): the working milliseconds this start spent judging, probing and
    /// checkpointing, and the active minutes of the earlier starts (their log's last `active_minutes`).
    paused_ms: f64 = 0,
    active_minutes_before_this_start: f32 = 0,
    /// The run's success by SuperMimic's evaluation (`lab.JudgeLog.superMimicSuccess`), once it has come: its round
    /// and the active minutes there.
    success_round: ?u64 = null,
    success_active_minutes: ?f32 = null,
    /// THE RUN's TIME (`lab.RoundTimeLog`): the host's clock over the round being trained, which the learner and the
    /// simulator are told each phase of (`Resident.phase_clock`, `Sim.phase_clock`); the time log's lines; the last
    /// round's line, for the report; and the host's time when that round ended - 0 before this start's first.
    clock: rbt.PhaseClock = .{},
    times: ArrayList(u8) = .empty,
    last_round_times: lab.RoundTimeLog.Line = .{},
    /// Whether a round has been said to have dispatches no timing mark covered: said once, the first time.
    has_said_untimed: bool = false,
    round_ended_ms: f64 = 0,
    /// THE PLANNERS' SHARE OF THE TIME since the last progress line: the rounds' host time in their replans
    /// (`rbt.RoundPhase.replans`) and the rounds' working time - their wall time less the machine's rests.
    replans_ms_since_line: f64 = 0,
    working_ms_since_line: f64 = 0,
    /// Each timed pipe's kernels over this start (`KernelTotals`), by `TimedPipe`: empty unless the run times every
    /// dispatch.
    kernel_totals: [TimedPipe.count]KernelTotals = @splat(.{}),
    /// What stopped being finite, once the watchdog has seen it (`Resident.nonfiniteCause`); empty while all is.
    nonfinite_cause: []const u8 = "",
    /// THE TRIPWIRES (`lab.Tripwire`): the first reading - taken at the first round the learner's weights came
    /// back, its parameters in the program's `gpa`, freed once the tripwires are judged - whether they have been, and
    /// the one that fired.
    tripwire_start: ?TripwireStart = null,
    tripwires_judged: bool = false,
    tripwire_fired: ?lab.TripwireFired = null,
    tripwire_bars: lab.TripwireBars = .{},
    /// The clip the collapse alarm names (`lab.JudgeLog.collapsedClip`), or empty.
    collapsed_clip: []const u8 = "",
    /// The state checkpoints this start keeps at once - the run's `lab.GenoControls.kept_state_checkpoints`: each
    /// holds every weight and the optimisers' moments, so a long run keeps the newest few rather than all - and the
    /// iterations of those it has written and keeps, oldest first (`saveSuperTrackCheckpoint`).
    kept_state_checkpoints: usize = 4,
    state_checkpoint_iterations: [lab.GenoControls.most_kept_state_checkpoints]u64 = @splat(0),
    state_checkpoint_count: usize = 0,
    log: ArrayList(u8) = .empty,
    rounds: u64 = 0,
    servo_seconds_to_failure: ?f32 = null,
    /// The machine's share the run keeps to, whose rests its clocks leave out (`ClockReading`); null for a run that
    /// takes the whole machine.
    machine_share: ?*const z.MachineShare = null,
    /// The clock when training started, and the minutes trained before it by earlier starts.
    started: ClockReading = .{},
    minutes_before_this_start: f32 = 0,
    /// THE TRAINING CLOCK BY ROUNDS (`lab.GenoControls.minutes_a_round`): above 0, the run's minutes are its rounds at
    /// this many minutes each (`superTrackMinutes`), whatever the machine's clock says.
    minutes_a_round: f32 = 0,
    has_saved_this_start: bool = false,
    saved_at_minutes: f32 = 0,
    reported_at_ms: f64 = 0,
    recent: RecentRounds = .{},
    /// The teacher's planners' recent rounds (`RoundTotals.planner_steps_watched`): empty without planners.
    planner_recent: RecentRounds = .{},
    /// Whether this start's first policy file was read back and found to play as the learner acts
    /// (`superTrackPolicyPlaysAsTrained`).
    has_checked_policy_this_start: bool = false,
    /// The iteration of the newest checkpoint, so that none is kept twice at one: rounds that only collect - after a
    /// start, the replay refilled - leave the iteration where it was. Set to the iteration resumed at on every start.
    checkpointed_at_iteration: u64 = 0,
    /// The run's judgements as `judge.csv` holds them (`lab.JudgeLog`), grown with the program's `gpa`.
    judgements: ArrayList(u8) = .empty,
    /// The run's recovery probes as `recovery.csv` holds them (`lab.RecoveryLog`): the servo's lines, then one set
    /// per judgement.
    recoveries: ArrayList(u8) = .empty,
    /// THE STUDENT FLOW's JUDGEMENTS AND PROBES, judged alone beside the policy (`judgeSuperTrackStudent`), as
    /// `student_judge.csv` and `student_recovery.csv` hold them, and its judgements in one Euler step as
    /// `student_one_step_judge.csv` does: empty without a student.
    student_judgements: ArrayList(u8) = .empty,
    student_recoveries: ArrayList(u8) = .empty,
    student_one_step_judgements: ArrayList(u8) = .empty,
    /// The run's returns' probes as `returns.csv` holds them (`lab.ReturnLog`): the servo's lines, then one set per
    /// judgement.
    returns: ArrayList(u8) = .empty,
    /// THE STUDENT's GAPS TO ITS POLICY (`resident.StudentGaps`): summed over the judgement under way, clip after
    /// clip, and the newest judgement's - what every round's line carries until the next - in its own Euler steps and
    /// in one.
    student_gaps: resident.StudentGaps = .{},
    newest_student_gaps: resident.StudentGaps = .{},
    student_one_step_gaps: resident.StudentGaps = .{},
    newest_student_one_step_gaps: resident.StudentGaps = .{},
    /// The iteration of the newest judgement, 0 before the first - no iteration 0 is judged: none is judged twice at
    /// one, and a run that ends with no iteration trained since is not judged again at its end.
    judged_at_iteration: u64 = 0,
    /// The training rounds' working times since this start, for the round that takes far longer than those before it
    /// (`lab.SlowRoundWatch`).
    slow_rounds: lab.SlowRoundWatch = .{},
};

// ---- Saving a SuperTrack run ----

/// The minutes a SuperTrack run has trained, over every start: working minutes, the machine's share's rests left out
/// (`ClockReading`) - or, on the clock by rounds (`SuperTrackProgress.minutes_a_round`), its rounds' nominal minutes.
fn superTrackMinutes(progress: *const SuperTrackProgress) f32 {
    if (progress.minutes_a_round > 0) {
        const rounds: f32 = _f32(progress.rounds);
        return rounds * progress.minutes_a_round;
    }
    const elapsed_ms: f64 = ClockReading.now(progress.machine_share).workingMsSince(progress.started);
    const elapsed_minutes: f32 = @floatCast(elapsed_ms / 60_000.0);
    return progress.minutes_before_this_start + elapsed_minutes;
}

/// THE TRAINING TOLD TO THE FLEET before a round (`robot_track.Fleet.tellTraining`): the run's training hours, and the
/// recent rounds' failures (`RecentRounds.recentFailures`), their counts in decisions of the fleet's own length. The
/// round where this telling begins the pushes - the training's take-off - is said, with the failures that passed the
/// take-off's bar.
fn tellSuperTrackTraining(
    io: Io,
    learner: *SuperTrackLearner,
    progress: *const SuperTrackProgress,
) void {
    const minutes: f32 = superTrackMinutes(progress);
    const decision_seconds: f32 = learner.fleet.decisionSeconds();
    const characters: u64 = learner.fleet.options.envs;
    const recent_failures: rbt.RecentFailures = progress.recent.recentFailures(decision_seconds, characters);
    const pushes_waited: bool = !learner.fleet.pushesHaveBegun();
    learner.fleet.tellTraining(minutes / 60.0, recent_failures);
    const pushes_begin_now: bool = pushes_waited and learner.fleet.pushesHaveBegun();
    if (!pushes_begin_now) {
        return;
    }
    const seconds_to_failure: f64 = recent_failures.secondsToFailureAtLeast();
    say(io, "geno_trainer: the pushes begin at iteration {d}, {d:.1} minutes in - the training's take-off: it fails " ++
        "once every {d:.1} s or less often, over its recent rounds", .{
        learner.training_rounds,
        minutes,
        seconds_to_failure,
    });
}

/// THE ACTIVE MINUTES a SuperTrack run has trained, over every start - InstantMimic's measure of a run's time: the
/// training clock less what this start spent judging, probing and checkpointing (`SuperTrackProgress.paused_ms`),
/// which no learner needs to train. The start's own setup is outside the clock already. On the clock by rounds, the
/// training minutes themselves: no pause is a round.
fn superTrackActiveMinutes(progress: *const SuperTrackProgress) f32 {
    if (progress.minutes_a_round > 0) {
        return superTrackMinutes(progress);
    }
    const elapsed_ms: f64 = ClockReading.now(progress.machine_share).workingMsSince(progress.started);
    const active_ms: f64 = @max(elapsed_ms - progress.paused_ms, 0);
    const active_minutes: f32 = @floatCast(active_ms / 60_000.0);
    return progress.active_minutes_before_this_start + active_minutes;
}

/// THE RUN's SUCCESS, read from its judgements and its log (`lab.JudgeLog.superMimicSuccess`): the judgement that
/// completes the first run of the bar's judgements in a row, each with every judged clip completed whole and their mean
/// normalised return at the bar, and the active minutes of its round's line. Kept once found; said when first found.
/// Read from the files' text, so it holds across a resume.
fn noteSuperTrackSuccess(io: Io, progress: *SuperTrackProgress) void {
    if (progress.success_round != null) {
        return;
    }
    const judged_labels: []const []const u8 = progress.clip_labels[0..progress.judged_clip_count];
    const scales: track.SuperMimicScales = geno.tracking_task.super_mimic;
    const bar: lab.JudgeLog.SuccessBar = .{};
    const success: lab.JudgeLog.SuperMimicSuccess =
        lab.JudgeLog.superMimicSuccess(progress.judgements.items, judged_labels, scales, bar) orelse return;
    const log_text: []const u8 = progress.log.items;
    const logged_active: ?f64 = lab.SuperTrackLog.numberAtRound(log_text, "active_minutes", success.batch);
    const active_at_round: f64 = logged_active orelse success.training_minutes;
    const active_minutes: f32 = @floatCast(active_at_round);
    progress.success_round = success.batch;
    progress.success_active_minutes = active_minutes;
    say(io, "SUCCESS at round {d}: every clip completed and their mean normalised return {d:.2} or more, {d}" ++
        " judgements running (here {d:.3}) - after {d:.1} active minutes", .{
        success.batch,
        bar.normalised_return,
        bar.judgements_in_a_row,
        success.mean_normalised_return,
        active_minutes,
    });
}

/// The learner's policy file (`lab.policyOfSuperTrack`) from its newest weights: the readback brought up to every
/// update dispatched, and the mirror refreshed from it, first. Memory: the policy's arrays in `arena`, the caller's.
fn superTrackPolicy(
    arena: Allocator,
    learner: *SuperTrackLearner,
    action_scale: f32,
) !lab.GenoPolicy {
    learner.waitForReadback();
    learner.syncMirror();
    const learner_clock: u32 = learner.fleet.options.decide_every;
    return lab.policyOfSuperTrack(arena, learner.policyParts(), action_scale, learner_clock);
}

/// Whether a SuperTrack run is judged by its learner's own judging actor rather than by its policy file's player: a
/// flow run's - the flow from its mirror at zero noise - the same policy its file holds, as the file's play check finds
/// at its first save (`superTrackPolicyPlaysAsTrained`).
fn judgesWithLearnerActor(settings: lab.SuperTrackLearner) bool {
    return settings.actor == .flow;
}

/// EACH KERNEL's TIME SINCE THIS START (`lab.KernelTimeLog`, `kernel_times.csv`), written whole - nothing for a run
/// that does not time every dispatch, whose totals are empty. Memory: the entries, the file's bytes and its path in
/// `arena`, the caller's scratch for this save.
fn saveKernelTimes(
    arena: Allocator,
    io: Io,
    folder: []const u8,
    progress: *const SuperTrackProgress,
) !void {
    var kernel_count: usize = 0;
    for (progress.kernel_totals) |totals| {
        kernel_count += totals.names.len;
    }
    if (kernel_count == 0) {
        return;
    }
    const entries: []lab.KernelTimeLog.Entry = try arena.alloc(lab.KernelTimeLog.Entry, kernel_count);
    var entry_index: usize = 0;
    for (progress.kernel_totals, 0..) |totals, pipe_index| {
        const pipe: TimedPipe = @fromBackingInt(@intCast(pipe_index));
        for (totals.names, totals.microseconds, totals.dispatches) |name, microseconds, dispatches| {
            entries[entry_index] = .{
                .pipe = @tagName(pipe),
                .kernel = name,
                .dispatches = dispatches,
                .gpu_microseconds = microseconds,
            };
            entry_index += 1;
        }
    }
    var file_text: ArrayList(u8) = .empty;
    try lab.KernelTimeLog.write(arena, &file_text, entries);
    const kernel_times_path: []const u8 = try runFilePath(arena, folder, .kernel_times);
    try writeWhole(arena, io, kernel_times_path, file_text.items);
}

/// Everything a SuperTrack run keeps, each file written whole: its state (`supertrack_state`), its policy, its log,
/// its rounds' times and its status, with the recent time to failure over the last rounds (`RecentRounds`). Memory:
/// every file's bytes and every path in `arena`, the caller's scratch for this save.
fn saveSuperTrack(
    arena: Allocator,
    io: Io,
    folder: []const u8,
    learner: *SuperTrackLearner,
    settings: lab.SuperTrackLearner,
    progress: *SuperTrackProgress,
    state: RunState,
) !void {
    // The state's weights and counters of the same update - never a state that is not finite: a run that failed so
    // writes only its log and status, and a save that finds it refuses (`error.StateNotFinite`), the last good state
    // kept on disk.
    learner.waitForReadback();
    const saves_state: bool = state != .failed_nonfinite;
    if (saves_state) {
        if (learner.nonfiniteCause()) |cause| {
            progress.nonfinite_cause = cause;
            return error.StateNotFinite;
        }
        const state_bytes: []u8 = try learner.exportState(arena);
        const state_path: []const u8 = try runFilePath(arena, folder, .supertrack_state);
        try writeWhole(arena, io, state_path, state_bytes);
        // The tracker as a file of networks, of the same readback: what another run starts from
        // (`RunFile.tracker_networks`), where the state is what this run carries on from.
        const tracker_bytes: []u8 = try learner.exportTracker(arena);
        const tracker_path: []const u8 = try runFilePath(arena, folder, .tracker_networks);
        try writeWhole(arena, io, tracker_path, tracker_bytes);
    }
    // The policy file: the policy, and a flow run's flow correcting it (`lab.PolicyFlow`) - what the lab plays.
    if (saves_state) {
        const policy: lab.GenoPolicy = try superTrackPolicy(arena, learner, settings.action_scale);
        const policy_bytes: []u8 = try lab.PolicyFile.encode(arena, &policy);
        const policy_path: []const u8 = try pathIn(arena, folder, RunFile.policy_name);
        try writeWhole(arena, io, policy_path, policy_bytes);
    }
    const log_path: []const u8 = try runFilePath(arena, folder, .log);
    try writeWhole(arena, io, log_path, progress.log.items);
    // The rounds' times, and - for a run that times every dispatch - each kernel's totals since this start.
    const times_path: []const u8 = try runFilePath(arena, folder, .times);
    try writeWhole(arena, io, times_path, progress.times.items);
    try saveKernelTimes(arena, io, folder, progress);
    // The learner's counts are of its fleet's steps - decisions - so they become seconds at its clock.
    const decisions_per_second: f32 = 1.0 / learner.fleet.decisionSeconds();
    // Each clip on its own line, when there are several.
    const clip_count: usize = progress.clip_labels.len;
    const clip_statuses: []lab.ClipStatus = try arena.alloc(lab.ClipStatus, if (clip_count > 1) clip_count else 0);
    for (clip_statuses, progress.clip_labels[0..clip_statuses.len], 0..) |*clip_status, label, clip| {
        clip_status.* = .{
            .clip = label,
            .recent_seconds_to_failure = progress.clip_recent[clip].secondsToFailure(decisions_per_second),
        };
    }
    const status: RunStatus = .{
        .state = state,
        .batches = progress.rounds,
        .steps = learner.exposure,
        .training_minutes = superTrackMinutes(progress),
        .servo_seconds_to_failure = progress.servo_seconds_to_failure,
        .recent_seconds_to_failure = progress.recent.secondsToFailure(decisions_per_second),
        .assist = 0,
        .written_at_seconds = native_os.wallClockSeconds(io),
        .clips = clip_statuses,
        .world_model_loss = learner.device_stats.world_model_loss,
        .critic_value_error = learner.device_stats.critic_value_error,
        .policy_gradient_norm = learner.device_stats.policy_gradient_norm,
        .windows_refused = learner.windows_refused,
        .nonfinite_actions = learner.nonfinite_actions,
        .nonfinite = progress.nonfinite_cause,
        .tripwire = if (progress.tripwire_fired) |fired| try fired.text(arena) else "",
        .collapse = progress.collapsed_clip,
        .success_active_minutes = progress.success_active_minutes,
        .success_round = progress.success_round,
    };
    var status_text: Io.Writer.Allocating = .init(arena);
    try std.zon.stringify.serialize(status, .{}, &status_text.writer);
    try status_text.writer.writeAll("\n");
    const status_path: []const u8 = try runFilePath(arena, folder, .status);
    try writeWhole(arena, io, status_path, status_text.written());
    progress.has_saved_this_start = true;
    progress.saved_at_minutes = superTrackMinutes(progress);
}

/// A CHECKPOINT under the run's iteration, its rounds of training: the learner's newest policy,
/// `policy_i<iteration>`, as every learner's run keeps them - the lab's timeline of a run, a flow run's with its flow
/// (`lab.PolicyFlow`) - and its whole state, `supertrack_state_i<iteration>`, the newest few that this start has
/// written kept - as many as the run's controls say, none when they say zero
/// (`lab.GenoControls.kept_state_checkpoints`; an earlier start's stay, so a resumed run may hold more): what a run
/// goes back to when its newest state is not the one wanted. Nothing is written when the newest readback is not finite
/// (`error.StateNotFinite`, the watchdog's). Memory: the policy, the state, their bytes and the paths in `arena`.
fn saveSuperTrackCheckpoint(
    arena: Allocator,
    io: Io,
    folder: []const u8,
    learner: *SuperTrackLearner,
    settings: lab.SuperTrackLearner,
    progress: *SuperTrackProgress,
) !void {
    learner.waitForReadback();
    if (learner.nonfiniteCause()) |cause| {
        progress.nonfinite_cause = cause;
        return error.StateNotFinite;
    }
    const iteration: u64 = learner.training_rounds;
    var name_buffer: RunFile.NameBuffer = undefined;
    // The policy's checkpoint: the lab's timeline of the run.
    const policy: lab.GenoPolicy = try superTrackPolicy(arena, learner, settings.action_scale);
    const policy_bytes: []u8 = try lab.PolicyFile.encode(arena, &policy);
    const checkpoint_name: []const u8 = RunFile.policyCheckpointName(iteration, &name_buffer);
    const checkpoint_path: []const u8 = try pathIn(arena, folder, checkpoint_name);
    try writeWhole(arena, io, checkpoint_path, policy_bytes);
    const keeps_states: bool = progress.kept_state_checkpoints > 0;
    if (!keeps_states) {
        progress.checkpointed_at_iteration = iteration;
        return;
    }
    // The state, and the oldest kept one let go once more than `kept_state_checkpoints` are. A checkpoint at the
    // iteration of the newest kept one - a run started again there - overwrites it, and is not kept twice.
    const state_bytes: []u8 = try learner.exportState(arena);
    const state_name: []const u8 = RunFile.stateCheckpointName(iteration, &name_buffer);
    const state_path: []const u8 = try pathIn(arena, folder, state_name);
    try writeWhole(arena, io, state_path, state_bytes);
    const kept: []u64 = progress.state_checkpoint_iterations[0..progress.kept_state_checkpoints];
    const count: usize = progress.state_checkpoint_count;
    const overwrote_newest: bool = count > 0 and kept[count - 1] == iteration;
    if (overwrote_newest) {
        progress.checkpointed_at_iteration = iteration;
        return;
    }
    if (progress.state_checkpoint_count == kept.len) {
        const oldest_name: []const u8 = RunFile.stateCheckpointName(kept[0], &name_buffer);
        const oldest_path: []const u8 = try pathIn(arena, folder, oldest_name);
        try native_os.deleteFileIfPresent(io, oldest_path);
        copyForwards(u64, kept[0 .. kept.len - 1], kept[1..]);
        progress.state_checkpoint_count -= 1;
    }
    kept[progress.state_checkpoint_count] = iteration;
    progress.state_checkpoint_count += 1;
    progress.checkpointed_at_iteration = iteration;
}

// ---- SuperTrack's judgements, on a thread of their own ----

/// One clip of a judgement, as the student flow is judged on it (`judgeSuperTrackStudent`): the clip and its two lines'
/// labels, the judge's starts and the whole clip's one, the student's actor on the learner's fleet, and the judge's
/// settings, which the probe reads.
const StudentJudged = struct {
    clip: *const dance.Clip,
    clip_label: []const u8,
    whole_label: []const u8,
    starts: []const usize,
    whole_starts: []const usize,
    actor: ProbedController.LearnerActor,
    judge_settings: lab.PolicyJudgeSettings,
    /// The judging the student's actor acts from, for its gaps to its policy over the judgement
    /// (`resident.StudentGaps`).
    judging: *SuperTrackLearner.Judging,
};

/// A STUDENT's JUDGEMENT ON ONE CLIP, SAID: sampled in `euler_steps` Euler steps, its falls on the policy's starts
/// (`judgement`), the whole clip's end, return and tracking (`whole`), and its action's gaps to its policy at its own
/// states (`gaps`), in an episode's first second and after it.
fn sayStudentJudged(
    io: Io,
    at: JudgedAt,
    clip_label: []const u8,
    euler_steps: u32,
    judgement: track.Judgement,
    whole: track.Judgement,
    gaps: resident.StudentGaps,
) void {
    const quality: track.QualitySums = whole.quality;
    const is_completed: bool = whole.failures == 0 and whole.reached_end == whole.starts;
    const completed: []const u8 = if (is_completed) "completed" else "fell";
    const steps_word: []const u8 = if (euler_steps == 1) "step" else "steps";
    say(io, "judged at iteration {d}, {s}, the student flow alone in {d} Euler {s}: falls every {d:.2} s, {d} of {d}" ++
        " starts; whole: {s}, normalised return {d:.3}, bodies {d:.2} cm, joints {d:.2} deg; its action off its" ++
        " policy's at its own states {d:.3} in an episode's first second, {d:.3} after", .{
        at.iteration,
        clip_label,
        euler_steps,
        steps_word,
        judgement.meanTimeToFailure(),
        judgement.failures,
        judgement.starts,
        completed,
        whole.superMimicNormalisedReturn(geno.tracking_task.super_mimic),
        quality.bodyPositionCm(),
        quality.jointDegrees(),
        gaps.firstSecondRms(),
        gaps.afterRms(),
    });
}

/// THE STUDENT FLOW JUDGED ALONE on one clip (`Resident.Judging.actor`, `FlowSettings.student`): its whole action
/// from zero noise on the learner's own fleet, on the policy's starts and on the whole clip, each a line of
/// `student_judge.csv`; then the recovery probe of it, its bands lines of `student_recovery.csv`. The same starts,
/// pushes and measures as the policy's, so the student's lines read against the policy's line for line. It acts from
/// the judgement's copy (`Resident.copyJudging`): the training after it is as it would have been. Memory: the files'
/// text in `arena`, the caller's; the judge's fleets with `gpa`, freed before it returns; the lines grow in `lists`
/// with `gpa`, as their owner's.
///
/// THEN THE SAME TWO JUDGEMENTS IN ONE EULER STEP (`Judging.setStudentEulerSteps`), into
/// `student_one_step_judge.csv` and the one-step gaps - no probe: the question is whether one step acts as the
/// flow's own steps do, and the starts and the whole clip answer it. A flow taught clean labels has a label that is
/// one point given its condition, so its learned paths are nearly straight, and one Euler step of a straight path
/// lands where any number would: the two alike, the student needs no more. Nothing to judge again where its own steps
/// are one.
fn judgeSuperTrackStudent(
    gpa: Allocator,
    arena: Allocator,
    io: Io,
    folder: ?[]const u8,
    model: *rbt.Model,
    body_names: []const []const u8,
    judged: StudentJudged,
    probe: track.RecoveryProbe,
    lists: *JudgedLists,
    at: JudgedAt,
) !void {
    const student_actor: track.Actor = judged.actor.actor;
    const fleet_options: track.Fleet.Options = judged.actor.fleet_options;
    // Its gaps to its policy over the two judgements - never the probe's, whose pushes take it elsewhere.
    judged.judging.beginStudentGaps();
    const judgement: track.Judgement =
        try track.judge(gpa, model, judged.clip, fleet_options, judged.starts, student_actor);
    const whole: track.Judgement =
        try track.judge(gpa, model, judged.clip, fleet_options, judged.whole_starts, student_actor);
    const gaps: resident.StudentGaps = judged.judging.endStudentGaps();
    lists.student_gaps = lists.student_gaps.plus(gaps);
    const judgements: *ArrayList(u8) = &lists.student_judgements;
    if (judgements.items.len == 0) {
        try judgements.appendSlice(gpa, lab.JudgeLog.header);
    }
    try lab.JudgeLog.appendLine(gpa, judgements, at.rounds, at.iteration, at.minutes, judged.clip_label, judgement);
    try lab.JudgeLog.appendLine(gpa, judgements, at.rounds, at.iteration, at.minutes, judged.whole_label, whole);
    if (folder) |run_folder| {
        const judgements_path: []const u8 = try runFilePath(arena, run_folder, .student_judgements);
        try writeWhole(arena, io, judgements_path, judgements.items);
    }
    try probeAndRecord(
        gpa,
        arena,
        io,
        folder,
        model,
        body_names,
        judged.clip,
        judged.clip_label,
        .{ .student = judged.actor },
        judged.judge_settings,
        probe,
        &lists.student_recoveries,
        .student_recoveries,
        at.rounds,
        at.minutes,
    );
    const own_steps: u32 = judged.judging.studentEulerSteps();
    sayStudentJudged(io, at, judged.clip_label, own_steps, judgement, whole, gaps);
    if (own_steps == 1) {
        return;
    }
    // THE SAME JUDGEMENTS IN ONE EULER STEP, the judging's sampler set back to the flow's own after them: the next
    // clip's judgement samples as the flow does.
    judged.judging.setStudentEulerSteps(1);
    defer judged.judging.setStudentEulerSteps(own_steps);
    judged.judging.beginStudentGaps();
    const one_step: track.Judgement =
        try track.judge(gpa, model, judged.clip, fleet_options, judged.starts, student_actor);
    const one_step_whole: track.Judgement =
        try track.judge(gpa, model, judged.clip, fleet_options, judged.whole_starts, student_actor);
    const one_step_gaps: resident.StudentGaps = judged.judging.endStudentGaps();
    lists.student_one_step_gaps = lists.student_one_step_gaps.plus(one_step_gaps);
    const one_step_lines: *ArrayList(u8) = &lists.student_one_step_judgements;
    if (one_step_lines.items.len == 0) {
        try one_step_lines.appendSlice(gpa, lab.JudgeLog.header);
    }
    try lab.JudgeLog.appendLine(gpa, one_step_lines, at.rounds, at.iteration, at.minutes, judged.clip_label, one_step);
    try lab.JudgeLog.appendLine(
        gpa,
        one_step_lines,
        at.rounds,
        at.iteration,
        at.minutes,
        judged.whole_label,
        one_step_whole,
    );
    if (folder) |run_folder| {
        const one_step_path: []const u8 = try runFilePath(arena, run_folder, .student_one_step_judgements);
        try writeWhole(arena, io, one_step_path, one_step_lines.items);
    }
    sayStudentJudged(io, at, judged.clip_label, 1, one_step, one_step_whole, one_step_gaps);
}

/// The judged lists taken from `progress` (`JudgedLists`), which holds none of them until `returnJudgedLists`; the
/// student's gaps begun afresh.
fn lendJudgedLists(progress: *SuperTrackProgress) JudgedLists {
    const taken: JudgedLists = .{
        .judgements = progress.judgements,
        .recoveries = progress.recoveries,
        .returns = progress.returns,
        .student_judgements = progress.student_judgements,
        .student_recoveries = progress.student_recoveries,
        .student_one_step_judgements = progress.student_one_step_judgements,
    };
    progress.judgements = .empty;
    progress.recoveries = .empty;
    progress.returns = .empty;
    progress.student_judgements = .empty;
    progress.student_recoveries = .empty;
    progress.student_one_step_judgements = .empty;
    progress.student_gaps = .{};
    progress.student_one_step_gaps = .{};
    return taken;
}

/// The judged lists - grown by the judgement - back in `progress`, with the student's gaps it summed.
fn returnJudgedLists(lists: *JudgedLists, progress: *SuperTrackProgress) void {
    progress.judgements = lists.judgements;
    progress.recoveries = lists.recoveries;
    progress.returns = lists.returns;
    progress.student_judgements = lists.student_judgements;
    progress.student_recoveries = lists.student_recoveries;
    progress.student_one_step_judgements = lists.student_one_step_judgements;
    progress.student_gaps = lists.student_gaps;
    progress.student_one_step_gaps = lists.student_one_step_gaps;
    lists.* = .{};
}

/// The judgement of the newest policy made ready on the training's thread (`JudgementSnapshot`): the weights of the
/// round's last update, once their readback has landed, in the mirror - which the policy's file is written from -
/// then copied with everything the judge's own actors read. Memory: every copy in `arena`, the judgement's, freed when
/// it ends.
fn snapshotSuperTrackJudgement(
    arena: Allocator,
    folder: []const u8,
    learner: *SuperTrackLearner,
    settings: lab.SuperTrackLearner,
    progress: *const SuperTrackProgress,
    controls: lab.GenoControls,
) !JudgementSnapshot {
    const fleet: *track.Fleet = learner.fleet;
    const labels_match: bool = fleet.clips.len == progress.clip_labels.len;
    assertf(labels_match, @src(), "{d} clips, {d} labels", .{ fleet.clips.len, progress.clip_labels.len });
    const model: *rbt.Model = fleet.m;
    const body_names: []const []const u8 = fleet.options.body_names;
    learner.waitForReadback();
    learner.syncMirror();
    const judging: *SuperTrackLearner.Judging = try arena.create(SuperTrackLearner.Judging);
    judging.* = try learner.copyJudging(arena, model);
    var policy: ?*lab.GenoPolicy = null;
    if (!judgesWithLearnerActor(settings)) {
        const file_policy: *lab.GenoPolicy = try arena.create(lab.GenoPolicy);
        // The learner's own policy, as a file holds it - or a file's, where `--judge-saved` names one.
        file_policy.* = if (progress.judged_policy_file) |judged_file|
            judged_file.*
        else
            try superTrackPolicy(arena, learner, settings.action_scale);
        policy = file_policy;
    }
    // The trained clips alone: the slots past them are rewritten by the training's thread while the judgement reads.
    const trained_clips: []const *const dance.Clip = fleet.clips[0..fleet.trainedClipEnd()];
    // THE BOXES EVERY JUDGEMENT CLAMPS INTO (robotgpu_plan.md v9's D22): the training fleet's - or each clip's own,
    // where `--judge-saved` asks the old judgement - for the file policy and the servo (`PolicyJudgeSettings`) and for
    // a learner judged on its own actor or its student (`learner_fleet`) alike.
    const judged_boxes: ?[]const ?rbt.RotationBox = if (progress.judges_in_clip_boxes) null else fleet.rotation_boxes;
    var learner_fleet: track.Fleet.Options = learnerJudgeFleet(settings, geno.tracking_task, body_names);
    learner_fleet.rotation_boxes = judged_boxes;
    const snapshot: JudgementSnapshot = .{
        .folder = if (progress.judges_without_writing) null else folder,
        .model = model,
        .clips = trained_clips,
        .judged_labels = progress.clip_labels[0..progress.judged_clip_count],
        .mirrored_count = progress.mirrored_clip_count,
        .body_names = body_names,
        .policy = policy,
        .judging = judging,
        .learner_fleet = learner_fleet,
        .has_student = learner.host.student != null,
        .probe = controls.probe,
        .starts_seconds = controls.judge.starts_seconds,
        .at = .{
            .rounds = progress.rounds,
            .iteration = learner.training_rounds,
            .minutes = superTrackMinutes(progress),
        },
        .rotation_boxes = judged_boxes,
        .every_trained_clip = controls.judge.every_trained_clip,
        .trained_labels = progress.clip_labels[0..trained_clips.len],
    };
    return snapshot;
}

/// EVERY TRAINED CLIP JUDGED WHOLE (robotgpu_plan.md v9's A1; `lab.JudgeSchedule.every_trained_clip`): each clip a run
/// trains on past the judged ones - their mirror images, a database's takes and theirs - played from its first frame
/// by the judged policy, as the judged clips' "/whole" lines are, each a "<label>/whole" line of judge.csv (a whole
/// row with no starts row of its own, which the judged clips' readers pass over); then the lot, the judged clips'
/// wholes (`judged_wholes`) among them, in one line: how many of every trained clip completed whole and their mean
/// normalised return, against SuperMimic's bar - NablaMimic's paper's measure, over every clip it trains on.
fn judgeEveryTrainedClip(
    gpa: Allocator,
    arena: Allocator,
    io: Io,
    snapshot: JudgementSnapshot,
    judged: ProbedController,
    judged_wholes: []const track.Judgement,
    lists: *JudgedLists,
) !void {
    const model: *rbt.Model = snapshot.model;
    const scales: track.SuperMimicScales = geno.tracking_task.super_mimic;
    const whole_clip_start = [_]usize{1};
    const whole_settings: lab.PolicyJudgeSettings = .{
        .starts = &whole_clip_start,
        .task = geno.tracking_task,
        .bodies = geno.drecon_bodies,
        .rotation_boxes = snapshot.rotation_boxes,
    };
    const iteration: u64 = snapshot.at.iteration;
    var completed_count: usize = 0;
    var return_sum: f32 = 0;
    for (snapshot.clips, snapshot.trained_labels, 0..) |clip, label, clip_index| {
        const is_judged_clip: bool = clip_index < judged_wholes.len;
        const whole: track.Judgement = if (is_judged_clip) judged_wholes[clip_index] else switch (judged) {
            .policy => |file_policy| try lab.judgePolicy(
                gpa,
                arena,
                model,
                snapshot.body_names,
                clip,
                file_policy,
                whole_settings,
            ),
            .learner_actor, .student => |learner| try track.judge(
                gpa,
                model,
                clip,
                learner.fleet_options,
                &whole_clip_start,
                learner.actor,
            ),
            .servo => try lab.judgePolicy(gpa, arena, model, snapshot.body_names, clip, null, whole_settings),
        };
        const is_completed: bool = whole.failures == 0 and whole.reached_end == whole.starts;
        const normalised_return: f32 = whole.superMimicNormalisedReturn(scales);
        completed_count += @intFromBool(is_completed);
        return_sum += normalised_return;
        if (is_judged_clip) {
            continue;
        }
        var whole_label_buffer: [96]u8 = undefined;
        const whole_label: []const u8 = try bufPrint(&whole_label_buffer, "{s}/whole", .{label});
        try lab.JudgeLog.appendLine(
            gpa,
            &lists.judgements,
            snapshot.at.rounds,
            iteration,
            snapshot.at.minutes,
            whole_label,
            whole,
        );
        const completed: []const u8 = if (is_completed) "completed" else "fell";
        say(io, "judged at iteration {d}, {s} whole (trained): {s}, normalised return {d:.3}", .{
            iteration,
            label,
            completed,
            normalised_return,
        });
    }
    const clip_count: usize = snapshot.clips.len;
    const mean_return: f32 = if (clip_count > 0) return_sum / _f32(clip_count) else 0;
    const bar: lab.JudgeLog.SuccessBar = .{};
    const meets_the_bar: bool = completed_count == clip_count and mean_return >= bar.normalised_return;
    const verdict: []const u8 = if (meets_the_bar) "SuperMimic's success over every trained clip" else "short of it";
    say(io, "judged at iteration {d}, EVERY TRAINED CLIP (A1): {d} of {d} completed whole, their mean normalised " ++
        "return {d:.3} - {s}", .{ iteration, completed_count, clip_count, mean_return, verdict });
}

/// The newest SuperTrack policy judged on EACH of the run's clips (`lab.judgePolicy`), from its snapshot
/// (`JudgementSnapshot`): a line per clip added to `judge.csv` and a probe per clip to `recovery.csv` and
/// `returns.csv` - and, before the first, the servo alone on the same starts. The judge is every learner's: Geno's
/// task, its episodes ending at SuperMimic's fall with Geno's own limits watched beside it (`track.judgeTask`),
/// DReCon's bodies, starts a second apart across each clip, the policy's mean action - so its servo lines are a PPO
/// run's, and the two runs' judgements can be read against each other. Each clip on its own: a run on the dance and
/// the get-up must not let the one's numbers hide the other's. It reads only the snapshot and writes only `lists`
/// and the five files, so it runs on any thread - its live probe's batches alone are sampled elsewhere, on the
/// training's pipe through the job's desk (`LiveRiseDesk`), which the training's thread serves. Memory: the starts and
/// the files' text in `arena`; the judge's fleets and the live probe's making with `gpa`, freed before it returns;
/// the lines grow in `lists` with `gpa`.
fn judgeSuperTrackSnapshot(
    gpa: Allocator,
    arena: Allocator,
    io: Io,
    snapshot: JudgementSnapshot,
    lists: *JudgedLists,
) !void {
    const folder: ?[]const u8 = snapshot.folder;
    const model: *rbt.Model = snapshot.model;
    const body_names: []const []const u8 = snapshot.body_names;
    const judged_labels: []const []const u8 = snapshot.judged_labels;
    const judged_clips: []const *const dance.Clip = snapshot.clips[0..judged_labels.len];
    const probe: track.RecoveryProbe = snapshot.probe;
    const judging: *SuperTrackLearner.Judging = snapshot.judging;
    const learner_fleet: track.Fleet.Options = snapshot.learner_fleet;
    const policy: ?*lab.GenoPolicy = snapshot.policy;
    const rounds: u64 = snapshot.at.rounds;
    const iteration: u64 = snapshot.at.iteration;
    const minutes: f32 = snapshot.at.minutes;
    const is_first_judgement: bool = lists.judgements.items.len == 0;
    if (is_first_judgement) {
        try lists.judgements.appendSlice(gpa, lab.JudgeLog.header);
    }
    const judged: ProbedController = if (policy) |file_policy|
        .{ .policy = file_policy }
    else
        .{ .learner_actor = .{ .actor = judging.actor(.policy), .fleet_options = learner_fleet } };
    // The student flow, when the learner has one: judged alone beside the policy, on the learner's own fleet
    // commanded by pose, as the student commands (`track.CommandForm.pose`) - its gaps to its policy summed afresh
    // over the clips.
    var student_fleet: track.Fleet.Options = learner_fleet;
    student_fleet.command = .pose;
    const student: ?ProbedController.LearnerActor = if (snapshot.has_student)
        .{ .actor = judging.actor(.student), .fleet_options = student_fleet }
    else
        null;
    // THE RETURNS' PROBE: every clip of the run in its fleet, the fallen starts lying as the run's get-up lies - the
    // first of the motion's own clips whose pose lies (`track.firstLyingClip`) - its starts three seconds apart, each
    // start fifteen characters followed six seconds.
    const return_probe: track.ReturnProbe = .{};
    const head_options: track.Fleet.Options = .{ .task = geno.tracking_task, .body_names = body_names };
    const lying_share: f32 = return_probe.lying_share;
    const lying_clip: ?usize = try track.firstLyingClip(gpa, model, judged_clips, head_options, lying_share);
    const way_clips: ?track.WayClips = wayClipsOf(judged_labels, snapshot.mirrored_count);
    // THE LIVE PROBE's GET-UPS, for a run with live get-ups, a lying clip and ways: made on this thread, sampled on
    // the training's pipe through the job's desk (`LiveProbeRises`).
    var live_rises: ?LiveProbeRises = null;
    defer if (live_rises) |*rises| rises.deinit(gpa);
    if (snapshot.live_probe) |live_probe| {
        const probes_live: bool = lying_clip != null and way_clips != null;
        if (probes_live) {
            live_rises = try LiveProbeRises.init(gpa, io, live_probe);
        }
    }
    // Each judged clip's whole judgement, kept for every trained clip's line (A1) where the schedule asks it.
    const judged_wholes: []track.Judgement = try arena.alloc(track.Judgement, judged_clips.len);
    for (judged_clips, judged_labels, 0..) |clip, clip_label, clip_index| {
        // A start every `starts_seconds` of the clip (`lab.JudgeSchedule`), in its own frames: a frame apart at least.
        const frames_between_starts: f32 = @max(snapshot.starts_seconds / clip.frame_time, 1);
        const start_spacing_frames: usize = @round(frames_between_starts);
        const starts: []usize = try track.evenStarts(arena, clip, start_spacing_frames);
        const judge_settings: lab.PolicyJudgeSettings = .{
            .starts = starts,
            .task = geno.tracking_task,
            .bodies = geno.drecon_bodies,
            .rotation_boxes = snapshot.rotation_boxes,
        };
        var return_settings: lab.PolicyJudgeSettings = judge_settings;
        return_settings.starts = try track.evenStarts(arena, clip, 3 * start_spacing_frames);
        const returns_probes: ClipReturnsProbes = .{
            .folder = folder,
            .model = model,
            .body_names = body_names,
            .clips = snapshot.clips,
            .judged_clip = clip_index,
            .lying_clip = lying_clip,
            .settings = return_settings,
            .returns = &lists.returns,
        };
        // SUPERMIMIC'S EVALUATION: the whole clip from its first frame a start is defined at, one start - recorded as
        // the clip's "/whole" line, from which its normalised return and whether it reached the end are read.
        const whole_clip_start = [_]usize{1};
        var whole_settings: lab.PolicyJudgeSettings = judge_settings;
        whole_settings.starts = &whole_clip_start;
        var whole_label_buffer: [80]u8 = undefined;
        const whole_label: []const u8 = try bufPrint(&whole_label_buffer, "{s}/whole", .{clip_label});
        // The servo alone on this clip, once: the baseline every judgement of it is read against.
        if (is_first_judgement) {
            const servo: track.Judgement =
                try lab.judgePolicy(gpa, arena, model, body_names, clip, null, judge_settings);
            try lab.JudgeLog.appendLine(gpa, &lists.judgements, 0, 0, 0, clip_label, servo);
            const servo_whole: track.Judgement =
                try lab.judgePolicy(gpa, arena, model, body_names, clip, null, whole_settings);
            try lab.JudgeLog.appendLine(gpa, &lists.judgements, 0, 0, 0, whole_label, servo_whole);
            try probeAndRecord(
                gpa,
                arena,
                io,
                folder,
                model,
                body_names,
                clip,
                clip_label,
                .servo,
                judge_settings,
                probe,
                &lists.recoveries,
                .recoveries,
                0,
                0,
            );
            try returns_probes.record(gpa, arena, io, clip_label, .servo, return_probe, 0, 0);
        }
        var judgement: track.Judgement = undefined;
        var whole: track.Judgement = undefined;
        if (policy) |file_policy| {
            judgement = try lab.judgePolicy(gpa, arena, model, body_names, clip, file_policy, judge_settings);
            whole = try lab.judgePolicy(gpa, arena, model, body_names, clip, file_policy, whole_settings);
        } else {
            // The learner judged on its own fleet, as it acts.
            const learner_actor: track.Actor = judged.learner_actor.actor;
            judgement = try track.judge(gpa, model, clip, learner_fleet, starts, learner_actor);
            whole = try track.judge(gpa, model, clip, learner_fleet, &whole_clip_start, learner_actor);
        }
        try lab.JudgeLog.appendLine(gpa, &lists.judgements, rounds, iteration, minutes, clip_label, judgement);
        try lab.JudgeLog.appendLine(gpa, &lists.judgements, rounds, iteration, minutes, whole_label, whole);
        judged_wholes[clip_index] = whole;
        try probeAndRecord(
            gpa,
            arena,
            io,
            folder,
            model,
            body_names,
            clip,
            clip_label,
            judged,
            judge_settings,
            probe,
            &lists.recoveries,
            .recoveries,
            rounds,
            minutes,
        );
        try returns_probes.record(gpa, arena, io, clip_label, judged, return_probe, rounds, minutes);
        // THE WAYS' PROBE: the same starts, the fallen and drifted ones shown the ways back from the run's own clips -
        // the get-up while down, the walk or the run toward home while far, home when near (`track.WayRule`) - its
        // lines labelled "<clip> on ways": how often the policy comes back when a way back is shown to it.
        if (way_clips) |clips_of_ways| {
            var ways_probe: track.ReturnProbe = return_probe;
            ways_probe.ways = clips_of_ways;
            var ways_label_buffer: [80]u8 = undefined;
            const ways_label: []const u8 = try bufPrint(&ways_label_buffer, "{s} on ways", .{clip_label});
            try returns_probes.record(gpa, arena, io, ways_label, judged, ways_probe, rounds, minutes);
        }
        // THE LIVE PROBE: the same starts' fallen ones given get-ups made for their own lie by the run's kept flow
        // (`LiveProbeRises`) - their walks, runs and home the rule's - its lines labelled "<clip> on live": the flow's
        // rises read beside the motion capture's, on the same lies.
        if (live_rises) |*rises| {
            var live_probe: track.ReturnProbe = return_probe;
            live_probe.ways = way_clips;
            live_probe.live_rises = rises.interface();
            var live_label_buffer: [80]u8 = undefined;
            const live_label: []const u8 = try bufPrint(&live_label_buffer, "{s} on live", .{clip_label});
            try returns_probes.record(gpa, arena, io, live_label, judged, live_probe, rounds, minutes);
        }
        if (student) |student_actor| {
            const student_judged: StudentJudged = .{
                .clip = clip,
                .clip_label = clip_label,
                .whole_label = whole_label,
                .starts = starts,
                .whole_starts = &whole_clip_start,
                .actor = student_actor,
                .judge_settings = judge_settings,
                .judging = judging,
            };
            try judgeSuperTrackStudent(gpa, arena, io, folder, model, body_names, student_judged, probe, lists, .{
                .rounds = rounds,
                .iteration = iteration,
                .minutes = minutes,
            });
        }
        // The judge's falls, and the reference lost by Geno's own limits beside them (`track.judgeTask`).
        const error_seconds: f32 = judgement.meanTimeToFailureError() orelse 0;
        say(io, "judged at iteration {d}, {s}: falls every {d:.2} s (standard error {d:.2} s), {d} of {d} starts;" ++
            " loses the reference every {d:.2} s, {d} of {d}", .{
            iteration,
            clip_label,
            judgement.meanTimeToFailure(),
            error_seconds,
            judgement.failures,
            judgement.starts,
            judgement.meanTimeToReferenceLoss(),
            judgement.reference_losses,
            judgement.starts,
        });
        // SuperMimic's evaluation of the whole clip, and BlinkMimic's measures of its tracking (`track.QualitySums`).
        const quality: track.QualitySums = whole.quality;
        const is_completed: bool = whole.failures == 0 and whole.reached_end == whole.starts;
        const completed: []const u8 = if (is_completed) "completed" else "fell";
        say(io, "judged at iteration {d}, {s} whole: {s}, normalised return {d:.3}; bodies {d:.2} cm and {d:.2} deg," ++
            " joints {d:.2} deg, foot slip {d:.2} cm/s (the reference's {d:.2}), contact {d:.3}, depth {d:.3} mm", .{
            iteration,
            clip_label,
            completed,
            whole.superMimicNormalisedReturn(geno.tracking_task.super_mimic),
            quality.bodyPositionCm(),
            quality.bodyRotationDegrees(),
            quality.jointDegrees(),
            quality.footSlipCmPerSecond(),
            quality.referenceFootSlipCmPerSecond(),
            quality.contactAgreement(),
            quality.penetrationMm(),
        });
    }
    if (snapshot.every_trained_clip) {
        try judgeEveryTrainedClip(gpa, arena, io, snapshot, judged, judged_wholes, lists);
    }
    if (folder) |run_folder| {
        const judgements_path: []const u8 = try runFilePath(arena, run_folder, .judgements);
        try writeWhole(arena, io, judgements_path, lists.judgements.items);
    }
}

/// A JUDGEMENT ENDED, recorded on the training's thread with its lists given back (`finishSuperTrackJudgement`): the
/// iteration judged, the student's gaps the round lines carry until the next, the collapse alarm and the success
/// over every judgement the run has, and the minutes it took on its own thread - carried into the next round's line.
fn recordSuperTrackJudgement(
    io: Io,
    progress: *SuperTrackProgress,
    at: JudgedAt,
    working_ms: f64,
) void {
    progress.judged_at_iteration = at.iteration;
    progress.newest_student_gaps = progress.student_gaps;
    progress.newest_student_one_step_gaps = progress.student_one_step_gaps;
    // The collapse alarm, over every judgement the run has: said once, when a clip first collapses.
    const judged_labels: []const []const u8 = progress.clip_labels[0..progress.judged_clip_count];
    const judgements_in_a_row: u32 = 3;
    const collapsed: []const u8 = lab.JudgeLog.collapsedClip(
        progress.judgements.items,
        judged_labels,
        judgements_in_a_row,
    ) orelse "";
    const is_new_collapse: bool = collapsed.len > 0 and !eql(u8, collapsed, progress.collapsed_clip);
    if (is_new_collapse) {
        say(io, "ALARM: on {s} the policy, once better than the servo, has been no better three judgements running", .{
            collapsed,
        });
    }
    progress.collapsed_clip = collapsed;
    noteSuperTrackSuccess(io, progress);
    progress.pending_judging_ms = @floatCast(working_ms);
    const judging_seconds: f64 = working_ms / 1000;
    say(io, "judging and probing iteration {d} took {d:.1} s on its own thread", .{ at.iteration, judging_seconds });
}

/// A judgement's thread (`JudgementJob`): the snapshot judged into the lent lists, the time it took, then the flag
/// the training's thread reads - set last, once everything else is written.
fn runSuperTrackJudgement(
    job: *JudgementJob,
    gpa: Allocator,
    io: Io,
    machine_share: ?*const z.MachineShare,
) void {
    const arena: Allocator = job.arena_state.allocator();
    job.result = judgeSuperTrackSnapshot(gpa, arena, io, job.snapshot, &job.lists);
    job.working_ms = ClockReading.now(machine_share).workingMsSince(job.started);
    job.is_done.store(true, .release);
}

/// THE LIVE PROBE's ASK SERVED, on the training's thread, if the judgement under way left one on its desk
/// (`LiveRiseDesk.serve`): sampled by the live get-ups' flow on the learner's pipe. Nothing without a judgement under
/// way, or without live get-ups (`live_loop`). Scratch from `gpa`, freed before the return.
fn serveJudgementAsk(
    gpa: Allocator,
    progress: *SuperTrackProgress,
    live_loop: ?*LiveGetUpLoop,
    learner: *SuperTrackLearner,
) !void {
    const job: *JudgementJob = progress.judgement_in_flight orelse return;
    const loop: *LiveGetUpLoop = live_loop orelse return;
    try job.desk.serve(gpa, loop.live_flow, learner.kit.pipe);
}

/// THE NEWEST POLICY's JUDGEMENT BEGUN on a thread of its own (`JudgementJob`): its snapshot taken here, on the
/// training's thread - the only part of it the training waits for, counted as a pause of the active clock
/// (`superTrackActiveMinutes`) - with, for a run with live get-ups (`live_loop`), what its live probe reads; the
/// progress's judged lists lent to it, and the thread started. None may be under way.
fn startSuperTrackJudgement(
    gpa: Allocator,
    io: Io,
    folder: []const u8,
    learner: *SuperTrackLearner,
    settings: lab.SuperTrackLearner,
    progress: *SuperTrackProgress,
    controls: lab.GenoControls,
    live_loop: ?*const LiveGetUpLoop,
) !void {
    const is_idle: bool = progress.judgement_in_flight == null;
    assertf(is_idle, @src(), "a judgement begun while another is under way", .{});
    const snapshot_start: ClockReading = .now(progress.machine_share);
    const job: *JudgementJob = try gpa.create(JudgementJob);
    errdefer gpa.destroy(job);
    job.* = .{
        .arena_state = ArenaAllocator.init(gpa),
        .snapshot = undefined,
        .lists = .{},
        .started = snapshot_start,
        .thread = undefined,
        .is_done = std.atomic.Value(bool).init(false),
    };
    errdefer job.arena_state.deinit();
    const arena: Allocator = job.arena_state.allocator();
    job.snapshot = try snapshotSuperTrackJudgement(arena, folder, learner, settings, progress, controls);
    if (live_loop) |loop| {
        const flow: lab.FlowReference = loop.live_flow.flow;
        job.snapshot.live_probe = .{
            .imported = loop.maker.baking.imported,
            .kept = loop.live_flow.kept,
            .flow = flow,
            .desk = &job.desk,
            .noise_seed = flow.rollout_seed +% job.snapshot.at.iteration,
        };
    }
    job.lists = lendJudgedLists(progress);
    errdefer returnJudgedLists(&job.lists, progress);
    // The judged policy's fingerprint (`Judging.fingerprint`), taken before the judgement's thread reads the copy: the
    // same numbers wherever the same policy is judged. A policy file judged in the learner's place (`--judge-saved
    // --policy`) is not the learner's copy: its line says so, and gives no fingerprint of weights it does not judge.
    const print: SuperTrackLearner.Judging.Fingerprint = job.snapshot.judging.fingerprint();
    const judges_a_file: bool = progress.judged_policy_file != null;
    job.thread = try std.Thread.spawn(.{}, runSuperTrackJudgement, .{ job, gpa, io, progress.machine_share });
    progress.judgement_in_flight = job;
    progress.paused_ms += ClockReading.now(progress.machine_share).workingMsSince(snapshot_start);
    if (judges_a_file) {
        say(io, "judging iteration {d} on its own thread - the policy file named (--policy), not the learner's " ++
            "weights", .{job.snapshot.at.iteration});
        return;
    }
    say(io, "judging iteration {d} on its own thread - the judged policy's fingerprint: weights {x:0>16}, " ++
        "normaliser {x:0>16}, flow {x:0>16}", .{
        job.snapshot.at.iteration,
        print.weights,
        print.normaliser,
        print.flow,
    });
}

/// THE JUDGEMENT UNDER WAY ENDED: its thread joined - at once when it is done, else waited for, the wait counted as a
/// pause, its live probe's asks served as it waits (`serveJudgementAsk`: its thread may be waiting on the training's
/// pipe) - its lists given back to the progress, its memory freed, and, when it judged to the end, recorded
/// (`recordSuperTrackJudgement`); its error, if it failed. Nothing when none is under way.
fn finishSuperTrackJudgement(
    gpa: Allocator,
    io: Io,
    progress: *SuperTrackProgress,
    live_loop: ?*LiveGetUpLoop,
    learner: *SuperTrackLearner,
) !void {
    const job: *JudgementJob = progress.judgement_in_flight orelse return;
    const wait_start: ClockReading = .now(progress.machine_share);
    while (!job.is_done.load(.acquire)) {
        try serveJudgementAsk(gpa, progress, live_loop, learner);
        try io.sleep(.fromMilliseconds(1), .awake);
    }
    job.thread.join();
    progress.paused_ms += ClockReading.now(progress.machine_share).workingMsSince(wait_start);
    progress.judgement_in_flight = null;
    returnJudgedLists(&job.lists, progress);
    const at: JudgedAt = job.snapshot.at;
    const result: anyerror!void = job.result;
    const working_ms: f64 = job.working_ms;
    job.arena_state.deinit();
    gpa.destroy(job);
    try result;
    recordSuperTrackJudgement(io, progress, at, working_ms);
}

/// The judgement under way, if one is, ended without a record - the run leaving early, on an error or a refusal: its
/// desk closed, so that a live probe waiting on the training's pipe fails at once, then joined, its lists given back,
/// its memory freed.
fn abandonSuperTrackJudgement(gpa: Allocator, progress: *SuperTrackProgress) void {
    const job: *JudgementJob = progress.judgement_in_flight orelse return;
    job.desk.close();
    job.thread.join();
    progress.judgement_in_flight = null;
    returnJudgedLists(&job.lists, progress);
    job.arena_state.deinit();
    gpa.destroy(job);
}

/// THE NEWEST POLICY JUDGED NOW: begun and waited for (`startSuperTrackJudgement`, `finishSuperTrackJudgement`) - at
/// the run's end, where nothing is left to train meanwhile.
fn judgeSuperTrackNow(
    gpa: Allocator,
    io: Io,
    folder: []const u8,
    learner: *SuperTrackLearner,
    settings: lab.SuperTrackLearner,
    progress: *SuperTrackProgress,
    controls: lab.GenoControls,
    live_loop: ?*LiveGetUpLoop,
) !void {
    try startSuperTrackJudgement(gpa, io, folder, learner, settings, progress, controls, live_loop);
    try finishSuperTrackJudgement(gpa, io, progress, live_loop, learner);
}

/// THE SAVED POLICY JUDGED THREE WAYS, NOTHING TRAINED (`--judge-saved`): the folder's state at its round - or the
/// tracker its recipe starts from - judged by the run's own judge: first its policy's slow average as every judgement
/// reads it since Dec 19, its tracker's targets clamped into the training fleet's rotation boxes (D22); then the same
/// average in each judged clip's own boxes, as its run's judge read it before
/// (`SuperTrackProgress.judges_in_clip_boxes`); then its live policy, the weights its characters act with in training
/// (`SuperTrackLearner.judgeLivePolicy`), in the training fleet's boxes again. Each judgement's lines on the console,
/// nothing saved: whether the failures a run's judge finds are its average's, its judge's boxes' or its policy's. A
/// run that keeps no slow average is judged twice, in the two boxes; a policy file named (`policy_path`, `--policy`)
/// is judged once, in the training fleet's boxes, in place of the saved policy.
fn judgeSavedSuperTrack(
    gpa: Allocator,
    io: Io,
    folder: []const u8,
    learner: *SuperTrackLearner,
    settings: lab.SuperTrackLearner,
    progress: *SuperTrackProgress,
    controls: lab.GenoControls,
    policy_path: []const u8,
) !Exit {
    // NOTHING WRITTEN: the judgements' lines on the console alone - the run's judge.csv, recovery.csv, returns.csv and
    // the student's files as they were.
    progress.judges_without_writing = true;
    // A POLICY FILE NAMED (`--policy`): judged in the training fleet's boxes alone - a checkpoint's file holds the
    // policy the run's own judge read at its round (judge.csv - in each clip's own boxes before Dec 19), and no live
    // policy.
    if (policy_path.len > 0) {
        if (judgesWithLearnerActor(settings)) {
            say(io, "geno_trainer: refused: --policy - a flow run is judged by its learner's own actor, no file", .{});
            return .refused;
        }
        var file_arena_state: ArenaAllocator = .init(gpa);
        defer file_arena_state.deinit();
        const file_arena: Allocator = file_arena_state.allocator();
        const bytes: []const u8 = try readWhole(file_arena, io, policy_path, RunFile.most_bytes) orelse {
            say(io, "geno_trainer: refused: --policy - no file at {s}", .{policy_path});
            return .refused;
        };
        const file_policy: lab.GenoPolicy = lab.PolicyFile.decode(file_arena, bytes) catch |err| {
            say(io, "geno_trainer: refused: --policy - {s} is no policy file ({s})", .{ policy_path, @errorName(err) });
            return .refused;
        };
        progress.judged_policy_file = &file_policy;
        defer progress.judged_policy_file = null;
        say(io, "geno_trainer: --judge-saved: the policy file {s}, in the training fleet's boxes", .{policy_path});
        try judgeSuperTrackNow(gpa, io, folder, learner, settings, progress, controls, null);
        return .finished;
    }
    const keeps_average: bool = learner.policy_average_count > 0;
    const judged_first: []const u8 = if (keeps_average) "the policy's slow average" else "the policy (no slow average)";
    say(io, "geno_trainer: --judge-saved: round {d} judged, nothing trained - first {s}", .{
        learner.training_rounds,
        judged_first,
    });
    try judgeSuperTrackNow(gpa, io, folder, learner, settings, progress, controls, null);
    say(io, "geno_trainer: --judge-saved: round {d} again - {s}, its targets in each judged clip's own boxes", .{
        learner.training_rounds,
        judged_first,
    });
    progress.judges_in_clip_boxes = true;
    try judgeSuperTrackNow(gpa, io, folder, learner, settings, progress, controls, null);
    progress.judges_in_clip_boxes = false;
    if (!keeps_average) {
        return .finished;
    }
    learner.judgeLivePolicy();
    say(io, "geno_trainer: --judge-saved: round {d} again - the live policy, the weights its characters act with", .{
        learner.training_rounds,
    });
    try judgeSuperTrackNow(gpa, io, folder, learner, settings, progress, controls, null);
    return .finished;
}

// ---- Resuming a SuperTrack run, and its tripwires ----

/// Whether the folder's policy file plays as the learner acts: read back, decoded, and asked through the lab's own
/// decider (`lab.PolicyDecider`) for every character's action now, against the learner's mirror (`policyRow` on
/// `features`). To rounding, not to the bit: the mirror sums the goal's and the state's contributions interleaved,
/// the file's first layer one after the other (exactly as the kit does) - a few parts in a million of the largest
/// action. Run once a start, after the first save: a file that plays otherwise is the program's fault, and the run
/// fails rather than leave a policy the lab would play wrongly. Memory: the file, the policy, the decider and the
/// buffers in `arena`.
fn superTrackPolicyPlaysAsTrained(
    arena: Allocator,
    io: Io,
    folder: []const u8,
    learner: *SuperTrackLearner,
) !bool {
    const path: []const u8 = try pathIn(arena, folder, RunFile.policy_name);
    const bytes: []u8 = try readWhole(arena, io, path, RunFile.most_bytes) orelse return false;
    const file_policy: lab.GenoPolicy = try lab.PolicyFile.decode(arena, bytes);
    // Played on the learner's own fleet, which takes a whole decision a step: the file's interval, `decimation` of a
    // player's single physics steps, is one of this fleet's steps - so its goal is the reference a decision ahead, as
    // the learner's is (`resident.FeatureRule.decision_steps`), not `decimation` decisions ahead.
    var policy: lab.GenoPolicy = file_policy;
    policy.decimation = 1;
    const fleet: *track.Fleet = learner.fleet;
    const character_count: usize = fleet.options.envs;
    const action_count: usize = learner.host.raw.len;
    var decider: lab.PolicyDecider = try .init(arena, fleet.m, fleet.options.body_names, geno.drecon_bodies, &policy);
    var controller: z.robot_policy.Controller =
        try .init(arena, fleet.m, decider.subset, character_count, policy.controllerOptions());
    const decided_actions: []f32 = try arena.alloc(f32, character_count * action_count);
    decider.decide(&policy, &controller, fleet, character_count, decided_actions);
    // The learner's own answer: the judged policy's, corrected by the flow from zero noise where the run has one that
    // acts - as the learner's judging actor acts (`Resident.judgeActor`). A student flow is no part of the policy.
    const has_flow: bool = learner.flowActs();
    const zero_noise: []f32 = try arena.alloc(f32, learner.host.flow_coefficients.len);
    @memset(zero_noise, 0);
    var worst_difference: f32 = 0.0;
    var largest_action: f32 = 0.0;
    for (0..character_count) |character| {
        learner.features(character);
        if (has_flow) {
            learner.host.correctedRowOf(learner.host.judged, zero_noise);
        } else {
            learner.host.policyRowOf(learner.host.judged);
        }
        const from_file: []const f32 = decided_actions[character * action_count ..][0..action_count];
        for (from_file, learner.host.raw) |file_component, mirror_component| {
            worst_difference = @max(worst_difference, @abs(file_component - mirror_component));
            largest_action = @max(largest_action, @abs(mirror_component));
        }
    }
    const rounding_allowed: f32 = 1.0e-5 * @max(largest_action, 1.0e-3);
    const plays_as_trained: bool = worst_difference <= rounding_allowed;
    if (!plays_as_trained) {
        say(io, "the policy file's actions are up to {d} from the learner's, {d} allowed, the largest action {d}", .{
            worst_difference,
            rounding_allowed,
            largest_action,
        });
    }
    return plays_as_trained;
}

/// A run file's text, as an earlier start left it, back into `text` - whose lines the next write of the file rewrites
/// whole - or `text` left as it is when the folder has no such file. Memory: the file read into `arena`; its copy grows
/// in `text` with `gpa`, as its owner's.
fn restoreRunText(
    gpa: Allocator,
    arena: Allocator,
    io: Io,
    folder: []const u8,
    file: RunFile,
    text: *ArrayList(u8),
) !void {
    const path: []const u8 = try runFilePath(arena, folder, file);
    const saved: []u8 = try readWhole(arena, io, path, RunFile.most_bytes) orelse return;
    text.clearRetainingCapacity();
    try text.appendSlice(gpa, saved);
}

/// HOW A SUPERTRACK RUN's START FOUND ITS FOLDER (`resumeSuperTrack`): no state - the run's first start; its state
/// read back - carrying on; or a state that is not this run's - refused.
const ResumeOutcome = enum { first_start, resumed, refused };

/// Carries a SuperTrack run on from the folder's state and log, when it has them: `resumed`; `first_start` where the
/// folder holds no state. `refused`, after saying why, when the state is not this learner's
/// (`Resident.stateProblem` names the first thing that differs) - nothing in the folder is then overwritten. The
/// replay is not kept: the first rounds refill it before the first update. Memory: the folder's files read into
/// `arena`, the caller's scratch for this start; the log copied into `progress.log` with `gpa`, which `progress` owns
/// for the rest of the run.
fn resumeSuperTrack(
    gpa: Allocator,
    arena: Allocator,
    io: Io,
    folder: []const u8,
    learner: *SuperTrackLearner,
    progress: *SuperTrackProgress,
) !ResumeOutcome {
    const state_path: []const u8 = try runFilePath(arena, folder, .supertrack_state);
    const state_bytes: []u8 = try readWhole(arena, io, state_path, RunFile.most_bytes) orelse return .first_start;
    if (learner.stateProblem(state_bytes)) |problem| {
        say(io, "geno_trainer: refused: the folder's SuperTrack state is not this run's ({s})", .{problem});
        return .refused;
    }
    try learner.importState(gpa, state_bytes);
    const judgements_path: []const u8 = try runFilePath(arena, folder, .judgements);
    if (try readWhole(arena, io, judgements_path, RunFile.most_bytes)) |saved_judgements| {
        progress.judgements.clearRetainingCapacity();
        try progress.judgements.appendSlice(gpa, saved_judgements);
        progress.judged_at_iteration = lastJudgedIteration(saved_judgements);
    }
    // The probes' lines and the student's carry on after the earlier starts' too: each file is rewritten whole at the
    // next judgement, from what the progress holds.
    try restoreRunText(gpa, arena, io, folder, .recoveries, &progress.recoveries);
    try restoreRunText(gpa, arena, io, folder, .student_judgements, &progress.student_judgements);
    try restoreRunText(gpa, arena, io, folder, .student_recoveries, &progress.student_recoveries);
    try restoreRunText(gpa, arena, io, folder, .student_one_step_judgements, &progress.student_one_step_judgements);
    try restoreRunText(gpa, arena, io, folder, .returns, &progress.returns);
    const log_path: []const u8 = try runFilePath(arena, folder, .log);
    if (try readWhole(arena, io, log_path, RunFile.most_bytes)) |saved_log| {
        progress.log.clearRetainingCapacity();
        try progress.log.appendSlice(gpa, saved_log);
        progress.minutes_before_this_start = lastLoggedMinutes(saved_log);
        const rounds_text: []const u8 = lastLoggedColumn(saved_log, 0) orelse "0";
        progress.rounds = parseInt(u64, rounds_text, 10) catch 0;
        const logged_active: ?f64 = lab.SuperTrackLog.numberAtRound(saved_log, "active_minutes", progress.rounds);
        progress.active_minutes_before_this_start = @floatCast(logged_active orelse 0);
        noteSuperTrackSuccess(io, progress);
    }
    // The rounds' times carry on after the earlier starts' lines.
    const times_path: []const u8 = try runFilePath(arena, folder, .times);
    if (try readWhole(arena, io, times_path, RunFile.most_bytes)) |saved_times| {
        progress.times.clearRetainingCapacity();
        try progress.times.appendSlice(gpa, saved_times);
    }
    say(io, "geno_trainer: resumed from round {d}, {d} world and {d} policy updates", .{
        progress.rounds,
        learner.world_updates,
        learner.policy_updates,
    });
    return .resumed;
}

/// THE TRACKER FROM ANOTHER RUN's FILE (`lab.SuperTrackLearner.start_from`) into `learner`, at the run's first start:
/// the file at `path` read whole (`readStartFile`) and taken part by part (`Resident.importTracker`) - the parts taken
/// said. A file the learner refuses - not a file of networks, a required part missing, a part shaped for another
/// learner, numbers that are not finite - is said, and the run refused (`error.StartFileRefused`). Memory: the file's
/// bytes in `arena`; the import's scratch with `gpa`, freed before the return.
fn startTrackerFromFile(
    gpa: Allocator,
    arena: Allocator,
    io: Io,
    learner: *SuperTrackLearner,
    path: []const u8,
) !void {
    const file_bytes: []const u8 = try readStartFile(arena, io, path);
    const parts: SuperTrackLearner.TrackerParts = learner.importTracker(gpa, file_bytes) catch |err| {
        const why: []const u8 = switch (err) {
            error.NotANetworkFile => "it is not a file of networks",
            error.BlockMissing => "it lacks a part this tracker needs",
            error.BlockShapeDiffers => "a part was laid out for another tracker's shape than this run's",
            error.TrackerNumbersUnusable => "a part holds numbers that are not finite, or spreads not above zero",
            else => return err,
        };
        say(io, "geno_trainer: refused: learner.supertrack.start_from: {s}: {s}", .{ path, why });
        return error.StartFileRefused;
    };
    var names_buffer: [512]u8 = undefined;
    var names_writer: Io.Writer = .fixed(&names_buffer);
    var parts_iterator: SuperTrackLearner.TrackerParts.Iterator = parts.iterator();
    while (parts_iterator.next()) |part| {
        names_writer.print(" {s}", .{@tagName(part)}) catch break;
    }
    say(io, "geno_trainer: the tracker starts from {s} - its parts:{s}", .{ path, names_writer.buffered() });
}

/// THE SERVO's OFFSETS FROM THE POLICY over every character on the device (`lab.OffsetMagnitudes`): each character's
/// applied action as the simulator holds it - the joints' offsets, before the limbs' stiffnesses - times the action's
/// scale, in radians. Memory: its arrays in `gpa`, freed before it returns.
fn characterOffsetMagnitudes(
    gpa: Allocator,
    characters: *DeviceCharacters,
    learner: *const SuperTrackLearner,
) !lab.OffsetMagnitudes {
    const first_world: u32 = learner.device_acting.?.first_world;
    const applied: @FieldType(robotgpu.WorldStateLayout, "applied_actions") =
        characters.simulator.layout.world_f.applied_actions;
    const character_count: usize = learner.fleet.options.envs;
    const applied_block: []f32 = try gpa.alloc(f32, character_count * applied.stride);
    defer gpa.free(applied_block);
    characters.simulator.pipe.readRange(.world_f, applied.at(first_world, 0), applied_block);
    const offset_count: usize = track.actionSize(learner.fleet.m);
    const offsets: []f32 = try gpa.alloc(f32, character_count * offset_count);
    defer gpa.free(offsets);
    const action_scale: f32 = learner.fleet.options.action_scale;
    for (0..character_count) |character| {
        const applied_offsets: []const f32 = applied_block[character * applied.stride ..][0..offset_count];
        const character_offsets: []f32 = offsets[character * offset_count ..][0..offset_count];
        for (applied_offsets, character_offsets) |applied_number, *offset| {
            offset.* = action_scale * applied_number;
        }
    }
    const scratch: []f32 = try gpa.alloc(f32, offsets.len);
    defer gpa.free(scratch);
    return lab.offsetMagnitudes(offsets, scratch);
}

/// The records the device acting's books have taken with a planner's action since the run's start (`LabelBooks`):
/// kept, dropped for any reason, or in a stretch not yet settled - every label that arrived. 0 without the books.
fn labelledRecordsArrived(learner: *const SuperTrackLearner) u64 {
    const acting: SuperTrackLearner.DeviceActing = learner.device_acting orelse return 0;
    const labels: track.LabelBooks = acting.books.labels;
    var arrived: u64 = labels.labels_kept + labels.labels_dropped_with_failed_plans;
    arrived += labels.labels_dropped_after_losses + labels.labels_dropped_at_episode_ends;
    for (labels.stretch_length) |open_records| {
        arrived += open_records;
    }
    return arrived;
}

/// Whether network `network` was due updates between the tripwires' first reading `start` and now: the world model at
/// every round - unless the simulator's gradient teaches, which updates none (`resident.SimulatorGradient`); the
/// policy once the world model's time alone is over (`Options.world_alone_updates`); the critic and the flow where
/// they had updates - a flow learns only once examples have come (teacher 2), and judging either before would fire on
/// a run that is learning as it should.
fn networkDueUpdates(
    network: SuperTrackLearner.Network,
    learner: *const SuperTrackLearner,
    start: TripwireStart,
) bool {
    return switch (network) {
        .world_model => !learner.options.simulator_gradient.enabled,
        .policy => learner.world_updates >= learner.options.world_alone_updates,
        .critic => learner.critic_updates > start.critic_updates,
        .flow => start.flow_examples > 0 and learner.label_updates > start.label_updates,
    };
}

/// The console's line for tripwires that hold (`judgeTripwires`): what each part read - so a night's console shows
/// every run was judged, and how far from each bar it stood.
fn sayTripwiresHold(io: Io, round: u64, reading: lab.TripwireReading) void {
    var networks_buffer: [256]u8 = undefined;
    var networks_text: Io.Writer = .fixed(&networks_buffer);
    for (reading.networks, 0..) |network, index| {
        const separator: []const u8 = if (index == 0) "" else ", ";
        const judged: []const u8 = if (network.updated) "" else " (not yet due)";
        const change: f32 = network.largest_change;
        // A line too long for the buffer is cut where it filled: the console's words, not a number anything reads.
        networks_text.print("{s}{s} {e:.1}{s}", .{ separator, network.name, change, judged }) catch break;
    }
    var teacher_buffer: [96]u8 = undefined;
    const teacher_text: []const u8 = if (reading.teacher) |arrivals|
        bufPrint(&teacher_buffer, ", {d} labelled records and {d} lookaheads arrived", .{
            arrivals.labelled_records,
            arrivals.lookaheads,
        }) catch ""
    else
        "";
    var offsets_buffer: [96]u8 = undefined;
    const offsets_text: []const u8 = if (reading.offsets) |offsets|
        bufPrint(&offsets_buffer, ", the servo's offsets up to {d:.2} rad, {d:.3} typical", .{
            offsets.largest,
            offsets.median,
        }) catch ""
    else
        "";
    say(io, "geno_trainer: the tripwires hold at round {d} - the replay moving{s}, the weights' largest moves: " ++
        "{s}{s}", .{
        round,
        teacher_text,
        networks_text.buffered(),
        offsets_text,
    });
}

/// THE TRIPWIRES (`lab.Tripwire`), at a round's end: the first reading at the first round past the warm-up whose end
/// has the learner's weights back (`TripwireStart`); `judged_after_rounds` rounds later the judgement - the tripwire
/// that fired, or null,
/// said on the console when they hold. Judged once; nothing is read after. Memory: the first reading's weights in
/// `gpa`, freed at the judgement (or with the progress, for a run that ends before it).
fn judgeTripwires(
    gpa: Allocator,
    io: Io,
    settings: lab.SuperTrackLearner,
    learner: *SuperTrackLearner,
    device_characters: ?*DeviceCharacters,
    progress: *SuperTrackProgress,
) !?lab.TripwireFired {
    if (progress.tripwires_judged) {
        return null;
    }
    // Through the warm-up no network is updated, by design (`resident.Options.warmup_decisions`): the tripwires'
    // first reading waits for its end, so their rounds are rounds that train.
    if (learner.warmingUp()) {
        return null;
    }
    const parameter_count: usize = learner.params_end;
    const readback: []const f32 = learner.kit.pipe.readLatest(.params) orelse return null;
    if (readback.len < parameter_count) {
        return null;
    }
    const weights: []const f32 = readback[0..parameter_count];
    const start: TripwireStart = progress.tripwire_start orelse {
        progress.tripwire_start = .{
            .parameters = try gpa.dupe(f32, weights),
            .round = progress.rounds,
            .policy_updates = learner.policy_updates,
            .critic_updates = learner.critic_updates,
            .label_updates = learner.label_updates,
            .flow_examples = learner.distillationExamples(),
            .replay_head = learner.data.ring.appended,
        };
        return null;
    };
    const bars: lab.TripwireBars = progress.tripwire_bars;
    if (progress.rounds - start.round < bars.judged_after_rounds) {
        return null;
    }
    progress.tripwires_judged = true;
    defer {
        gpa.free(start.parameters);
        progress.tripwire_start = null;
    }
    // Every network the learner has: due updates since the first reading or not, how far its weights moved, and its
    // gradient's length where it is measured - where it is bounded.
    const stats: @FieldType(SuperTrackLearner, "device_stats") = learner.device_stats;
    const networks = [_]SuperTrackLearner.Network{ .world_model, .policy, .critic, .flow };
    var motions: [networks.len]lab.NetworkMotion = undefined;
    var motion_count: usize = 0;
    for (networks) |network| {
        const range: SuperTrackLearner.ParameterRange = learner.networkParameters(network) orelse continue;
        const before: []const f32 = start.parameters[range.first..][0..range.count];
        const after: []const f32 = weights[range.first..][0..range.count];
        const gradient_norm: ?f32 = switch (network) {
            .world_model => if (settings.world_gradient_clip > 0) stats.world_gradient_norm else null,
            .policy => if (settings.policy_gradient_clip > 0) stats.policy_gradient_norm else null,
            .critic, .flow => null,
        };
        motions[motion_count] = .{
            .name = network.label(),
            .updated = networkDueUpdates(network, learner, start),
            .largest_change = lab.largestChange(before, after),
            .gradient_norm = gradient_norm,
        };
        motion_count += 1;
    }
    // The teacher's arrivals, where its planners act on the device.
    const has_teacher: bool = settings.teacher.planners > 0 and learner.device_acting != null;
    const recording: ?resident.CandidateRecording = learner.candidate_recording;
    const lookaheads: u64 = if (recording) |candidates| candidates.lookaheads_complete else 0;
    const arrivals: lab.TeacherArrivals = .{
        .labelled_records = labelledRecordsArrived(learner),
        .lookaheads = lookaheads,
    };
    // The servo's offsets, where the characters live on the device.
    const offsets: ?lab.OffsetMagnitudes = if (device_characters) |characters|
        try characterOffsetMagnitudes(gpa, characters, learner)
    else
        null;
    const replay_head: ?u64 = learner.data.ring.appended;
    const reading: lab.TripwireReading = .{
        .replay_moved = replay_head != null and replay_head != start.replay_head,
        .teacher = if (has_teacher) arrivals else null,
        .networks = motions[0..motion_count],
        .offsets = offsets,
    };
    const fired: ?lab.TripwireFired = lab.firstTripwire(reading, bars);
    if (fired == null) {
        sayTripwiresHold(io, progress.rounds, reading);
    }
    return fired;
}

/// Whether a SuperTrack run must end now, and how: something no longer finite (the watchdog), its folder's `stop` file,
/// or one of its limits (`lab.GenoControls.limitReached`) - rounds of training, policy updates, or hours of training.
fn superTrackEndState(
    arena: Allocator,
    io: Io,
    folder: []const u8,
    controls: lab.GenoControls,
    learner: *const SuperTrackLearner,
    progress: *SuperTrackProgress,
) !?RunState {
    // The watchdog: anything no longer finite ends the run before another round can save it.
    if (learner.nonfiniteCause()) |cause| {
        progress.nonfinite_cause = cause;
        return .failed_nonfinite;
    }
    const stop_path: []const u8 = try runFilePath(arena, folder, .stop);
    if (fileExists(io, stop_path)) {
        return .stopped;
    }
    const hours_trained: f32 = superTrackMinutes(progress) / 60.0;
    const is_past_a_limit: bool = controls.limitReached(hours_trained, learner.policy_updates, learner.training_rounds);
    return if (is_past_a_limit) .finished else null;
}

// ---- A SuperTrack round, reported ----

/// One clip's recent time to a fall as the console line says it - "dance 1.20 s", or "dance no falls" while nothing on
/// it fell in the recent rounds - in `buffer`; "?" if it does not fit.
fn clipTimeText(buffer: []u8, label: []const u8, seconds: ?f32) []const u8 {
    if (seconds) |clip_seconds| {
        return bufPrint(buffer, "{s} {d:.2} s", .{ label, clip_seconds }) catch "?";
    }
    return bufPrint(buffer, "{s} no falls", .{label}) catch "?";
}

/// A line of SuperTrack's progress, at most every `report_interval_ms`: the run, its round, its minutes, its updates
/// and the recent time to failure - a fall, by the training task's termination (`lab.superTrackTrainingTask`).
fn reportSuperTrack(
    io: Io,
    report_interval_ms: f64,
    folder: []const u8,
    learner: *const SuperTrackLearner,
    progress: *SuperTrackProgress,
) void {
    const now_ms: f64 = wgpu.nowMs();
    const is_first_report: bool = progress.reported_at_ms == 0;
    const since_report_ms: f64 = now_ms - progress.reported_at_ms;
    const is_report_due: bool = is_first_report or since_report_ms >= report_interval_ms;
    if (!is_report_due) {
        return;
    }
    progress.reported_at_ms = now_ms;
    var failure_buffer: [48]u8 = undefined;
    // The counts are decisions (`Resident.countDecision`): seconds are them over the decisions a second.
    const decisions_per_second: f32 = 1.0 / learner.fleet.decisionSeconds();
    const recent_seconds: ?f32 = progress.recent.secondsToFailure(decisions_per_second);
    const failure_text: []const u8 = if (recent_seconds) |seconds|
        bufPrint(&failure_buffer, "falls every {d:.2} s", .{seconds}) catch "?"
    else
        "no falls in the recent rounds";
    // With planners, theirs beside it: "  planners 2.31 s".
    var planner_buffer: [48]u8 = undefined;
    const has_planners: bool = progress.planner_recent.count > 0 and progress.planner_recent.watched() > 0;
    const planner_seconds: ?f32 = progress.planner_recent.secondsToFailure(decisions_per_second);
    const planner_text: []const u8 = if (!has_planners)
        ""
    else if (planner_seconds) |seconds|
        bufPrint(&planner_buffer, "  planners {d:.2} s", .{seconds}) catch "?"
    else
        "  planners no falls";
    // With several clips, each judged clip's own time beside it, and the variants' together after them:
    // "  (dance 0.74 s, get-up 1.59 s, ..., variants 0.91 s)".
    var clips_buffer: [192]u8 = undefined;
    var clips_text: []const u8 = "";
    if (progress.clip_labels.len > 1) {
        const judged_count: usize = progress.judged_clip_count;
        const clip_count: usize = progress.clip_labels.len;
        const judged_labels: []const []const u8 = progress.clip_labels[0..judged_count];
        var used: usize = 0;
        for (judged_labels, progress.clip_recent[0..judged_count], 0..) |label, recent, clip| {
            var piece_buffer: [48]u8 = undefined;
            const seconds: ?f32 = recent.secondsToFailure(decisions_per_second);
            const piece: []const u8 = clipTimeText(&piece_buffer, label, seconds);
            const separator: []const u8 = if (clip == 0) "  (" else ", ";
            const written: []const u8 = bufPrint(clips_buffer[used..], "{s}{s}", .{ separator, piece }) catch "";
            used += written.len;
        }
        if (clip_count > judged_count) {
            var piece_buffer: [48]u8 = undefined;
            const variants_recent: []const RecentRounds = progress.clip_recent[judged_count..clip_count];
            const seconds: ?f32 = RecentRounds.combinedSecondsToFailure(variants_recent, decisions_per_second);
            const piece: []const u8 = clipTimeText(&piece_buffer, "variants", seconds);
            const separator: []const u8 = if (judged_count == 0) "  (" else ", ";
            const written: []const u8 = bufPrint(clips_buffer[used..], "{s}{s}", .{ separator, piece }) catch "";
            used += written.len;
        }
        const closing: []const u8 = bufPrint(clips_buffer[used..], ")", .{}) catch "";
        used += closing.len;
        clips_text = clips_buffer[0..used];
    }
    say(io, "{s}  round {d}  {d:.1} min  {d} world / {d} policy updates  {s}{s}{s}", .{
        basename(folder),
        progress.rounds,
        superTrackMinutes(progress),
        learner.world_updates,
        learner.policy_updates,
        failure_text,
        planner_text,
        clips_text,
    });
    // Through the warm-up the rounds collect and update nothing (`Resident.warmingUp`): how far it has come.
    if (learner.warmingUp()) {
        say(io, "{s}  warming up, {d} of {d} decisions collected - no network updated yet", .{
            basename(folder),
            learner.decisionsHeld(),
            learner.options.warmup_decisions,
        });
    }
    // What the networks are learning, from the device's newest numbers: the world model's loss - in its own units,
    // XMimic's, its window's mean step and its last step, then in the clips' - the share of its updates the bound
    // clipped, the policy's tracking term through it, and with the root target on, how far the imagined root drifts
    // from the reference's.
    const stats: latent_kit.DeviceStats = learner.device_stats;
    var root_buffer: [80]u8 = undefined;
    const root_text: []const u8 = if (learner.options.root_target)
        bufPrint(&root_buffer, ", the imagined root {d:.2} m and {d:.2} rad off the reference's", .{
            stats.policy_root_drift,
            stats.policy_root_turn,
        }) catch "?"
    else
        "";
    say(io, "{s}  the world model's loss {d:.4} a step, {d:.4} at its last ({d:.4} in the clips' units, {d:.0}% of " ++
        "its updates clipped), the policy's tracking {d:.4}{s}", .{
        basename(folder),
        stats.world_loss,
        stats.world_loss_last_step,
        stats.world_model_loss,
        100 * stats.world_gradient_clipped_share,
        stats.policy_tracking_loss,
        root_text,
    });
    // Where the last round's time went (`lab.RoundTimeLog`): its wall time, the device's busy share of it and the
    // phase the device spent the most in, and the host's waits for the device.
    const times: lab.RoundTimeLog.Line = progress.last_round_times;
    const has_round_times: bool = times.wall_ms > 0;
    if (!has_round_times) {
        return;
    }
    var busiest: usize = 0;
    for (times.phases, 0..) |phase_times, phase| {
        if (phase_times.gpu_ms > times.phases[busiest].gpu_ms) {
            busiest = phase;
        }
    }
    const busiest_phase: rbt.RoundPhase = @fromBackingInt(@intCast(busiest));
    const busy_percent: f32 = 100 * (1 - times.gpu_idle_share);
    say(io, "{s}  the last round took {d:.0} ms: the device busy {d:.0}% of it ({s} {d:.0} ms), the host waiting " ++
        "{d:.0} ms; {d} dispatches in {d} submissions", .{
        basename(folder),
        times.wall_ms,
        busy_percent,
        @tagName(busiest_phase),
        times.phases[busiest].gpu_ms,
        times.host_wait_ms,
        times.dispatches,
        times.submissions,
    });
}

/// A SLOW ROUND said (`lab.SlowRoundWatch`), as it ends: its working time against the median of the rounds before it,
/// its device's time and its host's wait for the device - which of the two grew says whether the device was slowed or
/// the host stalled - and the time of day (local on Windows), to match with what the computer did then.
fn saySlowRound(
    io: Io,
    times: lab.RoundTimeLog.Line,
    slow: lab.SlowRoundWatch.Slow,
) void {
    var moment_buffer: [native_os.DateAndTime.most_text_bytes]u8 = undefined;
    const moment: []const u8 = native_os.dateAndTimeNow(io).text(&moment_buffer);
    const milliseconds_per_second: f32 = 1000;
    say(io, "geno_trainer: round {d} slow, at {s}: {d:.1} s of work against the latest rounds' median of {d:.1} s - " ++
        "the device busy {d:.1} s, the host waiting {d:.1} s for it", .{
        times.round,
        moment,
        slow.working_ms / milliseconds_per_second,
        slow.median_ms / milliseconds_per_second,
        times.gpu_busy_ms / milliseconds_per_second,
        times.host_wait_ms / milliseconds_per_second,
    });
}

/// THE ROUND's TIME (`lab.RoundTimeLog`), gathered at the round's end, after its training is submitted: the device's
/// time by phase from both pipes' marks - read here, which waits for the device's last work of the round, a wait
/// counted as the host's - then the host's clock ended, and the round's submissions and dispatches since
/// `work_before`, with the time it rested the device for the machine's share, `rested_ms`. A run that times every
/// dispatch has each kernel's time added to its totals (`SuperTrackProgress.kernel_totals`).
fn roundTimes(
    learner: *SuperTrackLearner,
    device_characters: ?*DeviceCharacters,
    progress: *SuperTrackProgress,
    unix_seconds: i64,
    between_rounds_ms: f64,
    rested_ms: f64,
    work_before: PipeWork,
) lab.RoundTimeLog.Line {
    var gpu_microseconds: [rbt.RoundPhase.count]f64 = @splat(0);
    var gpu_segments: [rbt.RoundPhase.count]u32 = @splat(0);
    const read_began_ms: f64 = wgpu.nowMs();
    const learner_totals: KernelTotals = progress.kernel_totals[@backingInt(TimedPipe.learner)];
    const learner_read: z.TimingsRead = learner.kit.pipe.readTimings(
        &gpu_microseconds,
        &gpu_segments,
        learner_totals.microseconds,
        learner_totals.dispatches,
    );
    var simulator_read: z.TimingsRead = .{};
    if (device_characters) |characters| {
        const simulator_totals: KernelTotals = progress.kernel_totals[@backingInt(TimedPipe.simulator)];
        simulator_read = characters.simulator.pipe.readTimings(
            &gpu_microseconds,
            &gpu_segments,
            simulator_totals.microseconds,
            simulator_totals.dispatches,
        );
    }
    // The reads waited for the device: the host's wait, in the phase it is in - none of the round's own.
    const read_ended_ms: f64 = wgpu.nowMs();
    progress.clock.addWait(read_ended_ms - read_began_ms);
    progress.clock.end(read_ended_ms);
    const reads = [_]z.TimingsRead{ learner_read, simulator_read };
    const work_after: PipeWork = .of(learner, device_characters);
    const measured: lab.RoundTimeLog.Measured = .{
        .round = progress.rounds,
        .training_minutes = superTrackMinutes(progress),
        .unix_seconds = unix_seconds,
        .between_rounds_ms = between_rounds_ms,
        .rested_ms = rested_ms,
        .gpu_microseconds = gpu_microseconds,
        .gpu_segments = gpu_segments,
        .gpu_span_microseconds = z.timingsSpanMicroseconds(&reads),
        .clock = progress.clock,
        .submissions = work_after.submissions - work_before.submissions,
        .dispatches = work_after.dispatches - work_before.dispatches,
        .untimed_dispatches = learner_read.untimed_dispatches + simulator_read.untimed_dispatches,
    };
    return lab.RoundTimeLog.lineOf(measured);
}

/// THE ROUND's LINE (`lab.SuperTrackLog.Line`): what one round did, told from the run's totals before and after it
/// (`RoundTotals`, each count the two's difference) - its steps and failures, pushes, skips and returns, its rises by
/// their origin (`RoundRises`), the live get-ups' counts and the slots free at its end (`live_loop`'s, none without
/// one), the planners', the student's and the teachers' counts - with the learner's own numbers as the round left
/// them, the characters' tracking and the student's lane as its last decision left them (`tracking`,
/// `student_lane`), the time of its two halves (`acting_ms`, `training_ms`) and the wall clock at its end
/// (`unix_seconds`).
fn superTrackRoundLine(
    learner: *const SuperTrackLearner,
    progress: *const SuperTrackProgress,
    before: RoundTotals,
    after: RoundTotals,
    live_loop: ?*const LiveGetUpLoop,
    tracking: robotgpu_host.Sim.TrackingSnapshot,
    student_lane: robotgpu_host.Sim.StudentLaneSnapshot,
    unix_seconds: i64,
    acting_ms: f64,
    training_ms: f64,
) lab.SuperTrackLog.Line {
    const steps_watched: u64 = after.steps_watched - before.steps_watched;
    const pushes: u64 = after.pushes - before.pushes;
    const push_speed_sum: f64 = after.push_speed_sum - before.push_speed_sum;
    const skips: u64 = after.skips - before.skips;
    const skip_frames: u64 = after.skip_frames_sum - before.skip_frames_sum;
    const frame_seconds: f32 = learner.fleet.m.opt.timestep;
    const planned_steps: u64 = after.planned_steps - before.planned_steps;
    const returns: u64 = after.returns - before.returns;
    const return_steps: u64 = after.return_steps_sum - before.return_steps_sum;
    const teacher_plans: u64 = after.teacher_plans - before.teacher_plans;
    const teacher_teaching_plans: u64 = after.teacher_teaching_plans - before.teacher_teaching_plans;
    const teacher_advantage_sum: f64 = after.teacher_advantage_sum - before.teacher_advantage_sum;
    // The round's rises by their origin, and the slots free at its end.
    const mocap_rises: RoundRises = .between(before.rises, after.rises, .mocap);
    const flow_rises: RoundRises = .between(before.rises, after.rises, .flow);
    const live_rises: RoundRises = .between(before.rises, after.rises, .live);
    const kept_rises: RoundRises = .between(before.rises, after.rises, .kept);
    const live_slots_free: u32 = if (live_loop) |loop| @intCast(loop.slots.freeCount()) else 0;
    // The round's return lane by group: the ruled half's, and the student's lane's.
    const ruled_round: track.LaneCounts = after.ruled_lane.less(before.ruled_lane);
    const student_round: track.LaneCounts = after.student_lane.less(before.student_lane);
    const round_line: lab.SuperTrackLog.Line = .{
        .round = progress.rounds,
        .active_minutes = superTrackActiveMinutes(progress),
        .training_minutes = superTrackMinutes(progress),
        .unix_seconds = unix_seconds,
        .iteration = learner.training_rounds,
        .steps_watched = steps_watched,
        .failures = after.failures - before.failures,
        .world_updates = learner.world_updates,
        .policy_updates = learner.policy_updates,
        .pushes = pushes,
        .push_mean_speed = @floatCast(push_speed_sum / _f64(@max(pushes, 1))),
        .push_top_speed = learner.fleet.pushTopSpeed(),
        .push_line_speed = learner.fleet.pushLineSpeed(),
        .watched_pushes = after.watched_pushes - before.watched_pushes,
        .watched_came_back = after.watched_came_back - before.watched_came_back,
        .reference_skips = skips,
        .reference_skip_mean_seconds = _f32(skip_frames) * frame_seconds / _f32(@max(skips, 1)),
        .returns = returns,
        .return_mean_seconds = _f32(return_steps) * learner.fleet.m.opt.timestep / _f32(@max(returns, 1)),
        .drifted_starts = after.drifted_starts - before.drifted_starts,
        .fallen_starts = after.fallen_starts - before.fallen_starts,
        .drifted_returns = after.drifted_returns - before.drifted_returns,
        .fallen_returns = after.fallen_returns - before.fallen_returns,
        .ruled_drifted_starts = ruled_round.drifted_starts,
        .ruled_fallen_starts = ruled_round.fallen_starts,
        .ruled_drifted_returns = ruled_round.drifted_returns,
        .ruled_fallen_returns = ruled_round.fallen_returns,
        .mocap_rises = mocap_rises.begun,
        .mocap_rises_replaced = mocap_rises.replaced,
        .mocap_rise_returns = mocap_rises.returned,
        .flow_rises = flow_rises.begun,
        .flow_rises_replaced = flow_rises.replaced,
        .flow_rise_returns = flow_rises.returned,
        .live_rises = live_rises.begun,
        .live_rises_replaced = live_rises.replaced,
        .live_rise_returns = live_rises.returned,
        .kept_rises = kept_rises.begun,
        .kept_rises_replaced = kept_rises.replaced,
        .kept_rise_returns = kept_rises.returned,
        .live_sampled = after.live.sampled - before.live.sampled,
        .live_not_risen = after.live.not_risen - before.live.not_risen,
        .live_refused = after.live.refused - before.live.refused,
        .live_waited = after.live.waited - before.live.waited,
        .live_slots_free = live_slots_free,
        .live_risen = after.live.risen - before.live.risen,
        .live_lost = after.live.lost - before.live.lost,
        .live_stilled = after.live.stilled - before.live.stilled,
        .live_still_decisions = after.live.still_decisions - before.live.still_decisions,
        .flagged_share = flaggedShare(learner),
        .mean_hazard = meanHazard(learner),
        .planning_decisions = after.planning_decisions - before.planning_decisions,
        .planned_step_share = _f32(planned_steps) / _f32(@max(steps_watched, 1)),
        .planner_steps_watched = after.planner_steps_watched - before.planner_steps_watched,
        .planner_failures = after.planner_failures - before.planner_failures,
        .student_lane_steps_watched = after.lane_steps_watched - before.lane_steps_watched,
        .student_lane_failures = after.lane_failures - before.lane_failures,
        .student_lane_drifted_starts = student_round.drifted_starts,
        .student_lane_fallen_starts = student_round.fallen_starts,
        .student_lane_drifted_returns = student_round.drifted_returns,
        .student_lane_fallen_returns = student_round.fallen_returns,
        .student_lane_gap = student_lane.asked_gap_rms,
        .student_lane_action_before = student_lane.lane_action_peak,
        .tracker_action_before = student_lane.others_action_peak,
        .student_lane_command_before = student_lane.lane_command_peak,
        .character_reward = tracking.reward_mean,
        .character_body_error = tracking.body_error_rms,
        .teacher_plans = teacher_plans,
        .teacher_teaching_share = _f32(teacher_teaching_plans) / _f32(@max(teacher_plans, 1)),
        .teacher_mean_advantage = @floatCast(teacher_advantage_sum / _f64(@max(teacher_plans, 1))),
        .teacher2_examples = learner.distillationExamples(),
        .teacher3_examples = learner.fpo_example_count,
        .critic_trust = learner.criticTrust(),
        .label_share = learner.labelShare(),
        .policy_rate_multiplier = learner.policyRateMultiplier(),
        .label_updates = after.label_updates - before.label_updates,
        .candidate_world_updates = after.candidate_world_updates - before.candidate_world_updates,
        .lookaheads = after.lookaheads - before.lookaheads,
        .labels_kept = after.labels_kept - before.labels_kept,
        .labels_dropped_after_losses = after.labels_dropped_after_losses - before.labels_dropped_after_losses,
        .skip_world_updates = after.skip_world_updates - before.skip_world_updates,
        .gate_passes = learner.gate_passes_in_a_row,
        .nonfinite_actions = after.nonfinite_actions - before.nonfinite_actions,
        .mirrors_refused = after.mirrors_refused - before.mirrors_refused,
        .windows_refused = after.windows_refused - before.windows_refused,
        .acting_ms = @floatCast(acting_ms),
        .training_ms = @floatCast(training_ms),
        .judging_ms = progress.pending_judging_ms,
        .student_gap_first_second = progress.newest_student_gaps.firstSecondRms(),
        .student_gap_after = progress.newest_student_gaps.afterRms(),
        .student_one_step_gap_first_second = progress.newest_student_one_step_gaps.firstSecondRms(),
        .student_one_step_gap_after = progress.newest_student_one_step_gaps.afterRms(),
        .device = learner.device_stats,
    };
    return round_line;
}

/// THE ROUND's TIMES KEPT (`roundTimes`, read once the device has done the round's last work): the line added to the
/// run's time log (`SuperTrackProgress.times`) and kept as the newest, and the planners' time and the working time
/// added up for the next progress line. Said: a training round (`is_training_round`) far slower than those before it,
/// with its time of day (`lab.SlowRoundWatch`); and, the first time, dispatches no timing mark covered, which leave
/// the round's phases short of their time. The time the round rested the device for the machine's share is counted
/// from `round_start`.
fn keepRoundTimes(
    gpa: Allocator,
    io: Io,
    learner: *SuperTrackLearner,
    device_characters: ?*DeviceCharacters,
    progress: *SuperTrackProgress,
    round_start: ClockReading,
    unix_seconds: i64,
    between_rounds_ms: f64,
    work_before: PipeWork,
    is_training_round: bool,
) !void {
    const round_rested_ms: f64 = ClockReading.now(progress.machine_share).slept_ms - round_start.slept_ms;
    const round_times: lab.RoundTimeLog.Line = roundTimes(
        learner,
        device_characters,
        progress,
        unix_seconds,
        between_rounds_ms,
        round_rested_ms,
        work_before,
    );
    try lab.RoundTimeLog.appendLine(gpa, &progress.times, round_times);
    progress.last_round_times = round_times;
    const replans_times: lab.RoundTimeLog.PhaseTimes = round_times.phases[@backingInt(rbt.RoundPhase.replans)];
    progress.replans_ms_since_line += replans_times.host_ms;
    progress.working_ms_since_line += round_times.wall_ms - round_times.rested_ms;
    if (is_training_round) {
        const working_ms: f64 = round_times.wall_ms - round_rested_ms;
        if (progress.slow_rounds.observe(@floatCast(working_ms))) |slow| {
            saySlowRound(io, round_times, slow);
        }
    }
    if (round_times.untimed_dispatches > 0 and !progress.has_said_untimed) {
        progress.has_said_untimed = true;
        say(io, "geno_trainer: round {d}: {d} dispatches untimed - the timing marks ran out, and time.csv's " ++
            "phases leave them out", .{ round_times.round, round_times.untimed_dispatches });
    }
}

/// THE RECENT ROUNDS (`SuperTrackProgress.recent`, `planner_recent`, `clip_recent`): the round's steps watched and
/// failures (`round_line`) added to the run's recent window, the planners' to theirs, and each clip's to its own - a
/// clip's told from the learner's totals by clip (`exposure_by_clip`, `failures_by_clip`) since the round before.
fn addRecentRounds(
    learner: *const SuperTrackLearner,
    progress: *SuperTrackProgress,
    round_line: lab.SuperTrackLog.Line,
) void {
    progress.recent.add(round_line.steps_watched, round_line.failures);
    progress.planner_recent.add(round_line.planner_steps_watched, round_line.planner_failures);
    for (0..learner.exposure_by_clip.len) |clip| {
        const clip_steps: u64 = learner.exposure_by_clip[clip] - progress.clip_exposure_seen[clip];
        const clip_failures: u64 = learner.failures_by_clip[clip] - progress.clip_failures_seen[clip];
        progress.clip_recent[clip].add(clip_steps, clip_failures);
        progress.clip_exposure_seen[clip] = learner.exposure_by_clip[clip];
        progress.clip_failures_seen[clip] = learner.failures_by_clip[clip];
    }
}

/// THE JUDGEMENTS, OFF THE CLOCK (`JudgementJob`), after a round at `iteration`: one ended since the round before is
/// recorded (`finishSuperTrackJudgement`); one due at this iteration (`lab.JudgeSchedule`) is asked for once, and begun
/// as soon as none is under way - at once, or after the one under way - judging the policy of the round it begins at
/// (`startSuperTrackJudgement`).
fn advanceSuperTrackJudgements(
    gpa: Allocator,
    io: Io,
    folder: []const u8,
    learner: *SuperTrackLearner,
    settings: lab.SuperTrackLearner,
    progress: *SuperTrackProgress,
    controls: lab.GenoControls,
    live_loop: ?*LiveGetUpLoop,
    iteration: u64,
) !void {
    const judgement_has_ended: bool = if (progress.judgement_in_flight) |job| job.is_done.load(.acquire) else false;
    if (judgement_has_ended) {
        try finishSuperTrackJudgement(gpa, io, progress, live_loop, learner);
    }
    const is_judgement_due: bool = controls.judge.judgesAt(iteration) and
        progress.judged_at_iteration != iteration and progress.judgement_asked_at_iteration != iteration;
    if (is_judgement_due) {
        progress.judgement_asked_at_iteration = iteration;
        progress.judgement_wanted = true;
    }
    const may_begin_judgement: bool = progress.judgement_wanted and progress.judgement_in_flight == null;
    if (may_begin_judgement) {
        progress.judgement_wanted = false;
        try startSuperTrackJudgement(gpa, io, folder, learner, settings, progress, controls, live_loop);
    }
}

/// THE WAYS THE PLANNERS LIVED (`robotgpu_host.PlannerWays`), since the run's start, said beside a progress line, a
/// line each: the ways the planners coming back took, the two halves of the returns, the ways the rule gave the
/// returns without a planner, the rises by kind of start, and where the planners' ways came from.
fn sayPlannerWays(
    io: Io,
    folder: []const u8,
    learner: *const SuperTrackLearner,
    ways: *const robotgpu_host.PlannerWays,
) void {
    const taken: robotgpu_host.PlannerWays.Taken = ways.taken;
    say(io, "{s}  the ways the planners lived: rise {d}, walk {d}, run {d}, home {d}, kept {d}", .{
        basename(folder),
        taken.rise,
        taken.walk,
        taken.run,
        taken.home,
        taken.kept,
    });
    // THE TWO HALVES OF THE RETURNS (`robot.ReturnGroup`), since the run's start: the planned and the
    // ruled, each kind's returns of its starts; and the ways the rule gave those without a planner. The halves are
    // the tracker's alone: a student's lane's characters are in neither, and say their own line.
    const fleet_now: *const track.Fleet = learner.fleet;
    const planned: track.LaneCounts = fleet_now.plannedLane();
    const ruled: track.LaneCounts = fleet_now.ruled_lane;
    const halves_line: []const u8 = "{s}  the returns by half - planned: fallen {d} of {d}, drifted" ++
        " {d} of {d}; ruled: fallen {d} of {d}, drifted {d} of {d}";
    say(io, halves_line, .{
        basename(folder),
        planned.fallen_returns,
        planned.fallen_starts,
        planned.drifted_returns,
        planned.drifted_starts,
        ruled.fallen_returns,
        ruled.fallen_starts,
        ruled.drifted_returns,
        ruled.drifted_starts,
    });
    if (fleet_now.student_characters > 0) {
        const student: track.LaneCounts = fleet_now.student_lane;
        const student_line: []const u8 = "{s}  the student's lane's returns, in neither half: fallen {d} of {d}," ++
            " drifted {d} of {d}";
        say(io, student_line, .{
            basename(folder),
            student.fallen_returns,
            student.fallen_starts,
            student.drifted_returns,
            student.drifted_starts,
        });
    }
    const rule_taken: robotgpu_host.PlannerWays.Taken = ways.ruled_taken;
    const rule_line: []const u8 = "{s}  the rule's ways to the returns without a planner: rise {d}," ++
        " walk {d}, run {d}, home {d}";
    say(io, rule_line, .{
        basename(folder),
        rule_taken.rise,
        rule_taken.walk,
        rule_taken.run,
        rule_taken.home,
    });
    // THE RISES BY KIND OF START, the planners' and the rule's alone, and of each those by one of the
    // flow's get-ups (`PlannerWays.Taken.rises_by_start`): with the rule rising by both, how often a
    // lie of each kind - the actor's, the physics' - is nearer a get-up the flow made than the
    // motion's own.
    const StartRises = robotgpu_host.PlannerWays.Taken.StartRises;
    const planned_fallen: StartRises = taken.risesOf(.fallen);
    const planned_drifted: StartRises = taken.risesOf(.drifted);
    const planned_ordinary: StartRises = taken.risesOf(.ordinary);
    const ruled_fallen: StartRises = rule_taken.risesOf(.fallen);
    const ruled_drifted: StartRises = rule_taken.risesOf(.drifted);
    const ruled_ordinary: StartRises = rule_taken.risesOf(.ordinary);
    const rises_line: []const u8 = "{s}  the rises by kind of start, the flow's get-ups' of all -" ++
        " the planners': fallen {d} of {d}, drifted {d} of {d}, ordinary {d} of {d}; the rule's" ++
        " alone: fallen {d} of {d}, drifted {d} of {d}, ordinary {d} of {d}";
    say(io, rises_line, .{
        basename(folder),
        planned_fallen.by_flow,
        planned_fallen.all,
        planned_drifted.by_flow,
        planned_drifted.all,
        planned_ordinary.by_flow,
        planned_ordinary.all,
        ruled_fallen.by_flow,
        ruled_fallen.all,
        ruled_drifted.by_flow,
        ruled_drifted.all,
        ruled_ordinary.by_flow,
        ruled_ordinary.all,
    });
    const origins_line: []const u8 = "{s}  ... from the rule {d}, kept {d}, varied {d}, drawn {d}," ++
        " as they were {d}; switched {d} of {d} committed";
    say(io, origins_line, .{
        basename(folder),
        taken.from(.ruled),
        taken.from(.kept),
        taken.from(.varied),
        taken.from(.drawn),
        taken.from(.as_is),
        taken.switches,
        taken.committed_replans,
    });
}

/// THE SIMULATOR's GRADIENT's LINES, beside a progress line, where it teaches (`resident.SimulatorTeacher`). The
/// first: what the last round's window found - the characters' tracking a decision, of SuperMimic's 5, and their soft
/// termination; the episodes that ended in it; the gradients' median norm a decision and the share of the choices the
/// per-sample clip brought back; PODS's rate; and the rounds a character's walk back failed in. The second: what it
/// says of the policy and of its labels (`resident.SimulatorTeacher.Measures`) - the root mean square of the policy's
/// own actions, its joints' offsets and its limbs' stiffnesses; and the labels' distance at the round's start beside
/// the device's loss at the round's last step, which says how far the regression's steps took the policy to its
/// targets. And with a critic (`resident.SimulatorCritic`), a third: the mean value it gave the window's ends beside
/// the window's constant and its ceiling, its fit's loss at the round's first step and its last, in shortfall units,
/// the rows left out of the fit, the ends whose numbers were not finite and the rounds it failed in. Nothing without
/// one.
fn saySimulatorGradientLine(io: Io, learner: *const SuperTrackLearner) void {
    const teacher: *const resident.SimulatorTeacher = learner.simulator_teacher orelse return;
    const found: track_gradient.Statistics = teacher.statistics;
    const choices: f32 = _f32(teacher.window.rowCount());
    say(io, "geno_trainer: the simulator's gradient - tracking {d:.3} a decision, soft termination {d:.4}, {d} " ++
        "episodes ended in the window; gradients' median norm {d:.3} (largest decision's {d:.3}), {d:.1}% of the " ++
        "choices clipped, {d} not finite; the targets' rate {e:.2}; {d} rounds with a walk back failed", .{
        found.mean_tracking,
        found.mean_termination,
        found.episodes_ended,
        found.median_norm,
        found.largest_median_norm,
        100.0 * _f32(found.clipped) / choices,
        found.nonfinite,
        found.target_rate,
        teacher.failed_backwards,
    });
    const measures: resident.SimulatorTeacher.Measures = teacher.measures;
    say(io, "geno_trainer: the simulator's gradient - the policy's own actions: offsets {d:.4}, stiffnesses {d:.4} " ++
        "(root mean square, raw); the labels {e:.3} from the policy at the round's start, {e:.3} at its last step", .{
        measures.offsets_rms,
        measures.stiffnesses_rms,
        measures.labels_distance,
        learner.device_stats.policy_label_loss,
    });
    const window_critic: *const resident.SimulatorCritic = teacher.critic orelse return;
    const fitted: robot_critic.FitReport = window_critic.fit;
    say(io, "geno_trainer: the simulator's gradient's critic - the window's ends valued {d:.2} on average (the " ++
        "window's constant {d:.2}, the ceiling {d:.1}); its fit's loss {e:.3} at the round's first step, {e:.3} at " ++
        "its last, {d} rows left out; {d} ends not finite, {d} rounds failed", .{
        window_critic.mean_end_value,
        found.alive_value,
        window_critic.critic.ceiling,
        fitted.first_loss,
        fitted.last_loss,
        fitted.rows_left_out,
        window_critic.nonfinite_ends,
        window_critic.failed_rounds,
    });
}

/// THE PLANNERS' LINES, beside a progress line: with planners, their share of the rounds' time since the line before,
/// beside the budget's share of the decisions the recipe was held to - the times added up since then starting again -
/// and, with ways, what the planners coming back have lived since the run's start (`sayPlannerWays`).
fn sayPlannersSinceLine(
    io: Io,
    folder: []const u8,
    learner: *const SuperTrackLearner,
    settings: lab.SuperTrackLearner,
    device_characters: ?*const DeviceCharacters,
    progress: *SuperTrackProgress,
) void {
    const plans: bool = settings.teacher.planners > 0 and progress.working_ms_since_line > 0;
    if (plans) {
        const time_share: f64 = progress.replans_ms_since_line / progress.working_ms_since_line;
        say(io, "{s}  the planners took {d:.0}% of the rounds' time since the last line", .{
            basename(folder),
            100 * time_share,
        });
    }
    progress.replans_ms_since_line = 0;
    progress.working_ms_since_line = 0;
    const characters: *const DeviceCharacters = device_characters orelse return;
    if (characters.ways) |*ways| {
        sayPlannerWays(io, folder, learner, ways);
    }
}

// ---- SuperTrack's rounds ----

/// Trains a SuperTrack run round after round until it must end (`superTrackEndState`); the state it ended in. A round,
/// step by step: a judgement's waiting probe served (`serveJudgementAsk`); the characters act - on the device where
/// they live there, each round's live get-ups given first with `live_loop` (`LiveGetUpLoop.serveRound`) - and the
/// learner trains; the round's line logged (`superTrackRoundLine`), the tripwires judged once (`judgeTripwires`), its
/// times kept (`keepRoundTimes`) and its counts added to the recent rounds (`addRecentRounds`); everything saved at
/// the first round and every `save_minutes`, the policy file's play checked once a start, a checkpoint kept where one
/// is due, the judgements advanced (`advanceSuperTrackJudgements`), and a progress line said when one is due, the
/// planners' beside it (`sayPlannersSinceLine`). Memory: each round's paths and files in `arena_state`, reset every
/// round; the logs grow in `progress` with `gpa`.
fn trainSuperTrack(
    gpa: Allocator,
    io: Io,
    report_interval_ms: f64,
    arena_state: *ArenaAllocator,
    folder: []const u8,
    run: lab.GenoRun,
    settings: lab.SuperTrackLearner,
    learner: *SuperTrackLearner,
    device_characters: ?*DeviceCharacters,
    live_loop: ?*LiveGetUpLoop,
    progress: *SuperTrackProgress,
) !RunState {
    const save_minutes: f32 = run.controls.save_minutes;
    // A run leaving early - an error, a refusal - leaves no judgement running behind it.
    defer abandonSuperTrackJudgement(gpa, progress);
    while (true) {
        _ = arena_state.reset(.retain_capacity);
        const arena: Allocator = arena_state.allocator();
        if (try superTrackEndState(arena, io, folder, run.controls, learner, progress)) |end_state| {
            // The judgement under way ends first: its iteration may be the end's.
            try finishSuperTrackJudgement(gpa, io, progress, live_loop, learner);
            // A run that ends at one of its limits is judged at its end, its policy then being the one its results are
            // read from - unless judging is off, or no round has trained since the newest judgement (one due with the
            // last round, or a finished run started again). Rounds, not minutes: the clock runs on through a
            // judgement, so a judgement's minute is always behind the end's.
            const ends_at_a_limit: bool = end_state == .finished;
            const judges: bool = run.controls.judge.judgesEver();
            const is_judged_at_this_iteration: bool = progress.judged_at_iteration == learner.training_rounds;
            if (ends_at_a_limit and judges and !is_judged_at_this_iteration) {
                try judgeSuperTrackNow(gpa, io, folder, learner, settings, progress, run.controls, live_loop);
            }
            return end_state;
        }
        // The round, its two halves timed apart; its counts the totals' differences.
        // The pushes' top follows the run's training hours, where the brake allows - from the training's take-off,
        // for pushes that wait for it, read from the recent rounds' failures (`robot.PushTop`).
        tellSuperTrackTraining(io, learner, progress);
        const before: RoundTotals = .of(learner, device_characters, live_loop);
        const work_before: PipeWork = .of(learner, device_characters);
        const round_start: ClockReading = .now(progress.machine_share);
        const round_started_ms: f64 = round_start.wall_ms;
        // The round's time: the host's clock from here, and how long the host was between rounds - saving, judging.
        const has_round_before: bool = progress.round_ended_ms > 0;
        const between_rounds_ms: f64 = if (has_round_before) round_started_ms - progress.round_ended_ms else 0;
        progress.clock.begin(round_started_ms);
        // A judgement's live probe waiting on the learner's pipe is served first (`LiveRiseDesk`).
        try serveJudgementAsk(gpa, progress, live_loop, learner);
        // The round's acting: on the device where the run's characters live there - its live get-ups given first,
        // where the run gives them, and their bodies' poses recorded through it - else on the CPU fleet.
        if (device_characters) |characters| {
            var recording: ?*robotgpu_host.PoseRecording = null;
            if (live_loop) |loop| {
                try loop.serveRound(gpa, io, characters, learner, progress.rounds);
                recording = &loop.recording;
            }
            try characters.act(gpa, learner, learner.options.collect, 1.0, recording);
        } else {
            learner.act(learner.options.collect, 1.0);
        }
        const training_rounds_before: u64 = learner.training_rounds;
        const acting_end: ClockReading = .now(progress.machine_share);
        learner.train();
        const training_end: ClockReading = .now(progress.machine_share);
        const is_training_round: bool = learner.training_rounds > training_rounds_before;
        const round_unix_seconds: i64 = native_os.wallClockSeconds(io);
        const after: RoundTotals = .of(learner, device_characters, live_loop);
        progress.rounds += 1;
        // The characters' tracking as the round's last decision left it - on the device, where they live there.
        const no_snapshot: robotgpu_host.Sim.TrackingSnapshot = .{ .reward_mean = 0, .body_error_rms = 0 };
        const tracking: robotgpu_host.Sim.TrackingSnapshot = if (device_characters) |characters|
            try characters.readTracking(gpa, learner)
        else
            no_snapshot;
        // The student's lane as that decision left it: its gap to its teacher, and what the teacher read there.
        const no_lane: robotgpu_host.Sim.StudentLaneSnapshot = .{};
        const student_lane: robotgpu_host.Sim.StudentLaneSnapshot = if (device_characters) |characters|
            try characters.readStudentLane(gpa, learner)
        else
            no_lane;
        // The bound the policy's reading of a lane's action before is held in, for the next round's decisions: the
        // size of the trackers' own actions as this round's last decision showed it. A run's first round holds at
        // zero - the policy asked in the lane as at an episode's first decision.
        if (device_characters) |characters| {
            characters.simulator.setLaneActionHold(student_lane.others_action_peak);
        }
        const acting_ms: f64 = acting_end.workingMsSince(round_start);
        const training_ms: f64 = training_end.workingMsSince(acting_end);
        const round_line: lab.SuperTrackLog.Line = superTrackRoundLine(
            learner,
            progress,
            before,
            after,
            live_loop,
            tracking,
            student_lane,
            round_unix_seconds,
            acting_ms,
            training_ms,
        );
        progress.pending_judging_ms = 0;
        try lab.SuperTrackLog.appendLine(gpa, &progress.log, round_line);
        // THE TRIPWIRES, once, after the first rounds (`lab.Tripwire`): a run that learns nothing ends here.
        if (try judgeTripwires(gpa, io, settings, learner, device_characters, progress)) |fired| {
            progress.tripwire_fired = fired;
            return .failed_tripwire;
        }
        try keepRoundTimes(
            gpa,
            io,
            learner,
            device_characters,
            progress,
            round_start,
            round_unix_seconds,
            between_rounds_ms,
            work_before,
            is_training_round,
        );
        progress.round_ended_ms = wgpu.nowMs();
        addRecentRounds(learner, progress, round_line);
        const minutes_since_save: f32 = superTrackMinutes(progress) - progress.saved_at_minutes;
        const is_save_due: bool = !progress.has_saved_this_start or minutes_since_save >= save_minutes;
        if (is_save_due) {
            saveSuperTrack(arena, io, folder, learner, settings, progress, .training) catch |err| switch (err) {
                error.StateNotFinite => return .failed_nonfinite,
                else => return err,
            };
        }
        // The policy file's play check, once a start, after its first save.
        if (progress.has_saved_this_start and !progress.has_checked_policy_this_start) {
            if (!try superTrackPolicyPlaysAsTrained(arena, io, folder, learner)) {
                say(io, "the policy file does not play as the learner acts - the run fails", .{});
                return error.PolicyDoesNotPlayAsTrained;
            }
            progress.has_checked_policy_this_start = true;
        }
        // The checkpoints and the judgements by iteration, each once at its iteration (`lab.JudgeSchedule`).
        const iteration: u64 = learner.training_rounds;
        const checkpoint_every: u64 = run.controls.checkpoint_every_iterations;
        const is_checkpoint_due: bool =
            lab.keepsPolicyAt(checkpoint_every, iteration) and progress.checkpointed_at_iteration != iteration;
        if (is_checkpoint_due) {
            const checkpoint_start: ClockReading = .now(progress.machine_share);
            saveSuperTrackCheckpoint(arena, io, folder, learner, settings, progress) catch |err| switch (err) {
                error.StateNotFinite => return .failed_nonfinite,
                else => return err,
            };
            progress.paused_ms += ClockReading.now(progress.machine_share).workingMsSince(checkpoint_start);
        }
        try advanceSuperTrackJudgements(
            gpa,
            io,
            folder,
            learner,
            settings,
            progress,
            run.controls,
            live_loop,
            iteration,
        );
        const reported_at_ms: f64 = progress.reported_at_ms;
        reportSuperTrack(io, report_interval_ms, folder, learner, progress);
        const has_reported: bool = progress.reported_at_ms != reported_at_ms;
        if (has_reported) {
            sayPlannersSinceLine(io, folder, learner, settings, device_characters, progress);
            saySimulatorGradientLine(io, learner);
        }
    }
}

// ---- A SuperTrack run ----
//
// Everything a SuperTrack run is made of before its first round: the fleet's options, the learner's layout measured
// against its device, the characters put on the device, what the console says at the start - then the rounds
// (`runSuperTrack`).

/// Whether `err` is a learner's refusal of a buffer too small for it (`kit_mlp.KitLayout.checkFitsKit`).
fn isBufferRefusal(err: anyerror) bool {
    return err == error.KitActivationsTooSmall or err == error.KitGradientsTooSmall or
        err == error.KitParametersTooSmall or err == error.KitRingTooSmall;
}

/// A buffer refused, said with this build's size of it and how to measure what the run needs (`--layout`).
fn sayBufferRefusal(io: Io, err: anyerror) void {
    const capacity: u32 = if (err == error.KitActivationsTooSmall)
        zn_mlp.acts_len
    else if (err == error.KitGradientsTooSmall)
        zn_mlp.dacts_len
    else if (err == error.KitRingTooSmall)
        zn_mlp.ring_len
    else
        zn_mlp.config.max;
    say(io, "geno_trainer: {s}: the run's learner needs more of that buffer than this build's {d} floats - " ++
        "`geno_trainer --run=<folder> --layout` measures what it needs", .{ @errorName(err), capacity });
}

/// A SuperTrack run's training fleet (`track.Fleet.Options`): its characters, their replay and their task, the pushes,
/// the returns and the curriculum, the speeds its references play at (the variants' `speed_range`), and how its physics
/// runs - one definition for the run (`runSuperTrack`) and its layout alone (`measureSuperTrackLayout`). With several
/// clips each character keeps its own (`track.ClipAssignment.by_character`), so a harder clip gets its share of the
/// time. The physics' tasks are as many as the run asks, within `machine_share` of the machine's cores
/// (`physicsThreads`).
fn superTrackFleetOptions(
    settings: lab.SuperTrackLearner,
    variants: lab.ClipVariants,
    body: *const GenoBody,
    clip_count: usize,
    machine_share: f32,
) track.Fleet.Options {
    const has_several_clips: bool = clip_count > 1;
    const clip_assignment: track.ClipAssignment = if (has_several_clips) .by_character else .random;
    const options: track.Fleet.Options = .{
        .envs = settings.characters,
        .capacity = settings.replay_steps,
        .action_scale = settings.action_scale,
        .task = lab.superTrackTrainingTask(),
        // Geno's task exempts its feet from unexpected contact by name; the fleet resolves them through these.
        .body_names = body.imported.names,
        .pushes = settings.pushes,
        .skips = settings.skips,
        .blends = settings.blends,
        .drift_starts = settings.drift_starts,
        .fallen_starts = settings.fallen_starts,
        .aftermath_steps = settings.aftermath_steps,
        .aftermath_share = settings.aftermath_share,
        .return_steps = settings.return_steps,
        .clip_assignment = clip_assignment,
        .curriculum = settings.curriculum,
        .limb_stiffness = settings.limb_stiffness,
        .physics_threads = physicsThreads(settings.physics_threads, machine_share),
        .decide_every = settings.decide_every,
        .max_steps = settings.max_steps,
        .reference_speed_range = variants.speed_range,
        .metres_from = settings.metres_from,
    };
    return options;
}

/// A STAND-IN FOR A KINEMATIC FLOW's ROLLOUT before the flow has made it: `like`'s frames over and over, `frame_count`
/// of them, with their inverse kinematics' residuals - what a run's tables are measured with
/// (`measureSuperTrackLayout`) and never trained on. Memory: with `gpa`, the clip's own (`dance.Clip.deinit`).
fn placeholderRollout(
    gpa: Allocator,
    like: *const dance.Clip,
    frame_count: usize,
) !dance.Clip {
    const nq: usize = like.nq;
    const targets: []f32 = try gpa.alloc(f32, frame_count * nq);
    errdefer gpa.free(targets);
    const residual: []f32 = try gpa.alloc(f32, frame_count);
    errdefer gpa.free(residual);
    const residual_body: []u32 = try gpa.alloc(u32, frame_count);
    for (0..frame_count) |frame| {
        const source: usize = frame % like.frame_count;
        @memcpy(targets[frame * nq ..][0..nq], like.targets[source * nq ..][0..nq]);
        residual[frame] = like.residual[source];
        residual_body[frame] = like.residual_body[source];
    }
    const clip: dance.Clip = .{
        .gpa = gpa,
        .frame_count = frame_count,
        .frame_time = like.frame_time,
        .nq = nq,
        .targets = targets,
        .residual = residual,
        .residual_body = residual_body,
    };
    return clip;
}

/// THE RUN's BUFFERS, MEASURED (`--layout`): the learner the run describes, built on the CPU twin of the kernels - no
/// device - with what a run on the device adds to it (`DeviceCharacters`: the characters' acting rows, the teacher's
/// candidates' recording and their rows), and how much of each kernel buffer it all needs, against this build's sizes
/// (`zn_mlp_sizes_trainer.zig`). The device's strides are its simulator's layout for the run's worlds
/// (`robotgpu.layoutFor`), with no arena's bound. A run tracking a kinematic flow's rollouts is measured with
/// stand-ins as many and as long as its rollouts (`placeholderRollout`). Nothing is trained and the folder is not
/// written: a recipe's fit is known before a night starts, on any machine. `finished` when every buffer holds what it
/// needs; `refused` when one does not - the learner refuses it by the buffer's name.
fn measureSuperTrackLayout(
    gpa: Allocator,
    io: Io,
    run: lab.GenoRun,
    settings: lab.SuperTrackLearner,
) !Exit {
    var body: GenoBody = undefined;
    try body.init(gpa, .{});
    defer body.deinit();
    const model: *rbt.Model = &body.imported.model;
    // A run tracking a kinematic flow's rollouts holds them after the motion's clips, and they do not exist before the
    // night: placeholders as many and as long as the recipe makes them stand in for them, so that every table is
    // measured with the night's frames.
    const reference: lab.ReferenceMotion = run.task.reference;
    const tracks_rollouts: bool = reference.source == .kinematic_flow and reference.flow.then == .track_rollouts;
    const placeholder_count: usize = if (tracks_rollouts) reference.flow.rollouts else 0;
    var placeholders: FlowClips = try .init(gpa, placeholder_count);
    var placeholders_made: usize = 0;
    defer placeholders.deinitMade(gpa, placeholders_made);
    const rollout_frames: usize = @round(reference.flow.rollout_seconds / body.clip.frame_time);
    for (placeholders.clips, placeholders.labels, 0..) |*clip, *label, index| {
        clip.* = try placeholderRollout(gpa, &body.clip, rollout_frames);
        label.* = FlowClips.labelOf(gpa, index) catch |err| {
            clip.deinit();
            return err;
        };
        placeholders_made += 1;
    }
    const flow_clips: ?*const FlowClips = if (tracks_rollouts) &placeholders else null;
    // The get-ups baked as ways, as many as the falls the flow rolls out at most, each as long as a rollout.
    const bakes_getups: bool = reference.source == .kinematic_flow and reference.flow.getup_ways;
    const getup_placeholder_count: usize = if (bakes_getups) reference.flow.rollouts else 0;
    var getup_placeholders: FlowClips = try .init(gpa, getup_placeholder_count);
    var getup_placeholders_made: usize = 0;
    defer getup_placeholders.deinitMade(gpa, getup_placeholders_made);
    for (getup_placeholders.clips, getup_placeholders.labels, 0..) |*clip, *label, index| {
        clip.* = try placeholderRollout(gpa, &body.clip, rollout_frames);
        label.* = allocPrint(gpa, "flow get-up {d:0>2}", .{index}) catch |err| {
            clip.deinit();
            return err;
        };
        getup_placeholders_made += 1;
    }
    const getups: ?*const FlowClips = if (bakes_getups) &getup_placeholders else null;
    // The get-up database tracked: its takes copied as the run copies them - they exist before the night.
    const database: lab.GetUpDatabase = run.task.getup_database;
    var database_clips: ?FlowClips = null;
    defer if (database_clips) |*made| {
        made.deinit(gpa);
    };
    if (database.tracked) {
        database_clips = try makeDatabaseClips(gpa, io, &body, database, run.task.variants.mirrored);
    }
    const database_made: ?*const FlowClips = if (database_clips) |*made| made else null;
    // The kept rises made ways, as the run reads them - they exist before the night.
    var kept_rise_clips: ?FlowClips = null;
    defer if (kept_rise_clips) |*made| {
        made.deinit(gpa);
    };
    if (run.task.kept_rises.isOn()) {
        kept_rise_clips = try makeKeptRiseClips(gpa, io, &body, run.task.kept_rises, run.task.variants.mirrored);
    }
    const kept_rises_made: ?*const FlowClips = if (kept_rise_clips) |*made| made else null;
    // The live get-ups' slots, as many and as long as the recipe makes them, at the takes' frame time - read from the
    // minute's first take, whose skeleton and clock every take the flow reads has (`FlowPoseShape`).
    const live: lab.LiveGetUps = reference.flow.live_getups;
    const keeps_the_flow: bool = reference.source == .kinematic_flow and live.batch > 0;
    const pose_shape: ?FlowPoseShape = if (keeps_the_flow) try .ofMinute(gpa) else null;
    var live_slots: ?LiveSlots = null;
    defer if (live_slots) |*slots| {
        slots.deinit(gpa);
    };
    if (pose_shape) |shape| {
        const slot_frames: usize = liveGetUpFrames(live, shape.frame_seconds);
        live_slots = try LiveSlots.init(gpa, model, live.slots, slot_frames, shape.frame_seconds);
    }
    const slots_made: ?*const LiveSlots = if (live_slots) |*slots| slots else null;
    const motion: lab.GenoMotion = run.task.motion;
    const run_variants: lab.ClipVariants = run.task.variants;
    var run_clips: RunClips =
        try .init(gpa, &body, motion, run_variants, flow_clips, database_made, kept_rises_made, getups, slots_made);
    defer run_clips.deinit(gpa);
    const clips: []const *const dance.Clip = run_clips.clips;
    say(io, "geno_trainer: --layout: {d} clips, {d} frames in all", .{ clips.len, run_clips.frameCount() });
    const whole_machine: f32 = 1;
    const variants: lab.ClipVariants = run.task.variants;
    const fleet_options: track.Fleet.Options =
        superTrackFleetOptions(settings, variants, &body, clips.len, whole_machine);
    const fleet: *track.Fleet = try .init(gpa, model, clips, fleet_options);
    defer fleet.deinit();
    const normalizer: latent.Normalizer = try latent.measureClipNormalizer(gpa, model, clips);
    defer gpa.free(normalizer.mean);
    defer gpa.free(normalizer.spread);
    // A pipe that runs nothing: the trainer keeps no CPU twin of the kernels, and the measure needs none - the learner
    // is built as a run builds it, and its buffers' numbers kept.
    var pipe: z.Compute(zn_mlp) = .initMeasure();
    const options: resident.Options = settings.options();
    const learner: *SuperTrackLearner = SuperTrackLearner.init(gpa, &pipe, fleet, normalizer, options) catch |err| {
        if (!isBufferRefusal(err)) {
            return err;
        }
        sayBufferRefusal(io, err);
        return .refused;
    };
    defer learner.deinit();
    const teacher: lab.Teacher = settings.teacher;
    if (settings.physics == .device) {
        // The candidates first, a block a planner, then the characters - as `DeviceCharacters` lays them out.
        const character_count: u32 = @intCast(fleet.options.envs);
        const candidate_count: u32 = teacher.planners * teacher.planning.candidates_per_planner;
        // The clips' tables as the run's simulator is made with them (`DeviceCharacters`), for its model arenas.
        const tables: robotgpu_host.RunTables = try .init(gpa, fleet);
        defer tables.deinit(gpa);
        const world_counts: robotgpu.Counts = robotgpu.countsOf(model, candidate_count + character_count);
        const clip_counts: robotgpu.Counts = robotgpu.countsWithClips(world_counts, tables.clips);
        // The planners' plan shape, as the run's simulator is made with it: its knots size every world's plan, its
        // horizon every candidate's recorded lookahead.
        const run_shape: robotgpu.SimShape = .{ .plan = teacher.planning.shape };
        const counts: robotgpu.Counts = robotgpu.countsWithShape(clip_counts, run_shape);
        const unbounded: u32 = maxInt(u32);
        const no_bounds: robotgpu.Capacities = .{
            .world_f = unbounded,
            .world_u = unbounded,
            .efc_f = unbounded,
            .model_u = unbounded,
            .model_f = unbounded,
            .io = unbounded,
        };
        const layout: robotgpu.Layout = try robotgpu.layoutFor(counts, no_bounds);
        // The simulator's arenas, each against this build's (`robotgpu_sizes`): what the device's buffers must hold -
        // a run past one is refused, as the simulator would refuse it at its start.
        const capacities: robotgpu.Capacities = .{};
        var arenas_fit: bool = true;
        inline for (@typeInfo(robotgpu.Capacities).@"struct".field_names) |arena_name| {
            const arena: robotgpu.Arena = @field(robotgpu.Arena, arena_name);
            const needed: u32 = robotgpu.arenaEnd(layout, counts, arena);
            const capacity: u32 = @field(capacities, arena_name);
            say(io, "geno_trainer: --layout: the simulator's {s}: {d} of {d}", .{ arena_name, needed, capacity });
            arenas_fit = arenas_fit and needed <= capacity;
        }
        if (!arenas_fit) {
            say(io, "geno_trainer: --layout: the run's worlds do not fit this build's simulator", .{});
            return .refused;
        }
        const arrays: robotgpu.WorldStateLayout = layout.world_f;
        const input_stride: u32 = arrays.policy_inputs.stride;
        const action_stride: u32 = arrays.actions.stride;
        try learner.acceptDeviceActing(candidate_count, character_count, input_stride, action_stride);
        if (teacher.planners > 0) {
            const per_planner: u32 = teacher.planning.candidates_per_planner;
            const horizon: u32 = counts.plan_horizon;
            try learner.acceptCandidateRecording(candidate_count, per_planner, horizon, teacher.lookaheads_kept);
            try learner.acceptCandidateActing(candidate_count);
        }
    }
    // The flow beside the tracker, laid after everything the learner uses as a run lays it (`LiveFlowLayout`).
    if (pose_shape) |shape| {
        var live_arena_state: ArenaAllocator = .init(gpa);
        defer live_arena_state.deinit();
        const live_arena: Allocator = live_arena_state.allocator();
        var live_layout: z.kit_mlp.KitLayout = learner.buffers_used;
        _ = try LiveFlowLayout.lay(live_arena, &live_layout, shape.width, shape.frame_seconds, reference.flow);
        live_layout.checkFitsKit(zn_mlp) catch |err| {
            say(io, "geno_trainer: --layout: the flow beside the tracker does not fit after the learner's", .{});
            sayBufferRefusal(io, err);
            return .refused;
        };
        const added_params: u32 = live_layout.params_floats - learner.buffers_used.params_floats;
        say(io, "geno_trainer: --layout: the flow beside the tracker - {d} get-ups of {d:.1} s at once, {d} " ++
            "parameters after the learner's", .{ live.batch, live.seconds, added_params });
        learner.buffers_used = live_layout;
    }
    const used: @FieldType(SuperTrackLearner, "buffers_used") = learner.buffers_used;
    say(io, "geno_trainer: --layout: activations {d} of {d} floats, their gradients {d} of {d}, " ++
        "parameters {d} of {d}, the replay's ring {d} of {d}", .{
        used.acts_floats,
        zn_mlp.acts_len,
        used.dacts_floats,
        zn_mlp.dacts_len,
        used.params_floats,
        zn_mlp.config.max,
        used.ring_floats,
        zn_mlp.ring_len,
    });
    // The two large buffers in megabytes, each one storage binding: a run prints what its device binds in one, and the
    // Vulkan host refuses a binding past it by name.
    const float_bytes: u64 = @sizeOf(f32);
    const activations_megabytes: u64 = (@as(u64, zn_mlp.acts_len) * float_bytes) >> 20;
    const ring_megabytes: u64 = (@as(u64, zn_mlp.ring_len) * float_bytes) >> 20;
    say(io, "geno_trainer: --layout: the activations' buffer {d} MB, the ring's {d} MB", .{
        activations_megabytes,
        ring_megabytes,
    });
    return .finished;
}

// ---- The simulator's action gradient on a run's policy, and its world model's beside it (--gradient-probe;
// nablamimic_plan.md, N2 and C4) ----

/// THE GRADIENT PROBE's SIZES (`probeActionGradients`): its characters, each on the run's clips in turn from evenly
/// spaced frames; each one's rollout, in decisions; the windows measured along it; NablaPO's per-sample clip
/// (`clip_rows_to_median`: a sample's gradient past this many times the median at its decision); the tracking total, of
/// SuperMimic's 5 at most, below which a decision leaves its character lost; and the world model's batch - the windows
/// one gather stages (C4.2), as many as the trainer's buffers hold beside the longest window's decisions: the
/// foundation's policy batch is 1,024 windows of 20.
const GradientProbe = struct {
    const characters: usize = 32;
    const decisions: usize = 128;
    const window_lengths = [_]usize{ 1, 8, 20, 64 };
    const longest_window: usize = window_lengths[window_lengths.len - 1];
    const clip_ratio: f32 = 3.0;
    const lost_tracking: f32 = 1.0;
    const kit_rows: u32 = 256;
    /// A choice whose place in its window has a median norm of zero among its windows has no tail ratio
    /// (`writeTailRatios`): it counts in no tail and no bulk.
    const no_tail_ratio: f32 = -1;
};

/// The probe's learner's kit (`Resident.kit`): the world model's held rollouts run on it.
const ProbeKit = latent_kit.LatentKit(zn_mlp);

/// ONE WINDOW's MEASURES (`probeActionGradients`): its character, its clip, its first decision along the rollout and
/// its length; how well the character tracked through it - the mean and the lowest of its decisions' tracking totals;
/// its gradient's norms - the first choice's, whose chain is the window's longest, and the whole window's; where its
/// choices' norms and gradients begin in the probe's lists of them, for the tails and the comparison; its objective,
/// the tracking after each decision discounted; and the world model's beside the simulator's (`askWorldModel`,
/// `compareWindows`) - its objective along its own rollout on the same choices, the same norms, and the cosines of the
/// first choice's and of the whole window's gradient with the simulator's.
const ProbedWindow = struct {
    character: u32,
    clip: u32,
    first_decision: u32,
    length: u32,
    mean_tracking: f32,
    lowest_tracking: f32,
    first_norm: f32,
    window_norm: f32,
    norms_at: u32,
    objective: f32,
    world_objective: f32 = 0,
    world_first_norm: f32 = 0,
    world_window_norm: f32 = 0,
    first_cosine: f32 = 0,
    window_cosine: f32 = 0,

    /// Whether its first decision is its character's first after a start - a cold solve, its warm start at zero.
    fn afterReset(window: ProbedWindow) bool {
        return window.first_decision == 0;
    }

    /// Whether its character lost the reference within it.
    fn isLost(window: ProbedWindow) bool {
        return window.lowest_tracking < GradientProbe.lost_tracking;
    }
};

/// A sorted slice of norms read as a row (`zm.requireRowAccess`), for zimrmath's one quantile.
const SortedNorms = struct {
    values: []const f32,

    pub fn at(row: SortedNorms, index: usize) f32 {
        return row.values[index];
    }
};

/// The `share` quantile of `sorted` (ascending) by zimrmath's one definition (`zm.quantileOfSorted`: linear between the
/// two order statistics around it, numpy's default) - 0 the least, 1 the largest; 0 for none.
fn quantileOfNorms(sorted: []const f32, share: f32) f32 {
    if (sorted.len == 0) {
        return 0;
    }
    const row: SortedNorms = .{ .values = sorted };
    return quantileOfSorted(f32, SortedNorms, row, sorted.len, share);
}

/// `values` sorted ascending, in place - what `quantileOfNorms` reads.
fn sortAscending(values: []f32) void {
    sortSlice(f32, values, {}, std.sort.asc(f32));
}

/// WHICH WINDOWS A TABLE OF THE PROBE READS (`windowStatistics`): every window, or those whose character kept the
/// reference through all of it - the dynamics' own tails, no fall among them.
const WindowSelection = enum { all, kept };

/// Whether `window` is one of `length` decisions that `selection` takes.
fn windowIsTaken(window: ProbedWindow, length: usize, selection: WindowSelection) bool {
    const is_kept: bool = !window.isLost();
    return window.length == length and (selection == .all or is_kept);
}

/// ONE WINDOW LENGTH's MEASURES OVER THE WINDOWS SELECTED (`windowStatistics`): how many, how many lost the reference;
/// the first choice's norm - its median, 90th percentile and largest - and the whole window's median; and the tails,
/// each choice's norm over the median at its place in the window among the same windows - their 50th, 90th and 99th
/// percentiles, the largest, and the share past NablaPO's clip.
const WindowStatistics = struct {
    count: usize = 0,
    lost: usize = 0,
    first_median: f32 = 0,
    first_p90: f32 = 0,
    first_largest: f32 = 0,
    window_median: f32 = 0,
    ratio_p50: f32 = 0,
    ratio_p90: f32 = 0,
    ratio_p99: f32 = 0,
    ratio_largest: f32 = 0,
    past_clip_share: f32 = 0,
};

/// EACH CHOICE's NORM OVER THE MEDIAN AT ITS PLACE in its window, among the windows of `length` decisions that
/// `selection` takes - the tails' ratio - into `out_ratios`, a number a choice in the probe's order of norms
/// (`ProbedWindow.norms_at`); a choice of a window not taken is left as it was. Scratch in `arena`.
fn writeTailRatios(
    arena: Allocator,
    windows: []const ProbedWindow,
    norms: []const f32,
    length: usize,
    selection: WindowSelection,
    out_ratios: []f32,
) !void {
    var at_offset: ArrayList(f32) = .empty;
    for (0..length) |offset| {
        at_offset.clearRetainingCapacity();
        for (windows) |window| {
            if (windowIsTaken(window, length, selection)) {
                try at_offset.append(arena, norms[window.norms_at + offset]);
            }
        }
        sortAscending(at_offset.items);
        const median: f32 = quantileOfNorms(at_offset.items, 0.5);
        for (windows) |window| {
            if (!windowIsTaken(window, length, selection)) {
                continue;
            }
            const choice: usize = window.norms_at + offset;
            out_ratios[choice] = if (median > 0) norms[choice] / median else GradientProbe.no_tail_ratio;
        }
    }
}

/// The measures of `windows` of `length` decisions that `selection` takes (`WindowStatistics`), each choice's tail
/// ratio read from `ratios` (`writeTailRatios`, for the same selection). Scratch in `arena`.
fn windowStatistics(
    arena: Allocator,
    windows: []const ProbedWindow,
    ratios: []const f32,
    length: usize,
    selection: WindowSelection,
) !WindowStatistics {
    var first_norms: ArrayList(f32) = .empty;
    var window_norms: ArrayList(f32) = .empty;
    var window_ratios: ArrayList(f32) = .empty;
    var statistics: WindowStatistics = .{};
    for (windows) |window| {
        if (!windowIsTaken(window, length, selection)) {
            continue;
        }
        try first_norms.append(arena, window.first_norm);
        try window_norms.append(arena, window.window_norm);
        for (ratios[window.norms_at..][0..length]) |ratio| {
            if (ratio != GradientProbe.no_tail_ratio) {
                try window_ratios.append(arena, ratio);
            }
        }
        statistics.count += 1;
        statistics.lost += @intFromBool(window.isLost());
    }
    sortAscending(first_norms.items);
    sortAscending(window_norms.items);
    sortAscending(window_ratios.items);
    var past_clip: usize = 0;
    for (window_ratios.items) |ratio| {
        past_clip += @intFromBool(ratio > GradientProbe.clip_ratio);
    }
    const ratio_count: usize = window_ratios.items.len;
    statistics.first_median = quantileOfNorms(first_norms.items, 0.5);
    statistics.first_p90 = quantileOfNorms(first_norms.items, 0.9);
    statistics.first_largest = quantileOfNorms(first_norms.items, 1.0);
    statistics.window_median = quantileOfNorms(window_norms.items, 0.5);
    statistics.ratio_p50 = quantileOfNorms(window_ratios.items, 0.5);
    statistics.ratio_p90 = quantileOfNorms(window_ratios.items, 0.9);
    statistics.ratio_p99 = quantileOfNorms(window_ratios.items, 0.99);
    statistics.ratio_largest = quantileOfNorms(window_ratios.items, 1.0);
    statistics.past_clip_share = if (ratio_count > 0) _f32(past_clip) / _f32(ratio_count) else 0;
    return statistics;
}

/// THE PROBE's ROLLOUTS (`rollProbe`), every number [character][decision]: each decision's record
/// (`track.DecisionRecord`), its tracking total, and the state at its end, as `track.Fleet.trackingGradient` left it.
const ProbeRollouts = struct {
    records: []track.DecisionRecord,
    tracking: []f32,
    end_positions: []f32,
    end_velocities: []f32,
    dof_count: usize,

    /// Where character `character`'s decision `decision` is among them.
    fn index(character: usize, decision: usize) usize {
        return character * GradientProbe.decisions + decision;
    }

    /// Character `character`'s records from decision `first`, `count` of them.
    fn recordsOf(
        rollouts: ProbeRollouts,
        character: usize,
        first: usize,
        count: usize,
    ) []const track.DecisionRecord {
        return rollouts.records[index(character, first)..][0..count];
    }
};

/// THE PROBE's CHARACTERS ROLLED, IN LOCKSTEP (`probeActionGradients`): each started at its frame (`start_frames`),
/// then at every decision every character in turn - the policy's mean action where it stands
/// (`lab.PolicyDecider.decideFor`), the decision recorded (`track.Fleet.decideRecorded`), its tracking's gradient at
/// its end (`trackingGradient`), and the state it started from, with the action given, written into the fleet's replay
/// as the fleet's own step writes it (`track.Replay.appendStep`: a record's action is the decision's given action) -
/// and, every character done, the decision's records into the learner's ring (`ResidentData.appendLatest`), where the
/// world model's windows are gathered from. Memory: `arena`'s.
fn rollProbe(
    arena: Allocator,
    fleet: *track.Fleet,
    policy: *const lab.GenoPolicy,
    decider: *lab.PolicyDecider,
    shares: track.DecisionShares,
    start_frames: []const usize,
    learner: *SuperTrackLearner,
) !ProbeRollouts {
    const model: *const rbt.Model = fleet.m;
    const width: usize = fleet.action_width;
    const dof_count: usize = model.dof_count;
    const count: usize = GradientProbe.characters * GradientProbe.decisions;
    const rollouts: ProbeRollouts = .{
        .records = try arena.alloc(track.DecisionRecord, count),
        .tracking = try arena.alloc(f32, count),
        .end_positions = try arena.alloc(f32, count * dof_count),
        .end_velocities = try arena.alloc(f32, count * dof_count),
        .dof_count = dof_count,
    };
    for (rollouts.records) |*record| {
        record.* = try track.DecisionRecord.init(arena, model, width, fleet.options.decide_every);
    }
    var tracking_scratch: track.TrackingAdjointScratch = try .init(arena, model);
    const chosen: []f32 = try arena.alloc(f32, width);
    // What each character was given last: the action its next decision blends into.
    const given_before: []f32 = try arena.alloc(f32, GradientProbe.characters * width);
    for (start_frames, 0..) |frame, character| {
        const clip_index: usize = character % fleet.clips.len;
        fleet.startAt(character, clip_index, frame);
        @memcpy(given_before[character * width ..][0..width], fleet.applied_actions[character * width ..][0..width]);
    }
    for (0..GradientProbe.decisions) |decision| {
        for (0..GradientProbe.characters) |character| {
            const at: usize = ProbeRollouts.index(character, decision);
            const record: *track.DecisionRecord = &rollouts.records[at];
            const before: []f32 = given_before[character * width ..][0..width];
            // Where the reference stands as the decision begins: the decision moves it.
            const reference: track.RecordedReference = .{
                .clip = @intCast(fleet.clip_of[character]),
                .frame = fleet.frame[character],
                .playhead = fleet.playheads[character],
                .placement = fleet.placements[character],
                .blend = fleet.blends[character],
            };
            decider.decideFor(policy, fleet, character, before, chosen);
            try fleet.decideRecorded(character, chosen, before, shares, record);
            const positions: []f32 = rollouts.end_positions[at * dof_count ..][0..dof_count];
            const velocities: []f32 = rollouts.end_velocities[at * dof_count ..][0..dof_count];
            rollouts.tracking[at] = fleet.trackingGradient(character, &tracking_scratch, positions, velocities);
            const started: track.DecisionRecord.StepRecord = record.steps[0];
            const episode_step: u32 = @intCast(decision);
            const after_loss: bool = false;
            fleet.replay.appendStep(
                character,
                started.positions,
                started.velocities,
                record.given,
                reference,
                fleet.segment[character],
                episode_step,
                after_loss,
            );
            @memcpy(before, record.given);
        }
        learner.data.appendLatest(fleet);
    }
    return rollouts;
}

/// THE PROBE's GRADIENTS, every window's choices one after another in the windows' order, [choice][action] - each
/// window's first choice at its `norms_at`: the simulator's (`track.Fleet.windowBackward`), and the world model's at
/// the same states on the same actions (`askWorldModel`), both of the window's discounted tracking in each choice the
/// policy made, the decision's action before its blend. Each choice's norm and cosine beside the simulator's are the
/// tables' (`compareWindows`).
const ProbeGradients = struct {
    simulator: ArrayList(f32) = .empty,
    world_model: []f32 = &.{},
    /// Each choice's world-model norm, and its cosine with the simulator's: a number a choice, as `norms` holds the
    /// simulator's norms.
    world_norms: []f32 = &.{},
    cosines: []f32 = &.{},
};

/// WHAT ASKING THE WORLD MODEL CHECKED (`askWorldModel`): how its first batch began - the largest gap between a row's
/// first state as the gather staged it and the record's features in the normaliser's units, and between its first
/// action columns after the held rollout's first decision and the record's given action, both 0 up to rounding when
/// the windows are the simulator's (`checkHeldStart`) - and, for each window length's first batch, the world model's
/// own slope: the held objective's slope along the batch's gradient (`heldSlopeAlong`) against the gradient's length,
/// in the raw choices' units - the two equal up to the differences' error when the device's backward is its forward's.
const HeldChecks = struct {
    largest_state_gap: f32 = 0,
    largest_action_gap: f32 = 0,
    slopes: [GradientProbe.window_lengths.len]f64 = @splat(0),
    gradient_lengths: [GradientProbe.window_lengths.len]f64 = @splat(0),
};

/// `destination.len` activations from element `first`, read back from `pipe` once every dispatch so far has written
/// them (`requestRange`, then `wait`) - the learner's device keeps a mirror, whose ranges are read so. Scratch from
/// `gpa`.
fn readActs(
    gpa: Allocator,
    pipe: *z.Compute(zn_mlp),
    first: u32,
    destination: []f32,
) !void {
    var request: z.Compute(zn_mlp).RangeRequest(.acts) =
        try pipe.requestRange(gpa, .acts, first, @intCast(destination.len));
    request.wait(destination);
}

/// The cosine of `a` and `b`: 0 where either is zero.
fn cosineOf(a: []const f32, b: []const f32) f32 {
    var products: f64 = 0;
    var a_squared: f64 = 0;
    var b_squared: f64 = 0;
    for (a, b) |a_number, b_number| {
        products += @as(f64, a_number) * b_number;
        a_squared += @as(f64, a_number) * a_number;
        b_squared += @as(f64, b_number) * b_number;
    }
    const lengths: f64 = @sqrt(a_squared * b_squared);
    if (lengths == 0) {
        return 0;
    }
    return @floatCast(products / lengths);
}

/// THE FIRST BATCH's START CHECKED (`HeldChecks`): for each of its rows, `staged` the windows' indices among
/// `windows`, the state the gather staged in its first wide row against the record's - the fleet's replay at the
/// window's first decision, in its root's frame (`track.local`) and the normaliser's units - and the action the held
/// rollout's first decision wrote against the action the record gave; the largest gaps into `checks`. Read back from
/// the device; scratch in `arena`.
fn checkHeldStart(
    arena: Allocator,
    learner: *SuperTrackLearner,
    rollouts: ProbeRollouts,
    windows: []const ProbedWindow,
    staged: []const usize,
    checks: *HeldChecks,
) !void {
    const kit: *const ProbeKit = &learner.kit;
    const fleet: *track.Fleet = learner.fleet;
    const features: usize = kit.features;
    const actions: usize = kit.actions;
    const raw_features: []f32 = try arena.alloc(f32, features);
    const normal_features: []f32 = try arena.alloc(f32, features);
    const row_numbers: []f32 = try arena.alloc(f32, kit.width);
    for (staged, 0..) |window_index, row| {
        const window: ProbedWindow = windows[window_index];
        const row_at: u32 = kit.blockX(0) + _u32(row) * kit.width;
        try readActs(arena, kit.pipe, row_at, row_numbers);
        fleet.stateAt(window.character, window.first_decision, &learner.data.data, &learner.data.state);
        track.local(learner.data.state, fleet.root, raw_features);
        learner.norm.toNormal(raw_features, normal_features);
        for (row_numbers[kit.lead..][0..features], normal_features) |staged_number, recorded_number| {
            checks.largest_state_gap = @max(checks.largest_state_gap, @abs(staged_number - recorded_number));
        }
        const record: track.DecisionRecord = rollouts.recordsOf(window.character, window.first_decision, 1)[0];
        const action_at: usize = kit.lead + features + kit.references;
        for (row_numbers[action_at..][0..actions], record.given) |written, given| {
            checks.largest_action_gap = @max(checks.largest_action_gap, @abs(written - given));
        }
    }
}

/// THE HELD OBJECTIVE OF EACH OF THE KIT's ROWS, after a held rollout of `steps` decisions: its states' tracking totals
/// (`LatentKit.heldTotals`) discounted a decision and summed, into `out_objectives`, a number a row. Read back from the
/// device; scratch in `arena`.
fn heldObjectives(
    arena: Allocator,
    kit: *ProbeKit,
    steps: u32,
    out_objectives: []f64,
) !void {
    const totals_at: u32 = kit.heldTotals(steps);
    const totals: []f32 = try arena.alloc(f32, steps * kit.rows);
    try readActs(arena, kit.pipe, totals_at, totals);
    const discount_a_decision: f64 = kit.imagined_root.?.reward_loss.?.discount;
    @memset(out_objectives, 0);
    var discount: f64 = 1;
    for (0..steps) |step| {
        for (out_objectives, totals[step * kit.rows ..][0..kit.rows]) |*objective, total| {
            objective.* += discount * total;
        }
        discount *= discount_a_decision;
    }
}

/// THE WORLD MODEL's OWN SLOPE (`HeldChecks`): the held objective summed over the kit's rows, its slope along
/// `direction` - the raw choices `raw_choices` ([decision][row][action], `steps` decisions) moved along it by plus and
/// minus h and 3h, staged and rolled again - Richardson's (9 D(h) - D(3h)) / 8 at h = 5e-2, as the kit's own test takes
/// it. The choices' blocks are written over. Scratch in `arena`.
fn heldSlopeAlong(
    arena: Allocator,
    kit: *ProbeKit,
    raw_choices: []const f32,
    direction: []const f32,
    steps: u32,
) !f64 {
    const step_actions: usize = kit.rows * kit.actions;
    const moved: []f32 = try arena.alloc(f32, raw_choices.len);
    const row_objectives: []f64 = try arena.alloc(f64, kit.rows);
    const move: f32 = 5e-2;
    var differences: [2]f64 = undefined;
    for ([_]f32{ move, 3 * move }, &differences) |step_size, *difference| {
        var objectives: [2]f64 = undefined;
        for ([_]f32{ step_size, -step_size }, &objectives) |signed_move, *objective| {
            for (moved, raw_choices, direction) |*number, choice, along| {
                number.* = choice + signed_move * along;
            }
            for (0..steps) |step| {
                const step_choices: []const f32 = moved[step * step_actions ..][0..step_actions];
                kit.pipe.uploadAt(.acts, kit.heldChoicesAt(@intCast(step)), step_choices);
            }
            kit.heldRollout(steps);
            try heldObjectives(arena, kit, steps, row_objectives);
            objective.* = 0;
            for (row_objectives) |row_objective| {
                objective.* += row_objective;
            }
        }
        difference.* = (objectives[0] - objectives[1]) / (2 * @as(f64, step_size));
    }
    return (9 * differences[0] - differences[1]) / 8;
}

/// THE WORLD MODEL ASKED (C4.2): for each window length, its windows among `windows` in batches of the learner's rows -
/// each window's first record a start (`latent_kit.Start`, continuing its episode past the first decision), staged and
/// gathered as the policy's starts are (`ResidentData.stagePolicyStarts`, `gather`), a batch short of rows filled with
/// its last window again; its choices staged where the held rollout reads them, the raw action - the choice over the
/// action's scale; the held rollout, each window's objective along it (`heldObjectives`, into `world_objective`), and
/// its backward (`LatentKit.heldRollout`, `heldBackward`); and each choice's gradient read back over the scale - the
/// gradient in the choice itself, as the simulator's is - into `gradients.world_model`. Checked (`HeldChecks`): the
/// first batch's start against the records (`checkHeldStart`), and each length's first batch's gradient against the
/// world model's own slope (`heldSlopeAlong`). On the learner's device; scratch in `arena`.
fn askWorldModel(
    arena: Allocator,
    learner: *SuperTrackLearner,
    rollouts: ProbeRollouts,
    windows: []ProbedWindow,
    gradients: *ProbeGradients,
) !HeldChecks {
    const kit: *ProbeKit = &learner.kit;
    const rows: usize = kit.rows;
    const actions: usize = kit.actions;
    const step_actions: usize = rows * actions;
    const scale: f32 = kit.action_scale;
    gradients.world_model = try arena.alloc(f32, gradients.simulator.items.len);
    @memset(gradients.world_model, 0);
    const staged: []usize = try arena.alloc(usize, rows);
    const starts: []latent_kit.Start = try arena.alloc(latent_kit.Start, rows);
    const raw_choices: []f32 = try arena.alloc(f32, GradientProbe.longest_window * step_actions);
    const raw_gradients: []f32 = try arena.alloc(f32, GradientProbe.longest_window * step_actions);
    const row_objectives: []f64 = try arena.alloc(f64, rows);
    const slot: u32 = 0;
    var checks: HeldChecks = .{};
    var is_start_checked: bool = false;
    for (GradientProbe.window_lengths, 0..) |length, length_index| {
        var of_length: ArrayList(usize) = .empty;
        for (windows, 0..) |window, window_index| {
            if (window.length == length) {
                try of_length.append(arena, window_index);
            }
        }
        const held_steps: u32 = @intCast(length);
        const choice_count: usize = length * step_actions;
        const batch_choices: []f32 = raw_choices[0..choice_count];
        const batch_gradients: []f32 = raw_gradients[0..choice_count];
        var first: usize = 0;
        while (first < of_length.items.len) : (first += rows) {
            const batch: []const usize = of_length.items[first..@min(first + rows, of_length.items.len)];
            for (staged, starts, 0..) |*window_index, *start, row| {
                window_index.* = batch[@min(row, batch.len - 1)];
                const window: ProbedWindow = windows[window_index.*];
                start.* = .{
                    .env = window.character,
                    .index = window.first_decision,
                    .continues_episode = window.first_decision > 0,
                };
            }
            learner.data.stagePolicyStarts(starts, slot, learner.policy_window_records);
            learner.data.gather(kit, slot);
            // Each decision's choices, over the action's scale: the raw action the held rollout scales back.
            for (0..length) |offset| {
                const step_choices: []f32 = batch_choices[offset * step_actions ..][0..step_actions];
                for (staged, 0..) |window_index, row| {
                    const window: ProbedWindow = windows[window_index];
                    const record: track.DecisionRecord =
                        rollouts.recordsOf(window.character, window.first_decision + offset, 1)[0];
                    for (step_choices[row * actions ..][0..actions], record.chosen) |*raw, choice| {
                        raw.* = choice / scale;
                    }
                }
                kit.pipe.uploadAt(.acts, kit.heldChoicesAt(@intCast(offset)), step_choices);
            }
            kit.heldRollout(held_steps);
            if (!is_start_checked) {
                try checkHeldStart(arena, learner, rollouts, windows, staged[0..batch.len], &checks);
                is_start_checked = true;
            }
            try heldObjectives(arena, kit, held_steps, row_objectives);
            for (batch, row_objectives[0..batch.len]) |window_index, objective| {
                windows[window_index].world_objective = @floatCast(objective);
            }
            kit.heldBackward(held_steps);
            for (0..length) |offset| {
                const step_gradients: []f32 = batch_gradients[offset * step_actions ..][0..step_actions];
                try readActs(arena, kit.pipe, kit.heldGradientAt(@intCast(offset)), step_gradients);
                // The batch's own windows, not the rows filled again; back over the scale.
                for (batch, 0..) |window_index, row| {
                    const choice: usize = windows[window_index].norms_at + offset;
                    const out: []f32 = gradients.world_model[choice * actions ..][0..actions];
                    for (out, step_gradients[row * actions ..][0..actions]) |*number, raw_gradient| {
                        number.* = raw_gradient / scale;
                    }
                }
            }
            // The world model's own slope along its first batch's gradient: its backward against its forward.
            const is_first_batch: bool = first == 0;
            if (is_first_batch) {
                var length_squared: f64 = 0;
                for (batch_gradients) |number| {
                    length_squared += @as(f64, number) * number;
                }
                const gradient_length: f64 = @sqrt(length_squared);
                const direction: []f32 = try arena.alloc(f32, choice_count);
                for (direction, batch_gradients) |*along, number| {
                    along.* = @floatCast(@as(f64, number) / gradient_length);
                }
                checks.slopes[length_index] = try heldSlopeAlong(arena, kit, batch_choices, direction, held_steps);
                checks.gradient_lengths[length_index] = gradient_length;
            }
        }
    }
    return checks;
}

/// EACH WINDOW's WORLD-MODEL GRADIENT BESIDE ITS SIMULATOR's (`ProbedWindow`, `ProbeGradients`): every choice's
/// world-model norm and its cosine with the simulator's choice, and each window's first choice's and whole window's
/// norms and cosines. `width` numbers a choice.
fn compareWindows(
    arena: Allocator,
    windows: []ProbedWindow,
    gradients: *ProbeGradients,
    width: usize,
) !void {
    const choice_count: usize = gradients.simulator.items.len / width;
    gradients.world_norms = try arena.alloc(f32, choice_count);
    gradients.cosines = try arena.alloc(f32, choice_count);
    for (0..choice_count) |choice| {
        const simulator: []const f32 = gradients.simulator.items[choice * width ..][0..width];
        const world_model: []const f32 = gradients.world_model[choice * width ..][0..width];
        var squared: f64 = 0;
        for (world_model) |number| {
            squared += @as(f64, number) * number;
        }
        gradients.world_norms[choice] = @floatCast(@sqrt(squared));
        gradients.cosines[choice] = cosineOf(simulator, world_model);
    }
    for (windows) |*window| {
        const first_choice: usize = window.norms_at;
        const window_numbers: usize = window.length * width;
        const simulator: []const f32 = gradients.simulator.items[first_choice * width ..][0..window_numbers];
        const world_model: []const f32 = gradients.world_model[first_choice * width ..][0..window_numbers];
        var squared: f64 = 0;
        for (world_model) |number| {
            squared += @as(f64, number) * number;
        }
        window.world_first_norm = gradients.world_norms[first_choice];
        window.world_window_norm = @floatCast(@sqrt(squared));
        window.first_cosine = gradients.cosines[first_choice];
        window.window_cosine = cosineOf(simulator, world_model);
    }
}

/// THE WORLD MODEL's GRADIENT AGAINST THE SIMULATOR's OVER THE WINDOWS SELECTED, one window length's
/// (`comparisonStatistics`): how far its objective is from the simulator's - the median of their gap over the
/// simulator's - and so how well it predicts the window; the cosine of the whole window's - its median and quartiles
/// - and of the first choice's median; the norms' ratio, the world model's over the simulator's, the whole window's
/// median; and THE PAPER's
/// READING, each choice's cosine as its simulator norm lies in the bulk or in the tail - its ratio over the median at
/// its place at most NablaPO's clip, or past it: the median cosine of each, and how many choices each holds.
const ComparisonStatistics = struct {
    objective_gap_median: f32 = 0,
    window_cosine_p25: f32 = 0,
    window_cosine_median: f32 = 0,
    window_cosine_p75: f32 = 0,
    first_cosine_median: f32 = 0,
    norm_ratio_median: f32 = 0,
    bulk_cosine_median: f32 = 0,
    tail_cosine_median: f32 = 0,
    bulk_choices: usize = 0,
    tail_choices: usize = 0,
};

/// The comparison of `windows` of `length` decisions that `selection` takes (`ComparisonStatistics`), each choice's
/// tail ratio read from `ratios` (`writeTailRatios`, for the same selection). Scratch in `arena`.
fn comparisonStatistics(
    arena: Allocator,
    windows: []const ProbedWindow,
    gradients: ProbeGradients,
    ratios: []const f32,
    length: usize,
    selection: WindowSelection,
) !ComparisonStatistics {
    var objective_gaps: ArrayList(f32) = .empty;
    var window_cosines: ArrayList(f32) = .empty;
    var first_cosines: ArrayList(f32) = .empty;
    var norm_ratios: ArrayList(f32) = .empty;
    var bulk_cosines: ArrayList(f32) = .empty;
    var tail_cosines: ArrayList(f32) = .empty;
    for (windows) |window| {
        if (!windowIsTaken(window, length, selection)) {
            continue;
        }
        if (window.objective != 0) {
            try objective_gaps.append(arena, @abs(window.world_objective - window.objective) / @abs(window.objective));
        }
        try window_cosines.append(arena, window.window_cosine);
        try first_cosines.append(arena, window.first_cosine);
        if (window.window_norm > 0) {
            try norm_ratios.append(arena, window.world_window_norm / window.window_norm);
        }
        for (window.norms_at..window.norms_at + length) |choice| {
            if (ratios[choice] == GradientProbe.no_tail_ratio) {
                continue;
            }
            const is_tail: bool = ratios[choice] > GradientProbe.clip_ratio;
            const cosines: *ArrayList(f32) = if (is_tail) &tail_cosines else &bulk_cosines;
            try cosines.append(arena, gradients.cosines[choice]);
        }
    }
    sortAscending(objective_gaps.items);
    sortAscending(window_cosines.items);
    sortAscending(first_cosines.items);
    sortAscending(norm_ratios.items);
    sortAscending(bulk_cosines.items);
    sortAscending(tail_cosines.items);
    return .{
        .objective_gap_median = quantileOfNorms(objective_gaps.items, 0.5),
        .window_cosine_p25 = quantileOfNorms(window_cosines.items, 0.25),
        .window_cosine_median = quantileOfNorms(window_cosines.items, 0.5),
        .window_cosine_p75 = quantileOfNorms(window_cosines.items, 0.75),
        .first_cosine_median = quantileOfNorms(first_cosines.items, 0.5),
        .norm_ratio_median = quantileOfNorms(norm_ratios.items, 0.5),
        .bulk_cosine_median = quantileOfNorms(bulk_cosines.items, 0.5),
        .tail_cosine_median = quantileOfNorms(tail_cosines.items, 0.5),
        .bulk_choices = bulk_cosines.items.len,
        .tail_choices = tail_cosines.items.len,
    };
}

/// THE SIMULATOR's ACTION GRADIENT ON A RUN's POLICY, AND ITS WORLD MODEL's BESIDE IT, MEASURED (`--gradient-probe`;
/// `nablamimic_plan.md`, N2 - the paper's section 4 on our task - and C4): the folder's policy, as the lab plays it,
/// acting on the CPU fleet of the run's own task - its motion's clips with their variants, its decision and its blend -
/// from evenly spaced frames of each clip (`GradientProbe`), the characters in lockstep (`rollProbe`): every decision
/// recorded with its tracking's gradient at its end, each character's first decision replayed from its record to the
/// bit. Along each rollout, windows of 1, 8, 20 and 64 decisions end to end: each window's objective the tracking
/// after each of its decisions discounted at the policy's discount, its gradient in every choice with the policy held
/// (`track.Fleet.windowBackward`). THE WORLD MODEL's, where the folder holds the tracker's networks: the run's learner
/// made on the device with the tracker imported (`Resident.importTracker`), the rollouts' records in its ring, and the
/// same windows rolled through the world model on the same choices (`askWorldModel`). What is read of them, by window
/// length: the simulator's first choice's gradient's norm - its median, its growth over the one-decision window's - and
/// the tails, each choice's norm over the median at its place in the window, the share NablaPO's clip at 3 would cut;
/// the windows that begin at a start apart, where the solve starts cold; and the world model's beside it - the cosines,
/// the norms' ratio, and the cosine in the bulk against the cosine in the tail (`ComparisonStatistics`). Written beside
/// the run: `gradient_probe.csv` a line per window, `gradient_probe.txt` the tables, which the console shows too.
/// Nothing trained. Memory: `gpa`'s, freed before the return.
fn probeActionGradients(
    gpa: Allocator,
    io: Io,
    folder: []const u8,
    run: lab.GenoRun,
    settings: lab.SuperTrackLearner,
) !Exit {
    var arena_state: ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    // The policy as the lab plays it - on a fleet that takes a whole decision a step, as the trainer's play check
    // plays it (`superTrackPolicyPlaysAsTrained`).
    const policy_path: []const u8 = try pathIn(arena, folder, RunFile.policy_name);
    const policy_bytes: []u8 = try readWhole(arena, io, policy_path, RunFile.most_bytes) orelse {
        say(io, "geno_trainer: refused: --gradient-probe: no policy file in {s}", .{folder});
        return .refused;
    };
    var policy: lab.GenoPolicy = try lab.PolicyFile.decode(arena, policy_bytes);
    policy.decimation = 1;
    const reads_features: bool = policy.observation == .supertrack_features;
    if (!reads_features) {
        say(io, "geno_trainer: refused: --gradient-probe: the policy reads DReCon's observation, not " ++
            "SuperTrack's", .{});
        return .refused;
    }
    // The tracker's networks, for the world model's half: without them, the simulator's alone.
    const tracker_path: []const u8 = try runFilePath(arena, folder, .tracker_networks);
    const tracker_bytes: ?[]u8 = try readWhole(arena, io, tracker_path, RunFile.most_bytes);
    var body: GenoBody = undefined;
    try body.init(gpa, .{});
    defer body.deinit();
    const model: *rbt.Model = &body.imported.model;
    var run_clips: RunClips = try .init(gpa, &body, run.task.motion, run.task.variants, null, null, null, null, null);
    defer run_clips.deinit(gpa);
    const clips: []const *const dance.Clip = run_clips.clips;
    const whole_machine: f32 = 1;
    var fleet_options: track.Fleet.Options =
        superTrackFleetOptions(settings, run.task.variants, &body, clips.len, whole_machine);
    fleet_options.envs = GradientProbe.characters;
    fleet_options.physics_threads = 1;
    // The replay - the learner's ring with it - holds every decision of a rollout.
    fleet_options.capacity = @max(fleet_options.capacity, GradientProbe.decisions + 1);
    const fleet: *track.Fleet = try .init(gpa, model, clips, fleet_options);
    defer fleet.deinit();
    const width: usize = fleet.action_width;
    const dof_count: usize = model.dof_count;
    // The policy the folder holds is its recipe's: its action, its scale and its blend.
    const policy_fits: bool = policy.actionSize() == width and policy.action_scale == settings.action_scale and
        policy.filter_beta == settings.filter and policy.stiffness_filter_beta == settings.stiffness_filter;
    if (!policy_fits) {
        say(io, "geno_trainer: refused: --gradient-probe: the policy file is not the recipe's - {d} actions for " ++
            "{d}, scale {d} for {d}, blend {d} and {d} for {d} and {d}", .{
            policy.actionSize(),
            width,
            policy.action_scale,
            settings.action_scale,
            policy.filter_beta,
            policy.stiffness_filter_beta,
            settings.filter,
            settings.stiffness_filter,
        });
        return .refused;
    }
    const shares: track.DecisionShares = .{ .offsets = settings.filter, .stiffnesses = settings.stiffness_filter };
    const discount: f32 = settings.policy_discount;
    var decider: lab.PolicyDecider = try .init(arena, model, fleet.options.body_names, geno.drecon_bodies, &policy);
    // THE LEARNER, on the device: the recipe's, its batch the probe's and its horizon the longest window, the tracker
    // imported. Its products the shader cores' f32 sums, never the tensor cores' bfloat16 (`chooseDenseProducts`
    // is not asked).
    const screen_side: u32 = 64;
    try vulkan_host.startHeadlessWithScreen(screen_side, screen_side);
    defer _ = vulkan_host.shutdown();
    const device: wgpu.DeviceHandle = wgpu.initDevice();
    const queue: wgpu.QueueHandle = wgpu.getQueue(device);
    var pipe: z.Compute(zn_mlp) = try .initGpu(gpa, device, queue, &kernelEntries());
    defer pipe.deinit();
    z.kit_mlp.clearBuffers(zn_mlp, &pipe);
    const normalizer: latent.Normalizer = try latent.measureClipNormalizer(gpa, model, clips);
    defer gpa.free(normalizer.mean);
    defer gpa.free(normalizer.spread);
    var learner_options: resident.Options = settings.options();
    learner_options.rows = GradientProbe.kit_rows;
    learner_options.policy_window = GradientProbe.longest_window;
    const learner: *SuperTrackLearner = try .init(gpa, &pipe, fleet, normalizer, learner_options);
    defer learner.deinit();
    if (tracker_bytes) |bytes| {
        _ = try learner.importTracker(gpa, bytes);
    } else {
        say(io, "geno_trainer: --gradient-probe: no tracker's networks in {s} - the simulator's gradient alone", .{
            folder,
        });
    }
    // The characters' starts, evenly spaced along their clips, every frame a rollout and the longest window after it
    // read inside the clip at the fastest speed a start may draw.
    const fastest_speed: f32 = 1.0 + fleet.options.reference_speed_range;
    const read_decisions: usize = GradientProbe.decisions + GradientProbe.longest_window;
    const read_frames: usize = @ceil(fastest_speed * _f32(read_decisions * fleet.options.decide_every));
    const start_frames: []usize = try arena.alloc(usize, GradientProbe.characters);
    for (start_frames, 0..) |*start_frame, character| {
        const clip: *const dance.Clip = clips[character % clips.len];
        const characters_on_clip: usize = (GradientProbe.characters + clips.len - 1) / clips.len;
        const place_on_clip: usize = character / clips.len;
        const usable_frames: usize = clip.frame_count -| (read_frames + 2);
        start_frame.* = 1 + place_on_clip * usable_frames / characters_on_clip;
    }
    const rollouts: ProbeRollouts = try rollProbe(arena, fleet, &policy, &decider, shares, start_frames, learner);
    // Each decision's tracking, and where each character first lost the reference.
    var tracking_sum: f32 = 0;
    var characters_lost: usize = 0;
    var first_losses: ArrayList(f32) = .empty;
    for (0..GradientProbe.characters) |character| {
        const first_at: usize = ProbeRollouts.index(character, 0);
        const tracking: []const f32 = rollouts.tracking[first_at..][0..GradientProbe.decisions];
        for (tracking, 0..) |decision_tracking, decision| {
            tracking_sum += decision_tracking;
            if (decision_tracking < GradientProbe.lost_tracking) {
                characters_lost += 1;
                try first_losses.append(arena, _f32(decision + 1) * fleet.decisionSeconds());
                break;
            }
        }
    }
    // Each character's first record replays its decision to the bit (`stepStartRemade`, then `rbt.step`).
    var replays_failed: usize = 0;
    for (0..GradientProbe.characters) |character| {
        const d: *rbt.Data = &fleet.data[character];
        const first_two: []const track.DecisionRecord = rollouts.recordsOf(character, 0, 2);
        const first: track.DecisionRecord = first_two[0];
        for (first.steps, 0..) |step_record, physics_step| {
            try fleet.stepStartRemade(character, first.frame_time, step_record, 0);
            rbt.step(model, d);
            const is_last: bool = physics_step + 1 == first.steps.len;
            const next: track.DecisionRecord.StepRecord =
                if (is_last) first_two[1].steps[0] else first.steps[physics_step + 1];
            const replays: bool =
                eql(f32, next.positions, d.joint_positions) and eql(f32, next.velocities, d.joint_velocities);
            replays_failed += @intFromBool(!replays);
        }
    }
    // THE SIMULATOR's WINDOWS, end to end along each rollout, each length's.
    var window_scratch: track.WindowAdjointScratch = try .init(arena, model, width);
    const choice_gradients: []f32 = try arena.alloc(f32, GradientProbe.longest_window * width);
    const start_cotangents: track.WindowStartCotangents = .{
        .positions = try arena.alloc(f32, dof_count),
        .velocities = try arena.alloc(f32, dof_count),
        .given_before = try arena.alloc(f32, width),
        .applied_before = try arena.alloc(f32, width),
    };
    var windows: ArrayList(ProbedWindow) = .empty;
    var norms: ArrayList(f32) = .empty;
    var gradients: ProbeGradients = .{};
    var gradients_not_finite: usize = 0;
    for (0..GradientProbe.characters) |character| {
        for (GradientProbe.window_lengths) |length| {
            var first_decision: usize = 0;
            while (first_decision + length <= GradientProbe.decisions) : (first_decision += length) {
                const at: usize = ProbeRollouts.index(character, first_decision);
                const window_choices: []f32 = choice_gradients[0 .. length * width];
                try fleet.windowBackward(
                    character,
                    rollouts.recordsOf(character, first_decision, length),
                    rollouts.end_positions[at * dof_count ..][0 .. length * dof_count],
                    rollouts.end_velocities[at * dof_count ..][0 .. length * dof_count],
                    &.{},
                    discount,
                    shares,
                    &window_scratch,
                    window_choices,
                    start_cotangents,
                );
                try gradients.simulator.appendSlice(arena, window_choices);
                const norms_at: u32 = @intCast(norms.items.len);
                var window_squared: f32 = 0;
                for (0..length) |offset| {
                    var choice_squared: f32 = 0;
                    for (window_choices[offset * width ..][0..width]) |number| {
                        choice_squared += number * number;
                    }
                    window_squared += choice_squared;
                    try norms.append(arena, @sqrt(choice_squared));
                }
                gradients_not_finite += @intFromBool(!isFinite(window_squared));
                const window_tracking: []const f32 = rollouts.tracking[at..][0..length];
                var tracking_total: f32 = 0;
                var lowest_tracking: f32 = window_tracking[0];
                var objective: f32 = 0;
                var decision_discount: f32 = 1;
                for (window_tracking) |decision_tracking| {
                    tracking_total += decision_tracking;
                    lowest_tracking = @min(lowest_tracking, decision_tracking);
                    objective += decision_discount * decision_tracking;
                    decision_discount *= discount;
                }
                try windows.append(arena, .{
                    .character = @intCast(character),
                    .clip = @intCast(character % clips.len),
                    .first_decision = @intCast(first_decision),
                    .length = @intCast(length),
                    .mean_tracking = tracking_total / _f32(length),
                    .lowest_tracking = lowest_tracking,
                    .first_norm = norms.items[norms_at],
                    .window_norm = @sqrt(window_squared),
                    .norms_at = norms_at,
                    .objective = objective,
                });
            }
        }
    }
    // THE WORLD MODEL's, at the same windows, where the tracker was imported.
    const asks_world_model: bool = tracker_bytes != null;
    var held_checks: HeldChecks = .{};
    if (asks_world_model) {
        held_checks = try askWorldModel(arena, learner, rollouts, windows.items, &gradients);
        try compareWindows(arena, windows.items, &gradients, width);
    }
    // Each choice's tail ratio among every window of its length, and among the kept: the tables read them.
    const all_ratios: []f32 = try arena.alloc(f32, norms.items.len);
    const kept_ratios: []f32 = try arena.alloc(f32, norms.items.len);
    @memset(all_ratios, 0);
    @memset(kept_ratios, 0);
    for (GradientProbe.window_lengths) |length| {
        try writeTailRatios(arena, windows.items, norms.items, length, .all, all_ratios);
        try writeTailRatios(arena, windows.items, norms.items, length, .kept, kept_ratios);
    }
    var table: ArrayList(u8) = .empty;
    const decisions_measured: f32 = _f32(GradientProbe.characters * GradientProbe.decisions);
    try table.appendSlice(arena, try allocPrint(arena, "the simulator's action gradient, the policy held - {d} " ++
        "characters x {d} decisions on {d} clips of the run's motion; the tracking after each decision discounted " ++
        "at {d} a decision\n", .{ GradientProbe.characters, GradientProbe.decisions, clips.len, discount }));
    sortAscending(first_losses.items);
    try table.appendSlice(arena, try allocPrint(arena, "  a decision's tracking total {d:.3} on average (of 5); {d} " ++
        "of {d} characters lost the reference (a total below {d}), the median {d:.2} s after its start; {d} records " ++
        "failed to replay; {d} windows' gradients not finite\n", .{
        tracking_sum / decisions_measured,
        characters_lost,
        GradientProbe.characters,
        GradientProbe.lost_tracking,
        quantileOfNorms(first_losses.items, 0.5),
        replays_failed,
        gradients_not_finite,
    }));
    for ([_]WindowSelection{ .all, .kept }) |selection| {
        const selection_heading: []const u8 = switch (selection) {
            .all => "  every window",
            .kept => "  the windows whose character kept the reference throughout",
        };
        try table.appendSlice(arena, selection_heading);
        try table.appendSlice(arena, "\n  window  windows  lost | first choice's |dJ/da|: median       p90       " ++
            "max   growth | window's median | tails over the median: p50    p90    p99    max  past 3x\n");
        const ratios: []const f32 = if (selection == .all) all_ratios else kept_ratios;
        var single_median: f32 = 0;
        for (GradientProbe.window_lengths) |length| {
            const statistics: WindowStatistics = try windowStatistics(arena, windows.items, ratios, length, selection);
            if (length == GradientProbe.window_lengths[0]) {
                single_median = statistics.first_median;
            }
            const growth: f32 = if (single_median > 0) statistics.first_median / single_median else 0;
            try table.appendSlice(arena, try allocPrint(arena, "  {d:>6}  {d:>7}  {d:>4} | {d:>32.5} {d:>9.5} " ++
                "{d:>9.5} {d:>8.2} | {d:>15.5} | {d:>26.2} {d:>6.2} {d:>6.2} {d:>6.1} {d:>7.2}%\n", .{
                length,
                statistics.count,
                statistics.lost,
                statistics.first_median,
                statistics.first_p90,
                statistics.first_largest,
                growth,
                statistics.window_median,
                statistics.ratio_p50,
                statistics.ratio_p90,
                statistics.ratio_p99,
                statistics.ratio_largest,
                100 * statistics.past_clip_share,
            }));
        }
    }
    // The windows that begin at a start, apart from those that begin later: the first choice's norm's median and the
    // largest tail ratio, for each length.
    try table.appendSlice(arena, "  after a start | first choice's median, largest tail  -  later | the same\n");
    for (GradientProbe.window_lengths) |length| {
        var reset_norms: ArrayList(f32) = .empty;
        var later_norms: ArrayList(f32) = .empty;
        var reset_largest: f32 = 0;
        var later_largest: f32 = 0;
        for (windows.items) |window| {
            if (window.length != length) {
                continue;
            }
            var largest_ratio: f32 = 0;
            for (all_ratios[window.norms_at..][0..length]) |ratio| {
                largest_ratio = @max(largest_ratio, ratio);
            }
            if (window.afterReset()) {
                try reset_norms.append(arena, window.first_norm);
                reset_largest = @max(reset_largest, largest_ratio);
            } else {
                try later_norms.append(arena, window.first_norm);
                later_largest = @max(later_largest, largest_ratio);
            }
        }
        sortAscending(reset_norms.items);
        sortAscending(later_norms.items);
        try table.appendSlice(arena, try allocPrint(arena, "  {d:>6} | {d:>12.5} {d:>8.2}  -  {d:>12.5} {d:>8.2}\n", .{
            length,
            quantileOfNorms(reset_norms.items, 0.5),
            reset_largest,
            quantileOfNorms(later_norms.items, 0.5),
            later_largest,
        }));
    }
    // THE WORLD MODEL's GRADIENT BESIDE THE SIMULATOR's.
    if (asks_world_model) {
        try table.appendSlice(arena, try allocPrint(arena, "the world model's action gradient at the same states on " ++
            "the same choices (the tracker's networks), beside the simulator's; its first batch began where the " ++
            "records did - the largest gap {e:.2} in a state's features (the normaliser's units), {e:.2} in an " ++
            "action given\n", .{ held_checks.largest_state_gap, held_checks.largest_action_gap }));
        try table.appendSlice(arena, "  its own slope along each length's first batch's gradient (raw choices' " ++
            "units), by differences and backpropagated:");
        for (GradientProbe.window_lengths, held_checks.slopes, held_checks.gradient_lengths) |length, slope, gradient| {
            const pair: []u8 = try allocPrint(arena, "  {d}: {e:.4} and {e:.4}", .{ length, slope, gradient });
            try table.appendSlice(arena, pair);
        }
        try table.appendSlice(arena, "\n");
        for ([_]WindowSelection{ .all, .kept }) |selection| {
            const selection_heading: []const u8 = switch (selection) {
                .all => "  every window",
                .kept => "  the windows whose character kept the reference throughout",
            };
            try table.appendSlice(arena, selection_heading);
            try table.appendSlice(arena, "\n  window | objective's gap | the window's cosine: p25 median   p75 | " ++
                "the first choice's median | norms' ratio median | the bulk's cosine (choices) | the tail's cosine " ++
                "(choices)\n");
            const ratios: []const f32 = if (selection == .all) all_ratios else kept_ratios;
            for (GradientProbe.window_lengths) |length| {
                const compared: ComparisonStatistics =
                    try comparisonStatistics(arena, windows.items, gradients, ratios, length, selection);
                try table.appendSlice(arena, try allocPrint(arena, "  {d:>6} | {d:>15.3} | {d:>26.3} {d:>6.3} " ++
                    "{d:>5.3} | {d:>25.3} | {d:>19.3} | {d:>18.3} ({d:>6}) | {d:>18.3} ({d:>5})\n", .{
                    length,
                    compared.objective_gap_median,
                    compared.window_cosine_p25,
                    compared.window_cosine_median,
                    compared.window_cosine_p75,
                    compared.first_cosine_median,
                    compared.norm_ratio_median,
                    compared.bulk_cosine_median,
                    compared.bulk_choices,
                    compared.tail_cosine_median,
                    compared.tail_choices,
                }));
            }
        }
    }
    say(io, "geno_trainer: --gradient-probe: {s}", .{table.items});
    // A line per window.
    var lines: ArrayList(u8) = .empty;
    try lines.appendSlice(arena, "character,clip,first_decision,length,after_start,mean_tracking,lowest_tracking," ++
        "first_norm,window_norm,largest_ratio,objective,world_objective,world_first_norm,world_window_norm," ++
        "first_cosine,window_cosine\n");
    for (windows.items) |window| {
        var largest_ratio: f32 = 0;
        for (all_ratios[window.norms_at..][0..window.length]) |ratio| {
            largest_ratio = @max(largest_ratio, ratio);
        }
        const line_format: []const u8 =
            "{d},{d},{d},{d},{d},{d:.4},{d:.4},{e:.6},{e:.6},{d:.4},{d:.4},{d:.4},{e:.6},{e:.6},{d:.4},{d:.4}\n";
        try lines.appendSlice(arena, try allocPrint(arena, line_format, .{
            window.character,
            window.clip,
            window.first_decision,
            window.length,
            @intFromBool(window.afterReset()),
            window.mean_tracking,
            window.lowest_tracking,
            window.first_norm,
            window.window_norm,
            largest_ratio,
            window.objective,
            window.world_objective,
            window.world_first_norm,
            window.world_window_norm,
            window.first_cosine,
            window.window_cosine,
        }));
    }
    try writeWhole(arena, io, try pathIn(arena, folder, "gradient_probe.csv"), lines.items);
    try writeWhole(arena, io, try pathIn(arena, folder, "gradient_probe.txt"), table.items);
    const is_whole: bool = replays_failed == 0 and gradients_not_finite == 0;
    return if (is_whole) .finished else .failed;
}

/// THE SERVO's SECONDS TO A FAILURE on the training fleet (`ppo_track.secondsToFailure`; `runSuperTrack`), counted as
/// the learner counts itself: `servo_steps` decisions of every one of `character_count` characters under zero
/// actions, a step watched per character and a failure for each that fell - the training task's termination,
/// SuperMimic's fall (`lab.superTrackTrainingTask`). Null where none fell. It also puts real steps in the fleet before
/// the learner exists. Scratch from `gpa`, freed before the return.
fn servoSecondsToFailure(
    gpa: Allocator,
    fleet: *track.Fleet,
    character_count: usize,
    servo_steps: usize,
) !?f32 {
    const zero_actions: []f32 = try gpa.alloc(f32, character_count * fleet.action_width);
    defer gpa.free(zero_actions);
    @memset(zero_actions, 0.0);
    var servo_failures: u64 = 0;
    for (0..servo_steps) |_| {
        _ = fleet.step(zero_actions);
        for (fleet.failures) |is_lost| {
            if (is_lost) {
                servo_failures += 1;
            }
        }
    }
    // A fleet's step is a decision: the decisions watched, over the decisions a second.
    const decisions_per_second: f32 = 1.0 / fleet.decisionSeconds();
    const servo_decisions_watched: u64 = character_count * servo_steps;
    return ppo_track.secondsToFailure(servo_decisions_watched, servo_failures, decisions_per_second);
}

/// THE CHARACTERS PUT ON THE DEVICE (`lab.TrainingPhysics.device`; `runSuperTrack`), after the resume - the
/// simulator's clock is the learner's count of acting steps, which the state file restores. First what the teacher's
/// planners score and read by: the return's potential at the run's own clips' rates, where the run holds a get-up or
/// a walk (`potentialAtTheClipsRates`), and THE WAYS' CODE where they have ways to choose among - its four directions
/// on the body's own mirror of an action (`wayCodeDirectionsOf`). Then the simulator, made on the learner's own
/// device and written into `out_characters` - the run's, which owns it from there and frees it - and on it THE WAYS
/// BACK, where the teacher's planners choose them (`robotgpu_host.PlannerWays`): offered from the run's own clips -
/// the flow's get-ups, the database's takes and the kept rises among them - each read from a candidate's noise
/// along the code's directions, which the ways then own. A recipe the run cannot honour is said and refused
/// (`error.RunRefused`): a body with no mirror for the ways' code, a window longer than a planner's lookahead, ways
/// asked of clips that hold none. Memory: the characters with `gpa`, the caller's; every scratch freed before the
/// return.
fn putCharactersOnDevice(
    gpa: Allocator,
    io: Io,
    device: wgpu.DeviceHandle,
    queue: wgpu.QueueHandle,
    model: *const rbt.Model,
    fleet: *track.Fleet,
    learner: *SuperTrackLearner,
    settings: lab.SuperTrackLearner,
    progress: *const SuperTrackProgress,
    run_clips: *const RunClips,
    machine_share: *z.MachineShare,
    out_characters: *?DeviceCharacters,
) !void {
    var teacher: lab.Teacher = settings.teacher;
    const judged_labels: []const []const u8 = progress.clip_labels[0..progress.judged_clip_count];
    const way_clips: ?track.WayClips = wayClipsOf(judged_labels, progress.mirrored_clip_count);
    var way_code_directions: ?track.WayCodeDirections = null;
    defer if (way_code_directions) |*directions| {
        directions.deinit(gpa);
    };
    if (teacher.planners > 0) {
        // THE PLANNERS' BUDGET, as the recipe sets them: their lookaheads' share of the simulated decisions
        // (`lab.planningShareOf`), which the recipe's check has held within its budget.
        const recipe_share: f32 = lab.planningShareOf(teacher, settings.characters);
        const budget: lab.PlanningBudget = teacher.planning_budget;
        say(io, "geno_trainer: the planners' lookaheads take {d:.0}% of the simulated decisions (the budget " ++
            "{d:.0}% to {d:.0}%); their share of the rounds' time is said beside each progress line", .{
            100 * recipe_share,
            100 * budget.least,
            100 * budget.most,
        });
        if (way_clips) |ways| {
            const recipe_potential: rbt.ReturnPotential = teacher.planning.return_potential;
            teacher.planning.return_potential = try potentialAtTheClipsRates(gpa, io, fleet, ways, recipe_potential);
            const has_limb_stiffness: bool = settings.limb_stiffness;
            const built: track.WayCodeDirections = wayCodeDirectionsOf(gpa, model, has_limb_stiffness) catch |err| {
                // A body that has no such mirror is the run's own matter, known at its start.
                const is_the_bodys_own: bool = err == error.BodyHasNoMirrorImage or
                    err == error.JointAxisNotMirrored or
                    err == error.ActionTooPlainForACode;
                if (!is_the_bodys_own) {
                    return err;
                }
                say(io, "geno_trainer: refused: the body's action has no mirror ({s}) - a way's side is read " ++
                    "from a noise through it", .{@errorName(err)});
                return error.RunRefused;
            };
            say(io, "geno_trainer: the ways' code - four directions of the action's {d} numbers, the side's " ++
                "turned over by the body's mirror", .{built.width});
            way_code_directions = built;
        }
    }
    const simulator_started_ms: f64 = wgpu.nowMs();
    const characters: DeviceCharacters =
        DeviceCharacters.init(
            gpa,
            device,
            queue,
            fleet,
            learner,
            teacher,
            settings.keeps_newton_answers,
        ) catch |err| {
            if (err != error.WindowLongerThanLookahead) {
                return err;
            }
            say(io, "geno_trainer: learner.supertrack.window: longer than a planner's lookahead - a window of the " ++
                "candidates is drawn inside one lookahead", .{});
            return error.RunRefused;
        };
    const simulator_seconds: f64 = (wgpu.nowMs() - simulator_started_ms) / 1000;
    say(io, "geno_trainer: the simulator made - its tables, its buffers and its {d} kernels' pipelines - " ++
        "in {d:.1} s", .{ robotgpu.kernels.len, simulator_seconds });
    out_characters.* = characters;
    const on_device: *DeviceCharacters = &out_characters.*.?;
    on_device.simulator.pipe.shareMachine(machine_share);
    if (teacher.ways and teacher.planners > 0) {
        var ways_clips: track.WayClips = way_clips orelse {
            say(io, "geno_trainer: refused: learner.supertrack.teacher.ways - the run's clips hold no get-up, walk " ++
                "or run to make a way of", .{});
            return error.RunRefused;
        };
        // The flow's get-ups baked as ways, the run's last clips: what the rule may rise by (`teacher.rise_from`).
        // The get-up database's takes before them, where the run tracks them: motion capture the rule rises by as it
        // rises by the motion's get-up. The kept rises between the two: what bodies really did, risen by beside the
        // motion capture.
        var getup_indices: [lab.FlowReference.most_rollouts]usize = undefined;
        ways_clips.flow_rises = run_clips.getUpIndices(&getup_indices);
        var database_indices: [lab.ClipVariants.most_sides * lab.GetUpDatabase.most_takes]usize = undefined;
        ways_clips.database_rises = run_clips.databaseIndices(&database_indices);
        var kept_indices: [lab.ClipVariants.most_sides * lab.KeptRises.most_rises]usize = undefined;
        ways_clips.kept_rises = run_clips.keptRiseIndices(&kept_indices);
        const rule: track.WayRule = .{ .rise_from = teacher.rise_from };
        const planning: *const robotgpu_host.Planning = &on_device.planning.?;
        const world_count: u32 = on_device.simulator.counts.world_count;
        const directions: track.WayCodeDirections = way_code_directions.?;
        const replans: track.WayReplans = teacher.way_replans;
        const planner_ways: robotgpu_host.PlannerWays =
            try .init(gpa, fleet, ways_clips, directions, planning, world_count, replans, rule);
        on_device.ways = planner_ways;
        way_code_directions = null;
        say(io, "geno_trainer: the ways back - a planner coming back gives each candidate a way of the run's " ++
            "clips, read from its noise, and lives its best whole; the rule rises by {s} ({d} of the flow's " ++
            "get-ups, {d} of the get-up database's clips, {d} kept rises)", .{
            @tagName(teacher.rise_from),
            ways_clips.flow_rises.len,
            ways_clips.database_rises.len,
            ways_clips.kept_rises.len,
        });
    }
    const simulator: *const robotgpu_host.Sim = &on_device.simulator;
    say(io, "geno_trainer: the characters are simulated on the device - {d} worlds, {d} curriculum bins", .{
        simulator.counts.world_count,
        simulator.counts.curriculum_bin_total,
    });
    if (teacher.planners > 0) {
        const candidate_count: u32 = teacher.planners * teacher.planning.candidates_per_planner;
        say(io, "geno_trainer: the teacher - {d} planners among the characters, {d} candidates before them, a " ++
            "replan every {d} decisions over {d}", .{
            teacher.planners,
            candidate_count,
            teacher.planning.replan_interval,
            simulator.counts.plan_horizon,
        });
    }
    // The student's lane, where the run has one: which worlds are commanded by pose, and so follow no plan.
    const pose_worlds: rbt.PoseCommandWorlds = simulator.pipe.params.options.poseCommandWorlds();
    if (pose_worlds.count > 0) {
        say(io, "geno_trainer: the student's lane - {d} characters commanded by pose, worlds {d} to {d}; the " ++
            "planners are other characters", .{
            pose_worlds.count,
            pose_worlds.first,
            pose_worlds.first + pose_worlds.count - 1,
        });
    }
}

/// THE RUN's FIRST LINES, before its first round (`runSuperTrack`): what the world model's output is, where it is not
/// the change - a run's first lines tell an ablation's arms apart; how much of each kernel buffer the learner fills,
/// so that a run near a limit is seen at its start, before it grows; the device's own envelope beside it - the most
/// one buffer may bind, its memory, and the share the run's buffers take of it, the networks' and the simulator's
/// where the characters live there (`has_device_characters`), made whole at this build's sizes whatever the run
/// fills; the clips by kind; and the run itself.
fn sayRunAtStart(
    io: Io,
    folder: []const u8,
    run: lab.GenoRun,
    settings: lab.SuperTrackLearner,
    learner: *const SuperTrackLearner,
    has_device_characters: bool,
    run_clips: *const RunClips,
    machine_share: *const z.MachineShare,
) void {
    switch (settings.world_output) {
        .change => {},
        .projected_state => say(io, "geno_trainer: the world model says a projected state, {d} decisions on - each " ++
            "step 1/{d} of the way to it", .{ settings.projection_steps, settings.projection_steps }),
        .projected_at_own_pace => say(io, "geno_trainer: the world model says a projected state, each feature at " ++
            "its own pace - its typical change over its spread", .{}),
    }
    const used: @FieldType(SuperTrackLearner, "buffers_used") = learner.buffers_used;
    const acts_share: f32 = _f32(used.acts_floats) / _f32(zn_mlp.acts_len);
    const dacts_share: f32 = _f32(used.dacts_floats) / _f32(zn_mlp.dacts_len);
    const params_share: f32 = _f32(used.params_floats) / _f32(zn_mlp.config.max);
    const ring_share: f32 = _f32(used.ring_floats) / _f32(zn_mlp.ring_len);
    say(io, "geno_trainer: buffers used - activations {d:.0}%, their gradients {d:.0}%, parameters {d:.0}%, " ++
        "the replay's ring {d:.0}%", .{
        100 * acts_share,
        100 * dacts_share,
        100 * params_share,
        100 * ring_share,
    });
    const capabilities: vulkan_host.ComputeCapabilities = wgpu.computeCapabilities();
    const megabyte: f32 = 1024 * 1024;
    const binding_megabytes: f32 = _f32(capabilities.max_storage_binding_bytes) / megabyte;
    const device_megabytes: f32 = _f32(capabilities.device_local_bytes) / megabyte;
    const activations_megabytes: f32 = _f32(zn_mlp.acts_len) * @sizeOf(f32) / megabyte;
    const ring_megabytes: f32 = _f32(zn_mlp.ring_len) * @sizeOf(f32) / megabyte;
    say(io, "geno_trainer: the device binds {d:.0} MB in one buffer and holds {d:.0} MB; the activations take " ++
        "{d:.0} MB, the replay's ring {d:.0} MB", .{
        binding_megabytes,
        device_megabytes,
        activations_megabytes,
        ring_megabytes,
    });
    const networks_megabytes: f32 = _f32(@sizeOf(zn_mlp.Buffers)) / megabyte;
    const simulator_bytes: usize = if (has_device_characters) @sizeOf(robotgpu.Buffers) else 0;
    const buffers_megabytes: f32 = networks_megabytes + _f32(simulator_bytes) / megabyte;
    const memory_share: f32 = buffers_megabytes / @max(device_megabytes, 1);
    say(io, "geno_trainer: the run's buffers take {d:.0} MB of the device's memory, {d:.0}% of it", .{
        buffers_megabytes,
        100 * memory_share,
    });
    if (memory_share > machine_share.share) {
        say(io, "geno_trainer: that is more than the machine's share, {d:.0}% - the buffers' sizes are this " ++
            "build's (`zn_mlp_sizes_trainer.zig`, `robotgpu_sizes.zig`)", .{100 * machine_share.share});
    }
    say(io, "geno_trainer: {d} clips, {d} judged, {d} mirror images, {d} flow rollouts, {d} of the get-up database, " ++
        "{d} flow get-ups and {d} live get-up slots, {d} frames in all - the characters start on the clips from " ++
        "clip {d}", .{
        run_clips.clips.len,
        run_clips.judged_count,
        run_clips.mirrored_count,
        run_clips.flow_count,
        run_clips.database_count,
        run_clips.getup_count,
        run_clips.slot_count,
        run_clips.frameCount(),
        run_clips.firstTrainedClip(),
    });
    say(io, "geno_trainer: SuperTrack on the {s} in {s}, {d} characters", .{
        run.task.motion.label(),
        folder,
        settings.characters,
    });
}

// -------------------------------------------------------------------------------------------------------------------
// DYNAFLOW+ IN SUPERTRACK's PLACE (dynaflow_plan.md DF8; `z.robot_dynaflow_trainer`): a SuperTrack recipe whose
// `dynaflow` switch is on trains the chunk learner on its fleet - the run's clips, characters, task, restarts and
// threads made as SuperTrack's are (`runSuperTrack`, up to the learner) - judged as N4a is judged, its lines and its
// judge.csv in N4a's form, SuperMimic's success read from that file by the same rule.
// -------------------------------------------------------------------------------------------------------------------

/// ONE CLIP's JUDGEMENT SAID AND KEPT, as N4a's are (`judgeSuperTrackSnapshot`): its starts' line - the falls, and the
/// reference lost by Geno's own limits beside them - and its whole clip's, SuperMimic's evaluation and BlinkMimic's
/// measures; both appended to the judge's log at `iteration` (`lab.JudgeLog`), the whole one labelled "<clip>/whole".
fn sayDynaFlowJudgement(
    gpa: Allocator,
    io: Io,
    judgements: *ArrayList(u8),
    iteration: u64,
    training_minutes: f32,
    clip_label: []const u8,
    judged: dynaflow_trainer.ClipJudgement,
) !void {
    const judgement: track.Judgement = judged.starts;
    const whole: track.Judgement = judged.whole;
    var whole_label_buffer: [80]u8 = undefined;
    const whole_label: []const u8 = try bufPrint(&whole_label_buffer, "{s}/whole", .{clip_label});
    try lab.JudgeLog.appendLine(gpa, judgements, iteration, iteration, training_minutes, clip_label, judgement);
    try lab.JudgeLog.appendLine(gpa, judgements, iteration, iteration, training_minutes, whole_label, whole);
    const error_seconds: f32 = judgement.meanTimeToFailureError() orelse 0;
    say(io, "judged at iteration {d}, {s}: falls every {d:.2} s (standard error {d:.2} s), {d} of {d} starts;" ++
        " loses the reference every {d:.2} s, {d} of {d}", .{
        iteration,
        clip_label,
        judgement.meanTimeToFailure(),
        error_seconds,
        judgement.failures,
        judgement.starts,
        judgement.meanTimeToReferenceLoss(),
        judgement.reference_losses,
        judgement.starts,
    });
    const quality: track.QualitySums = whole.quality;
    const completed: []const u8 = if (judged.isCompleted()) "completed" else "fell";
    say(io, "judged at iteration {d}, {s} whole: {s}, normalised return {d:.3}; bodies {d:.2} cm and {d:.2} deg," ++
        " joints {d:.2} deg, foot slip {d:.2} cm/s (the reference's {d:.2}), contact {d:.3}, depth {d:.3} mm", .{
        iteration,
        clip_label,
        completed,
        whole.superMimicNormalisedReturn(geno.tracking_task.super_mimic),
        quality.bodyPositionCm(),
        quality.bodyRotationDegrees(),
        quality.jointDegrees(),
        quality.footSlipCmPerSecond(),
        quality.referenceFootSlipCmPerSecond(),
        quality.contactAgreement(),
        quality.penetrationMm(),
    });
}

/// EVERY JUDGED CLIP JUDGED AT `iteration` - the policy's, or with `servo` the servo alone at iteration 0, N4a's
/// baseline - said and kept (`sayDynaFlowJudgement`), the judge's log written to the folder's judge.csv. Memory: the
/// judge's scratch in an arena of its own, freed before the return.
fn judgeDynaFlow(
    gpa: Allocator,
    io: Io,
    folder: []const u8,
    dynaflow_run: *DynaFlowRun,
    run_clips: *const RunClips,
    starts_seconds: f32,
    judgements: *ArrayList(u8),
    probe: track.RecoveryProbe,
    recoveries: *ArrayList(u8),
    iteration: u64,
    training_minutes: f32,
    servo: bool,
) !void {
    var arena_state: ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    const judged_clips: []const *const dance.Clip = run_clips.clips[0..run_clips.judged_count];
    const judged_labels: []const []const u8 = run_clips.labels[0..run_clips.judged_count];
    for (judged_clips, judged_labels) |clip, clip_label| {
        // A start every `starts_seconds` of the clip (`lab.JudgeSchedule`), in its own frames: a frame apart at least.
        const frames_between_starts: f32 = @max(starts_seconds / clip.frame_time, 1);
        const start_spacing: usize = @round(frames_between_starts);
        const judged: dynaflow_trainer.ClipJudgement = if (servo)
            try dynaflow_run.judgeServo(gpa, arena, clip, start_spacing)
        else
            try dynaflow_run.judgeClip(gpa, arena, clip, start_spacing);
        try sayDynaFlowJudgement(gpa, io, judgements, iteration, training_minutes, clip_label, judged);
        // The policy just judged, pushed, where the controls ask for the probe (`lab.GenoControls.probe`): from the
        // judge's starts, its lines in recovery.csv and said as N4a's are (`probeAndRecord`).
        if (!servo and probe.speeds.len > 0) {
            const starts: []usize = try track.evenStarts(arena, clip, start_spacing);
            const probe_actor: track.Actor = try dynaflow_run.probeActor(gpa, arena, clip, starts.len);
            const probed: ProbedController = .{
                .learner_actor = .{ .actor = probe_actor, .fleet_options = dynaflow_run.judge_options },
            };
            const probe_starts: lab.PolicyJudgeSettings = .{ .starts = starts };
            try probeAndRecord(
                gpa,
                arena,
                io,
                folder,
                dynaflow_run.model,
                dynaflow_run.judge_options.body_names,
                clip,
                clip_label,
                probed,
                probe_starts,
                probe,
                recoveries,
                .recoveries,
                iteration,
                training_minutes,
            );
        }
    }
    const judgements_path: []const u8 = try runFilePath(arena, folder, .judgements);
    try writeWhole(arena, io, judgements_path, judgements.items);
}

/// THE RUN's POLICY AS A FILE (`robot_dynaflow_trainer.policy_file_name`): what another run starts from, and with where
/// the run stands, what this run carries on from (`carryDynaFlowOn`). Written at every judgement, and between them
/// every `save_minutes` of training: the most work a run cut short can lose. At a judgement it is written LAST, after
/// the judge's log, the probes' and generation's: a process ended before it leaves rows past the file's round, which
/// the carried-on run drops (`appendJudgementsThrough`, `lab.appendRowsThrough`) and makes again.
///
/// WHERE `is_kept`, A COPY UNDER ITS ROUND STAYS BESIDE IT (`chunk_policy_round_<iteration>.znet`; 24 MB at 1,024
/// wide): at every judgement, and every `checkpoint_every_iterations`. A night that goes wrong late still holds its
/// best policy; any of them can be judged again (`--judge-saved --policy=`), and a mean of several made. Not the one
/// before the first round.
/// Memory: the file's bytes in an arena of `gpa`, freed before the return.
fn saveChunkPolicyFile(
    gpa: Allocator,
    io: Io,
    folder: []const u8,
    dynaflow_run: *DynaFlowRun,
    iteration: u64,
    training_minutes: f32,
    is_kept: bool,
) !void {
    var arena_state: ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    const policy_bytes: []u8 = try dynaflow_run.encodePolicy(arena, training_minutes);
    if (is_kept and iteration > 0) {
        const kept_name: []const u8 = try allocPrint(arena, "chunk_policy_round_{d}.znet", .{iteration});
        try writeWhole(arena, io, try pathIn(arena, folder, kept_name), policy_bytes);
    }
    const policy_path: []const u8 = try pathIn(arena, folder, dynaflow_trainer.policy_file_name);
    try writeWhole(arena, io, policy_path, policy_bytes);
}

/// WHAT G2's KEPT ROLLOUTS ARE WRITTEN WITH, TO BE WATCHED (`writeG2Captures`): the copy turned around
/// (`geno.takeOfRagdollPoses`) - Geno's bind pose and the copier of Geno's robot from it, and the minute's dance take,
/// whose skeleton the captures are laid on and whose first frame poses the joints no body carries (`bind_capture`; the
/// copier reads its joints' names alone). Built once a run; `deinit` frees it.
const G2Captures = struct {
    bind: geno.Posed,
    take: z.character_flow.Take,
    bind_capture: codecs.bvh.Data,
    copier: geno.Copier,

    fn init(gpa: Allocator, imported: *const rmj.Imported) !G2Captures {
        var bind: geno.Posed = try geno.readPose(gpa, geno.bind_bvh);
        errdefer bind.deinit(gpa);
        var take: z.character_flow.Take = try readMinuteTake(gpa, 0);
        errdefer take.deinit(gpa);
        var bind_capture: codecs.bvh.Data = try z.character_flow.captureOfTake(gpa, take);
        errdefer bind_capture.deinit();
        const copier: geno.Copier = try .init(gpa, imported, bind, bind_capture);
        const captures: G2Captures = .{
            .bind = bind,
            .take = take,
            .bind_capture = bind_capture,
            .copier = copier,
        };
        return captures;
    }

    fn deinit(captures: *G2Captures, gpa: Allocator) void {
        captures.copier.deinit(gpa);
        captures.bind_capture.deinit();
        captures.take.deinit(gpa);
        captures.bind.deinit(gpa);
    }
};

/// KEPT ROLLOUTS WRITTEN TO BE WATCHED (`dynaflow_trainer.GenerationRollouts.kept`, `GetUpRollouts.kept`),
/// `frame_seconds` apart, `coordinate_count` numbers a frame: each as a clip of Geno's
/// robot - its own positions, a frame a decision, which the pages play (`g2_<play>_NN.zclip`) - and as a capture on the
/// takes' skeleton, the copy turned around (`G2Captures`; `g2_<play>_NN.bvh`, to open in any viewer), into `folder`:
/// a judgement's over the one before. Memory: `gpa`'s, freed before the return.
fn writeG2Captures(
    gpa: Allocator,
    io: Io,
    folder: []const u8,
    captures: *const G2Captures,
    play_name: []const u8,
    kept_rollouts: []const dynaflow_trainer.KeptRollout,
    frame_seconds: f32,
    coordinate_count: usize,
) !void {
    for (kept_rollouts, 0..) |kept, index| {
        const frame_count: usize = kept.frame_count;
        const positions: []const f32 = kept.positions[0 .. frame_count * coordinate_count];
        // The clip: the robot's own positions, no IK behind them - every residual 0.
        var clip: dance.Clip = clip: {
            const targets: []f32 = try gpa.dupe(f32, positions);
            errdefer gpa.free(targets);
            const residual: []f32 = try gpa.alloc(f32, frame_count);
            errdefer gpa.free(residual);
            const residual_body: []u32 = try gpa.alloc(u32, frame_count);
            @memset(residual, 0);
            @memset(residual_body, 0);
            break :clip .{
                .gpa = gpa,
                .frame_count = frame_count,
                .frame_time = frame_seconds,
                .nq = coordinate_count,
                .targets = targets,
                .residual = residual,
                .residual_body = residual_body,
            };
        };
        defer clip.deinit();
        const clip_bytes: []u8 = try clip.toBytes(gpa);
        defer gpa.free(clip_bytes);
        var name_buffer: [64]u8 = undefined;
        const clip_name: []const u8 = try bufPrint(&name_buffer, "g2_{s}_{d:0>2}.zclip", .{ play_name, index });
        const clip_path: []const u8 = try pathIn(gpa, folder, clip_name);
        defer gpa.free(clip_path);
        try writeWhole(gpa, io, clip_path, clip_bytes);
        // The capture: the robot's positions read back onto the takes' skeleton.
        var take: z.character_flow.Take = try geno.takeOfRagdollPoses(
            gpa,
            captures.copier,
            captures.bind_capture,
            captures.take.skeleton,
            positions,
            coordinate_count,
            frame_seconds,
        );
        defer take.deinit(gpa);
        var capture: codecs.bvh.Data = try z.character_flow.captureOfTake(gpa, take);
        defer capture.deinit();
        const capture_text: []u8 = try codecs.bvh.encode(gpa, capture);
        defer gpa.free(capture_text);
        const capture_name: []const u8 = try bufPrint(&name_buffer, "g2_{s}_{d:0>2}.bvh", .{ play_name, index });
        const capture_path: []const u8 = try pathIn(gpa, folder, capture_name);
        defer gpa.free(capture_path);
        try writeWhole(gpa, io, capture_path, capture_text);
    }
}

/// GET-UPS FROM NOISE SAID (robotgpu_plan.md v9's 4.8, GU1 and GU3's first item; `judgeDynaFlowGeneration`,
/// `judgeSavedDynaFlow`): `rollouts` noises at once, free, each watched whole - from one lying pose of the judged clips
/// (`Run.judgeGetUps`), or each from its own limp fall where `from_falls` (`Run.judgeGetUpsFromFalls`) - how many
/// stood, how soon, how far apart, their poses' coverage - in a line, at `iteration`; its kept rollouts written to be
/// watched where `captures` is given (`writeG2Captures`, `g2_getup_NN` or `g2_fallen_NN`), into `captures_folder`.
/// Memory: the judge's scratch in `arena`.
fn sayGetUps(
    gpa: Allocator,
    io: Io,
    arena: Allocator,
    dynaflow_run: *DynaFlowRun,
    run_clips: *const RunClips,
    rollouts: u32,
    from_falls: bool,
    iteration: u64,
    captures: ?*const G2Captures,
    captures_folder: []const u8,
) !void {
    const judged_clips: []const *const dance.Clip = run_clips.clips[0..run_clips.judged_count];
    const judged: ?dynaflow_trainer.GetUpRollouts = if (from_falls)
        try dynaflow_run.judgeGetUpsFromFalls(gpa, arena, judged_clips, rollouts)
    else
        try dynaflow_run.judgeGetUps(gpa, arena, judged_clips, rollouts);
    const getups: dynaflow_trainer.GetUpRollouts = judged orelse {
        if (from_falls) {
            say(io, "judged at iteration {d}: the task names no head, or the first judged clip never stands - no " ++
                "limp fall to get up from", .{iteration});
        } else {
            say(io, "judged at iteration {d}: the task names no head - no get-up from noise", .{iteration});
        }
        return;
    };
    if (!getups.found_lying) {
        const search = getups.search;
        say(io, "judged at iteration {d}: no judged clip lies down - its lowest head {d:.2} of its highest, the " ++
            "probe's lying under {d:.2} - no get-up from noise; the first clip's {d} frames: its root from {d:.3} " ++
            "to {d:.3} m, its head from {d:.3} to {d:.3} m", .{
            iteration,
            getups.lowest_share,
            dynaflow_trainer.getup_probe.lying_share,
            search.first_frames,
            search.first_root_low,
            search.first_root_high,
            search.first_head_low,
            search.first_head_high,
        });
        return;
    }
    if (captures) |written_with| {
        const play_name: []const u8 = if (getups.from_falls) "fallen" else "getup";
        try writeG2Captures(
            gpa,
            io,
            captures_folder,
            written_with,
            play_name,
            getups.kept,
            getups.frame_seconds,
            getups.coordinate_count,
        );
    }
    const coverage_said: f64 = if (getups.coverage) |reached| reached.coverage else -1;
    const density_said: f64 = if (getups.coverage) |reached| reached.density else -1;
    const start_label: []const u8 = run_clips.labels[getups.start_clip];
    const probe_said: []const u8 = if (getups.from_falls) "GET-UPS FROM LIMP FALLS" else "GET-UPS FROM NOISE";
    const start_said: []const u8 = if (getups.from_falls)
        try allocPrint(arena, "each from its own limp fall off the {s}'s standing frames", .{start_label})
    else
        try allocPrint(arena, "from lying - {s}'s frame {d}", .{ start_label, getups.start_frame });
    const played: dynaflow_learner.ActorSettings = dynaflow_run.playedSettings(dynaflow_run.recipe.rise_steps);
    say(io, "judged at iteration {d}, {s} ({d} noises, free, {d} step(s) from {d:.2} of the noise, {s}, watched " ++
        "{d:.0} s whole): {d} of {d} " ++
        "stood ({d:.0}%), in {d:.1} s on average (spread {d:.1} s), {d:.2} m apart where they stood; coverage " ++
        "{d:.3}, density {d:.3} against the {d} clips' poses", .{
        iteration,
        probe_said,
        getups.rollouts,
        played.sampler.steps,
        played.noise_share,
        start_said,
        getups.watched_seconds,
        getups.stood,
        getups.rollouts,
        100 * _f64(getups.stood) / _f64(@max(getups.rollouts, 1)),
        getups.mean_seconds_to_stand,
        getups.spread_seconds_to_stand,
        getups.stood_places_apart,
        coverage_said,
        density_said,
        judged_clips.len,
    });
    if (getups.ended_early > 0) {
        say(io, "judged at iteration {d}: of those, {d} ended before the watch's end ({d} lost - a body whose " ++
            "numbers broke - {d} at the clip's end), the first at {d:.1} s", .{
            iteration,
            getups.ended_early,
            getups.ended_lost,
            getups.ended_at_clip_end,
            getups.first_end_seconds,
        });
    }
}

/// G2's ROLLOUTS SAID (robotgpu_plan.md v9's B4b in the paper's protocol, 4.4's P1; `judgeDynaFlowGeneration`,
/// `judgeSavedDynaFlow`): `rollouts` noises at once from one standing pose, free, the reference held, their poses
/// against the judged clips' pooled (`Run.judgeGenerationRollouts`) - in five Euler steps, in one, each pushed, and in
/// the shortcut's jumps where the recipe asks (`Recipe.generation_jumps`) - a line a play; then G2's three numbers
/// (`G2Reading`), in G2's words, at `iteration`. Each play's kept rollouts written to be watched where `captures` is
/// given (`writeG2Captures`), into `captures_folder`; else nothing written. Memory: the judge's scratch in `arena`.
fn sayG2Rollouts(
    gpa: Allocator,
    io: Io,
    arena: Allocator,
    dynaflow_run: *DynaFlowRun,
    run_clips: *const RunClips,
    rollouts: u32,
    iteration: u64,
    captures: ?*const G2Captures,
    captures_folder: []const u8,
) !void {
    const judged_clips: []const *const dance.Clip = run_clips.clips[0..run_clips.judged_count];
    const first_label: []const u8 = run_clips.labels[0];
    var g2: dynaflow_trainer.G2Reading = .{};
    // G2's plays (B4b): its own five Euler steps, the one step its coverage is read against, the steps he is played in
    // pushed (`Recipe.play_steps`) - and, where the recipe asks (DF13), the steps told their sizes, the shortcut's.
    const RolloutPlay = dynaflow_trainer.RolloutPlay;
    const in_jumps: RolloutPlay = .{ .steps = dynaflow_run.recipe.generation_jumps, .tells_jump = true };
    const plays = [_]RolloutPlay{ .five_steps, .one_step, .pushedIn(dynaflow_run.recipe.play_steps), in_jumps };
    const judged_plays: []const RolloutPlay = if (in_jumps.steps > 0) &plays else plays[0..3];
    for (judged_plays) |play| {
        const judged_rollouts: ?dynaflow_trainer.GenerationRollouts =
            try dynaflow_run.judgeGenerationRollouts(gpa, arena, judged_clips, rollouts, play);
        const many: dynaflow_trainer.GenerationRollouts = judged_rollouts orelse {
            say(io, "judged at iteration {d}: {s}'s reference never stands - no rollout", .{ iteration, first_label });
            return;
        };
        g2.add(play, many);
        if (captures) |written_with| {
            const plural: []const u8 = if (play.steps == 1) "" else "s";
            const told_name: []const u8 = if (play.tells_jump) "_told" else "";
            const pushed_name: []const u8 = if (play.pushed) "_pushed" else "";
            const play_name: []const u8 =
                try allocPrint(arena, "{d}_step{s}{s}{s}", .{ play.steps, plural, told_name, pushed_name });
            try writeG2Captures(
                gpa,
                io,
                captures_folder,
                written_with,
                play_name,
                many.kept,
                many.frame_seconds,
                many.coordinate_count,
            );
        }
        const coverage_said: f64 = if (many.coverage) |reached| reached.coverage else -1;
        const density_said: f64 = if (many.coverage) |reached| reached.density else -1;
        const told: []const u8 = if (play.tells_jump) ", told their sizes" else "";
        const pushed: []const u8 = if (play.pushed) ", each pushed" else "";
        say(io, "judged at iteration {d}, generated from {d} noises (free, from standing - {s}'s frame {d}, {d} " ++
            "step(s) from {d:.2} of the noise{s}{s}): {d} of {d} never fell in {d:.0} s ({d:.0}%), {d:.2} s on " ++
            "their feet on average; coverage {d:.3}, density {d:.3} against the {d} clips' poses", .{
            iteration,
            many.rollouts,
            first_label,
            many.start_frame,
            play.steps,
            dynaflow_run.playedSettings(play.steps).noise_share,
            told,
            pushed,
            many.rollouts - many.fell,
            many.rollouts,
            many.watched_seconds,
            100 * many.neverFellShare(),
            many.meanSecondsUp(),
            coverage_said,
            density_said,
            judged_clips.len,
        });
    }
    // G2's three numbers, in G2's words (-1: none read).
    const probe: dynaflow_trainer.G2Probe = dynaflow_trainer.g2_probe;
    const never_fell_share: f32 = g2.neverFellShare() orelse -1;
    const stayed_up_share: f32 = g2.stayedUpShare() orelse -1;
    say(io, "G2 at iteration {d}: {d} of {d} rollouts never fell in {d:.0} s ({d:.0}%, G2 asks 90%); their " ++
        "coverage {d:.2} times the one-step sampler's (G2 asks 2); {d} of {d} stayed up under a {d:.0} m/s push " ++
        "at {d:.0} s ({d:.0}%, G2 asks 80%)", .{
        iteration,
        g2.never_fell,
        g2.rollouts,
        probe.watch_seconds,
        100 * never_fell_share,
        g2.coverageRatio() orelse -1,
        g2.stayed_up,
        g2.pushed,
        probe.push_speed,
        probe.push_at_seconds,
        100 * stayed_up_share,
    });
}

/// THE STEERING JUDGED (`robot_dynaflow_trainer.Recipe.steering_rollouts`; `Run.judgeSteering`) at `iteration`, once at
/// a walk and once at a run: a line each - how many of `rollouts` fell, then leg by leg how fast they went the way they
/// were sent, how fast across it, and how far from it they faced. Memory: `arena`'s.
fn saySteering(
    gpa: Allocator,
    io: Io,
    arena: Allocator,
    dynaflow_run: *DynaFlowRun,
    judged_clips: []const *const dance.Clip,
    rollouts: u32,
    iteration: u64,
) !void {
    const gaits = [_]struct { name: []const u8, speed: f32 }{
        .{ .name = "WALKED", .speed = 1.2 },
        .{ .name = "RAN", .speed = 2.5 },
    };
    for (gaits) |gait| {
        const judged: ?dynaflow_trainer.SteeringReading =
            try dynaflow_run.judgeSteering(gpa, arena, judged_clips, rollouts, gait.speed);
        const steering: dynaflow_trainer.SteeringReading = judged orelse {
            say(io, "judged at iteration {d}: the first judged clip never stands - nobody to steer", .{iteration});
            return;
        };
        const leg_names = [_][]const u8{ "straight", "left", "right", "about", "stop" };
        var legs: Io.Writer.Allocating = .init(arena);
        for (steering.legs, leg_names) |leg, leg_name| {
            try legs.writer.print("; {s} {d:.2} m/s, across {d:.2}, facing {d:.0} deg off", .{
                leg_name,
                leg.along(),
                leg.across(),
                leg.turnedAwayDeg(),
            });
        }
        const played: dynaflow_learner.ActorSettings = dynaflow_run.playedSettings(dynaflow_run.recipe.play_steps);
        say(io, "judged at iteration {d}, STEERED FROM NOISE in {d} step(s) from {d:.2} of it, {s} at {d:.1} m/s " ++
            "asked: {d} of {d} fell, {d:.2} s on their feet on average{s}", .{
            iteration,
            played.sampler.steps,
            played.noise_share,
            gait.name,
            steering.speed,
            steering.fell,
            steering.rollouts,
            steering.seconds_up,
            legs.written(),
        });
    }
}

/// EVERY CLIP OF A RUN's FRAMES' STYLES (`dynaflow.OrderBook`), by its label: a dance dances, a walk, a run or a sprint
/// travels, and a take that falls and gets up is labelled frame by frame from its head's height
/// (`dynaflow.floorStylesInto`). Each clip's shares said. Memory: `arena`'s, for as long as the run reads orders.
fn clipStyles(
    arena: Allocator,
    io: Io,
    model: *rbt.Model,
    run_clips: *const RunClips,
    options: track.Fleet.Options,
) !dynaflow.OrderBook {
    const Style: type = dynaflow.Style;
    const styles: [][]const Style = try arena.alloc([]const Style, run_clips.clips.len);
    var seconds: std.EnumArray(Style, f32) = .initFill(0);
    for (run_clips.clips, run_clips.labels, styles) |clip, label, *kept| {
        const labels: []Style = try arena.alloc(Style, clip.frame_count);
        const falls_and_rises: bool = startsWith(u8, label, "fallAndGetUp") or startsWith(u8, label, "get-up");
        if (falls_and_rises) {
            const heights: []const f32 = try track.referenceHeadHeights(arena, model, clip, options) orelse
                return error.TheTaskNamesNoHead;
            dynaflow.floorStylesInto(.{}, heights, clip.frame_time, labels);
        } else {
            const dances: bool = startsWith(u8, label, "dance");
            @memset(labels, if (dances) .dance else .travel);
        }
        for (labels) |style| {
            seconds.getPtr(style).* += clip.frame_time;
        }
        kept.* = labels;
    }
    say(io, "geno_trainer: the clips' styles, for the orders - dance {d:.1} min, travel {d:.1}, rise {d:.1}, the " ++
        "floor {d:.1}, over {d} clips", .{
        seconds.get(.dance) / 60,
        seconds.get(.travel) / 60,
        seconds.get(.rise) / 60,
        seconds.get(.floor) / 60,
        run_clips.clips.len,
    });
    return .{ .clips = run_clips.clips, .styles = styles };
}

/// WHAT WAS ASKED AT EVERY FRAME OF A RUN's CLIPS (`dynaflow.InputBook`): of a stream's slot, what its player asked -
/// written again with its frames; of any other clip, where its own body goes, dancing where its label says so. Memory:
/// `arena`'s, for as long as the run reads the input.
fn clipInputs(
    arena: Allocator,
    run_clips: *const RunClips,
    run_stream: ?*const RunStream,
    fleet: *const track.Fleet,
) !dynaflow.InputBook {
    const inputs: [][]const CharacterInput = try arena.alloc([]const CharacterInput, run_clips.clips.len);
    for (run_clips.clips, run_clips.labels, inputs, 0..) |clip, label, *asked, clip_index| {
        const slot: ?usize = if (run_stream != null and clip_index >= run_clips.firstTrainedClip())
            clip_index - run_clips.firstTrainedClip()
        else
            null;
        if (slot) |character| {
            const stream: *const robot_stream.Stream = run_stream.?.stream;
            const is_its_slot: bool = character < stream.followed.len and clip == &stream.followed[character];
            assertf(is_its_slot, @src(), "clip {d} is not slot {d} of the stream", .{ clip_index, character });
            asked.* = stream.inputs[character];
        } else {
            const dances: bool = startsWith(u8, label, "dance");
            asked.* = try dynaflow.inputsOfClip(arena, fleet, clip, if (dances) .dance else .move);
        }
    }
    return .{ .clips = run_clips.clips, .inputs = inputs };
}

/// Whether a recipe asks for rollouts from noise (`sayRecipeRollouts`).
fn asksForRollouts(recipe: *const dynaflow_trainer.Recipe) bool {
    const counts = [_]u32{
        recipe.generation_rollouts,
        recipe.getup_rollouts,
        recipe.getup_fall_rollouts,
        recipe.steering_rollouts,
    };
    return for (counts) |count| {
        if (count > 0) {
            break true;
        }
    } else false;
}

/// THE ROLLOUTS FROM NOISE A RECIPE ASKS FOR, each kind said at `iteration`: G2's, dancing free and shoved
/// (`sayG2Rollouts`, `Recipe.generation_rollouts`); the get-ups from lying and from limp falls (`sayGetUps`); the
/// steering (`saySteering`). A run judges itself by these, and `--judge-saved` reads a policy that takes orders by the
/// same (`judgeSavedDynaFlow`) - so that two sets of lines differ by what differs between two recipes. Memory: the
/// judge's scratch in `arena`.
fn sayRecipeRollouts(
    gpa: Allocator,
    io: Io,
    arena: Allocator,
    dynaflow_run: *DynaFlowRun,
    run_clips: *const RunClips,
    iteration: u64,
    captures: ?*const G2Captures,
    folder: []const u8,
) !void {
    const recipe: *const dynaflow_trainer.Recipe = &dynaflow_run.recipe;
    const freely: u32 = recipe.generation_rollouts;
    if (freely > 0) {
        try sayG2Rollouts(gpa, io, arena, dynaflow_run, run_clips, freely, iteration, captures, folder);
    }
    const from_lying: u32 = recipe.getup_rollouts;
    if (from_lying > 0) {
        try sayGetUps(gpa, io, arena, dynaflow_run, run_clips, from_lying, false, iteration, captures, folder);
    }
    const from_falls: u32 = recipe.getup_fall_rollouts;
    if (from_falls > 0) {
        try sayGetUps(gpa, io, arena, dynaflow_run, run_clips, from_falls, true, iteration, captures, folder);
    }
    if (recipe.steering_rollouts > 0) {
        const judged_clips: []const *const dance.Clip = run_clips.clips[0..run_clips.judged_count];
        try saySteering(gpa, io, arena, dynaflow_run, judged_clips, recipe.steering_rollouts, iteration);
    }
}

/// GENERATION JUDGED (`robot_dynaflow_trainer.Recipe.judge_generation`; dynaflow_plan.md 12.6's 3a), after the
/// policy's judgement at `iteration`: each judged clip from its first frame, free and with every site given
/// (`robot_dynaflow_trainer.Run.judgeGeneration`) - each said in a line and kept as a row of the folder's
/// generation.csv (`GenerationJudgement.appendRow`), written whole. Before them, the rollouts from noise the recipe
/// asks for (`sayRecipeRollouts`). Nothing where the recipe asks for neither. Memory: the judge's scratch in an arena
/// of its own, freed before the return.
fn judgeDynaFlowGeneration(
    gpa: Allocator,
    io: Io,
    folder: []const u8,
    dynaflow_run: *DynaFlowRun,
    run_clips: *const RunClips,
    generations: *ArrayList(u8),
    iteration: u64,
    training_minutes: f32,
    captures: ?*const G2Captures,
) !void {
    const judges_generation: bool = dynaflow_run.recipe.judge_generation;
    if (!judges_generation and !asksForRollouts(&dynaflow_run.recipe)) {
        return;
    }
    var arena_state: ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    if (generations.items.len == 0) {
        try generations.appendSlice(gpa, dynaflow_trainer.GenerationJudgement.header);
    }
    const judged_clips: []const *const dance.Clip = run_clips.clips[0..run_clips.judged_count];
    const judged_labels: []const []const u8 = run_clips.labels[0..run_clips.judged_count];
    const modes = [_]bool{ false, true };
    const judged_modes: []const bool = if (judges_generation) &modes else &.{};
    try sayRecipeRollouts(gpa, io, arena, dynaflow_run, run_clips, iteration, captures, folder);
    for (judged_clips, judged_labels) |clip, clip_label| {
        for (judged_modes) |sites_given| {
            const judged: dynaflow_trainer.GenerationJudgement =
                try dynaflow_run.judgeGeneration(gpa, arena, clip, sites_given);
            try judged.appendRow(gpa, generations, iteration, training_minutes, clip_label);
            const ending: []const u8 = if (judged.fell) "fell" else "stood";
            say(io, "judged at iteration {d}, {s} generated ({s}): {s} after {d:.2} s; its sites {d:.1} mm from " ++
                "the reference's root-relative, {d:.1} mm in the world; coverage {d:.3}, density {d:.3}; {d} " ++
                "chunks failed", .{
                iteration,
                clip_label,
                judged.modeName(),
                ending,
                judged.seconds,
                judged.keypoints.relative_mm,
                judged.keypoints.world_mm,
                judged.coverageSaid(),
                judged.densitySaid(),
                judged.failed_chunks,
            });
        }
    }
    const generations_path: []const u8 = try pathIn(arena, folder, dynaflow_trainer.generation_file_name);
    try writeWhole(arena, io, generations_path, generations.items);
}

/// GENERATION's ROWS READ BACK for a carried-on run (`judgeDynaFlowGeneration`): the folder's generation.csv through
/// `last_round` (`lab.appendRowsThrough`), as the probe's lines are (`readDynaFlowLogsBack`). Memory: the file's bytes
/// in an arena of `gpa`, freed before the return.
fn readGenerationsBack(
    gpa: Allocator,
    io: Io,
    folder: []const u8,
    last_round: u64,
    generations: *ArrayList(u8),
) !void {
    var arena_state: ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    const generations_path: []const u8 = try pathIn(arena, folder, dynaflow_trainer.generation_file_name);
    if (try readWhole(arena, io, generations_path, RunFile.most_bytes)) |saved_generations| {
        try lab.appendRowsThrough(gpa, saved_generations, last_round, generations);
    }
}

/// THE ROTATION BOXES OF THE POLICY IN `path`, which a stream's run reads: a pose command is a place in the boxes its
/// policy was trained in, so they come with it, as its features' normaliser does. Measured on this run's own stream,
/// they would be others as soon as the stream is changed, and no policy from before could be judged again. Null: there
/// is no such file, or it keeps none - which whoever reads the policy then says. Memory: `arena`'s.
fn policyBoxes(arena: Allocator, io: Io, path: []const u8) !?[]const ?rbt.RotationBox {
    if (path.len == 0) {
        return null;
    }
    var scratch: ArenaAllocator = .init(arena);
    defer scratch.deinit();
    const file: ?[]const u8 = try readWhole(scratch.allocator(), io, path, RunFile.most_network_bytes);
    const bytes: []const u8 = file orelse return null;
    return dynaflow_trainer.Meaning.readBoxes(arena, bytes) catch |err| switch (err) {
        error.OutOfMemory => return err,
        else => return null,
    };
}

/// DYNAFLOW+'s CHUNK POLICY FROM A FILE - another run's (`robot_dynaflow_trainer.Recipe.start_from`; `path` as the
/// run's entry settled it, `resolveStartFile`), or the one `--judge-saved` reads (`named_by` says which, in its
/// lines): read whole (`readStartFile`) and taken (`robot_dynaflow_trainer.Run.readPolicy`) - its trained weights
/// trained on, its average judged; never its critic. Returns the progress the file keeps (`Progress.read`), null
/// where it keeps none. A file the policy refuses is said, and the run refused (`error.StartFileRefused`). Memory:
/// the file's bytes in an arena of `gpa`, freed before the return.
fn startChunkPolicyFromFile(
    gpa: Allocator,
    io: Io,
    dynaflow_run: *DynaFlowRun,
    path: []const u8,
    named_by: []const u8,
) !?dynaflow_trainer.Progress {
    var arena_state: ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    const file_bytes: []const u8 = try readStartFile(arena, io, path);
    // A file whose rows were made otherwise is refused by the first number that differs (`Run.meaningProblem`).
    if (try dynaflow_run.meaningProblem(gpa, file_bytes)) |difference| {
        say(io, "geno_trainer: refused: {s}: {s}: its rows were made otherwise than this run's - {s}", .{
            named_by,
            path,
            difference,
        });
        return error.StartFileRefused;
    }
    dynaflow_run.readPolicy(gpa, file_bytes) catch |err| {
        const why: []const u8 = switch (err) {
            error.NotANetworkFile => "it is not a file of networks",
            error.BlockMissing => "it holds no chunk policy",
            error.BlockShapeDiffers => "its policy was laid out for another shape, or commands otherwise",
            error.ChunkPolicyNotFinite => "its policy holds numbers that are not finite",
            error.PolicyMeaningNotFinite => "its normaliser holds numbers that are not finite",
            else => return err,
        };
        say(io, "geno_trainer: refused: {s}: {s}: {s}", .{ named_by, path, why });
        return error.StartFileRefused;
    };
    const kept_progress: ?dynaflow_trainer.Progress = dynaflow_trainer.Progress.read(file_bytes) catch |err| {
        switch (err) {
            error.ProgressNotWhole, error.BlockShapeDiffers => {
                say(io, "geno_trainer: refused: {s}: {s}: its progress does not read as rounds, minutes and " ++
                    "updates", .{ named_by, path });
                return error.StartFileRefused;
            },
            else => return err,
        }
    };
    const says_meaning: bool = try dynaflow_trainer.Meaning.isSaidBy(file_bytes);
    const rows_note: []const u8 = if (says_meaning)
        "the features' normaliser the file's, adopted"
    else
        "an older file, which does not say what its rows mean: read as this run's own";
    say(io, "geno_trainer: the chunk policy read from {s} ({s}) - its trained weights and their slow average; {s}", .{
        path,
        named_by,
        rows_note,
    });
    const unseen_ground: usize = try dynaflow_run.groundUnseenBy(file_bytes);
    if (unseen_ground > 0) {
        say(io, "geno_trainer: it was told nothing of the ground: its network gets the {d} inputs for it, their " ++
            "weights from 0, so that it begins as it was", .{unseen_ground});
    }
    const own_octaves: f32 = dynaflow_run.judge_options.task.gains.stiffness_octaves;
    const file_octaves: f32 = if (says_meaning) try dynaflow_trainer.Meaning.reachIn(gpa, file_bytes) else own_octaves;
    if (file_octaves != own_octaves) {
        say(io, "geno_trainer: its limbs' stiffnesses, trained to reach {d:.2} octaves, taken into this run's " ++
            "{d:.2}: the same springs, by other numbers", .{ file_octaves, own_octaves });
    }
    const own_drive: geno.Drive = dynaflow_run.recipe.drive;
    const his_drive: geno.Drive =
        if (says_meaning) try dynaflow_trainer.Meaning.driveIn(gpa, file_bytes) else own_drive;
    const is_driven_alike: bool = std.meta.eql(own_drive, his_drive);
    if (!is_driven_alike) {
        say(io, "geno_trainer: he learned with flywheels of {d:.2} kg m^2 in his joints and springs of {d:.1} Hz, " ++
            "and goes on with {d:.2} and {d:.1}: at first he moves otherwise than he did", .{
            his_drive.flywheels,
            his_drive.hertz,
            own_drive.flywheels,
            own_drive.hertz,
        });
    }
    return kept_progress;
}

/// THE JUDGE's LOG THROUGH ROUND `last_round`, from a carried-on run's judge.csv (`judgements_text`): every line
/// judged at `last_round` or before, in the file's order, appended to `out` (the caller's, its header in it already).
/// A judgement past the round - written after the policy's file was, the process ended between the two - is dropped,
/// and made again when the run reaches its round; a line that is not the log's is dropped with it.
fn appendJudgementsThrough(
    gpa: Allocator,
    judgements_text: []const u8,
    last_round: u64,
    out: *ArrayList(u8),
) !void {
    var lines: std.mem.SplitIterator(u8, .scalar) = splitScalar(u8, judgements_text, '\n');
    while (lines.next()) |line| {
        const judged: lab.JudgeLog.Line = lab.JudgeLog.parseLine(line) orelse continue;
        if (judged.iteration > last_round) {
            continue;
        }
        try out.appendSlice(gpa, line);
        try out.append(gpa, '\n');
    }
}

/// A CARRIED-ON DYNAFLOW+ RUN's LOGS READ BACK from its folder: judge.csv through `last_round`
/// (`appendJudgementsThrough`) into `judgements`, which holds the header already, and the probe's recovery.csv through
/// it too (`lab.appendRowsThrough`) into `recoveries` - so each grows on from where the folder's left off. A file the
/// folder lacks leaves its list as it was. Memory: the files' bytes in an arena of `gpa`, freed before the return; the
/// lists `gpa`'s.
fn readDynaFlowLogsBack(
    gpa: Allocator,
    io: Io,
    folder: []const u8,
    last_round: u64,
    judgements: *ArrayList(u8),
    recoveries: *ArrayList(u8),
) !void {
    var arena_state: ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    const judgements_path: []const u8 = try runFilePath(arena, folder, .judgements);
    if (try readWhole(arena, io, judgements_path, RunFile.most_bytes)) |saved_judgements| {
        try appendJudgementsThrough(gpa, saved_judgements, last_round, judgements);
    }
    const recoveries_path: []const u8 = try runFilePath(arena, folder, .recoveries);
    if (try readWhole(arena, io, recoveries_path, RunFile.most_bytes)) |saved_recoveries| {
        try lab.appendRowsThrough(gpa, saved_recoveries, last_round, recoveries);
    }
}

/// WHERE A GENERATING PROBE's LINES ARE KEPT (`probeGeneratingReturns`): the run's returns log, at the round and
/// minutes of the judgement they follow.
const KeptReturnLines = struct {
    returns: *ArrayList(u8),
    iteration: u64,
    minutes: f32,
};

/// THE RETURNS' PROBE GENERATING ON EACH JUDGED CLIP, BEST OF N (robotgpu_plan.md v9's D2) - the run's own, at its
/// last judgement (`probeDynaFlowReturns`), and `--judge-saved`'s (`judgeSavedDynaFlow`): its starts three of the
/// judge's spacings apart, as the tracker's returns' probe takes them; the fallen ones lying as the run's get-up lies,
/// the first judged clip whose pose lies (`track.firstLyingClip`); the policy generating with every site given, once
/// for each count of `candidate_counts` (`Run.probeReturnsGenerating`). Each kind said a line; where `kept` is given,
/// the lines appended to its log, labelled "<clip>/best of N". Memory: the probe's scratch in an arena of its own,
/// freed before the return.
fn probeGeneratingReturns(
    gpa: Allocator,
    io: Io,
    dynaflow_run: *DynaFlowRun,
    run_clips: *const RunClips,
    starts_seconds: f32,
    candidate_counts: []const u32,
    kept: ?KeptReturnLines,
) !void {
    var arena_state: ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    const judged_clips: []const *const dance.Clip = run_clips.clips[0..run_clips.judged_count];
    const judged_labels: []const []const u8 = run_clips.labels[0..run_clips.judged_count];
    const probe: track.ReturnProbe = dynaflow_trainer.returns_probe;
    const head_options: track.Fleet.Options = .{
        .task = geno.tracking_task,
        .body_names = dynaflow_run.judge_options.body_names,
    };
    const lying_clip: ?usize =
        try track.firstLyingClip(gpa, dynaflow_run.model, judged_clips, head_options, probe.lying_share);
    for (judged_clips, judged_labels, 0..) |clip, clip_label, clip_index| {
        const frames_between_starts: f32 = @max(starts_seconds / clip.frame_time, 1);
        const start_spacing: usize = @round(frames_between_starts);
        const starts: []usize = try track.evenStarts(arena, clip, 3 * start_spacing);
        for (candidate_counts) |candidates| {
            var lines: ArrayList(track.ReturnLine) = .empty;
            defer lines.deinit(gpa);
            try dynaflow_run.probeReturnsGenerating(
                gpa,
                arena,
                judged_clips,
                clip_index,
                lying_clip,
                starts,
                probe,
                candidates,
                &lines,
            );
            if (kept) |log| {
                const label: []const u8 = try allocPrint(arena, "{s}/best of {d}", .{ clip_label, candidates });
                try lab.ReturnLog.appendLines(gpa, log.returns, log.iteration, log.minutes, label, lines.items);
            }
            var controller_buffer: [64]u8 = undefined;
            const controller: []const u8 =
                try bufPrint(&controller_buffer, "the policy generating, best of {d}", .{candidates});
            sayReturnSummaries(io, controller, clip_label, lines.items);
        }
    }
}

/// THE RETURNS' PROBE GENERATING, BEST OF N, AT THE RUN's LAST JUDGEMENT (`Recipe.return_candidates`, robotgpu_plan.md
/// v9's D2 and F4): `probeGeneratingReturns` at the counts the recipe lists,
/// after the policy's judgement at `iteration`, its lines kept in the folder's returns.csv, written whole. At the last
/// judgement alone: best of 1, 8 and 32 is some twelve minutes on one thread (the review's estimate, Dec 19), which
/// every judgement would pay - a queue's stop leaves it time. Nothing where the recipe lists no count.
fn probeDynaFlowReturns(
    gpa: Allocator,
    io: Io,
    folder: []const u8,
    dynaflow_run: *DynaFlowRun,
    run_clips: *const RunClips,
    starts_seconds: f32,
    returns: *ArrayList(u8),
    iteration: u64,
    training_minutes: f32,
) !void {
    const candidate_counts: []const u32 = dynaflow_run.recipe.return_candidates;
    if (candidate_counts.len == 0) {
        return;
    }
    if (returns.items.len == 0) {
        try returns.appendSlice(gpa, lab.ReturnLog.header);
    }
    const kept: KeptReturnLines = .{ .returns = returns, .iteration = iteration, .minutes = training_minutes };
    try probeGeneratingReturns(gpa, io, dynaflow_run, run_clips, starts_seconds, candidate_counts, kept);
    var arena_state: ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    const returns_path: []const u8 = try runFilePath(arena, folder, .returns);
    try writeWhole(arena, io, returns_path, returns.items);
}

/// THE RETURNS' LINES READ BACK for a carried-on run (`probeDynaFlowReturns`): the folder's returns.csv through
/// `last_round` (`lab.appendRowsThrough`), as the recovery probe's are (`readDynaFlowLogsBack`). Memory: the file's
/// bytes in an arena of `gpa`, freed before the return.
fn readReturnsBack(
    gpa: Allocator,
    io: Io,
    folder: []const u8,
    last_round: u64,
    returns: *ArrayList(u8),
) !void {
    var arena_state: ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    const returns_path: []const u8 = try runFilePath(arena, folder, .returns);
    if (try readWhole(arena, io, returns_path, RunFile.most_bytes)) |saved_returns| {
        try lab.appendRowsThrough(gpa, saved_returns, last_round, returns);
    }
}

/// THE COURSE's ROWS READ BACK for a carried-on run (`RunCourse.judge`): the folder's course.csv through `last_round`
/// (`lab.appendRowsThrough`), and said where it is left - one of another build's columns, under whose names these rows
/// would not belong. Memory: the file's bytes in an arena of `gpa`, freed before the return.
fn readCourseBack(
    gpa: Allocator,
    io: Io,
    folder: []const u8,
    last_round: u64,
    rows: *ArrayList(u8),
) !void {
    var arena_state: ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    const course_path: []const u8 = try pathIn(arena, folder, RunCourse.course_file_name);
    const saved_rows: []const u8 = try readWhole(arena, io, course_path, RunFile.most_bytes) orelse return;
    const has_these_columns: bool = startsWith(u8, saved_rows, robot_course.Reading.csv_header);
    if (!has_these_columns) {
        say(io, "geno_trainer: {s} has other columns than this build's, and begins again", .{course_path});
        return;
    }
    try lab.appendRowsThrough(gpa, saved_rows, last_round, rows);
}

/// A DYNAFLOW+ RUN CARRIED ON FROM ITS FOLDER (`robot_dynaflow_trainer.Run.carryOn`), at the run's start: where the
/// folder holds the run's own policy file with its progress, the policy, the rounds and the draws' counter become the
/// file's, and where the run stood is returned and said - with what is not carried. Null where the folder holds no
/// policy file: the run's first start. A file there that cannot be carried on from - one without progress, another
/// run's or an earlier trainer's, or one that does not fit this run - is said and the run REFUSED
/// (`error.CarryOnRefused`): a run never starts over its folder's policy without a word. Memory: the file's bytes in
/// an arena of `gpa`, freed before the return.
fn carryDynaFlowOn(
    gpa: Allocator,
    io: Io,
    folder: []const u8,
    dynaflow_run: *DynaFlowRun,
) !?dynaflow_trainer.Progress {
    var arena_state: ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    const file_name: []const u8 = dynaflow_trainer.policy_file_name;
    const policy_path: []const u8 = try pathIn(arena, folder, file_name);
    const file_bytes: []u8 = try readWhole(arena, io, policy_path, RunFile.most_network_bytes) orelse return null;
    // A run is carried on as it was started: a recipe changed since in what the rows mean is refused by the first
    // number that differs (`Run.meaningProblem`).
    if (try dynaflow_run.meaningProblem(gpa, file_bytes)) |difference| {
        say(io, "geno_trainer: refused: the folder's {s} was made under other settings than this recipe's - {s}", .{
            file_name,
            difference,
        });
        return error.CarryOnRefused;
    }
    const carried: ?dynaflow_trainer.Progress = dynaflow_run.carryOn(gpa, file_bytes) catch |err| {
        const why: []const u8 = switch (err) {
            error.NotANetworkFile => "it is not a file of networks",
            error.BlockMissing => "it holds no chunk policy",
            error.BlockShapeDiffers => "its policy was laid out for another shape, or commands otherwise",
            error.ChunkPolicyNotFinite => "its policy holds numbers that are not finite",
            error.PolicyMeaningNotFinite => "its normaliser holds numbers that are not finite",
            error.ProgressNotWhole => "its progress does not read as rounds, minutes and updates",
            error.CriticNotCarried => "it keeps no critic - written by a run with the critic off, or before the " ++
                "critic was kept - and this recipe's run has one",
            error.CriticNotWhole => "its critic holds numbers that are not finite, or fits that are not a count",
            error.CriticShapeDiffers => "its critic was laid out for another network - another condition or " ++
                "other hidden widths",
            else => return err,
        };
        say(io, "geno_trainer: refused: the folder's {s} cannot be carried on from: {s}", .{ file_name, why });
        return error.CarryOnRefused;
    };
    const progress: dynaflow_trainer.Progress = carried orelse {
        say(io, "geno_trainer: refused: the folder's {s} holds no progress - another run's file, or one written " ++
            "before a run could be carried on. Move it away to start this run over", .{file_name});
        return error.CarryOnRefused;
    };
    const critic_said: []const u8 = if (dynaflow_run.chunk_learner.critic != null)
        ", and the critic's network and fits"
    else
        "";
    say(io, "geno_trainer: carried on from round {d}, {d:.1} minutes trained - the chunk policy and its slow " ++
        "average the folder's{s}, the pushes up to {d:.1} m/s, the next window's draws an uninterrupted run's. NOT " ++
        "carried: the optimisers' moments; the fleet's episodes - every character starts on its reference; what a " ++
        "stream has counted as fallen in", .{
        progress.rounds,
        progress.training_minutes,
        critic_said,
        dynaflow_run.chunk_learner.fleet.pushTopSpeed(),
    });
    return progress;
}

/// WHICH POLICY A DYNAFLOW+ RUN's `--judge-saved` READS (`judgeSavedDynaFlow`), the first there is: the file
/// `--policy` names (`policy_path`); the run's own file in its folder (`folder`); the file its recipe starts from
/// (`start_from`).
const SavedDynaFlowPolicy = struct {
    folder: []const u8,
    start_from: []const u8,
    policy_path: []const u8,
    /// Where G2's kept rollouts are written to be watched (`--g2-captures`); empty, nothing is written.
    g2_captures: []const u8,
    /// What of the course is judged, and written to be watched (`--course-motions`, `--course-ways`,
    /// `--course-sticks`).
    course: RunCourse.Watch = .{},
};

/// THE PATH OF THE POLICY A DYNAFLOW+ RUN's `--judge-saved` READS (`SavedDynaFlowPolicy`'s order): the file
/// `--policy` names, else the run's own in its folder, else the file its recipe starts from - null, said, where there
/// is none. Memory: the path in `arena`.
fn savedPolicyPath(arena: Allocator, io: Io, saved: SavedDynaFlowPolicy) !?[]const u8 {
    const folder_file: []const u8 = try pathIn(arena, saved.folder, dynaflow_trainer.policy_file_name);
    const folder_bytes: ?[]u8 = try readWhole(arena, io, folder_file, RunFile.most_network_bytes);
    const names_file: bool = saved.policy_path.len > 0;
    const judged_path: []const u8 = if (names_file)
        saved.policy_path
    else if (folder_bytes != null)
        folder_file
    else
        saved.start_from;
    if (judged_path.len == 0) {
        say(io, "geno_trainer: refused: no policy to judge - the folder holds no policy file, its recipe starts " ++
            "from no file, and none is named (--policy)", .{});
        return null;
    }
    return judged_path;
}

/// THE SAVED POLICY WRITTEN FOR A PAGE TO PLAY (`--judge-saved --player=<path>`; robotgpu_plan.md 4.9, PH1): the
/// policy `--judge-saved` reads (`savedPolicyPath`), read into the run as a judgement reads it - refused, said, where
/// its rows were made otherwise - then its player's file (`dynaflow_trainer.Player`, `Run.encodePlayer`) written at
/// `player_path` and said, nothing trained or judged. Memory: an arena of its own, freed.
fn writeDynaFlowPlayer(
    gpa: Allocator,
    io: Io,
    dynaflow_run: *DynaFlowRun,
    saved: SavedDynaFlowPolicy,
    player_path: []const u8,
) !Exit {
    var arena_state: ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    const read_path: []const u8 = try savedPolicyPath(arena, io, saved) orelse return .refused;
    const kept_progress: ?dynaflow_trainer.Progress =
        startChunkPolicyFromFile(gpa, io, dynaflow_run, read_path, "--player") catch |err| switch (err) {
            error.StartFileRefused => return .refused,
            else => return err,
        };
    const player_bytes: []u8 = try dynaflow_run.encodePlayer(arena);
    try writeWhole(arena, io, player_path, player_bytes);
    const rounds: u64 = if (kept_progress) |progress| progress.rounds else 0;
    say(io, "geno_trainer: --player: the chunk policy {s} (round {d}) written for a page at {s}: {d} bytes, {d} " ++
        "weights - nothing trained or judged", .{
        read_path,
        rounds,
        player_path,
        player_bytes.len,
        dynaflow_run.chunk_learner.policy.average.len,
    });
    return .finished;
}

/// HOW A RUN's LEADER GOES BY ITSELF (`--judge-leader`; `robot_course.Reading.ofLeaderAlone`): the motion matching of
/// its stream, as its recipe has it, behind each player that `sticks` names, `characters` of them, or as many as the
/// recipe's course has where that is 0. No policy, no physics, no device; the folder is left as it was.
fn judgeLeader(
    gpa: Allocator,
    io: Io,
    run: lab.GenoRun,
    sticks: []const u8,
    characters: u32,
    machine_share: f32,
) !Exit {
    const stream: robot_stream.Recipe = run.task.stream;
    const settings: lab.SuperTrackLearner = switch (run.learner) {
        .supertrack => |supertrack_settings| supertrack_settings,
        .ppo, .efficient_tdmpc => .{},
    };
    const character_count: u32 = if (characters > 0) characters else stream.course_characters;
    const has_a_leader: bool = stream.isOn() and character_count > 0;
    if (!has_a_leader) {
        say(io, "geno_trainer: refused: --judge-leader reads the leader of a run on a stream (task.stream)", .{});
        return .refused;
    }
    var body: GenoBody = undefined;
    try body.init(gpa, .{});
    defer body.deinit();
    var motions: robot_stream.GenoMotions = try RunStream.readMotions(gpa, io, &body, stream);
    defer motions.deinit();
    const bodies: robot_course.GaitBodies = try .find(&body.imported.model, body.imported.names);
    for (std.enums.values(robot_course.Stick)) |stick| {
        if (!RunCourse.areMeant(sticks, @tagName(stick))) {
            continue;
        }
        var minutes: robot_course.Minutes = try .init(gpa, &motions, stick, .{
            .characters = character_count,
            .chunk_frames = settings.dynaflow.chunk_decisions * settings.decide_every,
            .threads = physicsThreads(settings.physics_threads, machine_share),
            .io = io,
        });
        defer minutes.deinit();
        const reading: robot_course.Reading = try .ofLeaderAlone(gpa, bodies, &minutes, settings.decide_every);
        const gait: robot_course.Gait = reading.gait;
        say(io, "geno_trainer: motion matching itself, behind {s}: {d:.0}% of the way asked in the first second and " ++
            "{d:.0}% after; {d:.0}% of the speed asked, facing {d:.0} degrees off; steps of {d:.2} m (median); toes " ++
            "sliding at {d:.0} cm/s; helped with {d:.1}% of its weight; moves as no body could in {d:.0}% of the " ++
            "moments, with the heels and the help counted in {d:.0}%", .{
            stick.text(),
            100 * gait.at_first.share(),
            100 * gait.going.share(),
            100 * reading.speedShare(),
            reading.turnedAwayDegrees(),
            gait.step_lengths.median(),
            100 * gait.slideSpeed(),
            100 * reading.helped_share_seconds / reading.seconds_watched,
            100 * gait.impossibleShare(),
            100 * gait.impossibleShareLeft(),
        });
    }
    return .finished;
}

/// THE SAVED POLICY JUDGED BY THE COURSE ON THE PROCESSOR ALONE (`--judge-course`): the one `--judge-saved` reads
/// (`savedPolicyPath`), of a DynaFlow+ run that reads the input, as that run's judge has it, to the bit
/// (`robot_course.Judged.ofPlayer`). No device is opened and no learner made, so that an idea about how he is led is
/// tried by day, beside whatever holds the card. `characters` of each player, or as many as the recipe's course has
/// where that is 0. The folder is left as it was.
fn judgeOnProcessor(
    gpa: Allocator,
    io: Io,
    run: lab.GenoRun,
    saved: SavedDynaFlowPolicy,
    characters: u32,
    machine_share: f32,
) !Exit {
    const settings: lab.SuperTrackLearner = switch (run.learner) {
        .supertrack => |supertrack_settings| supertrack_settings,
        .ppo, .efficient_tdmpc => .{},
    };
    const recipe: dynaflow_trainer.Recipe = settings.dynaflow;
    const stream: robot_stream.Recipe = run.task.stream;
    const course_characters: u32 = if (characters > 0) characters else stream.course_characters;
    const has_a_course: bool =
        recipe.enabled and recipe.draws.input_draw.enabled and stream.isOn() and course_characters > 0;
    if (!has_a_course) {
        say(io, "geno_trainer: refused: --judge-course judges a DynaFlow+ run on a stream that reads the input " ++
            "(learner.supertrack.dynaflow, task.stream)", .{});
        return .refused;
    }
    var arena_state: ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    const policy_path: []const u8 = try savedPolicyPath(arena, io, saved) orelse return .refused;
    const policy_bytes: []const u8 = try readWhole(arena, io, policy_path, RunFile.most_network_bytes) orelse {
        say(io, "geno_trainer: refused: --judge-course: no file {s}", .{policy_path});
        return .refused;
    };
    const Player = dynaflow_trainer.Player;
    var player: Player = Player.readPolicy(gpa, policy_bytes, recipe, settings.limb_stiffness) catch |err| {
        if (err == error.OutOfMemory) {
            return err;
        }
        say(io, "geno_trainer: refused: --judge-course: {s}: {s}", .{ policy_path, @errorName(err) });
        return .refused;
    };
    defer player.deinit(gpa);
    if (!player.readsInput()) {
        say(io, "geno_trainer: refused: --judge-course: {s} does not read the input", .{policy_path});
        return .refused;
    }
    var body: GenoBody = undefined;
    // The body that the policy learned with.
    try body.init(gpa, player.drive);
    defer body.deinit();
    var motions: robot_stream.GenoMotions = try RunStream.readMotions(gpa, io, &body, stream);
    defer motions.deinit();
    var imaginer: ?Imaginer = try RunStream.readImaginer(gpa, io, stream.imaginer);
    defer if (imaginer) |*read| {
        read.deinit();
    };
    var course: RunCourse = try .init(
        gpa,
        io,
        &motions,
        if (imaginer) |*read| read else null,
        stream.course_ways,
        course_characters,
        recipe.chunk_decisions * settings.decide_every,
        physicsThreads(settings.physics_threads, machine_share),
    );
    defer course.deinit();
    const progress: ?dynaflow_trainer.Progress = try dynaflow_trainer.Progress.read(policy_bytes);
    const rounds: u64 = if (progress) |kept| kept.rounds else 0;
    say(io, "geno_trainer: --judge-course: the chunk policy {s} (round {d}), on the processor alone - nothing " ++
        "trained, no device", .{ policy_path, rounds });
    const seed: u32 = @truncate(settings.seed);
    var task: track.Task = geno.tracking_task;
    task.help.leaders_share = stream.pushes_share;
    const judged: robot_course.Judged = try .ofPlayer(&body.imported.model, &player, recipe, seed, .{
        .task = task,
        .body_names = body.imported.names,
    });
    try course.judge(io, null, judged, rounds, 0, saved.course);
    return .finished;
}

/// THE SAVED POLICY's RETURNS READ, NOTHING TRAINED (`--judge-saved` on a DynaFlow+ run; robotgpu_plan.md v9's D2) -
/// or, for a policy that is steered, the rollouts from noise its recipe asks for, as its run's judge reads them
/// (`sayRecipeRollouts`; 4.11), with the course where its run has one (`RunCourse`), and nothing else:
/// the policy alone of the file `--policy` names, or else of the run's own file in its folder, or else of the file
/// its recipe starts from (`SavedDynaFlowPolicy`) - never the run carried on, nor its critic, which a judgement
/// does not read: a file written before the critic was kept is judged as any other - refused, said, where its rows
/// were made otherwise; played generating in the returns' probe on each judged clip (`Run.probeReturnsGenerating`;
/// its starts and its lying clip as `probeDynaFlowReturns` takes them) once for each count of candidates the recipe
/// lists (`Recipe.return_candidates`), or at best of 1, 8 and 32 where it lists none. Each kind said a line, under the
/// round the file keeps; nothing written. Refused for a tracker, whose choices are offsets on its reference, and
/// where there is no policy to read. Memory: the probe's scratch in an arena of its own, freed.
fn judgeSavedDynaFlow(
    gpa: Allocator,
    io: Io,
    dynaflow_run: *DynaFlowRun,
    run_clips: *const RunClips,
    starts_seconds: f32,
    saved: SavedDynaFlowPolicy,
    captures: ?*const G2Captures,
    run_course: ?*RunCourse,
) !Exit {
    if (!dynaflow_run.recipe.command.byPose()) {
        say(io, "geno_trainer: refused: --judge-saved - the returns are read generating, by a run commanded by pose " ++
            "(command = .pose or .own_pose); a tracker's choices are offsets on its reference", .{});
        return .refused;
    }
    var arena_state: ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    const judged_path: []const u8 = try savedPolicyPath(arena, io, saved) orelse return .refused;
    const kept_progress: ?dynaflow_trainer.Progress =
        startChunkPolicyFromFile(gpa, io, dynaflow_run, judged_path, "--judge-saved") catch |err| switch (err) {
            error.StartFileRefused => return .refused,
            else => return err,
        };
    var round_buffer: [64]u8 = undefined;
    const round_said: []const u8 = if (kept_progress) |progress|
        try bufPrint(&round_buffer, "round {d}", .{progress.rounds})
    else
        "a file that keeps no round";
    const d2_counts = [_]u32{ 1, 8, 32 };
    const listed: []const u32 = dynaflow_run.recipe.return_candidates;
    const candidate_counts: []const u32 = if (listed.len > 0) listed else &d2_counts;
    const g2_rollouts: u32 = dynaflow_trainer.g2_probe.rollouts;
    // A policy that is steered - by orders or by the input - is read as its run's own judge reads it, the recipe's
    // rollouts with the steering among them (4.11), and the course: at another noise, or replanning every decision,
    // that is then the lines' one difference.
    const draws: dynaflow.WindowDraw = dynaflow_run.recipe.draws;
    const is_steered: bool = draws.order_draw.enabled or draws.input_draw.enabled;
    if (is_steered and asksForRollouts(&dynaflow_run.recipe)) {
        const recipe: *const dynaflow_trainer.Recipe = &dynaflow_run.recipe;
        const replans: []const u8 = if (recipe.judge_replan) "every decision" else "at each chunk's end";
        say(io, "geno_trainer: --judge-saved: the chunk policy {s} ({s}), its recipe's rollouts from noise - the " ++
            "noise at {d:.2} of its spread, replanned {s} - nothing trained, nothing written", .{
            judged_path,
            round_said,
            recipe.judge_noise_share,
            replans,
        });
        const kept_round: u64 = if (kept_progress) |progress| progress.rounds else 0;
        try sayRecipeRollouts(gpa, io, arena, dynaflow_run, run_clips, kept_round, null, saved.folder);
        if (run_course) |course| {
            try course.judge(io, null, RunCourse.judgedOf(dynaflow_run), kept_round, 0, saved.course);
        }
        return .finished;
    }
    say(io, "geno_trainer: --judge-saved: the chunk policy {s} ({s}), get-ups from noise (from lying and from " ++
        "limp falls), G2's probe from {d} noises, then its returns read generating at best of {any} - nothing " ++
        "trained, nothing written", .{
        judged_path,
        round_said,
        g2_rollouts,
        candidate_counts,
    });
    // G2's three numbers (B4b) on the saved policy, said at its round.
    const saved_round: u64 = if (kept_progress) |progress| progress.rounds else 0;
    // Its kept rollouts written to be watched only where `--g2-captures` names a folder - else nothing is written.
    const writes_captures: bool = saved.g2_captures.len > 0;
    if (writes_captures) {
        try native_os.makeFolder(io, saved.g2_captures);
    }
    const written_with: ?*const G2Captures = if (writes_captures) captures else null;
    const captures_folder: []const u8 = saved.g2_captures;
    // Its get-ups from noise first (a few noises, quick) - from the clips' lying (GU1), then each from its own limp
    // fall (GU3's first item) - then G2's probe (its 200 rollouts).
    const getup_rollouts: u32 = dynaflow_trainer.getup_probe.rollouts;
    const fall_said: [2]bool = .{ false, true };
    for (fall_said) |from_falls| {
        try sayGetUps(
            gpa,
            io,
            arena,
            dynaflow_run,
            run_clips,
            getup_rollouts,
            from_falls,
            saved_round,
            written_with,
            captures_folder,
        );
    }
    try sayG2Rollouts(gpa, io, arena, dynaflow_run, run_clips, g2_rollouts, saved_round, written_with, captures_folder);
    try probeGeneratingReturns(gpa, io, dynaflow_run, run_clips, starts_seconds, candidate_counts, null);
    return .finished;
}

/// DYNAFLOW+'s RUN (this section's head), on the fleet `runSuperTrack` made for `run` and the clips' `normalizer`, its
/// policy on `pipe`: refused where the fleet's window cannot be walked back or Geno lacks a condition's site; else
/// round after round (`dynaflow_trainer.Run.learnRound`), each said in a line - the window's mean T and l a decision,
/// the episodes it ended and the falls they make, the regression's loss, the clip's statistics - judged at the
/// controls' schedule and at the end, the servo alone first; until the controls' rounds, hours or the folder's stop
/// file. A run started again in its folder carries on from its policy's file (`carryDynaFlowOn`). The clock counts
/// training: the judgements' minutes are left out, as N4a's thread leaves them out. With `.judge_saved`
/// (`--judge-saved`), nothing is trained: the saved policy's returns are read (`judgeSavedDynaFlow`).
fn runDynaFlow(
    gpa: Allocator,
    io: Io,
    folder: []const u8,
    run: lab.GenoRun,
    pipe: *z.Compute(zn_mlp),
    model: *rbt.Model,
    fleet: *track.Fleet,
    normalizer: latent.Normalizer,
    run_clips: *const RunClips,
    run_stream: ?*RunStream,
    machine_share: *z.MachineShare,
    start_mode: SuperTrackStart,
    judged_policy_path: []const u8,
    imported: *const rmj.Imported,
    g2_captures_folder: []const u8,
    player_path: []const u8,
    watch: RunCourse.Watch,
) !Exit {
    const settings: lab.SuperTrackLearner = run.learner.supertrack;
    const controls: lab.GenoControls = run.controls;
    // What the learner's window needs to be walked back (`robot_dynaflow_learner.Learner.init`).
    const has_backward: bool = fleet.options.task.contacts == .robot_floor and
        model.opt.constraint_inertia == .reference_pose;
    if (!has_backward) {
        say(io, "geno_trainer: refused: learner.supertrack.dynaflow: its window is walked back on the robot's " ++
            "floor, each row's inertia the reference pose's", .{});
        return .refused;
    }
    const teaching: resident.SimulatorGradient = settings.simulator_gradient;
    // The clips' styles where the policy reads orders, and the falls its fallen starts begin on: the run's own.
    var orders_arena: ArenaAllocator = .init(gpa);
    defer orders_arena.deinit();
    const reads_orders: bool = settings.dynaflow.draws.order_draw.enabled;
    const order_book: dynaflow.OrderBook = if (reads_orders)
        try clipStyles(orders_arena.allocator(), io, model, run_clips, fleet.options)
    else
        .{};
    // And what was asked at each of their frames, where it reads the input.
    const reads_input: bool = settings.dynaflow.draws.input_draw.enabled;
    const input_book: dynaflow.InputBook = if (reads_input)
        try clipInputs(orders_arena.allocator(), run_clips, run_stream, fleet)
    else
        .{};
    const shared: dynaflow_trainer.Shared = .{
        .collect = settings.collect,
        .policy_hidden = settings.policy_hidden,
        .rows = settings.rows,
        .policy_rate = settings.policy_rate,
        .policy_average_decay = settings.policy_average_decay,
        .policy_gradient_clip = settings.policy_gradient_clip,
        .policy_element_clip = settings.policy_element_clip,
        .policy_beta2 = settings.policy_beta2,
        .policy_muon = settings.policy_muon,
        .sigma = settings.sigma,
        .filter = settings.filter,
        .stiffness_filter = settings.stiffness_filter,
        .policy_discount = settings.policy_discount,
        .clip_ratio = teaching.clip_ratio,
        .target_step = teaching.target_step,
        .counts_survival = teaching.counts_survival,
        .regression_steps = teaching.regression_steps,
        .root_target = settings.root_target,
        .seed = settings.seed,
        .critic = teaching.critic,
        .critic_options = teaching.critic_options,
        .differentiates_penalties = teaching.differentiates_penalties,
        .order_book = order_book,
        .input_book = input_book,
    };
    // The pipe cleared for the learner, as SuperTrack's is: the kernels' check wrote its buffers before it.
    z.kit_mlp.clearBuffers(zn_mlp, pipe);
    // His judges push him as his training does.
    var judge_task: track.Task = geno.tracking_task;
    judge_task.help.leaders_share = run.task.stream.pushes_share;
    const made: ?DynaFlowRun = try DynaFlowRun.init(
        gpa,
        pipe,
        model,
        fleet,
        normalizer,
        judge_task,
        settings.dynaflow,
        shared,
    );
    var dynaflow_run: DynaFlowRun = made orelse {
        say(io, "geno_trainer: refused: learner.supertrack.dynaflow: the model lacks a site the condition reads", .{});
        return .refused;
    };
    defer dynaflow_run.deinit();
    const trains: bool = start_mode != .judge_saved;
    const fallen_poses: u32 = settings.dynaflow.fallen_poses;
    if (trains and fallen_poses > 0) {
        const given: usize = try dynaflow_run.giveFallenPoses(gpa, orders_arena.allocator(), fallen_poses);
        say(io, "geno_trainer: {d} falls made limp in Geno's physics, each with the takes' nearest get-up: what " ++
            "the fallen starts begin on", .{given});
    }
    // The minutes a stream's policy is judged by, where it reads what they ask (`RunCourse`).
    var run_course: ?RunCourse = null;
    defer if (run_course) |*course| {
        course.deinit();
    };
    const player_alone: bool = player_path.len > 0;
    if (run_stream) |streamed| {
        const course_characters: u32 = if (reads_input and !player_alone) streamed.recipe.course_characters else 0;
        if (course_characters > 0) {
            const threads: u32 = physicsThreads(settings.physics_threads, machine_share.share);
            const chunk_frames: u32 = streamed.stream.options.player.chunk_frames;
            run_course = try RunCourse.init(
                gpa,
                io,
                &streamed.stage,
                if (streamed.imaginer) |*read| read else null,
                streamed.recipe.course_ways,
                course_characters,
                chunk_frames,
                threads,
            );
        }
        if (trains) {
            const limp_falls: u32 = streamed.recipe.limp_falls;
            streamed.limp_falls = try dynaflow_run.limpFallPoses(gpa, orders_arena.allocator(), limp_falls);
            say(io, "geno_trainer: {d} falls made limp in Geno's physics, for episodes to begin on", .{
                streamed.limp_falls.len,
            });
        }
    }
    // G2's kept rollouts written to be watched (`G2Captures`): where the recipe plays G2's probe, or `--judge-saved` is
    // given a folder for them (`--g2-captures`).
    const writes_captures: bool = settings.dynaflow.generation_rollouts > 0 or g2_captures_folder.len > 0;
    var g2_captures: ?G2Captures = if (writes_captures) try G2Captures.init(gpa, imported) else null;
    defer if (g2_captures) |*built| {
        built.deinit(gpa);
    };
    const captures: ?*const G2Captures = if (g2_captures) |*built| built else null;
    // `--judge-saved`: a saved policy read alone - never the folder's run carried on, never its critic.
    if (start_mode == .judge_saved) {
        const saved: SavedDynaFlowPolicy = .{
            .folder = folder,
            .start_from = settings.dynaflow.start_from,
            .policy_path = judged_policy_path,
            .g2_captures = g2_captures_folder,
            .course = watch,
        };
        // `--player`: the saved policy written for a page to play, in place of any judgement.
        if (player_path.len > 0) {
            return writeDynaFlowPlayer(gpa, io, &dynaflow_run, saved, player_path);
        }
        const course: ?*RunCourse = if (run_course) |*one| one else null;
        const judged_starts: f32 = controls.judge.starts_seconds;
        return judgeSavedDynaFlow(gpa, io, &dynaflow_run, run_clips, judged_starts, saved, captures, course);
    }
    // THE RUN CARRIED ON where its folder holds its own policy's file (`carryDynaFlowOn`): its rounds, its minutes and
    // its judge's log the folder's. Else its first start - the chunk policy from another run's file, where the recipe
    // names one (`dynaflow_trainer.Recipe.start_from`): never over a run's own state, as N4a's rule has it.
    const carried: ?dynaflow_trainer.Progress =
        carryDynaFlowOn(gpa, io, folder, &dynaflow_run) catch |err| switch (err) {
            error.CarryOnRefused => return .refused,
            else => return err,
        };
    const is_first_start: bool = carried == null;
    const policy_start: []const u8 = settings.dynaflow.start_from;
    if (is_first_start and policy_start.len > 0) {
        const start_named_by: []const u8 = "learner.supertrack.dynaflow.start_from";
        _ = startChunkPolicyFromFile(gpa, io, &dynaflow_run, policy_start, start_named_by) catch |err| switch (err) {
            error.StartFileRefused => return .refused,
            else => return err,
        };
    }
    const options: dynaflow_learner.Options = dynaflow_run.chunk_learner.options;
    say(io, "geno_trainer: DynaFlow+ in SuperTrack's place (dynaflow_plan.md DF8): H = {d}, {d} chunks a window " ++
        "({d} decisions a round), beta {d}, the policy {d} wide on {d} rows, judged at t0 = {d} in {d} step(s)", .{
        options.chunk_decisions,
        options.window_chunks,
        dynaflow_run.decisionsARound(),
        options.beta,
        options.policy.hidden,
        options.policy.rows,
        settings.dynaflow.judge_start_time,
        settings.dynaflow.judge_steps,
    });
    if (options.untaught_chunks > 0) {
        say(io, "geno_trainer: the last {d} chunks of a round are played and left out of its lesson", .{
            options.untaught_chunks,
        });
    }
    if (options.lean.isOn()) {
        say(io, "geno_trainer: he adds to his leader's own pose: none of it under his choice up to flow time {d}, " ++
            "all of it from {d}", .{ options.lean.from, options.lean.whole_from });
    }
    var judgements: ArrayList(u8) = .empty;
    defer judgements.deinit(gpa);
    try judgements.appendSlice(gpa, lab.JudgeLog.header);
    // The recovery probe's lines, as N4a's (`probeAndRecord`): its header with the first.
    var recoveries: ArrayList(u8) = .empty;
    defer recoveries.deinit(gpa);
    // Generation's rows, where the recipe judges it (`judgeDynaFlowGeneration`): its header with the first. And the
    // returns' probe generating, where the recipe lists its candidates (`probeDynaFlowReturns`).
    var generations: ArrayList(u8) = .empty;
    defer generations.deinit(gpa);
    var returns: ArrayList(u8) = .empty;
    defer returns.deinit(gpa);
    const probe: track.RecoveryProbe = controls.probe;
    const starts_seconds: f32 = controls.judge.starts_seconds;
    var minutes_before: f32 = 0;
    if (carried) |progress| {
        // A carried-on run is not judged at its start: its judgements through the file's round are the folder's, read
        // back - and its probe's lines whole.
        minutes_before = progress.training_minutes;
        try readDynaFlowLogsBack(gpa, io, folder, progress.rounds, &judgements, &recoveries);
        try readGenerationsBack(gpa, io, folder, progress.rounds, &generations);
        try readReturnsBack(gpa, io, folder, progress.rounds, &returns);
        if (run_course) |*course| {
            try readCourseBack(gpa, io, folder, progress.rounds, &course.rows);
        }
        const already_done: bool = controls.stop_after_training_rounds > 0 and
            progress.rounds >= controls.stop_after_training_rounds;
        if (already_done) {
            say(io, "geno_trainer: finished already, at round {d} of {d}", .{
                progress.rounds,
                controls.stop_after_training_rounds,
            });
            return .finished;
        }
    } else {
        // The servo alone first, N4a's baseline - unless the policy starts from a file: then that policy, judged
        // before it trains on (a policy judged again under other settings: `dynaflow.judge_replan`).
        const servo_first: bool = policy_start.len == 0;
        try judgeDynaFlow(
            gpa,
            io,
            folder,
            &dynaflow_run,
            run_clips,
            starts_seconds,
            &judgements,
            probe,
            &recoveries,
            0,
            0,
            servo_first,
        );
        if (!servo_first) {
            try judgeDynaFlowGeneration(gpa, io, folder, &dynaflow_run, run_clips, &generations, 0, 0, captures);
            try saveChunkPolicyFile(gpa, io, folder, &dynaflow_run, 0, 0, false);
        }
    }
    const seconds_a_decision: f32 = track.secondsPerDecision(run_clips.clips[0].frame_time, fleet.options.decide_every);
    const judged_labels: []const []const u8 = run_clips.labels[0..run_clips.judged_count];
    const success_bar: lab.JudgeLog.SuccessBar = .{};
    var success_said: bool = false;
    const started: ClockReading = .now(machine_share);
    var judging_ms: f64 = 0;
    // THE TRAINING TOLD TO THE FLEET before each round (`track.Fleet.tellTraining`, as N4a's trainer tells its own,
    // robotgpu_plan.md v9's B5): the run's hours and the recent rounds' ended episodes - falls and the deviation's
    // ends with them - so pushes that wait for the training's take-off, or open along the clock's line, begin and open
    // here too.
    var recent_rounds: RecentRounds = .{};
    var minutes_told: f32 = minutes_before;
    var saved_at_minutes: f32 = minutes_before;
    const characters: u64 = fleet.options.envs;
    if (run_stream) |streamed| {
        dynaflow_run.chunk_learner.answerer = streamed.answerer();
    }
    while (true) {
        const pushes_waited: bool = !fleet.pushesHaveBegun();
        fleet.tellTraining(minutes_told / 60.0, recent_rounds.recentFailures(seconds_a_decision, characters));
        const run_pushes: bool = fleet.options.pushes.rate_per_second > 0 or fleet.options.pushes.every > 0;
        const pushes_begin_now: bool = run_pushes and pushes_waited and fleet.pushesHaveBegun();
        if (pushes_begin_now) {
            say(io, "geno_trainer: the pushes begin at round {d}, {d:.1} minutes trained", .{
                dynaflow_run.rounds,
                minutes_told,
            });
        }
        if (run_stream) |streamed| {
            streamed.beginRound(dynaflow_run.chunk_learner);
            try streamed.keepAnswers(io, folder);
        }
        const measures: dynaflow_learner.RoundMeasures = try dynaflow_run.learnRound();
        const iteration: u64 = dynaflow_run.rounds;
        const elapsed_ms: f64 = ClockReading.now(machine_share).workingMsSince(started);
        const minutes_here: f32 = @floatCast(@max(elapsed_ms - judging_ms, 0) / 60_000.0);
        const minutes: f32 = minutes_before + minutes_here;
        // N4a's failures (`RecentRounds`): the episodes that lost the reference - a clip's end or the cap is a
        // character that survived, and counted one would keep the pushes from ever beginning.
        recent_rounds.add(dynaflow_run.decisionsARound(), measures.lost);
        minutes_told = minutes;
        const lived_seconds: f32 = _f32(dynaflow_run.decisionsARound()) * seconds_a_decision;
        const falls_every: f32 = lived_seconds / _f32(@max(measures.fell, 1));
        const statistics: track_gradient.Statistics = measures.statistics;
        // The window's terms read apart (`dynaflow.TermsRead`): tracking's own l - the regime the judge plays - or -1
        // in a window with no tracking chunk; the share of the decisions that earned below zero; the largest l.
        // Scored by N4a's kernels (`dynaflow.objective = .kernels`), T is SuperMimic's tracking total and no l is
        // measured.
        const terms_read: dynaflow.TermsRead = measures.terms;
        const tracking_distance: f32 = terms_read.trackingDistance() orelse -1;
        var terms_buffer: [160]u8 = undefined;
        const terms_said: []const u8 = switch (dynaflow_run.chunk_learner.options.objective) {
            .chunk_terms => bufPrint(&terms_buffer, "l {d:.4}; tracking's {d:.4} over {d} decisions; {d:.2}% below " ++
                "zero, the largest l {d:.1}", .{
                measures.mean_distance,
                tracking_distance,
                terms_read.tracking_decisions,
                100 * terms_read.belowZeroShare(),
                terms_read.largest_distance,
            }) catch "?",
            .kernels => "SuperMimic's tracking total - N4a's kernels",
            // By regime (D20): the tracking regime's chunks scored by the kernels, so the terms read are the others'.
            .by_regime => bufPrint(&terms_buffer, "by regime: N4a's kernels from t {d:.2}; below, l {d:.4}, " ++
                "{d:.2}% below zero, the largest l {d:.1}", .{
                dynaflow.tracking_regime_from,
                measures.mean_distance,
                100 * terms_read.belowZeroShare(),
                terms_read.largest_distance,
            }) catch "?",
        };
        say(io, "{s}  round {d}  {d:.1} min  {d} decisions  T {d:.4} a decision ({s}), {d} episodes ended, {d} " ++
            "lost the reference, {d} fell - falls every {d:.2} s; {d} chunks; regression {e:.3} -> {e:.3}; " ++
            "gradients' median norm {d:.3}, {d} clipped, {d} not finite", .{
            basename(folder),
            iteration,
            minutes,
            dynaflow_run.decisions,
            measures.mean_term,
            terms_said,
            measures.ended,
            measures.lost,
            measures.fell,
            falls_every,
            measures.chunks,
            measures.first_loss,
            measures.last_loss,
            statistics.median_norm,
            statistics.clipped,
            statistics.nonfinite,
        });
        // Where the round's time went (`dynaflow_learner.RoundTimes`), now and then.
        const says_times: bool = iteration % 48 == 8;
        if (says_times) {
            const times: dynaflow_learner.RoundTimes = measures.times;
            const training_fleet: *const track.Fleet = dynaflow_run.chunk_learner.fleet;
            // The brake's own reading (`rbt.PushBrake`): what holds the top where it is.
            say(io, "geno_trainer: {d} pushes given so far, {d} episodes begun fallen; the push top {d:.1} m/s, {d} " ++
                "of {d} watched pushes come back from so far; {d} slides of a reference with its push this round", .{
                training_fleet.pushes_given,
                training_fleet.fallen_starts,
                training_fleet.pushTopSpeed(),
                training_fleet.watched_pushes_came_back,
                training_fleet.watched_pushes_settled,
                measures.references_moved,
            });
            if (run_stream) |streamed| {
                streamed.sayTurns(io);
            }
            if (training_fleet.options.carry_on.isOn()) {
                const carried_starts: u64 = training_fleet.carried_starts;
                say(io, "geno_trainer: {d} episodes carried on so far, of {d} bodies left; {d:.1} cm on average " ++
                    "from the moment each went on by", .{
                    carried_starts,
                    training_fleet.bodies_left,
                    100 * training_fleet.carried_distance_sum / _f64(@max(carried_starts, 1)),
                });
            }
            if (dynaflow_run.recipe.going_on.share > 0) {
                var going_on: u32 = 0;
                for (training_fleet.goes_on) |goes_on| {
                    going_on += @intFromBool(goes_on);
                }
                say(io, "geno_trainer: {d} of the {d} characters go on when they stray, this round; the others are " ++
                    "put back", .{ going_on, training_fleet.goes_on.len });
            }
            if (dynaflow_run.recipe.rehearsal.share > 0) {
                say(io, "geno_trainer: {d} of the {d} chunks rehearsed this round - played as at play - {d} of them " ++
                    "cut short by a broken roll", .{
                    measures.rehearsed_chunks,
                    measures.chunks,
                    measures.failed_rehearsals,
                });
            }
            if (dynaflow_run.recipe.cuts_at_new_input) {
                say(io, "geno_trainer: {d} times this round a character was told something new, and its walk back " ++
                    "was cut there", .{measures.pieces_cut});
            }
            if (dynaflow_run.recipe.draws.saves_himself_apart_metres < inf(f32)) {
                const saving_steps: u32 = dynaflow_run.recipe.rehearsal.saving_steps;
                const how: []const u8 = if (saving_steps > 0)
                    "and were made from noise, as at play"
                else
                    "and drew from the whole range of flow times";
                say(io, "geno_trainer: {d} of the {d} chunks this round began with the pose off its reference's, " ++
                    "{s}", .{
                    measures.saving_chunks,
                    measures.chunks,
                    how,
                });
            }
            if (dynaflow_run.recipe.policy_rate_fall.to_hours > 0) {
                say(io, "geno_trainer: the policy's learning rate, {e:.2} this round", .{
                    dynaflow_run.chunk_learner.policyRate(),
                });
            }
            say(io, "geno_trainer: round {d}'s time - rows {d:.0} ms, policy {d:.0} ms, physics {d:.0} ms, the walk " ++
                "back {d:.0} ms, regression {d:.0} ms", .{
                iteration,
                times.rows_ms,
                times.policy_ms,
                times.physics_ms,
                times.walk_ms,
                times.regression_ms,
            });
        }
        // The shortcut's line, where the recipe teaches the policy to jump (DF13): the chunks that jumped, those whose
        // target a broken roll left unmade, and how far the jumps landed from X1* - their l in its parts (F2b).
        if (dynaflow_run.recipe.shortcut.share > 0) {
            const jumps_l: dynaflow.TermParts = measures.jump_parts.mean();
            say(io, "geno_trainer: DynaFlow+'s shortcut - {d} of the {d} chunks jumped, {d} played as ordinary " ++
                "chunks (a target's roll broke); their l {d:.4} a decision - the squared term {d:.4}, the world " ++
                "positions {d:.4}, the feet's slip {d:.4}, the choice's rate {d:.4}", .{
                measures.jumped_chunks,
                measures.chunks,
                measures.failed_jumps,
                jumps_l.total(),
                jumps_l.squared,
                jumps_l.world_positions,
                jumps_l.feet_slip,
                jumps_l.choice_rate,
            });
        }
        // Self-teaching's line, where the recipe asks for it (D3): the chunks whose X_1 was the policy's own best, and
        // how far they landed from it - their l in its parts (F2b).
        if (dynaflow_run.recipe.self_teaching.share > 0) {
            const taught_l: dynaflow.TermParts = measures.self_taught_parts.mean();
            say(io, "geno_trainer: DynaFlow+'s self-teaching - {d} of the {d} chunks taught by the policy's own " ++
                "best of {d}, {d} kept the reference's (no candidate made); their l {d:.4} a decision - the squared " ++
                "term {d:.4}, the world positions {d:.4}, the feet's slip {d:.4}, the choice's rate {d:.4}", .{
                measures.self_taught_chunks,
                measures.chunks,
                dynaflow_run.recipe.self_teaching.candidates,
                measures.failed_self_teaching,
                taught_l.total(),
                taught_l.squared,
                taught_l.world_positions,
                taught_l.feet_slip,
                taught_l.choice_rate,
            });
        }
        // The chunks that aim at the reference, where the recipe weighs his hips' velocity: their l in its parts, so
        // that the term's share is seen beside the others'.
        if (dynaflow_run.recipe.aux.root_velocity > 0) {
            const reference_l: dynaflow.TermParts = measures.reference_parts.mean();
            say(io, "geno_trainer: the chunks aimed at the reference - their l {d:.4} a decision: the squared term " ++
                "{d:.4}, the world positions {d:.4}, his hips' velocity {d:.4}, the feet's slip {d:.4}, the " ++
                "choice's rate {d:.4}", .{
                reference_l.total(),
                reference_l.squared,
                reference_l.world_positions,
                reference_l.root_velocity,
                reference_l.feet_slip,
                reference_l.choice_rate,
            });
        }
        // What his joints spent in those chunks, where the recipe charges it: as the course reads it, and its share of
        // l.
        const aux: dynaflow.AuxWeights = dynaflow_run.recipe.aux;
        if (aux.countsEffort()) {
            const reference_l: dynaflow.TermParts = measures.reference_parts.mean();
            const mass: f32 = rbt.characterMass(dynaflow_run.model);
            const torque_a_kilogram: f32 = if (aux.torque > 0) @sqrt(reference_l.torque / aux.torque) else 0;
            const power_a_kilogram: f32 = if (aux.power > 0) reference_l.power / aux.power else 0;
            const accelerations: f32 = if (aux.acceleration > 0) reference_l.acceleration / aux.acceleration else 0;
            say(io, "geno_trainer: what his joints spent there - {d:.1} N m an axis (root mean square), {d:.2} W a " ++
                "kilogram and {d:.1} rad/s^2, {d:.4}, {d:.4} and {d:.4} of their l", .{
                mass * torque_a_kilogram,
                power_a_kilogram,
                @sqrt(accelerations),
                reference_l.torque,
                reference_l.power,
                reference_l.acceleration,
            });
            if (aux.pull > 0) {
                say(io, "geno_trainer: the force that takes him along pulled there, its eased square {d:.3} of his " ++
                    "weight on the mean, {d:.4} of their l", .{ reference_l.pull / aux.pull, reference_l.pull });
            }
        }
        // The critic's line, N4a's (`saySimulatorGradientLine`), where the window's end is valued by one.
        // And its explained variance of the round's targets; the window walked as a lambda-return where it was (D30a).
        if (dynaflow_run.chunk_learner.critic) |window_critic| {
            const walked: []const u8 = if (measures.lambda_return) "; the window walked as a lambda-return" else "";
            say(io, "geno_trainer: DynaFlow+'s critic - the window's ends valued {d:.2} on average (the window's " ++
                "constant {d:.2}, the ceiling {d:.1}); its values explained {d:.3} of the round's targets before " ++
                "its fit, whose loss {e:.3} at the round's first step, {e:.3} at its last, {d} rows left out; {d} " ++
                "ends and {d} starts not finite, {d} rounds failed{s}", .{
                measures.critic_end_value,
                statistics.alive_value,
                window_critic.critic.ceiling,
                measures.critic_explained_variance,
                measures.critic_fit.first_loss,
                measures.critic_fit.last_loss,
                measures.critic_fit.rows_left_out,
                window_critic.nonfinite_ends,
                window_critic.nonfinite_starts,
                window_critic.failed_rounds,
                walked,
            });
        }
        const past_rounds: bool = controls.stop_after_training_rounds > 0 and
            iteration >= controls.stop_after_training_rounds;
        const past_hours: bool = controls.stop_after_hours > 0 and minutes / 60.0 >= controls.stop_after_hours;
        const ends: bool = past_rounds or past_hours or try isStopAsked(gpa, io, folder);
        const is_judged: bool = controls.judge.judgesAt(iteration) or ends;
        if (is_judged) {
            const judging_start: ClockReading = .now(machine_share);
            try judgeDynaFlow(
                gpa,
                io,
                folder,
                &dynaflow_run,
                run_clips,
                starts_seconds,
                &judgements,
                probe,
                &recoveries,
                iteration,
                minutes,
                false,
            );
            try judgeDynaFlowGeneration(
                gpa,
                io,
                folder,
                &dynaflow_run,
                run_clips,
                &generations,
                iteration,
                minutes,
                captures,
            );
            if (run_course) |*course| {
                try course.judge(io, folder, RunCourse.judgedOf(&dynaflow_run), iteration, minutes, .{});
            }
            // Best of N's probe at the last judgement alone (F4): some twelve minutes a judgement.
            if (ends) {
                try probeDynaFlowReturns(
                    gpa,
                    io,
                    folder,
                    &dynaflow_run,
                    run_clips,
                    starts_seconds,
                    &returns,
                    iteration,
                    minutes,
                );
            }
            try saveChunkPolicyFile(gpa, io, folder, &dynaflow_run, iteration, minutes, true);
            saved_at_minutes = minutes;
            judging_ms += ClockReading.now(machine_share).workingMsSince(judging_start);
            const scales: track.SuperMimicScales = geno.tracking_task.super_mimic;
            const success: ?lab.JudgeLog.SuperMimicSuccess =
                lab.JudgeLog.superMimicSuccess(judgements.items, judged_labels, scales, success_bar);
            if (success) |reached| {
                if (!success_said) {
                    success_said = true;
                    say(io, "SUCCESS at round {d}: every clip completed and their mean normalised return {d:.2} or " ++
                        "more, {d} judgements running (here {d:.3}) - after {d:.1} training minutes, {d} decisions", .{
                        reached.batch,
                        success_bar.normalised_return,
                        success_bar.judgements_in_a_row,
                        reached.mean_normalised_return,
                        reached.training_minutes,
                        reached.batch * dynaflow_run.decisionsARound(),
                    });
                }
            }
        }
        if (ends) {
            say(io, "geno_trainer: finished at round {d}, {d:.1} minutes trained, {d} decisions", .{
                iteration,
                minutes,
                dynaflow_run.decisions,
            });
            return .finished;
        }
        // Saved between judgements too, and kept under its round where the run's controls ask.
        const is_checkpoint: bool = lab.keepsPolicyAt(controls.checkpoint_every_iterations, iteration);
        const is_save_due: bool = minutes - saved_at_minutes >= controls.save_minutes;
        if (!is_judged and (is_checkpoint or is_save_due)) {
            try saveChunkPolicyFile(gpa, io, folder, &dynaflow_run, iteration, minutes, is_checkpoint);
            saved_at_minutes = minutes;
        }
    }
}

/// A SUPERTRACK RUN, once its parameters are accepted: the GPU, Geno and the run's clips set up, the training fleet
/// and the learner made, the folder's state resumed, the characters put on the device where the run asks
/// (`putCharactersOnDevice`), the run's first lines said (`sayRunAtStart`), then training round after round until
/// the run ends (`trainSuperTrack`), and the last save. Every pipe on the device - the learner's, the simulator's -
/// keeps to `machine_share`, the physics' tasks within its share of the cores, and the run's clocks leave its rests
/// out. Errors and refusals end the run as `runTraining`'s do.
fn runSuperTrack(
    gpa: Allocator,
    io: Io,
    report_interval_ms: f64,
    arena_state: *ArenaAllocator,
    folder: []const u8,
    run: lab.GenoRun,
    settings: lab.SuperTrackLearner,
    machine_share: *z.MachineShare,
    kernel_check: KernelCheckAtStart,
    start_mode: SuperTrackStart,
    judged_policy_path: []const u8,
    g2_captures_folder: []const u8,
    player_path: []const u8,
    watch: RunCourse.Watch,
) !Exit {
    const arena: Allocator = arena_state.allocator();
    // A stop file left from an earlier run, cleared before training - never by `--judge-saved`, which trains nothing
    // and leaves the folder as it was (a stop file there may be meant for a run under way).
    const trains: bool = start_mode != .judge_saved;
    if (trains) {
        const stale_stop_path: []const u8 = try runFilePath(arena, folder, .stop);
        try native_os.deleteFileIfPresent(io, stale_stop_path);
    }
    // The learner's settings away from the foundation (B698), said before anything else of the run: a recipe's line
    // copied wrong shows the night it runs.
    var differences: Io.Writer.Allocating = .init(arena);
    const difference_count: usize = try lab.writeFoundationDifferences(settings, &differences.writer);
    say(io, "geno_trainer: the learner's settings away from the foundation ({d}): {s}", .{
        difference_count,
        differences.written(),
    });

    // The GPU, without a window: the networks train there.
    const screen_side: u32 = 64;
    try vulkan_host.startHeadlessWithScreen(screen_side, screen_side);
    defer _ = vulkan_host.shutdown();
    const device: wgpu.DeviceHandle = wgpu.initDevice();
    const queue: wgpu.QueueHandle = wgpu.getQueue(device);
    // The learner's pipe, its pipelines made in the call: the device's driver compiles each kernel from the module's
    // SPIR-V as its pipeline is made. The time it takes, its buffers' making with it, is said - so that two builds of
    // the kernels compare at their start as well as in their rounds.
    const pipe_started_ms: f64 = wgpu.nowMs();
    var pipe: z.Compute(zn_mlp) = try .initGpu(gpa, device, queue, &kernelEntries());
    defer pipe.deinit();
    const pipe_seconds: f64 = (wgpu.nowMs() - pipe_started_ms) / 1000;
    say(io, "geno_trainer: the learner's pipe made - its buffers and its {d} kernels' pipelines - in {d:.1} s", .{
        zn_mlp.kernels.len,
        pipe_seconds,
    });
    if (!try checkKernelsAtStart(gpa, io, &pipe, kernel_check)) {
        return .kernels_differ;
    }
    try chooseDenseProducts(gpa, io, &pipe, run.controls.dense_products, kernel_check);
    pipe.shareMachine(machine_share);

    // His joints driven as the recipe says, where DynaFlow+ learns (`Recipe.drive`).
    const drive: geno.Drive = if (settings.dynaflow.enabled) settings.dynaflow.drive else .{};
    var body: GenoBody = undefined;
    try body.init(gpa, drive);
    defer body.deinit();
    const model: *rbt.Model = &body.imported.model;
    // A run that makes a kinematic flow's motion: the flow's phase first, on this pipe, before the learner lays its
    // own buffers out (`runFlowPhase`) - or its rollouts read back, when the run resumes after it. Its rollouts are
    // the clips tracked (`track_rollouts`), or only written beside the motion's own (`track_mocap`); its get-ups baked
    // as ways, where it bakes them, are the run's last clips (`lab.FlowReference.getup_ways`).
    var phase_clips: ?FlowPhaseClips = null;
    defer if (phase_clips) |*made| {
        made.deinit(gpa);
    };
    const reference: lab.ReferenceMotion = run.task.reference;
    const database: lab.GetUpDatabase = run.task.getup_database;
    if (reference.source == .kinematic_flow) {
        phase_clips = try runFlowPhase(gpa, io, folder, &pipe, &body, reference.flow, database);
    }
    // THE FLOW KEPT FOR THE TRACKER (`lab.LiveGetUps`), from the run's own flow file - before the learner lays its
    // networks out, while the pipe's buffers are the flow's to encode the takes in (`keptFlowOf`).
    const keeps_the_flow: bool = reference.source == .kinematic_flow and reference.flow.live_getups.batch > 0;
    var flow_kept: ?FlowKept = null;
    defer if (flow_kept) |*kept| {
        kept.deinit(gpa);
    };
    if (keeps_the_flow) {
        flow_kept = try keptFlowOf(gpa, io, folder, &pipe, &body, reference.flow, database);
        try writeKeptFlow(gpa, io, folder, &flow_kept.?);
    }
    const tracks_rollouts: bool = reference.source == .kinematic_flow and reference.flow.then == .track_rollouts;
    var flow_clips_made: ?*const FlowClips = null;
    var getups_made: ?*const FlowClips = null;
    if (phase_clips) |*made| {
        flow_clips_made = if (tracks_rollouts) &made.rollouts else null;
        getups_made = &made.getups;
    }
    // A STREAM's slots, in the rollouts' place (`RunStream`): what the fleet trains on where the recipe names one.
    const streams: bool = run.task.stream.isOn();
    const share: f32 = machine_share.share;
    var run_stream: RunStream = undefined;
    if (streams) {
        const threads: u32 = physicsThreads(settings.physics_threads, share);
        run_stream.init(gpa, io, &body, run, settings, threads) catch |err| {
            if (err == error.RunRefused) {
                return .refused;
            }
            return err;
        };
        flow_clips_made = &run_stream.slots;
    }
    defer if (streams) {
        run_stream.deinit();
    };
    // The get-up database, where the tracker tracks it: its takes copied onto Geno, each with its mirror image where
    // the run trains the motion's (`makeDatabaseClips`).
    var database_clips: ?FlowClips = null;
    defer if (database_clips) |*made| {
        made.deinit(gpa);
    };
    if (database.tracked) {
        database_clips = try makeDatabaseClips(gpa, io, &body, database, run.task.variants.mirrored);
    }
    const database_made: ?*const FlowClips = if (database_clips) |*made| made else null;
    // The kept rises made ways, where the recipe reads them (`makeKeptRiseClips`).
    var kept_rise_clips: ?FlowClips = null;
    defer if (kept_rise_clips) |*made| {
        made.deinit(gpa);
    };
    if (run.task.kept_rises.isOn()) {
        kept_rise_clips = try makeKeptRiseClips(gpa, io, &body, run.task.kept_rises, run.task.variants.mirrored);
    }
    const kept_rises_made: ?*const FlowClips = if (kept_rise_clips) |*made| made else null;
    // The run's clips: the first of Geno's, as many as its motion names (`lab.GenoMotion.clipLabels`), then their
    // variants (`RunClips`) - with several, each character keeping its own (`track.ClipAssignment.by_character`), so
    // a harder clip gets its share of the time - then a flow's rollouts, the database's takes, the kept rises, and
    // last the flow's get-ups baked as ways.
    // The live get-ups' slots, the run's last clips (`LiveSlots`): as many as the recipe asks, each a live get-up's
    // frames at the takes' frame time. They outlive the fleet, which holds their clips.
    var live_slots: ?LiveSlots = null;
    defer if (live_slots) |*slots| {
        slots.deinit(gpa);
    };
    if (flow_kept) |*kept| {
        const live: lab.LiveGetUps = reference.flow.live_getups;
        const frame_seconds: f32 = kept.pose_statistics.frame_seconds;
        const slot_frames: usize = liveGetUpFrames(live, frame_seconds);
        live_slots = try LiveSlots.init(gpa, model, live.slots, slot_frames, frame_seconds);
    }
    const slots_made: ?*const LiveSlots = if (live_slots) |*slots| slots else null;
    const motion: lab.GenoMotion = run.task.motion;
    const run_variants: lab.ClipVariants = run.task.variants;
    var run_clips: RunClips = try .init(
        gpa,
        &body,
        motion,
        run_variants,
        flow_clips_made,
        database_made,
        kept_rises_made,
        getups_made,
        slots_made,
    );
    defer run_clips.deinit(gpa);
    if (live_slots) |*slots| {
        slots.first_clip = run_clips.firstSlotClip();
    }
    const clips: []const *const dance.Clip = run_clips.clips;
    const clip_labels: []const []const u8 = run_clips.labels;
    const character_count: usize = settings.characters;
    const variants: lab.ClipVariants = run.task.variants;
    var fleet_options: track.Fleet.Options = superTrackFleetOptions(settings, variants, &body, clips.len, share);
    if (streams) {
        fleet_options.slots = true;
        const names_one: bool = judged_policy_path.len > 0;
        const policy_path: []const u8 = if (names_one) judged_policy_path else settings.dynaflow.start_from;
        const boxes_of_policy: ?[]const ?rbt.RotationBox = try policyBoxes(arena, io, policy_path);
        fleet_options.rotation_boxes = boxes_of_policy orelse run_stream.rotation_boxes;
        fleet_options.task.ground = run_stream.ground();
        // The force that takes some or all of them along, if one does, and the leader's push that the others get.
        const pushes_share: f32 = run.task.stream.pushes_share;
        const force: track.Help = run.task.stream.taken_along;
        const takes_along: bool = force.holds();
        fleet_options.task.help = if (takes_along) force else .{ .leaders_share = pushes_share };
        fleet_options.task.help.others_leaders_share = pushes_share;
        const has_a_ground: bool = fleet_options.task.ground != null;
        const plays_on_the_floor: bool = !settings.dynaflow.enabled or asksForRollouts(&settings.dynaflow);
        if (has_a_ground and plays_on_the_floor) {
            say(io, "geno_trainer: refused: task.stream.land: learner.supertrack.dynaflow alone learns on it, and " ++
                "without the rollouts it plays on a flat floor (generation, getup, getup_fall, steering: 0)", .{});
            return .refused;
        }
    }
    // DynaFlow+'s action form, where its switch is on (`robot_dynaflow_trainer.Recipe.command`; dynaflow_plan.md 5.3a).
    if (settings.dynaflow.enabled) {
        fleet_options.command = settings.dynaflow.command;
        // How far each pose is from its reference's, where the learner or the stream goes by it.
        const saves_apart: f32 = settings.dynaflow.draws.saves_himself_apart_metres;
        const answers_apart: f32 = run.task.stream.answers_apart_metres;
        fleet_options.measures_quality = @min(saves_apart, answers_apart) < inf(f32);
        // Its deviation end, where the recipe sets one (`Recipe.deviation_end`): the root that far from its reference's
        // ends an episode, beside SuperMimic's fall (`track.Task.drift_end`).
        const ends_at_a_deviation: bool = settings.dynaflow.deviation_end > 0;
        if (ends_at_a_deviation) {
            fleet_options.task.drift_end = settings.dynaflow.deviation_end;
        }
        // Its episodes carried on, on the bodies others left (`Recipe.carry_on`); its pushes' brake
        // (`Recipe.brake_counts_falls`).
        fleet_options.carry_on = settings.dynaflow.carry_on;
        // How far his limbs' stiffnesses reach (`Recipe.stiffness_octaves`).
        fleet_options.task.gains.stiffness_octaves = settings.dynaflow.stiffness_octaves;
        // How fast his joints' springs swing by themselves (`Recipe.drive`), whose flywheels his body has already.
        fleet_options.task.gains.frequency = drive.hertz;
        fleet_options.brake_counts_falls = settings.dynaflow.brake_counts_falls;
        // The heading and the path behind each character, as its policy reads them after its sites.
        fleet_options = settings.dynaflow.draws.afterSites().fleetOptions(fleet_options);
    }
    // A run tracking a flow's rollouts starts its characters on them alone: the motion capture before them is the
    // judge's (`RunClips.firstTrainedClip`); a run with get-ups baked as ways never starts on them, its last clips.
    fleet_options.first_trained_clip = run_clips.firstTrainedClip();
    fleet_options.trained_clip_end = run_clips.trainedClipEnd();
    // The starts held for the judged clips and their mirror images, where the run trains on them: a run tracking a
    // flow's rollouts keeps its judged clips for the judge alone.
    const holds_judged_starts: bool = settings.judged_start_share > 0;
    if (holds_judged_starts and run_clips.firstTrainedClip() > 0) {
        say(io, "geno_trainer: refused: learner.supertrack.judged_start_share: this run trains on a flow's " ++
            "rollouts, its judged clips the judge's alone - no start is held for them", .{});
        return .refused;
    }
    fleet_options.judged_start_share = settings.judged_start_share;
    fleet_options.judged_clip_end = run_clips.judgedClipEnd();
    const fleet: *track.Fleet = try .init(gpa, model, clips, fleet_options);
    // The physics' tasks on the trainer's own threads: the same numbers, sooner.
    fleet.physics_io = io;
    defer fleet.deinit();

    // The clips' labels, as every judgement and probe line names them, and which of them are judged: a stream's slots,
    // written again every round, are counted by the stream's own table.
    const told_labels: []const []const u8 = if (streams) clip_labels[0..run_clips.judged_count] else clip_labels;
    var progress: SuperTrackProgress = .{
        .clip_labels = told_labels,
        .judged_clip_count = run_clips.judged_count,
        .mirrored_clip_count = run_clips.mirrored_count,
        .kept_state_checkpoints = run.controls.kept_state_checkpoints,
        .machine_share = machine_share,
        .minutes_a_round = run.controls.minutes_a_round,
    };
    const clips_fit: bool = told_labels.len <= SuperTrackProgress.most_clips;
    assertf(clips_fit, @src(), "{d} clips; the progress keeps {d}", .{
        told_labels.len,
        SuperTrackProgress.most_clips,
    });
    defer progress.log.deinit(gpa);
    defer progress.judgements.deinit(gpa);
    defer progress.recoveries.deinit(gpa);
    defer progress.student_judgements.deinit(gpa);
    defer progress.student_recoveries.deinit(gpa);
    defer progress.student_one_step_judgements.deinit(gpa);
    defer progress.returns.deinit(gpa);
    defer progress.times.deinit(gpa);
    defer if (progress.tripwire_start) |start| {
        gpa.free(start.parameters);
    };
    defer for (progress.kernel_totals) |totals| {
        totals.deinit(gpa);
    };
    try progress.log.appendSlice(gpa, lab.SuperTrackLog.header);
    try progress.times.appendSlice(gpa, lab.RoundTimeLog.header);
    // The servo alone on the training fleet first, the baseline the learner's falls are read against - but on a
    // stream, whose slots end long before it would.
    if (!streams) {
        const servo_steps: usize = 200;
        progress.servo_seconds_to_failure = try servoSecondsToFailure(gpa, fleet, character_count, servo_steps);
    }
    // The features' normaliser from the reference clips themselves (SuperTrack's way) - over every clip of the run,
    // so the get-up's lying and the dance's steps are both typical to it: fixed before the first step. The live
    // get-ups' slots are left out: they hold a standing pose until their first get-up, and get-ups like the database's
    // after. A resumed run takes the one its state file saved instead.
    // Of a stream, the rounds it played first: a slot holds one second.
    const measured_clips: []const *const dance.Clip =
        if (streams) run_stream.sampleClips() else clips[0..run_clips.firstSlotClip()];
    const normalizer: latent.Normalizer = try latent.measureClipNormalizer(gpa, model, measured_clips);
    defer gpa.free(normalizer.mean);
    defer gpa.free(normalizer.spread);
    // DYNAFLOW+ IN THE LEARNER's PLACE where the recipe's switch is on (dynaflow_plan.md DF8): the same fleet, clips
    // and normaliser, the chunk learner on the pipe (`runDynaFlow`).
    if (settings.dynaflow.enabled) {
        return runDynaFlow(
            gpa,
            io,
            folder,
            run,
            &pipe,
            model,
            fleet,
            normalizer,
            &run_clips,
            if (streams) &run_stream else null,
            machine_share,
            start_mode,
            judged_policy_path,
            &body.imported,
            g2_captures_folder,
            player_path,
            watch,
        );
    }
    // THE PIPE CLEARED for the learner. Three jobs have written its buffers before it: the kernels' check at the start,
    // and in a flow's run the flow's phase and the flow kept for the live get-ups - each laying its regions from offset
    // 0, as the learner will. Whatever the learner reserves and never writes - a statistic of a part it lacks - would
    // read their numbers: the seventh night's log read the flow's weights there. Cleared, the learner starts as it
    // does on a fresh device.
    z.kit_mlp.clearBuffers(zn_mlp, &pipe);
    const learner: *SuperTrackLearner = try .init(gpa, &pipe, fleet, normalizer, settings.options());
    defer learner.deinit();
    // The folder's state carried on from; or, at the run's first start, another run's tracker where the recipe
    // names one (`lab.SuperTrackLearner.start_from`) - never over a run's own state.
    const resume_outcome: ResumeOutcome = try resumeSuperTrack(gpa, arena, io, folder, learner, &progress);
    switch (resume_outcome) {
        .refused => return .refused,
        .resumed => {},
        .first_start => if (settings.start_from.len > 0) {
            startTrackerFromFile(gpa, arena, io, learner, settings.start_from) catch |err| {
                if (err == error.StartFileRefused) {
                    return .refused;
                }
                return err;
            };
        },
    }
    // The characters on the device, when the run asks for them (`lab.TrainingPhysics.device`): the simulator on the
    // learner's own device, after the resume - its clock is the learner's count of acting steps, which the state
    // file restores.
    var characters_on_device: ?DeviceCharacters = null;
    defer if (characters_on_device) |*characters| {
        characters.deinit(gpa);
    };
    if (settings.physics == .device) {
        putCharactersOnDevice(
            gpa,
            io,
            device,
            queue,
            model,
            fleet,
            learner,
            settings,
            &progress,
            &run_clips,
            machine_share,
            &characters_on_device,
        ) catch |err| {
            if (err == error.RunRefused) {
                return .refused;
            }
            return err;
        };
    }
    const device_characters: ?*DeviceCharacters = if (characters_on_device) |*characters| characters else null;
    // THE FLOW BESIDE THE TRACKER (`LiveFlow`): the kept flow laid after everything the learner uses, now that its
    // acting rows and its candidates' are laid too - and tried at once on lying frames of the takes.
    var live_flow: ?LiveFlow = null;
    defer if (live_flow) |*beside| {
        beside.deinit();
    };
    if (flow_kept) |*kept| {
        live_flow = try layLiveFlow(gpa, io, &pipe, learner, kept, reference.flow);
        try tryLiveFlowOnTheTakes(&live_flow.?, gpa, io, &pipe);
    }
    // THE LIVE GET-UPS' LOOP (`LiveGetUpLoop`), once a round from the first: the characters live on the device (the
    // ways' machinery is the teacher's planners', and they look ahead there), the slots in the run's clips.
    var live_loop: ?LiveGetUpLoop = null;
    defer if (live_loop) |*loop| {
        loop.deinit(gpa);
    };
    if (live_flow) |*beside| {
        const characters: *DeviceCharacters = device_characters orelse {
            say(io, "geno_trainer: refused: task.reference.flow.live_getups - the characters live on the device " ++
                "(learner.supertrack.physics .device)", .{});
            return .refused;
        };
        const slots: *LiveSlots = &live_slots.?;
        const teacher: lab.Teacher = settings.teacher;
        const simulator: *const robotgpu_host.Sim = &characters.simulator;
        live_loop = try LiveGetUpLoop.init(gpa, io, folder, &body, beside, slots, learner, teacher, simulator);
        // A rise on a slot is a live one, in the rises' counts by origin (`track.RiseOrigin`).
        if (characters.ways) |*planner_ways| {
            planner_ways.first_slot_clip = slots.first_clip;
        }
        const live_getups: lab.LiveGetUps = reference.flow.live_getups;
        say(io, "geno_trainer: the live get-ups - a round's still falls given up to {d} get-ups of {d:.1} s, each " ++
            "the best of {d} sampled and {d} baked on Geno, in {d} slots, each busy while its character plays it " ++
            "and {d} decisions after", .{
            live_getups.bodiesPerBatch(),
            live_getups.seconds,
            live_getups.candidates,
            live_getups.bakedCount(),
            slots.states.len,
            slots.span_decisions,
        });
    }
    const live_loop_now: ?*LiveGetUpLoop = if (live_loop) |*loop| loop else null;
    // THE RUN's TIME (`lab.RoundTimeLog`): both pipes time their dispatches on the device - by phase, or one by one
    // for a run that asks for its kernels' times - and the learner and the simulator tell the host's clock each
    // phase they enter.
    const times_kernels: bool = run.controls.kernel_times;
    const marks_per_dispatch: u32 = 1 << 17;
    // By phase, each submission's segments take a mark each and one more: room for 32,000 submissions a round, a
    // round's decisions, its replans' lookaheads and its training many times over.
    const marks_per_round: u32 = 1 << 16;
    const timing_options: z.TimingOptions = if (times_kernels)
        .{ .mark_capacity = marks_per_dispatch, .per_dispatch = true }
    else
        .{ .mark_capacity = marks_per_round };
    const device_is_timed: bool = try pipe.enableTimings(timing_options);
    learner.phase_clock = &progress.clock;
    if (device_characters) |characters| {
        _ = try characters.simulator.pipe.enableTimings(timing_options);
        characters.simulator.phase_clock = &progress.clock;
    }
    if (!device_is_timed) {
        say(io, "geno_trainer: this device writes no compute timestamps - time.csv holds the host's times alone", .{});
    }
    if (device_is_timed and times_kernels) {
        const learner_names: []const []const u8 = pipe.kernelNames();
        progress.kernel_totals[@backingInt(TimedPipe.learner)] = try KernelTotals.init(gpa, learner_names);
        if (device_characters) |characters| {
            const simulator_names: []const []const u8 = characters.simulator.pipe.kernelNames();
            progress.kernel_totals[@backingInt(TimedPipe.simulator)] = try KernelTotals.init(gpa, simulator_names);
        }
        say(io, "geno_trainer: every dispatch is timed - kernel_times.csv, written with each save", .{});
    }
    sayRunAtStart(io, folder, run, settings, learner, device_characters != null, &run_clips, machine_share);
    progress.started = .now(progress.machine_share);
    progress.saved_at_minutes = progress.minutes_before_this_start;
    progress.checkpointed_at_iteration = learner.training_rounds;
    // THE SAVED POLICY JUDGED, NOTHING TRAINED (`--judge-saved`): the folder's own state - or, where it holds none,
    // the tracker its recipe starts from (`start_from`), the file of networks another version of the trainer still
    // reads, where its state file is refused.
    if (start_mode == .judge_saved) {
        const holds_saved_policy: bool = resume_outcome == .resumed or settings.start_from.len > 0 or
            judged_policy_path.len > 0;
        if (!holds_saved_policy) {
            say(io, "geno_trainer: refused: --judge-saved - the folder holds no saved state, its recipe starts from " ++
                "no tracker, and no policy file is named (--policy)", .{});
            return .refused;
        }
        return judgeSavedSuperTrack(gpa, io, folder, learner, settings, &progress, run.controls, judged_policy_path);
    }

    const end_state: RunState = try trainSuperTrack(
        gpa,
        io,
        report_interval_ms,
        arena_state,
        folder,
        run,
        settings,
        learner,
        device_characters,
        live_loop_now,
        &progress,
    );
    _ = arena_state.reset(.retain_capacity);
    const final_arena: Allocator = arena_state.allocator();
    try saveSuperTrack(final_arena, io, folder, learner, settings, &progress, end_state);
    if (end_state == .stopped) {
        const consumed_stop_path: []const u8 = try runFilePath(final_arena, folder, .stop);
        try native_os.deleteFileIfPresent(io, consumed_stop_path);
    }
    say(io, "geno_trainer: {s} at round {d}, {d:.1} minutes trained", .{
        @tagName(end_state),
        progress.rounds,
        superTrackMinutes(&progress),
    });
    if (end_state == .failed_nonfinite) {
        say(io, "geno_trainer: {s} stopped being finite - the last saved state and checkpoints are from before", .{
            progress.nonfinite_cause,
        });
        // A run the watchdog stopped has failed, whatever it saved: a script running the trainer is told so.
        return .failed;
    }
    if (progress.tripwire_fired) |fired| {
        const fired_text: []const u8 = try fired.text(final_arena);
        say(io, "geno_trainer: a tripwire fired after the first rounds - {s}; the run learns nothing", .{fired_text});
        // A run that learns nothing has failed: the next run of a night starts instead.
        return .failed;
    }
    return .finished;
}

/// Whether `share` is a share of the machine a run can take (`--machine-share`): above 0, at most 1.
fn isMachineShare(share: f32) bool {
    return share > 0 and share <= 1;
}

/// What `settleForHours` changed, for `undo` as the program ends.
const SettledForHours = struct {
    console_mode: ?native_os.ConsoleMode,

    /// Gives the computer back its sleep, and the console its mode.
    fn undo(settled: SettledForHours) void {
        native_os.letComputerSleep();
        if (settled.console_mode) |mode| {
            native_os.restoreConsoleMode(mode);
        }
    }
};

/// A PROGRAM LEFT ALONE FOR HOURS (`native_os`): the computer kept awake while it runs - its screen still free to turn
/// off and its session to lock - the program out of power throttling, and the console's QuickEdit off, so that neither
/// sleep, a locked session nor a stray click stops or slows it; each undone by `SettledForHours.undo` as the program
/// ends. Said in one line after `opening` ("started"), with the date and time, which the console's later notes and the
/// logs' rows are read against.
fn settleForHours(io: Io, opening: []const u8) SettledForHours {
    const is_kept_awake: bool = native_os.keepComputerAwake();
    const is_unthrottled: bool = native_os.optOutOfPowerThrottling();
    const console_mode: ?native_os.ConsoleMode = native_os.turnOffConsoleQuickEdit();
    var started_buffer: [native_os.DateAndTime.most_text_bytes]u8 = undefined;
    const started: []const u8 = native_os.dateAndTimeNow(io).text(&started_buffer);
    const awake_note: []const u8 = if (is_kept_awake)
        "the computer kept awake while it runs"
    else
        "the computer's sleep left to its settings";
    const throttling_note: []const u8 = if (is_unthrottled)
        "the program out of power throttling"
    else
        "its power throttling left to the system";
    const quick_edit_note: []const u8 = if (console_mode != null)
        "the console's QuickEdit off"
    else
        "no QuickEdit to turn off";
    say(io, "geno_trainer: {s} {s} - {s}, {s}, {s}", .{
        opening,
        started,
        awake_note,
        throttling_note,
        quick_edit_note,
    });
    if (std.debug.runtime_safety) {
        say(io, "geno_trainer: BUILT WITH THE SAFETY CHECKS, its rounds half as long again - a night's trainers are " ++
            "built with -Dtrainer-fast=true", .{});
    }
    const settled: SettledForHours = .{ .console_mode = console_mode };
    return settled;
}

// ---- The night's queue ----
//
// A night trains several runs one after another, on a computer nobody watches. The queue (`--queue=<folder>`) is this
// program started once for all of them: it trains every run folder of the night's folder - the folders holding a
// `run.zon` - in the order of their names, each by a trainer of its own, this program again as `geno_trainer
// --run=<folder>`, and after each start decides what comes next as a person at the computer would. The trainer's exit
// and the state its run's status says after it give the start's verdict (`lab.startVerdict`):
//
//     the trainer's end                        its verdict        what the queue does
//     exit 0, the status finished              finished           the next run
//     exit 0, the status stopped               stopped            the queue's end if its deadline stopped the run;
//                                                                 the next run if a person's stop file did
//     exit 1                                   refused            the next run
//     exit 4                                   kernels_differ     the same run at once, its kernels' check skipped
//     exit 2, the status naming its failure    failed_itself      the next run: started again, it would fail again
//     anything else: exit 2 still training,    failed_machine     the same run after a minute, three times at most,
//       a crash, a signal, a silent trainer                       then the next run
//
// The queue passes on everything a trainer says - to its own console, and into the run's `console.txt`, each start
// under a line with its date and time - and keeps its own log of the starts and ends, `queue.txt` in the night's
// folder. At its deadline (`--hours`) it asks the running trainer to stop through the run's `stop` file - the trainer
// saves and ends, as it would for a person - and starts nothing more. A run whose status says it is done - finished,
// or failed of its own - is passed over, so a queue started again after an interruption carries on where the night
// stood, each run from its own folder.

/// THE QUEUE's CHOICES (`runQueue`): how often a run that failed for the machine's sake starts again, how long the
/// queue waits on a trainer, and how often it looks at one.
const QueueSettings = struct {
    /// How many times one run that failed for the machine's sake (`lab.StartVerdict.failed_machine`) is started
    /// again, at most: a fault that comes back every time is the run's own, and the night goes on without it.
    most_restarts: u32 = 3,
    /// The wait before such a start: long enough for a device whose driver reset itself to come back.
    restart_wait_seconds: u32 = 60,
    /// A trainer silent this long is held hung: ended, and counted as failed for the machine's sake. A trainer says
    /// something every few seconds (`--report-seconds`); its longest silences - its start's pipelines, a judgement -
    /// last minutes.
    most_silent_seconds: u32 = 20 * 60,
    /// How long a trainer asked to stop at the deadline has to save and end before the queue ends it.
    stop_grace_seconds: u32 = 15 * 60,
    /// How often the queue looks at the deadline and at the trainer's silence while the trainer says nothing.
    look_milliseconds: u32 = 1000,
    /// The room made for a trainer's output between two looks: a stream's buffer grows past it only for a longer
    /// line.
    stream_room_bytes: usize = 64 * 1024,
    /// Whether what a trainer says is shown on the queue's own console too, beside the run's console file.
    shows_trainer: bool = true,
};

/// What the queue gives every trainer it starts, as the queue itself was given them.
const TrainerOptions = struct {
    machine_share: f32,
    report_seconds: f32,
    /// Every run's dry run (`--dry-run`) rather than the run: its status read from the run's dry-run folder, its
    /// output kept in the run's `dry_run_console.txt`, and no run passed over as done.
    dry_run: bool,
};

/// Why the queue ended a trainer itself (`TrainerEnd`).
const EndedByQueue = enum {
    /// It did not: the trainer ended on its own.
    no,
    /// It said nothing for `QueueSettings.most_silent_seconds`.
    silence,
    /// Asked to stop at the deadline, it had not ended after `QueueSettings.stop_grace_seconds`.
    stop_unheeded,
};

/// How one start of a trainer ended (`trainOnce`).
const TrainerEnd = struct {
    /// Its exit code; null when it ended without one - by a signal, or ended by the queue.
    exit_code: ?u8,
    /// Whether the queue asked it to stop, at the deadline, while it ran.
    was_asked_to_stop: bool,
    ended_by_queue: EndedByQueue,
    /// The start's time on the wall clock.
    wall_seconds: i64,
};

/// How a run of the queue came out, for the queue's last lines.
const QueueOutcome = enum {
    /// Its status said it was done when the queue came to it: not started.
    done_before,
    finished,
    /// Stopped at the queue's deadline, its state saved.
    stopped_at_deadline,
    /// Stopped by its stop file, made by a person.
    stopped_by_its_file,
    refused,
    failed_itself,
    /// Aborted by a panic - its trace in its console - and never started again (`lab.StartVerdict.panicked`, E11).
    panicked,
    /// Failed for the machine's sake, as many times as a run is started again.
    given_up,
    /// Failed for the machine's sake as the deadline came - ended by the queue, or waiting to start again.
    failed_at_deadline,
    /// The deadline came before it.
    not_reached,

    fn text(outcome: QueueOutcome) []const u8 {
        return switch (outcome) {
            .done_before => "done before the queue came to it",
            .finished => "finished",
            .stopped_at_deadline => "stopped at the deadline, its state saved",
            .stopped_by_its_file => "stopped by its stop file",
            .refused => "refused - its reason in its console",
            .failed_itself => "failed of its own - its status names why",
            .panicked => "aborted by a panic - its trace in its console, never started again",
            .given_up => "given up after failing as often as a run starts again",
            .failed_at_deadline => "failed as the deadline came",
            .not_reached => "not reached before the deadline",
        };
    }
};

/// One run of the queue as `trainQueuedRun` leaves it.
const QueuedRun = struct {
    outcome: QueueOutcome,
    /// The times the queue started its trainer.
    starts: u32,
    /// Whether the deadline came while it ran, or waited to start again: nothing more starts.
    has_reached_deadline: bool,
};

/// A line of the queue's own log, after the date and time: on the console, and appended to `queue.txt`.
fn queueSay(
    io: Io,
    log: *native_os.AppendingFile,
    comptime format: []const u8,
    arguments: anytype,
) !void {
    var message_buffer: [448]u8 = undefined;
    const message: []const u8 = bufPrint(&message_buffer, format, arguments) catch "(a line too long to say)";
    var moment_buffer: [native_os.DateAndTime.most_text_bytes]u8 = undefined;
    const moment: []const u8 = native_os.dateAndTimeNow(io).text(&moment_buffer);
    var line_buffer: [512]u8 = undefined;
    // lint:off catch-suppression: cannot fail - the moment's 26 bytes, the message's 448 and the separators fit
    const line: []const u8 = bufPrint(&line_buffer, "{s}  {s}\n", .{ moment, message }) catch unreachable;
    // lint:off catch-suppression: the console first, a courtesy - a console gone ends nothing but the showing
    Io.File.stdout().writeStreamingAll(io, line) catch {};
    try log.append(io, line);
}

/// The state a run folder's `status.zon` says, or null when it has none that can be read. Memory: the file's text in
/// `arena`; the parser's scratch in `gpa`.
fn runStateIn(
    gpa: Allocator,
    arena: Allocator,
    io: Io,
    folder: []const u8,
) !?RunState {
    const status_text: [:0]const u8 = try readTextEndingInZero(arena, io, folder, RunFile.status.fileName()) orelse
        return null;
    const status: RunStatus = RunStatus.parse(gpa, arena, status_text) orelse return null;
    return status.state;
}

/// The queue's run folders in `queue_folder`, by name: its folders that hold a `run.zon` - a folder without one would
/// be given every default by its trainer. Memory: the names in `arena`; the listing's own in `gpa`.
fn queuedRunNames(
    gpa: Allocator,
    arena: Allocator,
    io: Io,
    queue_folder: []const u8,
) ![]const []const u8 {
    const folder_names: []const []const u8 = try folderNamesInOrder(gpa, arena, io, queue_folder);
    var names: ArrayList([]const u8) = .empty;
    for (folder_names) |name| {
        const folder: []const u8 = try pathIn(arena, queue_folder, name);
        const run_path: []const u8 = try runFilePath(arena, folder, .parameters);
        if (fileExists(io, run_path)) {
            try names.append(arena, name);
        }
    }
    return names.items;
}

/// PASSES ON WHAT A TRAINER SAID since the last call: each stream's whole lines - everything, at the end - written to
/// the queue's console (`shows_trainer`) and appended to the run's console file, then let go of. A line written in part
/// waits for its end, so that a line of one stream is never cut by the other's. The bytes passed on.
fn passWholeLines(
    io: Io,
    streams: *Io.File.MultiReader,
    console: *native_os.AppendingFile,
    is_end: bool,
    shows_trainer: bool,
) !usize {
    var passed_bytes: usize = 0;
    const stream_count: usize = 2;
    for (0..stream_count) |stream_index| {
        const reader: *Io.Reader = streams.reader(stream_index);
        const text: []const u8 = reader.buffered();
        const whole_length: usize = if (is_end)
            text.len
        else if (lastIndexOfScalar(u8, text, '\n')) |last_newline| last_newline + 1 else 0;
        if (whole_length == 0) {
            continue;
        }
        const whole_lines: []const u8 = text[0..whole_length];
        if (shows_trainer) {
            // lint:off catch-suppression: a console gone ends only the showing; the console file keeps every line
            Io.File.stdout().writeStreamingAll(io, whole_lines) catch {};
        }
        try console.append(io, whole_lines);
        // A trainer's last line without its end: ended here, so that the next start's line begins a line of its own.
        const is_line_unended: bool = whole_lines[whole_lines.len - 1] != '\n';
        if (is_line_unended) {
            try console.append(io, "\n");
        }
        reader.toss(whole_length);
        passed_bytes += whole_length;
    }
    return passed_bytes;
}

/// ONE START OF A TRAINER (`argv`), watched to its end: everything it says passed on as it comes
/// (`passWholeLines`), its stop file (`stop_path`) made once the deadline has come, and the trainer ended by the queue
/// if it stays silent too long or does not heed the stop (`QueueSettings`). The trainer reads nothing: its input is
/// the null device, so it never touches the queue's console's mode. How it ended (`TrainerEnd`). Memory: the streams'
/// buffers in `gpa`, freed before it returns.
fn trainOnce(
    gpa: Allocator,
    io: Io,
    environ_map: *const std.process.Environ.Map,
    argv: []const []const u8,
    stop_path: []const u8,
    console: *native_os.AppendingFile,
    deadline_unix_seconds: i64,
    settings: QueueSettings,
) !TrainerEnd {
    const started_unix_seconds: i64 = native_os.wallClockSeconds(io);
    var child: std.process.Child = try std.process.spawn(io, .{
        .argv = argv,
        .environ_map = environ_map,
        .stdin = .ignore,
        .stdout = .pipe,
        .stderr = .pipe,
    });
    // A trainer the queue ends itself, or one left by an error: ended here. Nothing for one already waited for.
    defer child.kill(io);
    var was_asked_to_stop: bool = false;
    var ended_by_queue: EndedByQueue = .no;
    // The streams are read inside their own block. A TRAINER STILL RUNNING AT ITS END IS ENDED FIRST, THEN ITS STREAMS
    // ARE LET GO: on Windows, this std's `MultiReader.deinit` waits, with no deadline, for a stream to say something or
    // to end before it gives up a read (`batchCancel`, lib/std/Io/Threaded.zig), so a trainer gone silent would hold
    // the queue for good. The trainer's end ends its streams, and the reads with them.
    {
        var streams_buffer: Io.File.MultiReader.Buffer(2) = undefined;
        var streams: Io.File.MultiReader = undefined;
        streams.init(gpa, io, streams_buffer.toStreams(), &.{ child.stdout.?, child.stderr.? });
        var streams_have_ended: bool = false;
        defer {
            if (!streams_have_ended) {
                child.kill(io);
            }
            streams.deinit();
        }
        const look: Io.Timeout = .{
            .duration = .{ .raw = .fromMilliseconds(settings.look_milliseconds), .clock = .awake },
        };
        var last_said: Io.Clock.Timestamp = .now(io, .awake);
        var asked_to_stop_at: ?Io.Clock.Timestamp = null;
        while (true) {
            // Waits until either stream has more, or a look's time has passed; the end once both have ended. Anything
            // heard is speech - a part of a line too: only nothing at all is silence. (The sixth night's queue counted
            // whole lines alone, and ended a trainer at the first part of a line after a long silence.)
            var has_heard: bool = true;
            const is_end: bool = if (streams.fill(settings.stream_room_bytes, look)) |_| false else |err| switch (err) {
                error.EndOfStream => true,
                error.Timeout => timed_out: {
                    has_heard = false;
                    break :timed_out false;
                },
                else => |other| return other,
            };
            const passed_bytes: usize = try passWholeLines(io, &streams, console, is_end, settings.shows_trainer);
            if (has_heard or passed_bytes > 0) {
                last_said = Io.Clock.Timestamp.now(io, .awake);
            }
            if (is_end) {
                streams_have_ended = true;
                break;
            }
            const is_past_deadline: bool = native_os.wallClockSeconds(io) >= deadline_unix_seconds;
            if (is_past_deadline and !was_asked_to_stop) {
                try writeWhole(gpa, io, stop_path, "the night's queue, at its deadline\n");
                was_asked_to_stop = true;
                asked_to_stop_at = Io.Clock.Timestamp.now(io, .awake);
            }
            if (asked_to_stop_at) |asked_at| {
                const is_unheeded: bool = asked_at.untilNow(io).raw.toSeconds() > settings.stop_grace_seconds;
                if (is_unheeded) {
                    ended_by_queue = .stop_unheeded;
                    break;
                }
            }
            const is_silent: bool = last_said.untilNow(io).raw.toSeconds() > settings.most_silent_seconds;
            if (is_silent) {
                ended_by_queue = .silence;
                break;
            }
        }
    }
    const was_ended_by_queue: bool = ended_by_queue != .no;
    const exit_code: ?u8 = if (was_ended_by_queue) null else waited: {
        const termination: std.process.Child.Term = try child.wait(io);
        break :waited switch (termination) {
            .exited => |code| code,
            .signal, .stopped, .unknown => null,
        };
    };
    const trainer_end: TrainerEnd = .{
        .exit_code = exit_code,
        .was_asked_to_stop = was_asked_to_stop,
        .ended_by_queue = ended_by_queue,
        .wall_seconds = native_os.wallClockSeconds(io) - started_unix_seconds,
    };
    return trainer_end;
}

/// THE QUEUE's WATCH TESTED ON A PROGRAM THAT IS NO TRAINER: the system's own shell says `begun`, then nothing for
/// `quiet_seconds`, then ends. It starts no program of its own, which would hold the streams past its end. Watched
/// under `settings`, `trainOnce`'s answer; what the console file then holds in `out_console`, its length in
/// `out_console_length`.
fn watchQuietShell(
    quiet_seconds: u32,
    settings: QueueSettings,
    out_console: *[256]u8,
    out_console_length: *usize,
) !TrainerEnd {
    const gpa: Allocator = testing.allocator;
    const io: Io = testing.io;
    var arena_state: ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    var scratch: testing.TmpDir = testing.tmpDir(.{});
    defer scratch.cleanup();
    const folder: []const u8 = try allocPrint(arena, ".zig-cache/tmp/{s}", .{&scratch.sub_path});
    const console_path: []const u8 = try allocPrint(arena, "{s}/console.txt", .{folder});
    const stop_path: []const u8 = try allocPrint(arena, "{s}/stop", .{folder});
    const argv: []const []const u8 = if (comptime builtin.os.tag == .windows) &.{
        "powershell.exe",
        "-NoProfile",
        "-Command",
        try allocPrint(arena, "'begun'; Start-Sleep -Seconds {d}", .{quiet_seconds}),
    } else &.{ "/bin/sh", "-c", try allocPrint(arena, "echo begun; exec sleep {d}", .{quiet_seconds}) };
    var environ_map: std.process.Environ.Map = try testing.environ.createMap(gpa);
    defer environ_map.deinit();
    var console: native_os.AppendingFile = try .open(io, console_path);
    defer console.close(io);
    const an_hour_on: i64 = native_os.wallClockSeconds(io) + 3600;
    const trainer_end: TrainerEnd =
        try trainOnce(gpa, io, &environ_map, argv, stop_path, &console, an_hour_on, settings);
    const console_text: []const u8 = (try readWhole(arena, io, console_path, out_console.len)).?;
    @memcpy(out_console[0..console_text.len], console_text);
    out_console_length.* = console_text.len;
    return trainer_end;
}

test "geno_trainer: the night's queue ends a trainer gone silent, and goes on at once" {
    // Silent for longer than the test may take: a queue held by the trainer's streams until the trainer ends of its own
    // - as on Windows until Dec 22 - comes back that late, and is seen by its time.
    const quiet_seconds: u32 = 40;
    const at_most_seconds: i64 = 25;
    var console: [256]u8 = undefined;
    var console_length: usize = 0;
    const settings: QueueSettings = .{ .most_silent_seconds = 5, .shows_trainer = false };
    const trainer_end: TrainerEnd = try watchQuietShell(quiet_seconds, settings, &console, &console_length);
    try expectEqual(EndedByQueue.silence, trainer_end.ended_by_queue);
    try expectEqual(@as(?u8, null), trainer_end.exit_code);
    try expect(!trainer_end.was_asked_to_stop);
    try expect(trainer_end.wall_seconds < at_most_seconds);
}

test "geno_trainer: a trainer that ends of its own is waited for, and what it said is in its console file" {
    var console: [256]u8 = undefined;
    var console_length: usize = 0;
    const settings: QueueSettings = .{ .shows_trainer = false };
    const trainer_end: TrainerEnd = try watchQuietShell(1, settings, &console, &console_length);
    try expectEqual(EndedByQueue.no, trainer_end.ended_by_queue);
    try expectEqual(@as(?u8, 0), trainer_end.exit_code);
    try expectEqualStrings("begun", trimEnd(u8, console[0..console_length], "\r\n"));
}

/// Waits `seconds`, a second at a time, unless the deadline comes first: whether it came.
fn waitUnlessDeadline(io: Io, seconds: u32, deadline_unix_seconds: i64) bool {
    const one_second: Io.Clock.Duration = .{ .raw = .fromSeconds(1), .clock = .awake };
    for (0..seconds) |_| {
        const is_past_deadline: bool = native_os.wallClockSeconds(io) >= deadline_unix_seconds;
        if (is_past_deadline) {
            return true;
        }
        // lint:off catch-suppression: a wait cut short only looks at the deadline sooner
        one_second.sleep(io) catch {};
    }
    return native_os.wallClockSeconds(io) >= deadline_unix_seconds;
}

/// The line that opens a start in the run's console file: its date and time, the start's number in this queue, and the
/// trainer's command.
fn sayStartInConsole(
    io: Io,
    console: *native_os.AppendingFile,
    start: u32,
    argv: []const []const u8,
) !void {
    var moment_buffer: [native_os.DateAndTime.most_text_bytes]u8 = undefined;
    const moment: []const u8 = native_os.dateAndTimeNow(io).text(&moment_buffer);
    var line_buffer: [1024]u8 = undefined;
    var line: Io.Writer = .fixed(&line_buffer);
    line.print("==== {s} - start {d} by the night's queue:", .{ moment, start }) catch return;
    for (argv) |argument| {
        line.print(" {s}", .{argument}) catch return;
    }
    line.writeAll(" ====\n") catch return;
    try console.append(io, line.buffered());
}

/// A duration on the wall clock as a person reads it: seconds under a minute, minutes under an hour, then hours - in
/// `buffer`.
fn durationText(seconds: i64, buffer: *[24]u8) []const u8 {
    const seconds_per_minute: i64 = 60;
    const seconds_per_hour: i64 = 3600;
    if (seconds < seconds_per_minute) {
        return bufPrint(buffer, "{d} s", .{seconds}) catch "?";
    }
    if (seconds < seconds_per_hour) {
        const minutes: f32 = _f32(seconds) / _f32(seconds_per_minute);
        return bufPrint(buffer, "{d:.1} min", .{minutes}) catch "?";
    }
    const hours: f32 = _f32(seconds) / _f32(seconds_per_hour);
    return bufPrint(buffer, "{d:.2} h", .{hours}) catch "?";
}

/// "1 start", "3 starts".
fn startsText(starts: u32, buffer: *[24]u8) []const u8 {
    const noun: []const u8 = if (starts == 1) "start" else "starts";
    return bufPrint(buffer, "{d} {s}", .{ starts, noun }) catch "?";
}

/// The words for a start's verdict (`lab.StartVerdict`) in the queue's log; a stop the queue asked for, at its
/// deadline, named as such.
fn verdictText(verdict: lab.StartVerdict, was_asked_to_stop: bool) []const u8 {
    return switch (verdict) {
        .finished => "finished - its limits reached",
        .stopped => if (was_asked_to_stop)
            "stopped at the queue's deadline, its state saved"
        else
            "stopped - its stop file",
        .refused => "refused - its reason in its console",
        .kernels_differ => "refused - the device's kernels differ from their CPU twin",
        .failed_itself => "failed of its own - its status names why",
        .panicked => "aborted - a panic, its trace in its console",
        .failed_machine => "failed for the machine's sake",
    };
}

/// The log's line on a start's end: its verdict, how the trainer ended, the state its status says, and how long it ran.
fn sayStartEnd(
    io: Io,
    log: *native_os.AppendingFile,
    name: []const u8,
    trainer_end: TrainerEnd,
    state_after: ?RunState,
    verdict: lab.StartVerdict,
) !void {
    var how_buffer: [32]u8 = undefined;
    const how: []const u8 = switch (trainer_end.ended_by_queue) {
        .no => if (trainer_end.exit_code) |code|
            bufPrint(&how_buffer, "exit {d}", .{code}) catch "an exit"
        else
            "ended without an exit code",
        .silence => "ended by the queue for its silence",
        .stop_unheeded => "ended by the queue, still running after its stop",
    };
    const state_text: []const u8 = if (state_after) |state| @tagName(state) else "none";
    var duration_buffer: [24]u8 = undefined;
    const duration: []const u8 = durationText(trainer_end.wall_seconds, &duration_buffer);
    try queueSay(io, log, "{s}: {s} ({s}, its status {s}) after {s}", .{
        name,
        verdictText(verdict, trainer_end.was_asked_to_stop),
        how,
        state_text,
        duration,
    });
}

/// ONE RUN OF THE QUEUE: its trainer started, and started again as each start's verdict asks (`lab.startVerdict`),
/// until the run is done, passed over, or the deadline comes. A run whose status says it is done is not started.
/// Memory: the paths, the trainer's arguments and the status's text in `arena`; `gpa` the streams' and the parsers'
/// scratch.
fn trainQueuedRun(
    gpa: Allocator,
    arena: Allocator,
    io: Io,
    environ_map: *const std.process.Environ.Map,
    executable: []const u8,
    folder: []const u8,
    name: []const u8,
    log: *native_os.AppendingFile,
    deadline_unix_seconds: i64,
    trainer_options: TrainerOptions,
    settings: QueueSettings,
) !QueuedRun {
    // A dry run's status and stop file are in the run's dry-run folder, which each dry run makes afresh; its console
    // beside it, in the run's folder.
    const is_dry_run: bool = trainer_options.dry_run;
    const status_folder: []const u8 = if (is_dry_run) try pathIn(arena, folder, RunFile.dry_run_folder) else folder;
    const state_before: ?RunState = try runStateIn(gpa, arena, io, folder);
    if (state_before) |state| {
        const is_done: bool = state == .finished or state == .failed_nonfinite or state == .failed_tripwire;
        if (is_done and !is_dry_run) {
            try queueSay(io, log, "{s}: done before - its status says {s}; not started", .{ name, @tagName(state) });
            const done_before: QueuedRun = .{ .outcome = .done_before, .starts = 0, .has_reached_deadline = false };
            return done_before;
        }
    }
    const console_path: []const u8 = if (is_dry_run)
        try pathIn(arena, folder, RunFile.dry_run_console)
    else
        try runFilePath(arena, folder, .console);
    var console: native_os.AppendingFile = try .open(io, console_path);
    defer console.close(io);
    const stop_path: []const u8 = try runFilePath(arena, status_folder, .stop);
    const run_argument: []const u8 = try allocPrint(arena, "--run={s}", .{folder});
    const share_argument: []const u8 = try allocPrint(arena, "--machine-share={d}", .{trainer_options.machine_share});
    const report_seconds: f32 = trainer_options.report_seconds;
    const report_argument: []const u8 = try allocPrint(arena, "--report-seconds={d}", .{report_seconds});
    // The trainer's command: the run, the queue's share and reports, a dry run's flag, then the kernels' check
    // skipped when a start asks for it.
    var argument_buffer: [6][]const u8 = undefined;
    var arguments: ArrayList([]const u8) = .initBuffer(&argument_buffer);
    arguments.appendSliceAssumeCapacity(&.{ executable, run_argument, share_argument, report_argument });
    if (is_dry_run) {
        arguments.appendAssumeCapacity("--dry-run");
    }
    const arguments_with_check: usize = arguments.items.len;
    arguments.appendAssumeCapacity("--skip-kernel-check");
    var starts: u32 = 0;
    var restarts: u32 = 0;
    var skips_kernel_check: bool = false;
    while (true) {
        const is_past_deadline: bool = native_os.wallClockSeconds(io) >= deadline_unix_seconds;
        if (is_past_deadline) {
            const outcome: QueueOutcome = if (starts == 0) .not_reached else .failed_at_deadline;
            const at_deadline: QueuedRun = .{ .outcome = outcome, .starts = starts, .has_reached_deadline = true };
            return at_deadline;
        }
        starts += 1;
        const argument_count: usize = if (skips_kernel_check) arguments.items.len else arguments_with_check;
        const argv: []const []const u8 = arguments.items[0..argument_count];
        try sayStartInConsole(io, &console, starts, argv);
        const check_note: []const u8 = if (skips_kernel_check) ", its kernels' check skipped" else "";
        try queueSay(io, log, "{s}: start {d}{s}", .{ name, starts, check_note });
        const trainer_end: TrainerEnd =
            try trainOnce(gpa, io, environ_map, argv, stop_path, &console, deadline_unix_seconds, settings);
        const state_after: ?RunState = try runStateIn(gpa, arena, io, status_folder);
        const verdict: lab.StartVerdict = lab.startVerdict(trainer_end.exit_code, state_after);
        try sayStartEnd(io, log, name, trainer_end, state_after, verdict);
        const outcome: QueueOutcome = switch (verdict) {
            .finished => .finished,
            .stopped => if (trainer_end.was_asked_to_stop) .stopped_at_deadline else .stopped_by_its_file,
            .refused => .refused,
            .failed_itself => .failed_itself,
            // A panic meets itself again from the state the run saved: the next run (E11).
            .panicked => .panicked,
            // Once: a start without the check is never refused for it.
            .kernels_differ => if (skips_kernel_check) .refused else {
                skips_kernel_check = true;
                try queueSay(io, log, "{s}: started again at once, its kernels' check skipped - the refusal kept " ++
                    "in its console", .{name});
                continue;
            },
            .failed_machine => failed: {
                if (trainer_end.was_asked_to_stop) {
                    break :failed .failed_at_deadline;
                }
                if (restarts == settings.most_restarts) {
                    try queueSay(io, log, "{s}: given up after {d} starts - the next run", .{ name, starts });
                    break :failed .given_up;
                }
                restarts += 1;
                try queueSay(io, log, "{s}: started again in {d} s - {d} of at most {d} starts again", .{
                    name,
                    settings.restart_wait_seconds,
                    restarts,
                    settings.most_restarts,
                });
                const is_deadline_first: bool =
                    waitUnlessDeadline(io, settings.restart_wait_seconds, deadline_unix_seconds);
                if (is_deadline_first) {
                    break :failed .failed_at_deadline;
                }
                continue;
            },
        };
        const has_reached_deadline: bool = outcome == .stopped_at_deadline or outcome == .failed_at_deadline;
        const queued_run: QueuedRun = .{
            .outcome = outcome,
            .starts = starts,
            .has_reached_deadline = has_reached_deadline,
        };
        return queued_run;
    }
}

/// THE NIGHT's QUEUE (`--queue=<folder>`, the section's comment): every run folder of `queue_folder` trained in turn
/// (`trainQueuedRun`) until each is done or the deadline - `hours` on the wall clock - has come; then each run's
/// outcome in the queue's log. `.finished` once it has ended - for dry runs only once every one of them finished,
/// `.failed` otherwise, so that a script starts the night only after its dry runs all passed; `.refused` for a folder
/// with no run in it. Memory: the paths, names and outcomes in `arena`; `gpa` the streams' and the parsers' scratch.
fn runQueue(
    gpa: Allocator,
    arena: Allocator,
    io: Io,
    environ_map: *const std.process.Environ.Map,
    queue_folder: []const u8,
    hours: f32,
    trainer_options: TrainerOptions,
    settings: QueueSettings,
) !Exit {
    const names: []const []const u8 = try queuedRunNames(gpa, arena, io, queue_folder);
    if (names.len == 0) {
        say(io, "geno_trainer: refused: no run folder with a {s} in {s}", .{
            RunFile.parameters.fileName(),
            queue_folder,
        });
        return .refused;
    }
    // The trainers are this program, wherever it was started from.
    const executable: []const u8 = try std.process.executablePathAlloc(io, arena);
    // The dry runs' queue keeps a log of its own: the night's own log says nothing but the night.
    const log_name: []const u8 = if (trainer_options.dry_run) "dry_run_queue.txt" else "queue.txt";
    const log_path: []const u8 = try pathIn(arena, queue_folder, log_name);
    var log: native_os.AppendingFile = try .open(io, log_path);
    defer log.close(io);
    const seconds_per_hour: f32 = 3600;
    const queue_seconds: i64 = @round(hours * seconds_per_hour);
    const deadline_unix_seconds: i64 = native_os.wallClockSeconds(io) + queue_seconds;
    const percent: f32 = 100;
    const what_runs: []const u8 = if (trainer_options.dry_run) "dry runs" else "runs";
    try queueSay(io, &log, "the queue started: {d} {s} in {s}, for {d} hours, each at {d:.0}% of the machine", .{
        names.len,
        what_runs,
        queue_folder,
        hours,
        percent * trainer_options.machine_share,
    });
    var queued_runs: ArrayList(QueuedRun) = .empty;
    var has_reached_deadline: bool = false;
    for (names) |name| {
        if (has_reached_deadline) {
            try queued_runs.append(arena, .{ .outcome = .not_reached, .starts = 0, .has_reached_deadline = true });
            continue;
        }
        const folder: []const u8 = try pathIn(arena, queue_folder, name);
        const queued_run: QueuedRun = try trainQueuedRun(
            gpa,
            arena,
            io,
            environ_map,
            executable,
            folder,
            name,
            &log,
            deadline_unix_seconds,
            trainer_options,
            settings,
        );
        try queued_runs.append(arena, queued_run);
        has_reached_deadline = queued_run.has_reached_deadline;
    }
    const ending: []const u8 = if (has_reached_deadline) "at its deadline" else "every run done";
    try queueSay(io, &log, "the queue ended, {s}:", .{ending});
    for (names, queued_runs.items) |name, queued_run| {
        var starts_buffer: [24]u8 = undefined;
        const starts: []const u8 = startsText(queued_run.starts, &starts_buffer);
        try queueSay(io, &log, "  {s}: {s}, {s}", .{ name, queued_run.outcome.text(), starts });
    }
    // A dry run that did not finish fails the dry runs' queue: the night is not to start on its recipe.
    if (trainer_options.dry_run) {
        for (queued_runs.items) |queued_run| {
            if (queued_run.outcome != .finished) {
                return .failed;
            }
        }
    }
    return .finished;
}

// ---- The program ----
//
// The files a recipe names settled against its folder, the dry run's folder, and `main`: the command line read, and
// the one thing it asks for done - a run (or its layout, or its dry run), the queue, a report of a folder of runs, two
// runs compared, a run's flow viewed again or kept.

/// THE FILES A RECIPE NAMES, SETTLED (`main`): each told from this run's `folder` once for everything that trains -
/// and in a dry run (`is_dry_run`), each its twin in that run's own dry run. A FLOW and a TRACKER THAT START FROM
/// ANOTHER RUN's FILE (`lab.FlowReference.start_from`, `lab.SuperTrackLearner.start_from`; `resolveStartFile`): in a
/// dry run, from nothing where that run has no dry run yet. THE CHOSEN TAKES' FOLDERS (`lab.ChosenTakes.folders`;
/// `chosenFoldersOf`). THE GET-UP DATABASE's FOLDER (`lab.GetUpDatabase.folder`): a dry run's too - the takes are
/// data, the same for both. THE KEPT RISES' FOLDER (`lab.KeptRises.folder`; `keptRisesFolderOf`): none read where a
/// dry run has no twin yet. A folder the recipe needs that is missing is refused (`error.RunRefused`), said where it
/// was found. `written_run` is the recipe as trained - the dry run's where `is_dry_run`; the run returned is it with
/// every path settled. Memory: the paths in `lasting`, the program's.
fn settleRunFiles(
    lasting: Allocator,
    io: Io,
    folder: []const u8,
    written_run: lab.GenoRun,
    is_dry_run: bool,
) !lab.GenoRun {
    var run: lab.GenoRun = written_run;
    const flow_start: []const u8 = written_run.task.reference.flow.start_from;
    const flow_starts_from_a_file: bool = written_run.task.reference.source == .kinematic_flow and flow_start.len > 0;
    if (flow_starts_from_a_file) {
        const resolved_start: ?[]const u8 = try resolveStartFile(lasting, io, folder, flow_start, is_dry_run);
        run.task.reference.flow.start_from = resolved_start orelse "";
        if (resolved_start == null) {
            say(io, "geno_trainer: the dry run's flow starts from nothing - no dry run of {s} beside it yet", .{
                flow_start,
            });
        }
    }
    if (run.learner == .supertrack) {
        const tracker_start: []const u8 = written_run.learner.supertrack.start_from;
        if (tracker_start.len > 0) {
            const resolved_tracker: ?[]const u8 = try resolveStartFile(lasting, io, folder, tracker_start, is_dry_run);
            run.learner.supertrack.start_from = resolved_tracker orelse "";
            if (resolved_tracker == null) {
                say(io, "geno_trainer: the dry run's tracker starts from nothing - no dry run of {s} beside it yet", .{
                    tracker_start,
                });
            }
        }
        // DynaFlow+'s chunk policy from another run's file (`robot_dynaflow_trainer.Recipe.start_from`), likewise.
        const chunk_start: []const u8 = written_run.learner.supertrack.dynaflow.start_from;
        if (chunk_start.len > 0) {
            const resolved_chunk: ?[]const u8 = try resolveStartFile(lasting, io, folder, chunk_start, is_dry_run);
            run.learner.supertrack.dynaflow.start_from = resolved_chunk orelse "";
            if (resolved_chunk == null) {
                say(io, "geno_trainer: the dry run's chunk policy starts from its seed - no dry run of {s} " ++
                    "beside it yet", .{chunk_start});
            }
        }
    }
    const recipe_chosen: lab.ChosenTakes = written_run.task.reference.flow.chosen_takes;
    const reads_chosen_takes: bool = written_run.task.reference.source == .kinematic_flow and recipe_chosen.isOn();
    if (reads_chosen_takes) {
        const chosen_folders: []const []const u8 =
            chosenFoldersOf(lasting, io, folder, recipe_chosen, is_dry_run) catch |err| switch (err) {
                error.ChosenFolderMissing => return error.RunRefused,
                else => return err,
            };
        run.task.reference.flow.chosen_takes.folders = chosen_folders;
    }
    run.task.getup_database.folder = try databaseFolderOf(lasting, folder, written_run.task.getup_database);
    const recipe_stream: robot_stream.Recipe = written_run.task.stream;
    if (recipe_stream.isOn()) {
        run.task.stream.folder = try resolvedPathIn(lasting, folder, recipe_stream.folder);
        if (recipe_stream.imaginer.len > 0) {
            run.task.stream.imaginer = try resolvedPathIn(lasting, folder, recipe_stream.imaginer);
        }
    }
    const recipe_kept: lab.KeptRises = written_run.task.kept_rises;
    if (recipe_kept.isOn()) {
        const rises_folder: ?[]const u8 =
            keptRisesFolderOf(lasting, io, folder, recipe_kept.folder, is_dry_run) catch |err| switch (err) {
                error.KeptRisesFolderMissing => return error.RunRefused,
                else => return err,
            };
        run.task.kept_rises.folder = rises_folder orelse "";
        if (rises_folder == null) {
            run.task.kept_rises.most = 0;
        }
    }
    return run;
}

/// THE DRY RUN's FOLDER (`--dry-run`, `lab.GenoRun.dryRun`; `main`): `RunFile.dry_run_folder` inside the run's
/// `folder`, emptied and made afresh, with the recipe it trains written in it (`written_run`, the dry run's) - the
/// run's own files untouched. A folder that cannot be emptied is said and refused (`error.RunRefused`). Memory: the
/// path in `lasting`, the program's; the recipe's text in `arena`, the caller's scratch.
fn makeDryRunFolder(
    arena: Allocator,
    lasting: Allocator,
    io: Io,
    folder: []const u8,
    written_run: lab.GenoRun,
) ![]const u8 {
    const dry_folder: []const u8 = try pathIn(lasting, folder, RunFile.dry_run_folder);
    native_os.deleteFolder(io, dry_folder) catch |err| {
        say(io, "geno_trainer: refused: the dry run's folder {s} cannot be emptied ({s})", .{
            dry_folder,
            @errorName(err),
        });
        return error.RunRefused;
    };
    try native_os.makeFolder(io, dry_folder);
    var dry_text: Io.Writer.Allocating = .init(arena);
    try written_run.write(&dry_text.writer);
    try dry_text.writer.writeAll("\n");
    const dry_run_path: []const u8 = try runFilePath(arena, dry_folder, .parameters);
    try writeWhole(arena, io, dry_run_path, dry_text.written());
    say(io, "geno_trainer: a dry run of {s}, in {s}: 8 rounds of training at its smallest", .{ folder, dry_folder });
    return dry_folder;
}

pub fn main(init: std.process.Init) !u8 {
    const gpa: Allocator = init.gpa;
    const io: Io = init.io;
    // Two arenas for two lifetimes. `arena` is scratch: the training empties it every round or batch
    // (`trainSuperTrack`, `train`). `lasting` lives as long as the program: the run's parameters - the training reads
    // the judge's rows from them to its end - and the dry run's folder.
    var arena_state: ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    const lasting: Allocator = init.arena.allocator();

    const arguments: TrainerArgs = cli.args(&init, TrainerArgs, trainer_cli);
    // A folder of runs reported, nothing trained.
    // A flow's views written again from its kept rollouts (`runFlowViews`).
    const views_folder: []const u8 = arguments.@"--flow-views";
    if (views_folder.len > 0) {
        const viewed: Exit = runFlowViews(gpa, arena, io, views_folder) catch |err| {
            say(io, "geno_trainer: the flow's views failed: {s}", .{@errorName(err)});
            return Exit.failed.code();
        };
        return viewed.code();
    }
    // Two runs' tables of numbers compared (`compareRuns`).
    const first_compared: []const u8 = arguments.@"--compare";
    if (first_compared.len > 0) {
        const second_compared: []const u8 = arguments.@"--with";
        if (second_compared.len == 0) {
            say(io, "geno_trainer: refused: --compare needs the second run folder, --with", .{});
            return Exit.refused.code();
        }
        const compared: Exit = compareRuns(arena, io, first_compared, second_compared) catch |err| {
            say(io, "geno_trainer: the comparison failed: {s}", .{@errorName(err)});
            return Exit.failed.code();
        };
        return compared.code();
    }
    // A run's flow kept for the lab (`runKeepFlow`).
    const kept_folder: []const u8 = arguments.@"--keep-flow";
    if (kept_folder.len > 0) {
        const kept_exit: Exit = runKeepFlow(gpa, arena, io, kept_folder) catch |err| {
            say(io, "geno_trainer: keeping the flow failed: {s}", .{@errorName(err)});
            return Exit.failed.code();
        };
        return kept_exit.code();
    }
    const runs_to_report: []const u8 = arguments.@"--report";
    if (runs_to_report.len > 0) {
        const reported: Exit = writeRunsReport(gpa, arena, io, runs_to_report, arguments.@"--control") catch |err| {
            say(io, "geno_trainer: the report failed: {s}", .{@errorName(err)});
            return Exit.failed.code();
        };
        return reported.code();
    }
    // A night's runs, one after another, each by a trainer of its own (`runQueue`).
    const queue_folder: []const u8 = arguments.@"--queue";
    if (queue_folder.len > 0) {
        const hours: f32 = arguments.@"--hours";
        const queue_share: f32 = arguments.@"--machine-share";
        const are_hours: bool = hours > 0;
        if (!are_hours) {
            say(io, "geno_trainer: refused: --hours={d}: above 0", .{hours});
            return Exit.refused.code();
        }
        if (!isMachineShare(queue_share)) {
            say(io, "geno_trainer: refused: --machine-share={d}: above 0 and at most 1", .{queue_share});
            return Exit.refused.code();
        }
        const queue_settled: SettledForHours = settleForHours(io, "the queue started");
        defer queue_settled.undo();
        const trainer_options: TrainerOptions = .{
            .machine_share = queue_share,
            .report_seconds = arguments.@"--report-seconds",
            .dry_run = arguments.@"--dry-run",
        };
        // Dry runs are not started again: a dry run is there to say what fails, at once.
        const queue_settings: QueueSettings = if (trainer_options.dry_run) .{ .most_restarts = 0 } else .{};
        const queued: Exit = runQueue(
            gpa,
            arena,
            io,
            init.environ_map,
            queue_folder,
            hours,
            trainer_options,
            queue_settings,
        ) catch |err| failed: {
            say(io, "geno_trainer: the queue failed: {s}", .{@errorName(err)});
            break :failed .failed;
        };
        return queued.code();
    }
    const folder: []const u8 = arguments.@"--run";
    if (folder.len == 0) {
        say(io, "geno_trainer: refused: name the run folder, --run=<folder>, or a night's, --queue=<folder>", .{});
        return Exit.refused.code();
    }
    native_os.makeFolder(io, folder) catch |err| {
        say(io, "geno_trainer: refused: the run folder {s} cannot be made ({s})", .{ folder, @errorName(err) });
        return Exit.refused.code();
    };
    const recipe: lab.GenoRun = try readRunParameters(gpa, lasting, io, folder) orelse return Exit.refused.code();
    if (recipe.problem()) |why| {
        say(io, "geno_trainer: refused: run.zon: {s}", .{why});
        return Exit.refused.code();
    }
    // The simulator's action gradient on the folder's policy, measured on the CPU: nothing trained, no device.
    if (arguments.@"--gradient-probe") {
        const probed_settings: lab.SuperTrackLearner = switch (recipe.learner) {
            .supertrack => |supertrack_settings| supertrack_settings,
            .ppo, .efficient_tdmpc => {
                say(io, "geno_trainer: refused: --gradient-probe measures a SuperTrack run's policy", .{});
                return Exit.refused.code();
            },
        };
        const probed: Exit = probeActionGradients(gpa, io, folder, recipe, probed_settings) catch |err| failed: {
            say(io, "geno_trainer: --gradient-probe failed: {s}", .{@errorName(err)});
            break :failed .failed;
        };
        return probed.code();
    }
    // THE DRY RUN (`--dry-run`, `lab.GenoRun.dryRun`): the recipe at its smallest, trained in a folder of its own
    // inside the run's, made afresh, with the run.zon it trains - the run's own files untouched.
    const is_dry_run: bool = arguments.@"--dry-run";
    const has_dry_run: bool = recipe.learner == .supertrack or recipe.isFlowAlone();
    if (is_dry_run and !has_dry_run) {
        say(io, "geno_trainer: refused: --dry-run trains a SuperTrack run's recipe, or a kinematic flow alone", .{});
        return Exit.refused.code();
    }
    const written_run: lab.GenoRun = if (is_dry_run) recipe.dryRun() else recipe;
    if (written_run.problem()) |why| {
        say(io, "geno_trainer: refused: the dry run's recipe: {s}", .{why});
        return Exit.refused.code();
    }
    // Every file and folder the recipe names, told from this run's folder once for everything that trains.
    const run: lab.GenoRun = settleRunFiles(lasting, io, folder, written_run, is_dry_run) catch |err| {
        if (err == error.RunRefused) {
            return Exit.refused.code();
        }
        return err;
    };
    var trained_folder: []const u8 = folder;
    if (is_dry_run) {
        trained_folder = makeDryRunFolder(arena, lasting, io, folder, written_run) catch |err| {
            if (err == error.RunRefused) {
                return Exit.refused.code();
            }
            return err;
        };
    }
    // The run's buffers measured alone, no device: whether a recipe fits this build.
    if (arguments.@"--layout") {
        const settings: lab.SuperTrackLearner = switch (run.learner) {
            .supertrack => |supertrack_settings| supertrack_settings,
            .ppo, .efficient_tdmpc => {
                say(io, "geno_trainer: refused: --layout measures a SuperTrack run's buffers", .{});
                return Exit.refused.code();
            },
        };
        const measured: Exit = measureSuperTrackLayout(gpa, io, run, settings) catch |err| failed: {
            say(io, "geno_trainer: failed: {s}", .{@errorName(err)});
            break :failed .failed;
        };
        return measured.code();
    }
    // THE MACHINE's SHARE (`--machine-share`, `z.MachineShare`): below 1 the run leaves the rest of the machine to
    // its user - the program's priority below the other programs', the physics on that share of the cores at most,
    // the device rested after each submission so that it works that share of the time.
    const share: f32 = arguments.@"--machine-share";
    if (!isMachineShare(share)) {
        say(io, "geno_trainer: refused: --machine-share={d}: above 0 and at most 1", .{share});
        return Exit.refused.code();
    }
    var machine_share: z.MachineShare = .{ .share = share, .io = io };
    if (machine_share.rests()) {
        const is_lowered: bool = native_os.lowerProgramPriority();
        const priority: []const u8 = if (is_lowered) "below the other programs'" else "unchanged - the system refused";
        say(io, "geno_trainer: {d:.0}% of the machine - the device rested after each submission, the physics on " ++
            "{d:.0}% of the cores at most, the priority {s}", .{ 100 * share, 100 * share, priority });
    }
    const settled: SettledForHours = settleForHours(io, "started");
    defer settled.undo();
    const course_watch: RunCourse.Watch = .{
        .motions_path = if (arguments.@"--course-motions".len > 0) arguments.@"--course-motions" else null,
        .ways = arguments.@"--course-ways",
        .sticks = arguments.@"--course-sticks",
        .together = .{
            .begins_again_metres = arguments.@"--course-strayed",
            .begins_again_apart_metres = arguments.@"--course-apart",
            .begins_again_seconds = arguments.@"--course-again",
            .gives_way_seconds = arguments.@"--course-gives-way",
            .saves_himself_apart_metres = arguments.@"--course-saves",
        },
        .start_time = arguments.@"--course-start-time",
        .steps = arguments.@"--course-steps",
        .saves_from = arguments.@"--course-saves-from",
        .saves_steps = arguments.@"--course-saves-steps",
        .noise_share = arguments.@"--course-noise",
        .dance_shove_speed = arguments.@"--course-shove",
        .steepness = arguments.@"--course-ground",
        .wall_grip = arguments.@"--course-wall-grip",
        .help = .{
            .most_share = arguments.@"--course-help",
            .frequency = arguments.@"--course-help-frequency",
            .joints_share = arguments.@"--course-help-joints",
            .leaders_share = arguments.@"--course-help-leaders",
            .lever = arguments.@"--course-help-lever",
            .turning_frequency = arguments.@"--course-help-turning",
        },
    };
    RunCourse.refuseUnknown(io, robot_course.Way, course_watch.ways, "--course-ways") catch
        return Exit.refused.code();
    RunCourse.refuseUnknown(io, robot_course.Stick, course_watch.sticks, "--course-sticks") catch
        return Exit.refused.code();
    // How the run's leader goes by itself, no device.
    if (arguments.@"--judge-leader") {
        const sticks: []const u8 = course_watch.sticks;
        const characters: u32 = arguments.@"--course-characters";
        const read: Exit = judgeLeader(gpa, io, run, sticks, characters, share) catch |err| failed: {
            if (err == error.RunRefused) {
                break :failed .refused;
            }
            say(io, "geno_trainer: --judge-leader failed: {s}", .{@errorName(err)});
            break :failed .failed;
        };
        return read.code();
    }
    // The run's policy judged by its course, no device.
    if (arguments.@"--judge-course") {
        const saved: SavedDynaFlowPolicy = .{
            .folder = folder,
            .start_from = if (run.learner == .supertrack) run.learner.supertrack.dynaflow.start_from else "",
            .policy_path = arguments.@"--policy",
            .g2_captures = "",
            .course = course_watch,
        };
        const characters: u32 = arguments.@"--course-characters";
        const judged: Exit = judgeOnProcessor(gpa, io, run, saved, characters, share) catch |err| failed: {
            if (err == error.RunRefused) {
                break :failed .refused;
            }
            say(io, "geno_trainer: --judge-course failed: {s}", .{@errorName(err)});
            break :failed .failed;
        };
        return judged.code();
    }
    const report_interval_ms: f64 = 1000.0 * arguments.@"--report-seconds";
    const kernel_check: KernelCheckAtStart = if (arguments.@"--skip-kernel-check") .skip else .check;
    const supertrack_start: SuperTrackStart = if (arguments.@"--judge-saved") .judge_saved else .train;
    const judges_supertrack: bool = run.learner == .supertrack and !run.isFlowAlone();
    if (supertrack_start == .judge_saved and !judges_supertrack) {
        say(io, "geno_trainer: refused: --judge-saved judges a SuperTrack run's saved state", .{});
        return Exit.refused.code();
    }
    // A run that is the kinematic flow alone (`lab.FlowThen.stop`): its phase is the whole run, whatever its learner.
    if (run.isFlowAlone()) {
        const flow_exit: Exit = runFlowAlone(gpa, io, trained_folder, run, &machine_share, kernel_check) catch |err| {
            // A start file that cannot be this run's is the run's own matter, said where it was found.
            if (err == error.StartFileRefused) {
                return Exit.refused.code();
            }
            say(io, "geno_trainer: failed: {s}", .{@errorName(err)});
            return Exit.failed.code();
        };
        return flow_exit.code();
    }
    // The learner the run chose, each on its own path; EfficientTDMPC has none in the trainer.
    const trained: anyerror!Exit = switch (run.learner) {
        .ppo => runTraining(
            gpa,
            io,
            report_interval_ms,
            &arena_state,
            trained_folder,
            run.toPpoRun().?,
            &machine_share,
            kernel_check,
        ),
        .supertrack => |settings| runSuperTrack(
            gpa,
            io,
            report_interval_ms,
            &arena_state,
            trained_folder,
            run,
            settings,
            &machine_share,
            kernel_check,
            supertrack_start,
            arguments.@"--policy",
            arguments.@"--g2-captures",
            arguments.@"--player",
            course_watch,
        ),
        .efficient_tdmpc => {
            say(io, "geno_trainer: refused: run.zon: learner.efficient_tdmpc is not in the trainer yet", .{});
            return Exit.refused.code();
        },
    };
    const exit: Exit = trained catch |err| ended: {
        // A learner its buffers cannot hold is refused, as an out-of-range run.zon is: the run's own, the same at
        // every start - not a failure of the machine, which a night's queue would start again.
        if (isBufferRefusal(err)) {
            say(io, "geno_trainer: refused: {s}", .{@errorName(err)});
            sayBufferRefusal(io, err);
            break :ended .refused;
        }
        // A start file that cannot be this run's, said where it was found: the run's own too.
        if (err == error.StartFileRefused) {
            break :ended .refused;
        }
        say(io, "geno_trainer: failed: {s}", .{@errorName(err)});
        break :ended .failed;
    };
    return exit.code();
}
