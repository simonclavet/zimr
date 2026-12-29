//! walker_trainer - THE WALKER PRACTISES IN A GAME IN SMALL, AND LEARNS BY TRIAL (robotgpu_plan.md 4.37), headless
//!
//!     zig build walker-trainer -Dtrainer-fast=true
//!     zig-out/headless/bin/walker_trainer --run=../runs/walker
//!
//! He walks already: a network from a player's file (`Settings.network`; the game's own if it names none). In the run's
//! folder, `walker.zon` says how he practises and for how long (`Settings`; written with every default if there is
//! none). Then, round after round:
//!
//!     he plays     a crowd of him goes about in the small game and tries things out, every moment twice: one does what
//!                  chance says, the other the opposite (`robot_walker_practice.Crowd.play`)
//!     he compares  whose tenth of a second went better, with all that it will still bring (`twin_critic.zig`)
//!     he learns    what went better is made likelier, what went worse less likely (`last_layer.zig`)
//!
//! ALL OF THAT IS THE PROCESSOR'S, and needs no graphics card, as long as only his last layer learns: what he does
//! about what he feels. Where all of him is to learn (`Settings.last_layer_learns_alone`), or every moment is played
//! once and a network is the critic (`Settings.in_pairs`), he learns on the card (`kit_ppo.KitPpo.study`).
//!
//! HOW GOOD HE IS, THE GAME's OWN MEASURE SAYS, with nothing left to chance: every few minutes, and before the first
//! round, on the courses that every network is measured on, once in each hold (`Crowd.judge`).
//!
//! WHERE HE GETS WORSE, HE GOES BACK. A round is worth so much to a player, with all that it leads to
//! (`Tally.worthWithFalls`). Where the rounds since the last judgement were worth clearly less than the best ones were,
//! he is again who he was then, and goes on in smaller steps: a night does not end in a ditch that he went into in its
//! first hour.
//!
//! WHO IS JUDGED AND KEPT IS HIS OWN AVERAGE over the last rounds. What a round teaches is mostly chance: two halves of
//! it hardly agree on which way he should go. His weights go the right way in small steps and every way in large ones,
//! and the average has the first and little of the second.
//!
//! IN THE FOLDER, as it goes on:
//!
//!     walker.znet       his average as it was last judged: a player's file, which a game, the lab and `--measure` play
//!     walker_head.znet  what of it he learned, its last layer alone, for a game that has the rest (`Player.wearHead`)
//!     walker_NNN.znet   the same after so many minutes, and best.znet, when his rounds were worth the most: each with
//!                       its `_head.znet`
//!     practice.csv      a line every half minute: what the rounds since the last one showed
//!     judged.csv        a line for each hold that he was judged in
//!     stop              put there by whoever wants the run to end: it is judged and saved, and ends

const std = @import("std");
const assets = @import("assets");
const cli = @import("cli");
const z = @import("zimr");
const zm = @import("zm");
const zn_mlp = @import("zn_mlp");
/// The same kernels at the pages' sizes, on the processor: what the tensor cores' products are held against.
const zn_mlp_twin = @import("zn_mlp_twin");
/// The kit's kernels and its native ones - the tensor cores' products - at this tool's sizes.
const kit_spirv: []const u8 = @embedFile("zn_mlp_spv");
const kit_native_spirv: []const u8 = @embedFile("zn_mlp_native_spv");

const kit_ppo = z.kit_ppo;
const last_layer = z.last_layer;
const latent_kit = z.robot_latent_kit;
const native_os = z.native_os;
const practice = z.robot_walker_practice;
const robot_walker = z.robot_walker;
const twins = z.twin_critic;
const wgpu = z.wgpu;
const vulkan_host = wgpu.vulkan_host;

const Allocator = std.mem.Allocator;
const Io = std.Io;
const allocPrint = std.fmt.allocPrint;
const join = std.fs.path.join;
const resolveAlloc = std.fs.path.resolveAlloc;
const eql = std.mem.eql;
const readWhole = native_os.readWhole;
const writeWhole = native_os.writeWhole;

const AppendingFile = native_os.AppendingFile;
const Course = practice.Course;
const Crowd = practice.Crowd;
const Hold = practice.Hold;
const Judgement = practice.Judgement;
const LastLayer = last_layer.LastLayer;
const Learner = kit_ppo.KitPpo(zn_mlp);
const Measures = practice.Measures;
const Pipe = z.Compute(zn_mlp);
const Player = z.robot_dynaflow_trainer.Player;
const TakeFile = z.matched_character.TakeFile;
const Tally = practice.Tally;
const TwinCritic = twins.TwinCritic;

const pow = zm.pow;
const _f32 = zm._f32;
const _f64 = zm._f64;
const _u32 = zm._u32;

/// HOW HE PRACTISES, AND FOR HOW LONG (`walker.zon`).
const Settings = struct {
    /// Who he is as he begins: a player's file, told from the run's folder. Empty: the game's own.
    network: []const u8 = "",
    minutes: f32 = 480,
    /// How many of him practise at once, a multiple of eight; and how many stretches each plays in a round, of how many
    /// tenths of a second.
    pupils: u32 = 256,
    stretches: u32 = 1,
    chunks: u32 = 16,
    /// Every moment twice: two of him begin each stretch as one, and what chance has one of them do, the other does the
    /// opposite of (`robot_walker_practice`).
    in_pairs: bool = true,
    /// The critic of the pairs, who learns from the difference between the two; and every how many rounds its word is
    /// worked out anew. Without pairs a network is the critic, as anywhere.
    twin_critic: twins.Settings = .{},
    settles_every_rounds: u32 = 10,
    /// HOW BOLDLY HE TRIES THINGS OUT, and where: how far chance changes a number that he chooses, where 1 is 0.6 rad
    /// at a joint, as the run begins and as it ends.
    spread: f32 = 0.15,
    last_spread: f32 = 0.15,
    tries: practice.Tries = .{},
    /// What the next thirtieth of a second is worth of what this one is, and how far a surprise is credited to what
    /// was done before it, for each tenth of a second in between.
    discount: f32 = 0.99,
    fades: f32 = 0.8,
    prices: practice.Prices = .{},
    lessons: practice.Lessons = .{},
    critic_hidden: []const u32 = &.{ 512, 512 },
    /// So many rounds are the critic's alone, who begins knowing nothing: its word would lead him astray.
    critic_alone_rounds: u32 = 40,
    batch_rows: u32 = 1024,
    /// What he makes of what he feels stays as it is, and he learns only what to do about it. In pairs that is learned
    /// on the processor (`last_layer.zig`), a step a round, and no graphics card is asked for.
    last_layer_learns_alone: bool = true,
    last_layer: last_layer.Settings = .{},
    /// `last_layer.change` as the run ends.
    last_change: f32 = 1e-4,
    /// His learning rate as he begins; `learning` says how it is steered from there.
    first_rate: f32 = 1e-5,
    learning: kit_ppo.Settings = .{},
    /// `learning.most_change` as the run ends, where he learns on the card.
    last_most_change: f32 = 0.01,
    /// HIS AVERAGE is over so large a share of all his rounds, about, the last ones counting the most. The longer he
    /// has practised, the more rounds it takes to tell what one more has taught him from chance.
    average_share: f32 = 0.2,
    judge_every_minutes: f32 = 5,
    /// Each judgement plays every course once for each of these (`robot_walker.Settings.waits_share`).
    judge_waits: []const f32 = &.{ 0.58, 0.59, 0.61, 0.62 },
    keep_every_minutes: f32 = 60,
    /// Worth so much less than his best, he goes back to it.
    goes_back_below: f32 = 0.04,
    /// Every how many rounds two of its batches are asked whether they agree.
    agreement_every_rounds: u32 = 25,
    seed: u32 = 1,

    fn learnsOnTheCard(settings: Settings) bool {
        return !(settings.in_pairs and settings.last_layer_learns_alone);
    }
};

const settings_file: []const u8 = "walker.zon";
const most_settings_bytes: usize = 1 << 20;
const most_network_bytes: usize = 1 << 28;
const say_every_seconds: f64 = 30;
/// WHILE THE CRITIC LEARNS ALONE it has all to learn, from what came rather than from its own word: a surprise counts
/// for what was done long before it (`Settings.fades`), and its average is close behind it (`kit_ppo.Settings`).
const first_fades: f32 = 0.95;
const first_critic_follows: f32 = 0.05;

const Args = struct {
    @"--run": []const u8 = "",
    @"--measure": []const u8 = "",
    @"--threads": u32 = 14,
    @"--minutes": f32 = 0,
};

const args_cli: cli.Config(Args) = .{
    .prog = "walker_trainer",
    .description = "A walker practises in a small copy of the game, many of him at once, and learns by trial " ++
        "(PPO) what a player wants of him: the speed asked, on his own legs.",
    .args = .{
        .@"--run" = .{ .description = "the run's folder: walker.zon is read there, or written with defaults" },
        .@"--measure" = .{
            .description = "practise nothing: judge this player's file in each hold, course by course, or in those " ++
                "of --run's recipe where that is given; \"game\" is the game's own",
        },
        .@"--threads" = .{ .description = "how many threads the walkers play on" },
        .@"--minutes" = .{
            .description = "how long he practises, for whoever knows it only as the run begins; 0: as walker.zon says",
        },
    },
};

/// A line on the console.
fn say(io: Io, comptime format: []const u8, arguments: anytype) void {
    var line_buffer: [1024]u8 = undefined;
    var stdout_writer: Io.File.Writer = Io.File.stdout().writerStreaming(io, &line_buffer);
    const writer: *Io.Writer = &stdout_writer.interface;
    writer.print("walker_trainer: " ++ format ++ "\n", arguments) catch return;
    writer.flush() catch return;
}

fn readSettings(gpa: Allocator, arena: Allocator, io: Io, folder: []const u8) !?Settings {
    const path: []const u8 = try join(arena, &.{ folder, settings_file });
    const bytes: []const u8 = try readWhole(arena, io, path, most_settings_bytes) orelse {
        const defaults: Settings = .{};
        var text: Io.Writer.Allocating = .init(arena);
        try std.zon.stringify.serialize(defaults, .{}, &text.writer);
        try text.writer.writeAll("\n");
        try writeWhole(arena, io, path, text.written());
        say(io, "no {s} there: written with every default", .{path});
        return defaults;
    };
    const source: [:0]const u8 = try arena.dupeSentinel(u8, bytes, 0);
    var diagnostics: std.zon.parse.Diagnostics = undefined;
    return std.zon.parse.fromSlice(Settings, .{
        .gpa = gpa,
        .arena = arena,
        .source = source,
        .diagnostics = &diagnostics,
    }) catch |err| switch (err) {
        error.ParseZon => {
            say(io, "refused: {f}", .{diagnostics.fmt(settings_file)});
            return null;
        },
        error.OutOfMemory => err,
    };
}

fn takeOf(bytes: []const u8) TakeFile {
    return .{ .take = .{ .name = "take", .use = .travel }, .bytes = bytes };
}

/// The motions that a game gives its walker: seven public takes, walks and runs, ahead and aside.
fn gameTakes() [7]TakeFile {
    return .{
        takeOf(assets.starter_walk_from_3s.bytes()),
        takeOf(assets.starter_walk_from_45s.bytes()),
        takeOf(assets.starter_run_from_15s.bytes()),
        takeOf(assets.starter_run_from_120s.bytes()),
        takeOf(assets.aside_walk_from_148s.bytes()),
        takeOf(assets.aside_walk_from_218s.bytes()),
        takeOf(assets.aside_run_from_77s.bytes()),
    };
}

// ------------------------------------------------------------------------------------------------------------------
// THE DEVICE
// ------------------------------------------------------------------------------------------------------------------

const kernel_count: usize = zn_mlp.kernels.len + zn_mlp.native_kernels.len;

fn kernelEntries() [kernel_count]Pipe.KernelWgsl {
    var entries: [kernel_count]Pipe.KernelWgsl = undefined;
    inline for (zn_mlp.kernels, 0..) |name, index| {
        entries[index] = .{ .name = name, .wgsl = kit_spirv };
    }
    inline for (zn_mlp.native_kernels, zn_mlp.kernels.len..) |name, index| {
        entries[index] = .{ .name = name, .wgsl = kit_native_spirv };
    }
    return entries;
}

/// The dense layers' products on the card's tensor cores, where it has them and they agree with the processor's.
fn useTensorCores(gpa: Allocator, io: Io, pipe: *Pipe) !void {
    if (wgpu.computeCapabilities().tensor_products != .offered) {
        say(io, "no tensor cores here: the products in f32", .{});
        return;
    }
    var twin: z.Compute(zn_mlp_twin) = .initCpu();
    defer twin.deinit();
    const checked: ?latent_kit.KernelCheckReport.Sequence =
        try latent_kit.checkTensorProducts(zn_mlp, zn_mlp_twin, gpa, pipe, &twin, .{});
    try latent_kit.clearKernelCheckData(zn_mlp, gpa, pipe);
    try latent_kit.clearKernelCheckData(zn_mlp_twin, gpa, &twin);
    const agree: bool = if (checked) |sequence| sequence.worst == null else false;
    if (!agree) {
        say(io, "the tensor cores' products differ from their twin's: the products in f32", .{});
        return;
    }
    pipe.standIn("dense_fwd_tiled", "dense_fwd_tensor");
    pipe.standIn("dense_bwd_x_tiled", "dense_bwd_x_tensor");
    pipe.standIn("dense_bwd_w_tiled", "dense_bwd_w_tensor");
    say(io, "the dense products on tensor cores", .{});
}

// ------------------------------------------------------------------------------------------------------------------
// JUDGED
// ------------------------------------------------------------------------------------------------------------------

/// What is kept of a judgement, by its name in `judged.csv`.
const Judged = struct {
    seconds: f64,
    /// Of the way that a wish asks for in its first second, how much he makes; and after that second, how fast he goes
    /// otherwise than asked, in m/s: at any moment, and on average over a step.
    first_second: f64,
    speed_off_mps: f64,
    step_off_mps: f64,
    /// How far he is from the capsule, in cm.
    away_cm: f64,
    /// Of his weight; and in metres of a lever that his weight turns him on.
    pulled: f64,
    turned_m: f64,
    /// The most that the ground bore, in his weights.
    borne_most: f64,
    slide_cmps: f64,
    /// His joints from his leader's, in cm.
    apart_cm: f64,
    /// How much of the time he lay, or nearly; and how often he was begun again beside the capsule.
    low_percent: f64,
    begun: f64,
    /// How much of the time he leaned so far that the hand was there (`robot_walker.Settings.Catch`).
    caught_percent: f64,

    const names = std.meta.fieldNames(Judged);

    fn of(measures: Measures) Judged {
        const frames: f64 = _f64(@max(measures.frames, 1));
        return .{
            .seconds = frames / 60,
            .first_second = measures.first_seconds_sum / _f64(@max(measures.wishes, 1)),
            .speed_off_mps = measures.speed_off_sum / _f64(@max(measures.steady_frames, 1)),
            .step_off_mps = measures.step_off_sum / _f64(@max(measures.steady_frames, 1)),
            .away_cm = 100 * measures.away_sum / frames,
            .pulled = measures.pull_sum / frames,
            .turned_m = measures.turn_sum / frames,
            .borne_most = _f64(measures.most_borne),
            .slide_cmps = 100 * measures.slide_sum / _f64(@max(measures.feet_down, 1)),
            .apart_cm = 100 * measures.apart_sum / frames,
            .low_percent = 100 * _f64(measures.low_frames) / frames,
            .begun = _f64(measures.times_begun),
            .caught_percent = 100 * _f64(measures.caught_frames) / frames,
        };
    }

    fn sayIn(judged: Judged, io: Io, label: []const u8) void {
        say(io, "  {s:<8} first second {d:.1} %, then {d:.2} m/s off, {d:.2} over a step; pulled {d:.3}, turned " ++
            "{d:.3} m, {d:.1} cm away; slides {d:.0} cm/s; low {d:.1} %, caught {d:.1} %, begun again {d:.0} in " ++
            "{d:.0} s", .{
            label,
            100 * judged.first_second,
            judged.speed_off_mps,
            judged.step_off_mps,
            judged.pulled,
            judged.turned_m,
            judged.away_cm,
            judged.slide_cmps,
            judged.low_percent,
            judged.caught_percent,
            judged.begun,
            judged.seconds,
        });
    }
};

/// A PLAYER's FILE JUDGED ALONE, course by course, in each hold (`--measure`).
fn measure(
    gpa: Allocator,
    io: Io,
    network: []const u8,
    settings: Settings,
    threads: u32,
) !void {
    const takes: [7]TakeFile = gameTakes();
    const crowd: *Crowd = try .init(gpa, network, &takes, .{ .pupils = 8, .chunks = 1, .threads = threads });
    defer crowd.destroy();
    for (settings.lessons.holds) |hold| {
        const judgement: Judgement = try crowd.judge(io, hold, settings.judge_waits);
        say(io, "{s}:", .{hold.name});
        const courses: [Judgement.course_count]Course = Course.all(.{ .side_bits = 0, .heights = &.{} });
        for (judgement.by_course, courses) |measures, course| {
            var buffer: [1024]u8 = undefined;
            say(io, "{s}", .{try measures.line(&buffer, course.label)});
        }
        for (judgement.by_way, Course.way_labels) |measures, label| {
            var buffer: [1024]u8 = undefined;
            say(io, "{s}", .{try measures.line(&buffer, label)});
        }
        Judged.of(judgement.all).sayIn(io, hold.name);
    }
}

// ------------------------------------------------------------------------------------------------------------------
// PRACTISED
// ------------------------------------------------------------------------------------------------------------------

/// WHAT SOME ROUNDS SHOWED, one after another: sums over them.
const Stretch = struct {
    rounds: u32 = 0,
    play_ms: f64 = 0,
    values_ms: f64 = 0,
    study_ms: f64 = 0,
    foreseen: f64 = 0,
    surprise: f64 = 0,
    change: f64 = 0,
    change_learned: f64 = 0,
    epochs: f64 = 0,
    clipped: f64 = 0,
    /// How often two batches were asked whether they agree, and by how much they did (`KitPpo.agreement`).
    asked_to_agree: f64 = 0,
    agreed: f64 = 0,
    /// How much better a chunk goes for each step, by tries that the step was not made from (`last_layer.worthOfStep`).
    gained: f64 = 0,
    tallies: [Hold.most_of_them]Tally = @splat(.{}),

    fn decisions(stretch: Stretch) f64 {
        var sum: f64 = 0;
        for (stretch.tallies) |tally| {
            sum += _f64(tally.decisions);
        }
        return sum;
    }

    /// What a decision was worth with all that it led to, over all holds (`Tally.worthWithFalls`).
    fn worth(stretch: Stretch, discount: f32) f64 {
        var sum: f64 = 0;
        for (stretch.tallies) |tally| {
            sum += _f64(tally.decisions) * tally.worthWithFalls(_f64(discount));
        }
        return sum / @max(stretch.decisions(), 1);
    }

    /// `sum` a round.
    fn aRound(stretch: Stretch, sum: f64) f64 {
        return sum / _f64(@max(stretch.rounds, 1));
    }
};

/// ONE RUN, from its first judgement to its last.
const Run = struct {
    gpa: Allocator,
    io: Io,
    folder: []const u8,
    settings: Settings,
    /// The player's file that he was as he began.
    network: []const u8,
    crowd: *Crowd,
    /// Whoever learns: all of him or his last layer on the card, or the last layer alone on the processor.
    learner: ?*Learner,
    last_layer: ?LastLayer,
    /// The critic of the pairs, where they practise so.
    twin_critic: ?TwinCritic,
    started: Io.Timestamp,
    practice_csv: AppendingFile,
    judged_csv: AppendingFile,
    /// How `Settings.learning` has come to be: smaller steps after each going back.
    step_share: f32 = 1,
    round: u32 = 0,
    since_said: Stretch = .{},
    since_judged: Stretch = .{},
    said_at_minutes: f64 = 0,
    judged_at_minutes: f64 = 0,
    kept_at_minutes: f64 = 0,
    /// HIS AVERAGE (this file's head), and over how many rounds by now.
    average: []f32,
    averaged_rounds: f32 = 0,
    /// His average when his rounds were worth the most, and what they were worth.
    best_weights: []f32,
    best_worth: f64 = -1.0e30,

    fn minutesNow(run: *const Run) f64 {
        return _f64(run.started.untilNow(run.io, .awake).nanoseconds) / 60.0e9;
    }

    fn millisecondsSince(run: *const Run, from: *Io.Timestamp) f64 {
        const milliseconds: f64 = _f64(from.untilNow(run.io, .awake).nanoseconds) * 1.0e-6;
        from.* = Io.Clock.now(.awake, run.io);
        return milliseconds;
    }

    fn path(run: *const Run, name: []const u8) ![]const u8 {
        return join(run.gpa, &.{ run.folder, name });
    }

    /// Until the minutes are over, or somebody wants it to end.
    fn goOn(run: *Run) !void {
        try run.judge();
        const stop_path: []const u8 = try run.path("stop");
        defer run.gpa.free(stop_path);
        while (true) {
            const minutes: f64 = run.minutesNow();
            const is_over: bool = minutes >= _f64(run.settings.minutes) or native_os.fileExists(run.io, stop_path);
            if (is_over) {
                break;
            }
            try run.playRound(_f32(minutes) / run.settings.minutes);
            const now: f64 = run.minutesNow();
            if ((now - run.said_at_minutes) * 60 >= say_every_seconds) {
                run.said_at_minutes = now;
                try run.sayStretch(now);
            }
            if (now - run.judged_at_minutes >= _f64(run.settings.judge_every_minutes)) {
                run.goBackIfWorse();
                try run.judge();
            }
        }
        try run.judge();
        say(run.io, "over after {d:.1} minutes and {d} rounds", .{ run.minutesNow(), run.round });
    }

    /// THE CROWD PLAYS, AND HE LEARNS FROM IT, `gone` of the way through the run.
    fn playRound(run: *Run, gone: f32) !void {
        const settings: Settings = run.settings;
        const crowd: *Crowd = run.crowd;
        crowd.spreadAs(settings.spread * pow(settings.last_spread / settings.spread, gone));
        // lint:off own-clock: a program's own timing, on the host
        var clock: Io.Timestamp = Io.Clock.now(.awake, run.io);
        try crowd.play(run.io);
        const play_ms: f64 = run.millisecondsSince(&clock);
        const critic_alone: bool = run.round < settings.critic_alone_rounds;
        if (run.learner) |learner| {
            learner.setSpreads(crowd.spreads);
            learner.load(crowd.round.rows);
        }
        const foreseen: f64 =
            if (settings.in_pairs) try run.comparePairs() else try run.compareWithCritic(critic_alone);
        const values_ms: f64 = run.millisecondsSince(&clock);
        const surprise: f64 = crowd.round.surprised();
        crowd.round.evenOut();
        const learned: Learned = if (run.last_layer) |*layer|
            run.learnLastLayer(layer, critic_alone, gone)
        else
            try run.learnOnCard(critic_alone, gone);
        if (!critic_alone) {
            run.averageOn();
        }
        const study_ms: f64 = run.millisecondsSince(&clock);
        run.round += 1;
        inline for (.{ &run.since_said, &run.since_judged }) |stretch| {
            stretch.rounds += 1;
            stretch.play_ms += play_ms;
            stretch.values_ms += values_ms;
            stretch.study_ms += study_ms;
            stretch.foreseen += foreseen;
            stretch.surprise += surprise;
            stretch.change += _f64(learned.studied.change);
            stretch.change_learned += _f64(learned.studied.change_learned);
            stretch.epochs += _f64(learned.studied.epochs);
            stretch.clipped += _f64(learned.studied.clipped_share);
            stretch.asked_to_agree += _f64(@intFromBool(learned.agreed != null));
            stretch.agreed += _f64(learned.agreed orelse 0);
            stretch.gained += _f64(learned.gained);
            for (&stretch.tallies, crowd.tallies) |*tally, more| {
                tally.add(more);
            }
        }
    }

    /// What a round did to him; how much two of its batches agreed, where they were asked; and what his last step had
    /// been worth.
    const Learned = struct {
        studied: kit_ppo.Studied,
        agreed: ?f32 = null,
        gained: f32 = 0,
    };

    /// HE LEARNS WHAT TO DO ABOUT WHAT HE FEELS, a step a round (`last_layer.zig`).
    fn learnLastLayer(
        run: *Run,
        layer: *LastLayer,
        critic_alone: bool,
        gone: f32,
    ) Learned {
        const settings: Settings = run.settings;
        const crowd: *Crowd = run.crowd;
        const tried: last_layer.Tried = crowd.round.asTried();
        const gained: f32 = layer.worthOfStep(run.io, tried, crowd.options.threads);
        layer.learn(run.io, tried, crowd.options.threads);
        if (run.round % settings.settles_every_rounds == 0) {
            layer.settle();
        }
        if (critic_alone) {
            return .{ .studied = .{} };
        }
        const change: f32 = settings.last_layer.change * pow(settings.last_change / settings.last_layer.change, gone);
        const changed: f32 = layer.takeStep(run.step_share * change);
        const weights: []f32 = crowd.weights();
        layer.addTo(weights[weights.len - layer.width * crowd.round.choice_width ..], crowd.spreads);
        return .{ .studied = .{ .change = changed, .epochs = 1 }, .gained = gained };
    }

    /// He learns on the graphics card (`kit_ppo.zig`).
    fn learnOnCard(run: *Run, critic_alone: bool, gone: f32) !Learned {
        const settings: Settings = run.settings;
        const crowd: *Crowd = run.crowd;
        const learner: *Learner = run.learner.?;
        var learning: kit_ppo.Settings = settings.learning;
        learning.most_change *= run.step_share * pow(settings.last_most_change / learning.most_change, gone);
        learning.critic_alone = critic_alone;
        if (critic_alone) {
            learning.critic_follows = first_critic_follows;
        }
        const answers: kit_ppo.Answers = .{
            .choices = crowd.round.choices,
            .log_probabilities = crowd.round.log_probabilities,
            .advantages = crowd.round.advantages,
            .returns = if (settings.in_pairs) &.{} else crowd.round.returns,
        };
        // Twice in the time of a line, and only where a round has two batches.
        const asks_to_agree: bool = run.round % settings.agreement_every_rounds == 0 and
            crowd.round.chunkCount() >= 2 * settings.batch_rows;
        const agreed: ?f32 = if (asks_to_agree) try learner.agreement(answers, learning) else null;
        const studied: kit_ppo.Studied = try learner.study(answers, learning);
        if (!critic_alone) {
            try learner.policyInto(crowd.weights());
        }
        return .{ .studied = studied, .agreed = agreed };
    }

    /// HOW MUCH BETTER THAN EXPECTED EACH CHUNK WENT, by the network that is his critic. Returned: how much of what
    /// came it had foreseen.
    fn compareWithCritic(run: *Run, critic_alone: bool) !f64 {
        const table: *practice.Round = &run.crowd.round;
        try run.learner.?.valuesInto(table.values);
        table.compare(if (critic_alone) first_fades else run.settings.fades);
        return table.foreseen();
    }

    /// HOW MUCH BETTER ONE OF EACH PAIR DID THAN THE OTHER, by the critic of the pairs, who then learns from the round.
    /// Returned: how much of what became of the pairs it had foretold.
    fn comparePairs(run: *Run) !f64 {
        const table: *practice.Round = &run.crowd.round;
        const critic: *TwinCritic = &run.twin_critic.?;
        const foretold: f32 = critic.judge(table.asPairs(), run.settings.fades, table.advantages);
        critic.learn(run.io, table.asPairs(), run.crowd.options.threads);
        if (run.round % run.settings.settles_every_rounds == 0) {
            try critic.settle();
        }
        return _f64(foretold);
    }

    /// THE ROUND's WEIGHTS INTO HIS AVERAGE (`Settings.average_share`).
    fn averageOn(run: *Run) void {
        run.averaged_rounds += 1;
        const share: f32 = 1 / @max(run.settings.average_share * run.averaged_rounds, 1);
        for (run.average, run.crowd.weights()) |*average, weight| {
            average.* += share * (weight - average.*);
        }
    }

    /// What the rounds since the last line showed, on the console and in `practice.csv`.
    fn sayStretch(run: *Run, minutes: f64) !void {
        const stretch: Stretch = run.since_said;
        run.since_said = .{};
        const decisions: f64 = stretch.decisions();
        const all_ms: f64 = stretch.play_ms + stretch.values_ms + stretch.study_ms;
        say(run.io, "{d:.1} min, round {d}: {d:.0} decisions a second, a round {d:.0} ms played, {d:.0} valued, " ++
            "{d:.0} learned from; worth {d:.4}, foreseen {d:.2} but for {d:.4}; agreed {d:.3}, gained {d:.7}; " ++
            "changed {d:.4} ({d:.4} there) in " ++
            "{d:.1} times over, {d:.0} % held back, rate {d:.7}, spread {d:.3}", .{
            minutes,
            run.round,
            1000 * decisions / all_ms,
            stretch.aRound(stretch.play_ms),
            stretch.aRound(stretch.values_ms),
            stretch.aRound(stretch.study_ms),
            stretch.worth(run.settings.discount),
            stretch.aRound(stretch.foreseen),
            stretch.aRound(stretch.surprise),
            stretch.agreed / @max(stretch.asked_to_agree, 1),
            stretch.aRound(stretch.gained),
            stretch.aRound(stretch.change),
            stretch.aRound(stretch.change_learned),
            stretch.aRound(stretch.epochs),
            100 * stretch.aRound(stretch.clipped),
            if (run.learner) |learner| learner.policy_rate else 0,
            run.crowd.options.spread,
        });
        var row: Io.Writer.Allocating = .init(run.gpa);
        defer row.deinit();
        try row.writer.print("{d:.3},{d},{d:.0},{d:.2},{d:.2},{d:.2}", .{
            minutes,
            run.round,
            decisions,
            stretch.aRound(stretch.play_ms),
            stretch.aRound(stretch.values_ms),
            stretch.aRound(stretch.study_ms),
        });
        try row.writer.print(",{d:.5},{d:.4},{d:.5},{d:.4},{d:.8},{d:.5},{d:.5},{d:.3},{d:.4},{d:.8},{d:.4}", .{
            stretch.worth(run.settings.discount),
            stretch.aRound(stretch.foreseen),
            stretch.aRound(stretch.surprise),
            stretch.agreed / @max(stretch.asked_to_agree, 1),
            stretch.aRound(stretch.gained),
            stretch.aRound(stretch.change),
            stretch.aRound(stretch.change_learned),
            stretch.aRound(stretch.epochs),
            stretch.aRound(stretch.clipped),
            if (run.learner) |learner| learner.policy_rate else 0,
            run.crowd.options.spread,
        });
        const holds: []const Hold = run.settings.lessons.holds;
        for (stretch.tallies[0..holds.len], holds) |tally, hold| {
            const each: f64 = _f64(@max(tally.decisions, 1));
            const worth: f64 = tally.worthWithFalls(_f64(run.settings.discount));
            say(run.io, "    {s:<8} {d:.2} m/s off, pulled {d:.3}, turned {d:.3} m, a fall every {d:.1} s; " ++
                "worth {d:.3}: speed {d:.3}, pose {d:.3}, slide {d:.3}, effort {d:.3}", .{
                hold.name,
                tally.speed_off_sum / each,
                tally.pull_sum / each,
                tally.turn_sum / each,
                tally.secondsPerFall(),
                worth,
                tally.worth.speed / each,
                tally.worth.pose / each,
                tally.worth.slide / each,
                tally.worth.effort / each,
            });
            try row.writer.print(",{d},{d},{d:.4},{d:.4},{d:.4},{d:.4}", .{
                tally.decisions,
                tally.falls,
                worth,
                tally.speed_off_sum / each,
                tally.pull_sum / each,
                tally.turn_sum / each,
            });
            inline for (practice.Worth.part_names) |name| {
                try row.writer.print(",{d:.4}", .{@field(tally.worth, name) / each});
            }
        }
        try row.writer.writeAll("\n");
        try run.practice_csv.append(run.io, row.written());
    }

    /// The head of `practice.csv`.
    fn practiceHead(gpa: Allocator, holds: []const Hold) ![]u8 {
        var head: Io.Writer.Allocating = .init(gpa);
        errdefer head.deinit();
        try head.writer.writeAll("minutes,round,decisions,play_ms,values_ms,study_ms,worth,foreseen,surprise,agreed," ++
            "gained,change,change_learned,epochs,held_back,rate,spread");
        for (holds) |hold| {
            for ([_][]const u8{ "decisions", "falls", "worth", "speed_off_mps", "pulled", "turned_m" }) |name| {
                try head.writer.print(",{s}_{s}", .{ hold.name, name });
            }
            inline for (practice.Worth.part_names) |name| {
                try head.writer.print(",{s}_worth_{s}", .{ hold.name, name });
            }
        }
        try head.writer.writeAll("\n");
        return head.toOwnedSlice();
    }

    /// WHERE THE ROUNDS SINCE THE LAST JUDGEMENT WERE WORTH CLEARLY LESS than his best ones, he is again who he was
    /// then, and goes on in steps half as large (this file's head).
    fn goBackIfWorse(run: *Run) void {
        const stretch: Stretch = run.since_judged;
        if (stretch.rounds == 0) {
            return;
        }
        const worth: f64 = stretch.worth(run.settings.discount);
        if (worth > run.best_worth) {
            run.best_worth = worth;
            @memcpy(run.best_weights, run.average);
            run.save("best.znet") catch |err| say(run.io, "best.znet not written: {s}", .{@errorName(err)});
            return;
        }
        if (worth >= run.best_worth - _f64(run.settings.goes_back_below)) {
            return;
        }
        run.step_share *= 0.5;
        say(run.io, "WORTH {d:.4} NOW AND {d:.4} AT HIS BEST: he goes back to that, and on in steps of {d:.2}", .{
            worth,
            run.best_worth,
            run.step_share,
        });
        @memcpy(run.crowd.weights(), run.best_weights);
        @memcpy(run.average, run.best_weights);
        run.averaged_rounds = 0;
        if (run.learner) |learner| {
            learner.beginPolicyAnew(run.best_weights, run.settings.first_rate * run.step_share);
        }
        if (run.last_layer) |*layer| {
            layer.forgetTheWay();
        }
    }

    /// HIS AVERAGE IS JUDGED in every hold, and saved.
    fn judge(run: *Run) !void {
        const minutes: f64 = run.minutesNow();
        run.judged_at_minutes = minutes;
        run.since_judged = .{};
        // The crowd plays the judged courses as his average, and the next round as himself again.
        const himself: []f32 = try run.gpa.dupe(f32, run.crowd.weights());
        defer run.gpa.free(himself);
        @memcpy(run.crowd.weights(), run.average);
        defer @memcpy(run.crowd.weights(), himself);
        say(run.io, "judged after {d:.1} min, round {d}:", .{ minutes, run.round });
        for (run.settings.lessons.holds) |hold| {
            const judgement: Judgement = try run.crowd.judge(run.io, hold, run.settings.judge_waits);
            const judged: Judged = .of(judgement.all);
            judged.sayIn(run.io, hold.name);
            var row: Io.Writer.Allocating = .init(run.gpa);
            defer row.deinit();
            try row.writer.print("{d:.3},{d},{s}", .{ minutes, run.round, hold.name });
            inline for (Judged.names) |name| {
                try row.writer.print(",{d:.4}", .{@field(judged, name)});
            }
            try row.writer.writeAll("\n");
            try run.judged_csv.append(run.io, row.written());
        }
        try run.save("walker.znet");
        if (minutes - run.kept_at_minutes >= _f64(run.settings.keep_every_minutes)) {
            run.kept_at_minutes = minutes;
            const whole_minutes: u32 = @trunc(minutes);
            const name: []u8 = try allocPrint(run.gpa, "walker_{d:0>3}.znet", .{whole_minutes});
            defer run.gpa.free(name);
            try run.save(name);
        }
    }

    /// The head of `judged.csv`.
    fn judgedHead(gpa: Allocator) ![]u8 {
        var head: Io.Writer.Allocating = .init(gpa);
        errdefer head.deinit();
        try head.writer.writeAll("minutes,round,hold");
        inline for (Judged.names) |name| {
            try head.writer.print(",{s}", .{name});
        }
        try head.writer.writeAll("\n");
        return head.toOwnedSlice();
    }

    /// His average as it is, as a player's file.
    fn save(run: *Run, name: []const u8) !void {
        const gpa: Allocator = run.gpa;
        const bytes: []u8 = try Player.encodeLearned(gpa, run.network, run.average, robot_walker.light_joints);
        defer gpa.free(bytes);
        const file_path: []const u8 = try run.path(name);
        defer gpa.free(file_path);
        try writeWhole(gpa, run.io, file_path, bytes);
        const head: []u8 = try Player.encodeHead(gpa, run.crowd.first.player.forward.widths, run.average);
        defer gpa.free(head);
        const stem: []const u8 = name[0 .. name.len - ".znet".len];
        const head_name: []u8 = try allocPrint(gpa, "{s}_head.znet", .{stem});
        defer gpa.free(head_name);
        const head_path: []const u8 = try run.path(head_name);
        defer gpa.free(head_path);
        try writeWhole(gpa, run.io, head_path, head);
    }
};

/// A file of lines in the run's folder, with `head` as its first if it is new.
fn openLines(
    gpa: Allocator,
    io: Io,
    folder: []const u8,
    name: []const u8,
    head: []const u8,
) !AppendingFile {
    const path: []const u8 = try join(gpa, &.{ folder, name });
    defer gpa.free(path);
    var file: AppendingFile = try .open(io, path);
    if (file.length == 0) {
        try file.append(io, head);
    }
    return file;
}

/// THE RUN in `folder`, on the card of `pipe`, or without a card.
fn practiseWith(
    gpa: Allocator,
    io: Io,
    folder: []const u8,
    settings: Settings,
    network: []const u8,
    threads: u32,
    pipe: ?*Pipe,
) !void {
    const takes: [7]TakeFile = gameTakes();
    const crowd: *Crowd = try .init(gpa, network, &takes, .{
        .pupils = settings.pupils,
        .stretches = settings.stretches,
        .chunks = settings.chunks,
        .in_pairs = settings.in_pairs,
        .threads = threads,
        .spread = settings.spread,
        .tries = settings.tries,
        .discount = settings.discount,
        .prices = settings.prices,
        .lessons = settings.lessons,
        .seed = settings.seed,
    });
    defer crowd.destroy();
    const table: *const practice.Round = &crowd.round;
    const forward: *const z.robot_dynaflow_learner.HostForward = &crowd.first.player.forward;
    const answers: u32 = _u32(table.chunkCount());
    var learner: ?*Learner = null;
    if (pipe) |card| {
        learner = try Learner.init(gpa, card, .{
            .told_width = practice.told_width,
            .policy_width = forward.widths[0],
            .policy_hidden = forward.widths[1..3],
            .choice_width = forward.widths[3],
            .decisions = _u32(crowd.first.player.layout.decisions),
            .last_layer_learns_alone = settings.last_layer_learns_alone,
            .critic_hidden = settings.critic_hidden,
            .most_rows = answers + _u32(table.stretches),
            .most_answers = answers,
            .batch_rows = settings.batch_rows,
        }, crowd.weights(), settings.first_rate, settings.seed);
    }
    defer if (learner) |on_the_card| {
        on_the_card.deinit();
    };
    const learns: []const u8 = if (!settings.last_layer_learns_alone)
        "all of him learns, on the card"
    else if (pipe == null)
        "his last layer learns, on the processor"
    else
        "his last layer learns, on the card";
    say(io, "{d} of him on {d} threads{s}, {d} times {d} tenths of a second each a round; {s}", .{
        settings.pupils,
        threads,
        if (settings.in_pairs) " in pairs" else "",
        settings.stretches,
        settings.chunks,
        learns,
    });

    const practice_head: []u8 = try Run.practiceHead(gpa, settings.lessons.holds);
    defer gpa.free(practice_head);
    const judged_head: []u8 = try Run.judgedHead(gpa);
    defer gpa.free(judged_head);
    const practice_csv: AppendingFile = try openLines(gpa, io, folder, "practice.csv", practice_head);
    defer practice_csv.close(io);
    const judged_csv: AppendingFile = try openLines(gpa, io, folder, "judged.csv", judged_head);
    defer judged_csv.close(io);
    var twin_critic: ?TwinCritic = null;
    if (settings.in_pairs) {
        twin_critic = try TwinCritic.init(gpa, table.feels, table.stretches / 2, table.chunks, settings.twin_critic);
    }
    defer if (twin_critic) |*critic| {
        critic.deinit();
    };
    var layer: ?LastLayer = null;
    if (pipe == null) {
        layer = try LastLayer.init(gpa, table.feels, table.numbers, table.chunkCount(), settings.last_layer);
    }
    defer if (layer) |*on_the_processor| {
        on_the_processor.deinit();
    };
    const average: []f32 = try gpa.dupe(f32, crowd.weights());
    defer gpa.free(average);
    const best_weights: []f32 = try gpa.dupe(f32, crowd.weights());
    defer gpa.free(best_weights);
    var run: Run = .{
        .gpa = gpa,
        .io = io,
        .folder = folder,
        .settings = settings,
        .network = network,
        .crowd = crowd,
        .learner = learner,
        .last_layer = layer,
        .twin_critic = twin_critic,
        // lint:off own-clock: a program's own timing, on the host
        .started = Io.Clock.now(.awake, io),
        .practice_csv = practice_csv,
        .judged_csv = judged_csv,
        .average = average,
        .best_weights = best_weights,
    };
    try run.goOn();
}

/// THE RUN in `folder`, on the graphics card if he learns there.
fn practise(
    gpa: Allocator,
    io: Io,
    folder: []const u8,
    settings: Settings,
    network: []const u8,
    threads: u32,
) !void {
    if (!settings.learnsOnTheCard()) {
        return practiseWith(gpa, io, folder, settings, network, threads, null);
    }
    try vulkan_host.startHeadlessWithScreen(64, 64);
    defer _ = vulkan_host.shutdown();
    const device: wgpu.DeviceHandle = wgpu.initDevice();
    var pipe: Pipe = try .initGpu(gpa, device, wgpu.getQueue(device), &kernelEntries());
    defer pipe.deinit();
    try useTensorCores(gpa, io, &pipe);
    try practiseWith(gpa, io, folder, settings, network, threads, &pipe);
}

// ------------------------------------------------------------------------------------------------------------------
// THE PROGRAM
// ------------------------------------------------------------------------------------------------------------------

/// Why settings can not be used; null where they can.
fn problemWith(settings: Settings) ?[]const u8 {
    const goes_evenly: bool = settings.pupils > 0 and settings.pupils % 8 == 0;
    if (!goes_evenly) {
        return "pupils: a multiple of eight";
    }
    const answers: u32 = settings.pupils * settings.stretches * settings.chunks;
    if (answers == 0) {
        return "stretches and chunks: at least 1";
    }
    const has_a_batch: bool = settings.batch_rows > 0 and settings.batch_rows <= answers;
    if (settings.learnsOnTheCard() and !has_a_batch) {
        return "batch_rows: more than a round has, pupils times stretches times chunks";
    }
    if (!(settings.spread > 0 and settings.last_spread > 0)) {
        return "spread and last_spread: above 0";
    }
    if (!(settings.learning.most_change > 0 and settings.last_most_change > 0)) {
        return "learning.most_change and last_most_change: above 0";
    }
    if (!(settings.last_layer.change > 0 and settings.last_change > 0)) {
        return "last_layer.change and last_change: above 0";
    }
    if (!(settings.discount > 0 and settings.discount < 1)) {
        return "discount: between 0 and 1";
    }
    if (settings.agreement_every_rounds == 0) {
        return "agreement_every_rounds: at least 1";
    }
    if (!(settings.average_share >= 0 and settings.average_share <= 1)) {
        return "average_share: between 0 and 1";
    }
    if (settings.in_pairs and (settings.chunks < 2 or settings.settles_every_rounds == 0)) {
        return "in_pairs: chunks from 2 on, settles_every_rounds from 1 on";
    }
    const holds: []const Hold = settings.lessons.holds;
    var shares: f32 = 0;
    for (holds) |hold| {
        shares += hold.share;
    }
    if (holds.len > Hold.most_of_them or @abs(shares - 1) > 0.001) {
        return "lessons.holds: at most eight, and their shares make 1";
    }
    return if (settings.judge_waits.len == 0) "judge_waits: at least one" else null;
}

/// The player's file at `path`, told from `folder`; the game's own where that is empty or "game". Null, and said, where
/// there is none.
fn readNetwork(
    arena: Allocator,
    io: Io,
    folder: []const u8,
    path: []const u8,
) !?[]const u8 {
    const is_the_games: bool = path.len == 0 or eql(u8, path, "game");
    if (is_the_games) {
        return assets.geno_policy_ground.bytes();
    }
    const whole_path: []const u8 = try resolveAlloc(arena, &.{ folder, path });
    return try readWhole(arena, io, whole_path, most_network_bytes) orelse {
        say(io, "refused: no {s}", .{whole_path});
        return null;
    };
}

pub fn main(init: std.process.Init) !u8 {
    const gpa: Allocator = init.gpa;
    const io: Io = init.io;
    const arena: Allocator = init.arena.allocator();
    const arguments: Args = cli.args(&init, Args, args_cli);
    const folder: []const u8 = arguments.@"--run";
    if (arguments.@"--measure".len > 0) {
        const network: []const u8 = try readNetwork(arena, io, ".", arguments.@"--measure") orelse return 1;
        const settings: Settings = if (folder.len == 0) .{} else try readSettings(gpa, arena, io, folder) orelse
            return 1;
        try measure(gpa, io, network, settings, arguments.@"--threads");
        return 0;
    }
    if (folder.len == 0) {
        say(io, "refused: --run names the run's folder", .{});
        return 1;
    }
    try native_os.makeFolder(io, folder);
    var settings: Settings = try readSettings(gpa, arena, io, folder) orelse return 1;
    if (arguments.@"--minutes" > 0) {
        settings.minutes = arguments.@"--minutes";
    }
    if (problemWith(settings)) |problem| {
        say(io, "refused: {s}", .{problem});
        return 1;
    }
    if (std.debug.runtime_safety) {
        say(io, "BUILT WITH THE SAFETY CHECKS - a night's trainers are built with -Dtrainer-fast=true", .{});
    }
    const network: []const u8 = try readNetwork(arena, io, folder, settings.network) orelse return 1;
    // A program left alone for hours, as `geno_trainer` is.
    _ = native_os.keepComputerAwake();
    defer native_os.letComputerSleep();
    _ = native_os.optOutOfPowerThrottling();
    const console_mode: ?native_os.ConsoleMode = native_os.turnOffConsoleQuickEdit();
    defer if (console_mode) |mode| {
        native_os.restoreConsoleMode(mode);
    };
    try practise(gpa, io, folder, settings, network, arguments.@"--threads");
    return 0;
}
