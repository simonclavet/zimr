//! imaginer_trainer - THE MOTION A STICK ASKS FOR, TAUGHT TO A FLOW (robotgpu_plan.md 4.23 E, D36), headless
//!
//!     zig build imaginer-trainer
//!     zig-out/headless/bin/imaginer_trainer --run=../runs/imaginer
//!
//! In the run's folder, `imaginer.zon` says what to teach and for how long (`Settings`; written with every default if
//! there is none). In order:
//!
//!     1  hours of the motion matching character, asked what the training's players ask (`robot_imaginer.Tracks`), and
//!        their table (`robot_imaginer.Table`)
//!     2  HALF A SECOND OF MOTION AS ONE CODE, and back: a chunk autoencoder (`character_flow_kit.ChunkAutoencoder`) -
//!        or a code written by hand, which has no lesson (`Settings.code_by_hand`, `motion_code.MotionCode`)
//!     3  THE FLOW over those codes (`ChunkCodeFlow`), told what the player asks - and begun, where the settings say
//!        so, as at play: on frames that the code gave back (`Settings.RebuiltStarts`)
//!     4  kept: `imaginer.znet` (`robot_imaginer.Kept`)
//!     5  WHAT IS LEFT OF A MOTION, chunk by chunk from motion matching's own frames: by the code, and by the flow
//!     6  MEASURED ALONE, without physics, on the minutes a policy is judged by (`robot_course.Stick`): characters who
//!        play what it draws, chunk after chunk, beside motion matching asked the same - as motions
//!        (`robot_course.WatchedCourse`), `motions.json`
//!
//! `--measure` does the last two alone, on the file kept.

const std = @import("std");
const cli = @import("cli");
const z = @import("zimr");
const zm = @import("zm");
const hypot = zm.hypot;
const zn_mlp = @import("zn_mlp");
/// The same kernels at the pages' sizes, on the processor: what the tensor cores' products are held against.
const zn_mlp_twin = @import("zn_mlp_twin");
/// The kit's kernels and its native ones - the tensor cores' products - at this tool's sizes.
const kit_spirv: []const u8 = @embedFile("zn_mlp_spv");
const kit_native_spirv: []const u8 = @embedFile("zn_mlp_native_spv");

const character_flow = z.character_flow;
const flow_kit = z.character_flow_kit;
const geno = z.robot_geno;
const imaginer = z.robot_imaginer;
const latent_kit = z.robot_latent_kit;
const robot_course = z.robot_course;
const motion_code = z.motion_code;
const robot_stream = z.robot_stream;
const rbt = z.robot;
const wgpu = z.wgpu;
const vulkan_host = wgpu.vulkan_host;

const Allocator = std.mem.Allocator;
const ArenaAllocator = std.heap.ArenaAllocator;
const ArrayList = std.ArrayList;
const Io = std.Io;
const Random = std.Random;
const join = std.fs.path.join;
const resolveAlloc = std.fs.path.resolveAlloc;
const readWhole = z.native_os.readWhole;
const writeWhole = z.native_os.writeWhole;

const ChunkAutoencoder = flow_kit.ChunkAutoencoder(zn_mlp);
const ChunkCodeFlow = flow_kit.ChunkCodeFlow(zn_mlp);
/// The flow's shape as its file keeps it.
const FlowCounts = [flow_kit.CodeFlowShape.count]u32;
const GenoMotions = robot_stream.GenoMotions;
const Imaginer = imaginer.Imaginer;
const Kept = imaginer.Kept;
const Body = motion_code.Body;
const Limbs = motion_code.Limbs;
const Liveliness = imaginer.Liveliness;
const MotionCode = motion_code.MotionCode;
const Pipe = z.Compute(zn_mlp);
const TimescaledWindow = flow_kit.TimescaledWindow;
const WatchedCourse = robot_course.WatchedCourse;

const pow = zm.pow;
const _f32 = zm._f32;
const _f64 = zm._f64;
const _u32 = zm._u32;

/// WHAT IS TAUGHT, AND FOR HOW LONG (`imaginer.zon`).
const Settings = struct {
    /// Where the takes are (`robot_stream.readTakeFolder`), told from the run's folder.
    takes: []const u8 = "../../lafan_stream",
    /// The motion matching characters it learns from, and how long each plays, in seconds.
    characters: u32 = 256,
    seconds: f32 = 45,
    player: robot_stream.PlayerSettings = .{ .dance_share = 0.06 },
    /// The file of what motion matching answered a policy's bodies with (`robot_imaginer.Answers`), told from the run's
    /// folder - empty for none - and the share of every batch that is drawn from them.
    answers: []const u8 = "",
    own_answers: OwnAnswers = .{},
    answers_share: f32 = 0.25,
    /// Of those, the share that begins at the very frame he was answered at, which is how he begins a chunk at play. 0:
    /// as often as each of the frames after it - one window in eight (Dec 23).
    answers_first_share: f32 = 0,
    /// Of the windows of a dance, the share that is told how lively they are; at play he is told too, always
    /// (`robot_imaginer.Liveliness`). 0: nobody ever is.
    liveliness_told_share: f32 = 0,
    /// A chunk is 16 frames, 0.53 s: about a step.
    chunk_code: flow_kit.ChunkCodeSettings = .{ .chunk_frames = 16 },
    /// THE CODE WRITTEN BY HAND, NO AUTOENCODER (`motion_code.MotionCode`), of chunks cut so. Nothing of it is taught:
    /// `autoencoder_minutes` is not looked at, nor are `chunk_code`'s frames, width and layers. Null: one is taught.
    code_by_hand: ?motion_code.Shape = null,
    /// HOW MUCH THE BONES DIFFER IN THE CODE's LOSS: each one's weight there, the share of a body's mesh that it moves
    /// (`character_flow.writePoseWeights`), to this power. 1: the reference's weights, under which a hand counts a
    /// hundredth of the hips; 0: every bone alike.
    bone_weight_power: f32 = 1,
    /// Its `goal_input_numbers` are the goal's own (`robot_imaginer.goal_input_numbers`), whatever a recipe says.
    flow: flow_kit.KinematicFlowSettings = .{ .goal_drop_share = 0.15 },
    /// A quarter of the windows begin off the motion and come back to it, so that it can go on from a body.
    funnel: flow_kit.FunnelSettings = .{ .share = 0.25, .most_steps = 15 },
    /// Whether a dance's windows do too. What begins part of the way to another moment is neither of the two, and he
    /// who learns to dance from there dances small (plan 4.28 e).
    pushes_dances: bool = true,
    rebuilt_starts: RebuiltStarts = .{},
    autoencoder_minutes: f32 = 15,
    flow_minutes: f32 = 35,
    measure: Measure = .{},

    /// HIS OWN DRIFT ANSWERED (`robot_imaginer.answerImaginer`): so many times over, from where an imaginer taught
    /// before comes to by himself. His file is told from the run's folder; empty: none.
    const OwnAnswers = struct {
        imaginer: []const u8 = "",
        count: usize = 12_288,
        characters: usize = 128,
        /// Every so many minutes of the flow's lesson HE HIMSELF, as he then is, is answered as many times, and those
        /// answers take the place of the last (`Renewal`). 0: never.
        renewed_every_minutes: f32 = 0,
    };

    /// HIS OWN FRAMES AS STARTS (`character_flow_kit.RebuiltStarts`): `share` of the flow's windows begin on one of
    /// `count` frames that the code gave back, as every chunk he draws at play does but the first. 0: none does.
    const RebuiltStarts = struct {
        share: f32 = 0,
        count: u32 = 65_536,
    };

    const Measure = struct {
        characters: u32 = 32,
        /// How he plays his chunks.
        played: Imaginer.Settings = .{},
    };

    /// How many frames a chunk is, whichever code it has.
    fn chunkFrames(settings: Settings) u32 {
        const shape: motion_code.Shape = settings.code_by_hand orelse return settings.chunk_code.chunk_frames;
        return _u32(shape.chunk_frames);
    }
};

/// A CODE WRITTEN BY HAND, and the body it is played on.
const ByHand = struct {
    code: MotionCode,
    body: Body,
};

const settings_file: []const u8 = "imaginer.zon";
const kept_file: []const u8 = "imaginer.znet";
const motions_file: []const u8 = "motions.json";
const most_settings_bytes: usize = 1 << 20;
const most_kept_bytes: usize = 1 << 30;

const Args = struct {
    @"--run": []const u8 = "",
    @"--measure": bool = false,
    @"--leaders": []const u8 = "",
    @"--threads": u32 = 14,
};

const args_cli: cli.Config(Args) = .{
    .prog = "imaginer_trainer",
    .description = "Teaches a flow the motion a player's stick asks for, from the motion matching character, in a " ++
        "run folder, then measures its steps.",
    .args = .{
        .@"--run" = .{ .description = "the run's folder: imaginer.zon is read there, or written with defaults" },
        .@"--measure" = .{ .description = "teach nothing: measure the imaginer.znet kept there" },
        .@"--leaders" = .{
            .description = "teach nothing: play the sticks by motion matching alone, with each of these settings " ++
                "- a list of matched_character.Settings, in zon - and say how it goes",
        },
        .@"--threads" = .{ .description = "how many threads the motion matching characters play on" },
    },
};

/// A line on the console.
fn say(io: Io, comptime format: []const u8, arguments: anytype) void {
    var line_buffer: [512]u8 = undefined;
    var stdout_writer: Io.File.Writer = Io.File.stdout().writerStreaming(io, &line_buffer);
    const writer: *Io.Writer = &stdout_writer.interface;
    writer.print("imaginer_trainer: " ++ format ++ "\n", arguments) catch return;
    writer.flush() catch return;
}

fn readSettings(
    gpa: Allocator,
    arena: Allocator,
    io: Io,
    folder: []const u8,
) !?Settings {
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

// ------------------------------------------------------------------------------------------------------------------
// GENO, HIS MOTIONS, THE DEVICE
// ------------------------------------------------------------------------------------------------------------------

/// GENO AND THE MOTIONS PLAYED ON HIM, as a policy's trainer has them.
const Stage = struct {
    document: z.codecs.xml.Document,
    described: z.mjcf.Robot,
    imported: z.robot_mjcf.Imported,
    motions: GenoMotions,

    fn init(
        stage: *Stage,
        gpa: Allocator,
        arena: Allocator,
        io: Io,
        folder: []const u8,
        settings: Settings,
    ) !void {
        stage.* = .{ .document = undefined, .described = undefined, .imported = undefined, .motions = undefined };
        stage.document = try z.codecs.xml.parse(gpa, z.robot_geno_model, null);
        errdefer stage.document.deinit();
        stage.described = try z.mjcf.readRobot(gpa, &stage.document);
        errdefer stage.described.deinit();
        stage.imported = try z.robot_mjcf.build(gpa, &stage.described, geno.physicsOptions());
        errdefer stage.imported.deinit();
        var takes_arena: ArenaAllocator = .init(gpa);
        defer takes_arena.deinit();
        const takes_folder: []const u8 = try resolveAlloc(arena, &.{ folder, settings.takes });
        var why: []const u8 = "";
        const files: []const z.matched_character.TakeFile =
            robot_stream.readTakeFolder(takes_arena.allocator(), io, takes_folder, &why) catch |err| {
                say(io, "refused: takes: {s}", .{why});
                return err;
            };
        var bind: geno.Posed = try geno.readPose(gpa, geno.bind_bvh);
        defer bind.deinit(gpa);
        stage.motions = try GenoMotions.init(gpa, &stage.imported, bind, files);
        say(io, "{d} takes on Geno", .{files.len});
    }

    fn deinit(stage: *Stage, gpa: Allocator) void {
        _ = gpa;
        stage.motions.deinit();
        stage.imported.deinit();
        stage.described.deinit();
        stage.document.deinit();
        stage.* = undefined;
    }
};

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
// TAUGHT
// ------------------------------------------------------------------------------------------------------------------

/// THE TWO NETWORKS on the device, for a table of `frame_count` frames.
const Networks = struct {
    autoencoder: ChunkAutoencoder,
    flow: ChunkCodeFlow,

    fn init(
        arena: Allocator,
        io: Io,
        settings: Settings,
        chunk_code: flow_kit.ChunkCodeSettings,
        frame_count: usize,
        pose_width: usize,
    ) !Networks {
        var layout: z.kit_mlp.KitLayout = .{};
        const begins_on_his_own: bool = settings.rebuilt_starts.share > 0;
        const autoencoder: ChunkAutoencoder = try .initWithSpareRows(
            arena,
            &layout,
            @intCast(frame_count),
            if (begins_on_his_own) settings.rebuilt_starts.count else 0,
            @intCast(pose_width),
            chunk_code,
        );
        const rollouts: flow_kit.RolloutShape = .{
            .rollouts = settings.measure.characters,
            .frames = 1 + chunk_code.chunk_frames,
        };
        var flow_settings: flow_kit.KinematicFlowSettings = settings.flow;
        flow_settings.goal_input_numbers = imaginer.goal_input_numbers;
        const flow: ChunkCodeFlow = .init(&layout, autoencoder, flow_settings, rollouts);
        layout.checkFitsKit(zn_mlp) catch |err| {
            say(io, "refused: {t}: {d} million floats of activations of {d}, {d} of parameters of {d}", .{
                err,
                layout.acts_floats >> 20,
                zn_mlp.acts_len >> 20,
                layout.params_floats >> 20,
                zn_mlp.config.max >> 20,
            });
            return err;
        };
        return .{ .autoencoder = autoencoder, .flow = flow };
    }
};

/// The windows of a dance as they were before they were pushed: `goals` are the table's, [row][number], a chunk's that
/// of its first frame.
fn leaveDances(goals: []const f32, batch: []TimescaledWindow) void {
    const width: usize = imaginer.goal_width;
    for (batch) |*window| {
        const first_row: usize = @trunc(window.first_row);
        const goal: *const [imaginer.goal_width]f32 = goals[(first_row + 1) * width ..][0..imaginer.goal_width];
        if (imaginer.Table.isToDance(goal)) {
            window.push_share = 0;
        }
    }
}

/// Motion matching's answers from where `he` comes to by himself, the `time`-th that a run asks for: by players whom
/// the tracks do not follow, others every time, asking the same.
fn answersTo(
    gpa: Allocator,
    io: Io,
    motions: *const GenoMotions,
    he: *const Imaginer,
    settings: Settings,
    threads: u32,
    time: u32,
) !imaginer.Answers {
    const asked: Settings.OwnAnswers = settings.own_answers;
    var player: robot_stream.PlayerSettings = settings.player;
    player.seed +%= 2000 * (1 + time);
    const options: robot_stream.Stream.Options = .{
        .characters = asked.characters,
        .player = player,
        .threads = threads,
        .io = io,
    };
    return imaginer.answerImaginer(gpa, motions, he, options, settings.chunkFrames(), asked.count);
}

/// WHAT IS KEPT OF HIM beside his networks' weights, which are read from the device as they are when he is written: at
/// the end of his lesson, and in the middle of it to play (`Renewal`).
const Keeper = struct {
    pipe: *Pipe,
    networks: *const Networks,
    statistics: character_flow.PoseStatistics,
    pose_weights: []const f32,
    codes: flow_kit.LatentStatistics,
    by_hand: ?ByHand,
    chunk_frames: u32,
    liveliness: ?Liveliness.Ranks,

    /// His file's bytes: the caller's to free.
    fn encode(keeper: Keeper, gpa: Allocator) ![]u8 {
        const autoencoder: *const ChunkAutoencoder = &keeper.networks.autoencoder;
        const flow: *const ChunkCodeFlow = &keeper.networks.flow;
        const codes: flow_kit.LatentStatistics = keeper.codes;
        // Both networks' weights, each at its place of one array that reaches past both.
        const autoencoder_start: u32 = autoencoder.encoder.paramsStart();
        const autoencoder_end: u32 = autoencoder.decoder.paramsEnd();
        const flow_start: u32 = flow.network.params_start;
        const flow_end: u32 = flow_start + flow.network.parameter_count;
        const weights: []f32 = try gpa.alloc(f32, @max(autoencoder_end, flow_end));
        defer gpa.free(weights);
        try autoencoder.readWeights(gpa, keeper.pipe, weights);
        try flow.readWeights(gpa, keeper.pipe, weights);
        const flow_shape: FlowCounts = flow.weightShape().counts();
        const kept: Kept = .{
            .statistics = keeper.statistics,
            .pose_weights = keeper.pose_weights,
            .codes = .{
                .offsets = codes.offsets,
                .scales = codes.scales,
                .spreads = codes.spreads,
                .lowest = codes.lowest,
                .highest = codes.highest,
            },
            .code = if (keeper.by_hand) |written| .{ .written = .{
                .chunk_frames = keeper.chunk_frames,
                .rows = written.code.rows,
                .sizes = written.code.sizes,
                .body = written.body,
            } } else .{ .learned = .{
                .shape = &autoencoder.weightShape(),
                .numbers = weights[autoencoder_start..autoencoder_end],
            } },
            .flow = .{ .shape = &flow_shape, .numbers = weights[flow_start..flow_end] },
            .liveliness = keeper.liveliness,
        };
        return kept.encode(gpa);
    }
};

/// HE IS CORRECTED WHERE HE HIMSELF COMES TO, IN THE MIDDLE OF HIS LESSON (`OwnAnswers.renewed_every_minutes`). From
/// motion matching's own frames every chunk he draws is whole; what he loses he loses chunk after chunk, in places that
/// nobody showed him what to do in, and as he learns those places change (plan 4.28 k). So he is kept and plays as he
/// now is, motion matching says from where he then stands what it would do, and that is learned instead of the last.
/// The device waits meanwhile: a minute or two.
const Renewal = struct {
    gpa: Allocator,
    io: Io,
    motions: *const GenoMotions,
    reader: *const imaginer.Reader,
    folder: []const u8,
    settings: Settings,
    threads: u32,
    table: *imaginer.Table,
    keeper: Keeper,

    /// `renewals` were made, `taught_ms` of the lesson are over and `left_ms` are to come: none is made that he has not
    /// half as long to learn from.
    fn isDue(
        renewal: Renewal,
        renewals: u32,
        taught_ms: f64,
        left_ms: f64,
    ) bool {
        const every_ms: f64 = 60_000 * _f64(renewal.settings.own_answers.renewed_every_minutes);
        return taught_ms >= every_ms * _f64(renewals + 1) and left_ms >= 0.5 * every_ms;
    }

    /// The `time`-th, from 1.
    fn answer(renewal: Renewal, time: u32) !void {
        const gpa: Allocator = renewal.gpa;
        const settings: Settings = renewal.settings;
        const keeper: Keeper = renewal.keeper;
        const started_ms: f64 = wgpu.nowMs();
        const kept_bytes: []const u8 = try keeper.encode(gpa);
        defer gpa.free(kept_bytes);
        // Kept as he is, too: a lesson that is broken off leaves him.
        const kept_path: []const u8 = try join(gpa, &.{ renewal.folder, kept_file });
        defer gpa.free(kept_path);
        try writeWhole(gpa, renewal.io, kept_path, kept_bytes);
        var he: Imaginer = try .init(gpa, kept_bytes, settings.measure.played);
        defer he.deinit();
        var answers: imaginer.Answers =
            try answersTo(gpa, renewal.io, renewal.motions, &he, settings, renewal.threads, time);
        defer answers.deinit();

        const table: *imaginer.Table = renewal.table;
        const first_row: usize = table.last_set_row;
        try table.answerAnew(renewal.reader, &answers, settings.chunkFrames());
        var generator: Random.DefaultPrng = .init(1 + time);
        table.tellRows(first_row, settings.liveliness_told_share, generator.random());
        const frames: []const f32 = table.examples.normalised[first_row * table.examples.width ..];
        keeper.networks.autoencoder.uploadFrames(keeper.pipe, first_row, frames);
        keeper.networks.flow.uploadGoals(keeper.pipe, first_row, table.goals[first_row * imaginer.goal_width ..]);
        say(renewal.io, "answered anew where he now comes to: {d} times, in {d:.0} s", .{
            answers.count,
            (wgpu.nowMs() - started_ms) / 1000,
        });
    }
};

/// ONE NETWORK TAUGHT AFTER THE OTHER, each for the minutes it is given: batches of windows drawn from the table, some
/// pushed off the motion (`Funnel`), the rate falling to nothing at the end.
const Lesson = struct {
    gpa: Allocator,
    io: Io,
    pipe: *Pipe,
    networks: *Networks,
    examples: character_flow.FlowExamples,
    funnel: *const flow_kit.Funnel,
    /// [row][number]: the table's goals, where the windows of a dance are not pushed; null: any may be.
    goals_of_dances_left: ?[]const f32 = null,
    /// The flow's lesson alone has them: the code must be learned before it gives a frame back.
    rebuilt_starts: ?flow_kit.RebuiltStarts = null,
    /// The table's rows from `first_answer_row` on are drawn at this share of every batch; 0: as the others.
    answers_share: f32,
    answers_first_share: f32,
    first_answer_row: usize,
    /// The flow's lesson alone: null, his answers stay what they were.
    renewal: ?Renewal = null,

    const Which = enum { autoencoder, flow };

    /// The loss is read back, and the updates to come counted again, every so many.
    const updates_between_looks: u32 = 100;
    const ms_between_lines: f64 = 60_000;

    fn teach(lesson: Lesson, which: Which, minutes: f32) !void {
        const gpa: Allocator = lesson.gpa;
        const pipe: *Pipe = lesson.pipe;
        const autoencoder: *ChunkAutoencoder = &lesson.networks.autoencoder;
        const flow: *ChunkCodeFlow = &lesson.networks.flow;
        const chunk_frames: u32 = autoencoder.settings.chunk_frames;
        const batch_rows: u32 = switch (which) {
            .autoencoder => autoencoder.settings.batch_windows,
            .flow => flow.settings.batch_rows,
        };
        const seed: u64 = switch (which) {
            .autoencoder => autoencoder.settings.seed,
            .flow => flow.settings.seed,
        };
        // How many updates the rate falls to nothing over.
        const planned: *u32 = switch (which) {
            .autoencoder => &autoencoder.settings.training_steps,
            .flow => &flow.settings.training_steps,
        };
        const examples: character_flow.FlowExamples = lesson.examples;
        var windows: flow_kit.ExampleWindows =
            try .init(gpa, examples.previous_rows, examples.next_rows, chunk_frames);
        defer windows.deinit(gpa);
        if (lesson.answers_share > 0) {
            windows.poolLastRows(_u32(lesson.first_answer_row), lesson.answers_share);
        }
        const begins_where_answered: bool = lesson.answers_share > 0 and lesson.answers_first_share > 0;
        if (begins_where_answered) {
            try windows.drawPoolStarts(gpa, lesson.answers_first_share);
            say(lesson.io, "{d:.0}% of the windows begin where he was answered, {d} such windows of {d} answers'", .{
                100 * lesson.answers_share * lesson.answers_first_share,
                windows.pool_starts.len,
                windows.eligible.len - windows.pool_first,
            });
        }
        const batch: []TimescaledWindow = try gpa.alloc(TimescaledWindow, batch_rows);
        defer gpa.free(batch);
        var generator: Random.DefaultPrng = .init(seed);
        const random: Random = generator.random();
        const budget_ms: f64 = 60_000 * _f64(minutes);
        const started_ms: f64 = wgpu.nowMs();
        var next_line_ms: f64 = started_ms;
        // How often he was answered anew, and for how long he was not taught meanwhile.
        var renewals: u32 = 0;
        var answering_ms: f64 = 0;
        var update: u32 = 0;
        while (update < planned.*) {
            windows.drawTimescaled(random, 0, batch);
            if (lesson.funnel.settings.isOn()) {
                lesson.funnel.pushWindows(random, batch);
            }
            if (lesson.goals_of_dances_left) |goals| {
                leaveDances(goals, batch);
            }
            if (lesson.rebuilt_starts) |starts| {
                starts.beginWindows(random, batch);
            }
            switch (which) {
                .autoencoder => autoencoder.trainStep(pipe, batch),
                .flow => flow.trainStep(pipe, autoencoder, batch),
            }
            update += 1;
            const looks: bool = update % updates_between_looks == 0 or update == planned.*;
            if (!looks) {
                continue;
            }
            const loss: f32 = switch (which) {
                .autoencoder => loss: {
                    autoencoder.recordLoss(pipe);
                    break :loss try autoencoder.readLoss(gpa, pipe);
                },
                .flow => loss: {
                    flow.recordLoss(pipe);
                    break :loss try flow.readLoss(gpa, pipe);
                },
            };
            const now_ms: f64 = wgpu.nowMs();
            const update_ms: f64 = (now_ms - started_ms - answering_ms) / _f64(update);
            const left_ms: f64 = @max(budget_ms - (now_ms - started_ms), 0);
            const more: u32 = @trunc(@min(left_ms / update_ms, 1.0e8));
            planned.* = update + more;
            const is_last: bool = more == 0;
            if (now_ms >= next_line_ms or is_last) {
                next_line_ms = now_ms + ms_between_lines;
                say(lesson.io, "the {t}: update {d} of {d}, {d:.1} ms each, the loss {d:.5}", .{
                    which,
                    update,
                    planned.*,
                    update_ms,
                    loss,
                });
            }
            const renewal: Renewal = lesson.renewal orelse continue;
            if (renewal.isDue(renewals, now_ms - started_ms, left_ms)) {
                renewals += 1;
                try renewal.answer(renewals);
                answering_ms += wgpu.nowMs() - now_ms;
            }
        }
    }
};

/// WHAT IS KEPT DRAWS WHAT THE DEVICE DRAWS: a chunk after each of a few of the table's frames, asked what is asked
/// there, by the networks on the device and by the file's on the processor, from the same noise. How far apart two of
/// their numbers are at most is said.
fn holdAgainstDevice(
    gpa: Allocator,
    io: Io,
    pipe: *Pipe,
    networks: *const Networks,
    table: imaginer.Table,
    kept_bytes: []const u8,
) !void {
    var arena_state: ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    // As the decoder's layer alone reads a code: the device reaches for nothing.
    var taught: Imaginer = try .init(gpa, kept_bytes, .{ .reaches = false });
    defer taught.deinit();
    const pose_width: usize = table.examples.width;
    const goal_width: usize = imaginer.goal_width;
    const row_count: usize = networks.flow.rollout_shape.rollouts;
    const starts: []f32 = try arena.alloc(f32, row_count * pose_width);
    const goals: []f32 = try arena.alloc(f32, row_count * goal_width);
    for (0..row_count) |row| {
        const frame: usize = row * table.examples.frame_count / row_count;
        @memcpy(starts[row * pose_width ..][0..pose_width], table.examples.rowOf(frame));
        @memcpy(goals[row * goal_width ..][0..goal_width], table.goals[frame * goal_width ..][0..goal_width]);
    }
    const noise: []f32 = try arena.alloc(f32, networks.flow.rolloutNoiseFloats());
    var generator: Random.DefaultPrng = .init(1);
    for (noise) |*number| {
        number.* = generator.random().floatNorm(f32);
    }
    // [frame][row][number], the starts first.
    const drawn: []f32 = try arena.alloc(f32, networks.flow.rolloutFramesFloats());
    const asked: flow_kit.RolloutGoals = .{ .starts = goals, .input_numbers = imaginer.goal_input_numbers };
    try networks.flow.sampleRollouts(gpa, pipe, &networks.autoencoder, starts, asked, noise, drawn);
    var room: Imaginer.Room = try .init(gpa, &taught, row_count);
    defer room.deinit();
    const code_width: usize = networks.autoencoder.settings.code_width;
    const chunks: []const f32 = taught.drawChunks(&room, starts, goals, noise[0 .. row_count * code_width]);
    const played_frames: usize = taught.settings.played_frames;
    var most_apart: f32 = 0;
    for (0..row_count) |row| {
        for (0..played_frames) |frame| {
            const own: []const f32 = chunks[(row * played_frames + frame) * pose_width ..][0..pose_width];
            const devices: []const f32 = drawn[((1 + frame) * row_count + row) * pose_width ..][0..pose_width];
            for (own, devices) |one, other| {
                most_apart = @max(most_apart, @abs(one - other));
            }
        }
    }
    say(io, "what is kept draws what the device draws, to {e:.1} of a normalised number", .{most_apart});
    // And the other way: the codes of windows spread over the table.
    const code_rows: []u32 = try arena.alloc(u32, row_count);
    const devices_codes: []f32 = try arena.alloc(f32, row_count * code_width);
    const own_codes: []f32 = try arena.alloc(f32, row_count * code_width);
    const chunk_frames: u32 = networks.autoencoder.settings.chunk_frames;
    var windows: flow_kit.ExampleWindows =
        try .init(gpa, table.examples.previous_rows, table.examples.next_rows, chunk_frames);
    defer windows.deinit(gpa);
    var encoder: imaginer.Encoder = try .init(gpa, kept_bytes);
    defer encoder.deinit();
    const window_rows: []f32 = try arena.alloc(f32, row_count * encoder.window_width);
    for (code_rows, 0..) |*first_row, row| {
        const pair: u32 = windows.eligible[row * windows.eligible.len / row_count];
        first_row.* = table.examples.previous_rows[pair];
        const frames: []const f32 = table.examples.normalised[first_row.* * pose_width ..][0..encoder.window_width];
        @memcpy(window_rows[row * encoder.window_width ..][0..encoder.window_width], frames);
    }
    try networks.autoencoder.encodeWindows(gpa, pipe, code_rows, devices_codes);
    encoder.encode(window_rows, try arena.alloc(f32, encoder.roomNumbers(row_count)), own_codes);
    var codes_apart: f32 = 0;
    for (own_codes, devices_codes) |own, devices| {
        codes_apart = @max(codes_apart, @abs(own - devices));
    }
    say(io, "and writes the codes that it writes, to {e:.1}", .{codes_apart});
    // And its table is this one: what is asked in the last rows, which he may have been answered anew in.
    const rows_read: usize = @min(table.examples.frame_count, 1000);
    const first_row: usize = table.examples.frame_count - rows_read;
    const devices_goals: []f32 = try arena.alloc(f32, rows_read * goal_width);
    try networks.flow.readGoals(gpa, pipe, first_row, devices_goals);
    var goals_apart: f32 = 0;
    for (devices_goals, table.goals[first_row * goal_width ..]) |devices, own| {
        goals_apart = @max(goals_apart, @abs(devices - own));
    }
    say(io, "and has the table's goals in its last {d} rows, to {e:.1}", .{ rows_read, goals_apart });
}

/// What motion matching answered a policy's bodies with, of the file the settings name; null where they name none.
fn readAnswers(
    gpa: Allocator,
    io: Io,
    motions: *const GenoMotions,
    folder: []const u8,
    settings: Settings,
) !?imaginer.Answers {
    if (settings.answers.len == 0) {
        return null;
    }
    var arena_state: ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    const path: []const u8 = try resolveAlloc(arena, &.{ folder, settings.answers });
    const bytes: []const u8 = try readWhole(arena, io, path, most_kept_bytes) orelse {
        say(io, "refused: answers: no file {s}", .{path});
        return error.NoAnswers;
    };
    const answers: imaginer.Answers = try .decode(gpa, motions, bytes);
    say(io, "{d} of motion matching's answers to a policy's bodies: {s}", .{ answers.count, path });
    return answers;
}

/// Motion matching's answers from where the imaginer the settings name comes to by himself; null where they name none.
fn answerItself(
    gpa: Allocator,
    io: Io,
    motions: *const GenoMotions,
    folder: []const u8,
    settings: Settings,
    threads: u32,
) !?imaginer.Answers {
    const asked: Settings.OwnAnswers = settings.own_answers;
    if (asked.imaginer.len == 0) {
        const are_to_be_renewed: bool = asked.renewed_every_minutes > 0;
        if (are_to_be_renewed) {
            say(io, "refused: own_answers: renewed ones take the place of the first, and no imaginer is named", .{});
            return error.NoAnswers;
        }
        return null;
    }
    const started_ms: f64 = wgpu.nowMs();
    var arena_state: ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    const path: []const u8 = try resolveAlloc(arena, &.{ folder, asked.imaginer });
    const bytes: []const u8 = try readWhole(arena, io, path, most_kept_bytes) orelse {
        say(io, "refused: own_answers: no file {s}", .{path});
        return error.NoAnswers;
    };
    var before: Imaginer = try .init(gpa, bytes, settings.measure.played);
    defer before.deinit();
    const answers: imaginer.Answers = try answersTo(gpa, io, motions, &before, settings, threads, 0);
    say(io, "{d} of motion matching's answers from where he comes to by himself, in {d:.0} s: {s}", .{
        answers.count,
        (wgpu.nowMs() - started_ms) / 1000,
        path,
    });
    return answers;
}

fn mean(numbers: []const f32) f32 {
    var sum: f32 = 0;
    for (numbers) |number| {
        sum += number;
    }
    return sum / _f32(numbers.len);
}

/// The number that `share` of `numbers` are under. They are left sorted.
fn ofShare(numbers: []f32, share: f32) f32 {
    std.mem.sortUnstable(f32, numbers, {}, std.sort.asc(f32));
    const place: usize = @trunc(share * _f32(numbers.len));
    return numbers[@min(place, numbers.len - 1)];
}

/// THE BONES' WEIGHTS IN THE CODE's LOSS EVENED OUT (`Settings.bone_weight_power`): each to the power `power`, and
/// together as heavy as they were, so that they count beside the root's numbers what they did.
fn evenBoneWeights(layout: character_flow.PoseLayout, power: f32, weights: []f32) void {
    for ([_]character_flow.PoseKind{ .rotations, .angular_velocities }) |kind| {
        const range: character_flow.PoseRange = layout.rangeOf(kind);
        const of_bones: []f32 = weights[range.first..][0..range.count];
        const heaviness: f32 = mean(of_bones);
        for (of_bones) |*weight| {
            weight.* = pow(weight.*, power);
        }
        const evened_heaviness: f32 = mean(of_bones);
        for (of_bones) |*weight| {
            weight.* *= heaviness / evened_heaviness;
        }
    }
}

/// How far the codes' numbers spread, in the code's own units: whether some are far larger than others, which are then
/// all that a lesson sees.
fn tellSpreads(gpa: Allocator, io: Io, codes: flow_kit.LatentStatistics) !void {
    const spreads: []f32 = try gpa.alloc(f32, codes.width);
    defer gpa.free(spreads);
    var still: usize = 0;
    for (spreads, codes.spreads, codes.scales) |*spread, share, scale| {
        spread.* = share * scale;
        still += @intFromBool(spread.* == 0);
    }
    say(io, "a code's numbers spread by {e:.1} (a tenth of them less), {e:.1} (half), {e:.1} (nine tenths), at most " ++
        "{e:.1}; {d} of {d} never change", .{
        ofShare(spreads, 0.1),
        ofShare(spreads, 0.5),
        ofShare(spreads, 0.9),
        ofShare(spreads, 1),
        still,
        spreads.len,
    });
}

/// THE IMAGINER TAUGHT, and kept in `folder` (`kept_file`) before anything more is asked of the device, which has
/// worked for hours by then: a fault in the check after it loses nothing.
fn teach(
    gpa: Allocator,
    io: Io,
    pipe: *Pipe,
    motions: *const GenoMotions,
    reader: *const imaginer.Reader,
    folder: []const u8,
    settings: Settings,
    threads: u32,
) !void {
    var arena_state: ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    const chunk_frames: u32 = settings.chunkFrames();
    var table: imaginer.Table = table: {
        const started_ms: f64 = wgpu.nowMs();
        var tracks: imaginer.Tracks = try .play(gpa, motions, .{
            .characters = settings.characters,
            .player = settings.player,
            .threads = threads,
            .io = io,
        }, settings.seconds);
        defer tracks.deinit();
        const played_ms: f64 = wgpu.nowMs();
        var answers: ArrayList(imaginer.Answers) = .empty;
        defer for (answers.items) |*set| {
            set.deinit();
        };
        if (try readAnswers(gpa, io, motions, folder, settings)) |of_bodies| {
            try answers.append(arena, of_bodies);
        }
        if (try answerItself(gpa, io, motions, folder, settings, threads)) |his_own| {
            try answers.append(arena, his_own);
        }
        const answered_ms: f64 = wgpu.nowMs();
        const made: imaginer.Table = try .init(gpa, reader, tracks, answers.items, chunk_frames);
        say(io, "{d:.2} hours of him played in {d:.0} s, their table in {d:.0}: {d} frames of {d} numbers, the last " ++
            "{d} of them {d} answers'", .{
            tracks.hours(),
            (played_ms - started_ms) / 1000,
            (wgpu.nowMs() - answered_ms) / 1000,
            made.examples.frame_count,
            made.examples.width,
            made.examples.frame_count - made.first_answer_row,
            made.body_count,
        });
        break :table made;
    };
    defer table.deinit();
    const liveliness: ?Liveliness.Ranks = liveliness: {
        if (settings.liveliness_told_share == 0) {
            break :liveliness null;
        }
        const ranks: Liveliness.Ranks = try table.tellHowLively(settings.liveliness_told_share, 1) orelse {
            say(io, "refused: liveliness_told_share: nobody dances", .{});
            return error.NobodyDances;
        };
        say(io, "told how lively he dances: hands and feet at {d:.2} m/s beside the hips in the stillest tenth of " ++
            "the dances' chunks, {d:.2} in half of them, {d:.2} in the wildest tenth", .{
            Liveliness.atRank(ranks, 0.1),
            Liveliness.atRank(ranks, 0.5),
            Liveliness.atRank(ranks, 0.9),
        });
        break :liveliness ranks;
    };
    const examples: character_flow.FlowExamples = table.examples;
    const by_hand: ?ByHand = if (settings.code_by_hand) |shape| by_hand: {
        const limbs: Limbs = try reader.limbsOf(table.skeleton);
        const code: MotionCode = try .init(arena, table.statistics, table.skeleton, limbs, shape);
        const body: Body =
            try .init(gpa, table.statistics, table.skeleton.parents, limbs, examples.normalised);
        say(io, "his toes stand {d:.1} and {d:.1} cm over the floor, the left and the right", .{
            100 * body.toes_stand_at[0],
            100 * body.toes_stand_at[1],
        });
        break :by_hand .{ .code = code, .body = body };
    } else null;
    const chunk_code: flow_kit.ChunkCodeSettings =
        if (by_hand) |own| settings.chunk_code.ofCode(own.code) else settings.chunk_code;
    var networks: Networks = try .init(arena, io, settings, chunk_code, examples.frame_count, examples.width);
    const autoencoder: *ChunkAutoencoder = &networks.autoencoder;
    const flow: *ChunkCodeFlow = &networks.flow;
    const pose_weights: []f32 = try arena.alloc(f32, examples.width);
    const layout: character_flow.PoseLayout = table.statistics.layout;
    try character_flow.writePoseWeights(layout, table.skeleton.names, pose_weights);
    evenBoneWeights(layout, settings.bone_weight_power, pose_weights);
    try autoencoder.upload(gpa, pipe, examples.normalised, table.statistics, pose_weights);
    var funnel: flow_kit.Funnel =
        try .init(gpa, settings.funnel, examples, layout, pose_weights);
    defer funnel.deinit(gpa);
    // What the funnel's pushes ease away by, and a frame given back too.
    autoencoder.push_rate = settings.funnel.frameRate(imaginer.frame_seconds);
    if (by_hand) |own| {
        try autoencoder.uploadByHand(gpa, pipe, own.code, table.statistics);
        say(io, "a code written by hand, {d} numbers of {d} frames, the last {d} its sizes; the flow {d} weights", .{
            own.code.width(),
            own.code.chunk_frames,
            own.code.sizes.len,
            flow.network.parameter_count,
        });
    } else {
        say(io, "the chunk autoencoder {d} weights, the flow {d}", .{
            autoencoder.weightCount(),
            flow.network.parameter_count,
        });
    }
    const lesson: Lesson = .{
        .gpa = gpa,
        .io = io,
        .pipe = pipe,
        .networks = &networks,
        .examples = examples,
        .funnel = &funnel,
        .goals_of_dances_left = if (settings.pushes_dances) null else table.goals,
        .answers_share = if (table.body_count > 0) settings.answers_share else 0,
        .answers_first_share = settings.answers_first_share,
        .first_answer_row = table.first_answer_row,
    };
    if (by_hand == null) {
        try lesson.teach(.autoencoder, settings.autoencoder_minutes);
    }

    // Every window's code, or where the codes are wide as many as are held at once; and what they are normalised by.
    const codes: flow_kit.LatentStatistics = codes: {
        const previous_rows: []const u32 = examples.previous_rows;
        var windows: flow_kit.ExampleWindows =
            try .init(gpa, previous_rows, examples.next_rows, chunk_frames);
        defer windows.deinit(gpa);
        const code_width: usize = chunk_code.code_width;
        const most_code_numbers: usize = 100_000_000;
        const eligible: []const u32 = windows.eligible;
        const first_rows: []u32 = try gpa.alloc(u32, @min(eligible.len, most_code_numbers / code_width));
        defer gpa.free(first_rows);
        for (first_rows, 0..) |*first_row, place| {
            first_row.* = previous_rows[eligible[place * eligible.len / first_rows.len]];
        }
        const written: []f32 = try gpa.alloc(f32, first_rows.len * code_width);
        defer gpa.free(written);
        try autoencoder.encodeWindows(gpa, pipe, first_rows, written);
        say(io, "{d} windows, a code each", .{first_rows.len});
        break :codes try flow_kit.LatentStatistics.ofLatents(gpa, written, code_width);
    };
    var codes_owned: flow_kit.LatentStatistics = codes;
    defer codes_owned.deinit(gpa);
    try tellSpreads(gpa, io, codes);
    try autoencoder.uploadCodeStatistics(gpa, pipe, codes.scales, codes.offsets);
    try flow.upload(gpa, pipe, table.goals, codes.spreads, codes.lowest, codes.highest);
    var flow_lesson: Lesson = lesson;
    const own: Settings.RebuiltStarts = settings.rebuilt_starts;
    if (own.share > 0) {
        const played_frames: u32 = _u32(settings.measure.played.played_frames);
        const starts: flow_kit.RebuiltStarts =
            try .init(arena, examples, chunk_frames, played_frames, own.count, own.share);
        const chunk_rows: []const u32 = starts.chunk_rows;
        const frames: []const f32 = examples.normalised;
        try autoencoder.rebuildSpareRows(gpa, pipe, frames, table.statistics, chunk_rows, played_frames);
        flow_lesson.rebuilt_starts = starts;
        say(io, "{d:.0}% of the flow's windows begin on one of {d} frames that the code gave back", .{
            100 * own.share,
            chunk_rows.len,
        });
    }
    const keeper: Keeper = .{
        .pipe = pipe,
        .networks = &networks,
        .statistics = table.statistics,
        .pose_weights = pose_weights,
        .codes = codes,
        .by_hand = by_hand,
        .chunk_frames = chunk_frames,
        .liveliness = liveliness,
    };
    const is_answered_anew: bool = settings.own_answers.renewed_every_minutes > 0;
    if (is_answered_anew) {
        flow_lesson.renewal = .{
            .gpa = gpa,
            .io = io,
            .motions = motions,
            .reader = reader,
            .folder = folder,
            .settings = settings,
            .threads = threads,
            .table = &table,
            .keeper = keeper,
        };
    }
    try flow_lesson.teach(.flow, settings.flow_minutes);

    const kept_bytes: []u8 = try keeper.encode(gpa);
    defer gpa.free(kept_bytes);
    const kept_path: []const u8 = try join(arena, &.{ folder, kept_file });
    try writeWhole(gpa, io, kept_path, kept_bytes);
    say(io, "kept: {s}, {d} MB", .{ kept_path, kept_bytes.len / 1_000_000 });
    try holdAgainstDevice(gpa, io, pipe, &networks, table, kept_bytes);
}

// ------------------------------------------------------------------------------------------------------------------
// MEASURED
// ------------------------------------------------------------------------------------------------------------------

/// WHAT HE DOES ALONE, without physics: every stick's minute played by the imaginer kept in `kept_bytes`, from where
/// motion matching stands at its first frame, both written as motions into the run's folder. On the processor: as a
/// policy's judge, its training and a page play him.
fn measure(
    gpa: Allocator,
    io: Io,
    stage: *const Stage,
    settings: Settings,
    kept_bytes: []const u8,
    folder: []const u8,
    threads: robot_course.Threads,
) !void {
    const started_ms: f64 = wgpu.nowMs();
    var arena_state: ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    var taught: Imaginer = try .init(gpa, kept_bytes, settings.measure.played);
    defer taught.deinit();
    const model: *const rbt.Model = &stage.imported.model;
    const gait_bodies: robot_course.GaitBodies = try .find(model, stage.imported.names);
    var trials: ArrayList(WatchedCourse.Trial) = .empty;
    for (std.enums.values(robot_course.Stick)) |stick| {
        const stick_ms: f64 = wgpu.nowMs();
        var minutes: robot_course.Minutes = try .init(gpa, &stage.motions, stick, .{
            .characters = settings.measure.characters,
            .threads = threads.count,
            .io = threads.io,
        });
        defer minutes.deinit();
        const matched_ms: f64 = wgpu.nowMs();
        var imagined: robot_course.Minutes = try .initImagined(gpa, &stage.motions, &minutes, &taught, threads);
        defer imagined.deinit();
        const imagined_ms: f64 = wgpu.nowMs();
        var trial_arena: ArenaAllocator = .init(gpa);
        defer trial_arena.deinit();
        const recording: robot_course.Recording =
            try .ofMinutes(trial_arena.allocator(), model, &imagined, &minutes, imaginer.frames_apart);
        try trials.append(arena, .{
            .stick = stick,
            .way = .alone,
            .is_shoved = false,
            .characters = try WatchedCourse.charactersOf(arena, &recording, model.body_count, minutes.clips.len),
        });
        var gait: Io.Writer.Allocating = .init(trial_arena.allocator());
        const reading: robot_course.Reading =
            try .ofMinutes(gpa, gait_bodies, &imagined, &minutes, imaginer.frames_apart);
        try reading.writeGait(&gait.writer);
        say(io, "{s} played by motion matching in {d:.1} s, by the imaginer in {d:.1}{s}", .{
            stick.text(),
            (matched_ms - stick_ms) / 1000,
            (imagined_ms - matched_ms) / 1000,
            gait.written(),
        });
    }
    const watched: WatchedCourse = .{
        .seconds_a_moment = imaginer.frame_seconds,
        .parents = model.body_parent,
        .trials = trials.items,
    };
    const json: []const u8 = try std.json.Stringify.valueAlloc(arena, watched, .{});
    const path: []const u8 = try join(arena, &.{ folder, motions_file });
    try writeWhole(arena, io, path, json);
    say(io, "measured in {d:.0} s: {s}, {d} MB", .{ (wgpu.nowMs() - started_ms) / 1000, path, json.len / 1_000_000 });
}

/// HOW MOTION MATCHING ITSELF GOES with each of the settings listed in `zon`, behind every stick: its steps, how much
/// of what is asked it does in the first second and after it, its toes, its dance, and how much of it no body could do.
/// Nothing else is played: a few seconds on the processor for each of them.
fn measureLeaders(
    gpa: Allocator,
    io: Io,
    stage: *const Stage,
    settings: Settings,
    zon: []const u8,
    threads: robot_course.Threads,
) !void {
    var arena_state: ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    var diagnostics: std.zon.parse.Diagnostics = undefined;
    const leaders: []const z.matched_character.Settings =
        std.zon.parse.fromSlice([]const z.matched_character.Settings, .{
            .gpa = gpa,
            .arena = arena,
            .source = try arena.dupeSentinel(u8, zon, 0),
            .diagnostics = &diagnostics,
        }) catch |err| switch (err) {
            error.ParseZon => {
                say(io, "refused: {f}", .{diagnostics.fmt("--leaders")});
                return;
            },
            error.OutOfMemory => return err,
        };
    const gait_bodies: robot_course.GaitBodies = try .find(&stage.imported.model, stage.imported.names);
    for (leaders, 0..) |leader, number| {
        for (std.enums.values(robot_course.Stick)) |stick| {
            var minutes: robot_course.Minutes = try .init(gpa, &stage.motions, stick, .{
                .characters = settings.measure.characters,
                .character = leader,
                .threads = threads.count,
                .io = threads.io,
            });
            defer minutes.deinit();
            const reading: robot_course.Reading =
                try .ofMinutes(gpa, gait_bodies, &minutes, &minutes, imaginer.frames_apart);
            const gait: robot_course.Gait = reading.gait;
            say(io, "leader {d} {t}: step {d:.2} m, lift {d:.1} cm; {d:.0} % of the way asked in the first second, " ++
                "{d:.0} % after; toes slide {d:.1} cm/s; still in {d:.0} % of the dance; no body could in " ++
                "{d:.1} %, nine of ten push under {d:.0} cm outside", .{
                number,
                stick,
                gait.step_lengths.median(),
                100 * gait.step_lifts.median(),
                100 * gait.at_first.share(),
                100 * gait.going.share(),
                100 * gait.slideSpeed(),
                100 * gait.stillShare(),
                100 * gait.impossibleShare(),
                100 * gait.pushes_outside.ofShare(0.9),
            });
        }
    }
}

/// WHAT A WINDOW OF MOTION WAS ASKED.
const Asked = enum {
    to_stand,
    to_travel,
    to_lie,
    to_dance,

    const Action = z.character_input.CharacterInput.Action;
    /// Asked to go slower than this, in m/s, he is asked to stand.
    const least_speed: f32 = 0.3;

    /// Read off a goal of the table's: after the kinematic flow's own numbers, the player's
    /// (`character_input.numbersInto`).
    fn ofGoal(goal: []const f32) Asked {
        const numbers: []const f32 = goal[character_flow.FlowGoal.width..][0..z.character_input.number_count];
        const actions: []const f32 = numbers[4..];
        if (actions[@backingInt(Action.dance)] == 1) {
            return .to_dance;
        }
        if (actions[@backingInt(Action.move)] != 1) {
            return .to_lie;
        }
        return if (hypot(numbers[0], numbers[1]) < least_speed) .to_stand else .to_travel;
    }
};

/// How fast his joints turn over the frames that are played of a chunk after `start`, all normalised, in rad/s: the
/// mean over joints of how far each rotation's six numbers go, two unit columns, from one frame to the one
/// `frames_between` after it. Read from frame to frame, a capture's tremble counts as motion; over four, hardly.
fn turningSpeed(
    taught: *const Imaginer,
    start: []const f32,
    chunk: []const f32,
    frames_between: usize,
) f32 {
    const statistics: character_flow.PoseStatistics = taught.kept.statistics;
    const width: usize = statistics.layout.width();
    const rotations: character_flow.PoseRange = statistics.layout.rangeOf(.rotations);
    const numbers_a_joint: usize = 6;
    const joint_count: usize = rotations.count / numbers_a_joint;
    const steps: usize = taught.settings.played_frames / frames_between;
    var before: []const f32 = start;
    var gone: f32 = 0;
    for (1..steps + 1) |step| {
        const now: []const f32 = chunk[(step * frames_between - 1) * width ..][0..width];
        for (0..joint_count) |joint| {
            var squares: f32 = 0;
            for (0..numbers_a_joint) |number| {
                const at: usize = rotations.first + joint * numbers_a_joint + number;
                const change: f32 = statistics.scales[at] * (now[at] - before[at]);
                squares += change * change;
            }
            const both_columns: f32 = 2;
            gone += @sqrt(squares / both_columns);
        }
        before = now;
    }
    return gone / (_f32(joint_count * steps * frames_between) * imaginer.frame_seconds);
}

/// Windows of a table drawn at random, each as the imaginer reads it: the frame before a chunk and the chunk's frames,
/// normalised by his own hours; that first frame again; what was asked; and noise. [row][number], all of them.
const DrawnWindows = struct {
    windows: []f32,
    starts: []f32,
    goals: []f32,
    noise: []f32,
    raw: []f32,

    fn init(
        arena: Allocator,
        row_count: usize,
        encoder: *const imaginer.Encoder,
        pose_width: usize,
    ) !DrawnWindows {
        return .{
            .windows = try arena.alloc(f32, row_count * encoder.window_width),
            .starts = try arena.alloc(f32, row_count * pose_width),
            .goals = try arena.alloc(f32, row_count * imaginer.goal_width),
            .noise = try arena.alloc(f32, row_count * encoder.code_width),
            .raw = try arena.alloc(f32, pose_width),
        };
    }

    /// Among those that begin with `pairs` (`ExampleWindows.eligible`).
    fn draw(
        drawn: DrawnWindows,
        table: *const imaginer.Table,
        his: character_flow.PoseStatistics,
        pairs: []const u32,
        random: Random,
    ) void {
        const examples: character_flow.FlowExamples = table.examples;
        const width: usize = examples.width;
        const goal_width: usize = imaginer.goal_width;
        const row_count: usize = drawn.starts.len / width;
        const window_width: usize = drawn.windows.len / row_count;
        for (0..row_count) |row| {
            const pair: u32 = pairs[random.uintLessThan(usize, pairs.len)];
            const first: usize = examples.previous_rows[pair];
            const window: []f32 = drawn.windows[row * window_width ..][0..window_width];
            for (0..window_width / width) |frame| {
                // This table's own numbers, as the imaginer's: each was normalised by hours of its own.
                table.statistics.denormalise(examples.rowOf(first + frame), drawn.raw);
                his.normalise(drawn.raw, window[frame * width ..][0..width]);
            }
            @memcpy(drawn.starts[row * width ..][0..width], window[0..width]);
            const goal: []const f32 = table.goals[(first + 1) * goal_width ..][0..goal_width];
            @memcpy(drawn.goals[row * goal_width ..][0..goal_width], goal);
        }
        for (drawn.noise) |*number| {
            number.* = random.floatNorm(f32);
        }
    }
};

/// HOW WELL HE KNOWS A MOTION: how much of what motion matching does next he leaves unexplained at the flow times of
/// his looks (`Imaginer.unexplained`) - for the players of his lesson, and for others he never met, asked the same
/// kind of things. Where he knows the first much better than the others he has learned them by heart: then more motion
/// would help him, and more time would not.
fn measureWhatHeKnows(
    gpa: Allocator,
    io: Io,
    stage: *const Stage,
    settings: Settings,
    kept_bytes: []const u8,
    threads: robot_course.Threads,
) !void {
    var arena_state: ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    var taught: Imaginer = try .init(gpa, kept_bytes, settings.measure.played);
    defer taught.deinit();
    var encoder: imaginer.Encoder = try .init(gpa, kept_bytes);
    defer encoder.deinit();
    var reader: imaginer.Reader = try .init(gpa, &stage.motions);
    defer reader.deinit();
    const his: character_flow.PoseStatistics = taught.kept.statistics;
    reader.has_limbs = his.layout.has_limbs;
    const times = [_]f32{ 0, 0.25, 0.5, 0.75 };
    const rows_together: usize = 64;
    const batches: usize = 16;
    const drawn: DrawnWindows = try .init(arena, rows_together, &encoder, his.layout.width());
    const codes: []f32 = try arena.alloc(f32, drawn.noise.len);
    const encoder_room: []f32 = try arena.alloc(f32, encoder.roomNumbers(rows_together));
    var room: Imaginer.Room = try .init(gpa, &taught, rows_together);
    defer room.deinit();
    const Players = struct { name: []const u8, seeds_on: u32 };
    const both = [_]Players{
        .{ .name = "players of his lesson", .seeds_on = 0 },
        .{ .name = "players he never met", .seeds_on = 1000 },
    };
    for (both) |players| {
        var player: robot_stream.PlayerSettings = settings.player;
        player.seed +%= players.seeds_on;
        var table: imaginer.Table = table: {
            var tracks: imaginer.Tracks = try .play(gpa, &stage.motions, .{
                .characters = settings.characters,
                .player = player,
                .threads = threads.count,
                .io = threads.io,
            }, settings.seconds);
            defer tracks.deinit();
            break :table try imaginer.Table.init(gpa, &reader, tracks, &.{}, encoder.chunk_frames);
        };
        defer table.deinit();
        if (taught.kept.liveliness != null) {
            _ = try table.tellHowLively(1, 1);
        }
        const examples: character_flow.FlowExamples = table.examples;
        var windows: flow_kit.ExampleWindows =
            try .init(gpa, examples.previous_rows, examples.next_rows, _u32(encoder.chunk_frames));
        defer windows.deinit(gpa);
        for ([_]bool{ true, false }) |of_dances| {
            var pairs: ArrayList(u32) = .empty;
            defer pairs.deinit(gpa);
            for (windows.eligible) |pair| {
                const row: usize = examples.previous_rows[pair];
                const goal: []const f32 = table.goals[(row + 1) * imaginer.goal_width ..][0..imaginer.goal_width];
                const is_asked_to_dance: bool = Asked.ofGoal(goal) == .to_dance;
                if (is_asked_to_dance == of_dances) {
                    try pairs.append(gpa, pair);
                }
            }
            if (pairs.items.len == 0) {
                continue;
            }
            // The same draws for both, so that what differs is the motion.
            var generator: Random.DefaultPrng = .init(2);
            const random: Random = generator.random();
            var left: [times.len]f32 = @splat(0);
            for (0..batches) |_| {
                drawn.draw(&table, his, pairs.items, random);
                encoder.encode(drawn.windows, encoder_room, codes);
                for (&left, times) |*of_time, time| {
                    const of_batch: f32 =
                        taught.unexplained(&room, drawn.starts, drawn.goals, codes, drawn.noise, time);
                    of_time.* += of_batch / _f32(batches);
                }
            }
            say(io, "{s}, {s}: he leaves {d:.1}, {d:.1}, {d:.1} and {d:.1} % of what they do next unexplained, at " ++
                "the flow times 0, 0.25, 0.5 and 0.75", .{
                players.name,
                if (of_dances) "who dance" else "who do not",
                100 * left[0],
                100 * left[1],
                100 * left[2],
                100 * left[3],
            });
        }
    }
}

/// How fast he goes over the frames that are played of `chunk`, normalised, in m/s: the mean length of the velocities
/// of `kind`, three numbers each - his own over the floor, or his two toes' in the world.
fn goingSpeed(
    taught: *const Imaginer,
    chunk: []const f32,
    kind: character_flow.PoseKind,
) f32 {
    const statistics: character_flow.PoseStatistics = taught.kept.statistics;
    const width: usize = statistics.layout.width();
    const velocities: character_flow.PoseRange = statistics.layout.rangeOf(kind);
    const velocity_count: usize = velocities.count / 3;
    const played_frames: usize = taught.settings.played_frames;
    var gone: f32 = 0;
    for (0..played_frames) |frame| {
        for (0..velocity_count) |velocity| {
            var squares: f32 = 0;
            for (0..3) |axis| {
                const at: usize = velocities.first + 3 * velocity + axis;
                const number: f32 = statistics.scales[at] * chunk[frame * width + at] + statistics.offsets[at];
                squares += number * number;
            }
            gone += @sqrt(squares);
        }
    }
    return gone / _f32(@max(played_frames * velocity_count, 1));
}

/// WHAT IS LEFT OF A MOTION, chunk by chunk, each from motion matching's own frame: how fast his joints turn in what
/// motion matching did there, in the same chunk read back from its code, and in the one the flow draws; and how fast he
/// and his toes go. A motion that dies in the second is lost by the code; one that dies in the third alone is lost by
/// the flow, which then draws the mean of what he might do. Neither says how he does chunk after chunk: `motions.json`
/// does.
fn measureWhatIsLeft(
    gpa: Allocator,
    io: Io,
    stage: *const Stage,
    settings: Settings,
    kept_bytes: []const u8,
    threads: robot_course.Threads,
) !void {
    var arena_state: ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    var taught: Imaginer = try .init(gpa, kept_bytes, settings.measure.played);
    defer taught.deinit();
    var encoder: imaginer.Encoder = try .init(gpa, kept_bytes);
    defer encoder.deinit();
    var reader: imaginer.Reader = try .init(gpa, &stage.motions);
    defer reader.deinit();
    reader.has_limbs = taught.kept.statistics.layout.has_limbs;
    const chunk_frames: usize = encoder.chunk_frames;
    var table: imaginer.Table = table: {
        // Players he did not learn from, asking the same.
        var player: robot_stream.PlayerSettings = settings.player;
        player.seed +%= 1000;
        var tracks: imaginer.Tracks = try .play(gpa, &stage.motions, .{
            .characters = 128,
            .player = player,
            .threads = threads.count,
            .io = threads.io,
        }, settings.seconds);
        defer tracks.deinit();
        break :table try imaginer.Table.init(gpa, &reader, tracks, &.{}, chunk_frames);
    };
    defer table.deinit();
    // As at play: who can be told how lively he dances is told, here what motion matching's chunk is.
    if (taught.kept.liveliness != null) {
        _ = try table.tellHowLively(1, 1);
    }
    const examples: character_flow.FlowExamples = table.examples;
    const width: usize = examples.width;
    var windows: flow_kit.ExampleWindows =
        try .init(gpa, examples.previous_rows, examples.next_rows, _u32(chunk_frames));
    defer windows.deinit(gpa);

    const rows_together: usize = 64;
    const batches: usize = 16;
    const goal_width: usize = imaginer.goal_width;
    const window_width: usize = encoder.window_width;
    const drawn: DrawnWindows = try .init(arena, rows_together, &encoder, width);
    const starts: []const f32 = drawn.starts;
    const codes: []f32 = try arena.alloc(f32, drawn.noise.len);
    const encoder_room: []f32 = try arena.alloc(f32, encoder.roomNumbers(rows_together));
    var room: Imaginer.Room = try .init(gpa, &taught, rows_together);
    defer room.deinit();
    var generator: Random.DefaultPrng = .init(1);
    const random: Random = generator.random();
    for (std.enums.values(Asked)) |asked| {
        var pairs: ArrayList(u32) = .empty;
        for (windows.eligible) |pair| {
            const row: usize = examples.previous_rows[pair];
            const goal: []const f32 = table.goals[(row + 1) * goal_width ..][0..goal_width];
            if (Asked.ofGoal(goal) == asked) {
                try pairs.append(arena, pair);
            }
        }
        if (pairs.items.len == 0) {
            continue;
        }
        // [motion matching's, read back, drawn], each window's; and over four frames.
        var speeds: [3]ArrayList(f32) = @splat(.empty);
        var slow_speeds: [3]ArrayList(f32) = @splat(.empty);
        var ways: [3]ArrayList(f32) = @splat(.empty);
        var toes: [3]ArrayList(f32) = @splat(.empty);
        for (0..batches) |_| {
            drawn.draw(&table, taught.kept.statistics, pairs.items, random);
            encoder.encode(drawn.windows, encoder_room, codes);
            for (&speeds, &slow_speeds, &ways, &toes, 0..) |*of_all, *slow_of_all, *way_of_all, *toes_of_all, whose| {
                const chunk_width: usize = if (whose == 0) window_width else taught.chunkNumbers();
                const chunks: []const f32 = switch (whose) {
                    0 => drawn.windows,
                    1 => taught.decodeChunks(&room, starts, codes),
                    else => taught.drawChunks(&room, starts, drawn.goals, drawn.noise),
                };
                // A window holds the frame before it too.
                const first_number: usize = if (whose == 0) width else 0;
                for (0..rows_together) |row| {
                    const start: []const f32 = starts[row * width ..][0..width];
                    const chunk: []const f32 = chunks[row * chunk_width ..][first_number..chunk_width];
                    try of_all.append(arena, turningSpeed(&taught, start, chunk, 1));
                    try slow_of_all.append(arena, turningSpeed(&taught, start, chunk, 4));
                    try way_of_all.append(arena, goingSpeed(&taught, chunk, .root_velocity));
                    try toes_of_all.append(arena, goingSpeed(&taught, chunk, .toe_velocities));
                }
            }
        }
        say(io, "asked {t}, {d:.0} % of the windows, his joints turn, in rad/s:", .{
            asked,
            100 * _f32(pairs.items.len) / _f32(windows.eligible.len),
        });
        const whose_names = [3][]const u8{ "motion matching's", "read back from their codes", "as the flow draws" };
        for (whose_names, &speeds, &slow_speeds, &ways, &toes) |name, of_all, slow_of_all, way_of_all, toes_of_all| {
            say(io, "    {s}: {d:.2} (a tenth under {d:.2}, a tenth over {d:.2}); over four frames {d:.2}; " ++
                "he goes {d:.2} m/s (a tenth over {d:.2}), his toes {d:.2} ({d:.2})", .{
                name,
                mean(of_all.items),
                ofShare(of_all.items, 0.1),
                ofShare(of_all.items, 0.9),
                mean(slow_of_all.items),
                mean(way_of_all.items),
                ofShare(way_of_all.items, 0.9),
                mean(toes_of_all.items),
                ofShare(toes_of_all.items, 0.9),
            });
        }
    }
}

// ------------------------------------------------------------------------------------------------------------------
// THE PROGRAM
// ------------------------------------------------------------------------------------------------------------------

pub fn main(init: std.process.Init) !u8 {
    const gpa: Allocator = init.gpa;
    const io: Io = init.io;
    const arena: Allocator = init.arena.allocator();
    const arguments: Args = cli.args(&init, Args, args_cli);
    const folder: []const u8 = arguments.@"--run";
    if (folder.len == 0) {
        say(io, "refused: --run names the run's folder", .{});
        return 1;
    }
    const settings: Settings = try readSettings(gpa, arena, io, folder) orelse return 1;
    if (std.debug.runtime_safety) {
        say(io, "BUILT WITH THE SAFETY CHECKS - a night's trainers are built with -Dtrainer-fast=true", .{});
    }

    var stage: Stage = undefined;
    try stage.init(gpa, arena, io, folder, settings);
    defer stage.deinit(gpa);

    const kept_path: []const u8 = try join(arena, &.{ folder, kept_file });
    const thread_count: u32 = arguments.@"--threads";
    const threads: robot_course.Threads = .{ .count = thread_count, .io = io };
    const is_for_the_leaders: bool = arguments.@"--leaders".len > 0;
    if (is_for_the_leaders) {
        try measureLeaders(gpa, io, &stage, settings, arguments.@"--leaders", threads);
        return 0;
    }
    if (!arguments.@"--measure") {
        try vulkan_host.startHeadlessWithScreen(64, 64);
        defer _ = vulkan_host.shutdown();
        const device: wgpu.DeviceHandle = wgpu.initDevice();
        var pipe: Pipe = try .initGpu(gpa, device, wgpu.getQueue(device), &kernelEntries());
        defer pipe.deinit();
        try useTensorCores(gpa, io, &pipe);
        var reader: imaginer.Reader = try .init(gpa, &stage.motions);
        defer reader.deinit();
        reader.has_limbs = settings.code_by_hand != null;
        const motions: *const GenoMotions = &stage.motions;
        try teach(gpa, io, &pipe, motions, &reader, folder, settings, thread_count);
    }
    const kept_bytes: []const u8 = try readWhole(arena, io, kept_path, most_kept_bytes) orelse {
        say(io, "refused: no {s}", .{kept_path});
        return 1;
    };
    try measureWhatHeKnows(gpa, io, &stage, settings, kept_bytes, threads);
    try measureWhatIsLeft(gpa, io, &stage, settings, kept_bytes, threads);
    try measure(gpa, io, &stage, settings, kept_bytes, folder, threads);
    return 0;
}
