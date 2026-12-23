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
//!     2  THE CHUNK AUTOENCODER (`character_flow_kit.ChunkAutoencoder`): half a second of motion as one code, and back
//!     3  THE FLOW over those codes (`ChunkCodeFlow`), told what the player asks
//!     4  kept: `imaginer.znet` (`robot_imaginer.Kept`)
//!     5  MEASURED ALONE, without physics, on the minutes a policy is judged by (`robot_course.Stick`): characters who
//!        play what it draws, chunk after chunk, beside motion matching asked the same - as motions
//!        (`robot_course.WatchedCourse`), `motions.json`
//!
//! `--measure` does the last alone, on the file kept.

const std = @import("std");
const cli = @import("cli");
const z = @import("zimr");
const zm = @import("zm");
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
const robot_stream = z.robot_stream;
const rbt = z.robot;
const wgpu = z.wgpu;
const vulkan_host = wgpu.vulkan_host;

const Allocator = std.mem.Allocator;
const ArenaAllocator = std.heap.ArenaAllocator;
const ArrayList = std.ArrayList;
const Io = std.Io;
const Random = std.Random;
const eql = std.mem.eql;
const join = std.fs.path.join;
const resolveAlloc = std.fs.path.resolveAlloc;
const readWhole = z.native_os.readWhole;
const writeWhole = z.native_os.writeWhole;

const CharacterInput = z.character_input.CharacterInput;
const ChunkAutoencoder = flow_kit.ChunkAutoencoder(zn_mlp);
const ChunkCodeFlow = flow_kit.ChunkCodeFlow(zn_mlp);
const Crowd = imaginer.Crowd;
/// The flow's shape as its file keeps it.
const FlowCounts = [flow_kit.CodeFlowShape.count]u32;
const GenoMotions = robot_stream.GenoMotions;
const Imaginer = imaginer.Imaginer;
const Kept = imaginer.Kept;
const Pipe = z.Compute(zn_mlp);
const TimescaledWindow = flow_kit.TimescaledWindow;
const WatchedCourse = robot_course.WatchedCourse;

const _f64 = zm._f64;

/// WHAT IS TAUGHT, AND FOR HOW LONG (`imaginer.zon`).
const Settings = struct {
    /// Where the takes are (`robot_stream.readTakeFolder`), told from the run's folder.
    takes: []const u8 = "../../lafan_stream",
    /// The motion matching characters it learns from, and how long each plays, in seconds.
    characters: u32 = 256,
    seconds: f32 = 45,
    player: robot_stream.PlayerSettings = .{ .dance_share = 0.06 },
    /// A chunk is 16 frames, 0.53 s: about a step.
    chunk_code: flow_kit.ChunkCodeSettings = .{ .chunk_frames = 16 },
    flow: flow_kit.KinematicFlowSettings = .{ .goal_input_numbers = 9, .goal_drop_share = 0.15 },
    /// A quarter of the windows begin off the motion and come back to it, so that it can go on from a body.
    funnel: flow_kit.FunnelSettings = .{ .share = 0.25, .most_steps = 15 },
    autoencoder_minutes: f32 = 15,
    flow_minutes: f32 = 35,
    measure: Measure = .{},

    const Measure = struct {
        characters: u32 = 32,
        /// How many frames of a chunk are played before the next is drawn: 0.3 s.
        played_frames: u32 = 9,
        seed: u64 = 1,
    };
};

const settings_file: []const u8 = "imaginer.zon";
const kept_file: []const u8 = "imaginer.znet";
const motions_file: []const u8 = "motions.json";
const most_settings_bytes: usize = 1 << 20;
const most_kept_bytes: usize = 1 << 30;

const Args = struct {
    @"--run": []const u8 = "",
    @"--measure": bool = false,
    @"--threads": u32 = 14,
};

const args_cli: cli.Config(Args) = .{
    .prog = "imaginer_trainer",
    .description = "Teaches a flow the motion a player's stick asks for, from the motion matching character, in a " ++
        "run folder, then measures its steps.",
    .args = .{
        .@"--run" = .{ .description = "the run's folder: imaginer.zon is read there, or written with defaults" },
        .@"--measure" = .{ .description = "teach nothing: measure the imaginer.znet kept there" },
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
        frame_count: usize,
        pose_width: usize,
    ) !Networks {
        var layout: z.kit_mlp.KitLayout = .{};
        const chunk_code: flow_kit.ChunkCodeSettings = settings.chunk_code;
        const autoencoder: ChunkAutoencoder =
            try .init(arena, &layout, @intCast(frame_count), @intCast(pose_width), chunk_code);
        const rollouts: flow_kit.RolloutShape = .{
            .rollouts = settings.measure.characters,
            .frames = 1 + chunk_code.chunk_frames,
        };
        const flow: ChunkCodeFlow = .init(&layout, autoencoder, settings.flow, rollouts);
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

/// ONE NETWORK TAUGHT AFTER THE OTHER, each for the minutes it is given: batches of windows drawn from the table, some
/// pushed off the motion (`Funnel`), the rate falling to nothing at the end.
const Lesson = struct {
    gpa: Allocator,
    io: Io,
    pipe: *Pipe,
    networks: *Networks,
    examples: character_flow.FlowExamples,
    funnel: *const flow_kit.Funnel,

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
        const batch: []TimescaledWindow = try gpa.alloc(TimescaledWindow, batch_rows);
        defer gpa.free(batch);
        var generator: Random.DefaultPrng = .init(seed);
        const random: Random = generator.random();
        const budget_ms: f64 = 60_000 * _f64(minutes);
        const started_ms: f64 = wgpu.nowMs();
        var next_line_ms: f64 = started_ms;
        var update: u32 = 0;
        while (update < planned.*) {
            windows.drawTimescaled(random, 0, batch);
            if (lesson.funnel.settings.isOn()) {
                lesson.funnel.pushWindows(random, batch);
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
            const update_ms: f64 = (now_ms - started_ms) / _f64(update);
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
        }
    }
};

/// THE IMAGINER TAUGHT: its file's bytes, the caller's, from `gpa`.
fn teach(
    gpa: Allocator,
    io: Io,
    pipe: *Pipe,
    motions: *const GenoMotions,
    reader: *const imaginer.Reader,
    settings: Settings,
    threads: u32,
) ![]u8 {
    var arena_state: ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    const chunk_frames: u32 = settings.chunk_code.chunk_frames;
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
        const made: imaginer.Table = try .init(gpa, reader, tracks, chunk_frames);
        say(io, "{d:.2} hours of him played in {d:.0} s, their table in {d:.0}: {d} frames of {d} numbers", .{
            tracks.hours(),
            (played_ms - started_ms) / 1000,
            (wgpu.nowMs() - played_ms) / 1000,
            made.examples.frame_count,
            made.examples.width,
        });
        break :table made;
    };
    defer table.deinit();
    const examples: character_flow.FlowExamples = table.examples;
    var networks: Networks = try .init(arena, io, settings, examples.frame_count, examples.width);
    const autoencoder: *ChunkAutoencoder = &networks.autoencoder;
    const flow: *ChunkCodeFlow = &networks.flow;
    const pose_weights: []f32 = try arena.alloc(f32, examples.width);
    const layout: character_flow.PoseLayout = table.statistics.layout;
    try character_flow.writePoseWeights(layout, table.skeleton.names, pose_weights);
    try autoencoder.upload(gpa, pipe, examples.normalised, table.statistics, pose_weights);
    var funnel: flow_kit.Funnel =
        try .init(gpa, settings.funnel, examples, layout, pose_weights);
    defer funnel.deinit(gpa);
    if (settings.funnel.isOn()) {
        autoencoder.push_rate = settings.funnel.frameRate(imaginer.frame_seconds);
    }
    say(io, "the chunk autoencoder {d} weights, the flow {d}", .{
        autoencoder.weightCount(),
        flow.network.parameter_count,
    });
    const lesson: Lesson = .{
        .gpa = gpa,
        .io = io,
        .pipe = pipe,
        .networks = &networks,
        .examples = examples,
        .funnel = &funnel,
    };
    try lesson.teach(.autoencoder, settings.autoencoder_minutes);

    // Every window's code, and what the codes are normalised by.
    const codes: flow_kit.LatentStatistics = codes: {
        const previous_rows: []const u32 = examples.previous_rows;
        var windows: flow_kit.ExampleWindows =
            try .init(gpa, previous_rows, examples.next_rows, chunk_frames);
        defer windows.deinit(gpa);
        const first_rows: []u32 = try gpa.alloc(u32, windows.eligible.len);
        defer gpa.free(first_rows);
        for (first_rows, windows.eligible) |*first_row, pair| {
            first_row.* = previous_rows[pair];
        }
        const code_width: usize = settings.chunk_code.code_width;
        const written: []f32 = try gpa.alloc(f32, first_rows.len * code_width);
        defer gpa.free(written);
        try autoencoder.encodeWindows(gpa, pipe, first_rows, written);
        say(io, "{d} windows, a code each", .{first_rows.len});
        break :codes try flow_kit.LatentStatistics.ofLatents(gpa, written, code_width);
    };
    var codes_owned: flow_kit.LatentStatistics = codes;
    defer codes_owned.deinit(gpa);
    try autoencoder.uploadCodeStatistics(gpa, pipe, codes.scales, codes.offsets);
    try flow.upload(gpa, pipe, table.goals, codes.spreads, codes.lowest, codes.highest);
    try lesson.teach(.flow, settings.flow_minutes);

    // Kept: both networks' weights, each at its place of one array that reaches past both.
    const autoencoder_start: u32 = autoencoder.encoder.paramsStart();
    const autoencoder_end: u32 = autoencoder.decoder.paramsEnd();
    const flow_start: u32 = flow.network.params_start;
    const flow_end: u32 = flow_start + flow.network.parameter_count;
    const weights: []f32 = try gpa.alloc(f32, @max(autoencoder_end, flow_end));
    defer gpa.free(weights);
    try autoencoder.readWeights(gpa, pipe, weights);
    try flow.readWeights(gpa, pipe, weights);
    const flow_shape: FlowCounts = flow.weightShape().counts();
    const kept: Kept = .{
        .statistics = table.statistics,
        .pose_weights = pose_weights,
        .codes = .{
            .offsets = codes.offsets,
            .scales = codes.scales,
            .spreads = codes.spreads,
            .lowest = codes.lowest,
            .highest = codes.highest,
        },
        .autoencoder = .{
            .shape = &autoencoder.weightShape(),
            .numbers = weights[autoencoder_start..autoencoder_end],
        },
        .flow = .{ .shape = &flow_shape, .numbers = weights[flow_start..flow_end] },
    };
    return kept.encode(gpa);
}

// ------------------------------------------------------------------------------------------------------------------
// MEASURED
// ------------------------------------------------------------------------------------------------------------------

/// THE DEVICE AS A CROWD's IMAGINER: the networks there, and the rollouts they write, [frame][row][number], the starts
/// first.
const DeviceImaginer = struct {
    pipe: *Pipe,
    networks: *const Networks,
    drawn: []f32,

    /// The chunks of all of a crowd's rows, drawn. The device draws as many rows as its rollouts are, those past the
    /// crowd's for nobody.
    fn draw(device: DeviceImaginer, gpa: Allocator, crowd: *Crowd) !void {
        const goals: flow_kit.RolloutGoals = .{
            .starts = crowd.goals,
            .input_numbers = z.character_input.number_count,
        };
        const networks: *const Networks = device.networks;
        const autoencoder: *const ChunkAutoencoder = &networks.autoencoder;
        const drawn: []f32 = device.drawn;
        try networks.flow.sampleRollouts(gpa, device.pipe, autoencoder, crowd.starts, goals, crowd.noise, drawn);
        const pose_width: usize = autoencoder.pose_width;
        const row_count: usize = crowd.settings.characters;
        for (crowd.rows.items, 0..) |character, row| {
            const chunk: []f32 = crowd.chunkOf(character);
            for (0..crowd.settings.played_frames) |frame| {
                const from: []const f32 = drawn[((1 + frame) * row_count + row) * pose_width ..][0..pose_width];
                @memcpy(chunk[frame * pose_width ..][0..pose_width], from);
            }
        }
    }
};

/// THE MINUTES PLAYED BY THE IMAGINER, every character's at once, into `recording` beside motion matching's.
fn play(
    gpa: Allocator,
    device: DeviceImaginer,
    stage: *Stage,
    minutes: *const robot_course.Minutes,
    crowd: *Crowd,
    recording: robot_course.Recording,
) !void {
    const model: *const rbt.Model = &stage.imported.model;
    const present: usize = robot_stream.SlotShape.present;
    var own: rbt.Data = try .init(gpa, model);
    defer own.deinit();
    var matched: rbt.Data = try .init(gpa, model);
    defer matched.deinit();
    const velocities: []f32 = try gpa.alloc(f32, model.dof_count);
    defer gpa.free(velocities);
    const inputs: []CharacterInput = try gpa.alloc(CharacterInput, minutes.clips.len);
    defer gpa.free(inputs);
    for (minutes.clips, 0..) |clip, character| {
        const before: []const f32 = clip.targets[(present - 1) * clip.nq ..][0..clip.nq];
        const now: []const f32 = clip.targets[present * clip.nq ..][0..clip.nq];
        rbt.differentiatePos(model, velocities, before, now, robot_stream.frame_seconds);
        try crowd.putOnBody(character, now, velocities);
    }
    const chunk_decisions: usize = (robot_stream.PlayerSettings{}).chunk_frames / imaginer.frames_apart;
    const moment_count: usize = (minutes.clips[0].frame_count - 1 - present) / imaginer.frames_apart;
    for (0..moment_count) |moment| {
        const frame: usize = present + moment * imaginer.frames_apart;
        // A player changes his mind where a chunk of the policy's begins.
        const may_be_asked_anew: bool = moment % chunk_decisions == 0;
        if (may_be_asked_anew) {
            for (inputs, minutes.inputs) |*input, asked| {
                input.* = asked[frame + 1];
            }
            crowd.gather(inputs);
            if (crowd.rows.items.len > 0) {
                try device.draw(gpa, crowd);
            }
        }
        const played_frame: usize = frame + imaginer.frames_apart;
        for (minutes.clips, recording.characters, inputs, 0..) |clip, *recorded, input, character| {
            crowd.step(character, own.joint_positions);
            @memcpy(matched.joint_positions, clip.targets[played_frame * clip.nq ..][0..clip.nq]);
            rbt.kinematics(model, &own);
            rbt.kinematics(model, &matched);
            recorded.see(own.body_positions, matched.body_positions, input);
        }
    }
}

/// THE PROCESSOR's CHUNKS HELD AGAINST THE DEVICE's: a crowd's next ones, asked what `minutes` ask first, drawn by both
/// from the same noise. The largest difference between two numbers of the frames.
fn processorsDifference(
    gpa: Allocator,
    device: DeviceImaginer,
    on_processor: *const Imaginer,
    crowd: *Crowd,
    minutes: *const robot_course.Minutes,
) !f32 {
    const present: usize = robot_stream.SlotShape.present;
    const inputs: []CharacterInput = try gpa.alloc(CharacterInput, minutes.clips.len);
    defer gpa.free(inputs);
    for (inputs, minutes.inputs) |*input, asked| {
        input.* = asked[present + 1];
    }
    crowd.gather(inputs);
    try device.draw(gpa, crowd);
    const devices: []f32 = try gpa.dupe(f32, crowd.chunks);
    defer gpa.free(devices);
    const row_count: usize = crowd.rows.items.len;
    var room: Imaginer.Room = try .init(gpa, on_processor, row_count);
    defer room.deinit();
    on_processor.draw(&room, crowd, 0, row_count);
    var most_apart: f32 = 0;
    for (devices, crowd.chunks) |devices_number, processors_number| {
        most_apart = @max(most_apart, @abs(devices_number - processors_number));
    }
    return most_apart;
}

/// WHAT HE DOES ALONE, without physics: every stick's minute played by the imaginer from where motion matching stands
/// at its first frame, both written as motions into the run's folder.
fn measure(
    gpa: Allocator,
    io: Io,
    pipe: *Pipe,
    stage: *Stage,
    reader: *const imaginer.Reader,
    settings: Settings,
    kept_bytes: []const u8,
    folder: []const u8,
    threads: u32,
) !void {
    const started_ms: f64 = wgpu.nowMs();
    var arena_state: ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    const kept: Kept = try .decode(arena, kept_bytes);
    const networks: Networks = try .init(arena, io, settings, 1, kept.statistics.layout.width());
    const flow_shape: FlowCounts = networks.flow.weightShape().counts();
    const is_of_these_settings: bool = eql(u32, kept.autoencoder.shape, &networks.autoencoder.weightShape()) and
        eql(u32, kept.flow.shape, &flow_shape);
    if (!is_of_these_settings) {
        say(io, "refused: what is kept was taught with other settings", .{});
        return error.OtherSettings;
    }
    networks.autoencoder.uploadWeights(pipe, kept.autoencoder.numbers);
    try networks.autoencoder.uploadPoseStatistics(gpa, pipe, kept.statistics, kept.pose_weights);
    try networks.autoencoder.uploadCodeStatistics(gpa, pipe, kept.codes.scales, kept.codes.offsets);
    networks.flow.uploadWeights(pipe, kept.flow.numbers);
    networks.flow.uploadSampling(pipe, kept.codes.spreads, kept.codes.lowest, kept.codes.highest);
    const device: DeviceImaginer = .{
        .pipe = pipe,
        .networks = &networks,
        .drawn = try arena.alloc(f32, networks.flow.rolloutFramesFloats()),
    };
    var on_processor: Imaginer = try .init(gpa, kept_bytes, .{ .played_frames = settings.measure.played_frames });
    defer on_processor.deinit();

    const model: *const rbt.Model = &stage.imported.model;
    const decide_every: usize = imaginer.frames_apart;
    var trials: ArrayList(WatchedCourse.Trial) = .empty;
    for (std.enums.values(robot_course.Stick)) |stick| {
        var minutes: robot_course.Minutes = try .init(gpa, &stage.motions, stick, .{
            .characters = settings.measure.characters,
            .threads = threads,
            .io = io,
        });
        defer minutes.deinit();
        var trial_arena: ArenaAllocator = .init(gpa);
        defer trial_arena.deinit();
        const recording: robot_course.Recording =
            try .init(trial_arena.allocator(), &minutes, model.body_count, decide_every);
        var crowd: Crowd = try on_processor.makeCrowd(reader, settings.measure.characters, settings.measure.seed);
        defer crowd.deinit();
        try play(gpa, device, stage, &minutes, &crowd, recording);
        if (stick == .course) {
            // Where the minute has left them.
            const most_apart: f32 = try processorsDifference(gpa, device, &on_processor, &crowd, &minutes);
            say(io, "the processor's chunks are the device's to {e:.1}", .{most_apart});
        }
        try trials.append(arena, .{
            .stick = stick,
            .way = .alone,
            .is_shoved = false,
            .characters = try WatchedCourse.charactersOf(arena, &recording, model.body_count, minutes.clips.len),
        });
        say(io, "{s} played", .{stick.text()});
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

    var stage: Stage = undefined;
    try stage.init(gpa, arena, io, folder, settings);
    defer stage.deinit(gpa);

    try vulkan_host.startHeadlessWithScreen(64, 64);
    defer _ = vulkan_host.shutdown();
    const device: wgpu.DeviceHandle = wgpu.initDevice();
    var pipe: Pipe = try .initGpu(gpa, device, wgpu.getQueue(device), &kernelEntries());
    defer pipe.deinit();
    try useTensorCores(gpa, io, &pipe);

    var reader: imaginer.Reader = try .init(gpa, &stage.motions);
    defer reader.deinit();
    const kept_path: []const u8 = try join(arena, &.{ folder, kept_file });
    const threads: u32 = arguments.@"--threads";
    if (!arguments.@"--measure") {
        const kept_bytes: []const u8 = try teach(gpa, io, &pipe, &stage.motions, &reader, settings, threads);
        defer gpa.free(kept_bytes);
        try writeWhole(gpa, io, kept_path, kept_bytes);
        say(io, "kept: {s}, {d} MB", .{ kept_path, kept_bytes.len / 1_000_000 });
    }
    const kept_bytes: []const u8 = try readWhole(arena, io, kept_path, most_kept_bytes) orelse {
        say(io, "refused: no {s}", .{kept_path});
        return 1;
    };
    try measure(gpa, io, &pipe, &stage, &reader, settings, kept_bytes, folder, threads);
    return 0;
}
