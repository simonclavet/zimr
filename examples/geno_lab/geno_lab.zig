//! examples/geno_lab - the training lab: a run's policy, shown on Geno.
//!
//! A training run is a folder (`tools/geno_trainer.zig`): its parameters in `run.zon`, its newest weights and its
//! newest policy, beside them their checkpoints, its log and its status. The lab lists the run folders in `runs`,
//! beside its own executable - or in any other folder: "up" lists the one above, and a listed folder that is no run
//! opens (`openFolder`). A run chosen there is loaded - its parameters, for the task, and its policy file - and
//! shown: Geno on the floor following the dance, each decision the policy's mean action through DReCon's filter
//! (`robot_lab.PolicyShow`), with the reference beside him. No learner is loaded to watch a run, so every learner's
//! run is watched this one way. A click on the learning curves shows the policy checkpoint nearest that point's
//! iteration (the curves' points carry it, `robot_lab.RunCurve.Point`); while
//! the trainer runs, "reload" puts its newest policy in place of the one shown, and the character goes on - and with
//! "follow the newest policy" on, the lab does so itself each time the run's status says it has saved since
//! (`followNewestPolicy`): training watched as it happens. A DYNAFLOW+ RUN's POLICY IS STEERED INSTEAD: chosen in the
//! list, the newest it has saved takes the place of the page's own (below) under "driven by" (`steerRunPolicy`).
//!
//! The character can be taken by hand: a press on one of his bodies grabs it, and dragging pulls it through a spring
//! (`rbt.Pull`, MuJoCo's perturbation) in the plane facing the camera - a press anywhere else turns the camera.
//! Episodes restart when they end, or, with "reset episodes automatically" off, only on "reset" or the space bar: the
//! character lives on after a fall, to show what the policy does there.
//!
//! The lab starts trainers too, beside its own executable: on a new run from its form, or again on a run that ended -
//! "resume", the trainer carrying on from the folder's weights and log - and asks one to stop through its `stop` file.
//! A trainer keeps running when the lab closes.
//!
//! Run folders are files by path, which a page does not have: in a web build the list is left out. What a page shows
//! instead - and the native lab, while no run is shown (its panel's first button takes the run shown away) - is the
//! night's DynaFlow+ policy (robotgpu_plan.md 4.9): its player's file in the page's own asset table
//! (`geno_policy_input`, `robot_dynaflow_trainer.Player`), and Geno DOES AS HE IS TOLD.
//!
//! ONE CHARACTER, ONE INPUT, AND WHO MOVES HIM (robotgpu_plan.md v10's 4.9). He is asked one thing whatever moves him
//! (`CharacterInput`): to go where W A S D, a controller's left stick or a thumb on the glass sends him, and, while
//! nobody sends him anywhere, to stand, dance or lie down as the panel says. The panel's "driven by" is who does it:
//!
//!     motion matching              the captures played after one another, no physics (`ChunkMode.matched`)
//!     motion matching in physics   he goes ahead, and the policy makes the body follow him (`ChunkMode.follow`); every
//!                                  second, and where it strays or has got up, he begins again from the body
//!     imagined motion              what a network taught hours of motion matching makes up, half a second at a time,
//!                                  no physics (`ChunkMode.imagined`)
//!     imagined motion in physics   the same ahead of the body, which follows it (`ChunkMode.follow_imagined`)
//!     the policy                   no captures: from noise, told what he is asked and nothing else (`ChunkMode.steer`)
//!
//! The imagined two are the native lab's, where the network's file lies beside the runs (`imaginer_file_name`): at
//! 113 MB it is no page's.
//!
//! What he is asked reaches a policy as it is, where it reads the input (v10's 4.5), as the page's does - every action,
//! and which way to face; the sixteenth night's reads orders (v9's 4.11), which say where to go, to stand or to dance.
//!
//! In physics he can be pulled, pushed and thrown to the floor, and he gets up and goes on.
//!
//! IT OPENS ON THE TWENTIETH NIGHT's RESULT (`geno_policy_ground`): motion matching in physics on steps as high as the
//! game's cubes (`Steps`), a force helping him after it (`robot_track.Help`) as in the game. The panel lowers the steps
//! or takes them away, takes the force away - by himself he falls there every ten seconds - and changes the policy.
//!
//! "KEEPS HIS BALANCE" (robotgpu_plan.md 4.33): motion matching goes only as its feet can push it. Beside them it is
//! pushed from outside, by a share of his weight for each m/s that he still misses - the slider's; the panel says how
//! hard. The body that follows is pushed just so.
//!
//! Under "more", the older ways. He tracks the dance as his run's judge played him (`robot_lab.ChunkShow`), the hand
//! pulling as ever - and in the panel what his decisions cost on the device they run on. Or he plays free, from noise
//! and no site, as the judge's G2 plays it ("new noise" draws another); or gets up from a limp fall, as the judge's
//! get-up probe plays it - the fifteenth night's control (`geno_policy_control`) the other choice in these; and is
//! pushed by a button -
//! the trainer's push, 0.5 to 6 m/s along the floor, away from the camera or in a direction drawn at random - to watch
//! him take it. Tracking, a fall ends nothing while "get up when down" is on (`lab.ChunkShow.Episodes.rises`): down, he
//! plays free until he has been up a second, then his reference is placed on him and he dances on.

const std = @import("std");
const builtin = @import("builtin");
const z = @import("zimr");
const zm = @import("zm");
const ui = z.ui;
const rbt = z.robot;
const rmj = z.robot_mjcf;
const mjcf = z.mjcf;
const codecs = z.codecs;
const dance = z.robot_dance;
const ppo_track = z.robot_ppo_track;
const track = z.robot_track;
const geno = z.robot_geno;
const lab = z.robot_lab;
const dynaflow_trainer = z.robot_dynaflow_trainer;
const dynaflow = z.robot_dynaflow;
const dynaflow_learner = z.robot_dynaflow_learner;
const character_input = z.character_input;
const matched_character = z.matched_character;
const motion_matching = z.motion_matching;
const robot_imaginer = z.robot_imaginer;
const robot_stream = z.robot_stream;
const robot_ground = z.robot_ground;
const robot_climb = z.robot_climb;
const native_os = z.native_os;

const Allocator = std.mem.Allocator;
const ArenaAllocator = std.heap.ArenaAllocator;
const ArrayList = std.ArrayList;
const EnumArray = std.EnumArray;
const Io = std.Io;
const Vec = zm.Vec;
const Mat = zm.Mat;
const Quat = zm.Quat;
const Color = zm.Color;
const Camera3D = zm.Camera3D;
const Ray = zm.Ray;
const RayCollision = zm.RayCollision;
const Vec2 = zm.Vec2;
const vec = zm.vec;
const qmul = zm.qmul;
const dot3 = zm.dot3;
const rotate = zm.rotate;
const conjugate = zm.conjugate;
const quatToMat = zm.quatToMat;
const mulMat = zm.mulMat;
const translation = zm.translation;
const scaling = zm.scaling;
const splat = zm.splat;
const _f32 = zm._f32;
const clamp = zm.clamp;
const _f64 = zm._f64;
const atan2Rad = zm.atan2Rad;
const pi = zm.pi;
const log10 = zm.log10;
const normalize3 = zm.normalize3;
const length3 = zm.length3;
const lerpOverTime = zm.lerpOverTime;
const _i32 = zm._i32;
const CharacterInput = character_input.CharacterInput;
const bufPrint = std.fmt.bufPrint;
const lessThan = std.mem.lessThan;
const sortSlice = std.mem.sort;
const eql = std.mem.eql;
const endsWith = std.mem.endsWith;
const replaceScalar = std.mem.replaceScalar;
const splitScalar = std.mem.splitScalar;
const isAlphanumeric = std.ascii.isAlphanumeric;
const basename = std.fs.path.basename;
const dirname = std.fs.path.dirname;
const Random = std.Random;

const is_browser: bool = z.host.is_browser;
const log = std.log.scoped(.lab);

const dance_zclip = @import("assets").geno_dance.bytes();
/// The night's DynaFlow+ control as a page plays it (robotgpu_plan.md 4.9, the asset table's `geno_policy_control`).
const geno_policy_control: []const u8 = @import("assets").geno_policy_control.bytes();
/// The policy that is told what he is asked, as a page plays it (the asset table's `geno_policy_input`), and what the
/// panel calls it: the seventeenth night's, round 12,960.
const geno_policy_input: []const u8 = @import("assets").geno_policy_input.bytes();
const input_policy_label: []const u8 = "N17";
/// The twentieth night's, which is told the ground about him too (the asset table's `geno_policy_ground`).
const geno_policy_ground: []const u8 = @import("assets").geno_policy_ground.bytes();
const ground_policy_label: []const u8 = "N20";
/// THE HELPING FORCE as the game has it (`robot_track.Help`): at most twice his weight, his joints held by half.
const game_help: track.Help = .{ .most_share = 2, .joints_share = 0.5 };
/// WHAT MOTION MATCHING PLAYS (`MotionMaker`): four captures of LAFAN1, baked - a walk, a run, a visit to the floor and
/// ten seconds of a dance - the first three whole, each number the capture's own.
const motion_files = [_]matched_character.TakeFile{
    .{ .take = .{ .name = "walk", .use = .travel }, .bytes = @import("assets").walk.bytes() },
    .{ .take = .{ .name = "run", .use = .travel }, .bytes = @import("assets").run.bytes() },
    .{
        // He stands until frame 59, lies from 272, gets up from 545, and stands again at 779.
        .take = .{
            .name = "floor",
            .use = .{ .floor = .{ .first = 59, .down = 272, .rise = 545, .last = 779 } },
        },
        .bytes = @import("assets").fall_and_get_up.bytes(),
    },
    .{ .take = .{ .name = "dance", .use = .dance }, .bytes = @import("assets").dance1_from_20s.bytes() },
};
/// THE KIT AT THE LAB's SIZES, native only (`build.zig`'s `configureGenoLab`, `src/gpu/zn_mlp_sizes_lab.zig`): a run's
/// kept flow laid on the lab's own device to sample the shown character's get-ups (`LabGetUps`). A page has no run
/// folders, so it has neither.
const zn_mlp_lab = if (is_browser) struct {} else @import("zn_mlp_lab");
const zn_mlp_lab_spirv: []const u8 = if (is_browser) "" else @embedFile("zn_mlp_lab_spv");
const roboto_mono_ttf = @embedFile("roboto_mono_ttf");

/// The lab's colours: the background, the character, the reference, the floor.
const Look = struct {
    background: Color = .{ .r = 22, .g = 24, .b = 30, .a = 255 },
    character: Color = .{ .r = 120, .g = 170, .b = 225, .a = 255 },
    reference: Color = .{ .r = 86, .g = 92, .b = 104, .a = 255 },
    floor: Color = .{ .r = 74, .g = 80, .b = 92, .a = 255 },
    /// Every other step of the land (`Steps`).
    other_steps: Color = .{ .r = 98, .g = 104, .b = 116, .a = 255 },
    /// The hand pulling the character: the line from the grabbed point to where the pointer is, and its end.
    hand: Color = .{ .r = 240, .g = 200, .b = 90, .a = 255 },
    /// What stops a new run from starting, in its form.
    problem: Color = .{ .r = 235, .g = 120, .b = 110, .a = 255 },
    /// The runs' colours on the curves, in the list's order, round again after the last.
    runs: [6]Color = .{
        .{ .r = 120, .g = 170, .b = 225, .a = 255 },
        .{ .r = 230, .g = 160, .b = 80, .a = 255 },
        .{ .r = 130, .g = 200, .b = 120, .a = 255 },
        .{ .r = 220, .g = 110, .b = 130, .a = 255 },
        .{ .r = 190, .g = 150, .b = 220, .a = 255 },
        .{ .r = 220, .g = 210, .b = 120, .a = 255 },
    },

    fn runColor(look: Look, run_index: usize) Color {
        return look.runs[run_index % look.runs.len];
    }
};

/// How often the runs' logs and statuses are read again: the trainer rewrites them every few minutes, so a few
/// seconds is often enough to see a new save soon after it lands.
const CurvesRefresh = struct {
    interval_seconds: f32 = 5,
};

/// The curves' plot: the time to failure from 1 s to 60 s on a logarithmic scale, where a policy's progress from
/// the servo's seconds to a minute takes equal room per tenfold; the marked values; the frame's height.
const CurvePlot = struct {
    lowest_seconds: f32 = 1,
    highest_seconds: f32 = 60,
    marks: [4]f32 = .{ 1, 5, 20, 60 },
    height: f32 = 180,
    /// The shortest x range, in minutes: a run's first minutes fill the plot rather than a sliver at its left.
    least_minutes: f32 = 0.1,
};

/// The floor's slab, as drawn: square, of some thickness, its top just below the grid - where the physics floor
/// is, as near as the grid's lines allow without the two fighting for the same pixels.
const Floor = struct {
    side: f32 = 16,
    thickness: f32 = 0.2,
    top: f32 = -0.005,
};

/// How the camera follows the character: the gap between its orbit's centre and his root closed at this rate, per
/// second - each frame of dt seconds leaves exp(-rate dt) of it, so that the camera moves alike at any frame rate:
/// near enough locked to him while he dances (a tenth of a second closes 63% of a gap), and gliding back to him, not
/// jumping, after a hand let him go somewhere else.
const CameraFollow = struct {
    rate_per_second: f32 = 10,

    /// The share of the gap a frame of `dt` seconds closes: 1 - exp(-rate dt).
    fn shareClosedIn(follow: CameraFollow, dt: f32) f32 {
        return 1.0 - @exp(-follow.rate_per_second * dt);
    }
};

/// The camera the lab looks through: an orbit about the character, never nearer than 1.5 m nor farther than 10 m.
fn labOrbitOptions() z.OrbitOptions {
    const options: z.OrbitOptions = .{ .min_distance = 1.5, .max_distance = 10.0 };
    return options;
}

/// A HAND ON THE CHARACTER (`State.hold`): the body the pointer grabbed and the point on it, in the body's own frame;
/// the mass the pull is set for (`rbt.pointMass`, measured as the hand took hold); and the plane the hand moves in -
/// through the grabbed point, facing the camera as it was then - which the pointer's ray meets at the pull's target.
/// All in the robot's world, where z is up.
const Hold = struct {
    body: u32,
    point_local: Vec,
    mass: f32,
    plane_point: Vec,
    plane_normal: Vec,
    target: Vec,

    /// The spring the hand pulls with (`rbt.Pull`).
    fn pull(hold: Hold) rbt.Pull {
        const spring: rbt.Pull = .{
            .body = hold.body,
            .point_local = hold.point_local,
            .target = hold.target,
            .mass = hold.mass,
        };
        return spring;
    }
};

/// Where the pointer's ray meets one of the character's bodies (`pickCharacter`): the body, the point, and how far
/// along the ray.
const Pick = struct {
    body: u32,
    point: Vec,
    distance: f32,
};

/// The most bytes of a run folder's path the lab holds.
const path_capacity: usize = 1200;

/// The new training's form (`drawNewRunWindow`): the run's parameters as its `run.zon` will hold them, the name of
/// its folder, and whether the form is open.
const NewRunForm = struct {
    is_open: bool = false,
    /// The whole run, whichever learner it chose (`lab.GenoRun`): the form edits the task, the chosen learner's own
    /// settings and the controls.
    run: lab.GenoRun = .{},
    name_buffer: [64]u8 = @splat(0),
    name_length: usize = 0,
    /// Whether the name was typed by hand: a typed name is kept, while a generated one follows the learner and the
    /// motion as they change (`freeRunName`).
    is_name_typed: bool = false,

    fn name(form: *const NewRunForm) []const u8 {
        return form.name_buffer[0..form.name_length];
    }
};

/// A trainer this lab started (`startRun`, `resumeRun`): its run's folder and the program. The program's watcher thread
/// keeps the program's address, so a started trainer never moves: `State.started` is a fixed array, and a slot is taken
/// again only once its trainer has ended.
const StartedTrainer = struct {
    /// Its path (`pathIn`): runs of other folders may have the same name.
    run_folder: z.Str(path_capacity) = .{},
    program: native_os.ChildProgram = .{},
    /// The program's state when the console was last told it (`watchStartedTrainers`): each change is told once.
    told_state: native_os.ChildState = .idle,

    /// How many trainers one lab starts and watches at once.
    const most: usize = 8;

    /// The run's name, its folder's own.
    fn runName(started: *const StartedTrainer) []const u8 {
        return basename(started.run_folder.slice());
    }

    fn isRunning(started: *const StartedTrainer) bool {
        return started.program.currentState() == .running;
    }
};

// ---- Run folders ----

/// The folder the lab finds runs in: `runs`, beside its own executable, written into `buffer`. Its parts are parted by
/// '/', as `pathIn` parts them, so that a folder has one path however the list came to it, and two paths compare.
fn runsFolder(io: Io, buffer: []u8) ?[]const u8 {
    var executable_buffer: [1024]u8 = undefined;
    const executable_folder: []const u8 = native_os.executableFolder(io, &executable_buffer) orelse return null;
    const folder: []u8 = bufPrint(buffer, "{s}/runs", .{executable_folder}) catch return null;
    if (builtin.os.tag == .windows) {
        replaceScalar(u8, folder, '\\', '/');
    }
    return folder;
}

/// The path of `name` in `folder`, written into `buffer`.
fn pathIn(folder: []const u8, name: []const u8, buffer: []u8) ?[]const u8 {
    // A drive's own folder ends with one already.
    const separator: []const u8 = if (endsWith(u8, folder, "/")) "" else "/";
    return bufPrint(buffer, "{s}{s}{s}", .{ folder, separator, name }) catch null;
}

/// A RUN's FILE READ WHOLE: `name` in `run_folder` (`lab.RunFile`), at most `most_bytes` - null where the folder has
/// no such file yet, a run that has not written it. A path too long for the lab's buffer is `error.NameTooLong`.
/// Memory: the bytes with `gpa`, the caller's.
fn readRunFile(
    gpa: Allocator,
    io: Io,
    run_folder: []const u8,
    name: []const u8,
    most_bytes: usize,
) !?[]u8 {
    var path_buffer: [1200]u8 = undefined;
    const path: []const u8 = pathIn(run_folder, name, &path_buffer) orelse return error.NameTooLong;
    return native_os.readWhole(gpa, io, path, most_bytes);
}

/// The run folders in `runs_folder`, by name: its folders, without its files. Free the list with
/// `native_os.freeFolderEntries`.
fn listRuns(gpa: Allocator, io: Io, runs_folder: []const u8) ![]native_os.FolderEntry {
    const entries: []native_os.FolderEntry = try native_os.listFolder(gpa, io, runs_folder);
    var folder_count: usize = 0;
    for (entries) |entry| {
        if (entry.kind == .folder) {
            entries[folder_count] = entry;
            folder_count += 1;
        } else {
            gpa.free(entry.name);
        }
    }
    const runs: []native_os.FolderEntry = try gpa.realloc(entries, folder_count);
    sortSlice(native_os.FolderEntry, runs, {}, struct {
        fn byName(_: void, a: native_os.FolderEntry, b: native_os.FolderEntry) bool {
            return lessThan(u8, a.name, b.name);
        }
    }.byName);
    return runs;
}

/// The trainer's executable (`tools/geno_trainer.zig`), beside the lab's own - where the lab's build installs it -,
/// written into `buffer`.
fn trainerPath(io: Io, buffer: []u8) ?[]const u8 {
    var executable_buffer: [1024]u8 = undefined;
    const executable_folder: []const u8 = native_os.executableFolder(io, &executable_buffer) orelse return null;
    const trainer_file_name: []const u8 = if (builtin.os.tag == .windows) "geno_trainer.exe" else "geno_trainer";
    return pathIn(executable_folder, trainer_file_name, buffer);
}

/// The index of the run named `name` in `runs`, or null when none has that name.
fn runIndexNamed(runs: []const native_os.FolderEntry, name: []const u8) ?usize {
    for (runs, 0..) |run, index| {
        if (eql(u8, run.name, name)) {
            return index;
        }
    }
    return null;
}

/// Whether `name` can name a run's folder: not empty, and only letters, digits, '-' and '_' - nothing a path reads
/// as a separator or as a folder above.
fn isRunNameFit(name: []const u8) bool {
    if (name.len == 0) {
        return false;
    }
    for (name) |character| {
        const is_letter_or_digit: bool = isAlphanumeric(character);
        const is_dash_or_underscore: bool = character == '-' or character == '_';
        if (!is_letter_or_digit and !is_dash_or_underscore) {
            return false;
        }
    }
    return true;
}

/// A name no listed run has, for a new run of `learner` on `motion`: the learner, the motion's label and the first
/// free number - `supertrack-dance-1`, `ppo-dance-2` - written into `buffer`, so that runs of different learners side
/// by side in the list say which is which.
fn freeRunName(
    runs: []const native_os.FolderEntry,
    learner: lab.GenoLearner,
    motion: lab.GenoMotion,
    buffer: []u8,
) []const u8 {
    const learner_name: []const u8 = @tagName(learner);
    var number: u32 = 1;
    while (true) : (number += 1) {
        const name: []const u8 = bufPrint(buffer, "{s}-{s}-{d}", .{ learner_name, motion.label(), number }) catch {
            return "";
        };
        const is_taken: bool = runIndexNamed(runs, name) != null;
        if (!is_taken) {
            return name;
        }
    }
}

/// A run's parameters, from the `run.zon` in `run_folder` (`lab.GenoRun`).
/// Memory: the file's text and the parser's work freed before it returns; the run is plain values.
fn readRunParameters(gpa: Allocator, io: Io, run_folder: []const u8) !lab.GenoRun {
    const run_file_name: []const u8 = lab.RunFile.parameters.fileName();
    const source: []u8 = try readRunFile(gpa, io, run_folder, run_file_name, lab.RunFile.most_bytes) orelse
        return error.NoRunFile;
    defer gpa.free(source);
    var arena_state: ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    const terminated_source: [:0]const u8 = try arena.dupeSentinel(u8, source, 0);
    var failure: lab.GenoRun.ParseFailure = .{ .description = "" };
    return lab.GenoRun.parse(gpa, arena, terminated_source, &failure);
}

/// Reads the policy file `policy_name` in `run_folder` - the newest policy, or a checkpoint of it (`lab.PolicyFile`).
/// A folder without one - a run that has not saved yet - is `error.NoPolicyFile`. Memory: the policy's arrays are
/// allocated with `gpa` and are the caller's to `deinit`; the file's bytes are freed before it returns.
fn readPolicy(
    gpa: Allocator,
    io: Io,
    run_folder: []const u8,
    policy_name: []const u8,
) !lab.GenoPolicy {
    const policy_bytes: []u8 = try readRunFile(gpa, io, run_folder, policy_name, lab.RunFile.most_bytes) orelse
        return error.NoPolicyFile;
    defer gpa.free(policy_bytes);
    return lab.PolicyFile.decode(gpa, policy_bytes);
}

/// The policy file in `run_folder` nearest the learner's `iteration`: the checkpoint whose iteration is nearest, when
/// the folder keeps any; else the newest policy. Written into `name_buffer`. Memory: the folder's listing is freed
/// before it returns.
fn policyNearest(
    gpa: Allocator,
    io: Io,
    run_folder: []const u8,
    iteration: u64,
    name_buffer: *lab.RunFile.NameBuffer,
) ![]const u8 {
    const newest_name: []const u8 = lab.RunFile.policy_name;
    const entries: []native_os.FolderEntry = try native_os.listFolder(gpa, io, run_folder);
    defer native_os.freeFolderEntries(gpa, entries);
    var nearest_iteration: ?u64 = null;
    var nearest_distance: u64 = 0;
    for (entries) |entry| {
        const checkpoint_iteration: u64 = lab.RunFile.policyCheckpointIteration(entry.name) orelse continue;
        const is_after: bool = checkpoint_iteration > iteration;
        const distance: u64 = if (is_after) checkpoint_iteration - iteration else iteration - checkpoint_iteration;
        const is_nearer: bool = nearest_iteration == null or distance < nearest_distance;
        if (is_nearer) {
            nearest_distance = distance;
            nearest_iteration = checkpoint_iteration;
        }
    }
    const chosen_iteration: u64 = nearest_iteration orelse return newest_name;
    return lab.RunFile.policyCheckpointName(chosen_iteration, name_buffer);
}

// ---- The runs watched ----

/// A run's judgements as the lab shows them (`lab.JudgeLog`): the servo alone, and the newest policy with the minute
/// of training it was judged at - both on the same fixed starts, so the one is the other's baseline.
const JudgedRun = struct {
    servo: track.Judgement,
    newest: track.Judgement,
    newest_minutes: f32,
};

/// The servo's judgement and the newest one in `judge.csv`'s text: its first line of batch zero, and its last line of
/// any later batch; null until the file holds both.
fn judgedRunOf(judgements_text: []const u8) ?JudgedRun {
    var servo: ?track.Judgement = null;
    var newest: ?lab.JudgeLog.Line = null;
    var lines: std.mem.SplitIterator(u8, .scalar) = splitScalar(u8, judgements_text, '\n');
    while (lines.next()) |line_text| {
        const line: lab.JudgeLog.Line = lab.JudgeLog.parseLine(line_text) orelse continue;
        if (line.batch == 0) {
            if (servo == null) {
                servo = line.judgement;
            }
        } else {
            newest = line;
        }
    }
    const servo_judgement: track.Judgement = servo orelse return null;
    const newest_line: lab.JudgeLog.Line = newest orelse return null;
    const judged: JudgedRun = .{
        .servo = servo_judgement,
        .newest = newest_line.judgement,
        .newest_minutes = newest_line.training_minutes,
    };
    return judged;
}

/// A run as the lab watches it: its learning curve, read from its log as it grows, the points the plot draws, its
/// status as last read, and its newest judgement beside the servo's.
const RunWatch = struct {
    curve: lab.RunCurve = .{},
    /// The curve's points as the plot takes them: training minutes, and the time to failure - a window in which
    /// nothing failed drawn at the plot's top.
    xs: ArrayList(f32) = .empty,
    ys: ArrayList(f32) = .empty,
    status: ?lab.RunStatus = null,
    judged: ?JudgedRun = null,
    /// The run's parameters, read from its `run.zon` once: its learner names what a log line counts and its save
    /// interval (`GenoControls.save_minutes`) is what silence is judged by. Null when the file could not be read.
    parameters: ?lab.GenoRun = null,
    /// The folder holds no `run.zon`: it is no run, and may hold some (`openFolder`).
    is_folder: bool = false,

    fn deinit(watch: *RunWatch, gpa: Allocator) void {
        watch.curve.deinit(gpa);
        watch.xs.deinit(gpa);
        watch.ys.deinit(gpa);
    }

    /// Whether the run's trainer has gone silent (`RunStatus.isSilent`). Silence is judged by the run's save interval,
    /// so never for a run with no status yet, or whose `run.zon` could not be read.
    fn isSilent(watch: *const RunWatch, now_seconds: i64) bool {
        const status: lab.RunStatus = watch.status orelse return false;
        const parameters: lab.GenoRun = watch.parameters orelse return false;
        return status.isSilent(now_seconds, parameters.controls.save_minutes);
    }
};

/// Reads the run in `run_folder` again: its parameters once, its log's new lines into its curve - its steps counted
/// as its learner counts them (`lab.GenoRun.logStepsPerSecond`: a SuperTrack log's are decisions) - the plot's points
/// from the curve, its judgements, and its status. A folder whose `run.zon` cannot be read is read no further: without
/// its learner its log has no unit; and one that has none is not looked in again (`RunWatch.is_folder`). A file that
/// cannot be read leaves what was read before. Memory: every file's text is read with `gpa` and freed before it
/// returns; the curve's and the plot's points grow with `gpa`, as `watch`'s.
fn readRunWatch(
    gpa: Allocator,
    io: Io,
    run_folder: []const u8,
    physics_steps_per_second: f32,
    plot: CurvePlot,
    watch: *RunWatch,
) !void {
    if (watch.is_folder) {
        return;
    }
    if (watch.parameters == null) {
        watch.parameters = readRunParameters(gpa, io, run_folder) catch |err| none: {
            watch.is_folder = err == error.NoRunFile;
            break :none null;
        };
    }
    const run: lab.GenoRun = watch.parameters orelse return;
    const most_bytes: usize = lab.RunFile.most_bytes;
    const log_name: []const u8 = lab.RunFile.log.fileName();
    if (try readRunFile(gpa, io, run_folder, log_name, most_bytes)) |log_text| {
        defer gpa.free(log_text);
        try watch.curve.readMore(gpa, log_text, run.logStepsPerSecond(physics_steps_per_second));
    }
    watch.xs.clearRetainingCapacity();
    watch.ys.clearRetainingCapacity();
    for (watch.curve.points.items) |point| {
        const seconds_drawn: f32 = point.seconds_to_failure orelse plot.highest_seconds;
        try watch.xs.append(gpa, point.training_minutes);
        try watch.ys.append(gpa, seconds_drawn);
    }
    const judgements_name: []const u8 = lab.RunFile.judgements.fileName();
    if (try readRunFile(gpa, io, run_folder, judgements_name, most_bytes)) |judgements_text| {
        defer gpa.free(judgements_text);
        watch.judged = judgedRunOf(judgements_text) orelse watch.judged;
    }
    const status_name: []const u8 = lab.RunFile.status.fileName();
    const status_text: []u8 = try readRunFile(gpa, io, run_folder, status_name, most_bytes) orelse return;
    defer gpa.free(status_text);
    var arena_state: ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    const terminated_status: [:0]const u8 = try arena.dupeSentinel(u8, status_text, 0);
    if (lab.RunStatus.parse(gpa, arena, terminated_status)) |status| {
        watch.status = status;
    }
}

// ---- The night's DynaFlow+ policy, played ----

/// WHO MOVES HIM (this file's head; the panel's "driven by"): MOTION MATCHING alone, drawn as it comes (`matched`), or
/// ahead of the body, which the policy makes follow him (`follow`, `lab.ChunkShow.Episodes.follows`); an IMAGINER in
/// motion matching's place, alone or followed (`imagined`, `follow_imagined`); or the policy on its own (`steer`). The
/// others are older ways, the panel's "more".
///
/// WHAT THE DYNAFLOW+ SHOW PLAYS (robotgpu_plan.md 4.9, PH3): the dance tracked, every site given at the judge's
/// t0 and steps (`Player.trackingSettings`); or free, from noise with no site given, in the judge's generation's
/// steps (`Player.generationSettings`, G2's own).
///
/// Or he OBEYS (`steer`): from noise on what his user asks alone (`lab.ChunkShow.Wish`) - where the keys, a
/// controller's left stick or a thumb on the glass send him (`askedVelocity`), and what he does while nobody sends him
/// anywhere - whatever happens to him: shoved, he goes on; down unasked, he gets up. For a policy that reads the input
/// (robotgpu_plan.md v10's 4.5) or orders (v9's 4.11).
const ChunkMode = enum {
    matched,
    follow,
    imagined,
    follow_imagined,
    steer,
    track,
    free,
    get_up,

    fn label(mode: ChunkMode) []const u8 {
        return switch (mode) {
            .matched => "motion matching",
            .follow => "motion matching in physics",
            .imagined => "imagined motion",
            .follow_imagined => "imagined motion in physics",
            .steer => "the policy",
            .track => "tracking the dance",
            .free => "free, from noise",
            .get_up => "up from a limp fall",
        };
    }

    /// Whether he does as his user asks (`CharacterInput`).
    fn isAsked(mode: ChunkMode) bool {
        return switch (mode) {
            .matched, .follow, .imagined, .follow_imagined, .steer => true,
            .track, .free, .get_up => false,
        };
    }

    /// Whether a motion is made for him as he is asked (`MotionMaker`), by motion matching or an imaginer: the captures
    /// are read first.
    fn playsMotions(mode: ChunkMode) bool {
        return mode == .matched or mode == .imagined or mode.isFollowed();
    }

    /// Whether that motion goes ahead of a body, which the policy makes follow it.
    fn isFollowed(mode: ChunkMode) bool {
        return mode == .follow or mode == .follow_imagined;
    }

    /// Whether it is an imaginer's.
    fn isImagined(mode: ChunkMode) bool {
        return mode == .imagined or mode == .follow_imagined;
    }

    /// Whether he goes over the steps (`Steps`): motion matching's motion is laid on them, no other is.
    fn goesOverSteps(mode: ChunkMode) bool {
        return mode == .matched or mode == .follow;
    }
};

/// HOW HIGH THE STEPS ARE that he goes over.
const StepHeight = enum {
    none,
    low,
    middle,
    cube,

    fn metres(height: StepHeight) f32 {
        return switch (height) {
            .none => 0,
            .low => 0.08,
            .middle => 0.17,
            .cube => robot_ground.column_width,
        };
    }

    fn label(height: StepHeight) []const u8 {
        return switch (height) {
            .none => "a flat floor",
            .low => "steps of 8 cm",
            .middle => "steps of 17 cm",
            .cube => "steps of 33 cm (the game's)",
        };
    }
};

/// THE LAND HE GOES OVER: hills cut into steps (`robot_ground.Hills`), 21 m of them, again and again on every side. It
/// is flat, and at the floor's height, about the origin, where he begins.
const Steps = struct {
    /// Each column's top in steps, and in metres as high as the steps are now: what the physics reads.
    levels: []f32,
    heights: []f32,
    height: StepHeight = .none,
    /// Scratch for a frame's columns as they are drawn, `most_drawn` of them.
    transforms: []Mat,

    const hills: robot_ground.Hills = .{ .step = 1 };
    /// Columns are drawn this far around him, in columns: 8 m.
    const drawn_reach: i32 = 24;
    const most_drawn: usize = (2 * drawn_reach + 1) * (2 * drawn_reach + 1);
    /// How far down a column is drawn, in metres: farther than any step beside it.
    const drawn_depth: f32 = 1.5;

    fn init(gpa: Allocator) !Steps {
        const made: []f32 = try hills.make(gpa);
        defer gpa.free(made);
        const made_field: robot_ground.Field = .{ .side_bits = hills.side_bits, .heights = made };
        const flat: robot_ground.Column = robot_ground.flatPlaceFrom(made_field, .{ 0, 0 }, 3) orelse .{ 0, 0 };
        const levels: []f32 = try gpa.alloc(f32, made.len);
        errdefer gpa.free(levels);
        const side: usize = made_field.side();
        for (levels, 0..) |*level, index| {
            const x: i32 = @intCast(index % side);
            const y: i32 = @intCast(index / side);
            level.* = made_field.heightAt(.{ flat[0] + x, flat[1] + y }) - made_field.heightAt(flat);
        }
        const heights: []f32 = try gpa.alloc(f32, made.len);
        errdefer gpa.free(heights);
        @memset(heights, 0);
        return .{ .levels = levels, .heights = heights, .transforms = try gpa.alloc(Mat, most_drawn) };
    }

    fn deinit(steps: *Steps, gpa: Allocator) void {
        gpa.free(steps.transforms);
        gpa.free(steps.heights);
        gpa.free(steps.levels);
    }

    /// The steps made as high as `height` says: only while nobody goes over them.
    fn setHeight(steps: *Steps, height: StepHeight) void {
        steps.height = height;
        for (steps.heights, steps.levels) |*top, level| {
            top.* = height.metres() * level;
        }
    }

    /// The field he goes over; null: a flat floor.
    fn field(steps: *const Steps) ?robot_ground.Field {
        return if (steps.height == .none) null else .{ .side_bits = hills.side_bits, .heights = steps.heights };
    }

    /// THE COLUMNS AROUND `middle`, every other level in another shade, so that a step is seen from above too.
    fn draw(
        steps: *Steps,
        gl: *z.WgpuGl,
        cube: *z.Mesh,
        middle: Vec,
        shades: [2]Color,
    ) void {
        const field_drawn: robot_ground.Field = steps.field() orelse return;
        const under: robot_ground.Column = robot_ground.columnUnder(middle);
        const width: f32 = robot_ground.column_width;
        for (shades, 0..) |shade, parity| {
            var count: usize = 0;
            var along_y: i32 = -drawn_reach;
            while (along_y <= drawn_reach) : (along_y += 1) {
                var along_x: i32 = -drawn_reach;
                while (along_x <= drawn_reach) : (along_x += 1) {
                    const column: robot_ground.Column = .{ under[0] + along_x, under[1] + along_y };
                    const top: f32 = field_drawn.heightAt(column);
                    const level: i32 = @round(top / steps.height.metres());
                    const is_of_this_shade: bool = @mod(level, 2) == _i32(parity);
                    const is_in_reach: bool = along_x * along_x + along_y * along_y <= drawn_reach * drawn_reach;
                    if (!is_of_this_shade or !is_in_reach) {
                        continue;
                    }
                    const x: f32 = (_f32(column[0]) + 0.5) * width;
                    const y: f32 = (_f32(column[1]) + 0.5) * width;
                    const place: Mat = mulMat(zm.zUpToYUp(), translation(x, y, top - 0.5 * drawn_depth));
                    steps.transforms[count] = mulMat(place, scaling(width, width, drawn_depth));
                    count += 1;
                }
            }
            z.drawMeshInstanced(gl, cube, steps.transforms[0..count], shade);
        }
    }
};

/// The ways of the panel's "driven by", in its order: an imaginer's only where there is one (`State.has_imaginer`).
const drivers = [_]ChunkMode{ .matched, .follow, .imagined, .follow_imagined, .steer };

/// THE IMAGINER's FILE, beside the runs in the folder listed: what `tools/imaginer_trainer.zig` leaves in its run's.
const imaginer_file_name: []const u8 = "imaginer.znet";
const most_imaginer_bytes: usize = 512 << 20;

/// WHAT HE MAY BE ASKED WHILE NOBODY SENDS HIM ANYWHERE, in the panel's order, where whoever moves him can do it
/// (`canBeAsked`).
const idle_actions = [_]CharacterInput.Action{ .move, .dance, .lie_on_back, .lie_on_front, .lie_on_side };

/// What the panel calls each.
fn idleLabel(action: CharacterInput.Action) []const u8 {
    return switch (action) {
        .move => "stand",
        .dance => "dance",
        .lie_on_back => "lie on his back",
        .lie_on_front => "lie on his front",
        .lie_on_side => "lie on his side",
    };
}

/// WHO MAKES THE MOTION HE IS ASKED FOR, on Geno: motion matching's character (`robot_stream.Character`) and the
/// captures he plays; or, where one is read and plays, an imaginer's (`robot_imaginer.Character`), who begins where
/// that one stands. Alone, drawn between his last two frames, or ahead of the body that follows him (`leader`). He
/// steps one frame a physics step.
///
/// Memory: the lab's `gpa`; on the heap, since the characters read the captures and the network where they are.
const MotionMaker = struct {
    gpa: Allocator,
    motions: robot_stream.GenoMotions,
    character: robot_stream.Character,
    /// The network that imagines, the file it was read from, and its character while it plays.
    imaginer: ?robot_imaginer.Imaginer = null,
    imaginer_path: z.Str(path_capacity) = .{},
    imagined: ?robot_imaginer.Character = null,
    /// What he is asked at his next frames.
    input: CharacterInput = .{},
    /// Alone: the pose a frame ago and now, and the time past the newer one's (`stepForFrame`).
    before: []f32,
    now: []f32,
    owed_seconds: f32 = 0,
    /// THE STEPS HE IS LED OVER (`Steps`), null on a flat floor. Motion matching knows of a flat floor alone: a frame
    /// is made there, and `climber` lays it on the steps; a body he begins again from is first taken down to that
    /// floor.
    ground: ?robot_ground.Ground = null,
    climber: robot_climb.Climber = .{},
    /// A frame as it is made on the flat floor and the one before it, and a body taken down to it.
    made: []f32,
    made_before: []f32,
    taken_positions: []f32,
    taken_velocities: []f32,

    /// The most time one drawn frame makes up for: a device slower than that shows him slower, not in jumps.
    const most_owed_seconds: f32 = 4 * robot_stream.frame_seconds;
    /// How long he stands before he is seen or followed (`settle`): a second.
    const settling_frames: usize = 60;
    /// What an imagined character's draws come from: each time he begins he makes up the same.
    const imagined_seed: u64 = 1;

    /// The captures read, and he stands at the origin.
    fn read(gpa: Allocator, imported: *const rmj.Imported) !*MotionMaker {
        const maker: *MotionMaker = try gpa.create(MotionMaker);
        errdefer gpa.destroy(maker);
        const coordinate_count: usize = imported.model.coordinate_count;
        const before: []f32 = try gpa.alloc(f32, coordinate_count);
        errdefer gpa.free(before);
        const now: []f32 = try gpa.alloc(f32, coordinate_count);
        errdefer gpa.free(now);
        const made: []f32 = try gpa.alloc(f32, coordinate_count);
        errdefer gpa.free(made);
        const made_before: []f32 = try gpa.alloc(f32, coordinate_count);
        errdefer gpa.free(made_before);
        const taken_positions: []f32 = try gpa.alloc(f32, coordinate_count);
        errdefer gpa.free(taken_positions);
        const taken_velocities: []f32 = try gpa.alloc(f32, imported.model.dof_count);
        errdefer gpa.free(taken_velocities);
        var bind: geno.Posed = try geno.readPose(gpa, geno.bind_bvh);
        defer bind.deinit(gpa);
        maker.* = .{
            .gpa = gpa,
            .motions = try robot_stream.GenoMotions.init(gpa, imported, bind, &motion_files),
            .character = undefined,
            .before = before,
            .now = now,
            .made = made,
            .made_before = made_before,
            .taken_positions = taken_positions,
            .taken_velocities = taken_velocities,
        };
        errdefer maker.motions.deinit();
        maker.character = try robot_stream.Character.init(gpa, &maker.motions);
        maker.settle();
        return maker;
    }

    fn deinit(maker: *MotionMaker) void {
        const gpa: Allocator = maker.gpa;
        maker.forgetImaginer();
        maker.character.deinit();
        maker.motions.deinit();
        gpa.free(maker.taken_velocities);
        gpa.free(maker.taken_positions);
        gpa.free(maker.made_before);
        gpa.free(maker.made);
        gpa.free(maker.now);
        gpa.free(maker.before);
        gpa.destroy(maker);
    }

    /// The imaginer of the file at `path`, unless it is the one read already (native).
    fn readImaginer(maker: *MotionMaker, io: Io, path: []const u8) !void {
        const is_read: bool = maker.imaginer != null and eql(u8, path, maker.imaginer_path.slice());
        if (is_read) {
            return;
        }
        maker.forgetImaginer();
        const gpa: Allocator = maker.gpa;
        const bytes: []u8 = try native_os.readWhole(gpa, io, path, most_imaginer_bytes) orelse return error.NoSuchFile;
        defer gpa.free(bytes);
        maker.imaginer = try robot_imaginer.Imaginer.init(gpa, bytes, .{});
        maker.imaginer_path = .print("{s}", .{path});
    }

    fn forgetImaginer(maker: *MotionMaker) void {
        maker.forgetImagined();
        if (maker.imaginer) |*imaginer| {
            imaginer.deinit();
            maker.imaginer = null;
        }
    }

    fn forgetImagined(maker: *MotionMaker) void {
        if (maker.imagined) |*imagined| {
            imagined.deinit();
            maker.imagined = null;
        }
    }

    /// He stands at the origin again, asked nothing: motion matching's character, on the steps of `field` where there
    /// are any, or the imaginer's.
    fn standAgain(
        maker: *MotionMaker,
        is_imagined: bool,
        field: ?robot_ground.Field,
    ) !void {
        maker.forgetImagined();
        const standing: robot_stream.Character = try .init(maker.gpa, &maker.motions);
        maker.character.deinit();
        maker.character = standing;
        maker.input = .{};
        maker.owed_seconds = 0;
        maker.ground = if (field) |given| .{ .field = given, .place = .as_it_is } else null;
        maker.climber = .{};
        maker.settle();
        if (is_imagined) {
            const imaginer: *const robot_imaginer.Imaginer =
                if (maker.imaginer) |*held| held else return error.NoImaginer;
            const Imagined = robot_imaginer.Character;
            maker.imagined =
                try Imagined.init(maker.gpa, &maker.motions, imaginer, imagined_seed, maker.before, maker.now);
        }
    }

    /// HE STANDS A SECOND, UNSEEN. His first frames swing from the pose he is made in to the one he stands in, at up to
    /// 6 rad/s, and a body put on him begins at those speeds: of 24 that did, 2 tipped over within 3 s, and none of 24
    /// put on him after this.
    fn settle(maker: *MotionMaker) void {
        for (0..settling_frames) |_| {
            maker.stepInto(maker.now);
        }
        @memcpy(maker.before, maker.now);
    }

    /// One frame of whoever plays, asked `input`: his coordinates into `out_coordinates`.
    fn stepInto(maker: *MotionMaker, out_coordinates: []f32) void {
        if (maker.imagined) |*imagined| {
            imagined.step(maker.input);
            imagined.poseInto(out_coordinates);
        } else {
            maker.character.step(maker.input);
            const made: []const f32 = maker.character.coordinates;
            const figure: robot_climb.Figure = maker.motions.figure();
            maker.climber.lay(figure, maker.ground, robot_stream.frame_seconds, made, out_coordinates);
        }
    }

    /// ALONE: his frames for `dt` more seconds, at real time whatever the frame rate.
    fn stepForFrame(maker: *MotionMaker, dt: f32) void {
        maker.owed_seconds = @min(maker.owed_seconds + dt, most_owed_seconds);
        while (maker.owed_seconds >= robot_stream.frame_seconds) {
            maker.owed_seconds -= robot_stream.frame_seconds;
            @memcpy(maker.before, maker.now);
            maker.stepInto(maker.now);
        }
    }

    /// Alone: his pose between his last two frames, as his clock stands.
    fn drawnPoseInto(
        maker: *const MotionMaker,
        model: *const rbt.Model,
        out_coordinates: []f32,
    ) void {
        const share: f32 = maker.owed_seconds / robot_stream.frame_seconds;
        rbt.interpolatePose(model, maker.before, maker.now, share, out_coordinates);
    }

    /// Whether he can do what `action` asks: an imaginer all it was taught, motion matching what its captures hold - a
    /// lie, only on a side that one of them goes down on.
    fn plays(maker: *const MotionMaker, action: CharacterInput.Action) bool {
        const side: matched_character.Side = matched_character.Side.asked(action) orelse return true;
        if (maker.imagined != null) {
            return true;
        }
        for (maker.motions.motions.ways_down.items) |way| {
            if (way.side == side) {
                return true;
            }
        }
        return false;
    }

    /// Himself, for the body that follows him.
    fn leader(maker: *MotionMaker) lab.ChunkShow.Leader {
        return .{ .context = maker, .step = leadStep, .begin_from = leadFrom, .pushed = pushedBy };
    }

    /// What pushed him from outside into his last frame, as a share of his weight: motion matching's character that
    /// keeps its balance says it.
    fn pushedBy(context: *anyopaque) Vec {
        const maker: *const MotionMaker = @ptrCast(@alignCast(context));
        return if (maker.imagined != null) splat(0) else maker.character.mover.help();
    }

    fn leadStep(context: *anyopaque, out_coordinates: []f32) CharacterInput {
        const maker: *MotionMaker = @ptrCast(@alignCast(context));
        maker.stepInto(out_coordinates);
        return maker.input;
    }

    fn leadFrom(
        context: *anyopaque,
        positions: []const f32,
        velocities: []const f32,
        out_before: []f32,
        out_now: []f32,
    ) void {
        const maker: *MotionMaker = @ptrCast(@alignCast(context));
        if (maker.imagined) |*imagined| {
            const body: robot_stream.BodyState = .{ .positions = positions, .velocities = velocities };
            imagined.answerBody(body, out_before, out_now) catch |err| {
                // No memory for it: he goes on from where he was, and the body with him.
                log.err("the imagined motion did not begin again from the body: {s}", .{@errorName(err)});
                imagined.poseInto(out_now);
                @memcpy(out_before, out_now);
            };
            return;
        }
        const character: *robot_stream.Character = &maker.character;
        const figure: robot_climb.Figure = maker.motions.figure();
        const flat_floor: robot_ground.Ground = .{ .field = .{ .side_bits = 0, .heights = &.{0} } };
        maker.climber.takeDown(
            figure,
            maker.ground orelse flat_floor,
            robot_stream.frame_seconds,
            .{ .positions = positions, .velocities = velocities },
            maker.taken_positions,
            maker.taken_velocities,
        );
        character.mover.answerBody(
            character.stage,
            &character.room,
            maker.taken_positions,
            maker.taken_velocities,
            maker.input,
            maker.made_before,
            maker.made,
        );
        maker.climber.layAsHeIs(figure, maker.made_before, out_before);
        maker.climber.layAsHeIs(figure, maker.made, out_now);
        @memcpy(character.coordinates, maker.made);
    }
};

/// HOW FAST HE IS SENT, in m/s: by a key, at a walk, or with Shift at a run - a stick or a thumb pushed all the way.
const walk_speed: f32 = 1.2;
const run_speed: f32 = 2.8;

/// A THUMB ON THE GLASS AS A STICK (`thumbStick`): put down in the screen's lower left, off the panel, where it went
/// down is the stick's middle until it lifts.
const Thumb = struct {
    middle: Vec2,
    /// The stick's reach on this screen, in pixels: this share of its shorter side.
    const reach_share: f32 = 0.16;
};

/// WHICH OF THE NIGHTS' POLICIES PLAYS (robotgpu_plan.md 4.9's P2), the first two from their players' files in the
/// asset table: the twentieth night's (`geno_policy_ground`), which knows the ground about him; the seventeenth's
/// (`geno_policy_input`), which learned a flat floor; both do as they are asked; the fifteenth night's control
/// (N15-1), which tracks the dance and plays free, and was never told or shoved in training; or, in the native lab, the
/// policy of a run of the list (`steerRunPolicy`).
const PolicyChoice = enum {
    ground,
    one,
    control,
    run,

    /// Its file in the asset table; null for a run's, which a folder holds.
    fn fileBytes(choice: PolicyChoice) ?[]const u8 {
        return switch (choice) {
            .ground => geno_policy_ground,
            .one => geno_policy_input,
            .control => geno_policy_control,
            .run => null,
        };
    }
};

/// A way chosen whose captures, or whose imaginer, are not read yet: said on the panel for a frame or two, then read
/// (`startPendingMode`).
const PendingMode = struct {
    mode: ChunkMode,
    policy: PolicyChoice,
    frames_said: u32 = 0,

    /// How many frames say so before the app stops to read: the first may not have reached the screen.
    const frames_to_say: u32 = 2;
};

/// WHERE A SHOW STARTS (`startChunkShow`): its clip - the dance, or a limp fall's - the frame, and how its episodes
/// play (`lab.ChunkShow.Episodes`).
const ShowStart = struct {
    clip: *const dance.Clip,
    frame: usize,
    episodes: lab.ChunkShow.Episodes,
};

/// PH0's LINE IN THE PANEL (robotgpu_plan.md 4.9): what the DynaFlow+ show's decisions cost on the device it runs on -
/// those that draw a chunk apart from the others - each the last one's milliseconds and the mean since the show began.
const ChunkTiming = struct {
    chunk_last_ms: f32 = 0,
    chunk_total_ms: f64 = 0,
    chunk_count: u32 = 0,
    plain_last_ms: f32 = 0,
    plain_total_ms: f64 = 0,
    plain_count: u32 = 0,

    fn add(timing: *ChunkTiming, milliseconds: f32, drew_chunk: bool) void {
        if (drew_chunk) {
            timing.chunk_last_ms = milliseconds;
            timing.chunk_total_ms += milliseconds;
            timing.chunk_count += 1;
        } else {
            timing.plain_last_ms = milliseconds;
            timing.plain_total_ms += milliseconds;
            timing.plain_count += 1;
        }
    }

    fn chunkMeanMs(timing: ChunkTiming) f32 {
        return _f32(timing.chunk_total_ms / _f64(@max(timing.chunk_count, 1)));
    }

    fn plainMeanMs(timing: ChunkTiming) f32 {
        return _f32(timing.plain_total_ms / _f64(@max(timing.plain_count, 1)));
    }
};

// ---- The run shown ----

/// A run loaded and shown: its policy (`lab.GenoPolicy`, the run's newest or one of its checkpoints) and one
/// character living what the policy does (`lab.PolicyShow`) - no learner is loaded, so every learner's run is watched
/// this one way - on the show's own clock. With them, the run's parameters (the new-run form starts from them), the
/// policy file's name, and the run's folder name, its own copy, so that reloading reads the same run whatever the list
/// holds by then.
///
/// Memory: the show lives in `show_arena`, on the heap so that the arena stays where its allocator points when the
/// struct moves; the policy is allocated with the lab's `gpa`, so that a newer policy can take its place while the
/// character goes on (`reloadShownRun`).
const ShownRun = struct {
    parameters: lab.GenoRun,
    show_arena: *ArenaAllocator,
    policy: lab.GenoPolicy,
    show: lab.PolicyShow,
    /// Real time, as the show's physics steps (`stepShowForFrame`): started afresh with each run shown.
    clock: ppo_track.ShowClock,
    policy_name_buffer: lab.RunFile.NameBuffer,
    policy_name_length: usize,
    name_buffer: [256]u8,
    name_length: usize,
    /// The run's training minutes, as its status said, when its newest policy was read (`followNewestPolicy`): null
    /// for a checkpoint, or before the run's status was read.
    policy_minutes: ?f32 = null,

    fn name(self: *const ShownRun) []const u8 {
        return self.name_buffer[0..self.name_length];
    }

    /// The policy file shown: `policy`, or a checkpoint's `policy_i<iteration>`.
    fn policyName(self: *const ShownRun) []const u8 {
        return self.policy_name_buffer[0..self.policy_name_length];
    }
};

/// Loads the run in `run_folder`: its parameters - for the task the policy is shown on, its decision's length, its
/// filter's bodies - its policy file `policy_name`, and a show of one character on the dance - and past it, where the
/// run's get-ups are opened, their slot (`LabGetUps`), a way's alone. Memory: as `ShownRun` says; release with
/// `unloadRun`.
fn loadRun(
    gpa: Allocator,
    io: Io,
    imported: *rmj.Imported,
    clip: *const dance.Clip,
    getup_slot: ?*const dance.Clip,
    run_folder: []const u8,
    policy_name: []const u8,
) !ShownRun {
    const parameters: lab.GenoRun = try readRunParameters(gpa, io, run_folder);
    if (parameters.problem() != null) {
        return error.RunOutOfRange;
    }
    var policy: lab.GenoPolicy = try readPolicy(gpa, io, run_folder, policy_name);
    errdefer policy.deinit(gpa);
    const show_arena: *ArenaAllocator = try gpa.create(ArenaAllocator);
    show_arena.* = ArenaAllocator.init(gpa);
    errdefer {
        show_arena.deinit();
        gpa.destroy(show_arena);
    }
    const arena: Allocator = show_arena.allocator();
    // The task every learner's run is on - Geno's task, DReCon's bodies; the policy brings its own decision interval.
    // The dance its episodes start on; a get-up's slot past it, a way's alone.
    var settings: lab.PolicyShowSettings = lab.genoShowSettings();
    const clips: []*const dance.Clip = if (getup_slot) |slot| clips: {
        settings.trained_clip_end = 1;
        break :clips try arena.dupe(*const dance.Clip, &.{ clip, slot });
    } else try arena.dupe(*const dance.Clip, &.{clip});
    const show: lab.PolicyShow = try .start(arena, &imported.model, imported.names, clips, &policy, settings);
    const folder_name: []const u8 = std.fs.path.basename(run_folder);
    var shown: ShownRun = .{
        .parameters = parameters,
        .show_arena = show_arena,
        .policy = policy,
        .show = show,
        .clock = .{},
        .policy_name_buffer = undefined,
        .policy_name_length = @min(policy_name.len, lab.RunFile.name_capacity),
        .name_buffer = undefined,
        .name_length = @min(folder_name.len, 256),
    };
    @memcpy(shown.policy_name_buffer[0..shown.policy_name_length], policy_name[0..shown.policy_name_length]);
    @memcpy(shown.name_buffer[0..shown.name_length], folder_name[0..shown.name_length]);
    return shown;
}

/// Releases a shown run: its show and the arena it lives in, then its policy.
fn unloadRun(gpa: Allocator, shown: *ShownRun) void {
    shown.show.end();
    shown.show_arena.deinit();
    gpa.destroy(shown.show_arena);
    shown.policy.deinit(gpa);
}

// ---- The get-up at runtime ----

/// Every kernel of the kit at the lab's sizes, each named in its SPIR-V module (`zn_mlp_lab_spv`), for `initGpu`.
fn labKernelEntries() [zn_mlp_lab.kernels.len]z.Compute(zn_mlp_lab).KernelWgsl {
    var table: [zn_mlp_lab.kernels.len]z.Compute(zn_mlp_lab).KernelWgsl = undefined;
    inline for (zn_mlp_lab.kernels, 0..) |name, index| {
        table[index] = .{ .name = name, .wgsl = zn_mlp_lab_spirv };
    }
    return table;
}

/// A RUN's KEPT FLOW READ from `run_folder` (`lab.KeptFlow.decode`): its two files, then the flow's networks from the
/// run's flow file, laid out as the recipe's `flow` lays them (`lab.LiveFlow.readNetworks`). A folder without the
/// files is `error.NoKeptFlow`, one without the networks `error.NoFlowFile`; a kept file the parser cannot read is
/// logged with the parser's description. Memory: the kept with `gpa`, the caller's; the files' bytes freed before the
/// return.
fn readKeptFlow(
    gpa: Allocator,
    io: Io,
    run_folder: []const u8,
    flow: lab.FlowReference,
) !lab.KeptFlow {
    const most_bytes: usize = lab.RunFile.most_bytes;
    const kept_name: []const u8 = lab.RunFile.kept_flow.fileName();
    const kept_source: []u8 = try readRunFile(gpa, io, run_folder, kept_name, most_bytes) orelse
        return error.NoKeptFlow;
    defer gpa.free(kept_source);
    const bind_name: []const u8 = lab.RunFile.kept_flow_bind.fileName();
    const bind_source: []u8 = try readRunFile(gpa, io, run_folder, bind_name, most_bytes) orelse
        return error.NoKeptFlow;
    defer gpa.free(bind_source);
    var arena_state: ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    const terminated_source: [:0]const u8 = try arena.dupeSentinel(u8, kept_source, 0);
    var failure: lab.KeptFlow.ParseFailure = .{ .description = "" };
    var kept: lab.KeptFlow = lab.KeptFlow.decode(gpa, arena, terminated_source, bind_source, &failure) catch |err| {
        if (err == error.ParseZon) {
            log.warn("{s}/{s}: {s}", .{ run_folder, kept_name, failure.description });
        }
        return err;
    };
    errdefer kept.deinit(gpa);
    const networks_name: []const u8 = lab.RunFile.flow_networks.fileName();
    const most_network_bytes: usize = lab.RunFile.most_network_bytes;
    const networks_bytes: []u8 = try readRunFile(gpa, io, run_folder, networks_name, most_network_bytes) orelse
        return error.NoFlowFile;
    defer gpa.free(networks_bytes);
    try lab.LiveFlow(zn_mlp_lab).readNetworks(gpa, &kept, flow, networks_bytes);
    return kept;
}

/// THE SHOWN CHARACTER's GET-UPS AT RUNTIME (native): a run's kept flow - what its trainer wrote beside the flow
/// (`lab.KeptFlow`: `flow_kept.zon`, `flow_bind.bvh`) and the flow's own networks (`flow.znet`) - laid on the lab's
/// device over the kit at the lab's sizes (`lab.BodyGetUps`), and the SLOT a get-up is written into, past the dance
/// among the show's clips (`track.slotClipOf`), every show of the run given it. Once the character lies down, his own
/// lie is written into the slot and begun as his way, so that his reference lies with him while he settles
/// (`layDown`); once he lies still, the recipe's candidates are sampled from his own pose, baked on Geno and audited,
/// and the best written into the slot and begun as his way - from its first frame, his own pose, placed on his own
/// trajectory frame; once it has played - its rise and the hold after it - home, the dance, again: up, he dances;
/// still down, he lies with his reference again until he is still and another is sampled. Kept while the same run is
/// shown, policy after policy. Memory: with the `gpa` given to `open`, freed by `close`.
const LabGetUps = struct {
    pipe: z.Compute(zn_mlp_lab),
    kept: lab.KeptFlow,
    body_getups: lab.BodyGetUps(zn_mlp_lab),
    slot: dance.Clip,
    flow: lab.FlowReference,
    phase: Phase = .watching,
    counts: Counts = .{},
    /// What the last get-up came to, for the panel.
    said: z.Str(160),
    run_name_buffer: [256]u8,
    run_name_length: usize,

    /// Where the shown character stands with his get-ups.
    const Phase = union(enum) {
        /// Watched, at every frame, for lying down while home: his lie then becomes his reference (`layDown`).
        watching,
        /// His reference his own lie, held: once he lies still, a get-up is sampled from it (`give`).
        lying,
        /// After a get-up that was not given, until the show's physics steps pass the number held, his reference
        /// still his lie: then lying again, and sampled again once still.
        resting: u64,
        /// Following a given get-up, of the slot's frames the number held its own - the rest its last frame, held.
        rising: u32,
    };

    /// The get-ups since the run was shown: sampled, given, never risen, refused by the audit; and of those given,
    /// the ones whose character was up when it had played, and the ones he lay under still.
    const Counts = struct {
        sampled: u32 = 0,
        given: u32 = 0,
        not_risen: u32 = 0,
        refused: u32 = 0,
        risen: u32 = 0,
        still_down: u32 = 0,
    };

    /// The slot's place among the show's clips: past the dance.
    const slot_clip: usize = 1;
    /// After a get-up that was not given, the seconds before the same lie is sampled again.
    const retry_seconds: f32 = 1.0;

    fn runName(getups: *const LabGetUps) []const u8 {
        return getups.run_name_buffer[0..getups.run_name_length];
    }

    /// THE RUN's GET-UPS OPENED (`LabGetUps`): its kept flow read from `run_folder` - its two files and the flow's
    /// networks, laid out as the recipe's `flow` lays them (`lab.LiveFlow.readNetworks`) - the kit's pipe made on the
    /// lab's device (every kernel of the kit at the lab's sizes, each pipeline made as it is first run), the flow laid
    /// on it from its start, and the slot made, Geno's reference pose until a get-up is written. A run with no kept
    /// flow is `error.NoKeptFlow`: `geno_trainer --keep-flow` writes it. Memory: with `gpa`, freed by `close`.
    fn open(
        gpa: Allocator,
        io: Io,
        device: z.wgpu.DeviceHandle,
        queue: z.wgpu.QueueHandle,
        imported: *const rmj.Imported,
        run_folder: []const u8,
        flow: lab.FlowReference,
    ) !*LabGetUps {
        var kept: lab.KeptFlow = try readKeptFlow(gpa, io, run_folder, flow);
        errdefer kept.deinit(gpa);
        const getups: *LabGetUps = try gpa.create(LabGetUps);
        errdefer gpa.destroy(getups);
        // The whole struct first - the kept in its place before the sampler takes its address - then the pipe, the
        // sampler on it and the slot, each made where it lives.
        const folder_name: []const u8 = std.fs.path.basename(run_folder);
        const run_name_length: usize = @min(folder_name.len, @as(usize, 256));
        getups.* = .{
            .pipe = undefined,
            .kept = kept,
            .body_getups = undefined,
            .slot = undefined,
            .flow = flow,
            .said = .print("down: his lie his reference; still: the best of a few get-ups from it", .{}),
            .run_name_buffer = undefined,
            .run_name_length = run_name_length,
        };
        @memcpy(getups.run_name_buffer[0..run_name_length], folder_name[0..run_name_length]);
        const entries: [zn_mlp_lab.kernels.len]z.Compute(zn_mlp_lab).KernelWgsl = labKernelEntries();
        getups.pipe = try .initGpu(gpa, device, queue, &entries);
        errdefer getups.pipe.deinit();
        var layout: z.kit_mlp.KitLayout = .{};
        const body_getups: lab.BodyGetUps(zn_mlp_lab) =
            try .init(gpa, &getups.pipe, &layout, imported, &getups.kept, flow);
        getups.body_getups = body_getups;
        errdefer getups.body_getups.deinit(gpa);
        const frame_seconds: f32 = getups.kept.pose_statistics.frame_seconds;
        const slot_frames: usize = getups.body_getups.live_flow.frameCount();
        getups.slot = try track.slotClipOf(gpa, &imported.model, slot_frames, frame_seconds);
        return getups;
    }

    fn close(getups: *LabGetUps, gpa: Allocator) void {
        getups.slot.deinit();
        getups.body_getups.deinit(gpa);
        getups.pipe.deinit();
        getups.kept.deinit(gpa);
        gpa.destroy(getups);
    }

    /// THE GET-UPS FOR A SHOW JUST STARTED: watching again, the slot holding whatever it held - the new show begins
    /// home.
    fn beginShow(getups: *LabGetUps) void {
        getups.phase = .watching;
    }

    /// Whether the shown character lies STILL, by the recipe's bars (`lab.LiveGetUps.isStill`), as the trainer's live
    /// get-ups read a body.
    fn liesStill(getups: *const LabGetUps, fleet: *const track.Fleet) bool {
        const character: usize = 0;
        const velocities: []const f32 = fleet.data[character].joint_velocities;
        return getups.flow.live_getups.isStill(velocities);
    }

    /// Whether the shown character is on the slot's clip - his lie, or a get-up - as his way.
    fn isOnSlot(fleet: *const track.Fleet) bool {
        const character: usize = 0;
        return fleet.follows_way[character] and fleet.clip_of[character] == slot_clip;
    }

    /// THE SLOT BEGUN AS HIS WAY, whatever was just written into it - his lie or a get-up: the fleet's roots of the
    /// slot refreshed for its new frames, then the way begun from the slot's first frame, placed on his own trajectory
    /// frame, so that its first frame stands where he lies. The caller has checked that a way can begin now
    /// (`track.Fleet.canBeginWay`).
    fn beginSlotWay(fleet: *track.Fleet) void {
        const character: usize = 0;
        fleet.refreshClipRoots(slot_clip);
        const way: rbt.Way = .{
            .clip = slot_clip,
            .frame = 0,
            .trajectory = .ofFloorPose(fleet.characterTrajectory(character)),
        };
        fleet.beginWay(character, way);
    }

    /// HIS LIE AS HIS REFERENCE: his coordinates now written into every frame of the slot and begun as his way
    /// (`beginSlotWay`) - the tracker asked to lie as he lies, which it does still, where the dance standing over him
    /// would have it struggle on the floor and never lie still. The trainer's bodies lie under the ways' rule's lying
    /// frames for the same reason. False where no way can begin now - his reference blending.
    fn layDown(getups: *LabGetUps, fleet: *track.Fleet) bool {
        const character: usize = 0;
        if (!fleet.canBeginWay(character)) {
            return false;
        }
        const coordinates: []const f32 = fleet.data[character].joint_positions;
        const slot: *dance.Clip = &getups.slot;
        const nq: usize = slot.nq;
        for (0..slot.frame_count) |frame| {
            @memcpy(slot.targets[frame * nq ..][0..nq], coordinates);
        }
        @memset(slot.residual, 0);
        @memset(slot.residual_body, 0);
        beginSlotWay(fleet);
        return true;
    }

    /// Whether the shown character is DOWN as the ways' rule reads one: his head under its share of his home's head's
    /// height, home where its clock stands.
    fn isDown(fleet: *track.Fleet) bool {
        const character: usize = 0;
        fleet.homeReferenceAt(character);
        const head: usize = fleet.head orelse fleet.root;
        const home_head_height: f32 = fleet.home_reference.state.positions[head][2];
        const body: track.WayBody = track.wayBodyOf(fleet, character);
        const rule: track.WayRule = .{};
        return body.head_height < rule.down_share * home_head_height;
    }

    /// ONE FRAME OF THE GET-UPS, after the show's steps: watching, a body down at home laid on its own lie when the
    /// panel says so (`State.gives_getups`, `layDown`); lying, a still body given a get-up; resting, the time passed;
    /// rising, home once the get-up has played. A character that left the slot otherwise, in any phase but watching -
    /// his episode restarted, reset - is watched again first.
    fn update(
        getups: *LabGetUps,
        gpa: Allocator,
        show: *lab.PolicyShow,
        timestep: f32,
        gives_getups: bool,
    ) void {
        const fleet: *track.Fleet = show.fleet;
        const character: usize = 0;
        const is_watching: bool = getups.phase == .watching;
        if (!is_watching and !isOnSlot(fleet)) {
            getups.phase = .watching;
            return;
        }
        switch (getups.phase) {
            .watching => {
                const is_home: bool = !fleet.follows_way[character];
                if (!gives_getups or !is_home or !isDown(fleet)) {
                    return;
                }
                if (getups.layDown(fleet)) {
                    getups.phase = .lying;
                    getups.said = .print("down: his reference lies with him until he is still", .{});
                }
            },
            .lying => {
                if (!gives_getups or !getups.liesStill(fleet)) {
                    return;
                }
                getups.give(gpa, show, timestep);
            },
            .resting => |until_step| {
                if (show.exposure_steps >= until_step) {
                    getups.phase = .lying;
                }
            },
            .rising => |played_frames| {
                // Its last frame - or where a show that restarts no episode holds a clip's clock, a frame before the
                // slot's last (`robot_track.Fleet.clockStepped`), for a get-up as long as the slot.
                const held_frame: usize = getups.slot.frame_count - 2;
                const played_frame: usize = @min(@as(usize, played_frames) - 1, held_frame);
                const frame_now: usize = fleet.clipTimeOf(character).frame;
                if (frame_now < played_frame) {
                    return;
                }
                // Played: up, home - the dance; down, his new lie his reference until he lies still again.
                if (isDown(fleet)) {
                    getups.counts.still_down += 1;
                    getups.said = .print("the get-up played and he is still down: another once he lies still", .{});
                    getups.phase = if (getups.layDown(fleet)) .lying else .watching;
                    return;
                }
                fleet.returnHome(character);
                getups.phase = .watching;
                getups.counts.risen += 1;
                getups.said = .print("the get-up played and he is up: home, the dance", .{});
            },
        }
    }

    /// GET-UPS SAMPLED FOR THE SHOWN CHARACTER WHERE HE LIES (`lab.BodyGetUps.sample`, the recipe's candidates): the
    /// best given, written into the slot and begun as his way (`beginSlotWay`); none given - none rose, or the audit
    /// refused every one that rose - the lie sampled again a second later.
    fn give(
        getups: *LabGetUps,
        gpa: Allocator,
        show: *lab.PolicyShow,
        timestep: f32,
    ) void {
        const fleet: *track.Fleet = show.fleet;
        const character: usize = 0;
        const retry_steps: u64 = @ceil(retry_seconds / timestep);
        const rest: Phase = .{ .resting = show.exposure_steps + retry_steps };
        const candidate_count: u32 = getups.flow.live_getups.candidates;
        getups.counts.sampled += 1;
        const coordinates: []const f32 = fleet.data[character].joint_positions;
        const outcome: lab.BodyGetUps(zn_mlp_lab).Outcome =
            getups.body_getups.sample(gpa, &getups.pipe, coordinates) catch |err| {
                getups.said = .print("sampling a get-up failed: {s}", .{@errorName(err)});
                getups.phase = rest;
                return;
            };
        switch (outcome) {
            .given => |given| {
                var made: lab.GetUpClip = given.made;
                defer made.deinit();
                if (!fleet.canBeginWay(character)) {
                    getups.said = .print("a get-up made while his reference blends: another in a second", .{});
                    getups.phase = rest;
                    return;
                }
                track.writeSlotClip(&getups.slot, &made.clip);
                beginSlotWay(fleet);
                getups.phase = .{ .rising = @intCast(made.clip.frame_count) };
                getups.counts.given += 1;
                getups.said = .print("the best of {d} get-ups given: its head up at {d:.1} s, asked for {d:.1} s", .{
                    candidate_count,
                    given.rise_seconds,
                    given.asked_seconds,
                });
            },
            .not_risen => |asked_seconds| {
                getups.counts.not_risen += 1;
                getups.said = .print("none of {d} get-ups asked to rise in {d:.1} s rose: more in a second", .{
                    candidate_count,
                    asked_seconds,
                });
                getups.phase = rest;
            },
            .refused => |refusal| {
                getups.counts.refused += 1;
                getups.said = .print("every get-up that rose refused by the audit on Geno ({t}): more in a second", .{
                    refusal,
                });
                getups.phase = rest;
            },
        }
    }
};

// ---- Drawing ----

/// The meshes every geom is drawn with, scaled to its size.
const Meshes = struct {
    sphere: z.Mesh,
    cube: z.Mesh,
};

/// A point of the robot's world, where z is up, in the drawing's, where y is up: the quarter turn about x that
/// `zm.zUpToYUp` makes, (x, y, z) to (x, z, -y).
fn yUpOf(z_up_point: Vec) Vec {
    return vec(z_up_point[0], z_up_point[2], -z_up_point[1]);
}

/// A point of the drawing, where y is up, in the robot's world, where z is up: `yUpOf` undone, (x, y, z) to (x, -z, y).
fn zUpOf(y_up_point: Vec) Vec {
    return vec(y_up_point[0], -y_up_point[2], y_up_point[1]);
}

/// The ray from the camera through the pointer, in the robot's world (`z.getScreenToWorldRay`, then `zUpOf`).
fn pointerRay(f: *z.Frame, camera: Camera3D) Ray {
    const pointer: Vec2 = z.getMousePosition(f.input);
    const screen_width: f32 = @max(f.window.widthf(), 1);
    const screen_height: f32 = @max(f.window.heightf(), 1);
    const drawn_ray: Ray = z.getScreenToWorldRay(pointer, camera, screen_width, screen_height);
    const ray: Ray = .{
        .position = zUpOf(drawn_ray.position),
        .direction = zUpOf(drawn_ray.direction),
    };
    return ray;
}

/// How far along `ray` it meets a box turned by `rotation` about `centre`, `half_extent` each way - in the box's own
/// frame, where it is an axis-aligned box (`z.getRayCollisionBox`) and the ray keeps its lengths - or null when it
/// meets none in front of it.
fn rayDistanceToBox(ray: Ray, centre: Vec, rotation: Quat, half_extent: Vec) ?f32 {
    const turned_back: Quat = conjugate(rotation);
    const local_ray: Ray = .{
        .position = rotate(turned_back, ray.position - centre),
        .direction = rotate(turned_back, ray.direction),
    };
    const box: z.BoundingBox = .{ .min = -half_extent, .max = half_extent };
    const collision: RayCollision = z.getRayCollisionBox(local_ray, box);
    const in_front: bool = collision.hit and collision.distance > 0;
    return if (in_front) collision.distance else null;
}

/// How far along `ray` it first meets geom `geom` of the robot in `data` - a sphere, a box or a capsule, as
/// `drawRobot` draws them - or null when it meets none in front of it.
fn rayDistanceToGeom(
    model: *const rbt.Model,
    data: *const rbt.Data,
    geom: usize,
    ray: Ray,
) ?f32 {
    const body: u32 = model.geom_body[geom];
    const body_rotation: Quat = data.body_orientations[body];
    const centre: Vec = data.body_positions[body] + rotate(body_rotation, model.geom_local_position[geom]);
    const geom_rotation: Quat = qmul(body_rotation, model.geom_local_rotation[geom]);
    switch (model.geom_shape[geom]) {
        .sphere => |sphere| {
            const collision: RayCollision = z.getRayCollisionSphere(ray, centre, sphere.radius);
            const in_front: bool = collision.hit and collision.distance > 0;
            return if (in_front) collision.distance else null;
        },
        .box => |box| return rayDistanceToBox(ray, centre, geom_rotation, box.half_extent),
        .capsule => |capsule| {
            // The capsule runs along its geom's local y (`drawRobot`).
            const half_axis: Vec = rotate(geom_rotation, vec(0, capsule.half_height, 0));
            const collision: RayCollision =
                z.getRayCollisionCapsule(ray, centre - half_axis, centre + half_axis, capsule.radius);
            return if (collision.hit) collision.distance else null;
        },
        else => return null,
    }
}

/// THE CHARACTER's BODY UNDER THE POINTER: of every geom of the robot in `data` - the world's own left out - the one
/// `ray` meets first, its body and the point met; null when the ray passes him by.
fn pickCharacter(model: *const rbt.Model, data: *const rbt.Data, ray: Ray) ?Pick {
    const world_body: u32 = 0;
    var nearest: ?Pick = null;
    for (0..model.geom_count) |geom| {
        const body: u32 = model.geom_body[geom];
        if (body == world_body) {
            continue;
        }
        const distance: f32 = rayDistanceToGeom(model, data, geom, ray) orelse continue;
        const is_nearer: bool = if (nearest) |found| distance < found.distance else true;
        if (!is_nearer) {
            continue;
        }
        nearest = .{
            .body = body,
            .point = ray.position + ray.direction * splat(distance),
            .distance = distance,
        };
    }
    return nearest;
}

/// Where `ray` meets the hand's plane (`Hold`), or null when it runs along it.
fn holdPlaneTarget(ray: Ray, hold: Hold) ?Vec {
    const facing: f32 = dot3(ray.direction, hold.plane_normal);
    const least_facing: f32 = 1.0e-4;
    if (@abs(facing) < least_facing) {
        return null;
    }
    const distance: f32 = dot3(hold.plane_point - ray.position, hold.plane_normal) / facing;
    return ray.position + ray.direction * splat(distance);
}

/// The robot in `data`, every geom at its body's place, tinted `tint`.
fn drawRobot(
    gl: *z.WgpuGl,
    model: *const rbt.Model,
    meshes: *Meshes,
    transform: *[1]Mat,
    data: *const rbt.Data,
    tint: Color,
) void {
    const to_y_up: Mat = zm.zUpToYUp();
    for (0..model.geom_count) |geom| {
        const body: u32 = model.geom_body[geom];
        const body_position: Vec = data.body_positions[body];
        const body_rotation: Quat = data.body_orientations[body];
        // The geom in the world: its offset from its body, turned with the body; its rotation, after the body's.
        const offset_in_world: Vec = zm.rotate(body_rotation, model.geom_local_position[geom]);
        const world_position: Vec = body_position + offset_in_world;
        const world_quaternion: Quat = qmul(body_rotation, model.geom_local_rotation[geom]);
        const world_rotation: Mat = quatToMat(world_quaternion);
        // The same place in the drawing, where y is up.
        const world_translation: Mat = translation(world_position[0], world_position[1], world_position[2]);
        const translation_drawn: Mat = mulMat(to_y_up, world_translation);
        const place: Mat = mulMat(translation_drawn, world_rotation);
        switch (model.geom_shape[geom]) {
            .sphere => |sphere| {
                const radius: f32 = sphere.radius;
                transform[0] = mulMat(place, scaling(radius, radius, radius));
                z.drawMeshInstanced(gl, &meshes.sphere, transform, tint);
            },
            .box => |box| {
                const size: Vec = box.half_extent * splat(2.0);
                transform[0] = mulMat(place, scaling(size[0], size[1], size[2]));
                z.drawMeshInstanced(gl, &meshes.cube, transform, tint);
            },
            .capsule => |capsule| {
                // A capsule is its cylinder part AND a hemisphere of its radius at each end: Geno's spine is mostly
                // caps (`Spine3`: radius 0.13, a cylinder part 0.09 long), so the cylinder alone draws a flat disk.
                // zimr's capsule runs along its geom's LOCAL Y (`GeomShape`); its two segment ends, in the world
                // where z is up, then in the drawing where y is up.
                const half_axis_local: Vec = vec(0, capsule.half_height, 0);
                const half_axis_z_up: Vec = zm.rotate(world_quaternion, half_axis_local);
                const half_axis_drawn: Vec = yUpOf(half_axis_z_up);
                const centre_drawn: Vec = yUpOf(world_position);
                const segment_start: Vec = centre_drawn - half_axis_drawn;
                const segment_end: Vec = centre_drawn + half_axis_drawn;
                const capsule_slices: i32 = 12;
                const capsule_rings: i32 = 6;
                z.drawCapsule(gl, segment_start, segment_end, capsule.radius, capsule_slices, capsule_rings, tint);
            },
            else => {},
        }
    }
}

/// WHAT HIS BODY SPENDS, over about the last second (`drawEffort`): watts for each kilogram of him, and the means of
/// his joints' torques' squares, in (N m)^2, and of their accelerations', in (rad/s^2)^2.
const SpentLately = struct {
    watts: f32 = 0,
    torque_square: f32 = 0,
    acceleration_square: f32 = 0,

    /// The decision that the show's character has just taken, counted in. What is older than a second is worth less
    /// than a quarter.
    fn see(lately: *SpentLately, fleet: *const track.Fleet) void {
        const spent: track.Fleet.Spent = fleet.spentBy(0);
        const seconds: f32 = _f32(fleet.options.decide_every) * fleet.m.opt.timestep;
        const now: SpentLately = .{
            .watts = spent.work / seconds,
            .torque_square = spent.torque_square,
            .acceleration_square = spent.acceleration_square,
        };
        inline for (@typeInfo(SpentLately).@"struct".field_names) |name| {
            const halvings_a_second: f32 = 2;
            const before: f32 = @field(lately, name);
            @field(lately, name) = lerpOverTime(before, @field(now, name), halvings_a_second, seconds);
        }
    }
};

/// Steps the show through the physics steps its clock gives the frame (`ppo_track.ShowClock`): real time at any frame
/// rate and never faster, and slow motion rather than longer steps on a device that cannot keep up.
fn stepShowForFrame(
    show: *lab.PolicyShow,
    policy: *const lab.GenoPolicy,
    clock: *ppo_track.ShowClock,
    timestep: f32,
    dt: f32,
) void {
    const steps_to_take: u32 = clock.stepsForFrame(dt, timestep);
    for (0..steps_to_take) |_| {
        show.step(policy);
    }
}

/// The floor's slab: the unit cube's center half its thickness below the top, then the cube stretched to the slab.
fn drawFloor(
    gl: *z.WgpuGl,
    cube: *z.Mesh,
    transform: *[1]Mat,
    floor: Floor,
    tint: Color,
) void {
    const center_height: f32 = floor.top - 0.5 * floor.thickness;
    const center: Mat = mulMat(zm.zUpToYUp(), translation(0, 0, center_height));
    transform[0] = mulMat(center, scaling(floor.side, floor.side, floor.thickness));
    z.drawMeshInstanced(gl, cube, transform, tint);
}

// ---- The app ----

/// The get-ups' state where there are get-ups (`LabGetUps`): none on a page, which has no run folders.
const LabGetUpsOnHost = if (is_browser) void else LabGetUps;

/// The most bytes of what the lab says it did (`tell`): a sentence, with a folder's name in it - on Windows, up to 255
/// letters of three bytes.
const status_capacity: usize = 160 + 3 * 255;

const State = struct {
    gpa: Allocator,
    font: z.Font,
    ui_host: z.UiHost,
    cam: z.OrbitCamera,
    meshes: Meshes,
    transform: [1]Mat,
    document: codecs.xml.Document,
    robot: mjcf.Robot,
    imported: rmj.Imported,
    clip: dance.Clip,
    /// The reference pose, posed from the clip at the shown character's frame.
    ghost: rbt.Data,
    /// The DynaFlow+ show's character as drawn: his pose between its last two decisions
    /// (`lab.ChunkShow.drawnPoseInto`), posed each frame.
    drawn: rbt.Data,
    runs_folder_buffer: [1024]u8,
    runs_folder_length: usize,
    runs: []native_os.FolderEntry,
    /// One per run of `runs`, in its order.
    watches: []RunWatch,
    curves_refresh: CurvesRefresh,
    curve_plot: CurvePlot,
    /// Seconds since the runs were last read (`readRunWatch`).
    since_runs_read_seconds: f32,
    selected_run: ?usize,
    shown: ?ShownRun,
    status: z.Str(status_capacity),
    look: Look,
    floor: Floor,
    new_run: NewRunForm,
    started: [StartedTrainer.most]StartedTrainer,
    /// The camera's orbit (`labOrbitOptions`), and how it follows the character.
    orbit_options: z.OrbitOptions,
    camera_follow: CameraFollow,
    /// A hand on the character, while the pointer holds one of his bodies (`updateHold`); null otherwise.
    hold: ?Hold,
    /// Scratch for a hand's mass (`rbt.pointMass`): a point's Jacobian and a column, a dof's each.
    hold_jacobian: []Vec,
    hold_column: []f32,
    /// Whether an episode that ends restarts the character at once - the show's fleet told at every frame
    /// (`robot_track.Fleet.Options.restarts_episodes`) - or only on "reset" and the space bar.
    resets_automatically: bool,
    /// Whether the shown run's newest policy takes the shown one's place as soon as its trainer saves it
    /// (`followNewestPolicy`): training watched as it happens.
    follows_newest_policy: bool,
    /// The frame's device and queue, kept at the start: what the kit the get-ups are sampled on runs on (`LabGetUps`).
    device: z.wgpu.DeviceHandle,
    queue: z.wgpu.QueueHandle,
    /// THE SHOWN RUN's GET-UPS AT RUNTIME (`LabGetUps`, native): opened with the run, kept while it is shown - policy
    /// after policy - and null for a run without a kept flow, `getups_absent` saying why; always null on a page.
    getups: ?*LabGetUpsOnHost,
    getups_absent: z.Str(160),
    /// Whether a lie down and still is given a get-up (`LabGetUps.update`).
    gives_getups: bool,
    /// THE NIGHTS' DYNAFLOW+ POLICIES PLAYED (this file's head): their players, read from the page's own files - a
    /// run's from its folder, null until one is chosen - the one playing (`PolicyChoice`), and a show of it - the
    /// character shown while no older run is (always, on a page) - in `chunk_arena`, on the heap so that the arena
    /// stays where its allocator points; null where it could not start, the status saying why.
    players: EnumArray(PolicyChoice, ?dynaflow_trainer.Player),
    policy: PolicyChoice,
    /// Which of the page's own does as he is asked (`askedPolicy`): one of `asked_policies`.
    page_policy: PolicyChoice,
    /// The land he goes over (`ChunkMode.goesOverSteps`), and how high its steps are to be when he next begins.
    steps: Steps,
    step_height: StepHeight,
    /// Whether the helping force is on where he follows a motion (`game_help`).
    is_helped: bool,
    /// Whether motion matching goes only as its feet can push it, and by how much of its weight it is pushed from
    /// outside for each m/s that it still misses (`motion_matching.BalanceSettings`). Who follows it is pushed so too.
    keeps_balance: bool,
    push_per_speed: f32,
    spent_lately: SpentLately,
    /// The folder of the run whose policy `PolicyChoice.run` is (`pathIn`), and the round it was saved at.
    run_policy_folder: z.Str(path_capacity),
    run_policy_round: u64,
    chunk_arena: *ArenaAllocator,
    chunk_show: ?lab.ChunkShow,
    chunk_timing: ChunkTiming,
    /// What the show plays (`ChunkMode`), and the seed its noises are drawn from - another one each "new noise".
    chunk_mode: ChunkMode,
    chunk_seed: u32,
    /// Who makes his motion (`MotionMaker`), read the first time a way that plays one is chosen, and that way while it
    /// waits for him; and whether an imaginer's file lies beside the runs listed (native).
    motion_maker: ?*MotionMaker,
    pending_mode: ?PendingMode,
    has_imaginer: bool,
    /// WHILE HE DOES AS ASKED (`ChunkMode.isAsked`): what while nobody sends him anywhere, one of `idle_actions`;
    /// whether he faces the camera's way as he goes, whichever way that is; and the thumb that sends him, while one is
    /// down (`Thumb`).
    idle_action: CharacterInput.Action,
    faces_away: bool,
    thumb: ?Thumb,
    /// Whether the panel shows what is seldom touched ("more").
    shows_more: bool,
    /// THE POLICY ON ITS OWN (`ChunkMode.steer`): how much of the noise he moves from - less is steadier, more is freer
    /// - and how many looks he takes before he plays: one, as he rehearsed, is the steadiest.
    noise_share: f32,
    looks: u32,
    /// Whether tracking gets up after a fall (`lab.ChunkShow.Episodes.rises`) rather than ending its episode there.
    rises_when_down: bool,
    /// THE PUSH (this file's head, `pushShownCharacter`): its speed in m/s, whether its direction is drawn at random
    /// rather than the camera's line of sight, a push the panel asked for - given once the frame's camera is known -
    /// and the draws of its directions.
    push_speed: f32,
    push_at_random: bool,
    push_asked: bool,
    push_draws: Random.DefaultPrng,
};

fn runsFolderOf(s: *const State) []const u8 {
    return s.runs_folder_buffer[0..s.runs_folder_length];
}

/// The run of the list that is shown, or whose policy moves him; null where there is none.
fn chosenRun(s: *const State) ?usize {
    if (s.shown) |*shown| {
        return runIndexNamed(s.runs, shown.name());
    }
    const run_folder: []const u8 = s.run_policy_folder.slice();
    const is_listed: bool = s.policy == .run and eql(u8, dirname(run_folder) orelse "", runsFolderOf(s));
    return if (is_listed) runIndexNamed(s.runs, basename(run_folder)) else null;
}

/// Says what the lab just did, or why it could not: on the panel's status line, and as a line on the console the
/// lab was started from.
fn tell(
    s: *State,
    comptime level: std.log.Level,
    comptime format: []const u8,
    arguments: anytype,
) void {
    s.status = .print(format, arguments);
    switch (level) {
        .err => log.err(format, arguments),
        .warn => log.warn(format, arguments),
        .info, .debug => log.info(format, arguments),
    }
}

/// Reads every watched run again (`readRunWatch`).
fn readRuns(s: *State, io: Io) void {
    const physics_steps_per_second: f32 = 1.0 / s.imported.model.opt.timestep;
    for (s.runs, s.watches) |run, *watch| {
        var path_buffer: [1200]u8 = undefined;
        const run_folder: []const u8 = pathIn(runsFolderOf(s), run.name, &path_buffer) orelse continue;
        readRunWatch(s.gpa, io, run_folder, physics_steps_per_second, s.curve_plot, watch) catch |err| {
            s.status = .print("{s}: {s}", .{ run.name, @errorName(err) });
        };
    }
    s.since_runs_read_seconds = 0;
}

/// The imaginer's file beside the runs listed (`imaginer_file_name`), its path written into `buffer`.
fn imaginerPath(s: *const State, buffer: []u8) ?[]const u8 {
    return pathIn(runsFolderOf(s), imaginer_file_name, buffer);
}

/// The run folders listed again from the runs folder; the run shown, or whose policy is steered, found again in the new
/// list, by name - or no run selected, when its folder has gone.
fn refreshRuns(s: *State, io: Io) void {
    for (s.watches) |*watch| {
        watch.deinit(s.gpa);
    }
    s.gpa.free(s.watches);
    s.watches = &.{};
    native_os.freeFolderEntries(s.gpa, s.runs);
    s.runs = &.{};
    s.runs = listRuns(s.gpa, io, runsFolderOf(s)) catch |err| list: {
        tell(s, .err, "cannot list the runs: {s}", .{@errorName(err)});
        break :list &.{};
    };
    var path_buffer: [path_capacity]u8 = undefined;
    const imaginer_path: ?[]const u8 = imaginerPath(s, &path_buffer);
    s.has_imaginer = if (imaginer_path) |path| native_os.fileExists(io, path) else false;
    log.info("{d} runs in {s}", .{ s.runs.len, runsFolderOf(s) });
    s.watches = s.gpa.alloc(RunWatch, s.runs.len) catch &.{};
    for (s.watches) |*watch| {
        watch.* = .{};
    }
    readRuns(s, io);
    s.selected_run = chosenRun(s);
}

// ---- Starting and stopping runs ----

/// Opens the new training's form: its parameters the shown run's - so trying a variation of a run is changing one
/// field - or the defaults when no run is shown, and a name no run has.
fn openNewRunForm(s: *State) void {
    const form: *NewRunForm = &s.new_run;
    // From the run shown, whichever learner it trained - its learner, settings and controls - or from the defaults.
    form.run = if (s.shown) |*shown| shown.parameters else .{};
    const name: []const u8 = freeRunName(s.runs, form.run.learner, form.run.task.motion, &form.name_buffer);
    form.name_length = name.len;
    form.is_name_typed = false;
    form.is_open = true;
    const source: []const u8 = if (s.shown) |*shown| shown.name() else "the defaults";
    log.info("new training: parameters from {s}, named {s}", .{ source, name });
}

/// Why the form's run cannot start, or null when it can: a name unfit for a folder or already a run's, a learner the
/// trainer does not train yet, or a parameter it would refuse (`GenoRun.problem`).
fn newRunProblem(form: *const NewRunForm, runs: []const native_os.FolderEntry) ?[]const u8 {
    const name: []const u8 = form.name();
    if (!isRunNameFit(name)) {
        return "name: letters, digits, - and _ only";
    }
    const is_taken: bool = runIndexNamed(runs, name) != null;
    if (is_taken) {
        return "name: a run of that name exists";
    }
    if (!form.run.learner.isTrainable()) {
        return "learner: not in the trainer yet";
    }
    return form.run.problem();
}

/// A slot of `started` free for another trainer: one never used, or whose trainer has ended. Null when every slot's
/// trainer still runs.
fn freeStartedSlot(started: []StartedTrainer) ?*StartedTrainer {
    for (started) |*slot| {
        if (!slot.isRunning()) {
            return slot;
        }
    }
    return null;
}

/// Whether a trainer this lab started still runs on the run in `run_folder`.
fn isTrainerRunningOn(started: []const StartedTrainer, run_folder: []const u8) bool {
    for (started) |*slot| {
        const is_on_this_run: bool = eql(u8, slot.run_folder.slice(), run_folder);
        if (is_on_this_run and slot.isRunning()) {
            return true;
        }
    }
    return false;
}

/// What a trainer needs to start: a slot of `State.started` to watch it in, and the trainer's executable.
const TrainerLaunch = struct {
    slot: *StartedTrainer,
    trainer_path: []const u8,
};

/// A free slot and the trainer beside the lab, its path written into `path_buffer`. Null, after saying why, when
/// every slot's trainer still runs or no trainer is there - found out before a run's folder is touched, so that a run
/// whose trainer cannot start leaves nothing behind.
fn trainerLaunch(s: *State, io: Io, path_buffer: []u8) ?TrainerLaunch {
    const slot: *StartedTrainer = freeStartedSlot(&s.started) orelse {
        tell(s, .warn, "{d} trainers already run: stop one first", .{StartedTrainer.most});
        return null;
    };
    const trainer_path: []const u8 = trainerPath(io, path_buffer) orelse {
        tell(s, .err, "cannot find the lab's own folder", .{});
        return null;
    };
    if (!native_os.fileExists(io, trainer_path)) {
        tell(s, .err, "no trainer beside the lab: see the console", .{});
        log.err("no trainer at {s}: build it with `zig build geno-lab -Dplatform=windows`", .{trainer_path});
        return null;
    }
    const launch: TrainerLaunch = .{ .slot = slot, .trainer_path = trainer_path };
    return launch;
}

/// Starts the trainer on the run in `folder`, watched in the launch's slot: `--run=<folder>`, as the trainer takes its
/// run (`tools/geno_trainer.zig`).
fn startTrainer(io: Io, launch: TrainerLaunch, folder: []const u8) void {
    var run_argument_buffer: [1300]u8 = undefined;
    const run_argument: []const u8 = bufPrint(&run_argument_buffer, "--run={s}", .{folder}) catch return;
    const argv: [2][]const u8 = .{ launch.trainer_path, run_argument };
    launch.slot.run_folder = .print("{s}", .{folder});
    launch.slot.told_state = .idle;
    log.info("{s}: starting {s} {s}", .{ launch.slot.runName(), launch.trainer_path, run_argument });
    launch.slot.program.start(io, &argv);
}

/// Starts the form's run: its folder made, its `run.zon` written, and the trainer beside the lab started on it
/// (`startTrainer`). Each step is told on the console; a step that fails stops there, saying why.
fn startRun(s: *State, io: Io) void {
    const name: []const u8 = s.new_run.name();
    var trainer_path_buffer: [1200]u8 = undefined;
    const launch: TrainerLaunch = trainerLaunch(s, io, &trainer_path_buffer) orelse return;
    var folder_buffer: [1200]u8 = undefined;
    const folder: []const u8 = pathIn(runsFolderOf(s), name, &folder_buffer) orelse return;
    native_os.makeFolder(io, folder) catch |err| {
        tell(s, .err, "{s}: cannot make its folder: {s}", .{ name, @errorName(err) });
        return;
    };
    log.info("{s}: made {s}", .{ name, folder });

    // The parameters, written as the trainer will read them: the form's run, which names its learner.
    var text: Io.Writer.Allocating = .init(s.gpa);
    defer text.deinit();
    const new_run: lab.GenoRun = s.new_run.run;
    new_run.write(&text.writer) catch {
        tell(s, .err, "{s}: out of memory writing run.zon", .{name});
        return;
    };
    text.writer.writeAll("\n") catch {
        tell(s, .err, "{s}: out of memory writing run.zon", .{name});
        return;
    };
    var run_file_buffer: [1300]u8 = undefined;
    const run_file_name: []const u8 = lab.RunFile.parameters.fileName();
    const run_file_path: []const u8 = pathIn(folder, run_file_name, &run_file_buffer) orelse return;
    native_os.writeWhole(s.gpa, io, run_file_path, text.written()) catch |err| {
        tell(s, .err, "{s}: cannot write run.zon: {s}", .{ name, @errorName(err) });
        return;
    };
    log.info("{s}: wrote {s}:\n{s}", .{ name, run_file_path, text.written() });

    startTrainer(io, launch, folder);
    s.new_run.is_open = false;
    // The new folder joins the list at once; its line fills in once the trainer writes its first status.
    refreshRuns(s, io);
}

/// Whether the run in `run_folder`, watched in `watch`, can have its trainer started again: its status says it ended -
/// stopped, or finished - or says it trains from a trainer gone silent (`RunWatch.isSilent`, taken to have died), and
/// no trainer this lab started runs on it, which covers the seconds before a resumed trainer writes its first status.
/// A run with no status yet is never resumable: its trainer may still be starting.
fn isRunResumable(
    watch: *const RunWatch,
    started: []const StartedTrainer,
    run_folder: []const u8,
    now_seconds: i64,
) bool {
    const status: lab.RunStatus = watch.status orelse return false;
    const has_ended: bool = status.state == .stopped or status.state == .finished;
    const has_ended_or_gone_silent: bool = has_ended or watch.isSilent(now_seconds);
    return has_ended_or_gone_silent and !isTrainerRunningOn(started, run_folder);
}

/// Starts the trainer again on the run named `name` (`isRunResumable`), on its folder as it stands: the trainer
/// carries on from the folder's weights, log and judgements (`tools/geno_trainer.zig`), under its `run.zon` - which the
/// lab leaves alone, so a limit raised there by hand holds. Weights that no longer fit the run are the trainer's to
/// refuse, and it then leaves the folder untouched.
fn resumeRun(s: *State, io: Io, name: []const u8) void {
    var trainer_path_buffer: [1200]u8 = undefined;
    const launch: TrainerLaunch = trainerLaunch(s, io, &trainer_path_buffer) orelse return;
    var folder_buffer: [1200]u8 = undefined;
    const folder: []const u8 = pathIn(runsFolderOf(s), name, &folder_buffer) orelse return;
    startTrainer(io, launch, folder);
    tell(s, .info, "{s}: resuming - its trainer carries on from its weights", .{name});
}

/// Asks the run named `name` to stop: its `stop` file written, which the trainer reads after its batch - it saves
/// its weights, log and status, and exits.
fn requestStop(s: *State, io: Io, name: []const u8) void {
    var folder_buffer: [1200]u8 = undefined;
    const folder: []const u8 = pathIn(runsFolderOf(s), name, &folder_buffer) orelse return;
    var stop_buffer: [1300]u8 = undefined;
    const stop_file_name: []const u8 = lab.RunFile.stop.fileName();
    const stop_path: []const u8 = pathIn(folder, stop_file_name, &stop_buffer) orelse return;
    native_os.writeWhole(s.gpa, io, stop_path, "") catch |err| {
        tell(s, .err, "{s}: cannot write its stop file: {s}", .{ name, @errorName(err) });
        return;
    };
    tell(s, .info, "{s}: asked to stop - it saves, then exits", .{name});
}

/// What a trainer's end means, from its exit code (`lab.TrainerExit`).
fn trainerEndMeaning(exit_code: u32) []const u8 {
    const exit: lab.TrainerExit = lab.TrainerExit.fromCode(exit_code) orelse return "ended from outside";
    return switch (exit) {
        .finished => "finished or stopped, everything saved",
        .refused => "refused the run - its reason is above",
        .failed => "failed - its reason is above",
        .kernels_differ => "refused the run: this device's kernels differ from their CPU twin - above",
        .digits_apart => "compared two runs, and their numbers are apart - the first apart is above",
    };
}

/// Tells the console each change of a started trainer's state: running, ended and how, or not started at all.
fn watchStartedTrainers(s: *State) void {
    for (&s.started) |*started| {
        const state: native_os.ChildState = started.program.currentState();
        if (state == started.told_state) {
            continue;
        }
        started.told_state = state;
        const name: []const u8 = started.runName();
        const exit_code: u32 = started.program.exit_code;
        switch (state) {
            .idle => {},
            .running => log.info("{s}: trainer running, process {d}", .{ name, started.program.process_id }),
            .closed, .failed => {
                const level_is_error: bool = state == .failed;
                const meaning: []const u8 = trainerEndMeaning(exit_code);
                if (level_is_error) {
                    tell(s, .err, "{s}: trainer exit {d}: {s}", .{ name, exit_code, meaning });
                } else {
                    tell(s, .info, "{s}: trainer exit {d}: {s}", .{ name, exit_code, meaning });
                }
            },
            .not_started => tell(s, .err, "{s}: the trainer did not start", .{name}),
        }
    }
}

/// The new training's form, while it is open: the run's name, the learner (a choice of three, each with a line on
/// what it is), that learner's settings, the task and the controls (`ui.editStruct`), what stops it from starting, and
/// start, defaults and cancel.
fn drawNewRunWindow(s: *State, u: ui.Ui, io: Io) void {
    const form: *NewRunForm = &s.new_run;
    if (!form.is_open) {
        return;
    }
    const window_options: ui.WindowOpts = .{ .initial_pos = .{ 392, 4 }, .initial_size = .{ 420, 520 } };
    const window: ui.WindowHandle = u.window("new training", window_options) orelse return;
    defer window.close();
    const is_name_edited: bool = u.inputText("name", &form.name_buffer, &form.name_length, .{});
    if (is_name_edited) {
        form.is_name_typed = true;
    }
    // The learner first - each with its own settings, so choosing one starts it from its defaults - then that
    // learner's settings, the task and the run's controls.
    const learner_choices = [_]lab.GenoLearner{ .{ .ppo = .{} }, .{ .supertrack = .{} }, .{ .efficient_tdmpc = .{} } };
    var chosen_index: i32 = 0;
    for (learner_choices, 0..) |choice, choice_index| {
        const is_chosen: bool = std.meta.activeTag(form.run.learner) == std.meta.activeTag(choice);
        if (is_chosen) {
            chosen_index = @intCast(choice_index);
        }
    }
    const index_before: i32 = chosen_index;
    for (learner_choices, 0..) |choice, choice_index| {
        _ = u.radioButton(@tagName(choice), &chosen_index, @intCast(choice_index));
        u.sameLine(.{});
    }
    u.newLine();
    const is_another_learner_chosen: bool = chosen_index != index_before;
    if (is_another_learner_chosen) {
        const chosen_slot: usize = @intCast(chosen_index);
        form.run.learner = learner_choices[chosen_slot];
    }
    u.textWrapped("{s}", .{form.run.learner.summary()});
    switch (form.run.learner) {
        .ppo => |*settings| _ = u.editStruct(settings),
        .supertrack => |*settings| _ = u.editStruct(settings),
        .efficient_tdmpc => |*settings| _ = u.editStruct(settings),
    }
    const is_task_changed: bool = u.editStruct(&form.run.task);
    _ = u.editStruct(&form.run.controls);
    // A generated name follows the learner and the motion - `ppo-dance-1` becomes `supertrack-dance-1` - and a typed
    // one is kept.
    const is_generated_name_stale: bool = !form.is_name_typed and (is_another_learner_chosen or is_task_changed);
    if (is_generated_name_stale) {
        const name: []const u8 = freeRunName(s.runs, form.run.learner, form.run.task.motion, &form.name_buffer);
        form.name_length = name.len;
    }
    const problem: ?[]const u8 = newRunProblem(form, s.runs);
    if (problem) |why| {
        u.textColored(s.look.problem, "{s}", .{why});
    }
    if (u.button("start", .{})) {
        if (problem) |why| {
            tell(s, .warn, "not started: {s}", .{why});
        } else {
            startRun(s, io);
        }
    }
    u.sameLine(.{});
    if (u.button("defaults", .{})) {
        form.run = .{};
        if (!form.is_name_typed) {
            const name: []const u8 = freeRunName(s.runs, form.run.learner, form.run.task.motion, &form.name_buffer);
            form.name_length = name.len;
        }
    }
    u.sameLine(.{});
    if (u.button("cancel", .{})) {
        form.is_open = false;
    }
}

// ---- The character steered ----

/// The player of the policy that plays (`State.policy`).
fn playerOf(s: *const State) *const dynaflow_trainer.Player {
    return if (s.players.getPtrConst(s.policy).*) |*player| player else unreachable;
}

/// What the panel calls the policy that plays.
fn policyLabel(s: *const State) []const u8 {
    return switch (s.policy) {
        .ground => ground_policy_label,
        .one => input_policy_label,
        .control => "N15-1",
        .run => basename(s.run_policy_folder.slice()),
    };
}

/// Whether `player`'s policy hears what he is asked at all: the fifteenth night's control does not.
fn hearsWhatIsAsked(player: *const dynaflow_trainer.Player) bool {
    return player.readsInput() or player.readsOrders();
}

/// The policy that does as he is asked: the run's that is playing, where it hears it; else the page's own.
fn askedPolicy(s: *const State) PolicyChoice {
    const plays_run: bool = s.policy == .run and hearsWhatIsAsked(playerOf(s));
    return if (plays_run) .run else s.page_policy;
}

/// Whether whoever moves him takes all of what he is asked - lying down, which way to face: motion matching, an
/// imaginer, or a policy that reads the input.
fn takesWholeInput(s: *const State) bool {
    return s.chunk_mode.playsMotions() or playerOf(s).readsInput();
}

/// Whether whoever moves him can do `action`: motion matching lies only as its captures do (`MotionMaker.plays`), and a
/// policy that reads orders does not lie down.
fn canBeAsked(s: *const State, action: CharacterInput.Action) bool {
    if (s.chunk_mode.playsMotions()) {
        const maker: *const MotionMaker = s.motion_maker orelse return !action.isLie();
        return maker.plays(action);
    }
    return takesWholeInput(s) or !action.isLie();
}

/// How the show's actor plays its mode (`ChunkMode`), from the show's seed.
fn chunkSettings(s: *const State) dynaflow_learner.ActorSettings {
    const player: *const dynaflow_trainer.Player = playerOf(s);
    var settings: dynaflow_learner.ActorSettings = switch (s.chunk_mode) {
        // Obeying, the show itself makes them its own (`lab.ChunkShow.obey`): from noise, on what its user asks.
        // Alone, a motion asks no policy.
        .matched, .imagined, .steer, .track => player.trackingSettings(),
        .follow, .follow_imagined => lab.ChunkShow.followingSettings(player),
        .free, .get_up => player.generationSettings(dynaflow.no_site),
    };
    settings.seed = s.chunk_seed;
    return settings;
}

/// WHERE A GET-UP STARTS (`ChunkMode.get_up`): one limp fall from a standing frame of the dance - shoved, tumbled and
/// left limp, kept in `player`'s boxes (`robot_dynaflow_trainer.limpFallsClip`, the get-up probe's own), its draws
/// moved by the show's seed - its clip in `arena`, the start at its rest.
fn limpFallStart(
    s: *State,
    arena: Allocator,
    player: *const dynaflow_trainer.Player,
    base: track.Fleet.Options,
) !ShowStart {
    var probe: dynaflow_trainer.GetUpProbe = dynaflow_trainer.getup_probe;
    probe.fall_seed +%= s.chunk_seed;
    const options: track.Fleet.Options = dynaflow_trainer.getUpOptionsOf(player.fleetOptions(base));
    const model: *rbt.Model = &s.imported.model;
    const one_fall: usize = 1;
    const boxes: []const ?rbt.RotationBox = player.boxes;
    const made: ?dynaflow_trainer.LimpFalls =
        try dynaflow_trainer.limpFallsClip(s.gpa, arena, model, &s.clip, options, probe, boxes, one_fall);
    const falls: dynaflow_trainer.LimpFalls = made orelse return error.NoLimpFall;
    const clip: *dance.Clip = try arena.create(dance.Clip);
    clip.* = falls.clip;
    const start: ShowStart = .{ .clip = clip, .frame = falls.starts[0], .episodes = .get_up };
    return start;
}

/// The DynaFlow+ show ended, if one plays, and its arena emptied: what it borrows - its player - may go.
fn endChunkShow(s: *State) void {
    if (s.chunk_show) |*show| {
        show.end();
        s.chunk_show = null;
    }
    _ = s.chunk_arena.reset(.free_all);
}

/// THE FORCES ON WHO FOLLOWS, as the panel has them: held to his leader (`game_help`), and pushed as a leader is who
/// keeps his balance.
fn helpOf(s: *const State) track.Help {
    var help: track.Help = if (s.is_helped) game_help else .{};
    help.leaders_share = if (s.keeps_balance) 1 else 0;
    return help;
}

/// THE DYNAFLOW+ SHOW BEGUN AGAIN (`lab.ChunkShow`): one Geno with the chosen policy's player, playing as the
/// player's run's judge plays the show's mode (`ChunkMode`) - from the dance's first frame, or from a limp fall's rest
/// (`limpFallStart`) - its noises drawn from the show's seed; the old show ended and its arena emptied first. Where
/// a motion is made for him (`ChunkMode.playsMotions`), he stands at the origin again: alone, with no show, or
/// followed.
fn startChunkShow(s: *State) !void {
    endChunkShow(s);
    const arena: Allocator = s.chunk_arena.allocator();
    const player: *const dynaflow_trainer.Player = playerOf(s);
    // The body that the policy learned with.
    try player.drive.putIntoModel(s.gpa, &s.imported.model);
    const base: track.Fleet.Options = .{ .envs = 1, .task = geno.tracking_task, .body_names = s.imported.names };
    if (s.chunk_mode.playsMotions()) {
        const maker: *MotionMaker = s.motion_maker orelse return error.MotionsNotRead;
        s.steps.setHeight(if (s.chunk_mode.goesOverSteps()) s.step_height else .none);
        const field: ?robot_ground.Field = s.steps.field();
        if (maker.motions.balance.is_on != s.keeps_balance) {
            try maker.motions.keepBalance(.{ .is_on = s.keeps_balance });
        }
        try maker.standAgain(s.chunk_mode.isImagined(), field);
        if (s.chunk_mode.isFollowed()) {
            const model: *rbt.Model = &s.imported.model;
            var on_the_steps: track.Fleet.Options = base;
            on_the_steps.task.ground = field;
            s.chunk_show = try .startFollowing(arena, model, maker.leader(), player, on_the_steps, chunkSettings(s));
            s.chunk_show.?.setHelp(helpOf(s));
        }
        s.chunk_timing = .{};
        return;
    }
    s.steps.setHeight(.none);
    const tracking_episodes: lab.ChunkShow.Episodes = if (s.rises_when_down) .rises else .judged;
    const tracked_dance: ShowStart = .{ .clip = &s.clip, .frame = 1, .episodes = tracking_episodes };
    const free_dance: ShowStart = .{ .clip = &s.clip, .frame = 1, .episodes = .judged };
    const obeying: ShowStart = .{ .clip = &s.clip, .frame = 1, .episodes = .ordered };
    const started: ShowStart = switch (s.chunk_mode) {
        // Those a motion is made for have started above.
        .matched, .follow, .imagined, .follow_imagined => unreachable,
        .steer => obeying,
        .track => tracked_dance,
        .free => free_dance,
        .get_up => try limpFallStart(s, arena, player, base),
    };
    var show: lab.ChunkShow = try .start(
        arena,
        &s.imported.model,
        started.clip,
        started.frame,
        player,
        base,
        chunkSettings(s),
        started.episodes,
    );
    const is_told_the_dance: bool = s.chunk_mode == .track and player.readsInput();
    if (is_told_the_dance) {
        errdefer show.end();
        try show.tellClipInputs(arena, started.clip, .dance);
    }
    s.chunk_show = show;
    s.chunk_timing = .{};
}

/// Whether what makes `mode`'s motion is read: the captures, and for an imagined one the network beside the runs.
fn isMotionRead(s: *const State, mode: ChunkMode) bool {
    const maker: *const MotionMaker = s.motion_maker orelse return false;
    if (!mode.isImagined()) {
        return true;
    }
    var path_buffer: [path_capacity]u8 = undefined;
    const path: []const u8 = imaginerPath(s, &path_buffer) orelse return false;
    return maker.imaginer != null and eql(u8, path, maker.imaginer_path.slice());
}

/// What makes `mode`'s motion read, where it is not yet (`isMotionRead`).
fn readMotion(s: *State, mode: ChunkMode) !void {
    if (s.motion_maker == null) {
        s.motion_maker = try .read(s.gpa, &s.imported);
    }
    if (comptime !is_browser) {
        if (mode.isImagined()) {
            var path_buffer: [path_capacity]u8 = undefined;
            const path: []const u8 = imaginerPath(s, &path_buffer) orelse return error.NameTooLong;
            try s.motion_maker.?.readImaginer(native_os.servicesIo(), path);
        }
    }
}

/// The DynaFlow+ show begun again in `mode` with `policy`, a new noise drawn where `new_noise` - the status saying why
/// where it could not start.
fn restartChunkShow(
    s: *State,
    mode: ChunkMode,
    policy: PolicyChoice,
    new_noise: bool,
) void {
    const must_read_first: bool = mode.playsMotions() and !isMotionRead(s, mode);
    if (must_read_first) {
        s.pending_mode = .{ .mode = mode, .policy = policy };
        return;
    }
    s.pending_mode = null;
    s.chunk_mode = mode;
    s.policy = policy;
    s.selected_run = chosenRun(s);
    if (new_noise) {
        s.chunk_seed +%= 1;
    }
    startChunkShow(s) catch |err| {
        s.status = .print("the DynaFlow+ policy did not start: {s}", .{@errorName(err)});
    };
}

/// Who makes the motion, where it plays alone and is shown.
fn makerAlone(s: *State) ?*MotionMaker {
    const plays_alone: bool = s.chunk_mode.playsMotions() and !s.chunk_mode.isFollowed();
    const is_shown: bool = s.shown == null and plays_alone;
    return if (is_shown) s.motion_maker else null;
}

/// The way that waits for its motion (`State.pending_mode`): once the panel has said so, it is read and starts.
fn startPendingMode(s: *State) void {
    const pending: *PendingMode = if (s.pending_mode) |*waiting| waiting else return;
    const is_said: bool = pending.frames_said >= PendingMode.frames_to_say;
    if (!is_said) {
        pending.frames_said += 1;
        return;
    }
    const mode: ChunkMode = pending.mode;
    const policy: PolicyChoice = pending.policy;
    s.pending_mode = null;
    readMotion(s, mode) catch |err| {
        s.status = .print("his motions could not be read: {s}", .{@errorName(err)});
        // A run's policy chosen a moment ago has ended whatever played before it.
        const plays_nothing: bool = s.chunk_show == null and makerAlone(s) == null;
        if (plays_nothing) {
            restartChunkShow(s, .steer, policy, false);
        }
        return;
    };
    restartChunkShow(s, mode, policy, false);
}

/// THE CHARACTER AS DRAWN: a run's as its fleet holds him (native), else a motion's alone between its last two frames,
/// else the DynaFlow+ show's between its last two decisions, posed now (`State.drawn`) - null where none is shown.
fn drawnCharacter(s: *State) ?*const rbt.Data {
    if (s.shown) |*shown| {
        return &shown.show.fleet.data[0];
    }
    const character: usize = 0;
    if (makerAlone(s)) |maker| {
        maker.drawnPoseInto(&s.imported.model, s.drawn.joint_positions);
    } else if (s.chunk_show) |*show| {
        show.drawnPoseInto(character, s.drawn.joint_positions);
    } else {
        return null;
    }
    s.drawn.stage = .stale;
    rbt.kinematics(&s.imported.model, &s.drawn);
    return &s.drawn;
}

/// THE CHARACTER's FLEET SHOWN: the run's, where one is shown (native), else the DynaFlow+ show's; null where neither.
fn shownFleet(s: *State) ?*track.Fleet {
    if (s.shown) |*shown| {
        return shown.show.fleet;
    }
    if (s.chunk_show) |*show| {
        return show.fleet;
    }
    return null;
}

/// THE PUSH (this file's head): the shown character's whole body given `push_speed` m/s along the floor - the trainer's
/// push (`robot_track.Fleet.push`) - along the camera's line of sight, away from the viewer, or in a direction drawn at
/// random.
fn pushShownCharacter(s: *State, camera: Camera3D) void {
    const fleet: *track.Fleet = shownFleet(s) orelse return;
    const line_of_sight: Vec = zUpOf(camera.target - camera.position);
    const sight_direction: f32 = atan2Rad(line_of_sight[1], line_of_sight[0]);
    const drawn_direction: f32 = 2 * pi * s.push_draws.random().float(f32);
    const direction: f32 = if (s.push_at_random) drawn_direction else sight_direction;
    const character: usize = 0;
    fleet.push(character, s.push_speed, direction);
}

// ---- A run shown, or its policy steered ----

/// The training minutes the run at `index` had saved at, as its status last said, when `policy_name` is its newest
/// policy - which the trainer writes before its status (`geno_trainer`'s saves) - and null for a checkpoint.
fn newestPolicyMinutes(s: *const State, index: usize, policy_name: []const u8) ?f32 {
    const is_newest: bool = eql(u8, policy_name, lab.RunFile.policy_name);
    if (!is_newest) {
        return null;
    }
    const status: lab.RunStatus = s.watches[index].status orelse return null;
    return status.training_minutes;
}

/// THE SHOWN RUN's GET-UPS (`LabGetUps`): those of the run named `name` kept as they are - its flow read once, however
/// many of its policies are shown - and any other run's closed and this one's opened from `run_folder`: a run whose
/// reference is a kinematic flow and that keeps it (`lab.RunFile.kept_flow`). A run without them shows its policy all
/// the same, `State.getups_absent` saying why it has none. Called before the run's show starts, which takes the slot.
fn openRunGetUps(s: *State, io: Io, name: []const u8, run_folder: []const u8) void {
    if (s.getups) |getups| {
        if (eql(u8, getups.runName(), name)) {
            return;
        }
        getups.close(s.gpa);
        s.getups = null;
    }
    const parameters: lab.GenoRun = readRunParameters(s.gpa, io, run_folder) catch |err| {
        s.getups_absent = .print("no get-ups: the run's parameters: {s}", .{@errorName(err)});
        return;
    };
    const reference: lab.ReferenceMotion = parameters.task.reference;
    if (reference.source != .kinematic_flow) {
        s.getups_absent = .print("no get-ups: the run's reference is no kinematic flow", .{});
        return;
    }
    const flow: lab.FlowReference = reference.flow;
    const opened: anyerror!*LabGetUps = LabGetUps.open(s.gpa, io, s.device, s.queue, &s.imported, run_folder, flow);
    const getups: *LabGetUps = opened catch |err| {
        s.getups_absent = switch (err) {
            error.NoKeptFlow => .print("no get-ups: no kept flow - geno_trainer --keep-flow <its folder>", .{}),
            error.NoFlowFile => .print("no get-ups: the run has no flow.znet", .{}),
            else => .print("no get-ups: the kept flow: {s}", .{@errorName(err)}),
        };
        return;
    };
    s.getups = getups;
    s.getups_absent = .print("", .{});
}

/// The learner of a DynaFlow+ run; null for a run that trained another way.
fn dynaflowLearnerOf(run: *const lab.GenoRun) ?*const lab.SuperTrackLearner {
    return switch (run.learner) {
        .supertrack => |*learner| if (learner.dynaflow.enabled) learner else null,
        .ppo, .efficient_tdmpc => null,
    };
}

/// THE POLICY OF THE DYNAFLOW+ RUN IN `run_folder`, TO STEER (`PolicyChoice.run`): the newest it has saved
/// (`dynaflow_trainer.policy_file_name`), read as its run trains or long after, played as its judge plays it - no kit,
/// no GPU, no player's file. It takes the place of the one read before, and moves him behind whoever leads him now;
/// where nobody does, by itself - or, handed its motion in training (`dynaflow_trainer.Player`), behind the imaginer or
/// motion matching; where it hears nothing he is asked, it tracks the dance. A file that cannot be read leaves
/// everything as it was, the status saying why. False, and nothing said, where the run trained another way, or its
/// parameters cannot be read: it has no such policy.
fn steerRunPolicy(s: *State, io: Io, run_folder: []const u8) bool {
    const run: lab.GenoRun = readRunParameters(s.gpa, io, run_folder) catch return false;
    const learner: *const lab.SuperTrackLearner = dynaflowLearnerOf(&run) orelse return false;
    const name: []const u8 = basename(run_folder);
    const file_name: []const u8 = dynaflow_trainer.policy_file_name;
    const read: anyerror!?[]u8 = readRunFile(s.gpa, io, run_folder, file_name, lab.RunFile.most_bytes);
    const maybe_bytes: ?[]u8 = read catch |err| {
        tell(s, .warn, "{s}: its policy cannot be read: {s}", .{ name, @errorName(err) });
        return true;
    };
    const bytes: []u8 = maybe_bytes orelse {
        tell(s, .warn, "{s}: no policy saved yet", .{name});
        return true;
    };
    defer s.gpa.free(bytes);
    const recipe: dynaflow_trainer.Recipe = learner.dynaflow;
    const made: anyerror!dynaflow_trainer.Player = .readPolicy(s.gpa, bytes, recipe, learner.limb_stiffness);
    const player: dynaflow_trainer.Player = made catch |err| {
        tell(s, .warn, "{s}: its policy cannot be played: {s}", .{ name, @errorName(err) });
        return true;
    };
    const progress: ?dynaflow_trainer.Progress = dynaflow_trainer.Progress.read(bytes) catch null;
    const rounds: u64 = if (progress) |stood| stood.rounds else 0;
    const minutes: f32 = if (progress) |stood| stood.training_minutes else 0;
    // The show plays the policy read before, where it plays a run's: it ends first.
    endChunkShow(s);
    const held: *?dynaflow_trainer.Player = s.players.getPtr(.run);
    if (held.*) |*before| {
        before.deinit(s.gpa);
    }
    held.* = player;
    s.run_policy_folder = .print("{s}", .{run_folder});
    s.run_policy_round = rounds;
    tell(s, .info, "he is moved by {s}'s policy: round {d}, {d:.0} minutes", .{ name, rounds, minutes });
    const behind_somebody: ChunkMode = if (s.has_imaginer) .follow_imagined else .follow;
    const own_mode: ChunkMode = if (player.is_handed_its_motion) behind_somebody else .steer;
    const asked_mode: ChunkMode = if (s.chunk_mode.isFollowed()) s.chunk_mode else own_mode;
    restartChunkShow(s, if (hearsWhatIsAsked(&player)) asked_mode else .track, .run, false);
    return true;
}

/// Takes the shown run away: he who is steered is back (`State.chunk_show`), as he was when the run came. Nothing
/// where no run is shown. The run's get-ups stay open, for the next time it is shown (`openRunGetUps`).
fn closeShownRun(s: *State) void {
    const shown: *ShownRun = if (s.shown) |*loaded| loaded else return;
    unloadRun(s.gpa, shown);
    s.shown = null;
    s.selected_run = chosenRun(s);
    // The hand held a body of the run's.
    s.hold = null;
}

/// Shows the run at `index` of the list with the policy file `policy_name`, in place of the one shown. A DynaFlow+
/// run's newest policy moves him who is steered instead (`steerRunPolicy`).
fn showRunWith(
    s: *State,
    io: Io,
    index: usize,
    policy_name: []const u8,
) void {
    closeShownRun(s);
    s.hold = null;
    s.selected_run = index;
    var path_buffer: [1200]u8 = undefined;
    const name: []const u8 = s.runs[index].name;
    const run_folder: []const u8 = pathIn(runsFolderOf(s), name, &path_buffer) orelse return;
    const is_steered: bool = steerRunPolicy(s, io, run_folder);
    if (is_steered) {
        return;
    }
    // The run's get-ups, opened with it or kept from its show before (native), and their slot given to the show.
    var getup_slot: ?*const dance.Clip = null;
    if (comptime !is_browser) {
        openRunGetUps(s, io, name, run_folder);
        if (s.getups) |getups| {
            getup_slot = &getups.slot;
        }
    }
    const loaded: anyerror!ShownRun = loadRun(s.gpa, io, &s.imported, &s.clip, getup_slot, run_folder, policy_name);
    const shown: ShownRun = loaded catch |err| {
        if (err == error.NoPolicyFile) {
            tell(s, .warn, "{s}: no policy file - a run from before them, or one not saved yet", .{name});
        } else {
            tell(s, .warn, "{s}: cannot show it: {s}", .{ name, @errorName(err) });
        }
        return;
    };
    s.shown = shown;
    s.shown.?.policy_minutes = newestPolicyMinutes(s, index, policy_name);
    if (comptime !is_browser) {
        if (s.getups) |getups| {
            getups.beginShow();
        }
    }
    tell(s, .info, "showing {s}: {s}", .{ name, policy_name });
}

/// Shows the run at `index` of the list with its newest policy, in place of the one shown.
fn showRun(s: *State, io: Io, index: usize) void {
    showRunWith(s, io, index, lab.RunFile.policy_name);
}

/// THE LIST MOVED to its folder `inner`, or to the folder above it where that is null: the nights' runs lie in folders
/// of their own, wherever they were trained. The run shown and its get-ups are left behind with the old list; he whom a
/// run's policy moves is moved by it still. New runs start in the folder listed.
fn openFolder(s: *State, io: Io, inner: ?[]const u8) void {
    var path_buffer: [1024]u8 = undefined;
    const listed: []const u8 = runsFolderOf(s);
    const opened: ?[]const u8 = if (inner) |name| pathIn(listed, name, &path_buffer) else dirname(listed);
    const path: []const u8 = opened orelse return;
    closeShownRun(s);
    if (s.getups) |getups| {
        getups.close(s.gpa);
        s.getups = null;
    }
    // The folder above is the first part of the listed one's own path.
    @memmove(s.runs_folder_buffer[0..path.len], path);
    s.runs_folder_length = path.len;
    refreshRuns(s, io);
}

/// Reads the shown run's newest policy again and puts it in place of the one shown: the character goes on, now
/// acting by the newer policy (the show takes its policy at every step). Where a run's policy is steered, its newest is
/// read again, and he begins again.
fn reloadShownRun(s: *State, io: Io) void {
    const steers_run: bool = s.shown == null and s.policy == .run;
    if (steers_run) {
        // A copy: the state's own is written again as the policy is read.
        const run_folder: z.Str(path_capacity) = s.run_policy_folder;
        const is_read: bool = steerRunPolicy(s, io, run_folder.slice());
        if (!is_read) {
            tell(s, .warn, "{s}: its parameters cannot be read again", .{policyLabel(s)});
        }
        return;
    }
    const shown: *ShownRun = if (s.shown) |*loaded| loaded else return;
    var path_buffer: [1200]u8 = undefined;
    const name: []const u8 = shown.name();
    const run_folder: []const u8 = pathIn(runsFolderOf(s), name, &path_buffer) orelse return;
    const newest_name: []const u8 = lab.RunFile.policy_name;
    const newer_policy: lab.GenoPolicy = readPolicy(s.gpa, io, run_folder, newest_name) catch |err| {
        tell(s, .warn, "{s}: cannot reload: {s}", .{ name, @errorName(err) });
        return;
    };
    shown.policy.deinit(s.gpa);
    shown.policy = newer_policy;
    shown.policy_name_length = newest_name.len;
    @memcpy(shown.policy_name_buffer[0..newest_name.len], newest_name);
    if (s.selected_run) |index| {
        shown.policy_minutes = newestPolicyMinutes(s, index, newest_name);
    }
    tell(s, .info, "reloaded {s}: its newest policy, at {d:.1} minutes", .{ name, shown.policy_minutes orelse 0 });
}

/// THE NEWEST POLICY FOLLOWED (`State.follows_newest_policy`), each time the runs are read: when the shown run's
/// status says other minutes than those the shown policy was saved at - a newer save, or a run started over from
/// nothing - its newest policy takes the shown one's place (`reloadShownRun`) and the character goes on. A status
/// rewritten without a policy (a run the watchdog stopped) costs one reading of the same file. The status's minutes
/// are taken before the reading, so a file that cannot be read is tried again at the next save, not at every read
/// of the runs. A checkpoint picked on the curves stays: it was asked for.
fn followNewestPolicy(s: *State, io: Io) void {
    if (!s.follows_newest_policy) {
        return;
    }
    const shown: *ShownRun = if (s.shown) |*loaded| loaded else return;
    const index: usize = s.selected_run orelse return;
    const is_newest: bool = eql(u8, shown.policyName(), lab.RunFile.policy_name);
    if (!is_newest) {
        return;
    }
    const status: lab.RunStatus = s.watches[index].status orelse return;
    const saved_since: bool = if (shown.policy_minutes) |minutes| status.training_minutes != minutes else true;
    if (!saved_since) {
        return;
    }
    shown.policy_minutes = status.training_minutes;
    reloadShownRun(s, io);
}

// ---- The app's start and end ----

fn initState(gpa: Allocator, f: *z.Frame, s: *State) !void {
    s.gpa = gpa;
    s.font = try z.loadFont(f, gpa, roboto_mono_ttf, 16);
    s.ui_host = z.UiHost.init(gpa, s.font);
    s.cam = z.OrbitCamera.init(vec(0.0, 0.7, 0), 5.0);
    s.orbit_options = labOrbitOptions();
    s.camera_follow = .{};
    s.meshes = .{
        .sphere = try z.genMeshSphere(gpa, 1.0, 10, 8),
        .cube = try z.genMeshCube(gpa, 1.0, 1.0, 1.0),
    };
    s.transform = .{zm.identity()};

    // Geno, exactly as the training page and the trainer build him.
    s.document = try codecs.xml.parse(gpa, z.robot_geno_model, null);
    s.robot = try mjcf.readRobot(gpa, &s.document);
    for (s.robot.joints) |*joint| {
        if (joint.kind == .ball) {
            joint.armature = geno.standing_armature;
        }
    }
    const physics_options: rbt.Options = geno.physicsOptions();
    s.imported = try rmj.build(gpa, &s.robot, physics_options);
    s.clip = try dance.Clip.fromBytes(gpa, dance_zclip);
    s.ghost = try rbt.Data.init(gpa, &s.imported.model);
    s.drawn = try rbt.Data.init(gpa, &s.imported.model);
    s.hold = null;
    s.hold_jacobian = try gpa.alloc(Vec, s.imported.model.dof_count);
    s.hold_column = try gpa.alloc(f32, s.imported.model.dof_count);
    s.resets_automatically = true;
    s.follows_newest_policy = true;
    s.device = f.gpu.device;
    s.queue = f.gpu.queue;
    s.getups = null;
    s.getups_absent = .print("", .{});
    s.gives_getups = true;
    for (std.enums.values(PolicyChoice)) |choice| {
        const file_bytes: ?[]const u8 = choice.fileBytes();
        s.players.set(choice, if (file_bytes) |bytes| try dynaflow_trainer.Player.read(gpa, bytes) else null);
    }
    s.policy = .ground;
    s.page_policy = .ground;
    s.steps = try Steps.init(gpa);
    s.step_height = .cube;
    s.is_helped = true;
    s.keeps_balance = false;
    s.push_per_speed = (motion_matching.BalanceSettings{}).help_share_per_speed;
    s.spent_lately = .{};
    s.run_policy_folder = .print("", .{});
    s.run_policy_round = 0;
    s.chunk_arena = try gpa.create(ArenaAllocator);
    s.chunk_arena.* = ArenaAllocator.init(gpa);
    s.chunk_show = null;
    s.chunk_timing = .{};
    s.chunk_mode = .follow;
    s.chunk_seed = (dynaflow_learner.ActorSettings{}).seed;
    s.motion_maker = null;
    s.pending_mode = null;
    s.has_imaginer = false;
    s.idle_action = .move;
    s.faces_away = false;
    s.thumb = null;
    s.shows_more = false;
    s.noise_share = (dynaflow_learner.Rehearsal{}).one_step_noise;
    s.looks = 1;
    s.rises_when_down = true;
    s.push_speed = 2;
    s.push_at_random = false;
    s.push_asked = false;
    s.push_draws = Random.DefaultPrng.init(2612);
    z.profiler.freeze();

    s.runs = &.{};
    s.runs_folder_length = 0;
    s.selected_run = null;
    s.shown = null;
    s.status = .print("", .{});
    s.look = .{};
    s.floor = .{};
    s.watches = &.{};
    s.curves_refresh = .{};
    s.curve_plot = .{};
    s.since_runs_read_seconds = 0;
    s.new_run = .{};
    s.started = @splat(.{});
    // The panel is seen first: his captures are read once it has said so.
    restartChunkShow(s, .follow, .ground, false);
    if (comptime !is_browser) {
        // An app has no `main` to receive an `Io`; the engine's services hold one for it.
        const io: Io = native_os.servicesIo();
        const runs_folder: []const u8 = runsFolder(io, &s.runs_folder_buffer) orelse "runs";
        s.runs_folder_length = runs_folder.len;
        refreshRuns(s, io);
        // The first run is shown at once: there is something to look at from the start.
        const starts_with_run: bool = s.watches.len > 0 and !s.watches[0].is_folder;
        if (starts_with_run) {
            showRun(s, io, 0);
        }
    }
}

fn deinit(gpa: Allocator, s: *State) void {
    // Trainers keep running without the lab: their runs carry on, and a lab started later shows them.
    if (comptime !is_browser) {
        for (&s.started) |*started| {
            if (started.isRunning()) {
                log.info("{s}: keeps training after the lab closes - stop it with its stop file", .{
                    started.runName(),
                });
            }
            started.program.deinit();
        }
    }
    if (s.shown) |*shown| {
        unloadRun(gpa, shown);
    }
    // The DynaFlow+ show, then its arena, then who it follows and the player it borrows.
    endChunkShow(s);
    s.chunk_arena.deinit();
    gpa.destroy(s.chunk_arena);
    if (s.motion_maker) |maker| {
        maker.deinit();
    }
    for (&s.players.values) |*held| {
        if (held.*) |*player| {
            player.deinit(gpa);
        }
    }
    // After the show that held its slot.
    if (comptime !is_browser) {
        if (s.getups) |getups| {
            getups.close(gpa);
        }
    }
    for (s.watches) |*watch| {
        watch.deinit(gpa);
    }
    gpa.free(s.watches);
    native_os.freeFolderEntries(gpa, s.runs);
    gpa.free(s.hold_column);
    gpa.free(s.hold_jacobian);
    s.steps.deinit(gpa);
    s.drawn.deinit();
    s.ghost.deinit();
    s.clip.deinit();
    s.imported.deinit();
    s.robot.deinit();
    s.document.deinit();
    z.unloadMesh(gpa, s.meshes.cube);
    z.unloadMesh(gpa, s.meshes.sphere);
    s.ui_host.deinit();
    z.unloadFont(gpa, s.font);
}

/// A run's line under its name, in its colour: its state - "silent" for a trainer that has stopped writing
/// (`RunWatch.isSilent`) - its batch, and its latest time to failure. What a click does, for a folder that is no run
/// and for a DynaFlow+ run, which writes no status.
fn drawRunLine(
    u: ui.Ui,
    watch: *const RunWatch,
    color: Color,
    now_seconds: i64,
) void {
    const status: lab.RunStatus = watch.status orelse {
        const is_steered: bool = if (watch.parameters) |*run| dynaflowLearnerOf(run) != null else false;
        const run_line: []const u8 = if (is_steered) "DynaFlow+: click to steer it" else "no status yet";
        u.textColored(color, "  {s}", .{if (watch.is_folder) "a folder: click to open it" else run_line});
        return;
    };
    const is_silent: bool = watch.isSilent(now_seconds);
    const state_name: []const u8 = if (is_silent) "silent" else @tagName(status.state);
    // The learner, and what its log counts: PPO's batches, SuperTrack's rounds (`GenoLearner.unitName`).
    const learner_name: []const u8 = if (watch.parameters) |parameters| @tagName(parameters.learner) else "?";
    const unit_name: []const u8 = if (watch.parameters) |parameters| parameters.learner.unitName() else "line";
    const progress_count: u64 = status.batches;
    // The training's own failures, by its learner's rule: PPO's losses of the reference, SuperTrack's falls.
    if (status.recent_seconds_to_failure) |seconds| {
        u.textColored(color, "  {s}, {s}, {s} {d}, fails every {d:.1} s", .{
            learner_name,
            state_name,
            unit_name,
            progress_count,
            seconds,
        });
    } else {
        u.textColored(color, "  {s}, {s}, {s} {d}, no failures lately", .{
            learner_name,
            state_name,
            unit_name,
            progress_count,
        });
    }
    // The newest judgement, with its standard error, beside the servo judged on the same starts: its falls, and the
    // reference lost by the task's own limits beside them (`robot_track.judgeTask`).
    const judged: JudgedRun = watch.judged orelse return;
    const servo_seconds: f32 = judged.servo.meanTimeToFailure();
    const judged_seconds: f32 = judged.newest.meanTimeToFailure();
    const loss_seconds: f32 = judged.newest.meanTimeToReferenceLoss();
    if (judged.newest.meanTimeToFailureError()) |error_seconds| {
        u.textColored(color, "  judged: falls every {d:.2} +- {d:.2} s (the servo {d:.2} s), loses the reference" ++
            " every {d:.2} s", .{
            judged_seconds,
            error_seconds,
            servo_seconds,
            loss_seconds,
        });
    } else {
        u.textColored(color, "  judged: never fell on its starts (over {d:.1} s; the servo {d:.2} s), loses the" ++
            " reference every {d:.2} s", .{
            judged_seconds,
            servo_seconds,
            loss_seconds,
        });
    }
}

/// The most training minutes any run has, and at least `least_minutes`: the curves' x range.
fn curvesMostMinutes(watches: []const RunWatch, least_minutes: f32) f32 {
    var most_minutes: f32 = least_minutes;
    for (watches) |watch| {
        const point_count: usize = watch.xs.items.len;
        const last_minutes: f32 = if (point_count > 0) watch.xs.items[point_count - 1] else 0;
        most_minutes = @max(most_minutes, last_minutes);
    }
    return most_minutes;
}

/// The runs' curves on one plot: the time to failure against training minutes, each run in its colour, with its
/// servo's time to failure dashed. Where the plot was clicked, in minutes and seconds.
fn drawCurves(
    u: ui.Ui,
    watches: []const RunWatch,
    look: Look,
    plot: CurvePlot,
) ?ui.PlotClick {
    var curves_buffer: [16]ui.PlotCurve = undefined;
    const curve_count: usize = @min(watches.len, curves_buffer.len);
    const most_minutes: f32 = curvesMostMinutes(watches, plot.least_minutes);
    for (watches[0..curve_count], 0..) |watch, index| {
        const servo_seconds: ?f32 = if (watch.status) |status| status.servo_seconds_to_failure else null;
        curves_buffer[index] = .{
            .xs = watch.xs.items,
            .ys = watch.ys.items,
            .color = look.runColor(index),
            .baseline = servo_seconds,
        };
    }
    return u.plotCurves("curves", curves_buffer[0..curve_count], .{
        .x_max = most_minutes,
        .y_min = plot.lowest_seconds,
        .y_max = plot.highest_seconds,
        .y_scale = .logarithmic,
        .y_marks = &plot.marks,
        .x_unit = " min",
        .y_unit = "s",
        .height = plot.height,
    });
}

/// How many tenfolds `seconds` is above the plot's lowest time to failure, held to the plot's range: its place up
/// the logarithmic axis.
fn decadesAboveLowest(seconds: f32, plot: CurvePlot) f32 {
    const kept_seconds: f32 = clamp(seconds, plot.lowest_seconds, plot.highest_seconds);
    const ratio_to_lowest: f32 = kept_seconds / plot.lowest_seconds;
    return log10(ratio_to_lowest);
}

/// A point of the curves: which run's, and which batch - and whether it is the run's last.
const CurvePick = struct {
    run_index: usize,
    /// The point's iteration (`lab.RunCurve.Point.iteration`): the policy checkpoint nearest it is the one shown.
    iteration: u64,
    is_last: bool,
};

/// The curve point nearest a click, measured as the curves are drawn: minutes as a share of the x range, seconds
/// as a share of the logarithmic y range - so that a minute and a tenfold count alike. Null when no run has a point.
fn nearestCurvePoint(
    watches: []const RunWatch,
    click: ui.PlotClick,
    plot: CurvePlot,
) ?CurvePick {
    const most_minutes: f32 = curvesMostMinutes(watches, plot.least_minutes);
    const y_decades: f32 = decadesAboveLowest(plot.highest_seconds, plot);
    const click_decades: f32 = decadesAboveLowest(click.y, plot);
    var nearest: ?CurvePick = null;
    var nearest_squared_distance: f32 = 0;
    for (watches, 0..) |watch, run_index| {
        const points: []const lab.RunCurve.Point = watch.curve.points.items;
        for (watch.xs.items, watch.ys.items, 0..) |minutes, seconds, point_index| {
            const point_decades: f32 = decadesAboveLowest(seconds, plot);
            const x_share_apart: f32 = (minutes - click.x) / most_minutes;
            const y_share_apart: f32 = (point_decades - click_decades) / y_decades;
            const squared_distance: f32 = x_share_apart * x_share_apart + y_share_apart * y_share_apart;
            const is_nearer: bool = nearest == null or squared_distance < nearest_squared_distance;
            if (is_nearer) {
                nearest_squared_distance = squared_distance;
                nearest = .{
                    .run_index = run_index,
                    .iteration = points[point_index].iteration,
                    .is_last = point_index + 1 == points.len,
                };
            }
        }
    }
    return nearest;
}

/// Shows what a click on the curves picked: the run of the nearest point, with the policy checkpoint nearest its
/// iteration - or the newest policy, for a run's last point (`policyNearest`).
fn showPickedPoint(s: *State, io: Io, pick: CurvePick) void {
    var path_buffer: [1200]u8 = undefined;
    const name: []const u8 = s.runs[pick.run_index].name;
    const run_folder: []const u8 = pathIn(runsFolderOf(s), name, &path_buffer) orelse return;
    var policy_name_buffer: lab.RunFile.NameBuffer = undefined;
    const newest_name: []const u8 = lab.RunFile.policy_name;
    const policy_name: []const u8 = if (pick.is_last)
        newest_name
    else
        policyNearest(s.gpa, io, run_folder, pick.iteration, &policy_name_buffer) catch newest_name;
    showRunWith(s, io, pick.run_index, policy_name);
}

/// What the panel keeps for itself this frame: the pointer - over a window, or a widget in use - and the keyboard - a
/// text field being typed in.
const PanelCapture = struct {
    pointer: bool,
    keyboard: bool,
};

/// Starts the shown character's episode again (`lab.PolicyShow.restart`): "again" and the space bar. Where a motion is
/// made for him, he stands at the origin again.
fn resetShownCharacter(s: *State) void {
    const character: usize = 0;
    if (s.shown) |*shown| {
        shown.show.restart(character);
        return;
    }
    if (s.chunk_mode.playsMotions()) {
        restartChunkShow(s, s.chunk_mode, s.policy, false);
        return;
    }
    if (s.chunk_show) |*show| {
        show.restart(character);
    }
}

/// WHAT IS SELDOM TOUCHED, IN THE PANEL ("more"): how he is asked and pushed, the older ways and the policy that plays
/// them, and what his decisions cost here (PH0's line, `ChunkTiming`).
fn drawMoreLines(s: *State, u: ui.Ui) void {
    if (s.chunk_mode.isAsked()) {
        u.text("W A S D (Shift runs), a left stick,", .{});
        u.text("or a thumb from the lower left", .{});
    }
    if (takesWholeInput(s)) {
        _ = u.checkbox("face away from you", &s.faces_away);
    }
    if (s.chunk_mode == .steer) {
        _ = u.slider("noise", &s.noise_share, .{ .min = 0, .max = 1.2 });
        _ = u.slider("looks", &s.looks, .{ .min = 1, .max = _f32(dynaflow_trainer.generation_sampler_steps) });
    }
    // The push: its speed and its direction. From a nudge to a shove to the floor: tracking, the control stays up at
    // 3 m/s (Dec 21); the training's pushes reach 5.
    _ = u.slider("push m/s", &s.push_speed, .{ .min = 0.5, .max = 6 });
    _ = u.checkbox("random way", &s.push_at_random);
    _ = u.checkbox("auto reset", &s.resets_automatically);
    // The older ways, then the policy that plays them and another noise.
    u.text("older ways: {s}", .{policyLabel(s)});
    if (u.button("track", .{})) {
        restartChunkShow(s, .track, s.policy, false);
    }
    u.sameLine(.{});
    if (u.button("free", .{})) {
        restartChunkShow(s, .free, s.policy, false);
    }
    u.sameLine(.{});
    if (u.button("get up", .{})) {
        restartChunkShow(s, .get_up, s.policy, false);
    }
    // From a run's policy, the page's own takes over as he is driven.
    const older_mode: ChunkMode = if (s.chunk_mode.isAsked()) .track else s.chunk_mode;
    if (u.button(input_policy_label, .{})) {
        restartChunkShow(s, if (s.policy == .run) s.chunk_mode else older_mode, .one, false);
    }
    u.sameLine(.{});
    if (u.button(ground_policy_label, .{})) {
        restartChunkShow(s, if (s.policy == .run) s.chunk_mode else older_mode, .ground, false);
    }
    u.sameLine(.{});
    if (u.button("N15-1", .{})) {
        restartChunkShow(s, older_mode, .control, false);
    }
    u.sameLine(.{});
    if (u.button("new noise", .{})) {
        restartChunkShow(s, s.chunk_mode, s.policy, true);
    }
    // Getting up after a fall while tracking: a switch that starts the show again.
    const switched: bool = u.checkbox("get up when down", &s.rises_when_down);
    if (switched and s.chunk_mode == .track) {
        restartChunkShow(s, .track, s.policy, false);
    }
    const show: *const lab.ChunkShow = if (s.chunk_show) |*started| started else return;
    if (show.given_up > 0) {
        u.text("stuck down 20 s, restarted: {d}", .{show.given_up});
    }
    const timing: ChunkTiming = s.chunk_timing;
    u.text("chunk {d:.1} ms (mean {d:.1})", .{ timing.chunk_last_ms, timing.chunkMeanMs() });
    u.text("other {d:.1} ms (mean {d:.1})", .{ timing.plain_last_ms, timing.plainMeanMs() });
    u.text("drag him to pull", .{});
}

/// WHAT HE DOES WHILE NOBODY SENDS HIM, IN THE PANEL: a menu of what whoever moves him can do (`canBeAsked`). Where
/// that is no longer what he was asked, he stands.
fn drawIdleMenu(s: *State, u: ui.Ui) void {
    var offered: [idle_actions.len]CharacterInput.Action = undefined;
    var labels: [idle_actions.len][]const u8 = undefined;
    var offered_count: usize = 0;
    var chosen: i32 = 0;
    for (idle_actions) |action| {
        if (!canBeAsked(s, action)) {
            continue;
        }
        if (action == s.idle_action) {
            chosen = @intCast(offered_count);
        }
        offered[offered_count] = action;
        labels[offered_count] = idleLabel(action);
        offered_count += 1;
    }
    _ = u.combo("##while nobody sends him", &chosen, labels[0..offered_count], .{});
    const chosen_index: usize = @intCast(chosen);
    s.idle_action = offered[chosen_index];
}

/// THE PAGE's POLICIES THAT DO AS THEY ARE ASKED, in the panel's order.
const asked_policies = [_]PolicyChoice{ .ground, .one };
const asked_policy_labels = [_][]const u8{ "Dec 26's (N20, for steps)", "Dec 23's (N17, flat floor)" };

/// WHETHER MOTION MATCHING KEEPS ITS BALANCE, IN THE PANEL (`motion_matching.BalanceSettings`): switched, it starts
/// again; how hard it is pushed from outside changes while it goes.
fn drawBalance(s: *State, u: ui.Ui) void {
    const plays_captures: bool = s.chunk_mode == .matched or s.chunk_mode == .follow;
    if (!plays_captures) {
        return;
    }
    if (u.checkbox("keeps his balance", &s.keeps_balance)) {
        restartChunkShow(s, s.chunk_mode, s.policy, false);
    }
    const maker: *MotionMaker = s.motion_maker orelse return;
    const controller: *motion_matching.Controller = &maker.character.mover.matched.controller;
    if (!controller.settings.balance.is_on) {
        return;
    }
    _ = u.slider("push per m/s", &s.push_per_speed, .{ .min = 0, .max = 0.6 });
    controller.settings.balance.help_share_per_speed = s.push_per_speed;
    u.text("pushed from outside: {d:.0} % of his weight", .{100 * length3(controller.help)});
}

/// WHAT IT COSTS HIM, IN THE PANEL (robotgpu_plan.md, 4.34): the power, the torque and the acceleration of his joints
/// over about the last second, and how fast he has made the springs of each limb for it.
fn drawEffort(s: *State, u: ui.Ui, fleet: *const track.Fleet) void {
    const lately: SpentLately = s.spent_lately;
    u.text("his joints: {d:.0} W for each kg, {d:.0} N m", .{ lately.watts, @sqrt(lately.torque_square) });
    u.text("  {d:.0} rad/s^2, most of it trembling", .{@sqrt(lately.acceleration_square)});
    // The limbs in his model's order (`rbt.dofLimbs`): the back, the neck, the right arm, the left, the right leg, the
    // left.
    var springs: [6]f32 = undefined;
    if (fleet.m.limb_count != springs.len) {
        return;
    }
    for (&springs, 0..) |*spring, limb| {
        spring.* = fleet.limbFrequency(0, limb) orelse return;
    }
    u.text("springs, Hz: back {d:.0}, neck {d:.0}", .{ springs[0], springs[1] });
    u.text("  arms {d:.0} and {d:.0}, legs {d:.0} and {d:.0}", .{ springs[3], springs[2], springs[5], springs[4] });
}

/// WHAT HE WALKS ON, WHICH POLICY MOVES HIM AND WHETHER HE IS HELPED, IN THE PANEL: each where it says anything. The
/// first two start him again; the force comes and goes while he walks.
fn drawGroundAndHelp(s: *State, u: ui.Ui) void {
    if (s.chunk_mode.goesOverSteps()) {
        const heights = comptime std.enums.values(StepHeight);
        var labels: [heights.len][]const u8 = undefined;
        for (&labels, heights) |*label, height| {
            label.* = height.label();
        }
        var chosen: i32 = @backingInt(s.step_height);
        if (u.combo("##ground", &chosen, &labels, .{})) {
            const chosen_index: usize = @intCast(chosen);
            s.step_height = heights[chosen_index];
            restartChunkShow(s, s.chunk_mode, s.policy, false);
        }
    }
    const is_page_policy: bool = s.policy == .ground or s.policy == .one;
    const plays_one: bool = s.chunk_mode == .steer or s.chunk_mode.isFollowed();
    if (is_page_policy and plays_one) {
        var chosen: i32 = if (s.policy == .ground) 0 else 1;
        if (u.combo("##policy", &chosen, &asked_policy_labels, .{})) {
            const chosen_index: usize = @intCast(chosen);
            s.page_policy = asked_policies[chosen_index];
            restartChunkShow(s, s.chunk_mode, s.page_policy, false);
        }
    }
    drawBalance(s, u);
    const show: *lab.ChunkShow = if (s.chunk_show) |*started| started else return;
    if (!s.chunk_mode.isFollowed()) {
        return;
    }
    if (u.checkbox("helping force", &s.is_helped)) {
        show.setHelp(helpOf(s));
    }
    const character: usize = 0;
    if (show.fleet.options.task.help.isOn()) {
        u.text("it gives {d:.0} % of his weight", .{100 * show.fleet.helped_shares[character]});
    } else {
        u.text("by himself", .{});
    }
    drawEffort(s, u, show.fleet);
}

/// WHO MOVES HIM AND WHAT HE IS ASKED, IN THE PANEL (this file's head): "driven by", what he does while nobody sends
/// him, what he does now, a push, and "again" - then, under "more", what is seldom touched (`drawMoreLines`). While a
/// run is shown in his place, the button that brings him back.
fn drawChunkShowLines(s: *State, u: ui.Ui) void {
    if (s.shown != null) {
        if (u.button("back to the one you steer", .{})) {
            closeShownRun(s);
        }
        return;
    }
    u.text("driven by", .{});
    var offered: [drivers.len]ChunkMode = undefined;
    var driver_labels: [drivers.len + 1][]const u8 = undefined;
    var offered_count: usize = 0;
    var chosen: ?usize = null;
    for (drivers) |driver| {
        const is_offered: bool = !driver.isImagined() or s.has_imaginer or driver == s.chunk_mode;
        if (!is_offered) {
            continue;
        }
        if (driver == s.chunk_mode) {
            chosen = offered_count;
        }
        offered[offered_count] = driver;
        driver_labels[offered_count] = driver.label();
        offered_count += 1;
    }
    // An older way playing is one more line of the menu, there to be read.
    driver_labels[offered_count] = s.chunk_mode.label();
    const label_count: usize = if (chosen == null) offered_count + 1 else offered_count;
    var chosen_line: i32 = @intCast(chosen orelse offered_count);
    if (u.combo("##driven by", &chosen_line, driver_labels[0..label_count], .{})) {
        const chosen_index: usize = @intCast(chosen_line);
        if (chosen_index < offered_count) {
            restartChunkShow(s, offered[chosen_index], askedPolicy(s), false);
        }
    }
    if (s.policy == .run) {
        // The night's folder too: every night's runs have the same names.
        const night_folder: []const u8 = dirname(s.run_policy_folder.slice()) orelse "";
        u.text("policy: {s}, round {d}", .{ policyLabel(s), s.run_policy_round });
        u.text("  of {s}", .{basename(night_folder)});
    }
    if (s.pending_mode != null) {
        u.text("reading his motions...", .{});
    }
    drawGroundAndHelp(s, u);
    const show: ?*const lab.ChunkShow = if (s.chunk_show) |*started| started else null;
    const is_rising: bool = if (show) |started| started.is_rising else false;
    if (s.chunk_mode.isAsked()) {
        drawIdleMenu(s, u);
        const how: []const u8 = if (is_browser) "send him: a thumb or W A S D" else "send him: W A S D, Shift runs";
        u.text("{s}", .{if (is_rising) "down: getting up" else how});
    } else if (is_rising) {
        u.text("down: getting up", .{});
    }
    // The push, given after the panel, once the camera is known. A motion alone has no body to push.
    if (show != null) {
        if (u.button("push", .{})) {
            s.push_asked = true;
        }
        u.sameLine(.{});
    }
    if (u.button("again", .{})) {
        resetShownCharacter(s);
    }
    if (u.collapsingHeader("more", &s.shows_more)) {
        drawMoreLines(s, u);
    }
}

/// THE SHOWN RUN's GET-UPS IN THE PANEL (native): the switch, what the last get-up came to and the counts - or why
/// the run has none.
fn drawGetUpsLines(s: *State, u: ui.Ui) void {
    const getups: *const LabGetUps = s.getups orelse {
        if (s.getups_absent.slice().len > 0) {
            u.text("{s}", .{s.getups_absent.slice()});
        }
        return;
    };
    _ = u.checkbox("get-ups from the run's flow when he lies down", &s.gives_getups);
    if (s.gives_getups and s.resets_automatically) {
        u.text("(no episode restarts at a fall while they are on)", .{});
    }
    u.text("{s}", .{getups.said.slice()});
    const counts: LabGetUps.Counts = getups.counts;
    u.text("sampled {d}: given {d} (up {d}, still down {d}), never rose {d}, refused {d}", .{
        counts.sampled,
        counts.given,
        counts.risen,
        counts.still_down,
        counts.not_risen,
        counts.refused,
    });
}

/// The panel: the runs, the shown run's batch, reloading, the shown character's episodes and - where the shown run
/// keeps its flow - his get-ups. What the panel keeps for itself this frame (`PanelCapture`).
fn drawPanel(s: *State, f: *z.Frame) PanelCapture {
    const u: ui.Ui = s.ui_host.begin(f);
    // An open menu hangs below the panel, over him: a press on it is not a press on him.
    const pointer_captured: bool = u.wantCaptureMouse() or u.isComboOpen();
    // ON A PAGE, SIZED TO THE VIEWPORT (`ui.Ui.scaleToViewport`): a phone's whole width, a fraction of a wide
    // screen's - about 30 characters across, the panel's longest line's. As tall as its lines, and at most the share
    // of the screen that leaves him in view, in its middle: past it, the lines scroll.
    if (comptime is_browser) {
        const viewport_width: f32 = f.window.widthf();
        const viewport_height: f32 = f.window.heightf();
        const narrow: bool = ui.Ui.isNarrow(viewport_width);
        const panel_width: f32 = if (narrow) viewport_width - 16 else @min(430.0, viewport_width * 0.34);
        _ = u.scaleToViewport(panel_width, 30.0);
        u.setNextWindowPos(.{ 8, 8 }, .{});
        const most_height: f32 = if (narrow) 0.4 * viewport_height else viewport_height - 16;
        u.setNextWindowSize(.{ panel_width, 0 }, .{});
        u.setNextWindowSizeConstraints(.{ panel_width, 0 }, .{ panel_width, most_height });
    }
    const window_options: ui.WindowOpts = .{
        .initial_pos = .{ 4, 4 },
        .initial_size = .{ 380, 500 },
        .flags = .{ .always_auto_resize = is_browser },
    };
    if (u.window("lab", window_options)) |window| {
        defer window.close();
        drawChunkShowLines(s, u);
        if (comptime is_browser) {
            if (s.status.slice().len > 0) {
                u.text("{s}", .{s.status.slice()});
            }
            return .{ .pointer = pointer_captured, .keyboard = u.wantCaptureKeyboard() };
        }
        const io: Io = native_os.servicesIo();
        const now_seconds: i64 = native_os.wallClockSeconds(io);
        if (u.button("up", .{})) {
            openFolder(s, io, null);
        }
        u.sameLine(.{});
        // The folder and the one above it: a whole path is wider than the panel.
        const listed: []const u8 = runsFolderOf(s);
        u.text("runs in {s}/{s}", .{ basename(dirname(listed) orelse ""), basename(listed) });
        if (u.button("start new training", .{})) {
            openNewRunForm(s);
        }
        var clicked_row: ?usize = null;
        for (s.runs, s.watches, 0..) |run, *watch, index| {
            // Each row's own id: the rows' buttons share their labels.
            u.pushIdInt(@intCast(index));
            defer u.popId();
            const is_selected: bool = s.selected_run == index;
            if (u.selectable(run.name, is_selected, .{})) {
                clicked_row = index;
            }
            // A run's line starts with its button, where the panel's width cannot push it out of view: "stop" while
            // its trainer trains, "resume" once the run has ended or its trainer has gone silent - a silent trainer
            // reads no stop file.
            const state: ?lab.RunState = if (watch.status) |status| status.state else null;
            const says_training: bool = state == .training or state == .measuring_servo;
            const is_training: bool = says_training and !watch.isSilent(now_seconds);
            var path_buffer: [path_capacity]u8 = undefined;
            const run_folder: ?[]const u8 = pathIn(listed, run.name, &path_buffer);
            const is_resumable: bool =
                if (run_folder) |folder| isRunResumable(watch, &s.started, folder, now_seconds) else false;
            if (is_training) {
                if (u.button("stop", .{})) {
                    requestStop(s, io, run.name);
                }
                u.sameLine(.{});
            } else if (is_resumable) {
                if (u.button("resume", .{})) {
                    resumeRun(s, io, run.name);
                }
                u.sameLine(.{});
            }
            drawRunLine(u, watch, s.look.runColor(index), now_seconds);
        }
        // Once every row is drawn: another folder opened has other rows.
        if (clicked_row) |index| {
            if (s.watches[index].is_folder) {
                openFolder(s, io, s.runs[index].name);
            } else {
                showRun(s, io, index);
            }
        }
        const click: ?ui.PlotClick = drawCurves(u, s.watches, s.look, s.curve_plot);
        if (click) |clicked| {
            if (nearestCurvePoint(s.watches, clicked, s.curve_plot)) |pick| {
                showPickedPoint(s, io, pick);
            }
        }
        if (s.runs.len == 0) {
            u.text("no runs yet", .{});
        }
        if (u.button("refresh", .{})) {
            refreshRuns(s, io);
        }
        u.sameLine(.{});
        if (u.button("reload policy", .{})) {
            reloadShownRun(s, io);
        }
        if (s.shown) |*shown| {
            _ = u.checkbox("follow the newest policy", &s.follows_newest_policy);
            u.text("{s}, {s}", .{ shown.parameters.task.motion.label(), shown.policyName() });
            // The episodes: restarted as they end, or only when asked.
            _ = u.checkbox("reset episodes automatically", &s.resets_automatically);
            if (u.button("reset", .{})) {
                resetShownCharacter(s);
            }
            u.sameLine(.{});
            u.text("or space; drag him to pull", .{});
            if (comptime !is_browser) {
                drawGetUpsLines(s, u);
            }
        }
        u.text("{s}", .{s.status.slice()});
    }
    if (comptime !is_browser) {
        drawNewRunWindow(s, u, native_os.servicesIo());
    }
    return .{ .pointer = pointer_captured, .keyboard = u.wantCaptureKeyboard() };
}

/// THE THUMB's STICK (`Thumb`), across the screen and up it, each from -1 to 1: put down in the lower left with the
/// panel not under it, held until it lifts. Zero with none down.
fn thumbStick(s: *State, f: *z.Frame, panel_has_pointer: bool) Vec2 {
    const no_stick: Vec2 = .{ 0, 0 };
    const width: f32 = @max(f.window.widthf(), 1);
    const height: f32 = @max(f.window.heightf(), 1);
    const is_down: bool = z.getTouchPointCount(f.input) == 1;
    if (!is_down) {
        s.thumb = null;
        return no_stick;
    }
    const at: Vec2 = z.getTouchPosition(f.input, 0);
    if (s.thumb == null) {
        const just_down: bool = z.isMouseButtonPressed(f.input, .left);
        const in_the_corner: bool = at[0] < 0.45 * width and at[1] > 0.55 * height;
        if (!just_down or !in_the_corner or panel_has_pointer) {
            return no_stick;
        }
        s.thumb = .{ .middle = at };
    }
    const middle: Vec2 = s.thumb.?.middle;
    const reach: f32 = Thumb.reach_share * @min(width, height);
    const stick: Vec2 = .{ (at[0] - middle[0]) / reach, (middle[1] - at[1]) / reach };
    const pushed_by: f32 = @sqrt(stick[0] * stick[0] + stick[1] * stick[1]);
    const all_the_way: f32 = @max(pushed_by, 1);
    return .{ stick[0] / all_the_way, stick[1] / all_the_way };
}

/// WHERE HIS USER SENDS HIM (`ChunkMode.isAsked`): a velocity along the robot's floor, in m/s, the camera's way - up is
/// away from it. The keys W A S D or the arrows, at a walk, with Shift at a run; else a controller's left stick; else
/// a thumb's (`thumbStick`): all the way is a run. Zero, nobody sends him.
fn askedVelocity(
    s: *State,
    f: *z.Frame,
    camera: Camera3D,
    panel: PanelCapture,
) Vec {
    const input = f.input;
    var stick: Vec2 = .{ 0, 0 };
    if (!panel.keyboard) {
        const right: bool = z.isKeyDown(input, .d) or z.isKeyDown(input, .right);
        const left: bool = z.isKeyDown(input, .a) or z.isKeyDown(input, .left);
        const away: bool = z.isKeyDown(input, .w) or z.isKeyDown(input, .up);
        const near: bool = z.isKeyDown(input, .s) or z.isKeyDown(input, .down);
        stick = .{ _f32(@intFromBool(right)) - _f32(@intFromBool(left)), _f32(@intFromBool(away)) -
            _f32(@intFromBool(near)) };
    }
    const by_key: bool = stick[0] != 0 or stick[1] != 0;
    if (by_key) {
        const runs: bool = z.isKeyDown(input, .left_shift) or z.isKeyDown(input, .right_shift);
        const speed_share: f32 = if (runs) 1 else walk_speed / run_speed;
        const pushed_by: f32 = @sqrt(stick[0] * stick[0] + stick[1] * stick[1]);
        stick = .{ speed_share * stick[0] / pushed_by, speed_share * stick[1] / pushed_by };
    } else if (z.isGamepadAvailable(input, 0)) {
        // A stick at rest is never quite at zero.
        const rest: f32 = 0.15;
        const across: f32 = z.getGamepadAxisMovement(input, 0, .left_x);
        const up: f32 = -z.getGamepadAxisMovement(input, 0, .left_y);
        const is_pushed: bool = across * across + up * up > rest * rest;
        stick = if (is_pushed) .{ across, up } else .{ 0, 0 };
    }
    const thumb: Vec2 = thumbStick(s, f, panel.pointer);
    if (s.thumb != null) {
        stick = thumb;
    }
    const sight: Vec = zUpOf(camera.target - camera.position);
    const away_on_floor: Vec = normalize3(vec(sight[0], sight[1], 0));
    const right_on_floor: Vec = vec(away_on_floor[1], -away_on_floor[0], 0);
    return (right_on_floor * splat(stick[0]) + away_on_floor * splat(stick[1])) * splat(run_speed);
}

/// WHAT HIS USER ASKS OF HIM (`CharacterInput`), whoever moves him: to go where he is sent (`askedVelocity`), facing
/// the camera's way where the panel says so; and, while nobody sends him, what the panel says (`idle_actions`). The
/// input's world is the drawing's: metres, y up.
fn askedInput(
    s: *State,
    f: *z.Frame,
    camera: Camera3D,
    panel: PanelCapture,
) CharacterInput {
    const velocity: Vec = yUpOf(askedVelocity(s, f, camera, panel));
    const is_sent: bool = length3(velocity) > 0;
    const sight: Vec = camera.target - camera.position;
    return .{
        .velocity = velocity,
        .aim_direction = if (s.faces_away) vec(sight[0], 0, sight[2]) else null,
        .action = if (is_sent) .move else s.idle_action,
    };
}

/// THE HAND, each frame before the camera moves (`Hold`): a press of the pointer on the character - one finger, the
/// panel not under it - takes hold of the body under it, measuring the point's mass there (`lab.grabbedPointMass`,
/// which leaves him whole for his next decision); while held, the pointer's ray through the hand's plane is the pull's
/// target, given to the show's fleet (`robot_track.Fleet.pulls`), which pulls at every physics step; the pointer up or
/// a second finger down lets go.
/// `camera` is the one the frame's picture was drawn with, the pointer's ray its own.
fn updateHold(s: *State, f: *z.Frame, camera: Camera3D, panel_has_pointer: bool) void {
    const fleet: *track.Fleet = shownFleet(s) orelse {
        s.hold = null;
        return;
    };
    const character: usize = 0;
    const touches: i32 = z.getTouchPointCount(f.input);
    const one_pointer: bool = touches <= 1;
    const pointer_down: bool = z.isMouseButtonDown(f.input, .left) and one_pointer;
    if (s.hold != null and !pointer_down) {
        s.hold = null;
        fleet.pulls[character] = null;
        return;
    }
    const ray: Ray = pointerRay(f, camera);
    if (s.hold) |*hold| {
        hold.target = holdPlaneTarget(ray, hold.*) orelse hold.target;
        fleet.pulls[character] = hold.pull();
        return;
    }
    const pressed: bool = z.isMouseButtonPressed(f.input, .left) and one_pointer and !panel_has_pointer;
    if (!pressed) {
        return;
    }
    // The character as he stands now, every derived quantity current - a reset may have left them stale.
    const model: *const rbt.Model = &s.imported.model;
    const data: *rbt.Data = &fleet.data[character];
    rbt.forward(model, data);
    const pick: Pick = pickCharacter(model, data, ray) orelse return;
    const body_rotation: Quat = data.body_orientations[pick.body];
    const point_local: Vec = rotate(conjugate(body_rotation), pick.point - data.body_positions[pick.body]);
    const point_mass: f32 = lab.grabbedPointMass(model, data, pick.body, pick.point, s.hold_jacobian, s.hold_column);
    // The hand's plane faces the camera: its normal the camera's line of sight, in the robot's world.
    const line_of_sight: Vec = normalize3(zUpOf(camera.target - camera.position));
    const hold: Hold = .{
        .body = pick.body,
        .point_local = point_local,
        .mass = point_mass,
        .plane_point = pick.point,
        .plane_normal = line_of_sight,
        .target = pick.point,
    };
    s.hold = hold;
    fleet.pulls[character] = hold.pull();
}

fn update(f: *z.Frame, s: *State) void {
    const gl: *z.WgpuGl = f.gl;
    const dt: f32 = f.time.delta_time;
    const model: *const rbt.Model = &s.imported.model;
    // The runs' logs and statuses read again every few seconds (`CurvesRefresh`).
    if (comptime !is_browser) {
        s.since_runs_read_seconds += dt;
        const is_read_due: bool = s.since_runs_read_seconds >= s.curves_refresh.interval_seconds;
        if (is_read_due) {
            readRuns(s, native_os.servicesIo());
            followNewestPolicy(s, native_os.servicesIo());
        }
        watchStartedTrainers(s);
    }
    // The character moves at real time whatever the frame rate, and never faster (`stepShowForFrame`) - his episodes
    // restarted as they end, or only when asked (`State.resets_automatically`).
    if (s.shown) |*shown| {
        // A fall ends no episode while his get-ups take falls: he lies where he fell, for one to be sampled.
        const getups_take_falls: bool = s.getups != null and s.gives_getups;
        shown.show.fleet.options.restarts_episodes = s.resets_automatically and !getups_take_falls;
        const timestep: f32 = model.opt.timestep;
        stepShowForFrame(&shown.show, &shown.policy, &shown.clock, timestep, dt);
        // His get-ups, after the frame's steps: a lie down and still given one, a played one left for home.
        if (comptime !is_browser) {
            if (s.getups) |getups| {
                getups.update(s.gpa, &shown.show, timestep, s.gives_getups);
            }
        }
    } else if (makerAlone(s)) |maker| {
        maker.stepForFrame(dt);
    } else if (s.chunk_show) |*show| {
        // The DynaFlow+ show: a decision at most a frame, on its own clock (`lab.ChunkShow.stepForFrame`), each
        // timed - those that draw a chunk apart (`ChunkTiming`).
        show.fleet.options.restarts_episodes = s.resets_automatically;
        const character: usize = 0;
        const draws_chunk: bool = show.drawsChunkNext(character);
        const started_ms: f64 = z.wgpu.nowMs();
        const decided: bool = show.stepForFrame(dt);
        if (decided) {
            s.chunk_timing.add(_f32(z.wgpu.nowMs() - started_ms), draws_chunk);
            s.spent_lately.see(show.fleet);
        }
    }

    z.clearViewport(f, s.look.background);
    defer s.ui_host.render(f);
    const panel: PanelCapture = drawPanel(s, f);
    startPendingMode(s);
    // The space bar resets the character, when no text field is being typed in.
    if (!panel.keyboard and z.isKeyPressed(f.input, .space)) {
        resetShownCharacter(s);
    }
    // The hand, before the camera (`updateHold`): a press on the character is the hand's, anywhere else the camera's.
    const camera_before: Camera3D = s.cam.camera(s.orbit_options);
    // What he is asked, for his next frames or his next decision, by whoever moves him.
    if (s.chunk_mode.isAsked()) {
        const input: CharacterInput = askedInput(s, f, camera_before, panel);
        const waits: bool = if (s.chunk_show) |*show| show.risesByItself() else false;
        if (s.motion_maker) |maker| {
            // His follower down and left to himself, he is asked nothing: he stands and waits.
            maker.input = if (waits) .{} else input;
        }
        if (s.chunk_show) |*show| {
            show.wish = .{
                .input = input,
                .noise_share = s.noise_share,
                .steps = s.looks,
            };
        }
    } else {
        s.thumb = null;
    }
    const thumb_has_pointer: bool = s.thumb != null;
    if (s.push_asked) {
        s.push_asked = false;
        pushShownCharacter(s, camera_before);
    }
    updateHold(s, f, camera_before, panel.pointer or thumb_has_pointer);
    // The camera follows the character, whom the dance carries around the room: it orbits his root, eased toward it
    // (`CameraFollow`) - but stays put while a hand holds him, so the hand's plane stays where the pointer sees it.
    const drawn_character: ?*const rbt.Data = drawnCharacter(s);
    if (drawn_character) |character| {
        const root_body: usize = 1;
        // A phone's panel covers the top of the screen: the orbit's centre over his head brings him under it.
        const is_phone: bool = is_browser and ui.Ui.isNarrow(f.window.widthf());
        const over_him: f32 = if (is_phone) 0.7 else 0;
        const root_drawn: Vec = yUpOf(character.body_positions[root_body]) + vec(0, over_him, 0);
        if (s.hold == null) {
            const eased_share: f32 = s.camera_follow.shareClosedIn(dt);
            s.cam.target += (root_drawn - s.cam.target) * splat(eased_share);
        }
    }
    const camera_blocked: bool = panel.pointer or thumb_has_pointer or s.hold != null;
    const cam: Camera3D = s.cam.update(f, camera_blocked, s.orbit_options);
    z.beginMode3D(gl, cam);
    const goes_over_steps: bool = s.shown == null and s.steps.height != .none;
    if (goes_over_steps) {
        s.steps.draw(gl, &s.meshes.cube, zUpOf(s.cam.target), .{ s.look.floor, s.look.other_steps });
    } else {
        z.drawGrid(gl, 20, 0.5);
        drawFloor(gl, &s.meshes.cube, &s.transform, s.floor, s.look.floor);
    }
    if (drawn_character) |character_drawn| {
        drawRobot(gl, model, &s.meshes, &s.transform, character_drawn, s.look.character);
    }
    if (shownFleet(s)) |fleet| {
        // The reference, where the character should be - the dance, or the motion ahead of him, placed where the fleet
        // places it (`robot_track.Fleet.referenceAt`) - while he tracks one.
        const character: usize = 0;
        const rises_by_himself: bool = if (s.chunk_show) |*show| show.risesByItself() else false;
        // Helped, he is a few centimetres from it: the two would be drawn in one another.
        const has_reference: bool = s.chunk_mode == .track or (s.chunk_mode.isFollowed() and !s.is_helped);
        const tracks_reference: bool = s.shown != null or (has_reference and !rises_by_himself);
        if (tracks_reference) {
            const reference_clip: *const dance.Clip = fleet.clips[fleet.clip_of[character]];
            fleet.referenceAt(reference_clip, character);
            @memcpy(s.ghost.joint_positions, fleet.reference.data.joint_positions);
            s.ghost.stage = .stale;
            rbt.kinematics(model, &s.ghost);
            drawRobot(gl, model, &s.meshes, &s.transform, &s.ghost, s.look.reference);
        }
        // The hand: a line from the grabbed point to where the pointer has it, and a bead at the end.
        if (s.hold) |hold| {
            const grabbed_point: Vec = hold.pull().point(&fleet.data[0]);
            const bead: z.SphereDesc = .{ .radius = 0.03, .rings = 8, .slices = 8, .color = s.look.hand };
            z.drawLine3D(gl, yUpOf(grabbed_point), yUpOf(hold.target), s.look.hand);
            z.drawSphere(gl, yUpOf(hold.target), bead);
        }
    }
    z.endMode3D(gl);
}

pub const app: z.AppSpec(State) = .{
    .config = .{
        .window = .{
            .title = "zimr - the training lab",
            .width = 960,
            .height = 540,
            .scale_mode = .responsive,
            .depth_format = .depth24_plus,
        },
    },
    .init = initState,
    .memory = .managed,
    .deinit = deinit,
    .update = update,
};
