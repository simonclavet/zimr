//! examples/motion_matching - flomo's motion matching, native to zimr (`src/notes/motion_matching_plan.md`): a
//! character that walks where a stick points, each of its poses taken from captured motion.
//!
//! TWO VIEWS OF ONE DATABASE.
//! * STEER (MM6): the character (`motion_matching.Controller`). One stick asks it to go somewhere and another to face
//!   somewhere: a gamepad's, the keys', or the two drawn on the glass, for thumbs or a mouse (`steering.zig` has their
//!   rules). Its feet are held to the ground (MM5). It moves by a small starter set of LAFAN1 (D3) until a file is
//!   dropped. How it moves is the user's to set: how far it is steered to what the sticks ask, how hard it may
//!   accelerate, how often it searches, the captures' mirror images played too (`drawMovingControls`).
//! * TAKES (MM2v): the takes themselves, one at a time, as capsules on the ground, with the anchor under the figure,
//!   the anchor's future path, the aim, and the joints its roles were given to. Its check is by eye: the figure the
//!   right size, standing up, the anchor under the body, the path ahead where it walks.
//!
//! Drop BVH or FBX files onto the page, or tap Load. Each is read in a JOB (`kernels.zig`, D2 - on a Web Worker in a
//! browser, a thread natively, so a long take does not freeze the page): its capture read
//! (`codecs.bvh.readDroppedCapture`), its roles found by name, its take read at its unit and turned from its up axis,
//! and prepared exactly as the motion database prepares it (`motion_matching.readDrop`). The page adds what lands to
//! its database. A file that cannot be a character is listed with the reason (a missing role, a broken leg chain).

const std = @import("std");
const Allocator = std.mem.Allocator;
const bufPrint = std.fmt.bufPrint;
const copyForwards = std.mem.copyForwards;
const sliceAsBytes = std.mem.sliceAsBytes;
const z = @import("zimr");
const zm = @import("zm");
const assets = @import("assets");
const common = @import("example_common");
const kernels = @import("kernels.zig");
const steering = @import("steering.zig");
const ui = z.ui_real;
const jobs = z.jobs;
const mm = z.motion_matching;
const character_flow = z.character_flow;
const bvh = z.codecs.bvh;

const Vec = zm.Vec;
const Vec2 = zm.Vec2;
const Quat = zm.Quat;
const Color = zm.Color;
const Camera3D = zm.Camera3D;
const vec = zm.vec;
const splat = zm.splat;
const sinRad = zm.sinRad;
const cosRad = zm.cosRad;
const clamp = zm.clamp;
const length3 = zm.length3;
const lerpOverTime = zm.lerpOverTime;
const _f32 = zm._f32;
const _i32 = zm._i32;
const _usize = zm._usize;
const assertf = zm.assertf;

pub const panic = std.debug.FullPanic(common.reportPanic);

const atkinson_mono_ttf = @embedFile("atkinson_mono_ttf");

/// A TAKE THE PAGE COMES WITH, read exactly as a dropped file is, in a job.
const Starter = struct {
    name: []const u8,
    bytes: []const u8,
};

/// WHAT THE CHARACTER MOVES BY UNTIL A FILE IS DROPPED (D3): three minutes of LAFAN1 on Geno, at 30 fps and without
/// fingers - how they were chosen is in `assets/mocap/lafan1/starter/README.md`.
const starters = [_]Starter{
    .{ .name = "strolling (LAFAN1)", .bytes = assets.starter_walk_from_3s.bytes() },
    .{ .name = "walking (LAFAN1)", .bytes = assets.starter_walk_from_45s.bytes() },
    .{ .name = "jogging (LAFAN1)", .bytes = assets.starter_run_from_15s.bytes() },
    .{ .name = "running (LAFAN1)", .bytes = assets.starter_run_from_120s.bytes() },
};

const screen_w: i32 = 1100;
const screen_h: i32 = 760;

/// A phone, upright or on its side: a glass with no room for the panel's longer texts beside the sticks.
fn isPhone(viewport_w: f32, viewport_h: f32) bool {
    const shortest_desktop_height: f32 = 480;
    return ui.Ui.isNarrow(viewport_w) or viewport_h < shortest_desktop_height;
}

/// Whether the glass is tall enough for the panel and the character both. A page's box on a phone is under 200 pixels
/// tall: there the panel would cover the character and the two sticks.
fn hasRoomForPanel(viewport_h: f32) bool {
    const shortest_height: f32 = 300;
    return viewport_h >= shortest_height;
}

/// The most of the user's own files on the page at once, read or being read.
const max_user_files: usize = 16;
/// The most takes on the page: those, and the starters they take the place of.
const max_takes: usize = max_user_files + starters.len;
const max_refusals: usize = 8;

/// The most jobs reading at once: each holds a buffer of `kernels.max_result_bytes` while it runs.
const max_running_jobs: usize = 2;

/// WHAT THE PAGE SHOWS: the character steered, or the takes it moves by.
const View = enum(u8) { steer, takes };

/// The unit choice's name on its button.
fn unitLabel(choice: mm.UnitChoice) []const u8 {
    return switch (choice) {
        .auto => "auto",
        .metres => "m",
        .centimetres => "cm",
        .inches => "inch",
        .feet => "feet",
    };
}

/// The up-axis choice's name on its button.
fn upLabel(choice: mm.UpChoice) []const u8 {
    return switch (choice) {
        .auto => "auto",
        .y_up => "y up",
        .z_up => "z up",
    };
}

/// A short text kept in a fixed buffer: a file's name, a refusal's reason.
const Label = struct {
    bytes: [96]u8 = @splat(0),
    len: usize = 0,

    fn of(comptime format: []const u8, args: anytype) Label {
        var label: Label = .{};
        const written: []const u8 = bufPrint(&label.bytes, format, args) catch label.bytes[0..];
        label.len = written.len;
        return label;
    }

    fn text(label: *const Label) []const u8 {
        return label.bytes[0..label.len];
    }
};

/// A FILE THE PAGE WAS GIVEN, or one it came with: its name and its bytes, kept so that a change of the unit or of the
/// up axis can read it again; and when it was put on the list, on the platform's clock (`queueDrop`).
const Drop = struct {
    name: Label,
    bytes: []u8,
    is_starter: bool,
    queued_at_milliseconds: f64 = 0,
};

/// A TAKE ON THE PAGE: its file, its take with its roles - whose poses the takes view plays - the unit and up axis it
/// was read in, and where its prepared take sits in the database. And what it took (the plan's gate M-G3): the seconds
/// from its bytes' coming (`queueDrop`) until the character could move by it, and the longest that a step of its
/// landing held the page's frame, in milliseconds (`landNextDrop`).
const ViewedTake = struct {
    drop: Drop,
    roled: mm.RoledTake,
    units_per_metre: f32,
    up_axis: bvh.UpAxis,
    up_axis_declared: bool,
    database_take: usize,
    seconds_to_control: f32 = 0,
    longest_hold_milliseconds: f32 = 0,
};

/// THE STEPS OF A LANDING (`landNextDrop`), a frame each.
const LandingStep = enum {
    /// The job's result copied into the page's memory, once it is there: 32 MB for a 4-minute take.
    collect,
    /// Its bytes read back as a take and its prepared one (`mm.readDropReading`).
    read_back,
    /// The take added to the page and to its database, whose every row is made again (`landDrop`).
    add,
};

/// A FILE BEING READ, or waiting to be. When its turn comes it has a job (`startReading`), and once the job's result is
/// read back it has its reading instead (`landNextDrop`).
const PendingDrop = struct {
    drop: Drop,
    job: ?jobs.Job = null,
    reading: ?mm.DropReading = null,
    /// The longest that a step of its landing has held the page's frame, so far.
    longest_hold_milliseconds: f32 = 0,

    fn isUnderWay(pending: *const PendingDrop) bool {
        return pending.job != null or pending.reading != null;
    }

    /// The step that brings it in next, once it is under way.
    fn nextStep(pending: *const PendingDrop) LandingStep {
        const job: *const jobs.Job = if (pending.job) |*its_job| its_job else return .add;
        return if (job.result == null) .collect else .read_back;
    }

    /// Its job and its reading let go. Its bytes stay.
    fn stop(pending: *PendingDrop, gpa: Allocator) void {
        if (pending.job) |*job| {
            job.deinit();
        }
        if (pending.reading) |*reading| {
            reading.deinit(gpa);
        }
        pending.job = null;
        pending.reading = null;
    }
};

/// THE SEARCH's TREE BEING BUILT (`kernels.buildTreeJob`), and which of the database's tables it is of
/// (`mm.SearchTable.version`).
const PendingTree = struct {
    job: jobs.Job,
    table_version: u32,
};

/// WHAT THE HANDS ASK, as meant (`steering.stickOf`): the stick that walks, and the one that aims.
const Sticks = struct {
    move: Vec2 = .{ 0, 0 },
    aim: Vec2 = .{ 0, 0 },
};

const State = struct {
    ui_host: z.UiHost,
    font: z.Font,
    cam: z.OrbitCamera,
    gpa: Allocator,
    view: View = .steer,

    /// Its tree is the page's to build, in a job (`startTree`, `landTree`).
    database: mm.Database = .{ .features = .{}, .tree_builder = .owner },
    pending_tree: ?PendingTree = null,
    /// The table whose tree could not be built, which is not asked for again: its searches read every row.
    table_without_a_tree: ?u32 = null,
    /// What the character's searches work in, with room for the last tree that landed; the reading of every row, which
    /// is what a database without its tree does, needs none.
    search_heap: mm.SearchHeap = .{ .lower_bounds = &.{}, .nodes = &.{} },
    takes: [max_takes]ViewedTake = undefined,
    take_count: usize = 0,
    /// The files to read, in the order they came - which is the order they land in (`landNextDrop`).
    pending: [max_takes]PendingDrop = undefined,
    pending_count: usize = 0,
    refusals: [max_refusals]Label = undefined,
    refusal_count: usize = 0,
    selected: usize = 0,

    /// THE CHARACTER, made once a frame of the database can be searched, and again when the database starts over.
    controller: ?mm.Controller = null,
    /// How fast the stick pushed all the way asks it to go, in m/s: the fast end of the takes' own motion (D14), until
    /// the user moves it.
    full_speed: f32 = 1,
    full_speed_is_the_takes: bool = true,
    fingers: steering.Fingers = .{},
    sticks: Sticks = .{},
    wanted_velocity: Vec = splat(0),
    wanted_aim: Vec = splat(0),
    /// How the character moves, as the panel has it (`drawMovingControls`): given to the controller before each step.
    settings: mm.ControllerSettings = .{},
    show_asked: bool = true,

    unit_choice: mm.UnitChoice = .auto,
    up_choice: mm.UpChoice = .auto,
    play_time: f32 = 0,
    playing: bool = true,
    follow: bool = true,
    show_anchor: bool = true,
    show_path: bool = true,
    show_aim: bool = true,

    /// One frame of forward kinematics, sized for the largest skeleton seen.
    positions: []Vec = &.{},
    rotations: []Quat = &.{},

    /// The panel's corners as last drawn, which say whether a finger lands on it; and its sections, open or not.
    panel_min: Vec2 = .{ 0, 0 },
    panel_max: Vec2 = .{ 0, 0 },
    /// The user has asked for the panel on a glass with no room for it (`hasRoomForPanel`).
    panel_is_asked_for: bool = false,
    shows_how_to: bool = true,
    shows_settings: bool = false,
    shows_search: bool = false,
    shows_files: bool = false,
};

/// Notes a file that could not be read or be a character, with its reason; the oldest goes when the list is full.
fn refuse(s: *State, comptime format: []const u8, args: anytype) void {
    const list_is_full: bool = s.refusal_count == max_refusals;
    if (list_is_full) {
        copyForwards(Label, s.refusals[0 .. max_refusals - 1], s.refusals[1..max_refusals]);
        s.refusal_count -= 1;
    }
    s.refusals[s.refusal_count] = .of(format, args);
    s.refusal_count += 1;
}

/// The reason a drop's reading gives for not being a character, noted (`refuse`).
fn refuseReading(s: *State, name: []const u8, reading: *const mm.DropReading) void {
    switch (reading.*) {
        .character => {},
        .unreadable => |*unreadable| {
            refuse(s, "{s}: {s} (line {d})", .{ name, unreadable.errorName(), unreadable.line });
        },
        .missing => |role| refuse(s, "{s}: no {s}", .{ name, @tagName(role) }),
        .not_in_chain => |role| refuse(s, "{s}: its {s} is not in its leg's chain", .{ name, @tagName(role) }),
        .too_short => |frame_count| refuse(s, "{s}: {d} frame, too short to move", .{ name, frame_count }),
    }
}

/// Grows the forward-kinematics scratch to `joint_count` joints.
fn fitScratch(s: *State, gpa: Allocator, joint_count: usize) !void {
    const fits: bool = s.positions.len >= joint_count;
    if (fits) {
        return;
    }
    const positions: []Vec = try gpa.alloc(Vec, joint_count);
    errdefer gpa.free(positions);
    const rotations: []Quat = try gpa.alloc(Quat, joint_count);
    gpa.free(s.positions);
    gpa.free(s.rotations);
    s.positions = positions;
    s.rotations = rotations;
}

/// The tree being built given up: another table's, or no table's any more. A worker already on it goes on to the end,
/// and what it hands back is dropped (`jobs.Job.deinit`).
fn cancelTree(s: *State) void {
    if (s.pending_tree) |*pending| {
        pending.job.deinit();
        s.pending_tree = null;
    }
}

/// Every take on the page let go - its take, its bytes - and the database and the character made of them.
fn clearTakes(s: *State, gpa: Allocator) void {
    for (s.takes[0..s.take_count]) |*viewed| {
        viewed.roled.deinit(gpa);
        gpa.free(viewed.drop.bytes);
    }
    s.take_count = 0;
    s.selected = 0;
    if (s.controller) |*controller| {
        controller.deinit(gpa);
        s.controller = null;
    }
    cancelTree(s);
    s.table_without_a_tree = null;
    s.database.deinit(gpa);
    s.database = .{ .features = .{}, .tree_builder = .owner };
}

/// How many of the user's own files are on the page, read or being read.
fn userFileCount(s: *const State) usize {
    var count: usize = 0;
    for (s.takes[0..s.take_count]) |*viewed| {
        if (!viewed.drop.is_starter) {
            count += 1;
        }
    }
    for (s.pending[0..s.pending_count]) |*pending| {
        if (!pending.drop.is_starter) {
            count += 1;
        }
    }
    return count;
}

/// A FILE PUT ON THE LIST, to be read in its turn (`startReading`). Its bytes are the page's from here: kept until it
/// is let go, and freed now when the page has as many files as it takes.
fn queueDrop(s: *State, gpa: Allocator, drop: Drop) void {
    const has_room: bool = drop.is_starter or userFileCount(s) < max_user_files;
    if (!has_room) {
        refuse(s, "{s}: {d} files already", .{ drop.name.text(), max_user_files });
        gpa.free(drop.bytes);
        return;
    }
    s.pending[s.pending_count] = .{ .drop = drop };
    s.pending[s.pending_count].drop.queued_at_milliseconds = z.monotonicMilliseconds();
    s.pending_count += 1;
}

/// The file at `index` of the ones to read taken off the list, the others keeping their order.
fn removePending(s: *State, index: usize) void {
    copyForwards(PendingDrop, s.pending[index .. s.pending_count - 1], s.pending[index + 1 .. s.pending_count]);
    s.pending_count -= 1;
}

/// THE FIRST FILES OF THE LIST HANDED TO JOBS (`kernels.readDropJob`), at most `max_running_jobs` at a time, to be read
/// at the page's unit and up-axis choices. Their aim is the hips' forward: with no aim asked the character faces the
/// way it goes, and by the direction from the head to the hand, flomo's, it walked some headings backwards. A file no
/// job can take is refused.
fn startReading(s: *State, gpa: Allocator) void {
    const header: kernels.DropHeader = .{ .units = s.unit_choice, .up = s.up_choice, .aim_from = .hips };
    var index: usize = 0;
    while (index < @min(s.pending_count, max_running_jobs)) {
        const pending: *PendingDrop = &s.pending[index];
        if (pending.isUnderWay()) {
            index += 1;
            continue;
        }
        pending.job = kernels.registry.submit(gpa, kernels.readDropJob, header, pending.drop.bytes) catch |err| {
            refuse(s, "{s}: {s}", .{ pending.drop.name.text(), @errorName(err) });
            gpa.free(pending.drop.bytes);
            removePending(s, index);
            continue;
        };
        index += 1;
    }
}

/// A READING LANDED: a character added to the database and to the page, its bytes kept with it; a file that is no
/// character noted with its reason, its bytes freed. The database starts over for the user's first character, which
/// takes the starters' place (D3), and for one of another skeleton (D15). The file and what was read of it are the
/// page's or gone from here, on an error too. Returns whether it is a take of the page's.
fn landDrop(
    s: *State,
    gpa: Allocator,
    drop: Drop,
    landed_reading: mm.DropReading,
) !bool {
    var bytes_are_kept: bool = false;
    defer {
        if (!bytes_are_kept) {
            gpa.free(drop.bytes);
        }
    }
    var reading: mm.DropReading = landed_reading;
    const is_a_character: bool = reading == .character;
    if (!is_a_character) {
        refuseReading(s, drop.name.text(), &reading);
        reading.deinit(gpa);
        return false;
    }
    var roled: mm.RoledTake = reading.character.roled;
    var prepared: mm.PreparedTake = reading.character.prepared;
    errdefer roled.deinit(gpa);
    fitScratch(s, gpa, roled.take.skeleton.jointCount()) catch |err| {
        prepared.deinit(gpa);
        return err;
    };
    const starters_are_on: bool = s.take_count > 0 and s.takes[0].drop.is_starter;
    const takes_their_place: bool = starters_are_on and !drop.is_starter;
    if (takes_their_place) {
        clearTakes(s, gpa);
    }
    s.database.addTake(gpa, prepared) catch |err| switch (err) {
        error.OtherSkeleton => {
            clearTakes(s, gpa);
            s.database.addTake(gpa, prepared) catch |again| {
                prepared.deinit(gpa);
                return again;
            };
        },
        error.OutOfMemory => {
            prepared.deinit(gpa);
            return err;
        },
    };
    s.takes[s.take_count] = .{
        .drop = drop,
        .roled = roled,
        .units_per_metre = reading.character.units_per_metre,
        .up_axis = reading.character.up_axis,
        .up_axis_declared = reading.character.up_axis_declared,
        .database_take = s.database.takes.items.len - 1,
    };
    bytes_are_kept = true;
    s.selected = s.take_count;
    s.take_count += 1;
    s.play_time = 0;
    return true;
}

/// THE CHARACTER MADE, if there is none and a frame of the database can be searched. One already made goes on, with the
/// takes that were added.
fn makeCharacter(s: *State, gpa: Allocator) !void {
    const can_be_steered: bool = s.database.tables[0].frames.len > 0;
    const is_needed: bool = can_be_steered and s.controller == null;
    if (is_needed) {
        s.controller = try mm.Controller.init(gpa, &s.database, .{});
    }
}

/// THE STICK'S FULL SPEED READ FROM THE TAKES, the fast end of their own motion (D14), unless the user has set it.
fn readFullSpeed(s: *State, gpa: Allocator) !void {
    if (s.full_speed_is_the_takes) {
        const fast_share: f32 = 0.95;
        s.full_speed = try s.database.movingSpeed(gpa, 0, fast_share) orelse 1;
    }
}

/// THE LAST STEP OF A LANDING, begun at `step_starts`: the reading added (`landDrop`), the character made if there is
/// none, the stick's full speed read again, and what the landing took noted with the take.
fn addReading(
    s: *State,
    gpa: Allocator,
    landing: PendingDrop,
    step_starts: f64,
) void {
    const drop: Drop = landing.drop;
    const is_a_take: bool = landDrop(s, gpa, drop, landing.reading.?) catch |err| failed: {
        refuse(s, "{s}: {s}", .{ drop.name.text(), @errorName(err) });
        break :failed false;
    };
    if (!is_a_take) {
        return;
    }
    makeCharacter(s, gpa) catch |err| {
        refuse(s, "the character: {s}", .{@errorName(err)});
    };
    readFullSpeed(s, gpa) catch |err| {
        refuse(s, "the stick's full speed: {s}", .{@errorName(err)});
    };
    const step_ends: f64 = z.monotonicMilliseconds();
    const viewed: *ViewedTake = &s.takes[s.take_count - 1];
    viewed.seconds_to_control = _f32((step_ends - drop.queued_at_milliseconds) / 1000);
    viewed.longest_hold_milliseconds = @max(landing.longest_hold_milliseconds, _f32(step_ends - step_starts));
}

/// The first file of the list refused, for `reason`, and let go.
fn refuseNextDrop(s: *State, gpa: Allocator, reason: []const u8) void {
    const pending: *PendingDrop = &s.pending[0];
    refuse(s, "{s}: {s}", .{ pending.drop.name.text(), reason });
    pending.stop(gpa);
    gpa.free(pending.drop.bytes);
    removePending(s, 0);
}

/// THE FIRST FILE OF THE LIST BROUGHT IN, a step a frame (`LandingStep`): for a long take each step holds the page some
/// 10 to 30 ms, and all of them in one frame held it for a tenth of a second. The files land in the list's order,
/// whichever job ends first, so that the same files make the same database, row for row. A job that failed is noted
/// with its kernel's error.
fn landNextDrop(s: *State, gpa: Allocator) void {
    const is_under_way: bool = s.pending_count > 0 and s.pending[0].isUnderWay();
    if (!is_under_way) {
        return;
    }
    const pending: *PendingDrop = &s.pending[0];
    const step_starts: f64 = z.monotonicMilliseconds();
    switch (pending.nextStep()) {
        .collect => {
            const job: *jobs.Job = &pending.job.?;
            _ = job.poll() catch |err| {
                const kernel_error: []const u8 = job.errorName();
                refuseNextDrop(s, gpa, if (kernel_error.len > 0) kernel_error else @errorName(err));
                return;
            };
        },
        .read_back => {
            const job: *jobs.Job = &pending.job.?;
            pending.reading = mm.readDropReading(gpa, job.result.?) catch |err| {
                refuseNextDrop(s, gpa, @errorName(err));
                return;
            };
            job.deinit();
            pending.job = null;
        },
        .add => {
            const landing: PendingDrop = pending.*;
            removePending(s, 0);
            addReading(s, gpa, landing, step_starts);
            return;
        },
    }
    const held_milliseconds: f32 = _f32(z.monotonicMilliseconds() - step_starts);
    pending.longest_hold_milliseconds = @max(pending.longest_hold_milliseconds, held_milliseconds);
}

/// The tree of the database's present table given up for good, with its reason: its searches go on reading every row.
fn refuseTree(s: *State, reason: []const u8) void {
    refuse(s, "the search's tree: {s}", .{reason});
    s.table_without_a_tree = s.database.tables[0].version;
    cancelTree(s);
}

/// THE SEARCH's TREE ASKED OF A JOB (`kernels.buildTreeJob`) once every file on the list has landed, so that a drop of
/// many files builds one. The character is steered meanwhile: until the tree comes a search reads every row, and
/// answers the same. With no job free it is asked for again next frame.
fn startTree(s: *State, gpa: Allocator) void {
    const table: *const mm.SearchTable = s.database.searchTable(0);
    const lacks_its_tree: bool = table.frames.len > 0 and table.tree == null;
    const was_given_up: bool = s.table_without_a_tree == table.version;
    const is_wanted: bool = lacks_its_tree and !was_given_up and s.pending_tree == null and s.pending_count == 0;
    if (!is_wanted) {
        return;
    }
    const header: kernels.TreeHeader = .{ .row_width = @intCast(table.width) };
    const row_bytes: []const u8 = sliceAsBytes(table.rows);
    const job: jobs.Job = kernels.registry.submit(gpa, kernels.buildTreeJob, header, row_bytes) catch |err| {
        const no_job_is_free: bool = err == error.QueueFull;
        if (!no_job_is_free) {
            refuseTree(s, @errorName(err));
        }
        return;
    };
    s.pending_tree = .{ .job = job, .table_version = table.version };
}

/// THE TREE COLLECTED once its job lands, and given to the database (`mm.SearchTable.installTree`). The database has
/// changed since if a take was added: that tree is dropped, and `startTree` asks for the new table's.
fn landTree(s: *State, gpa: Allocator) void {
    const pending: *PendingTree = if (s.pending_tree) |*pending_tree| pending_tree else return;
    const table: *mm.SearchTable = &s.database.tables[0];
    const is_of_this_table: bool = pending.table_version == table.version;
    if (!is_of_this_table) {
        cancelTree(s);
        return;
    }
    const polled: ?[]const u8 = pending.job.poll() catch |err| {
        const kernel_error: []const u8 = pending.job.errorName();
        refuseTree(s, if (kernel_error.len > 0) kernel_error else @errorName(err));
        return;
    };
    const tree_bytes: []const u8 = polled orelse return;
    var tree: mm.SearchTree = mm.readSearchTree(gpa, tree_bytes) catch |err| {
        refuseTree(s, @errorName(err));
        return;
    };
    const its_heap: mm.SearchHeap = tree.makeScratch(gpa) catch |err| {
        tree.deinit(gpa);
        refuseTree(s, @errorName(err));
        return;
    };
    s.search_heap.deinit(gpa);
    s.search_heap = its_heap;
    const is_taken: bool = table.installTree(gpa, tree, pending.table_version);
    assertf(is_taken, @src(), "landTree: the tree of table {d} was not taken by it", .{table.version});
    cancelTree(s);
}

/// Every file read again at the page's unit and up-axis choices, after a change of either: the takes on the page let go
/// and their bytes put on the list again, before the ones still on it.
fn rereadAll(s: *State, gpa: Allocator) void {
    var drops: [max_takes]Drop = undefined;
    var drop_count: usize = 0;
    for (s.takes[0..s.take_count]) |*viewed| {
        viewed.roled.deinit(gpa);
        drops[drop_count] = viewed.drop;
        drop_count += 1;
    }
    for (s.pending[0..s.pending_count]) |*pending| {
        pending.stop(gpa);
        drops[drop_count] = pending.drop;
        drop_count += 1;
    }
    // the takes' own memory is let go or kept in `drops`: the rest goes with an empty list
    s.take_count = 0;
    s.pending_count = 0;
    clearTakes(s, gpa);
    for (drops[0..drop_count]) |drop| {
        queueDrop(s, gpa, drop);
    }
}

/// Drains the files dropped or picked since the last frame (`z.userfile`), as mocap_viewer does: each put on the list,
/// or refused with its reason.
fn pollUserFiles(s: *State, gpa: Allocator) void {
    while (z.userfile.pendingCount() > 0) {
        var name_buffer: [64]u8 = @splat(0);
        const name_length: usize = z.userfile.nextName(&name_buffer);
        const name: []const u8 = if (name_length > 0) name_buffer[0..name_length] else "dropped file";
        const size: usize = z.userfile.nextSize();
        const is_empty: bool = size == 0;
        if (is_empty) {
            refuse(s, "{s}: empty", .{name});
            z.userfile.discardNext();
            continue;
        }
        const is_too_large: bool = size > kernels.max_drop_bytes;
        if (is_too_large) {
            refuse(s, "{s}: over {d} MB", .{ name, kernels.max_drop_bytes >> 20 });
            z.userfile.discardNext();
            continue;
        }
        const buffer: []u8 = gpa.alloc(u8, size) catch {
            refuse(s, "{s}: no memory for {d} bytes", .{ name, size });
            z.userfile.discardNext();
            continue;
        };
        const read: usize = z.userfile.readNext(buffer);
        const read_whole: bool = read == size;
        if (!read_whole) {
            refuse(s, "{s}: read {d} of {d} bytes", .{ name, read, size });
            gpa.free(buffer);
            // A read of nothing leaves the file waiting; any other read has already taken it off the queue.
            const file_still_waits: bool = read == 0;
            if (file_still_waits) {
                z.userfile.discardNext();
            }
            continue;
        }
        queueDrop(s, gpa, .{ .name = .of("{s}", .{name}), .bytes = buffer, .is_starter = false });
    }
}

/// What the camera looks at, seen from the anchor: about the figure's middle.
const eye_level: Vec = vec(0, 0.9, 0);

/// Where the camera begins, in radians: aside of the light by 60 degrees, so that the figure is shaded and its shadow
/// falls beside it, and a little above.
const first_yaw: f32 = -0.4;
const first_pitch: f32 = 0.35;

fn initState(gpa: Allocator, f: *z.Frame, s: *State) !void {
    const font: z.Font = try z.loadFont(f, gpa, atkinson_mono_ttf, 20);
    s.* = .{
        .font = font,
        .ui_host = z.UiHost.init(gpa, font),
        .cam = .{ .target = eye_level, .distance = 4.0, .yaw = first_yaw, .pitch = first_pitch },
        .gpa = gpa,
        .shows_how_to = !isPhone(f.window.widthf(), f.window.heightf()),
    };
    for (starters) |starter| {
        const bytes: []u8 = try gpa.dupe(u8, starter.bytes);
        const label: Label = .of("{s}", .{starter.name});
        queueDrop(s, gpa, .{ .name = label, .bytes = bytes, .is_starter = true });
    }
}

fn deinit(gpa: Allocator, s: *State) void {
    for (s.pending[0..s.pending_count]) |*pending| {
        pending.stop(gpa);
        gpa.free(pending.drop.bytes);
    }
    s.pending_count = 0;
    clearTakes(s, gpa);
    s.database.deinit(gpa);
    s.search_heap.deinit(gpa);
    gpa.free(s.positions);
    gpa.free(s.rotations);
    z.unloadFont(gpa, s.font);
    s.ui_host.deinit();
}

const bone_color: Color = .{ .r = 120, .g = 200, .b = 255, .a = 255 };
const anchor_color: Color = .{ .r = 255, .g = 170, .b = 90, .a = 255 };
const path_color: Color = .{ .r = 150, .g = 255, .b = 150, .a = 255 };
const aim_color: Color = .{ .r = 255, .g = 130, .b = 200, .a = 255 };
const sky_color: Color = .{ .r = 16, .g = 18, .b = 24, .a = 255 };
const ground_color: Color = .{ .r = 50, .g = 54, .b = 64, .a = 255 };
const line_color: Color = .{ .r = 58, .g = 62, .b = 74, .a = 255 };
const strong_line_color: Color = .{ .r = 82, .g = 88, .b = 104, .a = 255 };
const shadow_color: Color = .{ .r = 28, .g = 30, .b = 37, .a = 255 };
const stick_rim_color: Color = .{ .r = 255, .g = 255, .b = 255, .a = 70 };
const stick_knob_color: Color = .{ .r = 255, .g = 255, .b = 255, .a = 110 };

/// The feet of the takes stand at height 0. What lies flat under them lies a few millimetres apart, so that no two of
/// them fight over a pixel: the ground, its lines, the shadows, and the marks.
const ground_height: f32 = -0.015;
const line_height: f32 = -0.01;
const shadow_height: f32 = -0.005;

/// The way the light goes that the 3D shader shades with (`src/shaders/cube3d_vs.zig`, `light_dir`): the shadows'.
const light_direction: Vec = vec(-0.36, -0.80, -0.48);

/// How quickly the camera's target follows the character (`lerpOverTime`): half the way in a tenth of a second.
const follow_rate: f32 = 10;

/// How thick a figure's bones are drawn.
const bone_radius: f32 = 0.035;

/// THE GROUND AROUND `around`, drawn 20 m each way: a flat floor and its lines, half a metre apart, every fourth one
/// brighter. It follows the character a whole square at a time, so that the lines stand still while it walks on.
fn drawGround(gl: *z.WgpuGl, around: Vec) void {
    const spacing: f32 = 0.5;
    const squares_each_way: i32 = 40;
    const reach: f32 = _f32(squares_each_way) * spacing;
    const column_here: i32 = @floor(around[0] / spacing);
    const row_here: i32 = @floor(around[2] / spacing);
    const center_x: f32 = _f32(column_here) * spacing;
    const center_z: f32 = _f32(row_here) * spacing;
    const floor_size: Vec2 = .{ 2 * reach, 2 * reach };
    z.drawPlane(gl, vec(center_x, ground_height, center_z), .{ .size = floor_size, .color = ground_color });
    var offset: i32 = -squares_each_way;
    while (offset <= squares_each_way) : (offset += 1) {
        const column: i32 = column_here + offset;
        const row: i32 = row_here + offset;
        const line_x: f32 = _f32(column) * spacing;
        const line_z: f32 = _f32(row) * spacing;
        const column_is_strong: bool = @mod(column, 4) == 0;
        const row_is_strong: bool = @mod(row, 4) == 0;
        z.drawLine3D(
            gl,
            vec(line_x, line_height, center_z - reach),
            vec(line_x, line_height, center_z + reach),
            if (column_is_strong) strong_line_color else line_color,
        );
        z.drawLine3D(
            gl,
            vec(center_x - reach, line_height, line_z),
            vec(center_x + reach, line_height, line_z),
            if (row_is_strong) strong_line_color else line_color,
        );
    }
}

/// A POSE ON THE GROUND: a capsule for each bone and a ball for the root, joint positions in the world; and each
/// capsule's shadow (`steering.capsuleShadow`), all of one colour, so that nothing shows where two overlap.
fn drawFigure(gl: *z.WgpuGl, parents: []const i32, positions: []const Vec) void {
    for (parents, 0..) |parent, joint| {
        const is_the_root: bool = parent < 0;
        if (is_the_root) {
            const root_ball: z.SphereDesc = .{
                .radius = 1.6 * bone_radius,
                .rings = 6,
                .slices = 8,
                .color = bone_color,
            };
            z.drawSphere(gl, positions[joint], root_ball);
            continue;
        }
        const from: Vec = positions[_usize(parent)];
        const to: Vec = positions[joint];
        const bone_has_length: bool = length3(to - from) > 1.0e-4;
        if (!bone_has_length) {
            continue;
        }
        z.drawCapsule(gl, from, to, bone_radius, 8, 4, bone_color);
        const corners: [steering.shadow_corner_count]Vec =
            steering.capsuleShadow(from, to, bone_radius, light_direction, shadow_height);
        for (1..corners.len - 1) |corner| {
            z.drawTriangle3D(gl, corners[0], corners[corner], corners[corner + 1], shadow_color);
        }
    }
}

/// THE ANCHOR on the floor: a disc, and a cone along the way it faces.
fn drawAnchor(gl: *z.WgpuGl, position: Vec, yaw: f32) void {
    const lifted: Vec = vec(0, 0.005, 0);
    const facing: Vec = vec(sinRad(yaw), 0, cosRad(yaw));
    z.drawCylinderBetween(gl, position, position + lifted, 0.12, 0.12, 24, anchor_color);
    z.drawCylinderBetween(gl, position + lifted, position + facing * splat(0.35), 0.05, 0, 12, anchor_color);
}

/// THE CHARACTER as it stands; then, as the panel sets them, its anchor, and what the sticks ask of it: where the
/// velocity asked would take it in half a second, and the way it is asked to face.
fn drawCharacter(s: *const State, gl: *z.WgpuGl, controller: *const mm.Controller) void {
    const first_take: mm.PreparedTake = s.database.takes.items[0];
    drawFigure(gl, first_take.skeleton.parents, controller.global_positions);
    if (s.show_anchor) {
        drawAnchor(gl, controller.anchor_position, controller.anchor_yaw);
    }
    if (s.show_asked) {
        const lifted: Vec = vec(0, 0.01, 0);
        const start: Vec = controller.anchor_position + lifted;
        const half_a_second: Vec = splat(0.5);
        z.drawCylinderBetween(gl, start, start + s.wanted_velocity * half_a_second, 0.04, 0, 12, path_color);
        const head: Vec = controller.global_positions[first_take.roles.head];
        z.drawLine3D(gl, head, head + s.wanted_aim * splat(0.6), aim_color);
    }
}

/// A STICK ON THE GLASS: how far it goes, and where it is - whichever device pushes it.
fn drawStick(gl: *z.WgpuGl, disc: steering.Disc, stick: Vec2) void {
    gl.circle(disc.center, disc.radius, .{ .color = stick_rim_color, .outline = 2 });
    // away from the user is up, and the glass's y goes down
    const knob: Vec2 = .{
        disc.center[0] + stick[0] * disc.radius,
        disc.center[1] - stick[1] * disc.radius,
    };
    gl.circle(knob, 0.4 * disc.radius, .{ .color = stick_knob_color });
}

/// The selected take's frame at the play clock, looping.
fn currentFrame(s: *const State, viewed: *const ViewedTake) usize {
    const take: character_flow.Take = viewed.roled.take;
    const frame: usize = @trunc(@max(s.play_time / take.frame_seconds, 0));
    return @min(frame, take.frame_count - 1);
}

/// THE TAKE AT `frame`: its pose through forward kinematics, drawn as the character is; then, as the panel sets them,
/// the anchor on the floor with its facing, the anchor's path a second ahead with its future times marked, and the aim
/// from the head.
fn drawTake(s: *State, gl: *z.WgpuGl, viewed: *const ViewedTake, frame: usize) void {
    const take: character_flow.Take = viewed.roled.take;
    const joint_count: usize = take.skeleton.jointCount();
    const positions: []Vec = s.positions[0..joint_count];
    const rotations: []Quat = s.rotations[0..joint_count];
    character_flow.forwardKinematics(
        take.skeleton.parents,
        take.local_positions[take.at(frame, 0)..][0..joint_count],
        take.local_rotations[take.at(frame, 0)..][0..joint_count],
        positions,
        rotations,
    );
    drawFigure(gl, take.skeleton.parents, positions);
    const prepared: mm.PreparedTake = s.database.takes.items[viewed.database_take];
    if (s.show_anchor) {
        drawAnchor(gl, prepared.anchor.positions[frame], prepared.anchor.yaws[frame]);
    }
    if (s.show_path) {
        const lifted: Vec = vec(0, 0.005, 0);
        const frames_ahead: usize = @trunc(1.0 / prepared.frame_seconds);
        const last_frame: usize = @min(frame + frames_ahead, prepared.frame_count - 1);
        for (frame..last_frame) |path_frame| {
            const from: Vec = prepared.anchor.positions[path_frame] + lifted;
            const to: Vec = prepared.anchor.positions[path_frame + 1] + lifted;
            z.drawLine3D(gl, from, to, path_color);
        }
        const features: mm.FeatureSettings = s.database.features;
        for (features.future_seconds[0..features.future_count]) |seconds| {
            const frames_away: usize = @trunc(seconds / prepared.frame_seconds + 0.5);
            const future_frame: usize = @min(frame + frames_away, prepared.frame_count - 1);
            const future_position: Vec = prepared.anchor.positions[future_frame] + lifted;
            z.drawSphere(gl, future_position, .{ .radius = 0.03, .rings = 4, .slices = 8, .color = path_color });
        }
    }
    if (s.show_aim) {
        const head: Vec = positions[viewed.roled.roles.head];
        const aim: Vec = prepared.motion.aim_directions[frame];
        z.drawLine3D(gl, head, head + aim * splat(0.6), aim_color);
    }
}

/// The joint's name, or "-" for none.
fn jointName(take: character_flow.Take, joint: ?usize) []const u8 {
    return if (joint) |index| take.skeleton.names[index] else "-";
}

/// The Load button, with the invisible `<input type="file">` laid over it (`z.userfile`).
fn drawLoadButton(u: ui.Ui) void {
    _ = u.button("Load", .{});
    const corner: Vec2 = u.getItemRectMin();
    const size: Vec2 = u.getItemRectMax() - corner;
    z.userfile.setPickerRect(corner[0], corner[1], size[0], size[1], ".bvh,.fbx");
}

/// WHAT THE CHARACTER PLAYS NOW: the take that weighs most in its pose, how far into it that is, and whether it is the
/// take's mirror image.
const Playing = struct {
    take: usize,
    seconds: f32,
    mirrored: bool,
};

/// `Playing` of `controller`, or null before its first step.
fn playingNow(controller: *const mm.Controller, database: *const mm.Database) ?Playing {
    var most_weight: f32 = 0;
    var playing: ?Playing = null;
    for (controller.cursors) |cursor| {
        const weighs_most: bool = cursor.active and cursor.normalised_weight > most_weight;
        if (weighs_most) {
            const prepared: mm.PreparedTake = database.takes.items[cursor.take];
            most_weight = cursor.normalised_weight;
            playing = .{
                .take = cursor.take,
                .seconds = _f32(cursor.first_frame) * prepared.frame_seconds + _f32(cursor.seconds),
                .mirrored = cursor.mirrored,
            };
        }
    }
    return playing;
}

/// HOW THE CHARACTER MOVES, for the user to set, from what the page came with (D22 to D24 of
/// `src/notes/motion_matching_better_plan.md`): how much of what the takes leave undone the steering makes up for, how
/// hard it may accelerate, how often it searches, whether the captures' mirror images are played too, and its feet.
fn drawMovingControls(s: *State, u: ui.Ui) void {
    const settings: *mm.ControllerSettings = &s.settings;
    u.textWrapped("Steered: at 0 the takes alone move it, at 1 it does just what the stick asks.", .{});
    _ = u.slider("steer its speed", &settings.steering.velocity_share, .{ .min = 0, .max = 1 });
    _ = u.slider("steer its facing", &settings.steering.turning_share, .{ .min = 0, .max = 1 });
    _ = u.slider("top m/s2", &settings.max_acceleration, .{ .min = 2, .max = 20 });
    _ = u.slider("s between searches", &settings.search_period_seconds, .{ .min = 0.05, .max = 0.5 });
    if (s.database.hasMirrorImages()) {
        _ = u.checkbox("mirrored captures too", &settings.mirrors);
    } else {
        u.textWrapped("No mirrored captures: a take here has no mirror image.", .{});
    }
    _ = u.checkbox("feet held to the ground", &settings.feet.leg_ik);
    var foot_steps: bool = settings.feet.left_behind == .steps;
    if (u.checkbox("a foot left behind steps", &foot_steps)) {
        settings.feet.left_behind = if (foot_steps) .steps else .slides;
    }
    if (u.button("as it came", .{})) {
        settings.* = .{};
    }
}

/// THE STEER VIEW'S CONTROLS: how fast the character goes and is asked to, the stick's full speed, how to steer it, how
/// it moves, and what its searches find.
fn drawSteerControls(s: *State, u: ui.Ui) void {
    const controller: *const mm.Controller = if (s.controller) |*made| made else {
        const nothing_is_being_read: bool = s.pending_count == 0;
        if (nothing_is_being_read) {
            u.textWrapped("No take is long enough to steer by.", .{});
        }
        return;
    };
    const speed: f32 = length3(controller.anchor_velocity);
    u.text("{d:.2} m/s, asked {d:.2}", .{ speed, length3(s.wanted_velocity) });
    const speed_is_moved: bool = u.slider("top m/s", &s.full_speed, .{ .min = 0.5, .max = 6.0 });
    if (speed_is_moved) {
        s.full_speed_is_the_takes = false;
    }
    if (!s.full_speed_is_the_takes) {
        if (u.button("as fast as the takes", .{})) {
            s.full_speed_is_the_takes = true;
            readFullSpeed(s, s.gpa) catch |err| {
                refuse(s, "the stick's full speed: {s}", .{@errorName(err)});
            };
        }
    }
    if (u.collapsingHeader("how to steer", &s.shows_how_to)) {
        u.textWrapped("Go: the left stick, or W A S D - with Shift to run.", .{});
        u.textWrapped("Face: the right stick, or the arrows. Left alone, it faces the way it goes.", .{});
        u.textWrapped("Look: drag the scene; the wheel, or two fingers, to come nearer.", .{});
    }
    if (u.collapsingHeader("how it moves", &s.shows_settings)) {
        drawMovingControls(s, u);
    }
    if (u.collapsingHeader("what it plays", &s.shows_search)) {
        if (playingNow(controller, &s.database)) |playing| {
            u.textWrapped("{s}{s}, at {d:.1} s", .{
                s.takes[playing.take].drop.name.text(),
                if (playing.mirrored) ", mirrored" else "",
                playing.seconds,
            });
        }
        u.text("{d} blended", .{controller.activeCursorCount()});
        if (controller.last_search) |found| {
            const frame_count: usize = s.database.tables[0].frames.len;
            const images_are_searched_too: bool = controller.settings.mirrors;
            u.textWrapped("{d} searches; the last read {d} of {d} frames", .{
                controller.search_count,
                found.rows_read,
                if (images_are_searched_too) 2 * frame_count else frame_count,
            });
        }
        _ = u.checkbox("anchor", &s.show_anchor);
        u.sameLine(.{});
        _ = u.checkbox("asked", &s.show_asked);
    }
}

/// THE FILES: how they are read - their unit and up axis - and each take, with what it was read as.
fn drawFiles(s: *State, u: ui.Ui) void {
    if (!u.collapsingHeader("the takes", &s.shows_files)) {
        return;
    }
    var reread: bool = false;
    u.text("units ({s})", .{unitLabel(s.unit_choice)});
    inline for (@typeInfo(mm.UnitChoice).@"enum".field_names, 0..) |_, index| {
        const choice: mm.UnitChoice = @fromBackingInt(@intCast(index));
        if (index > 0) {
            u.sameLine(.{});
        }
        if (u.button(unitLabel(choice), .{})) {
            reread = reread or choice != s.unit_choice;
            s.unit_choice = choice;
        }
    }
    u.text("up axis ({s})", .{upLabel(s.up_choice)});
    inline for (@typeInfo(mm.UpChoice).@"enum".field_names, 0..) |_, index| {
        const choice: mm.UpChoice = @fromBackingInt(@intCast(index));
        if (index > 0) {
            u.sameLine(.{});
        }
        // "auto" is a unit's button too: the up axis's are told apart by their scope
        u.pushId("up axis");
        defer u.popId();
        if (u.button(upLabel(choice), .{})) {
            reread = reread or choice != s.up_choice;
            s.up_choice = choice;
        }
    }
    if (reread) {
        rereadAll(s, s.gpa);
    }
    for (s.takes[0..s.take_count], 0..) |*viewed, index| {
        const take: character_flow.Take = viewed.roled.take;
        u.separator();
        u.textWrapped("{s}", .{viewed.drop.name.text()});
        u.textWrapped("{d} frames at {d:.0} fps, {d} joints; {d:.4} m a unit, {s} up ({s})", .{
            take.frame_count,
            1.0 / take.frame_seconds,
            take.skeleton.jointCount(),
            1 / viewed.units_per_metre,
            @tagName(viewed.up_axis),
            if (viewed.up_axis_declared) "declared" else "as it stands",
        });
        u.textWrapped("ready {d:.2} s after it came, no step of it longer than {d:.0} ms", .{
            viewed.seconds_to_control,
            viewed.longest_hold_milliseconds,
        });
        const is_shown: bool = s.view == .takes and index == s.selected;
        if (!is_shown) {
            // Every take's button says "view": the take's index tells them apart (this UI's button shows the whole
            // label, `##` included).
            u.pushIdInt(@intCast(index));
            defer u.popId();
            if (u.button("view", .{})) {
                s.view = .takes;
                s.selected = index;
                s.play_time = 0;
            }
        }
    }
    u.separator();
    const database: mm.Database = s.database;
    u.textWrapped("database: {d} takes, {d} frames, {d} searchable, {d} numbers a feature row", .{
        database.takes.items.len,
        database.rowCount(),
        database.tables[0].frames.len,
        database.features.rowWidth(),
    });
    if (database.tables[0].tree) |tree| {
        u.textWrapped("searched through a tree of {d} nodes", .{tree.nodes.len});
    } else if (s.pending_tree != null) {
        u.textWrapped("every row read by a search, until its tree is built", .{});
    }
}

/// THE TAKES VIEW'S CONTROLS: the clock, what is drawn, and the joints the take's roles were given to.
fn drawTakeControls(s: *State, u: ui.Ui) void {
    if (s.take_count == 0) {
        return;
    }
    const viewed: *const ViewedTake = &s.takes[s.selected];
    const take: character_flow.Take = viewed.roled.take;
    const roles: mm.TakeRoles = viewed.roled.roles;
    u.textWrapped("{s}", .{viewed.drop.name.text()});
    const duration: f32 = _f32(take.frame_count) * take.frame_seconds;
    _ = u.slider("seconds", &s.play_time, .{ .min = 0.0, .max = duration });
    _ = u.checkbox("play", &s.playing);
    u.sameLine(.{});
    _ = u.checkbox("follow", &s.follow);
    _ = u.checkbox("anchor", &s.show_anchor);
    u.sameLine(.{});
    _ = u.checkbox("path", &s.show_path);
    u.sameLine(.{});
    _ = u.checkbox("aim", &s.show_aim);
    u.textWrapped("hips {s}, spine {s}, chest {s}, head {s}", .{
        take.skeleton.names[roles.hips],
        take.skeleton.names[roles.spine],
        take.skeleton.names[roles.chest],
        take.skeleton.names[roles.head],
    });
    for (roles.legs, [_][]const u8{ "left", "right" }) |leg, side| {
        u.textWrapped("{s} leg {s} > {s} > {s} > {s}", .{
            side,
            take.skeleton.names[leg.thigh],
            take.skeleton.names[leg.shin],
            take.skeleton.names[leg.foot],
            take.skeleton.names[leg.toe],
        });
    }
    u.textWrapped("hands {s}, {s}", .{ jointName(take, roles.hands[0]), jointName(take, roles.hands[1]) });
}

/// THE PANEL's BUTTON, which stands for it on a glass with no room for it (`hasRoomForPanel`): the character and the
/// sticks have the glass, and the panel comes when asked for. Beside it, the files still being read.
fn drawPanelButton(s: *State, u: ui.Ui, viewport_w: f32) void {
    // The file picker lies over the panel's Load button, which is not drawn: left there, it would take the taps meant
    // for the stick under it.
    z.userfile.hidePicker();
    _ = u.scaleToViewport(viewport_w - 16, 30.0);
    u.setNextWindowPos(.{ 8, 8 }, .{});
    u.setNextWindowSize(.{ 0, 0 }, .{});
    if (u.window("the panel's button", .{ .flags = .{ .always_auto_resize = true, .no_title_bar = true } })) |w| {
        defer w.close();
        s.panel_min = u.getWindowPos();
        s.panel_max = s.panel_min + u.getWindowSize();
        if (u.button("Panel", .{})) {
            s.panel_is_asked_for = true;
        }
        const is_reading: bool = s.pending_count > 0;
        if (is_reading) {
            u.sameLine(.{});
            u.alignTextToFramePadding();
            u.text("reading {d} file(s)...", .{s.pending_count});
        }
    }
}

/// THE PANEL, sized to the viewport (`ui.Ui.scaleToViewport`, the house rule) and to what it holds: a fraction of a
/// wide screen, the whole width of a phone - where it keeps to the top half, clear of the sticks - its long lines
/// wrapped rather than cut at its edge. On a glass with no room for it, its button (`drawPanelButton`).
fn drawPanel(
    s: *State,
    u: ui.Ui,
    viewport_w: f32,
    viewport_h: f32,
) void {
    const has_room: bool = hasRoomForPanel(viewport_h);
    const stays_behind_its_button: bool = !has_room and !s.panel_is_asked_for;
    if (stays_behind_its_button) {
        drawPanelButton(s, u, viewport_w);
        return;
    }
    const narrow: bool = ui.Ui.isNarrow(viewport_w);
    const panel_w: f32 = if (narrow) viewport_w - 16 else @min(400.0, viewport_w * 0.34);
    const tallest: f32 = if (narrow) 0.5 * viewport_h else viewport_h - 16;
    // about 24 characters across a floating panel, 30 across a full-width one; the longer lines wrap
    _ = u.scaleToViewport(panel_w, if (narrow) 30.0 else 24.0);
    u.setNextWindowPos(.{ 8, 8 }, .{});
    u.setNextWindowSize(.{ panel_w, 0 }, .{});
    u.setNextWindowSizeConstraints(.{ panel_w, 0 }, .{ panel_w, tallest });
    if (u.window("motion matching", .{ .flags = .{ .always_auto_resize = true } })) |w| {
        defer w.close();
        s.panel_min = u.getWindowPos();
        s.panel_max = s.panel_min + u.getWindowSize();
        var view_index: i32 = @backingInt(s.view);
        _ = u.radioButton("steer", &view_index, @backingInt(View.steer));
        u.sameLine(.{});
        _ = u.radioButton("takes", &view_index, @backingInt(View.takes));
        s.view = @fromBackingInt(@intCast(view_index));
        u.sameLine(.{});
        drawLoadButton(u);
        if (!has_room) {
            u.sameLine(.{});
            if (u.button("Hide", .{})) {
                s.panel_is_asked_for = false;
            }
        }
        if (!isPhone(viewport_w, viewport_h)) {
            u.textWrapped("Or drop .bvh and .fbx files anywhere.", .{});
        }
        for (s.refusals[0..s.refusal_count]) |*refusal| {
            u.textWrapped("refused - {s}", .{refusal.text()});
        }
        const is_reading: bool = s.pending_count > 0;
        if (is_reading) {
            const where: []const u8 = if (jobs.parallel()) "in jobs" else "inline - no workers here";
            u.textWrapped("reading {d} file(s), {s}...", .{ s.pending_count, where });
        }
        u.separator();
        switch (s.view) {
            .steer => drawSteerControls(s, u),
            .takes => drawTakeControls(s, u),
        }
        drawFiles(s, u);
    }
}

/// WHERE THINGS ARE ON THE GLASS (`steering.Glass`): the panel as last drawn, and a stick in each bottom corner, sized
/// to the screen - the left one beside the panel when the panel reaches down to its corner and leaves room there, as
/// one across a narrow screen does not. Both stand above the full-screen button a web page has in its right corner
/// (`tools/c2js.zig`, `#fsbtn`: 52 pixels, 10 from the edges).
fn glassOf(s: *const State, viewport_w: f32, viewport_h: f32) steering.Glass {
    const radius: f32 = clamp(0.15 * @min(viewport_w, viewport_h), 48.0, 84.0);
    const from_the_side: f32 = radius + 24;
    const button_height: f32 = 62;
    const center_height: f32 = viewport_h - button_height - 8 - radius;
    const panel_leaves_room_beside_it: bool = !ui.Ui.isNarrow(viewport_w);
    const panel_reaches_the_sticks: bool = s.panel_max[1] > center_height - radius;
    const stands_beside_the_panel: bool = panel_leaves_room_beside_it and panel_reaches_the_sticks;
    const left_edge: f32 = if (stands_beside_the_panel) s.panel_max[0] else 0;
    return .{
        .panel_min = s.panel_min,
        .panel_max = s.panel_max,
        .move_stick = .{ .center = .{ left_edge + from_the_side, center_height }, .radius = radius },
        .aim_stick = .{ .center = .{ viewport_w - from_the_side, center_height }, .radius = radius },
    };
}

/// The mouse as a finger: its id, which no finger on a glass has.
const mouse_finger_id: i32 = -1;

/// This frame's fingers, written into `touches`: the ones on the glass - or, with none, the mouse while one of its
/// buttons is down.
fn fingersNow(f: *z.Frame, touches: *[steering.max_fingers]steering.Touch) []const steering.Touch {
    const touch_count: usize = @min(_usize(z.getTouchPointCount(f.input)), touches.len);
    for (touches[0..touch_count], 0..) |*touch, slot| {
        touch.* = .{
            .id = z.getTouchPointId(f.input, _i32(slot)),
            .position = z.getTouchPosition(f.input, _i32(slot)),
        };
    }
    const button_is_down: bool = z.isMouseButtonDown(f.input, .left) or z.isMouseButtonDown(f.input, .right);
    const mouse_is_a_finger: bool = touch_count == 0 and button_is_down;
    if (mouse_is_a_finger) {
        touches[0] = .{ .id = mouse_finger_id, .position = z.getMousePosition(f.input) };
        return touches[0..1];
    }
    return touches[0..touch_count];
}

/// THE CAMERA TURNED BY THE FINGERS THAT HOLD NOTHING ELSE (`steering.Fingers.cameraGesture`), and brought nearer by
/// the wheel off the panel - at the rates of the orbit camera (`z.OrbitOptions`), which knows no sticks.
fn turnCamera(s: *State, f: *z.Frame, glass: steering.Glass) void {
    const rates: z.OrbitOptions = .{};
    const gesture: steering.CameraGesture = s.fingers.cameraGesture();
    s.cam.yaw -= gesture.drag[0] * rates.orbit_sensitivity;
    s.cam.pitch += gesture.drag[1] * rates.orbit_sensitivity;
    s.cam.distance *= gesture.distance_factor;
    const pointer_is_on_the_panel: bool = glass.panelContains(z.getMousePosition(f.input));
    if (!pointer_is_on_the_panel) {
        s.cam.distance *= 1 - z.getMouseWheelMove(f.input) * rates.zoom_sensitivity;
    }
}

/// THE STICKS READ: each the sum of a gamepad's, the keys' and the one on the glass, as meant (`steering.stickOf`). The
/// keys that walk push theirs half of its reach, and all of it with Shift.
fn readSticks(
    s: *const State,
    f: *z.Frame,
    u: ui.Ui,
    glass: steering.Glass,
) Sticks {
    var move: Vec2 = s.fingers.stickOnGlass(.move_stick, glass.move_stick);
    var aim: Vec2 = s.fingers.stickOnGlass(.aim_stick, glass.aim_stick);
    const has_a_gamepad: bool = z.isGamepadAvailable(f.input, 0);
    if (has_a_gamepad) {
        // a gamepad's y is down
        move += Vec2{
            z.getGamepadAxisMovement(f.input, 0, .left_x),
            -z.getGamepadAxisMovement(f.input, 0, .left_y),
        };
        aim += Vec2{
            z.getGamepadAxisMovement(f.input, 0, .right_x),
            -z.getGamepadAxisMovement(f.input, 0, .right_y),
        };
    }
    const keys_are_free: bool = !u.wantCaptureKeyboard();
    if (keys_are_free) {
        const runs: bool = z.isKeyDown(f.input, .left_shift) or z.isKeyDown(f.input, .right_shift);
        const key_reach: Vec2 = if (runs) .{ 1, 1 } else .{ 0.5, 0.5 };
        const walk_keys: Vec2 = steering.stickOfKeys(
            z.isKeyDown(f.input, .d),
            z.isKeyDown(f.input, .a),
            z.isKeyDown(f.input, .w),
            z.isKeyDown(f.input, .s),
        );
        move += walk_keys * key_reach;
        aim += steering.stickOfKeys(
            z.isKeyDown(f.input, .right),
            z.isKeyDown(f.input, .left),
            z.isKeyDown(f.input, .up),
            z.isKeyDown(f.input, .down),
        );
    }
    return .{ .move = steering.stickOf(move), .aim = steering.stickOf(aim) };
}

/// THE CHARACTER STEERED FOR A FRAME: the fingers given what they hold, the camera turned by its own, the sticks read
/// against it, the controller stepped toward what they ask - a frame that took long counts as a twentieth of a second,
/// or it would leap - and the camera's target brought after it.
fn steer(
    s: *State,
    f: *z.Frame,
    u: ui.Ui,
    glass: steering.Glass,
) void {
    var touches: [steering.max_fingers]steering.Touch = undefined;
    s.fingers.update(fingersNow(f, &touches), glass);
    turnCamera(s, f, glass);
    s.sticks = readSticks(s, f, u, glass);
    s.wanted_velocity = steering.onTheFloor(s.sticks.move, s.cam.yaw) * splat(s.full_speed);
    s.wanted_aim = steering.aimOf(s.sticks.aim, s.wanted_velocity, s.cam.yaw);
    if (s.controller) |*controller| {
        const longest_step_seconds: f32 = 0.05;
        const step_seconds: f32 = @min(f.time.delta_time, longest_step_seconds);
        const asked: mm.ControlInput = .{ .velocity = s.wanted_velocity, .aim_direction = s.wanted_aim };
        controller.settings = s.settings;
        // a take without a mirror image may have come since they were asked for
        controller.settings.mirrors = s.settings.mirrors and s.database.hasMirrorImages();
        controller.step(&s.database, &s.search_heap, asked, step_seconds);
        const wanted_target: Vec = controller.anchor_position + eye_level;
        s.cam.target = lerpOverTime(s.cam.target, wanted_target, follow_rate, step_seconds);
    }
}

/// THE SELECTED TAKE PLAYED ON for a frame, looping, the camera's target brought after its anchor if asked. Returns the
/// frame of it to draw, or null with no take.
fn playTake(s: *State, delta_seconds: f32) ?usize {
    if (s.take_count == 0) {
        return null;
    }
    const viewed: *const ViewedTake = &s.takes[s.selected];
    const take: character_flow.Take = viewed.roled.take;
    const duration: f32 = _f32(take.frame_count) * take.frame_seconds;
    if (s.playing) {
        s.play_time += delta_seconds;
        if (s.play_time >= duration) {
            s.play_time = 0;
        }
    }
    const frame: usize = currentFrame(s, viewed);
    if (s.follow) {
        const prepared: mm.PreparedTake = s.database.takes.items[viewed.database_take];
        const wanted_target: Vec = prepared.anchor.positions[frame] + eye_level;
        s.cam.target = lerpOverTime(s.cam.target, wanted_target, follow_rate, delta_seconds);
    }
    return frame;
}

fn update(f: *z.Frame, s: *State) void {
    const gl: *z.WgpuGl = f.gl;
    const viewport_w: f32 = f.window.widthf();
    const viewport_h: f32 = f.window.heightf();
    // A 4-minute take is 80 MB of text, 20 ms to copy, and what its job makes of it 32 MB. So the frame that copies a
    // file into the page is not the one that hands it to its job, and the frame that adds a take is not the one that
    // hands its rows to the tree's: what each of these leaves, the next frame takes up.
    startReading(s, s.gpa);
    pollUserFiles(s, s.gpa);
    startTree(s, s.gpa);
    landTree(s, s.gpa);
    landNextDrop(s, s.gpa);
    const u: ui.Ui = s.ui_host.begin(f);
    defer s.ui_host.render(f);
    z.clearViewport(f, sky_color);
    // The view as the frame begins: the panel, drawn last, may choose the other for the next.
    const view: View = s.view;
    const glass: steering.Glass = glassOf(s, viewport_w, viewport_h);
    var take_frame: ?usize = null;
    // In the steer view the camera's gestures are the fingers' (`turnCamera`): the orbit camera only keeps its limits,
    // the ground's among them.
    const cam: Camera3D = switch (view) {
        .steer => camera: {
            steer(s, f, u, glass);
            const limits: z.OrbitOptions = .{ .min_distance = 0.8, .max_distance = 20.0, .min_pitch = 0.02 };
            break :camera s.cam.update(f, true, limits);
        },
        .takes => camera: {
            take_frame = playTake(s, f.time.delta_time);
            const limits: z.OrbitOptions = .{ .min_distance = 0.8, .max_distance = 20.0 };
            break :camera s.cam.update(f, u.wantCaptureMouse(), limits);
        },
    };
    z.beginMode3D(gl, cam);
    drawGround(gl, s.cam.target);
    switch (view) {
        .steer => {
            if (s.controller) |*controller| {
                drawCharacter(s, gl, controller);
            }
        },
        .takes => {
            if (take_frame) |frame| {
                drawTake(s, gl, &s.takes[s.selected], frame);
            }
        },
    }
    z.endMode3D(gl);
    if (view == .steer) {
        drawStick(gl, glass.move_stick, s.sticks.move);
        drawStick(gl, glass.aim_stick, s.sticks.aim);
    }
    drawPanel(s, u, viewport_w, viewport_h);
}

pub const app: z.AppSpec(State) = .{
    .config = .{
        .window = .{
            .title = "zimr - motion matching",
            .width = screen_w,
            .height = screen_h,
            // the capsules are depth-tested: the main pass needs a depth attachment
            .depth_format = .depth24_plus,
        },
    },
    .init = initState,
    .deinit = deinit,
    .update = update,
    .memory = .managed,
};
