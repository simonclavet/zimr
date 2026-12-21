//! examples/motion_matching - flomo's motion matching, native to zimr (`src/notes/motion_matching_plan.md`).
//!
//! Today: THE TAKE VIEWER (MM2v, D17). Drop BVH or FBX files onto the page (or tap Load): each is read in a JOB
//! (`kernels.zig`, D2 - on a Web Worker in a browser, a thread natively, so a long take does not freeze the page):
//! its capture read (`codecs.bvh.readDroppedCapture`), its roles found by name, its take read at its unit and turned
//! from its up axis, and prepared exactly as the motion database prepares it (`motion_matching.readDrop`). The page
//! adds what lands to its database and plays it as capsules on the ground, with the anchor under it, the anchor's
//! future path, the aim, and the roles named. A file that cannot be a character is listed with the reason (a missing
//! role, a broken leg chain). Its check is by eye: the figure the right size, standing up, the anchor under the body,
//! the path ahead where it walks. It grows into the steerable page (MM6); there is no second program.

const std = @import("std");
const Allocator = std.mem.Allocator;
const bufPrint = std.fmt.bufPrint;
const copyForwards = std.mem.copyForwards;
const z = @import("zimr");
const zm = @import("zm");
const common = @import("example_common");
const kernels = @import("kernels.zig");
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
const length3 = zm.length3;
const _f32 = zm._f32;

pub const panic = std.debug.FullPanic(common.reportPanic);

const atkinson_mono_ttf = @embedFile("atkinson_mono_ttf");

/// The take on arrival, so the page is never empty: LAFAN1's walk on Geno (`assets/lafan1/walk1_subject2.bvh`),
/// baked by the asset pipeline (row `walk`) - read exactly as a dropped file is, in a job.
const walk_take: []const u8 = @import("assets").walk.bytes();

const screen_w: i32 = 1100;
const screen_h: i32 = 760;

/// The most drops on the page at once, read or being read.
const max_takes: usize = 16;
const max_refusals: usize = 8;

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

/// A TAKE ON SCREEN: the dropped file's bytes (kept, so that a unit or up-axis change can read it again), its take
/// with its roles - whose poses the viewer plays - the unit and up axis it was read in, and where its prepared take
/// sits in the database.
const ViewedTake = struct {
    name: Label,
    bytes: []u8,
    roled: mm.RoledTake,
    units_per_metre: f32,
    up_axis: bvh.UpAxis,
    up_axis_declared: bool,
    database_take: usize,
};

/// A DROP BEING READ: its name, its bytes - the page's, kept until its take lands - and the job reading them.
const PendingDrop = struct {
    name: Label,
    bytes: []u8,
    job: jobs.Job,
};

/// A drop's name and bytes, between two jobs (`rereadAll`).
const KeptDrop = struct {
    name: Label,
    bytes: []u8,
};

const State = struct {
    ui_host: z.UiHost,
    font: z.Font,
    cam: z.OrbitCamera,
    gpa: Allocator,

    database: mm.Database,
    takes: [max_takes]ViewedTake = undefined,
    take_count: usize = 0,
    pending: [max_takes]PendingDrop = undefined,
    pending_count: usize = 0,
    refusals: [max_refusals]Label = undefined,
    refusal_count: usize = 0,
    selected: usize = 0,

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

    /// Where the Load button is drawn, so the invisible `<input type="file">` can sit on it (`z.userfile`).
    picker_rect: [4]f32 = .{ 0, 0, 0, 0 },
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

/// Every take on screen let go - its take, its bytes - and the database with them.
fn clearTakes(s: *State, gpa: Allocator) void {
    for (s.takes[0..s.take_count]) |*viewed| {
        viewed.roled.deinit(gpa);
        gpa.free(viewed.bytes);
    }
    s.take_count = 0;
    s.selected = 0;
    s.database.deinit(gpa);
    s.database = .{ .features = .{} };
}

/// A DROP HANDED TO A JOB (`kernels.readDropJob`) to be read at the page's unit and up-axis choices. Its bytes are the
/// page's from here: kept until its take lands (`landDrops`), and freed now when no job can take it.
fn submitDrop(s: *State, gpa: Allocator, name: Label, bytes: []u8) void {
    const has_room: bool = s.take_count + s.pending_count < max_takes;
    if (!has_room) {
        refuse(s, "{s}: {d} takes already", .{ name.text(), max_takes });
        gpa.free(bytes);
        return;
    }
    const header: kernels.DropHeader = .{ .units = s.unit_choice, .up = s.up_choice };
    const job: jobs.Job = kernels.registry.submit(gpa, kernels.readDropJob, header, bytes) catch |err| {
        refuse(s, "{s}: {s}", .{ name.text(), @errorName(err) });
        gpa.free(bytes);
        return;
    };
    s.pending[s.pending_count] = .{ .name = name, .bytes = bytes, .job = job };
    s.pending_count += 1;
}

/// A READING LANDED: a character added to the database - or, of another skeleton, starting it again (D15) - and put
/// on screen, its bytes kept with it; a file that is no character noted with its reason, its bytes freed.
fn landDrop(
    s: *State,
    gpa: Allocator,
    drop: KeptDrop,
    reading_bytes: []const u8,
) !void {
    var bytes_are_kept: bool = false;
    defer {
        if (!bytes_are_kept) {
            gpa.free(drop.bytes);
        }
    }
    var reading: mm.DropReading = try mm.readDropReading(gpa, reading_bytes);
    const is_a_character: bool = reading == .character;
    if (!is_a_character) {
        refuseReading(s, drop.name.text(), &reading);
        reading.deinit(gpa);
        return;
    }
    var roled: mm.RoledTake = reading.character.roled;
    var prepared: mm.PreparedTake = reading.character.prepared;
    errdefer roled.deinit(gpa);
    fitScratch(s, gpa, roled.take.skeleton.jointCount()) catch |err| {
        prepared.deinit(gpa);
        return err;
    };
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
        .name = drop.name,
        .bytes = drop.bytes,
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
}

/// The drop at `index` of the ones being read taken off the list, the others keeping their order.
fn removePending(s: *State, index: usize) void {
    copyForwards(PendingDrop, s.pending[index .. s.pending_count - 1], s.pending[index + 1 .. s.pending_count]);
    s.pending_count -= 1;
}

/// Collects every drop whose job has landed (`jobs.Job.poll`), in the order they land - the first take finished is
/// the first on screen - and leaves the others reading. A job that failed is noted with its kernel's error.
fn landDrops(s: *State, gpa: Allocator) void {
    var index: usize = 0;
    while (index < s.pending_count) {
        var drop: PendingDrop = s.pending[index];
        const polled: ?[]const u8 = drop.job.poll() catch |err| {
            const kernel_error: []const u8 = drop.job.errorName();
            const reason: []const u8 = if (kernel_error.len > 0) kernel_error else @errorName(err);
            refuse(s, "{s}: {s}", .{ drop.name.text(), reason });
            drop.job.deinit();
            gpa.free(drop.bytes);
            removePending(s, index);
            continue;
        };
        const reading_bytes: []const u8 = polled orelse {
            s.pending[index] = drop;
            index += 1;
            continue;
        };
        removePending(s, index);
        defer drop.job.deinit();
        landDrop(s, gpa, .{ .name = drop.name, .bytes = drop.bytes }, reading_bytes) catch |err| {
            refuse(s, "{s}: {s}", .{ drop.name.text(), @errorName(err) });
        };
    }
}

/// Every drop read again at the page's unit and up-axis choices - after a change of either: the takes on screen let
/// go and their bytes handed to jobs again, and the drops still being read started again at the new choices.
fn rereadAll(s: *State, gpa: Allocator) void {
    var drops: [max_takes]KeptDrop = undefined;
    var drop_count: usize = 0;
    for (s.takes[0..s.take_count]) |*viewed| {
        viewed.roled.deinit(gpa);
        drops[drop_count] = .{ .name = viewed.name, .bytes = viewed.bytes };
        drop_count += 1;
    }
    for (s.pending[0..s.pending_count]) |*pending| {
        pending.job.deinit();
        drops[drop_count] = .{ .name = pending.name, .bytes = pending.bytes };
        drop_count += 1;
    }
    s.take_count = 0;
    s.pending_count = 0;
    s.selected = 0;
    s.database.deinit(gpa);
    s.database = .{ .features = .{} };
    for (drops[0..drop_count]) |drop| {
        submitDrop(s, gpa, drop.name, drop.bytes);
    }
}

/// Drains the files dropped or picked since the last frame (`z.userfile`), as mocap_viewer does, each handed to a job.
fn pollUserFiles(s: *State, gpa: Allocator) void {
    while (z.userfile.pendingCount() > 0) {
        const size: usize = z.userfile.nextSize();
        const too_large: bool = size == 0 or size > kernels.max_drop_bytes;
        if (too_large) {
            refuse(s, "a file of {d} bytes: too large", .{size});
            z.userfile.discardNext();
            continue;
        }
        var name_buffer: [64]u8 = @splat(0);
        const name_length: usize = z.userfile.nextName(&name_buffer);
        const buffer: []u8 = gpa.alloc(u8, size) catch {
            refuse(s, "no memory for {d} bytes", .{size});
            z.userfile.discardNext();
            continue;
        };
        const read: usize = z.userfile.readNext(buffer);
        const read_whole: bool = read == size;
        if (!read_whole) {
            refuse(s, "read {d} of {d} bytes", .{ read, size });
            gpa.free(buffer);
            // A read of nothing leaves the file waiting; any other read has already taken it off the queue.
            const file_still_waits: bool = read == 0;
            if (file_still_waits) {
                z.userfile.discardNext();
            }
            continue;
        }
        const name: []const u8 = if (name_length > 0) name_buffer[0..name_length] else "dropped file";
        submitDrop(s, gpa, .of("{s}", .{name}), buffer);
    }
}

fn initState(gpa: Allocator, f: *z.Frame, s: *State) !void {
    const font: z.Font = try z.loadFont(f, gpa, atkinson_mono_ttf, 20);
    s.* = .{
        .font = font,
        .ui_host = z.UiHost.init(gpa, font),
        .cam = z.OrbitCamera.init(vec(0, 0.9, 0), 4.0),
        .gpa = gpa,
        .database = .{ .features = .{} },
    };
    const walk_bytes: []u8 = try gpa.dupe(u8, walk_take);
    submitDrop(s, gpa, .of("{s}", .{"walk1_subject2 (LAFAN1 on Geno)"}), walk_bytes);
}

fn deinit(gpa: Allocator, s: *State) void {
    for (s.pending[0..s.pending_count]) |*pending| {
        pending.job.deinit();
        gpa.free(pending.bytes);
    }
    s.pending_count = 0;
    clearTakes(s, gpa);
    s.database.deinit(gpa);
    gpa.free(s.positions);
    gpa.free(s.rotations);
    z.unloadFont(gpa, s.font);
    s.ui_host.deinit();
}

const bone_color: Color = .{ .r = 120, .g = 200, .b = 255, .a = 255 };
const anchor_color: Color = .{ .r = 255, .g = 170, .b = 90, .a = 255 };
const path_color: Color = .{ .r = 150, .g = 255, .b = 150, .a = 255 };
const aim_color: Color = .{ .r = 255, .g = 130, .b = 200, .a = 255 };

/// The selected take's frame at the play clock, looping.
fn currentFrame(s: *const State, viewed: *const ViewedTake) usize {
    const take: character_flow.Take = viewed.roled.take;
    const frame: usize = @trunc(@max(s.play_time / take.frame_seconds, 0));
    return @min(frame, take.frame_count - 1);
}

/// THE TAKE AT `frame`: its pose through forward kinematics, drawn as capsules on its bones - the root a ball; then,
/// as the panel sets them, the anchor on the floor with its facing, the anchor's path a second ahead with its future
/// times marked, and the aim from the head.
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
    const radius: f32 = 0.035;
    for (take.skeleton.parents, 0..) |parent, joint| {
        const is_the_root: bool = parent < 0;
        if (is_the_root) {
            const root_ball: z.SphereDesc = .{ .radius = 1.6 * radius, .rings = 6, .slices = 8, .color = bone_color };
            z.drawSphere(gl, positions[joint], root_ball);
            continue;
        }
        const from: Vec = positions[@intCast(parent)];
        const bone_has_length: bool = length3(positions[joint] - from) > 1.0e-4;
        if (bone_has_length) {
            z.drawCapsule(gl, from, positions[joint], radius, 8, 4, bone_color);
        }
    }
    const prepared: mm.PreparedTake = s.database.takes.items[viewed.database_take];
    const anchor_position: Vec = prepared.anchor.positions[frame];
    const yaw: f32 = prepared.anchor.yaws[frame];
    const lifted: Vec = vec(0, 0.005, 0);
    if (s.show_anchor) {
        const facing: Vec = vec(sinRad(yaw), 0, cosRad(yaw));
        z.drawCylinderBetween(gl, anchor_position, anchor_position + lifted, 0.12, 0.12, 24, anchor_color);
        const arrow_tip: Vec = anchor_position + facing * splat(0.35);
        z.drawCylinderBetween(gl, anchor_position + lifted, arrow_tip, 0.05, 0, 12, anchor_color);
    }
    if (s.show_path) {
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

/// THE PANEL, sized to the viewport (`ui.Ui.scaleToViewport`, the house rule): a fraction of a wide screen, the whole
/// width of a phone, its long lines - names, roles, counts - wrapped rather than cut at its edge.
fn drawPanel(
    s: *State,
    u: ui.Ui,
    viewport_w: f32,
    viewport_h: f32,
) void {
    const narrow: bool = ui.Ui.isNarrow(viewport_w);
    const panel_w: f32 = if (narrow) viewport_w - 16 else @min(440.0, viewport_w * 0.36);
    // ~22 characters across a floating panel, ~30 across a full-width one; the longer lines wrap.
    _ = u.scaleToViewport(panel_w, if (narrow) 30.0 else 22.0);
    u.setNextWindowPos(.{ 8, 8 }, .{});
    u.setNextWindowSize(.{ panel_w, viewport_h - 16 }, .{});
    if (u.window("motion matching: the take viewer", .{})) |w| {
        defer w.close();
        u.textWrapped("Drop .bvh or .fbx files anywhere, or tap Load.", .{});
        _ = u.button("Load .bvh / .fbx", .{});
        const button_min: Vec2 = u.getItemRectMin();
        const button_max: Vec2 = u.getItemRectMax();
        s.picker_rect = .{ button_min[0], button_min[1], button_max[0] - button_min[0], button_max[1] - button_min[1] };
        z.userfile.setPickerRect(s.picker_rect[0], s.picker_rect[1], s.picker_rect[2], s.picker_rect[3], ".bvh,.fbx");
        for (s.refusals[0..s.refusal_count]) |*refusal| {
            u.textWrapped("refused - {s}", .{refusal.text()});
        }
        const is_reading: bool = s.pending_count > 0;
        if (is_reading) {
            const where: []const u8 = if (jobs.parallel()) "in jobs" else "inline - no workers here";
            u.textWrapped("reading {d} file(s), {s}...", .{ s.pending_count, where });
        }
        u.separator();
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
            if (u.button(upLabel(choice), .{})) {
                reread = reread or choice != s.up_choice;
                s.up_choice = choice;
            }
        }
        if (reread) {
            rereadAll(s, s.gpa);
        }
        u.separator();
        if (s.take_count == 0) {
            u.text("no take", .{});
            return;
        }
        for (s.takes[0..s.take_count], 0..) |*viewed, index| {
            const take: character_flow.Take = viewed.roled.take;
            const is_shown: bool = index == s.selected;
            const marker: []const u8 = if (is_shown) "> " else "";
            u.textWrapped("{s}{s}", .{ marker, viewed.name.text() });
            u.textWrapped("{d} frames at {d:.0} fps, {d} joints; {d:.3} m a unit, {s} up ({s})", .{
                take.frame_count,
                1.0 / take.frame_seconds,
                take.skeleton.jointCount(),
                1 / viewed.units_per_metre,
                @tagName(viewed.up_axis),
                if (viewed.up_axis_declared) "declared" else "guessed",
            });
            if (!is_shown) {
                // Every take's button says "view": the take's index tells them apart (this UI's button shows the
                // whole label, `##` included).
                u.pushIdInt(@intCast(index));
                defer u.popId();
                if (u.button("view", .{})) {
                    s.selected = index;
                    s.play_time = 0;
                }
            }
        }
        const viewed: *const ViewedTake = &s.takes[s.selected];
        const take: character_flow.Take = viewed.roled.take;
        const roles: mm.TakeRoles = viewed.roled.roles;
        u.separator();
        u.text("roles", .{});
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
        u.separator();
        const duration: f32 = _f32(take.frame_count) * take.frame_seconds;
        _ = u.checkbox("play", &s.playing);
        u.sameLine(.{});
        _ = u.checkbox("follow", &s.follow);
        _ = u.slider("time", &s.play_time, .{ .min = 0.0, .max = duration, .fmt = "{d:.2}s" });
        _ = u.checkbox("anchor", &s.show_anchor);
        u.sameLine(.{});
        _ = u.checkbox("path", &s.show_path);
        u.sameLine(.{});
        _ = u.checkbox("aim", &s.show_aim);
        u.separator();
        const database: mm.Database = s.database;
        u.textWrapped("database: {d} takes, {d} frames, {d} searchable, {d} numbers a feature row", .{
            database.takes.items.len,
            database.rowCount(),
            database.search_frames.len,
            database.features.rowWidth(),
        });
    }
}

fn update(f: *z.Frame, s: *State) void {
    const gl: *z.WgpuGl = f.gl;
    pollUserFiles(s, s.gpa);
    landDrops(s, s.gpa);
    const has_a_take: bool = s.take_count > 0;
    var frame: usize = 0;
    if (has_a_take) {
        const viewed: *const ViewedTake = &s.takes[s.selected];
        const take: character_flow.Take = viewed.roled.take;
        const duration: f32 = _f32(take.frame_count) * take.frame_seconds;
        if (s.playing) {
            s.play_time += f.time.delta_time;
            if (s.play_time >= duration) {
                s.play_time = 0;
            }
        }
        frame = currentFrame(s, viewed);
        if (s.follow) {
            const prepared: mm.PreparedTake = s.database.takes.items[viewed.database_take];
            const wanted_target: Vec = prepared.anchor.positions[frame] + vec(0, 0.9, 0);
            s.cam.target += (wanted_target - s.cam.target) * splat(0.1);
        }
    }
    const u: ui.Ui = s.ui_host.begin(f);
    defer s.ui_host.render(f);
    z.clearViewport(f, .{ .r = 16, .g = 18, .b = 24, .a = 255 });
    const cam: Camera3D = s.cam.update(f, u.wantCaptureMouse(), .{ .min_distance = 0.8, .max_distance = 20.0 });
    z.beginMode3D(gl, cam);
    z.drawGrid(gl, 60, 0.5);
    if (has_a_take) {
        drawTake(s, gl, &s.takes[s.selected], frame);
    }
    z.endMode3D(gl);
    drawPanel(s, u, f.window.widthf(), f.window.heightf());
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
