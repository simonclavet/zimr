//! examples/motion_matching - flomo's motion matching, native to zimr (`src/notes/motion_matching_plan.md`).
//!
//! Today: THE TAKE VIEWER (MM2v, D17). Drop BVH or FBX files onto the page (or tap Load): each is read
//! (`codecs.bvh.readDroppedCapture`), its roles found by name, its take read at its unit and turned from its up axis,
//! and prepared exactly as the motion database prepares it (`motion_matching.prepareTake`) - then played as capsules on
//! the ground, with the anchor under it, the anchor's future path, the aim, and the roles named. A file that cannot be
//! a character is listed with the reason (a missing role, a broken leg chain). Its check is by eye: the figure the
//! right size, standing up, the anchor under the body, the path ahead where it walks. It grows into the steerable page
//! (MM6); there is no second program.

const std = @import("std");
const Allocator = std.mem.Allocator;
const bufPrint = std.fmt.bufPrint;
const copyForwards = std.mem.copyForwards;
const z = @import("zimr");
const zm = @import("zm");
const common = @import("example_common");
const ui = z.ui_real;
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
/// baked by the asset pipeline (row `walk`) - read exactly as a dropped file is.
const walk_take: []const u8 = @import("assets").walk.bytes();

const screen_w: i32 = 1100;
const screen_h: i32 = 760;

/// A drop larger than this is refused rather than allowed to exhaust wasm memory; LAFAN1's longest takes are 40 MB.
const max_file_bytes: usize = 64 << 20;
const max_takes: usize = 16;
const max_refusals: usize = 8;

/// THE UNIT A DROP IS READ IN (D14): the file's own when it says (an FBX's `UnitScaleFactor`), else a figure 1.8 m
/// tall (`auto`) - or one the person picks.
const UnitChoice = enum {
    auto,
    metres,
    centimetres,
    inches,
    feet,

    fn label(choice: UnitChoice) []const u8 {
        return switch (choice) {
            .auto => "auto",
            .metres => "m",
            .centimetres => "cm",
            .inches => "inch",
            .feet => "feet",
        };
    }
};

/// THE UP AXIS A DROP IS READ WITH (D14): the file's declared one or the guessed one (`auto`), or one picked.
const UpChoice = enum {
    auto,
    y_up,
    z_up,

    fn label(choice: UpChoice) []const u8 {
        return switch (choice) {
            .auto => "auto",
            .y_up => "y up",
            .z_up => "z up",
        };
    }
};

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

/// A TAKE ON SCREEN: the file's capture (kept, so a unit or up-axis change can read it again), its take with its
/// roles - whose poses the viewer plays - and where its prepared take sits in the database.
const ViewedTake = struct {
    name: Label,
    capture: bvh.DroppedCapture,
    roled: mm.RoledTake,
    units_per_metre: f32,
    up_axis: bvh.UpAxis,
    database_take: usize,
};

const State = struct {
    ui_host: z.UiHost,
    font: z.Font,
    cam: z.OrbitCamera,
    gpa: Allocator,

    database: mm.Database,
    takes: [max_takes]ViewedTake = undefined,
    take_count: usize = 0,
    refusals: [max_refusals]Label = undefined,
    refusal_count: usize = 0,
    selected: usize = 0,

    unit_choice: UnitChoice = .auto,
    up_choice: UpChoice = .auto,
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

/// The highest joint's height at the first frame, in the capture's own units - 100 when the capture has no character
/// to measure (its refusal then comes from the real reading).
fn heightInUnits(gpa: Allocator, data: bvh.Data, up_axis: bvh.UpAxis) !f32 {
    var reading: mm.TakeReading = try mm.takeWithRoles(gpa, data, 1, up_axis);
    const roled: *mm.RoledTake = switch (reading) {
        .ready => |*ready| ready,
        .missing, .not_in_chain => return 100,
    };
    defer roled.deinit(gpa);
    var poses: mm.TakePoses = try mm.posesOfTake(gpa, roled.take);
    defer poses.deinit(gpa);
    var height: f32 = 0;
    for (0..poses.joint_count) |joint| {
        height = @max(height, poses.global_positions[poses.at(0, joint)][1]);
    }
    const has_a_height: bool = height > 1.0e-6;
    return if (has_a_height) height else 100;
}

/// A take of `capture` read in the units `choice` names, turned from its up axis: the file's own unit when it declares
/// one, else - for `auto` - as many units as make its highest joint at the first frame 1.8 m up (flomo's and
/// mocap_viewer's figure).
fn unitsPerMetreOf(
    gpa: Allocator,
    capture: bvh.DroppedCapture,
    choice: UnitChoice,
    up_axis: bvh.UpAxis,
) !f32 {
    return switch (choice) {
        .metres => 1,
        .centimetres => 100,
        .inches => 1.0 / 0.0254,
        .feet => 1.0 / 0.3048,
        .auto => if (capture.metres_per_unit) |metres_per_unit| 1 / metres_per_unit else try heightInUnits(
            gpa,
            capture.data,
            up_axis,
        ) / 1.8,
    };
}

/// The up axis a capture is read with under `choice`.
fn upAxisOf(capture: bvh.DroppedCapture, choice: UpChoice) bvh.UpAxis {
    return switch (choice) {
        .auto => capture.up_axis,
        .y_up => .y,
        .z_up => .z,
    };
}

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

/// What `readTake` gives: the take with its roles, and the unit and up axis it was read with.
const ViewedTakeReading = struct {
    roled: mm.RoledTake,
    units_per_metre: f32,
    up_axis: bvh.UpAxis,
};

/// A take of `capture` with its roles, at the state's unit and up-axis choices; null - and a refusal noted - when the
/// capture cannot be a character.
fn readTake(
    s: *State,
    gpa: Allocator,
    capture: bvh.DroppedCapture,
    name: []const u8,
) !?ViewedTakeReading {
    const up_axis: bvh.UpAxis = upAxisOf(capture, s.up_choice);
    const units_per_metre: f32 = try unitsPerMetreOf(gpa, capture, s.unit_choice, up_axis);
    const reading: mm.TakeReading = try mm.takeWithRoles(gpa, capture.data, units_per_metre, up_axis);
    switch (reading) {
        .ready => |roled| return .{ .roled = roled, .units_per_metre = units_per_metre, .up_axis = up_axis },
        .missing => |role| refuse(s, "{s}: no {s}", .{ name, @tagName(role) }),
        .not_in_chain => |role| refuse(s, "{s}: its {s} is not in its leg's chain", .{ name, @tagName(role) }),
    }
    return null;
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

/// Everything on screen let go: the takes, their captures, the database.
fn clearTakes(s: *State, gpa: Allocator) void {
    for (s.takes[0..s.take_count]) |*viewed| {
        viewed.roled.deinit(gpa);
        viewed.capture.deinit();
    }
    s.take_count = 0;
    s.selected = 0;
    s.database.deinit(gpa);
    s.database = .{ .features = .{} };
}

/// A DROPPED FILE's BYTES: read, made a take with its roles, prepared, and added to the database - or, of another
/// skeleton, starting the database again (D15); refused with its reason when it cannot be a character.
fn addDrop(s: *State, gpa: Allocator, bytes: []const u8, name: []const u8) !void {
    const has_room: bool = s.take_count < max_takes;
    if (!has_room) {
        refuse(s, "{s}: {d} takes already", .{ name, max_takes });
        return;
    }
    var diagnostic: bvh.Diagnostic = .{};
    var capture: bvh.DroppedCapture = bvh.readDroppedCapture(gpa, bytes, &diagnostic) catch |err| {
        refuse(s, "{s}: {s} (line {d})", .{ name, @errorName(err), diagnostic.line });
        return;
    };
    errdefer capture.deinit();
    var reading: ViewedTakeReading = (try readTake(s, gpa, capture, name)) orelse {
        capture.deinit();
        return;
    };
    errdefer reading.roled.deinit(gpa);
    try fitScratch(s, gpa, reading.roled.take.skeleton.jointCount());
    var prepared: mm.PreparedTake = try mm.prepareTake(gpa, reading.roled.take, reading.roled.roles, .{});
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
        .name = .of("{s}", .{name}),
        .capture = capture,
        .roled = reading.roled,
        .units_per_metre = reading.units_per_metre,
        .up_axis = reading.up_axis,
        .database_take = s.database.takes.items.len - 1,
    };
    s.selected = s.take_count;
    s.take_count += 1;
    s.play_time = 0;
}

/// One take read again from its capture into the next free place - `error.NotACharacter` when it can no longer be
/// one (its refusal noted by `readTake`). On any error the capture stays the caller's.
fn rereadOne(s: *State, gpa: Allocator, viewed: ViewedTake) !void {
    var reading: ViewedTakeReading = (try readTake(s, gpa, viewed.capture, viewed.name.text())) orelse {
        return error.NotACharacter;
    };
    errdefer reading.roled.deinit(gpa);
    var prepared: mm.PreparedTake = try mm.prepareTake(gpa, reading.roled.take, reading.roled.roles, .{});
    s.database.addTake(gpa, prepared) catch |err| {
        prepared.deinit(gpa);
        return err;
    };
    s.takes[s.take_count] = .{
        .name = viewed.name,
        .capture = viewed.capture,
        .roled = reading.roled,
        .units_per_metre = reading.units_per_metre,
        .up_axis = reading.up_axis,
        .database_take = s.database.takes.items.len - 1,
    };
    s.take_count += 1;
}

/// Every take on screen read again from its capture, at the state's unit and up-axis choices - after a change of
/// either. A take that can no longer be a character, or cannot be read again, is dropped with its reason.
fn rereadAll(s: *State, gpa: Allocator) void {
    var old_takes: [max_takes]ViewedTake = undefined;
    const old_count: usize = s.take_count;
    @memcpy(old_takes[0..old_count], s.takes[0..old_count]);
    for (old_takes[0..old_count]) |*viewed| {
        viewed.roled.deinit(gpa);
    }
    s.take_count = 0;
    s.database.deinit(gpa);
    s.database = .{ .features = .{} };
    for (old_takes[0..old_count]) |*viewed| {
        rereadOne(s, gpa, viewed.*) catch |err| {
            const already_noted: bool = err == error.NotACharacter;
            if (!already_noted) {
                refuse(s, "{s}: {s}", .{ viewed.name.text(), @errorName(err) });
            }
            viewed.capture.deinit();
        };
    }
    s.selected = @min(s.selected, s.take_count -| 1);
}

/// Drains the files dropped or picked since the last frame (`z.userfile`), as mocap_viewer does.
fn pollUserFiles(s: *State, gpa: Allocator) void {
    while (z.userfile.pendingCount() > 0) {
        const size: usize = z.userfile.nextSize();
        const too_large: bool = size == 0 or size > max_file_bytes;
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
        defer gpa.free(buffer);
        const read: usize = z.userfile.readNext(buffer);
        if (read == 0) {
            refuse(s, "could not read {d} bytes", .{size});
            z.userfile.discardNext();
            continue;
        }
        const name: []const u8 = if (name_length > 0) name_buffer[0..name_length] else "dropped file";
        addDrop(s, gpa, buffer[0..read], name) catch |err| {
            refuse(s, "{s}: {s}", .{ name, @errorName(err) });
        };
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
    try addDrop(s, gpa, walk_take, "walk1_subject2 (LAFAN1 on Geno)");
}

fn deinit(gpa: Allocator, s: *State) void {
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
        u.separator();
        var reread: bool = false;
        u.text("units ({s})", .{s.unit_choice.label()});
        inline for (@typeInfo(UnitChoice).@"enum".field_names, 0..) |_, index| {
            const choice: UnitChoice = @fromBackingInt(@intCast(index));
            if (index > 0) {
                u.sameLine(.{});
            }
            if (u.button(choice.label(), .{})) {
                reread = reread or choice != s.unit_choice;
                s.unit_choice = choice;
            }
        }
        u.text("up axis ({s})", .{s.up_choice.label()});
        inline for (@typeInfo(UpChoice).@"enum".field_names, 0..) |_, index| {
            const choice: UpChoice = @fromBackingInt(@intCast(index));
            if (index > 0) {
                u.sameLine(.{});
            }
            if (u.button(choice.label(), .{})) {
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
                if (viewed.capture.up_axis_declared) "declared" else "guessed",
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
