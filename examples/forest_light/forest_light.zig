//! The lab of the light in the forest: small cubes, a sun, a sky and fires, and rays through the cubes on the GPU.
//!
//! Drag to look, W, A, S, D or the arrow keys to walk, Shift to run; with fingers, the left half walks and the right
//! half looks (`walker.zig`). The four switches that matter most are buttons, too.
//!
//!     1 to 4      other places                  V      the picture, the light on white, the steps of the eye's rays
//!     N           day, evening, night           B      the light that bounces, on and off
//!     F           the fire, on and off          L      the light straight from sun and fire: by rays, by points, none
//!     E           the edges of the shadows: soft, sharp         G      goes in a circle by itself
//!     P           the truth: whole light paths, a few hundred frames
//!     K           how many points, at most, cast their rays in a frame: all, 8192, 4096, 2048
//!     T           the GPU's times, written to the log every 30 frames
//!     C           counts the rays of one frame

const std = @import("std");
const Allocator = std.mem.Allocator;
const log = std.log;
const bufPrint = std.fmt.bufPrint;

const z = @import("zimr");
const zm = @import("zm");
const fl = @import("forest_light_host");
const forest_file = @import("forest.zig");
const land_maker = @import("land_maker.zig");
const Walker = @import("walker.zig").Walker;

const Color = zm.Color;
const LandMaker = land_maker.LandMaker;
const Material = forest_file.Material;
const Rectangle = z.Rectangle;
const Vec = zm.Vec;
const Vec2 = zm.Vec2;
const _f32 = zm._f32;
const _f64 = zm._f64;
const _u32 = zm._u32;
const cross = zm.cross;
const normalize3 = zm.normalize3;
const splat = zm.splat;
const splat2 = zm.splat2;
const vec = zm.vec;
const cosTurns = zm.cosTurns;
const sinTurns = zm.sinTurns;
const vr = fl.voxel_ray;

const atkinson_mono_ttf = @embedFile("atkinson_mono_ttf");

/// As many pixels as a picture may have: 1280 x 720. A larger window shows it larger.
const most_pixels: u32 = 1280 * 720;
const ring_count: u32 = vr.most_rings;
/// The levels of points (`forest_light_points.zig`): from one point a cube to one for 16 x 16 x 16 of them. A phone
/// leaves the finest out.
const most_levels: u32 = 5;
/// How many points may cast their rays in a frame: a game keeps the light within its time so, when much of it has
/// changed at once, and the light needs longer to follow.
const point_budgets = [_]u32{ fl.kernels.most_points_a_frame, 8192, 4096, 2048 };
/// A window whose shorter side has fewer pixels is a phone's.
const phone_width: f32 = 500.0;
/// What a button's words stand on: slate, with the forest shining through.
const button_color: Color = .{ .r = 15, .g = 23, .b = 42, .a = 150 };
const land_size: fl.LandSize = .{ .ring_count = ring_count, .most_records = 1200 };
const kernel_count: usize = fl.kernels.kernels.len;
/// The kernels that every frame needs. A browser takes seconds to compile them.
const frame_kernels = [_][]const u8{
    "castEye", "listPoints", "updatePoints", "recallShares", "castStraight", "lightPixels", "showPicture",
};

const View = struct {
    name: []const u8,
    /// From the middle of the clearing, in cubes, and how high above the ground.
    x: f32,
    y: f32,
    height: f32,
    /// Where it looks, in degrees: 0 along x, 90 along y; above the level.
    turn: f32,
    rise: f32,
};

const views = [_]View{
    .{ .name = "in the woods", .x = 70.0, .y = 40.0, .height = 5.0, .turn = 200.0, .rise = 2.0 },
    .{ .name = "at the clearing", .x = -30.0, .y = -16.0, .height = 5.0, .turn = 28.0, .rise = 0.0 },
    .{ .name = "up in the crowns", .x = 55.0, .y = -60.0, .height = 6.0, .turn = 120.0, .rise = 40.0 },
    .{ .name = "over the trees", .x = -90.0, .y = 60.0, .height = 95.0, .turn = -35.0, .rise = -25.0 },
};

/// The light of a time of day.
const Hour = struct {
    name: []const u8,
    sun: Vec,
    sun_light: Vec,
    zenith: Vec,
    horizon: Vec,
    exposure: f32,
};

const hours = [_]Hour{
    .{
        .name = "day",
        .sun = vec(0.55, 0.35, 0.75),
        .sun_light = vec(3.4, 3.0, 2.4),
        .zenith = vec(0.25, 0.45, 0.80),
        .horizon = vec(0.75, 0.82, 0.90),
        .exposure = 1.3,
    },
    .{
        .name = "evening",
        .sun = vec(0.75, -0.55, 0.28),
        .sun_light = vec(2.6, 1.4, 0.6),
        .zenith = vec(0.10, 0.16, 0.34),
        .horizon = vec(0.62, 0.42, 0.34),
        .exposure = 2.0,
    },
    .{
        .name = "night",
        .sun = vec(0.0, 0.0, -1.0),
        .sun_light = splat(0.0),
        .zenith = vec(0.004, 0.007, 0.016),
        .horizon = vec(0.010, 0.014, 0.024),
        .exposure = 5.0,
    },
};

const Times = struct {
    const frames_per_report: u32 = 30;
    is_on: bool = false,
    frame_count: u32 = 0,
};

/// The switches that have a button on the window.
const Button = enum { place, hour, fire, bounces };

const State = struct {
    gpa: Allocator,
    font: z.Font,
    pipe: fl.Pipe,
    land: fl.Land,
    draw_image: z.DrawComputeImage,
    maker: LandMaker,
    first_level: u32,
    view: usize = 0,
    hour: usize = 0,
    shown: u32 = fl.kernels.view_picture,
    has_fire: bool = true,
    straight_light: u32 = fl.kernels.straight_by_rays,
    edges: u32 = fl.kernels.edges_soft,
    has_bounces: bool = true,
    /// Which of `point_budgets`.
    budget: usize = 0,
    /// The eye goes in a circle by itself, to see what movement does to the light.
    is_circling: bool = false,
    circled_frames: u32 = 0,
    /// What the light keeps of the frames before.
    past: fl.Past = .{},
    /// Who looks at the forest, once the land is there to look for an open place.
    walker: ?Walker = null,
    /// Whether a button has the mouse or the finger that went down on it: it does nothing else until it lifts.
    is_on_button: bool = false,
    /// Whether somebody has walked or looked around: then nobody needs to be told how.
    has_walked: bool = false,
    is_truth: bool = false,
    /// How many light paths the truth's picture has for each pixel.
    path_count: u32 = 0,
    frame: u32 = 0,
    /// The time from one picture to the next, the mean of about the last 30: a phone's speed is read from the page.
    picture_seconds: f32 = 0.0,
    times: Times = .{},
    stats_request: ?fl.Pipe.RangeRequest(.work) = null,
};

fn deinit(gpa: Allocator, s: *State) void {
    if (s.stats_request) |*request| {
        request.discard();
    }
    s.draw_image.deinit();
    s.pipe.deinit();
    s.land.deinit();
    s.maker.deinit(gpa);
    z.unloadFont(gpa, s.font);
}

fn initState(gpa: Allocator, f: *z.Frame, s: *State) !void {
    const font: z.Font = try z.loadFont(f, gpa, atkinson_mono_ttf, 20);
    errdefer z.unloadFont(gpa, font);
    var pipe: fl.Pipe = try fl.initPipe(
        &fl.kernels.kernels,
        gpa,
        f.gpu.device,
        f.gpu.queue,
        land_size,
        most_levels,
        most_pixels,
    );
    errdefer pipe.deinit();
    var land: fl.Land = try .init(gpa, land_size);
    errdefer land.deinit();
    for (0..ring_count) |ring| {
        try land.moveWindow(_u32(ring), land_maker.table_first);
    }
    var palette: [fl.kernels.palette_words]u32 = @splat(0);
    for (palette[0..forest_file.material_count], 0..) |*color, index| {
        const material: Material = @fromBackingInt(@intCast(index));
        color.* = vr.packColor(forest_file.albedo(material));
    }
    pipe.uploadAt(.looks, 0, &palette);
    var maker: LandMaker = try .init(gpa, .{ .seed = 1 }, ring_count);
    errdefer maker.deinit(gpa);
    const draw_image: z.DrawComputeImage = try .init(gpa, f.gpu, pipe.deviceField(.display));
    const is_phone: bool = @min(f.window.widthf(), f.window.heightf()) < phone_width;
    s.* = .{
        .gpa = gpa,
        .font = font,
        .pipe = pipe,
        .land = land,
        .draw_image = draw_image,
        .maker = maker,
        .first_level = if (is_phone) 1 else 0,
    };
}

/// The picture has the window's shape, and as many pixels as the window or as the buffers hold.
fn pictureSize(f: *const z.Frame) [2]u32 {
    const width: f32 = @max(f.window.widthf(), 16.0);
    const height: f32 = @max(f.window.heightf(), 16.0);
    const scale: f32 = @min(@sqrt(_f32(most_pixels) / (width * height)), 1.0);
    return .{ @trunc(width * scale), @trunc(height * scale) };
}

/// Where the land's maker leaves what the cubes are made of.
const LooksSink = struct {
    pipe: *fl.Pipe,

    pub fn putLooks(
        sink: LooksSink,
        record: u32,
        materials: *const [vr.cubes_per_chunk]Material,
    ) void {
        const words: *align(1) const [fl.kernels.looks_words]u32 = @ptrCast(materials);
        var aligned: [fl.kernels.looks_words]u32 = undefined;
        @memcpy(&aligned, words);
        sink.pipe.uploadAt(.looks, fl.kernels.palette_words + record * fl.kernels.looks_words, &aligned);
    }
};

fn paramsOf(s: *const State, walker: Walker, size: [2]u32) fl.Params {
    const eye: Vec = walker.eye;
    const hour: Hour = hours[s.hour];
    const turn: f32 = walker.turn / 360.0;
    const rise: f32 = walker.rise / 360.0;
    const level: f32 = cosTurns(rise);
    const forward: Vec = vec(level * cosTurns(turn), level * sinTurns(turn), sinTurns(rise));
    const right: Vec = normalize3(cross(forward, vec(0.0, 0.0, 1.0)));
    const up: Vec = cross(right, forward);
    const half_height: f32 = 0.6;
    const across: Vec = right * splat(half_height * _f32(size[0]) / _f32(size[1]));
    const upward: Vec = up * splat(half_height);
    const sun: Vec = normalize3(hour.sun);
    return .{
        .eye_x = eye[0],
        .eye_y = eye[1],
        .eye_z = eye[2],
        .width = size[0],
        .forward_x = forward[0],
        .forward_y = forward[1],
        .forward_z = forward[2],
        .height = size[1],
        .right_x = across[0],
        .right_y = across[1],
        .right_z = across[2],
        .frame = s.frame,
        .up_x = upward[0],
        .up_y = upward[1],
        .up_z = upward[2],
        .sun_x = sun[0],
        .sun_y = sun[1],
        .sun_z = sun[2],
        .sun_red = hour.sun_light[0],
        .sun_green = hour.sun_light[1],
        .sun_blue = hour.sun_light[2],
        .zenith_red = hour.zenith[0],
        .zenith_green = hour.zenith[1],
        .zenith_blue = hour.zenith[2],
        .horizon_red = hour.horizon[0],
        .horizon_green = hour.horizon[1],
        .horizon_blue = hour.horizon[2],
        .exposure = hour.exposure,
        .first_level = s.first_level,
        .level_count = most_levels - s.first_level,
        .fire_count = if (s.has_fire) 1 else 0,
        .view = s.shown,
        .path_count = s.path_count,
        .most_bounces = 16,
        .straight_light = s.straight_light,
        .edges = s.edges,
        .has_bounces = @intFromBool(s.has_bounces),
        .points_a_frame = point_budgets[s.budget],
    };
}

/// Starts or stops the kernels' times. What the pipe marked before the start is read and dropped.
fn toggleTimes(s: *State) void {
    if (comptime z.host.is_browser) {
        return;
    }
    const is_timed: bool = s.pipe.enableTimings(.{ .mark_capacity = 1024, .per_dispatch = true }) catch false;
    if (!is_timed) {
        log.warn("forest_light: this GPU has no clock", .{});
        return;
    }
    s.times = .{ .is_on = !s.times.is_on };
    var dropped_microseconds: [1]f64 = @splat(0);
    var dropped_segments: [1]u32 = @splat(0);
    _ = s.pipe.readTimings(&dropped_microseconds, &dropped_segments, &.{}, &.{});
}

/// Counts a frame, and writes the kernels' mean times to the log when a report is full.
fn stepTimes(s: *State) void {
    if (comptime z.host.is_browser) {
        return;
    }
    if (!s.times.is_on) {
        return;
    }
    s.times.frame_count += 1;
    if (s.times.frame_count < Times.frames_per_report) {
        return;
    }
    var phase_microseconds: [1]f64 = @splat(0);
    var phase_segments: [1]u32 = @splat(0);
    var microseconds: [kernel_count]f64 = @splat(0);
    var dispatches: [kernel_count]u64 = @splat(0);
    _ = s.pipe.readTimings(&phase_microseconds, &phase_segments, &microseconds, &dispatches);
    for (fl.kernels.kernels, microseconds, dispatches) |name, total, dispatch_count| {
        if (dispatch_count > 0) {
            const milliseconds: f64 = total / 1000.0 / _f64(s.times.frame_count);
            log.info("GPU times: {s}, {s} | {s} | {d:.3} ms a frame", .{
                views[s.view].name, hours[s.hour].name, name, milliseconds,
            });
        }
    }
    s.times.frame_count = 0;
}

fn writeStats(s: *const State, work: *const [fl.kernels.work_list]u32) void {
    const stats: *const [fl.kernels.stat_count]u32 = work[fl.kernels.work_stats..][0..fl.kernels.stat_count];
    const names = [_][]const u8{ "eye", "sun", "points", "fire" };
    const firsts = [_]u32{ fl.kernels.stat_eye, fl.kernels.stat_sun, fl.kernels.stat_points, fl.kernels.stat_fire };
    for (names, firsts) |name, first| {
        const rays: f64 = _f64(@max(stats[first], 1));
        log.info("rays: {s}, {s} | {s} | {d} rays, {d:.1} steps and {d:.1} words a ray, at most {d} steps", .{
            views[s.view].name,
            hours[s.hour].name,
            name,
            stats[first],
            _f64(stats[first + 1]) / rays,
            _f64(stats[first + 2]) / rays,
            stats[first + 3],
        });
    }
    log.info("rays: {s}, {s} | {d} points cast rays in this frame; {d} rays lost", .{
        views[s.view].name,
        hours[s.hour].name,
        work[fl.kernels.work_list_count],
        stats[fl.kernels.stat_lost],
    });
}

/// Under the line of text, from the left.
fn boundsOf(f: *const z.Frame, button: Button) Rectangle {
    const count: f32 = _f32(std.enums.values(Button).len);
    const gap: f32 = 8.0;
    const width: f32 = @min((f.window.widthf() - gap) / count - gap, 110.0);
    return .{ .x = gap + _f32(@backingInt(button)) * (width + gap), .y = 36.0, .width = width, .height = 40.0 };
}

/// The button that the mouse or a finger went down on in this frame.
fn pressedButton(f: *z.Frame, s: *State) ?Button {
    const has_finger: bool = z.getTouchPointCount(f.input) > 0;
    if (!has_finger and !z.isMouseButtonDown(f.input, .left)) {
        s.is_on_button = false;
    }
    if (!z.isMouseButtonPressed(f.input, .left)) {
        return null;
    }
    const at: Vec2 = if (has_finger) z.getTouchPosition(f.input, 0) else z.getMousePosition(f.input);
    for (std.enums.values(Button)) |button| {
        if (boundsOf(f, button).contains(at)) {
            s.is_on_button = true;
            return button;
        }
    }
    return null;
}

fn goTo(s: *State, view: usize) void {
    s.view = view;
    s.walker = null;
    s.is_circling = false;
    s.circled_frames = 0;
    s.path_count = 0;
}

fn handleSwitches(f: *z.Frame, s: *State) void {
    const pressed: ?Button = pressedButton(f, s);
    const number_keys = [_]z.KeyboardKey{ .one, .two, .three, .four };
    for (number_keys, 0..) |key, index| {
        if (z.isKeyPressed(f.input, key)) {
            goTo(s, index);
        }
    }
    if (pressed == .place) {
        goTo(s, (s.view + 1) % views.len);
    }
    if (z.isKeyPressed(f.input, .n) or pressed == .hour) {
        s.hour = (s.hour + 1) % hours.len;
        s.path_count = 0;
    }
    if (z.isKeyPressed(f.input, .f) or pressed == .fire) {
        s.has_fire = !s.has_fire;
        s.path_count = 0;
    }
    if (z.isKeyPressed(f.input, .g)) {
        s.is_circling = !s.is_circling;
    }
    if (z.isKeyPressed(f.input, .p)) {
        s.is_truth = !s.is_truth;
        s.path_count = 0;
    }
    if (z.isKeyPressed(f.input, .b) or pressed == .bounces) {
        s.has_bounces = !s.has_bounces;
    }
    if (z.isKeyPressed(f.input, .l)) {
        s.straight_light = (s.straight_light + fl.kernels.straight_count - 1) % fl.kernels.straight_count;
        s.path_count = 0;
    }
    if (z.isKeyPressed(f.input, .e)) {
        s.edges = (s.edges + 1) % fl.kernels.edges_count;
    }
    if (z.isKeyPressed(f.input, .v)) {
        s.shown = (s.shown + 1) % fl.kernels.view_count;
    }
    if (z.isKeyPressed(f.input, .k)) {
        s.budget = (s.budget + 1) % point_budgets.len;
        log.info("at most {d} points cast their rays in a frame", .{point_budgets[s.budget]});
    }
    if (z.isKeyPressed(f.input, .t)) {
        toggleTimes(s);
    }
}

fn makeLand(s: *State) void {
    var columns_left: u32 = if (z.host.is_browser) 2 else 16;
    while (columns_left > 0 and !s.maker.isDone()) : (columns_left -= 1) {
        s.maker.makeColumn(&s.land, LooksSink{ .pipe = &s.pipe }) catch |err| {
            log.err("forest_light: the land is not whole: {s}", .{@errorName(err)});
            s.maker.next_ring = ring_count;
        };
        if (s.maker.isDone()) {
            log.info("the land: {d} chunks have a record", .{s.land.recordCount()});
        }
    }
    if (s.land.writes.items.len > 0) {
        s.past.disturb();
    }
    fl.sendLand(&s.pipe, &s.land);
}

/// Has the frame's kernels compiled, in a browser beside the page, and says how many are ready. A phone compiles them
/// one after another: a large one takes much of its memory.
fn countReadyKernels(s: *State) u32 {
    const is_phone: bool = s.first_level > 0;
    var ready_count: u32 = 0;
    inline for (frame_kernels) |name| {
        if (s.pipe.prepareKernel(name)) {
            ready_count += 1;
        } else if (is_phone) {
            return ready_count;
        }
    }
    return ready_count;
}

fn runKernels(s: *State) void {
    const pixels: u32 = s.pipe.params.width * s.pipe.params.height;
    const is_truth: bool = s.is_truth and s.pipe.prepareKernel("tracePaths");
    s.pipe.run("castEye", pixels);
    if (is_truth) {
        s.pipe.run("tracePaths", pixels);
        s.path_count += 1;
    } else {
        fl.lightFrame(&s.pipe, &s.past);
    }
    s.pipe.run("showPicture", pixels);
    if (is_truth or s.straight_light != fl.kernels.straight_by_rays) {
        s.past.forget();
    }
}

/// Who looks, in this frame. While the land is made, from the best place there is so far.
fn stepWalker(f: *z.Frame, s: *State) Walker {
    if (s.walker) |*walker| {
        if (!s.is_on_button and walker.step(f, s.maker.forest, &s.land)) {
            s.has_walked = true;
            s.path_count = 0;
        }
        return walker.*;
    }
    const view: View = views[s.view];
    const walker: Walker = .{
        .eye = land_maker.openPlaceNear(s.maker.forest, &s.land, view.x, view.y, view.height),
        .height = view.height,
        .turn = view.turn,
        .rise = view.rise,
    };
    if (s.maker.isDone()) {
        s.walker = walker;
    }
    return walker;
}

/// What the window shows until the light's kernels are compiled.
fn drawWait(f: *z.Frame, s: *const State, ready_count: u32) void {
    var line_buffer: [80]u8 = undefined;
    const line: []const u8 = bufPrint(&line_buffer, "The light is being prepared: {d} of {d}", .{
        ready_count,
        frame_kernels.len,
    }) catch "";
    z.clearViewport(f, z.colors.slate_900);
    f.gl.text(.{ 10, 10 }, line, .{ .size = 16, .color = z.colors.slate_100, .font = &s.font });
    z.endDrawing(f.gl);
}

fn drawPanel(f: *z.Frame, s: *const State) void {
    var line_buffer: [160]u8 = undefined;
    // The time comes first: so it is seen on a phone held upright too.
    const milliseconds: f32 = 1000.0 * s.picture_seconds;
    const line: []const u8 = if (s.is_truth) bufPrint(&line_buffer, "{d:.1} ms, {d} light paths a pixel", .{
        milliseconds,
        s.path_count,
    }) catch "" else bufPrint(&line_buffer, "{d:.1} ms, {d} x {d}, {s}", .{
        milliseconds,
        s.pipe.params.width,
        s.pipe.params.height,
        views[s.view].name,
    }) catch "";
    const line_width: f32 = z.measureText(s.font, line, 16)[0];
    f.gl.rect(.{ .x = 5, .y = 5, .width = line_width + 10, .height = 26 }, .{ .color = button_color });
    f.gl.text(.{ 10, 10 }, line, .{ .size = 16, .color = z.colors.slate_100, .font = &s.font });
    for (std.enums.values(Button)) |button| {
        const label: []const u8 = switch (button) {
            .place => "Place",
            .hour => hours[s.hour].name,
            .fire => if (s.has_fire) "Fire on" else "Fire off",
            .bounces => if (s.has_bounces) "Bounces on" else "Bounces off",
        };
        const bounds: Rectangle = boundsOf(f, button);
        f.gl.rect(bounds, .{ .color = button_color });
        const middle: Vec2 = .{ bounds.x + 0.5 * bounds.width, bounds.y + 0.5 * bounds.height };
        const corner: Vec2 = middle - z.measureText(s.font, label, 16) * splat2(0.5);
        f.gl.text(corner, label, .{ .size = 16, .color = z.colors.slate_100, .font = &s.font });
    }
    if (!s.has_walked) {
        const help: []const u8 = if (s.first_level > 0)
            "left thumb walks, right thumb looks"
        else
            "drag to look, W A S D to walk";
        f.gl.text(.{ 10, 86 }, help, .{ .size = 16, .color = z.colors.slate_100, .font = &s.font });
    }
}

fn update(f: *z.Frame, s: *State) void {
    handleSwitches(f, s);
    makeLand(s);
    const ready_count: u32 = countReadyKernels(s);
    if (ready_count < frame_kernels.len) {
        drawWait(f, s, ready_count);
        return;
    }

    // The truth holds the flames still, so that its sum is of one picture.
    const fires = [1]fl.Fire{.{
        .place = s.maker.forest.firePlace() + vec(0.0, 0.0, 0.6),
        .size = 1.2,
        .light = vec(150.0, 62.0, 15.0),
        .flames = if (s.is_truth) @splat(1.0) else fl.flamesAt(_f32(s.frame) / 60.0, 0.0),
    }};
    fl.sendFires(&s.pipe, &s.past, if (s.has_fire) &fires else &.{});
    var walker: Walker = stepWalker(f, s);
    s.circled_frames += @intFromBool(s.is_circling);
    // A circle 6 cubes wide in 10 seconds.
    const circled: f32 = _f32(s.circled_frames) / 600.0;
    walker.eye += vec(3.0 * sinTurns(circled), 3.0 - 3.0 * cosTurns(circled), 0.0);
    const size: [2]u32 = pictureSize(f);
    if (size[0] != s.pipe.params.width or size[1] != s.pipe.params.height) {
        s.path_count = 0;
    }
    s.pipe.params = paramsOf(s, walker, size);
    s.past.step(&s.pipe.params);
    // The rays are counted in a frame of their own when a key asks: adding them up takes time.
    const is_counting: bool = z.isKeyPressed(f.input, .c) and s.stats_request == null;
    if (is_counting) {
        const zeros: [fl.kernels.stat_count]u32 = @splat(0);
        s.pipe.uploadAt(.work, fl.kernels.work_stats, &zeros);
        s.pipe.params.is_counting = 1;
    }
    runKernels(s);
    if (is_counting) {
        s.stats_request = s.pipe.requestRange(s.gpa, .work, 0, fl.kernels.work_list) catch null;
    } else if (s.stats_request) |*request| {
        var work: [fl.kernels.work_list]u32 = undefined;
        if (request.collect(&work)) {
            s.stats_request = null;
            writeStats(s, &work);
        }
    }
    stepTimes(s);
    // A picture that waited, for the land or because the page was hidden, says little about the speed.
    const seconds: f32 = @min(f.time.delta_time, 0.1);
    s.frame += 1;
    s.picture_seconds += (seconds - s.picture_seconds) / _f32(@min(s.frame, 30));

    z.clearViewport(f, z.colors.slate_900);
    s.draw_image.draw(f.gl, size[0], size[1], .{});
    drawPanel(f, s);
    z.endDrawing(f.gl);
}

pub const app: z.AppSpec(State) = .{
    .config = .{
        .window = .{
            .title = "zimr - Light in the forest",
            .width = 1280,
            .height = 720,
            .scale_mode = .responsive,
        },
    },
    .init = initState,
    .memory = .managed,
    .deinit = deinit,
    .update = update,
};
