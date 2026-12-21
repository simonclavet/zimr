//! helmet_compare - the Damaged Helmet at one angle, its maps switched between Khronos's 2048 originals and the 1024
//! bake every helmet page loads (the asset table's `damaged_helmet_source` and `damaged_helmet`; helmet_maps_plan.md,
//! M4). A tap, a click or the space bar switches; a pinch or the wheel zooms with the angle kept, so the two are seen
//! on the same pixels - close up, where a map's resolution shows.
//!
//! Both helmets are loaded at the start, each with its mip chain as pbr3d loads maps, so a switch is instant.

const std = @import("std");
const Allocator = std.mem.Allocator;
const z = @import("zimr");
const zm = @import("zm");
const Camera3D = zm.Camera3D;
const Color = zm.Color;
const Mat = zm.Mat;
const Vec = zm.Vec;
const Vec2 = zm.Vec2;
const clamp = zm.clamp;
const pointVec = zm.pointVec;
const rotationX = zm.rotationX;

const assets = @import("assets");
/// The helmet as Khronos publishes it, its five maps at 2048.
const source_glb: []const u8 = assets.damaged_helmet_source.bytes();
/// The helmet as every helmet page loads it, its maps baked at 1024.
const baked_glb: []const u8 = assets.damaged_helmet.bytes();
const atkinson_mono_ttf = @embedFile("atkinson_mono_ttf");
const pbr_vs_wgsl = @embedFile("pbr_vs.wgsl");
const pbr_fs_wgsl = @embedFile("pbr_fs.wgsl");

/// The one angle: damaged_helmet's opening view, its field of view (0.8 radians) in degrees.
const yaw: f32 = 0.6;
const pitch: f32 = 0.15;
const field_of_view_degrees: f32 = 45.84;
/// The camera's distance from the helmet: damaged_helmet's opening one, and its zoom's range.
const opening_distance: f32 = 3.2;
const nearest_distance: f32 = 1.4;
const farthest_distance: f32 = 9.0;

const State = struct {
    renderer: z.pbr3d.Renderer,
    /// The maps at 2048: Khronos's originals.
    source: z.pbr3d.Model,
    /// The maps at 1024: the bake.
    baked: z.pbr3d.Model,
    font: z.Font,
    shows_source: bool,
    distance: f32,
    /// The two fingers' spacing a frame ago; 0 when not pinching.
    previous_pinch: f32,
    /// Whether the press under way has pinched: its release switches nothing.
    press_pinched: bool,
};

fn initState(gpa: Allocator, f: *z.Frame, s: *State) !void {
    const gpu_frame: *z.GpuFrame = f.gpu;
    var renderer: z.pbr3d.Renderer = try .init(.{
        .device = gpu_frame.device,
        .queue = gpu_frame.queue,
        .gpa = gpa,
        .surface_format = gpu_frame.backbuffer_format,
        .depth_format = .depth24_plus,
        .vs_wgsl = pbr_vs_wgsl,
        .fs_wgsl = pbr_fs_wgsl,
        .cull_mode = .back, // a closed mesh, its winding and normals right
    });
    errdefer renderer.deinit();
    var source: z.pbr3d.Model = try renderer.loadGltf(source_glb);
    errdefer source.deinit();
    var baked: z.pbr3d.Model = try renderer.loadGltf(baked_glb);
    errdefer baked.deinit();
    const font: z.Font = try z.loadFont(f, gpa, atkinson_mono_ttf, 24);
    s.* = .{
        .renderer = renderer,
        .source = source,
        .baked = baked,
        .font = font,
        .shows_source = false,
        .distance = opening_distance,
        .previous_pinch = 0,
        .press_pinched = false,
    };
}

fn deinit(gpa: Allocator, s: *State) void {
    z.unloadFont(gpa, s.font);
    s.baked.deinit();
    s.source.deinit();
    s.renderer.deinit();
}

/// The zoom, as damaged_helmet zooms: a pinch on a phone, the wheel on a laptop, within the same range.
fn readZoom(f: *z.Frame, s: *State) void {
    const is_pinching: bool = z.getTouchPointCount(f.input) >= 2;
    if (is_pinching) {
        const first: Vec2 = z.getTouchPosition(f.input, 0);
        const second: Vec2 = z.getTouchPosition(f.input, 1);
        const across: f32 = first[0] - second[0];
        const down: f32 = first[1] - second[1];
        const spacing: f32 = @sqrt(across * across + down * down);
        const was_pinching: bool = s.previous_pinch > 0;
        if (was_pinching) {
            // Fingers spreading come closer.
            s.distance = clamp(s.distance - (spacing - s.previous_pinch) * 0.01, nearest_distance, farthest_distance);
        }
        s.previous_pinch = spacing;
        s.press_pinched = true;
    } else {
        s.previous_pinch = 0;
    }
    const wheel: f32 = z.getMouseWheelMove(f.input);
    if (wheel != 0) {
        s.distance = clamp(s.distance - wheel * 0.3, nearest_distance, farthest_distance);
    }
}

/// Whether this frame asks for the other maps: the space bar, or a tap or a click ending - but not the end of a
/// pinch.
fn switchAsked(f: *z.Frame, s: *State) bool {
    const key_pressed: bool = z.isKeyPressed(f.input, .space);
    const tapped: bool = z.isMouseButtonReleased(f.input, .left) and !s.press_pinched;
    const pointer_is_down: bool = z.isMouseButtonDown(f.input, .left) or z.getTouchPointCount(f.input) > 0;
    if (!pointer_is_down) {
        // The press is over: the next starts unpinched.
        s.press_pinched = false;
    }
    return key_pressed or tapped;
}

/// Which maps are showing, at the top, and how to switch and zoom, at the bottom.
fn drawLabels(f: *z.Frame, s: *State) void {
    const bright: Color = .{ .r = 235, .g = 235, .b = 245, .a = 255 };
    const dim: Color = .{ .r = 150, .g = 150, .b = 165, .a = 255 };
    const showing: []const u8 = if (s.shows_source) "maps 2048 - the original" else "maps 1024 - the bake";
    f.gl.text(.{ 16, 14 }, showing, .{ .size = 24, .color = bright, .font = &s.font });
    const hint: []const u8 = "tap or space: switch   pinch or wheel: zoom";
    f.gl.text(.{ 16, f.window.heightf() - 30 }, hint, .{ .size = 16, .color = dim, .font = &s.font });
}

fn update(f: *z.Frame, s: *State) void {
    readZoom(f, s);
    if (switchAsked(f, s)) {
        s.shows_source = !s.shows_source;
    }
    const pitch_cosine: f32 = @cos(pitch);
    const eye: Vec = pointVec(
        s.distance * pitch_cosine * @sin(yaw),
        s.distance * @sin(pitch),
        s.distance * pitch_cosine * @cos(yaw),
    );
    const camera: Camera3D = .{ .position = eye, .target = pointVec(0, 0, 0), .fovy_deg = field_of_view_degrees };
    const light: z.pbr3d.Light = .{
        .dir = .{ -0.5, -0.6, -0.6 },
        .color = .{ 1, 1, 1 },
        .ambient = .{ 0.2, 0.22, 0.26 },
    };
    // pbr3d.loadGltf leaves out the glTF's node transform, and the helmet's mesh is Z-up, its visor towards +Y: a
    // quarter turn about X stands it upright, its visor forward - as damaged_helmet stands it.
    const model_matrix: Mat = rotationX(1.5707963);
    const shown: z.pbr3d.Model = if (s.shows_source) s.source else s.baked;

    z.clearViewport(f, .{ .r = 5, .g = 6, .b = 10, .a = 255 });
    z.beginMode3D(f.gl, camera);
    z.drawModel3D(f.gl, &s.renderer, light, shown, model_matrix);
    z.endMode3D(f.gl);
    drawLabels(f, s);
}

pub const app: z.AppSpec(State) = .{
    .config = .{
        .window = .{
            .title = "zimr - WebGPU - the helmet's maps: 2048 | 1024",
            .width = 800,
            .height = 600,
            .scale_mode = .responsive,
            .depth_format = .depth24_plus,
        },
    },
    .init = initState,
    .memory = .managed,
    .deinit = deinit,
    .update = update,
};
