//! examples/zimr_raytracer_v2/zimr_raytracer_v2.zig - Interactive showcase &
//! benchmark studio driving `zimr`'s promoted Embree-class `z.bvtree` + `raytracer`
//! GPU compute path tracer across `BVH2`/`QBVH8`, `LOW`/`MEDIUM`/`HIGH`/`REFIT`,
//! two-branch GPU Refit (Vulkan PushConstants vs WebGPU Uniform), and 3 envelopes.

const std = @import("std");
const Allocator = std.mem.Allocator;
const bufPrint = std.fmt.bufPrint;
const concat = std.mem.concat;
const panic = std.debug.panic;
const log = std.log;
const sliceAsBytes = std.mem.sliceAsBytes;
const ArrayList = std.ArrayList;
const ArenaAllocator = std.heap.ArenaAllocator;
const Io = std.Io;
const z = @import("zimr");
const zm = @import("zm");
const rt = @import("raytracer");
const toys = @import("toy_box.zig");
const panels = @import("panels.zig");
const torchlit_house = @import("torchlit_house.zig");
const House = torchlit_house.House;
const two_level_scene = @import("two_level_scene.zig");
const TwoLevelScene = two_level_scene.TwoLevelScene;
const bvh = z.bvtree;
const rk = rt.rk;
const Picture = rt.view.Picture;
const PixelSteps = rt.view.PixelSteps;
const TileGrid = rt.view.TileGrid;

const Vec = zm.Vec;
const Vec2 = zm.Vec2;
const vec = zm.vec;
const splat = zm.splat;
const length2 = zm.length2;
const normalize3 = zm.normalize3;
const _f32 = zm._f32;
const _f64 = zm._f64;
const _u32 = zm._u32;
const clamp = zm.clamp;
const lerp = zm.lerp;
const clamp01 = zm.clamp01;
const Color = zm.Color;
const Ray = zm.Ray;
const Camera3D = zm.Camera3D;
const distance3 = zm.distance3;
const Rectangle = z.Rectangle;

const atkinson_mono_ttf = @embedFile("atkinson_mono_ttf");
const rt_assets = @import("assets");
const damaged_helmet_glb: []const u8 = rt_assets.damaged_helmet_rt.bytes();
const barn_lamp_glb: []const u8 = rt_assets.barn_lamp_rt.bytes();
const bunny_obj: []const u8 = rt_assets.bunny.bytes();

const Pipe = rt.Pipe;
pub const RenderEnvelope = rt.RenderEnvelope;

/// The most pixels the processor's own preview has.
const cpu_preview_pixels: u32 = 240 * 135;
const parity_probe_width: u32 = 64;
/// The most pixels in a tile of the video's picture and of the still, which take a few tiles a frame.
const still_tile_pixels: u32 = 128 * 128;
const tiles_per_ui_frame: u32 = 2;
/// A PHONE'S PICTURES have fewer pixels, and go to its GPU a tile a frame, one at a time, so that no call keeps it for
/// long. The realtime picture is two tiles, however the camera turns: a tile may hold a little more than half of it,
/// since two halves are not always alike to the pixel. A phone that is slower than 22 pictures a second gets fewer
/// pixels, and at last a picture of one tile.
const mobile_rt_pixel_steps = [_]u32{ 86_000, 62_000, 43_500 };
const mobile_rt_tile_pixels: u32 = 44_000;
const mobile_rt_longest_time: f32 = 1.0 / 22.0;
const mobile_video_pixels: u32 = 180_000;
const mobile_still_pixels: u32 = 380_000;
/// The most bounces the panel's slider and the keys `[` and `]` go to.
const most_bounces: u32 = 12;
const mobile_default_bounces: u32 = 3;
/// In a phone's scenes that live by light from the walls and the floor (`usualBounces`).
const mobile_room_bounces: u32 = 5;
/// The passes for glass (`glassPasses`), on a computer and on a phone. A ball takes two, in and out again; a bunny's
/// ears, and what glass throws back inside, take more.
const most_glass_passes: u32 = 6;
const mobile_glass_passes: u32 = 4;
/// For so many pictures after the camera last moved, a phone's rays bounce once less.
const mobile_drag_pictures: u8 = 3;

/// Before the first picture: one pixel, over all of the window.
const blank_picture: Picture = .{ .place = .whole(1.0, 1.0), .width = 1, .height = 1 };
/// Material slot offset reserved for procedural studio floor / wall geometry (`0 = floor`, `1 = wall`).
const imported_mat_offset: u32 = 2;

const orbit_opts: z.OrbitOptions = .{
    .orbit_sensitivity = 0.006,
    .min_distance = 0.8,
    .max_distance = 25.0,
    .min_pitch = -0.75,
    .max_pitch = 1.45,
    .fovy_deg = 45.0,
};
/// Selectable showcase scenes: procedural GI/BVTree benchmarks, curated real-world
/// textured PBR / volumetric-glass Khronos & Stanford models, and user-dropped files.
pub const SceneId = enum(u32) {
    cornell_box = 0,
    damaged_helmet = 1,
    barn_lamp = 2,
    stanford_bunny = 3,
    amber_dragon = 4,
    crack_stress_grid = 5,
    diagonal_slats = 6,
    instanced_garden = 7,
    sky_diagnostic = 8,
    custom_mesh = 9,
    /// The Cornell box with things in it to grab and throw: bodies of the physics engine (`toy_box.zig`).
    toy_box = 10,
    /// 36 rooms and 216 torches, on the game world (`torchlit_house.zig`).
    torchlit_house = 11,

    /// Whether the scene is made of meshes placed by instances: two trees, one above the other.
    fn isTwoLevel(scene: SceneId) bool {
        return scene == .instanced_garden or scene == .toy_box or scene == .torchlit_house;
    }

    /// Whether all of the window is its own, under a bar, on every screen: there is something in it to touch.
    fn isTouched(scene: SceneId) bool {
        return scene == .toy_box or scene == .torchlit_house;
    }

    /// Whether things of glass may stand in it. What a dropped mesh is made of is chosen in the panel.
    fn mayHaveGlass(scene: SceneId) bool {
        return switch (scene) {
            .cornell_box, .instanced_garden, .toy_box => true,
            .barn_lamp, .stanford_bunny, .amber_dragon, .custom_mesh => true,
            .damaged_helmet, .crack_stress_grid, .diagonal_slats, .sky_diagnostic => false,
            .torchlit_house => false,
        };
    }
};

/// How the camera moves, and the angle it sees through `view`. In the house the eye stands between walls: it sees more
/// at once and comes nearer, and it can go far enough up to look down on all rooms.
fn orbitOptions(scene: SceneId, view: Rectangle) z.OrbitOptions {
    if (scene != .torchlit_house) {
        return orbit_opts;
    }
    return .{
        .orbit_sensitivity = 0.005,
        .min_distance = 0.4,
        .max_distance = 75.0,
        .min_pitch = -0.75,
        .max_pitch = 1.50,
        .fovy_deg = torchlit_house.fovyDeg(view),
    };
}

/// Material presets selectable for `Stanford Bunny` and user-dropped `.obj`/`.glb`/`.stl` meshes.
const CustomMaterialPreset = enum(u32) {
    auto_pbr = 0,
    jade_glass = 1,
    amber_glass = 2,
    studio_clay = 3,
    brushed_gold = 4,
    chrome_mirror = 5,

    fn material(self: CustomMaterialPreset) rk.Material {
        return switch (self) {
            .auto_pbr => .{
                .albedo = vec(0.84, 0.81, 0.76),
                .kind = rk.material_principled,
                .roughness = 0.28,
                .metallic = 0.0,
            },
            .jade_glass => rk.Material.volumetricGlass(vec(0.24, 0.90, 0.56), 0.85, 1.54, 0.015),
            .amber_glass => rk.Material.volumetricGlass(vec(0.94, 0.56, 0.05), 0.35, 1.52, 0.01),
            .studio_clay => .{
                .albedo = vec(0.86, 0.82, 0.76),
                .kind = rk.material_principled,
                .roughness = 0.18,
                .metallic = 0.0,
            },
            .brushed_gold => .{ .albedo = vec(0.95, 0.76, 0.30), .kind = rk.material_metal, .roughness = 0.14 },
            .chrome_mirror => .{ .albedo = vec(0.92, 0.94, 0.96), .kind = rk.material_metal, .roughness = 0.03 },
        };
    }

    fn label(self: CustomMaterialPreset) [:0]const u8 {
        return switch (self) {
            .auto_pbr => "Auto",
            .jade_glass => "Jade",
            .amber_glass => "Amber",
            .studio_clay => "Porcelain",
            .brushed_gold => "Gold",
            .chrome_mirror => "Chrome",
        };
    }
};

/// Cornell's box: its walls, its lamp and its two blocks, then the two balls.
const cornell_materials = [_]rk.Material{
    .{ .albedo = vec(0.78, 0.77, 0.74) }, // 0: white matte walls / floor / ceiling
    .{ .albedo = vec(0.72, 0.14, 0.12) }, // 1: red left wall (GI color bleed)
    .{ .albedo = vec(0.14, 0.62, 0.18) }, // 2: green right wall (GI color bleed)
    .{ .kind = rk.material_emissive, .emission = vec(14.0, 12.6, 10.4) }, // 3: ceiling area light
    .{ .albedo = vec(0.82, 0.80, 0.76) }, // 4: tall matte block
    .{ .albedo = vec(0.76, 0.78, 0.82) }, // 5: short matte block
    .{ .albedo = vec(0.98, 0.99, 1.00), .kind = rk.material_dielectric, .ior = 1.5, .roughness = 0.0 }, // 6: glass
    .{ .albedo = vec(0.92, 0.94, 0.96), .kind = rk.material_metal, .roughness = 0.03 }, // 7: polished chrome
};

/// The garden's: diffuse, brushed metal, and refractive crystals.
const garden_materials = [_]rk.Material{
    .{ .albedo = vec(0.62, 0.60, 0.56), .kind = rk.material_diffuse }, // 0: warm slate-stone plinth
    .{ .albedo = vec(0.88, 0.42, 0.28), .kind = rk.material_metal, .roughness = 0.20 }, // 1: brushed copper
    .{ .albedo = vec(0.58, 0.96, 0.78), .kind = rk.material_dielectric, .ior = 1.58, .roughness = 0.03 }, // 2: emerald
    .{ .albedo = vec(0.56, 0.78, 0.99), .kind = rk.material_dielectric, .ior = 1.62, .roughness = 0.04 }, // 3: cobalt
    .{ .albedo = vec(0.96, 0.78, 0.30), .kind = rk.material_metal, .roughness = 0.08 }, // 4: polished gold hero
    .{ .albedo = vec(0.64, 0.34, 0.78), .kind = rk.material_diffuse }, // 5: matte amethyst ceramic
};

/// The toys', by the numbers of `toys.Paint`: Cornell's, then two of their own. The helmet's follow (`buildToys`).
const toy_materials = cornell_materials ++ [_]rk.Material{
    .volumetricGlass(vec(0.40, 0.86, 0.88), 0.30, 1.5, 0.0), // 8: aqua glass, deeper where it is thicker
    .{ .albedo = vec(0.95, 0.76, 0.30), .kind = rk.material_metal, .roughness = 0.10 }, // 9: gold
};
comptime {
    if (toy_materials.len != toys.first_helmet_material) {
        @compileError("a material for every one of toys.Paint, and no more");
    }
}

const slat_materials = [_]rk.Material{
    .{ .albedo = vec(0.70, 0.72, 0.76) },
    .{ .albedo = vec(0.84, 0.34, 0.20) }, // 1: dense coral cubes
    .{ .albedo = vec(0.20, 0.62, 0.45) },
    .{ .albedo = vec(0.95, 0.85, 0.55) },
    .{ .albedo = vec(0.24, 0.52, 0.78), .kind = rk.material_metal, .roughness = 0.25 }, // 4: steel blades
    .{ .albedo = vec(0.86, 0.64, 0.24), .kind = rk.material_metal, .roughness = 0.20 }, // 5: gold blades
};

const grid_materials = [_]rk.Material{.{ .albedo = vec(0.22, 0.36, 0.56), .kind = rk.material_diffuse }};

/// Snapshot of every camera degree of freedom (including pan `target`) used to
/// detect motion and reset progressive accumulation cleanly.
const CameraPose = struct {
    yaw: f32,
    pitch: f32,
    distance: f32,
    target: Vec,

    fn fromCamera(cam: z.OrbitCamera) CameraPose {
        return .{
            .yaw = cam.yaw,
            .pitch = cam.pitch,
            .distance = cam.distance,
            .target = cam.target,
        };
    }

    fn eql(a: CameraPose, b: CameraPose) bool {
        return a.yaw == b.yaw and
            a.pitch == b.pitch and
            a.distance == b.distance and
            a.target[0] == b.target[0] and
            a.target[1] == b.target[1] and
            a.target[2] == b.target[2];
    }
};

/// Snapshot of trace settings that invalidate accumulated radiance when changed.
const TraceKey = struct {
    scene: SceneId,
    envelope: RenderEnvelope,
    integrator_mode: u32,
    max_bounces: u32,
    node_format: bvh.NodeFormat,
    build_quality: bvh.BuildQuality,
    robust_mode: bvh.RobustMode,
    debug_view: u32,
    enable_shadows: bool,
    backface_cull: bool,
    use_smooth_normals: bool,
    enable_dof: bool,
    use_gpu: bool,
    heatmap_scale: f32,
    custom_mat: CustomMaterialPreset,
    bunny_mat: CustomMaterialPreset,
    has_near_lists: bool,

    fn eql(a: TraceKey, b: TraceKey) bool {
        return a.scene == b.scene and
            a.envelope == b.envelope and
            a.integrator_mode == b.integrator_mode and
            a.max_bounces == b.max_bounces and
            a.node_format == b.node_format and
            a.build_quality == b.build_quality and
            a.robust_mode == b.robust_mode and
            a.debug_view == b.debug_view and
            a.enable_shadows == b.enable_shadows and
            a.backface_cull == b.backface_cull and
            a.use_smooth_normals == b.use_smooth_normals and
            a.enable_dof == b.enable_dof and
            a.use_gpu == b.use_gpu and
            a.heatmap_scale == b.heatmap_scale and
            a.custom_mat == b.custom_mat and
            a.bunny_mat == b.bunny_mat and
            a.has_near_lists == b.has_near_lists;
    }
};

/// THE GPU'S TIME FOR EACH KERNEL, in milliseconds a frame, averaged over half a second of frames (key `T`). Each
/// dispatch is timed on the device's own clock (`Pipe.enableTimings`), so the sum is the GPU's work alone: neither the
/// wait between two frames nor the processor's share is in it. Native only: a web page can time what it draws, not its
/// kernels.
const KernelTimes = struct {
    /// How many frames one report averages. Making it waits for the device, a short pause twice a second.
    const frames_per_report: u32 = 30;
    /// The marks the pipe may write between two reports. A frame of 1280 x 720 pixels is 9 tiles; at 12 bounces each
    /// writes 39 marks, and the denoiser 10 more: about 10,800 in a report's 30 frames.
    const mark_capacity: u32 = 16_384;

    is_on: bool = false,
    /// The frames sent to the GPU since the last report.
    frame_count: u32 = 0,
    has_report: bool = false,
    /// The last report, each kernel at its place in `rk.kernels`: its milliseconds and its dispatches in one frame.
    milliseconds: [rk.kernels.len]f64 = @splat(0),
    dispatches: [rk.kernels.len]f64 = @splat(0),

    fn totalMilliseconds(self: *const KernelTimes) f64 {
        var total: f64 = 0;
        for (self.milliseconds) |kernel_milliseconds| {
            total += kernel_milliseconds;
        }
        return total;
    }
};

/// Pending async GPU <-> CPU HDR parity check across a center-row probe strip in `b_accum`.
const ParityProbe = struct {
    request: Pipe.RangeRequest(.accum),
    params: rk.Params,
    probe_x: u32,
    probe_y: u32,
};

/// The pointer's or the finger's way since it went down.
const Touch = struct {
    begin: Vec2,
    seconds: f32 = 0.0,
};

const State = struct {
    gpa: Allocator,
    font: z.Font,
    ui_host: z.UiHost,
    pipe: Pipe,
    /// What the pipe's buffers are made for: the pictures' size (`followPixelCount`) and the scene's (`buildScene`).
    budget: rk.RenderBudget,
    draw_image: z.DrawComputeImage,
    cam: z.OrbitCamera = .init(vec(0.0, 1.0, 0.0), 3.55),

    scene: SceneId = .cornell_box,
    envelope: RenderEnvelope = .realtime,
    integrator_mode: u32 = rk.integrator_path_trace,
    max_bounces: u32 = 6,
    node_format: bvh.NodeFormat = .qbvh8,
    build_quality: bvh.BuildQuality = .medium,
    bvh2_tree: ?bvh.Bvh2 = null,
    qbvh8_tree: ?bvh.Qbvh8 = null,
    grid_mesh: ?bvh.DisplacedGrid = null,
    grid_prim_upload: ?[]u32 = null,
    refit_scratch: ?[]bvh.Bounds3 = null,
    bvh2_refit_schedule: bvh.RefitSchedule = .{ .order = &.{} },
    qbvh8_refit_schedule: bvh.RefitSchedule = .{ .order = &.{} },
    refit_table_offset: u32 = 0,

    // User-dropped `.obj` / `.glb` / `.stl` multi-material scene + texture atlas.
    custom_scene: ?rt.LoadedScene = null,
    custom_mesh_name: [48]u8 = @splat(0),
    custom_mesh_name_len: usize = 0,
    custom_mat_preset: CustomMaterialPreset = .auto_pbr,
    bunny_mat_preset: CustomMaterialPreset = .jade_glass,

    // Lazy-loaded `DragonAttenuation.glb` (135k tris): read from disk natively, fetched on web gallery.
    dragon_bytes_cache: ?[]u8 = null,
    dragon_fetch_handle: u32 = 0,
    dragon_fetch_fallback: bool = false,

    /// The trees of `.instanced_garden` and `.toy_box`: shared meshes, placed by instances.
    two_level: ?TwoLevelScene = null,
    /// The bodies of `.toy_box`. They stay where they are while its trees are built again at another quality.
    toy_box: ?toys.ToyBox = null,
    /// The rooms of `.torchlit_house`, and what one can do to them.
    house: ?House = null,
    has_flicker: bool = true,
    /// Whether a path looks for its lamps among those near the place it is in, or among all of them by their power.
    has_near_lists: bool = true,
    /// Where the pointer went down, and for how long it has been since: what is neither a drag nor long is a touch.
    touch: ?Touch = null,
    /// Where the camera is on its way to.
    walk: ?torchlit_house.Walk = null,
    /// The bar says how it works until the first torch is touched.
    has_touched_a_torch: bool = false,
    /// How far apart the two fingers were that move what the hand holds nearer or farther; 0 while there are none.
    hand_spread: f32 = 0.0,
    /// The bar says how it works until the first toy is lifted.
    has_lifted_a_toy: bool = false,
    /// While toys move or flames flicker, the picture keeps its samples of the last so many seconds where nothing
    /// moved: less noise, and light and shadows that trail so much behind. At 0 every picture starts over.
    trail_time: f32 = 0.2,
    /// The time from one picture to the next, evened out over the last ten or so, and the time since the last began.
    picture_time: f32 = 1.0 / 60.0,
    time_since_picture: f32 = 0.0,
    /// How many older samples a pixel may keep in this picture (`rk.Params.history_limit`): 0 when nothing moved.
    history_limit: u32 = 0,

    bvh2_stats: bvh.BuildStats = .{},
    qbvh8_stats: bvh.BuildStats = .{},
    uploaded_node_count: u32 = 0,

    animate_refit: bool = false,
    use_gpu_refit: bool = true,
    anim_phase: f32 = 0.0,

    /// How many pixels a picture may have, as last asked for: the buffers follow at the next frame
    /// (`followPixelCount`).
    most_pixels: u32,
    /// The picture that is being traced: where it lies on the window, and its size.
    picture: Picture = blank_picture,
    /// The picture the display buffer holds, and the window shows: on a phone the last whole one.
    shown: Picture = blank_picture,
    /// Whether the window shows it smoothly, or each pixel as a plain rectangle (key `S`).
    is_smooth: bool = true,
    /// The realtime picture with as many pixels as the processor's twin holds (key `H`), however fine the screen is:
    /// 1280 x 720 over a window of that shape, on the web 960 x 540.
    is_full_size: bool = false,
    use_gpu: bool = true,
    robust_mode: bvh.RobustMode = .robust_pluecker,
    debug_view: u32 = rk.debug_shaded,
    enable_shadows: bool = true,
    backface_cull: bool = false,
    use_smooth_normals: bool = true,
    enable_denoise: bool = true,
    last_denoise: bool = true,
    enable_dof: bool = false,
    exposure: f32 = 1.0,
    last_exposure: f32 = 1.0,
    heatmap_scale: f32 = 24.0,

    // Progressive / tile-chunked accumulation state.
    frame_index: u32 = 0,
    sample_count: u32 = 0,
    /// The next tile of the video's picture and of the still, and of a phone's picture. Always 0 on a computer, which
    /// traces a whole realtime picture every frame.
    tile_cursor: u32 = 0,
    render_elapsed_s: f32 = 0.0,
    still_paused: bool = false,
    still_finished: bool = false,
    cpu_self_check_ok: bool = false,

    // Mobile / compact-viewport safe execution state.
    mobile_rt_mode: bool = false,
    mobile_last_upright: bool = false,
    /// How many more pictures bounce once less (`mobile_drag_pictures`).
    mobile_drag_pictures_left: u8 = 0,
    /// What all tiles of the picture under way are traced with: the camera, the lamp and the settings it began with.
    mobile_params: rk.Params = .{},
    /// How many pixels a phone's realtime picture has: as many as the phone keeps up with.
    mobile_pixels: PixelSteps = .{ .steps = &mobile_rt_pixel_steps },
    is_drawer_open: bool = false,
    /// All of the window, in points, from (0, 0).
    window: Rectangle = .init(0.0, 0.0, 960.0, 540.0),

    stats_request: ?Pipe.RangeRequest(.stats) = null,
    gpu_wait_ms: f32 = 0.0,
    last_gpu_ms: f32 = 0.0,
    last_stats: [rk.stats_word_count]u32 = @splat(0),
    kernel_times: KernelTimes = .{},

    parity_probe: ?ParityProbe = null,
    parity_checked: bool = false,
    parity_ok: bool = false,
    parity_max_diff: u32 = 0,

    // Pure-Zig PNG export state (`rt.PngExporter` -> `z.codecs.png.encode` + `z.userfile`).
    png_exporter: rt.PngExporter = .{},
    status_buf: [64]u8 = @splat(0),
    status_len: usize = 0,

    last_pose: ?CameraPose = null,
    last_trace_key: ?TraceKey = null,
};

fn setStatus(s: *State, comptime fmt: []const u8, args: anytype) void {
    const written: []const u8 = bufPrint(&s.status_buf, fmt, args) catch s.status_buf[0..0];
    s.status_len = written.len;
}

fn defaultCameraForScene(scene: SceneId) z.OrbitCamera {
    return switch (scene) {
        .cornell_box => blk: {
            // Frame the Cornell room cleanly in the open viewport right of the control panel.
            var cam: z.OrbitCamera = .init(vec(-0.78, 0.98, 0.0), 4.05);
            cam.yaw = -0.04;
            cam.pitch = 0.02;
            break :blk cam;
        },
        .damaged_helmet => blk: {
            var cam: z.OrbitCamera = .init(vec(-0.76, 0.90, 0.0), 3.72);
            cam.yaw = 0.28;
            cam.pitch = 0.14;
            break :blk cam;
        },
        .barn_lamp => blk: {
            var cam: z.OrbitCamera = .init(vec(-0.76, 1.04, 0.0), 3.92);
            cam.yaw = 0.34;
            cam.pitch = 0.08;
            break :blk cam;
        },
        .stanford_bunny => blk: {
            // Bunny faces -X; negative yaw frames its 3/4 front profile, and shifting
            // target along -right = (-cos(yaw), 0, sin(yaw)) clears the left panel cleanly.
            var cam: z.OrbitCamera = .init(vec(-0.88, 0.86, -0.46), 3.85);
            cam.yaw = -0.48;
            cam.pitch = 0.20;
            break :blk cam;
        },
        .amber_dragon => blk: {
            var cam: z.OrbitCamera = .init(vec(-0.74, 0.94, 0.06), 3.68);
            cam.yaw = 0.10;
            cam.pitch = 0.16;
            break :blk cam;
        },
        .crack_stress_grid => blk: {
            var cam: z.OrbitCamera = .init(vec(0.0, 0.0, 0.0), 6.2);
            cam.yaw = 0.42;
            cam.pitch = 0.58;
            break :blk cam;
        },
        .diagonal_slats => blk: {
            var cam: z.OrbitCamera = .init(vec(0.0, 0.0, 0.0), 6.4);
            cam.yaw = -0.68;
            cam.pitch = 0.32;
            break :blk cam;
        },
        .instanced_garden => blk: {
            var cam: z.OrbitCamera = .init(vec(-1.1, 0.05, 0.7), 12.0);
            cam.yaw = 0.58;
            cam.pitch = 0.42;
            break :blk cam;
        },
        .sky_diagnostic => blk: {
            var cam: z.OrbitCamera = .init(vec(0.0, 0.6, 0.0), 4.5);
            cam.yaw = 0.0;
            cam.pitch = 0.22;
            break :blk cam;
        },
        .custom_mesh => blk: {
            var cam: z.OrbitCamera = .init(vec(-0.55, 0.90, 0.0), 3.8);
            cam.yaw = 0.42;
            cam.pitch = 0.26;
            break :blk cam;
        },
        .toy_box => blk: {
            // The whole room, from a little above: the floor then shows how far back a toy stands.
            var cam: z.OrbitCamera = .init(vec(0.0, 0.96, 0.0), 3.75);
            cam.yaw = 0.0;
            cam.pitch = 0.10;
            break :blk cam;
        },
        .torchlit_house => torchlit_house.first_view,
    };
}

/// THE CAMERA THE PICTURE IS SEEN FROM. In the house its target stands inside a room, and its eye before the first wall
/// on its way back. Everywhere else it is where the hand has put it.
fn seenCamera(s: *const State) z.OrbitCamera {
    var cam: z.OrbitCamera = s.cam;
    if (s.house) |*house| {
        cam.target = torchlit_house.insideRoom(cam.target);
        cam.distance = house.freeDistance(cam.target, cam.eye());
    }
    return cam;
}

/// Whether a window is as small as a phone's, upright or lying: the bar and the drawer then stand in for the panel.
fn isCompactWindow(window: Rectangle) bool {
    const is_upright: bool = window.height > window.width;
    return z.ui_real.Ui.isNarrow(window.width) or is_upright or window.height < 480.0;
}

/// Whether the bar at the top stands in for the panel: in a small window, and on every screen for the scenes that need
/// all of it.
fn hasBar(s: *const State) bool {
    return s.scene.isTouched() or isCompactWindow(s.window);
}

/// What the realtime camera looks through. All of the window where there is no bar: the panel can be moved out of the
/// way.
fn cameraView(s: *const State) Rectangle {
    return if (hasBar(s)) panels.freeView(s.window, s.is_drawer_open) else s.window;
}

/// Center and frame the scene cleanly on narrow / portrait mobile viewports (where the
/// control panel collapses to a compact top bar), while keeping desktop framing untouched.
fn cameraForViewport(s: *const State) z.OrbitCamera {
    const scene: SceneId = s.scene;
    var cam: z.OrbitCamera = defaultCameraForScene(scene);
    if (!s.mobile_rt_mode and !hasBar(s)) {
        return cam;
    }
    const upright: bool = s.window.height > s.window.width;
    switch (scene) {
        .cornell_box => {
            cam.target = vec(0.0, 0.98, 0.0);
            cam.yaw = 0.0;
            cam.pitch = 0.02;
            cam.distance = panels.roomDistance(s.window, orbit_opts.fovy_deg);
        },
        .toy_box => {
            cam.distance = panels.roomDistance(s.window, orbit_opts.fovy_deg);
        },
        .torchlit_house => {},
        .damaged_helmet => {
            cam.target = vec(0.0, 0.92, 0.0);
            cam.distance = if (upright) 4.25 else 3.15;
        },
        .barn_lamp => {
            cam.target = vec(0.0, 1.05, 0.0);
            cam.distance = if (upright) 4.45 else 3.35;
        },
        .stanford_bunny => {
            cam.target = vec(0.0, 0.86, 0.0);
            cam.distance = if (upright) 4.65 else 3.35;
        },
        .amber_dragon => {
            cam.target = vec(0.0, 0.96, 0.08);
            cam.distance = if (upright) 4.35 else 3.05;
        },
        .custom_mesh => {
            cam.target = vec(0.0, 0.90, 0.0);
            cam.distance = if (upright) 4.25 else 3.55;
        },
        .instanced_garden => {
            cam.target = vec(0.0, 0.05, 0.5);
            cam.distance = if (upright) 13.5 else 11.5;
        },
        else => {
            if (upright) {
                cam.distance *= 1.25;
            }
        },
    }
    return cam;
}

/// How many pixels the chosen quality gives a picture.
fn pixelsOfQuality(s: *const State) u32 {
    if (s.mobile_rt_mode) {
        return switch (s.envelope) {
            .realtime => mobile_rt_pixel_steps[0],
            .offline_video => mobile_video_pixels,
            .hero_still => mobile_still_pixels,
        };
    }
    const is_full_size: bool = s.envelope == .realtime and s.is_full_size;
    return if (is_full_size) rk.max_pixels else s.envelope.pixels();
}

/// THE PICTURE TO TRACE where the camera is now. The video's and the still fill the window, whatever lies over it. The
/// realtime picture is seen through what the panels leave free, and of the two rooms, which have nothing around them,
/// it covers only the part of the window where the room is: every ray then meets something. Not with depth of field,
/// which blurs the room past its own edges.
fn nextPicture(f: *const z.Frame, s: *const State) Picture {
    var most_pixels: u32 = if (s.use_gpu) s.budget.pixels else @min(s.budget.pixels, cpu_preview_pixels);
    if (s.envelope != .realtime) {
        return Picture.init(.whole(s.window.width, s.window.height), most_pixels);
    }
    if (s.mobile_rt_mode) {
        most_pixels = @min(most_pixels, s.mobile_pixels.pixels());
    }
    const view: Rectangle = cameraView(s);
    const is_room: bool = s.scene == .cornell_box or s.scene == .toy_box;
    const area: Rectangle = if (is_room and !s.enable_dof)
        rt.view.areaOfBox(toys.room_low, toys.room_high, s.cam.camera(orbit_opts), view, s.window)
    else
        s.window;
    // Finer than the screen would be lost on it.
    const screen_pixels_per_point: f32 = _f32(f.gl.render_w) / @max(s.window.width, 1.0);
    const screen_pixels: f32 = area.width * area.height * screen_pixels_per_point * screen_pixels_per_point;
    const is_finer_than_screen: bool = _f32(most_pixels) > screen_pixels and !s.is_full_size;
    const pixels: u32 = if (is_finer_than_screen) @max(zm.floori(u32, screen_pixels), 1) else most_pixels;
    return Picture.init(.{ .window = s.window, .view = view, .area = area }, pixels);
}

fn defaultHeatmapScaleForScene(scene: SceneId) f32 {
    return switch (scene) {
        .cornell_box => 28.0,
        .damaged_helmet => 44.0,
        .barn_lamp => 44.0,
        .stanford_bunny => 56.0,
        .amber_dragon => 64.0,
        .crack_stress_grid => 56.0,
        .diagonal_slats => 40.0,
        .instanced_garden => 48.0,
        .sky_diagnostic => 32.0,
        .custom_mesh => 56.0,
        .toy_box => 48.0,
        .torchlit_house => 64.0,
    };
}

/// Upload a slice at `offset` to BOTH `.gpu` and `.cpu` storage so toggling backends
/// or running CPU parity probes immediately sees the exact same scene buffers.
fn uploadBothBackendsAt(
    pipe: *Pipe,
    comptime field: Pipe.Field,
    offset: usize,
    data: []const Pipe.ElemOf(field),
) void {
    if (data.len == 0) {
        return;
    }
    const saved: @TypeOf(pipe.backend) = pipe.backend;
    pipe.backend = .gpu;
    pipe.uploadAt(field, offset, data);
    pipe.backend = .cpu;
    pipe.uploadAt(field, offset, data);
    pipe.backend = saved;
}

/// Upload a slice starting at index 0 to BOTH `.gpu` and `.cpu` storage.
fn uploadBothBackends(
    pipe: *Pipe,
    comptime field: Pipe.Field,
    data: []const Pipe.ElemOf(field),
) void {
    uploadBothBackendsAt(pipe, field, 0, data);
}

/// Upload a packed tree's nodes and, right behind them, the order its refit goes in, to BOTH backends.
fn uploadNodes(
    s: *State,
    node_words: []const u32,
    refit_order: []const u32,
) void {
    uploadBothBackends(&s.pipe, .nodes, node_words);
    if (refit_order.len > 0) {
        uploadBothBackendsAt(&s.pipe, .nodes, node_words.len, refit_order);
        s.refit_table_offset = _u32(node_words.len);
    }
}

fn sceneLabel(scene: SceneId) [:0]const u8 {
    return switch (scene) {
        .cornell_box => "Cornell",
        .damaged_helmet => "Helmet 15k",
        .barn_lamp => "Lamp 10k",
        .stanford_bunny => "Bunny 69k",
        .amber_dragon => "Dragon 135k",
        .crack_stress_grid => "Grid 2k",
        .diagonal_slats => "Slats 1.6k",
        .instanced_garden => "Garden 48k",
        .sky_diagnostic => "Sky / Floor",
        .custom_mesh => "Custom Mesh",
        .toy_box => "Toys 92k",
        .torchlit_house => "House, 216 torches",
    };
}

/// Gives the pipe the buffers `budget` asks for. The processor's twin draws the same scenes at the same sizes, in
/// arrays of a fixed length: what they hold is the most this example asks for.
fn resizeBuffers(s: *State, budget: rk.RenderBudget) !void {
    if (!budget.fits(.twin)) {
        return error.SceneTooLarge;
    }
    try rt.resizePipe(&s.pipe, budget);
    s.budget = budget;
}

/// Gives the buffers the size of a scene of one mesh, before it is uploaded: room for either of its trees, since a key
/// switches between them, each with the order its refit goes in, and for `atlas_rows` rows of textures.
fn resizeForMesh(
    s: *State,
    bvh2_tree: *const bvh.Bvh2,
    bvh2_order: []const u32,
    qbvh8_tree: *const bvh.Qbvh8,
    qbvh8_order: []const u32,
    atlas_rows: u32,
) !void {
    try resizeBuffers(s, .{
        .pixels = s.budget.pixels,
        .node_words = _u32(@max(
            bvh2_tree.nodes.len * bvh.bvh2_node_words + bvh2_order.len,
            qbvh8_tree.nodes.len * bvh.qbvh8_node_words + qbvh8_order.len,
        )),
        .triangles = _u32(@max(bvh2_tree.prims.len, qbvh8_tree.prims.len)),
        .atlas_rows = atlas_rows,
    });
}

/// Paints the display buffer over with the panel's dark blue, until the first rays arrive.
fn clearDisplayBuffer(s: *State) void {
    if (s.gpa.alloc(u32, s.budget.pixels)) |blank| {
        defer s.gpa.free(blank);
        @memset(blank, 0xFF22_1C18);
        uploadBothBackends(&s.pipe, .display, blank);
    } else |_| {}
}

/// Gives the GPU, and the processor's twin, what has changed in the house since the last picture. `refresh` came first.
fn sendHouse(s: *State, house: *House) !void {
    var arena: ArenaAllocator = .init(s.gpa);
    defer arena.deinit();
    try rt.sendWorld(&s.pipe, &house.world, s.budget.pixels, arena.allocator(), .both);
    s.budget = house.world.budget(s.budget.pixels);
}

/// Pack and upload whichever BVH format (`BVH2` or `QBVH8`) is currently active
/// to BOTH `.gpu` and `.cpu` buffers so runtime A/B switching is instantaneous.
fn uploadActiveTree(s: *State, reset_parity: bool) !void {
    if (reset_parity) {
        if (s.parity_probe) |*probe| {
            probe.request.discard();
            s.parity_probe = null;
        }
        s.parity_checked = false;
        s.parity_ok = false;
        s.parity_max_diff = 0;
    }
    s.uploaded_node_count = 0;
    s.refit_table_offset = 0;

    if (s.scene == .sky_diagnostic) {
        return;
    }
    if (s.house) |*house| {
        house.world.markAllUnsent();
        return sendHouse(s, house);
    }

    if (s.two_level) |*two_level| {
        const layout: bvh.TwoLevelGpuLayout = two_level.layout(s.node_format);
        const node_words: []u32 = try s.gpa.alloc(u32, layout.total_nodes * two_level_scene.nodeWords(s.node_format));
        defer s.gpa.free(node_words);
        const prim_words: []u32 = try s.gpa.alloc(u32, layout.total_prims * bvh.tri_vertex_words);
        defer s.gpa.free(prim_words);
        const meta_words: []u32 = try s.gpa.alloc(u32, layout.total_prims * bvh.tri_meta_words);
        defer s.gpa.free(meta_words);
        two_level.pack(s.node_format, node_words, prim_words, meta_words);
        const refit_order: []const u32 = switch (s.node_format) {
            .bvh2 => s.bvh2_refit_schedule.order,
            .qbvh8 => s.qbvh8_refit_schedule.order,
        };
        uploadNodes(s, node_words, refit_order);
        uploadBothBackends(&s.pipe, .prims, prim_words);
        uploadBothBackends(&s.pipe, .prim_meta, meta_words);
        uploadBothBackends(&s.pipe, .instances, two_level.packed_instances);
        s.uploaded_node_count = _u32(layout.total_nodes);
        return;
    }

    switch (s.node_format) {
        .bvh2 => {
            const tree: *const bvh.Bvh2 = if (s.bvh2_tree) |*t| t else return;
            const node_words: []u32 = try s.gpa.alloc(u32, tree.nodes.len * bvh.bvh2_node_words);
            defer s.gpa.free(node_words);
            const prim_words: []u32 = try s.gpa.alloc(u32, tree.prims.len * bvh.tri_vertex_words);
            defer s.gpa.free(prim_words);
            const meta_words: []u32 = try s.gpa.alloc(u32, tree.prims.len * bvh.tri_meta_words);
            defer s.gpa.free(meta_words);
            tree.packGpuBuffers(node_words, prim_words, meta_words);
            uploadNodes(s, node_words, s.bvh2_refit_schedule.order);
            uploadBothBackends(&s.pipe, .prims, prim_words);
            uploadBothBackends(&s.pipe, .prim_meta, meta_words);
            s.uploaded_node_count = _u32(tree.nodes.len);
        },
        .qbvh8 => {
            const tree: *const bvh.Qbvh8 = if (s.qbvh8_tree) |*t| t else return;
            const node_words: []u32 = try s.gpa.alloc(u32, tree.nodes.len * bvh.qbvh8_node_words);
            defer s.gpa.free(node_words);
            const prim_words: []u32 = try s.gpa.alloc(u32, tree.prims.len * bvh.tri_vertex_words);
            defer s.gpa.free(prim_words);
            const meta_words: []u32 = try s.gpa.alloc(u32, tree.prims.len * bvh.tri_meta_words);
            defer s.gpa.free(meta_words);
            tree.packGpuBuffers(node_words, prim_words, meta_words);
            uploadNodes(s, node_words, s.qbvh8_refit_schedule.order);
            uploadBothBackends(&s.pipe, .prims, prim_words);
            uploadBothBackends(&s.pipe, .prim_meta, meta_words);
            s.uploaded_node_count = _u32(tree.nodes.len);
        },
    }
}

fn freeSceneTrees(s: *State) void {
    s.bvh2_refit_schedule.deinit(s.gpa);
    s.qbvh8_refit_schedule.deinit(s.gpa);
    s.refit_table_offset = 0;
    if (s.bvh2_tree) |*old_tree| {
        old_tree.deinit(s.gpa);
        s.bvh2_tree = null;
    }
    if (s.qbvh8_tree) |*old_tree| {
        old_tree.deinit(s.gpa);
        s.qbvh8_tree = null;
    }
    if (s.grid_mesh) |*old_grid| {
        old_grid.deinit(s.gpa);
        s.grid_mesh = null;
    }
    if (s.grid_prim_upload) |old_prims| {
        s.gpa.free(old_prims);
        s.grid_prim_upload = null;
    }
    if (s.refit_scratch) |old_buf| {
        s.gpa.free(old_buf);
        s.refit_scratch = null;
    }
    if (s.two_level) |*old_scene| {
        old_scene.deinit(s.gpa);
        s.two_level = null;
    }
}

fn freeToyBox(s: *State) void {
    if (s.toy_box) |*old_box| {
        old_box.deinit();
        s.toy_box = null;
    }
}

fn freeHouse(s: *State) void {
    if (s.house) |*old_house| {
        old_house.deinit();
        s.house = null;
    }
    s.touch = null;
    s.walk = null;
}

fn appendStudioFloor(
    out_tris: *ArrayList(bvh.Triangle),
    y_floor: f32,
    half_ext: f32,
    mat_id: u32,
) void {
    const p0: Vec = vec(-half_ext, y_floor, -half_ext);
    const p1: Vec = vec(-half_ext, y_floor, half_ext);
    const p2: Vec = vec(half_ext, y_floor, half_ext);
    const p3: Vec = vec(half_ext, y_floor, -half_ext);
    const up: Vec = vec(0.0, 1.0, 0.0);
    const base_id: u32 = _u32(out_tris.items.len);
    out_tris.appendAssumeCapacity(.{
        .v0 = p0,
        .v1 = p1,
        .v2 = p2,
        .n0 = up,
        .n1 = up,
        .n2 = up,
        .prim_id = base_id,
        .material_id = mat_id,
    });
    out_tris.appendAssumeCapacity(.{
        .v0 = p0,
        .v1 = p2,
        .v2 = p3,
        .n0 = up,
        .n1 = up,
        .n2 = up,
        .prim_id = base_id + 1,
        .material_id = mat_id,
    });
}

fn appendStudioBackWall(
    out_tris: *ArrayList(bvh.Triangle),
    z_wall: f32,
    y_floor: f32,
    half_w: f32,
    height: f32,
    mat_id: u32,
) void {
    const p0: Vec = vec(-half_w, y_floor, z_wall);
    const p1: Vec = vec(half_w, y_floor, z_wall);
    const p2: Vec = vec(half_w, y_floor + height, z_wall);
    const p3: Vec = vec(-half_w, y_floor + height, z_wall);
    const fwd: Vec = vec(0.0, 0.0, 1.0);
    const base_id: u32 = _u32(out_tris.items.len);
    out_tris.appendAssumeCapacity(.{
        .v0 = p0,
        .v1 = p1,
        .v2 = p2,
        .n0 = fwd,
        .n1 = fwd,
        .n2 = fwd,
        .prim_id = base_id,
        .material_id = mat_id,
    });
    out_tris.appendAssumeCapacity(.{
        .v0 = p0,
        .v1 = p2,
        .v2 = p3,
        .n0 = fwd,
        .n1 = fwd,
        .n2 = fwd,
        .prim_id = base_id + 1,
        .material_id = mat_id,
    });
}

/// Studio floor (`0`) and backing wall (`1`) materials shared by showcase scenes.
fn studioBackdropMaterials() [imported_mat_offset]rk.Material {
    return .{
        .{
            .albedo = vec(0.14, 0.15, 0.17),
            .kind = rk.material_principled,
            .roughness = 0.26,
            .metallic = 0.05,
        }, // 0: brushed dark-slate studio floor
        .{
            .albedo = vec(0.18, 0.17, 0.16),
            .kind = rk.material_principled,
            .roughness = 0.68,
            .metallic = 0.0,
        }, // 1: matte charcoal architectural wall
    };
}

/// Upload studio backdrop materials (`0..imported_mat_offset`), imported scene PBR
/// materials (`imported_mat_offset..`), and used 2D texture atlas rows to BOTH backends.
fn uploadImportedMaterialsAndAtlas(
    s: *State,
    loaded: *const rt.LoadedScene,
    override_preset: ?CustomMaterialPreset,
) Allocator.Error!void {
    const total_mats: usize = @min(imported_mat_offset + loaded.materials.len, rk.max_materials);
    const mat_vecs: []Vec = try s.gpa.alloc(Vec, total_mats * rk.material_vec4s);
    defer s.gpa.free(mat_vecs);
    @memset(mat_vecs, vec(0.0, 0.0, 0.0));

    const backdrop: [imported_mat_offset]rk.Material = studioBackdropMaterials();
    for (backdrop, 0..) |bm, idx| {
        const packed_m: [rk.material_vec4s]Vec = bm.pack();
        @memcpy(mat_vecs[idx * rk.material_vec4s .. (idx + 1) * rk.material_vec4s], &packed_m);
    }

    for (loaded.materials, 0..) |src_mat, idx| {
        const slot: usize = imported_mat_offset + idx;
        if (slot >= total_mats) {
            break;
        }
        const effective: rk.Material = if (override_preset) |preset| preset.material() else src_mat;
        const packed_m: [rk.material_vec4s]Vec = effective.pack();
        @memcpy(mat_vecs[slot * rk.material_vec4s .. (slot + 1) * rk.material_vec4s], &packed_m);
    }
    uploadBothBackends(&s.pipe, .materials, mat_vecs);
    const layout: rk.GpuArenaLayout = .compute(s.budget);
    uploadBothBackendsAt(&s.pipe, .prim_meta, layout.tex_atlas_base, loaded.atlas_pixels);
}

/// Uploads a scene's materials to both backends, each at its place in `materials`.
fn uploadMaterials(s: *State, materials: []const rk.Material) Allocator.Error!void {
    const material_vectors: []Vec = try s.gpa.alloc(Vec, materials.len * rk.material_vec4s);
    defer s.gpa.free(material_vectors);
    for (materials, 0..) |material, number| {
        const packed_material: [rk.material_vec4s]Vec = material.pack();
        @memcpy(material_vectors[number * rk.material_vec4s ..][0..rk.material_vec4s], &packed_material);
    }
    uploadBothBackends(&s.pipe, .materials, material_vectors);
}

/// Builds a scene of two levels from its meshes and where they stand, and gives the buffers its size, `atlas_rows` rows
/// of textures included.
fn buildTwoLevel(
    s: *State,
    meshes: []const []const bvh.Triangle,
    instances: []const bvh.Instance,
    atlas_rows: u32,
) !void {
    var scene: TwoLevelScene = try .init(s.gpa, meshes, instances, .{ .quality = s.build_quality });
    errdefer scene.deinit(s.gpa);
    var bvh2_schedule: bvh.RefitSchedule = try bvh.buildRefitSchedule(s.gpa, scene.tlas2.nodes);
    errdefer bvh2_schedule.deinit(s.gpa);
    var qbvh8_schedule: bvh.RefitSchedule = try bvh.buildQbvh8RefitSchedule(s.gpa, scene.tlas8.nodes);
    errdefer qbvh8_schedule.deinit(s.gpa);

    const bvh2_layout: bvh.TwoLevelGpuLayout = scene.layout(.bvh2);
    const qbvh8_layout: bvh.TwoLevelGpuLayout = scene.layout(.qbvh8);
    try resizeBuffers(s, .{
        .pixels = s.budget.pixels,
        .node_words = _u32(@max(
            bvh2_layout.total_nodes * bvh.bvh2_node_words + bvh2_schedule.order.len,
            qbvh8_layout.total_nodes * bvh.qbvh8_node_words + qbvh8_schedule.order.len,
        )),
        .triangles = _u32(@max(bvh2_layout.total_prims, qbvh8_layout.total_prims)),
        .instances = _u32(instances.len),
        .atlas_rows = atlas_rows,
    });

    s.bvh2_stats = scene.stats(.bvh2);
    s.qbvh8_stats = scene.stats(.qbvh8);
    s.two_level = scene;
    s.bvh2_refit_schedule = bvh2_schedule;
    s.qbvh8_refit_schedule = qbvh8_schedule;
}

/// A garden of rings and crystals on a plinth: three meshes, placed 146 times.
fn buildGarden(s: *State) !void {
    const torus: []bvh.Triangle = try bvh.buildTorusMesh(s.gpa, 0.72, 0.24, 24, 12, 1);
    defer s.gpa.free(torus);
    const crystal: []bvh.Triangle = try bvh.buildCrystalSpireMesh(s.gpa, 2);
    defer s.gpa.free(crystal);
    const platform: []bvh.Triangle = try bvh.buildGroundPlatformMesh(s.gpa, 6.8, 0);
    defer s.gpa.free(platform);
    const instances: []bvh.Instance = try bvh.buildInstancedGardenInstances(s.gpa, s.anim_phase);
    defer s.gpa.free(instances);
    try buildTwoLevel(s, &.{ torus, crystal, platform }, instances, 0);
    try uploadMaterials(s, &garden_materials);
}

/// The Cornell box with the helmet, a bunny of glass and five solids, each where the physics engine has it.
fn buildToys(s: *State) !void {
    var helmet: rt.LoadedScene = try rt.loadSceneFromBytes(
        s.gpa,
        damaged_helmet_glb,
        "damaged_helmet.glb",
        rk.max_tris,
        toys.first_helmet_material,
    );
    defer helmet.deinit(s.gpa);
    _ = helmet.normalizeToStage(toys.helmet_size, 0.0);
    var bunny: rt.LoadedScene = try rt.loadSceneFromBytes(s.gpa, bunny_obj, "bunny.obj", rk.max_tris, 0);
    defer bunny.deinit(s.gpa);
    _ = bunny.normalizeToStage(toys.bunny_size, 0.0);
    for (bunny.tris) |*triangle| {
        triangle.material_id = @backingInt(toys.Paint.aqua_glass);
    }

    var arena: ArenaAllocator = .init(s.gpa);
    defer arena.deinit();
    const meshes: [toys.mesh_count][]const bvh.Triangle =
        try toys.buildMeshes(arena.allocator(), helmet.tris, bunny.tris);
    if (s.toy_box == null) {
        s.toy_box = try toys.ToyBox.init(s.gpa, &meshes);
    }
    const instances: [toys.mesh_count]bvh.Instance = s.toy_box.?.makeInstances();
    try buildTwoLevel(s, &meshes, &instances, helmet.atlas_used_rows);

    try uploadMaterials(s, try concat(arena.allocator(), rk.Material, &.{ &toy_materials, helmet.materials }));
    const layout: rk.GpuArenaLayout = .compute(s.budget);
    uploadBothBackendsAt(&s.pipe, .prim_meta, layout.tex_atlas_base, helmet.atlas_pixels);
}

/// The house builds itself, in a world that has eight-wide trees only and says what the buffers must hold.
fn buildHouse(s: *State) !void {
    freeHouse(s);
    s.node_format = .qbvh8;
    s.house = try House.init(s.gpa, .{ .quality = s.build_quality });
}

/// Builds the chosen scene and both its trees, `BVH2` and `QBVH8`, at the active `build_quality` (`LOW`, `MEDIUM` or
/// `HIGH`); gives the buffers its size and uploads its materials and textures. The trees go into `s` last, once nothing
/// can fail any more: until then an error frees them here, and from then on `freeSceneTrees` does.
fn buildScene(s: *State, scene: SceneId) !void {
    if (scene == .sky_diagnostic) {
        return resizeBuffers(s, .{ .pixels = s.budget.pixels });
    }

    if (scene == .instanced_garden) {
        return buildGarden(s);
    }
    if (scene == .toy_box) {
        return buildToys(s);
    }
    if (scene == .torchlit_house) {
        return buildHouse(s);
    }

    const cfg: bvh.BuildConfig = .{ .quality = s.build_quality };
    var materials: []const rk.Material = &.{};
    var bvh2_tree: bvh.Bvh2 = undefined;
    var qbvh8_tree: bvh.Qbvh8 = undefined;

    if (scene == .cornell_box) {
        const tris: []bvh.Triangle = try bvh.buildCornellShowcaseMesh(s.gpa);
        defer s.gpa.free(tris);
        bvh2_tree = try bvh.buildBvh2(s.gpa, tris, cfg);
        errdefer bvh2_tree.deinit(s.gpa);
        qbvh8_tree = try bvh.buildQbvh8(s.gpa, tris, cfg);

        materials = &cornell_materials;
    } else if (scene == .damaged_helmet or
        scene == .barn_lamp or
        scene == .stanford_bunny or
        scene == .amber_dragon or
        scene == .custom_mesh)
    {
        var owned_loaded: ?rt.LoadedScene = null;
        defer if (owned_loaded) |*ld| ld.deinit(s.gpa);

        const loaded: *const rt.LoadedScene = blk: {
            if (scene == .custom_mesh) {
                const cs: *const rt.LoadedScene = if (s.custom_scene) |*c| c else return;
                break :blk cs;
            }
            const src_bytes: []const u8 = switch (scene) {
                .damaged_helmet => damaged_helmet_glb,
                .barn_lamp => barn_lamp_glb,
                .stanford_bunny => bunny_obj,
                .amber_dragon => s.dragon_bytes_cache orelse return,
                else => return,
            };
            const src_name: []const u8 = switch (scene) {
                .damaged_helmet => "damaged_helmet.glb",
                .barn_lamp => "anisotropy_barn_lamp.glb",
                .stanford_bunny => "bunny.obj",
                .amber_dragon => "dragon_attenuation.glb",
                else => "scene.glb",
            };
            var ld: rt.LoadedScene = try rt.loadSceneFromBytes(
                s.gpa,
                src_bytes,
                src_name,
                rk.max_tris - 4,
                imported_mat_offset,
            );
            const target_extent: f32 = switch (scene) {
                .damaged_helmet => 1.85,
                .barn_lamp => 1.95,
                .stanford_bunny => 1.95,
                .amber_dragon => 3.50,
                else => 2.20,
            };
            const floor_y: f32 = if (scene == .barn_lamp) 0.35 else 0.0;
            _ = ld.normalizeToStage(target_extent, floor_y);
            owned_loaded = ld;
            break :blk &owned_loaded.?;
        };

        var staged: ArrayList(bvh.Triangle) = .empty;
        defer staged.deinit(s.gpa);
        try staged.ensureTotalCapacity(s.gpa, loaded.tris.len + 4);
        staged.appendSliceAssumeCapacity(loaded.tris);

        // Add subtle brushed-slate studio floor underneath objects that lack their own backdrop,
        // plus a dark architectural mounting wall behind the wall-sconce Barn Lamp.
        if (scene != .amber_dragon) {
            appendStudioFloor(&staged, 0.0, 6.5, 0);
        }
        if (scene == .barn_lamp) {
            const wall_z: f32 = loaded.bounds.lower[2] - 0.004;
            appendStudioBackWall(&staged, wall_z, 0.0, 6.5, 4.5, 1);
        }

        bvh2_tree = try bvh.buildBvh2(s.gpa, staged.items, cfg);
        errdefer bvh2_tree.deinit(s.gpa);
        qbvh8_tree = try bvh.buildQbvh8(s.gpa, staged.items, cfg);
        errdefer qbvh8_tree.deinit(s.gpa);

        const override_preset: ?CustomMaterialPreset = switch (scene) {
            .stanford_bunny => s.bunny_mat_preset,
            .custom_mesh => if (s.custom_mat_preset == .auto_pbr and loaded.has_gltf_materials)
                null
            else
                s.custom_mat_preset,
            else => null,
        };

        var bvh2_sched_imp: bvh.RefitSchedule = try bvh.buildRefitSchedule(s.gpa, bvh2_tree.nodes);
        errdefer bvh2_sched_imp.deinit(s.gpa);
        var qbvh8_sched_imp: bvh.RefitSchedule = try bvh.buildQbvh8RefitSchedule(s.gpa, qbvh8_tree.nodes);
        errdefer qbvh8_sched_imp.deinit(s.gpa);

        try resizeForMesh(
            s,
            &bvh2_tree,
            bvh2_sched_imp.order,
            &qbvh8_tree,
            qbvh8_sched_imp.order,
            loaded.atlas_used_rows,
        );
        try uploadImportedMaterialsAndAtlas(s, loaded, override_preset);

        s.bvh2_stats = bvh2_tree.stats;
        s.qbvh8_stats = qbvh8_tree.stats;
        s.bvh2_tree = bvh2_tree;
        s.qbvh8_tree = qbvh8_tree;
        s.bvh2_refit_schedule = bvh2_sched_imp;
        s.qbvh8_refit_schedule = qbvh8_sched_imp;
        return;
    } else if (scene == .crack_stress_grid) {
        var grid: bvh.DisplacedGrid = try bvh.buildDisplacedGridMesh(s.gpa, 32, 32, vec(0.0, 0.0, 0.0), 2.8);
        errdefer grid.deinit(s.gpa);
        if (s.anim_phase != 0.0) {
            bvh.deformDisplacedGridMesh(&grid, vec(0.0, 0.0, 0.0), 2.8, s.anim_phase);
        }
        bvh2_tree = try bvh.buildBvh2(s.gpa, grid.tris, cfg);
        errdefer bvh2_tree.deinit(s.gpa);
        qbvh8_tree = try bvh.buildQbvh8(s.gpa, grid.tris, cfg);
        errdefer qbvh8_tree.deinit(s.gpa);

        const scratch_bounds: []bvh.Bounds3 = try s.gpa.alloc(bvh.Bounds3, qbvh8_tree.nodes.len);
        errdefer s.gpa.free(scratch_bounds);
        const max_prims: usize = @max(bvh2_tree.prims.len, qbvh8_tree.prims.len);
        const prim_upload: []u32 = try s.gpa.alloc(u32, max_prims * bvh.tri_vertex_words);
        s.grid_mesh = grid;
        s.grid_prim_upload = prim_upload;
        s.refit_scratch = scratch_bounds;

        materials = &grid_materials;
    } else {
        const slats: []bvh.Triangle = try bvh.buildDiagonalSlatsMesh(s.gpa);
        defer s.gpa.free(slats);
        bvh2_tree = try bvh.buildBvh2(s.gpa, slats, cfg);
        errdefer bvh2_tree.deinit(s.gpa);
        qbvh8_tree = try bvh.buildQbvh8(s.gpa, slats, cfg);

        materials = &slat_materials;
    }
    errdefer bvh2_tree.deinit(s.gpa);
    errdefer qbvh8_tree.deinit(s.gpa);

    var bvh2_sched: bvh.RefitSchedule = try bvh.buildRefitSchedule(s.gpa, bvh2_tree.nodes);
    errdefer bvh2_sched.deinit(s.gpa);
    var qbvh8_sched: bvh.RefitSchedule = try bvh.buildQbvh8RefitSchedule(s.gpa, qbvh8_tree.nodes);
    errdefer qbvh8_sched.deinit(s.gpa);

    try resizeForMesh(s, &bvh2_tree, bvh2_sched.order, &qbvh8_tree, qbvh8_sched.order, 0);
    try uploadMaterials(s, materials);
    s.bvh2_stats = bvh2_tree.stats;
    s.qbvh8_stats = qbvh8_tree.stats;
    s.bvh2_tree = bvh2_tree;
    s.qbvh8_tree = qbvh8_tree;
    s.bvh2_refit_schedule = bvh2_sched;
    s.qbvh8_refit_schedule = qbvh8_sched;
}

/// How many times a path bounces, until the panel says otherwise. Things of glass ask for no more: looking through them
/// does not count (`glassPasses`). Walls and floors do. The ceiling of the toys' room has its light from them alone:
/// with 3 bounces it lacks a fifth of it, with 5 a fourteenth.
fn usualBounces(s: *const State) u32 {
    const is_phone_picture: bool = s.mobile_rt_mode and s.envelope == .realtime;
    if (!is_phone_picture) {
        return s.envelope.defaultBounces();
    }
    return switch (s.scene) {
        .toy_box, .torchlit_house, .barn_lamp, .stanford_bunny, .amber_dragon => mobile_room_bounces,
        else => mobile_default_bounces,
    };
}

/// How many passes follow a path's bounces for the glass on its way (`rk.Params.glass_passes`).
fn glassPasses(s: *const State) u32 {
    if (!s.scene.mayHaveGlass()) {
        return 0;
    }
    const is_phone_picture: bool = s.mobile_rt_mode and s.envelope == .realtime;
    return if (is_phone_picture) mobile_glass_passes else most_glass_passes;
}

/// Shows `scene`: builds it (`buildScene`) and uploads the active one of its two trees.
fn loadScene(s: *State, scene: SceneId, reset_camera: bool) !void {
    freeSceneTrees(s);
    if (scene != .toy_box) {
        freeToyBox(s);
    }
    freeHouse(s);
    if (s.parity_probe) |*probe| {
        probe.request.discard();
        s.parity_probe = null;
    }

    s.scene = scene;
    if (reset_camera) {
        s.cam = cameraForViewport(s);
        s.heatmap_scale = defaultHeatmapScaleForScene(scene);
        s.anim_phase = 0.0;
        if (s.envelope == .realtime) {
            s.max_bounces = usualBounces(s);
        }
    }
    s.uploaded_node_count = 0;
    s.bvh2_stats = .{};
    s.qbvh8_stats = .{};
    s.parity_checked = false;
    s.parity_ok = false;
    s.parity_max_diff = 0;
    s.last_pose = null;
    s.last_trace_key = null;

    try buildScene(s, scene);
    try uploadActiveTree(s, true);
}

/// Update only the material slots of `stanford_bunny` or `custom_mesh` when cycling presets.
fn uploadActivePresetMaterialsOnly(s: *State) void {
    if (s.scene == .stanford_bunny) {
        var mat_table: [(imported_mat_offset + 1) * rk.material_vec4s]Vec = @splat(vec(0.0, 0.0, 0.0));
        const backdrop: [imported_mat_offset]rk.Material = studioBackdropMaterials();
        for (backdrop, 0..) |bm, idx| {
            const p: [rk.material_vec4s]Vec = bm.pack();
            @memcpy(mat_table[idx * rk.material_vec4s .. (idx + 1) * rk.material_vec4s], &p);
        }
        const bunny_p: [rk.material_vec4s]Vec = s.bunny_mat_preset.material().pack();
        @memcpy(
            mat_table[imported_mat_offset * rk.material_vec4s .. (imported_mat_offset + 1) * rk.material_vec4s],
            &bunny_p,
        );
        uploadBothBackends(&s.pipe, .materials, &mat_table);
        return;
    }
    if (s.scene == .custom_mesh) {
        if (s.custom_scene) |*cs| {
            const ov: ?CustomMaterialPreset = if (s.custom_mat_preset == .auto_pbr and cs.has_gltf_materials)
                null
            else
                s.custom_mat_preset;
            uploadImportedMaterialsAndAtlas(s, cs, ov) catch |err| {
                log.err("zimr_raytracer_v2: failed to upload custom material preset: {s}", .{@errorName(err)});
            };
        }
    }
}

/// Extract raw triangles from an arbitrary `.obj`, `.glb` (glTF binary), or `.stl`
/// buffer via `raytracer.loadExternalTriangles` (`z.loadTrianglesFromBytes`).
pub fn extractExternalMeshTriangles(
    gpa: Allocator,
    bytes: []const u8,
    filename: []const u8,
    max_tris: usize,
) ![]bvh.Triangle {
    return rt.loadExternalTriangles(gpa, bytes, filename, max_tris);
}

/// Load `DragonAttenuation.glb` (135k tris) on demand: reads directly from `assets/models/`
/// on native executables, or fetches lazily via `z.http_fetch` in the served web
/// gallery so standalone offline HTML stays compact.
fn requestDragonScene(_: *z.Frame, s: *State) void {
    if (s.dragon_bytes_cache != null) {
        loadScene(s, .amber_dragon, true) catch |err| {
            setStatus(s, "Dragon err: {s}", .{@errorName(err)});
        };
        return;
    }
    if (comptime !z.host.is_browser) {
        const candidates = [_][]const u8{
            "assets/models/dragon_attenuation/dragon_attenuation.glb",
            "../assets/models/dragon_attenuation/dragon_attenuation.glb",
            "../../assets/models/dragon_attenuation/dragon_attenuation.glb",
        };
        const io: Io = z.native_os.servicesIo();
        for (candidates) |path| {
            if (z.native_os.readWhole(s.gpa, io, path, 32 * 1024 * 1024) catch null) |file_bytes| {
                s.dragon_bytes_cache = file_bytes;
                loadScene(s, .amber_dragon, true) catch |err| {
                    setStatus(s, "Dragon err: {s}", .{@errorName(err)});
                };
                return;
            }
        }
        setStatus(s, "Put DragonAttenuation.glb via Load 3D", .{});
        return;
    }
    if (s.dragon_fetch_handle != 0) {
        return;
    }
    s.dragon_fetch_fallback = false;
    s.dragon_fetch_handle = z.http_fetch.start("../assets/dragon_attenuation.glb");
    if (s.dragon_fetch_handle == 0) {
        setStatus(s, "Offline: drop Dragon via Load 3D", .{});
    } else {
        setStatus(s, "Fetching Dragon (6.2MB)...", .{});
    }
}

/// Poll an in-flight lazy browser fetch for `dragon_attenuation.glb`.
fn pollDragonFetch(_: *z.Frame, s: *State) void {
    if (s.dragon_fetch_handle == 0) {
        return;
    }
    switch (z.http_fetch.poll(s.dragon_fetch_handle)) {
        .pending => {},
        .ready => {
            const handle: z.http_fetch.Handle = s.dragon_fetch_handle;
            s.dragon_fetch_handle = 0;
            const fetched: ?[]u8 = z.http_fetch.takeAlloc(s.gpa, handle) catch null;
            if (fetched) |bytes| {
                s.dragon_bytes_cache = bytes;
                loadScene(s, .amber_dragon, true) catch |err| {
                    setStatus(s, "Dragon err: {s}", .{@errorName(err)});
                    return;
                };
                setStatus(s, "Dragon 135k tris", .{});
            } else {
                setStatus(s, "OOM caching Dragon", .{});
            }
        },
        .not_found, .err => {
            z.http_fetch.release(s.dragon_fetch_handle);
            s.dragon_fetch_handle = 0;
            if (!s.dragon_fetch_fallback) {
                s.dragon_fetch_fallback = true;
                s.dragon_fetch_handle = z.http_fetch.start("assets/dragon_attenuation.glb");
                if (s.dragon_fetch_handle != 0) {
                    return;
                }
            }
            setStatus(s, "Offline: drop Dragon via Load 3D", .{});
        },
    }
}

/// Drain any `.obj`, `.glb`, or `.stl` files picked or dropped via `z.userfile`.
fn pollUploadedMeshes(s: *State) void {
    while (z.userfile.pendingCount() > 0) {
        const size: usize = z.userfile.nextSize();
        if (size == 0 or size > 64 * 1024 * 1024) {
            z.userfile.discardNext();
            setStatus(s, "Skipped file (empty or >64MB)", .{});
            continue;
        }
        var name_buf: [128]u8 = @splat(0);
        const name_len: usize = z.userfile.nextName(&name_buf);
        const filename: []const u8 = name_buf[0..name_len];
        const bytes: []u8 = s.gpa.alloc(u8, size) catch {
            z.userfile.discardNext();
            setStatus(s, "OOM reading mesh", .{});
            return;
        };
        defer s.gpa.free(bytes);
        if (z.userfile.readNext(bytes) == 0) {
            z.userfile.discardNext();
            continue;
        }

        var loaded: rt.LoadedScene = rt.loadSceneFromBytes(
            s.gpa,
            bytes,
            filename,
            rk.max_tris - 4,
            imported_mat_offset,
        ) catch |err| {
            setStatus(s, "Load err: {s}", .{@errorName(err)});
            continue;
        };
        _ = loaded.normalizeToStage(2.4, 0.0);
        const tri_count: usize = loaded.tris.len;
        const mat_count: usize = loaded.materials.len;

        if (s.custom_scene) |*old| {
            old.deinit(s.gpa);
        }
        s.custom_scene = loaded;
        s.custom_mat_preset = if (loaded.has_gltf_materials) .auto_pbr else .jade_glass;
        const copy_len: usize = @min(filename.len, s.custom_mesh_name.len);
        @memcpy(s.custom_mesh_name[0..copy_len], filename[0..copy_len]);
        s.custom_mesh_name_len = copy_len;

        loadScene(s, .custom_mesh, true) catch |err| {
            setStatus(s, "BVH err: {s}", .{@errorName(err)});
            continue;
        };
        setStatus(s, "{d}t {d}m", .{ tri_count, mat_count });
    }
}

/// Request a non-blocking readback of the picture shown for pure-Zig PNG export.
fn requestPngExport(s: *State) void {
    s.png_exporter.request(s.gpa, &s.pipe, s.shown.width, s.shown.height, s.sample_count) catch |err| {
        setStatus(s, "PNG read err: {s}", .{@errorName(err)});
        return;
    };
    setStatus(s, "Encoding PNG...", .{});
}

fn sceneFileTag(scene: SceneId) []const u8 {
    return switch (scene) {
        .cornell_box => "cornell",
        .damaged_helmet => "helmet",
        .barn_lamp => "lamp",
        .stanford_bunny => "bunny",
        .amber_dragon => "dragon",
        .crack_stress_grid => "grid",
        .diagonal_slats => "slats",
        .instanced_garden => "garden",
        .sky_diagnostic => "sky",
        .custom_mesh => "mesh",
        .toy_box => "toys",
        .torchlit_house => "house",
    };
}

/// Complete any pending async PNG readback and stage the encoded PNG in `z.userfile`.
fn pollPngExport(s: *State) void {
    if (s.png_exporter.poll(s.gpa, sceneFileTag(s.scene))) |byte_len| {
        setStatus(s, "{d}KB", .{byte_len / 1024});
    }
}

/// Build the compute `Params` for all of `picture`, for the current camera pose, scene, and controls, over buffers laid
/// out as `layout` says. `rt.setTile` cuts a tile out of it.
pub fn buildParams(
    cam: z.OrbitCamera,
    picture: Picture,
    frame_index: u32,
    sample_count: u32,
    samples_per_frame: u32,
    max_bounces: u32,
    clear_accum: bool,
    integrator_mode: u32,
    exposure: f32,
    scene: SceneId,
    node_format: bvh.NodeFormat,
    node_count: u32,
    robust_mode: bvh.RobustMode,
    debug_view: u32,
    enable_shadows: bool,
    backface_cull: bool,
    use_smooth_normals: bool,
    enable_denoise: bool,
    enable_dof: bool,
    heatmap_scale: f32,
    layout: rk.GpuArenaLayout,
) rk.Params {
    const light_kind: u32 = switch (scene) {
        .cornell_box, .toy_box => rk.light_indoor_point,
        .damaged_helmet, .barn_lamp, .stanford_bunny, .amber_dragon, .custom_mesh => rk.light_studio,
        .crack_stress_grid, .diagonal_slats, .instanced_garden, .sky_diagnostic => rk.light_directional_sky,
        .torchlit_house => rk.light_lamps_only,
    };
    var params: rk.Params = .{
        .exposure = exposure,
        .heatmap_scale = heatmap_scale,
        .sun_dir_x = 0.72,
        .sun_dir_y = 0.48,
        .tile_width = picture.width,
        .tile_height = picture.height,
        .frame_index = frame_index,
        .sample_count = sample_count,
        .max_bounces = max_bounces,
        .samples_per_frame = samples_per_frame,
        .robust_mode = @backingInt(robust_mode),
        .node_format = @backingInt(node_format),
        .debug_view = debug_view,
        .use_backface_cull = if (backface_cull) 1 else 0,
        .sun_dir_z = 0.50,
        .light_pos_x = 0.0,
        .light_pos_y = 1.995,
        .light_pos_z = 0.0,
        .light_intensity = 6.2,
        .node_count = node_count,
        .light_kind = light_kind,
        .enable_shadows = if (enable_shadows) 1 else 0,
        .tlas_enabled = if (scene.isTwoLevel()) 1 else 0,
        .integrator_mode = integrator_mode,
        .light_half_extent = 0.32,
        .firefly_clamp = 6.0,
        .clear_accum = if (clear_accum) 1 else 0,
        .use_smooth_normals = if (use_smooth_normals) 1 else 0,
        .enable_denoise = if (enable_denoise and scene != .sky_diagnostic) 1 else 0,
        .dof_aperture = if (enable_dof) 0.065 else 0.0,
        .dof_focus_dist = cam.distance,
    };
    params.setLayout(layout);
    rt.fillCameraParams(&params, cam.camera(orbitOptions(scene, picture.place.view)), picture);
    return params;
}

/// What a pass over the picture is told beside the settings the state holds (`currentParams`).
const Pass = struct {
    /// Which sample of each pixel it adds, counted from 1, and how many in one go.
    sample: u32,
    samples: u32 = 1,
    bounces: u32,
    /// Whether the picture's sum starts here, or goes on.
    is_first: bool,
    is_denoised: bool,
};

/// The `Params` of a pass over all of the picture, with the camera, the scene and the settings as they are now.
fn currentParams(s: *const State, pass: Pass) rk.Params {
    var params: rk.Params = buildParams(
        seenCamera(s),
        s.picture,
        s.frame_index,
        pass.sample,
        pass.samples,
        pass.bounces,
        pass.is_first,
        s.integrator_mode,
        s.exposure,
        s.scene,
        s.node_format,
        s.uploaded_node_count,
        s.robust_mode,
        s.debug_view,
        s.enable_shadows,
        s.backface_cull,
        s.use_smooth_normals,
        pass.is_denoised,
        s.enable_dof,
        s.heatmap_scale,
        .compute(s.budget),
    );
    if (s.house) |*house| {
        house.fillParams(&params, s.budget.pixels);
        if (!s.has_near_lists) {
            params.near_count_x = 0;
        }
    }
    params.history_limit = s.history_limit;
    params.glass_passes = glassPasses(s);
    params.stats_stride_mask = if (!s.use_gpu)
        0
    else if (s.mobile_rt_mode)
        63
    else
        15;
    return params;
}

/// Run `renderTestPattern` + `tonemapDisplay` on the CPU twin over an 8x8 probe
/// to verify sky-on-top orientation, opaque alpha, zero NaN guards, and counters.
pub fn runCpuSelfCheck(cam: z.OrbitCamera) bool {
    const probe_w: u32 = 8;
    const probe_h: u32 = 8;
    const probe_pixels: u32 = probe_w * probe_h;
    const probe: Picture = .{ .place = .whole(probe_w, probe_h), .width = probe_w, .height = probe_h };
    var cpu: Pipe = .initCpu();
    cpu.element_count = probe_pixels;
    const zero_stats: [rk.stats_word_count]u32 = @splat(0);
    cpu.upload(.stats, &zero_stats);
    cpu.params = buildParams(
        cam,
        probe,
        0,
        1,
        1,
        4,
        true,
        rk.integrator_path_trace,
        1.0,
        .sky_diagnostic,
        .qbvh8,
        0,
        .robust_pluecker,
        rk.debug_shaded,
        true,
        false,
        true,
        false,
        false,
        32.0,
        .compute(.{ .pixels = probe_pixels }),
    );
    cpu.run("renderTestPattern", probe_pixels);
    cpu.run("tonemapDisplay", probe_pixels);

    const display_out: []const u32 = cpu.readLatest(.display) orelse return false;
    const stats_out: []const u32 = cpu.readLatest(.stats) orelse return false;
    const rays_match: bool = stats_out[rk.stat_rays] == probe_pixels;
    const no_nan_guards: bool = stats_out[rk.stat_nan_guards] == 0;
    const top_pixel: u32 = display_out[probe_w / 2];
    const bottom_pixel: u32 = display_out[(probe_h - 1) * probe_w + probe_w / 2];
    const alpha_opaque: bool = ((top_pixel >> 24) == 255) and ((bottom_pixel >> 24) == 255);
    const top_r: u32 = top_pixel & 0xFF;
    const top_b: u32 = (top_pixel >> 16) & 0xFF;
    const sky_is_on_top: bool = top_b > top_r;
    const image_varies: bool = top_pixel != bottom_pixel;
    return rays_match and no_nan_guards and alpha_opaque and sky_is_on_top and image_varies;
}

/// Compare a collected GPU center-row HDR `.accum` strip against running the exact same
/// tiled `Params` on the CPU twin, returning the maximum per-channel RGBA8 byte difference.
fn evaluateGpuCpuParity(pipe: *Pipe, probe: ParityProbe, gpu_accum: []const Vec) u32 {
    var cpu_params: rk.Params = probe.params;
    cpu_params.tile_x = probe.probe_x;
    cpu_params.tile_y = probe.probe_y;
    cpu_params.tile_width = parity_probe_width;
    cpu_params.tile_height = 1;
    cpu_params.sample_count = 1;
    cpu_params.clear_accum = 1;
    cpu_params.enable_denoise = 0;

    const saved_backend: @TypeOf(pipe.backend) = pipe.backend;
    defer pipe.backend = saved_backend;
    pipe.backend = .cpu;

    if (cpu_params.node_count > 0) {
        const node_format: bvh.NodeFormat = @fromBackingInt(@intCast(cpu_params.node_format));
        const is_path_mode: bool = cpu_params.debug_view == rk.debug_shaded and
            cpu_params.integrator_mode == rk.integrator_path_trace;
        rt.dispatchWavefrontTile(pipe, cpu_params, node_format, is_path_mode, false);
    } else {
        pipe.beginBatch(cpu_params);
        pipe.run("renderTestPattern", parity_probe_width);
        pipe.endBatch();
    }

    const row_base: usize = @as(usize, probe.probe_y) * @as(usize, probe.params.width) + @as(usize, probe.probe_x);
    var gpu_rgba: [parity_probe_width]u32 = undefined;
    var cpu_rgba: [parity_probe_width]u32 = undefined;
    const exp_splat: Vec = splat(probe.params.exposure);
    for (0..parity_probe_width) |i| {
        const g_acc: Vec = gpu_accum[i];
        const g_inv: f32 = 1.0 / @max(g_acc[3], 1.0);
        const g_hdr: Vec = vec(g_acc[0] * g_inv, g_acc[1] * g_inv, g_acc[2] * g_inv);
        gpu_rgba[i] = rk.packRgba8(rk.acesFilmic(g_hdr * exp_splat));

        const c_acc: Vec = rk.g.B.accum[row_base + i];
        const c_inv: f32 = 1.0 / @max(c_acc[3], 1.0);
        const c_hdr: Vec = vec(c_acc[0] * c_inv, c_acc[1] * c_inv, c_acc[2] * c_inv);
        cpu_rgba[i] = rk.packRgba8(rk.acesFilmic(c_hdr * exp_splat));
    }
    return rt.evaluatePixelDiff(&gpu_rgba, &cpu_rgba);
}

fn deinit(gpa: Allocator, s: *State) void {
    if (s.stats_request) |*req| {
        req.discard();
    }
    if (s.parity_probe) |*probe| {
        probe.request.discard();
    }
    s.png_exporter.deinit();
    if (s.custom_scene) |*custom| {
        custom.deinit(gpa);
    }
    if (s.dragon_bytes_cache) |dragon_bytes| {
        gpa.free(dragon_bytes);
    }
    freeSceneTrees(s);
    freeToyBox(s);
    freeHouse(s);
    s.draw_image.deinit();
    s.pipe.deinit();
    s.ui_host.deinit();
    z.unloadFont(gpa, s.font);
}

/// What the example holds before it shows a scene: its font and panel, the pipe with the buffers of the realtime
/// picture, and the image that shows it.
fn makeState(gpa: Allocator, f: *z.Frame) !State {
    const font: z.Font = try z.loadFont(f, gpa, atkinson_mono_ttf, 20);
    errdefer z.unloadFont(gpa, font);

    var ui_host: z.UiHost = .init(gpa, font);
    errdefer ui_host.deinit();

    const sky_cam: z.OrbitCamera = defaultCameraForScene(.sky_diagnostic);
    const cpu_ok: bool = runCpuSelfCheck(sky_cam);

    // Defer shader compilation until each kernel is actually needed (`prepareKernel`),
    // compiling one pipeline at a time asynchronously on browsers so phones start smoothly.
    const budget: rk.RenderBudget = .{ .pixels = RenderEnvelope.realtime.pixels() };
    var pipe: Pipe = try rt.initPipe(gpa, f.gpu.device, f.gpu.queue, budget);
    errdefer pipe.deinit();
    const draw_image: z.DrawComputeImage = try .init(gpa, f.gpu, pipe.deviceField(.display));
    return .{
        .gpa = gpa,
        .font = font,
        .ui_host = ui_host,
        .pipe = pipe,
        .budget = budget,
        .draw_image = draw_image,
        .most_pixels = budget.pixels,
        .cpu_self_check_ok = cpu_ok,
    };
}

fn initState(gpa: Allocator, f: *z.Frame, s: *State) !void {
    s.* = try makeState(gpa, f);
    errdefer deinit(gpa, s);
    try loadScene(s, .cornell_box, true);
    clearDisplayBuffer(s);
}

fn switchScene(f: *z.Frame, s: *State, scene: SceneId) void {
    if (scene == .custom_mesh and s.custom_scene == null) {
        return;
    }
    if (scene == .amber_dragon and s.dragon_bytes_cache == null) {
        requestDragonScene(f, s);
        return;
    }
    z.setMouseCursor(f.input, .default); // over a toy or a torch it is a hand (`stepHand`, `stepTouch`)
    loadScene(s, scene, true) catch |err| {
        log.err("zimr_raytracer_v2: failed to load scene: {s}", .{@errorName(err)});
    };
}

fn resetAccumulation(s: *State) void {
    s.sample_count = 0;
    s.history_limit = 0;
    s.tile_cursor = 0;
    s.render_elapsed_s = 0.0;
    s.still_paused = false;
    s.still_finished = false;
    s.png_exporter.offered = false;
}

/// Synchronize CPU-side tree bounds with the current animated pose before switching
/// between `BVH2` and `QBVH8` or falling back from GPU refit to the CPU twin.
fn syncCpuTreesToCurrentAnim(s: *State) void {
    if (s.anim_phase == 0.0) {
        return;
    }
    if (s.scene == .instanced_garden) {
        if (s.two_level) |*garden| {
            garden.refit();
        }
    } else if (s.scene == .crack_stress_grid) {
        const grid: *const bvh.DisplacedGrid = if (s.grid_mesh) |*g| g else return;
        if (s.bvh2_tree) |*t2| {
            bvh.refitBvh2(t2, grid.tris);
        }
        if (s.qbvh8_tree) |*t8| {
            if (s.refit_scratch) |scratch| {
                bvh.refitQbvh8(t8, grid.tris, scratch);
            }
        }
    }
}

/// Asks for as many pixels as the chosen quality gives a picture, and starts it over.
fn askForPixels(s: *State) void {
    s.most_pixels = pixelsOfQuality(s);
    resetAccumulation(s);
}

/// GIVES THE BUFFERS ROOM FOR AS MANY PIXELS as were asked for since they were made. Once a frame, before anything is
/// drawn: the display buffer it replaces is destroyed, and a frame that had drawn it already could no longer be sent to
/// the GPU. The buttons are handled after the picture is drawn, so they only ask (`askForPixels`). A picture of another
/// shape needs nothing new: the camera turns, and the buffers stay.
fn followPixelCount(f: *z.Frame, s: *State) void {
    if (s.most_pixels == s.budget.pixels) {
        return;
    }
    var budget: rk.RenderBudget = s.budget;
    budget.pixels = s.most_pixels;
    resizeBuffers(s, budget) catch |err| {
        log.err("zimr_raytracer_v2: no picture of {d} pixels: {s}", .{ s.most_pixels, @errorName(err) });
        s.most_pixels = s.budget.pixels;
        return;
    };
    const pixels: z.DeviceField = s.pipe.deviceField(.display);
    const draw_image: z.DrawComputeImage = z.DrawComputeImage.init(s.gpa, f.gpu, pixels) catch |err| {
        panic("zimr_raytracer_v2: no image to show the picture in: {s}", .{@errorName(err)});
    };
    s.draw_image.deinit();
    s.draw_image = draw_image;
    clearDisplayBuffer(s);
    s.shown = blank_picture;
    resetAccumulation(s);
}

fn switchEnvelope(s: *State, env: RenderEnvelope) void {
    if (s.envelope == env) {
        return;
    }
    s.envelope = env;
    s.max_bounces = usualBounces(s);
    if (env != .realtime) {
        s.animate_refit = false;
    }
    askForPixels(s);
}

/// Starts or stops the kernels' times (`KernelTimes`). What the pipe marked before the start is read and dropped, so
/// that the first report holds its own frames only.
fn toggleKernelTimes(s: *State) void {
    if (comptime z.host.is_browser) {
        return;
    }
    const is_timed: bool = s.pipe.enableTimings(.{
        .mark_capacity = KernelTimes.mark_capacity,
        .per_dispatch = true,
    }) catch false;
    if (!is_timed) {
        setStatus(s, "No GPU clock", .{});
        return;
    }
    s.kernel_times = .{ .is_on = !s.kernel_times.is_on };
    var dropped_phase_microseconds: [1]f64 = @splat(0);
    var dropped_phase_segments: [1]u32 = @splat(0);
    _ = s.pipe.readTimings(&dropped_phase_microseconds, &dropped_phase_segments, &.{}, &.{});
}

/// Counts the frame just sent to the GPU and, once a report's frames are sent, waits for them and makes the report:
/// kept for the window (`drawKernelTimes`) and written to the log, where a headless run's script finds it.
fn stepKernelTimes(s: *State) void {
    if (comptime z.host.is_browser) {
        return;
    }
    const times: *KernelTimes = &s.kernel_times;
    times.frame_count += 1;
    if (times.frame_count < KernelTimes.frames_per_report) {
        return;
    }
    // The example gives its dispatches no phases: they are all in the first.
    var phase_microseconds: [1]f64 = @splat(0);
    var phase_segments: [1]u32 = @splat(0);
    var kernel_microseconds: [rk.kernels.len]f64 = @splat(0);
    var kernel_dispatches: [rk.kernels.len]u64 = @splat(0);
    const read: z.TimingsRead = s.pipe.readTimings(
        &phase_microseconds,
        &phase_segments,
        &kernel_microseconds,
        &kernel_dispatches,
    );
    const frames: f64 = _f64(times.frame_count);
    for (0..rk.kernels.len) |kernel| {
        times.milliseconds[kernel] = kernel_microseconds[kernel] / 1000.0 / frames;
        times.dispatches[kernel] = _f64(kernel_dispatches[kernel]) / frames;
    }
    times.has_report = true;
    times.frame_count = 0;

    log.info("GPU times: {s} | {d}x{d} | {d} bounces | {s} | {d:.3} ms a frame", .{
        sceneLabel(s.scene),
        s.picture.width,
        s.picture.height,
        s.max_bounces,
        @tagName(s.node_format),
        times.totalMilliseconds(),
    });
    for (rk.kernels, times.milliseconds, times.dispatches) |name, milliseconds, dispatches| {
        if (dispatches > 0) {
            log.info("GPU times:   {d:7.3} ms  {d:5.1} x {s}", .{ milliseconds, dispatches, name });
        }
    }
    // What the rays of one of those frames did. The same scene on two cards should say the same: a card whose compiler
    // got a kernel wrong shows here before it shows in its picture.
    const walked: rt.Telemetry = .fromWords(s.last_stats);
    log.info("GPU times:   a ray opens {d:.2} nodes, tests {d:.2} triangles, at most {d} and {d}; {d} gave up", .{
        walked.avgNodeSteps(),
        walked.avgTriTests(),
        walked.max_node_steps,
        walked.max_tri_tests,
        walked.stack_overflows,
    });
    if (read.untimed_dispatches > 0) {
        log.warn("GPU times: {d} dispatches had no marks left and are missing", .{read.untimed_dispatches});
    }
}

fn switchNodeFormat(s: *State, format: bvh.NodeFormat) void {
    if (s.node_format == format or s.house != null) {
        return;
    }
    syncCpuTreesToCurrentAnim(s);
    s.node_format = format;
    uploadActiveTree(s, true) catch |err| {
        log.err("zimr_raytracer_v2: failed to upload BVH format: {s}", .{@errorName(err)});
    };
}

fn switchBuildQuality(s: *State, quality: bvh.BuildQuality) void {
    if (s.build_quality == quality) {
        return;
    }
    s.build_quality = quality;
    loadScene(s, s.scene, false) catch |err| {
        log.err("zimr_raytracer_v2: failed to rebuild BVH quality: {s}", .{@errorName(err)});
    };
}

fn handleHotkeys(f: *z.Frame, s: *State) void {
    const KbK: type = z.KeyboardKey;
    const key_1: KbK = .one;
    const key_2: KbK = .two;
    const key_3: KbK = .three;
    const key_4: KbK = .four;
    const key_5: KbK = .five;
    const key_6: KbK = .six;
    const key_7: KbK = .seven;
    const key_8: KbK = .eight;
    const key_9: KbK = .nine;
    const key_0: KbK = .zero;
    const key_a: KbK = .a;
    const key_b: KbK = .b;
    const key_d: KbK = .d;
    const key_e: KbK = .e;
    const key_f: KbK = .f;
    const key_g: KbK = .g;
    const key_i: KbK = .i;
    const key_j: KbK = .j;
    const key_k: KbK = .k;
    const key_l: KbK = .l;
    const key_n: KbK = .n;
    const key_p: KbK = .p;
    const key_q: KbK = .q;
    const key_v: KbK = .v;
    const key_r: KbK = .r;
    const key_s: KbK = .s;
    const key_h: KbK = .h;
    const key_t: KbK = .t;
    const key_x: KbK = .x;
    const fewer_bounces: KbK = .left_bracket;
    const more_bounces: KbK = .right_bracket;

    if (z.isKeyPressed(f.input, key_1)) {
        switchScene(f, s, .cornell_box);
    } else if (z.isKeyPressed(f.input, key_2)) {
        switchScene(f, s, .damaged_helmet);
    } else if (z.isKeyPressed(f.input, key_3)) {
        switchScene(f, s, .barn_lamp);
    } else if (z.isKeyPressed(f.input, key_4)) {
        switchScene(f, s, .stanford_bunny);
    } else if (z.isKeyPressed(f.input, key_5)) {
        switchScene(f, s, .amber_dragon);
    } else if (z.isKeyPressed(f.input, key_6)) {
        switchScene(f, s, .crack_stress_grid);
    } else if (z.isKeyPressed(f.input, key_7)) {
        switchScene(f, s, .diagonal_slats);
    } else if (z.isKeyPressed(f.input, key_8)) {
        switchScene(f, s, .instanced_garden);
    } else if (z.isKeyPressed(f.input, key_9)) {
        switchScene(f, s, .sky_diagnostic);
    } else if (z.isKeyPressed(f.input, key_0)) {
        switchScene(f, s, .custom_mesh);
    } else if (z.isKeyPressed(f.input, key_x)) {
        switchScene(f, s, .toy_box);
    } else if (z.isKeyPressed(f.input, key_l)) {
        switchScene(f, s, .torchlit_house);
    } else if (z.isKeyPressed(f.input, key_a)) {
        s.animate_refit = !s.animate_refit;
    } else if (z.isKeyPressed(f.input, key_b)) {
        s.enable_dof = !s.enable_dof;
    } else if (z.isKeyPressed(f.input, key_d)) {
        s.enable_denoise = !s.enable_denoise;
    } else if (z.isKeyPressed(f.input, key_g)) {
        s.use_gpu_refit = !s.use_gpu_refit;
    } else if (z.isKeyPressed(f.input, key_n)) {
        s.use_smooth_normals = !s.use_smooth_normals;
    } else if (z.isKeyPressed(f.input, key_k)) {
        s.has_flicker = !s.has_flicker;
    } else if (z.isKeyPressed(f.input, key_j)) {
        s.has_near_lists = !s.has_near_lists;
    } else if (z.isKeyPressed(f.input, key_e)) {
        const next_e: u32 = (@backingInt(s.envelope) + 1) % 3;
        switchEnvelope(s, @fromBackingInt(@intCast(next_e)));
    } else if (z.isKeyPressed(f.input, key_i)) {
        s.integrator_mode = if (s.integrator_mode == rk.integrator_path_trace)
            rk.integrator_direct
        else
            rk.integrator_path_trace;
    } else if (z.isKeyPressed(f.input, key_p)) {
        requestPngExport(s);
    } else if (z.isKeyPressed(f.input, key_s)) {
        s.is_smooth = !s.is_smooth;
    } else if (z.isKeyPressed(f.input, key_f)) {
        switchNodeFormat(s, if (s.node_format == .qbvh8) .bvh2 else .qbvh8);
    } else if (z.isKeyPressed(f.input, key_q)) {
        const next_q: u32 = (@backingInt(s.build_quality) + 1) % 3;
        switchBuildQuality(s, @fromBackingInt(@intCast(next_q)));
    } else if (z.isKeyPressed(f.input, key_v)) {
        s.debug_view = (s.debug_view + 1) % 7;
    } else if (z.isKeyPressed(f.input, key_r)) {
        const next_raw: u32 = (@backingInt(s.robust_mode) + 1) % 3;
        s.robust_mode = @fromBackingInt(@intCast(next_raw));
    } else if (z.isKeyPressed(f.input, key_h)) {
        s.is_full_size = !s.is_full_size;
        askForPixels(s);
    } else if (z.isKeyPressed(f.input, key_t)) {
        toggleKernelTimes(s);
    } else if (z.isKeyPressed(f.input, fewer_bounces)) {
        s.max_bounces = @max(s.max_bounces - 1, 1);
    } else if (z.isKeyPressed(f.input, more_bounces)) {
        s.max_bounces = @min(s.max_bounces + 1, most_bounces);
    }
}

/// Gives up on the parity check in flight: the scene it was asked for is about to change.
fn discardParityProbe(s: *State) void {
    if (s.parity_probe) |*probe| {
        probe.request.discard();
        s.parity_probe = null;
    }
}

/// Fits the TLAS to where the instances of `scene` stand now and uploads what that changes: its few nodes and the
/// instances. The meshes' own trees and their triangles stay as they are.
fn refitOnProcessor(s: *State, scene: *TwoLevelScene) void {
    scene.refit();
    uploadBothBackends(&s.pipe, .nodes, scene.packTop(s.node_format));
    uploadBothBackends(&s.pipe, .instances, scene.packed_instances);
}

/// While something moves the picture keeps only its newest samples (`rk.keepHistory`); once all is at rest it gathers
/// them all again, and clears.
fn trailSamples(s: *State, has_moved: bool) void {
    if (has_moved and s.trail_time > 0.0) {
        const pictures: f32 = @round(s.trail_time / @max(s.picture_time, 1.0e-3));
        s.history_limit = @trunc(clamp(pictures, 2.0, 32.0));
    } else if (has_moved) {
        resetAccumulation(s);
    } else if (s.history_limit != 0) {
        s.sample_count = @min(s.sample_count, s.history_limit);
        s.history_limit = 0;
    }
}

/// Moves the toys by the time that has passed since the last picture.
fn stepToys(s: *State) void {
    const box: *toys.ToyBox = if (s.toy_box) |*box| box else return;
    const scene: *TwoLevelScene = if (s.two_level) |*scene| scene else return;
    if (s.envelope != .realtime) {
        return; // the video's picture and the still take many frames: nothing moves meanwhile
    }
    box.advance() catch |err| {
        log.err("zimr_raytracer_v2: the toys cannot move: {s}", .{@errorName(err)});
    };
    const has_moved: bool = box.placeInstances(scene.instances[0..toys.mesh_count]);
    if (has_moved) {
        discardParityProbe(s);
        refitOnProcessor(s, scene);
    }
    trailSamples(s, has_moved);
}

/// Whether the light in the house changes from picture to picture. The video's picture and the still take many frames,
/// and nothing changes meanwhile.
fn isFlickering(s: *const State) bool {
    return s.house != null and s.has_flicker and s.envelope == .realtime and s.house.?.burningCount() > 0;
}

/// Before each picture of the house: its roof is on while the eye is below it, its flames have flickered on, and the
/// GPU gets what that changed, with what the finger has done since the last picture.
fn stepHouse(s: *State, house: *House) !void {
    const has_new_roof: bool = try house.setRoof(!torchlit_house.isAbove(seenCamera(s).eye()));
    const is_flickering: bool = isFlickering(s);
    if (is_flickering) {
        try house.flicker(s.picture_time);
    }
    const has_changed: bool = has_new_roof or is_flickering or house.has_new_lights;
    if (has_changed) {
        discardParityProbe(s);
        try sendHouse(s, house);
        house.has_new_lights = false;
    }
    trailSamples(s, is_flickering);
    if (has_changed and !is_flickering) {
        resetAccumulation(s);
    }
}

/// The line of sight through a place on the window.
fn rayThrough(s: *const State, view: Rectangle, place: Vec2) Ray {
    const camera: Camera3D = seenCamera(s).camera(orbitOptions(s.scene, view));
    return z.getScreenToWorldRay(place - view.pos(), camera, view.width, view.height);
}

/// The line of sight through the pointer, or through the first finger when there are several, for a camera that looks
/// through `view`.
fn pointerRay(f: *z.Frame, s: *const State, view: Rectangle) Ray {
    const place: Vec2 = if (z.getTouchPointCount(f.input) > 0)
        z.getTouchPosition(f.input, 0)
    else
        z.getMousePosition(f.input);
    return rayThrough(s, view, place);
}

/// How many times farther from the eye the hand goes in this frame: with the wheel, or with two fingers that close.
fn handReach(f: *z.Frame, s: *State) f32 {
    const by_wheel: f32 = @exp(0.12 * z.getMouseWheelMove(f.input));
    const spread_before: f32 = s.hand_spread;
    s.hand_spread = if (z.getTouchPointCount(f.input) >= 2)
        length2(z.getTouchPosition(f.input, 0) - z.getTouchPosition(f.input, 1))
    else
        0.0;
    const is_pinching: bool = spread_before > 0.0 and s.hand_spread > 0.0;
    return if (is_pinching) by_wheel * spread_before / s.hand_spread else by_wheel;
}

/// What the pointer does to the toys: pressed on one, it takes it by that point and carries it until it lifts. True
/// while it holds one: the camera then stays where it is.
fn stepHand(f: *z.Frame, s: *State, view: Rectangle, is_over_panel: bool) bool {
    const box: *toys.ToyBox = if (s.toy_box) |*box| box else return false;
    const scene: *const TwoLevelScene = if (s.two_level) |*scene| scene else return false;
    const finger_count: i32 = z.getTouchPointCount(f.input);
    const is_down: bool = finger_count > 0 or z.isMouseButtonDown(f.input, .left);
    const can_move: bool = s.envelope == .realtime;
    if (!is_down or !can_move) {
        box.letGo();
    }

    const ray: Ray = pointerRay(f, s, view);
    const forward: Vec = normalize3(s.cam.target - s.cam.eye());
    const reach: f32 = handReach(f, s);
    if (box.hand != null) {
        box.moveHand(ray.position, forward, ray.direction, reach);
        return true;
    }

    const hit: ?bvh.Hit = if (is_over_panel or !can_move) null else scene.firstHit(ray.position, ray.direction);
    const toy: ?toys.Toy = if (hit) |first| toys.toyOf(first.instance_id) else null;
    z.setMouseCursor(f.input, if (toy == null) .default else .pointing_hand);
    // A second finger is the camera's: the first may well be over a toy by then.
    const is_grabbing: bool = toy != null and finger_count <= 1 and z.isMouseButtonPressed(f.input, .left);
    if (is_grabbing) {
        const grip: Vec = ray.position + ray.direction * splat(hit.?.t);
        box.grab(toy.?, grip, ray.position, forward);
        s.has_lifted_a_toy = true;
    }
    return is_grabbing;
}

/// WHAT A TOUCH DOES IN THE HOUSE. Pressed and let go again, without a drag, it is meant for what is under it: a torch
/// goes out or burns again, and any other place is where the camera walks to. A drag turns the camera, as elsewhere.
fn stepTouch(
    f: *z.Frame,
    s: *State,
    house: *House,
    view: Rectangle,
    is_over_panel: bool,
) !void {
    const longest_touch: f32 = 0.4;
    const farthest_touch: f32 = 12.0; // points
    const finger_count: i32 = z.getTouchPointCount(f.input);
    const place: Vec2 = if (finger_count > 0) z.getTouchPosition(f.input, 0) else z.getMousePosition(f.input);
    const is_mouse: bool = finger_count == 0;
    if (is_mouse) {
        const is_over_torch: bool = !is_over_panel and
            if (house.pointedAt(rayThrough(s, view, place))) |pointed| pointed == .torch else false;
        z.setMouseCursor(f.input, if (is_over_torch) .pointing_hand else .default);
    }

    if (z.isMouseButtonPressed(f.input, .left) and !is_over_panel) {
        s.touch = .{ .begin = place };
        return;
    }
    const touch: *Touch = if (s.touch) |*touch| touch else return;
    const is_down: bool = finger_count > 0 or z.isMouseButtonDown(f.input, .left);
    if (is_down) {
        // Only while it is still down: a slow picture can last longer than a touch.
        touch.seconds += f.time.raw_delta_time;
    }
    const is_drag: bool = finger_count > 1 or length2(place - touch.begin) > farthest_touch;
    if (is_drag or touch.seconds > longest_touch) {
        s.touch = null;
        return;
    }
    if (is_down) {
        return;
    }
    const pointed: ?torchlit_house.Pointed = house.pointedAt(rayThrough(s, view, touch.begin));
    s.touch = null;
    switch (pointed orelse return) {
        .torch => |number| {
            if (s.envelope == .realtime) {
                try house.switchTorch(number);
                s.has_touched_a_torch = true;
            }
        },
        .place => |target| {
            s.walk = .into(seenCamera(s), target);
        },
    }
}

/// Takes the camera on by a frame's time. A hand on it ends the walk. From above it comes down steeply until it is near
/// its place, for the walls of other rooms stand on every flatter way.
fn stepWalk(s: *State, is_turned_by_hand: bool, seconds: f32) void {
    const walk: torchlit_house.Walk = s.walk orelse return;
    if (is_turned_by_hand) {
        s.walk = null;
        return;
    }
    const part: f32 = 1.0 - @exp(-7.0 * seconds);
    s.cam.target += (walk.target - s.cam.target) * splat(part);
    s.cam.yaw += (walk.yaw - s.cam.yaw) * part;
    s.cam.distance += (walk.distance - s.cam.distance) * part;
    const is_coming_down: bool = torchlit_house.isAbove(s.cam.eye()) and s.cam.distance > 1.5 * walk.distance;
    if (!is_coming_down) {
        s.cam.pitch += (walk.pitch - s.cam.pitch) * part;
    }
    const is_there: bool = distance3(walk.target, s.cam.target) < 0.01 and
        @abs(walk.distance - s.cam.distance) < 0.01 and
        @abs(walk.pitch - s.cam.pitch) < 0.005;
    if (is_there) {
        s.walk = null;
    }
}

/// THE CAMERA IN THE HOUSE. A wall may stand in the eye's way: how far it wants to be then follows how far it can be,
/// so that the first turn of the wheel brings it nearer. A metre more than it can is allowed: where it looks down, that
/// takes it through the ceiling.
fn moveHouseCamera(f: *z.Frame, s: *State, view: Rectangle, is_over_panel: bool) void {
    const house: *House = if (s.house) |*house| house else return;
    stepTouch(f, s, house, view, is_over_panel) catch |err| {
        log.err("zimr_raytracer_v2: a torch cannot be switched: {s}", .{@errorName(err)});
    };
    const before: z.OrbitCamera = s.cam;
    const seen_before: f32 = seenCamera(s).distance;
    _ = s.cam.update(f, is_over_panel, orbitOptions(s.scene, view));
    if (s.cam.distance < before.distance) {
        s.cam.distance = @min(s.cam.distance, seen_before * s.cam.distance / before.distance);
    }
    const is_turned_by_hand: bool = !CameraPose.eql(.fromCamera(before), .fromCamera(s.cam));
    stepWalk(s, is_turned_by_hand, f.time.raw_delta_time);
    s.cam.distance = @min(s.cam.distance, seenCamera(s).distance + 1.0);
}

/// Puts the toys back where they were at first.
fn tidyToys(s: *State) void {
    if (s.toy_box) |*box| {
        box.tidy() catch |err| {
            log.err("zimr_raytracer_v2: the toys cannot go back: {s}", .{@errorName(err)});
        };
    }
}

fn stepLiveRefit(s: *State) void {
    if (s.toy_box != null) {
        stepToys(s);
        return;
    }
    if (s.house) |*house| {
        stepHouse(s, house) catch |err| {
            log.err("zimr_raytracer_v2: the house cannot change: {s}", .{@errorName(err)});
        };
        return;
    }
    if (!s.animate_refit or s.envelope != .realtime) {
        return;
    }
    const active_sched: *const bvh.RefitSchedule = if (s.node_format == .qbvh8)
        &s.qbvh8_refit_schedule
    else
        &s.bvh2_refit_schedule;
    const use_gpu_refit_now: bool = s.use_gpu_refit and active_sched.level_count > 0;
    if (use_gpu_refit_now and !rt.prepareGpuRefit(&s.pipe, s.node_format)) {
        return;
    }
    discardParityProbe(s);
    if (s.scene == .instanced_garden) {
        const garden: *TwoLevelScene = if (s.two_level) |*scene| scene else return;
        s.anim_phase += 0.04;
        bvh.updateInstancedGardenTransforms(garden.instances, s.anim_phase);
        if (use_gpu_refit_now) {
            // Only the 146 moved instances go to the GPU, which fits the TLAS to them itself: no refit on the processor
            // and no node uploaded (a single batch of push constants natively).
            uploadBothBackends(&s.pipe, .instances, garden.packInstances(s.node_format));
            switch (s.node_format) {
                .bvh2 => rt.dispatchGpuBvh2Refit(&s.pipe, active_sched, s.refit_table_offset, true),
                .qbvh8 => rt.dispatchGpuQbvh8Refit(&s.pipe, active_sched, s.refit_table_offset, true),
            }
        } else {
            refitOnProcessor(s, garden);
        }
        resetAccumulation(s);
        return;
    }

    if (s.scene != .crack_stress_grid) {
        return;
    }
    const grid: *bvh.DisplacedGrid = if (s.grid_mesh) |*g| g else return;
    s.anim_phase += 0.06;
    bvh.deformDisplacedGridMesh(grid, vec(0.0, 0.0, 0.0), 2.8, s.anim_phase);

    if (use_gpu_refit_now) {
        // Pure GPU bottom-up refit (both BVH2 and QBVH8!): upload ONLY updated vertex
        // positions to `.prims` and refit every BVH node bottom-up on GPU with 0 B node upload.
        const prim_upload: []u32 = s.grid_prim_upload orelse return;
        switch (s.node_format) {
            .bvh2 => {
                const t2: *bvh.Bvh2 = if (s.bvh2_tree) |*t| t else return;
                const prim_slice: []u32 = prim_upload[0 .. t2.prims.len * bvh.tri_vertex_words];
                t2.packUpdatedPrimVerts(grid.tris, prim_slice);
                uploadBothBackends(&s.pipe, .prims, prim_slice);
                rt.dispatchGpuBvh2Refit(&s.pipe, active_sched, s.refit_table_offset, false);
            },
            .qbvh8 => {
                const t8: *bvh.Qbvh8 = if (s.qbvh8_tree) |*t| t else return;
                const prim_slice: []u32 = prim_upload[0 .. t8.prims.len * bvh.tri_vertex_words];
                t8.packUpdatedPrimVerts(grid.tris, prim_slice);
                uploadBothBackends(&s.pipe, .prims, prim_slice);
                rt.dispatchGpuQbvh8Refit(&s.pipe, active_sched, s.refit_table_offset, false);
            },
        }
        resetAccumulation(s);
        return;
    }

    if (s.node_format == .bvh2) {
        if (s.bvh2_tree) |*t2| {
            bvh.refitBvh2(t2, grid.tris);
        }
    } else if (s.qbvh8_tree) |*t8| {
        if (s.refit_scratch) |scratch| {
            bvh.refitQbvh8(t8, grid.tris, scratch);
        }
    }
    uploadActiveTree(s, false) catch |err| {
        log.err("zimr_raytracer_v2: live refit upload failed: {s}", .{@errorName(err)});
    };
    resetAccumulation(s);
}

fn prepareActiveWavefront(
    pipe: *Pipe,
    scene: SceneId,
    node_format: bvh.NodeFormat,
    is_path_mode: bool,
    need_shadows: bool,
    need_denoise: bool,
) ?[:0]const u8 {
    if (scene == .sky_diagnostic) {
        if (!pipe.prepareKernel("tonemapDisplay")) {
            return "Compiling display (1/2)...";
        }
        if (!pipe.prepareKernel("renderTestPattern")) {
            return "Compiling sky diagnostic (2/2)...";
        }
        return null;
    }
    const has_lights: bool = scene == .torchlit_house;
    return rt.prepareWavefrontKernels(pipe, node_format, is_path_mode, need_shadows, has_lights, need_denoise);
}

fn dispatchActiveFrame(
    pipe: *Pipe,
    scene: SceneId,
    params: rk.Params,
    node_format: bvh.NodeFormat,
    is_path_mode: bool,
) void {
    if (scene == .sky_diagnostic) {
        const pixel_count: u32 = params.width * params.height;
        pipe.beginBatch(params);
        pipe.run("renderTestPattern", pixel_count);
        pipe.run("tonemapDisplay", pixel_count);
        pipe.endBatch();
    } else {
        rt.dispatchWavefrontFrame(pipe, params, node_format, is_path_mode, true);
    }
}

fn dispatchActiveTile(
    pipe: *Pipe,
    scene: SceneId,
    params: rk.Params,
    node_format: bvh.NodeFormat,
    is_path_mode: bool,
    include_tonemap: bool,
) void {
    if (scene == .sky_diagnostic) {
        const tile_pixels: u32 = params.tile_width * params.tile_height;
        pipe.beginBatch(params);
        pipe.run("renderTestPattern", tile_pixels);
        if (include_tonemap) {
            pipe.run("tonemapDisplay", tile_pixels);
        }
        pipe.endBatch();
    } else {
        rt.dispatchWavefrontTile(pipe, params, node_format, is_path_mode, include_tonemap);
    }
}

/// Zeroes the counters the kernels add to.
fn clearStats(s: *State) void {
    const zero_stats: [rk.stats_word_count]u32 = @splat(0);
    s.pipe.upload(.stats, &zero_stats);
}

/// Asks for the counters of what was just sent to the GPU. In a browser nothing more is sent until they are back.
fn requestStats(s: *State) void {
    if (s.use_gpu and s.stats_request == null) {
        s.gpu_wait_ms = 0.0;
        s.stats_request = s.pipe.requestRange(s.gpa, .stats, 0, rk.stats_word_count) catch null;
    }
}

/// Makes `next` the picture that is traced, and starts it over, when the camera has moved since the last one began or
/// `next` has another place or size. A still under way keeps the window it was begun for: it took a minute, and is not
/// thrown away because the window changed by a line. True when the camera has moved.
fn followCamera(s: *State, next: Picture) bool {
    const pose: CameraPose = .fromCamera(seenCamera(s));
    const has_moved: bool = if (s.last_pose) |last| !last.eql(pose) else true;
    const is_under_way: bool = s.sample_count > 0 or s.tile_cursor > 0;
    const keeps_its_window: bool = s.envelope != .realtime and is_under_way;
    const has_new_place: bool = !keeps_its_window and !next.eql(s.picture);
    if (has_moved or has_new_place) {
        resetAccumulation(s);
        s.picture = next;
        s.last_pose = pose;
    }
    s.pipe.element_count = s.picture.pixelCount();
    return has_moved;
}

/// What comes before each realtime picture: the time since the last one, and whatever moves in the scene moves by it.
fn moveScene(s: *State) void {
    const longest_time: f32 = 0.25; // the shaders were made meanwhile, or the page was hidden
    s.picture_time = lerp(s.picture_time, @min(s.time_since_picture, longest_time), 0.1);
    s.time_since_picture = 0.0;
    stepLiveRefit(s);
}

/// Asks for a strip from the middle of a picture's first sample, once a scene and while nothing moves in it: the
/// processor's twin then traces the same rays, and the two are compared (`evaluateGpuCpuParity`).
fn requestParityProbe(s: *State, params: rk.Params) void {
    const are_toys_at_rest: bool = if (s.toy_box) |*box| box.isAtRest() else true;
    const is_at_rest: bool = !s.animate_refit and are_toys_at_rest and !isFlickering(s);
    const is_wanted: bool = !s.parity_checked and
        s.parity_probe == null and
        is_at_rest and
        params.clear_accum != 0 and
        params.width >= parity_probe_width;
    if (!is_wanted) {
        return;
    }
    const probe_x: u32 = (params.width - parity_probe_width) / 2;
    const probe_y: u32 = params.height / 2;
    const probe_offset: u32 = probe_y * params.width + probe_x;
    if (s.pipe.requestRange(s.gpa, .accum, probe_offset, parity_probe_width)) |request| {
        s.parity_probe = .{ .request = request, .params = params, .probe_x = probe_x, .probe_y = probe_y };
    } else |_| {}
}

/// THE REALTIME PICTURE ON A COMPUTER: one more sample of every pixel, denoised and shown, each frame.
fn traceFrame(s: *State, next: Picture, is_path_mode: bool) void {
    _ = followCamera(s, next);
    clearStats(s);
    moveScene(s);
    const params: rk.Params = currentParams(s, .{
        .sample = s.sample_count + 1,
        .bounces = s.max_bounces,
        .is_first = s.sample_count == 0,
        .is_denoised = s.enable_denoise,
    });
    dispatchActiveFrame(&s.pipe, s.scene, params, s.node_format, is_path_mode);
    s.sample_count += 1;
    s.shown = s.picture;
    if (s.use_gpu) {
        requestStats(s);
        requestParityProbe(s, params);
    }
}

/// Reads the camera, moves the toys, and keeps what all tiles of the picture are traced with.
fn beginPhonePicture(s: *State, next: Picture) void {
    const is_first_of_scene: bool = s.last_pose == null;
    const has_camera_moved: bool = followCamera(s, next);
    if (has_camera_moved and !is_first_of_scene) {
        s.mobile_drag_pictures_left = mobile_drag_pictures;
    } else if (s.mobile_drag_pictures_left > 0) {
        s.mobile_drag_pictures_left -= 1;
        const has_come_to_rest: bool = s.mobile_drag_pictures_left == 0;
        if (has_come_to_rest) {
            resetAccumulation(s); // the samples so far bounced once less
        }
    }
    s.mobile_pixels.pictureTook(s.time_since_picture, mobile_rt_longest_time);
    moveScene(s);
    const is_dragging: bool = s.mobile_drag_pictures_left > 0;
    s.mobile_params = currentParams(s, .{
        .sample = s.sample_count + 1,
        .bounces = if (is_dragging) @max(s.max_bounces - 1, 1) else s.max_bounces,
        .is_first = s.sample_count == 0,
        .is_denoised = false,
    });
}

/// THE REALTIME PICTURE ON A PHONE: one tile of it, so that no call keeps the phone's GPU for long. A picture is traced
/// to its end as it was begun: the toys move and the camera is read before its first tile, and what the finger does
/// meanwhile waits for the next one. The window shows it once it is whole.
fn tracePhoneTile(s: *State, next: Picture, is_path_mode: bool, need_denoise: bool) void {
    if (s.tile_cursor == 0) {
        beginPhonePicture(s, next);
    }
    const grid: TileGrid = .init(s.picture.width, s.picture.height, mobile_rt_tile_pixels);
    var tile_params: rk.Params = s.mobile_params;
    rt.setTile(&tile_params, grid.tile(s.tile_cursor, s.picture.width, s.picture.height));
    clearStats(s);
    dispatchActiveTile(&s.pipe, s.scene, tile_params, s.node_format, is_path_mode, false);

    s.tile_cursor += 1;
    const is_whole: bool = s.tile_cursor == grid.count();
    if (is_whole) {
        s.tile_cursor = 0;
        s.sample_count += 1;
        var display_params: rk.Params = s.mobile_params;
        display_params.exposure = s.exposure;
        display_params.enable_denoise = if (need_denoise) 1 else 0;
        rt.dispatchDenoiseAndTonemap(&s.pipe, display_params);
        s.shown = s.picture;
        if (s.use_gpu) {
            requestParityProbe(s, s.mobile_params);
        }
    }
    requestStats(s);
}

/// Writes the display buffer again from the samples there are, at the exposure of now, denoised or not.
fn showSamplesAgain(s: *State) void {
    rt.dispatchDenoiseAndTonemap(&s.pipe, currentParams(s, .{
        .sample = @max(s.sample_count, 1),
        .bounces = s.max_bounces,
        .is_first = false,
        .is_denoised = s.enable_denoise,
    }));
}

/// THE VIDEO'S PICTURE AND THE STILL: a few tiles a frame, each with several samples a pixel, until every pixel has as
/// many as the quality asks for. The still then goes to a PNG.
fn traceStill(
    s: *State,
    next: Picture,
    frame_time: f32,
    is_path_mode: bool,
    need_denoise: bool,
) void {
    _ = followCamera(s, next);
    const is_new_picture: bool = s.sample_count == 0 and s.tile_cursor == 0;
    if (is_new_picture) {
        stepLiveRefit(s); // the house's roof goes by where the camera is
    }
    const is_other_exposure: bool = s.exposure != s.last_exposure or s.enable_denoise != s.last_denoise;
    if (s.still_paused or s.still_finished) {
        if (is_other_exposure) {
            showSamplesAgain(s);
        }
        return;
    }
    const is_other_size: bool = s.shown.width != s.picture.width or s.shown.height != s.picture.height;
    if (is_other_size) {
        clearDisplayBuffer(s); // its tiles are painted one by one, beside what the buffer holds
    }
    s.shown = s.picture;
    s.render_elapsed_s += @min(frame_time, 0.25);
    clearStats(s);

    const target_spp: u32 = s.envelope.targetSpp();
    const grid: TileGrid = .init(s.picture.width, s.picture.height, still_tile_pixels);
    const frame_tiles: u32 = if (s.mobile_rt_mode) 1 else tiles_per_ui_frame;
    const spp_per_tile: u32 = if (s.mobile_rt_mode) 1 else s.envelope.sppPerTile();
    var step: u32 = 0;
    while (step < frame_tiles and !s.still_finished) : (step += 1) {
        const batch_spp: u32 = @min(spp_per_tile, target_spp - s.sample_count);
        const is_first_pass: bool = s.sample_count == 0;
        var tile_params: rk.Params = currentParams(s, .{
            .sample = s.sample_count + 1,
            .samples = batch_spp,
            .bounces = s.max_bounces,
            .is_first = is_first_pass,
            .is_denoised = false,
        });
        rt.setTile(&tile_params, grid.tile(s.tile_cursor, s.picture.width, s.picture.height));
        const paint_raw_tile: bool = !need_denoise or is_first_pass;
        dispatchActiveTile(&s.pipe, s.scene, tile_params, s.node_format, is_path_mode, paint_raw_tile);

        s.tile_cursor += 1;
        const is_whole_pass: bool = s.tile_cursor == grid.count();
        if (is_whole_pass) {
            s.tile_cursor = 0;
            s.sample_count += batch_spp;
            if (need_denoise) {
                showSamplesAgain(s);
            }
            if (s.sample_count >= target_spp) {
                s.still_finished = true;
                requestPngExport(s);
            }
        }
    }
    if (s.sample_count > 0 and is_other_exposure) {
        showSamplesAgain(s);
    }
    requestStats(s);
}

const radio_active_bg: Color = .{ .r = 46, .g = 142, .b = 248, .a = 248 };
const radio_active_hover: Color = .{ .r = 78, .g = 166, .b = 255, .a = 255 };
const radio_active_down: Color = .{ .r = 32, .g = 118, .b = 224, .a = 255 };
const radio_idle_bg: Color = .{ .r = 44, .g = 52, .b = 64, .a = 205 };
const radio_idle_hover: Color = .{ .r = 68, .g = 84, .b = 108, .a = 232 };
const radio_idle_down: Color = .{ .r = 52, .g = 116, .b = 196, .a = 245 };

/// Stateful radio-style button that keeps a bright accent fill when selected
/// and a muted dark-slate fill when inactive, even after clicking/tapping away.
fn radioBtn(u: z.ui_real.Ui, label: []const u8, selected: bool) bool {
    u.pushStyle("button", if (selected) radio_active_bg else radio_idle_bg);
    defer u.popStyle();
    u.pushStyle("button_hovered", if (selected) radio_active_hover else radio_idle_hover);
    defer u.popStyle();
    u.pushStyle("button_active", if (selected) radio_active_down else radio_idle_down);
    defer u.popStyle();
    return u.button(label, .{});
}

/// Shared controls & live telemetry interior rendered inside either the desktop
/// floating panel (`424x534`) or the collapsible mobile/compact drawer.
fn drawPanelContents(
    f: *z.Frame,
    u: z.ui_real.Ui,
    s: *State,
    is_compact: bool,
    compile_status: ?[]const u8,
    drew_picker: *bool,
    drew_save: *bool,
) void {
    if (s.last_gpu_ms > 0.5 and s.use_gpu) {
        u.text("{s} {d}x{d} | Spp {d} | {d:.0}ms | {s}", .{
            if (rk.is_web_tier) "WebGPU" else "Native",
            s.shown.width,
            s.shown.height,
            s.sample_count,
            s.last_gpu_ms,
            sceneLabel(s.scene),
        });
    } else {
        u.text("{s} {d}x{d} | Spp {d} | {s}", .{
            if (rk.is_web_tier) "WebGPU" else "Native",
            s.shown.width,
            s.shown.height,
            s.sample_count,
            sceneLabel(s.scene),
        });
    }
    if (compile_status) |msg| {
        u.text("{s}", .{msg});
    }
    if (radioBtn(u, "1:Cornell", s.scene == .cornell_box)) {
        switchScene(f, s, .cornell_box);
    }
    u.sameLine(.{});
    if (radioBtn(u, "2:Helmet", s.scene == .damaged_helmet)) {
        switchScene(f, s, .damaged_helmet);
    }
    u.sameLine(.{});
    if (radioBtn(u, "3:Lamp", s.scene == .barn_lamp)) {
        switchScene(f, s, .barn_lamp);
    }
    u.sameLine(.{});
    if (radioBtn(u, "4:Bunny", s.scene == .stanford_bunny)) {
        switchScene(f, s, .stanford_bunny);
    }
    u.sameLine(.{});
    if (radioBtn(u, "5:Dragon", s.scene == .amber_dragon)) {
        switchScene(f, s, .amber_dragon);
    }

    if (radioBtn(u, "6:Grid", s.scene == .crack_stress_grid)) {
        switchScene(f, s, .crack_stress_grid);
    }
    u.sameLine(.{});
    if (radioBtn(u, "7:Slats", s.scene == .diagonal_slats)) {
        switchScene(f, s, .diagonal_slats);
    }
    u.sameLine(.{});
    if (radioBtn(u, "8:Inst", s.scene == .instanced_garden)) {
        switchScene(f, s, .instanced_garden);
    }
    u.sameLine(.{});
    if (radioBtn(u, "9:Sky", s.scene == .sky_diagnostic)) {
        switchScene(f, s, .sky_diagnostic);
    }
    u.sameLine(.{});
    if (radioBtn(u, "X:Toys", s.scene == .toy_box)) {
        switchScene(f, s, .toy_box);
    }
    u.sameLine(.{});
    if (radioBtn(u, "L:House", s.scene == .torchlit_house)) {
        switchScene(f, s, .torchlit_house);
    }
    if (s.custom_scene != null) {
        u.sameLine(.{});
        if (radioBtn(u, "0:Mesh", s.scene == .custom_mesh)) {
            switchScene(f, s, .custom_mesh);
        }
    }

    u.text("Env[E]:", .{});
    u.sameLine(.{});
    if (radioBtn(u, "RT", s.envelope == .realtime)) {
        switchEnvelope(s, .realtime);
    }
    u.sameLine(.{});
    if (radioBtn(u, "Video", s.envelope == .offline_video)) {
        switchEnvelope(s, .offline_video);
    }
    u.sameLine(.{});
    if (radioBtn(u, "Still", s.envelope == .hero_still)) {
        switchEnvelope(s, .hero_still);
    }
    u.sameLine(.{});
    if (radioBtn(u, "Path GI", s.integrator_mode == rk.integrator_path_trace)) {
        s.integrator_mode = rk.integrator_path_trace;
    }
    u.sameLine(.{});
    if (radioBtn(u, "Direct", s.integrator_mode == rk.integrator_direct)) {
        s.integrator_mode = rk.integrator_direct;
    }

    const target_spp: u32 = s.envelope.targetSpp();
    const is_tiled: bool = target_spp > 0;
    if (is_tiled) {
        const grid: TileGrid = .init(s.picture.width, s.picture.height, still_tile_pixels);
        const pass_frac: f32 = _f32(s.tile_cursor) / _f32(grid.count());
        const batch_spp: u32 = if (s.mobile_rt_mode) 1 else s.envelope.sppPerTile();
        const batch_spp_f: f32 = _f32(@min(batch_spp, target_spp - @min(s.sample_count, target_spp)));
        const eff_spp: f32 = _f32(s.sample_count) + pass_frac * batch_spp_f;
        const frac: f32 = if (s.still_finished) 1.0 else clamp01(eff_spp / _f32(target_spp));
        var prog_buf: [48]u8 = undefined;
        const prog_text: []const u8 = if (s.still_finished)
            bufPrint(&prog_buf, "Done {d} spp ({d:.1}s)", .{ s.sample_count, s.render_elapsed_s }) catch "Done"
        else blk: {
            const eta_s: f32 = if (frac > 0.02) s.render_elapsed_s * (1.0 - frac) / frac else 0.0;
            break :blk bufPrint(
                &prog_buf,
                "{d:.0}% ({d}/{d} spp) {d:.1}s ETA {d:.0}s",
                .{ frac * 100.0, s.sample_count, target_spp, s.render_elapsed_s, eta_s },
            ) catch "...";
        };
        const bar_w: f32 = if (is_compact) 180.0 else 250.0;
        u.progressBar(frac, .{ bar_w, 0 }, prog_text);
        u.sameLine(.{});
        if (u.button(if (s.still_paused) "Resume" else "Pause", .{})) {
            s.still_paused = !s.still_paused;
        }
        u.sameLine(.{});
        if (u.button("Redo", .{})) {
            resetAccumulation(s);
        }
    }

    u.text("Tree[F]:", .{});
    u.sameLine(.{});
    if (radioBtn(u, "BVH2", s.node_format == .bvh2)) {
        switchNodeFormat(s, .bvh2);
    }
    u.sameLine(.{});
    if (radioBtn(u, "QBVH8", s.node_format == .qbvh8)) {
        switchNodeFormat(s, .qbvh8);
    }
    u.sameLine(.{});
    u.text("Q[Q]:", .{});
    u.sameLine(.{});
    if (radioBtn(u, "L", s.build_quality == .low)) {
        switchBuildQuality(s, .low);
    }
    u.sameLine(.{});
    if (radioBtn(u, "M", s.build_quality == .medium)) {
        switchBuildQuality(s, .medium);
    }
    u.sameLine(.{});
    if (radioBtn(u, "H", s.build_quality == .high)) {
        switchBuildQuality(s, .high);
    }

    u.text("Math[R]:", .{});
    u.sameLine(.{});
    if (radioBtn(u, "Moller", s.robust_mode == .fast_moeller)) {
        s.robust_mode = .fast_moeller;
    }
    u.sameLine(.{});
    if (radioBtn(u, "Pluecker", s.robust_mode == .robust_pluecker)) {
        s.robust_mode = .robust_pluecker;
    }
    u.sameLine(.{});
    if (radioBtn(u, "Woop", s.robust_mode == .robust_woop)) {
        s.robust_mode = .robust_woop;
    }

    u.text("View[V]:", .{});
    u.sameLine(.{});
    if (radioBtn(u, "Shaded", s.debug_view == rk.debug_shaded)) {
        s.debug_view = rk.debug_shaded;
    }
    u.sameLine(.{});
    if (radioBtn(u, "Nodes", s.debug_view == rk.debug_node_heatmap)) {
        s.debug_view = rk.debug_node_heatmap;
    }
    u.sameLine(.{});
    if (radioBtn(u, "Tris", s.debug_view == rk.debug_tri_heatmap)) {
        s.debug_view = rk.debug_tri_heatmap;
    }
    u.sameLine(.{});
    if (radioBtn(u, "Norm", s.debug_view == rk.debug_normal)) {
        s.debug_view = rk.debug_normal;
    }
    if (comptime !z.host.is_browser) {
        u.sameLine(.{});
        var is_on: bool = s.kernel_times.is_on;
        if (u.checkbox("Times[T]", &is_on)) {
            toggleKernelTimes(s);
        }
    }
    if (radioBtn(u, "Bary", s.debug_view == rk.debug_barycentric)) {
        s.debug_view = rk.debug_barycentric;
    }
    u.sameLine(.{});
    if (radioBtn(u, "Depth", s.debug_view == rk.debug_depth)) {
        s.debug_view = rk.debug_depth;
    }
    u.sameLine(.{});
    if (radioBtn(u, "PrimID", s.debug_view == rk.debug_prim_id)) {
        s.debug_view = rk.debug_prim_id;
    }
    u.sameLine(.{});
    _ = u.checkbox("Shadows", &s.enable_shadows);
    u.sameLine(.{});
    _ = u.checkbox("Cull", &s.backface_cull);

    _ = u.checkbox("Anim[A]", &s.animate_refit);
    u.sameLine(.{});
    _ = u.checkbox("GpuRefit[G]", &s.use_gpu_refit);
    u.sameLine(.{});
    _ = u.checkbox("GPU", &s.use_gpu);
    u.sameLine(.{});
    if (u.button("Cam", .{})) {
        s.cam = cameraForViewport(s);
    }
    if (s.scene == .stanford_bunny) {
        u.sameLine(.{});
        var mat_lbl_buf: [24]u8 = undefined;
        const mat_lbl: []const u8 = bufPrint(&mat_lbl_buf, "Mat:{s}", .{s.bunny_mat_preset.label()}) catch "Mat";
        if (u.button(mat_lbl, .{})) {
            const cur: u32 = @backingInt(s.bunny_mat_preset);
            const next_m: u32 = if (cur >= 5 or cur < 1) 1 else cur + 1;
            s.bunny_mat_preset = @fromBackingInt(@intCast(next_m));
            uploadActivePresetMaterialsOnly(s);
        }
    } else if (s.scene == .custom_mesh) {
        u.sameLine(.{});
        var mat_lbl_buf: [24]u8 = undefined;
        const mat_lbl: []const u8 = bufPrint(&mat_lbl_buf, "Mat:{s}", .{s.custom_mat_preset.label()}) catch "Mat";
        if (u.button(mat_lbl, .{})) {
            const next_m: u32 = (@backingInt(s.custom_mat_preset) + 1) % 6;
            s.custom_mat_preset = @fromBackingInt(@intCast(next_m));
            uploadActivePresetMaterialsOnly(s);
        }
    } else if (s.scene == .toy_box) {
        u.sameLine(.{});
        if (u.button("Tidy", .{})) {
            tidyToys(s);
        }
        u.text("Drag a toy to lift it, let go to throw it.", .{});
        u.text("{s}", .{if (s.mobile_rt_mode) "Two fingers: nearer, farther." else "Wheel: nearer, farther."});
    } else if (s.house) |*house| {
        _ = u.checkbox("Flicker[K]", &s.has_flicker);
        u.sameLine(.{});
        _ = u.checkbox("Near lamps[J]", &s.has_near_lists);
        u.text("Touch a torch: it goes out, or burns again.", .{});
        u.text("Touch another place to go there.", .{});
        u.text("{d} of {d} torches burn", .{ house.burningCount(), torchlit_house.torch_count });
    }

    _ = u.checkbox("SmoothN[N]", &s.use_smooth_normals);
    u.sameLine(.{});
    _ = u.checkbox("Denoise[D]", &s.enable_denoise);
    u.sameLine(.{});
    _ = u.checkbox("DoF[B]", &s.enable_dof);
    if (u.checkbox("Full[H]", &s.is_full_size)) {
        askForPixels(s);
    }
    u.sameLine(.{});
    _ = u.checkbox("Smooth pixels[S]", &s.is_smooth);

    _ = u.slider("Exposure", &s.exposure, .{ .min = 0.25, .max = 3.0, .fmt = "{d:.2}" });
    if (s.debug_view == rk.debug_node_heatmap or s.debug_view == rk.debug_tri_heatmap) {
        _ = u.slider("Heatmap", &s.heatmap_scale, .{ .min = 4.0, .max = 128.0, .fmt = "{d:.0}" });
    } else {
        var bounces_i32: i32 = @intCast(s.max_bounces);
        if (u.slider("Bounces", &bounces_i32, .{ .min = 1, .max = most_bounces, .fmt = "{d}" })) {
            s.max_bounces = @intCast(bounces_i32);
        }
    }
    if (s.scene.isTouched()) {
        _ = u.slider("Trail", &s.trail_time, .{ .min = 0.0, .max = 0.6, .fmt = "{d:.2} s" });
    }

    // Pure-Zig PNG export + `.obj` / `.glb` / `.stl` file drop-in controls.
    if (u.button("Snap PNG", .{})) {
        requestPngExport(s);
    }
    if (s.png_exporter.offered) {
        u.sameLine(.{});
        _ = u.button("Save PNG", .{});
        const save_min: Vec2 = u.getItemRectMin();
        const save_max: Vec2 = u.getItemRectMax();
        z.userfile.setSaveRect(save_min[0], save_min[1], save_max[0] - save_min[0], save_max[1] - save_min[1]);
        drew_save.* = true;
    }
    u.sameLine(.{});
    _ = u.button("Load 3D", .{});
    const load_min: Vec2 = u.getItemRectMin();
    const load_max: Vec2 = u.getItemRectMax();
    z.userfile.setPickerRect(
        load_min[0],
        load_min[1],
        load_max[0] - load_min[0],
        load_max[1] - load_min[1],
        ".obj,.glb,.stl",
    );
    drew_picker.* = true;
    if (s.status_len > 0) {
        u.sameLine(.{});
        u.text("{s}", .{s.status_buf[0..s.status_len]});
    }

    if (!is_tiled) {
        u.separator();
    }
    const tel: rt.Telemetry = .fromWords(s.last_stats);
    const active_stats: bvh.BuildStats = if (s.node_format == .qbvh8) s.qbvh8_stats else s.bvh2_stats;
    const active_kb: f32 = _f32(active_stats.bvh_bytes) / 1024.0;
    const bvh2_kb: f32 = _f32(s.bvh2_stats.bvh_bytes) / 1024.0;
    const qbvh8_kb: f32 = _f32(s.qbvh8_stats.bvh_bytes) / 1024.0;
    if (s.house) |*house| {
        u.text("Inst: {d} of {d} meshes", .{ house.world.instances.items.len, house.world.trees.items.len });
    } else if (s.two_level) |*scene| {
        u.text("Inst: {d} ({d} eff / {d} stored = {d:.0}x)", .{
            scene.instances.len,
            scene.seen_triangles,
            scene.stored_triangles,
            _f32(scene.seen_triangles) / _f32(scene.stored_triangles),
        });
    } else {
        u.text("Tree: {d}n {d:.1}KB d{d} SAH {d:.1} {d:.2}x", .{
            active_stats.node_count,
            active_kb,
            active_stats.max_depth,
            active_stats.sah_cost,
            active_stats.duplication_factor,
        });
    }
    const layout: rk.GpuArenaLayout = .compute(s.budget);
    u.text("GPU buffers: {d:.1} MiB", .{_f64(layout.byteCount()) / (1024.0 * 1024.0)});
    u.text("BVH2 {d}n/{d:.1}KB vs QBVH8 {d}n/{d:.1}KB", .{
        s.bvh2_stats.node_count,
        bvh2_kb,
        s.qbvh8_stats.node_count,
        qbvh8_kb,
    });
    u.text("Trace: {d:.1}n {d:.1}t | Peak: {d}n/{d}t", .{
        tel.avgNodeSteps(),
        tel.avgTriTests(),
        tel.max_node_steps,
        tel.max_tri_tests,
    });
    const refit_tag: []const u8 = if (s.use_gpu_refit)
        (if (rt.usesNativePushRefit()) "Push" else "Unif")
    else
        "CPU";
    u.text("Ovfl:{d} NaN:{d} | Refit: {d}n [{s}]", .{
        tel.stack_overflows,
        tel.nan_guards,
        tel.refit_nodes,
        refit_tag,
    });
    if (s.parity_checked) {
        u.text("GPU<->CPU parity: {s} (diff {d}/255)", .{
            if (s.parity_ok) "PASS" else "FAIL",
            s.parity_max_diff,
        });
    } else {
        u.text("CPU twin self-check: {s}", .{if (s.cpu_self_check_ok) "PASS" else "FAIL"});
    }
}

/// The last report of the kernels' times (`KernelTimes`), in a window at the screen's right: the frame's milliseconds,
/// then each kernel that ran, with how often it ran in the frame.
fn drawKernelTimes(u: z.ui_real.Ui, times: *const KernelTimes, screen_width: f32) void {
    const window_width: f32 = 330.0;
    u.setNextWindowPos(.{ screen_width - window_width - 6.0, 3 }, .{ .once = true });
    u.setNextWindowSize(.{ window_width, 300 }, .{ .once = true });
    const window: z.ui_real.WindowHandle = u.window("GPU times", .{}) orelse return;
    defer window.close();
    if (!times.has_report) {
        u.text("measuring...", .{});
        return;
    }
    u.text("{d:.2} ms a frame", .{times.totalMilliseconds()});
    u.separator();
    for (rk.kernels, times.milliseconds, times.dispatches) |name, milliseconds, dispatches| {
        if (dispatches > 0) {
            u.text("{d:6.2} ms {d:4.0} x {s}", .{ milliseconds, dispatches, name });
        }
    }
}

/// What the bar holds: the drawer's button, the camera's, the toys' and the house's, and one line of text.
fn drawBar(
    f: *z.Frame,
    u: z.ui_real.Ui,
    s: *State,
    is_narrow: bool,
    compile_status: ?[]const u8,
) void {
    if (radioBtn(u, if (s.is_drawer_open) "Hide" else "Menu", s.is_drawer_open)) {
        s.is_drawer_open = !s.is_drawer_open;
    }
    u.sameLine(.{});
    if (u.button("Cam", .{})) {
        s.cam = cameraForViewport(s);
    }
    u.sameLine(.{});
    const is_with_toys: bool = s.scene == .toy_box;
    if (is_with_toys) {
        if (u.button("Tidy", .{})) {
            tidyToys(s);
        }
    } else if (u.button("Toys", .{})) {
        switchScene(f, s, .toy_box);
    }
    u.sameLine(.{});
    const is_in_house: bool = s.scene == .torchlit_house;
    if (is_in_house) {
        if (u.button("Above", .{})) {
            s.walk = .above(seenCamera(s), cameraView(s));
        }
    } else if (u.button("House", .{})) {
        switchScene(f, s, .torchlit_house);
    }
    u.sameLine(.{});

    u.alignTextToFramePadding();
    if (compile_status) |msg| {
        u.text("{s}", .{msg});
    } else if (is_with_toys and !s.has_lifted_a_toy) {
        const hint: []const u8 = if (is_narrow)
            "Drag a toy, throw it"
        else if (s.mobile_rt_mode)
            "Drag a toy, throw it. Two fingers: nearer, farther."
        else
            "Drag a toy to lift it, let go to throw it. Wheel: nearer, farther.";
        u.text("{s}", .{hint});
    } else if (is_in_house and !s.has_touched_a_torch) {
        const hint: []const u8 = if (is_narrow)
            "Touch a torch"
        else
            "Touch a torch: it goes out. Touch another place: go there.";
        u.text("{s}", .{hint});
    } else if (s.envelope == .realtime) {
        const pictures_per_second: f32 = 1.0 / @max(s.picture_time, 1.0e-3);
        u.text("{d}x{d} | {d:.0} fps | {d} spp", .{
            s.shown.width,
            s.shown.height,
            pictures_per_second,
            s.sample_count,
        });
    } else {
        u.text("{d}x{d} | {d} of {d} spp", .{
            s.shown.width,
            s.shown.height,
            s.sample_count,
            s.envelope.targetSpp(),
        });
    }
}

fn update(f: *z.Frame, s: *State) void {
    const vw: f32 = f.window.widthf();
    const vh: f32 = f.window.heightf();
    s.window = Rectangle.init(0.0, 0.0, vw, vh);
    const is_narrow: bool = z.ui_real.Ui.isNarrow(vw);
    const is_upright: bool = vh > vw;
    const is_compact_ui: bool = isCompactWindow(s.window);

    // A phone's browser gets less to do from its first frame on, and keeps that when the phone is turned; the camera
    // steps back or closer with each turn.
    const is_new_phone: bool = z.host.is_browser and is_compact_ui and !s.mobile_rt_mode;
    if (is_new_phone) {
        s.mobile_rt_mode = true;
        s.max_bounces = usualBounces(s);
        askForPixels(s);
    }
    const is_turned: bool = s.mobile_rt_mode and s.mobile_last_upright != is_upright;
    if (is_new_phone or is_turned) {
        s.mobile_last_upright = is_upright;
        s.cam = cameraForViewport(s);
    }

    const u: z.ui_real.Ui = s.ui_host.begin(f);
    if (!u.wantCaptureKeyboard()) {
        handleHotkeys(f, s);
    }
    if (s.scene == .torchlit_house) {
        moveHouseCamera(f, s, cameraView(s), u.wantCaptureMouse());
    } else {
        const is_holding_a_toy: bool = stepHand(f, s, cameraView(s), u.wantCaptureMouse());
        _ = s.cam.update(f, u.wantCaptureMouse() or is_holding_a_toy, orbit_opts);
    }
    if (s.toy_box) |*box| {
        box.wait(f.time.raw_delta_time);
    }
    s.time_since_picture += f.time.raw_delta_time;

    // Poll lazy Dragon fetch, user-dropped `.obj`/`.glb`/`.stl` meshes, and async GPU readbacks.
    pollDragonFetch(f, s);
    pollUploadedMeshes(s);
    pollPngExport(s);
    followPixelCount(f, s);

    if (s.stats_request) |*req| {
        s.gpu_wait_ms += f.time.raw_delta_time * 1000.0;
        if (req.collect(&s.last_stats)) {
            s.last_gpu_ms = s.gpu_wait_ms;
            s.gpu_wait_ms = 0.0;
            s.stats_request = null;
        }
    }
    if (s.parity_probe) |*probe| {
        var gpu_strip: [parity_probe_width]Vec = undefined;
        if (probe.request.collect(&gpu_strip)) {
            const max_diff: u32 = evaluateGpuCpuParity(&s.pipe, probe.*, &gpu_strip);
            s.parity_max_diff = max_diff;
            s.parity_ok = max_diff <= 2;
            s.parity_checked = true;
            s.parity_probe = null;
            log.info("GPU<->CPU parity: {s} (diff {d}/255)", .{ if (s.parity_ok) "PASS" else "FAIL", max_diff });
        }
    }

    // If toggling from GPU back to CPU twin after animated GPU refit, sync CPU tree bounds once.
    if (s.last_trace_key) |prev| {
        if (prev.use_gpu and !s.use_gpu and s.anim_phase != 0.0) {
            syncCpuTreesToCurrentAnim(s);
            uploadActiveTree(s, false) catch |err| {
                log.err("zimr_raytracer_v2: CPU refit sync failed: {s}", .{@errorName(err)});
            };
        }
    }

    s.pipe.backend = if (s.use_gpu) .gpu else .cpu;

    // Another scene or setting starts the picture over at once, a phone's half-traced one too; a camera that moved
    // does so when the next picture begins (`followCamera`). Exposure and Denoise only affect `tonemapDisplay`, so
    // adjusting them keeps accumulated samples.
    const current_key: TraceKey = .{
        .scene = s.scene,
        .envelope = s.envelope,
        .integrator_mode = s.integrator_mode,
        .max_bounces = s.max_bounces,
        .node_format = s.node_format,
        .build_quality = s.build_quality,
        .robust_mode = s.robust_mode,
        .debug_view = s.debug_view,
        .enable_shadows = s.enable_shadows,
        .backface_cull = s.backface_cull,
        .use_smooth_normals = s.use_smooth_normals,
        .enable_dof = s.enable_dof,
        .use_gpu = s.use_gpu,
        .heatmap_scale = s.heatmap_scale,
        .custom_mat = s.custom_mat_preset,
        .bunny_mat = s.bunny_mat_preset,
        .has_near_lists = s.has_near_lists,
    };
    const key_changed: bool = if (s.last_trace_key) |prev| !prev.eql(current_key) else true;
    if (key_changed) {
        resetAccumulation(s);
        s.mobile_pixels.startOver();
        s.last_trace_key = current_key;
    }

    // Sequential asynchronous shader preparation: compile ONE compact Wavefront stage at
    // a time off the main thread so phones stay responsive with fast first-frame startup.
    const is_path_mode: bool = s.debug_view == rk.debug_shaded and s.integrator_mode == rk.integrator_path_trace;
    const need_shadows: bool = s.enable_shadows and s.debug_view == rk.debug_shaded;
    const need_denoise: bool = s.enable_denoise and s.debug_view == rk.debug_shaded and s.scene != .sky_diagnostic;
    const compile_status: ?[]const u8 = if (s.use_gpu)
        prepareActiveWavefront(&s.pipe, s.scene, s.node_format, is_path_mode, need_shadows, need_denoise)
    else
        null;

    // Strict 1-submission-in-flight pacing on browsers: while the previous dispatch's
    // stats readback is pending, keep redrawing the last image + 60 fps UI without
    // flooding the mobile GPU command queue.
    const gpu_busy: bool = s.use_gpu and z.host.is_browser and (s.stats_request != null);
    if (compile_status == null and !gpu_busy) {
        s.frame_index +%= 1;
        const next: Picture = nextPicture(f, s);
        if (s.envelope != .realtime) {
            traceStill(s, next, f.time.raw_delta_time, is_path_mode, need_denoise);
        } else if (s.mobile_rt_mode) {
            tracePhoneTile(s, next, is_path_mode, need_denoise);
        } else {
            traceFrame(s, next, is_path_mode);
        }
        s.last_exposure = s.exposure;
        s.last_denoise = s.enable_denoise;
        if (s.kernel_times.is_on and s.use_gpu) {
            stepKernelTimes(s);
        }
    }

    if (!s.use_gpu) {
        if (s.pipe.readLatest(.stats)) |stats_slice| {
            @memcpy(&s.last_stats, stats_slice[0..rk.stats_word_count]);
        }
        if (s.pipe.readLatest(.display)) |display_slice| {
            s.draw_image.uploadPixels(sliceAsBytes(display_slice[0..s.shown.pixelCount()]));
        }
    }

    z.clearViewport(f, z.colors.slate_900);
    s.draw_image.draw(f.gl, s.shown.width, s.shown.height, .{
        .area = s.shown.place.areaOnWindow(),
        .is_smooth = s.is_smooth,
    });

    var drew_picker: bool = false;
    var drew_save: bool = false;

    if (hasBar(s)) {
        // Mobile / compact layout (both portrait AND landscape phones): compact top
        // status pill + viewport-clamped scrollable drawer so the ray-traced viewport
        // stays unobstructed and touch-orbitable, and every control is reachable via
        // the vertical scrollbar in any orientation. The room of the toys has it on every
        // screen: all of the room is there to throw them in.
        const bar_place: Rectangle = panels.barPlace(s.window);
        u.setNextWindowPos(bar_place.pos(), .{});
        u.setNextWindowSize(.{ bar_place.width, bar_place.height }, .{});
        if (u.window("##rt_mobile_bar", .{
            .flags = .{
                .no_title_bar = true,
                .no_resize = true,
                .no_move = true,
                .no_scrollbar = true,
            },
        })) |bar| {
            defer bar.close();
            drawBar(f, u, s, is_narrow, compile_status);
        }
        if (s.is_drawer_open) {
            const drawer: Rectangle = panels.drawerPlace(s.window);
            u.setNextWindowPos(drawer.pos(), .{});
            u.setNextWindowSize(.{ drawer.width, drawer.height }, .{});
            u.setNextWindowSizeConstraints(.{ 180.0, 120.0 }, .{ drawer.width, drawer.height });
            if (u.window("Controls (BVTree + Path Tracer)", .{
                .flags = .{ .no_move = true, .no_resize = true },
            })) |drawer_window| {
                defer drawer_window.close();
                drawPanelContents(f, u, s, is_compact_ui, compile_status, &drew_picker, &drew_save);
            }
        }
    } else {
        const max_win_w: f32 = @max(vw - 12.0, 280.0);
        const max_win_h: f32 = @max(vh - 6.0, 180.0);
        u.setNextWindowPos(.{ 6, 3 }, .{ .once = true });
        u.setNextWindowSize(.{ @min(462.0, max_win_w), @min(564.0, max_win_h) }, .{ .once = true });
        u.setNextWindowSizeConstraints(.{ 280.0, 180.0 }, .{ max_win_w, max_win_h });
        if (u.window("zimr_raytracer_v2 (BVTree + Path Tracer)", .{})) |win| {
            defer win.close();
            drawPanelContents(f, u, s, is_compact_ui, compile_status, &drew_picker, &drew_save);
        }
    }
    if (s.kernel_times.is_on) {
        drawKernelTimes(u, &s.kernel_times, vw);
    }
    if (!drew_picker) {
        z.userfile.hidePicker();
    }
    if (!drew_save) {
        z.userfile.hideSave();
    }
    s.ui_host.render(f);
    z.endDrawing(f.gl);
}

/// Descriptor-only app: runs standalone (web / native / headless) and inside the launcher.
pub const app: z.AppSpec(State) = .{
    .config = .{
        .window = .{
            .title = "zimr - Raytracer v2 (BVTree + Path Tracer)",
            .width = 960,
            .height = 540,
            .scale_mode = .responsive,
        },
    },
    .init = initState,
    .memory = .managed,
    .deinit = deinit,
    .update = update,
};
