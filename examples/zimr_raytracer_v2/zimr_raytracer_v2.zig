//! examples/zimr_raytracer_v2/zimr_raytracer_v2.zig - Pure-Zig Embree-class
//! GPU compute ray tracer with runtime A/B switching across BVH formats
//! (`BVH2` vs `QBVH8`), build qualities (`LOW` Morton, `MEDIUM` SAH, `HIGH`
//! spatial splits), live animated `REFIT`, and triangle intersectors.
//!
//! Vertical slice:
//!   - `bvh.zig` builds `LOW` (Morton + radix + SAH rotations), `MEDIUM`
//!     (adaptive 32-bin SAH), and `HIGH` (16-bin spatial splits + presplits)
//!     trees in both 32-byte `BVH2` and 96-byte `QBVH8`, plus zero-stack `REFIT`.
//!   - `rt_kernels.zig` compiles once to WebGPU WGSL, native Vulkan SPIR-V, and
//!     the CPU twin (`z.Compute(rk)`), executing `renderBvh2` / `renderQbvh8` + `tonemapDisplay`.
//!   - Zero-copy fullscreen display via `z.DrawComputeImage` reading `b_display`
//!     directly on the GPU (no full-frame CPU readback).
//!   - Non-blocking async range readbacks (`Pipe.RangeRequest`) report live GPU
//!     traversal metrics and verify real GPU <-> CPU pixel parity.

const std = @import("std");
const Allocator = std.mem.Allocator;
const log = std.log;
const sliceAsBytes = std.mem.sliceAsBytes;
const z = @import("zimr");
const zm = @import("zm");
const bvh = @import("bvh.zig");
const rk = @import("rt_kernels.zig");

const Camera3D = zm.Camera3D;
const RayCamera = zm.RayCamera;
const Vec = zm.Vec;
const splat = zm.splat;
const vec = zm.vec;
const _f32 = zm._f32;
const _u32 = zm._u32;

const atkinson_mono_ttf = @embedFile("atkinson_mono_ttf");

/// Compiled GPU kernel blobs (WGSL on WebGPU, SPIR-V on native Vulkan), derived
/// directly from `rk.kernels` so host and shader lists cannot drift apart.
const Pipe = z.Compute(rk);
const kernel_specs: [rk.kernels.len]Pipe.KernelWgsl = blk: {
    var specs: [rk.kernels.len]Pipe.KernelWgsl = undefined;
    for (rk.kernels, 0..) |name, i| {
        specs[i] = .{ .name = name, .wgsl = @embedFile(name ++ "_wgsl") };
    }
    break :blk specs;
};

const default_render_w: u32 = 640;
const default_render_h: u32 = 360;
const cpu_preview_max_w: u32 = 240;
const cpu_preview_max_h: u32 = 135;
const parity_probe_width: u32 = 64;

const orbit_opts: z.OrbitOptions = .{
    .orbit_sensitivity = 0.006,
    .min_distance = 1.0,
    .max_distance = 25.0,
    .min_pitch = -0.75,
    .max_pitch = 1.45,
    .fovy_deg = 45.0,
};

/// Selectable scenes built procedurally in pure Zig (zero external assets).
pub const SceneId = enum(u32) {
    cornell_box = 0,
    crack_stress_grid = 1,
    diagonal_slats = 2,
    sky_diagnostic = 3,
};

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
    node_format: bvh.NodeFormat,
    build_quality: bvh.BuildQuality,
    robust_mode: bvh.RobustMode,
    debug_view: u32,
    enable_shadows: bool,
    backface_cull: bool,
    use_gpu: bool,
    heatmap_scale: f32,

    fn eql(a: TraceKey, b: TraceKey) bool {
        return a.scene == b.scene and
            a.node_format == b.node_format and
            a.build_quality == b.build_quality and
            a.robust_mode == b.robust_mode and
            a.debug_view == b.debug_view and
            a.enable_shadows == b.enable_shadows and
            a.backface_cull == b.backface_cull and
            a.use_gpu == b.use_gpu and
            a.heatmap_scale == b.heatmap_scale;
    }
};

/// Pending async GPU <-> CPU pixel parity check across a center-row probe strip.
const ParityProbe = struct {
    request: Pipe.RangeRequest(.display),
    params: rk.Params,
    probe_x: u32,
    probe_y: u32,
};

const State = struct {
    gpa: Allocator,
    font: z.Font,
    ui_host: z.UiHost,
    pipe: Pipe,
    draw_image: z.DrawComputeImage,
    cam: z.OrbitCamera = .init(vec(0.0, 1.0, 0.0), 3.55),

    scene: SceneId = .cornell_box,
    node_format: bvh.NodeFormat = .qbvh8,
    build_quality: bvh.BuildQuality = .medium,
    bvh2_tree: ?bvh.Bvh2 = null,
    qbvh8_tree: ?bvh.Qbvh8 = null,
    grid_mesh: ?bvh.DisplacedGrid = null,
    refit_scratch: ?[]bvh.Bounds3 = null,
    bvh2_stats: bvh.BuildStats = .{},
    qbvh8_stats: bvh.BuildStats = .{},
    uploaded_node_count: u32 = 0,

    animate_refit: bool = false,
    anim_phase: f32 = 0.0,

    render_w: u32 = default_render_w,
    render_h: u32 = default_render_h,
    use_gpu: bool = true,
    robust_mode: bvh.RobustMode = .robust_pluecker,
    debug_view: u32 = rk.debug_shaded,
    enable_shadows: bool = true,
    backface_cull: bool = false,
    exposure: f32 = 1.0,
    heatmap_scale: f32 = 24.0,

    frame_index: u32 = 0,
    sample_count: u32 = 0,
    cpu_self_check_ok: bool = false,

    stats_request: ?Pipe.RangeRequest(.stats) = null,
    last_stats: [rk.stats_word_count]u32 = @splat(0),

    parity_probe: ?ParityProbe = null,
    parity_checked: bool = false,
    parity_ok: bool = false,
    parity_max_diff: u32 = 0,

    last_pose: ?CameraPose = null,
    last_trace_key: ?TraceKey = null,
};

fn defaultCameraForScene(scene: SceneId) z.OrbitCamera {
    return switch (scene) {
        .cornell_box => blk: {
            var cam: z.OrbitCamera = .init(vec(0.0, 1.0, 0.0), 3.55);
            cam.yaw = 0.0;
            cam.pitch = 0.02;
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
        .sky_diagnostic => blk: {
            var cam: z.OrbitCamera = .init(vec(0.0, 0.6, 0.0), 4.5);
            cam.yaw = 0.0;
            cam.pitch = 0.22;
            break :blk cam;
        },
    };
}

fn defaultHeatmapScaleForScene(scene: SceneId) f32 {
    return switch (scene) {
        .cornell_box => 24.0,
        .crack_stress_grid => 56.0,
        .diagonal_slats => 40.0,
        .sky_diagnostic => 32.0,
    };
}

/// Upload a slice to BOTH `.gpu` and `.cpu` storage so toggling backends or
/// running CPU parity probes immediately sees the exact same scene buffers.
fn uploadBothBackends(
    pipe: *Pipe,
    comptime field: Pipe.Field,
    data: []const Pipe.ElemOf(field),
) void {
    if (data.len == 0) {
        return;
    }
    const saved: @TypeOf(pipe.backend) = pipe.backend;
    pipe.backend = .gpu;
    pipe.uploadAt(field, 0, data);
    pipe.backend = .cpu;
    pipe.uploadAt(field, 0, data);
    pipe.backend = saved;
}

/// Pack and upload whichever BVH format (`BVH2` or `QBVH8`) is currently active
/// to BOTH `.gpu` and `.cpu` buffers so runtime A/B switching is instantaneous.
fn uploadActiveTree(s: *State, reset_parity: bool) Allocator.Error!void {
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

    if (s.scene == .sky_diagnostic) {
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
            uploadBothBackends(&s.pipe, .nodes, node_words);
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
            uploadBothBackends(&s.pipe, .nodes, node_words);
            uploadBothBackends(&s.pipe, .prims, prim_words);
            uploadBothBackends(&s.pipe, .prim_meta, meta_words);
            s.uploaded_node_count = _u32(tree.nodes.len);
        },
    }
}

fn freeSceneTrees(s: *State) void {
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
    if (s.refit_scratch) |old_buf| {
        s.gpa.free(old_buf);
        s.refit_scratch = null;
    }
}

/// Build the chosen procedural scene, construct both its `BVH2` and `QBVH8` trees
/// at the active `build_quality` (`LOW`, `MEDIUM`, or `HIGH`), and upload the active tree.
fn loadScene(s: *State, scene: SceneId, reset_camera: bool) !void {
    freeSceneTrees(s);
    if (s.parity_probe) |*probe| {
        probe.request.discard();
        s.parity_probe = null;
    }

    s.scene = scene;
    if (reset_camera) {
        s.cam = defaultCameraForScene(scene);
        s.heatmap_scale = defaultHeatmapScaleForScene(scene);
        s.anim_phase = 0.0;
    }
    s.uploaded_node_count = 0;
    s.bvh2_stats = .{};
    s.qbvh8_stats = .{};
    s.parity_checked = false;
    s.parity_ok = false;
    s.parity_max_diff = 0;
    s.last_pose = null;
    s.last_trace_key = null;

    if (scene == .sky_diagnostic) {
        return;
    }

    const cfg: bvh.BuildConfig = .{ .quality = s.build_quality };
    var mat_table: [6 * rk.material_vec4s]Vec = @splat(vec(0.0, 0.0, 0.0));
    var bvh2_tree: bvh.Bvh2 = undefined;
    var qbvh8_tree: bvh.Qbvh8 = undefined;

    if (scene == .cornell_box) {
        const tris: []bvh.Triangle = try bvh.buildCornellBoxMesh(s.gpa);
        defer s.gpa.free(tris);
        bvh2_tree = try bvh.buildBvh2(s.gpa, tris, cfg);
        errdefer bvh2_tree.deinit(s.gpa);
        qbvh8_tree = try bvh.buildQbvh8(s.gpa, tris, cfg);

        const cornell_mats = [_]rk.Material{
            .{ .albedo = vec(0.78, 0.77, 0.74) }, // 0: white matte walls / floor / ceiling
            .{ .albedo = vec(0.72, 0.14, 0.12) }, // 1: red left wall
            .{ .albedo = vec(0.14, 0.62, 0.18) }, // 2: green right wall
            .{ .kind = rk.material_emissive, .emission = vec(10.0, 9.2, 7.6) }, // 3: ceiling light
            .{ .albedo = vec(0.82, 0.80, 0.76) }, // 4: tall block
            .{ .albedo = vec(0.76, 0.78, 0.82) }, // 5: short block
        };
        for (cornell_mats, 0..) |mat, mat_idx| {
            const packed_mat: [rk.material_vec4s]Vec = mat.pack();
            const base: usize = mat_idx * rk.material_vec4s;
            @memcpy(mat_table[base .. base + rk.material_vec4s], &packed_mat);
        }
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
        s.grid_mesh = grid;
        s.refit_scratch = scratch_bounds;

        const grid_mat: [rk.material_vec4s]Vec = (rk.Material{
            .albedo = vec(0.18, 0.28, 0.42),
        }).pack();
        @memcpy(mat_table[0..rk.material_vec4s], &grid_mat);
    } else {
        const slats: []bvh.Triangle = try bvh.buildDiagonalSlatsMesh(s.gpa);
        defer s.gpa.free(slats);
        bvh2_tree = try bvh.buildBvh2(s.gpa, slats, cfg);
        errdefer bvh2_tree.deinit(s.gpa);
        qbvh8_tree = try bvh.buildQbvh8(s.gpa, slats, cfg);

        const slat_mats = [_]rk.Material{
            .{ .albedo = vec(0.70, 0.72, 0.76) },
            .{ .albedo = vec(0.84, 0.34, 0.20) }, // 1: dense coral cubes
            .{ .albedo = vec(0.20, 0.62, 0.45) },
            .{ .albedo = vec(0.95, 0.85, 0.55) },
            .{ .albedo = vec(0.24, 0.52, 0.78) }, // 4: forward-rising steel-blue blades
            .{ .albedo = vec(0.86, 0.64, 0.24) }, // 5: backward-rising golden-amber blades
        };
        for (slat_mats, 0..) |mat, mat_idx| {
            const packed_mat: [rk.material_vec4s]Vec = mat.pack();
            const base: usize = mat_idx * rk.material_vec4s;
            @memcpy(mat_table[base .. base + rk.material_vec4s], &packed_mat);
        }
    }
    errdefer qbvh8_tree.deinit(s.gpa);

    uploadBothBackends(&s.pipe, .materials, &mat_table);
    s.bvh2_stats = bvh2_tree.stats;
    s.qbvh8_stats = qbvh8_tree.stats;
    s.bvh2_tree = bvh2_tree;
    s.qbvh8_tree = qbvh8_tree;

    try uploadActiveTree(s, true);
}

/// Build the compute `Params` for the current camera pose, scene, and controls.
/// `Camera3D.rayBasis()` uses bottom-left origin (`v = 0` bottom, `pdv` up),
/// whereas `b_display` and `DrawComputeImage` store rows top-to-bottom
/// (`pixel_y = 0` at the top of the screen, matching PNG layout). Convert once
/// here so `viewport_top_left` is pixel `(0, 0)` and `pixel_step_down` steps
/// downward by one row.
pub fn buildParams(
    cam: z.OrbitCamera,
    width: u32,
    height: u32,
    frame_index: u32,
    sample_count: u32,
    exposure: f32,
    scene: SceneId,
    node_format: bvh.NodeFormat,
    node_count: u32,
    robust_mode: bvh.RobustMode,
    debug_view: u32,
    enable_shadows: bool,
    backface_cull: bool,
    heatmap_scale: f32,
) rk.Params {
    const cam3d: Camera3D = .{
        .position = cam.eye(),
        .target = cam.target,
        .fovy_deg = orbit_opts.fovy_deg,
    };
    const ray_cam: RayCamera = cam3d.rayBasis(_f32(width), _f32(height));
    const viewport_top_left: Vec = ray_cam.px00 + ray_cam.pdv * splat(_f32(height - 1));
    const step_down: Vec = -ray_cam.pdv;
    const is_cornell: bool = scene == .cornell_box;
    return .{
        .cam_origin_x = ray_cam.origin[0],
        .cam_origin_y = ray_cam.origin[1],
        .cam_origin_z = ray_cam.origin[2],
        .exposure = exposure,
        .viewport_top_left_x = viewport_top_left[0],
        .viewport_top_left_y = viewport_top_left[1],
        .viewport_top_left_z = viewport_top_left[2],
        .heatmap_scale = heatmap_scale,
        .pixel_step_right_x = ray_cam.pdu[0],
        .pixel_step_right_y = ray_cam.pdu[1],
        .pixel_step_right_z = ray_cam.pdu[2],
        .sun_dir_x = 0.72,
        .pixel_step_down_x = step_down[0],
        .pixel_step_down_y = step_down[1],
        .pixel_step_down_z = step_down[2],
        .sun_dir_y = 0.48,
        .width = width,
        .height = height,
        .tile_x = 0,
        .tile_y = 0,
        .tile_width = width,
        .tile_height = height,
        .frame_index = frame_index,
        .sample_count = sample_count,
        .robust_mode = @backingInt(robust_mode),
        .node_format = @backingInt(node_format),
        .debug_view = debug_view,
        .use_backface_cull = if (backface_cull) 1 else 0,
        .sun_dir_z = 0.50,
        .light_pos_x = 0.0,
        .light_pos_y = 1.90,
        .light_pos_z = 0.0,
        .light_intensity = 6.2,
        .node_count = node_count,
        .light_kind = if (is_cornell) rk.light_indoor_point else rk.light_directional_sky,
        .enable_shadows = if (enable_shadows) 1 else 0,
    };
}

/// Run `renderTestPattern` + `tonemapDisplay` on the CPU twin over an 8x8 probe
/// to verify sky-on-top orientation, opaque alpha, zero NaN guards, and counters.
pub fn runCpuSelfCheck(cam: z.OrbitCamera) bool {
    const probe_w: u32 = 8;
    const probe_h: u32 = 8;
    const probe_pixels: u32 = probe_w * probe_h;
    var cpu: Pipe = .initCpu();
    cpu.element_count = probe_pixels;
    const zero_stats: [rk.stats_word_count]u32 = @splat(0);
    cpu.upload(.stats, &zero_stats);
    cpu.params = buildParams(
        cam,
        probe_w,
        probe_h,
        0,
        1,
        1.0,
        .sky_diagnostic,
        .qbvh8,
        0,
        .robust_pluecker,
        rk.debug_shaded,
        true,
        false,
        32.0,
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

/// Compare a collected GPU center-row strip against running the exact same tiled
/// `Params` on the CPU twin, returning the maximum per-channel byte difference.
fn evaluateGpuCpuParity(probe: ParityProbe, gpu_pixels: []const u32) u32 {
    var cpu_params: rk.Params = probe.params;
    cpu_params.tile_x = probe.probe_x;
    cpu_params.tile_y = probe.probe_y;
    cpu_params.tile_width = parity_probe_width;
    cpu_params.tile_height = 1;
    cpu_params.sample_count = 1;

    const use_qbvh8: bool = cpu_params.node_format == @backingInt(bvh.NodeFormat.qbvh8);
    var cpu_id: u32 = 0;
    while (cpu_id < parity_probe_width) : (cpu_id += 1) {
        if (cpu_params.node_count > 0) {
            if (use_qbvh8) {
                rk.renderQbvh8(.{ .id = cpu_id, .params = cpu_params });
            } else {
                rk.renderBvh2(.{ .id = cpu_id, .params = cpu_params });
            }
        } else {
            rk.renderTestPattern(.{ .id = cpu_id, .params = cpu_params });
        }
        rk.tonemapDisplay(.{ .id = cpu_id, .params = cpu_params });
    }

    const row_base: usize = @as(usize, probe.probe_y) * @as(usize, probe.params.width) + @as(usize, probe.probe_x);
    var max_diff: u32 = 0;
    var i: usize = 0;
    while (i < parity_probe_width) : (i += 1) {
        const gpu_px: u32 = gpu_pixels[i];
        const cpu_px: u32 = rk.g.B.display[row_base + i];
        inline for ([_]u5{ 0, 8, 16, 24 }) |shift| {
            const g_ch: u32 = (gpu_px >> shift) & 0xFF;
            const c_ch: u32 = (cpu_px >> shift) & 0xFF;
            const ch_diff: u32 = if (g_ch >= c_ch) g_ch - c_ch else c_ch - g_ch;
            max_diff = @max(max_diff, ch_diff);
        }
    }
    return max_diff;
}

fn sceneLabel(scene: SceneId) [:0]const u8 {
    return switch (scene) {
        .cornell_box => "Cornell (36t)",
        .crack_stress_grid => "Grid (2,048t)",
        .diagonal_slats => "Slats (1,584t)",
        .sky_diagnostic => "Sky / Floor",
    };
}

fn buildQualityTag(quality: bvh.BuildQuality) [:0]const u8 {
    return switch (quality) {
        .low => "LOW",
        .medium => "MED",
        .high => "HIGH",
    };
}

fn robustModeTag(mode: bvh.RobustMode) [:0]const u8 {
    return switch (mode) {
        .fast_moeller => "Moller",
        .robust_pluecker => "Pluecker",
        .robust_woop => "Woop",
    };
}

fn deinit(gpa: Allocator, s: *State) void {
    if (s.stats_request) |*req| {
        req.discard();
    }
    if (s.parity_probe) |*probe| {
        probe.request.discard();
    }
    freeSceneTrees(s);
    s.draw_image.deinit();
    s.pipe.deinit();
    s.ui_host.deinit();
    z.unloadFont(gpa, s.font);
}

fn initState(gpa: Allocator, f: *z.Frame, s: *State) !void {
    const font: z.Font = try z.loadFont(f, gpa, atkinson_mono_ttf, 20);
    errdefer z.unloadFont(gpa, font);

    var ui_host: z.UiHost = .init(gpa, font);
    errdefer ui_host.deinit();

    const sky_cam: z.OrbitCamera = defaultCameraForScene(.sky_diagnostic);
    const cpu_ok: bool = runCpuSelfCheck(sky_cam);

    var pipe: Pipe = try .initGpu(
        gpa,
        f.gpu.device,
        f.gpu.queue,
        &kernel_specs,
    );
    errdefer pipe.deinit();

    const display_bytes: u64 = @sizeOf(@FieldType(rk.Buffers, "display"));
    const depth_format: z.wgpu.TextureFormat = f.gpu.depth_format orelse .undefined_;
    const draw_image: z.DrawComputeImage = try .init(
        f.gpu,
        gpa,
        f.gpu.device,
        f.gpu.queue,
        f.gpu.backbuffer_format,
        depth_format,
        .{ .handle = pipe.fieldBuffer(.display).?, .size = display_bytes },
    );

    s.* = .{
        .gpa = gpa,
        .font = font,
        .ui_host = ui_host,
        .pipe = pipe,
        .draw_image = draw_image,
        .cpu_self_check_ok = cpu_ok,
    };
    try loadScene(s, .cornell_box, true);
}

fn switchScene(s: *State, scene: SceneId) void {
    loadScene(s, scene, true) catch |err| {
        log.err("zimr_raytracer_v2: failed to load scene: {s}", .{@errorName(err)});
    };
}

fn switchNodeFormat(s: *State, format: bvh.NodeFormat) void {
    if (s.node_format == format) {
        return;
    }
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
    const key_f: KbK = .f;
    const key_q: KbK = .q;
    const key_v: KbK = .v;
    const key_r: KbK = .r;

    if (z.isKeyPressed(f.input, key_1)) {
        switchScene(s, .cornell_box);
    } else if (z.isKeyPressed(f.input, key_2)) {
        switchScene(s, .crack_stress_grid);
    } else if (z.isKeyPressed(f.input, key_3)) {
        switchScene(s, .diagonal_slats);
    } else if (z.isKeyPressed(f.input, key_4)) {
        switchScene(s, .sky_diagnostic);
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
    }
}

fn stepLiveRefit(s: *State) void {
    if (!s.animate_refit or s.scene != .crack_stress_grid) {
        return;
    }
    const grid: *bvh.DisplacedGrid = if (s.grid_mesh) |*g| g else return;
    s.anim_phase += 0.06;
    bvh.deformDisplacedGridMesh(grid, vec(0.0, 0.0, 0.0), 2.8, s.anim_phase);
    if (s.bvh2_tree) |*t2| {
        bvh.refitBvh2(t2, grid.tris);
    }
    if (s.qbvh8_tree) |*t8| {
        if (s.refit_scratch) |scratch| {
            bvh.refitQbvh8(t8, grid.tris, scratch);
        }
    }
    uploadActiveTree(s, false) catch |err| {
        log.err("zimr_raytracer_v2: live refit upload failed: {s}", .{@errorName(err)});
    };
    s.sample_count = 0;
}

fn update(f: *z.Frame, s: *State) void {
    const u: z.ui_real.Ui = s.ui_host.begin(f);
    if (!u.wantCaptureKeyboard()) {
        handleHotkeys(f, s);
    }
    _ = s.cam.update(f, u.wantCaptureMouse(), orbit_opts);

    // Poll any in-flight non-blocking async readbacks (stats + GPU/CPU parity).
    if (s.stats_request) |*req| {
        if (req.collect(&s.last_stats)) {
            s.stats_request = null;
        }
    }
    if (s.parity_probe) |*probe| {
        var gpu_strip: [parity_probe_width]u32 = undefined;
        if (probe.request.collect(&gpu_strip)) {
            const max_diff: u32 = evaluateGpuCpuParity(probe.*, &gpu_strip);
            s.parity_max_diff = max_diff;
            s.parity_ok = max_diff <= 2;
            s.parity_checked = true;
            s.parity_probe = null;
        }
    }

    // Live animated zero-rebuild REFIT on the displaced grid when enabled.
    stepLiveRefit(s);

    // Reset progressive accumulation on camera motion or trace-setting change.
    // Exposure only affects `tonemapDisplay`, so adjusting it keeps accumulated samples.
    const current_pose: CameraPose = .fromCamera(s.cam);
    const current_key: TraceKey = .{
        .scene = s.scene,
        .node_format = s.node_format,
        .build_quality = s.build_quality,
        .robust_mode = s.robust_mode,
        .debug_view = s.debug_view,
        .enable_shadows = s.enable_shadows,
        .backface_cull = s.backface_cull,
        .use_gpu = s.use_gpu,
        .heatmap_scale = s.heatmap_scale,
    };
    const pose_changed: bool = if (s.last_pose) |prev| !prev.eql(current_pose) else true;
    const key_changed: bool = if (s.last_trace_key) |prev| !prev.eql(current_key) else true;
    if (pose_changed or key_changed) {
        s.sample_count = 0;
        s.last_pose = current_pose;
        s.last_trace_key = current_key;
    }

    s.frame_index +%= 1;
    s.sample_count +%= 1;

    const active_w: u32 = if (s.use_gpu) s.render_w else @min(s.render_w, cpu_preview_max_w);
    const active_h: u32 = if (s.use_gpu) s.render_h else @min(s.render_h, cpu_preview_max_h);
    const active_pixels: u32 = active_w * active_h;

    s.pipe.backend = if (s.use_gpu) .gpu else .cpu;
    s.pipe.element_count = active_pixels;
    const zero_stats: [rk.stats_word_count]u32 = @splat(0);
    s.pipe.upload(.stats, &zero_stats);

    const params: rk.Params = buildParams(
        s.cam,
        active_w,
        active_h,
        s.frame_index,
        s.sample_count,
        s.exposure,
        s.scene,
        s.node_format,
        s.uploaded_node_count,
        s.robust_mode,
        s.debug_view,
        s.enable_shadows,
        s.backface_cull,
        s.heatmap_scale,
    );
    s.pipe.params = params;
    if (s.scene == .sky_diagnostic) {
        s.pipe.run("renderTestPattern", active_pixels);
    } else if (s.node_format == .qbvh8) {
        s.pipe.run("renderQbvh8", active_pixels);
    } else {
        s.pipe.run("renderBvh2", active_pixels);
    }
    s.pipe.run("tonemapDisplay", active_pixels);

    if (s.use_gpu) {
        if (s.stats_request == null) {
            s.stats_request = s.pipe.requestRange(s.gpa, .stats, 0, rk.stats_word_count) catch null;
        }
        // Automatically verify GPU <-> CPU pixel parity once per loaded scene / BVH config.
        const should_probe_parity: bool = !s.parity_checked and
            s.parity_probe == null and
            !s.animate_refit and
            s.sample_count == 1 and
            active_w >= parity_probe_width;
        if (should_probe_parity) {
            const probe_x: u32 = (active_w - parity_probe_width) / 2;
            const probe_y: u32 = active_h / 2;
            const probe_offset: u32 = probe_y * active_w + probe_x;
            if (s.pipe.requestRange(s.gpa, .display, probe_offset, parity_probe_width)) |req| {
                s.parity_probe = .{
                    .request = req,
                    .params = params,
                    .probe_x = probe_x,
                    .probe_y = probe_y,
                };
            } else |_| {}
        }
    } else {
        if (s.pipe.readLatest(.stats)) |stats_slice| {
            @memcpy(&s.last_stats, stats_slice[0..rk.stats_word_count]);
        }
        if (s.pipe.readLatest(.display)) |display_slice| {
            s.draw_image.uploadPixels(sliceAsBytes(display_slice[0..active_pixels]));
        }
    }

    z.clearViewport(f, z.colors.slate_900);
    s.draw_image.draw(f.gl, active_w, active_h);

    u.setNextWindowPos(.{ 10, 10 }, .{ .once = true });
    u.setNextWindowSize(.{ 420, 520 }, .{ .once = true });
    if (u.window("zimr_raytracer_v2 (Embree BVH)", .{})) |win| {
        defer win.close();
        u.text("{s} {d}x{d} | Spp {d} | {s}", .{
            if (rk.is_web_tier) "WebGPU" else "Native",
            active_w,
            active_h,
            s.sample_count,
            sceneLabel(s.scene),
        });
        if (u.button("1:Cornell", .{})) {
            switchScene(s, .cornell_box);
        }
        u.sameLine(.{});
        if (u.button("2:Grid", .{})) {
            switchScene(s, .crack_stress_grid);
        }
        u.sameLine(.{});
        if (u.button("3:Slats", .{})) {
            switchScene(s, .diagonal_slats);
        }
        u.sameLine(.{});
        if (u.button("4:Sky", .{})) {
            switchScene(s, .sky_diagnostic);
        }

        u.separator();
        u.text("Tree[F]:", .{});
        u.sameLine(.{});
        if (u.button("BVH2", .{})) {
            switchNodeFormat(s, .bvh2);
        }
        u.sameLine(.{});
        if (u.button("QBVH8", .{})) {
            switchNodeFormat(s, .qbvh8);
        }
        u.sameLine(.{});
        u.text("[{s}]", .{if (s.node_format == .qbvh8) "QBVH8" else "BVH2"});

        u.text("Build[Q]:", .{});
        u.sameLine(.{});
        if (u.button("LOW", .{})) {
            switchBuildQuality(s, .low);
        }
        u.sameLine(.{});
        if (u.button("MED", .{})) {
            switchBuildQuality(s, .medium);
        }
        u.sameLine(.{});
        if (u.button("HIGH", .{})) {
            switchBuildQuality(s, .high);
        }
        u.sameLine(.{});
        u.text("[{s}]", .{buildQualityTag(s.build_quality)});

        u.text("Math[R]:", .{});
        u.sameLine(.{});
        if (u.button("Moller", .{})) {
            s.robust_mode = .fast_moeller;
        }
        u.sameLine(.{});
        if (u.button("Pluecker", .{})) {
            s.robust_mode = .robust_pluecker;
        }
        u.sameLine(.{});
        if (u.button("Woop", .{})) {
            s.robust_mode = .robust_woop;
        }
        u.sameLine(.{});
        u.text("[{s}]", .{robustModeTag(s.robust_mode)});

        u.separator();
        u.text("View[V]:", .{});
        u.sameLine(.{});
        if (u.button("Shaded", .{})) {
            s.debug_view = rk.debug_shaded;
        }
        u.sameLine(.{});
        if (u.button("Nodes", .{})) {
            s.debug_view = rk.debug_node_heatmap;
        }
        u.sameLine(.{});
        if (u.button("Tris", .{})) {
            s.debug_view = rk.debug_tri_heatmap;
        }
        if (u.button("Normal", .{})) {
            s.debug_view = rk.debug_normal;
        }
        u.sameLine(.{});
        if (u.button("Bary", .{})) {
            s.debug_view = rk.debug_barycentric;
        }
        u.sameLine(.{});
        if (u.button("Depth", .{})) {
            s.debug_view = rk.debug_depth;
        }
        u.sameLine(.{});
        if (u.button("PrimID", .{})) {
            s.debug_view = rk.debug_prim_id;
        }

        u.separator();
        _ = u.checkbox("Shadows", &s.enable_shadows);
        u.sameLine(.{});
        _ = u.checkbox("Cull", &s.backface_cull);
        u.sameLine(.{});
        _ = u.checkbox("Anim REFIT", &s.animate_refit);
        _ = u.checkbox("GPU compute", &s.use_gpu);
        u.sameLine(.{});
        if (u.button("Reset cam", .{})) {
            s.cam = defaultCameraForScene(s.scene);
        }
        _ = u.slider("Exposure", &s.exposure, .{ .min = 0.25, .max = 3.0, .fmt = "{d:.2}" });
        _ = u.slider("Heatmap", &s.heatmap_scale, .{ .min = 4.0, .max = 128.0, .fmt = "{d:.0}" });

        u.separator();
        const total_rays: u32 = s.last_stats[rk.stat_rays] + s.last_stats[rk.stat_shadow_rays];
        const ray_denom: f32 = if (total_rays > 0) _f32(total_rays) else 1.0;
        const avg_nodes: f32 = _f32(s.last_stats[rk.stat_node_steps]) / ray_denom;
        const avg_tris: f32 = _f32(s.last_stats[rk.stat_tri_tests]) / ray_denom;
        const active_stats: bvh.BuildStats = if (s.node_format == .qbvh8) s.qbvh8_stats else s.bvh2_stats;
        const active_kb: f32 = _f32(active_stats.bvh_bytes) / 1024.0;
        const bvh2_kb: f32 = _f32(s.bvh2_stats.bvh_bytes) / 1024.0;
        const qbvh8_kb: f32 = _f32(s.qbvh8_stats.bvh_bytes) / 1024.0;
        u.text("Tree: {d}n {d:.1}KB d{d} SAH {d:.1} {d:.2}x", .{
            active_stats.node_count,
            active_kb,
            active_stats.max_depth,
            active_stats.sah_cost,
            active_stats.duplication_factor,
        });
        u.text("BVH2 {d}n/{d:.1}KB vs QBVH8 {d}n/{d:.1}KB", .{
            s.bvh2_stats.node_count,
            bvh2_kb,
            s.qbvh8_stats.node_count,
            qbvh8_kb,
        });
        u.text("Trace: {d:.1} nodes/ray, {d:.1} tris/ray", .{ avg_nodes, avg_tris });
        u.text("Overflows: {d}  NaN guards: {d}", .{
            s.last_stats[rk.stat_stack_overflows],
            s.last_stats[rk.stat_nan_guards],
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
    s.ui_host.render(f);
    z.endDrawing(f.gl);
}

/// Descriptor-only app: runs standalone (web / native / headless) and inside the launcher.
pub const app: z.AppSpec(State) = .{
    .config = .{
        .window = .{
            .title = "zimr - Raytracer v2 (Embree BVH)",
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
