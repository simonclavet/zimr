//! src/raytracer.zig - Reusable host driver for `zimr`'s pure-Zig Embree-class
//! GPU compute path tracer (`src/bvtree.zig` + `src/gpu/rt_kernels.zig`).
//!
//! Modelled directly on `src/robotgpu_host.zig`: any `zimr` application that
//! declares `.compute_kernels = &.{.{ .basename = "rt_kernels",
//! .source_path = "src/gpu/rt_kernels.zig", .wants_bvtree = true,
//! .host = .{ .import_name = "raytracer", .source = "src/raytracer.zig" }, ... }}`
//! imports this module as `@import("raytracer")` and gets:
//!   - Embedded WebGPU WGSL + native Vulkan SPIR-V kernel table (`kernel_specs`)
//!   - Unified `z.pbr3d.Material` -> path-tracer BSDF bridge (`fromPbrMaterial`)
//!   - `z.Mesh` & `.obj`/`.glb`/`.stl` geometry loaders (`meshTriangles`, `loadExternalTriangles`)
//!   - Three render envelopes (`RenderEnvelope`: `.realtime`, `.offline_video`, `.hero_still`)
//!   - Two-branch GPU bottom-up `BVH2` & `QBVH8` refit (`dispatchGpuBvh2Refit`,
//!     `dispatchGpuQbvh8Refit`: single-batch Vulkan `Pipe.runPushed` natively,
//!     portable uniform-buffer loop on WebGPU)
//!   - Parallel GPU scene AABB reduction (`dispatchBoundsAtomic` via `atomicMin`/`atomicMax`)
//!   - Non-blocking pure-Zig PNG export (`PngExporter`) and GPU <-> CPU parity check

const std = @import("std");
const Allocator = std.mem.Allocator;
const ArrayList = std.ArrayList;
const bufPrint = std.fmt.bufPrint;
const endsWith = std.mem.endsWith;
const eql = std.mem.eql;
const sliceAsBytes = std.mem.sliceAsBytes;

const z = @import("zimr");
const zm = @import("zm");
pub const bvtree = @import("bvtree");
pub const rk = @import("rt_kernels");
/// Where a picture lies on the window, its rays and its tiles.
pub const view = @import("raytracer_view.zig");
/// A game's world: its meshes, materials and entities, and what a ray meets among them.
pub const rt_world = @import("raytracer_world.zig");

const Camera3D = zm.Camera3D;
const Mat = zm.Mat;
const Vec = zm.Vec;
const assert = zm.assert;
const clamp = zm.clamp;
const composeN = zm.composeN;
const cross = zm.cross;
const dot3 = zm.dot3;
const matFromQuat = zm.matFromQuat;
const matIdentity = zm.identity;
const mulMat = zm.mulMat;
const mulMatVec = zm.mulMatVec;
const normalize3 = zm.normalize3;
const orderedU32ToFloat = zm.orderedU32ToFloat;
const scaling = zm.scaling;
const splat = zm.splat;
const translation = zm.translation;
const vec = zm.vec;
const vec4 = zm.vec4;
const _f32 = zm._f32;
const _u32 = zm._u32;

/// Compute pipe driving `src/gpu/rt_kernels.zig` on GPU (WebGPU or Vulkan) or CPU twin.
pub const Pipe = z.Compute(rk);

/// Plain material descriptor matching `rk.Material` (7 `Vec`s in GPU `materials` buffer).
pub const Material = rk.Material;
pub const RtWorld = rt_world.RtWorld;

/// Comptime-built shader table (`@embedFile(name ++ "_wgsl")`) for every active entry of
/// `rt_kernels`: 15 portable Wavefront + SVGF denoiser + utility WGSL entries on WebGPU,
/// plus native-only `refitBvh2LevelPushed` and `refitQbvh8LevelPushed` SPIR-V on desktop.
pub const kernel_specs: [rk.kernels.len]Pipe.KernelWgsl = blk: {
    var out: [rk.kernels.len]Pipe.KernelWgsl = undefined;
    for (rk.kernels, 0..) |name, idx| {
        out[idx] = .{ .name = name, .wgsl = @embedFile(name ++ "_wgsl") };
    }
    break :blk out;
};

/// The lengths `layout` gives the pipe's fields.
fn fieldLengths(layout: rk.GpuArenaLayout) Pipe.FieldLengths {
    return .{
        .nodes = layout.nodes,
        .prims = layout.prims,
        .prim_meta = layout.prim_meta,
        .instances = layout.instances,
        .materials = layout.materials,
        .accum = layout.accum,
        .display = layout.display,
        .stats = layout.stats,
    };
}

/// THE PATH TRACER'S PIPE ON A GPU, its buffers as long as `budget` asks (`Compute.initGpuSized`), its kernels compiled
/// when they are first needed (`prepareWavefrontKernels`). Every `Params` given to it must say where things lie in
/// them: `params.setLayout(.compute(budget))`.
pub fn initPipe(
    gpa: Allocator,
    dev: z.wgpu.DeviceHandle,
    queue: z.wgpu.QueueHandle,
    budget: rk.RenderBudget,
) !Pipe {
    if (!budget.fits(.largest)) {
        return error.BudgetTooLarge;
    }
    return .initGpuSized(gpa, dev, queue, &kernel_specs, fieldLengths(.compute(budget)));
}

/// GIVES THE PIPE THE BUFFERS `budget` ASKS FOR; nothing compiles again. The picture and the scene never share a
/// buffer: another picture size leaves the scene where it is, and another scene leaves the picture. What does change is
/// empty afterwards - a scene to upload again, a picture to start over - and an image that showed the display buffer
/// must be made again (`Compute.resize`). A budget refused leaves the pipe as it was.
pub fn resizePipe(pipe: *Pipe, budget: rk.RenderBudget) !void {
    if (!budget.fits(.largest)) {
        return error.BudgetTooLarge;
    }
    try pipe.resize(fieldLengths(.compute(budget)));
}

/// Which copies of the buffers get what is sent (`sendWorld`).
pub const Sides = enum {
    /// The one the pipe draws with (`Pipe.backend`).
    active,
    /// The processor's twin as well, which holds less: it can then draw the same picture, as a check.
    both,
};

/// GIVES THE PIPE WHAT IT LACKS OF A GAME WORLD, for a picture of at most `pixels` pixels: only what has changed, or
/// everything when the world has outgrown a buffer. Once a frame, after `world.refresh` and before the frame draws or
/// dispatches anything; `world.fillParams` then tells the kernels where things lie. A pipe that is new, or that showed
/// another world, has nothing of this one: `world.markAllUnsent` comes first. When the number of pixels has changed, an
/// image that showed the display buffer must be made again (`resizePipe`).
pub fn sendWorld(
    pipe: *Pipe,
    world: *RtWorld,
    pixels: u32,
    arena: Allocator,
    sides: Sides,
) !void {
    const budget: rk.RenderBudget = world.budget(pixels);
    if (sides == .both and !budget.fits(.twin)) {
        return error.BudgetTooLarge;
    }
    const lengths: Pipe.FieldLengths = fieldLengths(.compute(budget));
    var has_these_lengths: bool = true;
    inline for (comptime std.enums.values(Pipe.Field)) |field| {
        has_these_lengths = has_these_lengths and pipe.lengthOf(field) == @field(lengths, @tagName(field));
    }
    if (!has_these_lengths) {
        try resizePipe(pipe, budget);
    }
    const writes: []const rt_world.Write = try world.takeWrites(arena);
    const active_side: @TypeOf(pipe.backend) = pipe.backend;
    defer pipe.backend = active_side;
    for ([2]@TypeOf(pipe.backend){ .gpu, .cpu }) |side| {
        if (side != active_side and sides == .active) {
            continue;
        }
        pipe.backend = side;
        for (writes) |write| {
            switch (write) {
                inline else => |part, field| {
                    pipe.uploadAt(@field(Pipe.Field, @tagName(field)), part.offset, part.data);
                },
            }
        }
    }
}

/// Stops a dispatch over a whole picture whose planes would not fit the pipe's buffers: `params` was not given the
/// layout of the budget the pipe was last sized with (`rk.Params.setLayout`).
fn assertPictureFits(pipe: *const Pipe, params: *const rk.Params) void {
    const pixels: u32 = params.width * params.height;
    assert(pixels <= params.wf_vec_base and pixels <= params.wf_u32_base, @src());
    assert(params.wf_vec_base + pixels <= params.denoise_pong_base, @src());
    assert(params.denoise_pong_base + pixels <= pipe.lengthOf(.accum), @src());
    assert(params.gbuf_base + pixels * rk.gbuf_u32_stride <= pipe.lengthOf(.display), @src());
}

/// True on desktop Vulkan builds where `dispatchGpuBvh2Refit` / `dispatchGpuQbvh8Refit`
/// stream all bottom-up tree levels inside ONE `Pipe.beginBatch()` .. `Pipe.endBatch()`
/// using 16-byte Vulkan push constants (`Pipe.runPushed`); false on WebGPU.
pub fn usesNativePushRefit() bool {
    return !z.host.is_browser;
}

/// Three target rendering workflows sharing the exact same Wavefront compute pipeline:
///   - `.realtime`: interactive 60 fps progressive path tracing (auto-tiled Wavefront dispatch)
///   - `.offline_video`: ~1 s/frame TDR-safe tile-chunked render (32 spp, 6 bounces)
///   - `.hero_still`: high-spp TDR-safe tile-chunked still (256 spp, 8 bounces + auto PNG)
pub const RenderEnvelope = enum(u32) {
    realtime = 0,
    offline_video = 1,
    hero_still = 2,

    /// How many pixels its picture has. What the picture covers gives it its shape (`view.Picture.init`): these over a
    /// window of 16 to 9.
    pub fn pixels(self: RenderEnvelope) u32 {
        return switch (self) {
            .realtime => if (rk.is_web_tier) 640 * 360 else 800 * 450,
            .offline_video => if (rk.is_web_tier) 800 * 450 else 960 * 540,
            .hero_still => rk.max_pixels,
        };
    }

    pub fn defaultBounces(self: RenderEnvelope) u32 {
        return switch (self) {
            .realtime => 6,
            .offline_video => 6,
            .hero_still => 8,
        };
    }

    pub fn targetSpp(self: RenderEnvelope) u32 {
        return switch (self) {
            .realtime => 0,
            .offline_video => 32,
            .hero_still => 256,
        };
    }

    pub fn sppPerTile(self: RenderEnvelope) u32 {
        return switch (self) {
            .realtime => 1,
            .offline_video => 4,
            .hero_still => 4,
        };
    }

    pub fn label(self: RenderEnvelope) [:0]const u8 {
        return switch (self) {
            .realtime => "RT",
            .offline_video => "Video",
            .hero_still => "Still",
        };
    }
};

/// Decoded frame telemetry from `Buffers.stats` (all 16 atomic `u32` words),
/// including `k.atomicMax` worst-case single-ray traversal peaks and `k.atomicMin`/`Max`
/// scene bounds from `computeBoundsAtomic`.
pub const Telemetry = struct {
    rays: u32 = 0,
    node_steps: u32 = 0,
    tri_tests: u32 = 0,
    shadow_rays: u32 = 0,
    stack_overflows: u32 = 0,
    nan_guards: u32 = 0,
    hits: u32 = 0,
    max_node_steps: u32 = 0,
    max_tri_tests: u32 = 0,
    refit_nodes: u32 = 0,
    atomic_bounds: bvtree.Bounds3 = .empty,

    pub fn fromWords(words: [rk.stats_word_count]u32) Telemetry {
        const has_bounds: bool = words[rk.stat_bounds_min_x] <= words[rk.stat_bounds_max_x] and
            words[rk.stat_bounds_min_y] <= words[rk.stat_bounds_max_y] and
            words[rk.stat_bounds_min_z] <= words[rk.stat_bounds_max_z];
        const bounds: bvtree.Bounds3 = if (has_bounds) .{
            .lower = vec(
                orderedU32ToFloat(words[rk.stat_bounds_min_x]),
                orderedU32ToFloat(words[rk.stat_bounds_min_y]),
                orderedU32ToFloat(words[rk.stat_bounds_min_z]),
            ),
            .upper = vec(
                orderedU32ToFloat(words[rk.stat_bounds_max_x]),
                orderedU32ToFloat(words[rk.stat_bounds_max_y]),
                orderedU32ToFloat(words[rk.stat_bounds_max_z]),
            ),
        } else .empty;
        return .{
            .rays = words[rk.stat_rays],
            .node_steps = words[rk.stat_node_steps],
            .tri_tests = words[rk.stat_tri_tests],
            .shadow_rays = words[rk.stat_shadow_rays],
            .stack_overflows = words[rk.stat_stack_overflows],
            .nan_guards = words[rk.stat_nan_guards],
            .hits = words[rk.stat_hits],
            .max_node_steps = words[rk.stat_max_node_steps],
            .max_tri_tests = words[rk.stat_max_tri_tests],
            .refit_nodes = words[rk.stat_refit_nodes],
            .atomic_bounds = bounds,
        };
    }

    pub fn avgNodeSteps(self: Telemetry) f32 {
        const total_rays: u32 = self.rays + self.shadow_rays;
        return if (total_rays > 0) _f32(self.node_steps) / _f32(total_rays) else 0.0;
    }

    pub fn avgTriTests(self: Telemetry) f32 {
        const total_rays: u32 = self.rays + self.shadow_rays;
        return if (total_rays > 0) _f32(self.tri_tests) / _f32(total_rays) else 0.0;
    }
};

/// Convert a `z.pbr3d.Material` into a physically based path-tracer `Material`,
/// enabling any `zimr` 3D scene to switch directly between raster `pbr3d` and GPU path tracing.
pub fn fromPbrMaterial(pbr: z.pbr3d.Material) Material {
    const emit_max: f32 = @max(
        pbr.emissive_factor[0],
        @max(pbr.emissive_factor[1], pbr.emissive_factor[2]),
    );
    const albedo: Vec = vec(pbr.base_color_factor[0], pbr.base_color_factor[1], pbr.base_color_factor[2]);
    if (emit_max > 1.0e-3) {
        return .{
            .albedo = albedo,
            .emission = vec(pbr.emissive_factor[0], pbr.emissive_factor[1], pbr.emissive_factor[2]),
            .kind = rk.material_emissive,
            .roughness = pbr.roughness_factor,
        };
    }
    if (pbr.metallic_factor >= 0.5) {
        return .{
            .albedo = albedo,
            .kind = rk.material_metal,
            .roughness = pbr.roughness_factor,
        };
    }
    return .{
        .albedo = albedo,
        .kind = rk.material_diffuse,
        .roughness = pbr.roughness_factor,
    };
}

/// Extract `bvtree.Triangle` slices from any `z.Mesh` (indexed or unindexed).
pub fn meshTriangles(
    gpa: Allocator,
    mesh: z.Mesh,
    material_id: u32,
) Allocator.Error![]bvtree.Triangle {
    return z.trianglesFromMesh(gpa, mesh, material_id);
}

/// Extract raw `bvtree.Triangle` geometry from `.obj`, `.glb`, or `.stl` bytes via `z.codecs`.
pub fn loadExternalTriangles(
    gpa: Allocator,
    bytes: []const u8,
    filename: []const u8,
    max_tris: usize,
) ![]bvtree.Triangle {
    return z.loadTrianglesFromBytes(gpa, bytes, filename, max_tris);
}

/// Gives `params` the rays of `picture` (`view.RayGrid`), as the camera sees them through its place on the window: its
/// first row is the top one, as `DrawComputeImage` and a PNG have it.
pub fn fillCameraParams(
    params: *rk.Params,
    camera: Camera3D,
    picture: view.Picture,
) void {
    const rays: view.RayGrid = .init(camera, picture);
    params.cam_origin_x = rays.eye[0];
    params.cam_origin_y = rays.eye[1];
    params.cam_origin_z = rays.eye[2];
    params.viewport_top_left_x = rays.first[0];
    params.viewport_top_left_y = rays.first[1];
    params.viewport_top_left_z = rays.first[2];
    params.pixel_step_right_x = rays.right[0];
    params.pixel_step_right_y = rays.right[1];
    params.pixel_step_right_z = rays.right[2];
    params.pixel_step_down_x = rays.down[0];
    params.pixel_step_down_y = rays.down[1];
    params.pixel_step_down_z = rays.down[2];
    params.width = picture.width;
    params.height = picture.height;
}

/// Initialize the 6 atomic-bounds slots in `stats_words` (`min = 0xFFFF_FFFF`, `max = 0`)
/// before dispatching `computeBoundsAtomic`.
pub fn initAtomicBoundsWords(stats_words: *[rk.stats_word_count]u32) void {
    stats_words[rk.stat_bounds_min_x] = 0xFFFF_FFFF;
    stats_words[rk.stat_bounds_min_y] = 0xFFFF_FFFF;
    stats_words[rk.stat_bounds_min_z] = 0xFFFF_FFFF;
    stats_words[rk.stat_bounds_max_x] = 0;
    stats_words[rk.stat_bounds_max_y] = 0;
    stats_words[rk.stat_bounds_max_z] = 0;
}

/// Dispatch parallel GPU scene AABB reduction over `prim_count` uploaded triangles.
/// Writes exact order-preserving IEEE-754 bounds into `Buffers.stats[stat_bounds_min_x .. max_z]`.
pub fn dispatchBoundsAtomic(pipe: *Pipe, prim_count: u32) void {
    if (prim_count == 0) {
        return;
    }
    var init_words: [rk.stats_word_count]u32 = @splat(0);
    initAtomicBoundsWords(&init_words);
    pipe.uploadAt(.stats, 0, &init_words);
    pipe.params.prim_count = prim_count;
    pipe.run("computeBoundsAtomic", prim_count);
}

/// Shared two-branch GPU bottom-up refit dispatcher used by `dispatchGpuBvh2Refit`
/// and `dispatchGpuQbvh8Refit`:
///   - **Native Vulkan (`!z.host.is_browser`):** submits ALL levels inside ONE
///     `pipe.beginBatch()` .. `pipe.endBatch()` using 16-byte push constants
///     (`Pipe.runPushed`), eliminating per-level UBO writes.
///   - **WebGPU (`z.host.is_browser`):** dispatches each level via portable uniform
///     `Params` (`pipe.run`).
/// Inter-dispatch storage barriers guarantee every child AABB write is visible across
/// all workgroups before its parent reads it - 100% race-free on both backends.
fn dispatchGpuRefitKernel(
    comptime pushed_kernel: [:0]const u8,
    comptime uniform_kernel: [:0]const u8,
    pipe: *Pipe,
    schedule: *const bvtree.RefitSchedule,
    table_offset: u32,
    tlas_enabled: bool,
) void {
    if (schedule.level_count == 0) {
        return;
    }
    const tlas_flag: u32 = if (tlas_enabled) 1 else 0;
    if (comptime !z.host.is_browser) {
        pipe.beginBatch(pipe.params);
        var lvl: u32 = 0;
        while (lvl < schedule.level_count) : (lvl += 1) {
            const count: u32 = schedule.level_counts[lvl];
            if (count == 0) {
                continue;
            }
            pipe.runPushed(pushed_kernel, count, .{
                .refit_table_offset = table_offset,
                .refit_level_start = schedule.level_starts[lvl],
                .refit_level_count = count,
                .tlas_enabled = tlas_flag,
            });
        }
        pipe.endBatch();
    } else {
        var lvl: u32 = 0;
        while (lvl < schedule.level_count) : (lvl += 1) {
            const count: u32 = schedule.level_counts[lvl];
            if (count == 0) {
                continue;
            }
            pipe.params.refit_table_offset = table_offset;
            pipe.params.refit_level_start = schedule.level_starts[lvl];
            pipe.params.refit_level_count = count;
            pipe.params.tlas_enabled = tlas_flag;
            pipe.run(uniform_kernel, count);
        }
    }
}

/// Two-branch GPU parallel bottom-up `BVH2` refit over every level of `schedule`
/// (`table_offset` is the word offset inside `Buffers.nodes` where `schedule.order` was uploaded).
pub fn dispatchGpuBvh2Refit(
    pipe: *Pipe,
    schedule: *const bvtree.RefitSchedule,
    table_offset: u32,
    tlas_enabled: bool,
) void {
    dispatchGpuRefitKernel("refitBvh2LevelPushed", "refitBvh2Level", pipe, schedule, table_offset, tlas_enabled);
}

/// Two-branch GPU parallel bottom-up 8-wide quantized `QBVH8` refit over every level
/// of `schedule` (typically only 3-4 levels instead of 10-12 for `BVH2`), re-quantizing
/// all 8 child slot AABBs conservatively on GPU with zero CPU node upload.
pub fn dispatchGpuQbvh8Refit(
    pipe: *Pipe,
    schedule: *const bvtree.RefitSchedule,
    table_offset: u32,
    tlas_enabled: bool,
) void {
    dispatchGpuRefitKernel("refitQbvh8LevelPushed", "refitQbvh8Level", pipe, schedule, table_offset, tlas_enabled);
}

/// Asynchronously prepare the active GPU refit kernel for `format` (`initPipe`),
/// returning `true` once its pipeline is ready to dispatch without blocking the frame.
pub fn prepareGpuRefit(pipe: *Pipe, format: bvtree.NodeFormat) bool {
    if (comptime !z.host.is_browser) {
        return switch (format) {
            .bvh2 => pipe.prepareKernel("refitBvh2LevelPushed"),
            .qbvh8 => pipe.prepareKernel("refitQbvh8LevelPushed"),
        };
    }
    return switch (format) {
        .bvh2 => pipe.prepareKernel("refitBvh2Level"),
        .qbvh8 => pipe.prepareKernel("refitQbvh8Level"),
    };
}

/// Lazily prepare the Wavefront pipeline stages required by the active render mode,
/// compiling at most ONE WebGPU compute pipeline per frame so browser UIs stay responsive.
/// Returns `null` once every required stage is ready, or a short status message while compiling.
pub fn prepareWavefrontKernels(
    pipe: *Pipe,
    node_format: bvtree.NodeFormat,
    is_path_mode: bool,
    enable_shadows: bool,
    has_lights: bool,
    enable_denoise: bool,
) ?[:0]const u8 {
    if (!pipe.prepareKernel("tonemapDisplay")) {
        return "Compiling display (1/9)...";
    }
    if (!pipe.prepareKernel("wfInitRays")) {
        return "Compiling ray gen (2/9)...";
    }
    const trace_ready: bool = switch (node_format) {
        .qbvh8 => pipe.prepareKernel("wfTraceQbvh8"),
        .bvh2 => pipe.prepareKernel("wfTraceBvh2"),
    };
    if (!trace_ready) {
        return "Compiling BVH trace (3/9)...";
    }
    const shade_ready: bool = if (is_path_mode)
        pipe.prepareKernel("wfShadeBounce")
    else
        pipe.prepareKernel("wfShadeDebug");
    if (!shade_ready) {
        return "Compiling BSDF shade (4/9)...";
    }
    if (enable_shadows and has_lights and !pipe.prepareKernel("wfPickLight")) {
        return "Compiling the pick of a light (5/9)...";
    }
    if (enable_shadows) {
        const shadow_ready: bool = switch (node_format) {
            .qbvh8 => pipe.prepareKernel("wfShadowQbvh8"),
            .bvh2 => pipe.prepareKernel("wfShadowBvh2"),
        };
        if (!shadow_ready) {
            return "Compiling shadow trace (6/9)...";
        }
    }
    if (!pipe.prepareKernel("wfAccumulate")) {
        return "Compiling accumulate (7/9)...";
    }
    if (enable_denoise) {
        if (!pipe.prepareKernel("wfDenoisePrefilter")) {
            return "Compiling firefly filter (8/9)...";
        }
        if (!pipe.prepareKernel("wfDenoiseAtrous")) {
            return "Compiling SVGF denoiser (9/9)...";
        }
    }
    return null;
}

/// Dispatch the active closest-hit Wavefront trace kernel (`wfTraceQbvh8` or `wfTraceBvh2`).
inline fn runWavefrontTrace(
    pipe: *Pipe,
    node_format: bvtree.NodeFormat,
    tile_pixels: u32,
) void {
    switch (node_format) {
        .qbvh8 => pipe.run("wfTraceQbvh8", tile_pixels),
        .bvh2 => pipe.run("wfTraceBvh2", tile_pixels),
    }
}

/// Dispatch the active any-hit Wavefront shadow kernel (`wfShadowQbvh8` or `wfShadowBvh2`).
inline fn runWavefrontShadow(
    pipe: *Pipe,
    node_format: bvtree.NodeFormat,
    tile_pixels: u32,
) void {
    switch (node_format) {
        .qbvh8 => pipe.run("wfShadowQbvh8", tile_pixels),
        .bvh2 => pipe.run("wfShadowBvh2", tile_pixels),
    }
}

/// Run the full-frame G-buffer-guided SVGF denoiser (`wfDenoisePrefilter` ->
/// 3x `wfDenoiseAtrous` at strides `1, 2, 4` -> albedo re-modulating `tonemapDisplay`)
/// when `enable_denoise != 0` in shaded mode, or a direct `tonemapDisplay` pass otherwise.
pub fn dispatchDenoiseAndTonemap(pipe: *Pipe, base_params: rk.Params) void {
    var p: rk.Params = base_params;
    assertPictureFits(pipe, &p);
    if (p.enable_denoise != 0 and p.debug_view == rk.debug_shaded) {
        const frame_w: u32 = p.width;
        const frame_h: u32 = p.height;
        const full_pixels: u32 = frame_w * frame_h;
        if (full_pixels == 0) {
            return;
        }
        p.tile_x = 0;
        p.tile_y = 0;
        p.tile_width = frame_w;
        p.tile_height = frame_h;

        pipe.params = p;
        pipe.run("wfDenoisePrefilter", full_pixels);

        const steps = [_]u32{ 1, 2, 4 };
        for (steps, 0..) |st, idx| {
            p.denoise_step = st;
            p.denoise_src_is_pong = @intCast(idx & 1);
            pipe.params = p;
            pipe.run("wfDenoiseAtrous", full_pixels);
        }

        p.denoise_src_is_pong = 1;
        pipe.params = p;
        pipe.run("tonemapDisplay", full_pixels);
    } else {
        const tile_pixels: u32 = p.tile_width * p.tile_height;
        if (tile_pixels == 0) {
            return;
        }
        pipe.params = p;
        pipe.run("tonemapDisplay", tile_pixels);
    }
}

/// The part of the picture `params` traces.
pub fn setTile(params: *rk.Params, tile: view.TileGrid.Tile) void {
    params.tile_x = tile.x;
    params.tile_y = tile.y;
    params.tile_width = tile.width;
    params.tile_height = tile.height;
}

/// Execute ONE complete Wavefront Path Tracing (or Direct/Debug) sample over a single
/// tile (`tile_width * tile_height <= rk.wf_max_tile_pixels`) inside ONE command batch
/// (`Pipe.beginBatch` .. `Pipe.endBatch`). Because bounce depth lives inside per-pixel
/// Wavefront flags (`wf_u32_flags`), all bounces share one uniform upload and one GPU submit.
pub fn dispatchWavefrontSample(
    pipe: *Pipe,
    base_params: rk.Params,
    node_format: bvtree.NodeFormat,
    is_path_mode: bool,
    include_tonemap: bool,
) void {
    const tile_pixels: u32 = base_params.tile_width * base_params.tile_height;
    if (tile_pixels == 0) {
        return;
    }
    assert(tile_pixels <= rk.wf_max_tile_pixels, @src());
    const params: rk.Params = base_params;
    assertPictureFits(pipe, &params);
    // The tile's own planes end before what the frames keep: the G-buffer, and the denoiser's second plane.
    assert(params.wf_vec_base + tile_pixels * rk.wf_vec_stride <= params.denoise_pong_base, @src());
    assert(params.wf_u32_base + tile_pixels * rk.wf_u32_stride <= params.gbuf_base, @src());
    const use_svgf: bool = params.enable_denoise != 0 and params.debug_view == rk.debug_shaded;

    pipe.beginBatch(params);
    pipe.run("wfInitRays", tile_pixels);
    if (is_path_mode) {
        const passes: u32 = @max(params.max_bounces, 1) + params.glass_passes;
        const run_shadows: bool = params.enable_shadows != 0 and params.light_kind != rk.light_furnace;
        var pass: u32 = 0;
        while (pass < passes) : (pass += 1) {
            runWavefrontTrace(pipe, node_format, tile_pixels);
            pipe.run("wfShadeBounce", tile_pixels);
            if (run_shadows and params.light_count != 0) {
                pipe.run("wfPickLight", tile_pixels);
            }
            if (run_shadows) {
                runWavefrontShadow(pipe, node_format, tile_pixels);
            }
        }
    } else {
        runWavefrontTrace(pipe, node_format, tile_pixels);
        pipe.run("wfShadeDebug", tile_pixels);
        if (params.debug_view == rk.debug_shaded and params.enable_shadows != 0) {
            if (params.light_count != 0) {
                pipe.run("wfPickLight", tile_pixels);
            }
            runWavefrontShadow(pipe, node_format, tile_pixels);
        }
    }
    pipe.run("wfAccumulate", tile_pixels);
    if (include_tonemap and !use_svgf) {
        pipe.run("tonemapDisplay", tile_pixels);
    }
    pipe.endBatch();

    if (include_tonemap and use_svgf) {
        dispatchDenoiseAndTonemap(pipe, params);
    }
}

/// Dispatch `samples_per_frame` Wavefront samples over one bounded tile
/// (`tile_width * tile_height <= rk.wf_max_tile_pixels`), clearing `b_accum` only on the
/// first sample and running SVGF denoise + `tonemapDisplay` once on the final sample when requested.
pub fn dispatchWavefrontTile(
    pipe: *Pipe,
    base_params: rk.Params,
    node_format: bvtree.NodeFormat,
    is_path_mode: bool,
    include_tonemap: bool,
) void {
    const spp: u32 = if (is_path_mode) @max(base_params.samples_per_frame, 1) else 1;
    const base_sample: u32 = @max(base_params.sample_count, 1);
    var s_idx: u32 = 0;
    while (s_idx < spp) : (s_idx += 1) {
        var step_params: rk.Params = base_params;
        step_params.sample_count = base_sample + s_idx;
        step_params.clear_accum = if (s_idx == 0) base_params.clear_accum else 0;
        const do_tonemap: bool = include_tonemap and (s_idx + 1 == spp);
        dispatchWavefrontSample(pipe, step_params, node_format, is_path_mode, do_tonemap);
    }
}

/// Dispatch a full-frame Wavefront render by automatically cutting any frame of more than
/// `rk.wf_max_tile_pixels` into equal tiles (`view.TileGrid`), then running ONE
/// full-frame SVGF denoise + `tonemapDisplay` pass at the end so multi-scale wavelet
/// filtering sees clean neighboring pixels and G-buffer features across every tile seam.
pub fn dispatchWavefrontFrame(
    pipe: *Pipe,
    base_params: rk.Params,
    node_format: bvtree.NodeFormat,
    is_path_mode: bool,
    include_tonemap: bool,
) void {
    const frame_w: u32 = base_params.width;
    const frame_h: u32 = base_params.height;
    if (frame_w == 0 or frame_h == 0) {
        return;
    }

    const grid: view.TileGrid = .init(frame_w, frame_h, rk.wf_max_tile_pixels);
    for (0..grid.count()) |index| {
        var tile_params: rk.Params = base_params;
        setTile(&tile_params, grid.tile(@intCast(index), frame_w, frame_h));
        dispatchWavefrontTile(pipe, tile_params, node_format, is_path_mode, false);
    }

    if (include_tonemap) {
        var tone_params: rk.Params = base_params;
        tone_params.tile_x = 0;
        tone_params.tile_y = 0;
        tone_params.tile_width = frame_w;
        tone_params.tile_height = frame_h;
        dispatchDenoiseAndTonemap(pipe, tone_params);
    }
}

/// Measure maximum per-channel RGBA8 difference (`0..255`) between two display slices.
pub fn evaluatePixelDiff(gpu_pixels: []const u32, cpu_pixels: []const u32) u32 {
    const count: usize = @min(gpu_pixels.len, cpu_pixels.len);
    var max_diff: u32 = 0;
    for (0..count) |i| {
        const g_px: u32 = gpu_pixels[i];
        const c_px: u32 = cpu_pixels[i];
        inline for ([_]u5{ 0, 8, 16, 24 }) |shift| {
            const g_ch: u32 = (g_px >> shift) & 0xFF;
            const c_ch: u32 = (c_px >> shift) & 0xFF;
            const ch_diff: u32 = if (g_ch >= c_ch) g_ch - c_ch else c_ch - g_ch;
            max_diff = @max(max_diff, ch_diff);
        }
    }
    return max_diff;
}

/// Non-blocking pure-Zig PNG exporter built on `Pipe.requestRange(.display)` +
/// `z.codecs.png.encode` + `z.userfile.offerDownload` (identical API on Web & Native).
pub const PngExporter = struct {
    const Pending = struct {
        request: Pipe.RangeRequest(.display),
        width: u32,
        height: u32,
        spp: u32,
    };

    pending: ?Pending = null,
    ready_bytes: usize = 0,
    offered: bool = false,

    pub fn deinit(self: *PngExporter) void {
        if (self.pending) |*p| {
            p.request.discard();
            self.pending = null;
        }
        self.ready_bytes = 0;
        self.offered = false;
    }

    pub fn request(
        self: *PngExporter,
        gpa: Allocator,
        pipe: *Pipe,
        width: u32,
        height: u32,
        spp: u32,
    ) !void {
        if (self.pending) |*p| {
            p.request.discard();
            self.pending = null;
        }
        const pixel_count: u32 = width * height;
        if (pixel_count == 0 or pixel_count > pipe.lengthOf(.display)) {
            return;
        }
        const req: Pipe.RangeRequest(.display) = try pipe.requestRange(gpa, .display, 0, pixel_count);
        self.pending = .{
            .request = req,
            .width = width,
            .height = height,
            .spp = spp,
        };
    }

    /// Poll a pending display readback. When complete, encodes the RGBA8 image to PNG
    /// and stages it in `z.userfile`, returning the encoded byte length.
    pub fn poll(
        self: *PngExporter,
        gpa: Allocator,
        scene_tag: []const u8,
    ) ?usize {
        var pend: Pending = self.pending orelse return null;
        const pixel_count: usize = @as(usize, pend.width) * @as(usize, pend.height);
        const pixels: []u32 = gpa.alloc(u32, pixel_count) catch {
            pend.request.discard();
            self.pending = null;
            return null;
        };
        defer gpa.free(pixels);

        if (!pend.request.collect(pixels)) {
            self.pending = pend;
            return null;
        }
        self.pending = null;

        const png_bytes: []u8 = z.codecs.png.encode(
            gpa,
            sliceAsBytes(pixels),
            pend.width,
            pend.height,
        ) catch return null;
        defer gpa.free(png_bytes);

        var name_buf: [64]u8 = undefined;
        const filename: []const u8 = bufPrint(
            &name_buf,
            "zimr_rt_{s}_{d}spp.png",
            .{ scene_tag, pend.spp },
        ) catch "zimr_rt.png";

        z.userfile.offerDownload(png_bytes, filename);
        self.ready_bytes = png_bytes.len;
        self.offered = true;
        return png_bytes.len;
    }
};

// ============================================================================
// Multi-Material Textured glTF / OBJ / STL Scene Loader & 2D Texture Atlas
// ============================================================================

/// Complete CPU-side imported 3D scene ready for `BVTree` building and GPU upload:
/// world-space triangles (with smooth normals, Q4.11 UVs, and per-primitive material IDs),
/// physically based `Material` descriptors, and shelf-packed RGBA8 2D texture atlas rows.
pub const LoadedScene = struct {
    tris: []bvtree.Triangle = &.{},
    materials: []Material = &.{},
    atlas_pixels: []u32 = &.{},
    atlas_used_rows: u32 = 0,
    bounds: bvtree.Bounds3 = .empty,
    has_gltf_materials: bool = false,

    pub fn deinit(self: *LoadedScene, gpa: Allocator) void {
        if (self.tris.len > 0) {
            gpa.free(self.tris);
        }
        if (self.materials.len > 0) {
            gpa.free(self.materials);
        }
        if (self.atlas_pixels.len > 0) {
            gpa.free(self.atlas_pixels);
        }
        self.* = .{};
    }

    /// Uniformly scale and translate `self` so its largest axis spans `target_extent`,
    /// X/Z are centered at `0`, and `min_y` rests on `floor_y`. Automatically rescales
    /// Beer-Lambert absorption coefficients (`sigma_a /= scale`) so volumetric glass color
    /// matches the physical geometry scale identically. Returns the applied uniform scale.
    pub fn normalizeToStage(self: *LoadedScene, target_extent: f32, floor_y: f32) f32 {
        if (self.tris.len == 0 or self.bounds.isEmpty()) {
            return 1.0;
        }
        const ext: Vec = self.bounds.upper - self.bounds.lower;
        const max_axis: f32 = @max(ext[0], @max(ext[1], ext[2]));
        const scale: f32 = if (max_axis > 1.0e-5) target_extent / max_axis else 1.0;
        const cx: f32 = (self.bounds.lower[0] + self.bounds.upper[0]) * 0.5;
        const cz: f32 = (self.bounds.lower[2] + self.bounds.upper[2]) * 0.5;
        const min_y: f32 = self.bounds.lower[1];
        const offset: Vec = vec(cx, min_y, cz);
        const shift: Vec = vec(0.0, floor_y, 0.0);
        const scale_v: Vec = splat(scale);

        var new_bounds: bvtree.Bounds3 = .empty;
        for (self.tris) |*tri| {
            tri.v0 = (tri.v0 - offset) * scale_v + shift;
            tri.v1 = (tri.v1 - offset) * scale_v + shift;
            tri.v2 = (tri.v2 - offset) * scale_v + shift;
            new_bounds.extend(tri.bounds());
        }
        self.bounds = new_bounds;

        const inv_scale: f32 = 1.0 / @max(scale, 1.0e-5);
        for (self.materials) |*mat| {
            if (mat.has_volume) {
                mat.sigma_a = mat.sigma_a * splat(inv_scale);
            }
        }
        return scale;
    }
};

/// Simple shelf packer placing decoded RGBA8 images into `rk.tex_atlas_width x rk.tex_atlas_height`,
/// automatically box-halving oversized images so multi-map PBR assets fit cleanly inside the
/// GPU `b_prim_meta` atlas tail on both WebGPU (`1024x1024`) and native desktop (`2048x2048`).
const AtlasPacker = struct {
    pixels: []u32 = &.{},
    cursor_x: u32 = 0,
    cursor_y: u32 = 0,
    row_h: u32 = 0,
    used_rows: u32 = 0,
    max_tile_edge: u32 = if (rk.is_web_tier) 512 else 1024,

    fn deinit(self: *AtlasPacker, gpa: Allocator) void {
        if (self.pixels.len > 0) {
            gpa.free(self.pixels);
        }
        self.* = .{};
    }

    const DownsampledRgba = struct {
        pixels: []u8,
        w: u32,
        h: u32,
    };

    fn downsampleHalfRgba8(
        gpa: Allocator,
        src: []const u8,
        w: u32,
        h: u32,
    ) Allocator.Error!DownsampledRgba {
        const nw: u32 = @max(w / 2, 1);
        const nh: u32 = @max(h / 2, 1);
        const dst: []u8 = try gpa.alloc(u8, @as(usize, nw) * @as(usize, nh) * 4);
        var y: u32 = 0;
        while (y < nh) : (y += 1) {
            const sy0: usize = @min(@as(usize, y) * 2, h - 1);
            const sy1: usize = @min(sy0 + 1, h - 1);
            var x: u32 = 0;
            while (x < nw) : (x += 1) {
                const sx0: usize = @min(@as(usize, x) * 2, w - 1);
                const sx1: usize = @min(sx0 + 1, w - 1);
                const idx00: usize = (sy0 * w + sx0) * 4;
                const idx10: usize = (sy0 * w + sx1) * 4;
                const idx01: usize = (sy1 * w + sx0) * 4;
                const idx11: usize = (sy1 * w + sx1) * 4;
                const di: usize = (@as(usize, y) * nw + x) * 4;
                inline for (0..4) |ch| {
                    const sum: u32 = @as(u32, src[idx00 + ch]) +
                        @as(u32, src[idx10 + ch]) +
                        @as(u32, src[idx01 + ch]) +
                        @as(u32, src[idx11 + ch]);
                    dst[di + ch] = @intCast((sum + 2) >> 2);
                }
            }
        }
        return .{ .pixels = dst, .w = nw, .h = nh };
    }

    fn canPlace(self: *const AtlasPacker, w: u32, h: u32) bool {
        if (w > rk.tex_atlas_width or h > rk.tex_atlas_height) {
            return false;
        }
        if (self.cursor_x + w <= rk.tex_atlas_width and self.cursor_y + h <= rk.tex_atlas_height) {
            return true;
        }
        const next_y: u32 = self.cursor_y + self.row_h;
        return next_y + h <= rk.tex_atlas_height;
    }

    fn packRgba8(
        self: *AtlasPacker,
        gpa: Allocator,
        rgba: []const u8,
        src_w: u32,
        src_h: u32,
    ) Allocator.Error!Vec {
        if (src_w == 0 or src_h == 0 or rgba.len < @as(usize, src_w) * @as(usize, src_h) * 4) {
            return vec4(0.0, 0.0, 0.0, 0.0);
        }
        var owned_buf: ?[]u8 = null;
        defer if (owned_buf) |b| gpa.free(b);
        var cur_bytes: []const u8 = rgba;
        var w: u32 = src_w;
        var h: u32 = src_h;

        while ((w > self.max_tile_edge or h > self.max_tile_edge or !self.canPlace(w, h)) and (w > 64 or h > 64)) {
            const half: DownsampledRgba = try downsampleHalfRgba8(gpa, cur_bytes, w, h);
            if (owned_buf) |old| {
                gpa.free(old);
            }
            owned_buf = half.pixels;
            cur_bytes = half.pixels;
            w = half.w;
            h = half.h;
        }
        if (!self.canPlace(w, h)) {
            return vec4(0.0, 0.0, 0.0, 0.0);
        }

        if (self.pixels.len == 0) {
            self.pixels = try gpa.alloc(u32, rk.tex_atlas_pixels);
            @memset(self.pixels, 0xFFFF_FFFF);
        }
        if (self.cursor_x + w > rk.tex_atlas_width) {
            self.cursor_x = 0;
            self.cursor_y += self.row_h;
            self.row_h = 0;
        }
        const dst_x: u32 = self.cursor_x;
        const dst_y: u32 = self.cursor_y;

        var y: u32 = 0;
        while (y < h) : (y += 1) {
            const dst_row: usize = @as(usize, dst_y + y) * rk.tex_atlas_width + dst_x;
            const src_row: usize = @as(usize, y) * w * 4;
            var x: u32 = 0;
            while (x < w) : (x += 1) {
                const si: usize = src_row + @as(usize, x) * 4;
                const r: u32 = cur_bytes[si + 0];
                const g_ch: u32 = cur_bytes[si + 1];
                const b: u32 = cur_bytes[si + 2];
                const a: u32 = cur_bytes[si + 3];
                self.pixels[dst_row + x] = r | (g_ch << 8) | (b << 16) | (a << 24);
            }
        }

        self.cursor_x += w;
        self.row_h = @max(self.row_h, h);
        self.used_rows = @max(self.used_rows, dst_y + h);
        return vec4(_f32(dst_x), _f32(dst_y), _f32(w), _f32(h));
    }

    fn takeUsedSlice(self: *AtlasPacker, gpa: Allocator) Allocator.Error![]u32 {
        if (self.pixels.len == 0 or self.used_rows == 0) {
            return &.{};
        }
        const used_words: usize = @as(usize, self.used_rows) * rk.tex_atlas_width;
        const compact: []u32 = try gpa.alloc(u32, used_words);
        @memcpy(compact, self.pixels[0..used_words]);
        return compact;
    }
};

fn decodeAndPackGltfTexture(
    gpa: Allocator,
    doc: z.codecs.gltf.Data,
    tex_index_opt: ?u32,
    image_rects: []?Vec,
    packer: *AtlasPacker,
) Allocator.Error!Vec {
    const tex_idx: u32 = tex_index_opt orelse return vec4(0.0, 0.0, 0.0, 0.0);
    if (tex_idx >= doc.textures.len) {
        return vec4(0.0, 0.0, 0.0, 0.0);
    }
    const img_idx: u32 = doc.textures[tex_idx].source orelse return vec4(0.0, 0.0, 0.0, 0.0);
    if (img_idx >= doc.images.len or img_idx >= image_rects.len) {
        return vec4(0.0, 0.0, 0.0, 0.0);
    }
    if (image_rects[img_idx]) |cached| {
        return cached;
    }

    const img: z.codecs.gltf.Image = doc.images[img_idx];
    const bv_idx: u32 = img.buffer_view orelse {
        image_rects[img_idx] = vec4(0.0, 0.0, 0.0, 0.0);
        return vec4(0.0, 0.0, 0.0, 0.0);
    };
    if (bv_idx >= doc.buffer_views.len) {
        image_rects[img_idx] = vec4(0.0, 0.0, 0.0, 0.0);
        return vec4(0.0, 0.0, 0.0, 0.0);
    }
    const bv: z.codecs.gltf.BufferView = doc.buffer_views[bv_idx];
    if (bv.buffer >= doc.buffers.len) {
        image_rects[img_idx] = vec4(0.0, 0.0, 0.0, 0.0);
        return vec4(0.0, 0.0, 0.0, 0.0);
    }
    const buf_bytes: []const u8 = doc.buffers[bv.buffer].data orelse {
        image_rects[img_idx] = vec4(0.0, 0.0, 0.0, 0.0);
        return vec4(0.0, 0.0, 0.0, 0.0);
    };
    if (bv.byte_offset + bv.byte_length > buf_bytes.len) {
        image_rects[img_idx] = vec4(0.0, 0.0, 0.0, 0.0);
        return vec4(0.0, 0.0, 0.0, 0.0);
    }
    const img_bytes: []const u8 = buf_bytes[bv.byte_offset .. bv.byte_offset + bv.byte_length];
    const mime: []const u8 = img.mime_type orelse "";
    const is_png: bool = eql(u8, mime, "image/png") or
        (img_bytes.len >= 4 and img_bytes[0] == 0x89 and img_bytes[1] == 'P');
    const is_jpeg: bool = eql(u8, mime, "image/jpeg") or z.codecs.jpeg.isJpeg(img_bytes);

    var rect: Vec = vec4(0.0, 0.0, 0.0, 0.0);
    if (is_png) {
        if (z.codecs.png.decode(gpa, img_bytes)) |decoded| {
            defer decoded.deinit(gpa);
            rect = try packer.packRgba8(gpa, decoded.pixels, decoded.width, decoded.height);
        } else |_| {}
    } else if (is_jpeg) {
        if (z.codecs.jpeg.decode(gpa, img_bytes)) |decoded| {
            defer decoded.deinit(gpa);
            rect = try packer.packRgba8(gpa, decoded.pixels, decoded.width, decoded.height);
        } else |_| {}
    }
    image_rects[img_idx] = rect;
    return rect;
}

fn readGltfIndices(
    gpa: Allocator,
    doc: z.codecs.gltf.Data,
    acc_idx: u32,
) ![]u32 {
    if (acc_idx >= doc.accessors.len) {
        return error.MalformedJson;
    }
    const acc: z.codecs.gltf.Accessor = doc.accessors[acc_idx];
    switch (acc.component_type) {
        .u32 => return z.codecs.gltf.readAccessor(u32, gpa, doc, acc),
        .u16 => {
            const raw: []u16 = try z.codecs.gltf.readAccessor(u16, gpa, doc, acc);
            defer gpa.free(raw);
            const out: []u32 = try gpa.alloc(u32, raw.len);
            for (raw, out) |v, *dst| {
                dst.* = v;
            }
            return out;
        },
        .u8 => {
            const raw: []u8 = try z.codecs.gltf.readAccessor(u8, gpa, doc, acc);
            defer gpa.free(raw);
            const out: []u32 = try gpa.alloc(u32, raw.len);
            for (raw, out) |v, *dst| {
                dst.* = v;
            }
            return out;
        },
        else => return error.MalformedJson,
    }
}

fn readGltfTexcoords(
    gpa: Allocator,
    doc: z.codecs.gltf.Data,
    acc_idx: u32,
) ![]f32 {
    if (acc_idx >= doc.accessors.len) {
        return error.MalformedJson;
    }
    const acc: z.codecs.gltf.Accessor = doc.accessors[acc_idx];
    switch (acc.component_type) {
        .f32 => return z.codecs.gltf.readAccessor(f32, gpa, doc, acc),
        .u16 => {
            const raw: []u16 = try z.codecs.gltf.readAccessor(u16, gpa, doc, acc);
            defer gpa.free(raw);
            const out: []f32 = try gpa.alloc(f32, raw.len);
            for (raw, out) |v, *dst| {
                dst.* = _f32(v) * (1.0 / 65535.0);
            }
            return out;
        },
        .u8 => {
            const raw: []u8 = try z.codecs.gltf.readAccessor(u8, gpa, doc, acc);
            defer gpa.free(raw);
            const out: []f32 = try gpa.alloc(f32, raw.len);
            for (raw, out) |v, *dst| {
                dst.* = _f32(v) * (1.0 / 255.0);
            }
            return out;
        },
        else => return error.MalformedJson,
    }
}

fn gltfNodeLocalMatrix(node: z.codecs.gltf.Node) Mat {
    if (node.matrix) |m| {
        return .{
            vec4(m[0], m[1], m[2], m[3]),
            vec4(m[4], m[5], m[6], m[7]),
            vec4(m[8], m[9], m[10], m[11]),
            vec4(m[12], m[13], m[14], m[15]),
        };
    }
    const s: Mat = scaling(node.scale[0], node.scale[1], node.scale[2]);
    const r: Mat = matFromQuat(node.rotation);
    const t: Mat = translation(node.translation[0], node.translation[1], node.translation[2]);
    return composeN(s, r, t);
}

fn appendGltfNodeTriangles(
    gpa: Allocator,
    doc: z.codecs.gltf.Data,
    node_idx: u32,
    parent_world: Mat,
    material_offset: u32,
    material_count: u32,
    max_tris: usize,
    depth: u32,
    out_tris: *ArrayList(bvtree.Triangle),
) !void {
    if (depth >= 32 or node_idx >= doc.nodes.len or out_tris.items.len >= max_tris) {
        return;
    }
    const node: z.codecs.gltf.Node = doc.nodes[node_idx];
    const world: Mat = mulMat(parent_world, gltfNodeLocalMatrix(node));

    if (node.mesh) |mesh_idx| {
        if (mesh_idx < doc.meshes.len) {
            const c0: Vec = vec(world[0][0], world[0][1], world[0][2]);
            const c1: Vec = vec(world[1][0], world[1][1], world[1][2]);
            const c2: Vec = vec(world[2][0], world[2][1], world[2][2]);
            const det3: f32 = dot3(c0, cross(c1, c2));
            const flip_winding: bool = det3 < 0.0;
            const det_sign: f32 = if (flip_winding) -1.0 else 1.0;
            const cof0: Vec = cross(c1, c2) * splat(det_sign);
            const cof1: Vec = cross(c2, c0) * splat(det_sign);
            const cof2: Vec = cross(c0, c1) * splat(det_sign);

            const mesh: z.codecs.gltf.Mesh = doc.meshes[mesh_idx];
            for (mesh.primitives) |prim| {
                if (prim.mode != 4 or out_tris.items.len >= max_tris) {
                    continue;
                }
                const pos_acc_idx: u32 = prim.attributes.get("POSITION") orelse continue;
                if (pos_acc_idx >= doc.accessors.len) {
                    continue;
                }
                const positions: []f32 = try z.codecs.gltf.readAccessor(f32, gpa, doc, doc.accessors[pos_acc_idx]);
                defer gpa.free(positions);
                const vert_count: usize = positions.len / 3;
                if (vert_count < 3) {
                    continue;
                }

                var normals_opt: ?[]f32 = null;
                defer if (normals_opt) |n| gpa.free(n);
                if (prim.attributes.get("NORMAL")) |n_acc_idx| {
                    if (n_acc_idx < doc.accessors.len) {
                        normals_opt = z.codecs.gltf.readAccessor(f32, gpa, doc, doc.accessors[n_acc_idx]) catch null;
                    }
                }

                var uvs_opt: ?[]f32 = null;
                defer if (uvs_opt) |u| gpa.free(u);
                if (prim.attributes.get("TEXCOORD_0")) |uv_acc_idx| {
                    uvs_opt = readGltfTexcoords(gpa, doc, uv_acc_idx) catch null;
                }

                var indices_opt: ?[]u32 = null;
                defer if (indices_opt) |ix| gpa.free(ix);
                if (prim.indices) |idx_acc| {
                    indices_opt = try readGltfIndices(gpa, doc, idx_acc);
                }

                const raw_tri_count: usize = if (indices_opt) |ix| ix.len / 3 else vert_count / 3;
                const room: usize = max_tris - out_tris.items.len;
                const take_tris: usize = @min(raw_tri_count, room);
                try out_tris.ensureUnusedCapacity(gpa, take_tris);

                const local_mat: u32 = if (prim.material) |m| @min(m, material_count - 1) else 0;
                const mat_id: u32 = material_offset + local_mat;
                const has_normals: bool = if (normals_opt) |n| n.len >= vert_count * 3 else false;
                const has_uvs: bool = if (uvs_opt) |u| u.len >= vert_count * 2 else false;

                var t: usize = 0;
                while (t < take_tris) : (t += 1) {
                    const vi0: usize = if (indices_opt) |ix| ix[t * 3 + 0] else t * 3 + 0;
                    var vi1: usize = if (indices_opt) |ix| ix[t * 3 + 1] else t * 3 + 1;
                    var vi2: usize = if (indices_opt) |ix| ix[t * 3 + 2] else t * 3 + 2;
                    if (flip_winding) {
                        const tmp: usize = vi1;
                        vi1 = vi2;
                        vi2 = tmp;
                    }
                    if (vi0 >= vert_count or vi1 >= vert_count or vi2 >= vert_count) {
                        continue;
                    }
                    const lp0: Vec = vec4(positions[vi0 * 3], positions[vi0 * 3 + 1], positions[vi0 * 3 + 2], 1.0);
                    const lp1: Vec = vec4(positions[vi1 * 3], positions[vi1 * 3 + 1], positions[vi1 * 3 + 2], 1.0);
                    const lp2: Vec = vec4(positions[vi2 * 3], positions[vi2 * 3 + 1], positions[vi2 * 3 + 2], 1.0);
                    const p0_h: Vec = mulMatVec(world, lp0);
                    const p1_h: Vec = mulMatVec(world, lp1);
                    const p2_h: Vec = mulMatVec(world, lp2);

                    var n0: Vec = vec(0.0, 0.0, 0.0);
                    var n1: Vec = vec(0.0, 0.0, 0.0);
                    var n2: Vec = vec(0.0, 0.0, 0.0);
                    if (has_normals) {
                        const ns: []f32 = normals_opt.?;
                        const rn0: Vec = cof0 * splat(ns[vi0 * 3]) +
                            cof1 * splat(ns[vi0 * 3 + 1]) +
                            cof2 * splat(ns[vi0 * 3 + 2]);
                        const rn1: Vec = cof0 * splat(ns[vi1 * 3]) +
                            cof1 * splat(ns[vi1 * 3 + 1]) +
                            cof2 * splat(ns[vi1 * 3 + 2]);
                        const rn2: Vec = cof0 * splat(ns[vi2 * 3]) +
                            cof1 * splat(ns[vi2 * 3 + 1]) +
                            cof2 * splat(ns[vi2 * 3 + 2]);
                        if (dot3(rn0, rn0) > 1.0e-12) {
                            n0 = normalize3(rn0);
                        }
                        if (dot3(rn1, rn1) > 1.0e-12) {
                            n1 = normalize3(rn1);
                        }
                        if (dot3(rn2, rn2) > 1.0e-12) {
                            n2 = normalize3(rn2);
                        }
                    }

                    var uv0: [2]f32 = .{ 0.0, 0.0 };
                    var uv1: [2]f32 = .{ 0.0, 0.0 };
                    var uv2: [2]f32 = .{ 0.0, 0.0 };
                    if (has_uvs) {
                        const us: []f32 = uvs_opt.?;
                        uv0 = .{ us[vi0 * 2], us[vi0 * 2 + 1] };
                        uv1 = .{ us[vi1 * 2], us[vi1 * 2 + 1] };
                        uv2 = .{ us[vi2 * 2], us[vi2 * 2 + 1] };
                    }

                    out_tris.appendAssumeCapacity(.{
                        .v0 = vec(p0_h[0], p0_h[1], p0_h[2]),
                        .v1 = vec(p1_h[0], p1_h[1], p1_h[2]),
                        .v2 = vec(p2_h[0], p2_h[1], p2_h[2]),
                        .n0 = n0,
                        .n1 = n1,
                        .n2 = n2,
                        .uv0 = uv0,
                        .uv1 = uv1,
                        .uv2 = uv2,
                        .has_uvs = has_uvs,
                        .prim_id = _u32(out_tris.items.len),
                        .material_id = mat_id,
                    });
                }
            }
        }
    }

    for (node.children) |child_idx| {
        try appendGltfNodeTriangles(
            gpa,
            doc,
            child_idx,
            world,
            material_offset,
            material_count,
            max_tris,
            depth + 1,
            out_tris,
        );
    }
}

/// Load a complete multi-material textured `.glb` / `.gltf`, `.obj`, or `.stl` scene into
/// world-space `bvtree.Triangle`s, physically based `rk.Material`s (mapped starting at
/// `material_offset`), and a shelf-packed RGBA8 2D texture atlas.
///
/// For glTF 2.0 files: walks the full `scenes` -> `nodes` transform hierarchy (`matrix` or TRS),
/// preserves per-primitive materials and `TEXCOORD_0` UVs, decodes embedded PNG/JPEG textures
/// (`baseColor`, `metallicRoughness`, `emissive`), and translates `KHR_materials_transmission`,
/// `KHR_materials_ior`, `KHR_materials_volume` (Beer-Lambert absorption), and
/// `KHR_materials_emissive_strength`. For `.obj` files lacking normals, synthesizes smooth
/// area-weighted vertex normals automatically via `bvtree.synthesizeSmoothNormals`.
pub fn loadSceneFromBytes(
    gpa: Allocator,
    bytes: []const u8,
    filename: []const u8,
    max_tris: usize,
    material_offset: u32,
) !LoadedScene {
    const is_glb: bool = (bytes.len >= 4 and eql(u8, bytes[0..4], "glTF")) or
        endsWith(u8, filename, ".glb") or endsWith(u8, filename, ".GLB") or
        endsWith(u8, filename, ".gltf") or endsWith(u8, filename, ".GLTF");
    const is_stl: bool = endsWith(u8, filename, ".stl") or endsWith(u8, filename, ".STL") or
        z.codecs.stl.isBinary(bytes);

    var tris: ArrayList(bvtree.Triangle) = .empty;
    errdefer tris.deinit(gpa);

    if (is_glb) {
        var doc: z.codecs.gltf.Data = try z.codecs.gltf.parse(gpa, bytes);
        defer doc.deinit();

        var packer: AtlasPacker = .{};
        defer packer.deinit(gpa);

        const image_rects: []?Vec = try gpa.alloc(?Vec, doc.images.len);
        defer gpa.free(image_rects);
        @memset(image_rects, null);

        const max_avail_mats: usize = if (material_offset < rk.max_materials)
            rk.max_materials - material_offset
        else
            1;
        const mat_count: usize = clamp(doc.materials.len, 1, max_avail_mats);
        const materials: []Material = try gpa.alloc(Material, mat_count);
        errdefer gpa.free(materials);

        if (doc.materials.len == 0) {
            materials[0] = .{
                .albedo = vec(0.76, 0.74, 0.70),
                .kind = rk.material_principled,
                .roughness = 0.45,
                .metallic = 0.0,
            };
        } else {
            for (0..mat_count) |mi| {
                const gm: z.codecs.gltf.Material = doc.materials[mi];
                const base_albedo: Vec = vec(
                    clamp(gm.base_color_factor[0], 0.0, 1.0),
                    clamp(gm.base_color_factor[1], 0.0, 1.0),
                    clamp(gm.base_color_factor[2], 0.0, 1.0),
                );
                const emit_raw: Vec = vec(
                    @max(gm.emissive_factor[0], 0.0),
                    @max(gm.emissive_factor[1], 0.0),
                    @max(gm.emissive_factor[2], 0.0),
                ) * splat(@max(gm.emissive_strength, 0.0));
                const emit_max: f32 = @max(emit_raw[0], @max(emit_raw[1], emit_raw[2]));

                if (gm.transmission_factor >= 0.5) {
                    if (gm.attenuation_distance > 1.0e-5) {
                        materials[mi] = Material.volumetricGlass(
                            vec(gm.attenuation_color[0], gm.attenuation_color[1], gm.attenuation_color[2]),
                            gm.attenuation_distance,
                            @max(gm.ior, 1.01),
                            clamp(gm.roughness_factor, 0.0, 1.0),
                        );
                    } else {
                        materials[mi] = .{
                            .albedo = base_albedo,
                            .kind = rk.material_dielectric,
                            .roughness = clamp(gm.roughness_factor, 0.0, 1.0),
                            .ior = @max(gm.ior, 1.01),
                            .transmission = gm.transmission_factor,
                        };
                    }
                } else if (emit_max > 0.5 and gm.emissive_texture == null) {
                    materials[mi] = .{
                        .albedo = base_albedo,
                        .emission = emit_raw,
                        .kind = rk.material_emissive,
                        .roughness = clamp(gm.roughness_factor, 0.0, 1.0),
                    };
                } else {
                    const bc_rect: Vec = try decodeAndPackGltfTexture(
                        gpa,
                        doc,
                        gm.base_color_texture,
                        image_rects,
                        &packer,
                    );
                    const mr_rect: Vec = try decodeAndPackGltfTexture(
                        gpa,
                        doc,
                        gm.metallic_roughness_texture,
                        image_rects,
                        &packer,
                    );
                    const em_rect: Vec = try decodeAndPackGltfTexture(
                        gpa,
                        doc,
                        gm.emissive_texture,
                        image_rects,
                        &packer,
                    );
                    materials[mi] = .{
                        .albedo = base_albedo,
                        .emission = emit_raw,
                        .kind = rk.material_principled,
                        .roughness = clamp(gm.roughness_factor, 0.0, 1.0),
                        .ior = @max(gm.ior, 1.01),
                        .metallic = clamp(gm.metallic_factor, 0.0, 1.0),
                        .base_color_rect = bc_rect,
                        .mr_rect = mr_rect,
                        .emissive_rect = em_rect,
                    };
                }
            }
        }

        const root_nodes: []const u32 = blk: {
            if (doc.scenes.len > 0) {
                const sc_idx: usize = @min(doc.scene orelse 0, doc.scenes.len - 1);
                if (doc.scenes[sc_idx].nodes.len > 0) {
                    break :blk doc.scenes[sc_idx].nodes;
                }
            }
            break :blk &.{};
        };

        if (root_nodes.len > 0) {
            for (root_nodes) |rn| {
                try appendGltfNodeTriangles(
                    gpa,
                    doc,
                    rn,
                    matIdentity(),
                    material_offset,
                    _u32(mat_count),
                    max_tris,
                    0,
                    &tris,
                );
            }
        } else if (doc.nodes.len > 0) {
            const is_child: []bool = try gpa.alloc(bool, doc.nodes.len);
            defer gpa.free(is_child);
            @memset(is_child, false);
            for (doc.nodes) |nd| {
                for (nd.children) |ch| {
                    if (ch < is_child.len) {
                        is_child[ch] = true;
                    }
                }
            }
            for (0..doc.nodes.len) |ni| {
                if (!is_child[ni]) {
                    try appendGltfNodeTriangles(
                        gpa,
                        doc,
                        _u32(ni),
                        matIdentity(),
                        material_offset,
                        _u32(mat_count),
                        max_tris,
                        0,
                        &tris,
                    );
                }
            }
        }

        if (tris.items.len == 0) {
            return error.EmptyMesh;
        }
        var any_normals: bool = false;
        var bounds: bvtree.Bounds3 = .empty;
        for (tris.items) |tri| {
            if (tri.hasVertexNormals()) {
                any_normals = true;
            }
            bounds.extend(tri.bounds());
        }
        if (!any_normals) {
            try bvtree.synthesizeSmoothNormals(gpa, tris.items);
        }

        const atlas_slice: []u32 = try packer.takeUsedSlice(gpa);
        errdefer if (atlas_slice.len > 0) gpa.free(atlas_slice);

        return .{
            .tris = try tris.toOwnedSlice(gpa),
            .materials = materials,
            .atlas_pixels = atlas_slice,
            .atlas_used_rows = packer.used_rows,
            .bounds = bounds,
            .has_gltf_materials = doc.materials.len > 0,
        };
    }

    // OBJ or STL geometry path: preserve explicit normals/UVs and synthesize smooth normals when absent.
    const raw_tris: []bvtree.Triangle = if (is_stl)
        try z.loadTrianglesFromBytes(gpa, bytes, filename, max_tris)
    else blk: {
        var obj_data: z.codecs.obj.Data = try z.codecs.obj.parse(gpa, bytes);
        defer obj_data.deinit(gpa);
        var obj_mesh: z.codecs.obj.Mesh = try obj_data.toMesh(gpa);
        defer obj_mesh.deinit(gpa);

        const vc: usize = obj_mesh.vertexCount();
        const tc: usize = @min(obj_mesh.indices.len / 3, max_tris);
        try tris.ensureTotalCapacity(gpa, tc);
        const has_norms: bool = obj_mesh.normals.len >= vc * 3;
        const has_uvs: bool = obj_mesh.has_tex_coords and obj_mesh.tex_coords.len >= vc * 2;
        var t: usize = 0;
        while (t < tc) : (t += 1) {
            const vi0: usize = obj_mesh.indices[t * 3 + 0];
            const vi1: usize = obj_mesh.indices[t * 3 + 1];
            const vi2: usize = obj_mesh.indices[t * 3 + 2];
            if (vi0 >= vc or vi1 >= vc or vi2 >= vc) {
                continue;
            }
            const p: []const f32 = obj_mesh.positions;
            var n0: Vec = vec(0.0, 0.0, 0.0);
            var n1: Vec = vec(0.0, 0.0, 0.0);
            var n2: Vec = vec(0.0, 0.0, 0.0);
            if (has_norms) {
                const ns: []const f32 = obj_mesh.normals;
                const vn0: Vec = vec(ns[vi0 * 3], ns[vi0 * 3 + 1], ns[vi0 * 3 + 2]);
                const vn1: Vec = vec(ns[vi1 * 3], ns[vi1 * 3 + 1], ns[vi1 * 3 + 2]);
                const vn2: Vec = vec(ns[vi2 * 3], ns[vi2 * 3 + 1], ns[vi2 * 3 + 2]);
                if (dot3(vn0, vn0) > 1.0e-8) {
                    n0 = normalize3(vn0);
                }
                if (dot3(vn1, vn1) > 1.0e-8) {
                    n1 = normalize3(vn1);
                }
                if (dot3(vn2, vn2) > 1.0e-8) {
                    n2 = normalize3(vn2);
                }
            }
            const tc_buf: []const f32 = obj_mesh.tex_coords;
            tris.appendAssumeCapacity(.{
                .v0 = vec(p[vi0 * 3], p[vi0 * 3 + 1], p[vi0 * 3 + 2]),
                .v1 = vec(p[vi1 * 3], p[vi1 * 3 + 1], p[vi1 * 3 + 2]),
                .v2 = vec(p[vi2 * 3], p[vi2 * 3 + 1], p[vi2 * 3 + 2]),
                .n0 = n0,
                .n1 = n1,
                .n2 = n2,
                .uv0 = if (has_uvs) .{ tc_buf[vi0 * 2], tc_buf[vi0 * 2 + 1] } else .{ 0.0, 0.0 },
                .uv1 = if (has_uvs) .{ tc_buf[vi1 * 2], tc_buf[vi1 * 2 + 1] } else .{ 0.0, 0.0 },
                .uv2 = if (has_uvs) .{ tc_buf[vi2 * 2], tc_buf[vi2 * 2 + 1] } else .{ 0.0, 0.0 },
                .has_uvs = has_uvs,
                .prim_id = _u32(tris.items.len),
                .material_id = material_offset,
            });
        }
        if (tris.items.len == 0) {
            return error.EmptyMesh;
        }
        break :blk try tris.toOwnedSlice(gpa);
    };
    errdefer gpa.free(raw_tris);

    var any_normals: bool = false;
    var bounds: bvtree.Bounds3 = .empty;
    for (raw_tris) |*tri| {
        tri.material_id = material_offset;
        if (tri.hasVertexNormals()) {
            any_normals = true;
        }
        bounds.extend(tri.bounds());
    }
    if (!any_normals) {
        try bvtree.synthesizeSmoothNormals(gpa, raw_tris);
    }

    const materials: []Material = try gpa.alloc(Material, 1);
    materials[0] = .{
        .albedo = vec(0.76, 0.72, 0.66),
        .kind = rk.material_principled,
        .roughness = 0.35,
        .metallic = 0.0,
    };

    return .{
        .tris = raw_tris,
        .materials = materials,
        .bounds = bounds,
        .has_gltf_materials = false,
    };
}
