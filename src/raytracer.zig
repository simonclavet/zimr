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
const bufPrint = std.fmt.bufPrint;
const sliceAsBytes = std.mem.sliceAsBytes;

const z = @import("zimr");
const zm = @import("zm");
pub const bvtree = @import("bvtree");
pub const rk = @import("rt_kernels");

const Camera3D = zm.Camera3D;
const RayCamera = zm.RayCamera;
const Vec = zm.Vec;
const assert = zm.assert;
const orderedU32ToFloat = zm.orderedU32ToFloat;
const splat = zm.splat;
const vec = zm.vec;
const _f32 = zm._f32;

/// Compute pipe driving `src/gpu/rt_kernels.zig` on GPU (WebGPU or Vulkan) or CPU twin.
pub const Pipe = z.Compute(rk);

/// Plain material descriptor matching `rk.Material` (4 `Vec`s in GPU `materials` buffer).
pub const Material = rk.Material;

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

    pub fn resolution(self: RenderEnvelope) [2]u32 {
        return switch (self) {
            .realtime => if (rk.is_web_tier) .{ 640, 360 } else .{ 800, 450 },
            .offline_video => if (rk.is_web_tier) .{ 800, 450 } else .{ 960, 540 },
            .hero_still => .{ rk.max_width, rk.max_height },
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

/// Populate the virtual camera sensor plane in `params` from an `OrbitCamera`
/// (with `+Y` screen-down image coordinates matching `DrawComputeImage` and PNG row order).
pub fn fillCameraParams(
    params: *rk.Params,
    cam: z.OrbitCamera,
    fovy_deg: f32,
    width: u32,
    height: u32,
) void {
    const cam3d: Camera3D = .{
        .position = cam.eye(),
        .target = cam.target,
        .fovy_deg = fovy_deg,
    };
    const ray_cam: RayCamera = cam3d.rayBasis(_f32(width), _f32(height));
    const viewport_top_left: Vec = ray_cam.px00 + ray_cam.pdv * splat(_f32(height - 1));
    const step_down: Vec = -ray_cam.pdv;

    params.cam_origin_x = ray_cam.origin[0];
    params.cam_origin_y = ray_cam.origin[1];
    params.cam_origin_z = ray_cam.origin[2];
    params.viewport_top_left_x = viewport_top_left[0];
    params.viewport_top_left_y = viewport_top_left[1];
    params.viewport_top_left_z = viewport_top_left[2];
    params.pixel_step_right_x = ray_cam.pdu[0];
    params.pixel_step_right_y = ray_cam.pdu[1];
    params.pixel_step_right_z = ray_cam.pdu[2];
    params.pixel_step_down_x = step_down[0];
    params.pixel_step_down_y = step_down[1];
    params.pixel_step_down_z = step_down[2];
    params.width = width;
    params.height = height;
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

/// Asynchronously prepare the active GPU refit kernel for `format` (`initGpuLazy`),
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
    enable_denoise: bool,
) ?[:0]const u8 {
    if (!pipe.prepareKernel("tonemapDisplay")) {
        return "Compiling display (1/8)...";
    }
    if (!pipe.prepareKernel("wfInitRays")) {
        return "Compiling ray gen (2/8)...";
    }
    const trace_ready: bool = switch (node_format) {
        .qbvh8 => pipe.prepareKernel("wfTraceQbvh8"),
        .bvh2 => pipe.prepareKernel("wfTraceBvh2"),
    };
    if (!trace_ready) {
        return "Compiling BVH trace (3/8)...";
    }
    const shade_ready: bool = if (is_path_mode)
        pipe.prepareKernel("wfShadeBounce")
    else
        pipe.prepareKernel("wfShadeDebug");
    if (!shade_ready) {
        return "Compiling BSDF shade (4/8)...";
    }
    if (enable_shadows) {
        const shadow_ready: bool = switch (node_format) {
            .qbvh8 => pipe.prepareKernel("wfShadowQbvh8"),
            .bvh2 => pipe.prepareKernel("wfShadowBvh2"),
        };
        if (!shadow_ready) {
            return "Compiling shadow trace (5/8)...";
        }
    }
    if (!pipe.prepareKernel("wfAccumulate")) {
        return "Compiling accumulate (6/8)...";
    }
    if (enable_denoise) {
        if (!pipe.prepareKernel("wfDenoisePrefilter")) {
            return "Compiling firefly filter (7/8)...";
        }
        if (!pipe.prepareKernel("wfDenoiseAtrous")) {
            return "Compiling SVGF denoiser (8/8)...";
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
    p.wf_vec_base = rk.max_pixels;
    p.wf_u32_base = rk.max_pixels;
    p.gbuf_base = rk.default_gbuf_base;
    p.denoise_pong_base = rk.default_denoise_pong_base;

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

    var params: rk.Params = base_params;
    params.wf_vec_base = rk.max_pixels;
    params.wf_u32_base = rk.max_pixels;
    params.gbuf_base = rk.default_gbuf_base;
    params.denoise_pong_base = rk.default_denoise_pong_base;
    const use_svgf: bool = params.enable_denoise != 0 and params.debug_view == rk.debug_shaded;

    pipe.beginBatch(params);
    pipe.run("wfInitRays", tile_pixels);
    if (is_path_mode) {
        const bounces: u32 = @max(params.max_bounces, 1);
        const run_shadows: bool = params.enable_shadows != 0 and params.light_kind != rk.light_furnace;
        var b: u32 = 0;
        while (b < bounces) : (b += 1) {
            runWavefrontTrace(pipe, node_format, tile_pixels);
            pipe.run("wfShadeBounce", tile_pixels);
            if (run_shadows) {
                runWavefrontShadow(pipe, node_format, tile_pixels);
            }
        }
    } else {
        runWavefrontTrace(pipe, node_format, tile_pixels);
        pipe.run("wfShadeDebug", tile_pixels);
        if (params.debug_view == rk.debug_shaded and params.enable_shadows != 0) {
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

/// Dispatch a full-frame Wavefront render by automatically tiling any frame larger than
/// `rk.wf_tile_max_w x rk.wf_tile_max_h` into bounded scratch tiles, then running ONE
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

    var ty: u32 = 0;
    while (ty < frame_h) : (ty += rk.wf_tile_max_h) {
        const th: u32 = @min(rk.wf_tile_max_h, frame_h - ty);
        var tx: u32 = 0;
        while (tx < frame_w) : (tx += rk.wf_tile_max_w) {
            const tw: u32 = @min(rk.wf_tile_max_w, frame_w - tx);
            var tile_params: rk.Params = base_params;
            tile_params.tile_x = tx;
            tile_params.tile_y = ty;
            tile_params.tile_width = tw;
            tile_params.tile_height = th;
            dispatchWavefrontTile(pipe, tile_params, node_format, is_path_mode, false);
        }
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
        if (pixel_count == 0 or pixel_count > rk.max_pixels) {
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
