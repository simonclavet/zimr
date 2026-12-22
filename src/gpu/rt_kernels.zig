//! src/gpu/rt_kernels.zig - dual-target GPU compute ray-tracing & BVTree refit
//! kernels (WebGPU WGSL, native Vulkan SPIR-V, and CPU twin from ONE Zig source).
//! Traversal and intersection algorithms adapted from Intel Embree (Apache-2.0,
//! Copyright Intel Corporation); see `LICENSE` at the repository root for full attribution.
//!
//! Imports layout constants and pure-f32 intersection math directly from
//! `src/bvtree.zig` (`@import("bvtree")`) so CPU builders/picking/oracles and
//! GPU compute shaders share one single source of truth:
//!   - `bvtree.Bvh2Node`, `bvtree.Qbvh8Node`, `bvtree.TraceRay`, `intersectSlab`, `intersectTriangle`
//!   - Comptime-specialized across `NodeFormat` (`.bvh2` vs `.qbvh8`) and `QueryKind`
//!     (`.closest` vs `.occluded`), with warp-uniform runtime dispatch for `RobustMode`
//!     and `BackfaceCull` (zero nested bounce loops around BVH traversal).
//!
//! Kernels exported (Wavefront Path Tracer, Laine et al. HPG 2013, all `installKernelLean`):
//!   - `renderTestPattern`: analytic sky + ground checkerboard diagnostic
//!   - `wfInitRays`: primary camera ray + thin-lens DoF + RNG/path-state initialization
//!   - `wfTraceBvh2` / `wfTraceQbvh8`: pure `.closest` traversal (one ray per thread, zero shading)
//!   - `wfShadowBvh2` / `wfShadowQbvh8`: pure `.occluded` any-hit NEE/direct shadow traversal
//!   - `wfShadeBounce`: 4 physical BSDFs (Emissive, Metal, Dielectric Glass, Diffuse + NEE) & RR
//!   - `wfShadeDebug`: single-bounce direct lighting & 6 diagnostic views (Nodes/Tris/Norm/Bary/Depth/PrimID)
//!   - `wfAccumulate`: NaN/Inf sanitizer + firefly clamp + per-pixel HDR accumulation
//!   - `wfDenoisePrefilter`: G-buffer-aware 3x3 top-3 firefly rejection + albedo demodulation
//!   - `wfDenoiseAtrous`: multi-scale SVGF A-Trous wavelet denoiser (normal/depth/variance stopping)
//!   - `tonemapDisplay`: per-pixel HDR average + albedo re-modulation + ACES + IEC sRGB RGBA8
//!   - `computeBoundsAtomic`: race-free parallel scene AABB via `atomicMin`/`atomicMax` on sortable floats
//!   - `refitBvh2Level` / `refitQbvh8Level`: portable uniform-driven level-parallel GPU bottom-up refit
//!   - `refitBvh2LevelPushed` / `refitQbvh8LevelPushed` (native Vulkan only): single-batch push-constant refit

const builtin = @import("builtin");
const std = @import("std");
const k = @import("kompute");
const zm = @import("zm");
pub const bvtree = @import("bvtree");
pub const bvh = bvtree;

const Vec = zm.Vec;
const clamp = zm.clamp;
const clamp01 = zm.clamp01;
const cross = zm.cross;
const decodeOctahedralNormal = zm.decodeOctahedralNormal;
const dot3 = zm.dot3;
const encodeOctahedralNormal = zm.encodeOctahedralNormal;
const exp = zm.exp;
const floatToOrderedU32 = zm.floatToOrderedU32;
const hash32 = zm.hash32;
const inf = zm.inf;
const lerp = zm.lerp;
const max = zm.max;
const min = zm.min;
const normalize3 = zm.normalize3;
const orderedU32ToFloat = zm.orderedU32ToFloat;
const pow = zm.pow;
const reflect3 = zm.reflect3;
const refract3 = zm.refract3;
const splat = zm.splat;
const sqrt = zm.sqrt;
const vec = zm.vec;
const vec4 = zm.vec4;
const zmAcesFilmic = zm.acesFilmic;
const zmPackRgba8 = zm.packRgba8;
const _f32 = zm._f32;
const _u32 = zm._u32;
const Camera3D = zm.Camera3D;
const RayCamera = zm.RayCamera;

const expect = std.testing.expect;
const expectApproxEqAbs = std.testing.expectApproxEqAbs;
const expectEqual = std.testing.expectEqual;
const testing_allocator = std.testing.allocator;
const Allocator = std.mem.Allocator;
const ArrayList = std.ArrayList;

/// Web builds (wasm32) use a lean GPU memory envelope for fast browser/phone
/// startup; native desktop builds scale capacities up with the same algorithms
/// and visual quality.
// lint:off arch-check: shader-compiled compute module cannot import host.zig; wasm32 selects the lean WebGPU tier
pub const is_web_tier: bool = builtin.target.cpu.arch.isWasm();

pub const max_width: u32 = if (is_web_tier) 960 else 1280;
pub const max_height: u32 = if (is_web_tier) 540 else 720;
pub const max_pixels: u32 = max_width * max_height;

/// Maximum pixels per Wavefront tile dispatch (`256x256` on web, `512x256` on desktop).
/// Stored in the tails of `Buffers.accum` (pure `Vec` floats, zero bitcasts) and
/// `Buffers.display` (pure `u32` integers, 100% FTZ/NaN-safe) so the entire Wavefront
/// Path Tracer + SVGF Wavelet Denoiser stays strictly <= 8 GPU storage buffers on every
/// WebGPU and Vulkan device.
pub const wf_max_tile_pixels: u32 = if (is_web_tier) 65_536 else 131_072;
pub const wf_tile_max_w: u32 = if (is_web_tier) 256 else 512;
pub const wf_tile_max_h: u32 = 256;

/// `Vec` slots per Wavefront tile pixel in `Buffers.accum[P.wf_vec_base + tid * 8]`:
///   - `0`: active ray origin `(x, y, z, t_near)`
///   - `1`: active ray dir `(x, y, z, t_far)`
///   - `2`: hit geometric normal `(nx, ny, nz, t)` before shade; `shadow_contrib` `(r, g, b, 0)` after shade
///   - `3`: hit barycentrics `(u, v, 0, 0)`
///   - `4`: path throughput `(r, g, b, prev_bsdf_pdf)` (`.w` carries MIS BSDF PDF across bounces)
///   - `5`: accumulated sample radiance `(r, g, b, 0)`
///   - `6`: NEE / direct shadow ray origin `(x, y, z, t_near)`
///   - `7`: NEE / direct shadow ray dir `(x, y, z, t_far)`
pub const wf_vec_stride: u32 = 8;
pub const wf_vec_ray_origin: u32 = 0;
pub const wf_vec_ray_dir: u32 = 1;
pub const wf_vec_hit_or_shadow_contrib: u32 = 2;
pub const wf_vec_hit_uv: u32 = 3;
pub const wf_vec_throughput: u32 = 4;
pub const wf_vec_radiance: u32 = 5;
pub const wf_vec_shadow_origin: u32 = 6;
pub const wf_vec_shadow_dir: u32 = 7;

/// `u32` slots per Wavefront tile pixel in `Buffers.display[P.wf_u32_base + tid * 8]`:
///   - `0`: winning `tri_index`
///   - `1`: winning `instance_idx` (`bvh.invalid_id` for single-level hits)
///   - `2`: per-pixel RNG state (`u32`, zero float FTZ / NaN-quieting hazard)
///   - `3`: packed path flags (`alive | prev_specular<<1 | has_shadow<<2 | bounce<<8`)
///   - `4`: primary-ray `node_steps` (for `Nodes` debug heatmap)
///   - `5`: primary-ray `tri_tests` (for `Tris` debug heatmap)
///   - `6`: hit flag (`1` = hit, `0` = miss)
///   - `7`: reserved padding (32-byte aligned)
pub const wf_u32_stride: u32 = 8;
pub const wf_u32_tri_index: u32 = 0;
pub const wf_u32_instance_idx: u32 = 1;
pub const wf_u32_rng: u32 = 2;
pub const wf_u32_flags: u32 = 3;
pub const wf_u32_node_steps: u32 = 4;
pub const wf_u32_tri_tests: u32 = 5;
pub const wf_u32_hit_flag: u32 = 6;

pub const wf_flag_alive: u32 = 1 << 0;
pub const wf_flag_prev_specular: u32 = 1 << 1;
pub const wf_flag_has_shadow: u32 = 1 << 2;
pub const wf_bounce_shift: u5 = 8;
pub const wf_bounce_mask: u32 = 0xFF;

/// Per-pixel persistent G-buffer stride (`3 u32` words/pixel in `Buffers.display[P.gbuf_base + px * 3]`):
///   - `0`: packed octahedral world shading normal (`zm.encodeOctahedralNormal`, `0` on sky miss)
///   - `1`: primary hit distance (`zm.floatToOrderedU32(t)`, `0xFFFF_FFFF` on sky miss)
///   - `2`: packed linear albedo RGB8 (`bits 0..23`) + material class tag (`bits 24..31`: `0..3` or `255 = sky`)
pub const gbuf_u32_stride: u32 = 3;
pub const gbuf_sky_tag: u32 = 255;

/// Shared Wavefront float scratch (`wf_vec_pool >= max_pixels` so it cleanly aliases `denoise_ping`
/// once `wfAccumulate` completes) and persistent `denoise_pong` / G-buffer tail offsets.
pub const wf_vec_pool: u32 = wf_max_tile_pixels * wf_vec_stride;
pub const wf_u32_pool: u32 = wf_max_tile_pixels * wf_u32_stride;
pub const default_denoise_pong_base: u32 = max_pixels + wf_vec_pool;
pub const default_gbuf_base: u32 = max_pixels + wf_u32_pool;

comptime {
    if (wf_vec_pool < max_pixels) {
        @compileError("wf_vec_pool must be >= max_pixels so denoise_ping safely aliases Wavefront scratch");
    }
}

/// Per-thread GPU traversal stack capacity: 48 entries (384 B/thread vs 512 B for 64)
/// cuts mobile private-memory/register pressure by 25% while covering multi-million
/// triangle `BVH2` and two-level `QBVH8` trees with zero overflows.
pub const gpu_stack_capacity: usize = 48;

/// Primary geometry capacity per target tier (stays well under the 128 MB
/// WebGPU / lavapipe per-buffer ceiling). All word counts derive directly from
/// `src/bvtree.zig` stride constants so CPU packing and GPU loading cannot drift.
pub const max_tris: u32 = if (is_web_tier) 140_000 else 600_000;
/// Worst-case BVH2 holds `2 * max_tris` nodes (8 words/node); the same budget
/// holds `max_tris * 2 / 3` QBVH8 nodes (24 words/node) - generous for both.
pub const max_node_words: u32 = max_tris * 2 * bvh.bvh2_node_words;
pub const max_tri_words: u32 = max_tris * bvh.tri_vertex_words;
pub const max_meta_words: u32 = max_tris * bvh.tri_meta_words;
/// Packed RGBA8 2D texture atlas appended right after `b_prim_meta[0..max_meta_words)`
/// so textured PBR scenes keep the strict <= 8 GPU storage buffer budget on every device.
pub const tex_atlas_width: u32 = if (is_web_tier) 1024 else 2048;
pub const tex_atlas_height: u32 = if (is_web_tier) 1024 else 2048;
pub const tex_atlas_pixels: u32 = tex_atlas_width * tex_atlas_height;
pub const tex_atlas_base: u32 = max_meta_words;
pub const max_instances: u32 = if (is_web_tier) 2048 else 8192;
pub const max_instance_vec4s: u32 = max_instances * bvh.instance_vec4s;
pub const max_materials: u32 = 256;
pub const material_vec4s: u32 = 7;
pub const max_material_vec4s: u32 = max_materials * material_vec4s;
pub const stats_word_count: u32 = 16;

/// Upper bound for finite HDR radiance samples before the NaN/Inf guard triggers.
pub const max_valid_radiance: f32 = 1.0e6;

/// Indices into `Buffers.stats` (16 atomic `u32` words: telemetry + peak max + atomic scene bounds).
pub const stat_rays: u32 = 0;
pub const stat_node_steps: u32 = 1;
pub const stat_tri_tests: u32 = 2;
pub const stat_shadow_rays: u32 = 3;
pub const stat_stack_overflows: u32 = 4;
pub const stat_nan_guards: u32 = 5;
pub const stat_hits: u32 = 6;
/// Worst-case node steps taken by any single ray in the frame (`k.atomicMax`).
pub const stat_max_node_steps: u32 = 7;
/// Worst-case triangle tests taken by any single ray in the frame (`k.atomicMax`).
pub const stat_max_tri_tests: u32 = 8;
/// Order-preserving sortable-float scene AABB written by `computeBoundsAtomic` (`k.atomicMin`/`Max`).
pub const stat_bounds_min_x: u32 = 9;
pub const stat_bounds_min_y: u32 = 10;
pub const stat_bounds_min_z: u32 = 11;
pub const stat_bounds_max_x: u32 = 12;
pub const stat_bounds_max_y: u32 = 13;
pub const stat_bounds_max_z: u32 = 14;
/// Total `BVH2` / `QBVH8` nodes updated by GPU bottom-up refit (`k.atomicAdd`).
pub const stat_refit_nodes: u32 = 15;

/// Material type codes stored in `materials[id * material_vec4s + 0].w`.
pub const material_diffuse: u32 = 0;
pub const material_metal: u32 = 1;
pub const material_dielectric: u32 = 2;
pub const material_emissive: u32 = 3;
/// Coated glTF 2.0 Metallic-Roughness Principled PBR material with optional 2D atlas textures.
pub const material_principled: u32 = 4;

/// Diagnostic visualization modes selected by `Params.debug_view`.
pub const debug_shaded: u32 = 0;
pub const debug_node_heatmap: u32 = 1;
pub const debug_tri_heatmap: u32 = 2;
pub const debug_normal: u32 = 3;
pub const debug_barycentric: u32 = 4;
pub const debug_depth: u32 = 5;
pub const debug_prim_id: u32 = 6;

/// Lighting modes selected by `Params.light_kind`.
pub const light_directional_sky: u32 = 0;
pub const light_indoor_point: u32 = 1;
/// Uniform unit `(1, 1, 1)` sky dome with zero direct lights (white-furnace test).
pub const light_furnace: u32 = 2;
/// Dark studio cyclorama with warm key softbox, cool rim softbox, and directional key NEE.
pub const light_studio: u32 = 3;

/// Integrator modes selected by `Params.integrator_mode`.
pub const integrator_path_trace: u32 = 0;
pub const integrator_direct: u32 = 1;

/// Plain material description packed into 7 `Vec` slots in `Buffers.materials`:
///   - `w0`: `(albedo.rgb, kind)`
///   - `w1`: `(emission.rgb, roughness)`
///   - `w2`: `(ior, metallic, transmission, 0)`
///   - `w3`: `(sigma_a.rgb, has_volume)` - Beer-Lambert absorption `(1/m)` for volumetric glass
///   - `w4`: `base_color_rect` `(x_px, y_px, w_px, h_px)` in `b_prim_meta[tex_atlas_base..]`
///   - `w5`: `mr_rect` `(x_px, y_px, w_px, h_px)` (glTF `G = roughness`, `B = metallic`)
///   - `w6`: `emissive_rect` `(x_px, y_px, w_px, h_px)` (sRGB emissive RGB)
pub const Material = struct {
    albedo: Vec = vec(0.75, 0.75, 0.75),
    emission: Vec = vec(0.0, 0.0, 0.0),
    kind: u32 = material_diffuse,
    roughness: f32 = 0.0,
    ior: f32 = 1.5,
    metallic: f32 = 0.0,
    transmission: f32 = 0.0,
    sigma_a: Vec = vec(0.0, 0.0, 0.0),
    has_volume: bool = false,
    base_color_rect: Vec = vec4(0.0, 0.0, 0.0, 0.0),
    mr_rect: Vec = vec4(0.0, 0.0, 0.0, 0.0),
    emissive_rect: Vec = vec4(0.0, 0.0, 0.0, 0.0),

    /// Build a Beer-Lambert volumetric dielectric (`KHR_materials_volume`) from linear
    /// `attenuation_color` reached at `attenuation_distance` meters.
    pub fn volumetricGlass(
        attenuation_color: Vec,
        attenuation_distance: f32,
        ior: f32,
        roughness: f32,
    ) Material {
        const dist: f32 = @max(attenuation_distance, 1.0e-4);
        const cr: f32 = clamp(attenuation_color[0], 1.0e-4, 1.0);
        const cg: f32 = clamp(attenuation_color[1], 1.0e-4, 1.0);
        const cb: f32 = clamp(attenuation_color[2], 1.0e-4, 1.0);
        return .{
            .albedo = vec(cr, cg, cb),
            .kind = material_dielectric,
            .roughness = roughness,
            .ior = ior,
            .transmission = 1.0,
            .sigma_a = vec(-@log(cr) / dist, -@log(cg) / dist, -@log(cb) / dist),
            .has_volume = true,
        };
    }

    pub fn pack(self: Material) [material_vec4s]Vec {
        return .{
            vec4(self.albedo[0], self.albedo[1], self.albedo[2], _f32(self.kind)),
            vec4(self.emission[0], self.emission[1], self.emission[2], self.roughness),
            vec4(self.ior, self.metallic, self.transmission, 0.0),
            vec4(self.sigma_a[0], self.sigma_a[1], self.sigma_a[2], if (self.has_volume) 1.0 else 0.0),
            self.base_color_rect,
            self.mr_rect,
            self.emissive_rect,
        };
    }
};

/// Range-based readback (`requestRange`) avoids allocating a full `Buffers` CPU mirror
/// (saving WASM heap on mobile browsers and RAM on native desktop).
pub const config = k.Config{
    .max = max_pixels,
    .workgroup = 64,
    .large_dispatch = true,
    .readback = .ranges,
    .staging_bytes = 4096,
};

/// All GPU storage buffers for `zimr_raytracer_v2` - strictly <= 8 fields so
/// native Vulkan (which binds every field per kernel) and stock WebGPU devices
/// (`maxStorageBuffersPerShaderStage = 8`) both bind cleanly.
/// Plain struct (not `extern`): Zig forbids `@Vector` fields in `extern` structs
/// on CPU targets, and kompute binds each field as its own GPU storage buffer.
pub const Buffers = struct {
    /// Packed BVH2 (8 words/node) or QBVH8 (24 words/node) nodes (TLAS + BLAS).
    nodes: [max_node_words]u32,
    /// Raw triangle vertices `(v0, v1, v2)` as 9 `f32` words per triangle.
    prims: [max_tri_words]u32,
    /// Per-triangle metadata (`[0..max_meta_words)`, 8 words/tri: IDs, smooth normals, Q4.11 UVs)
    /// plus packed RGBA8 2D texture atlas (`[tex_atlas_base .. +tex_atlas_pixels)`).
    prim_meta: [max_meta_words + tex_atlas_pixels]u32,
    /// Two-level TLAS instance records (4 `Vec` = 64 bytes per instance).
    instances: [max_instance_vec4s]Vec,
    /// Material table (7 `Vec` per material: PBR factors, Beer-Lambert sigma_a, and 3 atlas rects).
    materials: [max_material_vec4s]Vec,
    /// Linear HDR pixel accumulator (`[0..max_pixels)`), shared Wavefront float state /
    /// `denoise_ping` (`[P.wf_vec_base .. +wf_vec_pool)`), and `denoise_pong` (`[P.denoise_pong_base .. +max_pixels)`).
    accum: [max_pixels + wf_vec_pool + max_pixels]Vec,
    /// Tonemapped packed RGBA8 framebuffer (`[0..max_pixels)`), Wavefront integer state
    /// (`[P.wf_u32_base .. +wf_u32_pool)`), and persistent 3-word G-buffer (`[P.gbuf_base .. +max_pixels*3)`).
    display: [max_pixels + wf_u32_pool + max_pixels * gbuf_u32_stride]u32,
    /// Atomic diagnostic counters (indexed by `stat_*` constants above).
    stats: [stats_word_count]u32,
};

/// Scalar-only uniform block (`@sizeOf(Params) % 16 == 0`, checked at comptime).
/// Carries the camera image plane (`viewport_top_left`, `pixel_step_right`,
/// `pixel_step_down`), active tile rectangle (for TDR-safe offline chunking),
/// scene light parameters, and runtime A/B toggles.
pub const Params = extern struct {
    cam_origin_x: f32 = 0.0,
    cam_origin_y: f32 = 1.5,
    cam_origin_z: f32 = 4.0,
    exposure: f32 = 1.0,

    /// World-space center of the top-left pixel `(0, 0)` on the virtual sensor.
    viewport_top_left_x: f32 = 0.0,
    viewport_top_left_y: f32 = 0.0,
    viewport_top_left_z: f32 = -1.0,
    heatmap_scale: f32 = 32.0,

    /// World-space step moving one pixel to the right (`+pixel_x`).
    pixel_step_right_x: f32 = 0.002,
    pixel_step_right_y: f32 = 0.0,
    pixel_step_right_z: f32 = 0.0,
    sun_dir_x: f32 = 0.45,

    /// World-space step moving one pixel downward (`+pixel_y`, matching PNG/display row order).
    pixel_step_down_x: f32 = 0.0,
    pixel_step_down_y: f32 = -0.002,
    pixel_step_down_z: f32 = 0.0,
    sun_dir_y: f32 = 0.72,

    width: u32 = 640,
    height: u32 = 360,
    tile_x: u32 = 0,
    tile_y: u32 = 0,

    tile_width: u32 = 640,
    tile_height: u32 = 360,
    frame_index: u32 = 0,
    sample_count: u32 = 1,

    max_bounces: u32 = 4,
    samples_per_frame: u32 = 1,
    tlas_root: u32 = 0,
    robust_mode: u32 = 1,

    node_format: u32 = 0,
    debug_view: u32 = 0,
    use_backface_cull: u32 = 0,
    sun_dir_z: f32 = 0.52,

    /// Indoor ceiling area light position & intensity (`light_kind == light_indoor_point`).
    light_pos_x: f32 = 0.0,
    light_pos_y: f32 = 1.995,
    light_pos_z: f32 = 0.0,
    light_intensity: f32 = 5.5,

    /// Uploaded BVH node count (`0` means empty scene), lighting mode, shadows, and two-level TLAS flag.
    node_count: u32 = 0,
    light_kind: u32 = light_indoor_point,
    enable_shadows: u32 = 1,
    tlas_enabled: u32 = 0,

    /// `0` = physically based iterative path tracer, `1` = direct + hard-shadow baseline.
    integrator_mode: u32 = integrator_path_trace,
    /// Half-extent (meters) of the horizontal ceiling area light in X and Z (Cornell: 0.32).
    light_half_extent: f32 = 0.32,
    /// Per-sample radiance ceiling to tame rare mirror/glass fireflies (`0` disables clamping).
    firefly_clamp: f32 = 24.0,
    /// When `!= 0` (or `sample_count <= 1`), overwrite `b_accum` for the active tile instead of adding.
    clear_accum: u32 = 0,

    /// Total uploaded triangle count (used by `computeBoundsAtomic` for parallel scene AABB).
    prim_count: u32 = 0,
    /// Word offset in `b_nodes` where the packed `bvtree.RefitSchedule.order` begins.
    refit_table_offset: u32 = 0,
    /// Offset into `RefitSchedule.order` for the active bottom-up GPU refit level.
    refit_level_start: u32 = 0,
    /// Number of nodes to refit in parallel in the active bottom-up GPU refit level.
    refit_level_count: u32 = 0,

    /// When `!= 0`, interpolate packed octahedral smooth vertex normals on curved meshes.
    use_smooth_normals: u32 = 1,
    /// When `!= 0`, apply the G-buffer-guided multi-scale SVGF A-Trous wavelet denoiser.
    enable_denoise: u32 = 0,
    /// Thin-lens Depth-of-Field aperture radius in world meters (`0.0` = crisp pinhole).
    dof_aperture: f32 = 0.0,
    /// Thin-lens focal plane distance from camera origin in world meters.
    dof_focus_dist: f32 = 3.5,

    /// Power-of-two minus one telemetry sampling mask (`0` = every pixel exact for tests/parity,
    /// `63` = 1-in-64 pixels on interactive GPU frames for 64x less L2 atomic contention while
    /// keeping avg node/tri ratios accurate and still reporting overflow/NaN guards on every pixel).
    stats_stride_mask: u32 = 0,
    /// Base `Vec` offset in `Buffers.accum` for Wavefront float scratch & `denoise_ping` (`= max_pixels`).
    wf_vec_base: u32 = max_pixels,
    /// Base `u32` offset in `Buffers.display` for Wavefront integer scratch (`= max_pixels`).
    wf_u32_base: u32 = max_pixels,
    /// Base `u32` offset in `Buffers.display` for persistent 3-word per-pixel G-buffer.
    gbuf_base: u32 = default_gbuf_base,

    /// Base `Vec` offset in `Buffers.accum` for `denoise_pong` (`= max_pixels + wf_vec_pool`).
    denoise_pong_base: u32 = default_denoise_pong_base,
    /// Current A-Trous wavelet filter stride (`1`, `2`, or `4`).
    denoise_step: u32 = 1,
    /// `0` = read `denoise_ping` / write `denoise_pong`; `1` = read `denoise_pong` / write `denoise_ping`.
    denoise_src_is_pong: u32 = 0,
    _pad_denoise_0: u32 = 0,

    /// Base `u32` offset in `Buffers.prim_meta` for the packed RGBA8 2D texture atlas.
    /// Passed via `Params` (like `wf_vec_base`/`gbuf_base`) because SPIR-V shaders compile
    /// independently of wasm32 vs native host buffer capacities.
    tex_atlas_base: u32 = tex_atlas_base,
    /// Stride in pixels of each row in the packed RGBA8 2D texture atlas (`1024` web / `2048` native).
    tex_atlas_width: u32 = tex_atlas_width,
    _pad_atlas_0: u32 = 0,
    _pad_atlas_1: u32 = 0,
};

/// Native Vulkan per-dispatch push constants (`Pipe.runPushed`), used by
/// `refitBvh2LevelPushed` and `refitQbvh8LevelPushed` to stream all bottom-up tree
/// levels inside a single command batch with zero per-level uniform uploads.
/// Never emitted into WebGPU WGSL.
pub const PushConstants = extern struct {
    refit_table_offset: u32 = 0,
    refit_level_start: u32 = 0,
    refit_level_count: u32 = 0,
    tlas_enabled: u32 = 0,
};

comptime {
    if (@sizeOf(Params) % 16 != 0) {
        @compileError("Params must be a multiple of 16 bytes for WebGPU/Vulkan uniform layout");
    }
    if (@sizeOf(PushConstants) % 16 != 0) {
        @compileError("PushConstants must be a multiple of 16 bytes");
    }
}

pub const g = k.Globals(@This());
const P = g.uniform();
const pushed = g.push();
const b_nodes = g.bind(.nodes);
const b_prims = g.bind(.prims);
const b_prim_meta = g.bind(.prim_meta);
const b_instances = g.bind(.instances);
const b_materials = g.bind(.materials);
const b_accum = g.bind(.accum);
const b_display = g.bind(.display);
const b_stats = g.bind(.stats);

/// Result of a GPU BVH traversal query (single-level or two-level TLAS/BLAS),
/// carrying hit geometry, instance identity, and per-ray traversal counters.
pub const GpuHit = struct {
    hit: bool = false,
    t: f32 = 0.0,
    u: f32 = 0.0,
    v: f32 = 0.0,
    geom_normal: Vec = vec(0.0, 1.0, 0.0),
    tri_index: u32 = bvh.invalid_id,
    instance_idx: u32 = bvh.invalid_id,
    instance_id: u32 = bvh.invalid_id,
    material_override: u32 = 0,
    node_steps: u32 = 0,
    tri_tests: u32 = 0,
    stack_overflows: u32 = 0,
};

/// Return `true` when `channel` is finite and non-negative.
/// Written as an ordered range test (`>= 0` and `<= max_valid_radiance`) so `NaN`
/// evaluates to `false` identically on CPU and WebGPU WGSL even where `spv2wgsl`
/// aliases unordered float comparisons to ordered ones.
inline fn isValidRadianceChannel(channel: f32) bool {
    return channel >= 0.0 and channel <= max_valid_radiance;
}

/// Decode one 64-byte `GpuInstance` (4 `Vec`s) from `b_instances` at `inst_idx`.
fn loadGpuInstance(inst_idx: u32) bvh.GpuInstance {
    const base: u32 = inst_idx * bvh.instance_vec4s;
    return bvh.GpuInstance.unpack(
        b_instances[base + 0],
        b_instances[base + 1],
        b_instances[base + 2],
        b_instances[base + 3],
    );
}

/// Decode one 32-byte `Bvh2Node` from `b_nodes` at node index `node_idx`.
fn loadBvh2Node(node_idx: u32) bvh.Bvh2Node {
    const base: u32 = node_idx * bvh.bvh2_node_words;
    return bvh.Bvh2Node.fromWords(.{
        b_nodes[base + 0],
        b_nodes[base + 1],
        b_nodes[base + 2],
        b_nodes[base + 3],
        b_nodes[base + 4],
        b_nodes[base + 5],
        b_nodes[base + 6],
        b_nodes[base + 7],
    });
}

/// Write the 6 AABB words (`lower_x..z` at words `0..2`, `upper_x..z` at words `4..6`)
/// of one `Bvh2Node` in `b_nodes`, preserving words `3` (`first_child_or_prim`) and
/// `7` (`prim_count_and_flags`) for topology-preserving GPU refit.
inline fn storeBvh2NodeBounds(node_idx: u32, box: bvh.Bounds3) void {
    const base: u32 = node_idx * bvh.bvh2_node_words;
    b_nodes[base + 0] = @bitCast(box.lower[0]);
    b_nodes[base + 1] = @bitCast(box.lower[1]);
    b_nodes[base + 2] = @bitCast(box.lower[2]);
    b_nodes[base + 4] = @bitCast(box.upper[0]);
    b_nodes[base + 5] = @bitCast(box.upper[1]);
    b_nodes[base + 6] = @bitCast(box.upper[2]);
}

/// Decode one 96-byte `Qbvh8Node` from `b_nodes` at node index `node_idx`.
fn loadQbvh8Node(node_idx: u32) bvh.Qbvh8Node {
    const base: u32 = node_idx * bvh.qbvh8_node_words;
    return bvh.Qbvh8Node.fromWords(.{
        b_nodes[base + 0],
        b_nodes[base + 1],
        b_nodes[base + 2],
        b_nodes[base + 3],
        b_nodes[base + 4],
        b_nodes[base + 5],
        b_nodes[base + 6],
        b_nodes[base + 7],
        b_nodes[base + 8],
        b_nodes[base + 9],
        b_nodes[base + 10],
        b_nodes[base + 11],
        b_nodes[base + 12],
        b_nodes[base + 13],
        b_nodes[base + 14],
        b_nodes[base + 15],
        b_nodes[base + 16],
        b_nodes[base + 17],
        b_nodes[base + 18],
        b_nodes[base + 19],
        b_nodes[base + 20],
        b_nodes[base + 21],
        b_nodes[base + 22],
        b_nodes[base + 23],
    });
}

/// Compute the conservative union AABB enclosing all non-empty child slots of `node`.
fn qbvh8NodeWorldBounds(node: bvh.Qbvh8Node) bvh.Bounds3 {
    var box: bvh.Bounds3 = bvh.Bounds3.empty;
    var slot: u32 = 0;
    while (slot < bvh.qbvh8_branching) : (slot += 1) {
        if (node.slotMeta(slot) != bvh.qbvh8_meta_empty) {
            box.extend(node.slotBounds(slot));
        }
    }
    return box;
}

/// Write updated quantized origin/scale (`words 0..5`) and quantized child bounds
/// (`words 10..21`) of one `Qbvh8Node` in `b_nodes`, preserving child/tri base indices,
/// slot metadata (`words 6..9`), and flags (`words 22..23`).
inline fn storeQbvh8NodeBounds(
    node_idx: u32,
    origin: Vec,
    scale: Vec,
    q_x: [4]u32,
    q_y: [4]u32,
    q_z: [4]u32,
) void {
    const base: u32 = node_idx * bvh.qbvh8_node_words;
    b_nodes[base + 0] = @bitCast(origin[0]);
    b_nodes[base + 1] = @bitCast(origin[1]);
    b_nodes[base + 2] = @bitCast(origin[2]);
    b_nodes[base + 3] = @bitCast(scale[0]);
    b_nodes[base + 4] = @bitCast(scale[1]);
    b_nodes[base + 5] = @bitCast(scale[2]);
    b_nodes[base + 10] = q_x[0];
    b_nodes[base + 11] = q_x[1];
    b_nodes[base + 12] = q_x[2];
    b_nodes[base + 13] = q_x[3];
    b_nodes[base + 14] = q_y[0];
    b_nodes[base + 15] = q_y[1];
    b_nodes[base + 16] = q_y[2];
    b_nodes[base + 17] = q_y[3];
    b_nodes[base + 18] = q_z[0];
    b_nodes[base + 19] = q_z[1];
    b_nodes[base + 20] = q_z[2];
    b_nodes[base + 21] = q_z[3];
}

/// Load the raw `(v0, v1, v2)` vertices of reordered triangle `tri_idx` from `b_prims`.
fn loadTriVerts(tri_idx: u32) bvh.TriVerts {
    const base: u32 = tri_idx * bvh.tri_vertex_words;
    return .{
        .v0 = vec(@bitCast(b_prims[base + 0]), @bitCast(b_prims[base + 1]), @bitCast(b_prims[base + 2])),
        .v1 = vec(@bitCast(b_prims[base + 3]), @bitCast(b_prims[base + 4]), @bitCast(b_prims[base + 5])),
        .v2 = vec(@bitCast(b_prims[base + 6]), @bitCast(b_prims[base + 7]), @bitCast(b_prims[base + 8])),
    };
}

/// Load material `material_id` from `b_materials` (clamped safely to `max_materials - 1`).
fn loadMaterial(material_id: u32) Material {
    const safe_id: u32 = @min(material_id, max_materials - 1);
    const base: u32 = safe_id * material_vec4s;
    const w0: Vec = b_materials[base + 0];
    const w1: Vec = b_materials[base + 1];
    const w2: Vec = b_materials[base + 2];
    const w3: Vec = b_materials[base + 3];
    const kind_u32: u32 = @trunc(clamp(w0[3] + 0.5, 0.0, 4.0));
    return .{
        .albedo = vec(w0[0], w0[1], w0[2]),
        .emission = vec(w1[0], w1[1], w1[2]),
        .kind = kind_u32,
        .roughness = w1[3],
        .ior = w2[0],
        .metallic = w2[1],
        .transmission = w2[2],
        .sigma_a = vec(w3[0], w3[1], w3[2]),
        .has_volume = w3[3] > 0.5,
        .base_color_rect = b_materials[base + 4],
        .mr_rect = b_materials[base + 5],
        .emissive_rect = b_materials[base + 6],
    };
}

/// Fast, zero-`pow` sRGB `[0..255]` byte -> linear `[0, 1]` float (cubic fit, max error < 5e-4,
/// bit-identical across CPU, Vulkan SPIR-V, and WebGPU WGSL).
inline fn srgbByteToLinear(byte_val: u32) f32 {
    const c: f32 = _f32(byte_val) * (1.0 / 255.0);
    return c * (c * (c * 0.305306011 + 0.682171111) + 0.012522878);
}

/// Unpack one RGBA8 `u32` texel from the 2D atlas in `b_prim_meta[tex_atlas_base..]` as RGB `Vec`.
inline fn unpackAtlasTexel(packed_rgba: u32, is_srgb: bool) Vec {
    const r_u: u32 = packed_rgba & 0xFF;
    const g_u: u32 = (packed_rgba >> 8) & 0xFF;
    const b_u: u32 = (packed_rgba >> 16) & 0xFF;
    if (is_srgb) {
        return vec(srgbByteToLinear(r_u), srgbByteToLinear(g_u), srgbByteToLinear(b_u));
    }
    return vec(_f32(r_u) * (1.0 / 255.0), _f32(g_u) * (1.0 / 255.0), _f32(b_u) * (1.0 / 255.0));
}

/// Bilinearly sample a packed RGBA8 tile `rect = (x0, y0, w, h)` from `b_prim_meta[tex_atlas_base..]`
/// at wrapped texture coordinate `uv`. Clamps bilinear taps strictly inside `[0, w-1] x [0, h-1]`
/// so adjacent atlas tiles never bleed across borders.
fn sampleAtlasBilinear(rect: Vec, uv: Vec, is_srgb: bool) Vec {
    const x0_u: u32 = @trunc(@max(rect[0], 0.0));
    const y0_u: u32 = @trunc(@max(rect[1], 0.0));
    const w_f: f32 = @max(rect[2], 1.0);
    const h_f: f32 = @max(rect[3], 1.0);
    const w_u: u32 = @trunc(w_f);
    const h_u: u32 = @trunc(h_f);
    const max_x: u32 = if (w_u > 1) w_u - 1 else 0;
    const max_y: u32 = if (h_u > 1) h_u - 1 else 0;

    const u_wrap: f32 = uv[0] - @floor(uv[0]);
    const v_wrap: f32 = uv[1] - @floor(uv[1]);
    const fx: f32 = clamp(u_wrap * w_f - 0.5, 0.0, _f32(max_x));
    const fy: f32 = clamp(v_wrap * h_f - 0.5, 0.0, _f32(max_y));
    const ix0: u32 = @trunc(fx);
    const iy0: u32 = @trunc(fy);
    const ix1: u32 = @min(ix0 + 1, max_x);
    const iy1: u32 = @min(iy0 + 1, max_y);
    const tx: f32 = fx - _f32(ix0);
    const ty: f32 = fy - _f32(iy0);

    const row0: u32 = P.tex_atlas_base + (y0_u + iy0) * P.tex_atlas_width;
    const row1: u32 = P.tex_atlas_base + (y0_u + iy1) * P.tex_atlas_width;
    const c00: Vec = unpackAtlasTexel(b_prim_meta[row0 + x0_u + ix0], is_srgb);
    const c10: Vec = unpackAtlasTexel(b_prim_meta[row0 + x0_u + ix1], is_srgb);
    const c01: Vec = unpackAtlasTexel(b_prim_meta[row1 + x0_u + ix0], is_srgb);
    const c11: Vec = unpackAtlasTexel(b_prim_meta[row1 + x0_u + ix1], is_srgb);
    const top: Vec = c00 + (c10 - c00) * splat(tx);
    const bot: Vec = c01 + (c11 - c01) * splat(tx);
    return top + (bot - top) * splat(ty);
}

/// Interpolate packed Q4.11 vertex UVs at `hit` using barycentrics `(1 - u - v, u, v)`.
inline fn resolveHitUv(hit: GpuHit) Vec {
    const meta_base: u32 = hit.tri_index * bvh.tri_meta_words;
    const packed_ids: u32 = b_prim_meta[meta_base + 1];
    if ((packed_ids & bvh.tri_meta_uv_bit) == 0) {
        return vec(0.0, 0.0, 0.0);
    }
    const uv0: Vec = bvh.unpackUvQ16(b_prim_meta[meta_base + 5]);
    const uv1: Vec = bvh.unpackUvQ16(b_prim_meta[meta_base + 6]);
    const uv2: Vec = bvh.unpackUvQ16(b_prim_meta[meta_base + 7]);
    const bary_w: f32 = clamp01(1.0 - hit.u - hit.v);
    return uv0 * splat(bary_w) + uv1 * splat(hit.u) + uv2 * splat(hit.v);
}

/// Narkowicz (2015) ACES filmic tonemapping curve via `zm.acesFilmic`, clamping
/// negative inputs cleanly to `[0, 1]` without harsh highlight clipping.
pub fn acesFilmic(linear: Vec) Vec {
    const mapped: Vec = zmAcesFilmic(max(linear, splat(0.0)));
    return vec(mapped[0], mapped[1], mapped[2]);
}

/// Exact IEC 61966-2-1 linear-to-sRGB transfer function for one `[0, 1]` channel.
/// Uses a linear toe (`12.92 * c`) near black to avoid infinite slope at `0`,
/// then transitions smoothly to `1.055 * c^(1 / 2.4) - 0.055` for accurate shadows.
pub fn linearToSrgbChannel(linear: f32) f32 {
    const clamped: f32 = clamp01(linear);
    if (clamped <= 0.0031308) {
        return clamped * 12.92;
    }
    return 1.055 * pow(clamped, 1.0 / 2.4) - 0.055;
}

/// Encode a `[0, 1]` linear RGB color using exact IEC 61966-2-1 sRGB and pack it
/// into a little-endian RGBA8 `u32` (R bits 0..7, G 8..15, B 16..23, A = 255).
pub fn packRgba8(ldr_rgb: Vec) u32 {
    return zmPackRgba8(
        linearToSrgbChannel(ldr_rgb[0]),
        linearToSrgbChannel(ldr_rgb[1]),
        linearToSrgbChannel(ldr_rgb[2]),
        1.0,
    );
}

/// Perceptual 5-stop heatmap (deep navy -> cyan -> emerald -> amber -> crimson)
/// for visualizing BVH node steps and triangle tests per ray.
pub fn heatmapColor(normalized_load: f32) Vec {
    const t: f32 = clamp01(normalized_load);
    const c0: Vec = vec(0.02, 0.04, 0.14);
    const c1: Vec = vec(0.03, 0.42, 0.72);
    const c2: Vec = vec(0.12, 0.76, 0.40);
    const c3: Vec = vec(0.96, 0.76, 0.10);
    const c4: Vec = vec(0.98, 0.14, 0.12);

    if (t < 0.25) {
        return lerp(c0, c1, t * 4.0);
    }
    if (t < 0.50) {
        return lerp(c1, c2, (t - 0.25) * 4.0);
    }
    if (t < 0.75) {
        return lerp(c2, c3, (t - 0.50) * 4.0);
    }
    return lerp(c3, c4, (t - 0.75) * 4.0);
}

/// Deterministic pastel color hash for visualizing individual triangle IDs.
pub fn primIdColor(prim_id: u32) Vec {
    var h: u32 = prim_id +% 0x9E37_79B9;
    h = (h ^ (h >> 16)) *% 0x45D9_F3B;
    h = (h ^ (h >> 16)) *% 0x45D9_F3B;
    h = h ^ (h >> 16);
    const r: f32 = 0.20 + (_f32(h & 0xFF) / 255.0) * 0.72;
    const gr: f32 = 0.20 + (_f32((h >> 8) & 0xFF) / 255.0) * 0.72;
    const bl: f32 = 0.20 + (_f32((h >> 16) & 0xFF) / 255.0) * 0.72;
    return vec(r, gr, bl);
}

/// Build the normalized primary camera ray direction for pixel `(pixel_x, pixel_y)`
/// with optional subpixel offset `(jitter_x, jitter_y)` in `[-0.5, 0.5]` for AA.
/// Accepts either a plain `Params` value (tests) or the lean `g.uniform()` pointer.
pub inline fn pixelRayDirectionJittered(
    params: anytype,
    pixel_x: u32,
    pixel_y: u32,
    jitter_x: f32,
    jitter_y: f32,
) Vec {
    const origin: Vec = vec(params.cam_origin_x, params.cam_origin_y, params.cam_origin_z);
    const viewport_top_left: Vec = vec(
        params.viewport_top_left_x,
        params.viewport_top_left_y,
        params.viewport_top_left_z,
    );
    const step_right: Vec = vec(
        params.pixel_step_right_x,
        params.pixel_step_right_y,
        params.pixel_step_right_z,
    );
    const step_down: Vec = vec(
        params.pixel_step_down_x,
        params.pixel_step_down_y,
        params.pixel_step_down_z,
    );
    const pixel_point: Vec = viewport_top_left +
        step_right * splat(_f32(pixel_x) + jitter_x) +
        step_down * splat(_f32(pixel_y) + jitter_y);
    return normalize3(pixel_point - origin);
}

/// Build the normalized primary camera ray direction for pixel center `(pixel_x, pixel_y)`.
pub inline fn pixelRayDirection(params: anytype, pixel_x: u32, pixel_y: u32) Vec {
    return pixelRayDirectionJittered(params, pixel_x, pixel_y, 0.0, 0.0);
}

/// Seed an independent per-pixel, per-sample 32-bit RNG stream.
pub inline fn seedPixelRng(pixel_x: u32, pixel_y: u32, sample_index: u32) u32 {
    const mixed: u32 = (pixel_x *% 1973 +% pixel_y *% 9277 +% sample_index *% 26699) | 1;
    return hash32(mixed ^ 0xA341_316C);
}

/// Advance the full-period LCG state and return a whitened `u32` (zero variable shifts).
pub inline fn nextRngU32(rng_state: *u32) u32 {
    rng_state.* = rng_state.* *% 747_796_405 +% 2_891_336_453;
    return hash32(rng_state.*);
}

/// Uniform `[0, 1)` float from 24 random mantissa bits (`2^-24` spacing, bit-identical across backends).
pub inline fn randF32(rng_state: *u32) f32 {
    return _f32(nextRngU32(rng_state) >> 8) * (1.0 / 16_777_216.0);
}

/// Marsaglia (1972) exact uniform unit-sphere sampler using ONLY `+`, `-`, `*`, and `sqrt`.
/// Avoiding `sin`/`cos` guarantees zero trigonometric divergence between CPU libm,
/// Vulkan drivers, and WebGPU WGSL (maintaining 0/255 GPU <-> CPU path-traced parity!).
/// Adding this vector to a unit surface normal `N` and normalizing yields an EXACT
/// cosine-weighted hemisphere sample (`pdf = cos(theta) / pi`) with no orthonormal basis.
pub fn sampleUnitSphere(rng_state: *u32) Vec {
    var x: f32 = 0.0;
    var y: f32 = 0.0;
    var s: f32 = 2.0;
    var tries: u32 = 0;
    while (s >= 1.0 and tries < 16) {
        x = randF32(rng_state) * 2.0 - 1.0;
        y = randF32(rng_state) * 2.0 - 1.0;
        s = x * x + y * y;
        tries += 1;
    }
    if (s >= 1.0) {
        return vec(0.0, 1.0, 0.0);
    }
    const scale: f32 = 2.0 * sqrt(@max(1.0 - s, 0.0));
    return vec(x * scale, y * scale, 1.0 - 2.0 * s);
}

/// P0 diagnostic radiance: analytic atmospheric sky gradient with a crisp sun
/// disc above the horizon and a ground checkerboard at `y = 0` fading into
/// atmospheric haze.
pub fn skyAndFloorColor(origin: Vec, dir: Vec, sun_dir: Vec) Vec {
    const ray_hits_ground: bool = dir[1] < -1.0e-5 and origin[1] > 0.0;
    if (ray_hits_ground) {
        const ground_hit_t: f32 = -origin[1] / dir[1];
        const hit_x: f32 = origin[0] + dir[0] * ground_hit_t;
        const hit_z: f32 = origin[2] + dir[2] * ground_hit_t;
        const cell_x: i32 = @trunc(@floor(hit_x));
        const cell_z: i32 = @trunc(@floor(hit_z));
        const is_light_tile: bool = ((cell_x + cell_z) & 1) == 0;
        const tile_albedo: Vec = if (is_light_tile) vec(0.62, 0.64, 0.68) else vec(0.16, 0.19, 0.24);
        const distance_fade: f32 = clamp01(1.0 / (1.0 + ground_hit_t * 0.045));
        const haze_color: Vec = vec(0.58, 0.70, 0.86);
        return lerp(haze_color, tile_albedo, distance_fade);
    }

    const sky_elevation: f32 = clamp01(dir[1] * 0.5 + 0.5);
    const zenith_color: Vec = vec(0.10, 0.26, 0.62);
    const horizon_color: Vec = vec(0.76, 0.84, 0.94);
    const sky_color: Vec = lerp(horizon_color, zenith_color, sky_elevation);

    const sun_alignment: f32 = clamp01(dot3(dir, normalize3(sun_dir)));
    const sun_glow: f32 = pow(sun_alignment, 64.0) * 1.4 + pow(sun_alignment, 512.0) * 6.0;
    const sun_tint: Vec = vec(1.0, 0.92, 0.76);
    return sky_color + sun_tint * splat(sun_glow);
}

/// Pure sky dome gradient (without the direct sun spike) used on indirect diffuse
/// bounces when explicit sun Next Event Estimation already accounted for the sun.
fn outdoorSkyDomeOnly(dir: Vec) Vec {
    const sky_elevation: f32 = clamp01(dir[1] * 0.5 + 0.5);
    const zenith_color: Vec = vec(0.14, 0.36, 0.78);
    const horizon_color: Vec = vec(0.78, 0.88, 0.98);
    return lerp(horizon_color, zenith_color, sky_elevation);
}

/// Pure sky background (no ground plane) for outdoor mesh scenes such as the
/// crack-stress displaced grid and sculpture garden, including the bright sun disc.
fn outdoorSkyColor(dir: Vec, sun_dir: Vec) Vec {
    const sky_color: Vec = outdoorSkyDomeOnly(dir);
    const sun_alignment: f32 = clamp01(dot3(dir, normalize3(sun_dir)));
    const sun_glow: f32 = pow(sun_alignment, 96.0) * 1.2 + pow(sun_alignment, 512.0) * 5.0;
    return sky_color + vec(1.0, 0.94, 0.80) * splat(sun_glow);
}

/// Studio photography softbox cyclorama environment (`light_studio`): dark charcoal
/// gradient with a warm key softbox, cool rim softbox, and overhead fill strip so curved
/// armor, copper, and Beer-Lambert glass show crisp studio reflections and deep contrast.
fn studioSkyColor(dir: Vec, key_dir: Vec, include_key_box: bool) Vec {
    const elev: f32 = clamp01(dir[1] * 0.5 + 0.5);
    const lower_bg: Vec = vec(0.045, 0.048, 0.058);
    const upper_bg: Vec = vec(0.11, 0.135, 0.185);
    var col: Vec = lerp(lower_bg, upper_bg, elev);

    // Subtle cool rim softbox on the opposite upper-left-back hemisphere.
    const rim_dir: Vec = normalize3(vec(-0.72, 0.54, -0.44));
    const rim_dot: f32 = clamp01(dot3(dir, rim_dir));
    const rim_box: f32 = pow(rim_dot, 14.0) * 1.85;
    col = col + vec(0.68, 0.82, 1.0) * splat(rim_box);

    // Overhead soft fill strip for clean metallic/glass top-edge separation.
    const top_dot: f32 = clamp01(dir[1]);
    col = col + vec(0.42, 0.44, 0.48) * splat(pow(top_dot, 8.0) * 0.75);

    if (include_key_box) {
        const key_dot: f32 = clamp01(dot3(dir, normalize3(key_dir)));
        const key_box: f32 = pow(key_dot, 22.0) * 3.8 + pow(key_dot, 128.0) * 4.5;
        col = col + vec(1.0, 0.92, 0.80) * splat(key_box);
    }
    return col;
}

/// Sentinel returned by `intersectSlabDynamic` on a box miss (strictly less than
/// any finite `ray.t_near > -1e30`), avoiding `?f32` optional-struct `undef`s in WGSL.
const slab_miss_t: f32 = -1.0e30;

/// Lean 6-`Vec` GPU slab traversal state without `WoopPrecalc`, freeing 6 live
/// scalar registers across every BVH loop branch and skipping all Woop shear setup
/// for Pluecker and Moeller rays while keeping initialization 100% branchless.
const GpuSlabRay = struct {
    origin: Vec,
    dir: Vec,
    inv_dir: Vec,
    neg_origin_times_inv_dir: Vec,
    robust_inv_dir_near: Vec,
    robust_inv_dir_far: Vec,

    fn init(ray: bvh.TraceRay) GpuSlabRay {
        const inv_dir: Vec = bvh.rcpSafe(ray.dir);
        const near_scale: f32 = 1.0 - 3.0 * bvh.f32_ulp;
        const far_scale: f32 = 1.0 + 3.0 * bvh.f32_ulp;
        return .{
            .origin = ray.origin,
            .dir = ray.dir,
            .inv_dir = inv_dir,
            .neg_origin_times_inv_dir = -(ray.origin * inv_dir),
            .robust_inv_dir_near = inv_dir * splat(near_scale),
            .robust_inv_dir_far = inv_dir * splat(far_scale),
        };
    }
};

/// Single-hop GPU slab intersection matching `bvh.intersectSlabFast` and
/// `bvh.intersectSlabRobust` bit-for-bit. Returns `t_enter >= t_near` on hit or
/// `slab_miss_t` on miss using branchless `vec4<f32>` SIMD arithmetic (zero scalar
/// per-axis branches, zero `phi`s, zero `?f32` optional-struct `undef`s).
fn intersectSlabDynamic(
    mode: bvh.RobustMode,
    trav: GpuSlabRay,
    box: bvh.Bounds3,
    t_near: f32,
    t_far: f32,
) f32 {
    if (mode == .fast_moeller) {
        const slab_t_lower: Vec = box.lower * trav.inv_dir + trav.neg_origin_times_inv_dir;
        const slab_t_upper: Vec = box.upper * trav.inv_dir + trav.neg_origin_times_inv_dir;
        const axis_t_enter: Vec = min(slab_t_lower, slab_t_upper);
        const axis_t_exit: Vec = max(slab_t_lower, slab_t_upper);
        const t_enter: f32 = @max(t_near, @max(axis_t_enter[0], @max(axis_t_enter[1], axis_t_enter[2])));
        const t_exit: f32 = @min(t_far, @min(axis_t_exit[0], @min(axis_t_exit[1], axis_t_exit[2])));
        return if (t_enter <= t_exit) t_enter else slab_miss_t;
    }

    const d_lo: Vec = box.lower - trav.origin;
    const d_hi: Vec = box.upper - trav.origin;
    const axis_enter: Vec = min(d_lo * trav.robust_inv_dir_near, d_hi * trav.robust_inv_dir_near);
    const axis_exit: Vec = max(d_lo * trav.robust_inv_dir_far, d_hi * trav.robust_inv_dir_far);

    // Exact analytic handling when `dir[axis] == 0.0` (parallel to a slab face or flat box):
    // inside `[lower, upper]` contributes `[t_near, t_far]`; outside forces `t_enter > t_exit`.
    var t_enter: f32 = t_near;
    var t_exit: f32 = t_far;
    const miss_enter: f32 = t_far + 1.0;
    const miss_exit: f32 = t_near - 1.0;
    inline for (bvh.Axis.all) |axis| {
        const zero_dir: bool = axis.get(trav.dir) == 0.0;
        const en: f32 = if (zero_dir)
            (if (axis.get(d_lo) > 0.0) miss_enter else t_near)
        else
            axis.get(axis_enter);
        const ex: f32 = if (zero_dir)
            (if (axis.get(d_hi) < 0.0) miss_exit else t_far)
        else
            axis.get(axis_exit);
        t_enter = @max(t_enter, en);
        t_exit = @min(t_exit, ex);
    }
    return if (t_enter <= t_exit) t_enter else slab_miss_t;
}

/// Warp-uniform dynamic triangle intersector: compiles each of the three intersectors
/// (Moeller-Trumbore, Embree Modified Pluecker, and Woop watertight) exactly ONCE per
/// shader module, computing `WoopPrecalc` strictly inside `.robust_woop` so Pluecker
/// and Moeller rays pay zero Woop shear setup, and applying backface culling uniformly.
fn intersectTriangleDynamic(
    mode: bvh.RobustMode,
    cull: bvh.BackfaceCull,
    ray: bvh.TraceRay,
    verts: bvh.TriVerts,
) ?bvh.TriHit {
    const maybe_hit: ?bvh.TriHit = switch (mode) {
        .fast_moeller => bvh.intersectTriangleMoeller(.none, ray, verts),
        .robust_pluecker => bvh.intersectTrianglePluecker(.none, ray, verts),
        .robust_woop => bvh.intersectTriangleWoop(.none, ray, bvh.WoopPrecalc.init(ray.dir), verts),
    };
    if (maybe_hit) |tri_hit| {
        if (cull == .cull_back and dot3(tri_hit.geom_normal, ray.dir) >= 0.0) {
            return null;
        }
        return tri_hit;
    }
    return null;
}

/// Iterative, zero-recursion, zero-`break`/zero-`continue` GPU `BVH2` traversal
/// supporting both single-level meshes (`tlas_enabled == false`) and two-level
/// TLAS + shared BLAS instancing (`tlas_enabled == true`), comptime-specialized
/// on `query_kind` (`.closest` vs `.occluded`) with warp-uniform runtime `mode`
/// and `cull` so `wfTraceBvh2` and `wfShadowBvh2` each stay lean and optimal.
///
/// Uses the exact same pure-`f32` slab, triangle, and affine ray/normal math
/// from `bvtree.zig` as the CPU oracle:
///   - Single-level scenes initialize `in_blas = true, active_has_inst = false`
///     and never load `b_instances` or transform normals.
///   - Two-level scenes traverse TLAS nodes in world space, then transform rays
///     into object space with UNNORMALIZED `dir` (`t_near`/`t_far` stay in world
///     units) and restore world space when `stack_top` drains back to `tlas_stack_mark`.
///   - For `.closest`, pushes the farther child first so the nearer child pops
///     next (LIFO) and prunes deferred entries whenever `entry_dist > ray.t_far`.
///   - For `.occluded` (shadow rays), skips sorting and terminates on first hit.
pub fn traceBvh2Gpu(
    comptime query_kind: bvh.QueryKind,
    mode: bvh.RobustMode,
    cull: bvh.BackfaceCull,
    root_idx: u32,
    node_count: u32,
    tlas_enabled: bool,
    ray_mask: u32,
    ray_in: bvh.TraceRay,
) GpuHit {
    var result: GpuHit = .{};
    const is_occluded: bool = comptime (query_kind == .occluded);
    var world_ray: bvh.TraceRay = ray_in;
    var ray: bvh.TraceRay = world_ray;
    var trav: GpuSlabRay = .init(world_ray);

    var stack_node: [gpu_stack_capacity]u32 = undefined;
    var stack_dist: [gpu_stack_capacity]f32 = undefined;
    var stack_top: u32 = 0;

    // Quick root slab test before entering the traversal loop (single-exit, no early returns).
    if (node_count > 0) {
        const root_node: bvh.Bvh2Node = loadBvh2Node(root_idx);
        const root_enter: f32 = intersectSlabDynamic(mode, trav, root_node.bounds(), world_ray.t_near, world_ray.t_far);
        if (root_enter >= world_ray.t_near) {
            stack_node[0] = root_idx;
            stack_dist[0] = root_enter;
            stack_top = 1;
        } else {
            result.node_steps = 1;
        }
    }

    var in_blas: bool = !tlas_enabled;
    var active_has_inst: bool = false;
    var active_inst_idx: u32 = bvh.invalid_id;
    var tlas_stack_mark: u32 = 0;
    var pending_inst_next: u32 = 0;
    var pending_inst_end: u32 = 0;
    var pending_inst_dist: f32 = 0.0;

    var keep_traversing: bool = stack_top > 0;
    while (keep_traversing) {
        if (!in_blas and pending_inst_next < pending_inst_end) {
            const inst_idx: u32 = pending_inst_next;
            pending_inst_next += 1;
            const inst_still_closer: bool = if (comptime is_occluded)
                true
            else
                (pending_inst_dist <= world_ray.t_far);

            if (!inst_still_closer) {
                pending_inst_next = pending_inst_end;
            } else {
                const inst: bvh.GpuInstance = loadGpuInstance(inst_idx);
                if ((inst.mask & ray_mask) != 0 and inst.blas_root_node != bvh.invalid_id) {
                    const obj_ray: bvh.TraceRay = inst.world_to_obj.transformRay(world_ray);
                    const obj_trav: GpuSlabRay = .init(obj_ray);
                    const blas_root_box: bvh.Bounds3 = loadBvh2Node(inst.blas_root_node).bounds();
                    const blas_t: f32 = intersectSlabDynamic(
                        mode,
                        obj_trav,
                        blas_root_box,
                        obj_ray.t_near,
                        obj_ray.t_far,
                    );
                    if (blas_t >= obj_ray.t_near) {
                        if (stack_top < gpu_stack_capacity) {
                            tlas_stack_mark = stack_top;
                            in_blas = true;
                            active_has_inst = true;
                            active_inst_idx = inst_idx;
                            ray = obj_ray;
                            trav = obj_trav;
                            stack_node[stack_top] = inst.blas_root_node;
                            stack_dist[stack_top] = blas_t;
                            stack_top += 1;
                        } else {
                            result.stack_overflows += 1;
                        }
                    }
                }
            }
        } else {
            stack_top -= 1;
            const entry_node_idx: u32 = stack_node[stack_top];
            const entry_dist: f32 = stack_dist[stack_top];
            const still_closer: bool = if (comptime is_occluded) true else (entry_dist <= ray.t_far);

            if (still_closer) {
                result.node_steps += 1;
                const node: bvh.Bvh2Node = loadBvh2Node(entry_node_idx);

                if (node.isLeaf()) {
                    if (!in_blas) {
                        pending_inst_next = node.first_child_or_prim;
                        pending_inst_end = node.first_child_or_prim + node.primCount();
                        pending_inst_dist = entry_dist;
                    } else {
                        const first_prim: u32 = node.first_child_or_prim;
                        const prim_count: u32 = node.primCount();
                        var leaf_offset: u32 = 0;
                        var stop_leaf: bool = false;
                        while (leaf_offset < prim_count and !stop_leaf) {
                            result.tri_tests += 1;
                            const tri_idx: u32 = first_prim + leaf_offset;
                            const verts: bvh.TriVerts = loadTriVerts(tri_idx);
                            if (intersectTriangleDynamic(mode, cull, ray, verts)) |tri_hit| {
                                result.hit = true;
                                if (comptime is_occluded) {
                                    stack_top = 0;
                                    pending_inst_next = pending_inst_end;
                                    stop_leaf = true;
                                } else {
                                    result.t = tri_hit.t;
                                    result.u = tri_hit.u;
                                    result.v = tri_hit.v;
                                    result.tri_index = tri_idx;
                                    if (active_has_inst) {
                                        const hit_inst: bvh.GpuInstance = loadGpuInstance(active_inst_idx);
                                        result.geom_normal = bvh.Affine3.transformNormalFromInverse(
                                            hit_inst.world_to_obj,
                                            tri_hit.geom_normal,
                                            hit_inst.det_sign,
                                        );
                                        result.instance_idx = active_inst_idx;
                                        result.instance_id = hit_inst.instance_id;
                                        result.material_override = hit_inst.material_override;
                                    } else {
                                        result.geom_normal = tri_hit.geom_normal;
                                        result.instance_idx = bvh.invalid_id;
                                        result.instance_id = bvh.invalid_id;
                                        result.material_override = 0;
                                    }
                                    ray.t_far = tri_hit.t;
                                }
                            }
                            leaf_offset += 1;
                        }
                    }
                } else {
                    const left_idx: u32 = node.first_child_or_prim;
                    const right_idx: u32 = left_idx + 1;
                    const left_box: bvh.Bounds3 = loadBvh2Node(left_idx).bounds();
                    const right_box: bvh.Bounds3 = loadBvh2Node(right_idx).bounds();
                    const left_t: f32 = intersectSlabDynamic(mode, trav, left_box, ray.t_near, ray.t_far);
                    const right_t: f32 = intersectSlabDynamic(mode, trav, right_box, ray.t_near, ray.t_far);

                    const left_ok: bool = left_t >= ray.t_near;
                    const right_ok: bool = right_t >= ray.t_near;
                    if (left_ok and right_ok) {
                        const right_is_nearer: bool = if (comptime is_occluded) false else (right_t < left_t);
                        const near_child: u32 = if (right_is_nearer) right_idx else left_idx;
                        const near_t: f32 = if (right_is_nearer) right_t else left_t;
                        const far_child: u32 = if (right_is_nearer) left_idx else right_idx;
                        const far_t: f32 = if (right_is_nearer) left_t else right_t;

                        if (stack_top + 2 <= gpu_stack_capacity) {
                            stack_node[stack_top] = far_child;
                            stack_dist[stack_top] = far_t;
                            stack_node[stack_top + 1] = near_child;
                            stack_dist[stack_top + 1] = near_t;
                            stack_top += 2;
                        } else {
                            result.stack_overflows += 1;
                        }
                    } else if (left_ok) {
                        if (stack_top < gpu_stack_capacity) {
                            stack_node[stack_top] = left_idx;
                            stack_dist[stack_top] = left_t;
                            stack_top += 1;
                        } else {
                            result.stack_overflows += 1;
                        }
                    } else if (right_ok) {
                        if (stack_top < gpu_stack_capacity) {
                            stack_node[stack_top] = right_idx;
                            stack_dist[stack_top] = right_t;
                            stack_top += 1;
                        } else {
                            result.stack_overflows += 1;
                        }
                    }
                }
            }

            if (active_has_inst and stack_top <= tlas_stack_mark) {
                in_blas = false;
                active_has_inst = false;
                active_inst_idx = bvh.invalid_id;
                world_ray.t_far = ray.t_far;
                ray = world_ray;
                trav = GpuSlabRay.init(world_ray);
            }
        }

        keep_traversing = (stack_top > 0) or (!in_blas and pending_inst_next < pending_inst_end);
    }

    return result;
}

/// Iterative, zero-recursion, zero-`break`/zero-`continue` GPU `QBVH8` traversal
/// supporting both single-level meshes (`tlas_enabled == false`) and two-level
/// TLAS + shared BLAS instancing (`tlas_enabled == true`), comptime-specialized
/// on `query_kind` (`.closest` vs `.occluded`) with warp-uniform runtime `mode`
/// and `cull` so `wfTraceQbvh8` and `wfShadowQbvh8` each stay compact and optimal.
///
/// Uses one unified stack (`gpu_stack_capacity` entries) holding both internal
/// `QBVH8` node indices and encoded leaf ranges (`bit 31 = 1 | item_count << 28 | first_item`):
///   - Decodes each child's 8-bit conservative AABB via `bvh.Qbvh8Node.slotBounds`
///     (non-FMA `origin + f32(q) * scale`, bit-identical to CPU quantization checks).
///   - When `tlas_enabled` is `true`, TLAS leaf entries open instance ranges
///     (`pending_inst_next..end`), transform the ray into object space without
///     normalizing `dir`, and pop back to world space when `stack_top <= tlas_stack_mark`.
///   - For `.closest`, insertion-sorts hit children descending by `t_enter` so the
///     nearest child sits on top of the LIFO stack and deferred entries prune against
///     tightened `ray.t_far`.
///   - For `.occluded` (shadow rays), pushes hit slots in reverse order so slot 0
///     (densest subtree) pops first, and short-circuits on the first triangle hit.
pub fn traceQbvh8Gpu(
    comptime query_kind: bvh.QueryKind,
    mode: bvh.RobustMode,
    cull: bvh.BackfaceCull,
    root_idx: u32,
    node_count: u32,
    tlas_enabled: bool,
    ray_mask: u32,
    ray_in: bvh.TraceRay,
) GpuHit {
    var result: GpuHit = .{};
    const is_occluded: bool = comptime (query_kind == .occluded);
    var world_ray: bvh.TraceRay = ray_in;
    var ray: bvh.TraceRay = world_ray;
    var trav: GpuSlabRay = .init(world_ray);

    var stack_entry: [gpu_stack_capacity]u32 = undefined;
    var stack_dist: [gpu_stack_capacity]f32 = undefined;
    var stack_top: u32 = 0;
    if (node_count > 0) {
        stack_entry[0] = root_idx;
        stack_dist[0] = world_ray.t_near;
        stack_top = 1;
    }

    var in_blas: bool = !tlas_enabled;
    var active_has_inst: bool = false;
    var active_inst_idx: u32 = bvh.invalid_id;
    var tlas_stack_mark: u32 = 0;
    var pending_inst_next: u32 = 0;
    var pending_inst_end: u32 = 0;
    var pending_inst_dist: f32 = 0.0;

    var keep_traversing: bool = stack_top > 0;
    while (keep_traversing) {
        if (!in_blas and pending_inst_next < pending_inst_end) {
            const inst_idx: u32 = pending_inst_next;
            pending_inst_next += 1;
            const inst_still_closer: bool = if (comptime is_occluded)
                true
            else
                (pending_inst_dist <= world_ray.t_far);

            if (!inst_still_closer) {
                pending_inst_next = pending_inst_end;
            } else {
                const inst: bvh.GpuInstance = loadGpuInstance(inst_idx);
                if ((inst.mask & ray_mask) != 0 and inst.blas_root_node != bvh.invalid_id) {
                    const obj_ray: bvh.TraceRay = inst.world_to_obj.transformRay(world_ray);
                    const obj_trav: GpuSlabRay = .init(obj_ray);
                    if (stack_top < gpu_stack_capacity) {
                        tlas_stack_mark = stack_top;
                        in_blas = true;
                        active_has_inst = true;
                        active_inst_idx = inst_idx;
                        ray = obj_ray;
                        trav = obj_trav;
                        stack_entry[stack_top] = inst.blas_root_node;
                        stack_dist[stack_top] = obj_ray.t_near;
                        stack_top += 1;
                    } else {
                        result.stack_overflows += 1;
                    }
                }
            }
        } else {
            stack_top -= 1;
            const entry: u32 = stack_entry[stack_top];
            const entry_dist: f32 = stack_dist[stack_top];
            const still_closer: bool = if (comptime is_occluded) true else (entry_dist <= ray.t_far);

            if (still_closer) {
                if ((entry & bvh.qbvh8_stack_leaf_bit) != 0) {
                    const first_item: u32 = entry & bvh.qbvh8_stack_prim_mask;
                    const item_count: u32 = (entry >> 28) & 0x7;
                    if (!in_blas) {
                        pending_inst_next = first_item;
                        pending_inst_end = first_item + item_count;
                        pending_inst_dist = entry_dist;
                    } else {
                        var leaf_offset: u32 = 0;
                        var stop_leaf: bool = false;
                        while (leaf_offset < item_count and !stop_leaf) {
                            result.tri_tests += 1;
                            const tri_idx: u32 = first_item + leaf_offset;
                            const verts: bvh.TriVerts = loadTriVerts(tri_idx);
                            if (intersectTriangleDynamic(mode, cull, ray, verts)) |tri_hit| {
                                result.hit = true;
                                if (comptime is_occluded) {
                                    stack_top = 0;
                                    pending_inst_next = pending_inst_end;
                                    stop_leaf = true;
                                } else {
                                    result.t = tri_hit.t;
                                    result.u = tri_hit.u;
                                    result.v = tri_hit.v;
                                    result.tri_index = tri_idx;
                                    if (active_has_inst) {
                                        const hit_inst: bvh.GpuInstance = loadGpuInstance(active_inst_idx);
                                        result.geom_normal = bvh.Affine3.transformNormalFromInverse(
                                            hit_inst.world_to_obj,
                                            tri_hit.geom_normal,
                                            hit_inst.det_sign,
                                        );
                                        result.instance_idx = active_inst_idx;
                                        result.instance_id = hit_inst.instance_id;
                                        result.material_override = hit_inst.material_override;
                                    } else {
                                        result.geom_normal = tri_hit.geom_normal;
                                        result.instance_idx = bvh.invalid_id;
                                        result.instance_id = bvh.invalid_id;
                                        result.material_override = 0;
                                    }
                                    ray.t_far = tri_hit.t;
                                }
                            }
                            leaf_offset += 1;
                        }
                    }
                } else {
                    result.node_steps += 1;
                    const node: bvh.Qbvh8Node = loadQbvh8Node(entry);

                    var hit_entries: [bvh.qbvh8_branching]u32 = undefined;
                    var hit_dists: [bvh.qbvh8_branching]f32 = undefined;
                    var hit_count: u32 = 0;

                    var slot: u32 = 0;
                    while (slot < bvh.qbvh8_branching) : (slot += 1) {
                        const meta: u32 = node.slotMeta(slot);
                        if (meta != bvh.qbvh8_meta_empty) {
                            const child_box: bvh.Bounds3 = node.slotBounds(slot);
                            const t_enter: f32 = intersectSlabDynamic(mode, trav, child_box, ray.t_near, ray.t_far);
                            if (t_enter >= ray.t_near) {
                                if (bvh.isQbvh8LeafMeta(meta)) {
                                    const first_item: u32 = node.tri_base_idx + bvh.qbvh8LeafPrimOffset(meta);
                                    const item_count: u32 = bvh.qbvh8LeafPrimCount(meta);
                                    hit_entries[hit_count] = bvh.packQbvh8LeafStackEntry(first_item, item_count);
                                    hit_dists[hit_count] = t_enter;
                                    hit_count += 1;
                                } else if (bvh.isQbvh8InternalMeta(meta)) {
                                    hit_entries[hit_count] = node.child_base_idx + bvh.qbvh8InternalChildOffset(meta);
                                    hit_dists[hit_count] = t_enter;
                                    hit_count += 1;
                                }
                            }
                        }
                    }

                    if (hit_count > 0) {
                        if (comptime !is_occluded) {
                            // Insertion-sort descending by `t_enter` (farthest pushed first, nearest popped first).
                            var sort_i: u32 = 1;
                            while (sort_i < hit_count) : (sort_i += 1) {
                                const key_entry: u32 = hit_entries[sort_i];
                                const key_dist: f32 = hit_dists[sort_i];
                                var j: u32 = sort_i;
                                var keep_shifting: bool = true;
                                while (j > 0 and keep_shifting) {
                                    if (hit_dists[j - 1] < key_dist) {
                                        hit_entries[j] = hit_entries[j - 1];
                                        hit_dists[j] = hit_dists[j - 1];
                                        j -= 1;
                                    } else {
                                        keep_shifting = false;
                                    }
                                }
                                hit_entries[j] = key_entry;
                                hit_dists[j] = key_dist;
                            }

                            var push_i: u32 = 0;
                            while (push_i < hit_count) : (push_i += 1) {
                                if (stack_top < gpu_stack_capacity) {
                                    stack_entry[stack_top] = hit_entries[push_i];
                                    stack_dist[stack_top] = hit_dists[push_i];
                                    stack_top += 1;
                                } else {
                                    result.stack_overflows += 1;
                                }
                            }
                        } else {
                            // Push in reverse slot order so slot 0 (densest subtree) sits on top of the LIFO stack.
                            var push_k: u32 = hit_count;
                            while (push_k > 0) {
                                push_k -= 1;
                                if (stack_top < gpu_stack_capacity) {
                                    stack_entry[stack_top] = hit_entries[push_k];
                                    stack_dist[stack_top] = hit_dists[push_k];
                                    stack_top += 1;
                                } else {
                                    result.stack_overflows += 1;
                                }
                            }
                        }
                    }
                }
            }

            if (active_has_inst and stack_top <= tlas_stack_mark) {
                in_blas = false;
                active_has_inst = false;
                active_inst_idx = bvh.invalid_id;
                world_ray.t_far = ray.t_far;
                ray = world_ray;
                trav = GpuSlabRay.init(world_ray);
            }
        }

        keep_traversing = (stack_top > 0) or (!in_blas and pending_inst_next < pending_inst_end);
    }

    return result;
}

/// Loop-invariant traversal settings hoisted once from `Params` before the path
/// or direct loop so `dispatchTrace` performs zero uniform-buffer reads per bounce.
const TraceConfig = struct {
    root_idx: u32,
    node_count: u32,
    tlas_enabled: bool,
    mode: bvh.RobustMode,
    cull_primary: bvh.BackfaceCull,

    inline fn load() TraceConfig {
        return .{
            .root_idx = P.tlas_root,
            .node_count = P.node_count,
            .tlas_enabled = P.tlas_enabled != 0,
            .mode = if (P.robust_mode == 0)
                .fast_moeller
            else if (P.robust_mode == 2)
                .robust_woop
            else
                .robust_pluecker,
            .cull_primary = if (P.use_backface_cull != 0) .cull_back else .none,
        };
    }
};

/// Comptime-specialized dispatch wrapper around `traceBvh2Gpu` and `traceQbvh8Gpu`:
/// specializes on both `node_format` (`.bvh2` vs `.qbvh8`) and `query_kind`
/// (`.closest` vs `.occluded`), passing warp-uniform `mode` and `cull` at runtime.
inline fn dispatchTrace(
    comptime node_format: bvh.NodeFormat,
    comptime query_kind: bvh.QueryKind,
    cfg: TraceConfig,
    ray: bvh.TraceRay,
) GpuHit {
    // Shadow rays always test both sides so thin single-sided walls cast shadows.
    const cull: bvh.BackfaceCull = if (comptime query_kind == .closest) cfg.cull_primary else .none;
    return switch (node_format) {
        .bvh2 => traceBvh2Gpu(
            query_kind,
            cfg.mode,
            cull,
            cfg.root_idx,
            cfg.node_count,
            cfg.tlas_enabled,
            bvh.default_instance_mask,
            ray,
        ),
        .qbvh8 => traceQbvh8Gpu(
            query_kind,
            cfg.mode,
            cull,
            cfg.root_idx,
            cfg.node_count,
            cfg.tlas_enabled,
            bvh.default_instance_mask,
            ray,
        ),
    };
}

/// Per-pixel telemetry accumulated in local registers across all path bounces and
/// shadow rays, then flushed ONCE per pixel via `flushPixelStats` (zero global
/// atomics inside the path/shadow inner loops, zero workgroup barriers, and zero
/// aggregate struct returns across WGSL functions for Adreno 7xx compatibility).
const PixelStats = struct {
    rays: u32 = 0,
    node_steps: u32 = 0,
    tri_tests: u32 = 0,
    shadow_rays: u32 = 0,
    stack_overflows: u32 = 0,
    hits: u32 = 0,
    max_node_steps: u32 = 0,
    max_tri_tests: u32 = 0,

    inline fn recordPrimary(self: *PixelStats, hit: GpuHit) void {
        self.rays += 1;
        self.node_steps += hit.node_steps;
        self.tri_tests += hit.tri_tests;
        self.stack_overflows += hit.stack_overflows;
        self.max_node_steps = @max(self.max_node_steps, hit.node_steps);
        self.max_tri_tests = @max(self.max_tri_tests, hit.tri_tests);
    }

    inline fn recordShadow(self: *PixelStats, occ: GpuHit) void {
        self.shadow_rays += 1;
        self.node_steps += occ.node_steps;
        self.tri_tests += occ.tri_tests;
        self.stack_overflows += occ.stack_overflows;
        self.max_node_steps = @max(self.max_node_steps, occ.node_steps);
        self.max_tri_tests = @max(self.max_tri_tests, occ.tri_tests);
    }
};

/// Emit one batched global atomic update for a pixel's register-accumulated
/// `PixelStats`: `stack_overflows` always flushes unconditionally across 100%
/// of pixels, while the remaining telemetry counters sample pixels matching
/// `((pixel_x ^ (pixel_y *% 17)) & P.stats_stride_mask) == 0` so interactive
/// mobile GPU frames slash L2 atomic contention on `b_stats` by up to 64x
/// while preserving exact unbiased `avgNodeSteps`/`avgTriTests` ratios.
inline fn flushPixelStats(stats: PixelStats, pixel_x: u32, pixel_y: u32) void {
    if (stats.stack_overflows > 0) {
        _ = k.atomicAdd(b_stats, stat_stack_overflows, stats.stack_overflows);
    }
    const sample_hash: u32 = pixel_x ^ (pixel_y *% 17);
    if ((sample_hash & P.stats_stride_mask) == 0) {
        if (stats.rays > 0) {
            _ = k.atomicAdd(b_stats, stat_rays, stats.rays);
        }
        if (stats.node_steps > 0) {
            _ = k.atomicAdd(b_stats, stat_node_steps, stats.node_steps);
        }
        if (stats.tri_tests > 0) {
            _ = k.atomicAdd(b_stats, stat_tri_tests, stats.tri_tests);
        }
        if (stats.shadow_rays > 0) {
            _ = k.atomicAdd(b_stats, stat_shadow_rays, stats.shadow_rays);
        }
        if (stats.hits > 0) {
            _ = k.atomicAdd(b_stats, stat_hits, stats.hits);
        }
        if (stats.max_node_steps > 0) {
            _ = k.atomicMax(b_stats, stat_max_node_steps, stats.max_node_steps);
        }
        if (stats.max_tri_tests > 0) {
            _ = k.atomicMax(b_stats, stat_max_tri_tests, stats.max_tri_tests);
        }
    }
}

/// Sanitize one radiance sample against `NaN`, `Inf`, and negative values (recording
/// rare violations into `b_stats[stat_nan_guards]`), then apply optional firefly clamping.
inline fn sanitizeSampleRadiance(raw_radiance: Vec, firefly_clamp: f32) Vec {
    const r_ok: bool = isValidRadianceChannel(raw_radiance[0]);
    const g_ok: bool = isValidRadianceChannel(raw_radiance[1]);
    const b_ok: bool = isValidRadianceChannel(raw_radiance[2]);
    var sample_r: f32 = if (r_ok) raw_radiance[0] else 0.0;
    var sample_g: f32 = if (g_ok) raw_radiance[1] else 0.0;
    var sample_b: f32 = if (b_ok) raw_radiance[2] else 0.0;
    if (!r_ok or !g_ok or !b_ok) {
        _ = k.atomicAdd(b_stats, stat_nan_guards, 1);
    }
    if (firefly_clamp > 0.0) {
        sample_r = @min(sample_r, firefly_clamp);
        sample_g = @min(sample_g, firefly_clamp);
        sample_b = @min(sample_b, firefly_clamp);
    }
    return vec(sample_r, sample_g, sample_b);
}

/// Write or accumulate `added_samples` worth of already-sanitized HDR radiance
/// into `b_accum[pixel_index]` (tracking per-pixel sample count in `.w`).
inline fn storeAccumulatedSamples(
    pixel_index: u32,
    radiance_sum: Vec,
    added_samples: f32,
) void {
    const should_clear: bool = P.clear_accum != 0 or P.sample_count <= 1;
    if (should_clear) {
        b_accum[pixel_index] = vec4(radiance_sum[0], radiance_sum[1], radiance_sum[2], added_samples);
    } else {
        const previous: Vec = b_accum[pixel_index];
        b_accum[pixel_index] = vec4(
            previous[0] + radiance_sum[0],
            previous[1] + radiance_sum[1],
            previous[2] + radiance_sum[2],
            previous[3] + added_samples,
        );
    }
}

/// Guard a single radiance sample against `NaN`/`Inf`/negative and accumulate into `b_accum`.
inline fn accumulatePixel(pixel_index: u32, raw_radiance: Vec) void {
    const safe_rad: Vec = sanitizeSampleRadiance(raw_radiance, 0.0);
    storeAccumulatedSamples(pixel_index, safe_rad, 1.0);
}

/// Diagnostic kernel: trace one primary ray per pixel in the active tile and
/// accumulate analytic sky + floor checkerboard radiance into `b_accum`.
pub fn renderTestPattern(id: u32) void {
    const tile_pixel_count: u32 = P.tile_width * P.tile_height;
    if (P.tile_width == 0 or id >= tile_pixel_count) {
        return;
    }

    const local_x: u32 = id % P.tile_width;
    const local_y: u32 = id / P.tile_width;
    const pixel_x: u32 = P.tile_x + local_x;
    const pixel_y: u32 = P.tile_y + local_y;
    if (pixel_x >= P.width or pixel_y >= P.height) {
        return;
    }

    const origin: Vec = vec(P.cam_origin_x, P.cam_origin_y, P.cam_origin_z);
    const dir: Vec = pixelRayDirection(P, pixel_x, pixel_y);
    const sun_dir: Vec = vec(P.sun_dir_x, P.sun_dir_y, P.sun_dir_z);
    const radiance: Vec = skyAndFloorColor(origin, dir, sun_dir);

    const pixel_index: u32 = pixel_y * P.width + pixel_x;
    accumulatePixel(pixel_index, radiance);
    _ = k.atomicAdd(b_stats, stat_rays, 1);
}

/// Geometric and shading normal pair resolved at a triangle hit.
/// Keeping `geom_ff` (face-forward flat triangle normal) separate from `shade_n`
/// (smoothly interpolated octahedral vertex normal) lets ray origin offsets and
/// hemisphere guards prevent self-intersection and shadow-terminator artifacts.
const HitNormals = struct {
    geom_ff: Vec,
    shade_n: Vec,
    front_face: bool,
};

/// Resolve face-forward geometric normal and optional smooth octahedral vertex normal
/// at `hit` for incoming direction `ray_dir`. When `P.use_smooth_normals != 0` and
/// the hit triangle carries packed octahedral normals (`tri_meta_smooth_bit`), decodes
/// `(n0, n1, n2)` from `b_prim_meta[meta_base + 2..4]`, interpolates with barycentrics
/// `(1 - u - v, u, v)`, transforms into world space for instanced hits, and guards
/// grazing silhouettes against horizon inversion.
fn resolveHitNormals(hit: GpuHit, ray_dir: Vec) HitNormals {
    const unit_geom: Vec = normalize3(hit.geom_normal);
    const front_face: bool = dot3(unit_geom, ray_dir) < 0.0;
    const geom_ff: Vec = if (front_face) unit_geom else -unit_geom;
    var shade_n: Vec = geom_ff;

    const meta_base: u32 = hit.tri_index * bvh.tri_meta_words;
    const packed_ids: u32 = b_prim_meta[meta_base + 1];
    if (P.use_smooth_normals != 0 and (packed_ids & bvh.tri_meta_smooth_bit) != 0) {
        const n0: Vec = decodeOctahedralNormal(b_prim_meta[meta_base + 2]);
        const n1: Vec = decodeOctahedralNormal(b_prim_meta[meta_base + 3]);
        const n2: Vec = decodeOctahedralNormal(b_prim_meta[meta_base + 4]);
        const bary_w: f32 = clamp01(1.0 - hit.u - hit.v);
        var interp_n: Vec = n0 * splat(bary_w) + n1 * splat(hit.u) + n2 * splat(hit.v);
        if (hit.instance_idx != bvh.invalid_id) {
            const inst: bvh.GpuInstance = loadGpuInstance(hit.instance_idx);
            interp_n = bvh.Affine3.transformNormalFromInverse(inst.world_to_obj, interp_n, inst.det_sign);
        }
        const len_sq: f32 = dot3(interp_n, interp_n);
        if (len_sq > 1.0e-8) {
            var unit_smooth: Vec = interp_n * splat(1.0 / sqrt(len_sq));
            if (dot3(unit_smooth, geom_ff) < 0.0) {
                unit_smooth = -unit_smooth;
            }
            const view_dot: f32 = dot3(unit_smooth, -ray_dir);
            if (view_dot < 0.01) {
                unit_smooth = normalize3(unit_smooth - ray_dir * splat(0.01 - view_dot));
            }
            shade_n = unit_smooth;
        }
    }

    return .{
        .geom_ff = geom_ff,
        .shade_n = shade_n,
        .front_face = front_face,
    };
}

/// Zero-trig uniform 2D unit-disk sampler via bounded rejection in `[-1, 1]^2`
/// (expected 1.27 iterations) for thin-lens Depth-of-Field aperture sampling.
/// Kept `inline` returning `Vec` so the 2D lens offset stays in a vector register.
inline fn sampleUnitDisk(rng_state: *u32) Vec {
    var dx: f32 = randF32(rng_state) * 2.0 - 1.0;
    var dy: f32 = randF32(rng_state) * 2.0 - 1.0;
    var tries: u32 = 1;
    while (dx * dx + dy * dy >= 1.0 and tries < 12) {
        dx = randF32(rng_state) * 2.0 - 1.0;
        dy = randF32(rng_state) * 2.0 - 1.0;
        tries += 1;
    }
    return if (dx * dx + dy * dy >= 1.0) vec(0.0, 0.0, 0.0) else vec(dx, dy, 0.0);
}

/// Evaluate background sky radiance when a path ray escapes the scene geometry.
/// Written as a single-return expression so SPIR-V emits zero continuation state machines.
inline fn evalPathMissSky(ray_dir: Vec, sun_dir: Vec, prev_was_specular: bool) Vec {
    return if (P.light_kind == light_furnace)
        vec(1.0, 1.0, 1.0)
    else if (P.light_kind == light_indoor_point)
        vec(0.015, 0.018, 0.024)
    else if (P.light_kind == light_studio)
        studioSkyColor(ray_dir, sun_dir, prev_was_specular or P.enable_shadows == 0)
    else if (prev_was_specular or P.enable_shadows == 0)
        outdoorSkyColor(ray_dir, sun_dir)
    else
        outdoorSkyDomeOnly(ray_dir);
}

/// Cranley-Patterson rotated 2D R2 low-discrepancy quasi-random sample in `[0, 1)^2`
/// (Martin Roberts 2018, plastic constant `phi2 = 1.324717957244746`).
/// Distributes subpixel AA and bounce-0 area-light samples uniformly across progressive
/// frames with zero lookup tables and zero trigonometric calls.
inline fn r2Sample(
    pixel_x: u32,
    pixel_y: u32,
    sample_index: u32,
    salt: u32,
) Vec {
    const cycle_salt: u32 = salt ^ hash32(sample_index >> 10);
    const h0: u32 = hash32((pixel_x *% 1973) ^ (pixel_y *% 9277) ^ cycle_salt);
    const h1: u32 = hash32(h0 ^ 0x9E37_79B9);
    const off_x: f32 = _f32(h0 >> 8) * (1.0 / 16_777_216.0);
    const off_y: f32 = _f32(h1 >> 8) * (1.0 / 16_777_216.0);
    const n: f32 = _f32((sample_index & 1023) + 1);
    const u_raw: f32 = off_x + n * 0.7548776662;
    const v_raw: f32 = off_y + n * 0.5698402910;
    return vec(u_raw - @floor(u_raw), v_raw - @floor(v_raw), 0.0);
}

/// Veach (1995) power-heuristic (`beta = 2`) Multiple Importance Sampling weight:
/// `w(pdf_a, pdf_b) = pdf_a^2 / (pdf_a^2 + pdf_b^2)`, guaranteeing `w(a,b) + w(b,a) == 1`.
inline fn misPowerWeight(pdf_a: f32, pdf_b: f32) f32 {
    const a2: f32 = pdf_a * pdf_a;
    const b2: f32 = pdf_b * pdf_b;
    const denom: f32 = a2 + b2;
    return if (denom > 1.0e-12) (a2 / denom) else 0.0;
}

/// Duff et al. (2017) branchless, zero-trig unit tangent perpendicular to unit `n`.
inline fn buildOnbTangent(n: Vec) Vec {
    const sign: f32 = if (n[2] >= 0.0) 1.0 else -1.0;
    const a: f32 = -1.0 / (sign + n[2]);
    const b: f32 = n[0] * n[1] * a;
    return vec(1.0 + sign * n[0] * n[0] * a, sign * b, -sign * n[0]);
}

/// Schlick conductor Fresnel reflectance `F(theta) = F0 + (1 - F0) * (1 - cos(theta))^5`.
inline fn schlickFresnelVec(f0: Vec, cos_theta: f32) Vec {
    const omc: f32 = clamp01(1.0 - cos_theta);
    const omc2: f32 = omc * omc;
    const pow5: f32 = omc2 * omc2 * omc;
    return f0 + (splat(1.0) - f0) * splat(pow5);
}

/// Smith masking-shadowing helper `Lambda(cos_theta)` for isotropic GGX microfacets.
inline fn ggxLambda(cos_theta: f32, alpha: f32) f32 {
    const c: f32 = @max(cos_theta, 1.0e-4);
    const a2: f32 = alpha * alpha;
    const tan2: f32 = @max(1.0 - c * c, 0.0) / (c * c);
    return 0.5 * (sqrt(1.0 + a2 * tan2) - 1.0);
}

/// Smith single-direction GGX masking function `G1(v) = 1 / (1 + Lambda(v))`.
inline fn ggxG1(cos_theta: f32, alpha: f32) f32 {
    return 1.0 / (1.0 + ggxLambda(cos_theta, alpha));
}

/// Trowbridge-Reitz GGX normal distribution function `D(n.h)`.
inline fn ggxD(n_dot_h: f32, alpha: f32) f32 {
    const a2: f32 = alpha * alpha;
    const d: f32 = n_dot_h * n_dot_h * (a2 - 1.0) + 1.0;
    return a2 / @max(3.14159265 * d * d, 1.0e-8);
}

/// Zero-trig Heitz (2018) GGX Visible Normal Distribution Function (VNDF) sampler:
/// draws a visible microfacet half-vector in world space using `sampleUnitDisk`
/// (zero `sin`/`cos`) so grazing-angle rough-metal weights stay strictly bounded in `[0, 1]`.
fn sampleGgxVndfWorld(
    wo_world: Vec,
    n_world: Vec,
    alpha: f32,
    rng_state: *u32,
) Vec {
    const t_axis: Vec = buildOnbTangent(n_world);
    const b_axis: Vec = cross(n_world, t_axis);
    const ve: Vec = vec(
        dot3(wo_world, t_axis),
        dot3(wo_world, b_axis),
        @max(dot3(wo_world, n_world), 1.0e-4),
    );
    const vh: Vec = normalize3(vec(alpha * ve[0], alpha * ve[1], ve[2]));
    const lensq: f32 = vh[0] * vh[0] + vh[1] * vh[1];
    const t1: Vec = if (lensq > 1.0e-7)
        vec(-vh[1], vh[0], 0.0) * splat(1.0 / sqrt(lensq))
    else
        vec(1.0, 0.0, 0.0);
    const t2: Vec = cross(vh, t1);

    const disk: Vec = sampleUnitDisk(rng_state);
    const p1: f32 = disk[0];
    const p2: f32 = disk[1];
    const s: f32 = 0.5 * (1.0 + vh[2]);
    const p2_proj: f32 = (1.0 - s) * sqrt(@max(1.0 - p1 * p1, 0.0)) + s * p2;
    const nh_z: f32 = sqrt(@max(1.0 - p1 * p1 - p2_proj * p2_proj, 0.0));
    const nh: Vec = t1 * splat(p1) + t2 * splat(p2_proj) + vh * splat(nh_z);
    const ne: Vec = normalize3(vec(alpha * nh[0], alpha * nh[1], @max(nh[2], 0.0)));
    return normalize3(t_axis * splat(ne[0]) + b_axis * splat(ne[1]) + n_world * splat(ne[2]));
}

/// Pack linear `[0, 1]` albedo RGB into bits `0..23` and material class tag (`0..255`) into bits `24..31`.
inline fn packAlbedoAndTag(albedo: Vec, tag: u32) u32 {
    const r: u32 = @trunc(clamp01(albedo[0]) * 255.0 + 0.5);
    const g_ch: u32 = @trunc(clamp01(albedo[1]) * 255.0 + 0.5);
    const b: u32 = @trunc(clamp01(albedo[2]) * 255.0 + 0.5);
    return (r & 0xFF) | ((g_ch & 0xFF) << 8) | ((b & 0xFF) << 16) | ((tag & 0xFF) << 24);
}

/// Unpack linear `[0, 1]` RGB albedo stored in the low 24 bits of a G-buffer word.
inline fn unpackGbufferAlbedo(packed_word: u32) Vec {
    return vec(
        _f32(packed_word & 0xFF) * (1.0 / 255.0),
        _f32((packed_word >> 8) & 0xFF) * (1.0 / 255.0),
        _f32((packed_word >> 16) & 0xFF) * (1.0 / 255.0),
    );
}

/// Write persistent primary-hit G-buffer features (`oct_normal`, `ordered_depth`, `albedo|tag`)
/// into `b_display[P.gbuf_base + pixel_index * 3]` for the G-buffer SVGF wavelet denoiser.
fn writePrimaryGbuffer(
    pixel_index: u32,
    hit_flag: u32,
    shade_n: Vec,
    hit_t: f32,
    albedo: Vec,
    mat_kind: u32,
) void {
    const g_base: u32 = P.gbuf_base + pixel_index * gbuf_u32_stride;
    if (hit_flag == 0) {
        b_display[g_base + 0] = 0;
        b_display[g_base + 1] = 0xFFFF_FFFF;
        b_display[g_base + 2] = gbuf_sky_tag << 24;
    } else {
        b_display[g_base + 0] = encodeOctahedralNormal(shade_n);
        b_display[g_base + 1] = floatToOrderedU32(hit_t);
        b_display[g_base + 2] = packAlbedoAndTag(albedo, mat_kind);
    }
}

/// Wavefront Stage 1: generate one primary camera ray per active tile pixel (R2 QMC jittered
/// + optional thin-lens Depth of Field in Path GI mode, unjittered in Direct/Debug modes)
/// and initialize per-pixel Wavefront path state in the tails of `b_accum` and `b_display`.
pub fn wfInitRays(id: u32) void {
    const tile_pixel_count: u32 = P.tile_width * P.tile_height;
    if (P.tile_width == 0 or id >= tile_pixel_count) {
        return;
    }

    const u_base: u32 = P.wf_u32_base + id * wf_u32_stride;
    const v_base: u32 = P.wf_vec_base + id * wf_vec_stride;
    const local_x: u32 = id % P.tile_width;
    const local_y: u32 = id / P.tile_width;
    const pixel_x: u32 = P.tile_x + local_x;
    const pixel_y: u32 = P.tile_y + local_y;
    if (pixel_x >= P.width or pixel_y >= P.height) {
        b_display[u_base + wf_u32_flags] = 0;
        return;
    }

    const cam_origin: Vec = vec(P.cam_origin_x, P.cam_origin_y, P.cam_origin_z);
    const is_path_mode: bool = P.debug_view == debug_shaded and P.integrator_mode == integrator_path_trace;

    var rng: u32 = 0;
    var ray_origin: Vec = cam_origin;
    var ray_dir: Vec = vec(0.0, 0.0, -1.0);
    if (is_path_mode) {
        rng = seedPixelRng(pixel_x, pixel_y, P.sample_count);
        const lock_gbuf_sample: bool = P.sample_count <= 1 or P.clear_accum != 0;
        const aa_qmc: Vec = r2Sample(pixel_x, pixel_y, P.sample_count, 0x243F_6A88);
        const jitter_x: f32 = if (lock_gbuf_sample) 0.00137 else (aa_qmc[0] - 0.5);
        const jitter_y: f32 = if (lock_gbuf_sample) -0.00193 else (aa_qmc[1] - 0.5);
        const primary_dir: Vec = pixelRayDirectionJittered(P, pixel_x, pixel_y, jitter_x, jitter_y);
        ray_dir = primary_dir;
        if (P.dof_aperture > 1.0e-5 and !lock_gbuf_sample) {
            const disk: Vec = sampleUnitDisk(&rng);
            const cam_right: Vec = normalize3(vec(P.pixel_step_right_x, P.pixel_step_right_y, P.pixel_step_right_z));
            const cam_down: Vec = normalize3(vec(P.pixel_step_down_x, P.pixel_step_down_y, P.pixel_step_down_z));
            const focus_dist: f32 = @max(P.dof_focus_dist, 0.25);
            const focal_point: Vec = cam_origin + primary_dir * splat(focus_dist);
            const lens_offset: Vec = cam_right * splat(disk[0] * P.dof_aperture) +
                cam_down * splat(disk[1] * P.dof_aperture);
            ray_origin = cam_origin + lens_offset;
            ray_dir = normalize3(focal_point - ray_origin);
        }
    } else {
        ray_dir = pixelRayDirectionJittered(P, pixel_x, pixel_y, 0.0, 0.0);
    }

    b_accum[v_base + wf_vec_ray_origin] = vec4(ray_origin[0], ray_origin[1], ray_origin[2], 1.0e-4);
    b_accum[v_base + wf_vec_ray_dir] = vec4(ray_dir[0], ray_dir[1], ray_dir[2], 1.0e5);
    b_accum[v_base + wf_vec_throughput] = vec4(1.0, 1.0, 1.0, 0.0);
    b_accum[v_base + wf_vec_radiance] = vec4(0.0, 0.0, 0.0, 0.0);
    b_display[u_base + wf_u32_rng] = rng;
    b_display[u_base + wf_u32_flags] = wf_flag_alive | wf_flag_prev_specular;
}

/// Wavefront Stage 2 (closest-hit ray trace): trace ONE active ray per thread with
/// zero outer bounce loop and zero BSDF/material code, maximizing GPU warp occupancy
/// and keeping each compiled traversal shader compact and register-light.
inline fn wfTraceTile(comptime node_format: bvh.NodeFormat, id: u32) void {
    const tile_pixel_count: u32 = P.tile_width * P.tile_height;
    if (P.tile_width == 0 or id >= tile_pixel_count) {
        return;
    }

    const u_base: u32 = P.wf_u32_base + id * wf_u32_stride;
    const flags: u32 = b_display[u_base + wf_u32_flags];
    if ((flags & wf_flag_alive) == 0) {
        return;
    }

    const v_base: u32 = P.wf_vec_base + id * wf_vec_stride;
    const ro_pack: Vec = b_accum[v_base + wf_vec_ray_origin];
    const rd_pack: Vec = b_accum[v_base + wf_vec_ray_dir];
    const ray: bvh.TraceRay = .{
        .origin = vec(ro_pack[0], ro_pack[1], ro_pack[2]),
        .dir = vec(rd_pack[0], rd_pack[1], rd_pack[2]),
        .t_near = ro_pack[3],
        .t_far = rd_pack[3],
    };

    const cfg: TraceConfig = .load();
    const hit: GpuHit = dispatchTrace(node_format, .closest, cfg, ray);

    b_accum[v_base + wf_vec_hit_or_shadow_contrib] = vec4(
        hit.geom_normal[0],
        hit.geom_normal[1],
        hit.geom_normal[2],
        hit.t,
    );
    b_accum[v_base + wf_vec_hit_uv] = vec4(hit.u, hit.v, 0.0, 0.0);
    b_display[u_base + wf_u32_tri_index] = hit.tri_index;
    b_display[u_base + wf_u32_instance_idx] = hit.instance_idx;
    b_display[u_base + wf_u32_node_steps] = hit.node_steps;
    b_display[u_base + wf_u32_tri_tests] = hit.tri_tests;
    b_display[u_base + wf_u32_hit_flag] = if (hit.hit) 1 else 0;

    const pixel_x: u32 = P.tile_x + (id % P.tile_width);
    const pixel_y: u32 = P.tile_y + (id / P.tile_width);
    var stats: PixelStats = .{};
    stats.recordPrimary(hit);
    if (hit.hit) {
        stats.hits = 1;
    }
    flushPixelStats(stats, pixel_x, pixel_y);
}

/// Wavefront Stage 4 (any-hit NEE / direct shadow ray trace): trace ONE `.occluded`
/// shadow ray per active shadow request with zero outer bounce loop and zero sorting/normal
/// overhead, adding unoccluded `shadow_contrib` directly into per-pixel `radiance`.
inline fn wfShadowTile(comptime node_format: bvh.NodeFormat, id: u32) void {
    const tile_pixel_count: u32 = P.tile_width * P.tile_height;
    if (P.tile_width == 0 or id >= tile_pixel_count) {
        return;
    }

    const u_base: u32 = P.wf_u32_base + id * wf_u32_stride;
    const flags: u32 = b_display[u_base + wf_u32_flags];
    if ((flags & wf_flag_has_shadow) == 0) {
        return;
    }

    const v_base: u32 = P.wf_vec_base + id * wf_vec_stride;
    const so_pack: Vec = b_accum[v_base + wf_vec_shadow_origin];
    const sd_pack: Vec = b_accum[v_base + wf_vec_shadow_dir];
    const shadow_ray: bvh.TraceRay = .{
        .origin = vec(so_pack[0], so_pack[1], so_pack[2]),
        .dir = vec(sd_pack[0], sd_pack[1], sd_pack[2]),
        .t_near = so_pack[3],
        .t_far = sd_pack[3],
    };

    const cfg: TraceConfig = .load();
    const occ: GpuHit = dispatchTrace(node_format, .occluded, cfg, shadow_ray);

    if (!occ.hit) {
        const contrib: Vec = b_accum[v_base + wf_vec_hit_or_shadow_contrib];
        const prev_rad: Vec = b_accum[v_base + wf_vec_radiance];
        b_accum[v_base + wf_vec_radiance] = vec4(
            prev_rad[0] + contrib[0],
            prev_rad[1] + contrib[1],
            prev_rad[2] + contrib[2],
            0.0,
        );
    }
    b_display[u_base + wf_u32_flags] = flags & ~wf_flag_has_shadow;

    const pixel_x: u32 = P.tile_x + (id % P.tile_width);
    const pixel_y: u32 = P.tile_y + (id / P.tile_width);
    var stats: PixelStats = .{};
    stats.recordShadow(occ);
    flushPixelStats(stats, pixel_x, pixel_y);
}

/// Wavefront closest-hit traversal kernel for 32-byte binary `BVH2` trees.
pub fn wfTraceBvh2(id: u32) void {
    wfTraceTile(.bvh2, id);
}

/// Wavefront closest-hit traversal kernel for 96-byte 8-wide quantized `QBVH8` trees.
pub fn wfTraceQbvh8(id: u32) void {
    wfTraceTile(.qbvh8, id);
}

/// Wavefront any-hit `.occluded` shadow traversal kernel for 32-byte `BVH2` trees.
pub fn wfShadowBvh2(id: u32) void {
    wfShadowTile(.bvh2, id);
}

/// Wavefront any-hit `.occluded` shadow traversal kernel for 96-byte `QBVH8` trees.
pub fn wfShadowQbvh8(id: u32) void {
    wfShadowTile(.qbvh8, id);
}

/// Rec. 709 linear luminance `0.2126 R + 0.7152 G + 0.0722 B` (clamped `>= 0`).
inline fn luminance3(c: Vec) f32 {
    return @max(c[0] * 0.2126 + c[1] * 0.7152 + c[2] * 0.0722, 0.0);
}

/// Wavefront Stage 3 (Path GI material evaluation): evaluate all four physical BSDFs
/// (`material_emissive`, Heitz GGX VNDF `material_metal` + MIS NEE, `material_dielectric`,
/// and `material_diffuse` + R2 QMC / Veach Power-Heuristic MIS NEE), write the persistent
/// primary-hit G-buffer on `bounce == 0`, and apply Russian Roulette with zero BVH traversal
/// code in the shader.
pub fn wfShadeBounce(id: u32) void {
    const tile_pixel_count: u32 = P.tile_width * P.tile_height;
    if (P.tile_width == 0 or id >= tile_pixel_count) {
        return;
    }

    const u_base: u32 = P.wf_u32_base + id * wf_u32_stride;
    const flags: u32 = b_display[u_base + wf_u32_flags];
    if ((flags & wf_flag_alive) == 0) {
        return;
    }

    const local_x: u32 = id % P.tile_width;
    const local_y: u32 = id / P.tile_width;
    const pixel_x: u32 = P.tile_x + local_x;
    const pixel_y: u32 = P.tile_y + local_y;
    const pixel_index: u32 = pixel_y * P.width + pixel_x;

    const v_base: u32 = P.wf_vec_base + id * wf_vec_stride;
    const ro_pack: Vec = b_accum[v_base + wf_vec_ray_origin];
    const rd_pack: Vec = b_accum[v_base + wf_vec_ray_dir];
    const ray_origin: Vec = vec(ro_pack[0], ro_pack[1], ro_pack[2]);
    const ray_dir: Vec = vec(rd_pack[0], rd_pack[1], rd_pack[2]);
    const throughput_pack: Vec = b_accum[v_base + wf_vec_throughput];
    var throughput: Vec = vec(throughput_pack[0], throughput_pack[1], throughput_pack[2]);
    const prev_bsdf_pdf: f32 = throughput_pack[3];
    var radiance: Vec = b_accum[v_base + wf_vec_radiance];
    var rng: u32 = b_display[u_base + wf_u32_rng];
    const bounce: u32 = (flags >> wf_bounce_shift) & wf_bounce_mask;
    var prev_was_specular: bool = (flags & wf_flag_prev_specular) != 0;
    const sun_dir: Vec = normalize3(vec(P.sun_dir_x, P.sun_dir_y, P.sun_dir_z));

    const hit_flag: u32 = b_display[u_base + wf_u32_hit_flag];
    const write_gbuf: bool = bounce == 0 and (P.sample_count <= 1 or P.clear_accum != 0);
    if (hit_flag == 0) {
        if (write_gbuf) {
            writePrimaryGbuffer(pixel_index, 0, vec(0.0, 1.0, 0.0), 1.0e5, vec(0.0, 0.0, 0.0), gbuf_sky_tag);
        }
        var miss_contrib: Vec = throughput * evalPathMissSky(ray_dir, sun_dir, prev_was_specular);
        if (bounce > 0 and P.firefly_clamp > 0.0) {
            miss_contrib = vec(
                @min(miss_contrib[0], P.firefly_clamp),
                @min(miss_contrib[1], P.firefly_clamp),
                @min(miss_contrib[2], P.firefly_clamp),
            );
        }
        radiance = radiance + miss_contrib;
        b_accum[v_base + wf_vec_radiance] = vec4(radiance[0], radiance[1], radiance[2], 0.0);
        b_display[u_base + wf_u32_flags] = 0;
        return;
    }

    const inv_pi: f32 = 0.318309886;
    const hit_geom_pack: Vec = b_accum[v_base + wf_vec_hit_or_shadow_contrib];
    const hit_uv_pack: Vec = b_accum[v_base + wf_vec_hit_uv];
    const tri_index: u32 = b_display[u_base + wf_u32_tri_index];
    const instance_idx: u32 = b_display[u_base + wf_u32_instance_idx];

    var material_override: u32 = 0;
    if (instance_idx != bvh.invalid_id) {
        material_override = loadGpuInstance(instance_idx).material_override;
    }

    const hit: GpuHit = .{
        .hit = true,
        .t = hit_geom_pack[3],
        .u = hit_uv_pack[0],
        .v = hit_uv_pack[1],
        .geom_normal = vec(hit_geom_pack[0], hit_geom_pack[1], hit_geom_pack[2]),
        .tri_index = tri_index,
        .instance_idx = instance_idx,
        .material_override = material_override,
    };

    const meta_base: u32 = hit.tri_index * bvh.tri_meta_words;
    const packed_ids: u32 = b_prim_meta[meta_base + 1];
    const tri_material_id: u32 = packed_ids & 0xFFFF;
    const material_id: u32 = if (material_override > 0) material_override - 1 else tri_material_id;

    const hit_n: HitNormals = resolveHitNormals(hit, ray_dir);
    const hit_pos: Vec = ray_origin + ray_dir * splat(hit.t);
    const mat: Material = loadMaterial(material_id);
    const has_any_tex: bool = mat.base_color_rect[2] > 0.0 or
        mat.mr_rect[2] > 0.0 or
        mat.emissive_rect[2] > 0.0;
    const hit_uv: Vec = if (has_any_tex) resolveHitUv(hit) else vec(0.0, 0.0, 0.0);

    var eff_albedo: Vec = mat.albedo;
    if (mat.base_color_rect[2] > 0.0) {
        eff_albedo = eff_albedo * sampleAtlasBilinear(mat.base_color_rect, hit_uv, true);
    }
    var eff_roughness: f32 = mat.roughness;
    var eff_metallic: f32 = mat.metallic;
    if (mat.mr_rect[2] > 0.0) {
        const mr_sample: Vec = sampleAtlasBilinear(mat.mr_rect, hit_uv, false);
        eff_roughness = clamp01(eff_roughness * mr_sample[1]);
        eff_metallic = clamp01(eff_metallic * mr_sample[2]);
    }
    var eff_emissive: Vec = mat.emission;
    if (mat.emissive_rect[2] > 0.0) {
        eff_emissive = eff_emissive * sampleAtlasBilinear(mat.emissive_rect, hit_uv, true);
    }

    var bounce_contrib: Vec = vec(0.0, 0.0, 0.0);
    var active_kind: u32 = mat.kind;
    var spec_f0: Vec = eff_albedo;
    var spec_weight: f32 = 1.0;
    var diff_albedo: Vec = eff_albedo;
    var gbuf_kind: u32 = mat.kind;

    if (mat.kind == material_principled) {
        const emit_lum: f32 = luminance3(eff_emissive);
        if (emit_lum > 1.0e-5) {
            bounce_contrib = throughput * eff_emissive;
        }
        gbuf_kind = if (emit_lum > 0.25)
            material_emissive
        else if (eff_metallic >= 0.5)
            material_metal
        else
            material_diffuse;

        const cos_v: f32 = clamp01(dot3(-ray_dir, hit_n.shade_n));
        const omc: f32 = 1.0 - cos_v;
        const omc2: f32 = omc * omc;
        const fresnel_d: f32 = 0.04 + 0.96 * (omc2 * omc2 * omc);
        const p_spec: f32 = clamp(eff_metallic + (1.0 - eff_metallic) * fresnel_d, 0.05, 1.0);
        if (randF32(&rng) < p_spec) {
            active_kind = material_metal;
            spec_f0 = lerp(vec(0.04, 0.04, 0.04), eff_albedo, eff_metallic);
            spec_weight = 1.0 / p_spec;
        } else {
            active_kind = material_diffuse;
            const diff_scale: f32 = ((1.0 - eff_metallic) * (1.0 - fresnel_d)) / @max(1.0 - p_spec, 1.0e-4);
            diff_albedo = eff_albedo * splat(diff_scale);
        }
    }

    if (write_gbuf) {
        writePrimaryGbuffer(pixel_index, 1, hit_n.shade_n, hit.t, eff_albedo, gbuf_kind);
    }
    const shadow_origin: Vec = hit_pos + hit_n.geom_ff * splat(1.0e-3);

    var next_origin: Vec = ray_origin;
    var next_dir: Vec = ray_dir;
    var next_bsdf_pdf: f32 = 0.0;
    var shadow_ray_dir: Vec = vec(0.0, 1.0, 0.0);
    var shadow_t_far: f32 = 1.0e5;
    var shadow_contrib: Vec = vec(0.0, 0.0, 0.0);
    var has_shadow: bool = false;
    var alive: bool = true;

    if (active_kind == material_emissive) {
        const direct_hit: bool = prev_was_specular or
            P.enable_shadows == 0 or
            P.light_kind != light_indoor_point;
        if (direct_hit) {
            bounce_contrib = throughput * eff_emissive;
        } else {
            // Veach Power-Heuristic MIS weight for a diffuse or rough-metal BSDF ray
            // hitting the horizontal ceiling area light (matches NEE PDF identically).
            const light_cos: f32 = ray_dir[1];
            if (light_cos > 1.0e-4 and prev_bsdf_pdf > 1.0e-6) {
                const half_ext: f32 = @max(P.light_half_extent, 0.02);
                const area: f32 = (2.0 * half_ext) * (2.0 * half_ext);
                const pdf_nee: f32 = @max(hit.t * hit.t, 0.04) / (area * light_cos);
                const mis_w: f32 = misPowerWeight(prev_bsdf_pdf, pdf_nee);
                bounce_contrib = throughput * eff_emissive * splat(mis_w);
            }
        }
        alive = false;
    } else if (active_kind == material_metal) {
        const r_clamped: f32 = clamp01(eff_roughness);
        const wo: Vec = -ray_dir;
        if (r_clamped < 0.02) {
            // Perfect mirror conductor or smooth dielectric coat: exact delta reflection.
            var reflected: Vec = reflect3(ray_dir, hit_n.shade_n);
            const refl_geom_dot: f32 = dot3(reflected, hit_n.geom_ff);
            if (refl_geom_dot < 0.01) {
                reflected = normalize3(reflected + hit_n.geom_ff * splat(0.01 - refl_geom_dot));
            }
            if (mat.kind == material_principled) {
                const cos_v: f32 = clamp01(dot3(wo, hit_n.shade_n));
                throughput = throughput * schlickFresnelVec(spec_f0, cos_v) * splat(spec_weight);
            } else {
                throughput = throughput * spec_f0;
            }
            next_origin = shadow_origin;
            next_dir = normalize3(reflected);
            prev_was_specular = true;
            next_bsdf_pdf = 0.0;
        } else {
            // Heitz (2018) GGX VNDF microfacet specular + explicit MIS NEE for rough conductors/coats.
            const alpha: f32 = clamp(r_clamped * r_clamped, 0.0004, 1.0);
            const n_dot_v: f32 = @max(dot3(wo, hit_n.shade_n), 1.0e-4);
            const use_metal_nee: bool = r_clamped >= 0.05 and
                P.enable_shadows != 0 and
                P.light_kind != light_furnace;
            if (use_metal_nee) {
                var nee_contrib: Vec = vec(0.0, 0.0, 0.0);
                if (P.light_kind == light_indoor_point) {
                    const half_ext: f32 = @max(P.light_half_extent, 0.02);
                    const sample_u: Vec = if (bounce == 0)
                        r2Sample(pixel_x, pixel_y, P.sample_count, 0x517C_C1B7)
                    else
                        vec(randF32(&rng), randF32(&rng), 0.0);
                    const sample_x: f32 = P.light_pos_x + (sample_u[0] * 2.0 - 1.0) * half_ext;
                    const sample_z: f32 = P.light_pos_z + (sample_u[1] * 2.0 - 1.0) * half_ext;
                    const light_pt: Vec = vec(sample_x, P.light_pos_y, sample_z);
                    const to_light: Vec = light_pt - shadow_origin;
                    const dist_sq: f32 = dot3(to_light, to_light);
                    const light_dist: f32 = sqrt(@max(dist_sq, 1.0e-8));
                    const l_dir: Vec = to_light * splat(1.0 / light_dist);
                    const n_dot_l: f32 = dot3(hit_n.shade_n, l_dir);
                    const light_cos: f32 = l_dir[1];
                    if (n_dot_l > 1.0e-4 and light_cos > 1.0e-4 and dot3(l_dir, hit_n.geom_ff) > 0.0) {
                        const h_raw: Vec = wo + l_dir;
                        const h_len_sq: f32 = dot3(h_raw, h_raw);
                        if (h_len_sq > 1.0e-8) {
                            const h_vec: Vec = h_raw * splat(1.0 / sqrt(h_len_sq));
                            const n_dot_h: f32 = @max(dot3(hit_n.shade_n, h_vec), 1.0e-4);
                            const v_dot_h: f32 = @max(dot3(wo, h_vec), 1.0e-4);
                            const d_val: f32 = ggxD(n_dot_h, alpha);
                            const g2: f32 = 1.0 / (1.0 + ggxLambda(n_dot_v, alpha) + ggxLambda(n_dot_l, alpha));
                            const fresnel: Vec = schlickFresnelVec(spec_f0, v_dot_h);
                            const brdf_cos: Vec = fresnel * splat((d_val * g2 * spec_weight) / (4.0 * n_dot_v));
                            const area: f32 = (2.0 * half_ext) * (2.0 * half_ext);
                            const pdf_nee: f32 = @max(dist_sq, 0.04) / (area * light_cos);
                            const pdf_bsdf: f32 = (ggxG1(n_dot_v, alpha) * d_val) / (4.0 * n_dot_v);
                            const mis_w: f32 = misPowerWeight(pdf_nee, pdf_bsdf);
                            const lamp_mat: Material = loadMaterial(3);
                            nee_contrib = throughput * brdf_cos * lamp_mat.emission * splat(mis_w / pdf_nee);
                            shadow_ray_dir = l_dir;
                            shadow_t_far = @max(light_dist - 2.0e-3, 1.0e-4);
                            has_shadow = true;
                        }
                    }
                } else {
                    const key_jitter: f32 = if (P.light_kind == light_studio) 0.14 else 0.024;
                    const jittered_sun: Vec = normalize3(sun_dir + sampleUnitSphere(&rng) * splat(key_jitter));
                    const n_dot_l: f32 = dot3(hit_n.shade_n, jittered_sun);
                    if (n_dot_l > 1.0e-4 and dot3(jittered_sun, hit_n.geom_ff) > 0.0) {
                        const h_raw: Vec = wo + jittered_sun;
                        const h_len_sq: f32 = dot3(h_raw, h_raw);
                        if (h_len_sq > 1.0e-8) {
                            const h_vec: Vec = h_raw * splat(1.0 / sqrt(h_len_sq));
                            const n_dot_h: f32 = @max(dot3(hit_n.shade_n, h_vec), 1.0e-4);
                            const v_dot_h: f32 = @max(dot3(wo, h_vec), 1.0e-4);
                            const d_val: f32 = @min(ggxD(n_dot_h, alpha), 32.0);
                            const g2: f32 = 1.0 / (1.0 + ggxLambda(n_dot_v, alpha) + ggxLambda(n_dot_l, alpha));
                            const fresnel: Vec = schlickFresnelVec(spec_f0, v_dot_h);
                            const brdf_cos: Vec = fresnel * splat((d_val * g2 * spec_weight) / (4.0 * n_dot_v));
                            const key_rad: Vec = if (P.light_kind == light_studio)
                                vec(3.1, 2.85, 2.50)
                            else
                                vec(2.6, 2.35, 1.95);
                            nee_contrib = throughput * brdf_cos * key_rad;
                            shadow_ray_dir = jittered_sun;
                            shadow_t_far = 1.0e5;
                            has_shadow = true;
                        }
                    }
                }
                if (has_shadow) {
                    if (bounce > 0 and P.firefly_clamp > 0.0) {
                        nee_contrib = vec(
                            @min(nee_contrib[0], P.firefly_clamp),
                            @min(nee_contrib[1], P.firefly_clamp),
                            @min(nee_contrib[2], P.firefly_clamp),
                        );
                    }
                    shadow_contrib = nee_contrib;
                }
            }

            const h_sample: Vec = sampleGgxVndfWorld(wo, hit_n.shade_n, alpha, &rng);
            const wi: Vec = normalize3(reflect3(ray_dir, h_sample));
            const n_dot_l: f32 = dot3(wi, hit_n.shade_n);
            if (dot3(wi, hit_n.geom_ff) > 0.0 and n_dot_l > 1.0e-4) {
                const n_dot_h: f32 = @max(dot3(hit_n.shade_n, h_sample), 1.0e-4);
                const v_dot_h: f32 = @max(dot3(wo, h_sample), 1.0e-4);
                const fresnel: Vec = schlickFresnelVec(spec_f0, v_dot_h);
                const lv: f32 = ggxLambda(n_dot_v, alpha);
                const ll: f32 = ggxLambda(n_dot_l, alpha);
                const g_ratio: f32 = (1.0 + lv) / (1.0 + lv + ll);
                throughput = throughput * fresnel * splat(g_ratio * spec_weight);
                next_origin = shadow_origin;
                next_dir = wi;
                next_bsdf_pdf = (ggxG1(n_dot_v, alpha) * ggxD(n_dot_h, alpha)) / (4.0 * n_dot_v);
                prev_was_specular = !use_metal_nee;
            } else {
                alive = false;
            }
        }
    } else if (active_kind == material_dielectric) {
        // Beer-Lambert volumetric absorption (`KHR_materials_volume`) along interior glass segments.
        if (!hit_n.front_face and mat.has_volume) {
            const atten: Vec = vec(
                exp(-mat.sigma_a[0] * hit.t),
                exp(-mat.sigma_a[1] * hit.t),
                exp(-mat.sigma_a[2] * hit.t),
            );
            throughput = throughput * atten;
        }

        const ior: f32 = @max(mat.ior, 1.0001);
        const eta_ratio: f32 = if (hit_n.front_face) (1.0 / ior) else ior;
        const cos_theta: f32 = clamp01(dot3(-ray_dir, hit_n.shade_n));
        const sin2_theta: f32 = @max(1.0 - cos_theta * cos_theta, 0.0);
        const k_refract: f32 = 1.0 - eta_ratio * eta_ratio * sin2_theta;

        const r0_root: f32 = (1.0 - ior) / (1.0 + ior);
        const r0: f32 = r0_root * r0_root;
        const one_minus_cos: f32 = 1.0 - cos_theta;
        const omc2: f32 = one_minus_cos * one_minus_cos;
        const fresnel: f32 = r0 + (1.0 - r0) * (omc2 * omc2 * one_minus_cos);

        const do_reflect: bool = (k_refract < 0.0) or (randF32(&rng) < fresnel);
        const fuzz: f32 = clamp01(eff_roughness) * clamp01(eff_roughness);
        if (do_reflect) {
            var dir_r: Vec = reflect3(ray_dir, hit_n.shade_n);
            const g_dot: f32 = dot3(dir_r, hit_n.geom_ff);
            if (g_dot < 0.01) {
                dir_r = normalize3(dir_r + hit_n.geom_ff * splat(0.01 - g_dot));
            }
            if (fuzz > 1.0e-5) {
                const cand: Vec = dir_r + sampleUnitSphere(&rng) * splat(fuzz);
                if (dot3(cand, hit_n.geom_ff) > 0.0) {
                    dir_r = cand;
                }
            }
            next_origin = shadow_origin;
            next_dir = normalize3(dir_r);
        } else {
            var dir_t: Vec = refract3(ray_dir, hit_n.shade_n, eta_ratio);
            const g_dot: f32 = dot3(dir_t, hit_n.geom_ff);
            if (g_dot > -0.01) {
                dir_t = normalize3(dir_t - hit_n.geom_ff * splat(g_dot + 0.01));
            }
            if (fuzz > 1.0e-5) {
                const cand: Vec = dir_t + sampleUnitSphere(&rng) * splat(fuzz);
                if (dot3(cand, hit_n.geom_ff) < 0.0) {
                    dir_t = cand;
                }
            }
            if (!mat.has_volume) {
                throughput = throughput * eff_albedo;
            }
            next_origin = hit_pos - hit_n.geom_ff * splat(1.0e-3);
            next_dir = normalize3(dir_t);
        }
        prev_was_specular = true;
        next_bsdf_pdf = 0.0;
    } else {
        // Lambertian diffuse BSDF + R2 QMC / Veach Power-Heuristic MIS Next Event Estimation.
        if (P.enable_shadows != 0 and P.light_kind != light_furnace) {
            var nee_contrib: Vec = vec(0.0, 0.0, 0.0);
            if (P.light_kind == light_indoor_point) {
                const half_ext: f32 = @max(P.light_half_extent, 0.02);
                const sample_u: Vec = if (bounce == 0)
                    r2Sample(pixel_x, pixel_y, P.sample_count, 0x517C_C1B7)
                else
                    vec(randF32(&rng), randF32(&rng), 0.0);
                const sample_x: f32 = P.light_pos_x + (sample_u[0] * 2.0 - 1.0) * half_ext;
                const sample_z: f32 = P.light_pos_z + (sample_u[1] * 2.0 - 1.0) * half_ext;
                const light_pt: Vec = vec(sample_x, P.light_pos_y, sample_z);
                const to_light: Vec = light_pt - shadow_origin;
                const dist_sq: f32 = dot3(to_light, to_light);
                const light_dist: f32 = sqrt(@max(dist_sq, 1.0e-8));
                const l_dir: Vec = to_light * splat(1.0 / light_dist);
                const n_dot_l: f32 = dot3(hit_n.shade_n, l_dir);
                // Ceiling light emits downward (`n_L = (0,-1,0)`), so `dot(n_L,-l_dir) = l_dir.y`.
                const light_cos: f32 = l_dir[1];
                if (n_dot_l > 0.0 and light_cos > 0.0) {
                    const area: f32 = (2.0 * half_ext) * (2.0 * half_ext);
                    const clamped_dist_sq: f32 = @max(dist_sq, 0.04);
                    const pdf_nee: f32 = clamped_dist_sq / (area * light_cos);
                    const pdf_bsdf: f32 = n_dot_l * inv_pi;
                    const mis_w: f32 = misPowerWeight(pdf_nee, pdf_bsdf);
                    const geom_term: f32 = (n_dot_l * light_cos) / clamped_dist_sq;
                    const lamp_mat: Material = loadMaterial(3);
                    nee_contrib = throughput * diff_albedo * lamp_mat.emission *
                        splat(inv_pi * area * geom_term * mis_w);
                    shadow_ray_dir = l_dir;
                    shadow_t_far = @max(light_dist - 2.0e-3, 1.0e-4);
                    has_shadow = true;
                }
            } else {
                // Soft outdoor sun disc or studio softbox key NEE (penumbra via angular jitter).
                const key_jitter: f32 = if (P.light_kind == light_studio) 0.14 else 0.024;
                const jittered_sun: Vec = normalize3(sun_dir + sampleUnitSphere(&rng) * splat(key_jitter));
                const n_dot_l: f32 = dot3(hit_n.shade_n, jittered_sun);
                if (n_dot_l > 0.0) {
                    const key_rad: Vec = if (P.light_kind == light_studio)
                        vec(3.1, 2.85, 2.50)
                    else
                        vec(2.6, 2.35, 1.95);
                    nee_contrib = throughput * diff_albedo * key_rad * splat(n_dot_l * inv_pi);
                    shadow_ray_dir = jittered_sun;
                    shadow_t_far = 1.0e5;
                    has_shadow = true;
                }
            }
            if (has_shadow) {
                if (bounce > 0 and P.firefly_clamp > 0.0) {
                    nee_contrib = vec(
                        @min(nee_contrib[0], P.firefly_clamp),
                        @min(nee_contrib[1], P.firefly_clamp),
                        @min(nee_contrib[2], P.firefly_clamp),
                    );
                }
                shadow_contrib = nee_contrib;
            }
        }

        // Exact cosine-weighted hemisphere scatter (`N + sampleUnitSphere` -> `pdf = cos(theta)/pi`).
        throughput = throughput * diff_albedo;
        const raw_scatter: Vec = hit_n.shade_n + sampleUnitSphere(&rng);
        const scatter_len_sq: f32 = dot3(raw_scatter, raw_scatter);
        var scatter_dir: Vec = if (scatter_len_sq > 1.0e-8)
            raw_scatter * splat(1.0 / sqrt(scatter_len_sq))
        else
            hit_n.shade_n;
        const scatter_g_dot: f32 = dot3(scatter_dir, hit_n.geom_ff);
        if (scatter_g_dot < 0.01) {
            scatter_dir = normalize3(scatter_dir + hit_n.geom_ff * splat(0.01 - scatter_g_dot));
        }
        next_origin = shadow_origin;
        next_dir = scatter_dir;
        next_bsdf_pdf = @max(dot3(hit_n.shade_n, scatter_dir), 1.0e-4) * inv_pi;
        prev_was_specular = false;
    }

    // Unbiased Russian Roulette termination after bounce 3.
    if (alive and bounce >= 3 and P.light_kind != light_furnace) {
        const max_comp: f32 = @max(throughput[0], @max(throughput[1], throughput[2]));
        const p_survive: f32 = clamp(max_comp, 0.05, 0.95);
        if (randF32(&rng) > p_survive) {
            alive = false;
        } else {
            throughput = throughput * splat(1.0 / p_survive);
        }
    }

    // Suppress rare indirect diffuse->specular caustic fireflies while leaving primary
    // emitters and direct bounce-1 mirror/glass reflections vibrant.
    if (bounce > 0 and P.firefly_clamp > 0.0) {
        const indirect_cap: f32 = if (bounce >= 2 or !prev_was_specular)
            P.firefly_clamp * 0.5
        else
            P.firefly_clamp;
        bounce_contrib = vec(
            @min(bounce_contrib[0], indirect_cap),
            @min(bounce_contrib[1], indirect_cap),
            @min(bounce_contrib[2], indirect_cap),
        );
    }

    radiance = radiance + bounce_contrib;
    b_accum[v_base + wf_vec_ray_origin] = vec4(next_origin[0], next_origin[1], next_origin[2], 1.0e-4);
    b_accum[v_base + wf_vec_ray_dir] = vec4(next_dir[0], next_dir[1], next_dir[2], 1.0e5);
    b_accum[v_base + wf_vec_hit_or_shadow_contrib] = vec4(shadow_contrib[0], shadow_contrib[1], shadow_contrib[2], 0.0);
    b_accum[v_base + wf_vec_throughput] = vec4(throughput[0], throughput[1], throughput[2], next_bsdf_pdf);
    b_accum[v_base + wf_vec_radiance] = vec4(radiance[0], radiance[1], radiance[2], 0.0);
    if (has_shadow) {
        b_accum[v_base + wf_vec_shadow_origin] = vec4(
            shadow_origin[0],
            shadow_origin[1],
            shadow_origin[2],
            1.0e-4,
        );
        b_accum[v_base + wf_vec_shadow_dir] = vec4(
            shadow_ray_dir[0],
            shadow_ray_dir[1],
            shadow_ray_dir[2],
            shadow_t_far,
        );
    }
    b_display[u_base + wf_u32_rng] = rng;
    const next_bounce: u32 = (bounce + 1) & wf_bounce_mask;
    const next_flags: u32 = (if (alive) wf_flag_alive else 0) |
        (if (prev_was_specular) wf_flag_prev_specular else 0) |
        (if (has_shadow) wf_flag_has_shadow else 0) |
        (next_bounce << wf_bounce_shift);
    b_display[u_base + wf_u32_flags] = next_flags;
}

/// Wavefront Stage 3b (Direct lighting & 6 diagnostic views): shade primary hit for
/// `Nodes`, `Tris`, `Norm`, `Bary`, `Depth`, `PrimID`, or single-bounce `Direct` lighting
/// (queuing a shadow ray for `wfShadowBvh2` / `wfShadowQbvh8` when `enable_shadows != 0`).
pub fn wfShadeDebug(id: u32) void {
    const tile_pixel_count: u32 = P.tile_width * P.tile_height;
    if (P.tile_width == 0 or id >= tile_pixel_count) {
        return;
    }

    const u_base: u32 = P.wf_u32_base + id * wf_u32_stride;
    const flags: u32 = b_display[u_base + wf_u32_flags];
    if ((flags & wf_flag_alive) == 0) {
        return;
    }

    const local_x: u32 = id % P.tile_width;
    const local_y: u32 = id / P.tile_width;
    const pixel_x: u32 = P.tile_x + local_x;
    const pixel_y: u32 = P.tile_y + local_y;
    const pixel_index: u32 = pixel_y * P.width + pixel_x;

    const v_base: u32 = P.wf_vec_base + id * wf_vec_stride;
    const ro_pack: Vec = b_accum[v_base + wf_vec_ray_origin];
    const rd_pack: Vec = b_accum[v_base + wf_vec_ray_dir];
    const primary_origin: Vec = vec(ro_pack[0], ro_pack[1], ro_pack[2]);
    const primary_dir: Vec = vec(rd_pack[0], rd_pack[1], rd_pack[2]);
    const sun_dir: Vec = normalize3(vec(P.sun_dir_x, P.sun_dir_y, P.sun_dir_z));
    const hit_flag: u32 = b_display[u_base + wf_u32_hit_flag];
    const node_steps: u32 = b_display[u_base + wf_u32_node_steps];
    const tri_tests: u32 = b_display[u_base + wf_u32_tri_tests];

    var radiance: Vec = vec(0.0, 0.0, 0.0);
    var has_shadow: bool = false;

    if (P.debug_view == debug_node_heatmap) {
        const denom: f32 = @max(P.heatmap_scale, 1.0);
        radiance = heatmapColor(_f32(node_steps) / denom);
    } else if (P.debug_view == debug_tri_heatmap) {
        const denom: f32 = @max(P.heatmap_scale * 0.5, 1.0);
        radiance = heatmapColor(_f32(tri_tests) / denom);
    } else if (hit_flag == 0) {
        if (P.debug_view == debug_shaded) {
            writePrimaryGbuffer(pixel_index, 0, vec(0.0, 1.0, 0.0), 1.0e5, vec(0.0, 0.0, 0.0), gbuf_sky_tag);
            radiance = if (P.light_kind == light_indoor_point)
                vec(0.03, 0.035, 0.045)
            else if (P.light_kind == light_studio)
                studioSkyColor(primary_dir, sun_dir, true)
            else
                outdoorSkyColor(primary_dir, sun_dir);
        } else {
            radiance = vec(0.02, 0.025, 0.035);
        }
    } else {
        const inv_pi: f32 = 0.318309886;
        const hit_geom_pack: Vec = b_accum[v_base + wf_vec_hit_or_shadow_contrib];
        const hit_uv_pack: Vec = b_accum[v_base + wf_vec_hit_uv];
        const tri_index: u32 = b_display[u_base + wf_u32_tri_index];
        const instance_idx: u32 = b_display[u_base + wf_u32_instance_idx];

        var instance_id: u32 = bvh.invalid_id;
        var material_override: u32 = 0;
        if (instance_idx != bvh.invalid_id) {
            const inst: bvh.GpuInstance = loadGpuInstance(instance_idx);
            instance_id = inst.instance_id;
            material_override = inst.material_override;
        }

        const hit: GpuHit = .{
            .hit = true,
            .t = hit_geom_pack[3],
            .u = hit_uv_pack[0],
            .v = hit_uv_pack[1],
            .geom_normal = vec(hit_geom_pack[0], hit_geom_pack[1], hit_geom_pack[2]),
            .tri_index = tri_index,
            .instance_idx = instance_idx,
            .instance_id = instance_id,
            .material_override = material_override,
        };

        const meta_base: u32 = hit.tri_index * bvh.tri_meta_words;
        const packed_ids: u32 = b_prim_meta[meta_base + 1];
        const tri_material_id: u32 = packed_ids & 0xFFFF;
        const material_id: u32 = if (material_override > 0) material_override - 1 else tri_material_id;
        const hit_n: HitNormals = resolveHitNormals(hit, primary_dir);

        if (P.debug_view != debug_shaded) {
            if (P.debug_view == debug_normal) {
                radiance = hit_n.shade_n * splat(0.5) + splat(0.5);
            } else if (P.debug_view == debug_barycentric) {
                const bary_w: f32 = clamp01(1.0 - hit.u - hit.v);
                radiance = vec(bary_w, hit.u, hit.v);
            } else if (P.debug_view == debug_depth) {
                const depth_shade: f32 = 1.0 / (1.0 + hit.t * 0.22);
                radiance = vec(depth_shade, depth_shade, depth_shade);
            } else {
                const prim_id: u32 = b_prim_meta[meta_base + 0];
                const color_id: u32 = if (instance_id != bvh.invalid_id)
                    (instance_id *% 0x9E37_79B9) ^ prim_id
                else
                    prim_id;
                radiance = primIdColor(color_id);
            }
        } else {
            const mat: Material = loadMaterial(material_id);
            const has_tex: bool = mat.base_color_rect[2] > 0.0 or mat.emissive_rect[2] > 0.0;
            const hit_uv: Vec = if (has_tex) resolveHitUv(hit) else vec(0.0, 0.0, 0.0);
            var eff_albedo: Vec = mat.albedo;
            if (mat.base_color_rect[2] > 0.0) {
                eff_albedo = eff_albedo * sampleAtlasBilinear(mat.base_color_rect, hit_uv, true);
            }
            var eff_emissive: Vec = mat.emission;
            if (mat.emissive_rect[2] > 0.0) {
                eff_emissive = eff_emissive * sampleAtlasBilinear(mat.emissive_rect, hit_uv, true);
            }
            const gbuf_kind: u32 = if (mat.kind == material_principled) material_diffuse else mat.kind;
            writePrimaryGbuffer(pixel_index, 1, hit_n.shade_n, hit.t, eff_albedo, gbuf_kind);
            if (mat.kind == material_emissive) {
                radiance = eff_emissive;
            } else {
                const hit_pos: Vec = primary_origin + primary_dir * splat(hit.t);
                const shadow_origin: Vec = hit_pos + hit_n.geom_ff * splat(1.0e-3);
                var light_dir: Vec = sun_dir;
                var shadow_t_far: f32 = 1.0e5;
                var direct_scale: f32 = 1.45;
                var direct_tint: Vec = vec(1.0, 0.94, 0.84);
                var ambient_light: Vec = vec(0.24, 0.32, 0.44) *
                    splat(0.30 + 0.25 * clamp01(hit_n.shade_n[1] * 0.5 + 0.5));

                if (P.light_kind == light_indoor_point) {
                    const light_pos: Vec = vec(P.light_pos_x, P.light_pos_y, P.light_pos_z);
                    const to_light: Vec = light_pos - shadow_origin;
                    const dist_sq: f32 = dot3(to_light, to_light);
                    const light_dist: f32 = sqrt(@max(dist_sq, 1.0e-8));
                    light_dir = to_light * splat(1.0 / light_dist);
                    shadow_t_far = @max(light_dist - 0.025, 1.0e-4);
                    direct_scale = (P.light_intensity / (dist_sq + 0.35)) * inv_pi;
                    direct_tint = vec(1.0, 0.95, 0.86);
                    ambient_light = splat(0.14 * (0.65 + 0.35 * hit_n.shade_n[1]));
                } else if (P.light_kind == light_studio) {
                    direct_scale = 1.65;
                    ambient_light = vec(0.22, 0.25, 0.31) *
                        splat(0.35 + 0.35 * clamp01(hit_n.shade_n[1] * 0.5 + 0.5));
                }

                const n_dot_l: f32 = @max(dot3(hit_n.shade_n, light_dir), 0.0);
                radiance = eff_albedo * ambient_light + eff_emissive;
                if (n_dot_l > 0.0) {
                    const direct_contrib: Vec = eff_albedo * direct_tint * splat(n_dot_l * direct_scale);
                    if (P.enable_shadows != 0) {
                        b_accum[v_base + wf_vec_hit_or_shadow_contrib] = vec4(
                            direct_contrib[0],
                            direct_contrib[1],
                            direct_contrib[2],
                            0.0,
                        );
                        b_accum[v_base + wf_vec_shadow_origin] = vec4(
                            shadow_origin[0],
                            shadow_origin[1],
                            shadow_origin[2],
                            1.0e-4,
                        );
                        b_accum[v_base + wf_vec_shadow_dir] = vec4(
                            light_dir[0],
                            light_dir[1],
                            light_dir[2],
                            shadow_t_far,
                        );
                        has_shadow = true;
                    } else {
                        radiance = radiance + direct_contrib;
                    }
                }
            }
        }
    }

    b_accum[v_base + wf_vec_radiance] = vec4(radiance[0], radiance[1], radiance[2], 0.0);
    b_display[u_base + wf_u32_flags] = if (has_shadow) wf_flag_has_shadow else 0;
}

/// Wavefront Stage 5: sanitize each tile pixel's completed sample radiance (NaN/Inf guard
/// + optional firefly clamp) and accumulate it into `b_accum[pixel_index]` with per-pixel `.w`.
pub fn wfAccumulate(id: u32) void {
    const tile_pixel_count: u32 = P.tile_width * P.tile_height;
    if (P.tile_width == 0 or id >= tile_pixel_count) {
        return;
    }

    const local_x: u32 = id % P.tile_width;
    const local_y: u32 = id / P.tile_width;
    const pixel_x: u32 = P.tile_x + local_x;
    const pixel_y: u32 = P.tile_y + local_y;
    if (pixel_x >= P.width or pixel_y >= P.height) {
        return;
    }

    const v_base: u32 = P.wf_vec_base + id * wf_vec_stride;
    const raw_radiance: Vec = b_accum[v_base + wf_vec_radiance];
    const is_path_mode: bool = P.debug_view == debug_shaded and P.integrator_mode == integrator_path_trace;
    const sample_clamp: f32 = if (is_path_mode) P.firefly_clamp else 0.0;
    const clean_radiance: Vec = sanitizeSampleRadiance(raw_radiance, sample_clamp);
    const pixel_index: u32 = pixel_y * P.width + pixel_x;
    storeAccumulatedSamples(pixel_index, clean_radiance, 1.0);
}

/// Compress unbounded linear HDR radiance into `[0, 1)` via Reinhard `c / (1 + c)`
/// so the SVGF wavelet denoiser measures color edges uniformly across dark shadows
/// and bright specular highlights without blowing up on area lights.
inline fn reinhardGuide(hdr: Vec) Vec {
    const r: f32 = @max(hdr[0], 0.0);
    const g_ch: f32 = @max(hdr[1], 0.0);
    const b: f32 = @max(hdr[2], 0.0);
    return vec(r / (1.0 + r), g_ch / (1.0 + g_ch), b / (1.0 + b));
}

/// Denoiser Stage 1: G-buffer-guided 3x3 same-surface outlier/firefly suppressor +
/// local spatial variance estimator + diffuse albedo demodulation.
///
/// Tracks the top-3 same-surface neighbor luminances `(max1 >= max2 >= max3)` over
/// neighbors sharing the center's material class, normal (`dot >= 0.85`), and relative
/// depth (`<= 12%`). Hue-preserving clamping against `max3` on diffuse surfaces eliminates
/// both isolated single-pixel AND adjacent 2-pixel firefly pairs while leaving shadow
/// edges, emissive lamps, and metallic/glass highlights intact. Writes demodulated HDR
/// radiance + spatial variance `.w` into `denoise_ping` (`b_accum[P.wf_vec_base + pixel]`).
pub fn wfDenoisePrefilter(id: u32) void {
    const tile_pixel_count: u32 = P.tile_width * P.tile_height;
    if (P.tile_width == 0 or id >= tile_pixel_count) {
        return;
    }

    const local_x: u32 = id % P.tile_width;
    const local_y: u32 = id / P.tile_width;
    const pixel_x: u32 = P.tile_x + local_x;
    const pixel_y: u32 = P.tile_y + local_y;
    if (pixel_x >= P.width or pixel_y >= P.height) {
        return;
    }

    const pixel_index: u32 = pixel_y * P.width + pixel_x;
    const out_index: u32 = P.wf_vec_base + pixel_index;
    const accum_sum: Vec = b_accum[pixel_index];
    if (accum_sum[3] <= 0.0) {
        b_accum[out_index] = vec4(0.0, 0.0, 0.0, 0.0);
        return;
    }

    const inv_samples: f32 = 1.0 / accum_sum[3];
    var hdr: Vec = vec(
        @max(accum_sum[0] * inv_samples, 0.0),
        @max(accum_sum[1] * inv_samples, 0.0),
        @max(accum_sum[2] * inv_samples, 0.0),
    );

    const g_base: u32 = P.gbuf_base + pixel_index * gbuf_u32_stride;
    const n_p: Vec = decodeOctahedralNormal(b_display[g_base + 0]);
    const depth_p: f32 = orderedU32ToFloat(b_display[g_base + 1]);
    const albedo_word_p: u32 = b_display[g_base + 2];
    const kind_p: u32 = albedo_word_p >> 24;

    if (kind_p == material_emissive or kind_p == gbuf_sky_tag) {
        b_accum[out_index] = vec4(hdr[0], hdr[1], hdr[2], 0.0);
        return;
    }

    var valid_count: u32 = 0;
    var max1: f32 = 0.0;
    var max2: f32 = 0.0;
    var max3: f32 = 0.0;
    var sum_rl: f32 = 0.0;
    var sum_rl2: f32 = 0.0;
    const depth_tol: f32 = 0.12 * @max(depth_p, 0.1);

    var dy_u: u32 = 0;
    while (dy_u < 3) : (dy_u += 1) {
        if (pixel_y + dy_u < 1 or pixel_y + dy_u > P.height) {
            continue;
        }
        const ny: u32 = pixel_y + dy_u - 1;
        const row_base: u32 = ny * P.width;

        var dx_u: u32 = 0;
        while (dx_u < 3) : (dx_u += 1) {
            if (dx_u == 1 and dy_u == 1) {
                continue;
            }
            if (pixel_x + dx_u < 1 or pixel_x + dx_u > P.width) {
                continue;
            }
            const nx: u32 = pixel_x + dx_u - 1;
            const nb_idx: u32 = row_base + nx;
            const nb_accum: Vec = b_accum[nb_idx];
            if (nb_accum[3] <= 0.0) {
                continue;
            }

            const nb_g: u32 = P.gbuf_base + nb_idx * gbuf_u32_stride;
            const nb_kind: u32 = b_display[nb_g + 2] >> 24;
            if (nb_kind != kind_p) {
                continue;
            }
            const nb_n: Vec = decodeOctahedralNormal(b_display[nb_g + 0]);
            const nb_depth: f32 = orderedU32ToFloat(b_display[nb_g + 1]);
            if (dot3(n_p, nb_n) < 0.85 or @abs(nb_depth - depth_p) > depth_tol) {
                continue;
            }

            const nb_inv: f32 = 1.0 / nb_accum[3];
            const nb_hdr: Vec = vec(
                @max(nb_accum[0] * nb_inv, 0.0),
                @max(nb_accum[1] * nb_inv, 0.0),
                @max(nb_accum[2] * nb_inv, 0.0),
            );
            const nb_lum: f32 = luminance3(nb_hdr);
            if (nb_lum > max1) {
                max3 = max2;
                max2 = max1;
                max1 = nb_lum;
            } else if (nb_lum > max2) {
                max3 = max2;
                max2 = nb_lum;
            } else if (nb_lum > max3) {
                max3 = nb_lum;
            }

            const nb_rl: f32 = nb_lum / (1.0 + nb_lum);
            sum_rl += nb_rl;
            sum_rl2 += nb_rl * nb_rl;
            valid_count += 1;
        }
    }

    const center_lum: f32 = luminance3(hdr);
    if (kind_p == material_diffuse and valid_count >= 3) {
        const ref_lum: f32 = if (valid_count >= 4) max3 else max2;
        const cap: f32 = ref_lum * 1.25 + 0.035;
        if (center_lum > cap and center_lum > 1.0e-5) {
            hdr = hdr * splat(cap / center_lum);
        }
    } else if ((kind_p == material_metal or kind_p == material_dielectric) and valid_count >= 4) {
        const cap: f32 = max2 * 1.45 + 0.05;
        if (center_lum > cap and center_lum > 1.0e-5) {
            hdr = hdr * splat(cap / center_lum);
        }
    }

    const post_lum: f32 = luminance3(hdr);
    const post_rl: f32 = post_lum / (1.0 + post_lum);
    const n_total: f32 = _f32(valid_count + 1);
    const mean_rl: f32 = (sum_rl + post_rl) / n_total;
    const mean_rl2: f32 = (sum_rl2 + post_rl * post_rl) / n_total;
    const local_var: f32 = @max(mean_rl2 - mean_rl * mean_rl, 0.0);

    if (kind_p == material_diffuse) {
        const safe_albedo: Vec = max(unpackGbufferAlbedo(albedo_word_p), splat(0.04));
        const demod_rgb: Vec = vec(
            hdr[0] / safe_albedo[0],
            hdr[1] / safe_albedo[1],
            hdr[2] / safe_albedo[2],
        );
        b_accum[out_index] = vec4(demod_rgb[0], demod_rgb[1], demod_rgb[2], local_var);
    } else {
        b_accum[out_index] = vec4(hdr[0], hdr[1], hdr[2], local_var);
    }
}

/// Denoiser Stage 2: multi-scale SVGF A-Trous 3x3 wavelet pass (Schied et al. HPG 2017).
/// Dispatched 3 times at strides `P.denoise_step = 1, 2, 4` (15x15 effective footprint on
/// diffuse GI while capping metallic/dielectric passes to `step == 1` so chrome reflections
/// and glass refractions stay razor-sharp). Ping-pongs between `P.wf_vec_base` (`ping`)
/// and `P.denoise_pong_base` (`pong`) using G-buffer normal (`n.n^64`), relative depth,
/// material class, and propagated Reinhard-RGB variance edge-stopping weights.
pub fn wfDenoiseAtrous(id: u32) void {
    const tile_pixel_count: u32 = P.tile_width * P.tile_height;
    if (P.tile_width == 0 or id >= tile_pixel_count) {
        return;
    }

    const local_x: u32 = id % P.tile_width;
    const local_y: u32 = id / P.tile_width;
    const pixel_x: u32 = P.tile_x + local_x;
    const pixel_y: u32 = P.tile_y + local_y;
    if (pixel_x >= P.width or pixel_y >= P.height) {
        return;
    }

    const pixel_index: u32 = pixel_y * P.width + pixel_x;
    const src_base: u32 = if (P.denoise_src_is_pong != 0) P.denoise_pong_base else P.wf_vec_base;
    const dst_base: u32 = if (P.denoise_src_is_pong != 0) P.wf_vec_base else P.denoise_pong_base;
    const center_pack: Vec = b_accum[src_base + pixel_index];
    const pixel_samples: f32 = b_accum[pixel_index][3];

    const g_base: u32 = P.gbuf_base + pixel_index * gbuf_u32_stride;
    const albedo_word_p: u32 = b_display[g_base + 2];
    const kind_p: u32 = albedo_word_p >> 24;
    const step: u32 = @max(P.denoise_step, 1);

    const is_specular: bool = kind_p == material_metal or kind_p == material_dielectric;
    if (pixel_samples <= 0.0 or kind_p == material_emissive or kind_p == gbuf_sky_tag or (is_specular and step > 1)) {
        b_accum[dst_base + pixel_index] = center_pack;
        return;
    }

    const n_p: Vec = decodeOctahedralNormal(b_display[g_base + 0]);
    const depth_p: f32 = orderedU32ToFloat(b_display[g_base + 1]);
    const center_rgb: Vec = vec(center_pack[0], center_pack[1], center_pack[2]);
    const center_var: f32 = @max(center_pack[3], 0.0);
    const guide_scale: Vec = if (kind_p == material_diffuse)
        max(unpackGbufferAlbedo(albedo_word_p), splat(0.04)) * splat(P.exposure)
    else
        splat(P.exposure);
    const center_guide: Vec = reinhardGuide(center_rgb * guide_scale);

    const spp_taper: f32 = 1.0 / (1.0 + 0.015 * @max(pixel_samples - 1.0, 0.0));
    const step_taper: f32 = 1.0 / (1.0 + 0.30 * _f32(step - 1));
    const std_dev: f32 = sqrt(center_var);
    const var_factor: f32 = clamp(0.75 + 1.5 * std_dev, 0.75, 1.05);
    const sigma_c: f32 = if (kind_p == material_diffuse)
        0.22 * spp_taper * step_taper * var_factor
    else
        0.13 * spp_taper * var_factor;
    const inv_two_sigma_c2: f32 = 1.0 / (2.0 * sigma_c * sigma_c + 1.0e-5);
    const depth_scale: f32 = 0.06 * @max(depth_p, 0.1) * _f32(step) + 1.0e-4;
    const inv_depth_scale: f32 = 1.0 / depth_scale;

    var sum_rgb: Vec = center_rgb;
    var sum_var: f32 = center_var;
    var sum_w: f32 = 1.0;

    var dy_u: u32 = 0;
    while (dy_u < 3) : (dy_u += 1) {
        const sy: u32 = pixel_y + dy_u * step;
        if (sy < step or sy >= P.height + step) {
            continue;
        }
        const ny: u32 = sy - step;
        const row_base: u32 = ny * P.width;

        var dx_u: u32 = 0;
        while (dx_u < 3) : (dx_u += 1) {
            if (dx_u == 1 and dy_u == 1) {
                continue;
            }
            const sx: u32 = pixel_x + dx_u * step;
            if (sx < step or sx >= P.width + step) {
                continue;
            }
            const nx: u32 = sx - step;
            const nb_idx: u32 = row_base + nx;
            if (b_accum[nb_idx][3] <= 0.0) {
                continue;
            }

            const nb_g: u32 = P.gbuf_base + nb_idx * gbuf_u32_stride;
            if ((b_display[nb_g + 2] >> 24) != kind_p) {
                continue;
            }

            const nb_n: Vec = decodeOctahedralNormal(b_display[nb_g + 0]);
            const n_dot: f32 = @max(dot3(n_p, nb_n), 0.0);
            const n2: f32 = n_dot * n_dot;
            const n4: f32 = n2 * n2;
            const n8: f32 = n4 * n4;
            const n16: f32 = n8 * n8;
            const n32: f32 = n16 * n16;
            const w_n: f32 = n32 * n32;
            if (w_n < 1.0e-5) {
                continue;
            }

            const nb_depth: f32 = orderedU32ToFloat(b_display[nb_g + 1]);
            const rel_dz: f32 = @abs(depth_p - nb_depth) * inv_depth_scale;
            const w_z: f32 = exp(-rel_dz * rel_dz);

            const nb_pack: Vec = b_accum[src_base + nb_idx];
            const nb_rgb: Vec = vec(nb_pack[0], nb_pack[1], nb_pack[2]);
            const diff_c: Vec = reinhardGuide(nb_rgb * guide_scale) - center_guide;
            const color_dist2: f32 = dot3(diff_c, diff_c);
            const w_c: f32 = exp(-color_dist2 * inv_two_sigma_c2);

            const is_axial: bool = (dx_u == 1) or (dy_u == 1);
            const k_w: f32 = if (is_axial) 0.75 else 0.45;
            const w: f32 = k_w * w_n * w_z * w_c;
            sum_rgb = sum_rgb + nb_rgb * splat(w);
            sum_var += w * w * @max(nb_pack[3], 0.0);
            sum_w += w;
        }
    }

    const inv_w: f32 = 1.0 / @max(sum_w, 1.0e-6);
    const out_rgb: Vec = sum_rgb * splat(inv_w);
    const out_var: f32 = sum_var * (inv_w * inv_w);
    b_accum[dst_base + pixel_index] = vec4(out_rgb[0], out_rgb[1], out_rgb[2], out_var);
}

/// Final display pass: either reads SVGF-filtered HDR irradiance from `denoise_ping`/`pong`
/// and re-modulates diffuse albedo from the G-buffer (`P.enable_denoise != 0` in shaded mode),
/// or divides raw `b_accum[pixel].xyz` by per-pixel `.w`, then applies exposure + ACES filmic
/// tonemapping and IEC 61966-2-1 sRGB RGBA8 packing into `b_display[pixel]`.
pub fn tonemapDisplay(id: u32) void {
    const tile_pixel_count: u32 = P.tile_width * P.tile_height;
    if (id >= tile_pixel_count) {
        return;
    }

    const local_x: u32 = id % P.tile_width;
    const local_y: u32 = id / P.tile_width;
    const pixel_x: u32 = P.tile_x + local_x;
    const pixel_y: u32 = P.tile_y + local_y;
    const in_bounds: bool = pixel_x < P.width and pixel_y < P.height;
    if (!in_bounds) {
        return;
    }

    const pixel_index: u32 = pixel_y * P.width + pixel_x;
    var hdr_radiance: Vec = vec(0.0, 0.0, 0.0);
    if (P.enable_denoise != 0 and P.debug_view == debug_shaded) {
        const src_base: u32 = if (P.denoise_src_is_pong != 0) P.denoise_pong_base else P.wf_vec_base;
        const filtered: Vec = b_accum[src_base + pixel_index];
        hdr_radiance = vec(filtered[0], filtered[1], filtered[2]);
        const albedo_word: u32 = b_display[P.gbuf_base + pixel_index * gbuf_u32_stride + 2];
        if ((albedo_word >> 24) == material_diffuse) {
            const safe_albedo: Vec = max(unpackGbufferAlbedo(albedo_word), splat(0.04));
            hdr_radiance = hdr_radiance * safe_albedo;
        }
    } else {
        const accum_sum: Vec = b_accum[pixel_index];
        const pixel_samples: f32 = @max(accum_sum[3], 1.0);
        const inv_samples: f32 = 1.0 / pixel_samples;
        hdr_radiance = vec(
            accum_sum[0] * inv_samples,
            accum_sum[1] * inv_samples,
            accum_sum[2] * inv_samples,
        );
    }

    const exposed_hdr: Vec = hdr_radiance * splat(P.exposure);
    const tonemapped_ldr: Vec = acesFilmic(exposed_hdr);
    b_display[pixel_index] = packRgba8(tonemapped_ldr);
}

/// Parallel GPU scene bounding-box reduction over `b_prims[0 .. P.prim_count)`
/// using `k.atomicMin` / `k.atomicMax` on order-preserving IEEE-754 sortable floats
/// (`zm.floatToOrderedU32`). 100% race-free under WebGPU relaxed device atomics;
/// host initializes `b_stats[stat_bounds_min_*] = 0xFFFF_FFFF` and `max_* = 0` before dispatch.
pub fn computeBoundsAtomic(id: u32) void {
    if (id >= P.prim_count) {
        return;
    }
    const tv: bvh.TriVerts = loadTriVerts(id);
    const lo_x: f32 = @min(tv.v0[0], @min(tv.v1[0], tv.v2[0]));
    const lo_y: f32 = @min(tv.v0[1], @min(tv.v1[1], tv.v2[1]));
    const lo_z: f32 = @min(tv.v0[2], @min(tv.v1[2], tv.v2[2]));
    const hi_x: f32 = @max(tv.v0[0], @max(tv.v1[0], tv.v2[0]));
    const hi_y: f32 = @max(tv.v0[1], @max(tv.v1[1], tv.v2[1]));
    const hi_z: f32 = @max(tv.v0[2], @max(tv.v1[2], tv.v2[2]));

    _ = k.atomicMin(b_stats, stat_bounds_min_x, floatToOrderedU32(lo_x));
    _ = k.atomicMin(b_stats, stat_bounds_min_y, floatToOrderedU32(lo_y));
    _ = k.atomicMin(b_stats, stat_bounds_min_z, floatToOrderedU32(lo_z));
    _ = k.atomicMax(b_stats, stat_bounds_max_x, floatToOrderedU32(hi_x));
    _ = k.atomicMax(b_stats, stat_bounds_max_y, floatToOrderedU32(hi_y));
    _ = k.atomicMax(b_stats, stat_bounds_max_z, floatToOrderedU32(hi_z));
}

/// Refit one `BVH2` node at depth-schedule slot `(table_offset + level_start + id)`.
/// Handles both single-level triangle meshes (`tlas_enabled == 0`, reading `b_prims`)
/// and two-level TLAS trees (`tlas_enabled != 0`, transforming each BLAS root's two
/// children through `inst.world_to_obj.invert()` via Arvo's exact 18-mul AABB transform).
inline fn refitBvh2NodeAt(
    table_offset: u32,
    level_start: u32,
    level_count: u32,
    tlas_enabled: u32,
    id: u32,
) void {
    if (id >= level_count) {
        return;
    }
    const node_idx: u32 = b_nodes[table_offset + level_start + id];
    const node: bvh.Bvh2Node = loadBvh2Node(node_idx);
    var box: bvh.Bounds3 = bvh.Bounds3.empty;

    if (node.isLeaf()) {
        const first: u32 = node.first_child_or_prim;
        const count: u32 = node.primCount();
        if (tlas_enabled != 0) {
            var inst_k: u32 = 0;
            while (inst_k < count) : (inst_k += 1) {
                const inst: bvh.GpuInstance = loadGpuInstance(first + inst_k);
                const obj_to_world: bvh.Affine3 = inst.world_to_obj.invert();
                if (inst.blas_root_node == bvh.invalid_id) {
                    const p: Vec = obj_to_world.transformPoint(vec(0.0, 0.0, 0.0));
                    box.extendPoint(p);
                } else {
                    const blas_root: bvh.Bvh2Node = loadBvh2Node(inst.blas_root_node);
                    if (blas_root.isLeaf()) {
                        box.extend(obj_to_world.transformBounds(blas_root.bounds()));
                    } else {
                        const blas_left: u32 = blas_root.first_child_or_prim;
                        box.extend(obj_to_world.transformBounds(loadBvh2Node(blas_left).bounds()));
                        box.extend(obj_to_world.transformBounds(loadBvh2Node(blas_left + 1).bounds()));
                    }
                }
            }
        } else {
            var tri_k: u32 = 0;
            while (tri_k < count) : (tri_k += 1) {
                const tv: bvh.TriVerts = loadTriVerts(first + tri_k);
                box.extendPoint(tv.v0);
                box.extendPoint(tv.v1);
                box.extendPoint(tv.v2);
            }
        }
    } else {
        const left_idx: u32 = node.first_child_or_prim;
        box = bvh.Bounds3.merge(loadBvh2Node(left_idx).bounds(), loadBvh2Node(left_idx + 1).bounds());
    }

    storeBvh2NodeBounds(node_idx, box);
    _ = k.atomicAdd(b_stats, stat_refit_nodes, 1);
}

/// Portable WebGPU + Vulkan level-parallel GPU bottom-up `BVH2` refit kernel.
/// Dispatched once per level of `bvtree.RefitSchedule` (deepest level -> root 0)
/// so inter-dispatch barriers guarantee every child bound is visible before parents read it.
pub fn refitBvh2Level(id: u32) void {
    refitBvh2NodeAt(P.refit_table_offset, P.refit_level_start, P.refit_level_count, P.tlas_enabled, id);
}

/// Native Vulkan push-constant (`Pipe.runPushed`) fast path for bottom-up `BVH2` refit.
/// Identical math to `refitBvh2Level`, but reads per-level bounds straight from Vulkan's
/// 16-byte push constant block so ALL tree levels submit inside ONE command batch with
/// zero per-level uniform buffer uploads. Never translated to WebGPU WGSL.
pub fn refitBvh2LevelPushed(id: u32) void {
    refitBvh2NodeAt(
        pushed.refit_table_offset,
        pushed.refit_level_start,
        pushed.refit_level_count,
        pushed.tlas_enabled,
        id,
    );
}

/// Pure-`f32`/`u32` output of GPU-side conservative 8-bit quantization along one axis,
/// packing all 8 child lower/upper endpoints directly into four `u32` words
/// (`[qlo_lo, qlo_hi, qhi_lo, qhi_hi]`) with zero `u8` array overhead in WGSL.
const GpuQuantizedAxis = struct {
    origin: f32,
    scale: f32,
    words: [4]u32,
};

/// Embree-conservative 8-bit axis quantization on GPU (`refitQbvh8Level`):
/// guarantees `origin + f32(qlo) * scale <= lowers[slot]` and
/// `origin + f32(qhi) * scale >= uppers[slot]` for every valid slot in `valid_mask`,
/// while encoding empty slots as inverted `(qlo = 255, qhi = 0)` so slab tests reject them.
fn quantizeAxisGpu(
    lowers: [bvh.qbvh8_branching]f32,
    uppers: [bvh.qbvh8_branching]f32,
    valid_mask: u32,
) GpuQuantizedAxis {
    const min_decode_scale: f32 = 2.0 * bvh.f32_min_normal;
    if (valid_mask == 0) {
        return .{
            .origin = 0.0,
            .scale = min_decode_scale,
            .words = .{ 0xFFFF_FFFF, 0xFFFF_FFFF, 0, 0 },
        };
    }

    var min_f: f32 = 1.0e30;
    var max_f: f32 = -1.0e30;
    var has_any: bool = false;
    var s: u32 = 0;
    var bit: u32 = 1;
    while (s < bvh.qbvh8_branching) : (s += 1) {
        if ((valid_mask & bit) != 0) {
            if (!has_any) {
                min_f = lowers[s];
                max_f = uppers[s];
                has_any = true;
            } else {
                min_f = @min(min_f, lowers[s]);
                max_f = @max(max_f, uppers[s]);
            }
        }
        bit <<= 1;
    }

    const diff: f32 = (1.0 + 2.0 * bvh.f32_ulp) * (max_f - min_f);
    var decode_scale: f32 = @max(diff / 255.0, min_decode_scale);
    var guard: u32 = 0;
    while (min_f + 255.0 * decode_scale < max_f and guard < 16) : (guard += 1) {
        decode_scale = decode_scale * (1.0 + 2.0 * bvh.f32_ulp) + min_decode_scale;
    }

    const encode_scale: f32 = if (decode_scale > 1.0e-30) (1.0 / decode_scale) else 0.0;
    var qlo_lo: u32 = 0;
    var qlo_hi: u32 = 0;
    var qhi_lo: u32 = 0;
    var qhi_hi: u32 = 0;

    s = 0;
    bit = 1;
    while (s < bvh.qbvh8_branching) : (s += 1) {
        var qlo: u32 = 255;
        var qhi: u32 = 0;
        if ((valid_mask & bit) != 0) {
            qlo = @trunc(clamp(@floor((lowers[s] - min_f) * encode_scale), 0.0, 255.0));
            qhi = @trunc(clamp(@ceil((uppers[s] - min_f) * encode_scale), 0.0, 255.0));
            var adj: u32 = 0;
            while (qlo > 0 and min_f + _f32(qlo) * decode_scale > lowers[s] and adj < 4) : (adj += 1) {
                qlo -= 1;
            }
            adj = 0;
            while (qhi < 255 and min_f + _f32(qhi) * decode_scale < uppers[s] and adj < 4) : (adj += 1) {
                qhi += 1;
            }
        }
        const shift: u5 = @intCast((s & 3) * 8);
        if (s < 4) {
            qlo_lo |= (qlo & 0xFF) << shift;
            qhi_lo |= (qhi & 0xFF) << shift;
        } else {
            qlo_hi |= (qlo & 0xFF) << shift;
            qhi_hi |= (qhi & 0xFF) << shift;
        }
        bit <<= 1;
    }

    return .{
        .origin = min_f,
        .scale = decode_scale,
        .words = .{ qlo_lo, qlo_hi, qhi_lo, qhi_hi },
    };
}

/// Refit one 96-byte `QBVH8` node at depth-schedule slot `(table_offset + level_start + id)`.
/// Recomputes all up to 8 child slot AABBs from updated triangle vertices (`tlas_enabled == 0`),
/// updated instance transforms (`tlas_enabled != 0`, transforming every non-empty slot of each
/// instance's BLAS root `Qbvh8Node` via Arvo's exact AABB transform), or already-refit child
/// `QBVH8` nodes, then re-quantizes all 8 slots conservatively in place with `quantizeAxisGpu`.
inline fn refitQbvh8NodeAt(
    table_offset: u32,
    level_start: u32,
    level_count: u32,
    tlas_enabled: u32,
    id: u32,
) void {
    if (id >= level_count) {
        return;
    }
    const node_idx: u32 = b_nodes[table_offset + level_start + id];
    const node: bvh.Qbvh8Node = loadQbvh8Node(node_idx);

    var lowers_x: [bvh.qbvh8_branching]f32 = .{ 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 };
    var uppers_x: [bvh.qbvh8_branching]f32 = .{ 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 };
    var lowers_y: [bvh.qbvh8_branching]f32 = .{ 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 };
    var uppers_y: [bvh.qbvh8_branching]f32 = .{ 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 };
    var lowers_z: [bvh.qbvh8_branching]f32 = .{ 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 };
    var uppers_z: [bvh.qbvh8_branching]f32 = .{ 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 };
    var valid_mask: u32 = 0;

    var slot: u32 = 0;
    var bit: u32 = 1;
    while (slot < bvh.qbvh8_branching) : (slot += 1) {
        const meta: u32 = node.slotMeta(slot);
        if (meta != bvh.qbvh8_meta_empty) {
            var slot_box: bvh.Bounds3 = bvh.Bounds3.empty;
            if (bvh.isQbvh8InternalMeta(meta)) {
                const child_idx: u32 = node.child_base_idx + bvh.qbvh8InternalChildOffset(meta);
                slot_box = qbvh8NodeWorldBounds(loadQbvh8Node(child_idx));
            } else if (bvh.isQbvh8LeafMeta(meta)) {
                const first: u32 = node.tri_base_idx + bvh.qbvh8LeafPrimOffset(meta);
                const count: u32 = bvh.qbvh8LeafPrimCount(meta);
                if (tlas_enabled != 0) {
                    var inst_k: u32 = 0;
                    while (inst_k < count) : (inst_k += 1) {
                        const inst: bvh.GpuInstance = loadGpuInstance(first + inst_k);
                        const obj_to_world: bvh.Affine3 = inst.world_to_obj.invert();
                        if (inst.blas_root_node == bvh.invalid_id) {
                            slot_box.extendPoint(obj_to_world.transformPoint(vec(0.0, 0.0, 0.0)));
                        } else {
                            const blas_root: bvh.Qbvh8Node = loadQbvh8Node(inst.blas_root_node);
                            var bs: u32 = 0;
                            while (bs < bvh.qbvh8_branching) : (bs += 1) {
                                if (blas_root.slotMeta(bs) != bvh.qbvh8_meta_empty) {
                                    slot_box.extend(obj_to_world.transformBounds(blas_root.slotBounds(bs)));
                                }
                            }
                        }
                    }
                } else {
                    var tri_k: u32 = 0;
                    while (tri_k < count) : (tri_k += 1) {
                        const tv: bvh.TriVerts = loadTriVerts(first + tri_k);
                        slot_box.extendPoint(tv.v0);
                        slot_box.extendPoint(tv.v1);
                        slot_box.extendPoint(tv.v2);
                    }
                }
            }
            if (slot_box.lower[0] <= slot_box.upper[0]) {
                lowers_x[slot] = slot_box.lower[0];
                uppers_x[slot] = slot_box.upper[0];
                lowers_y[slot] = slot_box.lower[1];
                uppers_y[slot] = slot_box.upper[1];
                lowers_z[slot] = slot_box.lower[2];
                uppers_z[slot] = slot_box.upper[2];
                valid_mask |= bit;
            }
        }
        bit <<= 1;
    }

    const qx: GpuQuantizedAxis = quantizeAxisGpu(lowers_x, uppers_x, valid_mask);
    const qy: GpuQuantizedAxis = quantizeAxisGpu(lowers_y, uppers_y, valid_mask);
    const qz: GpuQuantizedAxis = quantizeAxisGpu(lowers_z, uppers_z, valid_mask);
    storeQbvh8NodeBounds(
        node_idx,
        vec(qx.origin, qy.origin, qz.origin),
        vec(qx.scale, qy.scale, qz.scale),
        qx.words,
        qy.words,
        qz.words,
    );
    _ = k.atomicAdd(b_stats, stat_refit_nodes, 1);
}

/// Portable WebGPU + Vulkan level-parallel GPU bottom-up `QBVH8` refit kernel.
/// Dispatched once per level of `bvtree.buildQbvh8RefitSchedule` (typically only
/// 3-4 levels instead of 10-12 for `BVH2`) with zero CPU node upload.
pub fn refitQbvh8Level(id: u32) void {
    refitQbvh8NodeAt(P.refit_table_offset, P.refit_level_start, P.refit_level_count, P.tlas_enabled, id);
}

/// Native Vulkan push-constant (`Pipe.runPushed`) fast path for bottom-up `QBVH8` refit.
/// Identical math to `refitQbvh8Level`, streaming all tree levels inside ONE command batch
/// with zero per-level uniform uploads. Never translated to WebGPU WGSL.
pub fn refitQbvh8LevelPushed(id: u32) void {
    refitQbvh8NodeAt(
        pushed.refit_table_offset,
        pushed.refit_level_start,
        pushed.refit_level_count,
        pushed.tlas_enabled,
        id,
    );
}

/// Portable WebGPU + Vulkan kernel list (all 15 entries translated by `spv2wgsl`).
pub const portable_kernels = [_][:0]const u8{
    "renderTestPattern",
    "wfInitRays",
    "wfTraceBvh2",
    "wfTraceQbvh8",
    "wfShadowBvh2",
    "wfShadowQbvh8",
    "wfShadeBounce",
    "wfShadeDebug",
    "wfAccumulate",
    "wfDenoisePrefilter",
    "wfDenoiseAtrous",
    "tonemapDisplay",
    "computeBoundsAtomic",
    "refitBvh2Level",
    "refitQbvh8Level",
};

/// Native-only Vulkan fast-path entries (never translated to WebGPU WGSL).
pub const native_kernels = [_][:0]const u8{
    "refitBvh2LevelPushed",
    "refitQbvh8LevelPushed",
};

/// Active kernel list consumed by `z.Compute(@This())`: 15 portable kernels on WebGPU,
/// plus native-only push-constant refit kernels on desktop Vulkan builds.
pub const kernels = if (is_web_tier)
    portable_kernels
else
    portable_kernels ++ native_kernels;

comptime {
    for (portable_kernels) |name| {
        k.installKernelLean(@This(), name);
    }
    for (native_kernels) |name| {
        k.installKernelLean(@This(), name);
    }
}

/// CPU-twin test driver matching `raytracer.dispatchDenoiseAndTonemap`: runs
/// `wfDenoisePrefilter` -> 3x `wfDenoiseAtrous` (`step = 1, 2, 4`) -> `tonemapDisplay`
/// when `enable_denoise != 0` in shaded view, or direct `tonemapDisplay` otherwise.
fn runDenoiseAndTonemapCpu(base_params: Params) void {
    var p: Params = base_params;
    p.wf_vec_base = max_pixels;
    p.wf_u32_base = max_pixels;
    p.gbuf_base = default_gbuf_base;
    p.denoise_pong_base = default_denoise_pong_base;

    if (p.enable_denoise != 0 and p.debug_view == debug_shaded) {
        p.tile_x = 0;
        p.tile_y = 0;
        p.tile_width = p.width;
        p.tile_height = p.height;
        const full_pixels: u32 = p.width * p.height;

        g.P = p;
        var pid: u32 = 0;
        while (pid < full_pixels) : (pid += 1) {
            wfDenoisePrefilter(pid);
        }

        const steps = [_]u32{ 1, 2, 4 };
        for (steps, 0..) |st, idx| {
            p.denoise_step = st;
            p.denoise_src_is_pong = @intCast(idx & 1);
            g.P = p;
            pid = 0;
            while (pid < full_pixels) : (pid += 1) {
                wfDenoiseAtrous(pid);
            }
        }

        p.denoise_src_is_pong = 1;
        g.P = p;
        pid = 0;
        while (pid < full_pixels) : (pid += 1) {
            tonemapDisplay(pid);
        }
    } else {
        const tile_pixels: u32 = p.tile_width * p.tile_height;
        g.P = p;
        var pid: u32 = 0;
        while (pid < tile_pixels) : (pid += 1) {
            tonemapDisplay(pid);
        }
    }
}

/// CPU-twin test driver matching `raytracer.dispatchWavefrontTile`: executes
/// `wfInitRays` -> (`wfTrace*` -> `wfShadeBounce`/`wfShadeDebug` -> optional `wfShadow*`)
/// -> `wfAccumulate` -> optional SVGF denoise + `tonemapDisplay` across all tile pixels.
fn runWavefrontTileCpu(
    comptime node_format: bvh.NodeFormat,
    base_params: Params,
    include_tonemap: bool,
) void {
    const total_pixels: u32 = base_params.tile_width * base_params.tile_height;
    const is_path_mode: bool = base_params.debug_view == debug_shaded and
        base_params.integrator_mode == integrator_path_trace;
    const spp: u32 = if (is_path_mode) @max(base_params.samples_per_frame, 1) else 1;
    const base_sample: u32 = @max(base_params.sample_count, 1);

    var s_idx: u32 = 0;
    while (s_idx < spp) : (s_idx += 1) {
        var step_params: Params = base_params;
        step_params.sample_count = base_sample + s_idx;
        step_params.clear_accum = if (s_idx == 0) base_params.clear_accum else 0;
        step_params.wf_vec_base = max_pixels;
        step_params.wf_u32_base = max_pixels;
        step_params.gbuf_base = default_gbuf_base;
        step_params.denoise_pong_base = default_denoise_pong_base;
        g.P = step_params;

        var tid: u32 = 0;
        while (tid < total_pixels) : (tid += 1) {
            wfInitRays(tid);
        }

        if (is_path_mode) {
            const bounces: u32 = @max(step_params.max_bounces, 1);
            const run_shadows: bool = step_params.enable_shadows != 0 and
                step_params.light_kind != light_furnace;
            var b: u32 = 0;
            while (b < bounces) : (b += 1) {
                tid = 0;
                while (tid < total_pixels) : (tid += 1) {
                    if (node_format == .qbvh8) {
                        wfTraceQbvh8(tid);
                    } else {
                        wfTraceBvh2(tid);
                    }
                }
                tid = 0;
                while (tid < total_pixels) : (tid += 1) {
                    wfShadeBounce(tid);
                }
                if (run_shadows) {
                    tid = 0;
                    while (tid < total_pixels) : (tid += 1) {
                        if (node_format == .qbvh8) {
                            wfShadowQbvh8(tid);
                        } else {
                            wfShadowBvh2(tid);
                        }
                    }
                }
            }
        } else {
            tid = 0;
            while (tid < total_pixels) : (tid += 1) {
                if (node_format == .qbvh8) {
                    wfTraceQbvh8(tid);
                } else {
                    wfTraceBvh2(tid);
                }
            }
            tid = 0;
            while (tid < total_pixels) : (tid += 1) {
                wfShadeDebug(tid);
            }
            if (step_params.debug_view == debug_shaded and step_params.enable_shadows != 0) {
                tid = 0;
                while (tid < total_pixels) : (tid += 1) {
                    if (node_format == .qbvh8) {
                        wfShadowQbvh8(tid);
                    } else {
                        wfShadowBvh2(tid);
                    }
                }
            }
        }

        tid = 0;
        while (tid < total_pixels) : (tid += 1) {
            wfAccumulate(tid);
        }
        if (include_tonemap and s_idx + 1 == spp) {
            runDenoiseAndTonemapCpu(step_params);
        }
    }
}

test "rt_kernels: Params alignment, IEC sRGB transfer curve, and ACES safety" {
    try expectEqual(@as(usize, 0), @sizeOf(Params) % 16);
    try expectEqual(@as(u32, 0xFF000000), packRgba8(vec(0.0, 0.0, 0.0)));
    try expectEqual(@as(u32, 0xFFFFFFFF), packRgba8(vec(1.0, 1.0, 1.0)));

    // IEC 61966-2-1 sRGB linear toe below 0.0031308 and mid-gray (~0.5 linear -> ~0.735 sRGB).
    try expectApproxEqAbs(@as(f32, 0.01292), linearToSrgbChannel(0.001), 1.0e-5);
    try expectApproxEqAbs(@as(f32, 0.73536), linearToSrgbChannel(0.5), 1.0e-4);

    // ACES clamps negative inputs safely and preserves strict channel ordering.
    const mapped: Vec = acesFilmic(vec(1.0, 0.5, -2.0));
    try expect(mapped[0] > mapped[1] and mapped[1] > mapped[2]);
    try expect(mapped[0] <= 1.0 and mapped[2] == 0.0);
}

test "rt_kernels: top row points up (+Y sky) and bottom row points down (-Y ground)" {
    const cam3d: Camera3D = .{
        .position = vec(0.0, 1.5, 4.0),
        .target = vec(0.0, 1.5, 0.0),
        .fovy_deg = 45.0,
    };
    const w: u32 = 16;
    const h: u32 = 16;
    const ray_cam: RayCamera = cam3d.rayBasis(_f32(w), _f32(h));
    const viewport_top_left: Vec = ray_cam.px00 + ray_cam.pdv * splat(_f32(h - 1));
    const step_down: Vec = -ray_cam.pdv;
    const params: Params = .{
        .cam_origin_x = ray_cam.origin[0],
        .cam_origin_y = ray_cam.origin[1],
        .cam_origin_z = ray_cam.origin[2],
        .viewport_top_left_x = viewport_top_left[0],
        .viewport_top_left_y = viewport_top_left[1],
        .viewport_top_left_z = viewport_top_left[2],
        .pixel_step_right_x = ray_cam.pdu[0],
        .pixel_step_right_y = ray_cam.pdu[1],
        .pixel_step_right_z = ray_cam.pdu[2],
        .pixel_step_down_x = step_down[0],
        .pixel_step_down_y = step_down[1],
        .pixel_step_down_z = step_down[2],
        .width = w,
        .height = h,
        .tile_width = w,
        .tile_height = h,
    };
    const top_dir: Vec = pixelRayDirection(params, w / 2, 0);
    const bot_dir: Vec = pixelRayDirection(params, w / 2, h - 1);
    try expect(top_dir[1] > 0.1);
    try expect(bot_dir[1] < -0.1);
}

test "rt_kernels: traceBvh2Gpu matches brute-force oracle across all 3 robust modes on Cornell Box" {
    const gpa: Allocator = testing_allocator;
    const tris: []bvh.Triangle = try bvh.buildCornellBoxMesh(gpa);
    defer gpa.free(tris);
    var tree: bvh.Bvh2 = try bvh.buildBvh2(gpa, tris, .{});
    defer tree.deinit(gpa);

    tree.packGpuBuffers(&g.B.nodes, &g.B.prims, &g.B.prim_meta);
    const default_mat: [material_vec4s]Vec = (Material{}).pack();
    for (0..6) |mat_idx| {
        const base: usize = mat_idx * material_vec4s;
        @memcpy(g.B.materials[base .. base + material_vec4s], &default_mat);
    }

    const w: u32 = 16;
    const h: u32 = 16;
    const cam3d: Camera3D = .{
        .position = vec(0.0, 1.0, 3.6),
        .target = vec(0.0, 1.0, 0.0),
        .fovy_deg = 45.0,
    };
    const ray_cam: RayCamera = cam3d.rayBasis(_f32(w), _f32(h));
    const viewport_top_left: Vec = ray_cam.px00 + ray_cam.pdv * splat(_f32(h - 1));
    const step_down: Vec = -ray_cam.pdv;
    const node_count: u32 = _u32(tree.nodes.len);

    inline for ([_]bvh.RobustMode{ .fast_moeller, .robust_pluecker, .robust_woop }) |mode| {
        const params: Params = .{
            .cam_origin_x = ray_cam.origin[0],
            .cam_origin_y = ray_cam.origin[1],
            .cam_origin_z = ray_cam.origin[2],
            .viewport_top_left_x = viewport_top_left[0],
            .viewport_top_left_y = viewport_top_left[1],
            .viewport_top_left_z = viewport_top_left[2],
            .pixel_step_right_x = ray_cam.pdu[0],
            .pixel_step_right_y = ray_cam.pdu[1],
            .pixel_step_right_z = ray_cam.pdu[2],
            .pixel_step_down_x = step_down[0],
            .pixel_step_down_y = step_down[1],
            .pixel_step_down_z = step_down[2],
            .width = w,
            .height = h,
            .tile_width = w,
            .tile_height = h,
            .robust_mode = @backingInt(mode),
            .node_count = node_count,
            .light_kind = light_indoor_point,
            .enable_shadows = 1,
        };

        var py: u32 = 0;
        var hits_found: u32 = 0;
        while (py < h) : (py += 1) {
            var px: u32 = 0;
            while (px < w) : (px += 1) {
                const ray: bvh.TraceRay = .{
                    .origin = ray_cam.origin,
                    .dir = pixelRayDirection(params, px, py),
                    .t_near = 1.0e-4,
                    .t_far = 1.0e5,
                };
                const gpu_hit: GpuHit = traceBvh2Gpu(
                    .closest,
                    mode,
                    .none,
                    0,
                    node_count,
                    false,
                    bvh.default_instance_mask,
                    ray,
                );
                const ref_hit: ?bvh.Hit = bvh.traceBruteForce(.closest, mode, .none, tris, ray);
                try expectEqual(@as(u32, 0), gpu_hit.stack_overflows);
                try expectEqual(ref_hit != null, gpu_hit.hit);
                if (ref_hit) |ref| {
                    hits_found += 1;
                    try expectApproxEqAbs(ref.t, gpu_hit.t, 1.0e-4);
                    const got_prim_id: u32 = g.B.prim_meta[gpu_hit.tri_index * bvh.tri_meta_words];
                    if (got_prim_id != ref.prim_id) {
                        const tie_hit: ?bvh.TriHit = bvh.intersectTriangle(
                            mode,
                            .none,
                            ray,
                            bvh.WoopPrecalc.init(ray.dir),
                            tris[got_prim_id].verts(),
                        );
                        try expect(tie_hit != null);
                        try expectApproxEqAbs(ref.t, tie_hit.?.t, 1.0e-4);
                    }
                }
            }
        }
        try expect(hits_found > 100);
    }

    // Exercise the full Wavefront `BVH2` + `tonemapDisplay` pipeline on the CPU twin.
    @memset(&g.B.stats, 0);
    const run_params: Params = .{
        .cam_origin_x = ray_cam.origin[0],
        .cam_origin_y = ray_cam.origin[1],
        .cam_origin_z = ray_cam.origin[2],
        .viewport_top_left_x = viewport_top_left[0],
        .viewport_top_left_y = viewport_top_left[1],
        .viewport_top_left_z = viewport_top_left[2],
        .pixel_step_right_x = ray_cam.pdu[0],
        .pixel_step_right_y = ray_cam.pdu[1],
        .pixel_step_right_z = ray_cam.pdu[2],
        .pixel_step_down_x = step_down[0],
        .pixel_step_down_y = step_down[1],
        .pixel_step_down_z = step_down[2],
        .width = w,
        .height = h,
        .tile_width = w,
        .tile_height = h,
        .sample_count = 1,
        .robust_mode = @backingInt(bvh.RobustMode.robust_pluecker),
        .node_count = node_count,
        .light_kind = light_indoor_point,
        .enable_shadows = 1,
        .integrator_mode = integrator_direct,
    };
    const total_pixels: u32 = w * h;
    runWavefrontTileCpu(.bvh2, run_params, true);
    try expectEqual(total_pixels, g.B.stats[stat_rays]);
    try expect(g.B.stats[stat_hits] > 100);
    try expect(g.B.stats[stat_shadow_rays] > 80);
    try expect(g.B.stats[stat_max_node_steps] > 0);
    try expect(g.B.stats[stat_max_tri_tests] > 0);
    try expectEqual(@as(u32, 0), g.B.stats[stat_stack_overflows]);
    try expectEqual(@as(u32, 0), g.B.stats[stat_nan_guards]);
    _ = inf;
}

test "rt_kernels: traceQbvh8Gpu and Wavefront QBVH8 match brute-force oracle and BVH2 pixels" {
    const gpa: Allocator = testing_allocator;
    const tris: []bvh.Triangle = try bvh.buildCornellBoxMesh(gpa);
    defer gpa.free(tris);
    var bvh2_tree: bvh.Bvh2 = try bvh.buildBvh2(gpa, tris, .{});
    defer bvh2_tree.deinit(gpa);
    var qbvh_tree: bvh.Qbvh8 = try bvh.buildQbvh8(gpa, tris, .{});
    defer qbvh_tree.deinit(gpa);

    const default_mat: [material_vec4s]Vec = (Material{}).pack();
    for (0..6) |mat_idx| {
        const base: usize = mat_idx * material_vec4s;
        @memcpy(g.B.materials[base .. base + material_vec4s], &default_mat);
    }

    const w: u32 = 16;
    const h: u32 = 16;
    const total_pixels: u32 = w * h;
    const cam3d: Camera3D = .{
        .position = vec(0.0, 1.0, 3.6),
        .target = vec(0.0, 1.0, 0.0),
        .fovy_deg = 45.0,
    };
    const ray_cam: RayCamera = cam3d.rayBasis(_f32(w), _f32(h));
    const viewport_top_left: Vec = ray_cam.px00 + ray_cam.pdv * splat(_f32(h - 1));
    const step_down: Vec = -ray_cam.pdv;

    // First render baseline `BVH2` image into `bvh2_pixels`.
    bvh2_tree.packGpuBuffers(&g.B.nodes, &g.B.prims, &g.B.prim_meta);
    const bvh2_params: Params = .{
        .cam_origin_x = ray_cam.origin[0],
        .cam_origin_y = ray_cam.origin[1],
        .cam_origin_z = ray_cam.origin[2],
        .viewport_top_left_x = viewport_top_left[0],
        .viewport_top_left_y = viewport_top_left[1],
        .viewport_top_left_z = viewport_top_left[2],
        .pixel_step_right_x = ray_cam.pdu[0],
        .pixel_step_right_y = ray_cam.pdu[1],
        .pixel_step_right_z = ray_cam.pdu[2],
        .pixel_step_down_x = step_down[0],
        .pixel_step_down_y = step_down[1],
        .pixel_step_down_z = step_down[2],
        .width = w,
        .height = h,
        .tile_width = w,
        .tile_height = h,
        .sample_count = 1,
        .robust_mode = @backingInt(bvh.RobustMode.robust_pluecker),
        .node_count = _u32(bvh2_tree.nodes.len),
        .light_kind = light_indoor_point,
        .enable_shadows = 1,
        .integrator_mode = integrator_direct,
    };
    var bvh2_pixels: [w * h]u32 = undefined;
    runWavefrontTileCpu(.bvh2, bvh2_params, true);
    @memcpy(&bvh2_pixels, g.B.display[0..total_pixels]);

    // Now upload `QBVH8` and verify brute-force oracle across all 3 modes + pixel parity with `BVH2`.
    qbvh_tree.packGpuBuffers(&g.B.nodes, &g.B.prims, &g.B.prim_meta);
    const qbvh_node_count: u32 = _u32(qbvh_tree.nodes.len);

    inline for ([_]bvh.RobustMode{ .fast_moeller, .robust_pluecker, .robust_woop }) |mode| {
        var py: u32 = 0;
        var hits_found: u32 = 0;
        while (py < h) : (py += 1) {
            var px: u32 = 0;
            while (px < w) : (px += 1) {
                const ray: bvh.TraceRay = .{
                    .origin = ray_cam.origin,
                    .dir = pixelRayDirection(bvh2_params, px, py),
                    .t_near = 1.0e-4,
                    .t_far = 1.0e5,
                };
                const gpu_hit: GpuHit = traceQbvh8Gpu(
                    .closest,
                    mode,
                    .none,
                    0,
                    qbvh_node_count,
                    false,
                    bvh.default_instance_mask,
                    ray,
                );
                const ref_hit: ?bvh.Hit = bvh.traceBruteForce(.closest, mode, .none, tris, ray);
                try expectEqual(@as(u32, 0), gpu_hit.stack_overflows);
                try expectEqual(ref_hit != null, gpu_hit.hit);
                if (ref_hit) |ref| {
                    hits_found += 1;
                    try expectApproxEqAbs(ref.t, gpu_hit.t, 1.0e-4);
                }
            }
        }
        try expect(hits_found > 100);
    }

    @memset(&g.B.stats, 0);
    var qbvh_params: Params = bvh2_params;
    qbvh_params.node_format = @backingInt(bvh.NodeFormat.qbvh8);
    qbvh_params.node_count = qbvh_node_count;
    runWavefrontTileCpu(.qbvh8, qbvh_params, true);
    for (0..total_pixels) |pid| {
        try expectEqual(bvh2_pixels[pid], g.B.display[pid]);
    }
    try expectEqual(total_pixels, g.B.stats[stat_rays]);
    try expectEqual(@as(u32, 0), g.B.stats[stat_stack_overflows]);
    try expectEqual(@as(u32, 0), g.B.stats[stat_nan_guards]);
}

test "rt_kernels: two-level TLAS/BLAS GPU traversal matches world-space oracle and BVH2/QBVH8 pixel parity" {
    const gpa: Allocator = testing_allocator;

    const torus: []bvh.Triangle = try bvh.buildTorusMesh(gpa, 0.72, 0.24, 12, 8, 1);
    defer gpa.free(torus);
    const crystal: []bvh.Triangle = try bvh.buildCrystalSpireMesh(gpa, 2);
    defer gpa.free(crystal);
    const platform: []bvh.Triangle = try bvh.buildGroundPlatformMesh(gpa, 3.6, 0);
    defer gpa.free(platform);
    const meshes = [_][]const bvh.Triangle{ torus, crystal, platform };

    var blases2: [3]bvh.Bvh2 = undefined;
    var blases8: [3]bvh.Qbvh8 = undefined;
    for (meshes, 0..) |m, i| {
        blases2[i] = try bvh.buildBvh2(gpa, m, .{});
        blases8[i] = try bvh.buildQbvh8(gpa, m, .{});
    }
    defer for (&blases2) |*b| {
        b.deinit(gpa);
    };
    defer for (&blases8) |*b| {
        b.deinit(gpa);
    };

    // Build 12 diverse instances including non-uniform scaling, mirrored `det < 0`,
    // material overrides, and mixed visibility masks (`0x01`, `0x02`).
    var instances: [12]bvh.Instance = undefined;
    instances[0] = bvh.Instance.init(bvh.Affine3.identity, 2, 0, 1, 0xFF);
    instances[1] = bvh.Instance.init(
        bvh.Affine3.fromTrs(vec(0.0, 1.0, 0.0), vec(0.3, 0.7, 0.2), vec(1.1, 0.85, 1.1)),
        0,
        1,
        2,
        0xFF,
    );
    for (2..12) |idx| {
        const angle: f32 = _f32(idx - 2) * 0.6283185;
        const mirror_x: f32 = if (idx % 3 == 0) -0.75 else 0.75;
        const xform: bvh.Affine3 = .fromTrs(
            vec(@cos(angle) * 2.1, 0.55 + _f32(idx % 3) * 0.45, @sin(angle) * 2.1),
            vec(angle * 0.4, angle, angle * 0.25),
            vec(mirror_x, 0.9 + _f32(idx % 2) * 0.4, 0.65),
        );
        const mask: u32 = if (idx % 4 == 0) 0x02 else 0x01;
        instances[idx] = bvh.Instance.init(xform, @intCast(idx % 2), _u32(idx), @intCast((idx % 5) + 1), mask);
    }

    var tlas2: bvh.TlasBvh2 = try bvh.buildTlasBvh2(gpa, &blases2, &instances, .{});
    defer tlas2.deinit(gpa);
    var tlas8: bvh.TlasQbvh8 = try bvh.buildTlasQbvh8(gpa, &blases8, &instances, .{});
    defer tlas8.deinit(gpa);

    const palette = [_]Material{
        .{ .albedo = vec(0.55, 0.58, 0.64) },
        .{ .albedo = vec(0.84, 0.34, 0.22) },
        .{ .albedo = vec(0.18, 0.68, 0.46) },
        .{ .albedo = vec(0.24, 0.50, 0.84) },
        .{ .albedo = vec(0.86, 0.66, 0.22) },
        .{ .albedo = vec(0.66, 0.36, 0.78) },
    };
    for (palette, 0..) |mat, mat_idx| {
        const packed_mat: [material_vec4s]Vec = mat.pack();
        const base: usize = mat_idx * material_vec4s;
        @memcpy(g.B.materials[base .. base + material_vec4s], &packed_mat);
    }

    const w: u32 = 16;
    const h: u32 = 16;
    const total_pixels: u32 = w * h;
    const cam3d: Camera3D = .{
        .position = vec(4.6, 2.7, 4.6),
        .target = vec(0.0, 0.75, 0.0),
        .fovy_deg = 45.0,
    };
    const ray_cam: RayCamera = cam3d.rayBasis(_f32(w), _f32(h));
    const viewport_top_left: Vec = ray_cam.px00 + ray_cam.pdv * splat(_f32(h - 1));
    const step_down: Vec = -ray_cam.pdv;

    // 1. Pack two-level BVH2 into GPU storage buffers and test oracle + full render.
    var blas2_roots: [3]u32 = undefined;
    bvh.packTwoLevelBvh2Gpu(
        &tlas2,
        &blases2,
        &g.B.nodes,
        &g.B.prims,
        &g.B.prim_meta,
        &g.B.instances,
        &blas2_roots,
    );
    const layout2: bvh.TwoLevelGpuLayout = bvh.measureTwoLevelBvh2Layout(&tlas2, &blases2);
    const bvh2_params: Params = .{
        .cam_origin_x = ray_cam.origin[0],
        .cam_origin_y = ray_cam.origin[1],
        .cam_origin_z = ray_cam.origin[2],
        .viewport_top_left_x = viewport_top_left[0],
        .viewport_top_left_y = viewport_top_left[1],
        .viewport_top_left_z = viewport_top_left[2],
        .pixel_step_right_x = ray_cam.pdu[0],
        .pixel_step_right_y = ray_cam.pdu[1],
        .pixel_step_right_z = ray_cam.pdu[2],
        .pixel_step_down_x = step_down[0],
        .pixel_step_down_y = step_down[1],
        .pixel_step_down_z = step_down[2],
        .width = w,
        .height = h,
        .tile_width = w,
        .tile_height = h,
        .sample_count = 1,
        .robust_mode = @backingInt(bvh.RobustMode.robust_pluecker),
        .node_count = _u32(layout2.total_nodes),
        .light_kind = light_directional_sky,
        .enable_shadows = 1,
        .tlas_enabled = 1,
        .integrator_mode = integrator_direct,
    };

    for ([_]u32{ 0xFF, 0x01 }) |ray_mask| {
        inline for ([_]bvh.RobustMode{ .fast_moeller, .robust_pluecker, .robust_woop }) |mode| {
            var py: u32 = 0;
            while (py < h) : (py += 1) {
                var px: u32 = 0;
                while (px < w) : (px += 1) {
                    const ray: bvh.TraceRay = .{
                        .origin = ray_cam.origin,
                        .dir = pixelRayDirection(bvh2_params, px, py),
                        .t_near = 1.0e-4,
                        .t_far = 1.0e5,
                    };
                    const hit2: GpuHit = traceBvh2Gpu(
                        .closest,
                        mode,
                        .none,
                        0,
                        _u32(layout2.total_nodes),
                        true,
                        ray_mask,
                        ray,
                    );
                    const ref_hit: ?bvh.Hit = bvh.traceInstancedBruteForce(
                        .closest,
                        mode,
                        .none,
                        &meshes,
                        &instances,
                        ray,
                        ray_mask,
                    );
                    try expectEqual(@as(u32, 0), hit2.stack_overflows);
                    try expectEqual(ref_hit != null, hit2.hit);
                    if (ref_hit) |ref| {
                        try expectApproxEqAbs(ref.t, hit2.t, 5.0e-4);
                        if (hit2.instance_id == ref.instance_id) {
                            const n_ref: Vec = normalize3(ref.geom_normal);
                            const n_gpu: Vec = normalize3(hit2.geom_normal);
                            try expect(dot3(n_ref, n_gpu) > 0.999);
                        }
                    }
                    const ref_occ: bool = bvh.traceInstancedBruteForce(
                        .occluded,
                        mode,
                        .none,
                        &meshes,
                        &instances,
                        ray,
                        ray_mask,
                    ) != null;
                    const occ2: bool = traceBvh2Gpu(
                        .occluded,
                        mode,
                        .none,
                        0,
                        _u32(layout2.total_nodes),
                        true,
                        ray_mask,
                        ray,
                    ).hit;
                    try expectEqual(ref_occ, occ2);
                }
            }
        }
    }

    var bvh2_pixels: [w * h]u32 = undefined;
    runWavefrontTileCpu(.bvh2, bvh2_params, true);
    @memcpy(&bvh2_pixels, g.B.display[0..total_pixels]);

    // 2. Pack two-level QBVH8 into GPU storage buffers and verify oracle + exact pixel parity with BVH2.
    var blas8_roots: [3]u32 = undefined;
    bvh.packTwoLevelQbvh8Gpu(
        &tlas8,
        &blases8,
        &g.B.nodes,
        &g.B.prims,
        &g.B.prim_meta,
        &g.B.instances,
        &blas8_roots,
    );
    const layout8: bvh.TwoLevelGpuLayout = bvh.measureTwoLevelQbvh8Layout(&tlas8, &blases8);
    var qbvh_params: Params = bvh2_params;
    qbvh_params.node_format = @backingInt(bvh.NodeFormat.qbvh8);
    qbvh_params.node_count = _u32(layout8.total_nodes);

    for ([_]u32{ 0xFF, 0x01 }) |ray_mask| {
        inline for ([_]bvh.RobustMode{ .fast_moeller, .robust_pluecker, .robust_woop }) |mode| {
            var py: u32 = 0;
            while (py < h) : (py += 1) {
                var px: u32 = 0;
                while (px < w) : (px += 1) {
                    const ray: bvh.TraceRay = .{
                        .origin = ray_cam.origin,
                        .dir = pixelRayDirection(qbvh_params, px, py),
                        .t_near = 1.0e-4,
                        .t_far = 1.0e5,
                    };
                    const hit8: GpuHit = traceQbvh8Gpu(
                        .closest,
                        mode,
                        .none,
                        0,
                        _u32(layout8.total_nodes),
                        true,
                        ray_mask,
                        ray,
                    );
                    const ref_hit: ?bvh.Hit = bvh.traceInstancedBruteForce(
                        .closest,
                        mode,
                        .none,
                        &meshes,
                        &instances,
                        ray,
                        ray_mask,
                    );
                    try expectEqual(@as(u32, 0), hit8.stack_overflows);
                    try expectEqual(ref_hit != null, hit8.hit);
                    if (ref_hit) |ref| {
                        try expectApproxEqAbs(ref.t, hit8.t, 5.0e-4);
                        if (hit8.instance_id == ref.instance_id) {
                            const n_ref: Vec = normalize3(ref.geom_normal);
                            const n_gpu: Vec = normalize3(hit8.geom_normal);
                            try expect(dot3(n_ref, n_gpu) > 0.999);
                        }
                    }
                    const ref_occ: bool = bvh.traceInstancedBruteForce(
                        .occluded,
                        mode,
                        .none,
                        &meshes,
                        &instances,
                        ray,
                        ray_mask,
                    ) != null;
                    const occ8: bool = traceQbvh8Gpu(
                        .occluded,
                        mode,
                        .none,
                        0,
                        _u32(layout8.total_nodes),
                        true,
                        ray_mask,
                        ray,
                    ).hit;
                    try expectEqual(ref_occ, occ8);
                }
            }
        }
    }

    @memset(&g.B.stats, 0);
    runWavefrontTileCpu(.qbvh8, qbvh_params, true);
    for (0..total_pixels) |pid| {
        try expectEqual(bvh2_pixels[pid], g.B.display[pid]);
    }
    try expectEqual(total_pixels, g.B.stats[stat_rays]);
    try expect(g.B.stats[stat_hits] > 80);
    try expectEqual(@as(u32, 0), g.B.stats[stat_stack_overflows]);
    try expectEqual(@as(u32, 0), g.B.stats[stat_nan_guards]);

    // 3. Verify incremental dynamic TLAS REFIT (`packTlasUpdateQbvh8Gpu` touches ZERO BLAS nodes).
    for (1..instances.len) |idx| {
        const spin: bvh.Affine3 = .mul(bvh.Affine3.fromRotationY(0.45), instances[idx].obj_to_world);
        instances[idx].setTransform(.mul(bvh.Affine3.fromTranslation(vec(0.2, 0.15, -0.25)), spin));
    }
    const scratch: []bvh.Bounds3 = try gpa.alloc(bvh.Bounds3, tlas8.nodes.len);
    defer gpa.free(scratch);
    bvh.refitTlasQbvh8(&tlas8, &blases8, &instances, scratch);
    bvh.packTlasUpdateQbvh8Gpu(
        &tlas8,
        &blas8_roots,
        g.B.nodes[0 .. tlas8.nodes.len * bvh.qbvh8_node_words],
        &g.B.instances,
    );
    var py: u32 = 0;
    while (py < h) : (py += 1) {
        var px: u32 = 0;
        while (px < w) : (px += 1) {
            const ray: bvh.TraceRay = .{
                .origin = ray_cam.origin,
                .dir = pixelRayDirection(qbvh_params, px, py),
                .t_near = 1.0e-4,
                .t_far = 1.0e5,
            };
            const hit8: GpuHit = traceQbvh8Gpu(
                .closest,
                .robust_pluecker,
                .none,
                0,
                _u32(layout8.total_nodes),
                true,
                0xFF,
                ray,
            );
            const ref_hit: ?bvh.Hit = bvh.traceInstancedBruteForce(
                .closest,
                .robust_pluecker,
                .none,
                &meshes,
                &instances,
                ray,
                0xFF,
            );
            try expectEqual(ref_hit != null, hit8.hit);
            if (ref_hit) |ref| {
                try expectApproxEqAbs(ref.t, hit8.t, 5.0e-4);
            }
        }
    }
}

test "rt_kernels: white furnace energy conservation across diffuse, metal, and dielectric BSDFs" {
    const gpa: Allocator = testing_allocator;
    var sphere_tris: ArrayList(bvh.Triangle) = .empty;
    defer sphere_tris.deinit(gpa);
    try bvh.appendUvSphere(gpa, &sphere_tris, vec(0.0, 0.0, 0.0), 0.75, 24, 14, 0);

    var qbvh: bvh.Qbvh8 = try bvh.buildQbvh8(gpa, sphere_tris.items, .{});
    defer qbvh.deinit(gpa);
    qbvh.packGpuBuffers(&g.B.nodes, &g.B.prims, &g.B.prim_meta);

    const w: u32 = 12;
    const h: u32 = 12;
    const total_pixels: u32 = w * h;
    const cam3d: Camera3D = .{
        .position = vec(0.0, 0.0, 2.2),
        .target = vec(0.0, 0.0, 0.0),
        .fovy_deg = 45.0,
    };
    const ray_cam: RayCamera = cam3d.rayBasis(_f32(w), _f32(h));
    const viewport_top_left: Vec = ray_cam.px00 + ray_cam.pdv * splat(_f32(h - 1));
    const step_down: Vec = -ray_cam.pdv;

    const furnace_materials = [_]Material{
        .{ .albedo = vec(1.0, 1.0, 1.0), .kind = material_diffuse },
        .{ .albedo = vec(1.0, 1.0, 1.0), .kind = material_metal, .roughness = 0.0 },
        .{ .albedo = vec(1.0, 1.0, 1.0), .kind = material_dielectric, .ior = 1.5, .roughness = 0.0 },
    };

    for (furnace_materials) |mat| {
        const packed_mat: [material_vec4s]Vec = mat.pack();
        @memcpy(g.B.materials[0..material_vec4s], &packed_mat);
        @memset(&g.B.stats, 0);

        const params: Params = .{
            .cam_origin_x = ray_cam.origin[0],
            .cam_origin_y = ray_cam.origin[1],
            .cam_origin_z = ray_cam.origin[2],
            .viewport_top_left_x = viewport_top_left[0],
            .viewport_top_left_y = viewport_top_left[1],
            .viewport_top_left_z = viewport_top_left[2],
            .pixel_step_right_x = ray_cam.pdu[0],
            .pixel_step_right_y = ray_cam.pdu[1],
            .pixel_step_right_z = ray_cam.pdu[2],
            .pixel_step_down_x = step_down[0],
            .pixel_step_down_y = step_down[1],
            .pixel_step_down_z = step_down[2],
            .width = w,
            .height = h,
            .tile_width = w,
            .tile_height = h,
            .sample_count = 1,
            .samples_per_frame = 8,
            .max_bounces = 12,
            .node_count = _u32(qbvh.nodes.len),
            .light_kind = light_furnace,
            .enable_shadows = 0,
            .integrator_mode = integrator_path_trace,
            .firefly_clamp = 0.0,
            .clear_accum = 1,
        };

        runWavefrontTileCpu(.qbvh8, params, false);

        // Center pixel hits the sphere head-on; an energy-conserving BSDF inside a
        // uniform (1, 1, 1) furnace must neither create nor destroy energy (avg == 1.0).
        const center_accum: Vec = g.B.accum[(h / 2) * w + (w / 2)];
        try expectEqual(@as(f32, 8.0), center_accum[3]);
        const avg_r: f32 = center_accum[0] / center_accum[3];
        const avg_g: f32 = center_accum[1] / center_accum[3];
        const avg_b: f32 = center_accum[2] / center_accum[3];
        try expectApproxEqAbs(@as(f32, 1.0), avg_r, 0.02);
        try expectApproxEqAbs(@as(f32, 1.0), avg_g, 0.02);
        try expectApproxEqAbs(@as(f32, 1.0), avg_b, 0.02);
        try expectEqual(@as(u32, 0), g.B.stats[stat_nan_guards]);
        try expectEqual(@as(u32, 0), g.B.stats[stat_stack_overflows]);
    }
    _ = total_pixels;
}

test "rt_kernels: wavefront path tracer BVH2 == QBVH8 parity on Cornell Showcase (GI, metal, glass)" {
    const gpa: Allocator = testing_allocator;
    const tris: []bvh.Triangle = try bvh.buildCornellShowcaseMesh(gpa);
    defer gpa.free(tris);
    var bvh2_tree: bvh.Bvh2 = try bvh.buildBvh2(gpa, tris, .{});
    defer bvh2_tree.deinit(gpa);
    var qbvh_tree: bvh.Qbvh8 = try bvh.buildQbvh8(gpa, tris, .{});
    defer qbvh_tree.deinit(gpa);

    const showcase_mats = [_]Material{
        .{ .albedo = vec(0.78, 0.77, 0.74) }, // 0: white matte
        .{ .albedo = vec(0.72, 0.14, 0.12) }, // 1: red wall
        .{ .albedo = vec(0.14, 0.62, 0.18) }, // 2: green wall
        .{ .kind = material_emissive, .emission = vec(14.0, 12.6, 10.4) }, // 3: area light
        .{ .albedo = vec(0.82, 0.80, 0.76) }, // 4: tall matte block
        .{ .albedo = vec(0.76, 0.78, 0.82) }, // 5: short matte block
        .{ .albedo = vec(0.98, 0.99, 1.00), .kind = material_dielectric, .ior = 1.5, .roughness = 0.0 },
        .{ .albedo = vec(0.92, 0.94, 0.96), .kind = material_metal, .roughness = 0.03 },
    };
    for (showcase_mats, 0..) |mat, mat_idx| {
        const packed_mat: [material_vec4s]Vec = mat.pack();
        const base: usize = mat_idx * material_vec4s;
        @memcpy(g.B.materials[base .. base + material_vec4s], &packed_mat);
    }

    const w: u32 = 16;
    const h: u32 = 16;
    const total_pixels: u32 = w * h;
    const cam3d: Camera3D = .{
        .position = vec(0.0, 1.0, 3.55),
        .target = vec(0.0, 1.0, 0.0),
        .fovy_deg = 45.0,
    };
    const ray_cam: RayCamera = cam3d.rayBasis(_f32(w), _f32(h));
    const viewport_top_left: Vec = ray_cam.px00 + ray_cam.pdv * splat(_f32(h - 1));
    const step_down: Vec = -ray_cam.pdv;

    const base_params: Params = .{
        .cam_origin_x = ray_cam.origin[0],
        .cam_origin_y = ray_cam.origin[1],
        .cam_origin_z = ray_cam.origin[2],
        .viewport_top_left_x = viewport_top_left[0],
        .viewport_top_left_y = viewport_top_left[1],
        .viewport_top_left_z = viewport_top_left[2],
        .pixel_step_right_x = ray_cam.pdu[0],
        .pixel_step_right_y = ray_cam.pdu[1],
        .pixel_step_right_z = ray_cam.pdu[2],
        .pixel_step_down_x = step_down[0],
        .pixel_step_down_y = step_down[1],
        .pixel_step_down_z = step_down[2],
        .width = w,
        .height = h,
        .tile_width = w,
        .tile_height = h,
        .max_bounces = 6,
        .samples_per_frame = 2,
        .light_kind = light_indoor_point,
        .enable_shadows = 1,
        .integrator_mode = integrator_path_trace,
        .robust_mode = 1,
    };

    // Pass 1 (`clear_accum = 1`, 2 spp) + Pass 2 (`clear_accum = 0`, 2 spp) = 4 spp on BVH2.
    bvh2_tree.packGpuBuffers(&g.B.nodes, &g.B.prims, &g.B.prim_meta);
    @memset(&g.B.stats, 0);
    var p2_pass1: Params = base_params;
    p2_pass1.node_count = _u32(bvh2_tree.nodes.len);
    p2_pass1.sample_count = 1;
    p2_pass1.clear_accum = 1;
    var p2_pass2: Params = p2_pass1;
    p2_pass2.sample_count = 3;
    p2_pass2.clear_accum = 0;

    runWavefrontTileCpu(.bvh2, p2_pass1, false);
    runWavefrontTileCpu(.bvh2, p2_pass2, true);
    const bvh2_peak_nodes: u32 = g.B.stats[stat_max_node_steps];
    var bvh2_pixels: [total_pixels]u32 = undefined;
    @memcpy(&bvh2_pixels, g.B.display[0..total_pixels]);

    // Exact same 2 passes on QBVH8 -> must produce bit-identical pixels and w == 4.0!
    qbvh_tree.packGpuBuffers(&g.B.nodes, &g.B.prims, &g.B.prim_meta);
    @memset(&g.B.stats, 0);
    var p8_pass1: Params = base_params;
    p8_pass1.node_count = _u32(qbvh_tree.nodes.len);
    p8_pass1.sample_count = 1;
    p8_pass1.clear_accum = 1;
    var p8_pass2: Params = p8_pass1;
    p8_pass2.sample_count = 3;
    p8_pass2.clear_accum = 0;

    runWavefrontTileCpu(.qbvh8, p8_pass1, false);
    runWavefrontTileCpu(.qbvh8, p8_pass2, true);

    try expectEqual(@as(u32, 0), g.B.stats[stat_nan_guards]);
    try expectEqual(@as(u32, 0), g.B.stats[stat_stack_overflows]);
    try expect(g.B.stats[stat_shadow_rays] > total_pixels);
    // QBVH8 worst-case single-ray node steps (`atomicMax`) must stay well below BVH2's peak.
    try expect(bvh2_peak_nodes > 0);
    try expect(g.B.stats[stat_max_node_steps] > 0);
    try expect(g.B.stats[stat_max_node_steps] < bvh2_peak_nodes);

    for (0..total_pixels) |i| {
        try expectEqual(@as(f32, 4.0), g.B.accum[i][3]);
        try expectEqual(bvh2_pixels[i], g.B.display[i]);
    }
}

test "rt_kernels: computeBoundsAtomic matches CPU Bounds3 bit-for-bit via atomicMin/atomicMax" {
    const gpa: Allocator = testing_allocator;
    const tris: []bvh.Triangle = try bvh.buildCornellShowcaseMesh(gpa);
    defer gpa.free(tris);
    var tree: bvh.Bvh2 = try bvh.buildBvh2(gpa, tris, .{});
    defer tree.deinit(gpa);

    tree.packGpuBuffers(&g.B.nodes, &g.B.prims, &g.B.prim_meta);
    @memset(&g.B.stats, 0);
    g.B.stats[stat_bounds_min_x] = 0xFFFF_FFFF;
    g.B.stats[stat_bounds_min_y] = 0xFFFF_FFFF;
    g.B.stats[stat_bounds_min_z] = 0xFFFF_FFFF;
    g.B.stats[stat_bounds_max_x] = 0;
    g.B.stats[stat_bounds_max_y] = 0;
    g.B.stats[stat_bounds_max_z] = 0;

    g.P = .{ .prim_count = _u32(tree.prims.len) };
    var idx: u32 = 0;
    while (idx < tree.prims.len) : (idx += 1) {
        computeBoundsAtomic(idx);
    }

    const gpu_min_x: f32 = orderedU32ToFloat(g.B.stats[stat_bounds_min_x]);
    const gpu_min_y: f32 = orderedU32ToFloat(g.B.stats[stat_bounds_min_y]);
    const gpu_min_z: f32 = orderedU32ToFloat(g.B.stats[stat_bounds_min_z]);
    const gpu_max_x: f32 = orderedU32ToFloat(g.B.stats[stat_bounds_max_x]);
    const gpu_max_y: f32 = orderedU32ToFloat(g.B.stats[stat_bounds_max_y]);
    const gpu_max_z: f32 = orderedU32ToFloat(g.B.stats[stat_bounds_max_z]);

    try expectEqual(tree.root_bounds.lower[0], gpu_min_x);
    try expectEqual(tree.root_bounds.lower[1], gpu_min_y);
    try expectEqual(tree.root_bounds.lower[2], gpu_min_z);
    try expectEqual(tree.root_bounds.upper[0], gpu_max_x);
    try expectEqual(tree.root_bounds.upper[1], gpu_max_y);
    try expectEqual(tree.root_bounds.upper[2], gpu_max_z);
}

test "rt_kernels: refitBvh2Level (mesh) and refitBvh2LevelPushed (146-instance TLAS) match CPU refit" {
    const gpa: Allocator = testing_allocator;

    // 1. Single-level deformed mesh refit via portable `refitBvh2Level`.
    const tris: []bvh.Triangle = try bvh.buildCornellBoxMesh(gpa);
    defer gpa.free(tris);
    var mesh_tree: bvh.Bvh2 = try bvh.buildBvh2(gpa, tris, .{});
    defer mesh_tree.deinit(gpa);
    var mesh_sched: bvh.RefitSchedule = try bvh.buildRefitSchedule(gpa, mesh_tree.nodes);
    defer mesh_sched.deinit(gpa);

    mesh_tree.packGpuBuffers(&g.B.nodes, &g.B.prims, &g.B.prim_meta);
    const mesh_table_off: u32 = _u32(mesh_tree.nodes.len) * bvh.bvh2_node_words;
    @memcpy(g.B.nodes[mesh_table_off .. mesh_table_off + mesh_sched.order.len], mesh_sched.order);

    const deformed: []bvh.Triangle = try gpa.dupe(bvh.Triangle, tris);
    defer gpa.free(deformed);
    for (deformed) |*tri| {
        tri.v0 = tri.v0 * splat(1.25) + vec(-0.3, 0.2, 0.15);
        tri.v1 = tri.v1 * splat(1.25) + vec(-0.3, 0.2, 0.15);
        tri.v2 = tri.v2 * splat(1.25) + vec(-0.3, 0.2, 0.15);
    }
    // Upload updated vertices into `g.B.prims` (preserving leaf prim ordering), leaving `g.B.nodes` stale!
    for (mesh_tree.prims, 0..) |tri, ti| {
        const src: bvh.Triangle = deformed[tri.prim_id];
        const base: usize = ti * bvh.tri_vertex_words;
        g.B.prims[base + 0] = @bitCast(src.v0[0]);
        g.B.prims[base + 1] = @bitCast(src.v0[1]);
        g.B.prims[base + 2] = @bitCast(src.v0[2]);
        g.B.prims[base + 3] = @bitCast(src.v1[0]);
        g.B.prims[base + 4] = @bitCast(src.v1[1]);
        g.B.prims[base + 5] = @bitCast(src.v1[2]);
        g.B.prims[base + 6] = @bitCast(src.v2[0]);
        g.B.prims[base + 7] = @bitCast(src.v2[1]);
        g.B.prims[base + 8] = @bitCast(src.v2[2]);
    }

    @memset(&g.B.stats, 0);
    var lvl: u32 = 0;
    while (lvl < mesh_sched.level_count) : (lvl += 1) {
        const count: u32 = mesh_sched.level_counts[lvl];
        g.P = .{
            .tlas_enabled = 0,
            .refit_table_offset = mesh_table_off,
            .refit_level_start = mesh_sched.level_starts[lvl],
            .refit_level_count = count,
        };
        var tid: u32 = 0;
        while (tid < count) : (tid += 1) {
            refitBvh2Level(tid);
        }
    }
    try expectEqual(_u32(mesh_tree.nodes.len), g.B.stats[stat_refit_nodes]);

    bvh.refitBvh2(&mesh_tree, deformed);
    for (mesh_tree.nodes, 0..) |ref_node, ni| {
        const gpu_node: bvh.Bvh2Node = loadBvh2Node(_u32(ni));
        try expectEqual(ref_node.lower_x, gpu_node.lower_x);
        try expectEqual(ref_node.lower_y, gpu_node.lower_y);
        try expectEqual(ref_node.lower_z, gpu_node.lower_z);
        try expectEqual(ref_node.upper_x, gpu_node.upper_x);
        try expectEqual(ref_node.upper_y, gpu_node.upper_y);
        try expectEqual(ref_node.upper_z, gpu_node.upper_z);
    }

    // 2. Two-level 146-instance animated garden TLAS refit via native `refitBvh2LevelPushed`.
    const plinth: []bvh.Triangle = try bvh.buildGroundPlatformMesh(gpa, 14.0, 0);
    defer gpa.free(plinth);
    const torus: []bvh.Triangle = try bvh.buildTorusMesh(gpa, 0.72, 0.24, 16, 10, 1);
    defer gpa.free(torus);
    const crystal: []bvh.Triangle = try bvh.buildCrystalSpireMesh(gpa, 2);
    defer gpa.free(crystal);

    var blases: [3]bvh.Bvh2 = .{
        try bvh.buildBvh2(gpa, plinth, .{}),
        try bvh.buildBvh2(gpa, torus, .{}),
        try bvh.buildBvh2(gpa, crystal, .{}),
    };
    defer for (&blases) |*bl| bl.deinit(gpa);

    const instances: []bvh.Instance = try bvh.buildInstancedGardenInstances(gpa, 0.0);
    defer gpa.free(instances);
    var tlas: bvh.TlasBvh2 = try bvh.buildTlasBvh2(gpa, &blases, instances, .{});
    defer tlas.deinit(gpa);
    var tlas_sched: bvh.RefitSchedule = try bvh.buildRefitSchedule(gpa, tlas.nodes);
    defer tlas_sched.deinit(gpa);

    var blas_roots: [3]u32 = undefined;
    bvh.packTwoLevelBvh2Gpu(
        &tlas,
        &blases,
        &g.B.nodes,
        &g.B.prims,
        &g.B.prim_meta,
        &g.B.instances,
        &blas_roots,
    );
    const layout: bvh.TwoLevelGpuLayout = bvh.measureTwoLevelBvh2Layout(&tlas, &blases);
    const tlas_table_off: u32 = _u32(layout.total_nodes) * bvh.bvh2_node_words;
    @memcpy(g.B.nodes[tlas_table_off .. tlas_table_off + tlas_sched.order.len], tlas_sched.order);

    // Advance animation phase -> upload ONLY updated `GpuInstance` transforms, leaving TLAS nodes stale!
    bvh.updateInstancedGardenTransforms(instances, 0.85);
    for (tlas.ordered_instances, 0..) |_, k_idx| {
        const updated: bvh.Instance = instances[tlas.src_indices[k_idx]];
        const gpu_inst: bvh.GpuInstance = .{
            .world_to_obj = updated.world_to_obj,
            .blas_root_node = blas_roots[updated.blas_index],
            .material_override = updated.material_override,
            .instance_id = updated.instance_id,
            .mask = updated.mask,
            .det_sign = updated.det_sign,
        };
        const packed_inst: [bvh.instance_vec4s]Vec = gpu_inst.pack();
        const dst: usize = k_idx * bvh.instance_vec4s;
        @memcpy(g.B.instances[dst .. dst + bvh.instance_vec4s], &packed_inst);
    }

    @memset(&g.B.stats, 0);
    lvl = 0;
    while (lvl < tlas_sched.level_count) : (lvl += 1) {
        const count: u32 = tlas_sched.level_counts[lvl];
        g.pushed_values = .{
            .refit_table_offset = tlas_table_off,
            .refit_level_start = tlas_sched.level_starts[lvl],
            .refit_level_count = count,
            .tlas_enabled = 1,
        };
        var tid: u32 = 0;
        while (tid < count) : (tid += 1) {
            refitBvh2LevelPushed(tid);
        }
    }
    try expectEqual(_u32(tlas.nodes.len), g.B.stats[stat_refit_nodes]);

    // Compare against CPU `refitTlasBvh2`: every TLAS node AABB matches tightly (within float-inverse eps).
    bvh.refitTlasBvh2(&tlas, &blases, instances);
    for (tlas.nodes, 0..) |ref_node, ni| {
        const gpu_node: bvh.Bvh2Node = loadBvh2Node(_u32(ni));
        try expectApproxEqAbs(ref_node.lower_x, gpu_node.lower_x, 1.0e-4);
        try expectApproxEqAbs(ref_node.lower_y, gpu_node.lower_y, 1.0e-4);
        try expectApproxEqAbs(ref_node.lower_z, gpu_node.lower_z, 1.0e-4);
        try expectApproxEqAbs(ref_node.upper_x, gpu_node.upper_x, 1.0e-4);
        try expectApproxEqAbs(ref_node.upper_y, gpu_node.upper_y, 1.0e-4);
        try expectApproxEqAbs(ref_node.upper_z, gpu_node.upper_z, 1.0e-4);
    }
}

test "rt_kernels: refitQbvh8Level (deformed mesh) and refitQbvh8LevelPushed (146-instance TLAS) match oracle" {
    const gpa: Allocator = testing_allocator;

    // 1. Single-level deformed mesh GPU QBVH8 refit (`refitQbvh8Level`, zero node upload).
    const tris: []bvh.Triangle = try bvh.buildCornellBoxMesh(gpa);
    defer gpa.free(tris);
    var mesh_tree: bvh.Qbvh8 = try bvh.buildQbvh8(gpa, tris, .{});
    defer mesh_tree.deinit(gpa);
    var mesh_sched: bvh.RefitSchedule = try bvh.buildQbvh8RefitSchedule(gpa, mesh_tree.nodes);
    defer mesh_sched.deinit(gpa);

    mesh_tree.packGpuBuffers(&g.B.nodes, &g.B.prims, &g.B.prim_meta);
    const mesh_table_off: u32 = _u32(mesh_tree.nodes.len) * bvh.qbvh8_node_words;
    @memcpy(g.B.nodes[mesh_table_off .. mesh_table_off + mesh_sched.order.len], mesh_sched.order);

    const deformed: []bvh.Triangle = try gpa.dupe(bvh.Triangle, tris);
    defer gpa.free(deformed);
    for (deformed) |*tri| {
        tri.v0 = tri.v0 * splat(1.22) + vec(-0.28, 0.18, 0.14);
        tri.v1 = tri.v1 * splat(1.22) + vec(-0.28, 0.18, 0.14);
        tri.v2 = tri.v2 * splat(1.22) + vec(-0.28, 0.18, 0.14);
    }
    mesh_tree.packUpdatedPrimVerts(deformed, &g.B.prims);

    @memset(&g.B.stats, 0);
    var lvl: u32 = 0;
    while (lvl < mesh_sched.level_count) : (lvl += 1) {
        const count: u32 = mesh_sched.level_counts[lvl];
        g.P = .{
            .tlas_enabled = 0,
            .refit_table_offset = mesh_table_off,
            .refit_level_start = mesh_sched.level_starts[lvl],
            .refit_level_count = count,
        };
        var tid: u32 = 0;
        while (tid < count) : (tid += 1) {
            refitQbvh8Level(tid);
        }
    }
    try expectEqual(_u32(mesh_tree.nodes.len), g.B.stats[stat_refit_nodes]);

    // Verify strict containment on root and brute-force ray oracle match across a 12x12 camera grid.
    const root_box: bvh.Bounds3 = qbvh8NodeWorldBounds(loadQbvh8Node(0));
    for (deformed) |tri| {
        for ([_]Vec{ tri.v0, tri.v1, tri.v2 }) |v| {
            try expect(root_box.lower[0] <= v[0] + 1.0e-5 and root_box.upper[0] >= v[0] - 1.0e-5);
            try expect(root_box.lower[1] <= v[1] + 1.0e-5 and root_box.upper[1] >= v[1] - 1.0e-5);
            try expect(root_box.lower[2] <= v[2] + 1.0e-5 and root_box.upper[2] >= v[2] - 1.0e-5);
        }
    }

    const cam3d: Camera3D = .{
        .position = vec(0.0, 1.1, 4.0),
        .target = vec(-0.2, 1.1, 0.0),
        .fovy_deg = 45.0,
    };
    const w: u32 = 12;
    const h: u32 = 12;
    const ray_cam: RayCamera = cam3d.rayBasis(_f32(w), _f32(h));
    const top_left: Vec = ray_cam.px00 + ray_cam.pdv * splat(_f32(h - 1));
    const step_down: Vec = -ray_cam.pdv;
    const cam_params: Params = .{
        .cam_origin_x = ray_cam.origin[0],
        .cam_origin_y = ray_cam.origin[1],
        .cam_origin_z = ray_cam.origin[2],
        .viewport_top_left_x = top_left[0],
        .viewport_top_left_y = top_left[1],
        .viewport_top_left_z = top_left[2],
        .pixel_step_right_x = ray_cam.pdu[0],
        .pixel_step_right_y = ray_cam.pdu[1],
        .pixel_step_right_z = ray_cam.pdu[2],
        .pixel_step_down_x = step_down[0],
        .pixel_step_down_y = step_down[1],
        .pixel_step_down_z = step_down[2],
        .width = w,
        .height = h,
    };
    var py: u32 = 0;
    while (py < h) : (py += 1) {
        var px: u32 = 0;
        while (px < w) : (px += 1) {
            const ray: bvh.TraceRay = .{
                .origin = ray_cam.origin,
                .dir = pixelRayDirection(cam_params, px, py),
                .t_near = 1.0e-4,
                .t_far = 1.0e5,
            };
            const hit8: GpuHit = traceQbvh8Gpu(
                .closest,
                .robust_pluecker,
                .none,
                0,
                _u32(mesh_tree.nodes.len),
                false,
                0xFF,
                ray,
            );
            const ref_hit: ?bvh.Hit = bvh.traceBruteForce(.closest, .robust_pluecker, .none, deformed, ray);
            try expectEqual(ref_hit != null, hit8.hit);
            if (ref_hit) |ref| {
                try expectApproxEqAbs(ref.t, hit8.t, 1.0e-4);
            }
        }
    }

    // 2. Two-level 146-instance Garden TLAS GPU QBVH8 refit via native `refitQbvh8LevelPushed`.
    const plinth: []bvh.Triangle = try bvh.buildGroundPlatformMesh(gpa, 14.0, 0);
    defer gpa.free(plinth);
    const torus: []bvh.Triangle = try bvh.buildTorusMesh(gpa, 0.72, 0.24, 16, 10, 1);
    defer gpa.free(torus);
    const crystal: []bvh.Triangle = try bvh.buildCrystalSpireMesh(gpa, 2);
    defer gpa.free(crystal);
    const meshes = [_][]const bvh.Triangle{ plinth, torus, crystal };

    var blases: [3]bvh.Qbvh8 = .{
        try bvh.buildQbvh8(gpa, plinth, .{}),
        try bvh.buildQbvh8(gpa, torus, .{}),
        try bvh.buildQbvh8(gpa, crystal, .{}),
    };
    defer for (&blases) |*bl| bl.deinit(gpa);

    const instances: []bvh.Instance = try bvh.buildInstancedGardenInstances(gpa, 0.0);
    defer gpa.free(instances);
    var tlas: bvh.TlasQbvh8 = try bvh.buildTlasQbvh8(gpa, &blases, instances, .{});
    defer tlas.deinit(gpa);
    var tlas_sched: bvh.RefitSchedule = try bvh.buildQbvh8RefitSchedule(gpa, tlas.nodes);
    defer tlas_sched.deinit(gpa);
    try expect(tlas_sched.level_count <= 4);

    var blas_roots: [3]u32 = undefined;
    bvh.packTwoLevelQbvh8Gpu(
        &tlas,
        &blases,
        &g.B.nodes,
        &g.B.prims,
        &g.B.prim_meta,
        &g.B.instances,
        &blas_roots,
    );
    const layout: bvh.TwoLevelGpuLayout = bvh.measureTwoLevelQbvh8Layout(&tlas, &blases);
    const tlas_table_off: u32 = _u32(layout.total_nodes) * bvh.qbvh8_node_words;
    @memcpy(g.B.nodes[tlas_table_off .. tlas_table_off + tlas_sched.order.len], tlas_sched.order);

    // Advance animation phase -> upload ONLY updated `GpuInstance` transforms (0 B TLAS nodes!).
    bvh.updateInstancedGardenTransforms(instances, 0.92);
    bvh.packTlasInstancesUpdateQbvh8Gpu(&tlas, instances, &blas_roots, &g.B.instances);

    @memset(&g.B.stats, 0);
    lvl = 0;
    while (lvl < tlas_sched.level_count) : (lvl += 1) {
        const count: u32 = tlas_sched.level_counts[lvl];
        g.pushed_values = .{
            .refit_table_offset = tlas_table_off,
            .refit_level_start = tlas_sched.level_starts[lvl],
            .refit_level_count = count,
            .tlas_enabled = 1,
        };
        var tid: u32 = 0;
        while (tid < count) : (tid += 1) {
            refitQbvh8LevelPushed(tid);
        }
    }
    try expectEqual(_u32(tlas.nodes.len), g.B.stats[stat_refit_nodes]);

    // Verify rays against GPU-refit QBVH8 TLAS match world-space brute-force oracle!
    const garden_cam: Camera3D = .{
        .position = vec(8.0, 5.2, 8.0),
        .target = vec(0.0, 1.1, 0.0),
        .fovy_deg = 45.0,
    };
    const gw: u32 = 14;
    const gh: u32 = 14;
    const gray_cam: RayCamera = garden_cam.rayBasis(_f32(gw), _f32(gh));
    const g_top_left: Vec = gray_cam.px00 + gray_cam.pdv * splat(_f32(gh - 1));
    const g_step_down: Vec = -gray_cam.pdv;
    const g_params: Params = .{
        .cam_origin_x = gray_cam.origin[0],
        .cam_origin_y = gray_cam.origin[1],
        .cam_origin_z = gray_cam.origin[2],
        .viewport_top_left_x = g_top_left[0],
        .viewport_top_left_y = g_top_left[1],
        .viewport_top_left_z = g_top_left[2],
        .pixel_step_right_x = gray_cam.pdu[0],
        .pixel_step_right_y = gray_cam.pdu[1],
        .pixel_step_right_z = gray_cam.pdu[2],
        .pixel_step_down_x = g_step_down[0],
        .pixel_step_down_y = g_step_down[1],
        .pixel_step_down_z = g_step_down[2],
        .width = gw,
        .height = gh,
    };
    var garden_hits: u32 = 0;
    py = 0;
    while (py < gh) : (py += 1) {
        var px: u32 = 0;
        while (px < gw) : (px += 1) {
            const ray: bvh.TraceRay = .{
                .origin = gray_cam.origin,
                .dir = pixelRayDirection(g_params, px, py),
                .t_near = 1.0e-4,
                .t_far = 1.0e5,
            };
            const hit8: GpuHit = traceQbvh8Gpu(
                .closest,
                .robust_pluecker,
                .none,
                0,
                _u32(layout.total_nodes),
                true,
                0xFF,
                ray,
            );
            const ref_hit: ?bvh.Hit = bvh.traceInstancedBruteForce(
                .closest,
                .robust_pluecker,
                .none,
                &meshes,
                instances,
                ray,
                0xFF,
            );
            try expectEqual(ref_hit != null, hit8.hit);
            if (ref_hit) |ref| {
                garden_hits += 1;
                try expectApproxEqAbs(ref.t, hit8.t, 1.0e-3);
            }
        }
    }
    try expect(garden_hits > 60);
}

test "rt_kernels: smooth octahedral vertex normals vary continuously across UV sphere" {
    const gpa: Allocator = testing_allocator;
    var sphere_tris: ArrayList(bvh.Triangle) = .empty;
    defer sphere_tris.deinit(gpa);
    const center: Vec = vec(0.0, 0.0, 0.0);
    // Coarse 12x8 sphere makes flat vs smooth normal differences large and unmistakable.
    try bvh.appendUvSphere(gpa, &sphere_tris, center, 1.0, 12, 8, 0);

    var qbvh: bvh.Qbvh8 = try bvh.buildQbvh8(gpa, sphere_tris.items, .{});
    defer qbvh.deinit(gpa);
    qbvh.packGpuBuffers(&g.B.nodes, &g.B.prims, &g.B.prim_meta);

    // Shoot two closely spaced rays hitting two distinct points on the front face of the sphere.
    const ray_a: bvh.TraceRay = .{
        .origin = vec(-0.08, 0.06, 3.0),
        .dir = vec(0.0, 0.0, -1.0),
        .t_near = 1.0e-4,
        .t_far = 10.0,
    };
    const ray_b: bvh.TraceRay = .{
        .origin = vec(0.08, 0.06, 3.0),
        .dir = vec(0.0, 0.0, -1.0),
        .t_near = 1.0e-4,
        .t_far = 10.0,
    };
    const hit_a: GpuHit = traceQbvh8Gpu(.closest, .robust_pluecker, .none, 0, _u32(qbvh.nodes.len), false, 0xFF, ray_a);
    const hit_b: GpuHit = traceQbvh8Gpu(.closest, .robust_pluecker, .none, 0, _u32(qbvh.nodes.len), false, 0xFF, ray_b);
    try expect(hit_a.hit and hit_b.hit);

    g.P = .{ .use_smooth_normals = 1 };
    const smooth_a: HitNormals = resolveHitNormals(hit_a, ray_a.dir);
    const smooth_b: HitNormals = resolveHitNormals(hit_b, ray_b.dir);
    const pos_a: Vec = ray_a.origin + ray_a.dir * splat(hit_a.t);
    const pos_b: Vec = ray_b.origin + ray_b.dir * splat(hit_b.t);
    const exact_a: Vec = normalize3(pos_a - center);
    const exact_b: Vec = normalize3(pos_b - center);
    try expect(dot3(smooth_a.shade_n, exact_a) > 0.995);
    try expect(dot3(smooth_b.shade_n, exact_b) > 0.995);
    try expect(smooth_a.shade_n[0] < -0.05 and smooth_b.shade_n[0] > 0.05);

    // With smooth normals disabled, shading normal falls back to flat geometric normal.
    g.P = .{ .use_smooth_normals = 0 };
    const flat_a: HitNormals = resolveHitNormals(hit_a, ray_a.dir);
    try expect(dot3(flat_a.shade_n, flat_a.geom_ff) > 0.99999);
}

test "rt_kernels: SVGF A-Trous denoiser reduces noise while preserving sharp shadow and albedo edges" {
    const w: u32 = 16;
    const h: u32 = 16;
    const total: u32 = w * h;

    // Synthesize a sharp vertical lighting step at x = 8 with checkerboard +/- 0.09 noise on a diffuse plane.
    g.P = .{
        .width = w,
        .height = h,
        .tile_width = w,
        .tile_height = h,
        .exposure = 1.0,
        .debug_view = debug_shaded,
        .enable_denoise = 0,
        .wf_vec_base = max_pixels,
        .wf_u32_base = max_pixels,
        .gbuf_base = default_gbuf_base,
        .denoise_pong_base = default_denoise_pong_base,
    };
    var y: u32 = 0;
    while (y < h) : (y += 1) {
        var x: u32 = 0;
        while (x < w) : (x += 1) {
            const base: f32 = if (x < 8) 0.25 else 0.95;
            const noise: f32 = if (((x + y) & 1) == 0) 0.09 else -0.09;
            const val: f32 = base + noise;
            const px_idx: u32 = y * w + x;
            g.B.accum[px_idx] = vec4(val, val, val, 1.0);
            writePrimaryGbuffer(px_idx, 1, vec(0.0, 0.0, 1.0), 3.0, vec(0.8, 0.8, 0.8), material_diffuse);
        }
    }

    var raw_pixels: [total]u32 = undefined;
    runDenoiseAndTonemapCpu(g.P);
    @memcpy(&raw_pixels, g.B.display[0..total]);

    var den_params: Params = g.P;
    den_params.enable_denoise = 1;
    runDenoiseAndTonemapCpu(den_params);

    // Interior left-half ripple (x in 2..6, y in 2..14): SVGF denoised ripple must drop >4x.
    var raw_diff_sum: f32 = 0.0;
    var den_diff_sum: f32 = 0.0;
    var iy: u32 = 2;
    while (iy < 14) : (iy += 1) {
        var ix: u32 = 2;
        while (ix < 5) : (ix += 1) {
            const r0: f32 = _f32(raw_pixels[iy * w + ix] & 0xFF);
            const r1: f32 = _f32(raw_pixels[iy * w + ix + 1] & 0xFF);
            raw_diff_sum += @abs(r1 - r0);
            const d0: f32 = _f32(g.B.display[iy * w + ix] & 0xFF);
            const d1: f32 = _f32(g.B.display[iy * w + ix + 1] & 0xFF);
            den_diff_sum += @abs(d1 - d0);
        }
    }
    try expect(raw_diff_sum > 100.0);
    try expect(den_diff_sum < raw_diff_sum * 0.25);

    // Contrast right across x = 7 vs x = 8 at y = 8 (noiseless ACES+sRGB step is 81/255):
    // must retain >80% contrast (> 65/255) while slashing flat-region noise >4x.
    const left_edge_r: f32 = _f32(g.B.display[8 * w + 7] & 0xFF);
    const right_edge_r: f32 = _f32(g.B.display[8 * w + 8] & 0xFF);
    try expect((right_edge_r - left_edge_r) > 65.0);
}

test "rt_kernels: SVGF prefilter rejects isolated and paired fireflies while preserving emitter and mirror" {
    const w: u32 = 16;
    const h: u32 = 16;
    g.P = .{
        .width = w,
        .height = h,
        .tile_width = w,
        .tile_height = h,
        .exposure = 1.0,
        .debug_view = debug_shaded,
        .enable_denoise = 1,
        .wf_vec_base = max_pixels,
        .wf_u32_base = max_pixels,
        .gbuf_base = default_gbuf_base,
        .denoise_pong_base = default_denoise_pong_base,
    };

    // Uniform 0.35 avg HDR diffuse wall across the frame (sum = 5.6 over 16 spp).
    var y: u32 = 0;
    while (y < h) : (y += 1) {
        var x: u32 = 0;
        while (x < w) : (x += 1) {
            const idx: u32 = y * w + x;
            g.B.accum[idx] = vec4(5.6, 5.6, 5.6, 16.0);
            writePrimaryGbuffer(idx, 1, vec(0.0, 0.0, 1.0), 3.0, vec(0.78, 0.77, 0.74), material_diffuse);
        }
    }

    // 1. Inject an isolated white firefly at (4, 4) (16x brighter than surrounding diffuse wall).
    g.B.accum[4 * w + 4] = vec4(120.0, 120.0, 120.0, 16.0);
    // 2. Inject an adjacent 2-pixel firefly pair at (10, 4) and (11, 4).
    g.B.accum[4 * w + 10] = vec4(120.0, 120.0, 120.0, 16.0);
    g.B.accum[4 * w + 11] = vec4(120.0, 120.0, 120.0, 16.0);
    // 3. Place an actual emissive lamp patch at (4..6, 11..13): must NOT be clamped!
    var ly: u32 = 11;
    while (ly < 13) : (ly += 1) {
        var lx: u32 = 4;
        while (lx < 6) : (lx += 1) {
            const idx: u32 = ly * w + lx;
            g.B.accum[idx] = vec4(224.0, 200.0, 166.0, 16.0);
            writePrimaryGbuffer(idx, 1, vec(0.0, -1.0, 0.0), 2.5, vec(1.0, 1.0, 1.0), material_emissive);
        }
    }
    // 4. Place a 3x3 metallic patch at (10..13, 10..13) with a 2x2 specular reflection highlight.
    var my: u32 = 10;
    while (my < 13) : (my += 1) {
        var mx: u32 = 10;
        while (mx < 13) : (mx += 1) {
            const idx: u32 = my * w + mx;
            const is_hi: bool = mx >= 11 and my >= 11;
            const v: f32 = if (is_hi) 32.0 else 4.0;
            g.B.accum[idx] = vec4(v, v, v, 16.0);
            writePrimaryGbuffer(idx, 1, vec(0.0, 0.0, 1.0), 2.0, vec(0.92, 0.94, 0.96), material_metal);
        }
    }

    runDenoiseAndTonemapCpu(g.P);

    const clean_r: i32 = @intCast(g.B.display[4 * w + 2] & 0xFF);
    const iso_r: i32 = @intCast(g.B.display[4 * w + 4] & 0xFF);
    const pair_a_r: i32 = @intCast(g.B.display[4 * w + 10] & 0xFF);
    const pair_b_r: i32 = @intCast(g.B.display[4 * w + 11] & 0xFF);
    const lamp_r: u32 = g.B.display[11 * w + 4] & 0xFF;
    const metal_hi_r: u32 = g.B.display[11 * w + 11] & 0xFF;
    const metal_lo_r: u32 = g.B.display[10 * w + 10] & 0xFF;

    // Both the isolated firefly and the adjacent pair must vanish into the diffuse wall (< 18/255 diff).
    try expect(@abs(iso_r - clean_r) < 18);
    try expect(@abs(pair_a_r - clean_r) < 18);
    try expect(@abs(pair_b_r - clean_r) < 18);
    // Emissive lamp stays bright (>= 250/255) and metal highlight retains crisp contrast over its base.
    try expect(lamp_r >= 250);
    try expect(metal_hi_r > metal_lo_r + 60);
}

test "rt_kernels: Veach MIS, R2 QMC, and Heitz GGX VNDF rough metal conserve energy" {
    // 1. Veach power-heuristic partition of unity: w(a, b) + w(b, a) == 1.0 across PDF ratios.
    const pdf_pairs = [_][2]f32{
        .{ 0.1, 0.9 },
        .{ 1.0, 1.0 },
        .{ 0.02, 5.4 },
        .{ 12.0, 0.3 },
    };
    for (pdf_pairs) |pair| {
        const sum_w: f32 = misPowerWeight(pair[0], pair[1]) + misPowerWeight(pair[1], pair[0]);
        try expectApproxEqAbs(@as(f32, 1.0), sum_w, 1.0e-6);
    }

    // 2. Cranley-Patterson R2 QMC samples stay strictly in [0, 1)^2 with good 2D spread.
    var sum_u: f32 = 0.0;
    var sum_v: f32 = 0.0;
    var si: u32 = 1;
    while (si <= 64) : (si += 1) {
        const uv: Vec = r2Sample(13, 29, si, 0x243F_6A88);
        try expect(uv[0] >= 0.0 and uv[0] < 1.0);
        try expect(uv[1] >= 0.0 and uv[1] < 1.0);
        sum_u += uv[0];
        sum_v += uv[1];
    }
    try expectApproxEqAbs(@as(f32, 0.5), sum_u / 64.0, 0.08);
    try expectApproxEqAbs(@as(f32, 0.5), sum_v / 64.0, 0.08);

    // 3. Heitz GGX VNDF rough metal inside a unit white furnace never creates energy (<= 1.02)
    //    and stays physically bright (>= 0.72) with zero NaN guards across roughness 0.15 and 0.45.
    const gpa: Allocator = testing_allocator;
    var sphere_tris: ArrayList(bvh.Triangle) = .empty;
    defer sphere_tris.deinit(gpa);
    try bvh.appendUvSphere(gpa, &sphere_tris, vec(0.0, 0.0, 0.0), 0.75, 24, 14, 0);

    var qbvh: bvh.Qbvh8 = try bvh.buildQbvh8(gpa, sphere_tris.items, .{});
    defer qbvh.deinit(gpa);
    qbvh.packGpuBuffers(&g.B.nodes, &g.B.prims, &g.B.prim_meta);

    const w: u32 = 8;
    const h: u32 = 8;
    const cam3d: Camera3D = .{
        .position = vec(0.0, 0.0, 2.2),
        .target = vec(0.0, 0.0, 0.0),
        .fovy_deg = 45.0,
    };
    const ray_cam: RayCamera = cam3d.rayBasis(_f32(w), _f32(h));
    const viewport_top_left: Vec = ray_cam.px00 + ray_cam.pdv * splat(_f32(h - 1));
    const step_down: Vec = -ray_cam.pdv;

    const rough_levels = [_]f32{ 0.15, 0.45 };
    for (rough_levels) |r_val| {
        const mat: Material = .{
            .albedo = vec(1.0, 1.0, 1.0),
            .kind = material_metal,
            .roughness = r_val,
        };
        const packed_mat: [material_vec4s]Vec = mat.pack();
        @memcpy(g.B.materials[0..material_vec4s], &packed_mat);
        @memset(&g.B.stats, 0);

        const params: Params = .{
            .cam_origin_x = ray_cam.origin[0],
            .cam_origin_y = ray_cam.origin[1],
            .cam_origin_z = ray_cam.origin[2],
            .viewport_top_left_x = viewport_top_left[0],
            .viewport_top_left_y = viewport_top_left[1],
            .viewport_top_left_z = viewport_top_left[2],
            .pixel_step_right_x = ray_cam.pdu[0],
            .pixel_step_right_y = ray_cam.pdu[1],
            .pixel_step_right_z = ray_cam.pdu[2],
            .pixel_step_down_x = step_down[0],
            .pixel_step_down_y = step_down[1],
            .pixel_step_down_z = step_down[2],
            .width = w,
            .height = h,
            .tile_width = w,
            .tile_height = h,
            .sample_count = 1,
            .samples_per_frame = 16,
            .max_bounces = 8,
            .node_count = _u32(qbvh.nodes.len),
            .light_kind = light_furnace,
            .enable_shadows = 0,
            .integrator_mode = integrator_path_trace,
            .firefly_clamp = 0.0,
            .clear_accum = 1,
        };
        runWavefrontTileCpu(.qbvh8, params, false);

        const center: Vec = g.B.accum[(h / 2) * w + (w / 2)];
        const avg_r: f32 = center[0] / center[3];
        try expect(avg_r >= 0.72 and avg_r <= 1.02);
        try expectEqual(@as(u32, 0), g.B.stats[stat_nan_guards]);
        try expectEqual(@as(u32, 0), g.B.stats[stat_stack_overflows]);
    }
}

test "rt_kernels: bilinear 2D texture atlas, Principled PBR white-furnace, and Beer-Lambert glass" {
    const gpa: Allocator = testing_allocator;

    // 1. Write a 2x2 red/green/blue/white tile at (10, 12) surrounded by sentinel cyan (zero bleed check).
    g.P = .{
        .tex_atlas_base = tex_atlas_base,
        .tex_atlas_width = tex_atlas_width,
    };
    const x0: u32 = 10;
    const y0: u32 = 12;
    const rect: Vec = vec4(_f32(x0), _f32(y0), 2.0, 2.0);
    g.B.prim_meta[tex_atlas_base + (y0 + 0) * tex_atlas_width + (x0 + 0)] = 0xFF00_00FF; // red
    g.B.prim_meta[tex_atlas_base + (y0 + 0) * tex_atlas_width + (x0 + 1)] = 0xFF00_FF00; // green
    g.B.prim_meta[tex_atlas_base + (y0 + 1) * tex_atlas_width + (x0 + 0)] = 0xFFFF_0000; // blue
    g.B.prim_meta[tex_atlas_base + (y0 + 1) * tex_atlas_width + (x0 + 1)] = 0xFFFF_FFFF; // white
    g.B.prim_meta[tex_atlas_base + (y0 + 0) * tex_atlas_width + (x0 + 2)] = 0xFFFF_FF00; // neighbor guard

    const mid: Vec = sampleAtlasBilinear(rect, vec(0.5, 0.5, 0.0), false);
    try expectApproxEqAbs(@as(f32, 0.5), mid[0], 1.0e-2);
    try expectApproxEqAbs(@as(f32, 0.5), mid[1], 1.0e-2);
    try expectApproxEqAbs(@as(f32, 0.5), mid[2], 1.0e-2);
    // Corner at u = 0.01 clamps strictly inside pixel (0, 0) = pure red (zero neighbor bleed).
    const corner: Vec = sampleAtlasBilinear(rect, vec(0.01, 0.01, 0.0), false);
    try expectApproxEqAbs(@as(f32, 1.0), corner[0], 1.0e-2);
    try expectApproxEqAbs(@as(f32, 0.0), corner[1], 1.0e-2);
    try expectApproxEqAbs(@as(f32, 0.0), corner[2], 1.0e-2);

    // 2. Material.volumetricGlass Beer-Lambert absorption: thicker optical path absorbs more blue/green.
    var sphere_tris: ArrayList(bvh.Triangle) = .empty;
    defer sphere_tris.deinit(gpa);
    try bvh.appendUvSphere(gpa, &sphere_tris, vec(0.0, 0.0, 0.0), 0.75, 16, 12, 0);
    var qbvh: bvh.Qbvh8 = try bvh.buildQbvh8(gpa, sphere_tris.items, .{ .quality = .medium });
    defer qbvh.deinit(gpa);
    qbvh.packGpuBuffers(&g.B.nodes, &g.B.prims, &g.B.prim_meta);

    const w: u32 = 8;
    const h: u32 = 8;
    const cam3d: Camera3D = .{
        .position = vec(0.0, 0.0, 2.2),
        .target = vec(0.0, 0.0, 0.0),
        .fovy_deg = 45.0,
    };
    const ray_cam: RayCamera = cam3d.rayBasis(_f32(w), _f32(h));
    const viewport_top_left: Vec = ray_cam.px00 + ray_cam.pdv * splat(_f32(h - 1));
    const step_down: Vec = -ray_cam.pdv;

    // 2a. Principled coated dielectric white-furnace conservation (`albedo = 1, metallic = 0.25, roughness = 0.35`).
    const principled_mat: Material = .{
        .albedo = vec(1.0, 1.0, 1.0),
        .kind = material_principled,
        .roughness = 0.35,
        .metallic = 0.25,
    };
    const packed_p: [material_vec4s]Vec = principled_mat.pack();
    @memcpy(g.B.materials[0..material_vec4s], &packed_p);
    @memset(&g.B.stats, 0);

    const params: Params = .{
        .cam_origin_x = ray_cam.origin[0],
        .cam_origin_y = ray_cam.origin[1],
        .cam_origin_z = ray_cam.origin[2],
        .viewport_top_left_x = viewport_top_left[0],
        .viewport_top_left_y = viewport_top_left[1],
        .viewport_top_left_z = viewport_top_left[2],
        .pixel_step_right_x = ray_cam.pdu[0],
        .pixel_step_right_y = ray_cam.pdu[1],
        .pixel_step_right_z = ray_cam.pdu[2],
        .pixel_step_down_x = step_down[0],
        .pixel_step_down_y = step_down[1],
        .pixel_step_down_z = step_down[2],
        .width = w,
        .height = h,
        .tile_width = w,
        .tile_height = h,
        .sample_count = 1,
        .samples_per_frame = 24,
        .max_bounces = 8,
        .node_count = _u32(qbvh.nodes.len),
        .light_kind = light_furnace,
        .enable_shadows = 0,
        .integrator_mode = integrator_path_trace,
        .firefly_clamp = 0.0,
        .clear_accum = 1,
    };
    runWavefrontTileCpu(.qbvh8, params, false);
    const p_center: Vec = g.B.accum[(h / 2) * w + (w / 2)];
    const p_avg: f32 = p_center[0] / p_center[3];
    try expect(p_avg >= 0.72 and p_avg <= 1.04);
    try expectEqual(@as(u32, 0), g.B.stats[stat_nan_guards]);

    // 2b. Amber Beer-Lambert glass sphere in unit furnace: red transmits far stronger than blue.
    const amber_glass: Material = .volumetricGlass(vec(0.92, 0.64, 0.06), 0.5, 1.5, 0.0);
    const packed_g: [material_vec4s]Vec = amber_glass.pack();
    @memcpy(g.B.materials[0..material_vec4s], &packed_g);
    @memset(&g.B.stats, 0);
    runWavefrontTileCpu(.qbvh8, params, false);
    const g_center: Vec = g.B.accum[(h / 2) * w + (w / 2)];
    const g_r: f32 = g_center[0] / g_center[3];
    const g_b: f32 = g_center[2] / g_center[3];
    try expect(g_r > 0.55);
    try expect(g_r > g_b * 3.0);
    try expectEqual(@as(u32, 0), g.B.stats[stat_nan_guards]);
}
