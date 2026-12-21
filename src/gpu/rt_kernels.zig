//! src/gpu/rt_kernels.zig - dual-target GPU compute ray-tracing & BVTree refit
//! kernels (WebGPU WGSL, native Vulkan SPIR-V, and CPU twin from ONE Zig source).
//! Traversal and intersection algorithms adapted from Intel Embree (Apache-2.0,
//! Copyright Intel Corporation); see `LICENSE` at the repository root for full attribution.
//!
//! Imports layout constants and pure-f32 intersection math directly from
//! `src/bvtree.zig` (`@import("bvtree")`) so CPU builders/picking/oracles and
//! GPU compute shaders share one single source of truth:
//!   - `bvtree.Bvh2Node`, `bvtree.Qbvh8Node`, `bvtree.TravRay`, `intersectSlab`, `intersectTriangle`
//!   - Comptime-specialized across `NodeFormat` (`.bvh2` vs `.qbvh8`), `QueryKind`
//!     (`.closest` vs `.occluded`), `RobustMode` (`.fast_moeller`, `.robust_pluecker`,
//!     `.robust_woop`), and `BackfaceCull` (`.none`, `.cull_back`) with zero inner-loop branches.
//!
//! Kernels exported (all using lean `installKernelLean` uniform access):
//!   - `renderTestPattern`: analytic sky + ground checkerboard diagnostic
//!   - `renderBvh2`: 32-byte binary `BVH2` path tracer + direct/diagnostic modes + `atomicMax` peak stats
//!   - `renderQbvh8`: 96-byte 8-wide quantized `QBVH8` path tracer + diagnostic modes + `atomicMax` peak stats
//!   - `tonemapDisplay`: per-pixel HDR average + exposure + ACES + IEC sRGB RGBA8
//!   - `computeBoundsAtomic`: race-free parallel scene AABB via `atomicMin`/`atomicMax` on sortable floats
//!   - `refitBvh2Level`: portable uniform-driven level-parallel GPU bottom-up `BVH2` refit (mesh & TLAS)
//!   - `refitBvh2LevelPushed` (native Vulkan only): single-batch push-constant (`Pipe.runPushed`) GPU refit

const builtin = @import("builtin");
const std = @import("std");
const k = @import("kompute");
const zm = @import("zm");
pub const bvtree = @import("bvtree");
pub const bvh = bvtree;

const Vec = zm.Vec;
const clamp = zm.clamp;
const clamp01 = zm.clamp01;
const dot3 = zm.dot3;
const floatToOrderedU32 = zm.floatToOrderedU32;
const hash32 = zm.hash32;
const inf = zm.inf;
const lerp = zm.lerp;
const max = zm.max;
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

/// Web builds (wasm32) use a lean GPU memory envelope (~18 MB) for fast
/// browser/phone startup; native desktop builds scale capacities up with the
/// same algorithms and visual quality.
// lint:off arch-check: shader-compiled compute module cannot import host.zig; wasm32 selects the lean WebGPU tier
pub const is_web_tier: bool = builtin.target.cpu.arch.isWasm();

pub const max_width: u32 = if (is_web_tier) 960 else 1280;
pub const max_height: u32 = if (is_web_tier) 540 else 720;
pub const max_pixels: u32 = max_width * max_height;

/// Primary geometry capacity per target tier (stays well under the 128 MB
/// WebGPU / lavapipe per-buffer ceiling). All word counts derive directly from
/// `src/bvtree.zig` stride constants so CPU packing and GPU loading cannot drift.
pub const max_tris: u32 = if (is_web_tier) 65_536 else 262_144;
/// Worst-case BVH2 holds `2 * max_tris` nodes (8 words/node); the same budget
/// holds `max_tris * 2 / 3` QBVH8 nodes (24 words/node) - generous for both.
pub const max_node_words: u32 = max_tris * 2 * bvh.bvh2_node_words;
pub const max_tri_words: u32 = max_tris * bvh.tri_vertex_words;
pub const max_meta_words: u32 = max_tris * bvh.tri_meta_words;
pub const max_instances: u32 = if (is_web_tier) 2048 else 8192;
pub const max_instance_vec4s: u32 = max_instances * bvh.instance_vec4s;
pub const max_materials: u32 = 256;
pub const material_vec4s: u32 = 4;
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
/// Worst-case node steps taken by any single pixel in the frame (`k.atomicMax`).
pub const stat_max_node_steps: u32 = 7;
/// Worst-case triangle tests taken by any single pixel in the frame (`k.atomicMax`).
pub const stat_max_tri_tests: u32 = 8;
/// Order-preserving sortable-float scene AABB written by `computeBoundsAtomic` (`k.atomicMin`/`Max`).
pub const stat_bounds_min_x: u32 = 9;
pub const stat_bounds_min_y: u32 = 10;
pub const stat_bounds_min_z: u32 = 11;
pub const stat_bounds_max_x: u32 = 12;
pub const stat_bounds_max_y: u32 = 13;
pub const stat_bounds_max_z: u32 = 14;
/// Total `BVH2` nodes updated by `refitBvh2Level` / `refitBvh2LevelPushed` (`k.atomicAdd`).
pub const stat_refit_nodes: u32 = 15;

/// Material type codes stored in `materials[id * 4 + 0].w`.
pub const material_diffuse: u32 = 0;
pub const material_metal: u32 = 1;
pub const material_dielectric: u32 = 2;
pub const material_emissive: u32 = 3;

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

/// Integrator modes selected by `Params.integrator_mode`.
pub const integrator_path_trace: u32 = 0;
pub const integrator_direct: u32 = 1;

/// Plain material description packed into 4 `Vec` slots in `Buffers.materials`.
pub const Material = struct {
    albedo: Vec = vec(0.75, 0.75, 0.75),
    emission: Vec = vec(0.0, 0.0, 0.0),
    kind: u32 = material_diffuse,
    roughness: f32 = 0.0,
    ior: f32 = 1.5,

    pub fn pack(self: Material) [material_vec4s]Vec {
        return .{
            vec4(self.albedo[0], self.albedo[1], self.albedo[2], _f32(self.kind)),
            vec4(self.emission[0], self.emission[1], self.emission[2], self.roughness),
            vec4(self.ior, 0.0, 0.0, 0.0),
            vec4(0.0, 0.0, 0.0, 0.0),
        };
    }
};

pub const config = k.Config{
    .max = max_pixels,
    .workgroup = 64,
    .large_dispatch = true,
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
    /// Per-triangle metadata (`word 0`: `prim_id`, `word 1`: `material_id | geom_id << 16`).
    prim_meta: [max_meta_words]u32,
    /// Two-level TLAS instance records (4 `Vec` = 64 bytes per instance).
    instances: [max_instance_vec4s]Vec,
    /// Material table (4 `Vec` per material: albedo/kind, emission/roughness, IOR, pad).
    materials: [max_material_vec4s]Vec,
    /// Linear HDR pixel accumulator (`rgb` radiance sum, `w` = per-pixel sample count).
    accum: [max_pixels]Vec,
    /// Tonemapped packed RGBA8 `u32` framebuffer read zero-copy by `DrawComputeImage`.
    display: [max_pixels]u32,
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
    /// Offset into `RefitSchedule.order` for the active bottom-up `BVH2` refit level.
    refit_level_start: u32 = 0,
    /// Number of nodes to refit in parallel in the active bottom-up `BVH2` level.
    refit_level_count: u32 = 0,
};

/// Native Vulkan per-dispatch push constants (`Pipe.runPushed`), used by
/// `refitBvh2LevelPushed` to stream all bottom-up tree levels inside a single
/// command batch with zero per-level uniform uploads. Never emitted into WebGPU WGSL.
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
inline fn loadGpuInstance(inst_idx: u32) bvh.GpuInstance {
    const base: u32 = inst_idx * bvh.instance_vec4s;
    return bvh.GpuInstance.unpack(
        b_instances[base + 0],
        b_instances[base + 1],
        b_instances[base + 2],
        b_instances[base + 3],
    );
}

/// Decode one 32-byte `Bvh2Node` from `b_nodes` at node index `node_idx`.
inline fn loadBvh2Node(node_idx: u32) bvh.Bvh2Node {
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
inline fn loadQbvh8Node(node_idx: u32) bvh.Qbvh8Node {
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

/// Load the raw `(v0, v1, v2)` vertices of reordered triangle `tri_idx` from `b_prims`.
inline fn loadTriVerts(tri_idx: u32) bvh.TriVerts {
    const base: u32 = tri_idx * bvh.tri_vertex_words;
    return .{
        .v0 = vec(@bitCast(b_prims[base + 0]), @bitCast(b_prims[base + 1]), @bitCast(b_prims[base + 2])),
        .v1 = vec(@bitCast(b_prims[base + 3]), @bitCast(b_prims[base + 4]), @bitCast(b_prims[base + 5])),
        .v2 = vec(@bitCast(b_prims[base + 6]), @bitCast(b_prims[base + 7]), @bitCast(b_prims[base + 8])),
    };
}

/// Load material `material_id` from `b_materials` (clamped safely to `max_materials - 1`).
inline fn loadMaterial(material_id: u32) Material {
    const safe_id: u32 = @min(material_id, max_materials - 1);
    const base: u32 = safe_id * material_vec4s;
    const w0: Vec = b_materials[base + 0];
    const w1: Vec = b_materials[base + 1];
    const w2: Vec = b_materials[base + 2];
    const kind_u32: u32 = @trunc(clamp(w0[3] + 0.5, 0.0, 3.0));
    return .{
        .albedo = vec(w0[0], w0[1], w0[2]),
        .emission = vec(w1[0], w1[1], w1[2]),
        .kind = kind_u32,
        .roughness = w1[3],
        .ior = w2[0],
    };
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
pub inline fn sampleUnitSphere(rng_state: *u32) Vec {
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

/// Iterative, zero-recursion, zero-`break`/zero-`continue` GPU `BVH2` traversal
/// supporting both single-level meshes (`tlas_enabled == false`) and two-level
/// TLAS + shared BLAS instancing (`tlas_enabled == true`), specialized at `comptime`
/// on `query_kind`, `mode`, and `cull`.
///
/// Uses the exact same pure-`f32` slab, triangle, and affine ray/normal math
/// from `bvh.zig` as the CPU oracle:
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
    comptime mode: bvh.RobustMode,
    comptime cull: bvh.BackfaceCull,
    root_idx: u32,
    node_count: u32,
    tlas_enabled: bool,
    ray_mask: u32,
    ray_in: bvh.TraceRay,
) GpuHit {
    var result: GpuHit = .{};
    if (node_count == 0) {
        return result;
    }

    var world_ray: bvh.TraceRay = ray_in;
    const world_trav: bvh.TravRay = .init(world_ray);

    var stack_node: [bvh.trace_stack_capacity]u32 = undefined;
    var stack_dist: [bvh.trace_stack_capacity]f32 = undefined;
    var stack_top: u32 = 0;

    // Quick root slab test before entering the traversal loop.
    const root_node: bvh.Bvh2Node = loadBvh2Node(root_idx);
    if (bvh.intersectSlab(mode, world_trav, root_node.bounds(), world_ray.t_near, world_ray.t_far)) |root_enter| {
        stack_node[0] = root_idx;
        stack_dist[0] = root_enter;
        stack_top = 1;
    } else {
        result.node_steps = 1;
        return result;
    }

    var ray: bvh.TraceRay = world_ray;
    var trav: bvh.TravRay = world_trav;
    var in_blas: bool = !tlas_enabled;
    var active_has_inst: bool = false;
    var tlas_stack_mark: u32 = 0;
    var active_inst: bvh.GpuInstance = .{
        .world_to_obj = bvh.Affine3.identity,
        .blas_root_node = bvh.invalid_id,
        .material_override = 0,
        .instance_id = bvh.invalid_id,
        .mask = bvh.default_instance_mask,
        .det_sign = 1.0,
    };
    var pending_inst_next: u32 = 0;
    var pending_inst_end: u32 = 0;
    var pending_inst_dist: f32 = 0.0;

    var keep_traversing: bool = stack_top > 0;
    while (keep_traversing) {
        if (!in_blas and pending_inst_next < pending_inst_end) {
            const inst_idx: u32 = pending_inst_next;
            pending_inst_next += 1;
            const inst_still_closer: bool = if (comptime query_kind == .occluded)
                true
            else
                pending_inst_dist <= world_ray.t_far;

            if (!inst_still_closer) {
                pending_inst_next = pending_inst_end;
            } else {
                const inst: bvh.GpuInstance = loadGpuInstance(inst_idx);
                if ((inst.mask & ray_mask) != 0 and inst.blas_root_node != bvh.invalid_id) {
                    const obj_ray: bvh.TraceRay = inst.world_to_obj.transformRay(world_ray);
                    const obj_trav: bvh.TravRay = .init(obj_ray);
                    const blas_root_box: bvh.Bounds3 = loadBvh2Node(inst.blas_root_node).bounds();
                    if (bvh.intersectSlab(mode, obj_trav, blas_root_box, obj_ray.t_near, obj_ray.t_far)) |blas_t| {
                        if (stack_top < bvh.trace_stack_capacity) {
                            tlas_stack_mark = stack_top;
                            in_blas = true;
                            active_has_inst = true;
                            active_inst = inst;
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
            const still_closer: bool = if (comptime query_kind == .occluded)
                true
            else
                entry_dist <= ray.t_far;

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
                            if (bvh.intersectTriangle(mode, cull, ray, trav.woop, verts)) |tri_hit| {
                                result.hit = true;
                                result.t = tri_hit.t;
                                result.u = tri_hit.u;
                                result.v = tri_hit.v;
                                result.geom_normal = if (active_has_inst)
                                    bvh.Affine3.transformNormalFromInverse(
                                        active_inst.world_to_obj,
                                        tri_hit.geom_normal,
                                        active_inst.det_sign,
                                    )
                                else
                                    tri_hit.geom_normal;
                                result.tri_index = tri_idx;
                                result.instance_id = if (active_has_inst) active_inst.instance_id else bvh.invalid_id;
                                result.material_override = if (active_has_inst) active_inst.material_override else 0;
                                if (comptime query_kind == .occluded) {
                                    stack_top = 0;
                                    pending_inst_next = pending_inst_end;
                                    stop_leaf = true;
                                } else {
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
                    const hit_left: ?f32 = bvh.intersectSlab(mode, trav, left_box, ray.t_near, ray.t_far);
                    const hit_right: ?f32 = bvh.intersectSlab(mode, trav, right_box, ray.t_near, ray.t_far);

                    const left_ok: bool = hit_left != null;
                    const right_ok: bool = hit_right != null;
                    if (left_ok and right_ok) {
                        const left_t: f32 = hit_left.?;
                        const right_t: f32 = hit_right.?;
                        const right_is_nearer: bool = if (comptime query_kind == .occluded)
                            false
                        else
                            right_t < left_t;
                        const near_child: u32 = if (right_is_nearer) right_idx else left_idx;
                        const near_t: f32 = if (right_is_nearer) right_t else left_t;
                        const far_child: u32 = if (right_is_nearer) left_idx else right_idx;
                        const far_t: f32 = if (right_is_nearer) left_t else right_t;

                        if (stack_top + 2 <= bvh.trace_stack_capacity) {
                            stack_node[stack_top] = far_child;
                            stack_dist[stack_top] = far_t;
                            stack_node[stack_top + 1] = near_child;
                            stack_dist[stack_top + 1] = near_t;
                            stack_top += 2;
                        } else {
                            result.stack_overflows += 1;
                        }
                    } else if (left_ok) {
                        if (stack_top < bvh.trace_stack_capacity) {
                            stack_node[stack_top] = left_idx;
                            stack_dist[stack_top] = hit_left.?;
                            stack_top += 1;
                        } else {
                            result.stack_overflows += 1;
                        }
                    } else if (right_ok) {
                        if (stack_top < bvh.trace_stack_capacity) {
                            stack_node[stack_top] = right_idx;
                            stack_dist[stack_top] = hit_right.?;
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
                world_ray.t_far = ray.t_far;
                ray = world_ray;
                trav = world_trav;
            }
        }

        keep_traversing = (stack_top > 0) or (!in_blas and pending_inst_next < pending_inst_end);
    }

    return result;
}

/// Iterative, zero-recursion, zero-`break`/zero-`continue` GPU `QBVH8` traversal
/// supporting both single-level meshes (`tlas_enabled == false`) and two-level
/// TLAS + shared BLAS instancing (`tlas_enabled == true`), specialized at `comptime`
/// on `query_kind`, `mode`, and `cull`.
///
/// Uses one unified 64-entry stack holding both internal `QBVH8` node indices
/// and encoded leaf ranges (`bit 31 = 1 | item_count << 28 | first_item`):
///   - Decodes each child's 8-bit conservative AABB via `bvh.Qbvh8Node.slotBounds`
///     (non-FMA `origin + f32(q) * scale`, bit-identical to CPU quantization checks).
///   - When `tlas_enabled` is `true`, TLAS leaf entries open instance ranges
///     (`pending_inst_next..end`), transform the ray into object space without
///     normalizing `dir`, and pop back to world space when `stack_top <= tlas_stack_mark`.
///   - For `.closest`, insertion-sorts hit children descending by `t_enter` so the
///     nearest child sits on top of the LIFO stack and deferred entries prune against
///     tightened `ray.t_far`.
///   - For `.occluded` (shadow rays), tests BLAS triangle leaves inline and pushes
///     internal children / TLAS leaves in reverse slot order so slot 0 (densest
///     subtree) pops first.
pub fn traceQbvh8Gpu(
    comptime query_kind: bvh.QueryKind,
    comptime mode: bvh.RobustMode,
    comptime cull: bvh.BackfaceCull,
    root_idx: u32,
    node_count: u32,
    tlas_enabled: bool,
    ray_mask: u32,
    ray_in: bvh.TraceRay,
) GpuHit {
    var result: GpuHit = .{};
    if (node_count == 0) {
        return result;
    }

    var world_ray: bvh.TraceRay = ray_in;
    const world_trav: bvh.TravRay = .init(world_ray);
    var ray: bvh.TraceRay = world_ray;
    var trav: bvh.TravRay = world_trav;

    var stack_entry: [bvh.trace_stack_capacity]u32 = undefined;
    var stack_dist: [bvh.trace_stack_capacity]f32 = undefined;
    var stack_top: u32 = 1;
    stack_entry[0] = root_idx;
    stack_dist[0] = world_ray.t_near;

    var in_blas: bool = !tlas_enabled;
    var active_has_inst: bool = false;
    var tlas_stack_mark: u32 = 0;
    var active_inst: bvh.GpuInstance = .{
        .world_to_obj = bvh.Affine3.identity,
        .blas_root_node = bvh.invalid_id,
        .material_override = 0,
        .instance_id = bvh.invalid_id,
        .mask = bvh.default_instance_mask,
        .det_sign = 1.0,
    };
    var pending_inst_next: u32 = 0;
    var pending_inst_end: u32 = 0;
    var pending_inst_dist: f32 = 0.0;

    var keep_traversing: bool = true;
    while (keep_traversing) {
        if (!in_blas and pending_inst_next < pending_inst_end) {
            const inst_idx: u32 = pending_inst_next;
            pending_inst_next += 1;
            const inst_still_closer: bool = if (comptime query_kind == .occluded)
                true
            else
                pending_inst_dist <= world_ray.t_far;

            if (!inst_still_closer) {
                pending_inst_next = pending_inst_end;
            } else {
                const inst: bvh.GpuInstance = loadGpuInstance(inst_idx);
                if ((inst.mask & ray_mask) != 0 and inst.blas_root_node != bvh.invalid_id) {
                    const obj_ray: bvh.TraceRay = inst.world_to_obj.transformRay(world_ray);
                    const obj_trav: bvh.TravRay = .init(obj_ray);
                    if (stack_top < bvh.trace_stack_capacity) {
                        tlas_stack_mark = stack_top;
                        in_blas = true;
                        active_has_inst = true;
                        active_inst = inst;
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
            const still_closer: bool = if (comptime query_kind == .occluded)
                true
            else
                entry_dist <= ray.t_far;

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
                            if (bvh.intersectTriangle(mode, cull, ray, trav.woop, verts)) |tri_hit| {
                                result.hit = true;
                                result.t = tri_hit.t;
                                result.u = tri_hit.u;
                                result.v = tri_hit.v;
                                result.geom_normal = if (active_has_inst)
                                    bvh.Affine3.transformNormalFromInverse(
                                        active_inst.world_to_obj,
                                        tri_hit.geom_normal,
                                        active_inst.det_sign,
                                    )
                                else
                                    tri_hit.geom_normal;
                                result.tri_index = tri_idx;
                                result.instance_id = if (active_has_inst) active_inst.instance_id else bvh.invalid_id;
                                result.material_override = if (active_has_inst) active_inst.material_override else 0;
                                if (comptime query_kind == .occluded) {
                                    stack_top = 0;
                                    pending_inst_next = pending_inst_end;
                                    stop_leaf = true;
                                } else {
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
                    var stop_node: bool = false;
                    while (slot < bvh.qbvh8_branching and !stop_node) {
                        const meta: u32 = node.slotMeta(slot);
                        if (meta != bvh.qbvh8_meta_empty) {
                            const child_box: bvh.Bounds3 = node.slotBounds(slot);
                            if (bvh.intersectSlab(mode, trav, child_box, ray.t_near, ray.t_far)) |t_enter| {
                                if (bvh.isQbvh8LeafMeta(meta)) {
                                    const first_item: u32 = node.tri_base_idx + bvh.qbvh8LeafPrimOffset(meta);
                                    const item_count: u32 = bvh.qbvh8LeafPrimCount(meta);
                                    if ((comptime query_kind == .occluded) and in_blas) {
                                        var offset: u32 = 0;
                                        while (offset < item_count and !stop_node) {
                                            result.tri_tests += 1;
                                            const tri_idx: u32 = first_item + offset;
                                            const verts: bvh.TriVerts = loadTriVerts(tri_idx);
                                            if (bvh.intersectTriangle(mode, cull, ray, trav.woop, verts)) |tri_hit| {
                                                result.hit = true;
                                                result.t = tri_hit.t;
                                                result.u = tri_hit.u;
                                                result.v = tri_hit.v;
                                                result.geom_normal = if (active_has_inst)
                                                    bvh.Affine3.transformNormalFromInverse(
                                                        active_inst.world_to_obj,
                                                        tri_hit.geom_normal,
                                                        active_inst.det_sign,
                                                    )
                                                else
                                                    tri_hit.geom_normal;
                                                result.tri_index = tri_idx;
                                                result.instance_id = if (active_has_inst)
                                                    active_inst.instance_id
                                                else
                                                    bvh.invalid_id;
                                                result.material_override = if (active_has_inst)
                                                    active_inst.material_override
                                                else
                                                    0;
                                                stack_top = 0;
                                                pending_inst_next = pending_inst_end;
                                                hit_count = 0;
                                                stop_node = true;
                                            }
                                            offset += 1;
                                        }
                                    } else {
                                        hit_entries[hit_count] = bvh.packQbvh8LeafStackEntry(first_item, item_count);
                                        hit_dists[hit_count] = t_enter;
                                        hit_count += 1;
                                    }
                                } else if (bvh.isQbvh8InternalMeta(meta)) {
                                    hit_entries[hit_count] = node.child_base_idx + bvh.qbvh8InternalChildOffset(meta);
                                    hit_dists[hit_count] = t_enter;
                                    hit_count += 1;
                                }
                            }
                        }
                        slot += 1;
                    }

                    if (!stop_node and hit_count > 0) {
                        if (comptime query_kind == .closest) {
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
                                if (stack_top < bvh.trace_stack_capacity) {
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
                                if (stack_top < bvh.trace_stack_capacity) {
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
                world_ray.t_far = ray.t_far;
                ray = world_ray;
                trav = world_trav;
            }
        }

        keep_traversing = (stack_top > 0) or (!in_blas and pending_inst_next < pending_inst_end);
    }

    return result;
}

inline fn traceRayFormat(
    comptime node_format: bvh.NodeFormat,
    comptime query_kind: bvh.QueryKind,
    comptime mode: bvh.RobustMode,
    comptime cull: bvh.BackfaceCull,
    ray: bvh.TraceRay,
) GpuHit {
    const tlas_enabled: bool = P.tlas_enabled != 0;
    return switch (node_format) {
        .bvh2 => traceBvh2Gpu(
            query_kind,
            mode,
            cull,
            P.tlas_root,
            P.node_count,
            tlas_enabled,
            bvh.default_instance_mask,
            ray,
        ),
        .qbvh8 => traceQbvh8Gpu(
            query_kind,
            mode,
            cull,
            P.tlas_root,
            P.node_count,
            tlas_enabled,
            bvh.default_instance_mask,
            ray,
        ),
    };
}

/// Runtime A/B dispatch wrapper around `traceBvh2Gpu` and `traceQbvh8Gpu`: picks
/// the `comptime`-specialized loop once per ray so inner node/triangle loops contain
/// zero runtime branches on `node_format`, `robust_mode`, or `use_backface_cull`.
/// Kept non-`inline` so SPIR-V and WGSL emit each `(node_format, query_kind)`
/// traversal body once rather than duplicating it across path bounces and NEE calls.
fn dispatchTrace(
    comptime node_format: bvh.NodeFormat,
    comptime query_kind: bvh.QueryKind,
    ray: bvh.TraceRay,
) GpuHit {
    // Shadow rays always test both sides so thin single-sided walls cast shadows.
    const cull_back: bool = (comptime query_kind == .closest) and (P.use_backface_cull != 0);
    if (cull_back) {
        return switch (P.robust_mode) {
            0 => traceRayFormat(node_format, query_kind, .fast_moeller, .cull_back, ray),
            2 => traceRayFormat(node_format, query_kind, .robust_woop, .cull_back, ray),
            else => traceRayFormat(node_format, query_kind, .robust_pluecker, .cull_back, ray),
        };
    }
    return switch (P.robust_mode) {
        0 => traceRayFormat(node_format, query_kind, .fast_moeller, .none, ray),
        2 => traceRayFormat(node_format, query_kind, .robust_woop, .none, ray),
        else => traceRayFormat(node_format, query_kind, .robust_pluecker, .none, ray),
    };
}

/// Sanitize one radiance sample against `NaN`, `Inf`, and negative values (counting
/// violations in `stat_nan_guards`), then apply optional firefly clamping.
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

    const origin: Vec = vec(P.cam_origin_x, P.cam_origin_y, P.cam_origin_z);
    const dir: Vec = pixelRayDirection(P, pixel_x, pixel_y);
    const sun_dir: Vec = vec(P.sun_dir_x, P.sun_dir_y, P.sun_dir_z);
    const radiance: Vec = skyAndFloorColor(origin, dir, sun_dir);

    const pixel_index: u32 = pixel_y * P.width + pixel_x;
    accumulatePixel(pixel_index, radiance);
    _ = k.atomicAdd(b_stats, stat_rays, 1);
}

/// Per-sample output of `tracePathSample`: radiance plus peak single-ray traversal load.
const PathSampleResult = struct {
    radiance: Vec,
    max_node_steps: u32,
    max_tri_tests: u32,
};

/// Physically based iterative Monte Carlo path tracer (zero recursion, zero `break`/
/// zero `continue` for clean SPIR-V/WGSL codegen) supporting four BSDFs:
///   - `material_diffuse`: Lambertian cosine hemisphere bounce + explicit unbiased
///     Next Event Estimation (NEE) toward the Cornell area light or soft sun disc.
///   - `material_metal`: specular reflection with perceptual `roughness^2` fuzz.
///   - `material_dielectric`: exact Snell refraction + Schlick Fresnel + total internal
///     reflection using outward CCW winding (`front_face = dot(geom_n, dir) < 0`).
///   - `material_emissive`: area-light termination (counted only on `prev_was_specular`
///     rays when NEE is active, preventing energy double-counting).
/// Applies unbiased Russian Roulette after bounce 3 (`p_survive in [0.05, 0.95]`).
inline fn tracePathSample(
    comptime node_format: bvh.NodeFormat,
    pixel_x: u32,
    pixel_y: u32,
    sample_index: u32,
) PathSampleResult {
    const inv_pi: f32 = 0.318309886;
    var rng: u32 = seedPixelRng(pixel_x, pixel_y, sample_index);

    const jitter_x: f32 = randF32(&rng) - 0.5;
    const jitter_y: f32 = randF32(&rng) - 0.5;
    const cam_origin: Vec = vec(P.cam_origin_x, P.cam_origin_y, P.cam_origin_z);
    const primary_dir: Vec = pixelRayDirectionJittered(P, pixel_x, pixel_y, jitter_x, jitter_y);
    const sun_dir: Vec = normalize3(vec(P.sun_dir_x, P.sun_dir_y, P.sun_dir_z));

    var ray: bvh.TraceRay = .{
        .origin = cam_origin,
        .dir = primary_dir,
        .t_near = 1.0e-4,
        .t_far = 1.0e5,
    };
    var throughput: Vec = splat(1.0);
    var radiance: Vec = vec(0.0, 0.0, 0.0);
    var prev_was_specular: bool = true;
    var alive: bool = true;
    var bounce: u32 = 0;
    var peak_nodes: u32 = 0;
    var peak_tris: u32 = 0;
    const bounce_limit: u32 = @max(P.max_bounces, 1);

    while (bounce < bounce_limit and alive) {
        const hit: GpuHit = dispatchTrace(node_format, .closest, ray);
        _ = k.atomicAdd(b_stats, stat_rays, 1);
        _ = k.atomicAdd(b_stats, stat_node_steps, hit.node_steps);
        _ = k.atomicAdd(b_stats, stat_tri_tests, hit.tri_tests);
        peak_nodes = @max(peak_nodes, hit.node_steps);
        peak_tris = @max(peak_tris, hit.tri_tests);
        if (hit.stack_overflows > 0) {
            _ = k.atomicAdd(b_stats, stat_stack_overflows, hit.stack_overflows);
        }

        var bounce_contrib: Vec = vec(0.0, 0.0, 0.0);

        if (!hit.hit) {
            const sky_rad: Vec = if (P.light_kind == light_furnace)
                vec(1.0, 1.0, 1.0)
            else if (P.light_kind == light_indoor_point)
                vec(0.015, 0.018, 0.024)
            else if (prev_was_specular or P.enable_shadows == 0)
                outdoorSkyColor(ray.dir, sun_dir)
            else
                outdoorSkyDomeOnly(ray.dir);
            bounce_contrib = throughput * sky_rad;
            alive = false;
        } else {
            _ = k.atomicAdd(b_stats, stat_hits, 1);

            const meta_base: u32 = hit.tri_index * bvh.tri_meta_words;
            const packed_ids: u32 = b_prim_meta[meta_base + 1];
            const tri_material_id: u32 = packed_ids & 0xFFFF;
            const material_id: u32 = if (hit.material_override > 0)
                hit.material_override - 1
            else
                tri_material_id;
            const mat: Material = loadMaterial(material_id);

            const unit_geom_normal: Vec = normalize3(hit.geom_normal);
            const front_face: bool = dot3(unit_geom_normal, ray.dir) < 0.0;
            const shading_normal: Vec = if (front_face) unit_geom_normal else -unit_geom_normal;
            const hit_pos: Vec = ray.origin + ray.dir * splat(hit.t);

            if (mat.kind == material_emissive) {
                const count_emission: bool = prev_was_specular or
                    P.enable_shadows == 0 or
                    P.light_kind != light_indoor_point;
                if (count_emission) {
                    bounce_contrib = throughput * mat.emission;
                }
                alive = false;
            } else if (mat.kind == material_metal) {
                const reflected: Vec = reflect3(ray.dir, shading_normal);
                const r_clamped: f32 = clamp01(mat.roughness);
                const fuzz: f32 = r_clamped * r_clamped;
                const scattered: Vec = if (fuzz > 1.0e-5)
                    reflected + sampleUnitSphere(&rng) * splat(fuzz)
                else
                    reflected;
                const len_sq: f32 = dot3(scattered, scattered);
                if (dot3(scattered, shading_normal) > 0.0 and len_sq > 1.0e-8) {
                    throughput = throughput * mat.albedo;
                    ray = .{
                        .origin = hit_pos + shading_normal * splat(1.0e-3),
                        .dir = scattered * splat(1.0 / sqrt(len_sq)),
                        .t_near = 1.0e-4,
                        .t_far = 1.0e5,
                    };
                    prev_was_specular = true;
                } else {
                    alive = false;
                }
            } else if (mat.kind == material_dielectric) {
                const ior: f32 = @max(mat.ior, 1.0001);
                const eta_ratio: f32 = if (front_face) (1.0 / ior) else ior;
                const cos_theta: f32 = clamp01(dot3(-ray.dir, shading_normal));
                const sin2_theta: f32 = @max(1.0 - cos_theta * cos_theta, 0.0);
                const k_refract: f32 = 1.0 - eta_ratio * eta_ratio * sin2_theta;

                const r0_root: f32 = (1.0 - ior) / (1.0 + ior);
                const r0: f32 = r0_root * r0_root;
                const one_minus_cos: f32 = 1.0 - cos_theta;
                const omc2: f32 = one_minus_cos * one_minus_cos;
                const fresnel: f32 = r0 + (1.0 - r0) * (omc2 * omc2 * one_minus_cos);

                const do_reflect: bool = (k_refract < 0.0) or (randF32(&rng) < fresnel);
                const fuzz: f32 = clamp01(mat.roughness) * clamp01(mat.roughness);
                if (do_reflect) {
                    var next_dir: Vec = reflect3(ray.dir, shading_normal);
                    if (fuzz > 1.0e-5) {
                        const cand: Vec = next_dir + sampleUnitSphere(&rng) * splat(fuzz);
                        if (dot3(cand, shading_normal) > 0.0) {
                            next_dir = cand;
                        }
                    }
                    ray = .{
                        .origin = hit_pos + shading_normal * splat(1.0e-3),
                        .dir = normalize3(next_dir),
                        .t_near = 1.0e-4,
                        .t_far = 1.0e5,
                    };
                } else {
                    var next_dir: Vec = refract3(ray.dir, shading_normal, eta_ratio);
                    if (fuzz > 1.0e-5) {
                        const cand: Vec = next_dir + sampleUnitSphere(&rng) * splat(fuzz);
                        if (dot3(cand, shading_normal) < 0.0) {
                            next_dir = cand;
                        }
                    }
                    throughput = throughput * mat.albedo;
                    ray = .{
                        .origin = hit_pos - shading_normal * splat(1.0e-3),
                        .dir = normalize3(next_dir),
                        .t_near = 1.0e-4,
                        .t_far = 1.0e5,
                    };
                }
                prev_was_specular = true;
            } else {
                // Lambertian diffuse BSDF + explicit unbiased Next Event Estimation (NEE).
                const shadow_origin: Vec = hit_pos + shading_normal * splat(1.0e-3);
                if (P.enable_shadows != 0 and P.light_kind != light_furnace) {
                    if (P.light_kind == light_indoor_point) {
                        const half_ext: f32 = @max(P.light_half_extent, 0.02);
                        const sample_x: f32 = P.light_pos_x + (randF32(&rng) * 2.0 - 1.0) * half_ext;
                        const sample_z: f32 = P.light_pos_z + (randF32(&rng) * 2.0 - 1.0) * half_ext;
                        const light_pt: Vec = vec(sample_x, P.light_pos_y, sample_z);
                        const to_light: Vec = light_pt - shadow_origin;
                        const dist_sq: f32 = dot3(to_light, to_light);
                        const light_dist: f32 = sqrt(@max(dist_sq, 1.0e-8));
                        const l_dir: Vec = to_light * splat(1.0 / light_dist);
                        const n_dot_l: f32 = dot3(shading_normal, l_dir);
                        // Ceiling area light emits downward (`n_L = (0, -1, 0)`), so `dot(n_L, -l_dir) = l_dir.y`.
                        const light_cos: f32 = l_dir[1];
                        if (n_dot_l > 0.0 and light_cos > 0.0) {
                            const shadow_ray: bvh.TraceRay = .{
                                .origin = shadow_origin,
                                .dir = l_dir,
                                .t_near = 1.0e-4,
                                .t_far = @max(light_dist - 2.0e-3, 1.0e-4),
                            };
                            const occ: GpuHit = dispatchTrace(node_format, .occluded, shadow_ray);
                            _ = k.atomicAdd(b_stats, stat_shadow_rays, 1);
                            _ = k.atomicAdd(b_stats, stat_node_steps, occ.node_steps);
                            _ = k.atomicAdd(b_stats, stat_tri_tests, occ.tri_tests);
                            peak_nodes = @max(peak_nodes, occ.node_steps);
                            peak_tris = @max(peak_tris, occ.tri_tests);
                            if (occ.stack_overflows > 0) {
                                _ = k.atomicAdd(b_stats, stat_stack_overflows, occ.stack_overflows);
                            }
                            if (!occ.hit) {
                                const area: f32 = (2.0 * half_ext) * (2.0 * half_ext);
                                const geom_term: f32 = (n_dot_l * light_cos) / @max(dist_sq, 0.04);
                                const lamp_mat: Material = loadMaterial(3);
                                bounce_contrib =
                                    throughput * mat.albedo * lamp_mat.emission * splat(inv_pi * area * geom_term);
                            }
                        }
                    } else {
                        // Soft outdoor sun disc NEE (subtle penumbra via angular jitter).
                        const jittered_sun: Vec = normalize3(sun_dir + sampleUnitSphere(&rng) * splat(0.024));
                        const n_dot_l: f32 = dot3(shading_normal, jittered_sun);
                        if (n_dot_l > 0.0) {
                            const shadow_ray: bvh.TraceRay = .{
                                .origin = shadow_origin,
                                .dir = jittered_sun,
                                .t_near = 1.0e-4,
                                .t_far = 1.0e5,
                            };
                            const occ: GpuHit = dispatchTrace(node_format, .occluded, shadow_ray);
                            _ = k.atomicAdd(b_stats, stat_shadow_rays, 1);
                            _ = k.atomicAdd(b_stats, stat_node_steps, occ.node_steps);
                            _ = k.atomicAdd(b_stats, stat_tri_tests, occ.tri_tests);
                            peak_nodes = @max(peak_nodes, occ.node_steps);
                            peak_tris = @max(peak_tris, occ.tri_tests);
                            if (occ.stack_overflows > 0) {
                                _ = k.atomicAdd(b_stats, stat_stack_overflows, occ.stack_overflows);
                            }
                            if (!occ.hit) {
                                const sun_radiance: Vec = vec(2.6, 2.35, 1.95);
                                bounce_contrib = throughput * mat.albedo * sun_radiance * splat(n_dot_l * inv_pi);
                            }
                        }
                    }
                }

                // Exact cosine-weighted hemisphere scatter (`N + sampleUnitSphere` -> `pdf = cos(theta)/pi`).
                throughput = throughput * mat.albedo;
                const raw_scatter: Vec = shading_normal + sampleUnitSphere(&rng);
                const scatter_len_sq: f32 = dot3(raw_scatter, raw_scatter);
                const next_dir: Vec = if (scatter_len_sq > 1.0e-8)
                    raw_scatter * splat(1.0 / sqrt(scatter_len_sq))
                else
                    shading_normal;
                ray = .{
                    .origin = shadow_origin,
                    .dir = next_dir,
                    .t_near = 1.0e-4,
                    .t_far = 1.0e5,
                };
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
        }

        // Suppress rare indirect caustic fireflies while leaving primary lights unclipped.
        if (bounce > 0 and P.firefly_clamp > 0.0) {
            bounce_contrib = vec(
                @min(bounce_contrib[0], P.firefly_clamp),
                @min(bounce_contrib[1], P.firefly_clamp),
                @min(bounce_contrib[2], P.firefly_clamp),
            );
        }
        radiance = radiance + bounce_contrib;
        bounce += 1;
    }

    return .{
        .radiance = radiance,
        .max_node_steps = peak_nodes,
        .max_tri_tests = peak_tris,
    };
}

/// Shared rendering & diagnostic visualization pipeline instantiated at `comptime`
/// for `.bvh2` (`renderBvh2`) and `.qbvh8` (`renderQbvh8`).
/// Runs either the iterative path tracer (`integrator_path_trace`, accumulating
/// `samples_per_frame` Monte Carlo paths per dispatch) or the single-bounce direct
/// + hard-shadow / heatmap / normal / PrimID diagnostic views, while recording exact
/// worst-case peak traversal steps via `k.atomicMax`.
inline fn shadeAndAccumulate(
    comptime node_format: bvh.NodeFormat,
    thread_id: u32,
) void {
    const tile_pixel_count: u32 = P.tile_width * P.tile_height;
    if (thread_id >= tile_pixel_count) {
        return;
    }

    const local_x: u32 = thread_id % P.tile_width;
    const local_y: u32 = thread_id / P.tile_width;
    const pixel_x: u32 = P.tile_x + local_x;
    const pixel_y: u32 = P.tile_y + local_y;
    const in_bounds: bool = pixel_x < P.width and pixel_y < P.height;
    if (!in_bounds) {
        return;
    }

    const pixel_index: u32 = pixel_y * P.width + pixel_x;

    // Physically based multi-bounce path tracer (`debug_shaded` + `integrator_path_trace`).
    if (P.debug_view == debug_shaded and P.integrator_mode == integrator_path_trace) {
        const spp: u32 = @max(P.samples_per_frame, 1);
        var sum_radiance: Vec = vec(0.0, 0.0, 0.0);
        var peak_nodes: u32 = 0;
        var peak_tris: u32 = 0;
        var s_idx: u32 = 0;
        while (s_idx < spp) : (s_idx += 1) {
            const sample: PathSampleResult = tracePathSample(node_format, pixel_x, pixel_y, P.sample_count +% s_idx);
            sum_radiance = sum_radiance + sanitizeSampleRadiance(sample.radiance, P.firefly_clamp);
            peak_nodes = @max(peak_nodes, sample.max_node_steps);
            peak_tris = @max(peak_tris, sample.max_tri_tests);
        }
        _ = k.atomicMax(b_stats, stat_max_node_steps, peak_nodes);
        _ = k.atomicMax(b_stats, stat_max_tri_tests, peak_tris);
        storeAccumulatedSamples(pixel_index, sum_radiance, _f32(spp));
        return;
    }

    const origin: Vec = vec(P.cam_origin_x, P.cam_origin_y, P.cam_origin_z);
    const dir: Vec = pixelRayDirection(P, pixel_x, pixel_y);
    const sun_dir: Vec = vec(P.sun_dir_x, P.sun_dir_y, P.sun_dir_z);
    const primary_ray: bvh.TraceRay = .{
        .origin = origin,
        .dir = dir,
        .t_near = 1.0e-4,
        .t_far = 1.0e5,
    };

    const hit: GpuHit = dispatchTrace(node_format, .closest, primary_ray);

    var peak_nodes: u32 = hit.node_steps;
    var peak_tris: u32 = hit.tri_tests;
    _ = k.atomicAdd(b_stats, stat_rays, 1);
    _ = k.atomicAdd(b_stats, stat_node_steps, hit.node_steps);
    _ = k.atomicAdd(b_stats, stat_tri_tests, hit.tri_tests);
    if (hit.stack_overflows > 0) {
        _ = k.atomicAdd(b_stats, stat_stack_overflows, hit.stack_overflows);
    }

    var radiance: Vec = vec(0.0, 0.0, 0.0);

    if (P.debug_view == debug_node_heatmap) {
        const denom: f32 = @max(P.heatmap_scale, 1.0);
        radiance = heatmapColor(_f32(hit.node_steps) / denom);
    } else if (P.debug_view == debug_tri_heatmap) {
        const denom: f32 = @max(P.heatmap_scale * 0.5, 1.0);
        radiance = heatmapColor(_f32(hit.tri_tests) / denom);
    } else if (!hit.hit) {
        if (P.debug_view == debug_shaded) {
            radiance = if (P.light_kind == light_indoor_point)
                vec(0.03, 0.035, 0.045)
            else
                outdoorSkyColor(dir, sun_dir);
        } else {
            radiance = vec(0.02, 0.025, 0.035);
        }
    } else {
        _ = k.atomicAdd(b_stats, stat_hits, 1);

        // Defer reading `prim_meta` until AFTER the winning hit is known.
        const meta_base: u32 = hit.tri_index * bvh.tri_meta_words;
        const prim_id: u32 = b_prim_meta[meta_base + 0];
        const packed_ids: u32 = b_prim_meta[meta_base + 1];
        const tri_material_id: u32 = packed_ids & 0xFFFF;
        const material_id: u32 = if (hit.material_override > 0)
            hit.material_override - 1
        else
            tri_material_id;

        var shading_normal: Vec = normalize3(hit.geom_normal);
        if (dot3(shading_normal, dir) > 0.0) {
            shading_normal = -shading_normal;
        }

        if (P.debug_view == debug_normal) {
            radiance = shading_normal * splat(0.5) + splat(0.5);
        } else if (P.debug_view == debug_barycentric) {
            const bary_w: f32 = clamp01(1.0 - hit.u - hit.v);
            radiance = vec(bary_w, hit.u, hit.v);
        } else if (P.debug_view == debug_depth) {
            const depth_shade: f32 = 1.0 / (1.0 + hit.t * 0.22);
            radiance = vec(depth_shade, depth_shade, depth_shade);
        } else if (P.debug_view == debug_prim_id) {
            const color_id: u32 = if (hit.instance_id != bvh.invalid_id)
                (hit.instance_id *% 0x9E37_79B9) ^ prim_id
            else
                prim_id;
            radiance = primIdColor(color_id);
        } else {
            const mat: Material = loadMaterial(material_id);
            if (mat.kind == material_emissive) {
                radiance = mat.emission;
            } else {
                const hit_pos: Vec = origin + dir * splat(hit.t);
                const shadow_origin: Vec = hit_pos + shading_normal * splat(1.0e-3);

                var light_dir: Vec = normalize3(sun_dir);
                var shadow_t_far: f32 = 1.0e5;
                var direct_scale: f32 = 1.45;
                var direct_tint: Vec = vec(1.0, 0.94, 0.84);
                var ambient_light: Vec = vec(0.24, 0.32, 0.44) *
                    splat(0.30 + 0.25 * clamp01(shading_normal[1] * 0.5 + 0.5));

                if (P.light_kind == light_indoor_point) {
                    const light_pos: Vec = vec(P.light_pos_x, P.light_pos_y, P.light_pos_z);
                    const to_light: Vec = light_pos - shadow_origin;
                    const dist_sq: f32 = dot3(to_light, to_light);
                    const light_dist: f32 = sqrt(@max(dist_sq, 1.0e-8));
                    light_dir = to_light * splat(1.0 / light_dist);
                    shadow_t_far = @max(light_dist - 0.025, 1.0e-4);
                    const inv_pi: f32 = 0.31830989;
                    direct_scale = (P.light_intensity / (dist_sq + 0.35)) * inv_pi;
                    direct_tint = vec(1.0, 0.95, 0.86);
                    ambient_light = splat(0.14 * (0.65 + 0.35 * shading_normal[1]));
                }

                const n_dot_l: f32 = @max(dot3(shading_normal, light_dir), 0.0);
                var lit: f32 = 1.0;
                if (P.enable_shadows != 0 and n_dot_l > 0.0) {
                    const shadow_ray: bvh.TraceRay = .{
                        .origin = shadow_origin,
                        .dir = light_dir,
                        .t_near = 1.0e-4,
                        .t_far = shadow_t_far,
                    };
                    const shadow_hit: GpuHit = dispatchTrace(node_format, .occluded, shadow_ray);
                    _ = k.atomicAdd(b_stats, stat_shadow_rays, 1);
                    _ = k.atomicAdd(b_stats, stat_node_steps, shadow_hit.node_steps);
                    _ = k.atomicAdd(b_stats, stat_tri_tests, shadow_hit.tri_tests);
                    peak_nodes = @max(peak_nodes, shadow_hit.node_steps);
                    peak_tris = @max(peak_tris, shadow_hit.tri_tests);
                    if (shadow_hit.stack_overflows > 0) {
                        _ = k.atomicAdd(b_stats, stat_stack_overflows, shadow_hit.stack_overflows);
                    }
                    if (shadow_hit.hit) {
                        lit = 0.0;
                    }
                }

                radiance = mat.albedo * (direct_tint * splat(lit * n_dot_l * direct_scale) + ambient_light);
            }
        }
    }

    _ = k.atomicMax(b_stats, stat_max_node_steps, peak_nodes);
    _ = k.atomicMax(b_stats, stat_max_tri_tests, peak_tris);
    accumulatePixel(pixel_index, radiance);
}

/// GPU compute ray-tracing kernel for 32-byte binary `BVH2` trees.
pub fn renderBvh2(id: u32) void {
    shadeAndAccumulate(.bvh2, id);
}

/// GPU compute ray-tracing kernel for 96-byte 8-wide quantized `QBVH8` trees.
pub fn renderQbvh8(id: u32) void {
    shadeAndAccumulate(.qbvh8, id);
}

/// Divide each pixel's accumulated HDR radiance by its own sample count
/// (`b_accum[pixel].w`), apply exposure and ACES filmic tonemapping, and write
/// sRGB-encoded packed RGBA8 `u32` pixels into `b_display`.
/// Using per-pixel `.w` instead of a global `sample_count` ensures tile-chunked
/// progressive rendering never flickers between updated and pending tiles.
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
    const accum_sum: Vec = b_accum[pixel_index];
    const pixel_samples: f32 = @max(accum_sum[3], 1.0);
    const scale: f32 = P.exposure / pixel_samples;
    const exposed_hdr: Vec = vec(
        accum_sum[0] * scale,
        accum_sum[1] * scale,
        accum_sum[2] * scale,
    );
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

/// Portable WebGPU + Vulkan kernel list (all 6 entries translated by `spv2wgsl`).
pub const portable_kernels = [_][:0]const u8{
    "renderTestPattern",
    "renderBvh2",
    "renderQbvh8",
    "tonemapDisplay",
    "computeBoundsAtomic",
    "refitBvh2Level",
};

/// Native-only Vulkan fast-path entries (never translated to WebGPU WGSL).
pub const native_kernels = [_][:0]const u8{
    "refitBvh2LevelPushed",
};

/// Active kernel list consumed by `z.Compute(@This())`: 6 portable kernels on WebGPU,
/// plus native-only `refitBvh2LevelPushed` on desktop Vulkan builds.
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

    // Exercise the full `renderBvh2` + `tonemapDisplay` pipeline on the CPU twin.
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
    g.P = run_params;
    var pid: u32 = 0;
    while (pid < total_pixels) : (pid += 1) {
        renderBvh2(pid);
        tonemapDisplay(pid);
    }
    try expectEqual(total_pixels, g.B.stats[stat_rays]);
    try expect(g.B.stats[stat_hits] > 100);
    try expect(g.B.stats[stat_shadow_rays] > 80);
    try expect(g.B.stats[stat_max_node_steps] > 0);
    try expect(g.B.stats[stat_max_tri_tests] > 0);
    try expectEqual(@as(u32, 0), g.B.stats[stat_stack_overflows]);
    try expectEqual(@as(u32, 0), g.B.stats[stat_nan_guards]);
    _ = inf;
}

test "rt_kernels: traceQbvh8Gpu and renderQbvh8 match brute-force oracle and renderBvh2 pixels" {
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
    g.P = bvh2_params;
    var pid: u32 = 0;
    while (pid < total_pixels) : (pid += 1) {
        renderBvh2(pid);
        tonemapDisplay(pid);
        bvh2_pixels[pid] = g.B.display[pid];
    }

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
    g.P = qbvh_params;
    pid = 0;
    while (pid < total_pixels) : (pid += 1) {
        renderQbvh8(pid);
        tonemapDisplay(pid);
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
    g.P = bvh2_params;
    var pid: u32 = 0;
    while (pid < total_pixels) : (pid += 1) {
        renderBvh2(pid);
        tonemapDisplay(pid);
        bvh2_pixels[pid] = g.B.display[pid];
    }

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
    g.P = qbvh_params;
    pid = 0;
    while (pid < total_pixels) : (pid += 1) {
        renderQbvh8(pid);
        tonemapDisplay(pid);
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

        g.P = params;
        var tid: u32 = 0;
        while (tid < total_pixels) : (tid += 1) {
            renderQbvh8(tid);
        }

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
}

test "rt_kernels: path tracer renderBvh2 == renderQbvh8 parity on Cornell Showcase (GI, metal, glass)" {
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

    g.P = p2_pass1;
    var tid: u32 = 0;
    while (tid < total_pixels) : (tid += 1) {
        renderBvh2(tid);
    }
    g.P = p2_pass2;
    tid = 0;
    while (tid < total_pixels) : (tid += 1) {
        renderBvh2(tid);
        tonemapDisplay(tid);
    }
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

    g.P = p8_pass1;
    tid = 0;
    while (tid < total_pixels) : (tid += 1) {
        renderQbvh8(tid);
    }
    g.P = p8_pass2;
    tid = 0;
    while (tid < total_pixels) : (tid += 1) {
        renderQbvh8(tid);
        tonemapDisplay(tid);
    }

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
