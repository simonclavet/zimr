//! examples/zimr_raytracer_v2/rt_kernels.zig - dual-target compute kernels
//! (WebGPU WGSL, native Vulkan SPIR-V, and CPU twin from ONE Zig source).
//! Traversal and intersection algorithms adapted from Intel Embree (Apache-2.0,
//! Copyright Intel Corporation); see `LICENSE` at the repository root for full attribution.
//!
//! Imports layout constants and pure-f32 intersection math directly from
//! `bvh.zig` so CPU builders/oracles and GPU compute shaders share one single
//! source of truth:
//!   - `bvh.Bvh2Node`, `bvh.Qbvh8Node`, `bvh.TravRay`, `bvh.intersectSlab`, `bvh.intersectTriangle`
//!   - Comptime-specialized across `NodeFormat` (`.bvh2` vs `.qbvh8`), `QueryKind`
//!     (`.closest` vs `.occluded`), `RobustMode` (`.fast_moeller`, `.robust_pluecker`,
//!     `.robust_woop`), and `BackfaceCull` (`.none`, `.cull_back`) with zero inner-loop branches.
//!
//! Kernels exported:
//!   - `renderTestPattern`: analytic sky + ground checkerboard diagnostic
//!   - `renderBvh2`: 32-byte binary `BVH2` primary + hard-shadow traversal + 7 debug views
//!   - `renderQbvh8`: 96-byte 8-wide quantized `QBVH8` primary + hard-shadow traversal + 7 debug views
//!   - `tonemapDisplay`: per-pixel HDR average + exposure + ACES + IEC sRGB RGBA8

const builtin = @import("builtin");
const std = @import("std");
const k = @import("kompute");
const zm = @import("zm");
const bvh = @import("bvh.zig");

const Vec = zm.Vec;
const clamp = zm.clamp;
const clamp01 = zm.clamp01;
const dot3 = zm.dot3;
const inf = zm.inf;
const lerp = zm.lerp;
const max = zm.max;
const normalize3 = zm.normalize3;
const pow = zm.pow;
const splat = zm.splat;
const sqrt = zm.sqrt;
const vec = zm.vec;
const vec4 = zm.vec4;
const _f32 = zm._f32;
const _u32 = zm._u32;
const Camera3D = zm.Camera3D;
const RayCamera = zm.RayCamera;

const expect = std.testing.expect;
const expectApproxEqAbs = std.testing.expectApproxEqAbs;
const expectEqual = std.testing.expectEqual;
const testing_allocator = std.testing.allocator;
const Allocator = std.mem.Allocator;

/// Web builds (wasm32) use a lean GPU memory envelope (~18 MB) for fast
/// browser/phone startup; native desktop builds scale capacities up with the
/// same algorithms and visual quality.
pub const is_web_tier: bool = builtin.target.cpu.arch.isWasm();

pub const max_width: u32 = if (is_web_tier) 960 else 1280;
pub const max_height: u32 = if (is_web_tier) 540 else 720;
pub const max_pixels: u32 = max_width * max_height;

/// Primary geometry capacity per target tier (stays well under the 128 MB
/// WebGPU / lavapipe per-buffer ceiling). All word counts derive directly from
/// `bvh.zig` stride constants so CPU packing and GPU loading cannot drift.
pub const max_tris: u32 = if (is_web_tier) 65_536 else 262_144;
/// Worst-case BVH2 holds `2 * max_tris` nodes (8 words/node); the same budget
/// holds `max_tris * 2 / 3` QBVH8 nodes (24 words/node) - generous for both.
pub const max_node_words: u32 = max_tris * 2 * bvh.bvh2_node_words;
pub const max_tri_words: u32 = max_tris * bvh.tri_vertex_words;
pub const max_meta_words: u32 = max_tris * bvh.tri_meta_words;
pub const max_instance_vec4s: u32 = 256 * 12;
pub const max_materials: u32 = 256;
pub const material_vec4s: u32 = 4;
pub const max_material_vec4s: u32 = max_materials * material_vec4s;
pub const stats_word_count: u32 = 16;

/// Upper bound for finite HDR radiance samples before the NaN/Inf guard triggers.
pub const max_valid_radiance: f32 = 1.0e6;

/// Indices into `Buffers.stats` (atomic `u32` counters read for UI & tests).
pub const stat_rays: u32 = 0;
pub const stat_node_steps: u32 = 1;
pub const stat_tri_tests: u32 = 2;
pub const stat_shadow_rays: u32 = 3;
pub const stat_stack_overflows: u32 = 4;
pub const stat_nan_guards: u32 = 5;
pub const stat_hits: u32 = 6;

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
    /// Two-level TLAS instance transforms + BLAS root offsets (P5).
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

    /// Indoor point light position & intensity (used when `light_kind == light_indoor_point`).
    light_pos_x: f32 = 0.0,
    light_pos_y: f32 = 1.96,
    light_pos_z: f32 = 0.0,
    light_intensity: f32 = 5.5,

    /// Uploaded BVH node count (`0` means empty scene), lighting mode, and shadow toggle.
    node_count: u32 = 0,
    light_kind: u32 = light_indoor_point,
    enable_shadows: u32 = 1,
    _pad0: u32 = 0,
};

comptime {
    if (@sizeOf(Params) % 16 != 0) {
        @compileError("Params must be a multiple of 16 bytes for WebGPU/Vulkan uniform layout");
    }
}

pub const g = k.Globals(@This());
const b_nodes = g.bind(.nodes);
const b_prims = g.bind(.prims);
const b_prim_meta = g.bind(.prim_meta);
const b_materials = g.bind(.materials);
const b_accum = g.bind(.accum);
const b_display = g.bind(.display);
const b_stats = g.bind(.stats);

/// Result of a GPU BVH2 traversal query, carrying both hit geometry and
/// per-ray traversal counters for live heatmaps and diagnostics.
pub const GpuHit = struct {
    hit: bool = false,
    t: f32 = 0.0,
    u: f32 = 0.0,
    v: f32 = 0.0,
    geom_normal: Vec = vec(0.0, 1.0, 0.0),
    tri_index: u32 = bvh.invalid_id,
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

/// Narkowicz (2015) ACES filmic tonemapping curve: maps unbounded non-negative
/// linear HDR radiance smoothly into `[0, 1]` without harsh highlight clipping.
pub fn acesFilmic(linear: Vec) Vec {
    const safe_linear: Vec = max(linear, splat(0.0));
    const a: Vec = splat(2.51);
    const b: Vec = splat(0.03);
    const c: Vec = splat(2.43);
    const d: Vec = splat(0.59);
    const e: Vec = splat(0.14);
    const numerator: Vec = safe_linear * (a * safe_linear + b);
    const denominator: Vec = safe_linear * (c * safe_linear + d) + e;
    return vec(
        clamp01(numerator[0] / denominator[0]),
        clamp01(numerator[1] / denominator[1]),
        clamp01(numerator[2] / denominator[2]),
    );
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
    const srgb_r: f32 = linearToSrgbChannel(ldr_rgb[0]);
    const srgb_g: f32 = linearToSrgbChannel(ldr_rgb[1]);
    const srgb_b: f32 = linearToSrgbChannel(ldr_rgb[2]);
    const byte_r: u32 = @trunc(clamp(srgb_r * 255.0 + 0.5, 0.0, 255.0));
    const byte_g: u32 = @trunc(clamp(srgb_g * 255.0 + 0.5, 0.0, 255.0));
    const byte_b: u32 = @trunc(clamp(srgb_b * 255.0 + 0.5, 0.0, 255.0));
    return byte_r | (byte_g << 8) | (byte_b << 16) | (255 << 24);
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
/// from the host-precomputed top-left image plane (`viewport_top_left`,
/// `pixel_step_right`, `pixel_step_down`).
pub fn pixelRayDirection(params: Params, pixel_x: u32, pixel_y: u32) Vec {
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
    const pixel_center: Vec = viewport_top_left +
        step_right * splat(_f32(pixel_x)) +
        step_down * splat(_f32(pixel_y));
    return normalize3(pixel_center - origin);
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

/// Pure sky background (no ground plane) for outdoor mesh scenes such as the
/// crack-stress displaced grid, so any missed crack lets bright sky shine through.
fn outdoorSkyColor(dir: Vec, sun_dir: Vec) Vec {
    const sky_elevation: f32 = clamp01(dir[1] * 0.5 + 0.5);
    const zenith_color: Vec = vec(0.12, 0.34, 0.78);
    const horizon_color: Vec = vec(0.78, 0.90, 1.00);
    const sky_color: Vec = lerp(horizon_color, zenith_color, sky_elevation);
    const sun_alignment: f32 = clamp01(dot3(dir, normalize3(sun_dir)));
    const sun_glow: f32 = pow(sun_alignment, 96.0) * 1.2 + pow(sun_alignment, 512.0) * 5.0;
    return sky_color + vec(1.0, 0.94, 0.80) * splat(sun_glow);
}

/// Iterative, zero-recursion, zero-`break`/zero-`continue` GPU `BVH2` traversal
/// specialized at `comptime` on `query_kind`, `mode`, and `cull`.
///
/// Uses the exact same pure-`f32` slab and triangle intersectors from `bvh.zig`
/// as the CPU oracle:
///   - Structured single-loop state machine (`while (keep_traversing)`) keeps
///     `spv2wgsl` output flat and avoids merge-ladder control flow.
///   - For `.closest`, pushes the farther child first so the nearer child pops
///     next (LIFO) and prunes deferred entries whenever `entry_dist > ray.t_far`.
///   - For `.occluded` (shadow rays), skips sorting and terminates on first hit.
pub fn traceBvh2Gpu(
    comptime query_kind: bvh.QueryKind,
    comptime mode: bvh.RobustMode,
    comptime cull: bvh.BackfaceCull,
    root_idx: u32,
    node_count: u32,
    ray_in: bvh.TraceRay,
) GpuHit {
    var result: GpuHit = .{};
    if (node_count == 0) {
        return result;
    }

    var ray: bvh.TraceRay = ray_in;
    const trav: bvh.TravRay = .init(ray);

    var stack_node: [bvh.trace_stack_capacity]u32 = undefined;
    var stack_dist: [bvh.trace_stack_capacity]f32 = undefined;
    var stack_top: u32 = 0;

    // Quick root slab test before entering the traversal loop.
    const root_node: bvh.Bvh2Node = loadBvh2Node(root_idx);
    if (bvh.intersectSlab(mode, trav, root_node.bounds(), ray.t_near, ray.t_far)) |root_enter| {
        stack_node[0] = root_idx;
        stack_dist[0] = root_enter;
        stack_top = 1;
    } else {
        result.node_steps = 1;
        return result;
    }

    var keep_traversing: bool = stack_top > 0;
    while (keep_traversing) {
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
                        result.geom_normal = tri_hit.geom_normal;
                        result.tri_index = tri_idx;
                        if (comptime query_kind == .occluded) {
                            stack_top = 0;
                            stop_leaf = true;
                        } else {
                            ray.t_far = tri_hit.t;
                        }
                    }
                    leaf_offset += 1;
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

        keep_traversing = stack_top > 0;
    }

    return result;
}

/// Iterative, zero-recursion, zero-`break`/zero-`continue` GPU `QBVH8` traversal
/// specialized at `comptime` on `query_kind`, `mode`, and `cull`.
///
/// Uses one unified 64-entry stack holding both internal `QBVH8` node indices
/// and encoded leaf ranges (`bit 31 = 1 | prim_count << 28 | first_prim`):
///   - Decodes each child's 8-bit conservative AABB via `bvh.Qbvh8Node.slotBounds`
///     (non-FMA `origin + f32(q) * scale`, bit-identical to CPU quantization checks).
///   - For `.closest`, insertion-sorts hit children descending by `t_enter` so the
///     nearest child sits on top of the LIFO stack and deferred entries prune against
///     tightened `ray.t_far`.
///   - For `.occluded` (shadow rays), tests hit leaves immediately and pushes hit
///     internal children in reverse slot order so slot 0 (the densest subtree from
///     descending primitive-count sorting) pops first.
pub fn traceQbvh8Gpu(
    comptime query_kind: bvh.QueryKind,
    comptime mode: bvh.RobustMode,
    comptime cull: bvh.BackfaceCull,
    root_idx: u32,
    node_count: u32,
    ray_in: bvh.TraceRay,
) GpuHit {
    var result: GpuHit = .{};
    if (node_count == 0) {
        return result;
    }

    var ray: bvh.TraceRay = ray_in;
    const trav: bvh.TravRay = .init(ray);

    var stack_entry: [bvh.trace_stack_capacity]u32 = undefined;
    var stack_dist: [bvh.trace_stack_capacity]f32 = undefined;
    var stack_top: u32 = 1;
    stack_entry[0] = root_idx;
    stack_dist[0] = ray.t_near;

    var keep_traversing: bool = true;
    while (keep_traversing) {
        stack_top -= 1;
        const entry: u32 = stack_entry[stack_top];
        const entry_dist: f32 = stack_dist[stack_top];
        const still_closer: bool = if (comptime query_kind == .occluded)
            true
        else
            entry_dist <= ray.t_far;

        if (still_closer) {
            if ((entry & bvh.qbvh8_stack_leaf_bit) != 0) {
                const first_prim: u32 = entry & bvh.qbvh8_stack_prim_mask;
                const prim_count: u32 = (entry >> 28) & 0x7;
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
                        result.geom_normal = tri_hit.geom_normal;
                        result.tri_index = tri_idx;
                        if (comptime query_kind == .occluded) {
                            stack_top = 0;
                            stop_leaf = true;
                        } else {
                            ray.t_far = tri_hit.t;
                        }
                    }
                    leaf_offset += 1;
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
                                const first_prim: u32 = node.tri_base_idx + bvh.qbvh8LeafPrimOffset(meta);
                                const prim_count: u32 = bvh.qbvh8LeafPrimCount(meta);
                                if (comptime query_kind == .occluded) {
                                    var offset: u32 = 0;
                                    while (offset < prim_count and !stop_node) {
                                        result.tri_tests += 1;
                                        const tri_idx: u32 = first_prim + offset;
                                        const verts: bvh.TriVerts = loadTriVerts(tri_idx);
                                        if (bvh.intersectTriangle(mode, cull, ray, trav.woop, verts)) |tri_hit| {
                                            result.hit = true;
                                            result.t = tri_hit.t;
                                            result.u = tri_hit.u;
                                            result.v = tri_hit.v;
                                            result.geom_normal = tri_hit.geom_normal;
                                            result.tri_index = tri_idx;
                                            stack_top = 0;
                                            hit_count = 0;
                                            stop_node = true;
                                        }
                                        offset += 1;
                                    }
                                } else {
                                    hit_entries[hit_count] = bvh.packQbvh8LeafStackEntry(first_prim, prim_count);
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

        keep_traversing = stack_top > 0;
    }

    return result;
}

inline fn traceRayFormat(
    comptime node_format: bvh.NodeFormat,
    comptime query_kind: bvh.QueryKind,
    comptime mode: bvh.RobustMode,
    comptime cull: bvh.BackfaceCull,
    p: Params,
    ray: bvh.TraceRay,
) GpuHit {
    return switch (node_format) {
        .bvh2 => traceBvh2Gpu(query_kind, mode, cull, p.tlas_root, p.node_count, ray),
        .qbvh8 => traceQbvh8Gpu(query_kind, mode, cull, p.tlas_root, p.node_count, ray),
    };
}

/// Runtime A/B dispatch wrapper around `traceBvh2Gpu` and `traceQbvh8Gpu`: picks
/// the `comptime`-specialized loop once per ray so inner node/triangle loops contain
/// zero runtime branches on `node_format`, `robust_mode`, or `use_backface_cull`.
inline fn dispatchTrace(
    comptime node_format: bvh.NodeFormat,
    comptime query_kind: bvh.QueryKind,
    p: Params,
    ray: bvh.TraceRay,
) GpuHit {
    // Shadow rays always test both sides so thin single-sided walls cast shadows.
    const cull_back: bool = (comptime query_kind == .closest) and (p.use_backface_cull != 0);
    if (cull_back) {
        return switch (p.robust_mode) {
            0 => traceRayFormat(node_format, query_kind, .fast_moeller, .cull_back, p, ray),
            2 => traceRayFormat(node_format, query_kind, .robust_woop, .cull_back, p, ray),
            else => traceRayFormat(node_format, query_kind, .robust_pluecker, .cull_back, p, ray),
        };
    }
    return switch (p.robust_mode) {
        0 => traceRayFormat(node_format, query_kind, .fast_moeller, .none, p, ray),
        2 => traceRayFormat(node_format, query_kind, .robust_woop, .none, p, ray),
        else => traceRayFormat(node_format, query_kind, .robust_pluecker, .none, p, ray),
    };
}

/// Guard `raw_radiance` against `NaN`, `Inf`, and negative values and accumulate
/// into `b_accum[pixel_index]` (tracking per-pixel sample count in `.w`).
inline fn accumulatePixel(p: Params, pixel_index: u32, raw_radiance: Vec) void {
    const r_ok: bool = isValidRadianceChannel(raw_radiance[0]);
    const g_ok: bool = isValidRadianceChannel(raw_radiance[1]);
    const b_ok: bool = isValidRadianceChannel(raw_radiance[2]);
    const sample_r: f32 = if (r_ok) raw_radiance[0] else 0.0;
    const sample_g: f32 = if (g_ok) raw_radiance[1] else 0.0;
    const sample_b: f32 = if (b_ok) raw_radiance[2] else 0.0;
    if (!r_ok or !g_ok or !b_ok) {
        _ = k.atomicAdd(b_stats, stat_nan_guards, 1);
    }

    const is_first_sample: bool = p.sample_count <= 1;
    if (is_first_sample) {
        b_accum[pixel_index] = vec4(sample_r, sample_g, sample_b, 1.0);
    } else {
        const previous: Vec = b_accum[pixel_index];
        b_accum[pixel_index] = vec4(
            previous[0] + sample_r,
            previous[1] + sample_g,
            previous[2] + sample_b,
            previous[3] + 1.0,
        );
    }
}

/// Diagnostic kernel: trace one primary ray per pixel in the active tile and
/// accumulate analytic sky + floor checkerboard radiance into `b_accum`.
pub fn renderTestPattern(c: k.Ctx(@This())) void {
    const p: Params = c.params;
    const tile_pixel_count: u32 = p.tile_width * p.tile_height;
    if (c.id >= tile_pixel_count) {
        return;
    }

    const local_x: u32 = c.id % p.tile_width;
    const local_y: u32 = c.id / p.tile_width;
    const pixel_x: u32 = p.tile_x + local_x;
    const pixel_y: u32 = p.tile_y + local_y;
    const in_bounds: bool = pixel_x < p.width and pixel_y < p.height;
    if (!in_bounds) {
        return;
    }

    const origin: Vec = vec(p.cam_origin_x, p.cam_origin_y, p.cam_origin_z);
    const dir: Vec = pixelRayDirection(p, pixel_x, pixel_y);
    const sun_dir: Vec = vec(p.sun_dir_x, p.sun_dir_y, p.sun_dir_z);
    const radiance: Vec = skyAndFloorColor(origin, dir, sun_dir);

    const pixel_index: u32 = pixel_y * p.width + pixel_x;
    accumulatePixel(p, pixel_index, radiance);
    _ = k.atomicAdd(b_stats, stat_rays, 1);
}

/// Shared primary-ray + hard-shadow shading and diagnostic visualization pipeline
/// instantiated at `comptime` for `.bvh2` (`renderBvh2`) and `.qbvh8` (`renderQbvh8`).
/// Keeping each BVH format in its own shader entry avoids codegen duplication in Zig
/// while halving per-pipeline WGSL size and GPU register pressure.
inline fn shadeAndAccumulate(
    comptime node_format: bvh.NodeFormat,
    p: Params,
    thread_id: u32,
) void {
    const tile_pixel_count: u32 = p.tile_width * p.tile_height;
    if (thread_id >= tile_pixel_count) {
        return;
    }

    const local_x: u32 = thread_id % p.tile_width;
    const local_y: u32 = thread_id / p.tile_width;
    const pixel_x: u32 = p.tile_x + local_x;
    const pixel_y: u32 = p.tile_y + local_y;
    const in_bounds: bool = pixel_x < p.width and pixel_y < p.height;
    if (!in_bounds) {
        return;
    }

    const origin: Vec = vec(p.cam_origin_x, p.cam_origin_y, p.cam_origin_z);
    const dir: Vec = pixelRayDirection(p, pixel_x, pixel_y);
    const sun_dir: Vec = vec(p.sun_dir_x, p.sun_dir_y, p.sun_dir_z);
    const primary_ray: bvh.TraceRay = .{
        .origin = origin,
        .dir = dir,
        .t_near = 1.0e-4,
        .t_far = 1.0e5,
    };

    const hit: GpuHit = dispatchTrace(node_format, .closest, p, primary_ray);

    _ = k.atomicAdd(b_stats, stat_rays, 1);
    _ = k.atomicAdd(b_stats, stat_node_steps, hit.node_steps);
    _ = k.atomicAdd(b_stats, stat_tri_tests, hit.tri_tests);
    if (hit.stack_overflows > 0) {
        _ = k.atomicAdd(b_stats, stat_stack_overflows, hit.stack_overflows);
    }

    var radiance: Vec = vec(0.0, 0.0, 0.0);

    if (p.debug_view == debug_node_heatmap) {
        const denom: f32 = @max(p.heatmap_scale, 1.0);
        radiance = heatmapColor(_f32(hit.node_steps) / denom);
    } else if (p.debug_view == debug_tri_heatmap) {
        const denom: f32 = @max(p.heatmap_scale * 0.5, 1.0);
        radiance = heatmapColor(_f32(hit.tri_tests) / denom);
    } else if (!hit.hit) {
        if (p.debug_view == debug_shaded) {
            radiance = if (p.light_kind == light_indoor_point)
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
        const material_id: u32 = packed_ids & 0xFFFF;

        var shading_normal: Vec = normalize3(hit.geom_normal);
        if (dot3(shading_normal, dir) > 0.0) {
            shading_normal = -shading_normal;
        }

        if (p.debug_view == debug_normal) {
            radiance = shading_normal * splat(0.5) + splat(0.5);
        } else if (p.debug_view == debug_barycentric) {
            const bary_w: f32 = clamp01(1.0 - hit.u - hit.v);
            radiance = vec(bary_w, hit.u, hit.v);
        } else if (p.debug_view == debug_depth) {
            const depth_shade: f32 = 1.0 / (1.0 + hit.t * 0.22);
            radiance = vec(depth_shade, depth_shade, depth_shade);
        } else if (p.debug_view == debug_prim_id) {
            radiance = primIdColor(prim_id);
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

                if (p.light_kind == light_indoor_point) {
                    const light_pos: Vec = vec(p.light_pos_x, p.light_pos_y, p.light_pos_z);
                    const to_light: Vec = light_pos - shadow_origin;
                    const dist_sq: f32 = dot3(to_light, to_light);
                    const light_dist: f32 = sqrt(@max(dist_sq, 1.0e-8));
                    light_dir = to_light * splat(1.0 / light_dist);
                    shadow_t_far = @max(light_dist - 0.025, 1.0e-4);
                    const inv_pi: f32 = 0.31830989;
                    direct_scale = (p.light_intensity / (dist_sq + 0.35)) * inv_pi;
                    direct_tint = vec(1.0, 0.95, 0.86);
                    ambient_light = splat(0.14 * (0.65 + 0.35 * shading_normal[1]));
                }

                const n_dot_l: f32 = @max(dot3(shading_normal, light_dir), 0.0);
                var lit: f32 = 1.0;
                if (p.enable_shadows != 0 and n_dot_l > 0.0) {
                    const shadow_ray: bvh.TraceRay = .{
                        .origin = shadow_origin,
                        .dir = light_dir,
                        .t_near = 1.0e-4,
                        .t_far = shadow_t_far,
                    };
                    const shadow_hit: GpuHit = dispatchTrace(node_format, .occluded, p, shadow_ray);
                    _ = k.atomicAdd(b_stats, stat_shadow_rays, 1);
                    _ = k.atomicAdd(b_stats, stat_node_steps, shadow_hit.node_steps);
                    _ = k.atomicAdd(b_stats, stat_tri_tests, shadow_hit.tri_tests);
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

    const pixel_index: u32 = pixel_y * p.width + pixel_x;
    accumulatePixel(p, pixel_index, radiance);
}

/// GPU compute ray-tracing kernel for 32-byte binary `BVH2` trees.
pub fn renderBvh2(c: k.Ctx(@This())) void {
    shadeAndAccumulate(.bvh2, c.params, c.id);
}

/// GPU compute ray-tracing kernel for 96-byte 8-wide quantized `QBVH8` trees.
pub fn renderQbvh8(c: k.Ctx(@This())) void {
    shadeAndAccumulate(.qbvh8, c.params, c.id);
}

/// Divide each pixel's accumulated HDR radiance by its own sample count
/// (`b_accum[pixel].w`), apply exposure and ACES filmic tonemapping, and write
/// sRGB-encoded packed RGBA8 `u32` pixels into `b_display`.
/// Using per-pixel `.w` instead of a global `sample_count` ensures tile-chunked
/// progressive rendering never flickers between updated and pending tiles.
pub fn tonemapDisplay(c: k.Ctx(@This())) void {
    const p: Params = c.params;
    const tile_pixel_count: u32 = p.tile_width * p.tile_height;
    if (c.id >= tile_pixel_count) {
        return;
    }

    const local_x: u32 = c.id % p.tile_width;
    const local_y: u32 = c.id / p.tile_width;
    const pixel_x: u32 = p.tile_x + local_x;
    const pixel_y: u32 = p.tile_y + local_y;
    const in_bounds: bool = pixel_x < p.width and pixel_y < p.height;
    if (!in_bounds) {
        return;
    }

    const pixel_index: u32 = pixel_y * p.width + pixel_x;
    const accum_sum: Vec = b_accum[pixel_index];
    const pixel_samples: f32 = @max(accum_sum[3], 1.0);
    const scale: f32 = p.exposure / pixel_samples;
    const exposed_hdr: Vec = vec(
        accum_sum[0] * scale,
        accum_sum[1] * scale,
        accum_sum[2] * scale,
    );
    const tonemapped_ldr: Vec = acesFilmic(exposed_hdr);
    b_display[pixel_index] = packRgba8(tonemapped_ldr);
}

/// Every kernel entry exported by this module (consumed by both `installKernels`
/// and the host's comptime `@embedFile` table in `zimr_raytracer_v2.zig`).
pub const kernels = [_][:0]const u8{
    "renderTestPattern",
    "renderBvh2",
    "renderQbvh8",
    "tonemapDisplay",
};

comptime {
    k.installKernels(@This());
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
                const gpu_hit: GpuHit = traceBvh2Gpu(.closest, mode, .none, 0, node_count, ray);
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
    };
    const total_pixels: u32 = w * h;
    var pid: u32 = 0;
    while (pid < total_pixels) : (pid += 1) {
        renderBvh2(.{ .id = pid, .params = run_params });
        tonemapDisplay(.{ .id = pid, .params = run_params });
    }
    try expectEqual(total_pixels, g.B.stats[stat_rays]);
    try expect(g.B.stats[stat_hits] > 100);
    try expect(g.B.stats[stat_shadow_rays] > 80);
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
    };
    var bvh2_pixels: [w * h]u32 = undefined;
    var pid: u32 = 0;
    while (pid < total_pixels) : (pid += 1) {
        renderBvh2(.{ .id = pid, .params = bvh2_params });
        tonemapDisplay(.{ .id = pid, .params = bvh2_params });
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
                const gpu_hit: GpuHit = traceQbvh8Gpu(.closest, mode, .none, 0, qbvh_node_count, ray);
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
    pid = 0;
    while (pid < total_pixels) : (pid += 1) {
        renderQbvh8(.{ .id = pid, .params = qbvh_params });
        tonemapDisplay(.{ .id = pid, .params = qbvh_params });
        try expectEqual(bvh2_pixels[pid], g.B.display[pid]);
    }
    try expectEqual(total_pixels, g.B.stats[stat_rays]);
    try expectEqual(@as(u32, 0), g.B.stats[stat_stack_overflows]);
    try expectEqual(@as(u32, 0), g.B.stats[stat_nan_guards]);
}
