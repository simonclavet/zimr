//! examples/zimr_raytracer_v2/bvh.zig - Pure-Zig Embree-class BVH builder,
//! watertight ray-triangle intersectors, and independent brute-force oracle.
//! Algorithms adapted from Intel Embree (Apache-2.0, Copyright Intel Corporation);
//! see `LICENSE` at the repository root for full third-party attribution.
//!
//! Single source of truth shared directly between CPU builders/oracles and
//! `rt_kernels.zig` (Vulkan SPIR-V + WebGPU WGSL + CPU twin): every core
//! intersection function uses pure `f32` arithmetic (zero `f64`, zero FMA) so
//! CPU and GPU execute the exact same watertight math.
//!
//! Flat, data-oriented, zero external dependencies. Reads top-to-bottom:
//!   1. Constants, Axis, Bounds3, Geometry IR, Ray, Hit, and 32-byte Bvh2Node
//!   2. Watertight Ray-Box & Ray-Triangle Math (fast/robust slab, Moller,
//!      Modified Pluecker + stableTriangleNormal, pure-f32 Dekker Woop shear)
//!   3. Brute-Force Reference Oracle (independent ground truth)
//!   4. Adaptive 32-Bin SAH BVH2 Builder (Embree MEDIUM)
//!   5. Iterative comptime-Specialized BVH2 & 8-Wide Quantized QBVH8 Traversal
//!   6. Procedural Diagnostic Meshes (Displaced Grid & Cornell Box)
//!   7. Unit Tests & Independent Oracle Checks

const std = @import("std");
const zm = @import("zm");

const Allocator = std.mem.Allocator;
const ArenaAllocator = std.heap.ArenaAllocator;
const ArrayList = std.ArrayList;
const Random = std.Random;
const DefaultPrng = Random.DefaultPrng;
const zeroes = std.mem.zeroes;

const Vec = zm.Vec;
const assert = zm.assert;
const clamp = zm.clamp;
const copysign = zm.copysign;
const cross = zm.cross;
const dot3 = zm.dot3;
const floatEps = zm.floatEps;
const floatMin = zm.floatMin;
const inf = zm.inf;
const max = zm.max;
const maxInt = zm.maxInt;
const min = zm.min;
const morton3D = zm.morton3D;
const normalize3 = zm.normalize3;
const splat = zm.splat;
const sqrt = zm.sqrt;
const vec = zm.vec;
const _f32 = zm._f32;
const _u32 = zm._u32;
const _i32 = zm._i32;
const _u8 = zm._u8;

const expect = std.testing.expect;
const expectApproxEqAbs = std.testing.expectApproxEqAbs;
const expectEqual = std.testing.expectEqual;
const testing_allocator = std.testing.allocator;

// ============================================================================
// 1. Constants, Axis, Bounds3, Geometry IR, Ray, Hit, and 32-byte Bvh2Node
// ============================================================================

/// IEEE-754 single-precision machine epsilon (`2^-23`, Embree `float(ulp)`).
pub const f32_ulp: f32 = floatEps(f32);

/// Smallest positive normal IEEE-754 single-precision float (`FLT_MIN`).
pub const f32_min_normal: f32 = floatMin(f32);

/// Minimum non-zero magnitude allowed before taking a reciprocal `1 / d`, so
/// near-zero ray directions never overflow `f32` (Embree `min_rcp_input`).
pub const min_rcp_input: f32 = 1.0e-18;

/// Maximum BVH depth per single-level tree (matches Embree `maxBuildDepth = 32`).
/// Keeping each BLAS/TLAS at depth <= 32 guarantees two-level TLAS + BLAS
/// traversal fits inside the 64-entry GPU stack with zero overflows.
pub const max_build_depth: u32 = 32;

/// Fixed iterative traversal stack capacity shared by CPU and GPU kernels.
pub const trace_stack_capacity: usize = 64;

/// Maximum number of SAH object bins per axis (Embree `NUM_OBJECT_BINS = 32`).
pub const max_object_bins: usize = 32;

/// Number of uniform spatial split bins per axis in `HIGH` build quality (Embree `NUM_SPATIAL_BINS = 16`).
pub const spatial_bin_count: usize = 16;

/// Minimum child-overlap half-area (absolute and relative to parent) before
/// `HIGH` quality evaluates triangle-clipping spatial splits (Embree defaults).
pub const spatial_overlap_min_area: f32 = 5.0e-6;
pub const spatial_overlap_ratio: f32 = 0.1;

/// Spatial split must beat the best object split by at least 1% SAH to justify reference duplication.
pub const spatial_sah_gain: f32 = 0.99;

/// Maximum presplit fragments created for a single giant diagonal triangle in `HIGH` mode.
pub const max_presplits_per_tri: u32 = 32;

/// Minimum centroid span along an axis required to bin primitives safely
/// without overflowing `bin_scale = 0.99 * num_bins / extent`.
pub const min_centroid_extent: f32 = 1.0e-20;

/// Default leaf primitive threshold for BVH2 & QBVH8 (Embree uses 4 for triangles).
pub const default_leaf_size: u32 = 4;

/// Sentinel invalid primitive or instance index.
pub const invalid_id: u32 = maxInt(u32);

/// GPU storage stride constants (in 32-bit words), imported directly by
/// `rt_kernels.zig` so host packers and GPU shaders can never drift apart.
pub const bvh2_node_words: u32 = 8;
pub const qbvh8_node_words: u32 = 24;
pub const qbvh8_branching: usize = 8;
pub const tri_vertex_words: u32 = 9;
pub const tri_meta_words: u32 = 2;

/// Bitmask for `Bvh2Node.prim_count_and_flags`: bits [0..29] hold primitive count.
pub const bvh2_prim_count_mask: u32 = 0x3FFF_FFFF;

/// Bit [30] of `Bvh2Node.prim_count_and_flags`: marks a TLAS instance leaf.
pub const bvh2_tlas_leaf_bit: u32 = 1 << 30;

/// `Qbvh8Node` slot metadata encoding (CWBVH / Ylitie 2017):
///   - `0x00`: empty slot
///   - `0x18..0x1F`: internal child at `child_base_idx + (meta & 0x07)`
///   - `(meta >> 5) > 0`: leaf with `count = meta >> 5` (1..7) at `tri_base_idx + (meta & 0x1F)`
pub const qbvh8_meta_empty: u8 = 0x00;
pub const qbvh8_meta_internal_base: u8 = 0x18;
pub const qbvh8_meta_internal_mask: u8 = 0xF8;

/// Stack entry encoding for `QBVH8` traversal: bit 31 distinguishes a leaf
/// (`1 | (prim_count << 28) | first_prim`) from an internal `QBVH8` node index.
pub const qbvh8_stack_leaf_bit: u32 = 1 << 31;
pub const qbvh8_stack_prim_mask: u32 = 0x0FFF_FFFF;

/// GPU BVH node format selectable at runtime for A/B comparison.
pub const NodeFormat = enum(u32) {
    /// 32-byte (8 x u32) binary BVH baseline.
    bvh2 = 0,
    /// 96-byte (24 x u32) conservative 8-bit quantized 8-wide BVH (Embree-style).
    qbvh8 = 1,
};

/// Embree-style BVH build quality presets trading build speed for traversal quality.
pub const BuildQuality = enum(u32) {
    /// Fast 10-bit Morton LBVH + 4-pass 8-bit radix sort + bottom-up SAH tree rotations.
    low = 0,
    /// Adaptive 32-bin object SAH (`min(32, floor(4 + 0.05 * N))`). Default balanced builder.
    medium = 1,
    /// Binned object SAH + 16-bin triangle-clipping spatial splits (1.2x budget) + Morton presplits.
    high = 2,
};

/// Cartesian 3D coordinate axis (`0 = X, 1 = Y, 2 = Z`).
/// A 3-value enum eliminates dummy 4th-lane switch arms and makes cyclic axis
/// permutations in Woop shear and SAH binning self-documenting.
pub const Axis = enum(u2) {
    x = 0,
    y = 1,
    z = 2,

    pub const all: [3]Axis = .{ .x, .y, .z };

    /// Next axis in right-handed cyclic order: `x -> y -> z -> x`.
    pub inline fn next(self: Axis) Axis {
        return switch (self) {
            .x => .y,
            .y => .z,
            .z => .x,
        };
    }

    /// Read this axis coordinate from a 3D `Vec`.
    pub inline fn get(self: Axis, v: Vec) f32 {
        return switch (self) {
            .x => v[0],
            .y => v[1],
            .z => v[2],
        };
    }

    /// Return a copy of `v` with this axis coordinate replaced by `value`.
    pub inline fn set(self: Axis, v: Vec, value: f32) Vec {
        return switch (self) {
            .x => vec(value, v[1], v[2]),
            .y => vec(v[0], value, v[2]),
            .z => vec(v[0], v[1], value),
        };
    }
};

/// Ray query mode: `.closest` finds the nearest intersection along the ray;
/// `.occluded` returns immediately on the first hit (for shadow rays) without
/// sorting children or finalizing shading attributes.
pub const QueryKind = enum {
    closest,
    occluded,
};

/// Triangle intersection and AABB slab robustness mode.
/// Specialized at `comptime` inside hot loops and exposed as a runtime A/B toggle.
pub const RobustMode = enum(u32) {
    /// Deferred-division Moller-Trumbore + fast `bound * inv_dir - origin * inv_dir` slab.
    /// Fast educational baseline, NOT watertight on shared triangle edges.
    fast_moeller = 0,
    /// Embree Modified Pluecker (`ulp * |volume_sum|` + `stableTriangleNormal`) +
    /// non-FMA `(1 +/- 3*ulp)` robust slab. Default production mode.
    robust_pluecker = 1,
    /// Woop (2013) watertight shear with pure-f32 Dekker tie-break + robust slab.
    /// Amortizes axis permutation + shear across every triangle tested by one ray.
    robust_woop = 2,
};

/// Backface culling policy for ray-triangle tests.
pub const BackfaceCull = enum {
    none,
    cull_back,
};

/// Axis-aligned bounding box stored as two 4-lane `Vec` endpoints (xyz used, w = 0).
pub const Bounds3 = struct {
    lower: Vec,
    upper: Vec,

    /// Identity element for `merge`/`extend`: inverted infinities so any real
    /// point or box immediately collapses it to tight finite bounds.
    pub const empty: Bounds3 = .{
        .lower = vec(inf(f32), inf(f32), inf(f32)),
        .upper = vec(-inf(f32), -inf(f32), -inf(f32)),
    };

    /// Build a tight AABB enclosing triangle `(v0, v1, v2)`.
    pub fn fromTriangle(v0: Vec, v1: Vec, v2: Vec) Bounds3 {
        return .{
            .lower = min(v0, min(v1, v2)),
            .upper = max(v0, max(v1, v2)),
        };
    }

    /// Return `true` if any axis is inverted (`lower > upper`).
    pub fn isEmpty(self: Bounds3) bool {
        return self.lower[0] > self.upper[0] or
            self.lower[1] > self.upper[1] or
            self.lower[2] > self.upper[2];
    }

    /// Return the smallest box enclosing both `a` and `b`.
    pub fn merge(a: Bounds3, b: Bounds3) Bounds3 {
        return .{
            .lower = min(a.lower, b.lower),
            .upper = max(a.upper, b.upper),
        };
    }

    /// Expand this box in place to enclose `other`.
    pub fn extend(self: *Bounds3, other: Bounds3) void {
        self.lower = min(self.lower, other.lower);
        self.upper = max(self.upper, other.upper);
    }

    /// Expand this box in place to enclose point `point`.
    pub fn extendPoint(self: *Bounds3, point: Vec) void {
        self.lower = min(self.lower, point);
        self.upper = max(self.upper, point);
    }

    /// Twice the box centroid (`lower + upper`). Avoids multiplying by `0.5`
    /// during SAH binning while preserving every relative ordering (Embree `center2`).
    pub fn center2(self: Bounds3) Vec {
        return self.lower + self.upper;
    }

    /// Box diagonal `upper - lower` (clamped to `>= 0` on empty boxes).
    pub fn diagonal(self: Bounds3) Vec {
        return max(self.upper - self.lower, splat(0.0));
    }

    /// Half surface area `dx*(dy + dz) + dy*dz` (Embree `halfArea`).
    /// Proportional to surface area without the redundant `* 2` factor in SAH.
    pub fn halfArea(self: Bounds3) f32 {
        if (self.isEmpty()) {
            return 0.0;
        }
        const extents: Vec = self.upper - self.lower;
        return extents[0] * (extents[1] + extents[2]) + extents[1] * extents[2];
    }

    /// Return the intersection of boxes `a` and `b` (may be empty if disjoint).
    pub fn intersect(a: Bounds3, b: Bounds3) Bounds3 {
        return .{
            .lower = max(a.lower, b.lower),
            .upper = min(a.upper, b.upper),
        };
    }

    /// Return the axis along which this box has the largest extent.
    pub fn longestAxis(self: Bounds3) Axis {
        const d: Vec = self.diagonal();
        if (d[0] >= d[1] and d[0] >= d[2]) {
            return .x;
        }
        if (d[1] >= d[2]) {
            return .y;
        }
        return .z;
    }

    /// Full surface area `2 * halfArea`.
    pub fn surfaceArea(self: Bounds3) f32 {
        return 2.0 * self.halfArea();
    }
};

/// Raw triangle vertices `(v0, v1, v2)` consumed by every ray-triangle intersector.
/// Separating vertex positions from shading metadata lets GPU kernels load only
/// `Buffers.prims` during traversal and defer reading `Buffers.prim_meta` until hit.
pub const TriVerts = struct {
    v0: Vec,
    v1: Vec,
    v2: Vec,
};

/// Single triangle in the CPU scene intermediate representation: raw vertices for
/// watertight Pluecker/Woop intersection plus metadata for shading and oracles.
pub const Triangle = struct {
    v0: Vec,
    v1: Vec,
    v2: Vec,
    geom_id: u32 = 0,
    prim_id: u32 = 0,
    material_id: u32 = 0,
    flags: u32 = 0,

    pub inline fn verts(self: Triangle) TriVerts {
        return .{ .v0 = self.v0, .v1 = self.v1, .v2 = self.v2 };
    }

    pub fn bounds(self: Triangle) Bounds3 {
        return Bounds3.fromTriangle(self.v0, self.v1, self.v2);
    }
};

/// Single ray `P(t) = origin + t * dir` restricted to `[t_near, t_far]`.
/// `t_near` must be `>= 0.0` for robust slab distance clamping to hold.
pub const TraceRay = struct {
    origin: Vec,
    dir: Vec,
    t_near: f32 = 0.0,
    t_far: f32 = inf(f32),
};

/// Raw triangle intersection result before attaching primitive metadata.
pub const TriHit = struct {
    /// Parametric distance along the ray (`P = origin + t * dir`).
    t: f32,
    /// Barycentric weight of `v1` (`P = (1 - u - v)*v0 + u*v1 + v*v2`).
    u: f32,
    /// Barycentric weight of `v2`.
    v: f32,
    /// Unnormalized geometric normal pointing along `(v1 - v0) x (v2 - v0)`.
    geom_normal: Vec,
};

/// Full ray-scene intersection record returned by CPU traversal and oracle.
pub const Hit = struct {
    t: f32,
    u: f32,
    v: f32,
    geom_normal: Vec,
    prim_index: u32,
    geom_id: u32,
    prim_id: u32,
    material_id: u32,
};

/// Per-ray traversal counters for diagnostics, heatmaps, and quality verification.
pub const TraceStats = struct {
    node_steps: u32 = 0,
    tri_tests: u32 = 0,
    stack_overflows: u32 = 0,
};

/// Clamp near-zero direction components to `+/-min_rcp_input` (preserving the
/// sign of tiny negative inputs so the ray's octant never flips; exact `0.0`
/// maps to `+min_rcp_input`). Guarantees `1 / zeroFix(dir)` never overflows `f32`.
pub fn zeroFix(dir: Vec) Vec {
    const safe_x: f32 = if (@abs(dir[0]) < min_rcp_input) copysign(min_rcp_input, dir[0]) else dir[0];
    const safe_y: f32 = if (@abs(dir[1]) < min_rcp_input) copysign(min_rcp_input, dir[1]) else dir[1];
    const safe_z: f32 = if (@abs(dir[2]) < min_rcp_input) copysign(min_rcp_input, dir[2]) else dir[2];
    return vec(safe_x, safe_y, safe_z);
}

/// Safe per-axis reciprocal `1 / zeroFix(dir)` (Embree `rcp_safe`).
pub fn rcpSafe(dir: Vec) Vec {
    const safe_dir: Vec = zeroFix(dir);
    return vec(1.0 / safe_dir[0], 1.0 / safe_dir[1], 1.0 / safe_dir[2]);
}

/// Precomputed Woop, Benthin & Wald (2013) coordinate permutation and shear matrix
/// for one ray. Computed once before traversal, then reused across every triangle
/// tested by that ray so the 3D ray-triangle test reduces to 2D edge tests around
/// the origin in sheared ray space (`dir -> (0, 0, 1)`).
pub const WoopPrecalc = struct {
    /// First minor axis in sheared 2D ray space (mapped to X).
    u_axis: Axis,
    /// Second minor axis in sheared 2D ray space (mapped to Y).
    v_axis: Axis,
    /// Dominant direction axis (`|dir[major_axis]| >= 1 / sqrt(3)`, mapped to Z).
    major_axis: Axis,
    /// Shear factor along `u_axis`: `dir[u_axis] / dir[major_axis]` (bounded in `[-1, 1]`).
    shear_u: f32,
    /// Shear factor along `v_axis`: `dir[v_axis] / dir[major_axis]` (bounded in `[-1, 1]`).
    shear_v: f32,
    /// Depth scale `1 / dir[major_axis]` mapping sheared Z directly to ray `t`.
    inv_major_dir: f32,

    /// Embree `WoopPrecalculations1` (`triangle_intersector_woop.h:61-72`):
    /// select the axis with largest `|dir|` so shear factors stay bounded in `[-1, 1]`,
    /// then swap `(u_axis, v_axis)` whenever `dir[major_axis] < 0` so the permuted
    /// frame stays right-handed and preserves front/back triangle winding.
    pub fn init(dir: Vec) WoopPrecalc {
        const abs_x: f32 = @abs(dir[0]);
        const abs_y: f32 = @abs(dir[1]);
        const abs_z: f32 = @abs(dir[2]);
        const major_axis: Axis = if (abs_x >= abs_y and abs_x >= abs_z)
            .x
        else if (abs_y >= abs_z)
            .y
        else
            .z;

        var u_axis: Axis = major_axis.next();
        var v_axis: Axis = u_axis.next();

        const raw_major_dir: f32 = major_axis.get(dir);
        const safe_major_dir: f32 = if (@abs(raw_major_dir) < min_rcp_input)
            copysign(min_rcp_input, raw_major_dir)
        else
            raw_major_dir;

        if (safe_major_dir < 0.0) {
            const swapped: Axis = u_axis;
            u_axis = v_axis;
            v_axis = swapped;
        }

        const inv_major_dir: f32 = 1.0 / safe_major_dir;
        return .{
            .u_axis = u_axis,
            .v_axis = v_axis,
            .major_axis = major_axis,
            .shear_u = u_axis.get(dir) * inv_major_dir,
            .shear_v = v_axis.get(dir) * inv_major_dir,
            .inv_major_dir = inv_major_dir,
        };
    }
};

/// Precomputed per-ray traversal state shared by fast slab, Embree `(1 +/- 3*ulp)`
/// robust slab, and Woop watertight shear (`kernels/bvh/node_intersector1.h:34-122`).
pub const TravRay = struct {
    origin: Vec,
    dir: Vec,
    /// `1 / zeroFix(dir)` for fast slab tests.
    inv_dir: Vec,
    /// Precomputed `-(origin * inv_dir)` for fast 1-MADD slab tests.
    neg_origin_times_inv_dir: Vec,
    /// `(1 - 3*ulp) * inv_dir`: pulls near-plane intersection distances inward.
    robust_inv_dir_near: Vec,
    /// `(1 + 3*ulp) * inv_dir`: pushes far-plane intersection distances outward.
    robust_inv_dir_far: Vec,
    woop: WoopPrecalc,

    pub fn init(ray: TraceRay) TravRay {
        const inv_dir: Vec = rcpSafe(ray.dir);
        // Three ULPs cover the worst-case rounding error of subtracting `origin`,
        // computing the reciprocal `1 / dir`, and multiplying the two together
        // (Ize 2013, "Robust BVH Ray Traversal").
        const near_scale: f32 = 1.0 - 3.0 * f32_ulp;
        const far_scale: f32 = 1.0 + 3.0 * f32_ulp;
        return .{
            .origin = ray.origin,
            .dir = ray.dir,
            .inv_dir = inv_dir,
            .neg_origin_times_inv_dir = -(ray.origin * inv_dir),
            .robust_inv_dir_near = inv_dir * splat(near_scale),
            .robust_inv_dir_far = inv_dir * splat(far_scale),
            .woop = WoopPrecalc.init(ray.dir),
        };
    }
};

/// Compact 32-byte (8 x `u32`, half a cache line) binary BVH node shared verbatim
/// by CPU builders and GPU compute traversal (P2 baseline).
/// - Internal nodes: `prim_count == 0`, `first_child_or_prim = left_child`, and
///   the right sibling always sits immediately at `left_child + 1`.
/// - Leaf nodes: `prim_count > 0`, `first_child_or_prim` indexes the first
///   triangle in the reordered primitive array (or instance array when TLAS bit set).
pub const Bvh2Node = extern struct {
    lower_x: f32,
    lower_y: f32,
    lower_z: f32,
    first_child_or_prim: u32,
    upper_x: f32,
    upper_y: f32,
    upper_z: f32,
    prim_count_and_flags: u32,

    pub fn packInternal(box: Bounds3, left_child: u32) Bvh2Node {
        return .{
            .lower_x = box.lower[0],
            .lower_y = box.lower[1],
            .lower_z = box.lower[2],
            .first_child_or_prim = left_child,
            .upper_x = box.upper[0],
            .upper_y = box.upper[1],
            .upper_z = box.upper[2],
            .prim_count_and_flags = 0,
        };
    }

    pub fn packLeaf(
        box: Bounds3,
        first_prim: u32,
        prim_count: u32,
        is_tlas: bool,
    ) Bvh2Node {
        assert(prim_count > 0 and prim_count <= bvh2_prim_count_mask, @src());
        const tlas_flag: u32 = if (is_tlas) bvh2_tlas_leaf_bit else 0;
        return .{
            .lower_x = box.lower[0],
            .lower_y = box.lower[1],
            .lower_z = box.lower[2],
            .first_child_or_prim = first_prim,
            .upper_x = box.upper[0],
            .upper_y = box.upper[1],
            .upper_z = box.upper[2],
            .prim_count_and_flags = (prim_count & bvh2_prim_count_mask) | tlas_flag,
        };
    }

    pub inline fn primCount(self: Bvh2Node) u32 {
        return self.prim_count_and_flags & bvh2_prim_count_mask;
    }

    pub inline fn isLeaf(self: Bvh2Node) bool {
        return self.primCount() > 0;
    }

    pub inline fn isTlasLeaf(self: Bvh2Node) bool {
        return (self.prim_count_and_flags & bvh2_tlas_leaf_bit) != 0;
    }

    pub inline fn bounds(self: Bvh2Node) Bounds3 {
        return .{
            .lower = vec(self.lower_x, self.lower_y, self.lower_z),
            .upper = vec(self.upper_x, self.upper_y, self.upper_z),
        };
    }

    /// Encode into 8 raw `u32` words matching `rt_kernels.Buffers.nodes`.
    pub fn toWords(self: Bvh2Node) [bvh2_node_words]u32 {
        return .{
            @bitCast(self.lower_x),
            @bitCast(self.lower_y),
            @bitCast(self.lower_z),
            self.first_child_or_prim,
            @bitCast(self.upper_x),
            @bitCast(self.upper_y),
            @bitCast(self.upper_z),
            self.prim_count_and_flags,
        };
    }

    /// Decode from 8 raw `u32` words stored in `rt_kernels.Buffers.nodes`.
    pub inline fn fromWords(words: [bvh2_node_words]u32) Bvh2Node {
        return .{
            .lower_x = @bitCast(words[0]),
            .lower_y = @bitCast(words[1]),
            .lower_z = @bitCast(words[2]),
            .first_child_or_prim = words[3],
            .upper_x = @bitCast(words[4]),
            .upper_y = @bitCast(words[5]),
            .upper_z = @bitCast(words[6]),
            .prim_count_and_flags = words[7],
        };
    }
};

comptime {
    if (@sizeOf(Bvh2Node) != bvh2_node_words * @sizeOf(u32)) {
        @compileError("Bvh2Node must be exactly 32 bytes (8 x u32) for GPU packing");
    }
}

/// Configuration for the Embree-style BVH builders (`LOW` / `MEDIUM` / `HIGH`).
pub const BuildConfig = struct {
    quality: BuildQuality = .medium,
    max_leaf_prims: u32 = default_leaf_size,
    trav_cost: f32 = 1.0,
    int_cost: f32 = 1.0,
    sah_block_size: u32 = 1,
    /// Global primitive-reference budget multiplier for `HIGH` spatial splits (Embree `1.2x`).
    spatial_budget_factor: f32 = 1.2,
};

/// Measured quality and memory footprint statistics for a built BVH.
pub const BuildStats = struct {
    tri_count: u32 = 0,
    node_count: u32 = 0,
    leaf_count: u32 = 0,
    max_depth: u32 = 0,
    avg_depth: f32 = 0.0,
    avg_leaf_prims: f32 = 0.0,
    max_leaf_prims: u32 = 0,
    sah_cost: f32 = 0.0,
    duplication_factor: f32 = 1.0,
    bvh_bytes: usize = 0,
};

/// Built binary BVH2 holding contiguous 32-byte nodes and leaf-ordered triangles.
pub const Bvh2 = struct {
    nodes: []Bvh2Node,
    prims: []Triangle,
    root_bounds: Bounds3,
    stats: BuildStats,

    pub fn deinit(self: *Bvh2, gpa: Allocator) void {
        gpa.free(self.nodes);
        gpa.free(self.prims);
        self.* = undefined;
    }

    /// Pack nodes, raw triangle vertices `(v0, v1, v2)`, and metadata into flat
    /// `u32` arrays matching `rt_kernels.Buffers` for GPU upload (used in P2).
    pub fn packGpuBuffers(
        self: *const Bvh2,
        out_node_words: []u32,
        out_prim_words: []u32,
        out_meta_words: []u32,
    ) void {
        const node_stride: usize = bvh2_node_words;
        const vert_stride: usize = tri_vertex_words;
        const meta_stride: usize = tri_meta_words;
        assert(out_node_words.len >= self.nodes.len * node_stride, @src());
        assert(out_prim_words.len >= self.prims.len * vert_stride, @src());
        assert(out_meta_words.len >= self.prims.len * meta_stride, @src());

        for (self.nodes, 0..) |node, node_idx| {
            const words: [bvh2_node_words]u32 = node.toWords();
            const base: usize = node_idx * node_stride;
            @memcpy(out_node_words[base .. base + node_stride], &words);
        }
        for (self.prims, 0..) |tri, tri_idx| {
            const vert_base: usize = tri_idx * vert_stride;
            out_prim_words[vert_base + 0] = @bitCast(tri.v0[0]);
            out_prim_words[vert_base + 1] = @bitCast(tri.v0[1]);
            out_prim_words[vert_base + 2] = @bitCast(tri.v0[2]);
            out_prim_words[vert_base + 3] = @bitCast(tri.v1[0]);
            out_prim_words[vert_base + 4] = @bitCast(tri.v1[1]);
            out_prim_words[vert_base + 5] = @bitCast(tri.v1[2]);
            out_prim_words[vert_base + 6] = @bitCast(tri.v2[0]);
            out_prim_words[vert_base + 7] = @bitCast(tri.v2[1]);
            out_prim_words[vert_base + 8] = @bitCast(tri.v2[2]);

            const meta_base: usize = tri_idx * meta_stride;
            out_meta_words[meta_base + 0] = tri.prim_id;
            out_meta_words[meta_base + 1] = (tri.material_id & 0xFFFF) | ((tri.geom_id & 0xFFFF) << 16);
        }
    }
};

// ============================================================================
// 2. Watertight Ray-Box & Ray-Triangle Math (Pure f32: CPU + Vulkan + WebGPU)
// ============================================================================

/// Fast AABB slab intersection using precomputed `inv_dir` and `-origin * inv_dir`.
/// Returns the clamped entry distance `t_enter` on hit, or `null` on miss.
///
/// Educational baseline: algebraically rewrites `(bound - origin) * inv_dir` as
/// `bound * inv_dir + (-origin * inv_dir)` (one multiply-add per bound). That is
/// fast, but when `origin` is far from the box or a ray skims a shared plane,
/// rounding in `origin * inv_dir` can shrink `[t_enter, t_exit]` and miss a hit.
pub fn intersectSlabFast(
    trav: TravRay,
    lower: Vec,
    upper: Vec,
    t_near: f32,
    t_far: f32,
) ?f32 {
    const slab_t_lower: Vec = lower * trav.inv_dir + trav.neg_origin_times_inv_dir;
    const slab_t_upper: Vec = upper * trav.inv_dir + trav.neg_origin_times_inv_dir;
    const axis_t_enter: Vec = min(slab_t_lower, slab_t_upper);
    const axis_t_exit: Vec = max(slab_t_lower, slab_t_upper);

    const t_enter: f32 = @max(t_near, @max(axis_t_enter[0], @max(axis_t_enter[1], axis_t_enter[2])));
    const t_exit: f32 = @min(t_far, @min(axis_t_exit[0], @min(axis_t_exit[1], axis_t_exit[2])));
    if (t_enter <= t_exit) {
        return t_enter;
    }
    return null;
}

/// Embree robust AABB slab intersection (`kernels/bvh/node_intersector1.h:106-114`),
/// enhanced with exact analytic handling for axis-parallel rays (`dir[axis] == 0`).
///
/// Guarantees ZERO false misses (for `t_near >= 0`):
///   1. Never uses the FMA shortcut `bound * inv_dir - origin * inv_dir`; subtracts
///      `origin` first so cancellation happens before multiplication.
///   2. Widens the interval with `(1 - 3*ulp)` on near planes and `(1 + 3*ulp)` on
///      far planes (Ize 2013): when `origin` is inside the box, `axis_t_enter < 0`
///      gets clamped to `t_near >= 0`, while `axis_t_exit > 0` widens outward.
///   3. Tests `dir[axis] == 0.0` analytically (`origin in [lower, upper]`) so a ray
///      traveling directly along a box face (like a camera center ray on `x == 0`)
///      never gets falsely rejected with `t_exit = (upper - origin) * 1e18 = 0`.
pub fn intersectSlabRobust(
    trav: TravRay,
    lower: Vec,
    upper: Vec,
    t_near: f32,
    t_far: f32,
) ?f32 {
    var t_enter: f32 = t_near;
    var t_exit: f32 = t_far;
    var parallel_miss: bool = false;

    inline for (Axis.all) |axis| {
        const origin_coord: f32 = axis.get(trav.origin);
        const dir_coord: f32 = axis.get(trav.dir);
        const box_lower: f32 = axis.get(lower);
        const box_upper: f32 = axis.get(upper);

        if (dir_coord == 0.0) {
            const outside_parallel_slab: bool = origin_coord < box_lower or origin_coord > box_upper;
            if (outside_parallel_slab) {
                parallel_miss = true;
            }
        } else {
            const inv_near: f32 = axis.get(trav.robust_inv_dir_near);
            const inv_far: f32 = axis.get(trav.robust_inv_dir_far);
            const ray_goes_positive: bool = inv_near >= 0.0;
            const near_bound: f32 = if (ray_goes_positive) box_lower else box_upper;
            const far_bound: f32 = if (ray_goes_positive) box_upper else box_lower;

            const axis_t_enter: f32 = (near_bound - origin_coord) * inv_near;
            const axis_t_exit: f32 = (far_bound - origin_coord) * inv_far;
            t_enter = @max(t_enter, axis_t_enter);
            t_exit = @min(t_exit, axis_t_exit);
        }
    }

    const ray_hits_box: bool = !parallel_miss and t_enter <= t_exit;
    if (ray_hits_box) {
        return t_enter;
    }
    return null;
}

/// Embree `stable_triangle_normal` (`common/math/vec3.h:210-222`).
///
/// Given cyclic triangle edges `edge_v2_to_v0 = v2 - v0`, `edge_v0_to_v1 = v0 - v1`,
/// and `edge_v1_to_v2 = v1 - v2`, both `cross(edge_v2_to_v0, edge_v0_to_v1)` and
/// `cross(edge_v0_to_v1, edge_v1_to_v2)` equal `(v1 - v0) x (v2 - v0)` mathematically.
/// Picking per-component whichever cross product subtracts the smaller intermediate
/// product avoids catastrophic cancellation on needle-thin or far-away triangles.
pub fn stableTriangleNormal(
    edge_v2_to_v0: Vec,
    edge_v0_to_v1: Vec,
    edge_v1_to_v2: Vec,
) Vec {
    const ab_sub_x: f32 = edge_v2_to_v0[2] * edge_v0_to_v1[1];
    const ab_sub_y: f32 = edge_v2_to_v0[0] * edge_v0_to_v1[2];
    const ab_sub_z: f32 = edge_v2_to_v0[1] * edge_v0_to_v1[0];

    const bc_sub_x: f32 = edge_v0_to_v1[2] * edge_v1_to_v2[1];
    const bc_sub_y: f32 = edge_v0_to_v1[0] * edge_v1_to_v2[2];
    const bc_sub_z: f32 = edge_v0_to_v1[1] * edge_v1_to_v2[0];

    const cross_ab_x: f32 = edge_v2_to_v0[1] * edge_v0_to_v1[2] - ab_sub_x;
    const cross_ab_y: f32 = edge_v2_to_v0[2] * edge_v0_to_v1[0] - ab_sub_y;
    const cross_ab_z: f32 = edge_v2_to_v0[0] * edge_v0_to_v1[1] - ab_sub_z;

    const cross_bc_x: f32 = edge_v0_to_v1[1] * edge_v1_to_v2[2] - bc_sub_x;
    const cross_bc_y: f32 = edge_v0_to_v1[2] * edge_v1_to_v2[0] - bc_sub_y;
    const cross_bc_z: f32 = edge_v0_to_v1[0] * edge_v1_to_v2[1] - bc_sub_z;

    return vec(
        if (@abs(ab_sub_x) < @abs(bc_sub_x)) cross_ab_x else cross_bc_x,
        if (@abs(ab_sub_y) < @abs(bc_sub_y)) cross_ab_y else cross_bc_y,
        if (@abs(ab_sub_z) < @abs(bc_sub_z)) cross_ab_z else cross_bc_z,
    );
}

/// Deferred-division Moller-Trumbore ray-triangle test (`triangle_intersector_moeller.h`).
///
/// Solves `origin + t * dir = v0 + u * (v1 - v0) + v * (v2 - v0)` via Cramer's rule
/// while deferring the costly `1 / abs_det` division until after the barycentric
/// rejection test. Fast educational baseline, but NOT watertight: neighboring
/// triangles express a shared edge with different base vertices `v0`, so floating-point
/// rounding can disagree on which side of the edge a ray passes through.
pub fn intersectTriangleMoeller(
    comptime cull: BackfaceCull,
    ray: TraceRay,
    verts: TriVerts,
) ?TriHit {
    const edge_v0_to_v1: Vec = verts.v1 - verts.v0;
    const edge_v0_to_v2: Vec = verts.v2 - verts.v0;
    const geom_normal: Vec = cross(edge_v0_to_v1, edge_v0_to_v2);

    // Determinant of the 3x3 Cramer system: `det = dot(edge1, dir x edge2) = -dot(geom_normal, dir)`.
    const ray_cross_edge2: Vec = cross(ray.dir, edge_v0_to_v2);
    const signed_det: f32 = dot3(edge_v0_to_v1, ray_cross_edge2);

    if (comptime cull == .cull_back) {
        // Front-facing triangles satisfy `dot(geom_normal, dir) < 0` <=> `signed_det > 0`.
        if (signed_det <= 0.0) {
            return null;
        }
    } else {
        if (signed_det == 0.0) {
            return null;
        }
    }

    const origin_from_v0: Vec = ray.origin - verts.v0;
    const raw_bary_u: f32 = dot3(origin_from_v0, ray_cross_edge2);
    const origin_cross_edge1: Vec = cross(origin_from_v0, edge_v0_to_v1);
    const raw_bary_v: f32 = dot3(ray.dir, origin_cross_edge1);

    // Multiply by `det_sign` so we can compare against `[0, abs_det]` without dividing yet.
    const det_sign: f32 = if (signed_det < 0.0) -1.0 else 1.0;
    const abs_det: f32 = @abs(signed_det);
    const scaled_bary_u: f32 = raw_bary_u * det_sign;
    const scaled_bary_v: f32 = raw_bary_v * det_sign;

    const outside_triangle: bool =
        scaled_bary_u < 0.0 or
        scaled_bary_v < 0.0 or
        (scaled_bary_u + scaled_bary_v) > abs_det;
    if (outside_triangle) {
        return null;
    }

    const scaled_hit_t: f32 = dot3(edge_v0_to_v2, origin_cross_edge1) * det_sign;
    const inv_abs_det: f32 = 1.0 / abs_det;
    const hit_t: f32 = scaled_hit_t * inv_abs_det;
    const outside_ray_interval: bool = hit_t < ray.t_near or hit_t > ray.t_far;
    if (outside_ray_interval) {
        return null;
    }
    return .{
        .t = hit_t,
        .u = scaled_bary_u * inv_abs_det,
        .v = scaled_bary_v * inv_abs_det,
        .geom_normal = geom_normal,
    };
}

/// Embree watertight Modified Pluecker ray-triangle intersector
/// (`kernels/geometry/triangle_intersector_pluecker.h:79-117`).
///
/// Shifts all three vertices so the ray origin sits at `(0, 0, 0)`, then evaluates
/// each edge's signed tetrahedral volume using `(p_a - p_b) x (p_a + p_b) == 2*(p_b x p_a)`.
/// Because `p_a + p_b` is commutative and `p_a - p_b` negates cleanly on swap, a
/// reversed shared edge on the neighboring triangle evaluates to the exact bit-negated
/// Pluecker volume - eliminating shared-edge cracks. Adding a `1-ULP * |volume_sum|`
/// guard band prevents grazing edges from falling through due to final dot rounding.
pub fn intersectTrianglePluecker(
    comptime cull: BackfaceCull,
    ray: TraceRay,
    verts: TriVerts,
) ?TriHit {
    const v0_rel: Vec = verts.v0 - ray.origin;
    const v1_rel: Vec = verts.v1 - ray.origin;
    const v2_rel: Vec = verts.v2 - ray.origin;

    const edge_v2_to_v0: Vec = v2_rel - v0_rel;
    const edge_v0_to_v1: Vec = v0_rel - v1_rel;
    const edge_v1_to_v2: Vec = v1_rel - v2_rel;

    // Each `pluecker_*` is twice the signed volume of the tetrahedron formed by
    // the ray direction and one triangle edge (proportional to barycentric weights:
    // `pluecker_u` weights v1, `pluecker_v` weights v2, `pluecker_w` weights v0).
    const pluecker_u: f32 = dot3(cross(edge_v2_to_v0, v2_rel + v0_rel), ray.dir);
    const pluecker_v: f32 = dot3(cross(edge_v0_to_v1, v0_rel + v1_rel), ray.dir);
    const pluecker_w: f32 = dot3(cross(edge_v1_to_v2, v1_rel + v2_rel), ray.dir);

    const signed_volume_sum: f32 = pluecker_u + pluecker_v + pluecker_w;
    const edge_guard_band: f32 = f32_ulp * @abs(signed_volume_sum);

    const min_volume: f32 = @min(pluecker_u, @min(pluecker_v, pluecker_w));
    const max_volume: f32 = @max(pluecker_u, @max(pluecker_v, pluecker_w));

    const inside_edges: bool = if (comptime cull == .cull_back)
        max_volume <= edge_guard_band
    else
        (min_volume >= -edge_guard_band) or (max_volume <= edge_guard_band);
    if (!inside_edges) {
        return null;
    }

    const geom_normal: Vec = stableTriangleNormal(edge_v2_to_v0, edge_v0_to_v1, edge_v1_to_v2);
    const plane_denom: f32 = 2.0 * dot3(geom_normal, ray.dir);
    if (plane_denom == 0.0) {
        return null;
    }

    const plane_numer: f32 = 2.0 * dot3(v0_rel, geom_normal);
    const hit_t: f32 = plane_numer / plane_denom;
    const in_ray_interval: bool = hit_t >= ray.t_near and hit_t <= ray.t_far;
    if (!in_ray_interval) {
        return null;
    }

    const inv_volume_sum: f32 = if (@abs(signed_volume_sum) < min_rcp_input) 0.0 else 1.0 / signed_volume_sum;
    return .{
        .t = hit_t,
        .u = clamp(pluecker_u * inv_volume_sum, 0.0, 1.0),
        .v = clamp(pluecker_v * inv_volume_sum, 0.0, 1.0),
        .geom_normal = geom_normal,
    };
}

/// Dekker (1971) error-free `TwoProduct` residual for IEEE-754 binary32 using
/// Veltkamp splitting (`2^12 + 1 = 4097`). Uses ONLY `+`, `-`, `*` (no `f64`
/// and no hardware FMA), making it 100% portable across CPU, Vulkan, and WebGPU WGSL.
///
/// For normal finite `a, b` whose rounded `f32` product is `rounded_product = a * b`,
/// returns the exact rounding error `err = (a * b) - rounded_product` in `f32`.
inline fn twoProductErrorF32(a: f32, b: f32, rounded_product: f32) f32 {
    // 2^ceil(24/2) + 1 = 4097 splits a 24-bit binary32 significand into an exact
    // 12-bit high part and 11-bit low part, so every partial product fits in 24 bits.
    const veltkamp_split: f32 = 4097.0;

    const a_scaled: f32 = veltkamp_split * a;
    const a_hi: f32 = a_scaled - (a_scaled - a);
    const a_lo: f32 = a - a_hi;

    const b_scaled: f32 = veltkamp_split * b;
    const b_hi: f32 = b_scaled - (b_scaled - b);
    const b_lo: f32 = b - b_hi;

    const hi_residual: f32 = (a_hi * b_hi) - rounded_product;
    const mid_residual: f32 = (hi_residual + (a_hi * b_lo)) + (a_lo * b_hi);
    return mid_residual + (a_lo * b_lo);
}

/// Exact pure-`f32` compensated difference of products `a * b - c * d`.
///
/// Replaces the `f64` fallback in Woop, Benthin & Wald (2013) Section 3.3 so the
/// watertight 2x2 edge tie-break runs identically on CPU, Vulkan SPIR-V, and
/// WebGPU WGSL (where `f64` does not exist):
///   - When `fl(a * b) == fl(c * d)`, the rounded products cancel to `0.0` and
///     `err(a, b) - err(c, d)` reveals the exact mathematical sign of `a*b - c*d`.
///   - Because `err(x, y)` equals the exact real error `x*y - fl(x*y)`, it is
///     strictly commutative (`err(x, y) == err(y, x)`), guaranteeing bit-exact
///     antisymmetry across reversed shared edges: `diff(a, b, c, d) == -diff(d, c, b, a)`.
pub fn exactDiffOfProductsF32(a: f32, b: f32, c: f32, d: f32) f32 {
    const prod_ab: f32 = a * b;
    const prod_cd: f32 = c * d;
    const err_ab: f32 = twoProductErrorF32(a, b, prod_ab);
    const err_cd: f32 = twoProductErrorF32(c, d, prod_cd);
    return (prod_ab - prod_cd) + (err_ab - err_cd);
}

/// Woop, Benthin & Wald (2013) watertight ray-triangle intersector
/// (`kernels/geometry/triangle_intersector_woop.h:96-147`), using our pure-`f32`
/// Dekker/Veltkamp tie-break (`exactDiffOfProductsF32`) instead of `f64` so it
/// achieves 0 edge cracks AND 0 vertex cracks on CPU, Vulkan, and WebGPU alike.
///
/// How it works:
///   1. Translate vertices relative to the ray origin (`v_rel = v - origin`).
///   2. Apply the ray's precomputed permutation + shear (`WoopPrecalc`), mapping
///      the ray itself onto the +Z axis `(0, 0, t)`.
///   3. In sheared 2D `(u, v)` space, test whether the origin `(0, 0)` lies inside
///      the projected triangle using three 2x2 edge determinants. Because every
///      shared vertex projects to the exact same `(sheared_u, sheared_v)` pair in
///      every neighboring triangle, adjacent triangles partition the 2D plane around
///      `(0, 0)` with ZERO cracks on both shared edges and shared vertices.
pub fn intersectTriangleWoop(
    comptime cull: BackfaceCull,
    ray: TraceRay,
    pre: WoopPrecalc,
    verts: TriVerts,
) ?TriHit {
    const v0_rel: Vec = verts.v0 - ray.origin;
    const v1_rel: Vec = verts.v1 - ray.origin;
    const v2_rel: Vec = verts.v2 - ray.origin;

    const v0_major: f32 = pre.major_axis.get(v0_rel);
    const v1_major: f32 = pre.major_axis.get(v1_rel);
    const v2_major: f32 = pre.major_axis.get(v2_rel);

    const v0_sheared_u: f32 = pre.u_axis.get(v0_rel) - pre.shear_u * v0_major;
    const v0_sheared_v: f32 = pre.v_axis.get(v0_rel) - pre.shear_v * v0_major;
    const v1_sheared_u: f32 = pre.u_axis.get(v1_rel) - pre.shear_u * v1_major;
    const v1_sheared_v: f32 = pre.v_axis.get(v1_rel) - pre.shear_v * v1_major;
    const v2_sheared_u: f32 = pre.u_axis.get(v2_rel) - pre.shear_u * v2_major;
    const v2_sheared_v: f32 = pre.v_axis.get(v2_rel) - pre.shear_v * v2_major;

    // 2D signed areas around the ray origin `(0, 0)`:
    //   - `bary_weight_v0` uses edge (v2 -> v1) and weights vertex v0.
    //   - `bary_weight_v1` uses edge (v0 -> v2) and weights vertex v1 (`u`).
    //   - `bary_weight_v2` uses edge (v1 -> v0) and weights vertex v2 (`v`).
    var bary_weight_v0: f32 = v2_sheared_u * v1_sheared_v - v2_sheared_v * v1_sheared_u;
    var bary_weight_v1: f32 = v0_sheared_u * v2_sheared_v - v0_sheared_v * v2_sheared_u;
    var bary_weight_v2: f32 = v1_sheared_u * v0_sheared_v - v1_sheared_v * v0_sheared_u;

    // Rare exact-zero tie-break (Woop 2013 Section 3.3, pure-f32 GPU-portable form):
    // if an edge product cancels to exact 0.0 in f32, evaluate the Dekker exact residual
    // so both neighboring triangles agree on the exact sign without using `f64`.
    if (bary_weight_v0 == 0.0) {
        bary_weight_v0 = exactDiffOfProductsF32(v2_sheared_u, v1_sheared_v, v2_sheared_v, v1_sheared_u);
    }
    if (bary_weight_v1 == 0.0) {
        bary_weight_v1 = exactDiffOfProductsF32(v0_sheared_u, v2_sheared_v, v0_sheared_v, v2_sheared_u);
    }
    if (bary_weight_v2 == 0.0) {
        bary_weight_v2 = exactDiffOfProductsF32(v1_sheared_u, v0_sheared_v, v1_sheared_v, v0_sheared_u);
    }

    const all_non_negative: bool = bary_weight_v0 >= 0.0 and bary_weight_v1 >= 0.0 and bary_weight_v2 >= 0.0;
    const all_non_positive: bool = bary_weight_v0 <= 0.0 and bary_weight_v1 <= 0.0 and bary_weight_v2 <= 0.0;
    const inside_edges: bool = if (comptime cull == .cull_back)
        all_non_negative
    else
        all_non_negative or all_non_positive;
    if (!inside_edges) {
        return null;
    }

    const bary_sum: f32 = bary_weight_v0 + bary_weight_v1 + bary_weight_v2;
    if (bary_sum == 0.0) {
        return null;
    }

    const v0_scaled_depth: f32 = pre.inv_major_dir * v0_major;
    const v1_scaled_depth: f32 = pre.inv_major_dir * v1_major;
    const v2_scaled_depth: f32 = pre.inv_major_dir * v2_major;
    const scaled_hit_t: f32 =
        bary_weight_v0 * v0_scaled_depth +
        bary_weight_v1 * v1_scaled_depth +
        bary_weight_v2 * v2_scaled_depth;

    const inv_bary_sum: f32 = 1.0 / bary_sum;
    const hit_t: f32 = scaled_hit_t * inv_bary_sum;
    const in_ray_interval: bool = hit_t >= ray.t_near and hit_t <= ray.t_far;
    if (!in_ray_interval) {
        return null;
    }

    const geom_normal: Vec = stableTriangleNormal(
        verts.v2 - verts.v0,
        verts.v0 - verts.v1,
        verts.v1 - verts.v2,
    );
    return .{
        .t = hit_t,
        .u = clamp(bary_weight_v1 * inv_bary_sum, 0.0, 1.0),
        .v = clamp(bary_weight_v2 * inv_bary_sum, 0.0, 1.0),
        .geom_normal = geom_normal,
    };
}

/// Comptime-specialized dispatch across all three triangle intersectors.
pub inline fn intersectTriangle(
    comptime mode: RobustMode,
    comptime cull: BackfaceCull,
    ray: TraceRay,
    pre: WoopPrecalc,
    verts: TriVerts,
) ?TriHit {
    return switch (mode) {
        .fast_moeller => intersectTriangleMoeller(cull, ray, verts),
        .robust_pluecker => intersectTrianglePluecker(cull, ray, verts),
        .robust_woop => intersectTriangleWoop(cull, ray, pre, verts),
    };
}

/// Comptime-specialized dispatch between fast and Embree robust AABB slab tests.
pub inline fn intersectSlab(
    comptime mode: RobustMode,
    trav: TravRay,
    box: Bounds3,
    t_near: f32,
    t_far: f32,
) ?f32 {
    return switch (mode) {
        .fast_moeller => intersectSlabFast(trav, box.lower, box.upper, t_near, t_far),
        .robust_pluecker, .robust_woop => intersectSlabRobust(trav, box.lower, box.upper, t_near, t_far),
    };
}

// ============================================================================
// 3. Independent Brute-Force Reference Oracle
// ============================================================================

/// Exhaustive O(N) linear scan over `tris` - touches ZERO BVH code.
/// Every BVH builder and traversal mode must match this oracle's closest hit
/// and occlusion decision on every test ray.
pub fn traceBruteForce(
    comptime query_kind: QueryKind,
    comptime mode: RobustMode,
    comptime cull: BackfaceCull,
    tris: []const Triangle,
    ray_in: TraceRay,
) ?Hit {
    var ray: TraceRay = ray_in;
    const woop_pre: WoopPrecalc = .init(ray.dir);
    var best_hit: ?Hit = null;

    for (tris, 0..) |tri, idx| {
        if (intersectTriangle(mode, cull, ray, woop_pre, tri.verts())) |tri_hit| {
            const candidate: Hit = .{
                .t = tri_hit.t,
                .u = tri_hit.u,
                .v = tri_hit.v,
                .geom_normal = tri_hit.geom_normal,
                .prim_index = _u32(idx),
                .geom_id = tri.geom_id,
                .prim_id = tri.prim_id,
                .material_id = tri.material_id,
            };
            if (comptime query_kind == .occluded) {
                return candidate;
            }
            ray.t_far = tri_hit.t;
            best_hit = candidate;
        }
    }
    return best_hit;
}

// ============================================================================
// 4. Adaptive 32-Bin SAH BVH2 Builder (Embree MEDIUM)
// ============================================================================

/// Build-time primitive reference holding cached AABB and original triangle index.
const PrimRef = struct {
    bounds: Bounds3,
    prim_index: u32,
};

/// Single SAH histogram bin along one axis.
const SahBin = struct {
    bounds: Bounds3 = Bounds3.empty,
    count: u32 = 0,
};

/// Best SAH object split found across all 3 axes.
const ObjectSplit = struct {
    cost: f32 = inf(f32),
    axis: Axis = .x,
    split_bin: u32 = 0,
    num_bins: u32 = 0,
    cent_lower: f32 = 0.0,
    bin_scale: f32 = 0.0,
    valid: bool = false,
};

/// Embree's adaptive object bin count (`min(32, floor(4 + 0.05 * N))`).
/// Small nodes use fewer bins to avoid wasted sweep work; large nodes use the
/// full 32 bins for crisp SAH splits.
pub fn adaptiveBinCount(prim_count: u32) u32 {
    const raw: u32 = @trunc(@floor(4.0 + 0.05 * _f32(prim_count)));
    return clamp(raw, 2, _u32(max_object_bins));
}

/// Divide `count` by `block_size` rounding up (Embree `blocks()`).
inline fn sahBlocks(count: u32, block_size: u32) f32 {
    if (block_size <= 1) {
        return _f32(count);
    }
    return _f32((count + block_size - 1) / block_size);
}

/// Map a primitive's doubled centroid coordinate `lower + upper` into its SAH bin
/// index `[0, num_bins - 1]`. Shared by both histogram binning and in-place
/// partitioning so the two passes can never disagree by even a single bin.
inline fn projectCentroidToBin(
    doubled_centroid: f32,
    cent_lower: f32,
    bin_scale: f32,
    num_bins: u32,
) u32 {
    const raw_bin: i32 = @trunc((doubled_centroid - cent_lower) * bin_scale);
    return @intCast(clamp(raw_bin, 0, _i32(num_bins - 1)));
}

/// Evaluate Embree's adaptive binned object SAH across all 3 axes on `refs`
/// (`kernels/builders/heuristic_binning.h`).
fn findBestObjectSplit(
    refs: []const PrimRef,
    cent_bounds: Bounds3,
    config: BuildConfig,
) ObjectSplit {
    var best: ObjectSplit = .{};
    const num_bins: u32 = adaptiveBinCount(_u32(refs.len));
    const cent_diag: Vec = cent_bounds.upper - cent_bounds.lower;

    inline for (Axis.all) |axis| {
        const axis_extent: f32 = axis.get(cent_diag);
        const axis_has_extent: bool = axis_extent > min_centroid_extent;
        if (axis_has_extent) {
            const cent_lower: f32 = axis.get(cent_bounds.lower);
            // Embree factor `0.99 * num_bins / extent` keeps the maximum centroid
            // safely inside bin `num_bins - 1` before clamping.
            const bin_scale: f32 = (0.99 * _f32(num_bins)) / axis_extent;

            var bins: [max_object_bins]SahBin = @splat(.{});
            for (refs) |ref| {
                const doubled_centroid: f32 = axis.get(ref.bounds.center2());
                const bin_idx: usize = projectCentroidToBin(doubled_centroid, cent_lower, bin_scale, num_bins);
                bins[bin_idx].bounds.extend(ref.bounds);
                bins[bin_idx].count += 1;
            }

            // Backward suffix sweep precomputes right-side areas and counts in O(num_bins).
            var right_area: [max_object_bins]f32 = @splat(0.0);
            var right_count: [max_object_bins]u32 = @splat(0);
            var suffix_box: Bounds3 = Bounds3.empty;
            var suffix_count: u32 = 0;
            var right_bin_idx: usize = num_bins - 1;
            while (right_bin_idx > 0) : (right_bin_idx -= 1) {
                suffix_box.extend(bins[right_bin_idx].bounds);
                suffix_count += bins[right_bin_idx].count;
                right_area[right_bin_idx] = suffix_box.halfArea();
                right_count[right_bin_idx] = suffix_count;
            }

            // Forward prefix sweep evaluates every candidate split plane `1 .. num_bins - 1`.
            var prefix_box: Bounds3 = Bounds3.empty;
            var prefix_count: u32 = 0;
            var split_idx: usize = 1;
            while (split_idx < num_bins) : (split_idx += 1) {
                prefix_box.extend(bins[split_idx - 1].bounds);
                prefix_count += bins[split_idx - 1].count;
                const right_prim_count: u32 = right_count[split_idx];
                const both_sides_non_empty: bool = prefix_count > 0 and right_prim_count > 0;
                if (both_sides_non_empty) {
                    const left_cost: f32 = prefix_box.halfArea() * sahBlocks(prefix_count, config.sah_block_size);
                    const right_cost: f32 =
                        right_area[split_idx] * sahBlocks(right_prim_count, config.sah_block_size);
                    const total_cost: f32 = left_cost + right_cost;
                    if (total_cost < best.cost) {
                        best = .{
                            .cost = total_cost,
                            .axis = axis,
                            .split_bin = _u32(split_idx),
                            .num_bins = num_bins,
                            .cent_lower = cent_lower,
                            .bin_scale = bin_scale,
                            .valid = true,
                        };
                    }
                }
            }
        }
    }
    return best;
}

/// Partition `refs` in-place around `split`, returning the left-side count and
/// computing tight `(geom, cent)` bounds for both children in one linear pass.
fn partitionRefs(
    refs: []PrimRef,
    split: ObjectSplit,
    out_left_geom: *Bounds3,
    out_left_cent: *Bounds3,
    out_right_geom: *Bounds3,
    out_right_cent: *Bounds3,
) usize {
    out_left_geom.* = Bounds3.empty;
    out_left_cent.* = Bounds3.empty;
    out_right_geom.* = Bounds3.empty;
    out_right_cent.* = Bounds3.empty;

    var left: usize = 0;
    var right: usize = refs.len;
    while (left < right) {
        const ref: PrimRef = refs[left];
        const doubled_centroid_vec: Vec = ref.bounds.center2();
        const doubled_centroid: f32 = split.axis.get(doubled_centroid_vec);
        const bin_idx: u32 = projectCentroidToBin(
            doubled_centroid,
            split.cent_lower,
            split.bin_scale,
            split.num_bins,
        );
        const goes_left: bool = bin_idx < split.split_bin;
        if (goes_left) {
            out_left_geom.extend(ref.bounds);
            out_left_cent.extendPoint(doubled_centroid_vec);
            left += 1;
        } else {
            right -= 1;
            const swapped: PrimRef = refs[right];
            refs[right] = ref;
            refs[left] = swapped;
            out_right_geom.extend(ref.bounds);
            out_right_cent.extendPoint(doubled_centroid_vec);
        }
    }
    return left;
}

/// Deterministic median fallback when all primitive centroids coincide (e.g.
/// concentric or stacked duplicate triangles).
fn splitFallbackMedian(
    refs: []PrimRef,
    out_left_geom: *Bounds3,
    out_left_cent: *Bounds3,
    out_right_geom: *Bounds3,
    out_right_cent: *Bounds3,
) usize {
    const mid: usize = refs.len / 2;
    out_left_geom.* = Bounds3.empty;
    out_left_cent.* = Bounds3.empty;
    out_right_geom.* = Bounds3.empty;
    out_right_cent.* = Bounds3.empty;
    for (refs[0..mid]) |ref| {
        out_left_geom.extend(ref.bounds);
        out_left_cent.extendPoint(ref.bounds.center2());
    }
    for (refs[mid..]) |ref| {
        out_right_geom.extend(ref.bounds);
        out_right_cent.extendPoint(ref.bounds.center2());
    }
    return mid;
}

// ============================================================================
// 4b. Embree HIGH: 16-Bin Triangle-Clipping Spatial Splits & Morton Presplits
// ============================================================================

/// Result of clipping one triangle reference against an axis-aligned split plane.
const ClippedPair = struct {
    left: Bounds3,
    right: Bounds3,
};

/// Result of partitioning a `PrimRef` slice by either an object split or a spatial split.
const SplitPartition = struct {
    left_refs: []PrimRef,
    right_refs: []PrimRef,
    left_geom: Bounds3,
    left_cent: Bounds3,
    right_geom: Bounds3,
    right_cent: Bounds3,
};

/// Best 16-bin spatial split candidate found across all 3 axes.
const SpatialSplit = struct {
    cost: f32 = inf(f32),
    axis: Axis = .x,
    split_pos: f32 = 0.0,
    left_count: u32 = 0,
    right_count: u32 = 0,
    valid: bool = false,
};

/// Single spatial SAH bin tracking entry/exit counts and clipped geometry bounds.
const SpatialBin = struct {
    bounds: Bounds3 = Bounds3.empty,
    entry_count: u32 = 0,
    exit_count: u32 = 0,
};

/// Exact Sutherland-Hodgman clipping of triangle `tri` against plane `axis == split_pos`,
/// intersected tightly with `ref_box` so nested spatial splits shrink monotonically.
pub fn clipTriangleAxisBounds(
    tri: Triangle,
    ref_box: Bounds3,
    axis: Axis,
    split_pos: f32,
) ClippedPair {
    const verts = [3]Vec{ tri.v0, tri.v1, tri.v2 };
    var left_box: Bounds3 = Bounds3.empty;
    var right_box: Bounds3 = Bounds3.empty;

    for (0..3) |edge_idx| {
        const va: Vec = verts[edge_idx];
        const vb: Vec = verts[(edge_idx + 1) % 3];
        const coord_a: f32 = axis.get(va);
        const coord_b: f32 = axis.get(vb);

        if (coord_a <= split_pos) {
            left_box.extendPoint(va);
        }
        if (coord_a >= split_pos) {
            right_box.extendPoint(va);
        }

        const crosses: bool = (coord_a < split_pos and coord_b > split_pos) or
            (coord_a > split_pos and coord_b < split_pos);
        if (crosses) {
            const denom: f32 = coord_b - coord_a;
            const alpha: f32 = clamp((split_pos - coord_a) / denom, 0.0, 1.0);
            const raw_pt: Vec = va + (vb - va) * splat(alpha);
            const hit_pt: Vec = axis.set(raw_pt, split_pos);
            left_box.extendPoint(hit_pt);
            right_box.extendPoint(hit_pt);
        }
    }

    const left_clamp: Bounds3 = .{
        .lower = ref_box.lower,
        .upper = axis.set(ref_box.upper, @min(axis.get(ref_box.upper), split_pos)),
    };
    const right_clamp: Bounds3 = .{
        .lower = axis.set(ref_box.lower, @max(axis.get(ref_box.lower), split_pos)),
        .upper = ref_box.upper,
    };
    return .{
        .left = Bounds3.intersect(left_box, left_clamp),
        .right = Bounds3.intersect(right_box, right_clamp),
    };
}

/// Evaluate Embree's 16-bin triangle-clipping spatial SAH (`heuristic_spatial.h`)
/// across all 3 axes on `refs`.
/// Embree `1.5^diff` octree-level priority weights (`primrefgen_presplit.h:23`).
const presplit_level_weight: [32]f32 = blk: {
    var table: [32]f32 = undefined;
    var w: f32 = 1.0;
    for (0..32) |k| {
        table[k] = w;
        w *= 1.5;
    }
    break :blk table;
};

fn findBestSpatialSplit(
    src_tris: []const Triangle,
    refs: []const PrimRef,
    geom_bounds: Bounds3,
    local_budget: usize,
    config: BuildConfig,
) SpatialSplit {
    var best: SpatialSplit = .{};
    const ref_count: u32 = _u32(refs.len);

    inline for (Axis.all) |axis| {
        const lower_a: f32 = axis.get(geom_bounds.lower);
        const upper_a: f32 = axis.get(geom_bounds.upper);
        const extent: f32 = upper_a - lower_a;
        const eps: f32 = 128.0 * f32_ulp * @max(@abs(lower_a), @abs(upper_a));
        if (extent > eps and extent > min_centroid_extent) {
            const bin_width: f32 = extent / _f32(spatial_bin_count);
            const inv_width: f32 = _f32(spatial_bin_count) / extent;
            var bins: [spatial_bin_count]SpatialBin = @splat(.{});

            for (refs) |ref| {
                const ref_lo: f32 = axis.get(ref.bounds.lower);
                const ref_hi: f32 = axis.get(ref.bounds.upper);
                const b0_raw: i32 = @trunc(@floor((ref_lo - lower_a) * inv_width));
                const b1_raw: i32 = @trunc(@floor((ref_hi - lower_a) * inv_width));
                const b0: usize = @intCast(clamp(b0_raw, 0, _i32(spatial_bin_count - 1)));
                const b1: usize = @intCast(clamp(b1_raw, 0, _i32(spatial_bin_count - 1)));

                if (b0 == b1) {
                    bins[b0].bounds.extend(ref.bounds);
                    bins[b0].entry_count += 1;
                    bins[b0].exit_count += 1;
                } else {
                    const tri: Triangle = src_tris[ref.prim_index];
                    var rest: Bounds3 = ref.bounds;
                    var first_bin: usize = b1;
                    var last_bin: usize = b0;
                    var b: usize = b0;
                    while (b < b1) : (b += 1) {
                        const plane_pos: f32 = lower_a + _f32(b + 1) * bin_width;
                        const clipped: ClippedPair = clipTriangleAxisBounds(tri, rest, axis, plane_pos);
                        if (!clipped.left.isEmpty()) {
                            bins[b].bounds.extend(clipped.left);
                            if (b < first_bin) {
                                first_bin = b;
                            }
                            if (b > last_bin) {
                                last_bin = b;
                            }
                        }
                        rest = clipped.right;
                        if (rest.isEmpty()) {
                            break;
                        }
                    }
                    if (!rest.isEmpty()) {
                        bins[b1].bounds.extend(rest);
                        if (b1 < first_bin) {
                            first_bin = b1;
                        }
                        if (b1 > last_bin) {
                            last_bin = b1;
                        }
                    }
                    if (first_bin <= last_bin) {
                        bins[first_bin].entry_count += 1;
                        bins[last_bin].exit_count += 1;
                    }
                }
            }

            // Backward suffix sweep computes right-hand bounds and counts.
            var right_area: [spatial_bin_count]f32 = @splat(0.0);
            var right_count: [spatial_bin_count]u32 = @splat(0);
            var suffix_box: Bounds3 = Bounds3.empty;
            var suffix_prims: u32 = 0;
            var rb: usize = spatial_bin_count - 1;
            while (rb > 0) : (rb -= 1) {
                suffix_box.extend(bins[rb].bounds);
                suffix_prims += bins[rb].exit_count;
                right_area[rb] = suffix_box.halfArea();
                right_count[rb] = suffix_prims;
            }

            // Forward prefix sweep evaluates all `spatial_bin_count - 1` candidate planes.
            var prefix_box: Bounds3 = Bounds3.empty;
            var prefix_prims: u32 = 0;
            var split_idx: usize = 1;
            while (split_idx < spatial_bin_count) : (split_idx += 1) {
                prefix_box.extend(bins[split_idx - 1].bounds);
                prefix_prims += bins[split_idx - 1].entry_count;
                const rc: u32 = right_count[split_idx];
                const total_after: u32 = prefix_prims + rc;
                const dups: usize = if (total_after > ref_count) @as(usize, total_after - ref_count) else 0;
                // Allow full-span diagonal splits (`prefix_prims == ref_count` and
                // `rc == ref_count`) whenever budget covers `dups`: every such split
                // strictly consumes budget and halves spatial extent (Embree SBVH).
                const makes_progress: bool = dups > 0 or (prefix_prims < ref_count and rc < ref_count);
                const valid_split: bool = prefix_prims > 0 and rc > 0 and dups <= local_budget and makes_progress;
                if (valid_split) {
                    const left_cost: f32 = prefix_box.halfArea() * sahBlocks(prefix_prims, config.sah_block_size);
                    const right_cost: f32 = right_area[split_idx] * sahBlocks(rc, config.sah_block_size);
                    const total_cost: f32 = left_cost + right_cost;
                    if (total_cost < best.cost) {
                        best = .{
                            .cost = total_cost,
                            .axis = axis,
                            .split_pos = lower_a + _f32(split_idx) * bin_width,
                            .left_count = prefix_prims,
                            .right_count = rc,
                            .valid = true,
                        };
                    }
                }
            }
        }
    }
    return best;
}

/// Partition `refs` across a spatial split plane using exact triangle clipping.
/// Straddling triangles produce two tighter clipped `PrimRef`s allocated from `scratch`.
fn partitionSpatialRefs(
    scratch: Allocator,
    src_tris: []const Triangle,
    refs: []const PrimRef,
    split: SpatialSplit,
) Allocator.Error!SplitPartition {
    var left_list: ArrayList(PrimRef) = .empty;
    var right_list: ArrayList(PrimRef) = .empty;
    try left_list.ensureTotalCapacity(scratch, @max(split.left_count, 1));
    try right_list.ensureTotalCapacity(scratch, @max(split.right_count, 1));

    var left_geom: Bounds3 = Bounds3.empty;
    var left_cent: Bounds3 = Bounds3.empty;
    var right_geom: Bounds3 = Bounds3.empty;
    var right_cent: Bounds3 = Bounds3.empty;

    for (refs) |ref| {
        const ref_lo: f32 = split.axis.get(ref.bounds.lower);
        const ref_hi: f32 = split.axis.get(ref.bounds.upper);
        if (ref_hi <= split.split_pos) {
            try left_list.append(scratch, ref);
            left_geom.extend(ref.bounds);
            left_cent.extendPoint(ref.bounds.center2());
        } else if (ref_lo >= split.split_pos) {
            try right_list.append(scratch, ref);
            right_geom.extend(ref.bounds);
            right_cent.extendPoint(ref.bounds.center2());
        } else {
            const tri: Triangle = src_tris[ref.prim_index];
            const clipped: ClippedPair = clipTriangleAxisBounds(tri, ref.bounds, split.axis, split.split_pos);
            if (!clipped.left.isEmpty()) {
                try left_list.append(scratch, .{ .bounds = clipped.left, .prim_index = ref.prim_index });
                left_geom.extend(clipped.left);
                left_cent.extendPoint(clipped.left.center2());
            }
            if (!clipped.right.isEmpty()) {
                try right_list.append(scratch, .{ .bounds = clipped.right, .prim_index = ref.prim_index });
                right_geom.extend(clipped.right);
                right_cent.extendPoint(clipped.right.center2());
            }
        }
    }

    return .{
        .left_refs = left_list.items,
        .right_refs = right_list.items,
        .left_geom = left_geom,
        .left_cent = left_cent,
        .right_geom = right_geom,
        .right_cent = right_cent,
    };
}

/// Shared object-or-spatial partitioner used by both `Bvh2Builder` and `Qbvh8Builder`.
/// Evaluates 16-bin spatial splits only in `HIGH` mode when child overlap exceeds
/// Embree's `(5e-6 * root_area, 0.1 * parent_area)` gate (`heuristic_spatial_array.h:181`)
/// and the subtree's remaining duplication budget `local_budget` is non-zero.
fn partitionBestSplit(
    scratch: Allocator,
    src_tris: []const Triangle,
    refs: []PrimRef,
    geom_bounds: Bounds3,
    root_area: f32,
    obj_split: ObjectSplit,
    config: BuildConfig,
    local_budget: usize,
    out_used_dups: *usize,
) Allocator.Error!SplitPartition {
    out_used_dups.* = 0;

    var left_geom: Bounds3 = Bounds3.empty;
    var left_cent: Bounds3 = Bounds3.empty;
    var right_geom: Bounds3 = Bounds3.empty;
    var right_cent: Bounds3 = Bounds3.empty;
    var split_mid: usize = 0;

    if (obj_split.valid) {
        split_mid = partitionRefs(
            refs,
            obj_split,
            &left_geom,
            &left_cent,
            &right_geom,
            &right_cent,
        );
    }
    const partition_degenerate: bool = split_mid == 0 or split_mid == refs.len;
    if (partition_degenerate) {
        split_mid = splitFallbackMedian(
            refs,
            &left_geom,
            &left_cent,
            &right_geom,
            &right_cent,
        );
    }

    if (config.quality == .high and local_budget > 0) {
        const parent_area: f32 = geom_bounds.halfArea();
        const overlap_area: f32 = Bounds3.intersect(left_geom, right_geom).halfArea();
        const high_overlap: bool = overlap_area >= spatial_overlap_min_area * root_area and
            overlap_area >= spatial_overlap_ratio * parent_area;
        if (high_overlap) {
            const spatial: SpatialSplit = findBestSpatialSplit(src_tris, refs, geom_bounds, local_budget, config);
            const fallback_obj_cost: f32 = left_geom.halfArea() * sahBlocks(_u32(split_mid), config.sah_block_size) +
                right_geom.halfArea() * sahBlocks(_u32(refs.len - split_mid), config.sah_block_size);
            const ref_obj_cost: f32 = if (obj_split.valid) obj_split.cost else fallback_obj_cost;
            if (spatial.valid and spatial.cost < spatial_sah_gain * ref_obj_cost) {
                const sp: SplitPartition = try partitionSpatialRefs(scratch, src_tris, refs, spatial);
                const total_actual: usize = sp.left_refs.len + sp.right_refs.len;
                const actual_dups: usize = if (total_actual > refs.len) total_actual - refs.len else 0;
                const makes_progress: bool = actual_dups > 0 or
                    (sp.left_refs.len < refs.len and sp.right_refs.len < refs.len);
                const spatial_ok: bool = sp.left_refs.len > 0 and sp.right_refs.len > 0 and
                    actual_dups <= local_budget and makes_progress;
                if (spatial_ok) {
                    out_used_dups.* = actual_dups;
                    return sp;
                }
            }
        }
    }

    return .{
        .left_refs = refs[0..split_mid],
        .right_refs = refs[split_mid..],
        .left_geom = left_geom,
        .left_cent = left_cent,
        .right_geom = right_geom,
        .right_cent = right_cent,
    };
}

/// Proportional budget split matching Embree `setExtentedRanges` (`heuristic_spatial_array.h:126`).
inline fn splitSubtreeBudget(rem_budget: usize, left_len: usize, right_len: usize) usize {
    const total: usize = left_len + right_len;
    if (rem_budget == 0 or total == 0) {
        return 0;
    }
    return (rem_budget * left_len) / total;
}

/// 1024^3 Morton lattice descriptor used by Embree's presplit pre-pass (`SplittingGrid`).
const PresplitGrid = struct {
    base: Vec,
    extent: f32,
    scale: f32,

    fn init(scene_bounds: Bounds3) PresplitGrid {
        const diag: Vec = scene_bounds.diagonal();
        const extent: f32 = @max(diag[0], @max(diag[1], diag[2]));
        return .{
            .base = scene_bounds.lower,
            .extent = extent,
            .scale = if (extent > 1.0e-12) 1024.0 / extent else 0.0,
        };
    }

    const CodePair = struct {
        lo_code: u32,
        hi_code: u32,
        ihi: [3]u32,
    };

    fn mortonCodes(self: PresplitGrid, box: Bounds3) CodePair {
        const g_lo: Vec = (box.lower - self.base) * splat(self.scale) + splat(0.2);
        const g_hi: Vec = (box.upper - self.base) * splat(self.scale) - splat(0.2);
        var ilo: [3]u32 = undefined;
        var ihi: [3]u32 = undefined;
        inline for (0..3) |a| {
            const lo_i: u32 = @trunc(clamp(@floor(g_lo[a]), 0.0, 1023.0));
            const hi_raw: u32 = @trunc(clamp(@floor(g_hi[a]), 0.0, 1023.0));
            ilo[a] = lo_i;
            ihi[a] = if (g_lo[a] >= g_hi[a]) lo_i else hi_raw;
        }
        return .{
            .lo_code = morton3D(ilo[0], ilo[1], ilo[2]),
            .hi_code = morton3D(ihi[0], ihi[1], ihi[2]),
            .ihi = ihi,
        };
    }

    const SplitPlane = struct {
        axis: Axis,
        pos: f32,
    };

    fn splitPlane(self: PresplitGrid, box: Bounds3) ?SplitPlane {
        const codes: CodePair = self.mortonCodes(box);
        if (codes.lo_code == codes.hi_code) {
            return null;
        }
        const diff: u32 = 31 - @clz(codes.lo_code ^ codes.hi_code);
        const level: u5 = @intCast(diff / 3);
        const dim: usize = diff % 3;
        const axis: Axis = switch (dim) {
            0 => .x,
            1 => .y,
            else => .z,
        };
        const level_mask: u32 = ~((@as(u32, 1) << level) - 1);
        const isplit: u32 = codes.ihi[dim] & level_mask;
        const pos: f32 = axis.get(self.base) + _f32(isplit) * (self.extent / 1024.0);
        if (pos <= axis.get(box.lower) or pos >= axis.get(box.upper)) {
            return null;
        }
        return .{ .axis = axis, .pos = pos };
    }
};

/// Recursively dice one elongated triangle into at most `target_parts` tight fragments
/// aligned to the 1024^3 scene Morton lattice (Embree `splitPrimitive`).
fn splitTriangleOnMortonGrid(
    tri: Triangle,
    box: Bounds3,
    target_parts: u32,
    grid: PresplitGrid,
    out_boxes: *[max_presplits_per_tri]Bounds3,
    out_count: *usize,
) void {
    if (target_parts <= 1 or out_count.* >= max_presplits_per_tri) {
        if (out_count.* < max_presplits_per_tri) {
            out_boxes[out_count.*] = box;
            out_count.* += 1;
        }
        return;
    }
    const plane: PresplitGrid.SplitPlane = grid.splitPlane(box) orelse {
        out_boxes[out_count.*] = box;
        out_count.* += 1;
        return;
    };
    const clipped: ClippedPair = clipTriangleAxisBounds(tri, box, plane.axis, plane.pos);
    if (clipped.left.isEmpty() or clipped.right.isEmpty()) {
        out_boxes[out_count.*] = box;
        out_count.* += 1;
        return;
    }
    const left_parts: u32 = target_parts / 2;
    const right_parts: u32 = target_parts - left_parts;
    splitTriangleOnMortonGrid(tri, clipped.left, left_parts, grid, out_boxes, out_count);
    splitTriangleOnMortonGrid(tri, clipped.right, right_parts, grid, out_boxes, out_count);
}

/// Embree-style two-pass 1024^3 Morton-grid proportional presplit pre-pass
/// (`primrefgen_presplit.h`) for `HIGH` build quality:
///   Pass 1 scores every triangle's priority `(area_waste * 1.5^diff)^(1/4)` and sums
///   `total_priority` across the entire mesh (so early triangles never hoard the budget).
///   Pass 2 assigns each elongated triangle its fair proportional share of `presplit_budget`
///   and clips it cleanly along 1024^3 Morton octree planes; uniform meshes have `rel_p < 1`
///   everywhere and skip presplitting automatically in O(N).
fn buildInitialRefs(
    scratch: Allocator,
    tris: []const Triangle,
    config: BuildConfig,
    out_root_geom: *Bounds3,
    out_root_cent: *Bounds3,
    out_remaining_budget: *usize,
) Allocator.Error![]PrimRef {
    var root_geom: Bounds3 = Bounds3.empty;
    var root_cent: Bounds3 = Bounds3.empty;

    const total_extra_f: f32 = @max(config.spatial_budget_factor - 1.0, 0.0) * _f32(tris.len);
    const total_extra_budget: usize = if (config.quality == .high) @trunc(@floor(total_extra_f)) else 0;
    const presplit_budget: usize = total_extra_budget / 2;

    if (config.quality != .high or presplit_budget == 0 or tris.len < 4) {
        const refs: []PrimRef = try scratch.alloc(PrimRef, tris.len);
        for (tris, 0..) |tri, i| {
            const box: Bounds3 = tri.bounds();
            refs[i] = .{ .bounds = box, .prim_index = _u32(i) };
            root_geom.extend(box);
            root_cent.extendPoint(box.center2());
        }
        out_root_geom.* = root_geom;
        out_root_cent.* = root_cent;
        out_remaining_budget.* = total_extra_budget;
        return refs;
    }

    for (tris) |tri| {
        root_geom.extend(tri.bounds());
    }
    const grid: PresplitGrid = .init(root_geom);

    // Pass 1: score every triangle's Morton-grid empty-space priority fairly.
    const priorities: []f32 = try scratch.alloc(f32, tris.len);
    var total_priority: f32 = 0.0;
    for (tris, 0..) |tri, i| {
        const box: Bounds3 = tri.bounds();
        const codes: PresplitGrid.CodePair = grid.mortonCodes(box);
        if (codes.lo_code == codes.hi_code) {
            priorities[i] = 0.0;
            continue;
        }
        const edge1: Vec = tri.v1 - tri.v0;
        const edge2: Vec = tri.v2 - tri.v0;
        const tri_cross: Vec = cross(edge1, edge2);
        const tri_area: f32 = 0.5 * sqrt(dot3(tri_cross, tri_cross));
        if (tri_area <= 1.0e-12) {
            priorities[i] = 0.0;
            continue;
        }
        const area_diff: f32 = @max(box.surfaceArea() - tri_area, 0.0);
        const diff: usize = 31 - @clz(codes.lo_code ^ codes.hi_code);
        const weight: f32 = presplit_level_weight[@min(diff, 31)];
        const p: f32 = sqrt(sqrt(area_diff * weight));
        priorities[i] = p;
        total_priority += p;
    }

    var ref_list: ArrayList(PrimRef) = .empty;
    try ref_list.ensureTotalCapacity(scratch, tris.len + presplit_budget);
    var used_presplits: usize = 0;

    // Pass 2: assign proportional power-of-2 fragment counts (Embree `rel_p >= 1`).
    const inv_total_priority: f32 = if (total_priority > 0.0) 1.0 / total_priority else 0.0;
    const budget_f: f32 = _f32(presplit_budget);

    for (tris, 0..) |tri, i| {
        const box: Bounds3 = tri.bounds();
        const p: f32 = priorities[i];
        const rel_p: f32 = budget_f * p * inv_total_priority;
        const remaining_extra: usize = presplit_budget - used_presplits;

        if (rel_p < 1.0 or remaining_extra == 0) {
            try ref_list.append(scratch, .{ .bounds = box, .prim_index = _u32(i) });
            root_cent.extendPoint(box.center2());
            continue;
        }

        const log2_splits: u32 = @trunc(clamp(@ceil(@log2(rel_p)), 1.0, 5.0));
        const pow2_parts: u32 = @as(u32, 1) << @intCast(log2_splits);
        const max_parts_here: u32 = @intCast(@min(@as(usize, max_presplits_per_tri), remaining_extra + 1));
        const target_parts: u32 = @min(pow2_parts, max_parts_here);

        var frags: [max_presplits_per_tri]Bounds3 = undefined;
        var frag_count: usize = 0;
        splitTriangleOnMortonGrid(tri, box, target_parts, grid, &frags, &frag_count);

        if (frag_count > 1) {
            used_presplits += frag_count - 1;
        }
        for (0..frag_count) |f_idx| {
            try ref_list.append(scratch, .{ .bounds = frags[f_idx], .prim_index = _u32(i) });
            root_cent.extendPoint(frags[f_idx].center2());
        }
    }

    out_root_geom.* = root_geom;
    out_root_cent.* = root_cent;
    out_remaining_budget.* = total_extra_budget - used_presplits;
    return ref_list.items;
}

// ============================================================================
// 4c. Embree LOW: 10-Bit Morton LBVH, 4-Pass Radix Sort & SAH Tree Rotations
// ============================================================================

/// Primitive key pair sorted by 4-pass 8-bit LSB radix sort.
pub const MortonPrim = struct {
    code: u32,
    prim_index: u32,
};

/// Linear-time O(N) 4-pass 8-bit LSB radix sort on 30-bit Morton codes.
/// Always leaves the sorted output inside `src` (using `tmp` as ping-pong scratch).
pub fn radixSortMortonPrims(src: []MortonPrim, tmp: []MortonPrim) void {
    assert(tmp.len >= src.len, @src());
    if (src.len <= 1) {
        return;
    }

    var in_buf: []MortonPrim = src;
    var out_buf: []MortonPrim = tmp[0..src.len];
    var swapped_parity: bool = false;

    inline for ([_]u5{ 0, 8, 16, 24 }) |shift| {
        var counts: [256]u32 = @splat(0);
        for (in_buf) |item| {
            counts[(item.code >> shift) & 0xFF] += 1;
        }

        // Fast skip: if all elements share the same byte in this pass, no scatter is needed.
        const first_bucket: usize = (in_buf[0].code >> shift) & 0xFF;
        if (counts[first_bucket] != _u32(in_buf.len)) {
            var offsets: [256]u32 = undefined;
            var running: u32 = 0;
            for (0..256) |b| {
                offsets[b] = running;
                running += counts[b];
            }
            for (in_buf) |item| {
                const bucket: usize = (item.code >> shift) & 0xFF;
                out_buf[offsets[bucket]] = item;
                offsets[bucket] += 1;
            }
            const next_in: []MortonPrim = out_buf;
            out_buf = in_buf;
            in_buf = next_in;
            swapped_parity = !swapped_parity;
        }
    }

    if (swapped_parity) {
        @memcpy(src, in_buf);
    }
}

/// Encode 10-bit-per-axis 30-bit Morton codes inside the tight local centroid box
/// of `items` (matching Embree `MortonCodeMapping`) and radix-sort `items` in place.
fn encodeAndSortMortonPrims(
    tris: []const Triangle,
    items: []MortonPrim,
    tmp: []MortonPrim,
) void {
    if (items.len <= 1) {
        return;
    }
    var cent_box: Bounds3 = Bounds3.empty;
    for (items) |item| {
        cent_box.extendPoint(tris[item.prim_index].bounds().center2());
    }
    const base: Vec = cent_box.lower;
    const diag: Vec = cent_box.upper - cent_box.lower;
    const scale_x: f32 = if (diag[0] > 1.0e-19) (1024.0 * 0.99) / diag[0] else 0.0;
    const scale_y: f32 = if (diag[1] > 1.0e-19) (1024.0 * 0.99) / diag[1] else 0.0;
    const scale_z: f32 = if (diag[2] > 1.0e-19) (1024.0 * 0.99) / diag[2] else 0.0;

    for (items) |*item| {
        const c2: Vec = tris[item.prim_index].bounds().center2();
        const bx: u32 = @trunc(clamp((c2[0] - base[0]) * scale_x, 0.0, 1023.0));
        const by: u32 = @trunc(clamp((c2[1] - base[1]) * scale_y, 0.0, 1023.0));
        const bz: u32 = @trunc(clamp((c2[2] - base[2]) * scale_z, 0.0, 1023.0));
        item.code = morton3D(bx, by, bz);
    }
    radixSortMortonPrims(items, tmp);
}

/// Intermediate binary node built by the `LOW` Morton builder before SAH tree
/// rotations and packing into `BVH2` or 8-wide collapse into `QBVH8`.
const MortonNode = struct {
    bounds: Bounds3,
    left: u32,
    right: u32,
    first: u32,
    count: u32,
    prim_total: u32,

    inline fn isLeaf(self: MortonNode) bool {
        return self.count > 0;
    }
};

const MortonBinaryBuilder = struct {
    scratch: Allocator,
    src_tris: []const Triangle,
    items: []MortonPrim,
    tmp: []MortonPrim,
    max_leaf: u32,
    nodes: ArrayList(MortonNode),

    fn buildRange(
        self: *MortonBinaryBuilder,
        start: u32,
        len: u32,
        depth: u32,
    ) Allocator.Error!u32 {
        const must_leaf: bool = len <= self.max_leaf;
        if (must_leaf) {
            var leaf_box: Bounds3 = Bounds3.empty;
            var k: u32 = 0;
            while (k < len) : (k += 1) {
                leaf_box.extend(self.src_tris[self.items[start + k].prim_index].bounds());
            }
            const idx: u32 = _u32(self.nodes.items.len);
            try self.nodes.append(self.scratch, .{
                .bounds = leaf_box,
                .left = 0,
                .right = 0,
                .first = start,
                .count = len,
                .prim_total = len,
            });
            return idx;
        }

        const sub: []MortonPrim = self.items[start .. start + len];
        var first_code: u32 = sub[0].code;
        var last_code: u32 = sub[len - 1].code;

        // Embree collision handling (`bvh_builder_morton.h`): when all primitives
        // in this range share the exact same 30-bit Morton code, re-encode them
        // inside their tight local centroid bounds to recover 10 fresh bits/axis.
        if (first_code == last_code and depth < max_build_depth) {
            encodeAndSortMortonPrims(self.src_tris, sub, self.tmp[start .. start + len]);
            first_code = sub[0].code;
            last_code = sub[len - 1].code;
        }

        var split_offset: u32 = len / 2;
        if (first_code != last_code and depth < max_build_depth) {
            const leading_same: u32 = @clz(first_code ^ last_code);
            const bit_pos: u5 = @intCast(31 - leading_same);
            const split_mask: u32 = @as(u32, 1) << bit_pos;

            // Binary search for the first element whose `split_mask` bit is 1.
            var lo: u32 = 0;
            var hi: u32 = len;
            while (lo + 1 < hi) {
                const mid: u32 = lo + (hi - lo) / 2;
                if ((sub[mid].code & split_mask) == 0) {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            split_offset = if (hi > 0 and hi < len) hi else len / 2;
        }

        const node_idx: u32 = _u32(self.nodes.items.len);
        try self.nodes.append(self.scratch, .{
            .bounds = Bounds3.empty,
            .left = 0,
            .right = 0,
            .first = 0,
            .count = 0,
            .prim_total = len,
        });

        const left_idx: u32 = try self.buildRange(start, split_offset, depth + 1);
        const right_idx: u32 = try self.buildRange(start + split_offset, len - split_offset, depth + 1);
        const combined: Bounds3 = .merge(self.nodes.items[left_idx].bounds, self.nodes.items[right_idx].bounds);
        self.nodes.items[node_idx] = .{
            .bounds = combined,
            .left = left_idx,
            .right = right_idx,
            .first = 0,
            .count = 0,
            .prim_total = len,
        };
        return node_idx;
    }
};

/// Embree-style bottom-up SAH tree rotations (`kernels/bvh/bvh_rotate.cpp`).
/// Evaluates child-grandchild and cross-grandchild swaps at every internal node,
/// executing whichever single rotation shrinks `area(left) + area(right)` the most
/// while strictly preserving `depth <= max_build_depth`.
pub fn rotateMortonBinaryTree(nodes: []MortonNode, node_idx: u32, depth: u32) u32 {
    const node: MortonNode = nodes[node_idx];
    if (node.isLeaf()) {
        return 0;
    }

    const l_idx: u32 = node.left;
    const r_idx: u32 = node.right;
    var h_left: u32 = rotateMortonBinaryTree(nodes, l_idx, depth + 1);
    var h_right: u32 = rotateMortonBinaryTree(nodes, r_idx, depth + 1);

    const left_node: MortonNode = nodes[l_idx];
    const right_node: MortonNode = nodes[r_idx];
    const base_cost: f32 = left_node.bounds.halfArea() + right_node.bounds.halfArea();

    const RotationKind = enum {
        none,
        l_with_rl,
        l_with_rr,
        r_with_ll,
        r_with_lr,
        ll_with_rl,
        ll_with_rr,
    };

    var best_kind: RotationKind = .none;
    var best_cost: f32 = base_cost - 1.0e-6;

    // 1. Rotate L down into R's subtree (swap L with R.left or R.right).
    if (!right_node.isLeaf() and depth + 2 + h_left <= max_build_depth) {
        const rl: MortonNode = nodes[right_node.left];
        const rr: MortonNode = nodes[right_node.right];
        const cost_l_rl: f32 = rl.bounds.halfArea() + Bounds3.merge(left_node.bounds, rr.bounds).halfArea();
        if (cost_l_rl < best_cost) {
            best_cost = cost_l_rl;
            best_kind = .l_with_rl;
        }
        const cost_l_rr: f32 = rr.bounds.halfArea() + Bounds3.merge(rl.bounds, left_node.bounds).halfArea();
        if (cost_l_rr < best_cost) {
            best_cost = cost_l_rr;
            best_kind = .l_with_rr;
        }
    }

    // 2. Rotate R down into L's subtree (swap R with L.left or L.right).
    if (!left_node.isLeaf() and depth + 2 + h_right <= max_build_depth) {
        const ll: MortonNode = nodes[left_node.left];
        const lr: MortonNode = nodes[left_node.right];
        const cost_r_ll: f32 = Bounds3.merge(right_node.bounds, lr.bounds).halfArea() + ll.bounds.halfArea();
        if (cost_r_ll < best_cost) {
            best_cost = cost_r_ll;
            best_kind = .r_with_ll;
        }
        const cost_r_lr: f32 = Bounds3.merge(ll.bounds, right_node.bounds).halfArea() + lr.bounds.halfArea();
        if (cost_r_lr < best_cost) {
            best_cost = cost_r_lr;
            best_kind = .r_with_lr;
        }
    }

    // 3. Cross-grandchild swaps (never increase depth).
    if (!left_node.isLeaf() and !right_node.isLeaf()) {
        const ll: MortonNode = nodes[left_node.left];
        const lr: MortonNode = nodes[left_node.right];
        const rl: MortonNode = nodes[right_node.left];
        const rr: MortonNode = nodes[right_node.right];

        const cost_ll_rl: f32 = Bounds3.merge(rl.bounds, lr.bounds).halfArea() +
            Bounds3.merge(ll.bounds, rr.bounds).halfArea();
        if (cost_ll_rl < best_cost) {
            best_cost = cost_ll_rl;
            best_kind = .ll_with_rl;
        }
        const cost_ll_rr: f32 = Bounds3.merge(rr.bounds, lr.bounds).halfArea() +
            Bounds3.merge(rl.bounds, ll.bounds).halfArea();
        if (cost_ll_rr < best_cost) {
            best_cost = cost_ll_rr;
            best_kind = .ll_with_rr;
        }
    }

    switch (best_kind) {
        .none => {},
        .l_with_rl => {
            const pulled: u32 = right_node.left;
            nodes[node_idx].left = pulled;
            nodes[r_idx].left = l_idx;
            nodes[r_idx].bounds = Bounds3.merge(nodes[l_idx].bounds, nodes[right_node.right].bounds);
            nodes[r_idx].prim_total = nodes[l_idx].prim_total + nodes[right_node.right].prim_total;
            h_right = @max(h_right, h_left + 1);
        },
        .l_with_rr => {
            const pulled: u32 = right_node.right;
            nodes[node_idx].left = pulled;
            nodes[r_idx].right = l_idx;
            nodes[r_idx].bounds = Bounds3.merge(nodes[right_node.left].bounds, nodes[l_idx].bounds);
            nodes[r_idx].prim_total = nodes[right_node.left].prim_total + nodes[l_idx].prim_total;
            h_right = @max(h_right, h_left + 1);
        },
        .r_with_ll => {
            const pulled: u32 = left_node.left;
            nodes[node_idx].right = pulled;
            nodes[l_idx].left = r_idx;
            nodes[l_idx].bounds = Bounds3.merge(nodes[r_idx].bounds, nodes[left_node.right].bounds);
            nodes[l_idx].prim_total = nodes[r_idx].prim_total + nodes[left_node.right].prim_total;
            h_left = @max(h_left, h_right + 1);
        },
        .r_with_lr => {
            const pulled: u32 = left_node.right;
            nodes[node_idx].right = pulled;
            nodes[l_idx].right = r_idx;
            nodes[l_idx].bounds = Bounds3.merge(nodes[left_node.left].bounds, nodes[r_idx].bounds);
            nodes[l_idx].prim_total = nodes[left_node.left].prim_total + nodes[r_idx].prim_total;
            h_left = @max(h_left, h_right + 1);
        },
        .ll_with_rl => {
            const ll_id: u32 = left_node.left;
            const rl_id: u32 = right_node.left;
            nodes[l_idx].left = rl_id;
            nodes[r_idx].left = ll_id;
            nodes[l_idx].bounds = Bounds3.merge(nodes[rl_id].bounds, nodes[left_node.right].bounds);
            nodes[l_idx].prim_total = nodes[rl_id].prim_total + nodes[left_node.right].prim_total;
            nodes[r_idx].bounds = Bounds3.merge(nodes[ll_id].bounds, nodes[right_node.right].bounds);
            nodes[r_idx].prim_total = nodes[ll_id].prim_total + nodes[right_node.right].prim_total;
        },
        .ll_with_rr => {
            const ll_id: u32 = left_node.left;
            const rr_id: u32 = right_node.right;
            nodes[l_idx].left = rr_id;
            nodes[r_idx].right = ll_id;
            nodes[l_idx].bounds = Bounds3.merge(nodes[rr_id].bounds, nodes[left_node.right].bounds);
            nodes[l_idx].prim_total = nodes[rr_id].prim_total + nodes[left_node.right].prim_total;
            nodes[r_idx].bounds = Bounds3.merge(nodes[right_node.left].bounds, nodes[ll_id].bounds);
            nodes[r_idx].prim_total = nodes[right_node.left].prim_total + nodes[ll_id].prim_total;
        },
    }

    return 1 + @max(h_left, h_right);
}

fn buildRotatedMortonBinary(
    scratch: Allocator,
    tris: []const Triangle,
    max_leaf: u32,
    out_items: *[]MortonPrim,
) Allocator.Error![]MortonNode {
    const items: []MortonPrim = try scratch.alloc(MortonPrim, tris.len);
    const tmp: []MortonPrim = try scratch.alloc(MortonPrim, tris.len);
    for (0..tris.len) |i| {
        items[i] = .{ .code = 0, .prim_index = _u32(i) };
    }
    encodeAndSortMortonPrims(tris, items, tmp);

    var mbuilder: MortonBinaryBuilder = .{
        .scratch = scratch,
        .src_tris = tris,
        .items = items,
        .tmp = tmp,
        .max_leaf = max_leaf,
        .nodes = .empty,
    };
    try mbuilder.nodes.ensureTotalCapacity(scratch, tris.len * 2);
    _ = try mbuilder.buildRange(0, _u32(tris.len), 0);

    // Two bottom-up SAH rotation passes recover much of full SAH quality at ~10% of the build cost.
    _ = rotateMortonBinaryTree(mbuilder.nodes.items, 0, 0);
    _ = rotateMortonBinaryTree(mbuilder.nodes.items, 0, 0);

    out_items.* = items;
    return mbuilder.nodes.items;
}

fn packMortonToBvh2Node(
    gpa: Allocator,
    m_nodes: []const MortonNode,
    m_items: []const MortonPrim,
    src_tris: []const Triangle,
    m_idx: u32,
    out_idx: u32,
    out_nodes: *ArrayList(Bvh2Node),
    out_prims: *ArrayList(Triangle),
) Allocator.Error!void {
    const mn: MortonNode = m_nodes[m_idx];
    if (mn.isLeaf()) {
        const first_prim: u32 = _u32(out_prims.items.len);
        var k: u32 = 0;
        while (k < mn.count) : (k += 1) {
            try out_prims.append(gpa, src_tris[m_items[mn.first + k].prim_index]);
        }
        out_nodes.items[out_idx] = Bvh2Node.packLeaf(mn.bounds, first_prim, mn.count, false);
        return;
    }

    // Place denser child first for faster shadow-ray early exit; strict `parent < child`.
    const c_left: u32 = if (m_nodes[mn.right].prim_total > m_nodes[mn.left].prim_total) mn.right else mn.left;
    const c_right: u32 = if (c_left == mn.left) mn.right else mn.left;

    const child_base: u32 = _u32(out_nodes.items.len);
    try out_nodes.appendNTimes(gpa, Bvh2Node.packInternal(Bounds3.empty, 0), 2);
    out_nodes.items[out_idx] = Bvh2Node.packInternal(mn.bounds, child_base);

    try packMortonToBvh2Node(gpa, m_nodes, m_items, src_tris, c_left, child_base, out_nodes, out_prims);
    try packMortonToBvh2Node(gpa, m_nodes, m_items, src_tris, c_right, child_base + 1, out_nodes, out_prims);
}

/// Recursive state for the SAH / Spatial-Split BVH2 builder.
/// Topological invariant: every parent node is appended strictly before its
/// children (`parent_idx < left_child`), so dynamic `REFIT` updates the entire
/// tree bottom-up in a single reverse linear loop with zero stack.
const Bvh2Builder = struct {
    gpa: Allocator,
    scratch: Allocator,
    src_tris: []const Triangle,
    config: BuildConfig,
    root_area: f32,
    nodes: ArrayList(Bvh2Node),
    ordered_prims: ArrayList(Triangle),

    fn buildNode(
        self: *Bvh2Builder,
        node_idx: u32,
        refs: []PrimRef,
        geom_bounds: Bounds3,
        cent_bounds: Bounds3,
        depth: u32,
        extra_budget: usize,
    ) Allocator.Error!void {
        const prim_count: u32 = _u32(refs.len);
        const must_make_leaf: bool = prim_count <= 1 or depth >= max_build_depth;
        if (must_make_leaf) {
            try self.makeLeaf(node_idx, refs, geom_bounds);
            return;
        }

        const split: ObjectSplit = findBestObjectSplit(refs, cent_bounds, self.config);
        const parent_area: f32 = geom_bounds.halfArea();
        const leaf_cost: f32 = parent_area * self.config.int_cost * sahBlocks(prim_count, self.config.sah_block_size);
        const split_cost: f32 = self.config.trav_cost * parent_area + self.config.int_cost * split.cost;

        const leaf_wins: bool = prim_count <= self.config.max_leaf_prims and
            (!split.valid or leaf_cost <= split_cost);
        if (leaf_wins) {
            try self.makeLeaf(node_idx, refs, geom_bounds);
            return;
        }

        var used_dups: usize = 0;
        var part: SplitPartition = try partitionBestSplit(
            self.scratch,
            self.src_tris,
            refs,
            geom_bounds,
            self.root_area,
            split,
            self.config,
            extra_budget,
            &used_dups,
        );
        const rem_budget: usize = extra_budget - used_dups;

        // Embree convention: place the child with more primitives first so shadow
        // rays (which descend left-first without sorting) terminate faster.
        if (part.right_refs.len > part.left_refs.len) {
            const swapped_refs: []PrimRef = part.left_refs;
            part.left_refs = part.right_refs;
            part.right_refs = swapped_refs;

            const swapped_geom: Bounds3 = part.left_geom;
            part.left_geom = part.right_geom;
            part.right_geom = swapped_geom;

            const swapped_cent: Bounds3 = part.left_cent;
            part.left_cent = part.right_cent;
            part.right_cent = swapped_cent;
        }

        const left_budget: usize = splitSubtreeBudget(rem_budget, part.left_refs.len, part.right_refs.len);
        const right_budget: usize = rem_budget - left_budget;

        // Allocate the two child slots contiguously (`left_child` and `left_child + 1`).
        const left_child: u32 = _u32(self.nodes.items.len);
        try self.nodes.appendNTimes(self.gpa, Bvh2Node.packInternal(Bounds3.empty, 0), 2);
        self.nodes.items[node_idx] = Bvh2Node.packInternal(geom_bounds, left_child);

        try self.buildNode(left_child, part.left_refs, part.left_geom, part.left_cent, depth + 1, left_budget);
        try self.buildNode(left_child + 1, part.right_refs, part.right_geom, part.right_cent, depth + 1, right_budget);
    }

    fn makeLeaf(
        self: *Bvh2Builder,
        node_idx: u32,
        refs: []const PrimRef,
        geom_bounds: Bounds3,
    ) Allocator.Error!void {
        const first_prim: u32 = _u32(self.ordered_prims.items.len);
        for (refs) |ref| {
            try self.ordered_prims.append(self.gpa, self.src_tris[ref.prim_index]);
        }
        self.nodes.items[node_idx] = Bvh2Node.packLeaf(geom_bounds, first_prim, _u32(refs.len), false);
    }
};

/// Compute exact SAH cost, depth, leaf fill, duplication factor, and memory footprint for a `BVH2`.
pub fn computeBvh2Stats(
    nodes: []const Bvh2Node,
    tri_count: u32,
    config: BuildConfig,
) BuildStats {
    if (nodes.len == 0) {
        return .{};
    }
    const root_area: f32 = nodes[0].bounds().halfArea();
    const inv_root_area: f32 = if (root_area > 0.0) 1.0 / root_area else 0.0;

    var stack_node: [max_build_depth + 16]u32 = undefined;
    var stack_depth: [max_build_depth + 16]u32 = undefined;
    var stack_top: usize = 0;
    stack_node[stack_top] = 0;
    stack_depth[stack_top] = 0;
    stack_top += 1;

    var leaf_count: u32 = 0;
    var max_depth: u32 = 0;
    var depth_sum: u64 = 0;
    var leaf_prim_sum: u64 = 0;
    var max_leaf_prims: u32 = 0;
    var sah_cost: f32 = 0.0;

    while (stack_top > 0) {
        stack_top -= 1;
        const idx: u32 = stack_node[stack_top];
        const depth: u32 = stack_depth[stack_top];
        const node: Bvh2Node = nodes[idx];
        const hit_probability: f32 = node.bounds().halfArea() * inv_root_area;

        if (node.isLeaf()) {
            const count: u32 = node.primCount();
            leaf_count += 1;
            max_depth = @max(max_depth, depth);
            depth_sum += depth;
            leaf_prim_sum += count;
            max_leaf_prims = @max(max_leaf_prims, count);
            sah_cost += hit_probability * config.int_cost * sahBlocks(count, config.sah_block_size);
        } else {
            sah_cost += hit_probability * config.trav_cost;
            const left_child: u32 = node.first_child_or_prim;
            assert(stack_top + 2 <= stack_node.len, @src());
            stack_node[stack_top] = left_child + 1;
            stack_depth[stack_top] = depth + 1;
            stack_top += 1;
            stack_node[stack_top] = left_child;
            stack_depth[stack_top] = depth + 1;
            stack_top += 1;
        }
    }

    const denom_leaves: f32 = if (leaf_count > 0) _f32(leaf_count) else 1.0;
    const denom_tris: f32 = if (tri_count > 0) _f32(tri_count) else 1.0;
    return .{
        .tri_count = tri_count,
        .node_count = _u32(nodes.len),
        .leaf_count = leaf_count,
        .max_depth = max_depth,
        .avg_depth = _f32(depth_sum) / denom_leaves,
        .avg_leaf_prims = _f32(leaf_prim_sum) / denom_leaves,
        .max_leaf_prims = max_leaf_prims,
        .sah_cost = sah_cost,
        .duplication_factor = _f32(leaf_prim_sum) / denom_tris,
        .bvh_bytes = nodes.len * @sizeOf(Bvh2Node),
    };
}

/// Build a `BVH2` over `tris` using the quality tier selected in `config.quality`
/// (`.low` Morton LBVH + rotations, `.medium` adaptive 32-bin SAH, or `.high`
/// spatial splits + 1024^3 presplits).
pub fn buildBvh2(
    gpa: Allocator,
    tris: []const Triangle,
    config: BuildConfig,
) Allocator.Error!Bvh2 {
    if (tris.len == 0) {
        return .{
            .nodes = &.{},
            .prims = &.{},
            .root_bounds = Bounds3.empty,
            .stats = .{},
        };
    }

    var scratch_arena: ArenaAllocator = .init(gpa);
    defer scratch_arena.deinit();
    const scratch: Allocator = scratch_arena.allocator();

    if (config.quality == .low) {
        var m_items: []MortonPrim = undefined;
        const max_leaf: u32 = @max(config.max_leaf_prims, 1);
        const m_nodes: []MortonNode = try buildRotatedMortonBinary(scratch, tris, max_leaf, &m_items);

        var out_nodes: ArrayList(Bvh2Node) = .empty;
        var out_prims: ArrayList(Triangle) = .empty;
        errdefer out_nodes.deinit(gpa);
        errdefer out_prims.deinit(gpa);
        try out_nodes.ensureTotalCapacity(gpa, m_nodes.len);
        try out_prims.ensureTotalCapacity(gpa, tris.len);
        try out_nodes.append(gpa, Bvh2Node.packInternal(m_nodes[0].bounds, 0));

        try packMortonToBvh2Node(gpa, m_nodes, m_items, tris, 0, 0, &out_nodes, &out_prims);

        const nodes_slice: []Bvh2Node = try out_nodes.toOwnedSlice(gpa);
        errdefer gpa.free(nodes_slice);
        const prims_slice: []Triangle = try out_prims.toOwnedSlice(gpa);
        return .{
            .nodes = nodes_slice,
            .prims = prims_slice,
            .root_bounds = nodes_slice[0].bounds(),
            .stats = computeBvh2Stats(nodes_slice, _u32(tris.len), config),
        };
    }

    var root_geom: Bounds3 = Bounds3.empty;
    var root_cent: Bounds3 = Bounds3.empty;
    var extra_budget: usize = 0;
    const refs: []PrimRef = try buildInitialRefs(
        scratch,
        tris,
        config,
        &root_geom,
        &root_cent,
        &extra_budget,
    );

    var builder: Bvh2Builder = .{
        .gpa = gpa,
        .scratch = scratch,
        .src_tris = tris,
        .config = config,
        .root_area = root_geom.halfArea(),
        .nodes = .empty,
        .ordered_prims = .empty,
    };
    errdefer builder.nodes.deinit(gpa);
    errdefer builder.ordered_prims.deinit(gpa);

    try builder.nodes.ensureTotalCapacity(gpa, refs.len * 2);
    try builder.ordered_prims.ensureTotalCapacity(gpa, refs.len + extra_budget);
    try builder.nodes.append(gpa, Bvh2Node.packInternal(root_geom, 0));

    try builder.buildNode(0, refs, root_geom, root_cent, 0, extra_budget);

    const nodes_slice: []Bvh2Node = try builder.nodes.toOwnedSlice(gpa);
    errdefer gpa.free(nodes_slice);
    const prims_slice: []Triangle = try builder.ordered_prims.toOwnedSlice(gpa);

    return .{
        .nodes = nodes_slice,
        .prims = prims_slice,
        .root_bounds = root_geom,
        .stats = computeBvh2Stats(nodes_slice, _u32(tris.len), config),
    };
}

/// Topology-preserving bottom-up `BVH2` refit (`REFIT`).
/// Updates every ordered leaf triangle's vertices from `updated_tris` (indexed by
/// `prim_id`), then walks `bvh.nodes` in a single reverse linear pass (`len-1 .. 0`)
/// with zero recursion and zero stack by exploiting the `parent_idx < child_idx` invariant.
pub fn refitBvh2(bvh: *Bvh2, updated_tris: []const Triangle) void {
    if (bvh.nodes.len == 0) {
        return;
    }
    for (bvh.prims) |*tri| {
        const src: Triangle = updated_tris[tri.prim_id];
        tri.v0 = src.v0;
        tri.v1 = src.v1;
        tri.v2 = src.v2;
    }

    var idx: usize = bvh.nodes.len;
    while (idx > 0) {
        idx -= 1;
        const node: *Bvh2Node = &bvh.nodes[idx];
        var box: Bounds3 = Bounds3.empty;
        if (node.isLeaf()) {
            const first: usize = node.first_child_or_prim;
            const count: usize = node.primCount();
            for (bvh.prims[first .. first + count]) |tri| {
                box.extend(tri.bounds());
            }
        } else {
            const left: usize = node.first_child_or_prim;
            box = Bounds3.merge(bvh.nodes[left].bounds(), bvh.nodes[left + 1].bounds());
        }
        node.lower_x = box.lower[0];
        node.lower_y = box.lower[1];
        node.lower_z = box.lower[2];
        node.upper_x = box.upper[0];
        node.upper_y = box.upper[1];
        node.upper_z = box.upper[2];
    }
    bvh.root_bounds = bvh.nodes[0].bounds();
}

// ============================================================================
// 5. Iterative comptime-Specialized BVH2 CPU Traversal
// ============================================================================

/// Iterative zero-recursion BVH2 traversal specialized at `comptime` on
/// `query_kind`, `mode`, and `cull`. Uses near-to-far child ordering for
/// `.closest` queries, skips sorting and exits on first hit for `.occluded`,
/// and records `stack_overflows` rather than silently clamping.
pub fn traceBvh2(
    comptime query_kind: QueryKind,
    comptime mode: RobustMode,
    comptime cull: BackfaceCull,
    bvh: *const Bvh2,
    ray_in: TraceRay,
    out_stats: ?*TraceStats,
) ?Hit {
    if (bvh.nodes.len == 0) {
        return null;
    }

    var ray: TraceRay = ray_in;
    const trav: TravRay = .init(ray);
    var local_stats: TraceStats = .{};

    // Quick root rejection before entering the traversal loop.
    if (intersectSlab(mode, trav, bvh.nodes[0].bounds(), ray.t_near, ray.t_far) == null) {
        local_stats.node_steps += 1;
        if (out_stats) |stats| {
            stats.* = local_stats;
        }
        return null;
    }

    var stack_node: [trace_stack_capacity]u32 = undefined;
    var stack_dist: [trace_stack_capacity]f32 = undefined;
    var stack_top: usize = 0;

    var current_node_idx: u32 = 0;
    var best_hit: ?Hit = null;

    while (true) {
        local_stats.node_steps += 1;
        const node: Bvh2Node = bvh.nodes[current_node_idx];

        if (node.isLeaf()) {
            const first_prim: u32 = node.first_child_or_prim;
            const prim_count: u32 = node.primCount();
            var leaf_offset: u32 = 0;
            while (leaf_offset < prim_count) : (leaf_offset += 1) {
                local_stats.tri_tests += 1;
                const tri: Triangle = bvh.prims[first_prim + leaf_offset];
                if (intersectTriangle(mode, cull, ray, trav.woop, tri.verts())) |tri_hit| {
                    const candidate: Hit = .{
                        .t = tri_hit.t,
                        .u = tri_hit.u,
                        .v = tri_hit.v,
                        .geom_normal = tri_hit.geom_normal,
                        .prim_index = first_prim + leaf_offset,
                        .geom_id = tri.geom_id,
                        .prim_id = tri.prim_id,
                        .material_id = tri.material_id,
                    };
                    if (comptime query_kind == .occluded) {
                        if (out_stats) |stats| {
                            stats.* = local_stats;
                        }
                        return candidate;
                    }
                    ray.t_far = tri_hit.t;
                    best_hit = candidate;
                }
            }
        } else {
            const left_idx: u32 = node.first_child_or_prim;
            const right_idx: u32 = left_idx + 1;
            const hit_left: ?f32 = intersectSlab(mode, trav, bvh.nodes[left_idx].bounds(), ray.t_near, ray.t_far);
            const hit_right: ?f32 = intersectSlab(mode, trav, bvh.nodes[right_idx].bounds(), ray.t_near, ray.t_far);

            const both_children_hit: bool = hit_left != null and hit_right != null;
            if (both_children_hit) {
                const left_dist: f32 = hit_left.?;
                const right_dist: f32 = hit_right.?;
                // Closest queries descend into the nearer child first so `ray.t_far`
                // shrinks early and prunes the farther subtree; occluded rays skip sorting.
                const descend_right: bool = if (comptime query_kind == .occluded)
                    false
                else
                    right_dist < left_dist;
                const near_child: u32 = if (descend_right) right_idx else left_idx;
                const far_child: u32 = if (descend_right) left_idx else right_idx;
                const far_dist: f32 = if (descend_right) left_dist else right_dist;

                if (stack_top < trace_stack_capacity) {
                    stack_node[stack_top] = far_child;
                    stack_dist[stack_top] = far_dist;
                    stack_top += 1;
                } else {
                    local_stats.stack_overflows += 1;
                }
                current_node_idx = near_child;
                continue;
            } else if (hit_left != null) {
                current_node_idx = left_idx;
                continue;
            } else if (hit_right != null) {
                current_node_idx = right_idx;
                continue;
            }
        }

        // Pop the next unpruned node from the stack.
        var found_next: bool = false;
        while (stack_top > 0) {
            stack_top -= 1;
            const entry_dist: f32 = stack_dist[stack_top];
            const still_closer: bool = if (comptime query_kind == .occluded)
                true
            else
                entry_dist <= ray.t_far;
            if (still_closer) {
                current_node_idx = stack_node[stack_top];
                found_next = true;
                break;
            }
        }
        if (!found_next) {
            break;
        }
    }

    if (out_stats) |stats| {
        stats.* = local_stats;
    }
    return best_hit;
}

// ============================================================================
// 5b. Embree QBVH8: 96-Byte Conservative 8-Bit Quantized Wide BVH
// ============================================================================

inline fn packBytes4(b0: u8, b1: u8, b2: u8, b3: u8) u32 {
    return _u32(b0) | (_u32(b1) << 8) | (_u32(b2) << 16) | (_u32(b3) << 24);
}

inline fn extractByte8(lo_word: u32, hi_word: u32, slot: u32) u32 {
    const word: u32 = if (slot < 4) lo_word else hi_word;
    const shift: u5 = @intCast((slot & 3) * 8);
    return (word >> shift) & 0xFF;
}

/// Encode a `QBVH8` leaf slot metadata byte: `prim_count` in `1..7` and
/// `rel_offset` in `0..31` relative to `Qbvh8Node.tri_base_idx`.
pub inline fn encodeQbvh8LeafMeta(prim_count: u32, rel_offset: u32) u8 {
    assert(prim_count >= 1 and prim_count <= 7, @src());
    assert(rel_offset <= 31, @src());
    return @intCast((prim_count << 5) | rel_offset);
}

/// Encode a `QBVH8` internal child slot metadata byte: `child_offset` in `0..7`
/// relative to `Qbvh8Node.child_base_idx`.
pub inline fn encodeQbvh8InternalMeta(child_offset: u32) u8 {
    assert(child_offset < qbvh8_branching, @src());
    return qbvh8_meta_internal_base | _u8(child_offset);
}

pub inline fn isQbvh8LeafMeta(meta: u32) bool {
    return (meta >> 5) != 0;
}

pub inline fn isQbvh8InternalMeta(meta: u32) bool {
    return (meta & qbvh8_meta_internal_mask) == qbvh8_meta_internal_base;
}

pub inline fn qbvh8LeafPrimCount(meta: u32) u32 {
    return meta >> 5;
}

pub inline fn qbvh8LeafPrimOffset(meta: u32) u32 {
    return meta & 0x1F;
}

pub inline fn qbvh8InternalChildOffset(meta: u32) u32 {
    return meta & 0x07;
}

/// Encode a `QBVH8` leaf `(first_prim, prim_count)` into a single 32-bit stack
/// entry so leaves and internal nodes share one compact traversal stack and both
/// receive exact near-to-far `t_far` distance pruning.
pub inline fn packQbvh8LeafStackEntry(first_prim: u32, prim_count: u32) u32 {
    assert(prim_count >= 1 and prim_count <= 7, @src());
    assert(first_prim <= qbvh8_stack_prim_mask, @src());
    return qbvh8_stack_leaf_bit | ((prim_count & 0x7) << 28) | first_prim;
}

/// Compact 96-byte (24 x `u32`, 6 x 16-byte cache-friendly stride) 8-wide
/// quantized BVH node inspired by Embree `QuantizedNode_t<8>` and CWBVH.
///
/// Stores the parent's local quantization grid `(origin, scale)` in 6 floats,
/// two base indices (`child_base_idx` for all <=8 contiguous internal children,
/// `tri_base_idx` for all contiguous leaf triangles), 8 metadata bytes, and
/// 48 quantized 8-bit child AABB planes (`6 planes x 8 children`).
/// Compared to 8 separate 32-byte `BVH2` nodes (256 bytes), one `Qbvh8Node`
/// describes all 8 children in 96 bytes (2.67x smaller per child!).
pub const Qbvh8Node = extern struct {
    origin_x: f32,
    origin_y: f32,
    origin_z: f32,
    scale_x: f32,
    scale_y: f32,
    scale_z: f32,
    child_base_idx: u32,
    tri_base_idx: u32,
    meta_lo: u32,
    meta_hi: u32,
    qlo_x_lo: u32,
    qlo_x_hi: u32,
    qhi_x_lo: u32,
    qhi_x_hi: u32,
    qlo_y_lo: u32,
    qlo_y_hi: u32,
    qhi_y_lo: u32,
    qhi_y_hi: u32,
    qlo_z_lo: u32,
    qlo_z_hi: u32,
    qhi_z_lo: u32,
    qhi_z_hi: u32,
    flags: u32,
    pad: u32,

    pub inline fn slotMeta(self: Qbvh8Node, slot: u32) u32 {
        return extractByte8(self.meta_lo, self.meta_hi, slot);
    }

    /// Dequantize child `slot`'s conservative world-space AABB using non-FMA
    /// `origin + f32(q) * scale` (matches CPU quantization check bit-for-bit).
    pub inline fn slotBounds(self: Qbvh8Node, slot: u32) Bounds3 {
        const qlo_x: f32 = _f32(extractByte8(self.qlo_x_lo, self.qlo_x_hi, slot));
        const qhi_x: f32 = _f32(extractByte8(self.qhi_x_lo, self.qhi_x_hi, slot));
        const qlo_y: f32 = _f32(extractByte8(self.qlo_y_lo, self.qlo_y_hi, slot));
        const qhi_y: f32 = _f32(extractByte8(self.qhi_y_lo, self.qhi_y_hi, slot));
        const qlo_z: f32 = _f32(extractByte8(self.qlo_z_lo, self.qlo_z_hi, slot));
        const qhi_z: f32 = _f32(extractByte8(self.qhi_z_lo, self.qhi_z_hi, slot));
        return .{
            .lower = vec(
                self.origin_x + qlo_x * self.scale_x,
                self.origin_y + qlo_y * self.scale_y,
                self.origin_z + qlo_z * self.scale_z,
            ),
            .upper = vec(
                self.origin_x + qhi_x * self.scale_x,
                self.origin_y + qhi_y * self.scale_y,
                self.origin_z + qhi_z * self.scale_z,
            ),
        };
    }

    /// Encode into 24 raw `u32` words matching `rt_kernels.Buffers.nodes`.
    pub fn toWords(self: Qbvh8Node) [qbvh8_node_words]u32 {
        return .{
            @bitCast(self.origin_x),
            @bitCast(self.origin_y),
            @bitCast(self.origin_z),
            @bitCast(self.scale_x),
            @bitCast(self.scale_y),
            @bitCast(self.scale_z),
            self.child_base_idx,
            self.tri_base_idx,
            self.meta_lo,
            self.meta_hi,
            self.qlo_x_lo,
            self.qlo_x_hi,
            self.qhi_x_lo,
            self.qhi_x_hi,
            self.qlo_y_lo,
            self.qlo_y_hi,
            self.qhi_y_lo,
            self.qhi_y_hi,
            self.qlo_z_lo,
            self.qlo_z_hi,
            self.qhi_z_lo,
            self.qhi_z_hi,
            self.flags,
            self.pad,
        };
    }

    /// Decode from 24 raw `u32` words stored in `rt_kernels.Buffers.nodes`.
    pub inline fn fromWords(words: [qbvh8_node_words]u32) Qbvh8Node {
        return .{
            .origin_x = @bitCast(words[0]),
            .origin_y = @bitCast(words[1]),
            .origin_z = @bitCast(words[2]),
            .scale_x = @bitCast(words[3]),
            .scale_y = @bitCast(words[4]),
            .scale_z = @bitCast(words[5]),
            .child_base_idx = words[6],
            .tri_base_idx = words[7],
            .meta_lo = words[8],
            .meta_hi = words[9],
            .qlo_x_lo = words[10],
            .qlo_x_hi = words[11],
            .qhi_x_lo = words[12],
            .qhi_x_hi = words[13],
            .qlo_y_lo = words[14],
            .qlo_y_hi = words[15],
            .qhi_y_lo = words[16],
            .qhi_y_hi = words[17],
            .qlo_z_lo = words[18],
            .qlo_z_hi = words[19],
            .qhi_z_lo = words[20],
            .qhi_z_hi = words[21],
            .flags = words[22],
            .pad = words[23],
        };
    }
};

comptime {
    if (@sizeOf(Qbvh8Node) != qbvh8_node_words * @sizeOf(u32)) {
        @compileError("Qbvh8Node must be exactly 96 bytes (24 x u32) for GPU packing");
    }
}

/// Output of conservative 8-bit quantization along one axis.
pub const QuantizedAxis = struct {
    origin: f32,
    decode_scale: f32,
    qlo: [qbvh8_branching]u8,
    qhi: [qbvh8_branching]u8,
};

/// Embree conservative 8-bit AABB quantization along one axis
/// (`kernels/bvh/bvh_node_qaabb.h:49-85`), hardened for extreme float scales.
///
/// Guarantees strict containment for every valid child `i < valid_count`:
///   `origin + f32(qlo[i]) * decode_scale <= lowers[i]`
///   `origin + f32(qhi[i]) * decode_scale >= uppers[i]`
/// Unused slots (`i >= valid_count`) are encoded with inverted bounds
/// (`qlo = 255, qhi = 0`) so any slab test rejects them immediately.
pub fn quantizeAxisBounds(
    lowers: [qbvh8_branching]f32,
    uppers: [qbvh8_branching]f32,
    valid_count: usize,
) QuantizedAxis {
    assert(valid_count >= 1 and valid_count <= qbvh8_branching, @src());

    var min_f: f32 = lowers[0];
    var max_f: f32 = uppers[0];
    var i: usize = 1;
    while (i < valid_count) : (i += 1) {
        min_f = @min(min_f, lowers[i]);
        max_f = @max(max_f, uppers[i]);
    }

    // Embree's (1 + 2*ulp) safety factor covers float division rounding.
    const diff: f32 = (1.0 + 2.0 * f32_ulp) * (max_f - min_f);
    const min_decode_scale: f32 = 2.0 * f32_min_normal;
    var decode_scale: f32 = diff / 255.0;
    if (decode_scale < min_decode_scale) {
        decode_scale = min_decode_scale;
    }
    // Guarantee the top grid tick (255) covers `max_f` even at extreme offsets
    // like `1e+12` where adding `255 * decode_scale` to `min_f` loses low bits.
    while (min_f + 255.0 * decode_scale < max_f) {
        decode_scale = decode_scale * (1.0 + 2.0 * f32_ulp) + min_decode_scale;
    }

    // Use `1 / decode_scale` only when finite; for sub-1e-30 spans, `encode_scale = 0`
    // starts at `qlo = qhi = 0` and the exact conservative loop below steps `qhi` up.
    const encode_scale: f32 = if (decode_scale > 1.0e-30) (1.0 / decode_scale) else 0.0;
    var out_qlo: [qbvh8_branching]u8 = @splat(255);
    var out_qhi: [qbvh8_branching]u8 = @splat(0);

    i = 0;
    while (i < valid_count) : (i += 1) {
        var qlo: u32 = @trunc(clamp(@floor((lowers[i] - min_f) * encode_scale), 0.0, 255.0));
        var qhi: u32 = @trunc(clamp(@ceil((uppers[i] - min_f) * encode_scale), 0.0, 255.0));

        // Conservative containment correction (`ilower - 1`, `iupper + 1`):
        // never let rounding pull a quantized box inside the true float AABB.
        while (qlo > 0 and min_f + _f32(qlo) * decode_scale > lowers[i]) {
            qlo -= 1;
        }
        while (qhi < 255 and min_f + _f32(qhi) * decode_scale < uppers[i]) {
            qhi += 1;
        }
        out_qlo[i] = @intCast(qlo);
        out_qhi[i] = @intCast(qhi);
    }

    return .{
        .origin = min_f,
        .decode_scale = decode_scale,
        .qlo = out_qlo,
        .qhi = out_qhi,
    };
}

/// Built 8-wide quantized BVH (`QBVH8`) holding 96-byte nodes and leaf-ordered triangles.
pub const Qbvh8 = struct {
    nodes: []Qbvh8Node,
    prims: []Triangle,
    root_bounds: Bounds3,
    stats: BuildStats,

    pub fn deinit(self: *Qbvh8, gpa: Allocator) void {
        gpa.free(self.nodes);
        gpa.free(self.prims);
        self.* = undefined;
    }

    /// Pack 96-byte `QBVH8` nodes, raw triangle vertices `(v0, v1, v2)`, and
    /// metadata into flat `u32` arrays matching `rt_kernels.Buffers`.
    pub fn packGpuBuffers(
        self: *const Qbvh8,
        out_node_words: []u32,
        out_prim_words: []u32,
        out_meta_words: []u32,
    ) void {
        const node_stride: usize = qbvh8_node_words;
        const vert_stride: usize = tri_vertex_words;
        const meta_stride: usize = tri_meta_words;
        assert(out_node_words.len >= self.nodes.len * node_stride, @src());
        assert(out_prim_words.len >= self.prims.len * vert_stride, @src());
        assert(out_meta_words.len >= self.prims.len * meta_stride, @src());

        for (self.nodes, 0..) |node, node_idx| {
            const words: [qbvh8_node_words]u32 = node.toWords();
            const base: usize = node_idx * node_stride;
            @memcpy(out_node_words[base .. base + node_stride], &words);
        }
        for (self.prims, 0..) |tri, tri_idx| {
            const vert_base: usize = tri_idx * vert_stride;
            out_prim_words[vert_base + 0] = @bitCast(tri.v0[0]);
            out_prim_words[vert_base + 1] = @bitCast(tri.v0[1]);
            out_prim_words[vert_base + 2] = @bitCast(tri.v0[2]);
            out_prim_words[vert_base + 3] = @bitCast(tri.v1[0]);
            out_prim_words[vert_base + 4] = @bitCast(tri.v1[1]);
            out_prim_words[vert_base + 5] = @bitCast(tri.v1[2]);
            out_prim_words[vert_base + 6] = @bitCast(tri.v2[0]);
            out_prim_words[vert_base + 7] = @bitCast(tri.v2[1]);
            out_prim_words[vert_base + 8] = @bitCast(tri.v2[2]);

            const meta_base: usize = tri_idx * meta_stride;
            out_meta_words[meta_base + 0] = tri.prim_id;
            out_meta_words[meta_base + 1] = (tri.material_id & 0xFFFF) | ((tri.geom_id & 0xFFFF) << 16);
        }
    }
};

/// Active child record during Embree's N-ary SAH expansion inside `Qbvh8Builder`.
const WideChild = struct {
    refs: []PrimRef,
    geom_bounds: Bounds3,
    cent_bounds: Bounds3,
    extra_budget: usize,
    is_leaf: bool,
};

/// Direct Embree-style N-ary top-down SAH / Spatial-Split builder for 8-wide quantized `QBVH8`.
const Qbvh8Builder = struct {
    gpa: Allocator,
    scratch: Allocator,
    src_tris: []const Triangle,
    config: BuildConfig,
    root_area: f32,
    nodes: ArrayList(Qbvh8Node),
    ordered_prims: ArrayList(Triangle),

    fn buildNode(
        self: *Qbvh8Builder,
        node_idx: u32,
        refs: []PrimRef,
        geom_bounds: Bounds3,
        cent_bounds: Bounds3,
        depth: u32,
        extra_budget: usize,
    ) Allocator.Error!void {
        // Every leaf in `QBVH8` holds at most `max_leaf <= 4` triangles so up to
        // 8 leaves under one parent span <= 32 triangles (max offset 28 <= 31).
        const max_leaf: u32 = clamp(self.config.max_leaf_prims, 1, default_leaf_size);

        var children: [qbvh8_branching]WideChild = undefined;
        var child_count: usize = 1;
        children[0] = .{
            .refs = refs,
            .geom_bounds = geom_bounds,
            .cent_bounds = cent_bounds,
            .extra_budget = extra_budget,
            .is_leaf = refs.len <= 1,
        };

        // Embree N-ary expansion (`bvh_builder_sah.h`): repeatedly split the
        // non-leaf child with the largest surface area until we fill 8 slots
        // or every remaining child prefers to stay a leaf.
        while (child_count < qbvh8_branching) {
            var best_child_idx: ?usize = null;
            var best_area: f32 = -1.0;
            for (0..child_count) |c_idx| {
                const child: WideChild = children[c_idx];
                if (child.is_leaf or child.refs.len <= 1) {
                    continue;
                }
                const area: f32 = child.geom_bounds.halfArea();
                if (area > best_area) {
                    best_area = area;
                    best_child_idx = c_idx;
                }
            }
            const pick_idx: usize = best_child_idx orelse break;
            const target: WideChild = children[pick_idx];
            const target_count: u32 = _u32(target.refs.len);

            var part: SplitPartition = undefined;
            var used_dups: usize = 0;

            if (depth >= max_build_depth) {
                // Past `max_build_depth`, keep halving via median only until
                // every child has <= `max_leaf` triangles (handles arbitrary
                // coincident-triangle stacks in O(log_8(N)) extra levels).
                if (target_count <= max_leaf) {
                    children[pick_idx].is_leaf = true;
                    continue;
                }
                var left_geom: Bounds3 = Bounds3.empty;
                var left_cent: Bounds3 = Bounds3.empty;
                var right_geom: Bounds3 = Bounds3.empty;
                var right_cent: Bounds3 = Bounds3.empty;
                const split_mid: usize = splitFallbackMedian(
                    target.refs,
                    &left_geom,
                    &left_cent,
                    &right_geom,
                    &right_cent,
                );
                part = .{
                    .left_refs = target.refs[0..split_mid],
                    .right_refs = target.refs[split_mid..],
                    .left_geom = left_geom,
                    .left_cent = left_cent,
                    .right_geom = right_geom,
                    .right_cent = right_cent,
                };
            } else {
                const split: ObjectSplit = findBestObjectSplit(target.refs, target.cent_bounds, self.config);
                const parent_area: f32 = target.geom_bounds.halfArea();
                const leaf_cost: f32 =
                    parent_area * self.config.int_cost * sahBlocks(target_count, self.config.sah_block_size);
                const split_cost: f32 = self.config.trav_cost * parent_area + self.config.int_cost * split.cost;

                // Stop expanding this child when it is small enough for a leaf and
                // splitting would cost more than testing its triangles directly.
                const leaf_wins: bool = target_count <= max_leaf and
                    (!split.valid or leaf_cost <= split_cost);
                if (leaf_wins) {
                    children[pick_idx].is_leaf = true;
                    continue;
                }

                part = try partitionBestSplit(
                    self.scratch,
                    self.src_tris,
                    target.refs,
                    target.geom_bounds,
                    self.root_area,
                    split,
                    self.config,
                    target.extra_budget,
                    &used_dups,
                );
            }

            const rem_budget: usize = target.extra_budget - used_dups;
            const left_budget: usize = splitSubtreeBudget(rem_budget, part.left_refs.len, part.right_refs.len);
            const right_budget: usize = rem_budget - left_budget;

            children[pick_idx] = .{
                .refs = part.left_refs,
                .geom_bounds = part.left_geom,
                .cent_bounds = part.left_cent,
                .extra_budget = left_budget,
                .is_leaf = part.left_refs.len <= 1,
            };
            children[child_count] = .{
                .refs = part.right_refs,
                .geom_bounds = part.right_geom,
                .cent_bounds = part.right_cent,
                .extra_budget = right_budget,
                .is_leaf = part.right_refs.len <= 1,
            };
            child_count += 1;
        }

        // Finalize leaf flags for any child that was still eligible when `child_count`
        // reached 8 (or when the entire scene has <= `max_leaf` triangles).
        for (0..child_count) |c_idx| {
            const count: u32 = _u32(children[c_idx].refs.len);
            if (count <= 1) {
                children[c_idx].is_leaf = true;
            } else if (count <= max_leaf and !children[c_idx].is_leaf) {
                // Keep as leaf only when a leaf beats splitting or depth is capped.
                if (depth >= max_build_depth) {
                    children[c_idx].is_leaf = true;
                } else {
                    const split: ObjectSplit =
                        findBestObjectSplit(children[c_idx].refs, children[c_idx].cent_bounds, self.config);
                    const area: f32 = children[c_idx].geom_bounds.halfArea();
                    const leaf_cost: f32 =
                        area * self.config.int_cost * sahBlocks(count, self.config.sah_block_size);
                    const split_cost: f32 = self.config.trav_cost * area + self.config.int_cost * split.cost;
                    if (!split.valid or leaf_cost <= split_cost) {
                        children[c_idx].is_leaf = true;
                    }
                }
            }
        }

        // Embree shadow-ray optimization: sort children descending by primitive
        // count so dense geometry sits in early slots for faster `.occluded` exit.
        var sort_i: usize = 1;
        while (sort_i < child_count) : (sort_i += 1) {
            const key: WideChild = children[sort_i];
            var j: usize = sort_i;
            while (j > 0 and children[j - 1].refs.len < key.refs.len) : (j -= 1) {
                children[j] = children[j - 1];
            }
            children[j] = key;
        }

        // Pack all leaf triangles contiguously from `tri_base_idx` and count internal children.
        const tri_base_idx: u32 = _u32(self.ordered_prims.items.len);
        var rel_tri_offset: u32 = 0;
        var internal_count: u32 = 0;
        var meta_bytes: [qbvh8_branching]u8 = @splat(qbvh8_meta_empty);
        var internal_slots: [qbvh8_branching]usize = undefined;

        for (0..child_count) |slot| {
            const child: WideChild = children[slot];
            if (child.is_leaf) {
                const count: u32 = _u32(child.refs.len);
                meta_bytes[slot] = encodeQbvh8LeafMeta(count, rel_tri_offset);
                for (child.refs) |ref| {
                    try self.ordered_prims.append(self.gpa, self.src_tris[ref.prim_index]);
                }
                rel_tri_offset += count;
            } else {
                meta_bytes[slot] = encodeQbvh8InternalMeta(internal_count);
                internal_slots[internal_count] = slot;
                internal_count += 1;
            }
        }

        // Allocate all internal child nodes contiguously at `child_base_idx`.
        const child_base_idx: u32 = _u32(self.nodes.items.len);
        if (internal_count > 0) {
            const placeholder: Qbvh8Node = zeroes(Qbvh8Node);
            try self.nodes.appendNTimes(self.gpa, placeholder, internal_count);
        }

        // Quantize child AABBs conservatively along X, Y, Z.
        var lo_x: [qbvh8_branching]f32 = @splat(0.0);
        var hi_x: [qbvh8_branching]f32 = @splat(0.0);
        var lo_y: [qbvh8_branching]f32 = @splat(0.0);
        var hi_y: [qbvh8_branching]f32 = @splat(0.0);
        var lo_z: [qbvh8_branching]f32 = @splat(0.0);
        var hi_z: [qbvh8_branching]f32 = @splat(0.0);
        for (0..child_count) |slot| {
            const box: Bounds3 = children[slot].geom_bounds;
            lo_x[slot] = box.lower[0];
            hi_x[slot] = box.upper[0];
            lo_y[slot] = box.lower[1];
            hi_y[slot] = box.upper[1];
            lo_z[slot] = box.lower[2];
            hi_z[slot] = box.upper[2];
        }
        const qx: QuantizedAxis = quantizeAxisBounds(lo_x, hi_x, child_count);
        const qy: QuantizedAxis = quantizeAxisBounds(lo_y, hi_y, child_count);
        const qz: QuantizedAxis = quantizeAxisBounds(lo_z, hi_z, child_count);

        self.nodes.items[node_idx] = .{
            .origin_x = qx.origin,
            .origin_y = qy.origin,
            .origin_z = qz.origin,
            .scale_x = qx.decode_scale,
            .scale_y = qy.decode_scale,
            .scale_z = qz.decode_scale,
            .child_base_idx = child_base_idx,
            .tri_base_idx = tri_base_idx,
            .meta_lo = packBytes4(meta_bytes[0], meta_bytes[1], meta_bytes[2], meta_bytes[3]),
            .meta_hi = packBytes4(meta_bytes[4], meta_bytes[5], meta_bytes[6], meta_bytes[7]),
            .qlo_x_lo = packBytes4(qx.qlo[0], qx.qlo[1], qx.qlo[2], qx.qlo[3]),
            .qlo_x_hi = packBytes4(qx.qlo[4], qx.qlo[5], qx.qlo[6], qx.qlo[7]),
            .qhi_x_lo = packBytes4(qx.qhi[0], qx.qhi[1], qx.qhi[2], qx.qhi[3]),
            .qhi_x_hi = packBytes4(qx.qhi[4], qx.qhi[5], qx.qhi[6], qx.qhi[7]),
            .qlo_y_lo = packBytes4(qy.qlo[0], qy.qlo[1], qy.qlo[2], qy.qlo[3]),
            .qlo_y_hi = packBytes4(qy.qlo[4], qy.qlo[5], qy.qlo[6], qy.qlo[7]),
            .qhi_y_lo = packBytes4(qy.qhi[0], qy.qhi[1], qy.qhi[2], qy.qhi[3]),
            .qhi_y_hi = packBytes4(qy.qhi[4], qy.qhi[5], qy.qhi[6], qy.qhi[7]),
            .qlo_z_lo = packBytes4(qz.qlo[0], qz.qlo[1], qz.qlo[2], qz.qlo[3]),
            .qlo_z_hi = packBytes4(qz.qlo[4], qz.qlo[5], qz.qlo[6], qz.qlo[7]),
            .qhi_z_lo = packBytes4(qz.qhi[0], qz.qhi[1], qz.qhi[2], qz.qhi[3]),
            .qhi_z_hi = packBytes4(qz.qhi[4], qz.qhi[5], qz.qhi[6], qz.qhi[7]),
            .flags = 0,
            .pad = 0,
        };

        for (0..internal_count) |k_idx| {
            const slot: usize = internal_slots[k_idx];
            const child: WideChild = children[slot];
            try self.buildNode(
                child_base_idx + _u32(k_idx),
                child.refs,
                child.geom_bounds,
                child.cent_bounds,
                depth + 1,
                child.extra_budget,
            );
        }
    }
};

/// Collapse a rotated binary `MortonNode` tree (`LOW` quality) into an 8-wide
/// quantized `QBVH8` by repeatedly expanding the largest-surface-area internal
/// binary child until 8 slots fill or only leaves remain.
fn collapseMortonToQbvh8Node(
    gpa: Allocator,
    m_nodes: []const MortonNode,
    m_items: []const MortonPrim,
    src_tris: []const Triangle,
    m_idx: u32,
    out_idx: u32,
    out_nodes: *ArrayList(Qbvh8Node),
    out_prims: *ArrayList(Triangle),
) Allocator.Error!void {
    var slot_nodes: [qbvh8_branching]u32 = undefined;
    var child_count: usize = 1;
    slot_nodes[0] = m_idx;

    while (child_count < qbvh8_branching) {
        var best_slot: ?usize = null;
        var best_area: f32 = -1.0;
        for (0..child_count) |s_idx| {
            const mn: MortonNode = m_nodes[slot_nodes[s_idx]];
            if (mn.isLeaf()) {
                continue;
            }
            const area: f32 = mn.bounds.halfArea();
            if (area > best_area) {
                best_area = area;
                best_slot = s_idx;
            }
        }
        const pick: usize = best_slot orelse break;
        const parent: MortonNode = m_nodes[slot_nodes[pick]];
        slot_nodes[pick] = parent.left;
        slot_nodes[child_count] = parent.right;
        child_count += 1;
    }

    // Sort descending by primitive count for shadow-ray early exit.
    var sort_i: usize = 1;
    while (sort_i < child_count) : (sort_i += 1) {
        const key_idx: u32 = slot_nodes[sort_i];
        const key_prims: u32 = m_nodes[key_idx].prim_total;
        var j: usize = sort_i;
        while (j > 0 and m_nodes[slot_nodes[j - 1]].prim_total < key_prims) : (j -= 1) {
            slot_nodes[j] = slot_nodes[j - 1];
        }
        slot_nodes[j] = key_idx;
    }

    const tri_base_idx: u32 = _u32(out_prims.items.len);
    var rel_tri_offset: u32 = 0;
    var internal_count: u32 = 0;
    var meta_bytes: [qbvh8_branching]u8 = @splat(qbvh8_meta_empty);
    var internal_m_indices: [qbvh8_branching]u32 = undefined;

    for (0..child_count) |slot| {
        const mn: MortonNode = m_nodes[slot_nodes[slot]];
        if (mn.isLeaf()) {
            meta_bytes[slot] = encodeQbvh8LeafMeta(mn.count, rel_tri_offset);
            var k: u32 = 0;
            while (k < mn.count) : (k += 1) {
                try out_prims.append(gpa, src_tris[m_items[mn.first + k].prim_index]);
            }
            rel_tri_offset += mn.count;
        } else {
            meta_bytes[slot] = encodeQbvh8InternalMeta(internal_count);
            internal_m_indices[internal_count] = slot_nodes[slot];
            internal_count += 1;
        }
    }

    const child_base_idx: u32 = _u32(out_nodes.items.len);
    if (internal_count > 0) {
        try out_nodes.appendNTimes(gpa, zeroes(Qbvh8Node), internal_count);
    }

    var lo_x: [qbvh8_branching]f32 = @splat(0.0);
    var hi_x: [qbvh8_branching]f32 = @splat(0.0);
    var lo_y: [qbvh8_branching]f32 = @splat(0.0);
    var hi_y: [qbvh8_branching]f32 = @splat(0.0);
    var lo_z: [qbvh8_branching]f32 = @splat(0.0);
    var hi_z: [qbvh8_branching]f32 = @splat(0.0);
    for (0..child_count) |slot| {
        const box: Bounds3 = m_nodes[slot_nodes[slot]].bounds;
        lo_x[slot] = box.lower[0];
        hi_x[slot] = box.upper[0];
        lo_y[slot] = box.lower[1];
        hi_y[slot] = box.upper[1];
        lo_z[slot] = box.lower[2];
        hi_z[slot] = box.upper[2];
    }
    const qx: QuantizedAxis = quantizeAxisBounds(lo_x, hi_x, child_count);
    const qy: QuantizedAxis = quantizeAxisBounds(lo_y, hi_y, child_count);
    const qz: QuantizedAxis = quantizeAxisBounds(lo_z, hi_z, child_count);

    out_nodes.items[out_idx] = .{
        .origin_x = qx.origin,
        .origin_y = qy.origin,
        .origin_z = qz.origin,
        .scale_x = qx.decode_scale,
        .scale_y = qy.decode_scale,
        .scale_z = qz.decode_scale,
        .child_base_idx = child_base_idx,
        .tri_base_idx = tri_base_idx,
        .meta_lo = packBytes4(meta_bytes[0], meta_bytes[1], meta_bytes[2], meta_bytes[3]),
        .meta_hi = packBytes4(meta_bytes[4], meta_bytes[5], meta_bytes[6], meta_bytes[7]),
        .qlo_x_lo = packBytes4(qx.qlo[0], qx.qlo[1], qx.qlo[2], qx.qlo[3]),
        .qlo_x_hi = packBytes4(qx.qlo[4], qx.qlo[5], qx.qlo[6], qx.qlo[7]),
        .qhi_x_lo = packBytes4(qx.qhi[0], qx.qhi[1], qx.qhi[2], qx.qhi[3]),
        .qhi_x_hi = packBytes4(qx.qhi[4], qx.qhi[5], qx.qhi[6], qx.qhi[7]),
        .qlo_y_lo = packBytes4(qy.qlo[0], qy.qlo[1], qy.qlo[2], qy.qlo[3]),
        .qlo_y_hi = packBytes4(qy.qlo[4], qy.qlo[5], qy.qlo[6], qy.qlo[7]),
        .qhi_y_lo = packBytes4(qy.qhi[0], qy.qhi[1], qy.qhi[2], qy.qhi[3]),
        .qhi_y_hi = packBytes4(qy.qhi[4], qy.qhi[5], qy.qhi[6], qy.qhi[7]),
        .qlo_z_lo = packBytes4(qz.qlo[0], qz.qlo[1], qz.qlo[2], qz.qlo[3]),
        .qlo_z_hi = packBytes4(qz.qlo[4], qz.qlo[5], qz.qlo[6], qz.qlo[7]),
        .qhi_z_lo = packBytes4(qz.qhi[0], qz.qhi[1], qz.qhi[2], qz.qhi[3]),
        .qhi_z_hi = packBytes4(qz.qhi[4], qz.qhi[5], qz.qhi[6], qz.qhi[7]),
        .flags = 0,
        .pad = 0,
    };

    for (0..internal_count) |k_idx| {
        try collapseMortonToQbvh8Node(
            gpa,
            m_nodes,
            m_items,
            src_tris,
            internal_m_indices[k_idx],
            child_base_idx + _u32(k_idx),
            out_nodes,
            out_prims,
        );
    }
}

fn countInternalChildrenQbvh8(node: Qbvh8Node) u32 {
    var count: u32 = 0;
    var slot: u32 = 0;
    while (slot < qbvh8_branching) : (slot += 1) {
        if (isQbvh8InternalMeta(node.slotMeta(slot))) {
            count += 1;
        }
    }
    return count;
}

/// DFS subtree copy helper used by `layoutLargeNodesQbvh8` below the hot prefix.
fn copySubtreeDfsQbvh8(
    old_nodes: []const Qbvh8Node,
    new_nodes: *ArrayList(Qbvh8Node),
    gpa: Allocator,
    old_idx: u32,
    new_idx: u32,
) Allocator.Error!void {
    const src: Qbvh8Node = old_nodes[old_idx];
    const internal_count: u32 = countInternalChildrenQbvh8(src);
    if (internal_count == 0) {
        return;
    }
    const new_child_base: u32 = _u32(new_nodes.items.len);
    new_nodes.items[new_idx].child_base_idx = new_child_base;
    var k: u32 = 0;
    while (k < internal_count) : (k += 1) {
        try new_nodes.append(gpa, old_nodes[src.child_base_idx + k]);
    }
    k = 0;
    while (k < internal_count) : (k += 1) {
        try copySubtreeDfsQbvh8(old_nodes, new_nodes, gpa, src.child_base_idx + k, new_child_base + k);
    }
}

/// Embree-style `layoutLargeNodes(max(8, floor(N * 0.005)))` (`kernels/bvh/bvh.cpp:52`).
/// Packs the hottest upper nodes contiguously in BFS order at `nodes[0..hot]` so
/// every primary and shadow ray hits warm L1/L2 cache lines at the top of the tree,
/// then lays out each deeper subtree tightly in DFS order while keeping every
/// parent's internal children strictly contiguous and preserving `parent < child`.
pub fn layoutLargeNodesQbvh8(
    gpa: Allocator,
    old_nodes: []const Qbvh8Node,
    hot_node_budget: usize,
) Allocator.Error![]Qbvh8Node {
    if (old_nodes.len <= 1) {
        return gpa.dupe(Qbvh8Node, old_nodes);
    }
    var scratch_arena: ArenaAllocator = .init(gpa);
    defer scratch_arena.deinit();
    const scratch: Allocator = scratch_arena.allocator();

    const Pair = struct { old_idx: u32, new_idx: u32 };
    var queue: ArrayList(Pair) = .empty;
    try queue.ensureTotalCapacity(scratch, old_nodes.len);

    var new_nodes: ArrayList(Qbvh8Node) = .empty;
    errdefer new_nodes.deinit(gpa);
    try new_nodes.ensureTotalCapacity(gpa, old_nodes.len);

    try new_nodes.append(gpa, old_nodes[0]);
    try queue.append(scratch, .{ .old_idx = 0, .new_idx = 0 });

    var head: usize = 0;
    while (head < queue.items.len and new_nodes.items.len < hot_node_budget) {
        const pair: Pair = queue.items[head];
        head += 1;
        const src: Qbvh8Node = old_nodes[pair.old_idx];
        const internal_count: u32 = countInternalChildrenQbvh8(src);
        if (internal_count == 0) {
            continue;
        }
        const new_child_base: u32 = _u32(new_nodes.items.len);
        new_nodes.items[pair.new_idx].child_base_idx = new_child_base;
        var k: u32 = 0;
        while (k < internal_count) : (k += 1) {
            const old_child: u32 = src.child_base_idx + k;
            const new_child: u32 = new_child_base + k;
            try new_nodes.append(gpa, old_nodes[old_child]);
            try queue.append(scratch, .{ .old_idx = old_child, .new_idx = new_child });
        }
    }

    // Lay out every remaining frontier subtree tightly in DFS order.
    while (head < queue.items.len) : (head += 1) {
        const pair: Pair = queue.items[head];
        try copySubtreeDfsQbvh8(old_nodes, &new_nodes, gpa, pair.old_idx, pair.new_idx);
    }

    assert(new_nodes.items.len == old_nodes.len, @src());
    return new_nodes.toOwnedSlice(gpa);
}

/// Compute exact SAH cost, depth, leaf fill, duplication factor, and memory footprint for a `QBVH8`.
pub fn computeQbvh8Stats(
    nodes: []const Qbvh8Node,
    root_bounds: Bounds3,
    tri_count: u32,
    config: BuildConfig,
) BuildStats {
    if (nodes.len == 0) {
        return .{};
    }
    const root_area: f32 = root_bounds.halfArea();
    const inv_root_area: f32 = if (root_area > 0.0) 1.0 / root_area else 0.0;

    var stack_node: [512]u32 = undefined;
    var stack_depth: [512]u32 = undefined;
    var stack_area: [512]f32 = undefined;
    var stack_top: usize = 0;
    stack_node[0] = 0;
    stack_depth[0] = 0;
    stack_area[0] = root_area;
    stack_top = 1;

    var leaf_count: u32 = 0;
    var max_depth: u32 = 0;
    var depth_sum: u64 = 0;
    var leaf_prim_sum: u64 = 0;
    var max_leaf_prims: u32 = 0;
    var sah_cost: f32 = 0.0;

    while (stack_top > 0) {
        stack_top -= 1;
        const idx: u32 = stack_node[stack_top];
        const depth: u32 = stack_depth[stack_top];
        const node_area: f32 = stack_area[stack_top];
        const node: Qbvh8Node = nodes[idx];

        sah_cost += (node_area * inv_root_area) * config.trav_cost;

        var slot: u32 = 0;
        while (slot < qbvh8_branching) : (slot += 1) {
            const meta: u32 = node.slotMeta(slot);
            if (meta == qbvh8_meta_empty) {
                continue;
            }
            const child_area: f32 = node.slotBounds(slot).halfArea();
            if (isQbvh8LeafMeta(meta)) {
                const count: u32 = qbvh8LeafPrimCount(meta);
                const leaf_depth: u32 = depth + 1;
                leaf_count += 1;
                max_depth = @max(max_depth, leaf_depth);
                depth_sum += leaf_depth;
                leaf_prim_sum += count;
                max_leaf_prims = @max(max_leaf_prims, count);
                sah_cost += (child_area * inv_root_area) * config.int_cost * sahBlocks(count, config.sah_block_size);
            } else if (isQbvh8InternalMeta(meta)) {
                const child_idx: u32 = node.child_base_idx + qbvh8InternalChildOffset(meta);
                assert(stack_top < stack_node.len, @src());
                stack_node[stack_top] = child_idx;
                stack_depth[stack_top] = depth + 1;
                stack_area[stack_top] = child_area;
                stack_top += 1;
            }
        }
    }

    const denom_leaves: f32 = if (leaf_count > 0) _f32(leaf_count) else 1.0;
    const denom_tris: f32 = if (tri_count > 0) _f32(tri_count) else 1.0;
    return .{
        .tri_count = tri_count,
        .node_count = _u32(nodes.len),
        .leaf_count = leaf_count,
        .max_depth = max_depth,
        .avg_depth = _f32(depth_sum) / denom_leaves,
        .avg_leaf_prims = _f32(leaf_prim_sum) / denom_leaves,
        .max_leaf_prims = max_leaf_prims,
        .sah_cost = sah_cost,
        .duplication_factor = _f32(leaf_prim_sum) / denom_tris,
        .bvh_bytes = nodes.len * @sizeOf(Qbvh8Node),
    };
}

/// Build an Embree-style conservative 8-bit quantized 8-wide `QBVH8` over `tris`
/// using `config.quality` (`.low` Morton + rotations, `.medium` adaptive SAH, or
/// `.high` 16-bin spatial splits + 1024^3 presplits), including descending
/// primitive-count child sorting and `layoutLargeNodes(0.5%)`.
pub fn buildQbvh8(
    gpa: Allocator,
    tris: []const Triangle,
    config: BuildConfig,
) Allocator.Error!Qbvh8 {
    if (tris.len == 0) {
        return .{
            .nodes = &.{},
            .prims = &.{},
            .root_bounds = Bounds3.empty,
            .stats = .{},
        };
    }

    var scratch_arena: ArenaAllocator = .init(gpa);
    defer scratch_arena.deinit();
    const scratch: Allocator = scratch_arena.allocator();

    const hot_budget_raw: usize = @trunc(@floor(_f32(tris.len) * 0.005));
    const hot_budget: usize = @max(hot_budget_raw, 8);

    if (config.quality == .low) {
        var m_items: []MortonPrim = undefined;
        const max_leaf: u32 = clamp(config.max_leaf_prims, 1, default_leaf_size);
        const m_nodes: []MortonNode = try buildRotatedMortonBinary(scratch, tris, max_leaf, &m_items);

        var raw_nodes: ArrayList(Qbvh8Node) = .empty;
        var out_prims: ArrayList(Triangle) = .empty;
        errdefer raw_nodes.deinit(gpa);
        errdefer out_prims.deinit(gpa);
        try raw_nodes.ensureTotalCapacity(gpa, @max(tris.len / 2, 16));
        try out_prims.ensureTotalCapacity(gpa, tris.len);
        try raw_nodes.append(gpa, zeroes(Qbvh8Node));

        try collapseMortonToQbvh8Node(gpa, m_nodes, m_items, tris, 0, 0, &raw_nodes, &out_prims);

        const laid_out_nodes: []Qbvh8Node = try layoutLargeNodesQbvh8(gpa, raw_nodes.items, hot_budget);
        raw_nodes.deinit(gpa);
        errdefer gpa.free(laid_out_nodes);
        const prims_slice: []Triangle = try out_prims.toOwnedSlice(gpa);
        const root_geom: Bounds3 = m_nodes[0].bounds;

        return .{
            .nodes = laid_out_nodes,
            .prims = prims_slice,
            .root_bounds = root_geom,
            .stats = computeQbvh8Stats(laid_out_nodes, root_geom, _u32(tris.len), config),
        };
    }

    var root_geom: Bounds3 = Bounds3.empty;
    var root_cent: Bounds3 = Bounds3.empty;
    var extra_budget: usize = 0;
    const refs: []PrimRef = try buildInitialRefs(
        scratch,
        tris,
        config,
        &root_geom,
        &root_cent,
        &extra_budget,
    );

    var builder: Qbvh8Builder = .{
        .gpa = gpa,
        .scratch = scratch,
        .src_tris = tris,
        .config = config,
        .root_area = root_geom.halfArea(),
        .nodes = .empty,
        .ordered_prims = .empty,
    };
    errdefer builder.nodes.deinit(gpa);
    errdefer builder.ordered_prims.deinit(gpa);

    try builder.nodes.ensureTotalCapacity(gpa, @max(refs.len / 2, 16));
    try builder.ordered_prims.ensureTotalCapacity(gpa, refs.len + extra_budget);
    try builder.nodes.append(gpa, zeroes(Qbvh8Node));

    try builder.buildNode(0, refs, root_geom, root_cent, 0, extra_budget);

    const laid_out_nodes: []Qbvh8Node = try layoutLargeNodesQbvh8(gpa, builder.nodes.items, hot_budget);
    builder.nodes.deinit(gpa);
    errdefer gpa.free(laid_out_nodes);

    const prims_slice: []Triangle = try builder.ordered_prims.toOwnedSlice(gpa);

    return .{
        .nodes = laid_out_nodes,
        .prims = prims_slice,
        .root_bounds = root_geom,
        .stats = computeQbvh8Stats(laid_out_nodes, root_geom, _u32(tris.len), config),
    };
}

/// Topology-preserving bottom-up `QBVH8` refit (`REFIT`).
/// Updates every ordered leaf triangle's vertices from `updated_tris` (indexed by
/// `prim_id`), then walks `bvh.nodes` in a single reverse linear pass (`len-1 .. 0`)
/// with zero recursion and zero stack by exploiting the strict `parent_idx < child_idx`
/// invariant guaranteed by both `Qbvh8Builder` and `layoutLargeNodesQbvh8`.
/// `scratch_bounds` must have length `>= bvh.nodes.len` (reusable across frames for zero allocations).
pub fn refitQbvh8(
    bvh: *Qbvh8,
    updated_tris: []const Triangle,
    scratch_bounds: []Bounds3,
) void {
    if (bvh.nodes.len == 0) {
        return;
    }
    assert(scratch_bounds.len >= bvh.nodes.len, @src());

    for (bvh.prims) |*tri| {
        const src: Triangle = updated_tris[tri.prim_id];
        tri.v0 = src.v0;
        tri.v1 = src.v1;
        tri.v2 = src.v2;
    }

    var idx: usize = bvh.nodes.len;
    while (idx > 0) {
        idx -= 1;
        const node: *Qbvh8Node = &bvh.nodes[idx];
        var my_box: Bounds3 = Bounds3.empty;
        var valid_count: usize = 0;

        var lo_x: [qbvh8_branching]f32 = @splat(0.0);
        var hi_x: [qbvh8_branching]f32 = @splat(0.0);
        var lo_y: [qbvh8_branching]f32 = @splat(0.0);
        var hi_y: [qbvh8_branching]f32 = @splat(0.0);
        var lo_z: [qbvh8_branching]f32 = @splat(0.0);
        var hi_z: [qbvh8_branching]f32 = @splat(0.0);

        var slot: u32 = 0;
        while (slot < qbvh8_branching) : (slot += 1) {
            const meta: u32 = node.slotMeta(slot);
            if (meta == qbvh8_meta_empty) {
                break;
            }
            var child_box: Bounds3 = Bounds3.empty;
            if (isQbvh8LeafMeta(meta)) {
                const first: usize = node.tri_base_idx + qbvh8LeafPrimOffset(meta);
                const count: usize = qbvh8LeafPrimCount(meta);
                for (bvh.prims[first .. first + count]) |tri| {
                    child_box.extend(tri.bounds());
                }
            } else if (isQbvh8InternalMeta(meta)) {
                const child_idx: usize = node.child_base_idx + qbvh8InternalChildOffset(meta);
                child_box = scratch_bounds[child_idx];
            }
            lo_x[slot] = child_box.lower[0];
            hi_x[slot] = child_box.upper[0];
            lo_y[slot] = child_box.lower[1];
            hi_y[slot] = child_box.upper[1];
            lo_z[slot] = child_box.lower[2];
            hi_z[slot] = child_box.upper[2];
            my_box.extend(child_box);
            valid_count += 1;
        }

        if (valid_count > 0) {
            const qx: QuantizedAxis = quantizeAxisBounds(lo_x, hi_x, valid_count);
            const qy: QuantizedAxis = quantizeAxisBounds(lo_y, hi_y, valid_count);
            const qz: QuantizedAxis = quantizeAxisBounds(lo_z, hi_z, valid_count);
            node.origin_x = qx.origin;
            node.origin_y = qy.origin;
            node.origin_z = qz.origin;
            node.scale_x = qx.decode_scale;
            node.scale_y = qy.decode_scale;
            node.scale_z = qz.decode_scale;
            node.qlo_x_lo = packBytes4(qx.qlo[0], qx.qlo[1], qx.qlo[2], qx.qlo[3]);
            node.qlo_x_hi = packBytes4(qx.qlo[4], qx.qlo[5], qx.qlo[6], qx.qlo[7]);
            node.qhi_x_lo = packBytes4(qx.qhi[0], qx.qhi[1], qx.qhi[2], qx.qhi[3]);
            node.qhi_x_hi = packBytes4(qx.qhi[4], qx.qhi[5], qx.qhi[6], qx.qhi[7]);
            node.qlo_y_lo = packBytes4(qy.qlo[0], qy.qlo[1], qy.qlo[2], qy.qlo[3]);
            node.qlo_y_hi = packBytes4(qy.qlo[4], qy.qlo[5], qy.qlo[6], qy.qlo[7]);
            node.qhi_y_lo = packBytes4(qy.qhi[0], qy.qhi[1], qy.qhi[2], qy.qhi[3]);
            node.qhi_y_hi = packBytes4(qy.qhi[4], qy.qhi[5], qy.qhi[6], qy.qhi[7]);
            node.qlo_z_lo = packBytes4(qz.qlo[0], qz.qlo[1], qz.qlo[2], qz.qlo[3]);
            node.qlo_z_hi = packBytes4(qz.qlo[4], qz.qlo[5], qz.qlo[6], qz.qlo[7]);
            node.qhi_z_lo = packBytes4(qz.qhi[0], qz.qhi[1], qz.qhi[2], qz.qhi[3]);
            node.qhi_z_hi = packBytes4(qz.qhi[4], qz.qhi[5], qz.qhi[6], qz.qhi[7]);
        }
        scratch_bounds[idx] = my_box;
    }

    bvh.root_bounds = scratch_bounds[0];
}

const V8f = @Vector(qbvh8_branching, f32);
const V8u8 = @Vector(qbvh8_branching, u8);
const V8b = @Vector(qbvh8_branching, bool);

inline fn unpackBytes8F32(lo_word: u32, hi_word: u32) V8f {
    const bytes: [qbvh8_branching]u8 = @bitCast([2]u32{ lo_word, hi_word });
    const v_u8: V8u8 = bytes;
    return @floatFromInt(v_u8);
}

/// Vectorized 8-wide `QBVH8` child-slab test using Zig's portable `@Vector(8, f32)`.
/// Evaluates all 8 conservative quantized child AABBs simultaneously (compiling
/// directly to AVX2 / SSE / NEON with zero target-specific intrinsics) and returns
/// an 8-bit hit bitmask plus the 8 entry distances in `out_t_enter`.
/// Bit-identical to evaluating `slotBounds` + `intersectSlab` per slot.
pub inline fn intersectQbvh8NodeSimd(
    comptime mode: RobustMode,
    node: Qbvh8Node,
    trav: TravRay,
    t_near: f32,
    t_far: f32,
    out_t_enter: *[qbvh8_branching]f32,
) u8 {
    const meta_bytes: [qbvh8_branching]u8 = @bitCast([2]u32{ node.meta_lo, node.meta_hi });
    const meta_vec: V8u8 = meta_bytes;
    var valid_mask: V8b = meta_vec != @as(V8u8, @splat(qbvh8_meta_empty));

    var t_enter: V8f = @splat(t_near);
    var t_exit: V8f = @splat(t_far);

    inline for (Axis.all) |axis| {
        const origin_node: V8f = @splat(switch (axis) {
            .x => node.origin_x,
            .y => node.origin_y,
            .z => node.origin_z,
        });
        const scale_node: V8f = @splat(switch (axis) {
            .x => node.scale_x,
            .y => node.scale_y,
            .z => node.scale_z,
        });
        const qlo_lo: u32 = switch (axis) {
            .x => node.qlo_x_lo,
            .y => node.qlo_y_lo,
            .z => node.qlo_z_lo,
        };
        const qlo_hi: u32 = switch (axis) {
            .x => node.qlo_x_hi,
            .y => node.qlo_y_hi,
            .z => node.qlo_z_hi,
        };
        const qhi_lo: u32 = switch (axis) {
            .x => node.qhi_x_lo,
            .y => node.qhi_y_lo,
            .z => node.qhi_z_lo,
        };
        const qhi_hi: u32 = switch (axis) {
            .x => node.qhi_x_hi,
            .y => node.qhi_y_hi,
            .z => node.qhi_z_hi,
        };

        if (comptime mode == .fast_moeller) {
            const box_lower: V8f = origin_node + unpackBytes8F32(qlo_lo, qlo_hi) * scale_node;
            const box_upper: V8f = origin_node + unpackBytes8F32(qhi_lo, qhi_hi) * scale_node;
            const inv_d: V8f = @splat(axis.get(trav.inv_dir));
            const neg_org_inv: V8f = @splat(axis.get(trav.neg_origin_times_inv_dir));
            const t0: V8f = box_lower * inv_d + neg_org_inv;
            const t1: V8f = box_upper * inv_d + neg_org_inv;
            const axis_enter: V8f = @min(t0, t1);
            const axis_exit: V8f = @max(t0, t1);
            t_enter = @max(t_enter, axis_enter);
            t_exit = @min(t_exit, axis_exit);
        } else {
            const dir_coord: f32 = axis.get(trav.dir);
            const org_v: V8f = @splat(axis.get(trav.origin));
            if (dir_coord == 0.0) {
                const box_lower: V8f = origin_node + unpackBytes8F32(qlo_lo, qlo_hi) * scale_node;
                const box_upper: V8f = origin_node + unpackBytes8F32(qhi_lo, qhi_hi) * scale_node;
                const inside: V8b = (org_v >= box_lower) & (org_v <= box_upper);
                valid_mask = valid_mask & inside;
            } else {
                const inv_near_scalar: f32 = axis.get(trav.robust_inv_dir_near);
                const inv_far_scalar: f32 = axis.get(trav.robust_inv_dir_far);
                const ray_goes_positive: bool = inv_near_scalar >= 0.0;
                const near_lo: u32 = if (ray_goes_positive) qlo_lo else qhi_lo;
                const near_hi: u32 = if (ray_goes_positive) qlo_hi else qhi_hi;
                const far_lo: u32 = if (ray_goes_positive) qhi_lo else qlo_lo;
                const far_hi: u32 = if (ray_goes_positive) qhi_hi else qlo_hi;
                const near_bound: V8f = origin_node + unpackBytes8F32(near_lo, near_hi) * scale_node;
                const far_bound: V8f = origin_node + unpackBytes8F32(far_lo, far_hi) * scale_node;
                const inv_near: V8f = @splat(inv_near_scalar);
                const inv_far: V8f = @splat(inv_far_scalar);
                t_enter = @max(t_enter, (near_bound - org_v) * inv_near);
                t_exit = @min(t_exit, (far_bound - org_v) * inv_far);
            }
        }
    }

    const hit_vec: V8b = valid_mask & (t_enter <= t_exit);
    out_t_enter.* = t_enter;
    return @bitCast(hit_vec);
}

/// Iterative zero-recursion 8-wide SIMD `QBVH8` CPU traversal mirroring `traceQbvh8Gpu`.
/// Evaluates all 8 quantized child AABBs simultaneously via `intersectQbvh8NodeSimd`
/// (`@Vector(8, f32)`), then iterates only over hit bits using `@ctz(hit_mask)`.
pub fn traceQbvh8(
    comptime query_kind: QueryKind,
    comptime mode: RobustMode,
    comptime cull: BackfaceCull,
    bvh: *const Qbvh8,
    ray_in: TraceRay,
    out_stats: ?*TraceStats,
) ?Hit {
    if (bvh.nodes.len == 0) {
        return null;
    }

    var ray: TraceRay = ray_in;
    const trav: TravRay = .init(ray);
    var local_stats: TraceStats = .{};

    var stack_entry: [trace_stack_capacity]u32 = undefined;
    var stack_dist: [trace_stack_capacity]f32 = undefined;
    var stack_top: usize = 0;

    stack_entry[0] = 0;
    stack_dist[0] = ray.t_near;
    stack_top = 1;

    var best_hit: ?Hit = null;

    while (stack_top > 0) {
        stack_top -= 1;
        const entry: u32 = stack_entry[stack_top];
        const entry_dist: f32 = stack_dist[stack_top];
        const still_closer: bool = if (comptime query_kind == .occluded)
            true
        else
            entry_dist <= ray.t_far;
        if (!still_closer) {
            continue;
        }

        if ((entry & qbvh8_stack_leaf_bit) != 0) {
            const first_prim: u32 = entry & qbvh8_stack_prim_mask;
            const prim_count: u32 = (entry >> 28) & 0x7;
            var offset: u32 = 0;
            while (offset < prim_count) : (offset += 1) {
                local_stats.tri_tests += 1;
                const tri: Triangle = bvh.prims[first_prim + offset];
                if (intersectTriangle(mode, cull, ray, trav.woop, tri.verts())) |tri_hit| {
                    const candidate: Hit = .{
                        .t = tri_hit.t,
                        .u = tri_hit.u,
                        .v = tri_hit.v,
                        .geom_normal = tri_hit.geom_normal,
                        .prim_index = first_prim + offset,
                        .geom_id = tri.geom_id,
                        .prim_id = tri.prim_id,
                        .material_id = tri.material_id,
                    };
                    if (comptime query_kind == .occluded) {
                        if (out_stats) |stats| {
                            stats.* = local_stats;
                        }
                        return candidate;
                    }
                    ray.t_far = tri_hit.t;
                    best_hit = candidate;
                }
            }
            continue;
        }

        local_stats.node_steps += 1;
        const node: Qbvh8Node = bvh.nodes[entry];

        var slot_dists: [qbvh8_branching]f32 = undefined;
        var hit_mask: u8 = intersectQbvh8NodeSimd(mode, node, trav, ray.t_near, ray.t_far, &slot_dists);
        if (hit_mask == 0) {
            continue;
        }

        var hit_entries: [qbvh8_branching]u32 = undefined;
        var hit_dists: [qbvh8_branching]f32 = undefined;
        var hit_count: usize = 0;

        while (hit_mask != 0) {
            const slot: u32 = @ctz(hit_mask);
            hit_mask &= hit_mask - 1;
            const meta: u32 = node.slotMeta(slot);
            if (isQbvh8LeafMeta(meta)) {
                const first_prim: u32 = node.tri_base_idx + qbvh8LeafPrimOffset(meta);
                const prim_count: u32 = qbvh8LeafPrimCount(meta);
                if (comptime query_kind == .occluded) {
                    // Shadow rays test hit leaves immediately without sorting.
                    var offset: u32 = 0;
                    while (offset < prim_count) : (offset += 1) {
                        local_stats.tri_tests += 1;
                        const tri: Triangle = bvh.prims[first_prim + offset];
                        if (intersectTriangle(mode, cull, ray, trav.woop, tri.verts())) |tri_hit| {
                            if (out_stats) |stats| {
                                stats.* = local_stats;
                            }
                            return .{
                                .t = tri_hit.t,
                                .u = tri_hit.u,
                                .v = tri_hit.v,
                                .geom_normal = tri_hit.geom_normal,
                                .prim_index = first_prim + offset,
                                .geom_id = tri.geom_id,
                                .prim_id = tri.prim_id,
                                .material_id = tri.material_id,
                            };
                        }
                    }
                } else {
                    hit_entries[hit_count] = packQbvh8LeafStackEntry(first_prim, prim_count);
                    hit_dists[hit_count] = slot_dists[slot];
                    hit_count += 1;
                }
            } else if (isQbvh8InternalMeta(meta)) {
                hit_entries[hit_count] = node.child_base_idx + qbvh8InternalChildOffset(meta);
                hit_dists[hit_count] = slot_dists[slot];
                hit_count += 1;
            }
        }

        if (comptime query_kind == .closest) {
            if (hit_count == 2) {
                if (hit_dists[0] < hit_dists[1]) {
                    const tmp_e: u32 = hit_entries[0];
                    const tmp_d: f32 = hit_dists[0];
                    hit_entries[0] = hit_entries[1];
                    hit_dists[0] = hit_dists[1];
                    hit_entries[1] = tmp_e;
                    hit_dists[1] = tmp_d;
                }
            } else if (hit_count > 2) {
                // Sort hit children descending by `t_enter` (farthest first -> nearest on top of LIFO stack).
                var i: usize = 1;
                while (i < hit_count) : (i += 1) {
                    const key_entry: u32 = hit_entries[i];
                    const key_dist: f32 = hit_dists[i];
                    var j: usize = i;
                    while (j > 0 and hit_dists[j - 1] < key_dist) : (j -= 1) {
                        hit_entries[j] = hit_entries[j - 1];
                        hit_dists[j] = hit_dists[j - 1];
                    }
                    hit_entries[j] = key_entry;
                    hit_dists[j] = key_dist;
                }
            }
            for (0..hit_count) |k| {
                if (stack_top < trace_stack_capacity) {
                    stack_entry[stack_top] = hit_entries[k];
                    stack_dist[stack_top] = hit_dists[k];
                    stack_top += 1;
                } else {
                    local_stats.stack_overflows += 1;
                }
            }
        } else {
            // Children are pre-sorted descending by primitive count: push in reverse
            // order so slot 0 (the densest subtree) sits on top of the LIFO stack.
            var k: usize = hit_count;
            while (k > 0) {
                k -= 1;
                if (stack_top < trace_stack_capacity) {
                    stack_entry[stack_top] = hit_entries[k];
                    stack_dist[stack_top] = hit_dists[k];
                    stack_top += 1;
                } else {
                    local_stats.stack_overflows += 1;
                }
            }
        }
    }

    if (out_stats) |stats| {
        stats.* = local_stats;
    }
    return best_hit;
}

// ============================================================================
// 6. Procedural Diagnostic Meshes (Shared with GPU Scenes & Unit Tests)
// ============================================================================

/// Watertight displaced heightfield grid (`2 * cols * rows` triangles sharing
/// every interior vertex and diagonal edge), rotated and shifted to non-trivial
/// floating-point coordinates so edge tests stress rounding ruthlessly.
pub const DisplacedGrid = struct {
    tris: []Triangle,
    verts: []Vec,
    cols: u32,
    rows: u32,

    pub fn deinit(self: *DisplacedGrid, gpa: Allocator) void {
        gpa.free(self.tris);
        gpa.free(self.verts);
        self.* = undefined;
    }
};

pub fn buildDisplacedGridMesh(
    gpa: Allocator,
    cols: u32,
    rows: u32,
    offset: Vec,
    scale: f32,
) Allocator.Error!DisplacedGrid {
    const vx_count: usize = @as(usize, cols) + 1;
    const vz_count: usize = @as(usize, rows) + 1;
    const verts: []Vec = try gpa.alloc(Vec, vx_count * vz_count);
    errdefer gpa.free(verts);

    // Irrational-angle rotation prevents axis-aligned shortcuts from hiding cracks.
    const yaw: f32 = 0.6180339887;
    const pitch: f32 = 0.3712345;
    const cos_yaw: f32 = @cos(yaw);
    const sin_yaw: f32 = @sin(yaw);
    const cos_pitch: f32 = @cos(pitch);
    const sin_pitch: f32 = @sin(pitch);

    var row: u32 = 0;
    while (row <= rows) : (row += 1) {
        var col: u32 = 0;
        while (col <= cols) : (col += 1) {
            const grid_u: f32 = (_f32(col) / _f32(cols) - 0.5) * 2.0;
            const grid_v: f32 = (_f32(row) / _f32(rows) - 0.5) * 2.0;
            const height: f32 = 0.22 * @sin(grid_u * 4.3 + grid_v * 1.7) * @cos(grid_v * 3.9 - grid_u * 1.1) +
                0.08 * @sin((grid_u * grid_u + grid_v * grid_v) * 5.0);
            const local_x: f32 = grid_u * scale;
            const local_y: f32 = height * scale;
            const local_z: f32 = grid_v * scale;

            // Rotate by pitch (X) then yaw (Y), then translate by `offset`.
            const pitched_y: f32 = local_y * cos_pitch - local_z * sin_pitch;
            const pitched_z: f32 = local_y * sin_pitch + local_z * cos_pitch;
            const world_x: f32 = local_x * cos_yaw + pitched_z * sin_yaw;
            const world_z: f32 = -local_x * sin_yaw + pitched_z * cos_yaw;
            verts[@as(usize, row) * vx_count + @as(usize, col)] = vec(
                world_x + offset[0],
                pitched_y + offset[1],
                world_z + offset[2],
            );
        }
    }

    const tri_count: usize = @as(usize, cols) * @as(usize, rows) * 2;
    const tris: []Triangle = try gpa.alloc(Triangle, tri_count);
    var tri_idx: usize = 0;
    row = 0;
    while (row < rows) : (row += 1) {
        var col: u32 = 0;
        while (col < cols) : (col += 1) {
            const corner_00: usize = @as(usize, row) * vx_count + @as(usize, col);
            const corner_10: usize = corner_00 + 1;
            const corner_01: usize = corner_00 + vx_count;
            const corner_11: usize = corner_01 + 1;

            tris[tri_idx] = .{
                .v0 = verts[corner_00],
                .v1 = verts[corner_01],
                .v2 = verts[corner_11],
                .geom_id = 0,
                .prim_id = _u32(tri_idx),
                .material_id = 0,
            };
            tri_idx += 1;
            tris[tri_idx] = .{
                .v0 = verts[corner_00],
                .v1 = verts[corner_11],
                .v2 = verts[corner_10],
                .geom_id = 0,
                .prim_id = _u32(tri_idx),
                .material_id = 0,
            };
            tri_idx += 1;
        }
    }

    return .{
        .tris = tris,
        .verts = verts,
        .cols = cols,
        .rows = rows,
    };
}

/// Append one oriented quad (2 CCW triangles) to `out_tris`.
fn appendQuad(
    gpa: Allocator,
    out_tris: *ArrayList(Triangle),
    p0: Vec,
    p1: Vec,
    p2: Vec,
    p3: Vec,
    material_id: u32,
) Allocator.Error!void {
    const base_id: u32 = _u32(out_tris.items.len);
    try out_tris.append(gpa, .{
        .v0 = p0,
        .v1 = p1,
        .v2 = p2,
        .geom_id = 0,
        .prim_id = base_id,
        .material_id = material_id,
    });
    try out_tris.append(gpa, .{
        .v0 = p0,
        .v1 = p2,
        .v2 = p3,
        .geom_id = 0,
        .prim_id = base_id + 1,
        .material_id = material_id,
    });
}

/// Append an axis-aligned Y-rotated box (12 triangles) to `out_tris`.
fn appendRotatedBox(
    gpa: Allocator,
    out_tris: *ArrayList(Triangle),
    center: Vec,
    half_extents: Vec,
    yaw_rad: f32,
    material_id: u32,
) Allocator.Error!void {
    const cos_yaw: f32 = @cos(yaw_rad);
    const sin_yaw: f32 = @sin(yaw_rad);
    var corners: [8]Vec = undefined;
    for (0..8) |corner_bits| {
        const local_x: f32 = if ((corner_bits & 1) != 0) half_extents[0] else -half_extents[0];
        const local_y: f32 = if ((corner_bits & 2) != 0) half_extents[1] else -half_extents[1];
        const local_z: f32 = if ((corner_bits & 4) != 0) half_extents[2] else -half_extents[2];
        corners[corner_bits] = vec(
            center[0] + local_x * cos_yaw + local_z * sin_yaw,
            center[1] + local_y,
            center[2] - local_x * sin_yaw + local_z * cos_yaw,
        );
    }
    try appendQuad(gpa, out_tris, corners[4], corners[5], corners[7], corners[6], material_id); // +Z
    try appendQuad(gpa, out_tris, corners[1], corners[0], corners[2], corners[3], material_id); // -Z
    try appendQuad(gpa, out_tris, corners[5], corners[1], corners[3], corners[7], material_id); // +X
    try appendQuad(gpa, out_tris, corners[0], corners[4], corners[6], corners[2], material_id); // -X
    try appendQuad(gpa, out_tris, corners[6], corners[7], corners[3], corners[2], material_id); // +Y
    try appendQuad(gpa, out_tris, corners[0], corners[1], corners[5], corners[4], material_id); // -Y
}

/// Classic Cornell Box scene (floor, ceiling, back/left/right walls, ceiling
/// area light, tall box, short box) with clean material IDs:
/// `0 = white matte`, `1 = red wall`, `2 = green wall`, `3 = ceiling light`,
/// `4 = tall box`, `5 = short box`.
pub fn buildCornellBoxMesh(gpa: Allocator) Allocator.Error![]Triangle {
    var tris: ArrayList(Triangle) = .empty;
    errdefer tris.deinit(gpa);

    // Room spans X in [-1, 1], Y in [0, 2], Z in [-1, 1], open toward +Z.
    try appendQuad(gpa, &tris, vec(-1, 0, 1), vec(1, 0, 1), vec(1, 0, -1), vec(-1, 0, -1), 0); // Floor
    try appendQuad(gpa, &tris, vec(-1, 2, -1), vec(1, 2, -1), vec(1, 2, 1), vec(-1, 2, 1), 0); // Ceiling
    try appendQuad(gpa, &tris, vec(-1, 0, -1), vec(1, 0, -1), vec(1, 2, -1), vec(-1, 2, -1), 0); // Back
    try appendQuad(gpa, &tris, vec(-1, 0, 1), vec(-1, 0, -1), vec(-1, 2, -1), vec(-1, 2, 1), 1); // Left red
    try appendQuad(gpa, &tris, vec(1, 0, -1), vec(1, 0, 1), vec(1, 2, 1), vec(1, 2, -1), 2); // Right green
    // Ceiling emissive light panel flush below y = 2 (1 mm offset avoids z-fighting
    // with the ceiling quad without casting a dark self-shadow rim onto the ceiling).
    try appendQuad(
        gpa,
        &tris,
        vec(-0.32, 1.999, -0.32),
        vec(0.32, 1.999, -0.32),
        vec(0.32, 1.999, 0.32),
        vec(-0.32, 1.999, 0.32),
        3,
    );
    // Tall rotated block (back-left) and short rotated block (front-right).
    try appendRotatedBox(gpa, &tris, vec(-0.33, 0.60, -0.28), vec(0.30, 0.60, 0.30), 0.30, 4);
    try appendRotatedBox(gpa, &tris, vec(0.34, 0.30, 0.25), vec(0.28, 0.30, 0.28), -0.32, 5);

    return tris.toOwnedSlice(gpa);
}

/// Update `grid`'s vertex and triangle positions in place with a smooth traveling
/// wave at `phase` radians (preserving topology and `prim_id`) for live `REFIT`.
pub fn deformDisplacedGridMesh(
    grid: *DisplacedGrid,
    offset: Vec,
    scale: f32,
    phase: f32,
) void {
    const vx_count: usize = @as(usize, grid.cols) + 1;
    const yaw: f32 = 0.6180339887;
    const pitch: f32 = 0.3712345;
    const cos_yaw: f32 = @cos(yaw);
    const sin_yaw: f32 = @sin(yaw);
    const cos_pitch: f32 = @cos(pitch);
    const sin_pitch: f32 = @sin(pitch);

    var row: u32 = 0;
    while (row <= grid.rows) : (row += 1) {
        var col: u32 = 0;
        while (col <= grid.cols) : (col += 1) {
            const grid_u: f32 = (_f32(col) / _f32(grid.cols) - 0.5) * 2.0;
            const grid_v: f32 = (_f32(row) / _f32(grid.rows) - 0.5) * 2.0;
            const height: f32 = 0.22 * @sin(grid_u * 4.3 + grid_v * 1.7 + phase) *
                @cos(grid_v * 3.9 - grid_u * 1.1 - phase * 0.7) +
                0.09 * @sin((grid_u * grid_u + grid_v * grid_v) * 5.0 - phase * 1.4);
            const local_x: f32 = grid_u * scale;
            const local_y: f32 = height * scale;
            const local_z: f32 = grid_v * scale;

            const pitched_y: f32 = local_y * cos_pitch - local_z * sin_pitch;
            const pitched_z: f32 = local_y * sin_pitch + local_z * cos_pitch;
            const world_x: f32 = local_x * cos_yaw + pitched_z * sin_yaw;
            const world_z: f32 = -local_x * sin_yaw + pitched_z * cos_yaw;
            grid.verts[@as(usize, row) * vx_count + @as(usize, col)] = vec(
                world_x + offset[0],
                pitched_y + offset[1],
                world_z + offset[2],
            );
        }
    }

    var tri_idx: usize = 0;
    row = 0;
    while (row < grid.rows) : (row += 1) {
        var col: u32 = 0;
        while (col < grid.cols) : (col += 1) {
            const corner_00: usize = @as(usize, row) * vx_count + @as(usize, col);
            const corner_10: usize = corner_00 + 1;
            const corner_01: usize = corner_00 + vx_count;
            const corner_11: usize = corner_01 + 1;

            grid.tris[tri_idx].v0 = grid.verts[corner_00];
            grid.tris[tri_idx].v1 = grid.verts[corner_01];
            grid.tris[tri_idx].v2 = grid.verts[corner_11];
            tri_idx += 1;
            grid.tris[tri_idx].v0 = grid.verts[corner_00];
            grid.tris[tri_idx].v1 = grid.verts[corner_11];
            grid.tris[tri_idx].v2 = grid.verts[corner_10];
            tri_idx += 1;
        }
    }
}

/// Spatial-split benchmark scene: 24 spaced criss-crossing diagonal blades cutting
/// between two dense clusters of small cubes (1,584 triangles total). Object-only
/// SAH (`MEDIUM`) leaves giant overlapping bounding boxes swallowing the empty air
/// and cube clusters; `HIGH` Morton presplits + 16-bin spatial splits dice every
/// diagonal blade tightly within Embree's 1.2x budget.
pub fn buildDiagonalSlatsMesh(gpa: Allocator) Allocator.Error![]Triangle {
    var tris: ArrayList(Triangle) = .empty;
    errdefer tris.deinit(gpa);

    // 12 forward-rising and 12 backward-rising long thin diagonal blades spanning [-2.6, 2.6]^3.
    const blades_per_fan: u32 = 12;
    var i: u32 = 0;
    while (i < blades_per_fan) : (i += 1) {
        const frac: f32 = _f32(i) / _f32(blades_per_fan - 1) - 0.5;
        const offset_y: f32 = frac * 2.4;
        const offset_z: f32 = @sin(frac * 3.1415927) * 0.75;
        const side: Vec = vec(0.0, 0.04, -0.04);

        const a0: Vec = vec(-2.6, -1.6 + offset_y, -2.1 + offset_z);
        const a1: Vec = vec(2.6, 1.6 + offset_y, 2.1 + offset_z);
        try appendQuad(gpa, &tris, a0 - side, a0 + side, a1 + side, a1 - side, 4);

        const b0: Vec = vec(-2.6, 1.6 + offset_y, -2.1 - offset_z);
        const b1: Vec = vec(2.6, -1.6 + offset_y, 2.1 - offset_z);
        try appendQuad(gpa, &tris, b0 - side, b0 + side, b1 + side, b1 - side, 5);
    }

    // Two dense 4x4x4 clusters of small cubes nestled in opposite diagonal corners.
    const grid_n: u32 = 4;
    var cx: u32 = 0;
    while (cx < grid_n) : (cx += 1) {
        var cy: u32 = 0;
        while (cy < grid_n) : (cy += 1) {
            var cz: u32 = 0;
            while (cz < grid_n) : (cz += 1) {
                const pos_a: Vec = vec(
                    -1.85 + _f32(cx) * 0.30,
                    -0.95 + _f32(cy) * 0.30,
                    0.95 + _f32(cz) * 0.30,
                );
                try appendRotatedBox(gpa, &tris, pos_a, vec(0.075, 0.075, 0.075), 0.25, 1);

                const pos_b: Vec = vec(
                    0.95 + _f32(cx) * 0.30,
                    0.15 + _f32(cy) * 0.30,
                    -1.75 + _f32(cz) * 0.30,
                );
                try appendRotatedBox(gpa, &tris, pos_b, vec(0.075, 0.075, 0.075), -0.35, 2);
            }
        }
    }

    return tris.toOwnedSlice(gpa);
}

// ============================================================================
// 7. Unit Tests & Independent Oracle Checks
// ============================================================================

fn randRange(rng: Random, lo: f32, hi: f32) f32 {
    return lo + rng.float(f32) * (hi - lo);
}

fn buildRandomTriangleSoup(
    gpa: Allocator,
    count: usize,
    seed: u64,
) Allocator.Error![]Triangle {
    var prng: DefaultPrng = .init(seed);
    const rng: Random = prng.random();
    const tris: []Triangle = try gpa.alloc(Triangle, count);
    for (tris, 0..) |*tri, i| {
        const cx: f32 = randRange(rng, -5.0, 5.0);
        const cy: f32 = randRange(rng, -5.0, 5.0);
        const cz: f32 = randRange(rng, -5.0, 5.0);
        const center: Vec = vec(cx, cy, cz);
        tri.* = .{
            .v0 = center + vec(randRange(rng, -0.6, 0.6), randRange(rng, -0.6, 0.6), randRange(rng, -0.6, 0.6)),
            .v1 = center + vec(randRange(rng, -0.6, 0.6), randRange(rng, -0.6, 0.6), randRange(rng, -0.6, 0.6)),
            .v2 = center + vec(randRange(rng, -0.6, 0.6), randRange(rng, -0.6, 0.6), randRange(rng, -0.6, 0.6)),
            .geom_id = 0,
            .prim_id = _u32(i),
            .material_id = _u32(i % 4),
        };
    }
    return tris;
}

test "bvh: Bvh2Node layout, Bounds3 area/empty checks, and stableTriangleNormal" {
    try expectEqual(@as(usize, 32), @sizeOf(Bvh2Node));
    const box: Bounds3 = .{ .lower = vec(1.0, 2.0, 3.0), .upper = vec(4.0, 6.0, 8.0) };
    // dx=3, dy=4, dz=5 => halfArea = 3*(4+5) + 4*5 = 47, surfaceArea = 94.
    try expectApproxEqAbs(@as(f32, 47.0), box.halfArea(), 1.0e-5);
    try expectApproxEqAbs(@as(f32, 94.0), box.surfaceArea(), 1.0e-5);

    // Partially inverted boxes (inverted only on Y or Z) must report empty and 0 area.
    const inv_y: Bounds3 = .{ .lower = vec(0.0, 5.0, 0.0), .upper = vec(1.0, 2.0, 1.0) };
    const inv_z: Bounds3 = .{ .lower = vec(0.0, 0.0, 5.0), .upper = vec(1.0, 1.0, 2.0) };
    try expect(inv_y.isEmpty() and inv_y.halfArea() == 0.0);
    try expect(inv_z.isEmpty() and inv_z.halfArea() == 0.0);

    // Skinny triangle with one long edge (1000) and one tiny perpendicular offset (0.001):
    // true normal = (v1 - v0) x (v2 - v0) = (0, 0, 1).
    const v0: Vec = vec(0.0, 0.0, 0.0);
    const v1: Vec = vec(1000.0, 0.0, 0.0);
    const v2: Vec = vec(1000.0, 0.001, 0.0);
    const geom_normal: Vec = stableTriangleNormal(v2 - v0, v0 - v1, v1 - v2);
    try expectApproxEqAbs(@as(f32, 0.0), geom_normal[0], 1.0e-5);
    try expectApproxEqAbs(@as(f32, 0.0), geom_normal[1], 1.0e-5);
    try expectApproxEqAbs(@as(f32, 1.0), geom_normal[2], 1.0e-4);
}

test "bvh: Bvh2Node toWords/fromWords and packGpuBuffers round-trip" {
    const gpa: Allocator = testing_allocator;
    const leaf: Bvh2Node = .packLeaf(
        .{ .lower = vec(-1.25, 0.5, -3.5), .upper = vec(2.75, 4.0, 1.5) },
        42,
        3,
        true,
    );
    const decoded: Bvh2Node = .fromWords(leaf.toWords());
    try expectEqual(leaf.first_child_or_prim, decoded.first_child_or_prim);
    try expectEqual(@as(u32, 3), decoded.primCount());
    try expect(decoded.isLeaf() and decoded.isTlasLeaf());
    try expectEqual(leaf.lower_x, decoded.lower_x);
    try expectEqual(leaf.upper_z, decoded.upper_z);

    const cornell: []Triangle = try buildCornellBoxMesh(gpa);
    defer gpa.free(cornell);
    var bvh: Bvh2 = try buildBvh2(gpa, cornell, .{});
    defer bvh.deinit(gpa);

    const node_words: []u32 = try gpa.alloc(u32, bvh.nodes.len * bvh2_node_words);
    defer gpa.free(node_words);
    const prim_words: []u32 = try gpa.alloc(u32, bvh.prims.len * tri_vertex_words);
    defer gpa.free(prim_words);
    const meta_words: []u32 = try gpa.alloc(u32, bvh.prims.len * tri_meta_words);
    defer gpa.free(meta_words);
    bvh.packGpuBuffers(node_words, prim_words, meta_words);

    for (bvh.nodes, 0..) |node, idx| {
        const base: usize = idx * bvh2_node_words;
        var raw: [bvh2_node_words]u32 = undefined;
        @memcpy(&raw, node_words[base .. base + bvh2_node_words]);
        const rt_node: Bvh2Node = .fromWords(raw);
        try expectEqual(node.first_child_or_prim, rt_node.first_child_or_prim);
        try expectEqual(node.prim_count_and_flags, rt_node.prim_count_and_flags);
    }
}

test "bvh: exactDiffOfProductsF32 matches f64 sign and antisymmetry on 100,000 f32 ties" {
    var prng: DefaultPrng = .init(0xDE44_E471);
    const rng: Random = prng.random();
    const total_ties: usize = 100_000;
    var checked_nonzero_ties: usize = 0;

    var i: usize = 0;
    while (i < total_ties) : (i += 1) {
        // Construct authentic f32 ties where `a * b == c * d` in binary32 by picking
        // random `a, b, c` and computing `d = (a * b) / c`, which rounds in f32 so
        // `fl(a * b) == fl(c * d)` almost always while exact `a*b != c*d` in f64!
        const a: f32 = randRange(rng, -50.0, 50.0);
        const b: f32 = randRange(rng, -50.0, 50.0);
        const c_raw: f32 = randRange(rng, -50.0, 50.0);
        const c: f32 = if (@abs(c_raw) < 0.1) 0.5 else c_raw;
        const d: f32 = (a * b) / c;
        if (a * b != c * d) {
            continue;
        }

        const got: f32 = exactDiffOfProductsF32(a, b, c, d);
        const swapped: f32 = exactDiffOfProductsF32(d, c, b, a);
        const ref64: f64 = @as(f64, a) * @as(f64, b) - @as(f64, c) * @as(f64, d);

        // Strict bit-exact antisymmetry across reversed shared edges.
        try expectEqual(-got, swapped);
        // Exact sign agreement with IEEE-754 f64.
        try expectEqual(ref64 > 0.0, got > 0.0);
        try expectEqual(ref64 < 0.0, got < 0.0);
        try expectEqual(ref64 == 0.0, got == 0.0);
        if (ref64 != 0.0) {
            checked_nonzero_ties += 1;
        }
    }
    // Ensure we actually exercised tens of thousands of true non-zero ties.
    try expect(checked_nonzero_ties > 40_000);
}

test "bvh: robust slab handles interior origin, axis-parallel face rays, and flat boxes" {
    const unit_box: Bounds3 = .{ .lower = vec(0.0, 0.0, 0.0), .upper = vec(1.0, 1.0, 1.0) };

    // 1. Ray originating strictly inside the box must hit at t_near.
    const inside_ray: TraceRay = .{
        .origin = vec(0.5, 0.5, 0.5),
        .dir = normalize3(vec(1.0, 0.3, -0.7)),
        .t_near = 1.0e-4,
        .t_far = 100.0,
    };
    const inside_hit: ?f32 = intersectSlabRobust(
        TravRay.init(inside_ray),
        unit_box.lower,
        unit_box.upper,
        1.0e-4,
        100.0,
    );
    try expect(inside_hit != null);
    try expectApproxEqAbs(@as(f32, 1.0e-4), inside_hit.?, 1.0e-6);

    // 2. Axis-parallel ray traveling right along the upper X=1.0 face (a case
    //    where naive `zeroFix` computes `(1.0 - 1.0) * 1e18 = 0.0 < t_near` and misses!).
    const upper_face_ray: TraceRay = .{
        .origin = vec(1.0, 0.5, 5.0),
        .dir = vec(0.0, 0.0, -1.0),
        .t_near = 1.0e-4,
        .t_far = 100.0,
    };
    const face_hit: ?f32 = intersectSlabRobust(
        TravRay.init(upper_face_ray),
        unit_box.lower,
        unit_box.upper,
        1.0e-4,
        100.0,
    );
    try expect(face_hit != null);
    try expectApproxEqAbs(@as(f32, 4.0), face_hit.?, 1.0e-4);

    // 3. Axis-parallel ray strictly outside the slab must cleanly miss.
    const outside_parallel_ray: TraceRay = .{
        .origin = vec(1.001, 0.5, 5.0),
        .dir = vec(0.0, 0.0, -1.0),
        .t_near = 1.0e-4,
        .t_far = 100.0,
    };
    try expect(intersectSlabRobust(
        TravRay.init(outside_parallel_ray),
        unit_box.lower,
        unit_box.upper,
        1.0e-4,
        100.0,
    ) == null);

    // 4. Flat zero-thickness box (like a Cornell Box wall at z = 0) hit perpendicularly.
    const flat_wall: Bounds3 = .{ .lower = vec(-1.0, 0.0, 0.0), .upper = vec(1.0, 2.0, 0.0) };
    const wall_ray: TraceRay = .{
        .origin = vec(0.0, 1.0, 4.0),
        .dir = vec(0.0, 0.0, -1.0),
        .t_near = 1.0e-4,
        .t_far = 100.0,
    };
    const wall_hit: ?f32 = intersectSlabRobust(
        TravRay.init(wall_ray),
        flat_wall.lower,
        flat_wall.upper,
        1.0e-4,
        100.0,
    );
    try expect(wall_hit != null);
    try expectApproxEqAbs(@as(f32, 4.0), wall_hit.?, 1.0e-4);

    // 5. Tiny negative direction component preserves sign (never flips octant).
    const fixed_neg: Vec = zeroFix(vec(-1.0e-25, 0.0, -1.0));
    try expect(fixed_neg[0] < 0.0);
    try expect(fixed_neg[1] > 0.0);
}

test "bvh: Moller, Pluecker, and Woop agree on interior hits and backface culling" {
    const tri: Triangle = .{
        .v0 = vec(-1.0, -0.5, -3.0),
        .v1 = vec(1.2, -0.3, -3.4),
        .v2 = vec(0.1, 1.4, -2.6),
    };
    const ray: TraceRay = .{
        .origin = vec(0.05, 0.1, 1.0),
        .dir = normalize3(vec(0.02, 0.05, -1.0)),
    };
    const woop_pre: WoopPrecalc = .init(ray.dir);

    const moeller_hit: TriHit = intersectTriangle(.fast_moeller, .none, ray, woop_pre, tri.verts()).?;
    const pluecker_hit: TriHit = intersectTriangle(.robust_pluecker, .none, ray, woop_pre, tri.verts()).?;
    const woop_hit: TriHit = intersectTriangle(.robust_woop, .none, ray, woop_pre, tri.verts()).?;

    try expectApproxEqAbs(moeller_hit.t, pluecker_hit.t, 1.0e-4);
    try expectApproxEqAbs(moeller_hit.t, woop_hit.t, 1.0e-4);
    try expectApproxEqAbs(moeller_hit.u, pluecker_hit.u, 1.0e-4);
    try expectApproxEqAbs(moeller_hit.u, woop_hit.u, 1.0e-4);
    try expectApproxEqAbs(moeller_hit.v, pluecker_hit.v, 1.0e-4);
    try expectApproxEqAbs(moeller_hit.v, woop_hit.v, 1.0e-4);

    // Reversed ray approaches the back face: culled by all three under `.cull_back`.
    const back_ray: TraceRay = .{
        .origin = vec(0.05, 0.1, -6.0),
        .dir = normalize3(vec(0.0, 0.0, 1.0)),
    };
    const back_pre: WoopPrecalc = .init(back_ray.dir);
    try expect(intersectTriangle(.fast_moeller, .cull_back, back_ray, back_pre, tri.verts()) == null);
    try expect(intersectTriangle(.robust_pluecker, .cull_back, back_ray, back_pre, tri.verts()) == null);
    try expect(intersectTriangle(.robust_woop, .cull_back, back_ray, back_pre, tri.verts()) == null);
}

test "bvh: BVH2 matches brute-force oracle across all 3 modes (closest & occluded)" {
    const gpa: Allocator = testing_allocator;
    const mesh_sizes = [_]usize{ 1, 2, 17, 128, 512 };

    for (mesh_sizes, 0..) |count, mesh_idx| {
        const tris: []Triangle = try buildRandomTriangleSoup(gpa, count, 0xCAFE_0000 + mesh_idx);
        defer gpa.free(tris);

        var bvh: Bvh2 = try buildBvh2(gpa, tris, .{});
        defer bvh.deinit(gpa);

        var prng: DefaultPrng = .init(0xBEEF_0000 + mesh_idx);
        const rng: Random = prng.random();
        const ray_count: usize = 250;

        inline for ([_]RobustMode{ .fast_moeller, .robust_pluecker, .robust_woop }) |mode| {
            var ray_idx: usize = 0;
            while (ray_idx < ray_count) : (ray_idx += 1) {
                const origin: Vec = vec(
                    randRange(rng, -8.0, 8.0),
                    randRange(rng, -8.0, 8.0),
                    randRange(rng, -8.0, 8.0),
                );
                const target: Vec = vec(
                    randRange(rng, -4.0, 4.0),
                    randRange(rng, -4.0, 4.0),
                    randRange(rng, -4.0, 4.0),
                );
                const ray: TraceRay = .{
                    .origin = origin,
                    .dir = normalize3(target - origin),
                    .t_near = 1.0e-4,
                    .t_far = 100.0,
                };

                var trace_stats: TraceStats = .{};
                const bvh_hit: ?Hit = traceBvh2(.closest, mode, .none, &bvh, ray, &trace_stats);
                const ref_hit: ?Hit = traceBruteForce(.closest, mode, .none, tris, ray);
                try expectEqual(@as(u32, 0), trace_stats.stack_overflows);

                if (ref_hit) |ref| {
                    try expect(bvh_hit != null);
                    const got: Hit = bvh_hit.?;
                    try expectApproxEqAbs(ref.t, got.t, 1.0e-4);
                    if (got.prim_id == ref.prim_id) {
                        try expectApproxEqAbs(ref.u, got.u, 1.0e-4);
                        try expectApproxEqAbs(ref.v, got.v, 1.0e-4);
                    } else {
                        // A different prim_id is valid ONLY on an exact distance tie
                        // (e.g. a ray striking a shared edge or triangle intersection seam):
                        // independently confirm `tris[got.prim_id]` genuinely hits at `ref.t`.
                        const tie_pre: WoopPrecalc = .init(ray.dir);
                        const tie_hit: ?TriHit = intersectTriangle(
                            mode,
                            .none,
                            ray,
                            tie_pre,
                            tris[got.prim_id].verts(),
                        );
                        try expect(tie_hit != null);
                        try expectApproxEqAbs(ref.t, tie_hit.?.t, 1.0e-4);
                    }
                } else {
                    try expect(bvh_hit == null);
                }

                // Occlusion oracle must agree identically on hit/miss boolean.
                const bvh_occluded: bool = traceBvh2(.occluded, mode, .none, &bvh, ray, null) != null;
                const ref_occluded: bool = traceBruteForce(.occluded, mode, .none, tris, ray) != null;
                try expectEqual(ref_occluded, bvh_occluded);
            }
        }
    }
}

test "bvh: degenerate duplicate-centroid triangles match brute-force oracle" {
    const gpa: Allocator = testing_allocator;
    // 16 concentric triangles sharing the exact same centroid (0, 0, 0) trigger
    // the median fallback split cleanly without infinite recursion or misses.
    const tris: []Triangle = try gpa.alloc(Triangle, 16);
    defer gpa.free(tris);
    for (tris, 0..) |*tri, i| {
        const angle: f32 = _f32(i) * 0.3926991;
        const cos_a: f32 = @cos(angle);
        const sin_a: f32 = @sin(angle);
        tri.* = .{
            .v0 = vec(cos_a, sin_a, 0.0),
            .v1 = vec(-0.5 * cos_a - 0.866 * sin_a, -0.5 * sin_a + 0.866 * cos_a, 0.0),
            .v2 = vec(-0.5 * cos_a + 0.866 * sin_a, -0.5 * sin_a - 0.866 * cos_a, 0.0),
            .prim_id = _u32(i),
        };
    }

    var bvh: Bvh2 = try buildBvh2(gpa, tris, .{});
    defer bvh.deinit(gpa);

    const ray: TraceRay = .{
        .origin = vec(0.1, 0.1, 3.0),
        .dir = vec(0.0, 0.0, -1.0),
    };
    const bvh_hit: ?Hit = traceBvh2(.closest, .robust_pluecker, .none, &bvh, ray, null);
    const ref_hit: ?Hit = traceBruteForce(.closest, .robust_pluecker, .none, tris, ray);
    try expect(bvh_hit != null and ref_hit != null);
    try expectApproxEqAbs(ref_hit.?.t, bvh_hit.?.t, 1.0e-5);
}

test "bvh: 100,000-ray watertightness crack-stress test (Pluecker and Woop leak 0 cracks)" {
    const gpa: Allocator = testing_allocator;
    const cols: u32 = 32;
    const rows: u32 = 32;
    var grid: DisplacedGrid = try buildDisplacedGridMesh(
        gpa,
        cols,
        rows,
        vec(13.73, -7.29, 5.11),
        3.5,
    );
    defer grid.deinit(gpa);

    var bvh: Bvh2 = try buildBvh2(gpa, grid.tris, .{});
    defer bvh.deinit(gpa);

    var prng: DefaultPrng = .init(0x2026_1220);
    const rng: Random = prng.random();

    const total_rays: usize = 100_000;
    var moeller_edge_cracks: u32 = 0;
    var moeller_vert_cracks: u32 = 0;
    var pluecker_edge_cracks: u32 = 0;
    var pluecker_vert_cracks: u32 = 0;
    var woop_edge_cracks: u32 = 0;
    var woop_vert_cracks: u32 = 0;
    const vx_count: usize = @as(usize, cols) + 1;

    var i: usize = 0;
    while (i < total_rays) : (i += 1) {
        // Pick an interior grid cell so every vertex and every shared edge
        // (horizontal, vertical, or diagonal) is surrounded on all sides by mesh.
        const col: usize = 2 + rng.uintLessThan(usize, cols - 4);
        const row: usize = 2 + rng.uintLessThan(usize, rows - 4);
        const corner_00: usize = row * vx_count + col;
        const p00: Vec = grid.verts[corner_00];
        const p10: Vec = grid.verts[corner_00 + 1];
        const p01: Vec = grid.verts[corner_00 + vx_count];
        const p11: Vec = grid.verts[corner_00 + vx_count + 1];

        const is_vertex_ray: bool = (i & 3) == 0;
        // Aim 25% directly at shared vertices and 75% directly onto shared edges
        // (horizontal, vertical, and quad diagonal).
        const target: Vec = switch (i & 3) {
            0 => p00,
            1 => blk: {
                const alpha: f32 = rng.float(f32);
                break :blk p00 + (p11 - p00) * splat(alpha);
            },
            2 => blk: {
                const alpha: f32 = rng.float(f32);
                break :blk p00 + (p10 - p00) * splat(alpha);
            },
            else => blk: {
                const alpha: f32 = rng.float(f32);
                break :blk p00 + (p01 - p00) * splat(alpha);
            },
        };

        // Shoot along the rotated grid's steep upper normal cone so every ray
        // genuinely pierces the heightfield from front to back (never grazing a
        // convex ridge crest in empty air due to 0.5-ULP direction rounding).
        const yaw: f32 = 0.6180339887;
        const pitch: f32 = 0.3712345;
        const grid_up: Vec = vec(
            @sin(pitch) * @sin(yaw),
            @cos(pitch),
            @sin(pitch) * @cos(yaw),
        );
        const origin: Vec = target + grid_up * splat(randRange(rng, 6.0, 14.0)) + vec(
            randRange(rng, -1.8, 1.8),
            randRange(rng, -1.8, 1.8),
            randRange(rng, -1.8, 1.8),
        );
        const ray: TraceRay = .{
            .origin = origin,
            .dir = normalize3(target - origin),
            .t_near = 1.0e-4,
            .t_far = 1.0e5,
        };

        if (traceBvh2(.occluded, .fast_moeller, .none, &bvh, ray, null) == null) {
            if (is_vertex_ray) {
                moeller_vert_cracks += 1;
            } else {
                moeller_edge_cracks += 1;
            }
        }
        if (traceBvh2(.occluded, .robust_pluecker, .none, &bvh, ray, null) == null) {
            if (is_vertex_ray) {
                pluecker_vert_cracks += 1;
            } else {
                pluecker_edge_cracks += 1;
            }
        }
        if (traceBvh2(.occluded, .robust_woop, .none, &bvh, ray, null) == null) {
            if (is_vertex_ray) {
                woop_vert_cracks += 1;
            } else {
                woop_edge_cracks += 1;
            }
        }
    }

    // Pure-f32 Woop shear + Embree robust slab is provably watertight on BOTH shared edges AND vertices: 0 cracks.
    try expectEqual(@as(u32, 0), woop_edge_cracks);
    try expectEqual(@as(u32, 0), woop_vert_cracks);
    // Modified Pluecker + Embree robust slab is watertight on all 75,000 shared-edge rays
    // (and far tighter than Moller on vertices, where independent 3D cross products can rarely pinwheel).
    try expectEqual(@as(u32, 0), pluecker_edge_cracks);
    try expect(pluecker_vert_cracks < moeller_vert_cracks);
    try expect(moeller_edge_cracks > 0);
}

test "bvh: SAH quality on Cornell Box and 2,048-triangle grid" {
    const gpa: Allocator = testing_allocator;

    const cornell: []Triangle = try buildCornellBoxMesh(gpa);
    defer gpa.free(cornell);
    var cornell_bvh: Bvh2 = try buildBvh2(gpa, cornell, .{});
    defer cornell_bvh.deinit(gpa);
    try expect(cornell_bvh.stats.node_count > 0);
    try expect(cornell_bvh.stats.sah_cost < _f32(cornell.len));

    var grid: DisplacedGrid = try buildDisplacedGridMesh(gpa, 32, 32, vec(0.0, 0.0, 0.0), 4.0);
    defer grid.deinit(gpa);
    var bvh: Bvh2 = try buildBvh2(gpa, grid.tris, .{});
    defer bvh.deinit(gpa);

    // Expect logarithmic culling: SAH cost should be < 2% of brute-force 2,048 tri tests.
    try expect(bvh.stats.sah_cost < 40.0);
    try expect(bvh.stats.max_depth <= max_build_depth);

    var prng: DefaultPrng = .init(0x7777);
    const rng: Random = prng.random();
    var total_nodes: u64 = 0;
    var total_tris: u64 = 0;
    const probe_rays: usize = 500;
    for (0..probe_rays) |_| {
        const origin: Vec = vec(randRange(rng, -5.0, 5.0), 6.0, randRange(rng, -5.0, 5.0));
        const target: Vec = vec(randRange(rng, -3.5, 3.5), 0.0, randRange(rng, -3.5, 3.5));
        const ray: TraceRay = .{ .origin = origin, .dir = normalize3(target - origin) };
        var trace_stats: TraceStats = .{};
        _ = traceBvh2(.closest, .robust_pluecker, .none, &bvh, ray, &trace_stats);
        try expectEqual(@as(u32, 0), trace_stats.stack_overflows);
        total_nodes += trace_stats.node_steps;
        total_tris += trace_stats.tri_tests;
    }
    const avg_tri_tests: f32 = _f32(total_tris) / _f32(probe_rays);
    const avg_node_steps: f32 = _f32(total_nodes) / _f32(probe_rays);
    try expect(avg_tri_tests < 25.0);
    try expect(avg_node_steps < 45.0);
}

test "bvh: QBVH8 conservative quantization strictly contains 100,000 adversarial AABBs" {
    try expectEqual(@as(usize, 96), @sizeOf(Qbvh8Node));

    var prng: DefaultPrng = .init(0x98A8_2026);
    const rng: Random = prng.random();
    const regime_offsets = [_]f32{ 0.0, 1.0e7, -1.0e7, 1.0e12, -1.0e12, 1.0e-12, 0.0 };
    const regime_spans = [_]f32{ 10.0, 0.05, 500.0, 2.0e6, 5.0e5, 1.0e-12, 1.0e-35 };

    var checked_boxes: usize = 0;
    var group_idx: usize = 0;
    while (checked_boxes < 100_000) : (group_idx += 1) {
        const valid_count: usize = 1 + rng.uintLessThan(usize, qbvh8_branching);
        const regime: usize = group_idx % regime_offsets.len;
        const base_offset: f32 = regime_offsets[regime];
        const span: f32 = regime_spans[regime];

        var lowers: [qbvh8_branching]f32 = @splat(0.0);
        var uppers: [qbvh8_branching]f32 = @splat(0.0);
        for (0..valid_count) |slot| {
            const a: f32 = base_offset + randRange(rng, -span, span);
            // Mix flat zero-thickness slots (a == b) with general intervals.
            const b: f32 = if ((group_idx + slot) % 7 == 0) a else base_offset + randRange(rng, -span, span);
            lowers[slot] = @min(a, b);
            uppers[slot] = @max(a, b);
        }

        const q: QuantizedAxis = quantizeAxisBounds(lowers, uppers, valid_count);
        try expect(q.decode_scale >= 2.0 * f32_min_normal);

        for (0..qbvh8_branching) |slot| {
            if (slot < valid_count) {
                const decoded_lo: f32 = q.origin + _f32(q.qlo[slot]) * q.decode_scale;
                const decoded_hi: f32 = q.origin + _f32(q.qhi[slot]) * q.decode_scale;
                try expect(decoded_lo <= lowers[slot]);
                try expect(decoded_hi >= uppers[slot]);
                checked_boxes += 1;
            } else {
                try expectEqual(@as(u8, 255), q.qlo[slot]);
                try expectEqual(@as(u8, 0), q.qhi[slot]);
            }
        }
    }
    try expect(checked_boxes >= 100_000);
}

test "bvh: QBVH8 matches brute-force oracle across all 3 modes (closest & occluded) and duplicate centroids" {
    const gpa: Allocator = testing_allocator;
    const mesh_sizes = [_]usize{ 1, 2, 17, 128, 512 };

    for (mesh_sizes, 0..) |count, mesh_idx| {
        const tris: []Triangle = try buildRandomTriangleSoup(gpa, count, 0xCAFE_8000 + mesh_idx);
        defer gpa.free(tris);

        var qbvh: Qbvh8 = try buildQbvh8(gpa, tris, .{});
        defer qbvh.deinit(gpa);

        // Verify `toWords`/`fromWords`, `packGpuBuffers`, and strict `parent < child` layout invariant.
        const node_words: []u32 = try gpa.alloc(u32, qbvh.nodes.len * qbvh8_node_words);
        defer gpa.free(node_words);
        const prim_words: []u32 = try gpa.alloc(u32, qbvh.prims.len * tri_vertex_words);
        defer gpa.free(prim_words);
        const meta_words: []u32 = try gpa.alloc(u32, qbvh.prims.len * tri_meta_words);
        defer gpa.free(meta_words);
        qbvh.packGpuBuffers(node_words, prim_words, meta_words);

        for (qbvh.nodes, 0..) |node, node_idx| {
            const base: usize = node_idx * qbvh8_node_words;
            var raw: [qbvh8_node_words]u32 = undefined;
            @memcpy(&raw, node_words[base .. base + qbvh8_node_words]);
            const rt_node: Qbvh8Node = .fromWords(raw);
            try expectEqual(node.child_base_idx, rt_node.child_base_idx);
            try expectEqual(node.tri_base_idx, rt_node.tri_base_idx);
            try expectEqual(node.meta_lo, rt_node.meta_lo);
            try expectEqual(node.meta_hi, rt_node.meta_hi);

            var slot: u32 = 0;
            while (slot < qbvh8_branching) : (slot += 1) {
                const meta: u32 = rt_node.slotMeta(slot);
                if (isQbvh8InternalMeta(meta)) {
                    const child_idx: u32 = rt_node.child_base_idx + qbvh8InternalChildOffset(meta);
                    try expect(child_idx > _u32(node_idx));
                    try expect(child_idx < _u32(qbvh.nodes.len));
                }
            }
        }

        var prng: DefaultPrng = .init(0xBEEF_8000 + mesh_idx);
        const rng: Random = prng.random();
        const ray_count: usize = 250;

        inline for ([_]RobustMode{ .fast_moeller, .robust_pluecker, .robust_woop }) |mode| {
            var ray_idx: usize = 0;
            while (ray_idx < ray_count) : (ray_idx += 1) {
                const origin: Vec = vec(
                    randRange(rng, -8.0, 8.0),
                    randRange(rng, -8.0, 8.0),
                    randRange(rng, -8.0, 8.0),
                );
                const target: Vec = vec(
                    randRange(rng, -4.0, 4.0),
                    randRange(rng, -4.0, 4.0),
                    randRange(rng, -4.0, 4.0),
                );
                const ray: TraceRay = .{
                    .origin = origin,
                    .dir = normalize3(target - origin),
                    .t_near = 1.0e-4,
                    .t_far = 100.0,
                };

                var trace_stats: TraceStats = .{};
                const qbvh_hit: ?Hit = traceQbvh8(.closest, mode, .none, &qbvh, ray, &trace_stats);
                const ref_hit: ?Hit = traceBruteForce(.closest, mode, .none, tris, ray);
                try expectEqual(@as(u32, 0), trace_stats.stack_overflows);

                if (ref_hit) |ref| {
                    try expect(qbvh_hit != null);
                    const got: Hit = qbvh_hit.?;
                    try expectApproxEqAbs(ref.t, got.t, 1.0e-4);
                    if (got.prim_id == ref.prim_id) {
                        try expectApproxEqAbs(ref.u, got.u, 1.0e-4);
                        try expectApproxEqAbs(ref.v, got.v, 1.0e-4);
                    } else {
                        const tie_pre: WoopPrecalc = .init(ray.dir);
                        const tie_hit: ?TriHit = intersectTriangle(
                            mode,
                            .none,
                            ray,
                            tie_pre,
                            tris[got.prim_id].verts(),
                        );
                        try expect(tie_hit != null);
                        try expectApproxEqAbs(ref.t, tie_hit.?.t, 1.0e-4);
                    }
                } else {
                    try expect(qbvh_hit == null);
                }

                const qbvh_occ: bool = traceQbvh8(.occluded, mode, .none, &qbvh, ray, null) != null;
                const ref_occ: bool = traceBruteForce(.occluded, mode, .none, tris, ray) != null;
                try expectEqual(ref_occ, qbvh_occ);
            }
        }
    }

    // Degenerate 16 concentric triangles sharing centroid (0, 0, 0).
    const concentric: []Triangle = try gpa.alloc(Triangle, 16);
    defer gpa.free(concentric);
    for (concentric, 0..) |*tri, i| {
        const angle: f32 = _f32(i) * 0.3926991;
        const cos_a: f32 = @cos(angle);
        const sin_a: f32 = @sin(angle);
        tri.* = .{
            .v0 = vec(cos_a, sin_a, 0.0),
            .v1 = vec(-0.5 * cos_a - 0.866 * sin_a, -0.5 * sin_a + 0.866 * cos_a, 0.0),
            .v2 = vec(-0.5 * cos_a + 0.866 * sin_a, -0.5 * sin_a - 0.866 * cos_a, 0.0),
            .prim_id = _u32(i),
        };
    }
    var conc_qbvh: Qbvh8 = try buildQbvh8(gpa, concentric, .{});
    defer conc_qbvh.deinit(gpa);

    const conc_ray: TraceRay = .{
        .origin = vec(0.1, 0.1, 3.0),
        .dir = vec(0.0, 0.0, -1.0),
    };
    const conc_got: ?Hit = traceQbvh8(.closest, .robust_woop, .none, &conc_qbvh, conc_ray, null);
    const conc_ref: ?Hit = traceBruteForce(.closest, .robust_woop, .none, concentric, conc_ray);
    try expect(conc_got != null and conc_ref != null);
    try expectApproxEqAbs(conc_ref.?.t, conc_got.?.t, 1.0e-5);
}

test "bvh: QBVH8 vs BVH2 traversal comparison and 0-crack watertightness on 2,048-triangle grid" {
    const gpa: Allocator = testing_allocator;
    const cols: u32 = 32;
    const rows: u32 = 32;
    var grid: DisplacedGrid = try buildDisplacedGridMesh(
        gpa,
        cols,
        rows,
        vec(13.73, -7.29, 5.11),
        3.5,
    );
    defer grid.deinit(gpa);

    var bvh2: Bvh2 = try buildBvh2(gpa, grid.tris, .{});
    defer bvh2.deinit(gpa);
    var qbvh8: Qbvh8 = try buildQbvh8(gpa, grid.tris, .{});
    defer qbvh8.deinit(gpa);

    // Wide 8-ary tree must use far fewer nodes, smaller memory footprint, and shallower depth.
    try expect(qbvh8.stats.node_count < bvh2.stats.node_count / 3);
    try expect(qbvh8.stats.max_depth < bvh2.stats.max_depth);
    try expect(qbvh8.stats.avg_depth < bvh2.stats.avg_depth);
    try expect(qbvh8.stats.bvh_bytes < bvh2.stats.bvh_bytes);

    var prng: DefaultPrng = .init(0x7777_8888);
    const rng: Random = prng.random();
    const probe_rays: usize = 1_000;
    var bvh2_nodes_total: u64 = 0;
    var qbvh8_nodes_total: u64 = 0;

    const yaw: f32 = 0.6180339887;
    const pitch: f32 = 0.3712345;
    const grid_up: Vec = vec(
        @sin(pitch) * @sin(yaw),
        @cos(pitch),
        @sin(pitch) * @cos(yaw),
    );
    const vx_count: usize = @as(usize, cols) + 1;

    for (0..probe_rays) |_| {
        const col: usize = 1 + rng.uintLessThan(usize, cols - 2);
        const row: usize = 1 + rng.uintLessThan(usize, rows - 2);
        const target: Vec = grid.verts[row * vx_count + col];
        const origin: Vec = target + grid_up * splat(randRange(rng, 5.0, 12.0)) + vec(
            randRange(rng, -2.0, 2.0),
            randRange(rng, -2.0, 2.0),
            randRange(rng, -2.0, 2.0),
        );
        const ray: TraceRay = .{
            .origin = origin,
            .dir = normalize3(target - origin),
            .t_near = 1.0e-4,
            .t_far = 1.0e5,
        };
        var s2: TraceStats = .{};
        var s8: TraceStats = .{};
        const h2: ?Hit = traceBvh2(.closest, .robust_woop, .none, &bvh2, ray, &s2);
        const h8: ?Hit = traceQbvh8(.closest, .robust_woop, .none, &qbvh8, ray, &s8);
        try expectEqual(@as(u32, 0), s2.stack_overflows);
        try expectEqual(@as(u32, 0), s8.stack_overflows);
        try expect(h2 != null and h8 != null);
        try expectApproxEqAbs(h2.?.t, h8.?.t, 1.0e-4);
        bvh2_nodes_total += s2.node_steps;
        qbvh8_nodes_total += s8.node_steps;
    }
    // 8-wide traversal should visit well under half as many nodes per ray as BVH2.
    try expect(qbvh8_nodes_total * 2 < bvh2_nodes_total);

    // 20,000 targeted shared-edge and shared-vertex crack-stress rays through QBVH8:
    // conservative 8-bit quantization must never introduce a single crack.
    const stress_rays: usize = 20_000;
    var woop_cracks: u32 = 0;
    var pluecker_edge_cracks: u32 = 0;
    var i: usize = 0;
    while (i < stress_rays) : (i += 1) {
        const col: usize = 2 + rng.uintLessThan(usize, cols - 4);
        const row: usize = 2 + rng.uintLessThan(usize, rows - 4);
        const corner_00: usize = row * vx_count + col;
        const p00: Vec = grid.verts[corner_00];
        const p10: Vec = grid.verts[corner_00 + 1];
        const p01: Vec = grid.verts[corner_00 + vx_count];
        const p11: Vec = grid.verts[corner_00 + vx_count + 1];
        const is_vertex_ray: bool = (i & 3) == 0;
        const target: Vec = switch (i & 3) {
            0 => p00,
            1 => p00 + (p11 - p00) * splat(rng.float(f32)),
            2 => p00 + (p10 - p00) * splat(rng.float(f32)),
            else => p00 + (p01 - p00) * splat(rng.float(f32)),
        };
        const origin: Vec = target + grid_up * splat(randRange(rng, 6.0, 14.0)) + vec(
            randRange(rng, -1.8, 1.8),
            randRange(rng, -1.8, 1.8),
            randRange(rng, -1.8, 1.8),
        );
        const ray: TraceRay = .{
            .origin = origin,
            .dir = normalize3(target - origin),
            .t_near = 1.0e-4,
            .t_far = 1.0e5,
        };
        if (traceQbvh8(.occluded, .robust_woop, .none, &qbvh8, ray, null) == null) {
            woop_cracks += 1;
        }
        if (!is_vertex_ray and traceQbvh8(.occluded, .robust_pluecker, .none, &qbvh8, ray, null) == null) {
            pluecker_edge_cracks += 1;
        }
    }
    try expectEqual(@as(u32, 0), woop_cracks);
    try expectEqual(@as(u32, 0), pluecker_edge_cracks);
}

test "bvh: LOW Morton LBVH + 4-pass radix sort + SAH rotations match brute-force oracle (BVH2 & QBVH8)" {
    const gpa: Allocator = testing_allocator;

    // 1. Direct radix sort verification on 2,048 random 30-bit keys.
    var prng: DefaultPrng = .init(0x1040_BEEF);
    const rng: Random = prng.random();
    const keys: []MortonPrim = try gpa.alloc(MortonPrim, 2_048);
    defer gpa.free(keys);
    const scratch_keys: []MortonPrim = try gpa.alloc(MortonPrim, 2_048);
    defer gpa.free(scratch_keys);
    for (keys, 0..) |*item, idx| {
        item.* = .{ .code = rng.int(u32) & 0x3FFF_FFFF, .prim_index = _u32(idx) };
    }
    radixSortMortonPrims(keys, scratch_keys);
    for (1..keys.len) |i| {
        try expect(keys[i - 1].code <= keys[i].code);
    }

    // 2. Build LOW BVH2 & QBVH8 on random soup + tightly clustered geometry (triggers local re-encoding).
    const tris: []Triangle = try buildRandomTriangleSoup(gpa, 512, 0x1040_CAFE);
    defer gpa.free(tris);
    // Collapse first 32 triangles into a microscopic sub-box to trigger local Morton re-encoding.
    for (tris[0..32]) |*tri| {
        const tiny: Vec = vec(0.0005, 0.0005, 0.0005);
        tri.v0 = tri.v0 * tiny + vec(2.0, 2.0, 2.0);
        tri.v1 = tri.v1 * tiny + vec(2.0, 2.0, 2.0);
        tri.v2 = tri.v2 * tiny + vec(2.0, 2.0, 2.0);
    }

    const low_cfg: BuildConfig = .{ .quality = .low };
    var bvh2_low: Bvh2 = try buildBvh2(gpa, tris, low_cfg);
    defer bvh2_low.deinit(gpa);
    var qbvh8_low: Qbvh8 = try buildQbvh8(gpa, tris, low_cfg);
    defer qbvh8_low.deinit(gpa);

    try expectApproxEqAbs(@as(f32, 1.0), bvh2_low.stats.duplication_factor, 1.0e-5);
    try expectApproxEqAbs(@as(f32, 1.0), qbvh8_low.stats.duplication_factor, 1.0e-5);

    // Verify strict `parent < child` layout invariant on both LOW trees (required by REFIT).
    for (bvh2_low.nodes, 0..) |node, node_idx| {
        if (!node.isLeaf()) {
            try expect(node.first_child_or_prim > _u32(node_idx));
        }
    }
    for (qbvh8_low.nodes, 0..) |node, node_idx| {
        var slot: u32 = 0;
        while (slot < qbvh8_branching) : (slot += 1) {
            const meta: u32 = node.slotMeta(slot);
            if (isQbvh8InternalMeta(meta)) {
                const child_idx: u32 = node.child_base_idx + qbvh8InternalChildOffset(meta);
                try expect(child_idx > _u32(node_idx));
            }
        }
    }

    // Verify brute-force oracle match across 400 random rays (.closest and .occluded).
    for (0..400) |_| {
        const origin: Vec = vec(randRange(rng, -8.0, 8.0), randRange(rng, -8.0, 8.0), randRange(rng, -8.0, 8.0));
        const target: Vec = vec(randRange(rng, -4.0, 4.0), randRange(rng, -4.0, 4.0), randRange(rng, -4.0, 4.0));
        const ray: TraceRay = .{
            .origin = origin,
            .dir = normalize3(target - origin),
            .t_near = 1.0e-4,
            .t_far = 100.0,
        };
        const ref_hit: ?Hit = traceBruteForce(.closest, .robust_pluecker, .none, tris, ray);
        const h2: ?Hit = traceBvh2(.closest, .robust_pluecker, .none, &bvh2_low, ray, null);
        const h8: ?Hit = traceQbvh8(.closest, .robust_pluecker, .none, &qbvh8_low, ray, null);
        try expectEqual(ref_hit != null, h2 != null);
        try expectEqual(ref_hit != null, h8 != null);
        if (ref_hit) |ref| {
            try expectApproxEqAbs(ref.t, h2.?.t, 1.0e-4);
            try expectApproxEqAbs(ref.t, h8.?.t, 1.0e-4);
        }
        const ref_occ: bool = traceBruteForce(.occluded, .robust_pluecker, .none, tris, ray) != null;
        try expectEqual(ref_occ, traceBvh2(.occluded, .robust_pluecker, .none, &bvh2_low, ray, null) != null);
        try expectEqual(ref_occ, traceQbvh8(.occluded, .robust_pluecker, .none, &qbvh8_low, ray, null) != null);
    }
}

test "bvh: HIGH 16-bin spatial splits + presplits cut SAH cost on diagonal slats and match brute-force oracle" {
    const gpa: Allocator = testing_allocator;
    const slats: []Triangle = try buildDiagonalSlatsMesh(gpa);
    defer gpa.free(slats);

    var bvh2_med: Bvh2 = try buildBvh2(gpa, slats, .{ .quality = .medium });
    defer bvh2_med.deinit(gpa);
    var bvh2_high: Bvh2 = try buildBvh2(gpa, slats, .{ .quality = .high });
    defer bvh2_high.deinit(gpa);

    var qbvh8_med: Qbvh8 = try buildQbvh8(gpa, slats, .{ .quality = .medium });
    defer qbvh8_med.deinit(gpa);
    var qbvh8_high: Qbvh8 = try buildQbvh8(gpa, slats, .{ .quality = .high });
    defer qbvh8_high.deinit(gpa);

    // Spatial splits + presplits must strictly reduce SAH cost while staying within the 1.2x budget.
    try expect(bvh2_high.stats.sah_cost < bvh2_med.stats.sah_cost);
    try expect(qbvh8_high.stats.sah_cost < qbvh8_med.stats.sah_cost);
    try expect(bvh2_high.stats.duplication_factor > 1.0);
    try expect(bvh2_high.stats.duplication_factor <= 1.25);
    try expect(qbvh8_high.stats.duplication_factor > 1.0);
    try expect(qbvh8_high.stats.duplication_factor <= 1.25);

    var prng: DefaultPrng = .init(0x5A71_A150);
    const rng: Random = prng.random();
    for (0..500) |_| {
        const origin: Vec = vec(randRange(rng, -5.0, 5.0), randRange(rng, -5.0, 5.0), randRange(rng, -5.0, 5.0));
        const target: Vec = vec(randRange(rng, -2.5, 2.5), randRange(rng, -2.5, 2.5), randRange(rng, -2.5, 2.5));
        const ray: TraceRay = .{
            .origin = origin,
            .dir = normalize3(target - origin),
            .t_near = 1.0e-4,
            .t_far = 100.0,
        };
        const ref_hit: ?Hit = traceBruteForce(.closest, .robust_woop, .none, slats, ray);
        const h2: ?Hit = traceBvh2(.closest, .robust_woop, .none, &bvh2_high, ray, null);
        const h8: ?Hit = traceQbvh8(.closest, .robust_woop, .none, &qbvh8_high, ray, null);
        try expectEqual(ref_hit != null, h2 != null);
        try expectEqual(ref_hit != null, h8 != null);
        if (ref_hit) |ref| {
            try expectApproxEqAbs(ref.t, h2.?.t, 1.0e-4);
            try expectApproxEqAbs(ref.t, h8.?.t, 1.0e-4);
        }
    }
}

test "bvh: REFIT updates deformed meshes in a single reverse pass matching brute-force oracle (BVH2 & QBVH8)" {
    const gpa: Allocator = testing_allocator;
    var grid: DisplacedGrid = try buildDisplacedGridMesh(gpa, 16, 16, vec(0.0, 0.0, 0.0), 2.5);
    defer grid.deinit(gpa);

    var bvh2: Bvh2 = try buildBvh2(gpa, grid.tris, .{ .quality = .medium });
    defer bvh2.deinit(gpa);
    var qbvh8: Qbvh8 = try buildQbvh8(gpa, grid.tris, .{ .quality = .medium });
    defer qbvh8.deinit(gpa);

    const scratch_bounds: []Bounds3 = try gpa.alloc(Bounds3, qbvh8.nodes.len);
    defer gpa.free(scratch_bounds);

    var prng: DefaultPrng = .init(0x4EF1_7000);
    const rng: Random = prng.random();

    // Deform across 3 distinct wave phases and refit BOTH trees with zero topology rebuild.
    for ([_]f32{ 0.8, 2.1, 3.7 }) |phase| {
        deformDisplacedGridMesh(&grid, vec(0.0, 0.0, 0.0), 2.5, phase);
        refitBvh2(&bvh2, grid.tris);
        refitQbvh8(&qbvh8, grid.tris, scratch_bounds);

        for (0..300) |_| {
            const origin: Vec = vec(randRange(rng, -4.0, 4.0), 5.0, randRange(rng, -4.0, 4.0));
            const target: Vec = vec(randRange(rng, -2.5, 2.5), 0.0, randRange(rng, -2.5, 2.5));
            const ray: TraceRay = .{
                .origin = origin,
                .dir = normalize3(target - origin),
                .t_near = 1.0e-4,
                .t_far = 100.0,
            };
            const ref_hit: ?Hit = traceBruteForce(.closest, .robust_pluecker, .none, grid.tris, ray);
            const h2: ?Hit = traceBvh2(.closest, .robust_pluecker, .none, &bvh2, ray, null);
            const h8: ?Hit = traceQbvh8(.closest, .robust_pluecker, .none, &qbvh8, ray, null);
            try expectEqual(ref_hit != null, h2 != null);
            try expectEqual(ref_hit != null, h8 != null);
            if (ref_hit) |ref| {
                try expectApproxEqAbs(ref.t, h2.?.t, 1.0e-4);
                try expectApproxEqAbs(ref.t, h8.?.t, 1.0e-4);
            }
        }
    }
}
