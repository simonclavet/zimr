//! Cubyz GPU/CPU Frustum Culling & DrawIndirect Builder (examples/cubyz/cubyz_compute.zig)
//!
//! Written once in zimr's `kompute` DSL so the exact same kernel runs:
//!   - on the GPU as a compute pass writing directly into the borrowed `STORAGE | INDIRECT`
//!     command buffer (`wgpu.render_pass.drawIndirect`) when `indirect-first-instance` is available;
//!   - on the CPU twin (zero-GPU unit tests in `test-cubyz`, and universal fallback on WebGPU
//!     devices without `indirect-first-instance`).
//!
//! Implements the near-camera AABB guard from Cubyz (`occlusionTestVertex:52`) so a chunk whose
//! bounding box surrounds the camera is never erroneously clipped by the near plane.
//!
//! Licensed under GNU GPLv3 (see `examples/cubyz/LICENSE`).

const k = @import("kompute");
const zm = @import("zm");
const Vec = zm.Vec;

/// Maximum resident render chunk slots handled in one indirect cull dispatch.
pub const max_chunk_slots: u32 = 2048;

pub const config = k.Config{ .max = max_chunk_slots, .workgroup = 64 };

/// Strictly 4 storage buffers (well inside WebGPU's guaranteed 8-buffer per-stage limit).
pub const Buffers = struct {
    /// Floating-origin-relative chunk AABB min corner (`xyz`) and `voxel_scale` (`w`).
    chunk_aabb_min: [max_chunk_slots]Vec,
    /// Floating-origin-relative chunk AABB max corner (`xyz`) and `active` flag (`w`: 1.0 active, 0.0 free).
    chunk_aabb_max: [max_chunk_slots]Vec,
    /// Per-slot draw range (4 x u32): `[0]=vertex_count, [1]=first_vertex, [2]=chunk_slot, [3]=flags`.
    chunk_ranges: [max_chunk_slots * 4]u32,
    /// Output DrawIndirectArgs (4 x u32): `[0]=vertex_count, [1]=instance_count, [2]=first_vertex, [3]=first_instance`.
    indirect_cmds: [max_chunk_slots * 4]u32,
};

/// 112-byte uniform block (7 x 16 bytes, scalar fields only for strict WGSL std140 layout).
/// Six inward-facing frustum planes `dot(n, p) + d >= 0`, plus camera local position for the
/// near-camera AABB guard.
pub const Params = extern struct {
    p0_x: f32 = 0.0,
    p0_y: f32 = 0.0,
    p0_z: f32 = 0.0,
    p0_w: f32 = 0.0,

    p1_x: f32 = 0.0,
    p1_y: f32 = 0.0,
    p1_z: f32 = 0.0,
    p1_w: f32 = 0.0,

    p2_x: f32 = 0.0,
    p2_y: f32 = 0.0,
    p2_z: f32 = 0.0,
    p2_w: f32 = 0.0,

    p3_x: f32 = 0.0,
    p3_y: f32 = 0.0,
    p3_z: f32 = 0.0,
    p3_w: f32 = 0.0,

    p4_x: f32 = 0.0,
    p4_y: f32 = 0.0,
    p4_z: f32 = 0.0,
    p4_w: f32 = 0.0,

    p5_x: f32 = 0.0,
    p5_y: f32 = 0.0,
    p5_z: f32 = 0.0,
    p5_w: f32 = 0.0,

    cam_x: f32 = 0.0,
    cam_y: f32 = 0.0,
    cam_z: f32 = 0.0,
    chunk_count: u32 = 0,
};

pub const g = k.Globals(@This());
const b_aabb_min = g.bind(.chunk_aabb_min);
const b_aabb_max = g.bind(.chunk_aabb_max);
const b_ranges = g.bind(.chunk_ranges);
const b_indirect = g.bind(.indirect_cmds);

fn aabbOutsidePlane(
    min_p: Vec,
    max_p: Vec,
    nx: f32,
    ny: f32,
    nz: f32,
    pw: f32,
) bool {
    const px: f32 = if (nx >= 0.0) max_p[0] else min_p[0];
    const py: f32 = if (ny >= 0.0) max_p[1] else min_p[1];
    const pz: f32 = if (nz >= 0.0) max_p[2] else min_p[2];
    const signed_dist: f32 = nx * px + ny * py + nz * pz + pw;
    return signed_dist < 0.0;
}

/// Evaluate visibility for one chunk slot and emit its 16-byte `DrawIndirectArgs`.
pub fn buildChunkIndirectDraws(c: k.Ctx(@This())) void {
    const id: u32 = c.id;
    if (id >= c.params.chunk_count or id >= max_chunk_slots) {
        return;
    }

    const base: u32 = id * 4;
    const min_p: Vec = b_aabb_min[id];
    const max_p: Vec = b_aabb_max[id];
    const vertex_count: u32 = b_ranges[base + 0];
    const first_vertex: u32 = b_ranges[base + 1];
    const chunk_slot: u32 = b_ranges[base + 2];

    const slot_is_active: bool = max_p[3] > 0.5 and vertex_count > 0;
    if (!slot_is_active) {
        b_indirect[base + 0] = 0;
        b_indirect[base + 1] = 0;
        b_indirect[base + 2] = 0;
        b_indirect[base + 3] = chunk_slot;
        return;
    }

    // Near-camera AABB guard (absorbs Cubyz `occlusionTestVertex:52`): when the camera lies inside
    // or right next to a chunk's bounding box, keep it visible unconditionally.
    const pad: f32 = 2.0;
    const cam_near_box: bool = c.params.cam_x >= min_p[0] - pad and
        c.params.cam_x <= max_p[0] + pad and
        c.params.cam_y >= min_p[1] - pad and
        c.params.cam_y <= max_p[1] + pad and
        c.params.cam_z >= min_p[2] - pad and
        c.params.cam_z <= max_p[2] + pad;

    var visible: bool = true;
    if (!cam_near_box) {
        const out0: bool = aabbOutsidePlane(min_p, max_p, c.params.p0_x, c.params.p0_y, c.params.p0_z, c.params.p0_w);
        const out1: bool = aabbOutsidePlane(min_p, max_p, c.params.p1_x, c.params.p1_y, c.params.p1_z, c.params.p1_w);
        const out2: bool = aabbOutsidePlane(min_p, max_p, c.params.p2_x, c.params.p2_y, c.params.p2_z, c.params.p2_w);
        const out3: bool = aabbOutsidePlane(min_p, max_p, c.params.p3_x, c.params.p3_y, c.params.p3_z, c.params.p3_w);
        const out4: bool = aabbOutsidePlane(min_p, max_p, c.params.p4_x, c.params.p4_y, c.params.p4_z, c.params.p4_w);
        const out5: bool = aabbOutsidePlane(min_p, max_p, c.params.p5_x, c.params.p5_y, c.params.p5_z, c.params.p5_w);
        if (out0 or out1 or out2 or out3 or out4 or out5) {
            visible = false;
        }
    }

    if (visible) {
        b_indirect[base + 0] = vertex_count;
        b_indirect[base + 1] = 1;
        b_indirect[base + 2] = first_vertex;
        b_indirect[base + 3] = chunk_slot;
    } else {
        b_indirect[base + 0] = 0;
        b_indirect[base + 1] = 0;
        b_indirect[base + 2] = first_vertex;
        b_indirect[base + 3] = chunk_slot;
    }
}

comptime {
    k.installKernel(@This(), "buildChunkIndirectDraws");
}
