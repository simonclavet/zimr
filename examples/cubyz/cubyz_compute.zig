//! Cubyz GPU/CPU Frustum Culling & DrawIndirect Builder (examples/cubyz/cubyz_compute.zig)
//!
//! Think of this tiny file as the traffic cop sitting right in front of the terrain draw pass.
//! Every frame, `WorldRenderer.renderWorld` (in `renderer.zig`) has up to `max_chunk_slots` resident
//! chunk meshes parked in the GPU face arena, and it does not want to burn vertex shader time on
//! chunks sitting behind the player's back.
//!
//! Because this kernel is written once in zimr's `kompute` DSL, the exact same Zig source drives
//! two execution paths:
//!   - On the GPU: `WorldRenderer.attachGpuCullPipe` compiles it via `kompute` into WGSL and binds
//!     the renderer's own `STORAGE | INDIRECT` buffer (`indirect_cmds`) so `WorldRenderer.renderWorld`
//!     can dispatch `buildChunkIndirectDraws` and immediately feed the output straight into
//!     `wgpu.render_pass.drawIndirect` -- zero CPU readback.
//!   - On the CPU: `cubyz.zig`'s unit tests call `buildChunkIndirectDraws` directly through the
//!     host `kompute` runner with no GPU needed, and WebGPU devices lacking `indirect-first-instance`
//!     run the matching frustum test on the CPU in `renderer.zig`.
//!
//! One subtle detail ported from upstream Cubyz (`occlusionTestVertex:52`): when the camera sits
//! inside or within 2 meters of a chunk's AABB, we keep that chunk visible unconditionally so the
//! near clip plane never accidentally drops the ground right under your feet.
//!
//! Licensed under GNU GPLv3 (see `examples/cubyz/LICENSE`).

const k = @import("kompute");
const zm = @import("zm");
const Vec = zm.Vec;

/// Upper bound on resident chunk mesh slots culled in one indirect compute dispatch.
/// Sized to match `WorldRenderer`'s slot table and indirect command buffer in `renderer.zig`.
pub const max_chunk_slots: u32 = 4096;

/// `kompute` dispatch settings: 64 threads per workgroup covers one chunk slot per lane cleanly.
pub const config = k.Config{ .max = max_chunk_slots, .workgroup = 64 };

/// Storage buffers shared between `WorldRenderer` (which uploads chunk bounds/ranges on the CPU)
/// and `buildChunkIndirectDraws` (which writes the indirect draw commands on the GPU).
/// Kept to exactly 4 buffers so we stay well below WebGPU's guaranteed 8-buffer per-stage limit.
pub const Buffers = struct {
    /// The least corner of the box around the chunk's faces, in meters from the floating origin (`xyz`), and the side
    /// of the chunk's voxels, in blocks (`w`).
    /// Updated by `WorldRenderer.rebuildAndUploadChunkDescriptors` on chunk loads or origin shifts.
    chunk_aabb_min: [max_chunk_slots]Vec,
    /// Floating-origin-relative chunk AABB max corner (`xyz`) and `active` flag (`w`: 1.0 active, 0.0 free).
    chunk_aabb_max: [max_chunk_slots]Vec,
    /// Per-slot draw range packed as 4 x u32: `[0]=vertex_count, [1]=first_vertex, [2]=chunk_slot, [3]=flags`.
    /// Written by `WorldRenderer` when a chunk's mesh lands in `GpuFaceArena`.
    chunk_ranges: [max_chunk_slots * 4]u32,
    /// Output `DrawIndirectArgs` (4 x u32): `[0]=vertex_count, [1]=instance_count, [2]=first_vertex,
    /// [3]=first_instance`. Borrowed from `WorldRenderer`'s GPU indirect buffer so the render pass
    /// can consume it directly without copying.
    indirect_cmds: [max_chunk_slots * 4]u32,
};

/// 112-byte uniform block (7 x 16 bytes) filled every frame by `WorldRenderer.renderWorld` before
/// dispatching `buildChunkIndirectDraws`.
/// Uses scalar fields only so Zig's `extern struct` layout matches WGSL `std140` byte-for-byte.
/// Holds the six inward-facing frustum planes (`dot(n, p) + d >= 0` means inside), the camera's
/// floating-origin-local position for the near-camera guard, and the active slot ceiling.
pub const Params = extern struct {
    left_nx: f32 = 0.0,
    left_ny: f32 = 0.0,
    left_nz: f32 = 0.0,
    left_d: f32 = 0.0,

    right_nx: f32 = 0.0,
    right_ny: f32 = 0.0,
    right_nz: f32 = 0.0,
    right_d: f32 = 0.0,

    bottom_nx: f32 = 0.0,
    bottom_ny: f32 = 0.0,
    bottom_nz: f32 = 0.0,
    bottom_d: f32 = 0.0,

    top_nx: f32 = 0.0,
    top_ny: f32 = 0.0,
    top_nz: f32 = 0.0,
    top_d: f32 = 0.0,

    near_nx: f32 = 0.0,
    near_ny: f32 = 0.0,
    near_nz: f32 = 0.0,
    near_d: f32 = 0.0,

    far_nx: f32 = 0.0,
    far_ny: f32 = 0.0,
    far_nz: f32 = 0.0,
    far_d: f32 = 0.0,

    camera_x: f32 = 0.0,
    camera_y: f32 = 0.0,
    camera_z: f32 = 0.0,
    chunk_count: u32 = 0,
};

pub const g = k.Globals(@This());
const chunk_aabb_min_buf = g.bind(.chunk_aabb_min);
const chunk_aabb_max_buf = g.bind(.chunk_aabb_max);
const chunk_ranges_buf = g.bind(.chunk_ranges);
const indirect_cmds_buf = g.bind(.indirect_cmds);

/// Standard p-vertex frustum plane test called six times by `buildChunkIndirectDraws`.
/// Picks the AABB corner furthest in the direction of the inward plane normal; if even that
/// best-case corner lies behind the plane (`signed_distance < 0`), the whole chunk is outside
/// the view frustum and can be skipped safely.
fn aabbOutsidePlane(
    aabb_min: Vec,
    aabb_max: Vec,
    plane_nx: f32,
    plane_ny: f32,
    plane_nz: f32,
    plane_d: f32,
) bool {
    const positive_x: f32 = if (plane_nx >= 0.0) aabb_max[0] else aabb_min[0];
    const positive_y: f32 = if (plane_ny >= 0.0) aabb_max[1] else aabb_min[1];
    const positive_z: f32 = if (plane_nz >= 0.0) aabb_max[2] else aabb_min[2];
    const signed_distance: f32 = plane_nx * positive_x + plane_ny * positive_y + plane_nz * positive_z + plane_d;
    return signed_distance < 0.0;
}

/// Frustum-cull one resident chunk slot (`ctx.id`) and write its 16-byte `DrawIndirectArgs`.
///
/// Called every frame on the GPU via `WorldRenderer.renderWorld` (`cull_pipe.run(...)`) when
/// indirect drawing is active, and called directly on the CPU by `cubyz.zig`'s frustum-culling unit
/// test. Visible chunks get `instance_count = 1` with `first_instance = chunk_slot` (so the terrain
/// vertex shader can fetch per-chunk origin and LOD scale by slot index); culled or empty slots
/// get `vertex_count = 0, instance_count = 0` so the GPU skips them with near-zero overhead.
pub fn buildChunkIndirectDraws(ctx: k.Ctx(@This())) void {
    const slot_index: u32 = ctx.id;
    if (slot_index >= ctx.params.chunk_count or slot_index >= max_chunk_slots) {
        return;
    }

    const command_base: u32 = slot_index * 4;
    const aabb_min: Vec = chunk_aabb_min_buf[slot_index];
    const aabb_max: Vec = chunk_aabb_max_buf[slot_index];
    const vertex_count: u32 = chunk_ranges_buf[command_base + 0];
    const first_vertex: u32 = chunk_ranges_buf[command_base + 1];
    const chunk_slot: u32 = chunk_ranges_buf[command_base + 2];

    const slot_is_active: bool = aabb_max[3] > 0.5 and vertex_count > 0;
    if (!slot_is_active) {
        indirect_cmds_buf[command_base + 0] = 0;
        indirect_cmds_buf[command_base + 1] = 0;
        indirect_cmds_buf[command_base + 2] = 0;
        indirect_cmds_buf[command_base + 3] = chunk_slot;
        return;
    }

    // Near-camera AABB guard (from Cubyz `occlusionTestVertex:52`): when the camera sits inside
    // or within 2 meters of a chunk's bounding box, keep it visible unconditionally so grazing
    // the near clip plane never causes the chunk you are standing on to blink out.
    const near_camera_pad: f32 = 2.0;
    const camera_inside_padded_aabb: bool = ctx.params.camera_x >= aabb_min[0] - near_camera_pad and
        ctx.params.camera_x <= aabb_max[0] + near_camera_pad and
        ctx.params.camera_y >= aabb_min[1] - near_camera_pad and
        ctx.params.camera_y <= aabb_max[1] + near_camera_pad and
        ctx.params.camera_z >= aabb_min[2] - near_camera_pad and
        ctx.params.camera_z <= aabb_max[2] + near_camera_pad;

    var is_visible: bool = true;
    if (!camera_inside_padded_aabb) {
        const outside_left: bool = aabbOutsidePlane(
            aabb_min,
            aabb_max,
            ctx.params.left_nx,
            ctx.params.left_ny,
            ctx.params.left_nz,
            ctx.params.left_d,
        );
        const outside_right: bool = aabbOutsidePlane(
            aabb_min,
            aabb_max,
            ctx.params.right_nx,
            ctx.params.right_ny,
            ctx.params.right_nz,
            ctx.params.right_d,
        );
        const outside_bottom: bool = aabbOutsidePlane(
            aabb_min,
            aabb_max,
            ctx.params.bottom_nx,
            ctx.params.bottom_ny,
            ctx.params.bottom_nz,
            ctx.params.bottom_d,
        );
        const outside_top: bool = aabbOutsidePlane(
            aabb_min,
            aabb_max,
            ctx.params.top_nx,
            ctx.params.top_ny,
            ctx.params.top_nz,
            ctx.params.top_d,
        );
        const outside_near: bool = aabbOutsidePlane(
            aabb_min,
            aabb_max,
            ctx.params.near_nx,
            ctx.params.near_ny,
            ctx.params.near_nz,
            ctx.params.near_d,
        );
        const outside_far: bool = aabbOutsidePlane(
            aabb_min,
            aabb_max,
            ctx.params.far_nx,
            ctx.params.far_ny,
            ctx.params.far_nz,
            ctx.params.far_d,
        );
        if (outside_left or outside_right or outside_bottom or outside_top or outside_near or outside_far) {
            is_visible = false;
        }
    }

    if (is_visible) {
        indirect_cmds_buf[command_base + 0] = vertex_count;
        indirect_cmds_buf[command_base + 1] = 1;
        indirect_cmds_buf[command_base + 2] = first_vertex;
        indirect_cmds_buf[command_base + 3] = chunk_slot;
    } else {
        indirect_cmds_buf[command_base + 0] = 0;
        indirect_cmds_buf[command_base + 1] = 0;
        indirect_cmds_buf[command_base + 2] = first_vertex;
        indirect_cmds_buf[command_base + 3] = chunk_slot;
    }
}

comptime {
    k.installKernel(@This(), "buildChunkIndirectDraws");
}
