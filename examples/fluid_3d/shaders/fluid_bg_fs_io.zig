//! fluid_bg_fs_io - fragment shader interface for the 3D glass tank, voxel SDF canyon, and GPU wooden raft.
//! Binds the compute pipeline's `position` (tail raft pose) and `places` (packed 8-bit 3D voxel SDF) directly in
//! group 0 so `z.DrawStorage` renders physics-identical terrain and boat geometry with zero extra buffers.
const zm = @import("zm");
const Vec = zm.Vec;
const Vec2 = zm.Vec2;
const shader = @import("shader_interface");
const common = @import("fluid_bg_common_io.zig");

pub const ubo_group: u32 = 0;

pub const Ubo = struct {
    /// World camera eye position.
    eye: Vec,
    /// Orthonormal camera basis: right, up, and from target back toward eye.
    right: Vec,
    up: Vec,
    toward_eye: Vec,
    /// World unit vector pointing toward the sun.
    sun: Vec,
    /// World minimum corner of the active simulation box.
    origin: Vec,
    /// Dimensions of the simulation box in reaches.
    box: Vec,
    /// 3D interactive pointer `(x, y, z)` and signed force `(w)`: shows a subtle glass orb when pushing/pulling.
    pointer: Vec,
    /// Perspective projection scale `(aspect_inv / half_height, 1 / half_height)`.
    zoom: Vec2,
    /// World size of one SDF voxel.
    voxel_size: f32,
    /// Current paddle turn input `[-1, 1]` for animating the rowing paddle.
    paddle_turn: f32,
    /// Animated time phase in radians for flag flutter.
    time_phase: f32,
    /// Non-zero enables 3D voxel canyon SDF ray-marching (`river_rapids` mode).
    has_voxels: u32,
    /// Non-zero renders the GPU-resident 3D wooden log raft from `position[raft_slot..+4]`.
    has_raft: u32,
    /// Non-zero switches the backdrop to deep space twilight (`zero_g_orb` mode).
    is_zero_g: u32,
};

pub const Storage = struct {
    /// Particle positions buffer whose tail slots `raft_slot..+4` hold the live GPU raft pose.
    bodies: shader.StorageBuf(Vec, .read),
    /// Spatial sort buffer whose tail `[voxel_base_word..]` holds the packed 8-bit 3D voxel SDF.
    places: shader.StorageBuf(u32, .read),
};

pub const Inputs = common.Interp;

pub const Outputs = struct {
    final_color: Vec,
};
