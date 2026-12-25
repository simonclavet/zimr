//! fluid_drop_vs_io - vertex shader interface for 3D depth-sorted fluid droplets read straight from GPU buffers.
const zm = @import("zm");
const Vec = zm.Vec;
const Vec2 = zm.Vec2;
const shader = @import("shader_interface");
const common = @import("fluid_drop_common_io.zig");

pub const Attributes = struct {};

pub const Ubo = struct {
    /// Camera target and eye positions in world space.
    target: Vec,
    eye: Vec,
    /// Orthonormal camera basis: right, up, and from target back toward eye.
    right: Vec,
    up: Vec,
    toward_eye: Vec,
    /// Sun direction in view space `(right, up, toward_eye)`.
    sun_view: Vec,
    /// Simulation box origin and dimensions in world space.
    origin: Vec,
    box: Vec,
    /// Linear fluid colors for deep bulk, shallow/surface crests, whitewater foam, and sky reflection.
    deep_color: Vec,
    shallow_color: Vec,
    foam_color: Vec,
    sky_color: Vec,
    /// Perspective projection scale `(aspect_inv / half_height, 1 / half_height)`.
    zoom: Vec2,
    /// Camera distance from target.
    distance: f32,
    /// World size of one pixel at distance 1.
    pixel: f32,
    /// Visual droplet radius in reaches.
    radius: f32,
    /// Target bulk rest density (normalizes Beer-Lambert optical thickness).
    rest_density: f32,
    /// Base droplet opacity in `[0, 1]`.
    opacity: f32,
    /// Specular highlight multiplier.
    specular: f32,
    /// Additive luminous energy multiplier (0 for normal water, >0 for glowing fluid).
    luminous: f32,
    /// Metallic Fresnel boost (0 for water/honey, 1 for liquid mercury).
    metallic: f32,
    /// World size of one SDF voxel.
    voxel_size: f32,
    /// Non-zero enables vertex-rate canyon occlusion against the 3D voxel SDF.
    has_voxels: u32,
    /// Non-zero enables vertex-rate occlusion behind the GPU wooden raft.
    has_raft: u32,
    /// Start index of depth-sorted particle slots in `places` (`k.slices.firstDrawn`).
    first_drawn: u32,
};

pub const Storage = struct {
    /// Particle world position `(xyz)` + whitewater foam `(w)`, plus GPU raft pose in tail slots `raft_slot..+4`.
    bodies: shader.StorageBuf(Vec, .read),
    /// Particle velocity `(xyz)` + smoothed speed `(w)`.
    velocity: shader.StorageBuf(Vec, .read),
    /// Smoothed outward fluid surface normal `(nx, ny, nz)` + skin factor `(w)`.
    ahead: shader.StorageBuf(Vec, .read),
    /// `(rho, rho_near, neighbour_count, surface_exposure)`.
    density: shader.StorageBuf(Vec, .read),
    /// Depth-sorted particle indices `[first_drawn..]` and packed 8-bit 3D voxel SDF `[voxel_base_word..]`.
    places: shader.StorageBuf(u32, .read),
};

pub const Builtins = struct {
    vertex_index: shader.Builtin(.vertex_index),
    instance_index: shader.Builtin(.instance_index),
};

pub const Outputs = common.Interp;
