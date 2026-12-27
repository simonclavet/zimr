//! examples/cubyz/shaders/stream_drop_vs_io.zig - vertex shader interface for OFT GPU fluid stream droplets.
//! Reads sorted particle state directly from `stream_fluid_kernels` storage buffers (zero CPU transfer).
const zm = @import("zm");
const Mat = zm.Mat;
const Vec = zm.Vec;
const shader = @import("shader_interface");
const common = @import("stream_drop_common_io.zig");

pub const Attributes = struct {};

pub const Ubo = struct {
    /// OFT floating-origin-local Z-up view-projection matrix.
    view_proj: Mat,
    /// Camera eye in floating-origin-local meters (`xyz`) and base visual droplet radius in meters (`w`).
    eye_radius: Vec,
    /// Camera right unit vector (`xyz`) and target bulk rest density (`w`).
    cam_right_rest: Vec,
    /// Camera up unit vector (`xyz`) and effective opacity * wake fade (`w`).
    cam_up_opacity: Vec,
    /// Camera forward unit vector (`xyz`) and world size of one pixel at 1 m distance (`w`).
    cam_fwd_pixel: Vec,
    /// Offset from `floating_origin` to `stream_fluid.anchor_m` in meters (`xyz`), `0` (`w`).
    anchor_offset: Vec,
    /// Active world light unit direction (sun or moon, `xyz`) and day brightness (`w`).
    sun_dir_day: Vec,
    /// Active light HDR color (`xyz`) and specular intensity multiplier (`w`).
    sun_color_spec: Vec,
    /// Sky reflection tint (`xyz`) and elapsed time in seconds (`w`).
    sky_color_time: Vec,
    /// Distance fog RGB (`xyz`) and sun Mie haze strength (`w`).
    fog_color_glow: Vec,
    /// `(fog_start_m, fog_end_m, mist_density, mist_falloff_inv_m)`.
    fog_params: Vec,
    /// `(eye_rel_z_m, mist_floor_local_z_m, floating_origin_x_m, floating_origin_y_m)`.
    mist_info: Vec,
    /// Nearest active campfire floating-origin-local position (`xyz`) and reach (`w`).
    fire_pos_rad: Vec,
    /// Nearest active campfire HDR color (`xyz`) and intensity (`w`).
    fire_col_int: Vec,
    /// Start index of depth-sorted particle slots in `places` (`k.slices.firstDrawn`).
    first_drawn: u32,
    pad0: u32 = 0,
    pad1: u32 = 0,
    pad2: u32 = 0,
};

pub const Storage = struct {
    /// Box-anchor-relative Z-up particle position (`xyz`) and whitewater foam (`w`).
    /// Named `bodies` (not `position`) to avoid SPIR-V `BuiltIn Position` collision.
    bodies: shader.StorageBuf(Vec, .read),
    /// Particle velocity in meters/substep (`xyz`) and smoothed speed (`w`).
    velocity: shader.StorageBuf(Vec, .read),
    /// Smoothed outward fluid surface normal (`xyz`) and surface skin weight (`w`).
    ahead: shader.StorageBuf(Vec, .read),
    /// `(rho, rho_near, neighbour_count, surface_exposure)`.
    density: shader.StorageBuf(Vec, .read),
    /// Back-to-front sorted particle slot indices at `[first_drawn..]`.
    places: shader.StorageBuf(u32, .read),
};

pub const Builtins = struct {
    vertex_index: shader.Builtin(.vertex_index),
    instance_index: shader.Builtin(.instance_index),
};

pub const Outputs = common.Interp;
