//! examples/cubyz/shaders/sky_dome_fs_io.zig - atmospheric 3D sky dome fragment schema.

const zm = @import("zm");
const Vec = zm.Vec;
const Vec2 = zm.Vec2;

pub const Inputs = struct {
    ray_dir: Vec,
    v_uv: Vec2,
};

pub const Outputs = struct {
    out_color: Vec,
};

pub const Ubo = struct {
    /// xyz = unit vector toward sun, w = strength of the moon's glow.
    sun_dir: Vec,
    /// rgb = sky zenith color, w = valley mist base density (`1 / m`).
    zenith_color: Vec,
    /// rgb = sky horizon color (matches terrain fog), w = sun haze glow strength.
    horizon_color: Vec,
    /// rgb = color below the horizon where no ground is loaded, w = valley mist falloff (`1 / m`).
    ground_color: Vec,
    /// x = time_sec, y = day_brightness (0..1), z = sunset_amount (0..1), w = strength of the sun's glow.
    params: Vec,
    /// x = fog_start, y = fog_end, z = eye height above mist floor (m), w = camera_underwater (0 or 1).
    fog_range: Vec,
    /// x = hdr_width, y = hdr_height, z = 3D cloud march steps (4..8 adaptive quality dial), w = cloud coverage (0..1).
    cloud_params: Vec,
    /// xy = unit horizontal direction toward storm cell, z = lightning flash intensity [0, 1], w = unused.
    storm_flash: Vec,
};
