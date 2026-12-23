//! examples/cubyz/shaders/sky_dome_fs_io.zig - atmospheric 3D sky dome fragment schema.

const zm = @import("zm");
const Vec = zm.Vec;

pub const Inputs = struct {
    ray_dir: Vec,
};

pub const Outputs = struct {
    out_color: Vec,
};

pub const Ubo = struct {
    /// xyz = unit vector toward sun, w = strength of the moon's glow.
    sun_dir: Vec,
    /// rgb = sky zenith color, w = unused.
    zenith_color: Vec,
    /// rgb = sky horizon color (matches terrain fog), w = unused.
    horizon_color: Vec,
    /// rgb = color below the horizon, where no ground is loaded, w = unused.
    ground_color: Vec,
    /// x = time_sec, y = day_brightness (0..1), z = sunset_amount (0..1), w = strength of the sun's glow.
    params: Vec,
    /// x = fog_start, y = fog_end, z = the eye's height above the sea, all in meters, w = camera_underwater (0 or 1).
    fog_range: Vec,
};
