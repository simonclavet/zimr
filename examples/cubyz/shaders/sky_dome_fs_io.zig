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
    /// xyz = unit vector toward sun, w = unused.
    sun_dir: Vec,
    /// rgb = sky zenith color, w = unused.
    zenith_color: Vec,
    /// rgb = sky horizon color (matches terrain fog), w = unused.
    horizon_color: Vec,
    /// rgb = lower hemisphere haze color, w = unused.
    ground_color: Vec,
    /// x = time_sec, y = day_brightness (0..1), z = sunset_amount (0..1), w = unused.
    params: Vec,
};
