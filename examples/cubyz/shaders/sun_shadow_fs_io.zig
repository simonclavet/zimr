//! examples/cubyz/shaders/sun_shadow_fs_io.zig - directional sun/moon shadow-map fragment schema.

const zm = @import("zm");
const Vec = zm.Vec;

pub const Inputs = struct {
    light_depth: Vec,
};

pub const Outputs = struct {
    out_color: Vec,
};
