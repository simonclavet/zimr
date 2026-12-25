//! examples/cubyz/shaders/thing_shadow_fs_io.zig - the schema of `thing_shadow_fs.zig`.

const zm = @import("zm");
const Mat = zm.Mat;
const Vec = zm.Vec;

/// The first two of what `entity_box_vs.zig` hands over.
pub const Inputs = struct {
    uv_layer: Vec,
    /// xyz = in meters from the floating origin.
    world_pos: Vec,
};

pub const Outputs = struct {
    out_color: Vec,
};

pub const Ubo = struct {
    /// The light's camera: what it makes of a place's depth is what the shaders compare that read the map.
    light_vp: Mat,
};
