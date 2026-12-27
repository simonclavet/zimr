//! What `lit_fs.zig` is given and gives.

const zm = @import("zm");
const Vec = zm.Vec;
const Vec2 = zm.Vec2;

/// From the vertex shader: `trivial_vs_io.Outputs`.
pub const Inputs = struct {
    frag_tex_coord: Vec2,
};

pub const Outputs = struct {
    out_color: Vec,
};
