//! examples/cubyz/shaders/block_selection_fs_io.zig - targeted block outline fragment schema.

const zm = @import("zm");
const Vec = zm.Vec;
const Vec2 = zm.Vec2;

pub const Inputs = struct {
    uv: Vec2,
};

pub const Outputs = struct {
    out_color: Vec,
};

pub const Ubo = struct {
    /// rgba = edge border color.
    border_color: Vec,
    /// x = border thickness in UV [0..0.5], y = subtle interior tint alpha, z = time_sec, w = unused.
    params: Vec,
};
