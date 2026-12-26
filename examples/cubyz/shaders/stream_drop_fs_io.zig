//! examples/cubyz/shaders/stream_drop_fs_io.zig - fragment shader interface for OFT GPU fluid stream droplets.
const zm = @import("zm");
const Vec = zm.Vec;
const common = @import("stream_drop_common_io.zig");

pub const Inputs = common.Interp;

pub const Outputs = struct {
    out_color: Vec,
};
