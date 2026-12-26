//! examples/cubyz/shaders/stream_ribbon_fs_io.zig - fragment shader interface for the distant waterfall ribbon.
const zm = @import("zm");
const Vec = zm.Vec;
const common = @import("stream_ribbon_common_io.zig");

pub const Inputs = common.Interp;

pub const Outputs = struct {
    out_color: Vec,
};
