//! examples/cubyz/shaders/stream_mist_fs_io.zig - fragment shader interface for rising waterfall plunge mist.
const zm = @import("zm");
const Vec = zm.Vec;
const common = @import("stream_mist_common_io.zig");

pub const Inputs = common.Interp;

pub const Outputs = struct {
    out_color: Vec,
};
