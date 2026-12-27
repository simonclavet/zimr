//! examples/cubyz/shaders/stream_smooth_thick_fs_io.zig - FS interface for SSFR additive thickness splat.
const zm = @import("zm");
const Vec = zm.Vec;
const common = @import("stream_smooth_splat_common_io.zig");

pub const Inputs = common.Interp;

pub const Outputs = struct {
    out_color: Vec,
};
