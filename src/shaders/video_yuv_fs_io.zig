//! src/shaders/video_yuv_fs_io.zig - typed interface for planar YUV420p -> RGBA8
//! video conversion (`video_yuv_fs.zig`). Samples three `.r8_unorm` planes
//! (`plane_y`, `plane_u`, `plane_v`) in bind group 0.

const zm = @import("zm");
const Vec = zm.Vec;
const Vec2 = zm.Vec2;
const shader = @import("shader_interface");
const common = @import("compute_image_common_io.zig");

pub const ubo_group: u32 = 0;

pub const Inputs = common.Interp;

pub const Ubo = struct {
    /// Chroma UV scale `(w / (2 * cw), h / (2 * ch))` for exact alignment on odd video dimensions.
    uv_scale: Vec2,
    /// 0 = studio-range (Y 16..235, UV 16..240), 1 = full-range (0..255).
    full_range: u32,
    /// 0 = BT.601 (VP8 default), 1 = BT.709.
    is_bt709: u32,
};

pub const Samplers = struct {
    plane_y: shader.Sampler2D(.albedo, .{ .pinned = .{ .group = 0, .binding = 1 } }),
    plane_u: shader.Sampler2D(.normal, .{ .pinned = .{ .group = 0, .binding = 3 } }),
    plane_v: shader.Sampler2D(.emission, .{ .pinned = .{ .group = 0, .binding = 5 } }),
};

pub const Outputs = struct {
    final_color: Vec,
};
