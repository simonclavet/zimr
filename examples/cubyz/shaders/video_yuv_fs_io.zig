//! examples/cubyz/shaders/video_yuv_fs_io.zig - planar YUV 4:2:0 (`r8_unorm`) cutscene video overlay FS schema.

const zm = @import("zm");
const Vec = zm.Vec;
const Vec2 = zm.Vec2;
const shader = @import("shader_interface");

pub const Inputs = struct {
    v_uv: Vec2,
};

pub const Outputs = struct {
    out_color: Vec,
};

pub const Samplers = struct {
    y_plane: shader.Sampler2D(.albedo, .{}),
    u_plane: shader.Sampler2D(.albedo, .{}),
    v_plane: shader.Sampler2D(.albedo, .{}),
};

pub const Ubo = struct {
    /// `x = video_uv_scale_x`, `y = video_uv_scale_y`, `z = opacity (0..1)`, `w = aspect_ratio_fit (screen/video)`.
    params: Vec,
    /// `x = letterbox_min_u`, `y = letterbox_max_u`, `z = letterbox_min_v`, `w = letterbox_max_v`.
    bounds: Vec,
};
