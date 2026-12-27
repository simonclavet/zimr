//! examples/cubyz/shaders/video_yuv_fs.zig - BT.601 planar YUV 4:2:0 (`r8_unorm`) to RGB fullscreen cutscene pass.
//!
//! Samples `y_plane`, `u_plane`, and `v_plane` in uniform control flow (WebGPU-strict `textureSample`), maps
//! limited-range BT.601 YCbCr to sRGB, applies clean aspect-preserving black letterbox bars outside `u.bounds`,
//! and outputs premultiplied-ready alpha `u.params[2]` for smooth fade-in and fade-out over the live 3D world.

const zm = @import("zm");
const Vec2 = zm.Vec2;
const clamp01 = zm.clamp01;
const vec2 = zm.vec2;
const vec4 = zm.vec4;
const shader_io = @import("video_yuv_fs_io.zig");
const shader_externs = @import("video_yuv_fs_externs");

pub const Io = shader_externs.IoT(shader_io.Ubo);
pub const Out = shader_externs.Out;

pub fn shaderMain(io_in: Io) Out {
    var out: Out = undefined;

    const uv: Vec2 = io_in.v_uv;
    const min_u: f32 = io_in.u.bounds[0];
    const max_u: f32 = io_in.u.bounds[1];
    const min_v: f32 = io_in.u.bounds[2];
    const max_v: f32 = io_in.u.bounds[3];
    const span_u: f32 = @max(max_u - min_u, 1e-4);
    const span_v: f32 = @max(max_v - min_v, 1e-4);

    // Map viewport UV into active video frame UV, scaled by valid crop ratio (width / mb_padded_width).
    const local_u: f32 = clamp01((uv[0] - min_u) / span_u) * io_in.u.params[0];
    const local_v: f32 = clamp01((uv[1] - min_v) / span_v) * io_in.u.params[1];
    const sample_uv: Vec2 = vec2(local_u, local_v);

    // Sample all three planar `r8_unorm` textures in uniform control flow for strict WGSL validity.
    const y_raw: f32 = io_in.y_plane(sample_uv)[0];
    const u_raw: f32 = io_in.u_plane(sample_uv)[0];
    const v_raw: f32 = io_in.v_plane(sample_uv)[0];

    const y_luma: f32 = (y_raw - (16.0 / 255.0)) * (255.0 / 219.0);
    const cb: f32 = u_raw - 0.5;
    const cr: f32 = v_raw - 0.5;

    const r_val: f32 = clamp01(y_luma + 1.402 * cr);
    const g_val: f32 = clamp01(y_luma - 0.344136 * cb - 0.714136 * cr);
    const b_val: f32 = clamp01(y_luma + 1.772 * cb);

    const inside_u: bool = uv[0] >= min_u and uv[0] <= max_u;
    const inside_v: bool = uv[1] >= min_v and uv[1] <= max_v;
    const inside_frame: bool = inside_u and inside_v;
    const mask: f32 = if (inside_frame) 1.0 else 0.0;
    const opacity: f32 = clamp01(io_in.u.params[2]);

    out.out_color = vec4(r_val * mask, g_val * mask, b_val * mask, opacity);
    return out;
}

comptime {
    _ = shader_externs.installSpirvEntry(shaderMain);
}
