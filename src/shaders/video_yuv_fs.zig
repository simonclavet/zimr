//! src/shaders/video_yuv_fs.zig - converts planar 4:2:0 Y/U/V `.r8_unorm` video
//! frames to `.rgba8_unorm` (BT.601 / BT.709, studio or full range).

const zm = @import("zm");
const Vec2 = zm.Vec2;
const clamp = zm.clamp;
const shader_io = @import("video_yuv_fs_io.zig");
const shader_externs = @import("video_yuv_fs_externs");

pub const Io = shader_externs.IoT(shader_io.Ubo);
pub const Out = shader_externs.Out;

pub fn shaderMain(io_in: Io) Out {
    const uv_y: Vec2 = io_in.uv;
    const uv_c: Vec2 = .{ uv_y[0] * io_in.u.uv_scale[0], uv_y[1] * io_in.u.uv_scale[1] };

    const y_raw: f32 = io_in.plane_y(uv_y)[0];
    const u_raw: f32 = io_in.plane_u(uv_c)[0];
    const v_raw: f32 = io_in.plane_v(uv_c)[0];

    const is_full: bool = io_in.u.full_range != 0;
    const y: f32 = if (is_full) y_raw else (y_raw - 16.0 / 255.0) * (255.0 / 219.0);
    const cb: f32 = if (is_full) u_raw - 128.0 / 255.0 else (u_raw - 128.0 / 255.0) * (255.0 / 224.0);
    const cr: f32 = if (is_full) v_raw - 128.0 / 255.0 else (v_raw - 128.0 / 255.0) * (255.0 / 224.0);

    const is_709: bool = io_in.u.is_bt709 != 0;
    const r_cr: f32 = if (is_709) 1.5748 else 1.402;
    const g_cb: f32 = if (is_709) 0.18732427 else 0.34413629;
    const g_cr: f32 = if (is_709) 0.46812427 else 0.71413629;
    const b_cb: f32 = if (is_709) 1.8556 else 1.772;

    const r: f32 = clamp(y + r_cr * cr, 0.0, 1.0);
    const g: f32 = clamp(y - g_cb * cb - g_cr * cr, 0.0, 1.0);
    const b: f32 = clamp(y + b_cb * cb, 0.0, 1.0);

    var out: Out = undefined;
    out.final_color = .{ r, g, b, 1.0 };
    return out;
}

comptime {
    _ = shader_externs.installSpirvEntry(shaderMain);
}
