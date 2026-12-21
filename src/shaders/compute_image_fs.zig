//! src/shaders/compute_image_fs.zig - unpacks RGBA8 `u32` pixels directly from
//! a compute storage buffer onto the screen (zero CPU readback).

const zm = @import("zm");
const clamp = zm.clamp;
const _f32 = zm._f32;
const shader_io = @import("compute_image_fs_io.zig");
const shader_externs = @import("compute_image_fs_externs");

pub const Io = shader_externs.IoT(shader_io.Ubo);
pub const Out = shader_externs.Out;

pub fn shaderMain(io_in: Io) Out {
    var out: Out = undefined;

    const width: u32 = io_in.u.width;
    const height: u32 = io_in.u.height;
    const max_x: f32 = _f32(width - 1);
    const max_y: f32 = _f32(height - 1);
    const px: u32 = @trunc(clamp(@floor(io_in.uv[0] * _f32(width)), 0.0, max_x));
    const py: u32 = @trunc(clamp(@floor(io_in.uv[1] * _f32(height)), 0.0, max_y));
    const packed_rgba: u32 = io_in.pixels(py * width + px);

    const inv_255: f32 = 1.0 / 255.0;
    const r: f32 = _f32(packed_rgba & 0xFF) * inv_255;
    const g: f32 = _f32((packed_rgba >> 8) & 0xFF) * inv_255;
    const b: f32 = _f32((packed_rgba >> 16) & 0xFF) * inv_255;
    const a: f32 = _f32((packed_rgba >> 24) & 0xFF) * inv_255;
    out.final_color = .{ r, g, b, a };
    return out;
}

comptime {
    _ = shader_externs.installSpirvEntry(shaderMain);
}
