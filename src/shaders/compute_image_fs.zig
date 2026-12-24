//! src/shaders/compute_image_fs.zig - unpacks RGBA8 `u32` pixels directly from
//! a compute storage buffer onto the screen (zero CPU readback). The picture may
//! cover a part of the window only: around it, its outermost pixels are repeated.

const zm = @import("zm");
const Vec = zm.Vec;
const clamp = zm.clamp;
const lerp = zm.lerp;
const vec4 = zm.vec4;
const _f32 = zm._f32;
const shader_io = @import("compute_image_fs_io.zig");
const shader_externs = @import("compute_image_fs_externs");

pub const Io = shader_externs.IoT(shader_io.Ubo);
pub const Out = shader_externs.Out;

/// Where in the buffer the pixel at a whole column and row is, or the nearest there is.
fn pixelIndex(column: f32, row: f32, width: u32, height: u32) u32 {
    const px: u32 = @trunc(clamp(column, 0.0, _f32(width - 1)));
    const py: u32 = @trunc(clamp(row, 0.0, _f32(height - 1)));
    return py * width + px;
}

fn unpackColor(packed_rgba: u32) Vec {
    const inv_255: f32 = 1.0 / 255.0;
    const r: f32 = _f32(packed_rgba & 0xFF) * inv_255;
    const g: f32 = _f32((packed_rgba >> 8) & 0xFF) * inv_255;
    const b: f32 = _f32((packed_rgba >> 16) & 0xFF) * inv_255;
    const a: f32 = _f32((packed_rgba >> 24) & 0xFF) * inv_255;
    return vec4(r, g, b, a);
}

pub fn shaderMain(io_in: Io) Out {
    const width: u32 = io_in.u.width;
    const height: u32 = io_in.u.height;
    // The place on the picture, in pixels from its top left corner.
    const area: Vec = io_in.u.area;
    const x: f32 = (io_in.uv[0] - area[0]) / area[2] * _f32(width);
    const y: f32 = (io_in.uv[1] - area[1]) / area[3] * _f32(height);

    // The four pixels whose middles are around it, and its way from the first one's middle to the last one's. Where a
    // pixel is a plain rectangle, the first is the one it lies in, and it stays there.
    const is_smooth: bool = io_in.u.is_smooth != 0;
    const left: f32 = if (is_smooth) @floor(x - 0.5) else @floor(x);
    const top: f32 = if (is_smooth) @floor(y - 0.5) else @floor(y);
    const to_right: f32 = if (is_smooth) x - 0.5 - left else 0.0;
    const to_bottom: f32 = if (is_smooth) y - 0.5 - top else 0.0;

    const upper_left: Vec = unpackColor(io_in.pixels(pixelIndex(left, top, width, height)));
    const upper_right: Vec = unpackColor(io_in.pixels(pixelIndex(left + 1.0, top, width, height)));
    const lower_left: Vec = unpackColor(io_in.pixels(pixelIndex(left, top + 1.0, width, height)));
    const lower_right: Vec = unpackColor(io_in.pixels(pixelIndex(left + 1.0, top + 1.0, width, height)));
    const upper: Vec = lerp(upper_left, upper_right, to_right);
    const lower: Vec = lerp(lower_left, lower_right, to_right);

    var out: Out = undefined;
    out.final_color = lerp(upper, lower, to_bottom);
    return out;
}

comptime {
    _ = shader_externs.installSpirvEntry(shaderMain);
}
