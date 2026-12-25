//! light_shrink_fs - a picture of light at half its size, a little blurred (`light_canvas.zig`).
//!
//! A pixel of the small picture lies over four of the large one, and the sampler gives their mean in one look. Four
//! more looks, a pixel away at each corner, take in the ring around them, so that a light that moves on by one pixel
//! does not jump in the small picture. The middle counts for half of the sum, and the corners for the other half.
const zm = @import("zm");
const Vec = zm.Vec;
const Vec2 = zm.Vec2;
const splat = zm.splat;
const shader_io = @import("light_shrink_fs_io.zig");
const shader_externs = @import("light_shrink_fs_externs");

pub const Io = shader_externs.IoT(shader_io.Ubo);
pub const Out = shader_externs.Out;

pub fn shaderMain(io_in: Io) Out {
    const uv: Vec2 = io_in.uv;
    const across: Vec2 = .{ io_in.u.pixel[0], 0 };
    const down: Vec2 = .{ 0, io_in.u.pixel[1] };
    const middle: Vec = io_in.larger(uv);
    const above: Vec = io_in.larger(uv - down - across) + io_in.larger(uv - down + across);
    const below: Vec = io_in.larger(uv + down - across) + io_in.larger(uv + down + across);
    var out: Out = undefined;
    out.final_color = (middle * splat(4) + above + below) * splat(1.0 / 8.0);
    return out;
}

comptime {
    _ = shader_externs.installSpirvEntry(shaderMain);
}
