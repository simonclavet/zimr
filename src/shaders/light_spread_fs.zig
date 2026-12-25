//! light_spread_fs - a small picture of light brought back to twice its size, and its pixels made into round spots
//! (`light_canvas.zig`).
//!
//! Eight looks: one pixel away along each side, and half a pixel away toward each corner, which count twice. That is as
//! near to a disc as eight looks come: a halo is round to one part in a hundred, where a look at the four corners alone
//! makes squares.
const zm = @import("zm");
const Vec = zm.Vec;
const Vec2 = zm.Vec2;
const splat = zm.splat;
const splat2 = zm.splat2;
const shader_io = @import("light_spread_fs_io.zig");
const shader_externs = @import("light_spread_fs_externs");

pub const Io = shader_externs.IoT(shader_io.Ubo);
pub const Out = shader_externs.Out;

pub fn shaderMain(io_in: Io) Out {
    const uv: Vec2 = io_in.uv;
    const across: Vec2 = .{ io_in.u.pixel[0], 0 };
    const down: Vec2 = .{ 0, io_in.u.pixel[1] };
    const falling: Vec2 = (across + down) * splat2(0.5);
    const rising: Vec2 = (across - down) * splat2(0.5);
    const sides: Vec = io_in.smaller(uv - across) + io_in.smaller(uv + across) +
        io_in.smaller(uv - down) + io_in.smaller(uv + down);
    const corners: Vec = io_in.smaller(uv - falling) + io_in.smaller(uv + falling) +
        io_in.smaller(uv - rising) + io_in.smaller(uv + rising);
    const mean: Vec = (sides + corners * splat(2)) * splat(1.0 / 12.0);
    var out: Out = undefined;
    // It is added to the larger picture whole.
    out.final_color = .{ mean[0], mean[1], mean[2], 1 };
    return out;
}

comptime {
    _ = shader_externs.installSpirvEntry(shaderMain);
}
