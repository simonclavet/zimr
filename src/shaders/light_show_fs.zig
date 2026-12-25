//! light_show_fs - any amount of light, brought down to what a screen can show (`light_canvas.zig`).
const zm = @import("zm");
const _f32 = zm._f32;
const Vec = zm.Vec;
const Vec2 = zm.Vec2;
const clamp = zm.clamp;
const exp = zm.exp;
const hash32 = zm.hash32;
const lerp = zm.lerp;
const rgbToSrgb = zm.rgbToSrgb;
const splat = zm.splat;
const shader_io = @import("light_show_fs_io.zig");
const shader_externs = @import("light_show_fs_externs");

pub const Io = shader_externs.IoT(shader_io.Ubo);
pub const Out = shader_externs.Out;

/// A number between -0.5 and 0.5, another one for every pixel.
fn grainAt(uv: Vec2, window: Vec2) f32 {
    const column: u32 = @trunc(uv[0] * window[0]);
    const row: u32 = @trunc(uv[1] * window[1]);
    return _f32(hash32((row << 16) + column) >> 8) / _f32(1 << 24) - 0.5;
}

pub fn shaderMain(io_in: Io) Out {
    const sharp: Vec = io_in.light(io_in.uv);
    const spread: Vec = io_in.spread(io_in.uv);
    const light: Vec = sharp * splat(io_in.u.light_share) + spread * splat(io_in.u.spread_share);

    // As on a film: twice the light is less than twice as bright, and nothing is brighter than 1. The three colours
    // come down together, by what the strongest needs, so a red light that grows stays red.
    const strongest: f32 = @max(@max(light[0], light[1]), @max(light[2], 1e-6));
    const brightness: f32 = 1 - exp(-strongest);
    const colored: Vec = light * splat(brightness / strongest);
    // Far too much light is white, whatever its colour: as an eye sees the sun.
    const whiteness: f32 = clamp((strongest - 3) / 12, 0, 0.6);
    const shown: Vec = rgbToSrgb(lerp(colored, splat(brightness), whiteness));

    // A screen has 256 steps between dark and bright, and a faint glow would show them as rings. A grain as high as one
    // step hides them.
    const grained: Vec = shown + splat(grainAt(io_in.uv, io_in.u.window) / 255.0);
    var out: Out = undefined;
    out.final_color = .{ grained[0], grained[1], grained[2], 1 };
    return out;
}

comptime {
    _ = shader_externs.installSpirvEntry(shaderMain);
}
