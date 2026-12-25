//! light_fade_fs - a dark sheet over a canvas of light (`light_canvas.zig`): what was there shines through it, weaker.
const shader_io = @import("light_fade_fs_io.zig");
const shader_externs = @import("light_fade_fs_externs");

pub const Io = shader_externs.IoT(shader_io.Ubo);
pub const Out = shader_externs.Out;

pub fn shaderMain(io_in: Io) Out {
    var out: Out = undefined;
    out.final_color = io_in.u.sheet;
    return out;
}

comptime {
    _ = shader_externs.installSpirvEntry(shaderMain);
}
