//! life_light_fs - one particle's light: whole in the middle, and gone at the rim without a border.
const zm = @import("zm");
const Vec = zm.Vec;
const Vec2 = zm.Vec2;
const dot = zm.dot;
const shader_externs = @import("life_light_fs_externs");

pub const Io = shader_externs.IoT(void);
pub const Out = shader_externs.Out;

pub fn shaderMain(io_in: Io) Out {
    const corner: Vec2 = io_in.corner;
    const left: f32 = @max(1 - dot(corner, corner), 0);
    const color: Vec = io_in.color;
    var out: Out = undefined;
    // Lights are added up, each in the measure of its fourth number.
    out.final_color = .{ color[0], color[1], color[2], left * left };
    return out;
}

comptime {
    _ = shader_externs.installSpirvEntry(shaderMain);
}
