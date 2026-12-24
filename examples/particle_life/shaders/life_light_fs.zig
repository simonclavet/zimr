//! life_light_fs - one particle's light: whole in the middle, and gone at the rim without a border.
const zm = @import("zm");
const Vec = zm.Vec;
const Vec2 = zm.Vec2;
const dot = zm.dot;
const splat = zm.splat;
const shader_externs = @import("life_light_fs_externs");

pub const Io = shader_externs.IoT(void);
pub const Out = shader_externs.Out;

pub fn shaderMain(io_in: Io) Out {
    const corner: Vec2 = io_in.corner;
    const left: f32 = @max(1 - dot(corner, corner), 0);
    // The colour already holds its share of the light, so the lights can be added up as well as laid over each other.
    const light: Vec = Vec{ io_in.color[0], io_in.color[1], io_in.color[2], 1 } * splat(left * left);
    var out: Out = undefined;
    out.final_color = light;
    return out;
}

comptime {
    _ = shader_externs.installSpirvEntry(shaderMain);
}
