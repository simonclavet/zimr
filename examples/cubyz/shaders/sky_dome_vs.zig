//! examples/cubyz/shaders/sky_dome_vs.zig - zero-VBO fullscreen triangle generating 3D sky rays.

const zm = @import("zm");
const Vec = zm.Vec;
const vec2 = zm.vec2;
const vec4 = zm.vec4;
const shader_io = @import("sky_dome_vs_io.zig");
const shader_externs = @import("sky_dome_vs_externs");

pub const Io = shader_externs.IoT(shader_io.Ubo);
pub const Out = shader_externs.Out;

pub fn shaderMain(io_in: Io) Out {
    var out: Out = undefined;

    const vi: u32 = io_in.vertex_index();
    var ndc_x: f32 = -1.0;
    var ndc_y: f32 = -1.0;
    if (vi == 1) {
        ndc_x = 3.0;
        ndc_y = -1.0;
    } else if (vi == 2) {
        ndc_x = -1.0;
        ndc_y = 3.0;
    }

    const fwd: Vec = io_in.u.cam_forward_tan;
    const right: Vec = io_in.u.cam_right_aspect;
    const up: Vec = io_in.u.cam_up;
    const tan_half: f32 = fwd[3];
    const aspect: f32 = right[3];

    const sx: f32 = ndc_x * aspect * tan_half;
    const sy: f32 = ndc_y * tan_half;
    const rx: f32 = fwd[0] + right[0] * sx + up[0] * sy;
    const ry: f32 = fwd[1] + right[1] * sx + up[1] * sy;
    const rz: f32 = fwd[2] + right[2] * sx + up[2] * sy;

    // Drawn after opaque terrain and entities with `.less_equal_no_write`: cleared depth is 1.0 while every
    // opaque pixel that passed `.less` has depth < 1.0, so hardware Early-Z skips occluded sky pixels.
    out.position = vec4(ndc_x, ndc_y, 1.0, 1.0);
    out.ray_dir = vec4(rx, ry, rz, 0.0);
    out.v_uv = vec2((ndc_x + 1.0) * 0.5, 1.0 - (ndc_y + 1.0) * 0.5);
    return out;
}

comptime {
    _ = shader_externs.installSpirvEntry(shaderMain);
}
