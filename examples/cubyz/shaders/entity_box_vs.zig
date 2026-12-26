//! examples/cubyz/shaders/entity_box_vs.zig - zero-VBO instanced 3D oriented box vertex shader.

const zm = @import("zm");
const Vec = zm.Vec;
const Vec3 = zm.Vec3;
const mulMatPoint = zm.mulMatPoint;
const vec3 = zm.vec3;
const vec4 = zm.vec4;
const shader_io = @import("entity_box_vs_io.zig");
const shader_externs = @import("entity_box_vs_externs");
const film_look = @import("film_look.zig");

pub const Io = shader_externs.IoT(shader_io.Ubo);
pub const Out = shader_externs.Out;

fn rotateByQuat(v: Vec3, q: Vec) Vec3 {
    const qx: f32 = q[0];
    const qy: f32 = q[1];
    const qz: f32 = q[2];
    const qw: f32 = q[3];
    // t = 2 * cross(q.xyz, v)
    const tx: f32 = 2.0 * (qy * v[2] - qz * v[1]);
    const ty: f32 = 2.0 * (qz * v[0] - qx * v[2]);
    const tz: f32 = 2.0 * (qx * v[1] - qy * v[0]);
    // v' = v + qw * t + cross(q.xyz, t)
    const cx: f32 = qy * tz - qz * ty;
    const cy: f32 = qz * tx - qx * tz;
    const cz: f32 = qx * ty - qy * tx;
    return vec3(
        v[0] + qw * tx + cx,
        v[1] + qw * ty + cy,
        v[2] + qw * tz + cz,
    );
}

pub fn shaderMain(io_in: Io) Out {
    var out: Out = undefined;

    const vi: u32 = io_in.vertex_index();
    const inst: u32 = io_in.instance_index();
    const base: u32 = inst * 4;

    const center_pad: Vec = io_in.boxes(base + 0);
    const half_pad: Vec = io_in.boxes(base + 1);
    const quat_xyzw: Vec = io_in.boxes(base + 2);
    const color_layer: Vec = io_in.boxes(base + 3);

    const dir: u32 = vi / 6;
    const tri_vert: u32 = vi - dir * 6;
    var corner_id: u32 = 0;
    if (tri_vert == 0 or tri_vert == 3) {
        corner_id = 0;
    } else if (tri_vert == 1) {
        corner_id = 1;
    } else if (tri_vert == 2 or tri_vert == 4) {
        corner_id = 2;
    } else {
        corner_id = 3;
    }

    const cu: f32 = if (corner_id == 1 or corner_id == 2) 1.0 else 0.0;
    const cv: f32 = if (corner_id == 2 or corner_id == 3) 1.0 else 0.0;

    // Unit cube centered at origin `[-1, +1]^3` with strictly CCW outward winding.
    var lx: f32 = 0.0;
    var ly: f32 = 0.0;
    var lz: f32 = 0.0;
    var nx: f32 = 0.0;
    var ny: f32 = 0.0;
    var nz: f32 = 0.0;
    if (dir == 0) {
        lx = cu * 2.0 - 1.0;
        ly = cv * 2.0 - 1.0;
        lz = 1.0;
        nz = 1.0;
    } else if (dir == 1) {
        lx = cu * 2.0 - 1.0;
        ly = 1.0 - cv * 2.0;
        lz = -1.0;
        nz = -1.0;
    } else if (dir == 2) {
        lx = 1.0;
        ly = cu * 2.0 - 1.0;
        lz = cv * 2.0 - 1.0;
        nx = 1.0;
    } else if (dir == 3) {
        lx = -1.0;
        ly = 1.0 - cu * 2.0;
        lz = cv * 2.0 - 1.0;
        nx = -1.0;
    } else if (dir == 4) {
        lx = 1.0 - cu * 2.0;
        ly = 1.0;
        lz = cv * 2.0 - 1.0;
        ny = 1.0;
    } else {
        lx = cu * 2.0 - 1.0;
        ly = -1.0;
        lz = cv * 2.0 - 1.0;
        ny = -1.0;
    }

    const scaled: Vec3 = vec3(lx * half_pad[0], ly * half_pad[1], lz * half_pad[2]);
    const rotated_pos: Vec3 = rotateByQuat(scaled, quat_xyzw);
    const rotated_n: Vec3 = rotateByQuat(vec3(nx, ny, nz), quat_xyzw);

    const world_pos: Vec3 = vec3(
        center_pad[0] + rotated_pos[0],
        center_pad[1] + rotated_pos[1],
        center_pad[2] + rotated_pos[2],
    );

    // Untextured boxes (`layer < 0`) carry sRGB base colors -> decode to linear Rec.709 here;
    // textured boxes (`layer >= 0`) sample hardware `.rgba8_unorm_srgb` and carry linear tints (e.g. `growth_tone`).
    const raw_rgb: Vec3 = vec3(color_layer[0], color_layer[1], color_layer[2]);
    const tint_lin: Vec3 = if (color_layer[3] < 0.0) film_look.srgbToLinear3(raw_rgb) else raw_rgb;

    out.position = mulMatPoint(io_in.u.view_proj, world_pos);
    out.uv_layer = vec4(cu, 1.0 - cv, color_layer[3], 0.0);
    out.world_pos = vec4(world_pos[0], world_pos[1], world_pos[2], center_pad[3]);
    out.normal = vec4(rotated_n[0], rotated_n[1], rotated_n[2], 0.0);
    out.tint_emissive = vec4(tint_lin[0], tint_lin[1], tint_lin[2], half_pad[3]);
    return out;
}

comptime {
    _ = shader_externs.installSpirvEntry(shaderMain);
}
