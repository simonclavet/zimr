//! examples/cubyz/shaders/entity_box_vs.zig - zero-VBO instanced 3D oriented box vertex shader.

const zm = @import("zm");
const Vec = zm.Vec;
const Vec3 = zm.Vec3;
const cosRad = zm.cosRad;
const mulMatPoint = zm.mulMatPoint;
const sinRad = zm.sinRad;
const vec3 = zm.vec3;
const vec4 = zm.vec4;
const shader_io = @import("entity_box_vs_io.zig");
const shader_externs = @import("entity_box_vs_externs");

pub const Io = shader_externs.IoT(shader_io.Ubo);
pub const Out = shader_externs.Out;

fn rotateYawPitch(v: Vec3, yaw: f32, pitch: f32) Vec3 {
    // Pitch around local X axis first, then yaw around Z-up axis.
    const cp: f32 = cosRad(pitch);
    const sp: f32 = sinRad(pitch);
    const py: f32 = v[1] * cp - v[2] * sp;
    const pz: f32 = v[1] * sp + v[2] * cp;

    const cy: f32 = cosRad(yaw);
    const sy: f32 = sinRad(yaw);
    const rx: f32 = v[0] * cy - py * sy;
    const ry: f32 = v[0] * sy + py * cy;
    return vec3(rx, ry, pz);
}

pub fn shaderMain(io_in: Io) Out {
    var out: Out = undefined;

    const vi: u32 = io_in.vertex_index();
    const inst: u32 = io_in.instance_index();
    const base: u32 = inst * 3;

    const center_yaw: Vec = io_in.boxes(base + 0);
    const half_pitch: Vec = io_in.boxes(base + 1);
    const color_layer: Vec = io_in.boxes(base + 2);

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

    const scaled: Vec3 = vec3(lx * half_pitch[0], ly * half_pitch[1], lz * half_pitch[2]);
    const yaw: f32 = center_yaw[3];
    const pitch: f32 = half_pitch[3];
    const rotated_pos: Vec3 = rotateYawPitch(scaled, yaw, pitch);
    const rotated_n: Vec3 = rotateYawPitch(vec3(nx, ny, nz), yaw, pitch);

    const world_pos: Vec3 = vec3(
        center_yaw[0] + rotated_pos[0],
        center_yaw[1] + rotated_pos[1],
        center_yaw[2] + rotated_pos[2],
    );

    out.position = mulMatPoint(io_in.u.view_proj, world_pos);
    out.uv_layer = vec4(cu, 1.0 - cv, color_layer[3], 0.0);
    out.world_pos = vec4(world_pos[0], world_pos[1], world_pos[2], 0.0);
    out.normal = vec4(rotated_n[0], rotated_n[1], rotated_n[2], 0.0);
    out.tint_emissive = vec4(color_layer[0], color_layer[1], color_layer[2], 0.0);
    return out;
}

comptime {
    _ = shader_externs.installSpirvEntry(shaderMain);
}
