//! examples/cubyz/shaders/stream_ribbon_vs.zig - zero-VBO vertex shader for the 16-quad distant waterfall &
//! rapids ribbon visible across the lake before the local GPU particle fluid bubble wakes up.

const zm = @import("zm");
const Vec = zm.Vec;
const Vec3 = zm.Vec3;
const clamp01 = zm.clamp01;
const mulMatPoint = zm.mulMatPoint;
const sqrt = zm.sqrt;
const vec3 = zm.vec3;
const vec4 = zm.vec4;
const distance_fog = @import("distance_fog.zig");
const shader_io = @import("stream_ribbon_vs_io.zig");
const shader_externs = @import("stream_ribbon_vs_externs");

pub const Io = shader_externs.IoT(shader_io.Ubo);
pub const Out = shader_externs.Out;

pub fn shaderMain(io_in: Io) Out {
    var out: Out = undefined;

    const vi: u32 = io_in.vertex_index();
    const quad_idx: u32 = vi / 6;
    const corner_idx: u32 = vi - quad_idx * 6;

    const is_end: u32 = if (corner_idx == 2 or corner_idx == 3 or corner_idx == 5) 1 else 0;
    const side: f32 = if (corner_idx == 1 or corner_idx == 4 or corner_idx == 5) 1.0 else -1.0;

    const max_idx: u32 = shader_io.max_nodes - 1;
    const node_idx: u32 = @min(quad_idx + is_end, max_idx);
    const pos_arc: Vec = io_in.u.node_pos_arc[node_idx];
    const r_hw_f: Vec = io_in.u.node_right_hw_foam[node_idx];

    const half_w: f32 = r_hw_f[2];
    const local_pos: Vec3 = vec3(
        pos_arc[0] + r_hw_f[0] * side * half_w,
        pos_arc[1] + r_hw_f[1] * side * half_w,
        pos_arc[2] + 0.14,
    );

    const eye: Vec3 = vec3(io_in.u.eye_fade[0], io_in.u.eye_fade[1], io_in.u.eye_fade[2]);
    const eye_ray: Vec3 = vec3(local_pos[0] - eye[0], local_pos[1] - eye[1], local_pos[2] - eye[2]);
    const dist: f32 = sqrt(eye_ray[0] * eye_ray[0] + eye_ray[1] * eye_ray[1] + eye_ray[2] * eye_ray[2]);
    const inv_dist: f32 = 1.0 / @max(dist, 1.0e-4);
    const from_eye: Vec3 = vec3(eye_ray[0] * inv_dist, eye_ray[1] * inv_dist, eye_ray[2] * inv_dist);

    const hit_rel_z: f32 = local_pos[2] - io_in.u.mist_info[1];
    const fog_amt: f32 = distance_fog.combinedFog(
        dist,
        io_in.u.fog_params[0],
        io_in.u.fog_params[1],
        io_in.u.mist_info[0],
        hit_rel_z,
        io_in.u.fog_params[2],
        io_in.u.fog_params[3],
        local_pos[0] + io_in.u.mist_info[2],
        local_pos[1] + io_in.u.mist_info[3],
        io_in.u.sun_rgb_time[3],
    );
    const glow: Vec3 = distance_fog.hazeGlow(from_eye, io_in.u.sun_dir_day, io_in.u.fog_color_glow[3]);
    const fog_rgb: Vec3 = vec3(
        io_in.u.fog_color_glow[0] + glow[0],
        io_in.u.fog_color_glow[1] + glow[1],
        io_in.u.fog_color_glow[2] + glow[2],
    );

    const day: f32 = io_in.u.sun_dir_day[3];
    const water_r: f32 = (0.14 + 0.30 * io_in.u.sky_segs[0]) * (0.28 + 0.72 * day);
    const water_g: f32 = (0.44 + 0.30 * io_in.u.sky_segs[1]) * (0.28 + 0.72 * day);
    const water_b: f32 = (0.58 + 0.30 * io_in.u.sky_segs[2]) * (0.28 + 0.72 * day);
    const spec_glint: f32 = clamp01(0.35 + 0.65 * day);

    out.position = mulMatPoint(io_in.u.view_proj, local_pos);
    out.uv_arc = .{ side, pos_arc[3] };
    out.fx_fog = vec4(r_hw_f[3], io_in.u.sun_rgb_time[3], io_in.u.eye_fade[3], fog_amt);
    out.water_day = vec4(water_r, water_g, water_b, day);
    out.fog_spec = vec4(fog_rgb[0], fog_rgb[1], fog_rgb[2], spec_glint);
    return out;
}

comptime {
    _ = shader_externs.installSpirvEntry(shaderMain);
}
