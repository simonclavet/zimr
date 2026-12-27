//! examples/cubyz/shaders/stream_smooth_splat_vs.zig - zero-VBO Desktop Rich SSFR particle splat VS.
//!
//! Reads simulated particle buffers directly from `stream_fluid_kernels` (zero CPU transfer), expands
//! stretched camera-facing droplet spheres slightly larger (`1.24x`) so overlapping Rich-tier particles
//! coalesce into a continuous depth sheet for Truong & Yuksel narrow-range bilateral smoothing.

const zm = @import("zm");
const Vec = zm.Vec;
const Vec2 = zm.Vec2;
const Vec3 = zm.Vec3;
const clamp01 = zm.clamp01;
const mulMatPoint = zm.mulMatPoint;
const smoothStep = zm.smoothStep;
const sqrt = zm.sqrt;
const vec3 = zm.vec3;
const vec4 = zm.vec4;
const shader_io = @import("stream_smooth_splat_vs_io.zig");
const shader_externs = @import("stream_smooth_splat_vs_externs");

pub const Io = shader_externs.IoT(shader_io.Ubo);
pub const Out = shader_externs.Out;

pub fn shaderMain(io_in: Io) Out {
    var out: Out = undefined;

    const vi: u32 = io_in.vertex_index();
    const corner: Vec2 = .{
        if (vi == 1 or vi == 4 or vi == 5) 1.0 else -1.0,
        if (vi == 2 or vi == 3 or vi == 5) 1.0 else -1.0,
    };

    const slot: u32 = io_in.places(io_in.u.first_drawn + io_in.instance_index());
    const pos_foam: Vec = io_in.bodies(slot);
    const vel_spd: Vec = io_in.velocity(slot);
    const dens: Vec = io_in.density(slot);

    const local_pos: Vec3 = vec3(
        pos_foam[0] + io_in.u.anchor_offset[0],
        pos_foam[1] + io_in.u.anchor_offset[1],
        pos_foam[2] + io_in.u.anchor_offset[2],
    );
    const eye: Vec3 = vec3(io_in.u.eye_radius[0], io_in.u.eye_radius[1], io_in.u.eye_radius[2]);
    const eye_ray: Vec3 = vec3(local_pos[0] - eye[0], local_pos[1] - eye[1], local_pos[2] - eye[2]);

    const cam_right: Vec = io_in.u.cam_right_rest;
    const cam_up: Vec = io_in.u.cam_up_opacity;
    const cam_fwd: Vec = io_in.u.cam_fwd_pixel;
    const ahead: f32 = eye_ray[0] * cam_fwd[0] + eye_ray[1] * cam_fwd[1] + eye_ray[2] * cam_fwd[2];
    const presence: f32 = smoothStep(0.75, 1.85, ahead);

    const bulk: f32 = clamp01(dens[0] / @max(cam_right[3], 0.5));
    const exposure: f32 = clamp01(dens[3]);
    const speed: f32 = vel_spd[3];
    const spray_foam: f32 = smoothStep(0.09, 0.22, speed) * (0.40 + 0.60 * exposure) * 0.56;
    const foam: f32 = clamp01(pos_foam[3] * 0.68 + spray_foam);

    const cohesion_w: f32 = smoothStep(0.5, 4.0, dens[2]);
    const base_r: f32 = io_in.u.eye_radius[3] * 1.24;
    const radius_m: f32 = base_r * (0.44 + (0.42 + 0.26 * bulk + 0.12 * foam) * cohesion_w);
    const min_px_r: f32 = @max(ahead, 0.1) * cam_fwd[3] * 1.05;
    const drawn_r: f32 = if (presence > 0.0) @max(radius_m, min_px_r) else 0.0;

    // Velocity-aligned stretch keeps plunging waterfall curtains continuous between particles.
    const vel_r: f32 = vel_spd[0] * cam_right[0] + vel_spd[1] * cam_right[1] + vel_spd[2] * cam_right[2];
    const vel_u: f32 = vel_spd[0] * cam_up[0] + vel_spd[1] * cam_up[1] + vel_spd[2] * cam_up[2];
    const seen_spd: f32 = sqrt(vel_r * vel_r + vel_u * vel_u);
    const heading: Vec2 = if (seen_spd > 1.0e-4) .{ vel_r / seen_spd, vel_u / seen_spd } else .{ 0.0, -1.0 };
    const stretch_t: f32 = clamp01(smoothStep(0.025, 0.14, seen_spd));
    const stretch: f32 = stretch_t * (0.42 + (0.65 + 0.72 * (0.45 + 0.55 * exposure)) * cohesion_w);
    const perp_w: f32 = 1.0 - 0.10 * stretch_t;

    const along: f32 = if (corner[0] < 0.0) -1.0 - stretch else 1.0 + stretch * 0.30;
    const across: f32 = corner[1] * perp_w;
    const off_r: f32 = (along * heading[0] - across * heading[1]) * drawn_r;
    const off_u: f32 = (along * heading[1] + across * heading[0]) * drawn_r;

    const quad_world: Vec3 = vec3(
        local_pos[0] + cam_right[0] * off_r + cam_up[0] * off_u,
        local_pos[1] + cam_right[1] * off_r + cam_up[1] * off_u,
        local_pos[2] + cam_right[2] * off_r + cam_up[2] * off_u,
    );

    var fire_r: f32 = 0.0;
    var fire_g: f32 = 0.0;
    var fire_b: f32 = 0.0;
    const fire_reach: f32 = io_in.u.fire_pos_rad[3];
    if (fire_reach > 0.1 and io_in.u.fire_col_int[3] > 0.01) {
        const fx: f32 = io_in.u.fire_pos_rad[0] - local_pos[0];
        const fy: f32 = io_in.u.fire_pos_rad[1] - local_pos[1];
        const fz: f32 = io_in.u.fire_pos_rad[2] - local_pos[2];
        const fd2: f32 = fx * fx + fy * fy + fz * fz;
        const reach_sq: f32 = fire_reach * fire_reach;
        if (fd2 < reach_sq) {
            const win: f32 = clamp01(1.0 - fd2 / reach_sq);
            const att: f32 = io_in.u.fire_col_int[3] * (win * win) / (1.0 + 0.18 * fd2) * (0.45 + 0.55 * foam);
            fire_r = io_in.u.fire_col_int[0] * att;
            fire_g = io_in.u.fire_col_int[1] * att;
            fire_b = io_in.u.fire_col_int[2] * att;
        }
    }

    out.position = mulMatPoint(io_in.u.view_proj, quad_world);
    out.sphere_info = vec4(along, corner[1], @max(ahead, 0.1), radius_m);
    out.fluid_props = vec4(foam, exposure, stretch, presence * cam_up[3]);
    out.fire_glow = vec4(fire_r, fire_g, fire_b, 0.0);
    return out;
}

comptime {
    _ = shader_externs.installSpirvEntry(shaderMain);
}
