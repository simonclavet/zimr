//! examples/cubyz/shaders/stream_drop_vs.zig - back-to-front Z-up HDR fluid droplet billboard vertex shader
//! for Outfirst Trails waterfalls and rocky streams.
//!
//! Reads simulated particle state directly from `stream_fluid_kernels` storage buffers (zero CPU transfer),
//! stretches fast falling waterfall & rapids droplets smoothly along their screen-space flow trajectory,
//! evaluates OFT's shared `distance_fog` + valley mist + campfire glints, and projects through OFT's `view_proj`
//! so `hdr_scene_rt`'s hardware `.depth24_plus` buffer gives pixel-exact occlusion behind rocks, trees, and logs.

const zm = @import("zm");
const Vec = zm.Vec;
const Vec2 = zm.Vec2;
const Vec3 = zm.Vec3;
const clamp01 = zm.clamp01;
const lerp = zm.lerp;
const mulMatPoint = zm.mulMatPoint;
const smoothStep = zm.smoothStep;
const sqrt = zm.sqrt;
const vec3 = zm.vec3;
const vec4 = zm.vec4;
const distance_fog = @import("distance_fog.zig");
const shader_io = @import("stream_drop_vs_io.zig");
const shader_externs = @import("stream_drop_vs_externs");

pub const Io = shader_externs.IoT(shader_io.Ubo);
pub const Out = shader_externs.Out;

fn mix3(a: Vec3, b: Vec3, t: f32) Vec3 {
    return vec3(lerp(a[0], b[0], t), lerp(a[1], b[1], t), lerp(a[2], b[2], t));
}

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
    const surf_norm: Vec = io_in.ahead(slot);
    const dens: Vec = io_in.density(slot);

    // Convert anchor-relative Z-up simulation coordinates into OFT floating-origin-local meters.
    const local_pos: Vec3 = vec3(
        pos_foam[0] + io_in.u.anchor_offset[0],
        pos_foam[1] + io_in.u.anchor_offset[1],
        pos_foam[2] + io_in.u.anchor_offset[2],
    );
    const eye: Vec3 = vec3(io_in.u.eye_radius[0], io_in.u.eye_radius[1], io_in.u.eye_radius[2]);
    const eye_ray: Vec3 = vec3(local_pos[0] - eye[0], local_pos[1] - eye[1], local_pos[2] - eye[2]);
    const dist: f32 = sqrt(eye_ray[0] * eye_ray[0] + eye_ray[1] * eye_ray[1] + eye_ray[2] * eye_ray[2]);
    const inv_dist: f32 = 1.0 / @max(dist, 1.0e-4);
    const from_eye: Vec3 = vec3(eye_ray[0] * inv_dist, eye_ray[1] * inv_dist, eye_ray[2] * inv_dist);

    const cam_right: Vec = io_in.u.cam_right_rest;
    const cam_up: Vec = io_in.u.cam_up_opacity;
    const cam_fwd: Vec = io_in.u.cam_fwd_pixel;
    const ahead: f32 = eye_ray[0] * cam_fwd[0] + eye_ray[1] * cam_fwd[1] + eye_ray[2] * cam_fwd[2];
    const presence: f32 = smoothStep(0.85, 2.05, ahead);

    // Alpine glacial-teal stream colors matching OFT's mountain lakes, aerated into bright whitewater foam.
    const bulk: f32 = clamp01(dens[0] / @max(cam_right[3], 0.5));
    const exposure: f32 = clamp01(dens[3]);
    const speed: f32 = vel_spd[3];
    const spray_foam: f32 = smoothStep(0.09, 0.22, speed) * (0.40 + 0.60 * exposure) * 0.58;
    const foam: f32 = clamp01(pos_foam[3] * 0.68 + spray_foam);

    // Linear Rec.709 alpine water palette matched to `water_fx.zig` + 70mm AgX film tonemap:
    // deep sapphire-teal core, clear glacial aqua shallows, and natural aerated whitewater foam.
    const deep_col: Vec3 = vec3(0.004, 0.052, 0.155);
    const shallow_col: Vec3 = vec3(0.020, 0.210, 0.275);
    const foam_col: Vec3 = vec3(0.62, 0.66, 0.70);
    const shallow_t: f32 = clamp01(exposure * 0.54 + (1.0 - bulk) * 0.46);
    var base_col: Vec3 = mix3(deep_col, shallow_col, shallow_t);
    base_col = mix3(base_col, foam_col, clamp01(foam * foam * 0.85));

    // Crisp droplet sizing matched to OFT's 1/3 m voxel scale: cohesive waterfall/rapids sheets stay rich and
    // volumetric while isolated airborne spray specks shrink into fine delicate mist beads.
    const cohesion_w: f32 = smoothStep(0.5, 4.5, dens[2]);
    const base_r: f32 = io_in.u.eye_radius[3];
    const radius_m: f32 = base_r * lerp(@as(f32, 0.42), 0.82 + 0.26 * bulk + 0.14 * foam, cohesion_w);
    const min_px_r: f32 = @max(ahead, 0.1) * cam_fwd[3] * 0.85;
    const drawn_r: f32 = if (presence > 0.0) @max(radius_m, min_px_r) else 0.0;
    const share: f32 = if (drawn_r > 1.0e-5) radius_m / drawn_r else 0.0;
    const strength: f32 = presence * share * share * lerp(@as(f32, 0.45), @as(f32, 1.0), cohesion_w);

    // Project particle velocity into the camera plane for silky waterfall curtains & fast rapids streaks.
    const vel_r: f32 = vel_spd[0] * cam_right[0] + vel_spd[1] * cam_right[1] + vel_spd[2] * cam_right[2];
    const vel_u: f32 = vel_spd[0] * cam_up[0] + vel_spd[1] * cam_up[1] + vel_spd[2] * cam_up[2];
    const seen_spd: f32 = sqrt(vel_r * vel_r + vel_u * vel_u);
    const heading: Vec2 = if (seen_spd > 1.0e-4) .{ vel_r / seen_spd, vel_u / seen_spd } else .{ 0.0, -1.0 };
    const stretch_t: f32 = clamp01(smoothStep(0.025, 0.14, seen_spd));
    const stretch: f32 = stretch_t * lerp(@as(f32, 0.45), 1.25 + 0.90 * (0.45 + 0.55 * exposure), cohesion_w);
    const perp_w: f32 = 1.0 - 0.14 * stretch_t;

    const along: f32 = if (corner[0] < 0.0) -1.0 - stretch else 1.0 + stretch * 0.32;
    const across: f32 = corner[1] * perp_w;
    const off_r: f32 = (along * heading[0] - across * heading[1]) * drawn_r;
    const off_u: f32 = (along * heading[1] + across * heading[0]) * drawn_r;

    const quad_world: Vec3 = vec3(
        local_pos[0] + cam_right[0] * off_r + cam_up[0] * off_u,
        local_pos[1] + cam_right[1] * off_r + cam_up[1] * off_u,
        local_pos[2] + cam_right[2] * off_r + cam_up[2] * off_u,
    );

    // Transform GPU-smoothed outward normal and active light vector into camera-aligned view space
    // (`+x = right`, `+y = up`, `+z = toward eye = -cam_fwd`).
    const n_r: f32 = surf_norm[0] * cam_right[0] + surf_norm[1] * cam_right[1] + surf_norm[2] * cam_right[2];
    const n_u: f32 = surf_norm[0] * cam_up[0] + surf_norm[1] * cam_up[1] + surf_norm[2] * cam_up[2];
    const n_z: f32 = -(surf_norm[0] * cam_fwd[0] + surf_norm[1] * cam_fwd[1] + surf_norm[2] * cam_fwd[2]);

    const sun_w: Vec = io_in.u.sun_dir_day;
    const s_r: f32 = sun_w[0] * cam_right[0] + sun_w[1] * cam_right[1] + sun_w[2] * cam_right[2];
    const s_u: f32 = sun_w[0] * cam_up[0] + sun_w[1] * cam_up[1] + sun_w[2] * cam_up[2];
    const s_z: f32 = -(sun_w[0] * cam_fwd[0] + sun_w[1] * cam_fwd[1] + sun_w[2] * cam_fwd[2]);

    // Shared OFT distance fog + exponential height-layered valley mist + sun/moon Mie haze glow.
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
        io_in.u.sky_color_time[3],
    );
    const glow: Vec3 = distance_fog.hazeGlow(from_eye, sun_w, io_in.u.fog_color_glow[3]);
    const fog_rgb: Vec3 = vec3(
        io_in.u.fog_color_glow[0] + glow[0],
        io_in.u.fog_color_glow[1] + glow[1],
        io_in.u.fog_color_glow[2] + glow[2],
    );

    // Warm campfire reflection sparkle on the waterfall and rapids at night.
    var fire_rgb: Vec3 = vec3(0.0, 0.0, 0.0);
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
            fire_rgb = vec3(
                io_in.u.fire_col_int[0] * att,
                io_in.u.fire_col_int[1] * att,
                io_in.u.fire_col_int[2] * att,
            );
        }
    }

    const alpha: f32 = clamp01(cam_up[3] * (0.78 + 0.28 * exposure + 0.38 * foam)) * strength;

    out.position = mulMatPoint(io_in.u.view_proj, quad_world);
    out.color_foam = vec4(base_col[0], base_col[1], base_col[2], foam);
    out.corner = .{ along, corner[1] };
    out.heading = heading;
    out.outward = vec4(n_r, n_u, n_z, surf_norm[3]);
    out.sun_spec = vec4(s_r, s_u, s_z, io_in.u.sun_color_spec[3]);
    out.sun_rgb_day = vec4(
        io_in.u.sun_color_spec[0],
        io_in.u.sun_color_spec[1],
        io_in.u.sun_color_spec[2],
        sun_w[3],
    );
    out.sky_fog = vec4(io_in.u.sky_color_time[0], io_in.u.sky_color_time[1], io_in.u.sky_color_time[2], fog_amt);
    out.fog_alpha = vec4(fog_rgb[0], fog_rgb[1], fog_rgb[2], alpha);
    out.fire_stretch = vec4(fire_rgb[0], fire_rgb[1], fire_rgb[2], stretch);
    out.pixels = if (ahead > 1.0e-3) 2.0 * drawn_r / (ahead * cam_fwd[3]) else 0.0;
    const t_s: f32 = io_in.u.sky_color_time[3];
    out.flow_uv = .{
        pos_foam[0] * 1.4 + pos_foam[2] * 0.9 + corner[0] * 0.42,
        pos_foam[1] * 1.4 - t_s * (1.2 + speed * 4.5) + corner[1] * 0.55,
    };
    return out;
}

comptime {
    _ = shader_externs.installSpirvEntry(shaderMain);
}
