//! examples/cubyz/shaders/stream_mist_vs.zig - zero-VBO 48-quad rising sunlit waterfall plunge mist VS.
//!
//! Spawns 48 deterministic billowing mist puffs around `plunge_rad.xyz` that rise, expand, drift gently
//! downwind with live `WeatherSnapshot` wind + downstream waterfall splash draft, catch linear HDR
//! Mie forward-scattered sunlight/golden-hour alpenglow + campfire warmth, and blend into OFT fog.

const zm = @import("zm");
const Vec = zm.Vec;
const Vec3 = zm.Vec3;
const _f32 = zm._f32;
const clamp = zm.clamp;
const clamp01 = zm.clamp01;
const cosRad = zm.cosRad;
const hash32 = zm.hash32;
const lerp = zm.lerp;
const mulMatPoint = zm.mulMatPoint;
const pi = zm.pi;
const pow = zm.pow;
const sinRad = zm.sinRad;
const smoothStep = zm.smoothStep;
const sqrt = zm.sqrt;
const vec3 = zm.vec3;
const vec4 = zm.vec4;
const distance_fog = @import("distance_fog.zig");
const shader_io = @import("stream_mist_vs_io.zig");
const shader_externs = @import("stream_mist_vs_externs");

pub const Io = shader_externs.IoT(shader_io.Ubo);
pub const Out = shader_externs.Out;

fn hashUnit(seed: u32) f32 {
    return _f32(hash32(seed) & 0xFFFF) * (1.0 / 65536.0);
}

pub fn shaderMain(io_in: Io) Out {
    var out: Out = undefined;

    const vi: u32 = io_in.vertex_index();
    const inst: u32 = io_in.instance_index();
    const cx: f32 = if (vi == 1 or vi == 4 or vi == 5) 1.0 else -1.0;
    const cy: f32 = if (vi == 2 or vi == 3 or vi == 5) 1.0 else -1.0;

    const h0: f32 = hashUnit(inst *% 73856093 +% 19);
    const h1: f32 = hashUnit(inst *% 19349663 +% 47);
    const h2: f32 = hashUnit(inst *% 83492791 +% 101);
    const h3: f32 = hashUnit(inst *% 2654435761 +% 313);

    const time_sec: f32 = io_in.u.cam_right_time[3];
    const life_sec: f32 = 3.8 + h0 * 2.6;
    const phase_raw: f32 = time_sec / life_sec + h1;
    const age: f32 = phase_raw - @floor(phase_raw);

    // Spawn around the churning plunge rim, billowing outward, rising slowly, and drifting downwind.
    const angle: f32 = h2 * (2.0 * pi) + age * (0.45 - 0.90 * h3);
    const spread: f32 = io_in.u.plunge_rad[3];
    const r_start: f32 = spread * (0.18 + 0.72 * sqrt(h3));
    const r_expand: f32 = r_start + age * (0.95 + 0.65 * h0);
    const rise_h: f32 = io_in.u.cam_up_rise[3];
    const wind_spd: f32 = 0.35 + 2.4 * clamp01(io_in.u.wind_info[2]);
    const drift_x: f32 = (io_in.u.wind_info[0] * wind_spd + io_in.u.flow_dir[0] * io_in.u.wind_info[3]) * age;
    const drift_y: f32 = (io_in.u.wind_info[1] * wind_spd + io_in.u.flow_dir[1] * io_in.u.wind_info[3]) * age;

    const puff_pos: Vec3 = vec3(
        io_in.u.plunge_rad[0] + cosRad(angle) * r_expand + drift_x,
        io_in.u.plunge_rad[1] + sinRad(angle) * r_expand + drift_y,
        io_in.u.plunge_rad[2] + 0.25 + rise_h * pow(age, 0.78),
    );

    const eye: Vec3 = vec3(io_in.u.eye_fade[0], io_in.u.eye_fade[1], io_in.u.eye_fade[2]);
    const eye_ray: Vec3 = vec3(puff_pos[0] - eye[0], puff_pos[1] - eye[1], puff_pos[2] - eye[2]);
    const dist: f32 = sqrt(eye_ray[0] * eye_ray[0] + eye_ray[1] * eye_ray[1] + eye_ray[2] * eye_ray[2]);
    const inv_dist: f32 = 1.0 / @max(dist, 1.0e-4);
    const from_eye: Vec3 = vec3(eye_ray[0] * inv_dist, eye_ray[1] * inv_dist, eye_ray[2] * inv_dist);

    // Gentle soft fade near camera so walking straight through the waterfall spray never clips harshly.
    const near_fade: f32 = smoothStep(1.4, 4.2, dist);
    const life_fade: f32 = smoothStep(0.0, 0.18, age) * smoothStep(1.0, 0.35, age);
    const size_m: f32 = lerp(@as(f32, 0.85), @as(f32, 2.65), age) * (0.85 + 0.35 * h0);

    // Slow per-puff billboard roll breaks up identical quad silhouettes.
    const spin_dir: f32 = if (h3 > 0.5) 1.0 else -1.0;
    const spin: f32 = (h2 * 6.283185) + spin_dir * age * 0.75;
    const cs: f32 = cosRad(spin);
    const sn: f32 = sinRad(spin);
    const rx: f32 = (cx * cs - cy * sn) * size_m;
    const ry: f32 = (cx * sn + cy * cs) * size_m;

    const cam_r: Vec = io_in.u.cam_right_time;
    const cam_u: Vec = io_in.u.cam_up_rise;
    const quad_world: Vec3 = vec3(
        puff_pos[0] + cam_r[0] * rx + cam_u[0] * ry,
        puff_pos[1] + cam_r[1] * rx + cam_u[1] * ry,
        puff_pos[2] + cam_r[2] * rx + cam_u[2] * ry,
    );

    // Linear Rec.709 sunlit mist lighting: sky ambient + Mie forward-scattered sunbeam & sunset alpenglow.
    const sun_w: Vec = io_in.u.sun_dir_day;
    const day_bright: f32 = sun_w[3];
    const sunset_amt: f32 = io_in.u.sun_color_sunset[3];
    const overcast: f32 = io_in.u.sky_overcast[3];
    const sun_cos: f32 = clamp01(from_eye[0] * sun_w[0] + from_eye[1] * sun_w[1] + from_eye[2] * sun_w[2]);
    const mie: f32 = (0.18 + 0.72 * pow(sun_cos, 4.0)) * (1.0 - 0.55 * overcast) * day_bright;
    const sun_up: f32 = clamp01((sun_w[2] + 0.08) * 4.5);

    var lit_r: f32 = io_in.u.sky_overcast[0] * (0.38 + 0.24 * day_bright) +
        io_in.u.sun_color_sunset[0] * (0.30 * day_bright + mie) * sun_up +
        sunset_amt * mie * 0.30;
    var lit_g: f32 = io_in.u.sky_overcast[1] * (0.42 + 0.24 * day_bright) +
        io_in.u.sun_color_sunset[1] * (0.32 * day_bright + mie) * sun_up +
        sunset_amt * mie * 0.10;
    var lit_b: f32 = io_in.u.sky_overcast[2] * (0.48 + 0.26 * day_bright) +
        io_in.u.sun_color_sunset[2] * (0.34 * day_bright + mie) * sun_up;

    // Warm campfire illumination inside the mist plume at night.
    const fire_reach: f32 = io_in.u.fire_pos_rad[3];
    if (fire_reach > 0.1 and io_in.u.fire_col_int[3] > 0.01) {
        const fx: f32 = io_in.u.fire_pos_rad[0] - puff_pos[0];
        const fy: f32 = io_in.u.fire_pos_rad[1] - puff_pos[1];
        const fz: f32 = io_in.u.fire_pos_rad[2] - puff_pos[2];
        const fd2: f32 = fx * fx + fy * fy + fz * fz;
        const reach_sq: f32 = fire_reach * fire_reach;
        if (fd2 < reach_sq) {
            const win: f32 = clamp01(1.0 - fd2 / reach_sq);
            const att: f32 = io_in.u.fire_col_int[3] * (win * win) / (1.0 + 0.20 * fd2) * 0.55;
            lit_r += io_in.u.fire_col_int[0] * att;
            lit_g += io_in.u.fire_col_int[1] * att;
            lit_b += io_in.u.fire_col_int[2] * att;
        }
    }

    const hit_rel_z: f32 = puff_pos[2] - io_in.u.mist_info[1];
    const fog_amt: f32 = distance_fog.combinedFog(
        dist,
        io_in.u.fog_params[0],
        io_in.u.fog_params[1],
        io_in.u.mist_info[0],
        hit_rel_z,
        io_in.u.fog_params[2],
        io_in.u.fog_params[3],
        puff_pos[0] + io_in.u.mist_info[2],
        puff_pos[1] + io_in.u.mist_info[3],
        time_sec,
    );
    const glow: Vec3 = distance_fog.hazeGlow(from_eye, sun_w, io_in.u.fog_color_glow[3]);
    const fog_r: f32 = io_in.u.fog_color_glow[0] + glow[0];
    const fog_g: f32 = io_in.u.fog_color_glow[1] + glow[1];
    const fog_b: f32 = io_in.u.fog_color_glow[2] + glow[2];

    const col_r: f32 = clamp(lerp(lit_r, fog_r, fog_amt), 0.0, 6.0);
    const col_g: f32 = clamp(lerp(lit_g, fog_g, fog_amt), 0.0, 6.0);
    const col_b: f32 = clamp(lerp(lit_b, fog_b, fog_amt), 0.0, 6.0);
    const alpha: f32 = clamp01(io_in.u.eye_fade[3] * near_fade * life_fade * (0.28 + 0.14 * h1));

    out.position = mulMatPoint(io_in.u.view_proj, quad_world);
    out.uv_age_seed = vec4(cx, cy, age, h2 * 6.283185 + time_sec * 0.45);
    out.color_alpha = vec4(col_r, col_g, col_b, alpha);
    return out;
}

comptime {
    _ = shader_externs.installSpirvEntry(shaderMain);
}
