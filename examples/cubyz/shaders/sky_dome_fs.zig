//! examples/cubyz/shaders/sky_dome_fs.zig - atmospheric 3D sky, sun, stars, and blocky voxel clouds.

const zm = @import("zm");
const Vec = zm.Vec;
const Vec2 = zm.Vec2;
const Vec3 = zm.Vec3;
const clamp01 = zm.clamp01;
const floor = zm.floor;
const fract = zm.fract;
const lerp = zm.lerp;
const pow = zm.pow;
const sqrt = zm.sqrt;
const vec2 = zm.vec2;
const vec3 = zm.vec3;
const vec4 = zm.vec4;
const shader_io = @import("sky_dome_fs_io.zig");
const shader_externs = @import("sky_dome_fs_externs");

pub const Io = shader_externs.IoT(shader_io.Ubo);
pub const Out = shader_externs.Out;

fn hash21(p_in: Vec2) f32 {
    const p: Vec2 = vec2(fract(p_in[0] * 127.1), fract(p_in[1] * 311.7));
    const d: f32 = p[0] * (p[0] + 19.19) + p[1] * (p[1] + 19.19);
    return fract((p[0] + d) * (p[1] + d));
}

pub fn shaderMain(io_in: Io) Out {
    var out: Out = undefined;

    const raw: Vec = io_in.ray_dir;
    const inv_len: f32 = 1.0 / @max(sqrt(raw[0] * raw[0] + raw[1] * raw[1] + raw[2] * raw[2]), 1.0e-5);
    const dir: Vec3 = vec3(raw[0] * inv_len, raw[1] * inv_len, raw[2] * inv_len);
    const sun_dir: Vec3 = vec3(io_in.u.sun_dir[0], io_in.u.sun_dir[1], io_in.u.sun_dir[2]);

    const elev: f32 = dir[2];
    const time_sec: f32 = io_in.u.params[0];
    const day_bright: f32 = io_in.u.params[1];
    const sunset_amt: f32 = io_in.u.params[2];

    var col_r: f32 = io_in.u.horizon_color[0];
    var col_g: f32 = io_in.u.horizon_color[1];
    var col_b: f32 = io_in.u.horizon_color[2];

    if (elev >= 0.0) {
        const up_t: f32 = pow(clamp01(elev), 0.55);
        col_r = lerp(io_in.u.horizon_color[0], io_in.u.zenith_color[0], up_t);
        col_g = lerp(io_in.u.horizon_color[1], io_in.u.zenith_color[1], up_t);
        col_b = lerp(io_in.u.horizon_color[2], io_in.u.zenith_color[2], up_t);
    } else {
        const down_t: f32 = clamp01(-elev * 2.5);
        col_r = lerp(io_in.u.horizon_color[0], io_in.u.ground_color[0], down_t);
        col_g = lerp(io_in.u.horizon_color[1], io_in.u.ground_color[1], down_t);
        col_b = lerp(io_in.u.horizon_color[2], io_in.u.ground_color[2], down_t);
    }

    // Glowing HDR solar disc + warm Rayleigh scatter halo near sun.
    const sun_cos: f32 = clamp01(dir[0] * sun_dir[0] + dir[1] * sun_dir[1] + dir[2] * sun_dir[2]);
    const halo: f32 = pow(sun_cos, 10.0) * (0.28 + 0.45 * sunset_amt);
    const disc: f32 = pow(sun_cos, 420.0) * 2.4;
    col_r += halo * 1.00 + disc * 1.00;
    col_g += halo * 0.62 + disc * 0.94;
    col_b += halo * 0.28 + disc * 0.72;

    // Drifting blocky procedural clouds on the upper sky plane (`elev > 0.04`).
    if (elev > 0.04) {
        const plane_t: f32 = 1.0 / elev;
        const cx: f32 = dir[0] * plane_t * 2.2 + time_sec * 0.035;
        const cy: f32 = dir[1] * plane_t * 2.2 + time_sec * 0.012;
        const cell: Vec2 = vec2(floor(cx), floor(cy));
        const c0: f32 = hash21(cell);
        const c1: f32 = hash21(vec2(floor(cx * 0.5), floor(cy * 0.5)));
        const cloud_density: f32 = c0 * 0.55 + c1 * 0.45;
        if (cloud_density > 0.62) {
            const horizon_fade: f32 = clamp01((elev - 0.04) * 5.0);
            const cloud_alpha: f32 = clamp01((cloud_density - 0.62) * 3.5) * horizon_fade * 0.72;
            const cr: f32 = 0.18 + (0.94 - 0.18) * day_bright + sunset_amt * 0.10;
            const cg: f32 = 0.22 + (0.94 - 0.22) * day_bright - sunset_amt * 0.06;
            const cb: f32 = 0.32 + (0.96 - 0.32) * day_bright - sunset_amt * 0.14;
            col_r = lerp(col_r, cr, cloud_alpha);
            col_g = lerp(col_g, cg, cloud_alpha);
            col_b = lerp(col_b, cb, cloud_alpha);
        }
    }

    // Crisp twinkling stars at night.
    const night_amt: f32 = clamp01(1.0 - day_bright * 1.6);
    if (night_amt > 0.02 and elev > 0.08) {
        const star_u: f32 = floor(dir[0] * 140.0 + dir[2] * 37.0);
        const star_v: f32 = floor(dir[1] * 140.0 - dir[2] * 29.0);
        const star_h: f32 = hash21(vec2(star_u, star_v));
        if (star_h > 0.985) {
            const star_bright: f32 = night_amt * (0.65 + 0.35 * fract(star_h * 97.0 + time_sec * 0.25));
            col_r += star_bright * 1.15;
            col_g += star_bright * 1.20;
            col_b += star_bright * 1.30;
        }
    }

    out.out_color = vec4(@max(col_r, 0.0), @max(col_g, 0.0), @max(col_b, 0.0), 1.0);
    return out;
}

comptime {
    _ = shader_externs.installSpirvEntry(shaderMain);
}
