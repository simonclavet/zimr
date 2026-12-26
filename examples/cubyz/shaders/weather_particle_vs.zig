//! examples/cubyz/shaders/weather_particle_vs.zig - 1-draw GPU alpine rain, snow, drifting leaves & motes.
//!
//! Wraps every instance inside a world-locked 26 m x 26 m x 16 m toroidal volume around the camera so
//! the hiker walks *through* precipitation and fluttering forest leaves (zero camera-glued overlay feel).
//! Reads the 32x32 overhead shelter SSBO to stop rain & snow cleanly at cabin roofs, overhangs, water,
//! and dense canopies while spawning drifting autumn/pine leaves strictly beneath real tree canopies.

const zm = @import("zm");
const Vec = zm.Vec;
const _f32 = zm._f32;
const clamp = zm.clamp;
const clamp01 = zm.clamp01;
const cosRad = zm.cosRad;
const floor = zm.floor;
const lerp = zm.lerp;
const mulMatPoint = zm.mulMatPoint;
const sinRad = zm.sinRad;
const sqrt = zm.sqrt;
const vec3 = zm.vec3;
const vec4 = zm.vec4;
const Vec3 = zm.Vec3;
const shader_io = @import("weather_particle_vs_io.zig");
const shader_externs = @import("weather_particle_vs_externs");
const film_look = @import("film_look.zig");

pub const Io = shader_externs.IoT(shader_io.Ubo);
pub const Out = shader_externs.Out;

/// World-locked toroidal volume extents in meters (must match `weather_fx.zig` origin modulo spans).
const vol_xy_m: f32 = 18.0;
const vol_z_m: f32 = 14.0;
const half_xy_m: f32 = vol_xy_m * 0.5;
const half_z_m: f32 = vol_z_m * 0.5;

const shelter_dim_u: u32 = 32;

/// Fast deterministic bit-mixed hash mapping `(id, salt)` into `[0, 1)`.
fn hash01(id: u32, salt: u32) f32 {
    var x: u32 = id *% 747796405 +% salt *% 2891336453 +% 2891336453;
    const shift: u5 = @truncate((x >> 28) +% 4);
    x = ((x >> shift) ^ x) *% 277803737;
    x = (x >> 22) ^ x;
    return _f32(x & 0x00FF_FFFF) / 16777216.0;
}

/// Positive Euclidean modulo wrapping `x` cleanly into `[0, span)`.
fn wrapPositive(x: f32, span: f32) f32 {
    return x - floor(x / span) * span;
}

fn smoothstep(edge0: f32, edge1: f32, x: f32) f32 {
    const t: f32 = clamp01((x - edge0) / @max(edge1 - edge0, 1.0e-5));
    return t * t * (3.0 - 2.0 * t);
}

fn culledVertex() Out {
    return .{
        .position = vec4(0.0, 0.0, -2.0, 1.0),
        .uv_kind_seed = vec4(0.0, 0.0, 0.0, 0.0),
        .color_alpha = vec4(0.0, 0.0, 0.0, 0.0),
    };
}

/// Compute the clamped 32x32 shelter cell index (`0..1023`) for floating-origin-local `(x, y)`.
fn shelterCellIndex(x: f32, y: f32, shelter_origin: Vec) u32 {
    const gx_f: f32 = clamp(floor((x - shelter_origin[0]) * shelter_origin[3]), 0.0, 31.0);
    const gy_f: f32 = clamp(floor((y - shelter_origin[1]) * shelter_origin[3]), 0.0, 31.0);
    const cx_u: u32 = @trunc(gx_f);
    const cy_u: u32 = @trunc(gy_f);
    return cy_u * shelter_dim_u + cx_u;
}

const ParticleSlot = struct {
    kind: u32,
    fade: f32,
};

/// Allocate instance budget cleanly:
///   - When a campfire burns nearby (`fire_int > 0.05`), top 6% of slots become buoyant rising HDR embers (kind 5).
///   - During storms (`precip_sum > 0.02`): 78% rain/snow, 10% storm-blown leaves, 6% motes.
///   - During clear/mist dusk & night (`firefly_amt > 0.05`): 40% leaves, 24% glowing meadow fireflies, 30% motes.
///   - During bright daylight clear/mist: 64% fluttering canopy leaves, 30% sunlit forest motes.
fn pickParticleSlot(
    slot_u: f32,
    rain_amt: f32,
    snow_amt: f32,
    leaf_amt: f32,
    firefly_amt: f32,
    fire_int: f32,
) ParticleSlot {
    if (fire_int > 0.05 and slot_u >= 0.94) {
        return .{ .kind = 5, .fade = clamp01(fire_int * 1.4) };
    }
    const u_main: f32 = slot_u / 0.94;
    const precip_sum: f32 = @min(rain_amt + snow_amt, 1.0);
    const precip_band: f32 = if (precip_sum > 0.02) 0.82 else 0.0;

    if (precip_band > 0.0 and u_main < precip_band) {
        const precip_u: f32 = u_main / precip_band;
        if (precip_u < rain_amt) {
            return .{ .kind = 0, .fade = clamp01((rain_amt - precip_u) * 6.0) };
        }
        if (precip_u < precip_sum) {
            return .{ .kind = 1, .fade = clamp01((precip_sum - precip_u) * 6.0) };
        }
        return .{ .kind = 99, .fade = 0.0 };
    }

    const leaf_band_end: f32 = if (precip_sum > 0.02)
        0.94
    else if (firefly_amt > 0.05)
        0.44
    else
        0.68;

    if (u_main < leaf_band_end) {
        const leaf_span: f32 = @max(leaf_band_end - precip_band, 0.01);
        const leaf_u: f32 = (u_main - precip_band) / leaf_span;
        if (leaf_amt > 0.01 and leaf_u < leaf_amt) {
            return .{ .kind = 2, .fade = clamp01((leaf_amt - leaf_u) * 5.0) };
        }
        return .{ .kind = 99, .fade = 0.0 };
    }

    if (firefly_amt > 0.05 and precip_sum <= 0.02) {
        const ff_end: f32 = 0.74;
        if (u_main < ff_end) {
            const ff_u: f32 = (u_main - leaf_band_end) / @max(ff_end - leaf_band_end, 0.01);
            if (ff_u < firefly_amt) {
                return .{ .kind = 4, .fade = clamp01((firefly_amt - ff_u) * 4.0) };
            }
            return .{ .kind = 99, .fade = 0.0 };
        }
        const mote_u: f32 = (u_main - ff_end) / @max(1.0 - ff_end, 0.01);
        if (leaf_amt > 0.04 and mote_u < leaf_amt * 0.85) {
            return .{ .kind = 3, .fade = clamp01((leaf_amt * 0.85 - mote_u) * 4.0) };
        }
        return .{ .kind = 99, .fade = 0.0 };
    }

    const mote_span: f32 = @max(1.0 - leaf_band_end, 0.01);
    const mote_u: f32 = (u_main - leaf_band_end) / mote_span;
    if (leaf_amt > 0.04 and mote_u < leaf_amt * 0.85) {
        return .{ .kind = 3, .fade = clamp01((leaf_amt * 0.85 - mote_u) * 4.0) };
    }
    return .{ .kind = 99, .fade = 0.0 };
}

/// Return `(fall_speed, wind_drift, swirl_amp, swirl_freq)` for particle `kind`.
fn particleMotion(kind: u32, wind_spd: f32, h3: f32, h4: f32) Vec {
    if (kind == 0) {
        return vec4(13.5 + 5.5 * h3, 3.4 + 2.6 * wind_spd, 0.03, 1.8);
    }
    if (kind == 1) {
        return vec4(1.45 + 0.95 * h3, 1.35 + 1.85 * wind_spd, 0.58 + 0.35 * h4, 1.15 + 0.65 * h3);
    }
    if (kind == 2) {
        return vec4(0.58 + 0.48 * h3, 1.75 + 2.35 * wind_spd, 0.88 + 0.45 * h4, 1.45 + 0.80 * h3);
    }
    if (kind == 4) {
        // Gentle meandering twilight firefly hover (zero net fall, lazy 3D figure-8 wander).
        return vec4(0.0, 0.14 + 0.12 * wind_spd, 0.92 + 0.55 * h4, 0.52 + 0.38 * h3);
    }
    if (kind == 5) {
        return vec4(-1.25 - 0.85 * h3, 0.55 + 0.65 * wind_spd, 0.36 + 0.24 * h4, 2.2 + 1.4 * h3);
    }
    return vec4(0.14 + 0.12 * h3, 0.48 + 0.78 * wind_spd, 0.65, 0.72 + 0.40 * h4);
}

pub fn shaderMain(io_in: Io) Out {
    const vi: u32 = io_in.vertex_index();
    const id: u32 = io_in.instance_index();

    const rain_amt: f32 = io_in.u.cam_right_rain[3];
    const snow_amt: f32 = io_in.u.cam_up_snow[3];
    const leaf_amt: f32 = io_in.u.wind_leaf[3];
    const day_b: f32 = io_in.u.sun_dir_day[3];
    const sunset_a: f32 = io_in.u.light_color_sunset[3];
    const moon_a: f32 = io_in.u.ambient_color_moon[3];
    const fire_int: f32 = io_in.u.fire_source[3];

    // Bioluminescent fireflies emerge at golden dusk and calm starry nights when dry.
    const dry_mask: f32 = clamp01(1.0 - (rain_amt + snow_amt) * 3.0);
    const dusk_night: f32 = clamp01((0.62 - day_b) * 2.2 + sunset_a * 0.55);
    const firefly_amt: f32 = dry_mask * dusk_night;

    const total_count_f: f32 = @max(io_in.u.world_origin_counts[3], 1.0);
    const slot_u: f32 = (_f32(id) + 0.5) / total_count_f;

    const slot: ParticleSlot = pickParticleSlot(slot_u, rain_amt, snow_amt, leaf_amt, firefly_amt, fire_int);
    const kind: u32 = slot.kind;
    const kind_fade: f32 = slot.fade;

    const h0: f32 = hash01(id, 1);
    const h1: f32 = hash01(id, 2);
    const h2: f32 = hash01(id, 3);
    const h3: f32 = hash01(id, 4);
    const h4: f32 = hash01(id, 5);

    const eye_x: f32 = io_in.u.camera_pos_time[0];
    const eye_y: f32 = io_in.u.camera_pos_time[1];
    const eye_z: f32 = io_in.u.camera_pos_time[2];
    const t: f32 = io_in.u.camera_pos_time[3];

    const wind_x: f32 = io_in.u.wind_leaf[0];
    const wind_y: f32 = io_in.u.wind_leaf[1];
    const wind_spd: f32 = io_in.u.wind_leaf[2];

    const motion: Vec = particleMotion(kind, wind_spd, h3, h4);
    const fall_speed: f32 = motion[0];
    const wind_drift: f32 = motion[1];
    const swirl_amp: f32 = motion[2];
    const swirl_freq: f32 = motion[3];

    const swirl_ph: f32 = t * swirl_freq + h4 * 6.2831853;
    const swirl_x: f32 = sinRad(swirl_ph) * swirl_amp;
    const swirl_y: f32 = cosRad(swirl_ph * 0.83 + h3 * 6.2831853) * swirl_amp;
    const swirl_z: f32 = sinRad(swirl_ph * 0.55 + h0 * 6.2831853) * (swirl_amp * 0.32);

    // World-locked toroidal wrap around camera (origin-rebase invariant via `world_origin_counts.xyz`).
    const eye_mod_x: f32 = eye_x + io_in.u.world_origin_counts[0];
    const eye_mod_y: f32 = eye_y + io_in.u.world_origin_counts[1];
    const eye_mod_z: f32 = eye_z + io_in.u.world_origin_counts[2];

    const raw_x: f32 = h0 * vol_xy_m + wind_x * wind_drift * t + swirl_x;
    const raw_y: f32 = h1 * vol_xy_m + wind_y * wind_drift * t + swirl_y;
    const raw_z: f32 = h2 * vol_z_m - fall_speed * t + swirl_z;

    const dx_tor: f32 = wrapPositive(raw_x - eye_mod_x + half_xy_m, vol_xy_m) - half_xy_m;
    const dy_tor: f32 = wrapPositive(raw_y - eye_mod_y + half_xy_m, vol_xy_m) - half_xy_m;
    const dz_tor: f32 = wrapPositive(raw_z - eye_mod_z + half_z_m, vol_z_m) - half_z_m;

    var px: f32 = eye_x + dx_tor;
    var py: f32 = eye_y + dy_tor;
    var pz: f32 = eye_z + dz_tor;

    // Unconditional 3-tap overhead shelter & upwind canopy reads at top of shaderMain before any branch.
    const cell0: u32 = shelterCellIndex(px, py, io_in.u.shelter_origin);
    const cell1: u32 = shelterCellIndex(px - wind_x * 2.5, py - wind_y * 2.5, io_in.u.shelter_origin);
    const cell2: u32 = shelterCellIndex(px - wind_x * 5.5, py - wind_y * 5.5, io_in.u.shelter_origin);
    const solid_roof_z: f32 = io_in.shelter(cell0 * 2);
    const canopy_z: f32 = io_in.shelter(cell0 * 2 + 1);
    const up1_solid: f32 = io_in.shelter(cell1 * 2);
    const up1_canopy: f32 = io_in.shelter(cell1 * 2 + 1);
    const up2_solid: f32 = io_in.shelter(cell2 * 2);
    const up2_canopy: f32 = io_in.shelter(cell2 * 2 + 1);

    if (kind > 5 or kind_fade <= 0.004) {
        return culledVertex();
    }

    var ember_age: f32 = 0.0;
    if (kind == 5) {
        // Buoyant rising campfire sparks spiraling lazily upward directly above the active campfire coals.
        const cycle_s: f32 = 2.4 + 1.8 * h3;
        const raw_age: f32 = t / cycle_s + h2;
        ember_age = raw_age - floor(raw_age);
        const rise_h: f32 = 0.18 + ember_age * (3.6 + 1.8 * h4);
        const spiral_r: f32 = (0.14 + 0.42 * ember_age) * (0.45 + 0.55 * h0);
        const spiral_a: f32 = ember_age * (5.2 + 3.4 * h1) + h4 * 6.2831853;
        px = io_in.u.fire_source[0] + cosRad(spiral_a) * spiral_r + wind_x * (wind_spd * ember_age * 1.15);
        py = io_in.u.fire_source[1] + sinRad(spiral_a) * spiral_r + wind_y * (wind_spd * ember_age * 1.15);
        pz = io_in.u.fire_source[2] + rise_h;
    } else if (kind == 4) {
        // Fireflies hover naturally 0.25..1.85 m above open meadows, grass, and calm lakeshores!
        if (solid_roof_z < -500.0 or solid_roof_z > eye_z + 1.8) {
            return culledVertex();
        }
        const hover_h: f32 = 0.25 + h2 * 1.55 + sinRad(t * (0.9 + 0.7 * h3) + h0 * 6.2831853) * 0.24;
        pz = solid_roof_z + hover_h;
    } else if (kind == 0 or kind == 1) {
        // Rain & snow never fall inside cabins, caves, under overhangs, below lake water, or inside dense canopies.
        if (pz < canopy_z - 0.10) {
            return culledVertex();
        }
    } else if (kind == 2) {
        // Leaves detach from overhead trees AND blow downwind out across clearings, while staying zero indoors.
        const tree_here: bool = canopy_z > solid_roof_z + 0.65;
        const tree_up1: bool = up1_canopy > up1_solid + 0.65;
        const tree_up2: bool = up2_canopy > up2_solid + 0.65;
        const max_canopy: f32 = @max(canopy_z, @max(up1_canopy, up2_canopy));
        if (!(tree_here or tree_up1 or tree_up2) or pz < solid_roof_z + 0.16 or pz > max_canopy + 0.90) {
            return culledVertex();
        }
    } else {
        // Forest motes stay above solid ground/water and outside sealed cabins.
        if (pz < solid_roof_z + 0.22) {
            return culledVertex();
        }
    }

    const dx: f32 = px - eye_x;
    const dy: f32 = py - eye_y;
    const dz: f32 = pz - eye_z;

    // Smooth near-camera and far-volume fades so particles never pop or slap the lens.
    const dist_sq: f32 = dx * dx + dy * dy + dz * dz;
    const dist_m: f32 = sqrt(dist_sq);
    const near_fade: f32 = if (kind == 5)
        smoothstep(0.35, 0.95, dist_m)
    else
        smoothstep(0.85, 2.00, dist_m);
    const edge_r: f32 = @max(@abs(dx) / half_xy_m, @abs(dy) / half_xy_m);
    const edge_z: f32 = @abs(dz) / half_z_m;
    const ember_life: f32 = smoothstep(0.0, 0.12, ember_age) * (1.0 - smoothstep(0.68, 1.0, ember_age));
    const outer_fade: f32 = if (kind == 5)
        (1.0 - smoothstep(14.0, 26.0, dist_m)) * ember_life
    else
        (1.0 - smoothstep(0.70, 0.98, edge_r)) * (1.0 - smoothstep(0.72, 0.98, edge_z));
    const total_fade: f32 = kind_fade * near_fade * outer_fade;
    if (total_fade <= 0.005) {
        return culledVertex();
    }

    // Two CCW triangles per quad: (0, 1, 2) and (0, 2, 3) mapped to local UV in [-1, 1]^2.
    var q_u: f32 = -1.0;
    var q_v: f32 = -1.0;
    if (vi == 1) {
        q_u = 1.0;
        q_v = -1.0;
    } else if (vi == 2 or vi == 4) {
        q_u = 1.0;
        q_v = 1.0;
    } else if (vi == 5) {
        q_u = -1.0;
        q_v = 1.0;
    }

    const cam_rx: f32 = io_in.u.cam_right_rain[0];
    const cam_ry: f32 = io_in.u.cam_right_rain[1];
    const cam_rz: f32 = io_in.u.cam_right_rain[2];
    const cam_ux: f32 = io_in.u.cam_up_snow[0];
    const cam_uy: f32 = io_in.u.cam_up_snow[1];
    const cam_uz: f32 = io_in.u.cam_up_snow[2];

    var axis_ux: f32 = cam_rx;
    var axis_uy: f32 = cam_ry;
    var axis_uz: f32 = cam_rz;
    var axis_vx: f32 = cam_ux;
    var axis_vy: f32 = cam_uy;
    var axis_vz: f32 = cam_uz;
    var half_w: f32 = 0.04;
    var half_h: f32 = 0.04;

    if (kind == 0) {
        // Velocity-aligned rain streak ribbon facing the camera cleanly from every view angle.
        const vx: f32 = wind_x * wind_drift;
        const vy: f32 = wind_y * wind_drift;
        const vz: f32 = -fall_speed;
        const inv_v: f32 = 1.0 / @max(sqrt(vx * vx + vy * vy + vz * vz), 1.0e-4);
        axis_vx = vx * inv_v;
        axis_vy = vy * inv_v;
        axis_vz = vz * inv_v;

        const inv_d: f32 = 1.0 / @max(dist_m, 1.0e-4);
        const to_x: f32 = -dx * inv_d;
        const to_y: f32 = -dy * inv_d;
        const to_z: f32 = -dz * inv_d;

        const cx: f32 = axis_vy * to_z - axis_vz * to_y;
        const cy: f32 = axis_vz * to_x - axis_vx * to_z;
        const cz: f32 = axis_vx * to_y - axis_vy * to_x;
        const c_len: f32 = sqrt(cx * cx + cy * cy + cz * cz);
        if (c_len > 0.05) {
            const inv_c: f32 = 1.0 / c_len;
            axis_ux = cx * inv_c;
            axis_uy = cy * inv_c;
            axis_uz = cz * inv_c;
        }
        half_w = 0.014 + 0.007 * h4;
        half_h = 0.34 + 0.22 * h3;
    } else if (kind == 1) {
        // Rotating soft crystalline snowflake billboard.
        const spin: f32 = t * (0.9 + 1.1 * h3) + h4 * 6.2831853;
        const cs: f32 = cosRad(spin);
        const sn: f32 = sinRad(spin);
        axis_ux = cam_rx * cs + cam_ux * sn;
        axis_uy = cam_ry * cs + cam_uy * sn;
        axis_uz = cam_rz * cs + cam_uz * sn;
        axis_vx = -cam_rx * sn + cam_ux * cs;
        axis_vy = -cam_ry * sn + cam_uy * cs;
        axis_vz = -cam_rz * sn + cam_uz * cs;
        const sz: f32 = 0.028 + 0.024 * h4;
        half_w = sz;
        half_h = sz;
    } else if (kind == 2) {
        // Fluttering, 3D-tumbling alpine leaf (pine/birch/autumn maple).
        const roll: f32 = t * (1.5 + 1.4 * h3) + h4 * 6.2831853;
        const cs: f32 = cosRad(roll);
        const sn: f32 = sinRad(roll);
        axis_ux = cam_rx * cs + cam_ux * sn;
        axis_uy = cam_ry * cs + cam_uy * sn;
        axis_uz = cam_rz * cs + cam_uz * sn;
        axis_vx = -cam_rx * sn + cam_ux * cs;
        axis_vy = -cam_ry * sn + cam_uy * cs;
        axis_vz = -cam_rz * sn + cam_uz * cs;
        const flutter: f32 = 0.42 + 0.58 * @abs(cosRad(t * 2.5 + h0 * 6.2831853));
        half_w = (0.078 + 0.036 * h4) * flutter;
        half_h = 0.042 + 0.018 * h3;
    } else if (kind == 4) {
        // Soft bioluminescent dusk/night firefly orb.
        const sz: f32 = 0.044 + 0.026 * h4;
        half_w = sz;
        half_h = sz;
    } else if (kind == 5) {
        // Glowing stretched campfire ember spark.
        const cool_s: f32 = 1.0 - 0.35 * ember_age;
        half_w = (0.020 + 0.014 * h4) * cool_s;
        half_h = (0.040 + 0.024 * h3) * cool_s;
    } else {
        // Luminous floating forest sunbeam mote.
        const sz: f32 = 0.022 + 0.014 * h4;
        half_w = sz;
        half_h = sz;
    }

    const wx: f32 = px + axis_ux * (q_u * half_w) + axis_vx * (q_v * half_h);
    const wy: f32 = py + axis_uy * (q_u * half_w) + axis_vy * (q_v * half_h);
    const wz: f32 = pz + axis_uz * (q_u * half_w) + axis_vz * (q_v * half_h);

    // Physical lighting for each particle class (forward-scattered sun/moon rim + sky ambient).
    const inv_d2: f32 = 1.0 / @max(dist_m, 1.0e-4);
    const ray_dot_l: f32 = clamp01(
        (dx * io_in.u.sun_dir_day[0] + dy * io_in.u.sun_dir_day[1] + dz * io_in.u.sun_dir_day[2]) * inv_d2,
    );
    const fwd2: f32 = ray_dot_l * ray_dot_l;
    const fwd4: f32 = fwd2 * fwd2;

    const sun_r: f32 = io_in.u.light_color_sunset[0];
    const sun_g: f32 = io_in.u.light_color_sunset[1];
    const sun_b: f32 = io_in.u.light_color_sunset[2];
    const amb_r: f32 = io_in.u.ambient_color_moon[0];
    const amb_g: f32 = io_in.u.ambient_color_moon[1];
    const amb_b: f32 = io_in.u.ambient_color_moon[2];

    var col_r: f32 = 0.8;
    var col_g: f32 = 0.85;
    var col_b: f32 = 0.92;
    var base_a: f32 = 0.4;

    if (kind == 0) {
        // Silvery translucent rain catching crisp linear forward sun/moon glint.
        const glint: f32 = (0.28 + 1.25 * fwd4) * (0.20 + 0.80 * day_b + 0.30 * moon_a);
        col_r = amb_r * 0.72 + sun_r * glint * 0.65 + 0.024;
        col_g = amb_g * 0.78 + sun_g * glint * 0.68 + 0.028;
        col_b = amb_b * 0.88 + sun_b * glint * 0.72 + 0.036;
        base_a = (0.46 + 0.24 * fwd2) * total_fade;
    } else if (kind == 1) {
        // Fluffy alpine snow glowing softly in daylight, sunset alpenglow, or silver moonlight.
        const catch_l: f32 = (0.32 + 0.76 * fwd2) * (0.18 + 0.82 * day_b + 0.36 * moon_a);
        col_r = (amb_r * 0.90 + sun_r * catch_l * 0.65 + 0.028) * (1.0 + sunset_a * 0.14);
        col_g = amb_g * 0.94 + sun_g * catch_l * 0.65 + 0.032;
        col_b = amb_b * 1.02 + sun_b * catch_l * 0.68 + 0.042;
        base_a = (0.64 + 0.22 * h3) * total_fade;
    } else if (kind == 2) {
        // Alpine leaf palette decoded into linear Rec.709: golden birch, autumn maple, and fresh pine green.
        var srgb_leaf: Vec3 = vec3(0.34, 0.58, 0.22);
        if (h4 < 0.38) {
            srgb_leaf = vec3(0.92, 0.70, 0.18);
        } else if (h4 < 0.72) {
            srgb_leaf = vec3(0.86, 0.36, 0.12);
        }
        const leaf_lin: Vec3 = film_look.srgbToLinear3(srgb_leaf);
        const backlit: f32 = (0.58 + 1.35 * fwd2) * (0.24 + 0.86 * day_b);
        col_r = leaf_lin[0] * (amb_r * 0.95 + sun_r * backlit * 1.35 + 0.03);
        col_g = leaf_lin[1] * (amb_g * 0.95 + sun_g * backlit * 1.30 + 0.03);
        col_b = leaf_lin[2] * (amb_b * 0.95 + sun_b * backlit * 1.10 + 0.02);
        base_a = 0.96 * total_fade;
    } else if (kind == 4) {
        // Asynchronous pulsing linear HDR chartreuse-gold meadow firefly catching soft Black Pro-Mist bloom!
        const pulse_raw: f32 = 0.5 + 0.5 * sinRad(t * (1.6 + 1.4 * h3) + h0 * 18.8495);
        const pulse_sq: f32 = pulse_raw * pulse_raw;
        const blink: f32 = 0.14 + 0.86 * pulse_sq * pulse_sq;
        const glow_e: f32 = 3.60 * blink;
        col_r = (0.85 + 0.20 * h4) * glow_e;
        col_g = (1.35 + 0.15 * h3) * glow_e;
        col_b = 0.06 * glow_e;
        base_a = (0.35 + 0.65 * blink) * total_fade;
    } else if (kind == 5) {
        // White-hot linear HDR orange-gold campfire spark cooling smoothly to crimson ember as it spirals up!
        const heat: f32 = clamp01(1.0 - ember_age * 0.85);
        const flick: f32 = 0.75 + 0.25 * sinRad(t * 14.0 + h4 * 25.13);
        const e_lum: f32 = (2.6 + 6.8 * heat) * flick;
        col_r = 1.05 * e_lum;
        col_g = lerp(@as(f32, 0.06), @as(f32, 0.42), heat) * e_lum;
        col_b = lerp(@as(f32, 0.005), @as(f32, 0.045), heat) * e_lum;
        base_a = 0.96 * total_fade;
    } else {
        // Warm golden sunbeam / silver moonbeam dust motes softly twinkling in the breeze.
        const twinkle: f32 = 0.55 + 0.45 * sinRad(t * (2.1 + h3 * 1.8) + h4 * 12.566);
        const warm: f32 = lerp(@as(f32, 1.05), @as(f32, 1.75), sunset_a);
        const mote_l: f32 = (0.45 + 1.15 * fwd2) * (0.20 + 0.95 * day_b + 0.36 * moon_a) * warm;
        col_r = (sun_r * 0.96 + amb_r * 0.32) * mote_l;
        col_g = (sun_g * 0.86 + amb_g * 0.32) * mote_l;
        col_b = (sun_b * 0.66 + amb_b * 0.42) * mote_l;
        base_a = 0.62 * twinkle * total_fade;
    }

    return .{
        .position = mulMatPoint(io_in.u.view_proj, vec3(wx, wy, wz)),
        .uv_kind_seed = vec4(q_u, q_v, _f32(kind), h4),
        .color_alpha = vec4(@max(col_r, 0.0), @max(col_g, 0.0), @max(col_b, 0.0), clamp01(base_a)),
    };
}

comptime {
    _ = shader_externs.installSpirvEntry(shaderMain);
}
