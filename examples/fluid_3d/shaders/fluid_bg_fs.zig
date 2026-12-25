//! fluid_bg_fs - fullscreen 3D environment shader for `fluid_3d`: renders the sunlit studio and glass tank in box
//! scenarios, sphere-traces the live GPU 3D voxel SDF canyon in river rapids mode, and analytically ray-traces the
//! GPU-resident 3D wooden log raft with zero CPU readback.
const zm = @import("zm");
const _f32 = zm._f32;
const Vec = zm.Vec;
const Vec2 = zm.Vec2;
const clamp = zm.clamp;
const clamp01 = zm.clamp01;
const dot3 = zm.dot3;
const hash32 = zm.hash32;
const length3 = zm.length3;
const pow = zm.pow;
const smoothStep = zm.smoothStep;
const splat = zm.splat;
const shader_io = @import("fluid_bg_fs_io.zig");
const shader_externs = @import("fluid_bg_fs_externs");
const math = @import("fluid_shader_math.zig");

pub const Io = shader_externs.IoT(shader_io.Ubo);
pub const Out = shader_externs.Out;

const SceneHit = struct {
    color: Vec,
    t: f32,
};

const RaftHit = struct {
    t: f32 = 1e9,
    normal: Vec = .{ 0, 1, 0, 0 },
    color: Vec = .{ 0.5, 0.3, 0.15, 0 },
    gloss: f32 = 0.25,
};

fn mixVec(a: Vec, b: Vec, t: f32) Vec {
    return a * splat(1.0 - t) + b * splat(t);
}

/// Evaluate the backdrop sky gradient (alpine gorge for river rapids, dark studio for tank, cosmos for zero-G).
fn shadeSky(io_in: Io, ray_dir: Vec) Vec {
    const up_t: f32 = clamp01(ray_dir[1] * 0.5 + 0.5);
    const sun_dot: f32 = clamp01(dot3(ray_dir, io_in.u.sun));
    if (io_in.u.is_zero_g != 0) {
        const zenith: Vec = .{ 0.005, 0.010, 0.026, 0 };
        const horizon: Vec = .{ 0.018, 0.036, 0.075, 0 };
        var sky: Vec = mixVec(horizon, zenith, clamp01(@abs(ray_dir[1]) * 1.4));
        // Pinpoint circular stars via fractional distance inside 3D sky cells (no blocky squares).
        const cell_p: Vec = (ray_dir + splat(2.0)) * splat(68.0);
        const fx: f32 = cell_p[0] - @floor(cell_p[0]) - 0.5;
        const fy: f32 = cell_p[1] - @floor(cell_p[1]) - 0.5;
        const fz: f32 = cell_p[2] - @floor(cell_p[2]) - 0.5;
        const sx: u32 = @floor(cell_p[0]);
        const sy: u32 = @floor(cell_p[1]);
        const sz: u32 = @floor(cell_p[2]);
        const star_h: u32 = hash32((sx *% 73856093) ^ (sy *% 19349663) ^ (sz *% 83492791));
        if ((star_h & 63) < 3) {
            const dist2: f32 = fx * fx + fy * fy + fz * fz;
            const pin: f32 = 1.0 - smoothStep(0.004, 0.028, dist2);
            const bright: f32 = (0.5 + 1.4 * _f32((star_h >> 8) & 255) / 255.0) * pin;
            sky += .{ bright * 0.85, bright * 0.93, bright, 0 };
        }
        sky += Vec{ 0.35, 0.55, 0.95, 0 } * splat(pow(sun_dot, 48.0) * 0.8);
        return sky;
    }
    if (io_in.u.has_voxels != 0) {
        const horizon: Vec = .{ 0.64, 0.72, 0.78, 0 };
        const mid_sky: Vec = .{ 0.24, 0.52, 0.84, 0 };
        const zenith: Vec = .{ 0.09, 0.26, 0.58, 0 };
        const lower: Vec = mixVec(horizon, mid_sky, smoothStep(0.42, 0.68, up_t));
        var sky: Vec = mixVec(lower, zenith, smoothStep(0.62, 0.96, up_t));
        // Rich deep alpine valley slate-blue below the horizon so the sunlit canyon diorama stands out.
        const valley: Vec = .{ 0.14, 0.22, 0.32, 0 };
        sky = mixVec(valley, sky, smoothStep(0.18, 0.48, up_t));
        // Warm solar halo and crisp sun disk.
        sky += Vec{ 1.10, 0.86, 0.52, 0 } * splat(pow(sun_dot, 16.0) * 0.42);
        sky += Vec{ 2.20, 1.95, 1.50, 0 } * splat(pow(sun_dot, 220.0) * 1.4);
        return sky;
    }
    // Studio cyclorama for box scenarios: dark slate-navy so translucent water and caustics pop.
    const floor_tone: Vec = .{ 0.032, 0.044, 0.068, 0 };
    const mid_tone: Vec = .{ 0.065, 0.095, 0.145, 0 };
    const top_tone: Vec = .{ 0.018, 0.030, 0.056, 0 };
    const band: Vec = mixVec(floor_tone, mid_tone, smoothStep(0.30, 0.54, up_t));
    var sky: Vec = mixVec(band, top_tone, smoothStep(0.54, 0.94, up_t));
    sky += Vec{ 0.30, 0.46, 0.68, 0 } * splat(pow(sun_dot, 24.0) * 0.32);
    return sky;
}

/// Edge highlight mask for a point `p` on an axis-aligned box `[box_min, box_max]`.
fn boxEdgeGlow(
    p: Vec,
    box_min: Vec,
    box_max: Vec,
    thickness: f32,
) f32 {
    const dx: f32 = @min(p[0] - box_min[0], box_max[0] - p[0]);
    const dy: f32 = @min(p[1] - box_min[1], box_max[1] - p[1]);
    const dz: f32 = @min(p[2] - box_min[2], box_max[2] - p[2]);
    // Distance to the nearest of the 12 edges = second smallest of (dx, dy, dz).
    const lo_xy: f32 = @min(dx, dy);
    const hi_xy: f32 = @max(dx, dy);
    const hi_z: f32 = @min(hi_xy, dz);
    const m0: f32 = @max(lo_xy, hi_z);
    return 1.0 - smoothStep(thickness * 0.35, thickness, m0);
}

/// Analytical studio floor + back glass tank walls for closed-box scenarios.
fn shadeTankScene(
    io_in: Io,
    ray_origin: Vec,
    ray_dir: Vec,
    sky: Vec,
) SceneHit {
    var color: Vec = sky;
    var best_t: f32 = 1e9;
    const box_min: Vec = math.only3(io_in.u.origin);
    const box_max: Vec = box_min + math.only3(io_in.u.box);
    const center: Vec = (box_min + box_max) * splat(0.5);

    // Subtle reflective studio floor plane just beneath the glass tank (disabled in zero-G).
    if (io_in.u.is_zero_g == 0 and ray_dir[1] < -1e-4) {
        const floor_y: f32 = box_min[1] - 0.04;
        const t_floor: f32 = (floor_y - ray_origin[1]) / ray_dir[1];
        if (t_floor > 0.0 and t_floor < 140.0) {
            const hp: Vec = ray_origin + ray_dir * splat(t_floor);
            const rel_x: f32 = hp[0] - center[0];
            const rel_z: f32 = hp[2] - center[2];
            const rad: f32 = @sqrt(rel_x * rel_x + rel_z * rel_z);
            const fade: f32 = 1.0 - smoothStep(14.0, 62.0, rad);
            const gx: f32 = @abs(@mod(hp[0] + 1000.0, 2.0) - 1.0);
            const gz: f32 = @abs(@mod(hp[2] + 1000.0, 2.0) - 1.0);
            const grid_line: f32 = 1.0 - smoothStep(0.93, 0.99, @max(gx, gz));
            const base_floor: Vec = .{ 0.026, 0.038, 0.058, 0 };
            const grid_tint: Vec = .{ 0.055, 0.088, 0.128, 0 };
            const tile: Vec = mixVec(grid_tint, base_floor, grid_line);
            // Soft cyan bounce pool under the glass tank.
            const pool: f32 = 1.0 - smoothStep(0.0, io_in.u.box[0] * 0.85, rad);
            const lit_floor: Vec = tile + Vec{ 0.015, 0.055, 0.095, 0 } * splat(pool);
            color = mixVec(sky, lit_floor, fade);
            best_t = t_floor;
        }
    }

    // Analytical ray-AABB intersection with the 3D glass aquarium tank.
    const hit: Vec2 = math.rayBox(ray_origin, ray_dir, box_min, box_max);
    if (hit[0] <= hit[1] and hit[1] > 0.0) {
        const t_back: f32 = hit[1];
        const bp: Vec = ray_origin + ray_dir * splat(t_back);
        const bn: Vec = math.boxFaceNormal(bp, box_min, box_max);
        const is_floor: bool = bn[1] < -0.5;
        if (is_floor and io_in.u.is_zero_g == 0) {
            const gx: f32 = @abs(@mod(bp[0] - box_min[0], 1.0) - 0.5);
            const gz: f32 = @abs(@mod(bp[2] - box_min[2], 1.0) - 0.5);
            const line: f32 = smoothStep(0.45, 0.495, @max(gx, gz));
            const slate: Vec = .{ 0.045, 0.072, 0.110, 0 };
            const grid_col: Vec = .{ 0.11, 0.21, 0.30, 0 };
            const caustic: f32 = 0.5 + 0.5 * @sin(bp[0] * 0.9 + io_in.u.time_phase) *
                @cos(bp[2] * 0.9 - io_in.u.time_phase * 0.7);
            var tank_floor: Vec = mixVec(slate, grid_col, line * 0.55);
            tank_floor += Vec{ 0.015, 0.050, 0.075, 0 } * splat(caustic * 0.65);
            color = tank_floor;
            best_t = t_back;
        } else {
            // Cool translucent back glass pane tint.
            const view_cos: f32 = @abs(dot3(bn, ray_dir));
            const glass_alpha: f32 = 0.10 + 0.18 * (1.0 - view_cos) * (1.0 - view_cos);
            const glass_col: Vec = .{ 0.16, 0.30, 0.44, 0 };
            color = mixVec(color, glass_col, glass_alpha);
            best_t = @min(best_t, t_back);
        }
        // Crisp frosted rim along back box edges.
        const back_edge: f32 = boxEdgeGlow(bp, box_min, box_max, 0.16);
        color += Vec{ 0.28, 0.52, 0.72, 0 } * splat(back_edge * 0.65);

        // Faint rim along front glass box edges so the 3D volume reads cleanly from every orbit angle.
        if (hit[0] > 0.0) {
            const fp: Vec = ray_origin + ray_dir * splat(hit[0]);
            const front_edge: f32 = boxEdgeGlow(fp, box_min, box_max, 0.14);
            color += Vec{ 0.36, 0.66, 0.88, 0 } * splat(front_edge * 0.55);
        }
    }
    return .{ .color = color, .t = best_t };
}

/// Sphere-trace the live GPU 3D voxel SDF canyon (`places[voxel_base_word..]`) for Outfirst Trails river rapids.
fn shadeVoxelCanyon(
    io_in: Io,
    ray_origin: Vec,
    ray_dir: Vec,
    sky: Vec,
) SceneHit {
    const box_min: Vec = math.only3(io_in.u.origin);
    const box_max: Vec = box_min + math.only3(io_in.u.box);
    const hit: Vec2 = math.rayBox(ray_origin, ray_dir, box_min, box_max);
    if (hit[0] > hit[1] or hit[1] <= 0.0) {
        return .{ .color = sky, .t = 1e9 };
    }

    const vox: f32 = io_in.u.voxel_size;
    var t: f32 = @max(hit[0], 0.0) + 0.02;
    const t_end: f32 = hit[1] - 0.01;
    var hit_rock: bool = false;
    var hit_cutaway: bool = false;

    // Check if the ray enters directly into solid canyon rock at the moving-box cutaway face.
    if (hit[0] > 0.0) {
        const entry_pos: Vec = ray_origin + ray_dir * splat(t);
        const entry_d: f32 = math.sampleVoxelWorld(io_in, entry_pos, box_min, vox)[3];
        if (entry_d <= 0.02) {
            hit_rock = true;
            hit_cutaway = true;
        }
    }

    // Coarse-to-fine exact EDT sphere trace: 1-read jumps far away, 8-read trilinear near the surface.
    if (!hit_rock) {
        var step_i: u32 = 0;
        while (step_i < 40 and t < t_end) : (step_i += 1) {
            const p: Vec = ray_origin + ray_dir * splat(t);
            const coarse_d: f32 = math.readVoxelWorld(io_in, p, box_min, vox);
            if (coarse_d > vox * 1.15) {
                t += @max(coarse_d - vox * 0.55, vox * 0.35);
            } else {
                const fine_d: f32 = math.sampleVoxelWorld(io_in, p, box_min, vox)[3];
                if (fine_d <= 0.03) {
                    hit_rock = true;
                    break;
                }
                t += @max(fine_d * 0.88, vox * 0.10);
            }
        }
    }

    var color: Vec = sky;
    var best_t: f32 = 1e9;
    if (hit_rock) {
        best_t = t;
        const hp: Vec = ray_origin + ray_dir * splat(t);
        const samp: Vec = math.sampleVoxelWorld(io_in, hp, box_min, vox);
        const normal: Vec = if (hit_cutaway)
            math.boxFaceNormal(hp, box_min, box_max)
        else
            math.only3(samp);

        // Subtle voxel block seam and strata modulation so it reads as stylized Outfirst Trails voxel terrain.
        const vx: u32 = @floor(@abs(hp[0] / vox) + 500.0);
        const vy: u32 = @floor(@abs(hp[1] / vox) + 500.0);
        const vz: u32 = @floor(@abs(hp[2] / vox) + 500.0);
        const block_h: u32 = hash32((vx *% 73856093) ^ (vy *% 19349663) ^ (vz *% 83492791));
        const block_var: f32 = _f32(block_h & 255) / 255.0;
        const rel_y: f32 = hp[1] - box_min[1];
        const strata: f32 = 0.5 + 0.5 * @sin(hp[1] * 2.4 + hp[0] * 0.18);

        // Biome palette: dark wet river basalt -> warm sandstone cliffs -> alpine pine moss on canyon tops.
        const wet_slate: Vec = .{ 0.14, 0.16, 0.19, 0 };
        const sandstone: Vec = mixVec(
            .{ 0.46, 0.33, 0.23, 0 },
            .{ 0.62, 0.46, 0.30, 0 },
            strata * 0.6 + block_var * 0.4,
        );
        const moss: Vec = mixVec(.{ 0.18, 0.36, 0.14, 0 }, .{ 0.28, 0.48, 0.19, 0 }, block_var);
        const dry_t: f32 = smoothStep(2.2, 5.2, rel_y);
        const moss_t: f32 = smoothStep(0.55, 0.82, normal[1]) * smoothStep(4.0, 6.8, rel_y);
        var albedo: Vec = mixVec(wet_slate, sandstone, dry_t);
        albedo = mixVec(albedo, moss, moss_t);
        if (hit_cutaway) {
            albedo = mixVec(albedo, .{ 0.24, 0.20, 0.18, 0 }, 0.45);
        }

        // Instant 1-tap SDF ambient occlusion + soft sun shadow.
        const ao_d: f32 = math.sampleVoxelWorld(io_in, hp + normal * splat(vox * 1.1), box_min, vox)[3];
        const ao: f32 = clamp(ao_d / (vox * 1.1), 0.25, 1.0);
        const sh_d: f32 = math.sampleVoxelWorld(io_in, hp + io_in.u.sun * splat(vox * 2.2), box_min, vox)[3];
        const shadow: f32 = clamp(sh_d / (vox * 1.4), 0.28, 1.0);

        const ndotl: f32 = clamp01(dot3(normal, io_in.u.sun));
        const hemi: f32 = 0.5 + 0.5 * normal[1];
        const direct: Vec = Vec{ 1.25, 1.12, 0.94, 0 } * splat(ndotl * shadow);
        const ambient: Vec = mixVec(.{ 0.14, 0.18, 0.22, 0 }, .{ 0.24, 0.36, 0.54, 0 }, hemi) * splat(ao);
        color = albedo * (direct + ambient);

        // Wet specular sheen on low river rocks and boulders.
        const wet_fac: f32 = (1.0 - dry_t) * (if (hit_cutaway) @as(f32, 0.0) else @as(f32, 1.0));
        if (wet_fac > 0.01) {
            const half_v: Vec = io_in.u.sun - ray_dir;
            const half_len: f32 = @max(length3(half_v), 1e-4);
            const spec: f32 = pow(clamp01(dot3(normal, half_v * splat(1.0 / half_len))), 32.0);
            color += Vec{ 0.85, 0.92, 1.0, 0 } * splat(spec * wet_fac * 0.55 * shadow);
        }

        // Subtle alpine distance mist toward the back of the moving box.
        const fog_t: f32 = smoothStep(26.0, 68.0, t);
        color = mixVec(color, .{ 0.52, 0.62, 0.72, 0 }, fog_t * 0.45);
    }

    // Subtle moving-box frame lines on entry face so the player sees the sliding local simulation window.
    if (hit[0] > 0.0) {
        const fp: Vec = ray_origin + ray_dir * splat(hit[0]);
        const edge: f32 = boxEdgeGlow(fp, box_min, box_max, 0.15);
        color += Vec{ 0.35, 0.72, 0.88, 0 } * splat(edge * 0.30);
    }
    return .{ .color = color, .t = best_t };
}

/// Analytical 3D wooden log raft ray-traced from GPU-resident pose `raft_pos`, `raft_quat`, `raft_ang`.
fn intersectRaft(
    io_in: Io,
    ray_origin: Vec,
    ray_dir: Vec,
    max_t: f32,
    raft_pos: Vec,
    raft_quat: Vec,
    raft_ang: Vec,
) RaftHit {
    var best: RaftHit = .{ .t = max_t };
    const local_o: Vec = math.quatInvRotate(raft_quat, ray_origin - raft_pos);
    const local_d: Vec = math.quatInvRotate(raft_quat, ray_dir);

    // Coarse bounding reject (skips 96%+ of pixels immediately).
    const bound_min: Vec = .{ -2.15, -0.60, -1.95, 0 };
    const bound_max: Vec = .{ 2.15, 2.15, 1.95, 0 };
    const bhit: Vec2 = math.rayBox(local_o, local_d, bound_min, bound_max);
    if (bhit[0] > bhit[1] or bhit[1] < 0.0 or bhit[0] >= max_t) {
        return best;
    }

    // 1) Five parallel round cedar hull logs along local X (`z = -0.84 .. +0.84`).
    const log_z: [5]f32 = .{ -0.84, -0.42, 0.0, 0.42, 0.84 };
    const log_len: [5]f32 = .{ 1.50, 1.60, 1.72, 1.60, 1.50 };
    for (0..5) |i| {
        const cz: f32 = log_z[i];
        const half_l: f32 = log_len[i];
        const t_log: f32 = math.rayLogX(local_o, local_d, half_l, 0.0, cz, 0.22);
        if (t_log > 0.0 and t_log < best.t) {
            const hp: Vec = local_o + local_d * splat(t_log);
            const grain: f32 = 0.5 + 0.5 * @sin(hp[0] * 5.8 + _f32(i) * 1.9);
            const is_cut_end: bool = @abs(hp[0]) >= half_l - 0.025;
            best.t = t_log;
            best.normal = math.logNormalX(hp, half_l, 0.0, cz);
            best.color = if (is_cut_end)
                .{ 0.78, 0.56, 0.32, 0 }
            else
                mixVec(.{ 0.42, 0.23, 0.10, 0 }, .{ 0.60, 0.36, 0.17, 0 }, grain);
            best.gloss = 0.32;
        }
    }

    // 2) Two transverse lashed deck crossbeams at X = -0.95 and +0.95.
    const beam_x: [2]f32 = .{ -0.95, 0.95 };
    for (beam_x) |bx| {
        const c: Vec = .{ bx, 0.24, 0.0, 0 };
        const h: Vec = .{ 0.15, 0.10, 1.08, 0 };
        const t_beam: f32 = math.rayLocalBox(local_o, local_d, c, h);
        if (t_beam > 0.0 and t_beam < best.t) {
            const hp: Vec = local_o + local_d * splat(t_beam);
            const rope_band: f32 = @abs(@mod(hp[2] + 2.1, 0.42) - 0.21);
            const is_rope: bool = rope_band > 0.155;
            best.t = t_beam;
            best.normal = math.boxFaceNormal(hp, c - h, c + h);
            best.color = if (is_rope) .{ 0.84, 0.72, 0.46, 0 } else .{ 0.52, 0.31, 0.15, 0 };
            best.gloss = 0.18;
        }
    }

    // 3) Expedition supply crate & bench near stern (`x = -0.40`).
    const crate_c: Vec = .{ -0.40, 0.46, 0.0, 0 };
    const crate_h: Vec = .{ 0.44, 0.24, 0.52, 0 };
    const t_crate: f32 = math.rayLocalBox(local_o, local_d, crate_c, crate_h);
    if (t_crate > 0.0 and t_crate < best.t) {
        const hp: Vec = local_o + local_d * splat(t_crate);
        best.t = t_crate;
        best.normal = math.boxFaceNormal(hp, crate_c - crate_h, crate_c + crate_h);
        best.color = .{ 0.70, 0.48, 0.24, 0 };
        best.gloss = 0.24;
    }

    // 4) Tall wooden bow mast + fluttering bright coral-red expedition pennant (readable at phone scale).
    const mast_c: Vec = .{ 0.95, 1.02, 0.0, 0 };
    const mast_h: Vec = .{ 0.06, 0.78, 0.06, 0 };
    const t_mast: f32 = math.rayLocalBox(local_o, local_d, mast_c, mast_h);
    if (t_mast > 0.0 and t_mast < best.t) {
        const hp: Vec = local_o + local_d * splat(t_mast);
        best.t = t_mast;
        best.normal = math.boxFaceNormal(hp, mast_c - mast_h, mast_c + mast_h);
        best.color = .{ 0.74, 0.58, 0.36, 0 };
        best.gloss = 0.20;
    }
    const flutter: f32 = 0.09 * @sin(io_in.u.time_phase * 4.5);
    const flag_c: Vec = .{ 0.45, 1.54, flutter, 0 };
    const flag_h: Vec = .{ 0.48, 0.24, 0.04, 0 };
    const t_flag: f32 = math.rayLocalBox(local_o, local_d, flag_c, flag_h);
    if (t_flag > 0.0 and t_flag < best.t) {
        const hp: Vec = local_o + local_d * splat(t_flag);
        const stripe: bool = @abs(hp[1] - 1.54) < 0.055;
        best.t = t_flag;
        best.normal = math.boxFaceNormal(hp, flag_c - flag_h, flag_c + flag_h);
        best.color = if (stripe) .{ 1.0, 0.96, 0.86, 0 } else .{ 0.98, 0.24, 0.14, 0 };
        best.gloss = 0.14;
    }

    // 5) Animated side rowing oar dipping rhythmically with `raft_ang[3]` paddle stroke phase.
    const oar_side: f32 = if (io_in.u.paddle_turn < -0.15) -1.0 else 1.0;
    const stroke: f32 = @sin(raft_ang[3] * 1.4);
    const oar_c: Vec = .{ 0.18 + stroke * 0.28, 0.18 - @abs(stroke) * 0.14, oar_side * 1.28, 0 };
    const oar_h: Vec = .{ 0.36, 0.06, 0.38, 0 };
    const t_oar: f32 = math.rayLocalBox(local_o, local_d, oar_c, oar_h);
    if (t_oar > 0.0 and t_oar < best.t) {
        const hp: Vec = local_o + local_d * splat(t_oar);
        best.t = t_oar;
        best.normal = math.boxFaceNormal(hp, oar_c - oar_h, oar_c + oar_h);
        best.color = .{ 0.86, 0.64, 0.32, 0 };
        best.gloss = 0.35;
    }

    if (best.t < max_t) {
        best.normal = math.quatRotate(raft_quat, best.normal);
    }
    return best;
}

pub fn shaderMain(io_in: Io) Out {
    const ndc: Vec2 = io_in.ndc;
    const ray_origin: Vec = math.only3(io_in.u.eye);
    const unnorm_dir: Vec = math.only3(io_in.u.right) * splat(ndc[0] / io_in.u.zoom[0]) +
        math.only3(io_in.u.up) * splat(ndc[1] / io_in.u.zoom[1]) -
        math.only3(io_in.u.toward_eye);
    const ray_dir: Vec = unnorm_dir * splat(1.0 / @max(length3(unnorm_dir), 1e-6));
    const raft_pos: Vec = math.only3(io_in.bodies(math.raft_slot));
    const raft_quat: Vec = io_in.bodies(math.raft_slot + 2);
    const raft_ang: Vec = io_in.bodies(math.raft_slot + 3);

    const sky: Vec = shadeSky(io_in, ray_dir);
    const bg: SceneHit = if (io_in.u.has_voxels != 0)
        shadeVoxelCanyon(io_in, ray_origin, ray_dir, sky)
    else
        shadeTankScene(io_in, ray_origin, ray_dir, sky);
    var color: Vec = bg.color;

    if (io_in.u.has_raft != 0) {
        const raft: RaftHit = intersectRaft(io_in, ray_origin, ray_dir, bg.t, raft_pos, raft_quat, raft_ang);
        if (raft.t < bg.t) {
            const ndotl: f32 = clamp01(dot3(raft.normal, io_in.u.sun));
            const hemi: f32 = 0.5 + 0.5 * raft.normal[1];
            const direct: Vec = Vec{ 1.30, 1.18, 0.98, 0 } * splat(ndotl);
            const ambient: Vec = mixVec(.{ 0.14, 0.22, 0.28, 0 }, .{ 0.28, 0.42, 0.62, 0 }, hemi);
            const half_v: Vec = io_in.u.sun - ray_dir;
            const half_len: f32 = @max(length3(half_v), 1e-4);
            const spec: f32 = pow(clamp01(dot3(raft.normal, half_v * splat(1.0 / half_len))), 28.0);
            color = raft.color * (direct + ambient) + Vec{ 0.9, 0.95, 1.0, 0 } * splat(spec * raft.gloss);
        }
    }

    // Subtle 3D glowing glass orb when the user actively stirs (pushes/pulls) the fluid.
    const force_mag: f32 = @abs(io_in.u.pointer[3]);
    if (force_mag > 1e-3) {
        const to_ptr: Vec = math.only3(io_in.u.pointer) - ray_origin;
        const proj: f32 = dot3(to_ptr, ray_dir);
        if (proj > 0.0) {
            const perp: Vec = to_ptr - ray_dir * splat(proj);
            const d: f32 = length3(perp);
            const ring: f32 = 1.0 - smoothStep(0.0, 0.35, @abs(d - 2.3));
            const glow_col: Vec = if (io_in.u.pointer[3] > 0.0)
                .{ 0.25, 0.85, 1.0, 0 }
            else
                .{ 1.0, 0.42, 0.20, 0 };
            color += glow_col * splat(ring * 0.45);
        }
    }

    var out: Out = undefined;
    out.final_color = .{ color[0], color[1], color[2], 1.0 };
    return out;
}

comptime {
    _ = shader_externs.installSpirvEntry(shaderMain);
}
