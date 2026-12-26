//! examples/cubyz/shaders/flora_frond_vs.zig - zero-VBO 3D meadow grass, wildflowers & canopy boughs VS.
//!
//! Expands every flora clump instance into `36` opaque vertices (`12` triangles, ZERO fragment `discard`
//! so mobile/WebGPU hardware Early-Z runs at full speed):
//!   - `0` meadow grass: 4 curved 2-segment arched blades (`9` verts each) rooted on sunlit grass tops.
//!   - `1` wildflower: 3 arching grass stems (`6` verts each) + 3 cupped alpine blossom heads (`6` verts each).
//!   - `2..3` pine/spruce boughs: 6 fanned drooping 3D needle sprigs protruding off exposed conifer leaves.
//!   - `4..7` oak/birch/maple/berry clusters: 6 angled 3D diamond-oval leaf petals softening canopy cubes.

const zm = @import("zm");
const Vec = zm.Vec;
const Vec3 = zm.Vec3;
const _f32 = zm._f32;
const clamp01 = zm.clamp01;
const cosRad = zm.cosRad;
const lerp = zm.lerp;
const mulMatPoint = zm.mulMatPoint;
const sinRad = zm.sinRad;
const sqrt = zm.sqrt;
const vec3 = zm.vec3;
const vec4 = zm.vec4;
const wind_sway = @import("wind_sway.zig");
const film_look = @import("film_look.zig");
const shader_io = @import("flora_frond_vs_io.zig");
const shader_externs = @import("flora_frond_vs_externs");

pub const Io = shader_externs.IoT(shader_io.Ubo);
pub const Out = shader_externs.Out;

fn smoothstep(edge0: f32, edge1: f32, x: f32) f32 {
    const span: f32 = edge1 - edge0;
    const denom: f32 = if (@abs(span) < 1.0e-5) (if (span < 0.0) -1.0e-5 else 1.0e-5) else span;
    const t: f32 = clamp01((x - edge0) / denom);
    return t * t * (3.0 - 2.0 * t);
}

fn culledVertex() Out {
    return .{
        .position = vec4(0.0, 0.0, -2.0, 1.0),
        .albedo_ao = vec4(0.0, 0.0, 0.0, 1.0),
        .world_pos_sky = vec4(0.0, 0.0, 0.0, 1.0),
        .normal_tip = vec4(0.0, 0.0, 1.0, 0.0),
    };
}

/// Return linear RGB albedo matching `BlockTextureArray` in `renderer.zig` for species `0..7`.
fn speciesAlbedo(
    species: f32,
    seed: f32,
    tip_t: f32,
    is_blossom: bool,
) Vec3 {
    if (is_blossom) {
        if (species > 6.5) {
            // Glossy ruby wild berry on berry_bush.
            return vec3(0.74, 0.12, 0.18);
        }
        // Delicate botanical alpine wildflower palette: lupine lavender, buttercup gold, alpine rose, snow daisy.
        const shade: f32 = 0.82 + 0.24 * tip_t;
        if (seed < 0.28) {
            return vec3(0.56 * shade, 0.42 * shade, 0.88 * shade);
        }
        if (seed < 0.56) {
            return vec3(0.95 * shade, 0.80 * shade, 0.24 * shade);
        }
        if (seed < 0.78) {
            return vec3(0.90 * shade, 0.42 * shade, 0.34 * shade);
        }
        return vec3(0.95 * shade, 0.94 * shade, 0.88 * shade);
    }

    const var_s: f32 = 0.93 + 0.14 * seed;
    if (species < 1.5) {
        // Meadow grass & flower stems matching `grass_top` seamlessly at root (`0.94`), warming gently at sunlit tip.
        const lift: f32 = lerp(@as(f32, 0.94), @as(f32, 1.12), tip_t) * var_s;
        return vec3(
            0.466 * lift + 0.032 * tip_t,
            0.732 * lift + 0.026 * tip_t,
            0.333 * lift - 0.014 * tip_t,
        );
    }

    const k: f32 = lerp(@as(f32, 0.84), @as(f32, 1.04), tip_t) * var_s;
    if (species < 2.5) {
        // Pine needles matching `BlockTextureLayer.pine_needles`.
        return vec3(0.233 * k, 0.427 * k, 0.273 * k);
    }
    if (species < 3.5) {
        // Spruce needles matching `BlockTextureLayer.spruce_needles`.
        return vec3(0.118 * k, 0.304 * k, 0.188 * k);
    }
    if (species < 4.5) {
        // Oak leaves matching `BlockTextureLayer.oak_leaves`.
        return vec3(0.311 * k, 0.578 * k, 0.252 * k);
    }
    if (species < 5.5) {
        // Birch leaves matching `BlockTextureLayer.birch_leaves`.
        return vec3(0.437 * k, 0.641 * k, 0.251 * k);
    }
    if (species < 6.5) {
        // Autumn maple leaves: warm crimson, burnt orange, and amber gold.
        if (seed < 0.34) {
            return vec3(0.84 * k, 0.47 * k, 0.17 * k);
        }
        if (seed < 0.68) {
            return vec3(0.76 * k, 0.29 * k, 0.14 * k);
        }
        return vec3(0.58 * k, 0.18 * k, 0.13 * k);
    }
    // Berry bush foliage matching `BlockTextureLayer.berry_bush`.
    return vec3(0.180 * k, 0.404 * k, 0.173 * k);
}

pub fn shaderMain(io_in: Io) Out {
    const vi: u32 = io_in.vertex_index();
    const inst: u32 = io_in.instance_index();

    // Unconditional SSBO loads at top of shaderMain before any branch.
    const pos_scale: Vec = io_in.flora(inst * 2);
    const meta: Vec = io_in.flora(inst * 2 + 1);

    const bx: f32 = pos_scale[0];
    const by: f32 = pos_scale[1];
    const bz: f32 = pos_scale[2];
    const raw_scale: f32 = pos_scale[3];

    const species: f32 = meta[0];
    const base_yaw: f32 = meta[1];
    const sky_light: f32 = meta[2];
    const seed: f32 = meta[3];

    // Smooth distance shrink-out before culling (separate tighter horizon for grass vs. tree boughs).
    const dx_e: f32 = bx - io_in.u.camera_pos_time[0];
    const dy_e: f32 = by - io_in.u.camera_pos_time[1];
    const dist_xy: f32 = sqrt(dx_e * dx_e + dy_e * dy_e);
    const is_ground_flora: bool = species < 1.5;
    const f_start: f32 = if (is_ground_flora) io_in.u.fade_params[0] else io_in.u.fade_params[2];
    const f_end: f32 = if (is_ground_flora) io_in.u.fade_params[1] else io_in.u.fade_params[3];
    const keep: f32 = 1.0 - smoothstep(f_start, f_end, dist_xy);
    if (keep <= 0.005) {
        return culledVertex();
    }

    const scale: f32 = raw_scale * (0.25 + 0.75 * keep);
    const wind_x: f32 = io_in.u.wind_params[0];
    const wind_y: f32 = io_in.u.wind_params[1];
    const wind_ph: f32 = io_in.u.wind_params[2];
    const wind_amp: f32 = io_in.u.wind_params[3];

    // Evaluate smooth world-space wind gust at this clump (`64 m` periodic, origin-rebase invariant).
    const abs_x: f32 = bx + io_in.u.wind_origin[0];
    const abs_y: f32 = by + io_in.u.wind_origin[1];
    const gust: f32 = sinRad(abs_x * 0.392699 + abs_y * 0.294524 - wind_ph) +
        0.42 * sinRad(abs_x * 1.178097 - abs_y * 0.981748 - wind_ph * 2.1 + seed * 6.2831853);
    const sway_mag: f32 = (0.35 + 0.65 * gust) * (wind_amp * 2.1);

    var wx: f32 = bx;
    var wy: f32 = by;
    var wz: f32 = bz;
    var nx: f32 = 0.0;
    var ny: f32 = 0.0;
    var nz: f32 = 1.0;
    var tip_t: f32 = 0.0;
    var ao: f32 = 1.0;
    var is_blossom: bool = false;

    if (species < 0.5) {
        // Species 0: 4 curved 2-segment arched 3D meadow grass blades (`9` verts each = `36` verts).
        const blade: u32 = vi / 9;
        const lv: u32 = vi - blade * 9;
        const bf: f32 = _f32(blade);
        const yaw: f32 = base_yaw + bf * 1.5707963 + (seed - 0.5) * 0.72;
        const cy: f32 = cosRad(yaw);
        const sy: f32 = sinRad(yaw);
        // Side axis perpendicular to blade lean direction.
        const sx: f32 = -sy;
        const s_y: f32 = cy;

        const blade_h: f32 = (0.16 + 0.16 * @abs(sinRad(bf * 2.3 + seed * 11.0))) * scale;
        const blade_lean: f32 = (0.08 + 0.07 * @abs(cosRad(bf * 1.7 + seed * 7.0))) * scale;
        const base_r: f32 = (0.032 + 0.048 * @abs(sinRad(bf * 3.1 + seed * 5.0))) * scale;
        const root_x: f32 = bx + cy * base_r;
        const root_y: f32 = by + sy * base_r;

        // Vertex layout inside 9-vert arched blade:
        //   Lower quad (verts 0..5): t=0 (width w0) -> t=0.55 (width w1)
        //   Upper tip triangle (verts 6..8): t=0.55 (left, right) -> t=1.0 (pointed tip)
        var side_s: f32 = 0.0;
        var w_half: f32 = 0.0;
        if (lv == 0 or lv == 3) {
            tip_t = 0.0;
            side_s = -1.0;
            w_half = 0.020 * scale;
        } else if (lv == 1) {
            tip_t = 0.0;
            side_s = 1.0;
            w_half = 0.020 * scale;
        } else if (lv == 2 or lv == 4 or lv == 7) {
            tip_t = 0.55;
            side_s = 1.0;
            w_half = 0.012 * scale;
        } else if (lv == 5 or lv == 6) {
            tip_t = 0.55;
            side_s = -1.0;
            w_half = 0.012 * scale;
        } else {
            tip_t = 1.0;
            side_s = 0.0;
            w_half = 0.0;
        }

        const t2: f32 = tip_t * tip_t;
        const bend: f32 = blade_lean * t2;
        const w_bend: f32 = sway_mag * t2;
        wx = root_x + cy * bend + sx * (side_s * w_half) + wind_x * w_bend;
        wy = root_y + sy * bend + s_y * (side_s * w_half) + wind_y * w_bend;
        wz = bz + blade_h * tip_t - 0.020 * t2 * @abs(sway_mag);
        // Upward normal at root matches terrain grass top identically so blades melt out of the turf!
        nx = cy * (0.18 * tip_t);
        ny = sy * (0.18 * tip_t);
        nz = 1.0;
        ao = lerp(@as(f32, 0.90), @as(f32, 1.06), tip_t);
    } else if (species < 1.5) {
        // Species 1: 3 lush green meadow stems (verts 0..17) + 3 delicate diamond alpine flower rosettes (18..35).
        if (vi < 18) {
            const stem: u32 = vi / 6;
            const lv: u32 = vi - stem * 6;
            const sf: f32 = _f32(stem);
            const yaw: f32 = base_yaw + sf * 2.0943951 + (seed - 0.5) * 0.55;
            const cy: f32 = cosRad(yaw);
            const sy: f32 = sinRad(yaw);
            const sx: f32 = -sy;
            const s_y: f32 = cy;
            const stem_h: f32 = (0.20 + 0.11 * @abs(sinRad(sf * 2.7 + seed * 9.0))) * scale;
            const lean: f32 = (0.075 + 0.035 * sf) * scale;
            const root_x: f32 = bx + cy * 0.048 * scale;
            const root_y: f32 = by + sy * 0.048 * scale;

            var side_s: f32 = -1.0;
            var w_half: f32 = 0.013 * scale;
            if (lv == 1) {
                tip_t = 0.0;
                side_s = 1.0;
            } else if (lv == 2 or lv == 4) {
                tip_t = 1.0;
                side_s = 1.0;
                w_half = 0.005 * scale;
            } else if (lv == 5) {
                tip_t = 1.0;
                side_s = -1.0;
                w_half = 0.005 * scale;
            } else {
                tip_t = 0.0;
                side_s = -1.0;
            }
            const t2: f32 = tip_t * tip_t;
            wx = root_x + cy * (lean * t2) + sx * (side_s * w_half) + wind_x * (sway_mag * 1.1 * t2);
            wy = root_y + sy * (lean * t2) + s_y * (side_s * w_half) + wind_y * (sway_mag * 1.1 * t2);
            wz = bz + stem_h * tip_t;
            nx = cy * (0.16 * tip_t);
            ny = sy * (0.16 * tip_t);
            nz = 1.0;
            ao = lerp(@as(f32, 0.88), @as(f32, 1.04), tip_t);
        } else {
            is_blossom = true;
            const fl: u32 = (vi - 18) / 6;
            const lv: u32 = (vi - 18) - fl * 6;
            const sf: f32 = _f32(fl);
            const yaw: f32 = base_yaw + sf * 2.0943951 + (seed - 0.5) * 0.55;
            const cy: f32 = cosRad(yaw);
            const sy: f32 = sinRad(yaw);
            const sx: f32 = -sy;
            const s_y: f32 = cy;
            const stem_h: f32 = (0.20 + 0.11 * @abs(sinRad(sf * 2.7 + seed * 9.0))) * scale;
            const lean: f32 = (0.075 + 0.035 * sf) * scale;
            const top_x: f32 = bx + cy * (0.048 * scale + lean) + wind_x * (sway_mag * 1.1);
            const top_y: f32 = by + sy * (0.048 * scale + lean) + wind_y * (sway_mag * 1.1);
            const top_z: f32 = bz + stem_h;

            // Delicate upward-cupped diamond rosette (2 triangles = compact 4-petal alpine bloom, ~4 cm across).
            const p_rad: f32 = (0.033 + 0.013 * seed) * scale;
            const p_lift: f32 = (0.026 + 0.010 * seed) * scale;
            var u_f: f32 = 0.0;
            var v_f: f32 = 0.0;
            if (lv == 0 or lv == 3) {
                u_f = -1.0;
                v_f = 0.0;
                tip_t = 0.30;
            } else if (lv == 1) {
                u_f = 0.0;
                v_f = -1.0;
                tip_t = 0.72;
            } else if (lv == 2 or lv == 4) {
                u_f = 1.0;
                v_f = 0.0;
                tip_t = 1.0;
            } else {
                u_f = 0.0;
                v_f = 1.0;
                tip_t = 0.72;
            }
            // Gently tilt the blossom head outward and open toward the sky so it reads clearly from eye level.
            const tilt_z: f32 = u_f * (p_lift * 0.95) + (@abs(u_f) + @abs(v_f)) * (p_lift * 0.55);
            wx = top_x + cy * (u_f * p_rad) + sx * (v_f * p_rad);
            wy = top_y + sy * (u_f * p_rad) + s_y * (v_f * p_rad);
            wz = top_z + tilt_z;
            nx = cy * 0.20;
            ny = sy * 0.20;
            nz = 0.98;
            ao = 1.02;
        }
    } else {
        // Species 2..7: 6 layered 3D fanned canopy sprigs/leaf clusters (`6` verts = diamond quad each).
        const sprig: u32 = vi / 6;
        const lv: u32 = vi - sprig * 6;
        const sf: f32 = _f32(sprig);
        const is_conifer: bool = species < 3.5;

        // Fan 6 sprigs cleanly across a +-68 deg outward arc around the exposed leaf face direction `base_yaw`.
        const fan_t: f32 = (sf / 5.0) * 2.0 - 1.0; // [-1, +1]
        const yaw: f32 = base_yaw + fan_t * 1.18 + (seed - 0.5) * 0.42;
        const cy: f32 = cosRad(yaw);
        const sy: f32 = sinRad(yaw);
        const rx: f32 = -sy;
        const ry: f32 = cy;

        // Drooping conifer evergreen boughs vs. billowy angled broadleaf clusters.
        const droop_z: f32 = if (is_conifer)
            -0.22 - 0.16 * @abs(fan_t) + 0.09 * sinRad(sf * 2.5 + seed * 9.0)
        else
            0.14 * sinRad(sf * 2.1 + seed * 11.0);
        const len_var: f32 = 0.84 + 0.34 * @abs(cosRad(sf * 1.9 + seed * 7.0));
        const base_reach: f32 = if (is_conifer) 0.44 else 0.34;
        const base_half_w: f32 = if (is_conifer) 0.145 else 0.165;
        const roll_sign: f32 = if ((sprig & 1) == 0) 0.056 else -0.056;
        const reach_len: f32 = base_reach * scale * len_var;
        const half_w: f32 = base_half_w * scale;
        const z_tier: f32 = ((sf - 2.5) / 5.0) * 0.25 * scale;
        const roll_z: f32 = roll_sign * scale;

        // Diamond 2-triangle frond: inner anchor (-0.06 m inside block) -> left/right mid wings -> pointed outer tip.
        var along_f: f32 = 0.0;
        var side_f: f32 = 0.0;
        if (lv == 0 or lv == 3) {
            along_f = -0.16;
            side_f = 0.0;
            tip_t = 0.0;
        } else if (lv == 1) {
            along_f = 0.40;
            side_f = -1.0;
            tip_t = 0.48;
        } else if (lv == 2 or lv == 4) {
            along_f = 1.0;
            side_f = 0.0;
            tip_t = 1.0;
        } else {
            along_f = 0.40;
            side_f = 1.0;
            tip_t = 0.48;
        }

        const raw_x: f32 = bx + cy * (along_f * reach_len) + rx * (side_f * half_w);
        const raw_y: f32 = by + sy * (along_f * reach_len) + ry * (side_f * half_w);
        const raw_z: f32 = bz + z_tier + along_f * droop_z * scale + side_f * roll_z;

        // Displace identically with Wave 2 `wind_sway` so fronds stay glued to swaying canopy cubes!
        const swayed: Vec3 = wind_sway.displace(
            vec3(raw_x, raw_y, raw_z),
            io_in.u.wind_origin,
            io_in.u.wind_params,
            wind_sway.flag_mask,
            1.0,
        );
        wx = swayed[0] + wind_x * (sway_mag * 0.35 * tip_t);
        wy = swayed[1] + wind_y * (sway_mag * 0.35 * tip_t);
        wz = swayed[2];

        const n_inv: f32 = 1.0 / sqrt(cy * cy + sy * sy + 0.56);
        nx = cy * n_inv;
        ny = sy * n_inv;
        nz = 0.75 * n_inv;
        // Root AO `0.84` matches voxel `face_shade = 0.84` so shaded boughs stay grounded with their tree.
        ao = lerp(@as(f32, 0.84), @as(f32, 1.00), tip_t);
        if (species > 6.5 and sprig == 5) {
            is_blossom = true;
        }
    }

    const col: Vec3 = film_look.srgbToLinear3(speciesAlbedo(species, seed, tip_t, is_blossom));
    // Negative AO sign tells `flora_frond_fs.zig` to keep vivid wildflower/berry hues un-shifted by `growth_tone`.
    const signed_ao: f32 = if (is_blossom) -ao else ao;

    return .{
        .position = mulMatPoint(io_in.u.view_proj, vec3(wx, wy, wz)),
        .albedo_ao = vec4(col[0], col[1], col[2], signed_ao),
        .world_pos_sky = vec4(wx, wy, wz, sky_light),
        .normal_tip = vec4(nx, ny, nz, tip_t),
    };
}

comptime {
    _ = shader_externs.installSpirvEntry(shaderMain);
}
