//! examples/cubyz/shaders/hiker_outline_fs.zig - see-through dark-ink + thin-light-rim hiker contour.
//!
//! Reads the two-channel `hiker_mask_rt` (`G` = whole body union, `R` = terrain-visible body) using
//! two concentric 8-tap rings in uniform control flow (WebGPU-valid `textureSample`) and draws:
//!   - an inward dark-ink contour (~1.7 pt) on visible body pixels bordering the outer silhouette (`G == 0`),
//!     leaving the torso interior completely transparent around the centered reticle and never drawing a seam
//!     between overlapping limbs or along a foreground tree trunk (`G` stays 1 across the trunk);
//!   - a thin light exterior rim (~1.05 pt) just outside visible silhouette edges (`G == 0`, neighbor `R == 1`)
//!     so the hiker reads cleanly in deep pine shadows and night light as well as bright sky and snow.

const zm = @import("zm");
const Vec = zm.Vec;
const Vec2 = zm.Vec2;
const clamp01 = zm.clamp01;
const vec2 = zm.vec2;
const vec4 = zm.vec4;
const shader_io = @import("hiker_outline_fs_io.zig");
const shader_externs = @import("hiker_outline_fs_externs");

pub const Io = shader_externs.IoT(shader_io.Ubo);
pub const Out = shader_externs.Out;

/// `1 / sqrt(2)` so the four diagonal taps sit on the exact Euclidean radius as the four cardinal taps.
const diag_unit: f32 = 0.70710678;
/// Shared near ring as a fraction of `stroke_px` (~1.05 pt): drives both the dark-ink core and the thin light rim.
const near_ring_share: f32 = 0.62;
/// Outer dark-ink ring as a fraction of `stroke_px` (~1.70 pt): drives the anti-aliased inner ink edge.
const far_ring_share: f32 = 1.00;
/// Mask threshold separating inside (`1.0`) from outside (`0.0`) at the center pixel.
const mask_threshold: f32 = 0.50;
/// Anti-aliasing smoothstep ramp over the 8-tap average outside/visible fraction.
const aa_ramp_low: f32 = 0.04;
const aa_ramp_high: f32 = 0.42;
/// Weight split between peak 8-tap hit and soft 8-tap coverage on the thin light exterior rim.
const rim_peak_weight: f32 = 0.45;
const rim_soft_weight: f32 = 0.55;

fn smoothRamp(edge0: f32, edge1: f32, x: f32) f32 {
    const t: f32 = clamp01((x - edge0) / (edge1 - edge0));
    return t * t * (3.0 - 2.0 * t);
}

pub fn shaderMain(io_in: Io) Out {
    var out: Out = undefined;

    const uv: Vec2 = io_in.v_uv;
    const dx: f32 = io_in.u.texel_params[0];
    const dy: f32 = io_in.u.texel_params[1];
    const outline_alpha: f32 = io_in.u.texel_params[2];
    const stroke_px: f32 = io_in.u.texel_params[3];

    // All 17 texture samples run in uniform control flow so WGSL `textureSample` validation passes everywhere.
    const center: Vec = io_in.mask(uv);

    const nx: f32 = dx * stroke_px * near_ring_share;
    const ny: f32 = dy * stroke_px * near_ring_share;
    const dnx: f32 = nx * diag_unit;
    const dny: f32 = ny * diag_unit;

    const n0: Vec = io_in.mask(vec2(uv[0] + nx, uv[1]));
    const n1: Vec = io_in.mask(vec2(uv[0] - nx, uv[1]));
    const n2: Vec = io_in.mask(vec2(uv[0], uv[1] + ny));
    const n3: Vec = io_in.mask(vec2(uv[0], uv[1] - ny));
    const n4: Vec = io_in.mask(vec2(uv[0] + dnx, uv[1] + dny));
    const n5: Vec = io_in.mask(vec2(uv[0] - dnx, uv[1] + dny));
    const n6: Vec = io_in.mask(vec2(uv[0] + dnx, uv[1] - dny));
    const n7: Vec = io_in.mask(vec2(uv[0] - dnx, uv[1] - dny));

    const fx: f32 = dx * stroke_px * far_ring_share;
    const fy: f32 = dy * stroke_px * far_ring_share;
    const dfx: f32 = fx * diag_unit;
    const dfy: f32 = fy * diag_unit;

    const f0: f32 = 1.0 - io_in.mask(vec2(uv[0] + fx, uv[1]))[1];
    const f1: f32 = 1.0 - io_in.mask(vec2(uv[0] - fx, uv[1]))[1];
    const f2: f32 = 1.0 - io_in.mask(vec2(uv[0], uv[1] + fy))[1];
    const f3: f32 = 1.0 - io_in.mask(vec2(uv[0], uv[1] - fy))[1];
    const f4: f32 = 1.0 - io_in.mask(vec2(uv[0] + dfx, uv[1] + dfy))[1];
    const f5: f32 = 1.0 - io_in.mask(vec2(uv[0] - dfx, uv[1] + dfy))[1];
    const f6: f32 = 1.0 - io_in.mask(vec2(uv[0] + dfx, uv[1] - dfy))[1];
    const f7: f32 = 1.0 - io_in.mask(vec2(uv[0] - dfx, uv[1] - dfy))[1];

    const vis0: f32 = center[0];
    const full0: f32 = center[1];

    // Inside the whole body silhouette: draw dark ink only on terrain-visible pixels bordering `G == 0`.
    if (full0 > mask_threshold) {
        if (vis0 <= mask_threshold) {
            out.out_color = vec4(0.0, 0.0, 0.0, 0.0);
            return out;
        }
        const c0: f32 = 1.0 - n0[1];
        const c1: f32 = 1.0 - n1[1];
        const c2: f32 = 1.0 - n2[1];
        const c3: f32 = 1.0 - n3[1];
        const c4: f32 = 1.0 - n4[1];
        const c5: f32 = 1.0 - n5[1];
        const c6: f32 = 1.0 - n6[1];
        const c7: f32 = 1.0 - n7[1];

        const core_hit: f32 = @max(@max(@max(c0, c1), @max(c2, c3)), @max(@max(c4, c5), @max(c6, c7)));
        const outer_avg: f32 = (f0 + f1 + f2 + f3 + f4 + f5 + f6 + f7) * 0.125;
        const ink_cov: f32 = clamp01(@max(core_hit, smoothRamp(aa_ramp_low, aa_ramp_high, outer_avg)));
        const alpha: f32 = clamp01(ink_cov * io_in.u.ink_color[3] * outline_alpha);
        out.out_color = vec4(io_in.u.ink_color[0], io_in.u.ink_color[1], io_in.u.ink_color[2], alpha);
        return out;
    }

    // Outside the body silhouette (`G == 0`): draw a thin light rim only next to terrain-visible body edges (`R == 1`).
    const rim_peak: f32 = @max(
        @max(@max(n0[0], n1[0]), @max(n2[0], n3[0])),
        @max(@max(n4[0], n5[0]), @max(n6[0], n7[0])),
    );
    const rim_avg: f32 = (n0[0] + n1[0] + n2[0] + n3[0] + n4[0] + n5[0] + n6[0] + n7[0]) * 0.125;
    const rim_cov: f32 = clamp01(
        rim_peak * rim_peak_weight + smoothRamp(aa_ramp_low, aa_ramp_high, rim_avg) * rim_soft_weight,
    );
    const alpha: f32 = clamp01(rim_cov * io_in.u.rim_color[3] * outline_alpha);
    out.out_color = vec4(io_in.u.rim_color[0], io_in.u.rim_color[1], io_in.u.rim_color[2], alpha);
    return out;
}

comptime {
    _ = shader_externs.installSpirvEntry(shaderMain);
}
