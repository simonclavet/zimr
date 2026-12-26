//! examples/cubyz/shaders/film_look.zig - scene-referred linear-light color science & 70mm film emulsion.
//!
//! Single pure-Zig source of truth shared by GPU shaders (`entity_box_vs.zig`, `flora_frond_vs.zig`,
//! `hdr_composite_fs.zig`) and CPU utilities (`texture_levels.zig`, `renderer.zig`) plus host unit tests:
//!   - Exact IEC 61966-2-1 sRGB <-> linear Rec.709 transfer helpers (`srgbToLinear3`, `linearToSrgb3`).
//!   - Scene-referred linear photochemical film pipeline (`applyFilmLook`):
//!       1. Subtractive CMY emulsion dye density (deepens saturated colors like real celluloid, no digital neon).
//!       2. Natural night scotopic Purkinje rod-vision shift on dim shadows (leaving campfires & fireflies blazing).
//!       3. Troy Sobotka AgX spectral inset -> log2 17-stop mapping -> 6th-order sigmoid -> AgX outset.
//!       4. Print-stock look shaping: velvety lifted shadow toe, cool/warm shadow-highlight split toning,
//!          contrast power, saturation punch, natural `cos^4` optical vignette, and whisper-subtle 24 fps
//!          luminance-bell-curve adaptive-ISO organic dye-cloud grain.
//!   - Seven live `/film` stocks (`alpine70mm` hero default, `kodak2383`, `cinestill`, `velvia`, `kodachrome`,
//!     `bleach`, and clean neutral `digital` baseline), smoothly scaled by `/film strength <0..2>`.
//!
//! Zero LUT textures, zero extra render targets, ~30 ALU ops on GPU (100% WebGPU + mobile safe).

const std = @import("std");
const expect = std.testing.expect;
const expectApproxEqAbs = std.testing.expectApproxEqAbs;

const zm = @import("zm");
const Vec2 = zm.Vec2;
const Vec3 = zm.Vec3;
const clamp = zm.clamp;
const clamp01 = zm.clamp01;
const floor = zm.floor;
const lerp = zm.lerp;
const log2 = zm.log2;
const pow = zm.pow;
const sinRad = zm.sinRad;
const vec3 = zm.vec3;

/// Exact IEC 61966-2-1 sRGB -> linear Rec.709 decode for one channel.
pub fn srgbToLinearChannel(c_in: f32) f32 {
    const c: f32 = clamp01(c_in);
    if (c <= 0.04045) {
        return c / 12.92;
    }
    return pow((c + 0.055) / 1.055, 2.4);
}

/// Exact IEC 61966-2-1 linear Rec.709 -> display sRGB encode for one channel.
pub fn linearToSrgbChannel(c_in: f32) f32 {
    const c: f32 = clamp01(c_in);
    if (c <= 0.0031308) {
        return c * 12.92;
    }
    return 1.055 * pow(c, 1.0 / 2.4) - 0.055;
}

/// Decode an sRGB RGB triple into scene-referred linear Rec.709 light.
pub fn srgbToLinear3(c: Vec3) Vec3 {
    return vec3(
        srgbToLinearChannel(c[0]),
        srgbToLinearChannel(c[1]),
        srgbToLinearChannel(c[2]),
    );
}

/// Encode a display-referred linear Rec.709 RGB triple into sRGB.
pub fn linearToSrgb3(c: Vec3) Vec3 {
    return vec3(
        linearToSrgbChannel(c[0]),
        linearToSrgbChannel(c[1]),
        linearToSrgbChannel(c[2]),
    );
}

fn smoothstep(edge0: f32, edge1: f32, x: f32) f32 {
    const t: f32 = clamp01((x - edge0) / @max(edge1 - edge0, 1.0e-5));
    return t * t * (3.0 - 2.0 * t);
}

/// Pure data-oriented film-stock recipe (zero LUT textures, directly tunable per stock).
pub const FilmProfile = struct {
    /// Linear scene exposure multiplier before film density & AgX curve.
    exposure_mul: f32,
    /// Subtractive CMY dye density (`0` = digital RGB, `0.25..0.55` = deep tactile emulsion color).
    dye_density: f32,
    /// Dual-radius crimson-amber 35mm halation strength around intense bright edges.
    halation: f32,
    /// Wide linear Black Pro-Mist optical glass diffusion share on `bloom_a_rt`.
    pro_mist: f32,
    /// Contrast power applied in AgX display space (`1.0` = neutral, `1.12..1.42` = punchy print).
    contrast_pow: f32,
    /// Post-AgX saturation multiplier (`1.0` = neutral, `> 1.0` = lush slide film, `< 1.0` = bleach).
    saturation: f32,
    /// Velvety lifted black floor in display space (`0.008..0.032` avoids crushed dead digital blacks).
    toe_lift: f32,
    /// Shadow split-tone RGB bias (e.g. cool silver-slate/teal shadows vs. warm cedar).
    shadow_tint: Vec3,
    /// Highlight split-tone RGB multiplier (e.g. creamy Kodak ivory or warm Kodachrome ochre).
    highlight_tint: Vec3,
    /// Natural `cos^4` optical lens corner vignette strength (`0.08..0.28`).
    vignette: f32,
    /// Extreme-edge-only lateral R/B chromatic aberration in pixels (`0.0` inner 70%, max at corners).
    edge_ca_px: f32,
    /// Daylight 24 fps organic dye-cloud grain amplitude (auto-boosted in low light / night ISO).
    grain_day: f32,
    /// Deep twilight/night 24 fps organic dye-cloud grain amplitude.
    grain_night: f32,
    /// Scotopic Purkinje night-vision rod shift on dim unlit shadows (`0..0.38`).
    purkinje: f32,
};

/// Return the calibrated `FilmProfile` for stock index `0..6`:
///   0 = `alpine70mm` (default hero: Kodak 2383 + Fuji Velvia hybrid, whisper-subtle 70mm optics)
///   1 = `kodak2383`  (classic 35mm cinema print: deeper shadows, creamy highlights, bolder halation)
///   2 = `cinestill`  (pushed 35mm tungsten: fierce crimson halation, cyan shadows, bold 24 fps grain)
///   3 = `velvia`     (clean painterly slide film: jewel greens/water, glowing coral sunset, minimal grain)
///   4 = `kodachrome` (vintage 1970s 16mm National Park: warm ochre whites, lifted dusty cedar shadows)
///   5 = `bleach`     (gritty 70mm silver-retention survival drama: stark contrast, desaturated pines)
///   6 = `digital`    (clean linear-to-sRGB neutral reference with soft highlight roll-off)
pub fn profileFor(stock_id: u32) FilmProfile {
    if (stock_id == 1) {
        // Classic 35mm Kodak Vision3 -> 2383 cinema print.
        return .{
            .exposure_mul = 0.94,
            .dye_density = 0.40,
            .halation = 0.44,
            .pro_mist = 0.36,
            .contrast_pow = 1.24,
            .saturation = 1.18,
            .toe_lift = 0.012,
            .shadow_tint = vec3(-0.012, 0.005, 0.022),
            .highlight_tint = vec3(1.04, 1.00, 0.92),
            .vignette = 0.16,
            .edge_ca_px = 0.75,
            .grain_day = 0.016,
            .grain_night = 0.032,
            .purkinje = 0.24,
        };
    }
    if (stock_id == 2) {
        // Pushed-to-the-limit Cinestill 800T 35mm tungsten halation, cool cyan-teal shadows & bold grain.
        return .{
            .exposure_mul = 0.96,
            .dye_density = 0.34,
            .halation = 1.05,
            .pro_mist = 0.50,
            .contrast_pow = 1.22,
            .saturation = 1.16,
            .toe_lift = 0.015,
            .shadow_tint = vec3(-0.028, 0.012, 0.044),
            .highlight_tint = vec3(1.06, 0.98, 0.89),
            .vignette = 0.22,
            .edge_ca_px = 1.25,
            .grain_day = 0.024,
            .grain_night = 0.048,
            .purkinje = 0.32,
        };
    }
    if (stock_id == 3) {
        // Painterly Fuji Velvia 50 large-format slide film (ultra-clean, deep jewel-toned wilderness).
        return .{
            .exposure_mul = 0.98,
            .dye_density = 0.28,
            .halation = 0.14,
            .pro_mist = 0.36,
            .contrast_pow = 1.18,
            .saturation = 1.38,
            .toe_lift = 0.006,
            .shadow_tint = vec3(-0.006, 0.004, 0.014),
            .highlight_tint = vec3(1.03, 1.00, 0.97),
            .vignette = 0.08,
            .edge_ca_px = 0.0,
            .grain_day = 0.003,
            .grain_night = 0.008,
            .purkinje = 0.16,
        };
    }
    if (stock_id == 4) {
        // Vintage 1970s 16mm National Park Kodachrome (warm ochre whites, lifted dusty cedar shadows).
        return .{
            .exposure_mul = 0.94,
            .dye_density = 0.42,
            .halation = 0.36,
            .pro_mist = 0.40,
            .contrast_pow = 1.18,
            .saturation = 1.12,
            .toe_lift = 0.030,
            .shadow_tint = vec3(0.022, 0.008, -0.015),
            .highlight_tint = vec3(1.10, 1.00, 0.80),
            .vignette = 0.24,
            .edge_ca_px = 1.10,
            .grain_day = 0.028,
            .grain_night = 0.046,
            .purkinje = 0.10,
        };
    }
    if (stock_id == 5) {
        // Gritty 70mm silver-retention bleach bypass (stark contrast, moody desaturated survival drama).
        return .{
            .exposure_mul = 0.92,
            .dye_density = 0.50,
            .halation = 0.24,
            .pro_mist = 0.28,
            .contrast_pow = 1.42,
            .saturation = 0.58,
            .toe_lift = 0.005,
            .shadow_tint = vec3(-0.014, -0.002, 0.016),
            .highlight_tint = vec3(1.01, 1.01, 0.99),
            .vignette = 0.22,
            .edge_ca_px = 0.65,
            .grain_day = 0.018,
            .grain_night = 0.036,
            .purkinje = 0.36,
        };
    }
    if (stock_id == 6) {
        // Clean neutral linear-to-sRGB digital reference (zero halation, zero grain, zero CA).
        return .{
            .exposure_mul = 1.00,
            .dye_density = 0.0,
            .halation = 0.0,
            .pro_mist = 0.30,
            .contrast_pow = 1.00,
            .saturation = 1.00,
            .toe_lift = 0.0,
            .shadow_tint = vec3(0.0, 0.0, 0.0),
            .highlight_tint = vec3(1.0, 1.0, 1.0),
            .vignette = 0.0,
            .edge_ca_px = 0.0,
            .grain_day = 0.0,
            .grain_night = 0.0,
            .purkinje = 0.0,
        };
    }
    // Default hero stock 0 (`alpine70mm`): Simon's Mix of A + C -- 70mm Kodak-2383-meets-Fuji-Velvia!
    // Jewel-toned subtractive alpine color, creamy warm highlight roll-off, velvety cool-slate toe,
    // refined crimson-amber halation & Black Pro-Mist wrap, and whisper-subtle 70mm grain & edge CA.
    return .{
        .exposure_mul = 0.96,
        .dye_density = 0.32,
        .halation = 0.28,
        .pro_mist = 0.36,
        .contrast_pow = 1.18,
        .saturation = 1.28,
        .toe_lift = 0.010,
        .shadow_tint = vec3(-0.008, 0.003, 0.016),
        .highlight_tint = vec3(1.03, 1.00, 0.945),
        .vignette = 0.12,
        .edge_ca_px = 0.45,
        .grain_day = 0.008,
        .grain_night = 0.018,
        .purkinje = 0.22,
    };
}

/// Troy Sobotka AgX Rec.709 spectral inset matrix (row sums == 1.000; preserves neutral greys).
fn agxInset(c: Vec3) Vec3 {
    return vec3(
        0.84247906 * c[0] + 0.07843360 * c[1] + 0.07922375 * c[2],
        0.04232824 * c[0] + 0.87846864 * c[1] + 0.07916613 * c[2],
        0.04237565 * c[0] + 0.07843360 * c[1] + 0.87914297 * c[2],
    );
}

/// Troy Sobotka AgX Rec.709 spectral outset matrix (row sums == 1.000; leaves smooth highlight roll-off).
fn agxOutset(c: Vec3) Vec3 {
    return vec3(
        1.19687901 * c[0] - 0.09802088 * c[1] - 0.09902974 * c[2],
        -0.05289685 * c[0] + 1.15190313 * c[1] - 0.09896118 * c[2],
        -0.05297164 * c[0] - 0.09804345 * c[1] + 1.15107367 * c[2],
    );
}

/// Exact 6th-order polynomial approximation of Troy Sobotka's AgX default contrast sigmoid on `[0, 1]`.
fn agxSigmoidChannel(x_in: f32) f32 {
    const x: f32 = clamp01(x_in);
    const x2: f32 = x * x;
    const x4: f32 = x2 * x2;
    const y: f32 = 15.5 * x4 * x2 -
        40.14 * x4 * x +
        31.96 * x4 -
        6.868 * x2 * x +
        0.4298 * x2 +
        0.1191 * x -
        0.00232;
    return clamp01(y);
}

/// Core AgX log2 16.5-stop formation curve (`-12.47393 .. +4.026069 EV`, outputs display-encoded `[0, 1]`).
pub fn agxCore(lin_rgb: Vec3) Vec3 {
    const min_ev: f32 = -12.47393;
    const inv_ev_span: f32 = 1.0 / (4.026069 - min_ev);
    const inset: Vec3 = agxInset(vec3(
        @max(lin_rgb[0], 0.0),
        @max(lin_rgb[1], 0.0),
        @max(lin_rgb[2], 0.0),
    ));
    const lr: f32 = clamp01((log2(@max(inset[0], 1.0e-6)) - min_ev) * inv_ev_span);
    const lg: f32 = clamp01((log2(@max(inset[1], 1.0e-6)) - min_ev) * inv_ev_span);
    const lb: f32 = clamp01((log2(@max(inset[2], 1.0e-6)) - min_ev) * inv_ev_span);
    const sig: Vec3 = vec3(
        agxSigmoidChannel(lr),
        agxSigmoidChannel(lg),
        agxSigmoidChannel(lb),
    );
    const out_c: Vec3 = agxOutset(sig);
    return vec3(clamp01(out_c[0]), clamp01(out_c[1]), clamp01(out_c[2]));
}

/// Neutral linear-to-sRGB reference tone-mapper (for `/film digital` and `strength == 0` blending).
pub fn neutralLinearToSrgb(lin_rgb: Vec3) Vec3 {
    const r: f32 = @max(lin_rgb[0], 0.0);
    const g: f32 = @max(lin_rgb[1], 0.0);
    const b: f32 = @max(lin_rgb[2], 0.0);
    // Gentle luminance-preserving shoulder above 0.85 linear so bright skies/flames stay crisp without harsh clip.
    const peak: f32 = @max(@max(r, g), b);
    var mr: f32 = r;
    var mg: f32 = g;
    var mb: f32 = b;
    if (peak > 0.85) {
        const over: f32 = peak - 0.85;
        const mapped: f32 = 0.85 + 0.15 * (over / (0.15 + over));
        const sc: f32 = mapped / @max(peak, 1.0e-5);
        mr = r * sc;
        mg = g * sc;
        mb = b * sc;
    }
    return linearToSrgb3(vec3(mr, mg, mb));
}

/// Fast screen-space hash returning `[-1, 1]` for 24 fps quantized organic dye-cloud film grain.
fn hashGrain(px: f32, py: f32, seed: f32) f32 {
    const dot_p: f32 = px * 127.1 + py * 311.7 + seed * 74.7;
    const s: f32 = sinRad(dot_p) * 43758.5453;
    return (s - floor(s)) * 2.0 - 1.0;
}

/// Apply the complete scene-referred linear -> 70mm photochemical film emulsion & optical pipeline.
/// Inputs:
///   - `lin_rgb`: scene-referred linear Rec.709 radiance (already including linear bloom, god rays, flares & halation).
///   - `uv`: normalized viewport UV in `[0, 1]^2`.
///   - `screen_px`: pixel coordinates `(uv.x * W, uv.y * H)` for resolution-consistent ~1.5 px dye-cloud grain.
///   - `day_bright`: linear day/night regime `[0..1]` (drives scotopic Purkinje shift & adaptive-ISO night grain).
///   - `time_sec`: elapsed seconds (quantized to 24 fps cinema cadence for living celluloid grain).
///   - `stock_id`: film stock `0..6` (`0 = alpine70mm`, `6 = digital`).
///   - `strength`: user dial `[0..2]` (`0` = neutral digital, `1` = calibrated stock, `2` = pushed to the limit).
pub fn applyFilmLook(
    lin_rgb: Vec3,
    uv: Vec2,
    screen_px: Vec2,
    day_bright: f32,
    time_sec: f32,
    stock_id: u32,
    strength_in: f32,
) Vec3 {
    const strength: f32 = clamp(strength_in, 0.0, 2.0);
    if (stock_id == 6 or strength <= 0.004) {
        return neutralLinearToSrgb(lin_rgb);
    }

    const prof: FilmProfile = profileFor(stock_id);
    const blend_01: f32 = clamp01(strength);
    const push: f32 = @max(strength - 1.0, 0.0);

    // 1. Working exposure (+0.22 EV high-ISO night stock lift) + Subtractive CMY emulsion dye density.
    const night_iso_lift: f32 = lerp(@as(f32, 1.18), @as(f32, 1.00), smoothstep(0.28, 0.72, day_bright));
    const exp_scale: f32 = lerp(@as(f32, 1.0), prof.exposure_mul * night_iso_lift, blend_01);
    var r: f32 = @max(lin_rgb[0] * exp_scale, 0.0);
    var g: f32 = @max(lin_rgb[1] * exp_scale, 0.0);
    var b: f32 = @max(lin_rgb[2] * exp_scale, 0.0);

    const eff_density: f32 = prof.dye_density * strength;
    if (eff_density > 0.004) {
        const peak: f32 = @max(@max(r, g), b);
        const low: f32 = @min(@min(r, g), b);
        const chroma_rel: f32 = (peak - low) / @max(peak, 1.0e-4);
        const dye_atten: f32 = 1.0 / (1.0 + eff_density * chroma_rel * chroma_rel);
        r *= dye_atten;
        g *= dye_atten;
        b *= dye_atten;
    }

    // 2. Natural night scotopic Purkinje shift on dim unlit shadows (campfires & fireflies stay blazing warm!).
    const night_amt: f32 = smoothstep(0.55, 0.26, day_bright);
    const eff_purkinje: f32 = prof.purkinje * blend_01 * night_amt;
    if (eff_purkinje > 0.004) {
        const lin_lum: f32 = r * 0.2126 + g * 0.7152 + b * 0.0722;
        const rod_mask: f32 = (1.0 - smoothstep(0.012, 0.14, lin_lum)) * eff_purkinje;
        const scot: f32 = r * 0.04 + g * 0.56 + b * 0.40;
        r = lerp(r, scot * 0.72, rod_mask);
        g = lerp(g, scot * 0.90, rod_mask);
        b = lerp(b, scot * 1.30, rod_mask);
    }

    // 3. True AgX 16.5-stop spectral formation curve (outputs display-encoded `[0, 1]` with smooth highlight roll).
    const agx: Vec3 = agxCore(vec3(r, g, b));

    // 4. Print-stock look shaping: contrast power, saturation punch, highlight/shadow split-tone & velvety toe lift.
    const eff_pow: f32 = lerp(@as(f32, 1.0), prof.contrast_pow + push * 0.14, blend_01);
    var dr: f32 = pow(@max(agx[0], 1.0e-5), eff_pow);
    var dg: f32 = pow(@max(agx[1], 1.0e-5), eff_pow);
    var db: f32 = pow(@max(agx[2], 1.0e-5), eff_pow);

    const eff_sat: f32 = lerp(@as(f32, 1.0), prof.saturation + (prof.saturation - 1.0) * push * 0.45, blend_01);
    const d_lum: f32 = dr * 0.2126 + dg * 0.7152 + db * 0.0722;
    dr = clamp01(lerp(d_lum, dr, eff_sat));
    dg = clamp01(lerp(d_lum, dg, eff_sat));
    db = clamp01(lerp(d_lum, db, eff_sat));

    // Split-tone highlights (creamy Kodak warm ivory) & velvety shadow toe (cool slate / warm cedar).
    const hi_w: f32 = smoothstep(0.32, 0.92, d_lum) * strength;
    const sh_w: f32 = (1.0 - smoothstep(0.02, 0.44, d_lum)) * strength;
    dr = dr * lerp(@as(f32, 1.0), prof.highlight_tint[0], clamp01(hi_w)) + prof.shadow_tint[0] * sh_w;
    dg = dg * lerp(@as(f32, 1.0), prof.highlight_tint[1], clamp01(hi_w)) + prof.shadow_tint[1] * sh_w;
    db = db * lerp(@as(f32, 1.0), prof.highlight_tint[2], clamp01(hi_w)) + prof.shadow_tint[2] * sh_w;

    const eff_toe: f32 = prof.toe_lift * strength;
    dr = clamp01(eff_toe + dr * (1.0 - eff_toe));
    dg = clamp01(eff_toe + dg * (1.0 - eff_toe));
    db = clamp01(eff_toe + db * (1.0 - eff_toe));

    // 5. Natural `cos^4` optical lens corner vignette (felt subtly, zero center darkening).
    const eff_vig: f32 = prof.vignette * strength;
    if (eff_vig > 0.002) {
        const vx: f32 = (uv[0] - 0.5) * 1.42;
        const vy: f32 = (uv[1] - 0.5) * 1.42;
        const r2: f32 = vx * vx + vy * vy;
        const cos_sq: f32 = 1.0 / (1.0 + r2 * 0.65);
        const cos4: f32 = cos_sq * cos_sq;
        const vig_mul: f32 = lerp(@as(f32, 1.0), cos4, clamp(eff_vig * 1.35, 0.0, 0.72));
        dr *= vig_mul;
        dg *= vig_mul;
        db *= vig_mul;
    }

    // 6. Whisper-subtle 24 fps luminance-bell-curve adaptive-ISO organic dye-cloud grain (zero in blacks/whites!).
    const base_grain: f32 = lerp(prof.grain_night, prof.grain_day, smoothstep(0.26, 0.72, day_bright));
    const eff_grain: f32 = base_grain * strength;
    if (eff_grain > 0.0005) {
        const g_lum: f32 = dr * 0.2126 + dg * 0.7152 + db * 0.0722;
        // Bell curve peaks cleanly in upper-shadows / midtones (`0.35..0.55`) and vanishes at 0 and 1.
        const bell: f32 = clamp01(4.0 * g_lum * (1.0 - g_lum));
        const frame_24: f32 = floor(time_sec * 24.0);
        // Quantize to ~1.5 px organic silver-halide clump grid so grain feels photographic, never buzzing static.
        const gx: f32 = floor(screen_px[0] * 0.6667);
        const gy: f32 = floor(screen_px[1] * 0.6667);
        const n_luma: f32 = hashGrain(gx, gy, frame_24);
        const n_chr_r: f32 = hashGrain(gx + 19.0, gy - 7.0, frame_24 + 3.0);
        const n_chr_b: f32 = hashGrain(gx - 13.0, gy + 23.0, frame_24 + 7.0);
        const amp: f32 = eff_grain * bell;
        dr = clamp01(dr + (n_luma * 0.78 + n_chr_r * 0.22) * amp);
        dg = clamp01(dg + n_luma * amp);
        db = clamp01(db + (n_luma * 0.78 + n_chr_b * 0.22) * amp);
    }

    // Smooth blend against clean neutral reference when user dials `strength < 1.0`.
    if (strength < 0.995) {
        const base_srgb: Vec3 = neutralLinearToSrgb(lin_rgb);
        return vec3(
            lerp(base_srgb[0], dr, blend_01),
            lerp(base_srgb[1], dg, blend_01),
            lerp(base_srgb[2], db, blend_01),
        );
    }

    return vec3(clamp01(dr), clamp01(dg), clamp01(db));
}

test "film_look: IEC sRGB round-trip, AgX monotonicity, neutral preservation, and stock separation" {
    // 1. Exact IEC 61966-2-1 round-trip across dark toe, middle grey, and bright highlights.
    const samples = [_]f32{ 0.0, 0.01, 0.04, 0.18, 0.50, 0.85, 1.0 };
    for (samples) |v| {
        try expectApproxEqAbs(v, linearToSrgbChannel(srgbToLinearChannel(v)), 1.0e-4);
    }

    // 2. AgX core keeps neutral greys neutral, increases monotonically, and compresses 16+ linear cleanly < 1.
    var prev_y: f32 = -1.0;
    const stops = [_]f32{ 0.001, 0.02, 0.18, 0.60, 1.5, 4.0, 14.0 };
    for (stops) |lv| {
        const out: Vec3 = agxCore(vec3(lv, lv, lv));
        try expectApproxEqAbs(out[0], out[1], 0.004);
        try expectApproxEqAbs(out[1], out[2], 0.004);
        try expect(out[0] > prev_y);
        try expect(out[0] <= 1.0);
        prev_y = out[0];
    }

    // 3. Blazing campfire orange rolls smoothly toward warm luminous ivory (R >= G >= B, no inverted cyan clip).
    const fire: Vec3 = applyFilmLook(
        vec3(12.0, 4.2, 0.4),
        .{ 0.5, 0.5 },
        .{ 640.0, 360.0 },
        0.1,
        1.0,
        0,
        1.0,
    );
    try expect(fire[0] > 0.85 and fire[0] <= 1.0);
    try expect(fire[0] >= fire[1] and fire[1] >= fire[2]);

    // 4. All 7 stocks produce finite [0, 1] outputs and distinct visual separation (e.g. velvia vs bleach).
    const test_in: Vec3 = vec3(0.24, 0.62, 0.14);
    var stock_i: u32 = 0;
    while (stock_i < 7) : (stock_i += 1) {
        const c: Vec3 = applyFilmLook(test_in, .{ 0.5, 0.5 }, .{ 640.0, 360.0 }, 1.0, 2.5, stock_i, 1.0);
        try expect(c[0] >= 0.0 and c[0] <= 1.0);
        try expect(c[1] >= 0.0 and c[1] <= 1.0);
        try expect(c[2] >= 0.0 and c[2] <= 1.0);
    }
    const velvia_g: Vec3 = applyFilmLook(test_in, .{ 0.5, 0.5 }, .{ 640.0, 360.0 }, 1.0, 2.5, 3, 1.0);
    const bleach_g: Vec3 = applyFilmLook(test_in, .{ 0.5, 0.5 }, .{ 640.0, 360.0 }, 1.0, 2.5, 5, 1.0);
    // Velvia preserves much higher green-vs-red chroma than desaturated bleach bypass.
    try expect((velvia_g[1] - velvia_g[0]) > (bleach_g[1] - bleach_g[0]) + 0.05);
}
