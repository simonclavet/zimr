//! Pure-Zig Procedural Wilderness Soundscape (`examples/cubyz/wilderness_audio.zig`)
//!
//! Zero external audio files, zero C/C++ audio codecs: synthesizes 6 seamless equal-power
//! cross-faded 24 kHz ambient loops (crackling campfire, alpine ridge wind, mountain brook,
//! rain patter, day birdsong, night alpine crickets) and 15 physical one-shot SFX directly
//! into `zimr`'s mixer (`src/sound.zig`).
//!
//! Key web & native audio invariants:
//!   - **Web Audio First-Gesture Unlock:** Looping tracks never call `z.sounds.play` until the
//!     first real key or pointer event (`noteUserGesture`) so browser autoplay policies never
//!     permanently silence ambient sound.
//!   - **Click-Free Gain Slewing:** Every ambient loop gain slews exponentially (`tau = 0.125 s`)
//!     so walking under a cliff overhang or stepping beside a roaring campfire never clicks.
//!   - **Pure Testable PCM Synthesis:** `generateLoopPcm` and `generateSfxPcm` have zero GPU or
//!     audio-hardware dependencies and are verified directly by `test-cubyz`.
//!
//! Architectural invariant: ZERO mutable module globals.
//! Licensed under GNU GPLv3 (see `examples/cubyz/LICENSE`).

const std = @import("std");
const cubyz_opts = @import("cubyz_opts");
const zm = @import("zm");

const Allocator = std.mem.Allocator;
const _f32 = zm._f32;
const _f64 = zm._f64;
const clamp = zm.clamp;
const clamp01 = zm.clamp01;
const cosRad = zm.cosRad;
const exp = zm.exp;
const pi = zm.pi;
const sinRad = zm.sinRad;
const expect = std.testing.expect;
const testing_allocator = std.testing.allocator;

/// Sample rate for procedural wilderness buffers (`24 kHz` keeps RAM under ~1.8 MiB while
/// preserving crisp fire crackles, cricket trills, and birdsong harmonics up to 12 kHz).
pub const sample_rate: u32 = 24_000;
pub const loop_duration_sec: u32 = 3;
pub const loop_frames: usize = @as(usize, sample_rate) * @as(usize, loop_duration_sec);
pub const loop_xfade_frames: usize = 4_800; // 200 ms equal-power seam crossfade

/// Six seamless ambient soundscape layers mixed continuously from world & weather telemetry.
pub const LoopKind = enum(u8) {
    fire_crackle = 0,
    mountain_wind = 1,
    brook_stream = 2,
    rain_patter = 3,
    day_birds = 4,
    night_crickets = 5,

    pub const count: usize = 6;
};

/// Sixteen physical wilderness one-shot effects (firecraft, cooking, wayfinding, trapping, steps, clearing).
pub const SfxKind = enum(u8) {
    match_strike = 0,
    steam_hiss = 1,
    branch_clatter = 2,
    branch_snap = 3,
    food_sizzle = 4,
    eat_crunch = 5,
    flag_tie = 6,
    cairn_clink = 7,
    snare_snap = 8,
    fish_splash = 9,
    step_grass = 10,
    step_stone = 11,
    step_snow = 12,
    step_wood = 13,
    step_water = 14,
    leaf_slash = 15,

    pub const count: usize = 16;

    pub fn frameCount(self: SfxKind) usize {
        return switch (self) {
            .match_strike => 8_400, // 350 ms
            .steam_hiss => 10_800, // 450 ms
            .branch_clatter => 4_800, // 200 ms
            .branch_snap => 6_000, // 250 ms
            .food_sizzle => 9_600, // 400 ms
            .eat_crunch => 5_400, // 225 ms
            .flag_tie => 4_800, // 200 ms
            .cairn_clink => 4_200, // 175 ms
            .snare_snap => 5_400, // 225 ms
            .fish_splash => 9_600, // 400 ms
            .step_grass => 3_120, // 130 ms
            .step_stone => 2_400, // 100 ms
            .step_snow => 3_840, // 160 ms
            .step_wood => 2_640, // 110 ms
            .step_water => 5_280, // 220 ms
            .leaf_slash => 7_200, // 300 ms
        };
    }
};

/// Continuous world-derived targets fed each frame into `WildernessSoundscape.stepAmbient`.
pub const AmbientMixTargets = struct {
    /// `0..1` loudness from nearby active `FireElement`s (`< 18 m`).
    fire_intensity: f32 = 0.0,
    /// `0..1` ridge elevation + storm wind speed, attenuated under rock overhangs/caves.
    wind_level: f32 = 0.0,
    /// `0..1` proximity to mountain streams/waterfalls (`< 16 m`).
    brook_level: f32 = 0.0,
    /// `0..1` active rainfall intensity (muffled gently under overhangs/canopy).
    rain_level: f32 = 0.0,
    /// `0..1` daylight clarity for alpine birdsong (quiets during heavy rain or night).
    birds_level: f32 = 0.0,
    /// `0..1` clear night calm for alpine crickets (quiets during storms or snow).
    crickets_level: f32 = 0.0,
};

/// Deterministic fast PRNG for pure-Zig procedural PCM synthesis.
const SynthRng = struct {
    state: u64,

    fn nextSigned(self: *SynthRng) f32 {
        self.state = self.state *% 6364136223846793005 +% 1442695040888963407;
        const bits: u32 = @truncate(self.state >> 40);
        return (_f32(bits) / 8388608.0) - 1.0;
    }

    fn nextUnit(self: *SynthRng) f32 {
        return 0.5 * (self.nextSigned() + 1.0);
    }
};

/// Paul Kellet 3-pole pink noise filter turning uniform white noise into natural 1/f wilderness air.
const PinkNoise = struct {
    b0: f32 = 0.0,
    b1: f32 = 0.0,
    b2: f32 = 0.0,

    fn step(self: *PinkNoise, white: f32) f32 {
        self.b0 = 0.99765 * self.b0 + white * 0.0990460;
        self.b1 = 0.96300 * self.b1 + white * 0.2965164;
        self.b2 = 0.57000 * self.b2 + white * 1.0526913;
        return (self.b0 + self.b1 + self.b2 + white * 0.1848) * 0.18;
    }
};

/// Simple 2-pole state-variable resonator for wind whistles, brook bubbles, and woody knocks.
const Resonator = struct {
    low: f32 = 0.0,
    band: f32 = 0.0,

    fn stepBand(self: *Resonator, input: f32, freq_hz: f32, damping: f32) f32 {
        const f: f32 = clamp(2.0 * sinRad(pi * freq_hz / _f32(sample_rate)), 0.002, 0.85);
        self.low += f * self.band;
        const high: f32 = input - self.low - damping * self.band;
        self.band += f * high;
        return self.band;
    }
};

/// Apply an equal-power loop-seam crossfade using the `loop_xfade_frames` tail in `raw_with_tail`
/// so wrapping from the last sample back to sample 0 is mathematically continuous with zero clicks.
fn applySeamlessLoopCrossfade(raw_with_tail: []const f32, out_loop: []f32) void {
    const n: usize = out_loop.len;
    @memcpy(out_loop, raw_with_tail[0..n]);
    const xfade: usize = @min(loop_xfade_frames, raw_with_tail.len - n);
    var i: usize = 0;
    while (i < xfade) : (i += 1) {
        const u: f32 = _f32(i) / _f32(@max(xfade, 1));
        const w_head: f32 = sinRad(u * (pi * 0.5));
        const w_tail: f32 = cosRad(u * (pi * 0.5));
        out_loop[i] = out_loop[i] * w_head + raw_with_tail[n + i] * w_tail;
    }
    // Remove any residual DC offset so mixing 6 ambient loops never drifts the output bus.
    var sum: f64 = 0.0;
    for (out_loop) |s| {
        sum += @as(f64, s);
    }
    const dc_bias: f32 = @floatCast(sum / _f64(@max(n, 1)));
    // Soft-limit every sample strictly inside [-0.95, 0.95].
    for (out_loop) |*s| {
        s.* = clamp(s.* - dc_bias, -0.95, 0.95);
    }
}

/// Synthesize one seamless `loop_frames` (3.0 s @ 24 kHz) ambient PCM buffer for `kind`.
/// Requires `out_loop.len == loop_frames` and uses `allocator` only for the temporary crossfade tail.
pub fn generateLoopPcm(
    allocator: Allocator,
    kind: LoopKind,
    out_loop: []f32,
) Allocator.Error!void {
    const total_len: usize = out_loop.len + loop_xfade_frames;
    const raw: []f32 = try allocator.alloc(f32, total_len);
    defer allocator.free(raw);
    @memset(raw, 0.0);

    var rng: SynthRng = .{ .state = 0x5EED_C0DE_0001 +% @as(u64, @backingInt(kind)) *% 0x9E37_79B9_7F4A_7C15 };
    var pink: PinkNoise = .{};
    const sr_f: f32 = _f32(sample_rate);
    const loop_sec_f: f32 = _f32(out_loop.len) / sr_f;

    switch (kind) {
        .fire_crackle => {
            var lp: f32 = 0.0;
            var pop_env: f32 = 0.0;
            var pop_phase: f32 = 0.0;
            var pop_freq: f32 = 650.0;
            var crack_env: f32 = 0.0;
            for (raw, 0..) |*dst, idx| {
                const t: f32 = _f32(idx) / sr_f;
                const w: f32 = rng.nextSigned();
                const p: f32 = pink.step(w);
                // Warm flickering hearth roar modulated softly at integer loop harmonics.
                const swell: f32 = 0.78 + 0.14 * sinRad(2.0 * pi * t / loop_sec_f) +
                    0.08 * sinRad(4.0 * pi * t / loop_sec_f + 1.1);
                lp += (p - lp) * 0.065;

                // Random sharp dry-timber crackle bursts & resonant sap pops.
                if (rng.nextUnit() < 0.00055) {
                    crack_env = 0.35 + rng.nextUnit() * 0.55;
                }
                if (rng.nextUnit() < 0.00022) {
                    pop_env = 0.28 + rng.nextUnit() * 0.42;
                    pop_freq = 440.0 + rng.nextUnit() * 760.0;
                    pop_phase = 0.0;
                }
                crack_env *= 0.965;
                pop_env *= 0.988;
                pop_phase += 2.0 * pi * pop_freq / sr_f;
                const crackle: f32 = (w - lp) * crack_env * 0.55;
                const pop: f32 = sinRad(pop_phase) * pop_env * 0.45;
                dst.* = clamp(lp * 1.45 * swell + crackle + pop, -0.92, 0.92);
            }
        },
        .mountain_wind => {
            var res_lo: Resonator = .{};
            var res_hi: Resonator = .{};
            for (raw, 0..) |*dst, idx| {
                const t: f32 = _f32(idx) / sr_f;
                const gust_a: f32 = 0.5 + 0.5 * sinRad(2.0 * pi * t / loop_sec_f);
                const gust_b: f32 = 0.5 + 0.5 * sinRad(4.0 * pi * t / loop_sec_f + 1.9);
                const p: f32 = pink.step(rng.nextSigned());
                const f_lo: f32 = 175.0 + 185.0 * gust_a;
                const f_hi: f32 = 460.0 + 340.0 * gust_b;
                const band_a: f32 = res_lo.stepBand(p, f_lo, 0.42);
                const band_b: f32 = res_hi.stepBand(p, f_hi, 0.55);
                const amp: f32 = 0.65 + 0.35 * gust_a;
                dst.* = clamp((band_a * 0.55 + band_b * 0.26 + p * 0.22) * amp, -0.90, 0.90);
            }
        },
        .brook_stream => {
            var r0: Resonator = .{};
            var r1: Resonator = .{};
            var r2: Resonator = .{};
            var bub_env: f32 = 0.0;
            var bub_phase: f32 = 0.0;
            var bub_freq: f32 = 750.0;
            for (raw, 0..) |*dst, idx| {
                const t: f32 = _f32(idx) / sr_f;
                const p: f32 = pink.step(rng.nextSigned());
                const mod_a: f32 = 620.0 + 180.0 * sinRad(2.0 * pi * 2.0 * t / loop_sec_f);
                const mod_b: f32 = 1120.0 + 240.0 * sinRad(2.0 * pi * 3.0 * t / loop_sec_f + 0.8);
                const flow: f32 = r0.stepBand(p, mod_a, 0.58) * 0.42 +
                    r1.stepBand(p, mod_b, 0.62) * 0.34 +
                    r2.stepBand(p, 1850.0, 0.72) * 0.18 +
                    p * 0.28;
                if (rng.nextUnit() < 0.00075) {
                    bub_env = 0.14 + rng.nextUnit() * 0.18;
                    bub_freq = 560.0 + rng.nextUnit() * 640.0;
                    bub_phase = 0.0;
                }
                bub_env *= 0.992;
                bub_freq += 0.06;
                bub_phase += 2.0 * pi * bub_freq / sr_f;
                const bubble: f32 = sinRad(bub_phase) * bub_env;
                dst.* = clamp(flow + bubble, -0.90, 0.90);
            }
        },
        .rain_patter => {
            var lp: f32 = 0.0;
            var drop_env: f32 = 0.0;
            for (raw) |*dst| {
                const w: f32 = rng.nextSigned();
                const p: f32 = pink.step(w);
                lp += (w - lp) * 0.24;
                const hp: f32 = w - lp;
                if (rng.nextUnit() < 0.0018) {
                    drop_env = 0.18 + rng.nextUnit() * 0.24;
                }
                drop_env *= 0.955;
                dst.* = clamp(p * 0.38 + hp * 0.14 + hp * drop_env * 0.45, -0.88, 0.88);
            }
        },
        .day_birds => {
            // Soft pine-canopy breeze with 4 natural alpine birdsong chirps evenly spaced across 3 s.
            const chirp_times = [4]f32{ 0.35, 1.05, 1.82, 2.48 };
            const chirp_base_hz = [4]f32{ 2650.0, 3150.0, 2420.0, 2920.0 };
            const chirp_sweep_hz = [4]f32{ 780.0, -520.0, 620.0, -480.0 };
            for (raw, 0..) |*dst, idx| {
                const t: f32 = _f32(idx) / sr_f;
                const t_mod: f32 = if (t >= loop_sec_f) t - loop_sec_f else t;
                var sig: f32 = pink.step(rng.nextSigned()) * 0.08;
                var c: usize = 0;
                while (c < 4) : (c += 1) {
                    const dt_c: f32 = t_mod - chirp_times[c];
                    if (dt_c >= 0.0 and dt_c < 0.18) {
                        const u: f32 = dt_c / 0.18;
                        const env: f32 = sinRad(u * pi) * sinRad(u * pi);
                        const f_inst: f32 = chirp_base_hz[c] + chirp_sweep_hz[c] * u;
                        const phase: f32 = 2.0 * pi * (chirp_base_hz[c] * dt_c + 0.5 * chirp_sweep_hz[c] * dt_c * u);
                        sig += (sinRad(phase) * 0.75 + sinRad(phase * 2.0) * 0.15) * env * 0.22;
                        _ = f_inst;
                    }
                }
                dst.* = clamp(sig, -0.88, 0.88);
            }
        },
        .night_crickets => {
            // Crisp mountain night air + rhythmic 4.3 kHz alpine cricket wing-trill bursts.
            for (raw, 0..) |*dst, idx| {
                const t: f32 = _f32(idx) / sr_f;
                const t_mod: f32 = if (t >= loop_sec_f) t - loop_sec_f else t;
                const cycle: f32 = t_mod - @floor(t_mod / 0.75) * 0.75;
                var gate: f32 = 0.0;
                if (cycle < 0.36) {
                    const trill: f32 = 0.5 + 0.5 * sinRad(2.0 * pi * 24.0 * cycle);
                    const burst_env: f32 = sinRad((cycle / 0.36) * pi);
                    gate = trill * trill * burst_env;
                }
                const carrier: f32 = sinRad(2.0 * pi * 4280.0 * t) * 0.72 + sinRad(2.0 * pi * 4325.0 * t) * 0.28;
                const air: f32 = pink.step(rng.nextSigned()) * 0.05;
                dst.* = clamp(air + carrier * gate * 0.16, -0.88, 0.88);
            }
        },
    }

    applySeamlessLoopCrossfade(raw, out_loop);
}

/// Synthesize one crisp procedural one-shot SFX buffer (`out_samples.len == kind.frameCount()`).
pub fn generateSfxPcm(kind: SfxKind, out_samples: []f32) void {
    var rng: SynthRng = .{ .state = 0xA11D_0001 +% @as(u64, @backingInt(kind)) *% 0x85EB_CA77 };
    var pink: PinkNoise = .{};
    var res: Resonator = .{};
    var lp: f32 = 0.0;
    const sr_f: f32 = _f32(sample_rate);
    const total_f: f32 = _f32(@max(out_samples.len, 1));

    for (out_samples, 0..) |*dst, idx| {
        const t: f32 = _f32(idx) / sr_f;
        const u: f32 = _f32(idx) / total_f;
        const w: f32 = rng.nextSigned();
        const p: f32 = pink.step(w);
        var val: f32 = 0.0;

        switch (kind) {
            .match_strike => {
                // Abrasive sulfur strike (0..90 ms) transitioning into soft warm whoosh ignition.
                const strike_env: f32 = if (u < 0.28) sinRad((u / 0.28) * pi) else 0.0;
                const flare_env: f32 = if (u >= 0.18) exp(-(u - 0.18) * 5.2) * clamp01((u - 0.18) * 14.0) else 0.0;
                const scratch: f32 = res.stepBand(w, 2600.0 + u * 1800.0, 0.55) * strike_env * 0.55;
                lp += (p - lp) * 0.14;
                val = scratch + lp * flare_env * 1.15;
            },
            .leaf_slash => {
                // The blade through the air first, then the leaves it goes through, which rustle on as they fall.
                const breath: f32 = if (t < 0.13) sinRad(pi * t / 0.13) else 0.0;
                const rustle: f32 = clamp01((t - 0.035) * 60.0) * exp(-@max(t - 0.06, 0.0) * 15.0);
                lp += (w - lp) * 0.22;
                val = res.stepBand(w, 700.0 + 1500.0 * u, 0.60) * breath * 0.30 +
                    (w - lp) * (0.55 + 0.45 * p) * rustle * 0.42;
            },
            .steam_hiss => {
                const env: f32 = clamp01(u * 12.0) * exp(-u * 3.8);
                lp += (w - lp) * 0.18;
                val = (w - lp) * env * 0.42 + res.stepBand(w, 3400.0, 0.70) * env * 0.25;
            },
            .branch_clatter => {
                const env: f32 = exp(-t * 28.0);
                const bounce: f32 = if (t > 0.055) exp(-(t - 0.055) * 34.0) * 0.55 else 0.0;
                const knock: f32 = (sinRad(2.0 * pi * 260.0 * t) * 0.6 + sinRad(2.0 * pi * 490.0 * t) * 0.4) *
                    (env + bounce);
                val = knock * 0.55 + res.stepBand(w, 680.0, 0.45) * (env + bounce) * 0.35;
            },
            .branch_snap => {
                const env: f32 = exp(-t * 32.0);
                const crack: f32 = res.stepBand(w, 1450.0 - u * 900.0, 0.38) * env * 0.85;
                const thump: f32 = sinRad(2.0 * pi * 140.0 * t) * exp(-t * 24.0) * 0.45;
                val = crack + thump;
            },
            .food_sizzle => {
                const env: f32 = clamp01(u * 10.0) * exp(-u * 2.8);
                lp += (w - lp) * 0.35;
                const sizzle: f32 = (w - lp) * (0.55 + 0.45 * rng.nextUnit());
                val = sizzle * env * 0.34;
            },
            .eat_crunch => {
                const c1: f32 = exp(-t * 36.0);
                const c2: f32 = if (t > 0.085) exp(-(t - 0.085) * 32.0) * 0.78 else 0.0;
                val = res.stepBand(w, 1250.0, 0.55) * (c1 + c2) * 0.65 + p * (c1 + c2) * 0.35;
            },
            .flag_tie => {
                const env: f32 = sinRad(u * pi) * exp(-u * 2.2);
                val = res.stepBand(w, 1100.0 + u * 600.0, 0.65) * env * 0.48;
            },
            .cairn_clink => {
                const env: f32 = exp(-t * 30.0);
                val = (sinRad(2.0 * pi * 1180.0 * t) * 0.55 + sinRad(2.0 * pi * 1940.0 * t) * 0.35 +
                    w * 0.25) * env * 0.62;
            },
            .snare_snap => {
                const env: f32 = exp(-t * 26.0);
                const whip: f32 = sinRad(2.0 * pi * (320.0 + 480.0 * exp(-t * 22.0)) * t) * env * 0.52;
                val = whip + res.stepBand(w, 1650.0, 0.42) * exp(-t * 42.0) * 0.55;
            },
            .fish_splash => {
                const env: f32 = clamp01(u * 14.0) * exp(-u * 3.6);
                const plunge: f32 = sinRad(2.0 * pi * (240.0 + 380.0 * u) * t) * exp(-t * 18.0) * 0.36;
                val = plunge + res.stepBand(p, 980.0 + 620.0 * u, 0.52) * env * 0.75;
            },
            .step_grass => {
                const env: f32 = sinRad(u * pi) * exp(-u * 2.6);
                val = res.stepBand(p, 620.0, 0.75) * env * 0.42;
            },
            .step_stone => {
                const env: f32 = exp(-t * 44.0);
                val = (res.stepBand(w, 920.0, 0.42) * 0.55 + sinRad(2.0 * pi * 210.0 * t) * 0.35) * env * 0.55;
            },
            .step_snow => {
                const env: f32 = clamp01(u * 8.0) * exp(-u * 3.2);
                val = res.stepBand(w, 2150.0 - u * 750.0, 0.62) * env * 0.46;
            },
            .step_wood => {
                const env: f32 = exp(-t * 36.0);
                val = (sinRad(2.0 * pi * 185.0 * t) * 0.55 + res.stepBand(p, 520.0, 0.45) * 0.45) * env * 0.58;
            },
            .step_water => {
                const env: f32 = clamp01(u * 12.0) * exp(-u * 4.0);
                val = res.stepBand(p, 1180.0 + 540.0 * u, 0.58) * env * 0.54;
            },
        }
        // Smooth 3 ms fade-out at buffer tail to eliminate any truncation click.
        const tail_fade: f32 = clamp01((1.0 - u) * 24.0);
        dst.* = clamp(val * tail_fade, -0.95, 0.95);
    }
}

/// Live procedural wilderness soundscape owned by `ClientApp.AppState` (`cubyz.zig`).
/// Synthesizes all 6 ambient loops and 15 one-shots once at startup into `z.AudioState`.
pub const WildernessSoundscape = if (cubyz_opts.enable_client) struct {
    const z = @import("zimr");
    loops: [LoopKind.count]z.Sound = @splat(.{}),
    sfx: [SfxKind.count]z.Sound = @splat(.{}),
    current_gains: [LoopKind.count]f32 = @splat(0.0),
    ready: bool = false,
    unlocked: bool = false,
    loops_started: bool = false,

    /// Synthesize all procedural buffers and upload them to `audio_sounds` on `audio_device`.
    /// Degrades cleanly (`ready = false`) on headless/no-audio systems without failing app startup.
    pub fn init(
        allocator: Allocator,
        audio_sounds: *z.sounds.SoundTable,
        audio_device: *const z.audio_device.AudioDeviceState,
    ) WildernessSoundscape {
        var self: WildernessSoundscape = .{};

        const loop_buf: []f32 = allocator.alloc(f32, loop_frames) catch return self;
        defer allocator.free(loop_buf);

        var li: usize = 0;
        while (li < LoopKind.count) : (li += 1) {
            const kind: LoopKind = @fromBackingInt(@intCast(li));
            generateLoopPcm(allocator, kind, loop_buf) catch return self;
            const wave: z.Wave = .{
                .frameCount = @intCast(loop_buf.len),
                .sampleRate = sample_rate,
                .sampleSize = 32,
                .channels = 1,
                .data = @ptrCast(loop_buf.ptr),
            };
            self.loops[li] = z.sounds.loadFromWave(audio_sounds, audio_device, allocator, wave) catch return self;
            z.sounds.setLooping(audio_sounds, self.loops[li], true);
            z.sounds.setVolume(audio_sounds, self.loops[li], 0.0);
        }

        var max_sfx_frames: usize = 0;
        var si: usize = 0;
        while (si < SfxKind.count) : (si += 1) {
            const kind: SfxKind = @fromBackingInt(@intCast(si));
            max_sfx_frames = @max(max_sfx_frames, kind.frameCount());
        }
        const sfx_buf: []f32 = allocator.alloc(f32, max_sfx_frames) catch return self;
        defer allocator.free(sfx_buf);

        si = 0;
        while (si < SfxKind.count) : (si += 1) {
            const kind: SfxKind = @fromBackingInt(@intCast(si));
            const slice: []f32 = sfx_buf[0..kind.frameCount()];
            generateSfxPcm(kind, slice);
            const wave: z.Wave = .{
                .frameCount = @intCast(slice.len),
                .sampleRate = sample_rate,
                .sampleSize = 32,
                .channels = 1,
                .data = @ptrCast(slice.ptr),
            };
            self.sfx[si] = z.sounds.loadFromWave(audio_sounds, audio_device, allocator, wave) catch return self;
        }

        self.ready = true;
        return self;
    }

    pub fn deinit(self: *WildernessSoundscape, audio_sounds: *z.sounds.SoundTable) void {
        for (self.loops) |snd| {
            z.sounds.unload(audio_sounds, snd);
        }
        for (self.sfx) |snd| {
            z.sounds.unload(audio_sounds, snd);
        }
        self.ready = false;
        self.loops_started = false;
    }

    /// Record the first user key/pointer gesture so browser `AudioContext` autoplay policies
    /// never silence ambient loops before unlocking.
    pub fn noteUserGesture(self: *WildernessSoundscape) void {
        self.unlocked = true;
    }

    /// Advance exponential gain slewing across all 6 ambient wilderness loops.
    pub fn stepAmbient(
        self: *WildernessSoundscape,
        audio_sounds: *z.sounds.SoundTable,
        master_volume: f32,
        ambient_volume: f32,
        targets: AmbientMixTargets,
        dt: f32,
    ) void {
        if (!self.ready or !self.unlocked) {
            return;
        }
        if (!self.loops_started) {
            for (self.loops) |snd| {
                z.sounds.setVolume(audio_sounds, snd, 0.0);
                z.sounds.play(audio_sounds, snd);
            }
            self.loops_started = true;
        }

        const scale: f32 = clamp01(master_volume) * clamp01(ambient_volume);
        const desired = [LoopKind.count]f32{
            clamp01(targets.fire_intensity) * 0.52 * scale,
            clamp01(targets.wind_level) * 0.34 * scale,
            clamp01(targets.brook_level) * 0.32 * scale,
            clamp01(targets.rain_level) * 0.36 * scale,
            clamp01(targets.birds_level) * 0.24 * scale,
            clamp01(targets.crickets_level) * 0.22 * scale,
        };
        const slew: f32 = 1.0 - exp(-clamp(dt, 0.001, 0.25) * 8.0);
        var i: usize = 0;
        while (i < LoopKind.count) : (i += 1) {
            const next_gain: f32 = self.current_gains[i] + (desired[i] - self.current_gains[i]) * slew;
            if (@abs(next_gain - self.current_gains[i]) > 0.0005) {
                self.current_gains[i] = next_gain;
                z.sounds.setVolume(audio_sounds, self.loops[i], next_gain);
            }
        }
        // Modulate fire crackle pitch slightly deeper for roaring campfires vs crackling kindling.
        const fire_pitch: f32 = 1.08 - clamp01(targets.fire_intensity) * 0.16;
        z.sounds.setPitch(audio_sounds, self.loops[@backingInt(LoopKind.fire_crackle)], fire_pitch);
    }

    /// Play one procedural wilderness SFX scaled by `master_volume * sfx_volume` at `pitch`.
    pub fn playSfx(
        self: *WildernessSoundscape,
        audio_sounds: *z.sounds.SoundTable,
        kind: SfxKind,
        master_volume: f32,
        sfx_volume: f32,
        pitch: f32,
    ) void {
        if (!self.ready) {
            return;
        }
        const gain: f32 = clamp01(master_volume) * clamp01(sfx_volume);
        if (gain <= 0.002) {
            return;
        }
        const snd: z.Sound = self.sfx[@backingInt(kind)];
        z.sounds.setVolume(audio_sounds, snd, gain);
        z.sounds.setPitch(audio_sounds, snd, clamp(pitch, 0.65, 1.50));
        z.sounds.play(audio_sounds, snd);
    }
} else struct {};

// ============================================================================
// Milestone B4 Procedural Audio Verification Tests
// ============================================================================

test "B4.4 procedural wilderness loops and SFX are finite, bounded, energetic, and seam-continuous" {
    const loop_buf: []f32 = try testing_allocator.alloc(f32, loop_frames);
    defer testing_allocator.free(loop_buf);

    var li: usize = 0;
    while (li < LoopKind.count) : (li += 1) {
        const kind: LoopKind = @fromBackingInt(@intCast(li));
        try generateLoopPcm(testing_allocator, kind, loop_buf);
        var energy: f64 = 0.0;
        for (loop_buf) |sample| {
            try expect(sample == sample);
            try expect(sample >= -1.0 and sample <= 1.0);
            energy += @as(f64, sample) * @as(f64, sample);
        }
        const rms: f64 = @sqrt(energy / _f64(loop_buf.len));
        try expect(rms > 0.002);
        var max_interior_step: f32 = 0.0;
        var k: usize = 1;
        while (k < loop_buf.len) : (k += 1) {
            max_interior_step = @max(max_interior_step, @abs(loop_buf[k] - loop_buf[k - 1]));
        }
        var dc_sum: f64 = 0.0;
        for (loop_buf) |s| {
            dc_sum += @as(f64, s);
        }
        try expect(@abs(dc_sum / _f64(loop_buf.len)) < 0.01);
        var head_e: f64 = 0.0;
        var tail_e: f64 = 0.0;
        var w_i: usize = 0;
        while (w_i < 512) : (w_i += 1) {
            const hs: f64 = @as(f64, loop_buf[w_i]);
            const ts: f64 = @as(f64, loop_buf[loop_buf.len - 1 - w_i]);
            head_e += hs * hs;
            tail_e += ts * ts;
        }
        const head_rms: f64 = @sqrt(head_e / 512.0);
        const tail_rms: f64 = @sqrt(tail_e / 512.0);
        // Verify equal-power crossfade introduces zero artificial step or loudness jump at loop wrap.
        try expect(@abs(loop_buf[0] - loop_buf[loop_buf.len - 1]) <= max_interior_step + 0.01);
        try expect(@abs(head_rms - tail_rms) < 0.25);
    }

    var sfx_scratch: [12_000]f32 = @splat(0.0);
    var si: usize = 0;
    while (si < SfxKind.count) : (si += 1) {
        const kind: SfxKind = @fromBackingInt(@intCast(si));
        const slice: []f32 = sfx_scratch[0..kind.frameCount()];
        generateSfxPcm(kind, slice);
        var peak: f32 = 0.0;
        for (slice) |sample| {
            try expect(sample == sample);
            try expect(sample >= -1.0 and sample <= 1.0);
            peak = @max(peak, @abs(sample));
        }
        try expect(peak > 0.03);
    }
}
