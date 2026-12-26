//! examples/cubyz/quality_scaler.zig - auto-60fps hysteresis dynamic quality governor.
//!
//! Keeps Outfirst Trails smooth across mobile WebGPU (Adreno/Apple) and desktop Vulkan GPUs by
//! monitoring an asymmetric EMA frame time (preferring GPU timestamp ms when reported, falling back
//! to whole-frame ms with spike clamping) and stepping cleanly through five discrete quality tiers:
//!
//!   - `ultra`       (1.00x res, 8 cloud steps, 18 god-ray steps, 1.00x flora/trunks, 1.00x weather)
//!   - `high`        (0.90x res, 7 cloud steps, 14 god-ray steps, 0.80x flora/trunks, 0.85x weather)
//!   - `balanced`    (0.80x res, 6 cloud steps, 12 god-ray steps, 0.60x flora/trunks, 0.65x weather)
//!   - `performance` (0.70x res, 5 cloud steps, 10 god-ray steps, 0.42x flora/trunks, 0.50x weather)
//!   - `minimal`     (0.60x res, 4 cloud steps,  8 god-ray steps, 0.25x flora/trunks, 0.35x weather)
//!
//! Design invariants:
//!   - Generous deadband around 60 fps (`13.8 .. 18.2 ms`) prevents visible thrashing.
//!   - Asymmetric cooldowns (`0.85 s` sustained overload to step down; `3.2 s` sustained headroom to
//!     step up) + spike clamp (`<= 100 ms`) keep single OS hiccups / window drags from dropping quality.
//!   - Resolution multipliers are quantized to `0.05` steps matching `WorldRenderer`'s `1/20` render-target
//!     quantization so HDR textures never churn per frame.
//!   - Pauses automatically during `frame_costs` benchmarks and deterministic headless captures unless
//!     explicitly overridden via `/quality <auto|ultra|high|balanced|perf|min>`.
//!
//! Pure CPU module with zero GPU/UI imports (compiles on server and client alike).
//! Licensed under GNU GPLv3 (see `examples/cubyz/LICENSE`).

const std = @import("std");
const expect = std.testing.expect;
const expectApproxEqAbs = std.testing.expectApproxEqAbs;
const expectEqual = std.testing.expectEqual;

const zm = @import("zm");
const clamp = zm.clamp;
const exp = zm.exp;
const lerp = zm.lerp;

const world_sim = @import("world_sim.zig");

/// Target 60 fps frame budget and hysteresis deadband thresholds in milliseconds.
pub const target_frame_ms: f32 = 16.67;
pub const step_down_ms: f32 = 18.20;
pub const step_up_ms: f32 = 13.80;
/// Sustained overload/headroom windows before stepping one tier down or up (seconds).
pub const down_cooldown_s: f32 = 0.85;
pub const up_cooldown_s: f32 = 3.20;
/// Ignore warm-up frames right after launching a world so chunk-streaming bursts don't force minimal tier.
pub const warmup_s: f32 = 2.00;
/// Clamp single-frame stalls (alt-tab, browser tab switch, dialog pause) before updating the EMA.
pub const max_sample_ms: f32 = 100.0;

/// Five crisp, progressive visual quality tiers ordered from richest (`ultra`) to lightest (`minimal`).
pub const QualityTier = enum(u8) {
    ultra = 0,
    high = 1,
    balanced = 2,
    performance = 3,
    minimal = 4,

    pub fn label(self: QualityTier) []const u8 {
        return switch (self) {
            .ultra => "ultra",
            .high => "high",
            .balanced => "balanced",
            .performance => "perf",
            .minimal => "min",
        };
    }

    fn stepDown(self: QualityTier) QualityTier {
        return switch (self) {
            .ultra => .high,
            .high => .balanced,
            .balanced => .performance,
            .performance, .minimal => .minimal,
        };
    }

    fn stepUp(self: QualityTier) QualityTier {
        return switch (self) {
            .ultra, .high => .ultra,
            .balanced => .high,
            .performance => .balanced,
            .minimal => .performance,
        };
    }
};

/// Immutable per-frame visual quality dials consumed directly by `WorldRenderer`, `FloraOverlayRenderer`,
/// `WeatherRenderer`, `sky_dome_fs`, and `god_rays_fs`.
pub const QualityBudgets = struct {
    tier: QualityTier = .ultra,
    /// Quantized multiplier (`0.60 .. 1.00` in `0.05` steps) applied onto user resolution scale.
    resolution_mul: f32 = 1.00,
    /// 3D volumetric cumulus raymarch step count (`4 .. 8`).
    cloud_steps: f32 = 8.0,
    /// Quarter-res hybrid 3D shadow-map volumetric god-ray step count (`8 .. 18`).
    god_ray_steps: f32 = 18.0,
    /// Multiplier on Wave 3 meadow grass, wildflowers, canopy boughs & cylindrical trunk budgets/horizons.
    flora_density: f32 = 1.00,
    /// Multiplier on Wave 2/4 GPU-instanced weather, firefly & ember particle counts.
    weather_density: f32 = 1.00,
    /// Directional sun/moon shadow-map refresh cadence (`1` every update, `2` alternating frames under heavy load).
    shadow_stride: u32 = 1,

    /// Return the calibrated rendering budgets for `tier`.
    pub fn forTier(tier: QualityTier) QualityBudgets {
        return switch (tier) {
            .ultra => .{
                .tier = .ultra,
                .resolution_mul = 1.00,
                .cloud_steps = 8.0,
                .god_ray_steps = 18.0,
                .flora_density = 1.00,
                .weather_density = 1.00,
                .shadow_stride = 1,
            },
            .high => .{
                .tier = .high,
                .resolution_mul = 0.90,
                .cloud_steps = 7.0,
                .god_ray_steps = 14.0,
                .flora_density = 0.80,
                .weather_density = 0.85,
                .shadow_stride = 1,
            },
            .balanced => .{
                .tier = .balanced,
                .resolution_mul = 0.80,
                .cloud_steps = 6.0,
                .god_ray_steps = 12.0,
                .flora_density = 0.60,
                .weather_density = 0.65,
                .shadow_stride = 1,
            },
            .performance => .{
                .tier = .performance,
                .resolution_mul = 0.70,
                .cloud_steps = 5.0,
                .god_ray_steps = 10.0,
                .flora_density = 0.42,
                .weather_density = 0.50,
                .shadow_stride = 2,
            },
            .minimal => .{
                .tier = .minimal,
                .resolution_mul = 0.60,
                .cloud_steps = 4.0,
                .god_ray_steps = 8.0,
                .flora_density = 0.25,
                .weather_density = 0.35,
                .shadow_stride = 2,
            },
        };
    }
};

/// Stateful EMA hysteresis quality governor owned by `ClientApp.AppState` (zero globals, zero allocations).
pub const QualityScaler = struct {
    tier: QualityTier = .ultra,
    ema_ms: f32 = target_frame_ms,
    warmup_elapsed_s: f32 = 0.0,
    overload_s: f32 = 0.0,
    headroom_s: f32 = 0.0,
    last_mode: world_sim.ServerWorld.QualityMode = .auto,
    last_cmd_seq: u32 = 0,
    initialized: bool = false,

    /// Reset timers and start cleanly at `ultra` (or `high` on touch/mobile displays) when entering a world.
    pub fn reset(self: *QualityScaler, is_touch_device: bool) void {
        self.* = .{
            .tier = if (is_touch_device) .high else .ultra,
            .ema_ms = target_frame_ms,
            .initialized = true,
        };
    }

    /// Map explicit `/quality` mode to its locked tier, or `null` when `.auto`.
    pub fn lockedTier(mode: world_sim.ServerWorld.QualityMode) ?QualityTier {
        return switch (mode) {
            .auto => null,
            .ultra => .ultra,
            .high => .high,
            .balanced => .balanced,
            .performance => .performance,
            .minimal => .minimal,
        };
    }

    /// Advance the governor by one rendered frame and return the active `QualityBudgets`.
    /// When `paused` is true (during `frame_costs` trials or deterministic headless runs), `.auto` stays
    /// cleanly frozen without reacting to CPU software-rasterizer timings while manual `/quality` still works.
    pub fn step(
        self: *QualityScaler,
        mode: world_sim.ServerWorld.QualityMode,
        cmd_seq: u32,
        whole_ms: f32,
        gpu_ms: f32,
        paused: bool,
    ) QualityBudgets {
        if (!self.initialized) {
            self.initialized = true;
            self.ema_ms = target_frame_ms;
        }
        if (mode != self.last_mode or cmd_seq != self.last_cmd_seq) {
            self.last_mode = mode;
            self.last_cmd_seq = cmd_seq;
            self.overload_s = 0.0;
            self.headroom_s = 0.0;
            if (lockedTier(mode)) |forced| {
                self.tier = forced;
            }
        }
        if (lockedTier(mode)) |forced| {
            self.tier = forced;
            return QualityBudgets.forTier(forced);
        }
        if (paused) {
            return QualityBudgets.forTier(self.tier);
        }

        // Reject zero/negative or huge pause stalls before updating the EMA.
        const raw_ms: f32 = if (gpu_ms > 0.5) @max(gpu_ms, whole_ms * 0.65) else whole_ms;
        if (raw_ms <= 0.1) {
            return QualityBudgets.forTier(self.tier);
        }
        const sample_ms: f32 = clamp(raw_ms, 1.0, max_sample_ms);
        const dt_s: f32 = clamp(whole_ms * 0.001, 0.001, 0.10);

        if (self.warmup_elapsed_s < warmup_s) {
            self.warmup_elapsed_s += dt_s;
            self.ema_ms = lerp(self.ema_ms, sample_ms, 0.08);
            return QualityBudgets.forTier(self.tier);
        }

        // Fast-reacting downward EMA (`tau ~ 0.25 s`) vs. smooth upward EMA (`tau ~ 0.60 s`).
        const tau_s: f32 = if (sample_ms > self.ema_ms) 0.25 else 0.60;
        const alpha: f32 = 1.0 - exp(-dt_s / tau_s);
        self.ema_ms = lerp(self.ema_ms, sample_ms, alpha);

        if (self.ema_ms > step_down_ms) {
            self.overload_s += dt_s;
            self.headroom_s = 0.0;
            if (self.overload_s >= down_cooldown_s) {
                self.tier = self.tier.stepDown();
                self.overload_s = 0.0;
                // Re-center EMA near target so the new lighter tier gets a clean measurement window.
                self.ema_ms = target_frame_ms;
            }
        } else if (self.ema_ms < step_up_ms) {
            self.headroom_s += dt_s;
            self.overload_s = 0.0;
            if (self.headroom_s >= up_cooldown_s) {
                self.tier = self.tier.stepUp();
                self.headroom_s = 0.0;
                self.ema_ms = target_frame_ms;
            }
        } else {
            // Inside the `[13.8 .. 18.2] ms` 60 fps deadband: decay accumulators smoothly to prevent drift.
            self.overload_s = @max(self.overload_s - dt_s * 2.0, 0.0);
            self.headroom_s = @max(self.headroom_s - dt_s * 2.0, 0.0);
        }

        return QualityBudgets.forTier(self.tier);
    }
};

test "quality_scaler: steady 60fps stays locked at ultra and ignores single OS stutter spikes" {
    var scaler: QualityScaler = .{};
    scaler.reset(false);

    // 4 seconds of steady 60 fps (`16.2 ms`) stays cleanly at ultra.
    var i: usize = 0;
    while (i < 240) : (i += 1) {
        const b: QualityBudgets = scaler.step(.auto, 0, 16.2, 15.0, false);
        try expectEqual(QualityTier.ultra, b.tier);
    }

    // One huge 250 ms browser tab-switch / OS stutter must NOT drop tier.
    const after_spike: QualityBudgets = scaler.step(.auto, 0, 250.0, 0.0, false);
    try expectEqual(QualityTier.ultra, after_spike.tier);
    var settle: usize = 0;
    while (settle < 40) : (settle += 1) {
        _ = scaler.step(.auto, 0, 16.0, 14.8, false);
    }
    try expectEqual(QualityTier.ultra, scaler.tier);
}

test "quality_scaler: sustained overload steps smoothly down and sustained headroom recovers cleanly" {
    var scaler: QualityScaler = .{};
    scaler.reset(false);

    // Warm up at 16 ms for 2.2 s.
    var w: usize = 0;
    while (w < 140) : (w += 1) {
        _ = scaler.step(.auto, 0, 16.0, 15.5, false);
    }
    try expectEqual(QualityTier.ultra, scaler.tier);

    // Sustained heavy mobile load (`28 ms` -> ~35 fps) steps smoothly down through tiers.
    var heavy: usize = 0;
    while (heavy < 260) : (heavy += 1) {
        _ = scaler.step(.auto, 0, 28.0, 27.5, false);
    }
    try expect(@backingInt(scaler.tier) >= @backingInt(QualityTier.performance));
    const low_b: QualityBudgets = .forTier(scaler.tier);
    try expect(low_b.resolution_mul <= 0.701);
    try expect(low_b.cloud_steps <= 5.01);
    try expect(low_b.flora_density <= 0.45);

    // Sustained fast frames (`9.5 ms`) recover smoothly back up to `ultra`.
    var fast: usize = 0;
    while (fast < 2000) : (fast += 1) {
        _ = scaler.step(.auto, 0, 9.5, 8.5, false);
    }
    try expectEqual(QualityTier.ultra, scaler.tier);
    try expectApproxEqAbs(@as(f32, 1.0), QualityBudgets.forTier(scaler.tier).resolution_mul, 0.001);
}

test "quality_scaler: manual /quality overrides work immediately and paused headless stays frozen" {
    var scaler: QualityScaler = .{};
    scaler.reset(false);

    // Paused (headless llvmpipe at 250 ms/frame) keeps `.auto` crisp at `.ultra`.
    var h: usize = 0;
    while (h < 120) : (h += 1) {
        const b: QualityBudgets = scaler.step(.auto, 0, 250.0, 240.0, true);
        try expectEqual(QualityTier.ultra, b.tier);
    }

    // Explicit `/quality perf` switches immediately even while paused.
    const perf: QualityBudgets = scaler.step(.performance, 1, 16.0, 15.0, true);
    try expectEqual(QualityTier.performance, perf.tier);
    try expectApproxEqAbs(@as(f32, 0.70), perf.resolution_mul, 0.001);
    try expectEqual(@as(u32, 2), perf.shadow_stride);

    // Explicit `/quality ultra` restores full fidelity immediately.
    const ultra: QualityBudgets = scaler.step(.ultra, 2, 16.0, 15.0, false);
    try expectEqual(QualityTier.ultra, ultra.tier);
    try expectApproxEqAbs(@as(f32, 8.0), ultra.cloud_steps, 0.001);
    try expectApproxEqAbs(@as(f32, 18.0), ultra.god_ray_steps, 0.001);
}
