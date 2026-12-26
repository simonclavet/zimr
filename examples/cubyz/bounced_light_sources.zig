//! examples/cubyz/bounced_light_sources.zig - what shines in the game, in the numbers of the light that bounces.
//!
//! The game multiplies the colors of its pictures, as the screen shows them, with a brightness. Rays add up light, and
//! light is the square of such a brightness (`shaders/bounced_light.zig` says why). Here the one becomes the other, so
//! that open ground is as bright with the light that bounces as without it: in the sun, in the shade and by the moon;
//! and a fire is as bright two meters away.
//!
//! Nothing here asks the GPU, so the tests run without one.
//!
//! Part of the Cubyz example, licensed under GNU GPLv3 (see `examples/cubyz/LICENSE`).

const std = @import("std");
const expect = std.testing.expect;
const expectApproxEqAbs = std.testing.expectApproxEqAbs;
const expectApproxEqRel = std.testing.expectApproxEqRel;

const zm = @import("zm");
const _f32 = zm._f32;
const clamp = zm.clamp;
const distance = zm.distance;
const lerp = zm.lerp;
const max = zm.max;
const min = zm.min;
const sinTurns = zm.sinTurns;
const splat = zm.splat;
const sqrt = zm.sqrt;
const vec = zm.vec;
const Vec = zm.Vec;

const backcountry = @import("backcountry.zig");
const brightness = @import("shaders/daylight.zig");
const voxel = @import("voxel.zig");

const ClusteredFireLight = backcountry.ClusteredFireLight;
pub const most_fires: usize = backcountry.max_clustered_fire_lights;

// ---- Sun, moon and sky ----

/// The sky at some hour, as the game's shaders are told of it (`evaluateAtmosphere` in `renderer.zig`).
pub const Hour = struct {
    /// To the sun, or to the moon by night; one long.
    toward_light: Vec,
    is_moon: bool,
    sun_color: Vec,
    sky_ambient: Vec,
    zenith_color: Vec,
    horizon_color: Vec,
    day_brightness: f32,
};

/// The light of such a sky.
pub const Daylight = struct {
    /// On a face turned right at the sun, or at the moon by night.
    straight: Vec,
    /// From straight above, and from the horizon. Between them it changes as `skyLight` in the kernels has it.
    zenith: Vec,
    horizon: Vec,

    /// Lower than this the sun is as strong as here: what it gives to level ground no longer says how strong it is.
    const lowest_light: f32 = 0.2;
    /// The horizon is so many times brighter than the zenith at most, and at least, whatever the colors of the dome.
    const most_contrast: f32 = 4.0;
    /// How much of the light on open ground comes from the zenith's color, and how much from the horizon's.
    const zenith_share: f32 = 0.8;

    pub fn of(hour: Hour) Daylight {
        // How bright open ground is in the shade, and in the sun.
        const shade: Vec =
            hour.sky_ambient * splat((brightness.without_sky + brightness.whole_sky) * hour.day_brightness);
        const facing: Vec = if (hour.is_moon) moon: {
            const color: Vec =
                vec(brightness.moon_color[0], brightness.moon_color[1], brightness.moon_color[2]);
            break :moon color * splat(brightness.moon * (1.0 - hour.day_brightness));
        } else hour.sun_color * splat(brightness.sun * hour.day_brightness);
        const height: f32 = max(hour.toward_light[2], lowest_light);
        const lit: Vec = shade + facing * splat(height);
        const sky: Vec = shade * shade;

        // The dome is brighter at the horizon; what all of it gives to open ground stays the same.
        const root_of_contrast: Vec = hour.horizon_color / max(hour.zenith_color, splat(0.01));
        const contrast: Vec =
            clamp(root_of_contrast * root_of_contrast, splat(1.0 / most_contrast), splat(most_contrast));
        const zenith: Vec = sky / (splat(zenith_share) + contrast * splat(1.0 - zenith_share));
        return .{
            .straight = (lit * lit - sky) / splat(height),
            .zenith = zenith,
            .horizon = zenith * contrast,
        };
    }
};

// ---- Colors ----

/// How colorful the land shines back, beside its pictures: 1 as they are, 0 grey.
///
/// The game paints leaves and grass far brighter and greener than real ones, and in the woods light goes from leaf to
/// leaf several times. With the colors as they are the shade became a deep green, and brown trunks olive.
const colorfulness: f32 = 0.58;

/// What a block that is lit shines back with, for the mean color of its picture as light. The three channels together
/// keep their sum.
pub fn shinesBackWith(mean_color: Vec) Vec {
    const grey: Vec = splat((mean_color[0] + mean_color[1] + mean_color[2]) / 3.0);
    return lerp(grey, mean_color, colorfulness);
}

// ---- Fires ----

/// A fire as the rays take it.
pub const FireLight = struct {
    /// Its place and how far its flames reach from there, in blocks.
    place: Vec,
    size: f32,
    /// Its light a block away, in the mean of about a second.
    light: Vec,
    /// How bright it burns just now, beside that mean.
    flicker: f32,
};

/// The light, a block away, of a white fire whose strength in the game is 1. There its brightness falls off with the
/// distance in meters as `lightOfFire` in `shaders/land_shader.zig` has it, light with the square of the distance. Two
/// meters away both are alike.
const light_of_strength_one: f32 = blk: {
    const away_m: f32 = 2.0;
    const away: f32 = away_m * _f32(voxel.blocks_per_m);
    const bright: f32 = 1.0 / (1.0 + 0.26 * away_m * away_m);
    break :blk away * away * bright * bright;
};

/// THE FIRES FROM FRAME TO FRAME. In the game the flicker is part of a fire's strength. The light that bounces is
/// gathered over many frames, so it wants the mean strength, and the flicker beside it.
pub const Fires = struct {
    const Burning = struct {
        place: Vec,
        /// Its strength, in the mean of about a second.
        strength: f32,
    };

    known: [most_fires]Burning = undefined,
    known_count: usize = 0,

    /// A fire is the same one if it burns no farther than this from where it did, in blocks.
    const same_fire: f32 = 3.0;
    /// The mean goes so far back, in seconds.
    const mean_s: f32 = 1.0;

    /// The fires of a frame, `seconds` after the one before. `offset` leads from a place in the game, times the blocks
    /// in a meter, to the light's.
    pub fn step(
        self: *Fires,
        lamps: []const ClusteredFireLight,
        offset: Vec,
        seconds: f32,
        out_fires: *[most_fires]FireLight,
    ) []const FireLight {
        const new_share: f32 = min(seconds / mean_s, 1.0);
        var burning: [most_fires]Burning = undefined;
        for (lamps, burning[0..lamps.len], out_fires[0..lamps.len]) |lamp, *out_burning, *out_fire| {
            const at_m: Vec = vec(lamp.local_pos[0], lamp.local_pos[1], lamp.local_pos[2]);
            const place: Vec = at_m * splat(_f32(voxel.blocks_per_m)) + offset;
            const strength: f32 = lerp(self.strengthAt(place) orelse lamp.intensity, lamp.intensity, new_share);
            out_burning.* = .{ .place = place, .strength = strength };
            const color: Vec = vec(lamp.color_rgb[0], lamp.color_rgb[1], lamp.color_rgb[2]);
            const flicker: f32 = lamp.intensity / max(strength, 1.0e-3);
            out_fire.* = .{
                .place = place,
                // The flames of a match are small.
                .size = 0.35 * strength,
                .light = color * color * splat(light_of_strength_one * strength * strength),
                .flicker = flicker * flicker,
            };
        }
        self.known = burning;
        self.known_count = lamps.len;
        return out_fires[0..lamps.len];
    }

    /// The mean strength of the nearest fire that burned there in the frame before.
    fn strengthAt(self: *const Fires, place: Vec) ?f32 {
        var nearest: f32 = same_fire;
        var strength: ?f32 = null;
        for (self.known[0..self.known_count]) |burning| {
            const away: f32 = distance(burning.place, place);
            if (away < nearest) {
                nearest = away;
                strength = burning.strength;
            }
        }
        return strength;
    }
};

// ============================================================================
// Tests
// ============================================================================

/// Noon, evening and night, with colors as the game has them.
const test_hours = [_]Hour{
    .{
        .toward_light = vec(0.48, 0.36, 0.8),
        .is_moon = false,
        .sun_color = vec(1.0, 0.96, 0.86),
        .sky_ambient = vec(0.42, 0.50, 0.64),
        .zenith_color = vec(0.22, 0.48, 0.88),
        .horizon_color = vec(0.64, 0.80, 0.94),
        .day_brightness = 1.0,
    },
    .{
        .toward_light = vec(0.96, 0.0, 0.28),
        .is_moon = false,
        .sun_color = vec(0.93, 0.7, 0.54),
        .sky_ambient = vec(0.38, 0.39, 0.48),
        .zenith_color = vec(0.25, 0.42, 0.62),
        .horizon_color = vec(0.72, 0.64, 0.6),
        .day_brightness = 0.85,
    },
    .{
        .toward_light = vec(-0.6, 0.0, 0.8),
        .is_moon = true,
        .sun_color = vec(0.28, 0.32, 0.45),
        .sky_ambient = vec(0.14, 0.17, 0.28),
        .zenith_color = vec(0.03, 0.05, 0.12),
        .horizon_color = vec(0.06, 0.08, 0.16),
        .day_brightness = 0.22,
    },
};

test "open ground is as bright with the light that bounces as without it" {
    for (test_hours) |hour| {
        const daylight: Daylight = .of(hour);
        // What the game's shader makes of it, on level ground (`shaders/land_shader.zig`).
        const shade: Vec = hour.sky_ambient * splat(0.74 * hour.day_brightness);
        const moon: Vec = vec(0.52, 0.66, 0.92) * splat(0.26 * (1.0 - hour.day_brightness));
        const sun: Vec = hour.sun_color * splat(0.76 * hour.day_brightness);
        const facing: Vec = if (hour.is_moon) moon else sun;

        // The sky's light added up over all directions, each by how it falls on the ground.
        var sky: Vec = splat(0.0);
        const steps: usize = 4000;
        for (0..steps) |step| {
            const up: f32 = (_f32(step) + 0.5) / _f32(steps);
            const from_there: Vec = lerp(daylight.horizon, daylight.zenith, sqrt(up));
            sky += from_there * splat(2.0 * up / _f32(steps));
        }
        inline for (0..3) |channel| {
            try expectApproxEqRel(shade[channel], sqrt(sky[channel]), 0.001);
            const in_sun: f32 = sqrt(sky[channel] + daylight.straight[channel] * hour.toward_light[2]);
            try expectApproxEqRel(shade[channel] + facing[channel] * hour.toward_light[2], in_sun, 0.001);
            try expect(daylight.horizon[channel] <= 4.001 * daylight.zenith[channel]);
        }
    }
}

test "the land shines back as much light as its pictures have, but less colorful" {
    const grass: Vec = vec(0.22, 0.53, 0.10);
    const back: Vec = shinesBackWith(grass);
    try expectApproxEqAbs(grass[0] + grass[1] + grass[2], back[0] + back[1] + back[2], 1.0e-5);
    try expect(back[1] < grass[1] and back[1] > back[0] and back[0] > back[2] and back[2] > grass[2]);
    const stone: Vec = shinesBackWith(vec(0.25, 0.25, 0.25));
    inline for (0..3) |channel| {
        try expectApproxEqAbs(0.25, stone[channel], 1.0e-6);
    }
}

test "a sun at the horizon is no stronger than one a little higher" {
    var hour: Hour = test_hours[1];
    hour.toward_light = vec(1.0, 0.0, 0.0);
    const low: Daylight = .of(hour);
    hour.toward_light = vec(sqrt(0.96), 0.0, 0.2);
    const higher: Daylight = .of(hour);
    inline for (0..3) |channel| {
        try expect(low.straight[channel] > 0.0);
        try expectApproxEqAbs(higher.straight[channel], low.straight[channel], 1.0e-5);
    }
}

test "a fire is as bright two meters away as the game has it, and its flicker stands beside its mean" {
    var fires: Fires = .{};
    var room: [most_fires]FireLight = undefined;
    const offset: Vec = vec(100.0, -40.0, 7.0);
    var mean_light: f32 = 0.0;
    var seen_flicker: [2]f32 = .{ 1.0, 1.0 };
    for (0..600) |frame| {
        // It burns stronger and weaker, four times in a second, and dances a little.
        const wave: f32 = sinTurns(4.0 * _f32(frame) / 60.0);
        const lamps = [_]ClusteredFireLight{
            // Another one that burns far away comes and goes before it in the list.
            .{ .local_pos = .{ 30.0, 0.0, 1.0 }, .radius_m = 9.0, .intensity = 1.0 },
            .{ .local_pos = .{ 2.0 + 0.04 * wave, 3.0, 1.0 }, .radius_m = 12.0, .intensity = 2.0 + 0.3 * wave },
        };
        const first: usize = (frame / 7) % 2;
        const all: []const FireLight = fires.step(lamps[first..], offset, 1.0 / 60.0, &room);
        const fire: FireLight = all[all.len - 1];
        try expectApproxEqAbs(3.0 * 2.0 + 100.0, fire.place[0], 0.2);
        try expectApproxEqAbs(3.0 * 3.0 - 40.0, fire.place[1], 1.0e-3);
        // The far one burns evenly, and each time it comes back it has its own strength at once.
        try expect(all.len == 1 or @abs(all[0].flicker - 1.0) < 1.0e-5);
        try expect(fire.size > 0.5 and fire.size < 1.0);
        if (frame >= 300) {
            mean_light += fire.light[0] / 300.0;
            seen_flicker = .{ min(seen_flicker[0], fire.flicker), max(seen_flicker[1], fire.flicker) };
            // The mean stands almost still, or the light would be told of a change again and again.
            try expectApproxEqRel(fires.known[all.len - 1].strength, 2.0, 0.03);
            // Together they are what the game says of this moment.
            const strength: f32 = lamps[1].intensity;
            const bright: f32 = strength / (1.0 + 0.26 * 4.0);
            try expectApproxEqRel(bright * bright, fire.light[0] * fire.flicker / 36.0, 0.001);
        }
    }
    try expectApproxEqRel(4.0 * light_of_strength_one, mean_light, 0.03);
    try expectApproxEqRel(0.85 * 0.85, seen_flicker[0], 0.05);
    try expectApproxEqRel(1.15 * 1.15, seen_flicker[1], 0.05);
}
