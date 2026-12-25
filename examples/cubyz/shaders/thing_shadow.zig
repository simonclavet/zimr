//! examples/cubyz/shaders/thing_shadow.zig - the shadows of what is no part of the land: a tree that falls, a log in
//! the grass, animals, whoever walks by.
//!
//! The land's shadow map rests while nothing changes on the land (`land_draws.isShadowDue`), so nothing that moves can
//! stand in it. What moves has a map of its own, drawn anew in every frame (`ThingShadows` in `renderer.zig`). It
//! shows the middle of the land's map, 48 m wide, twice as large: a stick is thinner than a texel of that one. Only
//! the shaders with the light that bounces read it (`bounced_light.zig`).
//!
//! The map is as deep as the land's, 160 m, and one byte would know that depth to half a meter. So a depth is written
//! in two parts of a byte each, and is right to a millimeter or two.

const std = @import("std");
const zm = @import("zm");
const Vec = zm.Vec;
const _f32 = zm._f32;
const clamp01 = zm.clamp01;
const floor = zm.floor;
const lerp = zm.lerp;
const sqrt = zm.sqrt;
const vec4 = zm.vec4;
const shadow_map = @import("shadow_map.zig");
const MapPlace = shadow_map.MapPlace;

const expect = std.testing.expect;
const expectApproxEqAbs = std.testing.expectApproxEqAbs;
const expectEqual = std.testing.expectEqual;

/// How much larger than in the land's map things stand in this one.
pub const times_larger: f32 = 2.0;
/// How deep both maps are, in meters (`renderer.sun_shadow_depth_m`).
pub const map_depth_m: f32 = 160.0;

/// The steps of a byte.
const steps: f32 = 255.0;

/// A depth from 0 to 1 as the map holds it: whole steps in red, and in green what is left of one.
pub fn packDepth(depth: f32) Vec {
    const scaled: f32 = depth * steps;
    const whole: f32 = floor(scaled);
    return vec4(whole / steps, scaled - whole, 0.0, 1.0);
}

/// The depth that a texel of the map holds. One that nothing was drawn on, all 1, lies behind everything.
pub fn unpackDepth(texel: Vec) f32 {
    return texel[0] + texel[1] / steps;
}

/// Where a place of the land's map lies in this one. The shadows end softly before the map does, in a circle.
pub fn placeOf(in_land_map: MapPlace) MapPlace {
    const across: f32 = (in_land_map.u - 0.5) * times_larger;
    const down: f32 = (in_land_map.v - 0.5) * times_larger;
    const from_middle: f32 = 2.0 * sqrt(across * across + down * down);
    return .{
        .u = across + 0.5,
        .v = down + 0.5,
        .depth = in_land_map.depth,
        .strength = clamp01((1.0 - from_middle) / 0.15),
    };
}

/// The four texels around a place: where their middles are, across and down the map, and how much the right and the
/// lower ones count.
pub const Texels = struct {
    left: f32,
    right: f32,
    upper: f32,
    lower: f32,
    right_share: f32,
    lower_share: f32,
};

/// `width` is that of a texel, as a part of the map.
pub fn texelsAround(place: MapPlace, width: f32) Texels {
    const across: f32 = place.u / width - 0.5;
    const down: f32 = place.v / width - 0.5;
    return .{
        .left = clamp01((floor(across) + 0.5) * width),
        .right = clamp01((floor(across) + 1.5) * width),
        .upper = clamp01((floor(down) + 0.5) * width),
        .lower = clamp01((floor(down) + 1.5) * width),
        .right_share = across - floor(across),
        .lower_share = down - floor(down),
    };
}

/// How much light comes through to a place, from 0 to 1. `depths` are those of the texels around it: left and right
/// above, left and right below. Each counts the more the nearer it is, so a shadow ends in a slope and not in stairs.
/// `bias` moves the place toward the light.
pub fn lightThrough(
    place: MapPlace,
    around: Texels,
    depths: Vec,
    bias: f32,
) f32 {
    const depth: f32 = place.depth - bias;
    const upper_left: f32 = if (depth > depths[0]) 0.0 else 1.0;
    const upper_right: f32 = if (depth > depths[1]) 0.0 else 1.0;
    const lower_left: f32 = if (depth > depths[2]) 0.0 else 1.0;
    const lower_right: f32 = if (depth > depths[3]) 0.0 else 1.0;
    const above: f32 = lerp(upper_left, upper_right, around.right_share);
    const below: f32 = lerp(lower_left, lower_right, around.right_share);
    return lerp(1.0, lerp(above, below, around.lower_share), place.strength);
}

/// How far a face of a thing is moved toward the light, in the map's depth, or it would lie in its own shadow: 6 cm,
/// and more the flatter the light falls on it. The land needs none of it, since it is not in the map.
pub fn biasOf(facing: f32) f32 {
    return (0.06 + 0.3 * (1.0 - facing)) / map_depth_m;
}

test "a depth keeps its millimeters in two bytes" {
    // A byte of a texel: nothing below 0 or above 1 is left in it.
    const stored = struct {
        fn stored(part: f32) f32 {
            return floor(clamp01(part) * steps + 0.5) / steps;
        }
    }.stored;
    for (0..10_000) |step| {
        const depth: f32 = _f32(step) / 9_999.0;
        const texel: Vec = packDepth(depth);
        const kept: f32 = unpackDepth(vec4(stored(texel[0]), stored(texel[1]), 0.0, 1.0));
        try expect(@abs(kept - depth) * map_depth_m < 0.002);
    }
    try expect(unpackDepth(vec4(1.0, 1.0, 1.0, 1.0)) > 1.0);
}

test "a shadow ends in a slope of one texel" {
    const width: f32 = 1.0 / 1024.0;
    // Of the texels around a place on a line between two middles, the ones to the left lie in the shadow.
    const depths: Vec = vec4(0.2, 0.8, 0.2, 0.8);
    var before: f32 = -1.0;
    for (0..11) |step| {
        const share: f32 = _f32(step) * 0.099;
        const place: MapPlace =
            .{ .u = (300.5 + share) * width, .v = 200.5 * width, .depth = 0.5, .strength = 1.0 };
        const around: Texels = texelsAround(place, width);
        try expectApproxEqAbs(300.5 * width, around.left, 1.0e-6);
        try expectApproxEqAbs(301.5 * width, around.right, 1.0e-6);
        const light: f32 = lightThrough(place, around, depths, 0.0);
        try expectApproxEqAbs(share, light, 0.001);
        try expect(light > before);
        before = light;
    }
    // Down the map it is the same, and toward the light nothing darkens it.
    const place: MapPlace = .{ .u = 300.5 * width, .v = 200.75 * width, .depth = 0.5, .strength = 1.0 };
    const around: Texels = texelsAround(place, width);
    try expectApproxEqAbs(0.25, lightThrough(place, around, vec4(0.2, 0.2, 0.8, 0.8), 0.0), 0.001);
    try expectEqual(1.0, lightThrough(place, around, vec4(0.2, 0.2, 0.2, 0.2), 0.31));
    // Where the map's shadows end, nothing is left of them.
    const at_the_end: MapPlace = .{ .u = 0.5, .v = 0.5, .depth = 0.5, .strength = 0.0 };
    try expectEqual(1.0, lightThrough(at_the_end, around, vec4(0.2, 0.2, 0.2, 0.2), 0.0));
}

test "no face of a thing lies in its own shadow while a fourth of the light or more falls on it" {
    // The middles of the four texels that are read lie up to one texel away, across and down.
    const texel_m: f32 = 48.0 / 1024.0;
    const farthest_m: f32 = texel_m * sqrt(2.0);
    for (25..101) |percent| {
        const facing: f32 = _f32(percent) * 0.01;
        const slope: f32 = sqrt(1.0 - facing * facing) / facing;
        try expect(biasOf(facing) * map_depth_m > farthest_m * slope);
    }
}

test "the map shows the middle of the land's, and its shadows end before it does" {
    const middle: MapPlace = placeOf(shadow_map.placeOf(vec4(0.0, 0.0, 0.3, 1.0)));
    try expectEqual(0.5, middle.u);
    try expectEqual(0.5, middle.v);
    try expectEqual(0.3, middle.depth);
    try expectEqual(1.0, middle.strength);
    // A quarter of the way to the right side of the land's map is half of the way here; and up is up.
    const aside: MapPlace = placeOf(shadow_map.placeOf(vec4(0.25, 0.25, 0.3, 1.0)));
    try expectApproxEqAbs(0.75, aside.u, 1.0e-6);
    try expectApproxEqAbs(0.25, aside.v, 1.0e-6);
    try expectEqual(1.0, aside.strength);
    // At this map's side, and in the land's beyond it, nothing is left of a shadow.
    for ([_]f32{ 0.5, 0.6, 0.9 }) |across| {
        try expectEqual(0.0, placeOf(shadow_map.placeOf(vec4(across, 0.0, 0.3, 1.0))).strength);
    }
}
