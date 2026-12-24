//! examples/cubyz/shaders/shadow_map.zig - how much of the sun or the moon comes through to a place.
//!
//! The land casts its shadows into a map of 1024 x 1024 depths, seen from the light (`WorldRenderer.renderWorld` in
//! `renderer.zig` draws it). The land's shader reads it, and so does that of everything that moves: a stick on the
//! ground, a falling tree and whoever walks by lie in the same shade as the ground beside them.
//!
//! The map covers a box around the eye, and a shadow that stopped at the box's sides would end in straight lines on the
//! ground. So it stays in a rounded body that touches the six sides, and fades out over the last 15 %. Along the light
//! the body is blunt, by the fourth power of the depth, so that the shadows far below someone who flies stay whole.

const std = @import("std");
const zm = @import("zm");
const Vec = zm.Vec;
const _f32 = zm._f32;
const clamp01 = zm.clamp01;
const lerp = zm.lerp;
const sqrt = zm.sqrt;
const vec4 = zm.vec4;

const expect = std.testing.expect;
const expectApproxEqAbs = std.testing.expectApproxEqAbs;
const expectEqual = std.testing.expectEqual;

/// Where a place lies in the map.
pub const MapPlace = struct {
    /// Across the map, from 0 to 1.
    u: f32,
    v: f32,
    /// How far from the light, from 0 to 1. A smaller depth in the map casts a shadow on the place.
    depth: f32,
    /// How much a shadow counts here: 1 inside the body, 0 outside of it.
    strength: f32,
};

/// `clip` is the place as the light's camera sees it: x and y from -1 to 1, z from 0 to 1.
pub fn placeOf(clip: Vec) MapPlace {
    const from_middle: f32 = clip[2] * 2.0 - 1.0;
    const squared: f32 = from_middle * from_middle;
    const radius: f32 = sqrt(clip[0] * clip[0] + clip[1] * clip[1] + squared * squared);
    return .{
        .u = clip[0] * 0.5 + 0.5,
        .v = 1.0 - (clip[1] * 0.5 + 0.5),
        .depth = clip[2],
        .strength = clamp01((1.0 - radius) / 0.15),
    };
}

/// How much light comes through, from 0 to 1. `depths` are the four texels around the place. `bias` moves the place
/// toward the light: a face must not lie in its own shadow.
pub fn lightThrough(place: MapPlace, depths: Vec, bias: f32) f32 {
    const depth: f32 = place.depth - bias;
    const first: f32 = if (depth > depths[0]) 0.0 else 1.0;
    const second: f32 = if (depth > depths[1]) 0.0 else 1.0;
    const third: f32 = if (depth > depths[2]) 0.0 else 1.0;
    const fourth: f32 = if (depth > depths[3]) 0.0 else 1.0;
    return lerp(1.0, (first + second + third + fourth) * 0.25, place.strength);
}

test "what stands nearer to the light darkens a place, and the map's shadows end softly" {
    const middle: MapPlace = placeOf(vec4(0.0, 0.0, 0.5, 1.0));
    try expectEqual(0.5, middle.u);
    try expectEqual(0.5, middle.v);
    try expectEqual(1.0, middle.strength);
    try expectEqual(0.0, lightThrough(middle, vec4(0.2, 0.2, 0.2, 0.2), 0.002));
    try expectEqual(1.0, lightThrough(middle, vec4(0.8, 0.8, 0.8, 0.8), 0.002));
    try expectEqual(0.75, lightThrough(middle, vec4(0.8, 0.2, 0.8, 0.8), 0.002));
    // Its own depth, a little off, is no shadow.
    try expectEqual(1.0, lightThrough(middle, vec4(0.499, 0.499, 0.499, 0.499), 0.002));

    // The upper edge of the map is what the light sees at the top.
    const up: MapPlace = placeOf(vec4(0.5, 0.9, 0.5, 1.0));
    try expectApproxEqAbs(0.75, up.u, 1.0e-6);
    try expectApproxEqAbs(0.05, up.v, 1.0e-6);
    // No step on the way out: a shadow is whole well inside, half there halfway, and gone at the side.
    var before: f32 = 0.0;
    for (0..101) |step| {
        const across: f32 = _f32(step) / 100.0;
        const light: f32 = lightThrough(placeOf(vec4(across, 0.0, 0.5, 1.0)), vec4(0.0, 0.0, 0.0, 0.0), 0.0);
        try expect(light >= before and light - before < 0.08);
        before = light;
    }
    try expectEqual(1.0, before);
}
