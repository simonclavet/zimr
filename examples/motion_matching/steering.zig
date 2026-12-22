//! examples/motion_matching/steering.zig - what the user's hands ask of the character, and the shadow under it (MM6):
//! the sticks - a gamepad's, the keys', the two drawn on the glass - read against the camera; which finger holds which
//! of them; what the camera's own fingers do; a capsule's shadow on the floor.
//!
//! Pure: `std` and `zm` alone, no page, so that every rule here has a test (they run with the job's,
//! `kernels_tests.zig`).

const std = @import("std");
const zm = @import("zm");
const testing = std.testing;
const expect = testing.expect;
const expectEqual = testing.expectEqual;
const expectApproxEqAbs = testing.expectApproxEqAbs;

const Vec = zm.Vec;
const Vec2 = zm.Vec2;
const vec = zm.vec;
const splat = zm.splat;
const sinRad = zm.sinRad;
const cosRad = zm.cosRad;
const cross = zm.cross;
const dot3 = zm.dot3;
const length2 = zm.length2;
const length3 = zm.length3;
const clamp01 = zm.clamp01;
const atan2Rad = zm.atan2Rad;
const pi = zm.pi;
const _f32 = zm._f32;

// ------------------------------------------------------------------------------------------------------------------
// THE STICKS
// ------------------------------------------------------------------------------------------------------------------

/// How far from its centre a stick may be and still be at rest: a gamepad's is never quite at zero (flomo's own).
pub const dead_zone: f32 = 0.15;

/// A STICK AS IT IS MEANT, from what its device says: at rest inside the dead zone, then from 0 at the zone's edge to 1
/// at the stick's reach - x to the right, y away from the user. Never longer than 1: a gamepad's corners reach 1.4, and
/// a key held with a stick adds to it, and neither makes the character faster.
pub fn stickOf(raw: Vec2) Vec2 {
    const reach: f32 = length2(raw);
    const is_at_rest: bool = reach <= dead_zone;
    if (is_at_rest) {
        return .{ 0, 0 };
    }
    const deflection: f32 = @min((reach - dead_zone) / (1 - dead_zone), 1);
    const scale: f32 = deflection / reach;
    return .{ raw[0] * scale, raw[1] * scale };
}

/// Four keys as a stick: each pushes it all the way, and two opposite ones leave it at rest.
pub fn stickOfKeys(
    right: bool,
    left: bool,
    away: bool,
    toward: bool,
) Vec2 {
    const to_the_right: f32 = _f32(@intFromBool(right)) - _f32(@intFromBool(left));
    const away_from_the_user: f32 = _f32(@intFromBool(away)) - _f32(@intFromBool(toward));
    return .{ to_the_right, away_from_the_user };
}

/// WHERE A STICK POINTS ON THE FLOOR, as long as it is pushed: away from the user is away from the camera, its right
/// the camera's right. `camera_yaw` is `z.OrbitCamera.yaw`, radians about +y: at 0 the eye is on its target's +z side,
/// and it goes round toward +x.
pub fn onTheFloor(stick: Vec2, camera_yaw: f32) Vec {
    const sine: f32 = sinRad(camera_yaw);
    const cosine: f32 = cosRad(camera_yaw);
    const right: Vec = vec(cosine, 0, -sine);
    const away: Vec = vec(-sine, 0, -cosine);
    return right * splat(stick[0]) + away * splat(stick[1]);
}

/// WHICH WAY THE CHARACTER IS ASKED TO FACE, a unit direction on the floor: where the aim stick points; with that stick
/// at rest, the way the character is asked to go - left to itself it walks backwards on some headings, since the data
/// has such steps; and with both at rest no way at all, zero, which leaves it facing as it stands.
pub fn aimOf(aim_stick: Vec2, wanted_velocity: Vec, camera_yaw: f32) Vec {
    const is_aiming: bool = length2(aim_stick) > 0;
    const asked: Vec = if (is_aiming) onTheFloor(aim_stick, camera_yaw) else wanted_velocity;
    const asked_length: f32 = length3(asked);
    const has_a_heading: bool = asked_length > 1.0e-6;
    return if (has_a_heading) asked / splat(asked_length) else splat(0);
}

// ------------------------------------------------------------------------------------------------------------------
// THE FINGERS
// ------------------------------------------------------------------------------------------------------------------

/// A finger on the glass this frame, as the device lists it.
pub const Touch = struct {
    id: i32,
    position: Vec2,
};

/// A circle on the glass, in its pixels: a stick's place.
pub const Disc = struct {
    center: Vec2,
    radius: f32,

    fn contains(disc: Disc, point: Vec2) bool {
        return length2(point - disc.center) <= disc.radius;
    }
};

/// WHERE THINGS ARE ON THE GLASS this frame: the panel's rectangle, and the two sticks.
pub const Glass = struct {
    panel_min: Vec2,
    panel_max: Vec2,
    move_stick: Disc,
    aim_stick: Disc,

    pub fn panelContains(glass: Glass, point: Vec2) bool {
        const within_its_width: bool = point[0] >= glass.panel_min[0] and point[0] < glass.panel_max[0];
        const within_its_height: bool = point[1] >= glass.panel_min[1] and point[1] < glass.panel_max[1];
        return within_its_width and within_its_height;
    }
};

/// What a finger holds.
pub const Hold = enum { panel, move_stick, aim_stick, camera };

pub const Finger = struct {
    id: i32,
    hold: Hold,
    position: Vec2,
    /// Where it was last frame - where it is, on the frame it lands.
    previous: Vec2,
};

/// The most fingers followed at once; one more waits until another lifts.
pub const max_fingers: usize = 8;

/// What the fingers ask of the camera in one frame: a turn, in the glass's pixels, and by how much to multiply its
/// distance.
pub const CameraGesture = struct {
    drag: Vec2 = .{ 0, 0 },
    distance_factor: f32 = 1,
};

fn touchOf(touches: []const Touch, id: i32) ?Touch {
    for (touches) |touch| {
        if (touch.id == id) {
            return touch;
        }
    }
    return null;
}

/// THE FINGERS ON THE GLASS, each with what it holds - decided where it lands, and kept until it lifts: a thumb that
/// slides off its stick still holds it, and a finger dragged from the scene over a stick still turns the camera.
pub const Fingers = struct {
    down: [max_fingers]Finger = undefined,
    count: usize = 0,

    /// This frame's touches: the fingers that lifted let go, the ones still down moved, the new ones given what they
    /// landed on - a stick only when no other finger holds it.
    pub fn update(fingers: *Fingers, touches: []const Touch, glass: Glass) void {
        var kept_count: usize = 0;
        for (0..fingers.count) |index| {
            const before: Finger = fingers.down[index];
            const touch: Touch = touchOf(touches, before.id) orelse continue;
            fingers.down[kept_count] = .{
                .id = before.id,
                .hold = before.hold,
                .position = touch.position,
                .previous = before.position,
            };
            kept_count += 1;
        }
        fingers.count = kept_count;
        for (touches) |touch| {
            const is_followed: bool = fingers.follows(touch.id);
            const has_room: bool = fingers.count < max_fingers;
            if (is_followed or !has_room) {
                continue;
            }
            const hold: Hold = fingers.holdAt(touch.position, glass);
            fingers.down[fingers.count] = .{
                .id = touch.id,
                .hold = hold,
                .position = touch.position,
                .previous = touch.position,
            };
            fingers.count += 1;
        }
    }

    fn follows(fingers: *const Fingers, id: i32) bool {
        for (fingers.down[0..fingers.count]) |finger| {
            if (finger.id == id) {
                return true;
            }
        }
        return false;
    }

    fn holdAt(fingers: *const Fingers, point: Vec2, glass: Glass) Hold {
        if (glass.panelContains(point)) {
            return .panel;
        }
        const takes_the_move_stick: bool =
            glass.move_stick.contains(point) and fingers.holding(.move_stick) == null;
        if (takes_the_move_stick) {
            return .move_stick;
        }
        const takes_the_aim_stick: bool = glass.aim_stick.contains(point) and fingers.holding(.aim_stick) == null;
        return if (takes_the_aim_stick) .aim_stick else .camera;
    }

    /// The first finger that holds `hold`, or null with none.
    pub fn holding(fingers: *const Fingers, hold: Hold) ?Finger {
        for (fingers.down[0..fingers.count]) |finger| {
            if (finger.hold == hold) {
                return finger;
            }
        }
        return null;
    }

    /// How far the finger that holds the stick at `disc` pushes it, before `stickOf`: 1 at the disc's rim. The glass's
    /// y goes down and a stick's away from the user.
    pub fn stickOnGlass(fingers: *const Fingers, hold: Hold, disc: Disc) Vec2 {
        const finger: Finger = fingers.holding(hold) orelse return .{ 0, 0 };
        const from_the_center: Vec2 = finger.position - disc.center;
        return .{ from_the_center[0] / disc.radius, -from_the_center[1] / disc.radius };
    }

    /// WHAT THE CAMERA's FINGERS DID SINCE LAST FRAME: one alone turns the camera by its way across the glass; two
    /// bring it nearer as they part.
    pub fn cameraGesture(fingers: *const Fingers) CameraGesture {
        var pair: [2]Finger = undefined;
        var pair_count: usize = 0;
        for (fingers.down[0..fingers.count]) |finger| {
            const joins_the_pair: bool = finger.hold == .camera and pair_count < pair.len;
            if (joins_the_pair) {
                pair[pair_count] = finger;
                pair_count += 1;
            }
        }
        if (pair_count == 0) {
            return .{};
        }
        if (pair_count == 1) {
            return .{ .drag = pair[0].position - pair[0].previous };
        }
        const gap_before: f32 = length2(pair[0].previous - pair[1].previous);
        const gap_now: f32 = length2(pair[0].position - pair[1].position);
        const smallest_gap: f32 = 1;
        return .{ .distance_factor = @max(gap_before, smallest_gap) / @max(gap_now, smallest_gap) };
    }
};

// ------------------------------------------------------------------------------------------------------------------
// THE SHADOW
// ------------------------------------------------------------------------------------------------------------------

/// The corners of a capsule's shadow (`capsuleShadow`): half of them round each of its ends.
pub const shadow_corner_count: usize = 16;

/// THE SHADOW OF A CAPSULE ON THE FLOOR at height `floor_height`, the light going along `light_direction` - downward,
/// any length: its outline, which is convex, in the order that has a fan of triangles from its first corner face up.
///
/// A ball's shadow is a circle stretched along the light's way over the floor, the more the lower the light; a
/// capsule's covers its two end balls' and what lies between. Squeezed back by the stretch, the end balls' shadows are
/// circles again, so the outline is laid out there - half a circle round each end, away from the other - and then
/// stretched.
pub fn capsuleShadow(
    from: Vec,
    to: Vec,
    radius: f32,
    light_direction: Vec,
    floor_height: f32,
) [shadow_corner_count]Vec {
    const light: Vec = light_direction / splat(length3(light_direction));
    const fall: f32 = -light[1];
    // the floor's own axes: `along` the light's way over it (any way under a light straight above), and `across`,
    // ordered so that turning from the first to the second is seen counter-clockwise from above
    const light_over_the_floor: Vec = vec(light[0], 0, light[2]);
    const is_slanted: bool = length3(light_over_the_floor) > 1.0e-6;
    const along: Vec = if (is_slanted)
        light_over_the_floor / splat(length3(light_over_the_floor))
    else
        vec(1, 0, 0);
    const across: Vec = cross(vec(0, 1, 0), along);
    const from_on_the_floor: Vec = from + light * splat((from[1] - floor_height) / fall);
    const to_on_the_floor: Vec = to + light * splat((to[1] - floor_height) / fall);
    const squeezed_from: Vec2 = .{ dot3(from_on_the_floor, along) * fall, dot3(from_on_the_floor, across) };
    const squeezed_to: Vec2 = .{ dot3(to_on_the_floor, along) * fall, dot3(to_on_the_floor, across) };
    const between: Vec2 = squeezed_to - squeezed_from;
    const has_a_length: bool = length2(between) > 1.0e-6;
    const heading: f32 = if (has_a_length) atan2Rad(between[1], between[0]) else 0;
    var corners: [shadow_corner_count]Vec = undefined;
    const corners_an_end: usize = shadow_corner_count / 2;
    for (&corners, 0..) |*corner, index| {
        const is_round_the_far_end: bool = index < corners_an_end;
        const step: f32 = _f32(index % corners_an_end) / _f32(corners_an_end - 1);
        const first_angle: f32 = if (is_round_the_far_end) heading - pi / 2.0 else heading + pi / 2.0;
        const angle: f32 = first_angle + step * pi;
        const center: Vec2 = if (is_round_the_far_end) squeezed_to else squeezed_from;
        const squeezed: Vec2 = .{ center[0] + radius * cosRad(angle), center[1] + radius * sinRad(angle) };
        const on_the_floor: Vec = along * splat(squeezed[0] / fall) + across * splat(squeezed[1]);
        corner.* = vec(on_the_floor[0], floor_height, on_the_floor[2]);
    }
    return corners;
}

// ------------------------------------------------------------------------------------------------------------------
// TESTS
// ------------------------------------------------------------------------------------------------------------------

test "a stick at rest asks nothing, then rises from the dead zone's edge to its reach, and no further" {
    try expectEqual(Vec2{ 0, 0 }, stickOf(.{ 0.1, 0.1 }));
    const just_past_the_edge: Vec2 = stickOf(.{ 0, 0.16 });
    try expect(just_past_the_edge[1] > 0 and just_past_the_edge[1] < 0.02);
    // half way between the edge and the reach is half a deflection, the same way
    const half: Vec2 = stickOf(.{ -0.345, 0.46 });
    try expectApproxEqAbs(@as(f32, 0.5), length2(half), 1.0e-5);
    try expectApproxEqAbs(@as(f32, -0.75), half[0] / half[1], 1.0e-5);
    // a corner, and a key held with a stick
    try expectApproxEqAbs(@as(f32, 1), length2(stickOf(.{ 1, 1 })), 1.0e-5);
    try expectApproxEqAbs(@as(f32, 1), length2(stickOf(.{ 0, 1.8 })), 1.0e-5);
}

test "the keys push a stick: one all the way, two at once no further, two opposite ones not at all" {
    try expectEqual(Vec2{ 0, 1 }, stickOfKeys(false, false, true, false));
    try expectEqual(Vec2{ -1, 0 }, stickOfKeys(false, true, false, false));
    try expectEqual(Vec2{ 0, -1 }, stickOfKeys(true, true, false, true));
    const diagonal: Vec2 = stickOf(stickOfKeys(true, false, true, false));
    try expectApproxEqAbs(@as(f32, 1), length2(diagonal), 1.0e-5);
}

test "a stick pushed away goes away from the camera, and to its right goes to the camera's right" {
    for ([_]f32{ 0, 0.6, 2.4, -1.9 }) |camera_yaw| {
        // where the orbit camera puts its eye, seen from its target (`z.OrbitCamera.eye`, level)
        const to_the_eye: Vec = vec(sinRad(camera_yaw), 0, cosRad(camera_yaw));
        const away: Vec = onTheFloor(.{ 0, 1 }, camera_yaw);
        try expect(length3(away + to_the_eye) < 1.0e-5);
        // the camera looks along -to_the_eye with +y up: its right is that crossed with up
        const camera_right: Vec = cross(-to_the_eye, vec(0, 1, 0));
        const right: Vec = onTheFloor(.{ 1, 0 }, camera_yaw);
        try expect(length3(right - camera_right) < 1.0e-5);
        try expectApproxEqAbs(@as(f32, 0.5), length3(onTheFloor(.{ 0.3, 0.4 }, camera_yaw)), 1.0e-5);
    }
}

test "the aim is the aim stick's, else the way the character goes, else none - a unit direction or zero" {
    const walking: Vec = vec(0, 0, 1.4);
    const aimed: Vec = aimOf(.{ 0.3, 0 }, walking, 0);
    try expect(length3(aimed - vec(1, 0, 0)) < 1.0e-5);
    const facing_its_way: Vec = aimOf(.{ 0, 0 }, walking, 0);
    try expect(length3(facing_its_way - vec(0, 0, 1)) < 1.0e-5);
    try expectEqual(@as(f32, 0), length3(aimOf(.{ 0, 0 }, splat(0), 0)));
}

/// A phone's glass: the panel over its top, a stick in each bottom corner.
fn testGlass() Glass {
    return .{
        .panel_min = .{ 8, 8 },
        .panel_max = .{ 382, 200 },
        .move_stick = .{ .center = .{ 80, 760 }, .radius = 60 },
        .aim_stick = .{ .center = .{ 310, 760 }, .radius = 60 },
    };
}

test "a finger holds what it lands on until it lifts, wherever it goes" {
    const glass: Glass = testGlass();
    var fingers: Fingers = .{};
    fingers.update(&.{ .{ .id = 5, .position = .{ 80, 700 } }, .{ .id = 9, .position = .{ 200, 400 } } }, glass);
    try expectEqual(Hold.move_stick, fingers.down[0].hold);
    try expectEqual(Hold.camera, fingers.down[1].hold);
    // the thumb slides off its stick over the scene, and the camera's finger over the aim stick
    fingers.update(&.{ .{ .id = 5, .position = .{ 200, 500 } }, .{ .id = 9, .position = .{ 310, 760 } } }, glass);
    try expectEqual(@as(i32, 5), fingers.holding(.move_stick).?.id);
    try expectEqual(@as(i32, 9), fingers.holding(.camera).?.id);
    try expect(fingers.holding(.aim_stick) == null);
    // the thumb lifts: its stick is free for the next finger that lands on it, and the other finger keeps its hold
    fingers.update(&.{.{ .id = 9, .position = .{ 310, 760 } }}, glass);
    try expect(fingers.holding(.move_stick) == null);
    fingers.update(&.{ .{ .id = 9, .position = .{ 310, 760 } }, .{ .id = 12, .position = .{ 90, 770 } } }, glass);
    try expectEqual(@as(i32, 12), fingers.holding(.move_stick).?.id);
    try expectEqual(@as(i32, 9), fingers.holding(.camera).?.id);
}

test "a second finger on a stick already held turns the camera, and one on the panel does nothing" {
    const glass: Glass = testGlass();
    var fingers: Fingers = .{};
    fingers.update(&.{ .{ .id = 1, .position = .{ 70, 760 } }, .{ .id = 2, .position = .{ 90, 760 } } }, glass);
    try expectEqual(Hold.move_stick, fingers.down[0].hold);
    try expectEqual(Hold.camera, fingers.down[1].hold);
    fingers.update(&.{.{ .id = 3, .position = .{ 100, 100 } }}, glass);
    try expectEqual(@as(usize, 1), fingers.count);
    try expectEqual(Hold.panel, fingers.down[0].hold);
    fingers.update(&.{.{ .id = 3, .position = .{ 180, 400 } }}, glass);
    try expectEqual(CameraGesture{}, fingers.cameraGesture());
}

test "a stick on the glass goes as far as its finger: right and up on the glass is right and away" {
    const glass: Glass = testGlass();
    var fingers: Fingers = .{};
    try expectEqual(Vec2{ 0, 0 }, fingers.stickOnGlass(.move_stick, glass.move_stick));
    fingers.update(&.{.{ .id = 1, .position = .{ 80, 760 } }}, glass);
    fingers.update(&.{.{ .id = 1, .position = .{ 110, 715 } }}, glass);
    try expectEqual(Vec2{ 0.5, 0.75 }, fingers.stickOnGlass(.move_stick, glass.move_stick));
    try expectEqual(Vec2{ 0, 0 }, fingers.stickOnGlass(.aim_stick, glass.aim_stick));
}

test "one finger turns the camera and two part to bring it nearer, with no jump as the second lands" {
    const glass: Glass = testGlass();
    var fingers: Fingers = .{};
    fingers.update(&.{.{ .id = 1, .position = .{ 100, 400 } }}, glass);
    try expectEqual(CameraGesture{}, fingers.cameraGesture());
    fingers.update(&.{.{ .id = 1, .position = .{ 112, 395 } }}, glass);
    try expectEqual(Vec2{ 12, -5 }, fingers.cameraGesture().drag);
    // the second finger lands 100 pixels away
    fingers.update(&.{ .{ .id = 1, .position = .{ 112, 395 } }, .{ .id = 2, .position = .{ 212, 395 } } }, glass);
    try expectEqual(CameraGesture{}, fingers.cameraGesture());
    // twice as far apart: half the distance
    fingers.update(&.{ .{ .id = 1, .position = .{ 62, 395 } }, .{ .id = 2, .position = .{ 262, 395 } } }, glass);
    try expectApproxEqAbs(@as(f32, 0.5), fingers.cameraGesture().distance_factor, 1.0e-6);
}

/// How far the light ray through `point` passes from the segment `from` to `to`: both seen along the light, where the
/// ray is a point and the segment a segment.
fn testRayToSegment(point: Vec, from: Vec, to: Vec, light: Vec) f32 {
    const start: Vec = (from - point) - light * splat(dot3(from - point, light));
    const end: Vec = (to - point) - light * splat(dot3(to - point, light));
    const segment: Vec = end - start;
    const squared_length: f32 = dot3(segment, segment);
    const share: f32 = if (squared_length > 1.0e-12) clamp01(-dot3(start, segment) / squared_length) else 0;
    return length3(start + segment * splat(share));
}

test "a capsule's shadow: every light ray through its outline grazes the capsule, and its triangles face up" {
    const radius: f32 = 0.05;
    const floor_height: f32 = 0.02;
    const lights = [_]Vec{ vec(0, -1, 0), vec(0.4, -1, 0.3), vec(-1.2, -0.8, 0.5) };
    const capsules = [_][2]Vec{
        .{ vec(0.2, 0.5, -0.1), vec(0.5, 0.9, 0.3) },
        .{ vec(-0.4, 0.3, 0.2), vec(-0.4, 0.8, 0.2) },
        // a ball, and a bone that lies along a light
        .{ vec(1, 0.4, 1), vec(1, 0.4, 1) },
        .{ vec(0.4, 1.4, 0.3), vec(0.8, 0.4, 0.6) },
    };
    for (lights) |light_direction| {
        const light: Vec = light_direction / splat(length3(light_direction));
        for (capsules) |ends| {
            const corners: [shadow_corner_count]Vec =
                capsuleShadow(ends[0], ends[1], radius, light_direction, floor_height);
            for (corners) |corner| {
                try expectApproxEqAbs(floor_height, corner[1], 1.0e-6);
                try expectApproxEqAbs(radius, testRayToSegment(corner, ends[0], ends[1], light), 1.0e-4);
            }
            var area: f32 = 0;
            for (1..shadow_corner_count - 1) |index| {
                const turned: Vec = cross(corners[index] - corners[0], corners[index + 1] - corners[0]);
                try expect(turned[1] > -1.0e-7);
                area += turned[1] / 2.0;
            }
            // no less than the ball's own circle, cut to its corners
            try expect(area > 0.9 * pi * radius * radius);
        }
    }
}
