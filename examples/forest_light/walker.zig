//! Walking through the lab's forest. W, A, S, D or the arrow keys move the feet, and dragging with the mouse turns the
//! head. On a touch screen a finger that lands on the left half walks, and one on the right half looks. The eye stays
//! at its height above the ground; a trunk or a bush stops it.

const z = @import("zimr");
const zm = @import("zm");
const vr = @import("forest_light_host").voxel_ray;
const Forest = @import("forest.zig").Forest;

const Kind = vr.Kind;
const Place = vr.Place;
const Vec = zm.Vec;
const Vec2 = zm.Vec2;
const _i32 = zm._i32;
const clamp = zm.clamp;
const cosTurns = zm.cosTurns;
const length2 = zm.length2;
const sinTurns = zm.sinTurns;
const splat2 = zm.splat2;

/// In cubes a second; a cube is about a third of a metre. A run is a walk with Shift held.
const walk_speed: f32 = 9.0;
const run_speed: f32 = 28.0;
/// How far the head turns for each pixel that a hand moves.
const degrees_a_pixel: f32 = 0.25;
/// How far a finger goes from where it landed for a whole walk, in pixels.
const stick_reach: f32 = 60.0;
/// The finest cubes of the lab's land end 128 cubes from its middle.
const farthest_walk: f32 = 122.0;

/// How far the keys push: to the right, and ahead.
fn keysPush(f: *z.Frame) Vec2 {
    var push: Vec2 = .{ 0.0, 0.0 };
    if (z.isKeyDown(f.input, .d) or z.isKeyDown(f.input, .right)) {
        push[0] += 1.0;
    }
    if (z.isKeyDown(f.input, .a) or z.isKeyDown(f.input, .left)) {
        push[0] -= 1.0;
    }
    if (z.isKeyDown(f.input, .w) or z.isKeyDown(f.input, .up)) {
        push[1] += 1.0;
    }
    if (z.isKeyDown(f.input, .s) or z.isKeyDown(f.input, .down)) {
        push[1] -= 1.0;
    }
    return push;
}

/// Whether anything is where the head and the shoulders below it would be.
fn isInTheWay(land: anytype, eye: Vec) bool {
    const middle: Place = vr.fineCubeAt(eye);
    var z_off: i32 = -2;
    while (z_off <= 1) : (z_off += 1) {
        var y_off: i32 = -1;
        while (y_off <= 1) : (y_off += 1) {
            var x_off: i32 = -1;
            while (x_off <= 1) : (x_off += 1) {
                const cube: Place = .{ .x = middle.x + x_off, .y = middle.y + y_off, .z = middle.z + z_off };
                const kind: Kind = land.kindAt(0, cube) orelse .open;
                if (kind != .open) {
                    return true;
                }
            }
        }
    }
    return false;
}

/// A finger from where it landed. What it does is decided there, and kept until it lifts.
const Finger = struct {
    id: i32,
    landed_at: Vec2,
    at: Vec2,
    is_walking: bool,
};

pub const Walker = struct {
    eye: Vec,
    /// Above the ground, in cubes.
    height: f32,
    /// Where it looks, in degrees: 0 along x, 90 along y; above the level.
    turn: f32,
    rise: f32,
    fingers: [2]?Finger = .{ null, null },

    /// One frame of walking and looking; true when the eye saw another picture than before. `land` is a
    /// `forest_light_land.Land`.
    pub fn step(walker: *Walker, f: *z.Frame, forest: Forest, land: anytype) bool {
        const before: Walker = walker.*;
        var push: Vec2 = keysPush(f);
        if (z.getTouchPointCount(f.input) > 0) {
            push += walker.followFingers(f);
        } else {
            walker.fingers = .{ null, null };
            // The motion of the frame in which the button goes down is the pointer's way to its place.
            if (z.isMouseButtonDown(f.input, .left) and !z.isMouseButtonPressed(f.input, .left)) {
                walker.look(z.getMouseDelta(f.input));
            }
        }
        const pushed: f32 = length2(push);
        if (pushed > 0.01) {
            const is_running: bool = z.isKeyDown(f.input, .left_shift);
            const speed: f32 = (if (is_running) run_speed else walk_speed) * @min(pushed, 1.0) / pushed;
            const way: Vec2 = push * splat2(speed * @min(f.time.delta_time, 0.05));
            const ahead: Vec2 = .{ cosTurns(walker.turn / 360.0), sinTurns(walker.turn / 360.0) };
            // Along x and along y by themselves: so one slides along what is in the way.
            walker.moveBy(ahead[0] * way[1] + ahead[1] * way[0], 0.0, forest, land);
            walker.moveBy(0.0, ahead[1] * way[1] - ahead[0] * way[0], forest, land);
        }
        const has_moved: bool = @reduce(.Or, walker.eye != before.eye);
        return has_moved or walker.turn != before.turn or walker.rise != before.rise;
    }

    fn look(walker: *Walker, motion: Vec2) void {
        walker.turn = @mod(walker.turn - motion[0] * degrees_a_pixel, 360.0);
        walker.rise = clamp(walker.rise - motion[1] * degrees_a_pixel, -85.0, 85.0);
    }

    fn fingerOf(walker: *const Walker, id: i32) ?Finger {
        for (walker.fingers) |slot| {
            const finger: Finger = slot orelse continue;
            if (finger.id == id) {
                return finger;
            }
        }
        return null;
    }

    /// Turns the head by the fingers that look; how far the one that walks pushes: to the right, and ahead.
    fn followFingers(walker: *Walker, f: *z.Frame) Vec2 {
        var push: Vec2 = .{ 0.0, 0.0 };
        var fingers: [2]?Finger = .{ null, null };
        const count: usize = @intCast(@min(z.getTouchPointCount(f.input), 2));
        for (fingers[0..count], 0..) |*slot, index| {
            const id: i32 = z.getTouchPointId(f.input, _i32(index));
            const at: Vec2 = z.getTouchPosition(f.input, _i32(index));
            var finger: Finger = walker.fingerOf(id) orelse .{
                .id = id,
                .landed_at = at,
                .at = at,
                .is_walking = at[0] < f.window.widthf() / 2.0,
            };
            if (finger.is_walking) {
                const pushed: Vec2 = (at - finger.landed_at) / splat2(stick_reach);
                push = .{ pushed[0], -pushed[1] };
            } else {
                walker.look(at - finger.at);
            }
            finger.at = at;
            slot.* = finger;
        }
        walker.fingers = fingers;
        return push;
    }

    fn moveBy(
        walker: *Walker,
        x: f32,
        y: f32,
        forest: Forest,
        land: anytype,
    ) void {
        const to_x: f32 = clamp(walker.eye[0] + x, -farthest_walk, farthest_walk);
        const to_y: f32 = clamp(walker.eye[1] + y, -farthest_walk, farthest_walk);
        const to: Vec = .{ to_x, to_y, forest.groundAt(to_x, to_y) + walker.height, 0.0 };
        if (!isInTheWay(land, to)) {
            walker.eye = to;
        }
    }
};
