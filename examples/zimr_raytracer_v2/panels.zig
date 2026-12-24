//! WHERE THE BAR AND THE DRAWER LIE on the window, and the part of it they leave free, which the realtime camera looks
//! through: the picture then stands in the middle of what can be seen. All in points, from the window's top left
//! corner.
const std = @import("std");
const expect = std.testing.expect;
const expectApproxEqAbs = std.testing.expectApproxEqAbs;
const expectEqual = std.testing.expectEqual;
const z = @import("zimr");
const zm = @import("zm");
const Camera3D = zm.Camera3D;
const Rectangle = z.Rectangle;
const Vec = zm.Vec;
const Vec2 = zm.Vec2;
const clamp = zm.clamp;
const cosRad = zm.cosRad;
const cross = zm.cross;
const dot3 = zm.dot3;
const inf = zm.inf;
const normalize3 = zm.normalize3;
const sinRad = zm.sinRad;
const splat = zm.splat;
const tanTurns = zm.tanTurns;
const vec = zm.vec;

/// Around the bar and the drawer.
const margin: f32 = 6.0;
const bar_height: f32 = 40.0;
/// Below the bar: here the drawer opens.
const below_bar: f32 = margin + bar_height + margin;

pub fn barPlace(window: Rectangle) Rectangle {
    return Rectangle.init(margin, margin, @max(window.width - 2.0 * margin, 180.0), bar_height);
}

/// Where the drawer opens: at the left, from the bar down, and in an upright window over its lower half.
pub fn drawerPlace(window: Rectangle) Rectangle {
    const is_upright: bool = window.height > window.width;
    const most_width: f32 = @max(window.width - 2.0 * margin, 180.0);
    const most_height: f32 = @max(window.height - below_bar - margin, 120.0);
    if (!is_upright) {
        return Rectangle.init(margin, below_bar, @min(436.0, most_width), most_height);
    }
    const height: f32 = clamp(window.height * 0.56, @min(240.0, most_height), most_height);
    return Rectangle.init(margin, @max(below_bar, window.height - height - margin), most_width, height);
}

/// WHAT THE CAMERA LOOKS THROUGH: the part of the window that the bar and the open drawer leave free.
pub fn freeView(window: Rectangle, is_drawer_open: bool) Rectangle {
    const under_bar: Rectangle = .init(0.0, below_bar, window.width, @max(window.height - below_bar, 1.0));
    if (!is_drawer_open) {
        return under_bar;
    }
    const drawer: Rectangle = drawerPlace(window);
    const is_upright: bool = window.height > window.width;
    const drawer_right: f32 = drawer.x + drawer.width + margin;
    const free: Rectangle = if (is_upright)
        Rectangle.init(0.0, below_bar, window.width, drawer.y - margin - below_bar)
    else
        Rectangle.init(drawer_right, below_bar, window.width - drawer_right, under_bar.height);
    const free_side: f32 = @min(free.width, free.height);
    if (free_side < 120.0) {
        return under_bar; // too narrow to look through: the drawer covers a part of the picture
    }
    // The camera stands where it did. Its view shrinks by as much as the smaller side of the free part did: what filled
    // the window under the bar then fills this part. The view's own top may lie under the bar.
    const all_side: f32 = @min(under_bar.width, under_bar.height);
    const view_height: f32 = under_bar.height * free_side / all_side;
    const free_middle: f32 = free.y + free.height * 0.5;
    return Rectangle.init(free.x, free_middle - view_height * 0.5, free.width, view_height);
}

/// How far from the middle of a room the eye is to see all of it under the bar, in a window of any shape. The room is
/// 2 m each way, so its front is 1 m nearer than its middle: that front takes 0.95 of the view's height, or of its
/// width where the view is narrower than high.
pub fn roomDistance(window: Rectangle, fovy_deg: f32) f32 {
    const view: Rectangle = freeView(window, false);
    const half_view_in_turns: f32 = fovy_deg / 720.0;
    const half_view_at_a_metre: f32 = tanTurns(half_view_in_turns) * @min(view.width / view.height, 1.0);
    const front_distance: f32 = 1.0 / (0.95 * @max(half_view_at_a_metre, 0.02));
    return front_distance + 1.0;
}

// ---- Tests

const windows = [_]Rectangle{
    Rectangle.init(0.0, 0.0, 915.0, 345.0), // a phone lying in a browser
    Rectangle.init(0.0, 0.0, 412.0, 780.0), // and upright
    Rectangle.init(0.0, 0.0, 780.0, 331.0),
    Rectangle.init(0.0, 0.0, 360.0, 640.0),
    Rectangle.init(0.0, 0.0, 960.0, 540.0),
    Rectangle.init(0.0, 0.0, 1919.0, 1003.0),
    Rectangle.init(0.0, 0.0, 768.0, 1024.0), // a tablet
};

/// Where on the window a point of the world is seen, by a camera that looks through `view`.
fn placeThrough(view: Rectangle, camera: Camera3D, point: Vec) Vec2 {
    const forward: Vec = normalize3(camera.target - camera.position);
    const right: Vec = normalize3(cross(forward, camera.up));
    const up: Vec = cross(right, forward);
    const from_eye: Vec = point - camera.position;
    const half_view_at_its_depth: f32 = dot3(from_eye, forward) * tanTurns(camera.fovy_deg / 720.0);
    const points_per_metre: f32 = view.height * 0.5 / half_view_at_its_depth;
    return .{
        view.x + view.width * 0.5 + dot3(from_eye, right) * points_per_metre,
        view.y + view.height * 0.5 - dot3(from_eye, up) * points_per_metre,
    };
}

test "panels: all of a room is seen in the free part of the window, and fills it, the drawer closed or open" {
    const Room = struct { target: Vec, pitch: f32 };
    const rooms = [_]Room{
        .{ .target = vec(0.0, 0.98, 0.0), .pitch = 0.02 }, // the Cornell box
        .{ .target = vec(0.0, 0.96, 0.0), .pitch = 0.10 }, // the toys'
    };
    for (windows) |window| {
        const bar: Rectangle = barPlace(window);
        const drawer: Rectangle = drawerPlace(window);
        for ([_]bool{ false, true }) |is_drawer_open| {
            var free_left: f32 = 0.0;
            var free_bottom: f32 = window.height;
            const is_beside: bool = is_drawer_open and window.width > window.height;
            const is_below: bool = is_drawer_open and window.width < window.height;
            if (is_beside) {
                free_left = drawer.x + drawer.width;
            }
            if (is_below) {
                free_bottom = drawer.y;
            }
            const free_top: f32 = bar.y + bar.height;
            const view: Rectangle = freeView(window, is_drawer_open);
            for (rooms) |room| {
                const toward_eye: Vec = vec(0.0, sinRad(room.pitch), cosRad(room.pitch));
                const camera: Camera3D = .{
                    .position = room.target + toward_eye * splat(roomDistance(window, 45.0)),
                    .target = room.target,
                    .up = vec(0.0, 1.0, 0.0),
                    .fovy_deg = 45.0,
                };

                var low: Vec2 = @splat(inf(f32));
                var high: Vec2 = @splat(-inf(f32));
                for (0..8) |corner| {
                    const x: f32 = if (corner & 1 == 0) -1.0 else 1.0;
                    const y: f32 = if (corner & 2 == 0) 0.0 else 2.0;
                    const depth_side: f32 = if (corner & 4 == 0) -1.0 else 1.0;
                    const seen: Vec2 = placeThrough(view, camera, vec(x, y, depth_side));
                    low = @min(low, seen);
                    high = @max(high, seen);
                }
                try expect(low[0] > free_left + 1.0);
                try expect(low[1] > free_top + 1.0);
                try expect(high[0] < window.width - 1.0);
                try expect(high[1] < free_bottom - 1.0);
                const free_side: f32 = @min(window.width - free_left, free_bottom - free_top);
                const room_side: f32 = @max(high[0] - low[0], high[1] - low[1]);
                try expect(room_side > 0.88 * free_side);
            }
        }
    }
}

test "panels: a window too small for a drawer and a picture beside it keeps the picture" {
    // 540 points across: beside the drawer's 436 there are 92 left.
    const window: Rectangle = .init(0.0, 0.0, 540.0, 400.0);
    const closed: Rectangle = freeView(window, false);
    try expectEqual(closed, freeView(window, true));
    try expectApproxEqAbs(@as(f32, 540.0), closed.width, 0.0);
    try expectApproxEqAbs(@as(f32, 400.0), closed.y + closed.height, 0.0);
}
