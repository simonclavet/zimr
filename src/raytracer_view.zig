//! WHERE A PICTURE LIES ON THE WINDOW, how many pixels it has each way, which ray goes through each of them, and how it
//! is cut into tiles.
//!
//! The camera looks through one part of the window, its VIEW, and the picture covers another, its AREA. Often both are
//! the whole window. But a bar at the top may leave less to look through; and a scene with nothing around it, a room
//! seen from outside, is worth tracing only where it is seen: every pixel then goes to the room.
//!
//! Plain geometry on the processor. `raytracer.zig` hands the rays to the kernels (`fillCameraParams`), and
//! `DrawComputeImage` draws the picture at `Place.areaOnWindow`.

const std = @import("std");
const expect = std.testing.expect;
const expectApproxEqAbs = std.testing.expectApproxEqAbs;
const expectEqual = std.testing.expectEqual;

const z = @import("zimr");
const zm = @import("zm");

const Camera3D = zm.Camera3D;
const Ray = zm.Ray;
const RayCamera = zm.RayCamera;
const Rectangle = z.Rectangle;
const Vec = zm.Vec;
const Vec2 = zm.Vec2;
const clamp = zm.clamp;
const cross = zm.cross;
const dot3 = zm.dot3;
const inf = zm.inf;
const normalize3 = zm.normalize3;
const splat = zm.splat;
const tanTurns = zm.tanTurns;
const vec = zm.vec;
const _f32 = zm._f32;

/// Where a picture lies, in the window's points.
pub const Place = struct {
    /// All of the window, from (0, 0).
    window: Rectangle,
    /// What the camera looks through. Its target is in the middle, and its field of view is the height.
    view: Rectangle,
    /// What the picture covers: less than the view, or more.
    area: Rectangle,

    /// The camera looks through the whole window, and the picture covers it.
    pub fn whole(width: f32, height: f32) Place {
        const window: Rectangle = .init(0.0, 0.0, width, height);
        return .{ .window = window, .view = window, .area = window };
    }

    /// The area's left, top, width and height, in shares of the window's.
    pub fn areaOnWindow(self: Place) [4]f32 {
        return .{
            self.area.x / self.window.width,
            self.area.y / self.window.height,
            self.area.width / self.window.width,
            self.area.height / self.window.height,
        };
    }
};

/// A picture: its place, and how many pixels it has each way.
pub const Picture = struct {
    place: Place,
    width: u32,
    height: u32,

    /// At most `most_pixels` in all, each as near to a square as whole numbers allow.
    pub fn init(place: Place, most_pixels: u32) Picture {
        const shape: f32 = place.area.width / place.area.height;
        const width: u32 = @trunc(clamp(@round(@sqrt(_f32(most_pixels) * shape)), 1.0, _f32(most_pixels)));
        return .{ .place = place, .width = width, .height = most_pixels / width };
    }

    pub fn pixelCount(self: Picture) u32 {
        return self.width * self.height;
    }

    pub fn eql(self: Picture, other: Picture) bool {
        return std.meta.eql(self, other);
    }
};

/// THE RAYS OF A PICTURE. All start at `eye`. The one through the middle of the top left pixel goes to `first`; a step
/// of `right` or `down` from there leads to the next pixel's.
pub const RayGrid = struct {
    eye: Vec,
    first: Vec,
    right: Vec,
    down: Vec,

    pub fn init(camera: Camera3D, picture: Picture) RayGrid {
        const view: Rectangle = picture.place.view;
        const area: Rectangle = picture.place.area;
        // The engine's grid over the view, one ray a point of the window. Its first is at the bottom left, and it
        // counts its rows upwards.
        const points: RayCamera = camera.rayBasis(view.width, view.height);
        const point_right: Vec = points.pdu;
        const point_down: Vec = -points.pdv;
        const view_corner: Vec = points.px00 - (point_right + point_down) * splat(0.5) -
            point_down * splat(view.height - 1.0);

        const area_corner: Vec = view_corner +
            point_right * splat(area.x - view.x) +
            point_down * splat(area.y - view.y);
        const pixel_right: Vec = point_right * splat(area.width / _f32(picture.width));
        const pixel_down: Vec = point_down * splat(area.height / _f32(picture.height));
        return .{
            .eye = points.origin,
            .first = area_corner + (pixel_right + pixel_down) * splat(0.5),
            .right = pixel_right,
            .down = pixel_down,
        };
    }
};

/// THE PART OF THE WINDOW WHERE A BOX CAN BE SEEN, the box from `low` to `high` in the world, through the camera's
/// `view`. A hundredth larger on every side, so that the picture's outermost pixels show what lies around the box, then
/// up to whole points, so that a picture as fine as the screen has its pixels on the screen's, and cut at the window's
/// edges. It is all of the window when a corner of the box is beside the eye or behind it, or when the window shows
/// nothing of the box.
pub fn areaOfBox(
    low: Vec,
    high: Vec,
    camera: Camera3D,
    view: Rectangle,
    window: Rectangle,
) Rectangle {
    const forward: Vec = normalize3(camera.target - camera.position);
    const right: Vec = normalize3(cross(forward, camera.up));
    const up: Vec = cross(right, forward);
    const view_middle: Vec2 = .{ view.x + view.width * 0.5, view.y + view.height * 0.5 };
    // How many points of the window a metre takes, one metre in front of the eye.
    const half_view_in_turns: f32 = camera.fovy_deg / 720.0;
    const points_per_metre: f32 = view.height * 0.5 / tanTurns(half_view_in_turns);
    const nearest_depth: f32 = 0.05;

    var box_left: f32 = inf(f32);
    var box_top: f32 = inf(f32);
    var box_right: f32 = -inf(f32);
    var box_bottom: f32 = -inf(f32);
    for ([_]f32{ low[0], high[0] }) |x| {
        for ([_]f32{ low[1], high[1] }) |y| {
            for ([_]f32{ low[2], high[2] }) |depth_side| {
                const from_eye: Vec = vec(x, y, depth_side) - camera.position;
                const depth: f32 = dot3(from_eye, forward);
                if (depth < nearest_depth) {
                    return window;
                }
                const window_x: f32 = view_middle[0] + dot3(from_eye, right) / depth * points_per_metre;
                const window_y: f32 = view_middle[1] - dot3(from_eye, up) / depth * points_per_metre;
                box_left = @min(box_left, window_x);
                box_right = @max(box_right, window_x);
                box_top = @min(box_top, window_y);
                box_bottom = @max(box_bottom, window_y);
            }
        }
    }

    const margin: f32 = 0.01 * @max(box_right - box_left, box_bottom - box_top);
    const left: f32 = @max(@floor(box_left - margin), window.x);
    const top: f32 = @max(@floor(box_top - margin), window.y);
    const width: f32 = @min(@ceil(box_right + margin), window.x + window.width) - left;
    const height: f32 = @min(@ceil(box_bottom + margin), window.y + window.height) - top;
    const is_on_window: bool = width > 0.0 and height > 0.0;
    return if (is_on_window) Rectangle.init(left, top, width, height) else window;
}

/// HOW A PICTURE IS CUT INTO TILES, when it is too large to trace in one go: as few as hold it with at most so many
/// pixels each, all alike to a pixel's width and height, and as near to squares as their number allows. A phone traces
/// one a frame, and a sliver left over at the picture's edge would cost it a whole frame.
pub const TileGrid = struct {
    columns: u32,
    rows: u32,

    /// A tile's place in the picture, in pixels from its top left corner.
    pub const Tile = struct { x: u32, y: u32, width: u32, height: u32 };

    pub fn init(picture_width: u32, picture_height: u32, most_pixels: u32) TileGrid {
        var fewest: u32 = @max(roundedUp(picture_width * picture_height, most_pixels), 1);
        while (true) : (fewest += 1) {
            const square_rows: f32 = @sqrt(_f32(fewest) * _f32(picture_height) / _f32(picture_width));
            const rows: u32 = @trunc(clamp(@round(square_rows), 1.0, _f32(fewest)));
            const columns: u32 = roundedUp(fewest, rows);
            const largest_tile: u32 = roundedUp(picture_width, columns) * roundedUp(picture_height, rows);
            if (largest_tile <= most_pixels) {
                return .{ .columns = columns, .rows = rows };
            }
        }
    }

    pub fn count(self: TileGrid) u32 {
        return self.columns * self.rows;
    }

    /// The tile at `index`, counted along the rows from the top left, of the picture the grid was made for.
    pub fn tile(
        self: TileGrid,
        index: u32,
        picture_width: u32,
        picture_height: u32,
    ) Tile {
        const column: u32 = index % self.columns;
        const row: u32 = index / self.columns;
        const left: u32 = picture_width * column / self.columns;
        const top: u32 = picture_height * row / self.rows;
        return .{
            .x = left,
            .y = top,
            .width = picture_width * (column + 1) / self.columns - left,
            .height = picture_height * (row + 1) / self.rows - top,
        };
    }

    fn roundedUp(count_of_all: u32, per_part: u32) u32 {
        return (count_of_all + per_part - 1) / per_part;
    }
};

/// HOW MANY PIXELS A DEVICE KEEPS UP WITH, found while it runs: the first of `steps`, the most, until a dozen pictures
/// in a row came too late, then the next, which is fewer, and so on to the last. It never goes back up by itself, or
/// the picture would change its size for ever: whoever holds it starts it over when there is something else to draw.
pub const PixelSteps = struct {
    steps: []const u32,
    current: usize = 0,
    late_in_a_row: u32 = 0,

    /// A picture took so long that nobody was waiting for it: the page was hidden, or shaders were made.
    const longest_time: f32 = 0.25;
    const late_pictures_for_a_step: u32 = 12;

    pub fn pixels(self: PixelSteps) u32 {
        return self.steps[self.current];
    }

    pub fn startOver(self: *PixelSteps) void {
        self.current = 0;
        self.late_in_a_row = 0;
    }

    /// Told of each picture, how long after the one before it came, in seconds, and how long it may take at most.
    pub fn pictureTook(self: *PixelSteps, seconds: f32, most_seconds: f32) void {
        if (seconds > longest_time) {
            return;
        }
        const is_late: bool = seconds > most_seconds;
        self.late_in_a_row = if (is_late) self.late_in_a_row + 1 else 0;
        const can_step: bool = self.current + 1 < self.steps.len;
        if (self.late_in_a_row >= late_pictures_for_a_step and can_step) {
            self.current += 1;
            self.late_in_a_row = 0;
        }
    }
};

// ---- Tests: against the engine's own rays through the window (`getScreenToWorldRay`, which inverts the camera's
// matrix)

fn cameraAt(position: Vec, target: Vec) Camera3D {
    return .{ .position = position, .target = target, .up = vec(0.0, 1.0, 0.0), .fovy_deg = 45.0 };
}

/// The engine's ray through a point of the window, for a camera that looks through `view`.
fn rayThrough(window_x: f32, window_y: f32, camera: Camera3D, view: Rectangle) Ray {
    return z.getScreenToWorldRay(.{ window_x - view.x, window_y - view.y }, camera, view.width, view.height);
}

/// Whether a ray meets a box.
fn meetsBox(ray: Ray, low: Vec, high: Vec) bool {
    var enter: f32 = 0.0;
    var leave: f32 = inf(f32);
    inline for (0..3) |axis| {
        const to_low: f32 = (low[axis] - ray.position[axis]) / ray.direction[axis];
        const to_high: f32 = (high[axis] - ray.position[axis]) / ray.direction[axis];
        const nearer_side: f32 = @min(to_low, to_high);
        const farther_side: f32 = @max(to_low, to_high);
        enter = @max(enter, nearer_side);
        leave = @min(leave, farther_side);
    }
    return enter <= leave;
}

test "raytracer view: each pixel's ray is the engine's own through that place on the window" {
    const camera: Camera3D = cameraAt(vec(1.4, 2.1, 3.6), vec(-0.2, 0.9, 0.1));
    const pictures = [_]Picture{
        .{ .place = .whole(960.0, 540.0), .width = 320, .height = 180 },
        // A phone lying down: the camera looks through what a bar and an open drawer leave, the picture lies across
        // that view's edge, and its pixels are wider than high.
        .{
            .place = .{
                .window = Rectangle.init(0.0, 0.0, 915.0, 345.0),
                .view = Rectangle.init(448.0, 52.0, 467.0, 293.0),
                .area = Rectangle.init(310.0, 40.0, 280.0, 270.0),
            },
            .width = 70,
            .height = 135,
        },
    };
    for (pictures) |picture| {
        const grid: RayGrid = .init(camera, picture);
        const area: Rectangle = picture.place.area;
        for ([_]u32{ 0, picture.width / 3, picture.width - 1 }) |pixel_x| {
            for ([_]u32{ 0, picture.height / 4, picture.height - 1 }) |pixel_y| {
                const window_x: f32 = area.x + (_f32(pixel_x) + 0.5) / _f32(picture.width) * area.width;
                const window_y: f32 = area.y + (_f32(pixel_y) + 0.5) / _f32(picture.height) * area.height;
                const wanted: Ray = rayThrough(window_x, window_y, camera, picture.place.view);
                const through: Vec = grid.first + grid.right * splat(_f32(pixel_x)) + grid.down * splat(_f32(pixel_y));
                const direction: Vec = normalize3(through - grid.eye);
                inline for (0..3) |axis| {
                    try expectApproxEqAbs(wanted.position[axis], grid.eye[axis], 1.0e-5);
                    try expectApproxEqAbs(wanted.direction[axis], direction[axis], 1.0e-4);
                }
            }
        }
    }
}

/// Whether the box is seen anywhere on a line across the window - the column or the row at `place` - which goes on for
/// 200 points past the window on both sides: a ray every quarter of a point.
fn isSeenAlong(
    line: enum { column, row },
    place: f32,
    camera: Camera3D,
    view: Rectangle,
    low: Vec,
    high: Vec,
) bool {
    for (0..4 * 1_400) |quarter| {
        const along: f32 = _f32(quarter) * 0.25 - 200.0;
        const window_x: f32 = if (line == .column) place else along;
        const window_y: f32 = if (line == .column) along else place;
        if (meetsBox(rayThrough(window_x, window_y, camera, view), low, high)) {
            return true;
        }
    }
    return false;
}

test "raytracer view: the area of a box holds all of it, with background around it, and little more" {
    const low: Vec = vec(-1.0, 0.0, -1.0);
    const high: Vec = vec(1.0, 2.0, 1.0);
    const window: Rectangle = .init(0.0, 0.0, 915.0, 345.0);
    const Case = struct { camera: Camera3D, view: Rectangle, edges_on_window: u32 };
    const middle: Vec = vec(0.0, 0.96, 0.0);
    const under_bar: Rectangle = .init(0.0, 52.0, 915.0, 293.0);
    const cases = [_]Case{
        .{ .camera = cameraAt(vec(0.0, 1.33, 3.73), middle), .view = under_bar, .edges_on_window = 4 },
        .{ .camera = cameraAt(vec(3.1, 2.8, 2.2), middle), .view = under_bar, .edges_on_window = 3 },
        .{
            .camera = cameraAt(vec(-2.0, 0.4, 5.5), middle),
            .view = Rectangle.init(448.0, 52.0, 467.0, 293.0),
            .edges_on_window = 4,
        },
        // Nearer: the window cuts the box above and below. And beside it: the window's right edge cuts it.
        .{ .camera = cameraAt(vec(0.3, 1.0, 2.6), middle), .view = window, .edges_on_window = 2 },
        .{ .camera = cameraAt(vec(-2.6, 1.0, 4.0), vec(-2.6, 1.0, 0.0)), .view = window, .edges_on_window = 3 },
    };
    for (cases) |case| {
        const area: Rectangle = areaOfBox(low, high, case.camera, case.view, window);
        const area_right: f32 = area.x + area.width;
        const area_bottom: f32 = area.y + area.height;
        try expect(area.x >= 0.0 and area_right <= window.width);
        try expect(area.y >= 0.0 and area_bottom <= window.height);
        for ([_]f32{ area.x, area.y, area.width, area.height }) |points| {
            try expectEqual(@round(points), points);
        }

        // The box is seen, and nowhere outside the area.
        var is_seen: bool = false;
        for (0..69) |row| {
            for (0..183) |column| {
                const window_x: f32 = _f32(column) * 5.0 + 2.5;
                const window_y: f32 = _f32(row) * 5.0 + 2.5;
                if (meetsBox(rayThrough(window_x, window_y, case.camera, case.view), low, high)) {
                    is_seen = true;
                    try expect(window_x > area.x and window_x < area_right);
                    try expect(window_y > area.y and window_y < area_bottom);
                }
            }
        }
        try expect(is_seen);

        // An edge that is not the window's: the box is not yet seen two pixels of a phone's picture inside it, and is
        // seen a hundredth of the area inside it, and a point, and a little.
        const picture: Picture = .init(.{ .window = window, .view = case.view, .area = area }, 86_000);
        const two_pixels: f32 = 2.0 * @max(area.width / _f32(picture.width), area.height / _f32(picture.height));
        const hundredth: f32 = 0.0115 * @max(area.width, area.height) + 1.0;
        var edges_on_window: u32 = 0;
        inline for (.{
            .{ .column, area.x, 1.0, area.x > 0.0 },
            .{ .column, area_right, -1.0, area_right < window.width },
            .{ .row, area.y, 1.0, area.y > 0.0 },
            .{ .row, area_bottom, -1.0, area_bottom < window.height },
        }) |edge| {
            const line, const place: f32, const inwards: f32, const is_on_window: bool = edge;
            if (is_on_window) {
                edges_on_window += 1;
                const near: f32 = place + inwards * two_pixels;
                const far: f32 = place + inwards * hundredth;
                try expect(!isSeenAlong(line, near, case.camera, case.view, low, high));
                try expect(isSeenAlong(line, far, case.camera, case.view, low, high));
            }
        }
        try expectEqual(case.edges_on_window, edges_on_window);
    }

    // From inside the box, and with it behind the eye or far beside the view, there is no such part: all of the window.
    const view: Rectangle = window;
    for ([_]Camera3D{
        cameraAt(vec(0.0, 1.0, 0.8), middle),
        cameraAt(vec(0.0, 1.0, 4.0), vec(0.0, 1.0, 9.0)),
        cameraAt(vec(0.0, 1.0, 9.0), vec(30.0, 1.0, 0.0)),
    }) |camera| {
        try expectEqual(window, areaOfBox(low, high, camera, view, window));
    }
}

fn pictureOver(area: Rectangle, most_pixels: u32) Picture {
    return Picture.init(.{ .window = area, .view = area, .area = area }, most_pixels);
}

test "raytracer view: a picture has the shape of its area and no more pixels than it may" {
    const Case = struct { area: Rectangle, most_pixels: u32, width: u32, height: u32 };
    for ([_]Case{
        .{ .area = Rectangle.init(0.0, 0.0, 960.0, 540.0), .most_pixels = 360_000, .width = 800, .height = 450 },
        .{ .area = Rectangle.init(7.0, 9.0, 260.0, 260.0), .most_pixels = 86_528, .width = 294, .height = 294 },
        // A window of a pixel, and one no higher than a line: still a picture.
        .{ .area = Rectangle.init(0.0, 0.0, 5.0, 5.0), .most_pixels = 1, .width = 1, .height = 1 },
        .{ .area = Rectangle.init(0.0, 0.0, 9000.0, 1.0), .most_pixels = 100, .width = 100, .height = 1 },
    }) |case| {
        const picture: Picture = pictureOver(case.area, case.most_pixels);
        try expectEqual(case.width, picture.width);
        try expectEqual(case.height, picture.height);
    }

    for ([_][2]f32{ .{ 915, 345 }, .{ 412, 780 }, .{ 267, 256 }, .{ 1919, 1003 } }) |shape| {
        const area: Rectangle = .init(0.0, 0.0, shape[0], shape[1]);
        for ([_]u32{ 32_400, 86_000, 360_000, 921_600 }) |most_pixels| {
            const picture: Picture = pictureOver(area, most_pixels);
            try expect(picture.pixelCount() <= most_pixels);
            try expect(picture.pixelCount() > most_pixels - most_pixels / 100);
            const pixel_width: f32 = area.width / _f32(picture.width);
            const pixel_height: f32 = area.height / _f32(picture.height);
            try expectApproxEqAbs(@as(f32, 1.0), pixel_width / pixel_height, 0.015);
        }
    }
}

test "raytracer view: a picture is drawn where its area is, in shares of the window" {
    const place: Place = .{
        .window = Rectangle.init(0.0, 0.0, 800.0, 400.0),
        .view = Rectangle.init(0.0, 40.0, 800.0, 360.0),
        .area = Rectangle.init(200.0, 100.0, 400.0, 300.0),
    };
    try expectEqual([4]f32{ 0.25, 0.25, 0.5, 0.75 }, place.areaOnWindow());
    try expectEqual([4]f32{ 0.0, 0.0, 1.0, 1.0 }, Place.whole(915.0, 345.0).areaOnWindow());
}

test "raytracer view: tiles are few, alike, no larger than they may be, and cover every pixel once" {
    const Case = struct { width: u32, height: u32, most_pixels: u32, tiles: u32 };
    var times_covered: [960 * 540]u8 = undefined;
    for ([_]Case{
        // A phone lying down: three tiles of 208 x 208 covered it, the last of them 8 pixels wide.
        .{ .width = 424, .height = 160, .most_pixels = 208 * 208, .tiles = 2 },
        .{ .width = 160, .height = 424, .most_pixels = 208 * 208, .tiles = 2 },
        .{ .width = 293, .height = 293, .most_pixels = 44_000, .tiles = 2 },
        .{ .width = 960, .height = 540, .most_pixels = 128 * 128, .tiles = 32 },
        .{ .width = 611, .height = 37, .most_pixels = 1_000, .tiles = 23 },
        .{ .width = 8, .height = 8, .most_pixels = 131_072, .tiles = 1 },
        // Four tiles would do if a pixel could be cut: 1021 / 4 is 255.25, and 256 x 513 is 256 too many.
        .{ .width = 1021, .height = 513, .most_pixels = 131_072, .tiles = 6 },
    }) |case| {
        const grid: TileGrid = .init(case.width, case.height, case.most_pixels);
        try expectEqual(case.tiles, grid.count());

        const pixel_count: u32 = case.width * case.height;
        const is_counted: bool = pixel_count <= times_covered.len;
        @memset(&times_covered, 0);
        var pixels_in_tiles: u32 = 0;
        for (0..grid.count()) |index| {
            const tile: TileGrid.Tile = grid.tile(@intCast(index), case.width, case.height);
            pixels_in_tiles += tile.width * tile.height;
            try expect(tile.width * tile.height <= case.most_pixels);
            try expect(tile.width - case.width / grid.columns <= 1);
            try expect(tile.height - case.height / grid.rows <= 1);
            if (is_counted) {
                for (tile.y..tile.y + tile.height) |y| {
                    for (tile.x..tile.x + tile.width) |x| {
                        times_covered[y * case.width + x] += 1;
                    }
                }
            }
        }
        try expectEqual(pixel_count, pixels_in_tiles);
        if (is_counted) {
            for (times_covered[0..pixel_count]) |times| {
                try expectEqual(@as(u8, 1), times);
            }
        }
    }
}

test "raytracer view: a device that is late a dozen times in a row gets fewer pixels, down to the last step" {
    var steps: PixelSteps = .{ .steps = &.{ 86_000, 62_000, 43_500 } };
    const most_seconds: f32 = 0.045;
    const in_time: f32 = 0.033;
    const late: f32 = 0.05;
    const hidden: f32 = 3.0;

    // Late, but never a dozen times in a row; and then a page nobody looks at, which draws now and then.
    for (0..100) |picture| {
        const is_in_time: bool = picture % 12 == 11;
        steps.pictureTook(if (is_in_time) in_time else late, most_seconds);
    }
    for (0..100) |_| {
        steps.pictureTook(hidden, most_seconds);
    }
    try expectEqual(@as(u32, 86_000), steps.pixels());

    // Each step waits for a dozen of its own, and there is none after the last.
    steps.startOver();
    for ([_][2]u32{ .{ 86_000, 62_000 }, .{ 62_000, 43_500 }, .{ 43_500, 43_500 } }) |step| {
        const pixels_before: u32, const pixels_after: u32 = step;
        for (0..11) |_| {
            steps.pictureTook(late, most_seconds);
        }
        try expectEqual(pixels_before, steps.pixels());
        steps.pictureTook(late, most_seconds);
        try expectEqual(pixels_after, steps.pixels());
    }

    steps.startOver();
    try expectEqual(@as(u32, 86_000), steps.pixels());
}
