//! THE GROUND UNDER A TRAINING CHARACTER: a forest floor of square columns, a third of a metre wide and flat on top -
//! what the land of a game of cubes is made of - and the contacts a robot makes with it.
//!
//!     Field      the columns' heights, a power of two a side, read round and round: a small field is an endless land
//!     Place      where on the field a character's world lies, and how much of its steps he meets: 0 is a flat floor
//!     Ground     the two together: how high the ground is anywhere in his world, and what he sees of it (`lookInto`)
//!     Hills      a field to learn on: gentle hills cut into terraces, and the flat places where one can begin
//!
//! THE CONTACTS (`pushGroundContacts`). Where the ground under a shape is level they are the floor's own, made by the
//! same functions with the floor at that height (`rbt.pushGeomFloorContacts`): flat ground gives the numbers a floor
//! gives, to the bit. Where a step passes under or beside a shape, its points are asked one by one:
//!
//!     a point over its column       the column's top, as a floor
//!     a point beside a higher one   its wall; from over its top, its edge, along the shortest way from the edge
//!     a point inside a column       the shortest way out: up, or through a side whose neighbour is lower than it
//!     a straight piece of a body    a capsule's axis or a box's edge: the edge of a step under it, between its ends
//!
//! A neighbour that is as high or lower adds nothing, so level ground has no seams to stumble over.
//!
//! FOR WHOM A FORCE DRAWS OVER THE LAND (`Field.wall_grip` 0, behind a game's capsule) a step's side has no friction,
//! and a step of the game's height lifts him. Held as by the floor he hung there: the toes of one leg under the next
//! step's edge, the leg stretched between them and a pull of four times his weight, until he was begun again.
//!
//! AND WHAT THE CAPSULE DOES NOT GET UP TO IS A WALL WITHOUT A TOP (`Field.walls`): it pushes level, through its
//! nearest side, and carries nobody. With tops he jumped onto a bank against which the capsule had only jumped, and
//! there he stood; or he hung on its edge, by a hand or with one leg over it as on a horse.
//!
//! BACKWARDS. On a top and at a wall a contact is a point of the body before a plane that stands still, as on a floor.
//! At a step's edge the edge stays and the body slides past it: the contact says so (`Touch.slide`, `rbt.EdgeSlide`),
//! and the step's walk back is exact there too (`rbt.edgeGeometryBackward`).
//!
//! COORDINATES are the robot's: metres, z up.

const std = @import("std");
const zm = @import("zm");
const zn = @import("zn");
const rbt = @import("robot");

const Allocator = std.mem.Allocator;
const Random = std.Random;
const Vec = zm.Vec;
const Quat = zm.Quat;
const vec = zm.vec;
const vec_zero = zm.vec_zero;
const splat = zm.splat;
const dot3 = zm.dot3;
const cross = zm.cross;
const length3 = zm.length3;
const normalize3 = zm.normalize3;
const rotate = zm.rotate;
const sinTurns = zm.sinTurns;
const assertf = zm.assertf;
const panicf = zm.panicf;
const _f32 = zm._f32;
const _i32 = zm._i32;
const _u32 = zm._u32;
const clamp = zm.clamp;
const clamp01 = zm.clamp01;
const lerp = zm.lerp;
const pi = zm.pi;

/// How many columns lie on a metre: a column is as wide as a cube of the game.
pub const columns_per_metre: f32 = 3;

/// A column's width in metres.
pub const column_width: f32 = 1.0 / columns_per_metre;

/// A column of a world's ground, counted along x and y from the one whose corner is the world's origin.
pub const Column = [2]i32;

/// The column along one axis at `metres`.
pub fn columnAlong(metres: f32) i32 {
    const column: i32 = @floor(metres * columns_per_metre);
    return column;
}

/// The column under a place.
pub fn columnUnder(place: Vec) Column {
    return .{ columnAlong(place[0]), columnAlong(place[1]) };
}

/// The column `along_x`, `along_y` columns on from `column`.
fn beside(column: Column, along_x: i32, along_y: i32) Column {
    return .{ column[0] +% along_x, column[1] +% along_y };
}

// =============================================================================
// THE GROUND: how high it is
// =============================================================================

/// THE COLUMNS' HEIGHTS, read round and round: past its last column comes its first again.
pub const Field = struct {
    /// The field is `1 << side_bits` columns a side.
    side_bits: u5,
    /// Each column's top in metres, row after row: x runs along a row.
    heights: []const f32,
    /// HOW MUCH A STEP HOLDS BACK who meets its side: the share of the floor's friction that its wall and its edge
    /// have. 1, as in every lesson: a toe that meets the step sticks to it as to the ground, and a leg must lift it. 0,
    /// for a body that a force draws over the land (`robot_track.Help`), which would hang him on every edge: he slides
    /// off it, and a step's wall pushes him up as much as back (`Touch.pushes`, `AtAStep.pushTouch`).
    wall_grip: f32 = 1,
    /// WHICH COLUMNS ARE WALLS, laid as `heights` is; null where every top can be trodden on. A wall goes up without
    /// end, and the way out of it is level. `heights` says how high the ground before it is: that is all he sees of it.
    walls: ?[]const bool = null,
    /// For whom stands on what has become a wall: walls have tops, as high as `heights` says, and hold him by
    /// `wall_grip` alone. He slides off.
    walls_have_tops: bool = false,

    /// How many columns a side.
    pub fn side(field: Field) usize {
        return @as(usize, 1) << field.side_bits;
    }

    /// Where `column` stands in `heights`, wherever it lies.
    fn indexOf(field: Field, column: Column) usize {
        const last: i32 = (@as(i32, 1) << field.side_bits) - 1;
        const x: usize = @intCast(column[0] & last);
        const y: usize = @intCast(column[1] & last);
        return y * field.side() + x;
    }

    /// The top of `column`.
    pub fn heightAt(field: Field, column: Column) f32 {
        return field.heights[field.indexOf(column)];
    }
};

/// Whether every column up to `columns_around` from `middle` is as high as it.
fn isFlatAround(field: Field, middle: Column, columns_around: i32) bool {
    const height: f32 = field.heightAt(middle);
    var along_y: i32 = -columns_around;
    while (along_y <= columns_around) : (along_y += 1) {
        var along_x: i32 = -columns_around;
        while (along_x <= columns_around) : (along_x += 1) {
            if (field.heightAt(beside(middle, along_x, along_y)) != height) {
                return false;
            }
        }
    }
    return true;
}

/// WHERE A CHARACTER's WORLD LIES ON THE FIELD, and how steep the field is for him. As it stands by default his ground
/// is a flat floor at 0.
pub const Place = struct {
    /// The field's column under his world's column 0, 0.
    shift: Column = .{ 0, 0 },
    /// The share of the field's heights he meets: 0 a flat floor, 1 the field as it is.
    steepness: f32 = 0,
    /// The field's height that is `base` in his world: where he began, or last had his steps changed.
    zero: f32 = 0,
    base: f32 = 0,

    /// THE FIELD AS IT IS: its column 0, 0 at the world's, every top as high as it says. In the game the field is the
    /// world about him.
    pub const as_it_is: Place = .{ .steepness = 1 };

    /// HE BEGINS AT `here` ON THE FIELD's COLUMN `flat`: that column's top is his world's 0, so whatever stood on a
    /// floor stands as it did.
    pub fn beginningOn(
        field: Field,
        flat: Column,
        here: Vec,
        steepness: f32,
    ) Place {
        const under: Column = columnUnder(here);
        const place: Place = .{
            .shift = .{ flat[0] -% under[0], flat[1] -% under[1] },
            .steepness = steepness,
            .zero = field.heightAt(flat),
        };
        return place;
    }

    /// Whether the field is flat around `here`, up to `columns_around` columns away.
    pub fn isFlatUnder(
        place: Place,
        field: Field,
        here: Vec,
        columns_around: i32,
    ) bool {
        const under: Column = columnUnder(here);
        return isFlatAround(field, beside(under, place.shift[0], place.shift[1]), columns_around);
    }
};

/// The lowest and the highest of some columns' tops, and whether one of them is a wall (`Ground.topsAround`).
pub const Tops = struct { lowest: f32, highest: f32, has_a_wall: bool = false };

/// How high a wall is (`Field.walls`), in metres: over whatever he can reach.
const endless: f32 = 1000;

/// How far around a place its level reaches, in metres (`Ground.levelAt`): under two columns and a half, which it looks
/// at.
pub const level_reach: f32 = 0.6;

/// A CHARACTER's GROUND.
pub const Ground = struct {
    field: Field,
    place: Place = .{},

    /// The top of one of his world's columns.
    pub fn topOf(ground: Ground, column: Column) f32 {
        const place: Place = ground.place;
        if (place.steepness == 0) {
            return place.base;
        }
        const on_the_field: Column = beside(column, place.shift[0], place.shift[1]);
        return place.base + place.steepness * (ground.field.heightAt(on_the_field) - place.zero);
    }

    /// Whether one of his world's columns is a wall (`Field.walls`).
    fn isWall(ground: Ground, column: Column) bool {
        const walls: []const bool = ground.field.walls orelse return false;
        return walls[ground.field.indexOf(beside(column, ground.place.shift[0], ground.place.shift[1]))];
    }

    /// How high a column is for whoever touches it: a wall has no end, unless he stands on it.
    fn solidTopOf(ground: Ground, column: Column) f32 {
        const has_no_end: bool = !ground.field.walls_have_tops and ground.isWall(column);
        return if (has_no_end) endless else ground.topOf(column);
    }

    /// How high the step up to `column` is from `below`: a wall is no step, however low (`Touch.rises`).
    fn riseTo(ground: Ground, column: Column, below: f32) f32 {
        return if (ground.isWall(column)) endless else ground.topOf(column) - below;
    }

    /// THE SAME LAND WITH OTHER STEPS, for one who stands at `here`: the top under him stays where it is, and the land
    /// around it rises and falls from there. Whoever stands on a flat place (`Place.isFlatUnder`) notices nothing.
    pub fn withSteepness(ground: Ground, here: Vec, steepness: f32) Ground {
        const under: Column = columnUnder(here);
        const shift: Column = ground.place.shift;
        const changed: Place = .{
            .shift = shift,
            .steepness = steepness,
            .zero = ground.field.heightAt(beside(under, shift[0], shift[1])),
            .base = ground.topOf(under),
        };
        return .{ .field = ground.field, .place = changed };
    }

    /// How high the ground is under a place.
    pub fn topUnder(ground: Ground, place: Vec) f32 {
        return ground.topOf(columnUnder(place));
    }

    /// The lowest and the highest top of the columns under an upright rectangle: `reach` to each side of `centre`.
    pub fn topsAround(ground: Ground, centre: Vec, reach: Vec) Tops {
        const first: Column = columnUnder(centre - reach);
        const last: Column = columnUnder(centre + reach);
        const under_the_corner: f32 = ground.solidTopOf(first);
        var tops: Tops = .{ .lowest = under_the_corner, .highest = under_the_corner };
        var y: i32 = first[1];
        while (y <= last[1]) : (y += 1) {
            var x: i32 = first[0];
            while (x <= last[0]) : (x += 1) {
                const top: f32 = ground.solidTopOf(.{ x, y });
                tops.lowest = @min(tops.lowest, top);
                tops.highest = @max(tops.highest, top);
                tops.has_a_wall = tops.has_a_wall or ground.isWall(.{ x, y });
            }
        }
        return tops;
    }

    /// THE LEVEL HE MEASURES HEIGHTS FROM at a place: the tops within `level_reach`, the nearer the heavier. It turns
    /// a step he walks over into a slope of a metre, so nothing he sees jumps; and it is a rule of his place alone, so
    /// the game can work it out as the lesson does.
    pub fn levelAt(ground: Ground, place: Vec) f32 {
        if (ground.place.steepness == 0) {
            return ground.place.base;
        }
        const middle: Column = columnUnder(place);
        var weighed_heights: f32 = 0;
        var weights: f32 = 0;
        const columns_around: i32 = 2;
        var along_y: i32 = -columns_around;
        while (along_y <= columns_around) : (along_y += 1) {
            var along_x: i32 = -columns_around;
            while (along_x <= columns_around) : (along_x += 1) {
                const column: Column = beside(middle, along_x, along_y);
                const away_x: f32 = (_f32(column[0]) + 0.5) * column_width - place[0];
                const away_y: f32 = (_f32(column[1]) + 0.5) * column_width - place[1];
                const away_squared: f32 = away_x * away_x + away_y * away_y;
                const nearness: f32 = 1 - away_squared / (level_reach * level_reach);
                if (nearness <= 0) {
                    continue;
                }
                const weight: f32 = nearness * nearness;
                weighed_heights += weight * ground.topOf(column);
                weights += weight;
            }
        }
        return weighed_heights / weights;
    }

    /// THE GROUND's MEAN HEIGHT over a level square of `width` metres about `place`, its sides along x and y. It goes
    /// from one top to the next as the square passes over the step: nothing he sees by it jumps, and how far it has
    /// gone tells where the step is. At most a column wide, so two columns along each axis hold the square.
    fn meanTopAround(ground: Ground, place: Vec, width: f32) f32 {
        assertf(width <= column_width, @src(), "a square of {d} m lies on more than two columns", .{width});
        const first: Column = columnUnder(place - splat(0.5 * width));
        var shares_of_the_second: [2]f32 = undefined;
        inline for (0..2) |axis| {
            const border: f32 = _f32(first[axis] + 1) * column_width;
            shares_of_the_second[axis] = clamp01((place[axis] + 0.5 * width - border) / width);
        }
        var mean: f32 = 0;
        for (0..4) |corner| {
            const is_second_along_x: bool = corner & 1 != 0;
            const is_second_along_y: bool = corner & 2 != 0;
            const share_x: f32 = if (is_second_along_x) shares_of_the_second[0] else 1 - shares_of_the_second[0];
            const share_y: f32 = if (is_second_along_y) shares_of_the_second[1] else 1 - shares_of_the_second[1];
            const column: Column = beside(first, @intFromBool(is_second_along_x), @intFromBool(is_second_along_y));
            mean += share_x * share_y * ground.topOf(column);
        }
        return mean;
    }
};

/// WHERE HE LOOKS AT THE GROUND, in metres ahead of his hips and to their left: a step at a walk and at a run.
const look_ahead = [7]f32{ -0.25, 0, 0.25, 0.5, 0.8, 1.2, 1.7 };
const look_across = [5]f32{ -0.5, -0.25, 0, 0.25, 0.5 };
/// The side of the square each of his looks takes in (`Ground.meanTopAround`).
const look_square: f32 = 0.25;
/// A look sees no higher and no deeper than this, in metres.
const look_range: f32 = 1;

/// How many numbers he sees of the ground (`lookInto`).
pub const look_width: usize = look_ahead.len * look_across.len;

/// THE GROUND AS HE SEES IT, into `out` (`look_width` numbers): its height over `level` at each of the places he looks
/// at, the nearest row first and each from his right to his left, from `frame` - his hips' place, turned about the
/// vertical the way he faces. IN STEPS OF THE GAME's LAND (`column_width`): one step is 1, as large as the other
/// numbers a policy reads. A flat floor (null) is zeros. One function for the lesson, the judge and the game.
pub fn lookInto(
    ground: ?Ground,
    frame: rbt.Pose,
    level: f32,
    out: []f32,
) void {
    assertf(out.len == look_width, @src(), "a look of {d} numbers, want {d}", .{ out.len, look_width });
    const seen: Ground = ground orelse {
        @memset(out, 0);
        return;
    };
    var index: usize = 0;
    for (look_ahead) |ahead| {
        for (look_across) |across| {
            const place: Vec = frame.pos + rotate(frame.rot, vec(ahead, across, 0));
            const height: f32 = seen.meanTopAround(place, look_square) - level;
            out[index] = clamp(height, -look_range, look_range) / column_width;
            index += 1;
        }
    }
}

// =============================================================================
// THE CONTACTS OF A POINT AND OF A STRAIGHT PIECE
// =============================================================================

/// A step up to this high may lift who is drawn against it, in metres: one of the game's, and half of another. What
/// is higher is a wall and lifts nobody.
const most_lifting_step: f32 = 1.5 * column_width;

/// ONE CONTACT WITH A STEP: the way it pushes, and where it is and how far (`rbt.PlaneContact`).
pub const Touch = struct {
    normal: Vec,
    contact: rbt.PlaneContact,
    /// What a step's edge or corner holds; null against a wall.
    slide: ?rbt.EdgeSlide = null,
    /// How high the step is, from the lower ground beside it, in metres.
    rises: f32 = 0,

    /// A ball about `centre` whose surface is `distance` from the ground along `normal`: the contact halfway between
    /// the two surfaces, where the plane functions put theirs.
    fn ofBall(
        normal: Vec,
        centre: Vec,
        radius: f32,
        distance: f32,
    ) Touch {
        const back: f32 = -distance / 2.0 - radius;
        const contact: rbt.PlaneContact = .{ .position = centre + splat(back) * normal, .distance = distance };
        return .{ .normal = normal, .contact = contact };
    }

    /// The same touch at a step's edge, which goes the way `edge` (zero: at its corner), of a body's `piece` from end
    /// to end (zero: of a ball).
    fn heldBy(touch: Touch, edge: Vec, piece: Vec) Touch {
        var held: Touch = touch;
        held.slide = .{ .edge = edge, .piece = piece };
        return held;
    }

    /// The same touch at a step so high.
    fn atStep(touch: Touch, rises: f32) Touch {
        var at_it: Touch = touch;
        at_it.rises = rises;
        return at_it;
    }

    /// THE WAY IT PUSHES HIM: out, and `lift` times as much up, where the step may lift him. A force that draws him on
    /// presses a toe under the next step's edge against its wall: pushed back alone, the toe stays there while the rest
    /// of him is drawn away over it.
    fn pushes(touch: Touch, lift: f32) Vec {
        const lifts: bool = lift > 0 and touch.rises <= most_lifting_step;
        if (!lifts) {
            return touch.normal;
        }
        const out: Vec = vec(touch.normal[0], touch.normal[1], 0);
        return normalize3(out + vec(0, 0, @max(touch.normal[2], lift * length3(out))));
    }
};

/// WHERE A BALL TOUCHES THE GROUND (`touchBall`).
pub const BallTouches = struct {
    /// The top of the column under its centre.
    top: ?rbt.PlaneContact = null,
    /// The walls or edges of the higher columns beside it, along x and along y, or the corner of the one between them.
    /// From inside a column, the way out through its side, first.
    sides: [2]?Touch = .{ null, null },
};

/// The plane of a level top.
fn planeAt(height: f32) rbt.Plane {
    return .{ .point = vec(0, 0, height), .normal = vec(0, 0, 1) };
}

/// One of the four level directions: along x or y, forwards or backwards.
fn direction(comptime axis: usize, toward: i32) Vec {
    var way: Vec = vec_zero;
    way[axis] = _f32(toward);
    return way;
}

/// Under this length a way has no direction, in metres.
const smallest_length: f32 = 1.0e-6;

/// A HIGHER COLUMN BESIDE A BALL: its wall where the centre is under its top, its edge where it is over it. `away`
/// points level from the wall to the ball, `gap` metres off.
fn touchSide(
    centre: Vec,
    radius: f32,
    margin: f32,
    away: Vec,
    gap: f32,
    top: f32,
) ?Touch {
    const over: f32 = centre[2] - top;
    if (over <= 0) {
        return .ofBall(away, centre, radius, gap - radius);
    }
    const from_the_edge: Vec = splat(gap) * away + vec(0, 0, over);
    const how_far: f32 = length3(from_the_edge);
    if (how_far >= radius + margin or how_far <= smallest_length) {
        return null;
    }
    const touch: Touch = .ofBall(from_the_edge / splat(how_far), centre, radius, how_far - radius);
    return touch.heldBy(cross(vec(0, 0, 1), away), vec_zero);
}

/// A way out of a column: level, `length` metres along `normal`, to ground that is `rises` metres lower.
const SideWay = struct { normal: Vec, length: f32, rises: f32 };

/// THE WAY OUT OF ITS COLUMN THROUGH A SIDE, for a point under its top: the nearest side whose neighbour is lower than
/// the point. Null where the point is over the top, where no side is open, or where up is nearer.
fn wayOutAtASide(
    ground: Ground,
    own: Column,
    own_top: f32,
    point: Vec,
) ?SideWay {
    const depth: f32 = own_top - point[2];
    var shortest: SideWay = .{ .normal = vec(0, 0, 1), .length = depth, .rises = 0 };
    if (depth <= 0) {
        return null;
    }
    inline for (0..2) |axis| {
        const across_the_column: f32 = point[axis] * columns_per_metre - _f32(own[axis]);
        for ([2]i32{ -1, 1 }) |toward| {
            var neighbour: Column = own;
            neighbour[axis] += toward;
            const top_outside: f32 = ground.solidTopOf(neighbour);
            const is_open: bool = top_outside < point[2];
            const to_the_side: f32 = column_width * (if (toward > 0) 1 - across_the_column else across_the_column);
            if (is_open and to_the_side < shortest.length) {
                shortest = .{
                    .normal = direction(axis, toward),
                    .length = to_the_side,
                    .rises = ground.riseTo(own, top_outside),
                };
            }
        }
    }
    const is_up: bool = shortest.normal[2] > 0;
    return if (is_up) null else shortest;
}

/// A wall's way out is looked for so many columns far: a metre and a third.
const most_columns_out: usize = 4;
/// However deep somebody is in a wall, it pushes as if he were so deep, in metres: he comes out at 1.3 m/s.
const deepest_in_a_wall: f32 = 0.05;

/// THE WAY OUT OF A WALL WITHOUT END (`Field.walls`), for a point inside of it: level, along x or y, to the nearest
/// column that is none. Null where there is none so near: then only the force that draws him brings him out.
fn wayOutOfAWall(ground: Ground, own: Column, point: Vec) ?SideWay {
    var nearest: ?SideWay = null;
    inline for (0..2) |axis| {
        const across_the_column: f32 = point[axis] * columns_per_metre - _f32(own[axis]);
        for ([2]i32{ -1, 1 }) |toward| {
            const to_the_side: f32 = column_width * (if (toward > 0) 1 - across_the_column else across_the_column);
            const columns_between: usize = for (0..most_columns_out) |between| {
                var outside: Column = own;
                outside[axis] += toward * (_i32(between) + 1);
                if (!ground.isWall(outside)) {
                    break between;
                }
            } else continue;
            const metres_out: f32 = to_the_side + _f32(columns_between) * column_width;
            const is_nearer: bool = if (nearest) |way| metres_out < way.length else true;
            if (is_nearer) {
                nearest = .{ .normal = direction(axis, toward), .length = metres_out, .rises = endless };
            }
        }
    }
    return nearest;
}

/// WHERE A BALL TOUCHES THE GROUND: a capsule's end, a sphere, or - with no radius - a box's corner. The ball is
/// smaller than a column, so along each axis only the side it is nearer to can be in reach.
pub fn touchBall(
    ground: Ground,
    centre: Vec,
    radius: f32,
    margin: f32,
) BallTouches {
    const reach: f32 = radius + margin;
    assertf(reach < 0.5 * column_width, @src(), "a ball of {d} m reaches past the next column", .{reach});
    var touches: BallTouches = .{};
    const own: Column = columnUnder(centre);
    const own_top: f32 = ground.solidTopOf(own);
    const is_in_an_endless_wall: bool = own_top == endless;
    if (is_in_an_endless_wall) {
        const way: SideWay = wayOutOfAWall(ground, own, centre) orelse return touches;
        const depth: f32 = @min(way.length, deepest_in_a_wall);
        touches.sides[0] = Touch.ofBall(way.normal, centre, radius, -depth - radius).atStep(way.rises);
        return touches;
    }
    if (wayOutAtASide(ground, own, own_top, centre)) |way| {
        const wall: Touch = .ofBall(way.normal, centre, radius, -way.length - radius);
        touches.sides[0] = wall.atStep(way.rises);
        return touches;
    }
    touches.top = rbt.planeSphere(planeAt(own_top), centre, radius, margin);

    var toward: Column = undefined;
    var gaps: [2]f32 = undefined;
    var tops: [2]f32 = undefined;
    inline for (0..2) |axis| {
        const across_the_column: f32 = centre[axis] * columns_per_metre - _f32(own[axis]);
        const is_past_the_middle: bool = across_the_column > 0.5;
        toward[axis] = if (is_past_the_middle) 1 else -1;
        gaps[axis] = column_width * (if (is_past_the_middle) 1 - across_the_column else across_the_column);
        var neighbour: Column = own;
        neighbour[axis] += toward[axis];
        tops[axis] = ground.solidTopOf(neighbour);
        const is_a_step_in_reach: bool = tops[axis] > own_top and gaps[axis] < reach;
        if (is_a_step_in_reach) {
            const away: Vec = -direction(axis, toward[axis]);
            if (touchSide(centre, radius, margin, away, gaps[axis], tops[axis])) |side| {
                touches.sides[axis] = side.atStep(ground.riseTo(neighbour, own_top));
            }
        }
    }
    // The column between the two: its upright corner, unless a side's wall stands before it.
    const corner: Column = beside(own, toward[0], toward[1]);
    const corner_top: f32 = ground.solidTopOf(corner);
    const corner_is_in_reach: bool = corner_top > own_top and gaps[0] < reach and gaps[1] < reach;
    const height_beside: f32 = @min(corner_top, centre[2]);
    const is_behind_a_side: bool = tops[0] >= height_beside or tops[1] >= height_beside;
    if (corner_is_in_reach and !is_behind_a_side) {
        const over: f32 = @max(centre[2] - corner_top, 0);
        const away: Vec = vec(-_f32(toward[0]) * gaps[0], -_f32(toward[1]) * gaps[1], over);
        const how_far: f32 = length3(away);
        const touches_it: bool = how_far < reach and how_far > smallest_length;
        const free: ?*?Touch = for (&touches.sides) |*slot| {
            if (slot.* == null) {
                break slot;
            }
        } else null;
        if (touches_it) {
            if (free) |slot| {
                const upright_edge: Vec = if (over > 0) vec_zero else vec(0, 0, 1);
                const touch: Touch = .ofBall(away / splat(how_far), centre, radius, how_far - radius);
                slot.* = touch.heldBy(upright_edge, vec_zero).atStep(ground.riseTo(corner, own_top));
            }
        }
    }
    return touches;
}

/// `touch` kept in `deepest`: in a free slot, or in the place of the shallowest where that one is shallower.
fn keepDeepest(deepest: []?Touch, touch: Touch) void {
    var shallowest: usize = 0;
    var shallowest_distance: f32 = touch.contact.distance;
    var is_deeper_than_one: bool = false;
    for (deepest, 0..) |slot, index| {
        const held: Touch = slot orelse {
            deepest[index] = touch;
            return;
        };
        if (held.contact.distance > shallowest_distance) {
            shallowest = index;
            shallowest_distance = held.contact.distance;
            is_deeper_than_one = true;
        }
    }
    if (is_deeper_than_one) {
        deepest[shallowest] = touch;
    }
}

/// THE EDGES OF THE STEPS UNDER A STRAIGHT PIECE OF A BODY, between its ends, which touch for themselves: a capsule's
/// axis with its radius, or a box's edge with none. The deepest are kept in `out_deepest`, beside those it holds.
///
/// Seen along a step's edge the piece is a line in an upright plane and the edge a point of it: the contact is at the
/// line's nearest point to it, square to the line. An edge pushes up and away from the higher column; a piece that
/// comes down into the higher column from over the lower one touches it with its end alone. And where the end is nearer
/// to the wall behind it than the piece is to the edge above it, the end is pushed back out and the edge does nothing:
/// a foot that kicks a step does not climb it.
pub fn touchEdges(
    ground: Ground,
    start: Vec,
    end: Vec,
    radius: f32,
    margin: f32,
    out_deepest: []?Touch,
) void {
    const way: Vec = end - start;
    inline for (0..2) |axis| {
        const along_the_edge: usize = 1 - axis;
        const least: f32 = @min(start[axis], end[axis]);
        const most: f32 = @max(start[axis], end[axis]);
        const last_border: i32 = columnAlong(most);
        var border: i32 = columnAlong(least) + 1;
        while (border <= last_border) : (border += 1) {
            // Where the piece passes over the border of two columns, and how high the two are there.
            const border_at: f32 = _f32(border) * column_width;
            const passing_share: f32 = (border_at - start[axis]) / way[axis];
            const passing: Vec = start + splat(passing_share) * way;
            var before: Column = undefined;
            before[axis] = border - 1;
            before[along_the_edge] = columnAlong(passing[along_the_edge]);
            var behind: Column = before;
            behind[axis] = border;
            const top_before: f32 = ground.solidTopOf(before);
            const top_behind: f32 = ground.solidTopOf(behind);
            const has_no_edge: bool = top_before == top_behind or @max(top_before, top_behind) == endless;
            if (has_no_edge) {
                continue;
            }
            const rises_behind: bool = top_behind > top_before;
            const over_the_edge: f32 = passing[2] - @max(top_before, top_behind);
            // The line's slope as it goes on along the axis: (-climb, run) is square to it, and up.
            const length_squared: f32 = way[axis] * way[axis] + way[2] * way[2];
            const line_length: f32 = @sqrt(length_squared);
            const run: f32 = @abs(way[axis]) / line_length;
            const climb: f32 = (if (way[axis] > 0) way[2] else -way[2]) / line_length;
            const pushes_away: bool = if (rises_behind) climb >= 0 else climb <= 0;
            const distance: f32 = over_the_edge * run - radius;
            const end_behind_the_wall: f32 = if (rises_behind) most - border_at else border_at - least;
            const out_is_nearer: bool = -over_the_edge * run > end_behind_the_wall;
            if (!pushes_away or distance >= margin or out_is_nearer) {
                continue;
            }
            const nearest_share: f32 = passing_share - over_the_edge * way[2] / length_squared;
            const is_between_the_ends: bool = nearest_share > 0 and nearest_share < 1;
            if (!is_between_the_ends) {
                continue;
            }
            var normal: Vec = vec(0, 0, run);
            normal[axis] = -climb;
            const nearest: Vec = start + splat(nearest_share) * way;
            const touch: Touch = .ofBall(normal, nearest, radius, distance);
            const at_the_edge: Touch = touch.heldBy(direction(along_the_edge, 1), way);
            const rises: f32 =
                if (rises_behind) ground.riseTo(behind, top_before) else ground.riseTo(before, top_behind);
            keepDeepest(out_deepest, at_the_edge.atStep(rises));
        }
    }
}

// =============================================================================
// THE CONTACTS OF A ROBOT
// =============================================================================

/// A capsule's slots after its two ends on the ground under them (`rbt.floorSlotsOf`): each end's two sides, then the
/// edges between them.
const capsule_side_slots: u64 = 2;
const capsule_edge_slots: u64 = 6;
/// A box's slots after its four corners: the edges of the steps under its own lower edges.
const box_edge_slots: u64 = 4;
/// Eight slots a geom: a contact's key is its geom above three bits of slot, as the floor's.
const slots_per_geom: u64 = 8;

/// An edge is trodden on where its way out is nearly up, and has more of the floor's friction the nearer; where less of
/// it than this share is up, it is met from the side and holds as a wall does (`Field.wall_grip`). At a run a shin lies
/// askew on an edge, and with the floor's friction there the edge held it against a pull of four weights.
const trodden_from: f32 = 0.8;

/// ONE GEOM AT A STEP: what its contacts share.
const AtAStep = struct {
    d: *rbt.Data,
    ground: Ground,
    body: u32,
    friction: f32,
    margin: f32,
    geom_key: u64,

    /// The contact against a top, in the geom's slot `slot`.
    fn pushTop(at: AtAStep, slot: u64, contact: ?rbt.PlaneContact) void {
        const is_on_a_wall: bool = if (contact) |held| at.ground.isWall(columnUnder(held.position)) else false;
        const grip: f32 = if (is_on_a_wall) at.ground.field.wall_grip else 1;
        at.push(slot, vec(0, 0, 1), grip * at.friction, contact);
    }

    /// A contact against a wall or an edge, if there is one, in the geom's slot `slot`.
    fn pushTouch(at: AtAStep, slot: u64, touch: ?Touch) void {
        const held: Touch = touch orelse return;
        const wall_grip: f32 = at.ground.field.wall_grip;
        const is_a_walls: bool = held.rises >= endless;
        const trodden: f32 = if (is_a_walls) 0 else clamp01((held.normal[2] - trodden_from) / (1 - trodden_from));
        const grip: f32 = lerp(wall_grip, 1, trodden);
        at.push(slot, held.pushes(1 - wall_grip), grip * at.friction, held.contact);
        at.d.contacts[at.d.contact_count - 1].slide = held.slide;
    }

    fn push(
        at: AtAStep,
        slot: u64,
        normal: Vec,
        friction: f32,
        contact: ?rbt.PlaneContact,
    ) void {
        const pushed_by: rbt.Floor = .{
            .plane = .{ .point = vec_zero, .normal = normal },
            .friction = friction,
            .margin = at.margin,
        };
        rbt.pushFloorContact(at.d, pushed_by, at.body, friction, at.geom_key | slot, contact);
    }
};

/// HOW FAR A SHAPE REACHES from its centre along the world's three axes, or null for a hull, which no plane function
/// takes.
fn reachOf(shape: rbt.GeomShape, rotation: Quat) ?Vec {
    const y_axis: Vec = @abs(rotate(rotation, vec(0, 1, 0)));
    return switch (shape) {
        .sphere => |sphere| splat(sphere.radius),
        .capsule => |capsule| splat(capsule.half_height) * y_axis + splat(capsule.radius),
        .cylinder => |cylinder| splat(cylinder.half_height) * y_axis + splat(cylinder.radius),
        .box => |box| splat(box.half_extent[0]) * @abs(rotate(rotation, vec(1, 0, 0))) +
            splat(box.half_extent[1]) * y_axis +
            splat(box.half_extent[2]) * @abs(rotate(rotation, vec(0, 0, 1))),
        .hull => null,
    };
}

/// A CAPSULE AT A STEP: each end's ball, then the edges under the piece between them.
fn pushCapsule(at: AtAStep, placed: rbt.Pose, half_height: f32, radius: f32) void {
    // zimr's capsule lies along its local y.
    const axis: Vec = rotate(placed.rot, vec(0, 1, 0));
    const ends: [2]Vec = .{ placed.pos + splat(half_height) * axis, placed.pos - splat(half_height) * axis };
    const touches: [2]BallTouches = .{
        touchBall(at.ground, ends[0], radius, at.margin),
        touchBall(at.ground, ends[1], radius, at.margin),
    };
    for (touches, 0..) |end_touches, end| {
        var top: ?rbt.PlaneContact = end_touches.top;
        if (top) |*contact| {
            // As on a floor: the frame turned to the capsule's axis.
            contact.tangent_hint = axis;
        }
        at.pushTop(end, top);
    }
    for (touches, 0..) |end_touches, end| {
        at.pushTouch(capsule_side_slots + 2 * end, end_touches.sides[0]);
        at.pushTouch(capsule_side_slots + 2 * end + 1, end_touches.sides[1]);
    }
    var edges: [slots_per_geom - capsule_edge_slots]?Touch = @splat(null);
    touchEdges(at.ground, ends[0], ends[1], radius, at.margin, &edges);
    for (edges, 0..) |edge, index| {
        at.pushTouch(capsule_edge_slots + index, edge);
    }
}

/// A box's eight corners from its centre, in the world's directions.
fn cornersOf(rotation: Quat, half_extent: Vec) [8]Vec {
    var corners: [8]Vec = undefined;
    for (&corners, 0..) |*corner, index| {
        const x: f32 = if (index & 1 != 0) half_extent[0] else -half_extent[0];
        const y: f32 = if (index & 2 != 0) half_extent[1] else -half_extent[1];
        const z: f32 = if (index & 4 != 0) half_extent[2] else -half_extent[2];
        corner.* = rotate(rotation, vec(x, y, z));
    }
    return corners;
}

/// A BOX AT A STEP: the corners of its lower half, each with the column it is in, at most four in the order a floor
/// takes them (`rbt.planeBox`); then the edges of the steps under its own lower edges.
fn pushBox(at: AtAStep, placed: rbt.Pose, half_extent: Vec) void {
    const corners: [8]Vec = cornersOf(placed.rot, half_extent);
    var slot: u64 = 0;
    for (corners) |corner| {
        const is_on_the_upper_half: bool = corner[2] > 0;
        if (is_on_the_upper_half or slot == box_edge_slots) {
            continue;
        }
        const touches: BallTouches = touchBall(at.ground, placed.pos + corner, 0, at.margin);
        const touches_anything: bool = touches.top != null or touches.sides[0] != null;
        if (touches_anything) {
            at.pushTop(slot, touches.top);
            at.pushTouch(slot, touches.sides[0]);
            slot += 1;
        }
    }
    var edges: [slots_per_geom - box_edge_slots]?Touch = @splat(null);
    for (corners, 0..) |corner, index| {
        for ([3]usize{ 1, 2, 4 }) |bit| {
            const is_the_edges_first_corner: bool = index & bit == 0;
            if (!is_the_edges_first_corner) {
                continue;
            }
            const other: Vec = corners[index | bit];
            const is_on_the_lower_half: bool = corner[2] + other[2] < 0;
            if (is_on_the_lower_half) {
                touchEdges(at.ground, placed.pos + corner, placed.pos + other, 0, at.margin, &edges);
            }
        }
    }
    for (edges, 0..) |edge, index| {
        at.pushTouch(box_edge_slots + index, edge);
    }
}

/// EVERY GEOM AGAINST THE GROUND, pushed as this step's contacts: `rbt.pushFloorContacts` on a forest floor (this
/// file's head). `friction` is the ground's, `margin` the distance within which a contact is made. A cylinder or a hull
/// on a step is refused (`error.UnsupportedFloorShape`). `d`'s bodies must be posed.
pub fn pushGroundContacts(
    m: *const rbt.Model,
    d: *rbt.Data,
    ground: Ground,
    friction: f32,
    margin: f32,
) error{UnsupportedFloorShape}!void {
    for (0..m.geom_count) |geom| {
        const body: u32 = m.geom_body[geom];
        if (body == rbt.world_body) {
            continue;
        }
        const placed: rbt.Pose = rbt.placedGeom(m, d, geom);
        const reach: Vec = reachOf(m.geom_shape[geom], placed.rot) orelse return error.UnsupportedFloorShape;
        const tops: Tops = ground.topsAround(placed.pos, reach + splat(margin));
        const is_level: bool = tops.lowest == tops.highest and !tops.has_a_wall;
        if (is_level) {
            const level_floor: rbt.Floor = .{ .plane = planeAt(tops.lowest), .friction = friction, .margin = margin };
            try rbt.pushGeomFloorContacts(m, d, level_floor, geom);
            continue;
        }
        const is_over_it_all: bool = placed.pos[2] - reach[2] > tops.highest + margin;
        if (is_over_it_all) {
            continue;
        }
        const at: AtAStep = .{
            .d = d,
            .ground = ground,
            .body = body,
            .friction = @max(m.geom_friction[geom], friction),
            .margin = margin,
            .geom_key = geom * slots_per_geom,
        };
        switch (m.geom_shape[geom]) {
            .sphere => |sphere| {
                const touches: BallTouches = touchBall(ground, placed.pos, sphere.radius, margin);
                at.pushTop(0, touches.top);
                at.pushTouch(1, touches.sides[0]);
                at.pushTouch(2, touches.sides[1]);
            },
            .capsule => |capsule| {
                pushCapsule(at, placed, capsule.half_height, capsule.radius);
            },
            .box => |box| {
                pushBox(at, placed, box.half_extent);
            },
            .cylinder, .hull => return error.UnsupportedFloorShape,
        }
    }
}

// =============================================================================
// HOW HIGH A ROBOT IS OVER THE GROUND
// =============================================================================

/// How far a ball about `centre` is over the top under it, under 0 where it is pressed in. In a wall, whose way out is
/// level, it stands on nothing: `rbt.no_shape_height`.
fn clearanceOf(ground: Ground, centre: Vec, radius: f32) f32 {
    const own: Column = columnUnder(centre);
    const own_top: f32 = ground.topOf(own);
    const is_in_a_wall: bool = wayOutAtASide(ground, own, own_top, centre) != null;
    return if (is_in_a_wall) rbt.no_shape_height else centre[2] - radius - own_top;
}

/// How far the shape `geom`, `placed` in the world, is over the ground: the least of its balls', its ends' or its
/// corners' (`clearanceOf`).
fn geomClearance(
    m: *const rbt.Model,
    placed: rbt.Pose,
    ground: Ground,
    geom: usize,
) f32 {
    switch (m.geom_shape[geom]) {
        .sphere => |sphere| return clearanceOf(ground, placed.pos, sphere.radius),
        .capsule => |capsule| {
            const half_axis: Vec = splat(capsule.half_height) * rotate(placed.rot, vec(0, 1, 0));
            return @min(
                clearanceOf(ground, placed.pos + half_axis, capsule.radius),
                clearanceOf(ground, placed.pos - half_axis, capsule.radius),
            );
        },
        .box => |box| {
            var least: f32 = rbt.no_shape_height;
            for (cornersOf(placed.rot, box.half_extent)) |corner| {
                least = @min(least, clearanceOf(ground, placed.pos + corner, 0));
            }
            return least;
        },
        .cylinder, .hull => panicf(@src(), "a cylinder or a hull on the ground: geom {d}", .{geom}),
    }
}

/// HOW FAR EACH BODY IS OVER THE GROUND UNDER IT, into `out`, one a body: what `rbt.bodyLowestPoints` says on a floor
/// at 0. `rbt.no_shape_height` for a body without a shape, or with nothing but walls about it. `positions` and
/// `rotations` are the bodies' own in the world: a simulated body's, or a reference's between two of its frames.
pub fn bodyClearances(
    m: *const rbt.Model,
    positions: []const Vec,
    rotations: []const Quat,
    ground: Ground,
    out: []f32,
) void {
    assertf(out.len == m.body_count, @src(), "{d} clearances for {d} bodies", .{ out.len, m.body_count });
    @memset(out, rbt.no_shape_height);
    for (0..m.geom_count) |geom| {
        const body: u32 = m.geom_body[geom];
        if (body == rbt.world_body) {
            continue;
        }
        const body_pose: rbt.Pose = .{ .pos = positions[body], .rot = rotations[body] };
        const from_body: rbt.Pose = .{ .pos = m.geom_local_position[geom], .rot = m.geom_local_rotation[geom] };
        out[body] = @min(out[body], geomClearance(m, body_pose.compose(from_body), ground, geom));
    }
}

/// A START RESTED ON THE GROUND, as `rbt.restOnFloor` rests one on a floor: lifted until nothing of him is pressed into
/// the top under it, `clearance` over it; never let down. What is in a wall does not lift him: its contact pushes it
/// back out. Returns the lift.
pub fn restOnGround(
    m: *const rbt.Model,
    d: *rbt.Data,
    ground: Ground,
    clearance: f32,
) f32 {
    var least: f32 = rbt.no_shape_height;
    for (0..m.geom_count) |geom| {
        if (m.geom_body[geom] != rbt.world_body) {
            least = @min(least, geomClearance(m, rbt.placedGeom(m, d, geom), ground, geom));
        }
    }
    return rbt.liftFreeRoot(m, d, rbt.restLift(clearance, least));
}

// =============================================================================
// A FIELD TO LEARN ON
// =============================================================================

/// GENTLE HILLS CUT INTO TERRACES, as the game's land is: waves laid over each other, rounded to whole steps. Each wave
/// goes round the field a whole number of times, so the hills go on past its border as if there were none.
pub const Hills = struct {
    side_bits: u5 = 6,
    /// A step's height in metres: a cube of the game.
    step: f32 = column_width,
    /// How many steps the hills rise over a column where they are steepest, before they are cut: a terrace is at least
    /// one over this many columns long.
    steepest: f32 = 0.3,
    /// How many waves, and how many times the shortest goes round the field.
    waves: u32 = 8,
    most_rounds: u32 = 4,
    seed: u32 = 1,

    /// The heights of a field of such hills (`Field.heights`), `gpa`'s.
    pub fn make(hills: Hills, gpa: Allocator) ![]f32 {
        const side: usize = @as(usize, 1) << hills.side_bits;
        const heights: []f32 = try gpa.alloc(f32, side * side);
        @memset(heights, 0);
        const rng: zn.Rng = .init(hills.seed);
        const rounds: f32 = _f32(2 * hills.most_rounds + 1);
        for (0..hills.waves) |wave| {
            const draws: zn.Rng = rng.split(_u32(wave));
            const rounds_x: f32 = @floor(draws.unitFloat(f32, 0) * rounds) - _f32(hills.most_rounds);
            const rounds_y: f32 = @floor(draws.unitFloat(f32, 1) * rounds) - _f32(hills.most_rounds);
            const phase: f32 = draws.unitFloat(f32, 2);
            // The longer a wave, the higher: no wave is steeper than the others.
            const times_round: f32 = @max(1, @sqrt(rounds_x * rounds_x + rounds_y * rounds_y));
            for (heights, 0..) |*height, index| {
                const x: f32 = _f32(index % side) / _f32(side);
                const y: f32 = _f32(index / side) / _f32(side);
                height.* += sinTurns(rounds_x * x + rounds_y * y + phase) / times_round;
            }
        }
        var steepest: f32 = smallest_length;
        for (heights, 0..) |height, index| {
            const x: usize = index % side;
            const y: usize = index / side;
            const next_x: f32 = heights[y * side + (x + 1) % side];
            const next_y: f32 = heights[((y + 1) % side) * side + x];
            steepest = @max(steepest, @max(@abs(next_x - height), @abs(next_y - height)));
        }
        for (heights) |*height| {
            height.* = hills.step * @round(height.* * hills.steepest / steepest);
        }
        return heights;
    }
};

/// A FLAT PLACE OF THE FIELD, where one can begin: the first column from `from` on, row after row and round again, with
/// its own height all around it, `columns_around` to each side. Null: the field has none.
pub fn flatPlaceFrom(field: Field, from: Column, columns_around: i32) ?Column {
    const side: usize = field.side();
    for (0..side * side) |index| {
        const middle: Column = beside(from, @intCast(index % side), @intCast(index / side));
        if (isFlatAround(field, middle, columns_around)) {
            return middle;
        }
    }
    return null;
}

// =============================================================================
// Tests
// =============================================================================

const expect = std.testing.expect;
const expectEqual = std.testing.expectEqual;
const expectApproxEqAbs = std.testing.expectApproxEqAbs;
const testing_allocator = std.testing.allocator;

/// A BODY OF THE THREE SHAPES GENO IS MADE OF, free to move: a ball, a capsule and a box side by side.
const ThreeShapes = rbt.Spec(.{
    .options = .{ .timestep = 1.0 / 240.0, .gravity = vec(0, 0, -9.81), .max_contacts = 32 },
    .bodies = &.{.{
        .name = "body",
        .joints = &.{.{ .name = "root", .kind = .free }},
        .geoms = &.{
            .{ .shape = .{ .sphere = .{ .radius = 0.08 } }, .pos = vec(0.3, 0, 0) },
            .{ .shape = .{ .capsule = .{ .half_height = 0.17, .radius = 0.06 } }, .pos = vec(-0.2, 0.1, 0) },
            .{ .shape = .{ .box = .{ .half_extent = vec(0.09, 0.035, 0.036) } }, .pos = vec(0, -0.2, 0) },
        },
    }},
});

/// A foot's box alone, free to move.
const OneBox = rbt.Spec(.{
    .options = .{ .timestep = 1.0 / 240.0, .gravity = vec(0, 0, -9.81), .max_contacts = 32 },
    .bodies = &.{.{
        .name = "box",
        .joints = &.{.{ .name = "root", .kind = .free }},
        .geoms = &.{.{ .shape = .{ .box = .{ .half_extent = vec(0.2, 0.05, 0.04) } } }},
    }},
});

/// A ball alone, free to move.
const OneBall = rbt.Spec(.{
    .options = .{ .timestep = 1.0 / 240.0, .gravity = vec(0, 0, -9.81), .max_contacts = 8 },
    .bodies = &.{.{
        .name = "ball",
        .joints = &.{.{ .name = "root", .kind = .free }},
        .geoms = &.{.{ .shape = .{ .sphere = .{ .radius = 0.12 } } }},
    }},
});

/// A field with one step: columns 0 to 3 along x at 0, 4 to 7 at 0.3 m.
fn oneStep(out_heights: *[64]f32) Field {
    for (out_heights, 0..) |*height, index| {
        height.* = if (index % 8 >= 4) 0.3 else 0;
    }
    return .{ .side_bits = 3, .heights = out_heights };
}

/// The step at x = 4/3 m, as it is.
const step_at: f32 = 4 * column_width;

test "robot_ground: level ground gives the floor's contacts to the bit" {
    const gpa: Allocator = testing_allocator;
    var m: rbt.Model = try ThreeShapes.build(gpa);
    defer m.deinit();
    var on_a_floor: rbt.Data = try .init(gpa, &m);
    defer on_a_floor.deinit();
    var on_the_ground: rbt.Data = try .init(gpa, &m);
    defer on_the_ground.deinit();
    var heights: [64]f32 = undefined;
    const field: Field = oneStep(&heights);
    const heights_all_alike: [64]f32 = @splat(0.25);
    const level_field: Field = .{ .side_bits = 3, .heights = &heights_all_alike };
    // A steep field he meets nothing of, and one that is level a quarter of a metre up.
    const grounds = [_]struct { ground: Ground, height: f32 }{
        .{ .ground = .{ .field = field }, .height = 0 },
        .{ .ground = .{ .field = level_field, .place = .{ .steepness = 1 } }, .height = 0.25 },
    };
    const rng: zn.Rng = .init(7);
    var contacts_seen: usize = 0;
    for (0..200) |pose| {
        const draws: zn.Rng = rng.split(_u32(pose));
        for (grounds) |given| {
            for ([2]*rbt.Data{ &on_a_floor, &on_the_ground }) |d| {
                var turn: Quat = undefined;
                inline for (0..4) |index| {
                    turn[index] = draws.unitFloat(f32, index) - 0.5;
                }
                const unit_turn: Quat = zm.normalizeQuat(turn);
                d.joint_positions[0] = 6 * draws.unitFloat(f32, 4) - 3;
                d.joint_positions[1] = 6 * draws.unitFloat(f32, 5) - 3;
                d.joint_positions[2] = given.height + 0.3 * draws.unitFloat(f32, 6);
                inline for (0..4) |index| {
                    d.joint_positions[3 + index] = unit_turn[index];
                }
                rbt.kinematics(&m, d);
                d.clearContacts();
            }
            const level_floor: rbt.Floor = .{ .plane = planeAt(given.height), .friction = 2 };
            try rbt.pushFloorContacts(&m, &on_a_floor, level_floor);
            try pushGroundContacts(&m, &on_the_ground, given.ground, 2, 0);
            try expectEqual(on_a_floor.contact_count, on_the_ground.contact_count);
            const count: usize = on_a_floor.contact_count;
            contacts_seen += count;
            for (on_a_floor.contacts[0..count], on_the_ground.contacts[0..count]) |expected, found| {
                try expectEqual(expected, found);
            }
        }
    }
    try expect(contacts_seen > 400);
}

test "robot_ground: a ball at a step touches its top, its wall and its edge" {
    var heights: [64]f32 = undefined;
    const ground: Ground = .{ .field = oneStep(&heights), .place = .{ .steepness = 1 } };
    const near: f32 = 1.0e-6;
    // Low beside the wall, 6 cm from it and 5 cm over the lower ground, with a radius of 10 cm: the ground 5 cm deep
    // and the wall 4 cm.
    const low: BallTouches = touchBall(ground, vec(step_at - 0.06, 0.5, 0.05), 0.1, 0);
    try expectApproxEqAbs(@as(f32, -0.05), low.top.?.distance, near);
    try expectEqual(vec(-1, 0, 0), low.sides[0].?.normal);
    try expectApproxEqAbs(@as(f32, -0.04), low.sides[0].?.contact.distance, near);
    // Halfway between the two surfaces: the ball's side at 4 cm in, the wall at 0.
    try expectApproxEqAbs(step_at + 0.02, low.sides[0].?.contact.position[0], near);
    try expect(low.sides[1] == null);
    // Over the edge, 6 cm before it and 8 cm above: exactly 10 cm from it, so a ball of 12 cm is 2 cm deep.
    const over: BallTouches = touchBall(ground, vec(step_at - 0.06, 0.5, 0.38), 0.12, 0);
    try expect(over.top == null);
    try expectApproxEqAbs(@as(f32, -0.02), over.sides[0].?.contact.distance, near);
    try expectApproxEqAbs(@as(f32, -0.6), over.sides[0].?.normal[0], 1.0e-5);
    try expectApproxEqAbs(@as(f32, 0.8), over.sides[0].?.normal[2], 1.0e-5);
    // Standing on the step near its edge: the top alone.
    const upstairs: BallTouches = touchBall(ground, vec(step_at + 0.01, 0.5, 0.35), 0.1, 0);
    try expectApproxEqAbs(@as(f32, -0.05), upstairs.top.?.distance, near);
    try expect(upstairs.sides[0] == null and upstairs.sides[1] == null);
}

test "robot_ground: a wall and a steep edge hold by the walls' share of the friction, and a step without any lifts" {
    const gpa: Allocator = testing_allocator;
    var m: rbt.Model = try OneBall.build(gpa);
    defer m.deinit();
    var d: rbt.Data = try .init(gpa, &m);
    defer d.deinit();
    var heights: [64]f32 = undefined;
    var ground: Ground = .{ .field = oneStep(&heights), .place = .{ .steepness = 1 } };
    // Low beside the wall, in it and in the lower ground, whose friction is 2 and whose way is up in every case; then
    // over the edge: from the side, 0.6 back and 0.8 up, and from nearly over it. And at a step twice as high, a wall.
    const Held = struct { centre: Vec, grip: f32, steepness: f32 = 1, friction: f32, pushes: Vec };
    const low: Vec = vec(step_at - 0.06, 0.5, 0.05);
    const beside_the_edge: Vec = vec(step_at - 0.06, 0.5, 0.38);
    const over_the_edge: Vec = vec(step_at - 0.028, 0.5, 0.396);
    const back: Vec = vec(-1, 0, 0);
    const half_up: Vec = vec(-@sqrt(0.5), 0, @sqrt(0.5));
    for ([_]Held{
        .{ .centre = low, .grip = 1, .friction = 2, .pushes = back },
        .{ .centre = low, .grip = 0.25, .friction = 0.5, .pushes = vec(-0.8, 0, 0.6) },
        .{ .centre = low, .grip = 0, .friction = 0, .pushes = half_up },
        .{ .centre = low, .grip = 0, .steepness = 2, .friction = 0, .pushes = back },
        .{ .centre = beside_the_edge, .grip = 1, .friction = 2, .pushes = vec(-0.6, 0, 0.8) },
        .{ .centre = beside_the_edge, .grip = 0, .friction = 0, .pushes = vec(-0.6, 0, 0.8) },
        .{ .centre = over_the_edge, .grip = 0, .friction = 1.6, .pushes = vec(-0.28, 0, 0.96) },
    }) |held| {
        ground.field.wall_grip = held.grip;
        ground.place.steepness = held.steepness;
        d.joint_positions[0..3].* = .{ held.centre[0], held.centre[1], held.centre[2] };
        rbt.kinematics(&m, &d);
        d.clearContacts();
        try pushGroundContacts(&m, &d, ground, 2, 0);
        const is_in_the_lower_ground: bool = held.centre[2] < 0.12;
        try expectEqual(@as(usize, if (is_in_the_lower_ground) 2 else 1), d.contact_count);
        const contact: rbt.Contact = d.contacts[d.contact_count - 1];
        try expectApproxEqAbs(held.friction, contact.friction[0], 1.0e-4);
        try expectApproxEqAbs(held.friction, contact.friction[1], 1.0e-4);
        try expect(length3(contact.normal - held.pushes) < 1.0e-5);
    }
}

test "robot_ground: out of a wall the way is level from anywhere, and who stands on it finds no hold" {
    const gpa: Allocator = testing_allocator;
    var m: rbt.Model = try OneBall.build(gpa);
    defer m.deinit();
    var d: rbt.Data = try .init(gpa, &m);
    defer d.deinit();
    var heights: [64]f32 = undefined;
    var walls: [64]bool = undefined;
    var field: Field = oneStep(&heights);
    for (&walls, heights) |*is_a_wall, height| {
        is_a_wall.* = height > 0;
    }
    field.wall_grip = 0;
    field.walls = &walls;
    // 10 cm and a column and a half behind its side: under where its top was, just over that, and 40 m up. He is
    // pushed as from 5 cm deep. Then standing on it, a centimetre deep.
    const Held = struct { centre: Vec, has_tops: bool = false, distance: f32, pushes: Vec };
    const out: f32 = -0.05 - 0.12;
    for ([_]Held{
        .{ .centre = vec(step_at + 0.1, 0.5, 0.15), .distance = out, .pushes = vec(-1, 0, 0) },
        .{ .centre = vec(step_at + 0.5, 0.5, 0.41), .distance = out, .pushes = vec(-1, 0, 0) },
        .{ .centre = vec(step_at + 0.5, 0.5, 40), .distance = out, .pushes = vec(-1, 0, 0) },
        .{ .centre = vec(step_at + 0.5, 0.5, 0.41), .has_tops = true, .distance = -0.01, .pushes = vec(0, 0, 1) },
    }) |held| {
        field.walls_have_tops = held.has_tops;
        d.joint_positions[0..3].* = .{ held.centre[0], held.centre[1], held.centre[2] };
        rbt.kinematics(&m, &d);
        d.clearContacts();
        try pushGroundContacts(&m, &d, .{ .field = field, .place = .{ .steepness = 1 } }, 2, 0);
        try expectEqual(@as(usize, 1), d.contact_count);
        const contact: rbt.Contact = d.contacts[0];
        try expectEqual(held.pushes, contact.normal);
        try expectApproxEqAbs(held.distance, contact.distance, 1.0e-5);
        try expectEqual(@as(f32, 0), contact.friction[0]);
    }
}

test "robot_ground: a point inside a step goes out the shortest way" {
    var heights: [64]f32 = undefined;
    const ground: Ground = .{ .field = oneStep(&heights), .place = .{ .steepness = 1 } };
    const near: f32 = 1.0e-6;
    // 3 cm behind the wall and 10 cm under the top: back out through the wall.
    const kicked: BallTouches = touchBall(ground, vec(step_at + 0.03, 0.5, 0.2), 0, 0);
    try expect(kicked.top == null);
    try expectEqual(vec(-1, 0, 0), kicked.sides[0].?.normal);
    try expectApproxEqAbs(@as(f32, -0.03), kicked.sides[0].?.contact.distance, near);
    // 3 cm behind it and 1 cm under the top: up.
    const trodden: BallTouches = touchBall(ground, vec(step_at + 0.03, 0.5, 0.29), 0, 0);
    try expectApproxEqAbs(@as(f32, -0.01), trodden.top.?.distance, near);
    try expect(trodden.sides[0] == null);
}

test "robot_ground: a sole across a step's edge is held by it" {
    var heights: [64]f32 = undefined;
    const ground: Ground = .{ .field = oneStep(&heights), .place = .{ .steepness = 1 } };
    const near: f32 = 1.0e-5;
    // Level and 1 cm deep, half of it over the lower ground: straight up, at the edge.
    var level: [2]?Touch = @splat(null);
    touchEdges(ground, vec(step_at - 0.1, 0.5, 0.29), vec(step_at + 0.1, 0.5, 0.29), 0, 0, &level);
    try expectApproxEqAbs(@as(f32, -0.01), level[0].?.contact.distance, near);
    try expectApproxEqAbs(step_at, level[0].?.contact.position[0], near);
    try expectEqual(vec(0, 0, 1), level[0].?.normal);
    try expect(level[1] == null);
    // Its toes up at 3 in 4 and 2 cm deep straight up: square to the sole, 1.6 cm.
    var toes_up: [2]?Touch = @splat(null);
    touchEdges(ground, vec(step_at - 0.08, 0.5, 0.22), vec(step_at + 0.08, 0.5, 0.34), 0, 0, &toes_up);
    try expectApproxEqAbs(@as(f32, -0.016), toes_up[0].?.contact.distance, near);
    try expectApproxEqAbs(@as(f32, -0.6), toes_up[0].?.normal[0], near);
    try expectApproxEqAbs(@as(f32, 0.8), toes_up[0].?.normal[2], near);
    // Its toes down into the step: the toes touch the top for themselves, the edge does nothing.
    var toes_down: [2]?Touch = @splat(null);
    touchEdges(ground, vec(step_at - 0.08, 0.5, 0.34), vec(step_at + 0.08, 0.5, 0.22), 0, 0, &toes_down);
    try expect(toes_down[0] == null);
    // A kick: 10 cm under the edge and 2 cm behind the wall. The toes are pushed back, the edge does nothing.
    var kicking: [2]?Touch = @splat(null);
    touchEdges(ground, vec(step_at - 0.16, 0.5, 0.2), vec(step_at + 0.02, 0.5, 0.2), 0, 0, &kicking);
    try expect(kicking[0] == null);
}

test "robot_ground: a contact's distance grows along its normal as its point moves" {
    const gpa: Allocator = testing_allocator;
    const hills: Hills = .{ .steepest = 1.5 };
    const heights: []f32 = try hills.make(gpa);
    defer gpa.free(heights);
    const field: Field = .{ .side_bits = hills.side_bits, .heights = heights };
    const ground: Ground = .{ .field = field, .place = .{ .steepness = 1 } };
    const rng: zn.Rng = .init(3);
    const radius: f32 = 0.09;
    const move: f32 = 1.0e-3;
    var sides_seen: usize = 0;
    for (0..4000) |draw| {
        const draws: zn.Rng = rng.split(_u32(draw));
        var centre: Vec = vec(20 * draws.unitFloat(f32, 0), 20 * draws.unitFloat(f32, 1), 0);
        centre[2] = ground.topUnder(centre) + 0.4 * draws.unitFloat(f32, 2) + 0.01;
        const here: BallTouches = touchBall(ground, centre, radius, 0);
        inline for (0..3) |axis| {
            var step: Vec = vec_zero;
            step[axis] = move;
            const after: BallTouches = touchBall(ground, centre + step, radius, 0);
            const before: BallTouches = touchBall(ground, centre - step, radius, 0);
            for (here.sides, after.sides, before.sides) |touch, touch_after, touch_before| {
                const held: Touch = touch orelse continue;
                const later: Touch = touch_after orelse continue;
                const earlier: Touch = touch_before orelse continue;
                // Where the three lie on one wall or one edge: a corner of the land in between has two slopes.
                const is_one_face: bool = dot3(later.normal, earlier.normal) > 0.999;
                if (is_one_face) {
                    const slope: f32 = (later.contact.distance - earlier.contact.distance) / (2 * move);
                    try expectApproxEqAbs(held.normal[axis], slope, 2.0e-2);
                    sides_seen += 1;
                }
            }
        }
    }
    try expect(sides_seen > 200);
}

test "robot_ground: what a step's edge holds, backwards, against differences" {
    // A PIECE OF A BODY ACROSS A STEP's EDGE, with a radius and with none, along the step's side and slanting past it,
    // and a ball at its edge. The contact - its place, its distance, its frame - is paired with cotangents at random;
    // the wrench `rbt.edgeGeometryBackward` gives is held against moving the body and turning it.
    const Piece = struct { start: Vec, end: Vec, radius: f32, is_a_ball: bool = false };
    // From the step's edge, 40 cm along it.
    const pieces = [_]Piece{
        .{ .start = vec(-0.05, 0, 0.001), .end = vec(0.11, 0.03, 0.012), .radius = 0 },
        .{ .start = vec(-0.09, 0.12, -0.02), .end = vec(0.02, 0.01, 0.003), .radius = 0 },
        .{ .start = vec(-0.12, 0, 0.01), .end = vec(0.10, 0.16, 0.07), .radius = 0.045 },
        .{ .start = vec(-0.03, 0.05, 0.02), .end = vec_zero, .radius = 0.05, .is_a_ball = true },
    };
    var heights: [64]f32 = undefined;
    const ground: Ground = .{ .field = oneStep(&heights), .place = .{ .steepness = 1 } };
    var prng: Random.DefaultPrng = .init(11);
    const random: Random = prng.random();
    const drawn = struct {
        fn way(from: Random) Vec {
            return vec(from.floatNorm(f32), from.floatNorm(f32), from.floatNorm(f32));
        }
    }.way;
    const Held = struct {
        const at_the_edge: Vec = vec(step_at, 0.4, 0.3);

        /// The contact of a piece moved by `shift` and turned by `turn` about `about`.
        fn of(
            on: Ground,
            piece: Piece,
            about: Vec,
            shift: Vec,
            turn: Vec,
        ) rbt.Contact {
            const angle: f32 = length3(turn);
            const is_turned: bool = angle > 0;
            const about_which: Vec = if (is_turned) turn / splat(angle) else vec(0, 0, 1);
            const rotation: Quat = zm.quatFromAxisAngle(about_which, angle);
            const start: Vec = about + shift + rotate(rotation, at_the_edge + piece.start - about);
            const end: Vec = about + shift + rotate(rotation, at_the_edge + piece.end - about);
            var deepest: [1]?Touch = .{null};
            if (piece.is_a_ball) {
                deepest[0] = touchBall(on, start, piece.radius, 0.02).sides[0];
            } else {
                touchEdges(on, start, end, piece.radius, 0.02, &deepest);
            }
            const touch: Touch = deepest[0].?;
            return .{
                .position = touch.contact.position,
                .normal = touch.normal,
                .tangent = rbt.contactFrame(touch.normal, vec_zero),
                .distance = touch.contact.distance,
                .friction = .{ 1, 1 },
                .body_a = 0,
                .body_b = 0,
                .slide = touch.slide,
            };
        }
    };
    var largest_miss: f32 = 0;
    for (pieces) |piece| {
        const about: Vec = Held.at_the_edge + piece.start + vec(0.07, -0.04, 0.3);
        const contact: rbt.Contact = Held.of(ground, piece, about, vec_zero, vec_zero);
        for (0..8) |_| {
            const bars: rbt.ContactBars = .{
                .point = drawn(random),
                .tangents = .{ drawn(random), drawn(random) },
                .distance = random.floatNorm(f32),
            };
            const normal_bar: Vec = drawn(random);
            const wrench: rbt.Force =
                rbt.edgeGeometryBackward(contact, contact.slide.?, piece.radius, about, bars, normal_bar);
            const shift: Vec = drawn(random);
            const turn: Vec = drawn(random);
            const exact: f32 = dot3(wrench.lin, shift) + dot3(wrench.ang, turn);
            const step: f32 = 5.0e-4;
            var paired: [2]f32 = undefined;
            for (&paired, [2]f32{ step, -step }) |*sum, moved| {
                const there: rbt.Contact = Held.of(ground, piece, about, splat(moved) * shift, splat(moved) * turn);
                sum.* = dot3(bars.point, there.position - contact.position) +
                    bars.distance * (there.distance - contact.distance) +
                    dot3(normal_bar, there.normal - contact.normal) +
                    dot3(bars.tangents[0], there.tangent[0] - contact.tangent[0]) +
                    dot3(bars.tangents[1], there.tangent[1] - contact.tangent[1]);
            }
            const differences: f32 = (paired[0] - paired[1]) / (2 * step);
            largest_miss = @max(largest_miss, @abs(exact - differences) / @max(1, @abs(exact)));
        }
    }
    try expect(largest_miss < 0.01);
}

test "robot_ground: a box dropped across a step's edge comes to rest on it" {
    const gpa: Allocator = testing_allocator;
    var m: rbt.Model = try OneBox.build(gpa);
    defer m.deinit();
    var d: rbt.Data = try .init(gpa, &m);
    defer d.deinit();
    var heights: [64]f32 = undefined;
    const ground: Ground = .{ .field = oneStep(&heights), .place = .{ .steepness = 1 } };
    // Its middle 6 cm behind the edge, so it can lie on the step with a third of it in the air.
    d.joint_positions[0] = step_at + 0.06;
    d.joint_positions[1] = 0.5;
    d.joint_positions[2] = 0.3 + 0.04 + 0.05;
    rbt.kinematics(&m, &d);
    for (0..480) |_| {
        d.clearContacts();
        try pushGroundContacts(&m, &d, ground, 1, 0);
        rbt.step(&m, &d);
        rbt.kinematics(&m, &d);
    }
    // On the step, level, still.
    try expectApproxEqAbs(@as(f32, 0.34), d.body_positions[1][2], 5.0e-3);
    try expect(rotate(d.body_orientations[1], vec(0, 0, 1))[2] > 0.999);
    try expect(length3(vec(d.joint_velocities[0], d.joint_velocities[1], d.joint_velocities[2])) < 1.0e-2);
}

test "robot_ground: how high each body is over the ground, on level ground, on a step and in its wall" {
    const gpa: Allocator = testing_allocator;
    var m: rbt.Model = try ThreeShapes.build(gpa);
    defer m.deinit();
    var d: rbt.Data = try .init(gpa, &m);
    defer d.deinit();
    const level_heights: [64]f32 = @splat(0.25);
    const level: Ground = .{ .field = .{ .side_bits = 3, .heights = &level_heights }, .place = .{ .steepness = 1 } };
    const rng: zn.Rng = .init(11);
    for (0..100) |pose| {
        const draws: zn.Rng = rng.split(_u32(pose));
        var turn: Quat = undefined;
        inline for (0..4) |index| {
            turn[index] = draws.unitFloat(f32, index) - 0.5;
        }
        const unit_turn: Quat = zm.normalizeQuat(turn);
        d.joint_positions[2] = draws.unitFloat(f32, 4);
        inline for (0..4) |index| {
            d.joint_positions[3 + index] = unit_turn[index];
        }
        rbt.kinematics(&m, &d);
        var over_a_floor: [2]f32 = undefined;
        rbt.bodyLowestPoints(&m, &d, &over_a_floor);
        var over_the_ground: [2]f32 = undefined;
        bodyClearances(&m, d.body_positions, d.body_orientations, level, &over_the_ground);
        try expectEqual(rbt.no_shape_height, over_the_ground[0]);
        try expectApproxEqAbs(over_a_floor[1] - 0.25, over_the_ground[1], 1.0e-6);
    }
    var heights: [64]f32 = undefined;
    const stepped: Ground = .{ .field = oneStep(&heights), .place = .{ .steepness = 1 } };
    const before_it: Vec = vec(step_at - 0.2, 0.5, 0.5);
    const on_it: Vec = vec(step_at + 0.2, 0.5, 0.5);
    const in_its_wall: Vec = vec(step_at + 0.02, 0.5, 0.1);
    try expectApproxEqAbs(@as(f32, 0.4), clearanceOf(stepped, before_it, 0.1), 1.0e-6);
    try expectApproxEqAbs(@as(f32, 0.1), clearanceOf(stepped, on_it, 0.1), 1.0e-6);
    try expectEqual(rbt.no_shape_height, clearanceOf(stepped, in_its_wall, 0.1));
}

test "robot_ground: a start is lifted out of the ground under it, and never let down" {
    const gpa: Allocator = testing_allocator;
    var m: rbt.Model = try OneBox.build(gpa);
    defer m.deinit();
    var d: rbt.Data = try .init(gpa, &m);
    defer d.deinit();
    var heights: [64]f32 = undefined;
    const ground: Ground = .{ .field = oneStep(&heights), .place = .{ .steepness = 1 } };
    const near: f32 = 1.0e-6;
    // Half of it on the step, 1 cm deep: 5 cm of clearance is 6 cm up.
    d.joint_positions[0] = step_at;
    d.joint_positions[1] = 0.5;
    d.joint_positions[2] = 0.3 + 0.04 - 0.01;
    rbt.kinematics(&m, &d);
    try expectApproxEqAbs(@as(f32, 0.06), restOnGround(&m, &d, ground, 0.05), near);
    try expectApproxEqAbs(@as(f32, 0.39), d.joint_positions[2], near);
    // High over the lower ground it stays where it is.
    d.joint_positions[0] = step_at - 0.5;
    d.joint_positions[2] = 0.7;
    rbt.kinematics(&m, &d);
    try expectEqual(@as(f32, 0), restOnGround(&m, &d, ground, 0.05));
    try expectEqual(@as(f32, 0.7), d.joint_positions[2]);
}

test "robot_ground: he sees the step ahead of him wherever he faces, and nothing on a flat floor" {
    var heights: [64]f32 = undefined;
    const ground: Ground = .{ .field = oneStep(&heights), .place = .{ .steepness = 1 } };
    var look: [look_width]f32 = undefined;
    // 65 cm before the step and facing it: his rows from 0.8 m on see it, from 0.05 m under his own level.
    const before_it: Vec = vec(step_at - 0.65, 0.5, 0.9);
    lookInto(ground, .{ .pos = before_it, .rot = .{ 0, 0, 0, 1 } }, 0.05, &look);
    for (look, 0..) |height, index| {
        const sees_the_step: bool = look_ahead[index / look_across.len] >= 0.8;
        const metres: f32 = if (sees_the_step) 0.25 else -0.05;
        try expectApproxEqAbs(metres / column_width, height, 1.0e-6);
    }
    // The step on his left: his column farthest to the left has half of its square over it.
    const quarter_turn: Quat = zm.quatFromAxisAngle(vec(0, 0, 1), -0.5 * pi);
    lookInto(ground, .{ .pos = vec(step_at - 0.5, 1.5, 0.9), .rot = quarter_turn }, 0, &look);
    for (look, 0..) |height, index| {
        const is_the_farthest_left: bool = index % look_across.len == look_across.len - 1;
        const metres: f32 = if (is_the_farthest_left) 0.15 else 0;
        try expectApproxEqAbs(metres / column_width, height, 1.0e-5);
    }
    lookInto(null, .{ .pos = before_it, .rot = .{ 0, 0, 0, 1 } }, 0, &look);
    for (look) |height| {
        try expectEqual(@as(f32, 0), height);
    }
}

test "robot_ground: the level is a slope over a step, and the ground itself where it is flat" {
    var heights: [64]f32 = undefined;
    const ground: Ground = .{ .field = oneStep(&heights), .place = .{ .steepness = 1 } };
    try expectApproxEqAbs(@as(f32, 0), ground.levelAt(vec(step_at - 0.65, 0.4, 0)), 1.0e-6);
    try expectApproxEqAbs(@as(f32, 0.3), ground.levelAt(vec(step_at + 0.65, 0.4, 0)), 1.0e-6);
    var before: f32 = 0;
    var largest_climb: f32 = 0;
    for (0..131) |centimetre| {
        const place: Vec = vec(step_at - 0.65 + 0.01 * _f32(centimetre), 0.4, 0);
        const level: f32 = ground.levelAt(place);
        try expect(level >= before - 1.0e-6);
        largest_climb = @max(largest_climb, level - before);
        before = level;
    }
    // Never more than 1 cm of climb over 1 cm of way.
    try expect(largest_climb < 0.01);
}

test "robot_ground: who begins on a flat place stands at 0, and his steps grow with the steepness" {
    const gpa: Allocator = testing_allocator;
    const hills: Hills = .{};
    const heights: []f32 = try hills.make(gpa);
    defer gpa.free(heights);
    const field: Field = .{ .side_bits = hills.side_bits, .heights = heights };
    const here: Vec = vec(-7.3, 12.9, 0.8);
    // Wherever one looks from there is somewhere to begin, and the first flat place from a flat place on is itself.
    for (0..100) |index| {
        const from: Column = .{ @intCast(11 * index), @intCast(17 * index) };
        const flat: Column = flatPlaceFrom(field, from, 3).?;
        try expectEqual(flat, flatPlaceFrom(field, flat, 3).?);
        const steepness: f32 = _f32(index % 5) / 4;
        const ground: Ground = .{ .field = field, .place = .beginningOn(field, flat, here, steepness) };
        const around: Tops = ground.topsAround(here, splat(0.9));
        try expectEqual(@as(f32, 0), around.lowest);
        try expectEqual(@as(f32, 0), around.highest);
        try expectEqual(@as(f32, 0), ground.levelAt(here));
    }
    const begun_on: Column = flatPlaceFrom(field, .{ 0, 0 }, 3).?;
    const whole: Ground = .{ .field = field, .place = .beginningOn(field, begun_on, here, 1) };
    const half: Ground = .{ .field = field, .place = .beginningOn(field, begun_on, here, 0.5) };
    // His steps changed elsewhere on the land: the top under him stays, and the land around it differs from it by the
    // share.
    const there: Vec = here + vec(5.1, -3.4, 0);
    const kept: f32 = whole.topUnder(there);
    const changed: Ground = whole.withSteepness(there, 0.25);
    try expectApproxEqAbs(kept, changed.topUnder(there), 1.0e-6);
    const beyond: Vec = there + vec(0.9, 2.3, 0);
    try expectApproxEqAbs(kept + 0.25 * (whole.topUnder(beyond) - kept), changed.topUnder(beyond), 1.0e-6);
    var highest: f32 = 0;
    for (0..64) |x| {
        const column: Column = .{ @intCast(x), 5 };
        try expectEqual(0.5 * whole.topOf(column), half.topOf(column));
        highest = @max(highest, @abs(whole.topOf(column)));
    }
    try expect(highest >= column_width);
}
