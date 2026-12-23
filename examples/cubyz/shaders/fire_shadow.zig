//! examples/cubyz/shaders/fire_shadow.zig - what a campfire's light passes through on its way to a point.
//!
//! The blocks around the nearest fire lie in a picture, one texel a block, which tells how much of the light a metre of
//! that block takes (`fire_occupancy.zig` paints it). A fragment within the fire's reach walks from its own place to
//! the fire, from block to block, and adds up what lies on the way. So the shadow of a trunk is as wide as the trunk
//! makes it, leaves let a little light through, and the edge of a shadow is soft where the way only cuts a corner.

const zm = @import("zm");
const Vec2 = zm.Vec2;
const Vec3 = zm.Vec3;
const exp = zm.exp;
const floor = zm.floor;
const vec2 = zm.vec2;
const vec3 = zm.vec3;

/// The box of blocks around the fire, in blocks a side. No fire reaches farther than 14 m.
pub const box_side: f32 = 32.0;
/// The box's layers lie in the picture in rows of eight.
pub const layers_across: f32 = 8.0;
pub const layers_down: f32 = 4.0;
/// More blocks than the longest way crosses: 14 m along a diagonal cross up to nine sides along each axis, 27 in all.
pub const most_blocks: u32 = 28;
/// How fast the light goes out in solid blocks: a tenth of a metre leaves half of it, half a metre 2 %.
const solid_takes: f32 = 8.0;
/// What reaches the deepest shadow all the same, thrown back by the ground and the trees around.
const always_left: f32 = 0.12;

/// The way from a point to the fire, and the block it has come to.
pub const Walk = struct {
    /// Whole numbers, counted from the box's lowest corner.
    block: Vec3,
    /// Where on the way the next side of a block comes along each axis: 0 is the point, 1 the fire.
    next_side: Vec3,
    /// From one such side to the next along each axis.
    side_to_side: Vec3,
    /// Which way the blocks count along each axis: 1 or -1.
    direction: Vec3,
    /// Where the way comes into the block, and where it goes out.
    comes_in_at: f32,
    goes_out_at: f32,
};

/// From `inside` a block, 0 to 1 along an axis, to the block's side that lies ahead.
fn toSideAhead(inside: f32, direction: f32) f32 {
    return if (direction > 0.0) 1.0 - inside else inside;
}

/// The way from `point` to `fire`, both in metres from the box's lowest corner, in the block it begins in.
pub fn begin(point: Vec3, fire: Vec3) Walk {
    const block: Vec3 = vec3(floor(point[0]), floor(point[1]), floor(point[2]));
    const way: Vec3 = vec3(fire[0] - point[0], fire[1] - point[1], fire[2] - point[2]);
    const direction: Vec3 = vec3(
        if (way[0] < 0.0) -1.0 else 1.0,
        if (way[1] < 0.0) -1.0 else 1.0,
        if (way[2] < 0.0) -1.0 else 1.0,
    );
    // Along an axis the way does not move on, the next side never comes.
    const side_to_side: Vec3 = vec3(
        1.0 / @max(@abs(way[0]), 1.0e-9),
        1.0 / @max(@abs(way[1]), 1.0e-9),
        1.0 / @max(@abs(way[2]), 1.0e-9),
    );
    const next_side: Vec3 = vec3(
        side_to_side[0] * toSideAhead(point[0] - block[0], direction[0]),
        side_to_side[1] * toSideAhead(point[1] - block[1], direction[1]),
        side_to_side[2] * toSideAhead(point[2] - block[2], direction[2]),
    );
    return .{
        .block = block,
        .next_side = next_side,
        .side_to_side = side_to_side,
        .direction = direction,
        .comes_in_at = 0.0,
        .goes_out_at = @min(@min(next_side[0], next_side[1]), next_side[2]),
    };
}

/// The same way, one block farther on.
pub fn next(walk: Walk) Walk {
    // Through an edge between blocks two sides come at once, and the way moves on along both axes.
    const moves: Vec3 = vec3(
        if (walk.next_side[0] <= walk.goes_out_at) 1.0 else 0.0,
        if (walk.next_side[1] <= walk.goes_out_at) 1.0 else 0.0,
        if (walk.next_side[2] <= walk.goes_out_at) 1.0 else 0.0,
    );
    const next_side: Vec3 = vec3(
        walk.next_side[0] + moves[0] * walk.side_to_side[0],
        walk.next_side[1] + moves[1] * walk.side_to_side[1],
        walk.next_side[2] + moves[2] * walk.side_to_side[2],
    );
    return .{
        .block = vec3(
            walk.block[0] + moves[0] * walk.direction[0],
            walk.block[1] + moves[1] * walk.direction[1],
            walk.block[2] + moves[2] * walk.direction[2],
        ),
        .next_side = next_side,
        .side_to_side = walk.side_to_side,
        .direction = walk.direction,
        .comes_in_at = walk.goes_out_at,
        .goes_out_at = @min(@min(next_side[0], next_side[1]), next_side[2]),
    };
}

/// How much of the way lies inside the block. The fire's own block counts for nothing: a torch held close to a wall is
/// inside the wall, and still shines.
pub fn partInside(walk: Walk) f32 {
    return if (walk.goes_out_at < 1.0) walk.goes_out_at - walk.comes_in_at else 0.0;
}

/// Where the picture holds `block`: the middle of its texel.
pub fn pictureUv(block: Vec3) Vec2 {
    const row: f32 = floor(block[2] / layers_across);
    const column: f32 = block[2] - row * layers_across;
    return vec2(
        (column * box_side + block[0] + 0.5) / (layers_across * box_side),
        (row * box_side + block[1] + 0.5) / (layers_down * box_side),
    );
}

/// The part of the fire's light that is left behind `solid_m` metres of solid block. A metre of leaves counts for less.
pub fn lightLeft(solid_m: f32) f32 {
    return always_left + (1.0 - always_left) * exp(-solid_m * solid_takes);
}
