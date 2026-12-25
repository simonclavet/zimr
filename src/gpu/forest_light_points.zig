//! POINTS OF LIGHT IN THE AIR: what light comes to a place from each of six sides, known at the points of a few grids
//! around the eye. Some of them cast rays in every frame; whoever draws a surface reads the points around it.
//!
//! A surface of cubes looks along an axis, so what a point keeps for that side is all it needs.
//!
//!     level 0    64 x 64 x 32 points, one for each cube of the finest ring: the light on each face near the eye
//!     level 1    as many, one for each block of 2 x 2 x 2 cubes; level 2, of 4 x 4 x 4; and so on
//!
//! A pipe keeps the levels it wants (`Reader.firstLevel`): a computer from level 0 on, a phone from 1 or 2. Towards
//! the edge of a level its light fades into the next one's.
//!
//! A point's place in memory is its block's number modulo 64, 64 and 32, so nothing moves when the eye does: a point
//! knows which block it was filled for, and one that was filled for another block is empty.
//!
//! WHAT A POINT KEEPS for each side: one word for the light of the sun and the sky after it has bounced, and of the
//! sky itself; one for the light of the fires after it has bounced. The two are apart so that a flame can flicker
//! without a ray cast again. What comes straight from the sun and from the fires is not in them: a point keeps the
//! share of it that arrives there, and a surface works out the rest exactly.
//!
//! The light is kept as what a white surface would shine with: irradiance over pi.

const zm = @import("zm");
const vr = @import("voxel_ray.zig");

const Place = vr.Place;
const Vec = zm.Vec;
const _f32 = zm._f32;
const _i32 = zm._i32;
const clamp01 = zm.clamp01;
const max = zm.max;
const min = zm.min;
const splat = zm.splat;

/// The points of a level along x and y, and along z.
pub const level_width: u32 = 64;
pub const level_height: u32 = 32;
pub const points_per_level: u32 = level_width * level_width * level_height;
/// The most levels a pipe may keep.
pub const most_levels: u32 = 6;

/// How many of a level's points are under the eye: the woods stand above it.
const points_below: i32 = 11;

/// Over how many points a level fades into the next one.
const fade_points: f32 = 6.0;

/// A point's words.
pub const point_words: u32 = 16;
/// Which block it was filled for (`identityOf`), and whether it is a memory only (`memoryOf`).
pub const word_identity: u32 = 0;
/// How often it has cast its rays, counted on without an end; for how many rounds it has been a memory.
pub const word_turns: u32 = 1;
/// Six of each, one for a side (`vr.sideNormal`): the light on the surfaces around the point that look that way. 0
/// says that it has found none; the darkest light is 1.
pub const word_sky: u32 = 2;
pub const word_fire: u32 = 8;
/// The share of the sun's light, and of the fires', that arrives on those surfaces, for each axis (`packShares`): of
/// the two that look along it, the one that looks towards the light.
pub const word_sun_shares: u32 = 14;
pub const word_fire_shares: u32 = 15;

// ---- Light in a word ----

/// 2 to a whole power from -126 to 127.
inline fn powerOfTwo(power: i32) f32 {
    return @bitCast(@as(u32, @bitCast(power + 127)) << 23);
}

/// The most light a word holds.
pub const most_light: f32 = 65408.0;

/// Light in one word: 9 bits for each of red, green and blue, and 5 for a power of two they share. `chance`, from 0
/// to 1, decides which way each is rounded, so that a mean that grows by less than a step still grows.
pub inline fn packLight(light: Vec, chance: f32) u32 {
    const largest: f32 = min(max(light[0], max(light[1], light[2])), most_light);
    if (!(largest > 1.0e-7)) {
        return 0;
    }
    // The power of two just above the largest: its bits say it.
    const above: i32 = _i32((@as(u32, @bitCast(largest)) >> 23) & 0xFF) - 126;
    const shared: i32 = max(above + 15, 0);
    const scale: f32 = powerOfTwo(24 - shared);
    const red: u32 = @trunc(min(max(light[0], 0.0) * scale + chance, 511.0));
    const green: u32 = @trunc(min(max(light[1], 0.0) * scale + chance, 511.0));
    const blue: u32 = @trunc(min(max(light[2], 0.0) * scale + chance, 511.0));
    return red | (green << 9) | (blue << 18) | (@as(u32, @bitCast(shared)) << 27);
}

pub inline fn unpackLight(word: u32) Vec {
    const scale: f32 = powerOfTwo(_i32(word >> 27) - 24);
    return .{
        _f32(word & 511) * scale,
        _f32((word >> 9) & 511) * scale,
        _f32((word >> 18) & 511) * scale,
        0.0,
    };
}

/// Three shares from 0 to 1 in one word, one for each axis, in steps of a 1023rd. `chance` rounds them, as above.
pub inline fn packShares(shares: Vec, chance: f32) u32 {
    const x: u32 = @trunc(min(clamp01(shares[0]) * 1023.0 + chance, 1023.0));
    const y: u32 = @trunc(min(clamp01(shares[1]) * 1023.0 + chance, 1023.0));
    const z: u32 = @trunc(min(clamp01(shares[2]) * 1023.0 + chance, 1023.0));
    return x | (y << 10) | (z << 20);
}

pub inline fn unpackShare(word: u32, axis: u32) f32 {
    return _f32((word >> @intCast(10 * axis)) & 1023) / 1023.0;
}

// ---- Where the points are ----

/// How far apart a level's points are, in cubes of the finest ring: the width of their blocks.
pub inline fn spacingOf(level: u32) i32 {
    return @as(i32, 1) << @intCast(level);
}

/// The block of a level that a place lies in.
pub inline fn blockAt(level: u32, place: Vec) Place {
    const low: Vec = @floor(place / splat(_f32(spacingOf(level))));
    return .{ .x = @trunc(low[0]), .y = @trunc(low[1]), .z = @trunc(low[2]) };
}

/// The lowest block of a level's window around the eye.
pub inline fn firstBlock(level: u32, eye: Vec) Place {
    const around: Place = blockAt(level, eye);
    const half: i32 = _i32(level_width / 2);
    return .{ .x = around.x - half, .y = around.y - half, .z = around.z - points_below };
}

inline fn isInWindow(block: Place, first: Place) bool {
    return @as(u32, @bitCast(block.x -% first.x)) < level_width and
        @as(u32, @bitCast(block.y -% first.y)) < level_width and
        @as(u32, @bitCast(block.z -% first.z)) < level_height;
}

/// Which of its level's points is a block's.
pub inline fn pointOf(block: Place) u32 {
    const x: u32 = @as(u32, @bitCast(block.x)) & (level_width - 1);
    const y: u32 = @as(u32, @bitCast(block.y)) & (level_width - 1);
    const z: u32 = @as(u32, @bitCast(block.z)) & (level_height - 1);
    return x + level_width * (y + level_width * z);
}

/// The block in a window that a level's point is for.
pub inline fn blockOf(point: u32, first: Place) Place {
    const x: i32 = _i32(point & (level_width - 1));
    const y: i32 = _i32((point / level_width) & (level_width - 1));
    const z: i32 = _i32((point / (level_width * level_width)) & (level_height - 1));
    return .{
        .x = first.x + ((x - first.x) & _i32(level_width - 1)),
        .y = first.y + ((y - first.y) & _i32(level_width - 1)),
        .z = first.z + ((z - first.z) & _i32(level_height - 1)),
    };
}

/// What tells a block from every other that comes to the same point: the low bits of its numbers. Never 0.
pub inline fn identityOf(block: Place) u32 {
    const x: u32 = @as(u32, @bitCast(block.x)) & 2047;
    const y: u32 = @as(u32, @bitCast(block.y)) & 1023;
    const z: u32 = @as(u32, @bitCast(block.z)) & 1023;
    return (x | (y << 11) | (z << 21)) | (1 << 31);
}

/// The identity of a point right beside which the land has just changed. What it knew is a MEMORY from then on. To the
/// land it is empty. But when a tree is cut, its wood leaves the land, falls through the air where it stood, and would
/// be dark there all at once: so whatever is no part of the land still asks a memory (`Points.gatherTurned`).
pub inline fn memoryOf(identity: u32) u32 {
    return identity & 0x7FFF_FFFF;
}

/// For how many rounds a memory lasts, two seconds in a game with 8 frames a round. From round to round it counts less.
pub const memory_rounds: u32 = 16;

/// The eight points around a place, on one level.
pub const Around = struct {
    /// The lowest of their blocks, and how far the place is from it to the next, from 0 to 1.
    block: Place,
    share: Vec,
    /// How much the level counts there: 1 inside, less towards its edge, 0 where it does not have all eight.
    level_share: f32,

    pub inline fn cornerBlock(around: Around, corner: u32) Place {
        return .{
            .x = around.block.x + _i32(corner & 1),
            .y = around.block.y + _i32((corner >> 1) & 1),
            .z = around.block.z + _i32((corner >> 2) & 1),
        };
    }

    pub inline fn cornerWeight(around: Around, corner: u32) f32 {
        const along_x: f32 = if ((corner & 1) != 0) around.share[0] else 1.0 - around.share[0];
        const along_y: f32 = if ((corner & 2) != 0) around.share[1] else 1.0 - around.share[1];
        const along_z: f32 = if ((corner & 4) != 0) around.share[2] else 1.0 - around.share[2];
        return along_x * along_y * along_z;
    }
};

pub inline fn pointsAround(level: u32, place: Vec, eye: Vec) Around {
    const spacing: Vec = splat(_f32(spacingOf(level)));
    const scaled: Vec = place / spacing - splat(0.5);
    const low: Vec = @floor(scaled);
    // From the middle of the window to its edge, less the point beyond that a mean needs.
    const half_width: f32 = _f32(level_width / 2) - 2.0;
    const half_height: f32 = _f32(level_height / 2) - 2.0;
    const above_eye: f32 = _f32(level_height / 2) - _f32(points_below) - 1.5;
    const from_eye: Vec = scaled - eye / spacing;
    const inside_x: f32 = half_width - @abs(from_eye[0] + 0.5);
    const inside_y: f32 = half_width - @abs(from_eye[1] + 0.5);
    const inside_z: f32 = half_height - @abs(from_eye[2] - above_eye);
    return .{
        .block = .{ .x = @trunc(low[0]), .y = @trunc(low[1]), .z = @trunc(low[2]) },
        .share = scaled - low,
        .level_share = clamp01(min(inside_x, min(inside_y, inside_z)) / fade_points),
    };
}

/// How far before a surface its light is looked up, as a share of the points' spacing: a point behind a surface knows
/// nothing of the light on it. On level 0 it is the middle of the open cube before the face.
pub const before_surface: f32 = 0.5;

/// Which share of the points before a thing has to know something for their level to count in full (`gatherTurned`).
/// Along the edges of a trunk it is half of them, less those too far off to count (`sumOfPoints`).
const enough_points: f32 = 0.49;

/// What the points know of the light on a surface: see the top of this file.
pub const Gathered = struct {
    sky: Vec,
    fire: Vec,
    sun_share: f32,
    fire_share: f32,
    /// 0 where no point knows anything.
    weight: f32,
    /// How much of the light is not the points' to know: 0, more towards the end of the last level, 1 beyond it. The
    /// reader adds this share of whatever it has for far away.
    far_share: f32 = 0.0,

    pub const nothing: Gathered = .{
        .sky = splat(0.0),
        .fire = splat(0.0),
        .sun_share = 0.0,
        .fire_share = 0.0,
        .weight = 0.0,
    };

    inline fn add(sum: *Gathered, other: Gathered, weight: f32) void {
        sum.sky += splat(weight) * other.sky;
        sum.fire += splat(weight) * other.fire;
        sum.sun_share += weight * other.sun_share;
        sum.fire_share += weight * other.fire_share;
        sum.weight += weight;
    }

    /// The mean of a sum, with a weight of 1.
    inline fn mean(sum: Gathered) Gathered {
        const whole: f32 = 1.0 / sum.weight;
        return .{
            .sky = sum.sky * splat(whole),
            .fire = sum.fire * splat(whole),
            .sun_share = sum.sun_share * whole,
            .fire_share = sum.fire_share * whole,
            .weight = 1.0,
        };
    }
};

/// READING THE POINTS through what a reader has, a kernel or the shader of a picture:
///
///     reader.pointWord(index: u32) u32    a word of the points' buffer
///     reader.eye() Vec                    the eye the levels lie around, in this frame
///     reader.firstLevel() u32             the finest level the buffer has: its points come first
///     reader.levelCount() u32             how many levels it has
pub fn Points(comptime Reader: type) type {
    return struct {
        /// Where a block's point begins in the buffer.
        pub inline fn startOf(reader: Reader, level: u32, block: Place) u32 {
            return ((level - reader.firstLevel()) * points_per_level + pointOf(block)) * point_words;
        }

        /// What a block's point knows of the light on a surface that looks along `side`. Its weight is 0 when the
        /// point was filled for another block, or has found no such surface yet. A memory has a smaller one, for who
        /// asks for memories too.
        inline fn read(
            comptime with_memories: bool,
            reader: Reader,
            level: u32,
            block: Place,
            side: u32,
        ) Gathered {
            const start: u32 = startOf(reader, level, block);
            const identity: u32 = reader.pointWord(start + word_identity);
            var counts: f32 = if (identity == identityOf(block)) 1.0 else 0.0;
            if (with_memories and identity == memoryOf(identityOf(block))) {
                counts = 1.0 - _f32(reader.pointWord(start + word_turns)) / _f32(memory_rounds);
            }
            if (counts <= 0.0) {
                return .nothing;
            }
            const sky: u32 = reader.pointWord(start + word_sky + side);
            if (sky == 0) {
                return .nothing;
            }
            return .{
                .sky = unpackLight(sky),
                .fire = unpackLight(reader.pointWord(start + word_fire + side)),
                .sun_share = unpackShare(reader.pointWord(start + word_sun_shares), side >> 1),
                .fire_share = unpackShare(reader.pointWord(start + word_fire_shares), side >> 1),
                .weight = counts,
            };
        }

        /// What the eight points around a place know of a side, added up by how near they are. Its weight is the share
        /// of them that knows anything.
        inline fn sumOfPoints(
            comptime with_memories: bool,
            reader: Reader,
            level: u32,
            around: Around,
            side: u32,
        ) Gathered {
            var sum: Gathered = .nothing;
            var corner: u32 = 0;
            while (corner < 8) : (corner += 1) {
                const weight: f32 = around.cornerWeight(corner);
                if (weight > 0.002) {
                    const one: Gathered = read(with_memories, reader, level, around.cornerBlock(corner), side);
                    sum.add(one, weight * one.weight);
                }
            }
            return sum;
        }

        /// THE LIGHT ON A SURFACE at `place` that looks along `side`, as smooth as the points allow: the mean of the
        /// points around it that know anything, by how near they are. Between two levels it is the mean of both.
        pub inline fn gather(reader: Reader, place: Vec, side: u32) Gathered {
            var all: Gathered = .nothing;
            var share_left: f32 = 1.0;
            // How much the outermost level counts there.
            var outer_share: f32 = 0.0;
            const eye: Vec = reader.eye();
            const last_level: u32 = reader.firstLevel() + reader.levelCount();
            var level: u32 = reader.firstLevel();
            // (Left by `break`: with a second condition in the loop's head, one that is asked for again after the loop,
            // NVIDIA's compiler gets loops like this wrong.)
            while (level < last_level) : (level += 1) {
                if (share_left <= 0.004) {
                    break;
                }
                const before: Vec = vr.sideNormal(side) * splat(before_surface * _f32(spacingOf(level)));
                const around: Around = pointsAround(level, place + before, eye);
                outer_share = around.level_share;
                if (around.level_share > 0.0) {
                    const near: Gathered = sumOfPoints(false, reader, level, around, side);
                    if (near.weight > 0.0) {
                        const share: f32 = share_left * around.level_share;
                        all.add(near.mean(), share);
                        share_left -= share;
                    }
                }
            }
            // Where a point is missing inside the levels, the others stand in for it; at the end of the last level
            // the light fades into the far one.
            var out: Gathered = if (all.weight > 0.0) all.mean() else .nothing;
            if (share_left > 0.004) {
                out.far_share = min(share_left, 1.0 - outer_share);
            }
            return out;
        }

        /// THE LIGHT ON A THING THAT IS NO PART OF THE LAND, at a `place` on it that looks along `normal`, turned any
        /// way: a log in the grass, a tree that falls. Of the three sides that a normal lies between, each counts by
        /// the square of its part; together they are 1.
        ///
        /// Points know the light on the faces of the land around them, and in the open air there are none. So a level
        /// counts here by how many of its points know something. The next coarser one, whose points look farther
        /// around, stands in for the rest, and the light changes evenly wherever the thing moves. `far_share` is the
        /// part that none of them knows: straight above a plain there is no face that looks down.
        ///
        /// A tree that comes loose must not change its light in that moment. So the points are asked for a place
        /// before the surface, the same as on the land, and memories count (`memoryOf`).
        pub inline fn gatherTurned(reader: Reader, place: Vec, normal: Vec) Gathered {
            var all: Gathered = .nothing;
            const eye: Vec = reader.eye();
            const last_level: u32 = reader.firstLevel() + reader.levelCount();
            var axis: u32 = 0;
            while (axis < 3) : (axis += 1) {
                const along: f32 = if (axis == 0) normal[0] else (if (axis == 1) normal[1] else normal[2]);
                const side: u32 = 2 * axis + (if (along < 0.0) @as(u32, 1) else 0);
                var share_left: f32 = along * along;
                var level: u32 = reader.firstLevel();
                while (level < last_level) : (level += 1) {
                    if (share_left < 0.001) {
                        break;
                    }
                    const before: Vec = normal * splat(before_surface * _f32(spacingOf(level)));
                    const around: Around = pointsAround(level, place + before, eye);
                    if (around.level_share > 0.0) {
                        const near: Gathered = sumOfPoints(true, reader, level, around, side);
                        if (near.weight > 0.0) {
                            const knows: f32 = min(near.weight / enough_points, 1.0);
                            const share: f32 = share_left * around.level_share * knows;
                            all.add(near.mean(), share);
                            share_left -= share;
                        }
                    }
                }
            }
            var out: Gathered = if (all.weight > 0.0) all.mean() else .nothing;
            out.far_share = clamp01(1.0 - all.weight);
            return out;
        }

        /// The light on a surface from one point alone, the one before it, on the finest level where it knows anything:
        /// for what a ray meets, since its light is one of many that are added up.
        pub inline fn gatherNearest(reader: Reader, place: Vec, side: u32) Gathered {
            var near: Gathered = .nothing;
            var is_beyond: bool = true;
            const eye: Vec = reader.eye();
            const last_level: u32 = reader.firstLevel() + reader.levelCount();
            var level: u32 = reader.firstLevel();
            while (level < last_level and near.weight == 0.0) : (level += 1) {
                const before: Vec = vr.sideNormal(side) * splat(before_surface * _f32(spacingOf(level)));
                const block: Place = blockAt(level, place + before);
                if (isInWindow(block, firstBlock(level, eye))) {
                    is_beyond = false;
                    near = read(false, reader, level, block, side);
                }
            }
            near.far_share = if (is_beyond) 1.0 else 0.0;
            return near;
        }
    };
}
