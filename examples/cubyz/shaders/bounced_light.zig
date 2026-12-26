//! examples/cubyz/shaders/bounced_light.zig - the light that bounces, as the shaders of the picture read it.
//!
//! What the sun, the sky and the fires shine on shines back. How much of that light comes to a place from each side is
//! known at points in the air around the player; rays keep it up in every frame (`../bounced_light.zig`). A shader
//! reads the eight points around the face it colors (`src/gpu/forest_light_points.zig`).
//!
//! LIGHT AND BRIGHTNESS. The game multiplies the colors of its pictures, as the screen shows them, with a brightness,
//! and a screen shines with about the square of what it is given. Light adds up; brightness does not. So what comes
//! straight from the sun, from the points and from the fires is added as light, the square of a brightness, and the
//! root of the sum is the brightness that the colors are multiplied with.

const zm = @import("zm");
const Vec = zm.Vec;
const Vec3 = zm.Vec3;
const lerp = zm.lerp;
const max = zm.max;
const splat = zm.splat;
const sqrt = zm.sqrt;
const vec = zm.vec;
const vec2 = zm.vec2;
const vec3 = zm.vec3;
const vec4 = zm.vec4;
const light_points = @import("light_points");
const block_size = @import("block_size.zig");
const shadow_map = @import("shadow_map.zig");
const thing_shadow = @import("thing_shadow.zig");

const Gathered = light_points.Gathered;

/// A place on a face, and what comes to it that the points do not know.
pub const Face = struct {
    /// In meters from the floating origin.
    at: Vec3,
    /// Of the land's faces it lies along one of the axes.
    normal: Vec3,
    /// How far it is turned to the sun, or to the moon by night: 1 is right at it.
    facing: f32,
    /// How much the shadow map counts there: all near the eye, and nothing beyond it.
    map_share: f32,
    /// How much of the sun's light comes through by the map.
    map_light: f32,
    /// What the mesh knows of the corner it lies in: 1 in the open.
    corner_shade: f32,
    /// How bright the fires make it, straight.
    fire: Vec3,
    /// How bright the torches on the walls make it.
    torch: Vec3,
    /// How bright it is without all this: for what lies beyond the points.
    without: Vec3,
};

/// Which of its six sides a cube shows there: 0 looks along x, 1 against it, then y, then z.
fn sideOf(normal: Vec3) u32 {
    const along_x: bool = @abs(normal[0]) > 0.5;
    const along_y: bool = @abs(normal[1]) > 0.5;
    const axis: u32 = if (along_x) 0 else (if (along_y) 1 else 2);
    const is_against: bool = normal[0] + normal[1] + normal[2] < 0.0;
    return 2 * axis + (if (is_against) @as(u32, 1) else 0);
}

/// Reads the points through a shader's inputs. Its settings end with those of `ShaderSettings`
/// (`../bounced_light.zig`), and its buffers have `points` (`chunk_bounced_fs_io.zig`).
pub fn Reading(comptime Io: type) type {
    return struct {
        /// What the reading needs, and none of the shader's other inputs: a copy of the reader goes along with every
        /// word, and a phone's GPU may really make it.
        const Reader = struct {
            points: Io.PointsBuffer,
            /// w = how many levels there are.
            light_eye: Vec,
            first_level: u32,

            fn of(io_in: Io) Reader {
                return .{
                    .points = io_in.pointsBuffer(),
                    .light_eye = io_in.u.light_eye,
                    .first_level = @trunc(io_in.u.light_offset[3]),
                };
            }

            pub inline fn pointWord(reader: Reader, index: u32) u32 {
                return reader.points.at(index);
            }

            pub inline fn eye(reader: Reader) Vec {
                return reader.light_eye;
            }

            pub inline fn firstLevel(reader: Reader) u32 {
                return reader.first_level;
            }

            pub inline fn levelCount(reader: Reader) u32 {
                return @trunc(reader.light_eye[3]);
            }
        };

        const Points = light_points.Points(Reader);

        /// How much of the sun or the moon comes past the things that are no part of the land. `place` is where the
        /// land's shadow map has the point; `bias` moves it toward the light, as there.
        pub fn lightPastThings(io_in: Io, place: shadow_map.MapPlace, bias: f32) f32 {
            var light_through: f32 = 1.0;
            if (io_in.u.light_shown[1] > 0.5) {
                const near: shadow_map.MapPlace = thing_shadow.placeOf(place);
                const around: thing_shadow.Texels =
                    thing_shadow.texelsAround(near, io_in.u.sun_shadow_params[1]);
                const depths: Vec = vec4(
                    thing_shadow.unpackDepth(io_in.thing_shadowLevel(vec2(around.left, around.upper), 0.0)),
                    thing_shadow.unpackDepth(io_in.thing_shadowLevel(vec2(around.right, around.upper), 0.0)),
                    thing_shadow.unpackDepth(io_in.thing_shadowLevel(vec2(around.left, around.lower), 0.0)),
                    thing_shadow.unpackDepth(io_in.thing_shadowLevel(vec2(around.right, around.lower), 0.0)),
                );
                light_through = thing_shadow.lightThrough(near, around, depths, bias);
            }
            return light_through;
        }

        /// Where a place of the game lies for the light.
        fn placeOf(io_in: Io, at: Vec3) Vec {
            const offset: Vec = io_in.u.light_offset;
            return vec(
                at[0] * block_size.blocks_per_m + offset[0],
                at[1] * block_size.blocks_per_m + offset[1],
                at[2] * block_size.blocks_per_m + offset[2],
            );
        }

        /// One color's brightness: the root of the light, where the points know it.
        fn brightnessOf(
            light: f32,
            torch: f32,
            without: f32,
            known: f32,
        ) f32 {
            return sqrt(lerp(without * without, max(light, torch * torch), known));
        }

        /// HOW BRIGHT A FACE OF THE LAND IS, with all the light that comes to it.
        pub fn litLand(io_in: Io, face: Face) Vec3 {
            return litBy(io_in, face, Points.gather(.of(io_in), placeOf(io_in, face.at), sideOf(face.normal)));
        }

        /// The same for a face of something that is no part of the land, turned any way.
        pub fn litThing(io_in: Io, face: Face) Vec3 {
            const normal: Vec = vec(face.normal[0], face.normal[1], face.normal[2]);
            return litBy(io_in, face, Points.gatherTurned(.of(io_in), placeOf(io_in, face.at), normal));
        }

        /// With what the points near a face know.
        fn litBy(io_in: Io, face: Face, near: Gathered) Vec3 {
            // Where no point knows anything, the land is as bright as without this light.
            const known: f32 = if (near.weight > 0.0) (1.0 - near.far_share) * io_in.u.light_shown[0] else 0.0;
            const sun_share: f32 = lerp(near.sun_share, face.map_light, face.map_share);
            const sun: Vec = io_in.u.straight_light * splat(face.facing * sun_share);
            // The points lie a block apart and know most of what a corner takes away. The mesh's own shade of it is
            // one of brightness: taken from light, it counts half.
            const flicker: f32 = io_in.u.straight_light[3];
            const corner_weight: f32 = lerp(@as(f32, 0.62), @as(f32, 1.0), face.corner_shade);
            const bounced: Vec = (near.sky + near.fire * splat(flicker)) * splat(corner_weight);
            const all: Vec = sun + bounced;
            const fire: Vec3 = face.fire;
            return vec3(
                brightnessOf(all[0] + fire[0] * fire[0], face.torch[0], face.without[0], known),
                brightnessOf(all[1] + fire[1] * fire[1], face.torch[1], face.without[1], known),
                brightnessOf(all[2] + fire[2] * fire[2], face.torch[2], face.without[2], known),
            );
        }
    };
}
