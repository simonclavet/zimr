//! examples/cubyz/shaders/closed_seams.zig - no holes between the faces of the ground.
//!
//! Merged faces have different sizes, so a corner of one often lies in the middle of its neighbor's edge. The GPU
//! rounds every corner to a small part of a pixel, the two edges then run a little apart, and a pixel whose middle
//! falls between them shows what lies behind: dark dots that flash on a meadow while the eye moves. So every face
//! reaches a little beyond its own edges.

const zm = @import("zm");
const Vec = zm.Vec;
const Vec2 = zm.Vec2;
const Vec3 = zm.Vec3;
const clamp = zm.clamp;
const vec3 = zm.vec3;
const crisp_texels = @import("crisp_texels.zig");

/// How far a face reaches beyond each of its edges, in pixels. GPUs round a corner to 1/256 of a pixel.
pub const overlap_px: f32 = 1.0 / 64.0;

/// Where a face's corner is drawn: `corner`, moved outward within the face's plane until its edges lie `overlap_px`
/// farther out on the screen. Only the upper edge of a side stays: the top face reaches over it, and the dark bank of a
/// pond would stand out of the water there, a dot here and a dot there along the shore.
///
/// `offset` leads to the corner from the least corner of the face's first voxel, in voxels; `corner` and `eye` are in
/// metres. `normal` and `view_axis` are those of `crisp_texels.texelsPerPixel`, and a `view_axis` of w = 0 leaves the
/// corner where it is. A pixel far ahead spans many metres of flat ground, and the reach ends at a twentieth of the
/// distance.
pub fn cornerBeyondEdges(
    corner: Vec3,
    offset: Vec3,
    normal: Vec3,
    eye: Vec3,
    view_axis: Vec,
) Vec3 {
    const eye_ray: Vec3 = vec3(corner[0] - eye[0], corner[1] - eye[1], corner[2] - eye[2]);
    const depth: f32 = eye_ray[0] * view_axis[0] + eye_ray[1] * view_axis[1] + eye_ray[2] * view_axis[2];
    const farthest: f32 = @max(depth, 0.0) * 0.05;
    const texels: Vec2 = crisp_texels.texelsPerPixel(normal, eye_ray, view_axis);
    const first_reach: f32 = clamp(texels[0] * overlap_px / crisp_texels.texels_per_m, 0.0, farthest);
    const second_reach: f32 = clamp(texels[1] * overlap_px / crisp_texels.texels_per_m, 0.0, farthest);

    // The face's two axes, x or y first and y or z second, and at which end of each the corner lies.
    const looks_x: f32 = @abs(normal[0]);
    const looks_y: f32 = @abs(normal[1]);
    const looks_z: f32 = @abs(normal[2]);
    const at_first_end: bool = (looks_y + looks_z) * offset[0] + looks_x * offset[1] > 0.5;
    const at_second_end: bool = looks_z * offset[1] + (looks_x + looks_y) * offset[2] > 0.5;
    const along_first: f32 = if (at_first_end) first_reach else -first_reach;
    const along_second: f32 = if (at_second_end) looks_z * second_reach else -second_reach;
    return vec3(
        corner[0] + (looks_y + looks_z) * along_first,
        corner[1] + looks_x * along_first + looks_z * along_second,
        corner[2] + (looks_x + looks_y) * along_second,
    );
}
