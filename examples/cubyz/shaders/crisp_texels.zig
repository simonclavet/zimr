//! examples/cubyz/shaders/crisp_texels.zig - a block's 16x16 picture, square up close and calm far away.
//!
//! A sampler that takes the nearest texel draws sharp squares up close and sparkles far away. One that blends, over the
//! picture's smaller copies and along the slant of the ground, is calm far away and blurs the squares up close. The
//! shaders of the ground and the water use the blending one, and this file moves the place it reads: inside a texel to
//! its middle, so that it blends nothing, and over a texel's edge within one pixel, so that the edge is smooth.

const zm = @import("zm");
const Vec = zm.Vec;
const Vec2 = zm.Vec2;
const Vec3 = zm.Vec3;
const clamp = zm.clamp;
const floor = zm.floor;
const sqrt = zm.sqrt;
const vec2 = zm.vec2;
const vec3 = zm.vec3;
const block_size = @import("block_size.zig");

/// How many texels a block's picture has along one side.
pub const texels_per_block: f32 = 16.0;
/// How many of them lie side by side along a metre in full detail. Coarser land has fewer: there a voxel has one
/// picture, too.
pub const texels_per_m: f32 = block_size.blocks_per_m * texels_per_block;

fn dotOf(a: Vec3, b: Vec3) f32 {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

/// The length of `axis * depth - eye_ray * along`, component by component.
fn lengthAcrossView(axis: Vec3, depth: f32, eye_ray: Vec3, along: f32) f32 {
    const x: f32 = axis[0] * depth - eye_ray[0] * along;
    const y: f32 = axis[1] * depth - eye_ray[1] * along;
    const z: f32 = axis[2] * depth - eye_ray[2] * along;
    return sqrt(x * x + y * y + z * z);
}

/// How many texels one pixel spans along the picture's two axes, at a point of a block's face: the lengths of the
/// gradients of the picture's coordinates over the screen, worked out from the face's plane. It says too many for
/// coarser land, which therefore blends where it need not. `eye_ray` goes from the eye to the point, in metres;
/// `view_axis` is the unit vector the camera looks along and, in w, the size of a pixel one metre in front of it.
pub fn texelsPerPixel(normal: Vec3, eye_ray: Vec3, view_axis: Vec) Vec2 {
    // The picture lies along x and y on a block's top, along y and z on a side that looks along x, and along x and z
    // on one that looks along y, as `chunk_opaque_vs.zig` lays it.
    const looks_x: f32 = @abs(normal[0]);
    const looks_y: f32 = @abs(normal[1]);
    const looks_z: f32 = @abs(normal[2]);
    const first_axis: Vec3 = vec3(looks_y + looks_z, looks_x, 0.0);
    const second_axis: Vec3 = vec3(0.0, looks_z, looks_x + looks_y);

    const forward: Vec3 = vec3(view_axis[0], view_axis[1], view_axis[2]);
    const depth: f32 = dotOf(eye_ray, forward);
    const slant: f32 = @max(@abs(dotOf(normal, eye_ray)), 1.0e-4);
    const texels: f32 = texels_per_m * view_axis[3] * depth / slant;
    return vec2(
        texels * lengthAcrossView(second_axis, depth, eye_ray, dotOf(second_axis, forward)),
        texels * lengthAcrossView(first_axis, depth, eye_ray, dotOf(first_axis, forward)),
    );
}

/// Where to read along one axis, in texels, for a pixel at `position` that spans `texels_per_pixel`.
fn crispPosition(position: f32, texels_per_pixel: f32) f32 {
    const edge: f32 = floor(position + 0.5);
    const blend_width: f32 = clamp(texels_per_pixel, 1.0e-3, 1.0);
    return edge + clamp((position - edge) / blend_width, -0.5, 0.5);
}

/// Where a blending sampler has to read a block's picture for the point `uv` of a face, so that texels larger than a
/// pixel stay square. Where a pixel spans a texel or more, that is `uv` itself.
pub fn crispUv(uv: Vec2, texels_per_pixel: Vec2) Vec2 {
    return vec2(
        crispPosition(uv[0] * texels_per_block, texels_per_pixel[0]) / texels_per_block,
        crispPosition(uv[1] * texels_per_block, texels_per_pixel[1]) / texels_per_block,
    );
}
