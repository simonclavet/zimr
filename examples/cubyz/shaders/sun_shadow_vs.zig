//! examples/cubyz/shaders/sun_shadow_vs.zig - vertex-pulled directional sun/moon shadow VS.
//!
//! Expands 8-byte greedy `FaceData` quads identically to `chunk_opaque_vs.zig` and projects them
//! into the texel-snapped orthographic light frustum for `.rgba16_float` depth recording.

const zm = @import("zm");
const Vec = zm.Vec;
const Vec3 = zm.Vec3;
const _f32 = zm._f32;
const mulMatPoint = zm.mulMatPoint;
const vec3 = zm.vec3;
const vec4 = zm.vec4;
const shader_io = @import("sun_shadow_vs_io.zig");
const shader_externs = @import("sun_shadow_vs_externs");
const block_size = @import("block_size.zig");
const wind_sway = @import("wind_sway.zig");

pub const Io = shader_externs.IoT(shader_io.Ubo);
pub const Out = shader_externs.Out;

pub fn shaderMain(io_in: Io) Out {
    var out: Out = undefined;

    const vi: u32 = io_in.vertex_index();
    const chunk_slot: u32 = io_in.instance_index();

    const face_idx: u32 = vi / 6;
    const tri_vert: u32 = vi - face_idx * 6;

    const word0: u32 = io_in.faces(face_idx * 2);
    const word1: u32 = io_in.faces(face_idx * 2 + 1);
    const chunk_desc: Vec = io_in.chunks(chunk_slot);

    const lx: f32 = _f32(word0 & 31);
    const ly: f32 = _f32((word0 >> 5) & 31);
    const lz: f32 = _f32((word0 >> 10) & 31);
    const dir: u32 = (word0 >> 15) & 7;

    var corner_id: u32 = 0;
    if (tri_vert == 0 or tri_vert == 3) {
        corner_id = 0;
    } else if (tri_vert == 1) {
        corner_id = 1;
    } else if (tri_vert == 2 or tri_vert == 4) {
        corner_id = 2;
    } else {
        corner_id = 3;
    }

    const quad_w: f32 = _f32(((word1 >> 8) & 15) + 1);
    const quad_h: f32 = _f32(((word1 >> 12) & 15) + 1);
    const flags: u32 = (word1 >> 28) & 15;
    const raw_u: f32 = if (corner_id == 1 or corner_id == 2) 1.0 else 0.0;
    const raw_v: f32 = if (corner_id == 2 or corner_id == 3) 1.0 else 0.0;
    const cu: f32 = raw_u * quad_w;
    const cv: f32 = raw_v * quad_h;

    var ox: f32 = 0.0;
    var oy: f32 = 0.0;
    var oz: f32 = 0.0;

    if (dir == 0) {
        ox = cu;
        oy = cv;
        oz = 1.0;
    } else if (dir == 1) {
        ox = cu;
        oy = quad_h - cv;
        oz = 0.0;
    } else if (dir == 2) {
        ox = 1.0;
        oy = cu;
        oz = cv;
    } else if (dir == 3) {
        ox = 0.0;
        oy = quad_w - cu;
        oz = cv;
    } else if (dir == 4) {
        ox = quad_w - cu;
        oy = 1.0;
        oz = cv;
    } else {
        ox = cu;
        oy = 0.0;
        oz = cv;
    }

    const raw_pos: Vec3 = block_size.placeInMeters(chunk_desc, vec3(lx + ox, ly + oy, lz + oz));
    const world_pos: Vec3 = wind_sway.displace(
        raw_pos,
        io_in.u.wind_origin,
        io_in.u.wind_params,
        flags,
        chunk_desc[3],
    );
    const clip_pos: Vec = mulMatPoint(io_in.u.light_vp, world_pos);
    // What stands between the light and the map's box casts into the box too: it is drawn flat on the box's near side
    // instead of being cut off there. Its written depth stays the true one, in front of everything in the box.
    out.position = vec4(clip_pos[0], clip_pos[1], @max(clip_pos[2], 0.0), clip_pos[3]);
    out.light_depth = vec4(clip_pos[2], 0.0, 0.0, 0.0);
    return out;
}

comptime {
    _ = shader_externs.installSpirvEntry(shaderMain);
}
