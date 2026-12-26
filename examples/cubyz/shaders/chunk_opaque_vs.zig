//! examples/cubyz/shaders/chunk_opaque_vs.zig - vertex-pulled voxel face unpacker (pure Zig).
//!
//! Expands one 8-byte `FaceData` (`2 x u32`) into 6 vertices (2 strictly CCW triangles) using
//! `vertex_index` and `instance_index`, with anisotropy-free AO diagonal flipping so interior
//! voxel corners shade symmetrically without diagonal creases.

const zm = @import("zm");
const Vec = zm.Vec;
const Vec3 = zm.Vec3;
const _f32 = zm._f32;
const mulMatPoint = zm.mulMatPoint;
const vec3 = zm.vec3;
const vec4 = zm.vec4;
const shader_io = @import("chunk_opaque_vs_io.zig");
const shader_externs = @import("chunk_opaque_vs_externs");
const block_size = @import("block_size.zig");
const closed_seams = @import("closed_seams.zig");
const wind_sway = @import("wind_sway.zig");

pub const Io = shader_externs.IoT(shader_io.Ubo);
pub const Out = shader_externs.Out;

/// How much deeper than its place the skirt of a coarse face is drawn: 16 steps of a 24-bit depth buffer.
const skirt_depth: f32 = 16.0 / 16_777_216.0;
/// `turned_picture_flag` of `meshing.zig`.
const turned_picture_flag: u32 = 4;

fn aoFactor(level: u32) f32 {
    if (level == 0) {
        return 1.00;
    }
    if (level == 1) {
        return 0.80;
    }
    if (level == 2) {
        return 0.61;
    }
    return 0.42;
}

pub fn shaderMain(io_in: Io) Out {
    var out: Out = undefined;

    const vi: u32 = io_in.vertex_index();
    const chunk_slot: u32 = io_in.instance_index();

    const face_idx: u32 = vi / 6;
    const tri_vert: u32 = vi - face_idx * 6;

    const word0: u32 = io_in.faces(face_idx * 2);
    const word1: u32 = io_in.faces(face_idx * 2 + 1);
    const chunk_desc: Vec = io_in.chunks(chunk_slot);

    // Unpack local voxel position (0..31) and face direction (0..5: +Z,-Z,+X,-X,+Y,-Y).
    const lx: f32 = _f32(word0 & 31);
    const ly: f32 = _f32((word0 >> 5) & 31);
    const lz: f32 = _f32((word0 >> 10) & 31);
    const dir: u32 = (word0 >> 15) & 7;

    // Unpack 4 x 2-bit corner AO levels (0 = open, 3 = fully occluded corner).
    const ao0: u32 = (word0 >> 18) & 3;
    const ao1: u32 = (word0 >> 20) & 3;
    const ao2: u32 = (word0 >> 22) & 3;
    const ao3: u32 = (word0 >> 24) & 3;

    // Anisotropy-free quad diagonal flip: split along the brighter diagonal while preserving CCW.
    // Default triangles: (0, 1, 2) and (0, 2, 3). Flipped triangles: (1, 2, 3) and (1, 3, 0).
    const flip_diag: bool = (ao0 + ao2) > (ao1 + ao3);
    var corner_id: u32 = 0;
    if (flip_diag) {
        if (tri_vert == 0 or tri_vert == 3) {
            corner_id = 1;
        } else if (tri_vert == 1) {
            corner_id = 2;
        } else if (tri_vert == 2 or tri_vert == 4) {
            corner_id = 3;
        } else {
            corner_id = 0;
        }
    } else {
        if (tri_vert == 0 or tri_vert == 3) {
            corner_id = 0;
        } else if (tri_vert == 1) {
            corner_id = 1;
        } else if (tri_vert == 2 or tri_vert == 4) {
            corner_id = 2;
        } else {
            corner_id = 3;
        }
    }

    // Unpack texture layer (8-bit) and greedy quad dimensions (1..16 voxels along face U and V).
    const tex_layer: f32 = _f32(word1 & 0xFF);
    const quad_w: f32 = _f32(((word1 >> 8) & 15) + 1);
    const quad_h: f32 = _f32(((word1 >> 12) & 15) + 1);

    // Corner UV coordinates matching `meshing.faceBasis`:
    //   0 = (0, 0), 1 = (1, 0), 2 = (1, 1), 3 = (0, 1), scaled by greedy quad dimensions.
    const raw_u: f32 = if (corner_id == 1 or corner_id == 2) 1.0 else 0.0;
    const raw_v: f32 = if (corner_id == 2 or corner_id == 3) 1.0 else 0.0;
    const cu: f32 = raw_u * quad_w;
    const cv: f32 = raw_v * quad_h;

    var corner_ao: u32 = ao0;
    if (corner_id == 1) {
        corner_ao = ao1;
    } else if (corner_id == 2) {
        corner_ao = ao2;
    } else if (corner_id == 3) {
        corner_ao = ao3;
    }

    // Compute exact face corner offset and outward normal matching `meshing.faceBasis` (`u x v = n`).
    // Using `quad_h - cv` / `quad_w - cu` on reversed axes keeps anchor `(lx, ly, lz)` at the
    // minimum corner of every merged `[w x h]` rectangle while preserving strictly CCW winding.
    var ox: f32 = 0.0;
    var oy: f32 = 0.0;
    var oz: f32 = 0.0;
    var nx: f32 = 0.0;
    var ny: f32 = 0.0;
    var nz: f32 = 0.0;

    if (dir == 0) {
        // +Z (up): base (0,0,1), u=(+1,0,0), v=(0,+1,0)
        ox = cu;
        oy = cv;
        oz = 1.0;
        nz = 1.0;
    } else if (dir == 1) {
        // -Z (down): base (0,h,0), u=(+1,0,0), v=(0,-1,0)
        ox = cu;
        oy = quad_h - cv;
        oz = 0.0;
        nz = -1.0;
    } else if (dir == 2) {
        // +X: base (1,0,0), u=(0,+1,0), v=(0,0,+1)
        ox = 1.0;
        oy = cu;
        oz = cv;
        nx = 1.0;
    } else if (dir == 3) {
        // -X: base (0,w,0), u=(0,-1,0), v=(0,0,+1)
        ox = 0.0;
        oy = quad_w - cu;
        oz = cv;
        nx = -1.0;
    } else if (dir == 4) {
        // +Y: base (w,1,0), u=(-1,0,0), v=(0,0,+1)
        ox = quad_w - cu;
        oy = 1.0;
        oz = cv;
        ny = 1.0;
    } else {
        // -Y: base (0,0,0), u=(+1,0,0), v=(0,0,+1)
        ox = cu;
        oy = 0.0;
        oz = cv;
        ny = -1.0;
    }

    // Unpack lighting, tint kind, and animation flags (`wind_sway_flag` = bit 3).
    const sky_light: f32 = _f32((word0 >> 26) & 15) / 15.0;
    const tint_kind: f32 = _f32((word0 >> 30) & 3);
    const bl_r: f32 = _f32((word1 >> 16) & 15) / 15.0;
    const bl_g: f32 = _f32((word1 >> 20) & 15) / 15.0;
    const bl_b: f32 = _f32((word1 >> 24) & 15) / 15.0;
    const flags: u32 = (word1 >> 28) & 15;

    // Extend the bottom edge of coarse-LOD side faces down by 0.25 voxel to seal 1-pixel ring seams.
    const skirt_drop: f32 = if (chunk_desc[3] >= 2.0 and dir >= 2 and raw_v < 0.5) 0.25 else 0.0;
    const raw_corner: Vec3 = block_size.placeInMeters(chunk_desc, vec3(lx + ox, ly + oy, lz + oz - skirt_drop));
    const corner: Vec3 = wind_sway.displace(
        raw_corner,
        io_in.u.wind_origin,
        io_in.u.wind_params,
        flags,
        chunk_desc[3],
    );
    const world_pos: Vec3 = closed_seams.cornerBeyondEdges(
        corner,
        vec3(ox, oy, oz),
        vec3(nx, ny, nz),
        vec3(io_in.u.camera_pos[0], io_in.u.camera_pos[1], io_in.u.camera_pos[2]),
        io_in.u.view_axis,
    );

    out.position = mulMatPoint(io_in.u.view_proj, world_pos);
    // The skirt lies in the plane of the face below it. At the same depth the two took turns from pixel to pixel, and
    // far cliffs boiled along their seams: a little deeper, the skirt shows only where nothing else is.
    if (skirt_drop > 0.0) {
        out.position[2] += out.position[3] * skirt_depth;
    }
    // Flip V on side faces so row 0 of the 16x16 texture (grass lip) sits at the top edge (+Z).
    // Hardware `.repeat` tiles textures across greedy quads seamlessly.
    // The bark of a log that lies runs along the log: there the picture is turned by a quarter.
    const is_turned: bool = (flags & turned_picture_flag) != 0;
    const along_u: f32 = if (is_turned) quad_h - cv else cu;
    const along_v: f32 = if (is_turned) cu else quad_h - cv;
    out.uv_layer_tint = vec4(along_u, along_v, tex_layer, tint_kind);
    out.world_pos_ao = vec4(corner[0], corner[1], corner[2], aoFactor(corner_ao));
    out.normal_sky = vec4(nx, ny, nz, sky_light);
    // Strip vertex-only `wind_sway_flag` (bit 3) so fragment flags stay in `0..7` (`1=caustic, 2=torch, 4=turned`).
    const frag_flags: u32 = flags & 7;
    out.block_light_anim = vec4(bl_r, bl_g, bl_b, _f32(frag_flags));
    return out;
}

comptime {
    _ = shader_externs.installSpirvEntry(shaderMain);
}
