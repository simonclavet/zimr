//! examples/cubyz/shaders/hiker_capsule_vs.zig - zero-VBO instanced smooth 3D rounded capsule VS.
//!
//! Generates a 16-slice smooth capsule (3 latitude rings per hemisphere + 1 cylinder band = 112 quads
//! = 672 vertices per instance) directly from `vertex_index` and the `(from, radius)` / `(to, 0)` SSBO
//! pairs. Adjacent body parts share joint endpoints so their hemisphere caps fuse seamlessly into one
//! continuous silhouette mask with zero interior joint gaps.

const zm = @import("zm");
const Vec = zm.Vec;
const Vec3 = zm.Vec3;
const _f32 = zm._f32;
const _i32 = zm._i32;
const cosRad = zm.cosRad;
const mulMatPoint = zm.mulMatPoint;
const pi = zm.pi;
const sinRad = zm.sinRad;
const sqrt = zm.sqrt;
const vec3 = zm.vec3;
const shader_io = @import("hiker_capsule_vs_io.zig");
const shader_externs = @import("hiker_capsule_vs_externs");

pub const Io = shader_externs.IoT(shader_io.Ubo);
pub const Out = shader_externs.Out;

/// Circumference divisions around each capsule (16 slices -> 22.5 deg steps, smooth even 0.5 m from eye).
const capsule_slices: u32 = 16;
/// Latitude rings per hemisphere cap (3 rings -> 30 deg steps from pole to equator).
const cap_rings: u32 = 3;
/// Total latitude bands per capsule (3 south cap + 1 cylinder + 3 north cap = 7 bands, 672 vertices).
const total_bands: u32 = cap_rings * 2 + 1;
/// Minimum squared axis length below which a segment collapses cleanly to a sphere centered at `from`.
const min_axis_len_sq: f32 = 1.0e-8;
/// Axis Z threshold for picking a non-parallel reference vector when building the tangent frame.
const ref_axis_z_limit: f32 = 0.9;

pub fn shaderMain(io_in: Io) Out {
    var out: Out = undefined;

    const vi: u32 = io_in.vertex_index();
    const inst: u32 = io_in.instance_index();
    const base: u32 = inst * 2;

    const from_rad: Vec = io_in.capsules(base + 0);
    const to_pad: Vec = io_in.capsules(base + 1);
    const from_pos: Vec3 = vec3(from_rad[0], from_rad[1], from_rad[2]);
    const to_pos: Vec3 = vec3(to_pad[0], to_pad[1], to_pad[2]);
    const radius: f32 = from_rad[3];

    const quad_idx: u32 = vi / 6;
    const tri_vert: u32 = vi - quad_idx * 6;
    const band: u32 = quad_idx / capsule_slices;
    const slice: u32 = quad_idx - band * capsule_slices;

    var du: u32 = 0;
    var dv: u32 = 0;
    if (tri_vert == 1) {
        du = 1;
    } else if (tri_vert == 2 or tri_vert == 4) {
        du = 1;
        dv = 1;
    } else if (tri_vert == 5) {
        dv = 1;
    }

    const ring: u32 = band + dv;
    const s_next: u32 = slice + du;
    const s_wrapped: u32 = if (s_next >= capsule_slices) 0 else s_next;

    const delta: Vec3 = vec3(to_pos[0] - from_pos[0], to_pos[1] - from_pos[1], to_pos[2] - from_pos[2]);
    const len_sq: f32 = delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2];
    var axis: Vec3 = vec3(0.0, 0.0, 1.0);
    if (len_sq > min_axis_len_sq) {
        const inv_len: f32 = 1.0 / sqrt(len_sq);
        axis = vec3(delta[0] * inv_len, delta[1] * inv_len, delta[2] * inv_len);
    }

    const ref_v: Vec3 = if (@abs(axis[2]) < ref_axis_z_limit) vec3(0.0, 0.0, 1.0) else vec3(1.0, 0.0, 0.0);
    const tx_raw: f32 = ref_v[1] * axis[2] - ref_v[2] * axis[1];
    const ty_raw: f32 = ref_v[2] * axis[0] - ref_v[0] * axis[2];
    const tz_raw: f32 = ref_v[0] * axis[1] - ref_v[1] * axis[0];
    const inv_t: f32 = 1.0 / sqrt(tx_raw * tx_raw + ty_raw * ty_raw + tz_raw * tz_raw);
    const tangent: Vec3 = vec3(tx_raw * inv_t, ty_raw * inv_t, tz_raw * inv_t);
    const bitangent: Vec3 = vec3(
        axis[1] * tangent[2] - axis[2] * tangent[1],
        axis[2] * tangent[0] - axis[0] * tangent[2],
        axis[0] * tangent[1] - axis[1] * tangent[0],
    );

    // Rings 0..cap_rings form the south hemisphere at `from`; rings cap_rings+1..total_bands form the north
    // hemisphere at `to`. Band `cap_rings` bridges the two equators to form the cylinder wall automatically.
    const clamped_ring: u32 = if (ring > total_bands) total_bands else ring;
    const is_north: bool = clamped_ring > cap_rings;
    const cap_step: i32 = if (is_north)
        _i32(clamped_ring) - _i32(cap_rings + 1)
    else
        _i32(clamped_ring) - _i32(cap_rings);
    const elev: f32 = _f32(cap_step) * (pi * 0.5 / _f32(cap_rings));
    const axial_off: f32 = sinRad(elev) * radius;
    const radial_r: f32 = cosRad(elev) * radius;

    const theta: f32 = _f32(s_wrapped) * (2.0 * pi / _f32(capsule_slices));
    const ct: f32 = cosRad(theta) * radial_r;
    const st: f32 = sinRad(theta) * radial_r;
    const anchor: Vec3 = if (is_north) to_pos else from_pos;

    const world_pos: Vec3 = vec3(
        anchor[0] + axis[0] * axial_off + tangent[0] * ct + bitangent[0] * st,
        anchor[1] + axis[1] * axial_off + tangent[1] * ct + bitangent[1] * st,
        anchor[2] + axis[2] * axial_off + tangent[2] * ct + bitangent[2] * st,
    );

    out.position = mulMatPoint(io_in.u.view_proj, world_pos);
    return out;
}

comptime {
    _ = shader_externs.installSpirvEntry(shaderMain);
}
