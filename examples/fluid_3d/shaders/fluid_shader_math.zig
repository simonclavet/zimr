//! fluid_shader_math - shared geometry, quaternion, and packed 8-bit 3D voxel SDF helpers used by both `fluid_bg_fs`
//! and `fluid_drop_vs`. Constants are verified at comptime against `fluid_3d_kernels.zig` inside `fluid_3d.zig`.
const zm = @import("zm");
const _f32 = zm._f32;
const Vec = zm.Vec;
const Vec2 = zm.Vec2;
const clamp = zm.clamp;
const cross = zm.cross;
const length3 = zm.length3;
const lerp = zm.lerp;
const splat = zm.splat;

pub const raft_slot: u32 = (1 << 16) - 4;
pub const voxel_cols: u32 = 40;
pub const voxel_rows: u32 = 24;
pub const voxel_layers: u32 = 32;
pub const voxel_base_word: u32 = (1 << 16) + 1 + (1 << 16);
pub const voxel_max_dist: f32 = 4.0;
pub const raft_half: Vec = .{ 1.65, 0.38, 1.05, 0 };

/// First three components of `v`, zero in `w`.
pub fn only3(v: Vec) Vec {
    return .{ v[0], v[1], v[2], 0 };
}

/// Rotate 3D vector `v` by unit quaternion `orientation = (qx, qy, qz, qw)`.
pub fn quatRotate(orientation: Vec, v: Vec) Vec {
    const qv: Vec = only3(orientation);
    const t: Vec = cross(qv, v) * splat(2.0);
    return only3(v + t * splat(orientation[3]) + cross(qv, t));
}

/// Rotate 3D vector `v` by conjugate (inverse) of unit quaternion `orientation`.
pub fn quatInvRotate(orientation: Vec, v: Vec) Vec {
    return quatRotate(.{ -orientation[0], -orientation[1], -orientation[2], orientation[3] }, v);
}

/// Exact ray-AABB slab intersection: returns `(t_entry, t_exit)` along the ray. Misses when `t_entry > t_exit`.
pub fn rayBox(
    ray_origin: Vec,
    ray_dir: Vec,
    box_min: Vec,
    box_max: Vec,
) Vec2 {
    const inv_x: f32 = if (@abs(ray_dir[0]) > 1e-6) 1.0 / ray_dir[0] else 1e6;
    const inv_y: f32 = if (@abs(ray_dir[1]) > 1e-6) 1.0 / ray_dir[1] else 1e6;
    const inv_z: f32 = if (@abs(ray_dir[2]) > 1e-6) 1.0 / ray_dir[2] else 1e6;
    const t0x: f32 = (box_min[0] - ray_origin[0]) * inv_x;
    const t1x: f32 = (box_max[0] - ray_origin[0]) * inv_x;
    const t0y: f32 = (box_min[1] - ray_origin[1]) * inv_y;
    const t1y: f32 = (box_max[1] - ray_origin[1]) * inv_y;
    const t0z: f32 = (box_min[2] - ray_origin[2]) * inv_z;
    const t1z: f32 = (box_max[2] - ray_origin[2]) * inv_z;
    const t_near: f32 = @max(@max(@min(t0x, t1x), @min(t0y, t1y)), @min(t0z, t1z));
    const t_far: f32 = @min(@min(@max(t0x, t1x), @max(t0y, t1y)), @max(t0z, t1z));
    return .{ t_near, t_far };
}

/// Unpack one signed voxel distance (in voxel units) from `io_in.places(word)`.
pub fn readVoxel(
    io_in: anytype,
    cx: u32,
    cy: u32,
    cz: u32,
) f32 {
    const flat: u32 = (cz * voxel_rows + cy) * voxel_cols + cx;
    const word: u32 = io_in.places(voxel_base_word + (flat >> 2));
    const shift: u5 = @truncate((flat & 3) * 8);
    const byte_val: u32 = (word >> shift) & 0xff;
    return (_f32(byte_val) - 128.0) * (voxel_max_dist / 127.0);
}

/// Fast single-voxel lookup of world signed distance (1 buffer read, ideal for coarse sphere-trace leaps).
pub fn readVoxelWorld(
    io_in: anytype,
    world_pos: Vec,
    origin: Vec,
    voxel_size: f32,
) f32 {
    const gx: f32 = (world_pos[0] - origin[0]) / voxel_size - 0.5;
    const gy: f32 = (world_pos[1] - origin[1]) / voxel_size - 0.5;
    const gz: f32 = (world_pos[2] - origin[2]) / voxel_size - 0.5;
    const cx: u32 = @round(clamp(gx, 0.0, _f32(voxel_cols - 1)));
    const cy: u32 = @round(clamp(gy, 0.0, _f32(voxel_rows - 1)));
    const cz: u32 = @round(clamp(gz, 0.0, _f32(voxel_layers - 1)));
    return readVoxel(io_in, cx, cy, cz) * voxel_size;
}

/// Trilinear voxel SDF sample returning `(nx, ny, nz, world_distance)`.
pub fn sampleVoxelWorld(
    io_in: anytype,
    world_pos: Vec,
    origin: Vec,
    voxel_size: f32,
) Vec {
    const fx: f32 = clamp((world_pos[0] - origin[0]) / voxel_size - 0.5, 0.0, _f32(voxel_cols) - 1.001);
    const fy: f32 = clamp((world_pos[1] - origin[1]) / voxel_size - 0.5, 0.0, _f32(voxel_rows) - 1.001);
    const fz: f32 = clamp((world_pos[2] - origin[2]) / voxel_size - 0.5, 0.0, _f32(voxel_layers) - 1.001);
    const x0: u32 = @floor(fx);
    const y0: u32 = @floor(fy);
    const z0: u32 = @floor(fz);
    const x1: u32 = @min(x0 + 1, voxel_cols - 1);
    const y1: u32 = @min(y0 + 1, voxel_rows - 1);
    const z1: u32 = @min(z0 + 1, voxel_layers - 1);
    const tx: f32 = fx - _f32(x0);
    const ty: f32 = fy - _f32(y0);
    const tz: f32 = fz - _f32(z0);

    const d000: f32 = readVoxel(io_in, x0, y0, z0);
    const d100: f32 = readVoxel(io_in, x1, y0, z0);
    const d010: f32 = readVoxel(io_in, x0, y1, z0);
    const d110: f32 = readVoxel(io_in, x1, y1, z0);
    const d001: f32 = readVoxel(io_in, x0, y0, z1);
    const d101: f32 = readVoxel(io_in, x1, y0, z1);
    const d011: f32 = readVoxel(io_in, x0, y1, z1);
    const d111: f32 = readVoxel(io_in, x1, y1, z1);

    const dx00: f32 = lerp(d000, d100, tx);
    const dx10: f32 = lerp(d010, d110, tx);
    const dx01: f32 = lerp(d001, d101, tx);
    const dx11: f32 = lerp(d011, d111, tx);
    const dxy0: f32 = lerp(dx00, dx10, ty);
    const dxy1: f32 = lerp(dx01, dx11, ty);
    const dist: f32 = lerp(dxy0, dxy1, tz) * voxel_size;

    const gx: f32 = lerp(lerp(d100 - d000, d110 - d010, ty), lerp(d101 - d001, d111 - d011, ty), tz);
    const gy: f32 = lerp(dx10 - dx00, dx11 - dx01, tz);
    const gz: f32 = dxy1 - dxy0;
    const grad: Vec = .{ gx, gy, gz, 0 };
    const grad_len: f32 = length3(grad);
    const normal: Vec = if (grad_len > 1e-5) grad * splat(1.0 / grad_len) else Vec{ 0, 1, 0, 0 };
    return .{ normal[0], normal[1], normal[2], dist };
}

/// Outward normal on the face of an axis-aligned box `[box_min, box_max]` at surface point `p`.
pub fn boxFaceNormal(p: Vec, box_min: Vec, box_max: Vec) Vec {
    const center: Vec = (box_min + box_max) * splat(0.5);
    const half: Vec = @max((box_max - box_min) * splat(0.5), splat(1e-4));
    const q: Vec = (p - center) / half;
    const ax: f32 = @abs(q[0]);
    const ay: f32 = @abs(q[1]);
    const az: f32 = @abs(q[2]);
    if (ax >= ay and ax >= az) {
        return .{ if (q[0] >= 0) 1.0 else -1.0, 0, 0, 0 };
    }
    if (ay >= az) {
        return .{ 0, if (q[1] >= 0) 1.0 else -1.0, 0, 0 };
    }
    return .{ 0, 0, if (q[2] >= 0) 1.0 else -1.0, 0 };
}

/// Exact ray hit against an oriented box centered at `center` with half-extents `half` in local space.
/// Returns hit distance `t` (> 0) or `-1` on miss.
pub fn rayLocalBox(ray_origin: Vec, ray_dir: Vec, center: Vec, half: Vec) f32 {
    const hit: Vec2 = rayBox(ray_origin, ray_dir, center - half, center + half);
    const misses: bool = hit[0] > hit[1] or hit[1] < 0.0;
    if (misses) {
        return -1.0;
    }
    return if (hit[0] > 0.0) hit[0] else hit[1];
}

/// Exact ray intersection against an X-aligned capped cylinder (one wooden log of the raft).
/// Returns hit distance `t` (> 0) or `-1` on miss; normal is computed via `logNormal`.
pub fn rayLogX(
    ray_origin: Vec,
    ray_dir: Vec,
    half_len: f32,
    center_y: f32,
    center_z: f32,
    radius: f32,
) f32 {
    const oy: f32 = ray_origin[1] - center_y;
    const oz: f32 = ray_origin[2] - center_z;
    const dy: f32 = ray_dir[1];
    const dz: f32 = ray_dir[2];
    const a: f32 = dy * dy + dz * dz;
    const b: f32 = oy * dy + oz * dz;
    const c: f32 = oy * oy + oz * oz - radius * radius;
    var best_t: f32 = 1e9;
    if (a > 1e-7) {
        const disc: f32 = b * b - a * c;
        if (disc >= 0.0) {
            const root: f32 = @sqrt(disc);
            const t0: f32 = (-b - root) / a;
            if (t0 > 0.0) {
                const hx: f32 = ray_origin[0] + ray_dir[0] * t0;
                if (@abs(hx) <= half_len) {
                    best_t = t0;
                }
            }
        }
    }
    // Check flat circular end caps at x = +/- half_len.
    if (@abs(ray_dir[0]) > 1e-6) {
        const cap_x: f32 = if (ray_dir[0] > 0.0) -half_len else half_len;
        const t_cap: f32 = (cap_x - ray_origin[0]) / ray_dir[0];
        if (t_cap > 0.0 and t_cap < best_t) {
            const hy: f32 = oy + dy * t_cap;
            const hz: f32 = oz + dz * t_cap;
            if (hy * hy + hz * hz <= radius * radius) {
                best_t = t_cap;
            }
        }
    }
    return if (best_t < 1e8) best_t else -1.0;
}

/// Outward normal on an X-aligned capped log at local hit point `p`.
pub fn logNormalX(p: Vec, half_len: f32, center_y: f32, center_z: f32) Vec {
    if (@abs(p[0]) >= half_len - 0.015) {
        return .{ if (p[0] >= 0.0) 1.0 else -1.0, 0, 0, 0 };
    }
    const ny: f32 = p[1] - center_y;
    const nz: f32 = p[2] - center_z;
    const len: f32 = @max(@sqrt(ny * ny + nz * nz), 1e-5);
    return .{ 0, ny / len, nz / len, 0 };
}

/// Quick ray vs raft hull + superstructure occlusion test in world space (used in `fluid_drop_vs`).
pub fn rayHitsRaftBefore(
    ray_origin: Vec,
    ray_dir: Vec,
    max_t: f32,
    raft_pos: Vec,
    raft_quat: Vec,
) bool {
    const local_o: Vec = quatInvRotate(raft_quat, ray_origin - raft_pos);
    const local_d: Vec = quatInvRotate(raft_quat, ray_dir);
    // Hull logs + crossbeams.
    const hull_min: Vec = .{ -raft_half[0] * 0.98, -raft_half[1] * 0.85, -raft_half[2] * 0.96, 0 };
    const hull_max: Vec = .{ raft_half[0] * 0.98, raft_half[1] * 1.05, raft_half[2] * 0.96, 0 };
    const hull_hit: Vec2 = rayBox(local_o, local_d, hull_min, hull_max);
    if (hull_hit[0] <= hull_hit[1] and hull_hit[1] > 0.0 and hull_hit[0] < max_t) {
        return true;
    }
    // Expedition crate on deck.
    const crate_hit: Vec2 = rayBox(local_o, local_d, .{ -0.84, 0.22, -0.52, 0 }, .{ 0.04, 0.70, 0.52, 0 });
    if (crate_hit[0] <= crate_hit[1] and crate_hit[1] > 0.0 and crate_hit[0] < max_t) {
        return true;
    }
    // Bow mast + fluttering pennant.
    const flag_hit: Vec2 = rayBox(local_o, local_d, .{ -0.05, 0.24, -0.18, 0 }, .{ 1.04, 1.82, 0.18, 0 });
    return flag_hit[0] <= flag_hit[1] and flag_hit[1] > 0.0 and flag_hit[0] < max_t;
}
