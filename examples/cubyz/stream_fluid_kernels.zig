//! examples/cubyz/stream_fluid_kernels.zig - Lean Z-up 3D Clavet double-density fluid compute kernels for
//! Outfirst Trails waterfalls and rocky streams (GPU & CPU twin from one Zig source via `src/kompute.zig`).
//!
//! Coordinate convention: native OFT Z-up meters relative to the sliding integer box anchor `anchor_m: [3]i32`
//! (`x in [0, 24]`, `y in [0, 24]`, `z in [0, 16]`), so `f32` precision stays sub-millimeter at any distance from
//! the world origin.
//!
//! One physics substep (8 kernels, `workgroup = 256`):
//!   predict       shift-box translation, Z-down gravity, subtle slope assist, upstream emitter recycling
//!   countCells, sumCells, placeInCells, gather
//!                 deterministic 3D spatial counting sort via `k.room_grid` + `k.group.exclusivePrefixSum`
//!   density       3D quadratic density, cubic near-density, smoothed outward surface normal `(nx, ny, nz, skin)`
//!   pressure      Clavet double density relaxation, 3D `k.voxel_field` terrain SDF collision (including live
//!                 player-built dams/trenches), up to 4 dynamic `WaterObstacle` capsules (player + top 3 floating
//!                 logs or future canoe hull), and whitewater foam generation
//!   viscosity     Clavet Algorithm 5 linear + quadratic pairwise damping on post-pressure velocities (race-free)
//!
//! Once per frame (3 kernels, zero extra storage buffers):
//!   countSlices, sumSlices, placeInSlices
//!                 1D back-to-front depth sort via `k.slices` reusing `.counts` and `.places`
//!
//! All 8 storage buffers stay strictly inside WebGPU's guaranteed 8-buffer ceiling (~1.09 MiB total VRAM).
//! Part of the Cubyz example, licensed under GNU GPLv3 (see `examples/cubyz/LICENSE`).

const k = @import("kompute");
const zm = @import("zm");
const Vec = zm.Vec;
const _f32 = zm._f32;
const clamp = zm.clamp;
const clamp01 = zm.clamp01;
const dot3 = zm.dot3;
const hash32 = zm.hash32;
const length3 = zm.length3;
const lerp = zm.lerp;
const splat = zm.splat;

/// Fixed GPU buffer capacity (tweakable active counts 1k / 2k / 4k / 8k switch with zero reallocation).
pub const most_particles: u32 = 1 << 13; // 8,192
/// Maximum 3D spatial hash cells (fits `35 x 35 x 23 = 28,175` at 0.70 m reach for Rich 8k tier).
pub const most_cells: u32 = 1 << 15; // 32,768
/// Back-to-front depth-sort slice buckets (reuses `.counts` and `.places`).
pub const slice_count: u32 = 1 << 10; // 1,024

/// Coarse 3D voxel SDF dimensions: `36 x 36 x 24` at `2/3 m` (2x2x2 OFT blocks) = `24 x 24 x 16 m` active box.
pub const voxel_dims: k.voxel_field.Dims = .{ .columns = 36, .rows = 36, .layers = 24 };
/// Number of `u32` words storing the packed 8-bit SDF (`7,776` words = `30.375 KiB`).
pub const voxel_words: u32 = k.voxel_field.wordCount(voxel_dims);
/// Starting word offset of the packed voxel SDF inside `Buffers.places`.
pub const voxel_base_word: u32 = k.room_grid.placesLength(most_cells, most_particles);
/// Quantization half-range of the packed voxel SDF in voxel units (`4 * 0.667 m = 2.67 m`).
pub const voxel_max_dist: f32 = 4.0;
/// Starting index of depth-sorted particle slots inside `Buffers.places`.
pub const first_drawn: u32 = k.slices.firstDrawn(most_cells);

/// Nominal active sliding box dimensions in meters (`X`, `Y`, `Z` up).
pub const box_size_x_m: f32 = 24.0;
pub const box_size_y_m: f32 = 24.0;
pub const box_size_z_m: f32 = 16.0;
/// Exact size of one SDF voxel in meters (2 full-detail OFT blocks).
pub const sdf_voxel_m: f32 = 2.0 / 3.0;

pub const config: k.Config = .{ .max = most_particles, .workgroup = 256 };

/// Eight storage buffers matching WebGPU's guaranteed per-stage floor (~1.09 MiB total).
pub const Buffers = struct {
    /// Particle position in box-anchor-relative Z-up meters `(x, y, z)` and whitewater foam intensity `(w)`.
    position: [most_particles]Vec,
    /// Particle velocity in meters/substep `(vx, vy, vz)` and smoothed speed `(w)`.
    velocity: [most_particles]Vec,
    /// Dual-use: predicted position before `gather`, then smoothed outward surface normal `(nx, ny, nz, skin)`.
    ahead: [most_particles]Vec,
    /// Predicted position in deterministic cell order `(x, y, z, foam)`.
    sorted: [most_particles]Vec,
    /// Previous position in cell order before `pressure`; raw post-pressure velocity before `viscosity`.
    before: [most_particles]Vec,
    /// `(rho, rho_near, neighbour_count, surface_exposure)` written by `density`.
    density: [most_particles]Vec,
    /// Atomic per-cell / per-slice counts; always returned to zero after `placeInCells` and `placeInSlices`.
    counts: [most_cells]u32,
    /// Prefix sums `[0..most_cells]`, sorted particle slots `[most_cells + 1 .. voxel_base_word]`, and
    /// packed 8-bit 3D voxel SDF `[voxel_base_word ..]`.
    places: [voxel_base_word + voxel_words]u32,
};

/// Scalar-only uniform parameters padded to a strict multiple of 16 bytes for WebGPU + Vulkan std140.
pub const Params = extern struct {
    count: u32 = 0,
    columns: u32 = 24,
    rows: u32 = 24,
    layers: u32 = 16,

    box_x: f32 = box_size_x_m,
    box_y: f32 = box_size_y_m,
    box_z: f32 = box_size_z_m,
    voxel_size: f32 = sdf_voxel_m,

    cell_x: f32 = 0.85,
    cell_y: f32 = 0.85,
    cell_z: f32 = 0.85,
    reach_m: f32 = 0.85,

    /// Box-anchor shift applied on the first substep after `anchor_m` slides (`new_anchor - old_anchor`), in meters.
    shift_x: f32 = 0.0,
    shift_y: f32 = 0.0,
    shift_z: f32 = 0.0,
    step_index: u32 = 0,

    /// Z-down gravity per substep^2 (`gravity_z < 0`), downstream gentle assist, and lake cutoff Z (anchor-local).
    gravity_z: f32 = -0.0024,
    flow_x: f32 = 0.0,
    flow_y: f32 = 0.0,
    lake_cutoff_z: f32 = -100.0,

    rest_density: f32 = 5.6,
    far_stiffness: f32 = 0.00014,
    near_stiffness: f32 = 0.00038,
    cohesion: f32 = 0.28,

    linear_viscosity: f32 = 0.16,
    quad_viscosity: f32 = 0.26,
    wall_stop: f32 = 0.84,
    wall_drag: f32 = 0.18,

    has_voxels: u32 = 1,
    emitter_count: u32 = 1,
    obstacle_count: u32 = 0,
    pad0: u32 = 0,

    /// Up to 4 upstream water emitters (anchor-local meters, velocity in meters/substep, spread in meters).
    emit0_x: f32 = 4.0,
    emit0_y: f32 = 12.0,
    emit0_z: f32 = 12.0,
    emit0_hw: f32 = 0.8,
    emit0_vx: f32 = 0.06,
    emit0_vy: f32 = 0.0,
    emit0_vz: f32 = -0.02,
    emit0_pad: f32 = 0.0,

    emit1_x: f32 = 0.0,
    emit1_y: f32 = 0.0,
    emit1_z: f32 = 0.0,
    emit1_hw: f32 = 0.0,
    emit1_vx: f32 = 0.0,
    emit1_vy: f32 = 0.0,
    emit1_vz: f32 = 0.0,
    emit1_pad: f32 = 0.0,

    emit2_x: f32 = 0.0,
    emit2_y: f32 = 0.0,
    emit2_z: f32 = 0.0,
    emit2_hw: f32 = 0.0,
    emit2_vx: f32 = 0.0,
    emit2_vy: f32 = 0.0,
    emit2_vz: f32 = 0.0,
    emit2_pad: f32 = 0.0,

    emit3_x: f32 = 0.0,
    emit3_y: f32 = 0.0,
    emit3_z: f32 = 0.0,
    emit3_hw: f32 = 0.0,
    emit3_vx: f32 = 0.0,
    emit3_vy: f32 = 0.0,
    emit3_vz: f32 = 0.0,
    emit3_pad: f32 = 0.0,

    /// Up to 4 dynamic capsule/hull obstacles (slot 0 = player hiker, slots 1..3 = top floating logs / future canoe).
    obs0_cx: f32 = 0.0,
    obs0_cy: f32 = 0.0,
    obs0_cz: f32 = 0.0,
    obs0_rad: f32 = 0.0,
    obs0_ax: f32 = 0.0,
    obs0_ay: f32 = 0.0,
    obs0_az: f32 = 1.0,
    obs0_hl: f32 = 0.0,
    obs0_vx: f32 = 0.0,
    obs0_vy: f32 = 0.0,
    obs0_vz: f32 = 0.0,
    obs0_pad: f32 = 0.0,

    obs1_cx: f32 = 0.0,
    obs1_cy: f32 = 0.0,
    obs1_cz: f32 = 0.0,
    obs1_rad: f32 = 0.0,
    obs1_ax: f32 = 0.0,
    obs1_ay: f32 = 0.0,
    obs1_az: f32 = 1.0,
    obs1_hl: f32 = 0.0,
    obs1_vx: f32 = 0.0,
    obs1_vy: f32 = 0.0,
    obs1_vz: f32 = 0.0,
    obs1_pad: f32 = 0.0,

    obs2_cx: f32 = 0.0,
    obs2_cy: f32 = 0.0,
    obs2_cz: f32 = 0.0,
    obs2_rad: f32 = 0.0,
    obs2_ax: f32 = 0.0,
    obs2_ay: f32 = 0.0,
    obs2_az: f32 = 1.0,
    obs2_hl: f32 = 0.0,
    obs2_vx: f32 = 0.0,
    obs2_vy: f32 = 0.0,
    obs2_vz: f32 = 0.0,
    obs2_pad: f32 = 0.0,

    obs3_cx: f32 = 0.0,
    obs3_cy: f32 = 0.0,
    obs3_cz: f32 = 0.0,
    obs3_rad: f32 = 0.0,
    obs3_ax: f32 = 0.0,
    obs3_ay: f32 = 0.0,
    obs3_az: f32 = 1.0,
    obs3_hl: f32 = 0.0,
    obs3_vx: f32 = 0.0,
    obs3_vy: f32 = 0.0,
    obs3_vz: f32 = 0.0,
    obs3_pad: f32 = 0.0,

    /// Back-to-front depth-sort camera plane (anchor-local meters, Z-up).
    look_x: f32 = 0.0,
    look_y: f32 = 1.0,
    look_z: f32 = 0.0,
    depth_far: f32 = 30.0,

    center_x: f32 = 12.0,
    center_y: f32 = 12.0,
    center_z: f32 = 8.0,
    depth_near: f32 = -30.0,
};

pub const g = k.Globals(@This());
const params = g.uniform();
const b_position = g.bind(.position);
const b_velocity = g.bind(.velocity);
const b_ahead = g.bind(.ahead);
const b_sorted = g.bind(.sorted);
const b_before = g.bind(.before);
const b_density = g.bind(.density);
const b_places = g.bind(.places);

const cells = k.room_grid.CellGrid(@This(), .counts, .places, most_cells);
pub const countCells = cells.countCells;
pub const sumCells = cells.sumCells;
pub const placeInCells = cells.placeInCells;

const depth_slices = k.slices.SliceSort(@This(), .counts, .places, most_cells);
pub const countSlices = depth_slices.countSlices;
pub const sumSlices = depth_slices.sumSlices;
pub const placeInSlices = depth_slices.placeInSlices;

/// Computes the 3D spatial grid layout for the active sliding box at interaction radius `reach_m`.
pub fn layoutOf(count: u32, reach_m: f32) k.room_grid.Layout {
    return k.room_grid.layoutFor(.{
        .particle_count = count,
        .world = .{ box_size_x_m, box_size_y_m, box_size_z_m, 0 },
        .reach = @max(reach_m, 0.35),
        .cells_out = 2,
        .wraps = false,
        .most_cells = most_cells,
        .origin = .{ 0, 0, 0, 0 },
    });
}

/// Current 3D grid layout from `Params` (origin is always `(0, 0, 0)` in box-anchor-local coordinates).
pub fn gridOf() k.room_grid.Layout {
    return .{
        .particle_count = params.count,
        .columns = params.columns,
        .rows = params.rows,
        .layers = params.layers,
        .cell_size = .{ params.cell_x, params.cell_y, params.cell_z, 1 },
        .cells_out = 2,
        .wraps = false,
        .origin = .{ 0, 0, 0, 0 },
    };
}

/// Position indexed by `k.room_grid`: predicted positions `b_ahead`.
pub fn gridPosition(particle: u32) Vec {
    return b_ahead[particle];
}

/// Current 1D depth-slice layout from `Params`.
pub fn sliceLayout() k.slices.Layout {
    return .{
        .particle_count = params.count,
        .slice_count = slice_count,
        .first_key = params.depth_far,
        .last_key = params.depth_near,
    };
}

/// Scalar sort key for back-to-front drawing: signed distance along the camera look vector.
pub fn sliceKey(particle: u32) f32 {
    const pos: Vec = b_position[particle];
    const rel: Vec = .{ pos[0] - params.center_x, pos[1] - params.center_y, pos[2] - params.center_z, 0 };
    return rel[0] * params.look_x + rel[1] * params.look_y + rel[2] * params.look_z;
}

fn only3(v: Vec) Vec {
    return .{ v[0], v[1], v[2], 0 };
}

fn boxSize() Vec {
    return .{ params.box_x, params.box_y, params.box_z, 0 };
}

fn unitHash(particle: u32, step_index: u32, salt: u32) f32 {
    const mixed: u32 = hash32(particle *% 747796405 +% step_index *% 2891336453 +% salt *% 277803737);
    return _f32(mixed >> 8) / _f32(1 << 24);
}

/// Anti-symmetric deterministic separation vector for coincident particles
/// (`anyDirection3(i, j) == -anyDirection3(j, i)`).
fn anyDirection3(particle: u32, other: u32) Vec {
    const mixed: u32 = (particle +% other) *% 2654435761;
    const u: f32 = _f32((mixed >> 8) & 0xFFF) / 4096.0;
    const v: f32 = _f32((mixed >> 20) & 0xFFF) / 4096.0;
    const z: f32 = 2.0 * u - 1.0;
    const radial: f32 = @sqrt(@max(0.0, 1.0 - z * z));
    const angle: f32 = v * 6.2831853;
    const sign: f32 = if (particle < other) 1.0 else -1.0;
    return .{ radial * @cos(angle) * sign, radial * @sin(angle) * sign, z * sign, 0 };
}

const RespawnResult = struct {
    pos: Vec,
    vel: Vec,
};

/// Respawn an exited particle deterministically at one of the `1..4` active upstream stream emitters.
fn respawnAtEmitter(particle: u32) RespawnResult {
    const count: u32 = if (params.emitter_count == 0) 1 else @min(params.emitter_count, 4);
    const pick: u32 = hash32(particle *% 1597334677 +% params.step_index *% 3812015801) % count;

    var ex: f32 = params.emit0_x;
    var ey: f32 = params.emit0_y;
    var ez: f32 = params.emit0_z;
    var hw: f32 = params.emit0_hw;
    var vx: f32 = params.emit0_vx;
    var vy: f32 = params.emit0_vy;
    var vz: f32 = params.emit0_vz;
    if (pick == 1) {
        ex = params.emit1_x;
        ey = params.emit1_y;
        ez = params.emit1_z;
        hw = params.emit1_hw;
        vx = params.emit1_vx;
        vy = params.emit1_vy;
        vz = params.emit1_vz;
    } else if (pick == 2) {
        ex = params.emit2_x;
        ey = params.emit2_y;
        ez = params.emit2_z;
        hw = params.emit2_hw;
        vx = params.emit2_vx;
        vy = params.emit2_vy;
        vz = params.emit2_vz;
    } else if (pick == 3) {
        ex = params.emit3_x;
        ey = params.emit3_y;
        ez = params.emit3_z;
        hw = params.emit3_hw;
        vx = params.emit3_vx;
        vy = params.emit3_vy;
        vz = params.emit3_vz;
    }

    const r0: f32 = unitHash(particle, params.step_index, 1) * 2.0 - 1.0;
    const r1: f32 = unitHash(particle, params.step_index, 2) * 2.0 - 1.0;
    const r2: f32 = unitHash(particle, params.step_index, 3);
    const speed_xy: f32 = @sqrt(vx * vx + vy * vy);
    const dir_x: f32 = if (speed_xy > 1e-4) vx / speed_xy else 1.0;
    const dir_y: f32 = if (speed_xy > 1e-4) vy / speed_xy else 0.0;
    const right_x: f32 = dir_y;
    const right_y: f32 = -dir_x;

    const along: f32 = r1 * 0.55;
    const across: f32 = r0 * @max(hw, 0.25);
    const px: f32 = clamp(ex + dir_x * along + right_x * across, 0.5, params.box_x - 0.5);
    const py: f32 = clamp(ey + dir_y * along + right_y * across, 0.5, params.box_y - 0.5);
    const pz: f32 = clamp(ez + r2 * 0.45, 0.5, params.box_z - 0.5);

    const speed_jitter: f32 = 0.90 + 0.20 * r2;
    return .{
        .pos = .{ px, py, pz, 0.14 },
        .vel = .{ vx * speed_jitter + right_x * r0 * 0.004, vy * speed_jitter + right_y * r0 * 0.004, vz, 0.0 },
    };
}

/// Apply capsule collision push + velocity wake for one active `WaterObstacle` (`rad > 0`).
const ObstaclePush = struct {
    pos: Vec,
    vel: Vec,
    foam_add: f32,
};

fn collideCapsule(
    pos: Vec,
    cx: f32,
    cy: f32,
    cz: f32,
    rad: f32,
    ax: f32,
    ay: f32,
    az: f32,
    hl: f32,
    vx: f32,
    vy: f32,
    vz: f32,
) ObstaclePush {
    if (rad <= 0.0) {
        return .{ .pos = pos, .vel = splat(0), .foam_add = 0.0 };
    }
    const rel: Vec = .{ pos[0] - cx, pos[1] - cy, pos[2] - cz, 0 };
    const axis: Vec = .{ ax, ay, az, 0 };
    const proj: f32 = clamp(dot3(rel, axis), -hl, hl);
    const closest: Vec = .{ cx + ax * proj, cy + ay * proj, cz + az * proj, 0 };
    const diff: Vec = pos - closest;
    const dist_sq: f32 = dot3(diff, diff);
    const limit: f32 = rad + 0.16;
    if (dist_sq >= limit * limit) {
        return .{ .pos = pos, .vel = splat(0), .foam_add = 0.0 };
    }
    const dist: f32 = @sqrt(@max(dist_sq, 1e-8));
    const normal: Vec = if (dist > 1e-3) diff * splat(1.0 / dist) else .{ 0, 0, 1, 0 };
    const push_len: f32 = limit - dist;
    const obs_vel: Vec = .{ vx, vy, vz, 0 };
    return .{
        .pos = pos + normal * splat(push_len * 0.88),
        .vel = obs_vel * splat(0.32) + normal * splat(push_len * 0.14),
        .foam_add = clamp01(push_len * 2.2) * 0.42,
    };
}

/// Kernel 1: shift particles when the sliding box moves, recycle exited/settled particles to upstream emitters,
/// apply Z-down gravity + subtle downhill assist, and write predicted positions into `b_ahead`.
pub fn predict(particle: u32) void {
    if (particle >= params.count) {
        return;
    }
    const raw_pos: Vec = b_position[particle];
    const raw_vel: Vec = b_velocity[particle];
    var pos: Vec = .{
        raw_pos[0] - params.shift_x,
        raw_pos[1] - params.shift_y,
        raw_pos[2] - params.shift_z,
        0,
    };
    var vel: Vec = only3(raw_vel);
    var foam: f32 = raw_pos[3];

    const exited_box: bool = pos[0] < 0.45 or pos[0] > params.box_x - 0.45 or
        pos[1] < 0.45 or pos[1] > params.box_y - 0.45 or
        pos[2] < 0.35 or pos[2] > params.box_z - 0.25;
    const speed_sq: f32 = vel[0] * vel[0] + vel[1] * vel[1] + vel[2] * vel[2];
    const sunk_in_lake: bool = pos[2] < params.lake_cutoff_z - 0.45 and speed_sq < 0.0018;
    // Steady recirculation from the lower plunge pool & downstream reach keeps the waterfall curtain lush & non-stop
    // while holding the plunge-pool surface cleanly below the surrounding grass banks.
    const pool_recycle: bool = pos[2] < params.lake_cutoff_z + 0.85 and
        unitHash(particle, params.step_index, 9) < 0.022;

    if (exited_box or sunk_in_lake or pool_recycle) {
        const fresh: RespawnResult = respawnAtEmitter(particle);
        pos = only3(fresh.pos);
        vel = fresh.vel;
        foam = fresh.pos[3];
        b_position[particle] = .{ pos[0], pos[1], pos[2], foam };
    } else if (params.shift_x != 0 or params.shift_y != 0 or params.shift_z != 0) {
        b_position[particle] = .{ pos[0], pos[1], pos[2], foam };
    }

    // Z-down gravity + light tangential current assist along the active stream tangent.
    vel += Vec{ params.flow_x, params.flow_y, params.gravity_z, 0 };

    const predicted: Vec = pos + vel;
    b_ahead[particle] = .{ predicted[0], predicted[1], predicted[2], foam };
}

/// Kernel 5: reorder `ahead` and `position` into deterministic cell order so neighbours sit contiguously in memory.
pub fn gather(slot: u32) void {
    if (slot >= params.count) {
        return;
    }
    const move: k.room_grid.Move = cells.move(slot, gridOf());
    b_sorted[move.to] = b_ahead[move.from];
    b_before[move.to] = b_position[move.from];
}

/// Kernel 6: compute 3D Clavet quadratic density, cubic near-density, neighbour count, and smoothed outward
/// fluid surface normal (Z-up fallback).
pub fn density(particle: u32) void {
    if (particle >= params.count) {
        return;
    }
    const position: Vec = only3(b_sorted[particle]);
    const h: f32 = @max(params.reach_m, 0.35);
    const inv_h: f32 = 1.0 / h;
    const h_sq: f32 = h * h;

    var rho: f32 = 0;
    var rho_near: f32 = 0;
    var crowd: f32 = 0;
    var toward_neighbors: Vec = splat(0);
    var weight_sum: f32 = 0;

    var near: cells.Near = cells.near(position, gridOf());
    while (near.next()) |stretch| {
        var other: u32 = stretch.first;
        while (other < stretch.end) : (other += 1) {
            const toward: Vec = only3(b_sorted[other]) - position;
            const squared: f32 = dot3(toward, toward);
            if (other != particle and squared < h_sq) {
                const dist: f32 = @sqrt(squared);
                const closeness: f32 = 1.0 - dist * inv_h;
                const q2: f32 = closeness * closeness;
                rho += q2;
                rho_near += q2 * closeness;
                crowd += 1.0;
                toward_neighbors += toward * splat(closeness * inv_h);
                weight_sum += closeness;
            }
        }
    }

    const denom: f32 = @max(0.28 * weight_sum, 1e-4);
    const outward: Vec = toward_neighbors * splat(-1.0 / denom);
    const outward_len: f32 = length3(outward);
    const skin: f32 = clamp01(outward_len);
    const unit_normal: Vec = if (outward_len > 1e-4)
        outward * splat(1.0 / outward_len)
    else
        .{ 0, 0, 1, 0 };
    const exposure: f32 = clamp01(1.0 - rho / @max(params.rest_density, 0.5));

    b_density[particle] = .{ rho, rho_near, crowd, exposure };
    b_ahead[particle] = .{ unit_normal[0], unit_normal[1], unit_normal[2], skin };
}

fn pushOf(particle: u32) Vec {
    const position: Vec = only3(b_sorted[particle]);
    const mine: Vec = b_density[particle];
    const h: f32 = @max(params.reach_m, 0.35);
    const inv_h: f32 = 1.0 / h;
    const h_sq: f32 = h * h;
    var push: Vec = splat(0);

    var near: cells.Near = cells.near(position, gridOf());
    while (near.next()) |stretch| {
        var other: u32 = stretch.first;
        while (other < stretch.end) : (other += 1) {
            const toward: Vec = only3(b_sorted[other]) - position;
            const squared: f32 = dot3(toward, toward);
            if (other == particle or squared >= h_sq) {
                continue;
            }
            const dist: f32 = @sqrt(squared);
            const direction: Vec = if (dist > 0.02)
                toward * splat(1.0 / dist)
            else
                anyDirection3(particle, other);
            const closeness: f32 = 1.0 - dist * inv_h;
            const theirs: Vec = b_density[other];
            const far_diff: f32 = (mine[0] + theirs[0]) - 2.0 * params.rest_density;
            const far_scale: f32 = if (far_diff < 0) params.cohesion else 1.0;
            const far: f32 = params.far_stiffness * far_diff * far_scale;
            const nearest: f32 = params.near_stiffness * (mine[1] + theirs[1]);
            push -= direction * splat(0.5 * closeness * (far + nearest * closeness) * h);
        }
    }
    // Cap total relaxation push so dense waterfall crests fall as a tight cohesive curtain rather than spraying wide.
    const push_len: f32 = length3(push);
    const max_push: f32 = 0.014;
    if (push_len > max_push) {
        push *= splat(max_push / push_len);
    }
    return push;
}

/// Kernel 7: apply Clavet double density relaxation, 3D OFT voxel SDF terrain collision (including player-placed
/// blocks), up to 4 dynamic capsule obstacles (player + logs / future canoe), and whitewater foam update.
pub fn pressure(particle: u32) void {
    if (particle >= params.count) {
        return;
    }
    const sorted_entry: Vec = b_sorted[particle];
    const before_entry: Vec = b_before[particle];
    const size: Vec = boxSize();

    const pressure_pos: Vec = only3(sorted_entry) + pushOf(particle);
    var pos: Vec = pressure_pos;
    var extra_vel: Vec = splat(0);
    var obstacle_foam: f32 = 0.0;

    // 3D packed 8-bit voxel terrain SDF (rocks, waterfall ledge, pebble chute, caves, player-built dams).
    // Positional projection lifts particles out of solid blocks without converting depenetration into launch speed.
    var hit_terrain: bool = false;
    var terrain_normal: Vec = .{ 0, 0, 1, 0 };
    if (params.has_voxels != 0) {
        const sdf: k.voxel_field.Sample = k.voxel_field.sample(
            b_places,
            voxel_base_word,
            voxel_dims,
            pos,
            .{ 0, 0, 0, 0 },
            params.voxel_size,
            voxel_max_dist,
        );
        // Small +0.12 m bias counters any-solid 2x2x2 block inflation so water hugs rocky banks tightly.
        const dist: f32 = sdf.distance + 0.12;
        const cushion_band: f32 = 0.28;
        if (dist < cushion_band) {
            const soft_push: f32 = (cushion_band - dist) * 0.22;
            pos += sdf.normal * splat(soft_push);
            if (dist < 0.06) {
                pos += sdf.normal * splat(@min(0.06 - dist, 0.55));
                hit_terrain = true;
                terrain_normal = sdf.normal;
            }
        }
    }

    // Dynamic WaterObstacles (slot 0 = player capsule, slots 1..3 = top nearby floating logs / future canoe).
    if (params.obstacle_count > 0) {
        const r0: ObstaclePush = collideCapsule(
            pos,
            params.obs0_cx,
            params.obs0_cy,
            params.obs0_cz,
            params.obs0_rad,
            params.obs0_ax,
            params.obs0_ay,
            params.obs0_az,
            params.obs0_hl,
            params.obs0_vx,
            params.obs0_vy,
            params.obs0_vz,
        );
        pos = r0.pos;
        extra_vel += r0.vel;
        obstacle_foam += r0.foam_add;
    }
    if (params.obstacle_count > 1) {
        const r1: ObstaclePush = collideCapsule(
            pos,
            params.obs1_cx,
            params.obs1_cy,
            params.obs1_cz,
            params.obs1_rad,
            params.obs1_ax,
            params.obs1_ay,
            params.obs1_az,
            params.obs1_hl,
            params.obs1_vx,
            params.obs1_vy,
            params.obs1_vz,
        );
        pos = r1.pos;
        extra_vel += r1.vel;
        obstacle_foam += r1.foam_add;
    }
    if (params.obstacle_count > 2) {
        const r2: ObstaclePush = collideCapsule(
            pos,
            params.obs2_cx,
            params.obs2_cy,
            params.obs2_cz,
            params.obs2_rad,
            params.obs2_ax,
            params.obs2_ay,
            params.obs2_az,
            params.obs2_hl,
            params.obs2_vx,
            params.obs2_vy,
            params.obs2_vz,
        );
        pos = r2.pos;
        extra_vel += r2.vel;
        obstacle_foam += r2.foam_add;
    }
    if (params.obstacle_count > 3) {
        const r3: ObstaclePush = collideCapsule(
            pos,
            params.obs3_cx,
            params.obs3_cy,
            params.obs3_cz,
            params.obs3_rad,
            params.obs3_ax,
            params.obs3_ay,
            params.obs3_az,
            params.obs3_hl,
            params.obs3_vx,
            params.obs3_vy,
            params.obs3_vz,
        );
        pos = r3.pos;
        extra_vel += r3.vel;
        obstacle_foam += r3.foam_add;
    }

    // Keep particles inside the open-ended box ceiling/floor while allowing horizontal exit to recycle cleanly.
    const kept: Vec = .{
        clamp(pos[0], 0.10, size[0] - 0.10),
        clamp(pos[1], 0.10, size[1] - 0.10),
        clamp(pos[2], 0.10, size[2] - 0.10),
        0,
    };

    // Derive velocity from `pressure_pos - before_entry` (pre-SDF-depenetration!) so rock contact slides cleanly
    // down the chute and splashes realistically without ever launching droplets skyward.
    var vel: Vec = (pressure_pos - only3(before_entry)) + extra_vel;
    var impact_foam: f32 = 0.0;
    if (hit_terrain) {
        const vn: f32 = dot3(vel, terrain_normal);
        if (vn < 0) {
            impact_foam = clamp01((-vn - 0.025) * 7.0);
            const normal_part: Vec = terrain_normal * splat(vn);
            const tangent_part: Vec = vel - normal_part;
            const bounce: f32 = @min(-vn * (1.0 - params.wall_stop) * 0.10, 0.018);
            vel = tangent_part * splat(1.0 - params.wall_drag) + terrain_normal * splat(bounce);
        } else if (vn > 0.022) {
            vel -= terrain_normal * splat(vn - 0.022);
        }
    }

    // Cap upward splash rise and peak plunge speed for tight, natural alpine waterfall motion.
    if (vel[2] > 0.016) {
        vel[2] = 0.016;
    }
    const speed: f32 = length3(vel);
    const max_speed: f32 = 0.24;
    if (speed > max_speed) {
        vel *= splat(max_speed / speed);
    }

    // Whitewater foam peaks sharply on steep falling waterfall curtains, rock impacts, and obstacle wakes,
    // then clears smoothly back into translucent alpine turquoise water down the rapids.
    const exposure: f32 = b_density[particle][3];
    const plunge_drop: f32 = clamp01((-vel[2] - 0.045) * 9.5);
    const rapid_spray: f32 = clamp01((speed - 0.085) * 5.2) * (0.35 + 0.65 * exposure);
    const fall_foam: f32 = clamp01(plunge_drop * 0.90 + rapid_spray * 0.40);
    const plunge_splash: f32 = if (kept[2] < params.lake_cutoff_z + 0.9 and speed > 0.075) 0.22 else 0.0;
    const prev_foam: f32 = sorted_entry[3];
    const next_foam: f32 = clamp01(
        @max(prev_foam * 0.92, fall_foam * 0.85) + impact_foam * 0.42 + obstacle_foam + plunge_splash * 0.18,
    );
    const prev_speed: f32 = b_velocity[particle][3];
    const smooth_speed: f32 = lerp(prev_speed, @min(speed, max_speed), 0.28);

    b_position[particle] = .{ kept[0], kept[1], kept[2], next_foam };
    b_before[particle] = .{ vel[0], vel[1], vel[2], smooth_speed };
}

/// Kernel 8: Clavet Algorithm 5 pairwise linear + quadratic viscosity on the fresh cell-ordered grid.
pub fn viscosity(particle: u32) void {
    if (particle >= params.count) {
        return;
    }
    const raw_vel: Vec = b_before[particle];
    if (params.linear_viscosity <= 0 and params.quad_viscosity <= 0) {
        b_velocity[particle] = raw_vel;
        return;
    }

    const position: Vec = only3(b_sorted[particle]);
    const h: f32 = @max(params.reach_m, 0.35);
    const inv_h: f32 = 1.0 / h;
    const h_sq: f32 = h * h;
    var vel: Vec = only3(raw_vel);

    var near: cells.Near = cells.near(position, gridOf());
    while (near.next()) |stretch| {
        var other: u32 = stretch.first;
        while (other < stretch.end) : (other += 1) {
            const toward: Vec = only3(b_sorted[other]) - position;
            const squared: f32 = dot3(toward, toward);
            if (other == particle or squared >= h_sq or squared <= 1e-6) {
                continue;
            }
            const dist: f32 = @sqrt(squared);
            const direction: Vec = toward * splat(1.0 / dist);
            const inward: f32 = dot3(vel - only3(b_before[other]), direction);
            if (inward > 0) {
                const closeness: f32 = 1.0 - dist * inv_h;
                const impulse: f32 = 0.5 * closeness * (params.linear_viscosity * inward +
                    params.quad_viscosity * inward * inward);
                vel -= direction * splat(@min(impulse, inward * 0.45));
            }
        }
    }

    b_velocity[particle] = .{ vel[0], vel[1], vel[2], raw_vel[3] };
}

/// All 11 compute kernels in execution order: 8 per substep, then 3 per frame for depth sorting.
pub const kernels = [_][:0]const u8{
    "predict",
    "countCells",
    "sumCells",
    "placeInCells",
    "gather",
    "density",
    "pressure",
    "viscosity",
    "countSlices",
    "sumSlices",
    "placeInSlices",
};

comptime {
    k.installKernels(@This());
}
