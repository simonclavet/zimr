//! fluid_3d_kernels - 3D particle fluid simulation on the GPU and CPU from one source: the double density relaxation
//! of Clavet, Beaudoin and Poulin ("Particle-based viscoelastic fluid simulation", 2005), extended to 3D with:
//!
//!   - `k.room_grid` with sliding world-space `origin` (works in a fixed glass tank AND a moving box down a river),
//!   - `k.group` parallel prefix sum (`sumCells`) and branchless workgroup reduction (`stepRaft`),
//!   - `k.voxel_field` packed 8-bit 3D signed distance field for smooth collisions against arbitrary voxel canyons,
//!     waterfall ledges, and boulders,
//!   - `k.slices` 1D back-to-front depth sorting for translucent liquid shading,
//!   - 2-way GPU-coupled floating raft rigid body (fluid buoyancy/drag -> raft, raft hull -> bow waves/wakes) with
//!     zero CPU readback.
//!
//! One physics substep (8 water kernels + 1 GPU raft kernel):
//!
//!     predict        external forces (gravity, wave tilt, vortex, 3D pointer) and moving-box river inflow recycling
//!     countCells, sumCells, placeInCells, gather
//!                    deterministic 3D spatial counting sort into cell order (neighbours contiguous in memory)
//!     density        3D quadratic density, cubic near-density, and smoothed outward fluid surface normal
//!     pressure       double density relaxation, box walls, 3D voxel SDF collision, raft hull displacement, foam update
//!     viscosity      Clavet Algorithm 5 linear + quadratic pairwise damping on the fresh sorted grid (race-free)
//!     stepRaft       64-point hull buoyancy & drag summed via `k.group.reduceAdd`, rigid-body + boulder step
//!
//! Once per frame (for translucent back-to-front drawing):
//!
//!     countSlices, sumSlices, placeInSlices
//!                    1D depth sort via `k.slices`, reusing `.counts` and `.places` (zero extra buffers)
//!
//! Units: interaction reach `h = 1.0` (one reach ~ 0.8-1.0 m at coarse 60 fps phone scale), time unit = one substep.
//! All 8 storage buffers stay strictly inside WebGPU's guaranteed 8-buffer floor.
const k = @import("kompute");
const zm = @import("zm");
const _f32 = zm._f32;
const Vec = zm.Vec;
const clamp = zm.clamp;
const clamp01 = zm.clamp01;
const cross = zm.cross;
const dot3 = zm.dot3;
const hash32 = zm.hash32;
const length3 = zm.length3;
const lerp = zm.lerp;
const splat = zm.splat;

/// Total particle capacity including 4 reserved tail slots for the GPU-resident raft rigid body.
pub const most_particles: u32 = 1 << 16;
/// Maximum simulated water particles (slots 0..65531); slots 65532..65535 hold the raft state.
pub const max_water_particles: u32 = most_particles - 4;
/// First of 4 reserved `Vec` slots in `Buffers.position` storing the raft's rigid body state:
///   +0: position (xyz), submerged fraction (w)
///   +1: linear velocity (xyz), forward speed (w)
///   +2: orientation unit quaternion (xyzw)
///   +3: angular velocity (xyz), paddle stroke phase (w)
pub const raft_slot: u32 = max_water_particles;

/// Maximum 3D grid cells (`48 x 32 x 40 = 61,440` fits with room to spare).
pub const most_cells: u32 = 1 << 16;
/// Back-to-front rendering depth slices (reuses `.counts` and `.places`).
pub const slice_count: u32 = 1 << 12;

/// Coarse 3D voxel signed distance field dimensions (0.6-0.75 m voxels for phone-fast river canyons & ledges).
pub const voxel_dims: k.voxel_field.Dims = .{ .columns = 40, .rows = 24, .layers = 32 };
/// Number of `u32` words storing the packed 8-bit voxel SDF (7,680 words = 30 KB).
pub const voxel_words: u32 = k.voxel_field.wordCount(voxel_dims);
/// Starting word offset of the voxel SDF inside `Buffers.places` (strictly past the grid/slice slots).
pub const voxel_base_word: u32 = k.room_grid.placesLength(most_cells, most_particles);
/// Quantization half-range of the packed voxel SDF, in voxel units.
pub const voxel_max_dist: f32 = 4.0;

/// Interaction radius `h` in simulation units (1.0 reach).
pub const reach: f32 = 1.0;
/// Where depth-sorted particle indices begin in `Buffers.places`.
pub const first_drawn: u32 = k.slices.firstDrawn(most_cells);
/// Half-extents of the floating wooden log raft, in reaches (local X = length/bow, Y = thickness, Z = beam).
pub const raft_half: Vec = .{ 1.65, 0.38, 1.05, 0 };
/// Number of buoyancy/drag hull sample points evaluated cooperatively in `stepRaft`.
const raft_sample_count: u32 = 64;

pub const config: k.Config = .{ .max = most_particles, .workgroup = 256 };

/// Exactly eight storage buffers, matching WebGPU's guaranteed per-stage minimum.
pub const Buffers = struct {
    /// Particle world position (xyz) and whitewater foam intensity (w). Tail slots `raft_slot..+4` hold raft state.
    position: [most_particles]Vec,
    /// Particle velocity in reaches/step (xyz) and smoothed speed (w).
    velocity: [most_particles]Vec,
    /// Dual-use by non-overlapping live range: predicted position between `predict` and `gather`, then smoothed
    /// outward fluid surface normal `(nx, ny, nz, skin)` from `density` through rendering.
    ahead: [most_particles]Vec,
    /// Predicted positions in deterministic cell order (xyz) and carried foam (w).
    sorted: [most_particles]Vec,
    /// Previous positions in cell order before `pressure`; raw post-pressure velocities `(vx, vy, vz, smooth_speed)`
    /// for `viscosity` (eliminates read/write velocity races without an extra buffer).
    before: [most_particles]Vec,
    /// `(rho, rho_near, neighbour_count, surface_exposure)` computed by `density`.
    density: [most_particles]Vec,
    /// Atomic per-cell / per-slice counts; always returned to zero after `placeInCells` and `placeInSlices`.
    counts: [most_cells]u32,
    /// Cell/slice prefix sums `[0..most_cells]`, placed slots `[most_cells + 1 .. voxel_base_word]`, and packed 8-bit
    /// 3D voxel SDF `[voxel_base_word ..]`.
    places: [voxel_base_word + voxel_words]u32,
};

/// Scalar-only uniform parameters (explicitly padded to a multiple of 16 bytes for WebGPU + Vulkan std140).
pub const Params = extern struct {
    count: u32,
    columns: u32,
    rows: u32,
    layers: u32,

    /// World-space minimum corner of the simulation box (advances smoothly in moving-box river rafting mode).
    origin_x: f32,
    origin_y: f32,
    origin_z: f32,
    /// Step counter for deterministic hash recycling.
    step_index: u32,

    /// Simulation box dimensions in reaches (width along X, height along Y, depth along Z).
    box_x: f32,
    box_y: f32,
    box_z: f32,
    /// World size of one SDF voxel (matches `box_x / voxel_dims.columns`).
    voxel_size: f32,

    /// Cell sizes of `k.room_grid`.
    cell_x: f32,
    cell_y: f32,
    cell_z: f32,
    /// Target bulk quadratic density `rho_0` (around 4.2 in 3D for ~42 neighbours per sphere).
    rest_density: f32,

    /// Far-pressure stiffness `k` (compression/cohesion) and near-pressure stiffness `k_near` (anti-clumping).
    far_stiffness: f32,
    near_stiffness: f32,
    /// Clavet Algorithm 5 linear viscosity `sigma` (honey/syrup) and quadratic viscosity `beta` (shock damping).
    linear_viscosity: f32,
    quad_viscosity: f32,

    /// Gravity vector in reaches / step^2 (includes wave tilt or phone accelerometer).
    gravity_x: f32,
    gravity_y: f32,
    gravity_z: f32,
    /// Surface cohesion multiplier when `rho < rest_density` (0 = pure repulsion, 1 = normal water, >1 = mercury).
    cohesion: f32,

    /// Wall collision normal damping (`wall_stop`) and tangential friction (`wall_friction`), in [0, 1].
    wall_stop: f32,
    wall_friction: f32,
    /// Whirlpool swirl acceleration around box center (0 = off).
    vortex_strength: f32,
    /// Downstream flow speed for river rapids inflow recycling (0 in closed-tank scenarios).
    river_flow: f32,

    /// 3D interactive pointer position, radius, and signed force (>0 push, <0 pull).
    pointer_x: f32,
    pointer_y: f32,
    pointer_z: f32,
    pointer_force: f32,

    /// Flags (non-zero enables each feature) and player paddle controls for the GPU raft.
    has_voxels: u32,
    has_raft: u32,
    river_mode: u32,
    /// Upstream bed height above `origin_y` for waterfall inflow recycling in river mode.
    inlet_bed_y: f32,

    /// Player paddle thrust [-1, 1] and yaw turn [-1, 1], plus raft anchor x offset in moving-box mode.
    paddle_forward: f32,
    paddle_turn: f32,
    /// Camera center & forward look direction for `k.slices` back-to-front depth sorting.
    center_x: f32,
    center_y: f32,

    center_z: f32,
    look_x: f32,
    look_y: f32,
    look_z: f32,

    /// Near/far projection bounds along `look` relative to `center`, for `k.slices`.
    depth_far: f32,
    depth_near: f32,
    /// River inlet channel half-width along Z.
    inlet_half_z: f32,
    _pad0: u32 = 0,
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

/// Module-scope workgroup scratch array for `stepRaft` cooperative force & torque reductions.
const raft_reduce_scratch = k.shared(f32, config.workgroup, "fluid3d_raft_red");

const cells = k.room_grid.CellGrid(@This(), .counts, .places, most_cells);
pub const countCells = cells.countCells;
pub const sumCells = cells.sumCells;
pub const placeInCells = cells.placeInCells;

const depth_slices = k.slices.SliceSort(@This(), .counts, .places, most_cells);
pub const countSlices = depth_slices.countSlices;
pub const sumSlices = depth_slices.sumSlices;
pub const placeInSlices = depth_slices.placeInSlices;

/// Computes the 3D spatial grid layout for a box of `box_size` starting at `origin`.
pub fn layoutOf(count: u32, box_size: Vec, origin: Vec) k.room_grid.Layout {
    return k.room_grid.layoutFor(.{
        .particle_count = count,
        .world = box_size,
        .reach = reach,
        .cells_out = 2,
        .wraps = false,
        .most_cells = most_cells,
        .origin = origin,
    });
}

/// Current 3D spatial grid layout from `Params` (used by `k.room_grid` kernels).
pub fn gridOf() k.room_grid.Layout {
    return .{
        .particle_count = params.count,
        .columns = params.columns,
        .rows = params.rows,
        .layers = params.layers,
        .cell_size = .{ params.cell_x, params.cell_y, params.cell_z, 1 },
        .cells_out = 2,
        .wraps = false,
        .origin = .{ params.origin_x, params.origin_y, params.origin_z, 0 },
    };
}

/// Position indexed by `k.room_grid`: predicted positions `b_ahead`.
pub fn gridPosition(particle: u32) Vec {
    return b_ahead[particle];
}

/// Current 1D depth-slice layout from `Params` (used by `k.slices` kernels).
pub fn sliceLayout() k.slices.Layout {
    return .{
        .particle_count = params.count,
        .slice_count = slice_count,
        .first_key = params.depth_far,
        .last_key = params.depth_near,
    };
}

/// Scalar sort key for back-to-front rendering: signed distance along the camera look vector.
pub fn sliceKey(particle: u32) f32 {
    const pos: Vec = b_position[particle];
    const rel: Vec = .{ pos[0] - params.center_x, pos[1] - params.center_y, pos[2] - params.center_z, 0 };
    return rel[0] * params.look_x + rel[1] * params.look_y + rel[2] * params.look_z;
}

/// First three lanes of `v`, zero in `w`.
fn only3(v: Vec) Vec {
    return .{ v[0], v[1], v[2], 0 };
}

/// Box origin vector from `Params`.
fn boxOrigin() Vec {
    return .{ params.origin_x, params.origin_y, params.origin_z, 0 };
}

/// Box extent vector from `Params`.
fn boxSize() Vec {
    return .{ params.box_x, params.box_y, params.box_z, 0 };
}

/// Rotate 3D vector `v` by unit quaternion `q = (qx, qy, qz, qw)`.
pub fn quatRotate(q: Vec, v: Vec) Vec {
    const qv: Vec = only3(q);
    const t: Vec = cross(qv, v) * splat(2.0);
    return only3(v + t * splat(q[3]) + cross(qv, t));
}

/// Rotate 3D vector `v` by the conjugate (inverse) of unit quaternion `q`.
pub fn quatInvRotate(q: Vec, v: Vec) Vec {
    return quatRotate(.{ -q[0], -q[1], -q[2], q[3] }, v);
}

/// Normalize quaternion `q`, falling back to identity if degenerate.
fn quatNormalize(q: Vec) Vec {
    const len_sq: f32 = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
    if (len_sq < 1e-12) {
        return .{ 0, 0, 0, 1 };
    }
    return q * splat(1.0 / @sqrt(len_sq));
}

/// Deterministic unit float in `[0, 1)` from a particle index, step counter, and salt.
fn unitHash(particle: u32, step_index: u32, salt: u32) f32 {
    const mixed: u32 = hash32(particle *% 747796405 +% step_index *% 2891336453 +% salt *% 277803737);
    return _f32(mixed >> 8) / _f32(1 << 24);
}

/// Deterministic 3D unit vector for two coincident particles: strictly anti-symmetric (`anyDirection3(i, j) ==
/// -anyDirection3(j, i)`) so pairwise momentum conservation holds even at zero separation.
fn anyDirection3(particle: u32, other: u32) Vec {
    const mixed: u32 = (particle +% other) *% 2654435761;
    const u: f32 = _f32((mixed >> 8) & 0xFFF) / 4096.0;
    const v: f32 = _f32((mixed >> 20) & 0xFFF) / 4096.0;
    const z: f32 = 2.0 * u - 1.0;
    const radial: f32 = @sqrt(@max(0.0, 1.0 - z * z));
    const angle: f32 = v * 6.2831853;
    const sign: f32 = if (particle < other) 1.0 else -1.0;
    return .{ radial * @cos(angle) * sign, z * sign, radial * @sin(angle) * sign, 0 };
}

/// Signed distance and outward unit normal (`.xyz`) of a rounded box (the wooden raft hull) in raft-local coordinates.
fn raftHullLocalSdf(local_p: Vec) k.voxel_field.Sample {
    const bevel: f32 = 0.22;
    const inner: Vec = .{ raft_half[0] - bevel, raft_half[1] - bevel, raft_half[2] - bevel, 0 };
    const abs_p: Vec = .{ @abs(local_p[0]), @abs(local_p[1]), @abs(local_p[2]), 0 };
    const q: Vec = abs_p - inner;
    const clamped: Vec = .{ @max(q[0], 0), @max(q[1], 0), @max(q[2], 0), 0 };
    const outside_len: f32 = length3(clamped);
    const max_axis: f32 = @max(q[0], @max(q[1], q[2]));
    const inside_dist: f32 = @min(max_axis, 0.0);
    const dist: f32 = outside_len + inside_dist - bevel;

    var normal: Vec = .{ 0, 1, 0, 0 };
    if (outside_len > 1e-5) {
        const inv: f32 = 1.0 / outside_len;
        normal = .{
            (if (local_p[0] < 0) -clamped[0] else clamped[0]) * inv,
            (if (local_p[1] < 0) -clamped[1] else clamped[1]) * inv,
            (if (local_p[2] < 0) -clamped[2] else clamped[2]) * inv,
            0,
        };
    } else if (q[1] >= q[0] and q[1] >= q[2]) {
        normal = .{ 0, if (local_p[1] < 0) -1.0 else 1.0, 0, 0 };
    } else if (q[0] >= q[2]) {
        normal = .{ if (local_p[0] < 0) -1.0 else 1.0, 0, 0, 0 };
    } else {
        normal = .{ 0, 0, if (local_p[2] < 0) -1.0 else 1.0, 0 };
    }
    return .{ .normal = normal, .distance = dist };
}

/// Kernel 1: apply gravity, vortex swirl, and 3D interactive pointer force, recycle trailing particles in moving-box
/// river mode, and write predicted positions into `b_ahead`.
pub fn predict(particle: u32) void {
    if (particle >= params.count) {
        return;
    }
    const raw_pos: Vec = b_position[particle];
    const raw_vel: Vec = b_velocity[particle];
    var pos: Vec = only3(raw_pos);
    var vel: Vec = only3(raw_vel);
    var foam: f32 = raw_pos[3];
    const origin: Vec = boxOrigin();
    const size: Vec = boxSize();

    // Moving-box river mode: particles leaving the downstream exit or falling behind the sliding upstream edge
    // recycle seamlessly into the upstream waterfall inflow without any CPU intervention.
    if (params.river_mode != 0) {
        const local_x: f32 = pos[0] - origin[0];
        const local_y: f32 = pos[1] - origin[1];
        const exited_river: bool = local_x < 0.35 or local_x > size[0] - 0.35 or local_y < 0.2;
        if (exited_river) {
            const rx: f32 = unitHash(particle, params.step_index, 1);
            const ry: f32 = unitHash(particle, params.step_index, 2);
            const rz: f32 = unitHash(particle, params.step_index, 3);
            pos = .{
                origin[0] + 0.7 + rx * 3.4,
                origin[1] + params.inlet_bed_y + 0.9 + ry * 2.1,
                origin[2] + size[2] * 0.5 + (rz * 2.0 - 1.0) * params.inlet_half_z,
                0,
            };
            vel = .{ params.river_flow * (0.85 + 0.25 * rx), -0.015, (rz - 0.5) * 0.03, 0 };
            foam = 0.32;
            b_position[particle] = .{ pos[0], pos[1], pos[2], foam };
        }
    }

    const grav_vec: Vec = .{ params.gravity_x, params.gravity_y, params.gravity_z, 0 };
    vel += grav_vec;
    // In Zero-G space mode (`gravity == 0`), a gentle radial self-gravity balances near-pressure so the floating
    // liquid orb stays coherent and wobbles freely instead of expanding to the tank walls.
    if (dot3(grav_vec, grav_vec) == 0 and params.river_mode == 0 and params.has_voxels == 0) {
        const box_mid: Vec = origin + size * splat(0.5);
        const to_mid: Vec = box_mid - pos;
        const dist_mid: f32 = length3(to_mid);
        if (dist_mid > 0.2) {
            vel += to_mid * splat(0.0032 / dist_mid);
        }
    }

    // Optional 3D whirlpool vortex around the vertical center axis of the box.
    if (params.vortex_strength != 0) {
        const center_x: f32 = origin[0] + size[0] * 0.5;
        const center_z: f32 = origin[2] + size[2] * 0.5;
        const dx: f32 = pos[0] - center_x;
        const dz: f32 = pos[2] - center_z;
        const rad_sq: f32 = dx * dx + dz * dz;
        if (rad_sq > 0.04) {
            const rad: f32 = @sqrt(rad_sq);
            const inv_rad: f32 = 1.0 / rad;
            const falloff: f32 = clamp01(1.0 - rad / (size[0] * 0.55));
            const swirl: f32 = params.vortex_strength * (0.25 + 0.75 * falloff);
            vel += Vec{ -dz * inv_rad * swirl, 0, dx * inv_rad * swirl, 0 };
            vel -= Vec{ dx * inv_rad * swirl * 0.12, 0, dz * inv_rad * swirl * 0.12, 0 };
        }
    }

    // Optional interactive 3D pointer sphere push/pull.
    if (params.pointer_force != 0) {
        const pointer_radius: f32 = 4.2;
        const from_pointer: Vec = pos - Vec{ params.pointer_x, params.pointer_y, params.pointer_z, 0 };
        const dist_sq: f32 = dot3(from_pointer, from_pointer);
        if (dist_sq > 0.01 and dist_sq < pointer_radius * pointer_radius) {
            const dist: f32 = @sqrt(dist_sq);
            const strength: f32 = params.pointer_force * (1.0 - dist / pointer_radius);
            vel += from_pointer * splat(strength / dist);
        }
    }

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

/// Kernel 6: compute Clavet 3D quadratic density, cubic near-density, neighbour count, and smoothed outward fluid
/// surface normal (written into `b_ahead`, whose predicted positions were already consumed by `gather`).
pub fn density(particle: u32) void {
    if (particle >= params.count) {
        return;
    }
    const position: Vec = only3(b_sorted[particle]);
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
            if (other != particle and squared < reach * reach) {
                const dist: f32 = @sqrt(squared);
                const closeness: f32 = 1.0 - dist;
                const q2: f32 = closeness * closeness;
                rho += q2;
                rho_near += q2 * closeness;
                crowd += 1.0;
                toward_neighbors += toward * splat(closeness);
                weight_sum += closeness;
            }
        }
    }

    // Outward fluid surface normal points opposite the weighted neighbour center-of-mass.
    // Zero inside bulk water (neighbours surround all sides); approaches unit length on free wave surfaces.
    const denom: f32 = @max(0.28 * weight_sum, 1e-4);
    const outward: Vec = toward_neighbors * splat(-1.0 / denom);
    const outward_len: f32 = length3(outward);
    const skin: f32 = clamp01(outward_len);
    const unit_normal: Vec = if (outward_len > 1e-4)
        outward * splat(1.0 / outward_len)
    else
        .{ 0, 1, 0, 0 };
    const exposure: f32 = clamp01(1.0 - rho / @max(params.rest_density, 0.5));

    b_density[particle] = .{ rho, rho_near, crowd, exposure };
    b_ahead[particle] = .{ unit_normal[0], unit_normal[1], unit_normal[2], skin };
}

/// Pairwise Clavet double density relaxation displacement for `particle` on the sorted array.
pub fn pushOf(particle: u32) Vec {
    const position: Vec = only3(b_sorted[particle]);
    const mine: Vec = b_density[particle];
    var push: Vec = splat(0);

    var near: cells.Near = cells.near(position, gridOf());
    while (near.next()) |stretch| {
        var other: u32 = stretch.first;
        while (other < stretch.end) : (other += 1) {
            const toward: Vec = only3(b_sorted[other]) - position;
            const squared: f32 = dot3(toward, toward);
            if (other == particle or squared >= reach * reach) {
                continue;
            }
            const dist: f32 = @sqrt(squared);
            const direction: Vec = if (dist > 0.02)
                toward * splat(1.0 / dist)
            else
                anyDirection3(particle, other);
            const closeness: f32 = 1.0 - dist;
            const theirs: Vec = b_density[other];
            const far_diff: f32 = (mine[0] + theirs[0]) - 2.0 * params.rest_density;
            const far_scale: f32 = if (far_diff < 0) params.cohesion else 1.0;
            const far: f32 = params.far_stiffness * far_diff * far_scale;
            const nearest: f32 = params.near_stiffness * (mine[1] + theirs[1]);
            push -= direction * splat(0.5 * closeness * (far + nearest * closeness));
        }
    }
    return push;
}

/// Kernel 7: apply double density relaxation push, box walls, 3D voxel SDF terrain, and raft hull displacement;
/// recover post-pressure velocity into `b_before` (read race-free by `viscosity`) and update whitewater foam.
pub fn pressure(particle: u32) void {
    if (particle >= params.count) {
        return;
    }
    const sorted_entry: Vec = b_sorted[particle];
    const before_entry: Vec = b_before[particle];
    const origin: Vec = boxOrigin();
    const size: Vec = boxSize();

    var pos: Vec = only3(sorted_entry) + pushOf(particle);
    var extra_vel: Vec = splat(0);

    // 3D voxel terrain SDF collision (riverbed, 1 m ledges, canyon walls, boulders).
    var hit_terrain: bool = false;
    var terrain_normal: Vec = .{ 0, 1, 0, 0 };
    if (params.has_voxels != 0) {
        const sdf: k.voxel_field.Sample = k.voxel_field.sample(
            b_places,
            voxel_base_word,
            voxel_dims,
            pos,
            origin,
            params.voxel_size,
            voxel_max_dist,
        );
        const cushion_band: f32 = 0.45;
        if (sdf.distance < cushion_band) {
            const soft_push: f32 = (cushion_band - sdf.distance) * 0.22;
            pos += sdf.normal * splat(soft_push);
            if (sdf.distance < 0.08) {
                pos += sdf.normal * splat(0.08 - sdf.distance);
                hit_terrain = true;
                terrain_normal = sdf.normal;
            }
        }
    }

    // 2-way coupling (Boat -> Fluid): push water smoothly around the moving raft hull to raise bow waves & wakes.
    if (params.has_raft != 0) {
        const raft_pos: Vec = only3(b_position[raft_slot]);
        const raft_vel: Vec = only3(b_position[raft_slot + 1]);
        const raft_quat: Vec = b_position[raft_slot + 2];
        const rel_world: Vec = pos - raft_pos;
        const hull_bound: f32 = 2.6;
        if (dot3(rel_world, rel_world) < hull_bound * hull_bound) {
            const local_p: Vec = quatInvRotate(raft_quat, rel_world);
            const hull: k.voxel_field.Sample = raftHullLocalSdf(local_p);
            const hull_margin: f32 = 0.14;
            if (hull.distance < hull_margin) {
                const world_n: Vec = quatRotate(raft_quat, hull.normal);
                const push_out: f32 = hull_margin - hull.distance;
                pos += world_n * splat(push_out * 0.85);
                extra_vel += raft_vel * splat(0.25);
            }
        }
    }

    // Soft cushion within half a reach of the box walls + uneven hard clamp so wall particles never stack in a plane.
    const band: f32 = 0.55;
    const local_pos: Vec = pos - origin;
    const past_low: Vec = .{
        @max(band - local_pos[0], 0),
        @max(band - local_pos[1], 0),
        @max(band - local_pos[2], 0),
        0,
    };
    const past_high: Vec = .{
        @max(local_pos[0] - (size[0] - band), 0),
        @max(local_pos[1] - (size[1] - band), 0),
        @max(local_pos[2] - (size[2] - band), 0),
        0,
    };
    // In river mode, X boundaries stay open so water flows smoothly to the recycling strip.
    const x_wall_scale: f32 = if (params.river_mode != 0) 0.0 else 0.22;
    pos += Vec{
        (past_low[0] - past_high[0]) * x_wall_scale,
        (past_low[1] - past_high[1]) * 0.22,
        (past_low[2] - past_high[2]) * 0.22,
        0,
    };

    const uneven: Vec = .{
        _f32(particle % 7) * 0.018,
        _f32((particle / 7) % 7) * 0.018,
        _f32((particle / 49) % 7) * 0.018,
        0,
    };
    const min_bound: Vec = origin + Vec{ 0.12, 0.12, 0.12, 0 } + uneven;
    const max_bound: Vec = origin + size - Vec{ 0.12, 0.12, 0.12, 0 } - uneven;
    const kept: Vec = .{
        if (params.river_mode != 0) pos[0] else clamp(pos[0], min_bound[0], max_bound[0]),
        clamp(pos[1], min_bound[1], max_bound[1]),
        clamp(pos[2], min_bound[2], max_bound[2]),
        0,
    };

    var vel: Vec = (kept - only3(before_entry)) + extra_vel;
    inline for (0..3) |axis| {
        const stopped_by: f32 = kept[axis] - pos[axis];
        if (stopped_by != 0) {
            const goes_into_wall: bool = vel[axis] * stopped_by < 0;
            if (goes_into_wall) {
                vel[axis] *= 1.0 - params.wall_stop;
            }
            inline for (0..3) |other_axis| {
                if (other_axis != axis) {
                    vel[other_axis] *= 1.0 - params.wall_friction;
                }
            }
        }
    }

    if (hit_terrain) {
        const vn: f32 = dot3(vel, terrain_normal);
        if (vn < 0) {
            const v_tangent: Vec = vel - terrain_normal * splat(vn);
            vel = terrain_normal * splat(vn * (1.0 - params.wall_stop)) +
                v_tangent * splat(1.0 - params.wall_friction);
        }
    }

    const speed: f32 = length3(vel);
    const most_speed: f32 = 1.6;
    if (speed > most_speed) {
        vel *= splat(most_speed / speed);
    }

    // Whitewater foam builds up on fast, agitated wave crests & splashing droplets, then decays smoothly in calm water.
    const exposure: f32 = b_density[particle][3];
    const foam_spawn: f32 = clamp01((speed - 0.11) * 4.2) * (0.35 + 0.65 * exposure);
    const old_foam: f32 = sorted_entry[3];
    const new_foam: f32 = clamp01(@max(old_foam * 0.986, foam_spawn));
    const smooth_speed: f32 = lerp(@min(speed, most_speed), before_entry[3], 0.90);

    b_position[particle] = .{ kept[0], kept[1], kept[2], new_foam };
    b_before[particle] = .{ vel[0], vel[1], vel[2], smooth_speed };
}

/// Kernel 8: Clavet Algorithm 5 pairwise linear (`sigma`) + quadratic (`beta`) viscosity damping, evaluated on the
/// exact sorted grid (`b_sorted` / `b_before`) and written race-free into `b_velocity`. Every pair `(i, j)` reads
/// the same pre-viscosity velocities `b_before`, so impulses are strictly equal and opposite (conserving momentum).
pub fn viscosity(particle: u32) void {
    if (particle >= params.count) {
        return;
    }
    const position: Vec = only3(b_sorted[particle]);
    const raw_vel: Vec = b_before[particle];
    const my_vel: Vec = only3(raw_vel);
    var delta_vel: Vec = splat(0);
    const sigma: f32 = params.linear_viscosity;
    const beta: f32 = params.quad_viscosity;
    const has_viscosity: bool = sigma > 0 or beta > 0;

    if (has_viscosity) {
        var near: cells.Near = cells.near(position, gridOf());
        while (near.next()) |stretch| {
            var other: u32 = stretch.first;
            while (other < stretch.end) : (other += 1) {
                const toward: Vec = only3(b_sorted[other]) - position;
                const squared: f32 = dot3(toward, toward);
                if (squared < 1e-4 or squared >= reach * reach) {
                    continue;
                }
                const dist: f32 = @sqrt(squared);
                const direction: Vec = toward * splat(1.0 / dist);
                const closing: f32 = dot3(my_vel - only3(b_before[other]), direction);
                if (closing <= 0) {
                    continue;
                }
                const weight: f32 = 1.0 - dist;
                // Symmetric cap keeps impulses equal-and-opposite while preventing multi-neighbour overshoot.
                const impulse: f32 = @min(closing * 0.12, weight * (sigma * closing + beta * closing * closing));
                delta_vel -= direction * splat(0.5 * impulse);
            }
        }
    }

    const vel: Vec = my_vel + delta_vel;
    b_velocity[particle] = .{ vel[0], vel[1], vel[2], raw_vel[3] };
}

/// Buoyancy and hydrodynamic drag contribution of one hull sample point `sample_idx` (0..63).
const HullForce = struct {
    force: Vec,
    torque: Vec,
    submerged: f32,
};

fn evaluateHullSample(
    sample_idx: u32,
    raft_pos: Vec,
    raft_vel: Vec,
    raft_quat: Vec,
    raft_angvel: Vec,
) HullForce {
    // 8 along X (length) x 2 along Y (wetted keel & waterline) x 4 along Z (beam) = 64 hull points.
    // Positioned outside the dry cavity cleared by `pressure` so buoyancy measures the water under the hull.
    const ix: u32 = sample_idx & 7;
    const iz: u32 = (sample_idx >> 3) & 3;
    const iy: u32 = (sample_idx >> 5) & 1;
    const fx: f32 = (_f32(ix) + 0.5) / 8.0 * 2.0 - 1.0;
    const fz: f32 = (_f32(iz) + 0.5) / 4.0 * 2.0 - 1.0;
    const local_y: f32 = if (iy == 0) -raft_half[1] - 0.35 else -0.05;
    const local_offset: Vec = .{ fx * raft_half[0] * 1.04, local_y, fz * raft_half[2] * 1.04, 0 };
    const world_offset: Vec = quatRotate(raft_quat, local_offset);
    const sample_pos: Vec = raft_pos + world_offset;
    const point_vel: Vec = raft_vel + cross(raft_angvel, world_offset);

    var local_rho: f32 = 0;
    var weighted_vel: Vec = splat(0);
    var weight_sum: f32 = 0;
    var near: cells.Near = cells.near(sample_pos, gridOf());
    while (near.next()) |stretch| {
        var other: u32 = stretch.first;
        while (other < stretch.end) : (other += 1) {
            const toward: Vec = only3(b_position[other]) - sample_pos;
            const sq: f32 = dot3(toward, toward);
            if (sq < reach * reach) {
                const q: f32 = 1.0 - @sqrt(sq);
                const q2: f32 = q * q;
                local_rho += q2;
                weighted_vel += only3(b_velocity[other]) * splat(q2);
                weight_sum += q2;
            }
        }
    }

    const wet: f32 = clamp01(local_rho / @max(params.rest_density * 0.45, 0.4));
    if (wet <= 0.001) {
        return .{ .force = splat(0), .torque = splat(0), .submerged = 0 };
    }
    const fluid_vel: Vec = if (weight_sum > 1e-5) weighted_vel * splat(1.0 / weight_sum) else splat(0);
    const rel_vel: Vec = fluid_vel - point_vel;

    // Strong hull buoyancy lifts the wooden log raft cleanly onto the free surface (~30-45% wetted draft).
    const grav_mag: f32 = @max(@abs(params.gravity_y), 0.001);
    const inv_samples: f32 = 1.0 / _f32(raft_sample_count);
    const buoyancy: Vec = .{ 0, wet * grav_mag * 6.8 * inv_samples, 0, 0 };
    const drag: Vec = rel_vel * splat(wet * 0.14 * inv_samples);
    const total_f: Vec = buoyancy + drag;
    const total_t: Vec = cross(world_offset, total_f);
    return .{ .force = total_f, .torque = total_t, .submerged = wet * inv_samples };
}

/// Integrate the raft rigid body state once total fluid force, torque, and submerged fraction have been summed.
fn integrateRaft(total_force: Vec, total_torque: Vec, submerged: f32) void {
    var pos: Vec = only3(b_position[raft_slot]);
    var vel: Vec = only3(b_position[raft_slot + 1]);
    var orientation: Vec = b_position[raft_slot + 2];
    var angvel: Vec = only3(b_position[raft_slot + 3]);
    var paddle_phase: f32 = b_position[raft_slot + 3][3];

    const forward: Vec = quatRotate(orientation, .{ 1, 0, 0, 0 });
    const raft_up: Vec = quatRotate(orientation, .{ 0, 1, 0, 0 });

    // Gravity + summed water buoyancy/drag + player paddle thrust when in water.
    vel += Vec{ params.gravity_x, params.gravity_y, params.gravity_z, 0 } + total_force;
    const paddle_water: f32 = clamp01(submerged * 3.0);
    vel += forward * splat(params.paddle_forward * 0.0038 * paddle_water);
    // Gentle water & air damping.
    vel *= splat(0.992 - 0.015 * submerged);

    // Wave torque + gentle keel righting torque + paddle yaw steering.
    const righting: Vec = cross(raft_up, .{ 0, 1, 0, 0 }) * splat(0.012);
    angvel += total_torque * splat(1.4) + righting;
    angvel[1] += params.paddle_turn * 0.0032 * (0.25 + 0.75 * paddle_water);
    angvel *= splat(0.94);

    // Cap speed and angular speed so the raft never destabilizes on steep waterfalls.
    const speed: f32 = length3(vel);
    if (speed > 0.75) {
        vel *= splat(0.75 / speed);
    }
    const ang_speed: f32 = length3(angvel);
    if (ang_speed > 0.14) {
        angvel *= splat(0.14 / ang_speed);
    }

    pos += vel;
    // Quaternion integration: q' = normalize(q + 0.5 * (w, 0) * q).
    const dq: Vec = .{
        0.5 * (angvel[0] * orientation[3] + angvel[1] * orientation[2] - angvel[2] * orientation[1]),
        0.5 * (angvel[1] * orientation[3] + angvel[2] * orientation[0] - angvel[0] * orientation[2]),
        0.5 * (angvel[2] * orientation[3] + angvel[0] * orientation[1] - angvel[1] * orientation[0]),
        0.5 * (-angvel[0] * orientation[0] - angvel[1] * orientation[1] - angvel[2] * orientation[2]),
    };
    orientation = quatNormalize(orientation + dq);

    const origin: Vec = boxOrigin();
    const size: Vec = boxSize();

    // Voxel riverbed and boulder collisions at 8 hull corners.
    if (params.has_voxels != 0) {
        inline for (0..8) |corner_idx| {
            const sx: f32 = if ((corner_idx & 1) != 0) 1.0 else -1.0;
            const sy: f32 = if ((corner_idx & 2) != 0) 1.0 else -1.0;
            const sz: f32 = if ((corner_idx & 4) != 0) 1.0 else -1.0;
            const corner_offset: Vec = quatRotate(orientation, .{
                sx * raft_half[0] * 0.85,
                sy * raft_half[1] * 0.85,
                sz * raft_half[2] * 0.85,
                0,
            });
            const corner_world: Vec = pos + corner_offset;
            const sdf: k.voxel_field.Sample = k.voxel_field.sample(
                b_places,
                voxel_base_word,
                voxel_dims,
                corner_world,
                origin,
                params.voxel_size,
                voxel_max_dist,
            );
            if (sdf.distance < 0.18) {
                const pen: f32 = 0.18 - sdf.distance;
                pos += sdf.normal * splat(pen * 0.45);
                const vn: f32 = dot3(vel, sdf.normal);
                if (vn < 0) {
                    vel -= sdf.normal * splat(vn * 1.15);
                    vel *= splat(0.94);
                }
                angvel += cross(corner_offset, sdf.normal) * splat(pen * 0.08);
            }
        }
    }

    // Keep raft cleanly inside the simulation box (and in moving-box river mode gently within the viewport stretch).
    const margin_x: f32 = if (params.river_mode != 0) 2.2 else 1.5;
    const min_x: f32 = origin[0] + margin_x;
    const max_x: f32 = origin[0] + size[0] - margin_x;
    const min_y: f32 = origin[1] + 0.5;
    const max_y: f32 = origin[1] + size[1] - 0.8;
    const min_z: f32 = origin[2] + 1.3;
    const max_z: f32 = origin[2] + size[2] - 1.3;

    if (pos[0] < min_x) {
        pos[0] = min_x;
        vel[0] = @max(vel[0], 0);
    } else if (pos[0] > max_x) {
        pos[0] = max_x;
        vel[0] = @min(vel[0], 0);
    }
    if (pos[1] < min_y) {
        pos[1] = min_y;
        vel[1] = @max(vel[1], 0);
    } else if (pos[1] > max_y) {
        pos[1] = max_y;
        vel[1] = @min(vel[1], 0);
    }
    if (pos[2] < min_z) {
        pos[2] = min_z;
        vel[2] = @max(vel[2], 0);
    } else if (pos[2] > max_z) {
        pos[2] = max_z;
        vel[2] = @min(vel[2], 0);
    }

    // Advance paddle animation phase when paddling.
    const paddle_effort: f32 = @abs(params.paddle_forward) + @abs(params.paddle_turn);
    paddle_phase += 0.04 * (0.2 + paddle_effort);

    b_position[raft_slot] = .{ pos[0], pos[1], pos[2], submerged };
    b_position[raft_slot + 1] = .{ vel[0], vel[1], vel[2], dot3(vel, forward) };
    b_position[raft_slot + 2] = orientation;
    b_position[raft_slot + 3] = .{ angvel[0], angvel[1], angvel[2], paddle_phase };
}

/// Kernel 9 (1 workgroup): 2-way GPU raft rigid-body coupling. Evaluates 64 hull sample points in parallel across
/// lanes 0..63, sums force/torque/submerged fraction via `k.group.reduceAdd` (zero divergent barriers), and
/// integrates the raft on lane 0. On the CPU twin, lane 0 sums the exact same 64 points sequentially.
pub fn stepRaft(id: u32) void {
    if (comptime k.is_gpu) {
        const lane: u32 = k.localId();
        var contrib: HullForce = .{ .force = splat(0), .torque = splat(0), .submerged = 0 };
        if (params.has_raft != 0 and lane < raft_sample_count) {
            contrib = evaluateHullSample(
                lane,
                only3(b_position[raft_slot]),
                only3(b_position[raft_slot + 1]),
                b_position[raft_slot + 2],
                only3(b_position[raft_slot + 3]),
            );
        }
        const fx: f32 = k.group.reduceAdd(f32, config.workgroup, raft_reduce_scratch, contrib.force[0]);
        const fy: f32 = k.group.reduceAdd(f32, config.workgroup, raft_reduce_scratch, contrib.force[1]);
        const fz: f32 = k.group.reduceAdd(f32, config.workgroup, raft_reduce_scratch, contrib.force[2]);
        const tx: f32 = k.group.reduceAdd(f32, config.workgroup, raft_reduce_scratch, contrib.torque[0]);
        const ty: f32 = k.group.reduceAdd(f32, config.workgroup, raft_reduce_scratch, contrib.torque[1]);
        const tz: f32 = k.group.reduceAdd(f32, config.workgroup, raft_reduce_scratch, contrib.torque[2]);
        const sub: f32 = k.group.reduceAdd(f32, config.workgroup, raft_reduce_scratch, contrib.submerged);
        if (lane == 0 and params.has_raft != 0) {
            integrateRaft(.{ fx, fy, fz, 0 }, .{ tx, ty, tz, 0 }, sub);
        }
    } else {
        if (id != 0 or params.has_raft == 0) {
            return;
        }
        const raft_pos: Vec = only3(b_position[raft_slot]);
        const raft_vel: Vec = only3(b_position[raft_slot + 1]);
        const raft_quat: Vec = b_position[raft_slot + 2];
        const raft_angvel: Vec = only3(b_position[raft_slot + 3]);
        var total_f: Vec = splat(0);
        var total_t: Vec = splat(0);
        var total_sub: f32 = 0;
        var sample_idx: u32 = 0;
        while (sample_idx < raft_sample_count) : (sample_idx += 1) {
            const contrib: HullForce = evaluateHullSample(sample_idx, raft_pos, raft_vel, raft_quat, raft_angvel);
            total_f += contrib.force;
            total_t += contrib.torque;
            total_sub += contrib.submerged;
        }
        integrateRaft(total_f, total_t, total_sub);
    }
}

/// All 12 kernels in execution order: 9 per substep, then 3 per frame for depth sorting.
pub const kernels = [_][:0]const u8{
    "predict",
    "countCells",
    "sumCells",
    "placeInCells",
    "gather",
    "density",
    "pressure",
    "viscosity",
    "stepRaft",
    "countSlices",
    "sumSlices",
    "placeInSlices",
};

comptime {
    k.installKernels(@This());
}
