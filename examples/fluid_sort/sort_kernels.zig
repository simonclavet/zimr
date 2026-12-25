//! sort_kernels - a fluid of 20,000 particles on the GPU, in eight kernels a step: the double density relaxation of
//! Clavet, Beaudoin and Poulin ("Particle-based viscoelastic fluid simulation", 2005), on the neighbour grid that every
//! particle demo shares (`k.grid`).
//!
//! One step, each kernel over every particle:
//!
//!     accelerate     gravity and the pointer change the velocities
//!     viscosity      particles that come together slow each other down; then each one heads where its velocity leads
//!     countCells, sumCells, placeInCells, gather
//!                    the particles are put in the order of their cells, so that neighbours lie side by side in memory
//!     density        how crowded each particle is, near and very near
//!     pressure       the crowded push each other apart and the lonely pull together; the walls keep everybody in; the
//!                    velocity is the way really made
//!
//! Lengths are pixels of the box, and a step is the unit of time: a velocity is what a particle moves in one step.
//!
//! No kernel reads what another of its threads writes, and the order in a cell is always the same: two runs of the
//! program are the same run.
//!
//! `viscosity` looks for neighbours with the grid of the step before. The particles have hardly moved since, and it
//! only takes speed away, so a neighbour missed at the edge of its reach does no harm; a second sort would cost more.
const k = @import("kompute");
const zm = @import("zm");
const _f32 = zm._f32;
const Vec2 = zm.Vec2;
const clamp = zm.clamp;
const dot = zm.dot;
const length = zm.length;
const splat2 = zm.splat2;

pub const num_particles: u32 = 20_000;
/// The box, in pixels.
pub const domain: Vec2 = .{ 900, 600 };
/// How far two particles feel each other.
pub const reach: f32 = 22;
/// How far from the pointer the particles feel it.
pub const pointer_radius: f32 = 90;

const most_cells: u32 = 4416;
/// The grid over the box. Neither changes, so the kernels have both as constants.
pub const box_grid: k.grid.Layout = k.grid.layoutFor(.{
    .particle_count = num_particles,
    .world = domain,
    .reach = reach,
    .most_cells = most_cells,
});

pub const config: k.Config = .{ .max = num_particles, .workgroup = 256 };

/// Eight buffers, which is as many as WebGPU promises a kernel.
pub const Buffers = struct {
    /// The discs are drawn from `position` and `density` (`z.FluidDiscs`).
    position: [num_particles]Vec2,
    velocity: [num_particles]Vec2,
    /// Where each particle is headed, before anything stands in its way.
    ahead: [num_particles]Vec2,
    /// `ahead`, in the order of the cells.
    sorted: [num_particles]Vec2,
    /// Where the particles of `sorted` come from.
    before: [num_particles]Vec2,
    /// How crowded each particle is: by its neighbours, and by the nearest of them.
    density: [num_particles]Vec2,
    counts: [most_cells]u32,
    /// All zeros before the first step: a grid with nobody in it.
    places: [k.grid.placesLength(most_cells, num_particles)]u32,
};

/// Numbers alone: a uniform's vectors would need padding.
pub const Params = extern struct {
    count: u32,
    /// The density at rest: above it, particles push each other apart; below it, they pull together.
    rest_density: f32,
    /// How hard they do it, and how hard the nearest push, whatever the density.
    far_stiffness: f32,
    near_stiffness: f32,
    gravity_x: f32,
    gravity_y: f32,
    viscosity: f32,
    pointer_x: f32,
    pointer_y: f32,
    /// Above zero it pushes, below zero it pulls.
    pointer_force: f32,
    /// How much of a velocity a wall takes: of what goes into it, and of what goes along it.
    wall_stop: f32,
    wall_friction: f32,
};

pub const g = k.Globals(@This());
const params = g.uniform();
const b_position = g.bind(.position);
const b_velocity = g.bind(.velocity);
const b_ahead = g.bind(.ahead);
const b_sorted = g.bind(.sorted);
const b_before = g.bind(.before);
const b_density = g.bind(.density);

const cells = k.grid.CellGrid(@This(), .counts, .places, most_cells);
pub const countCells = cells.countCells;
pub const sumCells = cells.sumCells;
pub const placeInCells = cells.placeInCells;

/// The grid as `k.grid` asks for it: over the particles that take part.
pub fn gridOf() k.grid.Layout {
    var layout: k.grid.Layout = box_grid;
    layout.particle_count = params.count;
    return layout;
}

/// What the particles are sorted by.
pub fn gridPosition(particle: u32) Vec2 {
    return b_ahead[particle];
}

pub fn accelerate(particle: u32) void {
    if (particle >= params.count) {
        return;
    }
    var velocity: Vec2 = b_velocity[particle] + Vec2{ params.gravity_x, params.gravity_y };
    const from_pointer: Vec2 = b_position[particle] - Vec2{ params.pointer_x, params.pointer_y };
    const distance: f32 = length(from_pointer);
    if (distance >= 0.5 and distance < pointer_radius) {
        const strength: f32 = params.pointer_force * (1 - distance / pointer_radius);
        velocity += from_pointer * splat2(strength / distance);
    }
    b_velocity[particle] = velocity;
}

/// Two particles that come together lose some of the speed between them, half of it each: more the faster they come,
/// never so much that they bounce.
pub fn viscosity(particle: u32) void {
    if (particle >= params.count) {
        return;
    }
    const position: Vec2 = b_position[particle];
    var velocity: Vec2 = b_velocity[particle];
    var near: cells.Near = cells.near(position, gridOf());
    while (near.next()) |stretch| {
        var other: u32 = stretch.first;
        while (other < stretch.end) : (other += 1) {
            const toward: Vec2 = b_position[other] - position;
            const squared: f32 = dot(toward, toward);
            if (squared < 0.01 or squared >= reach * reach) {
                continue;
            }
            const distance: f32 = @sqrt(squared);
            const direction: Vec2 = toward * splat2(1 / distance);
            const closing: f32 = dot(velocity - b_velocity[other], direction);
            if (closing <= 0) {
                continue;
            }
            const weight: f32 = @min(1, 2 * (1 - distance / reach));
            const lost: f32 = @min(closing, params.viscosity * weight * closing * closing);
            velocity -= direction * splat2(0.5 * lost);
        }
    }
    b_ahead[particle] = position + velocity;
}

/// Puts the particles in the order of their cells.
pub fn gather(slot: u32) void {
    if (slot >= params.count) {
        return;
    }
    const move: k.grid.Move = cells.move(slot, gridOf());
    b_sorted[move.to] = b_ahead[move.from];
    b_before[move.to] = b_position[move.from];
}

pub fn density(particle: u32) void {
    if (particle >= params.count) {
        return;
    }
    const position: Vec2 = b_sorted[particle];
    var crowd: Vec2 = .{ 0, 0 };
    var near: cells.Near = cells.near(position, gridOf());
    while (near.next()) |stretch| {
        var other: u32 = stretch.first;
        while (other < stretch.end) : (other += 1) {
            const toward: Vec2 = b_sorted[other] - position;
            const squared: f32 = dot(toward, toward);
            if (other != particle and squared < reach * reach) {
                const closeness: f32 = 1 - @sqrt(squared) / reach;
                crowd += Vec2{ closeness * closeness, closeness * closeness * closeness };
            }
        }
    }
    b_density[particle] = crowd;
}

/// Which way to push two particles at the same place. Both must agree on it: the angle comes from the two of them, and
/// the sign from who comes first.
fn anyDirection(particle: u32, other: u32) Vec2 {
    const turn: u32 = (particle +% other) *% 2654435761;
    const angle: f32 = _f32(turn % 6283) * 0.001;
    const sign: f32 = if (particle < other) 1 else -1;
    return .{ @cos(angle) * sign, @sin(angle) * sign };
}

/// The push of all its neighbours on a particle.
pub fn pushOf(particle: u32) Vec2 {
    const position: Vec2 = b_sorted[particle];
    const mine: Vec2 = b_density[particle];
    var push: Vec2 = .{ 0, 0 };
    var near: cells.Near = cells.near(position, gridOf());
    while (near.next()) |stretch| {
        var other: u32 = stretch.first;
        while (other < stretch.end) : (other += 1) {
            const toward: Vec2 = b_sorted[other] - position;
            const squared: f32 = dot(toward, toward);
            if (other == particle or squared >= reach * reach) {
                continue;
            }
            const distance: f32 = @sqrt(squared);
            const direction: Vec2 = if (distance > 0.5)
                toward * splat2(1 / distance)
            else
                anyDirection(particle, other);
            const closeness: f32 = 1 - distance / reach;
            const both: Vec2 = mine + b_density[other];
            const far: f32 = params.far_stiffness * (both[0] - 2 * params.rest_density);
            const nearest: f32 = params.near_stiffness * both[1];
            push -= direction * splat2(0.5 * closeness * (far + nearest * closeness));
        }
    }
    return push;
}

/// Where each particle ends the step, and the velocity that brought it there.
pub fn pressure(particle: u32) void {
    if (particle >= params.count) {
        return;
    }
    var position: Vec2 = b_sorted[particle] + pushOf(particle);
    // Within a reach of a wall it is eased away from it. The wall itself stops each particle at a slightly different
    // place, or all those it stops would stand in one line.
    const past_low: Vec2 = @max(splat2(reach) - position, splat2(0));
    const past_high: Vec2 = @max(position - (domain - splat2(reach)), splat2(0));
    position += (past_low - past_high) * splat2(0.25);
    const uneven: Vec2 = .{ _f32(particle % 7) * 0.4, _f32((particle / 7) % 7) * 0.4 };
    const low: Vec2 = splat2(1.5) + uneven;
    const kept: Vec2 = clamp(position, low, domain - low);

    var velocity: Vec2 = kept - b_before[particle];
    inline for (0..2) |axis| {
        const stopped_by: f32 = kept[axis] - position[axis];
        if (stopped_by != 0) {
            const goes_into_the_wall: bool = velocity[axis] * stopped_by < 0;
            if (goes_into_the_wall) {
                velocity[axis] *= 1 - params.wall_stop;
            }
            velocity[1 - axis] *= 1 - params.wall_friction;
        }
    }
    const speed: f32 = length(velocity);
    const most_speed: f32 = 40;
    if (speed > most_speed) {
        velocity *= splat2(most_speed / speed);
    }
    b_position[particle] = kept;
    b_velocity[particle] = velocity;
}

/// The kernels of one step, in order. The build makes one GPU program of each, and the app runs them by these names.
pub const kernels = [_][:0]const u8{
    "accelerate",
    "viscosity",
    "countCells",
    "sumCells",
    "placeInCells",
    "gather",
    "density",
    "pressure",
};

comptime {
    k.installKernels(@This());
}
