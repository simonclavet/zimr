//! life_kernels - molecule life on the GPU: particle life's particles, each one half of a molecule, a pair bound to
//! the particle whose number is one bit away (`id ^ 1`). The two halves of a molecule never feel each other; every
//! other particle feels it by the laws of particle life: for each pair of kinds one number, how much the first goes
//! after the second.
//!
//! One step is seven kernels, the neighbour grid's three (`k.grid`) and four more:
//!
//!     countCells, sumCells, placeInCells, gather
//!                    the particles are put in the order of their cells, so that neighbours lie side by side in memory
//!     link           where in the sorted order each particle's number now sits, so its partner can be found
//!     live           each particle feels its neighbours and the brush, loses some speed, and moves
//!     bond           the two halves of each molecule are put back `bond_length` apart, along the short way round
//!
//! Lengths are in reaches: 1 is the longest distance at which two particles feel each other. Times are in seconds. The
//! world has no edges: who leaves on the right comes back on the left.
//!
//! No kernel reads what another of its threads writes, and the order in a cell is always the same: the same start gives
//! the same life.
const k = @import("kompute");
const zm = @import("zm");
const _f32 = zm._f32;
const Vec = zm.Vec;
const Vec2 = zm.Vec2;
const dot = zm.dot;
const length = zm.length;
const splat2 = zm.splat2;
const life_rules = @import("life_rules.zig");
const most_kinds = life_rules.most_kinds;
/// For whoever has only the kernels.
pub const packPair = life_rules.packPair; // lint:off dead-code: re-exported for kernel host tests
const pullAt = life_rules.pullAt;

/// What the buffers have room for.
pub const most_particles: u32 = 1 << 18;
/// A wide world where each has few neighbours would have more: its cells are made larger then.
pub const most_cells: u32 = 1 << 16;
/// No particle goes faster, in reaches a second: a fifth of a reach in a step, whatever the sliders say.
pub const most_speed: f32 = 12;
/// `Params.brush_kind` of a brush that paints nothing.
pub const no_kind: u32 = most_kinds;

pub const config: k.Config = .{ .max = most_particles, .workgroup = 256 };

pub const Buffers = struct {
    /// The particles: where each one is (x, y), its kind, and a number of its own, by which one can follow it: every
    /// step puts them in another order. The lights are drawn from this.
    bodies: [most_particles]Vec,
    velocity: [most_particles]Vec2,
    /// The same two, in the order of the cells.
    sorted: [most_particles]Vec,
    sorted_velocity: [most_particles]Vec2,
    counts: [most_cells]u32,
    places: [k.grid.placesLength(most_cells, most_particles)]u32,
    /// Where in the sorted order each particle's number sits: by a particle's number, the place of its body.
    slot: [most_particles]u32,
    /// What each kind feels for each other: a row of `packPair` for every kind.
    pairs: [most_kinds * most_kinds]Vec,
};

/// Numbers alone: a uniform's vectors would need padding.
pub const Params = extern struct {
    count: u32,
    columns: u32,
    rows: u32,
    cell_width: f32,
    cell_height: f32,
    step_seconds: f32,
    /// How much of its speed a particle still has after a step.
    keep: f32,
    /// What one neighbour's whole pull does to a speed, in reaches per second, in a second.
    strength: f32,
    /// How hard a core pushes, beside a pull of 1.
    core_push: f32,
    /// How far apart the two halves of a molecule are kept.
    bond_length: f32 = 0.2 / 3.0,
    brush_x: f32 = 0,
    brush_y: f32 = 0,
    brush_radius: f32 = 1,
    /// Toward the brush, or away from it below zero.
    brush_pull: f32 = 0,
    /// Around the brush.
    brush_stir: f32 = 0,
    /// The kind it gives to whoever is under it, or `no_kind`. The sixteen numbers above are sixty-four bytes, a
    /// uniform's multiple of sixteen.
    brush_kind: u32 = no_kind,
};

pub const g = k.Globals(@This());
const params = g.uniform();
const b_bodies = g.bind(.bodies);
const b_velocity = g.bind(.velocity);
const b_sorted = g.bind(.sorted);
const b_sorted_velocity = g.bind(.sorted_velocity);
const b_slot = g.bind(.slot);
const b_pairs = g.bind(.pairs);

const cells = k.grid.CellGrid(@This(), .counts, .places, most_cells);
pub const countCells = cells.countCells;
pub const sumCells = cells.sumCells;
pub const placeInCells = cells.placeInCells;

/// The grid over a world of this size, for whoever fills `Params`.
pub fn layoutOf(count: u32, world: Vec2) k.grid.Layout {
    return k.grid.layoutFor(.{
        .particle_count = count,
        .world = world,
        .reach = 1,
        .cells_out = 2,
        .wraps = true,
        .most_cells = most_cells,
    });
}

/// The same grid, as `k.grid` asks for it.
pub fn gridOf() k.grid.Layout {
    return .{
        .particle_count = params.count,
        .columns = params.columns,
        .rows = params.rows,
        .cell_size = .{ params.cell_width, params.cell_height },
        .cells_out = 2,
        .wraps = true,
    };
}

pub fn placeOf(body: Vec) Vec2 {
    return .{ body[0], body[1] };
}

pub fn kindOf(body: Vec) u32 {
    return @trunc(body[2]);
}

/// What the particles are sorted by.
pub fn gridPosition(particle: u32) Vec2 {
    return placeOf(b_bodies[particle]);
}

/// Puts the particles in the order of their cells.
pub fn gather(slot: u32) void {
    if (slot >= params.count) {
        return;
    }
    const move: k.grid.Move = cells.move(slot, gridOf());
    b_sorted[move.to] = b_bodies[move.from];
    b_sorted_velocity[move.to] = b_velocity[move.from];
}

/// Notes where in the sorted order each particle's number sits, so that a body can find the body of its partner.
pub fn link(slot: u32) void {
    if (slot >= params.count) {
        return;
    }
    const id: u32 = @trunc(b_sorted[slot][3]);
    b_slot[id] = slot;
}

/// The pull of all its neighbours on a particle.
pub fn pullOn(particle: u32) Vec2 {
    const me: Vec = b_sorted[particle];
    const position: Vec2 = placeOf(me);
    const row: u32 = kindOf(me) * most_kinds;
    // A molecule is just two particles: the partner does not interact with me.
    const my_id: u32 = @trunc(me[3]);
    var pull: Vec2 = .{ 0, 0 };
    var near: cells.Near = cells.near(position, gridOf());
    while (near.next()) |stretch| {
        var other: u32 = stretch.first;
        while (other < stretch.end) : (other += 1) {
            const neighbour: Vec = b_sorted[other];
            // Its own other half is no neighbour of its: a molecule's two particles do not pull on each other.
            const neighbour_id: u32 = @trunc(neighbour[3]);
            if (neighbour_id == (my_id ^ 1)) {
                continue;
            }
            const toward: Vec2 = placeOf(neighbour) + stretch.shift - position;
            // A particle meets itself here: its own way is nothing, and stays nothing.
            const distance: f32 = @sqrt(dot(toward, toward) + 1e-12);
            const pair: Vec = b_pairs[row + kindOf(neighbour)];
            pull += toward * splat2(pullAt(distance, pair, params.core_push) / distance);
        }
    }
    return pull;
}

/// One step of a particle's life. It is written where the grid put it, not where it was: so neighbours in the world
/// stay neighbours in memory, and the next sort has little to do.
pub fn live(particle: u32) void {
    if (particle >= params.count) {
        return;
    }
    const me: Vec = b_sorted[particle];
    const world: Vec2 = Vec2{ params.cell_width, params.cell_height } * Vec2{ _f32(params.columns), _f32(params.rows) };
    var velocity: Vec2 = b_sorted_velocity[particle];
    velocity += pullOn(particle) * splat2(params.strength * params.step_seconds);

    // The brush, seen the short way around the world. Its touch is whole in its middle and nothing at its rim.
    const straight: Vec2 = Vec2{ params.brush_x, params.brush_y } - placeOf(me);
    const to_brush: Vec2 = straight - world * @round(straight / world);
    const away: f32 = length(to_brush) / params.brush_radius;
    const touch: f32 = @max(1 - away, 0);
    const around: Vec2 = .{ to_brush[1], -to_brush[0] };
    const swept: Vec2 = to_brush * splat2(params.brush_pull) + around * splat2(params.brush_stir);
    velocity += swept * splat2(touch / params.brush_radius * params.step_seconds);
    const is_painted: bool = touch > 0 and params.brush_kind != no_kind;
    const kind: f32 = if (is_painted) _f32(params.brush_kind) else me[2];

    velocity *= splat2(params.keep);
    velocity *= splat2(@min(1, most_speed / @max(length(velocity), 1e-6)));
    const moved: Vec2 = placeOf(me) + velocity * splat2(params.step_seconds);
    const kept: Vec2 = moved - world * @floor(moved / world);
    b_bodies[particle] = .{ kept[0], kept[1], kind, me[3] };
    b_velocity[particle] = velocity;
}

/// Keeps the two halves of molecule `molecule` `bond_length` apart, whatever their neighbours have done to them:
/// each is moved half the error, along the short way between them, so their middle stays where it was. One thread
/// does both halves of one molecule, so no thread reads what another writes. The two still never feel each other:
/// this is a bond, not a force.
pub fn bond(molecule: u32) void {
    if (molecule >= params.count / 2) {
        return;
    }
    const first_slot: u32 = b_slot[2 * molecule];
    const second_slot: u32 = b_slot[2 * molecule + 1];
    const first: Vec = b_bodies[first_slot];
    const second: Vec = b_bodies[second_slot];
    const world: Vec2 = Vec2{ params.cell_width, params.cell_height } * Vec2{ _f32(params.columns), _f32(params.rows) };
    const straight: Vec2 = placeOf(second) - placeOf(first);
    const way: Vec2 = straight - world * @round(straight / world);
    const distance: f32 = length(way);
    // If they sit on one spot, they part along a direction of their molecule's own.
    const angle: f32 = _f32(molecule) * 2.3999632;
    const aside: Vec2 = .{ @cos(angle), @sin(angle) };
    const unit: Vec2 = if (distance > 1e-5) way / splat2(distance) else aside;
    // Too far apart, and each goes toward the other; too close, and each goes away.
    const off: f32 = distance - params.bond_length;
    const first_moved: Vec2 = placeOf(first) + unit * splat2(off * 0.5);
    const second_moved: Vec2 = placeOf(second) - unit * splat2(off * 0.5);
    const first_kept: Vec2 = first_moved - world * @floor(first_moved / world);
    const second_kept: Vec2 = second_moved - world * @floor(second_moved / world);
    b_bodies[first_slot] = .{ first_kept[0], first_kept[1], first[2], first[3] };
    b_bodies[second_slot] = .{ second_kept[0], second_kept[1], second[2], second[3] };
}

/// The kernels of one step, in order. The build makes one GPU program of each, and the app runs them by these names.
pub const kernels = [_][:0]const u8{
    "countCells",
    "sumCells",
    "placeInCells",
    "gather",
    "link",
    "live",
    "bond",
};

comptime {
    k.installKernels(@This());
}
