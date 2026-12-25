//! life_kernels - particle life on the GPU: particles of a few kinds, and for each pair of kinds one number, how much
//! the first goes after the second. That is the whole law. Worms, cells and packs of hunters come by themselves.
//!
//! One step is five kernels, the neighbour grid's three (`k.grid`) and two more:
//!
//!     countCells, sumCells, placeInCells, gather
//!                    the particles are put in the order of their cells, so that neighbours lie side by side in memory
//!     live           each particle feels its neighbours and the brush, loses some speed, and moves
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
const Pair = life_rules.Pair;
const Table = life_rules.Table;
const most_kinds = life_rules.most_kinds;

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
    brush_x: f32 = 0,
    brush_y: f32 = 0,
    brush_radius: f32 = 1,
    /// Toward the brush, or away from it below zero.
    brush_pull: f32 = 0,
    /// Around the brush.
    brush_stir: f32 = 0,
    /// The kind it gives to whoever is under it, or `no_kind`.
    brush_kind: u32 = no_kind,
    /// A uniform is a multiple of sixteen bytes.
    _pad: u32 = 0,
};

pub const g = k.Globals(@This());
const params = g.uniform();
const b_bodies = g.bind(.bodies);
const b_velocity = g.bind(.velocity);
const b_sorted = g.bind(.sorted);
const b_sorted_velocity = g.bind(.sorted_velocity);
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

/// A pair as `pullAt` takes it, ready for a loop that asks it a billion times: the pull, one over the core, the
/// distance where the pull is whole, and one over the way from there to where it is nothing.
pub fn packPair(pair: Pair) Vec {
    const half_way: f32 = (pair.reach - pair.core) / 2;
    return .{ pair.pull, 1 / pair.core, pair.core + half_way, 1 / half_way };
}

/// What every kind feels for every other, as `Buffers.pairs` holds it.
pub fn packTable(table: Table) [most_kinds * most_kinds]Vec {
    var pairs: [most_kinds * most_kinds]Vec = undefined;
    for (table, 0..) |row, mine| {
        for (row, 0..) |pair, other| {
            pairs[mine * most_kinds + other] = packPair(pair);
        }
    }
    return pairs;
}

/// How hard a particle goes toward another at `distance`; below zero, away from it. Inside the core everybody pushes,
/// the closer the harder. From there the pair's own pull grows until half-way to the reach, and is nothing again at the
/// reach.
pub fn pullAt(distance: f32, pair: Vec, core_push: f32) f32 {
    const inside: f32 = @min(distance * pair[1] - 1, 0) * core_push;
    const outside: f32 = @max(1 - @abs(distance - pair[2]) * pair[3], 0) * pair[0];
    return inside + outside;
}

/// The pull of all its neighbours on a particle.
pub fn pullOn(particle: u32) Vec2 {
    const me: Vec = b_sorted[particle];
    const position: Vec2 = placeOf(me);
    const row: u32 = kindOf(me) * most_kinds;
    var pull: Vec2 = .{ 0, 0 };
    var near: cells.Near = cells.near(position, gridOf());
    while (near.next()) |stretch| {
        var other: u32 = stretch.first;
        while (other < stretch.end) : (other += 1) {
            const neighbour: Vec = b_sorted[other];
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

/// The kernels of one step, in order. The build makes one GPU program of each, and the app runs them by these names.
pub const kernels = [_][:0]const u8{
    "countCells",
    "sumCells",
    "placeInCells",
    "gather",
    "live",
};

comptime {
    k.installKernels(@This());
}
