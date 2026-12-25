//! life_kernels_3d - particle life in a room. Every kind feels for every other what it feels in the flat world, by the
//! same law (`life_rules.pullAt`), but from all sides.
//!
//! One step is five kernels, as in `life_kernels.zig`, with the neighbour grid of a room (`k.room_grid`):
//!
//!     countCells, sumCells, placeInCells, gather
//!                    the particles are put in the order of their cells
//!     live           each particle feels its neighbours, loses some speed, and moves
//!
//! What can be seen through has to be drawn from the back to the front. So for every picture three more put the
//! particles in order once again, by a grid that is a single row of thin slices, from the far end of the room to the
//! near one:
//!
//!     countSlices, sumSlices, placeInSlices
//!
//! Lengths are in reaches: 1 is the longest distance at which two particles feel each other. Times are in seconds. The
//! room has no walls: who leaves on one side comes back on the other.
const k = @import("kompute");
const zm = @import("zm");
const _f32 = zm._f32;
const Vec = zm.Vec;
const Vec2 = zm.Vec2;
const dot3 = zm.dot3;
const length3 = zm.length3;
const splat = zm.splat;
const lerp = zm.lerp;
const life_rules = @import("life_rules.zig");
const most_kinds = life_rules.most_kinds;
const pullAt = life_rules.pullAt;

/// This file, for a struct in it that has a name of its own for what the file calls `g`.
const file = @This();

/// What the buffers have room for.
pub const most_particles: u32 = 1 << 17;
/// A wide room where each has few neighbours would have more: its cells are made larger then.
pub const most_cells: u32 = 1 << 17;
/// How finely a picture's particles are told apart by their distance.
const slice_count: u32 = 1 << 13;
/// How far a particle looks for its nearest, to know which side of it is outside.
const skin: f32 = 0.5;

pub const config: k.Config = .{ .max = most_particles, .workgroup = 256 };

pub const Buffers = struct {
    /// The particles: where each one is (x, y, z), and its kind.
    bodies: [most_particles]Vec,
    /// How each one goes (x, y, z), and how lively it has been: its speed, smoothed over the last while.
    velocity: [most_particles]Vec,
    /// Which way is out, for one that sits on the skin of a blob: away from its nearest. The longer the more to one
    /// side they are, up to 1; nothing in the middle of a blob. The fourth says how crowded it is there.
    facing: [most_particles]Vec,
    /// The first two, in the order of the cells.
    sorted: [most_particles]Vec,
    sorted_velocity: [most_particles]Vec,
    /// The grid's own. For a picture, when the steps are done, the slices' own: from `first_drawn` on, `places` then
    /// has the particles' numbers, the farthest first.
    counts: [most_cells]u32,
    places: [k.room_grid.placesLength(most_cells, most_particles)]u32,
    /// What each kind feels for each other: a row of `life_rules.packPair` for every kind.
    pairs: [most_kinds * most_kinds]Vec,
};

/// Where the particles' numbers begin in `Buffers.places`.
pub const first_drawn: u32 = most_cells + 1;

/// Numbers alone: a uniform's vectors would need padding.
pub const Params = extern struct {
    count: u32,
    /// The room is as deep as it is wide: so many cells both ways, and so many up.
    columns: u32,
    rows: u32,
    cell_width: f32,
    cell_height: f32,
    step_seconds: f32,
    /// How much of its speed a particle still has after a step.
    keep: f32,
    /// How much of its liveliness is still what it was before the step.
    remember: f32,
    /// What one neighbour's whole pull does to a speed, in reaches per second, in a second.
    strength: f32,
    /// How hard a core pushes, beside a pull of 1.
    core_push: f32,
    /// The room's speed of light, in reaches a second.
    top_speed: f32,
    /// For the picture: what it has in its middle, and which way it looks.
    center_x: f32 = 0,
    center_y: f32 = 0,
    center_z: f32 = 0,
    look_x: f32 = 0,
    look_y: f32 = 0,
    look_z: f32 = -1,
    /// A uniform's size is a multiple of 16 bytes.
    _pad0: u32 = 0,
    _pad1: u32 = 0,
    _pad2: u32 = 0,
};

pub const g = k.Globals(@This());
const params = g.uniform();
const b_bodies = g.bind(.bodies);
const b_velocity = g.bind(.velocity);
const b_facing = g.bind(.facing);
const b_sorted = g.bind(.sorted);
const b_sorted_velocity = g.bind(.sorted_velocity);
const b_pairs = g.bind(.pairs);

const cells = k.room_grid.CellGrid(@This(), .counts, .places, most_cells);
pub const countCells = cells.countCells;
pub const sumCells = cells.sumCells;
pub const placeInCells = cells.placeInCells;

/// The grid over a room of this size, for whoever fills `Params`.
pub fn layoutOf(count: u32, room: Vec) k.room_grid.Layout {
    return k.room_grid.layoutFor(.{
        .particle_count = count,
        .world = room,
        .reach = 1,
        .cells_out = 2,
        .wraps = true,
        .most_cells = most_cells,
    });
}

/// The same grid, as `k.room_grid` asks for it.
pub fn gridOf() k.room_grid.Layout {
    return .{
        .particle_count = params.count,
        .columns = params.columns,
        .rows = params.rows,
        .layers = params.columns,
        .cell_size = .{ params.cell_width, params.cell_height, params.cell_width, 1 },
        .cells_out = 2,
        .wraps = true,
    };
}

/// The room's size. The fourth number is one, so that one can divide by it.
fn roomSize() Vec {
    const width: f32 = params.cell_width * _f32(params.columns);
    return .{ width, params.cell_height * _f32(params.rows), width, 1 };
}

pub fn kindOf(body: Vec) u32 {
    return @trunc(body[3]);
}

/// The first three numbers of `v`, and nothing in the fourth.
fn only3(v: Vec) Vec {
    return .{ v[0], v[1], v[2], 0 };
}

/// What the particles are sorted by.
pub fn gridPosition(particle: u32) Vec {
    return b_bodies[particle];
}

/// Puts the particles in the order of their cells.
pub fn gather(slot: u32) void {
    if (slot >= params.count) {
        return;
    }
    const move: k.room_grid.Move = cells.move(slot, gridOf());
    b_sorted[move.to] = b_bodies[move.from];
    b_sorted_velocity[move.to] = b_velocity[move.from];
}

/// What a particle's neighbours are to it.
pub const Felt = struct {
    pull: Vec,
    /// The way to its nearest, all in all, the nearer the weightier, and the weight of them all.
    toward_nearest: Vec,
    crowd: f32,
};

/// All that a particle feels of its neighbours.
pub fn feel(particle: u32) Felt {
    const me: Vec = b_sorted[particle];
    const row: u32 = kindOf(me) * most_kinds;
    var felt: Felt = .{ .pull = splat(0), .toward_nearest = splat(0), .crowd = 0 };
    var near: cells.Near = cells.near(me, gridOf());
    while (near.next()) |stretch| {
        // Where I am, seen from the stretch's side of the seam.
        const position: Vec = me - stretch.shift;
        var other: u32 = stretch.first;
        while (other < stretch.end) : (other += 1) {
            const neighbour: Vec = b_sorted[other];
            const toward: Vec = only3(neighbour - position);
            // A particle meets itself here: its own way is nothing, and stays nothing.
            const distance: f32 = @sqrt(dot3(toward, toward) + 1e-12);
            const pair: Vec = b_pairs[row + kindOf(neighbour)];
            felt.pull += toward * splat(pullAt(distance, pair, params.core_push) / distance);
            const nearness: f32 = @max(1 - distance / skin, 0);
            felt.toward_nearest += toward * splat(nearness);
            felt.crowd += nearness;
        }
    }
    return felt;
}

/// One step of a particle's life. It is written where the grid put it, not where it was: so neighbours in the room stay
/// neighbours in memory, and the next sort has little to do.
pub fn live(particle: u32) void {
    if (particle >= params.count) {
        return;
    }
    const me: Vec = b_sorted[particle];
    const before: Vec = b_sorted_velocity[particle];
    const felt: Felt = feel(particle);
    var velocity: Vec = only3(before) + felt.pull * splat(params.strength * params.step_seconds);
    velocity *= splat(params.keep);
    // Nobody goes faster than the top speed, and the nearer to it, the harder it is to gain some more.
    velocity /= splat(@sqrt(1 + dot3(velocity, velocity) / (params.top_speed * params.top_speed)));
    const moved: Vec = me + velocity * splat(params.step_seconds);
    const size: Vec = roomSize();
    const kept: Vec = moved - size * @floor(moved / size);
    const lively: f32 = lerp(length3(velocity), before[3], params.remember);
    b_bodies[particle] = .{ kept[0], kept[1], kept[2], me[3] };
    b_velocity[particle] = .{ velocity[0], velocity[1], velocity[2], lively };

    // On a flat skin, the nearest are 0.3 of their distance to one side, all in all.
    const outward: Vec = felt.toward_nearest * splat(-1 / (0.3 * skin * felt.crowd));
    const facing: Vec = outward * splat(1 / @max(1, length3(outward)));
    b_facing[particle] = .{ facing[0], facing[1], facing[2], felt.crowd };
}

/// The particles by how far away they are in the picture: a grid of one row, along the way one looks, the farthest
/// first.
const Slices = struct {
    pub const g = file.g;

    /// Half the way through the room, from corner to corner.
    fn halfWay() f32 {
        return length3(roomSize()) / 2;
    }

    pub fn gridOf() k.grid.Layout {
        return .{
            .particle_count = params.count,
            .columns = slice_count,
            .rows = 1,
            .cell_size = .{ 2 * halfWay() / _f32(slice_count), 1 },
            .cells_out = 1,
            .wraps = false,
        };
    }

    pub fn gridPosition(particle: u32) Vec2 {
        // The room has no end, so a particle is in many places, a room apart. It is drawn where it is nearest to the
        // middle of the picture.
        const size: Vec = roomSize();
        const straight: Vec = b_bodies[particle] - Vec{ params.center_x, params.center_y, params.center_z, 0 };
        const from_center: Vec = straight - size * @round(straight / size);
        const look: Vec = .{ params.look_x, params.look_y, params.look_z, 0 };
        return .{ halfWay() - dot3(from_center, look), 0 };
    }
};
const slices = k.grid.CellGrid(Slices, .counts, .places, most_cells);
pub const countSlices = slices.countCells;
pub const sumSlices = slices.sumCells;
pub const placeInSlices = slices.placeInCells;

/// The kernels of one step, in order, and then those of a picture. The build makes one GPU program of each, and the app
/// runs them by these names.
pub const kernels = [_][:0]const u8{
    "countCells",
    "sumCells",
    "placeInCells",
    "gather",
    "live",
    "countSlices",
    "sumSlices",
    "placeInSlices",
};

comptime {
    k.installKernels(@This());
}
