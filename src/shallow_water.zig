//! shallow_water.zig - water that runs over any ground: rivers, rapids, falls, dams and floods, on a grid of cells.
//!
//! WHAT IT COMPUTES
//!
//! Water in a river is wide and shallow: over its few decimetres of depth it moves nearly as one. The shallow water
//! equations use that. Instead of a full volume of fluid they keep three numbers for each column of water, seen from
//! above: how deep it is, and how fast it goes along x and along y. Two laws tie them together.
//!
//!   CONTINUITY. Water is neither made nor lost: a column rises by what flows in through its four sides, less what
//!   flows out.
//!
//!       d(depth)/dt = -d(depth * u)/dx - d(depth * v)/dy
//!
//!   MOMENTUM. Water speeds up toward where its surface lies lower, takes its speed along with it, and is slowed by the
//!   bed it runs over.
//!
//!       du/dt = - u du/dx - v du/dy            (its speed travels with it)
//!               - g d(level)/dx                (down the slope of the surface; level = bed + depth)
//!               - drag * speed * u / depth     (the rough bed)
//!               + stirring * (d2u/dx2 + d2u/dy2)   (small whirls mix neighbours)
//!
//! Nothing in them knows of rocks, eddies or rapids. A rock is ground that stands higher than the water. The pillow
//! before it, the quiet eddy that turns behind it, the smooth tongue between two rocks, the standing waves under a
//! drop and the hydraulic jump at its foot all come out of the two laws by themselves.
//!
//! WHERE THE NUMBERS LIE
//!
//! Depth is known in the middle of a cell. Speed is known on the sides, where water crosses from one cell to the next:
//! `speed_x[i]` on the low-x side of cell `i`, and `speed_y[i]` on its low-y side. This staggered layout needs no
//! averaging for the two terms that matter most, the slope of the surface and the flow through a side, and keeps a
//! lake over an uneven bed perfectly still.
//!
//!                 speed_y[north]
//!              +--------^--------+
//!              |                 |
//!   speed_x[i] >     depth[i]    > speed_x[i + 1]
//!              |                 |
//!              +--------^--------+
//!                 speed_y[i]
//!
//! STEEP GROUND
//!
//! Between two cells the higher of the two beds is a sill. Only water above the sill can cross it, so `overSill`
//! measures both surfaces from there. Over a cliff the lower surface is far under the sill and counts as zero: the
//! water is driven by its own depth on the edge, as over a weir, and never by the height of the cliff. That one maximum
//! is what makes dry ground, dams, ledges and falls work without a special case. The scheme is the one of Stelling and
//! Duinmeijer, "A staggered conservative scheme for every Froude number in rapidly varied shallow water flows" (2003).
//!
//! WHICH CELLS THERE ARE
//!
//! A river is long and winds, and the rectangle around it is mostly dry land. So each row of cells keeps only the
//! stretch, from its first to its last cell, that can ever hold water (`Extent`). The rows lie one after the other in
//! one array for each quantity.

const std = @import("std");
const Allocator = std.mem.Allocator;
const expect = std.testing.expect;
const expectApproxEqAbs = std.testing.expectApproxEqAbs;
const testing_allocator = std.testing.allocator;

const zm = @import("zm");
const Vec2 = zm.Vec2;
const _f32 = zm._f32;
const _i32 = zm._i32;
const _u32 = zm._u32;
const _usize = zm._usize;
const clamp = zm.clamp;
const clamp01 = zm.clamp01;
const maxInt = zm.maxInt;
const minInt = zm.minInt;
const splat2 = zm.splat2;
const sqrt = zm.sqrt;

/// How the water behaves. The defaults are a mountain river over boulders and gravel.
pub const Behavior = struct {
    gravity_mps2: f32 = 9.81,
    /// How rough the bed is: the friction on it is this times the square of the speed. A canal has 0.003, a river over
    /// gravel 0.01, and one between boulders 0.03 and more. On a steady slope the water runs at
    /// `sqrt(gravity * depth * slope / bed_drag)`.
    bed_drag: f32 = 0.025,
    /// How strongly whirls too small for the grid mix the speeds of neighbouring cells, in square meters per second.
    /// Kept low so shear layers behind boulders and in side coves roll into lively eddies instead of smearing out.
    stirring_m2ps: f32 = 0.008,
    /// Optional bounded vorticity confinement strength (default 0.0 to avoid pinching narrow twin boulder wakes).
    eddy_confinement: f32 = 0.0,
    /// A film thinner than this does not flow, in meters.
    film_m: f32 = 0.004,
    /// No water runs faster than this, in meters per second.
    fastest_mps: f32 = 9.0,
    /// White water (energetic aerated boil): how much a meter of lost height makes, and how long it lasts, in seconds.
    white_per_loss: f32 = 5.0,
    white_lasts_s: f32 = 1.9,
    /// Long-lived lacy surface foam trails fed by white boil and eddy-line shear, tracing eddies and V-shoulders.
    lace_lasts_s: f32 = 6.5,
    lace_from_white: f32 = 0.11,
    lace_from_shear: f32 = 0.045,
    /// A loss of height smaller than this, for each meter that the water goes, makes no white water.
    quiet_loss: f32 = 0.08,
    /// Where the moving part of a river borders on the part that stands still, its water is led back to its calm level
    /// (`ShallowWater.calm`): within so many meters of the border, and in about so many seconds right at it.
    border_m: f32 = 6.0,
    border_calms_s: f32 = 0.4,
    /// No water stands deeper than this, in meters; what is over it is lost. No river of a game comes near it. It
    /// bounds what a mistake elsewhere can do, for the time step has to be the shorter the deeper the water is.
    deepest_m: f32 = 8.0,
};

/// The cells of one row that can hold water: from `first` up to but not including `past`, along x.
pub const Extent = struct {
    first: i32,
    past: i32,

    pub const empty: Extent = .{ .first = 0, .past = 0 };

    fn isEmpty(extent: Extent) bool {
        return extent.past <= extent.first;
    }
};

/// A cell that water comes into from outside, such as the upper end of a river: so many meters of depth in a second.
pub const Spring = struct {
    cell: u32,
    rises_mps: f32,
};

/// A cell whose surface is held at a level, such as the lake at the lower end of a river.
pub const Shore = struct {
    cell: u32,
    level_m: f32,
};

/// What the water is like at a place.
pub const Water = struct {
    /// How deep it is, in meters, and 0 where the ground is dry.
    depth_m: f32 = 0.0,
    /// The height of the surface, in meters.
    level_m: f32 = 0.0,
    /// How it moves, in meters per second.
    velocity: Vec2 = .{ 0.0, 0.0 },
    /// How much the surface rises for each meter along x and along y.
    slope: Vec2 = .{ 0.0, 0.0 },
    /// Energetic aerated boil foam from 0 (clear) to 1 (full whitewater boil).
    white: f32 = 0.0,
    /// Long-lived lacy surface foam trails (0..1) tracing V-shoulders and swirling eddy lines.
    lace: f32 = 0.0,
};

/// One row as it is kept: `offset` is where its cell number `first` lies in the arrays.
pub const Row = struct {
    /// The cells that may hold water.
    active: Extent,
    /// The first cell that is kept. A few cells of dry wall lie on both sides of the active ones, so that a cell can
    /// look at its neighbours without asking whether there are any.
    first: i32,
    count: u32,
    offset: u32,

    /// What to add to an x to have the place of that cell in the arrays.
    pub fn shift(row: Row) i32 {
        return _i32(row.offset) - row.first;
    }
};

/// How many rows of wall lie below the first active row and above the last, and cells beside the active ones.
const margin: i32 = 3;
/// How high the ground of a cell of wall is: more than any water.
const wall_m: f32 = 1.0e6;

/// The mean of two slopes that never overshoots: 0 where they point opposite ways, and near the smaller of the two
/// where they differ much (van Leer). With it, speeds are carried along to second order, so that an eddy keeps its
/// edge for many meters, and a sharp front still makes no ripples of its own.
fn gentleSlope(before: f32, after: f32) f32 {
    const product: f32 = before * after;
    return if (product <= 0.0) 0.0 else 2.0 * product / (before + after);
}

/// How deep the water with its surface at `level` stands over a sill.
fn overSill(level: f32, sill: f32) f32 {
    return @max(level - sill, 0.0);
}

/// The speed that crosses between two values of it, `low` and `high`, carried by `flow`: the one on the side that the
/// flow comes from, and half a cell of its slope. `under` and `over` lie beyond them.
fn carried(
    flow: f32,
    under: f32,
    low: f32,
    high: f32,
    over: f32,
) f32 {
    return if (flow >= 0.0)
        low + 0.5 * gentleSlope(low - under, high - low)
    else
        high - 0.5 * gentleSlope(high - low, over - high);
}

/// How many numbers a cell has: the arrays of `ShallowWater` lie one after the other in one allocation.
const array_count: usize = 12;

/// A body of water over its ground.
pub const ShallowWater = struct {
    /// The side of a cell, in meters.
    cell_m: f32,
    behavior: Behavior,
    /// The y of the first row in `rows`.
    first_y: i32,
    rows: []Row,

    /// The height of the ground in the middle of each cell, in meters.
    bed: []f32,
    /// How deep the water stands on it, in meters.
    depth: []f32,
    /// The speed through the low-x side and the low-y side of each cell, in meters per second.
    speed_x: []f32,
    speed_y: []f32,
    /// What flows through those sides, in square meters per second: the speed times the depth that crosses the sill.
    flow_x: []f32,
    flow_y: []f32,
    /// Energetic aerated boil foam, from 0 to 1.
    white: []f32,
    /// Long-lived lacy foam streaks tracing eddy seams and V-shoulders, from 0 to 1.
    lace: []f32,
    /// Cell-centered discrete vertical vorticity `dv/dx - du/dy` (1/s) for eddy confinement and shear lace.
    curl: []f32,
    /// How deep the water stands when all of it runs and nobody troubles it, in meters: the mean of the last seconds
    /// of `settle`, which make up for the waves and the eddies that come and go. It says something once `knows_calm`.
    calm: []f32,
    knows_calm: bool = false,
    /// Where a step writes what replaces an array of the ones above.
    next_x: []f32,
    next_y: []f32,

    springs: []Spring = &.{},
    shores: []Shore = &.{},

    /// Dry ground with room for water in `extents`, the first of which is the row `first_y`. All of the ground is wall
    /// until `setBed` says otherwise. The arrays belong to the caller, who frees them with `deinit`.
    pub fn init(
        gpa: Allocator,
        cell_m: f32,
        behavior: Behavior,
        first_y: i32,
        extents: []const Extent,
    ) Allocator.Error!ShallowWater {
        const row_count: usize = extents.len + 2 * _usize(margin);
        const rows: []Row = try gpa.alloc(Row, row_count);
        errdefer gpa.free(rows);
        var cell_count: u32 = 0;
        for (rows, 0..) |*row, number| {
            const middle: i32 = _i32(number) - margin;
            // A cell looks two rows down and up, so a row is kept as far as the active cells of its neighbours reach.
            var first: i32 = maxInt(i32);
            var past: i32 = minInt(i32);
            var near: i32 = @max(middle - margin, 0);
            while (near <= @min(middle + margin, _i32(extents.len) - 1)) : (near += 1) {
                const extent: Extent = extents[_usize(near)];
                if (!extent.isEmpty()) {
                    first = @min(first, extent.first - margin);
                    past = @max(past, extent.past + margin);
                }
            }
            const is_inside: bool = middle >= 0 and middle < extents.len;
            const count: u32 = if (past > first) _u32(past - first) else 0;
            row.* = .{
                .active = if (is_inside) extents[_usize(middle)] else .empty,
                .first = if (count > 0) first else 0,
                .count = count,
                .offset = cell_count,
            };
            cell_count += count;
        }

        const all: []f32 = try gpa.alloc(f32, array_count * cell_count);
        @memset(all, 0.0);
        const water: ShallowWater = .{
            .cell_m = cell_m,
            .behavior = behavior,
            .first_y = first_y - margin,
            .rows = rows,
            .bed = all[0..cell_count],
            .depth = all[cell_count..][0..cell_count],
            .speed_x = all[2 * cell_count ..][0..cell_count],
            .speed_y = all[3 * cell_count ..][0..cell_count],
            .flow_x = all[4 * cell_count ..][0..cell_count],
            .flow_y = all[5 * cell_count ..][0..cell_count],
            .white = all[6 * cell_count ..][0..cell_count],
            .next_x = all[7 * cell_count ..][0..cell_count],
            .next_y = all[8 * cell_count ..][0..cell_count],
            .calm = all[9 * cell_count ..][0..cell_count],
            .lace = all[10 * cell_count ..][0..cell_count],
            .curl = all[11 * cell_count ..][0..cell_count],
        };
        @memset(water.bed, wall_m);
        return water;
    }

    pub fn deinit(water: *ShallowWater, gpa: Allocator) void {
        gpa.free(water.bed.ptr[0 .. array_count * water.bed.len]);
        gpa.free(water.rows);
        gpa.free(water.springs);
        gpa.free(water.shores);
        water.* = undefined;
    }

    /// Where the cell (`x`, `y`) lies in the arrays, or null where it can hold no water.
    pub fn cellAt(water: *const ShallowWater, x: i32, y: i32) ?u32 {
        const number: i32 = y - water.first_y;
        if (number < 0 or number >= water.rows.len) {
            return null;
        }
        const row: Row = water.rows[_usize(number)];
        return if (x >= row.active.first and x < row.active.past) _u32(row.shift() + x) else null;
    }

    /// The rows that hold cells: the first, and the one past the last.
    pub fn rowRange(water: *const ShallowWater) Extent {
        return .{ .first = water.first_y + margin, .past = water.first_y + _i32(water.rows.len) - margin };
    }

    /// The cells of a row that may hold water.
    pub fn extentOf(water: *const ShallowWater, y: i32) Extent {
        const number: i32 = y - water.first_y;
        return if (number < 0 or number >= water.rows.len) .empty else water.rows[_usize(number)].active;
    }

    /// Changes the ground of a cell: of the land when the water is made, and later where somebody digs or builds. The
    /// water that stands there goes up or down with it, and runs off or in by itself.
    pub fn setBed(water: *ShallowWater, x: i32, y: i32, height_m: f32) void {
        const cell: u32 = water.cellAt(x, y) orelse return;
        water.bed[cell] = height_m;
    }

    /// Fills a cell up to a level, for a start that is near to how the water will settle.
    pub fn fillTo(water: *ShallowWater, x: i32, y: i32, level_m: f32) void {
        const cell: u32 = water.cellAt(x, y) orelse return;
        water.depth[cell] = @max(level_m - water.bed[cell], 0.0);
    }

    /// Sets the water of a cell going, for a start that is near to how it will settle: a river that has to fill from
    /// its upper end takes minutes.
    pub fn setGoing(water: *ShallowWater, x: i32, y: i32, velocity: Vec2) void {
        const cell: u32 = water.cellAt(x, y) orelse return;
        water.speed_x[cell] = velocity[0];
        water.speed_y[cell] = velocity[1];
    }

    /// The longest time step in which water `deepest_m` deep stays stable: no wave may cross more than a cell.
    pub fn longestStep(water: *const ShallowWater, deepest_m: f32, fastest_mps: f32) f32 {
        const wave_mps: f32 = sqrt(water.behavior.gravity_mps2 * deepest_m);
        return 0.7 * water.cell_m / (wave_mps + fastest_mps);
    }

    /// Lets the water of the rows in `range` flow for a moment. The water of the other rows stands frozen as it is, and
    /// still feeds and takes what crosses the border. So a long river costs only the reach that somebody is near.
    ///
    /// Water that is deeper or faster than usual sends its waves farther in a moment. Where one would cross more than
    /// a cell, the moment is cut in as many parts as it takes, so that no depth of water can make the numbers explode.
    pub fn step(water: *ShallowWater, range: Extent, delta_seconds: f32) void {
        const low: usize = _usize(clamp(range.first - water.first_y, margin, _i32(water.rows.len) - margin));
        const high: usize = _usize(clamp(range.past - water.first_y, _i32(low), _i32(water.rows.len) - margin));
        const from_cell: usize = water.rows[low].offset;
        const past_cell: usize = water.rows[high].offset;
        var deepest_m: f32 = 0.0;
        for (water.depth[from_cell..past_cell]) |depth_m| {
            deepest_m = @max(deepest_m, depth_m);
        }
        var fastest_mps: f32 = 0.0;
        for (water.speed_x[from_cell..past_cell], water.speed_y[from_cell..past_cell]) |u, v| {
            fastest_mps = @max(fastest_mps, @abs(u), @abs(v));
        }
        const wave_mps: f32 = sqrt(water.behavior.gravity_mps2 * deepest_m);
        const crosses_cell_s: f32 = water.cell_m / @max(wave_mps + fastest_mps, 0.1);
        const cells_crossed: u32 = @ceil(delta_seconds / crosses_cell_s);
        const part_count: u32 = @max(cells_crossed, 1);
        for (0..part_count) |_| {
            water.stepOnce(low, high, delta_seconds / _f32(part_count));
        }
    }

    /// `step` for the rows from `low` up to but not including `high`, counted from the first row that is kept.
    fn stepOnce(water: *ShallowWater, low: usize, high: usize, delta_seconds: f32) void {
        if (low >= high) {
            return;
        }
        // Compute discrete cell vorticity across active rows plus one halo row on each side so `pushRow` can take
        // centered vorticity-magnitude gradients without reading stale curl across borders.
        const curl_low: usize = low - 1;
        const curl_high: usize = high + 1;
        for (curl_low..curl_high) |number| {
            water.computeCurlRow(number);
        }
        for (low..high) |number| {
            water.pushRow(number, delta_seconds);
        }
        for (low..high) |number| {
            const row: Row = water.rows[number];
            if (row.active.isEmpty()) {
                continue;
            }
            const from: usize = _usize(row.shift() + row.active.first);
            const past: usize = _usize(row.shift() + row.active.past);
            @memcpy(water.speed_x[from..past], water.next_x[from..past]);
            @memcpy(water.speed_y[from..past], water.next_y[from..past]);
            water.crossSills(number);
        }
        for (low..high) |number| {
            water.keepFromRunningDry(number, delta_seconds);
        }
        for (low..high) |number| {
            water.moveRow(number, delta_seconds);
        }
        // The springs and shores of the rows that move. Where the water stands still nothing carries away what a spring
        // brings, so a spring that ran there would pile it up, and let it go all at once when the row moves again.
        const from_cell: u32 = water.rows[low].offset;
        const past_cell: u32 = water.rows[high].offset;
        for (water.springs) |spring| {
            if (spring.cell >= from_cell and spring.cell < past_cell) {
                water.depth[spring.cell] += spring.rises_mps * delta_seconds;
            }
        }
        for (water.shores) |shore| {
            if (shore.cell >= from_cell and shore.cell < past_cell) {
                water.depth[shore.cell] = @max(shore.level_m - water.bed[shore.cell], 0.0);
            }
        }
        water.calmBorders(low, high, delta_seconds);
    }

    /// Computes discrete cell-centered vertical vorticity `dv/dx - du/dy` (1/s) on wet cells of `number`.
    /// Dry cells stay 0 so walls never inject spurious vorticity.
    fn computeCurlRow(water: *ShallowWater, number: usize) void {
        const row: Row = water.rows[number];
        if (row.active.isEmpty()) {
            return;
        }
        const own: i32 = row.shift();
        const to_south: i32 = water.rows[number - 1].shift() - own;
        const to_north: i32 = water.rows[number + 1].shift() - own;
        const film_m: f32 = water.behavior.film_m;
        const inv_two_dx: f32 = 0.5 / water.cell_m;
        const depth: []const f32 = water.depth;
        const u: []const f32 = water.speed_x;
        const v: []const f32 = water.speed_y;

        var x: i32 = row.active.first;
        while (x < row.active.past) : (x += 1) {
            const here: usize = _usize(own + x);
            if (depth[here] <= film_m) {
                water.curl[here] = 0.0;
                continue;
            }
            const west: usize = here - 1;
            const east: usize = here + 1;
            const south: usize = _usize(own + x + to_south);
            const north: usize = _usize(own + x + to_north);
            const v_east: f32 = 0.5 * (v[east] + v[north + 1]);
            const v_west: f32 = 0.5 * (v[west] + v[north - 1]);
            const u_north: f32 = 0.5 * (u[north] + u[north + 1]);
            const u_south: f32 = 0.5 * (u[south] + u[south + 1]);
            water.curl[here] = (v_east - v_west - u_north + u_south) * inv_two_dx;
        }
    }

    /// Leads the water back to its calm depth near a border between rows that move and those that stand still.
    ///
    /// What crosses such a border on the frozen side is what crossed it at the moment when that row froze: a little
    /// more than usual, or a little less, as the waves went just then. It stays so for as long as the row is frozen. A
    /// reach that always gets more than it gives fills up without end. So the depth is held at both borders, and
    /// what flows through between them finds its own measure, as in a canal between two lakes. The upper and lower ends
    /// of the river itself are no such borders.
    fn calmBorders(
        water: *ShallowWater,
        low: usize,
        high: usize,
        delta_seconds: f32,
    ) void {
        if (!water.knows_calm) {
            return;
        }
        const behavior: Behavior = water.behavior;
        const border_rows: usize = @ceil(behavior.border_m / water.cell_m);
        const most_share: f32 = @min(delta_seconds / behavior.border_calms_s, 1.0);
        const has_frozen_below: bool = low > _usize(margin);
        const has_frozen_above: bool = high < water.rows.len - _usize(margin);
        for (0..@min(border_rows, high - low)) |away| {
            const share: f32 = most_share * (1.0 - _f32(away) / _f32(border_rows));
            if (has_frozen_below) {
                water.calmRow(low + away, share);
            }
            if (has_frozen_above) {
                water.calmRow(high - 1 - away, share);
            }
        }
    }

    /// Brings the depth of a row's cells nearer to the calm one, by a `share` of what lies between.
    fn calmRow(water: *ShallowWater, number: usize, share: f32) void {
        const row: Row = water.rows[number];
        const kept: usize = row.offset;
        const depth: []f32 = water.depth[kept..][0..row.count];
        const calm: []const f32 = water.calm[kept..][0..row.count];
        for (depth, calm) |*depth_m, calm_m| {
            depth_m.* += share * (calm_m - depth_m.*);
        }
    }

    /// Momentum: the new speed through the two low sides of every cell of a row, written to `next_x` and `next_y`.
    ///
    /// Both sides follow the same law, with x and y in each other's place. For the low-x side of cell `i`, between
    /// the cells `i - 1` and `i`, what the water carries along is the sum over the four sides of the square around that
    /// side, whose own middle has the speed `u`:
    ///
    ///     what flows out through a side of the square * (the speed there - u)
    ///
    /// divided by the water in the square. Written with `- u` it conserves momentum and yet needs no change of depth.
    fn pushRow(water: *ShallowWater, number: usize, delta_seconds: f32) void {
        const row: Row = water.rows[number];
        const behavior: Behavior = water.behavior;
        const steps_per_cell: f32 = delta_seconds / water.cell_m;
        const pull: f32 = behavior.gravity_mps2 * steps_per_cell;
        const mixing: f32 = behavior.stirring_m2ps * delta_seconds / (water.cell_m * water.cell_m);
        const drag: f32 = behavior.bed_drag * delta_seconds;
        const inv_dx: f32 = 1.0 / water.cell_m;
        const conf_coeff: f32 = behavior.eddy_confinement * water.cell_m * delta_seconds;
        const conf_max_dv: f32 = 2.5 * delta_seconds;

        const own: i32 = row.shift();
        const to_south: i32 = water.rows[number - 1].shift() - own;
        const to_far_south: i32 = water.rows[number - 2].shift() - own;
        const to_north: i32 = water.rows[number + 1].shift() - own;
        const to_far_north: i32 = water.rows[number + 2].shift() - own;

        const bed: []const f32 = water.bed;
        const depth: []const f32 = water.depth;
        const u: []const f32 = water.speed_x;
        const v: []const f32 = water.speed_y;
        const flow_x: []const f32 = water.flow_x;
        const flow_y: []const f32 = water.flow_y;
        const curl: []const f32 = water.curl;

        var x: i32 = row.active.first;
        while (x < row.active.past) : (x += 1) {
            const here: usize = _usize(own + x);
            const west: usize = here - 1;
            const east: usize = here + 1;
            const south: usize = _usize(own + x + to_south);
            const north: usize = _usize(own + x + to_north);
            const far_south: usize = _usize(own + x + to_far_south);
            const far_north: usize = _usize(own + x + to_far_north);
            const level: f32 = bed[here] + depth[here];

            // The low-x side: water between `west` and `here`.
            const west_sill: f32 = @max(bed[west], bed[here]);
            const from_west: f32 = overSill(bed[west] + depth[west], west_sill);
            const from_here: f32 = overSill(level, west_sill);
            water.next_x[here] = if (@max(from_west, from_here) <= behavior.film_m) 0.0 else blk: {
                const speed: f32 = u[here];
                const out_east: f32 = 0.5 * (flow_x[here] + flow_x[east]);
                const in_west: f32 = 0.5 * (flow_x[west] + flow_x[here]);
                const out_north: f32 = 0.5 * (flow_y[north - 1] + flow_y[north]);
                const in_south: f32 = 0.5 * (flow_y[west] + flow_y[here]);
                const gain: f32 =
                    in_west * (carried(in_west, u[west - 1], u[west], speed, u[east]) - speed) -
                    out_east * (carried(out_east, u[west], speed, u[east], u[east + 1]) - speed) +
                    in_south * (carried(in_south, u[far_south], u[south], speed, u[north]) - speed) -
                    out_north * (carried(out_north, u[south], speed, u[north], u[far_north]) - speed);
                // More than all of the water in the square cannot be replaced in one step.
                const comes_in: f32 = @max(in_west, 0.0) + @max(-out_east, 0.0) +
                    @max(in_south, 0.0) + @max(-out_north, 0.0);
                const in_square: f32 = @max(0.5 * (depth[west] + depth[here]), behavior.film_m);
                const share: f32 = @min(steps_per_cell / in_square, 0.8 / @max(comes_in, 1.0e-6));
                const aside: f32 = 0.25 * (v[west] + v[here] + v[north - 1] + v[north]);
                const smoothing: f32 = mixing * (u[west] + u[east] + u[south] + u[north] - 4.0 * speed);
                // Bounded vorticity confinement on interior wet faces (skipping dry-wall stencils so zero-curl rock
                // cells never inject fake gradients into narrow boulder wakes).
                var conf_dv: f32 = 0.0;
                if (conf_coeff > 0.0 and from_west > 0.08 and from_here > 0.08 and
                    depth[north] > 0.08 and depth[north - 1] > 0.08 and
                    depth[south] > 0.08 and depth[south - 1] > 0.08)
                {
                    const omega: f32 = 0.5 * (curl[west] + curl[here]);
                    const eta_x: f32 = (@abs(curl[here]) - @abs(curl[west])) * inv_dx;
                    const eta_y: f32 = 0.25 * (@abs(curl[north]) + @abs(curl[north - 1]) -
                        @abs(curl[south]) - @abs(curl[south - 1])) * inv_dx;
                    const eta_len: f32 = sqrt(eta_x * eta_x + eta_y * eta_y);
                    if (eta_len > 0.05) {
                        const wet_scale: f32 = clamp01((@min(from_west, from_here) - 0.08) / 0.18);
                        conf_dv = clamp(conf_coeff * (eta_y / eta_len) * omega, -conf_max_dv, conf_max_dv) * wet_scale;
                    }
                }
                const pushed: f32 = speed + share * gain + smoothing + conf_dv + pull * (from_west - from_here);
                const crossing: f32 = if (pushed > 0.0) from_west else from_here;
                const total: f32 = sqrt(pushed * pushed + aside * aside);
                const slowed: f32 = pushed / (1.0 + drag * total / @max(crossing, behavior.film_m));
                break :blk clamp(slowed, -behavior.fastest_mps, behavior.fastest_mps);
            };

            // The low-y side: water between `south` and `here`.
            const south_sill: f32 = @max(bed[south], bed[here]);
            const from_south: f32 = overSill(bed[south] + depth[south], south_sill);
            const from_here_south: f32 = overSill(level, south_sill);
            water.next_y[here] = if (@max(from_south, from_here_south) <= behavior.film_m) 0.0 else blk: {
                const speed: f32 = v[here];
                const out_north: f32 = 0.5 * (flow_y[here] + flow_y[north]);
                const in_south: f32 = 0.5 * (flow_y[south] + flow_y[here]);
                const out_east: f32 = 0.5 * (flow_x[south + 1] + flow_x[east]);
                const in_west: f32 = 0.5 * (flow_x[south] + flow_x[here]);
                const gain: f32 =
                    in_south * (carried(in_south, v[far_south], v[south], speed, v[north]) - speed) -
                    out_north * (carried(out_north, v[south], speed, v[north], v[far_north]) - speed) +
                    in_west * (carried(in_west, v[west - 1], v[west], speed, v[east]) - speed) -
                    out_east * (carried(out_east, v[west], speed, v[east], v[east + 1]) - speed);
                const comes_in: f32 = @max(in_west, 0.0) + @max(-out_east, 0.0) +
                    @max(in_south, 0.0) + @max(-out_north, 0.0);
                const in_square: f32 = @max(0.5 * (depth[south] + depth[here]), behavior.film_m);
                const share: f32 = @min(steps_per_cell / in_square, 0.8 / @max(comes_in, 1.0e-6));
                const aside: f32 = 0.25 * (u[south] + u[south + 1] + u[here] + u[east]);
                const smoothing: f32 = mixing * (v[west] + v[east] + v[south] + v[north] - 4.0 * speed);
                var conf_dv: f32 = 0.0;
                if (conf_coeff > 0.0 and from_south > 0.08 and from_here_south > 0.08 and
                    depth[east] > 0.08 and depth[south + 1] > 0.08 and
                    depth[west] > 0.08 and depth[south - 1] > 0.08)
                {
                    const omega: f32 = 0.5 * (curl[south] + curl[here]);
                    const eta_x: f32 = 0.25 * (@abs(curl[east]) + @abs(curl[south + 1]) -
                        @abs(curl[west]) - @abs(curl[south - 1])) * inv_dx;
                    const eta_y: f32 = (@abs(curl[here]) - @abs(curl[south])) * inv_dx;
                    const eta_len: f32 = sqrt(eta_x * eta_x + eta_y * eta_y);
                    if (eta_len > 0.05) {
                        const wet_scale: f32 = clamp01((@min(from_south, from_here_south) - 0.08) / 0.18);
                        conf_dv = clamp(-conf_coeff * (eta_x / eta_len) * omega, -conf_max_dv, conf_max_dv) * wet_scale;
                    }
                }
                const pushed: f32 = speed + share * gain + smoothing + conf_dv + pull * (from_south - from_here_south);
                const crossing: f32 = if (pushed > 0.0) from_south else from_here_south;
                const total: f32 = sqrt(pushed * pushed + aside * aside);
                const slowed: f32 = pushed / (1.0 + drag * total / @max(crossing, behavior.film_m));
                break :blk clamp(slowed, -behavior.fastest_mps, behavior.fastest_mps);
            };
        }
    }

    /// What flows through the two low sides of every cell of a row: the speed there, times the depth over the sill of
    /// the water that comes. Taking that depth from the side the water comes from keeps it from going below zero.
    fn crossSills(water: *ShallowWater, number: usize) void {
        const row: Row = water.rows[number];
        const to_south: i32 = water.rows[number - 1].shift() - row.shift();
        var x: i32 = row.active.first;
        while (x < row.active.past) : (x += 1) {
            const here: usize = _usize(row.shift() + x);
            const west: usize = here - 1;
            const south: usize = _usize(row.shift() + x + to_south);
            const u: f32 = water.speed_x[here];
            const comes_x: usize = if (u > 0.0) west else here;
            const sill_x: f32 = @max(water.bed[west], water.bed[here]);
            water.flow_x[here] = u * overSill(water.bed[comes_x] + water.depth[comes_x], sill_x);
            const v: f32 = water.speed_y[here];
            const comes_y: usize = if (v > 0.0) south else here;
            const sill_y: f32 = @max(water.bed[south], water.bed[here]);
            water.flow_y[here] = v * overSill(water.bed[comes_y] + water.depth[comes_y], sill_y);
        }
    }

    /// Where more would leave a cell in this step than it holds, all that leaves it is scaled down to what is there.
    fn keepFromRunningDry(water: *ShallowWater, number: usize, delta_seconds: f32) void {
        const row: Row = water.rows[number];
        const to_north: i32 = water.rows[number + 1].shift() - row.shift();
        const steps_per_cell: f32 = delta_seconds / water.cell_m;
        var x: i32 = row.active.first;
        while (x < row.active.past) : (x += 1) {
            const here: usize = _usize(row.shift() + x);
            const north: usize = _usize(row.shift() + x + to_north);
            const sides = [4]*f32{
                &water.flow_x[here],
                &water.flow_x[here + 1],
                &water.flow_y[here],
                &water.flow_y[north],
            };
            const signs = [4]f32{ -1.0, 1.0, -1.0, 1.0 };
            var leaves: f32 = 0.0;
            for (sides, signs) |side, sign| {
                leaves += @max(sign * side.*, 0.0);
            }
            const leaves_m: f32 = leaves * steps_per_cell;
            if (leaves_m <= water.depth[here]) {
                continue;
            }
            const share: f32 = water.depth[here] / leaves_m;
            for (sides, signs) |side, sign| {
                if (sign * side.* > 0.0) {
                    side.* *= share;
                }
            }
        }
    }

    /// Continuity: every cell of a row takes what comes in and gives what goes out. Along with it go both foam
    /// channels: short-lived aerated boil (`white`) made at hydraulic jumps, drops, and supercritical breaking crests,
    /// and long-lived lacy surface trails (`lace`) fed by boil and eddy-line shear.
    fn moveRow(water: *ShallowWater, number: usize, delta_seconds: f32) void {
        const row: Row = water.rows[number];
        const behavior: Behavior = water.behavior;
        const to_north: i32 = water.rows[number + 1].shift() - row.shift();
        const to_south: i32 = water.rows[number - 1].shift() - row.shift();
        const steps_per_cell: f32 = delta_seconds / water.cell_m;
        const white_stays: f32 = @max(1.0 - delta_seconds / behavior.white_lasts_s, 0.0);
        const lace_stays: f32 = @max(1.0 - delta_seconds / behavior.lace_lasts_s, 0.0);
        var x: i32 = row.active.first;
        while (x < row.active.past) : (x += 1) {
            const here: usize = _usize(row.shift() + x);
            const east: usize = here + 1;
            const west: usize = here - 1;
            const north: usize = _usize(row.shift() + x + to_north);
            const south: usize = _usize(row.shift() + x + to_south);
            const in_west: f32 = water.flow_x[here];
            const out_east: f32 = water.flow_x[east];
            const in_south: f32 = water.flow_y[here];
            const out_north: f32 = water.flow_y[north];
            const before_m: f32 = water.depth[here];
            const net_in: f32 = in_west - out_east + in_south - out_north;
            const after_m: f32 = before_m + steps_per_cell * net_in;
            water.depth[here] = clamp(after_m, 0.0, behavior.deepest_m);
            if (after_m <= behavior.film_m) {
                water.white[here] = 0.0;
                water.lace[here] = 0.0;
                continue;
            }

            // What comes in from each side brings its boil & lace, and the head it had (`level + speed^2 / 2g`).
            const own_head: f32 = water.headOf(here, north);
            var brings_white: f32 = 0.0;
            var brings_lace: f32 = 0.0;
            var loses: f32 = 0.0;
            const neighbours = [4]usize{ west, east, south, north };
            const comes = [4]f32{ in_west, -out_east, in_south, -out_north };
            for (neighbours, comes) |other, flow| {
                if (flow > 0.0) {
                    brings_white += flow * (water.white[other] - water.white[here]);
                    brings_lace += flow * (water.lace[other] - water.lace[here]);
                    const its_head: f32 = water.bed[other] + water.depth[other] +
                        water.speedWorth(other);
                    loses += flow * @max(its_head - own_head - behavior.quiet_loss * water.cell_m, 0.0);
                }
            }
            const holds_m: f32 = @max(after_m, 0.05);
            const renewed: f32 = @min(steps_per_cell / holds_m, 1.0);
            // Supercritical breaking wave / submerged-boulder crest boil: smooth accelerating V-tongues stay clear
            // while sharp deceleration or supercritical convergence breaks into white foam.
            const u_c: f32 = 0.5 * (water.speed_x[here] + water.speed_x[east]);
            const v_c: f32 = 0.5 * (water.speed_y[here] + water.speed_y[north]);
            const speed_c: f32 = sqrt(u_c * u_c + v_c * v_c);
            const froude: f32 = speed_c / sqrt(behavior.gravity_mps2 * @max(after_m, 0.06));
            const conv_rate: f32 = @max(net_in / (water.cell_m * @max(after_m, 0.12)), 0.0);
            const crest_boil: f32 = if (froude > 1.02 and conv_rate > 0.55)
                0.65 * clamp01(froude - 1.02) * clamp01((conv_rate - 0.55) * 0.5) * delta_seconds
            else
                0.0;
            const made_white: f32 = behavior.white_per_loss * renewed * loses + crest_boil;
            const carried_white: f32 = water.white[here] + renewed * brings_white;
            const next_white: f32 = clamp01(carried_white * white_stays + made_white);
            water.white[here] = next_white;

            const shear_lace: f32 = behavior.lace_from_shear * clamp(@abs(water.curl[here]) - 2.2, 0.0, 5.0);
            const made_lace: f32 = (behavior.lace_from_white * next_white + shear_lace) * delta_seconds;
            const carried_lace: f32 = water.lace[here] + renewed * brings_lace;
            water.lace[here] = clamp01(carried_lace * lace_stays + made_lace);
        }
    }

    /// The height that the speed in a cell is worth, in meters: how far up it would carry the water.
    fn speedWorth(water: *const ShallowWater, cell: usize) f32 {
        const u: f32 = 0.5 * (water.speed_x[cell] + water.speed_x[cell + 1]);
        // The speed through the far y side lies in another row; the near one stands for both.
        const v: f32 = water.speed_y[cell];
        return (u * u + v * v) / (2.0 * water.behavior.gravity_mps2);
    }

    /// The whole height of the water in a cell: its level and what its speed is worth.
    fn headOf(water: *const ShallowWater, cell: usize, north: usize) f32 {
        const u: f32 = 0.5 * (water.speed_x[cell] + water.speed_x[cell + 1]);
        const v: f32 = 0.5 * (water.speed_y[cell] + water.speed_y[north]);
        const worth_m: f32 = (u * u + v * v) / (2.0 * water.behavior.gravity_mps2);
        return water.bed[cell] + water.depth[cell] + worth_m;
    }

    /// The velocity in the middle of a cell.
    pub fn velocityIn(water: *const ShallowWater, x: i32, y: i32) Vec2 {
        const cell: u32 = water.cellAt(x, y) orelse return .{ 0.0, 0.0 };
        const above: Row = water.rows[_usize(y - water.first_y + 1)];
        const north: usize = _usize(above.shift() + x);
        return .{
            0.5 * (water.speed_x[cell] + water.speed_x[cell + 1]),
            0.5 * (water.speed_y[cell] + water.speed_y[north]),
        };
    }

    /// The water at a place, in meters along x and y from the corner of cell (0, 0). Between the middles of four cells
    /// it is a mean of those that are wet. Dry where the place itself lies in a dry cell.
    pub fn at(water: *const ShallowWater, place: Vec2) Water {
        const film_m: f32 = water.behavior.film_m;
        const x_in_cells: f32 = place[0] / water.cell_m;
        const y_in_cells: f32 = place[1] / water.cell_m;
        const own_x: i32 = @floor(x_in_cells);
        const own_y: i32 = @floor(y_in_cells);
        const own: u32 = water.cellAt(own_x, own_y) orelse return .{};
        if (water.depth[own] <= film_m) {
            return .{};
        }
        const low_x: i32 = @floor(x_in_cells - 0.5);
        const low_y: i32 = @floor(y_in_cells - 0.5);
        const part_x: f32 = x_in_cells - 0.5 - _f32(low_x);
        const part_y: f32 = y_in_cells - 0.5 - _f32(low_y);

        var found: Water = .{};
        var weight_sum: f32 = 0.0;
        var levels: [4]f32 = undefined;
        const own_level: f32 = water.bed[own] + water.depth[own];
        for (0..4) |which| {
            const is_east: bool = which % 2 == 1;
            const is_north: bool = which / 2 == 1;
            const x: i32 = low_x + @intFromBool(is_east);
            const y: i32 = low_y + @intFromBool(is_north);
            // A dry corner counts as level with the place, so that a bank does not tilt the water beside it.
            levels[which] = own_level;
            const cell: u32 = water.cellAt(x, y) orelse continue;
            if (water.depth[cell] <= film_m) {
                continue;
            }
            const weight: f32 = (if (is_east) part_x else 1.0 - part_x) * (if (is_north) part_y else 1.0 - part_y);
            const velocity: Vec2 = water.velocityIn(x, y);
            levels[which] = water.bed[cell] + water.depth[cell];
            found.depth_m += weight * water.depth[cell];
            found.level_m += weight * levels[which];
            found.velocity += velocity * splat2(weight);
            found.white += weight * water.white[cell];
            found.lace += weight * water.lace[cell];
            weight_sum += weight;
        }
        const scale: f32 = 1.0 / @max(weight_sum, 1.0e-6);
        found.depth_m *= scale;
        found.level_m *= scale;
        found.velocity *= splat2(scale);
        found.white *= scale;
        found.lace *= scale;
        const rise_x: f32 = (levels[1] - levels[0]) * (1.0 - part_y) + (levels[3] - levels[2]) * part_y;
        const rise_y: f32 = (levels[2] - levels[0]) * (1.0 - part_x) + (levels[3] - levels[1]) * part_x;
        found.slope = .{ rise_x / water.cell_m, rise_y / water.cell_m };
        return found;
    }

    /// The same ground and water on cells `times` as wide, with a gpa that owns its arrays. What is narrower than
    /// one of them becomes a mean over it. It has far fewer cells and may take longer steps, so it settles sooner.
    fn coarser(
        water: *const ShallowWater,
        gpa: Allocator,
        times: i32,
    ) Allocator.Error!ShallowWater {
        const range: Extent = water.rowRange();
        const first_y: i32 = @divFloor(range.first, times);
        const past_y: i32 = @divFloor(range.past - 1, times) + 1;
        const extents: []Extent = try gpa.alloc(Extent, _usize(past_y - first_y));
        defer gpa.free(extents);
        for (extents, 0..) |*wide, row| {
            wide.* = .{ .first = maxInt(i32), .past = minInt(i32) };
            for (0.._usize(times)) |part| {
                const fine: Extent = water.extentOf((first_y + _i32(row)) * times + _i32(part));
                if (!fine.isEmpty()) {
                    wide.first = @min(wide.first, @divFloor(fine.first, times));
                    wide.past = @max(wide.past, @divFloor(fine.past - 1, times) + 1);
                }
            }
        }
        var coarse: ShallowWater = try .init(gpa, water.cell_m * _f32(times), water.behavior, first_y, extents);
        errdefer coarse.deinit(gpa);

        var y: i32 = first_y;
        while (y < past_y) : (y += 1) {
            const extent: Extent = coarse.extentOf(y);
            var x: i32 = extent.first;
            while (x < extent.past) : (x += 1) {
                var bed_sum: f32 = 0.0;
                var depth_sum: f32 = 0.0;
                var velocity: Vec2 = .{ 0.0, 0.0 };
                var ground_count: f32 = 0.0;
                for (0.._usize(times * times)) |part| {
                    const fine_x: i32 = x * times + @mod(_i32(part), times);
                    const fine_y: i32 = y * times + @divFloor(_i32(part), times);
                    const cell: u32 = water.cellAt(fine_x, fine_y) orelse continue;
                    if (water.bed[cell] < wall_m) {
                        bed_sum += water.bed[cell];
                        depth_sum += water.depth[cell];
                        velocity += water.velocityIn(fine_x, fine_y);
                        ground_count += 1.0;
                    }
                }
                if (ground_count > 0.0) {
                    const cell: u32 = coarse.cellAt(x, y).?;
                    coarse.bed[cell] = bed_sum / ground_count;
                    coarse.depth[cell] = depth_sum / ground_count;
                    coarse.setGoing(x, y, velocity * splat2(1.0 / ground_count));
                }
            }
        }

        // What wells up in all of the narrow cells wells up in the wide ones.
        const per_cell: f32 = _f32(times * times);
        coarse.springs = try gpa.alloc(Spring, water.springs.len);
        coarse.shores = try gpa.alloc(Shore, water.shores.len);
        for (water.springs, coarse.springs) |fine, *wide| {
            const place: [2]i32 = water.placeOf(fine.cell);
            const cell: u32 = coarse.cellAt(@divFloor(place[0], times), @divFloor(place[1], times)).?;
            wide.* = .{ .cell = cell, .rises_mps = fine.rises_mps / per_cell };
        }
        for (water.shores, coarse.shores) |fine, *wide| {
            const place: [2]i32 = water.placeOf(fine.cell);
            const cell: u32 = coarse.cellAt(@divFloor(place[0], times), @divFloor(place[1], times)).?;
            wide.* = .{ .cell = cell, .level_m = fine.level_m };
        }
        return coarse;
    }

    /// The x and y of a cell in the arrays.
    fn placeOf(water: *const ShallowWater, cell: u32) [2]i32 {
        const number: usize = for (water.rows, 0..) |row, number| {
            if (cell >= row.offset and cell < row.offset + row.count) {
                break number;
            }
        } else unreachable;
        return .{ _i32(cell) - water.rows[number].shift(), water.first_y + _i32(number) };
    }

    /// Lets a new body of water flow until it has found its level: the first `roughly_s` seconds on cells three times
    /// as wide, which costs a small part of the work, and the last `finely_s` on its own cells, where the eddies and
    /// waves of single rocks form. `gpa` is only used meanwhile. `deepest_m` and `fastest_mps` are about how deep and
    /// how fast the water gets, for the length of the steps.
    pub fn settle(
        water: *ShallowWater,
        gpa: Allocator,
        roughly_s: f32,
        finely_s: f32,
        deepest_m: f32,
        fastest_mps: f32,
    ) Allocator.Error!void {
        const times: i32 = 3;
        if (roughly_s > 0.0) {
            var coarse: ShallowWater = try water.coarser(gpa, times);
            defer coarse.deinit(gpa);
            const long_step_s: f32 = coarse.longestStep(deepest_m, fastest_mps);
            const long_count: usize = @ceil(roughly_s / long_step_s);
            for (0..long_count) |_| {
                coarse.step(coarse.rowRange(), long_step_s);
            }
            const range: Extent = water.rowRange();
            var y: i32 = range.first;
            while (y < range.past) : (y += 1) {
                const extent: Extent = water.extentOf(y);
                var x: i32 = extent.first;
                while (x < extent.past) : (x += 1) {
                    const wide: [2]i32 = .{ @divFloor(x, times), @divFloor(y, times) };
                    const cell: u32 = coarse.cellAt(wide[0], wide[1]) orelse continue;
                    const is_wet: bool = coarse.depth[cell] > coarse.behavior.film_m;
                    water.fillTo(x, y, if (is_wet) coarse.bed[cell] + coarse.depth[cell] else -wall_m);
                    water.setGoing(x, y, coarse.velocityIn(wide[0], wide[1]));
                }
            }
        }
        const step_s: f32 = water.longestStep(deepest_m, fastest_mps);
        const count: usize = @ceil(finely_s / step_s);
        @memset(water.calm, 0.0);
        water.knows_calm = false;
        for (0..count) |_| {
            water.step(water.rowRange(), step_s);
            for (water.calm, water.depth) |*calm_m, depth_m| {
                calm_m.* += depth_m / _f32(count);
            }
        }
        if (count == 0) {
            @memcpy(water.calm, water.depth);
        }
        water.knows_calm = true;
    }

    /// All of the water there is, in cubic meters.
    pub fn volume(water: *const ShallowWater) f32 {
        var sum: f64 = 0.0;
        for (water.depth) |depth_m| {
            sum += depth_m;
        }
        return _f32(sum) * water.cell_m * water.cell_m;
    }
};

/// A straight canal for the tests: `wide` cells along x, `long` rows along y, all of its ground at height 0.
fn testCanal(wide: i32, comptime long: usize) !ShallowWater {
    const extents: [long]Extent = @splat(.{ .first = 0, .past = wide });
    var water: ShallowWater = try .init(testing_allocator, 0.5, .{}, 0, &extents);
    for (0..long) |y| {
        for (0.._usize(wide)) |x| {
            water.setBed(_i32(x), _i32(y), 0.0);
        }
    }
    return water;
}

test "shallow_water: a lake over uneven ground lies still, round an island too" {
    var water: ShallowWater = try testCanal(12, 16);
    defer water.deinit(testing_allocator);
    for (0..16) |y| {
        for (0..12) |x| {
            const is_island: bool = x > 4 and x < 8 and y > 5 and y < 9;
            const bump_m: f32 = 0.13 * _f32((x * 7 + y * 5) % 6);
            water.setBed(_i32(x), _i32(y), if (is_island) 3.0 else bump_m);
            water.fillTo(_i32(x), _i32(y), 1.0);
        }
    }
    for (0..200) |_| {
        water.step(water.rowRange(), 0.03);
    }
    for (0..16) |y| {
        for (0..12) |x| {
            const cell: u32 = water.cellAt(_i32(x), _i32(y)).?;
            const velocity: Vec2 = water.velocityIn(_i32(x), _i32(y));
            try expect(@abs(velocity[0]) + @abs(velocity[1]) < 1.0e-4);
            if (water.depth[cell] > 0.0) {
                try expectApproxEqAbs(@as(f32, 1.0), water.bed[cell] + water.depth[cell], 1.0e-4);
            }
        }
    }
    try expect(water.at(.{ 3.0, 3.5 }).depth_m == 0.0);
}

test "shallow_water: a dam that breaks floods the dry side, loses no water and comes to rest level" {
    var water: ShallowWater = try testCanal(6, 40);
    defer water.deinit(testing_allocator);
    for (0..20) |y| {
        for (0..6) |x| {
            water.fillTo(_i32(x), _i32(y), 1.0);
        }
    }
    const before_m3: f32 = water.volume();
    for (0..40) |_| {
        water.step(water.rowRange(), 0.02);
    }
    // After 0.8 s the front has run a few meters over the dry bed, and no farther than theory allows it to:
    // twice the speed of a wave, 6.3 m/s.
    const front: Water = water.at(.{ 1.5, 11.5 });
    try expect(front.depth_m > 0.05 and front.velocity[1] > 1.0);
    try expect(water.at(.{ 1.5, 15.6 }).depth_m == 0.0);
    for (0..6000) |_| {
        water.step(water.rowRange(), 0.02);
    }
    try expectApproxEqAbs(before_m3, water.volume(), 0.002 * before_m3);
    try expectApproxEqAbs(water.at(.{ 1.5, 1.0 }).level_m, water.at(.{ 1.5, 19.0 }).level_m, 0.03);
}

test "shallow_water: a rock in a river holds up the water before it and has an eddy behind it" {
    const wide: i32 = 24;
    const long: usize = 60;
    var water: ShallowWater = try testCanal(wide, long);
    defer water.deinit(testing_allocator);
    const slope: f32 = 0.01;
    for (0..long) |y| {
        for (0.._usize(wide)) |x| {
            const is_rock: bool = x >= 10 and x < 14 and y >= 20 and y < 24;
            const ground_m: f32 = -slope * 0.5 * _f32(y);
            water.setBed(_i32(x), _i32(y), if (is_rock) 5.0 else ground_m);
            water.fillTo(_i32(x), _i32(y), ground_m + 0.6);
        }
    }
    // One cubic meter in a second for each meter of the river's width.
    const springs: []Spring = try testing_allocator.alloc(Spring, _usize(wide));
    const shores: []Shore = try testing_allocator.alloc(Shore, _usize(wide));
    for (springs, shores, 0..) |*spring, *shore, x| {
        spring.* = .{ .cell = water.cellAt(_i32(x), 0).?, .rises_mps = 1.0 / 0.5 };
        shore.* = .{ .cell = water.cellAt(_i32(x), long - 1).?, .level_m = -slope * 0.5 * _f32(long - 1) + 0.6 };
    }
    water.springs = springs;
    water.shores = shores;
    try water.settle(testing_allocator, 60.0, 60.0, 1.0, 4.0);
    // As much passes the end as came in at the start.
    var through_m3ps: f32 = 0.0;
    for (0.._usize(wide)) |x| {
        through_m3ps += 0.5 * water.flow_y[water.cellAt(_i32(x), 50).?];
    }
    try expectApproxEqAbs(0.5 * _f32(wide), through_m3ps, 0.02 * 0.5 * _f32(wide));
    const open: Water = water.at(.{ 1.5, 11.0 });
    const pillow: Water = water.at(.{ 6.0, 9.75 });
    const eddy: Water = water.at(.{ 6.0, 13.0 });
    try expect(open.velocity[1] > 1.0);
    try expect(pillow.level_m > open.level_m + 0.02);
    try expect(eddy.velocity[1] < 0.0);
    // Frozen rows keep their water: only the reach that is stepped changes.
    const far_before: Water = water.at(.{ 6.0, 25.0 });
    for (0..10) |_| {
        water.step(.{ .first = 0, .past = 30 }, 0.03);
    }
    try expect(far_before.level_m == water.at(.{ 6.0, 25.0 }).level_m);
}

test "shallow_water: water over a ledge falls clear of it, as much as a weir lets through" {
    const wide: i32 = 8;
    const long: usize = 40;
    var water: ShallowWater = try testCanal(wide, long);
    defer water.deinit(testing_allocator);
    for (0..long) |y| {
        for (0.._usize(wide)) |x| {
            water.setBed(_i32(x), _i32(y), if (y < 20) 0.0 else -3.0);
            water.fillTo(_i32(x), _i32(y), if (y < 20) 0.8 else -2.0);
        }
    }
    const springs: []Spring = try testing_allocator.alloc(Spring, _usize(wide));
    const shores: []Shore = try testing_allocator.alloc(Shore, _usize(wide));
    for (springs, shores, 0..) |*spring, *shore, x| {
        spring.* = .{ .cell = water.cellAt(_i32(x), 0).?, .rises_mps = 1.0 / 0.5 };
        shore.* = .{ .cell = water.cellAt(_i32(x), long - 1).?, .level_m = -2.0 };
    }
    water.springs = springs;
    water.shores = shores;
    for (0..4000) |_| {
        water.step(water.rowRange(), 0.02);
    }
    // One square meter in a second goes over an edge where it is `(q^2 / g)^(1/3)` = 0.47 m deep, and needs one and a
    // half times that behind it, or somewhat more for the friction of the bed: its depth and what its speed is worth.
    const before: Water = water.at(.{ 2.0, 7.0 });
    const head_m: f32 = before.level_m + before.velocity[1] * before.velocity[1] / (2.0 * 9.81);
    try expect(head_m > 0.68 and head_m < 0.85);
    // The pool under it takes the fall and turns white there.
    try expect(water.at(.{ 2.0, 10.5 }).white > 0.4);
    try expect(water.at(.{ 2.0, 18.0 }).level_m < -1.9);
}

test "shallow_water: the end of a river that stands still while somebody is far away does not fill up" {
    const wide: i32 = 8;
    const long: usize = 120;
    var water: ShallowWater = try testCanal(wide, long);
    defer water.deinit(testing_allocator);
    const slope: f32 = 0.01;
    for (0..long) |y| {
        for (0.._usize(wide)) |x| {
            const is_rock: bool = (x * 5 + y * 3) % 17 == 0 and y > 4;
            const ground_m: f32 = -slope * 0.5 * _f32(y);
            water.setBed(_i32(x), _i32(y), if (is_rock) ground_m + 0.7 else ground_m);
            water.fillTo(_i32(x), _i32(y), ground_m + 0.6);
        }
    }
    const springs: []Spring = try testing_allocator.alloc(Spring, _usize(wide));
    const shores: []Shore = try testing_allocator.alloc(Shore, _usize(wide));
    for (springs, shores, 0..) |*spring, *shore, x| {
        spring.* = .{ .cell = water.cellAt(_i32(x), 0).?, .rises_mps = 1.0 / 0.5 };
        shore.* = .{ .cell = water.cellAt(_i32(x), long - 1).?, .level_m = -slope * 0.5 * _f32(long - 1) + 0.6 };
    }
    water.springs = springs;
    water.shores = shores;
    try water.settle(testing_allocator, 40.0, 10.0, 1.0, 4.0);
    const calm_m3: f32 = water.volume();

    // Somebody goes down the river, stays for two minutes, and comes back to the spring.
    const step_s: f32 = 0.03;
    for (0..4000) |_| {
        water.step(.{ .first = 50, .past = 90 }, step_s);
    }
    try expectApproxEqAbs(calm_m3, water.volume(), 0.05 * calm_m3);
    for (0..2000) |_| {
        water.step(.{ .first = -10, .past = 40 }, step_s);
    }
    try expectApproxEqAbs(calm_m3, water.volume(), 0.05 * calm_m3);
    for (water.depth) |depth_m| {
        try expect(depth_m < 1.5);
    }
}

test "shallow_water: a tower of water falls down and runs off, and no number grows without end" {
    var water: ShallowWater = try testCanal(12, 40);
    defer water.deinit(testing_allocator);
    for (0..12) |x| {
        water.fillTo(_i32(x), 20, 400.0);
    }
    for (0..400) |_| {
        water.step(water.rowRange(), 0.05);
    }
    // In its first moment the tower pours into the rows beside it. No cell keeps more than the deepest that is allowed,
    // so what is left would fill three rows to there. After 20 s it has spread over the canal and only rocks gently.
    const three_rows_m3: f32 = 3.0 * 12.0 * water.behavior.deepest_m * water.cell_m * water.cell_m;
    try expect(water.volume() <= three_rows_m3 + 0.1);
    const spread_m: f32 = three_rows_m3 / (12.0 * 40.0 * water.cell_m * water.cell_m);
    for (water.depth, water.speed_x, water.speed_y) |depth_m, u, v| {
        try expect(depth_m < 2.0 * spread_m);
        try expect(@abs(u) < 2.0 and @abs(v) < 2.0);
    }
}

test "shallow_water: wing boulder beside side cove makes a strong inverted eddy and swirling foam lace" {
    const wide: i32 = 34;
    const long: usize = 64;
    var water: ShallowWater = try testCanal(wide, long);
    defer water.deinit(testing_allocator);
    const slope: f32 = 0.024;
    for (0..long) |y| {
        const ground_m: f32 = -slope * 0.5 * _f32(y);
        for (0.._usize(wide)) |x| {
            const is_cove: bool = x >= 2 and x < 12 and y >= 22 and y < 44;
            const is_wing: bool = x < 16 and y >= 15 and y < 22;
            const is_left_bank: bool = x < 12 and !is_cove;
            const bed_m: f32 = if (is_wing or is_left_bank)
                5.0
            else if (is_cove)
                ground_m - 0.35
            else
                ground_m;
            water.setBed(_i32(x), _i32(y), bed_m);
            water.fillTo(_i32(x), _i32(y), ground_m + 0.72);
        }
    }
    const inlet_count: usize = _usize(wide - 12);
    const springs: []Spring = try testing_allocator.alloc(Spring, inlet_count);
    const shores: []Shore = try testing_allocator.alloc(Shore, inlet_count);
    for (springs, shores, 0..) |*spring, *shore, i| {
        const x: i32 = 12 + _i32(i);
        // 2.0 m^2/s discharge per meter width -> brisk class III rapid beside the wing boulder.
        spring.* = .{ .cell = water.cellAt(x, 0).?, .rises_mps = 2.0 / 0.5 };
        shore.* = .{ .cell = water.cellAt(x, long - 1).?, .level_m = -slope * 0.5 * _f32(long - 1) + 0.72 };
    }
    water.springs = springs;
    water.shores = shores;
    try water.settle(testing_allocator, 25.0, 20.0, 1.5, 6.0);

    var min_cove_vy: f32 = 0.0;
    var max_cove_lace: f32 = 0.0;
    for (24..41) |y| {
        for (3..14) |x| {
            const sample: Water = water.at(.{ (_f32(x) + 0.5) * 0.5, (_f32(y) + 0.5) * 0.5 });
            if (sample.depth_m > 0.2) {
                min_cove_vy = @min(min_cove_vy, sample.velocity[1]);
                max_cove_lace = @max(max_cove_lace, sample.lace);
            }
        }
    }
    const main_jet: Water = water.at(.{ 11.5, 13.0 });
    try expect(main_jet.velocity[1] > 1.8);
    try expect(min_cove_vy <= -0.60);
    try expect(max_cove_lace > 0.15);
}

test "shallow_water: submerged sleeper boulder raises a surface pillow, V-shoulders, and downstream boil/lace" {
    const wide: i32 = 24;
    const long: usize = 52;
    var water: ShallowWater = try testCanal(wide, long);
    defer water.deinit(testing_allocator);
    const slope: f32 = 0.025;
    for (0..long) |y| {
        const ground_m: f32 = -slope * 0.5 * _f32(y);
        for (0.._usize(wide)) |x| {
            // Smooth rounded sleeper boulder submerged ~0.20..0.30 m beneath the surface.
            const dx: f32 = _f32(x) - 11.5;
            const dy: f32 = _f32(y) - 21.5;
            const r2: f32 = (dx * dx + dy * dy) / (2.2 * 2.2);
            const bump_m: f32 = if (r2 < 1.0) 0.44 * (1.0 - r2) else 0.0;
            water.setBed(_i32(x), _i32(y), ground_m + bump_m);
            water.fillTo(_i32(x), _i32(y), ground_m + 0.68);
        }
    }
    const springs: []Spring = try testing_allocator.alloc(Spring, _usize(wide));
    const shores: []Shore = try testing_allocator.alloc(Shore, _usize(wide));
    for (springs, shores, 0..) |*spring, *shore, x| {
        spring.* = .{ .cell = water.cellAt(_i32(x), 0).?, .rises_mps = 1.8 / 0.5 };
        shore.* = .{ .cell = water.cellAt(_i32(x), long - 1).?, .level_m = -slope * 0.5 * _f32(long - 1) + 0.68 };
    }
    water.springs = springs;
    water.shores = shores;
    try water.settle(testing_allocator, 20.0, 12.0, 1.5, 6.0);

    // Rock stays submerged (wet over its crest), piles up a readable upstream surface pillow above the open channel,
    // and plunges into a leeward pour-over trough with aerated boil (`white`) and trailing `lace`.
    const crest: Water = water.at(.{ 6.0, 10.75 });
    const pillow: Water = water.at(.{ 6.0, 10.25 });
    const open_pillow_y: Water = water.at(.{ 1.5, 10.25 });
    const trough: Water = water.at(.{ 6.0, 11.5 });
    const open_trough_y: Water = water.at(.{ 1.5, 11.5 });
    var max_white: f32 = 0.0;
    var max_lace: f32 = 0.0;
    for (23..32) |y| {
        for (9..15) |x| {
            const sample: Water = water.at(.{ (_f32(x) + 0.5) * 0.5, (_f32(y) + 0.5) * 0.5 });
            max_white = @max(max_white, sample.white);
            max_lace = @max(max_lace, sample.lace);
        }
    }
    try expect(crest.depth_m > 0.12);
    try expect(pillow.level_m > open_pillow_y.level_m + 0.08);
    try expect(trough.level_m < open_trough_y.level_m - 0.08);
    try expect(max_white > 0.08);
    try expect(max_lace > 0.08);
}
