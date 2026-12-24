//! kompute_grid - THE NEIGHBOUR GRID of a kernel module of particles, `k.grid` in the kernels: who is near whom,
//! without comparing everybody with everybody.
//!
//! The world is cut into cells. Each step counts the particles of every cell, gives every cell its stretch of one
//! sorted array, and puts the particles there, a counting sort. The neighbours of a particle are then a few stretches
//! of that array: whole rows of cells, read from one end to the other. Nobody is left out of a crowded cell, and the
//! order is always the same, so two runs of one program are the same run.
//!
//! A module names two of its buffers, says what its grid is and where its particles are, and lists three kernels more:
//!
//!     pub const cells = k.grid.CellGrid(@This(), .counts, .places, most_cells);
//!     pub const countCells = cells.countCells;
//!     pub const sumCells = cells.sumCells;
//!     pub const placeInCells = cells.placeInCells;
//!
//!     pub fn gridOf() k.grid.Layout { ... }
//!     pub fn gridPosition(particle: u32) Vec2 { ... }
//!
//! A step runs the three in that order - for every particle, once, for every particle - then a kernel of the module's
//! own, for every particle, that puts its arrays in the order of the cells:
//!
//!     pub fn gather(slot: u32) void {
//!         const move: k.grid.Move = cells.move(slot, gridOf());
//!         b_sorted[move.to] = b_position[move.from];
//!     }
//!
//! From then on any kernel can visit the neighbours of a position:
//!
//!     var near: cells.Near = cells.near(my_position, gridOf());
//!     while (near.next()) |stretch| {
//!         var other: u32 = stretch.first;
//!         while (other < stretch.end) : (other += 1) {
//!             const toward: Vec2 = b_sorted[other] + stretch.shift - my_position;
//!
//! A particle meets itself there too: its own `toward` is zero.
const std = @import("std");
const expect = std.testing.expect;
const expectApproxEqAbs = std.testing.expectApproxEqAbs;
const expectEqual = std.testing.expectEqual;
const expectEqualSlices = std.testing.expectEqualSlices;
const Random = std.Random;
const k = @import("kompute.zig"); // lint:off import-cycle: `k.grid` is a part of kompute, in a file of its own
const zm = @import("zm");
const _f32 = zm._f32;
const Vec2 = zm.Vec2;
const assert = zm.assert;
const clamp = zm.clamp;
const dot = zm.dot;
const floori = zm.floori;
const splat2 = zm.splat2;

/// The grid over a world, as one step uses it: what a module's `gridOf` answers.
pub const Layout = struct {
    particle_count: u32,
    columns: u32,
    rows: u32,
    /// The columns and the rows divide the world exactly, so a world that wraps has no narrow cell at its seam.
    cell_size: Vec2,
    /// How many cells away a neighbour can be: 1 with cells as wide as the reach, 2 with cells half as wide.
    cells_out: i32,
    /// True when the world's sides join: who leaves on the right comes back on the left. It takes at least
    /// `2 * cells_out + 1` columns and rows, or a neighbour would be met twice.
    wraps: bool,
};

/// One stretch of the sorted array, from `first` up to `end` (not in it), and what to add to the positions in it to
/// see them where they are nearest, across the seam of a world that wraps.
pub const Stretch = struct { first: u32, end: u32, shift: Vec2 };

/// Which particle goes where: from its number to its slot in the sorted arrays.
pub const Move = struct { from: u32, to: u32 };

/// What a grid is made for (`layoutFor`).
pub const LayoutOptions = struct {
    particle_count: u32,
    world: Vec2,
    /// The longest distance at which two particles matter to each other.
    reach: f32,
    /// Cells half as wide as the reach cover a third less ground around a particle than cells as wide as it: fewer
    /// strangers to look at, for five rows to read in place of three.
    cells_out: u32 = 2,
    wraps: bool = false,
    /// The cells the module's buffers have room for.
    most_cells: u32,
};

/// The finest grid that still finds every neighbour within the reach: cells of `reach / cells_out` or a little wider.
/// On the host.
pub fn layoutFor(options: LayoutOptions) Layout {
    const least_size: f32 = options.reach / _f32(options.cells_out);
    var columns: f32 = @max(1, @floor(options.world[0] / least_size));
    var rows: f32 = @max(1, @floor(options.world[1] / least_size));
    const most_cells: f32 = _f32(options.most_cells);
    if (columns * rows > most_cells) {
        // More cells than there is room for: wider ones, by the same factor both ways.
        const shrink: f32 = @sqrt(most_cells / (columns * rows));
        columns = @max(1, @floor(columns * shrink));
        rows = @max(1, @floor(rows * shrink));
    }
    if (options.wraps) {
        assert(@min(columns, rows) >= _f32(2 * options.cells_out + 1), @src());
    }
    return .{
        .particle_count = options.particle_count,
        .columns = @trunc(columns),
        .rows = @trunc(rows),
        .cell_size = options.world / Vec2{ columns, rows },
        .cells_out = @intCast(options.cells_out),
        .wraps = options.wraps,
    };
}

/// How many cells `sumCells` reads at a time.
const counts_at_a_time: u32 = 16;

/// The length of a module's `places` field: the cells' starts and the end of the last, then a slot a particle.
pub fn placesLength(comptime most_cells: u32, comptime most_particles: u32) u32 {
    return most_cells + 1 + most_particles;
}

/// The grid of the kernel module `M`, of at most `most_cells` cells, a multiple of 16. `counts` names its field of
/// `most_cells` u32; `places` names its field of `placesLength` u32. The counts start at zero, and every step leaves
/// them at zero.
pub fn CellGrid(
    comptime M: type,
    comptime counts: anytype,
    comptime places: anytype,
    comptime most_cells: u32,
) type {
    return struct {
        const b_counts = M.g.bind(counts);
        const b_places = M.g.bind(places);
        /// Where the slots begin in `places`, behind the cells' starts.
        const slots_at: u32 = most_cells + 1;

        comptime {
            if (most_cells % counts_at_a_time != 0) {
                @compileError("CellGrid: `most_cells` is a multiple of 16");
            }
        }

        fn columnOf(x: f32, layout: Layout) i32 {
            const last: i32 = @intCast(layout.columns - 1);
            return clamp(floori(i32, x / layout.cell_size[0]), 0, last);
        }

        fn rowOf(y: f32, layout: Layout) i32 {
            const last: i32 = @intCast(layout.rows - 1);
            return clamp(floori(i32, y / layout.cell_size[1]), 0, last);
        }

        /// The cell of a position; outside the world, the nearest one. Sorting and looking both ask here, so a particle
        /// pushed through a wall still finds its neighbours, and they find it.
        fn cellOf(position: Vec2, layout: Layout) u32 {
            const column: u32 = @intCast(columnOf(position[0], layout));
            const row: u32 = @intCast(rowOf(position[1], layout));
            return row * layout.columns + column;
        }

        /// For every particle: one more in its cell.
        pub fn countCells(particle: u32) void {
            const layout: Layout = M.gridOf();
            if (particle >= layout.particle_count) {
                return;
            }
            _ = k.atomicAdd(b_counts, cellOf(M.gridPosition(particle), layout), 1);
        }

        /// Once: where each cell's stretch starts, which is the sum of the counts before it, and the end of the last.
        /// One thread does it, and a GPU's thread waits long for what it reads: it asks for several counts at a time,
        /// and waits once for all of them.
        pub fn sumCells(id: u32) void {
            if (id != 0) {
                return;
            }
            const layout: Layout = M.gridOf();
            const cells: u32 = layout.columns * layout.rows;
            var sum: u32 = 0;
            var first: u32 = 0;
            while (first < cells) : (first += counts_at_a_time) {
                var read: [counts_at_a_time]u32 = undefined;
                inline for (0..counts_at_a_time) |offset| {
                    read[offset] = b_counts[first + offset];
                }
                inline for (0..counts_at_a_time) |offset| {
                    b_places[first + offset] = sum;
                    sum += read[offset];
                }
            }
            b_places[cells] = sum;
        }

        /// For every particle: a slot in its cell's stretch, taken from the end. The counts come back down to zero, so
        /// nothing is left to clear before the next step. Who comes before whom is chance here; `move` settles it.
        pub fn placeInCells(particle: u32) void {
            const layout: Layout = M.gridOf();
            if (particle >= layout.particle_count) {
                return;
            }
            const cell: u32 = cellOf(M.gridPosition(particle), layout);
            const left: u32 = k.atomicSub(b_counts, cell, 1);
            b_places[slots_at + b_places[cell] + left - 1] = particle;
        }

        /// The particle placed in `slot`, and the slot it goes to so that the order is the same on every run: behind
        /// the particles of its cell with a smaller number.
        pub fn move(slot: u32, layout: Layout) Move {
            const from: u32 = b_places[slots_at + slot];
            const cell: u32 = cellOf(M.gridPosition(from), layout);
            const first: u32 = b_places[cell];
            const end: u32 = b_places[cell + 1];
            var before: u32 = 0;
            var other: u32 = first;
            while (other < end) : (other += 1) {
                if (b_places[slots_at + other] < from) {
                    before += 1;
                }
            }
            return .{ .from = from, .to = first + before };
        }

        /// The stretches that hold every neighbour of a position, one after another (`near`).
        pub const Near = struct {
            layout: Layout,
            column: i32,
            row: i32,
            /// How many stretches there may be, and the next to look at.
            parts: u32,
            part: u32 = 0,

            /// The next stretch, or null after the last.
            pub inline fn next(self: *Near) ?Stretch {
                while (self.part < self.parts) {
                    const found: Stretch = self.stretchAt(self.part);
                    self.part += 1;
                    if (found.first < found.end) {
                        return found;
                    }
                }
                return null;
            }

            /// The `part`-th stretch, empty where there is none.
            fn stretchAt(self: Near, part: u32) Stretch {
                const layout: Layout = self.layout;
                const columns: i32 = @intCast(layout.columns);
                const rows: i32 = @intCast(layout.rows);
                const rows_down: i32 = @intCast(if (layout.wraps) part / 2 else part);
                var row: i32 = self.row - layout.cells_out + rows_down;
                var first: i32 = self.column - layout.cells_out;
                var last: i32 = self.column + layout.cells_out;
                var shift: Vec2 = .{ 0, 0 };
                if (layout.wraps) {
                    if (row < 0) {
                        row += rows;
                        shift[1] = -_f32(layout.rows) * layout.cell_size[1];
                    } else if (row >= rows) {
                        row -= rows;
                        shift[1] = _f32(layout.rows) * layout.cell_size[1];
                    }
                    const is_past_the_seam: bool = part % 2 == 1;
                    if (is_past_the_seam) {
                        if (first < 0) {
                            first += columns;
                            last = columns - 1;
                            shift[0] = -_f32(layout.columns) * layout.cell_size[0];
                        } else if (last >= columns) {
                            first = 0;
                            last -= columns;
                            shift[0] = _f32(layout.columns) * layout.cell_size[0];
                        } else {
                            return .{ .first = 0, .end = 0, .shift = shift };
                        }
                    }
                } else if (row < 0 or row >= rows) {
                    return .{ .first = 0, .end = 0, .shift = shift };
                }
                const row_start: i32 = row * columns;
                const first_cell: u32 = @intCast(row_start + @max(first, 0));
                const end_cell: u32 = @intCast(row_start + @min(last, columns - 1) + 1);
                return .{ .first = b_places[first_cell], .end = b_places[end_cell], .shift = shift };
            }
        };

        /// Where the neighbours of `position` are: a stretch for each row of cells around it, and in a world that wraps
        /// a second one for what is across the seam.
        pub fn near(position: Vec2, layout: Layout) Near {
            const rows_around: u32 = @intCast(2 * layout.cells_out + 1);
            return .{
                .layout = layout,
                .column = columnOf(position[0], layout),
                .row = rowOf(position[1], layout),
                .parts = if (layout.wraps) 2 * rows_around else rows_around,
            };
        }
    };
}

// ===== Tests =====

const test_particles: u32 = 700;
const test_cells: u32 = 400;

/// A module of particles with nothing but a grid: what the tests run on the CPU twin.
const TestModule = struct {
    pub const config: k.Config = .{ .max = test_particles };
    pub const Buffers = struct {
        position: [test_particles]Vec2,
        sorted: [test_particles]Vec2,
        /// The number each particle started with, in the order of the cells.
        number: [test_particles]u32,
        counts: [test_cells]u32,
        places: [placesLength(test_cells, test_particles)]u32,
    };
    /// The grid itself: a test has no uniform to fill.
    pub const Params = Layout;
    pub const g = k.Globals(@This());
    const b_position = g.bind(.position);
    const b_sorted = g.bind(.sorted);
    const b_number = g.bind(.number);

    pub const cells = CellGrid(@This(), .counts, .places, test_cells);

    pub fn gridOf() Layout {
        return g.P;
    }

    pub fn gridPosition(particle: u32) Vec2 {
        return b_position[particle];
    }

    fn gather(slot: u32) void {
        const move: Move = cells.move(slot, gridOf());
        b_sorted[move.to] = b_position[move.from];
        b_number[move.to] = move.from;
    }
};

/// One step of the grid over `positions`, its particles placed from the first to the last or the other way round, as
/// threads might.
fn sortForTest(layout: Layout, positions: []const Vec2, places_backwards: bool) void {
    TestModule.g.P = layout;
    @memcpy(TestModule.g.B.position[0..positions.len], positions);
    @memset(&TestModule.g.B.counts, 0);
    const count: u32 = @intCast(positions.len);
    for (0..count) |particle| {
        TestModule.cells.countCells(@intCast(particle));
    }
    TestModule.cells.sumCells(0);
    for (0..count) |turn| {
        const particle: usize = if (places_backwards) count - 1 - turn else turn;
        TestModule.cells.placeInCells(@intCast(particle));
    }
    for (0..count) |slot| {
        TestModule.gather(@intCast(slot));
    }
}

/// The way from `from` to `to`, the shortest one in a world that wraps.
fn shortestWay(from: Vec2, to: Vec2, world: Vec2, wraps: bool) Vec2 {
    const direct: Vec2 = to - from;
    return if (wraps) direct - world * @round(direct / world) else direct;
}

/// Checks every particle's neighbours, as its grid finds them, against a look at everybody: the same number of them
/// within the reach, each met once, and the same sum of the ways to them.
fn expectSameNeighbours(
    layout: Layout,
    positions: []const Vec2,
    world: Vec2,
    reach: f32,
) !void {
    for (positions) |mine| {
        var right_count: u32 = 0;
        var right_sum: Vec2 = .{ 0, 0 };
        for (positions) |other| {
            const way: Vec2 = shortestWay(mine, other, world, layout.wraps);
            if (dot(way, way) < reach * reach) {
                right_count += 1;
                right_sum += way;
            }
        }
        var found_count: u32 = 0;
        var found_sum: Vec2 = .{ 0, 0 };
        var is_met: [test_particles]bool = @splat(false);
        var near: TestModule.cells.Near = TestModule.cells.near(mine, layout);
        while (near.next()) |stretch| {
            for (stretch.first..stretch.end) |slot| {
                const toward: Vec2 = TestModule.g.B.sorted[slot] + stretch.shift - mine;
                if (dot(toward, toward) < reach * reach) {
                    try expect(!is_met[slot]);
                    is_met[slot] = true;
                    found_count += 1;
                    found_sum += toward;
                }
            }
        }
        try expectEqual(right_count, found_count);
        try expectApproxEqAbs(right_sum[0], found_sum[0], 1e-3);
        try expectApproxEqAbs(right_sum[1], found_sum[1], 1e-3);
    }
}

test "kompute_grid: every neighbour is found once, in a box and across the seams" {
    var dice: Random.DefaultPrng = .init(11);
    const random: Random = dice.random();
    var positions: [test_particles]Vec2 = undefined;
    for (0..24) |turn| {
        const world: Vec2 = .{ 6 + 5 * random.float(f32), 6 + 5 * random.float(f32) };
        const wraps: bool = turn % 2 == 0;
        // A third of the worlds have all their particles in one corner, a few in one cell.
        const spread: f32 = if (turn % 3 == 0) 0.15 else 1;
        for (&positions) |*position| {
            position.* = world * splat2(spread) * Vec2{ random.float(f32), random.float(f32) };
            if (!wraps and random.float(f32) < 0.05) {
                // Pushed through a wall, for the instant it takes to be brought back.
                position.*[0] = -0.3 * random.float(f32);
            }
        }
        const reach: f32 = 1;
        const layout: Layout = layoutFor(.{
            .particle_count = test_particles,
            .world = world,
            .reach = reach,
            .cells_out = @intCast(1 + turn % 3),
            .wraps = wraps,
            .most_cells = test_cells,
        });
        sortForTest(layout, &positions, false);
        try expectSameNeighbours(layout, &positions, world, reach);
    }
}

test "kompute_grid: the order does not depend on the threads, and the counts come back to zero" {
    var dice: Random.DefaultPrng = .init(12);
    const random: Random = dice.random();
    const world: Vec2 = .{ 7, 5 };
    var positions: [test_particles]Vec2 = undefined;
    for (&positions) |*position| {
        position.* = world * Vec2{ random.float(f32), random.float(f32) };
    }
    const layout: Layout = layoutFor(.{
        .particle_count = test_particles,
        .world = world,
        .reach = 1,
        .most_cells = test_cells,
    });
    sortForTest(layout, &positions, false);
    const first_order: [test_particles]u32 = TestModule.g.B.number;
    sortForTest(layout, &positions, true);
    try expectEqualSlices(u32, &first_order, &TestModule.g.B.number);
    for (TestModule.g.B.counts) |count| {
        try expectEqual(@as(u32, 0), count);
    }
    // Within a cell the particles stay in the order of their numbers.
    for (first_order[0 .. first_order.len - 1], first_order[1..]) |before, after| {
        const is_same_cell: bool = TestModule.cells.cellOf(positions[before], layout) ==
            TestModule.cells.cellOf(positions[after], layout);
        try expect(!is_same_cell or before < after);
    }
}

test "kompute_grid: a grid too fine for its buffers gets wider cells, never too many" {
    const world: Vec2 = .{ 64, 36 };
    const layout: Layout = layoutFor(.{
        .particle_count = test_particles,
        .world = world,
        .reach = 1,
        .wraps = true,
        .most_cells = test_cells,
    });
    try expect(layout.columns * layout.rows <= test_cells);
    // Two cells are still at least a reach, and the columns still make up the whole world.
    try expect(2 * layout.cell_size[0] >= 1 and 2 * layout.cell_size[1] >= 1);
    try expectApproxEqAbs(world[0], _f32(layout.columns) * layout.cell_size[0], 1e-4);
    try expectApproxEqAbs(world[1], _f32(layout.rows) * layout.cell_size[1], 1e-4);
}
