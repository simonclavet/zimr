//! examples/ball_tree_lab - SIMON's BALL TREE, DRAWN (`src/notes/motion_matching_plan.md`, D16: flomo's
//! BallTreeTestbed, grown up).
//!
//! Click to drop points, or scatter clusters of them. The tree - zimrnum's `zn.BallTree` - is rebuilt at every change,
//! and its balls are drawn level by level: each child's ball around its representative (a real point, the one nearest
//! its cluster's mean), holding every point under it. The mouse is the query, and each ball is coloured by what the
//! search did with the node inside: VISITED in green, set WAITING and then left in amber (the best had been found
//! nearer than anything in the ball could be), never reached in grey. The search is exact, or stops within a budget
//! of points read; the brute force (`zn.nearestRow`) answers beside it, and the line at the bottom says whether the
//! two agree.

const std = @import("std");
const Allocator = std.mem.Allocator;
const ArrayList = std.ArrayList;
const z = @import("zimr");
const zm = @import("zm");
const zn = @import("zn");

const Color = zm.Color;
const Vec2 = zm.Vec2;
const clamp = zm.clamp;

/// Children a node holds: few, so that the levels show.
const children_per_node: usize = 8;
const Tree = zn.BallTree(children_per_node);

const background: Color = .{ .r = 15, .g = 23, .b = 42, .a = 255 };
const square_edge: Color = .{ .r = 51, .g = 65, .b = 85, .a = 255 };
const point_color: Color = .{ .r = 203, .g = 213, .b = 225, .a = 255 };
const visited_color: Color = .{ .r = 74, .g = 222, .b = 128, .a = 255 };
const waited_color: Color = .{ .r = 251, .g = 191, .b = 36, .a = 255 };
const untouched_color: Color = .{ .r = 100, .g = 116, .b = 139, .a = 160 };
const answer_color: Color = .{ .r = 255, .g = 255, .b = 255, .a = 255 };
const brute_force_color: Color = .{ .r = 248, .g = 113, .b = 113, .a = 255 };
const text_color: Color = .{ .r = 226, .g = 232, .b = 240, .a = 255 };

/// THE TREE OF THE POINTS AS THEY ARE, with what drawing it needs: each node's level (the root's 0) and its part in
/// the last search.
const BuiltTree = struct {
    tree: Tree,
    scratch: zn.BallTreeScratch,
    node_states: []zn.BallTreeNodeState,
    node_levels: []u32,
    deepest_level: u32,

    fn deinit(built: *BuiltTree, gpa: Allocator) void {
        built.tree.deinit(gpa);
        built.scratch.deinit(gpa);
        gpa.free(built.node_states);
        gpa.free(built.node_levels);
        built.* = undefined;
    }
};

/// WHAT THE MOUSE's QUERY FOUND: the tree's answer, and the brute force's row for the same query.
const QueryResult = struct {
    answer: zn.BallTreeAnswer,
    brute_force_row: usize,
};

/// WHERE THE POINTS' SQUARE IS ON THE SCREEN: the largest square the window holds with a margin round it - its
/// top-left corner and its side. A point's x and y, each in [0, 1], are its place across and down the square.
const Square = struct {
    corner: Vec2,
    side: f32,

    fn toScreen(square: Square, x: f32, y: f32) Vec2 {
        return .{ square.corner[0] + x * square.side, square.corner[1] + y * square.side };
    }
};

const State = struct {
    gpa: Allocator,
    font: z.Font,
    ui_host: z.UiHost,
    /// The points, x then y: the table the tree is built on, two numbers a row.
    points: ArrayList(f32) = .empty,
    built: ?BuiltTree = null,
    points_changed: bool = true,
    /// Balls are drawn down to this level.
    shown_level: u32 = 3,
    budgeted: bool = false,
    point_budget: u32 = 40,
    rng: zn.Rng,
    draws: u32 = 0,
};

/// The index of the next random draw.
fn nextDraw(s: *State) u32 {
    const draw: u32 = s.draws;
    s.draws +%= 1;
    return draw;
}

/// SIX CLUSTERS OF FIFTY POINTS: each centre uniform inside the square, each point a normal draw around it.
fn scatterClusters(s: *State) !void {
    const cluster_count: usize = 6;
    const points_per_cluster: usize = 50;
    const spread: f32 = 0.05;
    for (0..cluster_count) |_| {
        const center_x: f32 = s.rng.uniform(f32, nextDraw(s), 0.15, 0.85);
        const center_y: f32 = s.rng.uniform(f32, nextDraw(s), 0.15, 0.85);
        for (0..points_per_cluster) |_| {
            const x: f32 = clamp(center_x + spread * s.rng.normal(f32, nextDraw(s)), 0, 1);
            const y: f32 = clamp(center_y + spread * s.rng.normal(f32, nextDraw(s)), 0, 1);
            try s.points.appendSlice(s.gpa, &.{ x, y });
        }
    }
    s.points_changed = true;
}

/// THE TREE REBUILT for the points as they are now, the old one freed; no tree for no points. The build makes every
/// node after its parent, so one pass over the nodes in order gives each its level.
fn rebuildTree(s: *State) !void {
    if (s.built) |*built| {
        built.deinit(s.gpa);
        s.built = null;
    }
    s.points_changed = false;
    const no_points: bool = s.points.items.len == 0;
    if (no_points) {
        return;
    }
    var tree: Tree = try .build(s.gpa, s.points.items, 2, .{ .seed = 1 });
    errdefer tree.deinit(s.gpa);
    var scratch: zn.BallTreeScratch = try tree.makeScratch(s.gpa);
    errdefer scratch.deinit(s.gpa);
    const node_states: []zn.BallTreeNodeState = try s.gpa.alloc(zn.BallTreeNodeState, tree.nodes.len);
    errdefer s.gpa.free(node_states);
    @memset(node_states, .untouched);
    const node_levels: []u32 = try s.gpa.alloc(u32, tree.nodes.len);
    @memset(node_levels, 0);
    var deepest_level: u32 = 0;
    for (tree.nodes, 0..) |node, parent| {
        for (node.child_nodes[0..node.child_count]) |child_node| {
            if (child_node == Tree.no_node) {
                continue;
            }
            node_levels[child_node] = node_levels[parent] + 1;
            deepest_level = @max(deepest_level, node_levels[child_node]);
        }
    }
    s.built = .{
        .tree = tree,
        .scratch = scratch,
        .node_states = node_states,
        .node_levels = node_levels,
        .deepest_level = deepest_level,
    };
}

/// THE MOUSE's QUERY ANSWERED by the tree - each node's part told into the drawing's states - and by the brute
/// force.
fn search(s: *State, built: *BuiltTree, query: [2]f32) !QueryResult {
    const budget: ?u32 = if (s.budgeted) s.point_budget else null;
    const options: zn.BallTreeSearch = .{ .row_budget = budget, .node_states = built.node_states };
    const answer: zn.BallTreeAnswer = try built.tree.nearest(&query, options, &built.scratch);
    const brute_force: zn.NearestRow = try zn.nearestRow(s.points.items, 2, &query);
    return .{ .answer = answer, .brute_force_row = brute_force.row };
}

/// The largest square the window holds, 24 pixels in from its nearer edges.
fn squareInWindow(f: *z.Frame) Square {
    const width: f32 = f.window.widthf();
    const height: f32 = f.window.heightf();
    const margin: f32 = 24;
    const side: f32 = @max(16, @min(width, height) - 2 * margin);
    return .{ .corner = .{ (width - side) / 2, (height - side) / 2 }, .side = side };
}

/// The point of row `row`, on the screen.
fn pointOnScreen(s: *const State, square: Square, row: usize) Vec2 {
    return square.toScreen(s.points.items[2 * row], s.points.items[2 * row + 1]);
}

/// EVERY BALL DOWN TO THE SHOWN LEVEL, coloured by its node's part in the last search, its representative a dot.
fn drawBalls(f: *z.Frame, s: *const State, built: *const BuiltTree, square: Square) void {
    for (built.tree.nodes) |node| {
        for (0..node.child_count) |child| {
            const child_node: u32 = node.child_nodes[child];
            if (child_node == Tree.no_node) {
                continue;
            }
            const too_deep: bool = built.node_levels[child_node] > s.shown_level;
            if (too_deep) {
                continue;
            }
            const center: Vec2 = pointOnScreen(s, square, node.representative_of[child]);
            const radius: f32 = @sqrt(node.squared_radii[child]) * square.side;
            const color: Color = switch (built.node_states[child_node]) {
                .visited => visited_color,
                .waited => waited_color,
                .untouched => untouched_color,
            };
            f.gl.circle(center, radius, .{ .color = color, .outline = 1.5 });
            f.gl.circle(center, 3.5, .{ .color = color });
        }
    }
}

fn deinit(gpa: Allocator, s: *State) void {
    if (s.built) |*built| {
        built.deinit(gpa);
    }
    s.points.deinit(gpa);
    s.ui_host.deinit();
    z.unloadFont(gpa, s.font);
}

fn initState(gpa: Allocator, f: *z.Frame, s: *State) !void {
    const font: z.Font = try z.loadFont(f, gpa, @embedFile("atkinson_mono_ttf"), 22);
    s.* = .{
        .gpa = gpa,
        .font = font,
        .ui_host = z.UiHost.init(gpa, font),
        .rng = zn.Rng.init(7),
    };
    try scatterClusters(s);
}

fn update(f: *z.Frame, s: *State) void {
    z.clearViewport(f, background);

    // The UI first, so that whether the mouse is over it is known before the mouse is used.
    const u: z.ui_real.Ui = s.ui_host.begin(f);
    if (u.window("ball tree", .{})) |w| {
        defer w.close();
        const point_count: usize = s.points.items.len / 2;
        const node_count: usize = if (s.built) |built| built.tree.nodes.len else 0;
        const deepest_level: u32 = if (s.built) |built| built.deepest_level else 0;
        u.text("{d} points, {d} nodes, {d} levels", .{ point_count, node_count, deepest_level + 1 });
        u.text("at most {d} children a node", .{children_per_node});
        if (u.button("scatter six clusters", .{})) {
            scatterClusters(s) catch |err| std.log.err("ball_tree_lab: scattering failed: {t}", .{err});
        }
        if (u.button("clear", .{})) {
            s.points.clearRetainingCapacity();
            s.points_changed = true;
        }
        _ = u.slider("levels drawn", &s.shown_level, .{ .min = 1, .max = 8, .fmt = "{d}" });
        _ = u.checkbox("within a budget of points read", &s.budgeted);
        if (s.budgeted) {
            _ = u.slider("budget", &s.point_budget, .{ .min = 1, .max = 400, .fmt = "{d}" });
        }
    }
    const is_mouse_on_ui: bool = u.wantCaptureMouse();

    // The mouse in the square's own coordinates: the query, and where a click drops a point.
    const square: Square = squareInWindow(f);
    const mouse: Vec2 = z.getMousePosition(f.input);
    const across: f32 = (mouse[0] - square.corner[0]) / square.side;
    const down: f32 = (mouse[1] - square.corner[1]) / square.side;
    const query: [2]f32 = .{ across, down };
    const inside_across: bool = query[0] >= 0 and query[0] <= 1;
    const inside_down: bool = query[1] >= 0 and query[1] <= 1;
    const mouse_in_square: bool = !is_mouse_on_ui and inside_across and inside_down;
    const clicked: bool = z.isMouseButtonPressed(f.input, .left);
    if (clicked and mouse_in_square) {
        s.points.appendSlice(s.gpa, &query) catch |err| {
            std.log.err("ball_tree_lab: no room for a point: {t}", .{err});
        };
        s.points_changed = true;
    }
    if (s.points_changed) {
        rebuildTree(s) catch |err| std.log.err("ball_tree_lab: the tree did not build: {t}", .{err});
    }

    var result: ?QueryResult = null;
    if (s.built) |*built| {
        if (mouse_in_square) {
            if (search(s, built, query)) |found| {
                result = found;
            } else |err| {
                std.log.err("ball_tree_lab: the search failed: {t}", .{err});
            }
        } else {
            @memset(built.node_states, .untouched);
        }
    }

    // The square, the balls, the points, and the answers.
    f.gl.rect(
        .{ .x = square.corner[0], .y = square.corner[1], .width = square.side, .height = square.side },
        .{ .color = square_edge, .outline = 1 },
    );
    if (s.built) |*built| {
        drawBalls(f, s, built, square);
    }
    for (0..s.points.items.len / 2) |row| {
        f.gl.circle(pointOnScreen(s, square, row), 2, .{ .color = point_color });
    }
    if (result) |found| {
        const answer_point: Vec2 = pointOnScreen(s, square, found.answer.nearest.row);
        f.gl.line(mouse, answer_point, .{ .color = answer_color, .thickness = 2 });
        f.gl.circle(answer_point, 6, .{ .color = answer_color, .outline = 2 });
        const answers_agree: bool = found.answer.nearest.row == found.brute_force_row;
        if (!answers_agree) {
            const brute_force_point: Vec2 = pointOnScreen(s, square, found.brute_force_row);
            f.gl.circle(brute_force_point, 8, .{ .color = brute_force_color, .outline = 2 });
        }
        const node_count: usize = if (s.built) |built| built.tree.nodes.len else 0;
        const verdict: []const u8 = if (answers_agree) "the brute force's point" else "not the brute force's (red)";
        f.gl.textf(
            .{ 16, f.window.heightf() - 28 },
            "visited {d} of {d} nodes, read {d} of {d} points{s} - {s}",
            .{
                found.answer.nodes_visited,
                node_count,
                found.answer.rows_read,
                s.points.items.len / 2,
                if (found.answer.stopped_by_budget) ", stopped by the budget" else "",
                verdict,
            },
            .{ .size = 14, .color = text_color, .font = &s.font },
        );
    } else {
        f.gl.text(
            .{ 16, f.window.heightf() - 28 },
            "click to drop points; the mouse is the query",
            .{ .size = 14, .color = text_color, .font = &s.font },
        );
    }

    s.ui_host.render(f);
}

pub const app: z.AppSpec(State) = .{
    .config = .{
        .window = .{
            .title = "zimr - ball tree lab",
            .width = 900,
            .height = 800,
            .scale_mode = .responsive,
            .depth_format = null,
        },
    },
    .init = initState,
    .memory = .managed,
    .deinit = deinit,
    .update = update,
};
