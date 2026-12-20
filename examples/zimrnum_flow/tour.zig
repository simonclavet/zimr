//! examples/zimrnum_flow/tour.zig - THE TOUR (`src/notes/zimrnum_flow_plan.md`, 9.9, D30 and U10): nine stops in the
//! order of iMF's step and of the explainer's figures, each a title, a paragraph, the figure it draws and the board it
//! sets - the probe's point and its r, what is behind the dots, the sampler, the field, the boxes and, where a network
//! trains, its method and output. A pure function of the stop: "Next" always sets the same board, and a check holds
//! every stop's board to the panel's own values (`choices.zig`; network_tests.zig). Between two stops the visitor plays
//! freely; the next "Next" sets the next stop's board whatever was moved.

const choices = @import("choices.zig");
const network = @import("network.zig");
const particles = @import("particles.zig");

/// THE STOPS, in the order the tour takes them.
pub const Stop = enum(u8) {
    pairs,
    one_euler_step,
    one_jump,
    boundary,
    area,
    identity,
    two_wires,
    train_it,
    landing,
};

pub const stop_count: usize = @typeInfo(Stop).@"enum".field_names.len;

/// WHAT A STOP SETS ON THE PAGE: the probe - shown - at its point, its chord back to r; what is behind the dots; the
/// sampler and the field the dots cross; the board's boxes; and, at the stops that train a network, its method and
/// its output - null where the visitor's choice stands.
pub const Board = struct {
    probe_time: f64,
    probe_place: f64,
    probe_landing_time: f64,
    background: choices.Background,
    steps: particles.Steps,
    along: particles.Along,
    source: choices.FieldSource,
    pairing: choices.Pairing,
    shows_exact_paths: bool,
    shows_pairs: bool,
    shows_sampler_paths: bool,
    shows_identity: bool,
    shows_wires: bool,
    method: ?network.Method,
    output: ?network.Output,
};

/// THE BOARD THE STOPS START FROM: the page's own at its start - the probe on the noise at t = 1, its chord back to
/// t = 0, the density behind the dots, 64 Euler steps through the exact field, the pairs at random, the exact paths.
const start_board: Board = .{
    .probe_time = 1.0,
    .probe_place = 0.5,
    .probe_landing_time = 0.0,
    .background = .density,
    .steps = .sixty_four,
    .along = .velocity,
    .source = .exact,
    .pairing = .independent,
    .shows_exact_paths = true,
    .shows_pairs = false,
    .shows_sampler_paths = false,
    .shows_identity = false,
    .shows_wires = false,
    .method = null,
    .output = null,
};

/// THE BOARD `stop` SETS: the start's, with what the stop shows changed.
pub fn board(stop: Stop) Board {
    var stop_board: Board = start_board;
    switch (stop) {
        .pairs => {
            // The probe mid-board, its chord shrunk to the tangent: the pairs through it and their average slope - the
            // board's own pairs left off, which would bury the probe's thirteen.
            stop_board.probe_time = 0.5;
            stop_board.probe_landing_time = 0.5;
        },
        .one_euler_step => {
            stop_board.steps = .one;
            stop_board.shows_sampler_paths = true;
        },
        .one_jump => {
            stop_board.steps = .one;
            stop_board.along = .average_velocity;
            stop_board.shows_sampler_paths = true;
        },
        .boundary => {
            // r a 64th before t: the chord all but the tangent, the visitor's to drag the last step.
            stop_board.probe_time = 0.75;
            stop_board.probe_landing_time = 47.0 / 64.0;
            stop_board.background = .average_velocity;
        },
        .area => {},
        .identity => {
            stop_board.probe_time = 0.75;
            stop_board.probe_landing_time = 0.25;
            stop_board.shows_identity = true;
        },
        .two_wires => {
            // Mid-board, at the middle place: over the two bumps' gap, where the paths fan out.
            stop_board.probe_time = 0.5;
            stop_board.probe_place = 0.0;
            stop_board.background = .stretch;
            stop_board.shows_wires = true;
        },
        .train_it => {
            stop_board.steps = .one;
            stop_board.along = .average_velocity;
            stop_board.background = .network_error;
            stop_board.method = .improved_mean_flow;
            stop_board.output = .velocity;
        },
        .landing => {
            // The chord at the boundary, where x-hat is the denoiser: the visitor drags r to 0.
            stop_board.probe_landing_time = 1.0;
            stop_board.background = .landing;
            stop_board.method = .improved_mean_flow;
            stop_board.output = .landing;
        },
    }
    return stop_board;
}

/// The stop after `stop`, or none after the last.
pub fn next(stop: Stop) ?Stop {
    const index: usize = @backingInt(stop);
    const is_the_last: bool = index + 1 == stop_count;
    if (is_the_last) {
        return null;
    }
    return @fromBackingInt(@intCast(index + 1));
}

/// A STOP's TITLE.
pub fn title(stop: Stop) []const u8 {
    return switch (stop) {
        .pairs => "The pairs and their average",
        .one_euler_step => "One Euler step lands on the mean",
        .one_jump => "One jump lands where the path does",
        .boundary => "The chord shrinks to the tangent",
        .area => "An average is an area",
        .identity => "The identity is a sliver",
        .two_wires => "Which way to differentiate",
        .train_it => "Train it: iMF against MeanFlow",
        .landing => "Predict the landing",
    };
}

/// THE EXPLAINER's FIGURE a stop draws ("Improved Mean Flows explained", Simon's; the plan's 9.3).
pub fn figure(stop: Stop) []const u8 {
    return switch (stop) {
        .pairs => "the explainer's Figure 2",
        .one_euler_step => "the explainer's Figure 3",
        .one_jump => "the explainer's Figure 1",
        .boundary => "the explainer's Figure 1, r dragged",
        .area => "the explainer's Figure 4",
        .identity => "the explainer's Figure 5",
        .two_wires => "the explainer's Figures 7 and 8",
        .train_it => "the explainer's Figure 8",
        .landing => "pMF's x-prediction",
    };
}

/// THE STOPS' PARAGRAPHS: what the board each sets shows, and what to do there.
const pairs_paragraph: []const u8 = "Flow matching joins each noise e, on the right, to a point x of your drawing, " ++
    "on the left, by a straight line ('the pairs', behind the dots, shows the newest). Through the white probe pass " ++
    "many of them, in violet: the green tangent's slope is their average, the velocity v. The lines cross; the grey " ++
    "paths the velocity draws never do.";
const one_euler_step_paragraph: []const u8 = "One Euler step: each dot follows the velocity it meets at t = 1 " ++
    "straight to t = 0. There the velocity is the pairs' average, e minus your drawing's mean, so every dot lands " ++
    "on the mean - the bars pile up in one place, and the sampler's paths run straight to it.";
const one_jump_paragraph: []const u8 = "Now one jump: the pink chord from the probe goes straight to where its " ++
    "white path lands at t = 0. Its slope is the average velocity u over the jump - what a mean flow learns. One " ++
    "jump a dot, and the bars fill your drawing.";
const boundary_paragraph: []const u8 = "Drag the pink handle along the white path up to the probe: as r comes to " ++
    "t, the chord shrinks onto the green tangent - u at r = t is v, the boundary. Behind the dots, u to your r at " ++
    "every point: a mean flow learns them all.";
const area_paragraph: []const u8 = "Under the board, the green curve is v along the white path from r to t: the " ++
    "area under it is how far the path moves. The pink rectangle, (t - r) times u, holds the same area - an average " ++
    "velocity is that area over the jump's length.";
const identity_paragraph: []const u8 = "Move t by a sliver dt: the area under v grows by v dt, the rectangle by " ++
    "u dt and (t - r) du. So v = u + (t - r) du/dt - the identity iMF trains: the network's u, plus its own " ++
    "derivative along the path, held to the velocity.";
const two_wires_paragraph: []const u8 = "iMF takes du/dt along its own velocity, MeanFlow along each pair's e - x. " ++
    "Both aim at the same u, but MeanFlow's errors carry each pair's scatter times the jump's stretch A - wide " ++
    "where the paths fan out over the gap. The two rows under the probe show the pairs' errors each way.";
const train_it_paragraph: []const u8 = "A network learns u from the pairs, by iMF. Under Learning, its chart shows " ++
    "the field's gap and the one jump falling, and its triangle which jumps it has learned. Then choose MeanFlow " ++
    "under The network: where your drawing has a gap, its loss climbs as it learns.";
const landing_paragraph: []const u8 = "A network can output where its chord heads, x-hat, rather than a velocity - " ++
    "pMF's x-prediction: a bounded answer near the data, where a velocity grows like 1/t. Behind the dots, each " ++
    "point by where its chord to r lands: drag the pink handle from t to 0, and the denoiser's blur sharpens into " ++
    "the transport.";

/// A STOP's PARAGRAPH.
pub fn paragraph(stop: Stop) []const u8 {
    return switch (stop) {
        .pairs => pairs_paragraph,
        .one_euler_step => one_euler_step_paragraph,
        .one_jump => one_jump_paragraph,
        .boundary => boundary_paragraph,
        .area => area_paragraph,
        .identity => identity_paragraph,
        .two_wires => two_wires_paragraph,
        .train_it => train_it_paragraph,
        .landing => landing_paragraph,
    };
}
