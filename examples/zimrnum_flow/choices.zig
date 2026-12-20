//! examples/zimrnum_flow/choices.zig - THE PANEL's CHOICES (`src/notes/zimrnum_flow_plan.md`, 4.10, 9.9 and U10): what
//! the board shows behind its dots, where the dots' field comes from, how the pairs are made, how far the probe and
//! its chord's end may be dragged, and which fields the sampler may jump through - read by the page and by its tour
//! (`tour.zig`), so that a stop of the tour sets nothing the panel itself would not, and a check can hold it to that.

/// WHAT THE BOARD SHOWS BEHIND ITS DOTS of the field it reads (the plan's 4.2, 9.6).
pub const Background = enum(i32) {
    density = 0,
    velocity = 1,
    /// The plan's 9.6: u to the probe's chord end r, where each point lands (x_hat), the jump's stretch - the exact
    /// field's, r clamped to each cell's own time.
    average_velocity = 2,
    landing = 3,
    stretch = 4,
    /// |u_network - u_exact| to min(r, t), weighted by p_t (U6).
    network_error = 5,
    none = 6,
};

/// The backgrounds as the panel's list names them, in the order of `Background`.
pub const background_names = [_][]const u8{
    "density",
    "velocity v",
    "average velocity u to r",
    "where it lands, x-hat",
    "the jump's stretch",
    "the network's error",
    "none",
};

/// WHERE THE DOTS' FIELD COMES FROM (the plan's 4.10): the exact answer, counting, or the network.
pub const FieldSource = enum(i32) { exact = 0, counted = 1, network = 2 };

/// HOW THE PAIRS ARE MADE (the plan's 4.4, D7): each start with any end of the drawing - flow matching as it is
/// trained - or with its own landing, T(e).
pub const Pairing = enum(i32) { independent = 0, sorted = 1 };

/// THE PROBE's EARLIEST TIME: it is dragged no nearer the data than this - the pairs through a point at t = 0 say
/// nothing.
pub const probe_earliest_time: f64 = 1.0 / 64.0;

/// THE CHORD's END SNAPS to the board's 64ths of time - the exact tables' rows - where it is dragged.
pub const chord_end_steps: f64 = 64.0;

/// WHETHER THE SAMPLER MAY JUMP through a field from `source`: jumps follow the average velocity, which the exact
/// field has and counting does not; a network has it when it learns a mean flow (`network_learns_a_mean_flow`).
pub fn jumpsAreOffered(source: FieldSource, network_learns_a_mean_flow: bool) bool {
    return switch (source) {
        .exact => true,
        .counted => false,
        .network => network_learns_a_mean_flow,
    };
}

/// Whether `time` is one of the board's 64ths, where the chord's end snaps.
pub fn isOnTheSixtyFourths(time: f64) bool {
    const steps: f64 = time * chord_end_steps;
    return steps == @round(steps);
}
