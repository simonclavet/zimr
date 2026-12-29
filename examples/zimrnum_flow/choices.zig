//! examples/zimrnum_flow/choices.zig - THE PANEL's CHOICES (`src/notes/zimrnum_flow_plan.md`, 4.10, 9.9 and U10): what
//! the board shows behind its dots, where the dots' field comes from, how the pairs are made, how far the probe and
//! its chord's end may be dragged, which fields the sampler may jump through and where its steps may carry noise - read
//! by the page and by its tour (`tour.zig`), so that a stop of the tour sets nothing the panel itself would not, and a
//! check can hold it to that.

const particles = @import("particles.zig");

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

/// HOW THE PAIRS ARE MADE (the plan's 4.4, D7, 10.7): each start with any end of the drawing - flow matching as it is
/// trained - or with its own landing, T(e); or by rank within groups of B, minibatch OT, between the two.
pub const Pairing = enum(i32) { independent = 0, sorted = 1, minibatch = 2 };

/// MINIBATCH OT's GROUP SIZES the panel offers (the plan's 10.7, D37): powers of two from 2 to 64.
pub const minibatch_sizes = [_]u32{ 2, 4, 8, 16, 32, 64 };

/// WHETHER `pairing` HAS A CLOSED FORM (the plan's 10.7, D39): at random and sorted; minibatch pairs have none - the
/// exact source is not offered for them, and the board's exact layers are off.
pub fn pairingHasClosedForm(pairing: Pairing) bool {
    return pairing != .minibatch;
}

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

/// WHETHER THE SAMPLER's STEPS MAY CARRY NOISE (the plan's 10.5, T1, and V2): under Euler alone (D35) - a jump's
/// velocity is an average over the step, which says nothing of the score - through any field: the score is read from
/// the field's own velocity, the exact answer's, the counts' or the network's (`particles.scoreFromVelocity`), so its
/// pull is as good as that field.
pub fn noiseIsOffered(along: particles.Along) bool {
    return along == .velocity;
}

/// Whether `time` is one of the board's 64ths, where the chord's end snaps.
// lint:off dead-code: verified by zimrnum_flow tests
pub fn isOnTheSixtyFourths(time: f64) bool {
    const steps: f64 = time * chord_end_steps;
    return steps == @round(steps);
}
