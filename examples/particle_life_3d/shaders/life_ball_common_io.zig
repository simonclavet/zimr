//! life_ball_common_io - what `life_ball_vs` hands to `life_ball_fs`. Both name this one struct, so the two cannot
//! disagree.
const zm = @import("zm");
const Vec = zm.Vec;
const Vec2 = zm.Vec2;

pub const Interp = struct {
    /// The kind's colour.
    color: Vec,
    /// Where a pixel is, seen from the ball's middle, in the ball's radii: along the way it goes, and across it. A
    /// flame reaches farther back than the ball.
    corner: Vec2,
    /// The way it goes in the picture, one long: right and up.
    heading: Vec2,
    /// How far the flame reaches, in radii.
    flame: f32,
    /// How wide the ball is, in pixels.
    pixels: f32,
    /// How solid it is: whole at 1, and not there at 0.
    solid: f32,
    /// How brightly it shines without being solid.
    light: f32,
    /// Which way the creature's skin looks here, as the eye sees it: right, up, and toward the eye. Nothing inside a
    /// creature. The fourth says how hot it is.
    outward: Vec,
    /// Where the sun is, as the eye sees it.
    sun: Vec,
};
