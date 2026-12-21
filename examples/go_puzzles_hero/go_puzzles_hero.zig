//! go puzzles hero - rounds against the computer, in turn: a fight, Atari Go on 10 x 10 with outposts on a ladder that
//! keeps it balanced; a life puzzle; a kill puzzle. A puzzle is a ladder of starts along its book's correct line,
//! the kinds alternating - each later start two moves on, the move given to the other side at every other step, so a
//! kill problem's next step is a life problem and the other way round. Losing a puzzle gives its next, later start;
//! solving one goes back a start, towards the full problem, whose solving ends the round. There is no undo, and no
//! giving up: a fight is played to its end, and a problem failed three times offers a hint - the move to play, shown
//! for half a second.
//!
//! It is goban, made another way (`goban.appFor`): the rules, the problems and their ladders, the computer, the board
//! and its sounds are all goban's. Only the choice of rounds and of the buttons are this file's.
const goban = @import("goban");

/// goban's panic handler, which reports through the engine.
pub const panic = goban.panic;

/// The pictures shown as a reward at each new level (`goban.RewardSettings`): photographs of cats from Wikimedia
/// Commons' category "Humorous cats", each scaled to 600 pixels on its longer side (assets/textures/cats/README.md
/// names them).
const reward_images: []const []const u8 = @import("assets").cats.files();

/// What makes this app of goban's: its fight, its problems, and the hero's buttons.
const variant: goban.AppVariant = .{
    .title = "zimr - go puzzles hero",
    .interface = .hero_buttons,
    .hero = true,
    .problem_families = &goban.problem_families,
    // The group to save or to kill is plain from the position: no mark on it.
    .marks_target = false,
    // A test of asking for support: after two puzzles solved, a window with a link and a password box.
    // .paywall = .{},
    // A picture at each new level, with cheering and clapping.
    .reward_images = reward_images,
    .reward_sound = @import("assets").cheering_and_clapping.bytes(),
    .fixed_game = .{
        // 10 x 10, the outposts on the second and third lines, never in front of the starting square.
        .settings = .{
            .board_size = 10,
            .capture_goal = 1,
            .scattered = .{ .black_count = 2, .nearest_line = 1, .farthest_line = 2, .keeps_square_front_clear = true },
        },
        .players = .{ .kind = .against_computer, .person_stone = .black },
    },
    .outpost_ladder = .{ .person_start = 2 },
    // Long enough to see the fight's last capture.
    .restart_after_win_seconds = 1.5,
};

/// The program.
pub const app = goban.appFor(variant);
