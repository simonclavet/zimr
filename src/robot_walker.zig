//! robot_walker - A SIMULATED GENO WHO GOES WHERE A GAME's CAPSULE GOES
//!
//!     Capsule    what a game knows of its player at this moment
//!     Settings   how he is led, and how much he is helped
//!     Walker     Geno behind the capsule: his leader, the land about him, his network and his body
//!
//! A game moves its player as a capsule: at once where a key says, up a step without a leg, and it never falls over.
//! That stays the game's. Geno goes after it in physics, on his legs, and he is what is seen:
//!
//!     the capsule    where he should be now, how fast it goes, and what its player asks
//!        |           guessed 0.13 s ahead, as far as his network looks
//!     his leader     motion matching: his place drawn to the capsule's, each foot laid on the land's steps
//!        |           ten frames, eight of them made anew before each decision, 30 times a second
//!     his network    where each joint is to go, and how stiffly, in the next two steps of the physics
//!        |
//!     his body       60 steps a second: his weight, the friction under his feet, the walls - and THE HELPING FORCE
//!                    (`robot_track.Help`), which draws him after his leader where his legs are too slow
//!
//! OR HE LEADS, AND THE CAPSULE GOES AFTER HIM (`Settings.leads_share`, `Walker.leadCapsule`). The keys then ask his
//! leader alone, who sets out from where the body is; his legs take him as far as they can, helped by the force or not
//! at all; and before each step of the game's physics the capsule asks him how fast to go. It comes to him as a spring
//! that never swings past, and a LEASH between the two (`robot_track.Help.Leash`), on whoever leads the less, keeps
//! them together: it slows who parts from the other, the more the less is left of it, and draws nobody back.
//!
//! WITH NO HELP AT ALL (`Help.most_share` 0) he goes as his network learned to. Where he strays from his leader, or
//! falls, the leader begins again from his body (`Walker.beginFromBody`), and he gets up from where he lies.
//!
//! THE WAY AHEAD IS MADE ANEW (`Walker.lookAgain`). His network asks where his leader will be in 0.13 s. A leader who
//! had walked those frames once could not take them back, and his body would hear a key 0.13 s late. So he is kept as
//! he was at his body's own moment, and walks that 0.13 s again before each decision, from what is asked now.
//!
//! THE LAND is the game's, told a column at a time (`Walker.setTop`): a window of 32 columns a side that goes with him.
//! What the capsule does not get up to is a wall without a top to his body (`Walker.findWalls`), so he comes down where
//! the capsule does.
//!
//! COORDINATES: z up, metres. A place in the game's world is in f64. His own world begins at `Walker.origin`, near
//! where he was begun, so that his numbers stay small; the motions' is y up, inside.

const std = @import("std");
const zm = @import("zm");
const rbt = @import("robot");
const character_input = @import("character_input.zig");
const codecs = @import("codecs.zig");
const dance = @import("robot_dance.zig");
const dynaflow_learner = @import("robot_dynaflow_learner.zig");
const dynaflow_trainer = @import("robot_dynaflow_trainer.zig");
const geno = @import("robot_geno.zig");
const lab = @import("robot_lab.zig");
const matched_character = @import("matched_character.zig");
const mjcf = @import("mjcf.zig");
const motion_matching = @import("motion_matching.zig");
const robot_climb = @import("robot_climb.zig");
const robot_ground = @import("robot_ground.zig");
const robot_mjcf = @import("robot_mjcf.zig");
const robot_stream = @import("robot_stream.zig");
const same_state = @import("same_state.zig");
const track = @import("robot_track.zig");

const Allocator = std.mem.Allocator;
const SnugArena = rbt.SnugArena;
const eql = std.meta.eql;

const Vec = zm.Vec;
const Quat = zm.Quat;
const VecDouble = zm.VecDouble;
const vec = zm.vec;
const vec_zero = zm.vec_zero;
const splat = zm.splat;
const rotate = zm.rotate;
const smoothStep01 = zm.smoothStep01;
const length3 = zm.length3;
const yawOfDirectionYUpRad = zm.yawOfDirectionYUpRad;
const _f32 = zm._f32;
const _f64 = zm._f64;
const _i32 = zm._i32;
const _usize = zm._usize;
const acosRad = zm.acosRad;
const clamp = zm.clamp;
const clamp01 = zm.clamp01;
const clampLength2 = zm.clampLength2;
const lerp = zm.lerp;
const tau = zm.tau;

const CharacterInput = character_input.CharacterInput;
const ChunkShow = lab.ChunkShow;
const Climber = robot_climb.Climber;
const Column = robot_ground.Column;
const Controller = motion_matching.Controller;
const GenoMotions = robot_stream.GenoMotions;
const Ground = robot_ground.Ground;
const Mover = robot_stream.Mover;
const Room = robot_stream.Room;
const TakeFile = matched_character.TakeFile;
const assertf = zm.assertf;
const makeSame = same_state.makeSame;
const frame_seconds: f32 = robot_stream.frame_seconds;

/// Geno's robot model (`robot_geno.writeSymmetricModel`).
const geno_model: []const u8 = @embedFile("geno_xml");

/// WHAT A GAME KNOWS OF ITS PLAYER at this moment: a place in its world, z up, metres; every other vector along the
/// same axes.
pub const Capsule = struct {
    /// The middle of its soles.
    place: VecDouble,
    /// How fast it really goes: not at all before a wall, whatever it is asked.
    velocity: Vec = vec_zero,
    /// How fast and which way it is asked to go, and the way it is to face along the ground (null: any).
    wanted_velocity: Vec = vec_zero,
    facing: ?Vec = null,
    /// Nothing carries it: it jumps or falls.
    is_in_the_air: bool = false,
};

/// JOINTS THAT GIVE WAY, for a network that learned with heavy ones (`Settings.drive`): in each axis of each ball joint
/// turns a quarter of the usual flywheel, and the springs are three times as quick, for with slower ones the joints are
/// too weak to hold him. His leg then meets the ground less like a pole, held as he begins: when he lands, with 3.1
/// times his weight in place of 3.9 at the walk, and with 3.2 in place of 5.1 at the run (Dec 29, 66 s each). The
/// hardest steps of all, one in a minute, are no softer. His feet slide at 0.90 m/s in place of 0.76. They do so too
/// when he is held `firm` on heavy joints; `firm` on light ones they slide at 1.14 (567 s:
/// examples/geno_lab/recipes/twenty_third_night/README.md, "Light flywheels").
pub const light_joints: geno.Drive = .{ .flywheels = 0.5, .hertz = 60 };

/// HOW HE IS LED, AND HOW MUCH HE IS HELPED: as he begins, as little as keeps him on his way, so that one sees a body
/// that weighs something. Measured on Dec 28 and 29 with the game's network, 567 s and more of each, at 3.78 and 6.16
/// m/s over level land, stairs and hills of cubes, with a new wish every second or so
/// (examples/geno_lab/recipes/twenty_third_night/README.md, "What makes the force in the game weak"):
///
///                                                           firm     as he begins
///     pulled, on average, by so many times his weight       1.21     0.74
///     the first blow of a foot, at a walk and at a run      5.2, 7.0     2.8, 3.5 times his weight
///     from the capsule                                      8 cm     6 cm
///     of the way that a wish asks for in its first second,
///     the player makes                                      82 %     72 %
///
/// What makes the difference: a free play for his hips (`letSwing`), half the lead (`leads_share`), and joints that
/// give way (`drive`). With the last two at their old values, and the free play alone, he is pulled by 1.0 and the
/// player loses nothing.
pub const Settings = struct {
    /// THE HELPING FORCE on the land. It draws him wherever his leader's hips are, however low (`none_under`): nobody
    /// lies down in a game, and up steep stairs a leader's hips are low over the land. IT TAKES HIM ALONG AND HARDLY
    /// LIFTS HIM: of what its spring asks for up and down he gets a fifth, which catches him where he sinks.
    ///
    /// Measured on Dec 28 at 3.78 and 6.16 m/s over level land, stairs and hills of cubes, five times 189 s of it, and
    /// held `firm`: 8 cm from the capsule on average, 50 at most, never lost, and pulled by 1.2 times his weight. With
    /// all that the spring asks for it was 1.5 times. With nothing up and down it was 1.1 times, but he stumbled on the
    /// stairs, and his pose was 18 cm from his leader's in place of 14. While steps still held his toes
    /// (`robot_ground.Field.wall_grip`) and there was no leash he was 12 cm away; at 3 times his weight he then lost
    /// the capsule twice in 189 s, and with none under 0.45 m six times.
    ///
    /// THE GROUND CARRIES HIM EITHER WAY: from step to step the force lifts him as much as it presses him, on level
    /// land by up to 2.7 times his weight with all of its spring and by up to 0.9 with a fifth. And either way he
    /// LANDS HARD: the ground bears 7 to 10 times his weight as a foot comes down, about three times what a runner's
    /// does, and he is in the air for 57 steps of 100 at 3.78 m/s and for 63 at 6.16 (47 and 61 with all of it).
    help: track.Help = .{
        .most_share = 2,
        .joints_share = 0.5,
        .turning_frequency = 4,
        .none_under = -10,
        .all_over = -9,
        .lifts_share = 0.2,
        .rest_metres = 0.05,
        .rest_speed = swingingSpeed(0.05),
    },
    /// The most it pulls while the capsule jumps, falls, or stands on something that is no land: as a share of his
    /// weight. There it lifts him too, whatever `help` says.
    most_share_off_the_land: f32 = 5,
    /// AND WHERE HE IS ABOUT TO FALL, HE IS CAUGHT (`Catch`); null: he is not.
    catches: ?Catch = .{},
    /// HELD STILL WHEN STANDING (`Still`), so idle sway and turning on the spot do not drift the capsule or camera.
    /// Null by default so offline practice and benchmarks stay unchanged; games opt in via `.still = .{}`.
    still: ?Still = null,
    /// How fast his leader's place comes to the capsule's: it closes this many times the gap in a second.
    draws_per_second: f32 = 14,
    /// HIS LEADER WAITS FOR HIM: before each decision he comes back by this share of the way to where the body is. So
    /// the two stay near each other, and on steps the leader's feet show his where to go.
    waits_share: f32 = 0.6,
    /// HOW FAST HIS LEADER COMES TO THE SPEED ASKED, in m/s2 (`motion_matching.ControllerSettings.max_acceleration`):
    /// give it what the game's capsule takes at most. Shoes push a body along by about its weight, 10 m/s2, and the
    /// helping force has to give the rest. Measured on Dec 28 over 297 s of keys, on level land and hills, at 3.78 and
    /// 6.16 m/s, with a capsule that closes 11.2 times the gap in a second: with no limit, 69 m/s2 at the start of a
    /// run, he was pulled by 2.3 times his weight in the half second after a key and by 10.8 as he turned right about
    /// at a run; with one of 30 by 2.2 and 4.7, with one of 20 by 1.9 and 3.9.
    max_acceleration: f32 = 30,
    /// HOW MANY TIMES AS FAST AS CAPTURED HIS LEADER's MOTIONS PLAY, at most, where he is asked to go faster than they
    /// go (`motion_matching.SteeringSettings.most_pace`). They reach 4 m/s, and a game asks for 6. With longer strides
    /// alone his leader's feet were left behind after a sharp turn, further than its legs reach, and his own trailed
    /// over the ground as theirs did: he was drawn along like somebody on water skis, by twice his weight. Measured on
    /// Dec 29 over 950 s: off by 0.22 m/s of the speed asked in place of 0.36, and pulled by 0.75 of his weight in
    /// place of 0.86.
    most_pace: f32 = 1.8,
    /// How fast the capsule falls faster, in m/s2.
    capsule_gravity: f32 = 24,
    /// Further than this from the capsule he is begun again beside it, in metres: the game put its player elsewhere.
    begins_again_metres: f32 = 2.5,
    /// IN HOW MANY STEPS HIS NETWORK MAKES A PLAN TO SAVE HIMSELF, where his pose has left his leader's: after each but
    /// the last the plan is tried in physics, all in one frame. One is enough. Measured on the same 189 s: 13.6 cm from
    /// the capsule, never lost, and a decision of 1.2 ms, 5 at most; in five steps, as he is judged, 12.3 cm, and 2.7
    /// ms, 32 at most, which one sees as a jerk of the whole game.
    saving_steps: u32 = 1,
    /// WHO DECIDES WHERE THE PLAYER IS (`Walker.leadCapsule`): at 0 the capsule goes as the keys say, and he comes
    /// after it; at 1 it goes where his body goes, and the keys only tell him where to. Between the two each gives way
    /// to the other by its share. Over 0 the game must ask `leadCapsule` in each step of its physics.
    leads_share: f32 = 0.5,
    /// How calmly the capsule comes to him, where he leads: a spring's frequency, in Hz, that never swings past him.
    capsule_comes_hertz: f32 = 1.5,
    /// HE IS ASKED FOR MORE WHERE HE IS SLOWER THAN HE COULD BE BY NOW (`Walker.noteWhatHeLacks`): on top of the keys
    /// his leader hears so many times what his body lacks of the speed that is due, and this many m/s at most. At 0 his
    /// leader goes as fast as the keys say, and he behind it as fast as he can keep up, which may be slower for good.
    asks_more_share: f32 = 2,
    asks_more_mps: f32 = 1.5,
    /// HOW SOON A NEW WISH IS DUE: what was due goes over into it by so many m/s2, about as fast as a body can that is
    /// held by one weight or two. Counted from the keys themselves he lacks all of a turn right about at once: then his
    /// leader still asked for more when he had made it, and at the run he shot past the speed asked, by 0.6 m/s to 0.9.
    due_mps2: f32 = 16,
    /// But nobody asks him to go faster than that for it. At a walk he can always do a little more; at a run he does
    /// nearly all he can already, and whoever asks for much more makes him fall. With a hand to catch him (`catches`) 8
    /// is no risk; without one, 6 was already as much as he bore.
    fastest_mps: f32 = 8,
    /// THE LEASH between the two (`robot_track.Help.Leash`): how long it is, in metres, how softly it brakes, and the
    /// most it pulls him by, as a share of his weight.
    leash_metres: f32 = 0.6,
    leash_brake_seconds: f32 = 0.15,
    leash_most_share: f32 = 10,
    /// HOW HIS JOINTS ARE DRIVEN: as in the body that his network learned in (null), or otherwise, as with
    /// `light_joints`. Nobody's joints change while he walks: he is begun again with the new ones, beside the capsule.
    drive: ?geno.Drive = light_joints,

    /// A HAND THAT CATCHES HIM, and is not there while he stands: the further his hips lean from upright, the more
    /// quickly he is turned back, from `from_rad` on, and at `whole_rad` with this frequency, in Hz.
    ///
    /// It only turns him. One that also drew him along kept him from falling no better, but he was faster with it: so
    /// in a night of practice he could have learned to lean for it.
    pub const Catch = struct {
        from_rad: f32 = 20 * tau / 360.0,
        whole_rad: f32 = 45 * tau / 360.0,
        turning_frequency: f32 = 8,
    };

    /// HELD STILL WHEN STANDING: once nothing is asked of his feet and `due_velocity` has settled on the ground, his
    /// free play closes, the horizontal pull stiffens to `frequency` (in Hz), and his sway stops pulling the capsule
    /// or his leader away. Does nothing when `help.most_share` is 0, so an unhelped walker is untouched.
    pub const Still = struct {
        frequency: f32 = 5,
        rise_seconds: f32 = 0.2,
    };

    /// HELD FIRMLY, for a game whose player has to go just as the keys say: they alone lead the capsule, and he is
    /// drawn after it by up to four times his weight, without a free play, on the joints that his network learned with.
    pub const firm: Settings = .{
        .help = .{
            .most_share = 4,
            .joints_share = 0.5,
            .none_under = -10,
            .all_over = -9,
            .lifts_share = 0.2,
        },
        .leads_share = 0,
        .asks_more_share = 0,
        .most_pace = 1,
        .drive = null,
        .catches = null,
    };

    /// HELD LIGHTLY, for a network that has practised so (`robot_walker_practice.Hold`): at most his own weight draws
    /// him along, three quarters of the lead are his, his joints are helped by half as much as he begins, and what
    /// turns him upright is a spring sixteen times as soft.
    pub const light: Settings = .{
        .help = .{
            .most_share = 1,
            .joints_share = 0.25,
            .turning_frequency = 1,
            .none_under = -10,
            .all_over = -9,
            .lifts_share = 0.2,
            .rest_metres = 0.05,
            .rest_speed = swingingSpeed(0.05),
        },
        .leads_share = 0.75,
    };

    /// GIVES THE PULL A FREE PLAY, in one number (`track.Help.rest_metres`): so far his hips may swing beside their
    /// place before it asks for anything, and as fast as hips go that swing so far with every step, to and fro 2.5
    /// times in a second. With 5 cm, and so 0.8 m/s, he is pulled by 1.0 of his weight in place of 1.2, and is 10 cm
    /// from the capsule in place of 8 (Dec 29, 945 s: examples/geno_lab/recipes/twenty_third_night/README.md).
    pub fn letSwing(settings: *Settings, metres: f32) void {
        settings.help.rest_metres = metres;
        settings.help.rest_speed = swingingSpeed(metres);
    }

    /// How fast hips go, in m/s, that swing so far to and fro with every step, 2.5 times in a second.
    fn swingingSpeed(metres: f32) f32 {
        return metres * 2.5 * tau;
    }

    /// How much of what is too fast on the leash the capsule gives up, and not his body: as he leads; and where no
    /// force may help him, all of it.
    fn capsuleGivesUp(settings: Settings) f32 {
        const unhelped: f32 = 1 - @min(settings.help.most_share, 1);
        return @max(settings.leads_share, unhelped);
    }

    fn leash(settings: Settings) track.Help.Leash {
        return .{
            .metres = settings.leash_metres,
            .brake_seconds = settings.leash_brake_seconds,
            .gives_up = 1 - settings.capsuleGivesUp(),
            .most_share = settings.leash_most_share,
        };
    }
};

/// ONE STEP OF A GAME's PHYSICS THAT ITS CAPSULE IS ABOUT TO TAKE over the ground (`Walker.leadCapsule`).
pub const CapsuleStep = struct {
    place: VecDouble,
    /// How fast it goes, and how fast it would go after the step if nobody but the keys had a say.
    velocity: Vec,
    keys_velocity: Vec,
    seconds: f32,
    /// How long after his last step (`Walker.step`) this one begins, in seconds.
    seconds_on: f32 = 0,
};

const land_side_bits: u5 = 5;
/// THE WINDOW OF LAND THAT HE IS TOLD, in columns a side: a power of two, since a column is found by its last bits
/// (`robot_ground.Field`). Each is a third of a metre wide.
pub const land_side: i32 = 1 << land_side_bits;
const land_count: usize = land_side * land_side;
const land_side_metres: f64 = _f64(land_side) / _f64(robot_ground.columns_per_metre);
/// How far from the capsule his game tells it, in columns each way (`Walker.setTop`).
pub const told_columns: i32 = 12;

/// A column's top this much over or under the capsule's level is a step for his leader's feet; past it, it is a wall
/// or a drop, and the leader, who goes where the capsule goes, treads on neither.
const most_step: f64 = 0.9;
/// What the capsule steps up at once, in metres: one of the game's steps, and not two (`Walker.findWalls`).
const most_single_step: f32 = 0.45;
/// So far over the land, or so fast on its way up, the capsule has left it: in metres, and m/s.
const off_the_land_metres: f64 = 0.4;
const jumping_speed: f32 = 2;

/// Something holds a capsule that goes at less than this share of what it is asked, for longer than so many seconds.
const goes_nowhere_share: f32 = 0.05;
const held_after_seconds: f32 = 0.05;
/// Over about so many seconds it is noted how fast the capsule goes, and how much slower he goes than is due: about a
/// step of his gait.
const of_late_seconds: f32 = 0.15;

/// How high his hips are over his soles as he stands, in metres: about.
const standing_hips: f32 = 0.86;

/// How long he stands before anybody follows him, in frames: his first ones swing from the pose he is made in.
const settling_frames: usize = 60;

/// His leader's feet and hips on the land, as they begin. The game's stairs are steep and its player runs.
const new_climber: Climber = .{ .keeps_up = true };

/// A place or a way of the robot's world, z up, in the motions', y up.
fn toMotions(place: Vec) Vec {
    return vec(place[0], place[2], -place[1]);
}

/// Where a column of the game's world lies in the window.
fn windowIndex(column: Column) usize {
    const last: i32 = land_side - 1;
    return _usize(column[1] & last) * _usize(land_side) + _usize(column[0] & last);
}

/// HIS BODIES AS THEY ARE TO BE DRAWN (`Walker.drawn`), by the numbers of `names`: each one's place from `origin`, z
/// up, and its turn. The first is the world's own. They are the walker's, until its next step.
pub const Drawn = struct {
    origin: VecDouble,
    names: []const []const u8,
    places: []const Vec,
    turns: []const Quat,
};

/// GENO BEHIND A CAPSULE (this file's head). On the heap, since its parts read each other where they are.
pub const Walker = struct {
    gpa: Allocator,
    settings: Settings,
    /// Geno, his network and what his leader can do.
    document: codecs.xml.Document,
    described: mjcf.Robot,
    imported: robot_mjcf.Imported,
    /// His network, and in `player.drive` how his joints are driven now; and how they were where it learned.
    player: dynaflow_trainer.Player,
    learned_drive: geno.Drive,
    motions: GenoMotions,
    /// Whether all this is another walker's, who frees it (`createBeside`).
    is_beside_another: bool = false,

    /// HIS LEADER, and as he was at the body's own moment of the decision to come (`lookAgain`); and one who has stood
    /// a while, that each beginning copies.
    mover: Mover,
    climber: Climber = new_climber,
    kept_mover: Mover,
    kept_climber: Climber = new_climber,
    standing_mover: Mover,
    room: Room,
    /// Which frame he makes next: 0 is the body's own moment at the decision, 1 a step of the physics after it.
    next_frame: i32 = 0,
    /// A frame as it is made on a flat floor.
    made: []f32,

    /// What the game says: its capsule, and the land's tops in its own heights.
    capsule: Capsule = .{ .place = .{ 0, 0, 0 } },
    /// For how long something has held the capsule along the world's x and along its y; and how fast it was asked to go
    /// over the ground and went, over about the last `of_late_seconds` (`noteWhatHoldsIt`).
    held_seconds: [2]f32 = .{ 0, 0 },
    asked_of_late: Vec = vec_zero,
    went_of_late: Vec = vec_zero,
    /// The speed that is due over the ground by now (`Settings.due_mps2`), and what his body lacks of it, in m/s
    /// (`noteWhatHeLacks`).
    due_velocity: Vec = vec_zero,
    lacks_velocity: Vec = vec_zero,
    /// How much the standing hold (`Settings.still`) is engaged: 0 while moving/airborne/unhelped, 1 at rest.
    still_share: f32 = 0,
    tops: [land_count]f64 = @splat(0),
    /// The land in his world: as his body meets it, and as his leader treads on it (`layLand`).
    body_tops: [land_count]f32 = @splat(0),
    leader_tops: [land_count]f32 = @splat(0),
    /// Which columns the capsule does not get up to (`findWalls`), and whether he stands on one of them.
    walls: [land_count]bool = @splat(false),
    stands_on_a_wall: bool = false,
    is_off_the_land: bool = false,
    /// WHERE HIS CENTRE OF MASS IS at the game's own moment, in his world, and how fast it goes; and where it was
    /// before his last decision, and is after it (`noteCentre`).
    centre: Vec = vec_zero,
    centre_velocity: Vec = vec_zero,
    centre_before: Vec = vec_zero,
    centre_after: Vec = vec_zero,
    /// A body taken down onto the flat floor, for his leader to begin from (`beginFromBody`).
    taken_down: TakenDown,

    /// HIS BODY, following (`robot_lab.ChunkShow`), in an arena of its own; null until his first step.
    arena: SnugArena,
    show: ?ChunkShow = null,
    origin: VecDouble = .{ 0, 0, 0 },
    /// How often he was begun.
    times_begun: u32 = 0,
    /// The pose to draw.
    posed: rbt.Data,

    /// THE NUMBERS OF A BODY TAKEN DOWN onto the flat floor, and the two frames that his leader answers it with there
    /// (`beginFromBody`).
    const TakenDown = struct {
        positions: []f32,
        velocities: []f32,
        made_before: []f32,
        made_now: []f32,

        fn init(gpa: Allocator, model: *const rbt.Model) Allocator.Error!TakenDown {
            var down: TakenDown = undefined;
            down.positions = try gpa.alloc(f32, model.coordinate_count);
            errdefer gpa.free(down.positions);
            down.velocities = try gpa.alloc(f32, model.dof_count);
            errdefer gpa.free(down.velocities);
            down.made_before = try gpa.alloc(f32, model.coordinate_count);
            errdefer gpa.free(down.made_before);
            down.made_now = try gpa.alloc(f32, model.coordinate_count);
            return down;
        }

        fn deinit(down: TakenDown, gpa: Allocator) void {
            gpa.free(down.made_now);
            gpa.free(down.made_before);
            gpa.free(down.velocities);
            gpa.free(down.positions);
        }
    };

    /// GENO WITH THE NETWORK `network` (a player's file, `robot_dynaflow_trainer.Player`) and the motions of `takes`,
    /// here and now, for whoever can wait for him (`Making` for a game that goes on). He stands nowhere until his first
    /// step.
    pub fn create(
        gpa: Allocator,
        network: []const u8,
        takes: []const TakeFile,
        settings: Settings,
    ) !*Walker {
        var making: Making = .{ .gpa = gpa, .network = network, .takes = takes, .settings = settings };
        defer making.deinit();
        return making.finish();
    }

    /// WHAT HIS BODY IS BUILT FROM, `geno_model`, read.
    const Description = struct {
        document: codecs.xml.Document,
        described: mjcf.Robot,

        fn read(gpa: Allocator) !Description {
            var document: codecs.xml.Document = try codecs.xml.parse(gpa, geno_model, null);
            errdefer document.deinit();
            return .{ .document = document, .described = try mjcf.readRobot(gpa, &document) };
        }

        fn deinit(description: *Description) void {
            description.described.deinit();
            description.document.deinit();
            description.* = undefined;
        }
    };

    /// His body as `description` has it and `learned`, his network, both his from here on: the joints driven as they
    /// were where it learned, or as he is to have them. He has no motions yet, and nothing that is made of them
    /// (`makeOwnParts`). Where it fails both are still the caller's.
    fn createBody(
        gpa: Allocator,
        description: Description,
        learned: dynaflow_trainer.Player,
        settings: Settings,
    ) !*Walker {
        var player: dynaflow_trainer.Player = learned;
        player.drive = settings.drive orelse learned.drive;
        var described: mjcf.Robot = description.described;
        player.drive.putInto(&described);
        const walker: *Walker = try gpa.create(Walker);
        errdefer gpa.destroy(walker);
        walker.* = .{
            .gpa = gpa,
            .settings = settings,
            .document = description.document,
            .described = described,
            .imported = try robot_mjcf.build(gpa, &described, geno.physicsOptions()),
            .player = player,
            .learned_drive = learned.drive,
            .motions = undefined,
            .mover = undefined,
            .kept_mover = undefined,
            .standing_mover = undefined,
            .room = undefined,
            .made = undefined,
            .taken_down = undefined,
            .arena = SnugArena.init(gpa),
            .posed = undefined,
        };
        return walker;
    }

    fn destroyBody(walker: *Walker) void {
        const gpa: Allocator = walker.gpa;
        walker.player.deinit(gpa);
        walker.imported.deinit();
        walker.described.deinit();
        walker.document.deinit();
        gpa.destroy(walker);
    }

    /// ANOTHER WALKER IN `first`'s BODY, with his network and his motions, for a crowd of them: each goes his own way,
    /// on a thread of his own if need be, and what they share they only read - so that the room his network does its
    /// sums in is his alone. `first` outlives him, and his joints are driven as `first`'s are. Memory: `gpa`'s.
    pub fn createBeside(
        gpa: Allocator,
        first: *const Walker,
        settings: Settings,
    ) !*Walker {
        const walker: *Walker = try gpa.create(Walker);
        errdefer gpa.destroy(walker);
        walker.* = .{
            .gpa = gpa,
            .settings = settings,
            .document = first.document,
            .described = first.described,
            .imported = first.imported,
            .player = first.player,
            .learned_drive = first.learned_drive,
            .motions = first.motions,
            .is_beside_another = true,
            .mover = undefined,
            .kept_mover = undefined,
            .standing_mover = undefined,
            .room = undefined,
            .made = undefined,
            .taken_down = undefined,
            .arena = SnugArena.init(gpa),
            .posed = undefined,
        };
        errdefer walker.arena.deinit();
        const widths: [4]u32 = first.player.forward.widths;
        walker.player.forward = try dynaflow_learner.HostForward.init(gpa, widths[0], widths[1], widths[3]);
        walker.player.forward.in_file = first.player.forward.in_file;
        walker.player.forward.head_in_file = first.player.forward.head_in_file;
        errdefer walker.player.forward.deinit(gpa);
        try walker.makeOwnParts();
        walker.standing_mover.copyFrom(&first.standing_mover);
        return walker;
    }

    /// HE BECOMES AS `other` IS, who goes about in the same body (`createBeside`) and has begun as he has: how he
    /// stands and moves, what his leader is about to do, and all that his game has told him. Told and answered alike
    /// from here on the two go alike, to the bit; so whatever then differs between them comes of what one did
    /// otherwise.
    pub fn becomeLike(walker: *Walker, other: *const Walker) void {
        const is_alike: bool = walker.player.weights.ptr == other.player.weights.ptr and
            walker.show != null and other.show != null;
        assertf(is_alike, @src(), "a walker of another body, or not begun: {} and {}", .{
            walker.show != null,
            other.show != null,
        });
        // Left alone: what all of them share, and room to work in, which nobody reads before he has written there.
        makeSame(Walker, walker, other, &.{
            "document",
            "described",
            "imported",
            "player",
            "learned_drive",
            "motions",
            "standing_mover",
            "room",
            "taken_down",
            "posed",
            "replay",
            "worlds",
            "bridges",
            "terminal",
            "apart",
            "resume_state",
        });
    }

    /// What is his alone, whoever's body he has: his leader, and where he and his leader's frames are made.
    fn makeOwnParts(walker: *Walker) !void {
        const gpa: Allocator = walker.gpa;
        walker.room = try Room.init(gpa, &walker.motions);
        errdefer walker.room.deinit(gpa);
        walker.made = try gpa.alloc(f32, walker.motions.coordinateCount());
        errdefer gpa.free(walker.made);
        walker.taken_down = try TakenDown.init(gpa, &walker.imported.model);
        errdefer walker.taken_down.deinit(gpa);
        walker.posed = try rbt.Data.initPosed(gpa, &walker.imported.model);
        errdefer walker.posed.deinit();
        const leads: matched_character.Settings = walker.leaderSettings();
        walker.mover = try Mover.init(gpa, &walker.motions, leads);
        errdefer walker.mover.deinit(gpa);
        walker.kept_mover = try Mover.init(gpa, &walker.motions, leads);
        errdefer walker.kept_mover.deinit(gpa);
        walker.standing_mover = try Mover.init(gpa, &walker.motions, leads);
    }

    pub fn destroy(walker: *Walker) void {
        const gpa: Allocator = walker.gpa;
        walker.end();
        walker.arena.deinit();
        walker.standing_mover.deinit(gpa);
        walker.kept_mover.deinit(gpa);
        walker.mover.deinit(gpa);
        walker.posed.deinit();
        walker.taken_down.deinit(gpa);
        gpa.free(walker.made);
        walker.room.deinit(gpa);
        if (walker.is_beside_another) {
            walker.player.forward.deinit(gpa);
            gpa.destroy(walker);
        } else {
            walker.motions.deinit();
            walker.destroyBody();
        }
    }

    /// HIM MADE WHILE THE GAME GOES ON, a piece a step: reading his takes and sorting them for the search is done in
    /// the game's jobs (`GenoMotions.Loader`), and what has to be done on its own thread is spread over its frames.
    pub const Making = struct {
        gpa: Allocator,
        /// A player's file (`robot_dynaflow_trainer.Player`) and the takes, which the caller keeps until he is there.
        network: []const u8,
        takes: []const TakeFile,
        settings: Settings,
        /// WHETHER THE CALLER KEEPS `network` AS LONG AS HE LIVES: then he plays from it as it lies there
        /// (`Player.readInPlace`). Otherwise his weights are copied out of it.
        plays_from_file: bool = false,
        /// The next of the pieces before his motions, in this order.
        piece: enum { network, description, body, motions } = .network,
        /// WHAT OF HIM THERE IS: his network and what his body is built from, then the body, which has both, and his
        /// motions on their way.
        player: ?dynaflow_trainer.Player = null,
        description: ?Description = null,
        walker: ?*Walker = null,
        bind: ?geno.Posed = null,
        loader: ?GenoMotions.Loader = null,

        pub fn deinit(making: *Making) void {
            const gpa: Allocator = making.gpa;
            if (making.loader) |*loader| {
                loader.deinit();
            }
            if (making.bind) |*bind| {
                bind.deinit(gpa);
            }
            if (making.walker) |walker| {
                walker.destroyBody();
            }
            if (making.description) |*description| {
                description.deinit();
            }
            if (making.player) |*player| {
                player.deinit(gpa);
            }
            making.* = undefined;
        }

        /// ONE PIECE MORE, and he himself when that was the last one: the caller's from there on (`Walker.destroy`).
        /// `registry` is the game's table of jobs, with those of `motion_jobs.zig` in it, and `room` is where a job's
        /// result lands (`motion_jobs.MotionsLoader.step`).
        pub fn step(making: *Making, comptime registry: type, room: []u8) !?*Walker {
            if (making.loader) |*loader| {
                const motions: GenoMotions = try loader.step(registry, room) orelse return null;
                return try making.stand(motions);
            }
            try making.goOn();
            return null;
        }

        /// All that is left of him, here and now.
        pub fn finish(making: *Making) !*Walker {
            while (making.loader == null) {
                try making.goOn();
            }
            return making.stand(try making.loader.?.finish());
        }

        /// The next piece of those before his motions.
        fn goOn(making: *Making) !void {
            const gpa: Allocator = making.gpa;
            switch (making.piece) {
                .network => {
                    making.player = if (making.plays_from_file)
                        try .readInPlace(gpa, making.network)
                    else
                        try .read(gpa, making.network);
                    making.piece = .description;
                },
                .description => {
                    making.description = try .read(gpa);
                    making.piece = .body;
                },
                .body => {
                    making.walker = try .createBody(gpa, making.description.?, making.player.?, making.settings);
                    making.description = null;
                    making.player = null;
                    making.piece = .motions;
                },
                .motions => {
                    const body: *const robot_mjcf.Imported = &making.walker.?.imported;
                    making.bind = try geno.readPose(gpa, geno.bind_bvh);
                    making.loader = try GenoMotions.Loader.init(gpa, body, making.bind.?, making.takes);
                },
            }
        }

        /// `motions` are his, and with them he is whole.
        fn stand(making: *Making, motions: GenoMotions) !*Walker {
            const walker: *Walker = making.walker.?;
            walker.motions = motions;
            errdefer walker.motions.deinit();
            try walker.makeOwnParts();
            for (0..settling_frames) |_| {
                walker.standing_mover.step(&walker.motions, &walker.room, .{}, .{}, walker.made);
            }
            making.walker = null;
            return walker;
        }
    };

    /// THE LEADER's SETTINGS: he goes and turns as he is asked, at the capsule's own speed, whatever the captures'
    /// actor did, and his feet pay for it (`motion_matching.SteeringSettings`).
    fn leaderSettings(walker: *const Walker) matched_character.Settings {
        return .{ .controller = .{
            .steering = .{ .velocity_share = 1, .turning_share = 1, .most_pace = walker.settings.most_pace },
            .mirrors = walker.motions.motions.database.hasMirrorImages(),
            .max_acceleration = walker.settings.max_acceleration,
        } };
    }

    /// THE TOP OF ONE COLUMN of the game's world, in the game's heights: columns are a third of a metre wide, and
    /// column 0, 0 has its corner at the world's 0, 0. Of the land about the capsule, 12 columns to each side of it, he
    /// has to be told before each step what he may meet. It is a window: a column takes the place of the one 32 further
    /// on.
    pub fn setTop(walker: *Walker, column: Column, top: f64) void {
        walker.tops[windowIndex(column)] = top;
    }

    /// ONE FRAME OF THE GAME's, `seconds` long, the capsule being where it is at its end: his body goes on for as long,
    /// a decision of 1/30 s at a time and two at most, and is then drawn at the capsule's own moment (`drawn`). His
    /// first step begins him, and one too far from the capsule begins him again.
    pub fn step(walker: *Walker, capsule: Capsule, seconds: f32) !void {
        var decides: bool = try walker.beginStep(capsule, seconds);
        while (decides) {
            decides = walker.finishDecision();
        }
    }

    /// `step` UP TO WHERE HE IS TO DECIDE, for one who has many walkers and asks their network for all of them at once
    /// (`ask`, `answer`). True where a decision is due: he knows all that he is to know for it, and `finishDecision`
    /// takes it. False: the step is over.
    pub fn beginStep(walker: *Walker, capsule: Capsule, seconds: f32) !bool {
        const was_off_the_land: bool = walker.is_off_the_land;
        walker.capsule = capsule;
        walker.noteWhatHoldsIt(seconds);
        walker.noteWhatHeLacks(seconds);
        const has_his_joints: bool = eql(walker.wantedDrive(), walker.player.drive);
        const is_behind_it: bool = walker.show != null and has_his_joints and !walker.hasLostIt();
        if (!is_behind_it) {
            try walker.begin();
            return false;
        }
        walker.layLand();
        walker.noteStill(seconds);
        const show: *ChunkShow = &walker.show.?;
        show.setHelp(walker.helpNow());
        show.fleet.options.task.ground.?.walls_have_tops = walker.stands_on_a_wall;
        const jumps: bool = walker.is_off_the_land and !was_off_the_land and capsule.velocity[2] > jumping_speed;
        if (jumps) {
            walker.jump();
        }
        return walker.beginDecision(seconds);
    }

    /// The decision that `beginStep` began, taken: he chooses, and his body moves. True where the step has one more, as
    /// a slow frame may.
    pub fn finishDecision(walker: *Walker) bool {
        const show: *ChunkShow = &walker.show.?;
        walker.centre_before = walker.centreNow();
        show.finishDecision();
        walker.centre_after = walker.centreNow();
        return walker.beginDecision(0);
    }

    /// `seconds` more to go: a decision begun where one is due for them, and otherwise the step is over.
    fn beginDecision(walker: *Walker, seconds: f32) bool {
        const show: *ChunkShow = &walker.show.?;
        const decides: bool = show.isDueIn(seconds);
        if (decides) {
            show.beginDecision();
        } else {
            walker.noteCentre();
        }
        return decides;
    }

    /// WHAT HE ASKS HIS NETWORK at the decision that has begun, into `out_row` (`player.layout.inputWidth`). False
    /// where he goes on with what it said before: it says three decisions at once.
    pub fn ask(walker: *Walker, out_row: []f32) bool {
        const show: *ChunkShow = &walker.show.?;
        return show.chunk_actor.ask(show.fleet, 0, out_row);
    }

    /// He does `choices` (`player.layout.outputWidth`) in that decision and the ones after it, whoever chose them.
    pub fn answer(walker: *Walker, choices: []const f32) void {
        walker.show.?.chunk_actor.answer(0, choices);
    }

    /// His centre of mass as his body stands, which is up to a decision ahead of the game's moment.
    fn centreNow(walker: *const Walker) Vec {
        const show: *const ChunkShow = &walker.show.?;
        return show.fleet.data[0].subtree_centres_of_mass[show.fleet.root];
    }

    /// Where it is at the game's own moment, and how fast it went over the decision about that moment.
    fn noteCentre(walker: *Walker) void {
        const show: *const ChunkShow = &walker.show.?;
        const gone_share: f32 = clamp01(show.owed_seconds / show.decision_seconds);
        const way: Vec = walker.centre_after - walker.centre_before;
        walker.centre = walker.centre_before + way * splat(gone_share);
        walker.centre_velocity = way / splat(show.decision_seconds);
    }

    /// THE CAPSULE LED BY HIM: how fast it is to go over the ground in the step of the game's physics that it is about
    /// to take. The game then moves it so, through its own collision: it never comes into a wall after him.
    ///
    /// THE KEYS HAVE THEIR SHARE, AND HE HAS HIS (`Settings.leads_share`). His is a critically damped spring from the
    /// capsule to over his centre of mass, damped toward the speed that has: the capsule comes to him as fast as it
    /// can without swinging past, and the swing of his gait, which is quicker than the spring, hardly gets to it.
    /// With both at half, a capsule that is asked for more than he can do runs ahead by a little and stays there: it
    /// has slowed down to him.
    ///
    /// THEN THE LEASH, for what of it is the capsule's (`Settings.capsuleGivesUp`).
    ///
    /// Where its game has just put the capsule elsewhere he has no say: he is begun again beside it in his next step.
    pub fn leadCapsule(walker: *const Walker, about_to: CapsuleStep) Vec {
        if (walker.show == null) {
            return about_to.keys_velocity;
        }
        const settings: Settings = walker.settings;
        const from_origin: VecDouble = about_to.place - walker.origin;
        const place: Vec = vec(_f32(from_origin[0]), _f32(from_origin[1]), 0);
        const his_velocity: Vec = vec(walker.centre_velocity[0], walker.centre_velocity[1], 0);
        const his_place: Vec = vec(walker.centre[0], walker.centre[1], 0) + his_velocity * splat(about_to.seconds_on);
        const is_elsewhere: bool = length3(his_place - place) > settings.begins_again_metres;
        if (is_elsewhere) {
            return about_to.keys_velocity;
        }
        var comes_velocity: Vec = about_to.velocity;
        inline for (0..2) |axis| {
            comes_velocity[axis] += about_to.seconds * rbt.stableSpringAccelToward(
                his_place[axis] + his_velocity[axis] * about_to.seconds - place[axis],
                about_to.velocity[axis],
                his_velocity[axis],
                settings.capsule_comes_hertz,
                1,
                about_to.seconds,
            );
        }
        const moves_share: f32 = 1 - walker.stillShareNow();
        const goes: Vec = lerp(about_to.keys_velocity, comes_velocity, settings.leads_share * moves_share);
        const too_fast: Vec = settings.leash().tooFast(place - his_place, goes - his_velocity);
        return goes - too_fast * splat(settings.capsuleGivesUp() * moves_share);
    }

    /// HE STANDS WHERE THE CAPSULE IS, facing as it does, and his leader goes on from there.
    fn begin(walker: *Walker) !void {
        walker.end();
        const drive: geno.Drive = walker.wantedDrive();
        if (!eql(drive, walker.player.drive)) {
            assertf(!walker.is_beside_another, @src(), "a walker in another's body asks for other joints", .{});
            try drive.putIntoModel(walker.gpa, &walker.imported.model);
            walker.player.drive = drive;
        }
        const place: VecDouble = walker.capsule.place;
        walker.origin = .{
            @floor(place[0] / land_side_metres) * land_side_metres,
            @floor(place[1] / land_side_metres) * land_side_metres,
            place[2],
        };
        walker.layLand();
        walker.mover.copyFrom(&walker.standing_mover);
        const controller: *Controller = &walker.mover.matched.controller;
        const facing: Vec = walker.capsule.facing orelse vec_zero;
        const faces_somewhere: bool = walker.capsule.facing != null;
        controller.pullAnchor(.{
            .position = toMotions(walker.capsuleIn(0)),
            .yaw = if (faces_somewhere) yawOfDirectionYUpRad(toMotions(facing)) else controller.anchor_yaw,
            .share = 1,
            .toes = .go_along,
        });
        walker.climber = new_climber;
        walker.next_frame = -1;
        const base: track.Fleet.Options = .{
            .envs = 1,
            .task = walker.task(),
            .body_names = walker.imported.names,
        };
        walker.show = try .startFollowing(
            walker.arena.allocator(),
            &walker.imported.model,
            walker.leader(),
            &walker.player,
            base,
            ChunkShow.followingSettings(&walker.player),
        );
        const saving: *dynaflow_learner.ActorSettings = &walker.show.?.following.?.saving;
        saving.sampler.steps = walker.settings.saving_steps;
        if (saving.sampler.steps == 1) {
            saving.noise_share = (dynaflow_learner.Rehearsal{}).one_step_noise;
        }
        walker.still_share = 0;
        walker.show.?.setHelp(walker.helpNow());
        walker.centre_before = walker.centreNow();
        walker.centre_after = walker.centre_before;
        walker.noteCentre();
        walker.asked_of_late = vec_zero;
        walker.went_of_late = vec_zero;
        walker.due_velocity = vec_zero;
        walker.lacks_velocity = vec_zero;
        walker.times_begun += 1;
    }

    fn wantedDrive(walker: *const Walker) geno.Drive {
        return walker.settings.drive orelse walker.learned_drive;
    }

    /// His body put away: he is begun again at his next step.
    pub fn end(walker: *Walker) void {
        if (walker.show) |*show| {
            show.end();
            walker.show = null;
        }
        walker.arena.reset();
    }

    fn task(walker: *const Walker) track.Task {
        var on_the_land: track.Task = geno.tracking_task;
        on_the_land.ground = .{
            .side_bits = land_side_bits,
            .heights = &walker.body_tops,
            .walls = &walker.walls,
        };
        return on_the_land;
    }

    /// THE LAND AS IT WAS TOLD, in his world, with what is a wall to the capsule; and whether the capsule has left it.
    fn layLand(walker: *Walker) void {
        const place: VecDouble = walker.capsule.place;
        const under: Column = .{
            @floor(place[0] * _f64(robot_ground.columns_per_metre)),
            @floor(place[1] * _f64(robot_ground.columns_per_metre)),
        };
        const level: f64 = walker.tops[windowIndex(under)];
        const base: f64 = walker.origin[2];
        for (walker.tops, &walker.body_tops, &walker.leader_tops) |top, *body_top, *leader_top| {
            const is_a_step: bool = @abs(top - level) <= most_step;
            body_top.* = _f32(top - base);
            leader_top.* = _f32((if (is_a_step) top else level) - base);
        }
        walker.findWalls(under, _f32(place[2] - base));
        walker.stands_on_a_wall = walker.isOnAWall();
        if (walker.stands_on_a_wall) {
            for (walker.tops, &walker.body_tops) |top, *body_top| {
                body_top.* = _f32(top - base);
            }
        }
        walker.levelLedges(under, level);
        walker.is_off_the_land =
            place[2] - level > off_the_land_metres or walker.capsule.velocity[2] > jumping_speed;
    }

    /// WHAT THE CAPSULE DOES NOT GET UP TO IS A WALL TO HIS BODY (`robot_ground.Field.walls`): outward from the
    /// capsule's column `under`, every top over its `soles` that no step reaches from the ground before it. In the air
    /// the capsule steps up nothing: there it is every such top that is higher than its soles.
    ///
    /// He sees a wall as low as the ground before it, as his leader does: the level that he measures heights from is a
    /// mean of the tops about him (`robot_ground.Ground.levelAt`), and a wall without end has none.
    ///
    /// MEASURED on Dec 28 on 84 jumps at walls of 3 to 12 blocks, 279 s: before this he was more than 25 cm too high
    /// for 75 s of them, on top of the wall or hanging from it, and now for 1.4 s. And walking off a ledge of 5 blocks
    /// he hung on its edge behind the capsule, up to 93 cm from it, and now he is within 14.
    fn findWalls(walker: *Walker, under: Column, soles: f32) void {
        walker.walls = @splat(false);
        const tops: []f32 = &walker.body_tops;
        const gets_up_to: f32 = soles + if (walker.capsule.is_in_the_air) 0 else most_single_step;
        const columns_out: usize = _usize(told_columns) + 1;
        for ([4]Column{ .{ 1, 1 }, .{ -1, 1 }, .{ 1, -1 }, .{ -1, -1 } }) |way| {
            for (0..columns_out) |out_y| {
                for (0..columns_out) |out_x| {
                    if (out_x == 0 and out_y == 0) {
                        continue;
                    }
                    const here: Column = .{ under[0] + way[0] * _i32(out_x), under[1] + way[1] * _i32(out_y) };
                    // The ground before it, toward the capsule: of two columns, the higher.
                    const along_x: Column = .{ here[0] - way[0], here[1] };
                    const along_y: Column = .{ here[0], here[1] - way[1] };
                    const before_x: f32 = tops[windowIndex(if (out_x > 0) along_x else along_y)];
                    const before_y: f32 = tops[windowIndex(if (out_y > 0) along_y else along_x)];
                    const before: f32 = @max(before_x, before_y);
                    const index: usize = windowIndex(here);
                    const is_a_wall: bool = tops[index] > @max(before + most_single_step, gets_up_to);
                    if (is_a_wall) {
                        walker.walls[index] = true;
                        tops[index] = before;
                    }
                }
            }
        }
        walker.openGaps(under);
    }

    /// WHERE THE CAPSULE FITS BETWEEN TWO WALLS, HE DOES TOO: two walls with one open column between them, beside each
    /// other or askew, are none to him. A game's capsule is a little slimmer than a column, so that its player walks
    /// between two trunks that stand one cube apart. His shoulders are wider than that, and his swinging arms are twice
    /// as wide: he stopped before such a gap, and the capsule, which he half leads, half a metre in it. Now he goes
    /// through as over open land, with his elbows in the wood. What closes the gap at its end stays a wall.
    fn openGaps(walker: *Walker, under: Column) void {
        const walls: [land_count]bool = walker.walls;
        const reach: i32 = told_columns;
        var y: i32 = -reach;
        while (y <= reach) : (y += 1) {
            var x: i32 = -reach;
            while (x <= reach) : (x += 1) {
                const one: Column = .{ under[0] + x, under[1] + y };
                if (!walls[windowIndex(one)]) {
                    continue;
                }
                for ([2]usize{ 0, 1 }) |axis| {
                    for ([3]i32{ -1, 0, 1 }) |askew| {
                        var before_one: Column = one;
                        before_one[axis] += 1;
                        var before_other: Column = before_one;
                        before_other[1 - axis] += askew;
                        var other: Column = before_other;
                        other[axis] += 1;
                        const is_told: bool = @abs(other[0] - under[0]) <= reach and @abs(other[1] - under[1]) <= reach;
                        const is_a_gap: bool = is_told and walls[windowIndex(other)] and
                            !walls[windowIndex(before_one)] and !walls[windowIndex(before_other)];
                        if (is_a_gap) {
                            walker.walls[windowIndex(one)] = false;
                            walker.walls[windowIndex(other)] = false;
                        }
                    }
                }
            }
        }
    }

    /// Whether he is on top of a wall: the capsule has left it, and he comes after.
    fn isOnAWall(walker: *const Walker) bool {
        const show: *const ChunkShow = if (walker.show) |*show| show else return false;
        const hips: Vec = show.fleet.data[0].body_positions[show.fleet.root];
        const index: usize = windowIndex(robot_ground.columnUnder(hips));
        const top: f32 = _f32(walker.tops[index] - walker.origin[2]);
        return walker.walls[index] and hips[2] > top;
    }

    /// A LEDGE THAT THE CAPSULE DOES NOT STEP UP IS A WALL TO HIS LEADER TOO, however low (`most_step`): outward from
    /// the capsule's column `under`, a top that no single step reaches from the ground before it lies as low as that
    /// ground. Without this his leader trod on a ledge of two blocks, and the body climbed it after him while the
    /// capsule stood below.
    fn levelLedges(walker: *Walker, under: Column, level: f64) void {
        const tops: []f32 = &walker.leader_tops;
        const columns_out: usize = _usize(told_columns) + 1;
        for ([4]Column{ .{ 1, 1 }, .{ -1, 1 }, .{ 1, -1 }, .{ -1, -1 } }) |way| {
            for (0..columns_out) |out_y| {
                for (0..columns_out) |out_x| {
                    const here: Column = .{ under[0] + way[0] * _i32(out_x), under[1] + way[1] * _i32(out_y) };
                    const index: usize = windowIndex(here);
                    // The step up to it from the column before it, toward the capsule: of two, the lower.
                    var step_up: f32 = 0;
                    if (out_x > 0) {
                        step_up = tops[index] - tops[windowIndex(.{ here[0] - way[0], here[1] })];
                    }
                    if (out_y > 0) {
                        const along_y: f32 = tops[index] - tops[windowIndex(.{ here[0], here[1] - way[1] })];
                        const is_the_lower: bool = out_x == 0 or @abs(along_y) < @abs(step_up);
                        step_up = if (is_the_lower) along_y else step_up;
                    }
                    const is_a_wall: bool = @abs(walker.tops[index] - level) > most_step;
                    const is_a_ledge: bool = !is_a_wall and @abs(step_up) > most_single_step;
                    if (is_a_ledge) {
                        tops[index] -= step_up;
                    }
                }
            }
        }
    }

    /// The helping force as things stand.
    fn helpNow(walker: *const Walker) track.Help {
        var help: track.Help = walker.settings.help;
        const is_helped_up: bool = walker.is_off_the_land and help.most_share > 0;
        if (is_helped_up) {
            help.most_share = @max(help.most_share, walker.settings.most_share_off_the_land);
            help.lifts_share = 1;
        }
        if (help.most_share == 0) {
            return .{};
        }
        if (walker.settings.still) |still| {
            const share: f32 = walker.stillShareNow();
            if (share > 0) {
                help.rest_metres *= 1 - share;
                help.rest_speed *= 1 - share;
                help.frequency = lerp(help.frequency, @max(help.frequency, still.frequency), share);
            }
        }
        if (walker.settings.catches) |hand| {
            const share: f32 = smoothStep01((walker.leansRad() - hand.from_rad) / (hand.whole_rad - hand.from_rad));
            const usual: f32 = help.turning_frequency;
            help.turning_frequency = lerp(usual, @max(usual, hand.turning_frequency), share);
        }
        var leash: track.Help.Leash = walker.settings.leash();
        leash.place = walker.capsuleIn(-if (walker.show) |show| show.owed_seconds else 0);
        leash.velocity = walker.capsule.velocity;
        help.leash = leash;
        return help;
    }

    /// How much of the standing hold (`Settings.still`) applies now.
    fn stillShareNow(walker: *const Walker) f32 {
        const is_active: bool = walker.settings.still != null and walker.settings.help.most_share > 0;
        return if (is_active) walker.still_share else 0;
    }

    /// Ramps `still_share` up once nothing is asked of his feet and `due_velocity` has settled on the ground; drops
    /// immediately to 0 as soon as a movement key is pressed or he leaves the ground.
    fn noteStill(walker: *Walker, seconds: f32) void {
        const still: Settings.Still = walker.settings.still orelse {
            walker.still_share = 0;
            return;
        };
        const is_standing: bool = walker.settings.help.most_share > 0 and
            !walker.is_off_the_land and
            !walker.capsule.is_in_the_air and
            length3(walker.askedByTheKeys()) == 0 and
            length3(walker.due_velocity) < 0.05;
        if (!is_standing) {
            walker.still_share = 0;
            return;
        }
        const step_share: f32 = if (still.rise_seconds > 0) seconds / still.rise_seconds else 1;
        walker.still_share = clamp01(walker.still_share + step_share);
    }

    /// THE CAPSULE JUMPS, AND HE WITH IT: no legs could throw him up so, and so all of him is given its speed upward at
    /// once, as by a push on every part alike. Where a force then takes him along he gets all of it. By himself he
    /// falls as things fall, and more slowly than the capsule: he gets as much as brings him down when it comes down,
    /// not so high as it was.
    fn jump(walker: *Walker) void {
        const show: *ChunkShow = &walker.show.?;
        const body: *rbt.Data = &show.fleet.data[0];
        const is_helped: bool = walker.settings.help.most_share > 0;
        const own_gravity: f32 = length3(show.fleet.m.opt.gravity);
        const as_long_share: f32 = if (is_helped) 1 else own_gravity / walker.settings.capsule_gravity;
        body.joint_velocities[2] = @max(body.joint_velocities[2], walker.capsule.velocity[2] * as_long_share);
        rbt.forward(show.fleet.m, body);
    }

    // ---- his leader ----

    fn leader(walker: *Walker) ChunkShow.Leader {
        return .{ .context = walker, .step = leadStep, .begin_from = beginFromBody, .look_again = lookAgain };
    }

    /// WHERE THE CAPSULE WILL BE in so many seconds, in his world, if it goes on as it goes.
    pub fn capsuleIn(walker: *const Walker, seconds: f32) Vec {
        const capsule: Capsule = walker.capsule;
        const fallen: f32 = if (capsule.is_in_the_air) 0.5 * walker.settings.capsule_gravity * seconds * seconds else 0;
        const from_origin: VecDouble = capsule.place - walker.origin;
        const now: Vec = vec(_f32(from_origin[0]), _f32(from_origin[1]), _f32(from_origin[2]));
        return now + capsule.velocity * splat(seconds) - vec(0, 0, fallen);
    }

    /// What his leader treads on in so many seconds: the land's steps, or a floor as high as the capsule's soles while
    /// it is off the land.
    fn groundIn(walker: *const Walker, seconds: f32) Ground {
        const steps: Ground = .{
            .field = .{ .side_bits = land_side_bits, .heights = &walker.leader_tops },
            .place = .as_it_is,
        };
        const soles: Vec = walker.capsuleIn(seconds);
        const is_over_the_land: bool = walker.is_off_the_land and soles[2] > steps.topUnder(soles);
        return if (is_over_the_land) .{ .field = steps.field, .place = .{ .base = soles[2] } } else steps;
    }

    /// WHERE A WALL HOLDS THE CAPSULE, or whatever else does: along an axis of the world, as a world of cubes has its
    /// walls, it is asked to go and does not. One that sets off moves within a frame, by the share that the keys have.
    /// Where he leads altogether it goes nowhere before he does, and this tells nothing.
    ///
    /// IT MAY MOVE THERE ALL THE SAME, by some millimetres to and fro in every frame: something draws it in, and the
    /// wall puts it out again. So this looks at the last step of the gait too, at what it was asked and what it went.
    /// Without that he was asked on there, and stood 0.2 m to 0.7 m inside of the wall, pulled by all of the force.
    fn noteWhatHoldsIt(walker: *Walker, seconds: f32) void {
        const capsule: Capsule = walker.capsule;
        const goes: Vec = vec(capsule.velocity[0], capsule.velocity[1], 0);
        const wanted: Vec = vec(capsule.wanted_velocity[0], capsule.wanted_velocity[1], 0);
        const by_the_keys: Vec = wanted * splat(1 - walker.settings.leads_share);
        inline for (0..2) |axis| {
            // What holds it one way lets it go the other: a new wish begins a new count.
            const asks_as_before: bool = by_the_keys[axis] * walker.asked_of_late[axis] > 0;
            if (!asks_as_before) {
                walker.held_seconds[axis] = 0;
                walker.asked_of_late[axis] = 0;
                walker.went_of_late[axis] = 0;
            }
        }
        const kept_share: f32 = @exp(-seconds / of_late_seconds);
        walker.asked_of_late = lerp(by_the_keys, walker.asked_of_late, kept_share);
        walker.went_of_late = lerp(goes, walker.went_of_late, kept_share);
        const is_held_now: [2]bool = goesNowhere(by_the_keys, goes, goes_nowhere_share);
        const was_held_of_late: [2]bool = goesNowhere(
            walker.asked_of_late,
            walker.went_of_late,
            2 * goes_nowhere_share,
        );
        for (&walker.held_seconds, is_held_now, was_held_of_late) |*held_seconds, now, of_late| {
            // One that turns right about goes nowhere for a moment too, over a step. So that counts only a third.
            const counts: f32 = if (now) 1 else 1.0 / 3.0;
            held_seconds.* = if (now or of_late) held_seconds.* + counts * seconds else 0;
        }
    }

    /// Whether one goes less than a `share` of what it is asked along the world's x and along its y: along both where
    /// it goes nowhere at all, as between a wall and something that lies across the axes.
    fn goesNowhere(
        asked: Vec,
        goes: Vec,
        share: f32,
    ) [2]bool {
        const nowhere_at_all: bool = length3(goes) < share * length3(asked);
        return .{
            nowhere_at_all or @abs(goes[0]) < share * @abs(asked[0]),
            nowhere_at_all or @abs(goes[1]) < share * @abs(asked[1]),
        };
    }

    /// HOW MUCH SLOWER HE GOES THAN IS DUE (`Settings.due_mps2`), over about a step of his gait, in which his centre of
    /// mass goes faster and slower by itself. In the air he can do nothing about it, and before a wall there is nothing
    /// that he lacks.
    fn noteWhatHeLacks(walker: *Walker, seconds: f32) void {
        const goes_over: Vec = walker.askedByTheKeys() - walker.due_velocity;
        walker.due_velocity += clampLength2(goes_over, 0, walker.settings.due_mps2 * seconds);
        const his_velocity: Vec = vec(walker.centre_velocity[0], walker.centre_velocity[1], 0);
        const lacks: Vec = if (walker.is_off_the_land) vec_zero else walker.due_velocity - his_velocity;
        walker.lacks_velocity = lerp(lacks, walker.lacks_velocity, @exp(-seconds / of_late_seconds));
        inline for (0..2) |axis| {
            if (walker.isHeldAlong(axis)) {
                walker.lacks_velocity[axis] = 0;
            }
        }
    }

    fn isHeldAlong(walker: *const Walker, axis: usize) bool {
        return walker.held_seconds[axis] > held_after_seconds;
    }

    /// WHAT THE PLAYER ASKS OVER THE GROUND, in m/s: where something holds the capsule, nothing.
    ///
    /// Who heard the keys there ran on into the wall, as far as the anchor let him that draws him back: 0.44 m at a
    /// run, and with half the lead twice that. The force drew his body after him, with up to all its weights, and one
    /// whose jump had brought him over the wall's edge stood up there until the key was let go.
    fn askedByTheKeys(walker: *const Walker) Vec {
        const capsule: Capsule = walker.capsule;
        var wanted: Vec = vec(capsule.wanted_velocity[0], capsule.wanted_velocity[1], 0);
        inline for (0..2) |axis| {
            if (walker.isHeldAlong(axis)) {
                wanted[axis] = 0;
            }
        }
        return wanted;
    }

    /// WHAT HIS LEADER HEARS: what the player asks, and more of it while his body is slower (`noteWhatHeLacks`). Where
    /// nothing is asked he stands, however his body sways.
    fn askedInput(walker: *const Walker) CharacterInput {
        const settings: Settings = walker.settings;
        var wanted: Vec = walker.askedByTheKeys();
        const goes_somewhere: bool = length3(wanted) > 0;
        if (goes_somewhere) {
            const more: Vec = walker.lacks_velocity * splat(settings.asks_more_share);
            const fastest_mps: f32 = @max(length3(wanted), settings.fastest_mps);
            wanted = clampLength2(wanted + clampLength2(more, 0, settings.asks_more_mps), 0, fastest_mps);
        }
        return .{
            .velocity = toMotions(wanted),
            .aim_direction = if (walker.capsule.facing) |facing| toMotions(facing) else null,
        };
    }

    /// HIS LEADER's NEXT FRAME (`next_frame`): drawn a part of the way to where the capsule will be then, a step of
    /// motion matching, and that laid on the land.
    ///
    /// The frame at the body's own moment is the one that is drawn as the clock stands (`ChunkShow.drawnPoseInto`): so
    /// much before the game's own as the show owes it.
    fn leadStep(context: *anyopaque, out_coordinates: []f32) CharacterInput {
        const walker: *Walker = @ptrCast(@alignCast(context));
        const owed_seconds: f32 = if (walker.show) |show| show.owed_seconds else 0;
        const seconds: f32 = _f32(walker.next_frame) * frame_seconds - owed_seconds;
        const input: CharacterInput = walker.askedInput();
        const controller: *Controller = &walker.mover.matched.controller;
        const effective_leads: f32 = walker.settings.leads_share * (1 - walker.stillShareNow());
        const draws_per_second: f32 = walker.settings.draws_per_second * (1 - effective_leads);
        controller.pullAnchor(.{
            .position = toMotions(walker.capsuleIn(seconds - frame_seconds)),
            .yaw = controller.anchor_yaw,
            .share = 1 - @exp(-draws_per_second * frame_seconds),
            .toes = .go_along,
        });
        walker.mover.matched.settings = walker.leaderSettings();
        walker.mover.step(&walker.motions, &walker.room, input, .{}, walker.made);
        const ground: Ground = walker.groundIn(seconds);
        walker.climber.lay(walker.motions.figure(), ground, frame_seconds, walker.made, out_coordinates);
        // Two frames on is where his body will be at its next decision.
        const is_next_moment: bool = walker.next_frame == walker.player.rule.decision_steps;
        if (is_next_moment) {
            walker.kept_mover.copyFrom(&walker.mover);
            walker.kept_climber = walker.climber;
        }
        walker.next_frame += 1;
        return input;
    }

    /// HE GOES BACK to his body's own moment, and makes the frames after it anew (`ChunkShow.Leader.look_again`).
    fn lookAgain(context: *anyopaque) void {
        const walker: *Walker = @ptrCast(@alignCast(context));
        walker.mover.copyFrom(&walker.kept_mover);
        walker.climber = walker.kept_climber;
        walker.next_frame = 1;
        // HE WAITS (`Settings.waits_share`): he and the frames that stay go along the ground, as one, a part of the way
        // to the body - one that leapt there alone would be told of as a speed.
        const show: *const ChunkShow = &walker.show.?;
        const slot: *dance.Clip = show.following.?.slot;
        const now_frame: usize = ChunkShow.Following.now_frame;
        const leader_hips: []const f32 = slot.pose(now_frame)[0..3];
        const hips: Vec = show.fleet.data[0].body_positions[show.fleet.root];
        const share: f32 = walker.settings.waits_share * (1 - walker.stillShareNow());
        const comes_back: Vec = vec(hips[0] - leader_hips[0], hips[1] - leader_hips[1], 0) * splat(share);
        for (0..now_frame + 1) |frame| {
            slot.targets[frame * slot.nq] += comes_back[0];
            slot.targets[frame * slot.nq + 1] += comes_back[1];
        }
        const controller: *Controller = &walker.mover.matched.controller;
        controller.pullAnchor(.{
            .position = controller.anchor_position + toMotions(comes_back),
            .yaw = controller.anchor_yaw,
            .share = 1,
            .toes = .go_along,
        });
    }

    /// HIS LEADER BEGUN AGAIN FROM HIS BODY, where no force helps him and he has strayed or fallen
    /// (`ChunkShow.beginLeaderAgain`): the body is taken down from the land onto the flat floor that motion matching
    /// goes on, its answer to that body is found, and the two frames go up onto the land again.
    fn beginFromBody(
        context: *anyopaque,
        positions: []const f32,
        velocities: []const f32,
        out_before: []f32,
        out_now: []f32,
    ) void {
        const walker: *Walker = @ptrCast(@alignCast(context));
        const figure: robot_climb.Figure = walker.motions.figure();
        const down: TakenDown = walker.taken_down;
        const body: track.BodyState = .{ .positions = positions, .velocities = velocities };
        walker.climber.takeDown(figure, walker.groundIn(0), frame_seconds, body, down.positions, down.velocities);
        walker.mover.answerBody(
            &walker.motions,
            &walker.room,
            down.positions,
            down.velocities,
            walker.askedInput(),
            down.made_before,
            down.made_now,
        );
        walker.climber.layAsHeIs(figure, down.made_before, out_before);
        walker.climber.layAsHeIs(figure, down.made_now, out_now);
        walker.next_frame = 1;
    }

    // ---- what the game reads of him ----

    /// HIS BODIES AS THEY ARE TO BE DRAWN at the capsule's own moment; none before his first step.
    pub fn drawn(walker: *Walker) ?Drawn {
        const show: *const ChunkShow = if (walker.show) |*show| show else return null;
        show.drawnPoseInto(0, walker.posed.joint_positions);
        walker.posed.stage = .stale;
        rbt.kinematics(&walker.imported.model, &walker.posed);
        return .{
            .origin = walker.origin,
            .names = walker.imported.names,
            .places = walker.posed.body_positions,
            .turns = walker.posed.body_orientations,
        };
    }

    /// How high his head is over the land below him, in metres.
    pub fn headHeight(walker: *const Walker) f32 {
        const show: *const ChunkShow = if (walker.show) |*show| show else return 0;
        return show.fleet.data[0].body_positions[show.rising.?.head_body][2] - show.fleet.levelUnder(0);
    }

    /// How far his hips lean from upright, whichever way.
    pub fn leansRad(walker: *const Walker) f32 {
        const show: *const ChunkShow = if (walker.show) |*show| show else return 0;
        const fleet: *const track.Fleet = show.fleet;
        const up: Vec = rotate(fleet.data[0].body_orientations[fleet.root], fleet.root_up);
        return acosRad(clamp(up[2], -1, 1));
    }

    /// The way from where his hips would be over the capsule, as it stands, to where they are.
    pub fn fromCapsule(walker: *const Walker) Vec {
        const show: *const ChunkShow = if (walker.show) |*show| show else return vec_zero;
        const hips: Vec = show.fleet.data[0].body_positions[show.fleet.root];
        return hips - walker.capsuleIn(0) - vec(0, 0, standing_hips);
    }

    /// Whether he is too far from the capsule to come after it - or nowhere at all, his numbers broken.
    fn hasLostIt(walker: *const Walker) bool {
        const is_near: bool = length3(walker.fromCapsule()) < walker.settings.begins_again_metres;
        return !is_near;
    }

    /// How far his hips are from over the capsule, along the ground, as his body stands, in metres.
    pub fn metresAway(walker: *const Walker) f32 {
        const way: Vec = walker.fromCapsule();
        return length3(vec(way[0], way[1], 0));
    }

    /// How hard the helping force pulled him over his last decision, as a share of his weight.
    pub fn pulledBy(walker: *const Walker) f32 {
        return if (walker.show) |show| show.fleet.helped_shares[0] else 0;
    }

    /// How hard the ground pushed him up in the last step of his physics, as a share of his weight: 1 as he stands.
    pub fn borneByGround(walker: *const Walker) f32 {
        const show: ChunkShow = walker.show orelse return 0;
        // What his contacts do to the first three of his freedoms, the way of his hips through the world.
        return show.fleet.data[0].constraint_joint_forces[2] / show.fleet.character_weight;
    }

    /// How hard it turned him, to keep him upright and facing as his leader does: the lever, in metres, on which his
    /// own weight would turn him so.
    pub fn turnedBy(walker: *const Walker) f32 {
        return if (walker.show) |show| show.fleet.helped_turns[0] else 0;
    }
};
