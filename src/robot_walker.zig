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
const track = @import("robot_track.zig");

const Allocator = std.mem.Allocator;
const ArenaAllocator = std.heap.ArenaAllocator;
const eql = std.meta.eql;

const Vec = zm.Vec;
const Quat = zm.Quat;
const VecDouble = zm.VecDouble;
const vec = zm.vec;
const vec_zero = zm.vec_zero;
const splat = zm.splat;
const clamp = zm.clamp;
const clampLength2 = zm.clampLength2;
const length3 = zm.length3;
const yawOfDirectionYUpRad = zm.yawOfDirectionYUpRad;
const _f32 = zm._f32;
const _f64 = zm._f64;
const _i32 = zm._i32;
const _usize = zm._usize;
const clamp01 = zm.clamp01;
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
///     pulled, on average, by so many times his weight       1.21     0.78
///     the first blow of a foot, at a walk and at a run      5.2, 7.0     2.8, 3.5 times his weight
///     from the capsule                                      8 cm     6 cm
///     of the way that a wish asks for in its first second,
///     the player makes                                      82 %     66 %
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
    /// THE LEASH between the two (`robot_track.Help.Leash`): how long it is, in metres, how softly it brakes, and the
    /// most it pulls him by, as a share of his weight.
    leash_metres: f32 = 0.6,
    leash_brake_seconds: f32 = 0.15,
    leash_most_share: f32 = 10,
    /// HOW HIS JOINTS ARE DRIVEN: as in the body that his network learned in (null), or otherwise, as with
    /// `light_joints`. Nobody's joints change while he walks: he is begun again with the new ones, beside the capsule.
    drive: ?geno.Drive = light_joints,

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
        .drive = null,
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
    /// For how long something has held the capsule along the world's x and along its y (`noteWhatHoldsIt`).
    held_seconds: [2]f32 = .{ 0, 0 },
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
    arena: ArenaAllocator,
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

    /// GENO WITH THE NETWORK `network` (a player's file, `robot_dynaflow_trainer.Player`) and the motions of `takes`.
    /// He stands nowhere until his first step.
    pub fn create(
        gpa: Allocator,
        network: []const u8,
        takes: []const TakeFile,
        settings: Settings,
    ) !*Walker {
        var document: codecs.xml.Document = try codecs.xml.parse(gpa, geno_model, null);
        errdefer document.deinit();
        var described: mjcf.Robot = try mjcf.readRobot(gpa, &document);
        errdefer described.deinit();
        // The network before the body: his joints are driven as they were where it learned.
        var player: dynaflow_trainer.Player = try .read(gpa, network);
        errdefer player.deinit(gpa);
        player.drive.putInto(&described);
        const walker: *Walker = try gpa.create(Walker);
        errdefer gpa.destroy(walker);
        walker.* = .{
            .gpa = gpa,
            .settings = settings,
            .document = document,
            .described = described,
            .imported = try robot_mjcf.build(gpa, &described, geno.physicsOptions()),
            .player = player,
            .learned_drive = player.drive,
            .motions = undefined,
            .mover = undefined,
            .kept_mover = undefined,
            .standing_mover = undefined,
            .room = undefined,
            .made = undefined,
            .taken_down = undefined,
            .arena = ArenaAllocator.init(gpa),
            .posed = undefined,
        };
        errdefer walker.arena.deinit();
        errdefer walker.imported.deinit();
        var bind: geno.Posed = try geno.readPose(gpa, geno.bind_bvh);
        defer bind.deinit(gpa);
        walker.motions = try GenoMotions.init(gpa, &walker.imported, bind, takes);
        errdefer walker.motions.deinit();
        walker.room = try Room.init(gpa, &walker.motions);
        errdefer walker.room.deinit(gpa);
        walker.made = try gpa.alloc(f32, walker.motions.coordinateCount());
        errdefer gpa.free(walker.made);
        walker.taken_down = try TakenDown.init(gpa, &walker.imported.model);
        errdefer walker.taken_down.deinit(gpa);
        walker.posed = try rbt.Data.init(gpa, &walker.imported.model);
        errdefer walker.posed.deinit();
        const leads: matched_character.Settings = walker.leaderSettings();
        walker.mover = try Mover.init(gpa, &walker.motions, leads);
        errdefer walker.mover.deinit(gpa);
        walker.kept_mover = try Mover.init(gpa, &walker.motions, leads);
        errdefer walker.kept_mover.deinit(gpa);
        walker.standing_mover = try Mover.init(gpa, &walker.motions, leads);
        for (0..settling_frames) |_| {
            walker.standing_mover.step(&walker.motions, &walker.room, .{}, .{}, walker.made);
        }
        return walker;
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
        walker.motions.deinit();
        walker.player.deinit(gpa);
        walker.imported.deinit();
        walker.described.deinit();
        walker.document.deinit();
        gpa.destroy(walker);
    }

    /// THE LEADER's SETTINGS: he goes and turns as he is asked, at the capsule's own speed, whatever the captures'
    /// actor did, and his feet pay for it (`motion_matching.SteeringSettings`).
    fn leaderSettings(walker: *const Walker) matched_character.Settings {
        return .{ .controller = .{
            .steering = .{ .velocity_share = 1, .turning_share = 1 },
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
        const was_off_the_land: bool = walker.is_off_the_land;
        walker.capsule = capsule;
        walker.noteWhatHoldsIt(seconds);
        const has_his_joints: bool = eql(walker.wantedDrive(), walker.player.drive);
        const is_behind_it: bool = walker.show != null and has_his_joints and !walker.hasLostIt();
        if (!is_behind_it) {
            try walker.begin();
            return;
        }
        walker.layLand();
        const show: *ChunkShow = &walker.show.?;
        show.setHelp(walker.helpNow());
        show.fleet.options.task.ground.?.walls_have_tops = walker.stands_on_a_wall;
        const jumps: bool = walker.is_off_the_land and !was_off_the_land and capsule.velocity[2] > jumping_speed;
        if (jumps) {
            walker.jump();
        }
        for ([2]f32{ seconds, 0 }) |more_seconds| {
            const before: Vec = walker.centreNow();
            const has_decided: bool = show.stepForFrame(more_seconds);
            if (!has_decided) {
                break;
            }
            walker.centre_before = before;
            walker.centre_after = walker.centreNow();
        }
        walker.noteCentre();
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
        const goes: Vec = lerp(about_to.keys_velocity, comes_velocity, settings.leads_share);
        const too_fast: Vec = settings.leash().tooFast(place - his_place, goes - his_velocity);
        return goes - too_fast * splat(settings.capsuleGivesUp());
    }

    /// HE STANDS WHERE THE CAPSULE IS, facing as it does, and his leader goes on from there.
    fn begin(walker: *Walker) !void {
        walker.end();
        const drive: geno.Drive = walker.wantedDrive();
        if (!eql(drive, walker.player.drive)) {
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
        walker.show.?.setHelp(walker.helpNow());
        walker.centre_before = walker.centreNow();
        walker.centre_after = walker.centre_before;
        walker.noteCentre();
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
        _ = walker.arena.reset(.retain_capacity);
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
        var leash: track.Help.Leash = walker.settings.leash();
        leash.place = walker.capsuleIn(-if (walker.show) |show| show.owed_seconds else 0);
        leash.velocity = walker.capsule.velocity;
        help.leash = leash;
        return help;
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
    fn capsuleIn(walker: *const Walker, seconds: f32) Vec {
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
    fn noteWhatHoldsIt(walker: *Walker, seconds: f32) void {
        const capsule: Capsule = walker.capsule;
        inline for (0..2) |axis| {
            const goes: f32 = @abs(capsule.velocity[axis]);
            const by_the_keys: f32 = (1 - walker.settings.leads_share) * @abs(capsule.wanted_velocity[axis]);
            const is_held: bool = goes < goes_nowhere_share * by_the_keys;
            walker.held_seconds[axis] = if (is_held) walker.held_seconds[axis] + seconds else 0;
        }
    }

    /// WHAT THE PLAYER ASKS, AS HIS LEADER HEARS IT: where something holds the capsule, nothing.
    ///
    /// Who heard the keys there ran on into the wall, as far as the anchor let him that draws him back: 0.44 m at a
    /// run, and with half the lead twice that. The force drew his body after him, with up to all its weights, and one
    /// whose jump had brought him over the wall's edge stood up there until the key was let go.
    fn askedInput(walker: *const Walker) CharacterInput {
        const capsule: Capsule = walker.capsule;
        var wanted: Vec = vec(capsule.wanted_velocity[0], capsule.wanted_velocity[1], 0);
        inline for (0..2) |axis| {
            if (walker.held_seconds[axis] > held_after_seconds) {
                wanted[axis] = 0;
            }
        }
        return .{
            .velocity = toMotions(wanted),
            .aim_direction = if (capsule.facing) |facing| toMotions(facing) else null,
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
        const draws_per_second: f32 = walker.settings.draws_per_second * (1 - walker.settings.leads_share);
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
        const share: f32 = walker.settings.waits_share;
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

    /// The way from where his hips would be over the capsule, as it stands, to where they are.
    fn fromCapsule(walker: *const Walker) Vec {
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

// =============================================================================
// Tests
// =============================================================================

const assets = @import("assets");
const report = @import("test_report.zig");
const Io = std.Io;
const testing_allocator = std.testing.allocator;
const expect = std.testing.expect;
const expectEqual = std.testing.expectEqual;

/// Three minutes of a walk and a run, and a minute and a half of steps aside and back.
fn testTakes() [7]TakeFile {
    return .{
        .{ .take = .{ .name = "walk", .use = .travel }, .bytes = assets.starter_walk_from_3s.bytes() },
        .{ .take = .{ .name = "walk on", .use = .travel }, .bytes = assets.starter_walk_from_45s.bytes() },
        .{ .take = .{ .name = "run", .use = .travel }, .bytes = assets.starter_run_from_15s.bytes() },
        .{ .take = .{ .name = "run on", .use = .travel }, .bytes = assets.starter_run_from_120s.bytes() },
        .{ .take = .{ .name = "aside", .use = .travel }, .bytes = assets.aside_walk_from_148s.bytes() },
        .{ .take = .{ .name = "aside again", .use = .travel }, .bytes = assets.aside_walk_from_218s.bytes() },
        .{ .take = .{ .name = "aside at a run", .use = .travel }, .bytes = assets.aside_run_from_77s.bytes() },
    };
}

/// WHAT A PLAYER ASKS for a while: to go at `velocity`, looking along `facing`, and to jump as it begins.
const Asked = struct {
    seconds: f32,
    velocity: Vec = vec_zero,
    facing: Vec = .{ 1, 0, 0, 0 },
    jumps: bool = false,
};

/// A GAME, as far as a walker knows one: a capsule that goes as it is asked within a tenth of a second and slower
/// uphill, takes a step of one block up or down, stops at a higher one, jumps, and falls.
const TestGame = struct {
    land: Land,
    /// Where column 0, 0 of the land lies in the game's world, in blocks along x and y, and how high it is.
    corner: Column = .{ 0, 0 },
    height: f64 = 0,
    capsule: Capsule = .{ .place = .{ 0, 0, 0 } },
    /// How steep the last metre and a half went up.
    grade: f32 = 0,
    /// Who has a say in where the capsule goes, by his own settings (`Walker.leadCapsule`).
    walker: *const Walker,

    /// Level land; stairs up along x, two blocks deep each, a landing, and as many down; a ledge across x, so many
    /// blocks high; or a field's hills.
    const Land = union(enum) { level, stairs: i32, ledge: i32, hills: robot_ground.Field };
    const block: f64 = 1.0 / 3.0;
    /// How many times the gap to the speed asked the soles close in a second, and what they give at most, in m/s2.
    const soles_grip: f32 = 11.2;
    const most_acceleration: f32 = 30;

    fn beginAt(walker: *const Walker, land: Land, corner: Column, height: f64) TestGame {
        var game: TestGame = .{ .land = land, .corner = corner, .height = height, .walker = walker };
        const x: f64 = block * (_f64(corner[0]) + 0.5);
        const y: f64 = block * (_f64(corner[1]) + 0.5);
        game.capsule = .{ .place = .{ x, y, 0 }, .facing = .{ 1, 0, 0, 0 } };
        game.capsule.place[2] = game.topAt(columnOf(game.capsule.place));
        return game;
    }

    fn columnOf(place: VecDouble) Column {
        return .{ @floor(place[0] / block), @floor(place[1] / block) };
    }

    fn topAt(game: *const TestGame, column: Column) f64 {
        const here: Column = .{ column[0] - game.corner[0], column[1] - game.corner[1] };
        return game.height + switch (game.land) {
            .level => 0,
            .hills => |field| _f64(field.heightAt(here)),
            .ledge => |blocks| if (here[0] >= 6) block * _f64(blocks) else 0,
            .stairs => |steps| of_the_stairs: {
                const run_up: i32 = 6;
                const landing: i32 = 8;
                const gone: i32 = here[0] - run_up;
                const up: i32 = @divFloor(gone, 2) + 1;
                const down: i32 = 2 * steps - @divFloor(gone - landing, 2);
                break :of_the_stairs block * _f64(clamp(@min(up, down), 0, steps));
            },
        };
    }

    /// One step of the physics, a sixtieth of a second.
    fn step(game: *TestGame, asked: Asked, jumps: bool) void {
        const seconds: f32 = frame_seconds;
        const capsule: *Capsule = &game.capsule;
        const uphill_share: f32 = @max(0.45, 1 / (1 + 0.75 * game.grade));
        const flies: bool = jumps or capsule.is_in_the_air;
        capsule.facing = asked.facing;
        capsule.wanted_velocity = asked.velocity * splat(if (flies) 0.52 else uphill_share);
        const level: Vec = vec(capsule.velocity[0], capsule.velocity[1], 0);
        const missing: Vec = capsule.wanted_velocity - level;
        const grip: f32 = if (capsule.is_in_the_air) 3.5 else soles_grip;
        var goes: Vec = level + clampLength2(missing * splat(seconds * grip), 0, most_acceleration * seconds);
        goes = game.walker.leadCapsule(.{
            .place = capsule.place,
            .velocity = level,
            .keys_velocity = goes,
            .seconds = seconds,
        });
        var next: VecDouble = capsule.place;
        next[0] += _f64(goes[0] * seconds);
        next[1] += _f64(goes[1] * seconds);
        const highest_step: f64 = if (flies) 0 else 0.45;
        const is_a_wall: bool = game.topAt(columnOf(next)) - capsule.place[2] > highest_step;
        if (is_a_wall) {
            next = capsule.place;
            goes = vec_zero;
        }
        const top: f64 = game.topAt(columnOf(next));
        const is_a_drop: bool = capsule.place[2] - top > highest_step;
        const metres: f32 = length3(goes) * seconds;
        const kept_share: f32 = @exp(-metres / 1.4 - (if (metres < 0.001) 2 * seconds else 0));
        const rise: f32 = if (flies or is_a_drop) 0 else _f32(top - capsule.place[2]);
        game.grade = clamp(game.grade * kept_share + rise / 1.4, 0, 2);
        var upward: f32 = if (jumps) 9.6 else capsule.velocity[2];
        capsule.is_in_the_air = flies or is_a_drop;
        if (capsule.is_in_the_air) {
            upward -= 24 * seconds;
            next[2] += _f64(upward * seconds);
        }
        const stands: bool = !capsule.is_in_the_air or next[2] <= top;
        if (stands) {
            capsule.is_in_the_air = false;
            next[2] = top;
            upward = 0;
        }
        capsule.place = next;
        capsule.velocity = vec(goes[0], goes[1], upward);
    }

    /// The land about the capsule, told to `walker`.
    fn tellLand(game: *const TestGame, walker: *Walker) void {
        const middle: Column = columnOf(game.capsule.place);
        var y: i32 = middle[1] - told_columns;
        while (y <= middle[1] + told_columns) : (y += 1) {
            var x: i32 = middle[0] - told_columns;
            while (x <= middle[0] + told_columns) : (x += 1) {
                walker.setTop(.{ x, y }, game.topAt(.{ x, y }));
            }
        }
    }
};

/// WHAT IS MEASURED OF A WALKER while a game is played.
const Measures = struct {
    frames: u32 = 0,
    away_sum: f64 = 0,
    most_away: f32 = 0,
    /// How far his leader is from over the capsule, at the body's own moment.
    leader_away_sum: f64 = 0,
    most_leader_away: f32 = 0,
    pull_sum: f64 = 0,
    most_pull: f32 = 0,
    turn_sum: f64 = 0,
    /// HOW HARD HE LANDS: how many times his weight the ground bears as it meets him after a step without it, summed
    /// over those landings; and what it bore the frame before.
    landing_sum: f64 = 0,
    landings: u32 = 0,
    borne_before: f32 = 1,
    apart_sum: f64 = 0,
    most_apart: f32 = 0,
    /// How fast his feet go over the ground that they touch, summed over those that touch it (`track.QualityStep`),
    /// and how fast his leader's do.
    slide_sum: f64 = 0,
    feet_down: u32 = 0,
    leaders_slide_sum: f64 = 0,
    leaders_feet_down: u32 = 0,
    /// HOW SOON THE PLAYER IS WHERE HIS KEYS ASK HIM TO BE: of what each wish to go somewhere asks for in its first
    /// second, how much of the way the capsule makes, summed over the wishes. The camera goes with the capsule.
    first_seconds_sum: f64 = 0,
    wishes: u32 = 0,
    /// Frames with his head under a metre over the land he stands on.
    low_frames: u32 = 0,
    times_begun: u32 = 0,
    decide_milliseconds: f64 = 0,
    longest_milliseconds: f64 = 0,
    decisions: u32 = 0,

    fn note(measures: *Measures, walker: *const Walker) void {
        const show: *const ChunkShow = &walker.show.?;
        const fleet: *const track.Fleet = show.fleet;
        const head_height: f32 =
            fleet.data[0].body_positions[show.rising.?.head_body][2] - fleet.levelUnder(0);
        const away: f32 = walker.metresAway();
        const leader_hips: []const f32 = show.following.?.slot.pose(fleet.frame[0])[0..3];
        const body_seconds: f32 = show.decision_seconds - show.owed_seconds;
        const leader_way: Vec =
            vec(leader_hips[0], leader_hips[1], leader_hips[2]) - walker.capsuleIn(body_seconds);
        const leader_away: f32 = length3(vec(leader_way[0], leader_way[1], 0));
        measures.frames += 1;
        measures.away_sum += _f64(away);
        measures.most_away = @max(measures.most_away, away);
        measures.leader_away_sum += _f64(leader_away);
        measures.most_leader_away = @max(measures.most_leader_away, leader_away);
        measures.pull_sum += _f64(walker.pulledBy());
        measures.most_pull = @max(measures.most_pull, walker.pulledBy());
        measures.turn_sum += _f64(walker.turnedBy());
        const borne: f32 = walker.borneByGround();
        const has_landed: bool = measures.borne_before < 0.05 and borne > 0.05;
        if (has_landed) {
            measures.landing_sum += _f64(borne);
            measures.landings += 1;
        }
        measures.borne_before = borne;
        measures.apart_sum += _f64(fleet.poseApart(0));
        measures.most_apart = @max(measures.most_apart, fleet.poseApart(0));
        measures.slide_sum += _f64(fleet.quality[0].slip_speed_sum);
        measures.feet_down += fleet.quality[0].contacts;
        measures.leaders_slide_sum += _f64(fleet.quality[0].reference_slip_speed_sum);
        measures.leaders_feet_down += fleet.quality[0].reference_contacts;
        measures.low_frames += @intFromBool(head_height < 1);
    }

    fn add(measures: *Measures, more: Measures) void {
        measures.frames += more.frames;
        measures.away_sum += more.away_sum;
        measures.most_away = @max(measures.most_away, more.most_away);
        measures.leader_away_sum += more.leader_away_sum;
        measures.most_leader_away = @max(measures.most_leader_away, more.most_leader_away);
        measures.pull_sum += more.pull_sum;
        measures.most_pull = @max(measures.most_pull, more.most_pull);
        measures.turn_sum += more.turn_sum;
        measures.landing_sum += more.landing_sum;
        measures.landings += more.landings;
        measures.apart_sum += more.apart_sum;
        measures.most_apart = @max(measures.most_apart, more.most_apart);
        measures.slide_sum += more.slide_sum;
        measures.feet_down += more.feet_down;
        measures.leaders_slide_sum += more.leaders_slide_sum;
        measures.leaders_feet_down += more.leaders_feet_down;
        measures.first_seconds_sum += more.first_seconds_sum;
        measures.wishes += more.wishes;
        measures.low_frames += more.low_frames;
        measures.times_begun += more.times_begun;
        measures.decide_milliseconds += more.decide_milliseconds;
        measures.longest_milliseconds = @max(measures.longest_milliseconds, more.longest_milliseconds);
        measures.decisions += more.decisions;
    }

    /// As how many times his weight the ground meets him, on average, when he has been off it.
    fn landsWith(measures: Measures) f64 {
        return measures.landing_sum / _f64(@max(measures.landings, 1));
    }

    fn print(measures: Measures, label: []const u8) void {
        const frames: f64 = _f64(measures.frames);
        const how_near: []const u8 = "{d:4.1} cm away {d:3.0} most, leader {d:4.1} {d:3.0}; ";
        report.print("  {s:<20} {d:5.1} s: first second {d:3.0} %; " ++ how_near, .{
            label,
            frames * _f64(frame_seconds),
            100 * measures.first_seconds_sum / _f64(@max(measures.wishes, 1)),
            100 * measures.away_sum / frames,
            100 * measures.most_away,
            100 * measures.leader_away_sum / frames,
            100 * measures.most_leader_away,
        });
        const how_held: []const u8 = "pulled {d:.2} {d:4.1}, turned {d:.2} m, lands with {d:.1}; ";
        report.print(how_held ++ "apart {d:4.1} cm {d:3.0}; feet slide {d:3.0} cm/s, leader's {d:3.0}; ", .{
            measures.pull_sum / frames,
            measures.most_pull,
            measures.turn_sum / frames,
            measures.landsWith(),
            100 * measures.apart_sum / frames,
            100 * measures.most_apart,
            100 * measures.slide_sum / _f64(@max(measures.feet_down, 1)),
            100 * measures.leaders_slide_sum / _f64(@max(measures.leaders_feet_down, 1)),
        });
        report.print("low {d:.1} %; begun again {d}; {d:.2} ms a decision {d:.0} most\n", .{
            100 * _f64(measures.low_frames) / frames,
            measures.times_begun,
            measures.decide_milliseconds / _f64(@max(measures.decisions, 1)),
            measures.longest_milliseconds,
        });
    }
};

/// The game goes on as `asked`, and the walker with it: a drawn frame is a step of its physics.
fn goOn(game: *TestGame, walker: *Walker, asked: Asked) !void {
    const frames: usize = @round(asked.seconds / frame_seconds);
    for (0..frames) |frame| {
        game.step(asked, asked.jumps and frame == 0);
        game.tellLand(walker);
        try walker.step(game.capsule, frame_seconds);
    }
}

/// A game played with a walker behind its capsule, and measured: as `asked`, one after another.
fn play(game: *TestGame, walker: *Walker, asked: []const Asked) !Measures {
    var measures: Measures = .{};
    const io: Io = std.testing.io;
    walker.end();
    walker.times_begun = 0;
    const a_second: usize = @round(1 / frame_seconds);
    for (asked) |one| {
        const frames: usize = @round(one.seconds / frame_seconds);
        const from: VecDouble = game.capsule.place;
        const speed: f32 = length3(one.velocity);
        for (0..frames) |frame| {
            game.step(one, one.jumps and frame == 0);
            const has_had_its_second: bool = speed > 0 and frame + 1 == a_second;
            if (has_had_its_second) {
                const way: VecDouble = game.capsule.place - from;
                const along: f64 = way[0] * _f64(one.velocity[0]) + way[1] * _f64(one.velocity[1]);
                measures.first_seconds_sum += along / _f64(speed * speed);
                measures.wishes += 1;
            }
            game.tellLand(walker);
            // lint:off own-clock: a measurement test's own timing, on the host
            const started: Io.Timestamp = Io.Clock.now(.awake, io);
            try walker.step(game.capsule, frame_seconds);
            const milliseconds: f64 = _f64(started.untilNow(io, .awake).nanoseconds) * 1.0e-6;
            const has_decided: bool = walker.show.?.owed_seconds < 0.5 * frame_seconds;
            if (has_decided) {
                measures.decisions += 1;
                measures.decide_milliseconds += milliseconds;
                measures.longest_milliseconds = @max(measures.longest_milliseconds, milliseconds);
            }
            measures.note(walker);
        }
    }
    measures.times_begun = walker.times_begun - 1;
    return measures;
}

/// THE COURSES he is measured on: a land and a speed, and on each he goes straight on, turns, strafes and jumps.
const Course = struct {
    label: []const u8,
    land: TestGame.Land,
    speed: f32,

    /// The ways that it is played in, one after the other.
    const way_labels = [_][]const u8{ "straight on", "turning", "strafing", "jumping" };
    const way_count: usize = way_labels.len;

    /// Played with the walker's own settings. What each way measured is added to `by_way`; all of it together is given
    /// back.
    fn playAll(course: Course, walker: *Walker, by_way: *[way_count]Measures) !Measures {
        const ahead: Vec = vec(course.speed, 0, 0);
        const aside: Vec = vec(0, course.speed, 0);
        const slanting: Vec = vec(0.7 * course.speed, -0.7 * course.speed, 0);
        const straight = [_]Asked{ .{ .seconds = 1 }, .{ .seconds = 6, .velocity = ahead }, .{ .seconds = 1 } };
        const about = [_]Asked{
            .{ .seconds = 1 },
            .{ .seconds = 1.5, .velocity = ahead },
            .{ .seconds = 1.5, .velocity = aside, .facing = .{ 0, 1, 0, 0 } },
            .{ .seconds = 1.5, .velocity = -ahead, .facing = .{ -1, 0, 0, 0 } },
            .{ .seconds = 1.5, .velocity = slanting, .facing = .{ 0.7, -0.7, 0, 0 } },
            .{ .seconds = 1 },
        };
        const strafing = [_]Asked{
            .{ .seconds = 1 },
            .{ .seconds = 1.5, .velocity = aside },
            .{ .seconds = 1.5, .velocity = -ahead },
            .{ .seconds = 1.5, .velocity = -aside },
            .{ .seconds = 1.5, .velocity = ahead },
            .{ .seconds = 1 },
        };
        const jumping = [_]Asked{
            .{ .seconds = 1 },
            .{ .seconds = 1.5, .jumps = true },
            .{ .seconds = 1, .velocity = ahead },
            .{ .seconds = 1.5, .velocity = ahead, .jumps = true },
            .{ .seconds = 1.5, .velocity = ahead, .jumps = true },
            .{ .seconds = 1 },
        };
        const ways = [way_count][]const Asked{ &straight, &about, &strafing, &jumping };
        var all: Measures = .{};
        for (ways, by_way) |asked, *of_way| {
            var game: TestGame = .beginAt(walker, course.land, .{ 0, 0 }, 0);
            const measures: Measures = try play(&game, walker, asked);
            all.add(measures);
            of_way.add(measures);
        }
        return all;
    }
};

/// The game's walk and its run, in m/s.
const test_walk: f32 = 3.78;
const test_run: f32 = 6.16;

/// A walker with two walks and a run, made in a fraction of the time that all takes need.
fn testWalker(gpa: Allocator) !*Walker {
    const takes: [7]TakeFile = testTakes();
    return Walker.create(gpa, assets.geno_policy_ground.bytes(), takes[0..3], .{});
}

test "robot_walker: up and down stairs he stays behind the capsule, upright, and is never begun again" {
    const walker: *Walker = try testWalker(testing_allocator);
    defer walker.destroy();
    for ([_]f32{ test_walk, test_run }) |speed| {
        var game: TestGame = .beginAt(walker, .{ .stairs = 4 }, .{ 0, 0 }, 0);
        const seconds: f32 = 11.5 / speed;
        const asked = [_]Asked{ .{ .seconds = 0.5 }, .{ .seconds = seconds, .velocity = vec(speed, 0, 0) } };
        const measures: Measures = try play(&game, walker, &asked);
        errdefer measures.print("four stairs up and down");
        if (report.requested()) {
            report.print("\n", .{});
            measures.print("four stairs up and down");
        }
        try expectEqual(0, measures.times_begun);
        try expectEqual(0, measures.low_frames);
        try expect(measures.away_sum / _f64(measures.frames) < 0.2);
        try expect(measures.most_away < 1);
    }
}

test "robot_walker: against a ledge that the capsule does not step up he stays below with it" {
    const walker: *Walker = try testWalker(testing_allocator);
    defer walker.destroy();
    for ([_]i32{ 2, 5 }) |blocks| {
        var game: TestGame = .beginAt(walker, .{ .ledge = blocks }, .{ 0, 0 }, 0);
        walker.end();
        const running: Asked = .{ .seconds = 1, .velocity = vec(test_run, 0, 0) };
        try goOn(&game, walker, running);
        // A second of it, pressed against the ledge.
        const one_frame: Asked = .{ .seconds = frame_seconds, .velocity = running.velocity };
        const frames: usize = 60;
        var heights: f32 = 0;
        for (0..frames) |_| {
            try goOn(&game, walker, one_frame);
            heights += walker.fromCapsule()[2];
        }
        const too_high: f32 = heights / _f32(frames);
        errdefer report.print("\n  before {d} blocks his hips are {d:.2} m too high\n", .{ blocks, too_high });
        if (report.requested()) {
            report.print("\n  before {d} blocks his hips are {d:.2} m too high\n", .{ blocks, too_high });
        }
        try expect(game.capsule.place[2] == 0);
        try expect(@abs(too_high) < 0.25);
    }
}

test "robot_walker: he jumps against a wall and comes down at its foot, where the capsule is" {
    const walker: *Walker = try testWalker(testing_allocator);
    defer walker.destroy();
    // A wall just higher than a jump, over whose edge a leg can hang, and one far higher.
    for ([_]i32{ 6, 6, 6, 9 }, [_]f32{ 0.2, 0.3, 0.4, 0.3 }) |blocks, seconds| {
        var game: TestGame = .beginAt(walker, .{ .ledge = blocks }, .{ 0, 0 }, 0);
        walker.end();
        const ahead: Vec = vec(test_run, 0, 0);
        try goOn(&game, walker, .{ .seconds = 0.3 });
        try goOn(&game, walker, .{ .seconds = seconds, .velocity = ahead });
        try goOn(&game, walker, .{ .seconds = 1.5, .velocity = ahead, .jumps = true });
        try goOn(&game, walker, .{ .seconds = 0.5 });
        const too_high: f32 = walker.fromCapsule()[2];
        errdefer report.print("\n  at {d} blocks after {d:.1} s: {d:.2} m too high\n", .{ blocks, seconds, too_high });
        try expect(game.capsule.place[2] == 0);
        try expect(@abs(too_high) < 0.25);
        try expect(walker.metresAway() < 0.25);
    }
}

test "robot_walker: he walks off a ledge and does not hang on its edge" {
    const walker: *Walker = try testWalker(testing_allocator);
    defer walker.destroy();
    for ([_]f64{ 4.6, 4.7, 4.8, 4.9 }) |from| {
        var game: TestGame = .beginAt(walker, .{ .ledge = 5 }, .{ 0, 0 }, 0);
        game.capsule.place[0] = from;
        game.capsule.place[2] = game.topAt(TestGame.columnOf(game.capsule.place));
        walker.end();
        try goOn(&game, walker, .{ .seconds = 0.4 });
        var most_away: f32 = 0;
        var most_over: f32 = 0;
        for (0..120) |_| {
            try goOn(&game, walker, .{ .seconds = frame_seconds, .velocity = vec(-test_walk, 0, 0) });
            most_away = @max(most_away, walker.metresAway());
            most_over = @max(most_over, walker.fromCapsule()[2]);
        }
        const told: []const u8 = "\n  from {d:.1} m: {d:.2} m away at most, and {d:.2} m too high\n";
        errdefer report.print(told, .{ from, most_away, most_over });
        if (report.requested()) {
            report.print(told, .{ from, most_away, most_over });
        }
        try expect(most_away < 0.5);
        try expect(most_over < 0.25);
        try expect(game.capsule.place[2] == 0);
    }
}

/// A run, a turn right about and one to the side: what parts the two the most.
const sharp_turns = [_]Asked{
    .{ .seconds = 0.5 },
    .{ .seconds = 1, .velocity = vec(test_run, 0, 0) },
    .{ .seconds = 1, .velocity = vec(-test_run, 0, 0), .facing = .{ -1, 0, 0, 0 } },
    .{ .seconds = 1, .velocity = vec(0, test_run, 0), .facing = .{ 0, 1, 0, 0 } },
};

test "robot_walker: on the leash he keeps near a capsule that turns at a run, and is never begun again" {
    const walker: *Walker = try testWalker(testing_allocator);
    defer walker.destroy();
    // Pulled by four times his weight he is braked by the leash. By his weight alone he cannot run so: with half the
    // say the capsule slows down to him.
    for ([_]Settings{ .firm, .{} }, [_]f32{ 4, 1 }) |held, most_share| {
        walker.settings = held;
        walker.settings.help.most_share = most_share;
        var game: TestGame = .beginAt(walker, .level, .{ 0, 0 }, 0);
        const measures: Measures = try play(&game, walker, &sharp_turns);
        errdefer measures.print("turns at a run");
        try expectEqual(0, measures.times_begun);
        // His hips are not quite where his centre of mass is.
        try expect(measures.most_away < walker.settings.leash_metres + 0.35);
    }
}

test "robot_walker: over land the force takes him along, hardly lifts him, and lets his hips swing" {
    const walker: *Walker = try testWalker(testing_allocator);
    defer walker.destroy();
    const usual: f32 = (Settings{}).help.lifts_share;
    var pulls: [3]f64 = undefined;
    for ([3]f32{ 1, usual, usual }, [3]f32{ 0, 0, 0.05 }, &pulls) |lifts_share, swings_metres, *pull| {
        walker.settings = .firm;
        walker.settings.help.lifts_share = lifts_share;
        walker.settings.letSwing(swings_metres);
        var game: TestGame = .beginAt(walker, .level, .{ 0, 0 }, 0);
        const walking: Asked = .{ .seconds = 4, .velocity = vec(test_walk, 0, 0) };
        const measures: Measures = try play(&game, walker, &.{ .{ .seconds = 0.5 }, walking });
        errdefer measures.print("straight on");
        try expectEqual(0, measures.times_begun);
        try expectEqual(0, measures.low_frames);
        try expect(measures.most_away < 0.4);
        pull.* = measures.pull_sum / _f64(measures.frames);
    }
    const told: []const u8 = "\n  pulled by {d:.2} of his weight, lifted fully {d:.2}, with a free play {d:.2}\n";
    errdefer report.print(told, .{ pulls[1], pulls[0], pulls[2] });
    if (report.requested()) {
        report.print(told, .{ pulls[1], pulls[0], pulls[2] });
    }
    try expect(pulls[1] < 0.8 * pulls[0]);
    try expect(pulls[2] < 0.8 * pulls[1]);
}

test "robot_walker: with light joints the ground meets him more softly, and he has them as soon as they are asked for" {
    const walker: *Walker = try testWalker(testing_allocator);
    defer walker.destroy();
    const running: Asked = .{ .seconds = 6, .velocity = vec(test_run, 0, 0) };
    var lands_with: [2]f64 = undefined;
    for ([2]?geno.Drive{ null, light_joints }, &lands_with) |drive, *weights| {
        walker.settings = .{ .drive = drive };
        var game: TestGame = .beginAt(walker, .level, .{ 0, 0 }, 0);
        const measures: Measures = try play(&game, walker, &.{ .{ .seconds = 0.5 }, running });
        errdefer measures.print("straight on");
        try expectEqual(0, measures.times_begun);
        try expectEqual(0, measures.low_frames);
        // As he sets off at a run he is left behind for a moment, on the leash.
        try expect(measures.most_away < walker.settings.leash_metres + 0.35);
        weights.* = measures.landsWith();
        // The joints are changed on his way: he is begun again once, beside the capsule, and goes on.
        walker.settings.drive = if (drive == null) light_joints else null;
        try goOn(&game, walker, .{ .seconds = 1, .velocity = running.velocity });
        try expectEqual(2, walker.times_begun);
        try expect(walker.metresAway() < 0.4);
    }
    const told: []const u8 = "\n  the ground meets him with {d:.1} times his weight, with light joints {d:.1}\n";
    errdefer report.print(told, .{ lands_with[0], lands_with[1] });
    if (report.requested()) {
        report.print(told, .{ lands_with[0], lands_with[1] });
    }
    try expect(lands_with[1] < 0.8 * lands_with[0]);
}

test "robot_walker: where he leads the capsule stays with him, as calm as a walk, and comes where the keys say" {
    const walker: *Walker = try testWalker(testing_allocator);
    defer walker.destroy();
    for ([_]f32{ 1, 0 }) |most_share| {
        // By himself he walks on the joints that he learned with.
        walker.settings = .firm;
        walker.settings.leads_share = 1;
        walker.settings.help.most_share = most_share;
        var game: TestGame = .beginAt(walker, .level, .{ 0, 0 }, 0);
        const walking: Asked = .{ .seconds = 1, .velocity = vec(test_walk, 0, 0) };
        const measures: Measures = try play(&game, walker, &.{ .{ .seconds = 0.5 }, walking, walking });
        errdefer measures.print("led by him");
        try expectEqual(0, measures.times_begun);
        try expect(measures.most_away < 0.35);
        try expect(game.capsule.place[0] > 2);
        // A second more of it: in no step does the capsule speed up faster than a player's own keys have it.
        for (0..60) |_| {
            const before: Vec = game.capsule.velocity;
            try goOn(&game, walker, .{ .seconds = frame_seconds, .velocity = walking.velocity });
            const speeds_up: f32 = length3(game.capsule.velocity - before) / frame_seconds;
            try expect(speeds_up < 14 * test_walk);
        }
    }
}

test "robot_walker: far out in a world he goes as he goes in its middle" {
    const walker: *Walker = try testWalker(testing_allocator);
    defer walker.destroy();
    const asked = [_]Asked{ .{ .seconds = 0.2 }, .{ .seconds = 1, .velocity = vec(test_walk, 0, 0) } };
    const corners = [_]Column{ .{ 0, 0 }, .{ 96_005, -64_011 } };
    const heights = [_]f64{ 0, 1234.5 };
    var hips_from_capsule: [2]Vec = undefined;
    for (&hips_from_capsule, corners, heights) |*from_capsule, corner, height| {
        var game: TestGame = .beginAt(walker, .{ .stairs = 2 }, corner, height);
        _ = try play(&game, walker, &asked);
        from_capsule.* = walker.fromCapsule();
    }
    const apart: f32 = length3(hips_from_capsule[1] - hips_from_capsule[0]);
    errdefer report.print("\n  32 km out: {d:.4} m from where he is in the middle\n", .{apart});
    try expect(apart < 0.05);
}

test "robot_walker: he starts with a key, jumps as the capsule does, and stands beside it wherever it is put" {
    const walker: *Walker = try testWalker(testing_allocator);
    defer walker.destroy();
    var game: TestGame = .beginAt(walker, .level, .{ 0, 0 }, 0);
    _ = try play(&game, walker, &.{.{ .seconds = 0.5 }});

    // A third of a second after the key is down he goes at half the speed asked, or faster.
    const starting: Asked = .{ .seconds = 1.0 / 3.0, .velocity = vec(test_walk, 0, 0) };
    try goOn(&game, walker, starting);
    const speed: f32 = walker.show.?.fleet.data[0].joint_velocities[0];
    errdefer report.print("\n  {d:.2} m/s after a third of a second\n", .{speed});
    try expect(speed > 0.5 * test_walk);

    // In the middle of a jump his hips are as much higher as the capsule is, to a third.
    try goOn(&game, walker, .{ .seconds = 1, .velocity = vec(test_walk, 0, 0) });
    try goOn(&game, walker, .{ .seconds = 0.4, .velocity = vec(test_walk, 0, 0), .jumps = true });
    const jumped: f32 = _f32(game.capsule.place[2]);
    const lag: f32 = @abs(walker.fromCapsule()[2]);
    errdefer report.print("\n  the capsule {d:.2} m up, he {d:.2} m from it\n", .{ jumped, lag });
    try expect(jumped > 1.5);
    try expect(lag < jumped / 3);
    try goOn(&game, walker, .{ .seconds = 1 });
    try expectEqual(1, walker.times_begun);

    // Put elsewhere by its game, he is there with it at once.
    game.capsule.place[0] += 300;
    try goOn(&game, walker, .{ .seconds = 0.1 });
    try expectEqual(2, walker.times_begun);
    try expect(walker.metresAway() < 0.2);
}

/// THE COURSES THAT ARE MEASURED: level land, nine stairs and `hills`, at the game's walk and at its run.
fn measuredCourses(hills: robot_ground.Field) [6]Course {
    return .{
        .{ .label = "level, the walk", .land = .level, .speed = test_walk },
        .{ .label = "level, the run", .land = .level, .speed = test_run },
        .{ .label = "stairs, the walk", .land = .{ .stairs = 9 }, .speed = test_walk },
        .{ .label = "stairs, the run", .land = .{ .stairs = 9 }, .speed = test_run },
        .{ .label = "hills, the walk", .land = .{ .hills = hills }, .speed = test_walk },
        .{ .label = "hills, the run", .land = .{ .hills = hills }, .speed = test_run },
    };
}

/// A WAY TO HOLD HIM, by its name in the measuring test.
const Held = struct { label: []const u8, settings: Settings };

/// THE LAST ONE IS A TRIAL OF HIS BALANCE, for a turn that soft no longer holds him upright: how much of the time he is
/// low tells how well he does it himself.
const measured_ways = [_]Held{
    .{ .label = "as he begins", .settings = .{} },
    .{ .label = "as he begins, on the joints that he learned with", .settings = .{ .drive = null } },
    .{ .label = "firmly", .settings = .firm },
    .{
        .label = "by at most his weight, and the capsule goes where he goes",
        .settings = he_leads: {
            var held: Settings = .{ .leads_share = 1 };
            held.help.most_share = 1;
            break :he_leads held;
        },
    },
    .{
        .label = "as he begins, but turned at 2 Hz",
        .settings = softly: {
            var held: Settings = .{};
            held.help.turning_frequency = 2;
            break :softly held;
        },
    },
};

/// ONE NETWORK's ROWS, a mean of five plays each with hardly different waits: one throw of the dice says little, 0.03
/// of his weight more or less, and two good networks lie no further apart than that. In each of `measured_ways`.
fn measureNetwork(gpa: Allocator, name: []const u8, network: []const u8) !void {
    const takes: [7]TakeFile = testTakes();
    const walker: *Walker = try .create(gpa, network, &takes, .{});
    defer walker.destroy();
    const hills: []f32 = try (robot_ground.Hills{}).make(gpa);
    defer gpa.free(hills);
    const courses: [6]Course = measuredCourses(.{ .side_bits = 6, .heights = hills });
    for (measured_ways) |held| {
        var by_course: [courses.len]Measures = @splat(.{});
        var by_way: [Course.way_count]Measures = @splat(.{});
        var sum: Measures = .{};
        for ([_]f32{ 0.58, 0.59, 0.6, 0.61, 0.62 }) |waits_share| {
            walker.settings = held.settings;
            walker.settings.waits_share = waits_share;
            for (courses, &by_course) |course, *of_course| {
                const all: Measures = try course.playAll(walker, &by_way);
                of_course.add(all);
                sum.add(all);
            }
        }
        report.print("\n{s}, {s}:\n", .{ name, held.label });
        for (courses, by_course) |course, of_course| {
            of_course.print(course.label);
        }
        for (Course.way_labels, by_way) |label, of_way| {
            of_way.print(label);
        }
        sum.print("all of it");
    }
}

/// NETWORKS TO MEASURE BESIDE THE GAME's OWN: a folder of players' files (`geno_trainer --judge-saved --player=`), each
/// under the name that its rows are to have. Where the folder is not there, the game's own is measured alone.
const measured_folder: []const u8 = "zig-out/walkers";

test "robot_walker: networks measured - the game's own and a folder's, held as he begins and in other ways" {
    if (!report.requested()) {
        return error.SkipZigTest;
    }
    const gpa: Allocator = testing_allocator;
    const io: Io = std.testing.io;
    try measureNetwork(gpa, "the game's own", assets.geno_policy_ground.bytes());
    const opened: Io.Dir.OpenError!Io.Dir = Io.Dir.cwd().openDir(io, measured_folder, .{ .iterate = true });
    if (opened == error.FileNotFound) {
        return;
    }
    var folder: Io.Dir = try opened;
    defer folder.close(io);
    var files: Io.Dir.Iterator = folder.iterate();
    while (try files.next(io)) |file| {
        const network: []u8 = try folder.readFileAlloc(io, file.name, gpa, .unlimited);
        defer gpa.free(network);
        try measureNetwork(gpa, file.name, network);
    }
}
