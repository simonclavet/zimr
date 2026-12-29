//! robot_tests.zig - the robot family's tests, compiled once and run once.
//!
//! Every robot file is its own fast test root, so `zig build zn-<stem>` iterates on one of them.
//! But a root runs the tests of everything it imports: `robot_control` reaches robot,
//! robot_physics, robot_mjcf, robot_scene, mjcf and codecs, and `robot_mpc` reaches most of that
//! again. As separate `test-fast` members, eleven roots compiled overlapping closures and ran the
//! same few hundred tests several times each.
//!
//! This root imports every one of them, so `test-fast` compiles the union once and runs each
//! test once, and the per-file roots drop out of `test-fast` while keeping their `zn-` steps.
//! * The imports below ARE the list: build.zig reads this file to decide which roots it stands
//! in for, so a robot file that is not imported here stays a `test-fast` member of its own.

const std = @import("std");
const refAllDecls = std.testing.refAllDecls;

pub const robot = @import("robot");
pub const robot_scene = @import("robot_scene.zig");
pub const robot_physics = @import("robot_physics.zig");
pub const robot_control = @import("robot_control.zig");
pub const robot_mpc = @import("robot_mpc.zig");
pub const robot_bmpc = @import("robot_bmpc.zig");
pub const robot_bmpc_dance = @import("robot_bmpc_dance.zig");
pub const robot_mjcf = @import("robot_mjcf.zig");
pub const robot_maximal = @import("robot_maximal.zig");
pub const robot_dance = @import("robot_dance.zig");
pub const robot_gym = @import("robot_gym.zig");
/// The GPU kit's proofs: kept out of the zimr module (they import `gpu/zn_mlp.zig` by path).
pub const gpu_learn_tests = @import("gpu_learn_tests.zig");
pub const kit_mlp = @import("kit_mlp.zig");
pub const kit_host = @import("kit_host.zig");
pub const kit_mlp_tests = @import("kit_mlp_tests.zig");
/// Learning by trial on the kit.
pub const kit_ppo_tests = @import("kit_ppo_tests.zig");
pub const robot_track = @import("robot_track.zig");
/// The simulator's gradient as a teacher: a window of the fleet's decisions walked back, clipped, made targets.
pub const robot_track_gradient = @import("robot_track_gradient.zig");
/// The critic of the policy's condition: what a state is worth, valuing the window's end for the simulator's gradient.
pub const robot_critic = @import("robot_critic.zig");
/// DynaFlow+ on Geno: the chunk's space, its squared term and the term's gradient; their tests, held against the
/// resident's own goal, in a file above both.
pub const robot_dynaflow = @import("robot_dynaflow.zig");
/// DynaFlow+'s chunk policy on the kit, acted by the host, and the learner that acts a window in chunks.
pub const robot_dynaflow_learner = @import("robot_dynaflow_learner.zig");
pub const robot_dynaflow_tests = @import("robot_dynaflow_tests.zig");
/// What a motion asks of Geno that no body can do, measured before any training.
pub const stream_measures = @import("stream_measures.zig");
/// The ground a training character walks on, columns with flat tops as the game's land, and a robot's contacts with it.
pub const robot_ground = @import("robot_ground.zig");
pub const robot_climb = @import("robot_climb.zig");
/// The motion matching character on Geno, and the stream a training fleet follows.
pub const robot_stream = @import("robot_stream.zig");
/// The minutes a policy is judged by, followed and alone.
pub const robot_course = @import("robot_course.zig");
/// The motion a stick asks for, imagined by a flow over chunks of motion.
pub const robot_imaginer = @import("robot_imaginer.zig");
pub const robot_world = @import("robot_world.zig");
pub const robot_supertrack = @import("robot_supertrack.zig");
pub const robot_latent = @import("robot_latent.zig");

pub const robot_geno = @import("robot_geno.zig");
pub const robot_latent_kit_tests = @import("robot_latent_kit_tests.zig");
pub const robot_track_resident_tests = @import("robot_track_resident_tests.zig");
pub const robot_policy = @import("robot_policy.zig");
pub const robot_ppo_track = @import("robot_ppo_track.zig");
/// The tracking task as a decision-level environment - every learner of it steps through `TrackEnv` - with its n-step
/// transitions; and SAC on it.
pub const robot_track_env = @import("robot_track_env.zig");
pub const robot_sac_track = @import("robot_sac_track.zig");
/// Its proofs, outside the zimr module for the same reason as `gpu_learn_tests`.
pub const robot_ppo_track_tests = @import("robot_ppo_track_tests.zig");
pub const robot_mocap_tutorial = @import("robot_mocap_tutorial.zig");
pub const robot_urdf = @import("robot_urdf.zig");
pub const mjcf = @import("mjcf.zig");
pub const urdf = @import("urdf.zig");

test {
    refAllDecls(@This());
}
