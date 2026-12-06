//! The kernel module's buffer lengths for the HEADLESS TRAINER (`tools/geno_trainer.zig`), which `build.zig` copies
//! beside its own build of `zn_mlp.zig` under the name `zn_mlp_sizes.zig` - see that file for what each buffer holds.
//!
//! Sized for the nights' recipes (`examples/geno_lab/recipes/`), measured on the CPU without a device (`geno_trainer
//! --layout`, the build's `geno-trainer-layout` step):
//!
//!                         the first run's      the seventh night's everything
//!     activations         53.1 million         418.3 million
//!     their gradients     9.3 million          21.3 million
//!     parameters          6.0 million          5.3 million
//!     the replay's ring   40.6 million         299.6 million
//!
//! - the seventh night's run tracking the minute's clips and the get-up database's takes, 122,396 frames of reference
//! tables, 1,024 characters with 600 decisions of replay each. A run that needs more is refused at its start, naming
//! the buffer (`KitActivationsTooSmall` and its siblings). The kinematic flow at the Control Operators reference's size
//! (`character_flow_kit`) is trained on the same pipe before the learner lays its own networks out; in chunks of six
//! frames (`KinematicFlowSettings.chunk_frames`), its skip network reading the chunk at every layer, it and its
//! autoencoder hold 32.8 million parameters.
//!
//! The device's buffers alone: the trainer keeps no CPU twin of the kernels (`cpu_twin`), which would hold every
//! buffer below as a static array in the program - gigabytes, and Windows refused to start a program of 1.9 GB. They
//! pass the 128 MB a WebGPU storage binding is guaranteed: they are a desktop GPU's, whose Vulkan binds 4 GB in one
//! buffer - 4.26 GB in all here, beside the simulator's. And their sum stays under the 4 GB the compiler lays one
//! struct of them out in (the kernel module's `Buffers`), which is what sets the gradients' length below. A browser
//! that trains uses the kernel module's own smaller sizes and smaller networks.

/// No CPU twin: the trainer runs its networks on the device alone, and measures a recipe's layout on a pipe that runs
/// nothing (`compute_host.Compute.initMeasure`, `geno_trainer --layout`).
pub const cpu_twin: bool = false;
/// 7 x 2^26 floats, 1.88 GB. The rollouts' blocks, the reference tables, the acting rows, the teachers' example rows
/// and the planner's candidate rows all live here - the batches' room, since the replay has a buffer of its own
/// (`ring_len`): the seventh night's run tracking the database's takes needs 418 million of its 470.
pub const acts_len: u32 = 7 << 26;
/// 5 x 2^26 floats, 1.34 GB: THE REPLAY OF RECORDS on the device (`robot_latent_kit.RecordRing`), the characters' and
/// the candidates' recorded lookaheads - XMimic's 20 s of replay, 600 decisions of 1,024 characters at 472 floats a
/// record, is 290 million, and the teacher's lookaheads a few million more. Past the 128 MB WebGPU guarantees: a
/// desktop GPU's Vulkan binds it whole (checked against `maxStorageBufferRange` at every binding, wgpu_vulkan.zig).
pub const ring_len: u32 = 5 << 26;
/// 3 x 2^24 floats, 192 MB: a gradient for every activation a backward reads - the policy's horizon over a batch of
/// windows, the critic's heads over theirs, the flow's training rows and the planner's scorer among them. The
/// seventh night's runs need 21.3 million of its 50.3; what the buffers' struct has left beside the others' lengths.
pub const dacts_len: u32 = 3 << 24;
/// 5 x 2^23 floats, 160 MB for each parameter buffer (the weights, their gradients, Adam's two moments, the loss):
/// every network's weights at a third of the reference implementations' widths - SuperMimic's world model and policy
/// 680 wide (theirs 2048), the flow as wide as the policy, the critic's heads 170 (EfficientTDMPC's 512) - with the
/// critic's target copies and the skip head: the first run needs 6.0 million, the seventh night's runs 5.3. And the
/// kinematic flow at the Control Operators reference's size, its skip network 10 x 1,024 in the autoencoder's latent
/// of 256, in chunks of six frames: the network reads [the chunk | z_prev | goal | t], 1,795 numbers, at every layer
/// and writes the chunk's 1,536 - 32.2 million parameters, the autoencoder 0.6 million more. Trained before the
/// learner lays its networks out, it fits alone; kept beside the tracker for the live get-ups (`lab.LiveGetUps`), its
/// 32.8 million follow the learner's on the same pipe - 38.8 million. Five times 2^23 holds both.
pub const params_len: u32 = 5 << 23;
