//! The kernel module's buffer lengths for THE IMAGINER's TRAINER (`tools/imaginer_trainer.zig`), which `build.zig`
//! copies beside its own build of `zn_mlp.zig` under the name `zn_mlp_sizes.zig` - see that file for what each buffer
//! holds. A chunk autoencoder and a flow over its codes, and nothing else: no replay, no simulator. Some 3 GB in all,
//! so that it can train beside a policy's trainer on a card of 8.

/// No CPU twin: the networks run on the device alone.
pub const cpu_twin: bool = false;
/// 7 x 2^26 floats, 1.88 GB: the table of every frame - nine hours of 329 numbers a frame are 319 million, and a code
/// for each of their windows - and a batch's windows, its passes and the rollouts.
pub const acts_len: u32 = 7 << 26;
/// 2^10 floats: no replay of records.
pub const ring_len: u32 = 1 << 10;
/// 3 x 2^24 floats, 201 MB: a gradient for every activation a batch's passes hold.
pub const dacts_len: u32 = 3 << 24;
/// 5 x 2^23 floats, 168 MB for each parameter buffer: for chunks of 16 frames the autoencoder is 13.8 million weights
/// and the flow 14.5.
pub const params_len: u32 = 5 << 23;
