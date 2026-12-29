//! The kernel module's buffer lengths for THE WALKER's TRAINER (`tools/walker_trainer.zig`), which `build.zig` copies
//! beside its own build of `zn_mlp.zig` under the name `zn_mlp_sizes.zig` - see that file for what each buffer holds. A
//! policy of three million weights, a critic, and one round of a crowd's rows: some 500 MB in all.

/// No CPU twin: the networks run on the device alone.
pub const cpu_twin: bool = false;
/// 2^26 floats, 268 MB: a round's rows - 16,640 of 1,763 numbers, 29 million - what was done in it, 4 million, and a
/// batch's rows and what the two networks make of them.
pub const acts_len: u32 = 1 << 26;
/// 2^10 floats: no replay of records.
pub const ring_len: u32 = 1 << 10;
/// 2^23 floats, 34 MB: a gradient for every activation of a batch of 2,048 rows.
pub const dacts_len: u32 = 1 << 23;
/// 2^23 floats, 34 MB for each parameter buffer: the policy's 3.1 million and a critic of up to 5.
pub const params_len: u32 = 1 << 23;
