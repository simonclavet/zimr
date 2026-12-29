//! THE WALKER's TRAINER's BUFFER LENGTHS FOR ANY DEVICE (`-Dtrainer-portable=true`): no buffer past the 128 MB that
//! every one binds, for a crowd of a few dozen. `src/gpu/zn_mlp_sizes_walker.zig` holds a night's.

/// No CPU twin: the networks run on the device alone.
pub const cpu_twin: bool = false;
/// 2^25 floats, 134 MB: the most that every device binds.
pub const acts_len: u32 = 1 << 25;
/// 2^10 floats: no replay of records.
pub const ring_len: u32 = 1 << 10;
/// 2^23 floats, 34 MB.
pub const dacts_len: u32 = 1 << 23;
/// 2^23 floats, 34 MB for each parameter buffer.
pub const params_len: u32 = 1 << 23;
