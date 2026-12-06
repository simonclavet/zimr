//! The kernel module's buffer lengths for THE LAB's GET-UPS (`examples/geno_lab`): a run's kinematic flow laid on the
//! lab's own device to sample a get-up from where the shown character lies (`robot_lab.LiveFlow`).
//!
//! A flow and its autoencoder hold tens of millions of weights, past the pages' buffers (`zn_mlp_sizes.zig`); the lab
//! samples one get-up at a time and trains nothing, so the activations are small. Every buffer stays within the
//! 128 MB a WebGPU storage binding is guaranteed, so the lab samples on every device it renders on - lavapipe
//! included. Native only: a page has no run folders, so no flow to sample.

/// No CPU twin: the flow runs on the lab's device, and its buffers are no part of the program.
pub const cpu_twin: bool = false;
/// 2^24 floats, 64 MB: one get-up's passes and its rollout's frames - the chunk code's sampler at the reference widths
/// lays 6.4 million, the frame latent's 1.7 million.
pub const acts_len: u32 = 1 << 24;
/// 2^10 floats: no replay of records - the lab learns nothing.
pub const ring_len: u32 = 1 << 10;
/// 2^21 floats, 8 MB: what the networks lay beside their passes even to sample - the frame latent's autoencoder 1.7
/// million, the chunk code's 17 thousand.
pub const dacts_len: u32 = 1 << 21;
/// 2^25 floats, 128 MB for each parameter buffer - exactly the storage binding WebGPU guarantees: the frame latent's
/// flow and autoencoder at the reference widths hold 32.7 million weights, the chunk code's 19.4 million.
pub const params_len: u32 = 1 << 25;
