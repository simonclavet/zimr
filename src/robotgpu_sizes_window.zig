//! robotgpu's arena lengths for A MEASURING RUN OF A WINDOW's COST ON THE DEVICE (`-Dhost-test-sizes=
//! src/robotgpu_sizes_window.zig`, vk_host_test's "robotgpu window cost"; nablamimic's G2, robotgpu_plan.md v8's C4),
//! in elements of each arena: Geno at 1,024 worlds, each with the step and decision records of a window of 64 decisions
//! of two physics steps - about 110,000 floats a world against a tracking world's 12,000 - and room. The run times the
//! device alone, but the test program builds a CPU twin elsewhere (`compute_host`'s `initCpu` refuses a build without
//! one), so the twin is kept: its arrays, never touched by this check, make the program about 800 MB - under the 2 GB
//! a Windows image may be. The other device checks run in this build as in the tests' own, at their own sizes.

/// The CPU twin kept, as the test program needs it.
pub const cpu_twin: bool = true;

/// Real-valued model constants: bodies, joints, dofs, geoms, and the clips of a tracking task (the test's own length).
pub const model_f: u32 = 1 << 18;
/// Topology and index tables.
pub const model_u: u32 = 1 << 18;
/// Per-world model parameters, for domain randomisation: 1,024 x 1,024.
pub const batch_f: u32 = 1 << 20;
/// Per-world state, everything derived from it, and the records: 1,024 worlds of a window of 64 decisions, about
/// 110,000 floats each - 113 million of these 134 million (512 MB, within a desktop GPU's binding).
pub const world_f: u32 = 1 << 27;
/// Per-world integers - counts, row kinds and sources, each row's Jacobian's dofs, the record's rows - 1,024 worlds of
/// a window of 64 decisions.
pub const world_u: u32 = 1 << 25;
/// Each world's constraint rows (`robotgpu.ConstraintRowsLayout`), 1,024 x 21,756 floats.
pub const efc_f: u32 = 1 << 25;
/// Per-world solver workspace.
pub const scratch: u32 = 1 << 23;
/// The host's window: uploads and small readbacks.
pub const io: u32 = 1 << 20;
