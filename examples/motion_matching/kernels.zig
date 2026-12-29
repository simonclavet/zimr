//! examples/motion_matching/kernels.zig - the page's JOBS, each written as bytes that the page reads back:
//!
//! - `readDropJob` (the plan's D2: one take a job): a dropped file's bytes read as a character - its take with its
//!   roles, and the take prepared as the motion database prepares it (`motion_matching.readDrop`). A 4-minute LAFAN1
//!   take is about 90 MB of text: read and prepared on the page's own thread, it would freeze the page for seconds.
//! - `buildTreeJob`: the search tree over the database's rows (`motion_matching.searchTreeOf`), which for one such take
//!   would hold the page for about a tenth of a second, and for more takes longer.
//!
//! In a job they run on a Web Worker in a browser, or a thread natively, and the page keeps drawing.
//!
//! This file is compiled twice (`jobs.zig`'s header): into the page, where `registry.submit` checks the header's type,
//! and into the freestanding kernel wasm the workers run, which the build requires to import nothing - so the job
//! reaches only the pure parts of zimr: the capture readers, the take and the motion matching.

const z = @import("zimr");

const jobs = z.jobs;

/// The largest file the page reads: a drop over it is refused rather than allowed to exhaust a wasm page's memory.
/// LAFAN1's largest take on Geno, aiming2_subject3, is 107 MB of text (18,343 frames at 60 fps, its fingers with it).
pub const max_drop_bytes: usize = 128 << 20;

/// The largest result a job hands back: a reading (`mm.writeDropReading`) - the walk's 1,200 frames are about 2.8 MB,
/// so LAFAN1's longest take is about 43 MB - or a tree (`mm.writeSearchTree`), 161 bytes a searched frame, so all the
/// 96 minutes of LAFAN1's locomotion are about 56 MB. Each running job holds a buffer this size.
pub const max_result_bytes: usize = 64 << 20;

// Any game that reads its captures as it runs has the same two (`motion_jobs.zig`).
pub const DropHeader = z.motion_jobs.DropHeader;
pub const readDropJob = z.motion_jobs.readDropJob;
pub const TreeHeader = z.motion_jobs.TreeHeader;
pub const buildTreeJob = z.motion_jobs.buildTreeJob;

/// The kernel table, exposed so that registries can compose (`jobs.Registry`).
pub const job_kernels = z.motion_jobs.job_kernels;

pub const registry = jobs.Registry(job_kernels, .{
    .max_input = max_drop_bytes + @sizeOf(DropHeader),
    .max_output = max_result_bytes,
});
