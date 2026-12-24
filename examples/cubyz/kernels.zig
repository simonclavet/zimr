//! Pure off-main-thread chunk worker kernels (`examples/cubyz/kernels.zig`).
//!
//! This file is a bit special: `zimr`'s build graph compiles it twice when `.job_kernels = true`:
//!   1. Directly into the main Cubyz app, so `registry.submit` checks header types at compile time.
//!   2. Into a tiny, freestanding, zero-import `cubyz_kernels.wasm` module that browser Web Workers
//!      instantiate with `{}` -- no `SharedArrayBuffer` and no COOP/COEP headers required.
//!
//! On desktop builds, `zimr.jobs` runs the exact same functions on its background thread pool
//! (`std.Io.Threaded`). If a browser environment blocks Web Workers (for example a sandboxed
//! iframe), `zimr.jobs` quietly falls back to running them inline so the game still works.
//!
//! Because these kernels run inside an isolated worker memory space, they stay completely pure:
//! no mutable globals, no DOM/GPU/WASI imports, just bytes in and bytes out.
//! Licensed under GNU GPLv3 (see `examples/cubyz/LICENSE`).

const std = @import("std");
const z = @import("zimr");
const column_kernel = @import("column_kernel.zig");

const refAllDecls = std.testing.refAllDecls;

/// Export table read by `zimr.jobs.Registry` to generate worker dispatch IDs and WASM exports.
pub const job_kernels = .{
    .{ "buildColumn", column_kernel.buildColumn },
};

/// Compile-time job registry used by `ClientApp.streamLand` to submit its jobs.
pub const registry = z.jobs.Registry(job_kernels, .{
    .max_input = 4 << 10,
    .max_output = column_kernel.most_output,
});

test "the kernels compile, and their files' tests run with them" {
    refAllDecls(@This());
    refAllDecls(column_kernel);
}
