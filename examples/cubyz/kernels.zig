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
const Io = std.Io;
const z = @import("zimr");
const column_kernel = @import("column_kernel.zig");

const Allocator = std.mem.Allocator;
const Writer = Io.Writer;
const mm = z.motion_matching;
const refAllDecls = std.testing.refAllDecls;

/// Largest starter `.ztake` file accepted by `readDropJob` (largest LAFAN1 starter is ~798 KiB).
pub const max_drop_input_bytes: usize = 1 << 20;

/// Largest serialized `mm.DropReading` output buffer (`walk1_subject1_from_45s.ztake` is under 5 MiB).
pub const max_drop_output_bytes: usize = 6 << 20;

/// Header passed into `readDropJob` (matches `matched_character.preparation` when `.aim_from = .hips`).
pub const DropHeader = extern struct {
    units: mm.UnitChoice = .centimetres,
    up: mm.UpChoice = .y_up,
    aim_from: mm.AimSource = .hips,

    pub fn choices(header: DropHeader) mm.DropChoices {
        return .{
            .units = header.units,
            .up = header.up,
            .preparation = .{ .anchor = .steady(header.aim_from), .aim_from = header.aim_from },
        };
    }
};

/// Decode and prepare one `.ztake` / `.bvh` locomotion clip off the main thread (`mm.readDrop` +
/// `mm.writeDropReading`), so the first rendered frame of the world never waits on mocap setup.
pub fn readDropJob(
    gpa: Allocator,
    header: DropHeader,
    bytes: []const u8,
    out: *Writer,
) !void {
    const reading: mm.DropReading = try mm.readDrop(gpa, bytes, header.choices());
    try mm.writeDropReading(reading, out);
}

/// Export table read by `zimr.jobs.Registry` to generate worker dispatch IDs and WASM exports.
pub const job_kernels = .{
    .{ "buildColumn", column_kernel.buildColumn },
    .{ "readDrop", readDropJob },
};

/// Compile-time job registry used by `ClientApp` to submit column and motion-take jobs.
pub const registry = z.jobs.Registry(job_kernels, .{
    .max_input = @max(4 << 10, max_drop_input_bytes + @sizeOf(DropHeader)),
    .max_output = @max(column_kernel.most_output, max_drop_output_bytes),
});

test "the kernels compile, and their files' tests run with them" {
    refAllDecls(@This());
    refAllDecls(column_kernel);
}
