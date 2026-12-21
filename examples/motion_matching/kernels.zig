//! examples/motion_matching/kernels.zig - the page's JOB (the plan's D2: one take a job): a dropped file's bytes read
//! as a character - its take with its roles, and the take prepared as the motion database prepares it - written as
//! bytes the page reads back (`motion_matching.readDrop`, `writeDropReading`, `readDropReading`).
//!
//! A 4-minute LAFAN1 take is about 80 MB of text: read and prepared on the page's own thread, it would freeze the page
//! for seconds. In a job it runs on a Web Worker in a browser, or a thread natively, and the page keeps drawing.
//!
//! This file is compiled twice (`jobs.zig`'s header): into the page, where `registry.submit` checks the header's type,
//! and into the freestanding kernel wasm the workers run, which the build requires to import nothing - so the job
//! reaches only the pure parts of zimr: the capture readers, the take and the motion matching.

const std = @import("std");
const Io = std.Io;
const z = @import("zimr");

const jobs = z.jobs;
const mm = z.motion_matching;
const Allocator = std.mem.Allocator;
const Writer = Io.Writer;

/// The largest file the page reads: a drop over it is refused rather than allowed to exhaust a wasm page's memory.
/// LAFAN1's longest takes are about 40 MB.
pub const max_drop_bytes: usize = 64 << 20;

/// The largest reading a job hands back (`mm.writeDropReading`): the walk's 20 s at 60 fps is about 2.8 MB, so this
/// holds a 4-minute take at 60 fps (about 34 MB) with room. Each running job holds a buffer this size.
pub const max_reading_bytes: usize = 64 << 20;

/// HOW THE PAGE ASKS FOR A DROP TO BE READ: the unit and up axis (D14); its take is prepared as `mm.TakePreparation`'s
/// defaults prepare it, as the database's are. `extern`: its bytes cross from the page's wasm into the kernel's.
pub const DropHeader = extern struct {
    units: mm.UnitChoice,
    up: mm.UpChoice,
};

/// THE JOB: the dropped file's bytes read as a character - exactly `mm.readDrop`, which the page would run inline -
/// and written for the page (`mm.writeDropReading`). `gpa` is the job's arena, freed for it when the job ends.
pub fn readDropJob(
    gpa: Allocator,
    header: DropHeader,
    bytes: []const u8,
    out: *Writer,
) !void {
    const choices: mm.DropChoices = .{ .units = header.units, .up = header.up };
    const reading: mm.DropReading = try mm.readDrop(gpa, bytes, choices);
    try mm.writeDropReading(reading, out);
}

/// The kernel table, exposed so that registries can compose (`jobs.Registry`).
pub const job_kernels = .{
    .{ "readDrop", readDropJob },
};

pub const registry = jobs.Registry(job_kernels, .{
    .max_input = max_drop_bytes + @sizeOf(DropHeader),
    .max_output = max_reading_bytes,
});
