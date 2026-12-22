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

const std = @import("std");
const Io = std.Io;
const z = @import("zimr");

const jobs = z.jobs;
const mm = z.motion_matching;
const Allocator = std.mem.Allocator;
const Writer = Io.Writer;
const sliceAsBytes = std.mem.sliceAsBytes;

/// The largest file the page reads: a drop over it is refused rather than allowed to exhaust a wasm page's memory.
/// LAFAN1's largest take on Geno, aiming2_subject3, is 107 MB of text (18,343 frames at 60 fps, its fingers with it).
pub const max_drop_bytes: usize = 128 << 20;

/// The largest result a job hands back: a reading (`mm.writeDropReading`) - the walk's 1,200 frames are about 2.8 MB,
/// so LAFAN1's longest take is about 43 MB - or a tree (`mm.writeSearchTree`), 161 bytes a searched frame, so all the
/// 96 minutes of LAFAN1's locomotion are about 56 MB. Each running job holds a buffer this size.
pub const max_result_bytes: usize = 64 << 20;

/// HOW THE PAGE ASKS FOR A DROP TO BE READ: the unit and up axis (D14), and where its aim comes from, which the anchor
/// faces with (`mm.AnchorSettings.steady`); the rest of its preparation is `mm.TakePreparation`'s defaults. `extern`:
/// its bytes cross from the page's wasm into the kernel's.
pub const DropHeader = extern struct {
    units: mm.UnitChoice,
    up: mm.UpChoice,
    aim_from: mm.AimSource,

    /// What `mm.readDrop` is asked.
    pub fn choices(header: DropHeader) mm.DropChoices {
        return .{
            .units = header.units,
            .up = header.up,
            .preparation = .{ .anchor = .steady(header.aim_from), .aim_from = header.aim_from },
        };
    }
};

/// THE JOB: the dropped file's bytes read as a character - exactly `mm.readDrop`, which the page would run inline -
/// and written for the page (`mm.writeDropReading`). `gpa` is the job's arena, freed for it when the job ends.
pub fn readDropJob(
    gpa: Allocator,
    header: DropHeader,
    bytes: []const u8,
    out: *Writer,
) !void {
    const reading: mm.DropReading = try mm.readDrop(gpa, bytes, header.choices());
    try mm.writeDropReading(reading, out);
}

/// HOW THE PAGE ASKS FOR A TREE: how many numbers each of the rows has. `extern`, as `DropHeader` is.
pub const TreeHeader = extern struct {
    row_width: u32,
};

/// THE TREE's JOB: the search table's rows, as they lie in the page's memory (`mm.Database.search_rows`), made a tree -
/// exactly `mm.searchTreeOf`, which the database would run inline - and written for the page (`mm.writeSearchTree`).
pub fn buildTreeJob(
    gpa: Allocator,
    header: TreeHeader,
    row_bytes: []const u8,
    out: *Writer,
) !void {
    const whole_numbers: bool = row_bytes.len % @sizeOf(f32) == 0;
    if (!whole_numbers) {
        return error.MalformedRows;
    }
    // a job's bytes carry no alignment: the numbers are copied to where they have theirs
    const rows: []f32 = try gpa.alloc(f32, row_bytes.len / @sizeOf(f32));
    @memcpy(sliceAsBytes(rows), row_bytes);
    const tree: mm.SearchTree = try mm.searchTreeOf(gpa, rows, header.row_width);
    try mm.writeSearchTree(tree, out);
}

/// The kernel table, exposed so that registries can compose (`jobs.Registry`).
pub const job_kernels = .{
    .{ "readDrop", readDropJob },
    .{ "buildTree", buildTreeJob },
};

pub const registry = jobs.Registry(job_kernels, .{
    .max_input = max_drop_bytes + @sizeOf(DropHeader),
    .max_output = max_result_bytes,
});
