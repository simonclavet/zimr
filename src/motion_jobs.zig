//! src/motion_jobs.zig - A CHARACTER's MOTIONS, MADE WHILE THE GAME GOES ON.
//!
//! What it takes to get motion matching ready is nearly all of two kinds: every take read and prepared, and the tree
//! that their frames are searched by. For the seven takes of a walker they are nine tenths of about 100 ms, and a game
//! that did them in one frame would stand still in it - in a browser for three times as long. Both are bytes in, bytes
//! out, so they are JOBS (`jobs.zig`): a Web Worker's in a page, a thread's in a program.
//!
//! - `readDropJob`: a file's bytes read as a character, its take with its roles and the same take prepared as the
//!   database prepares it (`motion_matching.readDrop`).
//! - `buildTreeJob`: the search tree over the database's rows (`motion_matching.searchTreeOf`).
//!
//! An app puts both in its own table of kernels (`job_kernels`), and `MotionsLoader` does the rest, a step a frame:
//!
//!     a take's bytes  -> readDropJob ->  the take, prepared    one after the other
//!     all of them                    ->  the rows              on the game's thread
//!     the rows        -> buildTreeJob -> the tree              and the motions are there
//!
//! This file is compiled into the kernels' own wasm too, which imports nothing: it reaches only the pure parts of zimr.

const std = @import("std");
const Io = std.Io;
const character_flow = @import("character_flow.zig");
const jobs = @import("jobs.zig");
const matched_character = @import("matched_character.zig");
const motion_matching = @import("motion_matching.zig");

const Allocator = std.mem.Allocator;
const Motions = matched_character.Motions;
const TakeFile = matched_character.TakeFile;
const TakeWatcher = matched_character.TakeWatcher;
const Writer = Io.Writer;
const sliceAsBytes = std.mem.sliceAsBytes;

/// HOW A TAKE IS TO BE READ: the unit and up axis of its file, where its aim comes from, which the anchor faces with
/// (`motion_matching.AnchorSettings.steady`), and its pace. The rest of its preparation is `TakePreparation`'s
/// defaults. As it stands here it reads a take as `matched_character.Motions.init` does. `extern`: its bytes cross from
/// the page's wasm into the kernel's.
pub const DropHeader = extern struct {
    units: motion_matching.UnitChoice = .centimetres,
    up: motion_matching.UpChoice = .y_up,
    aim_from: motion_matching.AimSource = .hips,
    /// Whether the take comes with its own poses, every joint of every frame: half of all that comes back. Without them
    /// it has no frames, only its skeleton. What it is played and searched by is all in the prepared take.
    has_poses: bool = true,
    pace: f32 = 1,

    /// What `motion_matching.readDrop` is asked.
    pub fn choices(header: DropHeader) motion_matching.DropChoices {
        return .{
            .units = header.units,
            .up = header.up,
            .preparation = .{ .anchor = .steady(header.aim_from), .aim_from = header.aim_from },
            .pace = header.pace,
        };
    }
};

/// THE JOB OF A TAKE: its file's bytes read as a character - exactly `motion_matching.readDrop`, which the page would
/// run inline - and written for the page (`motion_matching.writeDropReading`). `gpa` is the job's arena, freed for it
/// when the job ends.
pub fn readDropJob(
    gpa: Allocator,
    header: DropHeader,
    bytes: []const u8,
    out: *Writer,
) !void {
    var reading: motion_matching.DropReading = try motion_matching.readDrop(gpa, bytes, header.choices());
    const leaves_the_poses: bool = !header.has_poses and reading == .character;
    if (leaves_the_poses) {
        const take: *character_flow.Take = &reading.character.roled.take;
        take.frame_count = 0;
        take.local_positions = &.{};
        take.local_rotations = &.{};
    }
    try motion_matching.writeDropReading(reading, out);
}

/// HOW A TREE IS ASKED FOR: how many numbers each of the rows has. `extern`, as `DropHeader` is.
pub const TreeHeader = extern struct {
    row_width: u32,
};

/// THE JOB OF THE TREE: the search table's rows, as they lie in the page's memory (`SearchTable.rows`), made a tree -
/// exactly `motion_matching.searchTreeOf`, which the database would run inline - and written for the page
/// (`motion_matching.writeSearchTree`).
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
    const tree: motion_matching.SearchTree = try motion_matching.searchTreeOf(gpa, rows, header.row_width);
    try motion_matching.writeSearchTree(tree, out);
}

/// Both, for an app's own table (`jobs.Registry`): `z.motion_jobs.job_kernels ++ .{...}`. Its `max_input` and
/// `max_output` have to have room for the longest take and for all the rows.
pub const job_kernels = .{
    .{ "readDrop", readDropJob },
    .{ "buildTree", buildTreeJob },
};

/// THE MOTIONS OF SOME TAKES, one piece a step. The takes are read one after the other, so that at most one of an app's
/// workers is busy with them.
pub const MotionsLoader = struct {
    gpa: Allocator,
    /// The takes, whose bytes the caller keeps until the motions are there.
    files: []const TakeFile,
    making: Motions.Making,
    /// How many of the takes have been read.
    read_count: usize = 0,
    /// The job that is out: a take's while there are no motions, then the tree's.
    job: ?jobs.Job = null,
    /// Their rows are laid, and they wait for the tree.
    motions: ?Motions = null,

    /// `watcher` is told of each take while its poses are at hand, in the step that the take lands in.
    pub fn init(
        gpa: Allocator,
        files: []const TakeFile,
        watcher: ?TakeWatcher,
    ) MotionsLoader {
        return .{ .gpa = gpa, .files = files, .making = Motions.Making.init(gpa, watcher, .owner) };
    }

    pub fn deinit(loader: *MotionsLoader) void {
        loader.letGoOfJob();
        loader.making.deinit();
        if (loader.motions) |*motions| {
            motions.deinit();
        }
        loader.* = undefined;
    }

    fn letGoOfJob(loader: *MotionsLoader) void {
        if (loader.job) |*job| {
            job.deinit();
        }
        loader.job = null;
    }

    /// ONE PIECE MORE, and the motions when that was the last one: the caller's from there on. `registry` is the app's
    /// table with this file's kernels in it, and a job's result lands in `room`, as large as the registry's
    /// `max_output`. Nothing is waited for: a step that finds its job still at work is over at once.
    pub fn step(loader: *MotionsLoader, comptime registry: type, room: []u8) !?Motions {
        const job: *jobs.Job = if (loader.job) |*out| out else return loader.next(registry);
        const landed: ?[]const u8 = job.pollInto(room) catch |err| {
            loader.letGoOfJob();
            // The page has lost its workers: the same piece again, which now runs on its own thread.
            return if (err == error.WorkersLost) null else err;
        };
        const bytes: []const u8 = landed orelse return null;
        defer loader.letGoOfJob();
        if (loader.motions != null) {
            return try loader.sorted(bytes);
        }
        try loader.takeOver(try motion_matching.readDropReading(loader.gpa, bytes));
        return null;
    }

    /// The next of the takes, read.
    fn takeOver(loader: *MotionsLoader, reading: motion_matching.DropReading) !void {
        const take: matched_character.MotionTake = loader.files[loader.read_count].take;
        loader.read_count += 1;
        try loader.making.takeOver(take, reading);
    }

    /// Gives the next job out, or lays the rows. With no job free it is asked for again in the next step.
    fn next(loader: *MotionsLoader, comptime registry: type) !?Motions {
        const gpa: Allocator = loader.gpa;
        const submitted: jobs.Error!jobs.Job = if (loader.motions) |*motions| blk: {
            const table: *const motion_matching.SearchTable = &motions.database.tables[0];
            const header: TreeHeader = .{ .row_width = @intCast(table.width) };
            break :blk registry.submit(gpa, buildTreeJob, header, sliceAsBytes(table.rows));
        } else if (loader.read_count < loader.files.len) blk: {
            const file: TakeFile = loader.files[loader.read_count];
            const has_poses: bool = loader.making.looksAtPoses(file.take);
            const header: DropHeader = .{ .has_poses = has_poses, .pace = file.take.pace };
            break :blk registry.submit(gpa, readDropJob, header, file.bytes);
        } else {
            loader.motions = try loader.making.finish();
            return null;
        };
        loader.job = submitted catch |err| if (err == error.QueueFull) null else return err;
        return null;
    }

    /// The motions with the tree in `bytes`, for the caller.
    fn sorted(loader: *MotionsLoader, bytes: []const u8) !Motions {
        const gpa: Allocator = loader.gpa;
        const database: *motion_matching.Database = &loader.motions.?.database;
        var tree: motion_matching.SearchTree = try motion_matching.readSearchTree(gpa, bytes);
        const table: *motion_matching.SearchTable = &database.tables[0];
        const is_taken: bool = table.installTree(gpa, tree, table.version);
        if (!is_taken) {
            tree.deinit(gpa);
            return error.MalformedRows;
        }
        // Whoever changes the features later has their tree at once, as without a loader.
        database.tree_builder = .rebuild;
        defer loader.motions = null;
        return loader.motions.?;
    }

    /// ALL THAT IS LEFT, HERE AND NOW, for whoever can wait for it.
    pub fn finish(loader: *MotionsLoader) !Motions {
        const gpa: Allocator = loader.gpa;
        loader.letGoOfJob();
        if (loader.motions == null) {
            for (loader.files[loader.read_count..]) |file| {
                const header: DropHeader = .{ .pace = file.take.pace };
                try loader.takeOver(try motion_matching.readDrop(gpa, file.bytes, header.choices()));
            }
            // The tree with the rows, in place of asking for it afterwards.
            loader.making.motions.database.tree_builder = .rebuild;
            loader.motions = try loader.making.finish();
        }
        const database: *motion_matching.Database = &loader.motions.?.database;
        if (database.tree_builder == .owner) {
            database.tree_builder = .rebuild;
            try database.rebuild(gpa, database.features);
        }
        defer loader.motions = null;
        return loader.motions.?;
    }
};
