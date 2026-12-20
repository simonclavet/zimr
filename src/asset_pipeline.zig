//! asset_pipeline - the build side of zimr's assets: one table, `assets/assets.zon`, each row baked by a build step,
//! and each app given a generated module, `assets`, that embeds the rows it names (src/notes/asset_pipeline_plan.md).
//!
//! build.zig imports this file; nothing in it runs in an app. Its parts, in the order a build meets them:
//!
//!   * `readTable` reads the table when the build configures: `std.zon.parse` makes it a `Table`, and a mistake
//!     stops the build at its line. The file is registered with `dependOnFileContents`, so an edit reconfigures the
//!     build without recompiling the build runner.
//!   * `AssetPipeline.bakedFile` makes a row's bake: one build step running the row's baker on the row's inputs. The
//!     zig cache keeps the output, keyed by the baker's own binary, the inputs' bytes and the options - so a bake runs
//!     again when, and only when, one of those changes, and its output never goes stale.
//!   * `AssetPipeline.module` gathers the baked files a program names into one folder, beside a generated
//!     `assets.zig` that embeds them, and makes that the program's `assets` module: `@import("assets").helmet_proxy`.
//!   * `AssetPipeline.testModule` is the tests' `assets`: each row an `Asset` whose `bytes()` reads the baked file
//!     from the path the build gives - embedded, the quick tests' binaries grew past what Windows will start.
//!   * `AssetPipeline.addCorpusRun` runs `tools/asset_corpus.zig` over every row - the check `tripwires` runs, or the
//!     refresh that pins this build's outputs in the corpus beside the table.
//!
//! Every input a baker reads is one of its arguments: a file a baker opened without declaring it would be invisible
//! to the cache, and its output could go stale.

const std = @import("std");
const Build = std.Build;
const LazyPath = Build.LazyPath;
const Module = Build.Module;
const Compile = Build.Step.Compile;
const Run = Build.Step.Run;
const WriteFile = Build.Step.WriteFile;
const StringHashMap = std.StringHashMap;
const Io = std.Io;
const Dir = Io.Dir;
const Writer = Io.Writer;
const zon_parse = std.zon.parse;
const extension = std.fs.path.extension;
const dirname = std.fs.path.dirname;
const isLower = std.ascii.isLower;
const isDigit = std.ascii.isDigit;
const expect = std.testing.expect;
const Md5 = std.crypto.hash.Md5;
const bytesToHex = std.fmt.bytesToHex;

/// A proxy mesh (`tools/mesh_bake.zig`): a .glb or .obj decimated to a few hundred triangles and its base colour
/// boxed down to a small block, written as a `.zig` file of consts - geometry for code the compiler runs.
pub const ProxyMeshRow = struct {
    name: []const u8,
    /// The .glb or .obj, from the root of the table's package.
    mesh: []const u8,
    /// The decimation's lattice: `grid` cells along each side of the mesh's box.
    grid: u32,
    /// The baked base-colour block's edge, in texels; an .obj has no texture and ignores it.
    texture_edge: u32,
};

/// A take (`tools/bake_take.zig`, ZTAKE001): a motion capture's window, its skeleton as text and its frames as the
/// floats `codecs.bvh.parse` makes of them - loaded by `codecs.bvh.loadBakedTake` as the `Data` the parse returns.
pub const TakeRow = struct {
    name: []const u8,
    /// The .bvh capture, from the root of the table's package.
    bvh: []const u8,
    /// The window kept: `count` frames from `first`; 0 for every frame from `first` on.
    first: u32 = 0,
    count: u32 = 0,
};

/// How a clip is made of its capture (`src/robot_bake_clip.zig`).
pub const ClipMethod = enum {
    /// Onto Geno, whose model is made from his skeleton: each frame written into his joints, then rested on the floor.
    copy,
    /// Onto another robot by inverse kinematics, smoothed and lifted clear of the floor.
    retarget,
};

/// A robot's clip (`src/robot_bake_clip.zig`, ZCLIP001), kept in the tree - its baker needs the robot family, which
/// changes often, so programs embed the checked-in file and only the corpus bakes it afresh, to hold the file to it
/// (store `tree`, D2).
pub const ClipRow = struct {
    name: []const u8,
    /// The .bvh capture, the robot's MJCF, and the pose file - Geno's bind pose for a copy, the stance a retarget
    /// starts from - each from the root of the table's package.
    bvh: []const u8,
    robot: []const u8,
    pose: []const u8,
    method: ClipMethod,
    /// A copy of the capture's mirror image.
    mirrored: bool = false,
    /// How much of the capture a retarget sees.
    seconds: f32 = 0,
    /// The window kept: `count` frames from `first`; 0 for every frame from `first` on.
    first: u32 = 0,
    count: u32 = 0,
    /// The checked-in clip, which programs embed and `asset-corpus-refresh` rebakes in place.
    tree: []const u8,
};

/// A file embedded as it is: no baker, one copy in the tree for every program that embeds it.
pub const FileRow = struct {
    name: []const u8,
    /// The file, from the root of the table's package.
    path: []const u8,
};

/// What `assets.zon` holds: one list per kind, every row named.
pub const Table = struct {
    proxy_meshes: []const ProxyMeshRow = &.{},
    takes: []const TakeRow = &.{},
    clips: []const ClipRow = &.{},
    files: []const FileRow = &.{},
};

/// What a baked file is, and so which baker makes it and how a program embeds it.
pub const Kind = enum { proxy_mesh, take, clip, file };

/// A row of the table, found by its name: its kind, and its place in its kind's list.
const RowPlace = struct {
    kind: Kind,
    index: usize,
};

/// The programs that bake, built once by zimr's build and handed to every pipeline - zimr's and each project's.
pub const Bakers = struct {
    /// `tools/mesh_bake.zig`: a .glb or .obj into a proxy mesh's `.zig` consts.
    mesh_bake: *Compile,
    /// `tools/bake_take.zig`: a .bvh capture's window into a take (ZTAKE001).
    take_bake: *Compile,
    /// `src/robot_bake_clip.zig`: a capture onto a robot, as a clip (ZCLIP001).
    clip_bake: *Compile,
};

/// A clip row's options, as its baker reads them and the corpus hashes them.
fn clipOptions(owner: *Build, row: ClipRow) []const u8 {
    return owner.fmt("method={s} mirrored={d} seconds={d} first={d} count={d}", .{
        @tagName(row.method),
        @intFromBool(row.mirrored),
        row.seconds,
        row.first,
        row.count,
    });
}

/// A take row's options, as its baker reads them and the corpus hashes them: the one text both take.
fn takeOptions(owner: *Build, row: TakeRow) []const u8 {
    return owner.fmt("first={d} count={d}", .{ row.first, row.count });
}

/// The MD5 of `text` as 32 lowercase hexadecimal digits - a baked file's header gives its options' MD5 so.
fn md5Hex(text: []const u8) [32]u8 {
    var hash: Md5 = .init(.{});
    hash.update(text);
    var digest: [Md5.digest_length]u8 = undefined;
    hash.final(&digest);
    return bytesToHex(digest, .lower);
}

/// The check every generated `assets` module ends with: a baked file's header gives the MD5 of the options it was
/// baked from (bytes 8 to 40, `codecs.bvh.baked_options_md5_offset`), and a file a row has moved on from - a checked-in
/// one not yet rebaked - fails the build as the program compiles, naming the row.
const baked_check_source: []const u8 =
    \\
    \\fn bakedFromItsRow(
    \\    comptime bytes: []const u8,
    \\    comptime name: []const u8,
    \\    comptime options_md5: []const u8,
    \\) []const u8 {
    \\    @setEvalBranchQuota(10_000);
    \\    const baked_md5: []const u8 = bytes[8..40];
    \\    for (baked_md5, options_md5) |baked_digit, row_digit| {
    \\        if (baked_digit != row_digit) {
    \\            @compileError(name ++ " was baked from other options than its row: zig build asset-corpus-refresh");
    \\        }
    \\    }
    \\    return bytes;
    \\}
    \\
;

/// The tests' module's `Asset` (`AssetPipeline.testModule`): a row's file, read when a test first asks for it. One
/// process reads each file once; the bytes live until it exits, from the page allocator, so a test's leak check never
/// counts them. Not for threads: the tests ask for their assets on the thread that runs them.
const test_asset_source: []const u8 =
    \\
    \\const std = @import("std");
    \\
    \\pub const Asset = struct {
    \\    name: []const u8,
    \\    path: []const u8,
    \\    cache: *?[]const u8,
    \\    /// A take's: the options MD5 its row bakes it with, which its header must name.
    \\    options_md5: ?*const [32]u8 = null,
    \\
    \\    /// The file's bytes, read the first time they are asked for.
    \\    pub fn bytes(asset: Asset) []const u8 {
    \\        if (asset.cache.*) |known| {
    \\            return known;
    \\        }
    \\        const page: std.mem.Allocator = std.heap.page_allocator;
    \\        var threaded: std.Io.Threaded = .init(page, .{});
    \\        defer threaded.deinit();
    \\        const io: std.Io = threaded.io();
    \\        const read: []u8 = std.Io.Dir.cwd().readFileAlloc(io, asset.path, page, .unlimited) catch |err| {
    \\            const why: []const u8 = @errorName(err);
    \\            std.debug.panic("asset {s}: {s} cannot be read ({s})", .{ asset.name, asset.path, why });
    \\        };
    \\        if (asset.options_md5) |row_md5| {
    \\            const names_its_row: bool = read.len >= 40 and std.mem.eql(u8, read[8..40], row_md5);
    \\            if (!names_its_row) {
    \\                const refresh: []const u8 = "zig build asset-corpus-refresh";
    \\                const why: []const u8 = "was baked from other options than its row";
    \\                std.debug.panic("asset {s} {s}: {s}", .{ asset.name, why, refresh });
    \\            }
    \\        }
    \\        asset.cache.* = read;
    \\        return read;
    \\    }
    \\};
    \\
;

/// Whether `name` can be a row's name: snake_case, so it is a Zig identifier the generated module declares.
fn isRowName(name: []const u8) bool {
    if (name.len == 0) {
        return false;
    }
    const starts_with_letter: bool = isLower(name[0]);
    if (!starts_with_letter) {
        return false;
    }
    for (name) |character| {
        const is_allowed: bool = isLower(character) or isDigit(character) or character == '_';
        if (!is_allowed) {
            return false;
        }
    }
    return true;
}

/// The table at `table_path` - from the root of `owner`'s package - read when the build configures. A mistake in it
/// stops the build with the line and what is wrong there.
pub fn readTable(owner: *Build, table_path: []const u8) Table {
    const io: Io = owner.graph.io;
    const package_root: Dir = owner.package.root.root_dir.handle;
    const most_table_bytes: Io.Limit = .limited(1 << 20);
    const source: [:0]const u8 =
        package_root.readFileAllocOptions(io, table_path, owner.allocator, most_table_bytes, .of(u8), 0) catch |err| {
            std.debug.panic("asset pipeline: cannot read the table {s}: {s}", .{ table_path, @errorName(err) });
        };
    var diagnostics: zon_parse.Diagnostics = undefined;
    const table: Table = zon_parse.fromSlice(Table, .{
        .gpa = owner.allocator,
        .arena = owner.allocator,
        .source = source,
        .diagnostics = &diagnostics,
    }) catch |err| switch (err) {
        error.OutOfMemory => @panic("OOM"),
        error.ParseZon => std.debug.panic("{f}", .{diagnostics.fmt(table_path)}),
    };
    owner.dependOnFileContents(owner.path(table_path));
    return table;
}

/// One table's bakes and the modules that embed them. zimr's build makes one for `assets/assets.zon`; a project
/// makes one for its own table, with zimr's bakers.
pub const AssetPipeline = struct {
    /// The builder the table belongs to - zimr's, or a project's - from whose root the table's paths are read.
    owner: *Build,
    table_path: []const u8,
    table: Table,
    bakers: Bakers,
    rows: StringHashMap(RowPlace),
    /// Each row's bake, made the first time something asks for it.
    baked_files: StringHashMap(LazyPath),
    /// Each program's `assets` module, made once: a program built for several targets, or imported into the
    /// launcher, embeds the one module.
    modules: StringHashMap(*Module),

    pub fn init(owner: *Build, table_path: []const u8, bakers: Bakers) *AssetPipeline {
        const pipeline: *AssetPipeline = owner.allocator.create(AssetPipeline) catch @panic("OOM");
        pipeline.* = .{
            .owner = owner,
            .table_path = table_path,
            .table = readTable(owner, table_path),
            .bakers = bakers,
            .rows = .empty,
            .baked_files = .empty,
            .modules = .empty,
        };
        for (pipeline.table.proxy_meshes, 0..) |row, index| {
            pipeline.addRow(row.name, .{ .kind = .proxy_mesh, .index = index });
        }
        for (pipeline.table.takes, 0..) |row, index| {
            pipeline.addRow(row.name, .{ .kind = .take, .index = index });
        }
        for (pipeline.table.clips, 0..) |row, index| {
            pipeline.addRow(row.name, .{ .kind = .clip, .index = index });
        }
        for (pipeline.table.files, 0..) |row, index| {
            pipeline.addRow(row.name, .{ .kind = .file, .index = index });
        }
        return pipeline;
    }

    fn addRow(pipeline: *AssetPipeline, name: []const u8, place: RowPlace) void {
        if (!isRowName(name)) {
            std.debug.panic(
                "{s}: '{s}' cannot name a row - a row's name is snake_case: a lowercase letter, then lowercase " ++
                    "letters, digits and underscores",
                .{ pipeline.table_path, name },
            );
        }
        const entry: StringHashMap(RowPlace).GetOrPutResult =
            pipeline.rows.getOrPut(pipeline.owner.allocator, name) catch @panic("OOM");
        if (entry.found_existing) {
            std.debug.panic("{s}: two rows named '{s}'", .{ pipeline.table_path, name });
        }
        entry.value_ptr.* = place;
    }

    /// The row named `name`, for `asker` - the program, or the step, that names it.
    fn rowNamed(
        pipeline: *const AssetPipeline,
        name: []const u8,
        asker: []const u8,
    ) RowPlace {
        return pipeline.rows.get(name) orelse
            std.debug.panic("{s}: names the asset '{s}', which {s} has no row for", .{
                asker,
                name,
                pipeline.table_path,
            });
    }

    /// The baked file of the row named `name`, its bake made the first time it is asked for.
    pub fn bakedFile(pipeline: *AssetPipeline, name: []const u8) LazyPath {
        if (pipeline.baked_files.get(name)) |known| {
            return known;
        }
        const place: RowPlace = pipeline.rowNamed(name, "the asset pipeline");
        const baked: LazyPath = switch (place.kind) {
            .proxy_mesh => pipeline.bakeProxyMesh(pipeline.table.proxy_meshes[place.index]),
            .take => pipeline.bakeTake(pipeline.table.takes[place.index]),
            // The checked-in file: what programs embed. The corpus bakes it afresh (`bakeClip`) to hold it.
            .clip => pipeline.owner.path(pipeline.table.clips[place.index].tree),
            .file => pipeline.owner.path(pipeline.table.files[place.index].path),
        };
        pipeline.baked_files.put(pipeline.owner.allocator, name, baked) catch @panic("OOM");
        return baked;
    }

    /// `tools/mesh_bake.zig <mesh> <out.zig> <grid> <texture edge>`: the arguments build.zig's `bakeMesh` gives it,
    /// and the output named for the row, as `bakeMesh` names it for its import - so a row bakes the same bytes.
    /// `tools/bake_take.zig <capture> <out.ztake> <options>`, the options the corpus hashes too.
    fn bakeTake(pipeline: *AssetPipeline, row: TakeRow) LazyPath {
        const b: *Build = pipeline.owner;
        const bake: *Run = b.addRunArtifact(pipeline.bakers.take_bake);
        bake.addFileArg(b.path(row.bvh));
        const baked: LazyPath = bake.addOutputFileArg(b.fmt("{s}.ztake", .{row.name}));
        bake.addArg(takeOptions(b, row));
        return baked;
    }

    /// `src/robot_bake_clip.zig <capture> <robot> <pose> <out.zclip> <options>`: a fresh bake of a clip row, which only
    /// the corpus asks for - programs embed the clip in the tree.
    fn bakeClip(pipeline: *AssetPipeline, row: ClipRow) LazyPath {
        const b: *Build = pipeline.owner;
        const bake: *Run = b.addRunArtifact(pipeline.bakers.clip_bake);
        bake.addFileArg(b.path(row.bvh));
        bake.addFileArg(b.path(row.robot));
        bake.addFileArg(b.path(row.pose));
        const baked: LazyPath = bake.addOutputFileArg(b.fmt("{s}.zclip", .{row.name}));
        bake.addArg(clipOptions(b, row));
        return baked;
    }

    fn bakeProxyMesh(pipeline: *AssetPipeline, row: ProxyMeshRow) LazyPath {
        const b: *Build = pipeline.owner;
        const bake: *Run = b.addRunArtifact(pipeline.bakers.mesh_bake);
        bake.addFileArg(b.path(row.mesh));
        const baked: LazyPath = bake.addOutputFileArg(b.fmt("{s}.zig", .{row.name}));
        bake.addArg(b.fmt("{d}", .{row.grid}));
        bake.addArg(b.fmt("{d}", .{row.texture_edge}));
        return baked;
    }

    /// The `assets` module of the program `program_name`, holding the rows `names`: their baked files copied into one
    /// folder, beside a generated `assets.zig` that declares each by its row's name - a proxy mesh as its `.zig`
    /// module (`@import`), a file as its bytes (`@embedFile`). Lazy, as every Zig declaration is: a row the program
    /// lists but never mentions is baked, and not embedded.
    pub fn module(
        pipeline: *AssetPipeline,
        program_name: []const u8,
        names: []const []const u8,
    ) *Module {
        if (pipeline.modules.get(program_name)) |known| {
            return known;
        }
        const b: *Build = pipeline.owner;
        const folder: *WriteFile = b.addWriteFiles();
        var source: Writer.Allocating = .init(b.allocator);
        const out: *Writer = &source.writer;
        out.print(
            "//! The assets of {s}, from {s} - generated by zimr's asset pipeline (src/asset_pipeline.zig); do not " ++
                "edit.\n\n",
            .{ program_name, pipeline.table_path },
        ) catch @panic("OOM");
        for (names) |name| {
            const place: RowPlace = pipeline.rowNamed(name, program_name);
            const baked: LazyPath = pipeline.bakedFile(name);
            switch (place.kind) {
                .proxy_mesh => {
                    const file_name: []const u8 = b.fmt("{s}.zig", .{name});
                    _ = folder.addCopyFile(baked, file_name);
                    out.print("pub const {s} = @import(\"{s}\");\n", .{ name, file_name }) catch @panic("OOM");
                },
                .take => {
                    const file_name: []const u8 = b.fmt("{s}.ztake", .{name});
                    _ = folder.addCopyFile(baked, file_name);
                    const options_md5: [32]u8 = md5Hex(takeOptions(b, pipeline.table.takes[place.index]));
                    out.print(
                        "pub const {s}: []const u8 = bakedFromItsRow(@embedFile(\"{s}\"), \"{s}\", \"{s}\");\n",
                        .{ name, file_name, name, &options_md5 },
                    ) catch @panic("OOM");
                },
                .clip => {
                    // ZCLIP001 keeps the format its pages and the trainer read, byte for byte: no options MD5 in its
                    // header to check; the corpus holds the file to a fresh bake instead.
                    const file_name: []const u8 = b.fmt("{s}.zclip", .{name});
                    _ = folder.addCopyFile(baked, file_name);
                    out.print("pub const {s}: []const u8 = @embedFile(\"{s}\");\n", .{ name, file_name }) catch
                        @panic("OOM");
                },
                .file => {
                    const source_path: []const u8 = pipeline.table.files[place.index].path;
                    const file_name: []const u8 = b.fmt("{s}{s}", .{ name, extension(source_path) });
                    _ = folder.addCopyFile(baked, file_name);
                    out.print("pub const {s}: []const u8 = @embedFile(\"{s}\");\n", .{ name, file_name }) catch
                        @panic("OOM");
                },
            }
        }
        out.writeAll(baked_check_source) catch @panic("OOM");
        const root: LazyPath = folder.add("assets.zig", source.written());
        const assets_module: *Module = b.createModule(.{ .root_source_file = root });
        pipeline.modules.put(b.allocator, program_name, assets_module) catch @panic("OOM");
        return assets_module;
    }

    /// The tests' `assets` module, holding the rows `names`: each an `Asset` whose `bytes()` reads its baked file from
    /// the path the build gives it, the first time it is asked for, and keeps it for the process - where a program's
    /// module (`module`) embeds them. Measured Dec 19: Zig's own x86-64 backend, the quick tests' (Debug), made a 9 MB
    /// embedded file cost 59 MB of test binary (LLVM: 2 MB), and the robot family's binary with every test's assets in
    /// it came to 1.6 GB, which Windows refused to start. The paths come from an options module (`addOptionPath`), so
    /// a test binary is rebuilt, and its tests run again, when a file it reads changes - and a file that cannot be
    /// read stops the test with its row's name and its path, never a skip.
    pub fn testModule(pipeline: *AssetPipeline, names: []const []const u8) *Module {
        const b: *Build = pipeline.owner;
        const paths: *Build.Step.Options = b.addOptions();
        var source: Writer.Allocating = .init(b.allocator);
        const out: *Writer = &source.writer;
        out.print(
            "//! The assets of zimr's tests, from {s} - generated by zimr's asset pipeline " ++
                "(src/asset_pipeline.zig); do not edit.\n\nconst paths = @import(\"asset_paths\");\n\n",
            .{pipeline.table_path},
        ) catch @panic("OOM");
        for (names) |name| {
            const place: RowPlace = pipeline.rowNamed(name, "the tests");
            paths.addOptionPath(name, pipeline.bakedFile(name));
            // A take's header names the options it was baked from: `bytes()` holds them to its row's.
            const options_md5: ?[32]u8 = switch (place.kind) {
                .take => md5Hex(takeOptions(b, pipeline.table.takes[place.index])),
                .proxy_mesh, .clip, .file => null,
            };
            out.print("var {s}_bytes: ?[]const u8 = null;\npub const {s}: Asset = .{{ .name = \"{s}\", ", .{
                name,
                name,
                name,
            }) catch @panic("OOM");
            out.print(".path = paths.{s}, .cache = &{s}_bytes", .{ name, name }) catch @panic("OOM");
            if (options_md5) |md5| {
                out.print(", .options_md5 = \"{s}\"", .{&md5}) catch @panic("OOM");
            }
            out.writeAll(" };\n") catch @panic("OOM");
        }
        out.writeAll(test_asset_source) catch @panic("OOM");
        const folder: *WriteFile = b.addWriteFiles();
        const root: LazyPath = folder.add("assets.zig", source.written());
        const assets_module: *Module = b.createModule(.{ .root_source_file = root });
        assets_module.addImport("asset_paths", paths.createModule());
        return assets_module;
    }

    /// The corpus beside the table: `assets/asset_corpus.txt` for `assets/assets.zon`.
    pub fn corpusPath(pipeline: *const AssetPipeline) []const u8 {
        const table_folder: []const u8 = dirname(pipeline.table_path) orelse ".";
        return pipeline.owner.fmt("{s}/asset_corpus.txt", .{table_folder});
    }

    pub const CorpusMode = enum { check, refresh };

    /// `tools/asset_corpus.zig` over every row of the table, from the root of the table's package: `check` holds each
    /// baked file to the corpus beside the table, `refresh` pins this build's in it. Each row is a run of arguments the
    /// tool reads in order - `row=<name> kind=<kind> store=<store> options=<text> input=<file>... baked=<file>`.
    pub fn addCorpusRun(
        pipeline: *AssetPipeline,
        corpus_exe: *Compile,
        mode: CorpusMode,
    ) *Run {
        const b: *Build = pipeline.owner;
        const run: *Run = b.addRunArtifact(corpus_exe);
        run.setCwd(b.path("."));
        // It reads and writes files in the tree, which no input of the step names: it runs every time.
        run.has_side_effects = true;
        if (mode == .refresh) {
            run.addArg("--refresh");
        }
        run.addArg(pipeline.corpusPath());
        for (pipeline.table.proxy_meshes) |row| {
            pipeline.addCorpusRow(run, row.name, .proxy_mesh, b.fmt("grid={d} texture_edge={d}", .{
                row.grid,
                row.texture_edge,
            }), &.{row.mesh});
        }
        for (pipeline.table.takes) |row| {
            pipeline.addCorpusRow(run, row.name, .take, takeOptions(b, row), &.{row.bvh});
        }
        for (pipeline.table.clips) |row| {
            pipeline.addTreeCorpusRow(run, row);
        }
        for (pipeline.table.files) |row| {
            pipeline.addCorpusRow(run, row.name, .file, "", &.{row.path});
        }
        return run;
    }

    fn addCorpusRow(
        pipeline: *AssetPipeline,
        run: *Run,
        name: []const u8,
        kind: Kind,
        options: []const u8,
        inputs: []const []const u8,
    ) void {
        const b: *Build = pipeline.owner;
        run.addArg(b.fmt("row={s}", .{name}));
        run.addArg(b.fmt("kind={s}", .{@tagName(kind)}));
        run.addArg("store=cache");
        run.addArg(b.fmt("options={s}", .{options}));
        for (inputs) |input| {
            run.addPrefixedFileArg("input=", b.path(input));
        }
        run.addPrefixedFileArg("baked=", pipeline.bakedFile(name));
    }

    /// A clip's corpus row: a fresh bake as `baked=`, and the checked-in file as `tree=`, which the check holds to the
    /// bake and the refresh rewrites from it.
    fn addTreeCorpusRow(pipeline: *AssetPipeline, run: *Run, row: ClipRow) void {
        const b: *Build = pipeline.owner;
        run.addArg(b.fmt("row={s}", .{row.name}));
        run.addArg("kind=clip");
        run.addArg("store=tree");
        run.addArg(b.fmt("options={s}", .{clipOptions(b, row)}));
        for ([_][]const u8{ row.bvh, row.robot, row.pose }) |input| {
            run.addPrefixedFileArg("input=", b.path(input));
        }
        run.addPrefixedFileArg("baked=", pipeline.bakeClip(row));
        run.addArg(b.fmt("tree={s}", .{row.tree}));
    }
};

test "isRowName: snake_case identifiers only" {
    try expect(isRowName("helmet_proxy"));
    try expect(isRowName("dance1_20s"));
    try expect(!isRowName(""));
    try expect(!isRowName("1dance"));
    try expect(!isRowName("Geno"));
    try expect(!isRowName("geno-fbx"));
    try expect(!isRowName("_hidden"));
}
