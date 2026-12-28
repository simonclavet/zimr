//! asset_pipeline - the build side of zimr's assets (src/notes/asset_pipeline_plan.md). One table, `assets/assets.zon`,
//! names every file the programs and the tests read; the build makes each, and code reads it by its row's name:
//!
//!     const geno_fbx: []const u8 = @import("assets").geno_fbx.bytes();
//!
//! The same call in a program and in a test. A program's `assets` module EMBEDS the rows its build lists (`.assets`
//! in its row of build.zig), so a page needs no files beside it; the tests' module READS each row's file from the path
//! the build gives, the first time a test asks for it (embedded, the quick tests' binaries grew past what Windows will
//! start). Two kinds of row are not one file's bytes: a proxy mesh is baked into Zig source, and
//! `@import("assets").<row>` is that module; a folder is all its files, `@import("assets").<row>.files()`.
//!
//! build.zig imports this file; nothing in it runs in a program. Its parts, in the order a build meets them:
//!
//!   * `readTable` reads the table when the build configures: `std.zon.parse` makes it a `Table`, and a mistake stops
//!     the build at its line. The file is registered with `dependOnFileContents`, so an edit reconfigures the build
//!     without recompiling the build runner.
//!   * `AssetPipeline.bakedFile` is a row's file: a file row's own, a clip's checked-in one, or a bake - one build step
//!     running the row's baker on the row's inputs. The zig cache keeps a bake, keyed by the baker's own binary, the
//!     inputs' bytes and the options, so it runs again when, and only when, one of those changes.
//!   * `AssetPipeline.module` is a program's `assets`; `AssetPipeline.testModule` the tests'.
//!   * `AssetPipeline.addCorpusRun` runs `tools/asset_corpus.zig` over every row a baker makes - the check `tripwires`
//!     runs (a baker that now makes other bytes of the same inputs fails it, and so does a stale checked-in clip), or
//!     the refresh that pins this build's bakes in the corpus beside the table.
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
const Options = Build.Step.Options;
const StringHashMap = std.StringHashMap;
const Io = std.Io;
const Dir = Io.Dir;
const Writer = Io.Writer;
const zon_parse = std.zon.parse;
const extension = std.fs.path.extension;
const dirname = std.fs.path.dirname;
const basename = std.fs.path.basename;
const Allocator = std.mem.Allocator;
const ArrayList = std.ArrayList;
const isLower = std.ascii.isLower;
const isDigit = std.ascii.isDigit;
const expect = std.testing.expect;
const eql = std.mem.eql;
const splitScalar = std.mem.splitScalar;
const ArenaAllocator = std.heap.ArenaAllocator;
const expectEqual = std.testing.expectEqual;
const expectEqualStrings = std.testing.expectEqualStrings;
const sortSlice = std.mem.sort;
const testing_allocator = std.testing.allocator;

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

/// A model (`tools/bake_model.zig`): a glTF binary (.glb) with its images made smaller - each one longer than
/// `map_edge` halved until it fits and written again, a base colour's JPEG with its chroma halved and every other JPEG
/// with it full, a PNG as PNG - every progressive JPEG made baseline whatever its size, and the rest of the file as it
/// was.
pub const ModelRow = struct {
    name: []const u8,
    /// The .glb, from the root of the table's package.
    glb: []const u8,
    /// The longest edge a baked image keeps, in texels.
    map_edge: u32,
    /// The quality the baked JPEGs are written at, 1 to 100.
    quality: u8 = 90,
};

/// A file read as it is: no baker, one copy in the tree for every program and test that reads it.
pub const FileRow = struct {
    name: []const u8,
    /// The file, from the root of the table's package.
    path: []const u8,
};

/// A folder of files read together, each as it is: a page's photos, a sound's takes. A file put in the folder is in
/// the next build, with no row to write.
pub const FolderRow = struct {
    name: []const u8,
    /// The folder, from the root of the table's package: its own files, not those of a folder inside it.
    path: []const u8,
    /// What the row's files end in, with the dot. Whatever else is there, its README for one, is not the row's.
    extension: []const u8,
};

/// What `assets.zon` holds: one list per kind, every row named.
pub const Table = struct {
    proxy_meshes: []const ProxyMeshRow = &.{},
    takes: []const TakeRow = &.{},
    clips: []const ClipRow = &.{},
    models: []const ModelRow = &.{},
    files: []const FileRow = &.{},
    folders: []const FolderRow = &.{},
};

/// What a row's file is, and so which baker makes it and how a module gives it.
pub const Kind = enum { proxy_mesh, take, clip, model, file, folder };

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
    /// `tools/bake_model.zig`: a .glb with its images made smaller.
    model_bake: *Compile,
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

/// A model row's options, as its baker reads them and the corpus hashes them.
fn modelOptions(owner: *Build, row: ModelRow) []const u8 {
    return owner.fmt("map_edge={d} quality={d}", .{ row.map_edge, row.quality });
}

/// A take row's options, as its baker reads them and the corpus hashes them: the one text both take.
fn takeOptions(owner: *Build, row: TakeRow) []const u8 {
    return owner.fmt("first={d} count={d}", .{ row.first, row.count });
}

/// The rows of one program (`AssetPipeline.programModule`).
pub const ProgramRows = struct {
    /// What the program has inside it.
    embedded: []const []const u8,
    /// What a page of it loads after it has started, from beside it. A program for Windows or Linux has these inside
    /// too.
    beside_page: []const []const u8 = &.{},
    /// Whether nothing can lie beside the page, so that it has them inside: an Android app is one page and no more.
    is_page_alone: bool = false,
};

/// The types a program's module declares (`AssetPipeline.programModule`): a row's file, embedded or beside the page.
const embedded_asset_source: []const u8 =
    \\
    \\/// A row's file, embedded in the program - read as a test reads its own: `assets.<row>.bytes()`.
    \\pub const Asset = struct {
    \\    embedded: []const u8,
    \\
    \\    pub fn bytes(asset: Asset) []const u8 {
    \\        return asset.embedded;
    \\    }
    \\};
    \\
    \\/// A row's file that a page loads after it has started: what a `z.LateFile` is made of.
    \\pub const LateAsset = struct {
    \\    /// The file's name beside the page.
    \\    name: []const u8,
    \\    /// Its bytes in a program that has them inside. null on a page.
    \\    embedded: ?[]const u8,
    \\};
    \\
    \\/// A folder row's files, embedded in the program in the order of their names: `assets.<row>.files()`.
    \\pub const Folder = struct {
    \\    embedded: []const []const u8,
    \\
    \\    pub fn files(folder: Folder) []const []const u8 {
    \\        return folder.embedded;
    \\    }
    \\};
    \\
;

/// The `Asset` the tests' module declares (`AssetPipeline.testModule`): a row's file, read the first time a test asks
/// for it. One process reads each file once; the bytes live until it exits, from the page allocator, so a test's leak
/// check never counts them. Not for threads: the tests ask for their assets on the thread that runs them.
const read_asset_source: []const u8 =
    \\
    \\const std = @import("std");
    \\
    \\/// A row's file, read from the path the build gives - read as a program reads its own: `assets.<row>.bytes()`.
    \\pub const Asset = struct {
    \\    name: []const u8,
    \\    path: []const u8,
    \\    cache: *?[]const u8,
    \\
    \\    /// The file's bytes, read the first time they are asked for. A file that cannot be read stops the test.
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

/// Whether `path` can be a path of the table: lowercase letters, digits, `_`, `-` and `.`, its parts joined by single
/// `/`s, none of them `..`. One spelling for each file, so a row typed in another case than its file's fails on every
/// machine - Windows opens such a path, Linux does not (asset_pipeline_plan.md, 3.3: mr_asset_pipeline's rule).
fn isTablePath(path: []const u8) bool {
    if (path.len == 0) {
        return false;
    }
    var parts: std.mem.SplitIterator(u8, .scalar) = splitScalar(u8, path, '/');
    while (parts.next()) |part| {
        const is_empty_or_up: bool = part.len == 0 or eql(u8, part, "..");
        if (is_empty_or_up) {
            return false;
        }
        for (part) |character| {
            const is_allowed: bool = isLower(character) or isDigit(character) or character == '_' or
                character == '-' or character == '.';
            if (!is_allowed) {
                return false;
            }
        }
    }
    return true;
}

/// Stops the build if a path of `row_name`'s row is not a path of the table (`isTablePath`), naming the row and the
/// path.
fn checkTablePaths(
    table_path: []const u8,
    row_name: []const u8,
    paths: []const []const u8,
) void {
    for (paths) |path| {
        if (!isTablePath(path)) {
            std.debug.panic(
                "{s}: row '{s}': '{s}' cannot be a path of the table - lowercase letters, digits, '_', '-' and '.', " ++
                    "parts joined by single '/'",
                .{ table_path, row_name, path },
            );
        }
    }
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

fn nameLessThan(context: void, left: []const u8, right: []const u8) bool {
    _ = context;
    return std.mem.lessThan(u8, left, right);
}

/// The names of `folder`'s own files that end in `wanted_extension`, sorted: the same order on every machine, where a
/// folder's own order is not.
fn namesEndingIn(
    arena: Allocator,
    io: Io,
    folder: Dir,
    wanted_extension: []const u8,
) ![]const []const u8 {
    var names: ArrayList([]const u8) = .empty;
    var entries: Dir.Iterator = folder.iterate();
    while (try entries.next(io)) |entry| {
        const is_wanted: bool = entry.kind == .file and eql(u8, extension(entry.name), wanted_extension);
        if (is_wanted) {
            try names.append(arena, try arena.dupe(u8, entry.name));
        }
    }
    sortSlice([]const u8, names.items, {}, nameLessThan);
    return names.items;
}

/// One table's files and the modules that give them. zimr's build makes one for `assets/assets.zon`; a project makes
/// one for its own table, with zimr's bakers.
pub const AssetPipeline = struct {
    /// The builder the table belongs to - zimr's, or a project's - from whose root the table's paths are read.
    owner: *Build,
    table_path: []const u8,
    table: Table,
    bakers: Bakers,
    rows: StringHashMap(RowPlace),
    /// Each row's file, its bake made the first time something asks for it.
    baked_files: StringHashMap(LazyPath),
    /// Each program's `assets` module, made once: a program built for several targets, or imported into the
    /// launcher, embeds the one module.
    modules: StringHashMap(*Module),
    /// The tests' `assets` module, made once.
    test_module: ?*Module,
    /// The files of each folder row, in the table's order of them (`filesInFolder`).
    folder_files: []const []const []const u8,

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
            .test_module = null,
            .folder_files = &.{},
        };
        for (pipeline.table.proxy_meshes, 0..) |row, index| {
            pipeline.addRow(row.name, .{ .kind = .proxy_mesh, .index = index });
            checkTablePaths(table_path, row.name, &.{row.mesh});
        }
        for (pipeline.table.takes, 0..) |row, index| {
            pipeline.addRow(row.name, .{ .kind = .take, .index = index });
            checkTablePaths(table_path, row.name, &.{row.bvh});
        }
        for (pipeline.table.clips, 0..) |row, index| {
            pipeline.addRow(row.name, .{ .kind = .clip, .index = index });
            checkTablePaths(table_path, row.name, &.{ row.bvh, row.robot, row.pose, row.tree });
        }
        for (pipeline.table.models, 0..) |row, index| {
            pipeline.addRow(row.name, .{ .kind = .model, .index = index });
            checkTablePaths(table_path, row.name, &.{row.glb});
        }
        for (pipeline.table.files, 0..) |row, index| {
            pipeline.addRow(row.name, .{ .kind = .file, .index = index });
            checkTablePaths(table_path, row.name, &.{row.path});
        }
        const folder_files: [][]const []const u8 =
            owner.allocator.alloc([]const []const u8, pipeline.table.folders.len) catch @panic("OOM");
        for (pipeline.table.folders, folder_files, 0..) |row, *files, index| {
            pipeline.addRow(row.name, .{ .kind = .folder, .index = index });
            checkTablePaths(table_path, row.name, &.{row.path});
            files.* = pipeline.filesInFolder(row);
        }
        pipeline.folder_files = folder_files;
        return pipeline;
    }

    /// The paths of the files `row` holds, from the root of the table's package, in the order of their names. The
    /// build configures again when a file is put in the folder, taken out of it or renamed.
    fn filesInFolder(pipeline: *const AssetPipeline, row: FolderRow) []const []const u8 {
        const b: *Build = pipeline.owner;
        const io: Io = b.graph.io;
        const package_root: Dir = b.package.root.root_dir.handle;
        var folder: Dir = package_root.openDir(io, row.path, .{ .iterate = true }) catch |err| {
            // A fetched zimr holds what its build.zig.zon lists, which is not every asset. Its pages are not built
            // there, and nothing else asks for this row.
            const is_fetched: bool = b.package.pkg_hash.len > 0;
            if (is_fetched and err == error.FileNotFound) {
                return &.{};
            }
            std.debug.panic(
                "{s}: row '{s}': cannot open the folder {s}: {s}",
                .{ pipeline.table_path, row.name, row.path, @errorName(err) },
            );
        };
        defer folder.close(io);
        const names: []const []const u8 = namesEndingIn(b.allocator, io, folder, row.extension) catch |err| {
            std.debug.panic(
                "{s}: row '{s}': cannot list the folder {s}: {s}",
                .{ pipeline.table_path, row.name, row.path, @errorName(err) },
            );
        };
        if (names.len == 0) {
            std.debug.panic(
                "{s}: row '{s}': no file of {s} ends in {s}",
                .{ pipeline.table_path, row.name, row.path, row.extension },
            );
        }
        b.dependOnDirectoryContents(b.path(row.path));
        const paths: [][]const u8 = b.allocator.alloc([]const u8, names.len) catch @panic("OOM");
        for (names, paths) |name, *path| {
            path.* = b.fmt("{s}/{s}", .{ row.path, name });
        }
        checkTablePaths(pipeline.table_path, row.name, paths);
        return paths;
    }

    /// Stops the build where one file is asked of a folder row, which `module` alone gives, as several.
    fn panicOnFolder(pipeline: *const AssetPipeline, index: usize) noreturn {
        std.debug.panic(
            "{s}: row '{s}' is a folder: its files are `@import(\"assets\").{s}.files()`, in a program that lists it",
            .{ pipeline.table_path, pipeline.table.folders[index].name, pipeline.table.folders[index].name },
        );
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

    /// The file of the row named `name`: a file row's own, a clip's checked-in one, or a bake, made the first time it
    /// is asked for.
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
            .model => pipeline.bakeModel(pipeline.table.models[place.index]),
            .file => pipeline.owner.path(pipeline.table.files[place.index].path),
            .folder => pipeline.panicOnFolder(place.index),
        };
        pipeline.baked_files.put(pipeline.owner.allocator, name, baked) catch @panic("OOM");
        return baked;
    }

    /// The path of the file row named `name`, from the root of the table's package: for a module that is the file
    /// itself, where `module` gives an app several rows. No other kind of row is one file of the tree, read as it is.
    pub fn filePath(pipeline: *const AssetPipeline, name: []const u8) []const u8 {
        const place: RowPlace = pipeline.rowNamed(name, "a shared module");
        if (place.kind != .file) {
            std.debug.panic("{s}: row '{s}' is not one of its `.files`", .{ pipeline.table_path, name });
        }
        return pipeline.table.files[place.index].path;
    }

    /// The name a row's file takes beside the generated `assets.zig`: the row's name and its kind's extension.
    fn fileNameOf(
        pipeline: *const AssetPipeline,
        name: []const u8,
        place: RowPlace,
    ) []const u8 {
        const file_extension: []const u8 = switch (place.kind) {
            .proxy_mesh => ".zig",
            .take => ".ztake",
            .clip => ".zclip",
            .model => ".glb",
            .file => extension(pipeline.table.files[place.index].path),
            .folder => pipeline.panicOnFolder(place.index),
        };
        return pipeline.owner.fmt("{s}{s}", .{ name, file_extension });
    }

    /// `tools/mesh_bake.zig <mesh> <out.zig> <grid> <texture edge>`: the arguments build.zig's `bakeMesh` gives it,
    /// and the output named for the row, as `bakeMesh` names it for its import - so a row bakes the same bytes.
    fn bakeProxyMesh(pipeline: *AssetPipeline, row: ProxyMeshRow) LazyPath {
        const b: *Build = pipeline.owner;
        const bake: *Run = b.addRunArtifact(pipeline.bakers.mesh_bake);
        bake.addFileArg(b.path(row.mesh));
        const baked: LazyPath = bake.addOutputFileArg(b.fmt("{s}.zig", .{row.name}));
        bake.addArg(b.fmt("{d}", .{row.grid}));
        bake.addArg(b.fmt("{d}", .{row.texture_edge}));
        return baked;
    }

    /// `tools/bake_take.zig <capture> <out.ztake> <options>`, the options the corpus hashes too.
    fn bakeTake(pipeline: *AssetPipeline, row: TakeRow) LazyPath {
        const b: *Build = pipeline.owner;
        const bake: *Run = b.addRunArtifact(pipeline.bakers.take_bake);
        bake.addFileArg(b.path(row.bvh));
        const baked: LazyPath = bake.addOutputFileArg(b.fmt("{s}.ztake", .{row.name}));
        bake.addArg(takeOptions(b, row));
        return baked;
    }

    /// `tools/bake_model.zig <model.glb> <out.glb> <options>`, the options the corpus hashes too.
    fn bakeModel(pipeline: *AssetPipeline, row: ModelRow) LazyPath {
        const b: *Build = pipeline.owner;
        const bake: *Run = b.addRunArtifact(pipeline.bakers.model_bake);
        bake.addFileArg(b.path(row.glb));
        const baked: LazyPath = bake.addOutputFileArg(b.fmt("{s}.glb", .{row.name}));
        bake.addArg(modelOptions(b, row));
        return baked;
    }

    /// `src/robot_bake_clip.zig <capture> <robot> <pose> <out.zclip> <options>`: a fresh bake of a clip row, which only
    /// the corpus asks for - programs and tests read the clip in the tree.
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

    /// The `assets` module of the program `program_name`, which has all its rows inside it: `programModule`.
    pub fn module(
        pipeline: *AssetPipeline,
        program_name: []const u8,
        names: []const []const u8,
    ) *Module {
        return pipeline.programModule(program_name, .{ .embedded = names });
    }

    /// The `assets` module of the program `program_name`, holding its rows: their files copied into one folder, beside
    /// a generated `assets.zig` that declares each by its row's name - a proxy mesh as its `.zig` module, a folder as a
    /// `Folder` embedding all its files, a row that lies beside the page as a `LateAsset`, every other row as an
    /// `Asset` embedding its file. Lazy, as every Zig declaration is: a row the program lists but never reads is made,
    /// and not embedded.
    pub fn programModule(
        pipeline: *AssetPipeline,
        program_name: []const u8,
        rows: ProgramRows,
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
        for (rows.embedded) |name| {
            const place: RowPlace = pipeline.rowNamed(name, program_name);
            if (place.kind == .folder) {
                embedFolder(b, folder, out, name, pipeline.folder_files[place.index]);
                continue;
            }
            const file_name: []const u8 = pipeline.fileNameOf(name, place);
            _ = folder.addCopyFile(pipeline.bakedFile(name), file_name);
            if (place.kind == .proxy_mesh) {
                out.print("pub const {s} = @import(\"{s}\");\n", .{ name, file_name }) catch @panic("OOM");
            } else {
                const declaration: []const u8 = "pub const {s}: Asset = .{{ .embedded = @embedFile(\"{s}\") }};\n";
                out.print(declaration, .{ name, file_name }) catch @panic("OOM");
            }
        }
        if (rows.beside_page.len > 0) {
            const has_them_inside: []const u8 =
                if (rows.is_page_alone) "true" else "!@import(\"builtin\").target.cpu.arch.isWasm()";
            out.print("const has_late_inside: bool = {s};\n", .{has_them_inside}) catch @panic("OOM");
        }
        for (rows.beside_page) |name| {
            const late: BesidePage = pipeline.besidePage(name, program_name);
            _ = folder.addCopyFile(late.file, late.name);
            out.print(
                "pub const {s}: LateAsset = .{{\n" ++
                    "    .name = \"{s}\",\n" ++
                    "    .embedded = if (has_late_inside) @embedFile(\"{s}\") else null,\n" ++
                    "}};\n",
                .{ name, late.name, late.name },
            ) catch @panic("OOM");
        }
        out.writeAll(embedded_asset_source) catch @panic("OOM");
        const root: LazyPath = folder.add("assets.zig", source.written());
        const assets_module: *Module = b.createModule(.{ .root_source_file = root });
        pipeline.modules.put(b.allocator, program_name, assets_module) catch @panic("OOM");
        return assets_module;
    }

    /// A row's file as it lies beside a page.
    pub const BesidePage = struct {
        file: LazyPath,
        /// The name it has there, and the page asks for it by.
        name: []const u8,
    };

    /// The row named `name` of the program `program_name` as a file beside its page. It has to be one file.
    pub fn besidePage(
        pipeline: *AssetPipeline,
        name: []const u8,
        program_name: []const u8,
    ) BesidePage {
        const place: RowPlace = pipeline.rowNamed(name, program_name);
        if (place.kind == .proxy_mesh or place.kind == .folder) {
            std.debug.panic("{s}: '{s}' cannot lie beside the page: a {t} is not one file that a page reads", .{
                program_name,
                name,
                place.kind,
            });
        }
        return .{ .file = pipeline.bakedFile(name), .name = pipeline.fileNameOf(name, place) };
    }

    /// A folder row's files copied into `copies`, in a folder of the row's name, and the row's declaration.
    fn embedFolder(
        b: *Build,
        copies: *WriteFile,
        out: *Writer,
        name: []const u8,
        files: []const []const u8,
    ) void {
        out.print("pub const {s}: Folder = .{{ .embedded = &.{{\n", .{name}) catch @panic("OOM");
        for (files) |path| {
            const copy: []const u8 = b.fmt("{s}/{s}", .{ name, basename(path) });
            _ = copies.addCopyFile(b.path(path), copy);
            out.print("    @embedFile(\"{s}\"),\n", .{copy}) catch @panic("OOM");
        }
        out.writeAll("} };\n") catch @panic("OOM");
    }

    /// The tests' `assets` module: every row but the proxy meshes and the folders (which no test reads), each an
    /// `Asset` that reads its file from the path the build gives - not embedded, as a program's are. Measured Dec 19:
    /// Zig's own x86-64 backend, the quick tests' (Debug), made a 9 MB embedded file cost 59 MB of test binary (LLVM:
    /// 2 MB), and the robot family's binary with every test's files in it came to 1.6 GB, which Windows refused to
    /// start. The paths come from an options module (`addOptionPath`): the build records each file's contents, so a
    /// test binary is rebuilt, and its tests run again, when a file it reads changes.
    pub fn testModule(pipeline: *AssetPipeline) *Module {
        if (pipeline.test_module) |known| {
            return known;
        }
        const b: *Build = pipeline.owner;
        const paths: *Options = b.addOptions();
        var source: Writer.Allocating = .init(b.allocator);
        const out: *Writer = &source.writer;
        out.print(
            "//! The assets of zimr's tests, from {s} - generated by zimr's asset pipeline " ++
                "(src/asset_pipeline.zig); do not edit.\n\nconst paths = @import(\"asset_paths\");\n\n",
            .{pipeline.table_path},
        ) catch @panic("OOM");
        for (pipeline.table.takes) |row| {
            pipeline.addReadAsset(paths, out, row.name);
        }
        for (pipeline.table.clips) |row| {
            pipeline.addReadAsset(paths, out, row.name);
        }
        for (pipeline.table.models) |row| {
            pipeline.addReadAsset(paths, out, row.name);
        }
        for (pipeline.table.files) |row| {
            pipeline.addReadAsset(paths, out, row.name);
        }
        out.writeAll(read_asset_source) catch @panic("OOM");
        const folder: *WriteFile = b.addWriteFiles();
        const root: LazyPath = folder.add("assets.zig", source.written());
        const assets_module: *Module = b.createModule(.{ .root_source_file = root });
        assets_module.addImport("asset_paths", paths.createModule());
        pipeline.test_module = assets_module;
        return assets_module;
    }

    /// One row of the tests' module: its file's path among `paths`, and its `Asset`, with the cache it reads into.
    fn addReadAsset(
        pipeline: *AssetPipeline,
        paths: *Options,
        out: *Writer,
        name: []const u8,
    ) void {
        paths.addOptionPath(name, pipeline.bakedFile(name));
        out.print(
            "var {s}_bytes: ?[]const u8 = null;\n" ++
                "pub const {s}: Asset = .{{ .name = \"{s}\", .path = paths.{s}, .cache = &{s}_bytes }};\n",
            .{ name, name, name, name, name },
        ) catch @panic("OOM");
    }

    /// The corpus beside the table: `assets/asset_corpus.txt` for `assets/assets.zon`.
    pub fn corpusPath(pipeline: *const AssetPipeline) []const u8 {
        const table_folder: []const u8 = dirname(pipeline.table_path) orelse ".";
        return pipeline.owner.fmt("{s}/asset_corpus.txt", .{table_folder});
    }

    pub const CorpusMode = enum { check, refresh };

    /// `tools/asset_corpus.zig` over every row a baker makes, from the root of the table's package: `check` holds each
    /// bake to the corpus beside the table, `refresh` pins this build's in it. A file row has no baker, so nothing of
    /// it can drift, and it has no line. Each row is a run of arguments the tool reads in order -
    /// `row=<name> kind=<kind> store=<store> options=<text> input=<file>... baked=<file>`.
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
        for (pipeline.table.models) |row| {
            pipeline.addCorpusRow(run, row.name, .model, modelOptions(b, row), &.{row.glb});
        }
        // Every path the table names, its own with them, as the table spells it: the corpus lists each file beside the
        // table that none of them names (the plan's 3.3).
        run.addArg(b.fmt("named={s}", .{pipeline.table_path}));
        for (pipeline.table.proxy_meshes) |row| {
            run.addArg(b.fmt("named={s}", .{row.mesh}));
        }
        for (pipeline.table.takes) |row| {
            run.addArg(b.fmt("named={s}", .{row.bvh}));
        }
        for (pipeline.table.clips) |row| {
            for ([_][]const u8{ row.bvh, row.robot, row.pose, row.tree }) |path| {
                run.addArg(b.fmt("named={s}", .{path}));
            }
        }
        for (pipeline.table.models) |row| {
            run.addArg(b.fmt("named={s}", .{row.glb}));
        }
        for (pipeline.table.files) |row| {
            run.addArg(b.fmt("named={s}", .{row.path}));
        }
        for (pipeline.folder_files) |files| {
            for (files) |path| {
                run.addArg(b.fmt("named={s}", .{path}));
            }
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

test "isTablePath: lowercase parts joined by single slashes, none of them `..`" {
    try expect(isTablePath("assets/mocap/lafan1/fallandgetup2_subject2.bvh"));
    try expect(isTablePath("src/tests/fixtures/robot/go1/go1.xml"));
    try expect(isTablePath("assets/baked/geno_dance-mirrored.v2.zclip"));
    try expect(!isTablePath(""));
    try expect(!isTablePath("assets/characters/geno/Geno.fbx"));
    try expect(!isTablePath("assets/lafan1/fallAndGetUp2_subject2.bvh"));
    try expect(!isTablePath("assets//geno.fbx"));
    try expect(!isTablePath("/assets/geno.fbx"));
    try expect(!isTablePath("assets/geno.fbx/"));
    try expect(!isTablePath("assets\\geno.fbx"));
    try expect(!isTablePath("assets/../secret.bvh"));
    try expect(!isTablePath("assets/my take.bvh"));
}

test "namesEndingIn: a folder's own files of one extension, sorted" {
    var tmp: std.testing.TmpDir = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const io: Io = std.testing.io;
    try tmp.dir.createDirPath(io, "inner.jpg");
    const paths = [_][]const u8{
        "cat-10.jpg",
        "README.md",
        "cat-02.jpg",
        "cat-01.jpg",
        "cat-03.png",
        "inner.jpg/cat-04.jpg",
    };
    for (paths) |path| {
        try tmp.dir.writeFile(io, .{ .sub_path = path, .data = "" });
    }
    const names: []const []const u8 = try namesEndingIn(arena_state.allocator(), io, tmp.dir, ".jpg");
    const expected = [_][]const u8{ "cat-01.jpg", "cat-02.jpg", "cat-10.jpg" };
    try expectEqual(expected.len, names.len);
    for (expected, names) |wanted, name| {
        try expectEqualStrings(wanted, name);
    }
}
