//! tools/buildaux.zig - build-time helper CLI for zimr's build graph.
//!
//! The Zig 0.16->0.17 build-system rework (configurer/maker split, devlog
//! 2026-05-26) removed user `makeFn` closures: the maker is a separate
//! release-mode process, so a closure from the configurer can't run there.
//! The custom build steps that used to live in build.zig as `Step` subclasses
//! therefore moved here as subcommands, invoked from the build graph via
//! `addRunArtifact`.  See src/notes/zig17_migration.md.
//!
//! Subcommands (bodies are faithful ports of the old build.zig make fns and, for
//! publish-pages, of the old release.bat / release.sh):
//!   dist-copy                                         mirror zig-out/web -> prebuilt/ (minus docs/)
//!   check-wgsl-clean  <file>                          non-empty, no __unresolved_, no // ERROR:
//!   publish-pages     <remote>                        force-push prebuilt/ as the orphan `pages` branch
//!   publish-patch     [--from <dir>] <remote> <p>...  overlay only <p>... from <dir> onto live `pages`

const std = @import("std");
const Io = std.Io;
const ArenaAllocator = std.heap.ArenaAllocator;
const ArrayList = std.ArrayList;
const trim = std.mem.trim;
const cli = @import("cli");
const Allocator = std.mem.Allocator;
const File = Io.File;
const allocPrint = std.fmt.allocPrint;
const indexOf = std.mem.indexOf;
const startsWith = std.mem.startsWith;
const eql = std.mem.eql;
const splitScalar = std.mem.splitScalar;
const testing_allocator = std.testing.allocator;

/// The subcommands, spelled as typed. std's cli has no subcommands, so the command is the first positional - an
/// enum, so a misspelt one is refused with the usage - followed by its target and (for publish-patch) paths.
const Command = enum { @"dist-copy", @"check-wgsl-clean", @"publish-pages", @"publish-patch" };

/// The command line (std's cli, `src/command_line.zig`).
const AuxArgs = struct {
    @"--from": []const u8 = "zig-out/web",
    command: Command,
    target: ?[]const u8 = null,
    paths: []const []const u8 = &.{},
};

const aux_cli: cli.Config(AuxArgs) = .{
    .prog = "buildaux",
    .description = "Build-time helpers the build graph runs as commands - a build.zig step can no longer run code " ++
        "of its own (the 0.17 configurer/maker split).",
    .args = .{
        .@"--from" = .{ .description = "source directory for publish-patch (default: zig-out/web)" },
        .command = .{
            .description = "what to do: check-wgsl-clean takes a file, publish-pages a remote, " ++
                "publish-patch a remote and one or more relative paths",
        },
        .target = .{ .description = "the file check-wgsl-clean checks, or the remote publish-* pushes to" },
        .paths = .{ .description = "relative file or folder paths under --from to overlay onto `pages`" },
    },
};

/// A command line the parser accepted but the command cannot use - `check-wgsl-clean` with no file, `dist-copy`
/// with one: say which, print the generated usage, exit 1 - the parser's own convention for a bad command line.
fn usageError(io: Io, message: []const u8) noreturn {
    var buf: [1024]u8 = undefined;
    var stderr: Io.File.Writer = Io.File.stderr().writerStreaming(io, &buf);
    // A report that cannot be written has nowhere left to go: exit 1 either way - it IS a bad command line.
    stderr.interface.print("buildaux: {s}\n\n", .{message}) catch std.process.exit(1);
    cli.printUsage(&stderr.interface, AuxArgs, aux_cli, "buildaux") catch std.process.exit(1);
    stderr.interface.flush() catch std.process.exit(1);
    std.process.exit(1);
}

/// `path`'s first segment is `dir`, with either separator (the walker yields `\` on Windows).
fn firstSegmentIs(path: []const u8, dir: []const u8) bool {
    if (!startsWith(u8, path, dir)) {
        return false;
    }
    if (path.len == dir.len) {
        return true;
    }
    const c: u8 = path[dir.len];
    return c == '/' or c == '\\';
}

fn distCopy(io: Io, gpa: Allocator) !void {
    const cwd: Io.Dir = .cwd();
    try cwd.deleteTree(io, "prebuilt");

    var src_dir: Io.Dir = try cwd.openDir(io, "zig-out/web", .{ .iterate = true });
    defer src_dir.close(io);

    var walker: Io.Dir.Walker = try src_dir.walk(gpa);
    defer walker.deinit(io);
    while (try walker.next(io)) |entry| {
        if (entry.kind != .file) {
            continue;
        }
        // The autodoc bundle (`zig build docs`) is local-only: its sources.tar tops GitHub's
        // 100 MB per-file limit, so the pages push is rejected if it ships.
        if (firstSegmentIs(entry.path, "docs")) {
            continue;
        }
        const dst: []u8 = try std.fs.path.join(gpa, &.{ "prebuilt", entry.path });
        defer gpa.free(dst);
        try entry.dir.copyFile(entry.basename, cwd, dst, io, .{ .make_path = true });
    }

    // GitHub Pages runs Jekyll unless the site root holds `.nojekyll`, and Jekyll silently
    // drops every file or directory whose name starts with `_` or `.`.
    try cwd.writeFile(io, .{ .sub_path = "prebuilt/.nojekyll", .data = "" });
}

fn die(
    io: Io,
    comptime fmt: []const u8,
    args: anytype,
) noreturn {
    var buf: [1024]u8 = undefined;
    var w: Io.File.Writer = Io.File.stderr().writerStreaming(io, &buf);
    w.interface.print(fmt, args) catch {}; // lint:off catch-suppression: stderr write, best-effort
    w.interface.flush() catch {}; // lint:off catch-suppression: stderr flush, best-effort
    std.process.exit(1);
}

fn checkWgslClean(
    io: Io,
    gpa: Allocator,
    path: []const u8,
) !void {
    const cwd: Io.Dir = .cwd();
    const bytes: []const u8 = try cwd.readFileAlloc(io, path, gpa, .unlimited);
    defer gpa.free(bytes);
    if (bytes.len == 0) {
        die(io, "fixture WGSL empty: {s}\n", .{path});
    }
    if (indexOf(u8, bytes, "__unresolved_") != null) {
        die(io, "fixture WGSL contains '__unresolved_' placeholder: {s}\n", .{path});
    }
    if (indexOf(u8, bytes, "// ERROR:") != null) {
        die(io, "fixture WGSL contains '// ERROR:' marker: {s}\n", .{path});
    }
}

/// Runs `argv` (a git command), returning its trimmed stdout. On a non-zero exit it relays git's
/// stderr and fails with `error.PublishFailed`, so `publishPages`' deferred cleanup still runs.
fn runGit(
    io: Io,
    arena: Allocator,
    env: ?*const std.process.Environ.Map,
    argv: []const []const u8,
) ![]const u8 {
    const result: std.process.RunResult = try std.process.run(arena, io, .{ .argv = argv, .environ_map = env });
    const git_succeeded: bool = result.term.eql(.success);
    if (!git_succeeded) {
        try File.stderr().writeStreamingAll(io, result.stderr);
        const failure_message: []u8 = try allocPrint(arena, "publish-pages: `git {s}` failed\n", .{argv[1]});
        try File.stderr().writeStreamingAll(io, failure_message);
        return error.PublishFailed;
    }
    return trim(u8, result.stdout, " \t\r\n");
}

/// A full git object id: 40 hex digits (SHA-1) or 64 (SHA-256).
fn isObjectId(text: []const u8) bool {
    const length_fits: bool = text.len == 40 or text.len == 64;
    if (!length_fits) {
        return false;
    }
    for (text) |char| {
        if (!std.ascii.isHex(char)) {
            return false;
        }
    }
    return true;
}

/// Deletes `path`, treating "already gone" as success.
fn deleteIfPresent(io: Io, dir: Io.Dir, path: []const u8) !void {
    dir.deleteFile(io, path) catch |err| switch (err) {
        error.FileNotFound => {},
        else => return err,
    };
}

fn publishPages(
    io: Io,
    gpa: Allocator,
    parent_env: *const std.process.Environ.Map,
    remote: []const u8,
) !void {
    var arena_state: ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    const cwd: Io.Dir = .cwd();

    _ = try runGit(io, arena, null, &.{ "git", "rev-parse", "--is-inside-work-tree" });
    // `dist-copy` writes the marker last, so its presence means the mirror finished.
    const mirror_finished: bool = if (cwd.access(io, "prebuilt/.nojekyll", .{})) |_| true else |_| false;
    if (!mirror_finished) {
        try File.stderr().writeStreamingAll(io, "publish-pages: prebuilt/ is incomplete - run `zig build dist`\n");
        return error.PublishFailed;
    }

    const announcement: []u8 = try allocPrint(
        arena,
        "\nPublishing prebuilt/ to `{s}` as the orphan `pages` branch...\n",
        .{remote},
    );
    try File.stdout().writeStreamingAll(io, announcement);

    // A throwaway index, so neither the working tree nor the real index is ever touched. It lives
    // in this checkout's own git dir (per worktree), not at a fixed temp name two runs could share.
    const index_path: []const u8 = try runGit(io, arena, null, &.{
        "git",
        "rev-parse",
        "--path-format=absolute",
        "--git-path",
        "zimr-pages.index",
    });
    try deleteIfPresent(io, cwd, index_path);
    defer deleteIfPresent(io, cwd, index_path) catch {}; // lint:off catch-suppression: cleanup, next run redoes it
    var env: std.process.Environ.Map = try parent_env.clone(arena);
    try env.put("GIT_INDEX_FILE", index_path);

    // Force past .gitignore - prebuilt/ is ignored on purpose.
    _ = try runGit(io, arena, &env, &.{ "git", "add", "-f", "-A", "--", "prebuilt" });
    // Write the staged tree, then take just its prebuilt/ subtree, so the CONTENTS (index.html,
    // wasm, ...) sit at the branch root rather than under a prebuilt/ subdir.
    const full_tree: []const u8 = try runGit(io, arena, &env, &.{ "git", "write-tree" });
    const subtree_spec: []u8 = try allocPrint(arena, "{s}:prebuilt", .{full_tree});
    const pages_tree: []const u8 = try runGit(io, arena, null, &.{ "git", "rev-parse", subtree_spec });
    // No `-p` parent: a root commit, so the branch is rewritten from scratch each run and never
    // accumulates history - the gallery costs one copy on the remote.
    const pages_commit: []const u8 = try runGit(io, arena, null, &.{
        "git",
        "commit-tree",
        pages_tree,
        "-m",
        "Update pages gallery",
    });
    // An empty source makes `:refs/heads/pages` a DELETE refspec - release.bat could take the site
    // down that way when commit-tree failed unnoticed. Push nothing but a real object id.
    const commit_is_object_id: bool = isObjectId(pages_commit);
    if (!commit_is_object_id) {
        const failure_message: []u8 = try allocPrint(
            arena,
            "publish-pages: commit-tree returned '{s}', not an object id\n",
            .{pages_commit},
        );
        try File.stderr().writeStreamingAll(io, failure_message);
        return error.PublishFailed;
    }

    // Inherited stdio (spawn's default), so git's progress and any credential prompt reach the terminal.
    const refspec: []u8 = try allocPrint(arena, "{s}:refs/heads/pages", .{pages_commit});
    var push: std.process.Child = try std.process.spawn(io, .{
        .argv = &.{ "git", "push", remote, refspec, "--force" },
    });
    const push_term: std.process.Child.Term = try push.wait(io);
    const push_succeeded: bool = push_term.eql(.success);
    if (!push_succeeded) {
        const failure_message: []u8 = try allocPrint(
            arena,
            "\npages push failed.  Retry:\n    git push {s} {s} --force\n",
            .{ remote, refspec },
        );
        try File.stderr().writeStreamingAll(io, failure_message);
        return error.PublishFailed;
    }

    try File.stdout().writeStreamingAll(
        io,
        "\nRelease complete.  pages branch updated (main untouched).\n" ++
            "Live gallery: https://simonclavet.github.io/zimr/\n",
    );
}

/// Normalizes a relative path for `publish-patch`: replaces backslashes with forward slashes, trims leading `./`
/// and trailing `/`, and rejects empty, absolute, `..`, or local-only `docs/` paths.
fn normalizePatchPath(gpa: Allocator, raw: []const u8) !?[]u8 {
    var trimmed: []const u8 = trim(u8, raw, " \t\r\n");
    if (trimmed.len == 0) {
        return null;
    }
    if (trimmed[0] == '/' or trimmed[0] == '\\' or (trimmed.len >= 2 and trimmed[1] == ':')) {
        return null;
    }
    while (startsWith(u8, trimmed, "./") or startsWith(u8, trimmed, ".\\")) {
        trimmed = trimmed[2..];
    }
    trimmed = std.mem.trimEnd(u8, trimmed, "/\\");
    if (trimmed.len == 0) {
        return null;
    }
    const normalized: []u8 = try gpa.dupe(u8, trimmed);
    for (normalized) |*ch| {
        if (ch.* == '\\') {
            ch.* = '/';
        }
    }
    if (firstSegmentIs(normalized, "docs")) {
        gpa.free(normalized);
        return null;
    }
    var seg_it = splitScalar(u8, normalized, '/');
    while (seg_it.next()) |seg| {
        if (seg.len == 0 or eql(u8, seg, ".") or eql(u8, seg, "..")) {
            gpa.free(normalized);
            return null;
        }
    }
    return normalized;
}

/// Runs `git` (optionally in `repo_dir` via `-C`), returning trimmed stdout or failing with `error.PublishFailed`.
fn runGitIn(
    io: Io,
    arena: Allocator,
    env: ?*const std.process.Environ.Map,
    repo_dir: ?[]const u8,
    git_args: []const []const u8,
) ![]const u8 {
    var argv: ArrayList([]const u8) = .empty;
    try argv.append(arena, "git");
    if (repo_dir) |dir| {
        try argv.append(arena, "-C");
        try argv.append(arena, dir);
    }
    try argv.appendSlice(arena, git_args);
    const result: std.process.RunResult = try std.process.run(arena, io, .{
        .argv = argv.items,
        .environ_map = env,
    });
    if (!result.term.eql(.success)) {
        try File.stderr().writeStreamingAll(io, result.stderr);
        const cmd_name: []const u8 = if (git_args.len > 0) git_args[0] else "";
        const failure_message: []u8 = try allocPrint(arena, "publish-patch: `git {s}` failed\n", .{cmd_name});
        try File.stderr().writeStreamingAll(io, failure_message);
        return error.PublishFailed;
    }
    return trim(u8, result.stdout, " \t\r\n");
}

const PatchFile = struct {
    disk_path: []const u8,
    git_path: []const u8,
};

/// Overlays only `raw_paths` (files or directories) from `source_root` onto `<remote>`'s live `pages` branch and
/// pushes a new parentless root commit with `--force-with-lease`. Never checks out `pages`, never touches the real
/// index or `main`, and leaves every untouched file on `pages` bit-for-bit intact.
fn publishPatchInRepo(
    io: Io,
    gpa: Allocator,
    parent_env: *const std.process.Environ.Map,
    repo_dir: ?[]const u8,
    remote: []const u8,
    source_root: []const u8,
    raw_paths: []const []const u8,
    quiet: bool,
) !void {
    var arena_state: ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    const cwd: Io.Dir = .cwd();

    if (raw_paths.len == 0) {
        try File.stderr().writeStreamingAll(io, "publish-patch: pass at least one relative path under --from\n");
        return error.PublishFailed;
    }

    var src_dir: Io.Dir = cwd.openDir(io, source_root, .{ .iterate = true }) catch {
        const msg: []u8 = try allocPrint(arena, "publish-patch: source folder '{s}' not found\n", .{source_root});
        try File.stderr().writeStreamingAll(io, msg);
        return error.PublishFailed;
    };
    defer src_dir.close(io);

    var clear_dirs: ArrayList([]const u8) = .empty;
    var staged_files: ArrayList(PatchFile) = .empty;
    var label_paths: ArrayList([]const u8) = .empty;

    for (raw_paths) |raw| {
        const rel: []const u8 = (try normalizePatchPath(arena, raw)) orelse {
            const msg: []u8 = try allocPrint(arena, "publish-patch: invalid path '{s}'\n", .{raw});
            try File.stderr().writeStreamingAll(io, msg);
            return error.PublishFailed;
        };
        try label_paths.append(arena, rel);
        const stat: Io.Dir.Stat = src_dir.statFile(io, rel, .{}) catch {
            const msg: []u8 = try allocPrint(
                arena,
                "publish-patch: '{s}/{s}' does not exist - build it first\n",
                .{ source_root, rel },
            );
            try File.stderr().writeStreamingAll(io, msg);
            return error.PublishFailed;
        };
        if (stat.kind == .directory) {
            try clear_dirs.append(arena, rel);
            var sub_dir: Io.Dir = try src_dir.openDir(io, rel, .{ .iterate = true });
            defer sub_dir.close(io);
            var walker: Io.Dir.Walker = try sub_dir.walk(arena);
            defer walker.deinit(io);
            var dir_file_count: usize = 0;
            while (try walker.next(io)) |entry| {
                if (entry.kind != .file) {
                    continue;
                }
                const entry_rel: []u8 = try arena.dupe(u8, entry.path);
                for (entry_rel) |*ch| {
                    if (ch.* == '\\') {
                        ch.* = '/';
                    }
                }
                const git_path: []u8 = try allocPrint(arena, "{s}/{s}", .{ rel, entry_rel });
                const disk_path: []u8 = try std.fs.path.join(arena, &.{ source_root, rel, entry.path });
                try staged_files.append(arena, .{ .disk_path = disk_path, .git_path = git_path });
                dir_file_count += 1;
            }
            if (dir_file_count == 0) {
                const msg: []u8 = try allocPrint(
                    arena,
                    "publish-patch: '{s}/{s}' has no files\n",
                    .{ source_root, rel },
                );
                try File.stderr().writeStreamingAll(io, msg);
                return error.PublishFailed;
            }
        } else if (stat.kind == .file) {
            const disk_path: []u8 = try std.fs.path.join(arena, &.{ source_root, rel });
            try staged_files.append(arena, .{ .disk_path = disk_path, .git_path = rel });
        } else {
            const msg: []u8 = try allocPrint(
                arena,
                "publish-patch: '{s}/{s}' is not a file or folder\n",
                .{ source_root, rel },
            );
            try File.stderr().writeStreamingAll(io, msg);
            return error.PublishFailed;
        }
    }

    _ = try runGitIn(io, arena, parent_env, repo_dir, &.{ "rev-parse", "--is-inside-work-tree" });
    if (!quiet) {
        const msg: []u8 = try allocPrint(
            arena,
            "\nPatching {d} file(s) from `{s}` onto `{s}`'s `pages` branch...\n",
            .{ staged_files.items.len, source_root, remote },
        );
        try File.stdout().writeStreamingAll(io, msg);
    }

    _ = try runGitIn(io, arena, parent_env, repo_dir, &.{ "fetch", "--no-tags", "--depth=1", remote, "pages" });
    const old_pages_oid: []const u8 = try runGitIn(io, arena, parent_env, repo_dir, &.{ "rev-parse", "FETCH_HEAD" });
    if (!isObjectId(old_pages_oid)) {
        const msg: []u8 = try allocPrint(arena, "publish-patch: unexpected FETCH_HEAD '{s}'\n", .{old_pages_oid});
        try File.stderr().writeStreamingAll(io, msg);
        return error.PublishFailed;
    }

    const index_path: []const u8 = try runGitIn(io, arena, parent_env, repo_dir, &.{
        "rev-parse",
        "--path-format=absolute",
        "--git-path",
        "zimr-pages-patch.index",
    });
    try deleteIfPresent(io, cwd, index_path);
    defer deleteIfPresent(io, cwd, index_path) catch {}; // lint:off catch-suppression: cleanup, next run redoes it
    var env: std.process.Environ.Map = try parent_env.clone(arena);
    try env.put("GIT_INDEX_FILE", index_path);

    _ = try runGitIn(io, arena, &env, repo_dir, &.{ "read-tree", old_pages_oid });

    for (clear_dirs.items) |dir_rel| {
        _ = try runGitIn(io, arena, &env, repo_dir, &.{ "rm", "--cached", "-r", "--ignore-unmatch", "--", dir_rel });
    }
    for (staged_files.items) |item| {
        const blob_oid: []const u8 = try runGitIn(io, arena, &env, repo_dir, &.{
            "hash-object",
            "-w",
            "--",
            item.disk_path,
        });
        if (!isObjectId(blob_oid)) {
            const msg: []u8 = try allocPrint(arena, "publish-patch: hash-object failed for '{s}'\n", .{item.disk_path});
            try File.stderr().writeStreamingAll(io, msg);
            return error.PublishFailed;
        }
        _ = try runGitIn(io, arena, &env, repo_dir, &.{
            "update-index",
            "--add",
            "--cacheinfo",
            "100644",
            blob_oid,
            item.git_path,
        });
    }

    const pages_tree: []const u8 = try runGitIn(io, arena, &env, repo_dir, &.{"write-tree"});
    const joined_labels: []u8 = try std.mem.join(arena, ", ", label_paths.items);
    const commit_msg: []u8 = try allocPrint(arena, "Patch pages: {s}", .{joined_labels});
    const pages_commit: []const u8 = try runGitIn(io, arena, parent_env, repo_dir, &.{
        "commit-tree",
        pages_tree,
        "-m",
        commit_msg,
    });
    if (!isObjectId(pages_commit)) {
        const msg: []u8 = try allocPrint(arena, "publish-patch: commit-tree returned '{s}'\n", .{pages_commit});
        try File.stderr().writeStreamingAll(io, msg);
        return error.PublishFailed;
    }

    const refspec: []u8 = try allocPrint(arena, "{s}:refs/heads/pages", .{pages_commit});
    const lease: []u8 = try allocPrint(arena, "--force-with-lease=refs/heads/pages:{s}", .{old_pages_oid});
    if (quiet) {
        _ = try runGitIn(io, arena, parent_env, repo_dir, &.{ "push", remote, refspec, lease });
        return;
    }

    var push_argv: ArrayList([]const u8) = .empty;
    try push_argv.append(arena, "git");
    if (repo_dir) |dir| {
        try push_argv.append(arena, "-C");
        try push_argv.append(arena, dir);
    }
    try push_argv.appendSlice(arena, &.{ "push", remote, refspec, lease });
    var push: std.process.Child = try std.process.spawn(io, .{
        .argv = push_argv.items,
        .environ_map = parent_env,
    });
    const push_term: std.process.Child.Term = try push.wait(io);
    if (!push_term.eql(.success)) {
        const msg: []u8 = try allocPrint(
            arena,
            "\npages patch push failed.  Retry:\n    git push {s} {s} {s}\n",
            .{ remote, refspec, lease },
        );
        try File.stderr().writeStreamingAll(io, msg);
        return error.PublishFailed;
    }

    const done_msg: []u8 = try allocPrint(
        arena,
        "\nPatch complete ({s}).  pages branch updated (main and other files untouched).\n" ++
            "Live gallery: https://simonclavet.github.io/zimr/\n",
        .{joined_labels},
    );
    try File.stdout().writeStreamingAll(io, done_msg);
}

pub fn main(init: std.process.Init) !void {
    const gpa: Allocator = init.gpa;
    const io: Io = init.io;

    const args: AuxArgs = cli.args(&init, AuxArgs, aux_cli);
    switch (args.command) {
        .@"dist-copy" => {
            if (args.target != null or args.paths.len != 0) {
                usageError(io, "dist-copy takes no argument");
            }
            try distCopy(io, gpa);
        },
        .@"check-wgsl-clean" => {
            if (args.paths.len != 0) {
                usageError(io, "check-wgsl-clean takes one file");
            }
            const file: []const u8 = args.target orelse usageError(io, "check-wgsl-clean needs the file to check");
            try checkWgslClean(io, gpa, file);
        },
        .@"publish-pages" => {
            if (args.paths.len != 0) {
                usageError(io, "publish-pages takes only the remote");
            }
            const remote: []const u8 = args.target orelse usageError(io, "publish-pages needs the remote to push to");
            publishPages(io, gpa, init.environ_map, remote) catch |err| switch (err) {
                // Already explained on stderr; exit without an error-return trace.
                error.PublishFailed => std.process.exit(1),
                else => return err,
            };
        },
        .@"publish-patch" => {
            const remote: []const u8 = args.target orelse usageError(io, "publish-patch needs the remote to push to");
            if (args.paths.len == 0) {
                usageError(io, "publish-patch needs one or more relative paths under --from");
            }
            publishPatchInRepo(
                io,
                gpa,
                init.environ_map,
                null,
                remote,
                args.@"--from",
                args.paths,
                false,
            ) catch |err| switch (err) {
                error.PublishFailed => std.process.exit(1),
                else => return err,
            };
        },
    }
}

// ---- dist-copy: mirror zig-out/web -> prebuilt/ (port of distCopyMake) ----
// Pure-Zig recursive copy; wipes prebuilt/ first so removed files don't linger, skips
// the local-only docs/ subtree, then drops a `.nojekyll` marker at the root for GitHub Pages.

// ---- check-wgsl-clean (port of FixtureWgslCheck) ----
// Same gates spv2wgsl --strict enforces: non-empty, no unresolved refs, no
// error markers.

// ---- publish-pages (port of release.bat / release.sh) ----
// Stages prebuilt/ into a throwaway index, commits its subtree as a parentless commit and
// force-pushes that to <remote>'s `pages` branch; the working tree, the real index and main are
// never touched. Driven by `zig build publish -Dmode=release`, which passes `origin`; the remote
// is an argument so the plumbing can be exercised against a local bare repo.

// ---- publish-patch ----
// Shallow-fetches `<remote>`'s `pages` branch into a throwaway index, overlays only the named
// files or folders from `--from` (default `zig-out/web`), and pushes a parentless commit with
// `--force-with-lease`. Lets any machine update a single script, doc page, or example in seconds
// without rebuilding all 347 examples or duplicating the site on disk.

const expect = std.testing.expect;
const expectEqualStrings = std.testing.expectEqualStrings;

test "buildaux: normalizePatchPath cleans slashes and rejects unsafe or local-only paths" {
    const gpa: Allocator = testing_allocator;
    const p1: []u8 = (try normalizePatchPath(gpa, "./demo_loader.js")).?;
    defer gpa.free(p1);
    try expectEqualStrings("demo_loader.js", p1);

    const p2: []u8 = (try normalizePatchPath(gpa, "cubyz\\")).?;
    defer gpa.free(p2);
    try expectEqualStrings("cubyz", p2);

    const p3: []u8 = (try normalizePatchPath(gpa, "shots\\helmet_sw.png")).?;
    defer gpa.free(p3);
    try expectEqualStrings("shots/helmet_sw.png", p3);

    try expect((try normalizePatchPath(gpa, "")) == null);
    try expect((try normalizePatchPath(gpa, "/etc/passwd")) == null);
    try expect((try normalizePatchPath(gpa, "../secret")) == null);
    try expect((try normalizePatchPath(gpa, "cubyz/../foo")) == null);
    try expect((try normalizePatchPath(gpa, "docs")) == null);
    try expect((try normalizePatchPath(gpa, "docs/sources.tar")) == null);
}

test "buildaux: publishPatch updates only named files and folders on a remote pages branch" {
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    const io: Io = std.testing.io;
    var env: std.process.Environ.Map = try std.testing.environ.createMap(arena);
    defer env.deinit();

    var tmp: std.testing.TmpDir = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root: []u8 = try tmp.dir.realPathFileAlloc(io, ".", arena);
    const bare: []u8 = try std.fs.path.join(arena, &.{ root, "bare.git" });
    const work: []u8 = try std.fs.path.join(arena, &.{ root, "work" });
    const web: []u8 = try std.fs.path.join(arena, &.{ root, "web" });
    try tmp.dir.createDirPath(io, "bare.git");
    try tmp.dir.createDirPath(io, "work");
    try tmp.dir.createDirPath(io, "web/cubyz");

    _ = try runGitIn(io, arena, &env, bare, &.{ "init", "--bare" });
    _ = try runGitIn(io, arena, &env, work, &.{"init"});
    _ = try runGitIn(io, arena, &env, work, &.{ "config", "user.name", "zimr-test" });
    _ = try runGitIn(io, arena, &env, work, &.{ "config", "user.email", "test@zimr.invalid" });
    _ = try runGitIn(io, arena, &env, work, &.{ "remote", "add", "origin", bare });

    // Seed an initial `pages` branch on the bare remote.
    try tmp.dir.writeFile(io, .{ .sub_path = "work/.nojekyll", .data = "" });
    try tmp.dir.writeFile(io, .{ .sub_path = "work/demo_loader.js", .data = "old-loader" });
    try tmp.dir.writeFile(io, .{ .sub_path = "work/keep.html", .data = "keep-me" });
    try tmp.dir.createDirPath(io, "work/cubyz");
    try tmp.dir.writeFile(io, .{ .sub_path = "work/cubyz/app.wasm", .data = "old-wasm" });
    try tmp.dir.writeFile(io, .{ .sub_path = "work/cubyz/stale.txt", .data = "delete-me" });
    _ = try runGitIn(io, arena, &env, work, &.{ "add", "-A" });
    const seed_tree: []const u8 = try runGitIn(io, arena, &env, work, &.{"write-tree"});
    const seed_commit: []const u8 = try runGitIn(io, arena, &env, work, &.{ "commit-tree", seed_tree, "-m", "seed" });
    const seed_ref: []u8 = try allocPrint(arena, "{s}:refs/heads/pages", .{seed_commit});
    _ = try runGitIn(io, arena, &env, work, &.{ "push", "origin", seed_ref });

    // Prepare new built outputs for only `demo_loader.js` and `cubyz/`.
    try tmp.dir.writeFile(io, .{ .sub_path = "web/demo_loader.js", .data = "new-loader-128" });
    try tmp.dir.writeFile(io, .{ .sub_path = "web/cubyz/app.wasm", .data = "new-wasm" });
    try tmp.dir.writeFile(io, .{ .sub_path = "web/cubyz/fresh.txt", .data = "added" });
    try tmp.dir.writeFile(io, .{ .sub_path = "web/unrequested.html", .data = "must-not-ship" });

    const patch_paths = [_][]const u8{ "demo_loader.js", "cubyz/" };
    try publishPatchInRepo(io, testing_allocator, &env, work, "origin", web, &patch_paths, true);

    // Parentless single-commit branch, updated files replaced, stale dir file gone, untouched files kept.
    try expectEqualStrings("1", try runGitIn(io, arena, &env, bare, &.{ "rev-list", "--count", "pages" }));
    try expectEqualStrings("new-loader-128", try runGitIn(io, arena, &env, bare, &.{ "show", "pages:demo_loader.js" }));
    try expectEqualStrings("keep-me", try runGitIn(io, arena, &env, bare, &.{ "show", "pages:keep.html" }));
    try expectEqualStrings("new-wasm", try runGitIn(io, arena, &env, bare, &.{ "show", "pages:cubyz/app.wasm" }));
    try expectEqualStrings("added", try runGitIn(io, arena, &env, bare, &.{ "show", "pages:cubyz/fresh.txt" }));
    const tree_list: []const u8 = try runGitIn(io, arena, &env, bare, &.{ "ls-tree", "-r", "--name-only", "pages" });
    try expect(indexOf(u8, tree_list, "stale.txt") == null);
    try expect(indexOf(u8, tree_list, "unrequested.html") == null);
    try expect(indexOf(u8, tree_list, ".nojekyll") != null);
}
