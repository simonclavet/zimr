//! lint:alias shader_codegen
//! src/shader_codegen.zig - public build-time API for zimr.
//!
//! `ShaderPipeline`: Zig shader source -> SPIR-V -> WGSL, with the
//! typed-shader codegen (`src/notes/typesafe_zig_shaders.md`) in front.
//! zimr's own `build.zig` imports this file directly
//! (`@import("src/shader_codegen.zig")`) and constructs ONE pipeline,
//! whose pure-Zig tool (`spv2wgsl`) is an artifact of that build.
//!
//! The pipeline resolves its own sources (`src/zimrmath.zig`,
//! `tools/gen_shader_externs.zig`, ...) against the builder it was made
//! with, so it only works as the instance zimr's build constructed. A
//! project that depends on zimr therefore does not construct one: it
//! uses `zimr.Project` (in zimr's build.zig), whose `App.shaders` runs
//! the project's shaders through zimr's instance. Works on every host
//! zimr builds on.
//!
//! See the file-level docstring of `tools/gen_shader_externs.zig`
//! for how the bootstrap-per-shader Phase 2 codegen weaves into
//! every `ShaderPipeline.addShader` call.

const std = @import("std");
const ArrayList = std.ArrayList;
const endsWith = std.mem.endsWith;
const Allocator = std.mem.Allocator;
const eql = std.mem.eql;
const indexOfPos = std.mem.indexOfPos;
const indexOfScalarPos = std.mem.indexOfScalarPos;
const Io = std.Io;

// Local aliases for the std.Build types this file works with so the
// type annotations at every `const x: T = b.addX(...)` site stay
// short.  Without these, rule 2 (untyped-local) on every build-helper
// line would push the type names ~40 chars right of where they
// belong and double the line wrap rate.
const Build = std.Build;
const Module = std.Build.Module;
const Run = std.Build.Step.Run;
const Compile = std.Build.Step.Compile;
const WriteFile = std.Build.Step.WriteFile;
const LazyPath = std.Build.LazyPath;

// ============================================================================
// Zig-shader pipeline helpers.
// ============================================================================
// Author shaders as `_fs.zig` / `_vs.zig` (with a `_io.zig` schema), compile
// them to SPIR-V, translate to WGSL, and expose the result as an anonymous
// import for `@embedFile` at the call site.
//
//   examples/foo_fs.zig  (+ foo_fs_io.zig)
//       |  gen_externs: schema -> foo_fs_externs (decorated @externs)
//       |  zig build-obj -target spirv32-vulkan ...
//       v
//   shader.spv            (final: every interface variable decorated)
//       |  spv2wgsl       (refuses undecorated graphics interfaces)
//       v
//   shader.wgsl
//       |  gen_externs --check-wgsl  (bindings == the schema's slots)
//       v
//   foo_fs.wgsl           (what the host @embedFile's)
//
// See `src/notes/zig-shader-tutorial.md` for usage examples and
// the locked design decisions; `src/notes/zig-shader-pipeline-plan.md`
// for the multi-step rollout plan.

/// What the checks of spv2wgsl read: every graphics shader and every kernel file that the pipeline translates, once
/// each and named by its source. So they check what this build makes, never what an older one left in the cache.
pub const WgslCorpus = struct {
    /// The graphics shaders, each as `<source path without .zig>.spv` - the compiler's SPIR-V - and `.wgsl` - what a
    /// page embeds. `tools/wgsl_corpus.zig` holds them to `tests/fixtures/wgsl_corpus.txt` (`zig build corpus`), and
    /// `tools/spv2wgsl_check.zig` scans the WGSL of each (`zig build tripwires`).
    files: *WriteFile,
    /// The kernel files, each as `<source path without .zig>.spv`, the SPIR-V of all its entries as spv2wgsl takes it:
    /// what `zig build kernels-check` scans.
    kernel_files: *WriteFile,
    /// The shaders already added, by name.
    names: std.StringHashMapUnmanaged(void) = .empty,
    /// The kernel files already added, by name.
    kernel_names: std.StringHashMapUnmanaged(void) = .empty,

    pub fn init(b: *Build) WgslCorpus {
        return .{ .files = b.addWriteFiles(), .kernel_files = b.addWriteFiles() };
    }

    /// Add a shader under its source path. A shader several apps compile is added once: every compile of one source
    /// passes the compiler the same arguments, so the first stands for the rest. A shader whose source the build
    /// generates has no stable name to pin it under, and is left out.
    fn add(
        corpus: *WgslCorpus,
        b: *Build,
        source: LazyPath,
        spv: LazyPath,
        wgsl: LazyPath,
    ) void {
        const is_source_file: bool = source == .src_path;
        if (!is_source_file) {
            return;
        }
        const name: []const u8 = nameOf(b, source.getDisplayName());
        const entry: @TypeOf(corpus.names).GetOrPutResult = corpus.names.getOrPut(b.allocator, name) catch
            @panic("OOM");
        if (entry.found_existing) {
            return;
        }
        _ = corpus.files.addCopyFile(spv, b.fmt("{s}.spv", .{name}));
        _ = corpus.files.addCopyFile(wgsl, b.fmt("{s}.wgsl", .{name}));
    }

    /// Add a kernel file under its source path, and under the name of its sizes where it takes a file of them, because
    /// each choice makes another module. Every entry of a file is compiled from the whole file, to the same SPIR-V, so
    /// the first stands for the rest. A source that the build makes is named by its number in this build.
    fn addKernel(
        corpus: *WgslCorpus,
        b: *Build,
        source: LazyPath,
        sizes_file: ?LazyPath,
        spv: LazyPath,
    ) void {
        const source_name: []const u8 = nameOf(b, switch (source) {
            .generated => |made| b.fmt("generated_{d}/{s}", .{ @backingInt(made.index), made.sub_path }),
            else => source.getDisplayName(),
        });
        const name: []const u8 = if (sizes_file) |file|
            b.fmt("{s}-{s}", .{ source_name, std.fs.path.stem(file.getDisplayName()) })
        else
            source_name;
        const entry: @TypeOf(corpus.kernel_names).GetOrPutResult = corpus.kernel_names.getOrPut(
            b.allocator,
            name,
        ) catch @panic("OOM");
        if (entry.found_existing) {
            return;
        }
        _ = corpus.kernel_files.addCopyFile(spv, b.fmt("{s}.spv", .{name}));
    }

    /// `path` without `.zig`, and with `/` between its parts: `LazyPath.path` joins with the host's separator, and a
    /// shader has one name on every machine.
    fn nameOf(b: *Build, path: []const u8) []const u8 {
        const stem: []const u8 = if (endsWith(u8, path, ".zig")) path[0 .. path.len - ".zig".len] else path;
        const name: []u8 = b.allocator.dupe(u8, stem) catch @panic("OOM");
        std.mem.replaceScalar(u8, name, '\\', '/');
        return name;
    }
};

/// A kernel file's name without its extension - also when a step of the build writes the file, as it does the sized
/// copies of `zn_mlp.zig` and `robotgpu.zig`: `getDisplayName` calls every such file "generated".
fn kernelName(kernel: LazyPath) []const u8 {
    const path: []const u8 = switch (kernel) {
        .generated => |made| if (made.sub_path.len > 0) made.sub_path else kernel.getDisplayName(),
        else => kernel.getDisplayName(),
    };
    return std.fs.path.stem(path);
}

/// ONE SPIR-V OPTIMIZATION as a build step: `input` through tools/spirvopt.zig with `passes` (its flags, run in order;
/// `-O` for its whole preset), written to `output_name` in the step's own directory. The step is named after `kernel`,
/// the file that `input` was compiled from: zimr's build knows by that name the few that take gigabytes of memory.
fn optimizeSpirv(
    b: *Build,
    optimizer: *std.Build.Step.Compile,
    kernel: LazyPath,
    input: LazyPath,
    passes: []const []const u8,
    output_name: []const u8,
) LazyPath {
    const optimize_run: *Run = b.addRunArtifact(optimizer);
    optimize_run.setName(b.fmt("optimize {s} into {s}", .{ kernelName(kernel), output_name }));
    optimize_run.addArgs(passes);
    optimize_run.addFileArg(input);
    optimize_run.addArg("-o");
    return optimize_run.addOutputFileArg(output_name);
}

/// A source file as it can be read while the build is laid out: the package it is in - zimr, or a project built on
/// zimr - and its path from that package's root.
const SourceFile = struct {
    package: *Build.Package,
    path: []const u8,

    /// Null for a file that a step of the build makes, which is not there yet.
    fn of(file: LazyPath) ?SourceFile {
        return switch (file) {
            .src_path => |source| .{ .package = source.owner.package, .path = source.sub_path },
            .dependency => |source| .{ .package = source.dependency.package, .path = source.sub_path },
            else => null,
        };
    }
};

/// The files one source file imports by path (`@import("....zig")`, relative to the file's own directory) that exist.
/// Imports of modules (`std`, `zm`) carry no `.zig` and are left out; a path that names no file is skipped - the text
/// `@import("` can sit inside a string as well as begin an import, and an input that does not exist would fail a step.
/// The file's text is read into `scratch` and freed before returning; the paths are `b`'s.
fn directPathImports(
    b: *Build,
    scratch: Allocator,
    importer: LazyPath,
) []const LazyPath {
    const source: SourceFile = SourceFile.of(importer) orelse return &.{};
    const io: Io = b.graph.io;
    const root_directory: Io.Dir = source.package.root.root_dir.handle;
    const text: []u8 = root_directory.readFileAlloc(io, source.path, scratch, .limited(64 << 20)) catch return &.{};
    defer scratch.free(text);
    const directory: LazyPath = importer.dirname();
    const opening: []const u8 = "@import(\"";
    var imports: ArrayList(LazyPath) = .empty;
    var at: usize = 0;
    while (indexOfPos(u8, text, at, opening)) |found| {
        const name_start: usize = found + opening.len;
        const name_end: usize = indexOfScalarPos(u8, text, name_start, '"') orelse break;
        at = name_end;
        const imported: []const u8 = text[name_start..name_end];
        if (!endsWith(u8, imported, ".zig")) {
            continue;
        }
        const file: LazyPath = directory.path(b, imported);
        root_directory.access(io, SourceFile.of(file).?.path, .{}) catch continue;
        imports.append(b.allocator, file) catch @panic("out of memory");
    }
    return imports.items;
}

/// Every source file's own path imports (`directPathImports`), by its package and its path in it
/// (`ShaderPipeline.pathImportsOf`).
const PathImports = std.StringHashMapUnmanaged([]const LazyPath);

/// Pipeline context.  Stores the shared subbuild dependency and the
/// known paths to the three vendored tool binaries (built once by
/// `tools/build.zig`).  Construct once at the top of `pub fn build`,
/// pass around to every `addShader` / `addShaderImport` call.
pub const ShaderPipeline = struct {
    /// Each source file's own path imports, read once for the whole build (`directPathImports`): a build makes
    /// hundreds of kernel compiles, most of them over the same few large roots. Behind a pointer, made once at `init`,
    /// so the many functions that take the pipeline as `*const` can still fill it.
    path_imports: *PathImports,

    b: *std.Build,
    /// Every compute kernel entry built so far, in the order the build wired them: what `kernels-wgsl` installs, and
    /// what a native build embeds.
    compute_outputs: ArrayList(ComputeOutput) = .empty,
    /// Where every shader and kernel this pipeline translates is collected for the checks of spv2wgsl (`WgslCorpus`),
    /// or null when nothing checks them - a project that depends on zimr.
    wgsl_corpus: ?*WgslCorpus = null,
    tools_dep: ?*std.Build.Step = null,
    /// `spv2wgsl` - pure-Zig SPIR-V -> WGSL translator.  Operates on
    /// the compiler's raw `shader.spv` directly.  No Naga / Tint in
    /// the shipped wasm: our own Zig translates SPIR-V at build time.
    /// See `tools/spv2wgsl.zig`
    /// for the CLI wrapper, `src/spv2wgsl.zig` for the library,
    /// `src/notes/webgpu-migration-plan.md` for the migration plan.
    /// Only invoked when `addShaderWgsl` is called (or when
    /// `addShader` is called with `opts.emit_wgsl = true`).
    spv2wgsl_path: []const u8 = "tools/zig-out/bin/spv2wgsl",
    /// Pure-Zig tool ARTIFACTS, built by the MAIN build (not the
    /// nested `tools/build.zig`).  When set, the pipeline invokes the
    /// tool via `addArtifactArg` instead of the `*_path` string, which
    /// makes the tool a real dependency edge in the build graph: edit
    /// the tool's source -> it rebuilds -> its emitted-binary hash
    /// changes -> every downstream shader Run re-fires automatically.
    /// This closes the stale-WGSL hole that the nested-build +
    /// `addFileInput(path)` approach left open (a nested `zig build`
    /// is a cache boundary the outer build can't see across, so the
    /// path could be hashed before the sub-build rewrote it).  Null ->
    /// fall back to the `*_path` + tools_dep behavior (the C++ SPIR-V
    /// tools always use that; they're genuinely external).
    spv2wgsl_exe: ?*std.Build.Step.Compile = null,
    /// The SPIR-V optimizer (`-Dspirv-opt`, on by default; tools/spirvopt.zig): when set, every compute kernel's
    /// SPIR-V is optimized before Vulkan and WGSL take it - for Vulkan by `spirvopt_vulkan_passes`, for the web by
    /// `spirvopt_web_passes`.
    spirvopt_exe: ?*std.Build.Step.Compile = null,
    /// THE VULKAN MODULE's PASSES: every function rewritten to SSA form while it is still small, then the -O pipeline,
    /// then the ids compacted. Ids are never given back while the pipeline works, and -O alone inlines first and
    /// rewrites to SSA after: in a kernel that inlines hundreds of helpers, a load's search for the store that
    /// reaches it crosses thousands of join blocks, and SSARewrite makes a Phi candidate at each one, an id each, and
    /// drops nearly all of them. That one pass took 3.4 million of the kit's 4,054,949 ids, for 93,000 Phis kept, and
    /// 28.1 million of robotgpu's, for 226,000 - past this bound. Rewritten before inlining, the helpers' locals
    /// arrive as SSA values (robotgpu: 444 variables left after inlining instead of 32,311): robotgpu's module goes
    /// through in 51 s under 0x3FFFFF, the least SPIR-V lets a consumer accept (section 2.17), and the kit's in 23 s
    /// instead of 33, with the same blocks and 397 fewer Phis. The raised bound (`--max-id-bound`) is margin; the ids
    /// kept are numbered again from 1 at the end (`--compact-ids`), so the module written has an id bound of its live
    /// ids alone. A robotgpu kernel takes the web's passes all the same (`addComputeOutputWithModules`).
    spirvopt_vulkan_passes: []const []const u8 = &.{
        "--max-id-bound=16777215",
        "--wrap-opkill",
        "--eliminate-dead-branches",
        "--merge-return",
        "--eliminate-local-single-block",
        "--eliminate-local-single-store",
        "--scalar-replacement=0",
        "--convert-local-access-chains",
        "--eliminate-local-single-block",
        "--eliminate-local-single-store",
        "--ssa-rewrite",
        "--eliminate-dead-code-aggressive",
        "-O",
        "--compact-ids",
    },
    /// THE WEB's PASSES: the -O pipeline, in its order, without merge-return and without inlining. Inlined, a helper's
    /// early return becomes a break out of an inlined region, after which WGSL's uniformity analysis takes everything
    /// - a `workgroupBarrier` included - as non-uniform, where a call that returns is uniform again; kept as functions,
    /// the helpers keep the kernels valid WGSL, and the module comes out smaller than -O's (no body copied per caller).
    spirvopt_web_passes: []const []const u8 = &.{
        "--wrap-opkill",                    "--eliminate-dead-branches",        "--eliminate-dead-functions",
        "--eliminate-dead-code-aggressive", "--private-to-local",               "--eliminate-local-single-block",
        "--eliminate-local-single-store",   "--eliminate-dead-code-aggressive", "--scalar-replacement=0",
        "--convert-local-access-chains",    "--eliminate-local-single-block",   "--eliminate-local-single-store",
        "--eliminate-dead-code-aggressive", "--ssa-rewrite",                    "--eliminate-dead-code-aggressive",
        "--ccp",                            "--eliminate-dead-code-aggressive", "--loop-unroll",
        "--eliminate-dead-branches",        "--redundancy-elimination",         "--combine-access-chains",
        "--simplify-instructions",          "--scalar-replacement=0",           "--convert-local-access-chains",
        "--eliminate-local-single-block",   "--eliminate-local-single-store",   "--eliminate-dead-code-aggressive",
        "--ssa-rewrite",                    "--eliminate-dead-code-aggressive", "--vector-dce",
        "--eliminate-dead-inserts",         "--eliminate-dead-branches",        "--simplify-instructions",
        "--if-conversion",                  "--copy-propagate-arrays",          "--reduce-load-size",
        "--eliminate-dead-code-aggressive", "--merge-blocks",                   "--redundancy-elimination",
        "--eliminate-dead-branches",        "--merge-blocks",                   "--simplify-instructions",
    },
    /// `shader_interface` named module - wired into per-shader IO
    /// modules so IO files' `@import("shader_interface")` resolves.
    /// Only used by `addShader` when `opts.shader_io != null` (typed-
    /// shader codegen).
    shader_interface_mod: *std.Build.Module,

    /// `math` named module - the unified math.zig library.  Wired
    /// into the shader compile so shader bodies can `@import("zm")`
    /// and use the full Mat/Vec/Quat algebra (mulMat, mulMatVec,
    /// mulMatPoint, quatToMat, ...) and the GLSL-style helpers
    /// (vec2/vec3/vec4, clamp01, mix, fract, smoothStep, dot,
    /// length, normalize, sw) directly.  Stage 5 of math-unification
    /// migrated all shaders from the (now-deleted) `shadermath`
    /// module to `math`; Stage 10 deleted shadermath outright.
    zimrmath_mod: *std.Build.Module,

    pub fn init(
        b: *std.Build,
        tools_dep: ?*std.Build.Step,
        shader_interface_mod: *std.Build.Module,
        zimrmath_mod: *std.Build.Module,
    ) ShaderPipeline {
        const path_imports: *PathImports = b.allocator.create(PathImports) catch @panic("out of memory");
        path_imports.* = .empty;
        return .{
            .b = b,
            .tools_dep = tools_dep,
            .shader_interface_mod = shader_interface_mod,
            .zimrmath_mod = zimrmath_mod,
            .path_imports = path_imports,
        };
    }

    /// A FILE OF ZIMR'S OWN THAT A SHADER IMPORTS BY NAME, as it imports `zm`: one that a kernel reads too, such as
    /// `src/gpu/forest_light_points.zig`. It imports `zm`, and files beside it by their path.
    pub const LibraryFile = struct {
        name: []const u8,
        /// From zimr's build root.
        path: []const u8,
    };

    /// Options controlling how `addShader` runs the pipeline stages.
    ///
    /// * `shader_io` - when provided, the typed-shader codegen runs
    ///   before the SPIR-V compile: a bootstrap exe (built per shader)
    ///   reads the shader_io's schema via comptime reflection and
    ///   emits a matching `<basename>_externs.zig` file.  The shader
    ///   body then `@import`s the generated externs.  Pass the
    ///   shader_io file's `LazyPath` (typically
    ///   `b.path("path/to/foo_fs_io.zig")`).
    /// * `shader_basename` - names the codegen-emitted externs module
    ///   so multiple shaders in one wasm don't collide.  The shader
    ///   source must `@import("<basename>_externs")` to match.
    pub const ShaderOpts = struct {
        shader_io: ?std.Build.LazyPath = null,
        /// File basename (no extension) used to name the codegen-
        /// emitted externs module.  When supplied, the externs module
        /// is named `<basename>_externs` rather than the default
        /// `shader_externs`; this lets multiple shaders in the same
        /// consumer wasm coexist without colliding on a single
        /// symbol.  The shader source must use the matching
        /// `@import("<basename>_externs")`.
        shader_basename: ?[]const u8 = null,
        /// When true, translate the SPIR-V to a `.wgsl` artifact via
        /// spv2wgsl (and, for a schema'd shader, check it against the
        /// schema). WebGPU is the only backend, so every real caller sets it.
        emit_wgsl: bool = false,
        /// When `emit_wgsl` is on, run spv2wgsl in --strict mode.  Any
        /// `// ERROR:` marker in the WGSL output (e.g. combined-sampler
        /// shaders that WGSL can't express) fails the build.  Engine
        /// shaders should always pass --strict; example shaders may
        /// opt out during exploration.
        wgsl_strict: bool = true,
        /// Opt-in: Zig rejects a `--dep` for a module that the file does not import.
        library: []const LibraryFile = &.{},
    };

    /// Run all pipeline stages on `source` and return its outputs (the
    /// generated externs module and the checked WGSL). Caller decides what
    /// to do with them (typically `addShaderImport` wires the WGSL into an
    /// executable's import table; see below).
    ///
    /// The pipeline:
    ///   0. (optional, when `opts.shader_io != null`) Bootstrap codegen
    ///      exe -> `<basename>_extern.zig`.  Passed to the spirv
    ///      compile as `-Mio=...`; shader body `@import("io")`s it.
    ///   1. `zig build-obj -target spirv32-vulkan` -> SPIR-V.  Final
    ///      as emitted: every interface variable is a decorated
    ///      `@extern` (Location / DescriptorSet + Binding) and textures
    ///      are real opaque handles sampled with OpSampledImage.
    ///   2. (when `opts.emit_wgsl`) `spv2wgsl` -> WGSL.
    ///   3. (schema'd shaders) the bootstrap exe again, `--check-wgsl`:
    ///      every WGSL binding must be the slot the schema promised.
    ///
    /// Every stage's output is inspectable in `.zig-cache/o/<hash>/`.
    /// Result of `addShaderEx` - both the checked WGSL (for `@embedFile`)
    /// AND the generated externs module path (for CPU-side imports).
    ///
    /// The GPU pipeline uses `wgsl` only.  The CPU dispatcher pattern
    /// (see `src/notes/software_shaders.md`) uses BOTH:
    ///   - `wgsl` to feed the GPU half.
    ///   - `externs` to feed the CPU half - the importing module
    ///     wires it as `--dep <basename>_externs` so the shader
    ///     source's `@import("<basename>_externs")` works on the
    ///     CPU target too.
    ///
    /// `externs` is null when no shader_io was provided (the pre-
    /// typed-shader path; no codegen ran).
    pub const ShaderOutput = struct {
        externs: ?std.Build.LazyPath,
        /// The compiler's own SPIR-V - what the native (Vulkan) host loads, legalized at load time by
        /// `spv_vulkan.zig`. The web embeds `wgsl`, translated from this same module.
        spv: std.Build.LazyPath,
        /// Pre-translated WGSL.  Present when `opts.emit_wgsl == true`,
        /// null otherwise.  Consumers `@embedFile` this to bake the
        /// WGSL into the wasm for the wgpu backend.  See
        /// `src/notes/webgpu-migration-plan.md` section 3 Phase B.
        wgsl: ?std.Build.LazyPath = null,
    };

    /// Same as `addShader` but returns the codegen-generated externs
    /// path alongside the WGSL.  Use this when an example wants to
    /// import the shader source directly (`@import("foo_fs.zig")`)
    /// and call `shader.shaderMain(io)` on the CPU - that import
    /// transitively does `@import("io")`, so the example's exe_mod
    /// needs the same io.zig wired as a dep.
    ///
    /// Implemented as a thin wrapper to keep `addShader`'s contract
    /// (returns `LazyPath`) backward-compatible for the many call
    /// sites that only need the WGSL.
    pub fn addShaderEx(
        self: *const ShaderPipeline,
        source: std.Build.LazyPath,
        opts: ShaderOpts,
    ) ShaderOutput {
        return self.addShaderInternal(source, opts);
    }

    /// Convenience shortcut for the wgpu path: compile + translate to
    /// WGSL, return only the `.wgsl` path.  Equivalent to calling
    /// `addShaderEx` with `opts.emit_wgsl = true` and reading `.wgsl`
    /// off the result.  Always opts in to strict mode (no
    /// `// ERROR:` markers tolerated); flip `opts.wgsl_strict = false`
    /// on the caller side if exploring.
    ///
    /// See `src/notes/webgpu-migration-plan.md` section 3 Phase B for context.
    pub fn addShaderWgsl(
        self: *const ShaderPipeline,
        source: std.Build.LazyPath,
        opts: ShaderOpts,
    ) std.Build.LazyPath {
        var wgsl_opts: ShaderOpts = opts;
        wgsl_opts.emit_wgsl = true;
        const out: ShaderOutput = self.addShaderInternal(source, wgsl_opts);
        return out.wgsl orelse unreachable; // we set emit_wgsl just above
    }

    fn addShaderInternal(
        self: *const ShaderPipeline,
        source: std.Build.LazyPath,
        opts: ShaderOpts,
    ) ShaderOutput {
        const b: *Build = self.b;
        // The externs module is named after the shader file basename
        // so multiple shaders in the same consumer wasm don't collide.
        // E.g. for `cube_split_vs.zig` the module is
        // `cube_split_vs_externs`; the shader source does
        // `const shader_externs = @import("cube_split_vs_externs");`.
        // When no name is supplied via opts.shader_basename, fall
        // back to `shader_externs`.
        const externs_module_name: []const u8 = if (opts.shader_basename) |bn|
            b.fmt("{s}_externs", .{bn})
        else
            "shader_externs";

        // ---- Stage 0 (optional): typed-shader codegen.
        // When the caller passes `opts.shader_io`, build a tiny host
        // bootstrap exe that imports BOTH the shader_io module and
        // the gen library, calls `gen.emit(shader_io, writer)` at
        // runtime, and writes the resulting `*_externs.zig` to a
        // captured output path.  Each shader gets its own bootstrap
        // exe with only its own shader_io wired - so each exe's
        // module tree contains only ONE shader_io, sidestepping
        // Zig's "file in two modules" rule.
        //
        // External users of zimr hit this exact same path from their
        // own build.zig: `pipeline.addShader(body, .{ .shader_io = ... })`
        // is the public API.
        // The per-shader bootstrap exe, kept so the same binary can also check this
        // shader's translated WGSL against its schema (see the end of this function).
        var schema_checker_exe: ?*Compile = null;
        const externs_module: ?std.Build.LazyPath = if (opts.shader_io) |shader_io_path| blk: {
            // The bootstrap source is the same for every shader; only
            // the shader_io module wired in differs.  Stored once as
            // a generated source file in the build cache via addWriteFiles.
            const bootstrap_wf: *WriteFile = b.addWriteFiles();
            const bootstrap_path: LazyPath = bootstrap_wf.add("gen_externs_bootstrap.zig",
                \\const std = @import("std");
                \\const shader_io = @import("shader_io");
                \\const gen = @import("gen");
                \\
                \\// Two modes, one binary per shader (its schema is compiled in):
                \\//   <externs.zig>                           generate the interface file
                \\//   --check-wgsl <in.wgsl> <out.wgsl> <name> check the translated WGSL
                \\//       against the slots the schema promised, then pass it through.
                \\// Returns an exit code rather than calling std.process.exit, which
                \\// would skip the allocator's leak check.
                \\pub fn main(init: std.process.Init) !u8 {
                \\    const gpa = init.gpa;
                \\    const io = init.io;
                \\
                \\    var args_list: std.ArrayList([]u8) = .empty;
                \\    defer {
                \\        for (args_list.items) |a| gpa.free(a);
                \\        args_list.deinit(gpa);
                \\    }
                \\    var arg_it: std.process.Args.Iterator =
                \\        try std.process.Args.Iterator.initAllocator(init.minimal.args, gpa);
                \\    defer arg_it.deinit();
                \\    while (arg_it.next()) |arg| {
                \\        try args_list.append(gpa, try gpa.dupe(u8, arg));
                \\    }
                \\    const args = args_list.items;
                \\
                \\    const is_check_mode = args.len == 5 and std.mem.eql(u8, args[1], "--check-wgsl");
                \\    if (is_check_mode) {
                \\        const wgsl = try std.Io.Dir.cwd().readFileAlloc(io, args[2], gpa, .unlimited);
                \\        defer gpa.free(wgsl);
                \\        if (try gen.checkWgsl(shader_io, gpa, wgsl)) |problem| {
                \\            defer gpa.free(problem);
                \\            std.debug.print(
                \\                "shader layout check: {s}: {s}\n" ++
                \\                    "  The WGSL does not match the (group, binding) its schema promised, so the\n" ++
                \\                    "  host's bind-group layout will not match it either and the device will\n" ++
                \\                    "  reject the pipeline. See tools/gen_shader_externs.zig `checkWgsl`.\n",
                \\                .{ args[4], problem },
                \\            );
                \\            return 1;
                \\        }
                \\        try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = args[3], .data = wgsl });
                \\        return 0;
                \\    }
                \\
                \\    if (args.len != 2) {
                \\        std.debug.print("usage: <externs.zig> | --check-wgsl <in> <out> <name>\n", .{});
                \\        return 2;
                \\    }
                \\    var aw: std.Io.Writer.Allocating = .init(gpa);
                \\    defer aw.deinit();
                \\    try gen.emit(shader_io, &aw.writer);
                \\    try std.Io.Dir.cwd().writeFile(io, .{
                \\        .sub_path = args[1],
                \\        .data = aw.written(),
                \\    });
                \\    return 0;
                \\}
                \\
            );

            // Per-shader shader_io module - single shader_io in its
            // tree, no shared-file conflicts with sibling shaders.
            // Needs `shader_interface` for schema helpers (Sampler2D,
            // Attr, ...) and `zm` for type aliases (Vec2, Vec3, Vec,
            // Complex, ...) so shader_io files can read naturally.
            // Both unused-imports are elided by Zig, so shader_io
            // files that don't reference them pay zero cost.
            const shader_io_mod: *Module = b.createModule(.{
                .root_source_file = shader_io_path,
                .target = b.graph.host,
            });
            shader_io_mod.addImport("shader_interface", self.shader_interface_mod);
            shader_io_mod.addImport("zm", self.zimrmath_mod);

            // Shared gen library module.
            const gen_mod: *Module = b.createModule(.{
                .root_source_file = b.path("tools/gen_shader_externs.zig"),
                .target = b.graph.host,
            });
            // The codegen shares the binding-group RULE with the runtime layout
            // solver via shader_interface (uniformGroupForSchema / sampler_group),
            // so the emitted WGSL @group decorations can never drift from the
            // host bind groups. shader_interface is dependency-free (std only).
            gen_mod.addImport("shader_interface", self.shader_interface_mod);
            // `checkWgsl` reads the translated WGSL's bindings back. std-only and
            // host-only, so it costs nothing to link into every bootstrap.
            gen_mod.addImport("wgsl_reflect", b.createModule(.{
                .root_source_file = b.path("src/wgsl_reflect.zig"),
                .target = b.graph.host,
            }));

            const bootstrap_exe: *Compile = b.addExecutable(.{
                .name = "gen_externs",
                .root_module = b.createModule(.{
                    .root_source_file = bootstrap_path,
                    .target = b.graph.host,
                    // Debug + strip, NOT Release*: this exe is compiled ONCE PER
                    // SHADER (~45 of them) and each one RUNS FOR 1ms. Release*
                    // routes through LLVM and spends ~17s optimizing std per
                    // shader -> ~13 MINUTES of a cold build, to make a 1ms
                    // program 0ms faster. Debug uses the self-hosted x86 backend:
                    // 0.46s per shader (38x faster), a SMALLER binary once
                    // stripped (3.2 MB vs 3.8), byte-identical generated externs,
                    // and strictly stronger safety checks. Match the optimize
                    // mode to the tool's real runtime, not to a blanket policy.
                    .optimize = .Debug,
                    .strip = true,
                }),
            });
            bootstrap_exe.root_module.addImport("shader_io", shader_io_mod);
            bootstrap_exe.root_module.addImport("gen", gen_mod);

            schema_checker_exe = bootstrap_exe;
            const gen_run: *Run = b.addRunArtifact(bootstrap_exe);
            const externs_path: LazyPath = gen_run.addOutputFileArg("externs.zig");
            break :blk externs_path;
        } else null;

        // ---- Stage 1: `zig build-obj -target spirv32-vulkan ...`
        // The shader source `@import("shadermath")`s - we provide
        // it via `--dep shadermath` + `-Mshadermath=src/shadermath.zig`.
        // `-fno-llvm -fno-lld` is mandatory: LLVM segfaults on the
        // spirv target.  `-O ReleaseFast` strips runtime safety
        // checks that have no SPIR-V equivalent.
        const compile: *Run = b.addSystemCommand(&.{
            b.graph.zig_exe,
            "build-obj",
            "-target",
            "spirv32-vulkan",
            "-mcpu",
            "vulkan_v1_2",
            "-fno-llvm",
            "-fno-lld",
            "-O",
            "ReleaseFast",
            "-ofmt=spirv",
        });
        const raw_spv: LazyPath = compile.addPrefixedOutputFileArg("-femit-bin=", "shader.spv");
        // `zm` - the unified, SPIR-V-portable math module. Every shader
        // does `@import("zm")` for Vec/Mat/Quat algebra.
        compile.addArg("--dep");
        compile.addArg("zm");
        // Shader intrinsics (texture/sampler types, sampling +
        // storage) live in `shader_builtins`, split out of zm so host edits to
        // them don't rebuild everything. The shader body and the generated
        // externs both `@import("shader_builtins")`.
        compile.addArg("--dep");
        compile.addArg("shader_builtins");
        // Codegen-produced externs module: shader body sees it as
        // `@import("<externs_module_name>")` - by default
        // `shader_externs`, but shader_basename-bearing callers use
        // `<basename>_externs` so multiple shaders coexist in one
        // wasm.  The generated file itself imports `shader_builtins`
        // (texture/sampler handle types, `sampleLod`, `ssboLoad`), so
        // it gets its own dep table below.
        if (externs_module) |_| {
            compile.addArg("--dep");
            compile.addArg(externs_module_name);
        }
        for (opts.library) |file| {
            compile.addArg("--dep");
            compile.addArg(file.name);
        }
        self.addModuleRoot(compile, "-Mroot=", source);
        self.addModuleRoot(compile, "-Mzm=", b.path("src/zimrmath.zig"));
        for (opts.library) |file| {
            compile.addArg("--dep");
            compile.addArg("zm");
            self.addModuleRoot(compile, b.fmt("-M{s}=", .{file.name}), b.path(file.path));
        }
        // Declare the shader_builtins module (it `@import("zm")` for Vec/Vec2).
        compile.addArg("--dep");
        compile.addArg("zm");
        self.addModuleRoot(compile, "-Mshader_builtins=", b.path("src/shader_builtins.zig"));
        if (externs_module) |path| {
            // externs' own dep table - must precede the `-M<name>=`
            // that closes the module declaration (per `zig build-exe`'s
            // `--dep`/`-M` interaction).
            //
            // `zm` - shader_builtins, which the generated file imports,
            // depends on it.
            //
            // No shader_io dep - externs.zig is deliberately
            // shader_io-free (see `tools/gen_shader_externs.zig` for
            // the rationale: avoids file-in-two-modules conflicts
            // when consumers also import the shader_io relatively).
            compile.addArg("--dep");
            compile.addArg("zm");
            // externs also `@import("shader_builtins")` for the sampling /
            // storage / decorator intrinsics it forwards.
            compile.addArg("--dep");
            compile.addArg("shader_builtins");
            compile.addPrefixedFileArg(
                b.fmt("-M{s}=", .{externs_module_name}),
                path,
            );
        }

        // No stage between the compiler and spv2wgsl any more. The SPIR-V the
        // compiler writes is already final: every texture and sampler is a real
        // opaque handle with its DescriptorSet/Binding on its own `@extern`, and
        // sampling is native OpSampledImage + OpImageSample*. The `zspv
        // --rewrite-samplers-wgsl` pass that used to sit here turned a `u32`
        // placeholder into that shape after the fact; the compiler does it now.
        // Same two-stage shape as `addCompute` below.

        // ---- Stage 2 (optional): `spv2wgsl` -> WGSL, straight off the
        // compiler's SPIR-V.  Runs ONLY when `opts.emit_wgsl == true`.
        // See `tools/spv2wgsl.zig` for the CLI driver.
        //
        // Strict mode (`opts.wgsl_strict`, default true): the tool
        // exits non-zero if the WGSL contains any `// ERROR:` marker
        // (e.g. a combined-sampler shader that WGSL can't express).
        // Engine shaders should always pass strict; example shaders
        // may opt out during exploration.
        const wgsl_path: ?LazyPath = if (opts.emit_wgsl) blk: {
            // Prefer the main-build ARTIFACT (real graph edge: editing
            // src/spv2wgsl.zig rebuilds the exe -> its hash changes ->
            // this Run re-fires -> WGSL re-translates, no manual cache
            // clear).  Fall back to path + tools_dep + addFileInput.
            const w: *Run = if (self.spv2wgsl_exe) |exe| awblk: {
                const r: *Run = b.addRunArtifact(exe);
                // Content-track the emitted binary (addRunArtifact alone
                // doesn't fingerprint it into the Run cache key).
                r.addFileInput(exe.getEmittedBin());
                break :awblk r;
            } else wblk: {
                const r: *Run = b.addSystemCommand(&.{self.spv2wgsl_path});
                if (self.tools_dep) |d| {
                    r.step.dependOn(d);
                }
                r.addFileInput(b.path(self.spv2wgsl_path));
                break :wblk r;
            };
            // spv2wgsl consumes the compiler's raw, unoptimized SPIR-V
            // directly - no spirv-opt, no spirv-val, zero C++ SPIR-V tools.
            if (opts.wgsl_strict) {
                w.addArg("--strict");
            }
            w.addFileArg(raw_spv);
            break :blk w.addOutputFileArg("shader.wgsl");
        } else null;

        // ---- Stage 3 (schema'd shaders): check the WGSL against the schema.
        // The shader's own bootstrap exe reads the translated WGSL's
        // `@group/@binding` declarations and demands they are exactly the
        // slots `gen_shader_externs.emit` decorated (`checkWgsl`). The WGSL
        // every consumer embeds is this step's OUTPUT, so nothing can build
        // against an unchecked module. Same binary as the externs step - no
        // extra compile - and each run takes about a millisecond.
        const checked_wgsl_path: ?LazyPath = if (schema_checker_exe) |exe| checked: {
            const raw_wgsl: LazyPath = wgsl_path orelse break :checked null;
            const check: *Run = b.addRunArtifact(exe);
            check.addArg("--check-wgsl");
            check.addFileArg(raw_wgsl);
            const checked: LazyPath = check.addOutputFileArg("shader.wgsl");
            check.addArg(externs_module_name);
            break :checked checked;
        } else wgsl_path;

        if (self.wgsl_corpus) |corpus| {
            if (checked_wgsl_path) |embedded_wgsl| {
                corpus.add(b, source, raw_spv, embedded_wgsl);
            }
        }
        return .{
            .externs = externs_module,
            .spv = raw_spv,
            .wgsl = checked_wgsl_path,
        };
    }

    /// Compile a SELF-CONTAINED compute shader (`.zig` with its own Buffers/
    /// Params + a `callconv(.{ .spirv_kernel = ... })` entry, no `_io`/externs)
    /// straight to WGSL. Two stages only: `zig build-obj -target spirv32` ->
    /// `spv2wgsl`. The `@workgroup_size` is read from the SPIR-V `LocalSize`
    /// (the kernel's `config.workgroup`), so no flag is passed. Skips the
    /// sampler-rewrite + externs-gen that the fragment/vertex `addShader` path
    /// needs. Returns the WGSL LazyPath.
    /// `addComputeOutput`'s WGSL, for callers that embed only the browser's form.
    pub fn addCompute(
        self: *ShaderPipeline,
        source: LazyPath,
        entry: ?[]const u8,
        wants_zimrnum: bool,
        wants_zimrrl: bool,
    ) LazyPath {
        return self.addComputeOutput(source, entry, wants_zimrnum, wants_zimrrl).wgsl;
    }

    /// The modules a kernel file may import beside `zm` and `kompute`, each opt-in: Zig rejects a `--dep` for a module
    /// the file does not import.
    pub const KernelModules = struct {
        /// `zn`, so the kernel calls zimrnum's host functions rather than transcribe them.
        zimrnum: bool = false,
        /// `zrl`, the reinforcement-learning library. It imports zn, so `zn` is defined whenever this is set.
        zimrrl: bool = false,
        /// `robot`, robot.zig: robotgpu's kernels call its per-element formulas - the same functions the CPU engine
        /// runs. It imports the profiler, a module of its own too, which compiles to nothing on the GPU.
        robot: bool = false,
        /// `bvtree`, src/bvtree.zig: Embree-class spatial acceleration library (watertight ray-box/ray-triangle
        /// math, BVH2/QBVH8 node layouts, and transforms) shared between CPU builders and GPU ray-tracing kernels.
        bvtree: bool = false,
        /// `robotgpu_sizes`, the arena lengths a robotgpu kernel declares its buffers with - the file chosen for this
        /// build (desktop sizes, or the tests'), so the SPIR-V and the CPU twin declare the same buffers.
        robotgpu_sizes: ?LazyPath = null,
    };

    /// A MODULE ROOT HANDED TO A KERNEL's COMPILE (`-M<name>=<root>`), with the files it imports by path made inputs
    /// of the compile. The compile runs as a command, and the build reruns a command only when an input it knows of
    /// changes: it knows the roots it is handed, not the files those roots import by path
    /// (`@import("robotgpu_program.zig")`). A change to one of those alone would leave the SPIR-V stale - the GPU
    /// running old code while the CPU twin runs the new, which no check of entry points can see. So every root's path
    /// imports are found, followed to theirs, and declared. A generated root needs none of this: the step that makes
    /// it is already an input.
    ///
    /// EACH FILE IS LOOKED FOR IN ITS OWN PACKAGE (`SourceFile`). Until Dec 27 all were looked for in zimr's: those of
    /// a project built on zimr were not found, and an edit of a file that its shaders share - the one with the color
    /// of daylight, say - changed nothing on the screen.
    fn addModuleRoot(
        self: *const ShaderPipeline,
        compile: *Run,
        flag: []const u8,
        root: LazyPath,
    ) void {
        compile.addPrefixedFileArg(flag, root);
        var seen: ArrayList([]const u8) = .empty;
        self.declarePathImports(compile, root, &seen);
    }

    /// Every file `importer` imports by path declared an input of `compile`, and followed in turn; `seen` holds the
    /// files already declared for this compile, so each is declared once and a cycle of imports ends.
    fn declarePathImports(
        self: *const ShaderPipeline,
        compile: *Run,
        importer: LazyPath,
        seen: *ArrayList([]const u8),
    ) void {
        for (self.pathImportsOf(importer)) |file| {
            const path: []const u8 = SourceFile.of(file).?.path;
            const already_seen: bool = for (seen.items) |known| {
                if (eql(u8, known, path)) {
                    break true;
                }
            } else false;
            if (already_seen) {
                continue;
            }
            seen.append(self.b.allocator, path) catch @panic("out of memory");
            compile.addFileInput(file);
            self.declarePathImports(compile, file, seen);
        }
    }

    /// `file`'s own path imports, read on the first asking and remembered for the rest of the build.
    fn pathImportsOf(self: *const ShaderPipeline, file: LazyPath) []const LazyPath {
        const source: SourceFile = SourceFile.of(file) orelse return &.{};
        // Two packages may each have a file of one path: zimr and a project, each its own `src/shaders/sky.zig`.
        const key: []const u8 = self.b.fmt("{x}:{s}", .{ @intFromPtr(source.package), source.path });
        if (self.path_imports.get(key)) |known| {
            return known;
        }
        const imports: []const LazyPath = directPathImports(self.b, std.heap.page_allocator, file);
        self.path_imports.put(self.b.allocator, key, imports) catch @panic("out of memory");
        return imports;
    }

    /// Compile a kernel file to SPIR-V, with the modules it imports (`KernelModules`): Zig's SPIR-V backend, the
    /// same flags as the fragment path. Returns the module's SPIR-V, named `file_name` in its cache directory:
    /// `compute.spv` for a kernel the web translates, `native.spv` for a native-only one (`addNativeComputeOutput`).
    fn compileKernelSpirv(
        self: *ShaderPipeline,
        source: LazyPath,
        modules: KernelModules,
        file_name: []const u8,
    ) LazyPath {
        const b: *Build = self.b;
        const compile: *Run = b.addSystemCommand(&.{
            b.graph.zig_exe,
            "build-obj",
            "-target",
            "spirv32-vulkan",
            "-mcpu",
            "vulkan_v1_2",
            "-fno-llvm",
            "-fno-lld",
            "-O",
            "ReleaseFast",
            "-ofmt=spirv",
        });
        const raw_spv: LazyPath = compile.addPrefixedOutputFileArg("-femit-bin=", file_name);
        compile.addArg("--dep");
        compile.addArg("zm");
        compile.addArg("--dep");
        compile.addArg("kompute");
        if (modules.zimrnum) {
            // ROOT'S dependency list. Zig's `--dep` flags attach to the NEXT `-M`, so declaring
            // `-Mzn=` further down gives the module a name without making it visible to the
            // kernel - and the compiler says `module "zn" declared but not used`, which reads
            // like the file failed to import it when in fact the file's own dep list was short.
            compile.addArg("--dep");
            compile.addArg("zn");
        }
        if (modules.zimrrl) {
            compile.addArg("--dep");
            compile.addArg("zrl");
        }
        if (modules.robot) {
            compile.addArg("--dep");
            compile.addArg("robot");
        }
        if (modules.bvtree) {
            compile.addArg("--dep");
            compile.addArg("bvtree");
        }
        if (modules.robotgpu_sizes != null) {
            compile.addArg("--dep");
            compile.addArg("robotgpu_sizes");
        }
        self.addModuleRoot(compile, "-Mroot=", source);
        self.addModuleRoot(compile, "-Mzm=", b.path("src/zimrmath.zig"));
        // kompute re-exports zm (as `k.math`), so the kompute module needs zm too.
        compile.addArg("--dep");
        compile.addArg("zm");
        self.addModuleRoot(compile, "-Mkompute=", b.path("src/kompute.zig"));
        if (modules.zimrnum or modules.zimrrl) {
            // THE KERNEL CALLS THE HOST FUNCTION INSTEAD OF RESTATING IT
            //
            // zimrnum compiles to SPIR-V - checked directly with `build-obj -ofmt=spirv` before
            // this was wired - so a kernel can import it and call the same code the CPU runs.
            // That removes the transcription, which has produced two bugs no unit test could
            // see: a buffer overrun in `mesh_grid` and a wrong divisor in `slice_columns`.
            compile.addArg("--dep");
            compile.addArg("zm");
            compile.addArg("--dep");
            compile.addArg("kompute");
            self.addModuleRoot(compile, "-Mzn=", b.path("src/zimrnum.zig"));
        }
        if (modules.zimrrl) {
            // zrl's own dependency list: it imports zm and zn.
            compile.addArg("--dep");
            compile.addArg("zm");
            compile.addArg("--dep");
            compile.addArg("zn");
            self.addModuleRoot(compile, "-Mzrl=", b.path("src/zimrrl.zig"));
        }
        if (modules.robot) {
            // robot.zig's own dependency list - zm and the profiler, a module of its own too, which reads only zm on
            // the GPU: it compiles to nothing there (profiler.zig's head).
            compile.addArg("--dep");
            compile.addArg("zm");
            compile.addArg("--dep");
            compile.addArg("profiler");
            self.addModuleRoot(compile, "-Mrobot=", b.path("src/robot.zig"));
            compile.addArg("--dep");
            compile.addArg("zm");
            self.addModuleRoot(compile, "-Mprofiler=", b.path("src/profiler.zig"));
        }
        if (modules.bvtree) {
            compile.addArg("--dep");
            compile.addArg("zm");
            self.addModuleRoot(compile, "-Mbvtree=", b.path("src/bvtree.zig"));
        }
        if (modules.robotgpu_sizes) |sizes_file| {
            // The sizes file imports nothing.
            self.addModuleRoot(compile, "-Mrobotgpu_sizes=", sizes_file);
        }
        return raw_spv;
    }

    /// A NATIVE-ONLY kernel: its SPIR-V alone, which the Vulkan host runs - no WGSL is made, so no web build can try to
    /// translate it, and `WgslCorpus` leaves it out. For kernels that use what WebGPU does not have, such as subgroup
    /// operations, push constants and cooperative matrices: the robotgpu probe's, robotgpu's native build, and zn_mlp's
    /// tensor-core products.
    pub fn addNativeComputeOutput(
        self: *ShaderPipeline,
        source: LazyPath,
        modules: KernelModules,
    ) LazyPath {
        return self.compileKernelSpirv(source, modules, "native.spv");
    }

    /// Compile a kernel file to SPIR-V and translate `entry` of it to WGSL, recording both (`compute_outputs`).
    pub fn addComputeOutput(
        self: *ShaderPipeline,
        source: LazyPath,
        entry: ?[]const u8,
        /// Give the kernel `zn`, so it can call the host function rather than transcribe it.
        /// Opt-in: Zig rejects `--dep` for a module the file does not import.
        wants_zimrnum: bool,
        /// Give the kernel `zrl`, the reinforcement-learning library, for the same reason. zrl
        /// imports zn, so `zn` is defined whenever this is set, and named in the kernel's own
        /// dependency list only when `wants_zimrnum` is.
        wants_zimrrl: bool,
    ) ComputeOutput {
        const modules: KernelModules = .{ .zimrnum = wants_zimrnum, .zimrrl = wants_zimrrl };
        return self.addComputeOutputWithModules(source, entry, modules);
    }

    /// `addComputeOutput` for a kernel that imports more than zimrnum and zimrrl - robot.zig, or a robotgpu sizes file
    /// (`KernelModules`): its SPIR-V compiled with every module it names, then `entry` translated to WGSL.
    pub fn addComputeOutputWithModules(
        self: *ShaderPipeline,
        source: LazyPath,
        entry: ?[]const u8,
        modules: KernelModules,
    ) ComputeOutput {
        const b: *Build = self.b;
        // Stage 1: Zig -> SPIR-V.
        const raw_spv: LazyPath = self.compileKernelSpirv(source, modules, "compute.spv");
        // Stage 1b, with `-Dspirv-opt`: the SPIR-V optimized - for Vulkan by each function's SSA rewrite, then the -O
        // pipeline, then its ids compacted (`spirvopt_vulkan_passes`), for the web by the web's passes
        // (`spirvopt_web_passes`). A robotgpu kernel keeps its functions on Vulkan too, with the web's passes:
        // robotgpu_lab's module comes out at 0.84 MB in 3 s that way, against 3.56 MB in 51 s with every helper
        // inlined (Dec 6). Inlined by -O alone, it ran past the id bound in -O's ssa-rewrite, as the reference
        // spirv-opt does.
        const vulkan_passes: []const []const u8 = if (modules.robotgpu_sizes != null)
            self.spirvopt_web_passes
        else
            self.spirvopt_vulkan_passes;
        const spv: LazyPath = if (self.spirvopt_exe) |optimizer|
            optimizeSpirv(b, optimizer, source, raw_spv, vulkan_passes, "compute.opt.spv")
        else
            raw_spv;
        const web_spv: LazyPath = if (self.spirvopt_exe) |optimizer|
            optimizeSpirv(b, optimizer, source, raw_spv, self.spirvopt_web_passes, "compute.web.spv")
        else
            raw_spv;
        if (self.wgsl_corpus) |corpus| {
            corpus.addKernel(b, source, modules.robotgpu_sizes, web_spv);
        }

        // Stage 2: SPIR-V -> WGSL. @workgroup_size comes from the SPIR-V LocalSize.
        const w: *Run = if (self.spv2wgsl_exe) |exe| awblk: {
            const r: *Run = b.addRunArtifact(exe);
            r.addFileInput(exe.getEmittedBin());
            break :awblk r;
        } else wblk: {
            const r: *Run = b.addSystemCommand(&.{self.spv2wgsl_path});
            if (self.tools_dep) |d| {
                r.step.dependOn(d);
            }
            r.addFileInput(b.path(self.spv2wgsl_path));
            break :wblk r;
        };
        // Strict, as an engine shader is (`ShaderOpts.wgsl_strict`), and with no opt-out: an `// ERROR:` marker
        // is WGSL spv2wgsl knows to be wrong, so it fails the build here rather than computing wrongly in a browser.
        // What a marker hides is a silent miscompile on the web alone - a pointer argument lowered by value, say,
        // drops the callee's writes, while Vulkan, which runs the SPIR-V itself, stays right.
        w.addArg("--strict");
        if (entry) |e| {
            w.addArg(b.fmt("--entry={s}", .{e}));
        }
        w.addFileArg(web_spv);
        const wgsl: LazyPath = w.addOutputFileArg("compute.wgsl");
        // Canonical, as `LazyPath.path` makes its own (separators, `.`/`..`): one file, one name, however reached.
        const source_name: []const u8 = std.fs.path.resolveAlloc(b.allocator, &.{source.getDisplayName()}) catch
            @panic("OOM");
        const file_name: []const u8 = std.fs.path.stem(source_name);
        const output: ComputeOutput = .{
            .name = b.fmt("{s}__{s}", .{ file_name, entry orelse "main" }),
            .source_name = source_name,
            .spv = spv,
            .wgsl = wgsl,
        };
        self.compute_outputs.append(b.allocator, output) catch @panic("OOM");
        return output;
    }

    /// One compute kernel entry as built: the kernel file's SPIR-V (every entry of a file shares it) and the entry's
    /// WGSL.
    pub const ComputeOutput = struct {
        /// `<kernel file>__<entry>`, the same however many apps use the kernel.
        name: []const u8,
        /// The kernel file, as the build names it: two different files must not share a `name`.
        source_name: []const u8,
        /// The kernel file's SPIR-V, every entry of the file, as the native host takes it: through the optimizer's -O
        /// pipeline (`spirvopt_exe`), or as the compiler writes it in a build that turns the optimizer off.
        spv: LazyPath,
        /// This entry's WGSL, translated from `spv` by spv2wgsl.
        wgsl: LazyPath,

        /// The form an app embeds: the WGSL the browser runs, or the SPIR-V the native host does.
        pub fn embedded(output: ComputeOutput, embed: KernelEmbed) LazyPath {
            return switch (embed) {
                .wgsl => output.wgsl,
                .spirv => output.spv,
            };
        }
    };

    /// What an app embeds for each kernel entry, under the entry's import name either way (`<entry>_wgsl`): the WGSL
    /// for the browser, or - for the native (Vulkan) host - the kernel file's SPIR-V, which holds every entry and
    /// which the host selects from by name.
    pub const KernelEmbed = enum { wgsl, spirv };

    /// Build a kernel file with one unnamed entry, and embed it into `mod` as `import_name` (@embedFile-able): its
    /// WGSL, or for the native host its SPIR-V (`embed`).
    pub fn addComputeImport(
        self: *ShaderPipeline,
        mod: *Module,
        source: LazyPath,
        import_name: []const u8,
        embed: KernelEmbed,
    ) void {
        const output: ComputeOutput = self.addComputeOutput(source, null, false, false);
        mod.addAnonymousImport(import_name, .{ .root_source_file = output.embedded(embed) });
    }

    /// Build a kernel file with several entries, and embed each entry into `mod` as `<entry>_wgsl`: its WGSL - spv2wgsl
    /// translates the file once per entry (`--entry`) - or for the native host the file's SPIR-V (`embed`). The host
    /// hands the pairs of name and bytes to `Compute.initGpu`.
    pub fn addComputeKernelImports(
        self: *ShaderPipeline,
        mod: *Module,
        source: LazyPath,
        entries: []const []const u8,
        wants_zimrnum: bool,
        wants_zimrrl: bool,
        embed: KernelEmbed,
    ) void {
        const modules: KernelModules = .{ .zimrnum = wants_zimrnum, .zimrrl = wants_zimrrl };
        self.addComputeKernelImportsWithModules(mod, source, entries, modules, embed);
    }

    /// `addComputeKernelImports` for a kernel that imports more than zimrnum and zimrrl (`KernelModules`): each entry's
    /// shader, compiled with every module the kernel names, imported into `mod` as `<entry>_wgsl`.
    pub fn addComputeKernelImportsWithModules(
        self: *ShaderPipeline,
        mod: *Module,
        source: LazyPath,
        entries: []const []const u8,
        modules: KernelModules,
        embed: KernelEmbed,
    ) void {
        self.addComputeKernelImportsWithModulesAndHost(mod, null, source, entries, modules, embed);
    }

    /// Compile each entry once and attach `<entry>_wgsl` to `mod` and (when non-null) `host_mod`.
    pub fn addComputeKernelImportsWithModulesAndHost(
        self: *ShaderPipeline,
        mod: *Module,
        host_mod: ?*Module,
        source: LazyPath,
        entries: []const []const u8,
        modules: KernelModules,
        embed: KernelEmbed,
    ) void {
        for (entries) |entry| {
            const output: ComputeOutput = self.addComputeOutputWithModules(source, entry, modules);
            const import_name: []const u8 = self.b.fmt("{s}_wgsl", .{entry});
            const embedded: LazyPath = output.embedded(embed);
            mod.addAnonymousImport(import_name, .{ .root_source_file = embedded });
            if (host_mod) |hm| {
                hm.addAnonymousImport(import_name, .{ .root_source_file = embedded });
            }
        }
    }

    /// Embed native-only SPIR-V compute entries (e.g. Vulkan push-constant or subgroup fast paths) into `mod`
    /// and optional `host_mod` as `<entry>_wgsl` without translating them to WGSL.
    pub fn addNativeComputeEntryImportsWithModulesAndHost(
        self: *ShaderPipeline,
        mod: *Module,
        host_mod: ?*Module,
        source: LazyPath,
        entries: []const []const u8,
        modules: KernelModules,
    ) void {
        if (entries.len == 0) {
            return;
        }
        const spv: LazyPath = self.addNativeComputeOutput(source, modules);
        for (entries) |entry| {
            const import_name: []const u8 = self.b.fmt("{s}_wgsl", .{entry});
            mod.addAnonymousImport(import_name, .{ .root_source_file = spv });
            if (host_mod) |hm| {
                hm.addAnonymousImport(import_name, .{ .root_source_file = spv });
            }
        }
    }
};
