//! compute_host.zig - `z.Compute(M)`: run a kompute kernel module `M` on the CPU
//! (a plain `for id` loop calling the kernel) OR the GPU (a WGSL compute dispatch),
//! chosen at runtime via `.backend`. Same kernel source, same results.
//!
//! The footgun this erases: buffer + bind-layout sizes come from
//! `@sizeOf(M.Buffers)` / `@sizeOf(M.Params)` (comptime, off the schema) - never
//! hand-sized. A single storage buffer holds the whole `Buffers` struct; per-field
//! upload/read use `@offsetOf`. See `src/notes/tutorials/gpu-compute-tutorial.md`.
//!
//!     const M = @import("double_it.zig");      // schema + CPU kernel
//!     var pipe = Compute(M).initCpu();          // or initGpu(gpa, dev, queue, kernels)
//!     pipe.element_count = n;                    // for readback slicing; set once
//!     pipe.upload(.data, input);
//!     pipe.params = .{ .count = n };             // the kernel's own Params.count
//!     pipe.run("double", n);                     // CPU loop or GPU dispatch over n
//!     const out = pipe.readLatest(.data);        // CPU: the slice; GPU: frame-delayed
const std = @import("std");
const builtin = @import("builtin");
const gpu = @import("gpu.zig");
const bufPrint = std.fmt.bufPrint;
const eql = std.mem.eql;
const readInt = std.mem.readInt;
const expectApproxEqAbs = std.testing.expectApproxEqAbs;
const expectEqualSlices = std.testing.expectEqualSlices;
const expect = std.testing.expect;
const expectEqual = std.testing.expectEqual;
const expectEqualStrings = std.testing.expectEqualStrings;
const expectError = std.testing.expectError;
const meta = std.meta;
const Allocator = std.mem.Allocator;
const testing_allocator = std.testing.allocator;
const indexOf = std.mem.indexOf;
const indexOfScalar = std.mem.indexOfScalar;
const asBytes = std.mem.asBytes;
const zeroes = std.mem.zeroes;
const splitScalar = std.mem.splitScalar;
const parseInt = std.fmt.parseInt;
const Io = std.Io;
const indexOfPos = std.mem.indexOfPos;
const sliceAsBytes = std.mem.sliceAsBytes;
const trim = std.mem.trim;
const indexOfScalarPos = std.mem.indexOfScalarPos;
const writeInt = std.mem.writeInt;
const wgpu = @import("wgpu.zig");
const host = @import("host.zig");
const profiler = @import("profiler");
const compute_pass = wgpu.compute_pass;
const shader_introspect = @import("shader_introspect.zig");
const jobs = @import("jobs.zig");
const zm = @import("zm");
const _f32 = zm._f32;
const Vec = zm.Vec;
const Vec2 = zm.Vec2;
const Vec3 = zm.Vec3;
const assertf = zm.assertf;
const assertUnreachable = zm.assertUnreachable;
const panicf = zm.panicf;
const splat2 = zm.splat2;
const _f64 = zm._f64;
const _u32 = zm._u32;

/// Where a kompute kernel runs. The SAME kernel source, on any of them.
///
///   .cpu    - a plain `for id` loop, right here. Synchronous; the answer is in `M.g.B`
///             the moment `run` returns. It also BLOCKS the frame for as long as it takes.
///
///   .worker - the SAME plain `for id` loop, in a Web Worker. Not faster; ELSEWHERE.
///             This exists so a device with no GPU gets a compute fallback that does not
///             freeze the frame - which is the whole point of `zimr.jobs`, applied to
///             kompute. It is asynchronous, so `readLatest` returns null until the job
///             lands, exactly as the GPU arm already does.
///
///   .gpu     - a WGSL compute dispatch. Asynchronous, ~1 frame of readback latency.
///
///   .measure - nowhere: a pipe that holds no buffers and runs nothing. Every upload and
///             dispatch is ignored, and nothing reads back. What a program measures a layout
///             with where it has neither a device nor a CPU twin (`initMeasure`): it builds
///             everything a run builds, and keeps only the numbers.
///
/// The first three are interchangeable in CODE, not in COST. Read `.worker`'s doc on `run`
/// before reaching for it: it copies the entire `Buffers` to the worker and back on every
/// dispatch, and it runs ONE job at a time.
pub const Backend = enum { cpu, worker, gpu, measure };

/// The header a kompute job carries to its worker: the dispatch count, and the kernel's
/// params by value.
///
/// `extern` because these bytes are memcpy'd out of the app's wasm and into the kernel's
/// - two SEPARATE compilations - and Zig's auto layout is free to reorder fields.
/// (`M.Params` is already extern: the GPU needs it for the std140 uniform.)
pub fn JobHeader(comptime M: type) type {
    return extern struct {
        n: u32,
        params: M.Params,
    };
}

fn JobKernelFn(comptime M: type) type {
    return fn (Allocator, JobHeader(M), []const u8, *Io.Writer) anyerror!void;
}

/// Turn a kompute kernel into a JOB kernel - the adapter that makes `.worker` cost an
/// adapter rather than a rewrite.
///
/// Look at the loop: it is byte-for-byte the `.cpu` arm of `run` below. The only
/// difference is WHERE it executes. It works because a worker instantiates its own copy
/// of the kernel wasm, so `M.g.B` in there is that worker's private memory - the module
/// globals kompute uses on the CPU are exactly what a worker needs, for free.
pub fn komputeKernel(comptime M: type, comptime name: []const u8) JobKernelFn(M) {
    return struct {
        fn run(
            gpa: Allocator,
            hdr: JobHeader(M),
            payload: []const u8,
            out: *Io.Writer,
        ) anyerror!void {
            if (payload.len != @sizeOf(M.Buffers)) {
                return error.MalformedJob;
            }

            // SNAPSHOT AND RESTORE the module globals around the run.
            //
            // In a real worker this is nearly pointless: `M.g.B` there is that worker's
            // own private memory and nobody can observe it. But when there is no worker
            // pool - the host, or a sandboxed iframe that refused `new Worker()` -
            // `zimr.jobs` runs this kernel INLINE, in the APP's address space, where
            // `M.g.B` is the app's own globals. Without the restore, a `.worker` dispatch
            // would silently trample them, and the backend would behave one way in Chrome
            // and another in an iframe. A bug that only appears where you cannot attach a
            // debugger is the worst kind there is, so pay two memcpys and have neither.
            //
            // Heap, via the job's arena - never `const saved = M.g.B`, which would put a
            // possibly-megabyte struct on the wasm shadow stack.
            const saved: *M.Buffers = try gpa.create(M.Buffers);
            @memcpy(asBytes(saved), asBytes(&M.g.B));
            defer @memcpy(asBytes(&M.g.B), asBytes(saved));

            @memcpy(asBytes(&M.g.B), payload);
            M.g.P = hdr.params;

            // The second call site that had to learn the lean dialect. Same discriminator as the
            // in-process runner below: a lean kernel takes the raw index, a stock one a `Ctx`.
            const takes_raw_id: bool = @TypeOf(@field(M, name)) == fn (u32) void;
            var id: u32 = 0;
            while (id < hdr.n) : (id += 1) {
                if (takes_raw_id) {
                    @field(M, name)(id);
                } else {
                    @field(M, name)(.{ .id = id, .params = hdr.params });
                }
            }

            try out.writeAll(asBytes(&M.g.B));
        }
    }.run;
}

/// A module's NATIVE kernels (`M.native_kernels`, where it names any): kernels a device module of their own holds -
/// the kit's tensor-core products, which use what only a native Vulkan device has - which a pipe runs by name as it
/// runs the module's own, its CPU twin and its workers as ordinary Zig, a GPU pipe once its `initGpu` is given them
/// beside the others. A module that names none has none.
fn nativeKernelNames(comptime M: type) []const [:0]const u8 {
    return if (@hasDecl(M, "native_kernels")) &M.native_kernels else &.{};
}

/// One job kernel per name in `M.kernels` and among its native kernels (`nativeKernelNames`), as a table
/// `jobs.Registry` can take.
///
/// NOTE - this is an ARRAY, and that limits composition. A page carries ONE kernel wasm, so
/// the launcher's would have to be built from the CONCATENATED tables of every example on it:
///
///     jobs.Registry(worker_png.job_kernels ++ four_ways.job_kernels, .{ ... })
///
/// `++` on two arrays needs a common element type, and these have none: every kernel carries
/// its own header type in its signature (`Size` there, `JobHeader(M)` here). Tuples would
/// concatenate, but this Zig (0.17.0-dev.1282) has no `@Type` and no `std.meta.Tuple`, and
/// `@Struct` with numeric field names yields a struct that does not support indexing. So the
/// composition SIMPLIFICATION the review claimed is not available today, and the launcher
/// ships without a kernel wasm - its jobs run inline, which is correct but hitchy.
///
/// The name-keyed exports still make the merge the RIGHT design (a merged wasm exports a
/// superset of the names; nobody renumbers anything). Only the Zig to express it is missing.
pub fn komputeTable(
    comptime M: type,
) [M.kernels.len + nativeKernelNames(M).len]struct { []const u8, JobKernelFn(M) } {
    const native_names: []const [:0]const u8 = nativeKernelNames(M);
    var table: [M.kernels.len + native_names.len]struct { []const u8, JobKernelFn(M) } = undefined;
    for (M.kernels, 0..) |kernel_name, i| {
        table[i] = .{ kernel_name, komputeKernel(M, kernel_name) };
    }
    for (native_names, M.kernels.len..) |kernel_name, i| {
        table[i] = .{ kernel_name, komputeKernel(M, kernel_name) };
    }
    return table;
}

/// The job registry for a kompute module - DERIVED, so an example that wants the
/// `.worker` backend configures nothing.
///
/// The bounds are exact rather than guessed: a job carries the header plus the whole
/// `Buffers` image, and returns the `Buffers` image.
///
/// The example's `kernels.zig` is then two lines, and build.zig's generated kernel root
/// needs no special case:
///
///     pub const registry = zimr.compute.komputeRegistry(@import("add_kernel.zig"));
pub fn komputeRegistry(comptime M: type) type {
    return jobs.Registry(komputeTable(M), .{
        .max_input = @sizeOf(JobHeader(M)) + @sizeOf(M.Buffers),
        .max_output = @sizeOf(M.Buffers),
        // The kernel works in `M.g`, the module's globals, which the app's own `.cpu` pipes use too: natively, inline
        // rather than on a thread, which would write them while the app's frame reads them.
        .globals = .shared_with_the_app,
    });
}

/// WebGPU's guaranteed floor for `maxStorageBuffersPerShaderStage`: every
/// conformant device grants at least this many storage buffers to a compute
/// stage (it's the spec default limit). A kernel that binds more than this may
/// run on a beefy desktop GPU but will fail to create its pipeline on a stock
/// device - so the per-kernel bind groups assert each kernel stays within it.
/// This is what lets us delete the old `maxStorageBuffersPerShaderStage` raise:
/// instead of asking the device for more, we make each kernel need fewer.
const max_portable_storage_buffers: u32 = 8;

/// A binding a kernel's WGSL declares: its number and declared variable name.
const WgslBinding = struct { num: u32, name: []const u8 };

fn isWgslIdentChar(ch: u8) bool {
    return (ch >= 'a' and ch <= 'z') or (ch >= 'A' and ch <= 'Z') or
        (ch >= '0' and ch <= '9') or ch == '_';
}

/// The first word of every SPIR-V module, read little-endian.
const spirv_magic: u32 = 0x07230203;

/// Whether a kernel's embedded bytes are a SPIR-V module rather than WGSL text: the native host embeds the kernel
/// file's SPIR-V where the web embeds WGSL, under the same import name, and no WGSL text begins with this word.
fn isSpirv(bytes: []const u8) bool {
    return bytes.len >= 4 and readInt(u32, bytes[0..4], .little) == spirv_magic;
}

/// Does `name` appear as a WHOLE word in `line`? (So `kbuf_pos` does not match
/// inside `kbuf_pos2`, and `arr` does not match inside `narrow`.)
fn wgslRefsName(line: []const u8, name: []const u8) bool {
    var start: usize = 0;
    while (indexOfPos(u8, line, start, name)) |pos| {
        const before_ok: bool = pos == 0 or !isWgslIdentChar(line[pos - 1]);
        const after_i: usize = pos + name.len;
        const after_ok: bool = after_i >= line.len or !isWgslIdentChar(line[after_i]);
        if (before_ok and after_ok) {
            return true;
        }
        start = pos + 1;
    }
    return false;
}

/// The variable name in a `... var<...> NAME: TYPE;` binding decl - the
/// identifier immediately before the first `:`. Name-agnostic on purpose: it
/// returns whatever the decl actually says (`kbuf_grid_counts`, `arr`, `P`),
/// so the cross-check below cannot be fooled by a buffer that lost its
/// `kbuf_<field>` name (exactly the 0.17-dev.956 atomic-buffer regression).
fn wgslDeclName(line: []const u8) ?[]const u8 {
    const colon: usize = indexOfScalar(u8, line, ':') orelse return null;
    var end: usize = colon;
    while (end > 0 and (line[end - 1] == ' ' or line[end - 1] == '\t')) : (end -= 1) {}
    var begin: usize = end;
    while (begin > 0 and isWgslIdentChar(line[begin - 1])) : (begin -= 1) {}
    if (begin == end) {
        return null;
    }
    return line[begin..end];
}

/// A MODULE's ENTRY POINTS as far as one kernel is concerned: how many it has, and whether one is named as the kernel.
const EntryPoints = struct {
    count: usize,
    has_name: bool,
};

/// SPIR-V's ENTRY POINTS. A SPIR-V module is a sequence of 32-bit little-endian words: a five-word header (the magic
/// number, the version, the generator, the id bound, a reserved word), then instructions one after another. An
/// instruction's first word packs two numbers - its length in words in the high 16 bits, its opcode in the low 16 -
/// so the reader can step from one instruction to the next without understanding most of them. An entry point is an
/// `OpEntryPoint` (opcode 15), laid out as
///
///     word 0   (length << 16) | 15
///     word 1   the execution model (5 for a compute shader)
///     word 2   the id of the function it enters
///     word 3.. the entry point's name, UTF-8, nul-terminated, padded with zeros to a whole word
///     then     the ids of the variables it uses
///
/// so "alpha" is the words 0x68706c61 ("alph") and 0x00000061 ("a" and the nul).
fn scanSpirvEntryPoints(module: []const u8, kernel_name: []const u8) EntryPoints {
    const header_word_count: usize = 5;
    const entry_point_opcode: u32 = 15;
    const name_word_offset: usize = 3;
    const bytes_per_word: usize = 4;
    const module_word_count: usize = module.len / bytes_per_word;
    var entry_points: EntryPoints = .{ .count = 0, .has_name = false };
    var word_index: usize = header_word_count;
    while (word_index < module_word_count) {
        const first_byte: usize = word_index * bytes_per_word;
        const instruction_first_word: u32 = readInt(u32, module[first_byte..][0..4], .little);
        const instruction_word_count: usize = instruction_first_word >> 16;
        const opcode: u32 = instruction_first_word & 0xffff;
        // A length of zero would never move forward: the module is malformed, and the reading stops.
        if (instruction_word_count == 0) {
            break;
        }
        const is_entry_point: bool = opcode == entry_point_opcode;
        const has_name_words: bool = instruction_word_count > name_word_offset;
        if (is_entry_point and has_name_words) {
            entry_points.count += 1;
            // The name's field runs from its first word to the instruction's end; the name itself to its nul.
            const name_first_byte: usize = (word_index + name_word_offset) * bytes_per_word;
            const instruction_end_byte: usize = (word_index + instruction_word_count) * bytes_per_word;
            const name_field_end: usize = @min(instruction_end_byte, module.len);
            const name_field: []const u8 = module[name_first_byte..name_field_end];
            const name_length: usize = indexOfScalar(u8, name_field, 0) orelse name_field.len;
            const entry_point_name: []const u8 = name_field[0..name_length];
            if (eql(u8, entry_point_name, kernel_name)) {
                entry_points.has_name = true;
            }
        }
        word_index += instruction_word_count;
    }
    return entry_points;
}

/// WGSL's ENTRY POINTS. In WGSL text an entry point is a function carrying the `@compute` attribute, as in
///
///     @compute @workgroup_size(64)
///     fn push_worlds(@builtin(global_invocation_id) id: vec3<u32>) { ... }
///
/// so each `@compute` begins one, and its name is what follows the next `fn ` up to the opening parenthesis. Helper
/// functions have no `@compute` and are not counted.
fn scanWgslEntryPoints(text: []const u8, kernel_name: []const u8) EntryPoints {
    var entry_points: EntryPoints = .{ .count = 0, .has_name = false };
    var search_from: usize = 0;
    while (indexOfPos(u8, text, search_from, "@compute")) |compute_attribute_at| {
        const fn_keyword_at: usize = indexOfPos(u8, text, compute_attribute_at, "fn ") orelse break;
        const function_name_start: usize = fn_keyword_at + "fn ".len;
        const function_name_end: usize = indexOfScalarPos(u8, text, function_name_start, '(') orelse break;
        const spaced_function_name: []const u8 = text[function_name_start..function_name_end];
        const function_name: []const u8 = trim(u8, spaced_function_name, " \t\r\n");
        entry_points.count += 1;
        if (eql(u8, function_name, kernel_name)) {
            entry_points.has_name = true;
        }
        search_from = function_name_end;
    }
    return entry_points;
}

/// THE ENTRY POINTS OF A KERNEL's MODULE, read from the module itself - SPIR-V (recognised by its magic number) or WGSL
/// text. A module built from an older kernel list than the host's lacks the newer kernels' entry points, and a driver
/// then fails with a message that does not say why (Mesa: "Entry point not found"; elsewhere a bare error code); read
/// here first, the host can name the cause.
fn scanEntryPoints(module: []const u8, kernel_name: []const u8) EntryPoints {
    if (isSpirv(module)) {
        return scanSpirvEntryPoints(module, kernel_name);
    }
    // WGSL is the browser's form of a module, so only a browser's host scans one. A native program embeds SPIR-V
    // alone - the build's native-WGSL check refuses a program that carries a WGSL entry attribute anywhere in it, and
    // the WGSL scan's own search text is that attribute - so on a native host the scan is not compiled at all, and a
    // module that is not SPIR-V has no entry point this host can read.
    const modules_may_be_wgsl: bool = host.is_browser;
    if (modules_may_be_wgsl) {
        return scanWgslEntryPoints(module, kernel_name);
    }
    const no_entry_points: EntryPoints = .{ .count = 0, .has_name = false };
    return no_entry_points;
}

/// Independent host<->WGSL binding cross-check. Returns the first binding the
/// kernel's WGSL DECLARES and REFERENCES in its body whose number is NOT in
/// `bound` (the binding numbers the host actually put in the layout), or null
/// when the layout covers every used binding.
///
/// This is deliberately NOT the `kbuf_<field>` usage scan that builds the
/// layout - it keys on each binding's declared var name and matches by binding
/// NUMBER, so a disagreement between the two is precisely the host<->WGSL drift
/// that otherwise surfaces only as Dawn's opaque "Binding doesn't exist"
/// cascade at pipeline creation. Catching it here names the kernel + binding.
fn unboundUsedBinding(wgsl: []const u8, bound: []const u32) ?WgslBinding {
    const tag: []const u8 = "@binding(";
    var it = splitScalar(u8, wgsl, '\n');
    while (it.next()) |line| {
        const bpos: usize = indexOf(u8, line, tag) orelse continue;
        const after: []const u8 = line[bpos + tag.len ..];
        const close: usize = indexOfScalar(u8, after, ')') orelse continue;
        const num: u32 = parseInt(u32, after[0..close], 10) catch continue;
        const name: []const u8 = wgslDeclName(line) orelse continue;
        // Used = its declared name appears on some line that is NOT itself a
        // binding declaration (every kernel declares ALL bindings at module
        // scope; only the body lines are real uses).
        var used: bool = false;
        var bit = splitScalar(u8, wgsl, '\n');
        while (bit.next()) |bline| {
            if (indexOf(u8, bline, tag) != null) {
                continue;
            }
            if (wgslRefsName(bline, name)) {
                used = true;
                break;
            }
        }
        if (!used) {
            continue;
        }
        var covered: bool = false;
        for (bound) |b| {
            if (b == num) {
                covered = true;
                break;
            }
        }
        if (!covered) {
            return .{ .num = num, .name = name };
        }
    }
    return null;
}

/// The most workgroups one dimension of a dispatch may count: WebGPU's `maxComputeWorkgroupsPerDimension` and the least
/// Vulkan guarantees (`maxComputeWorkGroupCount`).
const max_workgroups_per_dimension: u32 = 65535;

/// A dispatch's grid of workgroups: `x` along a row, `y` rows.
const DispatchGrid = struct {
    x: u32,
    y: u32,
};

/// The grid for `workgroups` workgroups: one row when they fit, else rows of `max_workgroups_per_dimension` - only
/// for a module that recovers its index from the rows (`kompute.Config.large_dispatch`; `run` refuses the others).
fn dispatchGrid(workgroups: u32) DispatchGrid {
    if (workgroups <= max_workgroups_per_dimension) {
        const one_row: DispatchGrid = .{ .x = workgroups, .y = 1 };
        return one_row;
    }
    const rows: u32 = @divCeil(workgroups, max_workgroups_per_dimension);
    const grid: DispatchGrid = .{ .x = max_workgroups_per_dimension, .y = rows };
    return grid;
}

/// The bytes one element of a storage array takes on a GPU: a vector's numbers without a gap, a vector of three as much
/// as one of four. Any other type is laid out alike on both sides.
fn gpuSizeOf(comptime Element: type) usize {
    return switch (@typeInfo(Element)) {
        .vector => |vector| (if (vector.len == 3) 4 else vector.len) * @sizeOf(vector.child),
        else => @sizeOf(Element),
    };
}

test "compute_host: a vector takes the same bytes here as on a GPU" {
    try expectEqual(@as(usize, 8), gpuSizeOf(Vec2));
    try expectEqual(@as(usize, 16), gpuSizeOf(Vec3));
    try expectEqual(@as(usize, 16), gpuSizeOf(Vec));
    try expectEqual(@as(usize, 4), gpuSizeOf(u32));
    // What `initGpu` refuses to compile without. It holds for whatever LLVM compiles, and build.zig has LLVM compile
    // every program with kernels. Zig's own x86-64 backend takes 16 bytes for two f32, and it compiles these tests on
    // Windows (`fastTestsLlvm`): there `-Dtest-llvm=true` runs this part.
    const compiled_by_llvm: bool = builtin.zig_backend == .stage2_llvm;
    if (compiled_by_llvm) {
        inline for (.{ Vec2, @Vector(2, u32), Vec3, Vec }) |Element| {
            try expectEqual(gpuSizeOf(Element), @sizeOf(Element));
        }
    }
}

test "compute_host: a module's entry points are read from SPIR-V and from WGSL" {
    // A SPIR-V module of the header and one OpEntryPoint (GLCompute, function id 1, the name "alpha" in two words).
    const words = [_]u32{
        0x07230203,     0x00010500, 0, 2,          0,
        (5 << 16) | 15, 5,          1, 0x68706c61, 0x00000061,
    };
    var spirv_bytes: [words.len * 4]u8 = undefined;
    for (words, 0..) |value, index| {
        writeInt(u32, spirv_bytes[index * 4 ..][0..4], value, .little);
    }
    const spirv_alpha: EntryPoints = scanEntryPoints(&spirv_bytes, "alpha");
    try expectEqual(@as(usize, 1), spirv_alpha.count);
    try expect(spirv_alpha.has_name);
    try expect(!scanEntryPoints(&spirv_bytes, "beta").has_name);
    // WGSL with a helper and one entry point: only the `@compute` function counts. The WGSL scan is called by its own
    // name: `scanEntryPoints` reaches it on a browser's host alone, and this test runs on a native one as well.
    const wgsl: []const u8 =
        \\fn helper(value: f32) -> f32 { return value; }
        \\@compute @workgroup_size(64)
        \\fn alpha(@builtin(global_invocation_id) id: vec3<u32>) {}
    ;
    const wgsl_alpha: EntryPoints = scanWgslEntryPoints(wgsl, "alpha");
    try expectEqual(@as(usize, 1), wgsl_alpha.count);
    try expect(wgsl_alpha.has_name);
    try expect(!scanWgslEntryPoints(wgsl, "helper").has_name);
    // The one entry `scanEntryPoints` gives both forms: it reads WGSL where a module may be WGSL, and nowhere else.
    const dispatched_count: usize = scanEntryPoints(wgsl, "alpha").count;
    const expected_dispatched_count: usize = if (host.is_browser) 1 else 0;
    try expectEqual(expected_dispatched_count, dispatched_count);
}

test "compute_host: a large dispatch spreads over rows of at most 65,535 workgroups" {
    const small: DispatchGrid = dispatchGrid(10);
    try expectEqual(@as(u32, 10), small.x);
    try expectEqual(@as(u32, 1), small.y);
    const full_row: DispatchGrid = dispatchGrid(65535);
    try expectEqual(@as(u32, 1), full_row.y);
    const two_rows: DispatchGrid = dispatchGrid(78125);
    try expectEqual(@as(u32, 65535), two_rows.x);
    try expectEqual(@as(u32, 2), two_rows.y);
    const covered: u64 = @as(u64, two_rows.x) * two_rows.y;
    try expect(covered >= 78125);
}

/// A FIELD'S GPU BUFFER, LENT by one pipe to another (`Compute.lendField`, `Compute.initGpuBorrowing`): the buffer, its
/// bytes, and the owner's count of loans still out, which the borrower decrements when it is done. One copy of the
/// data serves two kernel modules, with no upload or copy between them:
///
///     owner pipe      field `ring`          ----+
///                                               |   the same GPU buffer, bound by both pipes
///     borrower pipe   field `observations`  <---+
///
/// The owner must outlive every borrower (its `deinit` asserts that every loan came back), and must not move while it
/// lends: the loan points at its count.
pub const FieldLoan = struct {
    buffer: wgpu.BufferHandle,
    bytes: u64,
    owner_loans: *u32,
};

/// A FIELD's BUFFER ON THE DEVICE (`Compute.deviceField`): what a buffer-to-buffer copy between two pipelines needs.
pub const DeviceField = struct {
    device: wgpu.DeviceHandle,
    queue: wgpu.QueueHandle,
    buffer: wgpu.BufferHandle,
    bytes: u32,
};

/// ONE COPY BETWEEN TWO PIPELINES ON ONE DEVICE: `byte_count` bytes from `source` at `source_byte` into `destination`
/// at `destination_byte`, recorded and submitted on their queue - after every dispatch submitted before it, since one
/// queue runs its submissions in order (call it after the source's work is submitted, not inside an open batch). How
/// experience goes from the physics to the learner without leaving the GPU. Both fields on one device and one queue;
/// WebGPU wants the offsets and the size in multiples of 4 bytes, and both ranges inside their buffers.
pub fn copyFieldBetween(
    source: DeviceField,
    source_byte: u32,
    destination: DeviceField,
    destination_byte: u32,
    byte_count: u32,
) void {
    const same_device: bool = source.device == destination.device and source.queue == destination.queue;
    assertf(same_device, @src(), "copyFieldBetween: the two fields live on different devices or queues", .{});
    const aligned: bool = source_byte % 4 == 0 and destination_byte % 4 == 0 and byte_count % 4 == 0;
    assertf(aligned, @src(), "copyFieldBetween: offsets and size must be multiples of 4 bytes", .{});
    const fits: bool = source_byte + byte_count <= source.bytes and destination_byte + byte_count <= destination.bytes;
    assertf(fits, @src(), "copyFieldBetween: {d} bytes overrun a field", .{byte_count});
    const encoder: wgpu.CommandEncoderHandle = wgpu.createCommandEncoder(source.device);
    wgpu.copyBufferToBuffer(encoder, source.buffer, source_byte, destination.buffer, destination_byte, byte_count);
    const commands: wgpu.CommandBufferHandle = wgpu.finishCommandEncoder(encoder);
    wgpu.queueSubmit(source.queue, commands);
}

/// HOW A PIPE's TIME ON THE GPU IS MEASURED (`Compute.enableTimings`).
pub const TimingOptions = struct {
    /// The marks a pipe may write between two reads (`Compute.readTimings`): the timestamps its pool holds. The
    /// segments of one submission share the marks between them, so n segments in a submission are n + 1 marks.
    mark_capacity: u32 = 8192,
    /// A segment per dispatch, so that a read tells each kernel's time: a mark between every two dispatches. Off, a
    /// segment runs for as long as the phase stays the same within a submission.
    per_dispatch: bool = false,
};

/// WHAT ONE READ OF A PIPE's TIMINGS COVERED (`Compute.readTimings`).
pub const TimingsRead = struct {
    /// The segments timed, and the dispatches no segment covered - the marks had run out.
    segments: u32 = 0,
    untimed_dispatches: u32 = 0,
    /// The device's clock at the read's first mark and at its last, in ticks, with what turns ticks into time: a
    /// tick's nanoseconds and how many of a tick count's bits the clock keeps before it wraps. Every pipe of one
    /// device reads the same clock.
    first_tick: u64 = 0,
    last_tick: u64 = 0,
    tick_nanoseconds: f64 = 0,
    valid_bits: u32 = 0,
};

/// The ticks from `earlier` to `later` on a clock that keeps `valid_bits` bits of its count (`TimingsRead`): their
/// difference within those bits, so a clock that wrapped once between the two still gives the ticks between them.
pub fn ticksBetween(
    earlier: u64,
    later: u64,
    valid_bits: u32,
) u64 {
    const difference: u64 = later -% earlier;
    const keeps_every_bit: bool = valid_bits >= 64;
    if (keeps_every_bit) {
        return difference;
    }
    const kept_bits: u6 = @intCast(valid_bits);
    const kept_mask: u64 = (@as(u64, 1) << kept_bits) - 1;
    return difference & kept_mask;
}

/// THE SPAN OF SEVERAL PIPES' TIMINGS ON ONE DEVICE's CLOCK, in microseconds: from the earliest first mark among
/// `reads` to the latest last mark - zero when none of them timed a segment. Every segment of every read lies inside
/// it, and no two segments overlap - one queue runs its submissions one after another - so the reads' segment times
/// add up to at most this span: what is left of it is the time the device spent between segments, waiting for the
/// host. The reads cover less than half the clock's wrap, as a training round does on any device.
pub fn timingsSpanMicroseconds(reads: []const TimingsRead) f64 {
    // The first read that timed anything gives the origin; every other mark is placed after or before it.
    const origin: TimingsRead = for (reads) |read| {
        if (read.segments > 0) {
            break read;
        }
    } else return 0;
    const valid_bits: u32 = origin.valid_bits;
    const half_wrap: u64 = ticksBetween(0, zm.maxInt(u64), valid_bits) / 2;
    // Ticks before the origin's first mark, and ticks after it, over every read.
    var ticks_before: u64 = 0;
    var ticks_after: u64 = 0;
    for (reads) |read| {
        if (read.segments == 0) {
            continue;
        }
        const first_after_origin: u64 = ticksBetween(origin.first_tick, read.first_tick, valid_bits);
        const starts_before_origin: bool = first_after_origin > half_wrap;
        if (starts_before_origin) {
            const first_before_origin: u64 = ticksBetween(read.first_tick, origin.first_tick, valid_bits);
            ticks_before = @max(ticks_before, first_before_origin);
        }
        const last_after_origin: u64 = ticksBetween(origin.first_tick, read.last_tick, valid_bits);
        const ends_after_origin: bool = last_after_origin <= half_wrap;
        if (ends_after_origin) {
            ticks_after = @max(ticks_after, last_after_origin);
        }
    }
    const span_ticks: f64 = _f64(ticks_before) + _f64(ticks_after);
    return span_ticks * origin.tick_nanoseconds / 1000.0;
}

/// A SHARE OF THE MACHINE: how a long computation on the GPU - a night's training - leaves the device to the rest of
/// the machine's work, and to its user.
///
/// A GPU runs one program's work at a time, or close to it: while a submission of compute dispatches runs, the
/// desktop's drawing and every other program's work wait their turn or share what is left of the device. A program
/// that keeps the queue full takes the whole device, for as long as it runs. A share below one makes it take turns:
/// after each submission of dispatches the pipe waits for the device to finish it - blocked in the driver until the
/// device signals, rather than polling in a loop of its own (`wgpu.queueWaitIdle`) - then rests, the device left to
/// others, as long as the share asks:
///
///     rest = work x (1 - share) / share
///
///     share 1     |work|work|work|work|work|work|        nothing waits, nothing rests: as without a share
///     share 0.5   |work|    |work|    |work|    |        busy half the time, in turns one submission long
///     share 0.25  |work|            |work|            |  three times as long resting as working
///
/// The rests are owed and paid in sleeps, and a sleep is rarely exactly as long as asked: Windows' timer ticks every
/// 15.6 ms unless a program asks for finer, and a sleep of 3 ms then lasts a whole tick. So what is owed is a
/// balance. Each submission adds its rest; each sleep takes off what it really lasted; a sleep that overran leaves a
/// credit, which the next submissions spend, working without a sleep until the balance is owed again. Over many
/// submissions the device's share comes out as asked, whatever the timer. The credit is capped
/// (`most_credit_ms`): a long overrun - the program descheduled in its sleep - must not buy a long stretch of work
/// without rest.
///
/// One value serves every pipe of a program (`Compute.shareMachine`): they submit to one queue, and the device's
/// time is theirs together. Its totals say what the share costs: the device's time on the submissions, as waited
/// for, and the time slept. A program whose schedules should follow the work done rather than the hours passed - a
/// trainer's curriculum, its time limits - leaves the slept time out of its clock.
///
/// The share rests the device; the program's other demands are its own to limit - the cores its threads take, its
/// priority among the machine's programs. Native only: a browser's thread cannot wait for its GPU.
pub const MachineShare = struct {
    /// The share of the device's time the program takes, in (0, 1].
    share: f32 = 1,
    /// The `Io` the rests sleep on: kept here because the rests happen inside the pipes' submissions, which do no
    /// other I/O and take no `Io` of their own.
    io: Io,
    /// The most credit kept from sleeps that overran, in milliseconds: two of Windows' default timer ticks.
    most_credit_ms: f64 = 32,
    /// The rest owed, in milliseconds: positive when a sleep is due, negative while a credit lasts - never below
    /// `-most_credit_ms`.
    owed_ms: f64 = 0,
    /// The device's time on the submissions, from each submission to the end of the wait for it, and the time slept;
    /// in milliseconds, since the share began.
    worked_ms: f64 = 0,
    slept_ms: f64 = 0,

    /// Whether the share leaves the device any rest. A share of 1 does nothing at all: a pipe given one submits and
    /// goes on, its work overlapping the host's.
    pub fn rests(machine_share: *const MachineShare) bool {
        return machine_share.share < 1;
    }

    /// AFTER A SUBMISSION, made at `submitted_at_ms` (`wgpu.nowMs`) on `queue`: the wait for the device to finish
    /// it, then the rest the balance owes.
    pub fn afterSubmission(
        machine_share: *MachineShare,
        queue: wgpu.QueueHandle,
        submitted_at_ms: f64,
    ) void {
        wgpu.queueWaitIdle(queue);
        const finished_at_ms: f64 = wgpu.nowMs();
        const work_ms: f64 = finished_at_ms - submitted_at_ms;
        machine_share.worked_ms += work_ms;
        const share: f64 = machine_share.share;
        const rest_per_work: f64 = (1.0 - share) / share;
        machine_share.owed_ms += work_ms * rest_per_work;
        if (machine_share.owed_ms <= 0) {
            return;
        }
        const owed_microseconds: i64 = @ceil(machine_share.owed_ms * 1000.0);
        const rest: Io.Duration = .fromMicroseconds(owed_microseconds);
        // lint:off catch-suppression: a rest cut short is paid by what it lasted, as any sleep's
        machine_share.io.sleep(rest, .awake) catch {};
        const slept_ms: f64 = wgpu.nowMs() - finished_at_ms;
        machine_share.slept_ms += slept_ms;
        machine_share.owed_ms = @max(machine_share.owed_ms - slept_ms, -machine_share.most_credit_ms);
    }
};

pub fn Compute(comptime M: type) type {
    comptime {
        if (!@hasDecl(M, "config")) {
            @compileError("Compute(M): M needs a `config` (kompute.Config)");
        }
        if (!@hasDecl(M, "Buffers") or !@hasDecl(M, "Params") or !@hasDecl(M, "g")) {
            @compileError("Compute(M): M needs `Buffers`, `Params`, and `g = kompute.Globals(@This())`");
        }
        // A WGSL uniform block is std140-laid-out: its size is rounded up to a
        // multiple of 16 bytes on the GPU. If the host's Params isn't already a
        // multiple of 16, the host and shader disagree on the struct's size and
        // every field past the mismatch reads garbage on-device - a miserable,
        // silent bug. Catch it at build time and say exactly how to fix it.
        if (@sizeOf(M.Params) % 16 != 0) {
            @compileError(std.fmt.comptimePrint(
                "Compute(M): @sizeOf({s}.Params) == {d}, which is not a multiple of 16. " ++
                    "WGSL uniform blocks are std140-aligned (16 bytes), so a non-16 Params " ++
                    "silently mismatches the GPU and you read garbage. Pad it to a multiple " ++
                    "of 16 with a trailing `_pad: [N]u32 = .{{...}}` field.",
                .{ @typeName(M), @sizeOf(M.Params) },
            ));
        }
    }

    return struct {
        const Self = @This();
        const Buffers = M.Buffers;
        const Params = M.Params;
        pub const Field = meta.FieldEnum(Buffers);
        /// Whether the module names its kernels (`M.kernels`, the list its device module is compiled with). A module
        /// that does not - an example whose build lists its entries itself - runs without counts.
        const counts_dispatches: bool = @hasDecl(M, "kernels");
        /// The module's native kernels (`nativeKernelNames`): a GPU pipe not given them by `initGpu` never runs them.
        const native_kernel_names: []const [:0]const u8 = nativeKernelNames(M);
        /// Whether a kernel of the module may have a stand-in (`standIn`): only where the module names its kernels,
        /// native ones among them.
        const has_stand_ins: bool = counts_dispatches and native_kernel_names.len > 0;
        /// Whether this build of the module has its CPU TWIN (`M.cpu_twin`; a module that does not say has one): its
        /// buffers as static arrays in the program, its kernels as host functions - what the `.cpu` and `.worker`
        /// backends run on. A GPU program whose buffers are large leaves it out: the arrays are part of the program's
        /// image, and Windows refuses to start an image near 2 GB. Without the twin those two backends are compiled
        /// out - nothing here then reads the arrays, so the program does not hold them - and `initCpu` and
        /// `initWorker` are compile errors.
        const has_cpu_twin: bool = !@hasDecl(M, "cpu_twin") or M.cpu_twin;

        backend: Backend = .cpu,
        params: Params = undefined,
        /// The phase the next dispatches are timed under (`setPhase`, `enableTimings`): a number of the caller's own
        /// meaning.
        phase: u32 = 0,
        /// How many times each of the module's kernels has been dispatched on this pipe, by its place in
        /// `M.kernels` and then among its native kernels (`kernelIndex`): what a test reads to know which kernels a
        /// run really sent to its device - a check on a CPU twin alone proves nothing about a GPU.
        dispatch_counts: [if (counts_dispatches) M.kernels.len + native_kernel_names.len else 0]u32 = @splat(0),
        /// STAND-INS (`standIn`): for each of the module's own kernels, the native kernel this pipe runs in its place -
        /// by its place among every kernel (`kernelIndex`) - or none.
        stand_ins: [if (has_stand_ins) M.kernels.len else 0]?u16 = @splat(null),
        /// Element count for slicing variable-length fields on READBACK (e.g.
        /// `num_particles`). Set once after init. This is no longer the dispatch
        /// width - that's the explicit `n` in `run(name, n)`. readLatest clamps to
        /// `@min(element_count, field.len)`, so fixed-size fields (grid_counts,
        /// cell_start) still slice to their own length, not the particle count.
        element_count: u32 = 0,
        gpu: ?Gpu = null,
        worker: ?Worker = null,

        /// The `.worker` backend's state - deliberately the same shape as `Gpu`'s.
        ///
        /// The MIRROR is the important part, and it is the reason a `.cpu` pipe and a
        /// `.worker` pipe do not stomp each other. `M.g.B` is a module-level SINGLETON
        /// (kompute declares `pub var B: Buffers`), so if the worker's result landed
        /// there it would overwrite whatever the CPU backend had just computed. The GPU
        /// arm already solved this by reading back into a heap mirror; the worker does
        /// exactly the same, and inherits the same independence.
        const Worker = struct {
            gpa: Allocator,
            /// One job at a time. Two in flight would both write into `mirror`, and the
            /// loser's result would be silently discarded.
            job: jobs.Job = .{},
            mirror: *Buffers,
            have_read: bool = false,
        };

        /// The kernels whose pipelines wait for their first dispatch (`PipelinesMade.at_first_dispatch`): each one's
        /// bind group layout and pipeline layout, made with the pipe, and its source - parallel to the pipe's kernels.
        const WaitingPipelines = struct {
            bind_group_layouts: []wgpu.BindGroupLayoutHandle,
            pipeline_layouts: []wgpu.PipelineLayoutHandle,
            sources: [][]const u8,
            /// Whether the layouts stay when their pipelines are made, until the pipe's `deinit`: on a pipe sized at
            /// run time (`initGpuSized`), whose bind groups are made again when a field is resized - with the very
            /// layouts their pipelines were made with.
            layouts_stay: bool,

            /// Kernel `kernel`'s layouts released, now that its pipeline is made - unless they stay.
            fn releaseLayouts(kept: *const WaitingPipelines, kernel: usize) void {
                if (kept.layouts_stay) {
                    return;
                }
                wgpu.destroyBindGroupLayout(kept.bind_group_layouts[kernel]);
                wgpu.destroyPipelineLayout(kept.pipeline_layouts[kernel]);
            }
        };

        const Gpu = struct {
            gpa: Allocator,
            dev: wgpu.DeviceHandle,
            queue: wgpu.QueueHandle,
            field_bufs: [field_count]wgpu.BufferHandle,
            /// How many elements each field's buffer holds (`lengthOf`).
            field_lengths: [field_count]usize,
            uniform: wgpu.BufferHandle,
            /// The readback's staging buffer, and its size in bytes. A `.ranges` module's is made at `staging_bytes`
            /// with the pipe; a mirror's at its first readback, at the size of the fields' packed prefixes
            /// (`ensureMirrorStaging`) - none until then.
            staging: wgpu.BufferHandle,
            staging_size: u32,
            /// One compute pipeline per installed kernel, parallel to
            /// `kernel_names`. Heap-sized to the kernel count, so there is no
            /// fixed cap to overflow - the old fixed array's overflow assert
            /// could constant-fold to a trap and DCE this whole registry in
            /// ReleaseSmall (the shaders silently vanished); that footgun is gone.
            pipelines: []wgpu.ComputePipelineHandle,
            /// Whether some pipeline may still be compiling in the background (`PipelinesMade.in_the_background`): set
            /// when the pipe is made so, cleared by `pipelineProgress` once every pipeline is ready. No kernel is
            /// dispatched while it is set.
            pipelines_pending: bool = false,
            /// A pipe whose pipelines are made at their first dispatch (`PipelinesMade.at_first_dispatch`): each
            /// kernel's layouts and source until its pipeline is made.
            waiting: ?WaitingPipelines = null,
            kernel_names: [][]const u8,
            /// One bind group PER KERNEL, parallel to `pipelines`. Each binds
            /// only the fields its kernel uses (+ the uniform), so a kernel that
            /// touches one buffer doesn't drag in all ten - the change that keeps
            /// every kernel under the portable storage-buffer limit. `run` sets
            /// the bind group for the kernel it's dispatching (in a batch, that
            /// means per dispatch, since adjacent kernels differ).
            bind_groups: []wgpu.BindGroupHandle,
            /// Introspection metadata for `describe()` (a debug aid). The global
            /// binding number assigned to each Buffers field + the uniform, the
            /// per-kernel set of fields actually bound, and the last dispatch
            /// width each kernel ran at. Cheap to keep; only read by describe().
            bindings: [field_count]u32,
            uniform_binding: u32,
            kernel_used: [][field_count]bool,
            kernel_last_n: []u32,
            /// An open batch: while set, each `run` encodes its dispatch into this
            /// one compute pass instead of submitting a fresh encoder per call.
            /// WebGPU guarantees a storage write from dispatch N is visible to
            /// dispatch N+1 within a single pass, so this is equivalent to
            /// per-dispatch submits - it just collapses a frame's many submits
            /// into one.
            batch_enc: wgpu.CommandEncoderHandle = .invalid,
            batch_pass: wgpu.ComputePassEncoderHandle = .invalid,
            /// The Params recorded at `beginBatch`. `endBatch` asserts
            /// `self.params` still equals this - the uniform is written ONCE at
            /// beginBatch, so params changed afterward never reach the GPU; this
            /// catches that silent-stale trap by name.
            batch_params: Params = undefined,
            /// The Params value currently resident in `uniform`, or null if never
            /// written. Guards against re-uploading identical params: dependent
            /// kernels run as separate un-batched dispatches share one params
            /// value, and re-writing it each dispatch is a same-frame buffer
            /// clobber (queue timeline keeps only the last write). Deduping keeps
            /// a single write while preserving the per-dispatch submit barriers.
            uniform_synced: ?Params = null,
            /// -- RECORDING (`beginRecording` .. `submitRecording`) --
            /// The open encoder every recorded dispatch goes into; the params TABLE (a GPU buffer
            /// its slots are uploaded to in ONE write, and copied from into `uniform` before each
            /// dispatch, on the GPU timeline); its CPU side; and the slots used.
            rec_enc: wgpu.CommandEncoderHandle = .invalid,
            rec_table: wgpu.BufferHandle = .invalid,
            rec_slots: []Params = &.{},
            rec_count: u32 = 0,
            /// Where the open recording's slots start: the table is a RING across recordings, so
            /// two recordings in one frame never write the same bytes of it (see `flushRecording`).
            rec_base: u32 = 0,
            /// The recording's open pass: the dispatches that share the last slot's params go into it.
            rec_pass: wgpu.ComputePassEncoderHandle = .invalid,
            read: wgpu.BufferRead = .invalid,
            have_read: bool = false,
            /// How many dispatches have been submitted, and how many are reflected in
            /// `mirror`. **The difference is what a caller needs and could not ask for.**
            ///
            /// `readLatest` polls: it returns `null` until a copy completes, then the mirror's
            /// contents. What it could never say is WHICH dispatch those contents came from -
            /// so a caller that dispatched row N and got data back had no way to know whether
            /// it was row N's or row N-1's still in flight.
            ///
            /// The zimrnum sweep worked around that with six fixed settle frames per row, a
            /// number that had already been wrong twice (three failed at 91 rows, and the
            /// symptom was another row's data arriving as `inf` against a zero bar). Six was
            /// chosen from the time budget rather than from a measurement, which the comment
            /// there says out loud.
            ///
            /// A counter replaces the guess. `readGeneration()` is the dispatch number the
            /// mirror holds; a caller compares it against its own and knows exactly when the
            /// data is its own - no waiting longer than necessary, and no reading too early.
            submitted: u64 = 0,
            mirrored: u64 = 0,
            /// The dispatch count at the moment the in-flight copy was encoded.
            copy_at: u64 = 0,
            /// Whether the copy in flight was encoded before an upload that replaced what it copies
            /// (`discardReadback`): when it lands it is released unread, and the next copy - encoded
            /// after the upload - is the first the mirror takes.
            discard_copy_in_flight: bool = false,
            /// Bytes the in-flight copy packs into `staging` (each field's first
            /// `element_count` elements, back to back), and that `element_count`.
            read_bytes: u32 = 0,
            read_count: usize = 0,
            /// Heap-allocated CPU readback buffer (the whole Buffers struct).
            /// Heap, NOT inline-by-value: Buffers can be megabytes (20k particles
            /// here ~ 1.3 MB), and an inline field makes the whole Compute value
            /// that large - a by-value `initGpu` return then overflows the wasm
            /// shadow stack in debug (release elides the copy, so it only crashes
            /// in debug). Allocated in initGpu, freed in deinit.
            /// None for a `.ranges` module (`kompute.Readback`), which reads with `readRange` instead.
            mirror: ?*Buffers,
            /// TIMINGS (`enableTimings`): the pipe's marks and segments - null for a pipe that times nothing.
            timing: ?Timing = null,
            /// LENDING (`lendField`, `initGpuBorrowing`): how many of this pipe's buffers other pipes still borrow,
            /// and per field the loan count of the pipe this one borrowed it from - null for a buffer of its own.
            loans_out: u32 = 0,
            borrowed_from: []?*u32 = &.{},
            /// THE MACHINE's SHARE this pipe keeps to (`shareMachine`): each submission of dispatches waited for and
            /// followed by the device's rest. Null for a pipe that runs flat out.
            machine_share: ?*MachineShare = null,

            /// KERNEL `kernel`'s PIPELINE, made now if it waits for its first dispatch (`WaitingPipelines`): its
            /// module made from its source, the pipeline made in the call with the layout kept for it, then the
            /// module and the layouts released - as a pipe made `in_the_call` does for every kernel in its `init`.
            fn pipelineOf(gp: *Gpu, kernel: usize) wgpu.ComputePipelineHandle {
                const made: wgpu.ComputePipelineHandle = gp.pipelines[kernel];
                if (made != .invalid) {
                    assertf(
                        wgpu.computePipelineState(made) == .ready,
                        @src(),
                        "run: kernel '{s}' dispatched before its background pipeline was ready (prepareKernel)",
                        .{gp.kernel_names[kernel]},
                    );
                    return made;
                }
                const kept: WaitingPipelines = gp.waiting orelse return made;
                const name: []const u8 = gp.kernel_names[kernel];
                const module: wgpu.ShaderModuleHandle = wgpu.createShaderModuleWgsl(gp.dev, kept.sources[kernel], name);
                assertf(module != .invalid, @src(), "kernel '{s}': WGSL module failed to compile", .{name});
                const pipeline_layout: wgpu.PipelineLayoutHandle = kept.pipeline_layouts[kernel];
                const pipeline: wgpu.ComputePipelineHandle =
                    wgpu.createComputePipeline(gp.dev, pipeline_layout, module, name, name);
                assertf(pipeline != .invalid, @src(), "kernel '{s}': compute pipeline failed to build", .{name});
                gp.pipelines[kernel] = pipeline;
                kept.releaseLayouts(kernel);
                wgpu.destroyShaderModule(module);
                return pipeline;
            }

            /// KERNEL `kernel`'s BIND GROUP WITH THESE BUFFERS, one for each field: on a pipe whose layouts stay
            /// (`WaitingPipelines.layouts_stay`), when a field is resized. The caller puts it in the old one's place.
            fn makeBindGroup(
                gp: *const Gpu,
                kernel: usize,
                field_bufs: *const [field_count]wgpu.BufferHandle,
            ) Allocator.Error!wgpu.BindGroupHandle {
                var entries: [field_count + 1]gpu.BindGroupEntry = undefined;
                entries[0] = .{ .binding = gp.uniform_binding, .resource = .{ .buffer = .{ .handle = gp.uniform } } };
                var entry_count: usize = 1;
                for (gp.bindings, field_bufs, gp.kernel_used[kernel]) |binding, buffer, is_used| {
                    if (is_used) {
                        entries[entry_count] = .{
                            .binding = binding,
                            .resource = .{ .buffer = .{ .handle = buffer } },
                        };
                        entry_count += 1;
                    }
                }
                const encoded: []const u8 = try gpu.encodeBindGroupEntries(gp.gpa, entries[0..entry_count]);
                defer gp.gpa.free(encoded);
                const layout: wgpu.BindGroupLayoutHandle = gp.waiting.?.bind_group_layouts[kernel];
                return wgpu.createBindGroup(gp.dev, layout, encoded, gp.kernel_names[kernel]);
            }
        };

        pub fn ElemOf(comptime field: Field) type {
            return meta.Elem(meta.fieldInfo(Buffers, field).type);
        }

        /// How many elements field `field` holds: its array's length, read off the type, so that nothing outside the
        /// twin's own backends refers to the twin's arrays (`has_cpu_twin`).
        fn fieldLength(comptime field: Field) usize {
            const FieldArray: type = meta.fieldInfo(Buffers, field).type;
            return @typeInfo(FieldArray).array.len;
        }

        /// HOW MANY ELEMENTS EACH FIELD HOLDS, one number a field and none left out: what a pipe sized at run time is
        /// made with (`initGpuSized`).
        pub const FieldLengths = std.enums.EnumFieldStruct(Field, usize, null);

        /// How many elements field `field` holds on this pipe: as many as its buffer was made for on a pipe sized at
        /// run time (`initGpuSized`, `resize`), as many as its array declares on every other - and on the CPU
        /// twin, whose arrays are the module's own.
        pub fn lengthOf(self: *const Self, comptime field: Field) usize {
            if (self.backend != .gpu) {
                return comptime fieldLength(field);
            }
            return self.gpu.?.field_lengths[comptime fieldIndex(@tagName(field))];
        }

        /// HOW LONG A GPU PIPE's BUFFERS ARE: as their arrays declare, or as the caller chose when it ran
        /// (`initGpuSized`).
        const Sizes = union(enum) {
            declared,
            chosen: FieldLengths,

            fn lengthOf(self: Sizes, comptime field: Field) usize {
                return switch (self) {
                    .declared => comptime fieldLength(field),
                    .chosen => |lengths| @field(lengths, @tagName(field)),
                };
            }
        };

        /// The most elements field `field` may ever hold on a GPU: what the module says (`M.longest_lengths`, a
        /// number for each field), else its array's length. Natively the compiled kernels carry the length of each
        /// array, and an index past it is undefined, whatever buffer is bound. So a module that grows declares its
        /// longest arrays where it is compiled for the GPU - a length in a type takes no memory - and shorter ones
        /// for its CPU twin, whose arrays are real.
        fn longestLength(comptime field: Field) usize {
            const names_its_longest: bool = @hasDecl(M, "longest_lengths");
            return if (names_its_longest) @field(M.longest_lengths, @tagName(field)) else fieldLength(field);
        }

        /// Why a field cannot have the length asked for: none at all, more than the module allows (`longestLength`),
        /// or more bytes than the device binds as one buffer.
        pub const LengthError = error{ FieldEmpty, FieldTooLong, FieldTooLargeForDevice };

        /// Whether field `field` may hold `length` elements on a device that takes a field of at most `most_bytes`
        /// (`LengthError`).
        fn checkLength(
            comptime field: Field,
            length: usize,
            most_bytes: u64,
        ) LengthError!void {
            if (length == 0) {
                return LengthError.FieldEmpty;
            }
            const longest: usize = comptime longestLength(field);
            if (length > longest) {
                return LengthError.FieldTooLong;
            }
            if (@as(u64, length) * @sizeOf(ElemOf(field)) > most_bytes) {
                return LengthError.FieldTooLargeForDevice;
            }
        }

        /// Whether `dev` can hold every field as long as `lengths` says (`LengthError`).
        fn checkLengths(lengths: FieldLengths, dev: wgpu.DeviceHandle) LengthError!void {
            // A kernel binds a field's buffer whole: the device limits both the buffer and the binding.
            const capabilities: wgpu.DeviceCapabilities = wgpu.deviceCapabilities(dev);
            const most_bytes: u64 = @min(capabilities.max_storage_buffer_binding_size, capabilities.max_buffer_size);
            inline for (buffer_field_names) |name| {
                try checkLength(@field(Field, name), @field(lengths, name), most_bytes);
            }
        }

        /// CPU backend: zero GPU resources, instant. The kernel module's globals
        /// (`M.g.B` / `M.g.P`) ARE the storage - upload writes them, run loops.
        pub fn initCpu() Self {
            if (comptime !has_cpu_twin) {
                @compileError("Compute(" ++ @typeName(M) ++ ").initCpu: this build of the module has no CPU twin " ++
                    "(its `cpu_twin` is false); a program without one measures a layout with `initMeasure`");
            }
            return .{ .backend = .cpu };
        }

        /// A pipe that runs nothing (`Backend.measure`): every upload and dispatch ignored, nothing read back - a range
        /// read gives zeros, the latest readback none. What a program with neither a device nor a CPU twin builds a
        /// learner on to measure the buffers it needs (`geno_trainer --layout`).
        pub fn initMeasure() Self {
            return .{ .backend = .measure };
        }

        /// The same kernel, on a Web Worker: a compute fallback that does not freeze the
        /// frame. Needs an allocator (the GPU path does too) for the readback mirror and
        /// the job's payload.
        ///
        /// Where workers are unavailable - on the host, or in a sandboxed iframe that
        /// refuses `new Worker()` - `zimr.jobs` runs the kernel INLINE instead, so this
        /// backend still produces the right answer everywhere. It just blocks, exactly as
        /// `.cpu` would have.
        pub fn initWorker(gpa: Allocator) !Self {
            if (comptime !has_cpu_twin) {
                @compileError("Compute(" ++ @typeName(M) ++ ").initWorker: this build of the module has no CPU twin " ++
                    "(its `cpu_twin` is false), which a worker runs");
            }
            comptime {
                if (!@hasDecl(M, "kernels")) {
                    @compileError("Compute(" ++ @typeName(M) ++ ").initWorker: the .worker backend needs\n" ++
                        "    pub const kernels = [_][:0]const u8{ \"yourKernel\", ... };\n" ++
                        "on the module — the names it may run off-thread, so the kernel wasm knows what\n" ++
                        "to export. A lone `installKernel(\"name\")` is not introspectable (this Zig's\n" ++
                        "@typeInfo has no .decls), so the list has to be written down. Declare it and\n" ++
                        "swap `installKernel` for `installKernels(@This())`, which reads the same list.");
                }
            }
            // The mirror is this pipe's ENTIRE state: `upload` stages into it, `run` ships
            // it, `readLatest` reads the answer back into it. Zeroed so a field nobody
            // uploaded is deterministically 0 rather than whatever `create` handed back.
            const mirror: *Buffers = try gpa.create(Buffers);
            @memset(asBytes(mirror), 0);
            return .{
                .backend = .worker,
                .worker = .{ .gpa = gpa, .mirror = mirror },
            };
        }

        /// Free the GPU-backed kernel registry (the heap-sized pipeline + name
        /// slices). The other GPU resources live for the program's lifetime, as
        /// before. No-op on the CPU backend.
        pub fn deinit(self: *Self) void {
            if (self.worker) |*wk| {
                wk.job.deinit(); // cancels it host-side too, if still in flight
                wk.gpa.destroy(wk.mirror);
                self.worker = null;
            }
            if (self.gpu) |*gp| {
                const every_loan_back: bool = gp.loans_out == 0;
                assertf(every_loan_back, @src(), "deinit: {d} of this pipe's buffers are still lent", .{gp.loans_out});
                // GPU resources: one pipeline + one bind group per kernel, the
                // per-field storage buffers, and the uniform + staging buffers.
                for (gp.pipelines) |pl| {
                    if (pl != .invalid) {
                        wgpu.destroyComputePipeline(pl);
                    }
                }
                // The layouts of the kernels never dispatched, their pipelines never made - or every layout, where
                // they stay.
                if (gp.waiting) |kept| {
                    for (gp.pipelines, kept.bind_group_layouts, kept.pipeline_layouts) |pl, bgl, pipeline_layout| {
                        if (pl == .invalid or kept.layouts_stay) {
                            wgpu.destroyPipelineLayout(pipeline_layout);
                            wgpu.destroyBindGroupLayout(bgl);
                        }
                    }
                    gp.gpa.free(kept.bind_group_layouts);
                    gp.gpa.free(kept.pipeline_layouts);
                    gp.gpa.free(kept.sources);
                }
                for (gp.bind_groups) |bg| {
                    if (bg != .invalid) {
                        wgpu.destroyBindGroup(bg);
                    }
                }
                for (gp.field_bufs, gp.borrowed_from) |b, owner_loans| {
                    if (owner_loans) |loans| {
                        // A borrowed buffer goes back to its owner, who destroys it.
                        loans.* -= 1;
                        continue;
                    }
                    if (b != .invalid) {
                        wgpu.destroyBuffer(b);
                    }
                }
                gp.gpa.free(gp.borrowed_from);
                if (gp.uniform != .invalid) {
                    wgpu.destroyBuffer(gp.uniform);
                }
                // An open recording at teardown is a missing `submitRecording`: its encoder would
                // leak, and its dispatches never run.
                assertf(gp.rec_enc == .invalid, @src(), "deinit with a recording open (no submitRecording)", .{});
                if (gp.rec_table != .invalid) {
                    wgpu.destroyBuffer(gp.rec_table);
                }
                if (gp.rec_slots.len > 0) {
                    gp.gpa.free(gp.rec_slots);
                }
                if (gp.staging != .invalid) {
                    wgpu.destroyBuffer(gp.staging);
                }
                gp.gpa.free(gp.pipelines);
                gp.gpa.free(gp.kernel_names);
                gp.gpa.free(gp.bind_groups);
                gp.gpa.free(gp.kernel_used);
                gp.gpa.free(gp.kernel_last_n);
                if (gp.mirror) |mirror| {
                    gp.gpa.destroy(mirror);
                }
                destroyTimings(gp);
            }
        }

        /// The GPU storage buffer holding the whole `Buffers` struct, for zero-copy
        /// rendering (e.g. `z.drawPointsFromBuffer` reads a field by instance_index).
        /// null on the CPU backend. Field `f`'s data starts at `@offsetOf(Buffers, f)`.
        pub fn storageBuffer(self: *const Self) ?wgpu.BufferHandle {
            return if (self.gpu) |gp| gp.field_bufs[0] else null;
        }

        /// GPU backend: one storage buffer for the whole `Buffers` struct + a Params
        /// uniform + a MAP_READ staging buffer (sizes from `@sizeOf`), a bind group
        /// (uniform\@0, storage\@1, matching spv2wgsl's declaration order), and a
        /// compute pipeline from `wgsl` entry `kernel_name`.
        /// One kernel of a multi-kernel pipe: its entry name (matching the
        /// module's `installKernel` export) and its standalone WGSL module
        /// (the build pipeline translates the kompute module once per entry
        /// via spv2wgsl --entry).
        /// One kernel entry, as the app embeds it.
        pub const KernelWgsl = struct {
            /// The entry's name: the kernel function's.
            name: [:0]const u8,
            /// The entry's shader: WGSL on the web; on the native host, the kernel file's SPIR-V, which holds every
            /// entry of the file. The import keeps its WGSL name on both platforms, and so does this field.
            wgsl: []const u8,
        };

        /// A field this pipe BORROWS from another rather than owns (`initGpuBorrowing`, `FieldLoan`).
        pub const Borrowed = struct {
            field: Field,
            loan: FieldLoan,
        };

        /// `initGpuBorrowing` with every field a buffer of the pipe's own.
        pub fn initGpu(
            gpa: Allocator,
            dev: wgpu.DeviceHandle,
            queue: wgpu.QueueHandle,
            kernels: []const KernelWgsl,
        ) !Self {
            const owns_every_field: []const Borrowed = &.{};
            return initGpuBorrowing(gpa, dev, queue, kernels, owns_every_field);
        }

        /// Lend `field`'s GPU buffer to another pipe, which binds it in place of a buffer of its own
        /// (`initGpuBorrowing`). Counted until the borrower's `deinit` gives it back; this pipe's `deinit` asserts
        /// that every loan came back. A GPU pipe only - a CPU pipe's fields are the module's globals.
        pub fn lendField(self: *Self, comptime field: Field) FieldLoan {
            assertf(self.backend == .gpu, @src(), "lendField: only a GPU pipe has buffers to lend", .{});
            const gp: *Gpu = &self.gpu.?;
            gp.loans_out += 1;
            const field_bytes: u64 = @as(u64, self.lengthOf(field)) * @sizeOf(ElemOf(field));
            const field_buffer: wgpu.BufferHandle = gp.field_bufs[fieldIndex(@tagName(field))];
            const loan: FieldLoan = .{ .buffer = field_buffer, .bytes = field_bytes, .owner_loans = &gp.loans_out };
            return loan;
        }

        /// The loan `borrowed` holds for the field at `field_index`, if any.
        fn loanOfField(borrowed: []const Borrowed, field_index: usize) ?FieldLoan {
            for (borrowed) |entry| {
                const entry_index: usize = @backingInt(entry.field);
                if (entry_index == field_index) {
                    return entry.loan;
                }
            }
            return null;
        }

        /// THE GPU PIPE, with the fields `borrowed` bound to buffers other pipes lend (`lendField`) instead of buffers
        /// of its own - each lent buffer at least as large as the field.
        pub fn initGpuBorrowing(
            gpa: Allocator,
            dev: wgpu.DeviceHandle,
            queue: wgpu.QueueHandle,
            kernels: []const KernelWgsl,
            borrowed: []const Borrowed,
        ) !Self {
            return initGpuMaking(gpa, dev, queue, kernels, borrowed, .in_the_call, .declared);
        }

        /// HOW A GPU PIPE's PIPELINES ARE MADE. `in_the_call`: each is compiled as the pipe is made, and the pipe is
        /// ready when its `init` returns - what a native host does in any case, and a browser too when asked this
        /// way, though it then compiles them one after another and the page draws nothing until the last.
        /// `in_the_background`: a browser compiles them off the page's thread, several at once where it can, and the
        /// page goes on drawing; no kernel may be dispatched until `pipelineProgress` says every pipeline is ready.
        /// `at_first_dispatch`: each is compiled the first time its kernel is dispatched, and a kernel never
        /// dispatched is never compiled - what a native host's pipe does when asked `in_the_call`
        /// (`initGpuMaking`). A native module of many large kernels, compiled whole, holds memory for every one: on
        /// lavapipe some 15 MB a pipeline, so the robot simulator's 66 and the kit's 163 cost gigabytes a pipe while
        /// a run dispatches only some of them.
        pub const PipelinesMade = enum { in_the_call, in_the_background, at_first_dispatch };

        /// `initGpu`, ITS PIPELINES MADE IN THE BACKGROUND (`PipelinesMade.in_the_background`): the pipe is returned
        /// at once, and may dispatch once `pipelineProgress` is complete - a page asks once a frame, and shows that
        /// it is preparing meanwhile. A module with many kernels, or large ones, starts in a fraction of the time.
        pub fn initGpuInBackground(
            gpa: Allocator,
            dev: wgpu.DeviceHandle,
            queue: wgpu.QueueHandle,
            kernels: []const KernelWgsl,
        ) !Self {
            const owns_every_field: []const Borrowed = &.{};
            return initGpuMaking(gpa, dev, queue, kernels, owns_every_field, .in_the_background, .declared);
        }

        /// `initGpu`, ITS PIPELINES MADE ONLY WHEN ASKED (`PipelinesMade.at_first_dispatch`): returns at once without
        /// compiling any shader. Call `prepareKernel(name)` before dispatching a kernel to compile ONLY that kernel
        /// asynchronously in the background on browsers - one shader at a time, never compiling unused kernels - which
        /// keeps mobile GPU driver compiler memory and startup latency minimal. Calling `run` directly on an unprepared
        /// kernel compiles it synchronously on demand (`pipelineOf`).
        pub fn initGpuLazy(
            gpa: Allocator,
            dev: wgpu.DeviceHandle,
            queue: wgpu.QueueHandle,
            kernels: []const KernelWgsl,
        ) !Self {
            const owns_every_field: []const Borrowed = &.{};
            return initGpuMaking(gpa, dev, queue, kernels, owns_every_field, .at_first_dispatch, .declared);
        }

        /// THE GPU PIPE SIZED AT RUN TIME: each field's buffer holds as many elements as `lengths` says, not as many
        /// as its array declares. For a module whose needs are known only when it runs - a picture's size, a scene's
        /// triangles - so that a phone and a desktop share one program and each takes the memory it uses. A field
        /// given another length later (`resize`) compiles nothing again: no shader is made from a length.
        ///
        ///     initGpuSized(.{ .nodes = 1000, .display = 640 * 360 })     a buffer for each field, zeros in it
        ///     resize(.{ .nodes = 1000, .display = 1280 * 720 })          another for display; nodes keeps its own
        ///
        /// A length the module or the device refuses is an error (`LengthError`): it may come from a file the user
        /// opened. Every kernel is still to be told where things lie in its buffers - offsets in `Params`, not the
        /// arrays' declared lengths.
        ///
        /// Only for a module that reads back by ranges (`kompute.Readback`), a mirror being a whole `Buffers`; its
        /// pipelines are made as `initGpuLazy` makes them, when they are first needed.
        pub fn initGpuSized(
            gpa: Allocator,
            dev: wgpu.DeviceHandle,
            queue: wgpu.QueueHandle,
            kernels: []const KernelWgsl,
            lengths: FieldLengths,
        ) !Self {
            if (comptime !reads_ranges) {
                @compileError("Compute(" ++ @typeName(M) ++ ").initGpuSized: a pipe sized at run time reads back by " ++
                    "ranges; set `config.readback = .ranges`");
            }
            try checkLengths(lengths, dev);
            const owns_every_field: []const Borrowed = &.{};
            const sizes: Sizes = .{ .chosen = lengths };
            return initGpuMaking(gpa, dev, queue, kernels, owns_every_field, .at_first_dispatch, sizes);
        }

        /// GIVES EVERY FIELD THE LENGTH ASKED FOR, on a pipe sized at run time (`initGpuSized`). A field that has its
        /// length already keeps its buffer and all that is in it. Another gets a new buffer, zeros in it: what the old
        /// one held is gone, for the caller to upload again, and so is its handle - whoever took it (`fieldBuffer`, a
        /// `DrawComputeImage` showing it) is given the new one. The GPU finishes what it was sent before an old buffer
        /// is destroyed; nothing is waited for.
        ///
        /// Not while one of the pipe's buffers is lent; not inside an open batch or recording, whose dispatches still
        /// name the old bind groups; and not in a frame that has already drawn with one of the old buffers, since a
        /// browser refuses commands that name a destroyed one. The new buffers are made before the old ones go: for a
        /// moment the device holds both. An error leaves the pipe as it was.
        pub fn resize(self: *Self, lengths: FieldLengths) (LengthError || Allocator.Error)!void {
            assertf(self.gpu != null, @src(), "resize: only a GPU pipe has buffers to resize", .{});
            const gp: *Gpu = &self.gpu.?;
            const is_sized: bool = if (gp.waiting) |kept| kept.layouts_stay else false;
            assertf(is_sized, @src(), "resize: the pipe's sizes are its arrays': make it with initGpuSized", .{});
            const outside_batch: bool = gp.batch_enc == .invalid and gp.rec_enc == .invalid;
            assertf(outside_batch, @src(), "resize inside an open batch or recording", .{});
            assertf(gp.loans_out == 0, @src(), "resize: {d} of the pipe's buffers are lent", .{gp.loans_out});
            try checkLengths(lengths, gp.dev);

            // Everything new is made before anything is put in place, so that a failure leaves the pipe as it was.
            var field_bufs: [field_count]wgpu.BufferHandle = gp.field_bufs;
            errdefer for (field_bufs, gp.field_bufs) |buffer, old_buffer| {
                if (buffer != old_buffer) {
                    wgpu.destroyBuffer(buffer);
                }
            };
            inline for (buffer_field_names, 0..) |name, index| {
                const element_count: usize = @field(lengths, name);
                if (element_count != gp.field_lengths[index]) {
                    field_bufs[index] = createFieldBuffer(gp.dev, @field(Field, name), element_count);
                }
            }
            const bind_groups: []wgpu.BindGroupHandle = try gp.gpa.alloc(wgpu.BindGroupHandle, gp.bind_groups.len);
            defer gp.gpa.free(bind_groups);
            @memcpy(bind_groups, gp.bind_groups);
            errdefer for (bind_groups, gp.bind_groups) |bind_group, old_bind_group| {
                if (bind_group != old_bind_group) {
                    wgpu.destroyBindGroup(bind_group);
                }
            };
            for (bind_groups, gp.kernel_used, 0..) |*bind_group, used, kernel| {
                const uses_new_buffer: bool = for (used, field_bufs, gp.field_bufs) |is_used, buffer, old_buffer| {
                    if (is_used and buffer != old_buffer) {
                        break true;
                    }
                } else false;
                if (uses_new_buffer) {
                    bind_group.* = try gp.makeBindGroup(kernel, &field_bufs);
                }
            }

            for (gp.bind_groups, bind_groups) |*held, bind_group| {
                if (held.* != bind_group) {
                    wgpu.destroyBindGroup(held.*);
                    held.* = bind_group;
                }
            }
            for (&gp.field_bufs, field_bufs) |*held, buffer| {
                if (held.* != buffer) {
                    wgpu.destroyBuffer(held.*);
                    held.* = buffer;
                }
            }
            inline for (buffer_field_names, 0..) |name, index| {
                gp.field_lengths[index] = @field(lengths, name);
            }
        }

        /// A storage buffer for `length` elements of field `field`, zeros in it.
        fn createFieldBuffer(
            dev: wgpu.DeviceHandle,
            comptime field: Field,
            length: usize,
        ) wgpu.BufferHandle {
            return wgpu.createBuffer(dev, .{
                .size = @as(u64, length) * @sizeOf(ElemOf(field)),
                .usage = .{ .storage = true, .copy_src = true, .copy_dst = true },
                .label = "kbuf_" ++ @tagName(field),
            });
        }

        /// THE GPU PIPE's MAKING, behind `initGpu`, `initGpuBorrowing` and `initGpuInBackground`: the fields' buffers
        /// (the pipe's own, as long as `sizes` says, or the `borrowed` ones), then every kernel's bind group
        /// and its pipeline, made as `pipelines_made` says.
        fn initGpuMaking(
            gpa: Allocator,
            dev: wgpu.DeviceHandle,
            queue: wgpu.QueueHandle,
            kernels: []const KernelWgsl,
            borrowed: []const Borrowed,
            pipelines_made: PipelinesMade,
            sizes: Sizes,
        ) !Self {
            assertf(kernels.len >= 1, @src(), "initGpu: need at least one kernel, got {d}", .{kernels.len});

            // WEBGPU'S STORAGE-BUFFER CEILING. `maxStorageBuffersPerShaderStage` has a
            // GUARANTEED FLOOR OF 8, and one binding is used by the uniform, so a kompute
            // module gets at most 8 storage buffers - one per `Buffers` field.
            //
            // Go over it and NOTHING COMPLAINS. No validation error, no console warning: the
            // bindings past the limit simply do not take, and every write a kernel makes to
            // them is silently discarded. The kernel still runs, still reads its other
            // buffers correctly, still produces a plausible-looking result.
            //
            // It cost a very long hunt. `fluid_sort` declares TEN buffers (pos, prev, vel,
            // delta, density, grid_counts, cell_start, pos2, vel2, prev2) while its twin
            // `fluid_gpu` declares exactly EIGHT - so one fluid worked and the other filled
            // its box, with identical physics, identical parameters, and every kernel
            // reading correctly in isolation. The counting sort, the neighbour walk and the
            // density arithmetic all verified BIT-EXACT on device against brute force, and
            // the same source ran perfectly through the CPU backend (which has no such
            // limit). The buffers were simply not all there.
            //
            // A silent wrong answer is the worst failure mode a GPU API has. Trade it for a
            // loud one at init, naming the module and the count.
            comptime {
                if (field_count > 8) {
                    @compileError(std.fmt.comptimePrint(
                        "kompute module '" ++ @typeName(M) ++ "' declares {d} Buffers fields, " ++
                            "but WebGPU guarantees only 8 storage buffers per shader stage.\n" ++
                            "  Bindings past the 8th SILENTLY DO NOT BIND: writes to them are discarded " ++
                            "with no error, and the kernel appears to run fine while computing garbage.\n" ++
                            "  Pack fields together (e.g. one `[3*N]Vec2` scratch buffer instead of three " ++
                            "`[N]Vec2` ones), or reuse a buffer whose live range does not overlap.",
                        .{field_count},
                    ));
                }
                // An upload sends the CPU's bytes as they are, so both sides must agree on the size of an element.
                for (buffer_field_names) |name| {
                    const Element: type = ElemOf(@field(Field, name));
                    if (@sizeOf(Element) != gpuSizeOf(Element)) {
                        @compileError(std.fmt.comptimePrint(
                            "Compute(" ++ @typeName(M) ++ ").initGpu: an element of `" ++ name ++ "` (" ++
                                @typeName(Element) ++ ") takes {d} bytes in this program and {d} on the GPU, so " ++
                                "every upload would land in the wrong places. Zig's own x86-64 backend, Debug's " ++
                                "choice on Linux, stores vectors so: compile with LLVM (`.use_llvm = true`, or " ++
                                "`-fllvm`), as build.zig does for every example with kernels.",
                            .{ @sizeOf(Element), gpuSizeOf(Element) },
                        ));
                    }
                }
            }
            assertf(@sizeOf(Buffers) > 0, @src(), "initGpu: Buffers has zero size", .{});
            // Per-field storage buffers (t1178): one buffer + one binding per
            // Buffers field - the megastruct single-binding shape corrupted
            // on Adreno. Binding numbers are the ones kompute declares (below).
            var field_bufs: [field_count]wgpu.BufferHandle = undefined;
            var field_lengths: [field_count]usize = undefined;
            const borrowed_from: []?*u32 = try gpa.alloc(?*u32, field_count);
            errdefer gpa.free(borrowed_from);
            @memset(borrowed_from, null);
            inline for (buffer_field_names, 0..) |fname, fi| {
                const field: Field = comptime @field(Field, fname);
                const field_length: usize = sizes.lengthOf(field);
                field_lengths[fi] = field_length;
                if (loanOfField(borrowed, fi)) |loan| {
                    const field_bytes: u64 = @as(u64, field_length) * @sizeOf(ElemOf(field));
                    // A lent buffer: bound as it is, never created or destroyed here.
                    assertf(loan.bytes >= field_bytes, @src(), "initGpuBorrowing: `" ++ fname ++
                        "` needs {d} bytes, and the lent buffer has {d}", .{ field_bytes, loan.bytes });
                    field_bufs[fi] = loan.buffer;
                    borrowed_from[fi] = loan.owner_loans;
                } else {
                    field_bufs[fi] = createFieldBuffer(dev, field, field_length);
                }
            }
            // * A FAILED INIT MUST NOT LEAK THEM. Everything below can fail, and the caller never
            // gets a `Self` to deinit - the smoke runner's lifecycle check saw exactly these,
            // buffer+7 per cycle.
            errdefer for (field_bufs, borrowed_from) |fb, owner_loans| {
                if (owner_loans == null) {
                    wgpu.destroyBuffer(fb);
                }
            };
            // The binding numbers kompute declares (`M.g.bindingOf`, `M.g.uniform_binding`). On the web the WGSL
            // carries the same numbers - spv2wgsl copies them from the SPIR-V - and reading them back must agree;
            // natively the kernels are SPIR-V, with no text to read.
            var bindings: [field_count]u32 = undefined;
            inline for (buffer_field_names, 0..) |fname, fi| {
                bindings[fi] = M.g.bindingOf(@field(Field, fname));
            }
            const uniform_binding: u32 = M.g.uniform_binding;
            // The kernels' form, shared by all of them (one build embeds one form): SPIR-V on the native host, WGSL
            // on the web.
            const kernels_are_spirv: bool = kernels.len > 0 and isSpirv(kernels[0].wgsl);
            if (!kernels_are_spirv) {
                const agrees: bool = wgslBindingsAgree(kernels, &bindings, uniform_binding);
                assertf(agrees, @src(), "initGpu: the WGSL's binding numbers differ from kompute's declared ones", .{});
            }
            const uniform: wgpu.BufferHandle = wgpu.createBuffer(dev, .{
                .size = @sizeOf(Params),
                .usage = .{ .uniform = true, .copy_dst = true },
                .label = "kompute_params",
            });
            // The staging buffer: `staging_bytes` for ranges, made now; a mirror's at its first readback, the size of
            // what it copies (`ensureMirrorStaging`) - not all of `Buffers`, which for a module of large buffers (the
            // trainer's kit, gigabytes) would be as large again in memory the host can map.
            const staging_size: u32 = if (reads_ranges) staging_bytes else 0;
            const staging: wgpu.BufferHandle = if (reads_ranges) wgpu.createBuffer(dev, .{
                .size = staging_size,
                .usage = .{ .map_read = true, .copy_dst = true },
                .label = "kompute_staging",
            }) else .invalid;
            // ---- Per-kernel bind groups (the structural fix) ----
            // Each kernel binds ONLY the Buffers fields it actually uses (plus
            // the Params uniform), not the whole struct. Why this matters: a
            // stock WebGPU device guarantees only 8 storage buffers per shader
            // stage, but a pipeline like the sort declares 10 Buffers fields. The
            // old shared mega-bind-group bound all 10 to every kernel, so every
            // pipeline tripped the limit - which we papered over by RAISING the
            // device's `maxStorageBuffersPerShaderStage` (a band-aid that fails on
            // any device that won't grant the raise).
            //
            // Per the WebGPU spec a pipeline's explicit layout only needs the
            // bindings the entry STATICALLY USES; declared-but-unused module-scope
            // storage vars may be omitted. Each kernel's WGSL declares all fields
            // (the kompute module aliases them all at module scope) but its body
            // references only some, so `usedFields` parses the body and we bind
            // just that subset: clearGrid -> {uniform, grid_counts} = 1 storage;
            // density -> ~5; none over 8. Result: the sort runs on a stock device
            // with no limit-raising, and a kernel that WOULD exceed the budget
            // trips a named assert here instead of a silent pipeline failure.
            const pipelines: []wgpu.ComputePipelineHandle = try gpa.alloc(wgpu.ComputePipelineHandle, kernels.len);
            // A native module's pipelines are made at their first dispatch, its layouts and sources kept until then.
            const made: PipelinesMade = if (pipelines_made == .in_the_call and kernels_are_spirv)
                .at_first_dispatch
            else
                pipelines_made;
            const waiting: ?WaitingPipelines = if (made == .at_first_dispatch) .{
                .bind_group_layouts = try gpa.alloc(wgpu.BindGroupLayoutHandle, kernels.len),
                .pipeline_layouts = try gpa.alloc(wgpu.PipelineLayoutHandle, kernels.len),
                .sources = try gpa.alloc([]const u8, kernels.len),
                .layouts_stay = sizes == .chosen,
            } else null;
            const kernel_names: [][]const u8 = try gpa.alloc([]const u8, kernels.len);
            const bind_groups: []wgpu.BindGroupHandle = try gpa.alloc(wgpu.BindGroupHandle, kernels.len);
            const kernel_used: [][field_count]bool = try gpa.alloc([field_count]bool, kernels.len);
            const kernel_last_n: []u32 = try gpa.alloc(u32, kernels.len);
            for (kernels, 0..) |k, i| {
                assertf(k.name.len > 0, @src(), "initGpu: kernel {d} has an empty name", .{i});
                assertf(
                    k.wgsl.len > 0,
                    @src(),
                    "initGpu: kernel '{s}' has empty WGSL (build/embed step failed?)",
                    .{k.name},
                );
                // Which fields the kernel uses, from its WGSL; a SPIR-V kernel (the native host) lists every field -
                // a Vulkan layout may hold bindings its shader does not use.
                const used: [field_count]bool = if (kernels_are_spirv) @splat(true) else usedFields(k.wgsl);
                // Build this kernel's layout + bind-group entries together: the
                // uniform first (always present - the Params block any kernel may
                // read), then one entry per USED field at its global binding
                // number. `n` is the dense count we actually fill; the binding
                // NUMBERS can be sparse (e.g. {0, 1, 5}) and WebGPU is fine with
                // that - we just don't emit slots for fields this kernel skips.
                var layout_entries: [field_count + 1]shader_introspect.BindGroupLayoutEntry = undefined;
                var bg_entries: [field_count + 1]gpu.BindGroupEntry = undefined;
                layout_entries[0] = .{
                    .binding = uniform_binding,
                    .visibility = .{ .compute = true },
                    .resource = .{ .uniform_buffer = .{ .min_size = @sizeOf(Params) } },
                };
                bg_entries[0] = .{ .binding = uniform_binding, .resource = .{ .buffer = .{ .handle = uniform } } };
                var n: usize = 1;
                var n_storage: u32 = 0;
                inline for (buffer_field_names, 0..) |fname, fi| {
                    if (used[fi]) {
                        // A field that may be resized (`resize`) states no smallest size: WebGPU then checks its
                        // buffer at each dispatch, against the one element that the WGSL's arrays, which have no
                        // length, need at least.
                        const smallest_size: u64 = switch (sizes) {
                            .declared => @sizeOf(@FieldType(Buffers, fname)),
                            .chosen => 0,
                        };
                        layout_entries[n] = .{
                            .binding = bindings[fi],
                            .visibility = .{ .compute = true },
                            .resource = .{ .storage_buffer = .{ .read_only = false, .min_size = smallest_size } },
                        };
                        bg_entries[n] = .{
                            .binding = bindings[fi],
                            .resource = .{ .buffer = .{ .handle = field_bufs[fi] } },
                        };
                        n += 1;
                        n_storage += 1;
                    }
                }
                // The whole point of per-kernel binding: keep each kernel within
                // the portable budget. A kernel over it won't bind on a stock
                // device, so flag it by name in dev (gone in ship).
                assertf(
                    n_storage <= max_portable_storage_buffers,
                    @src(),
                    "kernel '{s}' binds {d} storage buffers; portable limit is {d} (won't run on a stock device)",
                    .{ k.name, n_storage, max_portable_storage_buffers },
                );
                // Pre-flight: the kernel's module has the kernel's entry point. A module built from an
                // older kernel list than the host's lacks the newer kernels, and the driver's own failure
                // does not say so - here the cause is named (init-only; gone in ship).
                if (comptime zm.allow_assert) {
                    const kernel_entry_points: EntryPoints = scanEntryPoints(k.wgsl, k.name);
                    if (!kernel_entry_points.has_name) {
                        // How many of the host's kernels the module lacks - one, or every kernel added since.
                        var kernels_missing_an_entry: usize = 0;
                        for (kernels) |other_kernel| {
                            const other_module: []const u8 = other_kernel.wgsl;
                            const other_entry_points: EntryPoints = scanEntryPoints(other_module, other_kernel.name);
                            kernels_missing_an_entry += @intFromBool(!other_entry_points.has_name);
                        }
                        assertUnreachable(
                            @src(),
                            "kernel '{s}': its module has no entry point by that name - {d} entry points for {d} " ++
                                "kernels, {d} of them missing. The module was built from an older kernel list than " ++
                                "the host's: rebuild it.",
                            .{ k.name, kernel_entry_points.count, kernels.len, kernels_missing_an_entry },
                        );
                    }
                }
                // Pre-flight host<->WGSL binding cross-check (init-only; gone in
                // ship). Independent of the `kbuf_<field>` usage scan that built
                // `layout_entries`: if the kernel's WGSL uses a binding the layout
                // omits, trap HERE naming the kernel + binding, instead of letting
                // Dawn raise its opaque "Binding doesn't exist" cascade at pipeline
                // creation. (This is the trap that would have pinned the atomic
                // grid buffer mis-named `arr` on 0.17-dev.956 in one line.)
                if (comptime zm.allow_assert) {
                    var bound_nums: [field_count + 1]u32 = undefined;
                    for (layout_entries[0..n], 0..) |e, ei| {
                        bound_nums[ei] = e.binding;
                    }
                    if (unboundUsedBinding(k.wgsl, bound_nums[0..n])) |miss| {
                        assertUnreachable(
                            @src(),
                            "kernel '{s}': WGSL uses @binding({d}) '{s}' but the host bind-group " ++
                                "layout omits it — host<->WGSL binding drift (a buffer the usage scan " ++
                                "missed). This is the failure Dawn reports as \"Binding doesn't exist\".",
                            .{ k.name, miss.num, miss.name },
                        );
                    }
                }
                const bgl_blob: []const u8 = try gpu.encodeBindGroupLayoutEntries(
                    gpa,
                    layout_entries[0..n],
                );
                defer gpa.free(bgl_blob);
                const bgl: wgpu.BindGroupLayoutHandle = wgpu.createBindGroupLayout(dev, bgl_blob, k.name);
                const pipeline_layout: wgpu.PipelineLayoutHandle = wgpu.createPipelineLayout(dev, &.{bgl}, k.name);
                const bg_blob: []const u8 = try gpu.encodeBindGroupEntries(gpa, bg_entries[0..n]);
                defer gpa.free(bg_blob);
                const bg: wgpu.BindGroupHandle = wgpu.createBindGroup(dev, bgl, bg_blob, k.name);
                kernel_names[i] = k.name;
                bind_groups[i] = bg;
                kernel_used[i] = used;
                kernel_last_n[i] = 0;
                if (waiting) |kept| {
                    // Made at the kernel's first dispatch (`Gpu.pipelineOf`): its layouts and its source kept until
                    // then - the source is the module's, embedded in the program, and outlives the pipe.
                    pipelines[i] = .invalid;
                    kept.bind_group_layouts[i] = bgl;
                    kept.pipeline_layouts[i] = pipeline_layout;
                    kept.sources[i] = k.wgsl;
                    continue;
                }
                const module: wgpu.ShaderModuleHandle = wgpu.createShaderModuleWgsl(dev, k.wgsl, k.name);
                assertf(module != .invalid, @src(), "kernel '{s}': WGSL module failed to compile", .{k.name});
                const pipeline: wgpu.ComputePipelineHandle = switch (made) {
                    .in_the_call => wgpu.createComputePipeline(dev, pipeline_layout, module, k.name, k.name),
                    .in_the_background => wgpu.createComputePipelineInBackground(
                        dev,
                        pipeline_layout,
                        module,
                        k.name,
                        k.name,
                    ),
                    .at_first_dispatch => unreachable,
                };
                // A failed pipeline is stored as `.invalid` and would otherwise
                // only blow up later as a frozen device with no message; catch it
                // here, named, during development (stripped in ship builds).
                assertf(pipeline != .invalid, @src(), "kernel '{s}': compute pipeline failed to build", .{k.name});
                pipelines[i] = pipeline;
                // Build-only: the pipeline + bind group are built, so their source
                // layout + module are no longer needed - release them per kernel.
                wgpu.destroyBindGroupLayout(bgl);
                wgpu.destroyPipelineLayout(pipeline_layout);
                wgpu.destroyShaderModule(module);
            }
            const mirror: ?*Buffers = if (reads_ranges) null else try gpa.create(Buffers);
            return .{
                .backend = .gpu,
                .gpu = .{
                    .gpa = gpa,
                    .dev = dev,
                    .queue = queue,
                    .field_bufs = field_bufs,
                    .field_lengths = field_lengths,
                    .borrowed_from = borrowed_from,
                    .uniform = uniform,
                    .staging = staging,
                    .staging_size = staging_size,
                    .pipelines = pipelines,
                    .pipelines_pending = made == .in_the_background,
                    .waiting = waiting,
                    .kernel_names = kernel_names,
                    .bind_groups = bind_groups,
                    .bindings = bindings,
                    .uniform_binding = uniform_binding,
                    .kernel_used = kernel_used,
                    .kernel_last_n = kernel_last_n,
                    .mirror = mirror,
                },
            };
        }

        /// Upload `data` into buffer `field`. CPU: memcpy into the module global.
        /// GPU: `queueWriteBuffer` at the field's `@offsetOf` in the storage buffer.
        /// The Buffers field names, in declaration order - the per-field
        /// buffer table is indexed by this order everywhere (t1178 refactor).
        const buffer_field_names = @typeInfo(Buffers).@"struct".field_names;
        const field_count: usize = buffer_field_names.len;

        fn fieldIndex(comptime name: []const u8) usize {
            inline for (buffer_field_names, 0..) |fname, fi| {
                if (comptime eql(u8, fname, name)) {
                    return fi;
                }
            }
            comptime unreachable;
        }

        /// The field indices in MEMORY order - which for a plain (auto-layout) `Buffers` is NOT
        /// declaration order: Zig sorts fields by alignment, so `sort_smoke`'s `[32]u32` counts
        /// land after its `[64]Vec2` arrays. The packed readback must walk fields in this order.
        /// Packed in declaration order, a field's packed offset could pass its real one, and the
        /// in-place unpack overwrote prefixes it had yet to move (counts came back as float bits).
        const fields_by_offset: [field_count]usize = blk: {
            var order: [field_count]usize = undefined;
            for (&order, 0..) |*o, fi| {
                o.* = fi;
            }
            for (1..field_count) |i| {
                var j: usize = i;
                while (j > 0 and @offsetOf(Buffers, buffer_field_names[order[j - 1]]) >
                    @offsetOf(Buffers, buffer_field_names[order[j]])) : (j -= 1)
                {
                    const t: usize = order[j];
                    order[j] = order[j - 1];
                    order[j - 1] = t;
                }
            }
            break :blk order;
        };

        /// The GPU buffer backing one Buffers field (e.g. for a renderer to
        /// bind directly). Null on the CPU backend.
        pub fn fieldBuffer(self: *const Self, comptime field: Field) ?wgpu.BufferHandle {
            return if (self.gpu) |gp| gp.field_bufs[fieldIndex(@tagName(field))] else null;
        }

        /// Is `ch` a character that can appear inside a WGSL identifier?
        fn isIdentChar(ch: u8) bool {
            return (ch >= 'a' and ch <= 'z') or (ch >= 'A' and ch <= 'Z') or
                (ch >= '0' and ch <= '9') or ch == '_';
        }

        /// Does `ident` appear as a WHOLE word in `line`? Needed because field
        /// names nest: `kbuf_pos` is a prefix of `kbuf_pos2`, so a plain
        /// substring search would mark `pos` used on a line that only mentions
        /// `pos2`. A real match has a non-identifier char (or the string edge) on
        /// both sides - so `kbuf_pos` matches `kbuf_pos[i]` but not `kbuf_pos2`.
        fn refsIdent(line: []const u8, ident: []const u8) bool {
            var start: usize = 0;
            while (indexOfPos(u8, line, start, ident)) |pos| {
                const before_ok: bool = pos == 0 or !isIdentChar(line[pos - 1]);
                const after_i: usize = pos + ident.len;
                const after_ok: bool = after_i >= line.len or !isIdentChar(line[after_i]);
                if (before_ok and after_ok) {
                    return true;
                }
                start = pos + 1;
            }
            return false;
        }

        /// Which Buffers fields kernel `wgsl` actually USES (references in its
        /// body), as flags over field indices. A field counts as used if its
        /// `kbuf_<field>` alias appears on a line that is NOT a binding
        /// declaration (declaration lines carry `@binding(`, and every kernel's
        /// WGSL declares ALL fields because the kompute module aliases them all
        /// at module scope). The per-kernel bind group needs exactly the fields
        /// the entry statically uses (WebGPU spec) - which is precisely the set
        /// referenced in the body. Example: clearGrid's body is only
        /// `atomicStore(&kbuf_grid_counts[..], 0u)`, so this returns {grid_counts}
        /// and clearGrid binds 1 storage buffer instead of all 10.
        fn usedFields(wgsl: []const u8) [field_count]bool {
            var used: [field_count]bool = @splat(false);
            var it = splitScalar(u8, wgsl, '\n');
            while (it.next()) |line| {
                // Skip the `@binding(N) var<storage> kbuf_X: ...` declarations
                // (they list every field); we want USES, in the body.
                if (indexOf(u8, line, "@binding(") != null) {
                    continue;
                }
                inline for (buffer_field_names, 0..) |fname, fi| {
                    if (refsIdent(line, "kbuf_" ++ fname)) {
                        used[fi] = true;
                    }
                }
            }
            return used;
        }

        /// Whether the binding numbers in the kernels' WGSL headers - lines of the form
        /// `@group(0) @binding(N) var<storage, ...> kbuf_FIELD: ...` and `@binding(N) var<uniform>` -
        /// are the ones kompute declares (`bindings`, `uniform_binding`). spv2wgsl copies them from the
        /// SPIR-V, so they should be; this reads them back to be sure.
        ///
        /// Only what appears can be compared. A build compiles the entry points its page lists, and a
        /// buffer only the others use - or the uniform, when no listed entry point reads its parameters -
        /// is not in its WGSL at all. The layout is built from the declared numbers either way, so an
        /// absent binding is not a disagreement.
        fn wgslBindingsAgree(
            kernels: []const KernelWgsl,
            bindings: *const [field_count]u32,
            uniform_binding: u32,
        ) bool {
            for (kernels) |k| {
                var it = splitScalar(u8, k.wgsl, '\n');
                while (it.next()) |line| {
                    const bind_tag: []const u8 = "@binding(";
                    const bpos: usize = indexOf(u8, line, bind_tag) orelse continue;
                    const after: []const u8 = line[bpos + bind_tag.len ..];
                    const close: usize = indexOfScalar(u8, after, ')') orelse continue;
                    const num: u32 = parseInt(u32, after[0..close], 10) catch continue;
                    if (indexOf(u8, line, "var<uniform>") != null) {
                        if (num != uniform_binding) {
                            return false;
                        }
                        continue;
                    }
                    const name_tag: []const u8 = "kbuf_";
                    // A @binding storage decl that ISN'T `kbuf_<field>` can't be
                    // mapped to a Buffers field: it would be silently dropped from
                    // every kernel's layout and surface only as a cryptic Dawn
                    // "Binding doesn't exist" at pipeline creation. Trap here with
                    // the offending line instead.
                    assertf(
                        indexOf(u8, line, name_tag) != null,
                        @src(),
                        "compute storage binding not named kbuf_<field>: '{s}' — host cannot map it to a buffer",
                        .{trim(u8, line, " \t")},
                    );
                    const npos: usize = indexOf(u8, line, name_tag).?;
                    const name_rest: []const u8 = line[npos + name_tag.len ..];
                    const name_end: usize = indexOfScalar(u8, name_rest, ':') orelse continue;
                    const fname: []const u8 = name_rest[0..name_end];
                    var names_a_field: bool = false;
                    inline for (buffer_field_names, 0..) |bfname, fi| {
                        if (eql(u8, bfname, fname)) {
                            names_a_field = true;
                            if (num != bindings[fi]) {
                                return false;
                            }
                        }
                    }
                    // A buffer the WGSL binds but the kernel module does not declare would surface later as
                    // a pipeline the device refuses; name it here instead.
                    assertf(names_a_field, @src(), "compute storage binding kbuf_{s} names no Buffers field", .{fname});
                }
            }
            return true;
        }

        /// FIELD `field`'s BUFFER ON THE DEVICE: its handle, its size in bytes (`lengthOf`'s elements: a buffer created
        /// for it has exactly that size, a lent one at least that), and the device and queue it lives on - what a copy
        /// into another pipeline on the same device needs (`copyFieldInto`). The GPU backend only: on the CPU a field
        /// is the module's own array, and a copy is a `@memcpy`.
        pub fn deviceField(self: *const Self, comptime field: Field) DeviceField {
            const gp: *const Gpu = &self.gpu.?;
            const field_index: usize = fieldIndex(@tagName(field));
            const byte_count: u32 = @intCast(self.lengthOf(field) * @sizeOf(ElemOf(field)));
            return .{ .device = gp.dev, .queue = gp.queue, .buffer = gp.field_bufs[field_index], .bytes = byte_count };
        }

        /// FIELD `field`'s BYTES INTO ANOTHER PIPELINE's FIELD on the same device and queue (`copyFieldBetween`) -
        /// refused while this pipeline has an open batch or recording: its dispatches not yet submitted, the copy
        /// would run before them and move what they have not yet written.
        pub fn copyFieldInto(
            self: *const Self,
            comptime field: Field,
            source_byte: u32,
            destination: DeviceField,
            destination_byte: u32,
            byte_count: u32,
        ) void {
            const gp: *const Gpu = &self.gpu.?;
            const submitted: bool = gp.batch_enc == .invalid and gp.rec_enc == .invalid;
            const message: []const u8 = "copyFieldInto: `" ++ @tagName(field) ++ "` has dispatches not yet submitted";
            assertf(submitted, @src(), message, .{});
            copyFieldBetween(self.deviceField(field), source_byte, destination, destination_byte, byte_count);
        }

        /// `upload` at an ELEMENT offset into the field, not at its start.
        ///
        /// * Two steps in one frame that upload their inputs to DISJOINT ranges of one field stay
        /// correct under any model of the queue - including one where every write in a frame lands
        /// before the frame's submission, as with a renderer's single frame encoder, where two writes
        /// to the same (buffer, offset) clobber each other. SuperTrack's world and policy steps each
        /// upload only their own region with this.
        pub fn uploadAt(
            self: *Self,
            comptime field: Field,
            offset: usize,
            data: []const ElemOf(field),
        ) void {
            const capacity: usize = self.lengthOf(field);
            assertf(
                offset + data.len <= capacity,
                @src(),
                "uploadAt to '" ++ @tagName(field) ++ "': {d} + {d} elements exceeds capacity {d}",
                .{ offset, data.len, capacity },
            );
            switch (self.backend) {
                .cpu => if (comptime has_cpu_twin) {
                    const dst: *@TypeOf(@field(M.g.B, @tagName(field))) = &@field(M.g.B, @tagName(field));
                    @memcpy(dst[offset..][0..data.len], data);
                } else {
                    unreachable;
                },
                .measure => {},
                .worker => {
                    if (comptime has_cpu_twin and @hasDecl(M, "kernels")) {
                        const wk: *Worker = &(self.worker orelse {
                            assertUnreachable(@src(), "uploadAt: .worker needs initWorker(gpa)", .{});
                            return;
                        });
                        const field_name: [:0]const u8 = @tagName(field);
                        const dst: *@TypeOf(@field(wk.mirror.*, field_name)) = &@field(wk.mirror.*, field_name);
                        @memcpy(dst[offset..][0..data.len], data);
                    }
                },
                .gpu => {
                    const fi: usize = fieldIndex(@tagName(field));
                    const byte_offset: u32 = @intCast(offset * @sizeOf(ElemOf(field)));
                    const gp: *Gpu = &self.gpu.?;
                    wgpu.queueWriteBuffer(gp.queue, gp.field_bufs[fi], byte_offset, sliceAsBytes(data));
                },
            }
        }

        pub fn upload(
            self: *Self,
            comptime field: Field,
            data: []const ElemOf(field),
        ) void {
            const capacity: usize = self.lengthOf(field);
            assertf(
                data.len <= capacity,
                @src(),
                "upload to '" ++ @tagName(field) ++ "': {d} elements exceeds capacity {d}",
                .{ data.len, capacity },
            );
            switch (self.backend) {
                .cpu => if (comptime has_cpu_twin) {
                    const dst: *@TypeOf(@field(M.g.B, @tagName(field))) = &@field(M.g.B, @tagName(field));
                    @memcpy(dst[0..data.len], data);
                } else {
                    unreachable;
                },
                .measure => {},
                // A `.worker` pipe OWNS ITS STATE. It stages into its own mirror, ships that
                // mirror, and reads the answer back into it - it never touches `M.g.B` in
                // this address space at all.
                //
                // It used to share `.cpu`'s arm, on the reasoning that "the payload is
                // literally `asBytes(&M.g.B)`, so the staging area and the CPU's buffers are
                // the same memory - nothing to duplicate". That is true, and it is the bug:
                // `M.g.B` is a MODULE-LEVEL SINGLETON. A `.cpu` pipe's `run()` writes its
                // results there, and the next `.worker` dispatch would then ship those
                // results as its INPUT. Two live pipes on one module silently contaminate
                // each other - and `four_ways` exists precisely to run `.cpu`, `.worker` and
                // `.gpu` side by side.
                //
                // The mirror was already allocated for the readback. Using it for input as
                // well costs nothing, and it makes the arm SYMMETRIC: one buffer, in and out.
                .worker => {
                    if (comptime has_cpu_twin and @hasDecl(M, "kernels")) {
                        const wk: *Worker = &(self.worker orelse {
                            assertUnreachable(@src(), "upload: .worker needs initWorker(gpa)", .{});
                            return;
                        });
                        const field_name: [:0]const u8 = @tagName(field);
                        const dst: *@TypeOf(@field(wk.mirror.*, field_name)) = &@field(wk.mirror.*, field_name);
                        @memcpy(dst[0..data.len], data);
                    }
                },
                .gpu => {
                    const fi: usize = fieldIndex(@tagName(field));
                    wgpu.queueWriteBuffer(self.gpu.?.queue, self.gpu.?.field_bufs[fi], 0, sliceAsBytes(data));
                },
            }
        }

        /// Open a single-pass batch: every following `run` encodes into one
        /// compute pass until `endBatch` submits it.
        ///
        /// Pass this batch's `Params` HERE. They're written to the uniform once,
        /// and every batched dispatch shares them - the uniform is NOT re-written
        /// per dispatch (that's the point of batching). So setting `self.params`
        /// AFTER beginBatch would be silently ignored on the GPU; taking params
        /// as an argument makes you compute them first, and `endBatch` asserts
        /// they didn't change, closing the old "runs one frame stale" trap.
        ///
        /// The bind group is NOT set here either: each `run` sets its own
        /// kernel's bind group per dispatch (adjacent kernels bind different
        /// buffer subsets now). CPU backend: just records params (runs read them).
        /// Upload `self.params` to the uniform buffer only if its contents differ
        /// from what's already there. See `uniform_synced`: this is what makes a
        /// sequence of dependent un-batched dispatches (which share one params
        /// value) write the uniform once instead of once-per-dispatch, avoiding a
        /// same-frame clobber without collapsing the barrier-giving submits.
        fn syncParamsUniform(self: *Self, gp: *Gpu) void {
            if (gp.uniform_synced) |cur| {
                if (meta.eql(self.params, cur)) {
                    return;
                }
            }
            wgpu.queueWriteBuffer(gp.queue, gp.uniform, 0, asBytes(&self.params));
            gp.uniform_synced = self.params;
        }

        /// Slots in the params table (`kompute.Config.recording_slots`): past this many a recording submits what it
        /// has and carries on in a new one. A page that keeps a batch to one submission sizes it by this.
        pub const recording_slots: u32 =
            if (@hasField(@TypeOf(M.config), "recording_slots")) M.config.recording_slots else 2048;

        /// -- MANY DISPATCHES, ONE SUBMISSION, EACH WITH ITS OWN PARAMS --
        ///
        /// Until `submitRecording`, every `run` is RECORDED rather than submitted: its params go
        /// into a slot of a params table, a copy of that slot into the uniform is encoded before
        /// it, and the dispatch follows in a compute pass - all in one command encoder,
        /// submitted once, with the table uploaded in one `writeBuffer` just before (queue writes
        /// land before the submission that follows them). Unbatched `run` is one submission per
        /// dispatch - and a per-layer SuperTrack iteration is ~1,050 dispatches (a fused one, 8).
        /// `beginBatch` shares ONE params value, so it cannot carry per-dispatch offsets.
        ///
        /// Dispatches in a row with the SAME params share a slot, a copy and a pass:
        ///
        ///     params A  A  A  B  B:   [copy A | pass: 1 2 3]  [copy B | pass: 4 5]
        ///
        /// While the profiler records, every dispatch has a pass of its own: it times passes.
        /// Pipelines, bind groups and WGSL are untouched: the uniform is still the uniform,
        /// filled on the GPU timeline instead.
        ///
        /// * Upload a recording's inputs BEFORE `beginRecording`, or at least before the dispatches
        /// that read them: a `writeBuffer` issued mid-recording lands before the WHOLE recording
        /// executes, not between its dispatches. On the CPU and worker backends `run` executes
        /// at once, as always - the same results, so every CPU-twin check covers this path.
        pub fn beginRecording(self: *Self) void {
            if (self.backend != .gpu) {
                return;
            }
            const gp: *Gpu = &self.gpu.?;
            const idle: bool = gp.rec_enc == .invalid and gp.batch_enc == .invalid;
            assertf(idle, @src(), "beginRecording: a recording or batch is already open", .{});
            // Each half of the table guarded by its OWN existence: allocating the CPU side whenever
            // the GPU side was missing would leak it on a retry.
            if (gp.rec_slots.len == 0) {
                gp.rec_slots = gp.gpa.alloc(Params, recording_slots) catch {
                    // Without the CPU side there is nothing to upload: stay unrecorded (correct,
                    // only slower).
                    return;
                };
            }
            if (gp.rec_table == .invalid) {
                gp.rec_table = wgpu.createBuffer(gp.dev, .{
                    .size = recording_slots * @sizeOf(Params),
                    .usage = .{ .copy_src = true, .copy_dst = true },
                    .label = "kompute_params_table",
                });
            }
            gp.rec_enc = wgpu.createCommandEncoder(gp.dev);
            gp.rec_count = 0;
        }

        /// Upload the params table and submit everything recorded since `beginRecording`.
        pub fn submitRecording(self: *Self) void {
            if (self.backend != .gpu) {
                return;
            }
            const gp: *Gpu = &self.gpu.?;
            if (gp.rec_enc == .invalid) {
                return; // beginRecording stayed unrecorded (no table): nothing is open
            }
            flushRecording(gp);
        }

        /// The pass that a recorded dispatch with `params` goes into: the open one, if the dispatch before it had the
        /// same. Otherwise the params go into the table's next slot, and a copy of that slot into the uniform is
        /// encoded before a new pass. The copies execute in order on the GPU timeline, so every dispatch sees exactly
        /// its own params.
        fn recordedPass(
            gp: *Gpu,
            params: *const Params,
            kernel_name: []const u8,
        ) wgpu.ComputePassEncoderHandle {
            var slot: u32 = gp.rec_base + gp.rec_count;
            const has_the_same: bool = gp.rec_count > 0 and meta.eql(gp.rec_slots[slot - 1], params.*);
            if (!has_the_same) {
                if (slot == recording_slots) {
                    // The ring's end: submit what is recorded, carry on from its start.
                    flushRecording(gp);
                    gp.rec_base = 0;
                    gp.rec_enc = wgpu.createCommandEncoder(gp.dev);
                    slot = 0;
                }
                endRecordedPass(gp);
                gp.rec_slots[slot] = params.*;
                const size: u32 = @sizeOf(Params);
                wgpu.copyBufferToBuffer(gp.rec_enc, gp.rec_table, slot * size, gp.uniform, 0, size);
                gp.rec_count += 1;
            }
            if (profiler.isRecording()) {
                endRecordedPass(gp); // it times passes, so each kernel gets its own
            }
            if (gp.rec_pass == .invalid) {
                gp.rec_pass = compute_pass.beginKernel(gp.rec_enc, kernel_name);
            }
            return gp.rec_pass;
        }

        fn endRecordedPass(gp: *Gpu) void {
            if (gp.rec_pass != .invalid) {
                compute_pass.end(gp.rec_pass);
                gp.rec_pass = .invalid;
            }
        }

        fn flushRecording(gp: *Gpu) void {
            if (gp.rec_count > 0) {
                const used: []const Params = gp.rec_slots[gp.rec_base..][0..gp.rec_count];
                const at: u32 = gp.rec_base * @sizeOf(Params);
                wgpu.queueWriteBuffer(gp.queue, gp.rec_table, at, sliceAsBytes(used));
            }
            // With timings, the mark that ends the recording's last segment, into the pass of its last dispatch.
            timeSubmissionEnd(gp, gp.rec_pass);
            endRecordedPass(gp);
            const cmd: wgpu.CommandBufferHandle = wgpu.finishCommandEncoder(gp.rec_enc);
            submitDispatch(gp, cmd);
            gp.rec_enc = .invalid;
            // * The next recording continues AFTER these slots. Restarting at slot 0 made two
            // recordings in a frame (SuperTrack's world and policy steps) write the table's same
            // bytes twice: correct by WebGPU's queue ordering (each write lands before the
            // submission after it), but a clobber under the smoke runner's frame model, and
            // needlessly fragile. A ring costs nothing.
            gp.rec_base = (gp.rec_base + gp.rec_count) % recording_slots;
            gp.rec_count = 0;
            // The uniform now holds the LAST slot's params, written on the GPU: the host's record
            // of what it holds is stale, and an unbatched `run` must upload its own again.
            gp.uniform_synced = null;
        }

        /// A BATCH INSIDE A RECORDING IS PART OF THE RECORDING: its dispatches are recorded with the others, each with
        /// its own params slot, and `endBatch` submits nothing - so a caller that batches (a simulator's decision)
        /// can be recorded whole by whoever calls it, one submission in all.
        pub fn beginBatch(self: *Self, params: Params) void {
            self.params = params;
            if (self.backend != .gpu) {
                return;
            }
            const gp: *Gpu = &self.gpu.?;
            if (gp.rec_enc != .invalid) {
                return;
            }
            assertf(gp.batch_enc == .invalid, @src(), "beginBatch: a batch is already open", .{});
            gp.batch_params = params;
            self.syncParamsUniform(gp);
            gp.batch_enc = wgpu.createCommandEncoder(gp.dev);
            gp.batch_pass = compute_pass.begin(gp.batch_enc);
        }

        /// Close + submit the open batch.
        pub fn endBatch(self: *Self) void {
            if (self.backend != .gpu) {
                return;
            }
            const gp: *Gpu = &self.gpu.?;
            // A batch begun inside a recording opened nothing (`beginBatch`): the recording holds its dispatches.
            if (gp.rec_enc != .invalid) {
                return;
            }
            assertf(gp.batch_enc != .invalid, @src(), "endBatch: no batch is open", .{});
            // The uniform was written once at beginBatch; if params changed since,
            // those changes never reached the GPU (batched dispatches don't
            // re-upload). That's a silent-stale bug - flag it by name.
            assertf(
                meta.eql(self.params, gp.batch_params),
                @src(),
                "endBatch: params changed during the batch — pass them to beginBatch(params), " ++
                    "not after (a post-beginBatch change is silently ignored on-device)",
                .{},
            );
            timeSubmissionEnd(gp, gp.batch_pass);
            compute_pass.end(gp.batch_pass);
            const cmd: wgpu.CommandBufferHandle = wgpu.finishCommandEncoder(gp.batch_enc);
            submitDispatch(gp, cmd);
            gp.batch_enc = .invalid;
            gp.batch_pass = .invalid;
        }

        /// Log a human-readable summary of the compiled pipeline: per kernel, its
        /// workgroup size, the buffer fields it actually binds (with their binding
        /// numbers), and the last dispatch width it ran at. A debugging aid - call
        /// it after init (or after a frame) to SEE what got wired, instead of
        /// decoding the wasm. Example line:
        ///   clearGrid  wg=256  binds:[P@0 grid_counts@1]  last n=1024
        /// CPU backend: kernels are ordinary Zig fns with no GPU bindings, so it
        /// just notes that.
        pub fn describe(self: *Self) void {
            const gp: *Gpu = if (self.gpu) |*g| g else {
                std.log.info(
                    "Compute({s}): CPU backend — {d} buffer fields; kernels run as Zig fns (no GPU bindings).",
                    .{ @typeName(M), field_count },
                );
                return;
            };
            std.log.info(
                "Compute({s}): GPU — {d} kernels, workgroup={d}:",
                .{ @typeName(M), gp.kernel_names.len, M.config.workgroup },
            );
            for (gp.kernel_names, 0..) |kn, i| {
                // Assemble this kernel's "field@binding" list into a stack buffer
                // (no allocation for a debug print). 512 bytes comfortably holds
                // every field even for the widest Buffers.
                var buf: [512]u8 = undefined;
                var len: usize = 0;
                inline for (buffer_field_names, 0..) |fname, fi| {
                    if (gp.kernel_used[i][fi]) {
                        const part: []u8 = bufPrint(
                            buf[len..],
                            "{s}@{d} ",
                            .{ fname, gp.bindings[fi] },
                        ) catch buf[len..len];
                        len += part.len;
                    }
                }
                std.log.info(
                    "  {s}  wg={d}  binds:[P@{d} {s}]  last n={d}",
                    .{ kn, M.config.workgroup, gp.uniform_binding, buf[0..len], gp.kernel_last_n[i] },
                );
            }
        }

        /// Whether this module reads ranges rather than keeping a mirror (`kompute.Readback`), and its staging buffer's
        /// bytes when it does. A module whose `config` is a plain struct literal without the fields keeps the mirror.
        const reads_ranges: bool = @hasField(@TypeOf(M.config), "readback") and M.config.readback == .ranges;
        const staging_bytes: u32 = if (@hasField(@TypeOf(M.config), "staging_bytes")) M.config.staging_bytes else 0;
        comptime {
            // A GPU copy moves whole 4-byte words: the staging buffer's chunks must be a positive multiple of 4.
            const staging_fits_words: bool = staging_bytes > 0 and staging_bytes % 4 == 0;
            if (reads_ranges and !staging_fits_words) {
                @compileError("a `.ranges` module's `staging_bytes` must be a positive multiple of 4");
            }
        }

        /// Whether this module recovers its index from rows of workgroups (`kompute.Config.large_dispatch`). A module
        /// whose `config` is a plain struct literal without the field dispatches one row.
        const large_dispatch: bool = @hasField(@TypeOf(M.config), "large_dispatch") and M.config.large_dispatch;

        /// Run kernel `name` over exactly `n` invocations. `n` is the dispatch
        /// width FOR THIS CALL - explicit, because a multi-kernel pipeline mixes
        /// widths (clearGrid over grid_cells, the particle kernels over
        /// num_particles, prefixSum over 1). Passing it per call kills the old
        /// footgun of a mutable `pipe.count` you had to re-set between kernels:
        /// forget, and a kernel silently dispatched the PREVIOUS kernel's width.
        ///   CPU: a plain `for id in 0..n` loop calling the kernel (the dual-shape
        ///        source runs as ordinary Zig).
        ///   GPU: dispatch `ceil(n / config.workgroup)` workgroups - into the open
        ///        batch pass if one is active, else a fresh single-dispatch submit.
        /// Readback is unaffected by `n`; it slices by `element_count` (set once).
        pub fn run(self: *Self, comptime name: []const u8, n: u32) void {
            const no_push_constants: []const u8 = &.{};
            self.dispatchKernel(name, n, false, no_push_constants);
        }

        /// `run`, with PUSH CONSTANTS for this dispatch (`kompute`'s `PushConstants`): `values` are written into the
        /// command stream just before the dispatch, so each dispatch of a batch carries its own - what a kernel run
        /// once for each level of a tree needs, the level pushed every time:
        ///
        ///     one batch:   [ push level 0 | dispatch ]  [ push level 1 | dispatch ]  [ push level 2 | dispatch ]
        ///
        /// On the CPU twin the values go into the module's variable the kernel loop reads (`g.push()`). Native only:
        /// WebGPU has no push constants, so a browser build that calls this does not compile.
        pub fn runPushed(
            self: *Self,
            comptime name: []const u8,
            n: u32,
            values: M.PushConstants,
        ) void {
            if (comptime host.is_browser) {
                @compileError("runPushed: push constants are native only, and WebGPU has none");
            }
            M.g.pushed_values = values;
            const values_bytes: []const u8 = asBytes(&values);
            self.dispatchKernel(name, n, true, values_bytes);
        }

        /// Push constants for the pass's next dispatch (`wgpu_vulkan.computePassSetPushConstants`): nothing to do
        /// without a GPU.
        fn pushValues(pass: wgpu.ComputePassEncoderHandle, bytes: []const u8) void {
            if (comptime !host.has_gpu) {
                return;
            }
            wgpu.vulkan_host.computePassSetPushConstants(@backingInt(pass), bytes.ptr, bytes.len);
        }

        /// How many of a pipe's pipelines are ready, of how many (`pipelineProgress`).
        pub const PipelineProgress = struct {
            ready: u32,
            total: u32,

            pub fn isComplete(progress: PipelineProgress) bool {
                return progress.ready == progress.total;
            }
        };

        /// HOW FAR THE PIPE's PIPELINES HAVE COME. A pipe made by `initGpu`, and a pipe on the CPU, are complete at
        /// once. A pipe made by `initGpuInBackground` asks the host about each pipeline while any is pending: a page
        /// calls this once a frame and dispatches nothing until it is complete - from then on the pipe is as any
        /// other. A pipeline the browser refused stops the page here, by its kernel's name.
        pub fn pipelineProgress(self: *Self) PipelineProgress {
            const kernel_count: u32 = @intCast(M.kernels.len);
            if (self.backend != .gpu) {
                return .{ .ready = kernel_count, .total = kernel_count };
            }
            const gp: *Gpu = &self.gpu.?;
            const pipeline_count: u32 = @intCast(gp.pipelines.len);
            if (!gp.pipelines_pending) {
                return .{ .ready = pipeline_count, .total = pipeline_count };
            }
            var ready: u32 = 0;
            for (gp.pipelines, gp.kernel_names) |pipeline, kernel_name| {
                const state: wgpu.PipelineState = wgpu.computePipelineState(pipeline);
                const was_refused: bool = state == .failed;
                assertf(!was_refused, @src(), "kernel '{s}': the browser refused its compute pipeline", .{kernel_name});
                if (state == .ready) {
                    ready += 1;
                }
            }
            if (ready == pipeline_count) {
                gp.pipelines_pending = false;
            }
            return .{ .ready = ready, .total = pipeline_count };
        }

        /// PREPARE ONE KERNEL FOR DISPATCH WITHOUT BLOCKING THE FRAME (`initGpuLazy`).
        /// On a CPU, measure, or worker pipe, returns `true` at once.
        /// On a GPU pipe whose pipelines wait (`PipelinesMade.at_first_dispatch`), the first call for `name` compiles
        /// ONLY that kernel in the background (`createComputePipelineInBackground`) and returns `false` while the
        /// browser is compiling it, then `true` once `.ready`. Calling `prepareKernel` sequentially for the kernels
        /// actually needed (e.g. display first, then the active ray tracer) avoids compiling all shaders simultaneously
        /// on mobile GPU drivers and never compiles unused kernels. On native hosts, compilation completes in the call
        /// and returns `true` immediately. A pipeline the browser refused trips an assert naming the kernel.
        pub fn prepareKernel(self: *Self, comptime name: []const u8) bool {
            // Validate `name` against the module's kernel lists at compile time, matching `run`.
            _ = comptime kernelIndex(name);
            if (self.backend != .gpu) {
                return true;
            }
            const gp: *Gpu = &self.gpu.?;
            const stand_in: ?u16 = self.standInFor(name);
            const run_name: []const u8 = if (stand_in) |native_index| nativeKernelName(native_index) else name;
            const ki: usize = blk: {
                for (gp.kernel_names, 0..) |kn, idx| {
                    if (eql(u8, kn, run_name)) {
                        break :blk idx;
                    }
                }
                assertUnreachable(@src(), "prepareKernel: kernel '{s}' is not registered with this pipe", .{run_name});
                unreachable;
            };
            var pipeline: wgpu.ComputePipelineHandle = gp.pipelines[ki];
            if (pipeline == .invalid) {
                const kept: WaitingPipelines = gp.waiting orelse {
                    assertUnreachable(@src(), "prepareKernel: kernel '{s}' has no waiting source", .{run_name});
                    unreachable;
                };
                const module: wgpu.ShaderModuleHandle = wgpu.createShaderModuleWgsl(gp.dev, kept.sources[ki], run_name);
                assertf(module != .invalid, @src(), "kernel '{s}': WGSL module failed to compile", .{run_name});
                const pipeline_layout: wgpu.PipelineLayoutHandle = kept.pipeline_layouts[ki];
                pipeline = wgpu.createComputePipelineInBackground(
                    gp.dev,
                    pipeline_layout,
                    module,
                    run_name,
                    run_name,
                );
                assertf(pipeline != .invalid, @src(), "kernel '{s}': compute pipeline failed to build", .{run_name});
                gp.pipelines[ki] = pipeline;
                kept.releaseLayouts(ki);
                wgpu.destroyShaderModule(module);
            }
            const state: wgpu.PipelineState = wgpu.computePipelineState(pipeline);
            const was_refused: bool = state == .failed;
            assertf(!was_refused, @src(), "kernel '{s}': the browser refused its compute pipeline", .{run_name});
            return state == .ready;
        }

        /// One pipeline's making (`pipelineMakings`): its kernel, and the milliseconds the host took over it.
        pub const PipelineMaking = struct {
            kernel: []const u8,
            milliseconds: f64,
        };

        /// EACH PIPELINE's MAKING into `makings`, in the pipe's kernel order; returns how many were written - the
        /// pipe's kernels, or `makings.len` if that is fewer. The milliseconds are the browser's own, from asking for
        /// a pipeline to having it: zero for a pipeline made in the call, waiting, or still pending, and on a native
        /// host. Nothing is written for a pipe on the CPU.
        pub fn pipelineMakings(self: *const Self, makings: []PipelineMaking) usize {
            if (self.backend != .gpu) {
                return 0;
            }
            const gp: *const Gpu = &self.gpu.?;
            const written: usize = @min(makings.len, gp.pipelines.len);
            for (makings[0..written], gp.pipelines[0..written], gp.kernel_names[0..written]) |*making, pipeline, name| {
                const ms: f64 = if (pipeline == .invalid) 0 else wgpu.computePipelineMilliseconds(pipeline);
                making.* = .{ .kernel = name, .milliseconds = ms };
            }
            return written;
        }

        /// A PIPE's TIMINGS (`enableTimings`): the pool its marks are written into, the segments closed since the last
        /// read, and the segment open in the submission being encoded.
        const Timing = struct {
            pool: u32,
            per_dispatch: bool,
            /// Marks written since the last read - mark i is the pool's timestamp i - of `mark_capacity`.
            marks_used: u32 = 0,
            mark_capacity: u32,
            /// The segments closed since the last read, the first `segment_count` of the list: fewer than the marks.
            segments: []Segment,
            segment_count: u32 = 0,
            open: ?OpenSegment = null,
            /// Dispatches no segment covers: the marks had run out.
            untimed_dispatches: u32 = 0,
            /// The marks' ticks as the device answers them: `readTimings`' scratch.
            ticks: []u64,
        };

        /// A run of dispatches between two marks: the phase it was dispatched under, its kernel - on a pipe timing
        /// per dispatch; null where a segment may hold several kernels' dispatches - and its two marks.
        const Segment = struct {
            phase: u32,
            kernel: ?u32,
            first_mark: u32,
            last_mark: u32,
        };

        /// The segment a submission's next dispatch may join: `Segment` without its last mark.
        const OpenSegment = struct {
            phase: u32,
            kernel: ?u32,
            first_mark: u32,
        };

        /// TIME THIS PIPE's WORK ON THE GPU. From now on the pipe writes MARKS into its command stream - the device's
        /// clock, taken once the work before the mark has finished - and the dispatches between two marks are a
        /// SEGMENT, timed by the marks' difference:
        ///
        ///     one submission:   mark | dispatches of phase A | mark | dispatches of phase B | mark
        ///                              a segment under A            a segment under B
        ///
        /// A segment begins at a submission's first dispatch and wherever the PHASE changes (`setPhase`: what the
        /// caller says its dispatches are for), and the last ends with the submission. The time between two
        /// submissions, while the device waits for the host, is in no segment. With `per_dispatch` every dispatch
        /// is a segment of its own, and a read tells each kernel's time. `readTimings` waits for the device, sums
        /// the segments by phase and by kernel, and starts the marks over.
        ///
        /// BOTH ENDS OF A SEGMENT ARE TAKEN AT THE BOTTOM OF THE PIPELINE - when the work before the mark has
        /// finished, not when the device reaches the mark. Two segments that follow each other therefore share one
        /// mark, and the segments' times add up with nothing counted twice: a mark at the top of the pipeline could
        /// be taken while the dispatch before it still ran.
        ///
        /// Native only - Vulkan's timestamps; WebGPU's cover render passes alone - and a pipe on the CPU has nothing
        /// to time. Returns whether the pipe is now timed: false on the CPU, and on a device whose compute queue
        /// writes no timestamps (`ComputeCapabilities.timestamps_in_compute`), where every read reports nothing.
        /// Memory: the segments' list and the ticks' scratch, the pipe's, freed with it.
        pub fn enableTimings(self: *Self, options: TimingOptions) Allocator.Error!bool {
            if (comptime host.is_browser) {
                @compileError("enableTimings: GPU timestamps for compute are native only");
            }
            if (self.backend != .gpu) {
                return false;
            }
            const gp: *Gpu = &self.gpu.?;
            if (gp.timing != null) {
                return true;
            }
            const capabilities: wgpu.vulkan_host.ComputeCapabilities = wgpu.computeCapabilities();
            if (!capabilities.timestamps_in_compute) {
                return false;
            }
            // A segment needs two marks: its start, and the one kept back for its end.
            assertf(options.mark_capacity >= 2, @src(), "enableTimings: {d} marks, a segment needs two", .{
                options.mark_capacity,
            });
            const segments: []Segment = try gp.gpa.alloc(Segment, options.mark_capacity);
            errdefer gp.gpa.free(segments);
            const ticks: []u64 = try gp.gpa.alloc(u64, options.mark_capacity);
            const pool: u32 = wgpu.vulkan_host.createTimestampPool(options.mark_capacity);
            gp.timing = .{
                .pool = pool,
                .per_dispatch = options.per_dispatch,
                .mark_capacity = options.mark_capacity,
                .segments = segments,
                .ticks = ticks,
            };
            return true;
        }

        /// The phase the pipe's next dispatches are timed under (`enableTimings`): a number of the caller's own
        /// meaning - a training round's parts, say. Kept on every backend and on a pipe that times nothing, so a
        /// caller sets it without asking.
        pub fn setPhase(self: *Self, phase: u32) void {
            self.phase = phase;
        }

        /// The mean time of one run of each kernel since the last call, in microseconds, in the order of
        /// `kernelNames`: for a panel that shows where the time goes. A kernel that did not run keeps its number. The
        /// first call begins to measure. It waits for the device (`readTimings`), so ask now and then, not every
        /// frame. False where no times are told: in a browser, on the processor, and in a ship build, which waits for
        /// no measurement (`enableTimings` still times there, for a program that measures on purpose).
        pub fn kernelMicroseconds(self: *Self, means: []f64) bool {
            if (comptime host.is_browser or !profiler.enabled) {
                return false;
            }
            const tells_time: bool = self.enableTimings(.{ .per_dispatch = true }) catch false;
            if (!tells_time) {
                return false;
            }
            const most_kernels: usize = 64;
            const kernel_count: usize = self.kernelNames().len;
            zm.assert(kernel_count <= most_kernels and means.len == kernel_count, @src());
            var sums: [most_kernels]f64 = @splat(0);
            var runs: [most_kernels]u64 = @splat(0);
            var all_microseconds: [1]f64 = .{0};
            var all_runs: [1]u32 = .{0};
            _ = self.readTimings(&all_microseconds, &all_runs, sums[0..kernel_count], runs[0..kernel_count]);
            for (means, sums[0..kernel_count], runs[0..kernel_count]) |*mean, sum, count| {
                mean.* = if (count > 0) sum / _f64(count) else mean.*;
            }
            return true;
        }

        /// SHARES THE MACHINE (`MachineShare`): from now on each of this pipe's submissions of dispatches is waited
        /// for and followed by the rest the share asks. The pipes of one device take one value, which outlives them.
        /// A share of 1 leaves the pipe as it was, and so does a pipe on the CPU, which has no device to rest.
        pub fn shareMachine(self: *Self, machine_share: *MachineShare) void {
            if (self.backend != .gpu) {
                return;
            }
            const gp: *Gpu = &self.gpu.?;
            gp.machine_share = if (machine_share.rests()) machine_share else null;
        }

        /// The pipe's kernels by name, in the order `readTimings` reports them: the order the pipe was made with.
        /// None on the CPU.
        pub fn kernelNames(self: *const Self) []const []const u8 {
            if (self.backend != .gpu) {
                return &.{};
            }
            return self.gpu.?.kernel_names;
        }

        /// THE TIME SINCE THE LAST READ, BY PHASE AND BY KERNEL. Each closed segment's time on the GPU, in
        /// microseconds, is ADDED to its phase's entry of `phase_microseconds` and counted in `phase_segments` -
        /// added, so the pipes of one device fill the same sums, one read after another. On a pipe timing per
        /// dispatch each segment is also added to its kernel's entry of `kernel_microseconds` and counted in
        /// `kernel_dispatches`, in the pipe's kernel order (`kernelNames`); a caller that wants no kernels passes
        /// empty slices. Then the marks start over.
        ///
        /// IT WAITS until the device has finished everything submitted to it so far - this pipe's work and every
        /// other's - so that every mark holds this read's tick, and none an earlier read's. So it is called outside
        /// a batch or recording, whose commands are not yet submitted, and when the caller is ready to wait: a
        /// round's end. A segment's time is its two marks' difference in the clock's ticks (`ticksBetween`) times
        /// the tick's nanoseconds. A pipe that times nothing reports nothing and adds nothing.
        pub fn readTimings(
            self: *Self,
            phase_microseconds: []f64,
            phase_segments: []u32,
            kernel_microseconds: []f64,
            kernel_dispatches: []u64,
        ) TimingsRead {
            if (comptime host.is_browser) {
                @compileError("readTimings: GPU timestamps for compute are native only");
            }
            if (self.backend != .gpu) {
                return .{};
            }
            const gp: *Gpu = &self.gpu.?;
            if (gp.timing == null) {
                return .{};
            }
            const timing: *Timing = &gp.timing.?;
            const outside_batch: bool = gp.batch_enc == .invalid and gp.rec_enc == .invalid;
            assertf(outside_batch, @src(), "readTimings inside an open batch or recording", .{});
            // Every submission closes its last segment, so none is open here.
            assertf(timing.open == null, @src(), "readTimings with a segment open", .{});
            const capabilities: wgpu.vulkan_host.ComputeCapabilities = wgpu.computeCapabilities();
            var read: TimingsRead = .{
                .untimed_dispatches = timing.untimed_dispatches,
                .tick_nanoseconds = capabilities.timestamp_period_ns,
                .valid_bits = capabilities.timestamp_valid_bits,
            };
            const marks_used: u32 = timing.marks_used;
            const segment_count: u32 = timing.segment_count;
            // The marks start over whatever the device answers.
            timing.marks_used = 0;
            timing.segment_count = 0;
            timing.untimed_dispatches = 0;
            if (segment_count == 0) {
                return read;
            }
            const ticks: []u64 = timing.ticks[0..marks_used];
            const answered: bool = wgpu.vulkan_host.timestampPoolRead(timing.pool, 0, marks_used, ticks.ptr);
            if (!answered) {
                return read;
            }
            const wants_kernels: bool = timing.per_dispatch and kernel_microseconds.len > 0;
            for (timing.segments[0..segment_count]) |segment| {
                const first_tick: u64 = ticks[segment.first_mark];
                const last_tick: u64 = ticks[segment.last_mark];
                const elapsed_ticks: u64 = ticksBetween(first_tick, last_tick, read.valid_bits);
                const microseconds: f64 = _f64(elapsed_ticks) * read.tick_nanoseconds / 1000.0;
                phase_microseconds[segment.phase] += microseconds;
                phase_segments[segment.phase] += 1;
                if (!wants_kernels) {
                    continue;
                }
                const kernel: u32 = segment.kernel orelse continue;
                kernel_microseconds[kernel] += microseconds;
                kernel_dispatches[kernel] += 1;
            }
            // The marks were written in the order the device ran them: the first and the last bound the read.
            read.segments = segment_count;
            read.first_tick = ticks[0];
            read.last_tick = ticks[marks_used - 1];
            return read;
        }

        /// WITH TIMINGS, BEFORE A DISPATCH IS ENCODED into `pass`: the dispatch joins the open segment where it
        /// continues it - the same phase, on a pipe not timing per dispatch - and otherwise a mark ends the open
        /// segment and begins the dispatch's own. A mark is kept back for an open segment's end, so a segment once
        /// open is always closed; a dispatch that finds no mark left is counted untimed. Nothing on the web or
        /// without a GPU.
        fn timeDispatch(
            self: *const Self,
            gp: *Gpu,
            pass: wgpu.ComputePassEncoderHandle,
            kernel_index: usize,
        ) void {
            if (comptime host.is_browser or !host.has_gpu) {
                return;
            }
            if (gp.timing == null) {
                return;
            }
            const timing: *Timing = &gp.timing.?;
            const kernel: ?u32 = if (timing.per_dispatch) @intCast(kernel_index) else null;
            if (timing.open) |open| {
                const continues: bool = !timing.per_dispatch and open.phase == self.phase;
                if (continues) {
                    return;
                }
                // One mark ends the open segment and begins the next - if a mark is left to end that one.
                const boundary: u32 = writeMark(timing, pass);
                closeSegment(timing, open, boundary);
                const has_mark_for_its_end: bool = timing.marks_used < timing.mark_capacity;
                if (!has_mark_for_its_end) {
                    timing.open = null;
                    timing.untimed_dispatches += 1;
                    return;
                }
                timing.open = .{ .phase = self.phase, .kernel = kernel, .first_mark = boundary };
                return;
            }
            // No segment open: the dispatch's own start, with a mark kept back for its end.
            const has_both_marks: bool = timing.marks_used + 2 <= timing.mark_capacity;
            if (!has_both_marks) {
                timing.untimed_dispatches += 1;
                return;
            }
            const start_mark: u32 = writeMark(timing, pass);
            timing.open = .{ .phase = self.phase, .kernel = kernel, .first_mark = start_mark };
        }

        /// WITH TIMINGS, AFTER A SUBMISSION's LAST DISPATCH, into `pass`: the mark that ends the open segment. What
        /// the device does after it, until the next submission's first mark, is in no segment.
        fn timeSubmissionEnd(gp: *Gpu, pass: wgpu.ComputePassEncoderHandle) void {
            if (comptime host.is_browser or !host.has_gpu) {
                return;
            }
            if (gp.timing == null) {
                return;
            }
            const timing: *Timing = &gp.timing.?;
            const open: OpenSegment = timing.open orelse return;
            const end_mark: u32 = writeMark(timing, pass);
            closeSegment(timing, open, end_mark);
            timing.open = null;
        }

        /// The next mark, written into `pass`'s command stream: its timestamp reset, then the device's clock taken at
        /// the bottom of the pipeline - once the work before it has finished. Its number.
        fn writeMark(timing: *Timing, pass: wgpu.ComputePassEncoderHandle) u32 {
            const mark: u32 = timing.marks_used;
            const pass_id: u32 = @backingInt(pass);
            wgpu.vulkan_host.computePassResetTimestamps(pass_id, timing.pool, mark, 1);
            const after_the_work_before: bool = true;
            wgpu.vulkan_host.computePassWriteTimestamp(pass_id, timing.pool, mark, after_the_work_before);
            timing.marks_used += 1;
            return mark;
        }

        /// The open segment, closed at `last_mark`, into the list a read sums.
        fn closeSegment(
            timing: *Timing,
            open: OpenSegment,
            last_mark: u32,
        ) void {
            timing.segments[timing.segment_count] = .{
                .phase = open.phase,
                .kernel = open.kernel,
                .first_mark = open.first_mark,
                .last_mark = last_mark,
            };
            timing.segment_count += 1;
        }

        /// The timings' pool and lists released with the pipe.
        fn destroyTimings(gp: *Gpu) void {
            if (comptime host.is_browser or !host.has_gpu) {
                return;
            }
            const timing: Timing = gp.timing orelse return;
            wgpu.vulkan_host.timestampPoolDestroy(timing.pool);
            gp.gpa.free(timing.segments);
            gp.gpa.free(timing.ticks);
            gp.timing = null;
        }

        /// A kernel's place among the module's kernels (`M.kernels`), then its native ones (`native_kernel_names`). A
        /// kernel neither list names cannot be run: the lists are what a device's modules are compiled with, so such a
        /// kernel would run on the CPU and on no GPU.
        fn kernelIndex(comptime name: []const u8) usize {
            @setEvalBranchQuota(100_000);
            for (M.kernels, 0..) |kernel, index| {
                if (eql(u8, kernel, name)) {
                    return index;
                }
            }
            for (native_kernel_names, 0..) |kernel, native_index| {
                if (eql(u8, kernel, name)) {
                    return M.kernels.len + native_index;
                }
            }
            @compileError("run('" ++ name ++ "'): the module's kernel lists do not name it - no device module has it");
        }

        /// The most invocations a dispatch of this module may have: its `config.dispatch_max` where it sets one, else
        /// its `config.max`, the length of its buffers.
        fn dispatchCapacity() u32 {
            const sets_dispatch_max: bool = @hasField(@TypeOf(M.config), "dispatch_max") and M.config.dispatch_max > 0;
            return if (sets_dispatch_max) M.config.dispatch_max else M.config.max;
        }

        /// RUN NATIVE KERNEL `stand_in` WHEREVER KERNEL `kernel` IS RUN on this pipe, from now on: every `run` of
        /// `kernel` dispatches `stand_in` instead, with the same uniform and the same invocations. The stand-in is the
        /// same computation in a form only some devices run - the kit's tensor-core products in place of its
        /// register-blocked ones, where the device offers tensor cores and a run's start check passed them - so a
        /// program chooses once, after its checks, and the code that runs `kernel` stays the same on every device.
        /// The dispatch counts count the stand-in. `kernel` is one of the module's own kernels, `stand_in` one of its
        /// native kernels (`nativeKernelNames`), both taking an invocation's index alone; on a GPU, the stand-in must
        /// be in the table `initGpu` was given.
        pub fn standIn(
            self: *Self,
            comptime kernel: []const u8,
            comptime stand_in: []const u8,
        ) void {
            const kernel_index: usize = comptime kernelIndex(kernel);
            const stand_in_index: usize = comptime kernelIndex(stand_in);
            comptime {
                if (kernel_index >= M.kernels.len) {
                    @compileError("standIn: '" ++ kernel ++ "' is a native kernel: only the module's own kernels " ++
                        "have stand-ins");
                }
                if (stand_in_index < M.kernels.len) {
                    @compileError("standIn: '" ++ stand_in ++ "' is not one of the module's native kernels");
                }
                const takes_index_alone: bool = @TypeOf(@field(M, kernel)) == fn (u32) void and
                    @TypeOf(@field(M, stand_in)) == fn (u32) void;
                if (!takes_index_alone) {
                    @compileError("standIn: both kernels must take an invocation's index alone");
                }
            }
            self.stand_ins[kernel_index] = @intCast(stand_in_index);
        }

        /// The native kernel standing in for kernel `name` on this pipe (`standIn`), by its place among every kernel -
        /// none for a kernel nothing stands in for, for a native kernel itself, and in a module that names no kernels.
        fn standInFor(self: *const Self, comptime name: []const u8) ?u16 {
            if (comptime !has_stand_ins) {
                return null;
            }
            const kernel_index: usize = comptime kernelIndex(name);
            if (comptime kernel_index >= M.kernels.len) {
                return null;
            }
            return self.stand_ins[kernel_index];
        }

        /// How many times this pipe has dispatched kernel `name` (`dispatch_counts`): a stand-in's dispatches are its
        /// own, not the kernel's it stands in for (`standIn`).
        pub fn dispatchesOf(self: *const Self, comptime name: []const u8) u32 {
            const kernel_index: usize = comptime kernelIndex(name);
            return self.dispatch_counts[kernel_index];
        }

        /// The name of the native kernel at `index` among every kernel, in `kernelIndex`'s order: a stand-in's, which
        /// a GPU pipe finds its pipeline by.
        fn nativeKernelName(index: usize) []const u8 {
            // Only a module that may have stand-ins reaches here (`has_stand_ins`): any other has no native table.
            if (comptime !has_stand_ins) {
                unreachable;
            }
            return native_kernel_names[index - M.kernels.len];
        }

        /// The native kernel at `index` among every kernel, as a function of an invocation's index: what the CPU twin
        /// runs a stand-in through (`standIn` checks each stand-in's form).
        fn nativeKernelFunction(index: usize) *const fn (u32) void {
            // Only a module that may have stand-ins reaches here (`has_stand_ins`): any other has no native table.
            if (comptime !has_stand_ins) {
                unreachable;
            }
            const NativeTable: type = [native_kernel_names.len]*const fn (u32) void;
            const functions: NativeTable = comptime table: {
                var native_functions: NativeTable = undefined;
                for (native_kernel_names, 0..) |native_name, native_index| {
                    native_functions[native_index] = &@field(M, native_name);
                }
                break :table native_functions;
            };
            return functions[index - M.kernels.len];
        }

        /// `run` and `runPushed`'s body: `pushes` (compile-time, so a module that never pushes never reaches the
        /// native call) says whether `push_bytes` go into the pass before the dispatch. A kernel with a stand-in
        /// (`standIn`) dispatches the stand-in.
        fn dispatchKernel(
            self: *Self,
            comptime name: []const u8,
            n: u32,
            comptime pushes: bool,
            push_bytes: []const u8,
        ) void {
            const stand_in: ?u16 = self.standInFor(name);
            if (comptime counts_dispatches) {
                const kernel_index: usize = comptime kernelIndex(name);
                const counted_index: usize = stand_in orelse kernel_index;
                self.dispatch_counts[counted_index] +|= 1;
            }
            assertf(n > 0, @src(), "run('" ++ name ++ "'): n must be > 0", .{});
            const capacity: u32 = comptime dispatchCapacity();
            assertf(
                n <= capacity,
                @src(),
                "run('" ++ name ++ "'): n={d} exceeds the module's dispatch capacity {d} (config.max, or dispatch_max)",
                .{ n, capacity },
            );
            switch (self.backend) {
                .measure => {},
                .cpu => if (comptime has_cpu_twin) {
                    // `M.g.P` is set either way: the LEAN form reads it through `g.uniform()`,
                    // and the stock form's `Ctx` carries a copy.
                    M.g.P = self.params;
                    if (stand_in) |native_index| {
                        const native_kernel: *const fn (u32) void = nativeKernelFunction(native_index);
                        var native_id: u32 = 0;
                        while (native_id < n) : (native_id += 1) {
                            native_kernel(native_id);
                        }
                        return;
                    }
                    var id: u32 = 0;
                    while (id < n) : (id += 1) {
                        // ** A LEAN KERNEL TAKES THE RAW INDEX, a stock one takes a `Ctx`. The
                        // signature is the discriminator, so a file can mix both forms and
                        // neither has to declare which it is. Without this the CPU driver only
                        // spoke the `Ctx` dialect, and `installKernelLean` compiled but could
                        // never be run on the host - half a merge.
                        // Compared as a TYPE rather than through `@typeInfo`: on
                        // 0.17.0-dev.1980 `Type.Fn` no longer carries `.params`, and a direct
                        // comparison needs no reflection to survive.
                        const takes_raw_id: bool = @TypeOf(@field(M, name)) == fn (u32) void;
                        if (takes_raw_id) {
                            @field(M, name)(id);
                        } else {
                            @field(M, name)(.{ .id = id, .params = self.params });
                        }
                    }
                } else {
                    unreachable;
                },
                // The same loop, somewhere else. Three things diverge from `.cpu`, and
                // they are the price of not freezing the frame:
                //
                //   1. It is ASYNCHRONOUS. `readLatest` returns null until the job lands
                //      - as the GPU arm already does, so an app written for `.gpu` needs
                //      no change.
                //   2. It runs ONE JOB AT A TIME. A `run` issued while a job is still out
                //      is DROPPED, because two jobs would both write back into the same
                //      mirror. `.cpu` and `.gpu` would simply run again; this cannot.
                //   3. It copies the WHOLE `Buffers` to the worker and back, every
                //      dispatch. Fine for one-shot work with modest state; a poor trade
                //      for a megabyte of particles you wanted stepped every frame. That
                //      is what `.gpu` is for.
                .worker => {
                    // Gated on `kernels` so a module that never opts in pays NOTHING for
                    // this arm - an untaken comptime `if` is never analyzed, so none of
                    // the jobs machinery is linked. Selecting `.worker` requires
                    // `initWorker`, which is a compile error without it - or without the
                    // module's CPU twin, which the worker runs.
                    if (comptime has_cpu_twin and @hasDecl(M, "kernels")) {
                        // A worker's job runs a kernel its registry names at compile time: no stand-in reaches it.
                        assertf(stand_in == null, @src(), "run('" ++ name ++ "'): no stand-in runs on a worker", .{});
                        const wk: *Worker = &(self.worker orelse {
                            assertUnreachable(@src(), "run('" ++ name ++ "'): .worker needs initWorker(gpa)", .{});
                            return;
                        });
                        if (wk.job.inFlight()) {
                            return; // still working on the last one - see (2) above
                        }
                        wk.job = komputeRegistry(M).submit(
                            wk.gpa,
                            komputeKernel(M, name),
                            .{ .n = n, .params = self.params },
                            asBytes(wk.mirror), // OUR state, not the module's
                        ) catch |err| blk: {
                            std.log.err("Compute.run('" ++ name ++ "') on .worker: {s}", .{@errorName(err)});
                            break :blk .{};
                        };
                    }
                },
                .gpu => {
                    const gp: *Gpu = &self.gpu.?;
                    const workgroups: u32 = @divCeil(n, M.config.workgroup);
                    // More than one row of workgroups only for a module that recovers its index from the rows.
                    const fits_one_row: bool = workgroups <= max_workgroups_per_dimension;
                    assertf(
                        fits_one_row or large_dispatch,
                        @src(),
                        "run('" ++ name ++ "'): {d} workgroups, past {d} - a module dispatching more sets " ++
                            "`config.large_dispatch`",
                        .{ workgroups, max_workgroups_per_dimension },
                    );
                    const grid: DispatchGrid = dispatchGrid(workgroups);
                    // Find this kernel's slot so we get BOTH its pipeline and its
                    // own bind group - each kernel binds a different subset of the
                    // buffers now, so the two always travel together.
                    // The kernel dispatched: the one named, or its stand-in.
                    const run_name: []const u8 = if (stand_in) |native_index| nativeKernelName(native_index) else name;
                    const ki: usize = blk: {
                        for (gp.kernel_names, 0..) |kn, idx| {
                            if (eql(u8, kn, run_name)) {
                                break :blk idx;
                            }
                        }
                        // A correctly-registered kernel is always found; reaching
                        // here means a name typo or a kernel missing from initGpu's
                        // list. assertf gives a localized message in dev and lowers
                        // to the `unreachable` optimization hint once stripped.
                        assertUnreachable(@src(), "run: kernel '{s}' is not registered with this pipe", .{run_name});
                        unreachable;
                    };
                    // A pipe made in the background dispatches nothing until its pipelines are ready.
                    const pipelines_are_ready: bool = !gp.pipelines_pending;
                    const dispatched_early: []const u8 = "run: kernel '" ++ name ++
                        "' dispatched before the pipe's pipelines were ready (pipelineProgress)";
                    assertf(pipelines_are_ready, @src(), dispatched_early, .{});
                    const pipeline: wgpu.ComputePipelineHandle = gp.pipelineOf(ki);
                    const bind_group: wgpu.BindGroupHandle = gp.bind_groups[ki];
                    gp.kernel_last_n[ki] = n; // for describe()
                    if (gp.rec_enc != .invalid) {
                        const rp: wgpu.ComputePassEncoderHandle = recordedPass(gp, &self.params, run_name);
                        compute_pass.setPipeline(rp, pipeline);
                        compute_pass.setBindGroup(rp, 0, bind_group);
                        if (comptime pushes) {
                            pushValues(rp, push_bytes);
                        }
                        self.timeDispatch(gp, rp, ki);
                        compute_pass.dispatchWorkgroups(rp, .{ .x = grid.x, .y = grid.y });
                        return;
                    }
                    if (gp.batch_enc != .invalid) {
                        // Open batch: encode into the shared pass. Params were
                        // written once at beginBatch (all batched dispatches share
                        // them). The bind group is set PER DISPATCH now - adjacent
                        // kernels bind different buffer subsets, so it can't be
                        // hoisted to beginBatch the way the old shared one was.
                        compute_pass.setPipeline(gp.batch_pass, pipeline);
                        compute_pass.setBindGroup(gp.batch_pass, 0, bind_group);
                        if (comptime pushes) {
                            pushValues(gp.batch_pass, push_bytes);
                        }
                        self.timeDispatch(gp, gp.batch_pass, ki);
                        compute_pass.dispatchWorkgroups(gp.batch_pass, .{ .x = grid.x, .y = grid.y });
                        return;
                    }
                    self.syncParamsUniform(gp);
                    const enc: wgpu.CommandEncoderHandle = wgpu.createCommandEncoder(gp.dev);
                    const cp: wgpu.ComputePassEncoderHandle = compute_pass.beginKernel(enc, run_name);
                    compute_pass.setPipeline(cp, pipeline);
                    compute_pass.setBindGroup(cp, 0, bind_group);
                    if (comptime pushes) {
                        pushValues(cp, push_bytes);
                    }
                    self.timeDispatch(gp, cp, ki);
                    compute_pass.dispatchWorkgroups(cp, .{ .x = grid.x, .y = grid.y });
                    timeSubmissionEnd(gp, cp);
                    compute_pass.end(cp);
                    const cmd: wgpu.CommandBufferHandle = wgpu.finishCommandEncoder(enc);
                    // Both dispatch paths go through `submitDispatch`, which counts. I
                    // incremented by hand at the batched site only, and every caller using
                    // `run()` outside a batch then saw `submitted == 0` - so the sweep retired
                    // each row before its own dispatch had executed. **7 of 105 on device**,
                    // with `inf` against bars of zero: another row's data.
                    submitDispatch(gp, cmd);
                },
            }
        }

        /// Read buffer `field` back. CPU: the live slice (zero latency). GPU:
        /// frame-delayed - returns LAST frame's mapped data and kicks off this
        /// frame's copy, never stalling (null until the first readback completes).
        /// What `readGeneration` reports.
        ///
        /// A NAMED type, not an anonymous one: each `Compute(M)` instantiation would otherwise
        /// get its own incompatible anonymous struct, and a caller holding results from two
        /// pipelines - which the zimrnum sweep does, one per kernel kind - cannot put them in the
        /// same variable. The compiler says so in a message naming two generated type names,
        /// which is not a fun one to read.
        /// Submit a DISPATCH and count it.
        ///
        /// ONE FUNCTION, SO THE COUNT CANNOT BE FORGOTTEN AGAIN
        ///
        /// There are two places a dispatch reaches the queue - batched and direct - and I
        /// incremented the counter at one of them. Every caller using `run()` outside a batch
        /// then saw `submitted == 0`, so the sweep's `mirrored >= wanted` was `0 >= 0` and each
        /// row retired before its own work had executed. The device said 7 of 105.
        ///
        /// A counter maintained at N call sites is a counter that will be wrong the first time
        /// someone adds the N+1th. Both sites call this now, and the readback copy deliberately
        /// does not - it submits a copy, not work.
        ///
        /// It is also where a pipe that shares the machine (`shareMachine`) waits for the device and rests it: every
        /// submission of work passes here, and no copy does.
        fn submitDispatch(gp: *Gpu, cmd: wgpu.CommandBufferHandle) void {
            const submitted_at_ms: f64 = wgpu.nowMs();
            wgpu.queueSubmit(gp.queue, cmd);
            gp.submitted += 1;
            if (comptime host.is_browser) {
                return;
            }
            const machine_share: *MachineShare = gp.machine_share orelse return;
            machine_share.afterSubmission(gp.queue, submitted_at_ms);
        }

        pub const Generation = struct {
            /// Dispatches submitted to the queue.
            submitted: u64,
            /// Dispatches the mirror's contents reflect.
            mirrored: u64,
        };

        /// How many dispatches the mirror's contents reflect, and how many have been submitted.
        ///
        /// WHAT THIS REPLACES: A FIXED WAIT WITH A GUESS IN IT
        ///
        /// `readLatest` polls, so it returns `null` until a copy lands - but it could never say
        /// WHICH dispatch the landed data came from. A caller that dispatched and got bytes back
        /// had no way to know they were its own rather than the previous dispatch's.
        ///
        /// The zimrnum sweep papered over that with six settle frames per row, a number its own
        /// comment admits was set from the time budget rather than measured - and which had
        /// already been wrong twice, the symptom being another row's data arriving as `inf`
        /// against a bar of zero.
        ///
        /// With this, a caller records `submitted` after its dispatch and waits until `mirrored`
        /// reaches it. That is exact: never early, never longer than necessary, and it does not
        /// move with row count or what else the browser is doing.
        ///
        /// On the CPU and worker backends there is no queue, so both numbers are equal and a
        /// caller's loop degenerates to reading immediately - which is correct and needs no
        /// special case at the call site.
        pub fn readGeneration(self: *Self) Generation {
            switch (self.backend) {
                .gpu => {
                    const gp: *Gpu = &self.gpu.?;
                    return .{ .submitted = gp.submitted, .mirrored = gp.mirrored };
                },
                else => return .{ .submitted = 0, .mirrored = 0 },
            }
        }

        /// The bytes of a field's first `count` elements (the whole field when it has fewer),
        /// rounded up to the 4 bytes a buffer copy requires.
        fn prefixBytes(comptime fname: []const u8, count: usize) u32 {
            const F = @FieldType(Buffers, fname);
            const whole: u64 = @sizeOf(F);
            if (@typeInfo(F) != .array) {
                return @intCast(whole);
            }
            const elem: u64 = @sizeOf(@typeInfo(F).array.child);
            const len: u64 = @typeInfo(F).array.len;
            const bytes: u64 = @min(@as(u64, count), len) * elem;
            return @intCast(@min(whole, @divCeil(bytes, 4) * 4));
        }

        /// The bytes of every field's first `count` elements, packed back to back (`prefixBytes` each): what a
        /// mirror's readback copies.
        fn packedPrefixBytes(count: usize) u32 {
            var total: u32 = 0;
            inline for (fields_by_offset) |fi| {
                total += prefixBytes(buffer_field_names[fi], count);
            }
            return total;
        }

        /// A MIRROR's STAGING BUFFER of at least `byte_count` bytes: kept while it is large enough, else released and
        /// made at that size - so it grows with `element_count` and never holds more than a readback copies. Called
        /// between readbacks, with none in flight to read the buffer it releases.
        fn ensureMirrorStaging(gp: *Gpu, byte_count: u32) void {
            if (gp.staging_size >= byte_count) {
                return;
            }
            if (gp.staging != .invalid) {
                wgpu.destroyBuffer(gp.staging);
            }
            gp.staging = wgpu.createBuffer(gp.dev, .{
                .size = byte_count,
                .usage = .{ .map_read = true, .copy_dst = true },
                .label = "kompute_staging",
            });
            gp.staging_size = byte_count;
        }

        /// The packed copy sits at the mirror's start, its fields in MEMORY order
        /// (`fields_by_offset`); move each field's prefix up to the field's own offset. LAST
        /// FIELD FIRST: in memory order a packed offset never exceeds the real one, so a
        /// destination only ever covers bytes already moved or never used.
        fn unpackPrefixes(mirror_bytes: []u8, count: usize) void {
            var packed_ends: [field_count]u32 = undefined;
            var at: u32 = 0;
            inline for (fields_by_offset, 0..) |fi, k| {
                at += prefixBytes(buffer_field_names[fi], count);
                packed_ends[k] = at;
            }
            comptime var k: usize = field_count;
            inline while (k > 0) {
                k -= 1;
                const fname: []const u8 = buffer_field_names[fields_by_offset[k]];
                const bytes: usize = @intCast(prefixBytes(fname, count));
                const from: usize = @intCast(packed_ends[k] - bytes);
                const to: usize = @offsetOf(Buffers, fname);
                if (bytes > 0 and from != to) {
                    std.mem.copyBackwards(u8, mirror_bytes[to..][0..bytes], mirror_bytes[from..][0..bytes]);
                }
            }
        }

        /// Forgets what the readback holds, and the copy in flight if there is one: from here, `readLatest` returns
        /// null until a copy encoded AFTER this call has landed. For a caller that has just replaced buffers by
        /// upload - a learner resumed from a saved state: a copy encoded before the upload would bring back exactly
        /// what the upload replaced, and anything reading the readback (a mirror of the weights) would go back to it.
        ///
        /// On the CPU backend the buffers are the module's own and every read is current: nothing to forget. On the
        /// worker backend an upload writes the readback's own mirror, so the readback holds the upload already; a job
        /// still in flight would overwrite it on landing, and is not guarded here - no learner runs on that backend.
        pub fn discardReadback(self: *Self) void {
            switch (self.backend) {
                .cpu, .worker, .measure => {},
                .gpu => {
                    const gp: *Gpu = &self.gpu.?;
                    gp.have_read = false;
                    gp.discard_copy_in_flight = gp.read != .invalid;
                },
            }
        }

        /// A RANGE OF ONE FIELD, read back now: `destination.len` elements of `field` from element `first`, into
        /// `destination`. CPU: copied from the module's globals. GPU - a `.ranges` module (`kompute.Readback`): each
        /// chunk of up to `staging_bytes` is copied into the staging buffer by a command submitted after every dispatch
        /// so far, and waited for, so the range holds what every earlier dispatch wrote:
        ///
        ///     field   [ .......... first [ chunk 0 | chunk 1 | chunk 2 ] .......... ]
        ///                                    |          |          |
        ///     staging                     [ one chunk at a time ] -> destination, in order
        ///
        /// Not inside an open batch or recording, whose dispatches are not yet submitted. Native only: the wait is a
        /// poll of the device's timeline, which a browser cannot do.
        pub fn readRange(
            self: *Self,
            comptime field: Field,
            first: u32,
            destination: []ElemOf(field),
        ) void {
            const Element: type = ElemOf(field);
            const field_length: usize = self.lengthOf(field);
            const end: usize = @as(usize, first) + destination.len;
            assertf(end <= field_length, @src(), "readRange: elements {d}..{d} of a field of {d}", .{
                first,
                end,
                field_length,
            });
            switch (self.backend) {
                .cpu => if (comptime has_cpu_twin) {
                    const source: []const Element = @field(M.g.B, @tagName(field))[first..end];
                    @memcpy(destination, source);
                } else {
                    unreachable;
                },
                // Nothing was kept: zeros.
                .measure => @memset(destination, zeroes(Element)),
                .worker => {
                    assertUnreachable(@src(), "readRange: a worker pipe reads through readLatest", .{});
                },
                .gpu => {
                    if (comptime host.is_browser) {
                        @compileError("readRange waits for the GPU, which a browser cannot: `.ranges` is native only");
                    }
                    if (comptime @sizeOf(Element) % 4 != 0) {
                        @compileError("readRange: the GPU copies whole 4-byte words, and `" ++ @tagName(field) ++
                            "` holds " ++ @typeName(Element));
                    }
                    assertf(reads_ranges, @src(), "readRange on a `.mirror` module: use readLatest", .{});
                    const gp: *Gpu = &self.gpu.?;
                    const outside_batch: bool = gp.batch_enc == .invalid and gp.rec_enc == .invalid;
                    assertf(outside_batch, @src(), "readRange inside an open batch or recording", .{});
                    const field_buffer: wgpu.BufferHandle = gp.field_bufs[fieldIndex(@tagName(field))];
                    const destination_bytes: []u8 = sliceAsBytes(destination);
                    // The copy's offsets are 32-bit: the range must end within the field's first 4 GB.
                    const first_byte_wide: u64 = @as(u64, first) * @sizeOf(Element);
                    const end_byte_wide: u64 = first_byte_wide + destination_bytes.len;
                    const within_32_bits: bool = end_byte_wide <= zm.maxInt(u32);
                    assertf(within_32_bits, @src(), "readRange: bytes up to {d}, past a copy's 32-bit offsets", .{
                        end_byte_wide,
                    });
                    const first_byte: u32 = @intCast(first_byte_wide);
                    var copied: u32 = 0;
                    const total: u32 = @intCast(destination_bytes.len);
                    while (copied < total) {
                        const chunk: u32 = @min(staging_bytes, total - copied);
                        const encoder: wgpu.CommandEncoderHandle = wgpu.createCommandEncoder(gp.dev);
                        wgpu.copyBufferToBuffer(encoder, field_buffer, first_byte + copied, gp.staging, 0, chunk);
                        const commands: wgpu.CommandBufferHandle = wgpu.finishCommandEncoder(encoder);
                        wgpu.queueSubmit(gp.queue, commands);
                        const read: wgpu.BufferRead = wgpu.bufferReadStart(gp.staging, chunk);
                        while (!wgpu.bufferReadPoll(read)) {
                            std.atomic.spinLoopHint();
                        }
                        wgpu.bufferReadInto(read, destination_bytes[copied..][0..chunk]);
                        wgpu.bufferReadRelease(read);
                        copied += chunk;
                    }
                },
            }
        }

        /// A RANGE OF ONE FIELD ON ITS WAY BACK from the GPU - requested now (`requestRange`), collected later, so the
        /// host never waits for the GPU in between: what a browser requires, and what keeps a frame's work flowing
        /// natively:
        ///
        ///     requestRange   the range copied into a staging buffer of its own, by a command submitted after every
        ///                    dispatch so far - the GPU copies while the host does other work
        ///     collect        has the copy finished? then the range lands in `destination` (true); if not, false
        ///                    at once
        ///     wait           collect, waiting for the copy if it has not finished
        ///     discard        the request given up, its staging buffer released
        ///
        /// Each request is collected, waited for or discarded once. On the CPU twin the range is copied when it is
        /// requested - a snapshot, so both backends hand back the range as it was then - and collecting it always
        /// succeeds.
        pub fn RangeRequest(comptime field: Field) type {
            return struct {
                const Request = @This();
                const Element: type = ElemOf(field);

                /// How many elements the range holds.
                count: u32,
                /// The GPU's copy: the staging buffer it lands in, and the read the host polls - `.invalid` on the
                /// twin, and once the request is collected or discarded.
                staging: wgpu.BufferHandle = .invalid,
                read: wgpu.BufferRead = .invalid,
                /// The twin's snapshot, and the allocator that owns it until the request is collected or discarded.
                snapshot: []Element = &.{},
                snapshot_owner: ?Allocator = null,

                /// The range into `destination` if the GPU has finished copying it - true - or false at once, the
                /// request still pending.
                pub fn collect(request: *Request, destination: []Element) bool {
                    assertf(destination.len == request.count, @src(), "collect: {d} elements into room for {d}", .{
                        request.count,
                        destination.len,
                    });
                    if (request.snapshot_owner) |owner| {
                        @memcpy(destination, request.snapshot);
                        owner.free(request.snapshot);
                        request.snapshot = &.{};
                        request.snapshot_owner = null;
                        return true;
                    }
                    const pending: bool = request.read != .invalid;
                    assertf(pending, @src(), "collect: a request already collected or discarded", .{});
                    const copied: bool = wgpu.bufferReadPoll(request.read);
                    if (!copied) {
                        return false;
                    }
                    wgpu.bufferReadInto(request.read, sliceAsBytes(destination));
                    request.release();
                    return true;
                }

                /// The range into `destination`, waiting for the GPU's copy if it has not finished. Native only: a
                /// browser finishes a copy only once control returns to it, so a page collects once a frame instead.
                pub fn wait(request: *Request, destination: []Element) void {
                    if (comptime host.is_browser) {
                        @compileError("wait: a browser cannot wait for the GPU - collect once a frame instead");
                    }
                    while (!request.collect(destination)) {
                        std.atomic.spinLoopHint();
                    }
                }

                /// The request given up: its snapshot freed, or its read and staging buffer released - safe while the
                /// copy is still in flight, the buffer's destruction waiting for the GPU.
                pub fn discard(request: *Request) void {
                    if (request.snapshot_owner) |owner| {
                        owner.free(request.snapshot);
                        request.snapshot = &.{};
                        request.snapshot_owner = null;
                        return;
                    }
                    request.release();
                }

                /// The GPU's half released: the read's bytes and the staging buffer.
                fn release(request: *Request) void {
                    wgpu.bufferReadRelease(request.read);
                    wgpu.destroyBuffer(request.staging);
                    request.read = .invalid;
                    request.staging = .invalid;
                }
            };
        }

        /// REQUEST A RANGE of `field` - `count` elements from element `first` - to collect later (`RangeRequest`). On
        /// the GPU, a copy into a staging buffer of the range's own size, submitted after every dispatch so far, so the
        /// range holds what they wrote and nothing a later dispatch writes; on the CPU twin, a snapshot in memory from
        /// `gpa`. Not inside an open batch or recording, whose dispatches are not yet submitted. The same on the web,
        /// where the read is the browser's asynchronous map, finished once control returns to the browser - so a page
        /// requests in one frame and collects in a later one.
        pub fn requestRange(
            self: *Self,
            gpa: Allocator,
            comptime field: Field,
            first: u32,
            count: u32,
        ) Allocator.Error!RangeRequest(field) {
            const Element: type = ElemOf(field);
            const Request: type = RangeRequest(field);
            const field_length: usize = self.lengthOf(field);
            const end: usize = @as(usize, first) + count;
            assertf(count > 0 and end <= field_length, @src(), "requestRange: elements {d}..{d} of a field of {d}", .{
                first,
                end,
                field_length,
            });
            switch (self.backend) {
                .cpu => if (comptime has_cpu_twin) {
                    const snapshot: []Element = try gpa.alloc(Element, count);
                    @memcpy(snapshot, @field(M.g.B, @tagName(field))[first..end]);
                    const request: Request = .{ .count = count, .snapshot = snapshot, .snapshot_owner = gpa };
                    return request;
                } else {
                    unreachable;
                },
                // Nothing was kept: a snapshot of zeros.
                .measure => {
                    const snapshot: []Element = try gpa.alloc(Element, count);
                    @memset(snapshot, zeroes(Element));
                    const request: Request = .{ .count = count, .snapshot = snapshot, .snapshot_owner = gpa };
                    return request;
                },
                .worker => {
                    panicf(@src(), "requestRange: a worker pipe reads through readLatest", .{});
                },
                .gpu => {
                    if (comptime @sizeOf(Element) % 4 != 0) {
                        @compileError("requestRange: the GPU copies whole 4-byte words, and `" ++ @tagName(field) ++
                            "` holds " ++ @typeName(Element));
                    }
                    const gp: *Gpu = &self.gpu.?;
                    const outside_batch: bool = gp.batch_enc == .invalid and gp.rec_enc == .invalid;
                    assertf(outside_batch, @src(), "requestRange inside an open batch or recording", .{});
                    // The copy's offsets are 32-bit: the range must end within the field's first 4 GB.
                    const first_byte_wide: u64 = @as(u64, first) * @sizeOf(Element);
                    const range_bytes_wide: u64 = @as(u64, count) * @sizeOf(Element);
                    const end_byte_wide: u64 = first_byte_wide + range_bytes_wide;
                    const within_32_bits: bool = end_byte_wide <= zm.maxInt(u32);
                    assertf(within_32_bits, @src(), "requestRange: bytes up to {d}, past a copy's 32-bit offsets", .{
                        end_byte_wide,
                    });
                    const first_byte: u32 = @intCast(first_byte_wide);
                    const range_bytes: u32 = @intCast(range_bytes_wide);
                    const staging: wgpu.BufferHandle = wgpu.createBuffer(gp.dev, .{
                        .size = range_bytes,
                        .usage = .{ .map_read = true, .copy_dst = true },
                        .label = "range_request",
                    });
                    const field_buffer: wgpu.BufferHandle = gp.field_bufs[fieldIndex(@tagName(field))];
                    const encoder: wgpu.CommandEncoderHandle = wgpu.createCommandEncoder(gp.dev);
                    wgpu.copyBufferToBuffer(encoder, field_buffer, first_byte, staging, 0, range_bytes);
                    const commands: wgpu.CommandBufferHandle = wgpu.finishCommandEncoder(encoder);
                    wgpu.queueSubmit(gp.queue, commands);
                    // Started after the submission, so the read waits for the copy and for every dispatch before it.
                    const read: wgpu.BufferRead = wgpu.bufferReadStart(staging, range_bytes);
                    const request: Request = .{ .count = count, .staging = staging, .read = read };
                    return request;
                },
            }
        }

        pub fn readLatest(self: *Self, comptime field: Field) ?[]const ElemOf(field) {
            // Variable-count fields (pos/vel/...) are sized to capacity and slice to
            // the live `element_count`; fixed fields (grid_counts, cell_start) must
            // slice to THEIR OWN array length, never the particle count - else
            // grid_counts (grid_cells long) overruns the next field. Clamp to the
            // lesser of the two.
            const arr_len: usize = self.lengthOf(field);
            const n: usize = @min(self.element_count, arr_len);
            switch (self.backend) {
                .cpu => if (comptime has_cpu_twin) {
                    return @field(M.g.B, @tagName(field))[0..n];
                } else {
                    unreachable;
                },
                // Nothing reads back.
                .measure => return null,
                // Same contract as the GPU arm: null until it lands, then the data -
                // out of our OWN mirror, never out of `M.g.B`, so a `.cpu` pipe on the
                // same module keeps its answer.
                .worker => {
                    if (comptime has_cpu_twin and @hasDecl(M, "kernels")) {
                        const wk: *Worker = &(self.worker orelse return null);
                        if (wk.job.poll()) |maybe_bytes| {
                            if (maybe_bytes) |bytes| {
                                if (bytes.len == @sizeOf(Buffers)) {
                                    @memcpy(asBytes(wk.mirror), bytes);
                                    wk.have_read = true;
                                }
                                wk.job.deinit();
                            }
                        } else |err| {
                            std.log.err("Compute.readLatest on .worker: {s}", .{@errorName(err)});
                            wk.job.deinit();
                        }
                        if (!wk.have_read) {
                            return null;
                        }
                        return @field(wk.mirror.*, @tagName(field))[0..n];
                    }
                    return null;
                },
                .gpu => {
                    const keeps_a_mirror: bool = !reads_ranges;
                    const no_mirror: []const u8 = "readLatest on a `.ranges` module, which has no mirror: readRange";
                    assertf(keeps_a_mirror, @src(), no_mirror, .{});
                    const gp: *Gpu = &self.gpu.?;
                    const copy_has_landed: bool = gp.read != .invalid and wgpu.bufferReadPoll(gp.read);
                    if (copy_has_landed and gp.discard_copy_in_flight) {
                        // A copy of what an upload has since replaced (`discardReadback`): released
                        // unread. The block below encodes a fresh one, after the upload.
                        wgpu.bufferReadRelease(gp.read);
                        gp.read = .invalid;
                        gp.discard_copy_in_flight = false;
                    } else if (copy_has_landed) {
                        const mirror_bytes: []u8 = asBytes(gp.mirror.?);
                        wgpu.bufferReadInto(gp.read, mirror_bytes[0..gp.read_bytes]);
                        unpackPrefixes(mirror_bytes, gp.read_count);
                        wgpu.bufferReadRelease(gp.read);
                        gp.read = .invalid;
                        gp.have_read = true;
                        // The mirror now holds whatever had been dispatched when this copy was
                        // ENCODED, which is `copy_at` - not `submitted`, which may have moved on
                        // since. Recording the wrong one of those two is the whole bug this
                        // counter exists to prevent, so it is stored at encode time below.
                        gp.mirrored = gp.copy_at;
                    }
                    if (gp.read == .invalid) {
                        // Stamp the encode, not the completion: everything submitted BEFORE this
                        // point is what the copy will capture. Anything dispatched afterwards is
                        // not in it, and a caller comparing generations needs that to be exact
                        // rather than approximately recent.
                        // NOT `submitted += 1` here, and the asymmetry is the point: this
                        // submits a COPY, not a dispatch. Counting it would make the mirror
                        // appear to reflect work that was never run.
                        gp.copy_at = gp.submitted;
                        // ** ONLY WHAT `readLatest` CAN RETURN: each field's first
                        // `element_count` elements, packed back to back. This copied every field
                        // WHOLE - 7 MiB a readback for the zn_mlp kit's 1 MiB fields, mapped and
                        // copied into wasm memory up to 60 times a second, to return 6 KB of
                        // weights. The data a caller sees is unchanged: it was always sliced to
                        // `element_count`.
                        const count: usize = self.element_count;
                        ensureMirrorStaging(gp, packedPrefixBytes(count));
                        const enc: wgpu.CommandEncoderHandle = wgpu.createCommandEncoder(gp.dev);
                        // In MEMORY order, which `unpackPrefixes` relies on (`fields_by_offset`).
                        var packed_at: u32 = 0;
                        inline for (fields_by_offset) |fi| {
                            const bytes: u32 = prefixBytes(buffer_field_names[fi], count);
                            if (bytes > 0) {
                                wgpu.copyBufferToBuffer(enc, gp.field_bufs[fi], 0, gp.staging, packed_at, bytes);
                            }
                            packed_at += bytes;
                        }
                        const cmd: wgpu.CommandBufferHandle = wgpu.finishCommandEncoder(enc);
                        wgpu.queueSubmit(gp.queue, cmd);
                        gp.read_bytes = packed_at;
                        gp.read_count = count;
                        if (packed_at > 0) {
                            gp.read = wgpu.bufferReadStart(gp.staging, packed_at);
                        } else {
                            // Nothing to return (element_count 0): the copy is trivially complete.
                            gp.mirrored = gp.copy_at;
                            gp.have_read = true;
                        }
                    }
                    if (!gp.have_read) {
                        return null;
                    }
                    return @field(gp.mirror.?.*, @tagName(field))[0..n];
                },
            }
        }
    };
}

test "compute_host: the ticks between two marks are taken within the clock's bits" {
    // A clock that keeps every bit: the plain difference.
    try expectEqual(@as(u64, 250), ticksBetween(1000, 1250, 64));
    // A clock of 36 bits, the first mark 100 ticks before it wraps and the second 150 after: 250 ticks between them,
    // where the plain difference is a number near 2^64.
    const wrap: u64 = @as(u64, 1) << 36;
    const before_the_wrap: u64 = wrap - 100;
    const after_the_wrap: u64 = 150;
    try expectEqual(@as(u64, 250), ticksBetween(before_the_wrap, after_the_wrap, 36));
    // The same clock without a wrap between the two.
    try expectEqual(@as(u64, 250), ticksBetween(wrap - 1000, wrap - 750, 36));
}

test "compute_host: several pipes' timings span from the earliest first mark to the latest last, on any clock" {
    // Two pipes on a clock of 2,000 nanoseconds a tick: the second began before the first and ended inside it. The
    // span is 500 to 5,000: 4,500 ticks, 9,000 microseconds - whichever is listed first.
    const long_read: TimingsRead = .{
        .segments = 2,
        .first_tick = 1000,
        .last_tick = 5000,
        .tick_nanoseconds = 2000,
        .valid_bits = 64,
    };
    const early_read: TimingsRead = .{
        .segments = 1,
        .first_tick = 500,
        .last_tick = 3000,
        .tick_nanoseconds = 2000,
        .valid_bits = 64,
    };
    try expectEqual(@as(f64, 9000), timingsSpanMicroseconds(&.{ long_read, early_read }));
    try expectEqual(@as(f64, 9000), timingsSpanMicroseconds(&.{ early_read, long_read }));
    // A pipe that timed nothing has no marks: its zeros are not the clock's, and it widens no span.
    const untimed_read: TimingsRead = .{ .tick_nanoseconds = 2000, .valid_bits = 64 };
    try expectEqual(@as(f64, 9000), timingsSpanMicroseconds(&.{ untimed_read, long_read, early_read }));
    try expectEqual(@as(f64, 0), timingsSpanMicroseconds(&.{untimed_read}));
    try expectEqual(@as(f64, 0), timingsSpanMicroseconds(&.{}));
    // A clock of 36 bits, a microsecond a tick, wrapping within the span: one pipe from 2,000 ticks before the wrap to
    // 500 before it, the other from 300 after it to 1,000 after it - 3,000 ticks from the first mark to the last.
    const wrap: u64 = @as(u64, 1) << 36;
    const before_the_wrap: TimingsRead = .{
        .segments = 3,
        .first_tick = wrap - 2000,
        .last_tick = wrap - 500,
        .tick_nanoseconds = 1000,
        .valid_bits = 36,
    };
    const after_the_wrap: TimingsRead = .{
        .segments = 1,
        .first_tick = 300,
        .last_tick = 1000,
        .tick_nanoseconds = 1000,
        .valid_bits = 36,
    };
    try expectEqual(@as(f64, 3000), timingsSpanMicroseconds(&.{ before_the_wrap, after_the_wrap }));
    try expectEqual(@as(f64, 3000), timingsSpanMicroseconds(&.{ after_the_wrap, before_the_wrap }));
}

test "compute_host: a pipe counts every dispatch of every kernel" {
    const M = struct {
        pub const config = .{ .max = 64, .workgroup = 64 };
        pub const Buffers = extern struct { data: [64]f32 };
        pub const Params = extern struct {
            count: u32,
            _pad0: u32 = 0,
            _pad1: u32 = 0,
            _pad2: u32 = 0,
        };
        pub const g = struct {
            pub var B: Buffers = undefined;
            pub var P: Params = undefined;
        };
        pub const kernels = [_][:0]const u8{ "double", "triple" };
        pub fn double(c: struct { id: u32, params: Params }) void {
            g.B.data[c.id] *= 2;
        }
        pub fn triple(c: struct { id: u32, params: Params }) void {
            g.B.data[c.id] *= 3;
        }
    };
    var pipe: Compute(M) = .initCpu();
    pipe.params = .{ .count = 4 };
    pipe.run("triple", 4);
    pipe.run("triple", 2);
    try expectEqual(@as(u32, 0), pipe.dispatch_counts[0]);
    try expectEqual(@as(u32, 2), pipe.dispatch_counts[1]);
}

test "compute_host: a module without its CPU twin measures on a pipe that runs nothing" {
    // A module that keeps no CPU twin (`cpu_twin` false), its globals WITHOUT the buffers' arrays, and a kernel that
    // reaches for them: were anything here to touch the twin - an upload, a dispatch or a read on the CPU's arms, or
    // the kernel run on the host - this test would not compile.
    const M = struct {
        pub const config = .{ .max = 64, .workgroup = 64 };
        pub const cpu_twin: bool = false;
        pub const Buffers = extern struct { data: [64]f32, more: [16]f32 };
        pub const Params = extern struct {
            count: u32,
            _pad0: u32 = 0,
            _pad1: u32 = 0,
            _pad2: u32 = 0,
        };
        pub const g = struct {
            pub var P: Params = undefined;
        };
        pub const kernels = [_][:0]const u8{"double"};
        pub fn double(c: struct { id: u32, params: Params }) void {
            g.B.data[c.id] *= 2;
        }
    };
    var pipe: Compute(M) = .initMeasure();
    const numbers = [_]f32{ 1, 2, 3, 4 };
    pipe.upload(.data, &numbers);
    pipe.uploadAt(.more, 12, &numbers);
    pipe.params = .{ .count = 4 };
    pipe.run("double", 4);
    // The dispatch counted, as on any pipe; nothing ran.
    try expectEqual(@as(u32, 1), pipe.dispatch_counts[0]);
    // A range read gives zeros, and nothing reads back.
    var read: [4]f32 = @splat(7);
    pipe.readRange(.data, 0, &read);
    try expectEqualSlices(f32, &.{ 0, 0, 0, 0 }, &read);
    pipe.element_count = 4;
    try expect(pipe.readLatest(.data) == null);
}

test "Compute .worker runs the SAME kernel and gets the SAME answer" {
    // The claim of the .worker backend, checked on the host: one kernel source, two
    // backends, identical results. No browser and no wasm needed - with no worker pool,
    // `zimr.jobs` runs the kernel inline through the very same `invoke` a real worker
    // calls, so this exercises the actual adapter and not a mock of it.
    const M = struct {
        pub const config = .{ .max = 64, .workgroup = 64 };
        pub const Buffers = extern struct { data: [64]f32 };
        pub const Params = extern struct {
            count: u32,
            _pad0: u32 = 0,
            _pad1: u32 = 0,
            _pad2: u32 = 0,
        };
        pub const g = struct {
            pub var B: Buffers = undefined;
            pub var P: Params = undefined;
        };
        /// `.worker` needs the names it may run off-thread written down.
        pub const kernels = [_][:0]const u8{"triple"};
        pub fn triple(c: struct { id: u32, params: Params }) void {
            if (c.id >= c.params.count) {
                return;
            }
            g.B.data[c.id] = g.B.data[c.id] * 3.0;
        }
    };
    const n: u32 = 8;
    const input = [_]f32{ 1, 2, 3, 4, 5, 6, 7, 8 };

    var cpu: Compute(M) = .initCpu();
    cpu.element_count = n;
    cpu.params = .{ .count = n };
    cpu.upload(.data, &input);
    cpu.run("triple", n);
    // BY VALUE. `readLatest` on .cpu returns a slice INTO the module globals, and the
    // next pipe to touch them would silently rewrite what this "answer" points at. (The
    // first draft of this test held the slice, and passed for exactly that wrong reason.)
    const cpu_answer: [8]f32 = cpu.readLatest(.data).?[0..8].*;

    var wk: Compute(M) = try .initWorker(testing_allocator);
    defer wk.deinit();
    wk.element_count = n;
    wk.params = .{ .count = n };
    wk.upload(.data, &input);
    wk.run("triple", n);
    const wk_answer: [8]f32 = wk.readLatest(.data).?[0..8].*;

    for (0..n) |i| {
        try expectEqual(input[i] * 3.0, wk_answer[i]);
        try expectEqual(cpu_answer[i], wk_answer[i]); // same kernel, same answer
    }
}

test "Compute .worker OWNS its state - two live pipes on one module cannot contaminate each other" {
    // The property that makes the inline fallback HONEST.
    //
    // In a real worker, `M.g.B` is that worker's private memory. On the inline path there
    // is no worker, so the kernel runs in the app's own address space - and without the
    // snapshot/restore in `komputeKernel` it would trample the app's globals. The backend
    // would then behave one way in Chrome and another in a sandboxed iframe. This test is
    // the reason that restore exists.
    const M = struct {
        pub const config = .{ .max = 16, .workgroup = 16 };
        pub const Buffers = extern struct { data: [16]u32 };
        pub const Params = extern struct {
            add: u32,
            _pad0: u32 = 0,
            _pad1: u32 = 0,
            _pad2: u32 = 0,
        };
        pub const g = struct {
            pub var B: Buffers = undefined;
            pub var P: Params = undefined;
        };
        pub const kernels = [_][:0]const u8{"bump"};
        pub fn bump(c: struct { id: u32, params: Params }) void {
            g.B.data[c.id] = g.B.data[c.id] + c.params.add;
        }
    };

    // A CPU pipe, with its own data.
    var cpu: Compute(M) = .initCpu();
    cpu.element_count = 4;
    cpu.params = .{ .add = 100 };
    cpu.upload(.data, &[_]u32{ 1, 2, 3, 4 });
    cpu.run("bump", 4);
    try expectEqualSlices(u32, &[_]u32{ 101, 102, 103, 104 }, cpu.readLatest(.data).?[0..4]);

    // A WORKER pipe on the SAME module, with DIFFERENT data, live at the same time.
    var wk: Compute(M) = try .initWorker(testing_allocator);
    defer wk.deinit();
    wk.element_count = 4;
    wk.params = .{ .add = 100 };
    wk.upload(.data, &[_]u32{ 10, 20, 30, 40 });
    wk.run("bump", 4);

    // It computed over ITS OWN input - not the CPU pipe's {101..104}.
    //
    // This test used to assert the OPPOSITE: it dispatched the worker with no upload at
    // all and expected {201..204}, i.e. it expected the worker to pick up whatever the CPU
    // pipe had left in the module globals. That is cross-contamination between two live
    // pipes, and it was written down as intended behaviour. `four_ways` exists to run
    // `.cpu`, `.worker` and `.gpu` side by side, so it would have hit it immediately.
    try expectEqualSlices(u32, &[_]u32{ 110, 120, 130, 140 }, wk.readLatest(.data).?[0..4]);

    // ...and the CPU pipe still holds ITS answer. Two properties in one assertion: the
    // worker never read the globals, and the inline fallback's snapshot/restore put back
    // what the kernel body trampled while running in this address space.
    try expectEqualSlices(u32, &[_]u32{ 101, 102, 103, 104 }, cpu.readLatest(.data).?[0..4]);
}

test "Compute CPU backend runs a kernel as a plain loop" {
    // A self-contained kompute-shaped module (no kompute/zm import needed for the
    // CPU path - the DSL only generates this shape; here we hand-roll it).
    const M = struct {
        pub const config = .{ .max = 1024, .workgroup = 64 };
        pub const Buffers = extern struct { data: [1024]f32 };
        pub const Params = extern struct {
            count: u32,
            _pad0: u32 = 0,
            _pad1: u32 = 0,
            _pad2: u32 = 0,
        };
        pub const g = struct {
            pub var B: Buffers = undefined;
            pub var P: Params = undefined;
        };
        pub const kernels = [_][:0]const u8{"double"};
        pub fn double(c: struct { id: u32, params: Params }) void {
            if (c.id >= c.params.count) {
                return;
            }
            g.B.data[c.id] = g.B.data[c.id] * 2.0;
        }
    };
    var pipe = Compute(M).initCpu();
    pipe.element_count = 5;
    pipe.params = .{ .count = 5 };
    const input = [_]f32{ 1, 2, 3, 4, 5 };
    pipe.upload(.data, &input);
    pipe.run("double", 5);
    // Exercise describe() here too: it's a generic method, so Zig only
    // type-checks its body when it's actually called. Invoking it on the CPU
    // backend analyzes the whole function (both backend branches) and keeps it
    // from silently rotting - a green build otherwise wouldn't cover it.
    pipe.describe();
    const out: []const f32 = pipe.readLatest(.data).?;
    try expectEqualSlices(f32, &[_]f32{ 2, 4, 6, 8, 10 }, out);
}

test "Compute: a pipe sized at run time refuses a length its module or its device does not allow" {
    // Two fields, one of which the module lets grow past its CPU twin's array (`longest_lengths`).
    const M = struct {
        pub const config = .{ .max = 64, .workgroup = 64, .readback = .ranges, .staging_bytes = 256 };
        pub const Buffers = struct { data: [64]f32, marks: [16]u32 };
        pub const longest_lengths = .{ .data = 4096, .marks = 16 };
        pub const Params = extern struct { count: u32, _pad: [3]u32 = @splat(0) };
        pub const g = struct {
            pub var B: Buffers = undefined;
            pub var P: Params = undefined;
        };
        pub const kernels = [_][:0]const u8{"nothing"};
        pub fn nothing(c: struct { id: u32, params: Params }) void {
            _ = c;
        }
    };
    const Pipe: type = Compute(M);
    // Shorter than the array, longer than the array and as long as allowed: all three pass, on a device that takes
    // just the longest.
    const most_bytes: u64 = 4096 * @sizeOf(f32);
    for ([_]usize{ 1, 65, 4096 }) |length| {
        try Pipe.checkLength(.data, length, most_bytes);
    }
    try expectError(Pipe.LengthError.FieldEmpty, Pipe.checkLength(.data, 0, most_bytes));
    try expectError(Pipe.LengthError.FieldTooLong, Pipe.checkLength(.data, 4097, most_bytes + 4));
    try expectError(Pipe.LengthError.FieldTooLong, Pipe.checkLength(.marks, 17, most_bytes));
    try expectError(Pipe.LengthError.FieldTooLargeForDevice, Pipe.checkLength(.data, 4096, most_bytes - 4));
    // A module that says nothing allows what its arrays declare.
    const Fixed = struct {
        pub const config = M.config;
        pub const Buffers = M.Buffers;
        pub const Params = M.Params;
        pub const g = M.g;
        pub const kernels = M.kernels;
        pub const nothing = M.nothing;
    };
    try Compute(Fixed).checkLength(.data, 64, most_bytes);
    try expectError(Compute(Fixed).LengthError.FieldTooLong, Compute(Fixed).checkLength(.data, 65, most_bytes));
    // The CPU twin's fields are its arrays, whatever the module allows on a GPU.
    const twin: Pipe = .initCpu();
    try expectEqual(@as(usize, 64), twin.lengthOf(.data));
    try expectEqual(@as(usize, 16), twin.lengthOf(.marks));
}

test "Compute CPU backend: multi-buffer gravity step (pos + vel)" {
    const M = struct {
        pub const config = .{ .max = 256, .workgroup = 64 };
        pub const Buffers = struct {
            // Plain struct (not extern): Zig 1245 bans @Vector fields in extern
            // structs on CPU. The GPU path binds each field by name via @extern
            // on the SPIR-V target (where vectors are legal); the CPU twin just
            // needs the Vec2 arrays for the rasterizer-style math below.
            pos: [256]Vec2,
            vel: [256]Vec2,
        };
        pub const Params = extern struct {
            count: u32,
            dt: f32,
            gravity: f32,
            _pad: f32 = 0,
        };
        pub const g = struct {
            pub var B: Buffers = undefined;
            pub var P: Params = undefined;
        };
        pub const kernels = [_][:0]const u8{"step"};
        pub fn step(c: struct { id: u32, params: Params }) void {
            if (c.id >= c.params.count) {
                return;
            }
            g.B.vel[c.id][1] = g.B.vel[c.id][1] + c.params.gravity * c.params.dt;
            g.B.pos[c.id] = g.B.pos[c.id] + g.B.vel[c.id] * splat2(c.params.dt);
        }
    };
    var pipe = Compute(M).initCpu();
    pipe.element_count = 3;
    pipe.params = .{ .count = 3, .dt = 0.1, .gravity = 10.0 };
    const zeros = [_]Vec2{ .{ 0, 0 }, .{ 0, 0 }, .{ 0, 0 } };
    pipe.upload(.pos, &zeros);
    pipe.upload(.vel, &zeros);
    pipe.run("step", 3);
    const pos: []const Vec2 = pipe.readLatest(.pos).?;
    // After one step: vel.y = gravity*dt = 1.0; pos.y = vel.y*dt = 0.1.
    try expectApproxEqAbs(@as(f32, 0.1), pos[0][1], 1e-5);
}

test "unboundUsedBinding flags a used-but-unbound binding (the `arr` regression shape)" {
    // The atomic grid buffer is named `arr` and used in the body, but the host
    // layout (built by the kbuf_ scan) only carries binding 0 - so binding 1 is
    // unbound. This is exactly the drift that produced Dawn's "Binding doesn't
    // exist" before the spv2wgsl naming fix; the cross-check must catch it.
    const wgsl: []const u8 =
        \\@group(0) @binding(0) var<uniform> P: S8;
        \\@group(0) @binding(1) var<storage, read_write> arr: array<atomic<u32>>;
        \\fn clearGrid() { atomicStore(&arr[0u], 0u); }
    ;
    const miss: ?WgslBinding = unboundUsedBinding(wgsl, &.{0});
    try expect(miss != null);
    try expectEqual(@as(u32, 1), miss.?.num);
    try expectEqualStrings("arr", miss.?.name);
}

test "unboundUsedBinding passes when the layout covers every used binding" {
    const ok: []const u8 =
        \\@group(0) @binding(0) var<uniform> P: S8;
        \\@group(0) @binding(1) var<storage, read_write> kbuf_grid_counts: array<atomic<u32>>;
        \\fn clearGrid() { atomicStore(&kbuf_grid_counts[0u], 0u); }
    ;
    try expect(unboundUsedBinding(ok, &.{ 0, 1 }) == null);
    // A binding the kernel DECLARES but never references need not be in the
    // layout (per the WebGPU "statically used" rule) - must not false-fire.
    const unused: []const u8 =
        \\@group(0) @binding(0) var<uniform> P: S8;
        \\@group(0) @binding(5) var<storage, read_write> kbuf_spare: array<u32>;
        \\fn k() { let _x: S8 = P; }
    ;
    try expect(unboundUsedBinding(unused, &.{0}) == null);
}

test "Compute readback: each field's element_count prefix, packed, unpacks to its own offset" {
    // The GPU arm copies only each field's first `element_count` elements, back to back, into
    // the staging buffer, reads that into the mirror's START, and moves each prefix up to its
    // field's offset, last field first. Pack exactly as the encode does, unpack, and every
    // field's prefix must hold its own values - including a field shorter than the count.
    const M = struct {
        pub const config = .{ .max = 64, .workgroup = 64 };
        pub const Buffers = extern struct { a: [16]f32, b: [8]u32, c: [16]f32 };
        pub const Params = extern struct {
            count: u32,
            _pad0: u32 = 0,
            _pad1: u32 = 0,
            _pad2: u32 = 0,
        };
        pub const g = struct {
            pub var B: Buffers = undefined;
            pub var P: Params = undefined;
        };
    };
    const C = Compute(M);
    const count: usize = 10; // past b's 8: b is copied whole
    var source: M.Buffers = undefined;
    for (&source.a, 0..) |*v, i| {
        v.* = 100.0 + _f32(i);
    }
    for (&source.b, 0..) |*v, i| {
        v.* = 200 + _u32(i);
    }
    for (&source.c, 0..) |*v, i| {
        v.* = 300.0 + _f32(i);
    }
    var mirror: M.Buffers = zeroes(M.Buffers);
    const bytes: []u8 = asBytes(&mirror);
    // Pack as the encode does.
    var at: usize = 0;
    inline for (C.fields_by_offset) |fi| {
        const fname: []const u8 = C.buffer_field_names[fi];
        const n: usize = C.prefixBytes(fname, count);
        @memcpy(bytes[at..][0..n], asBytes(&@field(source, fname))[0..n]);
        at += n;
    }
    try expectEqual(@as(usize, 10 * 4 + 8 * 4 + 10 * 4), at);
    C.unpackPrefixes(bytes, count);
    try expectEqualSlices(f32, source.a[0..10], mirror.a[0..10]);
    try expectEqualSlices(u32, source.b[0..8], mirror.b[0..8]);
    try expectEqualSlices(f32, source.c[0..10], mirror.c[0..10]);
}

test "Compute readback: a plain Buffers that Zig REORDERS unpacks every field intact" {
    // `sort_smoke`'s shape: a plain struct whose `[N]u32` sits between `[N]Vec2`s in the source,
    // and which Zig moves after them in memory. Packed in declaration order, `visc` landed on
    // `counts`' packed bytes before they were moved, and `counts` came back as float bits - the
    // integer overflow in `sort_smoke.checkStages`. The count covers every field whole, which is
    // when packed and real offsets sit closest and the old order went wrong.
    const M = struct {
        pub const config = .{ .max = 8, .workgroup = 8 };
        pub const Buffers = struct { pos: [8]Vec2, counts: [4]u32, visc: [8]Vec2 };
        pub const Params = extern struct {
            count: u32,
            _pad0: u32 = 0,
            _pad1: u32 = 0,
            _pad2: u32 = 0,
        };
        pub const g = struct {
            pub var B: Buffers = undefined;
            pub var P: Params = undefined;
        };
    };
    const C = Compute(M);
    // The precondition this test exists for: memory order is not declaration order.
    try expect(@offsetOf(M.Buffers, "counts") > @offsetOf(M.Buffers, "visc"));
    const count: usize = 8;
    var source: M.Buffers = undefined;
    for (&source.pos, &source.visc, 0..) |*p, *v, i| {
        p.* = .{ 100.0 + _f32(i), 150.0 + _f32(i) };
        v.* = .{ -1.0 - _f32(i), 0.5 + _f32(i) };
    }
    for (&source.counts, 0..) |*v, i| {
        v.* = 200 + _u32(i);
    }
    var mirror: M.Buffers = zeroes(M.Buffers);
    const bytes: []u8 = asBytes(&mirror);
    var at: usize = 0;
    inline for (C.fields_by_offset) |fi| {
        const fname: []const u8 = C.buffer_field_names[fi];
        const n: usize = C.prefixBytes(fname, count);
        @memcpy(bytes[at..][0..n], asBytes(&@field(source, fname))[0..n]);
        at += n;
    }
    C.unpackPrefixes(bytes, count);
    try expectEqualSlices(Vec2, &source.pos, &mirror.pos);
    try expectEqualSlices(u32, &source.counts, &mirror.counts);
    try expectEqualSlices(Vec2, &source.visc, &mirror.visc);
}
