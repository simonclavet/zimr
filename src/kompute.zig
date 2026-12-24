//! kompute - the compute DSL. A kernel file declares `config` + `Buffers` +
//! `Params` + one or more kernel `fn`s; this module generates the boilerplate so
//! the same source runs as a GPU compute dispatch or a CPU loop (see
//! `src/notes/tutorials/gpu-compute-tutorial.md`).
//!
//! A kernel file looks like:
//!
//!     const k = @import("kompute");
//!     pub const config = k.Config{ .max = 1024, .workgroup = 64 };
//!     pub const Buffers = extern struct { data: [config.max]f32 };
//!     pub const Params = extern struct { count: u32, _pad: [3]u32 = .{ 0, 0, 0 } };
//!     pub const g = k.Globals(@This());   // per-field storage on GPU, var on CPU
//!     const b_data = g.bind(.data);         // one alias per Buffers field
//!     pub fn double(c: k.Ctx(@This())) void {
//!         if (c.id >= c.params.count) return;
//!         b_data[c.id] = b_data[c.id] * 2.0;
//!     }
//!     comptime {
//!         k.installKernel(@This(), "double");
//!     }
//!
//! Buffers use explicit `[config.max]T` arrays (the transpiler-proven shape; the
//! `k.Buffer(T)` wrapper from the tutorial is deferred - clean synthesis needs the
//! removed `@Type` builtin, and a pointer-bearing wrapper hits the spv2wgsl
//! let-copy bug). Buffers are reached via the module-level `b` alias, NEVER via a
//! Ctx field (same let-copy bug). Params ride in `Ctx` by value (read-only, safe).
const std = @import("std");
const meta = std.meta;
const builtin = @import("builtin");
const gpu = std.spirv;
const expect = std.testing.expect;
const expectEqual = std.testing.expectEqual;

/// The neighbour grid of a kernel module of particles: who is near whom (`CellGrid`).
pub const grid = @import("kompute_grid.zig");

/// True when compiling for SPIR-V (the GPU dispatch). False for the native CPU
/// loop. Kernel files comptime-branch on it via the generated helpers below.
pub const is_gpu: bool = builtin.target.cpu.arch.isSpirv();

// ---- Atomics (the parallel-grid primitive) ----
// An atomic operation lets thousands of threads read and change one word without losing any change: an atomic add
// returns the value before the add, and no two threads ever see the same one. The CPU build uses Zig's atomic
// builtins. The GPU build writes the SPIR-V instruction itself, with inline assembly, because Zig's SPIR-V backend does
// not implement `@atomicRmw` and its siblings: `OpAtomicIAdd`, `OpAtomicLoad` and `OpAtomicStore`, at Device scope
// with relaxed memory semantics - exactly WebGPU's atomics, which are relaxed and device-wide. spv2wgsl turns each into
// the WGSL builtin, and marks the buffer it reaches `array<atomic<u32>>`; the Vulkan host runs the instruction as it
// is. When the backend gains the builtins, the GPU branches become the builtins and nothing else changes.
//
// Usage in a kernel (arr is a `g.bind(.field)` storage pointer to `[N]u32`):
//     const slot = k.atomicAdd(arr, cell, 1);   // returns the value before the add
//     const n    = k.atomicLoad(arr, cell);
//     k.atomicStore(arr, cell, 0);

/// The scope of kompute's atomics: every invocation of the dispatch (SPIR-V's Device scope).
const atomic_scope: u32 = @backingInt(gpu.Scope.device);

/// The memory semantics of kompute's atomics: relaxed - no ordering beyond the operation itself, as in WGSL.
const atomic_semantics: u32 = 0;

/// `OpAtomicIAdd` on one storage word: adds `val`, returns the value before.
inline fn gpuAtomicAdd(ptr: *addrspace(.storage_buffer) u32, val: u32) u32 {
    return asm volatile (
        \\%ret = OpAtomicIAdd %u32 %ptr %scope %semantics %val
        : [ret] "" (-> u32),
        : [u32] "t" (u32),
          [ptr] "" (ptr),
          [scope] "" (atomic_scope),
          [semantics] "" (atomic_semantics),
          [val] "" (val),
    );
}

/// `OpAtomicISub` on one storage word: subtracts `val`, returns the value before.
inline fn gpuAtomicSub(ptr: *addrspace(.storage_buffer) u32, val: u32) u32 {
    return asm volatile (
        \\%ret = OpAtomicISub %u32 %ptr %scope %semantics %val
        : [ret] "" (-> u32),
        : [u32] "t" (u32),
          [ptr] "" (ptr),
          [scope] "" (atomic_scope),
          [semantics] "" (atomic_semantics),
          [val] "" (val),
    );
}

/// `OpAtomicUMin` on one storage word: stores `min(old, val)`, returns the value before.
inline fn gpuAtomicMin(ptr: *addrspace(.storage_buffer) u32, val: u32) u32 {
    return asm volatile (
        \\%ret = OpAtomicUMin %u32 %ptr %scope %semantics %val
        : [ret] "" (-> u32),
        : [u32] "t" (u32),
          [ptr] "" (ptr),
          [scope] "" (atomic_scope),
          [semantics] "" (atomic_semantics),
          [val] "" (val),
    );
}

/// `OpAtomicUMax` on one storage word: stores `max(old, val)`, returns the value before.
inline fn gpuAtomicMax(ptr: *addrspace(.storage_buffer) u32, val: u32) u32 {
    return asm volatile (
        \\%ret = OpAtomicUMax %u32 %ptr %scope %semantics %val
        : [ret] "" (-> u32),
        : [u32] "t" (u32),
          [ptr] "" (ptr),
          [scope] "" (atomic_scope),
          [semantics] "" (atomic_semantics),
          [val] "" (val),
    );
}

/// `OpAtomicExchange` on one storage word: stores `val`, returns the value before.
inline fn gpuAtomicExchange(ptr: *addrspace(.storage_buffer) u32, val: u32) u32 {
    return asm volatile (
        \\%ret = OpAtomicExchange %u32 %ptr %scope %semantics %val
        : [ret] "" (-> u32),
        : [u32] "t" (u32),
          [ptr] "" (ptr),
          [scope] "" (atomic_scope),
          [semantics] "" (atomic_semantics),
          [val] "" (val),
    );
}

/// `OpAtomicAnd` on one storage word: stores `old & val`, returns the value before.
inline fn gpuAtomicAnd(ptr: *addrspace(.storage_buffer) u32, val: u32) u32 {
    return asm volatile (
        \\%ret = OpAtomicAnd %u32 %ptr %scope %semantics %val
        : [ret] "" (-> u32),
        : [u32] "t" (u32),
          [ptr] "" (ptr),
          [scope] "" (atomic_scope),
          [semantics] "" (atomic_semantics),
          [val] "" (val),
    );
}

/// `OpAtomicOr` on one storage word: stores `old | val`, returns the value before.
inline fn gpuAtomicOr(ptr: *addrspace(.storage_buffer) u32, val: u32) u32 {
    return asm volatile (
        \\%ret = OpAtomicOr %u32 %ptr %scope %semantics %val
        : [ret] "" (-> u32),
        : [u32] "t" (u32),
          [ptr] "" (ptr),
          [scope] "" (atomic_scope),
          [semantics] "" (atomic_semantics),
          [val] "" (val),
    );
}

/// `OpAtomicXor` on one storage word: stores `old ^ val`, returns the value before.
inline fn gpuAtomicXor(ptr: *addrspace(.storage_buffer) u32, val: u32) u32 {
    return asm volatile (
        \\%ret = OpAtomicXor %u32 %ptr %scope %semantics %val
        : [ret] "" (-> u32),
        : [u32] "t" (u32),
          [ptr] "" (ptr),
          [scope] "" (atomic_scope),
          [semantics] "" (atomic_semantics),
          [val] "" (val),
    );
}

/// `OpAtomicLoad` of one storage word.
inline fn gpuAtomicLoad(ptr: *addrspace(.storage_buffer) u32) u32 {
    return asm volatile (
        \\%ret = OpAtomicLoad %u32 %ptr %scope %semantics
        : [ret] "" (-> u32),
        : [u32] "t" (u32),
          [ptr] "" (ptr),
          [scope] "" (atomic_scope),
          [semantics] "" (atomic_semantics),
    );
}

/// `OpAtomicStore` of one storage word.
inline fn gpuAtomicStore(ptr: *addrspace(.storage_buffer) u32, val: u32) void {
    asm volatile (
        \\OpAtomicStore %ptr %scope %semantics %val
        :
        : [ptr] "" (ptr),
          [scope] "" (atomic_scope),
          [semantics] "" (atomic_semantics),
          [val] "" (val),
    );
}

/// Whether `T` is what the atomics take: a single pointer to an array of `u32` - what `g.bind(.field)` returns for a
/// `[N]u32` field, in the storage address space on the GPU and a plain pointer on the CPU.
fn isU32ArrayPointer(comptime T: type) bool {
    const info: std.lang.Type = @typeInfo(T);
    if (info != .pointer or info.pointer.size != .one) {
        return false;
    }
    return switch (@typeInfo(info.pointer.child)) {
        .array => |array| array.child == u32,
        else => false,
    };
}

/// The atomics' argument check: a compile error naming the type when it is not a pointer to an array of `u32`.
fn requireU32ArrayPointer(comptime T: type) void {
    if (!isU32ArrayPointer(T)) {
        @compileError("kompute atomics take a pointer to an array of u32 - a `g.bind(.field)` alias of a [N]u32 " ++
            "field - not " ++ @typeName(T));
    }
}

/// Atomic read-modify-write add. Returns the value stored before the add (the
/// WGSL `atomicAdd` semantics - the per-particle grid build uses this returned
/// value as the claimed slot index).
pub inline fn atomicAdd(arr: anytype, idx: u32, val: u32) u32 {
    comptime requireU32ArrayPointer(@TypeOf(arr));
    if (is_gpu) {
        return gpuAtomicAdd(&arr[idx], val);
    }
    return @atomicRmw(u32, &arr[idx], .Add, val, .monotonic);
}

/// Atomic read-modify-write subtract (`atomicSub`). Returns the value stored before the subtract.
pub inline fn atomicSub(arr: anytype, idx: u32, val: u32) u32 {
    comptime requireU32ArrayPointer(@TypeOf(arr));
    if (is_gpu) {
        return gpuAtomicSub(&arr[idx], val);
    }
    return @atomicRmw(u32, &arr[idx], .Sub, val, .monotonic);
}

/// Atomic unsigned minimum (`atomicMin`). Stores `@min(old, val)` and returns `old`.
pub inline fn atomicMin(arr: anytype, idx: u32, val: u32) u32 {
    comptime requireU32ArrayPointer(@TypeOf(arr));
    if (is_gpu) {
        return gpuAtomicMin(&arr[idx], val);
    }
    return @atomicRmw(u32, &arr[idx], .Min, val, .monotonic);
}

/// Atomic unsigned maximum (`atomicMax`). Stores `@max(old, val)` and returns `old`.
pub inline fn atomicMax(arr: anytype, idx: u32, val: u32) u32 {
    comptime requireU32ArrayPointer(@TypeOf(arr));
    if (is_gpu) {
        return gpuAtomicMax(&arr[idx], val);
    }
    return @atomicRmw(u32, &arr[idx], .Max, val, .monotonic);
}

/// Atomic exchange (`atomicExchange`). Stores `val` and returns the value previously held.
pub inline fn atomicExchange(arr: anytype, idx: u32, val: u32) u32 {
    comptime requireU32ArrayPointer(@TypeOf(arr));
    if (is_gpu) {
        return gpuAtomicExchange(&arr[idx], val);
    }
    return @atomicRmw(u32, &arr[idx], .Xchg, val, .monotonic);
}

/// Atomic bitwise AND (`atomicAnd`). Stores `old & val` and returns `old`.
pub inline fn atomicAnd(arr: anytype, idx: u32, val: u32) u32 {
    comptime requireU32ArrayPointer(@TypeOf(arr));
    if (is_gpu) {
        return gpuAtomicAnd(&arr[idx], val);
    }
    return @atomicRmw(u32, &arr[idx], .And, val, .monotonic);
}

/// Atomic bitwise OR (`atomicOr`). Stores `old | val` and returns `old`.
pub inline fn atomicOr(arr: anytype, idx: u32, val: u32) u32 {
    comptime requireU32ArrayPointer(@TypeOf(arr));
    if (is_gpu) {
        return gpuAtomicOr(&arr[idx], val);
    }
    return @atomicRmw(u32, &arr[idx], .Or, val, .monotonic);
}

/// Atomic bitwise XOR (`atomicXor`). Stores `old ^ val` and returns `old`.
pub inline fn atomicXor(arr: anytype, idx: u32, val: u32) u32 {
    comptime requireU32ArrayPointer(@TypeOf(arr));
    if (is_gpu) {
        return gpuAtomicXor(&arr[idx], val);
    }
    return @atomicRmw(u32, &arr[idx], .Xor, val, .monotonic);
}

/// Atomic load of a single `u32` cell.
pub inline fn atomicLoad(arr: anytype, idx: u32) u32 {
    comptime requireU32ArrayPointer(@TypeOf(arr));
    if (is_gpu) {
        return gpuAtomicLoad(&arr[idx]);
    }
    return @atomicLoad(u32, &arr[idx], .monotonic);
}

/// Atomic store of a single `u32` cell.
pub inline fn atomicStore(arr: anytype, idx: u32, val: u32) void {
    comptime requireU32ArrayPointer(@TypeOf(arr));
    if (is_gpu) {
        gpuAtomicStore(&arr[idx], val);
        return;
    }
    @atomicStore(u32, &arr[idx], val, .monotonic);
}

// ---- Subgroups (native Vulkan only) ----
// A SUBGROUP is the set of invocations a device runs in lockstep, side by side in one SIMD unit - 32 on NVIDIA, 32 or
// 64 on AMD, the vector width on a CPU driver (8 on lavapipe). A subgroup operation combines one value from each of
// them in ONE instruction, with no shared memory and no barrier, and hands the result back to every one of them:
//
//     invocation        0     1     2     3     4     5     6     7   |   8    9  ...
//     value             v0    v1    v2    v3    v4    v5    v6    v7  |   v8   v9 ...
//     subgroupAdd(v)    v0 + v1 + ... + v7, in each of the eight      |   v8 + ... + v15
//
// The GPU build writes the SPIR-V instruction itself with inline assembly, as the atomics are written:
// `OpGroupNonUniformFAdd` with the `Reduce` group operation at Subgroup scope. The compiler declares no capability
// for it; zimr's legaliser declares the ones a module's subgroup instructions need when the host loads it
// (`spv_vulkan.legalize`).
//
// GPU-ONLY, like `localId`: call these inside an `if (k.is_gpu)` branch, the CPU path computing the same reduction
// from global memory - the twin runs one invocation after another and has no subgroup. NATIVE ONLY: WebGPU's
// subgroups are an optional extension that spv2wgsl does not translate, and the kernels that use these run on the
// Vulkan host alone (robotgpu's plan, D18). UNIFORM CONTROL FLOW, as for a barrier: every invocation of the subgroup
// must reach the call - guard the reads and writes around it, never the call itself. The order a device adds in is
// its own, so a subgroup sum may differ from a sequential one in its last bits, and is the same run after run.

/// SPIR-V's Subgroup scope: the invocations a subgroup operation combines.
const subgroup_scope: u32 = @backingInt(gpu.Scope.subgroup);

/// The sum of `value` over this invocation's subgroup, in every invocation of it (`OpGroupNonUniformFAdd`, Reduce).
pub inline fn subgroupAdd(value: f32) f32 {
    return asm volatile (
        \\%ret = OpGroupNonUniformFAdd %f32 %scope Reduce %value
        : [ret] "" (-> f32),
        : [f32] "t" (f32),
          [scope] "" (subgroup_scope),
          [value] "" (value),
    );
}

/// The largest `value` over this invocation's subgroup, in every invocation of it (`OpGroupNonUniformFMax`, Reduce).
pub inline fn subgroupMax(value: f32) f32 {
    return asm volatile (
        \\%ret = OpGroupNonUniformFMax %f32 %scope Reduce %value
        : [ret] "" (-> f32),
        : [f32] "t" (f32),
          [scope] "" (subgroup_scope),
          [value] "" (value),
    );
}

/// SPIR-V's `SubgroupId` built-in, by the name Zig's SPIR-V backend decorates as it: the index of this invocation's
/// subgroup within its workgroup. Declared only - analysed where `subgroupId` is called, on the GPU.
extern const subgroup_id: u32 addrspace(.input);

/// THIS INVOCATION's SUBGROUP within its workgroup, 0 to the workgroup's subgroups less one - the same in every
/// invocation of a subgroup, which is what lets a subgroup choose its share of a workgroup's work and stay in uniform
/// control flow. Which invocations share a subgroup is the device's to decide: not necessarily consecutive local
/// indices. GPU-only, as `localId`. The legaliser declares the `GroupNonUniform` capability the built-in needs.
pub inline fn subgroupId() u32 {
    return subgroup_id;
}

// ---- Cooperative matrices: the tensor cores (native Vulkan only) ----
// A COOPERATIVE MATRIX is a small matrix that a whole subgroup holds together, each invocation some of its numbers,
// which of them the device's own business. Its one great operation is the product of two of them added to a third -
// for 16 x 16 matrices, 4,096 multiply-adds in a few instructions of the GPU's TENSOR CORES, many times the rate of its
// shader cores. VK_KHR_cooperative_matrix offers them in SPIR-V (SPV_KHR_cooperative_matrix):
//
//     OpTypeCooperativeMatrixKHR    a matrix type: its numbers' type, its scope (a subgroup), rows, columns, and its
//                                   use - the left factor ("A"), the right factor ("B"), or the sums ("accumulator")
//     OpCooperativeMatrixLoadKHR    a matrix read from memory, row by row or column by column, `stride` apart
//     OpCooperativeMatrixMulAddKHR  left x right + sums
//     OpCooperativeMatrixStoreKHR   a matrix written to memory
//
// Every invocation of the subgroup takes part in each of these, with the same operands: UNIFORM CONTROL FLOW within
// the subgroup, as for a barrier.
//
// ZIG CANNOT NAME THE TYPE. Its SPIR-V backend assembles the four instructions - inline assembly - but not
// `OpTypeCooperativeMatrixKHR`, which only a type can bring in. So a kernel names a PLACEHOLDER: an array of f32 whose
// length says which matrix it stands for - its use, rows and columns - in a range no kernel's own arrays come near:
//
//     length = 0xC0_0000 + use x 0x1_0000 + rows x 0x100 + columns        (use: left 0, right 1, sums 2)
//
// and the native host's legaliser, when it loads the module, rewrites each placeholder array type into the matrix
// type it stands for - with its factors' numbers in the 16-bit format the device offers (bfloat16), its sums' in f32 -
// and declares the capabilities and extensions (`spv_vulkan.legalize`, its sixth adjustment, whose copy of the
// encoding must stay equal to `matrixPlaceholderLength`'s).
//
// A MATRIX LIVES IN A FUNCTION VARIABLE. Zig passes no array to inline assembly as a value, but a pointer to one it
// passes, so each operation below loads the matrices it reads from their variables, computes, and stores what it
// makes into its variable: `var sums: SumsMatrix = undefined; matrixZero(&sums);`. A driver keeps such variables
// in registers, as it does any function variable.
//
// The factors are read from workgroup memory holding their numbers in bfloat16 two to a word, the low half first
// (`zm.floatToBfloat16`); a matrix's stride is in words, and its rows (or columns) start 16-byte aligned, as Vulkan
// requires of a cooperative matrix's memory. NATIVE-ONLY, as the subgroup operations: a kernel the web never
// translates (`zn_mlp`'s native kernels) calls them.
//
// ON THE CPU, AN EMULATION. There a matrix is the matrix itself - its 256 numbers, row after row, the factors' widened
// from bfloat16 to f32 - and each operation does what SPIR-V says it does, number by number: a load reads each number
// where its layout and stride put it, a product adds each sum's 16 products in the inner index's order, a store writes
// each sum's bits. No CPU twin of one lane can run them - a matrix belongs to a whole subgroup - but code that runs a
// workgroup's lanes itself, phase by phase, can: `zn_mlp.emulateTensorWorkgroup`, which checks the device path's
// places and strides against the twin.

/// A cooperative matrix's side here: 16 x 16, every factor and every sum - the shape every device with tensor cores
/// offers for 16-bit factors and f32 sums.
pub const matrix_side: u32 = 16;

/// What a cooperative matrix is in a product (SPIR-V's `CooperativeMatrixUse`): the left factor, the right factor, or
/// the sums they are added into.
pub const MatrixUse = enum(u32) { left = 0, right = 1, sums = 2 };

/// How a cooperative matrix lies in memory (SPIR-V's `CooperativeMatrixLayout`): row after row, each row's numbers
/// together and rows `stride` apart, or column after column.
pub const MatrixLayout = enum(u32) { row_major = 0, column_major = 1 };

/// The placeholder's length for a `use` matrix of `rows` x `columns` (the section's head): what the legaliser decodes.
pub fn matrixPlaceholderLength(use: MatrixUse, rows: u32, columns: u32) u32 {
    const placeholder_base: u32 = 0xC0_0000;
    const use_place: u32 = 0x1_0000;
    const rows_place: u32 = 0x100;
    return placeholder_base + @backingInt(use) * use_place + rows * rows_place + columns;
}

/// The type of a cooperative matrix of `use`, `matrix_side` x `matrix_side` (the section's head): its placeholder on
/// the GPU; on the CPU, the matrix itself, row after row.
pub fn CooperativeMatrix(comptime use: MatrixUse) type {
    if (!is_gpu) {
        return [matrix_side * matrix_side]f32;
    }
    return [matrixPlaceholderLength(use, matrix_side, matrix_side)]f32;
}

/// A bfloat16 number's f32, exactly: its bits as the top half of the f32's (`zm.bfloat16ToFloat`, the same rule).
/// Inline, as every helper here a kernel's CPU code calls: inlined, it is compiled for the kernel's target, which a
/// build may set apart from this module's (the kit's tests build this module for the web's wasm32).
inline fn bfloat16Widened(bits: u16) f32 {
    const widened: u32 = @as(u32, bits) << 16;
    return @bitCast(widened);
}

/// A pointer to a word of workgroup memory - where a matrix's first number lies - on the GPU; a plain pointer on the
/// CPU, where the operations below are never compiled, so that their declarations stay valid there too.
pub const SharedWordPointer = if (is_gpu) *addrspace(.shared) u32 else *u32;

pub const LeftMatrix = CooperativeMatrix(.left);
pub const RightMatrix = CooperativeMatrix(.right);
pub const SumsMatrix = CooperativeMatrix(.sums);

/// `sums` set to zero in every number (`OpCompositeConstruct` of one number, which a cooperative matrix spreads over
/// all of its own).
pub inline fn matrixZero(sums: *SumsMatrix) void {
    if (!is_gpu) {
        @memset(sums, 0);
        return;
    }
    asm volatile (
        \\%zero_matrix = OpCompositeConstruct %sums_type %zero
        \\OpStore %sums %zero_matrix
        :
        : [sums_type] "t" (SumsMatrix),
          [sums] "" (sums),
          [zero] "" (@as(f32, 0.0)),
    );
}

/// A factor read from workgroup memory: `Matrix` (`LeftMatrix` or `RightMatrix`) from the words starting at `first`,
/// laid out as `layout` says, its rows (or columns) `stride` words apart - bfloat16 numbers, two to a word.
pub inline fn matrixLoad(
    comptime Matrix: type,
    matrix: *Matrix,
    first: SharedWordPointer,
    stride: u32,
    comptime layout: MatrixLayout,
) void {
    if (!is_gpu) {
        // Line after line - a row, or a column - `stride` words apart, a line's numbers two to a word.
        const words: [*]const u32 = @ptrCast(first);
        for (0..matrix_side) |line| {
            for (0..matrix_side) |along| {
                const word: u32 = words[line * stride + along / 2];
                const shift: u5 = if (along % 2 == 0) 0 else 16;
                const bits: u16 = @truncate(word >> shift);
                const row: usize = if (layout == .row_major) line else along;
                const column: usize = if (layout == .row_major) along else line;
                matrix[row * matrix_side + column] = bfloat16Widened(bits);
            }
        }
        return;
    }
    const layout_value: u32 = @backingInt(layout);
    asm volatile (
        \\%loaded = OpCooperativeMatrixLoadKHR %matrix_type %first %layout %stride
        \\OpStore %matrix %loaded
        :
        : [matrix_type] "t" (Matrix),
          [matrix] "" (matrix),
          [first] "" (first),
          [layout] "" (layout_value),
          [stride] "" (stride),
    );
}

/// `sums` += `left` x `right`: the tensor cores' product.
pub inline fn matrixMultiplyAdd(
    sums: *SumsMatrix,
    left: *LeftMatrix,
    right: *RightMatrix,
) void {
    if (!is_gpu) {
        for (0..matrix_side) |row| {
            for (0..matrix_side) |column| {
                var sum: f32 = sums[row * matrix_side + column];
                for (0..matrix_side) |inner| {
                    sum += left[row * matrix_side + inner] * right[inner * matrix_side + column];
                }
                sums[row * matrix_side + column] = sum;
            }
        }
        return;
    }
    asm volatile (
        \\%left_value = OpLoad %left_type %left
        \\%right_value = OpLoad %right_type %right
        \\%sums_value = OpLoad %sums_type %sums
        \\%product = OpCooperativeMatrixMulAddKHR %sums_type %left_value %right_value %sums_value
        \\OpStore %sums %product
        :
        : [left_type] "t" (LeftMatrix),
          [right_type] "t" (RightMatrix),
          [sums_type] "t" (SumsMatrix),
          [left] "" (left),
          [right] "" (right),
          [sums] "" (sums),
    );
}

/// `sums` written to workgroup memory from `first`, row after row, rows `stride` words apart - each sum an f32 in a
/// word of its own.
pub inline fn matrixStore(
    first: SharedWordPointer,
    sums: *SumsMatrix,
    stride: u32,
) void {
    if (!is_gpu) {
        const words: [*]u32 = @ptrCast(first);
        for (0..matrix_side) |row| {
            for (0..matrix_side) |column| {
                words[row * stride + column] = @bitCast(sums[row * matrix_side + column]);
            }
        }
        return;
    }
    const row_major: u32 = @backingInt(MatrixLayout.row_major);
    asm volatile (
        \\%sums_value = OpLoad %sums_type %sums
        \\OpCooperativeMatrixStoreKHR %first %sums_value %layout %stride
        :
        : [sums_type] "t" (SumsMatrix),
          [sums] "" (sums),
          [first] "" (first),
          [layout] "" (row_major),
          [stride] "" (stride),
    );
}

test "kompute: a cooperative matrix's placeholder length says its use, rows and columns" {
    try expect(matrixPlaceholderLength(.left, 16, 16) == 0xC0_1010);
    try expect(matrixPlaceholderLength(.right, 16, 16) == 0xC1_1010);
    try expect(matrixPlaceholderLength(.sums, 16, 8) == 0xC2_1008);
    // On the CPU, the matrix itself.
    try expect(@typeInfo(SumsMatrix).array.len == matrix_side * matrix_side);
}

test "kompute: the cooperative matrices' CPU emulation - a load by rows and by columns, a product, a store" {
    // Two factors in words of bfloat16 pairs, 10 words a line: the left one by rows, the right one by columns - its
    // column c the words of line c - each number i + j / 8 (exact in bfloat16) at row i and column j of its matrix.
    const stride: u32 = 10;
    var words: [2 * matrix_side * stride]u32 = @splat(0);
    const right_first: usize = matrix_side * stride;
    for (0..matrix_side) |line| {
        for (0..matrix_side / 2) |pair| {
            const even: u32 = @intCast(2 * pair);
            const line_value: f32 = @floatFromInt(line);
            const even_value: f32 = @floatFromInt(even);
            const low: f32 = line_value + even_value / 8;
            const high: f32 = line_value + (even_value + 1) / 8;
            const low_bits: u32 = @as(u32, @bitCast(low)) >> 16;
            const high_bits: u32 = @as(u32, @bitCast(high)) >> 16;
            words[line * stride + pair] = low_bits | (high_bits << 16);
            // The right factor's column `line` holds its rows' numbers: row r of column c is c + r / 8 there.
            words[right_first + line * stride + pair] = low_bits | (high_bits << 16);
        }
    }
    var left: LeftMatrix = undefined;
    var right: RightMatrix = undefined;
    matrixLoad(LeftMatrix, &left, &words[0], stride, .row_major);
    matrixLoad(RightMatrix, &right, &words[right_first], stride, .column_major);
    try expect(left[3 * matrix_side + 5] == 3 + 5.0 / 8.0);
    try expect(right[5 * matrix_side + 3] == 3 + 5.0 / 8.0);
    var sums: SumsMatrix = undefined;
    matrixZero(&sums);
    matrixMultiplyAdd(&sums, &left, &right);
    var expected: f32 = 0;
    for (0..matrix_side) |inner| {
        const inner_value: f32 = @floatFromInt(inner);
        expected += (2 + inner_value / 8) * (7 + inner_value / 8);
    }
    try expect(sums[2 * matrix_side + 7] == expected);
    var stored: [matrix_side * 20]u32 = @splat(0);
    matrixStore(&stored[0], &sums, 20);
    try expect(@as(f32, @bitCast(stored[2 * 20 + 7])) == expected);
}

// ---- Workgroup shared memory + barriers (the tiling primitive) ----
// A workgroup barrier waits until every invocation of the workgroup has reached it, and makes their writes to
// workgroup memory visible to one another. The GPU build writes `OpControlBarrier` at workgroup scope, acquire-release
// on workgroup memory (`gpuWorkgroupBarrier`), which spv2wgsl writes as WGSL's `workgroupBarrier()`.
//
// Shared memory is a GPU-ONLY OPTIMISATION. A workgroup-address-space variable
// has no CPU equivalent and the CPU runs kernels as a plain sequential loop
// (no concurrent workgroup), so a tiling kernel comptime-splits on `is_gpu`:
// the GPU path loads a tile into shared memory then barriers; the CPU path
// reads the SAME data straight from the global storage buffers. The CPU result
// is the oracle; the shared path is trusted because it only CACHES identical
// data. Never read shared memory on the CPU side.

/// This invocation's index WITHIN its workgroup (0..config.workgroup-1).
/// GPU-only - call it only inside an `if (k.is_gpu)` branch.
pub inline fn localId() u32 {
    return gpu.local_invocation_id[0];
}

/// This workgroup's index along x. GPU-only (see `localId`).
///
/// !! UNRELIABLE on some drivers (observed wrong for many threads on Adreno
/// 7xx). PREFER deriving the decomposition from `c.id` (global_invocation_id),
/// which is delivered correctly everywhere: with a workgroup size of `W`,
///     const cell = c.id / W;   // == workgroup_id
///     const lid  = c.id % W;   // == local_invocation_id
/// Only reach for this builtin if you have confirmed it works on your target.
pub inline fn workgroupId() u32 {
    return gpu.workgroup_id[0];
}

/// The pointer type `shared` returns: a workgroup-storage pointer on GPU, a
/// plain pointer to an ordinary static array on CPU.
fn SharedPtr(comptime T: type, comptime n: usize) type {
    return if (is_gpu) *addrspace(.shared) [n]T else *[n]T;
}

/// Declare/access a workgroup-shared array `[n]T` named `name`. DECLARE IT AT
/// MODULE LEVEL (like the `g.bind(.field)` storage aliases) - calling it inside
/// a function makes Zig materialise the name as a runtime array that spv2wgsl
/// can't lower. Returns a pointer to the `var<workgroup>` the backend emits.
///     const tile = k.shared(f32, 256, "rot_tile");   // at module scope
/// On the CPU twin the array is an ordinary static one: a kernel's CPU path usually
/// works in global memory instead, but code that runs a whole workgroup's lanes
/// itself, one after another, may read and write it as the GPU's lanes would.
pub inline fn shared(
    comptime T: type,
    comptime n: usize,
    comptime name: []const u8,
) SharedPtr(T, n) {
    if (is_gpu) {
        return @extern(*addrspace(.shared) [n]T, .{ .name = name });
    }
    // CPU twin: a static backing array, one per NAME. Zig deduplicates a struct declared in a function by the
    // comptime values its body captures, so a body capturing only `T` and `n` would give every array of the same type
    // and length ONE buffer - harmless while the CPU never read them, wrong for code that runs a workgroup's lanes
    // itself. The name, captured too, makes each array its own.
    const Holder = struct {
        const array_name: []const u8 = name;
        var buf: [n]T = undefined;
    };
    return &Holder.buf;
}

/// HOW A MODULE'S BUFFERS COME BACK TO THE CPU (`Config.readback`):
///
///     .mirror   `readLatest`: after each dispatch, every field's first `element_count` elements are copied into
///               one staging buffer and land - about a frame later, polled - in a heap mirror the size of all of
///               `Buffers`. The browser's way, and the default.
///     .ranges   `readRange`: a range of one field, copied when asked through a staging buffer of
///               `Config.staging_bytes` - in chunks when the range is longer - and waited for. No mirror, and no
///               staging buffer the size of `Buffers`: for modules whose buffers run to hundreds of megabytes
///               (robotgpu). Native only, since a browser cannot wait for the GPU.
pub const Readback = enum { mirror, ranges };

/// Per-kernel-file configuration. `workgroup` is the threads-per-workgroup the
/// dispatch uses (v1 is 1D scalar; 2D/3D arrays come with the dimensional Ctx).
pub const Config = struct {
    max: u32,
    workgroup: u32 = 64,
    /// The most invocations one dispatch may have, where it is not `max` (0): a module whose kernels range over a
    /// buffer longer than its `max`-long ones says how far - zimrnum's kit, whose kernels over a batch's windows range
    /// over its activations (`compute_host`'s `run` refuses a dispatch past it).
    dispatch_max: u32 = 0,
    /// A LARGE DISPATCH: more than 65,535 workgroups at once, which no single dimension of a grid may hold. The host
    /// spreads them over rows (`compute_host.dispatchGrid`) and the kernel recovers its index from the grid's width
    /// (`linearInvocationId`). Off, a module's index is its x alone, and a dispatch past one row is refused.
    large_dispatch: bool = false,
    /// How the buffers come back to the CPU (`Readback`): a mirror of every field, or a range of one field at a time.
    readback: Readback = .mirror,
    /// For `.ranges`: the staging buffer's bytes - a longer range is read in chunks of this many.
    staging_bytes: u32 = 1 << 20,
};

/// This invocation's index in the dispatch. A one-row grid's is its x. A LARGE dispatch (`Config.large_dispatch`) lays
/// its workgroups out in rows of up to 65,535, and the index counts the whole rows before this one - each row holds
/// `num_workgroups.x x workgroup` invocations:
///
///     row 0    workgroups 0 .. 65534    invocations 0 .. 65535 x 64 - 1
///     row 1    workgroups 0 .. 65534    the next 65535 x 64
///     row 2    workgroups 0 .. k        the rest; the last row may run past the count - the kernel's own guard
///                                       (`if (id >= count) return`) stops those invocations
///
/// GPU-only: the CPU twin runs `for id in 0..n` and needs no grid.
inline fn linearInvocationId(comptime workgroup: u32, comptime large_dispatch: bool) u32 {
    const along_row: u32 = gpu.global_invocation_id[0];
    if (!large_dispatch) {
        return along_row;
    }
    const row: u32 = gpu.global_invocation_id[1];
    const row_width: u32 = gpu.num_workgroups[0] * workgroup;
    return row * row_width + along_row;
}

/// The compute context handed to a kernel: `c.id` is this invocation's global
/// index, `c.params` is the kernel's `Params` by value. Buffers are NOT in here -
/// reach them through the module-level `b` alias (`b.field[c.id]`).
pub fn Ctx(comptime Module: type) type {
    return struct {
        id: u32,
        params: Module.Params,
    };
}

/// `OpControlBarrier` with `std.spirv.workgroupBarrier`'s operands - workgroup execution and memory scopes,
/// acquire-release on workgroup memory - written here, inline, because the standard library's is an ordinary function:
/// called, it leaves the barrier in a function of its own, where spv2wgsl's check that no lane returns before a barrier
/// (`checkBarrierUniformity`, within one function) cannot see it.
inline fn gpuWorkgroupBarrier() void {
    const workgroup_scope: u32 = @backingInt(gpu.Scope.workgroup);
    const semantics: gpu.MemorySemantics = .{ .acquire_release = true, .workgroup_memory = true };
    asm volatile (
        \\OpControlBarrier %execution %memory %semantics
        :
        : [execution] "" (workgroup_scope),
          [memory] "" (workgroup_scope),
          [semantics] "" (@as(u32, @bitCast(semantics))),
    );
}

/// Workgroup barrier: every thread in the group waits here, so shared-memory
/// writes issued before the barrier are visible to reads after it. On the GPU
/// this lowers (via spv2wgsl) to WGSL `workgroupBarrier()`; on the CPU it is a
/// no-op (the global-memory path needs no barrier).
///
/// !! UNIFORM CONTROL FLOW (hard WGSL rule, learned the hard way): a barrier
/// must be executed by EVERY invocation in the workgroup. A data-dependent
/// early-return BEFORE the barrier makes it non-uniform - it compiles, but on
/// real drivers the barrier silently does not synchronise and shared reads
/// return zero. So NEVER write:
///     if (c.id >= count) return;   // <- some lanes exit
///     ...; k.workgroupBarrier();   // <- now non-uniform: BROKEN on device
/// Instead, dispatch an exact multiple of the workgroup size (so no lane is
/// out of range) and guard the per-lane WORK, not the barrier:
///     if (in_range) { tile[lid] = ...; }
///     k.workgroupBarrier();        // <- top-level, every lane reaches it
///     if (in_range) { out[gid] = tile[...]; }
/// (spv2wgsl rejects it at build time, `checkBarrierUniformity`: the WGSL
/// validators, naga among them, do not flag it.)
pub inline fn workgroupBarrier() void {
    if (is_gpu) {
        gpuWorkgroupBarrier();
    }
}

/// The name prefix of a UNIFORM workgroup array (`sharedUniform`). spv2wgsl writes every load of a workgroup variable
/// so named as WGSL's `workgroupUniformLoad`, and keeps the name over any other the variable picks up; its own copy of
/// the prefix (`uniform_workgroup_prefix`) must stay equal to this one.
pub const uniform_shared_prefix: []const u8 = "zimr_uniform_";

/// Declare a UNIFORM workgroup-shared array `[n]T` named `name` - at module level, as `shared` - one whose values every
/// invocation of the workgroup reads together, at the same point, to decide something they must all decide alike:
/// whether a loop with barriers inside goes round again, which of two paths with barriers on them to take. It is a
/// BROADCAST: whoever decides writes it, with plain stores; everyone reads it together, through `workgroupUniformLoad`
/// and nothing else. spv2wgsl writes every read of it as the uniform load, which every invocation must reach - so an
/// invocation that needs the value for arithmetic of its own (to lower a count, say) keeps a copy of its own, and
/// writes the shared value without reading it back.
///
/// Why it is a kind of its own: WGSL's validators check uniformity from the source alone, and take any read of
/// workgroup memory to be possibly different in different invocations. A barrier behind a decision made on a plain read
/// is refused - by Chrome for the whole shader - although every invocation would decide alike. `workgroupUniformLoad`
/// is the read they accept as the same everywhere, and the name tells spv2wgsl which reads are to be written so.
pub inline fn sharedUniform(
    comptime T: type,
    comptime n: usize,
    comptime name: []const u8,
) SharedPtr(T, n) {
    return shared(T, n, uniform_shared_prefix ++ name);
}

/// READ A UNIFORM WORKGROUP VALUE (`sharedUniform`): every invocation of the workgroup reads `array[index]` together
/// and gets the same value, so a decision made on it is the same in all of them - WGSL's `workgroupUniformLoad`. On
/// the GPU: a barrier (every earlier write to workgroup memory visible), the read, and a barrier (no invocation writes
/// the value again before all have read it) - the builtin's own meaning, written out for SPIR-V, whose read spv2wgsl
/// turns into the builtin itself. Like a barrier it must be reached by every invocation of the workgroup: call it only
/// where they all are. On the CPU, the plain read.
pub inline fn workgroupUniformLoad(
    comptime T: type,
    comptime n: usize,
    array: SharedPtr(T, n),
    index: u32,
) T {
    if (is_gpu) {
        gpuWorkgroupBarrier();
        const value: T = array[index];
        gpuWorkgroupBarrier();
        return value;
    }
    return array[index];
}

/// The element view a kernel sees for a `Buffers` field. Zig 1245 bans
/// `@Vector` fields inside `extern struct`s on CPU targets, so vector buffers
/// are DECLARED as `[N][M]f32` (extern-legal, guaranteed layout, `align(M*4)`
/// so the stride matches std430). A kernel wants the ergonomic `@Vector(M,f32)`
/// element, so `bind` re-presents `[N][M]f32` as `[N]@Vector(M,f32)` - the two
/// are byte-identical, and the `align(M*4)` on the field satisfies the vector's
/// alignment. Non-`[M]f32` fields (scalar arrays like `[N]u32`) pass through
/// unchanged.
fn BoundView(comptime FieldT: type) type {
    const info: std.builtin.Type = @typeInfo(FieldT);
    if (info != .array) {
        return FieldT;
    }
    const outer: std.builtin.Type.Array = info.array;
    const inner: std.builtin.Type = @typeInfo(outer.child);
    if (inner == .array and inner.array.child == f32 and
        (inner.array.len == 2 or inner.array.len == 4))
    {
        return [outer.len]@Vector(inner.array.len, f32);
    }
    return FieldT;
}

/// True when `FieldT` is a `[N][M]f32` vector buffer that `BoundView` reshapes.
fn isVecBuffer(comptime FieldT: type) bool {
    return BoundView(FieldT) != FieldT;
}

/// The type `g.uniform()` returns: a pointer to the kernel's `Params`.
///   - GPU build: a pointer into the `uniform` address space - the shader's
///     `@group(0) @binding(0) var<uniform> P`. Reads become uniform loads.
///   - CPU build: a plain pointer into the module's `Globals.P`, which the host fills before
///     running the kernel loop. Reads become normal field reads.
/// One declaration, both backends - the essence of kompute's one-source model.
pub fn Uniform(comptime Module: type) type {
    return if (is_gpu)
        *addrspace(.uniform) Module.Params
    else
        *Module.Params;
}

/// The binding of a kernel's `Params` uniform, in descriptor set 0.
pub const params_binding: u32 = 0;

/// The binding of a `Buffers` field's storage buffer, in descriptor set 0: one past the `Params` uniform, then the
/// fields in declaration order.
pub fn bufferBinding(comptime Buffers: type, comptime field: meta.FieldEnum(Buffers)) u32 {
    return params_binding + 1 + @backingInt(field);
}

/// What a kernel file's `PushConstants` must be, checked when a kernel reads them (`push`): an extern struct - its
/// layout fixed, as the GPU reads it - of a whole number of 4-byte words, at most 128 bytes, the least every Vulkan
/// device holds.
fn requirePushConstants(comptime Module: type) void {
    if (!@hasDecl(Module, "PushConstants")) {
        @compileError("g.push(): the kernel file declares no `PushConstants`");
    }
    const Push: type = Module.PushConstants;
    const info = @typeInfo(Push);
    const is_extern_struct: bool = info == .@"struct" and info.@"struct".layout == .@"extern";
    if (!is_extern_struct) {
        @compileError("`PushConstants` must be an extern struct, its layout fixed as the GPU reads it");
    }
    if (@sizeOf(Push) % 4 != 0) {
        @compileError("`PushConstants` must be a whole number of 4-byte words");
    }
    if (@sizeOf(Push) > 128) {
        @compileError("`PushConstants` holds more than the 128 bytes every Vulkan device guarantees");
    }
}

/// The module-level globals namespace. On GPU the buffers are `extern` storage
/// bindings and the params an `extern` uniform; on CPU both are plain `var`s the
/// host points at heap storage. A kernel file does
/// `pub const g = k.Globals(@This()); const b = &g.B;`.
///
/// On GPU every binding carries its number, declared here (`params_binding`, `bufferBinding`): the `Params` uniform
/// at 0, then each `Buffers` field. spv2wgsl copies the numbers into the WGSL the web host reads; the native host
/// reads them from the SPIR-V itself.
pub fn Globals(comptime Module: type) type {
    return if (is_gpu) struct {
        /// The kernel's `Params`, in the uniform address space. A pointer, declared through `@extern` so it can carry
        /// its binding; `g.P.count` reads a field through it exactly as through a value.
        pub const P: *addrspace(.uniform) Module.Params = @extern(*addrspace(.uniform) Module.Params, .{
            .name = "P",
            .decoration = .{ .descriptor = .{ .set = 0, .binding = params_binding } },
        });

        /// The binding of the `Params` uniform (`params_binding`): what a host lays its bind groups out by.
        pub const uniform_binding: u32 = params_binding;

        /// The binding of a `Buffers` field's storage buffer (`bufferBinding`).
        pub fn bindingOf(comptime field: meta.FieldEnum(Module.Buffers)) u32 {
            return bufferBinding(Module.Buffers, field);
        }

        /// A `Buffers` field, as a storage buffer of its own. Each field has its own binding: the whole struct in one
        /// binding was read at wrong offsets on Adreno GPUs above about a thousand invocations - large constant
        /// offsets inside one binding were mis-addressed - while separate bindings, the arrangement hand-written
        /// WebGPU programs use, read correctly on the same devices. A kernel file aliases each field once:
        ///     const pos = g.bind(.pos);
        ///     ... pos[i] = ...;            // a pointer to the array, indexed directly
        /// The binding's number is `bufferBinding(field)`.
        pub fn bind(
            comptime field: meta.FieldEnum(Module.Buffers),
        ) *addrspace(.storage_buffer) BoundView(@FieldType(Module.Buffers, @tagName(field))) {
            const FieldT = @FieldType(Module.Buffers, @tagName(field));
            // `[N][M]f32` storage is byte-identical to `[N]@Vector(M,f32)`, but a
            // storage-address-space pointer cast between the two is rejected by the
            // compiler. Declare the extern symbol AS the view type directly - same
            // symbol, same bytes - so no cast is needed. Scalar fields have
            // BoundView == FieldT, so this is unchanged for them.
            //
            // The BINDING must be a single-item pointer to a STRUCT - that is the
            // SPIR-V block shape a storage buffer takes, and the compiler rejects a
            // pointer straight at the array. Wrap the view in a one-field block and
            // hand back a pointer to that field: same symbol, same bytes, and a
            // kernel still writes `pos[i]` with no `.items` in sight.
            const Block = extern struct { items: BoundView(FieldT) };
            const block: *addrspace(.storage_buffer) Block = @extern(*addrspace(.storage_buffer) Block, .{
                .name = "kbuf_" ++ @tagName(field),
                .decoration = .{ .descriptor = .{ .set = 0, .binding = bufferBinding(Module.Buffers, field) } },
            });
            return &block.items;
        }

        // Read the Params uniform through a module alias.
        // The mirror of `bind`, but for the single `Params` uniform instead of a storage buffer.
        // A lean kernel file aliases it once at module scope:
        //     const P = g.uniform();
        //     ... if (id >= P.count) return; ...   // reads lower to uniform loads
        // Returning the uniform POINTER (instead of copying Params into a per-dispatch `Ctx`, as
        // `installKernel` does) is what lets `installKernelLean` emit half-size, dead-branch-free
        // WGSL. Same symbol `P` the stock path uses.
        pub fn uniform() Uniform(Module) {
            return P;
        }

        /// The kernel's PUSH CONSTANTS (`Module.PushConstants`), in the push-constant address space: values the host
        /// writes into the command stream for each dispatch (`compute_host.runPushed`), with no buffer and no binding.
        /// Declared only when a kernel reads them; the Vulkan host then gives the pipeline a layout with a range for
        /// them.
        pub const pushed_values: *addrspace(.push_constant) Module.PushConstants =
            @extern(*addrspace(.push_constant) Module.PushConstants, .{ .name = "push_constants" });

        /// The push constants, read through the pointer as `g.uniform()`'s fields are. BIND IT ONCE AT MODULE SCOPE,
        /// as `params` is - `const pushed = g.push();`, then `pushed.level` in a kernel: there it is a compile-time
        /// constant. Called inside a kernel, the returned pointer would live in a function variable, and SPIR-V's
        /// logical addressing forbids a variable holding a pointer.
        pub fn push() *addrspace(.push_constant) Module.PushConstants {
            comptime requirePushConstants(Module);
            return pushed_values;
        }
    } else struct {
        pub var B: Module.Buffers = undefined;
        pub var P: Module.Params = undefined;

        /// The binding of the `Params` uniform (`params_binding`): what a host lays its bind groups out by - the host
        /// runs with this form of `Globals`, since its copy of a kernel module is compiled for the CPU.
        pub const uniform_binding: u32 = params_binding;

        /// The binding of a `Buffers` field's storage buffer (`bufferBinding`).
        pub fn bindingOf(comptime field: meta.FieldEnum(Module.Buffers)) u32 {
            return bufferBinding(Module.Buffers, field);
        }

        /// CPU twin of the per-field binding: a pointer into the module's
        /// plain `B` storage, so `pos[i]` indexes identically on both sides.
        /// Vector buffers are stored as `[N][M]f32` (extern-safe on 1245) and
        /// re-presented as `[N]@Vector(M,f32)` - same bytes, see `BoundView`.
        pub fn bind(
            comptime field: meta.FieldEnum(Module.Buffers),
        ) *BoundView(@FieldType(Module.Buffers, @tagName(field))) {
            const FieldT = @FieldType(Module.Buffers, @tagName(field));
            const ptr = &@field(B, @tagName(field));
            if (comptime isVecBuffer(FieldT)) {
                return @ptrCast(@alignCast(ptr));
            }
            return ptr;
        }

        // The CPU twin of uniform().
        // On the CPU build there is no uniform address space; the host fills the module's plain
        // `P` before running the kernel loop, and the kernel reads it through this pointer. One
        // source, both backends - the same trick `bind` plays for the buffers.
        pub fn uniform() Uniform(Module) {
            return &P;
        }

        /// The CPU twin of the push constants: the host writes a dispatch's values here before the kernel loop runs
        /// (`compute_host.runPushed`), and the kernel reads them through `push` - one source, both backends.
        pub var pushed_values: Module.PushConstants = undefined;

        pub fn push() *const Module.PushConstants {
            comptime requirePushConstants(Module);
            return &pushed_values;
        }
    };
}

// ===== The "lean" kernel form =====
// WHY THIS EXISTS. The stock `installKernel` below builds a `Ctx` and copies `Params`
// field-by-field out of the uniform on every dispatch. That copy is CORRECT - see the long note
// in `installKernel` for the `OpCopyLogical` bug it avoids - but Zig's SPIR-V backend wraps it in
// a merge ladder of comptime-dead guard branches (`if (31u == 31u) { ... }`), so the emitted WGSL
// comes out about twice the size the kernel body warrants.
//
// The LEAN form reads the uniform DIRECTLY through a module-level alias (`const P = g.uniform();`),
// exactly the way buffers are read via `g.bind`. No Ctx, no field-by-field copy, no dead ladder.
// A lean kernel therefore takes a plain `id: u32` rather than a `Ctx`.
//
// PURELY ADDITIVE: `installKernel` and `Ctx` are untouched, so every existing zimr kernel is
// unaffected and can migrate one at a time.

/// The lean twin of `installKernel`: generate the SPIR-V compute entry for kernel `name`, but
/// invoke it as `Module.<name>(id)` with the raw thread index instead of constructing and passing
/// a `Ctx`. The kernel reads its parameters through the module-level `g.uniform()` alias, so NO
/// per-dispatch param copy is emitted - that is the whole point (see the block above).
///
/// A no-op on the CPU target: there a kernel is just a Zig function the host calls in a loop, so
/// there is nothing to export. Call once per kernel from the file's `comptime {}` block.
pub fn installKernelLean(comptime Module: type, comptime name: []const u8) void {
    // Off the GPU target there is no compute entry point to export; the host drives the CPU loop
    // itself. So compiling for the native/wasm host, this function does nothing.
    if (!is_gpu) {
        return;
    }

    // The workgroup size is fixed per kernel file by `config.workgroup`, and it is the single
    // source of truth: it is baked into the SPIR-V `LocalSize`, and spv2wgsl reads that back to
    // emit `@workgroup_size(N, 1, 1)`. Neither the build script nor the host repeats the number.
    const workgroup_x: u32 = Module.config.workgroup;

    // The exported entry point. WebGPU dispatches this once per thread; it reads the built-in
    // global invocation id, takes lane 0's component (the flat 1-D thread index), and hands it to
    // the kernel body. One `Entry` is generated per kernel `name`.
    const Entry = struct {
        fn run() callconv(.{ .spirv_kernel = .{ .x = workgroup_x, .y = 1, .z = 1 } }) void {
            // Compute kernels do not want implicit bounds-check traps; the kernel body guards its
            // own index (`if (id >= P.count) return;`).
            @setRuntimeSafety(false);

            const thread_id: u32 = linearInvocationId(Module.config.workgroup, Module.config.large_dispatch);
            @field(Module, name)(thread_id);
        }
    };

    // Export under exactly `name`, so the host selects this entry with
    // `createComputePipeline(module, name)` and spv2wgsl picks it via `--entry=<name>`.
    @export(&Entry.run, .{ .name = name });
}

/// Generate the SPIR-V compute entry point for kernel `name` in `Module`. Reads
/// `global_invocation_id`, builds a `Ctx` (params by value from the uniform), and
/// calls `Module.<name>(ctx)`. The exported symbol is `name`, so the host selects
/// it with `createComputePipeline(module, name)`. A no-op on the CPU target.
/// Call once per kernel from the file's `comptime {}` block.
pub fn installKernel(comptime Module: type, comptime name: []const u8) void {
    if (!is_gpu) {
        return;
    }
    // `config.workgroup` is the single source of truth for the workgroup size:
    // emit it as the entry's SPIR-V `OpExecutionMode LocalSize` so spv2wgsl reads
    // the WGSL `@workgroup_size` straight off the compiled module. No build-side
    // `--workgroup` flag, no duplicated literal in build.zig.
    const wg_x: u32 = Module.config.workgroup;
    const Entry = struct {
        fn run() callconv(.{ .spirv_kernel = .{ .x = wg_x, .y = 1, .z = 1 } }) void {
            @setRuntimeSafety(false);

            // FIELD BY FIELD, never `.params = Module.g.P`.
            //
            // `P` lives in the UNIFORM address space, where SPIR-V decorates its struct
            // as a Block with explicit member Offsets. `Ctx.params` is a function-local,
            // with no such decorations. Writing `.params = Module.g.P` asks for a
            // whole-struct copy BETWEEN THOSE TWO LAYOUTS - an OpCopyLogical - and it
            // silently dropped a member: `n_cols` (field 15 of 20) arrived as 0 on device
            // while its neighbour `n_rows` (field 16) arrived correctly, so the uniform
            // buffer was right and the COPY was wrong. It cost a fluid sim that computed
            // a 5704-cell grid with n_cols = 0, collapsed every particle onto one cell,
            // and rendered a black screen.
            //
            // Reading each member instead emits an OpAccessChain + OpLoad at a known
            // offset - no cross-layout struct copy exists to get wrong. Scalars only, so
            // it is the same number of loads the kernel would have done anyway.
            // Iterate FIELD ENUM VALUES, not the `field_names` slice: iterating the
            // slice-of-slices makes the SPIR-V backend materialise every field NAME as
            // data (`array<u32,6>` = "count"+nul), and spv2wgsl cannot lower the
            // initialiser functions Zig emits for them. Enum values are plain integers.
            const FE = meta.FieldEnum(Module.Params);
            var params: Module.Params = undefined;
            inline for (comptime std.enums.values(FE)) |fe| {
                @field(params, @tagName(fe)) = @field(Module.g.P, @tagName(fe));
            }

            const c: Ctx(Module) = .{
                .id = linearInvocationId(Module.config.workgroup, Module.config.large_dispatch),
                .params = params,
            };
            @field(Module, name)(c);
        }
    };
    @export(&Entry.run, .{ .name = name });
}

/// Install EVERY kernel the module lists in its `pub const kernels` - the
/// one-call form of `installKernel`. A kernel file names its entries once:
///
///     pub const kernels = [_][:0]const u8{ "clearGrid", "countGrid", "scatter" };
///     comptime { k.installKernels(@This()); }
///
/// instead of repeating `installKernel(@This(), "clearGrid")` per kernel. The
/// host's `Compute(M).initGpu` reads the SAME `M.kernels` to build its
/// per-kernel WGSL array (`@embedFile(name ++ "_wgsl")` in a comptime loop), so
/// this one list is the single source of truth for "what kernels exist". The
/// payoff: a name in `kernels` that the build pipeline didn't generate WGSL for
/// is a missing-`@embedFile` *compile error*, not a silent runtime "kernel not
/// registered" (the old failure mode when the hand-kept host list drifted from
/// the `installKernel` calls). A no-op on the CPU target - there a kernel is
/// just a Zig fn the host calls in a loop, nothing to export.
///
/// A kernel that takes the raw index is lean (`installKernelLean`), one that takes
/// a `Ctx` is not: its signature says which, here as on the host, so one module may
/// hold both.
pub fn installKernels(comptime Module: type) void {
    if (!is_gpu) {
        return;
    }
    inline for (Module.kernels) |name| {
        const takes_raw_id: bool = @TypeOf(@field(Module, name)) == fn (u32) void;
        if (takes_raw_id) {
            installKernelLean(Module, name);
        } else {
            installKernel(Module, name);
        }
    }
}

test "kompute: the atomics take a pointer to an array of u32, and nothing else" {
    try expect(isU32ArrayPointer(*[8]u32));
    try expect(!isU32ArrayPointer(*[8]f32));
    try expect(!isU32ArrayPointer([]u32));
    try expect(!isU32ArrayPointer(*u32));
}

test "kompute: all ten atomic operations match WGSL and SPIR-V return-old semantics" {
    var words: [4]u32 = .{ 10, 0xFFFF_FFFF, 0, 0b1010 };
    try expectEqual(@as(u32, 10), atomicLoad(&words, 0));
    try expectEqual(@as(u32, 10), atomicAdd(&words, 0, 5));
    try expectEqual(@as(u32, 15), atomicSub(&words, 0, 3));
    try expectEqual(@as(u32, 12), atomicExchange(&words, 0, 99));
    try expectEqual(@as(u32, 99), atomicLoad(&words, 0));

    try expectEqual(@as(u32, 0xFFFF_FFFF), atomicMin(&words, 1, 42));
    try expectEqual(@as(u32, 42), atomicMin(&words, 1, 100));
    try expectEqual(@as(u32, 42), atomicMin(&words, 1, 7));
    try expectEqual(@as(u32, 7), atomicLoad(&words, 1));

    try expectEqual(@as(u32, 0), atomicMax(&words, 2, 13));
    try expectEqual(@as(u32, 13), atomicMax(&words, 2, 4));
    try expectEqual(@as(u32, 13), atomicMax(&words, 2, 77));
    try expectEqual(@as(u32, 77), atomicLoad(&words, 2));

    try expectEqual(@as(u32, 0b1010), atomicOr(&words, 3, 0b0101));
    try expectEqual(@as(u32, 0b1111), atomicAnd(&words, 3, 0b1100));
    try expectEqual(@as(u32, 0b1100), atomicXor(&words, 3, 0b0110));
    try expectEqual(@as(u32, 0b1010), atomicLoad(&words, 3));

    atomicStore(&words, 3, 1234);
    try expectEqual(@as(u32, 1234), atomicLoad(&words, 3));
}
