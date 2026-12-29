//! SPIR-V ON VULKAN - reading, checking and legalizing the modules the Zig compiler emits, for the Vulkan host.
//!
//! Every zimr shader is written in Zig and compiled by `zig build-obj -target spirv32-vulkan`. The web build turns
//! that SPIR-V into WGSL (spv2wgsl); the Vulkan host hands the SAME SPIR-V to the driver - after a few adjustments,
//! because the compiler's output does not meet every rule of Vulkan's environment. `legalize` makes them when a
//! module is loaded, each a few instructions wide:
//!
//!   1. A fragment shader that writes `FragDepth` must declare `OpExecutionMode %entry DepthReplacing`. WGSL infers
//!      the mode, so the web needs nothing; Zig cannot express it (`SpirvFragmentOptions` has no such field, and
//!      inline assembly may not set execution modes). `legalize` inserts it.
//!   2. A storage buffer a VERTEX shader reads should be decorated `NonWritable`: without the decoration it counts as
//!      written, and the vertex stage may write storage memory only under the `vertexPipelineStoresAndAtomics`
//!      feature. The Zig compiler decorates const storage pointers itself; zimr's `StorageBufferPtr` is not const, so
//!      `legalize` decorates every vertex-stage storage buffer it can prove is never written. A written one is
//!      refused by name; one whose pointer escapes into a function call is left undecorated, legal because the host
//!      enables the feature wherever the GPU offers it.
//!   3. `ArrayStride` on a POINTER type gives meaning to exactly one instruction, `OpPtrAccessChain`. The compiler
//!      decorates pointer types this way even when no such instruction exists, and validators may refuse the
//!      decoration on a storage class that is not `PhysicalStorageBuffer`. With no `OpPtrAccessChain` in the module
//!      the decoration means nothing, so `legalize` drops it.
//!   4. `OpSource` names the source language, and Zig's value (12) was added to SPIR-V in 2024: validators built
//!      before then reject the whole module over it. It is debug information only, so `legalize` declares `Unknown`.
//!   5. A SUBGROUP instruction (`OpGroupNonUniform*`, written by kompute's inline assembly) needs its capability
//!      declared - `GroupNonUniformArithmetic` for a sum, `GroupNonUniformShuffle` for a shuffle - and the compiler's
//!      assembler declares none. `legalize` declares each one the module's instructions need
//!      (`findSubgroupCapabilities`). Native only: the web's WGSL has no subgroups, and these kernels never go there.
//!      So too a subgroup BUILT-IN - `SubgroupId` (`kompute.subgroupId`) and its kin - which needs `GroupNonUniform`.
//!   6. A COOPERATIVE MATRIX - a tensor core's operand (kompute's cooperative matrices) - has a type the compiler
//!      cannot declare, so a kernel names a PLACEHOLDER: an f32 array whose length says the matrix's use, rows and
//!      columns (`MatrixPlaceholders`). `legalize` rewrites each one, in place and under its own id, into
//!      `OpTypeCooperativeMatrixKHR` - its factors' numbers in the 16-bit type the device offers (`MatrixHalves`), its
//!      sums' in f32, at subgroup scope - declares the constants and the half type that names, the capabilities and
//!      the extensions, and drops any decoration on the placeholder. A module with placeholders is refused for a
//!      device that offers no cooperative matrices. Native only, as the subgroups.
//!   7. THE VULKAN MEMORY MODEL, where cooperative matrices are: Vulkan takes a module declaring them only with the
//!      `VulkanMemoryModel` capability (VUID-VkShaderModuleCreateInfo-pCode-08737), and spirv-val takes that
//!      capability only with that memory model. So such a module's memory model becomes Vulkan's, with the capability
//!      and its device scope's (kompute's atomics are at Device scope) - and since under that model a plain load or
//!      store is PRIVATE, ordered by no barrier, every access through a pointer into workgroup memory (the tiles a
//!      workgroup's invocations share across a barrier, and the matrices loaded from them) is made
//!      `NonPrivatePointer`, as glslang makes a `shared` variable's (`VulkanMemoryModelPlan`). kompute's barriers are
//!      acquire-release and its atomics relaxed, both what the model takes; a `Coherent` or `Volatile` decoration,
//!      which it forbids, is refused.
//!
//! And three refusals, each by name: `Capability Linkage`, which marks a module that is not a complete program (some
//! compiler versions emit it on every module); a vertex shader that writes a storage buffer; and a struct holding a
//! runtime array without `Block`, which Vulkan rejects whether or not anything uses it.
//!
//! The file also REFLECTS an entry point - which globals it uses, where each is bound, what a vertex input looks like
//! - so the host can build descriptor-set layouts and vertex layouts from the SPIR-V itself, and CHECKS a module
//! against the rules zimr knows, so the build can refuse a module before any GPU sees it.
//!
//! ---- HOW A SPIR-V MODULE IS LAID OUT ----
//!
//! A module is an array of 32-bit words: a 5-word header (magic number, version, generator, the id bound, a zero),
//! then instructions. An instruction's first word holds its length in words (high 16 bits) and its opcode (low 16
//! bits); its operands follow. The instructions come in a fixed order of sections:
//!
//!     capabilities, extensions, extended-instruction imports, the memory model,
//!     entry points, execution modes,                                         <- DepthReplacing is inserted here
//!     debug names (OpName, OpMemberName, OpString, OpSource, ...),
//!     annotations (OpDecorate, OpMemberDecorate, ...),                       <- NonWritable is inserted here
//!     types, constants and global variables,
//!     functions.
//!
//! Since SPIR-V 1.4 an entry point lists EVERY global it uses in its interface, not only its inputs and outputs - so
//! the interface IS the reflection: no data-flow analysis is needed to know what a shader binds.
//!
//! Std only, pure, and the same on every platform: the build's gate runs `check` in the Linux sandbox, the Windows
//! host runs `legalize` and `reflect` at load time.

const std = @import("std");

const Allocator = std.mem.Allocator;
const ArrayList = std.ArrayList;
const AutoHashMapUnmanaged = std.AutoHashMapUnmanaged;
const builtin = @import("builtin");
const eql = std.mem.eql;
const expect = std.testing.expect;
const expectEqual = std.testing.expectEqual;
const expectEqualSlices = std.testing.expectEqualSlices;
const expectEqualStrings = std.testing.expectEqualStrings;
const expectError = std.testing.expectError;
const indexOf = std.mem.indexOf;
const sliceAsBytes = std.mem.sliceAsBytes;
const testing_allocator = std.testing.allocator;

comptime {
    // Literal strings are bytes packed little-endian into words; reading them as the words' bytes in memory is right
    // only on a little-endian host - every zimr target is one.
    if (builtin.cpu.arch.endian() != .little) {
        @compileError("spv_vulkan reads SPIR-V strings as little-endian bytes");
    }
}

pub const magic_number: u32 = 0x07230203;
pub const header_word_count: usize = 5;

pub const Error = error{
    /// The words do not start with SPIR-V's magic number, or are shorter than the header.
    NotSpirv,
    /// A push-constant block with a member that is neither a scalar nor a vector of scalars (`pushConstantBytes`).
    PushConstantMemberUnsupported,
    /// An instruction's length is zero or runs past the end of the module.
    Truncated,
    /// `Capability Linkage`: not a complete program, which Vulkan cannot load.
    LinkageCapability,
    /// A vertex shader writes a storage buffer. WebGPU forbids writable storage in the vertex stage, so such a shader
    /// cannot run on the web, and is not one of zimr's.
    VertexStageStorageWrite,
    /// A struct holds a runtime-sized array without `Block`: Vulkan allows a runtime array only as the last member of
    /// a `Block` struct, and rejects any other struct holding one, used or not.
    RuntimeArrayOutsideBlock,
    /// The module holds cooperative-matrix placeholders (`MatrixPlaceholders`) and the device it is legalized for
    /// offers no cooperative matrices (`LegalizeOptions.matrix_halves` is `.none`): its kernels cannot run there.
    CooperativeMatrixUnoffered,
    /// A module with cooperative matrices, which runs under the Vulkan memory model (`legalize`'s seventh adjustment),
    /// decorates something `Coherent` or `Volatile` - which that model forbids - or declares a memory model other than
    /// GLSL450's or Vulkan's.
    MemoryModelUnsupported,
    /// A cooperative matrix loaded from or stored to workgroup memory without a stride, which a memory operand - its
    /// `NonPrivatePointer` (`legalize`'s seventh adjustment) - can only follow.
    MatrixAccessWithoutStride,
    /// `reflect` was asked for an entry point the module does not have.
    NoSuchEntryPoint,
    OutOfMemory,
};

// ---- The SPIR-V vocabulary this file reads: SPIR-V's own names, non-exhaustive so a switch can default. ----

/// `OpSource`'s language for Zig, added to the SPIR-V registry in 2024: validators built before then reject the value
/// as unknown, and with it the whole module. The source language is debug information only, so `legalize` declares
/// `Unknown` instead - the value every validator accepts.
const source_language_zig: u32 = 12;
const source_language_unknown: u32 = 0;

/// `OpMemoryModel`'s memory models this file reads and writes: GLSL450's, the compiler's, and Vulkan's (`legalize`'s
/// seventh adjustment). Vulkan's is core in SPIR-V 1.5; an earlier module names its extension.
const memory_model_glsl450: u32 = 1;
const memory_model_vulkan: u32 = 3;
const vulkan_memory_model_core_version: u32 = 0x0001_0500;
const vulkan_memory_model_extension: []const u8 = "SPV_KHR_vulkan_memory_model";

pub const Op = enum(u16) {
    SourceContinued = 2,
    Source = 3,
    SourceExtension = 4,
    Name = 5,
    MemberName = 6,
    String = 7,
    Extension = 10,
    ExtInstImport = 11,
    MemoryModel = 14,
    EntryPoint = 15,
    ExecutionMode = 16,
    Capability = 17,
    TypeVoid = 19,
    TypeInt = 21,
    TypeFloat = 22,
    TypeVector = 23,
    TypeImage = 25,
    TypeSampler = 26,
    TypeSampledImage = 27,
    TypeArray = 28,
    TypeRuntimeArray = 29,
    TypeStruct = 30,
    TypePointer = 32,
    Constant = 43,
    Function = 54,
    FunctionParameter = 55,
    FunctionCall = 57,
    Variable = 59,
    Load = 61,
    Store = 62,
    CopyMemory = 63,
    AccessChain = 65,
    InBoundsAccessChain = 66,
    PtrAccessChain = 67,
    InBoundsPtrAccessChain = 70,
    Decorate = 71,
    MemberDecorate = 72,
    DecorationGroup = 73,
    GroupDecorate = 74,
    GroupMemberDecorate = 75,
    CopyObject = 83,
    Bitcast = 124,
    Select = 169,
    AtomicStore = 228,
    AtomicExchange = 229,
    AtomicXor = 242,
    Phi = 245,
    LoopMerge = 246,
    SelectionMerge = 247,
    BranchConditional = 250,
    Switch = 251,
    ModuleProcessed = 330,
    ExecutionModeId = 331,
    DecorateId = 332,
    TypeCooperativeMatrixKHR = 4456,
    CooperativeMatrixLoadKHR = 4457,
    CooperativeMatrixStoreKHR = 4458,
    CooperativeMatrixMulAddKHR = 4459,
    CooperativeMatrixLengthKHR = 4460,
    DecorateString = 5632,
    MemberDecorateString = 5633,
    _,
};

pub const Capability = enum(u32) {
    Shader = 1,
    Linkage = 5,
    Float16 = 9,
    GroupNonUniform = 61,
    GroupNonUniformVote = 62,
    GroupNonUniformArithmetic = 63,
    GroupNonUniformBallot = 64,
    GroupNonUniformShuffle = 65,
    GroupNonUniformShuffleRelative = 66,
    GroupNonUniformClustered = 67,
    GroupNonUniformQuad = 68,
    BFloat16TypeKHR = 5116,
    BFloat16CooperativeMatrixKHR = 5118,
    VulkanMemoryModel = 5345,
    VulkanMemoryModelDeviceScope = 5346,
    CooperativeMatrixKHR = 6022,
    _,

    /// Whether a native module may declare this capability: `Shader`, the subgroup family kompute's subgroup operations
    /// need (`findSubgroupCapabilities`), and what its cooperative matrices need (`legalize`'s sixth and seventh
    /// adjustments).
    pub fn isAllowed(capability: Capability) bool {
        const value: u32 = @backingInt(capability);
        const first_subgroup_value: u32 = @backingInt(Capability.GroupNonUniform);
        const last_subgroup_value: u32 = @backingInt(Capability.GroupNonUniformQuad);
        const is_subgroup_capability: bool = value >= first_subgroup_value and value <= last_subgroup_value;
        const is_matrix_capability: bool = switch (capability) {
            .CooperativeMatrixKHR,
            .Float16,
            .BFloat16TypeKHR,
            .BFloat16CooperativeMatrixKHR,
            .VulkanMemoryModel,
            .VulkanMemoryModelDeviceScope,
            => true,
            else => false,
        };
        return capability == .Shader or is_subgroup_capability or is_matrix_capability;
    }
};

pub const ExecutionModel = enum(u32) {
    Vertex = 0,
    Fragment = 4,
    GLCompute = 5,
    _,
};

pub const ExecutionMode = enum(u32) {
    OriginUpperLeft = 7,
    DepthReplacing = 12,
    LocalSize = 17,
    _,
};

pub const StorageClass = enum(u32) {
    UniformConstant = 0,
    Input = 1,
    Uniform = 2,
    Output = 3,
    Workgroup = 4,
    Private = 6,
    Function = 7,
    PushConstant = 9,
    StorageBuffer = 12,
    PhysicalStorageBuffer = 5349,
    _,
};

pub const Decoration = enum(u32) {
    Block = 2,
    BufferBlock = 3,
    ArrayStride = 6,
    BuiltIn = 11,
    Volatile = 21,
    Coherent = 23,
    NonWritable = 24,
    Location = 30,
    Index = 32,
    Binding = 33,
    DescriptorSet = 34,
    Offset = 35,
    _,
};

pub const BuiltIn = enum(u32) {
    Position = 0,
    PointSize = 1,
    FragCoord = 15,
    FrontFacing = 17,
    FragDepth = 22,
    NumWorkgroups = 24,
    WorkgroupId = 26,
    LocalInvocationId = 27,
    GlobalInvocationId = 28,
    LocalInvocationIndex = 29,
    SubgroupSize = 36,
    NumSubgroups = 38,
    SubgroupId = 40,
    SubgroupLocalInvocationId = 41,
    VertexIndex = 42,
    InstanceIndex = 43,
    _,

    /// Whether the built-in is one of a subgroup's - its size, the workgroup's count of them, its index, an
    /// invocation's index in it - which need the `GroupNonUniform` capability.
    fn isSubgroupBuiltIn(built_in: BuiltIn) bool {
        return switch (built_in) {
            .SubgroupSize, .NumSubgroups, .SubgroupId, .SubgroupLocalInvocationId => true,
            else => false,
        };
    }
};

/// The functions kompute's kernels call in place of SPIR-V atomics and barriers. `spv2wgsl` replaces each call with
/// WGSL's own atomic or barrier; Vulkan has no such step, so a module that still calls one cannot run natively.
const kompute_helper_names = [_][]const u8{ "zatomicAdd", "zatomicLoad", "zatomicStore", "zworkgroupBarrier" };

// ---- Reading ----

/// One instruction: where it starts in the words, its length, its opcode and its operands.
pub const Instruction = struct {
    start: usize,
    word_count: usize,
    op: Op,
    operands: []const u32,
};

/// Walks a module's instructions in order.
pub const InstructionReader = struct {
    words: []const u32,
    position: usize,

    pub fn init(words: []const u32) Error!InstructionReader {
        if (words.len < header_word_count or words[0] != magic_number) {
            return Error.NotSpirv;
        }
        return .{ .words = words, .position = header_word_count };
    }

    pub fn next(self: *InstructionReader) Error!?Instruction {
        if (self.position >= self.words.len) {
            return null;
        }
        const first_word: u32 = self.words[self.position];
        const word_count: usize = first_word >> 16;
        const opcode: u16 = @truncate(first_word);
        if (word_count == 0 or self.position + word_count > self.words.len) {
            return Error.Truncated;
        }
        const instruction: Instruction = .{
            .start = self.position,
            .word_count = word_count,
            .op = @fromBackingInt(@intCast(opcode)),
            .operands = self.words[self.position + 1 .. self.position + word_count],
        };
        self.position += word_count;
        return instruction;
    }
};

/// THE SUBGROUP INSTRUCTIONS AND THE CAPABILITIES THEY NEED. SPIR-V numbers its subgroup ("group non-uniform")
/// instructions 333 to 366. A module using any of them must declare `GroupNonUniform`, and one capability more by kind:
///
///     opcodes    instructions                                       the capability beside GroupNonUniform
///     333        Elect                                              -
///     334-336    All, Any, AllEqual                                 GroupNonUniformVote
///     337-344    Broadcast, BroadcastFirst, Ballot and its kin      GroupNonUniformBallot
///     345-346    Shuffle, ShuffleXor                                GroupNonUniformShuffle
///     347-348    ShuffleUp, ShuffleDown                             GroupNonUniformShuffleRelative
///     349-364    the reductions - sums, products, minima, maxima,   GroupNonUniformArithmetic, and
///                bitwise and logical                                GroupNonUniformClustered when clustered
///     365-366    QuadBroadcast, QuadSwap                            GroupNonUniformQuad
///
/// A reduction's words, its group operation the fourth after the head (Reduce 0, InclusiveScan 1, ExclusiveScan 2,
/// ClusteredReduce 3):
///
///     [ head | result type | result id | scope id | group operation | value (| cluster size) ]
const SubgroupInstructions = struct {
    const first_op: u16 = 333;
    const last_op: u16 = 366;
    const first_reduction_op: u16 = 349;
    const last_reduction_op: u16 = 364;
    const group_operation_word: usize = 4;
    const clustered_reduce: u32 = 3;

    /// The capability the instruction `op` needs beside `GroupNonUniform`, by the table above; none for Elect.
    fn capabilityBesideBase(op: u16) ?Capability {
        return switch (op) {
            334...336 => .GroupNonUniformVote,
            337...344 => .GroupNonUniformBallot,
            345...346 => .GroupNonUniformShuffle,
            347...348 => .GroupNonUniformShuffleRelative,
            first_reduction_op...last_reduction_op => .GroupNonUniformArithmetic,
            365...366 => .GroupNonUniformQuad,
            else => null,
        };
    }
};

/// A set of the eight subgroup capabilities, `GroupNonUniform` (61) to `GroupNonUniformQuad` (68), each present or not.
const SubgroupCapabilitySet = struct {
    const first_value: u32 = @backingInt(Capability.GroupNonUniform);
    const count: usize = 8;

    present: [count]bool = @splat(false),

    fn add(set: *SubgroupCapabilitySet, capability: Capability) void {
        const offset: u32 = @backingInt(capability) - first_value;
        set.present[offset] = true;
    }

    /// The capability `offset` places after `GroupNonUniform`.
    fn capabilityAt(offset: usize) Capability {
        const value: u32 = first_value + @as(u32, @intCast(offset));
        return @fromBackingInt(value);
    }
};

/// Every capability the subgroup instructions in `words` need (the table at `SubgroupInstructions`), added to
/// `needed`: `GroupNonUniform` with any of them, the capability of each one's kind, and `GroupNonUniformClustered`
/// with a clustered reduction.
fn findSubgroupCapabilities(words: []const u32, needed: *SubgroupCapabilitySet) Error!void {
    var reader: InstructionReader = try .init(words);
    while (try reader.next()) |instruction| {
        const op: u16 = @backingInt(instruction.op);
        const is_subgroup: bool = op >= SubgroupInstructions.first_op and op <= SubgroupInstructions.last_op;
        if (!is_subgroup) {
            continue;
        }
        needed.add(.GroupNonUniform);
        if (SubgroupInstructions.capabilityBesideBase(op)) |capability| {
            needed.add(capability);
        }
        const is_reduction: bool =
            op >= SubgroupInstructions.first_reduction_op and op <= SubgroupInstructions.last_reduction_op;
        const has_group_operation: bool = instruction.word_count > SubgroupInstructions.group_operation_word;
        if (is_reduction and has_group_operation) {
            const group_operation: u32 = words[instruction.start + SubgroupInstructions.group_operation_word];
            if (group_operation == SubgroupInstructions.clustered_reduce) {
                needed.add(.GroupNonUniformClustered);
            }
        }
    }
}

/// THE 16-BIT FLOATS A DEVICE's COOPERATIVE MATRICES TAKE as their factors' numbers (VK_KHR_cooperative_matrix's
/// shapes; bfloat16 with VK_KHR_shader_bfloat16): the type `legalize` gives the factors of a module's placeholders -
/// none, IEEE's half, or bfloat16. A kernel writes its factors' bits in one of them (kompute's cooperative matrices:
/// bfloat16), so a device is given its kernels only where it offers that one.
pub const MatrixHalves = enum { none, float16, bfloat16 };

/// What `legalize` needs to know of the device a module is legalized for.
pub const LegalizeOptions = struct {
    /// The factors' type of the device's cooperative matrices; `.none` refuses a module that holds any placeholder.
    matrix_halves: MatrixHalves = .none,
};

/// THE COOPERATIVE-MATRIX PLACEHOLDERS (kompute's cooperative matrices): f32 array types whose length says the matrix
/// they stand for, in a range no kernel's own arrays come near -
///
///     length = 0xC0_0000 + use x 0x1_0000 + rows x 0x100 + columns        (use: left 0, right 1, sums 2)
///
/// - this file's copy of `kompute.matrixPlaceholderLength`'s encoding, which the two keep equal (each file's test reads
/// the same three lengths).
const MatrixPlaceholders = struct {
    const length_base: u32 = 0xC0_0000;
    const use_place: u32 = 0x1_0000;
    const rows_place: u32 = 0x100;
    /// SPIR-V's `CooperativeMatrixUse`: the left factor ("A"), the right ("B"), the sums ("accumulator").
    const use_count: u32 = 3;
    const sums_use: u32 = 2;
    /// SPIR-V's `Subgroup` scope: a subgroup holds each matrix.
    const subgroup_scope: u32 = 3;
    /// `OpTypeFloat`'s encoding operand for bfloat16 (SPV_KHR_bfloat16's `BFloat16KHR`).
    const bfloat16_encoding: u32 = 0;
    const cooperative_matrix_extension: []const u8 = "SPV_KHR_cooperative_matrix";
    const bfloat16_extension: []const u8 = "SPV_KHR_bfloat16";

    /// A placeholder's matrix: its use, rows and columns.
    const Matrix = struct { use: u32, rows: u32, columns: u32 };

    /// The matrix an array of `length` f32 stands for, or null for an ordinary array.
    fn decode(length: u32) ?Matrix {
        if (length < length_base) {
            return null;
        }
        const offset: u32 = length - length_base;
        const use: u32 = offset / use_place;
        const within_use: u32 = offset % use_place;
        const rows: u32 = within_use / rows_place;
        const columns: u32 = within_use % rows_place;
        const is_matrix: bool = use < use_count and rows > 0 and columns > 0;
        if (!is_matrix) {
            return null;
        }
        return .{ .use = use, .rows = rows, .columns = columns };
    }
};

/// A literal string inside an instruction: its text (without the terminating zero) and the words it occupies.
const LiteralString = struct { text: []const u8, word_count: usize };

/// The literal string at the start of `operands`.
fn literalString(operands: []const u32) LiteralString {
    const bytes: []const u8 = sliceAsBytes(operands);
    const text_length: usize = indexOf(u8, bytes, &.{0}) orelse bytes.len;
    // The string and its zero, rounded up to whole words.
    const word_count: usize = (text_length + 1 + 3) / 4;
    return .{ .text = bytes[0..text_length], .word_count = @min(word_count, operands.len) };
}

fn instructionHead(op: Op, word_count: u32) u32 {
    return (word_count << 16) | @backingInt(op);
}

/// What the decorations say about one id.
pub const Decorations = struct {
    descriptor_set: ?u32 = null,
    binding: ?u32 = null,
    location: ?u32 = null,
    location_start: ?usize = null,
    index: ?u32 = null,
    builtin: ?BuiltIn = null,
    non_writable: bool = false,
    block: bool = false,
    /// The start of every `ArrayStride` decoration on this id (a pointer type's, for legalization).
    array_stride_start: ?usize = null,
};

/// An entry point as declared: its execution model, id, name, and the interface - every global it uses.
pub const EntryPoint = struct {
    execution_model: ExecutionModel,
    id: u32,
    name: []const u8,
    interface: []const u32,
    has_depth_replacing: bool,
};

/// One indexing pass over a module, kept for the questions `reflect`, `check` and `legalize` ask.
pub const Module = struct {
    words: []const u32,
    capabilities: ArrayList(Capability),
    entry_points: ArrayList(EntryPoint),
    names: AutoHashMapUnmanaged(u32, []const u8),
    decorations: AutoHashMapUnmanaged(u32, Decorations),
    /// Per struct type id: how many of its members carry an `Offset`.
    member_offsets: AutoHashMapUnmanaged(u32, u32),
    /// Per type id: the instruction that declares it.
    types: AutoHashMapUnmanaged(u32, Instruction),
    /// Per global variable id: its pointer type and storage class.
    variables: AutoHashMapUnmanaged(u32, Variable),
    /// Where the execution-mode section ends: a new execution mode goes here.
    execution_modes_end: usize,
    /// Where the annotation section ends: a new decoration goes here.
    annotations_end: usize,
    has_ptr_access_chain: bool,
    /// `OpSource` names the Zig source language (`legalize` declares it `Unknown`).
    declares_zig_source: bool,

    pub const Variable = struct { pointer_type: u32, storage_class: StorageClass };

    pub fn parse(gpa: Allocator, words: []const u32) Error!Module {
        var module: Module = .{
            .words = words,
            .capabilities = .empty,
            .entry_points = .empty,
            .names = .empty,
            .decorations = .empty,
            .member_offsets = .empty,
            .types = .empty,
            .variables = .empty,
            .execution_modes_end = header_word_count,
            .annotations_end = header_word_count,
            .has_ptr_access_chain = false,
            .declares_zig_source = false,
        };
        errdefer module.deinit(gpa);
        var reader: InstructionReader = try .init(words);
        // The first pass records the entry points' execution modes as a list of (entry id, mode) found, applied after.
        var depth_replacing_entries: ArrayList(u32) = .empty;
        defer depth_replacing_entries.deinit(gpa);
        while (try reader.next()) |instruction| {
            try module.index(gpa, instruction, &depth_replacing_entries);
        }
        for (module.entry_points.items) |*entry_point| {
            for (depth_replacing_entries.items) |entry_id| {
                if (entry_id == entry_point.id) {
                    entry_point.has_depth_replacing = true;
                }
            }
        }
        return module;
    }

    fn index(
        self: *Module,
        gpa: Allocator,
        instruction: Instruction,
        depth_replacing_entries: *ArrayList(u32),
    ) Error!void {
        const operands: []const u32 = instruction.operands;
        const instruction_end: usize = instruction.start + instruction.word_count;
        switch (instruction.op) {
            .Capability => {
                if (operands.len >= 1) {
                    try self.capabilities.append(gpa, @fromBackingInt(@intCast(operands[0])));
                }
                self.execution_modes_end = instruction_end;
                self.annotations_end = instruction_end;
            },
            .Extension, .ExtInstImport, .MemoryModel => {
                self.execution_modes_end = instruction_end;
                self.annotations_end = instruction_end;
            },
            .Source => {
                if (operands.len >= 1 and operands[0] == source_language_zig) {
                    self.declares_zig_source = true;
                }
                // A debug instruction: decorations go after it.
                self.annotations_end = instruction_end;
            },
            // The other debug instructions and annotations: a module's sections come in a fixed order, and
            // every decoration `legalize` adds must come after all of these.
            .SourceContinued,
            .SourceExtension,
            .MemberName,
            .String,
            .ModuleProcessed,
            .DecorationGroup,
            .GroupDecorate,
            .GroupMemberDecorate,
            .DecorateId,
            .DecorateString,
            .MemberDecorateString,
            => {
                self.annotations_end = instruction_end;
            },
            .EntryPoint => {
                if (operands.len >= 3) {
                    const name: LiteralString = literalString(operands[2..]);
                    try self.entry_points.append(gpa, .{
                        .execution_model = @fromBackingInt(@intCast(operands[0])),
                        .id = operands[1],
                        .name = name.text,
                        .interface = operands[2 + name.word_count ..],
                        .has_depth_replacing = false,
                    });
                }
                self.execution_modes_end = instruction_end;
                self.annotations_end = instruction_end;
            },
            .ExecutionMode, .ExecutionModeId => {
                const is_depth_replacing: bool = operands.len >= 2 and
                    operands[1] == @backingInt(ExecutionMode.DepthReplacing);
                if (is_depth_replacing) {
                    try depth_replacing_entries.append(gpa, operands[0]);
                }
                self.execution_modes_end = instruction_end;
                self.annotations_end = instruction_end;
            },
            .Name => {
                if (operands.len >= 2) {
                    try self.names.put(gpa, operands[0], literalString(operands[1..]).text);
                }
                self.annotations_end = instruction_end;
            },
            .Decorate => {
                if (operands.len >= 2) {
                    try self.decorate(gpa, operands, instruction.start);
                }
                self.annotations_end = instruction_end;
            },
            .MemberDecorate => {
                const is_offset: bool = operands.len >= 3 and operands[2] == @backingInt(Decoration.Offset);
                if (is_offset) {
                    const entry: AutoHashMapUnmanaged(u32, u32).GetOrPutResult = try self.member_offsets.getOrPutValue(
                        gpa,
                        operands[0],
                        0,
                    );
                    entry.value_ptr.* += 1;
                }
                self.annotations_end = instruction_end;
            },
            .TypeInt,
            .TypeFloat,
            .TypeVector,
            .TypeImage,
            .TypeSampler,
            .TypeSampledImage,
            .TypeArray,
            .TypeRuntimeArray,
            .TypeStruct,
            .TypePointer,
            => {
                if (operands.len >= 1) {
                    try self.types.put(gpa, operands[0], instruction);
                }
            },
            .Variable => {
                // Global variables only: a function's locals live in the Function storage class.
                const is_global: bool = operands.len >= 3 and operands[2] != @backingInt(StorageClass.Function);
                if (is_global) {
                    try self.variables.put(gpa, operands[1], .{
                        .pointer_type = operands[0],
                        .storage_class = @fromBackingInt(@intCast(operands[2])),
                    });
                }
            },
            // Either form gives a pointer type's `ArrayStride` its meaning.
            .PtrAccessChain, .InBoundsPtrAccessChain => {
                self.has_ptr_access_chain = true;
            },
            else => {},
        }
    }

    fn decorate(
        self: *Module,
        gpa: Allocator,
        operands: []const u32,
        start: usize,
    ) Error!void {
        const target: u32 = operands[0];
        const no_decorations: Decorations = .{};
        const entry: AutoHashMapUnmanaged(u32, Decorations).GetOrPutResult = try self.decorations.getOrPutValue(
            gpa,
            target,
            no_decorations,
        );
        const decorations: *Decorations = entry.value_ptr;
        const literal: ?u32 = if (operands.len >= 3) operands[2] else null;
        switch (@as(Decoration, @fromBackingInt(@intCast(operands[1])))) {
            .DescriptorSet => decorations.descriptor_set = literal,
            .Binding => decorations.binding = literal,
            .Location => {
                decorations.location = literal;
                decorations.location_start = start;
            },
            .Index => decorations.index = literal,
            .BuiltIn => decorations.builtin = if (literal) |value| @fromBackingInt(@intCast(value)) else null,
            .NonWritable => decorations.non_writable = true,
            .Block, .BufferBlock => decorations.block = true,
            .ArrayStride => decorations.array_stride_start = start,
            else => {},
        }
    }

    pub fn deinit(self: *Module, gpa: Allocator) void {
        self.capabilities.deinit(gpa);
        self.entry_points.deinit(gpa);
        self.names.deinit(gpa);
        self.decorations.deinit(gpa);
        self.member_offsets.deinit(gpa);
        self.types.deinit(gpa);
        self.variables.deinit(gpa);
    }

    fn decorationsOf(self: Module, id: u32) Decorations {
        return self.decorations.get(id) orelse .{};
    }

    fn hasCapability(self: Module, capability: Capability) bool {
        for (self.capabilities.items) |declared| {
            if (declared == capability) {
                return true;
            }
        }
        return false;
    }

    /// The type a pointer type points at, if `pointer_type` is one.
    fn pointee(self: Module, pointer_type: u32) ?u32 {
        const declaration: Instruction = self.types.get(pointer_type) orelse return null;
        if (declaration.op != .TypePointer or declaration.operands.len < 3) {
            return null;
        }
        return declaration.operands[2];
    }

    /// The type with its arrays peeled off: an array of samplers binds as samplers.
    fn elementType(self: Module, type_id: u32) u32 {
        var current: u32 = type_id;
        while (self.types.get(current)) |declaration| {
            const is_array: bool = declaration.op == .TypeArray or declaration.op == .TypeRuntimeArray;
            if (!is_array or declaration.operands.len < 2) {
                break;
            }
            current = declaration.operands[1];
        }
        return current;
    }
};

// ---- Reflection ----

/// What a global binds as, in the descriptor set it lives in.
pub const ResourceKind = enum { none, uniform_buffer, storage_buffer, sampler, sampled_image, storage_image };

/// A vertex input's components: their kind, width in bits, and count.
pub const Component = struct {
    kind: enum { float, signed, unsigned },
    bits: u32,
    count: u32,
};

/// One global an entry point uses.
pub const Global = struct {
    id: u32,
    name: []const u8,
    storage_class: StorageClass,
    resource: ResourceKind,
    descriptor_set: ?u32,
    binding: ?u32,
    location: ?u32,
    builtin: ?BuiltIn,
    non_writable: bool,
    /// For an input or output: its components (null for a built-in struct or an unknown type).
    component: ?Component,
};

/// An entry point and every global it uses. `globals` is owned; `deinit` frees it.
pub const Reflection = struct {
    execution_model: ExecutionModel,
    entry_id: u32,
    globals: []Global,

    pub fn deinit(self: Reflection, gpa: Allocator) void {
        gpa.free(self.globals);
    }
};

fn isBufferBlock(module: Module, type_id: u32) bool {
    // `Decorations.block` covers Block and BufferBlock alike; tell them apart by scanning the annotations.
    var reader: InstructionReader = InstructionReader.init(module.words) catch return false;
    while (reader.next() catch return false) |instruction| {
        const is_buffer_block_decoration: bool = instruction.op == .Decorate and instruction.operands.len >= 2 and
            instruction.operands[0] == type_id and instruction.operands[1] == @backingInt(Decoration.BufferBlock);
        if (is_buffer_block_decoration) {
            return true;
        }
    }
    return false;
}

fn resourceKind(module: Module, storage_class: StorageClass, type_id: u32) ResourceKind {
    switch (storage_class) {
        .Uniform => {
            // An old-style storage buffer is a Uniform struct decorated BufferBlock.
            const is_buffer_block: bool = module.decorationsOf(type_id).block and
                module.decorations.get(type_id) != null and isBufferBlock(module, type_id);
            return if (is_buffer_block) .storage_buffer else .uniform_buffer;
        },
        .StorageBuffer => return .storage_buffer,
        .UniformConstant => {
            const element: u32 = module.elementType(type_id);
            const declaration: Instruction = module.types.get(element) orelse return .none;
            switch (declaration.op) {
                .TypeSampler => return .sampler,
                .TypeImage => {
                    // Operand 6 of OpTypeImage: 1 = used with a sampler, 2 = used without (a storage image).
                    const sampled: u32 = if (declaration.operands.len > 6) declaration.operands[6] else 1;
                    return if (sampled == 2) .storage_image else .sampled_image;
                },
                .TypeSampledImage => return .sampled_image,
                else => return .none,
            }
        },
        else => return .none,
    }
}

fn componentOf(module: Module, type_id: u32) ?Component {
    const declaration: Instruction = module.types.get(type_id) orelse return null;
    switch (declaration.op) {
        .TypeFloat => return .{ .kind = .float, .bits = declaration.operands[1], .count = 1 },
        .TypeInt => {
            const signed: bool = declaration.operands.len > 2 and declaration.operands[2] == 1;
            return .{ .kind = if (signed) .signed else .unsigned, .bits = declaration.operands[1], .count = 1 };
        },
        .TypeVector => {
            const scalar: Component = componentOf(module, declaration.operands[1]) orelse return null;
            return .{ .kind = scalar.kind, .bits = scalar.bits, .count = declaration.operands[2] };
        },
        else => return null,
    }
}

fn describeGlobal(module: Module, global_id: u32, variable: Module.Variable) Global {
    const decorations: Decorations = module.decorationsOf(global_id);
    const pointee_type: ?u32 = module.pointee(variable.pointer_type);
    var resource: ResourceKind = .none;
    var component: ?Component = null;
    if (pointee_type) |type_id| {
        resource = resourceKind(module, variable.storage_class, type_id);
        const is_stage_variable: bool = variable.storage_class == .Input or variable.storage_class == .Output;
        if (is_stage_variable) {
            component = componentOf(module, type_id);
        }
    }
    return .{
        .id = global_id,
        .name = module.names.get(global_id) orelse "",
        .storage_class = variable.storage_class,
        .resource = resource,
        .descriptor_set = decorations.descriptor_set,
        .binding = decorations.binding,
        .location = decorations.location,
        .builtin = decorations.builtin,
        .non_writable = decorations.non_writable,
        .component = component,
    };
}

/// The bytes of a scalar type (an integer's or a float's width in bits, over 8) or of a vector of one (its count of
/// components times a component's bytes); refused for anything else.
fn scalarOrVectorBytes(module: Module, type_id: u32) Error!u32 {
    const declaration: Instruction = module.types.get(type_id) orelse return Error.PushConstantMemberUnsupported;
    switch (declaration.op) {
        // OpTypeInt and OpTypeFloat: the result id, then the width in bits.
        .TypeInt, .TypeFloat => {
            const width_bits: u32 = declaration.operands[1];
            return width_bits / 8;
        },
        // OpTypeVector: the result id, the component type, the component count.
        .TypeVector => {
            const component_bytes: u32 = try scalarOrVectorBytes(module, declaration.operands[1]);
            const component_count: u32 = declaration.operands[2];
            return component_bytes * component_count;
        },
        else => return Error.PushConstantMemberUnsupported,
    }
}

/// The bytes of the struct `struct_id`: as far as its furthest member reaches, each member at its `Offset`.
fn blockBytes(module: Module, struct_id: u32) Error!u32 {
    const declaration: Instruction = module.types.get(struct_id) orelse return Error.PushConstantMemberUnsupported;
    // OpTypeStruct's operands: the result id, then each member's type.
    const member_types: []const u32 = declaration.operands[1..];
    var block_end: u32 = 0;
    var reader: InstructionReader = try .init(module.words);
    while (try reader.next()) |instruction| {
        if (instruction.op != .MemberDecorate) {
            continue;
        }
        // OpMemberDecorate's operands: the struct, the member's index, the decoration, its value.
        const operands: []const u32 = instruction.operands;
        const is_offset_of_block: bool = operands.len >= 4 and operands[0] == struct_id and
            operands[2] == @backingInt(Decoration.Offset);
        if (!is_offset_of_block) {
            continue;
        }
        const member_index: u32 = operands[1];
        const member_offset: u32 = operands[3];
        const member_bytes: u32 = try scalarOrVectorBytes(module, member_types[member_index]);
        block_end = @max(block_end, member_offset + member_bytes);
    }
    return block_end;
}

/// THE BYTES OF A MODULE'S PUSH-CONSTANT BLOCK, or 0 when it has none. Push constants are a few values the host writes
/// into the command stream itself for each dispatch, with no buffer: a kernel declares them as one variable in the
/// PushConstant storage class, a struct decorated Block whose members carry their `Offset`s. The block reaches as far
/// as its furthest member:
///
///     struct { value: u32, other: u32 }    member 0 at offset 0, 4 bytes; member 1 at offset 4, 4 bytes -> 8 bytes
///
/// The host gives a pipeline whose module has such a block a layout with a push-constant range of this size. A module
/// holding several blocks - one entry point's each - gets the largest, which every one of them fits. A member is a
/// scalar (an integer or a float) or a vector of them; another kind is refused (`Error.PushConstantMemberUnsupported`).
pub fn pushConstantBytes(gpa: Allocator, words: []const u32) Error!u32 {
    var module: Module = try .parse(gpa, words);
    defer module.deinit(gpa);
    var largest_block: u32 = 0;
    var variable_iterator: AutoHashMapUnmanaged(u32, Module.Variable).Iterator = module.variables.iterator();
    while (variable_iterator.next()) |entry| {
        if (entry.value_ptr.storage_class != .PushConstant) {
            continue;
        }
        const block_type: ?u32 = module.pointee(entry.value_ptr.pointer_type);
        const struct_id: u32 = block_type orelse return Error.PushConstantMemberUnsupported;
        const block_bytes: u32 = try blockBytes(module, struct_id);
        largest_block = @max(largest_block, block_bytes);
    }
    return largest_block;
}

/// The interface of the entry point named `entry_name`: what the host needs to lay out descriptor sets and vertex
/// inputs for it.
// lint:off dead-code: SPIR-V entry-point reflection API
pub fn reflect(
    gpa: Allocator,
    words: []const u32,
    entry_name: []const u8,
) Error!Reflection {
    var module: Module = try .parse(gpa, words);
    defer module.deinit(gpa);
    for (module.entry_points.items) |entry_point| {
        if (eql(u8, entry_point.name, entry_name)) {
            const globals: []Global = try gpa.alloc(Global, entry_point.interface.len);
            var global_count: usize = 0;
            for (entry_point.interface) |global_id| {
                const variable: Module.Variable = module.variables.get(global_id) orelse continue;
                globals[global_count] = describeGlobal(module, global_id, variable);
                global_count += 1;
            }
            return .{
                .execution_model = entry_point.execution_model,
                .entry_id = entry_point.id,
                .globals = try gpa.realloc(globals, global_count),
            };
        }
    }
    return Error.NoSuchEntryPoint;
}

// ---- Checking ----

pub const ViolationKind = enum {
    /// A capability other than `Shader` (Linkage included).
    capability_not_allowed,
    /// A uniform, storage buffer, sampler or image without both `DescriptorSet` and `Binding`.
    resource_without_binding,
    /// A graphics input or output with neither `Location` nor `BuiltIn`.
    stage_variable_without_location,
    /// A `Block` struct with a member that has no `Offset`.
    block_member_without_offset,
    /// A function parameter that is a pointer into storage memory (needs the VariablePointers capability).
    storage_pointer_parameter,
    /// A call to a kompute stand-in for an atomic or a barrier.
    kompute_helper,
    /// A conditional branch with no merge instruction before it that is not a loop's break or continue.
    branch_without_merge,
    /// A fragment shader writes `FragDepth` without `DepthReplacing` (legalize closes it).
    depth_written_without_depth_replacing,
    /// A vertex-stage storage buffer without `NonWritable` (legalize closes it when the buffer is never written).
    vertex_storage_without_non_writable,
    /// `OpSource` declares the Zig source language, which validators from before 2024 reject (legalize declares
    /// `Unknown`).
    zig_source_language,
    /// A struct holding a runtime array without `Block` (legalize refuses the module).
    runtime_array_outside_block,
};

/// One rule a module breaks, and the id it breaks it on (0 when the rule is about the module as a whole).
pub const Violation = struct {
    kind: ViolationKind,
    id: u32,
};

fn pointerClass(module: Module, type_id: u32) ?StorageClass {
    const declaration: Instruction = module.types.get(type_id) orelse return null;
    if (declaration.op != .TypePointer or declaration.operands.len < 2) {
        return null;
    }
    return @fromBackingInt(@intCast(declaration.operands[1]));
}

fn writesFragDepth(module: Module, entry_point: EntryPoint) bool {
    for (entry_point.interface) |global_id| {
        const variable: Module.Variable = module.variables.get(global_id) orelse continue;
        const is_frag_depth: bool = variable.storage_class == .Output and
            module.decorationsOf(global_id).builtin == .FragDepth;
        if (is_frag_depth) {
            return true;
        }
    }
    return false;
}

fn isUndecoratedStorage(module: Module, global_id: u32) bool {
    const variable: Module.Variable = module.variables.get(global_id) orelse return false;
    return variable.storage_class == .StorageBuffer and !module.decorationsOf(global_id).non_writable;
}

fn checkVariable(
    gpa: Allocator,
    module: Module,
    variable_id: u32,
    variable: Module.Variable,
    violations: *ArrayList(Violation),
) Error!void {
    const decorations: Decorations = module.decorationsOf(variable_id);
    switch (variable.storage_class) {
        .UniformConstant, .Uniform, .StorageBuffer => {
            if (decorations.descriptor_set == null or decorations.binding == null) {
                try violations.append(gpa, .{ .kind = .resource_without_binding, .id = variable_id });
            }
        },
        .Input, .Output => {
            // Compute entries have built-in inputs only; a graphics stage variable needs a location or a built-in.
            const pointee_type: ?u32 = module.pointee(variable.pointer_type);
            const has_member_builtins: bool = if (pointee_type) |type_id| module.member_offsets.get(type_id) == null and
                module.decorationsOf(type_id).builtin != null else false;
            const is_placed: bool = decorations.location != null or decorations.builtin != null or has_member_builtins;
            if (!is_placed) {
                try violations.append(gpa, .{ .kind = .stage_variable_without_location, .id = variable_id });
            }
        },
        else => {},
    }
}

fn checkBlockOffsets(
    gpa: Allocator,
    module: Module,
    struct_id: u32,
    violations: *ArrayList(Violation),
) Error!void {
    const declaration: Instruction = module.types.get(struct_id) orelse return;
    if (declaration.op != .TypeStruct) {
        return;
    }
    const member_count: usize = declaration.operands.len - 1;
    const offset_count: u32 = module.member_offsets.get(struct_id) orelse 0;
    if (offset_count < member_count) {
        try violations.append(gpa, .{ .kind = .block_member_without_offset, .id = struct_id });
    }
}

/// Inside functions: storage pointers passed as parameters, and conditional branches without a merge. A merge-less
/// `OpBranchConditional` is structured when it leaves a loop - one of its targets is a loop's merge block or continue
/// target, declared by an `OpLoopMerge` earlier in the function (a loop header precedes its body).
fn checkFunctions(
    gpa: Allocator,
    module: Module,
    violations: *ArrayList(Violation),
) Error!void {
    var loop_exits: AutoHashMapUnmanaged(u32, void) = .empty;
    defer loop_exits.deinit(gpa);
    var previous_op: Op = .Name;
    var reader: InstructionReader = try .init(module.words);
    while (try reader.next()) |instruction| {
        const operands: []const u32 = instruction.operands;
        switch (instruction.op) {
            .Function => loop_exits.clearRetainingCapacity(),
            .FunctionParameter => {
                const pointee_class: ?StorageClass = pointerClass(module, operands[0]);
                const is_storage_pointer: bool = pointee_class != null and
                    (pointee_class.? == .StorageBuffer or pointee_class.? == .Uniform or pointee_class.? == .Workgroup);
                if (is_storage_pointer) {
                    try violations.append(gpa, .{ .kind = .storage_pointer_parameter, .id = operands[1] });
                }
            },
            .LoopMerge => {
                try loop_exits.put(gpa, operands[0], {});
                try loop_exits.put(gpa, operands[1], {});
            },
            .BranchConditional => {
                const has_merge: bool = previous_op == .SelectionMerge or previous_op == .LoopMerge;
                const leaves_loop: bool = loop_exits.contains(operands[1]) or loop_exits.contains(operands[2]);
                if (!has_merge and !leaves_loop) {
                    try violations.append(gpa, .{ .kind = .branch_without_merge, .id = operands[0] });
                }
            },
            .Switch => {
                if (previous_op != .SelectionMerge) {
                    try violations.append(gpa, .{ .kind = .branch_without_merge, .id = operands[0] });
                }
            },
            else => {},
        }
        previous_op = instruction.op;
    }
}

/// What a module does with its global variables' memory, seen through every pointer derived from them (access
/// chains, copies). WRITTEN: a store, a memory copy or an atomic modifies it. ESCAPED: a pointer to it is passed to a
/// function, whose body this analysis does not follow - so whether it is written is unknown.
const StorageUses = struct {
    written: AutoHashMapUnmanaged(u32, void) = .empty,
    escaped: AutoHashMapUnmanaged(u32, void) = .empty,

    fn deinit(uses: *StorageUses, gpa: Allocator) void {
        uses.written.deinit(gpa);
        uses.escaped.deinit(gpa);
    }

    /// Never written and never escaped: provably read-only, so `NonWritable` may be declared.
    fn isProvablyReadOnly(uses: StorageUses, variable_id: u32) bool {
        return !uses.written.contains(variable_id) and !uses.escaped.contains(variable_id);
    }
};

fn storageUses(gpa: Allocator, module: Module) Error!StorageUses {
    // Each derived pointer's root variable, by result id.
    var roots: AutoHashMapUnmanaged(u32, u32) = .empty;
    defer roots.deinit(gpa);
    var uses: StorageUses = .{};
    errdefer uses.deinit(gpa);
    var reader: InstructionReader = try .init(module.words);
    while (try reader.next()) |instruction| {
        const operands: []const u32 = instruction.operands;
        const opcode: u16 = @backingInt(instruction.op);
        switch (instruction.op) {
            .AccessChain, .InBoundsAccessChain, .PtrAccessChain, .CopyObject => {
                if (operands.len >= 3) {
                    const base: u32 = operands[2];
                    try roots.put(gpa, operands[1], roots.get(base) orelse base);
                }
            },
            .Store, .CopyMemory, .AtomicStore => {
                if (operands.len >= 1) {
                    try uses.written.put(gpa, roots.get(operands[0]) orelse operands[0], {});
                }
            },
            .FunctionCall => {
                // Result type, result id, the function, then the arguments.
                if (operands.len > 3) {
                    for (operands[3..]) |argument| {
                        try uses.escaped.put(gpa, roots.get(argument) orelse argument, {});
                    }
                }
            },
            else => {
                // OpAtomicExchange .. OpAtomicXor: result type, result id, then the pointer they modify.
                const is_atomic_write: bool = opcode >= @backingInt(Op.AtomicExchange) and
                    opcode <= @backingInt(Op.AtomicXor);
                if (is_atomic_write and operands.len >= 3) {
                    try uses.written.put(gpa, roots.get(operands[2]) orelse operands[2], {});
                }
            },
        }
    }
    return uses;
}

/// The first struct type that holds a runtime-sized array without the `Block` decoration, or null. Vulkan allows a
/// runtime array only as the last member of a `Block` struct, and rejects any other struct holding one, used or not
/// (VUID-StandaloneSpirv-OpTypeRuntimeArray-04680). (`BufferBlock`, the spelling before SPIR-V 1.3, is not emitted by
/// the compiler.)
fn structWithRuntimeArrayOutsideBlock(module: Module) ?u32 {
    var type_iterator: AutoHashMapUnmanaged(u32, Instruction).Iterator = module.types.iterator();
    while (type_iterator.next()) |entry| {
        const struct_id: u32 = entry.key_ptr.*;
        const declaration: Instruction = entry.value_ptr.*;
        if (declaration.op != .TypeStruct or module.decorationsOf(struct_id).block) {
            continue;
        }
        const member_types: []const u32 = declaration.operands[1..];
        for (member_types) |member_type| {
            const member: Instruction = module.types.get(member_type) orelse continue;
            if (member.op == .TypeRuntimeArray) {
                return struct_id;
            }
        }
    }
    return null;
}

/// The gaps `legalize` closes, reported so a raw module's check says what loading it will change.
fn checkGaps(
    gpa: Allocator,
    module: Module,
    violations: *ArrayList(Violation),
) Error!void {
    var uses: StorageUses = try storageUses(gpa, module);
    defer uses.deinit(gpa);
    if (module.declares_zig_source) {
        try violations.append(gpa, .{ .kind = .zig_source_language, .id = 0 });
    }
    if (structWithRuntimeArrayOutsideBlock(module)) |struct_id| {
        try violations.append(gpa, .{ .kind = .runtime_array_outside_block, .id = struct_id });
    }
    for (module.entry_points.items) |entry_point| {
        if (entry_point.execution_model == .Fragment and !entry_point.has_depth_replacing) {
            if (writesFragDepth(module, entry_point)) {
                try violations.append(gpa, .{ .kind = .depth_written_without_depth_replacing, .id = entry_point.id });
            }
        }
        if (entry_point.execution_model == .Vertex) {
            for (entry_point.interface) |global_id| {
                // Only what `legalize` closes: undecorated, and provably read-only (a written buffer it refuses; an
                // escaped one it leaves to the device's vertex-stores feature).
                if (isUndecoratedStorage(module, global_id) and uses.isProvablyReadOnly(global_id)) {
                    try violations.append(gpa, .{ .kind = .vertex_storage_without_non_writable, .id = global_id });
                }
            }
        }
    }
}

/// Every rule zimr knows that `words` breaks - the native twin of spv2wgsl's build-time refusals, run without a GPU.
/// An empty list is a pass. A module straight from the compiler may still show the gaps `legalize` closes; the gate
/// checks `legalize`'s output.
pub fn check(gpa: Allocator, words: []const u32) Error![]Violation {
    var module: Module = try .parse(gpa, words);
    defer module.deinit(gpa);
    var violations: ArrayList(Violation) = .empty;
    errdefer violations.deinit(gpa);

    for (module.capabilities.items) |capability| {
        if (!capability.isAllowed()) {
            try violations.append(gpa, .{ .kind = .capability_not_allowed, .id = @backingInt(capability) });
        }
    }
    var variable_iterator: AutoHashMapUnmanaged(u32, Module.Variable).Iterator = module.variables.iterator();
    while (variable_iterator.next()) |entry| {
        try checkVariable(gpa, module, entry.key_ptr.*, entry.value_ptr.*, &violations);
    }
    var decoration_iterator: AutoHashMapUnmanaged(u32, Decorations).Iterator = module.decorations.iterator();
    while (decoration_iterator.next()) |entry| {
        if (entry.value_ptr.block) {
            try checkBlockOffsets(gpa, module, entry.key_ptr.*, &violations);
        }
    }
    var name_iterator: AutoHashMapUnmanaged(u32, []const u8).Iterator = module.names.iterator();
    while (name_iterator.next()) |entry| {
        for (kompute_helper_names) |helper_name| {
            if (indexOf(u8, entry.value_ptr.*, helper_name) != null) {
                try violations.append(gpa, .{ .kind = .kompute_helper, .id = entry.key_ptr.* });
            }
        }
    }
    try checkFunctions(gpa, module, &violations);
    try checkGaps(gpa, module, &violations);
    return violations.toOwnedSlice(gpa);
}

// ---- Legalizing ----

/// WHAT THE SIXTH ADJUSTMENT WRITES (`planMatrixRewrite`): the words declaring the half type and the matrices'
/// constants, placed just before the first placeholder; each placeholder's `OpTypeCooperativeMatrixKHR`, under the
/// placeholder's own id; and the module's id bound once the new ids are taken. Empty for a module with no placeholder.
const MatrixRewrite = struct {
    const replacement_word_count: u32 = 7;

    prelude: ArrayList(u32) = .empty,
    replacements: AutoHashMapUnmanaged(u32, [replacement_word_count]u32) = .empty,
    first_placeholder_start: usize = 0,
    bound: u32,

    fn hasPlaceholders(rewrite: *const MatrixRewrite) bool {
        return rewrite.replacements.count() > 0;
    }

    fn deinit(rewrite: *MatrixRewrite, gpa: Allocator) void {
        rewrite.prelude.deinit(gpa);
        rewrite.replacements.deinit(gpa);
    }
};

/// The constants a matrix rewrite declares, one per value, each with a new id - in the order first asked for.
const MatrixConstants = struct {
    values: ArrayList(u32) = .empty,
    ids: ArrayList(u32) = .empty,

    /// The id of the constant `value`, declared now if no earlier call asked for it.
    fn idOf(
        constants: *MatrixConstants,
        gpa: Allocator,
        value: u32,
        next_id: *u32,
    ) Error!u32 {
        for (constants.values.items, constants.ids.items) |known_value, known_id| {
            if (known_value == value) {
                return known_id;
            }
        }
        const id: u32 = next_id.*;
        next_id.* += 1;
        try constants.values.append(gpa, value);
        try constants.ids.append(gpa, id);
        return id;
    }

    fn deinit(constants: *MatrixConstants, gpa: Allocator) void {
        constants.values.deinit(gpa);
        constants.ids.deinit(gpa);
    }
};

/// The types and constants a module's placeholders are made of, as it declares them, and the placeholders themselves
/// (`findMatrixPlaceholders`).
const MatrixIngredients = struct {
    uint32_type: ?u32 = null,
    float32_type: ?u32 = null,
    /// A plain IEEE half, if the module declares one: a module may not declare the same type twice.
    float16_type: ?u32 = null,
    placeholders: AutoHashMapUnmanaged(u32, MatrixPlaceholders.Matrix) = .empty,
    first_placeholder_start: usize = 0,

    fn deinit(ingredients: *MatrixIngredients, gpa: Allocator) void {
        ingredients.placeholders.deinit(gpa);
    }
};

/// Every placeholder of `words` - an array of the f32 type whose length is a 32-bit unsigned constant that
/// `MatrixPlaceholders.decode` reads - and the types they are made of; none in a module that holds no
/// cooperative-matrix instruction, whose arrays are what they say they are, whatever their lengths.
fn findMatrixPlaceholders(gpa: Allocator, words: []const u32) Error!MatrixIngredients {
    var ingredients: MatrixIngredients = .{};
    errdefer ingredients.deinit(gpa);
    var uint32_constants: AutoHashMapUnmanaged(u32, u32) = .empty;
    defer uint32_constants.deinit(gpa);
    var holds_matrix_instructions: bool = false;
    var reader: InstructionReader = try .init(words);
    while (try reader.next()) |instruction| {
        const operands: []const u32 = instruction.operands;
        switch (instruction.op) {
            .CooperativeMatrixLoadKHR,
            .CooperativeMatrixStoreKHR,
            .CooperativeMatrixMulAddKHR,
            .CooperativeMatrixLengthKHR,
            => holds_matrix_instructions = true,
            .TypeInt => {
                const is_uint32: bool = operands.len == 3 and operands[1] == 32 and operands[2] == 0;
                if (is_uint32) {
                    ingredients.uint32_type = operands[0];
                }
            },
            .TypeFloat => {
                // A float with an encoding operand is not IEEE's: only the plain 32 and 16 are these.
                const is_plain: bool = operands.len == 2;
                if (is_plain and operands[1] == 32) {
                    ingredients.float32_type = operands[0];
                }
                if (is_plain and operands[1] == 16) {
                    ingredients.float16_type = operands[0];
                }
            },
            .Constant => {
                const uint32_type: u32 = ingredients.uint32_type orelse continue;
                if (operands.len == 3 and operands[0] == uint32_type) {
                    try uint32_constants.put(gpa, operands[1], operands[2]);
                }
            },
            .TypeArray => {
                const float32_type: u32 = ingredients.float32_type orelse continue;
                if (operands.len != 3 or operands[1] != float32_type) {
                    continue;
                }
                const length: u32 = uint32_constants.get(operands[2]) orelse continue;
                const matrix: MatrixPlaceholders.Matrix = MatrixPlaceholders.decode(length) orelse continue;
                if (ingredients.placeholders.count() == 0) {
                    ingredients.first_placeholder_start = instruction.start;
                }
                try ingredients.placeholders.put(gpa, operands[0], matrix);
            },
            else => {},
        }
    }
    if (!holds_matrix_instructions) {
        ingredients.placeholders.clearRetainingCapacity();
    }
    return ingredients;
}

/// THE SIXTH ADJUSTMENT, PLANNED: what replaces each placeholder of `words` (`findMatrixPlaceholders`) - its factors'
/// numbers in `halves`, the module's own IEEE half where it declares one, else a new type; its sums' in f32; its scope,
/// rows, columns and use as new constants. Refused when the module holds a placeholder and `halves` is `.none`.
fn planMatrixRewrite(
    gpa: Allocator,
    words: []const u32,
    halves: MatrixHalves,
) Error!MatrixRewrite {
    var rewrite: MatrixRewrite = .{ .bound = words[3] };
    errdefer rewrite.deinit(gpa);
    var ingredients: MatrixIngredients = try findMatrixPlaceholders(gpa, words);
    defer ingredients.deinit(gpa);
    if (ingredients.placeholders.count() == 0) {
        return rewrite;
    }
    if (halves == .none) {
        return Error.CooperativeMatrixUnoffered;
    }
    rewrite.first_placeholder_start = ingredients.first_placeholder_start;
    const uint32_type: u32 = ingredients.uint32_type.?;
    const float32_type: u32 = ingredients.float32_type.?;
    var next_id: u32 = rewrite.bound;
    // The factors' type: the module's own IEEE half where it has one; else a new one, bfloat16's with its encoding.
    const reuses_half: bool = halves == .float16 and ingredients.float16_type != null;
    const half_type: u32 = if (reuses_half) ingredients.float16_type.? else next_id;
    if (!reuses_half) {
        next_id += 1;
        const half_width: u32 = 16;
        switch (halves) {
            .float16 => {
                const declaration = [3]u32{ instructionHead(.TypeFloat, 3), half_type, half_width };
                try rewrite.prelude.appendSlice(gpa, &declaration);
            },
            .bfloat16 => {
                const encoding: u32 = MatrixPlaceholders.bfloat16_encoding;
                const declaration = [4]u32{ instructionHead(.TypeFloat, 4), half_type, half_width, encoding };
                try rewrite.prelude.appendSlice(gpa, &declaration);
            },
            .none => unreachable,
        }
    }
    // Each placeholder's matrix type, its constants declared as it asks for them.
    var constants: MatrixConstants = .{};
    defer constants.deinit(gpa);
    var placeholder_iterator: AutoHashMapUnmanaged(u32, MatrixPlaceholders.Matrix).Iterator =
        ingredients.placeholders.iterator();
    while (placeholder_iterator.next()) |entry| {
        const matrix: MatrixPlaceholders.Matrix = entry.value_ptr.*;
        const is_sums: bool = matrix.use == MatrixPlaceholders.sums_use;
        const component_type: u32 = if (is_sums) float32_type else half_type;
        const scope_id: u32 = try constants.idOf(gpa, MatrixPlaceholders.subgroup_scope, &next_id);
        const rows_id: u32 = try constants.idOf(gpa, matrix.rows, &next_id);
        const columns_id: u32 = try constants.idOf(gpa, matrix.columns, &next_id);
        const use_id: u32 = try constants.idOf(gpa, matrix.use, &next_id);
        const replacement: [MatrixRewrite.replacement_word_count]u32 = .{
            instructionHead(.TypeCooperativeMatrixKHR, MatrixRewrite.replacement_word_count),
            entry.key_ptr.*,
            component_type,
            scope_id,
            rows_id,
            columns_id,
            use_id,
        };
        try rewrite.replacements.put(gpa, entry.key_ptr.*, replacement);
    }
    for (constants.values.items, constants.ids.items) |value, id| {
        const declaration = [4]u32{ instructionHead(.Constant, 4), uint32_type, id, value };
        try rewrite.prelude.appendSlice(gpa, &declaration);
    }
    rewrite.bound = next_id;
    return rewrite;
}

/// Whether a variable of `module` is decorated as a subgroup built-in (`BuiltIn.isSubgroupBuiltIn`).
fn usesSubgroupBuiltIn(module: Module) bool {
    var decoration_iterator: AutoHashMapUnmanaged(u32, Decorations).Iterator = module.decorations.iterator();
    while (decoration_iterator.next()) |entry| {
        const built_in: BuiltIn = entry.value_ptr.builtin orelse continue;
        if (built_in.isSubgroupBuiltIn()) {
            return true;
        }
    }
    return false;
}

/// `OpExtension` naming `name`, its string packed as SPIR-V packs one: its bytes, a zero, zeros to the word's end.
fn appendExtension(gpa: Allocator, out: *ArrayList(u32), name: []const u8) Error!void {
    const string_word_count: usize = (name.len + 1 + 3) / 4;
    const word_count: u32 = @intCast(1 + string_word_count);
    try out.append(gpa, instructionHead(.Extension, word_count));
    const string_start: usize = out.items.len;
    try out.appendNTimes(gpa, 0, string_word_count);
    const string_bytes: []u8 = sliceAsBytes(out.items[string_start..]);
    @memcpy(string_bytes[0..name.len], name);
}

/// THE MEMORY OPERANDS' BITS this file reads and sets (SPIR-V's `MemoryAccess`): those that bring an operand of their
/// own after the mask - an alignment, a scope each - and the one that makes an access non-private under the Vulkan
/// memory model (`legalize`'s seventh adjustment).
const MemoryAccess = struct {
    const aligned: u32 = 0x2;
    const make_pointer_available: u32 = 0x8;
    const make_pointer_visible: u32 = 0x10;
    const non_private_pointer: u32 = 0x20;

    /// How many words a mask of `mask` takes with the operands its bits bring.
    fn wordsOf(mask: u32) usize {
        var words: usize = 1;
        for ([_]u32{ aligned, make_pointer_available, make_pointer_visible }) |bit_with_operand| {
            words += @intFromBool(mask & bit_with_operand != 0);
        }
        return words;
    }
};

/// WHERE A MEMORY ACCESS's OPERANDS ARE (`VulkanMemoryModelPlan.appendAdjusted`): its pointer operands' places, where
/// its first mask goes, and how many masks it may hold - two for `OpCopyMemory` (the target's, then the source's).
const AccessOperands = struct {
    pointers: []const usize,
    mask_at: usize,
    most_masks: usize = 1,
};

/// THE SEVENTH ADJUSTMENT, PLANNED (`legalize`, for a module with cooperative matrices): the pointers into workgroup
/// memory - every id whose type is a pointer of that storage class: a variable, an access chain into one, a function's
/// parameter or result, a copy, a choice between two, a bitcast - whose loads and stores become non-private.
const VulkanMemoryModelPlan = struct {
    /// The module's words, which each instruction is copied from.
    words: []const u32,
    workgroup_pointers: AutoHashMapUnmanaged(u32, void) = .empty,

    fn deinit(plan: *VulkanMemoryModelPlan, gpa: Allocator) void {
        plan.workgroup_pointers.deinit(gpa);
    }

    /// `instruction` written into `out` as the Vulkan memory model needs it, and true; false, nothing written, for one
    /// it leaves as it is. `OpMemoryModel` names Vulkan's; a load or a store through a workgroup pointer - a
    /// cooperative matrix's too - gains `NonPrivatePointer`, in each mask it has or in a mask of its own after its last
    /// operand.
    fn appendAdjusted(
        plan: *const VulkanMemoryModelPlan,
        gpa: Allocator,
        out: *ArrayList(u32),
        instruction: Instruction,
    ) Error!bool {
        const access: AccessOperands = switch (instruction.op) {
            .MemoryModel => {
                const memory_model_word: usize = out.items.len + 2;
                try out.appendSlice(gpa, plan.wordsOf(instruction));
                out.items[memory_model_word] = memory_model_vulkan;
                return true;
            },
            .Load => .{ .pointers = &.{2}, .mask_at = 3 },
            .Store => .{ .pointers = &.{0}, .mask_at = 2 },
            .CopyMemory => .{ .pointers = &.{ 0, 1 }, .mask_at = 2, .most_masks = 2 },
            // The pointer, the layout, the stride, then the memory operand.
            .CooperativeMatrixLoadKHR => .{ .pointers = &.{2}, .mask_at = 5 },
            .CooperativeMatrixStoreKHR => .{ .pointers = &.{0}, .mask_at = 4 },
            else => return false,
        };
        const operands: []const u32 = instruction.operands;
        var reaches_workgroup: bool = false;
        for (access.pointers) |pointer_at| {
            const is_workgroup: bool =
                pointer_at < operands.len and plan.workgroup_pointers.contains(operands[pointer_at]);
            reaches_workgroup = reaches_workgroup or is_workgroup;
        }
        if (!reaches_workgroup) {
            return false;
        }
        if (operands.len < access.mask_at) {
            return Error.MatrixAccessWithoutStride;
        }
        const start: usize = out.items.len;
        try out.appendSlice(gpa, plan.wordsOf(instruction));
        const has_mask: bool = operands.len > access.mask_at;
        if (!has_mask) {
            // A mask of its own after the last operand: the instruction one word longer.
            try out.append(gpa, MemoryAccess.non_private_pointer);
            out.items[start] = instructionHead(instruction.op, @intCast(instruction.word_count + 1));
            return true;
        }
        var mask_at: usize = access.mask_at;
        for (0..access.most_masks) |_| {
            if (mask_at >= operands.len) {
                break;
            }
            const mask: u32 = operands[mask_at];
            out.items[start + 1 + mask_at] = mask | MemoryAccess.non_private_pointer;
            mask_at += MemoryAccess.wordsOf(mask);
        }
        return true;
    }

    /// The words of `instruction`, an instruction of the plan's module: its head and its operands, as they stand.
    fn wordsOf(plan: *const VulkanMemoryModelPlan, instruction: Instruction) []const u32 {
        return plan.words[instruction.start..][0..instruction.word_count];
    }
};

/// The seventh adjustment's plan for `module` (`VulkanMemoryModelPlan`) - or its refusal, by name: a `Coherent` or
/// `Volatile` decoration, or a memory model neither GLSL450's nor Vulkan's (`Error.MemoryModelUnsupported`).
fn planVulkanMemoryModel(gpa: Allocator, module: Module) Error!VulkanMemoryModelPlan {
    var plan: VulkanMemoryModelPlan = .{ .words = module.words };
    errdefer plan.deinit(gpa);
    var reader: InstructionReader = try .init(module.words);
    while (try reader.next()) |instruction| {
        const operands: []const u32 = instruction.operands;
        switch (instruction.op) {
            .MemoryModel => {
                const model: u32 = if (operands.len >= 2) operands[1] else 0;
                const is_known_model: bool = model == memory_model_glsl450 or model == memory_model_vulkan;
                if (!is_known_model) {
                    return Error.MemoryModelUnsupported;
                }
            },
            .Decorate, .MemberDecorate => {
                const decoration_at: usize = if (instruction.op == .Decorate) 1 else 2;
                if (operands.len <= decoration_at) {
                    continue;
                }
                const decoration: Decoration = @fromBackingInt(operands[decoration_at]);
                const is_forbidden: bool = decoration == .Coherent or decoration == .Volatile;
                if (is_forbidden) {
                    return Error.MemoryModelUnsupported;
                }
            },
            // Every instruction that may make a pointer: its result type, then its result.
            .Variable,
            .AccessChain,
            .InBoundsAccessChain,
            .PtrAccessChain,
            .InBoundsPtrAccessChain,
            .FunctionParameter,
            .FunctionCall,
            .CopyObject,
            .Phi,
            .Select,
            .Bitcast,
            .Load,
            => {
                if (operands.len < 2) {
                    continue;
                }
                const result_type: Instruction = module.types.get(operands[0]) orelse continue;
                const workgroup_class: u32 = @backingInt(StorageClass.Workgroup);
                const is_workgroup_pointer: bool = result_type.op == .TypePointer and
                    result_type.operands.len >= 2 and result_type.operands[1] == workgroup_class;
                if (is_workgroup_pointer) {
                    try plan.workgroup_pointers.put(gpa, operands[1], {});
                }
            },
            else => {},
        }
    }
    return plan;
}

/// A copy of `words` that Vulkan accepts: `DepthReplacing` declared where `FragDepth` is written, vertex-stage
/// storage buffers decorated `NonWritable`, pointer-type `ArrayStride`s dropped when nothing uses them, the Zig
/// source language declared `Unknown`, the subgroup capabilities declared, the cooperative-matrix placeholders made the
/// matrices of the device `options` describes, under the Vulkan memory model - and `Linkage`, a struct holding a
/// runtime array without `Block`, a placeholder for a device without cooperative matrices, or one beside a `Coherent`
/// or `Volatile` decoration, refused. The copy is owned (free it with `gpa.free`) and
/// 4-byte aligned, as `vkCreateShaderModule` requires (an `@embedFile` is only byte aligned).
/// Legalizing a legal module returns an identical copy.
pub fn legalize(
    gpa: Allocator,
    words: []const u32,
    options: LegalizeOptions,
) Error![]u32 {
    var module: Module = try .parse(gpa, words);
    defer module.deinit(gpa);
    if (module.hasCapability(.Linkage)) {
        return Error.LinkageCapability;
    }

    // 1. The execution modes to add: DepthReplacing for every fragment entry that writes FragDepth.
    var new_execution_modes: ArrayList(u32) = .empty;
    defer new_execution_modes.deinit(gpa);
    for (module.entry_points.items) |entry_point| {
        const needs_depth_replacing: bool = entry_point.execution_model == .Fragment and
            !entry_point.has_depth_replacing and writesFragDepth(module, entry_point);
        if (needs_depth_replacing) {
            try new_execution_modes.appendSlice(gpa, &.{
                instructionHead(.ExecutionMode, 3),
                entry_point.id,
                @backingInt(ExecutionMode.DepthReplacing),
            });
        }
    }

    // 2. The decorations to add: NonWritable on every vertex-stage or fragment-stage storage buffer that is provably
    // read-only. A vertex-stage write is refused (WebGPU forbids it); an escaped pointer is left undecorated - legal
    // under the device's vertex/fragment-stores features, which the host enables - rather than guessed read-only.
    var new_decorations: ArrayList(u32) = .empty;
    defer new_decorations.deinit(gpa);
    var decorated: AutoHashMapUnmanaged(u32, void) = .empty;
    defer decorated.deinit(gpa);
    var uses: StorageUses = try storageUses(gpa, module);
    defer uses.deinit(gpa);
    for (module.entry_points.items) |entry_point| {
        const is_graphics_stage: bool =
            entry_point.execution_model == .Vertex or entry_point.execution_model == .Fragment;
        if (!is_graphics_stage) {
            continue;
        }
        for (entry_point.interface) |global_id| {
            if (!isUndecoratedStorage(module, global_id) or decorated.contains(global_id)) {
                continue;
            }
            if (uses.written.contains(global_id)) {
                if (entry_point.execution_model == .Vertex) {
                    return Error.VertexStageStorageWrite;
                }
                continue;
            }
            if (uses.escaped.contains(global_id)) {
                continue;
            }
            try decorated.put(gpa, global_id, {});
            try new_decorations.appendSlice(gpa, &.{
                instructionHead(.Decorate, 3),
                global_id,
                @backingInt(Decoration.NonWritable),
            });
        }
    }

    // 3. The instructions to drop: ArrayStride on a pointer type, when the module has no OpPtrAccessChain.
    var dropped_starts: AutoHashMapUnmanaged(usize, void) = .empty;
    defer dropped_starts.deinit(gpa);
    if (!module.has_ptr_access_chain) {
        var decoration_iterator: AutoHashMapUnmanaged(u32, Decorations).Iterator = module.decorations.iterator();
        while (decoration_iterator.next()) |entry| {
            const stride_start: usize = entry.value_ptr.array_stride_start orelse continue;
            const declaration: ?Instruction = module.types.get(entry.key_ptr.*);
            const is_pointer: bool = declaration != null and declaration.?.op == .TypePointer;
            if (is_pointer) {
                try dropped_starts.put(gpa, stride_start, {});
            }
        }
    }

    // 3b. Dual-source fragment outputs: Zig's `@extern` decorations expose `.location` and `.flat`, not SPIR-V
    // `Index` (32). A fragment entry declaring an output named `blend_src_1` without an explicit `Index` opts into
    // dual-source blending (matching spv2wgsl): rewrite `blend_src_1` to Location 0 Index 1 and mark the primary
    // Location 0 color output Index 0.
    for (module.entry_points.items) |entry_point| {
        if (entry_point.execution_model != .Fragment) {
            continue;
        }
        var blend1_id: ?u32 = null;
        for (entry_point.interface) |global_id| {
            const variable: Module.Variable = module.variables.get(global_id) orelse continue;
            if (variable.storage_class != .Output) {
                continue;
            }
            const var_name: []const u8 = module.names.get(global_id) orelse continue;
            const dec: Decorations = module.decorations.get(global_id) orelse .{};
            if (dec.index == null and eql(u8, var_name, "blend_src_1")) {
                blend1_id = global_id;
                break;
            }
        }
        const b1: u32 = blend1_id orelse continue;
        const b1_dec: Decorations = module.decorations.get(b1) orelse .{};
        if (b1_dec.location != 0) {
            if (b1_dec.location_start) |loc_start| {
                try dropped_starts.put(gpa, loc_start, {});
            }
            try new_decorations.appendSlice(gpa, &.{
                instructionHead(.Decorate, 4),
                b1,
                @backingInt(Decoration.Location),
                0,
            });
        }
        try new_decorations.appendSlice(gpa, &.{
            instructionHead(.Decorate, 4),
            b1,
            @backingInt(Decoration.Index),
            1,
        });
        for (entry_point.interface) |global_id| {
            if (global_id == b1) {
                continue;
            }
            const variable: Module.Variable = module.variables.get(global_id) orelse continue;
            if (variable.storage_class != .Output) {
                continue;
            }
            const dec: Decorations = module.decorations.get(global_id) orelse .{};
            if (dec.builtin == null and dec.index == null and (dec.location == null or dec.location == 0)) {
                try new_decorations.appendSlice(gpa, &.{
                    instructionHead(.Decorate, 4),
                    global_id,
                    @backingInt(Decoration.Index),
                    0,
                });
                break;
            }
        }
    }

    // A struct holding a runtime array without Block cannot be expressed in Vulkan, used or not.
    if (structWithRuntimeArrayOutsideBlock(module) != null) {
        return Error.RuntimeArrayOutsideBlock;
    }

    // 4. The capabilities to declare: those the module's subgroup instructions and built-ins need that it does not
    // declare; and for its cooperative matrices (6, planned here), theirs and their half type's, with the extensions
    // that bring them, and the Vulkan memory model's (7, planned here) - its device scope's with it.
    var subgroup_needs: SubgroupCapabilitySet = .{};
    try findSubgroupCapabilities(words, &subgroup_needs);
    if (usesSubgroupBuiltIn(module)) {
        subgroup_needs.add(.GroupNonUniform);
    }
    var matrix_rewrite: MatrixRewrite = try planMatrixRewrite(gpa, words, options.matrix_halves);
    defer matrix_rewrite.deinit(gpa);
    var memory_model_plan: ?VulkanMemoryModelPlan = null;
    defer if (memory_model_plan) |*plan| {
        plan.deinit(gpa);
    };
    if (matrix_rewrite.hasPlaceholders()) {
        memory_model_plan = try planVulkanMemoryModel(gpa, module);
    }
    var needed_capabilities: ArrayList(Capability) = .empty;
    defer needed_capabilities.deinit(gpa);
    for (subgroup_needs.present, 0..) |is_needed, offset| {
        if (is_needed) {
            try needed_capabilities.append(gpa, SubgroupCapabilitySet.capabilityAt(offset));
        }
    }
    var new_extensions: ArrayList(u32) = .empty;
    defer new_extensions.deinit(gpa);
    if (matrix_rewrite.hasPlaceholders()) {
        try needed_capabilities.append(gpa, .CooperativeMatrixKHR);
        try appendExtension(gpa, &new_extensions, MatrixPlaceholders.cooperative_matrix_extension);
        switch (options.matrix_halves) {
            .float16 => try needed_capabilities.append(gpa, .Float16),
            .bfloat16 => {
                try needed_capabilities.appendSlice(gpa, &.{ .BFloat16TypeKHR, .BFloat16CooperativeMatrixKHR });
                try appendExtension(gpa, &new_extensions, MatrixPlaceholders.bfloat16_extension);
            },
            .none => unreachable,
        }
        try needed_capabilities.appendSlice(gpa, &.{ .VulkanMemoryModel, .VulkanMemoryModelDeviceScope });
        const has_core_memory_model: bool = words[1] >= vulkan_memory_model_core_version;
        if (!has_core_memory_model) {
            try appendExtension(gpa, &new_extensions, vulkan_memory_model_extension);
        }
    }
    var new_capabilities: ArrayList(u32) = .empty;
    defer new_capabilities.deinit(gpa);
    for (needed_capabilities.items) |capability| {
        if (!module.hasCapability(capability)) {
            const declaration = [2]u32{ instructionHead(.Capability, 2), @backingInt(capability) };
            try new_capabilities.appendSlice(gpa, &declaration);
        }
    }
    // 5. The copy: every instruction in order, the new ones at their sections' ends - the capabilities first of all,
    // straight after the header, the capability section being the module's first; the extensions after the last
    // capability; the matrices' half type and constants just before the first placeholder - the dropped ones skipped,
    // the placeholders and the decorations on them among them, each placeholder replaced by its matrix type; under the
    // Vulkan memory model, its declaration and every access to workgroup memory as the model needs them.
    var legal: ArrayList(u32) = .empty;
    errdefer legal.deinit(gpa);
    const added_word_count: usize = new_capabilities.items.len + new_execution_modes.items.len +
        new_decorations.items.len + new_extensions.items.len + matrix_rewrite.prelude.items.len +
        MatrixRewrite.replacement_word_count * matrix_rewrite.replacements.count();
    try legal.ensureTotalCapacity(gpa, words.len + added_word_count);
    try legal.appendSlice(gpa, words[0..header_word_count]);
    legal.items[3] = matrix_rewrite.bound;
    try legal.appendSlice(gpa, new_capabilities.items);
    var wrote_extensions: bool = false;
    var reader: InstructionReader = try .init(words);
    while (try reader.next()) |instruction| {
        if (!wrote_extensions and instruction.op != .Capability) {
            try legal.appendSlice(gpa, new_extensions.items);
            wrote_extensions = true;
        }
        if (instruction.start == module.execution_modes_end) {
            try legal.appendSlice(gpa, new_execution_modes.items);
        }
        if (instruction.start == module.annotations_end) {
            try legal.appendSlice(gpa, new_decorations.items);
        }
        const has_placeholders: bool = matrix_rewrite.hasPlaceholders();
        if (has_placeholders and instruction.start == matrix_rewrite.first_placeholder_start) {
            try legal.appendSlice(gpa, matrix_rewrite.prelude.items);
        }
        const targets_placeholder: bool = instruction.op == .Decorate and instruction.operands.len >= 1 and
            matrix_rewrite.replacements.contains(instruction.operands[0]);
        if (targets_placeholder) {
            continue;
        }
        const is_array_type: bool = instruction.op == .TypeArray and instruction.operands.len >= 1;
        if (is_array_type) {
            if (matrix_rewrite.replacements.get(instruction.operands[0])) |replacement| {
                try legal.appendSlice(gpa, &replacement);
                continue;
            }
        }
        if (!dropped_starts.contains(instruction.start)) {
            if (memory_model_plan) |*plan| {
                if (try plan.appendAdjusted(gpa, &legal, instruction)) {
                    continue;
                }
            }
            const copy_start: usize = legal.items.len;
            try legal.appendSlice(gpa, words[instruction.start .. instruction.start + instruction.word_count]);
            // OpSource Zig becomes OpSource Unknown, in place: the same length, so every section offset holds.
            const is_zig_source: bool = instruction.op == .Source and instruction.word_count >= 2 and
                legal.items[copy_start + 1] == source_language_zig;
            if (is_zig_source) {
                legal.items[copy_start + 1] = source_language_unknown;
            }
        }
    }
    // A module that ends with its capabilities, execution modes or annotations (no types, no functions) gets what
    // follows them at the end.
    if (!wrote_extensions) {
        try legal.appendSlice(gpa, new_extensions.items);
    }
    if (module.execution_modes_end == words.len) {
        try legal.appendSlice(gpa, new_execution_modes.items);
    }
    if (module.annotations_end == words.len) {
        try legal.appendSlice(gpa, new_decorations.items);
    }
    return legal.toOwnedSlice(gpa);
}

// ---- Tests ----

// The two modules the 0.17.0-dev.2307 compiler emits for these shaders (`zig build-obj -target spirv32-vulkan
// -mcpu vulkan_v1_2 -fno-llvm -fno-lld -O ReleaseFast -ofmt=spirv`, the build's own flags):
//
//     depth_fs:   out_color (location 0) = red; frag_depth (the name the backend maps to FragDepth) = 0.5
//     storage_vs: position = points.data[0], `points` a CONST storage pointer at set 0, binding 1
const depth_fs_words = [_]u32{
    0x07230203, 0x00010500, 0x00290880, 0x00000055, 0x00000000, 0x00020011, 0x00000001, 0x0003000e,
    0x00000000, 0x00000001, 0x0007000f, 0x00000004, 0x00000001, 0x6e69616d, 0x00000000, 0x0000004d,
    0x0000004c, 0x00030010, 0x00000001, 0x00000007, 0x00060007, 0x00000005, 0x74706564, 0x73665f68,
    0x67697a2e, 0x00000000, 0x00040004, 0x5f67697a, 0x6f727265, 0x003a7372, 0x00030003, 0x0000000c,
    0x00000880, 0x00040005, 0x00000002, 0x64696f76, 0x00000000, 0x00030005, 0x00000006, 0x00323366,
    0x00030005, 0x00000011, 0x00323375, 0x00060005, 0x00000001, 0x74706564, 0x73665f68, 0x69616d2e,
    0x0000006e, 0x00050005, 0x0000004c, 0x5f74756f, 0x6f6c6f63, 0x00000072, 0x00050005, 0x0000004d,
    0x67617266, 0x7065645f, 0x00006874, 0x00040047, 0x0000004c, 0x0000001e, 0x00000000, 0x00040047,
    0x0000004d, 0x0000000b, 0x00000016, 0x00020013, 0x00000002, 0x00030016, 0x00000006, 0x00000020,
    0x0004002b, 0x00000006, 0x00000007, 0x3f800000, 0x00040017, 0x00000009, 0x00000006, 0x00000004,
    0x00040020, 0x0000000a, 0x00000003, 0x00000009, 0x00040020, 0x00000010, 0x00000003, 0x00000006,
    0x00040015, 0x00000011, 0x00000020, 0x00000000, 0x0004002b, 0x00000011, 0x00000012, 0x00000000,
    0x0004002b, 0x00000006, 0x00000016, 0x00000000, 0x0004002b, 0x00000011, 0x00000020, 0x00000001,
    0x0004002b, 0x00000011, 0x0000002e, 0x00000002, 0x0004002b, 0x00000011, 0x0000003c, 0x00000003,
    0x0004002b, 0x00000006, 0x00000041, 0x3f000000, 0x00030001, 0x00000011, 0x0000004a, 0x00030021,
    0x0000004b, 0x00000002, 0x0004003b, 0x0000000a, 0x0000004c, 0x00000003, 0x0004003b, 0x00000010,
    0x0000004d, 0x00000003, 0x00050036, 0x00000002, 0x00000001, 0x00000000, 0x0000004b, 0x000200f8,
    0x00000004, 0x00040008, 0x00000005, 0x00000004, 0x00000005, 0x00050042, 0x00000010, 0x00000013,
    0x0000004c, 0x00000012, 0x0005003e, 0x00000013, 0x00000007, 0x00000002, 0x00000004, 0x00050042,
    0x00000010, 0x00000021, 0x0000004c, 0x00000020, 0x0005003e, 0x00000021, 0x00000016, 0x00000002,
    0x00000004, 0x00050042, 0x00000010, 0x0000002f, 0x0000004c, 0x0000002e, 0x0005003e, 0x0000002f,
    0x00000016, 0x00000002, 0x00000004, 0x00050042, 0x00000010, 0x0000003d, 0x0000004c, 0x0000003c,
    0x0005003e, 0x0000003d, 0x00000007, 0x00000002, 0x00000004, 0x00040008, 0x00000005, 0x00000005,
    0x00000005, 0x0005003e, 0x0000004d, 0x00000041, 0x00000002, 0x00000004, 0x000100fd, 0x000200f8,
    0x00000048, 0x000100ff, 0x00010038,
};

const storage_vs_words = [_]u32{
    0x07230203, 0x00010500, 0x00290880, 0x00000042, 0x00000000, 0x00020011, 0x00000001, 0x0003000e,
    0x00000000, 0x00000001, 0x0007000f, 0x00000000, 0x00000001, 0x6e69616d, 0x00000000, 0x00000035,
    0x00000034, 0x00060007, 0x00000005, 0x726f7473, 0x5f656761, 0x7a2e7376, 0x00006769, 0x00040004,
    0x5f67697a, 0x6f727265, 0x003a7372, 0x00030003, 0x0000000c, 0x00000880, 0x00040005, 0x00000002,
    0x64696f76, 0x00000000, 0x00030005, 0x00000007, 0x00323366, 0x00030005, 0x00000009, 0x00323375,
    0x00050006, 0x00000013, 0x00000000, 0x61746164, 0x00000000, 0x00070005, 0x00000013, 0x726f7473,
    0x5f656761, 0x502e7376, 0x746e696f, 0x00000073, 0x00060005, 0x00000001, 0x726f7473, 0x5f656761,
    0x6d2e7376, 0x006e6961, 0x00050005, 0x00000035, 0x69736f70, 0x6e6f6974, 0x00000000, 0x00040005,
    0x00000034, 0x6e696f70, 0x00007374, 0x00040047, 0x0000000b, 0x00000006, 0x00000010, 0x00050048,
    0x00000006, 0x00000000, 0x00000023, 0x00000000, 0x00040047, 0x00000035, 0x0000000b, 0x00000000,
    0x00030047, 0x0000003b, 0x00000002, 0x00050048, 0x0000003b, 0x00000000, 0x00000023, 0x00000000,
    0x00040047, 0x00000041, 0x00000006, 0x00000040, 0x00030047, 0x00000034, 0x00000018, 0x00040047,
    0x00000034, 0x00000021, 0x00000001, 0x00040047, 0x00000034, 0x00000022, 0x00000000, 0x00020013,
    0x00000002, 0x00030016, 0x00000007, 0x00000020, 0x00040017, 0x00000008, 0x00000007, 0x00000004,
    0x00040015, 0x00000009, 0x00000020, 0x00000000, 0x0004002b, 0x00000009, 0x0000000a, 0x00000004,
    0x0004001c, 0x0000000b, 0x00000008, 0x0000000a, 0x0003001e, 0x00000006, 0x0000000b, 0x00040020,
    0x0000000c, 0x0000000c, 0x00000006, 0x0004001c, 0x00000012, 0x00000008, 0x0000000a, 0x0003001e,
    0x00000013, 0x00000012, 0x00040020, 0x00000014, 0x0000000c, 0x00000013, 0x00040020, 0x0000001a,
    0x0000000c, 0x0000000b, 0x0004002b, 0x00000009, 0x0000001c, 0x00000000, 0x00040020, 0x00000022,
    0x0000000c, 0x00000008, 0x00040020, 0x00000029, 0x00000003, 0x00000008, 0x00030001, 0x00000009,
    0x00000032, 0x00030021, 0x00000033, 0x00000002, 0x0004003b, 0x00000029, 0x00000035, 0x00000003,
    0x0003001e, 0x0000003b, 0x0000000b, 0x00040020, 0x00000041, 0x0000000c, 0x0000003b, 0x0004003b,
    0x00000041, 0x00000034, 0x0000000c, 0x00050036, 0x00000002, 0x00000001, 0x00000000, 0x00000033,
    0x000200f8, 0x00000004, 0x00040008, 0x00000005, 0x00000005, 0x0000001d, 0x00050042, 0x0000001a,
    0x0000001d, 0x00000034, 0x0000001c, 0x00050042, 0x00000022, 0x00000023, 0x0000001d, 0x0000001c,
    0x0006003d, 0x00000008, 0x00000026, 0x00000023, 0x00000002, 0x00000010, 0x0005003e, 0x00000035,
    0x00000026, 0x00000002, 0x00000010, 0x000100fd, 0x000200f8, 0x00000030, 0x000100ff, 0x00010038,
};

/// Builds SPIR-V by hand for the tests: a header, then instructions, strings packed as SPIR-V packs them.
const Assembler = struct {
    words: ArrayList(u32),

    fn init(gpa: Allocator, bound: u32) Error!Assembler {
        var assembler: Assembler = .{ .words = .empty };
        try assembler.words.appendSlice(gpa, &.{ magic_number, 0x00010500, 0, bound, 0 });
        return assembler;
    }

    fn add(self: *Assembler, gpa: Allocator, op: Op, operands: []const u32) Error!void {
        try self.words.append(gpa, instructionHead(op, @intCast(1 + operands.len)));
        try self.words.appendSlice(gpa, operands);
    }

    /// An instruction whose operands are `before`, a literal string, then `after`.
    fn addWithString(
        self: *Assembler,
        gpa: Allocator,
        op: Op,
        before: []const u32,
        text: []const u8,
        after: []const u32,
    ) Error!void {
        const string_words: usize = (text.len + 1 + 3) / 4;
        const word_count: u32 = @intCast(1 + before.len + string_words + after.len);
        try self.words.append(gpa, instructionHead(op, word_count));
        try self.words.appendSlice(gpa, before);
        const string_start: usize = self.words.items.len;
        try self.words.appendNTimes(gpa, 0, string_words);
        const string_bytes: []u8 = sliceAsBytes(self.words.items[string_start..]);
        @memcpy(string_bytes[0..text.len], text);
        try self.words.appendSlice(gpa, after);
    }

    fn deinit(self: *Assembler, gpa: Allocator) void {
        self.words.deinit(gpa);
    }
};

fn countViolations(violations: []const Violation, kind: ViolationKind) usize {
    var count: usize = 0;
    for (violations) |violation| {
        if (violation.kind == kind) {
            count += 1;
        }
    }
    return count;
}

test "spv_vulkan: the compiler's depth-writing fragment shader gains DepthReplacing, once" {
    const gpa: Allocator = testing_allocator;
    // Straight from the compiler: FragDepth written, no DepthReplacing - the gap.
    const raw_violations: []Violation = try check(gpa, &depth_fs_words);
    defer gpa.free(raw_violations);
    try expectEqual(@as(usize, 1), countViolations(raw_violations, .depth_written_without_depth_replacing));
    // Legalized: the mode is there, the module is otherwise the same plus one 3-word instruction.
    const legal: []u32 = try legalize(gpa, &depth_fs_words, .{});
    defer gpa.free(legal);
    try expectEqual(depth_fs_words.len + 3, legal.len);
    const legal_violations: []Violation = try check(gpa, legal);
    defer gpa.free(legal_violations);
    try expectEqual(@as(usize, 0), legal_violations.len);
    // Legalizing a legal module changes nothing.
    const again: []u32 = try legalize(gpa, legal, .{});
    defer gpa.free(again);
    try expect(eql(u32, legal, again));
}

test "spv_vulkan: the compiler's storage-reading vertex shader: const storage arrives NonWritable" {
    const gpa: Allocator = testing_allocator;
    // This vertex shader's storage pointer is const, so the compiler decorated it NonWritable already; the only
    // change is dropping the unused pointer-type ArrayStride - `OpDecorate %ptr ArrayStride 64`, four words (the
    // head, the target, the decoration, the stride).
    const legal: []u32 = try legalize(gpa, &storage_vs_words, .{});
    defer gpa.free(legal);
    try expectEqual(storage_vs_words.len - 4, legal.len);
    const violations: []Violation = try check(gpa, legal);
    defer gpa.free(violations);
    try expectEqual(@as(usize, 0), violations.len);
    const reflection: Reflection = try reflect(gpa, legal, "main");
    defer reflection.deinit(gpa);
    try expectEqual(ExecutionModel.Vertex, reflection.execution_model);
    var found_storage: bool = false;
    for (reflection.globals) |global| {
        if (global.resource == .storage_buffer) {
            found_storage = true;
            try expectEqual(@as(?u32, 0), global.descriptor_set);
            try expectEqual(@as(?u32, 1), global.binding);
            try expect(global.non_writable);
        }
    }
    try expect(found_storage);
}

/// How the assembled vertex shader uses its storage buffer.
const StorageAccess = enum { read, write, pass_to_function };

/// A vertex shader reading a storage buffer through a NON-const pointer (zimr's `StorageBufferPtr`): no NonWritable.
/// `.write` adds a store through an access chain; `.pass_to_function` passes the buffer to a function instead.
fn assembleVertexStorage(gpa: Allocator, access: StorageAccess) Error![]u32 {
    var assembler: Assembler = try .init(gpa, 40);
    errdefer assembler.deinit(gpa);
    try assembler.add(gpa, .Capability, &.{@backingInt(Capability.Shader)});
    try assembler.add(gpa, .MemoryModel, &.{ 0, 1 });
    // %1 main, interface: %20 (the storage buffer), %21 (the position output).
    try assembler.addWithString(gpa, .EntryPoint, &.{ @backingInt(ExecutionModel.Vertex), 1 }, "main", &.{ 20, 21 });
    try assembler.addWithString(gpa, .Name, &.{20}, "points", &.{});
    try assembler.add(gpa, .Decorate, &.{ 20, @backingInt(Decoration.DescriptorSet), 0 });
    try assembler.add(gpa, .Decorate, &.{ 20, @backingInt(Decoration.Binding), 1 });
    try assembler.add(gpa, .Decorate, &.{ 21, @backingInt(Decoration.BuiltIn), @backingInt(BuiltIn.Position) });
    try assembler.add(gpa, .Decorate, &.{ 11, @backingInt(Decoration.Block) });
    try assembler.add(gpa, .MemberDecorate, &.{ 11, 0, @backingInt(Decoration.Offset), 0 });
    // %10 f32, %12 vec4, %11 struct { vec4 }, %13 pointer StorageBuffer struct, %14 pointer Output vec4.
    try assembler.add(gpa, .TypeFloat, &.{ 10, 32 });
    try assembler.add(gpa, .TypeVector, &.{ 12, 10, 4 });
    try assembler.add(gpa, .TypeStruct, &.{ 11, 12 });
    try assembler.add(gpa, .TypePointer, &.{ 13, @backingInt(StorageClass.StorageBuffer), 11 });
    try assembler.add(gpa, .TypePointer, &.{ 14, @backingInt(StorageClass.Output), 12 });
    try assembler.add(gpa, .TypePointer, &.{ 15, @backingInt(StorageClass.StorageBuffer), 12 });
    try assembler.add(gpa, .Variable, &.{ 13, 20, @backingInt(StorageClass.StorageBuffer) });
    try assembler.add(gpa, .Variable, &.{ 14, 21, @backingInt(StorageClass.Output) });
    switch (access) {
        .read => {},
        .write => {
            // %30 = OpAccessChain %15 %20 %(index); OpStore %30 %(value) - a write into the buffer.
            try assembler.add(gpa, .AccessChain, &.{ 15, 30, 20, 31 });
            try assembler.add(gpa, .Store, &.{ 30, 32 });
        },
        .pass_to_function => {
            // %34 = OpFunctionCall %(void) %(function) %20 - the buffer's pointer escapes into a function.
            try assembler.add(gpa, .FunctionCall, &.{ 33, 34, 35, 20 });
        },
    }
    return assembler.words.toOwnedSlice(gpa);
}

test "spv_vulkan: a vertex shader's read-only storage gains NonWritable; a written one is refused by name" {
    const gpa: Allocator = testing_allocator;
    const read_only: []u32 = try assembleVertexStorage(gpa, .read);
    defer gpa.free(read_only);
    const raw_violations: []Violation = try check(gpa, read_only);
    defer gpa.free(raw_violations);
    try expectEqual(@as(usize, 1), countViolations(raw_violations, .vertex_storage_without_non_writable));
    const legal: []u32 = try legalize(gpa, read_only, .{});
    defer gpa.free(legal);
    try expectEqual(read_only.len + 3, legal.len);
    const reflection: Reflection = try reflect(gpa, legal, "main");
    defer reflection.deinit(gpa);
    for (reflection.globals) |global| {
        if (global.id == 20) {
            try expect(global.non_writable);
            try expectEqualStrings("points", global.name);
        }
    }
    const written: []u32 = try assembleVertexStorage(gpa, .write);
    defer gpa.free(written);
    try expectError(Error.VertexStageStorageWrite, legalize(gpa, written, .{}));
}

/// A fragment shader using a storage buffer through a non-const pointer: no NonWritable initially.
fn assembleFragmentStorage(gpa: Allocator, access: StorageAccess) Error![]u32 {
    var assembler: Assembler = try .init(gpa, 40);
    errdefer assembler.deinit(gpa);
    try assembler.add(gpa, .Capability, &.{@backingInt(Capability.Shader)});
    try assembler.add(gpa, .MemoryModel, &.{ 0, 1 });
    try assembler.addWithString(gpa, .EntryPoint, &.{ @backingInt(ExecutionModel.Fragment), 1 }, "main", &.{ 20, 21 });
    try assembler.addWithString(gpa, .Name, &.{20}, "pixels", &.{});
    try assembler.add(gpa, .Decorate, &.{ 20, @backingInt(Decoration.DescriptorSet), 0 });
    try assembler.add(gpa, .Decorate, &.{ 20, @backingInt(Decoration.Binding), 1 });
    try assembler.add(gpa, .Decorate, &.{ 21, @backingInt(Decoration.Location), 0 });
    try assembler.add(gpa, .Decorate, &.{ 11, @backingInt(Decoration.Block) });
    try assembler.add(gpa, .MemberDecorate, &.{ 11, 0, @backingInt(Decoration.Offset), 0 });
    try assembler.add(gpa, .TypeFloat, &.{ 10, 32 });
    try assembler.add(gpa, .TypeVector, &.{ 12, 10, 4 });
    try assembler.add(gpa, .TypeStruct, &.{ 11, 12 });
    try assembler.add(gpa, .TypePointer, &.{ 13, @backingInt(StorageClass.StorageBuffer), 11 });
    try assembler.add(gpa, .TypePointer, &.{ 14, @backingInt(StorageClass.Output), 12 });
    try assembler.add(gpa, .TypePointer, &.{ 15, @backingInt(StorageClass.StorageBuffer), 12 });
    try assembler.add(gpa, .Variable, &.{ 13, 20, @backingInt(StorageClass.StorageBuffer) });
    try assembler.add(gpa, .Variable, &.{ 14, 21, @backingInt(StorageClass.Output) });
    switch (access) {
        .read => {},
        .write => {
            try assembler.add(gpa, .AccessChain, &.{ 15, 30, 20, 31 });
            try assembler.add(gpa, .Store, &.{ 30, 32 });
        },
        .pass_to_function => {
            try assembler.add(gpa, .FunctionCall, &.{ 33, 34, 35, 20 });
        },
    }
    return assembler.words.toOwnedSlice(gpa);
}

test "spv_vulkan: a fragment shader's read-only storage gains NonWritable; a written one stays undecorated" {
    const gpa: Allocator = testing_allocator;
    const read_only: []u32 = try assembleFragmentStorage(gpa, .read);
    defer gpa.free(read_only);
    const legal_read: []u32 = try legalize(gpa, read_only, .{});
    defer gpa.free(legal_read);
    try expectEqual(read_only.len + 3, legal_read.len);
    const read_reflection: Reflection = try reflect(gpa, legal_read, "main");
    defer read_reflection.deinit(gpa);
    for (read_reflection.globals) |global| {
        if (global.id == 20) {
            try expect(global.non_writable);
            try expectEqualStrings("pixels", global.name);
        }
    }
    const written: []u32 = try assembleFragmentStorage(gpa, .write);
    defer gpa.free(written);
    const legal_write: []u32 = try legalize(gpa, written, .{});
    defer gpa.free(legal_write);
    try expectEqual(written.len, legal_write.len);
    const write_reflection: Reflection = try reflect(gpa, legal_write, "main");
    defer write_reflection.deinit(gpa);
    for (write_reflection.globals) |global| {
        if (global.id == 20) {
            try expect(!global.non_writable);
        }
    }
}

test "spv_vulkan: Linkage is refused; a missing binding, location or offset is reported" {
    const gpa: Allocator = testing_allocator;
    var assembler: Assembler = try .init(gpa, 40);
    defer assembler.deinit(gpa);
    try assembler.add(gpa, .Capability, &.{@backingInt(Capability.Shader)});
    try assembler.add(gpa, .Capability, &.{@backingInt(Capability.Linkage)});
    try assembler.add(gpa, .MemoryModel, &.{ 0, 1 });
    try assembler.addWithString(gpa, .EntryPoint, &.{ @backingInt(ExecutionModel.Fragment), 1 }, "main", &.{ 20, 21 });
    // %11 a Block struct with two members, only one with an Offset.
    try assembler.add(gpa, .Decorate, &.{ 11, @backingInt(Decoration.Block) });
    try assembler.add(gpa, .MemberDecorate, &.{ 11, 0, @backingInt(Decoration.Offset), 0 });
    try assembler.add(gpa, .TypeFloat, &.{ 10, 32 });
    try assembler.add(gpa, .TypeStruct, &.{ 11, 10, 10 });
    try assembler.add(gpa, .TypePointer, &.{ 13, @backingInt(StorageClass.Uniform), 11 });
    try assembler.add(gpa, .TypePointer, &.{ 14, @backingInt(StorageClass.Input), 10 });
    // %20 a uniform with no DescriptorSet or Binding; %21 an input with no Location.
    try assembler.add(gpa, .Variable, &.{ 13, 20, @backingInt(StorageClass.Uniform) });
    try assembler.add(gpa, .Variable, &.{ 14, 21, @backingInt(StorageClass.Input) });
    const violations: []Violation = try check(gpa, assembler.words.items);
    defer gpa.free(violations);
    try expectEqual(@as(usize, 1), countViolations(violations, .capability_not_allowed));
    try expectEqual(@as(usize, 1), countViolations(violations, .resource_without_binding));
    try expectEqual(@as(usize, 1), countViolations(violations, .stage_variable_without_location));
    try expectEqual(@as(usize, 1), countViolations(violations, .block_member_without_offset));
    try expectError(Error.LinkageCapability, legalize(gpa, assembler.words.items, .{}));
}

test "spv_vulkan: storage pointers into functions, kompute helpers and merge-less branches are reported" {
    const gpa: Allocator = testing_allocator;
    var assembler: Assembler = try .init(gpa, 60);
    defer assembler.deinit(gpa);
    try assembler.add(gpa, .Capability, &.{@backingInt(Capability.Shader)});
    try assembler.add(gpa, .MemoryModel, &.{ 0, 1 });
    try assembler.addWithString(gpa, .Name, &.{40}, "kompute.zatomicAdd__anon_7", &.{});
    try assembler.add(gpa, .TypeFloat, &.{ 10, 32 });
    try assembler.add(gpa, .TypePointer, &.{ 13, @backingInt(StorageClass.StorageBuffer), 10 });
    // A function taking a storage pointer.
    try assembler.add(gpa, .Function, &.{ 10, 40, 0, 41 });
    try assembler.add(gpa, .FunctionParameter, &.{ 13, 42 });
    // A loop: its merge %51 and continue %52; a break to %51 needs no merge of its own, a branch to %53 does.
    try assembler.add(gpa, .LoopMerge, &.{ 51, 52, 0 });
    try assembler.add(gpa, .BranchConditional, &.{ 60, 54, 55 });
    try assembler.add(gpa, .BranchConditional, &.{ 61, 51, 55 });
    try assembler.add(gpa, .BranchConditional, &.{ 62, 53, 55 });
    const violations: []Violation = try check(gpa, assembler.words.items);
    defer gpa.free(violations);
    try expectEqual(@as(usize, 1), countViolations(violations, .storage_pointer_parameter));
    try expectEqual(@as(usize, 1), countViolations(violations, .kompute_helper));
    try expectEqual(@as(usize, 1), countViolations(violations, .branch_without_merge));
}

test "spv_vulkan: reflect names every global of the compiler's fragment shader" {
    const gpa: Allocator = testing_allocator;
    const reflection: Reflection = try reflect(gpa, &depth_fs_words, "main");
    defer reflection.deinit(gpa);
    try expectEqual(ExecutionModel.Fragment, reflection.execution_model);
    try expectEqual(@as(usize, 2), reflection.globals.len);
    var found_color: bool = false;
    var found_depth: bool = false;
    for (reflection.globals) |global| {
        if (global.builtin == .FragDepth) {
            found_depth = true;
            try expectEqual(StorageClass.Output, global.storage_class);
        }
        if (global.location) |location| {
            found_color = true;
            try expectEqual(@as(u32, 0), location);
            const component: Component = global.component.?;
            try expectEqual(@as(u32, 4), component.count);
            try expectEqual(@as(u32, 32), component.bits);
        }
    }
    try expect(found_color and found_depth);
    try expectError(Error.NoSuchEntryPoint, reflect(gpa, &depth_fs_words, "not_main"));
}

test "spv_vulkan: a push-constant block reaches its furthest member; none is 0, an array member is refused" {
    const gpa: Allocator = testing_allocator;
    // %13 a Block struct { u32 at offset 0, vec4 of f32 at offset 16 }: 16 + 16 = 32 bytes.
    var assembler: Assembler = try .init(gpa, 40);
    defer assembler.deinit(gpa);
    try assembler.add(gpa, .Capability, &.{@backingInt(Capability.Shader)});
    try assembler.add(gpa, .MemoryModel, &.{ 0, 1 });
    try assembler.addWithString(gpa, .EntryPoint, &.{ @backingInt(ExecutionModel.GLCompute), 1 }, "main", &.{20});
    try assembler.add(gpa, .Decorate, &.{ 13, @backingInt(Decoration.Block) });
    try assembler.add(gpa, .MemberDecorate, &.{ 13, 0, @backingInt(Decoration.Offset), 0 });
    try assembler.add(gpa, .MemberDecorate, &.{ 13, 1, @backingInt(Decoration.Offset), 16 });
    try assembler.add(gpa, .TypeFloat, &.{ 10, 32 });
    try assembler.add(gpa, .TypeVector, &.{ 11, 10, 4 });
    try assembler.add(gpa, .TypeInt, &.{ 12, 32, 0 });
    try assembler.add(gpa, .TypeStruct, &.{ 13, 12, 11 });
    try assembler.add(gpa, .TypePointer, &.{ 14, @backingInt(StorageClass.PushConstant), 13 });
    try assembler.add(gpa, .Variable, &.{ 14, 20, @backingInt(StorageClass.PushConstant) });
    try expectEqual(@as(u32, 32), try pushConstantBytes(gpa, assembler.words.items));
    // No block: 0.
    var plain: Assembler = try .init(gpa, 40);
    defer plain.deinit(gpa);
    try plain.add(gpa, .Capability, &.{@backingInt(Capability.Shader)});
    try plain.add(gpa, .MemoryModel, &.{ 0, 1 });
    try expectEqual(@as(u32, 0), try pushConstantBytes(gpa, plain.words.items));
    // A block whose member is an array: refused.
    var with_array: Assembler = try .init(gpa, 40);
    defer with_array.deinit(gpa);
    try with_array.add(gpa, .Capability, &.{@backingInt(Capability.Shader)});
    try with_array.add(gpa, .MemoryModel, &.{ 0, 1 });
    try with_array.add(gpa, .Decorate, &.{ 13, @backingInt(Decoration.Block) });
    try with_array.add(gpa, .MemberDecorate, &.{ 13, 0, @backingInt(Decoration.Offset), 0 });
    try with_array.add(gpa, .TypeFloat, &.{ 10, 32 });
    try with_array.add(gpa, .TypeArray, &.{ 11, 10, 30 });
    try with_array.add(gpa, .TypeStruct, &.{ 13, 11 });
    try with_array.add(gpa, .TypePointer, &.{ 14, @backingInt(StorageClass.PushConstant), 13 });
    try with_array.add(gpa, .Variable, &.{ 14, 20, @backingInt(StorageClass.PushConstant) });
    try expectError(Error.PushConstantMemberUnsupported, pushConstantBytes(gpa, with_array.words.items));
}

test "spv_vulkan: words that are not SPIR-V, or end mid-instruction, are refused" {
    const gpa: Allocator = testing_allocator;
    const not_spirv = [_]u32{ 0x12345678, 0, 0, 0, 0 };
    try expectError(Error.NotSpirv, legalize(gpa, &not_spirv, .{}));
    const truncated = [_]u32{ magic_number, 0x00010500, 0, 10, 0, instructionHead(.Capability, 4), 1 };
    try expectError(Error.Truncated, legalize(gpa, &truncated, .{}));
}

test "spv_vulkan: a storage buffer passed into a function is neither decorated nor refused" {
    const gpa: Allocator = testing_allocator;
    const escaping: []u32 = try assembleVertexStorage(gpa, .pass_to_function);
    defer gpa.free(escaping);
    // Not provably read-only: no NonWritable is added (and no gap is reported, since legalize does not close it).
    const raw_violations: []Violation = try check(gpa, escaping);
    defer gpa.free(raw_violations);
    try expectEqual(@as(usize, 0), countViolations(raw_violations, .vertex_storage_without_non_writable));
    const legal: []u32 = try legalize(gpa, escaping, .{});
    defer gpa.free(legal);
    try expectEqual(escaping.len, legal.len);
    const reflection: Reflection = try reflect(gpa, legal, "main");
    defer reflection.deinit(gpa);
    for (reflection.globals) |global| {
        if (global.id == 20) {
            try expect(!global.non_writable);
        }
    }
}

test "spv_vulkan: the Zig source language is declared Unknown, in place" {
    const gpa: Allocator = testing_allocator;
    // The compiler's own module declares OpSource Zig: check names the gap, legalize closes it.
    const raw_violations: []Violation = try check(gpa, &depth_fs_words);
    defer gpa.free(raw_violations);
    try expectEqual(@as(usize, 1), countViolations(raw_violations, .zig_source_language));
    const legal: []u32 = try legalize(gpa, &depth_fs_words, .{});
    defer gpa.free(legal);
    const legal_violations: []Violation = try check(gpa, legal);
    defer gpa.free(legal_violations);
    try expectEqual(@as(usize, 0), countViolations(legal_violations, .zig_source_language));
    // The rewrite changes one operand and nothing else: the OpSource instruction keeps its length and version.
    var reader: InstructionReader = try .init(legal);
    while (try reader.next()) |instruction| {
        if (instruction.op == .Source) {
            try expectEqual(source_language_unknown, instruction.operands[0]);
            try expectEqual(@as(usize, 3), instruction.word_count);
        }
    }
}

/// A vertex shader's storage buffer `%20`, a Block struct `%43` holding a runtime array `%40` - and a second struct
/// `%41` holding the same array, without Block, with a pointer type `%42` to it and nothing using either.
fn assembleRuntimeArrayOutsideBlock(gpa: Allocator) Error![]u32 {
    var assembler: Assembler = try .init(gpa, 50);
    errdefer assembler.deinit(gpa);
    try assembler.add(gpa, .Capability, &.{@backingInt(Capability.Shader)});
    try assembler.add(gpa, .MemoryModel, &.{ 0, 1 });
    try assembler.addWithString(gpa, .EntryPoint, &.{ @backingInt(ExecutionModel.Vertex), 1 }, "main", &.{20});
    try assembler.add(gpa, .Decorate, &.{ 20, @backingInt(Decoration.DescriptorSet), 0 });
    try assembler.add(gpa, .Decorate, &.{ 20, @backingInt(Decoration.Binding), 0 });
    try assembler.add(gpa, .Decorate, &.{ 43, @backingInt(Decoration.Block) });
    try assembler.add(gpa, .MemberDecorate, &.{ 43, 0, @backingInt(Decoration.Offset), 0 });
    try assembler.add(gpa, .MemberDecorate, &.{ 41, 0, @backingInt(Decoration.Offset), 0 });
    try assembler.add(gpa, .TypeFloat, &.{ 10, 32 });
    try assembler.add(gpa, .TypeRuntimeArray, &.{ 40, 10 });
    try assembler.add(gpa, .TypeStruct, &.{ 41, 40 });
    try assembler.add(gpa, .TypePointer, &.{ 42, @backingInt(StorageClass.StorageBuffer), 41 });
    try assembler.add(gpa, .TypeStruct, &.{ 43, 40 });
    try assembler.add(gpa, .TypePointer, &.{ 44, @backingInt(StorageClass.StorageBuffer), 43 });
    try assembler.add(gpa, .Variable, &.{ 44, 20, @backingInt(StorageClass.StorageBuffer) });
    return assembler.words.toOwnedSlice(gpa);
}

test "spv_vulkan: a struct holding a runtime array without Block is reported and refused, used or not" {
    const gpa: Allocator = testing_allocator;
    const module_words: []u32 = try assembleRuntimeArrayOutsideBlock(gpa);
    defer gpa.free(module_words);
    const violations: []Violation = try check(gpa, module_words);
    defer gpa.free(violations);
    try expectEqual(@as(usize, 1), countViolations(violations, .runtime_array_outside_block));
    try expectError(Error.RuntimeArrayOutsideBlock, legalize(gpa, module_words, .{}));
}

/// The ids of the module `assembleMatrixPlaceholders` writes.
const PlaceholderModule = struct {
    const bound: u32 = 30;
    const uint32_type: u32 = 2;
    const float32_type: u32 = 3;
    const left: u32 = 11;
    const sums: u32 = 13;
    const plain: u32 = 15;
    const float16_type: u32 = 4;
    const void_type: u32 = 20;
    const function_type: u32 = 21;
};

/// What `assembleMatrixPlaceholders` writes beside its arrays: a function that asks a matrix's length - a
/// cooperative-matrix instruction, without which no array is a placeholder - or none.
const PlaceholderUse = enum { length_asked, none };

/// A module of three f32 arrays: the placeholders of a 16 x 16 left factor and of 16 x 8 sums - the sums' decorated
/// with an `ArrayStride` - and an ordinary array of 64; with an IEEE half type of its own when `declares_half`, and a
/// function asking the left factor's length as `use` says.
fn assembleMatrixPlaceholders(
    gpa: Allocator,
    declares_half: bool,
    use: PlaceholderUse,
) Error![]u32 {
    const ids = PlaceholderModule;
    var assembler: Assembler = try .init(gpa, ids.bound);
    errdefer assembler.deinit(gpa);
    try assembler.add(gpa, .Capability, &.{@backingInt(Capability.Shader)});
    try assembler.add(gpa, .MemoryModel, &.{ 0, 1 });
    try assembler.add(gpa, .Decorate, &.{ ids.sums, @backingInt(Decoration.ArrayStride), 4 });
    try assembler.add(gpa, .TypeInt, &.{ ids.uint32_type, 32, 0 });
    try assembler.add(gpa, .TypeFloat, &.{ ids.float32_type, 32 });
    if (declares_half) {
        try assembler.add(gpa, .TypeFloat, &.{ ids.float16_type, 16 });
    }
    // The lengths: kompute's encoding - 0xC0_0000 + use x 0x1_0000 + rows x 0x100 + columns.
    try assembler.add(gpa, .Constant, &.{ ids.uint32_type, 10, 0xC0_1010 });
    try assembler.add(gpa, .TypeArray, &.{ ids.left, ids.float32_type, 10 });
    try assembler.add(gpa, .Constant, &.{ ids.uint32_type, 12, 0xC2_1008 });
    try assembler.add(gpa, .TypeArray, &.{ ids.sums, ids.float32_type, 12 });
    try assembler.add(gpa, .Constant, &.{ ids.uint32_type, 14, 64 });
    try assembler.add(gpa, .TypeArray, &.{ ids.plain, ids.float32_type, 14 });
    if (use == .length_asked) {
        const function_type_op: Op = @fromBackingInt(33);
        const label_op: Op = @fromBackingInt(248);
        const return_op: Op = @fromBackingInt(253);
        const function_end_op: Op = @fromBackingInt(56);
        try assembler.add(gpa, .TypeVoid, &.{ids.void_type});
        try assembler.add(gpa, function_type_op, &.{ ids.function_type, ids.void_type });
        try assembler.add(gpa, .Function, &.{ ids.void_type, 22, 0, ids.function_type });
        try assembler.add(gpa, label_op, &.{23});
        try assembler.add(gpa, .CooperativeMatrixLengthKHR, &.{ ids.uint32_type, 24, ids.left });
        try assembler.add(gpa, return_op, &.{});
        try assembler.add(gpa, function_end_op, &.{});
    }
    return assembler.words.toOwnedSlice(gpa);
}

/// The instruction of `words` that declares `id` - a type's result id is its first operand, a constant's its second -
/// or null.
fn declarationOf(words: []const u32, id: u32) Error!?Instruction {
    var reader: InstructionReader = try .init(words);
    while (try reader.next()) |instruction| {
        const operands: []const u32 = instruction.operands;
        const declares_type: bool = instruction.op != .Constant and operands.len >= 1 and operands[0] == id;
        const declares_constant: bool = instruction.op == .Constant and operands.len >= 2 and operands[1] == id;
        const is_declaration: bool = instruction.op != .Decorate and (declares_type or declares_constant);
        if (is_declaration) {
            return instruction;
        }
    }
    return null;
}

/// The value of the 32-bit constant `id` of `words`.
fn constantValueOf(words: []const u32, id: u32) !u32 {
    const declaration: Instruction = (try declarationOf(words, id)).?;
    try expect(declaration.op == .Constant);
    return declaration.operands[2];
}

/// How many times `words` declares `capability`.
fn countCapability(words: []const u32, capability: Capability) Error!usize {
    var count: usize = 0;
    var reader: InstructionReader = try .init(words);
    while (try reader.next()) |instruction| {
        if (instruction.op == .Capability and instruction.operands[0] == @backingInt(capability)) {
            count += 1;
        }
    }
    return count;
}

/// The extensions `words` declares, in order, and whether every one comes after every capability.
fn expectExtensions(words: []const u32, expected: []const []const u8) !void {
    var found: usize = 0;
    var past_capabilities: bool = false;
    var reader: InstructionReader = try .init(words);
    while (try reader.next()) |instruction| {
        if (instruction.op != .Capability) {
            past_capabilities = true;
        } else {
            try expect(!past_capabilities);
        }
        if (instruction.op != .Extension) {
            continue;
        }
        try expect(found < expected.len);
        try expectEqualStrings(expected[found], literalString(instruction.operands).text);
        found += 1;
    }
    try expectEqual(expected.len, found);
}

test "spv_vulkan: cooperative-matrix placeholders become the device's matrices, bfloat16 or IEEE halves" {
    const gpa: Allocator = testing_allocator;
    const ids = PlaceholderModule;
    const module_words: []u32 = try assembleMatrixPlaceholders(gpa, false, .length_asked);
    defer gpa.free(module_words);
    // For bfloat16: the left factor's numbers a new 16-bit float of bfloat16's encoding, the sums' the f32; each
    // matrix's scope, rows, columns and use new constants; the capabilities and both extensions declared; the
    // decoration on the sums' placeholder gone; the ordinary array kept as it was.
    const bfloat16_words: []u32 = try legalize(gpa, module_words, .{ .matrix_halves = .bfloat16 });
    defer gpa.free(bfloat16_words);
    const left: Instruction = (try declarationOf(bfloat16_words, ids.left)).?;
    try expectEqual(Op.TypeCooperativeMatrixKHR, left.op);
    const half: Instruction = (try declarationOf(bfloat16_words, left.operands[1])).?;
    try expectEqual(Op.TypeFloat, half.op);
    try expectEqualSlices(u32, &.{ 16, 0 }, half.operands[1..]);
    try expect(half.start < left.start);
    try expectEqual(@as(u32, 3), try constantValueOf(bfloat16_words, left.operands[2]));
    try expectEqual(@as(u32, 16), try constantValueOf(bfloat16_words, left.operands[3]));
    try expectEqual(@as(u32, 16), try constantValueOf(bfloat16_words, left.operands[4]));
    try expectEqual(@as(u32, 0), try constantValueOf(bfloat16_words, left.operands[5]));
    const sums: Instruction = (try declarationOf(bfloat16_words, ids.sums)).?;
    try expectEqual(Op.TypeCooperativeMatrixKHR, sums.op);
    try expectEqual(ids.float32_type, sums.operands[1]);
    try expectEqual(@as(u32, 16), try constantValueOf(bfloat16_words, sums.operands[3]));
    try expectEqual(@as(u32, 8), try constantValueOf(bfloat16_words, sums.operands[4]));
    try expectEqual(@as(u32, 2), try constantValueOf(bfloat16_words, sums.operands[5]));
    const plain: Instruction = (try declarationOf(bfloat16_words, ids.plain)).?;
    try expectEqual(Op.TypeArray, plain.op);
    var bfloat16_module: Module = try .parse(gpa, bfloat16_words);
    defer bfloat16_module.deinit(gpa);
    try expect(bfloat16_module.decorationsOf(ids.sums).array_stride_start == null);
    try expectEqual(@as(usize, 1), try countCapability(bfloat16_words, .CooperativeMatrixKHR));
    try expectEqual(@as(usize, 1), try countCapability(bfloat16_words, .BFloat16TypeKHR));
    try expectEqual(@as(usize, 1), try countCapability(bfloat16_words, .BFloat16CooperativeMatrixKHR));
    try expectExtensions(bfloat16_words, &.{ "SPV_KHR_cooperative_matrix", "SPV_KHR_bfloat16" });
    // The new ids are past every old one, and the bound past them: the half type and five constants (3, 16, 0, 8, 2).
    try expectEqual(ids.bound + 6, bfloat16_words[3]);
    // For IEEE halves: a plain 16-bit float, `Float16`, and the cooperative-matrix extension alone.
    const float16_words: []u32 = try legalize(gpa, module_words, .{ .matrix_halves = .float16 });
    defer gpa.free(float16_words);
    const float16_left: Instruction = (try declarationOf(float16_words, ids.left)).?;
    const float16_half: Instruction = (try declarationOf(float16_words, float16_left.operands[1])).?;
    try expectEqualSlices(u32, &.{16}, float16_half.operands[1..]);
    try expectEqual(@as(usize, 1), try countCapability(float16_words, .Float16));
    try expectEqual(@as(usize, 0), try countCapability(float16_words, .BFloat16TypeKHR));
    try expectExtensions(float16_words, &.{"SPV_KHR_cooperative_matrix"});
    // A module with its own IEEE half: that type is the factors', not a second declaration of it.
    const with_half_words: []u32 = try assembleMatrixPlaceholders(gpa, true, .length_asked);
    defer gpa.free(with_half_words);
    const reused_words: []u32 = try legalize(gpa, with_half_words, .{ .matrix_halves = .float16 });
    defer gpa.free(reused_words);
    const reused_left: Instruction = (try declarationOf(reused_words, ids.left)).?;
    try expectEqual(ids.float16_type, reused_left.operands[1]);
    try expectEqual(ids.bound + 5, reused_words[3]);
    // For a device without cooperative matrices: refused, by name.
    try expectError(Error.CooperativeMatrixUnoffered, legalize(gpa, module_words, .{}));
    // A module with no cooperative-matrix instruction has no placeholders, whatever its arrays' lengths: kept whole.
    const unused_words: []u32 = try assembleMatrixPlaceholders(gpa, false, .none);
    defer gpa.free(unused_words);
    const unused_legal: []u32 = try legalize(gpa, unused_words, .{});
    defer gpa.free(unused_legal);
    try expectEqualSlices(u32, unused_words, unused_legal);
}

/// The first instruction of `words` with `op` whose operand at `operand_at` is `value` - a result id, or the pointer
/// an instruction without a result writes through - or null.
fn findInstruction(
    words: []const u32,
    op: Op,
    operand_at: usize,
    value: u32,
) Error!?Instruction {
    var reader: InstructionReader = try .init(words);
    while (try reader.next()) |instruction| {
        const operands: []const u32 = instruction.operands;
        const matches: bool = instruction.op == op and operands.len > operand_at and operands[operand_at] == value;
        if (matches) {
            return instruction;
        }
    }
    return null;
}

/// The ids of the module `assembleWorkgroupAccesses` writes.
const WorkgroupAccessModule = struct {
    const bound: u32 = 60;
    const uint32_type: u32 = 2;
    const float32_type: u32 = 3;
    const left_length: u32 = 10;
    const left: u32 = 11;
    const workgroup_pointer_type: u32 = 30;
    const function_pointer_type: u32 = 31;
    const tile: u32 = 32;
    const void_type: u32 = 33;
    const function_type: u32 = 34;
    const layout: u32 = 35;
    const stride: u32 = 36;
    const function: u32 = 40;
    const label: u32 = 41;
    const local: u32 = 42;
    const loaded: u32 = 43;
    const copied: u32 = 44;
    const local_value: u32 = 45;
    const matrix_value: u32 = 46;
};

/// What `assembleWorkgroupAccesses` writes wrong, if anything: a `Coherent` decoration on the tile, or a matrix load
/// from it without a stride.
const WorkgroupAccessDefect = enum { none, coherent_tile, matrix_load_without_stride };

/// A module with a cooperative matrix's placeholder - a 16 x 16 left factor - and a function that reaches a workgroup
/// variable, `tile`, every way the seventh adjustment rewrites: a load with no mask, a store with an alignment's, a
/// store through a copy of the pointer, a copy from the tile into a function variable, a matrix loaded from it and
/// stored to it with their stride - and a load of the function variable, which stays private.
fn assembleWorkgroupAccesses(gpa: Allocator, defect: WorkgroupAccessDefect) Error![]u32 {
    const ids = WorkgroupAccessModule;
    var assembler: Assembler = try .init(gpa, ids.bound);
    errdefer assembler.deinit(gpa);
    const workgroup: u32 = @backingInt(StorageClass.Workgroup);
    const function_class: u32 = @backingInt(StorageClass.Function);
    try assembler.add(gpa, .Capability, &.{@backingInt(Capability.Shader)});
    try assembler.add(gpa, .MemoryModel, &.{ 0, memory_model_glsl450 });
    if (defect == .coherent_tile) {
        try assembler.add(gpa, .Decorate, &.{ ids.tile, @backingInt(Decoration.Coherent) });
    }
    try assembler.add(gpa, .TypeInt, &.{ ids.uint32_type, 32, 0 });
    try assembler.add(gpa, .TypeFloat, &.{ ids.float32_type, 32 });
    try assembler.add(gpa, .Constant, &.{ ids.uint32_type, ids.left_length, 0xC0_1010 });
    try assembler.add(gpa, .TypeArray, &.{ ids.left, ids.float32_type, ids.left_length });
    try assembler.add(gpa, .Constant, &.{ ids.uint32_type, ids.layout, 0 });
    try assembler.add(gpa, .Constant, &.{ ids.uint32_type, ids.stride, 8 });
    try assembler.add(gpa, .TypePointer, &.{ ids.workgroup_pointer_type, workgroup, ids.uint32_type });
    try assembler.add(gpa, .TypePointer, &.{ ids.function_pointer_type, function_class, ids.uint32_type });
    try assembler.add(gpa, .Variable, &.{ ids.workgroup_pointer_type, ids.tile, workgroup });
    const function_type_op: Op = @fromBackingInt(33);
    const label_op: Op = @fromBackingInt(248);
    const return_op: Op = @fromBackingInt(253);
    const function_end_op: Op = @fromBackingInt(56);
    try assembler.add(gpa, .TypeVoid, &.{ids.void_type});
    try assembler.add(gpa, function_type_op, &.{ ids.function_type, ids.void_type });
    try assembler.add(gpa, .Function, &.{ ids.void_type, ids.function, 0, ids.function_type });
    try assembler.add(gpa, label_op, &.{ids.label});
    try assembler.add(gpa, .Variable, &.{ ids.function_pointer_type, ids.local, function_class });
    try assembler.add(gpa, .Load, &.{ ids.uint32_type, ids.loaded, ids.tile });
    try assembler.add(gpa, .Store, &.{ ids.tile, ids.loaded, MemoryAccess.aligned, 4 });
    try assembler.add(gpa, .CopyObject, &.{ ids.workgroup_pointer_type, ids.copied, ids.tile });
    try assembler.add(gpa, .Store, &.{ ids.copied, ids.loaded });
    try assembler.add(gpa, .Load, &.{ ids.uint32_type, ids.local_value, ids.local });
    try assembler.add(gpa, .CopyMemory, &.{ ids.local, ids.tile });
    const loads_without_stride: bool = defect == .matrix_load_without_stride;
    const matrix_load: []const u32 = if (loads_without_stride)
        &.{ ids.left, ids.matrix_value, ids.tile, ids.layout }
    else
        &.{ ids.left, ids.matrix_value, ids.tile, ids.layout, ids.stride };
    try assembler.add(gpa, .CooperativeMatrixLoadKHR, matrix_load);
    try assembler.add(gpa, .CooperativeMatrixStoreKHR, &.{ ids.tile, ids.matrix_value, ids.layout, ids.stride });
    try assembler.add(gpa, return_op, &.{});
    try assembler.add(gpa, function_end_op, &.{});
    return assembler.words.toOwnedSlice(gpa);
}

test "spv_vulkan: beside cooperative matrices, the Vulkan memory model - every workgroup access made non-private" {
    const gpa: Allocator = testing_allocator;
    const ids = WorkgroupAccessModule;
    const module_words: []u32 = try assembleWorkgroupAccesses(gpa, .none);
    defer gpa.free(module_words);
    const legal: []u32 = try legalize(gpa, module_words, .{ .matrix_halves = .bfloat16 });
    defer gpa.free(legal);
    // The memory model Vulkan's; its capability and its device scope's declared once each; at SPIR-V 1.5 no extension
    // of its own.
    const memory_model: Instruction = (try findInstruction(legal, .MemoryModel, 0, 0)).?;
    try expectEqual(memory_model_vulkan, memory_model.operands[1]);
    try expectEqual(@as(usize, 1), try countCapability(legal, .VulkanMemoryModel));
    try expectEqual(@as(usize, 1), try countCapability(legal, .VulkanMemoryModelDeviceScope));
    try expectExtensions(legal, &.{ "SPV_KHR_cooperative_matrix", "SPV_KHR_bfloat16" });
    const non_private: u32 = MemoryAccess.non_private_pointer;
    // A load with no mask: a mask of its own.
    const load: Instruction = (try findInstruction(legal, .Load, 1, ids.loaded)).?;
    try expectEqualSlices(u32, &.{ ids.uint32_type, ids.loaded, ids.tile, non_private }, load.operands);
    // A store with an alignment's mask: the bit beside it, the alignment's literal after it as it was.
    const aligned_store: Instruction = (try findInstruction(legal, .Store, 0, ids.tile)).?;
    const aligned_and_non_private: u32 = MemoryAccess.aligned | non_private;
    try expectEqualSlices(u32, &.{ ids.tile, ids.loaded, aligned_and_non_private, 4 }, aligned_store.operands);
    // A store through a copy of the pointer.
    const copied_store: Instruction = (try findInstruction(legal, .Store, 0, ids.copied)).?;
    try expectEqualSlices(u32, &.{ ids.copied, ids.loaded, non_private }, copied_store.operands);
    // The function variable's load stays private, as written.
    const local_load: Instruction = (try findInstruction(legal, .Load, 1, ids.local_value)).?;
    try expectEqualSlices(u32, &.{ ids.uint32_type, ids.local_value, ids.local }, local_load.operands);
    // A copy from the tile: one mask, which holds for both sides.
    const copy: Instruction = (try findInstruction(legal, .CopyMemory, 0, ids.local)).?;
    try expectEqualSlices(u32, &.{ ids.local, ids.tile, non_private }, copy.operands);
    // The matrix's load and store: the mask after the stride.
    const matrix_load: Instruction = (try findInstruction(legal, .CooperativeMatrixLoadKHR, 1, ids.matrix_value)).?;
    const load_operands = [_]u32{ ids.left, ids.matrix_value, ids.tile, ids.layout, ids.stride, non_private };
    try expectEqualSlices(u32, &load_operands, matrix_load.operands);
    const matrix_store: Instruction = (try findInstruction(legal, .CooperativeMatrixStoreKHR, 0, ids.tile)).?;
    const store_operands = [_]u32{ ids.tile, ids.matrix_value, ids.layout, ids.stride, non_private };
    try expectEqualSlices(u32, &store_operands, matrix_store.operands);
    // Refused, by name: a `Coherent` decoration beside the matrices; a matrix loaded from the tile without a stride.
    const coherent_words: []u32 = try assembleWorkgroupAccesses(gpa, .coherent_tile);
    defer gpa.free(coherent_words);
    try expectError(Error.MemoryModelUnsupported, legalize(gpa, coherent_words, .{ .matrix_halves = .bfloat16 }));
    const strideless_words: []u32 = try assembleWorkgroupAccesses(gpa, .matrix_load_without_stride);
    defer gpa.free(strideless_words);
    const strideless_legal: Error![]u32 = legalize(gpa, strideless_words, .{ .matrix_halves = .bfloat16 });
    try expectError(Error.MatrixAccessWithoutStride, strideless_legal);
}

test "spv_vulkan: a subgroup built-in declares GroupNonUniform; a module without placeholders keeps its words" {
    const gpa: Allocator = testing_allocator;
    var assembler: Assembler = try .init(gpa, 10);
    defer assembler.deinit(gpa);
    try assembler.add(gpa, .Capability, &.{@backingInt(Capability.Shader)});
    try assembler.add(gpa, .MemoryModel, &.{ 0, 1 });
    try assembler.add(gpa, .Decorate, &.{ 5, @backingInt(Decoration.BuiltIn), @backingInt(BuiltIn.SubgroupId) });
    try assembler.add(gpa, .TypeInt, &.{ 2, 32, 0 });
    try assembler.add(gpa, .TypePointer, &.{ 3, @backingInt(StorageClass.Input), 2 });
    try assembler.add(gpa, .Variable, &.{ 3, 5, @backingInt(StorageClass.Input) });
    const legal: []u32 = try legalize(gpa, assembler.words.items, .{ .matrix_halves = .bfloat16 });
    defer gpa.free(legal);
    try expectEqual(@as(usize, 1), try countCapability(legal, .GroupNonUniform));
    try expectExtensions(legal, &.{});
    // The compiler's fragment shader, legalized for a device with cooperative matrices: as for one without.
    const without_matrices: []u32 = try legalize(gpa, &depth_fs_words, .{});
    defer gpa.free(without_matrices);
    const with_matrices: []u32 = try legalize(gpa, &depth_fs_words, .{ .matrix_halves = .bfloat16 });
    defer gpa.free(with_matrices);
    try expectEqualSlices(u32, without_matrices, with_matrices);
}

test "spv_vulkan: the placeholders' encoding is kompute's - the same lengths decode to the same matrices" {
    // `kompute.matrixPlaceholderLength`'s test encodes these three; this file's copy must read them back.
    const left: MatrixPlaceholders.Matrix = MatrixPlaceholders.decode(0xC0_1010).?;
    try expectEqual(MatrixPlaceholders.Matrix{ .use = 0, .rows = 16, .columns = 16 }, left);
    const right: MatrixPlaceholders.Matrix = MatrixPlaceholders.decode(0xC1_1010).?;
    try expectEqual(MatrixPlaceholders.Matrix{ .use = 1, .rows = 16, .columns = 16 }, right);
    const sums: MatrixPlaceholders.Matrix = MatrixPlaceholders.decode(0xC2_1008).?;
    try expectEqual(MatrixPlaceholders.Matrix{ .use = 2, .rows = 16, .columns = 8 }, sums);
    // Ordinary lengths, and a fourth use, are no matrix.
    try expect(MatrixPlaceholders.decode(64) == null);
    try expect(MatrixPlaceholders.decode(0xC3_1010) == null);
    try expect(MatrixPlaceholders.decode(0xC0_0010) == null);
}

test "spv_vulkan: stage C1 dual-source blend_src_1 output promoted to Location 0 Index 0/1" {
    const gpa: Allocator = testing_allocator;
    var assembler: Assembler = try .init(gpa, 16);
    defer assembler.deinit(gpa);
    try assembler.add(gpa, .Capability, &.{@backingInt(Capability.Shader)});
    try assembler.add(gpa, .MemoryModel, &.{ 0, 1 });
    // EntryPoint Fragment %10 "main" %6 %7
    try assembler.add(gpa, .EntryPoint, &.{ @backingInt(ExecutionModel.Fragment), 10, 0x6e69616d, 0, 6, 7 });
    try assembler.add(gpa, .Name, &.{ 6, 0x6f6c6f63, 0x00000072 }); // "color"
    try assembler.add(gpa, .Name, &.{ 7, 0x6e656c62, 0x72735f64, 0x00315f63 }); // "blend_src_1"
    try assembler.add(gpa, .Decorate, &.{ 6, @backingInt(Decoration.Location), 0 });
    try assembler.add(gpa, .Decorate, &.{ 7, @backingInt(Decoration.Location), 1 });
    try assembler.add(gpa, .TypeFloat, &.{ 2, 32 });
    try assembler.add(gpa, .TypeVector, &.{ 3, 2, 4 });
    try assembler.add(gpa, .TypePointer, &.{ 4, @backingInt(StorageClass.Output), 3 });
    try assembler.add(gpa, .Variable, &.{ 4, 6, @backingInt(StorageClass.Output) });
    try assembler.add(gpa, .Variable, &.{ 4, 7, @backingInt(StorageClass.Output) });

    const legal: []u32 = try legalize(gpa, assembler.words.items, .{});
    defer gpa.free(legal);
    var parsed: Module = try .parse(gpa, legal);
    defer parsed.deinit(gpa);

    const dec0: Decorations = parsed.decorations.get(6).?;
    const dec1: Decorations = parsed.decorations.get(7).?;
    try expectEqual(@as(?u32, 0), dec0.location);
    try expectEqual(@as(?u32, 0), dec0.index);
    try expectEqual(@as(?u32, 0), dec1.location);
    try expectEqual(@as(?u32, 1), dec1.index);
}
