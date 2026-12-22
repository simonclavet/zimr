//! zimrnum_ref - regenerate the reference table in the zimrnum tutorial from the source.
//!
//! `src/zimrnum.zig` carries a test that compares the tutorial's reference table against its own
//! public surface and fails the build if either has an entry the other lacks. That test is worth
//! having, but it makes a hand-maintained table of a hundred-plus rows a standing hazard: every
//! new declaration is a build failure until someone types the row correctly.
//!
//!     zig build zimrnum-ref
//!
//! The tool reads every `pub fn` and `pub const` out of the source, pairs each with a note from
//! the table below, and rewrites the rows between the reference table's header and its closing
//! tag. The only way it can now fail is a declaration with no note - which it reports by name.
//!
//! Zig rather than a script, for the reason `doc_sync.zig` states: tooling in this tree is Zig.
//! The notes live in this file rather than beside it because a data file in a second format is a
//! second thing to keep in sync, and this table is only ever read by this program.

const std = @import("std");
const cli = @import("cli");

const Allocator = std.mem.Allocator;
const allocPrint = std.fmt.allocPrint;
const Io = std.Io;
const ArenaAllocator = std.heap.ArenaAllocator;
const indexOf = std.mem.indexOf;
const indexOfPos = std.mem.indexOfPos;
const indexOfScalar = std.mem.indexOfScalar;
const indexOfScalarPos = std.mem.indexOfScalarPos;
const trim = std.mem.trim;
const parseInt = std.fmt.parseInt;
const ArrayList = std.ArrayList;
const eql = std.mem.eql;
const startsWith = std.mem.startsWith;
const endsWith = std.mem.endsWith;

/// One library this tool documents.
const Library = struct {
    /// The name its callers import it under (`zn` in `zn.matmul(...)`). A page's code blocks are matched on
    /// `<alias>.`: each such call is checked against this library's declarations and folded from its source.
    alias: []const u8,
    /// Its source. Every public declaration and public method becomes a row of its page's reference table.
    source_path: []const u8,
    /// The tutorial page that holds its reference table.
    page_path: []const u8,
    /// The sweep: every `Case` names a kernel and calls exactly one `<alias>.` function, which is how a function's
    /// GPU status is derived rather than declared. Null for a library without one.
    sweep_path: ?[]const u8 = null,
};

/// The libraries documented, each with its own page. A page's examples may call any of them.
const libraries = [_]Library{
    .{
        .alias = "zn",
        .source_path = "src/zimrnum.zig",
        .page_path = "src/notes/tutorials/zimrnum-tutorial.html",
        .sweep_path = "examples/zimrnum_field/zimrnum_field.zig",
    },
    .{
        .alias = "zrl",
        .source_path = "src/zimrrl.zig",
        .page_path = "src/notes/tutorials/zimrrl-tutorial.html",
    },
};

/// The row that opens the reference table. Rows are rewritten between this and the next `</table>`.
const table_header: []const u8 =
    "<tr><th>Declaration</th><th>Signature</th><th>GPU</th><th>Notes</th></tr>";

const Note = struct { name: []const u8, text: []const u8 };

/// One line per public declaration. A name appearing twice in the source - `init` belongs to both
/// `Rng` and `Ctx` - takes one note covering both, because the signature column already
/// distinguishes them. Where the owners' claims really differ - `exp` the elementwise function and
/// `exp` the graph node - the method's note is keyed by its owner, `Graph.exp`, and the bare name
/// keeps the other (`noteFor`).
const notes = [_]Note{
    .{ .name = "Error", .text = "One error set for the whole library." },
    .{ .name = "isFloat", .text = "True for f16, f32, f64." },
    .{ .name = "requireFloat", .text = "Compile-time guard; fails at the call site with the offending type named." },
    .{
        .name = "requireNumeric",
        .text = "Integers welcome. Only where the widening is TESTED at both widths.",
    },
    .{
        .name = "requireInt",
        .text = "Whole numbers only.",
    },
    .{
        .name = "polyakUpdate",
        .text = "Affine, not lerp: `follow = 1` is an exact copy. Not called `tau`.",
    },
    .{
        .name = "cartpoleStep",
        .text = "Pure: state in, next state out.",
    },
    .{
        .name = "cartpoleStepBatch",
        .text = "A LOOP over the scalar step - one definition, and the GPU twin is free.",
    },
    .{ .name = "cartpoleReset", .text = "Separate from the step, which removes two flags." },
    .{ .name = "Falloff", .text = "How tolerance falls off outside its band: gaussian, quadratic or linear." },
    .{ .name = "Tolerance", .text = "Band, margin, falloff and value at the margin; dm_control's defaults." },
    .{ .name = "tolerance", .text = "1 inside a band, a falloff outside it: dm_control's rewards.tolerance." },
    .{ .name = "HeadTerms", .text = "One dynamics head's logits and its reward and value terms, in WorldModelLoss." },
    .{ .name = "not_a_candidate", .text = "Mppi.chosen_rows' entry for a choice that is no candidate (the mean)." },
    .{ .name = "PlanObjective", .text = "A plan's score: final (BMPC) or the mean over prefixes (EfficientTDMPC)." },
    .{
        .name = "planObjectiveWeightsOver",
        .text = "The same weights for steps that span several decisions each; null spans give planObjectiveWeights.",
    },
    .{ .name = "planObjectiveWeights", .text = "The weights an objective puts on each step's reward and value." },
    .{ .name = "cartpoleBalanceReward", .text = "DMC's dense cartpole balance reward, on this cartpole's state." },
    .{ .name = "CartpoleState", .text = "Four NAMED fields, not four positions in a tensor." },
    .{ .name = "CartpoleStep", .text = "state, reward, failed - not rd[0] and rd[1]." },
    .{ .name = "Push", .text = "left or right." },
    .{
        .name = "categorical",
        .text = "One draw per sample. The max is subtracted, so logits of 800 work.",
    },
    .{
        .name = "boundedIndex",
        .text = "Uniform without the modulo bias every tutorial ships.",
    },
    .{ .name = "affine", .text = "a * gain + offset: every scalar add, subtract, multiply, divide." },
    .{
        .name = "divFloor",
        .text = "-7/2 is -4. `div` stays float-only so integers must choose.",
    },
    .{ .name = "divTrunc", .text = "-7/2 is -3. Both are correct; the caller says which." },
    .{ .name = "divCeil", .text = "Rounds up. What you want when sizing a buffer." },
    .{
        .name = "divExact",
        .text = "Refuses to round. @divExact is UNDEFINED when inexact; this errors.",
    },
    .{ .name = "mod", .text = "Sign follows the DIVISOR: -7 mod 3 is 2. Use this to wrap an index." },
    .{
        .name = "logSoftmaxRows",
        .text = "Never forms the softmax: a value 90 below the max gives -90, not -inf.",
    },
    .{
        .name = "compareScalar",
        .text = "Every comparison with a scalar, as one function.",
    },
    .{ .name = "Comparison", .text = "Named, so the call site reads as a sentence." },
    .{
        .name = "logicalAnd",
        .text = "NOT bitwiseAnd: 2 & 1 is 0, logicalAnd(2, 1) is 1.",
    },
    .{ .name = "logicalOr", .text = "One where either is nonzero." },
    .{ .name = "logicalXor", .text = "One where exactly one is nonzero." },
    .{
        .name = "resolveInferredShape",
        .text = "The -1 dimension. Two of them, any other negative, or a non-divisor: error.",
    },
    .{ .name = "swapaxes", .text = "A VIEW - the strides trade places, no data moves." },
    .{
        .name = "stack",
        .text = "A NEW axis, so rank grows. concat grows an EXISTING axis - the usual mixup.",
    },
    .{
        .name = "shiftRows",
        .text = "The vacated rows are MISSING, not zero - zero would read as no change.",
    },
    .{
        .name = "rollingMean",
        .text = "A partial window is MISSING. Averaging what is there looks artificially smooth.",
    },
    .{
        .name = "rfftfreq",
        .text = "What frequency each bin IS. Without it a spectrum is unlabelled numbers.",
    },
    .{
        .name = "trapz",
        .text = "ENDPOINTS count half - they belong to one interval, interiors to two.",
    },
    .{
        .name = "trapzCoords",
        .text = "Uneven spacing. A non-increasing x is refused, not silently negative area.",
    },
    .{
        .name = "PerClass",
        .text = "precision, recall, f1 AND support - support tells a measured 0 from a blank.",
    },
    .{
        .name = "perClassMetrics",
        .text = "Precision is a COLUMN sum, recall a ROW sum. F1 is the harmonic mean.",
    },
    .{
        .name = "histogramEdges",
        .text = "n bins have n+1 edges. The last is set exactly, not computed.",
    },
    .{
        .name = "astype",
        .text = "Truncates toward zero. Out of range is an ERROR: Zig @intFromFloat is UB.",
    },
    .{ .name = "zeros", .text = "alloc leaves GARBAGE - the common case gets a name." },
    .{ .name = "ones", .text = "As zeros, filled with one." },
    .{ .name = "full", .text = "As zeros, filled with a value." },
    .{
        .name = "fullLike",
        .text = "Shaped like another. Writing a shape twice is how two drift apart.",
    },
    .{ .name = "zerosLike", .text = "Shaped like another, zero." },
    .{ .name = "onesLike", .text = "Shaped like another, one." },
    .{ .name = "eye", .text = "Identity, RECTANGULAR allowed - numpy does and it is useful." },
    .{ .name = "EndPoint", .text = "include or exclude. Required: the wrong one is off by one." },
    .{
        .name = "arange",
        .text = "Stop EXCLUDED, as numpy, Python range and Zig 0..n all agree.",
    },
    .{
        .name = "linspace",
        .text = "Endpoint NAMED, and the last value is set exactly rather than computed.",
    },
    .{ .name = "item", .text = "The one value of a one-element tensor. Refuses anything else." },
    .{ .name = "Extreme", .text = "largest or smallest, comptime - one branch, not a test." },
    .{
        .name = "argExtreme",
        .text = "FLAT index over the whole tensor. Ties go to the first, as numpy.",
    },
    .{
        .name = "all",
        .text = "Empty is TRUE - forced by all(a ++ b) == all(a) and all(b).",
    },
    .{ .name = "any", .text = "Empty is FALSE, by the same argument on `or`." },
    .{ .name = "countNonzero", .text = "A usize: a count is not in the tensor units." },
    .{
        .name = "nanSum",
        .text = "A separate NAME, not a flag - sumAll propagating a NaN is useful.",
    },
    .{ .name = "nanMean", .text = "NaN when every element is one. Series returns null." },
    .{ .name = "rem", .text = "Sign follows the DIVIDEND: -7 rem 3 is -1." },
    .{ .name = "bitwiseAnd", .text = "Bit by bit. Integer-only, checked at the front door." },
    .{ .name = "bitwiseOr", .text = "Bit by bit." },
    .{ .name = "bitwiseXor", .text = "Bit by bit." },
    .{
        .name = "bitwiseNot",
        .text = "Flips every bit: ~5 is -6. NOT logicalNot, which asks if it was zero.",
    },
    .{ .name = "logicalNot", .text = "One where the input was zero." },
    .{
        .name = "shiftLeft",
        .text = "An over-shift is a DomainError, not Zig's undefined behaviour.",
    },
    .{ .name = "shiftRight", .text = "Arithmetic when signed, so -8 >> 1 is -4." },
    .{ .name = "lowest", .text = "The value that loses every >. -inf for floats, minInt for ints." },
    .{ .name = "highest", .text = "The mirror of lowest." },
    .{ .name = "Ddof", .text = "population or sample." },
    .{ .name = "divisor", .text = "Returns null where the divisor is undefined." },
    .{ .name = "approxEqAbs", .text = "Absolute tolerance. NaN equals nothing." },
    .{ .name = "Rng", .text = "Counter-based. A draw is a pure function of (seed, index)." },
    .{
        .name = "init",
        .text = "Construct: Rng.init(seed), Ctx.init(gpa, seed), and each layer's, network's, planner's and " ++
            "policy's init.",
    },
    .{ .name = "split", .text = "A derived generator from a label." },
    .{ .name = "bits", .text = "Raw 32-bit draw, stream 0." },
    .{ .name = "unitFloat", .text = "[0, 1) with the full mantissa of T." },
    .{ .name = "uniform", .text = "[low, high)." },
    .{ .name = "normal", .text = "Box&ndash;Muller. Its own streams." },
    .{ .name = "intBelow", .text = "[0, bound), unbiased. 0 when bound is 0." },
    .{ .name = "fillUniform", .text = "Indices 0..out.len." },
    .{ .name = "fillNormal", .text = "Indices 0..out.len." },
    .{ .name = "Ctx", .text = "{ gpa, rng } &mdash; what a call carries." },
    .{ .name = "derive", .text = "Same allocator, independent stream." },
    .{ .name = "open", .text = "Caller closes it." },
    .{ .name = "close", .text = "Frees the arena and everything in it. Once." },
    .{ .name = "allocator", .text = "Stable across copies of the scope." },
    .{ .name = "reset", .text = "Frees contents, retains capacity." },
    .{ .name = "max_rank", .text = "6." },
    .{ .name = "Tensor", .text = "A view of T-typed storage. Owns nothing." },
    .{
        .name = "Walk",
        .text = "Every position of a shape, in order. Replaces a five-line pattern written 48 times.",
    },
    .{ .name = "over", .text = "Start a Walk over a shape." },
    .{ .name = "next", .text = "The next position, or null." },
    .{
        .name = "Walk2",
        .text = "Two shapes of equal size stepped together: the ranks may differ.",
    },
    .{ .name = "Pair", .text = "The two positions of one Walk2 step." },
    .{ .name = "alloc", .text = "Dense row-major. The caller frees .data." },
    .{ .name = "fromSlice", .text = "Extents must multiply to exactly data.len." },
    .{ .name = "size", .text = "Total elements addressed." },
    .{ .name = "isContiguous", .text = "Ask before walking memory linearly." },
    .{ .name = "flatIndex", .text = "base + &Sigma; stride&middot;index." },
    .{ .name = "at", .text = "Bounds-checked read." },
    .{
        .name = "offsetOf",
        .text = "No error: for a coordinate whose rank and bounds you already know.",
    },
    .{
        .name = "at2",
        .text = "Rank named, so NO error: the bounds check is Zig's, where Zig puts it.",
    },
    .{ .name = "setAt2", .text = "The mirror of at2." },
    .{ .name = "at1", .text = "Rank-1 read, error-free." },
    .{ .name = "setAt1", .text = "Rank-1 write, error-free." },
    .{ .name = "setAt", .text = "Bounds-checked write." },
    .{ .name = "fill", .text = "Handles strided views, not only dense ones." },
    .{ .name = "reshape", .text = "Contiguous only; same element count." },
    .{ .name = "isAliased", .text = "True when a stretched axis has extent &gt; 1. Blocks writes." },
    .{ .name = "broadcastTo", .text = "Stretches with stride 0. Read-only in practice." },
    .{ .name = "slice", .text = "A window. Shares storage." },
    .{ .name = "permute", .text = "Reorders axes. order must be a permutation." },
    .{ .name = "squeeze", .text = "Removes a size-1 axis." },
    .{ .name = "unsqueeze", .text = "Inserts a size-1 axis." },
    .{ .name = "flatten", .text = "Rank-1 view. Contiguous only." },
    .{ .name = "Tensor.moveAxis", .text = "The other axes keep their order." },
    .{ .name = "transpose", .text = "Exchanges two axes." },
    .{
        .name = "Graph.slice",
        .text = "Differentiable. The backward is a SCATTER: unread rows get zero.",
    },
    .{ .name = "Graph.concat", .text = "Differentiable. The backward is the slice, read backwards." },
    .{ .name = "broadcastShape", .text = "The NumPy rule. Returns the rank." },
    .{ .name = "map", .text = "Unary elementwise with a comptime function." },
    .{ .name = "zip", .text = "Binary elementwise. Broadcasts both inputs to out." },
    .{ .name = "add", .text = "" },
    .{ .name = "sub", .text = "" },
    .{ .name = "mul", .text = "Elementwise, not a matrix product." },
    .{ .name = "div", .text = "Float only." },
    .{ .name = "scale", .text = "Runtime factor, so not a zip." },
    .{ .name = "minimum", .text = "min is a reserved word." },
    .{ .name = "maximum", .text = "" },
    .{ .name = "greater", .text = "1 or 0 in T, not a bool tensor." },
    .{ .name = "less", .text = "" },
    .{ .name = "equal", .text = "Exact equality, no built-in epsilon." },
    .{ .name = "clamp", .text = "" },
    .{ .name = "lerp", .text = "Exact at both endpoints." },
    .{ .name = "sqrt", .text = "NaN below zero." },
    .{ .name = "log", .text = "NaN below zero, &minus;inf at zero." },
    .{ .name = "exp", .text = "" },
    .{ .name = "abs", .text = "" },
    .{ .name = "neg", .text = "" },
    .{ .name = "square", .text = "Exact, unlike pow(a,2)." },
    .{ .name = "tanRad", .text = "" },
    .{
        .name = "sinTurns",
        .text = "Argument in TURNS. Every quarter turn exact; whole turns exactly zero.",
    },
    .{ .name = "cosTurns", .text = "As sinTurns, a quarter turn ahead." },
    .{ .name = "tanTurns", .text = "INFINITE at 0.25 and 0.75: in turns the pole is reachable." },
    .{ .name = "asinRad", .text = "CLAMPS outside [-1,1] &mdash; zm's choice. See its note." },
    .{ .name = "acosRad", .text = "Clamps, like asin." },
    .{ .name = "atanRad", .text = "" },
    .{ .name = "sinh", .text = "By identity, so CPU and GPU compute the same expression." },
    .{ .name = "cosh", .text = "" },
    .{ .name = "asinh", .text = "Inverse hyperbolic sine." },
    .{ .name = "acosh", .text = "Inverse hyperbolic cosine; NaN below 1." },
    .{ .name = "atanh", .text = "Inverse hyperbolic tangent; NaN outside (-1,1)." },
    .{ .name = "rsqrt", .text = "NaN below zero." },
    .{ .name = "pow", .text = "exp(b&middot;log a). NaN for a negative base." },
    .{ .name = "exp2", .text = "2&#8319;. Named by the correspondence gate on its first run." },
    .{ .name = "log2", .text = "" },
    .{ .name = "log10", .text = "" },
    .{ .name = "expm1", .text = "exp(x) &minus; 1, without extra precision near zero." },
    .{ .name = "log1p", .text = "log(1 + x), likewise." },
    .{ .name = "cbrt", .text = "Defined for negatives: sign(x)&middot;|x|^(1/3)." },
    .{ .name = "notEqual", .text = "" },
    .{ .name = "greaterEqual", .text = "" },
    .{ .name = "lessEqual", .text = "" },
    .{ .name = "reciprocal", .text = "Infinite at zero on both backends." },
    .{ .name = "floor", .text = "" },
    .{ .name = "ceil", .text = "" },
    .{ .name = "trunc", .text = "Toward zero." },
    .{ .name = "round", .text = "Half away from zero." },
    .{ .name = "sign", .text = "Zero maps to zero." },
    .{ .name = "sinRad", .text = "" },
    .{ .name = "cosRad", .text = "" },
    .{ .name = "atan2Rad", .text = "Argument order is (y, x)." },
    .{ .name = "hypot", .text = "" },
    .{ .name = "relu", .text = "" },
    .{ .name = "sigmoid", .text = "" },
    .{ .name = "tanh", .text = "" },
    .{ .name = "gelu", .text = "tanh approximation." },
    .{
        .name = "Graph.exp",
        .text = "On the tape. Unlocks compositions, but see softplus for one it cannot.",
    },
    .{ .name = "Graph.log", .text = "On the tape. The backward needs the INPUT, not the output." },
    .{
        .name = "Graph.softplus",
        .text = "Its OWN node: log(1+exp(x)) overflows at x=89 in f32. Backward is sigmoid.",
    },
    .{
        .name = "Graph.elu",
        .text = "A real node: a branch is not a composition. Backward reads the INPUT.",
    },
    .{ .name = "Graph.mish", .text = "x * tanh(softplus(x)) - a composition once softplus is a node." },
    .{ .name = "softplus", .text = "Returns x above 20, on both backends." },
    .{ .name = "mish", .text = "x tanh(softplus(x)) with one exponential: tanh(softplus(x)) = n / (n + 2)." },
    .{ .name = "silu", .text = "x&middot;sigmoid(x), also called swish." },
    .{ .name = "leakyRelu", .text = "The slope has no default." },
    .{ .name = "elu", .text = "Continuous at zero for any alpha." },
    .{ .name = "reluGrad", .text = "Takes the forward input." },
    .{ .name = "sigmoidGrad", .text = "Takes the forward output." },
    .{ .name = "tanhGrad", .text = "Takes the forward output." },
    .{ .name = "sgdStep", .text = "Pass weight as out for in place." },
    .{ .name = "sgdMomentum", .text = "velocity updated in place. momentum 0 equals sgdStep." },
    .{
        .name = "adamStep",
        .text = "moment and velocity updated in place. step is 1-based, for the bias correction.",
    },
    .{ .name = "adamWStep", .text = "Decay applied to the WEIGHT, not the gradient." },
    .{ .name = "rmspropStep", .text = "Adam without the first moment or bias correction." },
    .{ .name = "adagradStep", .text = "Never forgets, so the rate only shrinks." },
    .{ .name = "clipByValue", .text = "Elementwise, so it CHANGES direction. See clipByNorm." },
    .{ .name = "cosineLearningRate", .text = "base down to lowest, steepest in the middle." },
    .{ .name = "warmupLearningRate", .text = "Linear ramp. 0 at step 0, base at step warmup." },
    .{ .name = "stepLearningRate", .text = "A staircase: flat, then a drop." },
    .{ .name = "exponentialLearningRate", .text = "base * exp(-decay * step)." },
    .{ .name = "Adam", .text = "Hyperparameters, defaulting to the paper's values." },
    .{ .name = "clipByNorm", .text = "Scales the whole tensor. Returns the norm before clipping." },
    .{ .name = "gradient", .text = "Central inside, one-sided at the ends." },
    .{ .name = "trapezoid", .text = "Exact for any straight line." },
    .{ .name = "interp", .text = "Clamps outside the range rather than extrapolating." },
    .{ .name = "ComplexNumber", .text = "extern, so an array is interleaved re/im." },
    .{ .name = "magnitude", .text = "" },
    .{ .name = "dft", .text = "O(n&sup2;), any length. The reference `fft` is checked against." },
    .{ .name = "fft", .text = "Radix-2, in place, power-of-two. 630&times; faster than dft at 4096." },
    .{ .name = "ifft", .text = "The whole 1/n lives here." },
    .{ .name = "fftFreq", .text = "Second half is negative frequencies." },
    .{
        .name = "rfft",
        .text = "Real input, n/2 + 1 bins. Half the transform, not a full one halved.",
    },
    .{
        .name = "imdctDirect",
        .text = "O(N&sup2;), any N: 2N samples from N coefficients. The reference `imdct` is checked against.",
    },
    .{
        .name = "imdct",
        .text = "N a power of two: a DCT-IV through one N/2-point fft, unfolded. " ++
            "Overlapped blocks give back N/2 times the signal.",
    },
    .{ .name = "ConvMode", .text = "full, same, valid. Each is a window onto full." },
    .{ .name = "outputLen", .text = "Outputs a mode produces. `length` is reserved." },
    .{ .name = "convolve", .text = "Flips the kernel." },
    .{ .name = "correlate", .text = "Does not flip the kernel." },
    .{ .name = "magic", .text = "Six bytes. A wrong file is refused, not misread." },
    .{ .name = "format_version", .text = "Bumped when a layout change would be misread, not rejected." },
    .{ .name = "DType", .text = "One byte. An f32 file read as f64 is refused." },
    .{ .name = "of", .text = "The tag for a float type." },
    .{ .name = "byteWidth", .text = "Derived from the tag: 1 &lt;&lt; (tag &amp; 0xf)." },
    .{
        .name = "Categorical",
        .text = "A TYPE so sample, logProb and entropy share one normalisation.",
    },
    .{
        .name = "DiagGaussian",
        .text = "log_std, not std: exp makes it positive free, and a clamp would zero its gradient.",
    },
    .{
        .name = "logProb",
        .text = "Via logSoftmax, not log(softmax) - a confident policy underflows the naive form.",
    },
    .{
        .name = "entropy",
        .text = "An exploration bonus. A Gaussian's does not depend on its mean.",
    },
    .{
        .name = "SquashedGaussian",
        .text = "tanh into (-1,1). The correction via softplus, or it is -inf when saturated.",
    },
    .{ .name = "log_std_min", .text = "Clamped in BOTH sample and logProb, from one constant." },
    .{
        .name = "CriticAggregate",
        .text = "One knob covers TD3, SAC, DroQ, REDQ and CrossQ. A SLICE, not a pair.",
    },
    .{
        .name = "aggregateCritics",
        .text = "A minimum of unbiased estimates is biased DOWN, and that is deliberate.",
    },
    .{
        .name = "randomSubset",
        .text = "REDQ's M of N, re-drawn so the pessimism is not systematic.",
    },
    .{
        .name = "sacTarget",
        .text = "The entropy term is what makes it SAC and not TD3.",
    },
    .{ .name = "alpha", .text = "exp(log_alpha) - the coefficient itself." },
    .{
        .name = "Temperature",
        .text = "log_alpha is the parameter: a clamp on alpha zeroes its own gradient.",
    },
    .{
        .name = "ouCorrelation",
        .text = "rho = exp(-dt / tau) of Ornstein-Uhlenbeck noise: 0 is fresh noise every step, 1 one draw kept.",
    },
    .{
        .name = "ouStep",
        .text = "e = rho e + sqrt(1 - rho^2) xi, the draws the caller's. Stays N(0, 1) - only correlated in time.",
    },
    .{
        .name = "ActionSynergies",
        .text = "A few action directions fitted by SVD about ZERO, not the mean: zero coefficients stay no correction.",
    },
    .{ .name = "count", .text = "ActionSynergies: how many synergies." },
    .{ .name = "actionWidth", .text = "ActionSynergies: how many actions each synergy spans." },
    .{
        .name = "FlowPolicy",
        .text = "An action made from noise by K Euler steps along a learned velocity. Several modes, where a " ++
            "Gaussian has one.",
    },
    .{
        .name = "inputWidth",
        .text = "FlowPolicy: the velocity network's input width - condition, action, 2 x time_frequencies.",
    },
    .{
        .name = "timeFeatures",
        .text = "FlowPolicy: t as sin and cos of pi f t, f = 1, 2, 4, ... Half a cycle at the lowest, so t = 0 " ++
            "and t = 1 differ.",
    },
    .{ .name = "velocityInputs", .text = "FlowPolicy: the velocity network's input rows, [condition | x | time]." },
    .{ .name = "velocityAt", .text = "FlowPolicy: the velocity network on a graph, at velocityInputs' rows." },
    .{
        .name = "pathPointsAndVelocities",
        .text = "FlowPolicy: x_t = (1 - t) x_0 + t a on each straight path, and its velocity there, a - x_0.",
    },
    .{
        .name = "flowMatchingLoss",
        .text = "FlowPolicy: mean |v(c, x_t, t) - (a - x_0)|^2 - the flow learning to carry noise onto the actions.",
    },
    .{
        .name = "drawLosses",
        .text = "FlowPolicy: each action's flow matching loss averaged over its draws - FPO's stand-in for -log p.",
    },
    .{
        .name = "flowDpgTargets",
        .text = "FlowPolicy: FlowDPG's target - the path's velocity, stepped against the cost's gradient by a " ++
            "share of the flow's own motion.",
    },
    .{
        .name = "flowPathPoint",
        .text = "The straight path's point (1 - t) noise + t clean: the noise at 0, the clean at 1.",
    },
    .{
        .name = "xPredictionStep",
        .text = "An x-predicted flow's Euler step from t to t', as an interpolation: a step to 1 lands on the " ++
            "prediction bit for bit.",
    },
    .{
        .name = "xPredictionTarget",
        .text = "The prediction a step from t to t' needs to land on a given point - the step solved for it: the " ++
            "shortcut's target.",
    },
    .{
        .name = "flowTimeFeatures",
        .text = "t as [sin, cos](pi 2^p t) for each pair p - FlowPolicy's time input and the kit's kernel, on the CPU.",
    },
    .{
        .name = "FlowTimeDraw",
        .text = "How a flow time is drawn, by name: uniform, a tracking share near 1, or logit-normal (DynaFlow+'s " ++
            "F6).",
    },
    .{ .name = "FlowTimeDraw.draw", .text = "The flow time at an index of an rng's draws: one number in [0, 1]." },
    .{
        .name = "DiscDetour",
        .text = "DynaFlow+'s toy world: a point moved by its acceleration, and two takes round a disc from one start.",
    },
    .{ .name = "DiscDetour.decision_seconds", .text = "A tenth of a second between decisions." },
    .{ .name = "DiscDetour.take_decisions", .text = "Twenty decisions a take; it holds still at its end after them." },
    .{ .name = "DiscDetour.disc_radius", .text = "The disc in the way, at the origin: 0.5." },
    .{
        .name = "DiscDetour.apex",
        .text = "How far each way swings off the x axis at its midpoint: 0.2 clear of the disc.",
    },
    .{ .name = "DiscDetour.Way", .text = "left (y > 0) or right." },
    .{ .name = "DiscDetour.State", .text = "The point's position and velocity, x then y." },
    .{
        .name = "DiscDetour.step",
        .text = "One decision of semi-implicit Euler: the velocity, then the position by it.",
    },
    .{
        .name = "DiscDetour.take",
        .text = "A take's state at a decision - exactly what step makes of its own accelerations: a perfect tracker " ++
            "exists.",
    },
    .{
        .name = "ShortcutTarget",
        .text = "Where the toy's jumping rows are pulled: two_halves (where two jumps of D / 2 of the slow average " ++
            "land) or mean_flow (where the mean flow's identity says one jump lands, X_t + D V).",
    },
    .{
        .name = "DynaFlowToy",
        .text = "DynaFlow+ whole on DiscDetour: a chunk policy trained through the physics, its critic, one sampler.",
    },
    .{ .name = "DynaFlowToy.state_width", .text = "A decision of a chunk: its state's four numbers." },
    .{ .name = "DynaFlowToy.time_feature_width", .text = "Six numbers a flow time, the GPU kit's." },
    .{
        .name = "DynaFlowToy.Options",
        .text = "H, n, the batch, the widths, gamma and lambda, W, the keypoints (F5), the draw (F6), the " ++
            "termination, the ramp and the shortcut.",
    },
    .{ .name = "DynaFlowToy.init", .text = "Fresh networks, the slots at the takes' start." },
    .{
        .name = "DynaFlowToy.train",
        .text = "Steps of windows that continue: the policy down the lambda-return, the critic toward it.",
    },
    .{ .name = "DynaFlowToy.sampler", .text = "A Sampler for some rows at once, over the policy's slow average." },
    .{
        .name = "DynaFlowToy.Sampler",
        .text = "The one sampler (F4): one Euler step - tracking, generation, warm starts and jumps are its settings.",
    },
    .{
        .name = "DynaFlowToy.Start",
        .text = "noise (generation), the reference at a flow time (tracking), or shifted (the rolling warm start).",
    },
    .{
        .name = "DynaFlowToy.Settings",
        .text = "The start, K Euler steps, and the step size d the policy is told (F2).",
    },
    .{
        .name = "DynaFlowToy.Rollout",
        .text = "How motions call the sampler: E played a call, the cold and warm starts, the surprise limit, a push.",
    },
    .{ .name = "DynaFlowToy.PushAt", .text = "Every row's velocity changed before one decision is played." },
    .{
        .name = "DynaFlowToy.MotionsReport",
        .text = "The policy's evaluations a row, the cold calls, the largest surprise.",
    },
    .{
        .name = "DynaFlowToy.chunk",
        .text = "One chunk a row: K Euler steps to t = 1, every decision from its own start time; the last actions.",
    },
    .{
        .name = "DynaFlowToy.eulerStep",
        .text = "One step for every row at its own flow times: the actions rolled on a copy, the points moved on.",
    },
    .{
        .name = "DynaFlowToy.surprise",
        .text = "How far each row's state is from the last prediction's: 0 to the bit unless something pushed it.",
    },
    .{ .name = "DynaFlowToy.motions", .text = "Whole motions from the takes' start, E decisions a call." },
    .{ .name = "log_std_max", .text = "As log_std_min. SAC's usual values." },
    .{ .name = "DqnKind", .text = "double fixes the max-of-noisy-estimates upward bias." },
    .{ .name = "Transition", .text = "One step. terminal means no future to bootstrap." },
    .{
        .name = "dqnTarget",
        .text = "Online SELECTS, target EVALUATES - independent errors, so no bias feedback.",
    },
    .{
        .name = "explainedVariance",
        .text = "A critic predicting the mean has a small loss and explains NOTHING.",
    },
    .{
        .name = "PpoConfig",
        .text = "normalize_advantage ON by default - without it one rate does not transfer.",
    },
    .{
        .name = "PpoStats",
        .text = "clip_fraction and approx_kl are how you know it works. The loss alone is not.",
    },
    .{
        .name = "ppoObjective",
        .text = "KL via exp(r)-1-r, which is NON-NEGATIVE. The cheap estimator can go below 0.",
    },
    .{
        .name = "RolloutStep",
        .text = "terminal kills the BOOTSTRAP; episode_end kills the TRACE. Not one flag.",
    },
    .{
        .name = "gae",
        .text = "lambda 0 is the one-step error, 1 is the full return. Runs backward.",
    },
    .{
        .name = "clipGradNorm",
        .text = "ONE norm over all parameters - per-tensor clipping changes the DIRECTION.",
    },
    .{ .name = "powInt", .text = "A whole-number power by squaring: how Adam's bias corrections are formed." },
    .{ .name = "AdamCorrections", .text = "Adam's two bias corrections at one step, as multipliers." },
    .{
        .name = "adamCorrectionMultipliers",
        .text = "1 / (1 - beta^step) for both moments, by `powInt` - what every GPU kit's Adam multiplies by.",
    },
    .{
        .name = "saveParameters",
        .text = "A trained network to bytes. Named p0, p1 - so the ORDER must match.",
    },
    .{
        .name = "loadParameters",
        .text = "Back into a network of the same shape. loadTensors refuses a mismatch.",
    },
    .{ .name = "NamedTensor", .text = "A name, a shape, and erased bytes." },
    .{ .name = "saveTensors", .text = "Little-endian, explicit widths. Contiguous only." },
    .{ .name = "saveNpy", .text = "numpy's format, so other tools can read it." },
    .{ .name = "loadNpy", .text = "Refuses big-endian and Fortran order rather than mis-reading." },
    .{ .name = "readNpyHeader", .text = "Shape, width and where the data starts." },
    .{ .name = "NpyHeader", .text = "What a .npy header said." },
    .{ .name = "loadTensors", .text = "Into tensors the caller holds, matched by name." },
    .{
        .name = "generalizedAdvantage",
        .text = "terminal stops the bootstrap; episode_end resets the running sum.",
    },
    .{ .name = "discountedReturns", .text = "GAE with lambda 1 and zero values." },
    .{
        .name = "Graph.silu",
        .text = "x * sigmoid(x) on the tape. The tensor version had no gradient.",
    },
    .{
        .name = "Graph.gelu",
        .text = "The tanh form every transformer runs, not the erf definition.",
    },
    .{
        .name = "glu",
        .text = "slice * sigmoid(slice), composed of graph operations.",
    },
    .{ .name = "swiglu", .text = "The same, gated by SiLU. Every recent transformer uses it." },
    .{
        .name = "Gate",
        .text = "In a cell, one gate's two matrices and its bias; in a gated unit, " ++
            "which nonlinearity.",
    },
    .{ .name = "normalizeAdvantages", .text = "In place. Epsilon, not DomainError, for a constant batch." },
    .{ .name = "ppoClipObjective", .text = "An objective to MAXIMISE. min(ratio·A, clip(ratio)·A)." },
    .{ .name = "PpoClipLoss", .text = "PPO's clipped surrogate as a graph loss, from generic operations." },
    .{
        .name = "fpoLoss",
        .text = "PPO for a flow policy: ratio exp(L_old - L_new) of drawLosses on the SAME draws, then PpoClipLoss.",
    },
    .{ .name = "setInputs", .text = "Write the next minibatch's old log-probabilities and advantages." },
    .{ .name = "entropyRows", .text = "A zero probability contributes zero." },
    .{ .name = "ReplayBuffer", .text = "A ring: the oldest transition is overwritten." },
    .{
        .name = "holdsWindow",
        .text = "SequenceReplay: whether some environment's ring can supply a whole window - a resumed trainer " ++
            "waits for it before its first update.",
    },
    .{
        .name = "push",
        .text = "ReplayBuffer: one transition, the oldest overwritten. SequenceReplay: one step of every " ++
            "environment; an inactive one writes nothing.",
    },
    .{
        .name = "sample",
        .text = "Uniform with replacement, addressable by (rng, index); SequenceReplay.sample draws step-major " ++
            "windows of one environment with their finished masks and origins; Mppi.sample draws candidate plans; " ++
            "FlowPolicy.sample follows K Euler steps from a noise to an action.",
    },
    .{
        .name = "slotOf",
        .text = "The slot of the k-th oldest row (0 the oldest): time order is the ring read from len slots " ++
            "behind the head.",
    },
    .{ .name = "row", .text = "The k-th oldest row, in place - writing through it changes the stored row." },
    .{
        .name = "chronologicalIndexOf",
        .text = "The inverse of slotOf: how many rows after the oldest a slot's row sits; an unfilled slot is at " ++
            "len or beyond.",
    },
    .{ .name = "ValidSum", .text = "Series: what sumValid returns - the present values' total and their count." },
    .{
        .name = "RunningScale",
        .text = "BMPC's loss scale: an EMA of max(1, q95 - q5) of each batch - floored per batch, before averaging.",
    },
    .{ .name = "update", .text = "RunningScale: value += tau * (max(1, q95 - q5) - value); the batch is left alone." },
    .{
        .name = "quantileBlend",
        .text = "Two distributions over the bins blended along their quantiles, reprojected: one point mass between " ++
            "two, never two bumps; the mean exactly the weighted mean.",
    },
    .{
        .name = "twinTarget",
        .text = "TD4's target: the twin with the lower mean (weight 1), blended with the other along quantiles " ++
            "below 1.",
    },
    .{ .name = "twinTargetRows", .text = "twinTarget for every row - the lower twin chosen row by row." },
    .{
        .name = "gatherColumns",
        .text = "out[r][k] = table[r][columns[k]]; on the graph a product with a 0/1 selection matrix - exact, its " ++
            "gradient zero for the unchosen.",
    },
    .{
        .name = "linearSchedule",
        .text = "Start to end in a straight line over the first decay_fraction of the run, then flat; both ends exact.",
    },
    .{ .name = "policyUpdateDue", .text = "True after every policy_delay-th critic update (TD3's delay); 0 refused." },
    .{
        .name = "addGaussianActionNoise",
        .text = "Actions plus N(0, std) noise clipped to +-noise_clip, clamped to [-1, 1]: TD3's exploration and " ++
            "target smoothing in one.",
    },
    .{
        .name = "preActivationPenalty",
        .text = "Mean over rows of the sum of relu(u - 1)^2 + relu(-u - 1)^2: zero inside [-1, 1], no kink at 0.",
    },
    .{
        .name = "klRobustExpectation",
        .text = "The lowest average within KL delta of uniform weights: the mean at 0, the minimum from log N; " ++
            "its tilted weights are the gradient.",
    },
    .{
        .name = "WindowOrigin",
        .text = "Where a sampled window lives: its environment and the physical slot of its first step.",
    },
    .{
        .name = "writeBack",
        .text = "Copies step-major values into chosen columns of chosen steps of sampled windows, in place - " ++
            "reanalyze's fresh targets.",
    },
    .{
        .name = "SequenceReplay",
        .text = "One ring per environment; windows of consecutive steps drawn as (environment, start), allowed " ++
            "across an episode's end, with finished masks.",
    },
    .{ .name = "conv2d", .text = "Cross-correlation with stride and zero padding, per axis. Rank 2." },
    .{ .name = "maxPool2d", .text = "Non-overlapping square windows. Partial trailing window dropped." },
    .{ .name = "avgPool2d", .text = "" },
    .{ .name = "gatherRows", .text = "out[i] = table[rows[i]]." },
    .{ .name = "scatterAddRows", .text = "table[rows[i]] += source[i]. Repeats accumulate." },
    .{
        .name = "InitScheme",
        .text = "xavier, he, small_normal or fan_in_uniform. Named once, used by every layer.",
    },
    .{ .name = "Conv2d", .text = "Learned kernel and scalar bias. Dense's template." },
    .{ .name = "Embedding", .text = "A table of learned rows, indexed by whole numbers." },
    .{ .name = "Graph.conv2d", .text = "On the graph. Both gradients from one loop nest." },
    .{ .name = "embedding", .text = "On the graph. Gradient is a scatter-add." },
    .{ .name = "initXavier", .text = "Uniform &plusmn;&radic;(6/(in+out)). For tanh and sigmoid." },
    .{ .name = "initHe", .text = "Normal, deviation &radic;(2/in). The 2 is relu's discarded half." },
    .{ .name = "Dense", .text = "Owns its weights. Holds no Var, so it can attach to any graph." },
    .{
        .name = "Chain",
        .text = "Layers in order, parameters COLLECTED - a missing one never trains.",
    },
    .{
        .name = "BatchNorm",
        .text = "The mode is an ARGUMENT, not a field - it cannot be forgotten.",
    },
    .{
        .name = "LstmCell",
        .text = "The forget bias starts at ONE: 44x the memory after ten steps.",
    },
    .{
        .name = "linearLearningRate",
        .text = "Straight-line decay - what PPO actually uses. On-policy data is thrown away " ++
            "each update, so late steps want a rate genuinely near zero, not near a floor.",
    },
    .{
        .name = "linearOverFraction",
        .text = "The fraction of training elapsed, so a caller annealing the rate AND the clip " ++
            "range uses ONE schedule rather than two that can drift apart.",
    },
    .{
        .name = "CartpoleOutcome",
        .text = "What one step earned and whether the episode ended. Named so callers can hold " ++
            "it - an anonymous return cannot be stored or passed on.",
    },
    .{
        .name = "CartpoleTask",
        .text = "`hold` or `swingup` - NOT one task with two rewards. Swingup starts hanging, " ++
            "pays `cos(angle)`, and has NO angle termination: the pole is meant to rotate.",
    },
    .{
        .name = "cartpoleOutcome",
        .text = "Reward and termination for one state under a task. Scalar-first, so the batch " ++
            "and a SPIR-V kernel call the same function.",
    },
    .{
        .name = "cartpoleTaskStep",
        .text = "A continuous step under a named task. The dynamics never change - a task " ++
            "changes what is rewarded and what ends an episode.",
    },
    .{
        .name = "cartpoleTaskReset",
        .text = "Where the pole starts, which is the whole difference: near upright for hold, " ++
            "near pi for swingup.",
    },
    .{
        .name = "cartpoleContinuousStepBatch",
        .text = "A whole batch of environments, one row each. Collection is embarrassingly " ++
            "parallel and is where on-policy RL spends its wall clock.",
    },
    .{
        .name = "cartpoleContinuousStep",
        .text = "Cartpole under a CONTINUOUS force. A harder credit-assignment problem than " ++
            "the discrete task, and the one every real actuator poses.",
    },
    .{
        .name = "cartpoleObserve",
        .text = "State into the flat vector a network takes. The ONE place the ordering is " ++
            "fixed - train on one order and evaluate on another and the shapes still match.",
    },
    .{
        .name = "cartpole_state_dim",
        .text = "Four: cart, cart rate, pole angle, pole rate. Named because a policy's input " ++
            "width has to match it.",
    },
    .{
        .name = "cartpole_action_dim",
        .text = "One: a force in newtons.",
    },
    .{
        .name = "offPolicyUpdate",
        .text = "ONE loop for SAC, TD3 and DQN: sample, descend, then let the target follow. " ++
            "The follow is AFTER the step - before it moves the goal the batch was aimed at.",
    },
    .{
        .name = "OffPolicyModel",
        .text = "Where to write and what to descend, off-policy. The three algorithms differ " ++
            "only in the TARGET the caller computes, never in the loop.",
    },
    .{
        .name = "ppoUpdate",
        .text = "The full PPO update: normalise once, shuffle per epoch, recompute the policy " ++
            "per minibatch, step. The recomputation is WHY PPO has multiple epochs.",
    },
    .{
        .name = "PpoModel",
        .text = "Where to write and what to descend. The caller owns the architecture; the " ++
            "update owns the loop - the same split `Fitting` uses for supervised training.",
    },
    .{
        .name = "klGaussianDiag",
        .text = "The EXACT KL between two diagonal Gaussians. KL(new||old) - the direction is " ++
            "the point, and swapping it computes something real, different, and silent.",
    },
    .{
        .name = "ObsNormalizer",
        .text = "Running mean/variance for a policy's input. WELFORD, not sum-of-squares: a " ++
            "joint held near 1.5 rad with sd 0.01 makes the naive variance go negative.",
    },
    .{
        .name = "apply",
        .text = "Pure: a normaliser never touches its statistics; an Mlp runs over handles from bind.",
    },
    .{
        .name = "ObsNormalizer.observe",
        .text = "Fold one observation into the running statistics. Collection only - the split " ++
            "from `apply` is what makes evaluation correct by construction.",
    },
    .{
        .name = "observeF32",
        .text = "`observe` for an observation of f32, the device's own: folded in at the normaliser's f64.",
    },
    .{
        .name = "applyInPlaceF32",
        .text = "`apply` on an f32 observation, in place: what a policy player normalises with.",
    },
    .{
        .name = "deterministic",
        .text = "The evaluation action: `tanh(mean)`, no noise. The MODE, not the mean of the " ++
            "squashed distribution - tanh is not linear, so those differ.",
    },
    .{
        .name = "greedy",
        .text = "The discrete evaluation action. Ties go to the lowest index - not because that " ++
            "is better, but because it is DECIDED and therefore reproducible.",
    },
    .{
        .name = "gradientOf",
        .text = "A gradient AS A GRAPH NODE, so it can be squared, summed and differentiated " ++
            "again. What a gradient penalty needs, and what `backward` cannot give.",
    },
    .{
        .name = "sinusoidalEmbedding",
        .text = "A timestep or position as sinusoids at geometrically spaced frequencies - far " ++
            "apart where behaviour should differ, close where it should not.",
    },
    .{
        .name = "classifierFreeGuidance",
        .text = "Extrapolate a conditional prediction away from an unconditional one. Both 0 " ++
            "and 1 are fixed points; only beyond 1 does anything happen.",
    },
    .{
        .name = "emaUpdate",
        .text = "`polyakUpdate` under the name its other users know. Takes DECAY, the large " ++
            "number, where polyak takes follow, the small one - they differ by exactly 1.",
    },
    .{
        .name = "adaptiveLayerNorm",
        .text = "LayerNorm whose gain and bias come from a conditioning signal - how a timestep " ++
            "or a goal reaches a whole layer. The gain is `1 + c`, so zero is the identity.",
    },
    .{
        .name = "NoiseSchedule",
        .text = "`linear` or `cosine`. Linear destroys the signal early, so half the model's " ++
            "capacity goes to steps that are already noise; cosine keeps it alive longer.",
    },
    .{
        .name = "betaSchedule",
        .text = "How much variance each diffusion step adds - a statement about where the model " ++
            "spends its capacity.",
    },
    .{
        .name = "alphasCumprod",
        .text = "The cumulative signal fraction. Computed ONCE - recomputing the product inside " ++
            "a sampling loop makes generation quadratic in the step count.",
    },
    .{
        .name = "addNoise",
        .text = "The forward process. The two coefficients square to one, so variance is " ++
            "preserved at every timestep - which is what lets ONE model handle them all.",
    },
    .{
        .name = "diffusionReverseStep",
        .text = "One reverse step. DDPM and DDIM are ONE update with a parameter - `eta` is how " ++
            "much fresh noise enters, zero deterministic, one the original chain.",
    },
    .{
        .name = "x0FromEpsilon",
        .text = "The clean sample from a noise prediction - the partner of `epsilonFromX0`.",
    },
    .{
        .name = "epsilonFromX0",
        .text = "Recover the noise from a prediction of the clean sample. Models predict one of " ++
            "the two and the sampling loops need the other.",
    },
    .{
        .name = "scaledDotProductAttention",
        .text = "`softmax(QK^T/sqrt(d))V`, composed from tape ops so there is no new backward. " ++
            "The `1/sqrt(d)` is the part people drop, and dropping it makes wider models train worse.",
    },
    .{
        .name = "encoderBlock",
        .text = "One PRE-norm transformer block. Pre-norm leaves a path from input to output " ++
            "through no normalisation, so gradient reaches the first layer undiminished.",
    },
    .{
        .name = "EncoderWeights",
        .text = "One block's six projections, named - because six `Var`s in a row is six chances " ++
            "to swap two, and swapping `wq` with `wk` computes attention backwards and still trains.",
    },
    .{
        .name = "dtwDistance",
        .text = "Dynamic Time Warping: the same motion at a different SPEED costs zero, which " ++
            "frame-by-frame comparison cannot say. A metric, not a loss - no gradient.",
    },
    .{
        .name = "trackingKernel",
        .text = "`weight * exp(-alpha * |error|)`. Maps every term into (0,1] so `weight` sets " ++
            "importance deliberately, instead of whichever quantity has the largest units.",
    },
    .{
        .name = "mixRewards",
        .text = "Task and style by weight. Named because HIL adds the style reward to the " ++
            "TRACKING mode too - the detail that bridges its two modes.",
    },
    .{
        .name = "squashCorrection",
        .text = "SAC's tanh log-density correction, written the stable way. The textbook form " ++
            "is log(0) at a saturated action - which is where a converged policy lives.",
    },
    .{
        .name = "discriminatorReward",
        .text = "The adversarial style reward, `-log(1 - D)`. The floor binds when the policy " ++
            "is WINNING - an unbounded reward collapses the run at the moment it succeeds.",
    },
    .{
        .name = "l2NormalizeRows",
        .text = "Scale each row to unit length. Without it ASE's encoder reward stops being a " ++
            "cosine and the diversity objective becomes a magnitude contest.",
    },
    .{
        .name = "advantageWeights",
        .text = "AWR's per-sample weights, bounded BOTH ways. Uncapped, one outlier owns the " ++
            "batch; unfloored, a below-average minibatch weighs zero and looks converged.",
    },
    .{
        .name = "maskedMean",
        .text = "Mean over the kept entries. An empty mask is an ERROR - returning zero for " ++
            "nothing-selected is wrong in the direction that hides.",
    },
    .{
        .name = "stepParameters",
        .text = "Descend every parameter once. The one place the optimiser lives, which is what " ++
            "makes swapping SGD for Adam a small change.",
    },
    .{
        .name = "reduceRows",
        .text = "Fold each row to one number - sum, max or mean. The tape had no axis " ++
            "reduction, so this was open-coded as a matmul-with-ones in five places.",
    },
    .{
        .name = "RowReduction",
        .text = "Which fold `reduceRows` applies. `mean` is composed from `sum` and a scale, " ++
            "not a third op - two implementations of one derivative is how they drift.",
    },
    .{
        .name = "squaredRowNorm",
        .text = "`sum(x^2)` per row - the shape a gradient penalty is measured in.",
    },
    .{
        .name = "rowDot",
        .text = "`sum(a*b)` per row. A cosine similarity when both sides are unit-length, " ++
            "which is what an encoder reward assumes and normalisation is responsible for.",
    },
    .{
        .name = "min",
        .text = "Elementwise minimum on the tape - the pessimism TD3 and DroQ are built on. The " ++
            "whole gradient goes to the winner; ties go left, never half to each.",
    },
    .{
        .name = "Graph.klGaussianDiag",
        .text = "Gaussian KL to a FIXED reference, on the tape - a motion prior or a trust " ++
            "region. The reference is a constant so the optimiser cannot train it to agree.",
    },
    .{
        .name = "categoricalLogProb",
        .text = "Per-sample discrete log-probability on the tape.  reduces to a " ++
            "scalar and PPO needs one per sample - a mean cannot be un-meaned.",
    },
    .{
        .name = "squashedReparameterize",
        .text = "SAC's reparameterised action AND its log-prob, on the tape. The tanh " ++
            "correction uses the softplus form: the textbook one is log(0) at a saturated action.",
    },
    .{
        .name = "SquashedDraw",
        .text = "What `squashedReparameterize` returns - the action for the critic, the " ++
            "log-probability for the entropy term.",
    },
    .{
        .name = "diagGaussianEntropy",
        .text = "Graph: a diagonal Gaussian's entropy per row, DiagGaussian.entropy's twin; gradient 1 per log std.",
    },
    .{
        .name = "tanhIntoRange",
        .text = "Graph: low + (high - low) * (tanh(x) + 1) / 2 - an output held smoothly inside an interval.",
    },
    .{
        .name = "PolicyDistillationLoss",
        .text = "BMPC's policy loss: rho^t * (KL to the planner / scale - 1e-4 * dims * entropy); finished rows 0.",
    },
    .{
        .name = "updateScale",
        .text = "PolicyDistillationLoss: move the RunningScale with step 0's divergences, then set 1 / scale.",
    },
    .{
        .name = "TanhMeanGaussian",
        .text = "BMPC's policy head: tanh centres, log std held in [low, high]; draws clamped, not squashed.",
    },
    .{
        .name = "diagGaussianLogProb",
        .text = "A diagonal Gaussian's log-density ON THE TAPE - the missing link between a " ++
            "network that outputs mean/log_std and a loss that can be descended.",
    },
    .{
        .name = "RolloutBuffer",
        .text = "A fixed-horizon on-policy rollout. REFUSES TO WRAP: GAE is a backward " ++
            "recurrence, so overwriting the start corrupts every advantage built on it.",
    },
    .{
        .name = "record",
        .text = "One step. `terminal` and `truncated` are separate arguments because they do " ++
            "different things to the recurrence - one kills the bootstrap, one only the trace.",
    },
    .{
        .name = "advantages",
        .text = "GAE over what was recorded. Output slices must be exactly `len` long - a short " ++
            "one is a shape error, not a silent partial rollout.",
    },
    .{
        .name = "logProbs",
        .text = "The log-probabilities the ACTING policy assigned. PPO's ratio is against these, " ++
            "not a recomputed value - the policy has moved by update time.",
    },
    .{
        .name = "capacity",
        .text = "The rollout's horizon. Fixed at init; `record` fails rather than wrapping.",
    },
    .{
        .name = "isFull",
        .text = "Whether the horizon is complete and the rollout is ready to update from.",
    },
    .{
        .name = "clear",
        .text = "Start a new rollout. `len` bounds every read, so stale values below it are " ++
            "unreachable rather than needing to be zeroed.",
    },
    .{
        .name = "OrnsteinUhlenbeck",
        .text = "Exploration noise CORRELATED IN TIME. Independent noise on a torque averages " ++
            "to nothing against a mass - the joint never reaches the states a sustained push would.",
    },
    .{
        .name = "forActionDim",
        .text = "SAC's target entropy from the action dimensionality. A diagonal Gaussian's " ++
            "entropy is a SUM over dimensions, so the target has to scale with them.",
    },
    .{
        .name = "ppoEpoch",
        .text = "One PPO epoch: shuffle, walk, gather, objective, average. Statistics are " ++
            "weighted by minibatch SIZE, so the short final stride does not skew `approx_kl`.",
    },
    .{
        .name = "MinibatchOrder",
        .text = "The shuffled minibatch walk every on-policy update needs.",
    },
    .{
        .name = "MinibatchOrder.reshuffle",
        .text = "Fisher-Yates for one epoch. Resets to identity first, so (rng, epoch) NAMES a " ++
            "permutation instead of depending on what ran before.",
    },
    .{
        .name = "strides",
        .text = "Strides per epoch, counting a SHORT final one - dropping it would silently " ++
            "discard up to size-1 samples every epoch.",
    },
    .{
        .name = "ppoClipSample",
        .text = "PPO's clipped surrogate for ONE sample - the whole algorithm in five lines. " ++
            "Scalar-first so a SPIR-V kernel can call the same function the CPU loop does.",
    },
    .{
        .name = "validate",
        .text = "Refuses a transition that is both terminal AND truncated - a contradiction the " ++
            "caller does not know it has, because the two flags arrive from different places.",
    },
    .{
        .name = "bootstraps",
        .text = "Whether the target reaches into the next state. TRUE for a truncated step: the " ++
            "world did not end, only the looking did.",
    },
    .{
        .name = "numericalGrad",
        .text = "Central difference for losses the TAPE cannot see. Owns the restore-exactly " ++
            "bookkeeping, which is where the mistakes live.",
    },
    .{
        .name = "numericalGradWorst",
        .text = "The same sweep reporting one worst-case ratio instead of a tensor.",
    },
    .{
        .name = "hessenberg",
        .text = "Zero below the first subdiagonal, from BOTH sides - one side would keep the " ++
            "shape and lose the eigenvalues.",
    },
    .{
        .name = "eig",
        .text = "General real matrices, so eigenvalues may be complex. Real Schur form: a " ++
            "2x2 block IS a conjugate pair. Values only, not vectors.",
    },
    .{
        .name = "Dataset",
        .text = "Rows of inputs paired with rows of targets. Row counts checked at construction.",
    },
    .{
        .name = "LoaderOptions",
        .text = "Batch size, shuffle, seed. Shuffle off makes a run reproducible in order too.",
    },
    .{
        .name = "DataLoader",
        .text = "Whole batches only - the graph's leaf is a fixed height, so a short tail cannot run.",
    },
    .{
        .name = "numBatches",
        .text = "rows / batch, truncated. Never rounds up to a batch that cannot be fed.",
    },
    .{
        .name = "reshuffle",
        .text = "Start an epoch. Permutes an index array, never the caller's data.",
    },
    .{
        .name = "Fitting",
        .text = "What fit needs: the graph, the input and target LEAVES, the loss, weights and nodes.",
    },
    .{
        .name = "Fit",
        .text = "Epochs, Adam hyperparameters, weight decay.",
    },
    .{
        .name = "FitReport",
        .text = "Both ends of the curve plus the final epoch's mean, which one unlucky batch cannot skew.",
    },
    .{
        .name = "fit",
        .text = "The training loop, written ONCE: a hand-rolled one that skips a layer still shows a falling loss. " ++
            "ActionSynergies.fit fits the synergies by SVD.",
    },
    .{
        .name = "BiLSTM",
        .text = "Both directions, joined per position. Separate weights each way - 24 parameters.",
    },
    .{
        .name = "StackedLSTM",
        .text = "Layers reading layers. The stack fixes the widths, so they cannot fail to meet.",
    },
    .{
        .name = "parameterCount",
        .text = "Twelve per layer. `run` fills a slice of exactly this length or errors.",
    },
    .{
        .name = "LSTM",
        .text = "The cell over a sequence. Binds the weights ONCE - that is what makes it BPTT.",
    },
    .{
        .name = "GruCell",
        .text = "Nine weights, not twelve. No gate is biased open: the update gate sits on BOTH " ++
            "sides of the interpolation, so opening it would shut the candidate out.",
    },
    .{
        .name = "GRU",
        .text = "The GRU over a sequence. Binds once, threads one state instead of two.",
    },
    .{
        .name = "Bound",
        .text = "The cell's weights bound ONCE - twelve for the LSTM, nine for the GRU. " ++
            "Re-binding per step is the silent bug.",
    },
    .{
        .name = "BoundGate",
        .text = "One gate's three nodes, already on the tape.",
    },
    .{
        .name = "bind",
        .text = "Put weights on the graph once, before a loop: a recurrent cell's, a Params' or an Mlp's.",
    },
    .{
        .name = "stepBound",
        .text = "One timestep using weights ALREADY bound, so the gradient accumulates across time.",
    },
    .{
        .name = "zeroState",
        .text = "A (batch, hidden) tensor of zeros, for the start of a sequence.",
    },
    .{
        .name = "run",
        .text = "The sequence loop. Threads the state rather than storing it, so call order cannot lie.",
    },
    .{
        .name = "Attention",
        .text = "Whether it can see the future is an ARGUMENT. Scale from the shape.",
    },
    .{
        .name = "FeedForward",
        .text = "relu or swiglu. Chosen at init: the gate changes widen's SHAPE.",
    },
    .{
        .name = "TransformerBlock",
        .text = "PRE-norm: the residual path is clear, so no warmup is needed.",
    },
    .{ .name = "Look", .text = "everywhere or backward_only. Required at every call." },
    .{ .name = "Stepped", .text = "One timestep's output: hidden AND cell for the LSTM, hidden alone for the GRU." },
    .{ .name = "step", .text = "One timestep, built from tape ops so the gradient is free." },
    .{ .name = "Use", .text = "training or inference. Required at every attach." },
    .{ .name = "observe", .text = "Moves the running statistics. Separate, because attach only reads." },
    .{ .name = "Parameters", .text = "Fixed array, sized at comptime from the layer list." },
    .{ .name = "Run", .text = "What Chain.attach returns: the output and every parameter." },
    .{ .name = "Attached", .text = "What attach returns: the output plus both parameter handles." },
    .{ .name = "attach", .text = "Records input @ weight + bias onto a graph." },
    .{ .name = "Optimizer", .text = "Owns per-parameter state. One type, three algorithms." },
    .{ .name = "Kind", .text = "sgd, momentum, or adam — chosen at one call site." },
    .{ .name = "Optimizer.step", .text = "One update for every bound parameter, from the last backward." },
    .{ .name = "Var", .text = "A handle into a Graph. An index, not a pointer." },
    .{ .name = "Graph", .text = "Reverse-mode autograd. Eager forward, recorded backward." },
    .{ .name = "parameter", .text = "A value the graph differentiates with respect to." },
    .{ .name = "constant", .text = "A fixed value; accumulates no gradient." },
    .{ .name = "valueOf", .text = "The tensor behind a Var." },
    .{ .name = "gradOf", .text = "DomainError for a constant." },
    .{ .name = "backward", .text = "Seeds 1 into a single-element value and walks the tape back." },
    .{
        .name = "useScratchAllocator",
        .text = "Takes backward's temporaries from a real allocator - for a graph reused over many passes.",
    },
    .{ .name = "deinitScratch", .text = "Frees those temporaries; pairs with useScratchAllocator." },
    .{ .name = "recompute", .text = "Replays the tape forward. Leaves keep whatever was written." },
    .{ .name = "crossEntropy", .text = "Labels are a []usize, not a Var: they have no gradient." },
    .{ .name = "dropout", .text = "Inverted. Mask drawn once and stored; see resampleDropout." },
    .{ .name = "resampleDropout", .text = "Fresh masks, each node from its own generator split. Once per step." },
    .{
        .name = "checkGradient",
        .text = "Worst gap against a central finite difference. Restores the model.",
    },
    .{ .name = "CompensatedSum", .text = "Neumaier accumulator. Every sum in the library goes through it." },
    .{ .name = "value", .text = "total + compensation." },
    .{ .name = "sumAll", .text = "Compensated (Neumaier)." },
    .{ .name = "sumAllFast", .text = "Pairwise. Faster, wrong under cancellation." },
    .{ .name = "meanAll", .text = "DomainError when empty." },
    .{ .name = "minAll", .text = "NaN is not ordered." },
    .{ .name = "maxAll", .text = "NaN is not ordered." },
    .{ .name = "sumAxis", .text = "The output rank is one less." },
    .{ .name = "meanAxis", .text = "" },
    .{ .name = "maxAxis", .text = "NaN never wins." },
    .{ .name = "minAxis", .text = "" },
    .{ .name = "prodAxis", .text = "" },
    .{ .name = "varianceAxis", .text = "Two-pass. ddof selects the divisor." },
    .{ .name = "prodAll", .text = "" },
    .{ .name = "cumsum", .text = "Along the last axis. Rank 1 or 2." },
    .{ .name = "cumprod", .text = "Running product along the last axis." },
    .{ .name = "cummin", .text = "Running minimum." },
    .{ .name = "cummax", .text = "Running maximum." },
    .{ .name = "diff", .text = "First position is NaN; the LENGTH IS KEPT so it still lines up." },
    .{ .name = "pctChange", .text = "As diff, and NaN where the previous value is zero." },
    .{ .name = "argmaxAxis", .text = "Index along an axis, as a float. NaN never wins." },
    .{ .name = "argminAxis", .text = "Ties go to the first." },
    .{ .name = "anyNonzero", .text = "" },
    .{ .name = "allNonzero", .text = "True for an empty tensor." },
    .{ .name = "where", .text = "mask, a, b all broadcast to out." },
    .{ .name = "argminAll", .text = "Ties to the first. NaN never wins." },
    .{ .name = "flip", .text = "Reverses one axis." },
    .{ .name = "roll", .text = "out[i] = a[(i - shift) mod n]. Positive moves forward." },
    .{ .name = "nonzero", .text = "Flat positions. Returns the count." },
    .{ .name = "booleanMask", .text = "The values at those positions." },
    .{ .name = "bincount", .text = "Out of range is an error, not a silent drop." },
    .{ .name = "sort", .text = "Ascending, into a caller-supplied slice." },
    .{ .name = "unique", .text = "Ascending, not first-seen." },
    .{ .name = "argsort", .text = "Rank 1, ascending, stable. Indices into a []usize." },
    .{ .name = "matmul", .text = "Rank 2. Compensated inner sum." },
    .{ .name = "matmulReference", .text = "The naive triple loop: matmul's specification, matched bit for bit." },
    .{ .name = "softmaxRows", .text = "Rank 2. The row maximum is subtracted." },
    .{
        .name = "logSumExp",
        .text = "Subtracts the max first, so exp cannot overflow. Direct: inf. This: finite.",
    },
    .{ .name = "logSumExpAxis", .text = "Per row, so one saturating row does not affect its neighbours." },
    .{ .name = "stdDevAxis", .text = "The square root of varianceAxis, without a second pass." },
    .{
        .name = "determinant",
        .text = "Pivot sign times the diagonal. OVERWRITES `a`, as lu does.",
    },
    .{ .name = "layerNormRows", .text = "Rank 2, population variance, epsilon is a parameter." },
    .{
        .name = "layerNormRowsBackward",
        .text = "Every element of a row appears in every other element's gradient.",
    },
    .{ .name = "mseLoss", .text = "Returns a scalar. Shapes must match exactly." },
    .{ .name = "maeLoss", .text = "An outlier contributes its distance, not its square." },
    .{ .name = "huberLoss", .text = "Squared below delta, linear above. Slopes meet at the join." },
    .{
        .name = "binaryCrossEntropyFromLogits",
        .text = "Takes LOGITS. Finite at &plusmn;800, where the sigmoid form is not.",
    },
    .{ .name = "klDivergenceRows", .text = "sum p&middot;log(p/q). Not symmetric." },
    .{ .name = "argmaxAll", .text = "Flat index. Ties to the first; NaN never wins." },
    .{ .name = "argmaxRows", .text = "One column index per row, into a []usize." },
    .{ .name = "oneHotRows", .text = "Zeroes out first." },
    .{
        .name = "crossEntropyRows",
        .text = "Takes LOGITS. logsumexp form, finite for every finite input.",
    },
    .{ .name = "crossEntropyRowsGrad", .text = "softmax &minus; onehot, over the row count." },
    .{ .name = "accuracy", .text = "Fraction of rows whose largest logit is at the target." },
    .{ .name = "SliceRow", .text = "A plain slice as a row accessor, for zimrmath's row statistics on the host." },
    .{ .name = "confusionMatrix", .text = "True DOWN, predicted ACROSS." },
    .{ .name = "ClassScore", .text = "Carries flags saying which zeros are undefined." },
    .{ .name = "classScore", .text = "Precision, recall, F1 for one class." },
    .{ .name = "macroF1", .text = "Unweighted, so a rare class counts as much as a common one." },
    .{ .name = "r2Score", .text = "CAN BE NEGATIVE. Worse than the mean is information." },
    .{ .name = "cosineSimilarity", .text = "DomainError on a zero vector, not 0." },
    .{ .name = "hingeLoss", .text = "Margin 1: correct but close still costs." },
    .{ .name = "materialise", .text = "Densifies any view." },
    .{ .name = "concat", .text = "Extents must match off the join axis." },
    .{ .name = "tile", .text = "Whole multiples only." },
    .{
        .name = "meshGrid",
        .text = "Two coordinate grids from two axes. Outputs are NAMED, not a [2]Tensor.",
    },
    .{
        .name = "repeatEach",
        .text = "[1,2,3] -> [1,1,2,2,3,3]. `tile` repeats the WHOLE tensor instead.",
    },
    .{ .name = "moveAxis", .text = "One axis travels, the rest close the gap. A view." },
    .{ .name = "take", .text = "Gathers named positions." },
    .{ .name = "quantile", .text = "Linear interpolation at q&middot;(n&minus;1), as numpy does." },
    .{ .name = "quantileSorted", .text = "For several quantiles of one sample." },
    .{ .name = "median", .text = "quantile(0.5)." },
    .{ .name = "skew", .text = "Population form. Zero for anything symmetric." },
    .{ .name = "kurtosis", .text = "EXCESS: three subtracted, so normal reads as zero." },
    .{ .name = "geoMean", .text = "exp(mean(log x)). The product form overflows." },
    .{ .name = "harmMean", .text = "The right average for rates." },
    .{ .name = "histogram", .text = "Equal-width bins, top edge closed." },
    .{ .name = "variance", .text = "Two passes. ddof selects the divisor." },
    .{ .name = "stdDev", .text = "" },
    .{ .name = "rootMeanSquare", .text = "" },
    .{ .name = "meanAbsDev", .text = "Mean |x &minus; mean|." },
    .{
        .name = "correlationMatrix",
        .text = "Every pair. The diagonal is ASSIGNED 1, not computed.",
    },
    .{
        .name = "coefficientOfVariation",
        .text = "Deviation as a fraction of the mean. A zero mean has no scale: DomainError.",
    },
    .{
        .name = "medianAbsDev",
        .text = "The robust one. A separate name from meanAbsDev rather than a flag.",
    },
    .{ .name = "standardError", .text = "Deviation shrunk by sqrt(N)." },
    .{ .name = "mode", .text = "Most common value; ties go to the SMALLEST, reproducibly." },
    .{
        .name = "fromTensorMarkingNaN",
        .text = "NaN in, honest mask out. Allocates only if something IS missing.",
    },
    .{
        .name = "deinit",
        .text = "Give back what init (or ActionSynergies.fit) allocated: a masked array's values and mask, a " ++
            "network's or planner's tensors, a replay's rings, a synergy set's directions and shares.",
    },
    .{ .name = "len", .text = "Entries, present or not." },
    .{ .name = "fillMissing", .text = "A constant into every gap. The mask is then freed." },
    .{
        .name = "fillForward",
        .text = "Last real value forward. A LEADING gap stays missing - nothing to borrow.",
    },
    .{ .name = "fillBackward", .text = "The mirror. A trailing gap stays missing." },
    .{
        .name = "dropMissing",
        .text = "A NEW shorter column: dropping rows changes the length.",
    },
    .{ .name = "isValid", .text = "No mask means everything is present." },
    .{ .name = "countValid", .text = "How many entries are really there." },
    .{
        .name = "sumValid",
        .text = "SKIPS the gaps. Raw sumAll adds zero for an integer gap and looks fine.",
    },
    .{ .name = "meanValid", .text = "Null, not NaN, when nothing is present." },
    .{
        .name = "Column",
        .text = "A tagged union. `inline else` stamps one arm per type, not six copies.",
    },
    .{
        .name = "Frame",
        .text = "Named columns, all one height. A ragged table is refused at the door.",
    },
    .{ .name = "name", .text = "The column name, whatever its element type." },
    .{ .name = "width", .text = "How many columns." },
    .{ .name = "height", .text = "How many rows - every column agrees." },
    .{
        .name = "addColumn",
        .text = "Refuses a wrong height AND a duplicate name: a lookup must not be ambiguous.",
    },
    .{ .name = "find", .text = "Index of a named column, or null." },
    .{ .name = "rename", .text = "Refuses a collision; renaming to itself is a no-op." },
    .{
        .name = "dropColumn",
        .text = "Order preserved - swapping the last into the hole would reorder silently.",
    },
    .{ .name = "columnNamed", .text = "The column itself, or null." },
    .{
        .name = "Series",
        .text = "A named column. `valid == null` means all present - no mask, no cost.",
    },
    .{
        .name = "takeRows",
        .text = "ONE gather: filter, sort, sample and a join's assembly are index lists.",
    },
    .{
        .name = "firstRows",
        .text = "pandas' head. Not called `head` - that shadows three locals here.",
    },
    .{ .name = "JoinHow", .text = "inner, left, right or outer." },
    .{
        .name = "RowPair",
        .text = "One joined row. `no_row` beats ?usize: dense array, tight loop.",
    },
    .{ .name = "no_row", .text = "The sentinel: nothing on this side." },
    .{
        .name = "joinRows",
        .text = "The PAIRING without the gather. A missing key never matches, not even another.",
    },
    .{
        .name = "Summary",
        .text = "Named fields rather than an array of eight.",
    },
    .{
        .name = "describe",
        .text = "The pandas eight, skipping gaps. Null when nothing is present.",
    },
    .{
        .name = "Aggregate",
        .text = "Seven that fit one pass. No variance or median stub that always errors.",
    },
    .{ .name = "needsFloat", .text = "Only mean does." },
    .{
        .name = "aggregate",
        .text = "The TYPE survives: sum of i32 is i32. A mean of i32 is a COMPILE error.",
    },
    .{
        .name = "GroupBy",
        .text = "order + starts with a TRAILING SENTINEL, so the last group is not special.",
    },
    .{
        .name = "groupBy",
        .text = "Sorted keys, so the grouping does not depend on row order. Gaps get a group.",
    },
    .{ .name = "groupCount", .text = "starts.len - 1, thanks to the sentinel." },
    .{ .name = "rows", .text = "The row indices in one group." },
    .{
        .name = "factorize",
        .text = "Two orders, caller picks. Both defensible; the wrong one is silent.",
    },
    .{ .name = "CodeOrder", .text = "first_seen like pandas, or sorted. Required." },
    .{
        .name = "valueCounts",
        .text = "Distinct values and frequencies, most common first. Returns the count.",
    },
    .{ .name = "stdErr", .text = "Sample deviation over &radic;n." },
    .{ .name = "zscore", .text = "Sample deviation." },
    .{ .name = "covariance", .text = "" },
    .{ .name = "correlation", .text = "Not clamped to [&minus;1, 1]." },
    .{ .name = "minMaxScale", .text = "DomainError on a constant tensor." },
    .{ .name = "dotAll", .text = "Sizes must match, shapes need not. Compensated." },
    .{ .name = "trace", .text = "Square, rank 2." },
    .{ .name = "norm", .text = "Frobenius. Scaled, so it does not overflow." },
    .{ .name = "lu", .text = "In place. Partial pivoting. Returns the permutation sign." },
    .{
        .name = "solve",
        .text = "Overwrites a with its factors and b with x. Several right-hand sides at once.",
    },
    .{ .name = "determinantLu", .text = "Overwrites a. Returns 0 for a singular matrix." },
    .{
        .name = "pinv",
        .text = "Via svd. Rank cutoff is rcond &middot; sigma_max, so it is scale-free.",
    },
    .{ .name = "inverse", .text = "By solving against the identity. Prefer solve." },
    .{
        .name = "svd",
        .text = "One-sided Jacobi. Never forms a&#7488;a, so small singular values survive.",
    },
    .{ .name = "matmulNT", .text = "a &middot; b&#7488;, without materialising the transpose." },
    .{ .name = "matmulTN", .text = "a&#7488; &middot; b." },
    .{ .name = "bmm", .text = "Batched: (batch,m,k) @ (batch,k,n)." },
    .{ .name = "tensordot", .text = "The general product. matmul and dot are special cases." },
    .{
        .name = "einsum",
        .text = "Comptime spec, so a malformed one is a COMPILE error naming the problem.",
    },
    .{
        .name = "Named",
        .text = "Axis names in the TYPE. axis(\"width\") is comptime; a typo is a compile error.",
    },
    .{ .name = "namedMatmul", .text = "The contracted axes must be the SAME axis, not just the same length." },
    .{ .name = "axis_names", .text = "The axis names of a Named, in order." },
    .{ .name = "axis", .text = "Comptime index of a named axis." },
    .{ .name = "extent", .text = "The length of a named axis." },
    .{ .name = "transposed", .text = "Swaps two axes AND their names." },
    .{ .name = "window", .text = "A mini-batch: same type back, so nothing downstream changes." },
    .{ .name = "outer", .text = "out[i][j] = a[i] * b[j]." },
    .{ .name = "diagonal", .text = "Rectangular too: min(rows, cols) entries." },
    .{ .name = "triangle", .text = "One triangle kept, the other zeroed." },
    .{ .name = "conditionNumber", .text = "sigma_max/sigma_min. Infinite when singular." },
    .{ .name = "eigvalsSymmetric", .text = "Ascending, without keeping the vectors." },
    .{ .name = "Triangle", .text = "upper or lower." },
    .{ .name = "solveTriangular", .text = "By substitution. DomainError on a zero diagonal." },
    .{
        .name = "lstsq",
        .text = "By QR. The normal equations square the condition number; this does not.",
    },
    .{
        .name = "eigh",
        .text = "Symmetric, Jacobi. Convergence relative to the norm, so scale-free.",
    },
    .{
        .name = "qr",
        .text = "Householder. Orthogonality holds at 4e-16 where Gram-Schmidt reaches 1.8e-4.",
    },
    .{
        .name = "cholesky",
        .text = "Lower-triangular L with L&middot;L&#7488; = a. DomainError when not positive-definite.",
    },
    // The world-model building blocks (tutorial 18d).
    .{ .name = "addPointMassToGrid", .text = "Spread a point's mass onto the two grid bins around it." },
    .{ .name = "half_log_tau", .text = "log(2 pi) / 2, the constant term of a Gaussian's log-density." },
    .{ .name = "expectReferenceTableMatches", .text = "Tests a tutorial's table against a source's public names." },
    .{ .name = "loss", .text = "Minus PPO's clipped objective at `t`: what numericalGrad differentiates." },
    .{
        .name = "categoricalProject",
        .text = "C51's projection: atoms moved by reward + discount x atom, shared back onto the grid by closeness.",
    },
    .{ .name = "symlog", .text = "sign(x) log(1 + |x|): squashes large magnitudes, the identity near zero." },
    .{ .name = "symexp", .text = "The inverse of symlog: sign(y) (exp(|y|) - 1)." },
    .{
        .name = "CategoricalScalar",
        .text = "One number predicted as a distribution over bins: two-hot encode, decode by the mean.",
    },
    .{ .name = "Axis", .text = "CategoricalScalar's axis: symlog (TD-MPC2, BMPC) or identity (C51 / TD4 atoms)." },
    .{ .name = "check", .text = "CategoricalScalar: refuse settings that describe no grid." },
    .{ .name = "toAxis", .text = "A value placed on the bins' axis." },
    .{ .name = "fromAxis", .text = "A position on the bins' axis taken back to a value." },
    .{ .name = "binPosition", .text = "Where a bin sits on the axis." },
    .{
        .name = "encode",
        .text = "The two-hot target: two neighbouring bins, shared by closeness, summing to 1. " ++
            "ActionSynergies: an action's coefficients, c = B a.",
    },
    .{
        .name = "decode",
        .text = "A distribution over the bins read back as a number: the mean of the bins, off the axis. " ++
            "ActionSynergies: the action its coefficients make, B^T c.",
    },
    .{ .name = "encodeRows", .text = "encode, one row per value." },
    .{ .name = "decodeRows", .text = "decode, one value per row." },
    .{ .name = "simNormRows", .text = "SimNorm: every group of features softmaxed into a probability vector." },
    .{ .name = "simNormRowsGrad", .text = "SimNorm's backward: per group, p (g - the p-weighted mean of g)." },
    .{
        .name = "fillDropoutMask",
        .text = "Inverted dropout's mask, 1/keep or 0, drawn per index - so the GPU drops exactly what the CPU does.",
    },
    .{
        .name = "softCrossEntropyRows",
        .text = "Mean over rows of -sum target log softmax(logits): regression as classification.",
    },
    .{ .name = "softCrossEntropyRowsGrad", .text = "Its gradient: (softmax(logits) - target) / rows." },
    .{ .name = "initNormal", .text = "Normal weights of a chosen deviation (InitScheme.small_normal)." },
    .{
        .name = "initFanInUniform",
        .text = "Uniform within 1/sqrt(fan_in): PyTorch's default for a linear layer's weights and biases " ++
            "(InitScheme.fan_in_uniform).",
    },
    .{ .name = "small_normal_deviation", .text = "0.02: TD-MPC2's weight deviation." },
    .{
        .name = "attachAs",
        .text = "A layer or network on a graph, its tensors trained (parameters) or frozen (constants, same tensors).",
    },
    .{
        .name = "applyBound",
        .text = "A layer's arithmetic over handles already bound: bind once, apply at every step.",
    },
    .{ .name = "LayerNorm", .text = "Row normalisation with a learned gain and bias, on Dense's template." },
    .{ .name = "Activation", .text = "What a layer ends in: none, relu, mish, silu, or SimNorm with a group size." },
    .{ .name = "NormedDense", .text = "BMPC's NormedLinear: Dense, dropout, LayerNorm, an activation." },
    .{ .name = "tensors", .text = "A normed layer's four tensors, in binding order." },
    .{ .name = "Mlp", .text = "TD-MPC2's MLP from a Spec: normed hidden layers, a plain or normed last layer." },
    .{ .name = "Spec", .text = "An Mlp's architecture, as data." },
    .{ .name = "Last", .text = "An Mlp's last layer: a plain head or a normed layer." },
    .{ .name = "tensorCount", .text = "How many tensors an Mlp has." },
    .{ .name = "params", .text = "An Mlp's tensors as a Params over the same storage: clone it for a target." },
    .{ .name = "withParams", .text = "The same architecture over another Params' tensors: a target network." },
    .{
        .name = "LatentRollout",
        .text = "One-pass encoding, detached targets, the dynamics applied H times, the consistency loss.",
    },
    .{
        .name = "setFinished",
        .text = "LatentRollout: the replay's finished flags - a finished window counts for nothing, nor its gradient.",
    },
    .{
        .name = "Options",
        .text = "Settings of LatentRollout, WorldModelLoss, TanhMeanGaussian, PolicyDistillationLoss, " ++
            "LatentPlanScorer, Mppi and FlowPolicy.",
    },
    .{
        .name = "build",
        .text = "Build a rollout, a loss, a policy head or a plan scorer on a graph once; refill and recompute.",
    },
    .{
        .name = "WorldModelLoss",
        .text = "Reward and value heads on the rolled latents, cross-entropy to two-hots, BMPC's weighted total.",
    },
    .{
        .name = "LatentPlanScorer",
        .text = "Plans scored by imagination: discounted rewards plus the end value, many states at once.",
    },
    .{ .name = "score", .text = "Recompute a LatentPlanScorer and write one score per row." },
    .{
        .name = "LatentValueTargets",
        .text = "The value heads' targets: the policy's lookahead through the model, then the target heads' value.",
    },
    .{ .name = "compute", .text = "Recompute a LatentValueTargets and write one target per row." },
    .{ .name = "draw", .text = "TanhMeanGaussian: clamp(tanh mean + exp(log std) x noise, -1, 1) - BMPC's draw." },
    .{
        .name = "explore",
        .text = "Mppi: the chosen first actions jittered by spread x noise and clamped - BMPC's exploration.",
    },
    .{
        .name = "LatentPolicyPlans",
        .text = "The policy's own plans for MPPI's first rows: encode, then draw and roll through the dynamics.",
    },
    .{
        .name = "Mppi",
        .text = "Model predictive path integral search: sample, score, refit to the elites, choose; warm-started.",
    },
    .{ .name = "Choice", .text = "How Mppi picks its plan: a drawn elite, the best elite, or the mean." },
    .{ .name = "begin", .text = "Start an Mppi plan: the mean warm-started, the spread reset wide." },
    .{ .name = "refit", .text = "Refit Mppi's Gaussian to its elites, weighted exp(temperature (score - best))." },
    .{ .name = "choose", .text = "Mppi's result per state: a first action and the first step's spread." },
    .{ .name = "plan", .text = "A whole Mppi plan over a LatentPlanScorer." },
    .{ .name = "Params", .text = "A network's tensors as one set: bind trained or frozen, clone, follow." },
    .{
        .name = "Binding",
        .text = "How tensors enter a graph: trained (parameters) or frozen (constants over the same tensors).",
    },
    .{ .name = "clone", .text = "A deep copy of a Params: a target network's own numbers." },
    .{ .name = "follow", .text = "Move a Params a fraction of the way toward another (Polyak); exact at 0 and 1." },
    .{ .name = "detach", .text = "Graph op: the input's value with no gradient through it - a stop-gradient." },
    .{ .name = "activate", .text = "Graph: a value through an Activation." },
    .{
        .name = "copyToEveryRow",
        .text = "Graph: a [1, d] value copied to every row - exact, its gradient summed back.",
    },
    .{
        .name = "copyToEveryColumn",
        .text = "Graph: a [rows, 1] column copied to every column - exact, its gradient summed back.",
    },
    .{ .name = "softCrossEntropy", .text = "Graph op: mean cross-entropy of logits against soft targets." },
    .{ .name = "simNorm", .text = "Graph op: SimNorm with a group size." },
    .{ .name = "CoverageDensity", .text = "A generated set's density and coverage against a real one." },
    .{
        .name = "coverageDensity",
        .text = "Naeem et al.'s measures: balls round the real samples to their k-th nearest neighbour; density " ++
            "counts the balls holding each generated sample over k, coverage the share of balls holding any. " ++
            "Brute force.",
    },
    .{ .name = "NearestRow", .text = "The nearest row of a table to a query: its index and its squared distance." },
    .{
        .name = "nearestRow",
        .text = "Brute force, eight numbers at a time, each row given up once its partial sum reaches the best. " ++
            "Ties: the lowest row.",
    },
    .{ .name = "BallTreeBuild", .text = "How a BallTree is built: each split's 2-means rounds, and the seed." },
    .{ .name = "BallTreeSearch", .text = "How a BallTree is searched: exactly, or within a budget of rows read." },
    .{
        .name = "BallTreeNodeState",
        .text = "A node's part in one BallTree search - untouched, waited, visited - for drawing it.",
    },
    .{ .name = "BallTreeAnswer", .text = "A BallTree search's nearest row, and the nodes and rows it read." },
    .{
        .name = "BallTreeScratch",
        .text = "The heap a BallTree's search keeps its waiting nodes in, made once and lent to every search.",
    },
    .{
        .name = "BallTree",
        .text = "Simon's ball tree (flomo): nodes of K real-row representatives, equal-radius bisection; exact " ++
            "best-first search, or within a budget.",
    },
    .{
        .name = "BallTree.build",
        .text = "Breadth first: a node's rows split into clusters of near-equal radius, each one's representative " ++
            "the row nearest its mean.",
    },
    .{ .name = "no_node", .text = "BallTree: the child node of a representative with nothing under it." },
    .{ .name = "Node", .text = "BallTree: up to K representatives, their balls' squared radii, their child nodes." },
    .{
        .name = "isWhole",
        .text = "BallTree: whether every index points where it may - what a tree read back from bytes must " ++
            "show before a search.",
    },
    .{ .name = "makeScratch", .text = "BallTree: a heap with room for this tree's searches." },
    .{
        .name = "nearest",
        .text = "BallTree: the nearest row, best first; exact without a budget - the row nearestRow finds.",
    },
};

/// The index of the note for `name`, declared in `owner` - the type a method belongs to (`topLevelName`), empty for a
/// top-level declaration. A note keyed `Owner.name` is that owner's alone and wins over the bare `name`, which covers
/// every other owner: `Graph.exp` says what the graph node does while `exp` keeps the elementwise function's note.
fn noteFor(owner: []const u8, name: []const u8) ?usize {
    if (owner.len > 0) {
        for (notes, 0..) |entry, i| {
            const is_owners: bool = entry.name.len == owner.len + 1 + name.len and
                startsWith(u8, entry.name, owner) and
                entry.name[owner.len] == '.' and
                endsWith(u8, entry.name, name);
            if (is_owners) {
                return i;
            }
        }
    }
    for (notes, 0..) |entry, i| {
        if (eql(u8, entry.name, name)) {
            return i;
        }
    }
    return null;
}

/// Names carrying more than one note.
///
/// `noteFor` returns the FIRST match, so a second entry under the same name is dead text that
/// renders nowhere - and nothing said so. It was found by hand: `Gate` had two notes, and every
/// `Gate` row in the table (including `LstmCell`'s and `GruCell`'s) was rendering the gated
/// unit's "sigmoid or silu, chosen at comptime" while the note actually written for the cells
/// sat unused. `Stepped` and `Bound` had the same shape once the GRU arrived, each asserting the
/// LSTM's parameter count over the GRU's rows.
///
/// This REPORTS rather than fails. The design in the comment on `notes` is deliberate - one note
/// covering both owners, with the signature column telling them apart - and it is right for
/// generic names like `init`. It only breaks when a note makes an owner-SPECIFIC claim, which is
/// a judgement per name rather than something a scanner can settle. So the list is printed, and
/// each entry is a question for a human: is one note true of every owner, or does the text need
/// to widen? Where the owners' claims really differ, neither: key the method's note by its owner
/// (`Graph.exp`, see `noteFor`).
fn reportDuplicateNotes(gpa: Allocator) !void {
    var seen: ArrayList([]const u8) = .empty;
    defer seen.deinit(gpa);
    var reported: usize = 0;
    for (notes, 0..) |entry, i| {
        var already: bool = false;
        for (notes[0..i]) |earlier| {
            if (eql(u8, earlier.name, entry.name)) {
                already = true;
                break;
            }
        }
        if (!already) {
            continue;
        }
        var listed: bool = false;
        for (seen.items) |s| {
            if (eql(u8, s, entry.name)) {
                listed = true;
                break;
            }
        }
        if (listed) {
            continue;
        }
        try seen.append(gpa, entry.name);
        reported += 1;
    }
    if (reported == 0) {
        return;
    }
    var line: ArrayList(u8) = .empty;
    defer line.deinit(gpa);
    for (seen.items) |s| {
        try line.appendSlice(gpa, s);
        try line.append(gpa, ' ');
    }
    std.debug.print(
        "zimrnum_ref: {d} name(s) carry more than one note; only the FIRST renders: {s}\n",
        .{ reported, line.items },
    );
}

/// Fail on an owner note (`Graph.exp`) that no row used. It renders only on a method of that owner, so a misspelled
/// owner, or one renamed since, leaves it dead and the method showing the bare note - the very claim the owner note
/// was written to correct. Fatal, unlike `reportDuplicateNotes`: which note was meant is not in doubt.
fn failOnUnusedOwnerNotes(gpa: Allocator, used: *const [notes.len]bool) !void {
    var unused: ArrayList(u8) = .empty;
    defer unused.deinit(gpa);
    for (notes, used) |entry, was_used| {
        const is_owner_note: bool = indexOfScalar(u8, entry.name, '.') != null;
        if (is_owner_note and !was_used) {
            try unused.appendSlice(gpa, entry.name);
            try unused.append(gpa, ' ');
        }
    }
    if (unused.items.len > 0) {
        std.process.fatal("zimrnum_ref: these owner notes match no method, so they never render: {s}", .{
            unused.items,
        });
    }
}

/// Append `text` with the three characters that would otherwise be markup escaped.
fn appendEscaped(gpa: Allocator, out: *ArrayList(u8), text: []const u8) !void {
    for (text) |c| {
        switch (c) {
            '&' => try out.appendSlice(gpa, "&amp;"),
            '<' => try out.appendSlice(gpa, "&lt;"),
            '>' => try out.appendSlice(gpa, "&gt;"),
            else => try out.append(gpa, c),
        }
    }
}

/// -- *** GPU STATUS IS DERIVED FROM THE SWEEP, NOT DECLARED IN THE SOURCE --
///
/// Every sweep `Case` names its kernel in `.entry` and calls one `zn.` function in its `cpu`
/// body. Scanning those pairs answers "which functions have a kernel verified against them on a
/// device" from the one place that verification actually happens. A tag in the source would be a
/// second statement of the same fact, and the two would drift.
///
/// Returns the kernel names for `name`, comma-separated, or null. Up to four kernels may check
/// one function (`add` has `add` and `bcast_add`; `matmul` has three).
fn kernelsFor(
    gpa: Allocator,
    sweep: []const u8,
    alias: []const u8,
    name: []const u8,
) !?[]const u8 {
    const prefix: []const u8 = try allocPrint(gpa, "{s}.", .{alias});
    var found: ArrayList(u8) = .empty;
    var scan: usize = 0;
    const entry_tag: []const u8 = ".entry = \"";
    while (indexOfPos(u8, sweep, scan, entry_tag)) |hit| {
        const start: usize = hit + entry_tag.len;
        const end: usize = indexOfScalarPos(u8, sweep, start, '"') orelse break;
        const kernel: []const u8 = sweep[start..end];
        // The cpu body follows within a few hundred bytes; the first `zn.NAME(` in it is the
        // function this row checks.
        const window_end: usize = @min(sweep.len, end + 900);
        const window: []const u8 = sweep[end..window_end];
        if (indexOf(u8, window, prefix)) |z| {
            const fn_start: usize = z + prefix.len;
            var fn_end: usize = fn_start;
            while (fn_end < window.len and
                (std.ascii.isAlphanumeric(window[fn_end]) or window[fn_end] == '_'))
            {
                fn_end += 1;
            }
            if (eql(u8, window[fn_start..fn_end], name)) {
                if (found.items.len > 0) {
                    try found.appendSlice(gpa, ", ");
                }
                try found.appendSlice(gpa, kernel);
            }
        }
        scan = end;
    }
    return if (found.items.len == 0) null else found.items;
}

/// One declaration's exact source text, as the compiler's own parser sees it.
const Extract = struct {
    name: []const u8,
    source: []const u8,
    /// How many parameters the declaration takes, or null if it is not a function.
    ///
    /// Used to check the tutorial's examples. A fold proves a NAME exists - the generator
    /// looks it up to attach the source - but says nothing about how it is CALLED. An example
    /// written `zn.takeRows(gpa, column, rows)` when the signature gained a `comptime T` still
    /// attaches its fold and still reads plausibly, and a reader who copies it loses an hour.
    params: ?usize,
    /// Which parameter positions are `comptime <name>: type`.
    ///
    /// Arity alone cannot tell `zn.mean(f64, t)` from `zn.mean(t, f64)` - both are two
    /// arguments and both attach their fold. A TYPE parameter is the one position where the
    /// distinction is visible without a type checker: `f64` in a value slot, or a literal in a
    /// type slot, is wrong no matter what the surrounding types resolve to.
    type_params: []const bool,
};

/// A library with its source read and its declarations extracted.
const Parsed = struct {
    library: Library,
    source: []const u8,
    decls: []const Extract,
};

/// A function an example names: which library, and its name there.
const Named = struct {
    library: usize,
    name: []const u8,
};

/// An argument's source text, minus surrounding whitespace and any trailing comment.
fn trimArg(raw: []const u8) []const u8 {
    var text: []const u8 = trim(u8, raw, " \t\n\r");
    if (indexOf(u8, text, "//")) |cut| {
        text = trim(u8, text[0..cut], " \t\n\r");
    }
    return text;
}

/// True for a literal that CANNOT be a type: a number, an enum literal, a string, a `&`-ref.
/// Deliberately narrow - an identifier might name a type, so it is not listed.
fn isClearlyNotAType(text: []const u8) bool {
    if (text.len == 0) {
        return false;
    }
    return switch (text[0]) {
        '0'...'9', '.', '"', '\'', '&', '-' => true,
        else => false,
    };
}

/// The scalar type names an argument can be spelled with. A bare one of these in a slot that is
/// NOT `comptime ...: type` is the mistake this catches; anything else - an identifier, a call,
/// `Tensor(f64)` - is left alone, because deciding those needs the compiler.
const scalar_type_names = [_][]const u8{
    "f16",  "f32",   "f64",   "f80",  "f128",      "i8",  "i16", "i32",
    "i64",  "i128",  "isize", "u1",   "u8",        "u16", "u32", "u64",
    "u128", "usize", "bool",  "void", "anyopaque",
};

fn isScalarTypeName(text: []const u8) bool {
    for (scalar_type_names) |name| {
        if (eql(u8, text, name)) {
            return true;
        }
    }
    return false;
}

/// Wrap every `<pre><code>` example in the prose with the source of the functions it names.
///
/// -- *** THE PLACEMENT IS DERIVED, NOT MARKED --
///
/// Every example in the tutorial already names the functions it demonstrates - `zn.sqrt(...)`,
/// `zn.qr(...)`. So the generator reads the example, collects those names, and emits a fold for
/// each **immediately after the example**. No markers to place, none to keep matched, and none to
/// go stale when prose moves: the fold follows the example that earned it because it is derived
/// from the example's own text.
///
/// ** THE EXAMPLES THEMSELVES ARE NOT TOUCHED. They stay exactly as written and stay visible -
/// the folds are added after them, collapsed, so the page reads as it did.
///
/// * Idempotent: any previously generated block is stripped before the new ones are written, so
/// running the tool twice gives the same file. A generator that appends is a generator that grows
/// its output every build.
fn insertSourceFolds(
    gpa: Allocator,
    doc: []const u8,
    parsed: []const Parsed,
    emitted: *usize,
) ![]u8 {
    const open_tag: []const u8 = "<div class=\"zn-source\">";
    const close_tag: []const u8 = "</div><!--/zn-source-->";

    // Strip what a previous run wrote.
    var stripped: ArrayList(u8) = .empty;
    var scan: usize = 0;
    while (indexOfPos(u8, doc, scan, open_tag)) |hit| {
        const end: usize = indexOfPos(u8, doc, hit, close_tag) orelse {
            std.process.fatal("zimrnum_ref: a generated source block is not closed", .{});
        };
        // * Back up over the newline emitted before the block, or each run leaves one more
        // behind and the file grows by 52 blank lines a build. Caught by diffing two runs, which
        // is the only check that can see it - a generator that is nearly idempotent looks
        // idempotent until someone builds twice.
        var keep_to: usize = hit;
        if (keep_to > 0 and doc[keep_to - 1] == '\n') {
            keep_to -= 1;
        }
        try stripped.appendSlice(gpa, doc[scan..keep_to]);
        scan = end + close_tag.len;
    }
    try stripped.appendSlice(gpa, doc[scan..]);
    const clean: []const u8 = stripped.items;

    // The reference table is an index, not prose; its examples are the signatures themselves.
    const prose_end: usize = indexOf(u8, clean, "id=\"reference\"") orelse clean.len;

    var out: ArrayList(u8) = .empty;
    var cursor: usize = 0;
    // -- `<pre><code` WITHOUT THE CLOSING `>` --
    //
    // This was `"<pre><code>"`, an exact match, and then the docs restyling gave every block a
    // `class="zig"`. **148 of the tutorial's 241 example blocks silently stopped being checked**
    // - the scanner found 93 and reported success, so nothing said a word. The arity check has
    // been running on a minority of the document ever since.
    //
    // Matching the prefix and skipping to the `>` is what `doc-sync` had to be taught for the
    // same reason; the two scanners had the same bug three weeks apart.
    const example_open: []const u8 = "<pre><code";
    const example_close: []const u8 = "</code></pre>";
    while (indexOfPos(u8, clean, cursor, example_open)) |hit| {
        if (hit >= prose_end) {
            break;
        }
        const tag_end: usize = indexOfPos(u8, clean, hit, ">") orelse break;
        const body_at: usize = tag_end + 1;
        const body_end: usize = indexOfPos(u8, clean, body_at, example_close) orelse break;
        const after: usize = body_end + example_close.len;
        try out.appendSlice(gpa, clean[cursor..after]);
        cursor = after;

        // Which library functions does this example name? Each library is matched on its own alias.
        var named: ArrayList(Named) = .empty;
        for (parsed, 0..) |library, library_index| {
            const alias: []const u8 = library.library.alias;
            const decls: []const Extract = library.decls;
            const prefix: []const u8 = try allocPrint(gpa, "{s}.", .{alias});
            var probe: usize = body_at;
            while (indexOfPos(u8, clean[0..body_end], probe, prefix)) |at| {
                var stop: usize = at + prefix.len;
                while (stop < body_end and (std.ascii.isAlphanumeric(clean[stop]) or clean[stop] == '_')) {
                    stop += 1;
                }
                probe = stop;
                const name: []const u8 = clean[at + prefix.len .. stop];
                if (name.len == 0) {
                    continue;
                }
                // ARITY: THE HALF A FOLD DOES NOT PROVE
                //
                // Attaching a fold proves the NAME resolves. It says nothing about how the example
                // CALLS it - so `zn.takeRows(gpa, column, rows)` still folds after the signature
                // gained a `comptime T`, still reads plausibly, and costs a reader who copies it an
                // hour. This counts the arguments and compares.
                //
                // Counting is by commas at depth one, with nested calls and `&.{ ... }` literals
                // skipped over. A `try` prefix or a trailing `catch` does not change the count.
                if (clean[stop] == '(') {
                    var depth: usize = 0;
                    var given: usize = 0;
                    var arg_start: usize = 0;
                    var arg_text: ArrayList([]const u8) = .empty;
                    defer arg_text.deinit(gpa);
                    var in_arg: bool = false;
                    // A COMMA INSIDE A STRING IS NOT AN ARGUMENT SEPARATOR
                    //
                    // `zn.einsum(f64, "ij,jk->ik", out, .{ a, b })` has four arguments and five
                    // commas. A character scanner that does not know about quotes reads it as five,
                    // which is how this check first accused a correct example.
                    var in_string: bool = false;
                    var walk_at: usize = stop;
                    while (walk_at < body_end) : (walk_at += 1) {
                        if (in_string) {
                            if (clean[walk_at] == '"' and clean[walk_at - 1] != '\\') {
                                in_string = false;
                            }
                            continue;
                        }
                        if (clean[walk_at] == '"') {
                            in_string = true;
                            if (depth == 1) {
                                in_arg = true;
                            }
                            continue;
                        }
                        // A LINE COMMENT IS NOT AN ARGUMENT
                        //
                        // `.{},  // PpoConfig defaults` is one argument with a note after it. The
                        // segment scan counted the note as content, so a five-argument call with a
                        // trailing comment read as six - and the check accused a correct example,
                        // which is the same class of false positive the string-literal case was.
                        if (clean[walk_at] == '/' and walk_at + 1 < body_end and clean[walk_at + 1] == '/') {
                            while (walk_at < body_end and clean[walk_at] != '\n') {
                                walk_at += 1;
                            }
                            continue;
                        }
                        switch (clean[walk_at]) {
                            '(', '{', '[' => depth += 1,
                            ')', '}', ']' => {
                                depth -= 1;
                                if (depth == 0) {
                                    if (in_arg) {
                                        try arg_text.append(gpa, trimArg(clean[arg_start..walk_at]));
                                        given += 1;
                                    }
                                    break;
                                }
                            },
                            ',' => if (depth == 1) {
                                if (in_arg) {
                                    try arg_text.append(gpa, trimArg(clean[arg_start..walk_at]));
                                    given += 1;
                                }
                                in_arg = false;
                            },
                            ' ', '\n' => {},
                            else => if (depth == 1) {
                                if (!in_arg) {
                                    arg_start = walk_at;
                                }
                                in_arg = true;
                            },
                        }
                    }
                    for (decls) |decl| {
                        if (!eql(u8, decl.name, name)) {
                            continue;
                        }
                        if (decl.params) |wants| {
                            if (given != wants) {
                                std.process.fatal(
                                    "zimrnum_ref: the tutorial calls {s}.{s} with {d} argument(s); " ++
                                        "it takes {d}. Fix the example or the function.",
                                    .{ alias, name, given, wants },
                                );
                            }

                            // -- TYPE SLOTS, now that the arity agrees --
                            //
                            // Only the `comptime ...: type` positions are judged. A scalar type name
                            // in a VALUE slot, or a literal in a TYPE slot, is wrong whatever the
                            // surrounding types resolve to - no type checker needed. Everything
                            // else is left alone deliberately: an identifier could name either.
                            if (arg_text.items.len == decl.type_params.len) {
                                for (arg_text.items, decl.type_params, 0..) |arg, is_type_slot, idx| {
                                    if (is_type_slot and isClearlyNotAType(arg)) {
                                        std.process.fatal(
                                            "zimrnum_ref: the tutorial passes `{s}` as argument {d} " ++
                                                "of {s}.{s}, but that parameter is `comptime …: type`.",
                                            .{ arg, idx + 1, alias, name },
                                        );
                                    }
                                    if (!is_type_slot and isScalarTypeName(arg)) {
                                        std.process.fatal(
                                            "zimrnum_ref: the tutorial passes the TYPE `{s}` as " ++
                                                "argument {d} of {s}.{s}, which takes a value there.",
                                            .{ arg, idx + 1, alias, name },
                                        );
                                    }
                                }
                            }
                        }
                    }
                }
                var already: bool = false;
                for (named.items) |seen| {
                    if (seen.library == library_index and eql(u8, seen.name, name)) {
                        already = true;
                    }
                }
                if (!already) {
                    try named.append(gpa, .{ .library = library_index, .name = name });
                }
            }
        }
        if (named.items.len == 0) {
            continue;
        }

        var wrote_any: bool = false;
        var body: ArrayList(u8) = .empty;
        for (named.items) |entry| {
            const name: []const u8 = entry.name;
            for (parsed[entry.library].decls) |decl| {
                if (!eql(u8, decl.name, name)) {
                    continue;
                }
                try body.appendSlice(gpa, "<details class=\"src-fold\"><summary><code>");
                try body.appendSlice(gpa, name);
                try body.appendSlice(gpa, "</code></summary><pre><code class=\"zig\">");
                try appendEscaped(gpa, &body, decl.source);
                try body.appendSlice(gpa, "</code></pre></details>\n");
                emitted.* += 1;
                wrote_any = true;
                break;
            }
        }
        if (wrote_any) {
            try out.appendSlice(gpa, "\n");
            try out.appendSlice(gpa, open_tag);
            try out.appendSlice(gpa, "\n");
            try out.appendSlice(gpa, body.items);
            try out.appendSlice(gpa, close_tag);
        }
    }
    try out.appendSlice(gpa, clean[cursor..]);
    return out.items;
}

/// The identifier `text` starts with, or null.
fn leadingIdentifier(text: []const u8) ?[]const u8 {
    var end: usize = 0;
    while (end < text.len and (std.ascii.isAlphanumeric(text[end]) or text[end] == '_')) {
        end += 1;
    }
    return if (end == 0) null else text[0..end];
}

/// The declared name on a `pub fn` / `pub const` line, or null.
fn declName(line: []const u8) ?[]const u8 {
    const trimmed: []const u8 = trim(u8, line, " ");
    const rest: []const u8 = if (startsWith(u8, trimmed, "pub fn "))
        trimmed["pub fn ".len..]
    else if (startsWith(u8, trimmed, "pub const "))
        trimmed["pub const ".len..]
    else
        return null;
    return leadingIdentifier(rest);
}

/// The name a top-level declaration line declares, `pub` or not: the owner of the methods indented below it, as
/// `Graph` is of every method in `pub fn Graph(comptime T: type) type`. Null for an indented line.
fn topLevelName(line: []const u8) ?[]const u8 {
    const keywords = [_][]const u8{ "pub fn ", "pub const ", "fn ", "const " };
    for (keywords) |keyword| {
        if (startsWith(u8, line, keyword)) {
            return leadingIdentifier(line[keyword.len..]);
        }
    }
    return null;
}

/// Every top-level declaration in `path`, with its exact span.
///
/// -- *** THE COMPILER'S PARSER, NOT A BRACE COUNTER --
///
/// Slicing from `pub fn NAME(` to a matching `}` by counting braces is thirty lines and wrong:
/// zimrnum contains `"{d}"` format strings and comments with braces, and a counter cannot tell
/// those from code. `std.zig.Ast` is the parser the compiler uses, ships with it, and gives each
/// declaration's first and last token directly. **It is exact by construction rather than exact
/// until someone writes an unusual string.**
///
/// * The span starts at the first doc-comment token, so a fold shows the documentation with the
/// code - which is most of what a reader wants and all of what makes the doc comment worth
/// writing.
///
/// * Tests are skipped: only `fn_decl` and the `const` forms are collected, and a `test` block is
/// neither.
fn extractDeclarations(
    gpa: Allocator,
    source: [:0]const u8,
    source_path: []const u8,
) ![]Extract {
    var ast: std.zig.Ast = try .parse(gpa, source, .{});
    defer ast.deinit(gpa);
    if (ast.errors.len != 0) {
        std.process.fatal("zimrnum_ref: {s} did not parse; {d} errors", .{ source_path, ast.errors.len });
    }
    var out: ArrayList(Extract) = .empty;
    for (ast.rootDecls()) |node| {
        const tag: std.zig.Ast.Node.Tag = ast.nodeTag(node);
        const is_decl: bool = tag == .fn_decl or tag == .simple_var_decl or
            tag == .aligned_var_decl or tag == .global_var_decl;
        if (!is_decl) {
            continue;
        }
        // Count the parameters by walking the prototype's tokens between its parentheses at
        // depth one - commas plus one, or zero for `()`. The AST has a full `fnProto` view but
        // it needs a buffer and several node kinds; this is the same answer in five lines.
        var param_count: ?usize = null;
        if (tag == .fn_decl) {
            var t: std.zig.Ast.TokenIndex = ast.firstToken(node);
            const stop: std.zig.Ast.TokenIndex = ast.lastToken(node);
            // COUNT SEGMENTS WITH CONTENT, NOT COMMAS PLUS ONE
            //
            // `zig fmt` puts a TRAILING COMMA on every multiline parameter list, so
            // `commas + 1` counts one parameter too many for exactly the declarations this
            // file is full of. Counting segments that actually contain something is immune.
            var depth: usize = 0;
            var counted: usize = 0;
            var in_segment: bool = false;
            while (t <= stop) : (t += 1) {
                switch (ast.tokenTag(t)) {
                    .l_paren => depth += 1,
                    .r_paren => {
                        depth -= 1;
                        if (depth == 0) {
                            if (in_segment) {
                                counted += 1;
                            }
                            break;
                        }
                    },
                    .comma => if (depth == 1) {
                        if (in_segment) {
                            counted += 1;
                        }
                        in_segment = false;
                    },
                    else => if (depth == 1) {
                        in_segment = true;
                    },
                }
            }
            param_count = counted;
        }

        // -- WHICH PARAMETERS ARE `comptime <name>: type` --
        //
        // Walked from the fn proto rather than the token stream used above, because the proto
        // hands back each parameter's type NODE and the answer is then exact: the type
        // expression is the single token `type`. A token scan would have to re-derive where one
        // parameter ends and the next begins, which is the part the arity counter above already
        // gets subtly wrong on nested parens.
        var type_flags: ArrayList(bool) = .empty;
        if (tag == .fn_decl) {
            var proto_buf: [1]std.zig.Ast.Node.Index = undefined;
            if (ast.fullFnProto(&proto_buf, node)) |proto| {
                var params: std.zig.Ast.full.FnProto.Iterator = proto.iterate(&ast);
                while (params.next()) |param| {
                    const is_type: bool = blk: {
                        const type_node: std.zig.Ast.Node.Index =
                            param.type_expr orelse break :blk false;
                        const first: std.zig.Ast.TokenIndex = ast.firstToken(type_node);
                        const last: std.zig.Ast.TokenIndex = ast.lastToken(type_node);
                        if (first != last) {
                            break :blk false;
                        }
                        break :blk eql(u8, ast.tokenSlice(first), "type");
                    };
                    try type_flags.append(gpa, is_type);
                }
            }
        }
        const first: std.zig.Ast.TokenIndex = ast.firstToken(node);
        const last: std.zig.Ast.TokenIndex = ast.lastToken(node);
        var begin: usize = ast.tokenStart(first);
        // Walk back over any doc comment attached to this declaration.
        var probe: std.zig.Ast.TokenIndex = first;
        while (probe > 0 and ast.tokenTag(probe - 1) == .doc_comment) {
            probe -= 1;
            begin = ast.tokenStart(probe);
        }
        const last_start: usize = ast.tokenStart(last);
        var end: usize = last_start;
        while (end < source.len and source[end] != '\n') {
            end += 1;
        }
        const text: []const u8 = source[begin..@min(end + 1, source.len)];
        // * The name comes from the DECLARATION line, not the first line of the span: the span
        // begins at the doc comment, so its first line is prose.
        const decl_line: []const u8 = source[ast.tokenStart(first)..@min(ast.tokenStart(first) + 200, source.len)];
        const line_end: usize = indexOfScalar(u8, decl_line, '\n') orelse decl_line.len;
        const name: []const u8 = declName(decl_line[0..line_end]) orelse continue;
        try out.append(gpa, .{
            .name = name,
            .source = text,
            .params = param_count,
            .type_params = try type_flags.toOwnedSlice(gpa),
        });
    }
    return out.items;
}

/// The declaration as it appears, minus the `pub fn ` / `pub const ` prefix and any trailing `{`.
/// The signature, spanning as many lines as the declaration takes, flattened to one.
///
/// A MULTI-LINE DECLARATION IS THE COMMON CASE, NOT THE EXCEPTION
///
/// The `fn-args-multiline` lint rule requires one parameter per line for anything with three or
/// more, so most of this library's declarations span several lines. Reading only the first gave
/// signatures like `varianceAxis(` and `where(` - a column showing the opening bracket and
/// nothing else.
///
/// So this walks forward from the declaration to the `{` that opens the body, collapsing runs of
/// whitespace. `allocator` is written into the returned buffer, which the caller owns.
fn declSignature(gpa: Allocator, source: []const u8, line_start: usize) ![]const u8 {
    const trimmed_start: usize = blk: {
        var i: usize = line_start;
        while (i < source.len and source[i] == ' ') : (i += 1) {}
        break :blk i;
    };
    const head: []const u8 = source[trimmed_start..];
    const skip: usize = if (startsWith(u8, head, "pub fn "))
        "pub fn ".len
    else if (startsWith(u8, head, "pub const "))
        "pub const ".len
    else
        0;
    var at: usize = trimmed_start + skip;
    // To the `{` that opens the body, or the end of the line for a `const` with no body. A
    // declaration's parameter list can contain braces - `&.{ ... }` in a default - so the scan
    // tracks paren depth and stops at a brace only outside them.
    var depth: usize = 0;
    var out: ArrayList(u8) = .empty;
    var last_was_space: bool = false;
    while (at < source.len) : (at += 1) {
        const c: u8 = source[at];
        if (c == '(') {
            depth += 1;
        } else if (c == ')') {
            if (depth > 0) {
                depth -= 1;
            }
        } else if (c == '{' and depth == 0) {
            break;
        } else if (c == '\n' and depth == 0) {
            // A `pub const X = 3;` ends at its line; a multi-line fn is still inside parens.
            break;
        }
        if (c == ' ' or c == '\n' or c == '\t') {
            if (!last_was_space and out.items.len > 0) {
                try out.append(gpa, ' ');
            }
            last_was_space = true;
            continue;
        }
        last_was_space = false;
        try out.append(gpa, c);
    }
    // TIDY THE SEAMS THE FLATTENING LEAVES
    //
    // Collapsing newlines to spaces puts one after the opening `(` and one before the closing
    // one, and `zig fmt`'s trailing comma on a multi-line list becomes `, )`. None of that is
    // wrong, and all of it reads as sloppy in a reference column.
    var tidy: ArrayList(u8) = .empty;
    var i: usize = 0;
    while (i < out.items.len) : (i += 1) {
        const c: u8 = out.items[i];
        // A space right after `(`.
        if (c == ' ' and tidy.items.len > 0 and tidy.items[tidy.items.len - 1] == '(') {
            continue;
        }
        // `, )` and ` )` before a close.
        if ((c == ',' or c == ' ') and i + 2 <= out.items.len) {
            var look: usize = i;
            while (look < out.items.len and (out.items[look] == ',' or out.items[look] == ' ')) {
                look += 1;
            }
            if (look < out.items.len and out.items[look] == ')') {
                i = look - 1;
                continue;
            }
        }
        try tidy.append(gpa, c);
    }
    const flat: []const u8 = std.mem.trimEnd(u8, tidy.items, " ");
    return std.mem.trimEnd(u8, std.mem.trimEnd(u8, flat, "="), " ");
}

/// The command line (std's cli, `src/command_line.zig`): none - but the parser still gives it `--help` and refuses
/// an argument it would otherwise ignore.
const NoArgs = struct {};

const zimrnum_ref_cli: cli.Config(NoArgs) = .{
    .prog = "zig build zimrnum-ref",
    .description = "Regenerates each library's reference table and source folds in its tutorial.",
};

/// Rewrite one library's page: its source folds (for every library its examples call), its reference table, and a
/// check of its section numbers.
fn documentLibrary(
    init: std.process.Init,
    gpa: Allocator,
    limit: Io.Limit,
    entry: Parsed,
    all: []const Parsed,
    used: *[notes.len]bool,
) !void {
    const library: Library = entry.library;
    const source: []const u8 = entry.source;
    const doc: []u8 = try Io.Dir.cwd().readFileAlloc(init.io, library.page_path, gpa, limit);
    const sweep: []const u8 = if (library.sweep_path) |sweep_path|
        try Io.Dir.cwd().readFileAlloc(init.io, sweep_path, gpa, limit)
    else
        "";
    var with_kernel: usize = 0;

    // -- *** THE SOURCE FOLDS, BEFORE THE TABLE --
    //
    // The table splice searches for its header in `doc`, so the folds have to be in place first
    // or the second transform would be working on a stale string. Both are pure functions of the
    // source, so running them in this order twice gives the same file.
    var folds: usize = 0;
    const doc_with_folds: []u8 = try insertSourceFolds(gpa, doc, all, &folds);

    var rows: ArrayList(u8) = .empty;
    var count: usize = 0;
    var missing: ArrayList(u8) = .empty;

    // The type the methods below belong to, for their owner notes (`noteFor`).
    var owner: []const u8 = "";
    var cursor: usize = 0;
    while (cursor < source.len) {
        const line_start: usize = cursor;
        const line_stop: usize = indexOfScalarPos(u8, source, cursor, '\n') orelse
            source.len;
        cursor = line_stop + 1;
        const line: []const u8 = source[line_start..line_stop];
        if (topLevelName(line)) |top_level| {
            owner = top_level;
        }
        const name: []const u8 = declName(line) orelse continue;
        const is_method: bool = line.len > 0 and line[0] == ' ';
        const text: []const u8 = if (noteFor(if (is_method) owner else "", name)) |note_index| blk: {
            used[note_index] = true;
            break :blk notes[note_index].text;
        } else blk: {
            try missing.appendSlice(gpa, name);
            try missing.append(gpa, ' ');
            break :blk "";
        };
        try rows.appendSlice(gpa, "<tr><td><code>");
        try rows.appendSlice(gpa, name);
        try rows.appendSlice(gpa, "</code></td><td><code>");
        try appendEscaped(gpa, &rows, try declSignature(gpa, source, line_start));
        try rows.appendSlice(gpa, "</code></td><td>");
        // * A METHOD IS NEITHER. `Graph.add` shares a name with the module-level `add` that has a
        // kernel, but the graph runs on the host; showing the kernel there would be a false
        // claim. Methods are marked as such and the lookup is skipped.
        if (is_method) {
            try rows.appendSlice(gpa, "<span class=\"host\">method</span>");
        } else if (try kernelsFor(gpa, sweep, library.alias, name)) |kernels| {
            try rows.appendSlice(gpa, "<code>");
            try rows.appendSlice(gpa, kernels);
            try rows.appendSlice(gpa, "</code>");
            with_kernel += 1;
        } else {
            try rows.appendSlice(gpa, "<span class=\"host\">host</span>");
        }
        try rows.appendSlice(gpa, "</td><td>");
        try rows.appendSlice(gpa, text);
        try rows.appendSlice(gpa, "</td></tr>\n");
        count += 1;
    }

    const header_at: usize = indexOf(u8, doc_with_folds, table_header) orelse {
        std.process.fatal("{s}: reference table header not found", .{library.page_path});
    };
    const rows_start: usize = header_at + table_header.len;
    const rows_end: usize = indexOfPos(u8, doc_with_folds, rows_start, "</table>") orelse {
        std.process.fatal("{s}: reference table is not closed", .{library.page_path});
    };

    var out: ArrayList(u8) = .empty;
    try out.appendSlice(gpa, doc_with_folds[0..rows_start]);
    try out.append(gpa, '\n');
    try out.appendSlice(gpa, rows.items);
    try out.appendSlice(gpa, doc_with_folds[rows_end..]);
    try Io.Dir.cwd().writeFile(init.io, .{ .sub_path = library.page_path, .data = out.items });

    // A second note under a name already used is dead text, because `noteFor` returns the first.
    // Reported, not fatal - see the note on `reportDuplicateNotes`.

    // A declaration with no note is the one failure this tool can still have, so it names them
    // rather than leaving a silently blank column.
    if (missing.items.len > 0) {
        std.process.fatal(
            "zimrnum_ref: {d} rows written, but these have no note: {s}",
            .{ count, missing.items },
        );
    }
    // -- *** THE HEADING NUMBERS ARE CHECKED, BECAUSE NOTHING ELSE WAS CHECKING THEM --
    //
    // Four separate `h2` sections had all numbered their subsections `14.x`: every time a section
    // was inserted the ones after it kept their old prefix, and the drift was invisible because
    // the reference-table test only compares declarations. **Fourteen headings were wrong before
    // anyone looked.** Numbering is the reader's map of the document, so it gets a gate.
    //
    // * Every `h3` must carry its enclosing `h2`'s number and count up from 1 within it.
    {
        var section: usize = 0;
        var subsection: usize = 0;
        var scan: usize = 0;
        while (indexOfPos(u8, doc_with_folds, scan, "<h")) |hit| {
            if (hit + 3 >= doc_with_folds.len or
                (doc_with_folds[hit + 2] != '2' and doc_with_folds[hit + 2] != '3'))
            {
                scan = hit + 2;
                continue;
            }
            const close: usize = indexOfScalarPos(u8, doc_with_folds, hit, '>') orelse break;
            const number_end: usize =
                std.mem.indexOfAnyPos(u8, doc_with_folds, close + 1, " .<") orelse break;
            const number: usize =
                parseInt(usize, doc_with_folds[close + 1 .. number_end], 10) catch {
                    scan = close;
                    continue;
                };
            if (doc_with_folds[hit + 2] == '2') {
                section = number;
                subsection = 0;
            } else {
                subsection += 1;
                if (number != section) {
                    std.process.fatal(
                        "zimrnum_ref: heading {d}.x sits under section {d}",
                        .{ number, section },
                    );
                }
                const dot: usize = number_end;
                const sub_end: usize =
                    std.mem.indexOfAnyPos(u8, doc_with_folds, dot + 1, " <") orelse break;
                const sub: usize =
                    parseInt(usize, doc_with_folds[dot + 1 .. sub_end], 10) catch 0;
                if (sub != subsection) {
                    std.process.fatal(
                        "zimrnum_ref: heading {d}.{d} should be {d}.{d}",
                        .{ number, sub, section, subsection },
                    );
                }
            }
            scan = close;
        }
    }

    const msg: []u8 = try allocPrint(
        gpa,
        "zimrnum_ref: {d} rows, {d} with a kernel, {d} source folds -> {s}\n",
        .{ count, with_kernel, folds, library.page_path },
    );
    try Io.File.stdout().writeStreamingAll(init.io, msg);
}

pub fn main(init: std.process.Init) !void {
    _ = cli.args(&init, NoArgs, zimrnum_ref_cli);
    var arena: ArenaAllocator = .init(init.gpa);
    defer arena.deinit();
    const gpa: Allocator = arena.allocator();
    const limit: Io.Limit = .limited(16 * 1024 * 1024);

    // Every library is read and parsed first: a page's examples may call any of them.
    var parsed: [libraries.len]Parsed = undefined;
    for (libraries, &parsed) |library, *entry| {
        const source: []u8 = try Io.Dir.cwd().readFileAlloc(init.io, library.source_path, gpa, limit);
        const sentinel: [:0]u8 = try gpa.allocSentinel(u8, source.len, 0);
        @memcpy(sentinel[0..source.len], source);
        entry.* = .{
            .library = library,
            .source = source,
            .decls = try extractDeclarations(gpa, sentinel, library.source_path),
        };
    }
    // Which notes some row used, across every page: an owner note none used is dead.
    var used: [notes.len]bool = @splat(false);
    for (parsed) |entry| {
        try documentLibrary(init, gpa, limit, entry, &parsed, &used);
    }
    try reportDuplicateNotes(gpa);
    try failOnUnusedOwnerNotes(gpa, &used);
}
