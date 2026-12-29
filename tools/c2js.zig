//! lint:off std-math: c2js is a standalone host-only transpiler - Zig-emitted C in,
//! JavaScript out. It never reaches a shader, so the GPU-portability reason for the
//! std.math ban does not apply, and it should stay extractable from zimr without
//! dragging zimrmath along for a single NaN constant.
//! c_to_js.zig - a single-file C -> JavaScript transpiler, written in Zig.
//!
//! ===========================================================================
//! BIG PICTURE
//! ===========================================================================
//!
//! This program turns C into JavaScript. It exists to be the last stage of a
//! larger toolchain:
//!
//!     your.zig  --(zig build-obj -ofmt=c)-->  your.c  --(this tool)-->  your.js
//!
//! Zig's own C backend emits the middle artifact; this tool finishes the job.
//! The intended use is to author browser code (a game's host/bridge, or an
//! entire program) in Zig and run it as JavaScript without hand-writing any JS,
//! either instead of or alongside a wasm build of the same Zig.
//!
//! It is NOT a general C compiler. It targets exactly the dialect Zig's C
//! backend produces: a heavily-lowered, SSA-like C with a known, narrow shape
//! (see "INPUT DIALECT" below). Fed arbitrary hand-written C, it will mis-parse
//! or silently emit wrong output. Fed Zig-C-backend output, it is faithful.
//!
//! The generated JavaScript is intentionally unreadable: temporaries keep their
//! C names (t0, t1, ...), control flow is a state machine, and memory is a typed
//! array. Readability of the output is a non-goal - it is meant to be run, and
//! debugged via a JS->C source map (emitted on request; see "SOURCE MAPS").
//!
//! I/O contract:
//!   * Reads C from stdin, writes JS to stdout.
//!   * `c_to_js            < in.c > out.js`     plain filter, no map.
//!   * `c_to_js <basename> < in.c > out.js`     also writes "<basename>.js.map"
//!                                              and appends a sourceMappingURL.
//!   * `c_to_js --html ... < in.c > out.html`   the JS wrapped in a page (`main`).
//!     A page may name a main script that is JavaScript already - a file an
//!     earlier run made (`--main-js-embed`) or a URL (`--external-js`) - and
//!     that run transpiles nothing and reads nothing from stdin.
//!   * Uses std.Io (File/Dir via init.io) for all I/O, so it builds and runs on
//!     Linux and Windows alike. main takes `std.process.Init` (Zig master).
//!   * All allocation is from one ArenaAllocator freed at exit: the transpiler
//!     never frees individually and never needs to.
//!
//! ===========================================================================
//! THE FOUR-STAGE PIPELINE (top to bottom in this file)
//! ===========================================================================
//!
//!   preprocess  ->  lex  ->  parse (recursive descent)  ->  lower + emit
//!
//! (1) PREPROCESS (`preprocess`)
//!     The C-backend output contains only object-like `#define`s (for renaming
//!     mangled symbols to friendly names) and one `#include`. We do NOT run a
//!     real C preprocessor. We:
//!       - capture single-token object-like `#define NAME REPL` into a map
//!         (function-like macros, i.e. `NAME(...)`, are ignored), and
//!       - delete every `#`-directive line (replacing it with a blank line so
//!         source-line numbers are preserved for the source map).
//!     The captured defines are applied later as identifier renames
//!     (`applyDefine`): a mangled function symbol like `zimr_run__384` carries a
//!     `#define zimr_run__384 zimr_run`, so call sites can use the friendly name.
//!     GLOBALS get no such define and are referred to by their mangled name.
//!
//! (2) LEX (`Lexer`)
//!     A hand-written tokenizer producing `Token{ kind, text, line }`. Token
//!     kinds: ident, number, str, punct, eof. Notable rules:
//!       - Punctuators are longest-match from a fixed table (so `<<=` beats `<<`
//!         beats `<`).
//!       - Numbers consume digits, hex (0x...), '.', identifier-chars (suffixes
//!         like u/U/l/L and hex letters), AND a sign immediately following an
//!         exponent marker e/E/p/P (so `1.0e-14` and `0x1p+3` stay one token).
//!       - String/char literal bodies are captured WITHOUT surrounding quotes,
//!         with escapes left raw for `decodeCString` to interpret later.
//!       - `line` is the 1-based line in the PREPROCESSED C (computed in the
//!         tokenize loop in main by counting newlines up to each token's start).
//!         It is the sole input to the source map.
//!
//! (3) PARSE (`Transpiler`, recursive descent over the token slice)
//!     There is no separate AST type for the whole program; parsing is
//!     interleaved with code generation. The unit of work is the function. For
//!     each function the parser builds a small statement tree (`Stmt`) for the
//!     body, then that tree is lowered (stage 4). Expressions are NOT kept as a
//!     tree: they are translated directly to JavaScript strings during parsing
//!     by a precedence-climbing expression parser. So "parsing an expression"
//!     and "emitting that expression's JS" are the same step, and most of the
//!     translation logic lives in the expression layer.
//!
//!     Two prepasses run once over ALL tokens before any function is emitted:
//!       - `prescanData`: finds initialized string-literal statics
//!         (`name = { "..." }`) and lays their decoded bytes into the data
//!         image; records name -> heap offset in `globals`.
//!       - `prescanScalarGlobals`: finds `static <scalar> name = <init>;` and
//!         fixed-array globals (the `arr_..._...` wrapper structs) and gives each
//!         a heap slot (scalars seeded little-endian with the parsed initial
//!         value; arrays zeroed). Also recorded in `globals`.
//!     Struct/union definitions encountered at top level are parsed by
//!     `parseStructDef` into `structs` (tag -> {size, fields[]}); each field has
//!     a byte offset and scalar type. Everything else at top level that isn't a
//!     function definition (typedefs, prototypes, dead `builtin_*` data, etc.)
//!     is skipped tolerantly (`skipDecl` / brace-matching in `parseTopLevel`).
//!
//! (4) LOWER + EMIT
//!     a. CONTROL-FLOW LOWERING (`flatten`): the `Stmt` tree is flattened into a
//!        linear list of `FlowOp` (line | ret | label | goto | cgoto). if/while/for/
//!        switch/break/continue are all rewritten into conditional gotos against
//!        fresh labels. break/continue resolve against `brk_stack`/`cont_stack`.
//!        This is what lets us accept the C backend's own goto-heavy output AND
//!        normalize our own structured statements into the same currency.
//!     b. CODEGEN (`emitBody`): if a function's op list has no labels/gotos, it
//!        is emitted as straight-line statements. Otherwise it is emitted as a
//!        TRAMPOLINE: ops are split into basic blocks at labels, and the body
//!        becomes `let __s = 0; __loop: while (true) { switch (__s) { case i: ...
//!        __s = j; break; ... default: break __loop; } }`. Every goto becomes
//!        "__s = <block index>; break;"; every cgoto becomes a guarded version;
//!        fallthrough between adjacent blocks is inserted explicitly. This single
//!        mechanism expresses arbitrary gotos, loops, and switches uniformly.
//!
//! ===========================================================================
//! INPUT DIALECT - the exact C shapes this tool recognizes
//! ===========================================================================
//! Everything below is what Zig's C backend actually emits; the parser keys off
//! these shapes. If a shape changes upstream, the corresponding handler must.
//!
//!   * Functions: friendly name via `#define mangled friendly`; SSA temporaries
//!     `t0..tN` declared at the top of the body; one statement per line.
//!   * Integer wrapping arithmetic via helpers, NOT raw operators:
//!         a +% b   -> zig_addw_u32(a, b, 32)     (also subw/mulw, i-variants)
//!         mul      -> ...mulw...: Math.imul for <=32-bit; BigInt * for 64/128-bit
//!         x << n   -> zig_shlw_u32(x, n, 32)      (32-bit: <<; 64/128-bit: BigInt <<)
//!         x >> n   -> zig_shr_u32(x, n)           (32-bit: >>>/>>; 64/128-bit: BigInt >>)
//!         mask/ext -> zig_wrap_u32(x, bits) / zig_wrap_i32(x, bits)
//!     Plain `/` and `%` are emitted directly (and mapped directly).
//!   * Float arithmetic also via helpers: zig_add_f32/f64, zig_sub_*, zig_mul_*,
//!     zig_div_* - mapped to JS +,-,*,/ . f64 ops are plain; f32 ops (plus the
//!     f32 math intrinsics and f64->f32 narrowing) are wrapped in Math.fround so
//!     single-precision results are bit-exact with native.
//!   * Float literals: `zig_make_f64(<hexfloat>, <u64 bits>)` /
//!     `zig_make_f32(...)`. Decimal float literals are NEVER emitted by the
//!     backend (so the hexfloat path is the real one).
//!   * Int<->float conversions are runtime-helper calls treated as identity or
//!     Math.trunc (e.g. zig_floatunsidf/floatsidf -> identity; zig_fixdfsi ->
//!     Math.trunc; zig_extendsfdf (f32->f64 widen) -> identity; zig_truncdfsf
//!     (f64->f32 narrow) -> Math.fround). See `tryBuiltinCall`.
//!   * Integer literal wrappers: `UINT32_C(0x...)`, `-INT64_C(1)`, `NULL`.
//!   * Control flow: EVERY loop/branch/ternary is lowered by the backend to
//!     goto + labels; we re-flatten and trampoline it (above).
//!   * Memory shapes (see next section): globals via cast-pointer deref
//!     `(*((T*)&name))`, or since Zig 0.17 the untyped `(*(&name))` (typed from the
//!     declaration, `global_scalars`); fixed arrays wrapped as `struct arr_<N>_<elem>_<id>
//!     { T array[N]; }`; struct fields via pointer-into-struct `&p->field` /
//!     `&local.field` then `*`. Nested/optional/union payload stores arrive as
//!     `*(&LVALUE)` (e.g. `*(&(&opt->payload)->v) = x`); a small recursive lvalue
//!     resolver (`parseLValueAddr`) walks the cast/`&`/`.`/`->`/`[]` chain to one
//!     address + element type, so the read/store hits the correct heap view.
//!     Static global initializers are written into the data image exactly,
//!     including out-of-order designated ones (`{ .is_null = true, .payload =
//!     {...} }`), so a `?T = null` / `bool` global keeps its initial value; `bool`
//!     is a one-byte (byte-addressed) type. Each element is a constant in a small
//!     grammar (`evaluateConstant`): signs, parentheses, casts - an integer cast
//!     keeps the bits its type holds, so an undefined pointer written as
//!     `((T const *)0xaaaaaaaaul)` keeps its 0xaa fill - integers with suffixes,
//!     integer macros whose argument is itself a constant (`INT32_C(-1)`),
//!     character constants, NULL, true, false, type-limit macros, and floats by
//!     their bits (`zig_make_f32`, the special-float makers). A byte array is
//!     written as a string literal up to 4 095 bytes - a long one split into
//!     adjacent literals, which are joined as C joins them, after decoding each
//!     (`mergeAdjacentStringLiterals`) - and from 4 096 bytes as a list of
//!     character constants, one hex escape per byte. A pointer element names a
//!     whole global, whose offset it gets, or an address-taken function, whose
//!     `__FTABLE` index it gets - so a vtable in a constant calls what one built
//!     at run time would (`applyRelocations`).
//!
//!     Nothing in the data image is a guess. An initializer element, a field, a
//!     struct layout or an address the converter does not model is a FATAL
//!     diagnostic naming its C line (`noteUnmodeledAt`, `noteUnreadableConstant`),
//!     and the run fails: a constant read wrongly would be silently wrong in every
//!     page built from it.
//!   * extern functions with no library name (`extern fn js_get(...)`) become
//!     bare `js_get(...)` call sites; a non-`zig_*` callee is emitted verbatim,
//!     so it only needs to EXIST at runtime - which the kernel and the program's
//!     own definitions provide. (Unrecognized `zig_*` helpers are handled or
//!     marked by `tryBuiltinCall`, never emitted as a bare undefined call.)
//!
//! ===========================================================================
//! THE MEMORY MODEL - one flat heap, typed-array views
//! ===========================================================================
//! Anything with an address lives in a single ArrayBuffer `__MEM`, viewed
//! through `__HEAP8/U8/16/U16/32/U32/F32/F64`. There is no malloc: all storage
//! is statically laid out at transpile time.
//!
//!   * SIZE: what the layout came to, in whole wasm pages of 64 KiB, and one
//!     megabyte more for the shadow stack where a program has one. The buffer can
//!     grow only in a program that calls `@wasmMemoryGrow` (`memoryLine`).
//!   * DATA IMAGE: `data` (a byte buffer) is filled by the prepasses starting at
//!     `data_base` (1024, leaving low addresses and 0=null clear). It is emitted
//!     as one base64 blob splatted into the heap at startup. `globals` maps each
//!     static name to its byte offset.
//!   * SCALAR LOAD/STORE: the backend reads/writes a scalar pointer `P` as
//!     `(*P)` and a global as `(*((T*)&name))`. Both are recognized
//!     (`tryDerefCast` / `tryDerefCastStore`) and become a typed-array access
//!     `__HEAP{view}[(addr) >> shift]`, choosing the view+shift from the element
//!     width/signedness/floatness.
//!   * POINTER ARITHMETIC: `(T*)<base> + <index>` scales the index by
//!     sizeof(T): `(base) + (index) * stride`. Handled inside the deref-cast
//!     paths so indexed array/element access works.
//!   * FIXED ARRAYS: `[N]T` is the wrapper struct `arr_<N>_<elem>_<id>`. The tag
//!     is parsed (`parseArrTag`) for N and element type. Element addresses
//!     (`&((arr_T*)&g)->array[i]`, or `name.array[i]`) resolve to
//!     `offset + i*elemsize` and route to the right heap view.
//!   * SLICES `[]T`: the backend lowers a slice to `struct slice_T { T *ptr;
//!     uintptr_t len; }` (ptr@0, len@4). `a.ptr[i]` is a heap load through the
//!     pointer field (`Field.ptr_elem` records the pointee so `arraySubscriptAddr`
//!     can scale by element size), `a.len` is the second word, and a slice range
//!     `arr[lo..hi]` is pointer arithmetic `(T*)&arr + lo` (scaled). A const array
//!     GLOBAL behind a slice has its initializer WRITTEN into the data image
//!     (`writeConstStruct`), not just zeroed. A local slice iterated IN PLACE is
//!     emitted by the backend not as a {ptr,len} struct but as a direct
//!     array-wrapper-pointer access `((arr_N_T*)((T*)&base + k))->array[i]`; the
//!     pointer cast records the wrapper tag so `->array[i]` (and `&...->array[i]`,
//!     which must yield an ADDRESS, not a load) resolve against it.
//!   * SCALAR @bitCast: `@bitCast` between same-size scalars (i32<->u32,
//!     f32<->u32, ...) is lowered by the backend to `memcpy(&dst, &src, N)` - a
//!     byte reinterpretation through the addresses of two LOCALS. Local scalars
//!     are JS variables, not heap-backed, so a literal heap memcpy is meaningless;
//!     `tryBuiltinCall` intercepts this exact shape and stages the bits through a
//!     shared typed-view scratch slot (`bitcast_slot`): store `src` via its own
//!     view, load `dst` via dst's view. Exact for int<->int AND float<->int.
//!   * LOCAL ARRAYS / LOCAL STRUCTS: a `[N]T` or struct local has its address
//!     taken, so it needs real backing memory; it is given a static scratch slot
//!     in the data image and registered like a global. Because slots are static,
//!     the function names are PURGED after each function (the per-function names
//!     in `local_array_names` are removed from `globals`/`array_elems`/etc.) so
//!     a later function's `t0` can't collide with an earlier one's. This is safe
//!     only because execution is single-threaded and non-reentrant through those
//!     buffers (see LIMITATIONS).
//!   * STRUCT BY VALUE: a struct value is represented AS a heap offset.
//!       - struct locals/globals -> scratch slot (`struct_vars`: name -> tag);
//!       - struct-pointer locals and struct-value PARAMS -> the value is the
//!         offset (`struct_ptrs`: name -> pointee tag);
//!       - `&v.field` / `&p->field` -> off + fieldOffset;
//!       - field read/write -> typed-array load/store at that address
//!         (`fieldLoad`/`fieldStore`);
//!       - whole-struct copy (`t = a;`, struct-value assignment) -> `__copy(dst,
//!         src, size)` (a heap byte copy).
//!     NOTE: Zig forbids `export fn` from taking/returning an auto-layout struct
//!     by value (the C ABI has no guaranteed layout for it). So struct-by-value
//!     only appears through NON-exported functions and/or `extern struct`
//!     (C-layout) types. Boundary functions (what JS calls) must be scalar- or
//!     handle-typed; internal compute may use structs freely.
//!
//! ===========================================================================
//! INTEGER SEMANTICS - masking on store ("wrap")
//! ===========================================================================
//! C assignment truncates to the destination width; JS numbers don't. `wrap`
//! coerces an expression to a type's store semantics:
//!     u32      -> (x) >>> 0
//!     i32      -> (x) | 0
//!     uN (<32) -> (x) & ((1<<N)-1)
//!     iN (<32) -> ((x) << (32-N)) >> (32-N)        (sign-extend)
//!     64-bit   -> BigInt.as{U,I}ntN(64, x)         (BigInt, exact)
//! Genuine 64-bit integers (u64/i64) are BigInts in the emitted JS, so they are
//! EXACT past 2^53. The wrapping ARITHMETIC the C backend routes through zig_*_u64
//! helpers (and 128-bit through zig_*_u128) is lowered to BigInt by bigIntWide();
//! BITWISE and COMPARISON on 64-bit operands are native BigInt ops; literals come
//! in as UINT64_C/INT64_C (and the UINT64_MAX/INT64_MAX/INT64_MIN limit macros) and
//! become BigInt literals. A lightweight per-expression width tracker (last_w) lets
//! a cast convert at a BigInt<->Number boundary (widen `BigInt(x)`, narrow
//! `Number(asIntN/asUintN(...))`). Crucially, wasm32 pointers/sizes/indices are
//! 32-bit (size_t/uintptr_t), so they stay fast Numbers - BigInt appears ONLY for
//! values that are genuinely 64/128-bit, and the hot path is unchanged.
//! Float/bool/ptr/other are unwrapped.
//!
//! ===========================================================================
//! EXPRESSIONS
//! ===========================================================================
//! `parseBinary` is precedence-climbing over a fixed table `levels` (low->high:
//! || && | ^ & ==/!= relational shift +/- * / %). `opAtLevel` refuses to grab a
//! compound-assign op (e.g. it won't read `<<` out of `<<=`). Assignments
//! (`parseAssign`) handle simple `name op= rhs`, pointer stores `(*P) = rhs`,
//! cast-pointer stores, and the struct field/copy stores described above; `=`
//! applies `wrap` to the rhs for the lvalue's type. `parseUnary` handles casts
//! (stripped to identity - pointers/offsets are just integers), address-of (the
//! many `&...` shapes that resolve to heap offsets), and the C-backend's
//! `*(&x)` round-trips (collapsed to identity). `tryBuiltinCall` intercepts the
//! whole `zig_*` helper family: arithmetic, shifts, wraps, conversions, float
//! makers, `@abs`, the bit builtins (clz/ctz/popcount/byteSwap/bitReverse), and
//! saturating + with-overflow ops. A `zig_*` helper it does NOT recognize is
//! consumed and replaced with a visible `/*?unhandled-helper*/` marker rather
//! than a bare (undefined) call. Any non-`zig_*` callee is emitted verbatim.
//!
//! ===========================================================================
//! THE JS INTEROP KERNEL - the only hand-written JavaScript
//! ===========================================================================
//! A small block of JS is baked into the output preamble. It is the sole irreducible
//! piece of hand-written JS; everything else is generated. It provides the bridge
//! between heap-resident Zig values and live JS objects:
//!   * HANDLE TABLE `__H`: JS objects that can't live in linear memory (DOM
//!     nodes, functions, strings, promises) are kept in an array; a "handle" is
//!     an index. `__href(o)` interns and returns an index; index 1 is globalThis.
//!     A free-list reclaims freed indices (`js_free`), and `js_mark`/`js_reset`
//!     bracket a scope so all handles interned within it are released at once -
//!     each frame of a page runs in one, so the table stays bounded in a render
//!     loop. A scope is airtight and fills holes first: a handle it makes takes a
//!     free slot when there is one, and the free slots it takes below its mark
//!     are noted on it (`__scopeStack`), so `js_reset` frees those and pops what
//!     lies above the mark. A handle that must outlive the scope it is made
//!     in - an object the page keeps for its life, made the first time a frame
//!     needs it - is pinned (`js_pin`): a reset leaves it, and the slots below it
//!     are freed rather than popped - free slots the next scopes take again, so a
//!     pin made mid-frame lengthens the table once, not at every pin; `js_free`
//!     unpins it. A free slot holds
//!     `__freedSlotMarker`, a marker of its own - not `undefined`, which is a value a handle
//!     may hold (a call that returns nothing) and must still be freeable - and
//!     the marker throws when used: a handle used after it was freed says so.
//!     `js_table_length` reads the table's length, for diagnostics, and
//!     `js_live_handle_count` the slots in use - the length less the free slots.
//!   * DEBUGGING HANDLES: `js_set_handle_debugging(1)` turns on, in its realm,
//!     a record of where each handle is made - an `Error`, whose stack the
//!     engine captures cheaply and formats only when read: when a tombstone
//!     fires or a census is taken, never on the way - and a tombstone per freed
//!     slot that throws naming the handle,
//!     where it was made and where it was freed; `js_handle_census(n)` counts
//!     the live handles by where they were made, the n most first - what leaks,
//!     by the code that made it. Off, a free slot holds the shared marker and no
//!     stack is taken. An exception escaping a callback (`js_func*`) is handed
//!     to the realm's `__zimrOnCallbackError`, if set, before it goes on: where
//!     the browser reports only an error's message - an audio worklet's - the
//!     program can send its stack. An error is handed over once, marked as it
//!     passes - a callback inside a callback rethrows it through both - and a
//!     thrown value that is not an object, `throw null` among them, is handed
//!     over unmarked: reading a mark on it would itself throw, and that error
//!     would take the place of the one being reported.
//!   * PRIMITIVES: js_global, js_get/get_num/get_index/set/set_num/set_index,
//!     js_call0..6 plus js_call0v..5v (void variants that return no result handle)
//!     and js_calln1..6 / js_calln1v..6v (numeric fast paths that pass f64 args
//!     directly), js_new0..3, js_str/num/to_num/is_null/free, js_obj, js_read_into
//!     (bulk-copy a heap region so a typed read crosses the boundary once),
//!     js_func / js_func_ctx (wrap a Zig fn pointer as a JS callback; js_func_ctx
//!     threads one extra context argument; args are interned), js_func3 (the same
//!     for exactly three arguments, building no array - js_func's rest parameter and
//!     `map` make two per call - for a callback on every audio block), js_fn_raw (raw fn
//!     value, e.g. for wasm imports), js_string_into (encode a JS string into the
//!     heap).
//!   * PROMISES / "await": there is no synchronous await. `js_promise_register`
//!     attaches .then to a promise and stashes the settled value - the value, not a
//!     handle - in a completion table `__P`; `js_promise_status`/`js_promise_take`
//!     are polled (naturally, once per frame in a game loop). The handle is made
//!     when the value is taken, in the taker's scope: a frame that takes a result
//!     has it reclaimed with the frame's other handles, where a handle made when
//!     the promise settled - outside every scope - was kept for good. A taken id is
//!     reused. Chained async (fetch -> arrayBuffer) is orchestrated in Zig across
//!     frames as register/poll/take.
//!   * GENERALITY LAYER (so a Zig program can do anything JS can):
//!         js_array/js_push/js_len           build/inspect arrays
//!         js_apply/js_call_n/js_construct    calls/new for more than six arguments -
//!                                            args are a heap u32-array of handles
//!         js_typeof/js_instanceof/js_truthy/js_strict_eq   reflection/control
//!         js_try_call                        call that may throw; writes a
//!                                            success flag to *okp and returns the
//!                                            result-or-caught-exception handle
//!         js_try_call1                       the same with one argument, building
//!                                            no argument array
//!         js_undefined                       the undefined value
//!   * `__copy` (heap byte copy, for struct-by-value) also lives in the preamble.
//!   To use any of these from Zig you declare them `extern fn`. Most call sites emit
//!   verbatim as calls to these definitions. The exception is a property or method
//!   access whose name is a comptime literal - js_get/get_num, js_set/set_num, and
//!   the js_call* family - which is emitted as a direct `__H[recv].name(...)` access;
//!   the kernel form is the general fallback when the name is not a literal.
//!
//! ===========================================================================
//! SOURCE MAPS (debugging)
//! ===========================================================================
//! When given a basename argument, the tool emits a Source Map v3 file mapping
//! generated JS lines back to C lines, and appends `//# sourceMappingURL=`.
//! Mechanism: each Token carries its C line; each statement (`Stmt.raw`/`.ret`,
//! and the lowered `FlowOp.line`/`.ret`) carries that line as `src`; `emit` records
//! a (generatedLine -> cLine) pair whenever a new output line begins; at the end
//! `buildSourceMap` VLQ-encodes the pairs (`vlqEncode`) and embeds the
//! PREPROCESSED C as `sourcesContent` (so line numbers line up exactly and no
//! .c file is needed at debug time).
//!   IMPORTANT LIMIT: the map only reaches the C, NOT the original .zig. Zig's C
//!   backend emits no `#line` directives, so JS->Zig mapping is impossible by
//!   this route. The C does preserve mangled-but-recognizable function/global
//!   names, so a breakpoint lands in the right function; locals are gone (they
//!   are the SSA temps t0..tN).
//!
//! ===========================================================================
//! TESTING & SOUNDNESS - how output is checked against real Zig
//! ===========================================================================
//! The failure mode that matters most for a transpiler is SILENT wrong output:
//! JS that runs without error but computes the wrong thing. Three layers guard
//! against it (all under tests/, driven by `zig build test` plus scripts):
//!
//!   * UNIT HARNESS (`tests/harness.mjs`): each tests/cases/*.zig is compiled
//!     Zig -> C -> JS and its `run_test()` must return 0 (the case asserts its
//!     own expected values internally) AND the generated JS must contain ZERO
//!     markers. Plus a DOM scenario over demo/webdemo2.zig.
//!   * NATIVE-ORACLE DIFFERENTIAL (`zig build c2js-diff`: tools/c2js_diff.zig + `oracle_main.zig`):
//!     for a program exporting `run_test() i32`, the result is computed two ways
//!     - compiled to a NATIVE binary and run (ground truth: real Zig on real
//!     hardware), and Zig -> C -> JS run in node - and the two are diffed. The
//!     expected value is never hand-written; the compiler is the oracle. This is
//!     the layer that catches author blind spots, because the cases a human
//!     writes are the population least likely to contain the human's blind spots.
//!   * FUZZER (`tests/fuzz.mjs`): generates random Zig programs whose result is
//!     DETERMINISTIC and EXACT (unsigned wrapping arithmetic masked well under
//!     2^53, in-bounds indices, no /0, no f32, no recursion) so any native-vs-JS
//!     mismatch is a real bug, not a known-precision artifact. Covers structs
//!     (incl. nested), fixed arrays, slices, loops/branches, and non-recursive
//!     calls with scalar and struct-by-value parameters. Seeded (reproducible).
//!     This fuzzer is what surfaced the scalar-@bitCast, in-place-slice, and
//!     address-of-array-wrapper bugs the hand-written cases never hit.
//!
//! MARKER CONVENTION: when the transpiler meets a shape it cannot lower
//! faithfully, it emits a marker comment (`/*TODO ...*/` or `/*?...*/`) inline
//! rather than guessing. Markers make an unsupported/uncertain lowering VISIBLE:
//! the harness fails on any nonzero count, and the differential prints it. The
//! design rule throughout is loud-over-silent - a marker (or a hard mismatch) is
//! always preferable to JS that quietly returns the wrong number.
//!
//! ===========================================================================
//! LIMITATIONS (read before trusting the output)
//! ===========================================================================
//! Dialect / scope:
//!   * Accepts ONLY Zig-C-backend C. Arbitrary or hand-written C will mis-parse.
//!     Recognition is shape-based; if upstream Zig changes a shape, the matching
//!     handler silently stops applying.
//!   * No real preprocessor: only single-token object-like #defines are honored;
//!     function-like macros and multi-token replacements are ignored; #includes
//!     are dropped (the kernel + the program's own code supply all runtime).
//!
//! Numeric:
//!   * 64-bit integers (u64/i64) ARE BigInts - exact past 2^53. Wrapping ARITHMETIC
//!     goes through zig_*_u64 helpers lowered by bigIntWide; BITWISE & | ^ ~ and
//!     COMPARISON are native BigInt ops; literals arrive as UINT64_C/INT64_C (and
//!     the 64-bit limit macros) -> BigInt literals; casts convert at a BigInt<->
//!     Number boundary using the last_w width tracker. wasm32 pointers/sizes/indices
//!     are 32-bit (size_t/uintptr_t) and stay fast Numbers, so the hot path keeps
//!     the numbers-only shape - BigInt appears only for genuinely 64-bit values.
//!     DEFERRED: a 64-bit @bitCast lowered as `memcpy(&a,&b,8)` between scalar
//!     locals still round-trips through a 32-bit scratch slot (keeps only the low
//!     32 bits - a pre-existing limitation, now LOUD via a BigInt-store throw rather
//!     than silent); and the bridge<->wasm i64 ABI (no example uses it).
//!   * 128-bit integers (u128/i128) ARE lowered to BigInt - the C backend routes
//!     every 128-bit op through opaque zig_*_{u,i}128 helpers, so the value only
//!     flows between those calls (now shared with the 64-bit BigInt path; see
//!     bigIntWide). Construction, +,-,*, the wrapping shifts, and & | ^ ~ are exact;
//!     `lo`/`hi` extract a 64-bit word as a Number (lossy beyond 2^53, so the usual
//!     `@intCast(x & mask)` is exact, but a wide `@truncate` is not). A 128-bit value
//!     in the HEAP (struct/array/global) is four 32-bit words, low first, loaded and
//!     stored as one BigInt (`__ldbig`/`__stbig`, see heapLoad); an f128 there is not
//!     modeled and emits a loud marker.
//!   * Integers WIDER than 128 bits (u256, ...) live in memory - a `struct int_128xN`
//!     of 128-bit limbs, low limb first - and zig.h's `_big` helpers take their
//!     addresses. Those helpers read the limbs as 32-bit words into one BigInt
//!     (`__ldbig`), compute exactly, and write back masked (`__stbig`); see
//!     bigIntMemory. +,-,*, shifts, & | ^ ~, clz/ctz, compare, min/max, bitCast and
//!     casts to and from <=128-bit values are lowered; division, remainder, and the overflow
//!     and saturating forms emit the loud unhandled-helper marker. Zig's float
//!     formatter needs them: it multiplies two u128s into a u256 in ReleaseSmall.
//!   * f32 arithmetic (+,-,*,/), the f32 math intrinsics, and f64->f32 narrowing
//!     are wrapped in Math.fround, so they are bit-exact with native f32. Only
//!     the transcendental f32 intrinsics (sin/cos/exp/log/pow/...) are not
//!     guaranteed bit-identical: they compute in f64 then round once (near-exact,
//!     but the last bit can differ from a native f32 libm, which itself varies).
//!   * Wrapping/masking assumes the operands the backend hands to `>>`/`>>>` are
//!     already appropriately masked (it relies on that being true upstream).
//!
//! Memory / aliasing:
//!   * One heap, of the size the static layout came to. No allocator and no
//!     bounds checks (but `--safe`): an offset inside it reads/writes whatever
//!     lies there, and one past its end reads `undefined` and writes nothing.
//!   * Local arrays/structs (and address-taken scalars) live in linear memory.
//!     A NON-recursive function gives each one a fixed STATIC scratch slot (fast,
//!     reused, valid because execution is single-threaded and the slot is never
//!     live across a re-entry of the same function). A RECURSIVE function would
//!     clobber an outer call's slot, so there each address-taken local instead gets
//!     a frame-relative offset and the function runs a SHADOW-STACK prologue/epilogue:
//!     `prescanRecursion` builds the call graph and computes (via transitive closure,
//!     so MUTUAL recursion counts too) the set of functions in a cycle; emitFunction
//!     bumps a global `__SP` down by the frame size on entry, exposes the frame base
//!     as `__fp` (each local resolves to `__fp + offset` via `scratchBase`), and
//!     restores `__SP` on every exit through a `finally`. The stack grows down from
//!     the top of __MEM toward the static data, and the entry checks that it does
//!     not reach it.
//!     Plain recursion with no address-taken local needs no frame and is untouched.
//!   * Struct layout is computed from scalar field widths with natural
//!     alignment; NESTED struct-typed fields are sized/aligned by the inner
//!     struct's layout (the backend defines inner structs first) and copied
//!     whole on field assignment. 64-bit (i64/u64) struct fields, array elements,
//!     and through-pointer accesses round-trip within 2^53 (8-byte element stride
//!     + __ld/st64). Taking the address of a local SCALAR (`&w` for a plain
//!     `var w` - the out-parameter idiom `f(&w)`) is also handled: the local is
//!     heap-backed like an aggregate, so `&w` is a real address and reads load /
//!     writes store through its slot (so 64-bit out-params work too). The one
//!     deliberate exception is `&x` inside the bitcast/copy idioms
//!     (`memcpy(&a,&b,n)` etc.), which the transpiler lowers specially - those
//!     temps stay SSA values and get no slot. An address-taken scalar follows the
//!     same static-slot / shadow-stack-frame split as aggregates above.
//!     Storing through the ADDRESS of a struct field whose type is a function
//!     pointer (`o.f = &g`, which the C backend lowers as `t = &o.f; *t = &g`) is
//!     handled via the function-dispatch table: `&g` lowers to a 1-based __FTABLE
//!     index, the field stores that index, and an indirect call dispatches
//!     `__FTABLE[idx](args)` - see cases/fnptr_field_reassign. Reading a struct's
//!     array field by a RUNTIME index (`g.vals[i]`), calling a fn-ptr field on a
//!     const struct, and the by-value struct returns exercised in cases/ all work.
//!
//! Interop:
//!   * The handle table reclaims freed slots via a free-list, and js_mark/
//!     js_reset bracket a scope so transient handles are released en masse;
//!     wz.Site brackets every frame, so a render loop's table stays bounded.
//!     Mint-heavy code outside such a scope should still js_free what it makes.
//!   * Exceptions only cross the boundary if a call goes through `js_try_call`;
//!     a plain js_call that throws will propagate as a JS exception and is not
//!     translated into a Zig-visible error.
//!   * No threads: SharedArrayBuffer/Workers/atomics are out of scope. Programs
//!     must be single-threaded.
//!
//! Output:
//!   * The generated JS is deliberately unreadable and is not meant to be edited.
//!   * It uses `>>>`, `| 0`, `Math.imul`, `Math.trunc`, typed arrays, and a
//!     `while/switch` trampoline; it assumes a modern JS engine ("use strict").
//!
//! Coverage gaps that surface as you exercise more Zig (each a small, local
//! addition in the same style as the existing handlers): the still-rarer zig.h
//! helpers beyond the set tryBuiltinCall now covers (an unrecognized one surfaces
//! as a `/*?unhandled-helper*/` marker, not a silent undefined call), typed
//! array element widths beyond what `elemFromName` lists, multi-dimensional
//! arrays (`[N][M]T`) and array-typed struct fields, and arrays-of-structs
//! indexed by a runtime variable. Nested scalar-field structs, slices, and
//! non-recursive by-value calls ARE exercised by the fuzzer against the native
//! oracle. Recursion with address-taken locals is now handled by the shadow stack
//! (see above); 64-bit BITWISE via bare operators (& | ^ ~) remains a known numeric
//! item above - left for the reasons given, not a mere gap. f32 rounding, 64-bit
//! arithmetic, and <=32-bit bitpack structs are also handled (a bitpack struct wider
//! than 32 bits is flagged with a loud marker: a field above bit 32 would need a
//! true 64-bit heap load/store).
//!
//! ---- THE TWO GATES, and why BOTH are needed ------------------------------
//! c2js translates names the Zig COMPILER generates, so every toolchain bump can
//! silently change what it is reading. Two independent gates cover the two halves
//! of that; neither covers the other's.
//!
//!  1. The `/*?...*/` MARKER GATE, at the bottom of main(). Catches C that c2js
//!     KNOWS it cannot model. Every such construct lowers to a constant, so a
//!     miss is a silently wrong VALUE, not a crash - any marker is fatal.
//!     This gate exists because 0.17.0-dev.1676 renamed zig.h's integer casts to
//!     `zig_<dst>_<op>_<src>`; c2js knew only the older `zig_wrap_uN` spelling,
//!     and 99 call sites per bundle became the literal `0`. It shipped green
//!     through build, lint, fmt and verify_imports, and the only symptom was one
//!     device-only `GPUTextureFormat: undefined` - the other 98 corrupted data
//!     quietly. The marker had been emitted for YEARS with a comment saying its
//!     purpose was to "make the gap loud, not silent". Nothing ever read it.
//!     A marker nothing reads is not a gate.
//!
//!  2. `zig build c2js-canary` (webtests/c2js_canary.zig). Catches C that c2js
//!     models WRONGLY - the half a marker can never flag. A battery of integer
//!     casts, wrapping arithmetic and 64/128-bit ops is transpiled normally and
//!     compared against the SAME computation folded by Zig's comptime evaluator,
//!     which never passes through c2js. The seed is a runtime PARAMETER so the
//!     optimizer cannot fold the runtime path back into the constant and make the
//!     test a tautology; the runner asserts that too. It earned its keep on its
//!     first run, catching a Number/BigInt domain crossing in the widening-cast
//!     path. Atomics and >64-bit heap traffic cannot be comptime-evaluated, so
//!     they stay gate 1's job.
//!
//! WHEN A COMPILER BUMP BREAKS THINGS: read the semantics from the toolchain ON
//! DISK (`lib/zig.h` ships in the release), never from the helper's name.
//! `zig_u32_truncate_u32` looks like identity; it takes a `bits` argument and
//! masks to it, so a packed u9 living in a u32 is a different value.

const std = @import("std");
const Io = std.Io;
const ArenaAllocator = std.heap.ArenaAllocator;
const parseFloat = std.fmt.parseFloat;
const cli = @import("cli");
/// The jobs ABI, from the ONE file every side of the system reads. c2js checks that a kernel
/// wasm actually exports a kernel, and it must ask about the same name `jobs.zig` exports.
const jobs_abi = @import("jobs_abi");

// ---- Frequently-used std declarations, aliased for brevity ---------------
const Allocator = std.mem.Allocator;
const ArrayList = std.ArrayList;
const StringHashMap = std.StringHashMap;
const eql = std.mem.eql;
const startsWith = std.mem.startsWith;
const endsWith = std.mem.endsWith;
const indexOf = std.mem.indexOf;
const indexOfPos = std.mem.indexOfPos;
const indexOfAny = std.mem.indexOfAny;
const lastIndexOf = std.mem.lastIndexOf;
const lastIndexOfScalar = std.mem.lastIndexOfScalar;
const splitScalar = std.mem.splitScalar;
const trimStart = std.mem.trimStart;
const trim = std.mem.trim;
const alignForward = std.mem.alignForward;
const allocPrint = std.fmt.allocPrint;
const parseInt = std.fmt.parseInt;
const stringToEnum = std.meta.stringToEnum;
const maxInt = std.math.maxInt;
const Dwarf = std.debug.Dwarf;
const expectEqualSlices = std.testing.expectEqualSlices;
const expectEqualStrings = std.testing.expectEqualStrings;
const testing_allocator = std.testing.allocator;
const File = Io.File;
const Dir = Io.Dir;
/// NaN is the only value unequal to itself - no std.math needed, and the
/// transpiler stays dependency-free on the engine's math vocabulary.
fn isNan(x: anytype) bool {
    return x != x;
}
const HashGetOrPut = StringHashMap([]const u8).GetOrPutResult;
// --------------------------------------------------------------------------

// One hex digit -> its 0..15 value (0 on anything non-hex). Tiny helper for
// decodeCString's \xNN escapes.
fn hexVal(c: u8) u16 {
    if (c >= '0' and c <= '9') {
        return c - '0';
    }
    if (c >= 'a' and c <= 'f') {
        return c - 'a' + 10;
    }
    if (c >= 'A' and c <= 'F') {
        return c - 'A' + 10;
    }
    return 0;
}

/// Decodes one character of a C literal's body at `body[index.*]`, advancing `index` past it: a plain byte, or an
/// escape - a simple one (`\n \t \r \a \b \f \v`, and `\\ \" \' \?`, which stand for the character after the
/// backslash), an octal escape of one to three digits (`\0`, `\101`), or a hex escape of any length (`\x41`, `\xa`).
/// A byte keeps an escape's last eight bits. Zig's C backend writes the bytes of a string literal with the simple and
/// octal escapes (`"\000\a"`), and every byte of a long array as a hex escape in a character constant (`'\x76'`).
fn decodeCEscapedChar(body: []const u8, index: *usize) u8 {
    const first_byte: u8 = body[index.*];
    index.* += 1;
    const is_escape: bool = first_byte == '\\' and index.* < body.len;
    if (!is_escape) {
        return first_byte;
    }
    const escape_letter: u8 = body[index.*];
    index.* += 1;
    switch (escape_letter) {
        'n' => return '\n',
        't' => return '\t',
        'r' => return '\r',
        'a' => return 0x07,
        'b' => return 0x08,
        'f' => return 0x0c,
        'v' => return 0x0b,
        '0'...'7' => {
            // The letter was the first octal digit; up to two more follow.
            var octal_value: u16 = escape_letter - '0';
            var digit_count: usize = 1;
            while (digit_count < 3 and index.* < body.len) : (digit_count += 1) {
                const digit: u8 = body[index.*];
                if (digit < '0' or digit > '7') {
                    break;
                }
                octal_value = octal_value * 8 + (digit - '0');
                index.* += 1;
            }
            const octal_byte: u8 = @intCast(octal_value & 0xff);
            return octal_byte;
        },
        'x' => {
            // Every hex digit belongs to the escape; only the last two decide the byte, so the value is kept to
            // eight bits as it grows rather than overflowing on a long escape.
            var hex_value: u16 = 0;
            while (index.* < body.len and std.ascii.isHex(body[index.*])) {
                hex_value = (hex_value * 16 + hexVal(body[index.*])) & 0xff;
                index.* += 1;
            }
            const hex_byte: u8 = @intCast(hex_value);
            return hex_byte;
        },
        else => return escape_letter,
    }
}

/// Decodes a C string literal's body - its text without the quotes (`literalBody`) - into the bytes it stands for.
fn decodeCString(gpa: Allocator, body: []const u8) ![]u8 {
    var decoded_bytes: ArrayList(u8) = .empty;
    var index: usize = 0;
    while (index < body.len) {
        try decoded_bytes.append(gpa, decodeCEscapedChar(body, &index));
    }
    return decoded_bytes.toOwnedSlice(gpa);
}

/// The byte a C character constant stands for - `'v'`, `'\x76'` and `'\166'` all stand for 0x76 - given its body
/// (`literalBody`); null for a body holding no character, or more than one: a multi-character constant like `'ab'`,
/// whose value C leaves to each compiler.
fn characterConstantByte(body: []const u8) ?u8 {
    if (body.len == 0) {
        return null;
    }
    var index: usize = 0;
    const byte: u8 = decodeCEscapedChar(body, &index);
    const is_one_character: bool = index == body.len;
    return if (is_one_character) byte else null;
}

/// A character constant's value, as C gives it: an `int` holding the character as a `char`. The bridge is compiled
/// for wasm32, where `char` is signed, so a byte from 0x80 up is negative: `'\xaa'` is -86, not 170. Stored into a
/// byte - the array elements Zig's C backend writes this way - either value keeps the same eight bits; read in an
/// expression, the sign is C's.
fn characterConstantValue(byte: u8) i32 {
    const signed_char: i8 = @bitCast(byte);
    return signed_char;
}

/// An integer literal's digits without the suffixes C allows after them (`u`, `l`, `ul`, `ull`, any case):
/// `0xaaaaaaaaul` gives `0xaaaaaaaa`. None of the suffix letters is a hex digit, so no digit is taken off.
fn withoutIntegerSuffix(text: []const u8) []const u8 {
    var digits_end: usize = text.len;
    while (digits_end > 0) {
        const last: u8 = text[digits_end - 1];
        const is_suffix_letter: bool = last == 'u' or last == 'U' or last == 'l' or last == 'L';
        if (!is_suffix_letter) {
            break;
        }
        digits_end -= 1;
    }
    return text[0..digits_end];
}

/// A string literal's or character constant's text without its quotes: the lexer keeps them (`TokenKind`). A literal
/// left open at the end of the source has no closing quote to take off.
fn literalBody(text: []const u8) []const u8 {
    if (text.len == 0) {
        return text;
    }
    const opening_quote: u8 = text[0];
    const after_opening: []const u8 = text[1..];
    const has_closing_quote: bool = after_opening.len > 0 and after_opening[after_opening.len - 1] == opening_quote;
    return if (has_closing_quote) after_opening[0 .. after_opening.len - 1] else after_opening;
}

/// One unsigned LEB128, advancing `i`.
fn readLeb(bytes: []const u8, i: *usize) ?u32 {
    var result: u32 = 0;
    var shift: u5 = 0;
    while (i.* < bytes.len) {
        const byte: u8 = bytes[i.*];
        i.* += 1;
        result |= @as(u32, byte & 0x7f) << shift;
        if (byte & 0x80 == 0) {
            return result;
        }
        if (shift >= 28) {
            return null;
        }
        shift += 7;
    }
    return null;
}

// Plain base64. Used to fold the program's initialized-data image (all the
// string/array statics, laid out in `data`) into the emitted JS as a single
// string literal that the runtime base64-decodes straight into __MEM at boot.
/// Return the name of the FIRST import a wasm module declares, or null if it declares
/// none. Used to enforce that a job kernel is pure: a kernel that imports anything
/// cannot be instantiated inside a Web Worker (which has no DOM and no WebGPU), so we
/// fail the build instead of shipping a page whose workers die on startup.
///
/// A minimal section walk - we only need section 2 (imports) and only its first entry.
fn firstWasmImport(gpa: Allocator, bytes: []const u8) !?[]const u8 {
    if (bytes.len < 8 or !eql(u8, bytes[0..4], "\x00asm")) {
        return null; // not a wasm we understand; leave it alone
    }
    var i: usize = 8;
    while (i < bytes.len) {
        const section_id: u8 = bytes[i];
        i += 1;
        const section_len: u32 = readLeb(bytes, &i) orelse return null;
        const section_end: usize = i + section_len;
        if (section_end > bytes.len) {
            return null;
        }
        if (section_id == 2) { // the import section
            const count: u32 = readLeb(bytes, &i) orelse return null;
            if (count == 0) {
                return null;
            }
            const mod_len: u32 = readLeb(bytes, &i) orelse return null;
            const mod: []const u8 = bytes[i .. i + mod_len];
            i += mod_len;
            const nm_len: u32 = readLeb(bytes, &i) orelse return null;
            const nm: []const u8 = bytes[i .. i + nm_len];
            return try allocPrint(gpa, "{s}.{s}", .{ mod, nm });
        }
        i = section_end;
    }
    return null;
}

/// Does this wasm export `want`? Used to catch a kernel wasm that compiled fine but
/// contains no kernels - a root that forgot `exportWorkerEntry()`. Such a wasm imports
/// nothing (there is nothing in it TO import), so the purity check alone would wave it
/// through and the failure would surface as a runtime NoSuchKernel inside a worker.
fn wasmExports(bytes: []const u8, want: []const u8) bool {
    if (bytes.len < 8 or !eql(u8, bytes[0..4], "\x00asm")) {
        return false;
    }
    var i: usize = 8;
    while (i < bytes.len) {
        const section_id: u8 = bytes[i];
        i += 1;
        const section_len: u32 = readLeb(bytes, &i) orelse return false;
        const section_end: usize = i + section_len;
        if (section_end > bytes.len) {
            return false;
        }
        if (section_id == 7) { // the export section
            const count: u32 = readLeb(bytes, &i) orelse return false;
            var n: u32 = 0;
            while (n < count) : (n += 1) {
                const name_len: u32 = readLeb(bytes, &i) orelse return false;
                if (i + name_len > bytes.len) {
                    return false;
                }
                const name: []const u8 = bytes[i .. i + name_len];
                i += name_len;
                if (eql(u8, name, want)) {
                    return true;
                }
                i += 1; // kind
                _ = readLeb(bytes, &i) orelse return false; // index
            }
            return false;
        }
        i = section_end;
    }
    return false;
}

/// `wasm` without what is known about its source: the `.debug_*` sections, which are several times the program itself.
/// A page is sent without them. The section `name` stays: it is about one byte in fifty of the code, and with it a
/// browser writes the functions' names into the stack of an error.
fn withoutDebugSections(gpa: Allocator, wasm: []const u8) ![]const u8 {
    if (wasm.len < 8 or !eql(u8, wasm[0..4], "\x00asm")) {
        return wasm; // not a wasm we understand; leave it alone
    }
    var kept: ArrayList(u8) = try .initCapacity(gpa, wasm.len);
    kept.appendSliceAssumeCapacity(wasm[0..8]);
    var i: usize = 8;
    while (i < wasm.len) {
        const section_start: usize = i;
        const section_id: u8 = wasm[i];
        i += 1;
        const section_len: u32 = readLeb(wasm, &i) orelse return wasm;
        const section_end: usize = i + section_len;
        if (section_end > wasm.len) {
            return wasm;
        }
        const is_about_source: bool = section_id == 0 and blk: { // a custom section, which begins with its name
            const name_len: u32 = readLeb(wasm, &i) orelse return wasm;
            break :blk i + name_len <= section_end and startsWith(u8, wasm[i..][0..name_len], ".debug_");
        };
        if (!is_about_source) {
            kept.appendSliceAssumeCapacity(wasm[section_start..section_end]);
        }
        i = section_end;
    }
    return kept.items;
}

/// Where the sources of a program lay on the computer that compiled it.
const SourceFolders = struct {
    /// Where the compiler says that it was: what a path begins from that does not say where it is.
    compiler: []const u8 = "",
    /// zimr's own folder, and that of the project which the page belongs to: the build has said them (`--zimr-folder`,
    /// `--project-folder`).
    zimr: ?[]const u8 = null,
    project: ?[]const u8 = null,
};

/// Whether `path` says by itself where it is, as Linux or Windows writes it.
fn isWholePath(path: []const u8) bool {
    return startsWith(u8, path, "/") or (path.len > 2 and path[1] == ':');
}

/// `parts`, each from the one before it on, as one path with `/` between the names, and without `.` and `..`.
fn wholePath(gpa: Allocator, parts: []const []const u8) ![]const u8 {
    const joined: []u8 = try std.mem.join(gpa, "/", parts);
    std.mem.replaceScalar(u8, joined, '\\', '/');
    return std.fs.path.resolvePosix(gpa, &.{joined});
}

/// The whole path `path` from `folder` on, with the `/` at its beginning. null where it lies elsewhere.
fn pathInside(gpa: Allocator, path: []const u8, folder: ?[]const u8) !?[]const u8 {
    const start: []const u8 = try wholePath(gpa, &.{folder orelse return null});
    const is_inside: bool = startsWith(u8, path, start) and path.len > start.len and path[start.len] == '/';
    return if (is_inside) path[start.len..] else null;
}

fn fileNameOf(path: []const u8) []const u8 {
    const last_folder_ends: usize = lastIndexOfScalar(u8, path, '/') orelse return path;
    return path[last_folder_ends + 1 ..];
}

/// What a source file is called on every computer, out of the path that the compiler on this one knew it by, from
/// `folder` on: `src/game.zig` for the project's own, `zimr/src/ui.zig`, `std/debug.zig`. Where the folders lie and
/// what they are called on this computer is left out: it is nobody's business, and two folders would make two different
/// pages of the same source.
fn sourceName(
    gpa: Allocator,
    folders: SourceFolders,
    folder: []const u8,
    path: []const u8,
) ![]const u8 {
    const parts = [_][]const u8{ folders.compiler, folder, path };
    var first: usize = 0;
    for (parts, 0..) |part, index| {
        if (isWholePath(part)) {
            first = index;
        }
    }
    const full: []const u8 = try wholePath(gpa, parts[first..]);
    // Zig's library, and what the compiler gives to every program of its own accord.
    for ([_][]const u8{ "/lib/std/", "/lib/compiler_rt" }) |zig_library| {
        if (lastIndexOf(u8, full, zig_library)) |at| {
            return full[at + "/lib/".len ..];
        }
    }
    const in_zimr: ?[]const u8 = try pathInside(gpa, full, folders.zimr);
    if (in_zimr orelse try pathInside(gpa, full, folders.project)) |name| {
        // What the build has written itself lies in a cache, a folder whose name begins with a dot.
        if (indexOf(u8, name, "/.") != null) {
            return fileNameOf(full);
        }
        return if (in_zimr != null) allocPrint(gpa, "zimr{s}", .{name}) else name[1..];
    }
    // Another package's, by the folder that it is kept in.
    if (lastIndexOf(u8, full, "/src/")) |at| {
        const package: usize = lastIndexOfScalar(u8, full[0..at], '/') orelse return full;
        return full[package + 1 ..];
    }
    return fileNameOf(full);
}

test "a source file is called the same whatever the folders of a computer are called" {
    var arena: ArenaAllocator = .init(testing_allocator);
    defer arena.deinit();
    const gpa: Allocator = arena.allocator();

    // Each name that a page shall say, and the folder and the path by which two compilers knew that file. The first is
    // a game's page as LLVM writes it: the compiler says that it was in zimr's `src`, where the program's main file is.
    const Computer = struct { folders: SourceFolders, files: [5]struct { []const u8, []const u8 } };
    const names = [_][]const u8{
        "src/game.zig",
        "zimr/src/shaders/ui_io.zig",
        "std/debug.zig",
        "compiler_rt/trunc.zig",
        "assets.zig",
    };
    const computers = [_]Computer{
        .{
            .folders = .{
                .compiler = "/home/user/zimr/src",
                .zimr = "/home/user/zimr/.",
                .project = "/home/user/a_game/.",
            },
            .files = .{
                .{ "/home/user/a_game", "src/game.zig" },
                .{ "/home/user/a_game", "../zimr/src/shaders/ui_io.zig" },
                .{ "/home/user/zimr/tools/zig/lib", "std/debug.zig" },
                .{ "tools/zig/lib", "compiler_rt/trunc.zig" },
                .{ ".zig-cache", "o/2f/assets.zig" },
            },
        },
        .{
            .folders = .{
                .compiler = "C:\\dev\\second copy",
                .zimr = "C:\\dev\\zimr_of_somebody",
                .project = "C:\\dev\\second copy",
            },
            .files = .{
                .{ "", "src\\game.zig" },
                .{ "..\\zimr_of_somebody\\src", "shaders\\ui_io.zig" },
                .{ "C:\\zig\\lib\\std", "debug.zig" },
                .{ "C:\\zig\\lib\\compiler_rt", "trunc.zig" },
                .{ "C:\\dev\\zimr_of_somebody\\.zig-cache\\o\\9a", "assets.zig" },
            },
        },
    };
    for (computers) |computer| {
        for (computer.files, names) |file, name| {
            try expectEqualStrings(name, try sourceName(gpa, computer.folders, file[0], file[1]));
        }
    }
}

fn appendLeb(gpa: Allocator, bytes: *ArrayList(u8), value: u64) !void {
    var rest: u64 = value;
    while (rest >= 0x80) : (rest >>= 7) {
        try bytes.append(gpa, @as(u8, @truncate(rest)) | 0x80);
    }
    try bytes.append(gpa, @truncate(rest));
}

/// A number that may be negative as one that is not, small where it is near zero: 0, -1, 1, -2 as 0, 1, 2, 3.
fn zigzag(value: i64) u64 {
    return @bitCast((value << 1) ^ (value >> 63));
}

/// `bytes` as a page holds what `window.__wzUnpack` reads: gzip, in base64, as a JavaScript string.
///
/// *** THE BASE64 IS WRAPPED, AND THAT IS NOT COSMETIC. Emitted as one string, the wasm becomes a SINGLE LINE as long
/// as the encoding: measured at **1 048 385 characters** for `zimrnum_field` - just under 2^20 - where `hello_world`
/// sat at 747 949 and had always opened fine. That page was the first to cross a megabyte on one line, and the first
/// that Claude's Android viewer refused to open while Chrome opened it happily. A per-line buffer limit is the obvious
/// suspect and this is the cheap way to stop provoking it.
///
/// ** SPLIT INTO JS STRING CONCATENATION, not by putting newlines inside the literal. `atob` tolerating whitespace is
/// implementation behaviour, not something the spec promises, and a page that decodes on one engine and not another is
/// worse than a long line. `"a" + "b"` is unambiguous everywhere.
///
/// * 64 KB per chunk: comfortably under any plausible line limit, and few enough concatenations that no parser is
/// troubled by the expression depth.
fn packedString(gpa: Allocator, bytes: []const u8) ![]const u8 {
    var gz_writer: Io.Writer.Allocating = try .initCapacity(gpa, 256);
    const window_buf: []u8 = try gpa.alloc(u8, std.compress.flate.max_window_len);
    var compress: std.compress.flate.Compress = try .init(&gz_writer.writer, window_buf, .gzip, .best);
    try compress.writer.writeAll(bytes);
    try compress.finish();
    const gz_bytes: []const u8 = gz_writer.written();

    const enc: std.base64.Base64Encoder = std.base64.standard.Encoder;
    const b64: []u8 = try gpa.alloc(u8, enc.calcSize(gz_bytes.len));
    _ = enc.encode(b64, gz_bytes);

    const chunk: usize = 64 * 1024;
    var js: ArrayList(u8) = .empty;
    var at: usize = 0;
    while (at < b64.len) : (at += chunk) {
        const end: usize = @min(at + chunk, b64.len);
        if (at > 0) {
            try js.appendSlice(gpa, " +\n");
        }
        try js.append(gpa, '"');
        try js.appendSlice(gpa, b64[at..end]);
        try js.append(gpa, '"');
    }
    return js.items;
}

/// WHERE THE PROGRAM'S CALLS STAND IN ITS SOURCE, for a page that stops. The stack of an error names places in the
/// wasm, and with this table the page turns each into a file and a line (`findPlaces` in `stopped_page_js`). It is read
/// out of the debug sections while the page is made, since the page goes without them. A stack is made of calls, so a
/// row is kept where there is one, and at the start of each function, for a stop at no call.
///
/// The bytes: the names of the files, a line break between them, and a zero. Then for each row three numbers in LEB128:
/// how much further in the wasm it begins than the row before, how many names further its file is, how many lines
/// further its line - the last two zigzag, as they go back too. Null for a wasm without debug information, as a page
/// made small has it.
fn sourcePlaces(
    gpa: Allocator,
    wasm: []const u8,
    said_folders: SourceFolders,
) !?[]const u8 {
    if (wasm.len < 8 or !eql(u8, wasm[0..4], "\x00asm")) {
        return null; // not a wasm we understand
    }
    var dwarf: Dwarf = .empty;
    dwarf.endian = .little;
    var code_start: usize = 0; // the code section's contents: the debug information counts from there
    var code_end: usize = 0;
    var i: usize = 8;
    while (i < wasm.len) {
        const section_id: u8 = wasm[i];
        i += 1;
        const section_len: u32 = readLeb(wasm, &i) orelse return null;
        const section_end: usize = i + section_len;
        if (section_end > wasm.len) {
            return null;
        }
        if (section_id == 10) {
            code_start = i;
            code_end = section_end;
        } else if (section_id == 0) { // a custom section, which begins with its name
            const name_len: u32 = readLeb(wasm, &i) orelse return null;
            const name: []const u8 = wasm[i..@min(i + name_len, section_end)];
            const is_debug: bool = startsWith(u8, name, ".debug_");
            if (stringToEnum(Dwarf.Section.Id, if (is_debug) name[1..] else "")) |id| {
                dwarf.sections.set(id, .{ .slice = wasm[i + name_len .. section_end] });
            }
        }
        i = section_end;
    }
    if (code_start == 0 or dwarf.sections.get(.debug_line).slice == null) {
        return null;
    }
    try dwarf.open(gpa, .{});

    // Every row the compiler wrote, of all its units together, in the order of the code.
    const Row = struct {
        address: u64,
        file: u32,
        line: u32,
        fn isBefore(_: void, a: @This(), b: @This()) bool {
            return a.address < b.address;
        }
    };
    var rows: ArrayList(Row) = .empty;
    var file_names: std.array_hash_map.String(void) = .empty;
    for (0..dwarf.compile_units.len) |unit_index| {
        const unit: Dwarf.CompileUnit.Index = @fromBackingInt(unit_index);
        dwarf.populateSrcLocCache(gpa, unit) catch continue; // a unit that knows no lines
        const lines: *const Dwarf.CompileUnit.SrcLocCache = &unit.ptr(&dwarf).src_loc_cache.?;
        var folders: SourceFolders = said_folders;
        folders.compiler = if (lines.directories.len > 0) lines.directories[0].path else "";
        const file_of_entry: []u32 = try gpa.alloc(u32, lines.files.len);
        for (lines.files, file_of_entry) |file, *number| {
            const has_folder: bool = file.dir_index < lines.directories.len;
            const folder: []const u8 = if (has_folder) lines.directories[file.dir_index].path else "";
            const name: []const u8 = try sourceName(gpa, folders, folder, file.path);
            number.* = @intCast((try file_names.getOrPut(gpa, name)).index);
        }
        const first_file: u32 = if (lines.version < 5) 1 else 0;
        try rows.ensureUnusedCapacity(gpa, lines.line_table.count());
        for (lines.line_table.keys(), lines.line_table.values()) |address, entry| {
            const has_file: bool = !entry.isInvalid() and entry.file >= first_file and
                entry.file - first_file < file_of_entry.len;
            if (has_file) {
                const file: u32 = file_of_entry[entry.file - first_file];
                rows.appendAssumeCapacity(.{ .address = address, .file = file, .line = entry.line });
            }
        }
    }
    std.mem.sortUnstable(Row, rows.items, {}, Row.isBefore);

    var names: ArrayList(u8) = .empty;
    var table: ArrayList(u8) = .empty;
    const unnamed: u32 = maxInt(u32);
    const name_number: []u32 = try gpa.alloc(u32, file_names.count()); // the names are in the table as they are needed
    @memset(name_number, unnamed);
    var name_count: u32 = 0;
    var kept: Row = .{ .address = 0, .file = 0, .line = 0 };
    var next_function: usize = code_start;
    _ = readLeb(wasm, &next_function) orelse return null; // how many functions there are
    for (rows.items, 0..) |row, row_index| {
        const row_start: usize = code_start + @as(usize, @intCast(row.address));
        const is_last: bool = row_index + 1 == rows.items.len;
        const row_end: usize = if (is_last) code_end else code_start +
            @as(usize, @intCast(rows.items[row_index + 1].address));
        if (row_end > code_end) {
            break;
        }
        var begins_function: bool = false;
        while (next_function <= row_start and next_function < code_end) {
            begins_function = true;
            const function_len: u32 = readLeb(wasm, &next_function) orelse return null;
            next_function += function_len;
        }
        // A call is 0x10 or 0x11. Another instruction's number may hold such a byte: then a row too many is kept.
        const has_call: bool = indexOfAny(u8, wasm[row_start..row_end], &.{ 0x10, 0x11 }) != null;
        if (!begins_function and !has_call) {
            continue;
        }
        if (name_number[row.file] == unnamed) {
            name_number[row.file] = name_count;
            name_count += 1;
            try names.appendSlice(gpa, if (names.items.len > 0) "\n" else "");
            try names.appendSlice(gpa, file_names.keys()[row.file]);
        }
        const file: u32 = name_number[row.file];
        const is_same_place: bool = table.items.len > 0 and file == kept.file and row.line == kept.line;
        if (is_same_place) {
            continue;
        }
        const address: u64 = code_start + row.address; // in the page's own wasm, as the browser counts
        try appendLeb(gpa, &table, address - kept.address);
        try appendLeb(gpa, &table, zigzag(@as(i64, file) - kept.file));
        try appendLeb(gpa, &table, zigzag(@as(i64, row.line) - kept.line));
        kept = .{ .address = address, .file = file, .line = row.line };
    }
    try names.append(gpa, 0);
    try names.appendSlice(gpa, table.items);
    return names.items;
}

/// The table of `wasm`'s places (`sourcePlaces`) as a script that keeps it under `name` on the window, packed until a
/// page stops. Nothing for a wasm that has none.
fn placesScript(
    gpa: Allocator,
    wasm: []const u8,
    name: []const u8,
    folders: SourceFolders,
) ![]const u8 {
    const places: []const u8 = try sourcePlaces(gpa, wasm, folders) orelse return "";
    return allocPrint(gpa, "<script>window.{s} =\n{s};</script>\n", .{ name, try packedString(gpa, places) });
}

fn base64Encode(gpa: Allocator, bytes: []const u8) ![]u8 {
    const tbl: []const u8 = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    var out: ArrayList(u8) = .empty;
    var i: usize = 0;
    while (i + 3 <= bytes.len) : (i += 3) {
        const n = (@as(u32, bytes[i]) << 16) | (@as(u32, bytes[i + 1]) << 8) | bytes[i + 2];
        try out.append(gpa, tbl[(n >> 18) & 63]);
        try out.append(gpa, tbl[(n >> 12) & 63]);
        try out.append(gpa, tbl[(n >> 6) & 63]);
        try out.append(gpa, tbl[n & 63]);
    }
    const rem: usize = bytes.len - i;
    if (rem == 1) {
        const n = @as(u32, bytes[i]) << 16;
        try out.append(gpa, tbl[(n >> 18) & 63]);
        try out.append(gpa, tbl[(n >> 12) & 63]);
        try out.append(gpa, '=');
        try out.append(gpa, '=');
    } else if (rem == 2) {
        const n = (@as(u32, bytes[i]) << 16) | (@as(u32, bytes[i + 1]) << 8);
        try out.append(gpa, tbl[(n >> 18) & 63]);
        try out.append(gpa, tbl[(n >> 12) & 63]);
        try out.append(gpa, tbl[(n >> 6) & 63]);
        try out.append(gpa, '=');
    }
    return out.toOwnedSlice(gpa);
}

// ----------------------------------------------------------------------------
// Optional output minifier (--min). The generated JS is dominated by long,
// compiler-mangled function names (e.g. `js_helper_Value_call__anon_1985__1050`)
// repeated at every definition and call site, plus indentation. This pass:
//   * renames every *generated* identifier to a short `$`-prefixed token,
//   * strips leading indentation, blank lines, and collapses space runs.
// It is string-aware (the base64 data blob and any other string literal is
// copied verbatim) and conservative with newlines (kept, so no ASI surprises).
// Exported entry points (`start`, `onAdd`, ...) and kernel names (`js_get`,
// `__HEAPU32`, `__copy`, ...) are NOT generated names, so they are preserved.
// ----------------------------------------------------------------------------
fn minIdStart(c: u8) bool {
    return (c >= 'a' and c <= 'z') or (c >= 'A' and c <= 'Z') or c == '_' or c == '$';
}
fn minIdCont(c: u8) bool {
    return minIdStart(c) or (c >= '0' and c <= '9');
}

/// A "generated" identifier is one the Zig C-backend mangled: it contains
/// `__anon_` or a `__` immediately followed by a digit (the trailing numeric id).
/// Kernel names like `__HEAPU32`/`__copy` have `__` followed by a letter, so they
/// are excluded; exports have no `__<digit>` at all.
fn isGeneratedName(name: []const u8) bool {
    if (indexOf(u8, name, "__anon_") != null) {
        return true;
    }
    var i: usize = 0;
    while (i + 2 < name.len) : (i += 1) {
        if (name[i] == '_' and name[i + 1] == '_' and
            name[i + 2] >= '0' and name[i + 2] <= '9')
        {
            return true;
        }
    }
    return false;
}

/// `$` + base36(n): short, collision-free (the codegen never emits `$`), and
/// never a JS keyword.
fn shortName(gpa: Allocator, n: usize) ![]u8 {
    const digits: []const u8 = "0123456789abcdefghijklmnopqrstuvwxyz";
    var tmp: [16]u8 = undefined;
    var k: usize = 0;
    var v: usize = n;
    while (true) {
        tmp[k] = digits[v % 36];
        k += 1;
        v /= 36;
        if (v == 0) {
            break;
        }
    }
    var res = try gpa.alloc(u8, k + 1);
    res[0] = '$';
    var j: usize = 0;
    while (j < k) : (j += 1) {
        res[1 + j] = tmp[k - 1 - j];
    }
    return res;
}

// The minifier's actual pass (the block comment above covers what it strips and
// why): walk the JS once, rename generated identifiers via `map`, squeeze
// whitespace, and copy string literals through verbatim.
fn minify(gpa: Allocator, src: []const u8) ![]u8 {
    var out: ArrayList(u8) = .empty;
    var map = StringHashMap([]const u8).empty;
    var counter: usize = 0;
    var i: usize = 0;
    var at_line_start: bool = true;
    while (i < src.len) {
        const c: u8 = src[i];
        // string literal: copy verbatim (handles escapes), don't rename inside.
        if (c == '"' or c == '\'' or c == '`') {
            at_line_start = false;
            const q: u8 = c;
            try out.append(gpa, c);
            i += 1;
            while (i < src.len) {
                const d: u8 = src[i];
                try out.append(gpa, d);
                i += 1;
                if (d == '\\' and i < src.len) {
                    try out.append(gpa, src[i]);
                    i += 1;
                    continue;
                }
                if (d == q) {
                    break;
                }
            }
            continue;
        }
        // comments: the generated JS never emits `//`/`/*` except as comments
        // (division is always a lone `/`), so these are safe to drop.
        if (c == '/' and i + 1 < src.len and src[i + 1] == '/') {
            i += 2;
            while (i < src.len and src[i] != '\n') {
                i += 1;
            }
            continue;
        }
        if (c == '/' and i + 1 < src.len and src[i + 1] == '*') {
            i += 2;
            while (i + 1 < src.len and !(src[i] == '*' and src[i + 1] == '/')) {
                i += 1;
            }
            i += 2;
            continue;
        }
        // newline: keep one, drop blank lines.
        if (c == '\n') {
            if (out.items.len > 0 and out.items[out.items.len - 1] != '\n') {
                try out.append(
                    gpa,
                    '\n',
                );
            }
            i += 1;
            at_line_start = true;
            continue;
        }
        // leading indentation: drop.
        if (at_line_start and (c == ' ' or c == '\t' or c == '\r')) {
            i += 1;
            continue;
        }
        at_line_start = false;
        // a run of spaces/tabs: keep a single space ONLY if needed to keep two
        // tokens apart (two word-chars, or `++`/`--`); otherwise drop entirely.
        if (c == ' ' or c == '\t' or c == '\r') {
            i += 1;
            while (i < src.len and (src[i] == ' ' or src[i] == '\t' or src[i] == '\r')) {
                i += 1;
            }
            const prev: u8 = if (out.items.len > 0) out.items[out.items.len - 1] else 0;
            const next: u8 = if (i < src.len) src[i] else 0;
            const need: bool = (minIdCont(prev) and minIdCont(next)) or
                (prev == '+' and next == '+') or
                (prev == '-' and next == '-');
            if (need) {
                try out.append(gpa, ' ');
            }
            continue;
        }
        // identifier: rename if generated.
        if (minIdStart(c)) {
            const start: usize = i;
            i += 1;
            while (i < src.len and minIdCont(src[i])) {
                i += 1;
            }
            const name: []const u8 = src[start..i];
            if (isGeneratedName(name)) {
                const gop: HashGetOrPut = try map.getOrPut(gpa, name);
                if (!gop.found_existing) {
                    gop.value_ptr.* = try shortName(gpa, counter);
                    counter += 1;
                }
                try out.appendSlice(gpa, gop.value_ptr.*);
            } else {
                try out.appendSlice(gpa, name);
            }
            continue;
        }
        try out.append(gpa, c);
        i += 1;
    }
    return out.toOwnedSlice(gpa);
}

// ----------------------------------------------------------------------------
// Tokenizer
// ----------------------------------------------------------------------------

/// A token's kind. `str` is a string literal and `char` a character constant. The text of both keeps its quotes
/// (`"}"`, `'\x7d'`), so that no literal's text can equal a punctuator's: every comparison of a token's text with
/// punctuation (`atText`, `eql(..., "}")`) then means that punctuator alone. `literalBody` takes the quotes off.
const TokenKind = enum { ident, number, punct, str, char, eof };

const Token = struct {
    kind: TokenKind,
    text: []const u8,
    line: u32 = 0, // 1-based line in the (preprocessed) C source
};

/// A C string literal, quotes included, standing for `bytes`: printable ASCII as itself, `"` and `\` escaped, and
/// every other byte as a three-digit octal escape (`\000`, `\377`) - an octal escape takes at most three digits, so
/// no character after it can extend it.
fn encodeCString(gpa: Allocator, bytes: []const u8) ![]const u8 {
    var text: ArrayList(u8) = .empty;
    try text.append(gpa, '"');
    for (bytes) |byte| {
        const needs_backslash: bool = byte == '"' or byte == '\\';
        const is_printable: bool = byte >= 0x20 and byte < 0x7f;
        if (needs_backslash) {
            try text.appendSlice(gpa, &.{ '\\', byte });
        } else if (is_printable) {
            try text.append(gpa, byte);
        } else {
            const octal_digits: [3]u8 = .{ '0' + (byte >> 6), '0' + ((byte >> 3) & 7), '0' + (byte & 7) };
            try text.append(gpa, '\\');
            try text.appendSlice(gpa, &octal_digits);
        }
    }
    try text.append(gpa, '"');
    return text.toOwnedSlice(gpa);
}

/// Joins each run of adjacent string literals into one, as C does before anything else reads them: `"ab" "cd"` is
/// the literal `"abcd"`. Zig's C backend writes a long string as such a run, since a C compiler may refuse a very long
/// single literal. The pieces are decoded first and their bytes joined; joining their texts instead would be wrong,
/// because an escape ends at its literal's end - `"\x1" "2"` is two bytes, `"\x12"` one. The joined bytes are written
/// back as one literal (`encodeCString`), so every reader of a string token sees the whole string.
fn mergeAdjacentStringLiterals(gpa: Allocator, tokens: *ArrayList(Token)) !void {
    const items: []Token = tokens.items;
    var read_index: usize = 0;
    var write_index: usize = 0;
    while (read_index < items.len) {
        const token: Token = items[read_index];
        const starts_run: bool = token.kind == .str and read_index + 1 < items.len and
            items[read_index + 1].kind == .str;
        if (!starts_run) {
            items[write_index] = token;
            write_index += 1;
            read_index += 1;
            continue;
        }
        var joined_bytes: ArrayList(u8) = .empty;
        defer joined_bytes.deinit(gpa);
        while (read_index < items.len and items[read_index].kind == .str) : (read_index += 1) {
            const piece_bytes: []u8 = try decodeCString(gpa, literalBody(items[read_index].text));
            defer gpa.free(piece_bytes);
            try joined_bytes.appendSlice(gpa, piece_bytes);
        }
        const joined_text: []const u8 = try encodeCString(gpa, joined_bytes.items);
        items[write_index] = .{ .kind = .str, .text = joined_text, .line = token.line };
        write_index += 1;
    }
    tokens.shrinkRetainingCapacity(write_index);
}

/// One source-map entry: generated JS line -> originating C line (1-based).
const LineMap = struct { gen: u32, src: u32 };

/// Longest-match punctuators (order matters: longer first).
const puncts = [_][]const u8{
    "<<=", ">>=", "...",
    "<<",  ">>",  "<=",
    ">=",  "==",  "!=",
    "&&",  "||",  "++",
    "--",  "+=",  "-=",
    "*=",  "/=",  "%=",
    "&=",  "|=",  "^=",
    "->",  "(",   ")",
    "{",   "}",   "[",
    "]",   ";",   ",",
    "+",   "-",   "*",
    "/",   "%",   "<",
    ">",   "=",   "&",
    "|",   "^",   "~",
    "!",   "?",   ":",
    ".",
};

// Character-class predicates used by the lexer (and mirrored, with `$`, in the
// minifier above).
fn isIdentStart(c: u8) bool {
    return (c >= 'a' and c <= 'z') or (c >= 'A' and c <= 'Z') or c == '_';
}
fn isIdentChar(c: u8) bool {
    return isIdentStart(c) or (c >= '0' and c <= '9');
}
fn isDigit(c: u8) bool {
    return c >= '0' and c <= '9';
}

// The hand-written tokenizer. Walks the preprocessed C byte-by-byte and hands
// out one Token at a time; `main` drives it in a loop to build the flat token
// slice the parser then walks. No buffering, no lookahead beyond the current
// char - the parser does its own peeking over the finished slice.
const Lexer = struct {
    src: []const u8,
    i: usize = 0,
    last_start: usize = 0, // byte offset where the most recent token began

    // Skip whitespace and // line + /* block */ comments, leaving self.i parked on
    // the next real character. Called at the top of every `next`.
    fn skipTrivia(self: *Lexer) void {
        while (self.i < self.src.len) {
            const c: u8 = self.src[self.i];
            if (c == ' ' or c == '\t' or c == '\r' or c == '\n') {
                self.i += 1;
            } else if (c == '/' and self.i + 1 < self.src.len and self.src[self.i + 1] == '/') {
                while (self.i < self.src.len and self.src[self.i] != '\n') {
                    self.i += 1;
                }
            } else if (c == '/' and self.i + 1 < self.src.len and self.src[self.i + 1] == '*') {
                self.i += 2;
                while (self.i + 1 < self.src.len) {
                    if (self.src[self.i] == '*' and self.src[self.i + 1] == '/') {
                        break;
                    }
                    self.i += 1;
                }
                self.i += 2;
            } else {
                break;
            }
        }
    }

    // Produce the next token - this is essentially the entire lexer. In order it
    // tries: identifier/keyword, string-or-char literal (quotes stripped, escapes
    // left raw for decodeCString later), number (digits/hex/suffixes and a signed
    // exponent kept attached), then a longest-match punctuator. An unknown byte is
    // emitted as a 1-char punct so we can never spin in place.
    fn nextToken(self: *Lexer) Token {
        self.skipTrivia();
        self.last_start = self.i;
        if (self.i >= self.src.len) {
            return .{ .kind = .eof, .text = "" };
        }
        const c: u8 = self.src[self.i];
        const start: usize = self.i;

        if (isIdentStart(c)) {
            while (self.i < self.src.len and isIdentChar(self.src[self.i])) {
                self.i += 1;
            }
            return .{ .kind = .ident, .text = self.src[start..self.i] };
        }
        // A string literal or a character constant, its text kept whole - quotes and raw escapes - so that it can never
        // be mistaken for a punctuator (`TokenKind`); a backslash escapes the character after it, a quote included.
        if (c == '"' or c == '\'') {
            const quote: u8 = c;
            self.i += 1;
            while (self.i < self.src.len and self.src[self.i] != quote) {
                if (self.src[self.i] == '\\' and self.i + 1 < self.src.len) {
                    self.i += 1;
                }
                self.i += 1;
            }
            if (self.i < self.src.len) {
                self.i += 1;
            } // closing quote
            const literal_kind: TokenKind = if (quote == '"') .str else .char;
            return .{ .kind = literal_kind, .text = self.src[start..self.i] };
        }
        if (isDigit(c) or
            (c == '.' and self.i + 1 < self.src.len and isDigit(self.src[self.i + 1])))
        {
            // number: digits, hex, '.', signed exponents, and integer/float suffixes
            const consumeNum = struct {
                fn run(lx: *Lexer) void {
                    while (lx.i < lx.src.len) {
                        const ch: u8 = lx.src[lx.i];
                        if (isIdentChar(ch) or ch == '.') {
                            lx.i += 1;
                            // a sign immediately after an exponent marker is part of
                            // the number (e.g. 1.0e-14, 0x1p+3), not a separate op.
                            if ((ch == 'e' or ch == 'E' or ch == 'p' or ch == 'P') and
                                lx.i < lx.src.len and (lx.src[lx.i] == '+' or lx.src[lx.i] == '-'))
                            {
                                lx.i += 1;
                            }
                            continue;
                        }
                        break;
                    }
                }
            }.run;
            if (c == '0' and self.i + 1 < self.src.len and
                (self.src[self.i + 1] == 'x' or self.src[self.i + 1] == 'X'))
            {
                self.i += 2;
                consumeNum(self);
            } else {
                consumeNum(self);
            }
            return .{ .kind = .number, .text = self.src[start..self.i] };
        }
        // punctuator: longest match
        for (puncts) |p| {
            if (startsWith(u8, self.src[self.i..], p)) {
                self.i += p.len;
                return .{ .kind = .punct, .text = p };
            }
        }
        // unknown byte: emit as a 1-char punct so we don't loop forever
        self.i += 1;
        return .{ .kind = .punct, .text = self.src[start..self.i] };
    }
};

// ----------------------------------------------------------------------------
// Preprocess: strip `#`-directive lines, capture object-like `#define A B`
// ----------------------------------------------------------------------------

const Preprocessed = struct {
    src: []u8,
    defines: StringHashMap([]const u8),
};

// STAGE 1 of the pipeline. We are NOT a real C preprocessor: the C-backend's
// output only carries object-like `#define`s (mangled symbol -> friendly name)
// plus one `#include`. So we just harvest each single-token `#define NAME REPL`
// into a map (skipping function-like `NAME(...)` macros) and blank out every
// `#`-line. Blanking instead of deleting keeps C line numbers intact for the
// source map. Those collected defines are applied later as identifier renames
// (applyDefine), which is how call sites can say `zimr_run` instead of the
// mangled `zimr_run__384`.
fn preprocess(gpa: Allocator, input: []const u8) !Preprocessed {
    var out: ArrayList(u8) = .empty;
    var defines = StringHashMap([]const u8).empty;

    var it = splitScalar(u8, input, '\n');
    while (it.next()) |line| {
        const trimmed = trimStart(u8, line, " \t");
        if (trimmed.len > 0 and trimmed[0] == '#') {
            // capture: #define NAME REPLACEMENT  (object-like only, single replacement token)
            const after_hash = trimStart(u8, trimmed[1..], " \t");
            if (startsWith(u8, after_hash, "define")) {
                const rest = trimStart(u8, after_hash["define".len..], " \t");
                // NAME = leading identifier
                var n: usize = 0;
                if (rest.len > 0 and isIdentStart(rest[0])) {
                    while (n < rest.len and isIdentChar(rest[n])) {
                        n += 1;
                    }
                    const name: []const u8 = rest[0..n];
                    // function-like macro if immediately followed by '(': ignore
                    // those. End-of-line (n == rest.len) is a valueless object-like
                    // macro: nothing to record (no replacement), but don't treat the
                    // boundary as "function-like".
                    if (n >= rest.len or rest[n] != '(') {
                        const repl = trim(u8, rest[n..], " \t\r");
                        // single-token replacement only
                        if (repl.len > 0 and std.mem.indexOfAny(u8, repl, " \t") == null) {
                            try defines.put(gpa, name, repl);
                        }
                    }
                }
            }
            // drop the directive line entirely (replace with blank line for sanity)
            try out.append(gpa, '\n');
            continue;
        }
        try out.appendSlice(gpa, line);
        try out.append(gpa, '\n');
    }
    return .{ .src = try out.toOwnedSlice(gpa), .defines = defines };
}

// ----------------------------------------------------------------------------
// Types (just enough to know integer width & signedness for masking)
// ----------------------------------------------------------------------------

const CTypeKind = enum { int, float, ptr, boolean, void_, strct, other };

/// What a pointer points at (enough to pick a heap view + element size).
const Elem = struct { bits: u16, signed: bool, float: bool, struct_tag: ?[]const u8 = null };

const CType = struct {
    kind: CTypeKind = .int,
    bits: u16 = 32,
    signed: bool = true,
    elem: ?Elem = null, // set when kind == .ptr
    struct_tag: ?[]const u8 = null, // set when this names a struct/union type
};

const Field = struct {
    name: []const u8,
    offset: u32,
    bits: u16,
    signed: bool,
    float: bool,
    struct_tag: ?[]const u8 = null,
    size: u32 = 0,
    ptr_elem: ?Elem = null,
    /// Declared `T name[N]`: a row of elements in place, and a brace of them in an initializer. Kept from the
    /// declaration, because the size does not say it: an array of ONE element is as big as the element.
    is_array: bool = false,
};
const StructLayout = struct { size: u32, fields: []const Field, align_: u32 = 4 };

/// What a copy of a struct goes by whose layout was never seen: one word, which may lie anywhere.
const unknown_struct: StructLayout = .{ .size = 4, .fields = &.{}, .align_ = 1 };

/// A deferred pointer relocation: write the heap offset of global `target` (a
/// 4-byte pointer in our model) into the data image at byte address `addr`,
/// once all globals have offsets. `width` is the slot size (4 for a pointer).
/// A pointer in the data image waiting for its target's address: written at `addr`, `width` bytes, once every global
/// has its offset and every address-taken function its table index (`applyRelocations`). `token_index` is the
/// element's first token, for a report.
const Reloc = struct { addr: u32, target: []const u8, width: u8, token_index: usize };

const ArrayInfo = struct { count: u32, elem_size: u32, elem: Elem };

/// Map a Zig primitive element name ("u8","i32","f32",...) to an Elem.
fn elemFromName(name: []const u8) ?Elem {
    if (eql(u8, name, "u8")) {
        return .{ .bits = 8, .signed = false, .float = false };
    }
    if (eql(u8, name, "i8")) {
        return .{ .bits = 8, .signed = true, .float = false };
    }
    if (eql(u8, name, "u16")) {
        return .{ .bits = 16, .signed = false, .float = false };
    }
    if (eql(u8, name, "i16")) {
        return .{ .bits = 16, .signed = true, .float = false };
    }
    if (eql(u8, name, "u32")) {
        return .{ .bits = 32, .signed = false, .float = false };
    }
    if (eql(u8, name, "i32")) {
        return .{ .bits = 32, .signed = true, .float = false };
    }
    if (eql(u8, name, "u64")) {
        return .{ .bits = 64, .signed = false, .float = false };
    }
    if (eql(u8, name, "i64")) {
        return .{ .bits = 64, .signed = true, .float = false };
    }
    if (eql(u8, name, "f32")) {
        return .{ .bits = 32, .signed = false, .float = true };
    }
    if (eql(u8, name, "f64")) {
        return .{ .bits = 64, .signed = false, .float = true };
    }
    // Arbitrary-width integers: u40, i48, u33, i7, ... (the C backend stores a 33-63
    // bit element in 64-bit cells, an 8-31 bit one in its next-power-of-2 cell -
    // the heap view picks the cell from .bits). Without this, an odd-width element
    // type returned null, so e.g. arr_6_u40 was misread as an array-of-struct and
    // its element store silently lowered to a load (dropping the write).
    if ((name[0] == 'u' or name[0] == 'i') and name.len > 1) {
        if (parseInt(u16, name[1..], 10)) |bits| {
            if (bits >= 1 and bits <= 128) {
                return .{ .bits = bits, .signed = name[0] == 'i', .float = false };
            }
        } else |_| {}
    }
    return null;
}

/// True if `e` is a single fully-parenthesized expression whose outermost
/// operation produces exactly `suffix` (e.g. " | 0", " >>> 0", " & 255"). Lets
/// `wrap` be idempotent - re-wrapping an already-canonical value is skipped,
/// which removes the pervasive double coercions (`((x | 0) | 0)` -> `(x | 0)`).
fn outerWrapIs(e: []const u8, suffix: []const u8) bool {
    if (e.len < suffix.len + 2) {
        return false;
    }
    if (e[0] != '(' or e[e.len - 1] != ')') {
        return false;
    }
    var depth: usize = 0;
    for (e, 0..) |c, idx| {
        if (c == '(') {
            depth += 1;
        } else if (c == ')') {
            depth -= 1;
            // the leading '(' must close only at the very end - i.e. the parens
            // span the whole expression, so `suffix` really is the outermost op.
            if (depth == 0 and idx != e.len - 1) {
                return false;
            }
        }
    }
    return endsWith(u8, e[1 .. e.len - 1], suffix);
}

/// True if `e` is exactly one call `fn_name(...)` spanning the whole expression
/// (so e.g. `Math.trunc(Math.trunc(x))` collapses to a single trunc in `wrap`).
/// Parse a bare decimal integer (a resolved static-data offset / a literal length).
/// Tolerates surrounding spaces/parens; returns null for anything non-numeric, so the
/// monomorphic resolver only fires when the name pointer reduced to a constant offset.
fn parseDecimalLit(s: []const u8) ?usize {
    const t = trim(u8, s, " ()");
    if (t.len == 0) {
        return null;
    }
    var v: usize = 0;
    for (t) |c| {
        if (c < '0' or c > '9') {
            return null;
        }
        v = v * 10 + (c - '0');
    }
    return v;
}

/// True if `s` is a plain JS identifier (safe to emit as `obj.s`). Method/property
/// names are identifiers; anything else (a dash, empty, leading digit) falls back.
fn isJsIdent(s: []const u8) bool {
    if (s.len == 0) {
        return false;
    }
    for (s, 0..) |c, i| {
        const alpha: bool = (c >= 'a' and c <= 'z') or (c >= 'A' and c <= 'Z') or c == '_' or c == '$';
        const digit: bool = c >= '0' and c <= '9';
        if (!(alpha or (i > 0 and digit))) {
            return false;
        }
    }
    return true;
}

fn outerCallIs(e: []const u8, fn_name: []const u8) bool {
    if (!startsWith(u8, e, fn_name)) {
        return false;
    }
    if (e.len <= fn_name.len or e[fn_name.len] != '(') {
        return false;
    }
    if (e[e.len - 1] != ')') {
        return false;
    }
    var depth: usize = 0;
    for (e, 0..) |c, idx| {
        if (c == '(') {
            depth += 1;
        } else if (c == ')') {
            depth -= 1;
            if (depth == 0 and idx != e.len - 1) {
                return false;
            }
        }
    }
    return true;
}
/// `arr_<count>_<elem>_<id>` (e.g. `arr_4096_u8_2372`, `arr_8_u32_2568`).
/// Returns the element count and element type, or null if `tag` isn't one.
/// True if `tag` is one of the C backend's synthetic fixed-array wrapper structs
/// - `arr_<count>_<elem>...` (and the sentinel form `arr_<count>s<sentinel>_<elem>`),
/// i.e. `arr_` immediately followed by a DIGIT (the element count). A USER struct
/// or module whose mangled name merely begins with `arr_<letter>` (e.g.
/// `arr_of_arr_struct_P`) is NOT a wrapper and must not be diverted by the
/// wrapper-detection sites - doing so drops it from struct-pointer/value tracking
/// and silently lowers `p->field` to a bogus JS property access.
fn looksLikeArrayWrapper(tag: []const u8) bool {
    return startsWith(u8, tag, "arr_") and tag.len > "arr_".len and isDigit(tag["arr_".len]);
}

// elem* - the bridge from a C element/field type (Elem) to how it's physically
// touched in the emitted JS. elemShift = log2 of the byte stride, elemSize =
// that stride in bytes, elemView = the typed-array view to index through
// (__HEAPU8 / __HEAP16 / __HEAPF64 / ...), and fieldElem just lifts a struct
// Field into the Elem those three expect. Codegen leans on these constantly to
// turn `*p` / `s.field` into the right `__MEM` view and index.
fn elemShift(e: Elem) u3 {
    return switch (e.bits) {
        8 => 0,
        16 => 1,
        // 64-bit floats use the 8-byte HEAPF64 view (shift 3). 64-bit ints keep
        // shift 2 because the scalar @bitCast/scratch idiom views them through the
        // 32-bit (low-word) array; their array/pointer STRIDE is 8 (see elemSize)
        // and real loads/stores go through __ld/st64, so values round-trip within
        // 2^53. (Only >2^53 magnitudes remain lossy - a JS Number limit.)
        64 => if (e.float) 3 else 2,
        else => 2, // 32-bit ints and f32
    };
}

fn elemSize(e: Elem) usize {
    // 64-bit ints/floats occupy 8 bytes - the array/pointer STRIDE - even though
    // 64-bit ints are viewed through the 32-bit (low-word) typed array. Keeping
    // stride and view-shift separate is what makes `&arr[i]` for i64/u64 land on
    // the right 8-byte element (the load/store itself reads two words via __ld64).
    if (e.bits > 32 and e.bits <= 64) {
        return 8;
    }
    // A 128-bit integer occupies 16 bytes: the stride of an array of them, the limbs of an integer wider than 128
    // bits (`struct int_128x2 { zig_u128 limbs[2]; }`) included. c2js loads and stores no 128-bit value through a
    // typed view (`heapLoad` refuses one); the `_big` helpers read the limbs as words (`__ldbig`).
    if (e.bits > 64 and e.bits <= 128 and !e.float) {
        return 16;
    }
    return @as(usize, 1) << elemShift(e);
}

fn parseArrTag(tag: []const u8) ?ArrayInfo {
    if (!startsWith(u8, tag, "arr_")) {
        return null;
    }
    var it = splitScalar(u8, tag["arr_".len..], '_');
    const count_s_raw: []const u8 = it.next() orelse return null;
    const elem_s: []const u8 = it.next() orelse return null;
    // A sentinel-terminated array encodes its count as `<N>s<sentinelTypeId>`
    // (e.g. `arr_4s177_u32` for `[4:0]u32`); take the digits before `s` as the
    // count so a non-string sentinel array is still recognized as an array wrapper
    // (otherwise structTagOf diverts it and `t.array[i]` becomes a literal JS
    // property access on a heap offset -> a runtime crash). The actual element
    // count incl. the sentinel comes from the struct's own layout, not this.
    var count_s: []const u8 = count_s_raw;
    if (indexOf(u8, count_s_raw, "s")) |si| {
        count_s = count_s_raw[0..si];
    }
    const count = parseInt(u32, count_s, 10) catch return null;
    // An array of pointers (`arr_N_ptr_<pointee>_<id>`): in our model a pointer
    // is a 4-byte heap offset, so the element is a 32-bit unsigned slot. (The C
    // ABI sizes pointers at 8, but the transpiler models them as 4 everywhere;
    // matching that here is what lets `&tbl->array[i]` for a mutable global
    // pointer array stride correctly instead of falling back to a spurious load.)
    const e: Elem = if (eql(u8, elem_s, "ptr"))
        .{ .bits = 32, .signed = false, .float = false }
    else
        elemFromName(elem_s) orelse return null;
    // elem_size is the ABI STORAGE CELL size (the array stride), NOT the byte
    // width: a 33-63 bit element (u40/u48) lives in an 8-byte cell, so `(bits+7)/8`
    // (=5/6) would under-reserve the backing buffer and let a later scratch slot
    // (e.g. bitcast_slot) alias one element of a whole-array copy. elemSize matches
    // the stride the store/read already use (`__ld64`/`__st64` for 33-64 bit).
    return .{ .count = count, .elem_size = @intCast(elemSize(e)), .elem = e };
}

/// True if `tag` is an array wrapper whose ELEMENT is a struct, i.e.
/// `arr_<int>_<non-primitive>` (e.g. `arr_3_aos_P`, `arr_4_vec_4_f32`,
/// `arr_3_arr_3_i32`). Distinguishes arrays-of-structs from primitive arrays
/// (`arr_4_i32`, where the element parses as a primitive) and from sentinel
/// string wrappers (`arr_26s115_u8`, where the count fails to parse as an int).
fn isStructElemArrayTag(tag: []const u8) bool {
    if (!startsWith(u8, tag, "arr_")) {
        return false;
    }
    var it = splitScalar(u8, tag["arr_".len..], '_');
    const count_s_raw: []const u8 = it.next() orelse return false;
    const elem_s: []const u8 = it.next() orelse return false;
    // A sentinel array encodes its count as `<N>s<sentinelTypeId>` (e.g.
    // `arr_3s181_<enumTag>`); take the digits before `s`. A sentinel array whose
    // element is a NON-primitive (an enum-tag/struct typedef) is still an
    // array-of-aggregates and must be treated as a struct value - not diverted to
    // the scalar/string path (which read its first bytes as one number). A sentinel
    // u8/u32 array keeps a primitive element here, so it still returns false.
    var count_s: []const u8 = count_s_raw;
    if (indexOf(u8, count_s_raw, "s")) |si| {
        count_s = count_s_raw[0..si];
    }
    _ = parseInt(u32, count_s, 10) catch return false; // not an array wrapper count
    return elemFromName(elem_s) == null; // non-primitive element -> array of structs
}

/// If `specs` name a fixed-array wrapper struct (`struct arr_..._...`), return
/// its array info. Used to size array globals and decode element accesses.
fn arrayStructInfo(specs: []const Token) ?ArrayInfo {
    for (specs) |t| {
        if (t.kind == .ident and startsWith(u8, t.text, "arr_")) {
            if (parseArrTag(t.text)) |info| {
                return info;
            }
        }
    }
    return null;
}

/// If `specs` is `struct <tag> ... *` (a pointer to a struct), return the tag.
// structPtrTagOf and structTagOf operate on *Transpiler, while Transpiler's own methods
// call them back (3 call sites) - a Transpiler<->helpers mutual recursion. Helpers-first
// costs one forward edge (this *Transpiler reference); the reverse order would cost two.
// lint:off decl-order: Transpiler<->structPtrTagOf/structTagOf mutual recursion
fn structPtrTagOf(self: *Transpiler, specs: []const Token) ?[]const u8 {
    var saw_struct: bool = false;
    var saw_star: bool = false;
    var tag: ?[]const u8 = null;
    for (specs) |t| {
        if (eql(u8, t.text, "*")) {
            saw_star = true;
        }
        if (eql(u8, t.text, "struct") or eql(u8, t.text, "union")) {
            saw_struct = true;
            continue;
        }
        if (t.kind == .ident and tag == null) {
            // A struct typedef alias (e.g. the C backend's `aligned__N_X`) implies a
            // struct even without the `struct` keyword - resolve it to the real tag.
            if (self.struct_aliases.get(t.text)) |real| {
                tag = real;
                continue;
            }
            if (saw_struct) {
                // Track pointers to clean primitive-array wrappers (`arr_4_i32 *` -
                // the inner row of a `[N][M]`), to STRUCT-element array wrappers
                // (`arr_2_aos_P *` - the inner row of a `[N][M]struct`, detected via
                // isStructElemArrayTag), and to non-array structs (named structs,
                // `vec_*`). Leave sentinel string wrappers (`arr_26s115_u8`,
                // parseArrTag-fail AND not a struct-elem array) to their string path.
                if (looksLikeArrayWrapper(t.text) and parseArrTag(t.text) == null and !isStructElemArrayTag(t.text)) {
                    return null;
                }
                tag = t.text;
            }
        }
    }
    return if (saw_star) tag else null;
}

/// Pointer depth: the number of `*` tokens in a type-specifier list. Used to
/// tell a single-star struct pointer (`struct X *`, deref = identity) from a
/// double-star one (`struct X **`, deref = a u32 pointer load).
fn countStars(specs: []const Token) usize {
    var n: usize = 0;
    for (specs) |t| {
        if (eql(u8, t.text, "*")) {
            n += 1;
        }
    }
    return n;
}

/// If `specs` is `struct <tag>` (no pointer), return the tag. Used to detect
/// struct-value locals/params. Skips the `arr_` wrapper structs (handled
/// separately) and anything with a '*' (those are pointers, not values).
fn structTagOf(self: *Transpiler, specs: []const Token) ?[]const u8 {
    var saw_struct: bool = false;
    var tag: ?[]const u8 = null;
    for (specs) |t| {
        if (eql(u8, t.text, "*")) {
            return null;
        } // pointer, not a value
        if (eql(u8, t.text, "struct") or eql(u8, t.text, "union")) {
            saw_struct = true;
            continue;
        }
        if (t.kind == .ident and tag == null) {
            // A struct typedef alias used as a VALUE (e.g. `aligned__N_X foo`)
            // resolves to the real struct tag.
            if (self.struct_aliases.get(t.text)) |real| {
                tag = real;
                continue;
            }
            if (saw_struct) {
                // Divert primitive-array wrappers (`arr_4_i32`, handled by
                // arrayStructInfo) AND sentinel string wrappers (`arr_26s115_u8`,
                // handled as data). Only an array whose element is itself a struct
                // (`arr_3_aos_P`, `arr_4_vec_4_f32`, `arr_3_arr_3_i32`) is treated as
                // a struct value here, so its `array` field indexes element structs.
                if (looksLikeArrayWrapper(t.text) and !isStructElemArrayTag(t.text)) {
                    return null;
                }
                tag = t.text;
            }
        }
    }
    return tag;
}

/// The struct/union tag of a by-value type, INCLUDING array wrappers
/// (`arr_N_T`). Unlike structTagOf this does not divert primitive-array
/// wrappers, because for nested struct-FIELD layout an `arr_N_T` member is a
/// real nested struct that must be sized by its layout (so `[N][M]T` and
/// `[N]Vec` fields get the element-struct stride). Returns null for pointers.
fn structTypeNameOf(specs: []const Token) ?[]const u8 {
    var saw_struct: bool = false;
    for (specs) |t| {
        if (eql(u8, t.text, "*")) {
            return null;
        } // pointer, not a value
        if (eql(u8, t.text, "struct") or eql(u8, t.text, "union")) {
            saw_struct = true;
            continue;
        }
        if (t.kind == .ident and saw_struct) {
            return t.text;
        }
    }
    return null;
}

/// Byte size of a C primitive type name, used to resolve `sizeof(T)` and the
/// underlying width of a bitpack-struct (`bitpack__...`) typedef.
fn primSizeOf(name: []const u8) ?u32 {
    if (eql(u8, name, "uint8_t") or eql(u8, name, "int8_t") or eql(u8, name, "bool")) {
        return 1;
    }
    if (eql(u8, name, "uint16_t") or eql(u8, name, "int16_t")) {
        return 2;
    }
    if (eql(u8, name, "uint32_t") or eql(u8, name, "int32_t") or eql(u8, name, "float")) {
        return 4;
    }
    if (eql(u8, name, "uint64_t") or eql(u8, name, "int64_t") or eql(u8, name, "double")) {
        return 8;
    }
    return null;
}

fn fieldElem(f: Field) Elem {
    return .{ .bits = f.bits, .signed = f.signed, .float = f.float };
}

fn elemView(e: Elem) []const u8 {
    if (e.float) {
        return if (e.bits == 64) "__HEAPF64" else "__HEAPF32";
    }
    return switch (e.bits) {
        8 => if (e.signed) "__HEAP8" else "__HEAPU8",
        16 => if (e.signed) "__HEAP16" else "__HEAPU16",
        // 64-bit int loads/stores go through heapLoad/heapStore -> __ldi64/__ldu64/
        // __st64 (two 32-bit words), so this branch is reached only by the scalar
        // @bitCast/scratch idiom, which reads the low word - hence the 32-bit U32 view.
        64 => if (e.signed) "__HEAP32" else "__HEAPU32",
        else => if (e.signed) "__HEAP32" else "__HEAPU32",
    };
}

/// Build the heap-view Elem for a scalar CType (used to reinterpret a scalar
/// @bitCast through a typed view). bool occupies one byte.
fn elemOfTy(ty: CType) Elem {
    return switch (ty.kind) {
        .float => .{ .bits = ty.bits, .signed = false, .float = true },
        .boolean => .{ .bits = 8, .signed = false, .float = false },
        else => .{ .bits = if (ty.bits == 0) 32 else ty.bits, .signed = ty.signed, .float = false },
    };
}

/// Resolve a base C type keyword to width/signedness. Covers exactly what
/// Zig's C backend emits, plus the common builtin spellings.
fn baseType(name: []const u8) ?CType {
    if (eql(u8, name, "void")) {
        return .{ .kind = .void_ };
    }
    if (eql(u8, name, "bool") or eql(u8, name, "_Bool")) {
        return .{
            .kind = .boolean,
            .bits = 8,
            .signed = false,
        };
    }
    if (eql(u8, name, "float") or eql(u8, name, "zig_f32")) {
        return .{
            .kind = .float,
            .bits = 32,
            .signed = true,
        };
    }
    if (eql(u8, name, "double") or eql(u8, name, "zig_f64")) {
        return .{
            .kind = .float,
            .bits = 64,
            .signed = true,
        };
    }
    if (eql(u8, name, "uint8_t")) {
        return .{ .bits = 8, .signed = false };
    }
    if (eql(u8, name, "uint16_t")) {
        return .{ .bits = 16, .signed = false };
    }
    if (eql(u8, name, "uint32_t")) {
        return .{ .bits = 32, .signed = false };
    }
    if (eql(u8, name, "uint64_t")) {
        return .{ .bits = 64, .signed = false };
    }
    if (eql(u8, name, "int8_t")) {
        return .{ .bits = 8, .signed = true };
    }
    if (eql(u8, name, "int16_t")) {
        return .{ .bits = 16, .signed = true };
    }
    if (eql(u8, name, "int32_t")) {
        return .{ .bits = 32, .signed = true };
    }
    if (eql(u8, name, "int64_t")) {
        return .{ .bits = 64, .signed = true };
    }
    // 128-bit (the C backend's typedefs). Represented as BigInt in the emitted JS;
    // see bigInt128 and wrap()'s bits==128 case (no Number coercion).
    if (eql(u8, name, "zig_u128")) {
        return .{ .bits = 128, .signed = false };
    }
    if (eql(u8, name, "zig_i128")) {
        return .{ .bits = 128, .signed = true };
    }
    // wasm32 ABI: pointer-sized integers are 32-bit
    if (eql(u8, name, "size_t") or eql(u8, name, "uintptr_t")) {
        return .{
            .bits = 32,
            .signed = false,
        };
    }
    if (eql(u8, name, "ssize_t") or eql(u8, name, "ptrdiff_t") or
        eql(u8, name, "intptr_t"))
    {
        return .{
            .bits = 32,
            .signed = true,
        };
    }
    return null;
}

// Is this identifier a qualifier that may follow a `*` inside a declarator - the
// `const` in `int32_t (*const *t5)(int32_t)`, a pointer to a const function
// pointer? Only these four can sit between a declarator's stars. A qualifier says
// whether the slot may be written, never where it is or how wide, so the JS model
// of the pointer is the same with or without it: a declarator scan steps over them.
fn isPointerQualifier(name: []const u8) bool {
    const qualifiers = [_][]const u8{ "const", "volatile", "restrict", "_Atomic" };
    for (qualifiers) |qualifier| {
        if (eql(u8, name, qualifier)) {
            return true;
        }
    }
    return false;
}

// Is this identifier a C type keyword/qualifier - something a declaration could
// start with? Covers the standard set plus the backend's `zig_*` specifiers,
// but NOT `zig_e_*` (how the backend escapes a real name that collides with a C
// keyword). Feeds looksLikeDecl and cast detection.
fn isTypeQualifierOrSpecifier(name: []const u8) bool {
    const kws = [_][]const u8{
        "const",  "volatile", "static",   "register", "inline",  "zig_extern",
        "extern", "signed",   "unsigned", "short",    "long",    "int",
        "char",   "struct",   "union",    "enum",     "_Atomic", "restrict",
    };
    for (kws) |k| {
        if (eql(u8, name, k)) {
            return true;
        }
    }
    // zig_ backend attributes (zig_nonstring, zig_align, ...) and types
    // (zig_f32, ...) are specifiers; but `zig_e_<name>` is how the backend
    // escapes an identifier that collides with a C keyword (a field/var named
    // `int`, `float`, ...), so those are real names, not specifiers. The noreturn
    // trap primitives (zig_unreachable/zig_trap) are FUNCTIONS, not types - exclude
    // them so a bare `zig_unreachable();` statement is parsed as a call (-> __panic)
    // instead of being mistaken for a declaration and dropped. The atomic helpers
    // (zig_atomic_store/_load, zig_atomicrmw_*, zig_cmpxchg_*, zig_fence) are FUNCTIONS
    // too and must be excluded for the same reason - but `zig_atomic` (no trailing
    // `_`) is the type macro used in casts `(zig_atomic(T) *)`, so it stays a specifier.
    // So are the helpers for integers wider than 128 bits (`zig_mul_big(&r, &a, &b,
    // ...);`, `zig_big_intCast_u128(...)`): most return nothing and stand as a
    // statement of their own, which as a "declaration" vanished - leaving the wide
    // integer unwritten, read back as 0.
    const is_big_integer_helper: bool = endsWith(u8, name, "_big") or startsWith(u8, name, "zig_big_");
    if (startsWith(u8, name, "zig_") and !startsWith(u8, name, "zig_e_") and
        !eql(u8, name, "zig_unreachable") and !eql(u8, name, "zig_trap") and
        !startsWith(u8, name, "zig_atomic_") and !startsWith(u8, name, "zig_atomicrmw") and
        !startsWith(u8, name, "zig_cmpxchg") and !startsWith(u8, name, "zig_fence") and
        !is_big_integer_helper)
    {
        return true;
    }
    return baseType(name) != null;
}

/// Compute a CType from a run of declaration-specifier tokens (e.g. `uint32_t const`,
/// `unsigned int`, `void`, or a pointer `... *`).
fn tyFromSpecifiers(toks: []const Token) CType {
    var base: CType = .{ .kind = .int, .bits = 32, .signed = true };
    var saw_base: bool = false;
    var saw_unsigned: bool = false;
    var saw_signed: bool = false;
    var long_count: u8 = 0;
    var saw_short: bool = false;
    var saw_int: bool = false;
    var saw_char: bool = false;
    var stars: u8 = 0;
    var saw_struct: bool = false;
    var struct_tag: ?[]const u8 = null;
    for (toks) |t| {
        if (eql(u8, t.text, "*")) {
            stars += 1;
            continue;
        }
        if (eql(u8, t.text, "struct") or eql(u8, t.text, "union")) {
            saw_struct = true;
            continue;
        }
        if (t.kind != .ident) {
            continue;
        }
        if (saw_struct and struct_tag == null) {
            // the identifier right after `struct`/`union` is the type tag
            struct_tag = t.text;
            continue;
        }
        if (baseType(t.text)) |b| {
            base = b;
            saw_base = true;
            continue;
        }
        if (eql(u8, t.text, "unsigned")) {
            saw_unsigned = true;
        }
        if (eql(u8, t.text, "signed")) {
            saw_signed = true;
        }
        if (eql(u8, t.text, "long")) {
            long_count += 1;
        }
        if (eql(u8, t.text, "short")) {
            saw_short = true;
        }
        if (eql(u8, t.text, "int")) {
            saw_int = true;
        }
        if (eql(u8, t.text, "char")) {
            saw_char = true;
        }
    }
    if (!saw_base and
        (saw_unsigned or saw_signed or saw_short or saw_int or saw_char or long_count > 0))
    {
        base = .{ .kind = .int, .bits = 32, .signed = !saw_unsigned };
        if (saw_char) {
            base.bits = 8;
        }
        if (saw_short) {
            base.bits = 16;
        }
        // wasm32 / ILP32 C ABI: `long` is 32-bit; only `long long` is 64-bit.
        if (long_count >= 2) {
            base.bits = 64;
        }
        if (saw_unsigned) {
            base.signed = false;
        }
        if (saw_signed) {
            base.signed = true;
        }
    }
    if (stars > 0) {
        const elem: Elem = .{
            .bits = if (base.kind == .void_) 8 else base.bits,
            .signed = base.signed,
            .float = base.kind == .float,
            // a single pointer to a struct carries the pointee tag, so element
            // strides/accesses (e.g. `slice.ptr[i].field`) size by the struct.
            .struct_tag = if (stars == 1) struct_tag else null,
        };
        return .{
            .kind = .ptr,
            .bits = 32,
            .signed = false,
            .elem = if (stars == 1) elem else null,
        };
    }
    return base;
}

// ----------------------------------------------------------------------------
// Statement AST + lowered control-flow ops
// ----------------------------------------------------------------------------

// Recursive statement AST: `Stmt` (below) is a union over these kinds, and each
// kind embeds `[]const Stmt` for its nested body. The reference cycle between
// `Stmt` and its kinds is irreducible - neither side can be fully declared before
// the other - so the forward reference to `Stmt` here is opted in deliberately.
// lint:off decl-order: Stmt<->statement-kind structs form a recursive AST cycle
const IfStmt = struct { cond: []const u8, then: []const Stmt, els: ?[]const Stmt };
const WhileStmt = struct { cond: []const u8, body: []const Stmt };
const ForStmt = struct { init: ?[]const u8, cond: ?[]const u8, step: ?[]const u8, body: []const Stmt };
const Case = struct { value: ?[]const u8, body: []const Stmt }; // value null => default
const SwitchStmt = struct { expr: []const u8, cases: []const Case };

const Stmt = union(enum) {
    raw: struct { text: []const u8, src: u32 = 0 }, // a JS expr/assignment, emitted as `<text>;`
    ret: struct { val: ?[]const u8, src: u32 = 0 }, // already-wrapped return expr
    label: []const u8,
    goto: []const u8,
    brk,
    cont,
    block: []const Stmt,
    if_: IfStmt,
    while_: WhileStmt,
    for_: ForStmt,
    switch_: SwitchStmt,
    empty,
};

/// Lowered, flat control-flow op (no nesting except inside `line`/`cgoto` text).
const FlowOp = union(enum) {
    line: struct { text: []const u8, src: u32 = 0 }, // emit `<text>;`, from C line `src`
    ret: struct { val: ?[]const u8, src: u32 = 0 },
    label: []const u8, // a state boundary
    goto: []const u8,
    cgoto: struct { cond: []const u8, target: []const u8 }, // if(cond) goto target
};

const Local = struct { name: []const u8, dflt: []const u8 };

// ----------------------------------------------------------------------------
// Transpiler
// ----------------------------------------------------------------------------

const VarInfo = struct { ty: CType };

// The parser AND code generator in one object. One Transpiler is built per
// program (init); `run` drives the whole show. It walks the token slice `toks`
// with a cursor `p` and appends finished JavaScript to `out` as it goes - there
// is no whole-program AST, so parsing an expression and emitting its JS are the
// same step. The pile of StringHashMaps below are the symbol tables: the
// prescans fill some (globals/structs/typedefs/enums/recursion), the rest
// accumulate while functions are parsed. The block after `ret_ty` is
// per-function scratch, reset for each new body.
const Transpiler = struct {
    gpa: Allocator, // arena: all allocations come from here, freed together at exit
    toks: []const Token, // the whole program as one flat token slice (from the lexer)
    p: usize = 0, // parse cursor: index of the next unconsumed token in `toks`
    out: ArrayList(u8) = .empty, // the JavaScript being built up as we parse + lower
    diags: ArrayList([]const u8) = .empty, // places we had to GUESS; reported with the markers
    diag_count: usize = 0, // same, but alloc-free so the gate can never be lost to OOM
    // source-map state: as tokens are consumed, `cur_src_line` follows the C
    // line of the current token. `emit` records (generated-line -> cur_src_line)
    // whenever it starts a new output line, building a JS->C line map.
    cur_src_line: u32 = 0,
    gen_line: u32 = 1, // 1-based current line in `out`
    at_line_start: bool = true,
    line_map: ArrayList(LineMap) = .empty,
    defines: StringHashMap([]const u8),
    vars: StringHashMap(VarInfo),
    structs: StringHashMap(StructLayout),
    globals: StringHashMap(u32), // static data name -> heap offset
    // Scalar global name -> the heap view of its slot. The C backend once read a global through a typed cast,
    // `(*((T*)&name))`, which carried the type; since Zig 0.17 it writes `(*(&name))`, with no type at the access,
    // so the type comes from the declaration (`parseLValueBase`).
    global_scalars: StringHashMap(Elem),
    array_elems: StringHashMap(Elem), // array global/local name -> element type
    // A fixed-array global's name -> its wrapper's tag (`arr_N_T`), kept whether or not the wrapper's layout parsed:
    // what an element access through the global with no cast is typed by (`parseArrayWrapperBase`).
    global_array_wrappers: StringHashMap([]const u8),
    struct_vars: StringHashMap([]const u8), // struct local/global name -> struct tag
    struct_ptrs: StringHashMap([]const u8), // struct-pointer temp name -> pointee struct tag
    // Pointer-to-pointer struct pointers (`struct X **`). A SINGLE-star struct
    // pointer holds a struct's heap offset, so `*p` is identity (the offset
    // itself). A DOUBLE-star one is the address of a slot that holds a struct
    // pointer, so `*pp` must LOAD the stored pointer (a 4-byte offset) - EXCEPT
    // the Zig C-backend's address-of-local round-trip (`pp = &localStructPtr;
    // *pp`), where `&` collapsed a bare (non-heap-backed) local and `*` must
    // hand it straight back. `pp_load` records the temps whose `*` LOADS;
    // membership is decided at the assignment via `addr_local_collapse`, which
    // separates a heap `&ptr->field`/`&var.field`/param address (load) from the
    // bare-`&local` collapse (identity). Struct-pointer locals are never heap-
    // backed (they short-circuit at `structPtrTagOf`), so their `&` always
    // collapses and the round-trip is always identity; a pp param, by contrast,
    // arrives holding a real heap address, so it defaults to load.
    pp_struct_ptrs: StringHashMap(void), // double-star struct-pointer names
    pp_load: StringHashMap(void), // pp struct pointers whose `*` LOADS (vs identity)
    typedefs: StringHashMap(void), // names introduced by `typedef ... NAME;` (e.g. enum tag types)
    // simple `typedef <prim> NAME;` (e.g. enum tag `typedef uint8_t enum__...;`)
    // -> underlying scalar CType, so casts/derefs use the real width
    type_aliases: StringHashMap(CType),
    // `typedef struct TAG NAME;` (e.g. the C backend's `aligned__N_X`) -> real
    // struct TAG; alignment is irrelevant in the heap-offset model
    struct_aliases: StringHashMap([]const u8),
    bitpack_sizes: StringHashMap(u32), // bitpack-struct typedef name (`bitpack__...`) -> byte size
    recursive_fns: StringHashMap(void), // function names in a call-graph cycle (direct or mutual)
    // SHADOW STACK (recursive functions only). Address-taken locals normally get a
    // fixed static scratch slot (fast, reused - but NOT reentrant). In a recursive
    // function that would clobber a live frame across calls, so there each such local
    // instead gets a frame-relative offset here and the function bumps __SP on entry /
    // restores it on exit (the standard wasm/LLVM shadow stack). Non-recursive
    // functions are untouched, so the common path keeps the zero-overhead static slot.
    frame_off: StringHashMap(u32), // per-fn (recursive only): local name -> offset within its stack frame
    frame_size: u32 = 0, // per-fn: total bytes the current recursive function's frame needs
    fn_index: StringHashMap(u32), // every defined function name -> 1-based __FTABLE index (0 = null fn-ptr)
    fn_table: ArrayList([]const u8), // function names in index order (for emitting __FTABLE)
    // per-fn: locals declared `RET (*name)(...)` - calling one dispatches via __FTABLE
    fn_ptr_vars: StringHashMap(void),
    uses_fn_ptr: bool, // some `&<function>` appears as a value -> emit the dispatch table
    // SAFE_HEAP debug mode: route every heap access through __idx()
    // bounds/alignment/null checks (opt-in; release output is unchanged)
    safe: bool = false,
    cur_fn: []const u8 = "", // name of the function currently being lowered
    // Width of the most recently parsed expression, in bits: 64 or 128 means it is a
    // BigInt in the emitted JS, anything else (0/8/16/32) is a Number. Set by the
    // expression leaves (parsePrimary) and propagated by parseUnary/parsePostfix/
    // parseBinary, so a cast/assignment can tell whether to convert BigInt<->Number at a
    // width boundary. Best-effort: an unrecognized leaf leaves it 0 (treated as Number).
    last_w: u16 = 0,
    bitcast_slot: ?u32 = null, // shared 8-byte scratch for scalar @bitCast (memcpy idiom)
    pending_struct_tag: ?[]const u8 = null, // tag of the struct a just-parsed primary yielded
    // scalar pointee of a just-parsed pointer-cast primary (`(T*)x`), for a following `[i]`
    pending_ptr_elem: ?Elem = null,
    //   (e.g. a compound literal), so a following `.array[i]` postfix can resolve it
    data: ArrayList(u8) = .empty, // initialized bytes, laid out from data_base
    data_base: u32 = 1024, // keep low addresses (and 0 = null) clear
    // Deferred pointer relocations: a MUTABLE global's static initializer may
    // contain `&otherGlobal` (a pointer/slice field, or an element of a global
    // pointer array). The pointee's heap offset isn't known until every global
    // has been laid out (forward references), so the `&global` write is recorded
    // here and patched into the data image at the end of prescanScalarGlobals.
    // (A const global's pointer derefs are value-propagated by the C backend, so
    // they never read the data image; a `var` one does - hence this is needed.)
    pending_relocs: ArrayList(Reloc) = .empty,
    heap_top: u32 = 1024, // next free heap offset; set past `data` after prescan,
    // then bumped for local/global scratch WITHOUT growing the emitted image.
    grows_memory: bool = false, // some `@wasmMemoryGrow` was lowered: the heap must be able to grow
    uses_shadow_stack: bool = false, // some function was given a frame on the shadow stack
    ret_ty: CType = .{}, // return type of the function being lowered (for return coercions)

    // per-function lowering state
    locals: ArrayList(Local) = .empty, // current function's declared locals; reset per fn
    local_array_names: ArrayList([]const u8) = .empty, // local-array scratch names to purge per fn
    addr_taken: StringHashMap(void) = undefined, // per-fn: local names whose bare address is taken (`&x`)
    scalar_slots: StringHashMap(u32) = undefined, // per-fn: address-taken SCALAR local -> heap slot offset
    brk_stack: ArrayList([]const u8) = .empty,
    cont_stack: ArrayList([]const u8) = .empty,
    lbl_counter: usize = 0, // monotonic; mints unique __L<n> goto labels
    tmp_counter: usize = 0, // monotonic; mints unique scratch temp names
    // Transient: set true when the `&` handler collapses a bare (non-heap-backed)
    // local to a value passthrough (`&t0` -> `(t0)`), i.e. the address-of-local
    // round-trip. Read right after an assignment RHS to decide whether a pp
    // struct-pointer temp aliases a local (identity deref) or holds a heap
    // address (load deref). Reset before each tracked `=` assignment RHS.
    addr_local_collapse: bool = false,

    // Build a fresh Transpiler over the lexed tokens + the #define map from
    // preprocess. The hashmaps the prescans and parser fill start out empty here.
    fn init(
        gpa: Allocator,
        toks: []const Token,
        defines: StringHashMap([]const u8),
        safe: bool,
    ) Transpiler {
        return .{
            .gpa = gpa,
            .toks = toks,
            .defines = defines,
            .vars = StringHashMap(VarInfo).empty,
            .structs = StringHashMap(StructLayout).empty,
            .globals = StringHashMap(u32).empty,
            .global_scalars = StringHashMap(Elem).empty,
            .array_elems = StringHashMap(Elem).empty,
            .global_array_wrappers = StringHashMap([]const u8).empty,
            .struct_vars = StringHashMap([]const u8).empty,
            .struct_ptrs = StringHashMap([]const u8).empty,
            .pp_struct_ptrs = StringHashMap(void).empty,
            .pp_load = StringHashMap(void).empty,
            .typedefs = StringHashMap(void).empty,
            .type_aliases = StringHashMap(CType).empty,
            .struct_aliases = StringHashMap([]const u8).empty,
            .bitpack_sizes = StringHashMap(u32).empty,
            .addr_taken = StringHashMap(void).empty,
            .scalar_slots = StringHashMap(u32).empty,
            .recursive_fns = StringHashMap(void).empty,
            .frame_off = StringHashMap(u32).empty,
            .fn_index = StringHashMap(u32).empty,
            .fn_table = .empty,
            .fn_ptr_vars = StringHashMap(void).empty,
            .uses_fn_ptr = false,
            .safe = safe,
        };
    }

    // --- token helpers ---
    // The recursive-descent primitives, used everywhere below: peek/peekAt look
    // without consuming, is/eat test (and eat consumes) the current token's text,
    // and expect consumes the expected text or - to keep limping forward on input
    // we didn't model - just skips one token.
    // --- parser cursor primitives (operate on `toks` at position `p`) ---
    // current()      : the token under the cursor (eof past the end)
    // lookahead(n)   : the token n positions ahead, without moving
    // atText(s)      : does the current token's text equal s?
    // consume(s)     : if atText(s), advance past it and return true; else false
    // expect(s)      : consume(s), but tolerantly skip one token if it's missing
    fn current(self: *Transpiler) Token {
        return if (self.p < self.toks.len) self.toks[self.p] else .{ .kind = .eof, .text = "" };
    }
    fn lookahead(self: *Transpiler, off: usize) Token {
        const idx: usize = self.p + off;
        return if (idx < self.toks.len) self.toks[idx] else .{ .kind = .eof, .text = "" };
    }
    fn atText(self: *Transpiler, text: []const u8) bool {
        return eql(u8, self.current().text, text);
    }
    fn consume(self: *Transpiler, text: []const u8) bool {
        if (self.atText(text)) {
            self.p += 1;
            return true;
        }
        return false;
    }
    fn expect(self: *Transpiler, text: []const u8) void {
        if (!self.consume(text)) {
            // tolerant: skip a token to make progress
            self.p += 1;
        }
    }

    // --- emit helpers ---
    // emit appends raw text and, on the first character of each new output line,
    // logs a (generated-line -> current-C-line) pair - that running log IS the
    // source map (see buildSourceMap). print is the printf-style cousin but writes
    // straight to `out` WITHOUT touching the line counters, so only use it for
    // fragments within a line.
    fn emit(self: *Transpiler, s: []const u8) !void {
        for (s) |ch| {
            // At the first character of each generated line, record which C line
            // it corresponds to (line-granular source map).
            if (self.at_line_start and ch != '\n' and self.cur_src_line != 0) {
                try self.line_map.append(
                    self.gpa,
                    .{ .gen = self.gen_line, .src = self.cur_src_line },
                );
                self.at_line_start = false;
            }
            try self.out.append(self.gpa, ch);
            if (ch == '\n') {
                self.gen_line += 1;
                self.at_line_start = true;
            }
        }
    }
    fn print(
        self: *Transpiler,
        comptime fmt: []const u8,
        args: anytype,
    ) !void {
        const s: []u8 = try allocPrint(self.gpa, fmt, args);
        try self.out.appendSlice(self.gpa, s);
    }

    // Resolve an identifier through the #define renames (mangled -> friendly name),
    // with NULL/nullptr folded to "0" since a null pointer is heap offset 0 here.
    fn applyDefine(self: *Transpiler, name: []const u8) []const u8 {
        if (self.defines.get(name)) |v| {
            return v;
        }
        // NULL / nullptr come from system headers we don't include; a null
        // pointer is heap offset 0 in this model (used by optional pointers
        // `?*T = null` and their `p != NULL` checks).
        if (eql(u8, name, "NULL") or eql(u8, name, "nullptr")) {
            return "0";
        }
        return name;
    }

    // Is the current token the identifier `text`? (Stricter than `is`: requires an
    // ident, so a punctuator can't masquerade as a keyword.)
    fn isKw(self: *Transpiler, text: []const u8) bool {
        const t: Token = self.current();
        return t.kind == .ident and eql(u8, t.text, text);
    }
    // Mint a unique `__L<n>` label for goto-style lowering (see flatten/emitBody).
    fn freshLabel(self: *Transpiler) ![]const u8 {
        const s: []u8 = try allocPrint(self.gpa, "__L{d}", .{self.lbl_counter});
        self.lbl_counter += 1;
        return s;
    }

    // ------------------------------------------------------------------------
    // Top level
    // ------------------------------------------------------------------------
    fn run(self: *Transpiler) !void {
        // record enum constants and typedefs FIRST: struct layouts (computed inside
        // prescanData) size their fields via tyFromSpecifiers, which resolves typedef
        // element types (e.g. a bitpack-struct `bitpack__...` -> u64, or an enum tag
        // `enum__...` -> u8) through type_aliases/bitpack_sizes. If those run after the
        // layouts, a typedef'd element silently defaults to a 32-bit int - so an array
        // of an 8-byte bitpack struct strided by 4 and the elements overlapped.
        try self.prescanEnums();
        try self.prescanTypedefs();
        // pre-pass: assign heap offsets to initialized string-data statics (also
        // computes struct layouts + lays out scalar/aggregate globals)
        try self.prescanData();
        // record recursive functions (to flag non-reentrant local-aggregate scratch), and give every
        // address-taken function its dispatch-table index
        try self.prescanRecursion();
        // now that functions have their indices, write the pointers the data image waits for
        self.applyRelocations();
        // Everything past the initialized image is free scratch space. Scratch for
        // locals/globals is bump-allocated from here at parse time and is NOT added
        // to the emitted image (the ArrayBuffer is zero-initialized, and scratch is
        // always written before read), so the data blob stays minimal.
        self.heap_top = self.data_base + @as(u32, @intCast(self.data.items.len));

        try self.emit(
            \\// Generated by c_to_js.zig. Unreadable on purpose.
            \\"use strict";
            \\// --- linear memory runtime ---
            \\
        );
        // How much memory the program needs is known when its last function is written: its line is put in here then.
        const memory_line_at: usize = self.out.items.len;
        try self.emit(
            \\
            \\const __HEAP8 = new Int8Array(__MEM), __HEAPU8 = new Uint8Array(__MEM);
            \\const __HEAP16 = new Int16Array(__MEM), __HEAPU16 = new Uint16Array(__MEM);
            \\const __HEAP32 = new Int32Array(__MEM), __HEAPU32 = new Uint32Array(__MEM);
            \\const __HEAPF32 = new Float32Array(__MEM), __HEAPF64 = new Float64Array(__MEM);
            \\const __HEAPU64 = new BigUint64Array(__MEM), __HEAP64 = new BigInt64Array(__MEM);
            \\// @wasmMemorySize/@wasmMemoryGrow: pages are 64 KiB. __MEM is resizable where
            \\// the program grows it, and the typed views over it are then
            \\// length-tracking, so they keep working after a resize. grow returns the
            \\// OLD page count (or -1 if it can't extend), matching wasm semantics.
            \\function __wmsize() { return (__MEM.byteLength / 65536) | 0; }
            // lint:off line-length: emitted-JS template - one source line is one output line
            \\function __wmgrow(delta) { const old = (__MEM.byteLength / 65536) | 0; delta = delta | 0; if (delta < 0) return -1; try { __MEM.resize((old + delta) * 65536); } catch (e) { return -1; } return old; }
            \\// Shadow stack for address-taken locals of recursive functions. Grows DOWN
            \\// from the top of the INITIAL memory (grown pages extend above it, as in the
            \\// wasm/LLVM layout); static data grows up from low addresses, to __STACK_END.
            \\let __SP = __MEM.byteLength;
            \\
        );
        if (self.safe) {
            // SAFE_HEAP (opt-in via --safe): every typed-view access is wrapped in
            // __idx(addr,size), the byte-copy / 64-bit helpers range-check, and the
            // program-supplied pointers that reach kernel helpers (call-argument arrays
            // via __ckargs, the js_try_call out-pointer via __cku32) are bounds-checked
            // too, so a miscompiled offset/stride or a wild user pointer faults LOUDLY at
            // the exact address instead of silently reading or clobbering the wrong cell.
            // Release builds reduce __ckargs/__cku32 to inlined no-ops, so the hot paths
            // keep the same shape and cost.
            try self.emit(
                \\// --- SAFE_HEAP (debug): bounds / alignment / null checks on every access ---
                // lint:off line-length: emitted-JS template - one source line is one output line
                \\function __fault(a, sz, why) { throw new RangeError("wz SAFE_HEAP: " + why + " " + sz + "-byte access at address " + a); }
                // lint:off line-length: emitted-JS template - one source line is one output line
                \\function __idx(a, sz) { if ((a | 0) !== a) __fault(a, sz, "non-integer"); if (a <= 0) __fault(a, sz, "null/negative"); if (a + sz > __MEM.byteLength) __fault(a, sz, "out-of-bounds"); if (a & (sz - 1)) __fault(a, sz, "misaligned"); return a; }
                // lint:off line-length: emitted-JS template - one source line is one output line
                \\function __idx64(a) { if ((a | 0) !== a) __fault(a, 8, "non-integer"); if (a <= 0) __fault(a, 8, "null/negative"); if (a + 8 > __MEM.byteLength) __fault(a, 8, "out-of-bounds"); return a; }
                // lint:off line-length: emitted-JS template - one source line is one output line
                \\function __ckrange(a, n, what) { if ((a | 0) !== a || a < 0 || a + n > __MEM.byteLength) __fault(a, n, what); }
                // lint:off line-length: emitted-JS template - one source line is one output line
                \\function __copy(dst, src, n) { __ckrange(dst, n, "copy-dst"); __ckrange(src, n, "copy-src"); __HEAPU8.copyWithin(dst, src, src + n); return dst; }
                // lint:off line-length: emitted-JS template - one source line is one output line
                \\function __copy4(dst, src) { __HEAPU32[__idx(dst, 4) >> 2] = __HEAPU32[__idx(src, 4) >> 2]; return dst; }
                // lint:off line-length: emitted-JS template - one source line is one output line
                \\function __copy8(dst, src) { __ckrange(dst, 8, "copy-dst"); __ckrange(src, 8, "copy-src"); if (dst & 3) __fault(dst, 4, "misaligned"); if (src & 3) __fault(src, 4, "misaligned"); const d = dst >> 2, s = src >> 2, a = __HEAPU32[s], b = __HEAPU32[s + 1]; __HEAPU32[d] = a; __HEAPU32[d + 1] = b; return dst; }
                // lint:off line-length: emitted-JS template - one source line is one output line
                \\function __copy12(dst, src) { __ckrange(dst, 12, "copy-dst"); __ckrange(src, 12, "copy-src"); if (dst & 3) __fault(dst, 4, "misaligned"); if (src & 3) __fault(src, 4, "misaligned"); const d = dst >> 2, s = src >> 2, a = __HEAPU32[s], b = __HEAPU32[s + 1], c = __HEAPU32[s + 2]; __HEAPU32[d] = a; __HEAPU32[d + 1] = b; __HEAPU32[d + 2] = c; return dst; }
                // lint:off line-length: emitted-JS template - one source line is one output line
                \\function __copy16(dst, src) { __ckrange(dst, 16, "copy-dst"); __ckrange(src, 16, "copy-src"); if (dst & 3) __fault(dst, 4, "misaligned"); if (src & 3) __fault(src, 4, "misaligned"); const d = dst >> 2, s = src >> 2, a = __HEAPU32[s], b = __HEAPU32[s + 1], c = __HEAPU32[s + 2], e = __HEAPU32[s + 3]; __HEAPU32[d] = a; __HEAPU32[d + 1] = b; __HEAPU32[d + 2] = c; __HEAPU32[d + 3] = e; return dst; }
                // lint:off line-length: emitted-JS template - one source line is one output line
                \\function memcpy(d, s, n) { __ckrange(d, n, "memcpy-dst"); __ckrange(s, n, "memcpy-src"); __HEAPU8.copyWithin(d, s, s + n); return d; }
                // lint:off line-length: emitted-JS template - one source line is one output line
                \\function memmove(d, s, n) { __ckrange(d, n, "memmove-dst"); __ckrange(s, n, "memmove-src"); __HEAPU8.copyWithin(d, s, s + n); return d; }
                \\function memset(d, v, n) { __ckrange(d, n, "memset"); __HEAPU8.fill(v & 255, d, d + n); return d; }
                \\// program-supplied pointers reaching kernel helpers (arg arrays, out-params)
                // lint:off line-length: emitted-JS template - one source line is one output line
                \\function __ckargs(argp, n) { if (n === 0) return; if ((argp & 3) !== 0) __fault(argp, 4, "call-args misaligned"); __ckrange(argp, n * 4, "call-args"); }
                \\function __cku32(p) { __idx(p, 4); }
                \\
            );
        } else {
            try self.emit(
                \\// copy `n` bytes, or 1..4 aligned words, within the heap (struct-by-value copies); returns dst.
                \\function __copy(dst, src, n) { __HEAPU8.copyWithin(dst, src, src + n); return dst; }
                \\function __copy4(dst, src) { __HEAPU32[dst >> 2] = __HEAPU32[src >> 2]; return dst; }
                // lint:off line-length: emitted-JS template - one source line is one output line
                \\function __copy8(dst, src) { const d = dst >> 2, s = src >> 2, a = __HEAPU32[s], b = __HEAPU32[s + 1]; __HEAPU32[d] = a; __HEAPU32[d + 1] = b; return dst; }
                // lint:off line-length: emitted-JS template - one source line is one output line
                \\function __copy12(dst, src) { const d = dst >> 2, s = src >> 2, a = __HEAPU32[s], b = __HEAPU32[s + 1], c = __HEAPU32[s + 2]; __HEAPU32[d] = a; __HEAPU32[d + 1] = b; __HEAPU32[d + 2] = c; return dst; }
                // lint:off line-length: emitted-JS template - one source line is one output line
                \\function __copy16(dst, src) { const d = dst >> 2, s = src >> 2, a = __HEAPU32[s], b = __HEAPU32[s + 1], c = __HEAPU32[s + 2], e = __HEAPU32[s + 3]; __HEAPU32[d] = a; __HEAPU32[d + 1] = b; __HEAPU32[d + 2] = c; __HEAPU32[d + 3] = e; return dst; }
                \\// libc primitives the C backend sometimes emits (e.g. 64-bit moves).
                \\function memcpy(d, s, n) { __HEAPU8.copyWithin(d, s, s + n); return d; }
                \\function memmove(d, s, n) { __HEAPU8.copyWithin(d, s, s + n); return d; }
                \\function memset(d, v, n) { __HEAPU8.fill(v & 255, d, d + n); return d; }
                \\function __ckargs() {}
                \\function __cku32() {}
                \\
            );
        }
        try self.emit(
            \\// panic / trap: a reached `unreachable`, an @trap(), or the tail of a safety
            \\// panic (integer overflow, bounds, etc.). Throwing halts loudly instead of
            \\// silently falling through (which would wrap and return a wrong value).
            \\function __panic(m) { throw new Error("panic: " + (m || "reached unreachable code")); }
            \\// bit builtins (width-aware): @clz/@ctz/@popCount/@byteSwap/@bitReverse.
            // lint:off line-length: emitted-JS template - one source line is one output line
            \\function __clz(x, n) { if (n <= 32) return Math.clz32(x >>> 0) - (32 - n); var h = Number((x >> 32n) & 0xFFFFFFFFn), l = Number(x & 0xFFFFFFFFn); var c = h !== 0 ? Math.clz32(h) : 32 + Math.clz32(l); return c - (64 - n); }
            // lint:off line-length: emitted-JS template - one source line is one output line
            \\function __ctz(x, n) { if (n <= 32) { if (x === 0) return n; var l = x >>> 0; return 31 - Math.clz32(l & -l); } if (x === 0n) return n; var lo = Number(x & 0xFFFFFFFFn); if (lo !== 0) return 31 - Math.clz32(lo & -lo); var hi = Number((x >> 32n) & 0xFFFFFFFFn); return 32 + (31 - Math.clz32(hi & -hi)); }
            // lint:off line-length: emitted-JS template - one source line is one output line
            \\function __popcnt32(x) { x = x >>> 0; x = x - ((x >>> 1) & 0x55555555); x = (x & 0x33333333) + ((x >>> 2) & 0x33333333); return (((x + (x >>> 4)) & 0x0f0f0f0f) * 0x01010101) >>> 24; }
            // lint:off line-length: emitted-JS template - one source line is one output line
            \\function __popcount(x, n) { return n <= 32 ? __popcnt32(x) : __popcnt32(Number(x & 0xFFFFFFFFn)) + __popcnt32(Number((x >> 32n) & 0xFFFFFFFFn)); }
            // lint:off line-length: emitted-JS template - one source line is one output line
            \\function __byteswap(x, n) { if (n > 32) { var rb = 0n, j = 0; for (; j < n / 8; j++) { rb = (rb << 8n) | (x & 0xFFn); x >>= 8n; } return rb; } var b = n / 8, r = 0, k = 0; for (; k < b; k++) r = r * 256 + (Math.floor(x / Math.pow(256, k)) & 255); return r; }
            // lint:off line-length: emitted-JS template - one source line is one output line
            \\function __bitreverse(x, n) { if (n > 32) { var rb = 0n, j = 0; for (; j < n; j++) { rb = (rb << 1n) | (x & 1n); x >>= 1n; } return rb; } var r = 0, k = 0; for (; k < n; k++) r = r * 2 + (Math.floor(x / Math.pow(2, k)) % 2); return r; }
            \\// 64-bit bitwise via hi/lo 32-bit halves (helper-form ops only; correct within 2^53).
            // lint:off line-length: emitted-JS template - one source line is one output line
            \\function __band64(a, b) { var hi = (Math.floor(a / 4294967296) & Math.floor(b / 4294967296)) >>> 0; var lo = ((a >>> 0) & (b >>> 0)) >>> 0; return hi * 4294967296 + lo; }
            // lint:off line-length: emitted-JS template - one source line is one output line
            \\function __bor64(a, b) { var hi = (Math.floor(a / 4294967296) | Math.floor(b / 4294967296)) >>> 0; var lo = ((a >>> 0) | (b >>> 0)) >>> 0; return hi * 4294967296 + lo; }
            // lint:off line-length: emitted-JS template - one source line is one output line
            \\function __bxor64(a, b) { var hi = (Math.floor(a / 4294967296) ^ Math.floor(b / 4294967296)) >>> 0; var lo = ((a >>> 0) ^ (b >>> 0)) >>> 0; return hi * 4294967296 + lo; }
            \\// 64-bit integer heap load/store: two 32-bit words, little-endian, exact within 2^53.
            \\
        );
        if (self.safe) {
            try self.emit(
                // lint:off line-length: emitted-JS template - one source line is one output line
                \\function __ldu64(a) { __idx64(a); return (a & 7) === 0 ? __HEAPU64[a >> 3] : (BigInt(__HEAPU32[a >> 2] >>> 0) | (BigInt(__HEAPU32[(a >> 2) + 1] >>> 0) << 32n)); }
                // lint:off line-length: emitted-JS template - one source line is one output line
                \\function __ldi64(a) { __idx64(a); return (a & 7) === 0 ? __HEAP64[a >> 3] : BigInt.asIntN(64, BigInt(__HEAPU32[a >> 2] >>> 0) | (BigInt(__HEAPU32[(a >> 2) + 1] >>> 0) << 32n)); }
                // lint:off line-length: emitted-JS template - one source line is one output line
                \\function __st64(a, v) { __idx64(a); if ((a & 7) === 0) { __HEAPU64[a >> 3] = v; } else { var i = a >> 2; __HEAPU32[i] = Number(v & 0xFFFFFFFFn); __HEAPU32[i + 1] = Number((v >> 32n) & 0xFFFFFFFFn); } return v; }
                \\
            );
        } else {
            try self.emit(
                // lint:off line-length: emitted-JS template - one source line is one output line
                \\function __ldu64(a) { return (a & 7) === 0 ? __HEAPU64[a >> 3] : (BigInt(__HEAPU32[a >> 2] >>> 0) | (BigInt(__HEAPU32[(a >> 2) + 1] >>> 0) << 32n)); }
                // lint:off line-length: emitted-JS template - one source line is one output line
                \\function __ldi64(a) { return (a & 7) === 0 ? __HEAP64[a >> 3] : BigInt.asIntN(64, BigInt(__HEAPU32[a >> 2] >>> 0) | (BigInt(__HEAPU32[(a >> 2) + 1] >>> 0) << 32n)); }
                // lint:off line-length: emitted-JS template - one source line is one output line
                \\function __st64(a, v) { if ((a & 7) === 0) { __HEAPU64[a >> 3] = v; } else { var i = a >> 2; __HEAPU32[i] = Number(v & 0xFFFFFFFFn); __HEAPU32[i + 1] = Number((v >> 32n) & 0xFFFFFFFFn); } return v; }
                \\
            );
        }
        try self.emit(
            \\// Integers past 128 bits (zig.h's `_big` helpers): N bits in memory as 32-bit words, low word first.
            // lint:off line-length: emitted-JS template - one source line is one output line
            \\function __ldbig(a, n) { var w = Math.ceil(n / 32), v = 0n, i; for (i = w - 1; i >= 0; i--) v = (v << 32n) | BigInt(__HEAPU32[(a >> 2) + i] >>> 0); return v; }
            // lint:off line-length: emitted-JS template - one source line is one output line
            \\function __stbig(a, v, n) { var w = Math.ceil(n / 32), r = v, i; v = BigInt.asUintN(w * 32, v); for (i = 0; i < w; i++) { __HEAPU32[(a >> 2) + i] = Number(v & 0xFFFFFFFFn); v >>= 32n; } return r; }
            \\function __clzbig(v, n) { v = BigInt.asUintN(n, v); return v === 0n ? n : n - v.toString(2).length; }
            // lint:off line-length: emitted-JS template - one source line is one output line
            \\function __ctzbig(v, n) { v = BigInt.asUintN(n, v); if (v === 0n) return n; var c = 0; while ((v & 1n) === 0n) { v >>= 1n; c++; } return c; }
            \\// saturating-arithmetic clamps (unsigned / signed) to an N-bit range.
            // lint:off line-length: emitted-JS template - one source line is one output line
            \\function __clampu(v, n) { if (typeof v === 'bigint') { var hb = (1n << BigInt(n)) - 1n; return v < 0n ? 0n : (v > hb ? hb : v); } var hi = n >= 53 ? 9007199254740991 : Math.pow(2, n) - 1; return v < 0 ? 0 : (v > hi ? hi : v); }
            // lint:off line-length: emitted-JS template - one source line is one output line
            \\function __clampi(v, n) { if (typeof v === 'bigint') { var hb = (1n << BigInt(n - 1)) - 1n, lb = -(1n << BigInt(n - 1)); return v < lb ? lb : (v > hb ? hb : v); } var hi = Math.pow(2, n - 1) - 1, lo = -Math.pow(2, n - 1); return v < lo ? lo : (v > hi ? hi : v); }
            \\function __fmin(a, b) { return a !== a ? b : (b !== b ? a : Math.min(a, b)); }
            \\function __fmax(a, b) { return a !== a ? b : (b !== b ? a : Math.max(a, b)); }
            \\
        );
        // ---- Base64 and UTF-8 for every scope a program may run in ----
        //
        // Besides the JavaScript language itself, a transpiled program needs three things from the scope it runs in:
        // `atob`, to turn the base64 text of its data section back into bytes; `TextDecoder`, to turn UTF-8 bytes in
        // its memory into JavaScript strings (the names of the properties and methods it reaches); and `TextEncoder`,
        // to write strings back into its memory. A page and a web worker have all three. An audio worklet's scope has
        // none of them: it offers only what the language defines, so that nothing in it can make the audio thread wait.
        // So the prelude carries its own three, each used only where the built-in is missing - `__base64Bytes`,
        // `__utf8Decode` and `__utf8EncodeInto` - and each gives exactly what the built-in gives, for every input. The
        // differential suite checks that at every run (tools/c2js_cases/prelude_fallbacks_test.js), and runs every case
        // as a worklet loads it (tools/c2js_cases/run_as_worklet.js).
        try self.emit(
            // __base64Bytes. Base64 writes bytes as text: every three bytes - 24 bits - as four characters of 6 bits
            // each, from an alphabet of 64: A-Z stand for 0-25, a-z for 26-51, 0-9 for 52-61, '+' for 62 and '/' for
            // 63. Decoding reads the characters four at a time, looks up each one's 6-bit value, joins the four into 24
            // bits, and cuts those into three bytes:
            //
            //     characters      T       W       F       u              ("TWFu" is the base64 of "Man")
            //     6-bit values    19      22      5       46
            //     24 bits         010011  010110  000101  101110
            //     3 bytes         01001101  01100001  01101110   =   77 'M', 97 'a', 110 'n'
            //
            // When the bytes were not a multiple of three, the text ends in '=' padding: "==" when the last group held
            // one byte, "=" when it held two. The padding characters stand for nothing, and the bytes they would make
            // are not kept - the decoded length leaves them out.
            \\// The bytes a base64 text encodes: atob's where the scope has it, a lookup table's otherwise.
            \\function __base64Bytes(base64Text) {
            \\  if (typeof atob === "function") {
            \\    var binaryText = atob(base64Text);
            \\    return Uint8Array.from(binaryText, function (character) { return character.charCodeAt(0); });
            \\  }
            \\  var base64Alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
            \\  var sixBitValueOfCharacterCode = new Uint8Array(128);
            \\  for (var alphabetIndex = 0; alphabetIndex < 64; alphabetIndex++) {
            \\    var characterCode = base64Alphabet.charCodeAt(alphabetIndex);
            \\    sixBitValueOfCharacterCode[characterCode] = alphabetIndex;
            \\  }
            \\  var paddingCharacterCount = base64Text.endsWith("==") ? 2 : (base64Text.endsWith("=") ? 1 : 0);
            \\  var groupCount = base64Text.length / 4;
            \\  var decodedByteCount = groupCount * 3 - paddingCharacterCount;
            \\  var decodedBytes = new Uint8Array(decodedByteCount);
            \\  var nextByteIndex = 0;
            \\  for (var groupStart = 0; groupStart < base64Text.length; groupStart += 4) {
            \\    var firstSixBits = sixBitValueOfCharacterCode[base64Text.charCodeAt(groupStart)];
            \\    var secondSixBits = sixBitValueOfCharacterCode[base64Text.charCodeAt(groupStart + 1)];
            \\    var thirdSixBits = sixBitValueOfCharacterCode[base64Text.charCodeAt(groupStart + 2)];
            \\    var fourthSixBits = sixBitValueOfCharacterCode[base64Text.charCodeAt(groupStart + 3)];
            \\    var twentyFourBits = (firstSixBits << 18) | (secondSixBits << 12) | (thirdSixBits << 6) |
            \\      fourthSixBits;
            \\    var firstByte = (twentyFourBits >> 16) & 255;
            \\    var secondByte = (twentyFourBits >> 8) & 255;
            \\    var thirdByte = twentyFourBits & 255;
            \\    if (nextByteIndex < decodedByteCount) { decodedBytes[nextByteIndex] = firstByte; nextByteIndex++; }
            \\    if (nextByteIndex < decodedByteCount) { decodedBytes[nextByteIndex] = secondByte; nextByteIndex++; }
            \\    if (nextByteIndex < decodedByteCount) { decodedBytes[nextByteIndex] = thirdByte; nextByteIndex++; }
            \\  }
            \\  return decodedBytes;
            \\}
            // __utf8Decode. A character is a number, its code point, from U+0000 to U+10FFFF. UTF-8 writes each code
            // point as 1 to 4 bytes. The first byte - the lead - says how many follow; each following byte - a
            // continuation - starts with the bits 10 and carries 6 more bits of the code point:
            //
            //     lead byte   bytes  code points          bits of the code point
            //     0xxxxxxx    1      U+0000 - U+007F      7
            //     110xxxxx    2      U+0080 - U+07FF      5 + 6
            //     1110xxxx    3      U+0800 - U+FFFF      4 + 6 + 6
            //     11110xxx    4      U+10000 - U+10FFFF   3 + 6 + 6 + 6
            //
            //     e-acute  U+00E9   = 00011 101001                 ->  11000011 10101001                    C3 A9
            //     euro     U+20AC   = 0010 000010 101100           ->  11100010 10000010 10101100           E2 82 AC
            //     a smile  U+1F600  = 000 011111 011000 000000     ->  11110000 10011111 10011000 10000000  F0 9F 98 80
            //
            // A JavaScript string is not UTF-8 but UTF-16: each code point below U+10000 is one 16-bit unit, and each
            // one above is two, a surrogate pair. Take the code point's offset past U+10000 (20 bits); the first unit,
            // the high surrogate, is 0xD800 plus its top 10 bits; the second, the low surrogate, is 0xDC00 plus its
            // bottom 10 bits:
            //
            //     U+1F600 - U+10000 = 0xF600 = 0000111101 1000000000   ->  0xD800 + 0x3D, 0xDC00 + 0x200  =  D83D DE00
            //
            // Some byte sequences are not UTF-8 at all: a continuation where a lead was expected, a sequence cut short,
            // a code point written with more bytes than it needs (an overlong form, which could smuggle a '/' past a
            // check), a surrogate's value (surrogates exist only in UTF-16), a value past U+10FFFF. The Encoding
            // Standard - whose algorithm TextDecoder follows - says exactly what to make of each: the broken piece
            // becomes one U+FFFD, the replacement character, and the byte that broke a sequence is read again as a
            // fresh start. It narrows the range allowed for the first continuation byte after four lead bytes, which
            // shuts out the overlong forms (after E0 and F0), the surrogates (after ED) and the values past U+10FFFF
            // (after F4) in one comparison. A byte order mark (EF BB BF) at the very start is dropped, as TextDecoder
            // drops it.
            \\// UTF-8 bytes to a string, by the Encoding Standard's UTF-8 decoder, where the scope has no TextDecoder.
            \\function __utf8Decode(utf8Bytes) {
            \\  var decodedText = "";
            \\  var pendingUtf16Units = [];
            \\  function appendCodePoint(codePoint) {
            \\    if (codePoint >= 0x10000) {
            \\      var offsetPastBasicPlane = codePoint - 0x10000;
            \\      var highSurrogate = 0xd800 + (offsetPastBasicPlane >> 10);
            \\      var lowSurrogate = 0xdc00 + (offsetPastBasicPlane & 0x3ff);
            \\      pendingUtf16Units.push(highSurrogate, lowSurrogate);
            \\    } else {
            \\      pendingUtf16Units.push(codePoint);
            \\    }
            \\    // Made into text a few thousand units at a time: one call for each unit would be slow, and a single
            \\    // call for all of them could pass the number of arguments a call may take.
            \\    if (pendingUtf16Units.length >= 4096) {
            \\      decodedText += String.fromCharCode.apply(null, pendingUtf16Units);
            \\      pendingUtf16Units.length = 0;
            \\    }
            \\  }
            \\  var byteCount = utf8Bytes.length;
            \\  var startsWithByteOrderMark = byteCount >= 3 && utf8Bytes[0] === 0xef && utf8Bytes[1] === 0xbb &&
            \\    utf8Bytes[2] === 0xbf;
            \\  var byteIndex = startsWithByteOrderMark ? 3 : 0;
            \\  var codePointSoFar = 0;
            \\  var continuationBytesNeeded = 0;
            \\  var continuationBytesSeen = 0;
            \\  var lowestAllowedContinuationByte = 0x80;
            \\  var highestAllowedContinuationByte = 0xbf;
            \\  while (byteIndex < byteCount) {
            \\    var currentByte = utf8Bytes[byteIndex];
            \\    if (continuationBytesNeeded === 0) {
            \\      // A lead byte: a whole character, or the start of one.
            \\      byteIndex++;
            \\      if (currentByte <= 0x7f) {
            \\        appendCodePoint(currentByte);
            \\      } else if (currentByte >= 0xc2 && currentByte <= 0xdf) {
            \\        continuationBytesNeeded = 1;
            \\        codePointSoFar = currentByte & 0x1f;
            \\      } else if (currentByte >= 0xe0 && currentByte <= 0xef) {
            \\        if (currentByte === 0xe0) { lowestAllowedContinuationByte = 0xa0; }
            \\        if (currentByte === 0xed) { highestAllowedContinuationByte = 0x9f; }
            \\        continuationBytesNeeded = 2;
            \\        codePointSoFar = currentByte & 0x0f;
            \\      } else if (currentByte >= 0xf0 && currentByte <= 0xf4) {
            \\        if (currentByte === 0xf0) { lowestAllowedContinuationByte = 0x90; }
            \\        if (currentByte === 0xf4) { highestAllowedContinuationByte = 0x8f; }
            \\        continuationBytesNeeded = 3;
            \\        codePointSoFar = currentByte & 0x07;
            \\      } else {
            \\        appendCodePoint(0xfffd);
            \\      }
            \\      continue;
            \\    }
            \\    var isAllowedContinuationByte = currentByte >= lowestAllowedContinuationByte &&
            \\      currentByte <= highestAllowedContinuationByte;
            \\    if (!isAllowedContinuationByte) {
            \\      // The sequence is broken: one U+FFFD for it, and this byte read again as the start of something
            \\      // new.
            \\      codePointSoFar = 0;
            \\      continuationBytesNeeded = 0;
            \\      continuationBytesSeen = 0;
            \\      lowestAllowedContinuationByte = 0x80;
            \\      highestAllowedContinuationByte = 0xbf;
            \\      appendCodePoint(0xfffd);
            \\      continue;
            \\    }
            \\    byteIndex++;
            \\    lowestAllowedContinuationByte = 0x80;
            \\    highestAllowedContinuationByte = 0xbf;
            \\    var sixMoreBits = currentByte & 0x3f;
            \\    codePointSoFar = (codePointSoFar << 6) | sixMoreBits;
            \\    continuationBytesSeen++;
            \\    if (continuationBytesSeen === continuationBytesNeeded) {
            \\      appendCodePoint(codePointSoFar);
            \\      codePointSoFar = 0;
            \\      continuationBytesNeeded = 0;
            \\      continuationBytesSeen = 0;
            \\    }
            \\  }
            \\  // Cut short at the very end: one U+FFFD for the unfinished sequence.
            \\  if (continuationBytesNeeded !== 0) { appendCodePoint(0xfffd); }
            \\  return decodedText + String.fromCharCode.apply(null, pendingUtf16Units);
            \\}
            // __utf8EncodeInto. The other way: a string's UTF-16 units into UTF-8 bytes, into a destination of fixed
            // size, as TextEncoder.encodeInto writes them. A surrogate pair is joined back into its code point first; a
            // surrogate alone - half of a pair, which no character is - is written as U+FFFD. Only whole characters are
            // written: when the next one's bytes do not fit, the writing stops before it. It says how many UTF-16 units
            // it read and how many bytes it wrote; the kernel's `js_string_into` uses the bytes written.
            \\// A string's UTF-8 into `destination`, as TextEncoder.encodeInto writes it, where the scope has no
            \\// TextEncoder.
            \\function __utf8EncodeInto(text, destination) {
            \\  var utf16UnitsRead = 0;
            \\  var bytesWritten = 0;
            \\  var utf16UnitCount = text.length;
            \\  var destinationCapacity = destination.length;
            \\  while (utf16UnitsRead < utf16UnitCount) {
            \\    var codePoint = text.charCodeAt(utf16UnitsRead);
            \\    var utf16UnitsOfThisCodePoint = 1;
            \\    var isHighSurrogate = codePoint >= 0xd800 && codePoint < 0xdc00;
            \\    var hasNextUnit = utf16UnitsRead + 1 < utf16UnitCount;
            \\    if (isHighSurrogate && hasNextUnit) {
            \\      var nextUnit = text.charCodeAt(utf16UnitsRead + 1);
            \\      var isLowSurrogate = nextUnit >= 0xdc00 && nextUnit < 0xe000;
            \\      if (isLowSurrogate) {
            \\        var highTenBits = codePoint - 0xd800;
            \\        var lowTenBits = nextUnit - 0xdc00;
            \\        codePoint = 0x10000 + (highTenBits << 10) + lowTenBits;
            \\        utf16UnitsOfThisCodePoint = 2;
            \\      }
            \\    }
            \\    var isLoneSurrogate = codePoint >= 0xd800 && codePoint < 0xe000;
            \\    if (isLoneSurrogate) { codePoint = 0xfffd; }
            \\    var utf8ByteCount = codePoint < 0x80 ? 1 : (codePoint < 0x800 ? 2 : (codePoint < 0x10000 ? 3 : 4));
            \\    var fitsInDestination = bytesWritten + utf8ByteCount <= destinationCapacity;
            \\    if (!fitsInDestination) { break; }
            \\    if (utf8ByteCount === 1) {
            \\      destination[bytesWritten] = codePoint;
            \\    } else if (utf8ByteCount === 2) {
            \\      destination[bytesWritten] = 0xc0 | (codePoint >> 6);
            \\      destination[bytesWritten + 1] = 0x80 | (codePoint & 0x3f);
            \\    } else if (utf8ByteCount === 3) {
            \\      destination[bytesWritten] = 0xe0 | (codePoint >> 12);
            \\      destination[bytesWritten + 1] = 0x80 | ((codePoint >> 6) & 0x3f);
            \\      destination[bytesWritten + 2] = 0x80 | (codePoint & 0x3f);
            \\    } else {
            \\      destination[bytesWritten] = 0xf0 | (codePoint >> 18);
            \\      destination[bytesWritten + 1] = 0x80 | ((codePoint >> 12) & 0x3f);
            \\      destination[bytesWritten + 2] = 0x80 | ((codePoint >> 6) & 0x3f);
            \\      destination[bytesWritten + 3] = 0x80 | (codePoint & 0x3f);
            \\    }
            \\    bytesWritten += utf8ByteCount;
            \\    utf16UnitsRead += utf16UnitsOfThisCodePoint;
            \\  }
            \\  return { read: utf16UnitsRead, written: bytesWritten };
            \\}
            \\// The prelude's fallbacks end here.
            \\
        );
        // emit the data section as one base64 blob splat into the heap
        if (self.data.items.len > 0) {
            const b64: []u8 = try base64Encode(self.gpa, self.data.items);
            try self.print(
                "__HEAPU8.set(__base64Bytes(\"{s}\"), {d});\n",
                .{ b64, self.data_base },
            );
        }
        // --- JS interop kernel (the only hand-written JS; lives here, never edited) ---
        try self.emit(
            \\// The UTF-8 decoder and encoder: the built-ins where the scope has them, the fallbacks above otherwise.
            \\const __utf8Decoder = typeof TextDecoder === "function" ? new TextDecoder("utf-8") :
            \\  { decode: __utf8Decode };
            \\const __utf8Encoder = typeof TextEncoder === "function" ? new TextEncoder() :
            \\  { encodeInto: __utf8EncodeInto };
            \\const __nc = new Map(); // memo: comptime method/property name addr -> decoded string
            \\const __H = [null, (typeof globalThis !== "undefined" ? globalThis : this)];
            \\let __Hf = [];
            // The pinned handles: slots a scope's reset leaves in place (`js_pin`). A handle the page keeps for its
            // life but first makes inside a frame - the canvas's context, made the first time a frame draws - is pinned
            // where it is stored, so that the frame's reset, which reclaims everything the frame made, passes over it.
            \\const __pinnedHandles = new Set();
            //
            // The scopes open now, innermost last: for each, the table's length when it opened - its mark - and the
            // free slots below its mark that it took for handles of its own (`__href`). Its reset pops what lies above
            // the mark and frees those slots, so a scope fills the table's free slots before it lengthens the table.
            // Without that, a handle pinned in a frame after others the frame made - a cache filled the first time a
            // frame needs it - would hold the table at its length for good, the slots below it free and never taken
            // again, and each such pin would lengthen the table by a frame's handles.
            \\const __scopeStack = [];
            //
            // What a freed slot holds while debugging is off: one marker shared by all freed slots - not `undefined`,
            // which is a value a live handle may hold (a call that returns nothing) and must still be freeable. Reading
            // a property of it, or calling it, throws: a handle used after it was freed says so at once, until its slot
            // is given to a new handle.
            \\const __freedSlotMarker = new Proxy(function () {}, {
            \\  get: function () { throw new Error('zimr: a handle used after it was freed'); },
            \\  apply: function () { throw new Error('zimr: a handle called after it was freed'); },
            \\});
            //
            // Debugging handles (`js_set_handle_debugging`), off by default. While it is on, each new handle keeps an
            // `Error` made where the handle was made: the engine captures the stack as the error is made, cheaply, and
            // formats it only when it is read - when a stale handle is used, or a census taken - so a page pays a few
            // microseconds per handle, not the tens a formatted stack would cost. And each freed slot gets a tombstone
            // of its own instead of the shared marker, which remembers the handle and where it was made and freed; the
            // set of tombstones tells them from live values (`__isFreedSlot`), and lets them go with their slots.
            \\let __isDebuggingHandles = false;
            \\const __errorWhereHandleWasMade = [];
            \\const __tombstones = new WeakSet();
            //
            // Where a handle was made, read from the stack captured then: the first three functions of the program on
            // it, nearest first, joined by " < " - "bridge_ZimrWgpu_onCanvasResize < ResizeObserver.<anonymous>". A
            // stack line reads "at name (file:line:column)", the name qualified by its receiver where it was called as
            // a method - "Object.__href [as handleOf]". The location in parentheses is cut off. The runtime's own
            // frames are skipped, told by the function's own name - the part after the last dot, without an alias in
            // brackets - starting with "__" or "js_"; so are the arguments' `map` and the promise machinery. Formatted
            // once, the first time it is asked for, and kept on the error: a census asks for the same handles' sites
            // again ten seconds later.
            \\function __describeWhereMade(capturedError) {
            \\  if (capturedError.__describedSite !== undefined) {
            \\    return capturedError.__describedSite;
            \\  }
            \\  const stackLines = String(capturedError.stack).split('\n');
            \\  const programFunctionNames = [];
            \\  for (const stackLine of stackLines) {
            \\    const trimmedLine = stackLine.trim();
            \\    if (!trimmedLine.startsWith('at ')) {
            \\      continue;
            \\    }
            \\    const frameText = trimmedLine.slice('at '.length);
            \\    const functionName = frameText.replace(/ \(.*\)$/, '');
            \\    const ownName = functionName.replace(/ \[as [^\]]*\]$/, '').split('.').pop();
            \\    const isRuntimeFunction = ownName.startsWith('__') || ownName.startsWith('js_');
            \\    const isArgumentsMap = functionName === 'Array.map';
            \\    const isPromiseMachinery = functionName.startsWith('new Promise');
            \\    if (!isRuntimeFunction && !isArgumentsMap && !isPromiseMachinery) {
            \\      programFunctionNames.push(functionName);
            \\    }
            \\    if (programFunctionNames.length === 3) {
            \\      break;
            \\    }
            \\  }
            \\  const describedSite = programFunctionNames.length > 0 ? programFunctionNames.join(' < ') : '?';
            \\  capturedError.__describedSite = describedSite;
            \\  return describedSite;
            \\}
            //
            // A new handle for `value`: a freed slot if there is one, else a new slot at the table's end. A freed slot
            // below the innermost scope's mark is noted on the scope, whose reset frees it. While debugging, the place
            // the handle was made in is captured with it.
            \\function __href(value) {
            \\  const reusesFreeSlot = __Hf.length > 0;
            \\  const handle = reusesFreeSlot ? __Hf.pop() : __H.length;
            \\  __H[handle] = value;
            \\  if (reusesFreeSlot && __scopeStack.length > 0) {
            \\    const innermostScope = __scopeStack[__scopeStack.length - 1];
            \\    if (handle < innermostScope.mark) {
            \\      innermostScope.slotsTakenBelowMark.push(handle);
            \\    }
            \\  }
            \\  if (__isDebuggingHandles) {
            \\    __errorWhereHandleWasMade[handle] = new Error();
            \\  }
            \\  return handle;
            \\}
            //
            // Whether a slot's value says the slot is free: the shared marker, or one of the debugging tombstones.
            // Compared by identity and set membership only, so that the marker's throwing traps are never touched.
            \\function __isFreedSlot(slotValue) {
            \\  const isSharedMarker = slotValue === __freedSlotMarker;
            \\  const isTombstone = typeof slotValue === 'function' && __tombstones.has(slotValue);
            \\  return isSharedMarker || isTombstone;
            \\}
            //
            // What the slot of `handle` holds once freed: the shared marker; or, while debugging, a tombstone made now,
            // which throws naming the handle, where it was made and where it was freed - "zimr: handle 56 used after it
            // was freed - made at sendNotices < processBlock; freed at sendNotices < processBlock". The freeing place
            // is captured here, and both are formatted only if the tombstone is ever touched.
            \\function __markerForFreedSlot(handle) {
            \\  if (!__isDebuggingHandles) {
            \\    return __freedSlotMarker;
            \\  }
            \\  const errorWhereMade = __errorWhereHandleWasMade[handle];
            \\  const errorWhereFreed = new Error();
            \\  const reportStaleUse = function () {
            \\    const madeAt = errorWhereMade ? __describeWhereMade(errorWhereMade) : '?';
            \\    const freedAt = __describeWhereMade(errorWhereFreed);
            \\    const staleUseMessage = 'zimr: handle ' + handle + ' used after it was freed - made at ' + madeAt +
            \\      '; freed at ' + freedAt;
            \\    throw new Error(staleUseMessage);
            \\  };
            \\  const tombstone = new Proxy(function () {}, { get: reportStaleUse, apply: reportStaleUse });
            \\  __tombstones.add(tombstone);
            \\  return tombstone;
            \\}
            //
            // Turns the debugging of handles on (1) or off (0), in this realm only: a page and its audio worklet each
            // have their own runtime, and the page tells the worklet by a message. Handles made before it was turned on
            // have no place recorded; a census counts them apart.
            \\function js_set_handle_debugging(isOn) {
            \\  __isDebuggingHandles = isOn !== 0;
            \\}
            //
            // Hands an exception that is escaping a callback to the realm's hook, `__zimrOnCallbackError`, if the
            // program set one - before it goes on: where the browser reports only an error's message, as for an audio
            // worklet, the program can send its stack. An error is handed over once: a callback called from inside
            // another rethrows it through both wrappers, so it is marked as it passes. A thrown value that is not an
            // object - `throw null`, a string - cannot be marked, and reading a mark on `null` would itself throw,
            // replacing the error being reported: such a value is handed over unmarked. Whatever the hook throws is
            // dropped, so that the original error still goes on.
            \\function __handOverCallbackError(thrownValue) {
            \\  const callbackErrorHook = globalThis.__zimrOnCallbackError;
            \\  if (typeof callbackErrorHook !== 'function') {
            \\    return;
            \\  }
            \\  const isMarkable = thrownValue !== null &&
            \\    (typeof thrownValue === 'object' || typeof thrownValue === 'function');
            \\  if (isMarkable && thrownValue.__zimrReported) {
            \\    return;
            \\  }
            \\  try {
            \\    if (isMarkable) {
            \\      thrownValue.__zimrReported = true;
            \\    }
            \\    callbackErrorHook(thrownValue);
            \\  } catch (hookError) {
            \\    void hookError;
            \\  }
            \\}
            //
            // The live handles counted by where they were made, as text: one line per place, the most first, at most
            // `limit` lines - "124 x Promise.resolve.then..." - then a line counting the handles made before debugging
            // began, whose place is unknown. A leak shows as the code that made it, its count rising from one census to
            // the next. The slots 0 and 1 hold `null` and the global object, and are not counted.
            \\function js_handle_census(limit) {
            \\  const countBySite = new Map();
            \\  let countMadeBeforeDebugging = 0;
            \\  for (let handle = 2; handle < __H.length; handle++) {
            \\    if (__isFreedSlot(__H[handle])) {
            \\      continue;
            \\    }
            \\    const errorWhereMade = __errorWhereHandleWasMade[handle];
            \\    if (errorWhereMade === undefined) {
            \\      countMadeBeforeDebugging += 1;
            \\      continue;
            \\    }
            \\    const site = __describeWhereMade(errorWhereMade);
            \\    const countSoFar = countBySite.get(site) || 0;
            \\    countBySite.set(site, countSoFar + 1);
            \\  }
            \\  const sitesMostFirst = Array.from(countBySite.entries()).sort(function (first, second) {
            \\    return second[1] - first[1];
            \\  });
            \\  const reportedSites = sitesMostFirst.slice(0, limit);
            \\  const censusLines = reportedSites.map(function (siteAndCount) {
            \\    return siteAndCount[1] + ' x ' + siteAndCount[0];
            \\  });
            \\  if (countMadeBeforeDebugging > 0) {
            \\    censusLines.push(countMadeBeforeDebugging + ' made before debugging began');
            \\  }
            \\  return __href(censusLines.join('\n'));
            \\}
            \\const __SCR = new Uint8Array(65536);
            // lint:off line-length: emitted-JS template - one source line is one output line
            \\function __cp(p, l) { if (l > 65536) return __HEAPU8.slice(p, p + l); __SCR.set(__HEAPU8.subarray(p, p + l)); return __SCR.subarray(0, l); }
            // lint:off line-length: emitted-JS template - one source line is one output line
            \\function __jstr(p, l) { let s = __nc.get(p); if (s === undefined) { s = __utf8Decoder.decode(l < 256 ? __HEAPU8.slice(p, p + l) : __cp(p, l)); __nc.set(p, s); } return s; }
            \\function js_global() { return 1; }
            \\function js_get(o, p, l) { return __href(__H[o][__jstr(p, l)]); }
            \\function js_get_num(o, p, l) { return +__H[o][__jstr(p, l)]; }
            \\function js_get_index(o, i) { return __href(__H[o][i]); }
            \\function js_set(o, p, l, v) { __H[o][__jstr(p, l)] = __H[v]; }
            \\function js_set_num(o, p, l, x) { __H[o][__jstr(p, l)] = x; }
            \\function js_call0(o, p, l) { const f = __H[o][__jstr(p, l)]; return __href(f.call(__H[o])); }
            \\function js_call1(o, p, l, a) { const f = __H[o][__jstr(p, l)]; return __href(f.call(__H[o], __H[a])); }
            \\function js_call0v(o,p,l){__H[o][__jstr(p,l)].call(__H[o]);}
            \\function js_call1v(o,p,l,a){__H[o][__jstr(p,l)].call(__H[o],__H[a]);}
            \\function js_call2v(o,p,l,a,b){__H[o][__jstr(p,l)].call(__H[o],__H[a],__H[b]);}
            \\function js_call3v(o,p,l,a,b,c){__H[o][__jstr(p,l)].call(__H[o],__H[a],__H[b],__H[c]);}
            \\function js_call4v(o,p,l,a,b,c,d){__H[o][__jstr(p,l)].call(__H[o],__H[a],__H[b],__H[c],__H[d]);}
            \\function js_call5v(o,p,l,a,b,c,d,e){__H[o][__jstr(p,l)].call(__H[o],__H[a],__H[b],__H[c],__H[d],__H[e]);}
            // lint:off line-length: emitted-JS template - one source line is one output line
            \\function js_read_into(dst,srcMem,srcOff,len){new Uint8Array(__MEM,dst,len).set(new Uint8Array(__H[srcMem].buffer,srcOff,len));}
            // lint:off line-length: emitted-JS template - one source line is one output line
            \\function js_write_buffer(q,b,off,mem,ptr,len){__H[q].writeBuffer(__H[b],off,__H[mem].buffer,ptr,len);}
            \\function js_call_nhv(o,p,l,a,b){__H[o][__jstr(p,l)].call(__H[o],a,__H[b]);}
            \\function js_call_hnv(o,p,l,a,b){__H[o][__jstr(p,l)].call(__H[o],__H[a],b);}
            \\function js_call_nhnv(o,p,l,a,b,c){__H[o][__jstr(p,l)].call(__H[o],a,__H[b],c);}
            \\function js_call_hhnv(o,p,l,a,b,c){__H[o][__jstr(p,l)].call(__H[o],__H[a],__H[b],c);}
            \\function js_calln1(o,p,l,a){return __href(__H[o][__jstr(p,l)].call(__H[o],a));}
            \\function js_calln2(o,p,l,a,b){return __href(__H[o][__jstr(p,l)].call(__H[o],a,b));}
            \\function js_calln3(o,p,l,a,b,c){return __href(__H[o][__jstr(p,l)].call(__H[o],a,b,c));}
            \\function js_calln4(o,p,l,a,b,c,d){return __href(__H[o][__jstr(p,l)].call(__H[o],a,b,c,d));}
            \\function js_calln5(o,p,l,a,b,c,d,e){return __href(__H[o][__jstr(p,l)].call(__H[o],a,b,c,d,e));}
            \\function js_calln6(o,p,l,a,b,c,d,e,g){return __href(__H[o][__jstr(p,l)].call(__H[o],a,b,c,d,e,g));}
            \\function js_calln1v(o,p,l,a){__H[o][__jstr(p,l)].call(__H[o],a);}
            \\function js_calln2v(o,p,l,a,b){__H[o][__jstr(p,l)].call(__H[o],a,b);}
            \\function js_calln3v(o,p,l,a,b,c){__H[o][__jstr(p,l)].call(__H[o],a,b,c);}
            \\function js_calln4v(o,p,l,a,b,c,d){__H[o][__jstr(p,l)].call(__H[o],a,b,c,d);}
            \\function js_calln5v(o,p,l,a,b,c,d,e){__H[o][__jstr(p,l)].call(__H[o],a,b,c,d,e);}
            \\function js_calln6v(o,p,l,a,b,c,d,e,g){__H[o][__jstr(p,l)].call(__H[o],a,b,c,d,e,g);}
            // lint:off line-length: emitted-JS template - one source line is one output line
            \\function js_call2(o, p, l, a, b) { const f = __H[o][__jstr(p, l)]; return __href(f.call(__H[o], __H[a], __H[b])); }
            \\function js_new0(c) { return __href(new (__H[c])()); }
            \\function js_str(p, l) {
            \\  return __href(__utf8Decoder.decode(l < 256 ? __HEAPU8.slice(p, p + l) : __cp(p, l)));
            \\}
            \\function js_num(x) { return __href(x); }
            \\function js_to_num(v) { return +__H[v]; }
            \\function js_is_null(v) { return (__H[v] == null) ? 1 : 0; }
            // Frees `handle`: its slot gets the freed marker (or a tombstone) and joins the free list, and it is
            // unpinned. The slots 0 and 1 - `null` and the global object - are never freed, nor is a slot already free:
            // a second free of a handle would otherwise put its slot on the free list twice, and two later handles
            // would share it.
            \\function js_free(handle) {
            \\  if (handle <= 1 || __isFreedSlot(__H[handle])) {
            \\    return;
            \\  }
            \\  __pinnedHandles.delete(handle);
            \\  __H[handle] = __markerForFreedSlot(handle);
            \\  __Hf.push(handle);
            \\}
            //
            // Pins `handle`: every scope's reset leaves it in place, until it is freed.
            \\function js_pin(handle) {
            \\  if (handle > 1) {
            \\    __pinnedHandles.add(handle);
            \\  }
            \\}
            //
            // Opens a scope: returns the table's length - the scope's mark. What the scope makes above the mark, its
            // reset pops; the free slots below the mark it takes, `__href` notes on it, and its reset frees.
            \\function js_mark() {
            \\  const mark = __H.length;
            \\  __scopeStack.push({ mark: mark, slotsTakenBelowMark: [] });
            \\  return mark;
            \\}
            //
            // The table's length, for diagnostics - without opening a scope, as `js_mark` would.
            \\function js_table_length() {
            \\  return __H.length;
            \\}
            //
            // The live handles: the table's slots less the free ones - what a leak raises, where the length also
            // counts the free slots below a pinned handle.
            \\function js_live_handle_count() {
            \\  return __H.length - __Hf.length;
            \\}
            //
            // Frees a slot a closing scope made, unless it is pinned or free already: marked free and put on the free
            // list.
            \\function __freeScopeSlot(handle) {
            \\  if (__pinnedHandles.has(handle) || __isFreedSlot(__H[handle])) {
            \\    return;
            \\  }
            \\  __H[handle] = __markerForFreedSlot(handle);
            \\  __Hf.push(handle);
            \\}
            //
            // Closes the scope opened at `mark`, releasing every handle made since. First the free slots below its mark
            // that the scope took are freed again - and those of any scope opened inside it and never reset, its
            // function left by an exception, which is closed with it; a record whose mark is lower belongs to an outer
            // scope and is left in place. Then, with nothing pinned, the table is popped back to the mark; with pins,
            // the slots above the highest pin are popped, and the scope's slots below it, unpinned, are freed one by
            // one. Last, the free slots the popping removed leave the free list.
            \\function js_reset(mark) {
            \\  while (__scopeStack.length > 0 && __scopeStack[__scopeStack.length - 1].mark >= mark) {
            \\    const scope = __scopeStack.pop();
            \\    for (const handle of scope.slotsTakenBelowMark) {
            \\      __freeScopeSlot(handle);
            \\    }
            \\    if (scope.mark === mark) {
            \\      break;
            \\    }
            \\  }
            \\  if (__pinnedHandles.size === 0) {
            \\    while (__H.length > mark) {
            \\      __H.pop();
            \\    }
            \\  } else {
            \\    while (__H.length > mark && !__pinnedHandles.has(__H.length - 1)) {
            \\      __H.pop();
            \\    }
            \\    for (let handle = __H.length - 1; handle >= mark; handle--) {
            \\      __freeScopeSlot(handle);
            \\    }
            \\  }
            \\  const tableLength = __H.length;
            \\  __Hf = __Hf.filter(function (handle) {
            \\    return handle < tableLength;
            \\  });
            \\}
            // A JavaScript function that calls the program's function `functionIndex` with handles for its arguments,
            // freed when it returns. An exception escaping it is handed to the realm's hook before it goes on
            // (`__handOverCallbackError`).
            \\function js_func(functionIndex) {
            \\  return __href(function (...callArguments) {
            \\    const argumentHandles = callArguments.map(__href);
            \\    let result;
            \\    try {
            \\      result = __FTABLE[functionIndex](...argumentHandles);
            \\    } catch (thrownValue) {
            \\      __handOverCallbackError(thrownValue);
            \\      throw thrownValue;
            \\    }
            \\    for (const argumentHandle of argumentHandles) {
            \\      js_free(argumentHandle);
            \\    }
            \\    return result;
            \\  });
            \\}
            //
            // The same, passing `context` first: one program function serving several callbacks, each its own context.
            \\function js_func_ctx(functionIndex, context) {
            \\  return __href(function (...callArguments) {
            \\    const argumentHandles = callArguments.map(__href);
            \\    let result;
            \\    try {
            \\      result = __FTABLE[functionIndex](context, ...argumentHandles);
            \\    } catch (thrownValue) {
            \\      __handOverCallbackError(thrownValue);
            \\      throw thrownValue;
            \\    }
            \\    for (const argumentHandle of argumentHandles) {
            \\      js_free(argumentHandle);
            \\    }
            \\    return result;
            \\  });
            \\}
            //
            // The same for exactly three arguments, without the rest parameter's array: an audio worklet's `process`,
            // called some 375 times a second, builds no array on the way.
            \\function js_func3(functionIndex) {
            \\  return __href(function (first, second, third) {
            \\    const firstHandle = __href(first);
            \\    const secondHandle = __href(second);
            \\    const thirdHandle = __href(third);
            \\    let result;
            \\    try {
            \\      result = __FTABLE[functionIndex](firstHandle, secondHandle, thirdHandle);
            \\    } catch (thrownValue) {
            \\      __handOverCallbackError(thrownValue);
            \\      throw thrownValue;
            \\    }
            \\    js_free(firstHandle);
            \\    js_free(secondHandle);
            \\    js_free(thirdHandle);
            \\    return result;
            \\  });
            \\}
            \\function js_obj() { return __href({}); }
            \\function js_fn_raw(f) { return __href(function(...args) { return __FTABLE[f](...args); }); }
            // lint:off line-length: emitted-JS template - one source line is one output line
            \\function js_fn_num(f) { return __href(function(...a) { return __FTABLE[f](...a.map(x => typeof x === "bigint" ? Number(x) : x)); }); }
            // lint:off line-length: emitted-JS template - one source line is one output line
            \\function js_call3(o,p,l,a,b,c){const f=__H[o][__jstr(p,l)];return __href(f.call(__H[o],__H[a],__H[b],__H[c]));}
            // lint:off line-length: emitted-JS template - one source line is one output line
            \\function js_call4(o,p,l,a,b,c,d){const f=__H[o][__jstr(p,l)];return __href(f.call(__H[o],__H[a],__H[b],__H[c],__H[d]));}
            // lint:off line-length: emitted-JS template - one source line is one output line
            \\function js_call5(o,p,l,a,b,c,d,e){const f=__H[o][__jstr(p,l)];return __href(f.call(__H[o],__H[a],__H[b],__H[c],__H[d],__H[e]));}
            // lint:off line-length: emitted-JS template - one source line is one output line
            \\function js_call6(o,p,l,a,b,c,d,e,g){const f=__H[o][__jstr(p,l)];return __href(f.call(__H[o],__H[a],__H[b],__H[c],__H[d],__H[e],__H[g]));}
            \\function js_new1(c,a){return __href(new (__H[c])(__H[a]));}
            \\// Like js_new1, but a constructor that THROWS yields the null handle (0)
            \\// instead of blowing the exception through the wasm boundary. Needed because
            \\// `new Worker(blobUrl)` legitimately throws in a sandboxed iframe (opaque
            \\// origin), and zimr must survive that and fall back to the main thread.
            \\function js_try_new1(c,a){try{return __href(new (__H[c])(__H[a]));}catch(e){return 0;}}
            \\function js_new2(c,a,b){return __href(new (__H[c])(__H[a],__H[b]));}
            \\function js_new3(c,a,b,d){return __href(new (__H[c])(__H[a],__H[b],__H[d]));}
            \\function js_try_new3(c,a,b,d){try{return __href(new (__H[c])(__H[a],__H[b],__H[d]));}catch(e){return 0;}}
            \\function js_set_index(o,i,v){__H[o][i]=__H[v];}
            // lint:off line-length: emitted-JS template - one source line is one output line
            \\function js_string_into(h,p,max){const m=Math.min(max,65536);const r=__utf8Encoder.encodeInto(String(__H[h]),__SCR.subarray(0,m));__HEAPU8.set(__SCR.subarray(0,r.written),p);return r.written;}
            \\function js_bytes(p,l){return __href(new Uint8Array(__MEM.slice(p,p+l)));}
            // The promises the program polls (`js_promise_register`), by id: for each, a record of its state - 0
            // pending, 1 fulfilled, 2 rejected - and its settled value, kept as a value: the handle is made only when
            // the value is taken (`js_promise_take`), in the taker's scope. A handle made when the promise settled
            // would lie outside every scope - kept for good, one per promise: a GPU readback's every frame. The ids of
            // taken promises are reused.
            \\const __P = [null];
            \\const __freedPromiseIds = [];
            //
            // Registers the promise in `promiseHandle` and returns its id. Its settlement is written into its record -
            // unless the id was taken and given to a later promise meanwhile: each continuation checks that its record
            // is still the one under its id.
            \\function js_promise_register(promiseHandle) {
            \\  const promiseId = __freedPromiseIds.length ? __freedPromiseIds.pop() : __P.length;
            \\  const record = { state: 0, value: undefined };
            \\  __P[promiseId] = record;
            \\  const isStillRegistered = function () { return __P[promiseId] === record; };
            \\  Promise.resolve(__H[promiseHandle]).then(
            \\    function (fulfilledValue) {
            \\      if (isStillRegistered()) {
            \\        record.state = 1;
            \\        record.value = fulfilledValue;
            \\      }
            \\    },
            \\    function (rejectionReason) {
            \\      if (isStillRegistered()) {
            \\        record.state = 2;
            \\        record.value = rejectionReason;
            \\      }
            \\    },
            \\  );
            \\  return promiseId;
            \\}
            //
            // The state of the promise `promiseId`: 0 pending, 1 fulfilled, 2 rejected - and 2 for an id not
            // registered, so that a poller waiting on it stops.
            \\function js_promise_status(promiseId) {
            \\  const record = __P[promiseId];
            \\  return record ? record.state : 2;
            \\}
            //
            // Takes the settled value of the promise `promiseId`, as a new handle made now, in the taker's scope; the
            // id is freed for a later promise. 0 for an id not registered.
            \\function js_promise_take(promiseId) {
            \\  const record = __P[promiseId];
            \\  if (!record) {
            \\    return 0;
            \\  }
            \\  __P[promiseId] = null;
            \\  __freedPromiseIds.push(promiseId);
            \\  return __href(record.value);
            \\}
            \\// fetch(url) then unwrap the body: resolves DIRECTLY to parsed JSON / text,
            \\// folding the `r => r.json()` step JS-side (Zig has no inline closures).
            \\function js_fetch_json(u){return __href(fetch(__H[u]).then(function(r){return r.json();}));}
            \\function js_fetch_text(u){return __href(fetch(__H[u]).then(function(r){return r.text();}));}
            \\// --- generality layer: lets transpiled Zig reach anything JS offers ---
            \\function js_undefined(){return __href(undefined);}
            \\function js_array(){return __href([]);}
            \\function js_push(arr,v){__H[arr].push(__H[v]);return arr;}
            \\function js_len(v){return (__H[v] && __H[v].length|0)||0;}
            \\// arbitrary-arity call/construct: args are a heap array of handles,
            \\// read `n` of them starting at byte `argp` (u32 each). Removes the
            \\// js_callN 6-argument ceiling.
            // lint:off line-length: emitted-JS template - one source line is one output line
            \\function __args(argp,n){__ckargs(argp,n);const a=new Array(n);for(let i=0;i<n;i++)a[i]=__H[__HEAPU32[(argp>>2)+i]];return a;}
            \\function js_apply(fn,thisv,argp,n){return __href(__H[fn].apply(__H[thisv],__args(argp,n)));}
            // lint:off line-length: emitted-JS template - one source line is one output line
            \\function js_call_n(o,p,l,argp,n){const f=__H[o][__jstr(p,l)];return __href(f.apply(__H[o],__args(argp,n)));}
            \\function js_construct(c,argp,n){return __href(new (__H[c])(...__args(argp,n)));}
            // js_subclass. In JavaScript, a class is a function that makes objects: `new SomeClass(arguments)` runs its
            // constructor on a fresh object, and that object's methods come from the class's prototype - an object
            // every instance shares, holding the functions they all have. A class can extend another, its base: its
            // objects then have the base's methods too, and its constructor must call the base's constructor -
            // `super(...)` - before it touches the object, because the base sets the object up first. The browser's
            // AudioWorkletProcessor is such a base: a worklet's processor must be a class extending it, and the
            // processor's message port - how it talks to the main thread - is given to the object in
            // AudioWorkletProcessor's own constructor.
            //
            // Transpiled Zig has no way to write a class, so this function writes one: a class extending the class
            // `base`, whose constructor calls base's with the arguments it was given, then the Zig function `init`,
            // handing it the new object - `this` - and the same arguments. The Zig code then sets the class's methods
            // on its prototype (`js_set` on its "prototype"), and gives the class to whatever constructs it: for an
            // audio worklet, `registerProcessor`.
            //
            //     Zig                                           JavaScript it amounts to
            //     const Processor = js_subclass(Base, init);    class Processor extends Base {
            //                                                     constructor(...a) { super(...a); init(this, ...a); }
            //                                                   }
            //     js_set(Processor.prototype, "process", f);    Processor.prototype.process = f;
            \\// A class extending `base`, whose constructor calls base's and then the Zig function `init` (see above).
            \\function js_subclass(baseClassHandle, initializeHandle) {
            \\  var BaseClass = __H[baseClassHandle];
            \\  var initializeAfterBase = __H[initializeHandle];
            \\  var Subclass = class extends BaseClass {
            \\    constructor(...constructorArguments) {
            \\      super(...constructorArguments);
            \\      initializeAfterBase(this, ...constructorArguments);
            \\    }
            \\  };
            \\  return __href(Subclass);
            \\}
            \\// reflection / control: typeof, instanceof, truthiness, equality
            \\function js_typeof(v){return __href(typeof __H[v]);}
            \\function js_instanceof(v,c){return __H[v] instanceof __H[c] ? 1 : 0;}
            \\function js_truthy(v){return __H[v] ? 1 : 0;}
            \\function js_strict_eq(a,b){return __H[a]===__H[b] ? 1 : 0;}
            \\// call that may throw: writes 1 to *okp (heap u32) on success else 0,
            \\// and returns the result handle (or the caught exception handle).
            // lint:off line-length: emitted-JS template - one source line is one output line
            \\function js_try_call(o,p,l,argp,n,okp){try{const f=__H[o][__jstr(p,l)];const r=f.apply(__H[o],__args(argp,n));__cku32(okp);__HEAPU32[okp>>2]=1;return __href(r);}catch(e){__cku32(okp);__HEAPU32[okp>>2]=0;return __href(e);}}
            // lint:off line-length: emitted-JS template - one source line is one output line
            \\function js_try_call1(o,p,l,a,okp){try{const r=__H[o][__jstr(p,l)].call(__H[o],__H[a]);__cku32(okp);__HEAPU32[okp>>2]=1;return __href(r);}catch(e){__cku32(okp);__HEAPU32[okp>>2]=0;return __href(e);}}
            \\
            \\const __f64dv = new DataView(new ArrayBuffer(8));
            \\function __f64bits(bi){ __f64dv.setBigUint64(0, BigInt(bi)); return __f64dv.getFloat64(0); }
            \\function __f32bits(b){ __f64dv.setUint32(0, b >>> 0); return __f64dv.getFloat32(0); }
            \\// the inverse: @bitCast a float to its integer repr. u64 is a BigInt in
            \\// this model and u32 a Number, so the two return different domains.
            \\function __bitsf64(v){ __f64dv.setFloat64(0, v); return __f64dv.getBigUint64(0); }
            \\function __bitsf32(v){ __f64dv.setFloat32(0, v); return __f64dv.getUint32(0); }
            \\
        );
        try self.emit("\n");

        // Function-pointer dispatch table: `&fn` lowers to its 1-based index and an
        // indirect call to `__FTABLE[idx](args)`. JS function declarations hoist, so
        // this const may reference functions defined textually below it. Emitted only
        // when some function's address is actually taken, so a program that never uses
        // a function pointer gets no dispatch table at all.
        if (self.uses_fn_ptr) {
            try self.emit("const __FTABLE = [null");
            for (self.fn_table.items) |nm| {
                try self.print(", {s}", .{self.applyDefine(nm)});
            }
            try self.emit("];\n");
        }

        while (self.current().kind != .eof) {
            try self.parseTopLevel();
        }

        // Written without `emit`: that line was counted when it was left empty.
        try self.out.insertSlice(self.gpa, memory_line_at, try self.memoryLine());
    }

    /// The line that makes the program's memory, once its layout is whole.
    ///
    /// Every page carries three programs or more that this tool writes: its bridge, its sound's worklet, and one for
    /// each worker. Each used to make 16 MB that could grow to 256, for the 5 to 235 KB that it lays out. Safari sets
    /// aside the addresses of all that a buffer may ever grow to at the moment it is made, an iPhone has few to give,
    /// and what it cannot give it refuses: "RangeError: Out of memory", in the first line that a worker ran (Dec 28
    /// 2026).
    fn memoryLine(self: *const Transpiler) error{OutOfMemory}![]const u8 {
        const page_bytes: u32 = 64 * 1024;
        const shadow_stack_bytes: u32 = if (self.uses_shadow_stack) 1024 * 1024 else 0;
        const static_end: u32 = std.mem.alignForward(u32, self.heap_top, 8);
        const memory_bytes: u32 = std.mem.alignForward(u32, static_end + shadow_stack_bytes, page_bytes);
        const growth: []const u8 = if (self.grows_memory) ", { maxByteLength: 256 * 1024 * 1024 }" else "";
        return allocPrint(
            self.gpa,
            "const __STACK_END = {d}, __MEM = new ArrayBuffer({d}{s});",
            .{ static_end, memory_bytes, growth },
        );
    }

    /// Parse all struct/union layouts up front, before prescanScalarGlobals needs
    /// them to size struct-typed globals. The main parse loop re-encounters these
    /// definitions and re-records identical layouts (harmless). The C backend
    /// defines inner structs before outer ones, so one forward pass resolves
    /// nested field sizes.
    /// Scan `enum { NAME = VALUE, NAME, ... }` declarations (Zig lowers error
    /// sets and enums to these) and record each constant in `defines` so uses
    /// like `zig_error_Bad` resolve to their integer value. Honors C auto-
    /// increment (a member with no `= value` is previous + 1, starting at 0).
    /// Record names introduced by simple `typedef <type...> NAME;` declarations
    /// (the Zig C-backend emits these for enum tag types, e.g.
    /// `typedef uint8_t enum___...;`). Recording the name lets `looksLikeDecl`
    /// and the declaration parser treat `NAME x;` as a scalar declaration rather
    /// than leaking the type name as a bare statement. Skips function-pointer and
    /// aggregate typedefs (which contain `(`/`{`).
    /// Build the call graph and record which functions are in a cycle (directly
    /// self-recursive or mutually recursive). Local structs/arrays are given a
    /// STATIC scratch slot - a fixed heap address - which is not reentrant, so a
    /// recursive function with such a local would have its inner call clobber the
    /// outer frame's data (a silent wrong result). Knowing the recursive set lets
    /// the decl path flag that case loudly (a marker) instead of miscompiling it.
    fn prescanRecursion(self: *Transpiler) error{OutOfMemory}!void {
        // Collect function definitions (`IDENT ( ... ) {`) with their body range.
        var names: ArrayList([]const u8) = .empty;
        var body_lo: ArrayList(usize) = .empty;
        var body_hi: ArrayList(usize) = .empty;
        const nt: usize = self.toks.len;
        var i: usize = 0;
        while (i < nt) : (i += 1) {
            if (self.toks[i].kind == .ident and i + 1 < nt and
                eql(u8, self.toks[i + 1].text, "("))
            {
                const lp: usize = i + 1;
                const rp: usize = self.matching(lp, "(", ")");
                if (rp + 1 < nt and eql(u8, self.toks[rp + 1].text, "{")) {
                    const bs: usize = rp + 1;
                    const be: usize = self.matching(bs, "{", "}");
                    try names.append(self.gpa, self.toks[i].text);
                    try body_lo.append(self.gpa, bs);
                    try body_hi.append(self.gpa, be);
                    i = be; // skip the body (C has no nested function definitions)
                }
            }
        }
        const n: usize = names.items.len;
        // Function-pointer dispatch table: a function whose ADDRESS is taken (`&fn`
        // used as a value) gets a 1-based __FTABLE index (0 reserved for a null
        // fn-ptr). `&fn` lowers to that index; an indirect call dispatches through
        // `__FTABLE[idx](args)`. Only address-taken functions are listed - the
        // entry point (whose address is never taken, and whose export `#define`
        // rename would otherwise dangle the table) stays out, and fn-ptr-free
        // programs collect nothing and emit no table at all.
        {
            var k: usize = 0;
            while (k + 1 < nt) : (k += 1) {
                if (!eql(u8, self.toks[k].text, "&")) {
                    continue;
                }
                if (self.toks[k + 1].kind != .ident) {
                    continue;
                }
                const fnm: []const u8 = self.toks[k + 1].text;
                if (self.fn_index.contains(fnm)) {
                    continue;
                }
                var is_fn: bool = false;
                for (names.items) |nm| {
                    if (eql(u8, nm, fnm)) {
                        is_fn = true;
                        break;
                    }
                }
                if (!is_fn) {
                    continue;
                }
                try self.fn_index.put(self.gpa, fnm, @intCast(self.fn_table.items.len + 1));
                try self.fn_table.append(self.gpa, fnm);
                self.uses_fn_ptr = true;
            }
        }
        if (n == 0) {
            return;
        }
        // Direct-call adjacency: adj[f*n+g] = function f calls function g.
        const adj = try self.gpa.alloc(bool, n * n);
        @memset(adj, false);
        var f: usize = 0;
        while (f < n) : (f += 1) {
            var k: usize = body_lo.items[f] + 1;
            const end: usize = body_hi.items[f];
            while (k < end) : (k += 1) {
                if (self.toks[k].kind == .ident and k + 1 < nt and
                    eql(u8, self.toks[k + 1].text, "("))
                {
                    var g: usize = 0;
                    while (g < n) : (g += 1) {
                        if (eql(u8, names.items[g], self.toks[k].text)) {
                            adj[f * n + g] = true;
                            break;
                        }
                    }
                }
            }
        }
        // Transitive closure (Floyd-Warshall): f is recursive iff f reaches f.
        var kk: usize = 0;
        while (kk < n) : (kk += 1) {
            var a: usize = 0;
            while (a < n) : (a += 1) {
                if (!adj[a * n + kk]) {
                    continue;
                }
                var b: usize = 0;
                while (b < n) : (b += 1) {
                    if (adj[kk * n + b]) {
                        adj[a * n + b] = true;
                    }
                }
            }
        }
        f = 0;
        while (f < n) : (f += 1) {
            if (adj[f * n + f]) {
                try self.recursive_fns.put(self.gpa, names.items[f], {});
            }
        }
    }

    // Prepass: record every name introduced by `typedef ... NAME;` (the trailing
    // identifier; fn-pointer / struct-body typedefs containing '(' or '{' are
    // skipped). The parser consults `typedefs` so a later `NAME x;` reads as a
    // declaration rather than two stray identifiers.
    fn prescanTypedefs(self: *Transpiler) error{OutOfMemory}!void {
        const n: usize = self.toks.len;
        var i: usize = 0;
        while (i < n) : (i += 1) {
            if (!(self.toks[i].kind == .ident and eql(u8, self.toks[i].text, "typedef"))) {
                continue;
            }
            // find the terminating ';' for this typedef
            var j: usize = i + 1;
            var has_paren_or_brace: bool = false;
            while (j < n and !eql(u8, self.toks[j].text, ";")) : (j += 1) {
                const tx: []const u8 = self.toks[j].text;
                if (eql(u8, tx, "(") or eql(u8, tx, "{")) {
                    has_paren_or_brace = true;
                }
            }
            // the introduced name is the last identifier before ';'
            if (!has_paren_or_brace and j <= n and j > i + 1) {
                var k: usize = j;
                while (k > i + 1) {
                    k -= 1;
                    if (self.toks[k].kind == .ident and !eql(u8, self.toks[k].text, "typedef")) {
                        try self.typedefs.put(self.gpa, self.toks[k].text, {});
                        // bitpack structs lower to `typedef <uintN_t> bitpack__...;`;
                        // record the byte width so the local gets a heap slot and
                        // `sizeof(bitpack__...)` resolves.
                        if (startsWith(u8, self.toks[k].text, "bitpack_") and i + 1 < n) {
                            if (primSizeOf(self.toks[i + 1].text)) |z| {
                                try self.bitpack_sizes.put(self.gpa, self.toks[k].text, z);
                            }
                        }
                        // A simple `typedef <prim> NAME;` - the enum tag typedefs
                        // `typedef uint8_t enum__...;` are the important case; record
                        // NAME -> the underlying scalar CType so a cast `(enum__... *)`,
                        // a deref through such a pointer, and that-typed struct
                        // fields all use the REAL width instead of a 32-bit default
                        // (a 32-bit store through an 8-bit enum pointer would clobber
                        // adjacent bytes). The base type sits right after `typedef`.
                        if (i + 1 < n and !eql(u8, self.toks[i + 1].text, self.toks[k].text)) {
                            if (baseType(self.toks[i + 1].text)) |bt| {
                                if (bt.kind == .int or bt.kind == .float) {
                                    try self.type_aliases.put(self.gpa, self.toks[k].text, bt);
                                }
                            }
                        }
                        // A struct/union typedef alias: `typedef struct TAG NAME;`
                        // (the C backend emits these for over-aligned nested struct
                        // access, e.g. `typedef struct X aligned__4_X;`). Record
                        // NAME -> TAG so casts/decls through the alias resolve to the
                        // real struct (alignment is meaningless in the heap model).
                        if (i + 3 < n and k == i + 3 and
                            (eql(u8, self.toks[i + 1].text, "struct") or eql(u8, self.toks[i + 1].text, "union")) and
                            self.toks[i + 2].kind == .ident)
                        {
                            try self.struct_aliases.put(self.gpa, self.toks[k].text, self.toks[i + 2].text);
                        }
                        break;
                    }
                }
            }
            i = j;
        }
    }

    // Prepass: flatten `enum [tag] { A, B = 5, C }` into the #define map so each
    // constant resolves to its integer value, following C's rules (start at 0, +1
    // each step, honor explicit `= n`). Afterwards enum names just emit as numbers.
    fn prescanEnums(self: *Transpiler) error{OutOfMemory}!void {
        const n: usize = self.toks.len;
        var i: usize = 0;
        while (i < n) : (i += 1) {
            if (!(self.toks[i].kind == .ident and eql(u8, self.toks[i].text, "enum"))) {
                continue;
            }
            var j: usize = i + 1;
            if (j < n and self.toks[j].kind == .ident) {
                j += 1;
            } // optional tag
            if (j >= n or !eql(u8, self.toks[j].text, "{")) {
                continue;
            }
            j += 1; // past '{'
            var next_val: i64 = 0;
            while (j < n and !eql(u8, self.toks[j].text, "}")) {
                if (self.toks[j].kind == .ident) {
                    const name: []const u8 = self.toks[j].text;
                    j += 1;
                    var val: i64 = next_val;
                    if (j < n and eql(u8, self.toks[j].text, "=")) {
                        j += 1;
                        // The enumerator's value is a constant (`evaluateConstant`): `5`, `-1`, `UINT8_C(3)`,
                        // `'\x41'`. It ends at the `,` or `}` after it; anything more there is reported.
                        var value_end: usize = j;
                        while (value_end < n and !self.isElementEnd(value_end)) {
                            value_end += 1;
                        }
                        var value_index: usize = j;
                        const value: Constant = self.evaluateConstant(&value_index, value_end);
                        if (value_index != value_end) {
                            self.noteUnreadableConstant(value_index);
                        }
                        val = @bitCast(value.bits);
                        j = value_end;
                    }
                    if (!self.defines.contains(name)) {
                        try self.defines.put(self.gpa, name, try allocPrint(self.gpa, "{d}", .{val}));
                    }
                    next_val = val + 1;
                }
                while (j < n and !eql(u8, self.toks[j].text, ",") and
                    !eql(u8, self.toks[j].text, "}"))
                {
                    j += 1;
                }
                if (j < n and eql(u8, self.toks[j].text, ",")) {
                    j += 1;
                }
            }
            i = j;
        }
    }

    // Prepass (the first thing prescanData does): walk every token and, at each
    // `struct|union NAME { ... }`, hand off to parseStructDef to record the layout
    // - total size plus each field's byte offset and type - into `structs`. Borrows
    // the parse cursor `p` and puts it back, so the real parse later starts clean.
    fn prescanStructLayouts(self: *Transpiler) error{OutOfMemory}!void {
        const saved: usize = self.p;
        self.p = 0;
        while (self.p < self.toks.len) {
            if ((self.isKw("struct") or self.isKw("union")) and
                self.lookahead(1).kind == .ident and
                eql(u8, self.lookahead(2).text, "{"))
            {
                try self.parseStructDef();
            } else {
                self.p += 1;
            }
        }
        self.p = saved;
    }

    /// Records what an element access through a fixed-array global with no cast is typed by, from its declaration's
    /// type tokens `specs` (`static struct arr_16_u8_181`): its element type (`array_elems`), its wrapper's tag
    /// (`global_array_wrappers`), and - when the wrapper's layout parsed - the tag as a struct's (`struct_vars`), as a
    /// local array's are. Nothing for a global whose type is no array wrapper.
    fn recordArrayWrapperOfGlobal(
        self: *Transpiler,
        name: []const u8,
        specs: []const Token,
    ) error{OutOfMemory}!void {
        const wrapper_tag: []const u8 = for (specs) |spec| {
            if (spec.kind == .ident and startsWith(u8, spec.text, "arr_")) {
                break spec.text;
            }
        } else return;
        try self.global_array_wrappers.put(self.gpa, name, wrapper_tag);
        if (parseArrTag(wrapper_tag)) |info| {
            try self.array_elems.put(self.gpa, name, info.elem);
        }
        if (self.structs.contains(wrapper_tag)) {
            try self.struct_vars.put(self.gpa, name, wrapper_tag);
        }
    }

    /// Scan all tokens for `... <name> ... = { "<cstring>" }` statics, decode the
    /// C string bytes, and assign each <name> a heap offset. Only handles the
    /// initialized char-array form the backend uses for string literals.
    fn prescanData(self: *Transpiler) error{OutOfMemory}!void {
        // resolve struct/union layouts first so struct-typed globals size correctly
        try self.prescanStructLayouts();
        var i: usize = 0;
        const n: usize = self.toks.len;
        while (i < n) : (i += 1) {
            // pattern: IDENT '=' '{' STRING '}'
            if (self.toks[i].kind == .ident and
                i + 4 < n and
                eql(u8, self.toks[i + 1].text, "=") and
                eql(u8, self.toks[i + 2].text, "{") and
                self.toks[i + 3].kind == .str and
                eql(u8, self.toks[i + 4].text, "}"))
            {
                const name: []const u8 = self.toks[i].text;
                if (self.globals.contains(name)) {
                    continue;
                }
                const bytes: []u8 = try decodeCString(self.gpa, literalBody(self.toks[i + 3].text));
                // 8-align this global's start: an f64/i64 member is read via a
                // shift-by-3 typed view and needs 8-byte alignment (the data image
                // otherwise only 4-aligns, silently mis-reading the 8 bytes).
                while (self.data.items.len % 8 != 0) {
                    try self.data.append(self.gpa, 0);
                }
                const off = self.data_base + @as(u32, @intCast(self.data.items.len));
                try self.data.appendSlice(self.gpa, bytes);
                try self.data.append(self.gpa, 0); // NUL-terminate (harmless, matches C)
                // align next entry to 4
                while (self.data.items.len % 4 != 0) {
                    try self.data.append(self.gpa, 0);
                }
                try self.globals.put(self.gpa, name, off);
                // A byte array initialized from a string is still a fixed-array global (`static struct arr_16_u8_181
                // name = {"..."}`): its declaration's type, back to the statement before it, records its wrapper.
                var specs_start: usize = i;
                while (specs_start > 0) {
                    const before: []const u8 = self.toks[specs_start - 1].text;
                    if (eql(u8, before, ";") or eql(u8, before, "}") or eql(u8, before, "{")) {
                        break;
                    }
                    specs_start -= 1;
                }
                try self.recordArrayWrapperOfGlobal(name, self.toks[specs_start..i]);
            }
        }
        // second pass: mutable scalar globals. The C backend accesses every global
        // as `(*((T*)&name))` - or, since Zig 0.17, `(*(&name))` - so giving each a
        // heap slot makes the existing pointer load/store machinery handle reads and
        // writes, typed from the declaration when the access carries no cast.
        try self.prescanScalarGlobals();
    }

    /// Detect `static <scalar-type> <name> = <init> ;` definitions (int/uint of any
    /// width, or pointer) and assign each a zero-initialized heap slot holding its
    /// initial value, recorded in `globals` (name -> offset). Skips struct/array
    /// globals (the dead builtin_* data) and the string-data globals handled above.
    fn prescanScalarGlobals(self: *Transpiler) error{OutOfMemory}!void {
        var i: usize = 0;
        const n: usize = self.toks.len;
        while (i < n) : (i += 1) {
            if (!eql(u8, self.toks[i].text, "static")) {
                continue;
            }
            // gather specifier tokens until the name (last ident before '=' / ';' / '[')
            var j: usize = i + 1;
            var name_idx: ?usize = null;
            var saw_brace: bool = false;
            var saw_lparen: bool = false;
            var eq_idx: ?usize = null;
            while (j < n) : (j += 1) {
                const tx: []const u8 = self.toks[j].text;
                if (eql(u8, tx, ";")) {
                    break;
                }
                if (eql(u8, tx, "{")) {
                    saw_brace = true;
                    break;
                }
                if (eql(u8, tx, "(")) {
                    saw_lparen = true;
                    break;
                }
                if (eql(u8, tx, "[")) {
                    break;
                } // array global -> skip
                if (eql(u8, tx, "=")) {
                    eq_idx = j;
                    break;
                }
                if (self.toks[j].kind == .ident and !isTypeQualifierOrSpecifier(tx)) {
                    name_idx = j;
                }
            }
            // require: a name, an initializer, no struct/array/function shape
            if (saw_brace or saw_lparen) {
                continue;
            }
            const ni: usize = name_idx orelse continue;
            const ei: usize = eq_idx orelse continue;
            if (ni + 1 != ei) {
                continue;
            } // name must be immediately before '='
            const name: []const u8 = self.toks[ni].text;
            if (self.globals.contains(name)) {
                continue;
            }
            const specs: []const Token = self.toks[i + 1 .. ni];
            // Fixed-array global? The Zig C backend wraps `[N]T` as a struct
            // `arr_<N>_<elem>_<id> { T array[N]; }`. Detect that tag and give the
            // global its full N*sizeof(elem) bytes (zeroed; the contents are
            // either `undefined` or set at runtime). Element accesses are routed
            // to the heap view by the array-wrapper handling in the parser.
            if (arrayStructInfo(specs)) |info| {
                // Prefer the wrapper's own parsed layout size: a sentinel-terminated
                // array (`[N:0]T` -> `arr_Ns<id>_T { T array[N+1]; }`) has N+1 slots,
                // but parseArrTag's count is the logical N - so count*elem_size would
                // under-allocate by the sentinel slot, letting the NEXT global overlap
                // arr[N] (read back as that global's value). The struct layout has the
                // true byte size (incl. the sentinel); fall back to N*elem_size only
                // when the tag isn't a known struct.
                var wrap_tag: ?[]const u8 = null;
                for (specs) |t| {
                    if (t.kind == .ident and startsWith(u8, t.text, "arr_")) {
                        wrap_tag = t.text;
                        break;
                    }
                }
                const bytes: u32 = if (wrap_tag != null and self.structs.get(wrap_tag.?) != null)
                    self.structs.get(wrap_tag.?).?.size
                else
                    info.count * info.elem_size;
                // 8-align this global's start: an f64/i64 member is read via a
                // shift-by-3 typed view and needs 8-byte alignment (the data image
                // otherwise only 4-aligns, silently mis-reading the 8 bytes).
                while (self.data.items.len % 8 != 0) {
                    try self.data.append(self.gpa, 0);
                }
                const off = self.data_base + @as(u32, @intCast(self.data.items.len));
                var z: u32 = 0;
                while (z < bytes) : (z += 1) {
                    try self.data.append(self.gpa, 0);
                }
                while (self.data.items.len % 4 != 0) {
                    try self.data.append(self.gpa, 0);
                }
                try self.globals.put(self.gpa, name, off);
                // Its element type and its wrapper's tag, as a local array's (`array_elems`, `struct_vars`): an element
                // reached through the global's own name is sized by them - `g.array[i]`, and `&((&g))->array[i]`,
                // which this Zig's C backend writes with no cast to carry the type (`tryArrayWrapperAddr`).
                try self.recordArrayWrapperOfGlobal(name, specs);
                // Const array with a literal initializer (`= {{e0, e1, ...}}`):
                // the wrapper is `struct arr_N_T { T array[N]; }`, so its layout
                // (parsed in prescanStructLayouts) has a single array field -
                // writeConstStruct walks the `{{...}}` and writes each element
                // into the image. Without this the data reads back as zeros.
                if (ei + 1 < n and eql(u8, self.toks[ei + 1].text, "{")) {
                    const wrapper_tag: ?[]const u8 = structTypeNameOf(specs);
                    const array_layout: ?StructLayout = if (wrapper_tag) |atag| self.structs.get(atag) else null;
                    if (array_layout) |alayout| {
                        _ = try self.writeConstStruct(off, alayout, ei + 1);
                    } else {
                        self.noteUnmodeledAt(
                            ei + 1,
                            "an initializer for an array global whose wrapper struct has no known layout",
                        );
                    }
                }
                continue;
            }
            // Struct-typed global (`static struct Tag g = {...};`). Allocate the
            // struct's full size (zeroed), then write any constant initializer
            // values into the image (so `const v: Vec = .{1,0}` keeps its data
            // rather than reading back zero). Records the tag so field accesses
            // resolve. Sizing the full struct also prevents adjacent struct
            // globals from overlapping (a struct write clobbering its neighbour).
            if (structTagOf(self, specs)) |tag| {
                if (self.structs.get(tag)) |layout| {
                    // 8-align this global's start: an f64/i64 member is read via a
                    // shift-by-3 typed view and needs 8-byte alignment (the data image
                    // otherwise only 4-aligns, silently mis-reading the 8 bytes).
                    while (self.data.items.len % 8 != 0) {
                        try self.data.append(self.gpa, 0);
                    }
                    const off = self.data_base + @as(u32, @intCast(self.data.items.len));
                    var z: u32 = 0;
                    while (z < layout.size) : (z += 1) {
                        try self.data.append(self.gpa, 0);
                    }
                    while (self.data.items.len % 4 != 0) {
                        try self.data.append(self.gpa, 0);
                    }
                    try self.globals.put(self.gpa, name, off);
                    try self.struct_vars.put(self.gpa, name, tag);
                    // initializer is `= { ... }` at ei+1 (the opening brace)
                    if (ei + 1 < n and eql(u8, self.toks[ei + 1].text, "{")) {
                        _ = try self.writeConstStruct(off, layout, ei + 1);
                    }
                    continue;
                }
                self.noteUnmodeledAt(ni, "a global of a struct type that has no known layout");
                continue;
            }
            // type must be scalar: pointer, a known int base, or a float.
            const ty: CType = tyFromSpecifiers(specs);
            const is_scalar: bool =
                ty.kind == .ptr or ty.kind == .int or ty.kind == .float or ty.kind == .boolean;
            if (!is_scalar) {
                self.noteUnmodeledAt(ni, "an initialized global of a type c2js does not lay out");
                continue;
            }
            // width in bytes for the slot
            const width: u32 = switch (ty.kind) {
                .ptr => 4,
                .float => if (ty.bits == 64) 8 else 4,
                else => (@as(u32, ty.bits) + 7) / 8,
            };
            // parse the initializer value. For floats the C backend emits
            // zig_make_fNN(<hexfloat>, <bit pattern>); we store the bit pattern
            // directly so the heap holds the correct IEEE bytes.
            // 8-align this global's start: an f64/i64 member is read via a
            // shift-by-3 typed view and needs 8-byte alignment (the data image
            // otherwise only 4-aligns, silently mis-reading the 8 bytes).
            while (self.data.items.len % 8 != 0) {
                try self.data.append(self.gpa, 0);
            }
            const off = self.data_base + @as(u32, @intCast(self.data.items.len));
            // A bare pointer global initialized with `&otherGlobal` is a deferred
            // relocation (the pointee offset may not be assigned yet); record it
            // and leave the slot zeroed for now.
            var val: u128 = 0;
            if (ty.kind == .ptr) {
                if (self.addrOfGlobalAt(ei + 1, n)) |gname| {
                    try self.pending_relocs.append(self.gpa, .{
                        .addr = off,
                        .target = gname,
                        .width = 4,
                        .token_index = ei + 1,
                    });
                } else {
                    val = self.parseScalarInit(ei + 1, n);
                }
            } else {
                val = self.parseScalarInit(ei + 1, n);
            }
            // little-endian store of the initial value into the slot. `val` is a
            // u128 (a `zig_init_u128(hi, lo)` fills all of it), so a wider global
            // gets only its low 16 bytes from val; the rest are zero - writing them
            // via `val >> (b*8)` would overflow the shift-amount cast (b*8 >= 128).
            var b: u32 = 0;
            while (b < width) : (b += 1) {
                const byte: u8 = if (b < 16) @intCast((val >> @intCast(b * 8)) & 0xff) else 0;
                try self.data.append(self.gpa, byte);
            }
            while (self.data.items.len % 4 != 0) {
                try self.data.append(self.gpa, 0);
            } // align
            try self.globals.put(self.gpa, name, off);
            // The slot's view: a pointer is a 4-byte heap offset, unsigned; anything else is read as its type.
            const pointer_elem: Elem = .{ .bits = 32, .signed = false, .float = false };
            const slot_elem: Elem = if (ty.kind == .ptr) pointer_elem else elemOfTy(ty);
            try self.global_scalars.put(self.gpa, name, slot_elem);
        }
        // The pointers recorded meanwhile are written once every function's table index is known too
        // (`applyRelocations`, from `run`): a constant may hold a function's address - a vtable's entry.
    }

    /// Writes every pointer the data image is waiting for (`pending_relocs`). A global's address is its offset in the
    /// image. A function's address is its index in the dispatch table (`__FTABLE`, built by `prescanRecursion`) - the
    /// value `&f` has in an expression, so a vtable in a constant calls the same function as one built at run time. A
    /// target that is neither is reported: its pointer would otherwise stay zero, a null that nothing would explain.
    fn applyRelocations(self: *Transpiler) void {
        for (self.pending_relocs.items) |relocation| {
            if (self.globals.get(relocation.target)) |global_offset| {
                self.writeBytesAt(relocation.addr, global_offset, relocation.width);
                continue;
            }
            if (self.fn_index.get(relocation.target)) |function_index| {
                self.writeBytesAt(relocation.addr, function_index, relocation.width);
                continue;
            }
            self.noteUnmodeledAt(
                relocation.token_index,
                "the address of something that is neither a global nor an address-taken function",
            );
        }
        self.pending_relocs.clearRetainingCapacity();
    }

    /// Bump-allocate a 4-byte-aligned scratch slot of `bytes` from the heap,
    /// above the emitted data image. Does not grow `self.data`: the slot's initial
    /// contents are the ArrayBuffer's zeros, and scratch is always written before
    /// read (single-threaded, non-reentrant through these static slots).
    fn allocScratch(self: *Transpiler, bytes: u32) u32 {
        // 8-align the slot so any 64-bit member (an f64/i64/u64, read or written
        // via __HEAPF64 / __ld*64 / __st64 - all of which shift the byte address
        // by 3 and therefore require 8-byte alignment) lands aligned. A slot that
        // is only 4-aligned silently reads/writes the wrong 8 bytes. Scratch is
        // bump-allocated working memory, so over-aligning costs at most 7 bytes
        // per slot. (allocFrame already 8-aligns for the same reason.)
        const off: u32 = (self.heap_top + 7) & ~@as(u32, 7);
        self.heap_top = off + ((bytes + 7) & ~@as(u32, 7));
        return off;
    }

    /// Reserve `bytes` in the CURRENT function's stack frame (recursive functions
    /// only) and return the frame-relative offset. 8-byte aligned so 64-bit fields
    /// land aligned once added to the (8-aligned) frame base __fp.
    fn allocFrame(self: *Transpiler, bytes: u32) u32 {
        const off: u32 = self.frame_size;
        self.frame_size += (bytes + 7) & ~@as(u32, 7);
        return off;
    }

    /// The base-address EXPRESSION for an address-taken local: frame-relative
    /// "(__fp + N)" when this local lives on the shadow stack (recursive function),
    /// otherwise the absolute static offset "N". Callers splice this in place of the
    /// raw offset, so the same call site works for both reentrant and static locals.
    fn scratchBase(self: *Transpiler, name: []const u8, abs_off: u32) ![]const u8 {
        if (self.frame_off.get(name)) |rel| {
            return allocPrint(self.gpa, "(__fp + {d})", .{rel});
        }
        return allocPrint(self.gpa, "{d}", .{abs_off});
    }

    /// Emit a heap LOAD of element `e` at byte-address expression `byte_addr`.
    /// 64-bit ints can't be read through a single typed view (the value spans two
    /// 32-bit words), so they go through __ldi64/__ldu64; everything else (incl.
    /// f64 via HEAPF64) reads through its typed view. Centralizing here is what
    /// makes 64-bit values in structs/arrays/through-pointers round-trip.
    fn heapLoad(self: *Transpiler, e: Elem, byte_addr: []const u8) ![]const u8 {
        if (e.bits == 128 and !e.float) {
            // A 128-bit integer: four 32-bit words, low first, read as one BigInt (`__ldbig`) - the storage the
            // limbs of an integer wider than 128 bits have too, so a limb written either way reads back either way.
            self.last_w = 128;
            const m: []const u8 = if (e.signed) "asIntN" else "asUintN";
            return allocPrint(self.gpa, "BigInt.{s}(128,__ldbig({s},128))", .{ m, byte_addr });
        }
        if (e.bits == 128) {
            // An f128 is not modeled. Loud rather than truncating to 32 bits.
            return allocPrint(
                self.gpa,
                "/*?f128-heap-load-unsupported: 128-bit floats in the heap are not modeled*/ 0n",
                .{},
            );
        }
        if (e.bits > 32 and e.bits <= 64 and !e.float) {
            const f: []const u8 = if (e.signed) "__ldi64" else "__ldu64";
            self.last_w = 64; // the loaded value is a BigInt
            // 33-63 bit ints share the 8-byte cell but must be re-narrowed to the
            // type width (sign-extended from the type's sign bit, not bit 63).
            if (e.bits < 64) {
                const m: []const u8 = if (e.signed) "asIntN" else "asUintN";
                return allocPrint(self.gpa, "BigInt.{s}({d},{s}({s}))", .{ m, e.bits, f, byte_addr });
            }
            return allocPrint(self.gpa, "{s}({s})", .{ f, byte_addr });
        }
        if (self.safe) {
            if (e.bits == 64) { // f64 (i64/u64 took the branch above): bounds+null, no natural-align
                return allocPrint(self.gpa, "{s}[__idx64(({s})) >> {d}]", .{ elemView(e), byte_addr, elemShift(e) });
            }
            return allocPrint(
                self.gpa,
                "{s}[__idx(({s}), {d}) >> {d}]",
                .{ elemView(e), byte_addr, elemSize(e), elemShift(e) },
            );
        }
        return allocPrint(self.gpa, "{s}[({s}) >> {d}]", .{ elemView(e), byte_addr, elemShift(e) });
    }

    /// Emit a heap STORE of `val` (already store-wrapped) to element `e` at
    /// `byte_addr`. The mirror of `heapLoad`; 64-bit ints write two words via
    /// __st64 (which returns `val`, so the store is usable in expression position).
    fn heapStore(
        self: *Transpiler,
        e: Elem,
        byte_addr: []const u8,
        val: []const u8,
    ) ![]const u8 {
        if (e.bits == 128 and !e.float) {
            // A 128-bit integer: written as four 32-bit words, low first (`__stbig`, which returns `val`). `BigInt()`
            // takes a literal that is still a Number.
            return allocPrint(self.gpa, "__stbig({s}, BigInt({s}), 128)", .{ byte_addr, val });
        }
        if (e.bits == 128) {
            return allocPrint(
                self.gpa,
                "/*?f128-heap-store-unsupported: 128-bit floats in the heap are not modeled*/ 0n",
                .{},
            );
        }
        if (e.bits > 32 and e.bits <= 64 and !e.float) {
            // 33-63 bit ints share the 8-byte cell; mask the value to the type width
            // and coerce to BigInt (a literal / Number-domain value like 0 must
            // become 0n before __st64, which does BigInt bit-ops on it).
            if (e.bits < 64) {
                const m: []const u8 = if (e.signed) "asIntN" else "asUintN";
                return allocPrint(self.gpa, "__st64({s}, BigInt.{s}({d},BigInt({s})))", .{ byte_addr, m, e.bits, val });
            }
            return allocPrint(self.gpa, "__st64({s}, {s})", .{ byte_addr, val });
        }
        if (self.safe) {
            if (e.bits == 64) { // f64 (i64/u64 took the branch above): bounds+null, no natural-align
                return allocPrint(
                    self.gpa,
                    "{s}[__idx64(({s})) >> {d}] = {s}",
                    .{ elemView(e), byte_addr, elemShift(e), val },
                );
            }
            return allocPrint(
                self.gpa,
                "{s}[__idx(({s}), {d}) >> {d}] = {s}",
                .{ elemView(e), byte_addr, elemSize(e), elemShift(e), val },
            );
        }
        return allocPrint(self.gpa, "{s}[({s}) >> {d}] = {s}", .{ elemView(e), byte_addr, elemShift(e), val });
    }

    /// A bare u32 heap load (a stored pointer / slice `.ptr`), checked in
    /// SAFE_HEAP mode like heapLoad. Used by the few sites that read a pointer
    /// value directly rather than through heapLoad.
    fn u32LoadExpr(self: *Transpiler, addr: []const u8) ![]const u8 {
        if (self.safe) {
            return allocPrint(self.gpa, "__HEAPU32[__idx(({s}), 4) >> 2]", .{addr});
        }
        return allocPrint(self.gpa, "__HEAPU32[({s}) >> 2]", .{addr});
    }

    /// If the initializer element starting at token `start` is an address-of-
    /// global - `&name`, possibly wrapped in pointer casts like
    /// `((uint32_t *)&name)` - return that global's name; else null. The `&`
    /// must sit in a unary position (preceded by `(`/`)`/`,`/`{`/`=`) so a
    /// binary `a & MASK` is not mistaken for an address-of. The caller records a
    /// relocation; the apply step gates on `globals.get`, so a stray match that
    /// names a non-global is a harmless no-op.
    fn addrOfGlobalAt(self: *Transpiler, start: usize, n: usize) ?[]const u8 {
        var k: usize = start;
        var depth: i32 = 0;
        while (k < n) : (k += 1) {
            const tx: []const u8 = self.toks[k].text;
            if (eql(u8, tx, "(") or eql(u8, tx, "{")) {
                depth += 1;
            } else if (eql(u8, tx, ")") or eql(u8, tx, "}")) {
                if (depth == 0) {
                    return null;
                }
                depth -= 1;
            } else if (depth == 0 and (eql(u8, tx, ",") or eql(u8, tx, ";"))) {
                return null; // end of this initializer element, no address-of found
            } else if (eql(u8, tx, "&")) {
                const prev: []const u8 = if (k > 0) self.toks[k - 1].text else "(";
                const unary = eql(u8, prev, "(") or eql(u8, prev, ")") or
                    eql(u8, prev, ",") or eql(u8, prev, "{") or eql(u8, prev, "=");
                if (unary and k + 1 < n and self.toks[k + 1].kind == .ident) {
                    // The address of a whole global: only closing parentheses may follow the name before the element
                    // ends. A field, an index or an offset after it (`&g.field`, `&g.array[4]`, `(&g) + 1`) is an
                    // address inside the global, which a relocation to the global's start would get wrong.
                    var after_name: usize = k + 2;
                    while (after_name < n and self.toks[after_name].kind == .punct and
                        eql(u8, self.toks[after_name].text, ")"))
                    {
                        after_name += 1;
                    }
                    const is_whole_global: bool = after_name >= n or self.isElementEnd(after_name);
                    if (!is_whole_global) {
                        self.noteUnmodeledAt(
                            after_name,
                            "an address inside a global in an initializer: c2js relocates a whole global only",
                        );
                    }
                    return self.toks[k + 1].text;
                }
                return null; // a binary `&`, or `&` not followed by an identifier
            }
        }
        return null;
    }

    /// The value of a constant in a static initializer - one element of a global's `{...}`, or a scalar global's
    /// whole initializer - starting at token `start`, as the bits the data image stores: a negative integer in two's
    /// complement, a float as its IEEE bits. The element must end right after the constant, at `,`, `}` or `;`. A form
    /// this converter does not read is reported (`noteUnreadableConstant`) - the run then fails - and reads as 0.
    fn parseScalarInit(
        self: *Transpiler,
        start: usize,
        n: usize,
    ) u128 {
        var index: usize = start;
        const constant: Constant = self.evaluateConstant(&index, n);
        const has_element_ended: bool = index >= n or self.isElementEnd(index);
        if (!has_element_ended) {
            // Something follows the constant within the element - an operator this reader does not evaluate.
            self.noteUnreadableConstant(index);
            return 0;
        }
        return (@as(u128, constant.high) << 64) | constant.bits;
    }

    /// A constant read from a static initializer: the bits the data image stores, and whether they are a float's IEEE
    /// pattern - which neither a minus sign nor an integer cast may treat as an integer. `high` holds bits 64-127,
    /// which only a 128-bit constant has (`zig_init_u128(hi, lo)`); every other constant's bits fit in `bits`.
    const Constant = struct {
        bits: u64,
        high: u64 = 0,
        is_float: bool = false,
    };

    /// Whether token `index` ends an initializer element: a `,`, `}` or `;` punctuator.
    fn isElementEnd(self: *Transpiler, index: usize) bool {
        const token: Token = self.toks[index];
        if (token.kind != .punct) {
            return false;
        }
        return eql(u8, token.text, ",") or eql(u8, token.text, "}") or eql(u8, token.text, ";");
    }

    /// Reads one constant at `index.*`, before `end`, advancing past it. The grammar is that of the constants Zig's C
    /// backend writes in static initializers:
    ///
    ///     constant := '-' constant | '+' constant | '(' type ')' constant | '(' constant ')' | literal
    ///     literal  := an integer, with any u/l suffixes (`42`, `0xaaaaaaaaul`) | a character constant (`'\x76'`)
    ///               | NULL | true | false | a type-limit macro (`UINT64_MAX`, `INT8_MIN`)
    ///               | an integer macro, its argument a constant (`UINT32_C(5)`, `INT8_C(-1)`)
    ///               | `zig_make_f32(hexfloat, bits)` or `zig_make_f64(...)`: a float, by its bits
    ///               | `zig_make_special_fNN(sign, name, argument, bits)` or `zig_init_special_fNN(...)`:
    ///                 an inf or a nan
    ///               | `zig_init_u128(hi, lo)`, `zig_make_u128(...)` and their i128 forms: a 128-bit integer, its
    ///                 halves constants (a limb of an integer wider than 128 bits is written so)
    ///
    /// A cast to an integer type keeps the bits that type holds (`castConstant`): `(uint8_t)0x1ff` is 0xff. A pointer
    /// cast keeps the value: the C backend writes an undefined pointer as `((T const *)0xaaaaaaaaul)`. Anything outside
    /// the grammar is reported (`noteUnreadableConstant`) and reads as 0.
    fn evaluateConstant(self: *Transpiler, index: *usize, end: usize) Constant {
        if (index.* >= end) {
            self.noteUnreadableConstant(@min(index.*, self.toks.len - 1));
            return .{ .bits = 0 };
        }
        const token: Token = self.toks[index.*];
        const is_sign: bool = token.kind == .punct and (eql(u8, token.text, "-") or eql(u8, token.text, "+"));
        if (is_sign) {
            const sign_index: usize = index.*;
            index.* += 1;
            const operand: Constant = self.evaluateConstant(index, end);
            if (eql(u8, token.text, "+")) {
                return operand;
            }
            if (operand.is_float) {
                // The C backend writes a negative float with its sign inside `zig_make_fNN`. A minus before one would
                // flip the sign bit, not negate the bits as an integer; that form is not written, so it is reported.
                self.noteUnreadableConstant(sign_index);
                return .{ .bits = 0 };
            }
            if (operand.high != 0) {
                // A 128-bit constant carries its sign inside `zig_init_i128(hi, lo)`; no minus is written before one.
                self.noteUnreadableConstant(sign_index);
                return .{ .bits = 0 };
            }
            return .{ .bits = 0 -% operand.bits };
        }
        const is_parenthesis: bool = token.kind == .punct and eql(u8, token.text, "(");
        if (is_parenthesis) {
            const opening_index: usize = index.*;
            const closing_index: usize = self.matching(opening_index, "(", ")");
            if (closing_index >= end) {
                self.noteUnreadableConstant(opening_index);
                return .{ .bits = 0 };
            }
            if (self.isCastType(opening_index + 1, closing_index)) {
                const cast_type: CType = tyFromSpecifiers(self.toks[opening_index + 1 .. closing_index]);
                index.* = closing_index + 1;
                const operand: Constant = self.evaluateConstant(index, end);
                return self.castConstant(operand, cast_type, opening_index);
            }
            index.* = opening_index + 1;
            const inner: Constant = self.evaluateConstant(index, closing_index);
            if (index.* != closing_index) {
                // Something follows the constant inside the parentheses - an operator this reader does not evaluate.
                self.noteUnreadableConstant(index.*);
            }
            index.* = closing_index + 1;
            return inner;
        }
        return self.evaluateConstantLiteral(index, end);
    }

    /// Whether the tokens from `from` up to `to` - the inside of a pair of parentheses - name a type, which makes the
    /// parentheses a cast. A type is identifiers and `*` only, each identifier a type word (`isTypeWord`) or the tag
    /// after `struct`, `union` or `enum`. `(NULL)` and `(UINT32_C(5))` are no casts: NULL is no type word, and a type
    /// holds no parentheses.
    fn isCastType(self: *Transpiler, from: usize, to: usize) bool {
        if (from >= to) {
            return false;
        }
        var has_type_word: bool = false;
        var expects_tag: bool = false;
        for (self.toks[from..to]) |token| {
            if (token.kind == .punct and eql(u8, token.text, "*")) {
                continue;
            }
            if (token.kind != .ident) {
                return false;
            }
            if (expects_tag) {
                expects_tag = false;
                continue;
            }
            const is_tag_keyword: bool = eql(u8, token.text, "struct") or eql(u8, token.text, "union") or
                eql(u8, token.text, "enum");
            if (is_tag_keyword) {
                expects_tag = true;
                has_type_word = true;
                continue;
            }
            if (!self.isTypeWord(token.text)) {
                return false;
            }
            has_type_word = true;
        }
        return has_type_word;
    }

    /// Whether a struct field declared with `specifiers` has a type this converter can size: a nested struct whose
    /// layout is known (`nested_tag`), or words that each name or qualify a known type (`isTypeWord`), the word after
    /// `struct` or `union` being a struct with a known layout.
    fn isSizedFieldType(
        self: *Transpiler,
        specifiers: []const Token,
        nested_tag: ?[]const u8,
    ) bool {
        if (nested_tag) |tag| {
            return self.structs.contains(tag);
        }
        var expects_struct_tag: bool = false;
        for (specifiers) |token| {
            if (token.kind != .ident) {
                continue;
            }
            if (expects_struct_tag) {
                if (!self.structs.contains(token.text)) {
                    return false;
                }
                expects_struct_tag = false;
                continue;
            }
            if (eql(u8, token.text, "struct") or eql(u8, token.text, "union")) {
                expects_struct_tag = true;
                continue;
            }
            if (!self.isTypeWord(token.text)) {
                return false;
            }
        }
        return true;
    }

    /// Whether `word` names or qualifies a type: a C or `zig.h` base type (`baseType`), a qualifier or specifier
    /// (`isTypeQualifierOrSpecifier`), or a type the program declared with `typedef`, as the converter recorded it.
    fn isTypeWord(self: *Transpiler, word: []const u8) bool {
        const is_declared_type: bool = self.typedefs.contains(word) or self.type_aliases.contains(word) or
            self.bitpack_sizes.contains(word);
        return baseType(word) != null or isTypeQualifierOrSpecifier(word) or is_declared_type;
    }

    /// `ty`, the type `tyFromSpecifiers` read from a declaration's `specs`, with a typedef'd integer wider than 32 bits
    /// resolved. An `enum(u64)`'s tag type is `typedef uint64_t enum__...;`, which tyFromSpecifiers - blind to the
    /// alias tables - reads as a 32-bit int: a local, parameter or return value of it was a Number, and narrowing a u64
    /// into it with `| 0` threw on mixing BigInt with Number (Zig's float formatter returns one, `Unrounded`). A 64- or
    /// 128-bit alias gives the declaration its width, in the BigInt domain. A narrower alias - the usual `enum(u8)` -
    /// keeps the 32-bit default its 4-byte handling relies on; a pointer and a bitpack struct are left as they are.
    fn withWideAlias(self: *Transpiler, specs: []const Token, ty: CType) CType {
        if (ty.kind == .ptr) {
            return ty;
        }
        for (specs) |spec| {
            if (spec.kind != .ident) {
                continue;
            }
            if (self.bitpack_sizes.contains(spec.text)) {
                return ty; // a bitpack struct's typedef: its own handling
            }
            if (self.type_aliases.get(spec.text)) |alias_type| {
                const is_wide_integer: bool = alias_type.kind == .int and alias_type.bits > 32;
                return if (is_wide_integer) alias_type else ty;
            }
        }
        return ty;
    }

    /// A constant cast to `cast_type`. An integer type keeps the bits it holds: the low `bits`, sign-extended to 64
    /// when it is signed, so `(int8_t)0xff` is -1 and `(uint8_t)0x1ff` is 0xff. A pointer keeps its 32-bit value; a
    /// bool is 0 or 1. A float cast to anything, or anything cast to a float or to void, would change the value
    /// itself rather than its width; no such cast is written in an initializer, so it is reported.
    fn castConstant(
        self: *Transpiler,
        operand: Constant,
        cast_type: CType,
        cast_index: usize,
    ) Constant {
        if (operand.is_float) {
            self.noteUnreadableConstant(cast_index);
            return .{ .bits = 0 };
        }
        switch (cast_type.kind) {
            .ptr => return .{ .bits = operand.bits & 0xffff_ffff },
            .boolean => return .{ .bits = if (operand.bits != 0) 1 else 0 },
            .int => {
                const width: u16 = cast_type.bits;
                if (width == 0 or width > 64) {
                    return operand;
                }
                if (width == 64) {
                    // A 64-bit type holds the low half of a 128-bit constant.
                    return .{ .bits = operand.bits };
                }
                const width_mask: u64 = (@as(u64, 1) << @intCast(width)) - 1;
                const kept_bits: u64 = operand.bits & width_mask;
                if (!cast_type.signed) {
                    return .{ .bits = kept_bits };
                }
                const sign_bit: u64 = @as(u64, 1) << @intCast(width - 1);
                const is_negative: bool = kept_bits & sign_bit != 0;
                return .{ .bits = if (is_negative) kept_bits | ~width_mask else kept_bits };
            },
            else => {
                self.noteUnreadableConstant(cast_index);
                return .{ .bits = 0 };
            },
        }
    }

    /// Reads one literal of the constant grammar (`evaluateConstant`) at `index.*`, advancing past it - past its
    /// parenthesized arguments, for a macro.
    fn evaluateConstantLiteral(self: *Transpiler, index: *usize, end: usize) Constant {
        const literal_index: usize = index.*;
        const token: Token = self.toks[literal_index];
        index.* += 1;
        switch (token.kind) {
            .char => {
                const byte: u8 = characterConstantByte(literalBody(token.text)) orelse {
                    self.noteUnreadableConstant(literal_index);
                    return .{ .bits = 0 };
                };
                const character_value: i64 = characterConstantValue(byte);
                return .{ .bits = @bitCast(character_value) };
            },
            .number => {
                const digits: []const u8 = withoutIntegerSuffix(token.text);
                const value: u64 = parseInt(u64, digits, 0) catch {
                    self.noteUnreadableConstant(literal_index);
                    return .{ .bits = 0 };
                };
                return .{ .bits = value };
            },
            .ident => {},
            else => {
                self.noteUnreadableConstant(literal_index);
                return .{ .bits = 0 };
            },
        }
        const name: []const u8 = token.text;
        if (eql(u8, name, "NULL") or eql(u8, name, "false")) {
            return .{ .bits = 0 };
        }
        if (eql(u8, name, "true")) {
            return .{ .bits = 1 };
        }
        if (limitMacroValue(name)) |limit_value| {
            return .{ .bits = limit_value };
        }
        const has_arguments: bool = index.* < end and eql(u8, self.toks[index.*].text, "(");
        if (!has_arguments) {
            self.noteUnreadableConstant(literal_index);
            return .{ .bits = 0 };
        }
        const opening_index: usize = index.*;
        const closing_index: usize = self.matching(opening_index, "(", ")");
        if (closing_index >= end) {
            self.noteUnreadableConstant(literal_index);
            return .{ .bits = 0 };
        }
        index.* = closing_index + 1;
        // An integer macro, `UINT32_C(constant)`: the constant.
        if (endsWith(u8, name, "_C")) {
            return self.evaluateArgument(literal_index, opening_index, closing_index, 0, 1);
        }
        // A float, `zig_make_f32(hexfloat, bits)`: its bits, the second argument.
        if (eql(u8, name, "zig_make_f32") or eql(u8, name, "zig_make_f64")) {
            const float_bits: Constant = self.evaluateArgument(literal_index, opening_index, closing_index, 1, 2);
            return .{ .bits = float_bits.bits, .is_float = true };
        }
        // An inf or a nan, `zig_make_special_f64(sign, name, argument, bits)`: its bits, the fourth argument.
        const is_special_float: bool = startsWith(u8, name, "zig_make_special_f") or
            startsWith(u8, name, "zig_init_special_f");
        if (is_special_float) {
            const float_bits: Constant = self.evaluateArgument(literal_index, opening_index, closing_index, 3, 4);
            return .{ .bits = float_bits.bits, .is_float = true };
        }
        // A 128-bit integer, `zig_init_u128(hi, lo)`: the high half its first argument, the low half its second. An
        // i128's halves are its two's-complement words, so the same two words make either.
        const is_128_bit_integer: bool = eql(u8, name, "zig_init_u128") or eql(u8, name, "zig_make_u128") or
            eql(u8, name, "zig_init_i128") or eql(u8, name, "zig_make_i128");
        if (is_128_bit_integer) {
            const high_half: Constant = self.evaluateArgument(literal_index, opening_index, closing_index, 0, 2);
            const low_half: Constant = self.evaluateArgument(literal_index, opening_index, closing_index, 1, 2);
            if (high_half.is_float or low_half.is_float) {
                self.noteUnreadableConstant(literal_index);
                return .{ .bits = 0 };
            }
            return .{ .bits = low_half.bits, .high = high_half.bits };
        }
        self.noteUnreadableConstant(literal_index);
        return .{ .bits = 0 };
    }

    /// The constant that is argument `argument_number` (from 0) of the call whose parentheses are at `opening_index`
    /// and `closing_index`, which must have exactly `argument_count` arguments - a whole constant each.
    fn evaluateArgument(
        self: *Transpiler,
        call_index: usize,
        opening_index: usize,
        closing_index: usize,
        argument_number: usize,
        argument_count: usize,
    ) Constant {
        var argument_start: usize = opening_index + 1;
        var found_count: usize = 0;
        var wanted_start: ?usize = null;
        var wanted_end: usize = closing_index;
        var depth: usize = 0;
        var scan_index: usize = opening_index + 1;
        while (scan_index <= closing_index) : (scan_index += 1) {
            const text: []const u8 = self.toks[scan_index].text;
            const is_punct: bool = self.toks[scan_index].kind == .punct;
            const is_opening: bool = is_punct and (eql(u8, text, "(") or eql(u8, text, "{") or eql(u8, text, "["));
            const is_closing: bool = is_punct and (eql(u8, text, ")") or eql(u8, text, "}") or eql(u8, text, "]"));
            const ends_argument: bool = scan_index == closing_index or (depth == 0 and is_punct and eql(u8, text, ","));
            if (ends_argument) {
                if (found_count == argument_number) {
                    wanted_start = argument_start;
                    wanted_end = scan_index;
                }
                found_count += 1;
                argument_start = scan_index + 1;
                continue;
            }
            if (is_opening) {
                depth += 1;
            } else if (is_closing and depth > 0) {
                depth -= 1;
            }
        }
        const start: usize = wanted_start orelse {
            self.noteUnreadableConstant(call_index);
            return .{ .bits = 0 };
        };
        if (found_count != argument_count) {
            self.noteUnreadableConstant(call_index);
            return .{ .bits = 0 };
        }
        var argument_index: usize = start;
        const value: Constant = self.evaluateConstant(&argument_index, wanted_end);
        if (argument_index != wanted_end) {
            self.noteUnreadableConstant(argument_index);
        }
        return value;
    }

    /// Overwrite `width` bytes of the data image at heap address `addr` with the
    /// little-endian bytes of `val` (the bytes must already be allocated).
    fn writeBytesAt(
        self: *Transpiler,
        addr: u32,
        val: u128,
        width: u32,
    ) void {
        const idx: u32 = addr - self.data_base;
        var b: u32 = 0;
        while (b < width) : (b += 1) {
            if (idx + b < self.data.items.len) {
                // a u128 source has only 16 meaningful bytes; any wider field (e.g.
                // a raw `u8 array[N]` inside an array wrapper reached as a scalar)
                // gets its remaining bytes left as zero rather than overflowing the
                // shift amount.
                const byte: u8 = if (b < 16) @intCast((val >> @intCast(b * 8)) & 0xff) else 0;
                self.data.items[idx + b] = byte;
            }
        }
    }

    /// Advance past one brace-initializer element starting at token `idx`,
    /// tracking nested (){}[] so a top-level `,` or the enclosing `}` ends it.
    /// Returns the index of that following `,` / `}`.
    fn skipInitElement(self: *Transpiler, idx: usize) usize {
        var k: usize = idx;
        var depth: i32 = 0;
        while (k < self.toks.len) : (k += 1) {
            const t: []const u8 = self.toks[k].text;
            if (eql(u8, t, "(") or eql(u8, t, "{") or eql(u8, t, "[")) {
                depth += 1;
            } else if (eql(u8, t, ")") or eql(u8, t, "]")) {
                depth -= 1;
            } else if (eql(u8, t, "}")) {
                if (depth == 0) {
                    break;
                }
                depth -= 1;
            } else if (eql(u8, t, ",") and depth == 0) {
                break;
            }
        }
        return k;
    }

    /// Write the constant brace initializer for struct `layout` into the data
    /// image at heap byte `base`. Token `idx` is at the opening `{`. Returns the
    /// token index just past the matching `}`. Handles scalar fields, array-typed
    /// fields (the `{e0, e1, ...}` inner brace that SIMD vectors lower to, or a
    /// string literal for an array of bytes), nested struct fields (recursively),
    /// and arrays of structs (element by element). Constant leaves are evaluated
    /// by parseScalarInit (so `zig_make_f32(hexfloat, bits)` stores the exact IEEE
    /// bytes). Whatever it cannot place - a field the struct does not have, more
    /// elements than fields, a struct with no known layout - is reported
    /// (`noteUnmodeledAt`), never left silently zero.
    fn writeConstStruct(
        self: *Transpiler,
        base: u32,
        layout: StructLayout,
        idx: usize,
    ) error{OutOfMemory}!usize {
        var k: usize = idx + 1; // past '{'
        var fi: usize = 0;
        while (k < self.toks.len and !eql(u8, self.toks[k].text, "}")) {
            // Pick the target field: a designated initializer `.name = value`
            // (optionals/error-unions emit these in non-declaration order) routes
            // by name; otherwise positional.
            var f: Field = undefined;
            if (eql(u8, self.toks[k].text, ".") and self.toks[k + 1].kind == .ident) {
                const designator_index: usize = k + 1;
                const fname: []const u8 = self.toks[k + 1].text;
                k += 2; // '.' name
                if (k < self.toks.len and eql(u8, self.toks[k].text, "=")) {
                    k += 1;
                }
                var found: bool = false;
                for (layout.fields) |lf| {
                    if (eql(u8, lf.name, fname)) {
                        f = lf;
                        found = true;
                        break;
                    }
                }
                if (!found) {
                    self.noteUnmodeledAt(
                        designator_index,
                        "an initializer names a field its struct's layout does not have",
                    );
                    k = self.skipInitElement(k);
                    if (k < self.toks.len and eql(u8, self.toks[k].text, ",")) {
                        k += 1;
                    }
                    continue;
                }
            } else if (fi < layout.fields.len) {
                f = layout.fields[fi];
            } else {
                self.noteUnmodeledAt(k, "an initializer has more elements than its struct's layout has fields");
                break;
            }
            if (f.struct_tag) |ntag| {
                if (self.structs.get(ntag)) |nl| {
                    // Array of structs (`sos_Pt array[N]` -> field struct_tag is
                    // the element struct, size = N*elem). The initializer is a
                    // nested brace of struct literals `{{...},{...}}`; write each
                    // element at its stride. (A single nested struct takes the
                    // simple path below.)
                    if (f.is_array and eql(u8, self.toks[k].text, "{")) {
                        k += 1; // past the array's '{'
                        var j: u32 = 0;
                        while (k < self.toks.len and !eql(u8, self.toks[k].text, "}")) {
                            if (eql(u8, self.toks[k].text, "{")) {
                                k = try self.writeConstStruct(base + f.offset + j * nl.size, nl, k);
                            } else {
                                self.noteUnmodeledAt(
                                    k,
                                    "an element of an array of structs that is not a brace initializer",
                                );
                                k = self.skipInitElement(k);
                            }
                            j += 1;
                            if (k < self.toks.len and eql(u8, self.toks[k].text, ",")) {
                                k += 1;
                            }
                        }
                        if (k < self.toks.len) {
                            k += 1;
                        } // past the array's '}'
                    } else if (eql(u8, self.toks[k].text, "{")) {
                        k = try self.writeConstStruct(base + f.offset, nl, k);
                    } else {
                        self.noteUnmodeledAt(
                            k,
                            "a struct field initialized by something other than a brace initializer",
                        );
                        k = self.skipInitElement(k);
                    }
                } else {
                    self.noteUnmodeledAt(k, "an initializer for a struct field whose struct has no known layout");
                    k = self.skipInitElement(k);
                }
            } else {
                const esize: u32 = @intCast(elemSize(fieldElem(f)));
                if (f.is_array and esize == 1 and self.toks[k].kind == .str) {
                    // An array of bytes written as a string literal, `{"\001\002"}`: its bytes, each in turn.
                    const string_bytes: []u8 = try decodeCString(self.gpa, literalBody(self.toks[k].text));
                    const byte_count: usize = @min(string_bytes.len, f.size);
                    for (string_bytes[0..byte_count], 0..) |string_byte, byte_index| {
                        const byte_address: u32 = base + f.offset + @as(u32, @intCast(byte_index));
                        self.writeBytesAt(byte_address, string_byte, 1);
                    }
                    k += 1;
                } else if (f.is_array and eql(u8, self.toks[k].text, "{")) {
                    k += 1; // past inner '{'
                    var j: u32 = 0;
                    while (k < self.toks.len and !eql(u8, self.toks[k].text, "}")) {
                        if (self.addrOfGlobalAt(k, self.toks.len)) |gname| {
                            try self.pending_relocs.append(self.gpa, .{
                                .addr = base + f.offset + j * esize,
                                .target = gname,
                                .width = @intCast(esize),
                                .token_index = k,
                            });
                        } else {
                            self.writeBytesAt(
                                base + f.offset + j * esize,
                                self.parseScalarInit(k, self.toks.len),
                                esize,
                            );
                        }
                        k = self.skipInitElement(k);
                        j += 1;
                        if (k < self.toks.len and eql(u8, self.toks[k].text, ",")) {
                            k += 1;
                        }
                    }
                    if (k < self.toks.len) {
                        k += 1;
                    } // past inner '}'
                } else {
                    if (self.addrOfGlobalAt(k, self.toks.len)) |gname| {
                        try self.pending_relocs.append(self.gpa, .{
                            .addr = base + f.offset,
                            .target = gname,
                            .width = @intCast(f.size),
                            .token_index = k,
                        });
                    } else {
                        self.writeBytesAt(
                            base + f.offset,
                            self.parseScalarInit(k, self.toks.len),
                            f.size,
                        );
                    }
                    k = self.skipInitElement(k);
                }
            }
            fi += 1;
            if (k < self.toks.len and eql(u8, self.toks[k].text, ",")) {
                k += 1;
            }
        }
        if (k < self.toks.len and !eql(u8, self.toks[k].text, "}")) {
            self.noteUnmodeledAt(k, "tokens left over at the end of a struct initializer");
        }
        while (k < self.toks.len and !eql(u8, self.toks[k].text, "}")) {
            k += 1;
        }
        return k + 1; // past '}'
    }

    /// Value of a C type-limit macro (the backend emits these as bare names in
    /// initializers). MIN values are returned as their two's-complement u64; the
    /// data writer truncates to the slot width.
    fn limitMacroValue(name: []const u8) ?u64 {
        const Limit = struct { macro: []const u8, value: u64 };
        const table = [_]Limit{
            .{ .macro = "UINT8_MAX", .value = 0xff },
            .{ .macro = "UINT16_MAX", .value = 0xffff },
            .{ .macro = "UINT32_MAX", .value = 0xffffffff },
            .{ .macro = "UINT64_MAX", .value = 0xffffffffffffffff },
            .{ .macro = "SIZE_MAX", .value = 0xffffffff }, // wasm32: size_t is 32-bit
            .{ .macro = "UINTPTR_MAX", .value = 0xffffffff }, // wasm32: uintptr_t is 32-bit
            .{ .macro = "INT8_MAX", .value = 0x7f },
            .{ .macro = "INT16_MAX", .value = 0x7fff },
            .{ .macro = "INT32_MAX", .value = 0x7fffffff },
            .{ .macro = "INT64_MAX", .value = 0x7fffffffffffffff },
            .{ .macro = "INT8_MIN", .value = 0xffffffffffffff80 },
            .{ .macro = "INT16_MIN", .value = 0xffffffffffff8000 },
            .{ .macro = "INT32_MIN", .value = 0xffffffff80000000 },
            .{ .macro = "INT64_MIN", .value = 0x8000000000000000 },
        };
        for (table) |entry| {
            if (eql(u8, name, entry.macro)) {
                return entry.value;
            }
        }
        return null;
    }

    // Bracket-matcher: given an opening bracket at index `lp` (text `open`), return
    // the index of its matching `close`, respecting nesting. The prepasses use it
    // to leap over a balanced (...) or {...} span in one move.
    fn matching(
        self: *Transpiler,
        open_idx: usize,
        open: []const u8,
        close: []const u8,
    ) usize {
        var depth: usize = 0;
        var i: usize = open_idx;
        while (i < self.toks.len) : (i += 1) {
            if (eql(u8, self.toks[i].text, open)) {
                depth += 1;
            }
            if (eql(u8, self.toks[i].text, close)) {
                depth -= 1;
                if (depth == 0) {
                    return i;
                }
            }
        }
        return self.toks.len;
    }

    /// Name of the call whose argument list directly encloses token `i`, or null
    /// if `i` isn't inside a `name(...)` arg list. Scans left balancing parens.
    /// Used by the address-of pre-scan to skip `&x` inside the bitcast/copy idioms
    /// (`memcpy(&a,&b,n)` etc.) - those temps are SSA values, not real out-params.
    fn enclosingCallName(self: *Transpiler, i: usize) ?[]const u8 {
        var depth: i32 = 0;
        var j: usize = i;
        while (j > 0) {
            j -= 1;
            const tx: []const u8 = self.toks[j].text;
            if (eql(u8, tx, ")")) {
                depth += 1;
            } else if (eql(u8, tx, "(")) {
                if (depth == 0) {
                    if (j > 0 and self.toks[j - 1].kind == .ident) {
                        return self.toks[j - 1].text;
                    }
                    return null;
                }
                depth -= 1;
            }
        }
        return null;
    }

    const FuncSig = struct { name_idx: usize, lparen: usize, rparen: usize };

    /// Scan (without consuming) for a function declarator `IDENT ( ... )` at
    /// top declarator level starting at self.p. Returns null if the item is a
    /// non-function declaration (typedef / struct / global).
    fn findFuncSig(self: *Transpiler) ?FuncSig {
        var i: usize = self.p;
        while (i < self.toks.len) : (i += 1) {
            const t: Token = self.toks[i];
            if (eql(u8, t.text, ";")) {
                return null;
            } // decl ended, no func
            if (eql(u8, t.text, "{")) {
                return null;
            } // struct/enum body before any IDENT(
            if (eql(u8, t.text, "=")) {
                return null;
            } // initializer => global
            if (t.kind == .ident and i + 1 < self.toks.len and
                eql(u8, self.toks[i + 1].text, "("))
            {
                const lp: usize = i + 1;
                const rp: usize = self.matching(lp, "(", ")");
                return .{ .name_idx = i, .lparen = lp, .rparen = rp };
            }
        }
        return null;
    }

    /// Skip a non-function declaration: consume through the next `;` at depth 0,
    /// swallowing balanced `{...}` blocks (struct bodies / array initializers).
    fn skipDecl(self: *Transpiler) void {
        var depth: usize = 0;
        while (self.p < self.toks.len) {
            const t: Token = self.toks[self.p];
            self.p += 1;
            if (eql(u8, t.text, "{") or eql(u8, t.text, "(") or eql(u8, t.text, "[")) {
                depth += 1;
            }
            if (eql(u8, t.text, "}") or eql(u8, t.text, ")") or eql(u8, t.text, "]")) {
                if (depth > 0) {
                    depth -= 1;
                }
            }
            if (eql(u8, t.text, ";") and depth == 0) {
                return;
            }
        }
    }

    /// Capture `struct <tag> { <type> <field>; ... }` layout (offsets from
    /// field order, wasm32 ABI alignment). Leaves self.p positioned to let
    /// skipDecl() consume the rest of the declaration.
    /// Byte offset of field `field` within struct `tag`, or null if unknown.
    fn fieldOffsetOf(
        self: *Transpiler,
        tag: []const u8,
        field: []const u8,
    ) ?u32 {
        const layout: StructLayout = self.structs.get(tag) orelse return null;
        for (layout.fields) |f| {
            if (eql(u8, f.name, field)) {
                return f.offset;
            }
        }
        return null;
    }

    /// Field metadata (offset + scalar type) of `field` within struct `tag`.
    fn fieldOf(
        self: *Transpiler,
        tag: []const u8,
        field: []const u8,
    ) ?Field {
        const layout: StructLayout = self.structs.get(tag) orelse return null;
        for (layout.fields) |f| {
            if (eql(u8, f.name, field)) {
                return f;
            }
        }
        return null;
    }

    /// Given the byte address (a JS expr string) of struct field `field`, consume
    /// an optional `[i]` array subscript and return the element address
    /// `(base + i * elem_size)`. SIMD vectors lower to `struct { f32 array[N]; }`,
    /// so `&v.array[i]` reaches here; without this the index is dropped and every
    /// lane aliases. With no subscript, returns the base unchanged.
    fn arraySubscriptAddr(
        self: *Transpiler,
        base: []const u8,
        tag: []const u8,
        field: []const u8,
    ) error{OutOfMemory}![]const u8 {
        if (!self.atText("[")) {
            // No subscript here: the result is the field's own address. If that
            // field is an array-wrapper struct (an `arr_N_T` with an `array`
            // member), record its tag so a trailing `->array[i]` / `.array[i]` on
            // the returned pointer resolves to a strided element address. Without
            // this the chain breaks and the `.array` lands on a number (crash).
            // Gated on the struct actually having an `array` field, so ordinary
            // nested-struct field addresses are unaffected.
            if (self.fieldOf(tag, field)) |f| {
                if (f.struct_tag) |st| {
                    if (self.fieldOf(st, "array") != null) {
                        self.pending_struct_tag = st;
                    }
                }
            }
            return self.gpa.dupe(u8, base);
        }
        self.p += 1;
        const idx: []const u8 = try self.parseExpr();
        self.expect("]");
        if (self.fieldOf(tag, field)) |f| {
            // Array of structs (`[N]T` with T a struct, e.g. the rows of a
            // `[N][M]` or a `[4]Vec`): the element stride is the element
            // struct's whole size, and the result is that element's address
            // (a struct pointer - the temp it lands in is tagged at its decl).
            if (f.struct_tag) |etag| {
                if (self.structs.get(etag)) |el| {
                    return allocPrint(self.gpa, "(({s}) + ({s}) * {d})", .{ base, idx, el.size });
                }
            }
            // Pointer field (`slice.ptr`): `base` is the address WHERE the
            // pointer is stored, so the element address is the LOADED pointer
            // value plus the index scaled by the pointee size - not base + i*sz.
            // BUT an inline ARRAY of pointers (`T *field[N]`) is laid out in
            // place: element i lives at base + i*4 and the stored pointer is read
            // by the caller's later deref. Only a genuine single pointer field (a
            // decayed slice `.ptr`) takes the load path.
            if (f.ptr_elem) |pe| {
                if (!f.is_array) {
                    // pointee may itself be a struct (`[]const Pt` -> `ptr` is
                    // `struct Pt *`): stride by the struct size, result is the
                    // element's address.
                    if (pe.struct_tag) |etag| {
                        if (self.structs.get(etag)) |el| {
                            const ld: []const u8 = try self.u32LoadExpr(base);
                            return allocPrint(
                                self.gpa,
                                "(({s}) + ({s}) * {d})",
                                .{ ld, idx, el.size },
                            );
                        }
                    }
                    const ld: []const u8 = try self.u32LoadExpr(base);
                    return allocPrint(
                        self.gpa,
                        "(({s}) + ({s}) * {d})",
                        .{ ld, idx, elemSize(pe) },
                    );
                }
                // inline array of pointers: element address = base + i*4 (the slot
                // that holds the pointer). The element value (the pointer) is read
                // by whatever derefs the result.
                return allocPrint(
                    self.gpa,
                    "(({s}) + ({s}) * 4)",
                    .{ base, idx },
                );
            }
            return allocPrint(
                self.gpa,
                "(({s}) + ({s}) * {d})",
                .{ base, idx, elemSize(fieldElem(f)) },
            );
        }
        return allocPrint(self.gpa, "(({s}) + ({s}) * {d})", .{ base, idx, @as(usize, 4) });
    }

    /// The copy of a whole struct from one heap address to another, as an expression whose value is `dst`. Small
    /// word-aligned structs (handles, slices, Vec2/Vec3/Vec4, f64/u64 wrappers) copy 1..4 u32 words directly instead
    /// of calling `HEAPU8.copyWithin`, avoiding a huge chunk of per-frame bridge CPU time.
    fn structCopy(
        self: *Transpiler,
        dst: []const u8,
        src: []const u8,
        layout: StructLayout,
    ) ![]const u8 {
        if (layout.align_ >= 4) {
            switch (layout.size) {
                4 => return allocPrint(self.gpa, "__copy4({s}, {s})", .{ dst, src }),
                8 => return allocPrint(self.gpa, "__copy8({s}, {s})", .{ dst, src }),
                12 => return allocPrint(self.gpa, "__copy12({s}, {s})", .{ dst, src }),
                16 => return allocPrint(self.gpa, "__copy16({s}, {s})", .{ dst, src }),
                else => {},
            }
        }
        return allocPrint(self.gpa, "__copy({s}, {s}, {d})", .{ dst, src, layout.size });
    }

    /// Emit a store of `rhs` into a struct field at byte address `addr` (a JS
    /// expression string). Scalar fields become a typed-array store; a nested
    /// struct-typed field becomes a byte copy of the field's size (`rhs` is the
    /// source struct's heap offset).
    fn fieldStore(
        self: *Transpiler,
        addr: []const u8,
        f: Field,
        rhs: []const u8,
    ) ![]const u8 {
        if (f.struct_tag) |tag| {
            const alignment: u32 = if (self.structs.get(tag)) |layout| layout.align_ else 1;
            return self.structCopy(addr, rhs, .{ .size = f.size, .fields = &.{}, .align_ = alignment });
        }
        const e = Elem{ .bits = f.bits, .signed = f.signed, .float = f.float };
        const ety = CType{ .kind = if (f.float) .float else .int, .bits = f.bits, .signed = f.signed };
        return allocPrint(self.gpa, "({s})", .{try self.heapStore(e, addr, try self.wrap(rhs, ety))});
    }

    /// Emit a load of a struct field at byte address `addr`. A scalar field is a
    /// typed-array load; a nested struct-typed field evaluates to its address
    /// (struct values ARE heap offsets in this model).
    fn fieldLoad(
        self: *Transpiler,
        addr: []const u8,
        f: Field,
    ) ![]const u8 {
        if (f.struct_tag != null) {
            return allocPrint(self.gpa, "({s})", .{addr});
        }
        const e = Elem{ .bits = f.bits, .signed = f.signed, .float = f.float };
        return self.heapLoad(e, addr);
    }

    /// Parse a C compound-literal body `{ e0, e1, ... }` (positional, in field
    /// order) for struct `layout`. self.p is at '{'. Allocates a scratch slot,
    /// stores each initializer into its field, and yields the struct's heap
    /// offset via a comma expression `(store0, store1, ..., off)`. Nested struct
    /// fields recurse: their initializer is itself a compound literal yielding an
    /// offset, which fieldStore copies in by value.
    fn parseCompoundLiteral(self: *Transpiler, layout: StructLayout) error{OutOfMemory}![]const u8 {
        const off: u32 = self.allocScratch(layout.size);
        self.expect("{");
        var parts: ArrayList(u8) = .empty;
        try parts.append(self.gpa, '(');
        var fi: usize = 0;
        while (!self.atText("}")) {
            // Choose the target field: a designated initializer `.name = value`
            // (used by optionals/error-unions: `{ .is_null = false, .payload = 42 }`,
            // whose field order differs from the declaration) routes by name;
            // otherwise fall back to positional order.
            var maybe_f: ?Field = null;
            if (self.atText(".") and self.lookahead(1).kind == .ident) {
                const fname: []const u8 = self.lookahead(1).text;
                self.p += 2; // '.' name
                _ = self.consume("="); // designator '='
                for (layout.fields) |lf| {
                    if (eql(u8, lf.name, fname)) {
                        maybe_f = lf;
                        break;
                    }
                }
            } else if (fi < layout.fields.len) {
                maybe_f = layout.fields[fi];
            }
            if (maybe_f) |f| {
                const esize: u32 = @intCast(elemSize(fieldElem(f)));
                const is_array: bool = f.struct_tag == null and f.is_array;
                // an array whose ELEMENTS are structs records struct_tag = the
                // element struct. Distinguish it from a single nested struct field.
                const is_struct_array: bool = f.is_array and f.struct_tag != null and
                    self.structs.contains(f.struct_tag.?);
                if (is_array and self.current().kind == .str) {
                    // array-typed field initialized from a C string literal
                    // (`(struct { u8 array[N]; }){"\005\006..."}`) - the form Zig's
                    // C backend uses for a runtime [N]u8 value. Decode the bytes and
                    // store each at field_offset + j (element size is 1 for u8).
                    const bytes: []u8 = try decodeCString(self.gpa, literalBody(self.current().text));
                    self.p += 1; // consume the string token
                    const elemField = Field{
                        .name = "",
                        .offset = 0,
                        .bits = f.bits,
                        .signed = f.signed,
                        .float = f.float,
                        .size = esize,
                    };
                    var j: u32 = 0;
                    while (j < bytes.len and (j + 1) * esize <= f.size) : (j += 1) {
                        const addr: []u8 = try allocPrint(self.gpa, "{d}", .{off + f.offset + j * esize});
                        const bexpr: []u8 = try allocPrint(self.gpa, "{d}", .{bytes[j]});
                        const store: []const u8 = try self.fieldStore(addr, elemField, bexpr);
                        try parts.appendSlice(self.gpa, store);
                        try parts.appendSlice(self.gpa, ", ");
                    }
                } else if (is_array and self.atText("{")) {
                    // array-typed field initialized with a nested brace `{e0, e1, ...}`
                    // (SIMD vectors: `(struct {f32 array[N];}){{...}}`). Store each
                    // element at field_offset + j*element_size.
                    self.expect("{");
                    const elemField = Field{
                        .name = "",
                        .offset = 0,
                        .bits = f.bits,
                        .signed = f.signed,
                        .float = f.float,
                        .size = esize,
                    };
                    var j: u32 = 0;
                    while (!self.atText("}")) {
                        const e: []const u8 = try self.parseAssign();
                        const addr: []u8 = try allocPrint(
                            self.gpa,
                            "{d}",
                            .{off + f.offset + j * esize},
                        );
                        const store: []const u8 = try self.fieldStore(addr, elemField, e);
                        try parts.appendSlice(self.gpa, store);
                        try parts.appendSlice(self.gpa, ", ");
                        j += 1;
                        if (self.atText(",")) {
                            self.p += 1;
                        } else {
                            break;
                        }
                    }
                    self.expect("}");
                } else if (is_struct_array and self.atText("{")) {
                    // array of STRUCTS (`(struct { P array[N]; }){{ {..}, ... }}`):
                    // iterate the N nested struct literals, building each at its
                    // own scratch then copying it into element slot j.
                    const nl: StructLayout = self.structs.get(f.struct_tag.?).?;
                    const es: u32 = nl.size;
                    self.expect("{");
                    var j: u32 = 0;
                    while (!self.atText("}")) {
                        const nested: []const u8 = try self.parseCompoundLiteral(nl);
                        const slot: []const u8 = try allocPrint(self.gpa, "{d}", .{off + f.offset + j * es});
                        const cp: []const u8 = try self.structCopy(slot, nested, nl);
                        try parts.appendSlice(self.gpa, cp);
                        try parts.appendSlice(self.gpa, ", ");
                        j += 1;
                        if (self.atText(",")) {
                            self.p += 1;
                        } else {
                            break;
                        }
                    }
                    self.expect("}");
                } else if (f.struct_tag != null and self.atText("{")) {
                    // struct/union-typed field initialized with a nested brace
                    // (`.payload = { .circle = val }`): build the nested aggregate
                    // at its own scratch slot, then copy it into this field.
                    if (self.structs.get(f.struct_tag.?)) |nl| {
                        const nested: []const u8 = try self.parseCompoundLiteral(nl);
                        const addr: []u8 = try allocPrint(self.gpa, "{d}", .{off + f.offset});
                        const store: []const u8 = try self.fieldStore(addr, f, nested);
                        try parts.appendSlice(self.gpa, store);
                        try parts.appendSlice(self.gpa, ", ");
                    } else {
                        _ = try self.parseAssign();
                    }
                } else {
                    const expr: []const u8 = try self.parseAssign();
                    const addr: []u8 = try allocPrint(self.gpa, "{d}", .{off + f.offset});
                    const store: []const u8 = try self.fieldStore(addr, f, expr);
                    try parts.appendSlice(self.gpa, store);
                    try parts.appendSlice(self.gpa, ", ");
                }
            } else {
                // An element with no field to go to: a designator the layout lacks, or one element too many.
                self.noteUnmodeledAt(self.p, "a compound literal element with no field of its struct to initialize");
                _ = try self.parseAssign();
            }
            fi += 1;
            if (self.atText(",")) {
                self.p += 1;
            } else {
                break;
            }
        }
        self.expect("}");
        const tail: []u8 = try allocPrint(self.gpa, "{d})", .{off});
        try parts.appendSlice(self.gpa, tail);
        return parts.items;
    }

    // Parse a `struct|union NAME { ... }` and record its layout in `structs`: each
    // field's byte offset and scalar/struct/array element type, plus the total
    // size. Nested anonymous aggregates (the union payload + tag that tagged unions
    // lower to) get synthetic sub-layouts keyed `<outer>__<field>`. Called from
    // prescanStructLayouts so every layout is known before any body is emitted.
    fn parseStructDef(self: *Transpiler) error{OutOfMemory}!void {
        // at: struct|union <tag> {
        const is_top_union: bool = eql(u8, self.current().text, "union");
        self.p += 1; // 'struct' (or union)
        const tag: []const u8 = self.current().text;
        self.p += 1; // tag
        const brace: usize = self.p; // '{'
        const close: usize = self.matching(brace, "{", "}");
        var i: usize = brace + 1;
        var fields: ArrayList(Field) = .empty;
        var off: u32 = 0;
        var max_sz: u32 = 0; // for a top-level union: largest member size (all at offset 0)
        var struct_align: u32 = 1; // max field alignment -> the struct's own alignment
        while (i < close) {
            // Nested anonymous aggregate field: `union { ... } name;` (tagged
            // unions lower to `struct { union { ... } payload; <tag> tag; }`) or
            // `struct { ... } name;`. The simple `;`-scan below can't handle the
            // members' internal `;`, so consume the whole aggregate here: build a
            // synthetic layout for it (union members all at offset 0; struct
            // members sequential) keyed by `<outer>__<field>`, and add one field
            // pointing at it.
            if ((eql(u8, self.toks[i].text, "union") or eql(u8, self.toks[i].text, "struct")) and
                i + 1 < close and eql(u8, self.toks[i + 1].text, "{"))
            {
                const is_union: bool = eql(u8, self.toks[i].text, "union");
                const abrace: usize = i + 1;
                const aclose: usize = self.matching(abrace, "{", "}");
                var subs: ArrayList(Field) = .empty;
                var sub_off: u32 = 0;
                var sub_max: u32 = 0;
                var agg_align: u32 = 1; // max member alignment -> the aggregate's alignment
                var m: usize = abrace + 1;
                while (m < aclose) {
                    const ms: usize = m;
                    while (m < aclose and !eql(u8, self.toks[m].text, ";")) {
                        m += 1;
                    }
                    const mseg: []const Token = self.toks[ms..m];
                    m += 1;
                    if (mseg.len < 2) {
                        continue;
                    }
                    var snk: ?usize = null;
                    var sk: usize = mseg.len;
                    while (sk > 0) {
                        sk -= 1;
                        if (mseg[sk].kind == .ident and
                            !isTypeQualifierOrSpecifier(mseg[sk].text))
                        {
                            snk = sk;
                            break;
                        }
                    }
                    const mk: usize = snk orelse continue;
                    const mty: CType = tyFromSpecifiers(mseg[0..mk]);
                    const mnested: ?[]const u8 =
                        if (mty.kind != .ptr) structTypeNameOf(mseg[0..mk]) else null;
                    const msize: u32 = blk: {
                        if (mnested) |nt| {
                            if (self.structs.get(nt)) |nl| {
                                break :blk nl.size;
                            }
                        }
                        break :blk switch (mty.kind) {
                            .ptr => 4,
                            .float => if (mty.bits == 64) 8 else 4,
                            .boolean => 1,
                            .int => @intCast(@max(1, mty.bits / 8)),
                            else => 4,
                        };
                    };
                    const malign: u32 = if (mnested) |nt|
                        (if (self.structs.get(nt)) |nl| nl.align_ else 4)
                    else
                        msize;
                    agg_align = @max(agg_align, malign);
                    const soff: u32 = if (is_union) 0 else alignForward(u32, sub_off, malign);
                    try subs.append(self.gpa, .{
                        .name = mseg[mk].text,
                        .offset = soff,
                        .bits = if (mty.kind == .ptr) 32 else mty.bits,
                        .signed = mty.signed,
                        .float = mty.kind == .float,
                        .struct_tag = mnested,
                        .size = msize,
                    });
                    if (is_union) {
                        sub_max = @max(sub_max, msize);
                    } else {
                        sub_off = soff + msize;
                    }
                }
                const agg_size: u32 = alignForward(u32, if (is_union) sub_max else sub_off, agg_align);
                // the field name follows the closing brace: `} name ;`
                i = aclose + 1;
                if (i < close and self.toks[i].kind == .ident) {
                    const fname: []const u8 = self.toks[i].text;
                    i += 1;
                    while (i < close and !eql(u8, self.toks[i].text, ";")) {
                        i += 1;
                    }
                    i += 1; // past ';'
                    const stag: []u8 = try allocPrint(self.gpa, "{s}__{s}", .{ tag, fname });
                    try self.structs.put(
                        self.gpa,
                        stag,
                        .{ .size = agg_size, .fields = try subs.toOwnedSlice(self.gpa), .align_ = agg_align },
                    );
                    struct_align = @max(struct_align, agg_align);
                    const foff: u32 = if (is_top_union) 0 else alignForward(u32, off, agg_align);
                    try fields.append(
                        self.gpa,
                        .{
                            .name = fname,
                            .offset = foff,
                            .bits = 0,
                            .signed = false,
                            .float = false,
                            .struct_tag = stag,
                            .size = agg_size,
                        },
                    );
                    if (is_top_union) {
                        max_sz = @max(max_sz, agg_size);
                    } else {
                        off = foff + agg_size;
                    }
                }
                continue;
            }
            // one member: <specifiers/*> <name> ;   (skip bitfields/arrays/nested)
            const seg_start: usize = i;
            while (i < close and !eql(u8, self.toks[i].text, ";")) {
                i += 1;
            }
            const seg: []const Token = self.toks[seg_start..i];
            i += 1; // past ';'
            if (seg.len < 2) {
                continue;
            }
            // name = last ident; type = the rest
            var name_k: ?usize = null;
            var k: usize = seg.len;
            while (k > 0) {
                k -= 1;
                if (seg[k].kind == .ident and !isTypeQualifierOrSpecifier(seg[k].text)) {
                    name_k = k;
                    break;
                }
            }
            const nk: usize = name_k orelse continue;
            var fty: CType = tyFromSpecifiers(seg[0..nk]);
            // Resolve a bitpack-struct `bitpack__...` element to its real byte width.
            // A bitpack struct is modelled as one uN word and accessed via __ld*64/
            // __st64 (an 8-byte op for the u64 case), so the field - and the stride
            // of any array of it - MUST match that width. tyFromSpecifiers is a free
            // fn and can't see the alias tables, so it would default it to a 32-bit
            // int and an array of an 8-byte bitpack struct would stride by 4, its
            // elements overlapping. (Enum-tag aliases are intentionally NOT resolved
            // here: their field access goes through the 4-byte cast-pointer store
            // path, so a 4-byte slot stays self-consistent.)
            for (seg[0..nk]) |st| {
                if (st.kind == .ident) {
                    if (self.bitpack_sizes.get(st.text)) |bsz| {
                        fty = .{ .kind = .int, .bits = @intCast(bsz * 8), .signed = false };
                        break;
                    }
                }
            }
            // For an ARRAY WRAPPER (`arr_N_<enumTag>`), an enum-tag alias element
            // MUST be sized at its REAL width. The element store strides by that
            // width (the global's array_elems resolves the alias), so sizing it at
            // the default 4 here makes the whole-array struct copy + read use a
            // 4-byte stride that disagrees with the 1-byte store - an `enum(u8)`
            // array reads back garbage and a `switch` on it hits `unreachable`.
            // (A USER struct's scalar enum field keeps the 4-byte slot, which its
            // cast-pointer field access relies on - see the note above; hence this
            // is gated on the synthetic array-wrapper tag only.)
            if (looksLikeArrayWrapper(tag)) {
                for (seg[0..nk]) |st| {
                    if (st.kind == .ident) {
                        if (self.type_aliases.get(st.text)) |aty| {
                            fty = aty;
                            break;
                        }
                    }
                }
            }
            // A POINTER/slice field whose pointee is an enum-tag alias (`[]enum(u8)`
            // -> a `{ enumTag* ptr; usize len; }`): its pointee element MUST be sized
            // at the enum's real width. tyFromSpecifiers can't see the alias tables,
            // so it leaves the pointee a default 4-byte int; a `slice.ptr[i]` read
            // would then stride by 4 over 1-byte-packed enum storage (the slice ptr
            // itself is built with the correct 1-byte stride), reading wrong elements.
            // Resolve fty.elem here so ptr_elem (set below) matches the storage.
            if (fty.kind == .ptr) {
                for (seg[0..nk]) |st| {
                    if (st.kind == .ident) {
                        if (self.bitpack_sizes.contains(st.text)) {
                            break; // bitpack struct: own handling
                        }
                        if (self.type_aliases.get(st.text)) |aty| {
                            if (aty.kind == .int or aty.kind == .float or aty.kind == .boolean) {
                                fty.elem = .{ .bits = aty.bits, .signed = aty.signed, .float = aty.kind == .float };
                            }
                            break;
                        }
                    }
                }
            }
            // A struct-typed (nested) field: size and align by the nested
            // struct's already-parsed layout. The C backend defines inner
            // structs before outer ones, so the tag is in `structs` by now.
            // For the synthetic array wrappers (`arr_N_...`) a member that is
            // itself a wrapper (`arr_M_T`, `vec_M_T`) is a real nested struct and
            // must be sized as one, so `[N][M]` / `[N]Vec` get the right element
            // stride. For user structs we keep the original behavior (a `[N]T`
            // member stays a flat array field) to avoid disturbing their layout.
            const wrapper: bool = looksLikeArrayWrapper(tag);
            const nested_tag: ?[]const u8 = blk: {
                if (fty.kind == .ptr) {
                    break :blk null;
                }
                // Members of a synthetic array wrapper (a `[N][M]` / `[N]Vec`
                // row) are real nested structs.
                if (wrapper) {
                    break :blk structTypeNameOf(seg[0..nk]);
                }
                // arr-of-struct wrappers and plain nested structs.
                if (structTagOf(self, seg[0..nk])) |t| {
                    break :blk t;
                }
                // A USER struct's `[N]scalar` member is, in the C backend, also a
                // nested array-wrapper struct accessed as `s.field.array[i]` - so
                // it must be sized and tagged as a nested struct (otherwise it is
                // mis-sized, the following field's offset is wrong, and a
                // runtime-indexed `s.field[i]` crashes). Gate on the type really
                // being a wrapper: a registered struct with an `array` member.
                const tn: []const u8 = structTypeNameOf(seg[0..nk]) orelse break :blk null;
                if (self.structs.get(tn)) |layout2| {
                    for (layout2.fields) |lf| {
                        if (eql(u8, lf.name, "array")) {
                            break :blk tn;
                        }
                    }
                }
                break :blk null;
            };
            // A field's type must be one this converter can size: a pointer, a struct with a known layout, or words
            // it knows (`isTypeWord`). Any other would be laid out as a 4-byte int, putting every later field of the
            // struct at a wrong offset.
            if (fty.kind != .ptr and !self.isSizedFieldType(seg[0..nk], nested_tag)) {
                self.noteUnmodeledAt(seg_start, "a struct field of a type c2js does not know how to size");
            }
            const fsize: u32 = blk: {
                if (nested_tag) |ntag| {
                    if (self.structs.get(ntag)) |nl| {
                        break :blk nl.size;
                    }
                }
                break :blk switch (fty.kind) {
                    .ptr => 4,
                    .float => if (fty.bits == 64) 8 else 4,
                    .boolean => 1,
                    .int => @intCast(@max(1, fty.bits / 8)),
                    else => 4,
                };
            };
            // Field alignment: a scalar aligns to its size (1/2/4/8 -> so an f64 /
            // i64 field forces 8); a nested struct aligns to its OWN computed
            // alignment (an inner struct containing an f64 needs 8, not 4). An
            // array field aligns to its element (fsize is the single-element size
            // here; arr_count is multiplied into .size only). Getting this wrong
            // silently mis-offsets the field AND (via the struct's max alignment)
            // mis-strides arrays of the struct.
            const al: u32 = if (nested_tag) |nt|
                (if (self.structs.get(nt)) |nl| nl.align_ else 4)
            else
                fsize;
            struct_align = @max(struct_align, al);
            const foff: u32 = if (is_top_union) 0 else alignForward(u32, off, al);
            // Array field: `<type> <name> [ N ]` (SIMD vectors lower to
            // `struct { f32 array[N]; }`). The element keeps fty's bits/float so
            // element addresses can be computed at `&v.field[i]`; the field's
            // total size is element_size * N.
            const is_array: bool = nk + 2 < seg.len and eql(u8, seg[nk + 1].text, "[") and
                seg[nk + 2].kind == .number;
            const arr_count: u32 = if (is_array) parseInt(u32, seg[nk + 2].text, 10) catch 1 else 1;
            try fields.append(self.gpa, .{
                .name = seg[nk].text,
                .offset = foff,
                .bits = if (fty.kind == .ptr) 32 else fty.bits,
                .signed = fty.signed,
                .float = fty.kind == .float,
                .struct_tag = nested_tag,
                .size = fsize * arr_count,
                .ptr_elem = if (fty.kind == .ptr) fty.elem else null,
                .is_array = is_array,
            });
            if (is_top_union) {
                max_sz = @max(max_sz, fsize * arr_count);
            } else {
                off = foff + fsize * arr_count;
            }
        }
        // A struct's size is a multiple of its alignment (Zig/C _Alignof), so an
        // array of it strides by the padded size - not the unpadded field span.
        const total: u32 = alignForward(u32, if (is_top_union) max_sz else off, struct_align);
        try self.structs.put(
            self.gpa,
            tag,
            .{ .size = total, .fields = try fields.toOwnedSlice(self.gpa), .align_ = struct_align },
        );
    }

    // STAGE 3 dispatcher, one call per top-level construct (run loops on it). A
    // `struct|union NAME {` definition is recorded then skipped; a real function
    // definition (signature followed by `{`) goes to emitFunction; everything else
    // - prototypes, typedefs, dead builtin_* data - is skipped tolerantly via
    // skipDecl. The C backend never nests definitions, so this stays flat.
    fn parseTopLevel(self: *Transpiler) error{OutOfMemory}!void {
        while (self.consume(";")) {}
        if (self.current().kind == .eof) {
            return;
        }

        // struct/union <tag> { ... }  -> record layout, then skip the decl
        if ((self.isKw("struct") or self.isKw("union")) and
            self.lookahead(1).kind == .ident and
            eql(u8, self.lookahead(2).text, "{"))
        {
            try self.parseStructDef();
            self.skipDecl();
            return;
        }

        if (self.findFuncSig()) |sig| {
            const after_rparen: Token = if (sig.rparen + 1 < self.toks.len)
                self.toks[sig.rparen + 1]
            else
                .{ .kind = .eof, .text = "" };
            if (eql(u8, after_rparen.text, "{")) {
                try self.emitFunction(sig);
                return;
            }
        }
        self.skipDecl();
    }

    // Turn ONE C function into ONE JS function - the per-function heart of stages
    // 3+4. Steps: clear last function's scratch; register params (a struct-VALUE
    // param arrives as a heap offset, so it's tracked as a struct var); parse the
    // body into a Stmt tree; lower that to a flat FlowOp list (flatten); then render it
    // with emitBody (straight-line, or the trampoline if it has gotos/labels). C
    // temp names (t0,t1,...) get one `let` apiece up front since JS scoping differs.
    fn emitFunction(self: *Transpiler, sig: FuncSig) error{OutOfMemory}!void {
        self.vars.clearRetainingCapacity();
        self.fn_ptr_vars.clearRetainingCapacity();
        self.locals.clearRetainingCapacity();
        self.brk_stack.clearRetainingCapacity();
        self.cont_stack.clearRetainingCapacity();
        self.addr_local_collapse = false;
        // Drop the previous function's local-array/struct scratch registrations
        // so their temp names (t0, t1, ...) don't leak into this function's
        // namespace (a later t1 must not inherit an earlier t1's struct-ness).
        for (self.local_array_names.items) |nm| {
            _ = self.globals.remove(nm);
            _ = self.array_elems.remove(nm);
            _ = self.struct_vars.remove(nm);
            _ = self.struct_ptrs.remove(nm);
            _ = self.pp_struct_ptrs.remove(nm);
            _ = self.pp_load.remove(nm);
            _ = self.fn_ptr_vars.remove(nm);
        }
        self.local_array_names.clearRetainingCapacity();
        self.addr_taken.clearRetainingCapacity();
        self.scalar_slots.clearRetainingCapacity();
        self.frame_off.clearRetainingCapacity();
        self.frame_size = 0;

        const return_specifiers: []const Token = self.toks[self.p..sig.name_idx];
        self.ret_ty = self.withWideAlias(return_specifiers, tyFromSpecifiers(return_specifiers));
        const name: []const u8 = self.applyDefine(self.toks[sig.name_idx].text);
        self.cur_fn = self.toks[sig.name_idx].text;

        // params
        var pnames: ArrayList([]const u8) = .empty;
        {
            var i: usize = sig.lparen + 1;
            const end: usize = sig.rparen;
            while (i < end) {
                const seg_start: usize = i;
                var depth: usize = 0;
                while (i < end) : (i += 1) {
                    const tx: []const u8 = self.toks[i].text;
                    if (eql(u8, tx, "(") or eql(u8, tx, "[")) {
                        depth += 1;
                    }
                    if (eql(u8, tx, ")") or eql(u8, tx, "]")) {
                        depth -= 1;
                    }
                    if (eql(u8, tx, ",") and depth == 0) {
                        break;
                    }
                }
                const seg: []const Token = self.toks[seg_start..i];
                i += 1; // step past ',' or end
                if (seg.len == 0) {
                    continue;
                }
                if (seg.len == 1 and eql(u8, seg[0].text, "void")) {
                    continue;
                }
                var name_k: ?usize = null;
                var k: usize = seg.len;
                while (k > 0) {
                    k -= 1;
                    if (seg[k].kind == .ident and !isTypeQualifierOrSpecifier(seg[k].text)) {
                        name_k = k;
                        break;
                    }
                }
                const pname: []const u8 = if (name_k) |nk| seg[nk].text else "a";
                const pspecs: []const Token = if (name_k) |nk| seg[0..nk] else seg;
                const pty: CType = self.withWideAlias(pspecs, tyFromSpecifiers(pspecs));
                try self.vars.put(self.gpa, pname, .{ .ty = pty });
                // Function-pointer parameter: `RET (*name)(params)` (a callback).
                // `name` holds a __FTABLE index, so calling it inside the body
                // dispatches through the table like any other fn-ptr value.
                {
                    var j: usize = 0;
                    while (j + 1 < seg.len) : (j += 1) {
                        if (eql(u8, seg[j].text, "(") and eql(u8, seg[j + 1].text, "*")) {
                            var stars: usize = 0;
                            var q: usize = j + 1;
                            while (q < seg.len and eql(u8, seg[q].text, "*")) : (q += 1) {
                                stars += 1;
                            }
                            if (stars == 1) {
                                try self.fn_ptr_vars.put(self.gpa, pname, {});
                            }
                            break;
                        }
                    }
                }
                // A struct-value param arrives as a heap offset (caller passed a
                // pointer-by-value); track it so &p.field and p.field resolve.
                if (structPtrTagOf(self, pspecs)) |tag| {
                    try self.struct_ptrs.put(self.gpa, pname, tag);
                    if (countStars(pspecs) >= 2) {
                        try self.pp_struct_ptrs.put(self.gpa, pname, {});
                        try self.pp_load.put(self.gpa, pname, {}); // a pp param holds a real heap address
                    }
                    try self.local_array_names.append(self.gpa, pname);
                } else if (structTagOf(self, pspecs)) |tag| {
                    try self.struct_ptrs.put(self.gpa, pname, tag); // value-as-offset behaves like a ptr
                    // Also a struct var: the param's JS value is its heap offset, so
                    // direct `p.field` / `p.array[i]` access resolves with the
                    // variable as the base address (it isn't in `globals`).
                    try self.struct_vars.put(self.gpa, pname, tag);
                    try self.local_array_names.append(self.gpa, pname);
                }
                try pnames.append(self.gpa, pname);
            }
        }

        // parse body into AST (populates self.locals + self.vars), then lower
        self.p = sig.rparen + 1; // points at `{`
        // Pre-scan the body for bare `&IDENT` (address-of a local) so the decl
        // handler can heap-back address-taken SCALAR locals - the same backing
        // aggregates already get. Conservative to avoid false positives: only a
        // UNARY `&` (preceded by `(` `,` `=` `return`, never an operand, so binary
        // `a & b` is excluded) and only when IDENT is NOT followed by `.`/`[`/`->`
        // (those are `&x.f`/`&x[i]`/`&x->f`, resolved by their own paths). Over-
        // collection is harmless: the decl filter heap-backs only scalar locals.
        {
            const bstart: usize = sig.rparen + 1;
            const bend: usize = self.matching(bstart, "{", "}");
            var i: usize = bstart + 1;
            while (i + 1 < bend) : (i += 1) {
                if (!eql(u8, self.toks[i].text, "&")) {
                    continue;
                }
                const prev: []const u8 = self.toks[i - 1].text;
                const unary: bool = eql(u8, prev, "(") or eql(u8, prev, ",") or
                    eql(u8, prev, "=") or eql(u8, prev, "return") or
                    // a pointer-cast close: `(T *)&x` - the C backend's form for
                    // address-of with a cast (`@ptrCast(&x)`, `&union.field`, a
                    // `[*]`/`*anyopaque` pointer). `*)` before `&` is unambiguous:
                    // a binary `(expr) & y` never has `*` immediately before `)`.
                    (eql(u8, prev, ")") and i >= 2 and eql(u8, self.toks[i - 2].text, "*"));
                if (!unary) {
                    continue;
                }
                if (self.toks[i + 1].kind != .ident) {
                    continue;
                }
                const after: []const u8 = if (i + 2 < bend) self.toks[i + 2].text else ";";
                if (eql(u8, after, ".") or eql(u8, after, "[") or eql(u8, after, "->")) {
                    continue;
                }
                // Skip `&x` inside the bitcast/copy idioms - `memcpy(&a,&b,n)`,
                // `memmove`, `memset(&a,...)` - which the transpiler already lowers
                // specially; those temps are plain SSA values, not out-parameters.
                if (self.enclosingCallName(i)) |cn| {
                    if (eql(u8, cn, "memcpy") or eql(u8, cn, "memmove") or eql(u8, cn, "memset")) {
                        continue;
                    }
                }
                try self.addr_taken.put(self.gpa, self.toks[i + 1].text, {});
            }
        }
        const body: []const Stmt = try self.parseBlock();
        var ops: ArrayList(FlowOp) = .empty;
        try self.flatten(body, &ops);

        // emit
        try self.print("function {s}(", .{name});
        for (pnames.items, 0..) |pn, idx| {
            if (idx != 0) {
                try self.emit(", ");
            }
            try self.emit(pn);
        }
        try self.emit(") {\n");

        if (self.locals.items.len > 0) {
            // The C backend reuses temp names (t0, t2, ...) across disjoint blocks,
            // sometimes with different C types. JS `let` is function-scoped, so emit
            // each unique name once (all temps are zero/false-initialized before
            // use, so a single declaration is safe regardless of original type).
            var seen: StringHashMap(void) = .empty;
            var first: bool = true;
            for (self.locals.items) |lc| {
                if (seen.contains(lc.name)) {
                    continue;
                }
                try seen.put(self.gpa, lc.name, {});
                if (first) {
                    try self.emit("  let ");
                    first = false;
                } else {
                    try self.emit(", ");
                }
                try self.print("{s} = {s}", .{ lc.name, lc.dflt });
            }
            if (!first) {
                try self.emit(";\n");
            }
        }

        // Shadow-stack prologue/epilogue: only for a recursive function that has
        // address-taken locals (frame_size > 0). Bump __SP down by the frame, expose
        // the frame base as __fp (locals resolve to __fp + offset), and restore __SP
        // on every exit via `finally` - so recursion gets a fresh frame per call while
        // non-recursive functions keep the zero-overhead static slots untouched.
        const has_frame: bool = self.frame_size > 0 and self.recursive_fns.contains(self.cur_fn);
        if (has_frame) {
            self.uses_shadow_stack = true;
            try self.print("  __SP -= {d}; const __fp = __SP;\n", .{self.frame_size});
            try self.print("  try {{ if (__fp < __STACK_END) __panic(\"the stack is full\");\n", .{});
        }
        try self.emitBody(ops.items);
        if (has_frame) {
            try self.print("  }} finally {{ __SP += {d}; }}\n", .{self.frame_size});
        }
        try self.emit("}\n\n");
    }

    // ------------------------------------------------------------------------
    // Statement parsing -> AST
    // ------------------------------------------------------------------------
    fn parseBlock(self: *Transpiler) error{OutOfMemory}![]const Stmt {
        self.expect("{");
        var list: ArrayList(Stmt) = .empty;
        while (self.current().kind != .eof and !self.atText("}")) {
            try list.append(self.gpa, try self.parseStmt());
        }
        self.expect("}");
        return list.toOwnedSlice(self.gpa);
    }

    // Parse either a `{...}` block or a single statement, always handing back a Stmt
    // slice - lets if/while/for bodies be treated uniformly whether braced or not.
    fn parseStmtAsBlock(self: *Transpiler) error{OutOfMemory}![]const Stmt {
        if (self.atText("{")) {
            return self.parseBlock();
        }
        var list: ArrayList(Stmt) = .empty;
        try list.append(self.gpa, try self.parseStmt());
        return list.toOwnedSlice(self.gpa);
    }

    // Quick lookahead: does the current token start a declaration? True for a type
    // keyword/qualifier or a known typedef name. Disambiguates `TYPE x;` from an
    // ordinary expression statement.
    fn looksLikeDecl(self: *Transpiler) bool {
        const t: Token = self.current();
        if (t.kind != .ident) {
            return false;
        }
        return isTypeQualifierOrSpecifier(t.text) or self.typedefs.contains(t.text);
    }

    // Parse ONE C statement into a Stmt node - the recursive-descent core of stage
    // 3. Handles blocks, declarations, labels, if/while/for/switch/do, break/
    // continue/goto/return, and otherwise falls back to an expression statement.
    // The Stmt tree it grows is what flatten lowers next; every node stashes its C
    // source line so the map survives lowering.
    fn parseStmt(self: *Transpiler) error{OutOfMemory}!Stmt {
        const t: Token = self.current();
        const sline: u32 = t.line; // C source line for this statement (for the source map)

        if (self.atText("{")) {
            return .{ .block = try self.parseBlock() };
        }
        if (self.consume(";")) {
            return .empty;
        }

        // label:  IDENT ':'  (case/default only occur inside switch)
        if (t.kind == .ident and
            !eql(u8, t.text, "default") and
            !eql(u8, t.text, "case") and
            eql(u8, self.lookahead(1).text, ":"))
        {
            self.p += 2;
            return .{ .label = self.applyDefine(t.text) };
        }

        if (self.isKw("return")) {
            self.p += 1;
            if (self.consume(";")) {
                return .{ .ret = .{ .val = null, .src = sline } };
            }
            const e: []const u8 = try self.parseExpr();
            self.expect(";");
            return .{ .ret = .{ .val = try self.wrap(e, self.ret_ty), .src = sline } };
        }
        if (self.isKw("goto")) {
            self.p += 1;
            const target: []const u8 = self.applyDefine(self.current().text);
            self.p += 1;
            self.expect(";");
            return .{ .goto = target };
        }
        if (self.isKw("break")) {
            self.p += 1;
            self.expect(";");
            return .brk;
        }
        if (self.isKw("continue")) {
            self.p += 1;
            self.expect(";");
            return .cont;
        }
        if (self.isKw("if")) {
            self.p += 1;
            self.expect("(");
            const c: []const u8 = try self.parseExpr();
            self.expect(")");
            const then: []const Stmt = try self.parseStmtAsBlock();
            var els: ?[]const Stmt = null;
            if (self.isKw("else")) {
                self.p += 1;
                els = try self.parseStmtAsBlock();
            }
            return .{ .if_ = .{ .cond = c, .then = then, .els = els } };
        }
        if (self.isKw("while")) {
            self.p += 1;
            self.expect("(");
            const c: []const u8 = try self.parseExpr();
            self.expect(")");
            const body: []const Stmt = try self.parseStmtAsBlock();
            return .{ .while_ = .{ .cond = c, .body = body } };
        }
        if (self.isKw("for")) {
            self.p += 1;
            self.expect("(");
            var init_s: ?[]const u8 = null;
            if (!self.atText(";")) {
                if (self.looksLikeDecl()) {
                    if (try self.parseDeclInner()) |asg| {
                        init_s = asg;
                    }
                } else {
                    init_s = try self.parseExpr();
                }
            }
            self.expect(";");
            var cond_s: ?[]const u8 = null;
            if (!self.atText(";")) {
                cond_s = try self.parseExpr();
            }
            self.expect(";");
            var step_s: ?[]const u8 = null;
            if (!self.atText(")")) {
                step_s = try self.parseExpr();
            }
            self.expect(")");
            const body: []const Stmt = try self.parseStmtAsBlock();
            return .{ .for_ = .{ .init = init_s, .cond = cond_s, .step = step_s, .body = body } };
        }
        if (self.isKw("switch")) {
            self.p += 1;
            self.expect("(");
            const e: []const u8 = try self.parseExpr();
            self.expect(")");
            self.expect("{");
            var cases: ArrayList(Case) = .empty;
            while (self.current().kind != .eof and !self.atText("}")) {
                var value: ?[]const u8 = null;
                if (self.consume("case")) {
                    value = try self.parseExpr();
                    self.expect(":");
                } else if (self.consume("default")) {
                    self.expect(":");
                    value = null;
                } else {
                    self.p += 1;
                    continue;
                }
                var cbody: ArrayList(Stmt) = .empty;
                while (self.current().kind != .eof and !self.atText("}") and
                    !self.atText("case") and !self.atText("default"))
                {
                    try cbody.append(self.gpa, try self.parseStmt());
                }
                try cases.append(
                    self.gpa,
                    .{ .value = value, .body = try cbody.toOwnedSlice(self.gpa) },
                );
            }
            self.expect("}");
            return .{ .switch_ = .{ .expr = e, .cases = try cases.toOwnedSlice(self.gpa) } };
        }
        if (self.looksLikeDecl()) {
            if (try self.parseDeclInner()) |asg| {
                return .{ .raw = .{ .text = asg, .src = sline } };
            }
            return .empty;
        }
        const e: []const u8 = try self.parseExpr();
        self.expect(";");
        return .{ .raw = .{ .text = e, .src = sline } };
    }

    /// Parse a declaration; register the var + hoist it. Returns an assignment
    /// string if there was an initializer, else null (hoist only).
    fn parseDeclInner(self: *Transpiler) error{OutOfMemory}!?[]const u8 {
        const start: usize = self.p;
        while (true) {
            const tk: Token = self.current();
            if (eql(u8, tk.text, "*")) {
                self.p += 1;
                continue;
            }
            if (tk.kind == .ident and isTypeQualifierOrSpecifier(tk.text)) {
                self.p += 1;
                const kw = eql(u8, tk.text, "struct") or eql(u8, tk.text, "union") or
                    eql(u8, tk.text, "enum");
                if (kw and self.current().kind == .ident) {
                    self.p += 1; // struct/union/enum tag
                }
                continue;
            }
            // a typedef name in type position (e.g. an enum tag type) - consume it
            // as the type, leaving the following identifier as the variable name.
            // Accept a following `*` too: `TYPEDEF *name;` is a pointer declaration
            // (C reads `alias * name;` as declaring `name`, not a multiply), and
            // without this the typedef name was mistaken for the variable.
            if (tk.kind == .ident and self.typedefs.contains(tk.text) and
                (self.lookahead(1).kind == .ident or eql(u8, self.lookahead(1).text, "*")))
            {
                self.p += 1;
                continue;
            }
            break;
        }
        const specs: []const Token = self.toks[start..self.p];
        var ty: CType = self.withWideAlias(specs, tyFromSpecifiers(specs));
        // Resolve an enum-tag alias pointee to its real width: a deref (`*p`) or
        // index (`p[i]`) of an enum POINTER local must load/stride at the enum's
        // true size (1/2 bytes), not tyFromSpecifiers' default 4-byte int (which
        // would read 4 bytes of a 1-byte enum - e.g. an `*enum(u8)` from a slice).
        // The address math already strides correctly; this fixes the load width.
        if (ty.kind == .ptr) {
            for (specs) |st| {
                if (st.kind == .ident) {
                    if (self.bitpack_sizes.contains(st.text)) {
                        break; // bitpack struct: own handling
                    }
                    if (self.type_aliases.get(st.text)) |aty| {
                        if (aty.kind == .int or aty.kind == .float or aty.kind == .boolean) {
                            ty.elem = .{ .bits = aty.bits, .signed = aty.signed, .float = aty.kind == .float };
                        }
                        break;
                    }
                }
            }
        }

        // Function-pointer declarator: `RET (*name)(args);` or `RET (**name)(args);`.
        // The C backend emits these for fn-ptr locals (e.g. a struct fn-ptr field
        // loaded into a temp). Declare `name` as a plain numeric local - a single-
        // star fn-ptr holds a __FTABLE index (calling it dispatches through the
        // table; tracked in fn_ptr_vars), a double-star holds the heap ADDRESS of
        // such a slot (deref'd with the ordinary 4-byte pointer load/store). Without
        // this the declarator's `(` was mistaken for "no name", leaving `name`
        // undeclared (an implicit global) and the fn-ptr unusable.
        //
        // Qualifiers may sit between the stars: since 0.18.0-dev.1272 the backend
        // declares the address of a const array's element as `RET (*const *name)(args)`
        // (a pointer to a const fn-ptr). They are stepped over and only the stars
        // counted - stopping at the `const` left `name` undeclared again.
        if (self.atText("(") and eql(u8, self.lookahead(1).text, "*")) {
            var stars: usize = 0;
            var q: usize = self.p + 1; // first token after '('
            while (q < self.toks.len) : (q += 1) {
                const declarator_text: []const u8 = self.toks[q].text;
                if (eql(u8, declarator_text, "*")) {
                    stars += 1;
                    continue;
                }
                if (stars > 0 and isPointerQualifier(declarator_text)) {
                    continue;
                }
                break;
            }
            if (q < self.toks.len and self.toks[q].kind == .ident and
                q + 1 < self.toks.len and eql(u8, self.toks[q + 1].text, ")"))
            {
                const fname: []const u8 = self.toks[q].text;
                self.p = q + 2; // consume up to and including ')'
                if (self.atText("(")) { // the parameter list
                    const rp: usize = self.matching(self.p, "(", ")");
                    self.p = rp + 1;
                }
                while (self.current().kind != .eof and !self.atText(";")) {
                    self.p += 1;
                }
                _ = self.consume(";");
                try self.locals.append(self.gpa, .{ .name = fname, .dflt = "0" });
                // pointee is a 4-byte fn-ptr slot (a __FTABLE index), so `(*name)`
                // and `(*name) = idx` use the ordinary 32-bit heap load/store.
                try self.vars.put(self.gpa, fname, .{ .ty = .{
                    .kind = .ptr,
                    .elem = .{ .bits = 32, .signed = false, .float = false },
                } });
                try self.local_array_names.append(self.gpa, fname); // purge per-fn
                if (stars == 1) {
                    try self.fn_ptr_vars.put(self.gpa, fname, {});
                }
                return null;
            }
        }

        const name_tok: Token = self.current();
        if (name_tok.kind != .ident) {
            while (self.current().kind != .eof and !self.atText(";")) {
                self.p += 1;
            }
            _ = self.consume(";");
            return null;
        }
        self.p += 1;
        const name: []const u8 = name_tok.text;

        // Local bitpack-struct value: the C backend lowers a bitpack struct to a
        // single integer typedef (`typedef uint8_t bitpack__...;`), then takes its
        // address and read-modify-writes through the pointer (`&t0`, `(*p) = ...`).
        // So the local needs real backing memory - give it a heap scratch slot and
        // map name -> offset. `&t0` then resolves to the slot (the `&ident` ->
        // globals fallthrough) and the existing pointer-deref + bit-op helpers
        // (zig_shr_u8 / zig_and_u8 / bare `<<`,`|`) do the field packing. The
        // packing was never the issue - only the address-taken scalar local was.
        // A POINTER to a bitpack struct (`bitpack__... const *p`) is NOT a bitpack-struct
        // value - it's a 32-bit address - so it must fall through to the pointer/struct-
        // pointer handling, not be heap-backed as the backing integer.
        for (specs) |sp| {
            if (sp.kind == .ident and countStars(specs) == 0) {
                if (self.bitpack_sizes.get(sp.text)) |sz| {
                    if (sz <= 8) {
                        // <=64-bit bitpack struct: the whole value fits one heap slot and
                        // the field packing the backend emits (`*(&p)` RMW with bare
                        // `<<`,`&`,`|`, plus whole-value `@bitCast` via heapLoad/heapStore)
                        // is exact. For sz>4 the backing is a u64, so it rides the 64-bit
                        // BigInt path: __ldu64/__st64 (two 32-bit words) and BigInt bit-ops
                        // (parseBinary lifts the un-cast shift amount). Treat it like an
                        // address-taken scalar local: one slot that `&p`/the RMW and a
                        // whole-value read or store all reach. A single home is required -
                        // if the read and the store resolved to different locations, a
                        // store could write a JS variable the read never sees, miscompiling
                        // @bitCast of/to a bitpack struct.
                        const off: u32 = self.allocScratch(sz);
                        try self.scalar_slots.put(self.gpa, name, off);
                        try self.addr_taken.put(self.gpa, name, {});
                        try self.vars.put(self.gpa, name, .{ .ty = .{
                            .kind = .int,
                            .bits = @intCast(sz * 8),
                            .signed = false,
                        } });
                        try self.local_array_names.append(self.gpa, name); // purge per-fn
                        _ = self.consume(";");
                        return null;
                    }
                    // >64-bit bitpack struct (u65..u128 backing): needs 128-bit word-split
                    // heap storage (heapLoad/heapStore only model up to 64-bit). Flag it
                    // loudly instead of miscompiling silently.
                    try self.vars.put(self.gpa, name, .{ .ty = .{ .kind = .other } });
                    try self.locals.append(self.gpa, .{ .name = name, .dflt = "0" });
                    _ = self.consume(";");
                    return try allocPrint(
                        self.gpa,
                        "/*?bitpack-struct>64bit: {s} needs 128-bit word-split heap storage*/ 0",
                        .{name},
                    );
                }
            }
        }

        // Struct-pointer local (`struct Tag const *t1;`): track the pointee tag
        // so `&t1->field` resolves to t1 + fieldOffset. The temp itself holds a
        // heap offset (a "pointer" in our model), declared as a normal JS local.
        if (structPtrTagOf(self, specs)) |tag| {
            try self.struct_ptrs.put(self.gpa, name, tag);
            const stars: usize = countStars(specs);
            if (stars >= 2) {
                try self.pp_struct_ptrs.put(self.gpa, name, {});
            }
            try self.local_array_names.append(self.gpa, name); // purge per-fn
            try self.vars.put(self.gpa, name, .{ .ty = .{ .kind = .ptr, .struct_tag = tag } });
            try self.locals.append(self.gpa, .{ .name = name, .dflt = "0" });
            // Address-taken single-star struct pointer (`&t4` ESCAPES - e.g. passed
            // to a helper as `Node **`, or stored where it is loaded back): the
            // pointer VARIABLE itself needs real backing memory so `&t4` is a true
            // slot address and the callee's `*a0` loads the stored pointer. Give it a
            // 4-byte scalar slot (still kept in struct_ptrs so `t4->field` resolves
            // the tag; the chain below loads the pointer value from the slot). Without
            // this `&t4` collapses to t4's value and the callee dereferences garbage.
            // Gated on stars==1: a double-star address-taken local would conflict with
            // the pp_load provenance machinery (rare; left to the xfail ledger).
            if (stars == 1 and self.addr_taken.contains(name)) {
                const off: u32 = self.allocScratch(4);
                try self.scalar_slots.put(self.gpa, name, off);
                if (self.recursive_fns.contains(self.cur_fn)) {
                    try self.frame_off.put(self.gpa, name, self.allocFrame(4));
                }
                const pe: Elem = .{ .bits = 32, .signed = false, .float = false };
                const addrs: []const u8 = try self.scratchBase(name, off);
                if (self.atText("=")) {
                    self.p += 1;
                    self.addr_local_collapse = false;
                    const rhs: []const u8 = try self.parseAssign();
                    _ = self.consume(";");
                    return try allocPrint(self.gpa, "({s})", .{try self.heapStore(pe, addrs, rhs)});
                }
                _ = self.consume(";");
                return null;
            }
            if (self.atText("=")) {
                self.p += 1;
                self.addr_local_collapse = false;
                const rhs: []const u8 = try self.parseAssign();
                try self.notePpProvenance(name);
                _ = self.consume(";");
                return try allocPrint(self.gpa, "({s} = {s})", .{ name, rhs });
            }
            _ = self.consume(";");
            return null;
        }

        // Local fixed-array (`struct arr_N_T t0;`)? It has its address taken
        // (passed to js_string_into, etc.), so it needs real backing memory.
        // Give it a static scratch slot in the heap and record name -> offset so
        // `&t0` and `t0.array[i]` resolve to heap accesses. Single-threaded and
        // non-reentrant through these buffers, so a static slot is safe.
        if (arrayStructInfo(specs)) |info| {
            const off: u32 = self.allocScratch(info.count * info.elem_size);
            try self.globals.put(self.gpa, name, off);
            // Recursive function: also give this array a frame slot so its address is
            // per-call (the consumption sites read frame_off via scratchBase).
            if (self.recursive_fns.contains(self.cur_fn)) {
                try self.frame_off.put(self.gpa, name, self.allocFrame(info.count * info.elem_size));
            }
            try self.array_elems.put(self.gpa, name, info.elem);
            try self.local_array_names.append(self.gpa, name);
            // Also record the wrapper struct tag (the `arr_N_T` struct is in
            // `self.structs`). This lets a struct-value assignment to the whole
            // array - `t0 = (arr_4_i32){{...}}` - go through the byte-copy path
            // in parseAssign and land in this slot, so `&t0` (and a slice built
            // from it) point at the data. Element access `t0.array[i]` still
            // resolves via array_elems, which parsePostfix checks first.
            if (structTypeNameOf(specs)) |atag| {
                if (self.structs.contains(atag)) {
                    try self.struct_vars.put(self.gpa, name, atag);
                }
            }
            // still hoist a (harmless, unused) JS local for the name
            try self.vars.put(self.gpa, name, .{ .ty = .{ .kind = .other } });
            try self.locals.append(self.gpa, .{ .name = name, .dflt = "0" });
            _ = self.consume(";");
            return null;
        }

        // Local struct value (`struct Tag t0;`). Like arrays, its address is
        // taken (`&t0.field`, `&t0` passed by value to helpers), so it needs
        // real backing memory. Give it a heap scratch slot and record the tag so
        // `&t0.field` and struct copies resolve to heap accesses.
        if (structTagOf(self, specs)) |tag| {
            if (self.structs.get(tag)) |layout| {
                const off: u32 = self.allocScratch(layout.size);
                try self.globals.put(self.gpa, name, off);
                // Recursive function: give this struct a per-call frame slot.
                if (self.recursive_fns.contains(self.cur_fn)) {
                    try self.frame_off.put(self.gpa, name, self.allocFrame(layout.size));
                }
                try self.struct_vars.put(self.gpa, name, tag);
                try self.local_array_names.append(self.gpa, name); // purged per-fn like arrays
                try self.vars.put(self.gpa, name, .{ .ty = .{ .kind = .strct, .struct_tag = tag } });
                try self.locals.append(self.gpa, .{ .name = name, .dflt = "0" });
                // optional initializer: `struct Tag t0 = <expr>;` -> struct copy
                if (self.atText("=")) {
                    self.p += 1;
                    const rhs: []const u8 = try self.parseAssign();
                    _ = self.consume(";");
                    // copy `layout.size` bytes from rhs offset to this struct's slot
                    return try self.structCopy(try self.scratchBase(name, off), rhs, layout);
                }
                _ = self.consume(";");
                return null;
            }
        }

        if (self.atText("[") or self.atText("(")) { // arrays / fn-ptr -> milestone 3
            while (self.current().kind != .eof and !self.atText(";")) {
                self.p += 1;
            }
            _ = self.consume(";");
            ty.kind = .other;
            try self.vars.put(self.gpa, name, .{ .ty = ty });
            return null;
        }

        // Address-taken scalar local: `&w` was seen for this name and it's a plain
        // int/float scalar (aggregates handled above). Like an aggregate it needs
        // real backing memory, so `&w` is a true address - reads load and writes
        // store through the heap (heapLoad/heapStore, so 64-bit works too). Only
        // triggers when the pre-scan flagged the name, so functions without any
        // address-taken scalar are completely unaffected.
        if ((ty.kind == .int or ty.kind == .float or ty.kind == .ptr) and self.addr_taken.contains(name)) {
            const e: Elem = .{
                .bits = if (ty.bits == 0) 32 else ty.bits,
                .signed = ty.signed,
                .float = ty.kind == .float,
            };
            const off: u32 = self.allocScratch(@intCast(elemSize(e)));
            try self.scalar_slots.put(self.gpa, name, off);
            // Recursive function: give this address-taken scalar a per-call frame slot.
            if (self.recursive_fns.contains(self.cur_fn)) {
                try self.frame_off.put(self.gpa, name, self.allocFrame(@intCast(elemSize(e))));
            }
            try self.vars.put(self.gpa, name, .{ .ty = ty });
            try self.local_array_names.append(self.gpa, name); // purge per-fn
            const addrs: []const u8 = try self.scratchBase(name, off);
            const init_js: ?[]const u8 = if (self.consume("=")) blk: {
                const init_e: []const u8 = try self.parseExpr();
                break :blk try self.heapStore(e, addrs, try self.wrap(init_e, ty));
            } else null;
            self.expect(";");
            return init_js;
        }

        try self.vars.put(self.gpa, name, .{ .ty = ty });
        const is_bigint: bool = ty.bits == 64 or ty.bits == 128;
        const dflt: []const u8 = if (ty.kind == .boolean) "false" else if (is_bigint) "0n" else "0";
        try self.locals.append(self.gpa, .{ .name = name, .dflt = dflt });

        if (self.consume("=")) {
            const init_e: []const u8 = try self.parseExpr();
            self.expect(";");
            return try allocPrint(self.gpa, "{s} = {s}", .{ name, try self.wrap(init_e, ty) });
        }
        self.expect(";");
        return null;
    }

    // ------------------------------------------------------------------------
    // Lowering: AST -> flat ops (all control flow -> conditional gotos)
    // ------------------------------------------------------------------------
    // STAGE 4a - control-flow lowering. Walk the Stmt tree and append a flat list
    // of Ops (line | ret | label | goto | cgoto). Every if/while/for/switch and
    // every break/continue is rewritten into conditional gotos against fresh labels
    // (break/continue resolve through brk_stack/cont_stack). This collapses our
    // structured statements into the SAME goto currency the C backend already emits
    // - so emitBody downstream has just one shape to render.
    fn flatten(
        self: *Transpiler,
        stmts: []const Stmt,
        out: *ArrayList(FlowOp),
    ) error{OutOfMemory}!void {
        for (stmts) |s| {
            switch (s) {
                .raw => |x| try out.append(
                    self.gpa,
                    .{ .line = .{ .text = x.text, .src = x.src } },
                ),
                .ret => |e| try out.append(self.gpa, .{ .ret = .{ .val = e.val, .src = e.src } }),
                .label => |l| try out.append(self.gpa, .{ .label = l }),
                .goto => |g| try out.append(self.gpa, .{ .goto = g }),
                .empty => {},
                .block => |b| try self.flatten(b, out),
                .brk => try out.append(
                    self.gpa,
                    .{ .goto = self.brk_stack.items[self.brk_stack.items.len - 1] },
                ),
                .cont => try out.append(
                    self.gpa,
                    .{ .goto = self.cont_stack.items[self.cont_stack.items.len - 1] },
                ),
                .if_ => |f| {
                    const ncond: []u8 = try allocPrint(self.gpa, "!({s})", .{f.cond});
                    if (f.els) |els| {
                        const l_else: []const u8 = try self.freshLabel();
                        const l_end: []const u8 = try self.freshLabel();
                        try out.append(
                            self.gpa,
                            .{ .cgoto = .{ .cond = ncond, .target = l_else } },
                        );
                        try self.flatten(f.then, out);
                        try out.append(self.gpa, .{ .goto = l_end });
                        try out.append(self.gpa, .{ .label = l_else });
                        try self.flatten(els, out);
                        try out.append(self.gpa, .{ .label = l_end });
                    } else {
                        const l_end: []const u8 = try self.freshLabel();
                        try out.append(self.gpa, .{ .cgoto = .{ .cond = ncond, .target = l_end } });
                        try self.flatten(f.then, out);
                        try out.append(self.gpa, .{ .label = l_end });
                    }
                },
                .while_ => |w| {
                    const l_top: []const u8 = try self.freshLabel();
                    const l_end: []const u8 = try self.freshLabel();
                    const ncond: []u8 = try allocPrint(self.gpa, "!({s})", .{w.cond});
                    try out.append(self.gpa, .{ .label = l_top });
                    try out.append(self.gpa, .{ .cgoto = .{ .cond = ncond, .target = l_end } });
                    try self.brk_stack.append(self.gpa, l_end);
                    try self.cont_stack.append(self.gpa, l_top);
                    try self.flatten(w.body, out);
                    self.brk_stack.items.len -= 1;
                    self.cont_stack.items.len -= 1;
                    try out.append(self.gpa, .{ .goto = l_top });
                    try out.append(self.gpa, .{ .label = l_end });
                },
                .for_ => |f| {
                    if (f.init) |x| {
                        try out.append(self.gpa, .{ .line = .{ .text = x } });
                    }
                    const l_top: []const u8 = try self.freshLabel();
                    const l_cont: []const u8 = try self.freshLabel();
                    const l_end: []const u8 = try self.freshLabel();
                    try out.append(self.gpa, .{ .label = l_top });
                    if (f.cond) |c| {
                        const ncond: []u8 = try allocPrint(self.gpa, "!({s})", .{c});
                        try out.append(self.gpa, .{ .cgoto = .{ .cond = ncond, .target = l_end } });
                    }
                    try self.brk_stack.append(self.gpa, l_end);
                    try self.cont_stack.append(self.gpa, l_cont);
                    try self.flatten(f.body, out);
                    self.brk_stack.items.len -= 1;
                    self.cont_stack.items.len -= 1;
                    try out.append(self.gpa, .{ .label = l_cont });
                    if (f.step) |x| {
                        try out.append(self.gpa, .{ .line = .{ .text = x } });
                    }
                    try out.append(self.gpa, .{ .goto = l_top });
                    try out.append(self.gpa, .{ .label = l_end });
                },
                .switch_ => |sw| {
                    const l_end: []const u8 = try self.freshLabel();
                    const tmp: []u8 = try allocPrint(self.gpa, "__sw{d}", .{self.tmp_counter});
                    self.tmp_counter += 1;
                    var labels: ArrayList([]const u8) = .empty;
                    for (sw.cases) |_| {
                        try labels.append(self.gpa, try self.freshLabel());
                    }
                    const decl_txt: []u8 = try allocPrint(self.gpa, "let {s} = ({s})", .{ tmp, sw.expr });
                    try out.append(
                        self.gpa,
                        .{ .line = .{ .text = decl_txt } },
                    );
                    try self.brk_stack.append(self.gpa, l_end);
                    var default_label: ?[]const u8 = null;
                    for (sw.cases, 0..) |c, i| {
                        if (c.value) |v| {
                            const cond: []u8 = try allocPrint(
                                self.gpa,
                                "{s} === ({s})",
                                .{ tmp, v },
                            );
                            try out.append(
                                self.gpa,
                                .{ .cgoto = .{ .cond = cond, .target = labels.items[i] } },
                            );
                        } else {
                            default_label = labels.items[i];
                        }
                    }
                    try out.append(self.gpa, .{ .goto = default_label orelse l_end });
                    for (sw.cases, 0..) |c, i| {
                        try out.append(self.gpa, .{ .label = labels.items[i] });
                        try self.flatten(c.body, out);
                    }
                    self.brk_stack.items.len -= 1;
                    try out.append(self.gpa, .{ .label = l_end });
                },
            }
        }
    }

    // ------------------------------------------------------------------------
    // Codegen: flat ops -> JS (straight-line, or trampoline if control flow)
    // ------------------------------------------------------------------------
    fn emitBody(self: *Transpiler, ops: []const FlowOp) error{OutOfMemory}!void {
        var has_cf: bool = false;
        for (ops) |op| {
            switch (op) {
                .label, .goto, .cgoto => has_cf = true,
                else => {},
            }
        }

        if (!has_cf) {
            for (ops) |op| {
                switch (op) {
                    .line => |s| {
                        if (s.src != 0) {
                            self.cur_src_line = s.src;
                        }
                        try self.print("  {s};\n", .{s.text});
                    },
                    .ret => |e| {
                        if (e.src != 0) {
                            self.cur_src_line = e.src;
                        }
                        if (e.val) |x| {
                            try self.print("  return {s};\n", .{x});
                        } else {
                            try self.emit("  return;\n");
                        }
                    },
                    else => {},
                }
            }
            return;
        }

        // Split ops into basic blocks at labels; block i == switch state i.
        var blocks: ArrayList(ArrayList(FlowOp)) = .empty;
        {
            const b0: ArrayList(FlowOp) = .empty;
            try blocks.append(self.gpa, b0);
        }
        var label_state = StringHashMap(usize).empty;
        for (ops) |op| {
            switch (op) {
                .label => |nm| {
                    const nb: ArrayList(FlowOp) = .empty;
                    try blocks.append(self.gpa, nb);
                    try label_state.put(self.gpa, nm, blocks.items.len - 1);
                },
                else => try blocks.items[blocks.items.len - 1].append(self.gpa, op),
            }
        }
        const num: usize = blocks.items.len;

        // Jump threading. A "trampoline" block - one whose only effect is a single
        // unconditional jump (no statements, no return, no conditional branch) -
        // arises constantly from the C backend's nested `zig_block_N:` labels that
        // just chain gotos. `thread[i]` is the FINAL real block reached by following
        // such pure jumps from i, so every goto / fallthrough / the initial state
        // can target it directly. This removes the redundant switch re-dispatches a
        // trampoline forces (a loop back-edge went body -> trampoline -> header, two
        // dispatches per iteration; threaded it is one - ~2x on tight loops).
        const thread: []usize = try self.gpa.alloc(usize, num + 1);
        for (0..num + 1) |i| {
            thread[i] = i;
        }
        for (0..num) |start| {
            var cur: usize = start;
            var steps: usize = 0;
            while (steps <= num) : (steps += 1) {
                if (cur >= num) {
                    break;
                }
                var tgt: ?usize = null;
                var pure: bool = true;
                for (blocks.items[cur].items) |op| switch (op) {
                    .label => {},
                    .goto => |t| {
                        if (tgt != null) {
                            pure = false; // more than one jump
                        }
                        tgt = label_state.get(t) orelse num;
                    },
                    else => pure = false, // .line / .ret / .cgoto -> a real block
                };
                if (!pure) {
                    break;
                }
                const nxt: usize = tgt orelse (cur + 1); // empty block falls through
                if (nxt == cur) {
                    break; // self-loop (`while (true) {}`): keep it
                }
                cur = nxt;
            }
            thread[start] = cur;
        }

        try self.print("  let __s = {d};\n  __loop: while (true) {{\n    switch (__s) {{\n", .{thread[0]});
        for (blocks.items, 0..) |blk, i| {
            try self.print("      case {d}: {{\n", .{i});
            // A block whose final op is an unconditional jump back to ITSELF - the
            // back-edge of a counting/`while` loop after threading - is emitted as a
            // real `while (true)` so V8 optimizes the hot loop instead of paying a
            // switch re-dispatch every iteration (~3x on tight loops). Mid-block
            // cgotos break the inner while; the case's trailing `break` re-dispatches
            // to the chosen state. Reaching the end loops naturally (the dropped
            // back-edge). Everything else is emitted exactly as before.
            const n_ops: usize = blk.items.len;
            const self_loop: bool = n_ops > 0 and switch (blk.items[n_ops - 1]) {
                .goto => |t| thread[label_state.get(t) orelse num] == i,
                else => false,
            };
            const body_end: usize = if (self_loop) n_ops - 1 else n_ops; // drop the back-edge
            const ind: []const u8 = if (self_loop) "  " else "";
            if (self_loop) {
                try self.emit("        while (true) {\n");
            }
            for (blk.items[0..body_end]) |op| {
                switch (op) {
                    .line => |s| {
                        if (s.src != 0) {
                            self.cur_src_line = s.src;
                        }
                        try self.print("        {s}{s};\n", .{ ind, s.text });
                    },
                    .ret => |e| {
                        if (e.src != 0) {
                            self.cur_src_line = e.src;
                        }
                        if (e.val) |x| {
                            try self.print("        {s}return {s};\n", .{ ind, x });
                        } else {
                            try self.print("        {s}return;\n", .{ind});
                        }
                    },
                    .goto => |target| try self.print(
                        "        {s}__s = {d}; break;\n",
                        .{ ind, thread[label_state.get(target) orelse num] },
                    ),
                    .cgoto => |cg| try self.print(
                        "        {s}if ({s}) {{ __s = {d}; break; }}\n",
                        .{ ind, cg.cond, thread[label_state.get(cg.target) orelse num] },
                    ),
                    .label => {},
                }
            }
            if (self_loop) {
                try self.emit("        }\n        break;\n");
            } else {
                const fallthrough: bool = n_ops == 0 or switch (blk.items[n_ops - 1]) {
                    .goto, .ret => false,
                    else => true,
                };
                if (fallthrough) {
                    try self.print("        __s = {d}; break;\n", .{thread[i + 1]});
                }
            }
            try self.emit("      }\n");
        }
        try self.emit("      default: break __loop;\n    }\n  }\n");
    }

    // ------------------------------------------------------------------------
    // Expressions (precedence climbing) -> JS string
    // ------------------------------------------------------------------------

    /// Mask/coerce a JS expression string to C store semantics for `ty`.
    fn wrap(
        self: *Transpiler,
        e_in: []const u8,
        ty: CType,
    ) ![]const u8 {
        // A lo/hi wide extract lowers to `Number(BigInt.asUintN(64, X))` - a Number
        // by design (for index / Number contexts). But when it feeds a >32-bit
        // destination (a BigInt u64/wide local, e.g. a __st64 store), re-wrapping a
        // Number in asUintN throws "cannot convert to a BigInt". Recover the inner
        // BigInt by stripping the Number() so the wide destination receives a BigInt.
        var e: []const u8 = e_in;
        if (ty.kind == .int and ty.bits > 32 and outerCallIs(e, "Number")) {
            const inner: []const u8 = e["Number(".len .. e.len - 1];
            if (startsWith(u8, inner, "BigInt.")) {
                e = inner;
            }
        }
        switch (ty.kind) {
            .int => {
                if (ty.bits == 128) {
                    // 128-bit values are BigInts already masked to width by the
                    // bigInt128 helpers; a Number coercion (| 0 / & mask) would throw
                    // ("cannot mix BigInt and other types"). Leave the expression as-is.
                    return e;
                }
                if (ty.bits == 64) {
                    // 64-bit values are now BigInts (exact past 2^53). Wrapping
                    // arithmetic already masks via the zig_*_u64 helpers; a plain
                    // assignment/coercion just needs the value re-narrowed to 64 bits
                    // so a non-wrapping `+`/`*` that overran stays in range. asIntN/
                    // asUintN are no-ops on an already-in-range BigInt. (Number ops
                    // like `| 0` would throw "cannot mix BigInt".)
                    if (ty.signed) {
                        if (outerCallIs(e, "BigInt.asIntN")) {
                            return e;
                        }
                        return allocPrint(self.gpa, "BigInt.asIntN(64,{s})", .{e});
                    }
                    if (outerCallIs(e, "BigInt.asUintN")) {
                        return e;
                    }
                    return allocPrint(self.gpa, "BigInt.asUintN(64,{s})", .{e});
                }
                if (ty.bits > 32 and ty.bits <= 64) {
                    // 33-64 bit integers live in int64_t/uint64_t C storage and are
                    // BigInts in this model (exact past 2^53). Mask/sign-extend to the
                    // REAL width with asUintN/asIntN(bits, ...) - a plain `& mask` here
                    // used a Number mask literal and threw "cannot mix BigInt and other
                    // types" against the BigInt value (e.g. a `@bitCast` to u40 that
                    // spilled through __ldu64). asUintN/asIntN are no-ops on an
                    // already-in-range BigInt, so the outerCallIs guard avoids a
                    // redundant re-wrap.
                    if (ty.signed) {
                        if (outerCallIs(e, "BigInt.asIntN")) {
                            return e;
                        }
                        return allocPrint(self.gpa, "BigInt.asIntN({d},{s})", .{ ty.bits, e });
                    }
                    if (outerCallIs(e, "BigInt.asUintN")) {
                        return e;
                    }
                    return allocPrint(self.gpa, "BigInt.asUintN({d},{s})", .{ ty.bits, e });
                }
                if (!ty.signed) {
                    if (ty.bits == 32) {
                        if (outerWrapIs(e, " >>> 0")) {
                            return e; // already u32-canonical
                        }
                        return allocPrint(self.gpa, "(({s}) >>> 0)", .{e});
                    }
                    const mask = (@as(u64, 1) << @intCast(ty.bits)) - 1;
                    const suffix: []u8 = try allocPrint(self.gpa, " & {d}", .{mask});
                    if (outerWrapIs(e, suffix)) {
                        return e; // already masked to this width
                    }
                    return allocPrint(self.gpa, "(({s}) & {d})", .{ e, mask });
                } else {
                    if (ty.bits == 32) {
                        if (outerWrapIs(e, " | 0")) {
                            return e; // already i32-canonical
                        }
                        return allocPrint(self.gpa, "(({s}) | 0)", .{e});
                    }
                    const sh: u6 = @intCast(32 - ty.bits);
                    return allocPrint(self.gpa, "((({s}) << {d}) >> {d})", .{ e, sh, sh });
                }
            },
            // float (no int mask; fround for f32 is a later refinement), bool, ptr, void, other
            else => return e,
        }
    }

    // The expression layer's front door. There is NO expression AST: every parse*
    // below RETURNS the finished JavaScript for its sub-expression as a string, so
    // parsing and emitting an expression are the same act. The chain climbs
    // precedence: parseExpr -> parseAssign -> parseBinary(0..N) -> parseUnary ->
    // parsePostfix -> parsePrimary. parseExpr itself is just the entry (lowest
    // precedence, i.e. assignment).
    fn parseExpr(self: *Transpiler) error{OutOfMemory}![]const u8 {
        return self.parseAssign();
    }

    const assign_ops = [_][]const u8{
        "=",
        "+=",
        "-=",
        "*=",
        "/=",
        "%=",
        "&=",
        "|=",
        "^=",
        "<<=",
        ">>=",
    };

    // Assignment level (loosest binding) and the home of struct-by-value STORES.
    // Before the generic `lhs OP= rhs`, it special-cases destinations that must
    // become __MEM writes rather than JS variable assignments: `structVar.field =`,
    // `structVar.array[i] =` (SIMD lanes), `*ptr =`, and friends. Non-assignments
    // fall straight through to parseBinary.
    /// After assigning an RHS to `name`, if `name` is a double-star struct
    /// pointer (`pp_struct_ptrs`), record whether `*name` must LOAD (it holds a
    /// heap address - a `&ptr->field` / `&var.field` / param slot) or stay
    /// identity (it aliases a bare local via the `&local` round-trip). The
    /// distinction is the `addr_local_collapse` flag, set by the `&` handler's
    /// bare-local passthrough; any heap address leaves it false. Only call this
    /// for a plain `=` (an `op=` does not re-seat the pointer's provenance).
    fn notePpProvenance(self: *Transpiler, name: []const u8) error{OutOfMemory}!void {
        if (!self.pp_struct_ptrs.contains(name)) {
            return;
        }
        if (self.addr_local_collapse) {
            _ = self.pp_load.remove(name); // aliases a local -> deref is identity
        } else {
            try self.pp_load.put(self.gpa, name, {}); // holds a heap address -> deref loads
        }
    }

    fn parseAssign(self: *Transpiler) error{OutOfMemory}![]const u8 {
        // --- struct field/copy stores (struct-by-value support) ---
        const head_tok: Token = self.current();
        if (head_tok.kind == .ident) {
            // structVar.field = rhs   ->   heap store at structOff + fieldOff
            if (self.struct_vars.get(head_tok.text)) |tag| {
                // structVar.array[idx] = rhs  -> typed-array element store (SIMD
                // vector lanes; the field is itself an array). Confirm a `=`
                // follows the `]` before committing so rvalue uses fall through.
                if (eql(u8, self.lookahead(1).text, ".") and self.lookahead(2).kind == .ident and
                    eql(u8, self.lookahead(3).text, "["))
                {
                    const fname: []const u8 = self.lookahead(2).text;
                    if (self.fieldOf(tag, fname)) |f| {
                        const close: usize = self.matching(self.p + 3, "[", "]");
                        if (close + 1 < self.toks.len and eql(u8, self.toks[close + 1].text, "=")) {
                            self.p += 4; // name . field [
                            const idx: []const u8 = try self.parseExpr();
                            self.expect("]");
                            self.expect("=");
                            const rhs: []const u8 = try self.parseAssign();
                            const elem = Elem{
                                .bits = f.bits,
                                .signed = f.signed,
                                .float = f.float,
                            };
                            const base: []u8 = if (self.globals.get(head_tok.text)) |off|
                                try allocPrint(
                                    self.gpa,
                                    "({s} + {d})",
                                    .{ try self.scratchBase(head_tok.text, off), f.offset },
                                )
                            else
                                try allocPrint(self.gpa, "(({s}) + {d})", .{ head_tok.text, f.offset });
                            const ety = CType{
                                .kind = if (f.float) .float else .int,
                                .bits = f.bits,
                                .signed = f.signed,
                            };
                            // A struct element (`f.struct_tag`) strides by the
                            // WHOLE struct size and the store is a byte COPY of the
                            // source struct (rhs is its heap offset) - NOT a scalar
                            // store of the offset at stride 4, which silently
                            // miscompiled storing a struct into an array-wrapper
                            // element (e.g. @memset of a struct array, whose fill
                            // loop is `t.array[i] = (struct P){...}`).
                            if (f.struct_tag) |st| {
                                if (self.structs.get(st)) |layout| {
                                    const saddr: []const u8 = try allocPrint(
                                        self.gpa,
                                        "(({s}) + ({s}) * {d})",
                                        .{ base, idx, layout.size },
                                    );
                                    return self.structCopy(saddr, rhs, layout);
                                }
                            }
                            return allocPrint(self.gpa, "({s})", .{try self.heapStore(
                                elem,
                                try allocPrint(self.gpa, "(({s}) + ({s}) * {d})", .{ base, idx, elemSize(elem) }),
                                try self.wrap(rhs, ety),
                            )});
                        }
                    }
                }
                // structVar . f1 . f2 = rhs  ->  store at f1.offset + f2.offset.
                // The Zig C backend emits this DIRECT two-level form for a UNION
                // payload field (e.g. `t1.payload.big = t0`); a nested STRUCT field
                // is instead written through a pointer (handled elsewhere). This branch
                // is what carries the u64/f64 payload store to memory - without it the
                // store would lower as a LOAD and the value would never be written. f1
                // carries the inner struct/union tag (struct_tag), within which f2
                // resolves - same as the read path.
                if (eql(u8, self.lookahead(1).text, ".") and self.lookahead(2).kind == .ident and
                    eql(u8, self.lookahead(3).text, ".") and self.lookahead(4).kind == .ident and
                    eql(u8, self.lookahead(5).text, "=") and self.globals.get(head_tok.text) != null)
                {
                    if (self.fieldOf(tag, self.lookahead(2).text)) |f1| {
                        if (f1.struct_tag) |itag| {
                            if (self.fieldOf(itag, self.lookahead(4).text)) |f2| {
                                const off: u32 = self.globals.get(head_tok.text).?;
                                self.p += 6; // name . f1 . f2 =
                                const rhs: []const u8 = try self.parseAssign();
                                const base: []const u8 = try self.scratchBase(head_tok.text, off);
                                const addr: []u8 = try allocPrint(
                                    self.gpa,
                                    "(({s}) + {d})",
                                    .{ base, f1.offset + f2.offset },
                                );
                                return try self.fieldStore(addr, f2, rhs);
                            }
                        }
                    }
                }
                if (eql(u8, self.lookahead(1).text, ".") and self.lookahead(2).kind == .ident) {
                    if (self.fieldOf(tag, self.lookahead(2).text)) |f| {
                        if (eql(u8, self.lookahead(3).text, "=") and
                            self.globals.get(head_tok.text) != null)
                        {
                            const off: u32 = self.globals.get(head_tok.text).?;
                            self.p += 4; // name . field =
                            const rhs: []const u8 = try self.parseAssign();
                            // Frame-aware base (recursive locals live at __fp+N, not the
                            // static slot) - see the whole-struct-copy note below.
                            const base: []const u8 = try self.scratchBase(head_tok.text, off);
                            const addr: []u8 = try allocPrint(self.gpa, "(({s}) + {d})", .{ base, f.offset });
                            return try self.fieldStore(addr, f, rhs);
                        }
                    }
                }
                // structVar = rhs  ->  copy bytes (struct value assignment)
                if (eql(u8, self.lookahead(1).text, "=") and self.globals.get(head_tok.text) != null) {
                    if (self.structs.get(tag)) |layout| {
                        const off: u32 = self.globals.get(head_tok.text).?;
                        self.p += 2; // name =
                        const rhs: []const u8 = try self.parseAssign();
                        // Destination must be the local's REAL backing address: in a
                        // recursive function an address-taken struct local lives on the
                        // shadow-stack frame (__fp + N), not its static slot. scratchBase
                        // resolves to whichever applies, so the stored value and a later
                        // `&t0` agree (using the raw static `off` here wrote the value to
                        // the static slot while `&t0` read the frame - silently losing it).
                        const dst: []const u8 = try self.scratchBase(head_tok.text, off);
                        return try self.structCopy(dst, rhs, layout);
                    }
                }
            }
            // ptr->field[idx] = rhs : element store through a struct/wrapper
            // pointer. The Zig C backend emits this for a `[N][M]T` row fill -
            // `t4->array[i] = v` where `t4 : arr_M_T*` (the inner row pointer, e.g.
            // from `@memset(row, v)` over `for (&grid) |*row|`). The single-field
            // `ptr->field =` handler below doesn't cover the `[idx]` element form,
            // so without this the per-element store was dropped (orphaned load).
            if (self.struct_ptrs.get(head_tok.text)) |tag| {
                if (eql(u8, self.lookahead(1).text, "->") and self.lookahead(2).kind == .ident and
                    eql(u8, self.lookahead(3).text, "["))
                {
                    if (self.fieldOf(tag, self.lookahead(2).text)) |f| {
                        const close: usize = self.matching(self.p + 3, "[", "]");
                        if (close + 1 < self.toks.len and eql(u8, self.toks[close + 1].text, "=") and
                            !eql(u8, self.toks[close + 2].text, "="))
                        {
                            const ptr: []const u8 = head_tok.text;
                            self.p += 4; // ptr -> field [
                            const idx: []const u8 = try self.parseExpr();
                            self.expect("]");
                            self.expect("=");
                            const rhs: []const u8 = try self.parseAssign();
                            // A struct element strides by the whole struct size and is
                            // stored as a byte copy; a scalar element strides by its size.
                            if (f.struct_tag) |st| {
                                if (self.structs.get(st)) |layout| {
                                    const saddr: []const u8 = try allocPrint(
                                        self.gpa,
                                        "(({s}) + {d} + ({s}) * {d})",
                                        .{ ptr, f.offset, idx, layout.size },
                                    );
                                    return self.structCopy(saddr, rhs, layout);
                                }
                            }
                            const elem = Elem{ .bits = f.bits, .signed = f.signed, .float = f.float };
                            const ety = CType{
                                .kind = if (f.float) .float else .int,
                                .bits = f.bits,
                                .signed = f.signed,
                            };
                            const addr: []const u8 = try allocPrint(
                                self.gpa,
                                "(({s}) + {d} + ({s}) * {d})",
                                .{ ptr, f.offset, idx, elemSize(elem) },
                            );
                            return allocPrint(
                                self.gpa,
                                "({s})",
                                .{try self.heapStore(elem, addr, try self.wrap(rhs, ety))},
                            );
                        }
                    }
                }
            }
            // ptr->field = rhs   ->   heap store at ptrValue + fieldOff
            if (self.struct_ptrs.get(head_tok.text)) |tag| {
                if (eql(u8, self.lookahead(1).text, "->") and self.lookahead(2).kind == .ident) {
                    if (self.fieldOf(tag, self.lookahead(2).text)) |f| {
                        if (eql(u8, self.lookahead(3).text, "=")) {
                            const ptr: []const u8 = head_tok.text;
                            self.p += 4; // ptr -> field =
                            const rhs: []const u8 = try self.parseAssign();
                            const addr: []u8 = try allocPrint(
                                self.gpa,
                                "(({s}) + {d})",
                                .{ ptr, f.offset },
                            );
                            return try self.fieldStore(addr, f, rhs);
                        }
                    }
                }
            }
        }
        // store through a pointer:  (*P) = rhs   (the store shape the backend emits)
        if (self.atText("(") and eql(u8, self.lookahead(1).text, "*") and
            self.lookahead(2).kind == .ident and eql(u8, self.lookahead(3).text, ")") and
            eql(u8, self.lookahead(4).text, "="))
        {
            const nm: []const u8 = self.lookahead(2).text;
            // (*pp) = ptrValue : a DOUBLE-star struct pointer (`struct X **`). The
            // store target is a pointer SLOT, so this writes a 4-byte offset - NOT
            // a struct byte-copy. Must be checked before the single-star struct-copy
            // branch below (which would otherwise __copy layout.size bytes and, for
            // a 4-byte struct, silently dereference the rhs offset). Mirrors the
            // read side, where pp_load/pp_struct_ptrs is consulted before
            // struct_ptrs. `nm` holds the destination address directly (it is a
            // `&slot` heap address, hence in pp_load), so store at `nm` as u32.
            if (self.pp_struct_ptrs.contains(nm)) {
                self.p += 5; // ( * ident ) =
                const rhs: []const u8 = try self.parseAssign();
                const stored: []u8 = if (self.safe)
                    try allocPrint(self.gpa, "__HEAPU32[__idx(({s}), 4) >> 2] = (({s}) >>> 0)", .{ nm, rhs })
                else
                    try allocPrint(self.gpa, "__HEAPU32[({s}) >> 2] = (({s}) >>> 0)", .{ nm, rhs });
                return allocPrint(self.gpa, "({s})", .{stored});
            }
            // (*structPtr) = structValue : copy the whole struct (rhs is an offset).
            if (self.struct_ptrs.get(nm)) |tag| {
                if (self.structs.get(tag)) |layout| {
                    self.p += 5; // ( * ident ) =
                    const rhs: []const u8 = try self.parseAssign();
                    return self.structCopy(nm, rhs, layout);
                }
            }
            if (self.vars.get(nm)) |vi| {
                if (vi.ty.kind == .ptr) {
                    if (vi.ty.elem) |e| {
                        self.p += 5; // ( * ident ) =
                        const rhs: []const u8 = try self.parseAssign();
                        const ety = CType{
                            .kind = if (e.float) .float else .int,
                            .bits = e.bits,
                            .signed = e.signed,
                        };
                        return allocPrint(self.gpa, "({s})", .{try self.heapStore(e, nm, try self.wrap(rhs, ety))});
                    }
                }
            }
        }
        // store through a cast pointer:  *((T*)<addr>) = rhs  (global write shape)
        if (self.atText("(") and eql(u8, self.lookahead(1).text, "*")) {
            if (try self.tryDerefCastStore()) |stored| {
                return stored;
            }
        }
        // store through a bare pointer subscript:  ptr[idx] = rhs. The Zig C
        // backend emits this for a vector-literal store into a `[N]@Vector`
        // element - `t = (elemT *)&arr.array[i]; t[k] = zig_make_fNN(...)` - where
        // `t` is a plain pointer local with a known element type. None of the
        // handlers above match (`t` is neither a struct_var/ptr nor a deref), so it
        // fell through to the rvalue path: the subscript lowered to a LOAD and the
        // `= rhs` was silently dropped (the vector stayed zero). Mirror the `(*ptr)`
        // pointer-store branch, adding the `idx * elemSize` element offset.
        if (self.current().kind == .ident and eql(u8, self.lookahead(1).text, "[")) {
            const pname: []const u8 = self.current().text;
            if (self.vars.get(pname)) |vi| {
                if (vi.ty.kind == .ptr) {
                    if (vi.ty.elem) |e| {
                        const close: usize = self.matching(self.p + 1, "[", "]");
                        if (close + 1 < self.toks.len and eql(u8, self.toks[close + 1].text, "=") and
                            !eql(u8, self.toks[close + 2].text, "="))
                        {
                            self.p += 2; // ident [
                            const idx: []const u8 = try self.parseExpr();
                            self.expect("]");
                            self.expect("=");
                            const rhs: []const u8 = try self.parseAssign();
                            const ety = CType{
                                .kind = if (e.float) .float else .int,
                                .bits = e.bits,
                                .signed = e.signed,
                            };
                            const addr: []const u8 = try allocPrint(
                                self.gpa,
                                "(({s}) + ({s}) * {d})",
                                .{ pname, idx, elemSize(e) },
                            );
                            const wrapped: []const u8 = try self.wrap(rhs, ety);
                            const stored: []const u8 = try self.heapStore(e, addr, wrapped);
                            return allocPrint(self.gpa, "({s})", .{stored});
                        }
                    }
                }
            }
        }
        // store to a (possibly nested) field:  *(&LVALUE) = rhs  (the shape the
        // backend emits for optional/union payloads and nested struct fields).
        if (try self.tryDerefAddrOfStore()) |stored| {
            return stored;
        }
        // General lvalue store:  LVALUE = rhs, resolving casts / `->` / `.` / `[i]`
        // to a heap address. Catches shapes the specific handlers above miss -
        // notably the array-wrapper element store `((arr_N_T*)&g)->array[i] = v`
        // that the Zig C backend emits for the fill/copy loop of `@memset` /
        // `@memcpy` on a 64-bit-element array. Previously this fell through and the
        // u64 store was dropped (the LHS lowered to an orphaned `__ldu64` and the
        // RHS to a bare value). Only commit when a plain `=` follows; otherwise
        // restore and let the rvalue path handle it.
        // Direct element store into a primitive-element array wrapper:
        // `((arr_N_T*)&g)->array[i] = rhs` - the shape the Zig C backend emits for
        // the @memset/@memcpy fill/copy loop of a 64-bit-element array (and any
        // direct global-array element store that isn't first hoisted to a `&...`
        // temp). structTagOf diverts these wrappers, so the generic field-store
        // paths miss it and the store was dropped. Handle it narrowly here (a broad
        // parseLValueAddr fallback would mis-handle other aggregate stores).
        if (try self.tryArrayWrapperStore()) |stored| {
            return stored;
        }
        // A scalar field through an address taken in place: `((&LVALUE))->field = rhs`, the shape the Zig C backend
        // writes for an optional field's null flag when a literal is assigned to it.
        if (try self.tryAddressMemberStore()) |stored| {
            return stored;
        }
        // simple-identifier lvalue assignment (covers Zig C-backend output)
        const t: Token = self.current();
        if (t.kind == .ident and !isTypeQualifierOrSpecifier(t.text)) {
            const nxt: Token = self.lookahead(1);
            var matched: ?[]const u8 = null;
            for (assign_ops) |op| {
                if (eql(u8, nxt.text, op)) {
                    matched = op;
                    break;
                }
            }
            if (matched) |op| {
                const lname: []const u8 = t.text; // the variable name (lvalue)
                self.p += 2; // consume IDENT and the assign op
                if (eql(u8, op, "=")) {
                    self.addr_local_collapse = false;
                }
                const rhs: []const u8 = try self.parseAssign();
                if (eql(u8, op, "=")) {
                    try self.notePpProvenance(lname);
                }
                const vinfo: ?VarInfo = self.vars.get(lname);
                const ty: CType = if (vinfo) |v| v.ty else .{ .kind = .other };
                // address-taken scalar local: store through its heap slot
                // (load+combine+store for `op=`), mirroring the read in parsePrimary.
                if (self.scalar_slots.get(lname)) |off| {
                    const e: Elem = .{
                        .bits = if (ty.bits == 0) 32 else ty.bits,
                        .signed = ty.signed,
                        .float = ty.kind == .float,
                    };
                    const addrs: []const u8 = try self.scratchBase(lname, off);
                    if (eql(u8, op, "=")) {
                        return allocPrint(self.gpa, "({s})", .{try self.heapStore(e, addrs, try self.wrap(rhs, ty))});
                    }
                    const bin_op: []const u8 = op[0 .. op.len - 1];
                    const cur: []const u8 = try self.heapLoad(e, addrs);
                    const combined: []const u8 = try allocPrint(self.gpa, "{s} {s} {s}", .{ cur, bin_op, rhs });
                    return allocPrint(self.gpa, "({s})", .{try self.heapStore(e, addrs, try self.wrap(combined, ty))});
                }
                if (eql(u8, op, "=")) {
                    const wrapped: []const u8 = try self.wrap(rhs, ty);
                    return allocPrint(self.gpa, "({s} = {s})", .{ lname, wrapped });
                } else {
                    // x op= y  ->  x = wrap(x op y)
                    const bin_op: []const u8 = op[0 .. op.len - 1]; // strip '='
                    const combined: []u8 = try allocPrint(
                        self.gpa,
                        "{s} {s} {s}",
                        .{ lname, bin_op, rhs },
                    );
                    const wrapped: []const u8 = try self.wrap(combined, ty);
                    return allocPrint(self.gpa, "({s} = {s})", .{ lname, wrapped });
                }
            }
        }
        // C ternary `cond ? a : b`. The backend lowers most branches to gotos,
        // but emits an INLINE ternary for a few builtins - `@min`/`@max` become
        // `(x < y) ? x : y`. Without this, the `?`/`:` were unparsed: the condition
        // leaked through as the value and the arms were dropped (an orphaned `a;`),
        // silently miscompiling every `@min`/`@max`. Right-associative: the else
        // arm recurses through parseAssign so `a ? b : c ? d : e` nests correctly.
        const cond: []const u8 = try self.parseBinary(0);
        if (self.atText("?")) {
            self.p += 1; // ?
            const then_e: []const u8 = try self.parseAssign();
            self.expect(":");
            const else_e: []const u8 = try self.parseAssign();
            return allocPrint(self.gpa, "(({s}) ? ({s}) : ({s}))", .{ cond, then_e, else_e });
        }
        return cond;
    }

    // Binary precedence table (low -> high). Each level lists its operators.
    const levels = [_][]const []const u8{
        &.{"||"},
        &.{"&&"},
        &.{"|"},
        &.{"^"},
        &.{"&"},
        &.{ "==", "!=" },
        &.{ "<", ">", "<=", ">=" },
        &.{ "<<", ">>" },
        &.{ "+", "-" },
        &.{ "*", "/", "%" },
    };

    // Climber helper: if the current token is a binary operator at precedence
    // `level`, return it, else null. Won't mistake the `<<`/`>>` of a `<<=`/`>>=`
    // compound assignment for a shift.
    fn opAtLevel(self: *Transpiler, level: usize) ?[]const u8 {
        const t: Token = self.current();
        if (t.kind != .punct) {
            return null;
        }
        for (levels[level]) |op| {
            if (eql(u8, t.text, op)) {
                // avoid grabbing assignment compound ops like "<<=" as "<<"
                const nxt: Token = self.lookahead(1);
                if (eql(u8, nxt.text, "=") and
                    (eql(u8, op, "<<") or eql(u8, op, ">>")))
                {
                    return null;
                }
                return op;
            }
        }
        return null;
    }

    // One rung of the precedence ladder. Parse a tighter-binding operand, then fold
    // in any same-level operators left-to-right (each maps directly to its JS
    // spelling, parenthesized). Past the last level it drops to parseUnary. The
    // `levels` table above lists operators loosest-binding first.
    fn parseBinary(self: *Transpiler, level: usize) error{OutOfMemory}![]const u8 {
        if (level >= levels.len) {
            return self.parseUnary();
        }
        var left: []const u8 = try self.parseBinary(level + 1);
        var lw: u16 = self.last_w;
        while (self.opAtLevel(level)) |op| {
            self.p += 1;
            const right: []const u8 = try self.parseBinary(level + 1);
            const rw: u16 = self.last_w;
            const is_cmp = eql(u8, op, "==") or eql(u8, op, "!=") or eql(u8, op, "<") or
                eql(u8, op, ">") or eql(u8, op, "<=") or eql(u8, op, ">=") or
                eql(u8, op, "&&") or eql(u8, op, "||");
            // BigInt<->Number mixing throws on arithmetic/bitwise/shift (NOT on
            // comparisons, which JS coerces). The C backend casts mixed-WIDTH operands
            // to a common width, but NOT shift amounts (`u64 << UINT8_C(n)`) or the odd
            // un-cast literal - so when exactly one side is a 64/128-bit BigInt, lift the
            // Number side with BigInt(...). asUintN/asIntN at the enclosing assignment
            // re-narrows, so an over-wide intermediate is fine.
            var l: []const u8 = left;
            var r: []const u8 = right;
            if (!is_cmp) {
                const bigL: bool = lw >= 64;
                const bigR: bool = rw >= 64;
                if (bigL and !bigR) {
                    r = try allocPrint(self.gpa, "BigInt({s})", .{right});
                } else if (bigR and !bigL) {
                    l = try allocPrint(self.gpa, "BigInt({s})", .{left});
                }
            }
            // JS `>>` is signed-32; `>>>` is unsigned. C-backend output mostly
            // uses these on already-masked operands, so plain mapping is fine here.
            left = try allocPrint(self.gpa, "({s} {s} {s})", .{ l, op, r });
            // Result width: a comparison/logical op yields a JS boolean (Number); any
            // other op keeps the wider operand's width (64/128 => BigInt).
            lw = if (is_cmp) 0 else @max(lw, rw);
            self.last_w = lw;
        }
        self.last_w = lw;
        return left;
    }

    // Prefix level: -, +, !, ~, and the interesting one - `*ptr` loads, which read
    // through the correct heap view for the pointee (`*structPtr` is identity,
    // since a struct value just IS its heap offset). Non-prefix tokens fall through
    // to parsePostfix.
    fn parseUnary(self: *Transpiler) error{OutOfMemory}![]const u8 {
        const t: Token = self.current();
        if (t.kind == .punct) {
            // pre-increment/decrement `++x` / `--x`. The C backend emits these in
            // compact for-loop steps (e.g. an element-wise @memset fill loop). JS
            // `x += 1` evaluates to the NEW value (prefix semantics) and works on
            // both a local var and a heap-view slot (`__HEAP32[a] += 1`). Without
            // this the `++`/`--` token hit the unknown-punct marker and the loop
            // step (and the body after it) were silently mis-parsed.
            if (eql(u8, t.text, "++") or eql(u8, t.text, "--")) {
                const dec: bool = eql(u8, t.text, "--");
                self.p += 1;
                const e: []const u8 = try self.parseUnary();
                return allocPrint(self.gpa, "({s} {s} 1)", .{ e, if (dec) "-=" else "+=" });
            }
            if (eql(u8, t.text, "-")) {
                self.p += 1;
                const e: []const u8 = try self.parseUnary();
                return allocPrint(self.gpa, "(-{s})", .{e});
            }
            if (eql(u8, t.text, "+")) {
                self.p += 1;
                return self.parseUnary();
            }
            if (eql(u8, t.text, "!")) {
                self.p += 1;
                const e: []const u8 = try self.parseUnary();
                return allocPrint(self.gpa, "(!{s})", .{e});
            }
            if (eql(u8, t.text, "~")) {
                self.p += 1;
                const e: []const u8 = try self.parseUnary();
                return allocPrint(self.gpa, "(~{s})", .{e});
            }
            // (*P) load through the pointee view, when P is a known pointer var
            if (eql(u8, t.text, "*")) {
                const nx: Token = self.lookahead(1);
                // `*(&X)` == `X`: a deref of an address-of cancels. The C backend
                // emits this for constant-indexed aggregate field reads, e.g.
                // `*(&((T*)&base + k)->field)`. Resolve the inner lvalue with the
                // tag-tracking address walker FIRST so a nested `&field->member`
                // chain (`*(&(&S->inner)->a)`) and a global cast-pointer + member
                // fold the trailing `->field` into a heap *load*. Only if that
                // can't model the shape do we fall back to the postfix parse -
                // which, for a nested member, leaks the intermediate address as a
                // JS property access (`(addr).a` -> undefined -> 0), the silent
                // read miscompile this ordering fixes. (A bare `*(&ident)` is
                // handled by the ident branch below.)
                if (nx.kind == .punct and eql(u8, nx.text, "(") and
                    self.lookahead(2).kind == .punct and eql(u8, self.lookahead(2).text, "&"))
                {
                    if (try self.tryDerefAddrOf()) |loaded| {
                        return loaded;
                    }
                    const save: usize = self.p;
                    self.p += 3; // '*' '(' '&'
                    const operand_start: usize = self.p;
                    const inner: []const u8 = try self.parsePostfix();
                    if (self.atText(")")) {
                        // `*(&x)` for a bare name is x itself. A longer operand - a member or index chain - is a shape
                        // `tryDerefAddrOf` could not model, and reading it here as a plain value can leak an address
                        // as a property access, which reads back undefined: reported rather than guessed.
                        const operand_token_count: usize = self.p - operand_start;
                        if (operand_token_count > 1) {
                            self.noteUnmodeledAt(
                                operand_start,
                                "a dereferenced address-of (`*(&...)`) of a shape c2js does not model",
                            );
                        }
                        self.p += 1; // ')'
                        return inner;
                    }
                    self.p = save; // not this shape; fall through
                }
                if (nx.kind == .ident) {
                    // *pp where pp is a pointer-to-pointer struct pointer holding
                    // a HEAP address (a `&ptr->field` / `&var.field` slot, or a pp
                    // param): load the stored pointer (a 4-byte offset). The
                    // address-of-local round-trip (`pp = &localStructPtr`) is NOT
                    // in pp_load, so it stays identity via the struct_ptrs branch
                    // below. Must be checked before that branch.
                    if (self.pp_load.contains(nx.text)) {
                        self.p += 2; // '*' and the ident
                        return self.u32LoadExpr(nx.text);
                    }
                    // *structPtr : a struct value IS its heap offset, so the
                    // dereference is identity (the offset itself). Must be checked
                    // before the generic pointer cases below.
                    if (self.struct_ptrs.contains(nx.text)) {
                        self.p += 2; // '*' and the ident
                        return self.gpa.dupe(u8, nx.text);
                    }
                    if (self.vars.get(nx.text)) |vi| {
                        if (vi.ty.kind == .ptr) {
                            if (vi.ty.elem) |e| {
                                self.p += 2; // '*' and the ident
                                return self.heapLoad(e, nx.text);
                            } else {
                                // pointer-to-pointer (T**): the loaded value is a
                                // pointer, i.e. a 4-byte offset. Load it as u32.
                                self.p += 2; // '*' and the ident
                                return self.u32LoadExpr(nx.text);
                            }
                        }
                    }
                }
                // general: *( (T *) <addr> )  - infer the view from the cast type.
                if (eql(u8, nx.text, "(")) {
                    if (try self.tryDerefCast()) |loaded| {
                        return loaded;
                    }
                    if (try self.tryDerefAddrOf()) |loaded| {
                        return loaded;
                    } // *(&lvalue)
                }
                // *ident where ident isn't a tracked pointer: this is the Zig
                // C-backend's address-of-local round-trip (`t1 = &t0; *t1`), which
                // our address-of already collapsed to identity. Mirror it: the
                // deref is identity too. (Emitting a marker here would be noise.)
                if (nx.kind == .ident) {
                    self.p += 1; // '*'
                    const inner: []const u8 = try self.parseUnary();
                    return inner;
                }
                // Any other `*expr`: pass the operand through, with a visible marker.
                // For an aggregate (struct/array) the value IS its address, so identity
                // is the correct lowering; for a scalar pointer it would not be, so the
                // marker keeps the uncertain case visible in the output.
                self.p += 1;
                return allocPrint(
                    self.gpa,
                    "(/*?deref: operand is not a tracked pointer or &lvalue; emitted as identity*/ {s})",
                    .{try self.parseUnary()},
                );
            }
            // address-of
            if (eql(u8, t.text, "&")) {
                self.p += 1; // &
                // &<function> used as a VALUE -> its 1-based __FTABLE index. An
                // indirect call later does __FTABLE[idx](args). A direct call
                // `fn(args)` never reaches here (it parses as a plain call), and the
                // working const-fn-ptr case is fully resolved by the C backend to
                // direct calls, so it never emits `&fn` - only mutable fn-ptr
                // stores do, which is exactly what this enables.
                if (self.current().kind == .ident) {
                    if (self.fn_index.get(self.current().text)) |idx| {
                        self.p += 1; // the function name
                        return allocPrint(self.gpa, "{d}", .{idx});
                    }
                }
                // &((arr_T*)&global)->array[idx]  ->  globalOffset + idx*elemsize
                // (the Zig C-backend's fixed-array element address form)
                if (try self.tryArrayWrapperAddr()) |addr| {
                    return addr;
                }
                const op: Token = self.current();
                // &P[i]  ->  P + i*sizeof(elem)
                if (op.kind == .ident and eql(u8, self.lookahead(1).text, "[")) {
                    const nm: []const u8 = op.text;
                    const vi: ?VarInfo = self.vars.get(nm);
                    self.p += 2; // ident '['
                    const idx: []const u8 = try self.parseExpr();
                    self.expect("]");
                    // pointee size: a struct pointer (`[*]S` / `*S`) strides by
                    // the WHOLE struct size - which is recorded as ty.struct_tag,
                    // NOT ty.elem (struct-pointer locals are registered with a tag
                    // but no elem), so consulting only ty.elem here struck a stride
                    // of 1 and silently miscompiled `&p[i]` (and thus `p[i].field`
                    // read/store) for `[*]Struct`. A scalar pointee uses elemSize.
                    const size: usize = blk: {
                        if (vi) |v| {
                            if (v.ty.kind == .ptr) {
                                if (v.ty.struct_tag) |st| {
                                    if (self.structs.get(st)) |sl| {
                                        break :blk sl.size;
                                    }
                                }
                                if (v.ty.elem) |e| {
                                    break :blk elemSize(e);
                                }
                            }
                        }
                        break :blk 1;
                    };
                    return allocPrint(self.gpa, "(({s}) + ({s}) * {d})", .{ nm, idx, size });
                }
                // &global (static data) -> its heap offset
                if (op.kind == .ident) {
                    // &structVar.field[.field...][i] -> base address + summed
                    // field offsets (+ [i]*elem). Walks nested aggregates so a
                    // tagged union's `&v.payload.member` resolves. The base is a
                    // local/global's slot offset, or - for a struct value-param,
                    // which holds its heap offset at runtime - the param value.
                    if (self.struct_vars.get(op.text)) |tag0| {
                        const base0: ?[]const u8 = if (self.globals.get(op.text)) |off0|
                            try self.scratchBase(op.text, off0)
                        else if (self.struct_ptrs.contains(op.text))
                            try allocPrint(self.gpa, "({s})", .{op.text})
                        else
                            null;
                        if (base0) |b0| {
                            if (eql(u8, self.lookahead(1).text, ".")) {
                                var cur_tag: []const u8 = tag0;
                                var addr: []const u8 = b0;
                                self.p += 1; // consume name; now at first '.'
                                while (self.atText(".")) {
                                    const fname: []const u8 = self.lookahead(1).text;
                                    const f: Field = self.fieldOf(cur_tag, fname) orelse break;
                                    const deeper: bool = eql(u8, self.lookahead(2).text, ".");
                                    if (f.struct_tag != null and deeper) {
                                        addr = try allocPrint(
                                            self.gpa,
                                            "(({s}) + {d})",
                                            .{ addr, f.offset },
                                        );
                                        cur_tag = f.struct_tag.?;
                                        self.p += 2; // '.' field
                                        continue;
                                    }
                                    self.p += 2; // '.' field (final)
                                    const base: []u8 = try allocPrint(
                                        self.gpa,
                                        "(({s}) + {d})",
                                        .{ addr, f.offset },
                                    );
                                    return self.arraySubscriptAddr(base, cur_tag, fname);
                                }
                            }
                        }
                    }
                    // &ptr->field(.member)*([i])? where ptr is a struct-pointer
                    // temp holding an address. Walk the WHOLE chain (mirroring the
                    // &v.field.member case above): a tagged union's payload member
                    // accessed through a pointer (`&ptr->payload.rect`) needs the
                    // nested walk, otherwise only `->payload` was consumed and the
                    // trailing `.rect` leaked onto the (cast) result as a JS property
                    // access - `(addr).rect` -> undefined -> a read at address ~0,
                    // silently zeroing the captured payload.
                    if (self.struct_ptrs.get(op.text)) |tag| {
                        if (eql(u8, self.lookahead(1).text, "->") and
                            self.fieldOf(tag, self.lookahead(2).text) != null)
                        {
                            var cur_tag: []const u8 = tag;
                            var addr: []const u8 = try allocPrint(self.gpa, "({s})", .{op.text});
                            self.p += 1; // consume ptr name; now at '->'
                            while (self.atText("->") or self.atText(".")) {
                                const fname: []const u8 = self.lookahead(1).text;
                                const f: Field = self.fieldOf(cur_tag, fname) orelse break;
                                const deeper: bool = eql(u8, self.lookahead(2).text, ".") or
                                    eql(u8, self.lookahead(2).text, "->");
                                if (f.struct_tag != null and deeper) {
                                    addr = try allocPrint(self.gpa, "(({s}) + {d})", .{ addr, f.offset });
                                    cur_tag = f.struct_tag.?;
                                    self.p += 2; // op + field
                                    continue;
                                }
                                self.p += 2; // op + field (final)
                                const base: []u8 = try allocPrint(self.gpa, "(({s}) + {d})", .{ addr, f.offset });
                                return self.arraySubscriptAddr(base, cur_tag, fname);
                            }
                        }
                    }
                    // &arrayName.array[idx] -> offset + idx*elemsize
                    if (self.array_elems.get(op.text)) |elem| {
                        if (self.globals.get(op.text)) |off| {
                            if (eql(u8, self.lookahead(1).text, ".") and
                                eql(u8, self.lookahead(2).text, "array") and
                                eql(u8, self.lookahead(3).text, "["))
                            {
                                self.p += 4; // name . array [
                                const idx: []const u8 = try self.parseExpr();
                                self.expect("]");
                                return allocPrint(
                                    self.gpa,
                                    "(({s}) + ({s}) * {d})",
                                    .{ try self.scratchBase(op.text, off), idx, elemSize(elem) },
                                );
                            }
                        }
                    }
                    if (self.scalar_slots.get(op.text)) |off| {
                        self.p += 1;
                        return self.scratchBase(op.text, off);
                    }
                    if (self.globals.get(op.text)) |off| {
                        self.p += 1;
                        // `&g` points at g's own type: a struct's or an array wrapper's tag, recorded so that a
                        // following `->field` resolves against it, as after a cast `((T *)&g)`. Zig's C backend leaves
                        // the cast out where `&g` already has that type - `((&g))->array[i] = v`,
                        // `memcpy(((&g))->array, ...)` - so the type comes from g.
                        if (self.struct_vars.get(op.text)) |tag| {
                            self.pending_struct_tag = tag;
                        }
                        return self.scratchBase(op.text, off);
                    }
                    // &fn  (operand is not a known var) -> the JS function value (its name)
                    if (self.vars.get(op.text) == null and eql(u8, self.lookahead(1).text, ")")) {
                        self.p += 1;
                        return self.gpa.dupe(u8, self.applyDefine(op.text));
                    }
                }
                // &<primary that yields a struct>(.|->)field[idx]  -> element
                // address. Covers `&((arr_N_T*)<ptr>)->array[i]` (an in-place
                // slice over a local array) and similar: the primary records a
                // struct tag, the field offset is added, and a trailing `[i]`
                // scales by the element size. Without this the field access would
                // produce a heap *load*, and the surrounding `&`/deref would then
                // read from that value-as-address (garbage).
                {
                    const save: usize = self.p;
                    const base: []const u8 = try self.parsePrimary();
                    const ptag: ?[]const u8 = self.pending_struct_tag;
                    const pelem: ?Elem = self.pending_ptr_elem;
                    self.pending_struct_tag = null;
                    self.pending_ptr_elem = null;
                    // &((ELEM*)X)[i] : the ADDRESS of the i-th element of a cast
                    // pointer (X + i*size) - NOT a heap load. The Zig C backend emits
                    // this for `p[i] = v` and `p[i].field` through a `[*]T`/`[*:0]T`
                    // pointer that it folds to a known base. Without it the primary's
                    // value path turns `((ELEM*)X)[i]` into a heap *load* and the
                    // surrounding `&` then reads from that value-as-address (the store
                    // lands at offset 0; a struct field read is garbage). Stride is the
                    // whole struct size for a struct pointee, else the scalar elem size.
                    if ((ptag != null or pelem != null) and self.atText("[")) {
                        self.p += 1; // [
                        const idx: []const u8 = try self.parseExpr();
                        self.expect("]");
                        const stride: usize = if (ptag) |tg|
                            (if (self.structs.get(tg)) |sl| sl.size else 1)
                        else
                            elemSize(pelem.?);
                        return try allocPrint(self.gpa, "(({s}) + ({s}) * {d})", .{ base, idx, stride });
                    }
                    if (ptag) |tg| {
                        if ((self.atText(".") or self.atText("->")) and self.lookahead(1).kind == .ident) {
                            const fld: []const u8 = self.lookahead(1).text;
                            if (self.fieldOf(tg, fld)) |f| {
                                self.p += 2; // '.'/'->' field
                                const baseaddr: []u8 = try allocPrint(
                                    self.gpa,
                                    "(({s}) + {d})",
                                    .{ base, f.offset },
                                );
                                return self.arraySubscriptAddr(baseaddr, tg, fld);
                            }
                        }
                    }
                    self.p = save; // not this shape
                    // LAST RESORT before the value path can leak a property
                    // access: the general tag-tracking lvalue walker. The C
                    // backend nests member addresses as
                    // `&(&(&((T*)&g))->a)->b)->array[i]` - e.g. a fixed array
                    // inside a struct inside a GLOBAL struct, exactly the shape a
                    // single consolidated `var g` produces. The specialized
                    // handlers above own their proven shapes (incl. relocated
                    // globals via scratchBase); anything that reaches here would
                    // otherwise emit `(addr).field` -> undefined. Found on-device
                    // when the bridge's event ring moved into the one global
                    // (t1178); guarded by tests/cases/global_struct_array_member.
                    if (try self.parseLValueAddrMode(.prefix)) |lv| {
                        return try allocPrint(self.gpa, "({s})", .{lv.addr});
                    }
                    self.p = save;
                }
                // &P (no-op pointer pattern) / &P->field (struct layout: next step):
                // fall back to value passthrough so the *(&x) no-op chain resolves.
                // A bare `&<local>` (no trailing member/index access) reaching here
                // is the Zig C-backend's address-of-local round-trip: the local is
                // not heap-backed, so `&` collapses to the value and a later `*pp`
                // must mirror that (identity, not a heap load). Flag it so
                // notePpProvenance keeps such a pp temp out of pp_load.
                if (op.kind == .ident and
                    !eql(u8, self.lookahead(1).text, "->") and
                    !eql(u8, self.lookahead(1).text, ".") and
                    !eql(u8, self.lookahead(1).text, "["))
                {
                    self.addr_local_collapse = true;
                }
                return allocPrint(self.gpa, "({s})", .{try self.parseUnary()});
            }
        }
        return self.parsePostfix();
    }

    // Postfix level: calls `f(...)`, member chains `a.b->c`, and indexing `[i]`,
    // applied left-to-right on top of parsePrimary. This is where struct/pointer
    // member access becomes heap-offset arithmetic: it carries a running
    // chain_tag/chain_addr so `a.b.c` (and struct value-param field reads) resolve
    // to the right address and element view.
    fn parsePostfix(self: *Transpiler) error{OutOfMemory}![]const u8 {
        // Remember the leading identifier (if any) so `name.array[i]` on an
        // array global/local can be recognized below.
        const base_name: []const u8 = if (self.current().kind == .ident) self.current().text else "";
        // A tag left by an earlier expression that nothing read (an `&g` passed as a plain value) is not this
        // primary's: only what the primary itself records counts.
        self.pending_struct_tag = null;
        var e: []const u8 = try self.parsePrimary();
        // A struct-yielding primary (e.g. a compound literal `(struct T){...}`)
        // records its tag here; capture it so a following `.array[i]` resolves,
        // then clear it so it doesn't leak to the next postfix.
        const prim_tag: ?[]const u8 = self.pending_struct_tag;
        self.pending_struct_tag = null;
        // A pointer-cast primary (`(ELEM*)x`) records its scalar pointee here so a
        // following subscript `[i]` becomes a heap load (see the `[` postfix below).
        var prim_elem: ?Elem = self.pending_ptr_elem;
        self.pending_ptr_elem = null;
        const postfix_start: usize = self.p; // to detect a transparent (paren-wrap) postfix
        // Track the current struct context as `.`/`->` chains are walked, so
        // `a.b.c` (and struct value-param field access `a0.tag`) resolve. The
        // base is a struct var (heap offset), a struct pointer/value-param
        // (runtime value), or a compound-literal result (its offset in `e`).
        var chain_tag: ?[]const u8 = null;
        var chain_addr: []const u8 = "";
        if (self.struct_vars.get(base_name)) |tg| {
            if (self.globals.get(base_name)) |off| {
                chain_tag = tg;
                chain_addr = try allocPrint(self.gpa, "{d}", .{off});
            }
        }
        if (chain_tag == null) {
            if (self.struct_ptrs.get(base_name)) |tg| {
                chain_tag = tg;
                // An address-taken struct pointer lives in a heap slot: its VALUE
                // (the pointee address) is LOADED from the slot, not read as a JS
                // variable. (scalar_slots membership is only set for the address-
                // taken case, so the common non-escaping pointer is unaffected.)
                if (self.scalar_slots.get(base_name)) |off| {
                    chain_addr = try self.u32LoadExpr(try self.scratchBase(base_name, off));
                } else {
                    chain_addr = try allocPrint(self.gpa, "({s})", .{base_name});
                }
            } else if (prim_tag) |tg| {
                chain_tag = tg;
                chain_addr = e;
            }
        }
        while (true) {
            if (self.atText("(")) {
                // call
                self.p += 1;
                var args: ArrayList(u8) = .empty;
                var first: bool = true;
                while (self.current().kind != .eof and !self.atText(")")) {
                    if (!first) {
                        try args.appendSlice(self.gpa, ", ");
                    }
                    first = false;
                    const a: []const u8 = try self.parseAssign();
                    try args.appendSlice(self.gpa, a);
                    if (!self.consume(",")) {
                        break;
                    }
                }
                self.expect(")");
                // Indirect call: when the callee is a local declared as a function
                // pointer (`RET (*e)(...)`), it holds a __FTABLE index, so dispatch
                // through the table. Direct calls (a function name) and runtime
                // helpers (memcpy, Math.imul, ...) are NOT in fn_ptr_vars and stay
                // as plain `e(args)`.
                if (self.fn_ptr_vars.contains(e)) {
                    e = try allocPrint(self.gpa, "__FTABLE[({s})]({s})", .{ e, args.items });
                } else {
                    e = try allocPrint(self.gpa, "{s}({s})", .{ e, args.items });
                }
            } else if (self.atText("[")) {
                // array index -> milestone 3 (linear memory); pass through textually
                self.p += 1;
                const idx: []const u8 = try self.parseExpr();
                self.expect("]");
                // A pointer-cast primary (`(ELEM*)base`) makes `[idx]` a heap load
                // `*(base + idx)`, not a JS subscript on a heap offset. Consume the
                // recorded pointee on the FIRST subscript only (the result is then a
                // scalar value, so a further `[i]` would be a genuine error).
                if (prim_elem) |pe| {
                    prim_elem = null;
                    e = try self.heapLoad(
                        pe,
                        try allocPrint(self.gpa, "(({s}) + ({s}) * {d})", .{ e, idx, elemSize(pe) }),
                    );
                } else {
                    e = try allocPrint(self.gpa, "{s}[/*idx*/ {s}]", .{ e, idx });
                }
            } else if (self.atText(".") or self.atText("->")) {
                self.p += 1;
                const field: []const u8 = self.current().text;
                self.p += 1;
                // <arrayName>.array[idx] -> heap element access at its offset.
                if (eql(u8, field, "array") and self.atText("[")) {
                    if (self.array_elems.get(base_name)) |elem| {
                        if (self.globals.get(base_name)) |off| {
                            self.p += 1; // [
                            const idx: []const u8 = try self.parseExpr();
                            self.expect("]");
                            e = try self.heapLoad(
                                elem,
                                try allocPrint(self.gpa, "(({s}) + ({s}) * {d})", .{
                                    try self.scratchBase(base_name, off),
                                    idx,
                                    elemSize(elem),
                                }),
                            );
                            continue;
                        }
                    }
                    // <structVar>.array[idx] where the struct's field is itself an
                    // array (SIMD vectors lower to `struct { f32 array[N]; }`). The
                    // base address is the global's offset if known, otherwise the
                    // variable's own runtime value (struct params/by-value locals
                    // hold their heap offset). Works as both rvalue and lvalue: the
                    // assignment path writes through the returned typed-array slot.
                    if (self.struct_vars.get(base_name)) |tag| {
                        if (self.fieldOf(tag, field)) |f| {
                            const base: []u8 = if (self.globals.get(base_name)) |off|
                                try allocPrint(
                                    self.gpa,
                                    "({s} + {d})",
                                    .{ try self.scratchBase(base_name, off), f.offset },
                                )
                            else
                                try allocPrint(self.gpa, "(({s}) + {d})", .{ base_name, f.offset });
                            self.p += 1; // [
                            const idx: []const u8 = try self.parseExpr();
                            self.expect("]");
                            // array of STRUCTS: stride by the element struct size and
                            // yield the element's ADDRESS (recording its tag).
                            if (f.struct_tag) |etag| {
                                if (self.structs.get(etag)) |el| {
                                    self.pending_struct_tag = etag;
                                    e = try allocPrint(self.gpa, "(({s}) + ({s}) * {d})", .{ base, idx, el.size });
                                    continue;
                                }
                            }
                            const elem = Elem{
                                .bits = f.bits,
                                .signed = f.signed,
                                .float = f.float,
                            };
                            e = try self.heapLoad(
                                elem,
                                try allocPrint(self.gpa, "(({s}) + ({s}) * {d})", .{ base, idx, elemSize(elem) }),
                            );
                            continue;
                        }
                    }
                    // <compound-literal>.array[idx]: the primary `e` evaluated to a
                    // struct offset (its tag was recorded in prim_tag). Index into it
                    // the same way; `e`'s side effects (the field stores) run once as
                    // the base address is computed.
                    if (prim_tag) |tag| {
                        if (self.fieldOf(tag, field)) |f| {
                            self.p += 1; // [
                            const idx: []const u8 = try self.parseExpr();
                            self.expect("]");
                            // array of STRUCTS: stride by the element struct's whole
                            // size and yield the element's ADDRESS (a struct pointer),
                            // recording its tag - NOT a scalar load with the int stride.
                            if (f.struct_tag) |etag| {
                                if (self.structs.get(etag)) |el| {
                                    self.pending_struct_tag = etag;
                                    e = try allocPrint(
                                        self.gpa,
                                        "((({s}) + {d}) + ({s}) * {d})",
                                        .{ e, f.offset, idx, el.size },
                                    );
                                    continue;
                                }
                            }
                            const elem = Elem{
                                .bits = f.bits,
                                .signed = f.signed,
                                .float = f.float,
                            };
                            e = try self.heapLoad(
                                elem,
                                try allocPrint(self.gpa, "((({s}) + {d}) + ({s}) * {d})", .{
                                    e,
                                    f.offset,
                                    idx,
                                    elemSize(elem),
                                }),
                            );
                            continue;
                        }
                    }
                    // <ptr>->array[idx] where the pointer's pointee is itself an
                    // array wrapper - e.g. a 2D array `[N][M]T`: the C backend reads
                    // an inner row via `(&outer.array[i])->array[j]`. chain_tag/
                    // chain_addr already resolve a struct pointer (struct_ptrs) to
                    // its base address; stride into its `array` field instead of
                    // doing an (undefined) object property access.
                    if (chain_tag) |tag| {
                        if (self.fieldOf(tag, field)) |f| {
                            self.p += 1; // [
                            const idx: []const u8 = try self.parseExpr();
                            self.expect("]");
                            if (f.struct_tag) |etag| {
                                if (self.structs.get(etag)) |el| {
                                    self.pending_struct_tag = etag;
                                    e = try allocPrint(
                                        self.gpa,
                                        "((({s}) + {d}) + ({s}) * {d})",
                                        .{ chain_addr, f.offset, idx, el.size },
                                    );
                                    continue;
                                }
                            }
                            const elem = Elem{ .bits = f.bits, .signed = f.signed, .float = f.float };
                            e = try self.heapLoad(
                                elem,
                                try allocPrint(self.gpa, "((({s}) + {d}) + ({s}) * {d})", .{
                                    chain_addr,
                                    f.offset,
                                    idx,
                                    elemSize(elem),
                                }),
                            );
                            continue;
                        }
                    }
                }
                // Field access via the tracked struct chain (handles struct
                // value-params accessed with `.`, struct pointers with `->`, and
                // nested `a.b.c` - including a tagged union's `s.payload.member`).
                if (chain_tag) |tg| {
                    if (self.fieldOf(tg, field)) |f| {
                        const addr: []u8 = try allocPrint(
                            self.gpa,
                            "(({s}) + {d})",
                            .{ chain_addr, f.offset },
                        );
                        // `<arrayWrapper>.array` with no following subscript: the
                        // array decays to its base ADDRESS (C array-to-pointer),
                        // it is not a scalar value. This is what @memcpy / @bitCast
                        // / array-by-value operands need; without it the field is
                        // wrongly scalar-loaded (its first element used as the
                        // pointer), silently miscompiling the copy. `.array[i]` is
                        // handled earlier, so reaching here with no `[` is decay.
                        if (eql(u8, field, "array") and !self.atText("[") and parseArrTag(tg) != null) {
                            e = addr;
                            chain_tag = null;
                            continue;
                        }
                        if (f.struct_tag) |st| {
                            // intermediate aggregate: advance the chain; a struct
                            // value IS its address.
                            chain_tag = st;
                            chain_addr = addr;
                            e = addr;
                        } else if (f.ptr_elem != null and self.atText("[")) {
                            // pointer field immediately subscripted (`slice.ptr[i]`):
                            // load the pointer value, then index into linear memory
                            // scaled by the pointee size.
                            const elem: Elem = f.ptr_elem.?;
                            const ptrval: []const u8 = try self.fieldLoad(addr, f);
                            self.p += 1; // [
                            const idx: []const u8 = try self.parseExpr();
                            self.expect("]");
                            if (elem.struct_tag) |etag| {
                                // pointee is a struct (`[]const Pt`): the element is
                                // a struct VALUE - yield its address and advance the
                                // chain so a following `.field` (or a struct copy)
                                // resolves against it.
                                if (self.structs.get(etag)) |el| {
                                    e = try allocPrint(
                                        self.gpa,
                                        "(({s}) + ({s}) * {d})",
                                        .{ ptrval, idx, el.size },
                                    );
                                    chain_tag = etag;
                                    chain_addr = e;
                                    continue;
                                }
                            }
                            // scalar pointee: a heap load, not a JS array index.
                            e = try self.heapLoad(
                                elem,
                                try allocPrint(self.gpa, "(({s}) + ({s}) * {d})", .{ ptrval, idx, elemSize(elem) }),
                            );
                            chain_tag = null;
                        } else {
                            e = try self.fieldLoad(addr, f);
                            chain_tag = null;
                        }
                        continue;
                    }
                }
                e = try allocPrint(self.gpa, "{s}.{s}", .{ e, field });
            } else {
                break;
            }
        }
        // postfix `x++` / `x--`. JS native postfix gives the correct old-value
        // semantics; the operand is an lvalue (a local var or a heap-view slot),
        // both of which JS `++`/`--` accept. The backend favours prefix in
        // for-steps, but may emit postfix elsewhere; without this it would hit the
        // unknown-punct marker and mis-parse the rest of the statement.
        if (self.atText("++") or self.atText("--")) {
            const opp: []const u8 = self.current().text;
            self.p += 1;
            e = try allocPrint(self.gpa, "(({s}){s})", .{ e, opp });
        }
        // If no postfix operator was applied, this call was transparent (e.g. a
        // parenthesized struct-yielding cast); propagate the primary's struct tag
        // so an enclosing `(...)->array[i]` / `(...).field` can still resolve it.
        if (self.p == postfix_start and prim_tag != null) {
            self.pending_struct_tag = prim_tag;
        }
        // Likewise propagate a pointer-cast pointee through a transparent paren wrap
        // (`((ELEM*)x)`) so an enclosing `[i]` still lowers to a heap load.
        if (self.p == postfix_start and prim_elem != null) {
            self.pending_ptr_elem = prim_elem;
        }
        return e;
    }

    // Numeric literal -> JS: strip C integer suffixes (u/U/l/L). Hex and float text
    // is already valid JavaScript as-is.
    fn emitNumber(self: *Transpiler, text: []const u8) ![]const u8 {
        // strip integer suffixes u/U/l/L
        var end: usize = text.len;
        while (end > 0) {
            const c: u8 = text[end - 1];
            if (c == 'u' or c == 'U' or c == 'l' or c == 'L') {
                end -= 1;
            } else {
                break;
            }
        }
        return self.gpa.dupe(u8, text[0..end]);
    }

    /// Parse the element type of a leading pointer cast `( T * )` at self.p and
    /// return its Elem (bits/signed/float). Leaves self.p just past the cast's
    /// close paren. Returns null (without consuming) if no such cast is present.
    fn parseCastElem(self: *Transpiler) ?Elem {
        if (!self.atText("(")) {
            return null;
        }
        const save: usize = self.p;
        self.p += 1; // (
        const spec_start: usize = self.p;
        var star: bool = false;
        var star_idx: ?usize = null;
        while (self.current().kind != .eof) {
            const tx: []const u8 = self.current().text;
            if (eql(u8, tx, "*")) {
                if (star_idx == null) {
                    star_idx = self.p;
                } // first '*' ends the base type
                star = true;
                self.p += 1;
                continue;
            }
            if (eql(u8, tx, ")")) {
                break;
            }
            if (self.current().kind == .ident) {
                // accept type tokens (base types, qualifiers, struct/union/enum tags)
                self.p += 1;
                continue;
            }
            break;
        }
        if (!star or !self.atText(")")) {
            self.p = save;
            return null;
        }
        // The element type is the base BEFORE the pointer star; including the
        // '*' would make tyFromSpecifiers report a pointer and lose float-ness.
        const specs: []const Token = self.toks[spec_start .. star_idx orelse self.p];
        self.p += 1; // )
        // A struct-typed cast (`(struct Tag *)...`) - record the tag so the
        // deref load/store copies the whole struct instead of a scalar.
        if (structTagOf(self, specs)) |tag| {
            if (self.structs.contains(tag)) {
                return .{ .bits = 32, .signed = false, .float = false, .struct_tag = tag };
            }
        }
        // A type-alias base (an enum tag typedef `enum__...` = uint8_t, etc.):
        // resolve to its real width so a deref/store through this pointer touches
        // the right number of bytes (a 32-bit store through an 8-bit pointer would
        // clobber the adjacent fields).
        for (specs) |sp| {
            if (self.type_aliases.get(sp.text)) |ty| {
                return .{ .bits = ty.bits, .signed = ty.signed, .float = ty.kind == .float, .struct_tag = null };
            }
        }
        const ty: CType = tyFromSpecifiers(specs);
        return .{
            .bits = ty.bits,
            .signed = ty.signed,
            .float = ty.kind == .float,
            .struct_tag = null,
        };
    }

    /// Load shape `*( ... (T*) <addr> ... )` where self.p points at the leading '*'.
    /// Tolerates arbitrary nested parens around the cast. Returns the heap-view
    /// load, or null (without consuming) if shape mismatches.
    fn tryDerefCast(self: *Transpiler) error{OutOfMemory}!?[]const u8 {
        const save: usize = self.p;
        self.p += 1; // '*'
        var opens: usize = 0;
        while (self.atText("(") and !self.isCastAhead()) {
            opens += 1;
            self.p += 1;
        }
        const cast_start: usize = self.p;
        const e: Elem = self.parseCastElem() orelse {
            self.p = save;
            return null;
        };
        const cast_end: usize = self.p;
        var addr: []const u8 = try self.parseUnary(); // &global / address expression
        // optional pointer arithmetic: (T*)<base> + <index>  -> base + index*sizeof(T).
        // For a struct pointee the stride is the whole struct size, not the
        // scalar elemSize of the (default 32-bit) element record - otherwise a
        // `*((Pt*)&arr + i)` whole-struct copy strides by 4 and reads mid-struct.
        if (self.atText("+")) {
            self.p += 1;
            const idx: []const u8 = try self.parseBinary(0);
            const stride: usize = blk: {
                if (e.struct_tag) |st| {
                    if (self.structs.get(st)) |sl| {
                        break :blk sl.size;
                    }
                }
                break :blk elemSize(e);
            };
            addr = try allocPrint(self.gpa, "({s}) + ({s}) * {d}", .{ addr, idx, stride });
        }
        while (opens > 0) : (opens -= 1) {
            self.expect(")");
        }
        // A whole-struct load (*(struct Tag*)addr) evaluates to the struct's
        // address - struct values ARE heap offsets in this model.
        if (e.struct_tag != null) {
            return try allocPrint(self.gpa, "({s})", .{addr});
        }
        // PRIMITIVE-element array wrappers (`arr_N_u64`, ...) are diverted by
        // structTagOf (parseCastElem yields a scalar), so without this branch a
        // whole-array value load `*(arr_N_T*)&g` would lower to a 32-bit heapLoad -
        // reading arr[0]'s low word and using it as a (garbage) copy SOURCE address.
        // Like a struct, a whole-array value IS its heap offset: recover the wrapper
        // from the cast tokens and return the address.
        {
            var k: usize = cast_start;
            while (k < cast_end) : (k += 1) {
                const tk: []const u8 = self.toks[k].text;
                if (startsWith(u8, tk, "arr_") and parseArrTag(tk) != null and self.structs.contains(tk)) {
                    return try allocPrint(self.gpa, "({s})", .{addr});
                }
            }
        }
        return try self.heapLoad(e, addr);
    }

    /// True if the parens immediately ahead begin a pointer cast `( T * )`.
    fn isCastAhead(self: *Transpiler) bool {
        if (!self.atText("(")) {
            return false;
        }
        var i: usize = self.p + 1;
        var star: bool = false;
        while (i < self.toks.len) : (i += 1) {
            const tx: []const u8 = self.toks[i].text;
            if (eql(u8, tx, "*")) {
                star = true;
                continue;
            }
            if (eql(u8, tx, ")")) {
                return star;
            }
            if (eql(u8, tx, "(")) {
                return false;
            } // nested paren first => not a direct cast
            if (self.toks[i].kind == .ident) {
                continue;
            }
            return false;
        }
        return false;
    }

    /// Store shape `*( ... (T*) <addr> ... ) = rhs`. self.p points at the leading '('.
    /// Returns the heap-view store, or null (without consuming) if shape mismatches.
    fn tryDerefCastStore(self: *Transpiler) error{OutOfMemory}!?[]const u8 {
        const save: usize = self.p;
        if (!self.atText("(")) {
            return null;
        }
        self.p += 1; // outer (
        if (!self.atText("*")) {
            self.p = save;
            return null;
        }
        self.p += 1; // *
        var opens: usize = 0;
        while (self.atText("(") and !self.isCastAhead()) {
            opens += 1;
            self.p += 1;
        }
        const e: Elem = self.parseCastElem() orelse {
            self.p = save;
            return null;
        };
        var addr: []const u8 = try self.parseUnary();
        // optional pointer arithmetic: (T*)<base> + <index> (struct stride = size)
        if (self.atText("+")) {
            self.p += 1;
            const idx: []const u8 = try self.parseBinary(0);
            const stride: usize = blk: {
                if (e.struct_tag) |st| {
                    if (self.structs.get(st)) |sl| {
                        break :blk sl.size;
                    }
                }
                break :blk elemSize(e);
            };
            addr = try allocPrint(self.gpa, "({s}) + ({s}) * {d}", .{ addr, idx, stride });
        }
        while (opens > 0) : (opens -= 1) {
            if (!self.atText(")")) {
                self.p = save;
                return null;
            }
            self.p += 1;
        }
        if (!self.atText(")")) {
            self.p = save;
            return null;
        } // close outer (
        self.p += 1;
        if (!self.atText("=")) {
            self.p = save;
            return null;
        }
        self.p += 1; // =
        const rhs: []const u8 = try self.parseAssign();
        // Whole-struct store: copy the struct's bytes (rhs is its offset).
        if (e.struct_tag) |tag| {
            return try self.structCopy(addr, rhs, self.structs.get(tag) orelse unknown_struct);
        }
        const ety = CType{ .kind = if (e.float) .float else .int, .bits = e.bits, .signed = e.signed };
        return try allocPrint(self.gpa, "({s})", .{try self.heapStore(e, addr, try self.wrap(rhs, ety))});
    }

    // The address + element type of an lvalue. A struct lvalue's "value" is its
    // heap offset, so `tag != null` means addr already IS the struct.
    const LValue = struct {
        addr: []const u8,
        tag: ?[]const u8 = null,
        elem: Elem = .{ .bits = 32, .signed = false, .float = false },
    };

    /// Resolve a C lvalue expression to its heap address and element type,
    /// walking casts, address-of, member (`.`/`->`) and index (`[]`) chains.
    /// This is what makes `*(&X)` (the backend's field-store/-load shape) work
    /// for arbitrarily nested struct/optional/union fields. Returns null
    /// (without consuming) if the shape isn't a resolvable lvalue.
    fn parseLValueBase(self: *Transpiler) error{OutOfMemory}!?LValue {
        // &LVALUE : the address of an lvalue is the lvalue's address (a struct
        // value already is its offset), so tag/elem carry through unchanged.
        if (self.atText("&")) {
            self.p += 1;
            return try self.parseLValueAddr();
        }
        if (self.atText("(")) {
            // (T *) ADDR : a pointer cast - base address from ADDR, type from T.
            if (self.isCastAhead()) {
                const e: Elem = self.parseCastElem() orelse return null; // consumes "( T * )"
                const addr: []const u8 = try self.parseUnary(); // &global / pointer expression
                if (e.struct_tag) |st| {
                    return LValue{ .addr = addr, .tag = st };
                }
                return LValue{ .addr = addr, .tag = null, .elem = e };
            }
            // grouped lvalue
            self.p += 1; // (
            const inner: LValue = (try self.parseLValueAddr()) orelse return null;
            if (!self.atText(")")) {
                return null;
            }
            self.p += 1; // )
            return inner;
        }
        const t: Token = self.current();
        if (t.kind == .ident) {
            if (self.struct_vars.get(t.text)) |tag| {
                self.p += 1;
                if (self.globals.get(t.text)) |off| {
                    return LValue{ .addr = try allocPrint(self.gpa, "{d}", .{off}), .tag = tag };
                }
                // a struct value-param / by-value local holds its heap offset
                return LValue{ .addr = try allocPrint(self.gpa, "({s})", .{t.text}), .tag = tag };
            }
            if (self.struct_ptrs.get(t.text)) |tag| {
                self.p += 1;
                return LValue{ .addr = try allocPrint(self.gpa, "({s})", .{t.text}), .tag = tag };
            }
            // A scalar global: its heap slot, viewed as its declared type. This is what `*(&name)` - the C backend's
            // global read and store since Zig 0.17 - resolves through; without it the read fell back to the bare
            // name, which lowers to the slot's ADDRESS, and the store was dropped.
            if (self.global_scalars.get(t.text)) |slot_elem| {
                if (self.globals.get(t.text)) |off| {
                    self.p += 1;
                    return LValue{ .addr = try allocPrint(self.gpa, "{d}", .{off}), .elem = slot_elem };
                }
            }
        }
        return null;
    }

    // Compute the ADDRESS of an lvalue (not its value). From a base
    // (parseLValueBase) it walks `.`/`->` fields and `[i]` indices, building a
    // heap-offset expression in `.addr` while tracking the current element type /
    // struct tag. The &-of and store paths use this so `&a.b[i]` and `a.b[i] = x`
    // know exactly where in __MEM they land. Returns null if it can't model it.
    fn parseLValueAddr(self: *Transpiler) error{OutOfMemory}!?LValue {
        return self.parseLValueAddrMode(.full);
    }

    const LValueWalkMode = enum { full, prefix };

    fn parseLValueAddrMode(
        self: *Transpiler,
        mode: LValueWalkMode,
    ) error{OutOfMemory}!?LValue {
        var cur: LValue = (try self.parseLValueBase()) orelse return null;
        while (true) {
            if (self.atText("->") or self.atText(".")) {
                const tag: []const u8 = cur.tag orelse return null; // can't member-access a scalar
                const fld: Token = self.lookahead(1);
                if (fld.kind != .ident) {
                    return null;
                }
                const f: Field = self.fieldOf(tag, fld.text) orelse return null;
                self.p += 2; // op + field
                cur.addr = try allocPrint(self.gpa, "(({s}) + {d})", .{ cur.addr, f.offset });
                if (f.struct_tag) |st| {
                    cur.tag = st;
                } else {
                    cur.tag = null;
                    cur.elem = fieldElem(f);
                }
            } else if (self.atText("[")) {
                self.p += 1;
                const idx: []const u8 = try self.parseExpr();
                if (!self.atText("]")) {
                    return null;
                }
                self.p += 1;
                // a struct-typed pointer (cur.tag) strides by the WHOLE struct
                // size, not the scalar elem size.
                const stride: usize = if (cur.tag) |tg|
                    (if (self.structs.get(tg)) |layout| layout.size else 1)
                else
                    elemSize(cur.elem);
                cur.addr = try allocPrint(
                    self.gpa,
                    "(({s}) + ({s}) * {d})",
                    .{ cur.addr, idx, stride },
                );
            } else if (mode == .full and (self.atText("+") or self.atText("-"))) {
                // pointer arithmetic on a cast/element pointer: `(T*)base + n`.
                // The C backend inlines exactly this for a global array-of-structs
                // element store (`G[i].field = v`, no temp). Without striding it
                // here the `*(&(...)->field)` LHS fails to resolve, tryDerefAddrOf-
                // Store bails, and the whole assignment is silently dropped (the
                // LHS lowers to an orphaned heap read and the RHS to a bare value).
                const minus: bool = self.atText("-");
                self.p += 1; // + / -
                const idx: []const u8 = try self.parseExpr();
                const stride: usize = if (cur.tag) |tg|
                    (if (self.structs.get(tg)) |layout| layout.size else 1)
                else
                    elemSize(cur.elem);
                cur.addr = try allocPrint(
                    self.gpa,
                    "(({s}) {s} ({s}) * {d})",
                    .{ cur.addr, if (minus) "-" else "+", idx, stride },
                );
            } else {
                break;
            }
        }
        return cur;
    }

    /// Read `*(&LVALUE)` - identity with LVALUE, loaded through the right heap
    /// view. self.p at the leading '*'. Returns null (restoring) on mismatch.
    fn tryDerefAddrOf(self: *Transpiler) error{OutOfMemory}!?[]const u8 {
        const save: usize = self.p;
        if (!self.atText("*")) {
            return null;
        }
        self.p += 1; // *
        if (!self.atText("(")) {
            self.p = save;
            return null;
        }
        self.p += 1; // (
        if (!self.atText("&")) {
            self.p = save;
            return null;
        }
        self.p += 1; // &
        const lv: LValue = (try self.parseLValueAddr()) orelse {
            self.p = save;
            return null;
        };
        if (!self.atText(")")) {
            self.p = save;
            return null;
        }
        self.p += 1; // )
        // struct value = offset
        if (lv.tag != null) {
            return try allocPrint(self.gpa, "({s})", .{lv.addr});
        }
        return try self.heapLoad(lv.elem, lv.addr);
    }

    /// Store `*(&LVALUE) = rhs` (with an optional outer paren). self.p at the
    /// leading '(' or '*'. Returns null (restoring) on mismatch.
    fn tryDerefAddrOfStore(self: *Transpiler) error{OutOfMemory}!?[]const u8 {
        const save: usize = self.p;
        var outer: bool = false;
        if (self.atText("(") and eql(u8, self.lookahead(1).text, "*")) {
            self.p += 1; // outer (
            outer = true;
        }
        if (!self.atText("*")) {
            self.p = save;
            return null;
        }
        self.p += 1; // *
        if (!self.atText("(")) {
            self.p = save;
            return null;
        }
        self.p += 1; // (
        if (!self.atText("&")) {
            self.p = save;
            return null;
        }
        self.p += 1; // &
        const lv: LValue = (try self.parseLValueAddr()) orelse {
            self.p = save;
            return null;
        };
        if (!self.atText(")")) {
            self.p = save;
            return null;
        }
        self.p += 1; // close inner (
        if (outer) {
            if (!self.atText(")")) {
                self.p = save;
                return null;
            }
            self.p += 1; // close outer (
        }
        if (!self.atText("=")) {
            self.p = save;
            return null;
        }
        self.p += 1; // =
        const rhs: []const u8 = try self.parseAssign();
        if (lv.tag) |tag| { // whole-struct store: copy bytes
            return try self.structCopy(lv.addr, rhs, self.structs.get(tag) orelse unknown_struct);
        }
        const ety = CType{
            .kind = if (lv.elem.float) .float else .int,
            .bits = lv.elem.bits,
            .signed = lv.elem.signed,
        };
        return try allocPrint(self.gpa, "({s})", .{try self.heapStore(lv.elem, lv.addr, try self.wrap(rhs, ety))});
    }

    /// A fixed-array global's base as the C backend writes an element access through it (`parseArrayWrapperBase`):
    /// the global's offset, and its wrapper's tag (`arr_N_T`, the struct holding the array).
    const ArrayWrapperBase = struct {
        offset: u32,
        wrapper_tag: []const u8,
    };

    /// Parses the base of an element access through a fixed-array global, at self.p (just after a consumed `&`, or at
    /// the start of a store's left side): `( ... (struct arr_T *) & global ... )`, the pointer cast giving the
    /// wrapper's type - or `( ... & global ... )` with no cast, where `&global` already has the wrapper's pointer type
    /// and Zig 0.17's C backend leaves the cast out. The wrapper's tag then comes from the global's own declared type:
    /// a primitive-element array's (`global_array_wrappers`), or a struct-element one's, declared as a struct
    /// (`struct_vars`). Consumes through the base's closing parentheses; returns null, consuming nothing, for any
    /// other shape.
    fn parseArrayWrapperBase(self: *Transpiler) ?ArrayWrapperBase {
        const save: usize = self.p;
        if (!self.atText("(")) {
            return null;
        }
        while (self.atText("(")) {
            self.p += 1;
        }
        // With a cast: `struct`, the wrapper's tag, `*`, and the cast's closing parentheses.
        var cast_tag: ?[]const u8 = null;
        if (self.atText("struct")) {
            self.p += 1;
        }
        if (self.current().kind == .ident and startsWith(u8, self.current().text, "arr_")) {
            cast_tag = self.current().text;
            self.p += 1; // the tag
            if (!self.atText("*")) {
                self.p = save;
                return null;
            }
            self.p += 1; // *
            while (self.atText(")")) {
                self.p += 1;
            }
        }
        if (!self.atText("&") or self.lookahead(1).kind != .ident) {
            self.p = save;
            return null;
        }
        const global_name: []const u8 = self.lookahead(1).text;
        const offset: u32 = self.globals.get(global_name) orelse {
            self.p = save;
            return null;
        };
        const wrapper_tag: []const u8 = cast_tag orelse self.global_array_wrappers.get(global_name) orelse
            self.struct_vars.get(global_name) orelse {
            self.p = save;
            return null;
        };
        if (!startsWith(u8, wrapper_tag, "arr_")) {
            self.p = save;
            return null;
        }
        self.p += 2; // & global
        while (self.atText(")")) {
            self.p += 1;
        }
        return .{ .offset = offset, .wrapper_tag = wrapper_tag };
    }

    /// The array field of an element access through a fixed-array global, after its base: `-> array [`. Consumes it and
    /// returns true; returns false, consuming nothing, for any other shape.
    fn parseArrayFieldOpening(self: *Transpiler) bool {
        const is_array_field: bool = self.atText("->") and self.lookahead(1).kind == .ident and
            eql(u8, self.lookahead(1).text, "array") and eql(u8, self.lookahead(2).text, "[");
        if (!is_array_field) {
            return false;
        }
        self.p += 3; // -> array [
        return true;
    }

    /// Parse `( ... (arr_T *) & global ... ) -> array [ idx ]` at self.p (just after a consumed '&'), the cast optional
    /// (`parseArrayWrapperBase`), and return `globalOffset + idx*elemsize`, the address of a fixed-array global's
    /// element. Returns null (without consuming) if the shape doesn't match.
    fn tryArrayWrapperAddr(self: *Transpiler) error{OutOfMemory}!?[]const u8 {
        const save: usize = self.p;
        const base: ArrayWrapperBase = self.parseArrayWrapperBase() orelse return null;
        const info: ArrayInfo = parseArrTag(base.wrapper_tag) orelse {
            self.p = save;
            return null;
        };
        if (!self.parseArrayFieldOpening()) {
            self.p = save;
            return null;
        }
        const idx: []const u8 = try self.parseExpr();
        self.expect("]");
        return try allocPrint(self.gpa, "(({d}) + ({s}) * {d})", .{ base.offset, idx, elemSize(info.elem) });
    }

    /// Store form of the array-wrapper element address:
    /// `((arr_N_T*)&global)->array[idx] = rhs`, the cast optional (`parseArrayWrapperBase`)  ->  heapStore at
    /// off + idx*size. Mirrors tryArrayWrapperAddr but consumes the `= rhs` and emits the store (routing a 64-bit
    /// element through __st64; a struct element is a byte copy). Returns null (without consuming) if the shape -
    /// including the trailing `=` - doesn't match.
    fn tryArrayWrapperStore(self: *Transpiler) error{OutOfMemory}!?[]const u8 {
        const save: usize = self.p;
        const base: ArrayWrapperBase = self.parseArrayWrapperBase() orelse return null;
        // A primitive element (`arr_N_u64`), or a struct one (`arr_N_<struct>`), whose `array` field carries the
        // element struct in its struct_tag.
        const elem: ?Elem = if (parseArrTag(base.wrapper_tag)) |info| info.elem else null;
        const elem_struct: ?[]const u8 = struct_elem: {
            if (elem != null or !self.structs.contains(base.wrapper_tag)) {
                break :struct_elem null;
            }
            const array_field: Field = self.fieldOf(base.wrapper_tag, "array") orelse break :struct_elem null;
            const element_tag: []const u8 = array_field.struct_tag orelse break :struct_elem null;
            break :struct_elem if (self.structs.contains(element_tag)) element_tag else null;
        };
        if (elem == null and elem_struct == null) {
            self.p = save;
            return null;
        }
        if (!self.parseArrayFieldOpening()) {
            self.p = save;
            return null;
        }
        const idx: []const u8 = try self.parseExpr();
        self.expect("]");
        if (!self.atText("=") or eql(u8, self.lookahead(1).text, "=")) {
            self.p = save; // not a plain assignment - let the rvalue path handle it
            return null;
        }
        self.p += 1; // =
        const rhs: []const u8 = try self.parseAssign();
        const off: u32 = base.offset;
        // STRUCT-element wrapper: byte-copy the element struct (rhs is its offset).
        if (elem_struct) |est| {
            const layout: StructLayout = self.structs.get(est) orelse unknown_struct;
            const addr: []const u8 = try allocPrint(self.gpa, "(({d}) + ({s}) * {d})", .{ off, idx, layout.size });
            return try self.structCopy(addr, rhs, layout);
        }
        const e: Elem = elem.?;
        const ety = CType{ .kind = if (e.float) .float else .int, .bits = e.bits, .signed = e.signed };
        const addr: []const u8 = try allocPrint(self.gpa, "(({d}) + ({s}) * {d})", .{ off, idx, elemSize(e) });
        return try allocPrint(self.gpa, "({s})", .{try self.heapStore(e, addr, try self.wrap(rhs, ety))});
    }

    /// A store to a scalar field reached through an address taken in place: `((&LVALUE))->field = rhs`, the
    /// parentheses in any depth, the address-of right inside them. Zig 0.17's C backend writes this for an optional
    /// field's null flag when a struct literal is assigned to the field - `((&(&holder)->report))->is_null = false` -
    /// after storing the payload's fields through `*(&...) = v`. The place walker (`parseLValueAddr`) resolves the
    /// address and the field's type; the value is stored through that type. Narrow by design: only when the left
    /// side opens with parentheses around `&`, resolves to a scalar, and a plain `=` follows - an aggregate place is
    /// left to the paths that copy structs. Returns null (without consuming) otherwise.
    fn tryAddressMemberStore(self: *Transpiler) error{OutOfMemory}!?[]const u8 {
        const start_of_statement: usize = self.p;
        if (!self.atText("(")) {
            return null;
        }
        // The shape, looked at before anything is parsed: parentheses, then `&` right inside them.
        var after_parentheses: usize = self.p;
        while (after_parentheses < self.toks.len and eql(u8, self.toks[after_parentheses].text, "(")) {
            after_parentheses += 1;
        }
        const opens_with_address_of: bool = after_parentheses < self.toks.len and
            eql(u8, self.toks[after_parentheses].text, "&");
        if (!opens_with_address_of) {
            return null;
        }
        // The place itself - its address and its type - from the place walker.
        const place: LValue = (try self.parseLValueAddr()) orelse {
            self.p = start_of_statement;
            return null;
        };
        // Only a plain `=` to a scalar: a compound assignment (`+=`, its own token) and a struct-typed place are left
        // to the paths that handle them.
        const is_plain_assignment: bool = self.atText("=") and !eql(u8, self.lookahead(1).text, "=");
        const is_scalar_place: bool = place.tag == null;
        if (!is_scalar_place or !is_plain_assignment) {
            self.p = start_of_statement;
            return null;
        }
        self.p += 1; // =
        const stored_expression: []const u8 = try self.parseAssign();
        const place_type = CType{
            .kind = if (place.elem.float) .float else .int,
            .bits = place.elem.bits,
            .signed = place.elem.signed,
        };
        // The value made the place's own width and signedness, then stored at its address.
        const stored_value: []const u8 = try self.wrap(stored_expression, place_type);
        const store: []const u8 = try self.heapStore(place.elem, place.addr, stored_value);
        return try allocPrint(self.gpa, "({s})", .{store});
    }

    /// Render `arg` (already-emitted JS for a u64 word) as a BigInt-valued expression.
    /// A bare integer literal is turned into a BigInt LITERAL (`123n`) so values above
    /// 2^53 keep full precision - `BigInt(18446744072709551609)` would first round the
    /// Number literal and lose the low bits. Non-literal expressions use `BigInt(...)`.
    fn bigLit(self: *Transpiler, arg: []const u8) error{OutOfMemory}![]const u8 {
        var s: []const u8 = arg;
        if (s.len >= 2 and s[0] == '(' and s[s.len - 1] == ')') {
            s = s[1 .. s.len - 1]; // one paren layer
        }
        var neg: []const u8 = "";
        if (s.len > 0 and s[0] == '-') {
            neg = "-";
            s = s[1..];
        }
        const is_int: bool = blk: {
            if (s.len == 0) {
                break :blk false;
            }
            if (s.len > 2 and s[0] == '0' and (s[1] == 'x' or s[1] == 'X')) {
                for (s[2..]) |ch| {
                    if (!std.ascii.isHex(ch)) {
                        break :blk false;
                    }
                }
                break :blk true;
            }
            for (s) |ch| {
                if (ch < '0' or ch > '9') {
                    break :blk false;
                }
            }
            break :blk true;
        };
        if (is_int) {
            return allocPrint(self.gpa, "{s}{s}n", .{ neg, s });
        }
        return allocPrint(self.gpa, "BigInt({s})", .{arg});
    }

    /// Lower a 128-bit C-backend helper call `zig_<op>_<u|i>128(args...)` to a BigInt
    /// expression. Returns null for ops we don't model yet (caller emits a loud marker).
    /// A u128/i128 value is represented as a BigInt; `lo`/`hi` convert a 64-bit word to a
    /// Number at the boundary (lossy beyond 2^53 - the same limit as the 64-bit ABI).
    /// True if `name` is a wide-integer arithmetic helper `zig_<op>_<u|i><64|128>` for
    /// an op bigIntWide lowers - so it can be intercepted BEFORE its args are consumed,
    /// while clz/ctz/popcount/overflow helpers (same _u64 tail) fall through.
    fn isWideArith(self: *Transpiler, name: []const u8) bool {
        _ = self;
        if (!startsWith(u8, name, "zig_")) {
            return false;
        }
        var i: usize = name.len;
        while (i > 0 and name[i - 1] >= '0' and name[i - 1] <= '9') {
            i -= 1;
        }
        const w: []const u8 = name[i..];
        if (!(eql(u8, w, "64") or eql(u8, w, "128"))) {
            return false;
        }
        if (i < 6 or name[i - 2] != '_' or (name[i - 1] != 'u' and name[i - 1] != 'i')) {
            return false;
        }
        const op: []const u8 = name[4 .. i - 2];
        // Both spellings of the renamed ops (1857: div_trunc -> divTrunc), for
        // the reason given at the narrow div/mod block: c2js transpiles C, and
        // the C it is handed may come from either toolchain.
        const ops = [_][]const u8{
            "make", "lo",   "hi",  "addw",      "subw",     "mulw", "shlw",
            "shl",  "shrw", "shr", "and",       "or",       "xor",  "not",
            "add",  "sub",  "mul", "div_trunc", "divTrunc", "rem",  "cmp",
        };
        for (ops) |o| {
            if (eql(u8, op, o)) {
                return true;
            }
        }
        return false;
    }

    /// Records a construct this converter does not model, at token `token_index`, with its C line: a diagnostic
    /// (`noteDiag`), so the run fails rather than produce output that is silently wrong.
    fn noteUnmodeledAt(
        self: *Transpiler,
        token_index: usize,
        comptime what: []const u8,
    ) void {
        const line_index: usize = @min(token_index, self.toks.len - 1);
        const token: Token = self.toks[line_index];
        const message: []const u8 = allocPrint(
            self.gpa,
            "C line {d}, at {s}: " ++ what,
            .{ token.line, token.text },
        ) catch what;
        self.noteDiag(message);
    }

    /// Records a constant in an initializer this converter cannot read. Such a constant is written into the data image,
    /// where it would read back as zero - a silently wrong value - so it joins the run's diagnostics (`noteDiag`): the
    /// conversion fails, naming the C line and the constant's text.
    fn noteUnreadableConstant(self: *Transpiler, token_index: usize) void {
        const token: Token = self.toks[token_index];
        const message: []const u8 = allocPrint(
            self.gpa,
            "C line {d}: the constant {s} in an initializer is not a form c2js reads; it would read back as 0",
            .{ token.line, token.text },
        ) catch "a constant in an initializer is not a form c2js reads; it would read back as 0";
        self.noteDiag(message);
    }

    /// Record a place where c2js had to GUESS rather than model. Reported at the
    /// end of the run alongside the `/*?...*/` markers: a guessed width silently
    /// drops a mask or a sign-extension, which is the same silently-wrong-value
    /// class as a marker, just without a visible trace in the emitted JS.
    fn noteDiag(self: *Transpiler, msg: []const u8) void {
        // The COUNT is what the gate tests and it cannot fail; storing the text
        // is a nicety. So an allocation failure here costs us a message, never a
        // silently green build.
        self.diag_count += 1;
        // lint:off catch-suppression: count already recorded above; text is best-effort
        self.diags.append(self.gpa, msg) catch {};
    }

    /// Parse zig.h's trailing `bits` argument (arrives as `UINT8_C(N)`, already
    /// unwrapped to `N` by the literal handler). On failure keep going with
    /// `dflt` so the transpile still reports everything at once, but RECORD it -
    /// a wrong width means a dropped mask on every sub-width integer downstream.
    fn bitsArg(self: *Transpiler, e: []const u8, dflt: u16) u16 {
        const text: []const u8 = trim(u8, e, "() ");
        return parseInt(u16, text, 10) catch {
            const msg: []const u8 = allocPrint(
                self.gpa,
                "could not parse a cast width from '{s}'; guessed {d} (mask/sign-extend may be wrong)",
                .{ text, dflt },
            ) catch return dflt;
            self.noteDiag(msg);
            return dflt;
        };
    }

    /// A C-backend integer cast helper, matched by name.
    const CastHelper = struct {
        dst_bits: u16,
        dst_signed: bool,
        has_bits_arg: bool,
    };

    /// Match `zig_<u|i><dw>_<op>_<u|i><sw>` (op = intCast | truncate | bitCast),
    /// the spelling Zig's C backend uses for integer casts. Returns the
    /// DESTINATION width and signedness, plus whether the call carries zig.h's
    /// trailing `bits` argument. Returns null for any other name.
    fn castHelper(self: *Transpiler, name: []const u8) ?CastHelper {
        _ = self;
        if (!startsWith(u8, name, "zig_")) {
            return null;
        }
        var i: usize = "zig_".len;
        if (i >= name.len or (name[i] != 'u' and name[i] != 'i')) {
            return null;
        }
        const dst_signed: bool = name[i] == 'i';
        i += 1;
        const dw_start: usize = i;
        while (i < name.len and name[i] >= '0' and name[i] <= '9') {
            i += 1;
        }
        if (i == dw_start or i >= name.len or name[i] != '_') {
            return null;
        }
        const dst_bits: u16 = parseInt(u16, name[dw_start..i], 10) catch return null;
        const rest: []const u8 = name[i + 1 ..];
        const Op = struct { tag: []const u8, bits_arg: bool };
        // zig.h: intCast is value-preserving and takes no `bits`; truncate and
        // bitCast both take one (bitCast forwards straight to truncate).
        const ops = [_]Op{
            .{ .tag = "intCast_", .bits_arg = false },
            .{ .tag = "truncate_", .bits_arg = true },
            .{ .tag = "bitCast_", .bits_arg = true },
        };
        for (ops) |o| {
            if (!startsWith(u8, rest, o.tag)) {
                continue;
            }
            const src: []const u8 = rest[o.tag.len..];
            if (src.len < 2 or (src[0] != 'u' and src[0] != 'i')) {
                return null;
            }
            return .{ .dst_bits = dst_bits, .dst_signed = dst_signed, .has_bits_arg = o.bits_arg };
        }
        return null;
    }

    /// Lower a wide-integer C-backend helper call `zig_<op>_<u|i><width>(args...)` to a
    /// BigInt expression, for width 64 or 128. Returns null for ops we don't model yet
    /// (caller emits a loud marker). The value is a BigInt; `lo`/`hi` (128-bit only)
    /// convert a 64-bit word to a Number (lossy beyond 2^53, same as a wide @truncate).
    fn bigIntWide(
        self: *Transpiler,
        name: []const u8,
        args: []const []const u8,
    ) error{OutOfMemory}!?[]const u8 {
        if (!startsWith(u8, name, "zig_")) {
            return null;
        }
        // Parse the trailing width digits, then the `_u`/`_i` before them.
        var i: usize = name.len;
        while (i > 0 and name[i - 1] >= '0' and name[i - 1] <= '9') {
            i -= 1;
        }
        const width_str: []const u8 = name[i..]; // "64" / "128"
        if (!(eql(u8, width_str, "64") or eql(u8, width_str, "128"))) {
            return null;
        }
        if (i < 6 or name[i - 2] != '_' or (name[i - 1] != 'u' and name[i - 1] != 'i')) {
            return null;
        }
        const signed: bool = name[i - 1] == 'i';
        const op: []const u8 = name[4 .. i - 2]; // between "zig_" and "_{u,i}<width>"
        const mask: []const u8 = if (signed) "asIntN" else "asUintN";
        // Result is a BigInt of `width` bits, EXCEPT lo/hi which extract a u64 as a Number.
        const is_u64_extract: bool = eql(u8, op, "lo") or eql(u8, op, "hi");
        const wide_bits: u16 = if (eql(u8, width_str, "128")) 128 else 64;
        self.last_w = if (is_u64_extract) 0 else wide_bits;
        // `not`, `lo` and `hi` take one operand; every other operation two. A call with fewer is malformed C.
        const is_unary_operation: bool = eql(u8, op, "not") or eql(u8, op, "lo") or eql(u8, op, "hi");
        const operand_count: usize = if (is_unary_operation) 1 else 2;
        if (args.len < operand_count) {
            self.noteUnmodeledAt(self.p -| 1, "a zig.h wide-integer helper called with fewer operands than it takes");
        }
        const a: []const u8 = if (args.len > 0) args[0] else "0";
        const b: []const u8 = if (args.len > 1) args[1] else "0";
        // wrapping ops carry the result bit-width as their last arg; default to width_str.
        const bits: []const u8 = if (args.len > 2) args[2] else width_str;
        if (eql(u8, op, "make")) {
            // combine two u64 words (hi, lo) into a 128-bit BigInt (128-bit only)
            const comb: []const u8 = try allocPrint(
                self.gpa,
                "((BigInt.asUintN(64,{s})<<64n)|BigInt.asUintN(64,{s}))",
                .{ try self.bigLit(a), try self.bigLit(b) },
            );
            return if (signed) try allocPrint(self.gpa, "BigInt.asIntN({s},{s})", .{ width_str, comb }) else comb;
        }
        if (eql(u8, op, "lo")) {
            return try allocPrint(self.gpa, "Number(BigInt.asUintN(64,{s}))", .{a});
        }
        if (eql(u8, op, "hi")) {
            return try allocPrint(self.gpa, "Number(BigInt.asUintN(64,({s})>>64n))", .{a});
        }
        if (eql(u8, op, "addw")) {
            return try allocPrint(self.gpa, "BigInt.{s}({s},({s})+({s}))", .{ mask, bits, a, b });
        }
        if (eql(u8, op, "subw")) {
            return try allocPrint(self.gpa, "BigInt.{s}({s},({s})-({s}))", .{ mask, bits, a, b });
        }
        if (eql(u8, op, "mulw")) {
            return try allocPrint(self.gpa, "BigInt.{s}({s},({s})*({s}))", .{ mask, bits, a, b });
        }
        if (eql(u8, op, "shlw") or eql(u8, op, "shl")) {
            return try allocPrint(self.gpa, "BigInt.{s}({s},({s})<<BigInt({s}))", .{ mask, bits, a, b });
        }
        if (eql(u8, op, "shr") or eql(u8, op, "shrw")) {
            // BigInt >> is arithmetic; for unsigned the value is non-negative so it matches
            // a logical shift, and re-narrowing keeps a signed result in range.
            return if (signed)
                try allocPrint(self.gpa, "BigInt.asIntN({s},({s})>>BigInt({s}))", .{ width_str, a, b })
            else
                try allocPrint(self.gpa, "(({s})>>BigInt({s}))", .{ a, b });
        }
        if (eql(u8, op, "and")) {
            return try allocPrint(self.gpa, "(({s})&({s}))", .{ a, b });
        }
        if (eql(u8, op, "or")) {
            return try allocPrint(self.gpa, "(({s})|({s}))", .{ a, b });
        }
        if (eql(u8, op, "xor")) {
            return try allocPrint(self.gpa, "(({s})^({s}))", .{ a, b });
        }
        if (eql(u8, op, "not")) {
            // `not` carries its width as the SECOND arg, not the third: the
            // generic `bits` above is for the three-arg wrapping ops (a, b, bits),
            // and `zig_not_uN(x, bits)` has only two. A u48 arrives as
            // `zig_not_u64(x, 48)` and must mask at 48 - masking at the uint64_t
            // STORAGE width leaves all 16 bits above the declared width set, so
            // `~x` compared against `x ^ maxInt(48)` disagreed. (Signed is
            // indifferent: `~x` of a sign-extended iN is already in range at
            // either width, matching zig.h, which ignores `bits` for the i form.)
            const not_bits: []const u8 = if (args.len > 1) args[1] else width_str;
            return try allocPrint(self.gpa, "BigInt.{s}({s},~({s}))", .{ mask, not_bits, a });
        }
        // Non-wrapping-named arithmetic (current C backend emits `zig_add_u128`,
        // `zig_mul_u128`, ... without the trailing `w` and with no explicit bits
        // arg). For u128/i128 the operation still wraps mod 2^width, so mask to the
        // full width. div_trunc/rem truncate toward zero (BigInt `/` and `%` already
        // do, matching Zig's div_trunc for both signs); their result is within the
        // operand range so the mask is a safety no-op.
        if (eql(u8, op, "add")) {
            return try allocPrint(self.gpa, "BigInt.{s}({s},({s})+({s}))", .{ mask, width_str, a, b });
        }
        if (eql(u8, op, "sub")) {
            return try allocPrint(self.gpa, "BigInt.{s}({s},({s})-({s}))", .{ mask, width_str, a, b });
        }
        if (eql(u8, op, "mul")) {
            return try allocPrint(self.gpa, "BigInt.{s}({s},({s})*({s}))", .{ mask, width_str, a, b });
        }
        if (eql(u8, op, "div_trunc") or eql(u8, op, "divTrunc")) {
            return try allocPrint(self.gpa, "BigInt.{s}({s},({s})/({s}))", .{ mask, width_str, a, b });
        }
        if (eql(u8, op, "rem")) {
            return try allocPrint(self.gpa, "BigInt.{s}({s},({s})%({s}))", .{ mask, width_str, a, b });
        }
        if (eql(u8, op, "cmp")) {
            // zig_cmp_<T>(a, b) -> i32 in {-1, 0, 1}. The result is a small Number,
            // not a wide BigInt, so reset the width tracker accordingly.
            self.last_w = 0;
            return try allocPrint(self.gpa, "(({s})<({s})?-1:({s})>({s})?1:0)", .{ a, b, a, b });
        }
        return null; // anything still unmodeled - caller emits a loud marker
    }

    /// What a zig.h helper for integers wider than 128 bits takes and gives (`bigIntForm`). Such an integer lives in
    /// memory - the C backend declares it as a `struct int_128xN` of 128-bit limbs, low limb first - and every helper
    /// takes its address, with the signedness and width to read it at as its last two arguments.
    const BigIntForm = union(enum) {
        /// `zig_<op>_big(res, lhs, rhs, is_signed, bits)`: `*res = lhs op rhs`, the text the JavaScript operator, or
        /// `min` or `max`.
        binary: []const u8,
        /// `zig_not_big(res, arg, is_signed, bits)`: `*res = ~arg`.
        not,
        /// `zig_shl_big(res, lhs, shift, is_signed, bits)`, `zig_shlw_big` and `zig_shr_big`, the text the JavaScript
        /// operator: the shift amount is a value, not an address.
        shift: []const u8,
        /// `zig_clz_big(arg, is_signed, bits)` and `zig_ctz_big`, the text the prelude function: a count, a Number.
        count: []const u8,
        /// `zig_cmp_big(lhs, rhs, is_signed, bits)`: -1, 0 or 1.
        compare,
        /// `zig_big_intCast_u128(res, value, res_is_signed, res_bits)` and `zig_big_truncate_<u|i><w>`: a value of at
        /// most 128 bits, stored as a wide integer.
        from_value,
        /// `zig_big_intCast_big(res, arg, res_is_signed, res_bits, arg_is_signed, arg_bits)` and
        /// `zig_big_truncate_big`: a wide integer stored as another.
        from_big,
        /// `zig_big_bitCast_big(res, arg, res_is_signed, bits)`: the same `bits` of a wide integer, read at the
        /// result's signedness - an i256 as a u256, or back.
        bit_cast,
        /// `zig_u128_intCast_big(arg, arg_is_signed, arg_bits)`: a wide integer read as the type the name begins with.
        cast_to: CType,
        /// `zig_u128_truncate_big(arg, res_bits, arg_is_signed, arg_bits)`: its low `res_bits`, as that type.
        truncate_to: CType,

        fn argumentCount(form: BigIntForm) usize {
            return switch (form) {
                .count, .cast_to => 3,
                .not, .compare, .from_value, .bit_cast, .truncate_to => 4,
                .binary, .shift => 5,
                .from_big => 6,
            };
        }
    };

    /// The form of `name` if it is a zig.h helper for integers wider than 128 bits that c2js lowers (`bigIntMemory`),
    /// else null. Division, remainder, and the overflow and saturating forms are not lowered: they reach the
    /// unhandled-helper marker, which fails the run.
    fn bigIntForm(name: []const u8) ?BigIntForm {
        // Its own argument list: no source signedness or width, one `bits` for both sides. (`zig_big_bitCast_f80`, an
        // f80's bits, is not lowered: c2js models no f80.)
        if (eql(u8, name, "zig_big_bitCast_big")) {
            return .bit_cast;
        }
        // A value or a wide integer stored as a wide integer: `zig_big_intCast_u128`, `zig_big_truncate_big`.
        for ([_][]const u8{ "zig_big_intCast_", "zig_big_truncate_" }) |prefix| {
            if (startsWith(u8, name, prefix)) {
                const source: []const u8 = name[prefix.len..];
                if (eql(u8, source, "big")) {
                    return .from_big;
                }
                if (integerTypeNamed(source) != null) {
                    return .from_value;
                }
                return null;
            }
        }
        if (!startsWith(u8, name, "zig_") or !endsWith(u8, name, "_big")) {
            return null;
        }
        const middle: []const u8 = name["zig_".len .. name.len - "_big".len];
        // A wide integer read as a value: `zig_u128_intCast_big`, `zig_u32_truncate_big`.
        for ([_][]const u8{ "_intCast", "_truncate" }) |cast_name| {
            if (endsWith(u8, middle, cast_name)) {
                const result_type: CType = integerTypeNamed(middle[0 .. middle.len - cast_name.len]) orelse return null;
                if (eql(u8, cast_name, "_intCast")) {
                    return .{ .cast_to = result_type };
                }
                return .{ .truncate_to = result_type };
            }
        }
        const Binary = struct { name: []const u8, operator: []const u8 };
        for ([_]Binary{
            .{ .name = "add", .operator = "+" },   .{ .name = "addw", .operator = "+" },
            .{ .name = "sub", .operator = "-" },   .{ .name = "subw", .operator = "-" },
            .{ .name = "mul", .operator = "*" },   .{ .name = "mulw", .operator = "*" },
            .{ .name = "and", .operator = "&" },   .{ .name = "or", .operator = "|" },
            .{ .name = "xor", .operator = "^" },   .{ .name = "min", .operator = "min" },
            .{ .name = "max", .operator = "max" },
        }) |binary| {
            if (eql(u8, middle, binary.name)) {
                return .{ .binary = binary.operator };
            }
        }
        if (eql(u8, middle, "not")) {
            return .not;
        }
        if (eql(u8, middle, "shl") or eql(u8, middle, "shlw")) {
            return .{ .shift = "<<" };
        }
        if (eql(u8, middle, "shr")) {
            return .{ .shift = ">>" };
        }
        if (eql(u8, middle, "clz")) {
            return .{ .count = "__clzbig" };
        }
        if (eql(u8, middle, "ctz")) {
            return .{ .count = "__ctzbig" };
        }
        if (eql(u8, middle, "cmp")) {
            return .compare;
        }
        return null;
    }

    /// The integer type zig.h names `text` in a helper's name - `u128`, `i32` - or null for any other text.
    fn integerTypeNamed(text: []const u8) ?CType {
        if (text.len < 2 or (text[0] != 'u' and text[0] != 'i')) {
            return null;
        }
        const bits: u16 = parseInt(u16, text[1..], 10) catch return null;
        if (bits == 0 or bits > 128) {
            return null;
        }
        return .{ .kind = .int, .bits = bits, .signed = text[0] == 'i' };
    }

    /// Lowers a call of a zig.h helper for integers wider than 128 bits (`bigIntForm`), or returns null - having
    /// consumed nothing - for any other name. A wide integer is read from memory as one BigInt at the helper's
    /// signedness and width (`__ldbig`), and a result is written back masked to them (`__stbig`), so the arithmetic is
    /// JavaScript's own exact BigInt arithmetic. A result that is a value - a count, a comparison, a cast to at most
    /// 128 bits - takes the domain of its type: a Number up to 32 bits, a BigInt past.
    fn bigIntMemory(self: *Transpiler, name: []const u8) error{OutOfMemory}!?[]const u8 {
        const form: BigIntForm = bigIntForm(name) orelse return null;
        if (!self.atText("(")) {
            return null;
        }
        self.p += 1;
        var arguments: ArrayList([]const u8) = .empty;
        while (self.current().kind != .eof and !self.atText(")")) {
            try arguments.append(self.gpa, try self.parseAssign());
            if (!self.consume(",")) {
                break;
            }
        }
        self.expect(")");
        self.last_w = 0;
        const a: []const []const u8 = arguments.items;
        if (a.len != form.argumentCount()) {
            self.noteUnmodeledAt(self.p -| 1, "a zig.h big-integer helper called with a wrong argument count");
            return try allocPrint(self.gpa, "/*?big-helper-arguments:{s}*/ 0", .{name});
        }
        switch (form) {
            .binary => |operator| {
                const signed: bool = self.signednessArg(a[3]);
                const bits: u16 = self.bitsArg(a[4], 0);
                const lhs: []const u8 = try self.bigLoad(a[1], signed, bits);
                const rhs: []const u8 = try self.bigLoad(a[2], signed, bits);
                const is_min: bool = eql(u8, operator, "min");
                const is_max: bool = eql(u8, operator, "max");
                const value: []const u8 = if (is_min or is_max)
                    try allocPrint(self.gpa, "(({s}){s}({s})?({s}):({s}))", .{
                        lhs, if (is_min) "<" else ">", rhs, lhs, rhs,
                    })
                else
                    try allocPrint(self.gpa, "({s}){s}({s})", .{ lhs, operator, rhs });
                return try self.bigStore(a[0], value, signed, bits);
            },
            .not => {
                const signed: bool = self.signednessArg(a[2]);
                const bits: u16 = self.bitsArg(a[3], 0);
                const value: []const u8 = try allocPrint(self.gpa, "~({s})", .{try self.bigLoad(a[1], signed, bits)});
                return try self.bigStore(a[0], value, signed, bits);
            },
            .shift => |operator| {
                // A signed `>>` reads the integer sign-extended, so BigInt's arithmetic shift is zig.h's; an unsigned
                // one reads it non-negative, where the arithmetic shift is the logical one.
                const signed: bool = self.signednessArg(a[3]);
                const bits: u16 = self.bitsArg(a[4], 0);
                const lhs: []const u8 = try self.bigLoad(a[1], signed, bits);
                const value: []const u8 = try allocPrint(self.gpa, "({s}){s}BigInt({s})", .{ lhs, operator, a[2] });
                return try self.bigStore(a[0], value, signed, bits);
            },
            .count => |function| {
                const bits: u16 = self.bitsArg(a[2], 0);
                return try allocPrint(self.gpa, "{s}(__ldbig({s},{d}),{d})", .{ function, a[0], bits, bits });
            },
            .compare => {
                const signed: bool = self.signednessArg(a[2]);
                const bits: u16 = self.bitsArg(a[3], 0);
                const lhs: []const u8 = try self.bigLoad(a[0], signed, bits);
                const rhs: []const u8 = try self.bigLoad(a[1], signed, bits);
                return try allocPrint(self.gpa, "(({s})<({s})?-1:({s})>({s})?1:0)", .{ lhs, rhs, lhs, rhs });
            },
            .from_value => {
                // The value is a Number up to 32 bits and a BigInt past; `BigInt()` takes either.
                const signed: bool = self.signednessArg(a[2]);
                const bits: u16 = self.bitsArg(a[3], 0);
                const value: []const u8 = try allocPrint(self.gpa, "BigInt({s})", .{a[1]});
                return try self.bigStore(a[0], value, signed, bits);
            },
            .from_big => {
                const signed: bool = self.signednessArg(a[2]);
                const bits: u16 = self.bitsArg(a[3], 0);
                const source_signed: bool = self.signednessArg(a[4]);
                const source_bits: u16 = self.bitsArg(a[5], 0);
                const value: []const u8 = try self.bigLoad(a[1], source_signed, source_bits);
                return try self.bigStore(a[0], value, signed, bits);
            },
            .bit_cast => {
                // zig.h copies the bytes and re-extends the top one at the result's signedness: the bit pattern at
                // `bits`, read unsigned, stored at the result's signedness.
                const signed: bool = self.signednessArg(a[2]);
                const bits: u16 = self.bitsArg(a[3], 0);
                const value: []const u8 = try self.bigLoad(a[1], false, bits);
                return try self.bigStore(a[0], value, signed, bits);
            },
            .cast_to => |result_type| {
                const source_signed: bool = self.signednessArg(a[1]);
                const source_bits: u16 = self.bitsArg(a[2], 0);
                const value: []const u8 = try self.bigLoad(a[0], source_signed, source_bits);
                return try self.bigValueAs(value, result_type.bits, result_type.signed);
            },
            .truncate_to => |result_type| {
                const result_bits: u16 = self.bitsArg(a[1], result_type.bits);
                const source_signed: bool = self.signednessArg(a[2]);
                const source_bits: u16 = self.bitsArg(a[3], 0);
                const value: []const u8 = try self.bigLoad(a[0], source_signed, source_bits);
                const kept: []const u8 = try allocPrint(self.gpa, "BigInt.{s}({d},{s})", .{
                    if (result_type.signed) "asIntN" else "asUintN", result_bits, value,
                });
                return try self.bigValueAs(kept, result_type.bits, result_type.signed);
            },
        }
    }

    /// The wide integer at address `address`, read as a BigInt at `bits`, sign-extended when `signed`.
    fn bigLoad(
        self: *Transpiler,
        address: []const u8,
        signed: bool,
        bits: u16,
    ) error{OutOfMemory}![]const u8 {
        return allocPrint(self.gpa, "BigInt.{s}({d},__ldbig({s},{d}))", .{
            if (signed) "asIntN" else "asUintN", bits, address, bits,
        });
    }

    /// A store of BigInt `value`, wrapped to `bits` as `signed` says, as the wide integer at address `address`.
    fn bigStore(
        self: *Transpiler,
        address: []const u8,
        value: []const u8,
        signed: bool,
        bits: u16,
    ) error{OutOfMemory}![]const u8 {
        return allocPrint(self.gpa, "__stbig({s},BigInt.{s}({d},{s}),{d})", .{
            address, if (signed) "asIntN" else "asUintN", bits, value, bits,
        });
    }

    /// BigInt `value` as an integer of `bits`: a Number up to 32 bits, a BigInt past - c2js's two value domains, which
    /// the width tracker (`last_w`) is told of.
    fn bigValueAs(
        self: *Transpiler,
        value: []const u8,
        bits: u16,
        signed: bool,
    ) error{OutOfMemory}![]const u8 {
        const wrap_name: []const u8 = if (signed) "asIntN" else "asUintN";
        if (bits <= 32) {
            self.last_w = 0;
            return allocPrint(self.gpa, "Number(BigInt.{s}({d},{s}))", .{ wrap_name, bits, value });
        }
        self.last_w = if (bits <= 64) 64 else 128;
        return allocPrint(self.gpa, "BigInt.{s}({d},{s})", .{ wrap_name, bits, value });
    }

    /// The `is_signed` argument of a zig.h helper - `false` or `true` as the C writes it. Anything else is recorded
    /// (`noteDiag`) and read as unsigned, so the run fails rather than read a wide integer at a guessed signedness.
    fn signednessArg(self: *Transpiler, e: []const u8) bool {
        const text: []const u8 = trim(u8, e, "() ");
        if (eql(u8, text, "true") or eql(u8, text, "1")) {
            return true;
        }
        if (eql(u8, text, "false") or eql(u8, text, "0")) {
            return false;
        }
        const message: []const u8 = allocPrint(
            self.gpa,
            "could not read a signedness from '{s}'; guessed unsigned",
            .{text},
        ) catch "could not read a signedness argument; guessed unsigned";
        self.noteDiag(message);
        return false;
    }

    /// Monomorphic call emission. A facade call (`Value.call`/`callVoid`) carries a
    /// comptime-literal method name, which Zig lowers to a (ptr,len) into a static
    /// data constant. Resolving that constant back to the name at emit time lets us
    /// emit a direct `__H[recv].name(args)` rather than the generic
    /// `__H[o][__jstr(p,l)].call(__H[o], ...)`. A direct, inline-cacheable method call
    /// avoids decoding the name and the dynamic `obj[key]` lookup on every call.
    /// Conservative: a name that does not resolve to a plain identifier at a known
    /// data offset falls back to the exact generic kernel call, so output stays correct.
    fn tryMonoCall(self: *Transpiler, name: []const u8) error{OutOfMemory}!?[]const u8 {
        // Bit i of `numeric_mask` is 1 when arg i is a raw JS number (no `__H[...]` unwrap).
        var numeric_mask: u8 = 0;
        var void_call: bool = false;
        var arity: usize = 0;
        if (eql(u8, name, "js_call_nhv")) {
            numeric_mask = 0b01;
            void_call = true;
            arity = 2;
        } else if (eql(u8, name, "js_call_hnv")) {
            numeric_mask = 0b10;
            void_call = true;
            arity = 2;
        } else if (eql(u8, name, "js_call_nhnv")) {
            numeric_mask = 0b101;
            void_call = true;
            arity = 3;
        } else if (eql(u8, name, "js_call_hhnv")) {
            numeric_mask = 0b100;
            void_call = true;
            arity = 3;
        } else {
            var suffix: []const u8 = undefined;
            if (startsWith(u8, name, "js_calln")) {
                numeric_mask = 0x3F;
                suffix = name["js_calln".len..];
            } else if (startsWith(u8, name, "js_call")) {
                numeric_mask = 0;
                suffix = name["js_call".len..];
            } else {
                return null;
            }
            var ds: []const u8 = suffix;
            if (ds.len > 0 and ds[ds.len - 1] == 'v') {
                void_call = true;
                ds = ds[0 .. ds.len - 1];
            }
            if (ds.len != 1 or ds[0] < '0' or ds[0] > '6') {
                return null; // not js_callN / excludes js_call_n
            }
            arity = ds[0] - '0';
        }

        if (!self.atText("(")) {
            return null;
        }
        self.p += 1;
        var args: ArrayList([]const u8) = .empty;
        while (self.current().kind != .eof and !self.atText(")")) {
            try args.append(self.gpa, try self.parseAssign());
            if (!self.consume(",")) {
                break;
            }
        }
        self.expect(")");
        // every js_call*(o, p, l, ...arity args). Anything off-shape -> exact rebuild.
        if (args.items.len != 3 + arity) {
            return try self.rebuildCall(name, args.items);
        }
        const recv: []const u8 = args.items[0];
        const off: usize = parseDecimalLit(args.items[1]) orelse return try self.rebuildCall(name, args.items);
        const len: usize = parseDecimalLit(args.items[2]) orelse return try self.rebuildCall(name, args.items);
        if (off < self.data_base) {
            return try self.rebuildCall(name, args.items);
        }
        const di: usize = off - self.data_base;
        if (di + len > self.data.items.len) {
            return try self.rebuildCall(name, args.items);
        }
        const nm: []const u8 = self.data.items[di .. di + len];
        if (!isJsIdent(nm)) {
            return try self.rebuildCall(name, args.items); // dashes/empty -> fall back
        }

        var ca: ArrayList(u8) = .empty;
        for (args.items[3..], 0..) |a, i| {
            if (i > 0) {
                try ca.appendSlice(self.gpa, ", ");
            }
            const bit: u8 = @as(u8, 1) << @as(u3, @intCast(i));
            if ((numeric_mask & bit) != 0) {
                try ca.appendSlice(self.gpa, a); // raw number, no handle
            } else {
                try ca.appendSlice(self.gpa, "__H[");
                try ca.appendSlice(self.gpa, a);
                try ca.append(self.gpa, ']');
            }
        }
        const body: []const u8 = try allocPrint(self.gpa, "__H[{s}].{s}({s})", .{ recv, nm, ca.items });
        if (void_call) {
            return body;
        }
        return try allocPrint(self.gpa, "__href({s})", .{body});
    }

    /// Re-emit the exact normal kernel call from already-parsed args (the safe fallback
    /// when a name can't be resolved). Identical to what the ordinary path would emit.
    fn rebuildCall(
        self: *Transpiler,
        name: []const u8,
        args: [][]const u8,
    ) error{OutOfMemory}![]const u8 {
        var b: ArrayList(u8) = .empty;
        try b.appendSlice(self.gpa, name);
        try b.append(self.gpa, '(');
        for (args, 0..) |a, i| {
            if (i > 0) {
                try b.appendSlice(self.gpa, ", ");
            }
            try b.appendSlice(self.gpa, a);
        }
        try b.append(self.gpa, ')');
        return b.items;
    }

    /// Monomorphic property access - the get/set analogue of tryMonoCall. A facade
    /// `.get`/`.set`/`.getNum`/`.set`(numeric) also carries a comptime-literal property
    /// name; resolve it and emit `__H[o].name` / `__H[o].name = ...` directly instead of
    /// the dynamic `__H[o][__jstr(p,l)]`. Same conservative fallback to the exact kernel.
    fn tryMonoProp(self: *Transpiler, name: []const u8) error{OutOfMemory}!?[]const u8 {
        const is_get = eql(u8, name, "js_get");
        const is_getn = eql(u8, name, "js_get_num");
        const is_set = eql(u8, name, "js_set");
        const is_setn = eql(u8, name, "js_set_num");
        if (!(is_get or is_getn or is_set or is_setn)) {
            return null;
        }
        const nargs: usize = if (is_set or is_setn) 4 else 3;

        if (!self.atText("(")) {
            return null;
        }
        self.p += 1;
        var args: ArrayList([]const u8) = .empty;
        while (self.current().kind != .eof and !self.atText(")")) {
            try args.append(self.gpa, try self.parseAssign());
            if (!self.consume(",")) {
                break;
            }
        }
        self.expect(")");
        if (args.items.len != nargs) {
            return try self.rebuildCall(name, args.items);
        }
        const recv: []const u8 = args.items[0];
        const off: usize = parseDecimalLit(args.items[1]) orelse return try self.rebuildCall(name, args.items);
        const len: usize = parseDecimalLit(args.items[2]) orelse return try self.rebuildCall(name, args.items);
        if (off < self.data_base) {
            return try self.rebuildCall(name, args.items);
        }
        const di: usize = off - self.data_base;
        if (di + len > self.data.items.len) {
            return try self.rebuildCall(name, args.items);
        }
        const nm: []const u8 = self.data.items[di .. di + len];
        if (!isJsIdent(nm)) {
            return try self.rebuildCall(name, args.items);
        }

        if (is_get) {
            return try allocPrint(self.gpa, "__href(__H[{s}].{s})", .{ recv, nm });
        }
        if (is_getn) {
            return try allocPrint(self.gpa, "(+__H[{s}].{s})", .{ recv, nm });
        }
        if (is_setn) {
            return try allocPrint(self.gpa, "__H[{s}].{s} = {s}", .{ recv, nm, args.items[3] });
        }
        return try allocPrint(self.gpa, "__H[{s}].{s} = __H[{s}]", .{ recv, nm, args.items[3] }); // is_set
    }

    /// Recognized function-like builtins from zig.h / stdint.h.
    /// Returns null if `name` is not such a builtin (=> ordinary call/identifier).
    fn tryBuiltinCall(self: *Transpiler, name: []const u8) error{OutOfMemory}!?[]const u8 {
        if (try self.tryMonoCall(name)) |m| {
            return m;
        }
        if (try self.tryMonoProp(name)) |m| {
            return m;
        }
        // Noreturn trap primitives: a reached `unreachable`, an explicit @trap(), or the
        // tail of a panic chain (a safety check that failed). These MUST halt - emit a
        // throw so integer-overflow / bounds / reached-unreachable panics in Debug &
        // ReleaseSafe builds are loud, instead of being dropped (zig.h lowers them as
        // function-like macros, which the preprocessor otherwise ignores -> the panic
        // would silently fall through and the wrapped value would be returned).
        if (eql(u8, name, "zig_unreachable") or eql(u8, name, "zig_trap")) {
            if (self.atText("(")) {
                const close: usize = self.matching(self.p, "(", ")");
                self.p = close + 1;
            }
            return try self.gpa.dupe(u8, "__panic('reached unreachable code')");
        }
        // Atomics. Single-threaded wasm: lower to a plain load / store / read-modify-
        // write (memory ordering is a no-op). The C backend emits these as function-
        // like macros the preprocessor ignores, so without this they were SILENTLY
        // DROPPED - an atomic store / RMW vanished and an atomic load left a stale
        // temp. Shapes (the result of a load/RMW is written to the FIRST arg, a local):
        //   zig_atomic_store(ptr, val, order, T, CT)        -> *ptr = val
        //   zig_atomic_load(res, ptr, order, T, CT)         -> res = *ptr
        //   zig_atomicrmw_OP(res, ptr, val, order, T, CT)   -> res = *ptr; *ptr = res OP val
        if (startsWith(u8, name, "zig_atomic_store") or
            startsWith(u8, name, "zig_atomic_load") or
            startsWith(u8, name, "zig_atomicrmw_"))
        {
            if (self.atText("(")) {
                self.p += 1;
                var args: ArrayList([]const u8) = .empty;
                while (self.current().kind != .eof and !self.atText(")")) {
                    try args.append(self.gpa, try self.parseAssign());
                    if (!self.consume(",")) {
                        break;
                    }
                }
                self.expect(")");
                // Element type = the Zig width token (u8/i32/u64/u40/...) among the args.
                var elem: Elem = .{ .bits = 32, .signed = false, .float = false };
                for (args.items) |a| {
                    if (elemFromName(a)) |e2| {
                        elem = e2;
                        break;
                    }
                }
                const ity: CType = .{ .kind = .int, .bits = elem.bits, .signed = elem.signed };
                if (startsWith(u8, name, "zig_atomic_store")) {
                    if (args.items.len >= 2) {
                        const v: []const u8 = try self.wrap(args.items[1], ity);
                        return try self.heapStore(elem, args.items[0], v);
                    }
                } else if (startsWith(u8, name, "zig_atomic_load")) {
                    if (args.items.len >= 2) {
                        const ld: []const u8 = try self.heapLoad(elem, args.items[1]);
                        return try allocPrint(self.gpa, "{s} = {s}", .{ args.items[0], ld });
                    }
                } else {
                    const op_s: []const u8 = name["zig_atomicrmw_".len..];
                    if (args.items.len >= 3) {
                        const res: []const u8 = args.items[0];
                        const ptr: []const u8 = args.items[1];
                        const val: []const u8 = args.items[2];
                        const ld: []const u8 = try self.heapLoad(elem, ptr);
                        const newv: ?[]const u8 = if (eql(u8, op_s, "add"))
                            try allocPrint(self.gpa, "{s} + {s}", .{ res, val })
                        else if (eql(u8, op_s, "sub"))
                            try allocPrint(self.gpa, "{s} - {s}", .{ res, val })
                        else if (eql(u8, op_s, "xchg"))
                            try self.gpa.dupe(u8, val)
                        else if (eql(u8, op_s, "and"))
                            try allocPrint(self.gpa, "{s} & {s}", .{ res, val })
                        else if (eql(u8, op_s, "or"))
                            try allocPrint(self.gpa, "{s} | {s}", .{ res, val })
                        else if (eql(u8, op_s, "xor"))
                            try allocPrint(self.gpa, "{s} ^ {s}", .{ res, val })
                        else if (eql(u8, op_s, "nand"))
                            try allocPrint(self.gpa, "~({s} & {s})", .{ res, val })
                        else
                            null;
                        if (newv) |nv| {
                            const wrapped: []const u8 = try self.wrap(nv, ity);
                            const st: []const u8 = try self.heapStore(elem, ptr, wrapped);
                            return try allocPrint(self.gpa, "({s} = {s}, {s})", .{ res, ld, st });
                        }
                    }
                }
                return try allocPrint(self.gpa, "/*?unhandled-atomic:{s}*/ 0", .{name});
            }
        }
        // @wasmMemorySize(idx) / @wasmMemoryGrow(idx, delta). The memory index is
        // always 0 in wasm32; size returns the current page count, grow extends the
        // (resizable) linear memory and returns the OLD page count or -1.
        if (eql(u8, name, "zig_wasm_memory_size") or eql(u8, name, "zig_wasm_memory_grow")) {
            if (self.atText("(")) {
                self.p += 1;
                var args: ArrayList([]const u8) = .empty;
                while (self.current().kind != .eof and !self.atText(")")) {
                    try args.append(self.gpa, try self.parseAssign());
                    if (!self.consume(",")) {
                        break;
                    }
                }
                self.expect(")");
                self.last_w = 0; // a page count is a plain 32-bit Number
                if (eql(u8, name, "zig_wasm_memory_size")) {
                    return try self.gpa.dupe(u8, "__wmsize()");
                }
                const delta: []const u8 = if (args.items.len >= 2) args.items[1] else "0";
                self.grows_memory = true;
                return try allocPrint(self.gpa, "__wmgrow({s})", .{delta});
            }
        }
        // Wide-integer (64/128) arithmetic via BigInt. JS Number is exact only to
        // 2^53, so genuine u64/i64 and all u128/i128 are BigInts. The C backend routes
        // WRAPPING add/sub/mul/shift (and 128-bit bitwise) through zig_<op>_<u|i><width>
        // helpers; we lower those to BigInt. clz/ctz/popcount/overflow helpers also end
        // in _u64 but have their own handlers below, so isWideArith() matches only the
        // recognized arithmetic ops (checked BEFORE consuming args, so the rest fall
        // through). A recognized-but-unmodeled wide op (e.g. 128-bit div) stays loud.
        if (self.isWideArith(name)) {
            if (self.atText("(")) {
                self.p += 1;
                var args: ArrayList([]const u8) = .empty;
                while (self.current().kind != .eof and !self.atText(")")) {
                    try args.append(self.gpa, try self.parseAssign());
                    if (!self.consume(",")) {
                        break;
                    }
                }
                self.expect(")");
                if (try self.bigIntWide(name, args.items)) |js| {
                    return js;
                }
            }
            return try self.gpa.dupe(
                u8,
                "/*?wideint-helper-unmodeled: this 64/128-bit op isn't lowered to BigInt yet*/ 0n",
            );
        }
        // Integers wider than 128 bits: kept in memory and handed to zig.h's `_big` helpers by address. Zig's float
        // formatter (std/fmt/fp.zig) multiplies two u128s into a u256 in ReleaseSmall, so any program printing a float
        // reaches these. Checked before the bit builtins below, whose `zig_clz_` prefix `zig_clz_big` also has.
        if (try self.bigIntMemory(name)) |js| {
            return js;
        }
        // @returnAddress() / zig_return_address(): the caller's code address. There
        // are no code addresses in the transpiled JS, and the value is only ever used
        // for diagnostics (panic traces, allocator bookkeeping) that don't apply here,
        // so lower it to 0 instead of surfacing an unhandled-helper marker. (Appears
        // in Debug/ReleaseSafe builds, inside the panic machinery.)
        if (eql(u8, name, "zig_return_address")) {
            if (self.atText("(")) {
                const close: usize = self.matching(self.p, "(", ")");
                self.p = close + 1;
            }
            return try self.gpa.dupe(u8, "0");
        }

        // scalars as `memcpy(&dst, &src, N)` - a byte reinterpretation through the
        // addresses of two locals. Local scalars aren't heap-backed (they're JS
        // variables), so a literal heap memcpy is meaningless here. Reinterpret
        // the bits correctly by staging through a typed-view scratch slot: store
        // src via its own view (its bit pattern), load dst via dst's view. This is
        // exact for int<->int (e.g. i32<->u32) AND float<->int (e.g. f32<->u32).
        if (eql(u8, name, "memcpy") or eql(u8, name, "memmove")) {
            if (self.atText("(") and eql(u8, self.lookahead(1).text, "&") and
                self.lookahead(2).kind == .ident and
                eql(u8, self.lookahead(3).text, ",") and eql(u8, self.lookahead(4).text, "&") and
                self.lookahead(5).kind == .ident)
            {
                const a_name: []const u8 = self.lookahead(2).text; // dst (&a)
                const b_name: []const u8 = self.lookahead(5).text; // src (&b)
                const scalar = struct {
                    fn isScalar(k: CTypeKind) bool {
                        return k == .int or k == .float or k == .boolean;
                    }
                };
                // Each side is either a local scalar (a JS variable, NOT heap-
                // backed) or a global (heap-backed at a known offset). A common
                // case is `local = @bitCast(CONST)`, where the constant is a global
                // (heap-backed at a known offset); it is resolved here because the
                // normal path would treat the local's *value* as an address.
                // A bitpack-struct (or other address-taken) local is heap-backed at
                // a scratch slot with NO plain JS variable - its canonical location
                // is the slot, exactly like a global. Fold it into the global path so
                // the byte-reinterpret reads/writes the slot instead of a bare name
                // (which was never declared: `t7 is not defined`).
                const a_glob: ?u32 = self.globals.get(a_name) orelse self.scalar_slots.get(a_name);
                const b_glob: ?u32 = self.globals.get(b_name) orelse self.scalar_slots.get(b_name);
                const a_local: ?VarInfo = if (a_glob == null) self.vars.get(a_name) else null;
                const b_local: ?VarInfo = if (b_glob == null) self.vars.get(b_name) else null;
                const a_ok: bool = a_glob != null or (a_local != null and scalar.isScalar(a_local.?.ty.kind));
                const b_ok: bool = b_glob != null or (b_local != null and scalar.isScalar(b_local.?.ty.kind));
                // At least one side must be a local scalar; if BOTH are globals
                // they are heap-backed and the normal memcpy path is correct.
                if (a_ok and b_ok and !(a_glob != null and b_glob != null)) {
                    const close: usize = self.matching(self.p, "(", ")");
                    self.p = close + 1; // consume the whole memcpy(...) call
                    if (self.bitcast_slot == null) {
                        self.bitcast_slot = self.allocScratch(8);
                    }
                    const slot: u32 = self.bitcast_slot.?;
                    if (a_local != null and b_local != null) {
                        // both local: stage src's bits in the slot via src's view,
                        // read back through dst's view (the reinterpretation). A 64-bit
                        // INT uses __st64/__ld[u/i]64 (two 32-bit words, a BigInt) rather
                        // than elemView's __HEAP32 (which holds 4 bytes and can't take a
                        // BigInt); f32/f64 still go through __HEAPF32/F64.
                        const ea: Elem = elemOfTy(a_local.?.ty);
                        const eb: Elem = elemOfTy(b_local.?.ty);
                        const store_expr: []const u8 = if (eb.bits == 64 and !eb.float)
                            try allocPrint(self.gpa, "__st64({d}, ({s}))", .{ slot, b_name })
                        else
                            try allocPrint(
                                self.gpa,
                                "{s}[({d}) >> {d}] = ({s})",
                                .{ elemView(eb), slot, elemShift(eb), b_name },
                            );
                        const load_expr: []const u8 = if (ea.bits == 64 and !ea.float)
                            try allocPrint(self.gpa, "{s}({d})", .{ if (ea.signed) "__ldi64" else "__ldu64", slot })
                        else
                            try allocPrint(self.gpa, "{s}[({d}) >> {d}]", .{ elemView(ea), slot, elemShift(ea) });
                        self.last_w = if (ea.bits == 64 and !ea.float) 64 else 0;
                        return try allocPrint(self.gpa, "({s}, ({s}) = {s})", .{ store_expr, a_name, load_expr });
                    } else if (b_glob) |b_off| {
                        // dst local, src global (`local = @bitCast(CONST)`):
                        // reinterpret the global's bytes as dst's type, in place.
                        // A 64-bit INT dst is a BigInt - read it with __ld[u/i]64
                        // (two words), not a 32-bit typed-view load.
                        const ea: Elem = elemOfTy(a_local.?.ty);
                        const rd: []const u8 = if (ea.bits == 64 and !ea.float)
                            try allocPrint(self.gpa, "{s}({d})", .{ if (ea.signed) "__ldi64" else "__ldu64", b_off })
                        else
                            try allocPrint(self.gpa, "{s}[({d}) >> {d}]", .{ elemView(ea), b_off, elemShift(ea) });
                        self.last_w = if (ea.bits == 64 and !ea.float) 64 else 0;
                        return try allocPrint(self.gpa, "(({s}) = {s})", .{ a_name, rd });
                    } else {
                        // dst global, src local: stage src's bits in the slot via
                        // src's view, then byte-copy them into the global's heap
                        // bytes (reinterpretation-preserving; needs no dst type).
                        const a_off: u32 = a_glob.?;
                        const eb: Elem = elemOfTy(b_local.?.ty);
                        const n: u32 = (@as(u32, eb.bits) + 7) / 8;
                        // A 64-bit src is a BigInt - it must be staged with __st64
                        // (two 32-bit words); a typed-view store (`__HEAPU32[..] =
                        // bigint`) throws "Cannot convert a BigInt value to a number".
                        const stage: []const u8 = if (eb.bits == 64 and !eb.float)
                            try allocPrint(self.gpa, "__st64({d}, ({s}))", .{ slot, b_name })
                        else
                            try allocPrint(
                                self.gpa,
                                "{s}[({d}) >> {d}] = ({s})",
                                .{ elemView(eb), slot, elemShift(eb), b_name },
                            );
                        return try allocPrint(
                            self.gpa,
                            "({s}, __HEAPU8.copyWithin({d}, {d}, {d}))",
                            .{ stage, a_off, slot, slot + n },
                        );
                    }
                }
            }
            // not the scalar idiom -> let the normal call path emit heap memcpy
            return null;
        }
        // non-finite float constants: zig_make_special_fNN(sign, name, arg, repr)
        // where `name` is `inf` or `nan` and `sign` is an optional leading `-`
        // (e.g. `(-, inf, , 0xff800000)`). JS Numbers are f64, so map directly to
        // Infinity / -Infinity / NaN. Must be checked before zig_make_fNN.
        if (startsWith(u8, name, "zig_make_special_f")) {
            self.expect("(");
            var sign_neg: bool = false;
            if (self.atText("-")) {
                sign_neg = true;
                self.p += 1;
            }
            self.expect(","); // comma after the (possibly empty) sign field
            const kind: []const u8 = self.current().text; // "inf" or "nan"
            self.p += 1;
            // consume the remaining fields up to and including the matching ')'
            var depth: usize = 1;
            while (self.current().kind != .eof) {
                const tx: []const u8 = self.current().text;
                self.p += 1;
                if (eql(u8, tx, "(")) {
                    depth += 1;
                } else if (eql(u8, tx, ")")) {
                    depth -= 1;
                    if (depth == 0) {
                        break;
                    }
                }
            }
            if (eql(u8, kind, "nan")) {
                return try self.gpa.dupe(u8, "NaN");
            }
            return try self.gpa.dupe(u8, if (sign_neg) "(-Infinity)" else "Infinity");
        }

        // float literals: zig_make_f64(<hexfloat>, <u64 bits>) / zig_make_f32(...)
        // JS has no hex-float literal, so parse arg0 to decimal. Fall back to
        // reconstructing from the IEEE bits (arg1) if arg0 doesn't parse.
        if (eql(u8, name, "zig_make_f64") or eql(u8, name, "zig_make_f32")) {
            const is_f32: bool = eql(u8, name, "zig_make_f32");
            self.expect("(");
            // A negative hex-float literal is tokenized with a separate leading
            // `-` (so arg0 would be just "-"); consume the sign(s) first and apply
            // them to the parsed magnitude.
            var neg: bool = false;
            while (self.atText("-")) {
                neg = !neg;
                self.p += 1;
            }
            const a0: []const u8 = self.current().text;
            var v = parseFloat(f64, a0) catch blk: {
                // skip arg0, use the bits in arg1
                while (self.current().kind != .eof and !self.atText(",")) {
                    self.p += 1;
                }
                break :blk std.math.nan(f64);
            };
            if (!isNan(v)) {
                if (neg) {
                    v = -v;
                }
                self.p += 1; // consume arg0 token
                while (self.current().kind != .eof and !self.atText(",")) {
                    self.p += 1;
                } // to comma
            }
            self.expect(",");
            // the UINTxx_C(...) bits, already unwrapped
            const bits: []const u8 = try self.parseExpr();
            self.expect(")");
            if (!isNan(v)) {
                return try allocPrint(self.gpa, "{d}", .{v});
            }
            // reconstruct from the IEEE bits at the correct width (the f32 pattern
            // must NOT be read as f64 bits, or it decodes to a tiny denormal).
            return try allocPrint(
                self.gpa,
                "{s}({s})",
                .{ if (is_f32) "__f32bits" else "__f64bits", bits },
            );
        }
        // numeric-conversion builtins. JS numbers are f64, so <=32-bit int<->float
        // casts are identity / Math.trunc. But i64/u64 are BigInt in our model, so
        // a 64-bit source/destination needs an explicit Number()/BigInt() bridge.
        // The 64-bit forms carry the "di" int code (i128 "ti" stays unhandled).
        if (startsWith(u8, name, "zig_float")) { // int -> float
            self.expect("(");
            const inner: []const u8 = try self.parseExpr();
            self.expect(")");
            if (indexOf(u8, name, "di") != null) {
                return try allocPrint(self.gpa, "Number({s})", .{inner});
            }
            return inner;
        }
        if (eql(u8, name, "zig_extendsfdf") or eql(u8, name, "zig_truncdfsf")) {
            // f32<->f64 width changes: JS has only f64, so identity.
            self.expect("(");
            const inner: []const u8 = try self.parseExpr();
            self.expect(")");
            return inner;
        }
        if (startsWith(u8, name, "zig_fix")) { // float -> int (truncates toward zero)
            self.expect("(");
            const inner: []const u8 = try self.parseExpr();
            self.expect(")");
            if (endsWith(u8, name, "di")) {
                return try allocPrint(self.gpa, "BigInt(Math.trunc({s}))", .{inner});
            }
            return try allocPrint(self.gpa, "Math.trunc({s})", .{inner});
        }
        // @bitCast(float) -> integer repr: `zig_u32_bitCast_f32(x)`,
        // `zig_u64_bitCast_f64(x)` and their signed forms. ONE argument and no
        // width, so castHelper() below does NOT match these - its pattern wants
        // an integer SOURCE (`zig_<u|i>N_<op>_<u|i>M`), and here the source is a
        // float. They reached the marker and lowered to 0, which is the silent
        // kind of wrong: a float printer reading bits it never got.
        //
        // The inverse direction (int bits -> float) is __f32bits/__f64bits above.
        // f16 and f80 are deliberately NOT modelled - DataView has no portable
        // f16/f80 accessor, and a wrong answer there is worse than a loud marker.
        if (indexOf(u8, name, "_bitCast_f") != null and
            (endsWith(u8, name, "_f32") or endsWith(u8, name, "_f64")))
        {
            const is_f32: bool = endsWith(u8, name, "_f32");
            const signed: bool = name["zig_".len] == 'i';
            self.expect("(");
            const inner: []const u8 = try self.parseExpr();
            self.expect(")");
            // f64 bits are 64 wide, so they land in the BigInt domain; f32 bits
            // stay a Number. Tell the rest of the expression layer which.
            self.last_w = if (is_f32) 32 else 64;
            const call: []const u8 = try allocPrint(
                self.gpa,
                "{s}({s})",
                .{ if (is_f32) "__bitsf32" else "__bitsf64", inner },
            );
            if (!signed) {
                return call;
            }
            if (is_f32) {
                return try allocPrint(self.gpa, "(({s}) | 0)", .{call});
            }
            return try allocPrint(self.gpa, "BigInt.asIntN(64,{s})", .{call});
        }
        // Integer casts under the `zig_<dst>_<op>_<src>` spelling, e.g.
        // `zig_u32_truncate_u32(x, bits)`. zig.h defines intCast/truncate/bitCast
        // all in terms of the same mask (unsigned dest) or sign-extend (signed
        // dest) at the DESTINATION width, so they lower through the very same
        // wrap() as `zig_wrap_uN` below. Note these are NOT identity even when
        // src and dst widths match: `bits` can be narrower (a packed u9 in a u32).
        // Falling through to the unhandled-helper marker emitted a literal 0 -
        // silently wrong data rather than a crash.
        if (self.castHelper(name)) |ch| {
            self.expect("(");
            var inner: []const u8 = try self.parseExpr();
            // The ARGUMENT's domain, captured before parsing the width clobbers it.
            const src_w: u16 = self.last_w;
            var bits: u16 = ch.dst_bits;
            if (ch.has_bits_arg) {
                self.expect(",");
                // Parse the transpiled expression, not the raw token: the width
                // arrives wrapped as `UINT8_C(N)` (same reason as zig_wrap_ below).
                const bits_e: []const u8 = try self.parseExpr();
                bits = self.bitsArg(bits_e, ch.dst_bits);
            }
            self.expect(")");
            // A cast is the one place that legitimately CROSSES c2js's value
            // domains: <=32-bit values are Numbers, 33+ bit values are BigInts.
            // asUintN throws on a Number ("Cannot convert 19 to a BigInt"), and
            // a Number mask on a BigInt throws too, so coerce explicitly here
            // rather than letting either reach the browser. Narrowing masks in
            // the BigInt domain FIRST: a bare Number(bigint) loses the low bits
            // past 2^53, which are exactly the ones a narrowing cast keeps.
            if (bits > 32 and src_w <= 32) {
                inner = try allocPrint(self.gpa, "BigInt({s})", .{inner});
            } else if (bits <= 32 and src_w > 32) {
                inner = try allocPrint(self.gpa, "Number(BigInt.asUintN({d},{s}))", .{ bits, inner });
            }
            return try self.wrap(inner, .{ .kind = .int, .bits = bits, .signed = ch.dst_signed });
        }
        // zig_wrap_uN(x, bits) / zig_wrap_iN(x, bits): mask/sign-extend to width.
        // Reuse the same masking wrap() helper used for store-narrowing.
        if (startsWith(u8, name, "zig_wrap_u") or startsWith(u8, name, "zig_wrap_i")) {
            const signed: bool = (name["zig_wrap_".len] == 'i');
            self.expect("(");
            const inner: []const u8 = try self.parseExpr();
            self.expect(",");
            // The width is the SECOND arg, emitted as `UINTxx_C(N)`; parse the
            // transpiled expression (the `_C` wrapper handler unwraps it to `N`)
            // rather than the raw leading token (`UINTxx_C`), which would fail to
            // parse and silently default to 32 - dropping the mask / the
            // sign-extension for any sub-32-bit field (e.g. a packed `i7`).
            const bits_e: []const u8 = try self.parseExpr();
            self.expect(")");
            const bits: u16 = self.bitsArg(bits_e, 32);
            return try self.wrap(inner, .{ .kind = .int, .bits = bits, .signed = signed });
        }
        // literal wrappers: UINTxx_C(x) / INTxx_C(x) -> x
        if (endsWith(u8, name, "_C") and
            (startsWith(u8, name, "UINT") or startsWith(u8, name, "INT")))
        {
            self.expect("(");
            const inner: []const u8 = try self.parseExpr();
            self.expect(")");
            // A 64-bit literal becomes a BigInt literal (full precision past 2^53), so it
            // composes with BigInt 64-bit arithmetic instead of throwing on a mix.
            if (startsWith(u8, name, "UINT64_C") or startsWith(u8, name, "INT64_C")) {
                self.last_w = 64;
                return try self.bigLit(inner);
            }
            return inner;
        }
        // wrapping arithmetic: zig_addw_uN / zig_subw_uN / zig_mulw_uN (and i variants)
        const WrappingOp = enum { add, sub, mul };
        var wrap_op: ?WrappingOp = null;
        var is_signed: bool = false;
        if (startsWith(u8, name, "zig_addw_")) {
            wrap_op = .add;
        }
        if (startsWith(u8, name, "zig_subw_")) {
            wrap_op = .sub;
        }
        if (startsWith(u8, name, "zig_mulw_")) {
            wrap_op = .mul;
        }
        if (wrap_op) |wo| {
            if (indexOf(u8, name, "_i") != null) {
                is_signed = true;
            }
            self.expect("(");
            const a: []const u8 = try self.parseExpr();
            self.expect(",");
            const b: []const u8 = try self.parseExpr();
            self.expect(",");
            const bits_e: []const u8 = try self.parseExpr();
            self.expect(")");
            // parse the bits literal if it's a plain integer; default 32
            const bits: u16 = self.bitsArg(bits_e, 32);
            const ty = CType{ .kind = .int, .bits = bits, .signed = is_signed };
            const inner: []const u8 = switch (wo) {
                .add => try allocPrint(self.gpa, "{s} + {s}", .{ a, b }),
                .sub => try allocPrint(self.gpa, "{s} - {s}", .{ a, b }),
                .mul => if (bits <= 32)
                    try allocPrint(self.gpa, "Math.imul({s}, {s})", .{ a, b })
                else
                    // 64-bit: Math.imul truncates to 32 bits; a Number multiply is
                    // exact within 2^53 (the documented 64-bit working range).
                    try allocPrint(self.gpa, "({s}) * ({s})", .{ a, b }),
            };
            return try self.wrap(inner, ty);
        }
        // float arithmetic: zig_add_f32/f64, zig_sub_*, zig_mul_*, zig_div_*.
        // The C backend routes f32/f64 ops through these for IEEE semantics; in
        // JS all numbers are f64, so plain operators are correct (f32 rounding
        // is the one acknowledged imprecision). Returns are not integer-wrapped.
        {
            const FloatOp = enum { add, sub, mul, div };
            var fop: ?FloatOp = null;
            if (eql(u8, name, "zig_add_f32") or eql(u8, name, "zig_add_f64")) {
                fop = .add;
            }
            if (eql(u8, name, "zig_sub_f32") or eql(u8, name, "zig_sub_f64")) {
                fop = .sub;
            }
            if (eql(u8, name, "zig_mul_f32") or eql(u8, name, "zig_mul_f64")) {
                fop = .mul;
            }
            if (eql(u8, name, "zig_div_f32") or eql(u8, name, "zig_div_f64")) {
                fop = .div;
            }
            // also: zig_neg_f32/f64 (unary), zig_sqrt_*, etc. handled minimally below
            if (fop) |fo| {
                self.expect("(");
                const a: []const u8 = try self.parseExpr();
                self.expect(",");
                const b: []const u8 = try self.parseExpr();
                self.expect(")");
                const sym: []const u8 = switch (fo) {
                    .add => "+",
                    .sub => "-",
                    .mul => "*",
                    .div => "/",
                };
                // f32: round each result to single precision so f32 math matches
                // native bit-for-bit (f64 has the headroom to compute the exact
                // result of one f32 op, then Math.fround rounds it once).
                if (endsWith(u8, name, "_f32")) {
                    return try allocPrint(self.gpa, "Math.fround({s} {s} {s})", .{ a, sym, b });
                }
                return try allocPrint(self.gpa, "({s} {s} {s})", .{ a, sym, b });
            }
        }

        // float comparisons: zig_lt/gt/le/ge/eq/ne_f32/f64. These are libc-style
        // 3-way compares: they return an ORDERING (negative / zero / positive),
        // and the C backend wraps the result in `... < 0` / `> 0` / `== 0` to get
        // the actual boolean. So map them to a 3-way compare expression, NOT to a
        // single boolean operator (doing the latter makes `(a<b) < 0` always false).
        {
            const is_cmp: bool = startsWith(u8, name, "zig_lt_f") or
                startsWith(u8, name, "zig_gt_f") or
                startsWith(u8, name, "zig_le_f") or
                startsWith(u8, name, "zig_ge_f") or
                startsWith(u8, name, "zig_eq_f") or
                startsWith(u8, name, "zig_ne_f") or
                startsWith(u8, name, "zig_cmp_f");
            if (is_cmp) {
                self.expect("(");
                const a: []const u8 = try self.parseExpr();
                self.expect(",");
                const b: []const u8 = try self.parseExpr();
                self.expect(")");
                // The Zig C backend wraps each comparison as `helper(a,b) <op> 0`
                // (lt:`<0`, le:`<=0`, gt:`>0`, ge:`>=0`, eq:`==0`, ne:`!=0`). A single
                // spaceship returns 0 for an unordered (NaN) compare, which is correct
                // only for lt/gt but WRONG for le/ge/eq/ne (`0<=0`, `0>=0`, `0==0` are
                // true; `0!=0` is false) - so `NaN <= x` / `NaN == NaN` came out true
                // and `NaN != NaN` false. Emit a per-operator value that, under that
                // wrap, equals the IEEE result (NaN unordered: all false except !=).
                if (startsWith(u8, name, "zig_lt_f")) {
                    return try allocPrint(self.gpa, "(({s}) < ({s}) ? -1 : 0)", .{ a, b });
                }
                if (startsWith(u8, name, "zig_gt_f")) {
                    return try allocPrint(self.gpa, "(({s}) > ({s}) ? 1 : 0)", .{ a, b });
                }
                if (startsWith(u8, name, "zig_le_f")) {
                    return try allocPrint(self.gpa, "(({s}) <= ({s}) ? -1 : 1)", .{ a, b });
                }
                if (startsWith(u8, name, "zig_ge_f")) {
                    return try allocPrint(self.gpa, "(({s}) >= ({s}) ? 1 : -1)", .{ a, b });
                }
                if (startsWith(u8, name, "zig_eq_f")) {
                    return try allocPrint(self.gpa, "(({s}) === ({s}) ? 0 : 1)", .{ a, b });
                }
                if (startsWith(u8, name, "zig_ne_f")) {
                    return try allocPrint(self.gpa, "(({s}) !== ({s}) ? 1 : 0)", .{ a, b });
                }
                // zig_cmp_f: a total-order spaceship (-1/0/1). NaN -> 0 (the documented
                // "good enough"); used where an ordering is assumed (e.g. sorting).
                return try allocPrint(
                    self.gpa,
                    "(({s}) < ({s}) ? -1 : (({s}) > ({s}) ? 1 : 0))",
                    .{ a, b, a, b },
                );
            }
        }

        // float unary negate: zig_neg_f32/f64(x) -> -(x).
        if (eql(u8, name, "zig_neg_f32") or eql(u8, name, "zig_neg_f64")) {
            self.expect("(");
            const a: []const u8 = try self.parseExpr();
            self.expect(")");
            return try allocPrint(self.gpa, "(-({s}))", .{a});
        }

        // float math intrinsics: zig_<fn>_f32/f64 -> JS Math.*. The C backend
        // lowers @floor/@sqrt/@sin/@exp/... and the floored @mod through these
        // libm shims. JS Numbers are f64, so these map directly (f32 rounding is
        // the one acknowledged imprecision). @mod is floored (sign of divisor),
        // @round is half-away-from-zero, @fmod (zig_fmod) is C truncated mod.
        if (startsWith(u8, name, "zig_") and
            (endsWith(u8, name, "_f32") or endsWith(u8, name, "_f64")))
        {
            const stem: []const u8 = name["zig_".len .. name.len - "_f32".len];
            const MathFn = struct { zig: []const u8, js: []const u8 };
            const math_fns = [_]MathFn{
                .{ .zig = "floor", .js = "Math.floor" }, .{ .zig = "ceil", .js = "Math.ceil" },
                .{ .zig = "trunc", .js = "Math.trunc" }, .{ .zig = "sqrt", .js = "Math.sqrt" },
                .{ .zig = "sin", .js = "Math.sin" },     .{ .zig = "cos", .js = "Math.cos" },
                .{ .zig = "tan", .js = "Math.tan" },     .{ .zig = "asin", .js = "Math.asin" },
                .{ .zig = "acos", .js = "Math.acos" },   .{ .zig = "atan", .js = "Math.atan" },
                .{ .zig = "sinh", .js = "Math.sinh" },   .{ .zig = "cosh", .js = "Math.cosh" },
                .{ .zig = "tanh", .js = "Math.tanh" },   .{ .zig = "exp", .js = "Math.exp" },
                .{ .zig = "log", .js = "Math.log" },     .{ .zig = "log2", .js = "Math.log2" },
                .{ .zig = "log10", .js = "Math.log10" }, .{ .zig = "abs", .js = "Math.abs" },
            };
            for (math_fns) |math_fn| {
                if (eql(u8, stem, math_fn.zig)) {
                    self.expect("(");
                    const a: []const u8 = try self.parseExpr();
                    self.expect(")");
                    // f32 variant: round the result to single precision.
                    if (endsWith(u8, name, "_f32")) {
                        return try allocPrint(self.gpa, "Math.fround({s}({s}))", .{ math_fn.js, a });
                    }
                    return try allocPrint(self.gpa, "{s}({s})", .{ math_fn.js, a });
                }
            }
            if (eql(u8, stem, "round")) { // half away from zero
                self.expect("(");
                const a: []const u8 = try self.parseExpr();
                self.expect(")");
                return try allocPrint(
                    self.gpa,
                    "(Math.sign({s}) * Math.round(Math.abs({s})))",
                    .{ a, a },
                );
            }
            if (eql(u8, stem, "exp2")) { // no Math.exp2
                self.expect("(");
                const a: []const u8 = try self.parseExpr();
                self.expect(")");
                return try allocPrint(self.gpa, "Math.pow(2, {s})", .{a});
            }
            const binary = [_][]const u8{
                "max",
                "min",
                "pow",
                "atan2",
                "hypot",
                "fmod",
                "mod",
                "copysign",
            };
            for (binary) |bs| {
                if (eql(u8, stem, bs)) {
                    self.expect("(");
                    const a: []const u8 = try self.parseExpr();
                    self.expect(",");
                    const b: []const u8 = try self.parseExpr();
                    self.expect(")");
                    if (eql(u8, bs, "max")) {
                        // Zig @max ignores NaN (returns the non-NaN operand), unlike
                        // JS Math.max which yields NaN if either arg is NaN.
                        return try allocPrint(
                            self.gpa,
                            "__fmax({s}, {s})",
                            .{ a, b },
                        );
                    }
                    if (eql(u8, bs, "min")) {
                        return try allocPrint(
                            self.gpa,
                            "__fmin({s}, {s})",
                            .{ a, b },
                        );
                    }
                    if (eql(u8, bs, "pow")) {
                        return try allocPrint(
                            self.gpa,
                            "Math.pow({s}, {s})",
                            .{ a, b },
                        );
                    }
                    if (eql(u8, bs, "atan2")) {
                        return try allocPrint(
                            self.gpa,
                            "Math.atan2({s}, {s})",
                            .{ a, b },
                        );
                    }
                    if (eql(u8, bs, "hypot")) {
                        return try allocPrint(
                            self.gpa,
                            "Math.hypot({s}, {s})",
                            .{ a, b },
                        );
                    }
                    // C truncated mod
                    if (eql(u8, bs, "fmod")) {
                        return try allocPrint(self.gpa, "({s} % {s})", .{ a, b });
                    }
                    if (eql(u8, bs, "copysign")) {
                        return try allocPrint(
                            self.gpa,
                            "(Math.abs({s}) * (({s}) < 0 ? -1 : 1))",
                            .{ a, b },
                        );
                    }
                    // floored mod (sign of divisor): x - floor(x/y)*y
                    return try allocPrint(
                        self.gpa,
                        "({s} - Math.floor({s} / {s}) * {s})",
                        .{ a, a, b, b },
                    );
                }
            }
            // The FLOAT forms were renamed too (zig_div_trunc_f32 ->
            // zig_divTrunc_f32); both spellings accepted, as everywhere else.
            const is_div_trunc: bool = eql(u8, stem, "div_trunc") or eql(u8, stem, "divTrunc");
            const is_div_floor: bool = eql(u8, stem, "div_floor") or eql(u8, stem, "divFloor");
            if (is_div_trunc or is_div_floor) {
                self.expect("(");
                const a: []const u8 = try self.parseExpr();
                self.expect(",");
                const b: []const u8 = try self.parseExpr();
                self.expect(")");
                const f: []const u8 = if (is_div_trunc) "Math.trunc" else "Math.floor";
                return try allocPrint(self.gpa, "{s}({s} / {s})", .{ f, a, b });
            }
            if (eql(u8, stem, "fma")) { // fused multiply-add: x*y+z
                self.expect("(");
                const a: []const u8 = try self.parseExpr();
                self.expect(",");
                const b: []const u8 = try self.parseExpr();
                self.expect(",");
                const c: []const u8 = try self.parseExpr();
                self.expect(")");
                return try allocPrint(self.gpa, "(({s}) * ({s}) + ({s}))", .{ a, b, c });
            }
        }

        // float<->int and float-width conversions (compiler-rt soft-float):
        //   zig_fix...    float -> int   (truncates toward zero; the surrounding
        //                                 code masks to the target int width)
        //   zig_float...  int   -> float (the int is already a JS Number: identity)
        //   zig_extend.../zig_trunc...    f32<->f64 widen/narrow (identity; f32
        //                                 rounding is the acknowledged imprecision)
        // Math intrinsics with a _f32/_f64 suffix were handled above and never
        // reach here, so these prefix matches are unambiguous.
        // 64-bit int conversions are handled earlier (Number()/BigInt() bridge).
        {
            const conv: ?[]const u8 = blk: {
                if (startsWith(u8, name, "zig_fix")) {
                    break :blk "Math.trunc";
                }
                if (startsWith(u8, name, "zig_float")) {
                    break :blk "";
                }
                if (startsWith(u8, name, "zig_extend")) {
                    break :blk "";
                }
                // f64 -> f32 narrowing rounds to single precision (NOT identity).
                if (eql(u8, name, "zig_truncdfsf")) {
                    break :blk "Math.fround";
                }
                if (startsWith(u8, name, "zig_trunc")) {
                    break :blk "";
                }
                break :blk null;
            };
            if (conv) |jsfn| {
                self.expect("(");
                const a: []const u8 = try self.parseExpr();
                self.expect(")");
                if (jsfn.len == 0) {
                    return try allocPrint(self.gpa, "({s})", .{a});
                }
                return try allocPrint(self.gpa, "{s}({s})", .{ jsfn, a });
            }
        }

        // wrapping shift-left: zig_shlw_<ty>(x, n, bits) -> (x << n) masked to ty.
        if (startsWith(u8, name, "zig_shlw_")) {
            self.expect("(");
            const x: []const u8 = try self.parseExpr();
            self.expect(",");
            const n: []const u8 = try self.parseExpr();
            self.expect(",");
            const bits_e: []const u8 = try self.parseExpr();
            self.expect(")");
            const signed: bool = indexOf(u8, name, "_i") != null;
            const bits: u16 = self.bitsArg(bits_e, 32);
            const ty = CType{ .kind = .int, .bits = bits, .signed = signed };
            // 64-bit: JS `<<` truncates to 32 bits; `x * 2^n` is exact within 2^53.
            const inner: []const u8 = if (bits <= 32)
                try allocPrint(self.gpa, "{s} << {s}", .{ x, n })
            else
                try allocPrint(self.gpa, "({s}) * Math.pow(2, {s})", .{ x, n });
            return try self.wrap(inner, ty);
        }
        // logical/arith shift-right: zig_shr_<ty>(x, n). Unsigned -> >>>, signed -> >>.
        if (startsWith(u8, name, "zig_shr_")) {
            self.expect("(");
            const x: []const u8 = try self.parseExpr();
            self.expect(",");
            const n: []const u8 = try self.parseExpr();
            self.expect(")");
            const signed: bool = indexOf(u8, name, "_i") != null;
            // 64-bit: JS shifts truncate to 32 bits; floor(x / 2^n) matches both
            // logical (unsigned) and arithmetic (signed) shr within 2^53.
            if (endsWith(u8, name, "64")) {
                return try allocPrint(self.gpa, "Math.floor(({s}) / Math.pow(2, {s}))", .{ x, n });
            }
            const sym: []const u8 = if (signed) ">>" else ">>>";
            return try allocPrint(self.gpa, "(({s}) {s} ({s}))", .{ x, sym, n });
        }

        // integer division / modulo helpers. The C backend distinguishes Zig's
        // FLOORED div/mod (sign follows the divisor) from C-style TRUNCATED
        // div/rem. JS `/` is float and JS `%` is truncated, so:
        //   floored mod  -> ((a % b) + b) % b      (result takes b's sign)
        //   floored div  -> Math.floor(a / b)
        //   trunc div    -> Math.trunc(a / b)
        //   rem (trunc)  -> a % b
        //   unsigned     -> plain % and Math.trunc(/) (operands are non-negative)
        // The result is then masked to the operand width via `wrap`.
        //
        // BOTH SPELLINGS, for the reason given at the bit-builtin table below:
        // 1857 renamed div_floor -> divFloor and div_trunc -> divTrunc, and c2js
        // transpiles C from whichever toolchain produced it. `mod` and `rem` were
        // not renamed.
        {
            const DivOp = enum { mod_floor, div_floor, div_trunc, rem };
            var dop: ?DivOp = null;
            if (startsWith(u8, name, "zig_mod_")) {
                dop = .mod_floor;
            }
            if (startsWith(u8, name, "zig_divFloor_") or startsWith(u8, name, "zig_div_floor_")) {
                dop = .div_floor;
            }
            if (startsWith(u8, name, "zig_divTrunc_") or startsWith(u8, name, "zig_div_trunc_")) {
                dop = .div_trunc;
            }
            if (startsWith(u8, name, "zig_rem_")) {
                dop = .rem;
            }
            if (dop) |op| {
                self.expect("(");
                const a: []const u8 = try self.parseExpr();
                self.expect(",");
                const b: []const u8 = try self.parseExpr();
                self.expect(")");
                const signed: bool = indexOf(u8, name, "_i") != null;
                // width: trailing digits of the type suffix (e.g. ..._i32 -> 32)
                var bits: u16 = 32;
                {
                    var k: usize = name.len;
                    while (k > 0 and name[k - 1] >= '0' and name[k - 1] <= '9') {
                        k -= 1;
                    }
                    if (k < name.len) {
                        bits = parseInt(u16, name[k..], 10) catch 32;
                    }
                }
                const ty = CType{ .kind = .int, .bits = bits, .signed = signed };
                const expr: []const u8 = switch (op) {
                    .mod_floor => if (signed)
                        try allocPrint(
                            self.gpa,
                            "((({s}) % ({s})) + ({s})) % ({s})",
                            .{ a, b, b, b },
                        )
                    else
                        try allocPrint(self.gpa, "({s}) % ({s})", .{ a, b }),
                    .div_floor => if (bits > 32)
                        (if (signed)
                            // BigInt has no floor-division: `/` truncates toward
                            // zero, so adjust down by one when the signs differ and
                            // the division leaves a remainder.
                            try allocPrint(
                                self.gpa,
                                "(({s}) / ({s}) - ((({s}) % ({s})) !== 0n && " ++
                                    "((({s}) < 0n) !== (({s}) < 0n)) ? 1n : 0n))",
                                .{ a, b, a, b, a, b },
                            )
                        else
                            // unsigned: operands are non-negative, so trunc == floor.
                            try allocPrint(self.gpa, "(({s}) / ({s}))", .{ a, b }))
                    else
                        (if (signed)
                            try allocPrint(self.gpa, "Math.floor(({s}) / ({s}))", .{ a, b })
                        else
                            try allocPrint(self.gpa, "Math.trunc(({s}) / ({s}))", .{ a, b })),
                    .div_trunc => if (bits > 32)
                        // BigInt `/` already truncates toward zero.
                        try allocPrint(self.gpa, "(({s}) / ({s}))", .{ a, b })
                    else
                        try allocPrint(self.gpa, "Math.trunc(({s}) / ({s}))", .{ a, b }),
                    .rem => try allocPrint(self.gpa, "({s}) % ({s})", .{ a, b }),
                };
                return try self.wrap(expr, ty);
            }
        }

        // sizeof(TYPE): the backend emits this for bitpack-struct zero-init
        // (`memset(&t0, 0, sizeof(bitpack__T))`). Resolve to the type's byte size.
        if (eql(u8, name, "sizeof")) {
            self.expect("(");
            var sz: u32 = 1;
            while (!self.atText(")") and self.current().kind != .eof) {
                const tnm: []const u8 = self.current().text;
                if (self.bitpack_sizes.get(tnm)) |z| {
                    sz = z;
                } else if (self.structs.get(tnm)) |layout| {
                    sz = @intCast(layout.size);
                } else if (primSizeOf(tnm)) |z| {
                    sz = z;
                }
                self.p += 1;
            }
            self.expect(")");
            return try allocPrint(self.gpa, "{d}", .{sz});
        }

        // offsetof(struct TAG, FIELD) : the C stddef macro, emitted by the backend
        // for `@fieldParentPtr` (parent = field_ptr - offsetof(Parent, field)).
        // Resolve to the field's byte offset in OUR layout; the subtraction then
        // lands on the parent struct's base offset. Tolerates the struct/union
        // keyword and a struct-typedef alias for the tag.
        if (eql(u8, name, "offsetof")) {
            self.expect("(");
            if (self.atText("struct") or self.atText("union")) {
                self.p += 1;
            }
            const tag_raw: []const u8 = self.current().text;
            self.p += 1;
            const tag: []const u8 = self.struct_aliases.get(tag_raw) orelse tag_raw;
            self.expect(",");
            const field: []const u8 = self.current().text;
            self.p += 1;
            self.expect(")");
            const off: u32 = self.fieldOffsetOf(tag, field) orelse blk: {
                self.noteUnmodeledAt(self.p - 2, "the offset of a field its struct's layout does not have");
                break :blk 0;
            };
            return try allocPrint(self.gpa, "{d}", .{off});
        }

        // bitwise and/or/xor helpers: zig_and/or/xor_TN(a, b). The backend emits
        // these (rather than bare operators) for e.g. bitpack-struct field reads.
        // For <=32-bit, JS &|^ are exact. For 64-bit, JS bitwise truncates to 32
        // bits, so split into hi/lo halves (correct within 2^53). (Bare-operator
        // 64-bit bitwise stays a type-light gap - see EXPRESSIONS - but these
        // width-carrying helper forms we can do right.)
        {
            const BitwiseOp = enum { band, bor, bxor };
            var bitwise_op: ?BitwiseOp = null;
            if (startsWith(u8, name, "zig_and_")) {
                bitwise_op = .band;
            }
            if (startsWith(u8, name, "zig_or_")) {
                bitwise_op = .bor;
            }
            if (startsWith(u8, name, "zig_xor_")) {
                bitwise_op = .bxor;
            }
            if (bitwise_op) |op| {
                self.expect("(");
                const lhs: []const u8 = try self.parseExpr();
                self.expect(",");
                const rhs: []const u8 = try self.parseExpr();
                self.expect(")");
                if (endsWith(u8, name, "64")) {
                    const helper64: []const u8 = switch (op) {
                        .band => "__band64",
                        .bor => "__bor64",
                        .bxor => "__bxor64",
                    };
                    return try allocPrint(self.gpa, "{s}({s}, {s})", .{ helper64, lhs, rhs });
                }
                const js_op: []const u8 = switch (op) {
                    .band => "&",
                    .bor => "|",
                    .bxor => "^",
                };
                return try allocPrint(self.gpa, "(({s}) {s} ({s}))", .{ lhs, js_op, rhs });
            }
        }

        // ---- @abs, bit builtins, saturating + overflow arithmetic ----
        // These zig.h helpers are lowered here; emitted verbatim they would be
        // undefined at runtime ("X is not defined"). The float-suffixed math
        // intrinsics are handled above, so only the integer-suffixed forms reach here.
        // The result is assigned to a typed temp, so it gets store-wrapped to its width.
        const SuffixWidth = struct {
            // width N from a trailing _u<N> / _i<N> suffix (8/16/32/64)
            fn parse(helper_name: []const u8) ?u16 {
                var j: usize = helper_name.len;
                while (j > 0 and helper_name[j - 1] >= '0' and helper_name[j - 1] <= '9') {
                    j -= 1;
                }
                if (j == helper_name.len or j == 0) {
                    return null;
                }
                const c: u8 = helper_name[j - 1];
                if (c != 'u' and c != 'i') {
                    return null;
                }
                return parseInt(u16, helper_name[j..], 10) catch null;
            }
        };

        // @abs(integer): zig_abs_iN/uN(x) -> Math.abs(x) for <=32-bit; for 64-bit
        // the operand is a BigInt, which Math.abs rejects, so branch on sign.
        if (startsWith(u8, name, "zig_abs_")) {
            const width: u16 = SuffixWidth.parse(name) orelse 32;
            self.expect("(");
            const a: []const u8 = try self.parseExpr();
            self.expect(")");
            if (width > 32) {
                return try allocPrint(self.gpa, "(({s}) < 0n ? -({s}) : ({s}))", .{ a, a, a });
            }
            return try allocPrint(self.gpa, "Math.abs({s})", .{a});
        }

        // ~x: zig_not_uN(x, bits) / zig_not_iN(x, bits), for N of 8/16/32. The
        // 1857 compiler routes every integer `~` through these instead of
        // emitting the C operator, so before this handler a narrow bitwise NOT
        // reached the unhandled-helper marker and lowered to 0 - which took MD5
        // and math.rotl with it. (The _u64/_i64/_u128/_i128 spellings never get
        // here: isWideArith intercepts them for the BigInt path above.)
        //
        // zig.h spells these `arg ^ maxInt_u(N, bits)` (unsigned) and `~arg`
        // (signed, bits unused) - both are `~x` narrowed to the DECLARED width,
        // which is exactly what wrap() does: `>>> 0` at u32, `& mask` below it,
        // and a shift pair to sign-extend the signed forms.
        //
        // The `bits` ARG is the real width; the name suffix is only the C STORAGE
        // type, and they differ constantly. math.rotl emits
        // `zig_not_u8(t1, UINT8_C(5))` for a 5-bit shift amount, where trusting
        // the u8 suffix would mask with 255 and hand every downstream shift a
        // value eight times too large. So read bitsArg, never SuffixWidth.
        if (startsWith(u8, name, "zig_not_u") or startsWith(u8, name, "zig_not_i")) {
            const signed: bool = (name["zig_not_".len] == 'i');
            self.expect("(");
            const a: []const u8 = try self.parseExpr();
            var bits: u16 = SuffixWidth.parse(name) orelse 32;
            if (self.atText(",")) {
                self.p += 1;
                const bits_e: []const u8 = try self.parseExpr();
                bits = self.bitsArg(bits_e, bits);
            }
            self.expect(")");
            const negated: []const u8 = try allocPrint(self.gpa, "(~({s}))", .{a});
            return try self.wrap(negated, .{ .kind = .int, .bits = bits, .signed = signed });
        }

        // single-arg bit builtins -> width-aware kernel helpers.
        //
        // BOTH SPELLINGS ARE LIVE. Compiler 1857 renamed three of these five in
        // zig.h to camelCase - popcount -> popCount, byte_swap -> byteSwap,
        // bit_reverse -> bitReverse - while clz and ctz kept their snake form.
        // c2js consumes C, not a compiler, so a C file emitted by either
        // toolchain must transpile; the old prefixes stay. A missing spelling is
        // NOT a compile error here, it is a silent lowering to 0, so this table
        // is only ever appended to. `tools/c2js_cases/cases/builtins.zig` is what
        // catches the next rename.
        const BitBuiltin = struct { prefix: []const u8, helper: []const u8 };
        for ([_]BitBuiltin{
            .{ .prefix = "zig_clz_", .helper = "__clz" },
            .{ .prefix = "zig_ctz_", .helper = "__ctz" },
            .{ .prefix = "zig_popCount_", .helper = "__popcount" },
            .{ .prefix = "zig_popcount_", .helper = "__popcount" },
            .{ .prefix = "zig_byteSwap_", .helper = "__byteswap" },
            .{ .prefix = "zig_byte_swap_", .helper = "__byteswap" },
            .{ .prefix = "zig_bitReverse_", .helper = "__bitreverse" },
            .{ .prefix = "zig_bit_reverse_", .helper = "__bitreverse" },
        }) |entry| {
            if (startsWith(u8, name, entry.prefix)) {
                self.expect("(");
                const a: []const u8 = try self.parseExpr();
                // The ACTUAL type width is the SECOND C arg (e.g. zig_clz_u64(x, 48)
                // for a u48 - the `u64` suffix is just the storage type). @clz, @ctz's
                // zero case, @byteSwap and @bitReverse all depend on the real width, so
                // a u40/u48 computed leading zeros / swapped bytes over 64 bits.
                // Prefer the second arg; fall back to the name suffix when absent.
                var width: u16 = SuffixWidth.parse(name) orelse blk: {
                    self.noteUnmodeledAt(self.p - 2, "a bit builtin whose name carries no width");
                    break :blk 32;
                };
                if (self.atText(",")) {
                    self.p += 1;
                    const w_e: []const u8 = try self.parseExpr();
                    width = self.bitsArg(w_e, width);
                }
                self.expect(")");
                return try allocPrint(self.gpa, "{s}({s}, {d})", .{ entry.helper, a, width });
            }
        }

        // saturating arithmetic: zig_adds/subs/muls_TN(a, b, bits) -> clamp(a OP b).
        {
            const SaturateOp = enum { add, sub, mul };
            var sat_op: ?SaturateOp = null;
            if (startsWith(u8, name, "zig_adds_")) {
                sat_op = .add;
            }
            if (startsWith(u8, name, "zig_subs_")) {
                sat_op = .sub;
            }
            if (startsWith(u8, name, "zig_muls_")) {
                sat_op = .mul;
            }
            if (sat_op) |kind| {
                const signed: bool = indexOf(u8, name, "_i") != null;
                self.expect("(");
                const a: []const u8 = try self.parseExpr();
                self.expect(",");
                const b: []const u8 = try self.parseExpr();
                self.expect(",");
                const bits_e: []const u8 = try self.parseExpr();
                self.expect(")");
                const wn: u16 = self.bitsArg(bits_e, 32);
                const op: []const u8 = switch (kind) {
                    .add => "+",
                    .sub => "-",
                    .mul => "*",
                };
                const clamp_fn: []const u8 = if (signed) "__clampi" else "__clampu";
                return try allocPrint(self.gpa, "{s}(({s}) {s} ({s}), {d})", .{ clamp_fn, a, op, b, wn });
            }
        }

        // saturating left shift: zig_shls_TN(a, b, bits) -> clamp(a << b). Since
        // `a << b` == `a * 2^b` mathematically, this is clamp(a * 2^b) to the
        // N-bit range - the same clamp the saturating add/sub/mul use. The float
        // product is exact below 2^53 (the no-overflow case for <=32-bit types)
        // and far above the range otherwise, so the saturation decision is
        // reliable. Without this, `<<|` hit the unhandled-helper marker and
        // returned 0.
        if (startsWith(u8, name, "zig_shls_")) {
            const signed: bool = indexOf(u8, name, "_i") != null;
            self.expect("(");
            const a: []const u8 = try self.parseExpr();
            self.expect(",");
            const b: []const u8 = try self.parseExpr();
            self.expect(",");
            const bits_e: []const u8 = try self.parseExpr();
            self.expect(")");
            const wn: u16 = self.bitsArg(bits_e, 32);
            const cf: []const u8 = if (signed) "__clampi" else "__clampu";
            // 64-bit operands are BigInt: `a * Math.pow(2, b)` would mix BigInt and
            // Number, so shift in BigInt (exact, arbitrary precision) before clamping.
            if (wn > 32) {
                return try allocPrint(self.gpa, "{s}(({s}) << BigInt({s}), {d})", .{ cf, a, b, wn });
            }
            return try allocPrint(self.gpa, "{s}(({s}) * Math.pow(2, ({s})), {d})", .{ cf, a, b, wn });
        }

        // shift-with-overflow: T.f1 = zig_shlo_TN(&dst, a, b, bits). Like the
        // add/sub/mul overflow ops below: stores the wrapped (a << b) through dst
        // and returns whether any 1-bits were shifted out past the width. Without
        // this, `@shlWithOverflow` hit the unhandled-helper marker.
        if (startsWith(u8, name, "zig_shlo_")) {
            const save: usize = self.p;
            self.expect("(");
            if (self.consume("&")) {
                if (try self.parseLValueAddr()) |dst| {
                    self.expect(",");
                    const a: []const u8 = try self.parseExpr();
                    self.expect(",");
                    const b: []const u8 = try self.parseExpr();
                    self.expect(",");
                    const bits_e: []const u8 = try self.parseExpr();
                    self.expect(")");
                    const wn: u16 = self.bitsArg(bits_e, 32);
                    const signed: bool = indexOf(u8, name, "_i") != null;
                    if (wn > 32) {
                        // BigInt: exact shift; mask the stored result to the width
                        // (a 33-63 bit field is stored via __st64 with no implicit
                        // truncation), and any bit at or above the width => overflow.
                        const wrapped: []const u8 = try allocPrint(self.gpa, "(({s}) << BigInt({s}))", .{ a, b });
                        const wrapped_to_width: []const u8 = try self.wrap(
                            wrapped,
                            .{ .kind = .int, .bits = wn, .signed = signed },
                        );
                        const store: []const u8 = try self.heapStore(dst.elem, dst.addr, wrapped_to_width);
                        const ovf: []const u8 = if (signed)
                            try allocPrint(
                                self.gpa,
                                "((({s}) << BigInt({s})) < -(1n << BigInt({d})) || " ++
                                    "(({s}) << BigInt({s})) >= (1n << BigInt({d}))) ? 1 : 0",
                                .{ a, b, wn - 1, a, b, wn - 1 },
                            )
                        else
                            try allocPrint(
                                self.gpa,
                                "(((({s}) << BigInt({s})) >> BigInt({d})) !== 0n) ? 1 : 0",
                                .{ a, b, wn },
                            );
                        return try allocPrint(self.gpa, "({s}, {s})", .{ store, ovf });
                    }
                    // <=32-bit (Number): `a << b` is an exact 32-bit shift for the
                    // stored low bits; the overflow test compares the full magnitude.
                    const wrapped: []const u8 = try allocPrint(self.gpa, "(({s}) << ({s}))", .{ a, b });
                    const store: []const u8 = try self.heapStore(dst.elem, dst.addr, wrapped);
                    const real: []const u8 = try allocPrint(self.gpa, "(({s}) * Math.pow(2, ({s})))", .{ a, b });
                    const ovf: []const u8 = if (signed)
                        try allocPrint(
                            self.gpa,
                            "(({s}) < -Math.pow(2, {d}) || ({s}) >= Math.pow(2, {d})) ? 1 : 0",
                            .{ real, wn - 1, real, wn - 1 },
                        )
                    else
                        try allocPrint(
                            self.gpa,
                            "(({s}) < 0 || ({s}) >= Math.pow(2, {d})) ? 1 : 0",
                            .{ real, real, wn },
                        );
                    return try allocPrint(self.gpa, "({s}, {s})", .{ store, ovf });
                }
            }
            self.p = save; // couldn't model the destination; fall through to the marker
        }

        // overflow arithmetic: T.f1 = zig_addo/subo/mulo_TN(&dst, a, b, bits).
        // Stores the wrapped result through the dest pointer (a heap address in
        // our model; the typed-view store truncates to the field width) and
        // returns the overflow bit, as a comma expression `(store, overflowed)`.
        {
            const OverflowOp = enum { add, sub, mul };
            var ovf_op: ?OverflowOp = null;
            if (startsWith(u8, name, "zig_addo_")) {
                ovf_op = .add;
            }
            if (startsWith(u8, name, "zig_subo_")) {
                ovf_op = .sub;
            }
            if (startsWith(u8, name, "zig_mulo_")) {
                ovf_op = .mul;
            }
            if (ovf_op) |kind| {
                const save: usize = self.p;
                self.expect("(");
                if (self.consume("&")) {
                    if (try self.parseLValueAddr()) |dst| {
                        self.expect(",");
                        const a: []const u8 = try self.parseExpr();
                        self.expect(",");
                        const b: []const u8 = try self.parseExpr();
                        self.expect(",");
                        const bits_e: []const u8 = try self.parseExpr();
                        self.expect(")");
                        const wn: u16 = self.bitsArg(bits_e, 32);
                        const signed: bool = indexOf(u8, name, "_i") != null;
                        const op: []const u8 = switch (kind) {
                            .add => "+",
                            .sub => "-",
                            .mul => "*",
                        };
                        // The real-number result, used for the overflow TEST. A
                        // plain operator is exact for add/sub of <=32-bit values
                        // (< 2^53), and for a multiply it preserves the product's
                        // MAGNITUDE, so the `>= 2^wn` comparison is reliable even
                        // when the low bits are lost.
                        const real: []const u8 = try allocPrint(self.gpa, "(({s}) {s} ({s}))", .{ a, op, b });
                        // The stored (wrapped) result. A 32-bit multiply's low
                        // bits are lost by a float multiply once the product
                        // exceeds 2^53, so use Math.imul (exact mod 2^32; the
                        // typed-view store then truncates to the field width).
                        // Math.imul truncates to 32 bits, so it is NOT used for a
                        // 64-bit multiply - that stays a Number multiply, bounded
                        // by the 2^53 int64 ABI like the rest of 64-bit math.
                        const wrapped: []const u8 = if (kind == .mul and wn <= 32)
                            try allocPrint(self.gpa, "Math.imul({s}, {s})", .{ a, b })
                        else
                            real;
                        // Mask/sign-extend the stored result to the REAL width. A
                        // <=32-bit field is truncated by its typed view, but a 33-63
                        // bit field is stored through __st64 (64-bit) with NO implicit
                        // truncation, so an unwrapped sum/product (e.g. u40 max + 1 =
                        // 2^40) would persist past the width. wrap() masks via
                        // asUintN/asIntN(wn) for the BigInt domain (no-op for <=32).
                        const wrapped_to_width: []const u8 = try self.wrap(
                            wrapped,
                            .{ .kind = .int, .bits = wn, .signed = signed },
                        );
                        const store: []const u8 = try self.heapStore(dst.elem, dst.addr, wrapped_to_width);
                        const ovf: []const u8 = if (signed)
                            try allocPrint(
                                self.gpa,
                                "(({s}) < -Math.pow(2, {d}) || ({s}) >= Math.pow(2, {d})) ? 1 : 0",
                                .{ real, wn - 1, real, wn - 1 },
                            )
                        else
                            try allocPrint(
                                self.gpa,
                                "(({s}) < 0 || ({s}) >= Math.pow(2, {d})) ? 1 : 0",
                                .{ real, real, wn },
                            );
                        return try allocPrint(self.gpa, "({s}, {s})", .{ store, ovf });
                    }
                }
                self.p = save; // couldn't model the destination; fall to the marker
            }
        }

        // Safety net: any OTHER zig.h runtime helper we don't model. Emitting it
        // verbatim would call an undefined function and throw at runtime with no
        // warning; instead consume the call and leave a visible marker (same
        // philosophy as the recursion marker - make the gap loud, not silent).
        if (startsWith(u8, name, "zig_") and self.atText("(")) {
            const close: usize = self.matching(self.p, "(", ")");
            self.p = close + 1;
            return try allocPrint(self.gpa, "/*?unhandled-helper:{s}*/ 0", .{name});
        }

        return null;
    }

    // Bottom of the expression ladder: parenthesized exprs, casts and compound
    // literals `(struct T){...}`, pointer-cast arithmetic `(T*)base + n`,
    // identifiers (resolved via #defines + symbol tables), numbers, strings, and
    // builtin/helper calls. Everything above eventually bottoms out here.
    fn parsePrimary(self: *Transpiler) error{OutOfMemory}![]const u8 {
        self.last_w = 0; // default: Number; overridden below for known-width leaves
        const t: Token = self.current();
        if (self.atText("(")) {
            // cast?  ( <type> ) operand  -> identity (pointers/offsets are ints)
            const nx: Token = self.lookahead(1);
            if (nx.kind == .ident and (isTypeQualifierOrSpecifier(nx.text) or
                self.type_aliases.contains(nx.text) or
                self.struct_aliases.contains(nx.text)))
            {
                const close: usize = self.matching(self.p, "(", ")");
                // compound literal: ( struct Tag ) { f0, f1, ... }
                if (close + 1 < self.toks.len and eql(u8, self.toks[close + 1].text, "{")) {
                    // structTypeNameOf (not structTagOf) so a primitive-array
                    // wrapper like `(arr_4_i32){{1,2,3,4}}` - a local array's
                    // initializer - is materialized in scratch rather than
                    // discarded; parseCompoundLiteral lays out its element bytes.
                    const tag: ?[]const u8 = structTypeNameOf(self.toks[self.p + 1 .. close]);
                    self.p = close + 1; // move to '{'
                    if (tag) |tg| {
                        if (self.structs.get(tg)) |layout| {
                            const r: []const u8 = try self.parseCompoundLiteral(layout);
                            self.pending_struct_tag = tg; // for a following `.array[i]`
                            return r;
                        }
                    }
                    // A struct with no known layout: its value cannot be built. Reported, and the body skipped so that
                    // the rest still parses and every other problem is reported in the same run.
                    self.noteUnmodeledAt(self.p, "a compound literal of a struct that has no known layout");
                    const ce: usize = self.matching(self.p, "{", "}");
                    self.p = ce + 1;
                    return self.gpa.dupe(u8, "0");
                }
                // Pointer cast in value context: `(T*)<base> + <n>` is C pointer
                // arithmetic - the offset scales by the pointee size. (A plain
                // identity cast with no trailing +/- falls through unchanged.)
                var cast_ty: CType = tyFromSpecifiers(self.toks[self.p + 1 .. close]);
                // A type-alias base (enum tag typedef): when the specs are a
                // pointer cast `(enum__... *)`, override the pointee with the
                // alias's real width so pointer arithmetic strides correctly.
                if (cast_ty.kind == .ptr) {
                    for (self.toks[self.p + 1 .. close]) |sp| {
                        if (self.type_aliases.get(sp.text)) |ty| {
                            cast_ty.elem = .{ .bits = ty.bits, .signed = ty.signed, .float = ty.kind == .float };
                        }
                    }
                }
                self.p = close + 1; // skip the whole ( ...type... )
                const looks_value: bool = self.atText("(") or self.atText("&") or
                    self.current().kind == .ident or self.current().kind == .number;
                if (cast_ty.kind == .ptr and cast_ty.elem != null and looks_value) {
                    const base: []const u8 = try self.parseUnary();
                    const pe: Elem = cast_ty.elem.?;
                    if (self.atText("+") or self.atText("-")) {
                        const neg: bool = self.atText("-");
                        self.p += 1;
                        const idx: []const u8 = try self.parseBinary(0);
                        const stride: usize = blk: {
                            if (pe.struct_tag) |st| {
                                if (self.structs.get(st)) |sl| {
                                    break :blk sl.size;
                                }
                            }
                            break :blk elemSize(pe);
                        };
                        const sign: []const u8 = if (neg) "-" else "+";
                        // result is a pointer to the pointee; if that's a struct,
                        // record its tag so a following `->field` / `->array[i]`
                        // resolves against it.
                        if (pe.struct_tag) |st| {
                            self.pending_struct_tag = st;
                        }
                        return allocPrint(
                            self.gpa,
                            "(({s}) {s} ({s}) * {d})",
                            .{ base, sign, idx, stride },
                        );
                    }
                    // bare pointer-to-struct cast (`(arr_N_T*)<ptr>`): record the
                    // pointee tag so `<that>->array[i]` (an in-place slice over a
                    // local array) indexes the heap instead of hitting `.array`
                    // on a number. A SCALAR pointee instead records its element for a
                    // following `[i]` (see below). The two are mutually exclusive:
                    // an OUTER cast must clear the INNER cast's pending field, else a
                    // `(ELEM*)((wrapper*)&g)[i]` strides by the wrapper struct size
                    // (the inner tag) instead of the element size.
                    if (pe.struct_tag) |st| {
                        self.pending_struct_tag = st;
                        self.pending_ptr_elem = null;
                    } else {
                        // `(ELEM*)base [idx]` for a SCALAR pointee is `*(p + idx)`, a
                        // heap load - not a JS subscript (the generic postfix `[idx]`
                        // handler would emit `(base)[idx]` on a heap offset ->
                        // `undefined` -> 0). The Zig C backend emits this when it folds
                        // a slice/`[*:0]` pointer to a known base (e.g. a sentinel
                        // slice's `s.ptr[i]` -> `((u32*)&arr)[i]`), usually wrapped in
                        // parens, so the `[idx]` lands at postfix level - record the
                        // pointee element and let parsePostfix turn the subscript into
                        // a heap load (and the `&`-handler into an element address).
                        self.pending_ptr_elem = pe;
                        self.pending_struct_tag = null;
                    }
                    return base;
                }
                // Scalar (non-pointer) cast. Convert at a BigInt<->Number boundary using
                // the operand's tracked width (last_w >= 64 => BigInt). Same-domain casts
                // stay identity (the assignment-wrap masks Number widths as before).
                const cx: []const u8 = try self.parseUnary();
                const ow: u16 = self.last_w;
                const cm: []const u8 = if (cast_ty.signed) "asIntN" else "asUintN";
                if (cast_ty.kind == .int and (cast_ty.bits == 64 or cast_ty.bits == 128)) {
                    self.last_w = cast_ty.bits;
                    // widen a Number to a wide BigInt, or reinterpret a BigInt's sign/width
                    if (ow >= 64) {
                        return allocPrint(self.gpa, "BigInt.{s}({d},{s})", .{ cm, cast_ty.bits, cx });
                    }
                    return allocPrint(self.gpa, "BigInt.{s}({d},BigInt({s}))", .{ cm, cast_ty.bits, cx });
                }
                if (cast_ty.kind == .int and cast_ty.bits != 0 and cast_ty.bits < 64 and ow >= 64) {
                    // narrow a BigInt to a Number of the target width
                    self.last_w = cast_ty.bits;
                    return allocPrint(self.gpa, "Number(BigInt.{s}({d},{s}))", .{ cm, cast_ty.bits, cx });
                }
                if (cast_ty.kind == .float and ow >= 64) {
                    // BigInt -> floating Number
                    self.last_w = cast_ty.bits;
                    return allocPrint(self.gpa, "Number({s})", .{cx});
                }
                // same domain: keep the operand; remember its (Number) width
                self.last_w = if (cast_ty.bits != 0) cast_ty.bits else ow;
                return cx;
            }
            // non-cast parenthesized expression: ( expr )
            self.p += 1;
            const e: []const u8 = try self.parseExpr();
            self.expect(")");
            return allocPrint(self.gpa, "({s})", .{e});
        }
        if (t.kind == .number) {
            self.p += 1;
            self.last_w = 32; // numeric literals are Numbers (64-bit literals arrive as UINT64_C)
            return self.emitNumber(t.text);
        }
        // A character constant is an int: its value with C's signed char (`characterConstantValue`).
        if (t.kind == .char) {
            self.p += 1;
            self.last_w = 32;
            const byte: u8 = characterConstantByte(literalBody(t.text)) orelse {
                self.noteUnreadableConstant(self.p - 1);
                return self.gpa.dupe(u8, "0");
            };
            return allocPrint(self.gpa, "{d}", .{characterConstantValue(byte)});
        }
        if (t.kind == .ident) {
            self.p += 1;
            // function-like builtin?
            if (self.atText("(")) {
                if (try self.tryBuiltinCall(t.text)) |built| {
                    return built;
                }
            }
            // address-taken scalar local: a read is a heap load from its slot.
            if (self.scalar_slots.get(t.text)) |off| {
                const ty: CType = if (self.vars.get(t.text)) |v| v.ty else .{ .kind = .int, .bits = 32 };
                const e: Elem = .{
                    .bits = if (ty.bits == 0) 32 else ty.bits,
                    .signed = ty.signed,
                    .float = ty.kind == .float,
                };
                self.last_w = if (!e.float and (e.bits == 64 or e.bits == 128)) e.bits else 0;
                return self.heapLoad(e, try self.scratchBase(t.text, off));
            }
            // type-limit macro used in an expression (e.g. `x = UINT32_MAX`): emit
            // its value. (parseScalarInit handles the same names in global inits.)
            if (limitMacroValue(t.text)) |v| {
                // 64-bit limits are BigInts (a Number would lose precision past 2^53).
                if (eql(u8, t.text, "UINT64_MAX") or eql(u8, t.text, "INT64_MAX")) {
                    self.last_w = 64;
                    return allocPrint(self.gpa, "{d}n", .{v});
                }
                if (eql(u8, t.text, "INT64_MIN")) {
                    self.last_w = 64;
                    return self.gpa.dupe(u8, "(-9223372036854775808n)");
                }
                // limitMacroValue stores the MIN macros as their two's-complement
                // u64 because its other caller is the data-image writer, which
                // truncates to the slot width. An EXPRESSION has no slot to
                // truncate against, so printing that u64 verbatim made INT8_MIN
                // read as 18446744073709551488 - and `x != INT8_MIN` is then
                // ALWAYS true. Silent: no marker, no error, just a comparison
                // that can never hold. Emit the signed value here.
                if (endsWith(u8, t.text, "_MIN")) {
                    const signed_v: i64 = @bitCast(v);
                    return allocPrint(self.gpa, "({d})", .{signed_v});
                }
                return allocPrint(self.gpa, "{d}", .{v});
            }
            // static data referenced directly -> its heap offset
            if (self.globals.get(t.text)) |off| {
                return self.scratchBase(t.text, off);
            }
            // a plain variable: a 64/128-bit INTEGER is a BigInt (an f64 is a Number)
            self.last_w = if (self.vars.get(t.text)) |v|
                (if (v.ty.kind == .int and (v.ty.bits == 64 or v.ty.bits == 128)) v.ty.bits else 0)
            else
                0;
            return self.gpa.dupe(u8, self.applyDefine(t.text));
        }
        // unknown - consume and emit a marker so we can see it in output
        self.p += 1;
        return allocPrint(self.gpa, "/*?{s}*/ 0", .{t.text});
    }
};

// ----------------------------------------------------------------------------
// I/O (use std.posix to avoid the new std.Io abstraction churn)
// ----------------------------------------------------------------------------

fn readAllStdin(gpa: Allocator, io: Io) ![]u8 {
    var list: ArrayList(u8) = .empty;
    var buf: [64 * 1024]u8 = undefined;
    const in: File = .stdin();
    while (true) {
        var iov = [_][]u8{&buf};
        const n: usize = in.readStreaming(io, &iov) catch |err| switch (err) {
            error.EndOfStream => break,
            else => return err,
        };
        if (n == 0) {
            break;
        }
        try list.appendSlice(gpa, buf[0..n]);
    }
    return list.toOwnedSlice(gpa);
}

// Write all bytes to stdout (cross-platform via std.Io) - the plain-filter output.
fn writeAllStdout(io: Io, bytes: []const u8) !void {
    try File.stdout().writeStreamingAll(io, bytes);
}

// Write all bytes to stderr (usage / errors - keeps stdout a clean JS stream).
fn writeAllStderr(io: Io, bytes: []const u8) !void {
    try File.stderr().writeStreamingAll(io, bytes);
}

/// Write `bytes` to `path` (create/truncate). Cross-platform via Dir,
/// so the same native pipeline builds on Linux and Windows.
fn writeFile(
    io: Io,
    path: []const u8,
    bytes: []const u8,
) !void {
    const file: File = try Dir.cwd().createFile(io, path, .{});
    defer file.close(io);
    try file.writeStreamingAll(io, bytes);
}

/// Read a whole file into memory (used by `--wasm-embed` to inline a .wasm).
fn readFileAlloc(io: Io, gpa: Allocator, path: []const u8) ![]u8 {
    const file: File = try Dir.cwd().openFile(io, path, .{});
    defer file.close(io);
    var list: ArrayList(u8) = .empty;
    var buf: [64 * 1024]u8 = undefined;
    while (true) {
        var iov = [_][]u8{&buf};
        const n: usize = file.readStreaming(io, &iov) catch |err| switch (err) {
            error.EndOfStream => break,
            else => return err,
        };
        if (n == 0) {
            break;
        }
        try list.appendSlice(gpa, buf[0..n]);
    }
    return list.toOwnedSlice(gpa);
}

/// Base64 alphabet used by Source Map v3 VLQ encoding.
const vlq_b64: []const u8 = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

/// Append the base64-VLQ encoding of a signed integer to `out`.
fn vlqEncode(
    gpa: Allocator,
    out: *ArrayList(u8),
    value: i64,
) !void {
    // sign in LSB, magnitude above it
    var v: u64 = if (value < 0)
        (@as(u64, @intCast(-value)) << 1) | 1
    else
        @as(u64, @intCast(value)) << 1;
    while (true) {
        var digit: u6 = @intCast(v & 0x1f);
        v >>= 5;
        if (v != 0) {
            digit |= 0x20;
        } // continuation bit
        try out.append(gpa, vlq_b64[digit]);
        if (v == 0) {
            break;
        }
    }
}

/// Minimal JSON string escaping for embedding the C source.
fn jsonEscapeInto(
    gpa: Allocator,
    out: *ArrayList(u8),
    s: []const u8,
) !void {
    for (s) |c| {
        switch (c) {
            '"' => try out.appendSlice(gpa, "\\\""),
            '\\' => try out.appendSlice(gpa, "\\\\"),
            '\n' => try out.appendSlice(gpa, "\\n"),
            '\r' => try out.appendSlice(gpa, "\\r"),
            '\t' => try out.appendSlice(gpa, "\\t"),
            0...8, 11, 12, 14...31 => {
                const hex: []const u8 = "0123456789abcdef";
                try out.appendSlice(gpa, "\\u00");
                try out.append(gpa, hex[(c >> 4) & 0xf]);
                try out.append(gpa, hex[c & 0xf]);
            },
            else => try out.append(gpa, c),
        }
    }
}

/// Build a Source Map v3 JSON document mapping the generated JS back to the C
/// (line granularity). `sources`/`sourcesContent` embed the C so a debugger can
/// show it. We map JS->C because Zig's C backend emits no line info to reach the
/// original .zig; the C still carries the (mangled) Zig identifier names.
fn buildSourceMap(
    gpa: Allocator,
    map_name: []const u8,
    source_name: []const u8,
    c_source: []const u8,
    entries: []const LineMap,
) ![]const u8 {
    var mappings: ArrayList(u8) = .empty;
    // entries are recorded in generated-line order. We emit one segment per
    // generated line that has a mapping: [genCol=0, srcIdx, srcLineDelta, srcCol=0].
    var prev_gen: u32 = 1;
    var prev_src: i64 = 0;
    var first: bool = true;
    for (entries) |e| {
        // advance to e.gen with ';' for each generated line
        while (prev_gen < e.gen) : (prev_gen += 1) {
            try mappings.append(gpa, ';');
        }
        if (!first and mappings.items.len > 0 and mappings.items[mappings.items.len - 1] != ';') {
            try mappings.append(gpa, ',');
        } // (shouldn't happen: one seg per line)
        // segment: genColumn=0, sourceIndex=0, sourceLine delta, sourceColumn=0
        try vlqEncode(gpa, &mappings, 0); // generated column 0
        try vlqEncode(gpa, &mappings, 0); // source index 0 (single source)
        try vlqEncode(gpa, &mappings, @as(i64, e.src - 1) - prev_src); // 0-based source line, delta
        try vlqEncode(gpa, &mappings, 0); // source column 0
        prev_src = @as(i64, e.src - 1);
        first = false;
    }
    _ = map_name;

    // assemble JSON with JSON-escaped sourcesContent
    var json: ArrayList(u8) = .empty;
    try json.appendSlice(gpa, "{\"version\":3,\"file\":\"");
    try jsonEscapeInto(gpa, &json, source_name); // not used as file, harmless
    try json.appendSlice(gpa, "\",\"sources\":[\"");
    try jsonEscapeInto(gpa, &json, source_name);
    try json.appendSlice(gpa, "\"],\"sourcesContent\":[\"");
    try jsonEscapeInto(gpa, &json, c_source);
    try json.appendSlice(gpa, "\"],\"names\":[],\"mappings\":\"");
    try json.appendSlice(gpa, mappings.items);
    try json.appendSlice(gpa, "\"}\n");
    return json.toOwnedSlice(gpa);
}

/// The command line (std's cli, `src/command_line.zig`). Without arguments it is a plain stdin -> stdout filter
/// (the smoke, canary and corpus steps rely on it). The hand parser this replaced already refused unknown flags,
/// but its usage text had fallen three options behind, and a value-taking option at the end of the line (`--title`
/// with nothing after it) was dropped without a word.
const C2jsArgs = struct {
    @"--min": bool = false,
    @"--safe": bool = false,
    @"--html": bool = false,
    @"--title": ?[]const u8 = null,
    @"--page-version": ?[]const u8 = null,
    @"--fullscreen-landscape": bool = false,
    @"--no-fullscreen-button": bool = false,
    @"--log-on-request": bool = false,
    @"--wasm-url": ?[]const u8 = null,
    @"--wasm-embed": ?[]const u8 = null,
    @"--kernel-wasm-embed": ?[]const u8 = null,
    @"--zimr-folder": ?[]const u8 = null,
    @"--project-folder": ?[]const u8 = null,
    @"--worker-js-embed": ?[]const u8 = null,
    @"--audio-worklet-js-embed": ?[]const u8 = null,
    @"--external-js": ?[]const u8 = null,
    @"--main-js-embed": ?[]const u8 = null,
    @"--start-on-load": bool = false,
    basename: ?[]const u8 = null,
};

const c2js_cli: cli.Config(C2jsArgs) = .{
    .prog = "c2js",
    .description = "Transpiles the Zig C backend's output (C on stdin) to JavaScript on stdout.",
    .args = .{
        .@"--min" = .{ .description = "minify the JS output" },
        .@"--safe" = .{ .description = "SAFE_HEAP: bounds/alignment/null-check every heap access (debug)" },
        .@"--html" = .{ .description = "wrap the JS in a minimal HTML page" },
        .@"--title" = .{ .description = "the page's <title> (with --html)" },
        .@"--page-version" = .{ .description = "what the page calls its version when it stops (with --html)" },
        .@"--fullscreen-landscape" = .{ .description = "a full-canvas page with the fullscreen-toggle button" },
        .@"--no-fullscreen-button" = .{ .description = "with --fullscreen-landscape: the full-canvas page, no button" },
        .@"--log-on-request" = .{ .description = "with --html: the page shows its log at an error or for ?log" },
        .@"--wasm-url" = .{ .description = "set window.WASM_URL, so the page fetches a sibling .wasm" },
        .@"--wasm-embed" = .{ .description = "base64-inline this .wasm into the page (self-contained)" },
        .@"--kernel-wasm-embed" = .{ .description = "base64-inline the compute kernels' .wasm too" },
        .@"--zimr-folder" = .{ .description = "where zimr lies: a stopped page calls its files zimr/..." },
        .@"--project-folder" = .{ .description = "where the page's project lies: its files are named from there on" },
        // Injected as window.ZIMR_WORKER_JS: the bridge is compiled in several places (`addBridgeSource`'s callers in
        // build.zig), and threading a module import through all of them to carry one string would be worse than
        // reading a global.
        .@"--worker-js-embed" = .{ .description = "inline the jobs worker's program (itself made by this tool)" },
        .@"--audio-worklet-js-embed" = .{ .description = "inline the audio worklet's program (made by this tool too)" },
        // With --html, either of the next two names a main script that is JavaScript already, and the run then
        // reads no C: see `main`.
        .@"--external-js" = .{ .description = "reference a shared runtime JS by URL instead of inlining it" },
        .@"--main-js-embed" = .{ .description = "inline this file, an earlier run's JS, as the page's main script" },
        // For a script a page of its own loads - src/web/demo_loader.zig's - not a page this tool writes, whose boot
        // calls `start()` itself.
        .@"--start-on-load" = .{ .description = "end the JS with a call of its start() once the document is read" },
        .basename = .{ .description = "also write <basename>.js.map and point the JS at it" },
    },
};

/// WHAT A PAGE SAYS WHEN IT STOPS, and the first script of every page: it stands before the generated one on purpose,
/// so that a throw while that one loads is told as well, where the page would stay white without a word. PLAIN
/// JavaScript of the kind that old browsers read too: those that cannot run the page are told so by the same view.
///
///   * `window.__wzStopped(error, places)`: the program stopped, by an error that nobody caught - its own, or a job's
///     that its worker sends (`src/bridge.zig`, `onWorkerMessage`). The view says what the panic said (`z.panic` logs
///     it just before) and, for each call of the stack, the file and the line, out of the wasm's own table
///     (`sourcePlaces`). `error` has a `message` and a `stack`.
///   * `window.__wzFail(text, heading)`: something else is wrong that the page cannot show in any other way - a shader
///     the browser refuses, say. The program goes on beneath, so this view can be closed; not where a heading is given,
///     which says why the page cannot run at all.
///   * `window.__wzUnpack(text)`: a promise of the bytes that `packedString` packed.
///
/// ONE VIEW, APPENDED TO. Each call used to make its own over the whole page, so the LAST error painted over every
/// earlier one, and hid the one that mattered: what a shader's compiler has to say arrives in a promise's callback and
/// can come BEFORE the cascade of refused pipelines that it explains, whereupon the page showed only "invalid due to a
/// previous error".
const stopped_page_js: []const u8 =
    \\(function () {
    \\  // Chrome keeps ten calls of a stack by itself, and the first of them are the panic's own.
    \\  Error.stackTraceLimit = 40;
    \\  var view = null, words = null, about = "", report = [], stopCount = 0, isClosed = false;
    \\
    \\  function add(parent, tag, style, text) {
    \\    var part = document.createElement(tag);
    \\    part.style.cssText = style;
    \\    part.textContent = text;
    \\    parent.appendChild(part);
    \\    return part;
    \\  }
    \\  function addButton(text, act) {
    \\    var button = add(view, "button", "margin:0 .8em .8em 0;padding:.6em 1em;font:inherit;color:#fff;" +
    \\      "background:#7a1c1c;border:1px solid #c66;border-radius:8px;cursor:pointer", text);
    \\    button.addEventListener("click", function () { act(button); });
    \\  }
    \\  function copy(button) {
    \\    function mark() {
    \\      getSelection().selectAllChildren(words);
    \\      button.textContent = "Marked: copy it by hand";
    \\    }
    \\    if (!navigator.clipboard) { mark(); return; }
    \\    navigator.clipboard.writeText(words.textContent).then(function () { button.textContent = "Copied"; }, mark);
    \\  }
    \\  // Which page this is, in which browser, and what it logged last.
    \\  function describePage() {
    \\    var log = (window.__wzLog || []).slice(-10).map(function (line) { return line.slice(0, 300); });
    \\    log = log.filter(function (line) { return line.indexOf("panic: ") < 0; }); // the view has said that already
    \\    return (window.ZIMR_VERSION ? "Version " + window.ZIMR_VERSION + ", " : "") + (location.host || "a file") +
    \\      "\n" + navigator.userAgent + (log.length ? "\n\nThe last lines of its log:\n" + log.join("\n") : "");
    \\  }
    \\  function open(heading, hint, canGoOn) {
    \\    if (view) { view.parentNode.removeChild(view); }
    \\    about = about || describePage();
    \\    view = document.createElement("div");
    \\    view.id = "__wzfail";
    \\    view.setAttribute("role", "alert");
    \\    view.style.cssText = "position:fixed;left:0;top:0;right:0;bottom:0;z-index:99999;overflow:auto;" +
    \\      "padding:24px;background:#2a0000;color:#fdd;font:16px/1.5 system-ui,sans-serif;cursor:auto;" +
    \\      "-webkit-user-select:text;user-select:text";
    \\    add(view, "div", "font-size:1.5em;font-weight:600", heading);
    \\    add(view, "p", "margin:.4em 0 1em;max-width:40em", hint);
    \\    addButton("Load it again", function () { location.reload(); });
    \\    addButton("Copy the text", copy);
    \\    if (canGoOn) {
    \\      addButton("Go on", function () { isClosed = true; view.style.display = "none"; });
    \\    }
    \\    words = add(view, "pre", "margin:.6em 0;white-space:pre-wrap;overflow-wrap:anywhere;" +
    \\      "font:14px/1.6 ui-monospace,Consolas,monospace", "");
    \\    (document.body || document.documentElement).appendChild(view);
    \\    // The mouse and the keys are the reader's again, not the program's.
    \\    if (document.exitPointerLock) { document.exitPointerLock(); }
    \\    view.addEventListener("keydown", function (event) { event.stopPropagation(); });
    \\    view.tabIndex = -1;
    \\    view.focus();
    \\  }
    \\  function show(place, text) {
    \\    report[place] = text;
    \\    words.textContent = report.concat(about).join("\n\n");
    \\  }
    \\
    \\  window.__wzUnpack = function (text) {
    \\    // One call of `Uint8Array.from(atob(text), mapping)` calls the mapping for every character: for a module of
    \\    // 8 MB, eight million calls on the main thread before the page can draw - 736 ms of a 1.5 s load, measured
    \\    // on a desktop, and several times that on a phone. The browser's own decoder where it has one; elsewhere a
    \\    // plain loop into an array made beforehand, which engines compile to a tight one with no call per byte.
    \\    var packed;
    \\    if (typeof Uint8Array.fromBase64 === "function") {
    \\      packed = Uint8Array.fromBase64(text);
    \\    } else {
    \\      var binary = atob(text);
    \\      packed = new Uint8Array(binary.length);
    \\      for (var index = 0; index < binary.length; index += 1) { packed[index] = binary.charCodeAt(index); }
    \\    }
    \\    // Every browser with WebGPU has it.
    \\    var stream = new Blob([packed]).stream().pipeThrough(new DecompressionStream("gzip"));
    \\    return new Response(stream).arrayBuffer();
    \\  };
    \\
    \\  // The calls of the program's own in a stack, the innermost first, without the panic that ended them. Chrome
    \\  // writes "at name (wasm://...:wasm-function[7]:0x1a2b)", Firefox "name@https://...:wasm-function[7]:0x1a2b",
    \\  // and Safari "name@app.wasm:wasm-function[7]", with no place in the code. An older Safari's line was
    \\  // "<?>.wasm-function[name]@[wasm code]".
    \\  function callsOf(stack) {
    \\    var calls = [];
    \\    String(stack).split("\n").forEach(function (line) {
    \\      var at = /wasm-function\[([^\]]*)\](?::0x([0-9a-f]+))?/.exec(line);
    \\      if (!at) { return; }
    \\      var named = /^\s*at (.+) \(/.exec(line) || /^([^@<]+)@/.exec(line);
    \\      var name = isNaN(at[1]) ? at[1] : named ? named[1] : "function " + at[1];
    \\      // Chrome puts the module's name first, and Zig what a generic function was made for behind.
    \\      name = name.replace(/^\S*?\.wasm\./, "").replace(/__\w+_\d+/g, "");
    \\      while (/\([^()]*\)/.test(name)) { name = name.replace(/\([^()]*\)/g, ""); }
    \\      calls.push({
    \\        name: name,
    \\        offset: at[2] ? parseInt(at[2], 16) : 0,
    \\        place: at[2] ? "0x" + at[2] : ""
    \\      });
    \\    });
    \\    while (calls.length > 1 && /panic|stopThePage|assertOnCpu/i.test(calls[0].name)) { calls.shift(); }
    \\    return calls;
    \\  }
    \\
    \\  // Writes into each call the file and the line it stands at, out of the packed table: for each, the last row
    \\  // that begins at or before it. `sourcePlaces` in tools/c2js.zig says how the table is written.
    \\  function findPlaces(calls, table) {
    \\    return window.__wzUnpack(table).then(function (buffer) {
    \\      var bytes = new Uint8Array(buffer), at = bytes.indexOf(0) + 1, offset = 0, file = 0, line = 0;
    \\      var files = new TextDecoder().decode(bytes.subarray(0, at - 1)).split("\n");
    \\      function number() {
    \\        var value = 0, scale = 1, byte;
    \\        do {
    \\          byte = bytes[at++];
    \\          value += (byte & 127) * scale;
    \\          scale *= 128;
    \\        } while (byte > 127);
    \\        return value;
    \\      }
    \\      function step() {
    \\        var value = number();
    \\        return value % 2 ? -(value + 1) / 2 : value / 2;
    \\      }
    \\      while (at < bytes.length) {
    \\        offset += number();
    \\        file += step();
    \\        line += step();
    \\        calls.forEach(function (call) {
    \\          if (call.offset >= offset) { call.file = file; call.line = line; }
    \\        });
    \\      }
    \\      calls.forEach(function (call) {
    \\        if (call.file !== undefined) { call.place = files[call.file] + (call.line ? ":" + call.line : ""); }
    \\      });
    \\    });
    \\  }
    \\
    \\  window.__wzStopped = function (error, table) {
    \\    stopCount += 1;
    \\    if (stopCount > 3) { return; } // the errors after a stop are mostly what it left behind
    \\    if (window.__wzAtStop) { window.__wzAtStop(); }
    \\    if (stopCount === 1) {
    \\      open(document.title + " has stopped", "Load it again to go on. The text below says what went wrong and " +
    \\        "where in the code. Please send it to whoever made this page.", false);
    \\    }
    \\    // The browser knows only that the program stopped; the panic logged why, just before.
    \\    var log = window.__wzLog || [], last = log.length ? log[log.length - 1] : "";
    \\    var panicAt = last.indexOf("panic: ");
    \\    var message = panicAt < 0 ? String(error.message || error) : last.slice(panicAt + 7);
    \\    var calls = callsOf(error.stack), place = report.length;
    \\    function tell() {
    \\      show(place, message + "\n\n" + (calls.length === 0 ? error.stack || "" : calls.map(function (call) {
    \\        return (call.place ? call.place + "  " : "") + call.name;
    \\      }).join("\n")));
    \\    }
    \\    tell();
    \\    if (table && calls.length > 0) { findPlaces(calls, table).then(tell); }
    \\  };
    \\
    \\  window.__wzFail = function (text, heading) {
    \\    if (isClosed || report.length >= 20) { return; }
    \\    if (!view) {
    \\      open(heading || document.title + " has a fault", heading ? "" : "It may still work. The text below says " +
    \\        "what is wrong. Please send it to whoever made this page.", !heading);
    \\    }
    \\    show(report.length, text);
    \\  };
    \\
    \\  window.addEventListener("error", function (event) {
    \\    var place = (event.filename || "") + ":" + (event.lineno || 0);
    \\    window.__wzStopped({ message: event.message || "error", stack: event.error && event.error.stack || place },
    \\      window.ZIMR_PLACES);
    \\  });
    \\  window.addEventListener("unhandledrejection", function (event) {
    \\    var reason = event.reason, stack = reason && reason.stack;
    \\    if (callsOf(stack).length > 0) {
    \\      window.__wzStopped(reason, window.ZIMR_PLACES);
    \\    } else {
    \\      window.__wzFail("unhandled rejection: " + (stack || reason));
    \\    }
    \\  });
    \\})();
;

/// THE TRANSPILE: the C on stdin to JavaScript, the whole pipeline. Read the C, preprocess, tokenize (tagging each
/// token with its C line for the source map), then build a Transpiler and run it; refuse output holding anything it
/// could not model; and if a basename was given, also write "<name>.js.map" and append a //# sourceMappingURL.
///
/// A whole program's worth of work - 3.4 s for the bridge, 1.86 MB of C, on Nov 11 2026 - so `main` calls it only for
/// a run whose JavaScript does not exist yet.
fn transpileStdin(io: Io, gpa: Allocator, args: C2jsArgs) ![]const u8 {
    const base_opt: ?[]const u8 = args.basename;
    const minify_out: bool = args.@"--min";
    const safe_heap: bool = args.@"--safe";

    const input: []u8 = try readAllStdin(gpa, io);
    const pp: Preprocessed = try preprocess(gpa, input);

    // tokenize, tagging each token with its 1-based line in the C source so the
    // source map can point JS positions back at the (mangled but identifier-
    // preserving) C - the closest debuggable source, since Zig's C backend emits
    // no #line info to reach the original .zig.
    var lex = Lexer{ .src = pp.src };
    var toks: ArrayList(Token) = .empty;
    var line: u32 = 1;
    var scan: usize = 0;
    while (true) {
        var tk: Token = lex.nextToken();
        // advance the line counter to the token's start offset
        while (scan < lex.last_start and scan < pp.src.len) : (scan += 1) {
            if (pp.src[scan] == '\n') {
                line += 1;
            }
        }
        tk.line = line;
        try toks.append(gpa, tk);
        if (tk.kind == .eof) {
            break;
        }
    }

    // Adjacent string literals are one literal in C; they are joined before anything reads them.
    try mergeAdjacentStringLiterals(gpa, &toks);

    var t = Transpiler.init(gpa, toks.items, pp.defines, safe_heap);
    try t.run();

    // GATE: c2js emits a `/*?...*/ 0` marker wherever it meets C it cannot
    // model - an unmodeled zig.h helper, an atomic, a >64-bit packed field, or
    // just an unknown token. The marker was always written to be "visible", but
    // nothing ever LOOKED at it, so a compiler bump that renamed zig.h's cast
    // helpers turned 99 call sites into a literal 0 and shipped green through
    // lint, fmt and verify_imports. EVERY marker is a silently wrong VALUE
    // rather than a crash - the worst failure mode there is - so ANY marker, of
    // ANY kind, is fatal here, not just the one that happened to bite us.
    // Guessed cast widths (bitsArg) are the same class with no trace in the
    // emitted JS, so they ride along in the same report.
    {
        const open: []const u8 = "/*?";
        var count: usize = 0;
        var at_from: usize = 0;
        while (indexOfPos(u8, t.out.items, at_from, open)) |at| {
            const body_at: usize = at + open.len;
            const close: usize = indexOfPos(u8, t.out.items, body_at, "*/") orelse t.out.items.len;
            try writeAllStderr(io, try allocPrint(
                gpa,
                "c2js: FATAL: unmodeled C construct '{s}' lowered to a constant\n",
                .{t.out.items[body_at..close]},
            ));
            count += 1;
            at_from = close;
        }
        for (t.diags.items) |d| {
            try writeAllStderr(io, try allocPrint(gpa, "c2js: FATAL: {s}\n", .{d}));
        }
        count += t.diag_count;
        if (count > 0) {
            try writeAllStderr(io, try allocPrint(
                gpa,
                "c2js: {d} unmodeled construct(s) — teach c2js these before shipping\n",
                .{count},
            ));
            std.process.exit(2);
        }
    }

    if (base_opt) |base| {
        const map_name: []u8 = try allocPrint(gpa, "{s}.js.map", .{base});
        // The source we map back to is the *preprocessed* C (line numbers match
        // what the lexer counted). Embed it so the debugger can display it.
        const src_name: []u8 = try allocPrint(gpa, "{s}.c", .{base});
        const map: []const u8 = try buildSourceMap(
            gpa,
            map_name,
            src_name,
            pp.src,
            t.line_map.items,
        );
        try writeFile(io, map_name, map);
        // append the sourceMappingURL comment (basename of the map path)
        var bn: []const u8 = map_name;
        if (std.mem.lastIndexOfScalar(u8, map_name, '/')) |slash| {
            bn = map_name[slash + 1 ..];
        }
        const tail: []u8 = try allocPrint(gpa, "\n//# sourceMappingURL={s}\n", .{bn});
        try t.emit(tail);
    }

    return if (minify_out) try minify(gpa, t.out.items) else t.out.items;
}

/// What `--start-on-load` ends a plain program with: a call of its `start()` once the page's document has been read -
/// at once when it has been (a deferred script runs after the reading), else on `DOMContentLoaded` - as the boot of a
/// page this tool writes calls its main script's.
const start_on_load_js: []const u8 =
    \\
    \\// c2js --start-on-load: the program's start(), once the page's document has been read.
    \\if (document.readyState === "loading") {
    \\  document.addEventListener("DOMContentLoaded", start);
    \\} else {
    \\  start();
    \\}
    \\
;

/// Program entry: get the run's JavaScript, then write it to stdout as it is or, with --html, as a page around it.
pub fn main(init: std.process.Init) !void {
    // Use an arena for all transpiler allocations: it frees everything at once on
    // deinit, so we don't fight the (leak-checking) default gpa over the fact that
    // this tool intentionally never frees individual allocations.
    var arena: ArenaAllocator = .init(init.gpa);
    defer arena.deinit();
    const gpa: Allocator = arena.allocator();

    const args: C2jsArgs = cli.args(&init, C2jsArgs, c2js_cli);
    const html_out: bool = args.@"--html";
    const fullscreen_landscape: bool = args.@"--fullscreen-landscape";
    const fullscreen_button: bool = !args.@"--no-fullscreen-button";
    const log_on_request: bool = args.@"--log-on-request";
    const title_opt: ?[]const u8 = args.@"--title";
    const wasm_url_opt: ?[]const u8 = args.@"--wasm-url";
    const wasm_embed_opt: ?[]const u8 = args.@"--wasm-embed";
    const kernel_wasm_opt: ?[]const u8 = args.@"--kernel-wasm-embed";
    const worker_js_opt: ?[]const u8 = args.@"--worker-js-embed";
    const audio_worklet_js_opt: ?[]const u8 = args.@"--audio-worklet-js-embed";
    const external_js_opt: ?[]const u8 = args.@"--external-js";
    const main_js_embed_opt: ?[]const u8 = args.@"--main-js-embed";
    const start_on_load: bool = args.@"--start-on-load";
    // A page this tool writes boots its main script itself: the flag is for a program another page loads.
    if (start_on_load and html_out) {
        try writeAllStderr(init.io, "c2js: --start-on-load is for a plain program, not a --html page\n");
        std.process.exit(2);
    }

    // Args are parsed (so --help / bad-flag errors never blocked on a stdin read). Now the run's JavaScript.
    //
    // ONLY A RUN WHOSE JAVASCRIPT DOES NOT EXIST YET TRANSPILES. The build makes two pages per app, and the main
    // script of every one is the same bridge: transpiling it again inside each page's run was 3.4 s of that run's
    // 3.5, about 660 times in a full web build (measured Nov 11 2026). So a page names a main script that is
    // JavaScript already, and its run reads no C at all: a file an earlier run made (--main-js-embed), inlined as
    // it is, or a URL the page loads it from (--external-js), which leaves the page no script to hold. Given both,
    // the URL wins, as it does where the page is written below. Given neither, the C on stdin is the script.
    const page_loads_its_main_script: bool = html_out and external_js_opt != null;
    const js_out: []const u8 = if (page_loads_its_main_script)
        ""
    else if (main_js_embed_opt) |main_js_path|
        try readFileAlloc(init.io, gpa, main_js_path)
    else
        try transpileStdin(init.io, gpa, args);
    if (html_out) {
        // Minimal page: the document body is built by the Zig program itself (DOM
        // construction), so the skeleton just hosts the script and boots it via
        // `start()` once the DOM is ready. Optionally it wires up a WASM module:
        //   --wasm-url <u>    -> window.WASM_URL  (the page fetches a sibling .wasm)
        //   --wasm-embed <f>  -> window.WASM_BYTES_PROMISE (the .wasm is gzip-compressed
        //                        then base64-inlined and inflated via DecompressionStream("gzip"),
        //                        shrinking standalone HTML ~70% on disk and avoiding the ~19%
        //                        gzip-of-base64 wire penalty on hosts like Netlify)
        const title_text: []const u8 = title_opt orelse "Zig &rarr; C &rarr; JS";
        const folders: SourceFolders = .{ .zimr = args.@"--zimr-folder", .project = args.@"--project-folder" };
        const wasm_setup: []const u8 = if (wasm_embed_opt) |wpath| blk: {
            const wbytes: []const u8 = try readFileAlloc(init.io, gpa, wpath);
            // Decompression runs at once, in parallel with WebGPU adapter/device acquisition.
            const program: []const u8 = try packedString(gpa, try withoutDebugSections(gpa, wbytes));
            const places: []const u8 = try placesScript(gpa, wbytes, "ZIMR_PLACES", folders);
            break :blk try allocPrint(
                gpa,
                "<script>window.WASM_BYTES_PROMISE = window.__wzUnpack(\n{s}\n);</script>\n{s}",
                .{ program, places },
            );
        } else if (wasm_url_opt) |url|
            try allocPrint(gpa, "<script>window.WASM_URL = \"{s}\";</script>\n", .{url})
        else
            "";

        // --kernel-wasm-embed <f> -> window.ZIMR_KERNEL_WASM
        //
        // The job kernels, compiled separately for wasm32-freestanding. Each Web Worker
        // instantiates a private copy of this; the app's own wasm is far too big (31 MB
        // of linear memory) and needs 96 imports a worker cannot provide (WebGPU, DOM).
        //
        // THE PURITY GATE LIVES HERE. A kernel must be a pure function of its bytes, so
        // its wasm must import NOTHING - that is exactly what lets a worker instantiate
        // it with `{}`. If a kernel reaches for the DOM or WebGPU, the linker records an
        // import, and we refuse to build rather than ship a page whose workers die on
        // instantiation. The failure is a build error naming the offending import, not a
        // silent runtime break in a thread nobody is watching.
        // --worker-js-embed <f> -> window.ZIMR_WORKER_JS
        //
        // The Web Worker's program, which is itself c2js output (from src/jobs_worker.zig).
        // Base64, not raw text: the program is ~46 KB of JavaScript and dropping it into an
        // HTML <script> unescaped would break on the first quote, backslash, or the literal
        // sequence "</script>" appearing inside a string.
        const worker_setup: []const u8 = if (worker_js_opt) |wpath| blk: {
            const wbytes: []u8 = try readFileAlloc(init.io, gpa, wpath);

            // The worker MUST NOT contain `await`. An async onmessage yields, and a job
            // arriving during instantiation re-enters the handler with the kernel exports
            // still unset - it throws inside the worker and is never heard from again. There
            // is no `await` in Zig to reach for, so this can only fire if someone reintroduces
            // hand-written JS. Catch it HERE, where the message can say what went wrong.
            if (indexOf(u8, wbytes, "await") != null) {
                std.log.err(
                    "worker JS '{s}' contains `await`.\n" ++
                        "  An async message handler YIELDS, so a job that arrives while the " ++
                        "kernel wasm is still\n" ++
                        "  instantiating re-enters the handler with the exports unset. It " ++
                        "throws inside the worker\n" ++
                        "  and vanishes: no error, no result. Instantiate synchronously " ++
                        "(WebAssembly.Module + Instance).",
                    .{wpath},
                );
                return error.WorkerProgramYields;
            }

            const enc: std.base64.Base64Encoder = std.base64.standard.Encoder;
            const b64: []u8 = try gpa.alloc(u8, enc.calcSize(wbytes.len));
            _ = enc.encode(b64, wbytes);
            break :blk try allocPrint(
                gpa,
                "<script>window.ZIMR_WORKER_JS = atob(\"{s}\");</script>\n",
                .{b64},
            );
        } else "";

        // --audio-worklet-js-embed <f> -> window.ZIMR_AUDIO_WORKLET_JS
        //
        // The audio worklet's program, also c2js output (from src/audio_worklet.zig): the bridge loads it as the
        // worklet's module. Base64 for the reason the worker's program is.
        const audio_worklet_setup: []const u8 = if (audio_worklet_js_opt) |audio_worklet_path| blk: {
            const audio_worklet_bytes: []u8 = try readFileAlloc(init.io, gpa, audio_worklet_path);
            const encoder: std.base64.Base64Encoder = std.base64.standard.Encoder;
            const base64_text: []u8 = try gpa.alloc(u8, encoder.calcSize(audio_worklet_bytes.len));
            _ = encoder.encode(base64_text, audio_worklet_bytes);
            break :blk try allocPrint(
                gpa,
                "<script>window.ZIMR_AUDIO_WORKLET_JS = atob(\"{s}\");</script>\n",
                .{base64_text},
            );
        } else "";

        const kernel_setup: []const u8 = if (kernel_wasm_opt) |kpath| blk: {
            const kernel_wasm: []const u8 = try readFileAlloc(init.io, gpa, kpath);
            const kbytes: []const u8 = try withoutDebugSections(gpa, kernel_wasm);

            // A kernel wasm with no `zimr_job_alloc` export has no kernels in it - the
            // root forgot to call `registry.exportWorkerEntry()`. That would sail through
            // the purity check below (nothing imported, because nothing is there) and
            // then fail at RUNTIME as a NoSuchKernel, in a worker, on a phone. Catch the
            // empty case here, where the message can say what actually went wrong.
            if (!wasmExports(kbytes, jobs_abi.alloc)) {
                std.log.err(
                    "kernel wasm '{s}' exports no kernels.\n" ++
                        "  Its root must call `registry.exportWorkerEntry()` — build.zig generates\n" ++
                        "  a root that does. Without it every `submit` fails as NoSuchKernel at\n" ++
                        "  runtime, inside a worker, where you cannot see it.",
                    .{kpath},
                );
                return error.EmptyKernelWasm;
            }

            const impure: ?[]const u8 = try firstWasmImport(gpa, kbytes);
            if (impure) |name| {
                std.log.err(
                    "kernel wasm '{s}' imports '{s}' — a job kernel must be PURE.\n" ++
                        "  It runs in a Web Worker, which has no DOM, no canvas and no WebGPU,\n" ++
                        "  so an import there cannot be satisfied and the worker would die on\n" ++
                        "  instantiation. Keep kernels to codecs/zm/jobs and pure Zig.",
                    .{ kpath, name },
                );
                return error.ImpureKernel;
            }
            const enc: std.base64.Base64Encoder = std.base64.standard.Encoder;
            const b64: []u8 = try gpa.alloc(u8, enc.calcSize(kbytes.len));
            _ = enc.encode(b64, kbytes);
            break :blk try allocPrint(
                gpa,
                "<script>window.ZIMR_KERNEL_WASM = Uint8Array.from(atob(\"{s}\"), " ++
                    "function (c) {{ return c.charCodeAt(0); }});</script>\n{s}",
                .{ b64, try placesScript(gpa, kernel_wasm, "ZIMR_KERNEL_PLACES", folders) },
            );
        } else "";
        // The fullscreen button. Where the browser has a Fullscreen API it toggles the page's fullscreen; where it has
        // none - Safari on iPhone, which allows fullscreen to a video alone - or where the page is shown inside
        // another, which may forbid it, a tap explains what to do instead: on iPhone, the page added to the Home
        // Screen and opened from its icon runs as a web app, without the browser's bars (the head's
        // `apple-mobile-web-app-capable`; since iOS 26 every page so added). Opened that way the button has nothing
        // to do, and hides. A request refused - by promise, or by the prefixed API's `webkitfullscreenerror` - is
        // shown with its reason, and logged. The button sits inside the screen's safe area, clear of a home
        // indicator or a notch. It never has the keyboard's focus, neither from a click nor from Tab: a browser presses
        // the button that has it whenever Space or Enter goes down, and those keys are the app's. Tab is the app's too,
        // with the button or without it: with nothing left to move to, it would leave the page for the browser's own
        // toolbar. A page without the button (`--no-fullscreen-button`, from `App.fullscreen_button`) is still the
        // full-canvas page.
        const keep_tab_js: []const u8 =
            \\<script>
            \\window.addEventListener("keydown", function(event){
            \\  var inField=document.activeElement!==document.body;
            \\  if(event.key==="Tab"&&!inField){ event.preventDefault(); }
            \\});
            \\</script>
        ;
        const fs_js: []const u8 = if (fullscreen_landscape and fullscreen_button)
            \\<style>
            \\  html,body{margin:0;height:100%;background:#000;overflow:hidden}
            \\  #fsbtn{position:fixed;right:10px;bottom:10px;z-index:99998;
            \\    right:calc(10px + env(safe-area-inset-right, 0px));
            \\    bottom:calc(10px + env(safe-area-inset-bottom, 0px));
            \\    width:52px;height:52px;border:none;border-radius:10px;
            \\    background:#1e2a44;color:#cfe0ff;font:24px/52px monospace;
            \\    text-align:center;opacity:0.85}
            \\  #fshint{position:fixed;left:50%;bottom:72px;z-index:99998;transform:translateX(-50%);
            \\    bottom:calc(72px + env(safe-area-inset-bottom, 0px));
            \\    width:min(86vw, 420px);box-sizing:border-box;padding:12px 16px;border-radius:10px;
            \\    background:#1e2a44;color:#e8f0ff;font:15px/1.45 -apple-system, system-ui, sans-serif;display:none}
            \\</style>
            \\<button id="fsbtn" title="fullscreen">[ ]</button>
            \\<div id="fshint"></div>
            \\<script>
            \\(function(){
            \\  var button=document.getElementById("fsbtn");
            \\  var hint=document.getElementById("fshint");
            \\  var asWebApp=navigator.standalone===true||(window.matchMedia!==undefined&&
            \\    (matchMedia("(display-mode: standalone)").matches||
            \\    matchMedia("(display-mode: fullscreen)").matches));
            \\  if(asWebApp){ button.style.display="none"; return; }
            \\  function showHint(text){ hint.textContent=text; hint.style.display="block"; }
            \\  function hideHint(){ hint.style.display="none"; }
            \\  hint.addEventListener("click", hideHint);
            \\  function fullscreenElement(){ return document.fullscreenElement||document.webkitFullscreenElement; }
            \\  function hasFullscreen(){
            \\    return document.fullscreenEnabled===true||document.webkitFullscreenEnabled===true;
            \\  }
            \\  function refused(reason){
            \\    var text=reason&&reason.message?reason.message:String(reason);
            \\    console.warn("zimr: fullscreen refused: "+text);
            \\    showHint("Fullscreen was refused: "+text);
            \\  }
            \\  function settle(result){ if(result&&typeof result.catch==="function"){ result.catch(refused); } }
            \\  function declined(){ refused("the browser declined the request"); }
            \\  document.addEventListener("fullscreenerror", declined);
            \\  document.addEventListener("webkitfullscreenerror", declined);
            \\  function toggle(){
            \\    hideHint();
            \\    try{
            \\      if(fullscreenElement()){
            \\        settle(document.exitFullscreen?document.exitFullscreen():document.webkitExitFullscreen());
            \\        return;
            \\      }
            \\      if(!hasFullscreen()){
            \\        if(window.top!==window.self){
            \\          showHint("This page is shown inside another, which does not allow fullscreen. " +
            \\            "Open it on its own.");
            \\        }else{
            \\          showHint("This browser has no fullscreen for pages. On iPhone: tap Share, then Add to Home " +
            \\            "Screen, and open the page from its icon - it then runs without the browser's bars.");
            \\        }
            \\        return;
            \\      }
            \\      var page=document.documentElement;
            \\      settle(page.requestFullscreen?page.requestFullscreen():page.webkitRequestFullscreen());
            \\    }catch(error){ refused(error); }
            \\  }
            \\  function keepFocus(event){ event.preventDefault(); window.focus(); }
            \\  button.tabIndex=-1;
            \\  button.addEventListener("mousedown", keepFocus);
            \\  button.addEventListener("click", toggle);
            \\})();
            \\</script>
            \\
        ++ keep_tab_js
        else if (fullscreen_landscape)
            \\<style>
            \\  html,body{margin:0;height:100%;background:#000;overflow:hidden}
            \\</style>
            \\
        ++ keep_tab_js
        else
            "";
        // The page's log: the last lines of console.{log,warn,error} at the page's lower edge, so that they can be read
        // without devtools, on a phone say. PLAIN JS and at most MAX lines, no wasm handles, so it cannot grow the way
        // the earlier wasm-side log did (that leaked JS handles per call and bricked the device).
        //
        // It comes up with the first line. That is for whoever makes the app: over a game it covers the picture and
        // the buttons. With `--log-on-request` (from `App.log_on_page`) the lines are only kept. An error shows them
        // for ten seconds, and a page opened with `?log` behind its address shows all of them as they come.
        const log_js: []const u8 = try allocPrint(gpa, "<script>\n({s})({});\n</script>", .{
            \\function (onRequest) {
            \\  var MAX = 200, SHOWN_MS = 10000, lines = [], panel = null, hiding = 0;
            \\  var showsAll = !onRequest || /[?&]log(&|=|$)/.test(location.search);
            \\  window.__wzLog = lines; // for the view of a page that stopped
            \\  function ensure() {
            \\    if (panel) return panel;
            \\    panel = document.createElement("pre");
            \\    panel.style.cssText = "position:fixed;left:0;bottom:0;max-height:40%;width:100%;" +
            \\      "margin:0;padding:6px 8px;background:rgba(0,0,0,0.72);color:#cfe;" +
            \\      "font:11px/1.35 monospace;white-space:pre-wrap;z-index:99997;overflow:auto;" +
            \\      "pointer-events:none";
            \\    (document.body || document.documentElement).appendChild(panel);
            \\    return panel;
            \\  }
            \\  function hide() { panel.style.display = "none"; }
            \\  function add(level, args) {
            \\    var parts = [];
            \\    for (var i = 0; i < args.length; i++) {
            \\      var a = args[i];
            \\      parts.push(typeof a === "string" ? a : String(a));
            \\    }
            \\    lines.push((level === "log" ? "" : "[" + level + "] ") + parts.join(" "));
            \\    if (lines.length > MAX) lines.splice(0, lines.length - MAX);
            \\    if (!showsAll && level !== "error") return;
            \\    var p = ensure();
            \\    p.textContent = lines.join("\n");
            \\    p.style.display = "block";
            \\    p.scrollTop = p.scrollHeight;
            \\    if (!showsAll) {
            \\      clearTimeout(hiding);
            \\      hiding = setTimeout(hide, SHOWN_MS);
            \\    }
            \\  }
            \\  ["log", "warn", "error"].forEach(function (m) {
            \\    var orig = console[m].bind(console);
            \\    console[m] = function () {
            \\      try { add(m, arguments); } catch (e) {}
            \\      return orig.apply(console, arguments);
            \\    };
            \\  });
            \\}
            ,
            log_on_request,
        });
        // The JS section: either INLINE the transpiled runtime, or (for the
        // gallery's served pages, --external-js) reference a shared zimr.js via
        // <script src> so the ~500KB runtime is fetched + cached ONCE instead of
        // per example. The wasm_setup (WASM_URL / WASM_BYTES global) precedes both.
        const version_setup: []const u8 = if (args.@"--page-version") |version|
            try allocPrint(gpa, "<script>window.ZIMR_VERSION = {f};</script>\n", .{std.json.fmt(version, .{})})
        else
            "";
        const js_section: []const u8 = if (external_js_opt) |ext|
            try allocPrint(
                gpa,
                "{s}{s}{s}{s}<script type=\"text/x-zimr-main\" id=\"__wzmain\" data-src=\"{s}\"></script>",
                .{ wasm_setup, kernel_setup, worker_setup, audio_worklet_setup, ext },
            )
        else
            try allocPrint(
                gpa,
                "{s}{s}{s}{s}<script type=\"text/x-zimr-main\" id=\"__wzmain\">\n{s}\n</script>",
                .{ wasm_setup, kernel_setup, worker_setup, audio_worklet_setup, js_out },
            );
        const html: []u8 = try allocPrint(gpa,
            \\<!doctype html>
            \\<meta charset="utf-8">
            \\<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
            \\<meta name="apple-mobile-web-app-capable" content="yes">
            \\<meta name="mobile-web-app-capable" content="yes">
            \\<meta name="apple-mobile-web-app-status-bar-style" content="black-translucent">
            \\<title>{s}</title>
            \\{s}
            \\<script>
            \\{s}
            \\</script>
            \\<script>
            \\// zimr: what the main script needs of the browser before it can even be read, checked in plain old
            \\// JavaScript, which every browser reads. The main script writes 64-bit integers as BigInt literals
            \\// (`0n`), which a browser without BigInt cannot parse - Safari before 14 stops at the first with
            \\// "No identifiers allowed directly after numeric literal", and the page shows nothing it can use. So
            \\// the main script waits below under a type no browser runs, and is loaded only where nothing is
            \\// missing; elsewhere the page says what is.
            \\window.__wzMissing = [];
            \\if (typeof WebAssembly !== "object") {{
            \\  window.__wzMissing.push("WebAssembly");
            \\}}
            \\if (typeof BigInt !== "function" || typeof BigInt64Array !== "function") {{
            \\  window.__wzMissing.push("BigInt (Safari 15, Chrome 67, Firefox 68)");
            \\}}
            \\</script>
            \\{s}
            \\{s}{s}
            \\<script>
            \\// zimr: the main script loaded - copied from its holder into a script the browser runs, at once, or
            \\// fetched from its `data-src` - then `start()` once the page is loaded. Where the check above found
            \\// something missing, the page says what, and what runs zimr pages, instead.
            \\(function () {{
            \\  if (window.__wzMissing.length > 0) {{
            \\    var lacking = window.__wzMissing.slice();
            \\    if (!navigator.gpu) {{
            \\      lacking.push("WebGPU (Safari 26, Chrome 113, Firefox 141)");
            \\    }}
            \\    window.__wzFail("It lacks " + lacking.join(", ") + ".\n" +
            \\      "zimr pages run in Chrome 113 or later, Safari 26 or later (iOS and iPadOS 26), " +
            \\      "and Firefox 141 or later.", "This browser cannot run this page");
            \\    return;
            \\  }}
            \\  function runStart() {{
            \\    if (typeof start !== "function") {{
            \\      window.__wzFail("start() is not defined — the main script failed to evaluate " +
            \\        "(its top-level threw before finishing; see any error above).");
            \\      return;
            \\    }}
            \\    try {{ start(); }} catch (error) {{ window.__wzStopped(error, window.ZIMR_PLACES); }}
            \\  }}
            \\  function startOnceLoaded() {{
            \\    if (document.readyState === "loading") {{
            \\      window.addEventListener("DOMContentLoaded", runStart);
            \\    }} else {{
            \\      runStart();
            \\    }}
            \\  }}
            \\  var holder = document.getElementById("__wzmain");
            \\  var main = document.createElement("script");
            \\  var source = holder.getAttribute("data-src");
            \\  if (source) {{
            \\    main.src = source;
            \\    main.onload = startOnceLoaded;
            \\    main.onerror = function () {{ window.__wzFail("the main script did not load: " + source); }};
            \\    holder.parentNode.insertBefore(main, holder);
            \\  }} else {{
            \\    main.text = holder.text;
            \\    holder.parentNode.insertBefore(main, holder);
            \\    startOnceLoaded();
            \\  }}
            \\}})();
            \\</script>
            \\
        , .{ title_text, fs_js, stopped_page_js, log_js, version_setup, js_section });
        try writeAllStdout(init.io, html);
    } else {
        try writeAllStdout(init.io, js_out);
        if (start_on_load) {
            try writeAllStdout(init.io, start_on_load_js);
        }
    }
}

test "a page's wasm goes without its debug sections and keeps every other" {
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const header: []const u8 = "\x00asm\x01\x00\x00\x00";
    // Sections are an id, a length and that many bytes; a custom one (id 0) begins with the length of its name.
    const types: []const u8 = "\x01\x04\x01\x60\x00\x00";
    const debug_line: []const u8 = "\x00\x0e\x0b.debug_line\xaa\xbb";
    const names: []const u8 = "\x00\x07\x04name\x01\x00";
    const with_debug: []const u8 = header ++ debug_line ++ types ++ debug_line ++ names;
    const kept: []const u8 = try withoutDebugSections(arena_state.allocator(), with_debug);
    try expectEqualSlices(u8, header ++ types ++ names, kept);
}

test "a C literal's characters decode as C reads them" {
    const expectEqual = std.testing.expectEqual;
    // A hex escape with two digits and with one, an octal escape, a plain character, an escaped quote.
    try expectEqual(@as(?u8, 0x76), characterConstantByte("\\x76"));
    try expectEqual(@as(?u8, 0x0a), characterConstantByte("\\xa"));
    try expectEqual(@as(?u8, 0x76), characterConstantByte("\\166"));
    try expectEqual(@as(?u8, 'v'), characterConstantByte("v"));
    try expectEqual(@as(?u8, '\''), characterConstantByte("\\'"));
    // A multi-character constant, and an empty one, hold no single character.
    try expectEqual(@as(?u8, null), characterConstantByte("ab"));
    try expectEqual(@as(?u8, null), characterConstantByte(""));
    // wasm32's char is signed: 0xaa is -86 as a value.
    try expectEqual(@as(i32, -86), characterConstantValue(0xaa));
    try expectEqual(@as(i32, 0x76), characterConstantValue(0x76));
    // A literal's text keeps its quotes; its body is what lies between them.
    try expectEqualStrings("}", literalBody("\"}\""));
    try expectEqualStrings("\\x7d", literalBody("'\\x7d'"));
    const decoded: []u8 = try decodeCString(testing_allocator, "\\000\\a\\x41\\\"z\\x0041");
    defer testing_allocator.free(decoded);
    try expectEqualSlices(u8, &.{ 0, 7, 0x41, '"', 'z', 0x41 }, decoded);
}

/// The JavaScript of one C program, as the command makes it when it is given no options.
fn javaScriptOf(arena: Allocator, c_source: []const u8) ![]const u8 {
    const preprocessed: Preprocessed = try preprocess(arena, c_source);
    var lexer: Lexer = .{ .src = preprocessed.src };
    var tokens: ArrayList(Token) = .empty;
    while (true) {
        const token: Token = lexer.nextToken();
        try tokens.append(arena, token);
        if (token.kind == .eof) {
            break;
        }
    }
    var transpiler: Transpiler = .init(arena, tokens.items, preprocessed.defines, false);
    try transpiler.run();
    return transpiler.out.items;
}

test "a program's memory is as large as what it lays out, and can grow only where the program grows it" {
    var arena_state: ArenaAllocator = .init(testing_allocator);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    const SizedProgram = struct { c_source: []const u8, memory: []const u8 };
    const programs: [4]SizedProgram = .{
        .{
            .c_source =
            \\uint32_t twice(uint32_t const a0) {
            \\ return a0 + a0;
            \\}
            ,
            .memory = "65536",
        },
        .{
            .c_source =
            \\struct arr_200000_u8_1 { uint8_t array[200000]; };
            \\static struct arr_200000_u8_1 field__2;
            \\uint8_t at(uint32_t const a0) {
            \\ uint8_t *t0;
            \\ t0 = &((&field__2))->array[a0];
            \\ return (*t0);
            \\}
            \\static struct arr_200000_u8_1 field__2 = {{0}};
            ,
            .memory = "262144",
        },
        .{
            // Each call has a `t0` of its own: a megabyte of stack.
            .c_source =
            \\struct arr_2_u32_1 { uint32_t array[2]; };
            \\static uint32_t sum__2(uint32_t const a0) {
            \\ uint32_t *t1;
            \\ uint32_t t2;
            \\ struct arr_2_u32_1 t0;
            \\ t1 = &t0.array[(uintptr_t)0ul];
            \\ (*t1) = a0;
            \\ if (a0 == UINT32_C(0)) {
            \\  return a0;
            \\ }
            \\ t2 = sum__2(a0 - UINT32_C(1));
            \\ return t2 + (*t1);
            \\}
            ,
            .memory = "1114112",
        },
        .{
            .c_source =
            \\int32_t more(uint32_t const a0) {
            \\ return zig_wasm_memory_grow(0, a0);
            \\}
            ,
            .memory = "65536, { maxByteLength: 256 * 1024 * 1024 }",
        },
    };
    for (programs) |program| {
        const js: []const u8 = try javaScriptOf(arena, program.c_source);
        const call: []const u8 = "__MEM = new ArrayBuffer(";
        const start: usize = (indexOf(u8, js, call) orelse return error.TestUnexpectedResult) + call.len;
        const end: usize = indexOfPos(u8, js, start, ");\n") orelse return error.TestUnexpectedResult;
        try expectEqualStrings(program.memory, js[start..end]);
    }
}

test "adjacent string literals join as C joins them, escapes ending at each literal's end" {
    const gpa: Allocator = testing_allocator;
    var arena_state: ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena: Allocator = arena_state.allocator();
    var tokens: ArrayList(Token) = .empty;
    try tokens.appendSlice(arena, &.{
        .{ .kind = .punct, .text = "{" },
        .{ .kind = .str, .text = "\"\\x1\"" },
        .{ .kind = .str, .text = "\"2\"" },
        .{ .kind = .punct, .text = "}" },
    });
    try mergeAdjacentStringLiterals(arena, &tokens);
    try std.testing.expectEqual(@as(usize, 3), tokens.items.len);
    const joined: []u8 = try decodeCString(arena, literalBody(tokens.items[1].text));
    try expectEqualSlices(u8, &.{ 0x01, '2' }, joined);
    // Every byte survives a round trip through the encoding.
    var every_byte: [256]u8 = undefined;
    for (&every_byte, 0..) |*byte, value| {
        byte.* = @intCast(value);
    }
    const encoded: []const u8 = try encodeCString(arena, &every_byte);
    const decoded: []u8 = try decodeCString(arena, literalBody(encoded));
    try expectEqualSlices(u8, &every_byte, decoded);
}
