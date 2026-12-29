# Whole-Project Dead-Code Lint Plan (`dead-code`)

Goal: upgrade `zimrlint`'s dead-code detection from single-file private-decl token counting (`unused-global`) to a
whole-project, cross-file reachability analyzer (`tools/dead_code.zig`) that works cleanly for BOTH:
- **Application repos** (`JustHike`, `template/`, any game using `zimr.Project`) — where nothing is a public library,
  and every unreachable `pub` function, struct method, cycle, test-only remnant, or orphan `.zig` file is real bloat;
- **Library + engine repos** (`zimr` itself) — both today while `examples/` live in-tree, and tomorrow if `examples/`
  move out into a separate repository.

Inspired by comparing `armrib/zigroot` (which targets Zig 0.15 and bare `b.addExecutable` calls) against `zimrlint`'s
existing cross-file infrastructure (`tools/stale_pointers.zig`, `tools/import_graph.zig`, `tools/ast_children.zig`,
and `zimr.Project` in `build.zig`).

---

## 1. What `unused-global` Misses Today

`runUnusedPrivateGlobals` (`tools/zimrlint.zig:6861`) scans ONE file at a time with raw token counts:

1. **All `pub` declarations are blind spots.** Because Zig has no `pub(crate)` / `internal` visibility, cross-file
   helpers MUST be `pub`. In `JustHike` and internal `zimr/src/` files, the vast majority of dead functions are `pub`.
2. **All struct / enum / union methods and constants are blind spots.** Because `zimr` enforces `file-as-struct`,
   most logic lives inside `pub const WorldRenderer = struct { fn helper(...) ... };`. Neither private nor `pub`
   methods are checked.
3. **Recursion and dead cycles escape completely.** `fn dead(n: u32) { dead(n - 1); }` has token count 2 (`> 1`), so
   it passes. Mutual cycles `a() <-> b()` pass for the same reason.
4. **Tests keep dead production code alive.** Deleting the last production caller of `foo()` while leaving
   `test "foo"` behind looks "referenced" to token counting.
5. **Orphan `.zig` files are never caught.** A file deleted from `@import(...)` stays in `src/` forever and keeps
   being linted (just like the 6 unimported test files once found by hand in `src/tests.zig:34`).
6. **Homonym collisions hide dead private functions.** A private `fn reset()` looks referenced if `other.reset()`
   appears anywhere in the same file.

---

## 2. Answering the Core Design Questions

### Q1. "If a test uses a function, is it enough to not be dead?"

**No — for production declarations, test-only reachability is NOT enough.**

The most common way dead code accumulates in a fast-moving codebase is a refactor that removes a feature's callers in
gameplay/engine code while leaving its unit tests intact. Treating `test "..."` blocks as production roots hides that
dead subsystem forever.

We solve this cleanly with **two-color reachability** (`prod_live` and `test_live`):

- **Pass 1 (`prod_live`):** BFS/DFS starting ONLY from production entry roots (`--entry`) and declared public library
  surfaces (`--api`). **Never walks into `test "..."` blocks**, never walks into `--test-root` files, and ignores
  `std.testing.refAllDecls` / `refAllDeclsRecursive`.
- **Pass 2 (`test_live`):** BFS/DFS starting from `test "..."` blocks in reachable files AND from `--test-root` files
  (still ignoring `refAllDecls` / `refAllDeclsRecursive`, which are compile-check sweeps rather than real usages).

Every file and every declaration lands in one of four unambiguous states:

| File / Decl | `prod_live` | `test_live` | Verdict |
|---|---|---|---|
| Reached by app / API | yes | any | **Live.** |
| File never imported by entry, API, or test root | no | no | **Dead (orphan `.zig` file).** Catches forgotten source files AND unrun test files. |
| Decl reached by neither production nor tests | no | no | **Dead (unreferenced / dead cycle).** |
| Decl in a **test-only file** (`*_tests.zig`, `src/tests/*.zig`, etc.) | no | yes | **Live** (tests ARE that file's entry point; unused helpers inside test files are still caught when `test_live == false`). |
| **`pub` decl in a production file** reached ONLY by tests | no | yes | **Dead (`only reached by tests`).** Either delete it along with its stale tests, move the helper into a test file, or add `// lint:off dead-code: <why>`. |
| **Private decl in a production file** reached ONLY by tests | no | yes | **Design choice (measured in Section 8):** See options T1 vs T2 below. |

**Private test-only helpers inside production files — T1 vs T2:**
- **T1 (Strict — flag ALL test-only decls, `pub` and private):** Catches stale private helpers kept alive by stale
  tests too; genuine in-file test helpers carry `// lint:off dead-code: test helper` (or live in a `const test_helpers`
  container with ONE `// lint:off dead-code: test helpers`, since `lint:off` is transitive!).
- **T2 (Visibility split — flag `pub` test-only decls; allow private test-only decls in the same file):** Zero friction
  for common in-file `expectNear` / `makeTestWorld` private helpers; catches every dead `pub` API/subsystem whose only
  remaining caller is a test.
- **Preferred choice:** Start by measuring BOTH counts on `zimr` and `JustHike` in Section 8. Default to **T2** for
  low friction if private in-file test helpers number in the hundreds (or **T1** with container-level transitive
  `lint:off` if the count is small — let the real data decide, per `claude.md`).

### Q2. "Maybe it is kind of dead if no example reaches it? Eventually the examples could move out of `zimr` repo, so maybe the reached-by-example test is not very good?"

**Simon's instinct is right: a blocking lint rule MUST NOT break if `examples/` moves out of `zimr`.**

Compare the three candidate root models:

- **Option A — All `pub` decls exempt everywhere (status quo):** Safe when examples move, useless for `JustHike` and
  useless for `zimr`'s internal files. **Rejected.**
- **Option B — Examples are the ONLY roots for `zimr/src/` (no library surface):** Catches unused `zimr` APIs today,
  but (1) false-positives on APIs used by `JustHike` (which lives in its own repo!), and (2) collapses completely the
  day `examples/` moves out of `zimr`. **Rejected as the blocking gate.**
- **Option C (Chosen) — Explicit `--entry` roots + `--api` library roots, following Zig's real visibility rules, PLUS
  an on-demand `--no-api` / `--used-by <dir>` audit mode:**
  1. **App repos (`JustHike`, `template/`, any `zimr.Project`):** Have **ZERO `--api` roots** and ONLY `--entry` roots,
     supplied **automatically** by `zimr.Project` (`addApp` app root + shaders + compute kernels + job kernels,
     `addHostProgram`, `addTest`/`addModuleTest`/`addJobKernelTest`). Zero boilerplate in the game's `build.zig`,
     100% whole-program precision.
  2. **Library repos (`zimr`):**
     - `--api` names `zimr`'s declared external library entry modules (`src/zimr.zig`, `src/zimrmath.zig`,
       `src/zimrnum.zig`, `src/zimrrl.zig`, `src/kompute.zig`, `src/zimrphysics.zig`, `src/net_core.zig`,
       `src/forest_light_land.zig`, `src/i18n.zig`, `src/shader_interface.zig`, `src/shader_builtins.zig`,
       `src/shader_codegen.zig`, `src/command_line.zig`, `build.zig`).
     - `--entry` names `zimr`'s tools and (while they live in-tree) examples.
     - `--test-root` names `src/tests.zig`, `src/robot_tests.zig`, `fast_test_roots`, etc.
     - **`--api` follows Zig's exact public visibility rules:**
       - A `pub` decl in an `--api` file is public API (live even with zero in-repo examples).
       - A `pub const sub = @import("sub.zig");` re-exports `sub.zig`'s namespace, so `sub.zig`'s `pub` decls are
         reachable by outside users (`z.sub.foo()`) and inherit API status.
       - A `pub const Thing = @import("internal.zig").Thing;` exposes ONLY `Thing` (and `Thing`'s `pub` members) —
         **NOT** unrelated `pub` decls in `internal.zig`!
       - A **private** `const impl = @import("impl.zig");` exposes **NOTHING** of `impl.zig` to outside users. All
         `pub` decls in `impl.zig` (`wgpu_vulkan.zig`, `vk_backend.zig`, `text2d.zig`, `glyph_atlas.zig`,
         `system_font.zig`, `codecs.zig`, `spv2wgsl.zig`, etc.) MUST be called by live code.
       - Every **private** decl, private struct method, and private cycle in EVERY file (including `--api` files like
         `src/zimrmath.zig` and `src/ui.zig`) is strictly checked.
     - **Result when `examples/` moves out of `zimr`:** ZERO false positives, ZERO breakage, and internal engine code
       + private methods + orphan files stay strictly gated!
  3. **On-demand API usage audit (`zig build dead-code-api`):** Runs the exact same analyzer with `--api` omitted
     (treating only examples, tools, and optional `--used-by ../JustHike/src` as live callers). Shows every exported
     `zimr` library API that no example or game uses yet, so Simon can prune library bloat whenever desired without
     making builds fragile.

### Q3. "Maybe we can `lint:off` functions that are dead but we still want to keep it for some reason?"

**Yes — using zimr's existing `// lint:off dead-code: <why>` syntax, upgraded with TWO safeguards:**

1. **Transitive root seeding:** Marking a deliberately kept entry function (e.g. a debug tool or future hook) with
   `// lint:off dead-code: ad-hoc debug visualizer` seeds THAT declaration as live and propagates reachability to all
   private helpers it calls. You annotate ONE root, never a cascade of 15 internal helpers.
   - Works at declaration level (`// lint:off dead-code: <why>` trailing or leading line) and file level
     (`//! lint:off dead-code: <why>` for a kept orphan/reference file).
2. **Stale `lint:off dead-code` detection (inspired by `zigroot`'s stale-ignore check):**
   - Pass 1 runs **without** `lint:off dead-code` seeds.
   - Any declaration carrying `// lint:off dead-code` that is **already `prod_live`** without its suppression is
     reported as:
     `stale 'lint:off dead-code': '<name>' is reachable - remove the directive`
   - File-level `//! lint:off dead-code` acts as a broad file-level opt-out (for kept orphan or reference files).
   - Therefore, kept-dead declaration annotations stay honest forever and automatically clean themselves up when the
     code gets wired in.

---

## 3. Relationship to `unused-global`

- Keep `unused-global` intact as the fast per-file rule with **mechanical `--fix` deletion** for unused private
  `const`/`var` (especially leftover `const Vec = zm.Vec;` aliases during `zig build lint-fix`).
- Add **`dead-code`** as a cross-file rule in `tools/dead_code.zig` (sibling to `tools/stale_pointers.zig`), invoked
  from `tools/zimrlint.zig` after the per-file loop (skipped during `--fix`, cached by a whole-tree `Stamp` just like
  `stale-pointer`).
- When ONLY cross-file rules (`import-cycle`, `stale-pointer`, `dead-code`) are enabled without `--fix`, `zimrlint`
  skips the per-file `analyzeSourceAllRules` loop so standalone `dead-code` runs never waste time re-linting all
  per-file rules or clobbering per-file stamps.
- When both `unused-global` and `dead-code` are enabled in the same run, deduplicate exact `(file, line)` hits so a
  dead file-scope private decl is never printed twice.

---

## 4. Technical Architecture (`tools/dead_code.zig`)

### 4.1 Data Model & Parsing

Reuses the proven patterns from `tools/stale_pointers.zig` and `tools/ast_children.zig`:
- **Parallel AST parsing & line-table indexing** via `Io.Group` over all `Source` files (`args.files` with
  `is_checked = true`, plus `--reads` / `--used-by` files with `is_checked = false`). Each file precomputes a
  `line_starts` byte-offset table in parallel so token `(line, col)` lookup is `O(log N)` instead of quadratic.
- **Declaration Graph:**
  - Nodes are **Files**, **Containers** (file root, `struct`, `enum`, `union`, generic type-returning `fn` bodies,
    and `if`/`switch`-branched containers like `ClientApp` and `platform.current`), and **Declarations** (`fn_decl`,
    `var_decl` const/var/type, `comptime` block, `test_decl`).
  - Inline/local structs declared inside function bodies (`const Eval = struct { ... };`) are walked into so any
    outer helpers they call stay live.
  - Struct fields and enum variants are **NOT** flagged as dead (they are frequently accessed via `extern struct` wire
    layouts, GPU UBOs, `@typeInfo`, `@field`, and `std.meta.tags`).
- **Module & Import Resolution (memoized per file):**
  - Relative `.zig` paths resolved against the importing file's directory.
  - Named modules (`@import("zm")`, `@import("zimr")`, `@import("menu_background_fs_io")`, etc.) resolved via:
    1. Explicit `--module <name>=<path>` mappings (from `build.zig` / `zimr.Project`),
    2. `//! lint:alias <name>` headers declared by files themselves (plus `"zimr"` for `src/zimr.zig`),
    3. Unique stem fallback with checked-file precedence over `--reads` stems (preventing basename collisions between a
       game's own shader like `JustHike/src/shaders/video_yuv_fs.zig` and `zimr/src/shaders/video_yuv_fs.zig`).
  - `@import("root")` resolves to the set of `--entry` files.
  - `@embedFile("<stem>.wgsl")` automatically links `<stem>.zig` (`shaderMain`/`Io`/`Out`) and `<stem>_io.zig`.

### 4.2 Zero-False-Positive Reference Resolution

In a blocking linter, a false negative is harmless while a false positive breaks builds. Every Zig construct used in
`zimr` and `JustHike` is handled conservatively:

1. **Direct lexical references:** Bare identifiers resolve up enclosing lexical/container scopes (`C -> C.outer -> file`).
2. **Static qualified access (`mod.foo`, `Type.bar`, `@This().baz`):** Resolves LHS through memoized `resolveDeclTarget`
   across import bindings, `const` type aliases, generic type functions, and **multi-branch `if`/`switch` containers**
   (so `platform.current.foo()` marks `foo` live in ALL FOUR of `web.zig`, `windows.zig`, `linux.zig`, `headless.zig`
   simultaneously!).
3. **Instance method calls (`x.method(...)`) and member accesses (`x.member`):**
   - Lightweight `typeOf` resolves receiver types from explicit type annotations (nearly universal in `zimr`/`JustHike`
     thanks to `untyped-local`!), parameter types, struct field types, function return types, and `std` container/enum
     helpers (`ArrayList`, `HashMap`, `std.enums.values`, `std.meta.stringToEnum`, `gpa.create`/`alloc`).
   - When the receiver resolves to concrete container(s) `K`: add exact edges `caller -> K.members[method]`.
   - **Conservative fallback when receiver type is unknown** (`anytype` like `gl: anytype`, `comptime T: type`
     parameters, or arbitrary external call returns): record a name-based wildcard reference `*.method` that resolves
     to matching `pub` members (and same-file private methods) in containers of reachable files.
4. **Decl literals (`.init(...)`, `.make(...)`, `.empty`, `.zero`):**
   - Because `zimr` enforces `prefer-decl-literal`, `.foo(...)` and `.foo` are everywhere.
   - Propagate expected target type from: `const/var` type annotation, assignment LHS, `return` enclosing function
     return type, struct literal field type, `@as(T, ...)`, and call argument parameter type.
   - **Conservative fallback:** for call decl-literals `.foo(...)` (which can never be enum tags!) or `.foo` when
     expected type is unknown, mark matching `pub` members named `foo` in reachable containers.
5. **Zig, `std`, shader, and `kompute` contracts (auto-live inside any live container):**
   - `export fn`, `export const`, `export var`, `extern var ... addrspace(...)` (WASM/C ABI and SPIR-V bindings).
   - `pub fn format`, `pub fn hash`, `pub fn eql`, `pub fn hashAdapted`, `pub fn eqlAdapted`, `pub fn jsonParse`,
     `pub fn jsonParseFromValue`, `pub fn jsonStringify`.
   - `comptime { ... }` blocks inside any live container (so `installSpirvEntry(shaderMain)` and compile-time contract
     checks keep everything they touch live).
   - Shader `*_io.zig` schema sections (`Attributes`, `Builtins`, `Inputs`, `Outputs`, `Ubo`, `Uniforms`, `Samplers`,
     `Storage`, `ubo_group`, `sampler_config`, `view_dim`, `sample_kind`) inside any file imported by a shader or named
     `*_io.zig`.
   - `kompute` compute kernel registration: `k.installKernel(M, "name")`, `k.installKernelLean(M, name)`, and
     `k.installKernels(M)` resolve string literals from `"name"` or `M.kernels`/`M.native_kernels`/`M.exported`
     (following re-exports like `zn_mlp_kernels.zig`), keeping installed kernels + `config`/`Buffers`/`Params` live
     while still catching un-installed dead `pub fn`s; single-entry kernel files without `comptime` install blocks
     seed their `pub fn`s automatically.
   - `@hasDecl(T, "name")` / `@field(T, "name")` with string literal `"name"` resolves `name` on `T` (or conservatively
     on reachable containers when `T` is generic); dynamic `@hasDecl(T, dyn)` / `@field(T, dyn)` and `@typeInfo(T)`
     touching `.decls` or Zig 0.18 `.decl_names` conservatively mark concrete `T`'s `pub` decls live (never a global
     wildcard across unrelated files).
   - `std.testing.refAllDecls` / `refAllDeclsRecursive` are ignored on production modules so compile-sweeps do NOT hide
     dead code; in an explicit `--test-root` aggregator (`src/robot_tests.zig`), `refAllDecls(@This())` evaluates the
     aggregator's own `pub const foo = @import(...)` bindings in test color so aggregated test files run.
6. **Dead-Cycle Grouping (Tarjan SCC):**
   - After reachability completes, run iterative Tarjan SCC on unreachable declarations.
   - Distinguish clearly in diagnostics:
     - Orphan file: `orphan file: never imported by any entry point, public API, or test root`
     - Test-only `pub` decl: `dead pub fn 'foo' (only reached by tests - unreachable from production)`
     - Dead cycle: `dead private fn 'a' (in unreachable cycle with 'b')`
     - Self-recursive dead fn: `dead private fn 'a' (only calls itself)`
     - Plain dead decl: `dead pub fn 'foo' (never referenced)` / `dead private fn 'bar' (only reached from dead 'foo')`
     - Stale suppression: `stale 'lint:off dead-code': 'foo' is reachable - remove the directive`

### 4.3 Performance & Caching

- Parallel AST parsing + `line_starts` construction via `Io.Group`, `O(log N)` token line lookup, per-file import
  memoization, and `Decl.resolved_target` memoization.
- Cached by a whole-tree `Stamp` in `--cache-dir` keyed on binary mtime + file paths/mtimes + root/module/flag
  configuration (~10 ms warm stamp hit on clean trees!).

---

## 5. CLI & `build.zig` Integration

### New `zimrlint` CLI Flags
- `--entry <path>` (repeatable; optional `path:sym1,sym2` or `sym1,sym2=path` for named compute kernel entries)
- `--api <path>` (repeatable; public library API root)
- `--test-root <path>` (repeatable; standalone test root)
- `--module <name>=<path>` (repeatable; explicit build-wired module import target)
- `--used-by <dir>` (repeatable; external consumer directory read as live callers, never linted — e.g. checking
  `zimr` public API usage against `../JustHike/src`)
- `--roots-from <path>` (file listing `entry`, `api`, `test`, `module` lines so Windows never hits the 32 KB command-line
  limit)
- `--flag-private-test-only` (opt-in T1 strict mode flagging private test-only decls in production files)
- `--dead-code-stats` (prints `files`, `orphans`, `dead_decls`, `test_only_pub`, `test_only_private`, `stale_directives`)

### Automatic `zimr.Project` Wiring (Zero Config for Games!)
In `zimr/build.zig`:
- Add `.dead_code` to `LintRule` (opt-in, like every other rule).
- Store `lint_run: ?*Run` on `Project` and `AppContext`.
- Automatically feed roots into `lint_run`:
  - `Project.addApp`: `--entry <app_root>`, `--entry <app_dir>/kernels.zig` when `.job_kernels`, and for each
    `.compute_kernels` entry: `--module <basename>=<src>`, optional `--module <host.import_name>=<host.source>`, and
    `--entry <syms>=<src>`.
  - `AppContext.addShaderDepWith`: `--module <shader>=<src>`, `--module <shader>_io=<io>`, and `--module <lib>=<path>`
    for shader library dependencies (e.g. `light_points`).
  - `Project.addHostProgram`: `--entry <module.root_source_file>`.
  - `Project.addTest` / `Project.addModuleTest` / `Project.addJobKernelTest`: `--test-root <root>`.
- Add `zig build dead-code` (library-safe `--api` + `--entry` + `--test-root`) and `zig build dead-code-api` (strict
  API usage audit without `--api`, accepting `-- --used-by ../JustHike/src`) in `zimr/build.zig`.
- Enabled `.dead_code` in `template/build.zig` (passes with 0 findings).

---

## 6. Verification Plan

1. **Unit tests in `tools/dead_code.zig` (10 tests, run via `zig test tools/dead_code.zig`, `zig test -fsanitize-thread tools/dead_code.zig`, and `zig build lint-test`):**
   - Cross-file unused vs live `pub` fn.
   - Dead private & `pub` struct methods, mutual dead cycles (Tarjan SCC), self-recursion, and dead-helper cascades.
   - Orphan `.zig` file detection and `--test-root` handling.
   - Two-color test separation (`test "..."` + `refAllDecls` vs production; private same-file test helpers allowed under T2).
   - `--api` library visibility (direct `pub`, `pub const sub = @import(...)`, selective `pub const T = @import(...).T`,
     private `const impl = @import(...)`).
   - Transitive `// lint:off dead-code` keeping helpers alive + stale `// lint:off dead-code` firing when live.
   - Multi-branch `switch` containers (`platform.current`), `anytype` receivers, std duck hooks (`format`).
   - Inline structs in function bodies, `comptime T: type` parameters, and `std.enums.values`.
   - `@embedFile("<shader>.wgsl")`, `Builtins` shader `_io` section, checked-file stem precedence over `--reads`, and
     single-entry `kompute` kernels.
   - `--test-root` aggregator `refAllDecls(@This())`, dynamic `@hasDecl(set, name)`, and `kompute` `installKernelLean`.
2. **End-to-end integration test in `tools/zimrlint.zig` (`zig build lint-test`):**
   - Cross-file roots, transitive `lint:off`, `--used-by` external consumer, and whole-tree stamp caching.
3. **Real-world measurement on `template/` (391 files), `JustHike` (608 files), and `zimr` (977 / 1,197 files):**
   - Recorded in Section 8 below.

---

## 7. Open Decisions for Rollout (After Implementation & Measurement)

1. **Private in-file test helpers (T2 default vs T1 `--flag-private-test-only`):** Settled by Section 8 measurements
   below — T2 is the clear default (`2,878` private test-only helpers in `zimr`, `619` in `JustHike`, mostly
   `const expect = std.testing.expect` aliases required by `no-qualified-std` and local `makeTest*` fixtures).
2. **Existing findings cleanup & gate rollout:**
   - `template/build.zig`: already clean (`0` findings) — `.dead_code` enabled.
   - `JustHike/build.zig`: only `96` findings (all genuine dead code / retired test-only `pub` helpers, `0` orphans) —
     ready to prune or `lint:off` and flip `.dead_code` on as a blocking gate!
   - `zimr/build.zig`: `757` findings in library-safe `zig build dead-code` (mostly retired raylib/WebGL1 functions in
     `runtime.zig`/`text2d.zig`/`image.zig`/`shapes2d.zig`/`draw3d.zig`, retired `WasmHost` in `bridge.zig`, `50` dead
     private ImGui helpers in `plot3d.zig`, and `17` orphan files) — ready for a dedicated cleanup PR before enabling
     `.dead_code` in `zimr_lint_rules`.

---

## 8. Measurements & Journal

Measured on Linux x86_64 with pinned Zig `0.18.0-dev.1829+2d368e17e` (`zimr` HEAD `68238d56`, `JustHike` HEAD `647d4ad`).

### 8.1 Real-World Results Across All Three Projects

| Target | Mode | Files (`checked` + `--reads`/`--used-by`) | Total findings | Orphans | Dead decls | `test_only_pub` | `test_only_private` (allowed under T2) | Cold time | Warm (stamp) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `template/` | App (`--entry` only) | 391 (3 + 388) | **0** | 0 | 0 | 0 | 0 | 1.80 s | **10 ms** |
| `JustHike` | App (`--entry` only, auto-wired by `zimr.Project`) | 608 (220 + 388) | **96** | 0 | 96 | 53 | 619 | 2.16 s | ~10 ms* |
| `zimr` | Library-safe (`zig build dead-code`, `--api` + `--entry`) | 977 | **757** | 17 | 740 | 257 | 2,878 | 2.68 s | ~10 ms* |
| `zimr` | API audit (`zig build dead-code-api`, no `--api`) | 977 | **3,180** | 22 | 3,158 | 1,725 | 3,328 | 2.55 s | ~10 ms* |
| `zimr` + `JustHike` | API audit (`dead-code-api -- --used-by ../JustHike/src`) | 1,197 (977 + 220) | **2,966** | 21 | 2,945 | 1,580 | 3,243 | 3.06 s | ~10 ms* |

*\*Warm stamp cache activates once findings reach 0 (verified directly on `template/`: `1,798 ms -> 10 ms`).*

### 8.2 Key Empirical Takeaways

1. **T2 vs T1 settled decisively by data:** Across `zimr` there are `2,878` private test-only declarations in production
   files (and `619` in `JustHike`) — overwhelmingly file-scope `const expect = std.testing.expect;` aliases required by
   `no-qualified-std` plus local `makeTest*` helpers. Flagging `pub` test-only decls by default (T2: `257` in `zimr`,
   `53` in `JustHike`) catches retired subsystems with zero friction, while `--flag-private-test-only` remains available
   for T1 audits.
2. **`--api` protects `zimr` when examples move out:** Without `--api`, `dead-code-api` flags `2,423` additional
   exported library APIs (`zimrnum.zig`: 336, `zimrmath.zig`: 186, `plot3d.zig`: 182, `zimrphysics2d.zig`: 132,
   `ui.zig`: 120, `zimr.zig`: 96) plus 5 files (`build.zig`, `src/asset_pipeline.zig`, `src/net_typed.zig`,
   `src/shader_builtins.zig`, `src/shallow_water.zig`). Passing `--used-by ../JustHike/src` immediately proves `214`
   exported `zimr` APIs and `src/shallow_water.zig` live across the repo boundary (`3,180 -> 2,966`).
3. **Performance measurements & optimizations (20x speedup):**
   - Initially `zig build dead-code` took ~55 s because `zimrlint.zig`'s per-file loop still ran
     `analyzeSourceAllRules` over all 977 files sequentially even when only `--enable=dead-code` was set, and
     `dead_code.zig` called `ast.tokenLocation(0, tok)` twice per declaration (`O(decls * file_bytes)` — `src/ui.zig`
     alone took `2,860 ms`!).
   - Skipping the per-file loop on cross-file-only runs (`tools/zimrlint.zig`), memoizing `resolveImport` &
     `resolveDeclTarget`, and precomputing `File.line_starts` in parallel inside `parseFile` with `O(log N)` binary
     search (`tools/dead_code.zig`) cut `src/ui.zig` from `2,860 ms -> 125 ms` (23x faster) and full 977-file `zimr`
     cold runs from `~55 s -> 11.3 s -> 2.68 s`.

### 8.3 False-Positive Audit Trail (v1 -> Final)

Every false-positive class uncovered on real `JustHike` and `zimr` code was fixed cleanly in the analyzer (and locked
in with unit tests #8, #9, #10 in `tools/dead_code.zig`):

1. **Inline/local structs inside function bodies** (`Eval`, `CaveQuery`, `struct { fn apply(...) }.apply`): not in
   `file.containers`, so `walkExpr` now walks all their children.
2. **`comptime T: type` & `anytype` parameters**: removed `"type"` and `"anytype"` from `isPrimitiveTypeName` so
   generic `S.shaderMain()` triggers wildcard resolution.
3. **External `std` call returns** (`std.enums.values(E)`, `std.meta.stringToEnum(E, s)`, `gpa.create(T)`): unwrap
   first type-argument and map unknown external call returns to `.unknown` (never `.external`).
4. **Vertex shader `_io.zig` `Builtins` section**: added `"Builtins"` to `isShaderIoSection`.
5. **Basename stem collisions with `--reads`** (`JustHike/src/shaders/video_yuv_fs.zig` vs
   `zimr/src/shaders/video_yuv_fs.zig`): gave checked-file stems precedence over `--reads` stems, and registered
   shaders + `_io` + custom shader libraries (`light_points`) via `--module` in `AppContext.addShaderDepWith`.
6. **`kompute` kernels (`installKernel`, `installKernelLean`, `installKernels`, single-entry kernels)**: resolved
   installed kernel string-literal lists (including re-exported `zn_mlp_kernels.zig`), dropping `src/gpu/zn_mlp.zig`
   from `341 -> 0` and `src/gpu/robotgpu_probe.zig` from `41 -> 0` while still catching un-installed dead `pub fn`s.
7. **Test aggregators & dynamic `@hasDecl`/`@field`**: in `--test-root` files (`src/robot_tests.zig`),
   `refAllDecls(@This())` evaluates `pub const X = @import(...)` bindings in test color (`43 -> 0`); dynamic
   `@hasDecl(T, dyn)` / `@field(T, dyn)` marks concrete `T`'s `pub` decls (`src/tests.zig` `robot_family`: `18 -> 0`).
8. **Concrete-only `@typeInfo` reflection**: added Zig 0.18 `.decl_names` alongside `.decls` for concrete containers
   only (removed the global `typeinfo_wildcard` that previously hid all `pub` decls when `tools/stale_pointers.zig`
   inspected generic `List: type`).

### 8.4 Concrete Real Dead Code Found

- **`JustHike` (96 findings, 0 orphans — 16/16 spot-checked hits confirmed genuine dead code):**
  - `src/hiker.zig`: dead `pub fn emitLocalOutlineProxyBoxes` + its 3 dead private helpers (`pdq`, `quatFromZAxis`,
    `isLocalBoxFartherFrom`), dead `pub fn depthInWater`, and 4 test-only `pub` decls (`Hand`, `yUpYawToZUpDir`,
    `closeHand`, `openHand`).
  - `src/just_hike.zig`: dead private `fn isInBag`, plus 3 dead private aliases (`floori` x2, `_u32`).
  - `src/physics.zig` (12), `src/things.zig` (14), `src/voxel.zig` (17), `src/building.zig` (3): retired `pub`
    subsystems (`stepAuthoritative`, `appendSnapshot`, `ensureBubbleForPosition`, `stepAll`, `OnCloth`,
    `loosenStandingBlock`, `weldHeldCube`, `collectChangedSince`, `emitStanding`, `fromId` + private `eql`, etc.).
  - `src/cutscenes.zig:startVideoFromMemory`, `src/flora_overlay.zig:TrunkInstance`, `src/game_ui.zig:ItemSlotEvent`,
    `src/shaders/ocean_waves.zig:WaveGroup`, `src/shaders/fire_shadow.zig:cells_high`,
    `src/shaders/water_surface_shading.zig:skyReflectionColor`, `src/water_surface_kernels.zig:span_m`.
- **`zimr` (757 findings in library-safe `zig build dead-code`):**
  - **17 genuine orphan files:** `examples/hello_world/main.zig` (0-byte leftover), 3 legacy `*_fs_bundle.zig` files,
    4 retired example shaders (`shader_chroma_fs*`, `shader_uniforms_fs*`), 7 research scripts/spikes under
    `src/notes/{scripts,spikes}/`, `src/robotgpu_sizes_window.zig` (manual `-Dhost-test-sizes` profile), and
    `src/wgpu_smoke_test.zig` (retired wasm smoke test).
  - **146 findings in `src/bridge.zig`:** retired `WasmHost` / JS wrapper subsystem left behind after moving to
    `export fn start()`.
  - **356 findings across legacy raylib modules** (`src/runtime.zig`: 143, `src/text2d.zig`: 58, `src/image.zig`: 57,
    `src/shapes2d.zig`: 51, `src/draw3d.zig`: 47) not re-exported by `src/zimr.zig`.
  - **50 dead private ImGui helpers** inside `src/plot3d.zig` (`MouseCursor`, `getStyle`, `pushID`, `isItemHovered`, ...).
  - **Surgical catches `unused-global` could never see:** 3 retired private divergence helpers inside `ir_emit` in
    `src/spv2wgsl.zig` (`blockAlwaysDiverges`, `termDiverges`, `constructAlwaysDiverges`), `tools/import_graph.zig:inDegree`,
    homonym-hidden private aliases `gradient`/`variance` in `src/zimrrl.zig`, and 4 dead private vehicle methods in
    `src/zimrphysics.zig` (`allowSleep` x2, `isSwitchingGear`, `eql`).

