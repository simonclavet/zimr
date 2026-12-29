# test-everything and build-everything: two commands for all of it (PLAN v11, Dec 3: time added; v10 FINAL Nov 22)

Status (Dec 3): **being implemented - S1 to S4 written; v11 adds what v10 left out, how long each tier may take
(section 9), and its stages T1-T4 come before S5.** T1 written Dec 3. FINAL Nov 22 (Simon: "Agreed, all of it"); D5
revised and D8 dropped the same day (section 7); v11 on Simon's word, Dec 3: "Tests are way too long. We really need
to do something" - then "look at it, make the plan better, continue it".

build.zig is being edited while this plan is written (it changed at 12:14 on Nov 22), so the plan names what it
cites - a function, a variable, a step, a comment's words - rather than a line number that moves.

Simon's ask: one command that tests everything there is to test, one that builds everything there is to build, and
ideas for making the setup simpler to understand. `zig build test-everything` may take a long time.

## 1. What exists today (read from build.zig, Nov 22)

build.zig is 10,576 lines and declares about 1,150 top-level steps. Roughly 900 are per-app (`<app>`, `run-<app>`,
`<app>-headless`), about 45 are `test-<stem>` roots, and ~115 are tools, checks, generators and aggregates
(appendix A lists every one). 98 of the `b.step` calls are in `build()` itself, the rest in `buildTools`,
`buildNativeExamples`, `gateEveryTool`, `addHeadlessRunOf`, `addCompileCheck` and `addVorbisReferenceStep` - plus
ten in the consumer `Project` API (`pub const Project`), which is out of scope (section 4h).

### 1a. The aggregates, and what each one actually reaches

| step | what it runs | notes |
|---|---|---|
| `lint` / `lint-check` | linter, every rule; `lint-check` adds the template's layout | two names for nearly one thing |
| `lint-coverage`, `lint-test` | linter's walk coverage; zimrlint/zbuild/doc_folds own tests | both only in `gate` |
| `tripwires` | wgsl corpus, wgpu smoke, editor configs, zm-gpu, zn-rl-gpu, doc-gate, spv binding check, fixture WGSL, pointer-kernel check, doc-folds --check, `tools-test`, `lint-check` | **no unit tests** |
| `test-fast` | every `fast_test_roots` entry (zimrnum, zimrmath, robot family, codecs, ...) | |
| `test` | `src/tests.zig` + mesh test + `test-fast` + fixture WGSL + pointer kernels + **11 tier-A wasm builds** | never gated on style |
| `gate` | lint-check, lint-coverage, lint-test, **test-fast** (not `test`), tripwires, audio-worklet-test, audio-page-test, c2js-diff, platforms-check, external-check, template-check, doc-folds --check, doc-sync, `tools` | "the full per-turn gate" |
| `check` | compile-only twins: every test, every tool, focused examples, robotgpu-wgsl | what ZLS runs on save |
| `tier-a-check` | dag-check, test, smoke, wgpu-smoke, corpus | needs `-Dfocus=tier-a` typed by hand |
| `test-all-examples` | `test` + every example wasm | |
| `all-examples` | every example for `-Dplatform` | |
| `platforms-check` | the launcher for web, Windows, Linux (+ glibc floor), macOS/Android objects | |
| `tools` | compiles every exe under `tools/` that some step builds | |

★ **`gate` does not run `zig build test`** (its `gate_step.dependOn` lines name `test_fast_step`, never `test_step`). So
`src/tests.zig` - the engine and render half - is outside the gate described as "run this before shipping". Nothing
says whether that is deliberate. (The launcher's web page IS in the gate, through `platforms-check`: "The launcher's page: the web's part of `platforms-check`".)
**D2 (Nov 22) closes this: the gate runs all of `test`.**

### 1b. Checks that no aggregate reaches (they run only when typed by name)

Checked for each check step: is its run a dependency of anything else? Corrected Nov 22 - two first listed here
are narrower copies of checks that do run:

| step | needs | covered elsewhere? |
|---|---|---|
| `test-goban`, `test-music-theory`, `test-magic-isomorphic-keyboard` | nothing | no |
| `native-input-test`, `platform-contract-test`, `vk-gen-test` | nothing | no |
| `c2js-canary` | nothing | no (it checks c2js against Zig's comptime fold; `c2js-diff` checks 100 cases against native) |
| `dag-check` | nothing | only by `tier-a-check` |
| `vorbis-reference` | nothing (Zig compiles stb_vorbis) | no |
| `geno-trainer-layout` | nothing (CPU) | no |
| `test-windows`, `win32-abi-check` | nothing (compile-only) | no |
| `shadowmap-sw-verify`, `cel-shading-verify`, `shader-effects-verify`, `hybrid-render-verify` | nothing | no - and each asserts (byte-identical bake; tonal populations; each effect works; sky/floor/blob pixels) |
| `audio-scale-star-check`, `magic-isomorphic-keyboard-check` | a headless run (Vulkan) | no |
| `flagships-check` | every flagship headless (Vulkan) | no |
| `vk-shader-probe`, `vk-host-test` | a Vulkan driver + the validation layer | no |
| `vk-abi-check` | `VULKAN_SDK` or `-Dvulkan-headers` | no |
| `smoke-test` (+ `verify-imports`, which sits inside it) | Node; without `-Dfocus` it runs every example's page (the comment above `smoke_step`), whatever the gate's comment says ("NOT the smokes", stale) | no |
| ~300 `<app>-headless` | Vulkan; `-Dscript`, or a second of frames without one | the same programs run in `gallery-shots`, itself in no aggregate |
| slow tests | `-Dslow-tests` (and `-Dtest-report` for the measurement tests) | no |
| `doc-folds-test` | - | **yes**: a Debug build of the test root `lint-test` runs ReleaseSafe |
| `corpus-diff` | - | **yes, by `test`** (a filtered build of `src/tests.zig`) - but not by `gate` |

★ **The four `*-verify` checks write into the working directory** - `cel_verify.png`, `effects_verify.png`,
`hybrid_verify.png`, `corner_lit.png`, `corner_shadowmap.png`, via `Io.Dir.cwd().writeFile` (e.g.
examples/cel_shading/native_verify.zig:158) - and print `wrote ...` when they pass. Run from the repo root, that is
five untracked files and a passing check that prints. Fixed before they join a tier (section 6, S2).

★ **Both ways of running every example already exist** (found Nov 22, for D4):
- **In Node:** `smoke-test` with no `-Dfocus` boots every example's page and runs 60 frames, on the wasm the web
  build made - `addWgpuSmoke` installs the same `Compile` a second time (its call in `finishWgpuApp`), so no extra compile. Not
  own-frame demos (they run their own loop).
- **On Vulkan:** a headless run is a check - unclean (any validation error or warning, a failed script line, an error
  logged, a leak among them: src/wgpu_app.zig:643) exits 1 (src/wgpu_runner.zig:222). And `gallery-shots` runs
  every example's headless program (the same `Compile` as `<app>-headless`: `headless_exe` in the `gallery-shots` loop) through a script
  that captures its thumbnail - so it is already that check for every example but `net_rtc_smoke`.

★ **tier-A is defined twice, and the two disagree.** `matchesFocus` (`tier_a_names`) lists 11 examples; the smoke's
expansion of `-Dfocus=tier-a` (`expanded`, beside `smoke_cmd`) lists 8 - no `plot_demo`, `damaged_helmet` or `launcher` - under a
comment that says to keep them in sync. (Defined once since Dec 28: the smoke runs the pages `matchesFocus` chose.)

### 1c. Steps that write the tree (never inside either ubercommand)

`lint-fix`, `fmt`, `doc-folds`, `corpus-refresh`, `editor-configs`, `files-md`, `files-html`, `dag-png`,
`urdf-import`, `zimrnum-ref`, `clip-bake`, `vk-gen`, `dist`, `publish` (which also pushes to a remote), the
source rewriters `rename-local`, `rename-pub-fn`, `zm-namedimports`, and the demo runs that write PNGs into the
working directory (`sw-mandelbrot`, `julia-gallery-png`, `native-plot-png`, ...).

## 2. Ways to build the two commands (brainstorm; D1 chose C)

**A. Two build steps, wired by hand** like `gate` today. Simple, but the list rots: `gate` already misses `test`, and
section 1b is what a hand-kept list looks like after two months.

**B. Two build steps, wired by a graph walk** like `gateEveryTool`. Nothing rots, but the walk cannot tell a check
from a generator without being told, and "everything a walk found" is hard to read.

**C. Every step declares its kind where it is made** - a registry, from which the aggregates are built at the end
of `build()`, with configure-time rules that make an unwired step an error. **Chosen (D1, Nov 22).**

**D. zbuild runs several `zig build` invocations**, one per option set. Handles any `-D` value, but there would be
no `zig build test-everything`, the runs share no graph, and its list is a second place to keep in step.

**E. A script.** Rejected: the tree moved its scripts into Zig on purpose.

## 3. The ladder (corrected Nov 22)

v1 made every rung a superset of the one below, `tripwires` inside `test`. **That breaks a standing rule: tests are
never gated on style** (Simon, Sep 25 and Oct 18: "Tests and smoke tests neither check nor touch style"), and
`tripwires` holds `lint-check`. So the ladder is two branches that join at `gate`:

    lint-check ──► tripwires ──┐
                               ├──► gate ──► test-everything
    test-fast ───► test ───────┘                  ▲
                                         build-everything      (inside test-everything, D7)

    lint-check        seconds   style: every lint rule, the layout
    tripwires         ~1 min    + cheap invariants (corpus, probes, docs, configs, tools-test) + dag-check
    test              minutes   every quick test (never style): src/tests.zig, every fast root, tier-A wasm,
                                + goban, music theory, keyboard, native input, platform contract, vk-gen tests
    gate              minutes   tripwires + all of test (D2) + consumer builds, platforms-check, c2js-diff,
                                audio tests, doc-sync, tools, + c2js-canary, vorbis-reference,
                                geno-trainer-layout, win32-abi-check
    test-everything   long      gate + slow tests standing in for the quick ones, every example in Node and on
                                Vulkan (D4), flagships, sound checks, test-windows, the four *-verify,
                                vk-abi-check, vk-host-test, vk-shader-probe (the GPU ones behind the probe, D3)
                                - and everything build-everything makes (D7)

Principle for placing: **an existing check keeps the tier it has today**; only the orphans of section 1b are placed,
by cost and by what they need. `build-everything` holds `lint-check`, so it requires a clean tree like every
artifact does (the "ARTIFACTS REQUIRE A CLEAN TREE" rule in build.zig).

**What D2 costs.** The gate now compiles `src/tests.zig` and builds the 11 tier-A examples (the launcher's page it
already built). In the sandbox, where `test` measured ~8 GB of cache cold and outlasted a turn, the gate falls under
the rule `test` is under there: run detached (claude.md, "NEVER the full `zig build test` inside a turn"). The gate's
own description (the `gate_step`'s) and claude.md's "Run `zig build test-fast` before calling something done; it is
the step the gate runs" change with it.

**What `test-everything` runs, and what it leaves out by definition.** Every assertion, at its largest size: the slow
tests, and vk-host-test's long checks (`-Dlong-checks`) - proposed, for the final review: today they print their
timings pass or not (tools/vk_host_test.zig:7485, 9152), so they first need the report gate the robot tests use
(`src/test_report.zig`). Not the parked tests (`-Dparked-tests`: set aside on purpose, to revisit), and not the
measurements (`-Dtest-report`: tests that assert nothing).

**Every example, on both hosts (D4, decided Nov 22).** Each example runs once in Node and once on Vulkan:
- **Node:** the unfocused `smoke-test` - a Run for every example's page (until Dec 28 one Run over them all), 60 frames
  each, on the web builds' wasm (no compile of its own). Not own-frame demos, which run their own loop.
- **Vulkan:** each example's gallery-shot Run is registered as an `everything` check, behind the probe (D3). It is
  the same program `<app>-headless` runs, and an unclean run exits 1 - so the shot is the check, and each example runs
  headless once. The `gallery-shots` step stays a `build` (its thumbnails, for `build-everything`) over the same Runs.
  `test-everything` takes every example's shot whatever `-Dshots` says; `-Dshots` narrows only `gallery-shots`.
  `<app>-headless` becomes a `part`: one example, with its own script.
- **`-Dfocus` given to `test-everything`** narrows its examples, as it narrows every build's; the run says so, as
  `-Dskip` does: `left out: every example but x (-Dfocus=x)`.
- The smoke was one Node process over every page, 583 s for 336 of them on Simon's laptop: split by page on Dec 28. The
  shots are ~300 runs (on lavapipe, CPU-drawn, in the sandbox): unmeasured.

`build-everything`: every app for `-Dplatform` - what `all-examples` builds: the web's pages, the Windows or Linux
programs, or the APKs (D5, revised) - every tool, every doc page (`readme`,
`doc-pages`, `cheatsheet`, `docs`), `kernels-wgsl`, `robotgpu-wgsl`, `example-sources`, `gallery-shots` (Vulkan),
the trainers, `vk-hello-windows`, `vk-host-test-windows`, `zbuild`, `measure`, `st-bench`. Into zig-out only.

**What each platform's builds are today (for D5).**
- **Windows:** every example, always ("Every example for Windows, and the gallery") - Zig cross-compiles them from any machine.
- **Linux:** every example only under `-Dplatform=linux` ("Linux: every example and the gallery"); the launcher always, for
  `platforms-check`, with its glibc floor checked. Zig alone builds them.
- **Android:** an APK per example only under `-Dplatform=android` (`android_builds.put` in the web apps' loop). Its page is the web build's own
  wasm (`bridgePage` over `finishWgpuApp`'s `Compile`), so per example what is new is the packaging - app id, label,
  icon - by tools/android_apk.zig, which finds the SDK (`ANDROID_HOME`, `ANDROID_SDK_ROOT`, Android Studio's place)
  and a JDK (`JDK_HOME`, `JAVA_HOME`, Android Studio's `jbr`, the PATH) when it runs, and fails naming what to set
  (tools/android_apk.zig:230-247). Each APK carries its page: 7-11 MB in Debug, 2-5 MB in release (claude.md's
  measurements of the pages). **One app sets its own Android id, label and icon - `go_puzzles_hero`
  (its `android_app_id`)**; every other APK's are derived from its name and title (`defaultAndroidAppId`), so ~300 APKs
  take two packaging paths between them: the launcher's (the derived one) and the hero's.
- **macOS, iOS:** no builds yet - `platforms-check` compiles the launcher's objects for macOS.
- For `build-everything` to hold the Linux or Android builds whatever `-Dplatform` says, their steps have to exist in
  every configure, which adds ~600 steps to each `zig build`'s configure (its cost unmeasured).

**DECIDED (D5, Nov 22): web, Windows and Linux for every example, and the two APKs - REVISED the same day, 15:30**
(Simon: "Builds only", after "Test/build everything should only test the specified platform"): **`build-everything`
builds every example for `-Dplatform`**, as `all-examples` does - the web's pages, each Windows or Linux program and
the native gallery, or every APK - and the tests stay as D4 and D8 say: they run on what the machine has (Node, its
Vulkan device) whatever `-Dplatform` says. So no platform's builds join every configure: Linux's examples stay under
`-Dplatform=linux`, and the two APKs and their `android-sdk` probe are gone (`-Dplatform=android` builds every APK,
and tools/android_apk.zig names what is missing). What it gives up: an example outside the launcher's 35 flagships
that breaks only on another platform is seen when that platform is built - `platforms-check`, in the gate, compiles
the launcher for the web, Windows, Linux, macOS and Android every time.

**What D7 adds to `test-everything` (DECIDED Nov 22: all of `build-everything`).** Without it, `test-everything`
would already build every example's page (the smoke's), every
example's headless program (the shots'), the launcher for every platform (`platforms-check`) and every tool
(`tools`). `build-everything` adds:
- every example's **build for `-Dplatform`** (D5, revised): natively ~300 programs, each a compile of its own - the
  windowed host rather than the headless one (`headless_app_ctx` is a copy of `windows_app_ctx` with its own engine
  module) - each Windows one passing the no-WGSL check before it installs (`installWindowsApp`); for the web only the
  pages' installs, their wasm being the smoke's; under `-Dplatform=android` every APK;
- the **doc pages** (`readme`, `doc-pages`, `cheatsheet`, `docs`), `example-sources`, `kernels-wgsl`,
  `robotgpu-wgsl`, the trainers, `vk-hello-windows`, `vk-host-test-windows`, `zbuild`, `measure`, `st-bench`.
So about 300 native compiles (none for the web) and the doc generation - and the checks that run only on a built
output (no WGSL in a Windows program; for each page, its imports - though the web builds already carry that one).

### 3a. One configure, several option values

The build runner configures once, so one invocation cannot use two values of one `-D` option. The three that matter:

- `-Dslow-tests`: a slow binary runs the quick tests too, so `test-everything` builds each test root once, with
  `slow_tests = true`, **in place of** its quick build - never both (section 4e).
- `-Dfocus`: not a problem after all - `smoke-test` without it already runs every page; `-Dfocus` only narrows (D4).
- `-Dmode` (D8). build.zig's own table, above `wasm_optimize`:

                wasm (web)     native (Windows, Linux, headless)   zimr asserts + profiler
      debug     Debug          Debug                               on
      release   ReleaseSmall   ReleaseSafe                         on
      ship      ReleaseSmall   ReleaseFast                         off

  `release` is what `zig build publish` puts on Pages, `ship` "the lean build users get", and the smoke "runs at
  whatever mode the rest of the build is at; in practice that's always debug" (the comments beside the table).
  **The modes differ most on the wasm.** A release page has none of Zig's own safety checks - overflow, bounds,
  `unreachable`; only zimr's asserts survive - and is compiled for size; the UiHost hang was ReleaseSmall's alone
  (claude.md). Natively, release is ReleaseSafe and keeps Zig's safety. Two modes in one run need their own install
  directories: today both would install to zig-out/web/<name>/ and zig-out/wgpu-smoke/web/.

  **DECIDED (D8, Nov 22): every page is smoked twice, as Debug and as release wasm; everything else is built in the
  mode given - DROPPED the same day** (Simon: "Drop it", to finish sooner): every page is smoked once, in the
  `-Dmode` given, and `zig build test-everything -Dmode=release` smokes the release wasm. What was planned: the
  smoke whose mode matches `-Dmode` runs on the web builds' own wasm. The other compiles every
  example's wasm a second time in its own mode - Debug, or ReleaseSmall with zimr's asserts on, as `release` builds
  it - installed only for that smoke, into a directory of its own (zig-out/wgpu-smoke-debug/web/ or
  zig-out/wgpu-smoke-release/web/, its bridge pages beside it), so nothing lands on zig-out/web/. Under `-Dmode=ship`
  neither matches and both are compiled; `ship` itself stays a `-Dmode=ship` run.
- `-Dplatform`: `build-everything` builds every example for the platform it names (D5, revised Nov 22) - by default
  the machine's own, so on Windows every Windows program - and `test-everything`'s tests run on what the machine has,
  whatever it names.

### 3b. Cost

Not measured, and cannot be from here (no compiling in these sessions). The first `test-everything` run is the
measurement, recorded in the journal. Known pieces: the slow robot binary ~240 s in one process before sharding,
c2js-diff ~100 s, `test` from cold ~8 GB of cache on the 1-core sandbox, a full cold rebuild ~17 min there.

## 4. The registry (D1)

### 4a. Every top-level step has a kind

| kind | means | in `test-everything` | in `build-everything` |
|---|---|---|---|
| `check` (tier, need) | asserts something | yes, at its tier | no |
| `part` | a narrower way into checks the ladder runs: one test root, one example's smoke | (already, through its parent) | no |
| `build` (need) | an output in zig-out | yes (D7) | yes |
| `app` | one app for `-Dplatform`, failing for a platform the app lacks (S2d) | no (`all-examples` builds it) | no (`all-examples` builds it) |
| `writes` | rewrites tracked files | **never** | **never** |
| `runs` | runs something for a person: an app, a server, a bench, a tool taking arguments | never | never |

### 4b. Sketch (illustrative, not compiled)

```zig
/// Where a check sits on the ladder (src/notes/test_build_everything_plan.md, section 3).
const CheckTier = enum { style, invariants, quick_tests, gate, everything };

/// What a step needs from the machine beyond Zig: required, proven by a probe, left out only by `-Dskip` (4f).
const Need = enum { nothing, vulkan_device, vulkan_headers };

const StepKind = union(enum) {
    check: struct { tier: CheckTier, need: Need = .nothing },
    part,
    build: Need,
    writes,
    runs,
};

/// Every top-level step's kind, and the aggregates made from them. Owned by `build()` and passed to the helpers
/// that make steps - a module global is out (the `module-var` lint rule).
const StepRegistry = struct {
    b: *std.Build,
    kinds: std.StringArrayHashMapUnmanaged(StepKind) = .empty,
    /// Checks with no top-level step of their own (a bare Run: the binding check, the editor-config check...).
    unnamed_checks: std.EnumArray(CheckTier, std.ArrayList(*Step)),

    /// `b.step` and the step's kind in one call: the one way build.zig makes a top-level step.
    fn step(registry: *StepRegistry, name: []const u8, description: []const u8, kind: StepKind) *Step;
    /// A check that is not a top-level step, at `tier`.
    fn addCheck(registry: *StepRegistry, tier: CheckTier, check: *Step) void;
    /// Last in `build()`: the tier steps and the two ubercommands from the kinds, then the rules of 4d.
    fn finish(registry: *StepRegistry) void;
};
```

A call site:

```zig
const dag_check_step: *Step = steps.step("dag-check", "Verify src/*.zig import graph is a DAG", .{
    .check = .{ .tier = .invariants },
});
```

### 4c. The map: `zig build help-checks`

Printed from the registry: every step, its kind, its tier, what it needs, its description - the ladder as data,
which cannot drift because it is the registry. (This Zig has no step type that prints and succeeds - its step types
are `std/Build/Step/*.zig`: Run, Fail, WriteFile, ... - so it is a Run of `tools/build_note.zig` over a generated
file, the tool `-Dskip`'s note uses too, 4f.)

### 4d. What `finish` enforces at configure time

1. **Every top-level step has a kind** (Zig's own `install` and `uninstall` aside). A step made with a bare `b.step`
   fails configure, naming the step and `StepRegistry.step`. This is what ends section 1b for good.
2. **A `part` is inside `test-everything`**: everything it depends on is in `test-everything`'s graph. A part that
   is a filtered or compile-only copy - `corpus-diff`, `check` - cannot pass that, and says what it copies in a
   sentence that `help-checks` prints.
3. **Neither ubercommand reaches a `writes` or `runs` step.** A generator cannot slip in through a dependency.
4. **Tier steps are made by `finish`, never by hand**: `lint-check`, `tripwires`, `test`, `gate` keep their names
   and gain `test-everything` and `build-everything`.

### 4e. How a tier step is made

Each tier step depends on its own members and on every member of the tiers under it - individually, not through
the lower tier's step. That is what lets `test-everything` put a test root's slow build in place of its quick
build: the quick run is simply not among its members. The tier steps of the old names keep exactly today's members
(section 3's principle), so S1 changes no behaviour.

### 4f. A machine that lacks something: a need (D3)

Four facts decide what can be done (read in dev.753's build runner and the tree, Nov 22):

1. **A check cannot skip itself.** The runner marks a step skipped only for a foreign binary: `error.MakeSkipped`
   comes only from `skip_foreign_checks` and the foreign-executor paths (lib/compiler/Maker/Step/Run.zig).
2. **A skipped test leaves no trace on a green run.** A test can return `error.SkipZigTest`, but the default summary
   is `failures` (lib/compiler/Maker.zig:874), printed only when something failed - and a test binary that prints on
   a pass reads as red (claude.md, "A PASSING TEST BINARY MUST PRINT NOTHING").
3. **The graph is fixed when the build configures.** A check is in the graph or it is not; once the build runs, the
   only thing that stops it is a dependency failing - and then it does not run, and counts as pending, not as failed
   (Maker.zig:2925).
4. **A device probe exists already.** `vk_shader_probe` given no shaders opens the Vulkan loader, the validation
   layer and a device, and exits 0; without the layer it exits 2 and names what to install
   (tools/vk_shader_probe.zig:341-347).

**DECIDED (D3, Nov 22): a need is required, proven by one probe, and left out only when `-Dskip` names it.**

- **The probe.** `vk_shader_probe` in a `--device` mode: it opens the loader, the validation layer and a device with
  the host's features (its `Probe.open`), closes them, and prints nothing when it succeeds. When it cannot, it exits
  2 with what is missing (`NoVulkanLoader`, `NoValidationLayer`, `NoDevice`, `NoQueueFamily`) and the fix: "install
  the Vulkan SDK (Windows), or mesa-vulkan-drivers and vulkan-validationlayers (Linux) - or pass
  `-Dskip=vulkan-device`". The registry owns the one probe run, and every GPU check's own Run depends on it - the
  Run, not its top-level step, so the check really waits. Without a device the probe is the run's single failure and
  the checks behind it do not run (counted as pending, not as failed).
- **`-Dskip=<need>[,<need>]`** (`vulkan-device`, `vulkan-headers`) shapes the ubercommands only: their
  checks and builds with that need are left out, and a note step prints what was left out - `left out: 312 checks
  that need a Vulkan device (-Dskip=vulkan-device): vk-host-test, flagships-check, ...`. A step named directly
  (`zig build vk-host-test`) still runs, and still meets the probe. The note is a Run of `tools/build_note.zig`, a
  tool of a few lines that prints its arguments or a file (there is no step type that prints and succeeds) -
  `help-checks` (4c) prints through it too.
- **`vulkan-headers`**: vk-abi-check already fails alone, with one message, without the headers (its `b.addFail` in build.zig);
  the message gains the `-Dskip` hint.
- **`android-sdk`**: gone with D5's two APKs (revised Nov 22). `-Dplatform=android` is the opt-in, and
  tools/android_apk.zig already names what is missing when it packs (tools/android_apk.zig:230-247).

Not chosen: detecting the validation layer when the build configures (it would copy the loader's search - `VULKAN_SDK`,
`VK_LAYER_PATH`, `VK_ADD_LAYER_PATH`, the `explicit_layer.d` directories - and could be wrong both ways), and GPU checks
only under an opt-in `-Dgpu` (a flag to remember).

The GPU checks: `vk-host-test`, `vk-shader-probe`, `flagships-check`, `audio-scale-star-check`,
`magic-isomorphic-keyboard-check`, every example's gallery shot (D4), and each `<app>-headless` run by name.

### 4g. zbuild

`zbuild` stops at the first finding by default, which would end an hour-long run at its first lint finding. So it
runs `gate`, `test-everything` and `build-everything` as `--complete` without being asked - a three-name list in
tools/zbuild.zig - and ends with what failed, each with its time, and repeats the `left out:` lines of `-Dskip`.

### 4h. Out of scope

The consumer `Project` API (`pub const Project`) makes its own `test`/`check`/`lint`/`lint-fix` steps for template/ and
users' projects. The registry is zimr's own build; a Project's `test-everything` is a later question.

## 5. Making the setup simpler to understand (D6, decided Nov 22: items 1-7, in this order)

Already in the plan through D1: **the registry** ("is X in the gate?" is answered by one line next to X), **no
orphan checks** (rule 1 of 4d), **the generated map** (`help-checks`, 4c), and the build commands in readme.html and
claude.md's "HOW TO RUN TESTS" rewritten around the ladder (S6). The stale text found on the way is corrected
whatever D6 says: the gate's "NOT the smokes" comment, claude.md's advice to run `tier-a-check` (its section on
cross-cutting work), and the `focus` option's description of tier-A.

**Proposed as S7, in this order - cheapest and surest first:**

1. **tier-A defined once.** `tier_a_names` and the smoke's `expanded` list already differ (11 and 8, section 1b):
   one list, which both read.
2. **One run per duplicate.** `doc-folds-test` (Debug) and `lint-test` (ReleaseSafe) compile the same test root;
   `doc-sync` and the gate each make their own doc_sync Run. One each. (`doc-sync`'s half done Nov 22, early.)
3. **Retire `tier-a-check` and `test-all-examples`.** Every member of each is on the ladder now (`dag-check` in
   `tripwires`, the smokes in `test-everything`), and `test-all-examples` is `zig build test all-examples`.
4. **`lint` and `lint-check` as one step, named `lint`**: every rule and the template's layout. The artifacts'
   clean-tree rule depends on it as it depends on `lint-check` today.
5. **Retire the probes of finished migrations**, unless Simon still uses them: `bridge-hello` (a bridge page with no
   module, zig-out/bridge-hello/), `bridge-slice`, `bridge-classic-probe` (ZIG_BRIDGE phases 1-3a), and
   `standalone` (the 2D wgpu demo as one page). Nothing runs them; no editor config names them.
6. **`<app>-headless` as `-Dplatform=headless`.** `zig build run-<app> -Dplatform=headless` runs what
   `<app>-headless` runs (the house rule: a target is a platform value, never new steps), and `zig build --help`
   loses ~300 of its ~1,150 lines. (Corrected Nov 22: v1-v7 said "about 250 lines would remain" - that needed the
   ~600 `<app>` and `run-<app>` lines gone too, which nothing proposes.)
7. **One table for test roots**: `fast_test_roots`, `tests_run_elsewhere`, the `test-<stem>` steps and the
   example-local tests (goban, music theory, keyboard), so a new root is one row.

**Not proposed now:**
- **Renaming `check`** - it is the name ZLS's build-on-save convention looks for; the map says what it does.
- **Renaming `smoke`/`smoke-test` and `corpus`/`corpus-diff`/`corpus-refresh`** - the map shows which check and
  which write; a rename costs every document and habit that names them.
- **Splitting build.zig by concern** (`build/tests.zig`, `build/gates.zig`, `build/apps.zig`, ...) - the biggest
  change of all, and build.zig is being edited beside this plan: its own plan, at a quiet moment, after this one.

## 6. Stages (each ends green, each check seen to fail first)

v11 (Dec 3): the time stages T1-T4 (section 9d) come between S4 and S5.

- **S1 - the registry, behaviour unchanged**, in four sub-steps that each end buildable (a turn's shown code stays
  near 150 lines):
  - S1a: the types (`CheckTier`, `Need`, `StepKind`) and `StepRegistry` (`step`, `declare`, `tierStep`); the four
    tier steps made through `tierStep`.
  - S1b: the 55 steps of `build()` that are not checks, made with the registry's maker of their kind.
  - S1c: the 38 checks of `build()`, each with its tier (and `gallery-shots`, a build that needs a Vulkan device).
  - S1d: the steps the helpers make; the helpers are handed the registry.
  - S1e: `finish` - rules 1, 3 and 4 of 4d.
  - S1f: `help-checks`, printed by `tools/build_note.zig`.
  Moved to S2 (found Nov 22, starting S1): through S1 the tier steps' members stay wired by hand, and rule 2 waits
  for `test-everything`. Today's `gate` holds `test-fast` but not `test`, which no arithmetic of tiers can express
  before D2's change - so composing the tiers in `finish` belongs with D2, in S2.
  Seen to fail: a step made with a bare `b.step` fails every build, naming the step; a tier step that reaches a
  `writes` step fails, naming both. Seen to hold: `help-checks` lists each tier step with exactly the members of
  section 1a, and section 1b's checks as reached by no tier.
- **S2 - the orphans placed, the ubercommands born**, in four sub-steps:
  - S2a: `finish` composes the tiers (`composeTiers`, the ladder in `CheckTier.holds`): each tier's step holds the
    tiers under it and every check of its tier it does not run already - section 1b's checks join their tiers, and
    `gate` holds `test` (D2), its description and claude.md saying so.
  - S2b: the four `*-verify` checks write under zig-out and print nothing when they pass.
  - S2c: `test-everything` - `gate` and the `everything` checks that need nothing (the GPU ones wait for S5) - and
    rule 2, reported in `help-checks` until its list is empty, then enforced.
  - S2d: `build-everything` - every example for `-Dplatform` (`all-examples`, D5 revised) beside every build that is
    no platform's, and every tool - and `test-everything` holding it (D7). (Before D5's revision: every platform's
    builds of every example, Linux's added to every configure and the configure timed.)
- **S3 - slow tests** standing in for the quick ones inside `test-everything` (4e), in two sub-steps:
  - S3a: one fast root's binary and one of its runs made by two functions, `addFastTestCompile` (against the
    options it is given) and `addFastTestRun` - behaviour unchanged, so that a root can be built twice.
  - S3b: the slow twins. Unless `-Dslow-tests` turned them on already, every root `test-fast` runs is built a
    second time against `build_opts` with `slow_tests` on, each of its runs registered as standing in for the
    quick one (`standIn`); `composeTiers` holds `gate` in `test-everything` through its members wherever they lead
    to a run something stands in for (4e), and `isRunBy` counts a stood-in step as run, so `test-fast` and the
    `test-<stem>` parts stay inside. The fast tier only: `src/tests.zig` and `test`'s other roots read no
    `slow_tests` - all 113 gates are in files `src/robot_tests.zig` imports (Nov 22).
- **S4 - every example on both hosts (D4):** the unfocused `smoke-test` and every example's gallery shot registered
  as `everything` checks (`headless-test`); `<app>-headless` a `part`; the `-Dfocus` note (with S5's `-Dskip` note).
  (D8's second smoke, every example's wasm compiled again in the other mode, was dropped.) Seen to fail: a leak or
  a validation warning planted in an example outside tier-A fails `test-everything` at that example's shot.
- **S5 - the needs (D3):** `vk_shader_probe --device`, every GPU check's run behind it, `-Dskip=` and its note
  (`tools/build_note.zig`), the GPU checks joining `test-everything`, and vk-host-test's long checks quiet on a
  pass (the two APKs and `android_apk --check` went with D5's revision). Seen to fail: with the validation layer
  hidden from the loader (its `VK_LOADER_LAYERS_DISABLE` setting, or a machine without the layer), the probe is the
  one failure and no GPU check runs; with `-Dskip=vulkan-device` the run is green and its note lists them.
- **S6 - zbuild** runs the ubercommands complete (4g); readme.html and claude.md rewritten around the ladder; the
  stale text of section 5 corrected.
- **S7 - the simplifications D6 takes**, in section 5's order, each its own green step.
- Then **the first full run**, timed per tier, recorded below.

## 7. Decisions

- **D1 - mechanism: DECIDED Nov 22, the tier registry (option C).**
- **D2 - the gate's test side: DECIDED Nov 22, all of `test`** (src/tests.zig, every fast root, the 11 tier-A
  wasm builds). `test-fast` becomes a narrower way in.
- **D3 - a machine without a Vulkan device: DECIDED Nov 22, required behind one probe** (`vk_shader_probe
  --device`); `-Dskip=vulkan-device` leaves the GPU checks out of the ubercommands, and the run says what it left out
  (4f).
- **D4 - the examples `test-everything` runs: DECIDED Nov 22, every example, each host once** - the unfocused
  smoke in Node, and on Vulkan each example's gallery shot (section 3).
- **D5 - the platforms `build-everything` builds: REVISED Nov 22, 15:30, every example for `-Dplatform`** (Simon:
  "Builds only") - what `all-examples` builds, beside every build that is no platform's; the tests stay as D4 and D8
  say. First decided the same day as web, Windows and Linux for every example and two APKs (the launcher's and
  go-puzzles-hero's) behind an `android-sdk` probe; withdrawn because it built on every platform by default and added
  Linux's ~300 steps to every configure (section 3).
- **D6 - the simplifications: DECIDED Nov 22, all seven of section 5, in its order, as S7**; the three "not proposed
  now" stay out.
- **D7 - `test-everything` and `build-everything`: DECIDED Nov 22, `test-everything` makes everything
  `build-everything` makes** - one command is the whole answer (section 3).
- **D8 - the examples' mode: DROPPED Nov 22 (Simon: "Drop it"), every page smoked once, in the `-Dmode` given.**
  First decided the same day as every page smoked twice, as Debug and as release wasm: a second web module graph,
  every example's wasm compiled twice per run - the biggest piece left, given up to finish sooner (section 3a).
- **D9 - the robot union: OPEN (v11), decided by T3's two timings** - one binary as today, or every member its own
  root (section 9d).
- **D10 - the budgets: PROPOSED (v11), section 9c** - a quick test 1 s, a shard 30 s, `test-fast` after a one-file
  change 2 minutes, the gate 5 minutes from a warm cache; read from `test-times`, never enforced by failing.
- **D11 - the quick tier's build: DECIDED Dec 6 (Simon: "Own backend"), Debug on Zig's own backend where it is
  verified** - x86-64 Windows, since `robotgpu.wholeArena`; LLVM for Debug elsewhere (`fastTestsLlvm`). A build
  of the slow tests - `-Dslow-tests`, `test-everything`'s slow twins - stays ReleaseSafe through LLVM, the quick
  tests' second opinion. Measured (journal, Dec 6, 18:20 to 19:57), robot_tests: ReleaseSafe through LLVM
  compiled 310-680 s, then 19 s a shard; Debug through LLVM 63 s, then 195 s; Debug on the own backend 10 s,
  then 266 s, its tests a quarter slower than LLVM Debug's. Debug wants T2b's trims. EXTENDED Dec 8 (Simon: "Yes,
  try it") to the engine's binary: 11 s to compile where ReleaseSafe took 233 s; it has no slow twin, so no
  ReleaseSafe compile of its tests is left by default.

## 8. Final review (Nov 22) - AGREED by Simon, Nov 22: "Agreed, all of it"

**The decisions:**
1. **D1** - the tier registry: every top-level step declares its kind where it is made, and the aggregates are built
   from the kinds.
2. **D2** - the gate runs all of `test`.
3. **D3** - a Vulkan device is required, behind one probe (`vk_shader_probe --device`); `-Dskip=vulkan-device`
   leaves the GPU checks out, and the run says what it left out.
4. **D4** - every example runs once in Node (the unfocused smoke) and once on Vulkan (its gallery shot).
5. **D5** - `build-everything`: web, Windows and Linux for every example, and two APKs (the launcher's and
   go-puzzles-hero's), behind the `android-sdk` probe. Revised the same day: every example for `-Dplatform` (7).
6. **D6** - the seven simplifications of section 5, in its order, as S7.
7. **D7** - `test-everything` makes everything `build-everything` makes.
8. **D8** - every page smoked as Debug and as release wasm; everything else in the `-Dmode` given. Dropped the same
   day: every page smoked once, in the `-Dmode` given (7).

**The plan's own proposals, agreed together with them:**
- a. The five kinds (check, part, build, writes, runs) and the four rules `finish` enforces when the build configures
  (4d): a step made without a kind is a configure error, and neither ubercommand reaches a step that writes the tree.
- b. The ladder: two branches meeting at `gate`, since tests are never gated on style; every existing check keeps its
  tier; the orphans placed as appendix A says - `dag-check` in `tripwires`; the goban, music theory, keyboard, native
  input, platform contract and vk-gen tests in `test`; `c2js-canary`, `vorbis-reference`, `geno-trainer-layout` and
  `win32-abi-check` in `gate`; the rest in `test-everything`.
- c. `test-everything` runs every assertion at its largest size - the slow tests, and vk-host-test's long checks once
  their timings print only under `-Dtest-report`, through the report gate the robot tests use - and leaves out the
  parked tests and the measurements.
- d. The four `*-verify` checks write under zig-out and print nothing when they pass.
- e. `-Dskip` and `-Dfocus` print what they left out, through `tools/build_note.zig`, which also prints
  `help-checks`.
- f. zbuild runs `gate`, `test-everything` and `build-everything` to completion by default.
- g. Linux's per-example builds and the two APKs exist in every configure, the configure's time measured before and
  after (S2). Withdrawn with D5's revision.
- h. The consumer `Project` API stays out of scope.
- i. Stages S1-S7 in order, each ending green with its checks seen to fail first; then the first full run, timed per
  tier and recorded.

Simon agreed to all of the above on Nov 22, so this plan is **FINAL**. That is still not permission to implement: S1
starts only when he says so. Before S1, check that no other session is editing build.zig - it changed under this
plan at 12:14 on Nov 22 - since every stage edits it.

## 9. Time: each tier with a budget (v11, Dec 3)

v10 says what each tier holds and what it needs; it says nothing of how long a tier may take, and leaves timing to
"the first full run", last. But the time is what hurts: a tier nobody can afford to run is a tier that does not run.
So v11 makes time a placement rule beside need - **a check sits in the cheapest tier its cost allows** - measures it
first, and puts the time stages (T1-T4) before S5.

### 9a. What is measured (Dec 2-3, and the tree's own comments)

In the sandbox (2 cores, 8 GB), Dec 2: the gate from a warm cache, about 15 minutes, most of it outside the robot
code (audio, web, codecs, platforms); `robot_tests`' ReleaseSafe compile killed by the memory limit at `-j2` and at
`-j1`; Zig's own x86-64 backend crashing on it ("*[262144]f32 [@fromBackingInt(257104)]: 8 != 4", then SEGV); in
LLVM Debug, 8 minutes to compile and its first of two shards still running 100 s later; `robot_lab` alone in LLVM
Debug, 1.5 minutes compile and run (406 tests); `character_flow` on Zig's own backend, 7 s; a filtered kit root,
32 s; the Vulkan host test 2 minutes to build, 20-50 s a check on lavapipe; the night's trainer 3 minutes
(ReleaseSafe), 25 s as its Debug twin.

From build.zig's and the runner's comments: the robot family is one binary of ~760 tests (`src/robot_tests.zig`);
`robot_mpc` alone 117 s (finite-difference sweeps); `src/tests.zig` 235 s ReleaseSafe and past 285 s in Debug;
`c2js-diff` ~100 s; `test` cold ~8 GB of cache. Zig's own backend miscompiled the latent kit's tests (Nov 17), so the
kit roots need LLVM even in Debug (`-Dtest-llvm`).

On Simon's machine nothing is measured per tier yet: T1 is that measurement.

### 9b. Where the time goes

1. **One binary for the robot family.** A change to any robot file recompiles the whole union's closure through LLVM,
   whose code generation is one thread, and reruns all ~760 tests (sharded). In the sandbox it cannot compile at all.
   The union was made to compile shared closures once (`robotTestsMembers`); the price is that nothing is incremental.
2. **LLVM for every fast root.** ReleaseSafe is LLVM: minutes a root, where Zig's own backend takes seconds - but that
   backend crashes or miscompiles on the two biggest roots, so it cannot simply be switched on.
3. **Tests sized for confidence, not for their tier**: whole takes, whole fleets, long sweeps - a quick test that is
   minutes long belongs to the slow tier, or wants smaller data.
4. **The GPU checks on lavapipe**: slow in the sandbox only.
5. **A gate that holds the whole engine.** Cached results make a robot change cheap to gate on a warm machine; a cold
   or a broad change rebuilds every root.
6. **The engine's binary in one process.** `src/tests.zig` ran on std's runner, every test one after another (235 s
   ReleaseSafe), while the robot family's binary has been spread over the cores since October. Fixed by T2a.

### 9c. The budgets (proposed, on Simon's machine)

| what | budget | over it |
|---|---|---|
| a quick test (`test`, `test-fast`) | 1 s | made smaller, or behind `slow_tests` (its slow twin runs it in `test-everything`) |
| one fast root's run, a shard | 30 s | more shards, or its slow tests moved |
| `test-fast` after a one-file change, compile included | 2 min | the union split (T3), the root narrowed |
| `gate` from a warm cache | 5 min | Simon's rule for any run (claude.md) |
| `test-everything` | none | the long run, overnight if need be |

In the sandbox the turn's own loop: only the roots a change reaches, each under ~2 minutes; the gate on Simon's
machine every 5-10 turns, not here (T4).

**Never enforced by failing.** A time differs from machine to machine and run to run; a test that fails for being
slow on a busy machine is a flaky test. The runner measures every test anyway; the budget is read from the table T1
prints, and a test over it is a line of T2's work, not a red run.

### 9d. Stages T1-T4 (before S5)

- **T1 - `zig build test-times`** (written Dec 3). Every fast root's run writes its tests' times (`--timing-out=`, a
  file the build caches with the run); a `runs` step gathers them (`tools/test_times.zig`) into one table: each root
  with its tests, its shards and its longest shard, and the slowest tests of the tier against the quick budget.
  Cached runs keep their last times, so after a `test-fast` it costs the gathering alone. Simon's first run of it is
  section 9a's missing column.
- **T2 - the slow binaries spread, then the tests over budget.**
  - T2a (written Dec 3): the engine's binary on zimr's runner, as the robot family's is - `-Dtest-shards` processes
    (one a core by default), `-Dtest-filter` chosen at run time instead of a compile filter, every process's times in
    `test-times`. The tests are the same; only who runs them changed. Its risk: a test that leans on another's
    leftover state in the same process now finds it in another process - none known, and `-Dtest-filter` would have
    broken such a test already. Seen to hold on Simon's machine: `zig build test`, then `zig build test-times`.
  - T2b: the tests over budget, slowest first: each made smaller (shorter takes, smaller fleets, fewer sweeps) or put
    behind `slow_tests`; each its own small change, its time before and after in the journal.
- **T3 - the robot union, decided by measurement (D9).** Today one binary; the alternative, every member its own root
  (each has its `test-<stem>` step already): compiles in parallel across the cores, a change recompiling only the roots
  it reaches - against more compile work in all, the shared closure compiled once per root. An option
  (`-Drobot-union=false`) builds the members as `test-fast`'s roots, so both are timed on Simon's machine - `test-fast`
  cold, and after touching `robot_lab.zig` - before choosing. It also decides whether the sandbox can run the family at
  all.
- **T4 - the turn's loop, written down**: what to run for a change (the Debug trainer, `-Dfast-root` with
  `-Dtest-filter`, LLVM Debug for the robot members), what never to run here (`robot_tests` in ReleaseSafe, the
  gate), and the gate's place - claude.md's "HOW TO RUN TESTS", with S6's rewrite.

Then S5 (the needs), S6 (zbuild, the docs), S7 (the simplifications) and the first full run, as v10 has them.

## Appendix A - every step's proposed kind (Nov 22)

Tiers as in section 3; **new** marks a check that no aggregate runs today.

**check, style:** `lint`, `lint-check`.

**check, invariants (`tripwires`):** `corpus`, `smoke`, `doc-gate`, `zm-gpu`, `zn-rl-gpu`, `tools-test`,
**`dag-check` (new)**; unnamed: the spv binding check, fixture WGSL, pointer-kernel check, editor-configs check,
doc-folds `--check`.

**check, quick tests (`test`):** `test-fast`'s roots, `src/tests.zig`, the mesh test, the 11 tier-A wasm builds,
**`test-goban`, `test-music-theory`, `test-magic-isomorphic-keyboard`, `native-input-test`,
`platform-contract-test`, `vk-gen-test` (new)**.

**check, gate:** `lint-coverage`, `lint-test`, `audio-worklet-test`, `audio-page-test`, `c2js-diff`,
`platforms-check`, `external-check`, `template-check`, `doc-sync`, `tools`, **`c2js-canary`, `vorbis-reference`,
`geno-trainer-layout`, `win32-abi-check` (new)**.

**check, everything:** **slow tests, the unfocused `smoke-test` (every page in Node, in the `-Dmode` given: D8
dropped), every example's gallery-shot
Run (Vulkan), `flagships-check` (Vulkan),
`audio-scale-star-check`, `magic-isomorphic-keyboard-check` (Vulkan), `vk-shader-probe`, `vk-host-test` (Vulkan),
`vk-abi-check` (Vulkan headers), `test-windows`, `shadowmap-sw-verify`, `cel-shading-verify`,
`shader-effects-verify`, `hybrid-render-verify` (new)**.

**part:** the ~45 `test-<stem>`, `test-fast` (inside `test`, which the gate runs: D2), every `<app>-headless` (the
program its gallery shot runs, with its own script: D4), `smoke-test -Dfocus=<x>`,
`verify-imports`, `smoke-install`, `smoke-install-safe`, `doc-folds-test`, `corpus-diff` (a filtered copy of
src/tests.zig), `check` (compile-only copies), `tier-a-check` and `test-all-examples` (unless retired).

**app** (S2d): every `<app>` - one app for `-Dplatform`, failing for a platform the app lacks (`appBuildFor`);
`all-examples`, a `build` inside `build-everything`, builds every app the platform has.

**build:** `install`, `all-examples` (every example for `-Dplatform`, D5), `tools`, `zbuild`, `measure`,
`st-bench`, `readme`,
`doc-pages`, `cheatsheet`, `docs`, `example-sources`, `kernels-wgsl`, `robotgpu-wgsl`, `gallery-shots` (Vulkan;
its Runs are also `test-everything`'s checks, D4), `geno-trainer`, `geno-trainer-windows`, `vk-host-test-windows`, `vk-hello-windows`, `wgpu-bringup`, `standalone`,
`bridge-hello`, `bridge-slice`, `bridge-classic-probe`.

**writes:** `lint-fix`, `fmt`, `doc-folds`, `corpus-refresh`, `editor-configs`, `files-md`, `files-html`,
`dag-png`, `urdf-import`, `zimrnum-ref`, `clip-bake`, `vk-gen`, `dist`, `publish`, `rename-local`,
`rename-pub-fn`, `zm-namedimports`, `uninstall`.

**runs:** `run`, every `run-<app>`, `serve`, `serve-only`, `signal-server`, `render-server`, `goban-play`,
`goban-arena`, `goban-problems-convert`, `bmpc-cartpole`, `robot-bench`, `zimrnum-hello`, `mesh-bake`, `bvh-trim`,
`lafan-db`, `decl-deps`, and the PNG demos `sw-mandelbrot`, `comptime-mandelbrot-ascii`, `sw-engine-shader`,
`julia-gallery-png`, `sw-julia`, `comptime-julia-png`, `native-plot-png`.

## Journal

- Nov 22: v1 proposal written from a read of build.zig and src/notes/claude.md. Nothing built or run.
- Nov 22: **D1 decided: the tier registry.** v2: the ladder corrected into two branches meeting at `gate` (tests are
  never gated on style); section 1b corrected (`doc-folds-test` and `corpus-diff` are copies of checks that run;
  the four `*-verify` checks write PNGs into the working directory); the registry designed (section 4); every step
  classified (appendix A); found that this Zig's runner cannot mark a check skipped (4f); stages S1-S7; D7 added.
- Nov 22: **D2 decided: the gate runs all of `test`.** v3: what that costs (section 3; in the sandbox the gate now
  runs detached, like `test`); what `test-everything` leaves out by definition (parked tests, measurements) and the
  long checks proposed in; 4f rewritten from four facts - a green run prints no summary (Maker.zig:874), a failed
  dependency stops its dependents, and `vk_shader_probe` with no shaders is already a device probe - into D3's
  three options.
- Nov 22: **D3 decided: required behind one probe, `-Dskip=` to leave out.** v4: the probe, `-Dskip=`, its note and
  `tools/build_note.zig` designed (4f), `-Drequire-all` dropped. Corrected 1b: `smoke-test` with no `-Dfocus` already
  runs every page (the gate's comment says otherwise and is stale); a headless run exits 1 when unclean, and
  `gallery-shots` already runs every example's headless program. Found tier-A defined twice, 11 vs 8 (5, item 9b).
  D8 added (the examples' mode).
- Nov 22: **D4 decided: every example, each host once.** v5: the unfocused smoke and each example's gallery shot as
  `everything` checks, the shot standing for `<app>-headless` (now a `part`), `-Dshots` and `-Dfocus` handled
  (section 3); S4's seen-to-fail. For D5: what each platform builds today, read from build.zig (Windows always, Linux
  and Android only under their `-Dplatform`; an APK is the web build's wasm plus its packaging).
- Nov 22: **D5 decided: web, Windows and Linux for every example, and two APKs** (the launcher's, go-puzzles-hero's:
  the only app with its own Android id, label and icon). v6: Linux's builds and the two APKs made in every configure,
  the configure's time measured in S2; `android_apk --check` as the `android-sdk` probe (4f, S5).
- Nov 22: **D7 decided: `test-everything` makes everything `build-everything` makes.** v7: build.zig changed under
  this plan (12:14, +72 lines, no step added or removed, the gate's wiring the same), so every citation now names
  what it cites instead of a line. For D8: the mode table and what each mode strips, from build.zig's comments.
- Nov 22: **D8 decided: every page smoked as Debug and as release wasm, the rest in the mode given.** v8: the second
  smoke's own directory (3a), S4's two mode-only seen-to-fails. Section 5 rewritten as D6's proposal - seven items in
  order, three not now - with the `--help` count corrected (~300 lines fewer, not "about 250 remain"); no editor
  config names a step it would retire.
- Nov 22: **D6 decided: all seven simplifications, in order, as S7.** v9: section 8, the final review - the eight
  decisions and the nine proposals made inside the plan, for Simon's agreement.
- Nov 22: **FINAL.** Simon agreed to every decision and proposal ("Agreed, all of it"). Not implemented; S1 waits for
  his go.
- Nov 22, 12:48: **S1 started on Simon's go, then held before any edit**: build.zig was being edited by another
  session at that moment (`hello_world_owned_main` added to the app table at 12:47:17, by the "Hello world owned
  main example" session). Read for S1 and verified in dev.753's std (`StringArrayHashMapUnmanaged`, `EnumArray`,
  `Step.TopLevel`, `Build.step`), nothing written. S1 split into S1a-S1d; the tiers' composition and rule 2 moved to
  S2 (section 6).
- Nov 22, 12:55: **S1a written** (Simon: "do it now. The other one is finished"; build.zig unchanged since 12:47:17
  when it began). `CheckTier`, `Need`, `CheckPlace`, `StepKind` and `StepRegistry` (`init`, `step`, `declare`,
  `tierStep`) above `gateEveryTool`; `var steps` at the top of `build()`; `test`, `tripwires`, `lint-check` and
  `gate` made through `tierStep`, their names and descriptions unchanged. Checked here: `zig fmt --check` and
  `zig ast-check` (dev.753), and the 60 lint rules with the baseline - the linter first seen to fail on a planted copy
  of build.zig; it caught a 121-column line and a four-parameter fn of mine, both fixed. Not compiled: Simon's build
  is its type check. S1b next.
- Nov 22, 13:05: **S1b written** (Simon: "Go on to S1b"). `StepRegistry` gained one maker per kind - `check`,
  `part`, `build` (needing nothing; a build with a need uses `step`), `writes`, `runs` - so a call site reads as what
  the step is for. The 55 steps of `build()` that are not checks are made with them: 9 parts, 21 builds, 11 runs, 14
  writes, matched by name by a script that wrote nothing unless every name matched exactly once; five lines that
  passed 120 columns were split. One kind differs from appendix A: `smoke-install-safe` is a `build`, not a `part` -
  it only installs, and nothing reads what it installs. The sub-steps grow by one: S1c the 38 checks of `build()`
  (`gallery-shots`, a build with a need, among them), S1d the steps the helpers make (`buildTools`,
  `buildNativeExamples`, `gateEveryTool`, `addHeadlessRunOf`, `addCompileCheck`, `addVorbisReferenceStep`), S1e
  `finish` and `help-checks`. Checked as S1a was: fmt, ast-check, the 60 rules (seen to fail on a planted copy
  first).
- Nov 22, 13:15: **S1c written** (Simon: "Go on to S1c"). The 38 checks of `build()` made with
  `steps.check(name, description, place)`, tiers and needs as appendix A has them - 7 `invariants`, 6 `quick_tests`,
  12 `gate`, 6 `everything`, 1 `everything` needing the Vulkan headers (vk-abi-check), 5 `everything` needing a Vulkan
  device - and `gallery-shots` with `steps.step(..., .{ .build = .vulkan_device })`. No `b.step` call is left in
  `build()`. The `zimrnum_fit` session had edited build.zig at 13:07 (zimrnum for the job-kernel wasm, beside
  `addEngineOptionsAndRobot`), away from every step site; the script wrote only after finding the file unchanged since
  its read. Checked as before. S1d next: the steps the helpers make.
- Nov 22, 13:35: **S1d written** (Simon: "Go on to S1d"). The six helpers that make top-level steps - `buildTools`,
  `buildNativeExamples`, `gateEveryTool`, `addHeadlessRunOf` (and `addHeadlessRun`, which calls it),
  `addCompileCheck`, `addVorbisReferenceStep` - take `steps: *StepRegistry` after `b`, and their nine calls pass it.
  Their 16 steps have kinds: `mesh-bake`, `bvh-trim`, `lafan-db`, the two servers and the six picture demos `runs`;
  `zbuild` a `build`; the hand-run tools' table a kind per row (`decl-deps` runs; `rename-local`, `rename-pub-fn` and
  `zm-namedimports` write); `tools` and `vorbis-reference` `gate` checks; every `<app>-headless`, and `check`, parts.
  Outside the consumer `Project` API no `b.step` call is left in build.zig. The `decl-order` rule caught the registry
  declared below its first use once `buildTools` took it; the block moved, whole, above `buildTools`. build.zig had
  changed at 13:18 (the `zimrnum_fit` app row); the edit was written only after finding it unchanged since its read.
  Checked as before. S1e next: `finish` and `help-checks`.
- Nov 22, 13:45: **S1e written** (Simon: "Go on to S1e"): `StepRegistry.finish`, called last in `build()`, and the
  graph walk it uses, `stepsReachedFrom`, above the registry; `CheckTier.isStepName`; an `Allocator` alias. Rule 1
  (every top-level step has a kind - Zig's own two, `install` and `uninstall`, are the only steps dev.753's
  `Build.create` makes, and `init` declares both), rule 4 (a tier's name made by hand) and rule 3 (a tier's step that
  reaches a `writes` or `runs` step) each add a line to one message; a broken rule makes every top-level step depend
  on one `b.addFail` with it. On today's tree every rule should hold, so nothing changes until one breaks. The linter
  caught a qualified `std.mem.Allocator` (`no-qualified-std`) and a 122-column line; both fixed. `help-checks` became
  its own sub-step, S1f, to keep the turn's code near 150 lines.
- Nov 22, 13:55: **S1f written - S1 is complete** (Simon: "Go on to S1f"). `tools/build_note.zig` prints the one
  file it is given. `StepRegistry.addHelpChecks` makes `help-checks` just before `gateEveryTool`, so `tools` compiles
  the printer; `writeHelpChecks`, called by `finish` whether the rules hold or not, writes its text: each tier's step
  and what it depends on directly, each tier's checks - marked "(not run by `<tier step>` yet)" where the tier's step
  runs neither the check's step nor every step it depends on (`isRunBy`) - then the parts, builds, writes and runs.
  readme.html lists no gate or tier step today, so it waits for S6. To expect from Simon's first `zbuild help-checks`:
  the four tier sections as section 1a has them, and "not run yet" on exactly section 1b's checks - `doc-sync` among
  them, its Run not being the gate's (S7, item 2) - and on every `everything` check. Next: S2.
- Nov 22, ~14:00: **S1 built and seen to hold** - Simon ran `zbuild help-checks`: S1 compiles, the rules hold, and
  the map is as predicted. `lint-check` holds its two zimrlint runs; `tripwires` its twelve members and `gate` its
  thirteen, as section 1a lists them; "not run yet" marks exactly `dag-check`, the six example-local and tool test
  roots, `c2js-canary`, `vorbis-reference`, `geno-trainer-layout`, `win32-abi-check`, `doc-sync`, and the twelve
  `everything` checks. The new `zimrnum-fit` app came in through the app loops with its kinds. Not predicted: `test`
  lists each tier-A example's install twice - its web install and the copy `addWgpuSmoke` installs into
  zig-out/wgpu-smoke/web, one compile installed twice. Still to run: S1e's two seen-to-fail checks.
- Nov 22, 14:10: **S1e's seen-to-fail run, first try: the rules fired, but zbuild hid which.** Both mutations in (a
  bare `b.step` for `bvh-trim`, `gate` depending on `lint-fix`, each marked `S1e SEEN-TO-FAIL MUTATION`), Simon's
  `zbuild help-checks` failed at the `fail` step - so a rule broke - and zbuild showed only the message's first line:
  its `classify` (tools/zbuild.zig) takes the indented lines under an unpositioned `error:` for source snippets and
  drops them. Fixed where the message is made: `finish` now adds one Fail step per broken rule, its message one whole
  line. The mutations stay in for the rerun.
- Nov 22, ~14:20: **S1 seen to fail, then reverted - S1 is done.** The rerun failed at two `fail` steps, zbuild
  showing both whole: "`bvh-trim` has no kind: make it with `steps.check`, `steps.runs` or another maker of its kind"
  (rule 1) and "`gate` reaches `lint-fix`, a step that writes the tree: no tier's step may" (rule 3). Seen on the
  way: `help-checks` prints its map even while a rule is broken (its run does not wait on the Fail steps, only its
  top-level step does), and a step with no kind is in none of the map's lists - rule 1 is what names it. Both
  mutations reverted (no marker, no bare `b.step` outside the consumer `Project` API); fmt, ast-check and the 60 rules
  clean. Rule 4 (a tier's name made by hand) was not mutated: `b.step` refuses a second step of a name, so the only
  way to break it - `steps.step` with a tier's name, `tierStep` never called - is left to its one-line check. Next: S2.
- Nov 22, 14:30: **S2a written** (Simon: "Start S2"). `CheckTier.holds` is the ladder as data - `tripwires` holds
  `lint-check`, `gate` holds `tripwires` and `test`, `test-everything` holds `gate`, `test` holds no style tier - and
  `StepRegistry.composeTiers`, first in `finish`, wires it: each tier's step depends on the tier steps it holds that
  it does not depend on yet, then on every check of its own tier it does not run yet (`isRunBy`), lowest tier first.
  The hand wiring stays; this adds what is missing: `gate` -> `test` (D2), `tripwires` -> `dag-check`, `test` -> the
  six example-local and tool test roots, `gate` -> `geno-trainer-layout`, `c2js-canary`, `vorbis-reference`,
  `win32-abi-check` and `doc-sync` (whose own Run joins the gate's `gate_doc_sync`, both running until S7 merges them).
  The gate's description and claude.md (its "test-fast is the step the gate runs", and "NEVER the full `zig build
  test` inside a turn" now naming `gate` too) say so. The placed checks are the ones nothing ran: some may be red.
- Nov 22, 14:45: **S2b written** (Simon: "still running. I guess continue?" - his run of the placed checks had
  passed `dag-check` and `c2js-canary` so far). The four `*-verify` programs take `std.process.Init`, read
  `ZIMR_CAPTURE_DIR` from `init.environ_map` (no libc needed, unlike `native_os.environmentVariable` off Windows),
  make it with `createDirPathOpen` and write their pictures into it; build.zig runs them from the build root with
  `ZIMR_CAPTURE_DIR=zig-out/verify`, as the headless runs use zig-out/headless, and their descriptions say where the
  pictures go. Each prints its measurements only when a check fails, naming where its pictures are. Found by
  Simon's run, not foreseen: `dag-check`, which S2a put in `tripwires`, printed its whole report (~40 lines) on a
  pass. It is silent on a pass now; the report is behind its new `--report` option, run by a `runs` step of its own,
  `dag-report`. `c2js-canary` still prints one line on a pass ("CANARY PASS: ..."), from its Node harness: left as
  it is, a candidate for the same treatment.
- Nov 22, 14:50: **`doc-sync` made fast; the gate's copies of the doc checks gone** (Simon asked whether
  `doc-sync`'s length was normal: it was not). tools/doc_sync.zig scanned every source of a tutorial, line by line,
  for every quoted line - in Debug: 7,684 quoted lines x 87,765 source lines for robots.html and 16,301 x 154,329 for
  the mocap tutorial, some 3.2 billion compares at worst (another session had just added four sources to robots.html's
  list, at 14:32). It now reads a tutorial's sources once into a set of trimmed lines, so each quoted line is one
  lookup; the output is unchanged. Found on the way: `doc-sync`'s own run had no `has_side_effects`, so
  `zig build doc-sync` was cached - a pass that outlived an edit to a page or a quoted source; it always runs now.
  The gate's own copies of `doc-folds --check` and `doc-sync` are gone (S7's item 2, its `doc-sync` half): `tripwires`
  runs the first, and the gate holds `doc-sync` as a check since S2a. The gate's stale "NOT the smokes" comment now
  says the smokes are `test-everything`'s. Open, asked: `geno-trainer-layout`, now in the gate, builds the trainer
  ReleaseSafe through LLVM whenever the robot family or the kit changes - a Debug twin for the check, or `everything`.
- Nov 22, 14:55: **Correction before any edit: the gate already compiled the ReleaseSafe trainer, through `tools`.**
  Simon chose the Debug twin; reading `gateEveryTool` first showed `tools` (in the gate since before this plan) takes
  every exe rooted in tools/ - so the host and Windows trainers, ReleaseSafe through LLVM, were the gate's already.
  `geno-trainer-layout` reuses the host one: S2a added its run, not that compile. A Debug twin alone would add a
  compile. `gateEveryTool`'s own comment leaves the robot tools in src/ out of `tools` for this very cost ("gated,
  every robot change would recompile them for minutes"); the trainer escaped that only by living in tools/. Asked
  again: leave the trainers out of `tools` and give the layout check its Debug twin, or leave both as they are.
- Nov 22, 14:54: **The trainer out of `tools`, the layout check on a Debug twin** (Simon: "Yes, both"). A
  `tools_left_out_of_gate` list beside `gateEveryTool` (the trainer, with the reason) keeps every compile rooted at
  tools/geno_trainer.zig out of `tools`; `night_trainer_optimize` (ReleaseSafe, the reason moved to it) is what
  `addGenoTrainer`'s callers that train pass, now that it takes `optimize`; `geno-trainer-layout` runs a trainer of
  its own in Debug - the buffers it measures are the build's constants, the same in every mode. So the gate compiles
  the trainer once, on Zig's own backend, instead of twice through LLVM in ReleaseSafe; `geno-trainer`,
  `geno-trainer-windows` and (S2d) `build-everything` still build the night's trainers. The risk to watch: the
  trainer has not been compiled in Debug before - if Zig's own backend refuses it, the twin takes `use_llvm`. Also
  checked: tools/dag_check.zig and tools/doc_sync.zig, rewritten on disk at 14:47 by something else (a `lint-fix`?),
  still hold S2b's `--report` and the line index, and pass fmt, ast-check and the 60 rules. Still printing on a pass:
  the layout check itself (`stdio = .inherit`, the trainer's numbers), like `c2js-canary` and `doc-sync`'s summary.
- Nov 22, 14:56: **The Debug twin seen to work**: Simon's `zig build geno-trainer-layout` compiled the trainer in
  Debug on Zig's own backend - no `use_llvm` needed - and the first night's recipe fit every buffer (the fullest:
  parameters 6,044,857 of 8,388,608, `model_f` 21,884,260 of 33,554,432). It printed its eight lines on a pass, as
  noted. Next: S2c. (These two entries were first written as 15:00 and ~15:05: guesses, the clock said otherwise.)
- Nov 22, 15:00: **S2c written** (Simon: "Start S2c"). `finish` makes `test-everything` (`tierStep(.everything)`,
  last, since nothing is wired to it by hand), and `composeTiers` gives it `gate` and the `everything` checks - now
  only those that need nothing: a check with a need waits for its probe (S5) before any tier holds it. So
  `test-everything` holds `gate`, the four `*-verify` checks, `test-windows` and the unfocused `smoke-test` - every
  page in Node, in the `-Dmode` given; S4 adds D8's second mode, and the plan had placed the smoke there, but it
  needs nothing, so it comes in now. Rule 2 cannot hold yet - ~300 `<app>-headless` parts are inside only once the
  gallery shots are (S4-S5), and `test-all-examples` once `build-everything` is (S2d) - so `help-checks` reports it:
  every part `test-everything` does not run, counted, under "rule 2, enforced once this is empty". The copies
  (`corpus-diff`, `check`, `doc-folds-test`) will need their note then.
- Nov 22, ~15:05: **S2a and S2c seen to hold** - Simon's `zig build help-checks`: `tripwires` holds `dag-check`,
  `test` the six test roots, `gate` holds `test` and its five placed checks (the old `run exe doc_sync` copy gone),
  and `test-everything` holds `gate` and the six `everything` checks that need nothing; only the six that need a
  device or the Vulkan headers are "not run yet". Rule 2's list: 360 parts - 332 `<app>-headless` (S4-S5), 
  `test-all-examples` (S2d), the three copies, and, not foreseen, 24 more copies: the robot family members' own
  `test-<stem>` roots, whose tests run in `test-robot_tests`' one binary (`aggregated_elsewhere` keeps their own
  runs out of `test-fast`). So rule 2's copy note is for 27 parts, not 3.
- Nov 22, 15:18: **S2d's first half written** (Simon: "Go on to S2d"). `finish` makes `build-everything` (a `build`
  that needs nothing): every `build` step that needs nothing beyond Zig - `install`, the docs, the trainers, `zbuild`
  and the rest - and the outputs no top-level step names, each registered with `addOutput`: the web's every example
  (`web_examples_step`), each Windows program in `windows_builds`, each Linux program in `linux_builds`, and every
  tool (`tools`, from `gateEveryTool`). `test-everything` holds it (D7), its description saying so; so
  `test-all-examples` (`test` beside the web's examples) is inside `test-everything` now and leaves rule 2's list.
  **A gap in the plan, found writing it: every `<app>` step follows `-Dplatform`, and fails by design for an app that
  platform lacks** (`appBuildFor`: the gallery on the web, each `native_pending` app natively), so with every `build`
  inside it, `build-everything` would have failed under every `-Dplatform`, and `test-everything` with it. Under
  `-Dplatform=android`, `all-examples` and the app steps would also have built every APK, which D5 leaves to
  `zig build all-examples -Dplatform=android`. Section 4a and Appendix A had made both `build`s. They are a sixth kind
  now, `platform_build` (`steps.platformBuild`), which `build-everything` leaves out: it builds every platform's
  instead, so it is the same whatever `-Dplatform` says (section 3a), and `help-checks` lists them on their own. The
  app steps were also where `build-everything` got its clean tree (each depends on `lint-check`), so `finish` makes it
  hold the style tier's step itself. Section 8's "five kinds" is left as agreed; it is six since this entry. Linux's
  examples still exist only under `-Dplatform=linux`: the condition goes once the configure is timed with and
  without them. Checked first, in dev.753's Maker: a configure's result is cached (`.zig-cache/c/<digest>`), which
  would make a second run time nothing - but zimr's configure poisons that cache on every run (the shader and lint
  walks, `collectShaderFiles`), so each `zig build -l` runs `build()` again, then lists and exits. The two timings:
  this machine's platform (Windows) against `-Dplatform=linux`, after a first run that compiles the build script.
- Nov 22, 15:27: **D5 reopened; S2d's second half on hold.** Simon, on the configure timing asked for: "My feeling
  now is that we should maybe try to not build really on every platform by default. Test/build everything should only
  test the specified platform." Asked, one decision: how far `-Dplatform` reaches. (1, recommended) the builds only:
  `build-everything` builds every example for `-Dplatform` - what `all-examples` builds - beside everything that is
  no platform's (tools, docs, trainers, zbuild), and the tests stay as D4 and D8 say, since they run on what this
  machine has (Node, its Vulkan device) whatever `-Dplatform` says. (2) the tests too: `-Dplatform=web` smokes the
  pages, a native platform runs the Vulkan shots - so a default run here no longer smokes the pages, and the shots,
  this machine's own program, cannot follow `-Dplatform=linux` or `android` at all. Either way Linux's examples stay
  under `-Dplatform=linux` alone, so the configure is not timed, and D5's two APKs and the `android-sdk` probe go:
  `-Dplatform=android` builds every APK, and tools/android_apk.zig already names what is missing. What is lost: an
  example outside the launcher's 35 flagships that breaks only on another platform is seen when that platform is
  built; `platforms-check` (in the gate) still compiles the launcher for the web, Windows, Linux, macOS and Android.
  S2d's first half (the three platforms as outputs, `platform_build`) stays in the tree, unbuilt, until the answer.
- Nov 22, 15:39: **D5 revised (Simon: "Builds only"); S2d reworked to it.** `build-everything` holds every `build`
  step that needs nothing beyond Zig - `all-examples` a plain `build` again, every example for `-Dplatform`, which
  also brings `lint-check` (ARTIFACTS REQUIRE A CLEAN TREE), so the explicit dependency on the style tier is gone -
  and `tools`, through `addOutput`, now its only use. The three platforms' outputs are gone from `build()`; Linux's
  examples stay under `-Dplatform=linux`, and the configure was not timed, nothing being added to it. The sixth kind
  is `app` now (`steps.app`), the app steps alone - not `app_build`, which read like `appBuildFor`, the app's build
  for the platform that each such step depends on; `help-checks` lists them under "apps". `Need.android_sdk` went
  with D5's two APKs. Revised to match: D5 (section 7), section 3's `build-everything` and what D7 adds, 3a's
  `-Dplatform`, the sketch's `Need`, 4f's `android-sdk` (a note that it went), S2d, S5, the 4a table and appendix A;
  section 8 marks D5 revised and g withdrawn; the title says v10. Still outside `test-everything`:
  `test-all-examples`, whose `web_examples_step` no tier reaches (the smoke runs on its own directory) - it leaves
  rule 2's list when S7 retires it (D6, item 3), not in S2d as the S2c entry said. Next: Simon's `help-checks`.
- Nov 22, 15:43: **S2d seen to hold** - Simon's `zig build help-checks` (so the build script compiled and `finish`'s
  rules passed): `build-everything` and `all-examples` among the builds; every app's step under "apps", apart;
  `test-everything` depends on `build-everything`, `gate`, the four `*-verify` checks, `smoke-test` and
  `test-windows`; rule 2's list 360, `test-all-examples` on it, as the 15:39 entry said. Not run yet:
  `build-everything` itself (every Windows program, the docs, the tools, the trainers); S2b's four `*-verify`
  checks with `dag-check` and `dag-report`; `doc-sync` since its line index (14:50). Next, on Simon's go: S3.
- Nov 22, 15:56: **S3a written** (Simon: "Start S3"), S3 split in two (section 6). Studied first: `-Dslow-tests` is
  one option of the one `build_opts` every host test compiles against, so a root's quick and slow builds are two
  compiles. The 113 slow gates are all comptime (`comptime @hasDecl(options, "slow_tests") and options.slow_tests`,
  some sizing arrays), so a switch at run time - one binary, run with or without its slow tests - would rewrite
  eighteen robot files other sessions work in: not taken. All 113 are in files `src/robot_tests.zig` imports. S3a
  moves one fast root's compile into `addFastTestCompile` - its module, and the named modules beside it that read
  the options too (codecs, the robot modules, the MJCF importer), built against the `Options` it is given - and
  one run into `addFastTestRun` (shard, timing, filter, skip prefixes, a training chunk's side effects), both above
  `build()`. The loop calls them, the skip prefixes are listed once per root, and `FastTestWiring` sits above the
  loop, being the same for every root. Behaviour unchanged - the same modules, the same arguments in the same
  order, the same names - so `test-fast` after it should rebuild nothing the sources did not change. fmt, ast-check
  and the 60 rules clean. Next, on Simon's go: S3b.
- Nov 22, 16:06: **S3b written** (Simon: "Go on to S3b"). `slow_build_opts` is `build_opts` field for field, in
  the same order, with `slow_tests` on - so under the same `-D` options it should generate the very file
  `-Dslow-tests` does, and `zig build test-fast -Dslow-tests` compile the binaries `test-everything` runs. Every root
  `test-fast` runs gets a twin (`addFastTestCompile` against it) unless `-Dslow-tests` is given, and each of the
  twin's runs (same shard, same arguments) stands in for the quick one (`StepRegistry.standIn`). `composeTiers` makes
  one tier at a time now, lowest first, so `gate` is whole - its own checks placed - before `test-everything` holds
  it, through `holdInPlace`: a step that leads to no stood-in run is held whole (`leadsToStandIn`, memoized), one
  that does is opened, and a stood-in run gives way to its stand-in. So `test-everything` holds `gate`'s members,
  not `gate`: `tripwires` and the gate's checks whole, `test-fast` and `test` opened, the quick fast-root runs
  replaced by their twins (4e, opened only where it matters). `isRunBy`, a method now, counts a step as reached
  when its stand-in is, so `test-fast` and every `test-<stem>` part of a root it runs stay inside: rule 2's list
  should stay at 360. Every fast run is named now - `run test <stem>`, its shard, and ` (slow tests)` when they
  are on - where an unsharded one was `run test` alone. Under `-Dslow-tests` nothing stands in, and
  `test-everything` holds `gate` whole as before. Caught on the way by ast-check: two parameters named `step`
  shadowed the registry's `step`. fmt, ast-check and the 60 rules clean. To see: `help-checks` (`test-everything`'s
  list: the gate's members and `(slow tests)` runs, no `gate`; rule 2 still 360), `test-fast` (S3a), and
  `test-fast -Dslow-tests` for the twins' code. Seen to fail, at the first full run: a slow test made to fail fails
  `test-everything` and not `gate`.
- Nov 22, 16:13: **S4's shots written** (Simon: "Ok lets focus and finish as soon as possible"). `headless-test`,
  an `everything` check that needs a Vulkan device (so it joins `test-everything` with the probe, S5): every
  example's gallery shot - made now for every example, `-Dshots` narrowing `gallery-shots` alone - each after its
  program's install, and the gallery's own headless run, which has no shot. Each shot stands in for its example's
  `<app>-headless` run, and `flagships-check`'s sweep for `launcher-headless`'s, so those parts count as run once
  their checks are inside (S5): rule 2's list should fall from 360 to 28 then. `addHeadlessRunOf` returns a
  `HeadlessRun` (the program, its install, its run). The `-Dfocus` note waits for S5's `-Dskip` note, the same
  machinery. Not written: D8's second smoke mode - every example's wasm compiled again in the other mode, which
  needs a second web module graph (engine, apps, kernels) - asked whether to keep it, to finish sooner. fmt,
  ast-check and the 60 rules clean.
- Nov 22, 16:15: **D8 dropped** (Simon: "Drop it"): every page is smoked once, in the `-Dmode` given;
  `-Dmode=release` smokes the release wasm. Section 3a, S4, D8 (7), section 8's item 8 and appendix A say so. S4 is
  now the shots alone, written at 16:13; its `-Dfocus` note comes with S5's `-Dskip` note. Next: S5.
- Nov 22, 16:21: **WHAT REMAINS** (Simon: "stop. Just note in the plan of what remains").
  Done: S1 (verified), S2a-S2d (verified by `help-checks`), S3a-S3b and S4's shots (written; Simon's
  `zig build test-fast -Dslow-tests` ran the new run names; `zig build help-checks` configured cleanly at 16:20 with
  them - Simon asked to make sure it compiles: `test-everything` holds 90 members, 35 `(slow tests)` runs, no quick
  fast-root run, no `gate`/`test`/`test-fast`; `headless-test` waits for its probe; rule 2's list 360). Fixed then:
  `tier-a-check` (it depends on `test` itself) read as outside once `test-everything` opened `test` - the registry
  now keeps the steps `holdInPlace` opens (`opened`), and `tierReach` counts them as run. Nothing committed.
  Not run yet: S2b's four `*-verify` checks with `dag-check`/`dag-report`; `doc-sync` since 14:50; `test-fast`
  plainly; `build-everything` itself; the end of Simon's `-Dslow-tests` run, whose one failure seen
  (`robotgpu_tests` `expectWorldsIdentical`, `error.WorldsDiffer`) is another session's uncommitted robotgpu work.
  **S5, next, nothing written** - the design, worked out: (1) tools/vk_shader_probe.zig gets `--device`: `Probe.open`
  quiet (the device line in `choosePhysicalDevice` printed only when not probing), exit 0 silently; on failure
  exit 2 with the reason, the fix and "or pass -Dskip=vulkan-device". (2) build.zig: a `--device` Run of the
  probe's exe (`has_side_effects`), the registry's probe for `vulkan_device` (an `EnumArray(Need, ?*Step)`). (3)
  `composeTiers`: a check with a need joins its tier unless `-Dskip` names the need; every direct dependency of it
  that is a Run (`step.tag == .run`) depends on the need's probe; a build with a need (`gallery-shots`) joins
  `build-everything` the same way. `audio-scale-star-check` and `magic-isomorphic-keyboard-check` first depend
  directly on their GPU runs (their direct deps are the sound checks). (4) `-Dskip=<need>[,<need>]`
  (`vulkan-device`, `vulkan-headers`), an unknown name a Fail; a note - a `has_side_effects` Run of build_note (keep
  its exe from `addHelpChecks`) - lists what was left out, and with `-Dfocus` "every page but x's in smoke-test";
  `test-everything` (and `build-everything`, for builds) depend on it. (5) `vk-abi-check`'s Fail message gains "or
  pass -Dskip=vulkan-headers". (6) vk-host-test's long checks: a second `addVulkanHostTest` with `long_checks`
  on (it makes no top-level step), its run standing in for `host_test_run` (`standIn`); its timings, printed under
  `if (test_options.long_checks)` in tools/vk_host_test.zig (~7525, 9358-9721), only under a report option - that
  file is the robotgpu session's (changed 15:53): coordinate. Seen to fail: the validation layer hidden
  (`VK_LOADER_LAYERS_DISABLE`) - the probe the one failure, no GPU check run; `-Dskip=vulkan-device` green, the
  note listing them. Rule 2's list should then fall to 28: the 24 robot `test-<stem>` copies, `corpus-diff` and
  `check` (each needs 4d's one-sentence copy note), `doc-folds-test` (S7, item 2) and `test-all-examples` (S7, item
  3); then rule 2 becomes a Fail of its own in `finish`.
  Then: **S6** - zbuild runs `gate`, `test-everything` and `build-everything` with `--complete` by default (4g);
  readme.html and claude.md rewritten around the ladder; section 5's stale text (claude.md's `tier-a-check` advice,
  the `focus` option's description). **S7** - section 5's seven simplifications, in order, each its own green step.
  **The first full run**, timed per tier, and S3's seen-to-fail there: a slow test made to fail fails
  `test-everything`, not `gate`. Quiet-on-a-pass candidates noted on the way: `c2js-canary`'s line, `doc-sync`'s
  two summary lines, `geno-trainer-layout`'s eight, `vk-shader-probe`'s summary.
- Dec 3, 04:41: **v11 - time added; T1 and T2a written** (Simon, Dec 2: "Tests are way too long. We really need to do
  something", after a sandbox gate of ~15 minutes and a `robot_tests` that could not compile here; Dec 3: "make the
  plan better, continue it"). Section 9: what is measured, where the time goes, the budgets (D10, proposed), stages
  T1-T4 before S5; D9 (the robot union) open, to be decided by measurement. Written:
  - T1, `zig build test-times`: `src/test_runner.zig` takes `--timing-out=PATH` and writes the shard's tests and
    their nanoseconds there at the end, pass or fail, printing nothing; `addFastTestRun` gives every run one, kept by
    the build with the run (`FastRun`); `tools/test_times.zig` gathers them into the table. Seen here:
    `-Dfast-root=src/character_flow.zig` (Debug, Zig's own backend) - 82 tests in 5.4 s, none over 1 s;
    `-Dfast-root=src/robot_lab.zig` (Debug, LLVM; its binary holds the geno, latent, dance and MJCF tests it reaches
    by path) - 495 tests in 68.3 s, 25 over 1 s, the slowest 6.0 s (Geno standing up along his hips' y). Release
    times on Simon's machine are T1's real column.
  - T2a: the engine's binary (`src/tests.zig`) on zimr's runner, sharded like the robot family, its filter chosen at
    run time, its times in the table (with `-Dfast-root`, left out of it). `help-checks` configures clean: `test`
    holds `run test tests 0/2` and `1/2` here (two cores), `test-times` is among the runs. Not run here: the engine's
    binary (the sandbox's `test` rule) - Simon's `zig build test` is its first run.
  - Next: Simon's `zig build test-times` on his machine (the table, pasted) to start T2b and decide D10; T3's
    option for D9; T4.
- Dec 3, 05:29: **The parts that need Simon's machine wait; the sandbox's loop first** (Simon: "I will not be able to
  test today on windows ... focus on your workflow in your sandbox ... test every 5 turns?"). Measured here: the lab's
  root on Zig's own backend compiles in seconds and runs - 1:11 against 1:31 through LLVM - and spread over the two
  cores like the robot family (build.zig: `is_lab`), 40 s; the Debug trainer 20 s; `lint-check` 2-30 s. **T4
  written**: claude.md's "THE SANDBOX's LOOP" - every turn the checks a change reaches (about a minute), every five
  turns the release trainer, a dry run, the Vulkan checks, and never here the gate, `zig build test` or
  `robot_tests`. Waiting for Simon's machine: T1's real column, T2a's first run, T3's two timings.
- Dec 6, 12:39: **Measuring on Simon's Windows machine, step by step** (Simon: "Yes proceed in the best order. And
  Let's test more on this windows machine. Tell me what to do step by step."). The tree is on Zig 0.18.0-dev.1452
  since today; T1, T2a and T4 are still uncommitted. Order, each step's result read before the next: (1) `zbuild
  help-checks` - the build script configures on today's Zig, with T1 and T2a; (2) `zbuild --complete test-times` -
  every fast root and the engine's binary, cold after the compiler changed: T1's real column and T2a's first run;
  (3) `zbuild test` - the rest of the quick tier; (4) S2b's four `*-verify` checks with `dag-check`/`dag-report`, and
  `doc-sync` since its line index. T3's option waits for the table: a union member's binary also runs the tests of
  every file it reaches by path, so `-Drobot-union=false` times the same tests once each only if every member's run
  skips the other members' prefixes (`--skip-prefix`) and the five union files with no root of their own
  (`kit_mlp_tests`, `robot_bmpc`, `robot_bmpc_dance`, `robot_ppo_track`, `robot_sac_track`) get one - worth writing
  only if the table shows the union's compile as the long pole. Then T2b from the table.
- Dec 6, 12:55: **Step 2 running, as `zig build test-times`** (Simon: "I prefer not using zbuild so I can see
  progress. It takes a really long time to build that" - zbuild's pipes hide zig's progress tree; commands for Simon
  are plain `zig build` now). What he sees: `compile test safe native`, 63,533 functions, in LLVM's one-threaded
  `Emit Object` - section 9b's first two causes. Two gaps found: the table holds the tests' run times only, while the
  compile is what hurts - a run with `--summary all` prints every step that ran with its time (`result_duration_ns`
  in the Maker), compiles included, so later runs carry it; and every fast root's binary is named `test`, so the
  progress tree cannot say which root it is compiling - naming each after its root costs one full recompile (the name
  is in each compile's cache key), to be bundled with T2b's first change.
- Dec 6, 12:55: **T1's first table, on Simon's machine** (`zig build test-times`, cold after Zig dev.1452; 16 cores):
  5,518 test runs in 67 processes, 122.2 s between them, every test passing; the longest process robot_tests' shard
  9/16, 15.5 s - so the run is ~16 s of wall time, and **the hours are the compiles**, not the tests. Per root:
  robot_tests 1,000 tests / 16 shards / 80.8 s / longest 15.5 s; tests (the engine's, T2a's first run) 2,524 / 16 /
  20.1 s / 6.1 s; robot_lab 511 / 16 / 6.5 s / 0.8 s; sound 157 / 6.2 s; codecs 190 / 3.8 s; the other 17 roots 1.5 s
  or less. Over the 1 s budget, 17 tests, 61.8 s: gpu_learn's flow (12.25 s) and weighted PCA (9.91 s), sound's long
  two-hand session (5.5 s, run twice), robot_bmpc_dance 4.76 s, robot_track_resident 4.51 s, the latent kit's
  recovery probe 4.23 s, then eleven of 1.2-2.5 s. T1 and T2a seen to hold. **Found: reruns** - read from the 67
  times files the run left (a stale 12:39 robot_tests group set aside): 918 of the 3,778 distinct tests ran in two
  to seven binaries, 1,740 runs, 23 s - the engine rerunning `sound`'s (6.1 s) and `codecs`' (3.7 s), robot_lab the
  union members' it reaches (robot_geno 4.5 s, robot_latent 3.5 s, ...). **Written**: every test runs in one binary,
  its own file's root or the robot union for its members (`owned_stems` and `union_member_stems` replace the
  codecs-only `tests_run_elsewhere`; the engine's runs skip every owned file's tests); the runner takes 128
  `--skip-prefix` arguments, not 4; every test binary is named for its root (`compile robot_tests safe native`), which
  recompiles every root once - the run in which `--summary new` gives each compile's time. claude.md's two notes on
  reruns rewritten. fmt, ast-check and the 60 rules clean (the linter seen live on a plant). The 3,778 names are kept
  (zig-out/test-names-dec6-before.txt): the next table must hold them all, in fewer runs.
- Dec 6, 13:10: **Step 3 failed: every fast run panicked reading its command line** ("unable to parse command line
  args: OutOfMemory", src/test_runner.zig's `main`). The runner read its arguments into an 8 KiB fixed buffer, and on
  Windows `std.process.Args.toSlice` copies the command line more than once (an iterator's buffer, a growing list,
  then the slices); some fifty `--skip-prefix=` arguments no longer fit. Fixed: an arena on the page allocator. The
  runner is compiled into every test binary, so the next run compiles them all again - the run that gives each
  compile's time. Checked first on the smallest root, `zig build test-cli` (its run carries the same fifty), then
  `zig build test-times --summary new`. fmt, ast-check and the 60 rules clean.
- Dec 6, 13:35: **Step 3 green, and the compile times** (`zig build test-cli`, then `zig build test-times --summary
  new`: 395/395 steps, 3,971 of 4,126 tests passed, 155 skipped). **Compiles, ReleaseSafe through LLVM, cold, 16
  cores**: robot_tests 11 min (3 GB), the engine's `tests` 7 min (2 GB), robot_lab 3 min (1 GB), zimrnum and
  robotgpu_tests 1 min; the other 17 roots 22-58 s each. So a cold `test-fast` is robot_tests' compile - eleven
  minutes on one LLVM thread - and a robot change pays most of it again; the tests' run after it is ~15 s. **Reruns**:
  5,518 runs to 4,138, 122.2 s to 97.8 s - robot_lab 6.5 s to 0.1 s, the engine's binary 20.1 s to 0.7 s. **And a
  loss the names caught**: 53 of the morning's 3,778 tests ran nowhere - `codecs.png`, `.rectpack`, `.code_point`,
  `.jpeg`, `.obj`, `.gif`, `spv2wgsl.wgsl_check`: the engine's `refAllDecls` reaches them, the codecs and spv2wgsl
  roots' binaries never include them, and the engine had been given `codecs.` and `spv2wgsl.` to leave out. Fixed: the
  engine's binary leaves nothing out (its reruns are ~1 s of wall time over 16 shards); the fast roots' dedupe lost
  nothing. To see: `zig build test-times` (no compile - only the engine's runs change), the names compared again.
  Next lever, by these times: the compile, not the tests - first Zig's own backend in Debug for the fast roots (one
  command), then T3 (the union split) by measurement.
- Dec 6, 13:55: **Step 4: no test lost** (`zig build test-times`, the engine's binary leaving nothing out again):
  3,779 distinct tests ran - the morning's 3,778 and robot_lab's `ReturnLog` test, new today - in 4,962 runs (5,518
  in the morning; the engine's reruns, ~820, kept on purpose). So the dedupe is seen to hold, and robot_tests was
  seen to rebuild under another session's robot edit: 91.8 s of tests this time, its gpu_learn pair at 15 s each.
  **`-Dtest-llvm` is three-way now**: true for LLVM, false for Zig's own backend - asked for, where Zig would choose
  LLVM itself (Windows) - and unset for Zig's choice, the builds unchanged. Next, step 5: `zig build test-times
  -Dtest-optimize=Debug -Dtest-llvm=false --summary new` - the fast roots in Debug on Zig's own backend, each
  compile timed, against robot_tests' 11 minutes through LLVM; a crash of the compiler (seen Dec 2 on an older Zig)
  or a miscompile (Nov 17, the latent kit) is a finding too.
- Dec 6, 14:10: **Step 5 under way - robotgpu_tests breaks on Zig's own backend in Debug** (`-Dtest-optimize=Debug
  -Dtest-llvm=false`): 10 pass, 1 fail, 25 crash of 36, every one passing in ReleaseSafe through LLVM. The crashes are
  `index out of bounds: index 9 (17, 25, 2), len 0` - a model's slice read back empty, with no stack trace - and the
  failure is the R1 gate, robot.zig's 200-step fingerprints (expected 13564986735549518318, found
  320240922529971571). Two readings: the backend miscompiles (as it did the latent kit's tests on Nov 17), or Debug
  shows a bug ReleaseSafe hides (claude.md: a dangling slice reads as the value it last held when optimised). Told
  apart by the same root in Debug through LLVM: `-Dfast-root=src/robotgpu_tests.zig -Dtest-optimize=Debug
  -Dtest-llvm=true`. A fingerprint pinned to LLVM's floating point may differ on another backend without a bug. Seen
  on the way: robot_tests compiled on Zig's own backend this time and its shards run (it crashed the compiler on
  Dec 2, an older Zig).
- Dec 6, 14:50: **Step 5: the fast tier in Debug on Zig's own backend** (`-Dtest-optimize=Debug -Dtest-llvm=false
  --summary new`). **Compiles**: robot_tests 12 s (656 MB) against 11 min (3 GB) through LLVM in ReleaseSafe;
  robot_lab 5 s against 3 min; robotgpu_tests 3 s against 1 min; every other root 1-2 s against 22-58 s. **Runs**
  (from the 67 times files of 14:35-14:41; the table was not printed, a failed run stopping `test-times`): robot_tests
  448.9 s of tests, its longest shard 91.5 s (80-92 s and 14-21 s in ReleaseSafe); codecs 42.7 s, sound 27.6 s,
  zimrnum 18.8 s, each one shard (4.8, 6.4, 2.4 s); the slowest tests the latent kit's recovery probe 57.9 s and
  track_resident's projected statistics 56.6 s (about 4 s each in ReleaseSafe), track.judge 25.6 s, the mixer's long
  session 22.8 s. So a cold `test-fast` would be ~2 min on this backend against ~11.5 through LLVM. **But 53 tests
  break, every one on robotgpu's CPU twin**: robotgpu_tests 25 crashes and the R1 gate's fingerprints, robot_tests 27
  crashes, all robot_latent_kit_tests' - `index out of bounds: index 9 (17, 19, 25, 2), len 0`, a twin buffer's
  slice read back empty. The same 53 as Nov 17, when this backend laid a pointer constant over a string and the twin's
  buffers were addressed through it (build.zig, at `-Dtest-llvm`): the toolchain's bug, still in dev.1452, Windows
  too. Next, step 6: the same in Debug through LLVM (`-Dtest-llvm=true`) - do the 53 pass there, and what does LLVM
  cost without its optimizer - before choosing how the quick tier is built (a decision for Simon).
- Dec 6, 15:05: **Step 6's first result: Debug through LLVM** (`-Dtest-optimize=Debug -Dtest-llvm=true`):
  robotgpu_tests 35 of 36 pass - the 25 crashes are gone, so they were Zig's own backend miscompiling the twin. The
  one failure is the R1 gate again, Geno's line (src/robotgpu_tests.zig:799; the humanoid's fingerprint matches), and
  with the very value Zig's own backend gave (320240922529971571), where ReleaseSafe gives the recorded one. So not a
  backend: Debug itself. Two readings, not yet told apart: an undefined read in Geno's path (Debug fills undefined
  memory with 0xaa on both backends; ReleaseSafe leaves what was there) - a bug ReleaseSafe hides - or a value
  ReleaseSafe computes at compile time (LLVM folding a constant `@sin` with the host's library) that Debug computes at
  run time. zm's `mulAdd` is ruled out (always `v0 * v1 + v2`). The gate itself is the TEMPORARY R1 of Nov 1,
  "removed once it has run". Waiting for the rest: the 27 robot_latent_kit_tests crashes through LLVM, and every
  root's compile time in LLVM Debug.
- Dec 6, 15:30: **Correction to 15:05 - the R1 failure is not Debug's.** Simon's `zig build test` (ReleaseSafe,
  LLVM) fails it too, with the same value (320240922529971571, 0x0471b96c1df13d73), where the 13:2x ReleaseSafe run
  passed. The cause: `src/tests/fixtures/robot/geno.xml` was rewritten at 14:02 by robot_geno.zig's R8a test, which
  rebuilds Geno's model (`writeSymmetricModel`) and rewrites the fixture when it differs, failing once ("review the
  diff and run again"). Since the Zig update the model's printed numbers differ in their last digits - eight lines:
  three inertias (3.345195e-2 to 3.345194e-2), a capsule's ends (0.053081 to 0.053080), a foot's quaternion (0.6621741
  to 0.6621740) - so Geno's 200-step fingerprint moved for every mode and backend; the humanoid's did not. The 15:05
  readings (an undefined read, constant folding) are withdrawn. What is left to decide, Simon's: drop the R1 gate - its
  own comment calls it TEMPORARY, "removed once it has run", and a bit-exact gate breaks at every toolchain update - or
  record Geno's new value. Step 6's tail (LLVM Debug's compile times) was not captured.
- Dec 6, 15:40: **R1's Geno value recorded again** (Simon: "Record the new value"): src/robotgpu_tests.zig's R1 gate
  now expects 0x0471b96c1df13d73 for Geno (320240922529971571, what every mode found after R8a rewrote geno.xml), the
  humanoid's Oct 31 value unchanged; the gate's comment says why (the Zig update's last digits). fmt, ast-check and the
  60 rules clean. To see: `zig build test-robotgpu_tests -Dtest-filter="R1 gate"`, then `zig build test` green.
- Dec 6, 15:45: **R1 seen to pass** with Geno's new value (`zig build test-robotgpu_tests -Dtest-filter="R1 gate"`).
  Next: step 7, `zig build test` whole; then step 8, S2b's four `*-verify` checks with `dag-check`, `dag-report` and
  `doc-sync`; then robot_tests' compile time in Debug through LLVM, the column the quick tier's build choice needs.
- Dec 6, 18:00: **`zig build test` seen green whole** (Simon: "It passed"): the quick tier with R1's new value. Only
  robotgpu_tests' run was new - the 15:25 run had failed R1 alone, and build.zig is unchanged since 15:20. Next: step 8,
  `zig build shadowmap-sw-verify cel-shading-verify shader-effects-verify hybrid-render-verify dag-check dag-report
  doc-sync` - S2b's four checks, never run since S2b was written (Nov 22) and never on today's Zig: four native
  ReleaseFast programs through LLVM, each importing zimr whole. Only `dag-report` prints on a pass, by design.
- Dec 6, 18:20: **Step 8 green, checked from the cache** (Simon: "check yourself"; a `zig build` of mine was
  refused by the auto-mode check, as the no-compiling rule wants). Simon's 18:09 build compiled S2b's four
  `*-verify` programs on today's Zig and wrote their pictures; run again from .zig-cache, each exits 0 and prints
  nothing (0.3-0.45 s) and writes pictures byte-identical to his (cel 480x360, the effects' sheet 1320x160, hybrid
  320x220, the two 8x8 corners), and each picture is what its check asserts. `dag-check` 0 and silent; `dag-report`
  34 lines (148 modules, 726 edges, no cycle); `doc-sync` 0 drifted (robots.html 8,287 lines checked, the mocap
  tutorial 26,996). Found on the way: the effects check renders and asserts five effects, spotlight the fifth,
  where its header and build.zig's comment name four.
  **Section 9a's missing column, read from the cache** - a compile's output folder is made when it starts and its
  binary written when it ends (checked against two `--summary` readings: robot_tests 11:20 in ReleaseSafe, 12 s on
  Zig's own backend). robot_tests, compiled seven times today in ReleaseSafe: 310-680 s each; in Debug through
  LLVM (step 6) 63 s; on Zig's own backend 12 s. robot_lab: 135-319 s, 31 s, 5 s. The engine's binary is
  ReleaseSafe in every mode (`test_mod`) and compiled nine times today, 235-438 s each. The runs, from the times
  files: robot_tests' 845 tests take 81.7 s in ReleaseSafe, its longest shard 19.1 s; in Debug through LLVM
  1,010 s, its longest shard 195 s - five tests over 40 s (the kinematic flow 166 s, the weighted PCA 122 s, the
  recovery probe's returns 62 s, the resident's projected statistics 49 s, the dance agent's parts 42 s), each
  9-16 times its ReleaseSafe time. So a robot change costs 5.5-11.5 minutes to its first result in ReleaseSafe and
  about 4.3 in Debug through LLVM - under 2 once those five are trimmed (T2b), section 9c's budget. Step 7's
  `zig build test` was not quick, as I had said it would be: other sessions' edits since 15:25 recompiled
  robot_tests, robot_lab and the engine's binary. Open, Simon's: D11, the quick tier's build.
- Dec 6, 18:45: **The own backend's crashes, understood** (Simon: "I would like to understand the nature of the
  miscompilation. Maybe there is a way to setup our side in such a way that we can workaround the problem"). Read
  without compiling: step 5's own-backend binaries run from .zig-cache, under LLDB (Zed's CodeLLDB), and the .exe
  scanned. robotgpu_tests' fourth test panics `index out of bounds: index 9, len 0`, the kit's (in the union's
  binary) `index 19, len 0` - the same bug. The CPU twin's arenas are one static global, `pub var B: Buffers =
  undefined` (kompute.zig:821; 27,000,832 bytes for robotgpu's tests, written into the .exe as 0xAA - why the
  own-backend robot_tests.exe is 755 MB). `CpuTwin.init` passes two whole arenas to `pack` as slices, `pack(model,
  layout, &g.B.model_u, &g.B.model_f)` (robotgpu.zig:9424; also :9425 and :9393): a compile-time pointer coerced
  to `[]u32` makes a compile-time slice, `{&g.B.model_u, 65536}`, which Zig's own backend stores as a 16-byte
  constant in .rdata and loads at the call - with its pointer written and its length 0. All four such constants in
  the binary (`model_u` three times, `model_f` once) hold the right address and length 0; none holds its length.
  `pack` gets an empty arena, and its first table slice panics. Plain pointers into the arenas are right on
  Windows (`@memset(&g.B.world_f, 0)`, every `(comptime g.bind(arena))[i]`). On Linux the same family hit the
  pointers (Nov 17: `&g.B.world_f` kept 4 of its 8 bytes) and the compiler itself (Dec 2: `*[262144]f32 ...: 8 !=
  4`, a pointer to model_f's array, then SEGV). LLVM compiles the same code right. Workarounds, for Simon: (1)
  the three whole-arena slices built at run time - a helper taking the arena's pointer as a run-time parameter -
  seen in seconds with `zig build test-robotgpu_tests -Dtest-optimize=Debug -Dtest-llvm=false`; (2) `B` given a
  zero initializer, an unproven one-line experiment; (3) LLVM for the twin's roots, today's rule (robot_tests 63 s
  against 12 s); (4) a small reproduction for Zig, and a canary for when an update fixes it. If (1) clears the 52,
  D11 gains Debug on Zig's own backend - and `--watch -fincremental` for the robot family on Windows.
- Dec 6, 19:20: **Workaround (1) written** (Simon: "Yes, add it"): `robotgpu.wholeArena(arena, buffers)`
  (src/robotgpu.zig, after `ArenaElement`) - an arena of `buffers`, whole, as a slice made at run time from its
  pointer parameter - at every whole-arena slice of the twin: `CpuTwin`'s `writeJudgementWeights`, `pack` and
  `packClips` (`model_u`, `model_f`), robotgpu_tests' `expectPackedTables` and `expectPackedConstants`, and
  robot_latent_kit_tests' two `world_f`s (:5052, :10171). Its doc says when it can go: when the own backend's
  run passes with `&g.B.model_u` back in `pack`. Left as it was: robot_track_resident_tests' `&zn_mlp.g.B.acts`
  and `.dacts` (:3921) - another module's arenas, not among step 5's crashes. fmt, ast-check and the 60 rules
  clean (the planted copy flagged). To see: `zig build test-robotgpu_tests test-robot_tests -Dtest-optimize=Debug
  -Dtest-llvm=false --summary new` - robotgpu_tests 36 of 36 where 25 crashed, the union without the kit's 27.
- Dec 6, 19:44: **Own backend, first run with `wholeArena`** (Simon's `zig build test-robotgpu_tests
  test-robot_tests -Dtest-optimize=Debug -Dtest-llvm=false --summary new`): robotgpu_tests 33 pass, 3 crash, where
  25 crashed - the three "packed and read back through the accessors" tests (KUKA, humanoid, Geno), `len 0` again.
  Their `expectPacked` took an alias first, `const twin: *robotgpu.Buffers = &robotgpu.g.B;`, then passed
  `&twin.model_u` and `&twin.model_f` to `pack` - as compile-time-known as `&robotgpu.g.B.model_u`, and missed by
  a search for `g.B.<field>`. Now `robotgpu.wholeArena(.model_u, twin)` and `(.model_f, twin)`
  (src/robotgpu_tests.zig:749). The tree's other alias of a `g.B` (:511) only zeroes two arenas through pointers
  and indexes them at run time - right on Windows, its test passes. fmt, ast-check, the 60 rules clean. The
  union's part of the run was still going.
- Dec 6, 19:48: **The union on the own backend, no crash** (Simon: "Check yourself" - read from the cache:
  the runner writes its times when a process exits, 0 ns for every test an earlier process ran, so a crash leaves
  a run of leading zeros). Before `wholeArena` (step 5, 14:36) every one of the union's 16 shards had about 34
  leading zeros, six or seven of them the kit's; now (Simon's run, 19:42 to 19:47:50) all 16 have none - all 845
  tests run in one process each, the kit's included. Compiled by Zig's own backend: robot_tests 10 s,
  robotgpu_tests 1 s (LLVM Debug: 63 s and 10 s). Its tests run a quarter slower than LLVM Debug's: per test a
  median of 1.24 times (the middle half 1.07 to 1.48), 1,033 s against 867 s over the 686 timed in both; the
  longest shard 266 s (the kinematic flow 207 s against 166 s). Not seen from the cache: whether a test failed
  without crashing. Next: Simon's rerun with `--summary all` - robotgpu_tests rebuilt with :749, the union's 16
  runs `cached` if they passed. geno.xml untouched (R8a found nothing to rewrite).
- Dec 6, 19:57: **All green on Zig's own backend** (Simon: "all green", the rerun with `--summary all`):
  robotgpu_tests 36 of 36 with `wholeArena` at :749 - R1's bit-exact fingerprints included - and the union's 16
  runs passed. So on Windows the own backend now runs every robot test, the twin's and the kit's included, in
  Debug: robot_tests compiled in 10 s. On Linux untried since: there it broke pointer constants too (Nov 17) and
  crashed compiling the union (Dec 2), so the sandbox's loop keeps LLVM. D11 now has its fourth option measured.
- Dec 6, 20:02: **D11 decided and wired** (Simon: "Own backend"). build.zig: `-Dtest-optimize` defaults to
  Debug, to ReleaseSafe under `-Dslow-tests` (`default_fast_optimize`); `-Dtest-llvm`, when not given, is
  `fastTestsLlvm`'s - Zig's own backend for Debug on x86-64 Windows, LLVM for Debug elsewhere, Zig's choice
  (LLVM) for a release mode; the slow twins build from `slow_twin_wiring`, ReleaseSafe unless `-Dtest-optimize`
  names a mode. An explicit `-Dtest-optimize` or `-Dtest-llvm` still wins. The options' descriptions, the kit
  gate's comment ("run in test-fast") and claude.md's ReleaseSafe section (the engine's binary; the fast tier
  Debug since today) follow. To see: `zig build test` - the fast roots compiled on the own backend in seconds,
  the engine's binary in ReleaseSafe as before - then `zig build test-times` for the table in the new mode.
- Dec 6, 20:07: **D11's first configure failed - mine.** Simon's `zig build run`: "build.zig:5538:41: error: no
  field named 'Debug' in enum 'lang.Optimize'". On dev.1452 `std.builtin.OptimizeMode` is `std.lang.Optimize`,
  fields `debug, safe, fast, small`; `Debug` and its kin are deprecated declarations, reached as decl literals only
  where a result type exists - build.zig's `.optimize = .Debug` - and `fastTestsLlvm`'s `optimize == .Debug` has
  none. ast-check and lint cannot see it; the std source could have. Line 5538 reads `optimize == .debug` since
  20:03:40 (fixed in the tree, not by this session); nothing else of D11's compares the enum. Not run yet in the new
  mode: no test binary built since 19:55. Running instead: `zig build test-everything` (since 19:59:27, configured
  before D11) and `zig build serve-only`.
- Dec 6, 20:20: **The first full `test-everything`, as the cache saw it** (Simon's, 19:59:27 to 20:19:29,
  configured before D11). It compiled 356 programs: the Windows build of every example (10-25 s each), the night
  trainer - the longest, 466 s ReleaseSafe - `geno_train` 40 s, `track_train` 33 s, `shadowmap_sw_verify` 38 s.
  It compiled no slow twin and wrote no times file: the 35 `(slow tests)` runs never ran - a failed step they
  wait on, or the run stopped first. Not seen from the cache: its summary and any failure - asked of Simon. Other
  builds meanwhile: another `zig build test` (filtered, 20:14:56) compiled robot_tests on the own backend in 12 s
  and robot_lab in 15 s - D11's default at work - and a `zig build run` (20:17:09).
- Dec 6, 20:35: **D11 seen green** (Simon's `zig build test test-times`, pasted; the table prints only after every
  fast run it reads passed, and no error before it). The quick tier in Debug, the fast roots on Zig's own backend:
  4,968 tests in 67 processes, 1,553.7 s of tests. robot_tests 848 tests in 16 shards, 1,399.3 s, the longest
  shard 259.8 s - the quick tier's wall now; then codecs 42.7 s and sound 27.6 s in one process each, the engine's
  binary (ReleaseSafe) 24.8 s over 16, robotgpu_tests 24.0 s, zimrnum 18.8 s. Over the 1 s budget: 161 tests,
  1,460.4 s between them. Over 60 s: the kinematic flow 236.4 s, the weighted PCA 130.9 s (both gpu_learn_tests),
  the resident's projected statistics 87.8 s, the dance agent's parts 80.9 s, the recovery probe's returns 71.0 s
  - 607 s, 42 % of it; then the chunk code 36.8 s, `track.judge` 35.2 s, the pose autoencoder 25.5 s,
  `judgePolicy` 25.4 s, the push counting 23.1 s, the two-hand mixer session 22.8 s. Next: T2b, slowest first.
- Dec 6, 20:40: **T2b begun, test by test, made smaller** (Simon: "Shrink each"). First the kinematic flow
  (gpu_learn_tests, 236.4 s in Debug on the own backend, 12.6 s ReleaseSafe): its training is nine tenths of its
  work - each update multiplies the 677 x 329 output layer by every row, about 6.7 G multiply-adds in 150 updates
  of 64 rows, against about 0.7 G for its two rollout runs (3 x 120 frames, 4 Euler steps a frame). Now 60 updates
  of 16 rows, a tenth of the training, and rollouts of 30 frames: the checks unchanged - the first ten updates'
  loss near twice the spreads' squares, the last ten under 0.75 of them (it was a third at 150 x 64), the first
  eight frames against the host's sampler within 1e-4, every frame in range, the sampler alone frame for frame,
  the decode. `-Dtest-report` prints the two loss averages, for the comment's new numbers. fmt, ast-check, the 60
  rules clean. To see: `zig build test-gpu_learn_tests -Dtest-filter="kinematic flow learns" -Dtest-report
  --summary all`.
- Dec 6, 20:49: **The kinematic flow: 236.4 s to 27 s**, green (Simon's run: `run test gpu_learn_tests 9/16 1 pass
  27s`, the root compiled in 8 s on the own backend). The built binary run again with the filter printed the loss
  at 60 updates of 16 rows: 6.04 a number over the first ten, 3.21 over the last - nearly half gone, the check's
  0.75 met at 0.53; in the comment now. NEXT, THE WEIGHTED PCA (130.9 s), and it does not shrink: its time is
  `zn.eigh`, cyclic Jacobi on the covariance of the walk's moving numbers (about 300 of the pose's 329), twice -
  the test's full-rank `PrincipalAxes.ofFrames`, and the autoencoder's own in `upload` (character_flow_kit.zig:
  1449) - and n is the pose's, not the test's: its frames (600) cost little. Every element `eigh` touches goes
  through the generic `a.at(&.{ i, j })` / `setAt` - a rank check, a bounds check per axis, an error to `try`;
  a rotation touches 12n, a sweep n^2/2 rotations: some 3 billion accesses in the two, 40-50 ns each in Debug.
  zimrnum's `at2`/`setAt2` (rank 2, no error, the stride arithmetic alone) were made for this (claude.md, "catch
  unreachable IS GONE"); `eigh` checks rank 2 and the shapes at its top, so the arithmetic, and the result, would
  be the same. Asked of Simon.
- Dec 6, 21:02: **`zn.eigh` through `at2`/`setAt2`** (Simon: "Yes, speed it up"; src/zimrnum.zig, `eigh`): its 19
  generic accesses - the Frobenius norm, the identity, the off-diagonal sum, the rotation's angle, the three loops
  of each rotation - now `a.at2(i, j)` / `a.setAt2(i, j, v)`, the same arithmetic in the same order; a paragraph
  on why in its doc. fmt, ast-check, the 60 rules clean (the planted copy flagged). Not run yet. THEN Simon: "This
  is worrying. Is there other such low hanging fruits for performance?" Two answers. (1) THE SAME PATTERN: 393
  generic accesses in zimrnum.zig, 253 of them in tests; 140 in 21 library functions - `eig` 29, `svd` 19, `qr` 9,
  `hessenberg` 7, `matmulNT`/`matmulTN` (their innermost product), `outer`, `conv2d`, `pool2d`, `softmaxBackward`,
  `logSoftmaxRows`, `cumsum`, `solveTriangular` and more; zimrrl's one, `cartpoleStepBatch`, is ten a row. Outside
  zimrnum none is called on a slow robot test's path (zimrrl's `svd` and the GPU conformance check only): a
  mechanical sweep for zimrnum's own sake, not the suite's. (2) WHERE THE OTHER SLOW TESTS GO, sampled - LLDB's
  Python stopping the LLVM Debug union binary of step 6 every 2 s, its PDB through `pdb_void_workaround`, every
  thread's stack tallied (scratchpad prof/sampler.py): the resident's projected statistics, 19 samples, all in
  `trainWorld`, 17 in the kit twin's dense kernels (`blockedProduct`, `dense_fwd_tiled`, `dense_bwd_w_tiled`,
  `muon_matmul_tiled`); the dance agent's parts, the BMPC planner's networks on zimrnum (`matmulColumns` - already
  vectorised, direct slices - `softmaxRows`, `exp_f32`, `layerNormRows`); the recovery probe's returns, robot.zig's
  physics (`solveNewton`, `choleskyFactor`, `solveLdl`); `track.judge`, the physics too, and a quarter of its
  samples in setup - `loadClip`, `retargetClip`, `ikStep`, each clip retargeted afresh. Real work, slow in Debug:
  no second accessor. The levers there are T2b's sizes, and perhaps a retargeted clip kept for a process's tests.
- Dec 6, 21:07: **`eigh` through `at2`, seen green and timed** (Simon: "It passed"; the times from the cache):
  the weighted PCA 130.9 s to 41.8 s, 3.1 times, as reckoned; zimrnum's 245 tests 17.9 s. In `eigh`'s doc now.
  Still over the 30 s a shard - its next lever, the rows as slices, is for later. Next in T2b: the resident's
  projected statistics (87.8 s).
- Dec 6, 21:08: **T2b, the resident's projected statistics** (87.8 s in Debug on the own backend): for each of the
  world model's three outputs it folds the statistics (cheap) and trains 96 updates, the last 16 batches' mean
  loss under the first 16's - 288 updates, every sample of the profile in them. Now 32 updates, 8 averaged, a
  third of the work; the shared `handKeptOptions` untouched. The check is the same - `last_mean < first_mean` -
  and `-Dtest-report` already prints both means. fmt, ast-check, the 60 rules clean. To see: `zig build
  test-robot_track_resident_tests -Dtest-filter="a projected state's statistics" -Dtest-report --summary all`.
- Dec 6, 21:12: **32 updates were too few** (Simon's run, failed as it should): the change's world-model loss
  0.4712 over its first 8 batches, 0.4927 over its last - no learning yet at a step of 2e-3, the batches' noise
  alone. The check stands; the count goes by measurement. The run's times: the change alone, init and 32 updates,
  5.4 s - so the two projected outputs, rolled 3 decisions on, are most of the 87.8 s. `handKeptOptions`' model is
  already small (hidden 32, 8 windows of 8): each update is the twin's kernels' real work, some 10 M multiply-adds.
  Now 64 updates, 16 averaged - two thirds - and under `-Dtest-report` the loss curve, the mean of every 8 updates,
  for each output: where learning begins says how many the check needs.
- Dec 6, 21:21: **T2b, the five over 60 s done - 607 s to 137 s**, each run here (Simon, 21:15: "you can now
  always run them" - claude runs the builds from now on; memory `no-compiling` rewritten). (3) The resident's
  projected statistics: 64 updates of 16 pass, 33 s (87.8). Its curves, the mean of every 8 updates - the change
  0.471 0.609 0.431 0.493 0.435 0.442 0.413 0.411; the projected state 0.367 0.479 0.376 0.384 0.377 0.360 0.363
  0.325; at its own pace 0.351 0.439 0.321 0.327 0.288 0.280 0.300 0.270 - all rise over updates 8-15 and come down
  slowly; 64 is where all three end below where they began (at 48 the projected state's last 16 are 0.369), so
  fewer would pass on the rise alone. In the comment, and `-Dtest-report` keeps printing the curve. (4) The dance
  agent's parts: 2 planned decisions where 8 were - every update outside pretraining trains the policy
  (robot_bmpc.zig), so two policy updates still - 16 s (80.9); robot_bmpc_dance has no `test-` step of its own,
  run through `test-robot_tests`. (5) The recovery probe's returns: its band table under `-Dtest-report` showed one
  return in 144 pushes, at 2 m/s pushed left, none at 3 or 4 m/s - those two speeds dropped, 48 pushes, the same
  return (rate 2.3999522, jerk 379.5532): 19 s (71.0). fmt, ast-check, the 60 rules clean on each.
- Dec 6, 21:26: **The quick tier after T2b's five** (`zig build test test-times`, run here, 21:21:47 to 21:26:00):
  4,365 tests passed but one, 243 skipped. The one: robot_lab's `startVerdict: a trainer that aborts ... (E11)`,
  failed in robot_lab's run and in the engine's binary (its `refAllDecls` reaches it) - another session's work in
  progress: robot_lab.zig written at 21:22:32, during the run, 25 lines uncommitted; that plan writes a step's
  test red first. So `test-times` printed nothing (its runs' failure); the table from the times files: robot_tests
  848 tests, 755.9 s (1,399.3 before), its longest shard 88.1 s (259.8); codecs 50.3 s in one process, sound 33.2,
  robotgpu_tests 25.4, zimrnum 23.1, the engine's binary 19.9 s over 16 - every core busy, so each a little above
  its solo time. The slowest tests now: the resident's statistics 43.2 s, the weighted PCA 37.6, the two-hand mixer
  session 27.8, the chunk code 27.8, `track.judge` 26.5, the recovery probe 25.9, the kinematic flow 24.8. The
  robot union done at 21:24:29; the last to finish, at 21:26:00, the engine's binary - ReleaseSafe through LLVM,
  recompiled because a file it reaches changed: the quick tier's long pole now, D11's "measured next".
- Dec 8, 08:39: **The engine's binary on the own backend too** (Simon: "Yes, try it"). build.zig: where its
  binary is made, `test_mod.optimize = fast_tests_optimize` - before `addTest`, which names the step by it - and
  `t.use_llvm = fastTestsLlvm(...)`; its module is made before the fast tier's options are read, so set there (the
  old "ReleaseSafe, NOT Debug" comment kept, marked as history). Checked in the std source first: `Module.optimize`
  and `Compile.use_llvm` are plain fields, and `Compile.create` reads the mode for the step's name. fmt, ast-check,
  the 60 rules clean. `zig build test test-times`, run here (08:35:36 to 08:38:10, beside another session's
  `flow-judge -j2`): GREEN, 4,970 tests (the E11 test green by then). The engine's binary compiled in 11 s (233 s
  ReleaseSafe), robot_tests in 15 s; the engine's 2,528 tests 194.6 s in Debug over 16 shards, the longest 40.0 s
  (19.9 s and 5.4 s ReleaseSafe). The whole tier about 2.5 minutes where the last took 4 min 13 s. Its longest:
  robot_tests' shard 92.3 s, codecs 50.3 s in one process, the engine's 40.0 s, sound 33.2 s. Over the 1 s budget
  193 tests, 1,046 s between them. The engine's slowest are other roots' tests it reaches by `refAllDecls` and runs
  again: the mixer's two-hand session 27.9 s (and 27.9 s in sound's binary), the FBX test 16.8 s (17.8 s in
  codecs'), vorbis 8.4 s - leaving out `sound.` and `codecs.` lost 53 tests on Dec 6, so a dedup needs the owners
  to reach those tests first. Also: Simon committed the Dec 6 work at 18:33 and 21:06 (`fastTestsLlvm`, D11 in
  HEAD); uncommitted since: `eigh`, T2b's tests, this.
- Dec 9, 10:53: **The quick tier, measured first** (`zig build test test-times`, run here, 10:51:37 to 10:53:59, the
  machine otherwise idle): GREEN, 5,005 tests, 2 min 22 s. robot_tests 857 tests, 697.6 s over 16 shards, the longest
  78.4 s; the engine's binary 2,537 tests, 168.1 s, its longest shard 26.6 s; codecs 37.8 s, sound 26.9 s, zimrnum
  23.1 s, robotgpu_tests 21.2 s, each in one process. Over the 1 s budget 180 tests, 876.7 s between them (193 and
  1,046 s on Dec 8). The slowest: the weighted PCA 35.6 s, the resident's projected statistics 35.3 s, `track.judge`
  27.8 s, the chunk code 25.9 s, the mixer's two-hand session 23.3 s (and 22.2 s again in the engine's binary), the
  recovery probe's returns 19.9 s, the dance agent's parts 19.7 s, the kinematic flow 19.6 s. Robot_tests' shard 4
  the long pole: the weighted PCA and the dance agent's parts in it.
- Dec 9, 11:12: **T2b, the weighted PCA - 29 s to 2 s alone** (`zig build test-gpu_learn_tests -Dtest-filter="weighted
  PCA"`): its time was `eigh`'s, two cyclic Jacobi solves over 300-odd moving numbers, every touch an `at2` call.
  `eigh` now walks the dense storage: its rows as slices (`rotateRows`), its columns in place a row apart, the
  rotations so far kept as rows - the transpose of `vectors`, turned back once at the end (`transposeSquare`); a
  strided view is `UnsupportedShape` (every caller passes dense tensors, `alloc` or `fromSlice`). Same arithmetic in
  the same order: seen bit for bit against the `at2` version - a temporary test, both on random symmetric matrices of
  1, 2, 7, 40 and 150, the matrix, the vectors and the values compared as bytes - and the transpose left out failed
  it on its own line (`VectorsDiffer`); the temporary test then removed. zimrnum's 245 tests green, 15 s; the 60
  rules clean.
- Dec 9, 11:14: **T2b, `track.judge`'s two counts - 17 s to 11 s alone** (`zig build test-robot_ppo_track_tests
  -Dtest-filter="track.judge: its falls" -Dtest-report`): the test stepped its two hand fleets the clip's 300
  decisions whatever; the judge stops once every start's first episode has ended (`Judging.advance`), and now the
  hand fleets do too - nothing after is read. The same report before and after: 10 starts, 8 fell, 2 reached the
  end, 9 lost the reference, all 9 before falling. Its remaining time: setup (the walk retargeted afresh) and the
  three fleets' physics.
- Dec 9, 11:31: **T2b, the kit twin's blocked products - four training tests 68 s to 23 s alone**. The Dec 6 samples
  put the resident's projected statistics in the twin's dense kernels; the chunk code, the kinematic flow and the pose
  autoencoder train on the same. The twin's CPU path of `blockedProduct` (zn_mlp.zig; a device takes the other branch,
  unchanged) read a row's number of A and a column's of B for every sum at every inner index - 128 reads for a lane's
  64 sums. Now, at each inner index, each row's number once and each column's once, a row's number times a run of four
  columns added at once, in the inner indices' order as before: the same sums, the same bits. A row past the output
  is skipped, a run all past it too, and a lane with no sum in the output reads nothing - a small layer leaves most of
  a 64 x 64 block's lanes idle, where the old path cost nothing either. Alone, before and after: the chunk code 16 s to
  5, the kinematic flow 15 to 3, the pose autoencoder 9 to 2, the projected statistics 28 to 13. Seen: the blocked
  products' test (each kernel against the untiled one, every number to the bit, edge blocks and strided inputs)
  green; the same products summed backwards - the last bits only - failed it on its own forward comparison (first
  difference at index 1), then the file restored; `test-zimrnum-fit` (zimrnum_fit's job against the twin, bit for
  bit) green; the 60 rules clean.
- Dec 9, 11:34: **T2b, Newton's Hessian and the Cholesky factor walk rows as slices** (robot.zig): each active row's
  outer product added along a row of H, each Cholesky sum over two rows' first numbers, the forward substitution's
  row - the same products in the same order, so the backward's factor stays the forward's to the bit and robotgpu's
  twin still factors with this very function. A small part of the physics: alone, the recovery probe's returns 16 s
  to 14, `judgePolicy`'s zero weights 11 s to 11 - the rest of a step is elsewhere. robot's 206 tests green (3 s),
  robotgpu_tests' 36 green (15 s, its device tests against the twin among them), the 60 rules clean.
- Dec 9, 11:38: **T2b, the mixer's soak - 18 s to 12 s alone** (`zig build test-fast -Dfast-root=src/sound.zig
  -Dtest-filter="a long two-hand session"`): it renders its minutes of play to pass 2^24 frames, about 5.8 minutes,
  where a frame count kept in an `f32` would start to round; seven minutes are 20,160,000 frames, 1.2 x 2^24, past
  it by more than a minute (ten before). It ran twice in the quick tier, in sound's binary and in the engine's.
- Dec 9, 11:40: **T3-adjacent, the engine binary's repeats, measured - proposed, not cut** (I3; the times files of
  the 10:51 run, scratchpad `repeats.py`): the engine's binary ran 98 tests named `sound.*`, 27.7 s, and sound's own
  root runs every one of them - leaving `sound.` out of the engine's binary drops nothing. It ran 171 named
  `codecs.*`, 47.9 s: 131 its own root runs too, all of that time; 40 only the engine's binary runs - `codecs.png` 13,
  `.rectpack` 11, `.code_point` 7, `.jpeg` 4, `.obj` 3, `.gif` 2 - in no measurable time. PROPOSED: (1)
  `.skip_prefixes = &.{"sound."}` for the engine's run (build.zig, `engine_run_wiring`), its comment saying why;
  (2) codecs' root reaching those six files' tests first, then `codecs.` left out too - together some 75 s of the
  tier's CPU, and the FBX test's 14 s and vorbis's off the engine's longest shards.
- Dec 9, 11:39: **The quick tier after the day's T2b** (`zig build test test-times`, run here, 11:37:20 to 11:39:27,
  idle machine, every changed root recompiled): GREEN, 5,005 tests, 2 min 7 s (2 min 22 s at 10:53). Its tests'
  time 761.1 s in all (989.1 s): robot_tests 494.0 s (697.6), its longest shard 54.8 s (78.4); sound 17.4 s (26.9);
  zimrnum 16.3 s (23.1); robotgpu_tests 15.8 s (21.2); codecs 33.5 s; the engine's binary 171.6 s, its longest
  shard 24.1 s (26.6). Over the 1 s budget 178 tests, 653.2 s between them (876.7 s). The slowest now: the dance
  agent's parts 19.2 s (two planned decisions, the planner on zimrnum), the soak in the engine's binary 16.8 s and
  in sound's 14.1 s (proposed above), the projected statistics 16.2 s, `track.judge` 15.8 s, the recovery probe's
  returns 15.0 s, the FBX test 14.7 s in the engine's binary, `judgePolicy`'s zero weights 14.4 s - all under the
  machine's full load; alone each is about two thirds of that. Next in T2b: the dance agent's planner sizes, the
  physics tests' starts, the retargeted walk kept for a process's tests, and I3's proposal.
- Dec 9, 17:45: **Shards and the engine's duplicates** (Simon: "Duplicates and shards"), all run here.
  (1) SHARDS: codecs, sound, robotgpu_tests and zimrnum run as `-Dtest-shards` processes now (`long_in_debug`,
  beside the robot family and the lab): measured Dec 8 in one process, 50.3, 33.2, 25.4 and 23.1 s; spread, their
  longest process 15.7, 18.1, 19.5 and 7.7 s - each its slowest test (codecs' FBX, sound's two-hand session,
  robotgpu's world commanded by pose). (2) THE ENGINE's DUPLICATES: from every binary's last run, 923 of the
  engine's 2,543 tests ran elsewhere too, 149.8 s in Debug (robot_geno 36.4 s, robot_latent 22.9, sound 22.4,
  codecs 43.5 ...); only codecs and spv2wgsl had tests nothing else ran - the Dec 6 53: codecs' nested `png`,
  `gif`, `jpeg`, `rectpack`, `code_point`, `obj` (40) and spv2wgsl's `wgsl_check` (13). A namespace's tests run
  only where something refers to it: codecs.zig ends with `test { refAllDecls(@This()); }` (its `std.testing`
  alias beside the others), spv2wgsl.zig `test { _ = wgsl_check; }` after `wgsl_check`, as its submodules' are
  pulled in; and the engine's runs leave out every owned stem as every fast run does (`engine_skip_prefixes`,
  build.zig). `zig build test test-times` (17:42:33 to 17:44:54, nothing else running): GREEN; the engine's binary
  1,703 tests, 5.0 s in all, its longest shard 0.9 s (2,543, 154.5 s, 27.4 s); codecs' 222 (181), spv2wgsl's 83
  (69). NONE LOST: every binary's distinct test names from the times files, 3,821 before, 3,823 after - the two new
  the `test {}` blocks themselves (`codecs.test_0`, `spv2wgsl.test_1`). The tier 2 min 21 s; its longest process
  robot_tests' shard, 50.7 s. claude.md's "Other roots' tests rode along" says so, with the namespace rule.
- Dec 9, 20:50: **T2b continued - five more, one not cut** (Simon: "Yes, continue"), all run here before the night's
  training run (no build or test from 21:45). Times alone unless said; "under load" is the 17:42 tier's.
  (1) THE PPO TESTS' WALK (robot_ppo_track_tests' `Setup`): it retargeted 18 s of the walk, 1,080 frames, an IK solve
  each, for a window of frames 60 to 360 - 6.4 s of each of nine quick tests. Now up to the window's end and sixty
  frames past it, 420 (the 5 Hz smoothing reads six past a frame): the lost character 6.4 s to 3.4, `judgePolicy`'s
  zero weights 10.8 to 7.1, `track.judge` 9.3 to 6.2 - some 3 s off each of the nine. The clip stands on the median
  of the frames retargeted, so the window stands on those up to it; the judge's report the same as at 11:14 (10
  starts, 8 fell, 2 reached the end, 9 lost the reference, all before falling), the file's 124 tests green. The
  get-up's training chunk (`trainChunk`, `getup_first`) retargets 900 frames now, not 1,080 - its clip's grounding
  moves a little the same way. The walk KEPT PER PROCESS (11:39's idea) would save nothing while the tier shards:
  every Nth test to a process puts the file's tests in different processes.
  (2) THE DANCE AGENT's PARTS (robot_bmpc_dance): one planned decision, 13 frames - one policy update still, frame 12
  the first planned (`Schedule.at`): 19.0 s under load, 7.7 s alone.
  (3) THE FBX TEST (codecs, "the FBX of the same capture"): resampled at 2 frames a second, not 60 - the skeleton and
  frame 0 are all it compares: 15.5 s under load, 1.4 s.
  (4) THE RECOVERY PROBE (robot_latent_kit_tests): its counts from 4 starts, not 7 - the unpushed bands still keep 2
  of 4, the 3 m/s bands fall 4 of 4: 15.5 s under load, 6.1 s. Its returns from 6 starts, not 12: the one return
  (pushed left, 20 decisions, the action rate 2.4 = 0.04 x 60 as given) is at one of 10, 20 ... 60 - the other six,
  5, 15 ... 55, return none (run, then the half swapped): 22.1 s under load, 7.0 s. Not narrowed to the one start:
  six keep some room for another backend's rounding.
  (5) NOT CUT: robotgpu's world commanded by pose at 20 decisions failed its floor order - the ramp's bodies 9.08 mm
  from the tracker's, a held mean's 7.41; joints 2.4 degrees, 2.0 (at 40: 8.1 and 8.7 mm, 1.7 and 1.9 degrees). Back
  to 40, the reason in its comment.
  The five files: the 60 rules clean (a planted untyped local caught first), `zig fmt --check` clean.
  THE TIER: `zig build test test-times` (20:46:30 to 20:48:05, nothing else running): GREEN, 4,240 tests, 1 min
  35 s (2 min 21 s at 17:42). Its tests 558.4 s in all (688.3); robot_tests 437.6 s (553.6), its longest shard
  44.9 s (50.7); over the 1 s budget 136 tests, 474.7 s (604.4). The slowest now, under the machine's full load:
  robotgpu's world commanded by pose 16.6 s, the mixer's soak 15.7, the projected statistics 11.7, the dance agent
  11.3, the ways back from the clips 10.6, `judgePolicy`'s zero weights, `PolicyShow` and the returns 10.2 each.
  WHERE THE WALL IS NOW - the job slots, not one test (each run's times files, scratchpad `shard_schedule.py`):
  robot_tests' 16 shards start in waves behind the other binaries' processes - at 17:42, 9 at 17:43:14, 3 at
  17:43:44, 3 at 17:44:03, the last 50.7 s long and alone on the machine for its last 20 s (the tests' 688 s over 15
  slots is 46 s; the tier ran them in 113 s); at 20:46, 12 at 20:46:51 and 4 at 20:47:20, the last ending at 20:47:45.
- Dec 28: **`test-everything` ON SIMON's LAPTOP: four of its checks failed (12:17 to 12:48, 16,796 of 16,805 steps).**
  Each for a reason of its own.
  (1) `audio-page-test` asked for less than the page does since 2f57c30c (ed4a593f).
  (2) `smoke-test`: eleven pages kept memory (feea9f72); the test did not know 14 of the engine's 79 GPU verbs, and a
  page that stopped in its first call counted as passed (25da9c58).
  (3) `tripwires`: the WGSL scan walked `.zig-cache` and failed a shader that zimr no longer has. The build hands it
  its own now: `shaders-check` in `tripwires`, `kernels-check` in `test-everything` (06f3d191).
  (4) `template-check`: a compiler died, for want of memory as far as its crash report shows: 24 s later 45.8 of the
  51.4 GB that Windows could give out were taken, 30.3 of them by that run. A nested build is one step to this one,
  however many compilers it starts: from an empty cache the two at once ran 40 zig programs, which took 28.5 GB of a
  machine that has 16. They run one after the other now, each with a third of the processors: at most 9 programs and
  6.3 GB, 267 s for both.
  THE WHOLE FROM AN EMPTY CACHE IS GREEN with `-j8` (0cec021b, 18:22 to 19:16, 54 minutes), but it took Windows to 48.5
  of the 52.5 GB that it gives out there: a compiler takes 1.1 GB at the least, even for a program of ten lines, and
  `c2js-diff` started 16 at once whatever `-j` said. ON WINDOWS EVERY STEP THAT RUNS A COMPILER CLAIMS ITS MEMORY since
  then (`claimMemory`), and so do the shader optimizer's largest runs, 6.9 GB for each Vulkan module of the kit: the
  build runner starts only as many at once as the machine's memory holds, whatever `-j` says. `c2js-diff` runs as many
  cases as three fifths of it hold: 8 there instead of 16, in the same 66 s. Checked from an empty cache without `-j`:
  every tool, `c2js-diff`, the launcher and four of the largest examples pass in 382 s, with 22 GB at the most. The
  whole has not been run that way yet; the compiles of the green run, replayed on 16 processors from the times and the
  memory recorded beside it, hold 20 GB at the most under the claims and 42 GB without them.
  NOT ZIMR'S: `unable to load "<a file of std>": Unexpected`, now and then, in a compile that passes when it runs again.
  It comes only in programs that the Claude app starts on Windows. They see `AppData\Local` through a redirection, and
  Zig keeps its parsed files there. When several threads open files of that folder by name, Windows answers one opening
  in some 28,000 with INVALID_PARAMETER; the same call works a moment later, but Zig does not try twice. In 1.15 million
  openings from a terminal there was none, and none in 2.5 million in other folders (`C:\dev`, `Temp`). So an agent on
  that laptop builds from the app's Terminal panel, or runs the command again.
  THE SMOKE IS SPLIT BY PAGE: `smoke <page>`, a Run of its own on the wasm that the build makes. The pages run at once,
  a page that passed runs again only when it, its test or the test's logic changes, and the report names the page that
  failed. One process over all of them took 583 s, every time, after everything else had ended. `verify-imports` is
  the fixed `bridge_import_check` on each page (`tools/verify_imports.zig` compared names only: gone), and
  `smoke-install`, 3.5 GB of copies that nothing else read, is a step for a person, in no tier.
