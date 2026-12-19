# Numeric conversions: `_f32`, `_u32`, ..., `trunci` (Dec 19, 2026)

Agreed in chat on Dec 19 and started on Simon's go ("go ahead with the four steps in main"), with two conditions:
another session works in the same tree, so additions come first and the tree keeps compiling; and the lints stay
warnings - work in progress, reporting and never failing - "until we are very confident".

## Decisions

1. **The family.** `x` as the type in the name, scalar or vector (lane by lane):
   - `_f32 _f64` - a float target takes the NEAREST value, from an integer or from a float of any width (one rounding
     rule for both); a value past the range becomes inf.
   - `_u8 _u32 _u64 _usize _i32 _i64 _isize` - an integer target KEEPS the value: `@intCast`, checked in Debug and
     ReleaseSafe. Only an integer converts to an integer.
   - A float into an integer is never `_T`: it says how it rounds - `@trunc`/`@floor`/`@round`/`@ceil` where the type
     is inferred, `trunci`/`floori`/`roundi`/`ceili` where it is not. `_i32(2.7)` is a compile error naming them.
   - `zm.convert(T, x)` is the same rule for a type parameter. (`to` was the first name; zimrmath has parameters named
     `to`, which a file-scope `to` would clash with.)
   - The set is the types zimr actually casts to (Dec 19 count of `@as(T, @intCast(`: u32 221, usize 136, i32 131,
     isize 37, u64 27, i64 26, u8 25). No `c_int`/`c_uint` (no uses), no odd widths (`u5` shift amounts stay
     `@intCast`).
2. **Renames.** `float` -> `_f32`, `float64` -> `_f64`, `int(T, x)` -> `trunci(T, x)` (beside floori/roundi/ceili).
   Same results for every argument the old ones took; `_f32`/`_f64` also take floats.
3. **Plain functions, not `inline`.** The SPIR-V backend wraps inline calls in `if (X == X)` markers (zimrlint's
   `shader-inline-fn`), and zimrmath has no `inline` left. The cost: a call's result is run-time-known in a run-time
   scope even for a comptime argument, where `@as(usize, @intCast(n))` stays comptime-known - so a value that must be
   comptime takes `comptime _usize(n)`. In a type expression (`[_usize(n)]u8`) the call runs at compile time anyway.
   Each name is `pub const _f32 = Conversion(f32).of;` - one generic function per type - so a conversion costs ONE
   call of the compiler's branch budget, like the `float(n)` it replaces (the journal's "compile-time budget").
4. **Where the declaration names the type, the `@as` goes and the builtin stays**: `const n: u32 = @as(u32,
   @intCast(x));` becomes `const n: u32 = @intCast(x);`, not `_u32(x)` - the type written once. 112 sites had that
   shape.
5. **Lints, work in progress until Simon is confident**: `as-cast` (`@as(u32, @intCast(x))` -> `_u32(x)`,
   `@as(f32, @floatCast(x))` -> `_f32(x)`) and `renamed-zm` (old name -> new name, the binding included).
   `float-from-int` (already enforced) now fixes to `_f32(x)` and drops the `@as` in a declaration naming the type.

## Status

- **Step 1 - zimrmath additions: done.** The NUMERIC CONVERSIONS block above `int`/`float` (its test pins what each
  accepts and returns, with values from memory: 16_777_217 -> 16_777_216.0, 0.1 f64 -> 0.1 f32, 1e300 -> inf, a
  vector, 4_000_000_000 into i64); the header's vocabulary lines; `zm_gpu_probe.zig` runs `trunci`, `_u32` and
  `_f32` on vectors for SPIR-V. Mutation seen red: `trunci` rounding down gives -4 for -3.9.
- **Step 2 - the linter: done, rules not enabled.** `as-cast` and `renamed-zm` (work in progress) are in
  `rule_notes` and build.zig's `LintRule`, NOT in `zimr_lint_rules`: on, today, they would print about 5,000
  warnings on every lint run. The keyword list has the new names (bound once, used bare); a call to `_f32(..)`
  etc. is a type signal for `untyped-local`; `redundant-cast` knows `trunci`. Linter tests: 129 pass.
- **Step 3 - the sweep: done Dec 19, on Simon's approval of the exact command.** 336 files: 3,902 renames, 533 casts,
  643 bindings and `zm.` drops (the journal has what it hit and how each was fixed). Checked: the lint gate (every
  hard rule, whole tree), `check` (every test root and tool, 842 steps), `zm-gpu`, the unit tests of the touched
  roots outside the robot family (1066 pass, 12 skipped), the WGSL corpus (no regressions), and the four tutorials
  regenerated whose quotes the sweep changed. The other session's nine files followed the same day, and with the
  tree clean both rules are on as warnings (work in progress).
- **Step 4 - the old names go: done Dec 19, on Simon's word ("Ok do step 4").** `float`, `float64` and `int` are
  private empty stubs whose doc names `_f32`/`_f64`/`trunci` (the `mix`/`saturate` pattern: "'float' is not marked
  pub" lands the reader on the doc), pinned by zimrmath's stub test and by `features_test.zig`'s dead spellings;
  they left the keyword list, so `float`/`int` may name a local again. `as-cast` and `renamed-zm` are ordinary rules
  now - a finding fails the run. `renamed-zm` stays for code written before the rename (an app on zimr, a branch):
  `--fix` moves it.

## The sweep (step 3) and what follows it

Only the conversion rules, so no unrelated fix rides along; every file `git status` shows modified at that moment
is left out (the other session's work keeps the old names, which still compile), and `template/src` is added
(outside the lint scan, but it compiles against zimr):

    LINT=$(ls -t .zig-cache/o/*/zimrlint.exe | head -1)
    <zimr's lint file list, minus `git status` modified files, plus template/src/*.zig>
    $LINT --enable=as-cast,renamed-zm,float-from-int,no-qualified-zm,zig-fmt --fix <150 files at a time>

Each batch logs to its own file: native processes sharing one `>>` log overwrite each other's output.

Then, in order:
1. `zbuild --complete lint-check` (every hard rule) and `zbuild --complete check` (every test root and tool
   compiled), then the examples' typecheck; a conversion that had to stay comptime-known takes `comptime`.
2. `zbuild zm-gpu`, `test-zimrmath`, `test-zimrnum`; `tripwires` - the WGSL corpus notes renamed functions, and
   `corpus-refresh` pins them.
3. `zbuild doc-folds` for the tutorials' generated code; prose naming `zm.float`/`zm.int` by hand (rename
   identifiers, never prose: "A BLANKET RENAME DAMAGES PROSE").
4. zimrmath by hand: the old test `zm.float / zm.int / floori / roundi / ceili` and the `int<->float cast helpers`
   comment above `roundi`.
5. Put `.as_cast` and `.renamed_zm` in `zimr_lint_rules` - still work in progress: they warn on new code and on the
   files the sweep left out. HELD (Dec 19) while the other session has its 11 files open: they hold about 520 of the
   old spellings, so every lint run would print that many warnings, and `zig build lint-fix` - which applies a
   work-in-progress rule's fixes too, and which that session runs at the end of each turn - would rewrite its files
   mid-work. Once they are committed: sweep them the same way, then turn the rules on.

## Step 4 - when Simon is confident

- Convert the files the sweep left out (the other session's, once they are committed).
- Drop `work_in_progress` from both rules: a finding fails the run.
- `float`, `float64` and `int` become private teaching stubs (`fn float() void {}` with a doc naming `_f32` - a
  `pub const x = @compileError(...)` takes the test gate down through `refAllDecls`), leave the keyword list, and
  join `features_test.zig`'s dead spellings. `renamed-zm` can then go too.

## Journal

- **Dec 19.** Steps 1 and 2 landed and green (lint-check clean but for the other session's in-progress
  `robot_track.zig:5046`). The other session was told what changed and what is pending. The sweep's first attempt was
  held by the permission check; the dry run above replaced it.
- **Dec 19, the sweep (Simon approved the exact command).** 336 files: 3,902 renames, 533 casts, 643 bindings and `zm.`
  drops; no fix refused, no finding left. Left out, modified by the other session: robot.zig,
  robot_dynaflow_learner.zig, robot_dynaflow_tests.zig, robot_dynaflow_trainer.zig, robot_geno.zig, robot_lab.zig,
  robot_track.zig, robot_track_resident.zig, tools/geno_trainer.zig, examples/geno_lab/recipes/dynaflow_d21/ (and two
  tutorials). The other session was told before and after. The first compile found what a textual list does not
  follow: `src/gpu/zn_unary.zig` checks at comptime that every `zm.` name it calls is in its audited branch-free list,
  which named `float` - `_f32` and `_u32` joined it (both a comptime switch on the type and one builtin).
- **Dec 19, the compile-time budget.** The same compile found `sound.zig`'s Shepard table (12 pitch classes x 10
  partials, built at compile time) past Zig's default 1000 branches. Measured on a comptime loop of 490 conversions:
  `float64` fits; my first `_f64` did not, and neither did a one-call version, because a return type computed by a
  function (`Converted(...)`) and a check that calls a function (`LaneType`, `requireFloatLike`) run again on every
  call. Now each name is `Conversion(T).of` - one generic function per type, its return type written with builtins,
  its checks calling nothing - and costs one call, as `float64` did; `trunci` checks with builtins in a `comptime`
  block, as `int` did. sound.zig needed no change. `convert(T, x)` costs a little more (it goes through
  `Conversion(T)`); it is for generic code.
- **Dec 19, a field is not a use.** The next compile: `enum 'raster.DataType' has no member named 'float'`. A field
  written as a bare name (`enum { int, float }`) parses as an identifier - the type of a tuple-like field, which the
  compiler reads back as the field's name - so `renamed-zm` had renamed three field declarations whose uses
  (`.float`, enum literals) it rightly left alone: raster.zig's `DataType.int` and `.float`, ui.zig's
  `ColorEditDisplayFormat.float`. Restored by hand (`git diff` for a removed line that is only such a field found
  those three and no more); the rule skips tuple-like field names now (`markFieldNameIdentifiers`), with a test seen
  to fail without the guard. A field read only through `@tagName` would not have failed to compile - which is why the
  diff was searched rather than the compiler trusted.
- **Dec 19, every example built.** `check` reaches no example page (its graph walk finds none, on Windows or with
  `-Dplatform=web`), so `all-examples -Dplatform=web -Dmode=release` built them all: 11927 of 11940 steps. One real
  failure, the comptime loss of decision 3 in a shape the dry run could not show: `ui_shortcuts` computed an i32 from
  `@as(i32, @intCast(bindings.len))`, comptime-known, and passed it where an f32 goes - a comptime-known integer
  coerces to a float, a run-time one does not. Fixed where it happens: `.{ 24, _f32(status_y) }`, and the `as-cast`
  note says so. (The other failure, like two before it, was Zig failing to read one of its own std files -
  `unable to load "argon2.zig": Unexpected` - a different file each time, under parallel load: not this change.)
- **Dec 19, the rest.** Simon: "You can convert all files now. The other session is taking a break". Its nine files:
  504 renames, 22 casts, 29 bindings, nothing left, no field renamed; robots.html and robot-mocap-tutorial.html
  regenerated. The tree holds no old spelling, so the rules went into `zimr_lint_rules`, work in progress: silent
  today, a warning on new code that uses `float(`, `int(T,` or an `@as` cast. The other session was told.
- **Dec 19, step 4.** Simon: "Ok do step 4". A text search of every `.zig` file - the c2js corpus and the template
  included - found no use left. The stubs replace the old functions in place; the linter lost its special cases for
  the old names (the type signal, `redundant-cast`'s `int` - which had also caught std.Random's `random.int(u32)`,
  hence a `lint:off` in robot_track_resident.zig that now suppresses nothing - and `renamed-zm`'s reading of
  zimrmath's own identifiers, since zimrmath imports no zm). Both other sessions were told.
- **Dec 19, the last checks.** After step 4: the lint gate with both rules enforced, the linter's 130 tests, `check`,
  `zm-gpu` and zimrmath's tests all green; every example's web page built at least once since step 4 - the runs'
  only failures were Zig failing to read one of its own std files (`unable to load "...": Unexpected`, a different
  file each time and more often the more builds ran at once, three sessions sharing the machine) and, in the last
  run, other sessions' files caught mid-edit. Pushed by the robot session in 6c3dad60. Plan archived.
