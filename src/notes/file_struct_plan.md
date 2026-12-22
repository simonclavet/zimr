# No more file-as-struct: the plan

**Status:** v3, Dec 22, 2026 - **done, and in main since Dec 22 (be28fe90)**, on Simon's go ("snake_case for all six
files. And actually you can do it now"); `rename` is 9b798820, `wrap` is 76cbbe49, `guard` is 71873f01. Left: the change
to `claude.md`, which waits for Simon's word in the leader's chat (section 5, commit 4); this file then moves to
`archive/`. What was run: section 11.
**Asked by Simon, Dec 21:** zimr stops using the file-as-struct idiom, because he does not like it. It will be hard to
merge and will annoy the agents working on these files, so the plan is to be detailed and robust; it is implemented
at night, while no other agent has anything checked out.
**Worked by:** charlie2, in `C:\dev\zimr_charlie`, under Leader Alex robot.
**Studied at:** `f0b51bb9` (main = zimr_bob = zimr_charlie), Zig 0.18.0-dev.1829+2d368e17e.
**Its scripts,** in `src/notes/scripts/`: `unfile_struct.py` (the conversion), `root_field_scan.py` (the count).

## 1. In short

- **Six files use the idiom, out of 998.** No public name changes: `z.Canvas`, `z.WgpuGl`, `z.SwGl`, `Canvas.Options`
  stay as they are, so no example changes.
- **The conversion is a script.** What it wrote is what was committed, but for four signatures `lint-fix` splits over
  several lines. The same 4078 test names run before and after, and 45 pages drawn headless are byte-identical.
- **It lands as two commits, `rename` then `wrap`, never squashed.** Late work on the old files then merges with no
  conflict. Merged as one step it conflicts, and edits to `Canvas.zig` and `Sprite.zig` vanish from the folder without
  a word (section 6).
- **A lint rule keeps the idiom out afterwards.**
- **It took an evening, not a night:** the whole quick suite runs in 2 min 45 s here.

## 2. What there is

A file-struct is a `.zig` file with fields at its top level, so that `@import("Canvas.zig")` is itself the type:

```zig
//! lint:alias Sprite
const Sprite = @This();

id: u64,
image: Image,

pub fn deinit(self: *Sprite, gpa: Allocator) void { ... }
```

It becomes a file that holds the type:

```zig
//! lint:alias sprite
pub const Sprite = struct {
    id: u64,
    image: Image,

    pub fn deinit(self: *Sprite, gpa: Allocator) void { ... }
};
```

and `const Sprite = @import("Sprite.zig");` becomes `const Sprite = @import("sprite.zig").Sprite;`.

| Today | Becomes | Lines | Fields | Worth knowing |
|---|---|---|---|---|
| `src/BindGroupCache.zig` | `bind_group_cache.zig` | 182 | 3 | public `Key` stays nested; the tests name it `BindGroupCache.Key` |
| `src/Canvas.zig` | `canvas.zig` | 508 | 9 | **only the case changes**; public `Options` stays nested |
| `src/FramePacer.zig` | `frame_pacer.zig` | 74 | 1 | two comments re-wrapped at 120 columns |
| `src/Sprite.zig` | `sprite.zig` | 46 | 2 | **only the case changes**; `var next_id` stays at file scope |
| `src/SwAdapter.zig` | `sw_adapter.zig` | 307 | 1 | public `BlendMode` stays nested; exported as `z.SwGl` |
| `src/WgpuGl.zig` | `wgpu_gl.zig` | 1324 | 17 | three `lint:off unused-global` notes go: they existed only because of the idiom |

`root_field_scan.py` finds the same six on HEAD, on `origin/zimr_bob` and on `origin/claude/gallant-cannon-0wcqm4`.

**What each file keeps at file scope:** its imports, the helpers written above the `@This()` line, and its tests.
Everything from that line to the tests goes inside the struct, in the same order.

**Not this idiom, left alone:** `@This()` naming a file that has no fields - `const zimrnum = @This();`
(zimrnum.zig:81), `const build_zig = @This();` (build.zig:4540), `kernel_namespace` (robotgpu.zig:11733) and the
`k.Ctx(@This())` of the compute kernels. Those files are namespaces, not structs, and the last two are the leader's.

## 3. Decisions

Simon answered D1 and said to start. D2 and D3 were not put to him: they follow the recommendation, each in a commit
that can be taken back alone.

| | Question | Recommended | Answer |
|---|---|---|---|
| D1 | What are the files called? | snake_case, all six | **(a) snake_case, all six** - Simon, Dec 21 |
| D2 | Does a lint rule forbid the idiom from now on? | yes | yes, as recommended; not asked |
| D3 | How does the cheatsheet keep the methods of these types? | (a) the type a file is named after gets a section | (a), as recommended; not asked |
| D4 | Which night, and who lands it? | the first night with no training; the leader moves main | **now** - Simon, Dec 21; the leader moves main |

The scope is the six files; the namespaces of section 2 stay.

**D1 - the names.**
- (a) **snake_case, all six (recommended).** It is how the tree already names a file that holds a type:
  `renderer_2d.zig` holds `Renderer2D`, `wgpu_texture.zig` holds `WgpuTexture`. A TitleCase file name is Zig's sign for
  a file-struct, so keeping one would announce what is no longer there. Cost: `canvas.zig` and `sprite.zig` differ from
  the old names by case alone, which Windows treats as the same file; section 6 is written around that.
- (b) Keep the TitleCase names, wrap only. The easiest merge: one commit, nothing moves. The tree keeps six names that
  say "file-struct" and are not.
- (c) snake_case, but other words for the two (`drawing_canvas.zig`, `sprite_image.zig`). No case-only rename; two names
  that say more than the type does, for a danger that lasts one night.

**D2 - the lint rule.** `file-as-struct`: any field at a file's top level is a finding, "put the fields in a
`pub const X = struct { ... };`". It is about twenty lines beside the other rules in `tools/zimrlint.zig`, with one test
that fires and one that stays quiet, and one line in build.zig's `zimr_lint_rules` (:264). Without it the idiom comes
back with the next agent: it is ordinary Zig, and `claude.md` recommended it until now.

**D3 - the cheatsheet.** Today `z.BindGroupCache`, `z.Canvas`, `z.Sprite`, `z.SwGl` and `z.WgpuGl` each open a section
listing their methods, because the export is a whole file (`namespaceOf`, tools/cheatsheet.zig). Once they are types
inside files, each would shrink to one line, with no error anywhere.
- (a) **A rule (recommended):** an export opens a section when the type is its file's namesake (`sw_adapter.zig`'s
  `SwAdapter`). It gives back the five and adds three: `z.Renderer2D`, `z.Shader2D`, `z.WgpuTexture`. (Until it ran,
  this plan said one: it had missed the two whose files split "2D" their own way, `renderer_2d.zig`, `shader2d.zig`.)
- (b) A list of the five names in the tool. The page stays as it is; the list has to be remembered.
- (c) Let them become one line each. The page loses the methods of the types people draw with.

**D4 - when, and who.** The leader's rule is that a training night allows no build, test or tool run, so this one takes
a night of its own, or ends before a run starts. Only the leader runs git in `C:\dev\zimr`: this branch says "ready" and
the leader fast-forwards main to it.

## 4. The other ways considered

- **Fold the types into neighbouring files** (Sprite into `types.zig`, SwAdapter into `raster.zig`...). Rejected: far
  more moved code, larger files, and `SwAdapter` is separate precisely to stay free of the GL dependency.
- **Leave shims at the old names**, so that old imports keep working. Rejected: a shim that *is* the type needs the
  idiom itself, and `Canvas.zig` and `canvas.zig` cannot both exist on Windows.
- **One commit.** Rejected on evidence: section 6.
- **One file per night.** Rejected: six disturbances instead of one, and the merge recipe is the same for one or six.
- **By hand.** Rejected: 1,700 lines change their indentation. The script counts every edit and stops on a miss, and it
  can be run again on whatever main holds that night.

## 5. The commits

1. **`rename`** - `unfile_struct.py . rename`. `git mv` of the six files, and the file names inside `src/` and `tools/`
   (imports, comments, `file_descriptions.zig`). The types are still file-structs. In the prototype: 21 files, 43 lines.
2. **`wrap`** - `unfile_struct.py . wrap`, then `zig fmt` on the six, then `zbuild lint-fix`. The bodies go into their
   structs and every import gains `.Canvas`, `.Sprite`... In the prototype: 17 files; 87 lines added and 72 removed
   besides the indentation. This covers `src/tests.zig`: `refAllDecls` is not recursive, so
   `refAllDecls(@import("canvas.zig"))` would see one type and stop compiling its methods; it becomes
   `refAllDecls(@import("canvas.zig").Canvas)`.
3. **`guard`** - the lint rule (D2), the cheatsheet (D3), the living notes that give the old paths (`drawing_api.md`
   :424 :695 :732 :752 :859, `mocap_plan.md`:626, `raylib_port.md`:116), and the generated files: `zbuild files-md`,
   `files-html`, `dag-png` (which also writes `examples/import_map/graph.zon`). Archives, changelogs and old journal
   entries keep the old names: they are history.
4. **`claude.md`** - its line 4902 calls file-as-struct "the house pattern"; it is replaced by the opposite rule. A
   commit of its own, because an instruction file lands in main only on Simon's word in the leader's chat. NOT MADE YET;
   the bullet at :4902-4907 becomes:

   ```
   - **NO FILE-AS-STRUCT (Simon, Dec 21):** no file has a field at its top level. A file with one main type is named
     after it in snake_case and declares it - `canvas.zig` holds `pub const Canvas = struct { ... };` - its helper
     types (Options, Key) nested in it, its private helpers and its tests at file scope. Importers do
     `const Canvas = @import("canvas.zig").Canvas;`. zimrlint's `file-as-struct` enforces it. `@This()` still names a
     file that is a namespace (`zimrnum.zig`, `build.zig`, a kernel's `k.Ctx(@This())`), and multi-export namespaces
     (`gpu.zig`, `raster.zig`) stay namespaces - don't force them. How late work on the six files merged:
     `file_struct_plan.md`, section 6.
   ```

Commits 1 and 2 stay next to each other, with nothing between them, and are never squashed. Their messages say so and
point here. Each of the four must compile, so that a bisect can stop on any of them.

## 6. If somebody has work on the old files

The plan is that nobody does. If somebody does all the same, this was tried in scratch repositories, on the real files
with late edits in each of the six:

| How the late branch takes the change | What happened |
|---|---|
| Both commits in one merge | Conflicts. For `Canvas.zig` git reports the old file "left in tree", but the file in the folder holds **none** of the late edits. They are only in git's history. |
| `rename`, then `wrap` ignoring whitespace | No conflict; all 12 late lines kept; the six files are byte for byte what the script makes of the late files directly. |

**The recipe, for the late branch, in its own folder:**

1. Commit everything. Never a stash: every worktree shares it.
2. `git merge 9b798820` (`rename`)
3. `git merge -Xignore-all-space 76cbbe49` (`wrap`)
4. `zig fmt` on the six new files, then `zbuild lint-fix`; commit what they changed.
5. `git grep -nE '(BindGroupCache|Canvas|FramePacer|Sprite|SwAdapter|WgpuGl)\.zig"\)' -- '*.zig'` must find nothing. An
   import added on the late branch merges without a conflict and still names a file that is gone.
6. `git merge origin/main`, then that branch's own tests.

If a branch was merged the wrong way, nothing is lost while its commit exists: `git merge --abort`, or
`git show <late commit>:src/Canvas.zig` for the old file, and start again from step 1.

A branch that never touched the six files, nor a line that imports them, merges main as on any other day.

## 7. The night

**Before (by day, with Simon and the leader):**
- Every decision answered, the plan final, and Simon's go given in this session.
- No training run that night (D4).
- Every branch merged into main and pushed; `git status` empty in `C:\dev\zimr`, `zimr_bob` and `zimr_charlie`.
- **Firstpersonphysics** holds unfinished contact fixes in its own copy (the board, Dec 21 21:02). Which files is not
  known: ask. It lands first, or it uses section 6.
- The six files closed in Zed: saving an open tab after the rename writes the old file back.
- A line on the board: which files, from when, until the all-clear.

**The work, in `C:\dev\zimr_charlie`:**
1. Merge origin/main. Run `root_field_scan.py . HEAD`: six files, or the table of section 2 is redone first.
2. **Record the "before":** `zbuild lint-check`; the list of test names and counts (`zbuild test test-times`); the
   cheatsheet page; headless frames of the pages in section 8. Something red here is not ours: stop and say so.
3. Commit 1; `zbuild lint-check`; the engine's tests compile.
4. Commit 2; every check of section 8.
5. Commit 3; `lint-check`, `tripwires`, the doc checks.
6. Commit 4, kept apart until Simon has given his word in the leader's chat.
7. Push the branch; "ready: zimr_charlie <sha>" to the leader, who fast-forwards main.
8. All-clear on the board, with the two commit ids and a pointer to section 6. Each agent merges main before its next
   edit.

**Stop and leave main untouched if:** the "before" is red; a test is missing or fails after commit 2 and one round of
fixing does not settle it; or main has moved on these files during the night. The branch waits; nobody else is affected.

**How long:** the conversion itself takes seconds, and the linter took 13 s over 329 files. The night's length is its
builds and tests, and no full run of them has been timed on this laptop in this configuration. The quick tests' longest
process ran 260 s on Dec 6. Step 2 gives the real figure, before anything has changed.

**Going back:** `git revert <wrap> <rename>`, in that order, after reverting `guard`. Reverting the first two was tried
in scratch: the tree comes back identical, with `Canvas.zig` and `Sprite.zig` under their old case.

## 8. How we know nothing changed

| Check | Expected | What it would catch |
|---|---|---|
| `root_field_scan.py . HEAD` | 0 files | a file missed |
| Test names, before and after | same count; only the prefix differs (`Canvas.test...` -> `canvas.test...`) | tests that quietly stopped running |
| `zbuild lint-check` | 0 findings | style, unused code, import cycles |
| `zig build test` | green | behaviour |
| `zbuild tripwires` | green | shaders, smoke test |
| Every example compiled for the web; a few for Windows | green | an import in a branch the tests never compile |
| Headless frames, before and after, validation layer on: `shapes_demo`, `hello_world`, a UI page, a 3-D page, a page drawing a `Sprite` | same pixels, 0 validation errors | drawing |
| `dag-png`, `share-card` | the pictures still draw | `Canvas` from outside the engine |
| The cheatsheet, before and after | the five sections identical, plus the namesakes D3 (a) adds | methods gone from the page |

The pages compared must be ones that end the same twice: `fluid_sort`, `zimrnum_flow` and `zimrnum_fit` do not (the
board, Dec 21 21:25).

## 9. Risks

| Risk | What is done about it |
|---|---|
| Late edits to `Canvas.zig` or `Sprite.zig` vanish from a folder | nobody holds them (section 7); two commits and the recipe (section 6) |
| The two commits get squashed or reordered | written in both messages and on the board; main moves by fast-forward |
| Tests stop running with no error | `refAllDecls` on the type; the list of names compared |
| The cheatsheet loses five sections with no error | D3; the page compared |
| `unused-global --fix` deletes a private method, as it once did in two of these files | it looks at top-level declarations only: once nested, the methods are out of its reach. The `lint-fix` diff is read all the same |
| A local named `canvas` or `sprite` shadows an import | the import binds the type (`const Canvas = @import("canvas.zig").Canvas;`), so no file-scope `canvas` exists |
| Right on Windows, wrong on Linux, where case matters | the grep of section 6, step 5, on the final tree, and a Linux build |
| `@typeName` changes (`Canvas` -> `canvas.Canvas`) | its only uses on these types are two compile-error messages (renderer_trait.zig:53, types.zig:1254) |

## 10. What has been checked, and what has not

**Checked, on scratch copies of `src/` at `f0b51bb9`:** both passes run and every anchored edit matched; the six files
pass `zig fmt --check` and `zig ast-check`; the linter with the tree's rules and baseline gives 0 findings over 323
files before, after `rename` and after `wrap` (left out: `src/cli*`, `src/tests/fixtures/`, `canvas_render_test.zig`
and `test_font_render.zig`); the late-branch merge both ways; the revert.

**Checked since, on the tree itself:** the journal, section 11.

## 11. Journal

- Dec 21: studied, prototyped, v1 written. D1 put to Simon.
- Dec 21, 21:37: Simon answers D1 and says to do it now. The leader: go ahead, the machine is free, nobody holds the six
  files; Firstpersonphysics' contact work is in `zimrphysics.zig` alone, and its next task, not started, is in
  `WgpuGl.zig` - `wgpu_gl.zig` from now on. Charlie holds nothing.
- Dec 21, 21:47: the "before", at `7243c8e3`: lint clean; 45 pages drawn headless, 0 validation errors, 44 of them
  byte-identical to the leader's set of 21:15 (so pictures can be compared byte for byte); the quick suite in 2 min
  39 s, **4658 of 4829 passed, 169 skipped, 2 failed**. Section 7 says to stop on a red "before". Going on all the same,
  on this branch only: the two are `zimrnum`'s tutorial table (`isWhole` has no row, since 3c274953) and `net_core`'s
  UDP loopback on Windows (since 7243c8e3), and neither binary compiles any of the six files. The leader is told, and
  whether main moves while they are red is the leader's and Simon's call. The bar here: the same two fail, nothing else.
- Dec 21, 21:51: **`rename`, 9b798820.** Git records six renames. Lint clean; the same 4078 test names; the same two
  failures as before, nothing else.
- Dec 21, 21:55: **`wrap`, 76cbbe49.** The six files are byte for byte the prototype's. `root_field_scan.py`: 0 of 998.
  Lint clean; the same 4078 test names (15 in the six files, their prefix alone changed); the same two failures. The 45
  pages drawn again, web and Windows: 90 pictures of 90 byte-identical.
- Dec 21, 22:06: **918f4aaf, beside the plan, on Simon's word ("Fix bugs when you encounter some"):** `net_core`'s UDP
  receive on Windows, one of the two red tests; the leader fixed the other (5f4fd48c). On the way, a fault of this Zig's
  std: on Windows `Io.Batch.cancel` waits, with no end, for something to arrive before it cancels anything, so whatever
  gives up on a silent stream hangs (`File.MultiReader.deinit` too). `geno_trainer`'s queue had that shape: the leader
  has it. `zbuild` does not: it ends the build first.
- Dec 21, 22:10: **`guard`:** the rule fires on a field at a file's top level and is clean
  over the tree; the linter's own 144 tests pass; the cheatsheet's five sections are identical, and three are new (D3).
  Every build stopped here: the leader's trial run, then the night, hold the machine until Dec 22, 07:00.
- LEFT FOR DEC 22, after the night, before "ready" (done, the next entry): merge main; the generated files of commit 3
  (`files-md`, `files-html`, `dag-png`), in a commit of their own; `lint-check` and the whole `test`, which has not run
  since main was merged; the 65 examples that name one of the six types and are not among the 45 pages drawn (`test`
  compiles only 11 web programs); one Linux build; `tripwires`. Also to look at: `z.ui`'s `Gl` shows `...` in the
  cheatsheet now, its value having passed the page's 72 characters.
- Dec 22, 08:50: **the check before landing.** Main merged (4073d4af, f0f02bde): the night's commits, cubyz's stages C0
  to C7 among them, with no conflict. None imports an old name, 0 of 1,042 files has a field at its top level, and the
  six files both sides changed differ from main by this plan's lines alone.
  - The whole `test`: 1,014 of 1,014 steps, **4,627 of 4,796 passed, 169 skipped, none failed**, 196 s. None of the
    4,078 names is gone; 23 are new.
  - The 65 examples that name one of the six types, and cubyz, compile for the web (6,364 steps); six programs compile
    for Windows and for Linux. The 5,934 file names in imports and in build.zig all have git's exact case, which Windows
    does not check and Linux does.
  - The rule finds each of the six files as they were. The share card, drawn with `Canvas` and `Sprite`, is
    byte-identical.
  - Not done again after the merge: the 45 pages' pictures. No Linux machine has built this branch: the Linux programs
    were compiled on Windows.
- Dec 22: **two faults of main met on the way, each fixed in a commit of its own.** 054faa42: Windows could not start
  the linter over the tree any more, 907 file names being longer than a command line may be; it takes a list now.
  612520b7: the editor configs lacked cubyz, so `tripwires` was red.
- Dec 22: `z.ui`'s `Gl` reads `...` in the cheatsheet because its value was exactly the page's 72 characters and is 80
  now: left so. `files.html` had not been regenerated since Oct 25: most of its difference is two months of others'
  files.
- Dec 22, 08:52: **landed.** The leader moved main to be28fe90, the three commits unsquashed, so that git goes on
  following the six renames; `lint-check` on main was green after it.
