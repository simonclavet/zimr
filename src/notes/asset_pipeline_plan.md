# asset_pipeline_plan.md - zimr's assets baked by the build, one table, one mechanism

STATUS (Dec 20, v1.1 FINAL, BEING IMPLEMENTED): every v1 decision agreed ("Agree, final. Implement" - Simon, Dec 19);
v1.1's - the reference compared again (section 3), what is left reordered by the phone's numbers (section 6), D8 and
what it brought (section 7) - listed back and agreed on Dec 20 ("Start", to "Do you agree with all nine, making v1.1
final, and may I start S3b?"). S0 to S3b done but R3 (the cloud sandbox's check); S5, the helmet's maps, done
(helmet_maps_plan.md) but the phone's last reading; S6 DONE (Dec 23): every file is read through the table, and the
linter holds it; S4 once Geno's pages are felt; the journal (section 10) says where.
  * D1 DECIDED (section 7): measure first, then the mechanism and mocap - version 1 is S0 to S4. PBR models and
    textures are version 2.
  * D2 DECIDED: split by baker - the codec bakers' files in the cache, the clips checked in, one corpus over both.
  * D3 DECIDED: one ZON table, `assets/assets.zon`, read at configure time.
  * D4 DECIDED, for now: every take stored as f32.
  * D5 DECIDED: the sources moved under `assets/` by kind, the copies deleted.
  * D6 DECIDED: baked files embedded, as every asset is today; fetching later.
  * D7 DECIDED: projects get the same table and asset list from S1.
  * Every decision listed back to Simon (section 7) and agreed, the eight proposed defaults with them.
  * The robot work (`robotgpu_plan.md`, v8) stays the current plan until Simon names this one.

## 1. The question, and the short answer

Simon, Dec 19, with `AssetPipeline.zig` pasted: could something like it be part of zimr - baking PBR models, mocap
takes, textures and the rest so that they load faster?

Yes. But load speed is the third reason, not the first:

1. **One mechanism instead of several.** zimr already bakes - shaders, proxy meshes, robot clips, a night's rollouts,
   LAFAN takes - into five formats, kept fresh three different ways (by the build, by a test, by someone remembering
   to rerun a tool), and one of them (`clip-bake`'s) has no staleness check at all (2.2).
2. **Lighter pages, and one copy of each source.** The `geno_dance` standalone is 13.5 MB; 7.1 MB of what it embeds
   is FBX and BVH as shipped (about 9.5 MB of the page once base64'd). Its 3.8 MB dance is 0.6 MB baked as f32 (D4) -
   0.3 MB if 16-bit steps are ever added. And 44 MB of the tree's 123 MB of binary assets are second, third and
   fourth copies of the same files, because an example could only `@embedFile` what sits beside it (2.1).
3. **Faster loads, where a load does work.** IK retargets (seconds of a phone's startup; half a minute in a test),
   BVH text and FBX parsing (hundreds of milliseconds on a phone, to be measured), the helmet's five 2048²
   JPEGs. Textures are the exception where baking for speed fights the page's weight: decoded, the helmet's maps
   are 80 MB against 3.2 MB of JPEG (5.8).

The proposal: measure first (S0); then one table of assets, each row baked by a build step into a typed module that
the apps naming it import, every output pinned by a corpus the way the WGSL corpus pins shaders; mocap first, PBR
models after, textures last and only where a measurement asks for them (sections 5 and 6).

## 2. What zimr does today

### 2.1 The assets, and who embeds them

| source | size | copies | embedded by | done at load |
|---|---|---|---|---|
| `dance1_20s.bvh` - 600 frames at 60 fps, 450 channels of which 243 move | 3.8 MB | 4 | geno_dance, mocap_viewer, dance_track, robotgpu_sidebyside | BVH text parsed |
| `Geno.fbx` | 1.2 MB | 4 | geno_dance, flow_player, geno_fit | FBX parsed (zlib'd arrays), skinned |
| `fallAndGetUp2_subject2.bvh` (as `getup.bvh` in two) | 3.2 MB | 4 | geno_fit, geno_track, getup_frames | BVH text parsed |
| `DamagedHelmet.glb` - 14,556 vertices, five JPEG maps of 3.2 MB | 3.8 MB | 3 | pbr_demo, damaged_helmet, helmet_sw | glTF parsed, tangents built, five 2048² JPEGs decoded, uploaded without mips (draw3d.zig:6640) |
| `Drop_Kick.fbx` (Mixamo) | 2.1 MB | 1 | geno_dance | FBX parsed, retargeted |
| the minute's four takes, `assets/lafan1/{dance1,fallAndGetUp2,walk1,run1}_subject2.bvh` | 20 MB | 1 | geno_trainer (`minute_take_*`, build.zig:3249) | `character_flow.readTake` |
| `*.zclip` (already baked, ZCLIP001) | 60-485 KB each | getup.zclip 3 | geno_lab, geno_ppo, getup_train, track_train, geno_mirror, the trainer, vk_host_test; tests open them from the working directory | `Clip.fromBytes` (robot_dance.zig:181) |
| `rollouts.bin` (ZFLOWRL1) | 1.5 MB | 1 | flow_player | 16-bit steps expanded |
| TTF, PNG, OGG, MJCF, OBJ | small | several | many | atlas built at start; images decoded; Vorbis decoded; XML parsed |

The copies (Geno.fbx 4, the 20-second dance 4, the get-up take 4, Geno's stance 4, the helmet 3, the bunny 3, the
humanoid models 3-4, ...) exist because `@embedFile` reaches only files under the module's own directory: later
examples take the file from `assets/` by `addAnonymousImport` (`configurePbr`, build.zig), earlier ones copied it.

Page weights (standalones, Dec 19): robotgpu_sidebyside 21.9 MB, launcher 20.8, robotgpu_lab 16.3, geno_dance 13.5,
geno_track 13.1, geno_train 12.3, geno_fit 12.1, track_train 12.0. The Windows trainer: 37.4 MB, 20 MB of it the four
takes as BVH text.

### 2.2 Five baked formats, three ways of staying fresh

| baked | made by | when | kept | goes stale |
|---|---|---|---|---|
| shaders: Zig -> SPIR-V -> WGSL | `ShaderPipeline`, build steps | by every build that needs them | zig cache | never; the WGSL corpus (`tests/fixtures/wgsl_corpus.txt`) pins each output |
| proxy meshes: .glb/.obj -> `.zig` consts | `tools/mesh_bake.zig` via `bakeMesh` (build.zig:4210) | build step | zig cache | never |
| the pages' clips: BVH -> IK onto humanoid_flex2 -> ZCLIP001 | `src/robot_clip_bake.zig` (`zig build clip-bake`, its `jobs` table :41) | by hand | in the tree: `examples/getup_train/*.zclip`, `assets/lafan1/walk1_subject2.zclip` | silently, until someone reruns `clip-bake` |
| Geno's four minute clips and their mirror images -> ZCLIP001 | a TEST, robot_geno.zig:8746 (`bakeCut` :8714) | when the test runs | in the tree: `examples/geno_ppo/*.zclip`, 8 files | the test rewrites the file and fails once, "so a changed clip arrives as a diff" |
| a night's rollouts: BVH files -> ZFLOWRL1, 16 bits a channel | `tools/flow_pack.zig` | by hand, from a run folder | in the tree: `examples/flow_player/rollouts.bin` | n/a: its source is a run folder outside git |
| LAFAN locomotion: Holden's `database.bin` -> BVH | `tools/lafan_db.zig` | once | in the tree | n/a: an import |
| a frame range of a BVH | `tools/bvh_trim.zig` | by hand | in the tree (`dance1_20s.bvh`, 4 copies) | n/a |

Two habits are shared and worth keeping: an 8-byte magic ending in the format's version (`ZCLIP001`, `ZFLOWRL1`,
`ZNETS001`, `ZSTSTA37`...), and the baker reading its output back and comparing it before saying it wrote it
(robot_clip_bake, lafan_db).

One habit is not: tests read baked clips at run time from the working directory and skip in silence when it is not
the repo's root - `openFile(io, "examples/getup_train/getup.zclip", .{}) catch return error.SkipZigTest`
(robot_dance.zig:3800 and :3918, robot_latent_kit_tests.zig:1194, robot_latent.zig:1928).

### 2.3 What a load costs: measured, and not

Measured:
* `mesh_bake` (Debug, native) on the helmet: **1.2 s** - the GLB parsed, ONE 2048² JPEG decoded (the base colour),
  clustering, a 240 KB `.zig` written. A helmet page decodes five such maps at start, in wasm
  (`loadGltf` -> `resolveMap` -> `decodeMaterialMap`, draw3d.zig:6640, :7293).
* IK retarget onto humanoid_flex2: "seconds of a phone's startup", and "half a minute on inverse kinematics" per test
  before the walk was baked (robot_clip_bake.zig's header). It was 1.8 ms in September (drecon2.md 0h), before the
  Gauss-Newton solve over point residuals.
* A 10 MB FBX (the MetaHuman) parses in 136 ms natively (mocap_plan.md:1170).
* The trainer's startup (console of Dec 19): its longest timed step is the kernels' check against their CPU twin,
  19.4 s. Reading the takes is not timed.

Not measured, and S0's job: each loader's time in a phone's page (ReleaseSmall wasm) and natively (ReleaseFast), and
how much of each standalone is embedded data rather than code.

**S0's table** (`examples/asset_costs`, one loader a row, its clock around the loader alone, Dec 19). Native: the
Windows build in `-Dmode=release` - ReleaseSafe, the trainer's own mode - on Simon's laptop. Phone: the page, in
ReleaseSmall wasm, on Simon's phone (Dec 19, 23:08; the page as built at 16:31). One run a row, so a kind's first row
carries the first touch of its code and memory - humanoid_flex2's MJCF at 14.4 ms against Geno's 1.7 is that more than
the files.

| row | asset KB | native ms | phone ms |
|---|---|---|---|
| PNG decode - tiles, 512 x 512 | 541 | 10.3 | 40.7 |
| TTF -> atlas + upload - UI font, 32 px | 34 | 2.8 | 19.3 |
| glTF parse - helmet | 3,774 | 0.1 | 7.4 |
| glTF -> mesh + tangents - helmet | | 1.2 | 2.1 |
| JPEG decode - helmet base colour | | 51.0 | 148.8 |
| JPEG decode - helmet metallic/roughness | | 121.9 | 221.5 |
| JPEG decode - helmet normal | | 47.0 | 70.9 |
| JPEG decode - helmet occlusion | | 38.6 | 66.5 |
| JPEG decode - helmet emissive | | 32.5 | 57.7 |
| BVH parse - the 20 s dance (pages) | 3,796 | 17.6 | 69.8 |
| baked take load - the 20 s dance (S2's) | 602 | - | 4.8 |
| BVH -> take - the 20 s dance | | 15.7 | 78.1 |
| BVH parse - the get-up take (pages) | 3,247 | 15.5 | 61.0 |
| BVH parse - the minute's dance (trainer; native only) | 10,340 | 36.3 | - |
| FBX -> skinned model - Geno | 1,206 | 13.9 | 59.2 |
| MJCF -> model - humanoid_flex2 | 24 | 0.5 | 14.4 |
| MJCF -> model - Geno | 23 | 0.6 | 1.7 |
| Vorbis decode - sample.ogg, whole | 2,329 | 230.1 | 813.1 |
| copy onto Geno - the get-up, 18 s | | 5.6 | 26.1 |
| IK retarget onto flex2 - the get-up | | 302.2 | 539.6 |

Natively nothing in a page's load is slow but the helmet's five maps (291 ms together), the whole sample's Vorbis
(230 ms) and the IK retarget (302 ms).

**S0's EXIT, on the phone** - one line a kind, bake it or not:
* **take: BAKED (S2), and the phone says it was right** - 4.8 ms against the text's 69.8, fourteen times, every page
  that plays a capture.
* **clip: BAKED (S3)** - the retarget it replaces is 540 ms on the phone.
* **character (S4): NOT YET** - Geno's FBX is 59 ms; a baked character would save about 55 ms on the three pages that
  load him. Worth it when those pages' start is felt, not before.
* **model and textures (S5, version 2): THE NEXT TARGET** - the helmet's five maps are 565 ms, the largest asset cost
  a page pays at start. Not by storing the maps decoded (five 2048 x 2048 RGBA maps are 80 MB): first by decoding them
  on the workers at once (jobs.zig; about the slowest map's 222 ms), then maps baked smaller where a page draws them
  small, then a GPU-compressed format if that is still not enough - planned again with these numbers (5.8).
* **audio: not this pipeline's** - decoding the whole sample is 813 ms, the largest cost of all; the answer is decoding
  as it plays (the sound plan's mixer), not a baked file several times the Ogg's size.
* **font atlas (S7): later** - 19 ms on every UI page; small, but paid by nearly every page.
* **PNG** - 41 ms a 512 x 512; with S5's textures. The trainer's four takes parse in about 80 ms - nothing beside its 19 s check of
the kernels: for the trainer, baking buys size and freshness, not time.

**The pages' wasm, code against data** (the served builds in zig-out/web, Dec 19): data is most of every page.

| page | wasm MB | code | data |
|---|---|---|---|
| geno_dance | 8.9 | 0.7 | 8.3 (7.1 of it the FBX and BVH it embeds) |
| geno_fit | 7.9 | 0.5 | 7.4 |
| geno_track | 8.6 | 0.8 | 7.9 |
| geno_train | 8.1 | 1.9 | 6.1 |
| track_train | 7.9 | 1.9 | 5.9 |
| robotgpu_lab | 11.0 | 0.6 | 10.4 |
| robotgpu_sidebyside | 15.2 | 1.0 | 14.3 |
| launcher | 14.1 | 2.8 | 11.4 |
| mocap_viewer | 5.3 | 0.5 | 4.8 |
| pbr_demo | 4.7 | 0.2 | 4.6 |
| hello_world | 1.4 | 0.4 | 1.0 (fonts, shaders, tables: every page's floor) |

### 2.4 The verdict against precomputing (Sep 15), and what changed

drecon2.md 0h: "THE PRECOMPUTE WAS THE WRONG IDEA - retarget at startup". The retarget cost 1.8 ms; the tool could not
reach `robot_mjcf.zig` from `tools/`; and a checked-in clip "can go stale against a changed model". Since then:
1. The retarget became a Gauss-Newton solve - seconds on a phone - and was baked anyway (robot_clip_bake.zig).
2. Bakers that need the robot live in `src/` (robot_clip_bake, robot_st_bench): the module wall is gone.
3. A bake run as a build step cannot go stale: it runs again when an input or the baker changes. That answers the
   objection 0h raised.

Its lesson stands - measure before baking - and is S0.

## 3. The reference: mr_asset_pipeline, and zimr's compared with it

### 3.1 What it is

Games by Mason's library (MIT, Zig 0.18.0-dev, no dependencies): `AssetPipeline.zig` (414 lines with its doc comments)
and `ext.zig`, its default asset types - PNG -> KTX2 (`mr_texture`), GLSL -> SPIR-V (`mr_glsl`), TTF -> atlas
(`mr_font`), WAV/FLAC -> OGG (`mr_ac`), ZON and JSON copied - read on Dec 19 and again on Dec 20, in the version Simon
sent. At configure time it walks a `data/` folder. A file's extensions - all of them, `.comp.glsl`, `.atlas.zon` - pick
its asset type: a value holding one `bake` function, registered per extension, so a game adds types without touching the
library. Each type bakes the file with a program run as a build step (`addRunArtifact`); its bakers are packages of
their own, built for the host in ReleaseSafe. `.zon` files beside the assets - `.png.zon` in any folder above a file,
for everything below it, and `foo.png.zon` for one file - reach the baker as `--config` arguments, lowest priority
first, and a type that takes no options fails the build when given some (`forbidConfig`). The outputs gather in one
WriteFile step - the data folder a game installs and reads at run time - and `ResourceIndex` writes `index.zig`: one
enum per resource type (`Texture`, `VertexShader`, `FontAtlas`, `Clip`...), its fields the output paths, sorted, so a
misspelt asset is a compile error. Two files that make one output, an unregistered resource type, an unknown extension,
and a path holding an upper-case letter, a space or a doubled separator each become a Fail step: the build still
configures, the data step fails with the reason (the doc comment's story for lowercase: Steam's patcher assumes a
case-insensitive file system). Paths are stored with `/` on every machine (`dupeAndNormalizeSeparators`); `_`-prefixed
paths, README.md and listed extensions are skipped. Its GLSL and font bakers write dep files (`--write-deps`,
`addDepFileOutputArg`), so the cache sees the files they find themselves - includes, fonts. The walk poisons the
configure cache (its issue #1), and two bakers turn off incremental compilation for the same issue.

### 3.2 The differences, each judged (Dec 20)

* **What an asset is.** Theirs: every file in `data/`, its extension picking the baker - drop a file in and it is
  baked. Ours: a row of `assets/assets.zon`, one of four kinds. JUSTIFIED (D3): a clip is a capture, a robot, a stance,
  a method and a window - no one file to hang it on - and one capture feeds several rows (`dance1_subject2.bvh`: the
  takes `dance1` and `dance1_from_20s`, the clip `geno_train_dance`, the file row `dance1_bvh`). An asset costs a line.
* **A bake's options.** Theirs: `.zon` files beside the assets, a folder's defaults under a file's own, merged by the
  baker. Ours: the row's own fields, typed when the build configures - a misspelt field fails at its line. JUSTIFIED:
  one file to read, nothing applying at a distance. Folder defaults buy nothing for 7 takes and 12 clips; when a kind
  has many rows sharing settings - the maps (5.8) - a struct of that kind's defaults in the table, not folders.
* **What code names.** Theirs: an enum value per output, typed by resource type; the bytes read at run time from the
  data folder. Ours: `@import("assets").<row>.bytes()`, untyped bytes; a baked format checked by its magic at load
  (`error.NotABakedTake`). JUSTIFIED (D6): a page is one file with no folder to read; a type per kind would tie the
  generated module to codecs, against an error no test has met.
* **Where the bytes live.** Theirs: one data folder beside the game. Ours: embedded in the program; the tests read each
  file from the path the build gives them. JUSTIFIED: D6 for programs; for tests, the Debug backend's embeds (1.6 GB,
  5.5). The tests' module is the reference's own model - a module of paths, a read at run time.
* **What one build bakes.** Theirs: every asset, on every build of the game. Ours: a program's build only its own rows
  (`App.assets`); the tests' module the table; the corpus everything. JUSTIFIED: a changed take recompiles the pages
  that embed it, not every page - the price is a row's name written twice, in the table and in the app's list.
* **Freshness.** Both: every bake a build step, cached by baker, inputs and options. Theirs adds dep files for inputs a
  baker finds itself, and poisons the configure cache for its walk. Ours: every input an argument (5.3), the table
  registered with `dependOnFileContents`. JUSTIFIED - and their dep files are TAKEN for the first baker that finds its
  own inputs (3.3).
* **Guarding the baked bytes.** Theirs: none - a baker's update changes its outputs unseen. Ours: the corpus (5.4)
  fails a baker that makes other bytes from the same inputs, and every baker reads its output back before writing it.
  OURS DOES MORE, on purpose: a night trains on these numbers (R2).
* **Baked files in git.** Theirs: none. Ours: the clips (`tree`), the corpus failing a stale one. JUSTIFIED (D2).
* **Path rules.** Theirs: every path lowercase letters, digits, `-`, `_`, `.`, single separators, or the build fails.
  Ours: a row's name is snake_case (it is an identifier); its paths are not checked, and the table names `Geno.fbx`,
  `Drop_Kick.fbx`, `fallAndGetUp2_subject2.bvh`. NOT JUSTIFIED: Windows opens a path given in the wrong case and Linux
  does not, so a row typed wrong passes on Simon's laptop and fails in the sandbox. D5 lowercases the files, and
  nothing keeps them so. TAKEN (3.3).
* **Completeness.** Theirs: every file in the folder is baked, skipped by a rule, or fails the build. Ours: a file no
  row names is invisible. NOT JUSTIFIED: eight files under `assets/` are named by no row today - three LAFAN1 captures
  `tools/lafan_db.zig` reads, `sample.ogg`, `smiley.png`, the kuka arm's mesh and RobotoMono, all read around the
  table, and Atkinson Hyperlegible Mono (34 KB), which no code reads at all. TAKEN, without the walk (3.3).
* **A mistake in the assets.** Theirs: a Fail step - the build configures; what needs the assets fails. Ours: the
  configure stops at the table's line; a missing source fails only the steps that bake it. JUSTIFIED: one file, edited
  in one folder, its mistake seen at the next build there.
* **Two outputs, one name.** Theirs: fails. Ours: two rows of one name stop the configure. THE SAME.
* **A new kind.** Theirs: a type registered from outside the library, through `*anyopaque`. Ours: a kind of the table
  and a switch the compiler checks. JUSTIFIED: one engine's bakers, shared with its projects (D7); a case a new kind
  misses is a compile error, not a cast at run time.
* **The bakers.** Theirs: packages of their own, ReleaseSafe, `--input`/`--output`/`--config` flags. Ours: in the tree,
  ReleaseFast for the baseline CPU (mesh_bake Debug, as before S1), positional arguments. JUSTIFIED: R3 asks for one
  CPU, not one mode; the parsers a baker runs are the pages' own, tested with safety on in the Debug tests; the
  read-back catches what reaches the file.
* **Outputs per file.** Theirs: several - a font's metadata and atlas, one SPIR-V per shader stage. Ours: one file a
  row. JUSTIFIED: a kind's format carries its sections (F1).

### 3.3 What zimr takes from it

Taken in S1 (Dec 19): every bake a build step - cached by content, run in parallel, never stale; each asset's options
written down as data, under version control; a generated module, so a missing or misspelt asset is a compile error.
Taken from this comparison (Dec 20):

1. **Paths kept with `/`** - their `dupeAndNormalizeSeparators`, and the lesson this comparison found in build.zig
   rather than in the pipeline: `check` and the gate's `tools` compared a module's root path with `tools/`,
   `examples/` and `src/wgpu_runner.zig`, and std.Build keeps that path with `\` on Windows. There `check` compiled no
   page and `tools` no tool - which is how 64102890's 15 pages went unchecked (journal, Dec 20). DONE Dec 20
   (`slashedPath`, ae7e13b2).
2. **Their path rule, on every path in the table**, checked when the table is read: lowercase letters, digits, `_`,
   `-`, `.`, single `/`. It lands in the commit that lowercases the sources (S3b), so a case mistake fails on every
   machine, at its line.
3. **Their completeness, without their walk**: `asset-corpus` lists every file under `assets/` that no row names -
   README.md, licence files, the table and the corpus aside. Notes while S6's sources are still read around the table;
   failures once S6 has moved them. Listed inside the corpus run, it costs the configure nothing.
4. **Their dep files**, from the first baker that finds inputs of its own - a glTF's `.bin` and images (S5), an MJCF's
   `<include>`s and meshes: it names them in a dep file (`addDepFileOutputArg`), and the cache sees them. No baker
   opens an undeclared file today: the helmet is one `.glb`, the bunny one `.obj`, a clip's robot one `.xml`.
5. **Per-kind defaults**, should a kind need them (the maps, 5.8): one struct of defaults per kind, in the table.

Not taken: the library as a dependency (zimr has none, and the idea is small enough to write in zimr's style); its
bakers (zimr's shaders are Zig, its codecs its own, and PNG -> KTX2 is 5.8's question); poisoning the configure cache
(`b.dependOnFileContents`, std/Build.zig:2535); the walk as the rule (D3), the data folder (D6; J later), the enums,
types registered from outside, ReleaseSafe bakers, Fail steps for the table's mistakes - each for its reason in 3.2.

## 4. Every way to do it

**The mechanism**
* **A. Nothing new.** Keep the five routes. Free; the three freshness regimes, the silent-skip tests, the copies and
  the heavy pages stay. Right only if S0 finds nothing worth baking.
* **B. `mr_asset_pipeline` as a dependency.** Written and used by its author; but zimr's first dependency, its runtime
  model is a data folder, and its bakers are not zimr's. Rejected.
* **C. Its design ported: walk `assets/`, extension rules, `.zon` beside each file.** Drop a file in and it is baked.
  But a multi-input bake (capture + robot + cut) has no file to hang on, a folder's `.zon` applies at a distance
  (zimr's naming rule prefers the explicit), and a walk at configure time touches every build. Rejected as the only
  rule.
* **D. One table, `assets/assets.zon`, read at configure time.** Each row one baked file: kind, inputs, options.
  Multi-input bakes are rows like any other; the table is greppable data; a project brings its own. An asset is
  added by a row, not by a drop. **Decided** (D3, Dec 19).
* **E. A table in Zig, inside build.zig** (today's `configure` hooks, generalized). Typed by the compiler, but build.zig
  is 12,156 lines, every edit recompiles the build runner (107 s cold in the one-core sandbox), and a project would
  write its own.
* **F. Golden files, generalized** (robot_geno's way): every baked file in the tree, a test per file. Reviewable
  changes and no baker on any build's path; but a binary in git changes on every rebake, freshness waits for someone
  to run the test, and the test machinery is per asset.
* **G. Baked into the cache and PINNED by a corpus** (the WGSL corpus's way): outputs never in git; a text file records
  each output's MD5; `asset-corpus` (in `tripwires`) reports a drift and `asset-corpus-refresh` accepts it. Fresh by
  construction and still reviewable - but a baker that needs the robot family rebuilds on every robot.zig edit (5.4).
  **Decided, with F's store kept for the robot's bakes** (D2, Dec 19).
* **H. Bake on first load, cache the result** (IndexedDB, a native folder). The first load - the one a phone pays -
  stays slow; invalidation by hand. Rejected.
* **I. Bake at compile time** (`@embedFile` + a comptime parser). No tools; but the parsers allocate, and "the full
  15k-tri mesh is far past any sane comptime budget" (mesh_bake.zig's header). Only for small data, as today.
* **J. A run-time data folder**: served pages fetch, standalones inline. The launcher would download only the app
  shown; but it is new engine surface, every app gains a loading state, and the phone's single-file page still
  inlines everything. **Later** (D6, Dec 19: embedded now, fetching later).
* **K. Generated Zig source for everything** (mesh_bake's output). Typed and comptime-readable, but megabytes of array
  literals compile slowly and hold the compiler's memory. Only where comptime needs the data (the proxy meshes).

**The baked files' format**
* **F1. A format per kind, sharing one convention** - 8-byte magic with version, a fixed little-endian header, sections
  at 16-byte boundaries - each read and written by the file that owns its type. The house style already.
  **Preferred.**
* **F2. One container for every kind** (named, typed sections). One reader; but a kind's loader still has to know its
  sections, so it saves little and couples every kind to one version number.
* **F3. `serialize.zig`** (protobuf-like, versioned). Good for small structured data; bulk arrays decode element by
  element and allocate. For headers at most.
* **F4. Zig source.** See K.

**Textures**: T1 to T6 in 5.8.

## 5. The proposal

### 5.1 Words

* **asset** - a source file in an interchange format (BVH, FBX, GLB, PNG, TTF), under `assets/`.
* **baked file** - what a baker makes of one or more assets: a zimr format, ready to use.
* **kind** - what a baked file is: `take`, `clip`, `character`, `model`, `proxy_mesh` (later `texture`, `font`).
* **baker** - the program that bakes one kind, run as a build step.
* **store** - where a kind's baked files live: `cache` (the zig cache, made by the build) or `tree` (checked in,
  held to the corpus).

### 5.2 The table (D3)

`assets/assets.zon`, read at configure time with `std.zon.parse.fromSlice` - a mistake is reported at its line - and
registered with `b.dependOnFileContents`, so an edit reconfigures without recompiling the build runner. One list per
kind; every row has a `name` (snake_case: it becomes a Zig identifier, 5.5), its inputs, and its kind's options.
Paths are from the repo's root (5.9). A draft, with rows for what exists today:

```zon
.{
    .takes = .{
        // every take stored as f32, the numbers the BVH parser gives (D4)
        .{ .name = "dance1_20s", .bvh = "assets/mocap/lafan1/dance1_subject2.bvh", .first = 0, .count = 600 },
        .{ .name = "geno_stance", .bvh = "assets/characters/geno/geno_stance.bvh" },
        .{ .name = "minute_dance", .bvh = "assets/mocap/lafan1/dance1_subject2.bvh" },
    },
    .clips = .{
        // robot_geno.minute_cuts and robot_clip_bake.jobs, as rows: a clip names its capture and its robot's file
        .{ .name = "geno_dance", .bvh = "assets/mocap/lafan1/dance1_subject2.bvh", .robot = "src/tests/fixtures/robot/geno.xml", .first = 300, .count = 1200 },
        .{ .name = "geno_dance_mirrored", .bvh = "assets/mocap/lafan1/dance1_subject2.bvh", .robot = "src/tests/fixtures/robot/geno.xml", .first = 300, .count = 1200, .mirrored = true },
        .{ .name = "flex2_getup", .bvh = "assets/mocap/lafan1/fallandgetup2_subject2.bvh", .robot = "assets/robots/humanoid_flex2.xml", .seconds = 14.5, .first = 540, .count = 300 },
    },
    .characters = .{
        .{ .name = "geno", .fbx = "assets/characters/geno/geno.fbx" },
    },
    .files = .{
        // embedded as they are, no baker (5.9)
        .{ .name = "humanoid_flex2_xml", .path = "assets/robots/humanoid_flex2.xml" },
    },
    .proxy_meshes = .{
        // where the helmet and the bunny are until version 2 moves them (S6)
        .{ .name = "helmet_proxy", .mesh = "examples/helmet_sw/DamagedHelmet.glb", .grid = 16, .texture_edge = 64 },
        .{ .name = "bunny_proxy", .mesh = "assets/models/bunny/bunny.obj", .grid = 10, .texture_edge = 2 },
    },
    .models = .{
        // version 2 (D1)
        .{ .name = "damaged_helmet", .glb = "assets/models/damaged_helmet.glb" },
    },
}
```

(The cut numbers above are placeholders; S3 copies the real ones from robot_geno.zig:8704 and robot_clip_bake.zig:41.)

An app's row in build.zig names what it embeds - `.assets = &.{ "geno", "dance1_20s", "geno_stance" }` - and a name
missing from the table fails the configure step, naming the app and the row.

### 5.3 Bakers

* **One program per kind**, rooted where its code lives: `tools/bake_take.zig` (codecs), `tools/bake_character.zig`
  (codecs), `tools/bake_model.zig` (codecs), `src/robot_bake_clip.zig` (the robot family: robot_clip_bake.zig's
  successor, which also takes over robot_geno's cuts), `tools/mesh_bake.zig` (as it is). One per kind because a
  baker's binary is part of each output's cache key: one program for every kind would rebake the clips - IK and all -
  whenever the texture code changed.
* **Every input is an argument**: files by `addFileArg`, options as `--name=value`. A file the baker opens without
  declaring it is invisible to the cache, and its output can go stale - so it may not.
* **Deterministic, and the same on both machines**: same inputs, same bytes, on Simon's laptop and in the sandbox.
  Bakers build ReleaseFast for the baseline x86-64 (as `-Dtrainer-portable` does), so a refresh on one machine and a
  check on the other agree - confirmed in S1, not assumed (R3).
* **Read back and compared before reporting written** - robot_clip_bake's and lafan_db's habit, kept.
* **Every baked file's header carries the MD5 of its inputs and of its options.** The generated module (5.5) knows
  both and the loader asserts them: a file in the tree that no longer matches its row is an error at load, not an old
  clip in silence.

### 5.4 The stores, and the asset corpus

* **`cache`** for the kinds whose bakers need only `codecs` and `zm`: take, character, model, proxy_mesh. The baker
  changes rarely and runs in milliseconds to seconds; the output is never in git.
* **`tree`** for the robot family's kind, clip. In the cache, every robot.zig edit would rebuild the clip baker
  (ReleaseFast, LLVM - a minute or more) and rebake before any page, test or trainer that embeds a clip could build:
  the day's quick checks (Debug tests, tens of seconds) would wait on it. In the tree, clips are embedded straight
  from it (`b.path`), as today, and only the corpus's refresh rebakes them there.
* **The asset corpus**, `assets/asset_corpus.txt` - beside its table, so a project's sits beside its own (D7) - covers
  both: per baked file, its kind, the MD5 of its inputs and options, the MD5 of its bytes. A `files` row has no line
  (Dec 19, the review): no baker makes it, so nothing of it can drift, and a line only asked for a refresh at every
  edit of the file. `zig build asset-corpus`, in `tripwires`:
  * a `cache` file whose bytes moved while its inputs and options did not: its baker changed what it makes - reported,
    failing, as the WGSL corpus fails a transpiler regression;
  * a `tree` file different from a fresh bake: stale - failing, "run `zig build asset-corpus-refresh`";
  * a new row, or changed inputs: a note.
  `zig build asset-corpus-refresh` pins: it rebakes the `tree` files in place and rewrites the corpus. So a changed
  clip still arrives as a diff - a named line of text beside the new file - and the `cache` kinds put no binaries in
  git at all.

(D2, decided Dec 19: this split.)

### 5.5 What an app sees (as built; reviewed Dec 19)

An app with `.assets` gets a generated module named `assets`, written into the WriteFile folder its files are copied
into so that it can embed them (D6). Every row but a proxy mesh is an `Asset`, read by one call:

```zig
//! The assets of geno_dance, from assets/assets.zon - generated by zimr's asset pipeline (src/asset_pipeline.zig); ...
pub const geno_fbx: Asset = .{ .embedded = @embedFile("geno_fbx.fbx") };
pub const dance1_from_20s: Asset = .{ .embedded = @embedFile("dance1_from_20s.ztake") };
/// A row's file, embedded in the program - read as a test reads its own: `assets.<row>.bytes()`.
pub const Asset = struct { embedded: []const u8, pub fn bytes(asset: Asset) []const u8 { ... } };
```

* **One call, everywhere**: `@import("assets").<row>.bytes()` - in a page, a native program and a test alike. A proxy
  mesh is Zig source, so `@import("assets").<row>` is its module.
* **Tests** have one module of the whole table but the proxy meshes (`AssetPipeline.testModule`), handed to every
  test binary that compiles their tests. Its `Asset` READS its file, from the path the build gives (an options module,
  `addOptionPath`: the build records the file's contents, so a changed file reruns the tests that read it), once per
  process; a file that cannot be read stops the test, naming the row and the path. Not embedded, MEASURED (journal,
  Dec 19): Zig's own backend made the robot family's test binary 1.6 GB with every test's files in it, which Windows
  refused to start.
* **Loaders** are the ones that were there: `codecs.bvh.loadBakedTake` for a take, `robot_dance.Clip.fromBytes` for a
  clip; what reads a file row's text reads its bytes as before. Each refuses bytes of another kind by its magic
  (`NotABakedTake`, `NotABakedClip`).
* **Not built of the first design, and why** (the review): a typed `Baked(kind)` - one more type to learn, and the
  loaders' magic already refuses the wrong kind; `align(16)` copies - no loader views a section in place; the header's
  options and inputs MD5s, checked as the program compiled - a take is always the bake of its own row's options, so
  the check could not fail, and the fields were never read otherwise (ZTAKE001 lost them, 5.6).
* **Fetching later** (D6): a served page's fetched folder would be one more way to make an `Asset`; the code that
  calls `bytes()` would not change.

### 5.6 The formats (F1)

* `take` -> **ZTAKE001**: the magic, six words (the encoding, the frames, the channels, the moving channels, a frame's
  seconds, the skeleton text's length) - no MD5s since the review (5.5) - then the skeleton as BVH HIERARCHY text, so
  `codecs.bvh` reads it as flow_pack's player does;
  then the frames, every channel as f32 - the very numbers the BVH parser gives (D4) - and a channel that never moves
  stored once, which loses nothing. A header field names the encoding: f32 is the only one this version writes or
  reads, so 16-bit steps can come later without a new format. The 20-second dance: 600 frames x 243 moving channels
  = 0.58 MB, against 3.8 MB of text. The trainer's four minute takes (1,800, 1,080, 1,200 and 1,200 frames; 332, 145,
  135 and 135 moving channels): 4.3 MB, against 20 MB of text. (16-bit steps would halve both.) `flow_pack`'s
  ZFLOWRL1, 16 bits a channel, stays as it is: moving the night's rollouts to f32 would double flow_player's file.
* `clip` -> **ZCLIP001, unchanged**: the files it replaces, byte for byte, is S3's test.
* `character` -> **ZCHAR001**: the skinned mesh (positions, normals, UVs, four joints and weights a vertex, indices),
  the skeleton (names, parents, bind pose), the base-colour map as the FBX carries it.
* `model` -> **ZMODL001**: pbr3d's `Vertex` array as it is uploaded, tangents built; the indices (u16 below 65,536
  vertices); the material's factors; the five maps (5.8).
* `proxy_mesh` -> **`.zig` source, unchanged**: comptime reads it.

### 5.7 Projects

From S1, a project gets what zimr's own examples get, through the same code - so every zimr build tests it (D7):
* `Project.Config.assets` names the project's table (the template sets `assets/assets.zon`; null: no table), and
  `Project.App.assets` the rows an app embeds. A project's paths are from the project's root.
* Each package keeps its own corpus, beside its table (5.4), and its own `tree` store, `assets/baked/`.
* zimr's bakers are built once, in zimr's `build()`, and published to projects as `zbuild` and the APK packer
  already are (`PublishedEngine`), so a project bakes with exactly zimr's programs.
* `Project.bakeMesh` keeps working - a `proxy_meshes` row underneath - so no project's build.zig breaks.
* A project bakes its own files. zimr's captures are not in what a project fetches (`build.zig.zon`'s `paths` lists two
  files from `assets/`), so a project cannot name them, and `Project.zimrPath` still reaches the two it can.
* The template gains an `assets/` folder: the table with one row, and the README the collections get (5.9).

### 5.8 Textures, and why they come last (version 2, D1)

Decoded, the helmet's five 2048² maps are 5 x 16 MB = 80 MB (107 MB with mips), against 3.2 MB of JPEG: baked to
pixels, the page would be 25 times heavier to save a decode. The options, best first:
* **T1** Cap each map's size per target at bake time (1024 for pages: a quarter of the decode, about a third of the
  bytes), mips built at load. Needs a JPEG encoder - codecs only decodes - or an output larger than the JPEG.
* **T2** The browser's decoder: `createImageBitmap` and `copyExternalImageToTexture` through the bridge. Native code,
  off the main thread, no heavier page. Not baking: a page-side change.
* **T3** Decode on `jobs.zig` workers, the five maps at once. Not baking either.
* **T4** GPU block compression per target: BC7 for desktops, ASTC or ETC2 for phones, picked from the adapter's
  features. Uploads without decoding, a quarter of RGBA8 - still about 4 MB a 2048² map, encoders to write, and two
  or three copies of every map to ship.
* **T5** KTX2 with Basis Universal: one supercompressed file transcoded at load to whatever the GPU takes - what
  gltfpack and three.js do. A transcoder to port: several thousand lines.
* **T6** RGBA8 with mips, deflated (`std.compress.flate`). Only for small images: UI art, sprites.

Recommendation (Dec 19): after S0 has measured the decode on the phone, T1 or T2; T4 and T5 only for a need measured
after those. S0's phone column put the five maps at 565 ms, and its verdict named T3 first (2.3). Dec 20, for S5's
first decision: T2 keeps the pixels out of the page's memory - five decoded maps are 80 MB, and a wasm memory grows but
never shrinks - and the browser's decoder is native code; T3 keeps one decoder on every platform, and the pixels come
back through the page's memory.

### 5.9 Where the sources live (D5)

One copy of each source, under `assets/` by kind, each moved in the stage that brings its kind:

    assets/mocap/<collection>/      captures: lafan1/, and the takes made from them by hand before (S2)
    assets/robots/                  MJCF and OBJ robot models: humanoid*.xml, go1.xml, kuka/ (S3)
    assets/baked/                   the `tree` store: the checked-in clips, one file per row (S3)
    assets/characters/<name>/       skinned characters, their stances and bind poses: geno/, mixamo/ (S4)
    assets/models/, textures/, fonts/, audio/                                        (version 2, S6)

* Names lowercase snake_case, as mr_asset_pipeline asks and for the same reasons - Linux and URLs are case-sensitive,
  and the table's names become Zig identifiers.
* A README.md beside each collection keeps what a renamed file was called, where it came from, and its licence
  (`assets/lafan1/README.md` is the first).
* A cut made by hand becomes a row that cuts the original (`dance1_20s.bvh`): nothing derived is kept as a source.
* Files apps embed as they are - robot models, the stance BVHs a page parses - reach them through the table's
  `files` list: copied as they are into the app's `assets` module, no baker. So no example keeps a copy of its own.
* The table's paths are from the repo's root, so a file that stays where a test holds it - Geno's model fixture,
  `src/tests/fixtures/robot/geno.xml` - is named where it is.
* The checkout loses about 44 MB of copies; git's history keeps them, and rewriting it is no part of this plan.

## 6. The stages

Each stage ends green - lint, the tests its change reaches, the pages it touches compiled for the web, every replaced
file proved equal - and is reread before the next begins. S0 to S3 are done (the journal holds each one's checks);
what is left is ordered by what the phone measured (2.3), as D8 decided (Dec 20): S3b closes version 1, the helmet's
maps come next, Geno's character once his pages feel slow.

* **S0 MEASURE - DONE (Dec 19).** No pipeline yet. A native program (ReleaseFast) and a page (ReleaseSmall, on Simon's
  phone) that run every embedded asset's real loader and print milliseconds and bytes: BVH -> take, FBX -> skinned
  model, GLB -> model with each map's decode on its own line, PNG, TTF -> atlas, Vorbis, MJCF -> model, each clip's
  retarget or copy. And each standalone's wasm split into code and data; and how long the clip baker takes to compile,
  ReleaseFast, after a robot.zig edit (the cost D2 weighs). EXIT: the table in this file's section 2.3, and a line per
  kind - bake it, or not - by its cost on the phone.
* **S1 THE MECHANISM, ON WHAT IS ALREADY BAKED - DONE (Dec 19)** but for two checks of its EXIT, the sandbox's bytes and
  the template's whole check, moved to S3b. `assets/assets.zon` holding only the two proxy meshes; the reader, the
  WriteFile folder, the generated module, `App.assets`, the corpus and its two steps. `helmet_sw`, `shadowmap_sw` and
  the two native verify programs take their proxies from it. The same for projects (5.7, D7): `Project.Config.assets`,
  `Project.App.assets`, the bakers published, `Project.bakeMesh` on a row, the template's `assets/` with one row. EXIT:
  the generated `.zig` byte-equal to today's `bakeMesh` output; a planted change to `mesh_bake` turns `asset-corpus`
  red; the same bytes from Simon's laptop and the sandbox; the template project building with its row baked.
* **S2 TAKES - DONE (Dec 19) for the pages and the tests**; the trainer's four takes and the captures' move are in S3b.
  `bake_take`, ZTAKE001 (f32), `Take.fromBaked`. The pages that embed BVH text take it baked; the trainer's four minute
  takes too. The captures move to `assets/mocap/`; `dance1_20s.bvh` (bvh_trim's cut, four copies) becomes a row cutting
  its original; the copies in example folders go. EXIT: every baked take equal, value for value, to `readTake` of the
  same text; the trainer's dry run reading the same numbers; no capture twice in the tree.
* **S3 CLIPS - DONE (Dec 19)** but the moves - the clips to `assets/baked/`, the robot models - in S3b.
  `robot_bake_clip` takes robot_clip_bake's jobs and robot_geno's cuts as rows; the clips stay in the tree (store
  `tree`), one copy each, in `assets/baked/`. Tests and pages embed them through `assets`; the `openFile ...
  SkipZigTest` reads go. The robot models move to `assets/robots/` and reach the pages that embed them as they are
  through the table's `files` (5.9). EXIT: every one of the 11 clips rebaked byte-equal to the file in the tree before
  any consumer moves; the trainer's dry run unchanged; no clip and no robot model twice in the tree.
* **S3b VERSION 1's CLOSE-OUT.** Small steps, each its own commit and its own quick checks:
  1. The trainer's four minute takes onto baked takes (`character_flow.readTake`, `tools/geno_trainer.zig`): with the
     robotgpu session's word, since they feed every night, and the motion matching session's, which adds a take
     reader beside `readTake`; never on a night's eve. EXIT: the trainer's dry run reads the same numbers.
  2. vk_host_test's embedded getup.zclip read through its row (`flex2_getup`). EXIT: vk-host-test's clip checks pass.
  3. D5's moves for version 1's kinds, lowercased, a README beside each collection keeping the old names: the captures
     to `assets/mocap/lafan1/` and `assets/mocap/<collection>/`, the robot models' copies deleted (D9), the checked-in
     clips to `assets/baked/`; and, with D8, Geno's FBX, stance and bind pose to `assets/characters/geno/` and
     the Mixamo files to `assets/characters/mixamo/` too (moved now, baked in S4 or never). The copy
     `src/tests/fixtures/robot/geno_stance.bvh` deleted. Each move posted on the board before it lands (9).
  4. The table's path rule (3.3), on in the same commit as the renames. EXIT: a row naming `Geno.fbx` fails at its
     line. DONE Dec 20, with step 3.
  5. The table's completeness (3.3), in `asset-corpus`. EXIT: a file planted under `assets/` is listed; the eight of
     3.2 are listed (3.2 names their readers) - and the font nothing reads goes, on Simon's word. DONE Dec 20, but
     the font.
  6. S1's two open checks: `asset-corpus` in the sandbox holding the same lines (R3); `template-check` whole. The
     template's check DONE Dec 20; R3 is left for the cloud sandbox (Simon, Dec 20: "Leave the Linux check for the cloud
     sandbox") - its next session runs `zig build asset-corpus` there; WSL's Zig is too old (0.18.0-dev.753).
  7. asset_costs rebuilt and read on the phone once more, with the get-up's baked take.
  EXIT of version 1: every EXIT above met; each source of version 1's kinds once in the tree, at a lowercase path.
* **S5 THE HELMET's MAPS (version 2's first stage; it was "models"; its own plan: `helmet_maps_plan.md`).** 565 ms on
  the phone, the largest cost a page pays at its start. Planned again before it starts, with the plan's procedure, from
  2.3 and 5.8: its first decision is T2 or T3 (5.8), then T1 where a page draws the maps small, T4 or T5 only for a need
  measured after those. The glTF's own parse and mesh (9.5 ms together) ask for no model format: ZMODL001 waits for a
  model that does. EXIT: the helmet page's start on the phone, against 565 ms.
* **S4 CHARACTERS, once the start of the pages that load Geno is felt** (his FBX: 59 ms on the phone, three pages):
  `bake_character`, ZCHAR001, `SkinnedModel.fromBaked`. EXIT: the skinned mesh's vertices, weights and bind pose equal
  to the FBX path's; geno_dance on the phone, side by side with the build before.
* **S6 THE REST OF THE SOURCES - DONE (Dec 21 to 23; Simon: "Yes continue").** Models, textures, fonts and sounds move
  under `assets/` (`models/`, `textures/`, `fonts/`, `audio/`) and are read through the table; the completeness notes
  become failures; `build.zig.zon`'s `paths` and the readme follow. Measured Dec 21: 188 tracked data files, 11 sets
  of copies holding 7.7 MB (bunny.obj three times, 2.4 MB each; sample.ogg and test_sine.wav twice, one copy in
  src/assets/; the UI font three times; smiley.png three times; five pairs of example images), and pages reading
  files around the table, by path or through a module build.zig makes. Its steps, each its own commit:
  1. The UI font's unread copy and its licence deleted. DONE Dec 21.
  2. The copies made one: each duplicated file one source under `assets/<kind>/`, a `files` row, its readers on the
     row. DONE Dec 21 (tests/snapshots' three equal PNGs are a test's inputs, and stay).
  3. The single files pages embed by path or through a module: rows, under `assets/`. raylib's pictures, greenman, the
     normal map's tiles, asset_costs' own embeds, and the sets by folder rows (S6-b: goban's sounds, the go page's
     photos, robot_3d's meshes) DONE Dec 21. flow_player's recording, which a night's packer writes in place, to
     assets/mocap/flow/ DONE Dec 22. That day every `@embedFile` of every tracked Zig file was resolved: Dec 21's
     inventory, made by searches, had missed four sets. The two sounds, in the tests of codecs, sound and the features
     (the files now in assets/audio/), tools/vorbis_reference's nine streams and the four compiled shaders of
     src/spv2wgsl.zig's tests are read through rows, DONE Dec 22. The robot family's 73 `@embedFile`s of 16 fixtures
     (D10) and motion matching's four, DONE Dec 23 with the leader's agreement and Bob's: 12 new rows, each file
     where its tests hold it (D9). Four of the robot files are the engine's own constants as well
     (`zimr.robot_geno_model`, `robot_humanoid_model`, `robot_go1_model`, `robot_geno.bind_bvh`): it embeds them by
     their rows' names, as the pages do the fonts (S6-a, `shared_file_rows`). goban's 1,817 problems, embedded
     3,761 times in the index their converter generates, stay as they are for now (S6-c).
  4. The two fonts and the two sounds every page can embed, through modules of their rows (S6-a). DONE Dec 21.
  5. The completeness notes made failures; `build.zig.zon`'s `paths` and the readme. DONE Dec 21.
  EXIT: no asset twice in the tree, none read around the table; every page builds. The second is held by a check, not
  by a search (S6-d): the lint rule `embed-by-path`, in tools/zimrlint.zig, fails an `@embedFile` of a data file's path,
  but for exceptions named where they are: there is one, goban's index (S6-c). MET Dec 23. The rule does not see a
  file opened by its path when a program runs; searched for by hand that day, one is left on purpose: the
  raytracer's dragon (6 MB, fetched or read only when it is asked for: D6's later). The other, one module of Tint's
  corpus, whose name has capitals, which the table refuses (3.3), now stands in its test as its words
  (src/spv2wgsl.zig).
* **S7 LATER**, each only on a measured need: the UI font's atlas (19 ms, on nearly every page), a run-time folder for
  the served launcher (J), Geno's model fixture as a kind (robot_geno holds it byte-equal like the clips), the motion
  matching plan's starter set (its D3) as ordinary `take` rows.
* **Not this plan's:** the whole sample's Vorbis decode, 813 ms on the phone - the sound plan's mixer, decoding as it
  plays (2.3).

## 7. Decisions

**Open:** none - S6-c decided (Dec 22).

**Proposed with D8, and agreed at its read-back (Dec 20):** what 3.3 takes - the path rule at the
renames, completeness as notes and then failures, dep files for a baker that finds its own inputs, per-kind defaults
when a kind needs them; and a page's change compiled for the web before it merges (9).

**Until Dec 20:** none open - all seven taken, listed back, and agreed with the proposed defaults below ("Agree,
final", Dec 19).

**Proposed, and taken unless Simon says otherwise in the final read-back:** a format per kind (F1); one baker program
per kind; bakers ReleaseFast for the baseline x86-64; the header's input and option MD5s checked at load (WITHDRAWN
Dec 19, the review: a take is always the bake of its own row, so the check could not fail - 5.5); ZTAKE001
with an encoding field (f32 only, D4) and ZFLOWRL1 left as it is; asset names snake_case identifiers;
`dependOnFileContents` and `dependOnDirectoryContents`, never `poisonCache`, for anything the pipeline reads at
configure time; the corpus beside its table (`assets/asset_corpus.txt`, D7); `Project.bakeMesh` kept, on a row.

**Decided:**
* **D1 (Dec 19): (a)** - "Measure first, then the mechanism and mocap." Version 1 is S0 to S4: the measurements, the
  mechanism on what is baked already, takes, clips and Geno's skinned mesh. PBR models (S5) and textures (5.8) are
  version 2, planned again once S0 has measured the helmet's decode on the phone. Rejected: every kind at once (b),
  models and textures first (c), the mechanism alone (d). Its order AMENDED by D8 (Dec 20), once S0 had measured:
  version 1 ends at S3b, and Geno's skinned mesh waits for his pages to feel slow.
* **D2 (Dec 19): (a)** - "Split by baker: cache for codec bakers, clips checked in." Takes, Geno's skinned mesh and
  the proxy meshes are baked into the zig cache and never enter git; the clips, whose baker needs the robot family,
  stay in the tree, embedded from it; one corpus (5.4) pins both, and its refresh rebakes the clips in place.
  Rejected: everything in the cache (b) - every robot.zig edit would rebuild the clip baker and rebake the 11 clips
  before anything embedding a clip could build; everything in the tree (c). To be raised again only if S0 measures
  the clip baker's compile at a few seconds.
* **D3 (Dec 19): (a)** - "One ZON table, read at configure time." `assets/assets.zon`, parsed by
  `std.zon.parse.fromSlice` when the build configures and registered with `b.dependOnFileContents` - an edit costs a
  reconfigure, not a recompile of the build runner. Rejected: a folder walk with extension rules and `.zon` beside
  each file (b) - a clip has no one file to hang on, and one capture feeds several rows; rows in Zig inside build.zig
  (c).
* **D4 (Dec 19): (b), for now** - "B for now." Every take is stored as f32, the numbers the BVH parser gives, for
  pages, tests and the trainer alike: one encoding, and nothing a night or a test reads can move. ZTAKE001's header
  names its encoding, so 16-bit steps can be added later for pages that only show motion, if their weight asks for
  it; until then ZFLOWRL1 stays flow_pack's format. Not taken now: 16-bit for viewer pages only (a); 16-bit
  everywhere (c).
* **D5 (Dec 19): (a)** - "Move sources under assets by kind, delete the copies." Each kind's sources move under
  `assets/` in the stage that brings the kind - captures in S2, robot models and the checked-in clips in S3,
  characters in S4, the rest in version 2 (S6) - lowercased, a README beside each collection for original names and
  licences; the copies in example folders are deleted; files embedded as they are reach apps through the table's
  `files` (5.9). Rejected: every file left where it is (b); the copies deleted with nothing reorganised (c).
* **D6 (Dec 19): (a)** - "Embedded, as today; fetching later." Every baked file is embedded in the program through
  the app's `assets` module: nothing new in the engine, no loading states, one file for a standalone. A folder that
  served pages fetch (J) stays in S7; the loaders take the module's typed values, so it can be added behind them
  without app changes. Not taken now: (b).
* **D7 (Dec 19): (a)** - "Same table and asset list for projects from S1." `Project.Config.assets` and
  `Project.App.assets` from S1, the same code zimr's examples run; each package's corpus and `tree` store beside its
  own table; zimr's bakers published to projects; `Project.bakeMesh` kept on a row; the template gains `assets/`
  (5.7). Rejected: zimr's own examples first (b).
* **D8 (Dec 20): (a)** - "Helmet maps first, Geno's character when his pages feel slow." After S3, S3b closes version 1
  - version 1 is S0 to S3b - and version 2 begins with the helmet's maps (S5), the largest cost a page pays at its
  start (565 ms on the phone). Geno's character (S4: 59 ms, three pages) waits until his pages feel slow; his files and
  the Mixamo files move in S3b with the other sources (D5). Amends D1's order. Rejected: S4 before version 2, as D1
  had it (b); the asset work resting after S3b (c).
* **D9 (Dec 20): (a)** - "A". Each robot model keeps one copy, where its tests hold it (`src/tests/fixtures/robot/`,
  as 5.9 keeps Geno's); the 12 pages that embedded a copy beside them read it through a `files` row, and the 15 copies
  go. Not moved to `assets/robots/`: the tests' 41 `@embedFile`s inside `src/` cannot reach `assets/`, and rewriting
  them would touch 22 files of the robot family. Refines D5 for the robot models. Rejected: all of them under
  `assets/robots/`, the 41 reads rewritten (b); the copies kept (c).
* **D10 (Dec 20)** - "I think I am willing to try to make our system as simple and uniform as possible, and use
  assets everywhere, even if sometimes it does not really give anything." Every file a program or a test reads goes
  through the table, baked or not: uniformity is reason enough. Read as (to confirm at the next read-back): S6 - the
  rest of the sources read through the table - is the plan's, no longer waiting for a measured need, and the
  completeness notes become failures when it ends; a file that stays where its tests hold it (D9's robot models) is
  still read through its row - the robot family's 41 `@embedFile`s included, in the robotgpu session's files, with
  its agreement and at a time it chooses. Bakes made for SPEED (S7) still wait for a measured need: D10 is about where
  every file is read from, not about baking. CONFIRMED Dec 21 with S6's start (Simon: "Yes continue").
* **S6-a (Dec 21): (a)** - "Yes, correct that sentence, and leave the pages alone." The two fonts and the two sounds
  every page can embed (`atkinson_mono_ttf`, 291 pages; `roboto_mono_ttf`, 14; `sample_ogg`; `test_sine_wav`) are rows
  of the table, and build.zig gives each to every app as a module of the row's own name (`shared_file_rows`), so a
  page's `@embedFile` stays as it was. Rejected: every page reading `@import("assets")` and listing the row (b).
* **S6-b (Dec 21): (a), a folder row** - "Decide for me. Proceed", so decided here. Files read together share one row
  naming their folder and their extension; `@import("assets").cats.files()` gives them in the order of their names, and
  a file put in the folder is in the next build. Four rows: the go page's 85 photos, goban's two sets of five sounds,
  the KUKA's eight meshes. Rejected: a row a file (b), about 100 rows, each listed again in build.zig.
* **S6-c (Dec 22): (a), goban's problems stay as they are, for now** - "Yes, leave goban's problems where they are for
  now." 1,817 SGF files that `goban_problems_tool.zig` writes into examples/goban/problems/ with their index,
  `index.zig`, which embeds each by path beside its level, its kind and its later starts: the generated index is their
  table, and a row would give the bytes without the rest. An exception to D10, written down. "For now": 872 of the 1,328
  problems goban plays are Cho Chikun's, with no permission recorded (LICENSE; examples/goban/problems/SOURCE.md), and
  which of them stay comes first. Not taken: a folder row, `Folder` gaining a look-up by name for the index to use (b);
  one SGF collection a book, as the books came, each a `files` row - 5,495 files become about ten, and the converter
  changes (c), the one to look at if they are ever touched.
* **S6-d (Dec 22): the linter holds S6's exit** - "Yes do it", to a lint rule that fails a build when a data file is
  embedded by its path. `embed-by-path` judges the NAME: a folder in it, or an extension, makes it a path; what the
  build gives a module has neither (`cube_fs_wgsl`, `roboto_mono_ttf`); source text (`.zig`, `.wgsl`, `.html`) is the
  program, not something it reads. One exception: goban's generated index, by a directive that its converter writes in
  it (S6-c); the robot family's fixtures and motion matching's were named in the rule until their rows came, on Dec 23.
  Rejected: asking the disk whether the name is a file beside the source. It gives the same answer on today's tree, but
  a source linted before its data file came would keep its stamp of "clean", and a data file that build.zig hands over
  under its own name (`addAnonymousImport("scene.glb", ...)`) would pass, around the table all the same.

## 8. Risks

* **R1 A slower day loop.** Any baker on a build's path costs its compile once and its run after each change. The
  `tree` store keeps the robot's baker off it; S1 measures what the codec bakers add to a cold build of one page and
  to `zig build` of everything.
* **R2 Training data changed by accident.** The trainer's clips and takes feed every night. S2 and S3 prove the baked
  numbers equal before any switch, and switch nothing while a night is running.
* **R3 Two machines, two outputs.** If a baker's bytes differ between Windows and Linux (floating point, a library
  routine), the corpus fails on one of them. Baseline-CPU bakers and S1's cross-machine check; failing that, the
  corpus keeps an output per machine, as the WGSL corpus keeps up to three per shader.
* **R4 A large aligned embed compiles slowly.** `@embedFile(...).*` copied into an `align(16)` constant is untried at
  megabytes. S1 tries a 5 MB file; the fallback is one copy at load.
* **R5 Third-party terms.** LAFAN1 is CC BY-NC-ND 4.0 and Mixamo's files have their own terms; baked derivatives
  (cuts, retargets, quantized frames) are adaptations of them. zimr already ships such files (the `.zclip`s); the
  pipeline adds no new kind of use, but makes more of them.
* **R6 Two sessions, one build.zig.** The wiring lands in build.zig, which other sessions edit. New files first; the
  build.zig changes in one announced edit, at a point where the other session's work there is committed.

## 9. Rules of the work

* `share-tree-with-sessions`: additions before modifications, each step compiling; tell the other sessions what
  changes in build.zig and when, and which files move before a stage moves them (D5) - a move breaks their exact-text
  edits and paths as surely as an edit does.
* Every build.zig edit lands configuring: one session's half-made edit stops every other session's build at
  configure. Make the whole change in a scratch reading first, then land it in edits that each leave it whole.
* Nothing that feeds a night changes without its numbers proved equal; nothing at all while a night is running.
* Every baker is a quick check: seconds to run on the minute's takes, its own test root.
* No long runs by day; the bake of everything is not one.
* A page's change is compiled for the web before it merges - `check -Dplatform=web -Dfocus=<its pages>`, which on
  Windows compiles them since Dec 20 (it compiled none before: 3.3), or the pages' own web build - and a commit names
  what `--summary all` showed, not what the command was meant to do (Dec 20, the 15 pages).
* Paths are compared with `/` between their parts, whatever the machine (3.3).

## 10. Journal

* Dec 19 - v1 DRAFT. Read: mr_asset_pipeline (README, AssetPipeline.zig, ext.zig, issue #1); build.zig's asset wiring
  (`bakeMesh`, the `configure*` hooks, the trainer's embeds, `Project`); robot_clip_bake.zig, robot_geno.zig's baking
  test, flow_pack.zig, lafan_db.zig; the loaders (`pbr3d.Renderer.loadGltf`, `character_flow.readTake`,
  `Clip.fromBytes`); drecon2.md 0h; the Zig std's configure-dependency API. Measured: mesh_bake on the helmet (1.2 s,
  Debug); the duplicates (44 MB of 123); the dance's moving channels (243 of 450); the page and trainer sizes.
* Dec 19 - D1 decided, (a): measure first, then the mechanism and mocap. Version 1 is S0 to S4; S5 and the textures
  are version 2. S0 also measures the clip baker's ReleaseFast compile after a robot.zig edit, the cost D2 weighs.
  D2 asked next.
* Dec 19 - D2 decided, (a): the codec bakers' files in the cache, the clips checked in, one corpus over both. D3 asked
  next.
* Dec 19 - D3 decided, (a): one ZON table, read at configure time. Measured for D4: the trainer's four takes are 4.3 MB
  as f32 and 2.2 MB as 16-bit steps, against 20 MB of BVH text (5.6). D4 asked next.
* Dec 19 - D4 decided, (b) for now: every take f32. Revised: 5.2's draft rows lose `precision`; 5.6's ZTAKE001 is f32
  with an encoding field for later; S2 no longer moves flow_pack and flow_player; ZFLOWRL1 stays. D5 asked next.
* Dec 19 - D5 decided, (a): sources under `assets/` by kind, the copies deleted. Revised: 5.9 written (the layout,
  READMEs, the table's `files` for what is embedded as it is, paths from the repo's root); 5.2's draft rows rewritten
  to those paths; S2 to S4 each move their kind's sources; S6 is the rest, in version 2. D6 asked next.
* Dec 19 - D6 decided, (a): embedded, as today; fetching later. Revised: J marked later, 5.5 says how a fetched path
  could stand behind the same values. D7, the last open decision, asked next.
* Dec 19 - D7 decided, (a): projects from S1. Revised: 5.7 written out (the config fields, a corpus and `tree` store per
  package, the bakers published, `Project.bakeMesh` kept); the corpus moved beside its table, `assets/asset_corpus.txt`,
  so a project's sits beside its own; S1 covers projects. Every decision listed back to Simon.
* Dec 19 - FINAL. Simon: "Agree, final. Implement." Implementation starts at S0.
* Dec 19 - The other sessions told (the flow page's, the robotgpu one's); both agree to the build.zig additions. The
  robotgpu session: the fourteenth night launches at 22:00 tonight from `zig-out/windows/ninth` (the trainer built,
  its `.zclip`s embedded, the takes read from `zig-out/windows/ninth/lafan`) - that folder is left untouched, and the
  trainer's `@embedFile` paths must keep building in case it is rebuilt. And `tools/geno_trainer.zig`, robot_lab.zig,
  robot_latent_kit_tests.zig, robot_track_resident_tests.zig and the robotgpu files are that session's, uncommitted.
  So S2 and S3 split: the bakers, formats and loaders, and the pages, first; the moves of the trainer's sources and
  clips and the trainer's switch only after the night has ended and with that session's word. S0 measures the clip
  baker's compile in S3 instead, when the baker exists.
* Dec 19 - S0 begun: `examples/asset_costs/asset_costs.zig` (19 rows, one a frame) and its build.zig row and hook
  (`configureAssetCosts`, embedding each asset from the file its pages or the trainer take it from).
* Dec 19 - S0's native half done: the table in 2.3 (Windows, ReleaseSafe), and every page's wasm split into code and
  data (2.3). The page leaves the trainer's 10 MB take out (only the native build measures it): 23.5 MB standalone,
  sent to Simon for the phone's column - pending. A headless run cannot time anything (its clock stands still within a
  frame), so the native numbers come from the windowed program, run for a minute. Its catalog entry (src/web/
  manifest.json) was needed: `checkGalleryCatalog` refuses an app without one.
* Dec 19 - S1 done but for two checks. Written: `src/asset_pipeline.zig` (the table's reader, the bakes, the generated
  `assets` module, the corpus runs), `tools/asset_corpus.zig` (check and refresh, four tests of its own),
  `assets/assets.zon` (three proxy rows: helmet_proxy, bunny_proxy and the cel check's finer cel_bunny_proxy, which was
  a third bake hidden in build.zig), `assets/asset_corpus.txt` (pinned). build.zig: `App.assets`,
  `AppContext.asset_pipeline`, `buildAppModule` importing `assets`, the pipeline beside the mesh baker in `build()`,
  `asset-corpus` (tier invariants) and `asset-corpus-refresh`, the corpus tool published to projects;
  `configureHelmetSw` and `configureShadowmapSw` no longer bake, and the two native checks take their bunnies from the
  table. Projects (D7): `Project.Config.assets`, `Project.App.assets`, the project's corpus steps (its `check` holds
  them); the template names `assets/assets.zon`, a table of commented examples. Checks: the pipeline's helmet_proxy.zig
  is byte-equal to the bake `bakeMesh` makes (MD5 0908f48c..., same baker, same arguments); a planted change to
  mesh_bake's glTF header turned `asset-corpus` red on helmet_proxy alone (the bunnies take the OBJ path), reverted
  green; helmet_sw and shadowmap_sw build, and shadowmap-sw-verify and cel-shading-verify run clean on the generated
  module; the template's `asset-corpus`, with a temporary `files` row named by myproject1, read the project's table,
  baked the row and held it from the project's root (reverted after). Lint and layout clean. Left: the same bytes in
  the cloud sandbox (needs a sandbox session), and `template-check` whole (gate tier: Simon's, or the next gate run).
  One lesson, written into the rules: a build.zig edit must configure at every step - the pipeline was first declared
  in `buildTools`, out of `build()`'s scope, and the flow session's builds stopped at configure for some minutes.
* Dec 19 - S2 begun (stopped at the usage limit; the tree configures, lints clean, `asset-corpus` green):
  * DONE: ZTAKE001 in `codecs.bvh` (`bakeTake`, `loadBakedTake`, `baked_options_md5_offset`, error `NotABakedTake`),
    four tests (synthetic, window, refusals, 2FeetJump), all green; a mutation of the loader (frame 2 skipped) seen red
    on the test's own line. `tools/bake_take.zig` written (not yet built: no build.zig step). The pipeline knows
    `takes` rows (`TakeRow`, options `first=<f> count=<n>`), bakes them with `Bakers.take_bake` (optional until
    built), embeds them through `bakedFromItsRow`, a compile-time check of the header's options MD5, and gives them
    corpus rows.
  * Design change from 5.5: no shared `Baked(kind)` type - the generated module declares plain bytes, and each new
    format's header puts the options MD5 at bytes 8-40, checked as the program compiles (better than at load). The
    inputs MD5 is the corpus's to check: configure does not read inputs.
  * NEXT: build.zig - the `bake_take` exe (its own codecs module, as mesh_bake's; ReleaseFast, baseline CPU) into
    `Bakers.take_bake` and `PublishedEngine`; takes rows in assets/assets.zon (dance1_20s = assets/lafan1/
    dance1_subject2.bvh first=1200 count=600 - today's dance1_20s.bvh is that window re-printed by bvh_trim with fewer
    digits); switch the pages (geno_dance, mocap_viewer, dance_track, robotgpu_sidebyside, geno_fit, geno_track,
    getup_frames, flow_player's bind pose: `codecs.bvh.parse(gpa, bytes, null)` -> `codecs.bvh.loadBakedTake(gpa,
    assets.<row>)`), then delete their copies (D5). The trainer and the lafan1 moves wait for the night's end.
  * S0's phone column still waits on Simon's run of asset_costs.html.
* Dec 19 - S2's pages done; PAUSED here on Simon's word ("Put the tree in a relatively clean state and pause").
  * build.zig builds `tools/bake_take.zig` (ReleaseFast, baseline CPU, its own codecs module), hands both bakers to the
    pipeline and to projects (`PublishedEngine.asset_bakers`), and runs the take baker's tests before `asset-corpus`.
  * The table: four takes (dance1_from_20s = dance1_subject2 from frame 1200 for 600, dance2_first_10s,
    fall_and_get_up, walk) and two `files` rows (geno_stance, geno_bind: small single-frame BVH read as text, because
    `robot_geno.readPose` parses its own bytes and robot files are not this stage's to change). Corpus pinned, 9 rows.
  * The pages on the table: mocap_viewer (a third branch, a baked take told by its magic, so dropped files still
    work), geno_dance, dance_track, robotgpu_sidebyside, geno_fit (`codecs.bvh.parseOrLoadBaked`, new), geno_track,
    getup_frames, flow_player. All eight build for the web; mocap_viewer and geno_dance seen dancing in headless
    Vulkan captures (the built-in browser has no WebGPU). mocap_viewer's wasm 5.3 -> 2.1 MB.
  * D5 for them: 14 example copies deleted, each first proved byte-equal to the file that replaces it (or, for
    geno_fit's dance.bvh, a cut the row now makes). LEFT: examples/geno_dance/dance1_20s.bvh, still read from disk by
    tests in draw3d, robot_control, robot_dance, robot_mjcf, robot_mocap_tutorial and ragdoll_bvh_test (and by
    asset_costs' text-parse row), and examples/geno_track/walk.bvh, read by robot_geno - they go with S3, when tests
    take their assets through `assets` modules.
  * asset_costs gained a row: the baked 20 s dance's load, beside its text's parse.
  * NEXT when resumed: S2's trainer half (after the night, with the robotgpu session), then S3.
* Dec 19 - WORK MOVES TO A BRANCH. Simon: "You are now Charlie. You can create a branch like what bob did and continue
  working there." Branch `zimr_charlie`, a git worktree at `C:\dev\zimr_charlie`, made from main at 5eb7b550 (main had
  just taken S0 to S2's pages as 0f81509c); its own .zig-cache and zig-out. Merges into main, and pushes, wait for
  Bob's sync plan or Simon's word (claude.md, "EVERY AGENT WORKS IN ITS OWN BRANCH"); nothing committed in the branch.
* Dec 19 (branch) - The characters' FBX by `files` rows instead of S4's ZCHAR001: S0 measured Geno's FBX at 14 ms
  natively, so a new format buys little; what it cost was four copies. `geno_fbx` and `drop_kick_fbx` rows; geno_dance,
  flow_player and geno_fit embed them; the four copies deleted (each proved byte-equal to assets/). S4's format stays
  open for when the phone's column asks for it.
* Dec 19 (branch) - S3's baking half DONE. `src/robot_bake_clip.zig` (copy onto Geno, or retarget onto a robot, every
  input an argument; read back before writing; two tests) built ReleaseFast for the baseline CPU as `Bakers.clip_bake`;
  the pipeline's `clips` rows (store `tree`: programs embed the checked-in file, the corpus bakes afresh and compares,
  the refresh rewrites in place). Twelve rows - nine Geno copies (robot_geno's baking test's cuts, mirrored ones
  included) and three humanoid_flex2 retargets (robot_clip_bake's jobs). EXIT MET: every one of the 12 fresh bakes is
  byte-equal to the file in the tree, the IK retargets included; a window moved by one frame turned geno_walk alone
  stale (red, restored); the refresh rewrote all twelve with no byte changed (git: no clip modified).
* Dec 19 (branch) - S3's pages: geno_lab, geno_mirror, geno_ppo, geno_train, getup_frames, getup_train and track_train
  embed their clips (and humanoid_flex2's MJCF, a `files` row naming the test fixture) through `assets`;
  configureGenoMirror is gone and configureGenoLab no longer embeds the clip; five copies deleted (two getup.zclip,
  three humanoid_flex2.xml). All seven build; lint clean; corpus 24 rows, 0 notes.
* LEFT in S3, all touching files the main-branch sessions are editing, so waiting for a word on how the branches meet:
  the robot tests that open clips and captures from the working directory (robot_dance, robot_latent,
  robot_latent_kit_tests, robot_world, draw3d, robot_control, robot_mjcf, robot_mocap_tutorial, ragdoll_bvh_test) onto
  `assets` modules; robot_clip_bake.zig and robot_geno's baking test retired in favour of the rows; the trainer and
  vk_host_test onto the table (after the night). Then the moves of assets/lafan1 and the robots (D5).

* Dec 19 (branch, evening) - S3's TEST HALF, part 1 (Simon: "Yes, go ahead with the S3 test half"). One `tests` module
  (`test_assets` in build.zig, 31 rows) handed to every test binary that compiles the files whose tests read assets:
  the fast roots' (`FastTestWiring.test_assets`), the engine's (`HostTestWiring.test_assets`, and wgpu-diff's), and the
  clip baker's tests - now on a module of their own, filtered to the baker's two (the baker reaches robot_dance,
  robot_track, robot_geno and robot_mjcf by path, so `asset-corpus` had been running all their tests in ReleaseFast).
  An `@import("assets")` that only test code reaches costs a program nothing: Zig resolves it only where a test
  block is analysed (checked on this compiler: an exe with one builds, its test binary without the module does not).
  * NOT EMBEDDED, MEASURED: the first version embedded every row as the pages do, and the robot family's test binary
    came to 1.6 GB (robot_ppo_track_tests' 1.0 GB) - Windows refused to start either (`InvalidExe`). A test binary
    holds the tests of every file its root reaches by path, so every test's assets were in each. Zig's own x86-64
    backend, the quick tests' (Debug): a 9 MB file embedded in an empty test made 80 MB of binary against 21 MB
    without (stripped, 69 MB; LLVM, 11 MB). So the tests' module (`AssetPipeline.testModule`) gives each row as an
    `Asset` whose `bytes()` reads the baked file from the path the build gives (an options module, `addOptionPath`:
    the maker records each file's contents, so a changed file reruns its tests), once per process, from the page
    allocator; a file that cannot be read panics with its row and path, and a take's header is held to its row's
    options MD5 there, as the pages' module does at compile time.
  * Rows added: files `humanoid_xml`, `geno_xml`, `lafan1_geno_stance` (not geno_stance: another skeleton),
    `two_feet_jump_bvh`, `dance1_300_frames_bvh`, `dance1_fbx`, `static_mesh_fbx`, `walk_bvh`, `fall_and_get_up_bvh`
    (text, for `character_flow.readTake`, which reads text and feeds the trainer - unchanged until after the night);
    takes `run`, `dance2` (whole, for robot_dance's reference set and robot_track).
  * dance1_20s.bvh PROVED the `dance1_from_20s` row's window before any test moved to it: a temporary test held its
    parse to frames 1200 to 1799 of dance1_subject2's, value for value (passed; one frame earlier failed on its own
    line), and bake_take's read-back holds the baked take to the same window. So the tests that parsed it load the
    baked take (`codecs.bvh.loadBakedTake`). examples/geno_track/walk.bvh is assets/lafan1/walk1_subject2.bvh byte
    for byte (one MD5).
  * Converted: robot_mjcf (38 reads), draw3d (12), codecs (16 - its three disabled tests keep `bvh_readFixture`, for
    fixtures that are not vendored), ragdoll_bvh_test, robot_dance (`Dance` without its bytes; the reference set on
    the four takes), robot_latent and robot_world (the baked walk), robot_latent_kit_tests (`FleetSetup.initFrom` takes
    the clip's bytes; its missing-file test now holds bytes that are no clip to `error.NotABakedClip`, leaking
    nothing), robot_bmpc_dance, robot_control (its fixtures `@embedFile`d, as the file's other tests do),
    robot_track and robot_ppo_track_tests (`loadClip` on a baked take), gpu_learn_tests and character_flow (the walk's
    and get-up's text). Every `catch return error.SkipZigTest` / `catch return` on a missing file went with its read:
    a missing asset now panics with its row and path. Counts held to the files before conversion: robot_mjcf 81 pass
    4 skip, codecs 221/5, robot_dance 92/11 - each the same before and after.
  * Checked: the 13 converted roots and the robot union, 2,144 tests passed, 210 skipped, 203/203 steps; `check`
    (every test and tool compiled) 853/853; the slow tests that read the new takes - robot_dance's reference set
    (`run`, `dance2`) and robot_track's "a record remembers which clip" (`run`) - pass; lint clean; `asset-corpus`
    35 rows, 0 notes after the refresh (no clip file changed).
  * LEFT for part 2, waiting for the night and the robotgpu session's word (their files): robot_geno's ~50 reads
    (`readAsset`: geno.xml, the whole LAFAN1 captures, walk.bvh, its clips) and `GenoTask.init` with its callers in
    robot_dynaflow_tests; robot_geno's baking test and robot_clip_bake.zig retired; robot_mocap_tutorial (its page
    teaches reading a capture's TEXT - Simon's call: the baked take, or the text through a `files` row); then
    examples/geno_dance/dance1_20s.bvh and examples/geno_track/walk.bvh deleted.
* Dec 19 (branch, evening) - Part 1 merged and pushed as 9f342e2e (rebased on the robotgpu session's 34a865f1, git
  merging both sessions' robot_track.zig; lint, `check` 893/893 and robot_track's tests green first).
* Dec 19 (branch, night) - THE REVIEW (Simon: "Review our asset system. Make sure it is as good and simple as it can
  be. Make it understandable. Find the best simple way to mention it somewhere in readme.html"). Four parts cut, each
  a moving part that did nothing or a second way to say one thing:
  * ONE CALL: a program's module declares its rows as `Asset`s too, embedding their bytes, so a row is read the same in
    a page and a test - `@import("assets").<row>.bytes()` (39 lines in 15 pages). A proxy mesh stays its module.
  * THE TESTS GET THE WHOLE TABLE (`testModule()`, no list): the hand-kept list of 31 names in build.zig is gone -
    a test that needs a new row now needs only the row.
  * NO HEADER CHECK, NO HEADER MD5s: `bakedFromItsRow` (programs, at compile time) and its run-time twin (tests) held a
    take's header MD5 to its row's options - but a take is only ever the bake of its own row's options, never
    checked in, so neither could fail (a self-referential check). The two MD5s in ZTAKE001's header were read by
    nothing else: gone, with `codecs.bvh.BakedMd5s` and `baked_options_md5_offset`, and bake_take's MD5 helpers.
    `bakeTake(gpa, data)`.
  * THE CORPUS PINS BAKES ONLY: `files` rows have no line (no baker, nothing to drift).
  * readme.html, "3D and assets": a paragraph and five lines of code - the table, the call, the corpus steps, the
    plan's path. The table's header (assets/assets.zon), the template's, and the pipeline's header say the same.
  * NOT YET BUILT OR RUN: the night's three runs hold 14 of 16 threads and the GPU. In the morning: lint, `check`,
    the pages that read assets (web), the converted test roots, `asset-corpus` - which will FAIL the takes, their bytes
    moved with the header (a refresh pins them), and note the files rows gone - then the refresh, `doc-gate`, and the
    merge.
* Dec 19 (branch, night) - Simon on the tutorial: "Choose the best way to proceed". CHOSEN: the baked take - what the
  pages do since S2, the same `bvh.Data` value for value, and the copy can go. Done, not yet built:
  * robot_mocap_tutorial.zig: `readFile` gone; the dance is `codecs.bvh.loadBakedTake(gpa,
    assets.dance1_from_20s.bytes())` in tutorials 2, 3, 4, 6 and 8, Geno's stance `codecs.bvh.parse(gpa,
    assets.geno_stance.bytes(), null)` - so both calls are on the page. Its page: 2.1 says where the captures come from
    and quotes the `assets` declaration (the block that quoted `readFile` is gone); 3.2 says what a baked take is. The
    quoted test blocks still show `readFile` until `lint-fix` regenerates them (in the morning).
  * asset_costs: its pair of a text's parse against a take's load is now the get-up's - both already in the table and
    embedded - so it no longer needs the 20 s copy: rows "BVH parse - get-up", "baked take load - get-up", "BVH ->
    take - get-up", and the 20 s take's load kept (the pages').
  * examples/geno_dance/dance1_20s.bvh DELETED (git rm; proved the `dance1_from_20s` window, value for value, earlier
    tonight). Nothing reads it: `git grep` finds only notes.
  * src/robot_clip_bake.zig RETIRED (git rm) with its `clip-bake` step: its three jobs are the `flex2_*` rows, rebaked
    byte for byte. Its mentions in four pages, the tutorial, the table and build.zig name the rows instead.
    src/notes/files.md still lists it, until its generator next runs.
  * LEFT for part 2 (the robotgpu session's files, after the night and with its word): robot_geno's reads and
    `GenoTask.init` (and its callers in robot_dynaflow_tests), robot_geno's baking test retired, then
    examples/geno_track/walk.bvh deleted.
* Dec 19 (branch, late) - Simon: "Find the best way to merge and continue your work and get the robotgpu session to sync
  with you. It will wait for you." Agreed with that session in two phases, never both in one file: A, the review and
  the tutorial (none of its files); B, S3's last part (its files, which it left alone until B was in). The night waits
  for both ("run the night only when everything is clean").
  * A MERGED as 64102890 (pushed): lint, `check` with the 17 pages that read assets, 13 test roots (1,450 passed, 71
    skipped), the engine's FBX tests, `asset-corpus` FAILING the six takes as expected (their bytes moved with the
    header) and noting the 14 file lines gone - then the refresh, 21 rows held, 0 notes, every clip byte-identical to
    its fresh bake (the trainer's eight with them) - and tripwires 579/579. The editor configs had been stale since
    asset_costs was added (S0): regenerated.
  * B: robot_geno's reads onto the table - Geno's model `geno_xml` (31 tests), the captures as takes where they are
    parsed (`dance1`, a new whole take, `walk`, `run`, `fall_and_get_up`), as text where text is read
    (`measureRanges`' four, `readTake`'s get-up: new rows `run_bvh`, `dance1_bvh`), the clips by their rows; the
    model fixture's test reads the stored model from its row and still rewrites the file when stale.
    `GenoTask.init(gpa, motion) !*GenoTask` - no io, no null - with its 46 callers in robot_geno,
    robot_dynaflow_tests (and that file's three helpers, which took io only for it), robot_ppo_track_tests and
    robot_track_resident_tests; st_bench, a program, takes it embedded (`assets` of three rows in its build).
    `trackTrial`'s capture is a baked take. The baking test and `bakeCut` RETIRED (the clip rows rebake and hold the
    same files); `minute_cuts` kept, the trainer's. examples/geno_track/walk.bvh DELETED (the `walk` take's capture,
    byte for byte). With the test gone, lint's `no-qualified-std` reached robot_geno's 25 `std.mem.eql` calls (a second
    declaration of `eql` had kept it silent) and rewrote them to the file's own `eql`: the same function.
  * B checked: lint, `check` 982/982 steps with robot_geno, robot_dynaflow_tests, robot_ppo_track_tests,
    robot_track_resident_tests and robot_latent_kit_tests (572 passed, 78 skipped), st-bench built with its embedded
    rows, the trainer's quick build (`geno-trainer-layout`), `asset-corpus` 22 rows, 0 notes after pinning `dance1`, no
    clip file changed, tripwires 580/580. S3 is DONE: no test reads the working directory for an asset, the old clip
    baker and robot_geno's baking test are gone, and no capture or clip is in the tree twice. LEFT of version 1: S2's
    trainer half (the trainer's minute takes onto baked takes - with the robotgpu session, not on a night's eve) and
    S4 if the phone's column asks for it; then the moves of assets/lafan1 and the robots (D5).
* Dec 19 (23:10) - S0's PHONE COLUMN (Simon's screenshot of asset_costs.html, the 16:31 build): in section 2.3 with
  the line a kind - bake it or not. Takes vindicated (4.8 ms baked against 69.8 parsed); the helmet's maps (565 ms) are
  version 2's first target; Geno's FBX (59 ms) waits; the whole-sample Vorbis decode (813 ms) is the sound plan's.
* Dec 20 (04:10) - CORRECTION: the 15 pages whose reads became `@import("assets").<row>.bytes()` in 64102890
  (asset_costs,
  dance_track, flow_player, geno_dance, geno_fit, geno_lab, geno_mirror, geno_ppo, geno_track, geno_train,
  getup_frames, getup_train, mocap_viewer, robotgpu_sidebyside, track_train) were NOT compiled before the merge, though
  its commit and the entries above say "check with the 17 pages". `check -Dfocus` compiles an example's page only when
  that page is a wasm build (`addCompileCheck`'s `is_example_page`), and `check` builds native: only helmet_sw and
  shadowmap_sw were compiled (their assets modules regenerated; the 15 pages' were not - the cache shows them from
  16:51 and 16:57, before the review). They are compiled for the web first thing after the fourteenth night, before
  anything else; the check to run is each page's own web build, or `check -Dplatform=web -Dfocus=<the 15>`, and the
  proof is each page's assets module regenerated.

* Dec 20 (08:25) - THE 15 PAGES BUILD for the web: their 15 steps, `-Dplatform=web`, 4055/4055, each wasm fresh. Nothing
  to fix in them. And 04:10's diagnosis was wrong too: `check` compiled NO page on Windows - helmet_sw's included -
  under any `-Dplatform` and `-Dfocus`, and the gate's `tools` no tool. build.zig's two walks (`gateEveryTool`,
  `addCompileCheck`) compared a module's root path with `tools/`, `examples/` and `src/wgpu_runner.zig`, and std.Build
  keeps that path with `\` on Windows (`Graph.dupePath`): no Windows path matched. On Linux, where the walks were
  written, they work. Found by printing what the walk saw - 348 wasm compiles, `geno_dance ... root=src\wgpu_runner.zig`
  - after `check -Dplatform=web -Dfocus=<the 15>` had passed with no page in its `--summary all`. Fixed as
  mr_asset_pipeline stores its paths: `slashedPath` before every comparison, and `tools_only_on_linux` for the one
  tool that has never compiled on Windows (`vk_shader_probe`: `std.DynLib`). After (ae7e13b2): `check` 1304/1304
  steps - 46 s the first time, 9 s unchanged; it compiles the launcher's page again, as its doc says - `check
  -Dplatform=web -Dfocus=<the 15>` 4319/4319 with the 15 among them, `tools` 201/201 (44 s), lint, tripwires 580/580.
* Dec 20 - Simon sent the reference again (`AssetPipeline.zig`, `ext.zig`): "Compare our asset system with this one
  what are the differences. Are they all justified? What are the next steps in the plan. Make the plan better".
  Section 3 rewritten as the comparison, difference by difference: every difference justified but two - the table's
  paths unchecked, files no row names unseen - both taken, with their dep files and per-kind defaults for later (3.3).
  Section 6 reordered by the phone's numbers: S3b closes version 1, S5 becomes the helmet's maps and comes before S4,
  the sound's decode is the sound plan's. 5.8 gained the wasm memory's side of T2 against T3. PROPOSED, D8 asked first.
* Dec 20 - D8 DECIDED (a): "Helmet maps first, Geno's character when his pages feel slow." Section 6's order is the
  plan's, D1's order amended, the character files' move in S3b confirmed. v1.1's decisions listed back for Simon's
  agreement: D8, what 3.3 takes with its defaults, S5 as the maps alone, the Vorbis decode handed on, section 9's two
  new rules.
* Dec 20 - S3b begun. Step 5 DONE (a8083b4b): `asset-corpus` notes the eight files of 3.2. Main's sync went wrong once:
  the fast-forward of main's checkout refused (Bob had cherry-picked two commits there), but a pipe hid the refusal and
  a8083b4b was pushed to origin/main anyway - diverged, nothing lost; Bob put his two commits back on top of it
  (037fe940). The sync is a script now, every exit code read, stopping at the first refusal. Step 6: `template-check`
  whole DONE (the template's corpus: 0 files, 0 notes); R3 waits for a Linux toolchain of this Zig. And a CORRECTION
  to S3's EXIT: "no robot model twice in the tree" was never checked - 15 second copies of robot models are in example
  folders, and `src/tests/fixtures/robot/geno_stance.bvh` is a copy of `assets/Geno_stance.bvh`, embedded by
  robot_geno.zig:4546 (whose `bind_bvh` beside it reaches the trainer). D9 opened for the models; the stance's copy goes
  with step 1, with the robotgpu session; codecs.zig's FBX tests still read `assets/dance1_subject2.fbx` and
  `assets/sample.fbx` by path (`fbx_readFixture`), to go onto their rows when codecs.zig is free (the motion matching
  session posted it would touch codecs.zig).
* Dec 20 (09:30) - The robotgpu session's window for S3b's steps 1-3: after its push of the trainer work (about 12:00),
  each step green and posted first, all by 17:00; at 17:30 it builds tonight's trainer from main (the fifteenth
  night, about 22:00, CPU-bound); nothing of mine builds after the launch. Its correction to step 3: the trainer
  EMBEDS the minute's captures (geno_trainer.zig ~2847), so their move is felt by a build, never by a running night;
  what reads a folder at run time is the get-up database (`lab.GetUpDatabase`), flow runs only, none tonight.
* Dec 20 (09:55) - D9 DECIDED (a): "A". And the leader's bar for step 1: the trainer's takes stay the same TO THE BIT
  (tonight is read against last night at equal rounds) - a test holding each baked take, read as the trainer reads
  it, bitwise equal frame by frame to `readTake` of its BVH bytes, then the dry run; any difference, even rounding,
  and step 1 waits for the morning. Overlaps settled by it: character_flow.zig - I land first, Bob motion matching
  merges main after; codecs.zig - whoever lands second merges main first and runs test-codecs.
* Dec 20 (09:30) - D9's part of step 3 DONE: the 14 robot-model copies in example folders deleted, each byte-equal to
  its fixture (checked file by file before `git rm`): ten pages read their model through new `files` rows
  (`humanoid_flex_xml`, `go1_xml`, `arm_gripper_xml`, `chain_xml`, `keeper_xml`, `tracker_xml`, and `humanoid_xml`
  for four), two of the copies read by nothing. Not touched, for Simon: examples/geno_dance/humanoid_flex2.xml - NOT a
  copy: the fixture's older version, before Sep 26's foot fix (the sole lowered, a heel), which geno_dance still
  embeds as its flex robot. And the stance copy (robot_geno's) waits for step 1. Checks: the 12 pages compiled for the
  web (each named in `--summary all`), humanoid and quadruped built for Windows, check and tripwires 1621/1621, the
  corpus's notes unchanged (8). The count in D9's text: 14 model copies; the 15th was the stance.
* Dec 20 (09:37) - Step 3's characters DONE: `assets/characters/geno/geno.fbx` and `geno_stance.bvh`,
  `assets/characters/mixamo/drop_kick.fbx` (was assets/Geno.fbx, Geno_stance.bvh, Drop_Kick.fbx), a README beside
  each with the old names; the table, build.zig's asset_costs embed, a test's comment and the mocap tutorial follow.
  codecs.zig's seven FBX tests read their rows (`dance1_fbx`, `static_mesh_fbx`) instead of skipping when a path is
  missing; `fbx_readFixture` gone. Checks: test-codecs and test-robot_dance (316/332, the 16 skips as before), the
  engine's "fbx model" tests 14/15 (1 skip, as before), check and tripwires 1629/1629. And the leader: tonight's
  trainer is the 09:28 build of b6c5245f, so nothing landing today reaches tonight's binary; steps 1-3 land any time
  today, each asked first.
* Dec 20 (09:53) - Step 1 DONE: the trainer reads the minute's four takes baked - build.zig's addGenoTrainer
  gives it an `assets` module of the rows dance1, fall_and_get_up, walk and run (the four anonymous imports of BVH
  text gone), and geno_trainer.zig's `readMinuteTake` loads each and makes it a take with `takeFromCapture`. Proved
  bitwise neutral twice: character_flow's test (each take equal to readTake's of the text, and readTake's equal to
  c2790470's), and end to end - the leader's recipe night15_control/01_control_ranges_middle, copied into my folder
  and dry-run on the GPU on a portable trainer of this tree: its judge.csv (24 rows x 29 columns) and generation.csv
  (16 x 10) EQUAL, cell for cell, to the leader's dry run on b6c5245f (only the minutes columns left out, as the leader
  asked). Checks: test-character_flow, geno-trainer-layout, check, lint.
* Dec 20 (10:14) - Simon: "Switch geno_dance to the fixed flex2 fixture." geno_dance's flex robot is the table's
  `humanoid_flex2_xml` (the fixture, with Sep 26's lowered soles and heels), its own older copy deleted - geno_dance
  keeps no robot file of its own. Step 2 written (vk_host_test's clip through the `geno_getup` row); its first device
  run, unfiltered, ran every check for 18 minutes before I stopped it - the two checks that read the clip run instead.
* Dec 20 (11:04) - PAUSED on Simon's word ("Put your tree in a stable state and take a break"). Steps 1 and 2
  landed with the leader (step 1 at 08466da2, step 2 at cb58eaed); the tree is clean and pushed. NEXT: step 3, as the
  leader agreed it - the captures to assets/mocap/lafan1/ (lowercased, README), assets/0005_2FeetJump001.bvh and the
  dance1 fixtures beside them; the 12 checked-in clips to assets/baked/<row>.zclip; addGenoTrainer's clips through
  their rows; robot_geno.zig's minute_cuts paths and its stance copy (onto the `geno_stance` row, after an MD5 check);
  then the table's path rule on. Then 6's R3 (a Linux toolchain of this Zig) and 7 (asset_costs on the phone).
* Dec 20 (12:16) - Steps 3 and 4 DONE (the leader's OK of the morning). The captures under assets/mocap/lafan1/ -
  fallandgetup2_subject2.bvh, pushandstumble1_subject5.bvh and geno_stance.bvh lowercased, the first dance's FBX and
  its 300 frames beside them - and assets/mocap/misc/0005_2feetjump001.bvh; the 12 checked-in clips as
  assets/baked/<row>.zclip, a README in each new folder keeping the old names. addGenoTrainer's eight clips through
  their rows (the trainer's `assets` module: twelve rows); robot_geno's minute_cuts paths renamed and its stance copy
  (MD5-equal to the row's file) deleted, `stance_bvh` the row itself - first written as `.bytes()` at file scope,
  which the tests' module cannot give at compile time: their check said so. The rule on: every path of the table
  checked when it is read - a planted `Geno.fbx` stopped the build at its row. One path broke it, the helmet proxy's
  examples/helmet_sw/DamagedHelmet.glb: renamed damaged_helmet.glb (helmet_sw's embed with it); the helmet is three
  identical copies (examples/assets, examples/damaged_helmet, examples/helmet_sw) - one for S6. Checks: 27 pages that
  read rows compiled for the web (each named), test-character_flow, -codecs, -robot_geno, -robot_dance, -robot_mjcf,
  geno-trainer-layout, check + tripwires 1608/1608 (the editor configs regenerated: main's ball_tree_lab had none), the
  corpus 22 held; and the trainer end to end again: the leader's recipe dry-run on this tree EQUAL, cell for cell.
* Dec 20 - Simon: "Leave the Linux check for the cloud sandbox." R3 (step 6) waits for a sandbox session: there,
  `zig build asset-corpus` must hold the 22 rows as on Windows. Left of S3b: step 7, the asset_costs page read on the
  phone (sent 12:17). Version 1 closes with those two; S5, the helmet's maps, is planned next.
* Dec 20 - D10 (Simon, with the helmet plan's H1): assets everywhere, uniformity reason enough - recorded in section 7
  with how it reads; the helmet plan (`helmet_maps_plan.md`) asks H2 next.
* Dec 20 (16:30) - S5's M2 (helmet_maps_plan.md): the table gains a fifth kind, `models` - a .glb with its images made
  smaller by `tools/bake_model.zig` (`codecs.gltf.bakeImages`), read back before it is written, held by the corpus like
  every bake. The helmet's three identical copies - on S6's list - are one source, `assets/models/damaged_helmet/`, with
  a README of its origin and licences, and every page that reads it reads a row: `damaged_helmet` (baked, maps at 1024)
  in damaged_helmet, pbr_demo, helmet_sw and asset_costs, `damaged_helmet_source` in asset_costs, `helmet_proxy` baked
  from it. src/web/readme.html names the kind. The corpus: 23 baked files.
* Dec 21 - S3b's step 7 DONE, read from Simon's phone (Dec 20, 20:51): the get-up's baked take loads in 3.3 ms, its
  BVH parsed in 86.8 and 59.4 ms and made a take in 81.3 and 64.3 (two runs); Geno's FBX in 49.1 and 59.1. Version
  1 is closed but R3 (the cloud sandbox). S5 DONE (helmet_maps_plan.md, H6): the helmet pages on Khronos's 2048 maps,
  the progressive metal/rough made baseline, after Simon's look found 1024 much worse. Next, by the plan: S6 - the
  rest of the sources through the table (D10's reading, to confirm), among them the font nothing reads,
  assets/AtkinsonHyperlegibleMono-Regular.ttf, byte for byte the examples/assets/fonts/atkinson_mono.ttf every page
  embeds; S4 once Geno's pages are felt; S7 on a measured need.
* Dec 21 - S6 BEGUN, Simon: "Yes continue" - to "Shall I start S6 ... beginning by deleting the duplicate font", after
  "The plan's reading of that decision still needs your OK: S6 would no longer wait for a measured need": D10's
  reading confirmed. Step 1 DONE: assets/AtkinsonHyperlegibleMono-Regular.ttf and its licence deleted, each byte for
  byte the copy in examples/assets/fonts/ that build.zig embeds (nothing read them; `asset_corpus.zig` names the
  licence's file name only as a test case). The stage's inventory and steps are in section 6; its decision S6-a is
  asked of Simon.
* Dec 21 - S6 step 2, the bunny: the Stanford bunny's three copies (examples/shadowmap, decals and obj_bunny, 2.4 MB
  each) are one, assets/models/bunny/bunny.obj, with a README of its origin; the `files` row `bunny` gives it to the
  five pages that draw it (cel_shading, decals, obj_bunny, shadowmap, shadowmap_sw), and the proxies `bunny_proxy` and
  `cel_bunny_proxy` bake from it - their pins held, the bytes the same. build.zig's two configure functions that only
  added the copy go; the external project names the new path. Checks: lint, asset-corpus (23 held), external-check,
  the five pages built for the web - 476/476.
* Dec 21 - S6 step 2, the sounds: sample.ogg (2.3 MB) and test_sine.wav each had a second copy, at assets/ and
  examples/assets/; their one copy is now where codecs' own tests embed them, src/assets/ - a relative `@embedFile`
  cannot leave its module's folder (claude.md, "BEFORE DELETING A FILE, GREP ITS BASENAME"), so the file stays where
  its tests hold it, as D9's robot models do. build.zig's `sample_ogg` and `test_sine_wav` modules read src/assets/;
  build.zig.zon's paths, the template's notes and the file descriptions follow. How pages read the two (modules
  every page gets) is decision S6-a's, with the fonts. Checks: lint, test-codecs (240 passed), asset-corpus (23 held,
  6 notes), template-check, external-check, asset_costs, music_streaming and audio_sound_lab built for the web,
  tripwires - 671/673, the one failure main's WGSL corpus.
* Dec 21 (16:50) - S6 steps 2 and 4 DONE. S6-a decided (a), Simon: "Yes, correct that sentence, and leave the pages
  alone": the two fonts (moved to assets/fonts/, lowercase) and the two sounds are `files` rows, and build.zig makes
  one module of each for every app (`shared_file_rows`, `sharedFileModules`), so no page changed. The UI font's two
  other copies, native_plot_png's and dag_png's own, are gone: both embed the same module. The rest of the copies are
  one file each, with a README of origins and licences: assets/textures/ (smiley, fudesumi, raybunny, the street's
  three layers, for eight pages) and assets/robots/kuka/ (robot_3d's eight meshes, rows `kuka_link_0` to `_7`; the
  folder's own link_0.obj was an unread copy). Left alone: tests/snapshots' three equal PNGs, a test's inputs, and
  shaders_shapes_textures' fudesumi.png, another file of the same name (step 3).
  A BUG OF THIS PLAN's, FOUND ON THE WAY AND FIXED: from S1 (0f81509c, Dec 19) no project that FETCHES zimr could
  configure - build.zig reads assets/assets.zon, and build.zig.zon's `.paths` did not list it, so a fetched copy
  lacked it. template-check and external-check build against the whole checkout, and passed. Reproduced on a copy
  holding only `.paths` ("cannot read the table assets/assets.zon: FileNotFound"); `.paths` now lists the table and
  assets/fonts, and `requirePackaged` stops zimr's own build when the table or a shared file is not covered (seen to
  stop it, with either line taken out). The same kind of copy then built the starter's three pages: 386/386.
  Checks: lint, asset-corpus (23 held, 3 notes: three LAFAN captures), template-check, external-check, check,
  test-character_flow, the launcher and 13 pages for the web, tripwires - 1945/1947, the one failure main's WGSL
  corpus (d1e85dbc); native-plot-png and dag-png run, their labels drawn. No program has a second copy of a source
  any more; step 3 is next.
* Dec 21 (17:25) - S6 step 3, the raylib batch: fourteen pictures and the scarfy GIF to assets/textures/, greenman and
  his sword to assets/models/greenman/, each through its row; shaders_shapes_textures' fudesumi.png dropped (the shared
  picture compressed otherwise: 0 of 196,608 pixels differ). asset_costs reads seven raw files by the rows they already
  had, and build.zig loses four configure functions that only named files. With it, on Simon's word ("Yes add credits
  and any info you deem necessary in the license file and continue"): the LICENSE's "Assets under their own terms", and
  the artists' names on the five pages whose pictures ask for it; shaders_shapes_textures had its credit in the code but
  drew no text for want of a font. The fifteen pages of the batch built for the web, 694/694, the corpus 23 held;
  six of them seen headless, validation on, 0 errors; tripwires 594/596, the one failure main's WGSL corpus. Unread,
  and waiting for Simon's word to go: examples/assets/lenna.jpg and examples/assets/normalmap/plane.glb. S6-b is
  asked.
* Dec 21 (18:03) - S6-b decided and built: FOLDER ROWS (Simon: "Decide for me. Proceed"). A sixth kind, `folders`: a
  name, a folder, an extension. The build lists the folder as it configures (`AssetPipeline.filesInFolder`, sorted by
  name) and looks again when a file comes, goes or is renamed (`dependOnDirectoryContents`); the program's module gives
  them all, `assets.<row>.files()`. A folder missing or empty stops zimr's build - but a fetched zimr, which holds no
  such folder and builds none of zimr's pages, lists nothing (checked: the starter's page built from a copy that holds
  only `.paths`).
  `cats` (85 photos, assets/textures/cats/), `goban_moves` and `goban_captures` (assets/audio/goban/), `kuka_links`,
  for the eight rows of this afternoon; goban's three pictures and the go page's cheer as file rows. An app made from
  another (`app_deps`) now shares its one `assets` module with it, and lists the rows of both: goban's three offspring
  had none. Seen: a photo of 81,755 bytes put in the folder made the page 109,061 bytes longer with nothing else
  touched, and taking it out gave the first size back. (A first try copied a photo already there: the page did not
  grow, since the compiler keeps equal data once.)
  FOUND ON THE WAY: src/asset_pipeline.zig's own tests ran nowhere - build.zig imports the file, no test binary did.
  asset-corpus runs them now, `namesEndingIn`'s with them (seen to fail with the order reversed).
  Deleted, unread, on the same word: examples/assets/lenna.jpg and examples/assets/normalmap/plane.glb; examples/assets/
  is no more. The photos' authors and licenses, 84 of 85, are in assets/textures/cats/README.md, from Commons' own API.
  Checks: lint, asset-corpus (23 held, 3 notes), test-goban, goban, goban_outposts, goban_problems, go_puzzles_hero and
  robot_3d for the web, template-check, external-check, check, tripwires - 1641/1643, the one failure main's WGSL
  corpus; goban and robot_3d seen headless, validation on, 0 errors. Left of S6: step 5 (the notes made failures: three
  LAFAN captures no row names), flow_player's recording, the robot family's fixtures.
* Dec 21 (19:20) - S6 step 5 DONE: a file under assets/ that no row names FAILS asset-corpus now, and is named (3.3).
  The last three were LAFAN1 captures of subject 5: run1 and pushandstumble1 deleted on Simon's word ("Do 1 and 3", to
  "may I delete run1_subject5.bvh and pushandstumble1_subject5.bvh"), read by nothing; walk1 kept, with a row
  (`walk1_subject5_bvh`), for the motion matching page's second skeleton (Bob). A project's table is held the same way.
  Seen: a stray file fails the check with its name, and the tree without it holds 23 with 0 notes. Checks: lint,
  asset-corpus with its own tests (9), template-check, tripwires - 598/600, the one failure main's WGSL corpus. Left of
  S6: flow_player's recording, tomorrow, with the leader's OK; the robot family's fixtures, at the leader's time.
* Dec 21 (20:02) - The last of the three captures, walk1_subject5.bvh, and its row deleted (Simon: "Yes, delete
  walk1_subject5.bvh and its row"): Bob is done with it, his tests reading a cut of their own. tools/lafan_db.zig makes
  all three again from its database, into a folder outside assets/.
* Dec 22 (11:03) - S6 step 3, the rest of what is mine, DONE. S6-c decided (Simon: "Yes, leave goban's problems where
  they are for now"). flow_player's recording is assets/mocap/flow/rollouts.bin, row `flow_rollouts`; a night's packer
  still writes over it in place, and flow_player's two scripts build the tree they are in, where they named a worktree
  of their own (C:\dev\zimr_flow). Then what tests still embedded by its path, through 13 new rows and the two sounds':
  sample.ogg and test_sine.wav, now in assets/audio/ (src/assets/ is no more), for the tests of codecs, sound and the
  features; the Vorbis check's nine files; the four compiled shaders spv2wgsl's gates are tested on.
  COUNTED THIS TIME: a script resolved every `@embedFile` of every tracked Zig file against the tree. Dec 21's list,
  made by searches, had missed the sounds, the Vorbis files, the shaders and motion matching's fixtures.
  In the LICENSE: goban's problems by their four sources, not all Go Game Guru's; and test_sine.wav off the files of
  unknown origin - it is a formula's, each of its 11,025 samples the integer part of 16383.5 sin(2 pi 440 n / 22050).
  flow_player's scripts no longer ask PowerShell to bypass its execution policy (claude.md, "SIMON'S COMPUTER"): his is
  RemoteSigned, which runs a local script, and under it both ran.
  Checks: lint, asset-corpus (23 held, 0 notes), test-codecs, test-sound, test-spv2wgsl and vorbis-reference (476 of
  482; the six skipped read none of these files), the features' sound test, flow_player, music_streaming,
  audio_sound_lab and asset_costs for the web, template-check, external-check, check, tripwires - 691/691; flow_player
  seen headless, validation on, 0 errors; the page's script run on a copy of three rollouts, the sample restored after.
  Left of S6: the robot family's 72 embeds of 16 fixtures, at the leader's time; motion matching's four, Bob's; and the
  check its EXIT proposes, for Simon.
* Dec 23 (08:13) - S6 DONE. Simon, "Yes proceed", to giving the robot tests' files rows, and "We need to finish the
  asset work". The rule of S6-d, `embed-by-path`, was written on Dec 22 on his "Yes do it", and waited for the night: on
  the whole tree with nothing held back it found 3,838 embeds by path, goban's 3,761 and the 77 of this step. Those are
  rows now, 12 of them new: the robot family's 73, of 16 files, agreed with the leader, and motion matching's four, with
  Bob. The rule's list of folders let through is gone.
  WHAT THE ROBOT'S FILES TAUGHT. Four of them are constants that programs embed (`zimr.robot_geno_model`,
  `robot_geno.bind_bvh`), and the engine is one module for every page: it cannot list rows as a page does, so build.zig
  gives it those four by their names, with the fonts. And a slow test's body is not compiled by a quick build: its gate
  is known at compile time, and Zig stops reading there. 21 of the changed places sit behind such a gate, so the family
  was compiled once more with `-Dslow-tests` (its run filtered to nothing).
  OPENED BY A PATH WHEN A PROGRAM RUNS, which the rule cannot see: searched for by hand, two left (S6's EXIT). The table
  refused a row for the second, one module of Tint's corpus: its name has capitals. The test that opens it returns
  without a word when the file is not there, a passing test that has checked nothing: to be fixed on its own.
  Seen: each of the 20 files equal to itself on the disk, byte for byte, embedded in a program, read by a test, and the
  engine's four by their names.
  Checks: lint with its own tests (143) and its coverage, asset-corpus (25 held, 0 notes); the robot family (831 of
  976, the rest skipped by their own gates), the lab's, DynaFlow's, the stream's and the course's roots (530 of 537),
  codecs, mjcf, urdf, robotgpu and robot_physics (446 of 456); motion matching with its reports (153 of 156, as
  before) and its job (16); goban (101 of 110); the trainer's check; template-check, external-check, check (1,408
  steps), tripwires (705); st_bench; asset_costs and geno_dance for the web, geno_mirror for the web and Windows,
  the engine's files whole in them. robot_bench compiled for Linux alone: it reads Linux's clock, and has never
  compiled on Windows. doc-sync is clean but for cubyz's page, red on main that morning, its owner on it.
* Dec 23 (09:22) - AFTER S6, three small faults met on its way, a commit each.
  THE BENCH. robot_bench told time by a call of Linux's kernel and had never compiled on Windows. It takes the engine's
  clock (`native_os.monotonicMilliseconds`), and ran there for the first time: 0.35 us a step for the two-link arm, 13.8
  for a standing Go1 (pgs), 17.2 for humanoid_flex2 - with other builds beside it, so not numbers to hold it to.
  TINT'S MODULE stands in its test as its 65 words, and the test opens no file. The entry above is wrong about the old
  one: without its file it did not pass "without a word", it logged a warning, and passed ("All 90 tests passed", seen
  with the file taken away). The new one fails when one word is wrong, seen with the merge planted on the other block.
  WHAT A TOOL PRINTS. `File.stdout().writer(..)` starts at the file's first byte, so a tool that joined a log wrote over
  the lines of those before it; `writerStreaming(..)` writes where the log stands: 25 places in 19 files, one word each.
  The last three are in files the leader (two) and Charlie3 (cubyz's server) have in hand, and go in with their work.
  Checks: lint, asset-corpus (25 held, 0 notes), test-spv2wgsl (90 of 90), robot-bench on Windows, and compiled for
  Linux; goban (101 of 110); check (1,408 steps); tripwires and doc-gate (706); template-check and external-check, the
  second time: at the first, Windows would not open one of Zig's own files for a moment.
* Dec 28 - D6's "fetching later", for the rows that need it (Claude in the cloud, publishing). A game's page had a song
  of 4.1 MB inside, half of what went over the network before the first picture. `Project.App.assets_beside_page` names
  rows that lie beside the page as files of their own; the generated module declares each as a `LateAsset`, its name and,
  in a program, its bytes; and `z.LateFile` (src/web.zig) loads it when the app wants it. Not J, the folder at run time:
  every other row stays inside, `bytes()` still answers at once, and only an app that names such a row has a loading
  state. zimr's own apps have no such field yet: the raytracer's dragon still goes its own way.
