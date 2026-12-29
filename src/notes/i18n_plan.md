# Translation & Multilingual Text Plan (`i18n_plan.md`)

**Status:** Milestone 1 (English + French, `zimr` `5a748081` + `JustHike` `27031e2`) landed; Milestone 2 (platform CJK fallback rasterization + `.ttc`, CJK kinsoku wrapping, all 23 L1 languages) complete and verified on `neon1_i18n_m2`.
**Scope:** Reusable translation utility + multilingual text/font/locale upgrades in `zimr`, and the hardcoded table layout + call-site API for `JustHike` (22+ languages, including Simplified Chinese, Traditional Chinese TW/HK, Japanese, Korean, Russian, Ukrainian, Vietnamese, Greek, and Western/Central/Northern European languages).

---

## 1. What We Measured in `zimr` and Pre-Split `JustHike`

Before choosing a design, we inspected the actual code and binary assets:

1. **String volume in `JustHike` (measured on `afde333b:examples/cubyz/`):**
   - ~1,200 rough unique human-like string literals across 168 `.zig` files; actual player-facing strings (menus, settings, HUD, interact prompts, items, quests, touch buttons, chat/network status) are ~400–800 strings today, realistically growing to **~1,000–1,500 strings** at launch.
   - At 1,500 strings × 45 bytes average UTF-8 × 22 languages = **~1.48 MB raw**, compressing to **~350–450 KB gzipped/brotli** over HTTP.
   - At current scale (~500 strings × 40 bytes × 22 languages): **~440 KB raw (~120 KB gzipped)**.
   - Loading cost when compiled into `.rodata`: **0 ms**, 0 allocations, 0 parser code, 0 async fetch waterfall, and works identically in single-file standalone `.html`, web, Windows, Linux, Android, and headless runs.
2. **Bundled fonts in `zimr` (`assets/fonts/`):**
   - `atkinson_mono.ttf` (34,320 B, 359 codepoints): ASCII 95, Latin-1/Ext 193, **Cyrillic 0**, Greek 4, Vietnamese 9, **CJK 0, Kana 0, Hangul 0**, Arabic/Devanagari/Thai 0.
   - `roboto_mono.ttf` (87,540 B, 876 codepoints): ASCII 95, Latin-1/Ext 241, **Cyrillic 255**, **Greek 75**, **Vietnamese 100**, **CJK 0, Kana 0, Hangul 0**, Arabic/Devanagari/Thai 0.
   - `JustHike` currently calls `z.loadFont(frame, gpa, atkinson_mono_ttf, 16)`, which only passes **191 codepoints** (ASCII `32..126` + Latin-1 `160..255`). Every character outside Latin-1 — including Polish `ł`/`ś`, Czech `č`/`ř`, Turkish `ğ`/`ş`, Vietnamese `ệ`, Russian `Привет`, and all CJK — currently draws as `'?'`.
3. **Text rasterizer & parser capabilities (`src/text2d.zig`, `src/glyph_atlas.zig`, `src/codecs.zig`):**
   - **Good news:** `src/glyph_atlas.zig` ALREADY rasterizes glyphs on demand into 4 × 1024² RGBA8 dynamic GPU pages! `src/codecs.zig` (`truetype`) ALREADY decodes both `glyf` (TTF) and `CFF` (OTF) outlines, and `cmap` formats 0, 4, 6, 12, and 13 (full Unicode BMP + astral). `src/win32.zig` and `src/dom_input.zig` ALREADY wire UTF-8 and IME composition (`IMM32` / DOM composition events). `src/ui.zig` ALREADY supports Dear ImGui `##` hidden ID suffixes (`src/ui.zig:13975`).
   - **Real gaps that must be fixed in `zimr` before 20+ languages can render:**
     1. **Fixed pre-baked codepoint list (`src/wgpu_app.zig:4452`, `src/text2d.zig:652,1469`):** `loadFontEx` bakes every requested codepoint up front into one atlas (`bakeAtlasFont`) and `FontFace` indexes `glyph_ids`/`advance_units` only by pre-baked slot. You cannot pre-bake 10,000+ CJK glyphs at startup (`AtlasOverflow` + seconds of startup time). `FontFace` must instead resolve arbitrary Unicode codepoints lazily via `tt.codepointGlyphIndex(cp)` on first draw/measure and cache metrics in a hash map, feeding `GlyphAtlas` on demand!
     2. **Font fallback chain (`src/text2d.zig`):** A `Font` currently wraps a single TTF face. Supporting a small fallback chain (e.g. primary Latin face -> Cyrillic/Greek/Vietnamese face -> CJK face / platform glyph fallback) keeps Atkinson's crisp aesthetic for Latin/digits while rendering every other script cleanly.
     3. **`cmap` index-0 off-by-one (`src/codecs.zig:4356`):** `while (true) { i -= 1; if (i == 0) return error.IndexMapMissing; ... }` skips `cmap` encoding record `0` (so a font with 1 encoding record, or whose only Unicode cmap is record 0, fails to load). Easy 3-line fix.
     4. **CJK line wrapping (`src/ui.zig:10850`, `textWrapped`):** `textWrapped` currently breaks lines ONLY on `' '` and `'\n'`. Chinese and Japanese do not separate words with spaces, so wrapped tooltips, quest text, and dialogs will overflow off-screen horizontally until `textWrapped` allows breaking between CJK ideographs/kana (respecting basic kinsoku punctuation rules: do not start a line with `。`, `，`, `、`, `！`, `？`, `）`, `」`, `》`, etc.).
     5. **No OS/browser locale query (`src/platform/contract.zig`):** `platform` does not yet expose the user's preferred language (`navigator.languages` on Web, `GetUserDefaultLocaleName` on Windows, `LC_ALL`/`LANG` on Linux, `"en"` on headless).
     6. **No complex text shaping / BiDi (`src/text2d.zig`):** `drawWithFont` is strictly LTR, 1 codepoint = 1 glyph, no GSUB/GPOS shaping. That handles **all Latin, Cyrillic, Greek, Vietnamese (NFC), Chinese (SC/TC/HK), Japanese, and Korean (NFC)** cleanly, **but NOT** Arabic/Hebrew (RTL + BiDi + contextual joining), Hindi/Devanagari (Indic conjuncts/reordering), or Thai (stacked tone/vowel combining marks) without either a shaper or platform whole-run text rendering.

---

## 2. Brainstorm of All Approaches (Including Rejected Ones)

### 2.1 Where do the translated strings live?

| Option | Pros | Cons | Verdict |
|---|---|---|---|
| **S1. Hardcoded Zig table compiled into the binary (single file, all languages side-by-side per key)** | 0 ms parse/load time; 0 allocations; O(1) array index; compile-time completeness across ALL languages (missing any language is a hard compile error); one edit in one place when an agent adds a feature; works offline & in standalone single-file `.html`; ~120–450 KB gzipped for 23 languages. | At 23 languages × 800 keys the file reaches ~20,000 lines (still tiny for Zig; can trivially split by feature domain like `strings_menu.zig` / `strings_items.zig` later if multi-agent merge contention appears). | **PICK (D4).** Simplest possible agent-era design; zero fallback machinery, zero file sprawl. |
| **S2. External `.json` / `.po` / `.csv` files fetched/loaded at runtime** | Only downloads the active language (~20 KB); community mods can drop in new files without recompiling. | Needs async fetch + loading state on web; breaks single-file standalone `.html` unless embedded anyway; runtime parser + heap allocations + missing-key runtime bugs; saves <0.3 MB gzipped on a 4+ MB game. | **REJECT** for strings. The binary-size bottleneck is CJK fonts, not strings. |
| **S3. GNU gettext (`tr("English literal")`) runtime hash lookup** | No enum to maintain; call sites read like English. | Runtime hashing every frame; silent breakage on any English punctuation tweak; homonyms (`"Back"`, `"Close"`, `"Play"`) collide without ugly context prefixes; no compile-time check of missing/renamed keys. | **REJECT.** Enum keys are strictly safer and faster in Zig. |

### 2.2 Where do the CJK (Chinese / Japanese / Korean) glyphs come from?

**This is the real binary-size decision — NOT the strings.**
A single full Noto Sans CJK weight is 8–16 MB; covering SC + TC-TW + TC-HK + JP + KR glyph standards in a full Super OTC is 18–36 MB — 5–10× larger than the entire `JustHike` game.

| Option | Binary Size Added | Chat / Player Names (arbitrary CJK)? | Visual Consistency & Headless CI | Complexity |
|---|---|---|---|---|
| **F1. Embedded Latin+Cyrillic+Greek+Vietnamese TTF (~90–150 KB) + Platform/OS/Browser on-demand fallback glyph rasterizer** | **~0 KB for CJK** (~100 KB total) | **Yes — 100% of Unicode** including any character a player types in chat or names. Automatically picks native SC / TC-TW / TC-HK / JP / KR glyph forms via `lang`! | Slight typeface difference across Windows / macOS / Android / Linux; minimal headless Linux needs a system font installed if taking CJK screenshots. | Medium (~40 lines JS `OffscreenCanvas` on Web, ~120 lines DirectWrite/GDI on Windows, fontconfig/TTF scan on Linux). |
| **F2. Build-time subsetted CJK TTFs embedded in binary** | **~1.0–1.5 MB raw** (~500–700 KB gzipped) for the ~1,500–2,500 unique chars in all 22 tables | **No** — any Hanzi/Kanji/Hangul typed in multiplayer chat or player names outside the UI table draws as `?`. | 100% identical look on every OS and in minimal headless CI. | Needs a build-time subsetting tool (or pre-subsetted committed TTFs regenerated whenever CJK strings change). |
| **F3. Hybrid: Embedded Latin+Cyrillic+Greek+Vietnamese + tiny UI CJK subset (optional) + Platform fallback** | ~100 KB (or ~1 MB with subset) | **Yes — 100%** via platform fallback. | Identical UI look everywhere + full chat coverage. | Highest (implements both F1 and F2). |
| **F4. Embed full Noto Sans CJK fonts** | **+18 to 36 MB** | Yes | Identical everywhere. | **REJECT** — kills web / phone / standalone `.html` load time. |

**Decided (D1 = F1):** Embedded Latin+Cyrillic+Greek+Vietnamese TTF (`roboto_mono.ttf` / `atkinson_mono.ttf` + fallback) + Platform/OS/Browser on-demand fallback glyph rasterizer into `zimr`'s existing `GlyphAtlas`.
- On Web, the browser already ships native CJK fonts (PingFang SC/TC/HK, Microsoft YaHei/JhengHei, Yu Gothic, Malgun Gothic, Noto Sans CJK) and can rasterize any missing glyph into a tiny 2D canvas bitmap in <0.1 ms, uploaded straight into `zimr`'s `GlyphAtlas` texture at **0 KB download cost**.
- On Windows, every machine already has `msyh.ttc` (SC), `msjh.ttc` (TC), `YuGothM.ttc` (JP), `malgun.ttf` (KR) via DirectWrite/GDI.
- On Linux, system font lookup (`fontconfig` / `/usr/share/fonts`) covers desktop and CI.
- **Regional Han-unification accuracy:** `GlyphAtlas` keys fallback glyphs with a small script/region tag (`default`, `zh_hans`, `zh_hant_tw`, `zh_hant_hk`, `ja`, `ko`) so Han-unified codepoints (`直`, `骨`, `門`, `線`, etc.) automatically render with the exact Mainland / Taiwan / Hong Kong / Japanese glyph standard when switching languages!

### 2.3 Formatting & Plurals

Zig's `std.fmt.bufPrint` requires a **comptime** format string, so it cannot format a runtime translated string, and word order changes across languages (e.g., English `"Hold {key} to eat {item}"` vs Japanese `"{key}長押しで{item}を食べる"` vs Chinese `"长按{key}食用{item}"`).

- **Recommended API:** Tiny zero-allocation runtime `{name}` template engine (~70 lines in `src/i18n.zig`):
  ```zig
  // 1. Plain static string — O(1) array load, zero alloc:
  ui.button(tr.get(.menu_host), .{ ... });

  // 2. Formatted string with named placeholders (any word order):
  var buf: [128]u8 = undefined;
  const label = tr.fmt(&buf, .prompt_hold_eat, .{
      .key = key_name,
      .item = tr.get(.item_wild_berries),
  });

  // 3. Dear ImGui stable widget ID (never breaks when language changes live):
  //    Produces "<translated>##<stable_id>" in stack buffer, or use ui.pushId("menu_host").
  const btn = tr.label(&buf, .menu_host, "menu_host");
  ```
- **Supported value types in `args`:** `[]const u8`, integers (`i*`/`u*`/`comptime_int`), floats (`f32`/`f64`, optional `{name:.1}` precision), and escaped braces `{{` / `}}`.
- **Plurals:** Prefer count-neutral HUD strings (`"Twigs: {n}"`, `"{item} x{n}"`) wherever natural, AND include a tiny 25-line CLDR `pluralCategory(lang, n) -> enum { one, few, many, other }` helper for sentences where plural grammar genuinely matters (so Russian/Ukrainian/Polish/Czech `1 / 2-4 / 5+` work natively).

### 2.4 Comptime Table Structure — Decided (D4: Single Key-Centric File, Hard Compile Error)

In an agent-driven workflow, the agent adding a gameplay feature writes every language right next to the key in **one edit, in one file** (`src/strings.zig` in `JustHike`). No separate per-language files, no optional fallback chains, and **no duplicate key declarations**:

```zig
// In JustHike: src/strings.zig (Milestone 1: en + fr; Milestone 2 adds the other 21 fields to Entry)
pub const Entry = struct {
    en: []const u8,
    fr: []const u8,
};

pub const entries = .{
    .menu_continue = Entry{
        .en = "Continue",
        .fr = "Continuer",
    },
    .menu_host = Entry{
        .en = "Host",
        .fr = "Héberger",
    },
    .menu_join = Entry{
        .en = "Join",
        .fr = "Rejoindre",
    },
    .prompt_hold_eat = Entry{
        .en = "[Hold {key}] Eat {item}",
        .fr = "[Maintenir {key}] Manger : {item}",
    },
};

pub const Catalog = z.i18n.Catalog(Entry, entries);
pub const Lang = Catalog.Lang; // derived directly from Entry's fields (.en, .fr, ...)
pub const Key = Catalog.Key;   // derived directly from entries' fields (.menu_continue, ...)
```

**Why this is the cleanest possible Zig design:**
- **Zero duplication:** Neither `Lang` nor `Key` has to be written out twice — `Catalog.Lang = std.meta.FieldEnum(Entry)` and `Catalog.Key = std.meta.FieldEnum(@TypeOf(entries))`.
- **Hard compile error on any missing language:** Because every field of `Entry` is a required `[]const u8` (no default value), forgetting a single language on any key — or adding a new language to `Entry` in Milestone 2 — fails immediately at compile time until every key is filled.
- **Zero runtime overhead:** At comptime, `Catalog` flattens `entries` into `const table: [lang_count][key_count][]const u8` in `.rodata`. Runtime `get(lang, key)` is literally `return table[@intFromEnum(lang)][@intFromEnum(key)];` — one array index, zero branching, zero hashing, zero allocations.
- **Compile-time & test verification (`Catalog.verify()`):** Automatically checks across EVERY key × EVERY language:
  1. Valid UTF-8.
  2. Every `{placeholder}` in every translation matches the English template's placeholder set (catches typos and broken braces across all languages automatically!).
  3. Non-empty strings.
  4. Optional **pseudo-localization mode** (`--lang=pseudo` or dev checkbox) that turns `"Host"` into `"[Ĥőšŧ~~~]"` (+35% length + accents) to catch hardcoded untranslated strings and tight button widths.
- **Escape hatch if the file ever gets crowded at 23 languages:** If multiple agents hit merge conflicts at ~20,000 lines later, `Catalog` can optionally merge a tuple of feature-grouped structs (still key-centric, all languages side-by-side per key, e.g. `strings_menu.zig`, `strings_items.zig`, `strings_quests.zig`) without changing a single gameplay call site!

### 2.5 Language Set — Decided (D2 = L1, Phased Rollout)

- **Milestone 1 (first vertical slice):** **English (`en`) + French (`fr`)** end-to-end — proves the full `i18n` table/formatting/settings/locale-detection pipeline and exercises characters beyond Latin-1 (e.g. French `œ`/`Œ` for *nœud coulant* / *cœur*) plus +25–35% UI text expansion right away.
- **Milestone 2 (full L1 — 23 LTR non-shaping languages):** Covers **>90% of global PC/Steam/web gamers** without needing BiDi or OpenType GSUB/GPOS shaping:
  - **Americas & Western/Northern Europe (10):** English (`en`), French (`fr`), Spanish (`es`), Latin American Spanish (`es-419`), German (`de`), Portuguese Brazil (`pt-BR`), Italian (`it`), Dutch (`nl`), Swedish (`sv`), Finnish (`fi`).
  - **Central/Eastern Europe & Mediterranean (6):** Russian (`ru`), Ukrainian (`uk`), Polish (`pl`), Czech (`cs`), Turkish (`tr`), Greek (`el`).
  - **East & Southeast Asia (7):** Simplified Chinese (`zh-Hans`), Traditional Chinese Taiwan (`zh-Hant-TW`), Traditional Chinese Hong Kong (`zh-Hant-HK`), Japanese (`ja`), Korean (`ko`), Vietnamese (`vi`), Indonesian (`id`).
- **Deferred to Phase 2 (requires shaping/BiDi):** Arabic (`ar`), Hebrew (`he`), Hindi (`hi`), Thai (`th`).

**Language selector UI rule:** Always display each language in its **own native autonym** (`English`, `Français`, `Español`, `Deutsch`, `Português (Brasil)`, `Русский`, `Українська`, `简体中文`, `繁體中文（台灣）`, `繁體中文（香港）`, `日本語`, `한국어`, `Tiếng Việt`, ...) so a player who accidentally picks a language they can't read can always find their own language again!

### 2.6 Engine (`zimr`) vs Game (`JustHike`) Split — Decided (D3 = U1)

- **In `zimr` (reusable engine layer):**
  1. `src/i18n.zig` (~200–250 lines): `Catalog(Entry, entries)` (derives `Lang` & `Key`, flattens to `[lang_count][key_count][]const u8`, O(1) `get`), zero-alloc `{name}` `fmt`, `label` (`##` ID helper), CLDR `pluralCategory`, BCP-47 `matchLocale`, `verify()` test helper, and pseudo-localization mode.
  2. `src/platform/` (`contract.zig`, `web.zig`, `windows.zig`, `linux.zig`, `headless.zig`, `template.zig`, `unwritten.zig`): `preferredLanguage(buf) []const u8` (BCP-47 tag from `navigator.languages` / `GetUserDefaultLocaleName` / `LC_ALL`/`LANG`).
  3. `src/codecs.zig`: fix the `cmap` record-0 off-by-one bug at line 4356.
  4. `src/text2d.zig` + `src/glyph_atlas.zig` + `src/wgpu_app.zig`: lazy on-demand Unicode `FontFace` lookup (no fixed 191-codepoint limit — immediately enables French `œ`/`Œ`, Polish/Czech/Turkish/Vietnamese/Cyrillic/Greek from embedded TTF), font fallback chain, and (per D1 = F1) platform/OS/browser fallback glyph rasterization into `GlyphAtlas` keyed by regional script hint.
  5. `src/ui.zig`: CJK line-breaking (with basic kinsoku rules) in `textWrapped`.
- **In `JustHike` (game layer — requires `simonclavet/JustHike` attached to this project):**
  1. `src/strings.zig` (single key-centric table with all active languages side-by-side per key; Milestone 1 ships `en` + `fr`, Milestone 2 adds the remaining 21 L1 fields to `Entry`).
  2. `src/lang.zig` (~25 lines wrapping `z.i18n.Catalog`, storing active `Lang`, auto-selecting via `z.platform.preferredLanguage()` on first boot, persisted in JustHike's settings, exposing `tr(.key)` and `trFmt(&buf, .key, .{ ... })`).
  3. Migrate player-facing strings in `game_ui.zig`, `quests.zig`, `backcountry.zig`, `items.zig`, `thing_kinds.zig`, `touch_controls.zig`, `building.zig`, `cutscenes.zig`, `just_hike.zig` (keeping developer-only logs/debug/script-player commands in English!).
  4. Language dropdown in Settings (with native autonyms) + dynamic button/dialog widths tested under French (+30% expansion) and pseudo-localization.

---

## 3. Decisions (All 5 Locked — Awaiting Final Confirmation & Go)

- **D1 — CJK Font Strategy: DECIDED = F1** — Embedded Latin+Cyrillic+Greek+Vietnamese TTF + platform/OS/browser on-demand fallback glyph rasterizer into `GlyphAtlas`, keyed by regional script hint (`zh_hans`, `zh_hant_tw`, `zh_hant_hk`, `ja`, `ko`) so Han-unified characters render in native regional forms at 0 KB binary cost and cover 100% of chat and player names.
- **D2 — Language Scope: DECIDED = L1 (phased)** — **Milestone 1** ships **English (`en`) + French (`fr`)** end-to-end first; **Milestone 2** scales out to all **23 LTR non-shaping languages** (`en`, `fr`, `es`, `es-419`, `de`, `pt-BR`, `it`, `nl`, `sv`, `fi`, `ru`, `uk`, `pl`, `cs`, `tr`, `el`, `vi`, `id`, `zh-Hans`, `zh-Hant-TW`, `zh-Hant-HK`, `ja`, `ko`); Arabic/Hebrew/Hindi/Thai deferred to Phase 2.
- **D3 — Engine vs Game Split: DECIDED = U1** — Generic `src/i18n.zig`, `platform.preferredLanguage()`, and Unicode/font/CJK-wrap upgrades live in `zimr`; `JustHike`'s string table and active-language wrapper live in `JustHike` (`src/strings.zig` + `src/lang.zig`).
- **D4 — Table Layout & Strictness: DECIDED = Single key-centric file (`src/strings.zig`), hard compile error** — All languages sit side-by-side in one `Entry` struct per key; `Lang` and `Key` are derived automatically via `std.meta.FieldEnum`; missing any language on any key is a compile error; zero optional/fallback-chain boilerplate.
- **D5 — Formatting & Plurals: DECIDED = P1** — Zero-alloc `{name}` runtime template formatter (~70 lines) + CLDR `pluralCategory(lang, n)` helper (~25 lines) in `src/i18n.zig`, while preferring count-neutral HUD copy (`"Twigs: {n}"`, `"{item} x{n}"`) where natural.

---

## 4. Implementation Roadmap & Verification

### Milestone 1 — Core Engine (`zimr`) + English & French Vertical Slice (`JustHike`)

**Part 1A — In `zimr` (can start immediately on explicit go):**
1. **`src/i18n.zig`** (exported from `src/zimr.zig`, wired into `build.zig` `test-i18n`):
   - `Catalog(Entry, entries)` deriving `Lang` and `Key`, flattening to `[lang_count][key_count][]const u8` in `.rodata` at comptime, O(1) `get(lang, key)`.
   - Zero-alloc `fmt(buf, lang, key, args)` supporting named placeholders `{name}`, floats with `{name:.1}`, escaped `{{`/`}}`, and arbitrary word order.
   - `label(buf, lang, key, id)` producing `"<translated>##<id>"` for stable Dear ImGui widget IDs across live language switches.
   - `pluralCategory(lang, n) -> Plural` (CLDR rules covering English/Romance/Germanic, East Slavic `ru`/`uk`, West Slavic `pl`/`cs`, and no-plural `zh`/`ja`/`ko`/`vi`/`id`/`tr`).
   - `matchLocale(bcp47, Lang, default)` matching BCP-47 tags (`"fr-CA"` -> `.fr`, `"zh-Hant-HK"` -> `.zh_hant_hk`, `"zh-TW"` -> `.zh_hant_tw`, `"zh-CN"` / `"zh-SG"` -> `.zh_hans`, `"pt-BR"` -> `.pt_br`, `"es-MX"` -> `.es_419`, etc.).
   - `pseudoLocalize(buf, src)` for dev UI width/untranslated-string audits.
   - `verify()` test helper checking valid UTF-8, non-empty strings, and identical `{placeholder}` sets across every key × every language + compile-time scaling benchmark test (1,000 keys × 23 languages).
2. **`src/platform/` (`contract.zig`, `web.zig`, `windows.zig`, `linux.zig`, `headless.zig`, `template.zig`, `unwritten.zig`):**
   - Add `preferredLanguage(buf: []u8) []const u8` query: `navigator.languages[0]`/`navigator.language` on Web, `GetUserDefaultLocaleName` on Windows, `LC_ALL`/`LC_MESSAGES`/`LANG` on Linux, `"en"` on headless.
3. **`src/codecs.zig` + `src/text2d.zig` + `src/glyph_atlas.zig` + `src/wgpu_app.zig` (Milestone 1 Unicode):**
   - Fix `cmap` record-0 off-by-one bug in `src/codecs.zig:4356`.
   - Upgrade `FontFace` so any codepoint present in the loaded TTF (including French `œ`/`Œ`/`’`, Polish/Czech/Turkish/Vietnamese, Cyrillic, Greek) resolves lazily via `tt.codepointGlyphIndex(cp)` + metric cache and rasterizes on demand into `GlyphAtlas` (removing the fixed 191-codepoint ASCII+Latin-1 ceiling).
   - Add font fallback face support (`z.addFontFallback` or `FontFace` chain) so `atkinson_mono.ttf` can seamlessly fall back to `roboto_mono.ttf` for Cyrillic/Greek/Vietnamese/missing Latin-Ext glyphs.
4. **Verification (Part 1A):** `zbuild --complete lint-check test-i18n test-text2d test-codecs test-platform` + headless font render check drawing French (`é`, `è`, `ê`, `ç`, `œ`, `Œ`, `« »`) and Cyrillic/Greek/Vietnamese glyphs with 0 validation errors.

**Part 1B — In `JustHike` (requires `simonclavet/JustHike` attached to this project):**
1. Create `src/strings.zig` (`Entry = struct { en: []const u8, fr: []const u8 }`) and `src/lang.zig` (`tr`, `trFmt`, `trLabel`, persisted active language, auto-detected from `z.platform.preferredLanguage()` on first boot).
2. Migrate all player-facing UI strings (`game_ui.zig`, `quests.zig`, `backcountry.zig`, `items.zig`, `thing_kinds.zig`, `touch_controls.zig`, `building.zig`, `cutscenes.zig`, `just_hike.zig`), keeping dev-only logs/script-player commands in English.
3. Add **Language / Langue** selector in Settings (displaying native autonyms `"English"`, `"Français"`), switchable live without restarting.
4. Audit button/dialog widths under French (+30% expansion) and verify with `zig build check`, `Catalog.verify()`, and headless/web screenshots in both English and French.

### Milestone 2 — Platform CJK Fallback, CJK Wrapping, and All 23 L1 Languages

1. **`zimr` platform fallback glyph rasterizer (D1 = F1):**
   - Key `GlyphAtlas` fallback entries by `(codepoint, script_hint, size_quarters, phase)` (`default`, `zh_hans`, `zh_hant_tw`, `zh_hant_hk`, `ja`, `ko`).
   - Web (`src/bridge.zig` + `src/platform/web.zig`): on-demand 2D canvas rasterizer using `lang`-appropriate OS CJK font stack, uploaded straight into `GlyphAtlas`.
   - Windows (`src/win32.zig` + `src/platform/windows.zig`): DirectWrite/GDI glyph fallback rasterizer (`msyh`, `msjh`, `YuGoth`, `malgun`, `segoeui`).
   - Linux (`src/platform/linux.zig` + `headless.zig`): system font fallback lookup.
2. **`zimr` CJK line wrapping (`src/ui.zig` `textWrapped`):**
   - Allow line breaks between CJK ideographs/kana without requiring ASCII spaces, respecting basic kinsoku punctuation rules.
3. **`JustHike` 23-language scale-out:**
   - Add the remaining 21 L1 fields (`es`, `es_419`, `de`, `pt_br`, `it`, `nl`, `sv`, `fi`, `ru`, `uk`, `pl`, `cs`, `tr`, `el`, `vi`, `id`, `zh_hans`, `zh_hant_tw`, `zh_hant_hk`, `ja`, `ko`) to `Entry` in `src/strings.zig` — compiler enforces 100% completion across every key.
   - Verify every language passes `Catalog.verify()` and render visual verification screenshots for French, Russian, Simplified Chinese, Traditional Chinese (TW/HK), Japanese, and Korean.
