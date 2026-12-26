//! docfmt - build-time formatter for every published zimr doc page.
//!
//! A plain stdin -> stdout filter, run from build.zig over each page in the web
//! install list.  It does two things to every page, and three more where a page
//! asks for them:
//!
//!   1. Replaces the `<!--docfmt:style-->` marker with THE shared stylesheet -
//!      the single `style` constant below.  There is no doc.css: the pages live
//!      in three directories in the repo and land flat in zig-out/web, so one
//!      relative href cannot be correct in both places, and an external sheet
//!      would end the property that matters most on a phone - a page you can
//!      open by itself.  One constant, eleven pages, no copies to drift.
//!
//!   2. Highlights every `<code class="zig">`, `<code class="language-zig">` and
//!      `<code class="wgsl">` block.  Zig goes through std.zig.Tokenizer - Zig's
//!      own lexer, so a keyword inside a comment or a string can never be
//!      mis-tagged.  WGSL gets the small tokenizer at the bottom of this file.
//!      Everything else - prose, shell blocks, MJCF, the ASCII pipeline diagrams
//!      in bare `<pre><code>` - passes through byte-for-byte.
//!
//!   3. Replaces a `<!--docfmt:contents-->` marker with the page's contents,
//!      made from its own `<h2 id>` and `<h3 id>` headings: a list that stands
//!      beside the page where the window is wide enough (`.side`), and that no
//!      new section can be forgotten in.
//!
//!   4. Replaces `<!--docfmt:made-wgsl-->` and `<!--docfmt:made-js-->` with a
//!      code block holding what the build made of one function: the function's
//!      text, taken out of the file the build passes (`--made-wgsl`,
//!      `--made-js`). The landing page shows a Zig function beside both, and
//!      neither can go stale: they are the build's own output.
//!
//!   5. Puts a page's pictures into the page (`--picture-folder`, and `--picture`
//!      once for each file in it): where the source says `src="<folder>/<name>"`,
//!      the published page holds the picture itself.  So the source opens in a
//!      browser as it is, its pictures beside it, and the published page is one
//!      file, which can be sent and opened by itself.
//!
//! On brand: the highlighting happens at BUILD time, so every served page is
//! pure HTML+CSS with zero runtime JS and zero network fetches.  This replaces
//! tools/highlight.zig (which did (2) for Zig, on readme.html alone) and the two
//! drifted forks of a hand-rolled JS regex tokenizer that lived inline in
//! gpu-compute-tutorial, rtt-tutorial and wgpu-ports-tutorial.
//!
//! Usage: `docfmt < page.html > page.out.html`

const std = @import("std");
const Io = std.Io;
const ArenaAllocator = std.heap.ArenaAllocator;
const indexOf = std.mem.indexOf;
const indexOfPos = std.mem.indexOfPos;
const indexOfScalarPos = std.mem.indexOfScalarPos;
const cli = @import("cli");
const replaceOwned = std.mem.replaceOwned;
const Allocator = std.mem.Allocator;
const ArrayList = std.ArrayList;
const Writer = Io.Writer;
const File = Io.File;
const Base64Encoder = std.base64.Base64Encoder;
const Token = std.zig.Token;
const Tag = std.zig.Token.Tag;
const eql = std.mem.eql;
const startsWith = std.mem.startsWith;
const endsWith = std.mem.endsWith;
const allocPrint = std.fmt.allocPrint;
const basename = std.fs.path.basename;

const style_marker: []const u8 = "<!--docfmt:style-->";

/// THE stylesheet.  Every published page gets exactly this and nothing else, so
/// changing a colour here changes it everywhere.  Softer than pure white on
/// pure black, which is punishing on a 3000-line page like robots.html.
///
/// Two surfaces, and only two: `--bg` is the page, `--panel` is anything set
/// apart from it - a code block, a callout, the GPU side of a CPU/GPU split.
/// The split in gpu-compute-tutorial stays; it is a teaching device. It just
/// uses these two values now instead of a light-paper/dark-slate palette of
/// its own.
const style =
    \\<style>
    \\:root{
    \\  /* two surfaces, one ink */
    \\  --bg:#0a0a0a;          /* the page */
    \\  --panel:#141414;       /* anything set apart: code, callout, device side */
    \\  --panel-2:#1b1b1b;     /* a panel on a panel (figcaption, summary) */
    \\  --fg:#e8e8e8;          /* body text */
    \\  --dim:#9aa0a8;         /* secondary text, captions */
    \\  --faint:#6b7280;       /* labels, line numbers, table headers */
    \\  --rule:#262626;        /* every border in the document */
    \\  --link:#82d8ef;
    \\  /* tokens — the one set, shared by the Zig and WGSL highlighters */
    \\  --tok-comment:#6b7a8c;
    \\  --tok-kw:#c792ea;
    \\  --tok-fn:#82d8ef;
    \\  --tok-str:#9ad08a;
    \\  --tok-num:#f5a35e;
    \\  --tok-type:#6fb6ff;
    \\  --tok-builtin:#e9a23b;
    \\  /* one font: mono, from whatever ships on the device. No download. */
    \\  --mono:ui-monospace,"SF Mono","Cascadia Mono","Segoe UI Mono",Menlo,Consolas,monospace;
    \\  --maxw:860px;
    \\}
    \\*{box-sizing:border-box;}
    \\html{-webkit-text-size-adjust:100%;}
    \\body{
    \\  margin:0 auto;padding:2.2rem 1.1rem 6rem;max-width:var(--maxw);
    \\  background:var(--bg);color:var(--fg);
    \\  font-family:var(--mono);font-size:15px;line-height:1.65;
    \\  overflow-wrap:break-word; /* a path longer than a phone's line breaks, instead of widening the page */
    \\}
    \\h1,h2,h3,h4{font-family:var(--mono);font-weight:700;line-height:1.25;margin:2.2em 0 .7em;}
    \\h1{font-size:1.6rem;margin-top:0;}
    \\h2{font-size:1.25rem;border-bottom:1px solid var(--rule);padding-bottom:.35em;}
    \\h3{font-size:1.05rem;}
    \\h4{font-size:.95rem;color:var(--dim);}
    \\p{margin:0 0 1.1em;}
    \\a{color:var(--link);text-decoration:none;border-bottom:1px solid var(--rule);}
    \\a:hover{border-bottom-color:var(--link);}
    \\strong,b{color:#fff;font-weight:700;}
    \\em,i{color:var(--dim);font-style:italic;}
    \\hr{border:0;border-top:1px solid var(--rule);margin:2.4em 0;}
    \\small,.dim{color:var(--dim);font-size:.87em;}
    \\.faint{color:var(--faint);}
    \\ul,ol{margin:0 0 1.1em;padding-left:1.5em;}
    \\li{margin:.3em 0;}
    \\blockquote{margin:1.2em 0;padding:.1em 0 .1em 1em;border-left:2px solid var(--rule);color:var(--dim);}
    \\/* code */
    \\pre{
    \\  margin:1.1em 0;padding:14px 16px;background:var(--panel);
    \\  border:1px solid var(--rule);border-radius:3px;
    \\  overflow-x:auto;font-size:13px;line-height:1.6;
    \\}
    \\pre,code,kbd,samp{font-family:var(--mono);}
    \\pre code{background:none;padding:0;border:0;font-size:inherit;color:var(--fg);}
    \\code{background:var(--panel);padding:.1em .35em;border-radius:2px;font-size:.92em;color:#fff;}
    \\.tok-comment{color:var(--tok-comment);font-style:italic;}
    \\.tok-kw{color:var(--tok-kw);}
    \\.tok-fn{color:var(--tok-fn);}
    \\.tok-str{color:var(--tok-str);}
    \\.tok-num{color:var(--tok-num);}
    \\.tok-type{color:var(--tok-type);}
    \\.tok-builtin{color:var(--tok-builtin);}
    \\/* a captioned code block: <figure class="code"><figcaption>… */
    \\figure{margin:1.3em 0;}
    \\figure.code{margin:1.3em 0;}
    \\figure.code figcaption{
    \\  background:var(--panel-2);border:1px solid var(--rule);border-bottom:0;
    \\  border-radius:3px 3px 0 0;padding:6px 12px;font-size:11.5px;color:var(--faint);
    \\  display:flex;justify-content:space-between;gap:1em;
    \\}
    \\figure.code figcaption .path{min-width:0;} /* so that a long one can break */
    \\figure.code figcaption .lang{color:var(--dim);text-transform:uppercase;letter-spacing:.16em;}
    \\figure.code pre{margin:0;border-radius:0 0 3px 3px;}
    \\/* folds — pure CSS, no JS. The summary text is just the name; the prose
    \\   comes from ::before, which is zimrnum-tutorial's trick and a good one. */
    \\details{border:1px solid var(--rule);border-radius:3px;margin:.5em 0;background:var(--panel);}
    \\details[open]{background:var(--bg);}
    \\summary{
    \\  cursor:pointer;padding:.4em .8em;color:var(--dim);font-size:.9em;
    \\  list-style:none;user-select:none;
    \\}
    \\summary::-webkit-details-marker{display:none;}
    \\summary::before{content:"\25b8\00a0";color:var(--faint);}
    \\details[open]>summary::before{content:"\25be\00a0";}
    \\summary:hover{color:var(--fg);}
    \\details>pre{margin:0;border:0;border-top:1px solid var(--rule);border-radius:0;}
    \\.src-fold>summary::after{content:" \2014 source";color:var(--faint);}
    \\/* callouts — one box, a coloured left rule says which kind */
    \\.note,.warn,.good,.bad{
    \\  margin:1.2em 0;padding:.7em 1em;background:var(--panel);
    \\  border:1px solid var(--rule);border-left-width:3px;border-radius:3px;
    \\}
    \\.note{border-left-color:var(--tok-fn);}
    \\.warn{border-left-color:var(--tok-builtin);}
    \\.good{border-left-color:var(--tok-str);}
    \\.bad{border-left-color:#e0555f;}
    \\/* tables */
    \\table{border-collapse:collapse;width:100%;margin:1.2em 0;font-size:13px;}
    \\th,td{border:1px solid var(--rule);padding:.45em .7em;text-align:left;vertical-align:top;}
    \\th{color:var(--faint);font-weight:700;background:var(--panel);}
    \\/* the CPU/GPU split: two surfaces, same two colours as everything else */
    \\.split{display:grid;grid-template-columns:1fr 1fr;gap:14px;margin:1.3em 0;}
    \\.split>*{min-width:0;}
    \\.split-cpu,.split-gpu{border:1px solid var(--rule);border-radius:3px;padding:2px;}
    \\.split-cpu{background:var(--bg);}
    \\.split-gpu{background:var(--panel);}
    \\.split-cpu>pre,.split-gpu>pre{margin:0;border:0;background:none;}
    \\.split h4,.split .lab{
    \\  margin:.2em 0 .4em;padding:4px 10px;font-size:11px;letter-spacing:.16em;
    \\  text-transform:uppercase;color:var(--faint);border-bottom:1px solid var(--rule);
    \\}
    \\@media(max-width:700px){.split{grid-template-columns:1fr;}}
    \\/* media */
    \\img,svg,canvas,video{max-width:100%;height:auto;}
    \\iframe{max-width:100%;border:1px solid var(--rule);border-radius:3px;background:#000;}
    \\/* a live demo embedded in a page: the full column, 16:9. Without a size the
    \\   frame is the browser default 300x150 and the app boots that small. */
    \\.demo-embed{margin:1.6em 0;}
    \\.demo-embed iframe{display:block;width:100%;aspect-ratio:16/9;}
    \\/* one the page is about: on a phone it is higher than wide, or its buttons would leave little of the picture */
    \\@media(max-width:620px){.demo-embed.opening iframe{aspect-ratio:4/5;}}
    \\.demo-embed figcaption{color:var(--dim);font-size:.9em;margin-top:.5em;}
    \\/* Inline marks the pages already use, mapped onto the SAME token colours
    \\   rather than given colours of their own — cheatsheet's signature rows,
    \\   the reference tables, and the two semantic marks that carry teaching
    \\   weight in shader-authoring (`hazard` = the hand-counted integer, and the
    \\   old/new path contrast). One palette, reused. */
    \\.sig{margin:1.2em 0 .2em;padding-top:.8em;border-top:1px solid var(--rule);}
    \\.k{color:var(--tok-kw);}
    \\.nm{color:var(--tok-fn);font-weight:700;}
    \\.ns{color:var(--faint);}
    \\.eq{color:var(--dim);}
    \\.doc{color:var(--dim);margin:.2em 0 .6em;}
    \\.num,.n{color:var(--tok-num);}
    \\.host,.lab,.lang,.path,.tag,.stage,.sec-num,.lesson-num{
    \\  color:var(--faint);font-size:.85em;letter-spacing:.12em;text-transform:uppercase;
    \\}
    \\.anchor{border:0;color:var(--faint);opacity:0;padding-left:.4em;}
    \\h1:hover .anchor,h2:hover .anchor,h3:hover .anchor{opacity:1;}
    \\.chip{
    \\  display:inline-block;padding:.05em .5em;margin:0 .15em;border:1px solid var(--rule);
    \\  border-radius:2px;color:var(--dim);font-size:.82em;
    \\}
    \\.chip.on{color:var(--fg);border-color:var(--tok-fn);}
    \\.hazard{color:#e0555f;font-weight:700;}
    \\.hl-old{color:var(--tok-builtin);}
    \\.hl-new{color:var(--tok-fn);}
    \\.yes,.good-mark{color:var(--tok-str);}
    \\.callout{
    \\  margin:1.2em 0;padding:.7em 1em;background:var(--panel);
    \\  border:1px solid var(--rule);border-left:3px solid var(--tok-fn);border-radius:3px;
    \\}
    \\.zn-source{margin:.6em 0 1.4em;}
    \\.lesson{margin:2em 0;}
    \\.lesson-title{font-weight:700;color:#fff;}
    \\.lesson-goal{color:var(--dim);}
    \\/* page furniture: the landing page and the tutorials' own scaffolding */
    \\.blog-container,.wrap,.max{max-width:var(--maxw);margin:0 auto;}
    \\.title{font-size:1.8rem;margin:0 0 .2em;}
    \\.subtitle,.lede,.sub{
    \\  border:0;font-size:1rem;font-weight:400;color:var(--dim);
    \\  margin:0 0 1.6em;line-height:1.6;
    \\}
    \\.eyebrow{color:var(--faint);font-size:.85em;letter-spacing:.14em;text-transform:uppercase;}
    \\.toplinks{
    \\  display:flex;flex-wrap:wrap;gap:.1em 1.1em;margin:0 0 2em;
    \\  padding:.9em 0;border-top:1px solid var(--rule);border-bottom:1px solid var(--rule);
    \\  font-size:.88em;
    \\}
    \\.toplinks a{border:0;color:var(--dim);}
    \\.toplinks a:hover,.toplinks a.offsite{color:var(--link);}
    \\.wip-warning{
    \\  margin:0 0 2em;padding:.8em 1em;background:var(--panel);
    \\  border:1px solid var(--rule);border-left:3px solid var(--tok-builtin);border-radius:3px;
    \\  color:var(--dim);font-size:.9em;
    \\}
    \\.wip-warning strong{display:block;color:var(--tok-builtin);margin-bottom:.2em;}
    \\/* cheatsheet: one declaration per .fn row */
    \\.fn{margin:1.1em 0;}
    \\.what,.body{color:var(--dim);}
    \\.sketch{color:var(--dim);}
    \\.pane{border:1px solid var(--rule);border-radius:3px;margin:1.1em 0;}
    \\.pane-head{
    \\  padding:5px 11px;background:var(--panel-2);border-bottom:1px solid var(--rule);
    \\  color:var(--faint);font-size:11.5px;letter-spacing:.12em;text-transform:uppercase;
    \\}
    \\.cell{padding:.5em .8em;}
    \\.swatch{display:inline-block;width:.9em;height:.9em;border:1px solid var(--rule);vertical-align:-1px;}
    \\.old,.meh{color:var(--tok-builtin);}
    \\.new,.win{color:var(--tok-str);}
    \\.crit{
    \\  margin:1.2em 0;padding:.7em 1em;background:var(--panel);
    \\  border:1px solid var(--rule);border-left:3px solid #e0555f;border-radius:3px;
    \\}
    \\/* The examples gallery (index.html): the list of examples on the left, the
    \\   selected one running in a frame that fills the rest. On a phone the list
    \\   is a drawer over the example, under the bar. `list-open` shows the list. */
    \\body.gallery{
    \\  max-width:none;margin:0;padding:0;height:100vh;height:100dvh;overflow:hidden;
    \\  display:grid;grid-template-columns:1fr;grid-template-rows:minmax(0,1fr);
    \\  color-scheme:dark;
    \\}
    \\body.gallery.list-open{grid-template-columns:minmax(300px,28%) 1fr;}
    \\.gallery a{border:0;}
    \\.g-side{display:none;flex-direction:column;min-height:0;background:var(--bg);border-right:1px solid var(--rule);}
    \\.list-open .g-side{display:flex;}
    \\.g-head{display:flex;flex-wrap:wrap;align-items:baseline;gap:0 1em;padding:.7em 1em .6em;font-size:.85em;}
    \\.g-head a{color:var(--dim);}
    \\.g-head a:hover{color:var(--link);}
    \\.g-head .g-logo{margin-right:auto;font-size:1.1rem;font-weight:700;color:var(--fg);white-space:nowrap;}
    \\.g-filters{display:flex;flex-wrap:wrap;gap:.4em;padding:0 1em;}
    \\.g-filters input,.g-filters select{
    \\  min-width:0;padding:.35em .5em;background:var(--panel);color:var(--fg);
    \\  border:1px solid var(--rule);border-radius:3px;font:inherit;font-size:.85em;
    \\}
    \\.g-filters input{flex:1 1 10em;}
    \\.g-filters select{flex:1 1 auto;}
    \\.g-filters input:focus,.g-filters select:focus{outline:none;border-color:var(--tok-fn);}
    \\.g-count{padding:.45em 1em;color:var(--faint);font-size:.75em;border-bottom:1px solid var(--rule);}
    \\.g-list{flex:1;overflow-y:auto;padding-bottom:3em;font-size:13px;}
    \\.g-group{
    \\  position:sticky;top:0;padding:.8em 1em .3em;background:var(--bg);
    \\  color:var(--faint);font-size:.8em;letter-spacing:.14em;text-transform:uppercase;
    \\}
    \\/* A row: the example's screenshot (web/shots/<name>.png, which `zig build
    \\   gallery-shots` saves), and beside it the name, the stars and the first
    \\   three lines of the description. The picture is cropped to its box, so
    \\   every row is the same height whatever the example's shape. scroll-margin:
    \\   scrolled into view, a row clears the sticky module heading. */
    \\.g-item{
    \\  display:flex;align-items:flex-start;gap:.7em;padding:.3em 1em;
    \\  color:var(--dim);border-left:2px solid transparent;scroll-margin-top:2.4em;
    \\}
    \\.g-item:hover{color:var(--fg);background:var(--panel);}
    \\.g-item.on{color:#fff;background:var(--panel-2);border-left-color:var(--tok-fn);}
    \\.g-shot{
    \\  flex:none;display:block;width:80px;height:60px;max-width:none;object-fit:cover;
    \\  background:var(--panel);border:1px solid var(--rule);border-radius:2px;
    \\}
    \\.g-text{flex:1;min-width:0;line-height:1.3;}
    \\.g-name{display:flex;justify-content:space-between;gap:.6em;}
    \\.g-name span:first-child{overflow:hidden;text-overflow:ellipsis;white-space:nowrap;}
    \\.g-about{
    \\  display:-webkit-box;-webkit-box-orient:vertical;-webkit-line-clamp:3;line-clamp:3;
    \\  overflow:hidden;color:var(--faint);font-size:11px;
    \\}
    \\.g-item:hover .g-about,.g-item.on .g-about{color:var(--dim);}
    \\.g-stars{color:var(--faint);font-size:.8em;white-space:nowrap;}
    \\.g-none{padding:1em;color:var(--faint);}
    \\.g-main{display:flex;flex-direction:column;min-width:0;min-height:0;}
    \\.g-bar{
    \\  flex:none;display:flex;align-items:center;gap:.4em;height:44px;padding:0 .6em;
    \\  border-bottom:1px solid var(--rule);white-space:nowrap;
    \\}
    \\.g-btn{
    \\  flex:none;width:30px;height:30px;padding:0;background:var(--panel);color:var(--dim);
    \\  border:1px solid var(--rule);border-radius:3px;font:inherit;cursor:pointer;
    \\}
    \\.g-btn:hover{color:var(--fg);border-color:var(--tok-fn);}
    \\.g-title{flex:1;min-width:0;overflow:hidden;text-overflow:ellipsis;padding-left:.4em;}
    \\.g-desc{margin-left:.6em;color:var(--dim);font-size:.9em;}
    \\.g-open{flex:none;padding:0 .4em;font-size:.9em;}
    \\.g-stage{flex:1;position:relative;min-height:0;}
    \\.g-stage iframe{position:absolute;inset:0;width:100%;height:100%;max-width:none;border:0;border-radius:0;}
    \\.g-intro{max-width:36em;margin:12vh auto 0;padding:0 1.5em;}
    \\/* The code pane under the example: web/<name>/source.json, highlighted at
    \\   build time by this file's highlightZig. `code-open` shows it; --f is the
    \\   stage's share of the height below the bar, set by dragging the divider. */
    \\.g-main{--f:.58;}
    \\.code-open .g-stage{flex:0 0 calc((100% - 44px) * var(--f));}
    \\.g-btn.g-wide{width:auto;padding:0 .7em;font-size:.85em;}
    \\.g-btn.on{color:var(--fg);border-color:var(--tok-fn);}
    \\.g-split{
    \\  display:none;flex:none;height:9px;margin:-4px 0;position:relative;z-index:2;
    \\  cursor:row-resize;touch-action:none;
    \\}
    \\.g-split::after{content:"";position:absolute;left:0;right:0;top:4px;height:1px;background:var(--rule);}
    \\.g-split:hover::after,.dragging .g-split::after{top:3px;height:3px;background:var(--tok-fn);}
    \\.code-open .g-split{display:block;}
    \\.dragging{cursor:row-resize;user-select:none;}
    \\.dragging iframe{pointer-events:none;}
    \\.g-code{display:none;flex:1 1 0;min-height:0;flex-direction:column;background:var(--bg);}
    \\.code-open .g-code{display:flex;}
    \\.g-tabs{
    \\  flex:none;display:flex;overflow-x:auto;background:var(--panel);
    \\  border-bottom:1px solid var(--rule);font-size:12px;
    \\}
    \\.g-tab{
    \\  flex:none;padding:.45em .9em;background:none;color:var(--dim);font:inherit;cursor:pointer;white-space:nowrap;
    \\  border:0;border-right:1px solid var(--rule);border-bottom:2px solid transparent;
    \\}
    \\.g-tab:hover{color:var(--fg);}
    \\.g-tab.on{color:#fff;background:var(--bg);border-bottom-color:var(--tok-fn);}
    \\.g-tab .n{margin-left:.6em;color:var(--faint);font-size:.9em;}
    \\.g-tab.g-copy{margin-left:auto;border-left:1px solid var(--rule);border-right:0;}
    \\.g-src{flex:1;min-height:0;overflow:auto;}
    \\.g-src:focus{outline:none;}
    \\.g-src:focus-visible{outline:1px solid var(--tok-fn);outline-offset:-1px;}
    \\.g-src pre{
    \\  margin:0;padding:8px 0 3em;background:none;border:0;border-radius:0;overflow:visible;
    \\  font-size:12.5px;line-height:1.55;
    \\}
    \\/* one row per source line; the number is a CSS counter, so it is never
    \\   selected or copied, and it stays on the first row of a wrapped line */
    \\.g-src code{display:block;counter-reset:ln;padding:0;}
    \\.g-src .l{display:block;position:relative;min-height:1.55em;padding:0 1.2em 0 calc(4ch + 2.2em);}
    \\.g-src .l::before{
    \\  counter-increment:ln;content:counter(ln);position:absolute;left:0;top:0;bottom:0;
    \\  width:calc(4ch + 1em);padding-right:.9em;box-sizing:border-box;
    \\  text-align:right;color:var(--faint);border-right:1px solid var(--rule);
    \\}
    \\.g-src-msg{padding:1em 1.2em;color:var(--faint);}
    \\@media(max-width:700px){
    \\  body.gallery.list-open{grid-template-columns:1fr;}
    \\  .g-side{position:fixed;inset:44px 0 0 0;z-index:3;border-right:0;}
    \\  .g-desc{display:none;}
    \\  .g-src .l{white-space:pre-wrap;overflow-wrap:anywhere;}
    \\}
    \\/* A tutorial pointer, sitting directly under the heading whose subject it
    \\   covers rather than pooled in a list at the foot of the page. */
    \\.tut{
    \\  margin:.2em 0 1.3em;padding:.55em .9em;background:var(--panel);
    \\  border:1px solid var(--rule);border-left:3px solid var(--tok-fn);border-radius:3px;
    \\  color:var(--dim);font-size:.9em;
    \\}
    \\.tut a{color:var(--link);border:0;font-weight:700;}
    \\.tut-index{list-style:none;padding-left:0;}
    \\.tut-index li{padding:.25em 0;border-bottom:1px solid var(--rule);}
    \\.tut-index a{border:0;}
    \\/* a wall of small pictures, each a link to what it shows */
    \\.wall{display:grid;grid-template-columns:repeat(6,1fr);gap:4px;margin:0 0 1.8em;}
    \\.wall a{display:block;border:0;line-height:0;}
    \\.wall img{
    \\  width:100%;aspect-ratio:16/9;object-fit:cover;border:1px solid var(--rule);border-radius:2px;
    \\}
    \\.wall a:hover img{border-color:var(--link);}
    \\@media(max-width:700px){.wall{grid-template-columns:repeat(4,1fr);}}
    \\/* pictures in a text: one in the middle of the column (`picture`, or `drawing` for an <svg>), or several beside
    \\   each other (`pictures`): two on a phone, more if they are `small`, one below the other if they are `large`. */
    \\.picture,.drawing{margin:1.6em auto;max-width:560px;}
    \\.picture.wide{max-width:none;}
    \\.picture img,.pictures img,.drawing svg{display:block;width:100%;border-radius:4px;}
    \\.drawing svg{background:#0f172a;border:1px solid #334155;}
    \\.pictures{
    \\  display:grid;gap:.9em .7em;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));margin:1.4em 0;
    \\}
    \\.pictures.small{grid-template-columns:repeat(auto-fit,minmax(100px,1fr));}
    \\.pictures.large{grid-template-columns:repeat(auto-fit,minmax(min(100%,250px),1fr));}
    \\.pictures figure{margin:0;}
    \\.picture figcaption,.pictures figcaption,.drawing figcaption{
    \\  color:var(--dim);font-size:.87em;line-height:1.5;margin-top:.5em;
    \\}
    \\/* a picture of a few dots, shown large: each dot stays a square */
    \\.dots{image-rendering:pixelated;}
    \\/* a page's contents (docfmt's `contents` marker), beside the page where the window has the room for it */
    \\.side{display:none;}
    \\@media(min-width:1300px){
    \\  .side{
    \\    display:block;position:fixed;top:2.2rem;bottom:1.5rem;left:max(1rem,calc(50% - 430px - 13.5rem));
    \\    width:12rem;overflow-y:auto;font-size:.74em;line-height:1.45;scrollbar-width:thin;
    \\    scrollbar-color:var(--rule) transparent;
    \\  }
    \\  .side a{display:block;border:0;color:var(--faint);padding:.12em 0 .12em .9em;}
    \\  .side a.of-h2{color:var(--dim);margin-top:.55em;padding-left:0;}
    \\  .side a:hover{color:var(--link);}
    \\}
    \\/* `.reveal` was animated in by the JS that docfmt replaced; without a rule
    \\   it is simply visible, which is the correct end state. */
    \\@media(max-width:700px){body{font-size:14px;padding:1.4rem .8rem 4rem;}pre{font-size:12px;}}
    \\/* a table wider than a phone scrolls in its own box: it would make the whole page wider, and its text smaller */
    \\@media(max-width:700px){table{display:block;overflow-x:auto;}}
    \\/* The slide presentation (presentation.html): 16:9 full-viewport deck, hard cuts,
    \\   live single-iframe WebGPU demo stages, and an optional overview grid. */
    \\body.deck-page{
    \\  --strong:#fff;--rule-hi:#3a3a3a;--accent:var(--link);--warm:var(--tok-num);
    \\  --green:var(--tok-str);--red:#e0555f;
    \\  --sans:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif;
    \\  max-width:none;margin:0;padding:0;width:100vw;height:100vh;height:100dvh;overflow:hidden;
    \\  font-family:var(--sans);font-size:16px;line-height:normal;color-scheme:dark;
    \\  -webkit-font-smoothing:antialiased;
    \\}
    \\body.deck-page h1,body.deck-page h2,body.deck-page h3{
    \\  font-family:var(--sans);border:0;padding:0;
    \\}
    \\body.deck-page a{border-bottom:1px solid var(--rule);}
    \\body.deck-page a:hover{border-bottom-color:var(--accent);}
    \\body.deck-page code{
    \\  font-family:var(--mono);font-size:.88em;background:var(--panel);
    \\  border:1px solid var(--rule);border-radius:2px;padding:.06em .34em;color:var(--strong);
    \\}
    \\body.deck-page pre{margin:0;}
    \\body.deck-page pre code{border:0;padding:0;background:none;color:var(--fg);}
    \\body.deck-page iframe{max-width:none;border:0;border-radius:0;}
    \\body.deck-page table{width:100%;border-collapse:collapse;margin:0;}
    \\.dk-deck{position:relative;width:100vw;height:100vh;height:100dvh;display:flex;flex-direction:column;}
    \\.dk-viewport{position:relative;flex:1;min-height:0;width:100%;}
    \\.dk-slide{
    \\  display:none;width:100%;height:100%;overflow:hidden;flex-direction:column;justify-content:center;
    \\  padding:clamp(24px,3.2vw,48px) clamp(28px,4vw,64px) clamp(54px,6vh,68px);
    \\}
    \\.dk-slide.active{display:flex;}
    \\.dk-slide.dk-demo-slide{
    \\  padding:clamp(16px,2vw,28px) clamp(20px,2.5vw,36px) clamp(52px,5.8vh,64px);justify-content:stretch;
    \\}
    \\.dk-slide.dk-full-demo{padding:16px 24px 54px;justify-content:stretch;}
    \\.dk-eyebrow{
    \\  font-family:var(--mono);font-size:clamp(11px,.92vw,13px);letter-spacing:.14em;
    \\  text-transform:uppercase;color:var(--faint);margin:0 0 10px;
    \\}
    \\.dk-eyebrow .dk-num{color:var(--accent);}
    \\body.deck-page h1.dk-hero{
    \\  font-family:var(--mono);font-size:clamp(60px,9vw,126px);font-weight:700;
    \\  letter-spacing:-.04em;line-height:1;color:var(--strong);margin:0 0 18px;
    \\}
    \\body.deck-page h2.dk-title{
    \\  font-size:clamp(30px,3.6vw,52px);font-weight:700;letter-spacing:-.028em;
    \\  line-height:1.1;color:var(--strong);margin:0 0 22px;
    \\}
    \\.dk-rail h2.dk-title{font-size:clamp(22px,2.2vw,34px);margin:0 0 14px;}
    \\.dk-subtitle{
    \\  font-size:clamp(18px,1.9vw,28px);line-height:1.4;color:var(--dim);
    \\  font-weight:400;max-width:38ch;margin:0;
    \\}
    \\ul.dk-points{
    \\  list-style:none;margin:0;padding:0;display:flex;flex-direction:column;gap:clamp(12px,1.5vh,20px);
    \\}
    \\ul.dk-points li{
    \\  position:relative;margin:0;padding-left:20px;font-size:clamp(16px,1.35vw,21px);
    \\  line-height:1.4;color:var(--fg);
    \\}
    \\.dk-rail ul.dk-points{gap:clamp(9px,1.15vh,14px);}
    \\.dk-rail ul.dk-points li{font-size:clamp(13.5px,1.05vw,16px);line-height:1.42;}
    \\ul.dk-points li::before{content:"\2014";position:absolute;left:0;color:var(--accent);font-family:var(--mono);}
    \\ul.dk-points li strong{color:var(--strong);font-weight:600;}
    \\pre.dk-code{
    \\  padding:clamp(12px,1.2vw,16px) clamp(14px,1.4vw,18px);background:var(--panel);
    \\  border:1px solid var(--rule);border-radius:3px;font-family:var(--mono);
    \\  font-size:clamp(11.5px,.92vw,14px);line-height:1.5;color:var(--fg);overflow-x:auto;tab-size:4;
    \\}
    \\pre.dk-code.dk-compact{font-size:clamp(10.8px,.82vw,12.8px);line-height:1.44;padding:10px 12px;}
    \\.dk-code-wrap{display:flex;flex-direction:column;}
    \\.dk-code-cap{
    \\  display:flex;justify-content:space-between;align-items:center;padding:5px 11px;
    \\  background:var(--panel-2);border:1px solid var(--rule);border-bottom:0;
    \\  border-radius:3px 3px 0 0;font-family:var(--mono);font-size:11px;color:var(--faint);
    \\}
    \\.dk-code-cap .dk-lang{letter-spacing:.14em;text-transform:uppercase;color:var(--dim);}
    \\.dk-code-wrap pre.dk-code{border-radius:0 0 3px 3px;}
    \\.dk-title-layout{
    \\  display:flex;flex-direction:column;height:100%;justify-content:space-between;
    \\  max-width:1320px;width:100%;margin:0 auto;
    \\}
    \\.dk-title-top{padding-top:clamp(20px,6vh,72px);}
    \\.dk-title-meta{
    \\  margin-top:26px;font-family:var(--mono);font-size:clamp(12px,1vw,14px);
    \\  color:var(--dim);display:flex;flex-wrap:wrap;gap:8px 24px;
    \\}
    \\.dk-mosaic{
    \\  display:grid;grid-template-columns:repeat(8,1fr);gap:6px;border-top:1px solid var(--rule);padding-top:14px;
    \\}
    \\.dk-mosaic img{
    \\  display:block;width:100%;aspect-ratio:16/10;object-fit:cover;background:var(--panel);
    \\  border:1px solid var(--rule);border-radius:2px;
    \\}
    \\.dk-max{max-width:1240px;width:100%;margin:0 auto;}
    \\table.dk-replace{font-family:var(--mono);font-size:clamp(13px,1.15vw,17px);}
    \\table.dk-replace th,table.dk-replace td{
    \\  padding:clamp(9px,1.2vh,14px) 16px;border:0;border-bottom:1px solid var(--rule);
    \\  text-align:left;background:none;
    \\}
    \\table.dk-replace th{
    \\  font-size:11px;letter-spacing:.14em;text-transform:uppercase;color:var(--faint);
    \\  border-bottom-color:var(--rule-hi);
    \\}
    \\table.dk-replace .dk-gone{color:var(--dim);text-decoration:line-through;text-decoration-color:var(--red);}
    \\table.dk-replace .dk-zig{color:var(--strong);font-weight:600;}
    \\table.dk-replace .dk-loc{color:var(--accent);text-align:right;font-variant-numeric:tabular-nums;}
    \\.dk-stats{
    \\  display:grid;grid-template-columns:repeat(4,1fr);gap:16px;
    \\  margin-top:clamp(18px,2.8vh,30px);padding-top:clamp(14px,2vh,22px);border-top:1px solid var(--rule);
    \\}
    \\.dk-stat-val{
    \\  font-family:var(--mono);font-size:clamp(26px,2.8vw,42px);font-weight:700;
    \\  color:var(--strong);line-height:1.05;letter-spacing:-.03em;
    \\}
    \\.dk-stat-val.dk-accent{color:var(--accent);}
    \\.dk-stat-lab{font-family:var(--mono);font-size:clamp(11px,.88vw,13px);color:var(--dim);margin-top:5px;}
    \\.dk-two-col{
    \\  display:grid;grid-template-columns:1.18fr .82fr;gap:clamp(24px,3.2vw,52px);align-items:center;
    \\}
    \\.dk-diag{
    \\  background:var(--panel);border:1px solid var(--rule);border-radius:3px;
    \\  padding:clamp(12px,1.6vw,22px) clamp(14px,2vw,28px);
    \\  display:flex;flex-direction:column;align-items:center;
    \\}
    \\.dk-diag svg{width:100%;height:auto;max-height:54vh;display:block;}
    \\.dk-diag-strip{
    \\  display:flex;flex-wrap:wrap;justify-content:space-between;gap:12px 24px;
    \\  margin-top:14px;font-family:var(--mono);font-size:clamp(12px,1vw,14px);color:var(--dim);
    \\}
    \\.dk-diag-strip strong{color:var(--strong);}
    \\.dk-split{
    \\  display:grid;grid-template-columns:minmax(270px,31%) 1fr;gap:clamp(16px,2vw,26px);
    \\  width:100%;height:100%;min-height:0;
    \\}
    \\.dk-split.dk-code-rail{grid-template-columns:minmax(340px,38%) 1fr;}
    \\.dk-rail{
    \\  display:flex;flex-direction:column;justify-content:space-between;
    \\  min-height:0;padding:2px 0;overflow-y:auto;
    \\}
    \\.dk-rail-body{display:flex;flex-direction:column;gap:12px;}
    \\.dk-hint{
    \\  margin-top:12px;padding-top:10px;border-top:1px solid var(--rule);
    \\  font-family:var(--mono);font-size:11.5px;line-height:1.45;color:var(--faint);
    \\}
    \\.dk-hint strong{color:var(--dim);font-weight:600;}
    \\.dk-machines{display:flex;flex-direction:column;gap:6px;}
    \\.dk-mrow{
    \\  display:flex;align-items:baseline;gap:10px;padding:7px 10px;background:var(--panel);
    \\  border:1px solid var(--rule);border-radius:2px;font-size:clamp(12.5px,.98vw,14.5px);
    \\}
    \\.dk-mtag{
    \\  font-family:var(--mono);font-size:11px;text-transform:uppercase;letter-spacing:.08em;
    \\  color:var(--accent);min-width:74px;flex-shrink:0;
    \\}
    \\.dk-mrow.dk-warm .dk-mtag{color:var(--warm);}
    \\.dk-mrow.dk-green .dk-mtag{color:var(--green);}
    \\.dk-bg-strip{display:grid;grid-template-columns:repeat(3,1fr);gap:6px;font-family:var(--mono);font-size:11px;}
    \\.dk-bg-cell{
    \\  background:var(--panel);border:1px solid var(--rule);border-radius:2px;padding:6px 8px;color:var(--dim);
    \\}
    \\.dk-bg-cell strong{
    \\  display:block;color:var(--accent);font-size:10.5px;letter-spacing:.08em;margin-bottom:2px;
    \\}
    \\.dk-stage{
    \\  display:flex;flex-direction:column;min-width:0;min-height:0;height:100%;
    \\  border:1px solid var(--rule);border-radius:3px;background:#000;overflow:hidden;
    \\}
    \\.dk-bar{
    \\  flex:none;display:flex;align-items:center;justify-content:space-between;gap:10px;
    \\  min-height:36px;padding:4px 8px;background:var(--panel-2);border-bottom:1px solid var(--rule);
    \\  font-family:var(--mono);font-size:12px;
    \\}
    \\.dk-tabs{display:flex;align-items:center;gap:4px;overflow-x:auto;min-width:0;scrollbar-width:none;}
    \\.dk-tabs::-webkit-scrollbar{display:none;}
    \\.dk-tab{
    \\  appearance:none;background:transparent;color:var(--dim);border:1px solid transparent;border-radius:2px;
    \\  padding:3px 8px;font-family:var(--mono);font-size:11.5px;cursor:pointer;white-space:nowrap;
    \\}
    \\.dk-tab:hover{color:var(--fg);border-color:var(--rule-hi);}
    \\.dk-tab.active{background:var(--bg);color:var(--strong);border-color:var(--accent);}
    \\.dk-single{color:var(--fg);padding:0 4px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;}
    \\.dk-acts{display:flex;align-items:center;gap:6px;flex-shrink:0;}
    \\.dk-dot{width:7px;height:7px;border-radius:50%;background:var(--faint);display:inline-block;margin-right:2px;}
    \\.dk-dot.live{background:var(--green);}
    \\.dk-btn{
    \\  appearance:none;background:var(--panel);color:var(--dim);border:1px solid var(--rule);border-radius:2px;
    \\  padding:3px 8px;font-family:var(--mono);font-size:11px;cursor:pointer;text-decoration:none;line-height:1.3;
    \\}
    \\body.deck-page a.dk-btn{border:1px solid var(--rule);}
    \\.dk-btn:hover,body.deck-page a.dk-btn:hover{color:var(--strong);border-color:var(--accent);}
    \\.dk-fbox{position:relative;flex:1;min-height:0;width:100%;background:#000;}
    \\.dk-poster{
    \\  position:absolute;inset:0;width:100%;height:100%;object-fit:contain;background:#050505;opacity:.75;
    \\}
    \\.dk-plabel{
    \\  position:absolute;left:14px;bottom:14px;padding:5px 10px;background:rgba(10,10,10,.9);
    \\  border:1px solid var(--rule);border-radius:2px;font-family:var(--mono);font-size:11.5px;color:var(--dim);
    \\}
    \\.dk-fbox iframe{position:absolute;inset:0;width:100%;height:100%;background:#000;z-index:2;}
    \\.dk-full-head{
    \\  display:flex;align-items:baseline;justify-content:space-between;gap:16px;margin-bottom:10px;flex-wrap:wrap;
    \\}
    \\body.deck-page .dk-full-head h2{
    \\  font-size:clamp(20px,2vw,28px);font-weight:700;color:var(--strong);margin:0;letter-spacing:-.02em;
    \\}
    \\.dk-full-links{font-family:var(--mono);font-size:12.5px;color:var(--dim);display:flex;gap:18px;}
    \\.dk-chrome{
    \\  position:fixed;left:0;right:0;bottom:0;height:44px;padding:0 20px;display:flex;align-items:center;
    \\  justify-content:space-between;background:#0a0a0a;border-top:1px solid var(--rule);
    \\  font-family:var(--mono);font-size:12px;color:var(--faint);z-index:40;user-select:none;
    \\}
    \\.dk-cleft{display:flex;align-items:center;gap:14px;min-width:0;}
    \\.dk-brand{color:var(--fg);font-weight:700;cursor:pointer;}
    \\body.deck-page .dk-home-link{color:var(--dim);border:0;font-size:11.5px;}
    \\body.deck-page .dk-home-link:hover{color:var(--accent);}
    \\.dk-csec{color:var(--faint);white-space:nowrap;overflow:hidden;text-overflow:ellipsis;}
    \\.dk-cright{display:flex;align-items:center;gap:6px;flex-shrink:0;}
    \\.dk-nav{
    \\  appearance:none;background:var(--panel);color:var(--dim);border:1px solid var(--rule);border-radius:2px;
    \\  height:28px;min-width:28px;padding:0 8px;font-family:var(--mono);font-size:12px;cursor:pointer;
    \\}
    \\.dk-nav:hover{color:var(--strong);border-color:var(--accent);}
    \\.dk-nav.active{color:var(--strong);border-color:var(--accent);background:var(--panel-2);}
    \\.dk-count{
    \\  appearance:none;background:transparent;border:1px solid transparent;color:var(--fg);
    \\  font-family:var(--mono);font-size:12px;padding:3px 8px;border-radius:2px;
    \\  cursor:pointer;font-variant-numeric:tabular-nums;
    \\}
    \\.dk-count:hover{border-color:var(--rule-hi);}
    \\.dk-prog{position:fixed;left:0;right:0;bottom:0;height:2px;background:var(--panel-2);z-index:45;}
    \\.dk-prog-fill{height:100%;background:var(--accent);width:0%;}
    \\.dk-drawer{
    \\  display:none;position:fixed;right:16px;bottom:54px;width:min(460px,calc(100vw - 32px));max-height:46vh;
    \\  background:var(--panel);border:1px solid var(--rule-hi);border-radius:3px;z-index:50;flex-direction:column;
    \\}
    \\.dk-drawer.open{display:flex;}
    \\.dk-dhead{
    \\  display:flex;align-items:center;justify-content:space-between;padding:8px 12px;background:var(--panel-2);
    \\  border-bottom:1px solid var(--rule);font-family:var(--mono);font-size:11px;color:var(--dim);
    \\  text-transform:uppercase;letter-spacing:.1em;
    \\}
    \\.dk-dbody{padding:12px 14px;overflow-y:auto;font-size:13.5px;line-height:1.55;color:var(--fg);}
    \\.dk-dbody p{margin:0 0 10px;}
    \\.dk-dbody p:last-child{margin-bottom:0;}
    \\.dk-dcue{
    \\  margin-top:10px;padding:7px 10px;background:var(--bg);border-left:2px solid var(--accent);
    \\  font-family:var(--mono);font-size:11.5px;color:var(--dim);
    \\}
    \\.dk-modal{
    \\  display:none;position:fixed;inset:0;background:var(--bg);z-index:60;padding:22px 32px 48px;overflow-y:auto;
    \\}
    \\.dk-modal.open{display:block;}
    \\.dk-mhead{
    \\  display:flex;align-items:center;justify-content:space-between;gap:16px;max-width:1320px;
    \\  margin:0 auto 16px;padding-bottom:10px;border-bottom:1px solid var(--rule);font-family:var(--mono);
    \\}
    \\body.deck-page .dk-mhead h3{
    \\  margin:0;font-family:var(--mono);font-size:14px;color:var(--strong);
    \\  letter-spacing:.08em;text-transform:uppercase;
    \\}
    \\.dk-mctrl{display:flex;align-items:center;gap:10px;font-size:12px;color:var(--dim);}
    \\.dk-ovgrid{
    \\  display:grid;grid-template-columns:repeat(auto-fill,minmax(260px,1fr));
    \\  gap:10px;max-width:1320px;margin:0 auto;
    \\}
    \\.dk-ovcard{
    \\  appearance:none;text-align:left;background:var(--panel);border:1px solid var(--rule);border-radius:3px;
    \\  padding:12px 14px;cursor:pointer;display:flex;flex-direction:column;gap:5px;
    \\}
    \\.dk-ovcard:hover{border-color:var(--rule-hi);background:var(--panel-2);}
    \\.dk-ovcard.current{border-color:var(--accent);}
    \\.dk-ovnum{font-family:var(--mono);font-size:11px;color:var(--accent);}
    \\.dk-ovtitle{font-size:14px;font-weight:600;color:var(--strong);line-height:1.3;}
    \\.dk-ovmeta{font-family:var(--mono);font-size:11px;color:var(--faint);}
    \\.dk-help{
    \\  max-width:500px;margin:12vh auto 0;background:var(--panel);
    \\  border:1px solid var(--rule-hi);border-radius:3px;padding:20px 24px;
    \\}
    \\body.deck-page .dk-help h3{
    \\  margin:0 0 14px;font-family:var(--mono);font-size:13px;text-transform:uppercase;
    \\  letter-spacing:.1em;color:var(--strong);
    \\}
    \\.dk-hgrid{display:grid;grid-template-columns:110px 1fr;gap:8px 14px;font-size:13.5px;color:var(--dim);}
    \\.dk-hgrid kbd{
    \\  font-family:var(--mono);font-size:12px;color:var(--strong);background:var(--bg);
    \\  border:1px solid var(--rule);border-radius:2px;padding:1px 6px;justify-self:start;
    \\}
    \\@media(max-width:960px){
    \\  .dk-slide{overflow-y:auto;justify-content:flex-start;}
    \\  .dk-split,.dk-split.dk-code-rail,.dk-two-col{grid-template-columns:1fr;height:auto;}
    \\  .dk-stage{height:54vh;min-height:320px;}
    \\  .dk-stats{grid-template-columns:repeat(2,1fr);}
    \\  .dk-mosaic{grid-template-columns:repeat(4,1fr);}
    \\  .dk-csec{display:none;}
    \\}
    \\@media(max-width:700px){
    \\  body.deck-page{padding:0;font-size:16px;}
    \\  body.deck-page table.dk-replace{display:table;}
    \\}
    \\</style>
;

/// The command line (std's cli, `src/command_line.zig`): the page comes on stdin, and a page that shows what the build
/// makes of a function is given the files holding it.
const Args = struct {
    @"--made-wgsl": ?[]const u8 = null,
    @"--made-js": ?[]const u8 = null,
    @"--made-function": []const u8 = "",
    @"--picture-folder": ?[]const u8 = null,
    @"--picture": []const []const u8 = &.{},
};

const docfmt_cli: cli.Config(Args) = .{
    .prog = "docfmt",
    .description = "Formats a doc page for publishing: the page on stdin, styled and highlighted on stdout.",
    .args = .{
        .@"--made-wgsl" = .{ .description = "the WGSL file whose function a `made-wgsl` marker shows" },
        .@"--made-js" = .{ .description = "the JavaScript file whose function a `made-js` marker shows" },
        .@"--made-function" = .{ .description = "what that function's name holds, in both files" },
        .@"--picture-folder" = .{ .description = "the folder of the page's pictures, by its name beside the source" },
        .@"--picture" = .{ .description = "a picture of that folder, to put into the page" },
    },
};

const contents_marker: []const u8 = "<!--docfmt:contents-->";
const made_wgsl_marker: []const u8 = "<!--docfmt:made-wgsl-->";
const made_js_marker: []const u8 = "<!--docfmt:made-js-->";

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

/// Which highlighter a `<code class="...">` value selects.  An unrecognised class
/// means "not code we know", and the block passes through untouched - that is
/// what keeps shell blocks and ASCII diagrams from coming out speckled.
const Lang = enum { zig, wgsl };

fn langOf(class: []const u8) ?Lang {
    if (eql(u8, class, "zig")) {
        return .zig;
    }
    if (eql(u8, class, "language-zig")) {
        return .zig;
    }
    if (eql(u8, class, "wgsl")) {
        return .wgsl;
    }
    if (eql(u8, class, "language-wgsl")) {
        return .wgsl;
    }
    return null;
}

// Decode the handful of entities the pages actually use, and normalize line
// endings.  A bare `&` (Zig address-of, e.g. `&sw`) that isn't a known entity is
// kept literal - the pages write those unescaped.
fn htmlDecode(gpa: Allocator, s: []const u8) ![]u8 {
    var out: ArrayList(u8) = .empty;
    var j: usize = 0;
    while (j < s.len) {
        const c: u8 = s[j];
        if (c == '\r') {
            try out.append(gpa, '\n');
            j += if (j + 1 < s.len and s[j + 1] == '\n') @as(usize, 2) else 1;
            continue;
        }
        if (c == '&') {
            const rest: []const u8 = s[j..];
            if (startsWith(u8, rest, "&lt;")) {
                try out.append(gpa, '<');
                j += 4;
                continue;
            }
            if (startsWith(u8, rest, "&gt;")) {
                try out.append(gpa, '>');
                j += 4;
                continue;
            }
            if (startsWith(u8, rest, "&amp;")) {
                try out.append(gpa, '&');
                j += 5;
                continue;
            }
            if (startsWith(u8, rest, "&quot;")) {
                try out.append(gpa, '"');
                j += 6;
                continue;
            }
            if (startsWith(u8, rest, "&#39;")) {
                try out.append(gpa, '\'');
                j += 5;
                continue;
            }
        }
        try out.append(gpa, c);
        j += 1;
    }
    return out.toOwnedSlice(gpa);
}

// Re-escape for HTML text content.  Only &, <, > matter; quotes stay literal,
// matching the existing convention (e.g. `"zimr"` unescaped in code).
pub fn escapeInto(w: *Writer, s: []const u8) !void {
    var start: usize = 0;
    var j: usize = 0;
    while (j < s.len) : (j += 1) {
        const rep: ?[]const u8 = switch (s[j]) {
            '&' => "&amp;",
            '<' => "&lt;",
            '>' => "&gt;",
            else => null,
        };
        if (rep) |r| {
            try w.writeAll(s[start..j]);
            try w.writeAll(r);
            start = j + 1;
        }
    }
    try w.writeAll(s[start..]);
}

// Emit an inter-token gap, wrapping `//` line comments in a comment span and
// passing whitespace through untouched.
fn emitGap(w: *Writer, gap: []const u8) !void {
    var run_start: usize = 0;
    var j: usize = 0;
    while (j < gap.len) {
        if (gap[j] == '/' and j + 1 < gap.len and gap[j + 1] == '/') {
            try escapeInto(w, gap[run_start..j]);
            var k: usize = j;
            while (k < gap.len and gap[k] != '\n') {
                k += 1;
            }
            try w.writeAll("<span class=\"tok-comment\">");
            try escapeInto(w, gap[j..k]);
            try w.writeAll("</span>");
            j = k;
            run_start = k;
        } else {
            j += 1;
        }
    }
    try escapeInto(w, gap[run_start..]);
}

fn classOfZig(tag: Tag) ?[]const u8 {
    return switch (tag) {
        .string_literal, .multiline_string_literal_line, .char_literal => "tok-str",
        .number_literal => "tok-num",
        .builtin => "tok-builtin",
        .doc_comment, .container_doc_comment => "tok-comment",
        else => if (startsWith(u8, @tagName(tag), "keyword_")) "tok-kw" else null,
    };
}

fn emitSpan(w: *Writer, cls: ?[]const u8, text: []const u8) !void {
    if (cls) |c| {
        try w.writeAll("<span class=\"");
        try w.writeAll(c);
        try w.writeAll("\">");
        try escapeInto(w, text);
        try w.writeAll("</span>");
    } else {
        try escapeInto(w, text);
    }
}

/// Writes `decoded` (plain Zig source, LF line endings) as escaped HTML with
/// `tok-*` spans. `pub` for its one other caller, tools/example_source.zig,
/// which highlights the gallery's example sources with this same code - so the
/// code pane and every doc page share one highlighter. No span it writes
/// crosses a newline: Zig has no multi-line token (a `\\` string is one token
/// per line, and comments end at the newline).
pub fn highlightZig(gpa: Allocator, w: *Writer, decoded: []const u8) !void {
    const buf: [:0]u8 = try gpa.allocSentinel(u8, decoded.len, 0);
    @memcpy(buf, decoded);

    var tok: std.zig.Tokenizer = .init(buf);
    var cursor: usize = 0;
    while (true) {
        const t: Token = tok.next();
        // The gap between tokens holds whitespace and `//` line comments, which
        // the tokenizer skips; emit it with comment spans applied.
        try emitGap(w, decoded[cursor..t.loc.start]);
        if (t.tag == .eof) {
            break;
        }
        const text: []const u8 = decoded[t.loc.start..t.loc.end];
        // An identifier immediately followed by `(` is a call - the one piece of
        // context std.zig.Token does not carry, and the one that makes a code
        // block readable at a glance.
        const is_call: bool = t.tag == .identifier and
            indexOfScalarPos(u8, decoded, t.loc.end, '(') == t.loc.end;
        const cls: ?[]const u8 = if (is_call) "tok-fn" else classOfZig(t.tag);
        try emitSpan(w, cls, text);
        cursor = t.loc.end;
    }
}

fn isIdentStart(c: u8) bool {
    return c == '_' or (c >= 'a' and c <= 'z') or (c >= 'A' and c <= 'Z');
}

fn isDigit(c: u8) bool {
    return c >= '0' and c <= '9';
}

fn isIdentPart(c: u8) bool {
    return isIdentStart(c) or isDigit(c);
}

fn isHexDigit(c: u8) bool {
    return isDigit(c) or (c >= 'a' and c <= 'f') or (c >= 'A' and c <= 'F');
}

fn isWgslWord(list: []const []const u8, w: []const u8) bool {
    for (list) |k| {
        if (eql(u8, k, w)) {
            return true;
        }
    }
    return false;
}

// WGSL's lexical shape is C-like and its keyword set is small, so a single
// left-to-right pass is enough - and being one pass is what stops a keyword
// inside a comment or a string from ever being tagged.
const wgsl_kw = [_][]const u8{
    "fn",      "let",      "var",   "const",  "struct",   "return", "if",    "else",
    "for",     "while",    "loop",  "break",  "continue", "switch", "case",  "default",
    "discard", "override", "alias", "enable", "requires", "true",   "false", "bitcast",
};

const wgsl_ty = [_][]const u8{
    "u32",        "i32",     "f32",     "f16",       "bool",     "vec2",    "vec3",  "vec4",
    "vec2u",      "vec3u",   "vec4u",   "vec2f",     "vec3f",    "vec4f",   "vec2i", "vec3i",
    "vec4i",      "mat2x2",  "mat3x3",  "mat4x4",    "array",    "atomic",  "ptr",   "texture_2d",
    "sampler",    "storage", "uniform", "workgroup", "function", "private", "read",  "write",
    "read_write",
};

fn highlightWgsl(w: *Writer, src: []const u8) !void {
    var i: usize = 0;
    while (i < src.len) {
        const c: u8 = src[i];
        // line comment
        if (c == '/' and i + 1 < src.len and src[i + 1] == '/') {
            var j: usize = i;
            while (j < src.len and src[j] != '\n') : (j += 1) {}
            try emitSpan(w, "tok-comment", src[i..j]);
            i = j;
            continue;
        }
        // block comment
        if (c == '/' and i + 1 < src.len and src[i + 1] == '*') {
            const end: usize = indexOfPos(u8, src, i + 2, "*/") orelse src.len;
            const stop: usize = @min(end + 2, src.len);
            try emitSpan(w, "tok-comment", src[i..stop]);
            i = stop;
            continue;
        }
        // attribute: @group, @binding, @workgroup_size...
        if (c == '@' and i + 1 < src.len and isIdentStart(src[i + 1])) {
            var j: usize = i + 1;
            while (j < src.len and isIdentPart(src[j])) : (j += 1) {}
            try emitSpan(w, "tok-builtin", src[i..j]);
            i = j;
            continue;
        }
        // number
        if (isDigit(c) and (i == 0 or !isIdentPart(src[i - 1]))) {
            var j: usize = i;
            while (j < src.len and (isHexDigit(src[j]) or src[j] == 'x' or src[j] == 'X' or
                src[j] == '.' or src[j] == '_' or src[j] == 'u' or src[j] == 'i' or
                src[j] == 'h' or src[j] == 'f')) : (j += 1)
            {}
            try emitSpan(w, "tok-num", src[i..j]);
            i = j;
            continue;
        }
        // identifier / keyword / type / call
        if (isIdentStart(c)) {
            var j: usize = i;
            while (j < src.len and isIdentPart(src[j])) : (j += 1) {}
            const word: []const u8 = src[i..j];
            var k: usize = j;
            while (k < src.len and (src[k] == ' ' or src[k] == '\t')) : (k += 1) {}
            const cls: ?[]const u8 = if (isWgslWord(&wgsl_kw, word))
                "tok-kw"
            else if (isWgslWord(&wgsl_ty, word))
                "tok-type"
            else if (k < src.len and src[k] == '(')
                "tok-fn"
            else
                null;
            try emitSpan(w, cls, word);
            i = j;
            continue;
        }
        try escapeInto(w, src[i .. i + 1]);
        i += 1;
    }
}

fn highlightBlock(gpa: Allocator, w: *Writer, escaped: []const u8, lang: Lang) !void {
    // HTML-decode back to real source (normalizing CRLF -> LF).
    const decoded: []const u8 = try htmlDecode(gpa, escaped);
    switch (lang) {
        .zig => try highlightZig(gpa, w, decoded),
        .wgsl => try highlightWgsl(w, decoded),
    }
}

/// The page's contents: a link for each of its `<h2 id="...">` and `<h3 id="...">` headings, in order, the heading's
/// own words and markup inside it.
fn contentsOf(gpa: Allocator, src: []const u8) ![]const u8 {
    var made: Writer.Allocating = .init(gpa);
    const w: *Writer = &made.writer;
    try w.writeAll("<nav class=\"side\" aria-label=\"contents\">\n");
    var i: usize = 0;
    while (indexOfPos(u8, src, i, "<h")) |at| {
        i = at + 2;
        const is_section: bool = startsWith(u8, src[i..], "2 id=\"") or startsWith(u8, src[i..], "3 id=\"");
        if (!is_section) {
            continue;
        }
        const heading_level: u8 = src[i];
        const id_start: usize = i + "2 id=\"".len;
        const id_end: usize = indexOfScalarPos(u8, src, id_start, '"') orelse return error.UnclosedHeading;
        const words_start: usize = (indexOfScalarPos(u8, src, id_end, '>') orelse return error.UnclosedHeading) + 1;
        const words_end: usize = indexOfPos(u8, src, words_start, "</h") orelse return error.UnclosedHeading;
        try w.print("<a class=\"of-h{c}\" href=\"#{s}\">{s}</a>\n", .{
            heading_level,
            src[id_start..id_end],
            src[words_start..words_end],
        });
        i = words_end;
    }
    try w.writeAll("</nav>");
    return made.written();
}

/// The text of the first function of `file` whose name holds `name`, from its first line - `fn <name>(...` in WGSL,
/// `function <name>(...` in JavaScript - to the brace that closes it at the start of a line.
fn functionNamed(file: []const u8, name: []const u8) ?[]const u8 {
    var line_start: usize = 0;
    while (line_start < file.len) {
        const line_end: usize = indexOfScalarPos(u8, file, line_start, '\n') orelse file.len;
        const line: []const u8 = file[line_start..line_end];
        const is_function: bool = startsWith(u8, line, "fn ") or startsWith(u8, line, "function ");
        const name_end: usize = indexOfScalarPos(u8, line, 0, '(') orelse 0;
        if (is_function and indexOf(u8, line[0..name_end], name) != null) {
            const close: usize = indexOfPos(u8, file, line_end, "\n}") orelse return null;
            return file[line_start .. close + "\n}".len];
        }
        line_start = line_end + 1;
    }
    return null;
}

/// The code block a `made-...` marker stands for: the function of `path`'s file whose name holds `name`.
fn madeBlock(
    gpa: Allocator,
    io: Io,
    path: ?[]const u8,
    name: []const u8,
    class: []const u8,
) ![]const u8 {
    const given: []const u8 = path orelse return error.MadeFileNotGiven;
    const file: []u8 = try Io.Dir.cwd().readFileAlloc(io, given, gpa, .unlimited);
    const function: []const u8 = functionNamed(file, name) orelse return error.MadeFunctionNotFound;
    var made: Writer.Allocating = .init(gpa);
    const w: *Writer = &made.writer;
    try w.print("<pre><code class=\"{s}\">", .{class});
    try escapeInto(w, function);
    try w.writeAll("</code></pre>");
    return made.written();
}

/// `src` with the markers a page may hold beside the stylesheet's replaced: its contents, and what the build made of a
/// function.
fn withMadeParts(gpa: Allocator, io: Io, src: []const u8, args: Args) ![]const u8 {
    var page: []const u8 = src;
    if (indexOf(u8, page, contents_marker) != null) {
        page = try replaceOwned(u8, gpa, page, contents_marker, try contentsOf(gpa, src));
    }
    if (indexOf(u8, page, made_wgsl_marker) != null) {
        const block: []const u8 = try madeBlock(gpa, io, args.@"--made-wgsl", args.@"--made-function", "wgsl");
        page = try replaceOwned(u8, gpa, page, made_wgsl_marker, block);
    }
    if (indexOf(u8, page, made_js_marker) != null) {
        const block: []const u8 = try madeBlock(gpa, io, args.@"--made-js", args.@"--made-function", "language-js");
        page = try replaceOwned(u8, gpa, page, made_js_marker, block);
    }
    return page;
}

/// `page` with the picture `source` inside it: every `src="<source>"` becomes a data URI of the file's `bytes`.
fn withPicture(
    gpa: Allocator,
    page: []const u8,
    source: []const u8,
    bytes: []const u8,
) ![]const u8 {
    const media_type: []const u8 = if (endsWith(u8, source, ".jpg"))
        "image/jpeg"
    else if (endsWith(u8, source, ".png"))
        "image/png"
    else
        return error.PictureOfUnknownType;
    const from: []const u8 = try allocPrint(gpa, "src=\"{s}\"", .{source});
    if (indexOf(u8, page, from) == null) {
        return error.PictureNotShown;
    }
    const encoder: Base64Encoder = std.base64.standard.Encoder;
    const text: []const u8 = encoder.encode(try gpa.alloc(u8, encoder.calcSize(bytes.len)), bytes);
    const to: []const u8 = try allocPrint(gpa, "src=\"data:{s};base64,{s}\"", .{ media_type, text });
    return replaceOwned(u8, gpa, page, from, to);
}

/// The first picture that `page` still shows from `folder`; null when all of them are in the page.
fn missingPicture(gpa: Allocator, page: []const u8, folder: []const u8) !?[]const u8 {
    const opening: []const u8 = try allocPrint(gpa, "src=\"{s}/", .{folder});
    const at: usize = indexOf(u8, page, opening) orelse return null;
    const source_start: usize = at + "src=\"".len;
    const source_end: usize = indexOfScalarPos(u8, page, source_start, '"') orelse page.len;
    return page[source_start..source_end];
}

/// `page` with the pictures at `paths` inside it, which it shows as `<folder>/<name>`. One that the page does not show,
/// and one that it shows and that is not among them, stop the build: the first is dead weight, the second a hole in
/// the page.
fn withPictures(
    gpa: Allocator,
    io: Io,
    page: []const u8,
    folder: []const u8,
    paths: []const []const u8,
) ![]const u8 {
    var filled: []const u8 = page;
    for (paths) |path| {
        const source: []const u8 = try allocPrint(gpa, "{s}/{s}", .{ folder, basename(path) });
        const bytes: []const u8 = try Io.Dir.cwd().readFileAlloc(io, path, gpa, .unlimited);
        filled = withPicture(gpa, filled, source, bytes) catch |err| {
            std.debug.print("docfmt: the picture {s}: {t}\n", .{ source, err });
            return err;
        };
    }
    if (try missingPicture(gpa, filled, folder)) |source| {
        std.debug.print("docfmt: the page shows a picture that is not there: {s}\n", .{source});
        return error.PictureNotGiven;
    }
    return filled;
}

fn transform(gpa: Allocator, w: *Writer, src: []const u8) !void {
    const code_open: []const u8 = "<code class=\"";
    var i: usize = 0;
    while (i < src.len) {
        // Whichever comes first: the style marker or the next classed code block.
        const marker_at: ?usize = indexOfPos(u8, src, i, style_marker);
        const code_at: ?usize = indexOfPos(u8, src, i, code_open);

        const next: usize = @min(
            marker_at orelse src.len,
            code_at orelse src.len,
        );
        if (next == src.len) {
            break;
        }
        try w.writeAll(src[i..next]);

        if (marker_at != null and next == marker_at.?) {
            try w.writeAll(style);
            i = next + style_marker.len;
            continue;
        }

        // A classed <code>. Read the class value, then decide.
        const class_start: usize = next + code_open.len;
        const class_end: usize = indexOfScalarPos(u8, src, class_start, '"') orelse {
            try w.writeAll(src[next..]);
            return;
        };
        const gt_at: usize = indexOfScalarPos(u8, src, class_end, '>') orelse {
            try w.writeAll(src[next..]);
            return;
        };
        const class: []const u8 = src[class_start..class_end];
        const body_start: usize = gt_at + 1;
        const lang: ?Lang = langOf(class);
        if (lang == null) {
            // Not a language we highlight - emit the opener and carry on from
            // just past it, so a nested classed block is still found.
            try w.writeAll(src[next..body_start]);
            i = body_start;
            continue;
        }
        const close_at: usize = indexOfPos(u8, src, body_start, "</code>") orelse {
            try w.writeAll(src[next..]);
            return;
        };
        try w.writeAll(src[next..body_start]);
        try highlightBlock(gpa, w, src[body_start..close_at], lang.?);
        i = close_at;
    }
    try w.writeAll(src[i..]);
}

pub fn main(init: std.process.Init) !void {
    const args: Args = cli.args(&init, Args, docfmt_cli);
    var arena: ArenaAllocator = .init(init.gpa);
    defer arena.deinit();
    const gpa: Allocator = arena.allocator();
    const io: Io = init.io;

    const src: []u8 = try readAllStdin(gpa, io);

    var aw: Writer.Allocating = .init(gpa);
    const w: *Writer = &aw.writer;

    try transform(gpa, w, try withMadeParts(gpa, io, src, args));

    // The pictures last, so that nothing above has to look for its markers in them.
    const page: []const u8 = if (args.@"--picture-folder") |folder|
        try withPictures(gpa, io, aw.written(), folder, args.@"--picture")
    else
        aw.written();
    try File.stdout().writeStreamingAll(io, page);
}

// ---------------------------------------------------------------- Zig

// ---------------------------------------------------------------- WGSL

// ---------------------------------------------------------------- shared

const expect = std.testing.expect;
const expectError = std.testing.expectError;
const expectEqualStrings = std.testing.expectEqualStrings;
const testing_allocator = std.testing.allocator;

test "docfmt: the stylesheet's CSS escapes are single backslashes - a multiline literal takes them as written" {
    // CSS decodes `\25b8` into a character (a small right triangle); `\\25b8` is an ESCAPED backslash followed by
    // the digits, which the browser prints as text - it did, in the title of every source fold on every page. Inside a
    // Zig multiline string literal nothing is escaped, so the stylesheet holds its CSS exactly as the browser reads
    // it: one backslash per CSS escape, and no doubled one anywhere.
    try expect(indexOf(u8, style, "\\\\") == null);
    try expect(indexOf(u8, style, "content:\"\\25b8\\00a0\"") != null);
}

test "docfmt: a page's contents are its h2 and h3 headings that have an id, in order" {
    var arena: ArenaAllocator = .init(testing_allocator);
    defer arena.deinit();
    const page: []const u8 =
        "<h1 id=\"top\">zimr</h1><h2 id=\"one\">One</h2><p>..</p><h3 id=\"two\">Two <code>b</code></h3>" ++
        "<h3>no id</h3><h2 id=\"three\">Three</h2>";
    const expected: []const u8 =
        "<nav class=\"side\" aria-label=\"contents\">\n" ++
        "<a class=\"of-h2\" href=\"#one\">One</a>\n" ++
        "<a class=\"of-h3\" href=\"#two\">Two <code>b</code></a>\n" ++
        "<a class=\"of-h2\" href=\"#three\">Three</a>\n" ++
        "</nav>";
    try expectEqualStrings(expected, try contentsOf(arena.allocator(), page));
}

test "docfmt: a made function is found by a part of its name, whole, in WGSL and in JavaScript" {
    const wgsl: []const u8 =
        "fn mandel(p: S) {\n  escape_escape(1);\n}\n\n" ++
        "fn escape_escape(a: f32) -> u32 {\n  loop {\n  }\n}\n";
    const wgsl_function: []const u8 = functionNamed(wgsl, "escape") orelse return error.TestExpectedFunction;
    try expectEqualStrings("fn escape_escape(a: f32) -> u32 {\n  loop {\n  }\n}", wgsl_function);
    const js: []const u8 = "let x = 1;\nfunction shown_escape__12(a0) {\n  return 1;\n}\n";
    const js_function: []const u8 = functionNamed(js, "escape__") orelse return error.TestExpectedFunction;
    try expectEqualStrings("function shown_escape__12(a0) {\n  return 1;\n}", js_function);
    try expect(functionNamed(js, "mandel") == null);
}

test "docfmt: a picture goes into the page wherever it is shown, and one that is not shown is an error" {
    var arena: ArenaAllocator = .init(testing_allocator);
    defer arena.deinit();
    const gpa: Allocator = arena.allocator();
    const page: []const u8 =
        "<img src=\"room/red.jpg\" alt=\"red\"><img src=\"room/dot.png\"><img src=\"room/red.jpg\">";
    // In base64 three bytes make four letters, and two bytes make three and a `=`.
    const with_red: []const u8 = try withPicture(gpa, page, "room/red.jpg", "Man");
    const still_missing: ?[]const u8 = try missingPicture(gpa, with_red, "room");
    try expectEqualStrings("room/dot.png", still_missing orelse return error.TestExpectedPicture);
    const with_both: []const u8 = try withPicture(gpa, with_red, "room/dot.png", "Ma");
    try expectEqualStrings(
        "<img src=\"data:image/jpeg;base64,TWFu\" alt=\"red\"><img src=\"data:image/png;base64,TWE=\">" ++
            "<img src=\"data:image/jpeg;base64,TWFu\">",
        with_both,
    );
    try expect(try missingPicture(gpa, with_both, "room") == null);
    try expectError(error.PictureNotShown, withPicture(gpa, page, "room/blue.jpg", "Man"));
    try expectError(error.PictureOfUnknownType, withPicture(gpa, page, "room/red.gif", "Man"));
}
