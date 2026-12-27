//! doc_gate - the build's check that every published page follows the shared documentation style.
//!
//! Takes the pages as arguments - build.zig passes the list it installs, each as `<published name>=<path>`, so the
//! two cannot disagree - and fails the build unless every page has these properties:
//!
//!   1. Exactly one `<!--docfmt:style-->` marker: with none the page gets no stylesheet, with two it gets it twice.
//!   2. No `<style>` block: the shared stylesheet is the only one.
//!   3. No `<script>`: highlighting happens at build time. The one exception, named below (`script_ok`), is
//!      application code, not presentation.
//!   4. No webfont fetched: a documentation page needs nothing from the network.
//!   5. No id used twice in a page: an anchor two headings share sends every link to the first.
//!   6. The landing page reaches every page: readme.html links every other published page, and no `.html` page that
//!      is not published - so a new page cannot go unlisted, and a moved one cannot leave a dead link behind.
//!   7. Every `<pre>` closes before the next one opens: a block left open makes the rest of the page one
//!      preformatted block - its prose unwrapped, its headings and figures inside it.
//!   8. No page holds more `<figure ... data-demo=...>` boxes than `demo_loader.most_demos`: past that ceiling
//!      `demo_loader.js` refuses to start any demo on the page.
//!
//! One more property - every code block carries a language class - is not checked, because it cannot be decided
//! mechanically: shell transcripts, MJCF and ASCII diagrams also live in bare `<pre><code>` blocks, and a diagram
//! classed `zig` would come out speckled. Classing those is a judgement.
//!
//! Usage: `doc_gate <name>=<page.html> [<name>=<page.html> ...]` (a bare path is named by its last component)

const std = @import("std");
const Io = std.Io;
const ArenaAllocator = std.heap.ArenaAllocator;
const testing_allocator = std.testing.allocator;
const indexOfScalarPos = std.mem.indexOfScalarPos;
const cli = @import("cli");
const demo_loader = @import("demo_loader");
const Allocator = std.mem.Allocator;
const Writer = Io.Writer;
const File = Io.File;
const indexOf = std.mem.indexOf;
const endsWith = std.mem.endsWith;
const indexOfPos = std.mem.indexOfPos;
const indexOfScalar = std.mem.indexOfScalar;
const startsWith = std.mem.startsWith;
const eql = std.mem.eql;
const bufPrint = std.fmt.bufPrint;
const ArrayList = std.ArrayList;
const basename = std.fs.path.basename;

const marker: []const u8 = "<!--docfmt:style-->";

/// index.html's <script> is the gallery's manifest-driven filter and search -
/// application code that happens to live in a page this gate covers.  Named
/// here so the exception is visible rather than implied.  readme.html's is
/// its demo loader, Zig made JavaScript by c2js (src/web/demo_loader.zig),
/// loaded from beside the page. The particle life and GPU compute tutorials
/// open with a live demo, by the same loader. presentation.html is the live
/// slide deck, whose script steps slides and mounts one demo iframe at a time.
const script_ok = [_][]const u8{
    "index.html",
    "readme.html",
    "presentation.html",
    "particle-life-tutorial.html",
    "gpu-compute-tutorial.html",
};

fn scriptAllowed(path: []const u8) bool {
    for (script_ok) |name| {
        if (endsWith(u8, path, name)) {
            return true;
        }
    }
    return false;
}

fn countOf(hay: []const u8, needle: []const u8) usize {
    var n: usize = 0;
    var i: usize = 0;
    while (indexOf(u8, hay[i..], needle)) |at| {
        n += 1;
        i += at + needle.len;
    }
    return n;
}

/// A page as the build passes it.
const Page = struct {
    /// The name it is published under: its file name in the installed site, what links name.
    name: []const u8,
    /// Its source file.
    path: []const u8,
};

/// A page argument, `<published name>=<path>`; a bare path is named by its last component.
fn pageOf(arg: []const u8) Page {
    if (indexOfScalar(u8, arg, '=')) |at| {
        return .{ .name = arg[0..at], .path = arg[at + 1 ..] };
    }
    return .{ .name = basename(arg), .path = arg };
}

/// The pages every other is reached from: the landing page. A second one, while it is built beside the first, goes in
/// this list too, as readme.html's second version did (src/notes/readmev2_plan.md, D8): neither has to link the other.
const landing_pages = [_][]const u8{"readme.html"};

/// Whether the page published as `name` is a landing page.
fn isLandingPage(name: []const u8) bool {
    for (landing_pages) |landing_name| {
        if (eql(u8, landing_name, name)) {
            return true;
        }
    }
    return false;
}

/// Whether `landing` links the page published as `name`: an `href` to it, alone or with an anchor.
fn linksPage(landing: []const u8, name: []const u8) bool {
    var buffer: [256]u8 = undefined;
    const plain: []const u8 = bufPrint(&buffer, "href=\"{s}\"", .{name}) catch return false;
    if (indexOf(u8, landing, plain) != null) {
        return true;
    }
    const anchored: []const u8 = bufPrint(&buffer, "href=\"{s}#", .{name}) catch return false;
    return indexOf(u8, landing, anchored) != null;
}

/// The published pages `landing` has no link to, in order - the landing pages aside: neither has to link the other.
fn unreachedPages(
    gpa: Allocator,
    landing: []const u8,
    published: []const Page,
) ![]const []const u8 {
    var unreached: ArrayList([]const u8) = .empty;
    for (published) |page| {
        if (isLandingPage(page.name)) {
            continue;
        }
        if (!linksPage(landing, page.name)) {
            try unreached.append(gpa, page.name);
        }
    }
    return unreached.items;
}

/// The relative links from `landing` to `.html` pages that are not published, in order.
fn unpublishedLinks(
    gpa: Allocator,
    landing: []const u8,
    published: []const Page,
) ![]const []const u8 {
    var found: ArrayList([]const u8) = .empty;
    const needle: []const u8 = "href=\"";
    var at: usize = 0;
    while (indexOfPos(u8, landing, at, needle)) |start_of_attribute| {
        const start: usize = start_of_attribute + needle.len;
        const end: usize = indexOfScalarPos(u8, landing, start, '"') orelse break;
        at = end;
        const target: []const u8 = landing[start..end];
        const page_part: []const u8 = target[0 .. indexOfScalar(u8, target, '#') orelse target.len];
        const is_relative_page: bool = endsWith(u8, page_part, ".html") and indexOf(u8, page_part, "://") == null;
        if (!is_relative_page) {
            continue;
        }
        const is_published: bool = for (published) |page| {
            if (eql(u8, page.name, page_part)) {
                break true;
            }
        } else false;
        if (!is_published) {
            try found.append(gpa, page_part);
        }
    }
    return found.items;
}

/// The command line (std's cli, `src/command_line.zig`).
const GateArgs = struct {
    pages: []const []const u8 = &.{},
};

const gate_cli: cli.Config(GateArgs) = .{
    .prog = "doc_gate",
    .description = "Checks the published doc pages: one stylesheet, no script, no network, no id twice, " ++
        "every page reached.",
    .args = .{ .pages = .{ .description = "the styled pages to check, each as <published name>=<path>" } },
};

/// The first `id` attribute value a page uses twice, or null. Only attributes INSIDE a tag count (the nearest `<`
/// before the match comes after the nearest `>`), so a code sample that merely contains the text `id="` cannot
/// trip it.
fn firstDuplicateId(gpa: Allocator, src: []const u8) !?[]const u8 {
    const IdSet = std.StringHashMapUnmanaged(void);
    var seen: IdSet = .empty;
    defer seen.deinit(gpa);
    const needle: []const u8 = " id=\"";
    var at: usize = 0;
    while (indexOfPos(u8, src, at, needle)) |found| {
        at = found + needle.len;
        const last_open: ?usize = std.mem.lastIndexOfScalar(u8, src[0..found], '<');
        const last_close: ?usize = std.mem.lastIndexOfScalar(u8, src[0..found], '>');
        const inside_tag: bool = if (last_open) |open| (last_close == null or open > last_close.?) else false;
        if (!inside_tag) {
            continue;
        }
        const end: usize = indexOfScalarPos(u8, src, at, '"') orelse break;
        const id: []const u8 = src[at..end];
        const entry: IdSet.GetOrPutResult = try seen.getOrPut(gpa, id);
        if (entry.found_existing) {
            return id;
        }
    }
    return null;
}

/// The 1-based line of byte `at` in `src`.
fn lineOf(src: []const u8, at: usize) usize {
    return countOf(src[0..at], "\n") + 1;
}

/// The line of THE FIRST `<pre>` THAT DOES NOT CLOSE before the next one opens, or before the page ends - null when
/// every block closes. Only tags count: a `<pre>` written inside a code block is escaped (`&lt;pre&gt;`).
fn firstUnclosedPre(src: []const u8) ?usize {
    var open_at: ?usize = null;
    var at: usize = 0;
    while (indexOfScalarPos(u8, src, at, '<')) |tag_at| {
        at = tag_at + 1;
        const rest: []const u8 = src[tag_at..];
        if (startsWith(u8, rest, "</pre>")) {
            open_at = null;
            continue;
        }
        const opens_pre: bool = startsWith(u8, rest, "<pre>") or startsWith(u8, rest, "<pre ");
        if (!opens_pre) {
            continue;
        }
        if (open_at) |still_open| {
            return lineOf(src, still_open);
        }
        open_at = tag_at;
    }
    const left_open: usize = open_at orelse return null;
    return lineOf(src, left_open);
}

/// How many `<figure ... data-demo=...>` boxes `src` holds. Only `<figure` tags carrying a `data-demo=`
/// attribute count, so plain `<figure>` diagrams and code samples mentioning `data-demo` do not trip it.
fn countDemoBoxes(src: []const u8) usize {
    var total: usize = 0;
    var at: usize = 0;
    while (indexOfPos(u8, src, at, "<figure")) |tag_start| {
        at = tag_start + "<figure".len;
        if (at >= src.len or (src[at] != ' ' and src[at] != '\t' and src[at] != '\n' and src[at] != '>')) {
            continue;
        }
        const tag_end: usize = indexOfScalarPos(u8, src, at, '>') orelse break;
        const attrs: []const u8 = src[at..tag_end];
        if (indexOf(u8, attrs, "data-demo=") != null) {
            total += 1;
        }
        at = tag_end + 1;
    }
    return total;
}

pub fn main(init: std.process.Init) !void {
    var arena: ArenaAllocator = .init(init.gpa);
    defer arena.deinit();
    const gpa: Allocator = arena.allocator();
    const io: Io = init.io;
    const cwd: Io.Dir = .cwd();

    const args: GateArgs = cli.args(&init, GateArgs, gate_cli);

    var aw: Writer.Allocating = .init(gpa);
    const w: *Writer = &aw.writer;

    var failures: usize = 0;
    var checked: usize = 0;
    var pages: ArrayList(Page) = .empty;
    var landing_sources: [landing_pages.len]?[]const u8 = @splat(null);

    for (args.pages) |arg| {
        const page: Page = pageOf(arg);
        try pages.append(gpa, page);
        const path: []const u8 = page.path;
        const src: []const u8 = cwd.readFileAlloc(io, path, gpa, .unlimited) catch {
            try w.print("doc-gate: cannot read {s}\n", .{path});
            failures += 1;
            continue;
        };
        checked += 1;
        for (landing_pages, &landing_sources) |landing_name, *landing_source| {
            if (eql(u8, page.name, landing_name)) {
                landing_source.* = src;
            }
        }

        const markers: usize = countOf(src, marker);
        if (markers != 1) {
            try w.print(
                "doc-gate: {s}: {d} `{s}` markers, want exactly 1\n",
                .{ path, markers, marker },
            );
            failures += 1;
        }
        if (indexOf(u8, src, "<style") != null) {
            try w.print(
                "doc-gate: {s}: has its own <style> block — the shared sheet in tools/docfmt.zig is the only one\n",
                .{path},
            );
            failures += 1;
        }
        if (indexOf(u8, src, "<script") != null and !scriptAllowed(path)) {
            try w.print(
                "doc-gate: {s}: has a <script> — highlighting is done at build time by docfmt\n",
                .{path},
            );
            failures += 1;
        }
        if (try firstDuplicateId(gpa, src)) |id| {
            try w.print(
                "doc-gate: {s}: id=\"{s}\" is used more than once - every link to it lands on the first\n",
                .{ path, id },
            );
            failures += 1;
        }
        if (firstUnclosedPre(src)) |line| {
            try w.print(
                "doc-gate: {s}:{d}: a <pre> that does not close before the next one opens - " ++
                    "the rest of the page is inside it\n",
                .{ path, line },
            );
            failures += 1;
        }
        const demo_boxes: usize = countDemoBoxes(src);
        if (demo_boxes > demo_loader.most_demos) {
            try w.print(
                "doc-gate: {s}: {d} `figure[data-demo]` boxes, demo_loader.most_demos is {d} - " ++
                    "raise `most_demos` in src/web/demo_loader.zig\n",
                .{ path, demo_boxes, demo_loader.most_demos },
            );
            failures += 1;
        }
        if (indexOf(u8, src, "fonts.googleapis") != null or
            indexOf(u8, src, "fonts.gstatic") != null)
        {
            try w.print(
                "doc-gate: {s}: fetches a webfont — the shared sheet uses the system mono stack\n",
                .{path},
            );
            failures += 1;
        }
    }

    // 6. Each landing page reaches every page, and no page that is not published.
    for (landing_pages, landing_sources) |landing_name, landing_source| {
        const landing: []const u8 = landing_source orelse continue;
        for (try unreachedPages(gpa, landing, pages.items)) |page_name| {
            try w.print("doc-gate: {s} has no link to {s} - a published page no reader can reach\n", .{
                landing_name,
                page_name,
            });
            failures += 1;
        }
        for (try unpublishedLinks(gpa, landing, pages.items)) |target| {
            try w.print("doc-gate: {s} links {s}, which is not a published page\n", .{ landing_name, target });
            failures += 1;
        }
    }

    if (failures == 0) {
        const summary: []const u8 = "one stylesheet, no script, no network, no id twice, every page reached, " ++
            "every <pre> closed, demo counts within demo_loader.most_demos";
        try w.print("doc-gate: {d} pages, {s}.\n", .{ checked, summary });
        try File.stdout().writeStreamingAll(io, aw.written());
        return;
    }
    try w.print("doc-gate: {d} violation(s) across {d} pages.\n", .{ failures, checked });
    try File.stderr().writeStreamingAll(io, aw.written());
    std.process.exit(1);
}

const expect = std.testing.expect;
const expectEqualStrings = std.testing.expectEqualStrings;

test "doc_gate: the landing page's links - every page reached, none dangling" {
    const gpa: Allocator = testing_allocator;
    const landing: []const u8 = "<a href=\"a.html\">a</a> <a href=\"b.html#part\">b</a>" ++
        " <a href=\"notes/c.html\">c</a> <a href=\"https://example.com/d.html\">d</a>";
    try expect(linksPage(landing, "a.html"));
    try expect(linksPage(landing, "b.html"));
    try expect(!linksPage(landing, "e.html"));
    const published = [_]Page{ pageOf("a.html=src/a.html"), pageOf("b.html=src/b.html") };
    var arena: ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const dangling: []const []const u8 = try unpublishedLinks(arena.allocator(), landing, &published);
    try expect(dangling.len == 1);
    try expectEqualStrings("notes/c.html", dangling[0]);
}

test "doc_gate: a landing page need not link itself, but must link every other page" {
    const gpa: Allocator = testing_allocator;
    var arena: ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const published = [_]Page{
        pageOf("readme.html=src/web/readme.html"),
        pageOf("a.html=src/a.html"),
        pageOf("b.html=src/b.html"),
    };
    const landing: []const u8 = "<a href=\"a.html\">a</a>";
    const unreached: []const []const u8 = try unreachedPages(arena.allocator(), landing, &published);
    try expect(unreached.len == 1);
    try expectEqualStrings("b.html", unreached[0]);
}

test "doc_gate: a page argument carries its published name" {
    const named: Page = pageOf("shader-authoring-tutorial.html=src/notes/tutorials/shader_authoring_tutorial.html");
    try expectEqualStrings("shader-authoring-tutorial.html", named.name);
    try expectEqualStrings("src/notes/tutorials/shader_authoring_tutorial.html", named.path);
    try expectEqualStrings("robots.html", pageOf("src/notes/tutorials/robots.html").name);
}

test "doc_gate: a duplicate id is found; ids in text, or once each, are not" {
    const gpa: Allocator = testing_allocator;
    try expectEqualStrings("a", (try firstDuplicateId(gpa, "<h3 id=\"a\">x</h3><h3 id=\"a\">y</h3>")).?);
    try expect((try firstDuplicateId(gpa, "<h3 id=\"a\">x</h3><h3 id=\"b\">y</h3>")) == null);
    // In a code sample the text is not an attribute.
    try expect((try firstDuplicateId(gpa, "<h3 id=\"a\">x</h3><pre>f( id=\"a\")</pre>")) == null);
}

test "doc_gate: a <pre> left open is found at its line; closed ones, and one written in code, are not" {
    try expect(firstUnclosedPre("<pre>a</pre>\n<pre class=\"sketch\"><code>b</code></pre>") == null);
    try expect(firstUnclosedPre("<p>&lt;pre&gt; in prose</p><pre>a</pre>") == null);
    try expect(firstUnclosedPre("<pre>a\n<pre>b</pre>").? == 1);
    try expect(firstUnclosedPre("x\n<pre><code>left open").? == 2);
    try expect(firstUnclosedPre("<prefix>not a block</prefix>") == null);
}

test "doc_gate: only <figure ... data-demo=> boxes count toward demo_loader.most_demos" {
    const sample: []const u8 =
        \\<figure class="demo-embed" data-demo="a/"><iframe></iframe></figure>
        \\<figure class="demo-embed"><svg></svg></figure>
        \\<pre><code>call1(box, "getAttribute", string("data-demo"));</code></pre>
        \\<figure data-demo="b/"><iframe></iframe></figure>
    ;
    try expect(countDemoBoxes(sample) == 2);
    try expect(demo_loader.most_demos >= 128);
}
