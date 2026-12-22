"""Turns zimr's six file-structs into files that hold a struct. Usage: unfile_struct.py <tree> rename|wrap
The plan that uses it: src/notes/file_struct_plan.md. Then `zig fmt` the six files and run `zbuild lint-fix`.
Two passes, one commit each, so that git follows every file: `rename` moves the files and changes only names of files;
`wrap` puts each type in its `pub const X = struct { ... };`. Every edit is anchored and counted: a miss stops the run."""
import re, subprocess, sys
from pathlib import Path

STEM = {"BindGroupCache": "bind_group_cache", "Canvas": "canvas", "FramePacer": "frame_pacer",
        "Sprite": "sprite", "SwAdapter": "sw_adapter", "WgpuGl": "wgpu_gl"}
NAMES = "|".join(STEM)
DOC = {
    "BindGroupCache": "/// The bind groups built so far, each found again by its `Key`.",
    "Canvas": "/// The drawing surface: draw on it in logical pixels, then `savePng` or `writePngToMemory`.",
    "FramePacer": "/// The beat an app's frames are drawn on: when the next one is due.",
    "Sprite": "/// An image that owns its pixels, under an id every backend keys its own copy by.",
    "SwAdapter": "/// The software rasterizer as a `gl`: every call goes on to the `raster.Context` it holds.",
    "WgpuGl": "/// The WebGPU `gl`: immediate-mode calls gathered into `Renderer2D`'s batch.",
}
# Where the type ends: the first line that is no longer part of it (None: the end of the file).
END = {"BindGroupCache": "// " + "=" * 76 + "\n// Tests\n", "Canvas": "// ---- clip helpers ---", "FramePacer": 'test "',
       "Sprite": None, "SwAdapter": None, "WgpuGl": "// ---- internals ---"}
# Banners with nothing under them once the type is closed.
DROP = {"Canvas": r"// ---- clip helpers -+\n\n", "WgpuGl": r"// ---- internals -+\n\n"}
# Names the tests, which stay at file scope, now reach through the type.
IN_TESTS = {"BindGroupCache": [r"(?<=: )Key\b"], "Canvas": [r"(?<=: )Options\b", r"\bclipRect(?=\()"],
            "FramePacer": [r"\bearly_allowance_ms\b"]}

# Lines the four new columns, or the type's name, push past 120.
REFLOW = {
    "FramePacer": [
        ("/// How early a display frame may come and still be taken for the beat: 2 ms. Display frames come with some jitter, and\n"
         "/// one a hair before the beat would otherwise wait a whole display frame more.\n",
         "/// How early a display frame may come and still be taken for the beat: 2 ms. Display frames come with some\n"
         "/// jitter, and one a hair before the beat would otherwise wait a whole display frame more.\n"),
        ("/// How long from `now_ms` until a frame would be taken for the beat, in milliseconds: zero or less when one would be\n"
         "/// taken now.\n",
         "/// How long from `now_ms` until a frame would be taken for the beat, in milliseconds: zero or less when one\n"
         "/// would be taken now.\n")],
    "Canvas": [
        (".h = 100 }, .{ .x = 50, .y = 50, .w = 100, .h = 100 });", ".h = 100 }, .{ .x = 50, .y = 50, .w = 100, .h = 100 },);"),
        (".h = 10 }, .{ .x = 50, .y = 50, .w = 10, .h = 10 });", ".h = 10 }, .{ .x = 50, .y = 50, .w = 10, .h = 10 },);")],
}

def once(pattern, new, text, what, count=1, flags=re.M):
    text, n = re.subn(pattern, new, text, flags=flags)
    if n != count: sys.exit(f"{what}: {n} matches, {count} wanted")
    return text

def write(path, text): path.write_bytes(text.encode("utf-8"))
def read(path): return path.read_bytes().decode("utf-8")

def rename(tree):
    for name, stem in STEM.items():
        subprocess.run(["git", "-C", str(tree), "mv", f"src/{name}.zig", f"src/{stem}.zig"], check=True)
    for path in [*tree.glob("src/**/*.zig"), *tree.glob("tools/*.zig")]:
        old = read(path)
        new = re.sub(rf"(?<![A-Za-z_])({NAMES})\.zig\b", lambda m: STEM[m[1]] + ".zig", old)
        if path.name == "file_descriptions.zig":
            new = re.sub(rf'(?<=\.name = ")({NAMES})(?=")', lambda m: STEM[m[1]], new)
        if new != old: write(path, new); print("rename:", path.relative_to(tree).as_posix())

def wrap(tree):
    for name, stem in STEM.items():
        path = tree / f"src/{stem}.zig"
        text = read(path)
        text = once(rf"^(/// The file \*is\* .*\n)?const {name} = @This\(\);\n\n?",
                    f"{DOC[name]}\npub const {name} = struct {{\n", text, f"{stem}: the @This() line")
        opened = text.index(f"pub const {name} = struct {{\n")
        end = len(text) if END[name] is None else text.index(END[name], opened)
        head, body, tail = text[:opened], text[opened:end].rstrip("\n"), text[end:]
        head = head.replace(f"//! lint:alias {name}\n", f"//! lint:alias {stem}\n")
        if name in DROP: tail = once(DROP[name], "", tail, f"{stem}: the empty banner")
        for pattern in IN_TESTS.get(name, []): tail = re.sub(pattern, lambda m: f"{name}.{m[0]}", tail)
        for old, new in REFLOW.get(name, []):
            joined = body + "\0" + tail
            if joined.count(old) == 1: joined = joined.replace(old, new)   # a late branch may have reworded it: lint says
            body, tail = joined.split("\0")
        if name == "WgpuGl":
            body = once(r"^// Reached only as `self\.\w+\(\)`; .*\n// .*\n// lint:off unused-global: .*\n", "", body,
                        "wgpu_gl: the unused-global notes", count=3)
        write(path, head + body + "\n};\n" + ("\n" + tail if tail else ""))
        print("wrap:", path.relative_to(tree).as_posix())
    stems = {v: k for k, v in STEM.items()}
    imports = re.compile(rf'@import\("({"|".join(stems)})\.zig"\)(?!\.)')
    for path in tree.glob("src/**/*.zig"):
        old = read(path)
        new = "\n".join(line if line.lstrip().startswith("//") else imports.sub(lambda m: m[0] + "." + stems[m[1]], line)
                        for line in old.split("\n"))
        if new != old: write(path, new); print("import:", path.relative_to(tree).as_posix())

{"rename": rename, "wrap": wrap}[sys.argv[2]](Path(sys.argv[1]))
