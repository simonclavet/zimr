"""Every tracked .zig file whose ROOT holds a container field - by brace depth, not by column or by fmt.
Usage: root_field_scan.py <repository> <revision>...  The plan that uses it: src/notes/file_struct_plan.md."""
import re, subprocess, sys
TOKEN = re.compile(r'//[^\n]*|\\\\[^\n]*|@"(?:\\.|[^"\\\n])*"|"(?:\\.|[^"\\\n])*"|\'(?:\\.|[^\'\\\n])*\'|[A-Za-z_@][A-Za-z0-9_]*|\S')
MODIFIERS = {"pub", "comptime", "export", "extern", "inline", "noinline", "threadlocal"}
def root_fields(src):
    depth, state, fields = 0, "start", []
    for m in TOKEN.finditer(src):
        t = m.group()
        if t.startswith("//") or t.startswith("\\\\"): continue
        if t in ("{", "(", "["): depth += 1; state = state if state == "decl" else "body"; continue
        if t in ("}", ")", "]"):
            depth -= 1
            if depth == 0 and t == "}": state = "maybe_end"   # a fn/test/comptime body closed, or a const's struct
            continue
        if depth: continue
        if t in (";", ","): state = "start"; continue
        if state in ("start", "maybe_end"):
            if t in MODIFIERS: state = "start"; continue
            if t in ("const", "var", "fn", "test"): state = "decl"; continue
            if re.match(r'[A-Za-z_@]', t): state, name = "name", t; continue
            state = "decl"; continue
        if state == "name":
            if t == ":" : fields.append(name)
            state = "decl"
    return fields
if __name__ == "__main__":
    # control: what it must and must not find
    assert root_fields('const a: u8 = 1;\nvar b: [2]u8 = .{ 1, 2 };\nfn f(x: u8) void { const y: u8 = x; _ = y; }\ntest "t: u" { }\npub const S = struct { q: u8 };\n') == []
    assert root_fields('const X = @This();\nfn f(x: u8) X { return .{}; }\nid: u64,\n/// doc: x\nimage: Image = .{},\npub fn g() void {}\nlast: u8') == ["id", "image", "last"]
    assert root_fields('  comptime k: u8 = 3,\n@"odd name": u8,\n') == ["k", '@"odd name"']
    root = sys.argv[1]
    for rev in sys.argv[2:]:
        ls = subprocess.run(["git", "-C", root, "ls-tree", "-r", "--name-only", rev], capture_output=True).stdout.decode().split("\n")
        names = [n for n in ls if n.endswith(".zig")]
        out = subprocess.run(["git", "-C", root, "cat-file", "--batch"], input="".join(f"{rev}:{n}\n" for n in names).encode(), capture_output=True).stdout
        pos, found = 0, {}
        for n in names:
            end = out.index(b"\n", pos); size = int(out[pos:end].split()[2])
            f = root_fields(out[end+1:end+1+size].decode("utf-8", "replace")); pos = end + size + 2
            if f: found[n] = f
        print(rev, "-", len(names), "zig files,", len(found), "with root fields")
        for k, v in found.items(): print("  ", k, len(v), v[:4])
