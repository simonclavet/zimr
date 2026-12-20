#!/bin/sh
# tools/get_zig.sh - FETCH THE ZIG COMPILER zimr PINS, on a Linux or macOS machine (a cloud session's box):
#
#     sh tools/get_zig.sh
#
# The version is build.zig.zon's `minimum_zig_version`, the one pin both machines follow; the tarball's sha256 is
# tools/zig_toolchain.txt's, written by tools/zig_bump.ps1 when Simon moves zimr to another Zig on Windows. The
# tarball comes from the community mirrors in a random order, as ziglang.org asks of automation
# (https://ziglang.org/download/community-mirrors/), then from ziglang.org itself - and is kept only if its sha256 is
# the pinned one, so a mirror cannot hand over anything else. It unpacks into tools/, where .zenv.sh finds it.
# Nothing to do when that version is already there.
#
# ZIG_TOOLS_DIR puts the toolchain elsewhere; ZIG_GET_OS and ZIG_GET_ARCH fetch another machine's (linux or macos,
# x86_64 or aarch64). POSIX sh: dash runs it.

set -eu

zimr_root=$(cd "$(dirname "$0")/.." && pwd)
pinned_version=$(sed -n 's/.*\.minimum_zig_version *= *"\([^"]*\)".*/\1/p' "$zimr_root/build.zig.zon")
if [ -z "$pinned_version" ]; then
    echo "get_zig.sh: build.zig.zon names no minimum_zig_version"
    exit 1
fi

machine_arch=${ZIG_GET_ARCH:-$(uname -m)}
case "$machine_arch" in
    x86_64 | amd64) zig_arch=x86_64 ;;
    aarch64 | arm64) zig_arch=aarch64 ;;
    *)
        echo "get_zig.sh: no Zig tarball for the architecture $machine_arch"
        exit 1
        ;;
esac
machine_os=${ZIG_GET_OS:-$(uname -s)}
case "$machine_os" in
    Linux | linux) zig_os=linux ;;
    Darwin | macos) zig_os=macos ;;
    *)
        echo "get_zig.sh: for Linux and macOS - on Windows, Zig is fetched by tools/zig_bump.ps1"
        exit 1
        ;;
esac

toolchain_name="zig-$zig_arch-$zig_os-$pinned_version"
tarball_name="$toolchain_name.tar.xz"
tools_dir=${ZIG_TOOLS_DIR:-$zimr_root/tools}
if [ -x "$tools_dir/$toolchain_name/zig" ]; then
    echo "get_zig.sh: $toolchain_name is already in $tools_dir"
    exit 0
fi

# The pinned sha256: the line naming this tarball (the file may have Windows line ends).
pinned_sha256=$(tr -d '\r' < "$zimr_root/tools/zig_toolchain.txt" | awk -v name="$tarball_name" '$1 == name { print $2 }')
if [ -z "$pinned_sha256" ]; then
    echo "get_zig.sh: tools/zig_toolchain.txt has no sha256 for $tarball_name"
    echo "    it is written by tools/zig_bump.ps1, on Windows, when zimr moves to another Zig"
    exit 1
fi

sha256Of() {
    if command -v sha256sum > /dev/null; then
        sha256sum "$1" | cut -d ' ' -f 1
    else
        shasum -a 256 "$1" | cut -d ' ' -f 1
    fi
}

download_dir=$(mktemp -d)
trap 'rm -rf "$download_dir"' EXIT
downloaded_tarball="$download_dir/$tarball_name"

# ziglang.org keeps a dev build under builds/, a release under download/<version>/ - the last place tried.
case "$pinned_version" in
    *-dev.*) official_place="https://ziglang.org/builds" ;;
    *) official_place="https://ziglang.org/download/$pinned_version" ;;
esac
mirror_list=$(curl -fsSL --max-time 20 https://ziglang.org/download/community-mirrors.txt 2> /dev/null || true)
shuffled_mirrors=$(printf '%s\n' "$mirror_list" | awk 'BEGIN { srand() } NF { print rand() "\t" $0 }' | sort -n |
    cut -f 2-)

has_tarball=false
for place in $shuffled_mirrors $official_place; do
    echo "get_zig.sh: $tarball_name from $place"
    if ! curl -fsSL --connect-timeout 10 --max-time 600 -o "$downloaded_tarball" \
        "$place/$tarball_name?source=zimr-get-zig"; then
        echo "    not there - the next"
        continue
    fi
    downloaded_sha256=$(sha256Of "$downloaded_tarball")
    if [ "$downloaded_sha256" != "$pinned_sha256" ]; then
        echo "    its sha256 is not the pinned one - refused"
        continue
    fi
    has_tarball=true
    break
done
if [ "$has_tarball" != true ]; then
    echo "get_zig.sh: no place served $tarball_name with the pinned sha256"
    echo "    is ziglang.org, or a mirror, on this machine's allowed network?"
    exit 1
fi

mkdir -p "$tools_dir"
tar -xJf "$downloaded_tarball" -C "$tools_dir"
unpacked_zig="$tools_dir/$toolchain_name/zig"
if unpacked_version=$("$unpacked_zig" version 2> /dev/null); then
    echo "get_zig.sh: zig $unpacked_version in $tools_dir/$toolchain_name"
else
    echo "get_zig.sh: $toolchain_name unpacked in $tools_dir (another machine's: it does not run here)"
fi
