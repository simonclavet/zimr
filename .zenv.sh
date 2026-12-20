# .zenv.sh - zimr's shell environment. Source it from the repository root, in every new shell:
#
#     . ./.zenv.sh
#
# It puts the Zig toolchain and zimr's own tools on PATH, and checks the two things a fresh Linux sandbox lacks for
# GPU work - a Vulkan driver (lavapipe) and the Vulkan validation layer - naming the command that installs them.
#
# The toolchain is the one build.zig.zon pins (`minimum_zig_version`), in `tools/zig-<arch>-<os>-<version>/`; when it
# is not there, `tools/get_zig.sh` fetches it - from the community mirrors, checked against tools/zig_toolchain.txt's
# sha256 - so a fresh cloud box needs nothing uploaded. No version is named here: it would rot the day the compiler is
# bumped (tools/zig_bump.ps1, on Windows). If the fetch fails, the last toolchain under tools/ in glob order - the
# newest - is taken, with a warning.
#
# POSIX sh: the sandbox's /bin/sh is dash, which sources this too.

zimr_root=$(pwd)

zimr_zig_dir=""
zimr_pinned_version=$(sed -n 's/.*\.minimum_zig_version *= *"\([^"]*\)".*/\1/p' "$zimr_root/build.zig.zon")
for zimr_candidate in "$zimr_root"/tools/zig-*-*-"$zimr_pinned_version"/; do
    if [ -x "${zimr_candidate}zig" ]; then
        zimr_zig_dir=${zimr_candidate%/}
    fi
done
if [ -z "$zimr_zig_dir" ] && [ -n "$zimr_pinned_version" ]; then
    echo ".zenv.sh: Zig $zimr_pinned_version is not under tools/ - fetching it (tools/get_zig.sh)"
    if sh "$zimr_root/tools/get_zig.sh"; then
        for zimr_candidate in "$zimr_root"/tools/zig-*-*-"$zimr_pinned_version"/; do
            if [ -x "${zimr_candidate}zig" ]; then
                zimr_zig_dir=${zimr_candidate%/}
            fi
        done
    fi
fi
if [ -z "$zimr_zig_dir" ]; then
    for zimr_candidate in "$zimr_root"/tools/zig-*-*-*/; do
        if [ -x "${zimr_candidate}zig" ]; then
            zimr_zig_dir=${zimr_candidate%/}
        fi
    done
    if [ -n "$zimr_zig_dir" ]; then
        echo ".zenv.sh: WARNING - not the pinned Zig $zimr_pinned_version: taking ${zimr_zig_dir#"$zimr_root"/}"
    fi
fi

if [ -z "$zimr_zig_dir" ]; then
    echo ".zenv.sh: no Zig toolchain under tools/, and tools/get_zig.sh could not fetch one - see its message"
else
    # zbuild, measure and the other tools zimr builds land in tools/zig-out/bin (`zig build zbuild`, `zig build
    # measure`).
    PATH="$zimr_zig_dir:$zimr_root/tools/zig-out/bin:$PATH"
    export PATH
    echo ".zenv.sh: zig $("$zimr_zig_dir/zig" version) from ${zimr_zig_dir#"$zimr_root"/}"
fi

# GPU work in the sandbox - every `<app>-headless` run, the lab and trainer checks, `vk-host-test` - runs on lavapipe
# (Mesa's CPU Vulkan driver, `llvmpipe`) under the Khronos validation layer, which zimr turns on and requires:
# `vk-host-test` refuses to run without it (exit code 2). A fresh sandbox has neither.
zimr_icd="/usr/share/vulkan/icd.d/lvp_icd.json"
zimr_validation_layer="/usr/share/vulkan/explicit_layer.d/VkLayer_khronos_validation.json"
if [ ! -f "$zimr_icd" ] || [ ! -f "$zimr_validation_layer" ]; then
    # As root (a cloud sandbox) the command as it is; as anyone else, through sudo.
    zimr_as_root=""
    if [ "$(id -u)" -ne 0 ]; then
        zimr_as_root="sudo "
    fi
    echo ".zenv.sh: lavapipe or the Vulkan validation layer is missing - install both (about a minute):"
    zimr_vulkan_packages="mesa-vulkan-drivers vulkan-validationlayers"
    echo "    ${zimr_as_root}apt-get update && ${zimr_as_root}apt-get install -y $zimr_vulkan_packages"
fi

# zbuild - `zig build` with a failure report reduced to its roots - is built once per machine, cold in 2 to 3 minutes:
# the build runner compiles build.zig first, and nothing prints until it has.
if [ -n "$zimr_zig_dir" ] && [ ! -x "$zimr_root/tools/zig-out/bin/zbuild" ]; then
    echo ".zenv.sh: zbuild is not built yet - zig build zbuild (2 to 3 minutes cold, silent until it is done)"
fi

unset zimr_root zimr_zig_dir zimr_candidate zimr_icd zimr_validation_layer zimr_pinned_version zimr_as_root \
    zimr_vulkan_packages
