# examples/flow_player/build_night_page.ps1 - THE NIGHT's FLOW, AS ONE PAGE.
#
# A flow run's rollouts packed (tools/flow_pack.zig) and the player built for the web in release: a single-file page,
# flow_player.html, written into the run's folder, to be sent in the chat and opened on the phone. NOTHING IS
# PUBLISHED (Simon, Dec 6: the tests stay private - no GitHub Pages).
#
#   powershell -NoProfile -ExecutionPolicy Bypass -File build_night_page.ps1 -Run <run folder> [-Most 12] [-Jobs 4]
#
# BUILT IN THE TREE THIS SCRIPT IS IN, or in `-Worktree`'s: run it from an agent's own folder, never from the main
# checkout, which may hold other sessions' work in progress - an example builds only from a tree that passes the lint
# gate. RUN IT WITH NO TRAINER RUNNING: a cold build of the tool chain ran out of memory with 3.7 GB free (Dec 6), and
# `-Jobs` bounds the compiles at once. Every step is said in <run folder>\page_log.txt. Native commands go through
# cmd /c, so that PowerShell 5.1 does not take zig's progress on stderr for errors.
#
# THE RUN's ROLLOUTS STAY IN THE TREE, over the sample the site's page plays (assets/mocap/flow/rollouts.bin, the asset
# table's `flow_rollouts`): `git restore` it afterwards, before anything is committed or published.
param(
    [Parameter(Mandatory = $true)][string]$Run,
    [string]$Worktree = '',
    [int]$Most = 24,
    [int]$Jobs = 4
)

# The tree this script is in, unless told of another. Not as the parameter's default: Windows PowerShell 5.1 leaves
# $PSScriptRoot empty in a `param` block under -File.
if ($Worktree -eq '') {
    $Worktree = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
}

$Run = (Resolve-Path $Run).Path
$log = Join-Path $Run 'page_log.txt'

function Say([string]$line) {
    $stamped = "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') $line"
    Write-Host $stamped
    Add-Content -Path $log -Value $stamped
}

# Runs `command` in `folder` through cmd, its output appended to the log; stops the script when it fails.
function Step([string]$what, [string]$folder, [string]$command) {
    Say "-- $what"
    Push-Location $folder
    cmd /c "$command 2>&1" | Out-File -FilePath $log -Append -Encoding utf8
    $code = $LASTEXITCODE
    Pop-Location
    if ($code -ne 0) {
        Say "FAILED: $what (exit $code) - see above in this log"
        exit 1
    }
}

$first = Join-Path $Run 'flow_rollout_00.bvh'
if (-not (Test-Path $first)) {
    Say "no flow_rollout_00.bvh in $Run - no page to build"
    exit 1
}
$count = (Get-ChildItem $Run -Filter 'flow_rollout_*.bvh').Count
Say "the page of $Run - $count rollouts there, $Most at most in the page"

Step 'the packer' $Worktree "zig build flow-pack -j$Jobs"
$packer = Join-Path $Worktree 'zig-out\bin\flow_pack.exe'
Step 'the rollouts packed' $Worktree "`"$packer`" --run=`"$Run`" --out=assets/mocap/flow/rollouts.bin --most=$Most"
Step 'the player, for the web, in release' $Worktree "zig build flow-player -Dplatform=web -Dmode=release -j$Jobs"
$built = Join-Path $Worktree 'zig-out\standalone\flow_player.html'
if (-not (Test-Path $built)) {
    Say "FAILED: no single-file page at $built"
    exit 1
}
$page = Join-Path $Run 'flow_player.html'
Copy-Item -Path $built -Destination $page -Force
$page_mb = [math]::Round((Get-Item $page).Length / 1MB, 1)
Say "the page: $page, $page_mb MB"
Say "the tree now holds this run's rollouts: git restore assets/mocap/flow/rollouts.bin puts the sample back"
exit 0
