# examples/flow_player/morning_report.ps1 - THE NIGHT, READ IN ONE COMMAND.
#
# For each run named: its flow's curve (flow_curve.csv, a row every 30 minutes of training), the judge's verdict
# (tools/flow_judge.zig: T1, T3-T6 of src/notes/flowmatching_kinematic_character_plan.md, section 0.1), and its page
# (build_night_page.ps1: the rollouts on Geno, one file to open on the phone). Everything said is also written to
# <run>\morning.txt; the page lands in <run>\flow_player.html. Nothing is published.
#
#   powershell -NoProfile -ExecutionPolicy Bypass -File morning_report.ps1 -Runs <run folder>,<run folder> [-Most 24]
#
# Built and run in the tree this script is in, or in `-Worktree`'s, as build_night_page.ps1 is. Run it with no trainer
# running: the page's build is a compile of the tool chain (-Jobs at once).
param(
    [Parameter(Mandatory = $true)][string[]]$Runs,
    [string]$Worktree = '',
    [int]$Most = 24,
    [int]$Jobs = 4
)

# The tree this script is in, unless told of another. Not as the parameter's default: Windows PowerShell 5.1 leaves
# $PSScriptRoot empty in a `param` block under -File.
if ($Worktree -eq '') {
    $Worktree = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
}

$judge = Join-Path $Worktree 'zig-out\bin\flow_judge.exe'
Push-Location $Worktree
cmd /c "zig build flow-judge -j$Jobs 2>&1" | Out-Null
$built = $LASTEXITCODE
Pop-Location
if ($built -ne 0 -or -not (Test-Path $judge)) {
    Write-Host "FAILED: zig build flow-judge in $Worktree (exit $built)"
    exit 1
}

# `powershell -File` hands `-Runs a,b` over as one string "a,b", not as two: split every item on its commas.
$runList = @($Runs | ForEach-Object { $_ -split ',' } | Where-Object { $_.Trim() -ne '' })
foreach ($run in $runList) {
    $run = (Resolve-Path $run.Trim()).Path
    $report = Join-Path $run 'morning.txt'
    $name = Split-Path $run -Leaf
    "===== $name ($run)" | Tee-Object -FilePath $report
    $curve = Join-Path $run 'flow_curve.csv'
    if (Test-Path $curve) {
        '-- the curve (a row every 30 minutes of the flow''s training)' | Tee-Object -FilePath $report -Append
        Get-Content $curve | Tee-Object -FilePath $report -Append
    } else {
        '-- no flow_curve.csv' | Tee-Object -FilePath $report -Append
    }
    '-- the judge' | Tee-Object -FilePath $report -Append
    cmd /c "`"$judge`" --run=`"$run`" 2>&1" | Tee-Object -FilePath $report -Append
    '-- the page' | Tee-Object -FilePath $report -Append
    $pageScript = Join-Path $Worktree 'examples\flow_player\build_night_page.ps1'
    powershell -NoProfile -ExecutionPolicy Bypass -File $pageScript -Run $run -Most $Most -Jobs $Jobs |
        Tee-Object -FilePath $report -Append
}
exit 0
