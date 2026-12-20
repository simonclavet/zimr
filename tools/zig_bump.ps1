# tools/zig_bump.ps1 - MOVE zimr TO ANOTHER ZIG, on Windows - the one place a bump is done:
#
#     powershell -ExecutionPolicy Bypass -File tools\zig_bump.ps1              # to Zig's master today
#     powershell -ExecutionPolicy Bypass -File tools\zig_bump.ps1 -Version 0.18.0-dev.1873+bcde4971f
#     powershell -ExecutionPolicy Bypass -File tools\zig_bump.ps1 -DryRun      # say what it would do
#
# It (1) downloads Windows' Zig into -DevDir (C:\dev) and unpacks it beside the others, checked against ziglang.org's
# sha256; (2) writes the version into build.zig.zon's `minimum_zig_version`, the pin every machine follows; (3) writes
# tools/zig_toolchain.txt, the sha256 of each Linux tarball a cloud machine fetches with tools/get_zig.sh. Then it
# says what is left by hand: PATH, `zig build zbuild`, the tree's fixes for the new compiler, and one commit of
# build.zig.zon and tools/zig_toolchain.txt with them - after which a cloud session needs only `sh tools/get_zig.sh`.
#
# ziglang.org's index.json gives the sha256s of master's build and of each release; for an older dev build named by
# -Version it lists none, and the Linux tarballs are downloaded from ziglang.org to be hashed.
# Windows PowerShell 5.1.

param(
    [string]$Version = "",
    [string]$DevDir = "C:\dev",
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"

$zimrRoot = Split-Path -Parent $PSScriptRoot
$zonPath = Join-Path $zimrRoot "build.zig.zon"
$checksumPath = Join-Path $PSScriptRoot "zig_toolchain.txt"
# The machines tools/get_zig.sh fetches for: the cloud's Linux boxes.
$cloudPlatforms = @("x86_64-linux", "aarch64-linux")

$index = Invoke-RestMethod -Uri "https://ziglang.org/download/index.json"
if ($Version -eq "") {
    $Version = $index.master.version
}
$versionIsMaster = $Version -eq $index.master.version
$versionIsDev = $Version -like "*-dev.*"
Write-Output "zig_bump: Zig $Version$(if ($versionIsMaster) { ' (master today)' } else { '' })"

# ziglang.org's sha256 for a platform's tarball of $Version, or $null when index.json does not list it.
function Get-OfficialSha256([string]$platform) {
    $entry = $null
    if ($versionIsMaster) {
        $entry = $index.master
    } elseif ($index.PSObject.Properties.Name -contains $Version) {
        $entry = $index.$Version
    }
    if ($null -eq $entry) {
        return $null
    }
    $platformEntry = $entry.$platform
    if ($null -eq $platformEntry) {
        return $null
    }
    return $platformEntry.shasum
}

# Where ziglang.org keeps a file of $Version: a dev build under builds/, a release under download/<version>/.
function Get-OfficialUrl([string]$fileName) {
    if ($versionIsDev) {
        return "https://ziglang.org/builds/$fileName"
    }
    return "https://ziglang.org/download/$Version/$fileName"
}

# Downloads $url to $path and returns its sha256 - refused when $expected is given and differs.
function Save-CheckedFile([string]$url, [string]$path, [string]$expected) {
    Invoke-WebRequest -Uri $url -OutFile $path -UseBasicParsing
    $actual = (Get-FileHash -Algorithm SHA256 -Path $path).Hash.ToLower()
    $hasExpected = -not [string]::IsNullOrEmpty($expected)
    if ($hasExpected -and $actual -ne $expected) {
        Remove-Item $path
        throw "zig_bump: $url has the sha256 $actual, not ziglang.org's $expected"
    }
    return $actual
}

# (1) WINDOWS' ZIG, beside the others in -DevDir.
$windowsName = "zig-x86_64-windows-$Version"
$windowsDir = Join-Path $DevDir $windowsName
$windowsZigExists = Test-Path (Join-Path $windowsDir "zig.exe")
if ($windowsZigExists) {
    Write-Output "zig_bump: $windowsDir is already there"
} elseif ($DryRun) {
    Write-Output "zig_bump: would download $windowsName.zip into $DevDir and unpack it"
} else {
    $zipPath = Join-Path $DevDir "$windowsName.zip"
    Write-Output "zig_bump: downloading $windowsName.zip"
    $null = Save-CheckedFile (Get-OfficialUrl "$windowsName.zip") $zipPath (Get-OfficialSha256 "x86_64-windows")
    Expand-Archive -Path $zipPath -DestinationPath $DevDir
    Remove-Item $zipPath
    Write-Output "zig_bump: Zig in $windowsDir"
}

# (3) THE CLOUD's SHA256s, before the pin moves: a download that fails leaves build.zig.zon as it was.
$checksumLines = @(
    "# tools/zig_toolchain.txt - the sha256 of each Zig tarball tools/get_zig.sh may fetch, for build.zig.zon's",
    "# minimum_zig_version: one line each, the file's name and its sha256. Written by tools/zig_bump.ps1; never by hand."
)
foreach ($platform in $cloudPlatforms) {
    $tarballName = "zig-$platform-$Version.tar.xz"
    $sha256 = Get-OfficialSha256 $platform
    $hasOfficialSha256 = -not [string]::IsNullOrEmpty($sha256)
    if (-not $hasOfficialSha256) {
        if ($DryRun) {
            $sha256 = "(hashed from ziglang.org's download on a real run)"
        } else {
            Write-Output "zig_bump: index.json lists no sha256 for $tarballName - downloading it to hash it"
            $temporaryPath = Join-Path ([System.IO.Path]::GetTempPath()) $tarballName
            $sha256 = Save-CheckedFile (Get-OfficialUrl $tarballName) $temporaryPath ""
            Remove-Item $temporaryPath
        }
    }
    $checksumLines += "$tarballName $sha256"
}

$zonText = [System.IO.File]::ReadAllText($zonPath)
$pinPattern = '(\.minimum_zig_version\s*=\s*")[^"]*(")'
$zonHasPin = $zonText -match $pinPattern
if (-not $zonHasPin) {
    throw "zig_bump: build.zig.zon has no minimum_zig_version"
}
$newZonText = [regex]::Replace($zonText, $pinPattern, "`${1}$Version`${2}")
$noBom = New-Object System.Text.UTF8Encoding($false)
if ($DryRun) {
    Write-Output "zig_bump: would pin $Version in build.zig.zon and write tools\zig_toolchain.txt:"
    $checksumLines | ForEach-Object { Write-Output "    $_" }
} else {
    # (2) THE PIN, and (3) its sha256s - LF line ends, which tools/get_zig.sh reads on Linux.
    [System.IO.File]::WriteAllText($zonPath, $newZonText, $noBom)
    [System.IO.File]::WriteAllText($checksumPath, (($checksumLines -join "`n") + "`n"), $noBom)
    Write-Output "zig_bump: build.zig.zon pins $Version; tools\zig_toolchain.txt written"
}

$zigOnPath = Get-Command zig -ErrorAction SilentlyContinue
$pathZigDir = if ($null -ne $zigOnPath) { Split-Path -Parent $zigOnPath.Source } else { "(none)" }
Write-Output ""
Write-Output "Left by hand:"
$pathIsCurrent = $pathZigDir -eq $windowsDir
if ($pathIsCurrent) {
    Write-Output "  1. PATH: already $windowsDir - nothing to change."
} else {
    Write-Output "  1. PATH: zig on it now is in $pathZigDir; put $windowsDir there instead (and open a new shell)."
}
Write-Output "  2. zig build zbuild - zbuild itself, with the new compiler."
Write-Output "  3. Build and fix the tree for the new compiler; the gate on this machine."
Write-Output "  4. Commit build.zig.zon and tools\zig_toolchain.txt with those fixes, and push: a cloud session then"
Write-Output "     runs 'sh tools/get_zig.sh' (or sources .zenv.sh, which runs it) and has the same Zig."
