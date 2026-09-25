param([int]$Jobs = 2, [switch]$Release)
$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
Push-Location (Join-Path $PSScriptRoot '..')
$previousRuntime = $env:XDG_RUNTIME_DIR
$fixtureRoot = Join-Path ([IO.Path]::GetTempPath()) ('rend-smoke-' + [guid]::NewGuid())
try {
    New-Item -ItemType Directory -Path $fixtureRoot | Out-Null
    $env:XDG_RUNTIME_DIR = $fixtureRoot
    if ($Release) {
        & cargo build --locked --release --workspace --jobs $Jobs
    } else {
        & cargo build --locked --workspace --jobs $Jobs
    }
    if ($LASTEXITCODE -ne 0) { throw 'Workspace build failed' }
    & cargo test --locked --workspace --jobs $Jobs
    if ($LASTEXITCODE -ne 0) { throw 'Workspace tests failed' }
    $profile = if ($Release) { 'release' } else { 'debug' }
    $cli = Join-Path (Get-Location) "target/$profile/rend.exe"
    $fixture = Join-Path $fixtureRoot 'fixture.bin'
    [IO.File]::WriteAllBytes($fixture, [byte[]]::new(3 * 1024 * 1024))
    $lines = & $cli proof capacity --plane both --input $fixture --budget-gib 0.0009765625 --json
    if ($LASTEXITCODE -ne 0) { throw 'Dual-plane Proof failed' }
    $proofs = @($lines | ForEach-Object { $_ | ConvertFrom-Json })
    if ($proofs.Count -ne 2) { throw 'Expected two separate plane reports' }
    $dram, $vram = $proofs
    if ($dram.plane -ne 'dram' -or $dram.status -ne 'GREEN' -or $dram.cm -ne 3 -or
        $dram.peak_resident_bytes -ne 1048576 -or $dram.effective_addressable_bytes -ne 3145728 -or
        $dram.method -ne 'file-window structural scan' -or $null -ne $dram.wai) {
        throw 'Structural DRAM evidence contract failed'
    }
    if ($vram.plane -ne 'vram' -or $vram.status -ne 'UNSUPPORTED' -or $null -ne $vram.cm) {
        throw 'Unsupported VRAM contract failed'
    }
    $status = & $cli silent-boost status
    if ($LASTEXITCODE -ne 0 -or $status -notmatch '^OFF:') { throw 'Boost must default OFF' }
    # Expected native stderr must not become a terminating error in Windows PowerShell.
    $ErrorActionPreference = 'Continue'
    $comparison = & $cli ai --compare 2>&1
    $comparisonExit = $LASTEXITCODE
    $ErrorActionPreference = 'Stop'
    if ($comparisonExit -eq 0 -or "$comparison" -notmatch 'not implemented') {
        throw 'Unverified AI comparison was accepted or failed for the wrong reason'
    }
    Write-Output $lines
    Write-Output 'source smoke PASS: workspace build/tests and structural CLI gates; no model/GPU/GUI/package validation'
    $global:LASTEXITCODE = 0
}
finally {
    $env:XDG_RUNTIME_DIR = $previousRuntime
    # Delete only our fresh, exact child of the OS temporary directory.
    $tempParent = [IO.Path]::GetFullPath([IO.Path]::GetTempPath()).TrimEnd('\')
    $resolved = [IO.Path]::GetFullPath($fixtureRoot)
    if ([IO.Path]::GetDirectoryName($resolved) -eq $tempParent -and
        [IO.Path]::GetFileName($resolved).StartsWith('rend-smoke-')) {
        Remove-Item -LiteralPath $resolved -Recurse -Force -ErrorAction SilentlyContinue
    }
    Pop-Location
}
