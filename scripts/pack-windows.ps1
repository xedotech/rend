#Requires -Version 7.0
param(
    [ValidateSet('debug', 'release')][string]$Profile = 'release',
    [int]$Jobs = 2
)
$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
Push-Location (Join-Path $PSScriptRoot '..')
$stage = Join-Path (Get-Location) ('target/package-' + [guid]::NewGuid())
try {
    if ($env:OS -ne 'Windows_NT') { throw 'A Windows host is required' }
    $cargoArgs = @('build', '--locked', '--workspace', '--jobs', "$Jobs")
    if ($Profile -eq 'release') { $cargoArgs += '--release' }
    & cargo @cargoArgs
    if ($LASTEXITCODE -ne 0) { throw 'Workspace build failed' }
    New-Item -ItemType Directory -Path "$stage/sidecar" -Force | Out-Null
    Copy-Item "target/$Profile/rend-desktop.exe" "$stage/Rend.exe"
    Copy-Item "target/$Profile/rend.exe" "$stage/rend-cli.exe"
    Copy-Item LICENSE "$stage/LICENSE"
    @'
Rend development preview -- not a release-verified capacity accelerator.
Open Rend.exe for the desktop app; rend-cli.exe is the command-line tool
(rend-cli.exe help, doctor, serve, fleet).
No model is bundled. In the app, use Models to get the curated Qwen model.
Chat runs Rend's own experimental in-process decoder with no engine download;
Settings > Get local engine optionally fetches the pinned llama.cpp CPU engine.
Both downloads check their pinned file size and SHA-256. The external engine is
a preview path, not Rend-controlled memory residency.
rend-cli.exe perf-launch --cap-mib N -- PROGRAM runs a program under a Windows
Job Object commit cap; rend-cli.exe serve --cap-mib N does the same for a node.
You can instead supply a trusted compatible llama-completion.exe or
llama-cli.exe in sidecar/ with its required DLLs, or set REND_LLAMA_CLI.
Manually selected model files receive only a preliminary GGUF header check.
Proof measures a bounded file window, not live model fit. VRAM is unsupported.
Silent Boost on Windows and verified paid licensing are not implemented.
'@ | Set-Content "$stage/START_HERE.txt"
    'Optional manual engine: place a trusted compatible llama-completion.exe or llama-cli.exe and its required DLLs here. The app can fetch its pinned Windows CPU engine on demand from Settings.' |
        Set-Content "$stage/sidecar/README.txt"
    $manifest = Get-ChildItem -LiteralPath $stage -Recurse -File | ForEach-Object {
        [ordered]@{
            path = [IO.Path]::GetRelativePath($stage, $_.FullName).Replace('\', '/')
            sha256 = (Get-FileHash -LiteralPath $_.FullName -Algorithm SHA256).Hash
            bytes = $_.Length
        }
    }
    ConvertTo-Json -InputObject @($manifest) -Depth 3 | Set-Content "$stage/SHA256.json"
    New-Item -ItemType Directory -Path dist -Force | Out-Null
    $archive = Join-Path (Get-Location) "dist/Rend-windows-$Profile-preview.zip"
    # Create a fresh archive; never update a zip containing stale entries.
    $freshArchive = "$stage.zip"
    Compress-Archive -Path "$stage/*" -DestinationPath $freshArchive
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    $zip = [IO.Compression.ZipFile]::OpenRead($freshArchive)
    try {
        $names = @($zip.Entries | ForEach-Object { $_.FullName.Replace('\', '/') })
        $duplicates = @($names | Group-Object { $_.ToLowerInvariant() } | Where-Object Count -gt 1)
        if ($duplicates.Count -gt 0 -or $names -cnotcontains 'Rend.exe' -or
            $names -cnotcontains 'rend-cli.exe' -or $names -ccontains 'rend.exe') {
            throw 'Windows package executable naming contract failed'
        }
        if (@($names | Where-Object { $_ -match '\.gguf$' }).Count -gt 0) {
            throw 'Model weights must not be bundled'
        }
    } finally { $zip.Dispose() }
    Move-Item -LiteralPath $freshArchive -Destination $archive -Force
    Get-FileHash -LiteralPath $archive -Algorithm SHA256
    Write-Output 'Preview archive built and names inspected; clean-host, SCF decode, live Proof and release gates remain open.'
}
finally {
    # Preserve staging files as local evidence; no recursive deletion needed.
    Pop-Location
}
