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
    # The desktop binary embeds the built interface (crates/rend-app/ui/dist).
    if (-not (Test-Path crates/rend-app/ui/node_modules)) {
        & npm ci --prefix crates/rend-app/ui
        if ($LASTEXITCODE -ne 0) { throw 'Interface dependencies failed to install' }
    }
    & npm run build --prefix crates/rend-app/ui
    if ($LASTEXITCODE -ne 0) { throw 'Interface build failed' }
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
Open Rend.exe for the desktop app; rend-cli.exe is the command-line tool.
Rend.exe needs the Microsoft Edge WebView2 Runtime, which Windows 11 includes.
No model or engine is bundled. In the app, open Models to download the curated
Qwen model, and Settings > Engines > Install to fetch the pinned Windows CPU
llama.cpp engine. Both downloads check their pinned size and SHA-256.
The llama.cpp engine runs as a separate process; Rend does not manage its memory.
The built-in Rend engine runs Qwen2 models inside a memory limit, slowly
(seconds per token). Proof answers a short prompt in a separate process under
a Windows Job Object memory cap and reports the whole-process peak.
You can instead supply a trusted compatible llama-completion.exe or
llama-cli.exe in sidecar/ with its required DLLs, or set REND_LLAMA_CLI.
Manually selected model files receive only a preliminary GGUF header check.
Graphics memory (VRAM) is unsupported. Silent Boost on Windows and verified
paid licensing are not implemented.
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
