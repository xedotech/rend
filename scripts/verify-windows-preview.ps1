#Requires -Version 7.0
param(
    [Parameter(Mandatory)][string]$Archive,
    [Parameter(Mandatory)][string]$Output
)
$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
if ($env:OS -ne 'Windows_NT') { throw 'Windows preview verification requires Windows' }

$archivePath = (Resolve-Path -LiteralPath $Archive).Path
$destination = Join-Path $PSScriptRoot ('../target/package-verified-' + [guid]::NewGuid())
New-Item -ItemType Directory -Path $destination -Force | Out-Null
Expand-Archive -LiteralPath $archivePath -DestinationPath $destination
$root = (Resolve-Path -LiteralPath $destination).Path
$names = @(Get-ChildItem -LiteralPath $root -Recurse -File | ForEach-Object {
    [IO.Path]::GetRelativePath($root, $_.FullName).Replace('\', '/')
})
$caseFoldDuplicates = @($names | Group-Object { $_.ToLowerInvariant() } | Where-Object Count -gt 1)
if ($caseFoldDuplicates.Count -ne 0 -or $names -cnotcontains 'Rend.exe' -or
    $names -cnotcontains 'rend-cli.exe' -or $names -ccontains 'rend.exe' -or
    @($names | Where-Object { $_ -match '\.gguf$' }).Count -ne 0) {
    throw 'Extracted preview naming or model-bundling contract failed'
}
$manifest = @(Get-Content -LiteralPath (Join-Path $root 'SHA256.json') -Raw | ConvertFrom-Json)
if ($manifest.Count -ne $names.Count - 1) { throw 'Extracted file count disagrees with manifest' }
$manifestNames = @($manifest | ForEach-Object { $_.path })
if (@($manifestNames | Group-Object | Where-Object Count -gt 1).Count -ne 0) {
    throw 'Manifest contains duplicate paths'
}
foreach ($name in @($names | Where-Object { $_ -ne 'SHA256.json' })) {
    if ($manifestNames -cnotcontains $name) { throw "Extracted file is not listed in manifest: $name" }
}
foreach ($entry in $manifest) {
    if ($names -cnotcontains $entry.path) { throw "Missing manifest file $($entry.path)" }
    $file = Join-Path $root $entry.path
    $item = Get-Item -LiteralPath $file
    $hash = (Get-FileHash -LiteralPath $file -Algorithm SHA256).Hash
    if ($item.Length -ne $entry.bytes -or $hash -ne $entry.sha256) {
        throw "Manifest mismatch for $($entry.path)"
    }
}
$proofLines = @(& (Join-Path $root 'rend-cli.exe') proof capacity --plane vram --json)
$proofExit = $LASTEXITCODE
if ($proofExit -ne 0 -or $proofLines.Count -ne 1) { throw 'Packaged VRAM proof failed' }
$proof = $proofLines[0] | ConvertFrom-Json
if ($proof.status -ne 'UNSUPPORTED' -or $null -ne $proof.cm) {
    throw 'Packaged VRAM proof claimed unsupported memory as GREEN'
}
$result = [ordered]@{
    method = 'Extracted this local Windows preview zip on the build PC; not a clean-host install or release decoder test'
    archive = $archivePath
    archive_sha256 = (Get-FileHash -LiteralPath $archivePath -Algorithm SHA256).Hash
    extracted_directory = $root
    names = $names
    manifest_entries_verified = $manifest.Count
    packaged_vram_exit_code = $proofExit
    packaged_vram_status = $proof.status
    packaged_vram_cm = $proof.cm
}
$result | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath $Output
Get-Content -LiteralPath $Output
