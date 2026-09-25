#Requires -Version 7.0
param([string]$Directory = (Join-Path $PSScriptRoot '../models'))
$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest

$revision = '7ae557604adf67be50417f59c2c2f167def9a775'
$name = 'qwen2.5-0.5b-instruct-tokenizer.json'
$size = 7031645
$sha256 = 'C0382117EA329CDF097041132F6D735924B697924D6F6FC3945713E96CE87539'
$url = "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/resolve/$revision/tokenizer.json"

New-Item -ItemType Directory -Path $Directory -Force | Out-Null
$directoryPath = (Resolve-Path -LiteralPath $Directory).Path
$target = Join-Path $directoryPath $name
$partial = Join-Path $directoryPath ('.tokenizer-fetch-' + [guid]::NewGuid() + '.part')
function Assert-Tokenizer([string]$Path) {
    $item = Get-Item -LiteralPath $Path
    if ($item.Length -ne $size) { throw "Tokenizer size mismatch: $($item.Length) bytes" }
    $actual = (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash
    if ($actual -ne $sha256) { throw "Tokenizer SHA-256 mismatch: $actual" }
}

if (Test-Path -LiteralPath $target) {
    Assert-Tokenizer $target
    Write-Output "Verified existing pinned tokenizer: $target"
    exit 0
}

try {
    Invoke-WebRequest -Uri $url -OutFile $partial
    Assert-Tokenizer $partial
    Move-Item -LiteralPath $partial -Destination $target
    Write-Output "Fetched and verified pinned tokenizer: $target"
} finally {
    if (Test-Path -LiteralPath $partial) {
        Remove-Item -LiteralPath $partial -Force
    }
}
