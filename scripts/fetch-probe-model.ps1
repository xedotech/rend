#Requires -Version 7.0
$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
Push-Location (Join-Path $PSScriptRoot '..')
try {
    $revision = '9217f5db79a29953eb74d5343926648285ec7e67'
    $name = 'qwen2.5-0.5b-instruct-q4_0.gguf'
    $expectedSize = 428730208
    $expectedHash = '7671c0c304e6ce5a7fc577bcb12aba01e2c155cc2efd29b2213c95b18edaf6ed'
    $directory = Join-Path (Get-Location) 'models'
    $target = Join-Path $directory $name
    $partial = "$target.part"
    New-Item -ItemType Directory -Path $directory -Force | Out-Null
    if (!(Test-Path -LiteralPath $target)) {
        try {
            $source = "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/$revision/$name"
            & curl.exe --proto '=https' --proto-redir '=https' --tlsv1.2 --location --max-redirs 5 --fail --retry 2 --max-time 1200 --output $partial $source
            if ($LASTEXITCODE -ne 0) { throw "Publisher download failed with exit $LASTEXITCODE" }
            if ((Get-Item -LiteralPath $partial).Length -ne $expectedSize) { throw 'Publisher file size mismatch' }
            if ((Get-FileHash -LiteralPath $partial -Algorithm SHA256).Hash.ToLowerInvariant() -ne $expectedHash) { throw 'Publisher SHA-256 mismatch' }
            Move-Item -LiteralPath $partial -Destination $target
        }
        catch {
            if (Test-Path -LiteralPath $partial) { Remove-Item -LiteralPath $partial -Force }
            throw
        }
    }
    if ((Get-Item -LiteralPath $target).Length -ne $expectedSize) { throw 'Existing publisher file size mismatch' }
    if ((Get-FileHash -LiteralPath $target -Algorithm SHA256).Hash.ToLowerInvariant() -ne $expectedHash) { throw 'Existing publisher file SHA-256 mismatch' }
    Write-Output "Verified Qwen Q4_0 probe input: $target ($expectedSize bytes; SHA-256 $expectedHash)"
}
finally { Pop-Location }
