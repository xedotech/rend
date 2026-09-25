#Requires -Version 7.0
param(
    [Parameter(Mandatory)][string]$Cli,
    [Parameter(Mandatory)][string]$Model,
    [Parameter(Mandatory)][string]$Tokenizer,
    [Parameter(Mandatory)][string]$Output,
    [string]$Prompt = '!',
    [ValidateRange(1, 512)][int]$MaxNewTokens = 2,
    [ValidateRange(1, 65536)][int]$BudgetMiB = 64
)
$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
if ($env:OS -ne 'Windows_NT') { throw 'Windows process sampling requires Windows' }

$cliPath = (Resolve-Path -LiteralPath $Cli).Path
$modelPath = (Resolve-Path -LiteralPath $Model).Path
$tokenizerPath = (Resolve-Path -LiteralPath $Tokenizer).Path
$startInfo = [System.Diagnostics.ProcessStartInfo]::new()
$startInfo.FileName = $cliPath
foreach ($arg in @('probe', 'text', '--model', $modelPath, '--tokenizer', $tokenizerPath,
        '--prompt', $Prompt, '--max-new-tokens', "$MaxNewTokens", '--budget-mib', "$BudgetMiB")) {
    [void]$startInfo.ArgumentList.Add($arg)
}
$startInfo.UseShellExecute = $false
$startInfo.CreateNoWindow = $true
$startInfo.RedirectStandardOutput = $true
$startInfo.RedirectStandardError = $true
$process = [System.Diagnostics.Process]::new()
$process.StartInfo = $startInfo
if (-not $process.Start()) { throw 'Could not launch Rend CLI' }
$stdoutTask = $process.StandardOutput.ReadToEndAsync()
$stderrTask = $process.StandardError.ReadToEndAsync()
$timer = [System.Diagnostics.Stopwatch]::StartNew()
$peak = [long]0
$samples = 0
try {
    do {
        try {
            $process.Refresh()
            $peak = [Math]::Max($peak, [long]$process.PeakWorkingSet64)
        } catch [InvalidOperationException] { }
        $samples++
        Start-Sleep -Milliseconds 20
    } while (-not $process.HasExited)
    $process.WaitForExit()
    $timer.Stop()
    $record = [ordered]@{
        method = 'One Windows run; OS-reported process PeakWorkingSet64 sampled about every 20 ms; not an enforced physical DRAM ceiling or live CM'
        cli = $cliPath
        model_sha256 = (Get-FileHash -LiteralPath $modelPath -Algorithm SHA256).Hash
        tokenizer_sha256 = (Get-FileHash -LiteralPath $tokenizerPath -Algorithm SHA256).Hash
        prompt = $Prompt
        max_new_tokens = $MaxNewTokens
        owner_budget_mib = $BudgetMiB
        exit_code = $process.ExitCode
        elapsed_seconds = [Math]::Round($timer.Elapsed.TotalSeconds, 3)
        samples = $samples
        peak_working_set_bytes = $peak
        output = $stdoutTask.GetAwaiter().GetResult()
        stderr = $stderrTask.GetAwaiter().GetResult().Trim()
    }
    $record | ConvertTo-Json -Depth 3 | Set-Content -LiteralPath $Output
    if ($record.exit_code -ne 0) { throw "Text probe failed with exit $($record.exit_code); see $Output" }
    Get-Content -LiteralPath $Output
} finally {
    if (-not $process.HasExited) {
        $process.Kill()
        $process.WaitForExit()
    }
    $process.Dispose()
}
