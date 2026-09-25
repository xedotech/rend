#Requires -Version 7.0
param(
    [Parameter(Mandatory)][string]$Cli,
    [Parameter(Mandatory)][string]$Model,
    [Parameter(Mandatory)][string]$Output,
    [string]$Prompt = 'Explain RAM in one sentence.',
    [ValidateRange(1, 512)][int]$MaxTokens = 48,
    [ValidateRange(0, 1.5)][double]$Temperature = 0
)
$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
if ($env:OS -ne 'Windows_NT') { throw 'Windows process sampling requires Windows' }

$cliPath = (Resolve-Path -LiteralPath $Cli).Path
$modelPath = (Resolve-Path -LiteralPath $Model).Path
$modelHash = (Get-FileHash -LiteralPath $modelPath -Algorithm SHA256).Hash
$startInfo = [System.Diagnostics.ProcessStartInfo]::new()
$startInfo.FileName = $cliPath
foreach ($arg in @('ai', '--model', $modelPath, '--prompt', $Prompt,
        '--max-tokens', "$MaxTokens", '--temp',
        $Temperature.ToString([Globalization.CultureInfo]::InvariantCulture), '--stream')) {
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
$parentPeak = [long]0
$childPeak = [long]0
$samples = 0
$childSeen = $false
try {
    do {
        try {
            $process.Refresh()
            $parentPeak = [Math]::Max($parentPeak, [long]$process.PeakWorkingSet64)
        } catch [InvalidOperationException] { }
        foreach ($child in @(Get-CimInstance Win32_Process -Filter "ParentProcessId = $($process.Id)")) {
            $childSeen = $true
            try {
                $sample = Get-Process -Id $child.ProcessId -ErrorAction Stop
                $childPeak = [Math]::Max($childPeak, [long]$sample.PeakWorkingSet64)
            } catch [Microsoft.PowerShell.Commands.ProcessCommandException] { }
        }
        $samples++
        Start-Sleep -Milliseconds 20
    } while (-not $process.HasExited)
    $process.WaitForExit()
    $timer.Stop()
    $record = [ordered]@{
        method = 'One Windows run; OS-reported per-process PeakWorkingSet64 sampled for Rend CLI and its direct engine child; not an enforced DRAM ceiling or SCF result'
        cli = $cliPath
        model = $modelPath
        model_sha256 = $modelHash
        prompt = $Prompt
        max_tokens = $MaxTokens
        temperature = $Temperature
        exit_code = $process.ExitCode
        elapsed_seconds = [Math]::Round($timer.Elapsed.TotalSeconds, 3)
        samples = $samples
        child_seen = $childSeen
        parent_peak_working_set_bytes = $parentPeak
        child_peak_working_set_bytes = $childPeak
        output = $stdoutTask.GetAwaiter().GetResult().Trim()
        stderr = $stderrTask.GetAwaiter().GetResult().Trim()
    }
    $record | ConvertTo-Json -Depth 3 | Set-Content -LiteralPath $Output
    if ($record.exit_code -ne 0) { throw "Engine run failed with exit $($record.exit_code); see $Output" }
    Get-Content -LiteralPath $Output
} finally {
    if (-not $process.HasExited) {
        $process.Kill()
        $process.WaitForExit()
    }
    $process.Dispose()
}
