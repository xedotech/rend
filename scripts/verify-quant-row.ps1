#Requires -Version 7.0
param(
    [Parameter(Mandatory)][string]$Cli,
    [Parameter(Mandatory)][string]$Model,
    [Parameter(Mandatory)][string]$Output,
    [switch]$RowOnly,
    [switch]$FullRow,
    [int[]]$BasisColumns = @(),
    [string]$EngineDir = (Join-Path $env:LOCALAPPDATA 'Rend/engine/b11160'),
    [string[]]$Tensors = @(
        'blk.0.attn_q.weight',
        'blk.0.attn_output.weight',
        'blk.0.attn_v.weight',
        'blk.1.ffn_down.weight',
        'blk.0.ffn_down.weight'
    )
)
$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
if ($env:OS -ne 'Windows_NT') { throw 'Pinned ggml DLL comparison requires Windows' }
$cliPath = (Resolve-Path -LiteralPath $Cli).Path
$modelPath = (Resolve-Path -LiteralPath $Model).Path
$enginePath = (Resolve-Path -LiteralPath $EngineDir).Path
$marker = Join-Path $enginePath 'verified.sha256'
if ((Get-Content -LiteralPath $marker -Raw).Trim() -ne 'b144d125972c57eb30062524269b31bf981dfb81d36fad6a1494e18814a06acc') {
    throw 'Pinned ggml engine verification marker is missing or mismatched'
}
$dllPath = Join-Path $enginePath 'ggml-base.dll'
$dllHash = (Get-FileHash -LiteralPath $dllPath -Algorithm SHA256).Hash.ToLowerInvariant()

$nativeTypes = @'
using System;
using System.Runtime.InteropServices;
[StructLayout(LayoutKind.Sequential)] public struct RendGgmlTraits {
    public IntPtr Name;
    public long BlockSize;
    public long BlockInterleave;
    public UIntPtr TypeSize;
    [MarshalAs(UnmanagedType.I1)] public bool Quantized;
    public IntPtr ToFloat;
    public IntPtr FromFloat;
}
[UnmanagedFunctionPointer(CallingConvention.Cdecl)] public delegate IntPtr RendGetTraits(int type);
[UnmanagedFunctionPointer(CallingConvention.Cdecl)] public delegate ulong RendRowSize(int type, long elements);
[UnmanagedFunctionPointer(CallingConvention.Cdecl)] public delegate void RendToFloat(IntPtr source, IntPtr output, long elements);
'@
Add-Type -TypeDefinition $nativeTypes
$library = [Runtime.InteropServices.NativeLibrary]::Load($dllPath)
$modelStream = [IO.File]::OpenRead($modelPath)
try {
    $getExport = [Runtime.InteropServices.NativeLibrary]::GetExport($library, 'ggml_get_type_traits')
    $sizeExport = [Runtime.InteropServices.NativeLibrary]::GetExport($library, 'ggml_row_size')
    $getTraits = [Runtime.InteropServices.Marshal]::GetDelegateForFunctionPointer($getExport, [type][RendGetTraits])
    $rowSize = [Runtime.InteropServices.Marshal]::GetDelegateForFunctionPointer($sizeExport, [type][RendRowSize])
    $records = foreach ($tensor in $Tensors) {
        $lines = @(& $cliPath models inspect --model $modelPath --name $tensor)
        if ($LASTEXITCODE -ne 0) { throw "Rend index failed for $tensor" }
        $line = $lines | Where-Object { $_.StartsWith("tensor ${tensor}:") } | Select-Object -First 1
        if ($line -notmatch '^tensor .+: GGML type (?<type>\d+), dimensions \[(?<columns>\d+), (?<rows>\d+)\], absolute offset (?<offset>\d+), encoded (?<encoded>\d+) bytes$') {
            throw "Rend index did not report a 2D tensor for $tensor"
        }
        $ggmlType = [int]$Matches.type
        $columns = [long]$Matches.columns
        $rows = [long]$Matches.rows
        $offset = [long]$Matches.offset
        $encoded = [long]$Matches.encoded
        $traitsPointer = $getTraits.Invoke($ggmlType)
        if ($traitsPointer -eq [IntPtr]::Zero) { throw "ggml does not recognize type $ggmlType" }
        $traits = [Runtime.InteropServices.Marshal]::PtrToStructure($traitsPointer, [type][RendGgmlTraits])
        if ($traits.ToFloat -eq [IntPtr]::Zero) { throw "ggml has no to_float kernel for type $ggmlType" }
        $referenceRowBytes = [long]$rowSize.Invoke($ggmlType, $columns)
        if ($referenceRowBytes -le 0 -or $referenceRowBytes -gt 1048576 -or
            $referenceRowBytes * $rows -ne $encoded) {
            throw "ggml row layout disagrees with Rend index for $tensor"
        }
        $encodedRow = [byte[]]::new([int]$referenceRowBytes)
        $decodedRow = [float[]]::new([int]$columns)
        [void]$modelStream.Seek($offset, [IO.SeekOrigin]::Begin)
        $modelStream.ReadExactly($encodedRow)
        $encodedHandle = [Runtime.InteropServices.GCHandle]::Alloc($encodedRow, [Runtime.InteropServices.GCHandleType]::Pinned)
        $decodedHandle = [Runtime.InteropServices.GCHandle]::Alloc($decodedRow, [Runtime.InteropServices.GCHandleType]::Pinned)
        try {
            $toFloat = [Runtime.InteropServices.Marshal]::GetDelegateForFunctionPointer($traits.ToFloat, [type][RendToFloat])
            $toFloat.Invoke($encodedHandle.AddrOfPinnedObject(), $decodedHandle.AddrOfPinnedObject(), $columns)
        } finally {
            $decodedHandle.Free()
            $encodedHandle.Free()
        }
        $referenceFirst = [double]0
        foreach ($value in $decodedRow) { $referenceFirst += [double]$value }

        if ($RowOnly) {
            $probe = @(& $cliPath probe row --model $modelPath --name $tensor --row 0 --budget-mib 1)
            $valuePattern = 'dot of ones (?<first>-?\d+(?:\.\d+)?)'
        } else {
            $probe = @(& $cliPath probe window --model $modelPath --name $tensor --budget-mib 1)
            $valuePattern = 'first (?<first>-?\d+(?:\.\d+)?)'
        }
        if ($LASTEXITCODE -ne 0 -or $probe.Count -ne 1 -or
            $probe[0] -notmatch $valuePattern) {
            throw "Rend row-window probe failed for $tensor"
        }
        $rendFirst = [double]::Parse($Matches.first, [Globalization.CultureInfo]::InvariantCulture)
        $difference = [Math]::Abs($rendFirst - $referenceFirst)
        $tolerance = 0.001 + [Math]::Abs($referenceFirst) * 0.0001
        $basisComparisons = @(foreach ($column in $BasisColumns) {
            if ($column -lt 0 -or $column -ge $columns) { throw "Basis column $column outside $tensor width $columns" }
            $basisOutput = @(& $cliPath probe row --model $modelPath --name $tensor --row 0 --column $column --budget-mib 1)
            if ($LASTEXITCODE -ne 0 -or $basisOutput.Count -ne 1 -or
                $basisOutput[0] -notmatch "dot of basis column $column (?<value>-?\d+(?:\.\d+)?)") {
                throw "Rend basis probe failed for $tensor column $column"
            }
            $actual = [double]::Parse($Matches.value, [Globalization.CultureInfo]::InvariantCulture)
            $expected = [double]$decodedRow[$column]
            $delta = [Math]::Abs($actual - $expected)
            $basisTolerance = 0.000001 + [Math]::Abs($expected) * 0.0001
            [pscustomobject]@{
                column = $column
                reference = $expected
                rend = $actual
                absolute_difference = $delta
                tolerance = $basisTolerance
                pass = $delta -le $basisTolerance
            }
        })
        $fullRowComparison = $null
        if ($FullRow) {
            $rowOutput = @(& $cliPath probe row-values --model $modelPath --name $tensor --row 0 --budget-mib 1)
            if ($LASTEXITCODE -ne 0 -or $rowOutput.Count -ne 1) { throw "Rend full-row probe failed for $tensor" }
            [double[]]$rendValues = ConvertFrom-Json -InputObject $rowOutput[0] -NoEnumerate
            if ($rendValues.Count -ne $decodedRow.Count) { throw "Rend full-row width disagrees for $tensor" }
            $maxDifference = [double]0
            $failures = 0
            for ($position = 0; $position -lt $rendValues.Count; $position++) {
                $expected = [double]$decodedRow[$position]
                $differenceAtPosition = [Math]::Abs($rendValues[$position] - $expected)
                $maxDifference = [Math]::Max($maxDifference, $differenceAtPosition)
                $allowed = 0.000001 + [Math]::Abs($expected) * 0.0001
                if ($differenceAtPosition -gt $allowed) { $failures++ }
            }
            $fullRowComparison = [pscustomobject]@{
                elements = $rendValues.Count
                max_absolute_difference = $maxDifference
                failing_elements = $failures
                pass = $failures -eq 0
            }
        }
        [pscustomobject]@{
            tensor = $tensor
            ggml_type = $ggmlType
            ggml_name = [Runtime.InteropServices.Marshal]::PtrToStringAnsi($traits.Name)
            dimensions = @($columns, $rows)
            row_encoded_bytes = $referenceRowBytes
            reference_first_row_dot_ones = $referenceFirst
            rend_first_row_dot_ones = $rendFirst
            absolute_difference = $difference
            tolerance = $tolerance
            basis_comparisons = @($basisComparisons)
            full_row_comparison = $fullRowComparison
            pass = $difference -le $tolerance -and
                @($basisComparisons | Where-Object { -not $_.pass }).Count -eq 0 -and
                ($null -eq $fullRowComparison -or $fullRowComparison.pass)
            rend_output = $probe[0]
        }
    }
    $result = [ordered]@{
        method = 'Pinned ggml b11160 to_float on one encoded row vs Rend first row dot of ones; no full decode, performance or memory claim'
        model = $modelPath
        engine_dll = $dllPath
        engine_dll_sha256 = $dllHash
        comparisons = @($records)
    }
    $result | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath $Output
    if (@($records | Where-Object { -not $_.pass }).Count -ne 0) {
        throw "Quant row mismatch; see $Output"
    }
    Get-Content -LiteralPath $Output
} finally {
    $modelStream.Dispose()
    # Keep ggml loaded until this PowerShell process exits. Unloading and
    # reloading it in one host triggered its native global-state assertion.
}
