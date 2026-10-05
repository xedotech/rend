# Streams a file end to end through a 1 MiB buffer, discarding the data, and
# prints the measured rate. The reader for the OFF/ON read-ahead comparison —
# it stands in for an app that opens its file.
param([string]$Path)
$sw = [Diagnostics.Stopwatch]::StartNew()
$total = 0L
$buf = New-Object byte[] 1048576
$fs = [IO.File]::OpenRead($Path)
while (($r = $fs.Read($buf, 0, $buf.Length)) -gt 0) { $total += $r }
$fs.Dispose()
$sw.Stop()
$sec = $sw.Elapsed.TotalSeconds
"{0} MiB in {1:N3} s ({2:N0} MiB/s)" -f [math]::Round($total / 1MB, 1), $sec, ($total / 1MB / $sec)
