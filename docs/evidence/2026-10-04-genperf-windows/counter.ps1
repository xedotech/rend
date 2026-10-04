# Fixed-duration CPU work probe: counts busy-loop iterations for $Seconds and
# reports iterations/second — a direct measure of the CPU share the scheduler
# gave this process. Used OFF (normal) vs ON (above normal) under burners.
param([int]$Seconds = 15)
$i = 0L
$sw = [Diagnostics.Stopwatch]::StartNew()
while ($sw.Elapsed.TotalSeconds -lt $Seconds) { $i++ }
$sw.Stop()
"{0} iterations in {1:N1} s ({2:N0} iter/s)" -f $i, $sw.Elapsed.TotalSeconds, ($i / $sw.Elapsed.TotalSeconds)
