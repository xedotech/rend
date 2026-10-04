# Reads up to $Cap bytes of unrelated system files through a 1 MiB buffer to
# push the test file out of the OS standby cache before each OFF/ON trial.
# Read-only; nothing is written or deleted.
param([long]$Cap = 8GB)
$script:total = 0L
$buf = New-Object byte[] 1048576
function Walk($d) {
    if ($script:total -ge $Cap) { return }
    try {
        foreach ($p in [IO.Directory]::EnumerateFiles($d)) {
            if ($script:total -ge $Cap) { return }
            try { $fs = [IO.File]::OpenRead($p) } catch { continue }
            try {
                while (($r = $fs.Read($buf, 0, $buf.Length)) -gt 0) {
                    $script:total += $r
                    if ($script:total -ge $Cap) { break }
                }
            } catch {}
            $fs.Dispose()
        }
    } catch {}
    try {
        foreach ($sub in [IO.Directory]::EnumerateDirectories($d)) {
            Walk $sub
            if ($script:total -ge $Cap) { return }
        }
    } catch {}
}
Walk "C:\Windows"
if ($script:total -lt $Cap) { Walk "C:\Program Files" }
"churned {0:N2} GiB" -f ($script:total / 1GB)
