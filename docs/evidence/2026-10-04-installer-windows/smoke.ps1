# Silent install / launch / uninstall smoke for the locally built NSIS installer.
# Mirrors .github/workflows/platform-ci.yml "Install, launch and uninstall on
# Windows", adjusted for this PC: space-free install dir under C:\Users\Public
# (NSIS /D= must be the last argument and unquoted; an 8.3-aliased dir leaves
# .lnk shortcuts behind on uninstall), isolated profile via REND_STATE_FILE,
# uninstall-registry and shortcut checks, window-only screenshot.
$ErrorActionPreference = 'Continue'
$evidence = $PSScriptRoot
Start-Transcript -Path (Join-Path $evidence 'smoke.log') -Force | Out-Null

$failures = @()
function Check($cond, $msg) {
  if ($cond) { Write-Output "  PASS: $msg" } else { Write-Output "  FAIL: $msg"; $script:failures += $msg }
}

$repo = Split-Path (Split-Path (Split-Path $evidence -Parent) -Parent) -Parent
$setup = Join-Path $repo 'dist\installers\Rend_0.1.0_x64-setup.exe'
Write-Output "setup: $setup"
Get-Item $setup | Select-Object Length, LastWriteTime | Format-List
"SHA256: " + (Get-FileHash $setup -Algorithm SHA256).Hash

# --- install dir: long space-free path, must not exist before install ---
# (an 8.3 aliased dir makes Tauri's NSIS uninstaller leave .lnk shortcuts
# behind: it compares each shortcut's target to "$INSTDIR\Rend.exe" as text
# and the shell reports the long path)
$dir = 'C:\Users\Public\rend-install'
Write-Output "install dir: $dir"
if (Test-Path -LiteralPath $dir) {
  Write-Output "  pre-existing dir found; removing for a clean install"
  Remove-Item -LiteralPath $dir -Recurse -Force
}
Check(-not (Test-Path -LiteralPath $dir)) 'install dir absent before install'

# --- isolated app profile ---
$stateDir = 'C:\Users\Public\rend-install-state'
New-Item -ItemType Directory -Force $stateDir | Out-Null
$env:REND_STATE_FILE = Join-Path $stateDir 'state.json'
Write-Output "REND_STATE_FILE: $env:REND_STATE_FILE"

# --- step 1: silent install ---
Write-Output "`n=== step 1: $setup /S /D=$dir"
$p = Start-Process $setup -ArgumentList '/S', "/D=$dir" -Wait -PassThru
Write-Output "installer exit code: $($p.ExitCode)"
Check($p.ExitCode -eq 0) 'installer exited 0'
Check(Test-Path -LiteralPath $dir) 'install dir created'

# --- step 2: installed files ---
Write-Output "`n=== step 2: files in $dir"
$names = @(Get-ChildItem -LiteralPath $dir -File | ForEach-Object Name)
Get-ChildItem -LiteralPath $dir | Select-Object Name, Length | Format-Table -AutoSize | Out-String | Write-Output
foreach ($n in 'Rend.exe', 'rend-cli.exe', 'uninstall.exe') {
  Check($names -ccontains $n) "$n present"
}
Check($names -cnotcontains 'rend.exe') 'rend.exe (lowercase) absent'

# --- step 3: rend-cli ---
Write-Output "`n=== step 3a: rend-cli.exe help"
& (Join-Path $dir 'rend-cli.exe') help
Write-Output "help exit code: $LASTEXITCODE"
Check($LASTEXITCODE -eq 0) 'rend-cli.exe help exit 0'
Write-Output "`n=== step 3b: rend-cli.exe proof capacity --plane vram --json"
& (Join-Path $dir 'rend-cli.exe') proof capacity --plane vram --json
Write-Output "proof vram exit code: $LASTEXITCODE (recorded, not asserted)"

# --- step 4: uninstall registry entry (record only) ---
Write-Output "`n=== step 4: HKCU uninstall entries matching 'Rend'"
$reg = Get-ChildItem 'HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall' |
  ForEach-Object { Get-ItemProperty $_.PSPath } |
  Where-Object { $_.DisplayName -like '*Rend*' }
$reg | Select-Object PSChildName, DisplayName, DisplayVersion, InstallLocation, UninstallString |
  Format-List | Out-String | Write-Output
Write-Output "matching entries: $(@($reg).Count) (recorded, not asserted)"

# --- step 4b: Start-menu / Desktop shortcuts point at the install dir ---
Write-Output "`n=== step 4b: Rend.lnk shortcuts"
$wsh = New-Object -ComObject WScript.Shell
$lnkPaths = @(
  (Join-Path ([Environment]::GetFolderPath('Programs')) 'Rend.lnk'),
  (Join-Path ([Environment]::GetFolderPath('Desktop')) 'Rend.lnk')
)
$expectedTarget = Join-Path $dir 'Rend.exe'
foreach ($lnk in $lnkPaths) {
  if (Test-Path -LiteralPath $lnk) {
    $target = $wsh.CreateShortcut($lnk).TargetPath
    Write-Output "  $lnk -> $target"
    Check($target -ieq $expectedTarget) "shortcut $lnk targets $expectedTarget"
  } else {
    Write-Output "  $lnk : absent (recorded, not asserted)"
  }
}

# --- step 5: launch + window-only screenshot ---
Write-Output "`n=== step 5: launch Rend.exe"
$app = Start-Process (Join-Path $dir 'Rend.exe') -PassThru
Start-Sleep -Seconds 8
Write-Output "pid $($app.Id), HasExited=$($app.HasExited)"
Check(-not $app.HasExited) 'Rend.exe still running after 8 s'

$png = Join-Path $evidence '01-installed-app.png'
try {
  Add-Type -AssemblyName System.Drawing
  Add-Type -TypeDefinition @"
using System;
using System.Runtime.InteropServices;
public class RendWin32 {
  [DllImport("user32.dll")] public static extern bool GetWindowRect(IntPtr hWnd, out RECT r);
  [DllImport("user32.dll")] public static extern bool SetForegroundWindow(IntPtr hWnd);
  [DllImport("user32.dll")] public static extern IntPtr GetForegroundWindow();
  [DllImport("user32.dll")] public static extern bool PrintWindow(IntPtr hWnd, IntPtr hdcBlt, uint nFlags);
  [DllImport("dwmapi.dll")] public static extern int DwmGetWindowAttribute(IntPtr hWnd, int attr, out RECT r, int size);
  public struct RECT { public int Left, Top, Right, Bottom; }
}
"@
  # MainWindowHandle is cached by Process; refresh until the window exists
  $hwnd = [IntPtr]::Zero
  for ($i = 0; $i -lt 20 -and $hwnd -eq [IntPtr]::Zero; $i++) {
    $app.Refresh()
    $hwnd = $app.MainWindowHandle
    if ($hwnd -eq [IntPtr]::Zero) { Start-Sleep -Milliseconds 500 }
  }
  Write-Output "MainWindowHandle: $hwnd"
  if ($hwnd -eq [IntPtr]::Zero) { throw 'no main window handle after waiting' }
  [RendWin32]::SetForegroundWindow($hwnd) | Out-Null
  Start-Sleep -Seconds 1
  # DWMWA_EXTENDED_FRAME_BOUNDS (9): the visible frame, excluding the
  # invisible resize/shadow borders GetWindowRect includes on this window
  $r = New-Object RendWin32+RECT
  $hr = [RendWin32]::DwmGetWindowAttribute($hwnd, 9, [ref]$r, [Runtime.InteropServices.Marshal]::SizeOf([type][RendWin32+RECT]))
  if ($hr -ne 0) {
    Write-Output "DwmGetWindowAttribute failed (hr=$hr); using GetWindowRect"
    [RendWin32]::GetWindowRect($hwnd, [ref]$r) | Out-Null
  }
  $w = $r.Right - $r.Left; $h = $r.Bottom - $r.Top
  Write-Output "window rect: $($r.Left),$($r.Top) ${w}x${h}"
  if ($w -le 0 -or $h -le 0) { throw 'empty window rect' }

  # preferred: PrintWindow with PW_RENDERFULLCONTENT (2) so WebView2 draws itself
  $method = $null
  $bmp = New-Object System.Drawing.Bitmap $w, $h
  $g = [System.Drawing.Graphics]::FromImage($bmp)
  $hdc = $g.GetHdc()
  $ok = [RendWin32]::PrintWindow($hwnd, $hdc, 2)
  $g.ReleaseHdc($hdc)
  $g.Dispose()
  if ($ok) {
    $method = 'PrintWindow(PW_RENDERFULLCONTENT)'
  } elseif ([RendWin32]::GetForegroundWindow() -eq $hwnd) {
    Write-Output "PrintWindow failed; hwnd IS the foreground window -> CopyFromScreen fallback"
    $bmp.Dispose()
    $bmp = New-Object System.Drawing.Bitmap $w, $h
    $g = [System.Drawing.Graphics]::FromImage($bmp)
    $g.CopyFromScreen($r.Left, $r.Top, 0, 0, (New-Object System.Drawing.Size $w, $h))
    $g.Dispose()
    $method = 'CopyFromScreen (foreground verified)'
  } else {
    Write-Output "PrintWindow failed and hwnd is NOT foreground (foreground=$(  [RendWin32]::GetForegroundWindow())) -> no usable capture"
    $bmp.Dispose()
    $bmp = $null
  }
  if ($bmp) {
    $bmp.Save($png, [System.Drawing.Imaging.ImageFormat]::Png)
    $bmp.Dispose()
    Write-Output "screenshot saved via $method : $png"
  } else {
    Write-Output "no usable window capture; no PNG written"
  }
} catch {
  Write-Output "screenshot skipped: $_"
}

# --- step 6: stop app ---
Write-Output "`n=== step 6: stop Rend.exe"
Stop-Process -Id $app.Id -Force
Start-Sleep -Seconds 2
Check((Get-Process -Id $app.Id -ErrorAction SilentlyContinue) -eq $null) 'Rend.exe stopped'

# --- step 7: silent uninstall ---
Write-Output "`n=== step 7: uninstall.exe /S"
$u = Start-Process (Join-Path $dir 'uninstall.exe') -ArgumentList '/S' -Wait -PassThru
Write-Output "uninstaller exit code: $($u.ExitCode)"
Start-Sleep -Seconds 5
Check(-not (Test-Path (Join-Path $dir 'Rend.exe'))) 'Rend.exe removed by uninstall'
if (Test-Path -LiteralPath $dir) {
  Write-Output "remaining files in ${dir}:"
  Get-ChildItem -LiteralPath $dir -Recurse | Select-Object FullName, Length | Format-Table -AutoSize | Out-String | Write-Output
} else {
  Write-Output "install dir fully removed"
}
$regAfter = Get-ChildItem 'HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall' |
  ForEach-Object { Get-ItemProperty $_.PSPath } |
  Where-Object { $_.DisplayName -like '*Rend*' }
Write-Output "matching uninstall entries after uninstall: $(@($regAfter).Count) (recorded, not asserted)"
$regAfter | Select-Object PSChildName, DisplayName, UninstallString | Format-List | Out-String | Write-Output

# --- step 7b: shortcuts must be gone too (user-visible leftovers) ---
Write-Output "`n=== step 7b: Rend.lnk shortcuts after uninstall"
foreach ($lnk in $lnkPaths) {
  if (Test-Path -LiteralPath $lnk) {
    Write-Output "  leftover: $lnk -> $($wsh.CreateShortcut($lnk).TargetPath)"
  }
  Check(-not (Test-Path -LiteralPath $lnk)) "shortcut $lnk removed by uninstall"
}

# --- cleanup ---
Write-Output "`n=== cleanup"
$left = Get-Process -ErrorAction SilentlyContinue |
  Where-Object { $_.Path -and $_.Path.StartsWith($dir, [StringComparison]::OrdinalIgnoreCase) }
$left | ForEach-Object { Write-Output "killing leftover: $($_.ProcessName) pid $($_.Id)"; Stop-Process -Id $_.Id -Force }
Remove-Item -LiteralPath $stateDir -Recurse -Force -ErrorAction SilentlyContinue
Write-Output "state dir removed: $(-not (Test-Path -LiteralPath $stateDir))"

Write-Output "`nSMOKE_RESULT: $(if ($failures.Count -eq 0) { 'PASS' } else { 'FAIL - ' + ($failures -join '; ') })"
Stop-Transcript | Out-Null
exit $(if ($failures.Count -eq 0) { 0 } else { 1 })
