# Windows installer: default per-user install, Proof, uninstall (2026-10-04)

Same 8 GB Windows 11 build PC as the other desktop evidence; not a clean host. Installer: `dist/installers/Rend_0.1.0_x64-setup.exe` built by `scripts/build-installer.sh`, sha256 `217b75528f7137483ca0b35de56ccd4427ab73eadcd3e97fb7b95a5b2bd6ac2b`, unsigned (`Get-AuthenticodeSignature`: NotSigned).

This run complements [2026-10-04-installer-windows](../2026-10-04-installer-windows/README.md), which installed to a temporary folder. Here the installer ran with only `/S`, so it used its default per-user location, `%LOCALAPPDATA%\Rend`. The two runs overlapped by about a minute on this PC (01:44–01:46).

| # | Step | Result |
| --- | --- | --- |
| 1 | Read the generated `installer.nsi` | Default per-user folder is `%LOCALAPPDATA%\Rend`, which is also where Rend keeps `models\` and `engine\`. The uninstaller deletes only `Rend.exe`, `rend-cli.exe` and `uninstall.exe`, then removes the folder only if empty (`RMDir` without `/r`). Its optional "delete app data" box removes `%APPDATA%\dev.rend.desktop` and `%LOCALAPPDATA%\dev.rend.desktop` (the web view's data), never `Rend\models`. |
| 2 | `Rend_0.1.0_x64-setup.exe /S` | Exit 0. `Rend.exe` (10,502,656 B), `rend-cli.exe` (655,872 B) and `uninstall.exe` beside the existing `models\` and `engine\`; an Apps & features entry "Rend 0.1.0", publisher Rend |
| 3 | Start the installed `Rend.exe`, run Proof at 16 MiB through UI Automation | Fit, enforced by Windows, whole-process peak 10 MiB, answer " Paris, and it" ([01](01-installed-app-proof-16mib.png)). This exercises the bundled `rend-cli.exe` sidecar. |
| 4 | `uninstall.exe /S` | `Rend.exe`, `rend-cli.exe` and `uninstall.exe` removed; the Apps & features entry removed; `models\qwen2.5-0.5b-instruct-q3_k_m.gguf` (432,041,824 B) and `engine\` kept |

**Leftover shortcuts.** Afterwards a Start menu and a Desktop `Rend.lnk` remained, both pointing at `%TEMP%\rend-install\Rend.exe`, the other run's folder. That run installed through the 8.3 short path (`THISPC~1`); the uninstaller compares each shortcut's target with its own folder as text, so it did not recognise them. Installs through a normal path are not affected. Because the runs overlapped, this run's own shortcut creation and removal could not be confirmed separately.

Not covered: an interactive install, a clean host, SmartScreen on an unsigned download, upgrade over an existing install.
