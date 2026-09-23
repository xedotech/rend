# Silent OS Boost

Default OFF. On Linux, an explicit `rend silent-boost start [--watch-dir DIR]` starts a user process that inspects accessible `/proc/*/fd` and maps plus one opt-in directory, capped at 32 files per cycle and 256 MiB per file. CoolScheduler skips a cycle under load or thermal pressure. It calls advisory `posix_fadvise`; it does not alter other process memory, install a driver, or guarantee IO gains. `stop` removes the PID token; the process exits on its next check. Windows daemon is not implemented.

`scripts/silent-boost-ab.sh FILE` alternates independent reader trials with per-file DONTNEED hints. The daemon must be observed on the target machine; OS cache state is not guaranteed. Publish OFF/ON medians, dispersion, file class, and a CPU encode negative control. Do not advertise the historical 2× figures from this source tree.
