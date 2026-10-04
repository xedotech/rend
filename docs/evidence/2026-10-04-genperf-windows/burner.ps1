# One busy loop. Started once per logical CPU to saturate the scheduler for
# the OFF/ON priority comparison. Killed by the runner when done.
while ($true) {}
