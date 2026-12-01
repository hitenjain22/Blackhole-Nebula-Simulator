#!/bin/bash
# power the VM off 10 min after the R7 script ends (unless ~/HOLD_R7 exists)
P=$(cat ~/runs_ph/R7_spin30_mach2_100k/script.pid)
while kill -0 $P 2>/dev/null; do sleep 60; done
sleep 600
[ -f ~/HOLD_R7 ] || sudo shutdown -h now
