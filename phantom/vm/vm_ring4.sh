#!/bin/bash
# torque tally check: the spin ring with half the time step (orbfac 0.005 vs 0.01), NEW folder
set -e; trap "echo RING4FAIL" ERR
W=~/spin_work; R=~/runs_ph/spin_ring_check4_halfdt; mkdir -p $R/spin; cd $R/spin
cp ~/phantom_spin/bin/phantom .
cp ~/runs_ph/spin_ring_check3/spin/ring_00000 .
sed -e 's/^\( *orbfac =\).*/\1 0.005/' -e 's/^\( *dumpfile =\).*/\1 ring_00000/' ~/runs_ph/spin_ring_check3/spin/ring.in > ring.in
grep -E "orbfac|nebula_spin|tmax" ring.in
OMP_NUM_THREADS=8 ./phantom ring.in > run.out 2>&1 || true
cd ~/nebula && ~/.local/bin/uv run -q --with sarracen --with scikit-learn python $W/ring_check.py $R/spin ~/runs_ph/spin_ring_check3/nospin $W/ring_halfdt.npz > $W/ring4.out 2>&1
~/.local/bin/uv run -q --no-project --with numpy python - <<PY
import numpy as np
a=np.load("$W/phantom_spin_ring.npz"); b=np.load("$W/ring_halfdt.npz")
print("dt   :", a["lledger_spin"][::5])
print("dt/2 :", b["lledger_spin"][::5])
print("ratio at end", a["lledger_spin"][-1]/b["lledger_spin"][-1])
PY
echo RING4DONE
