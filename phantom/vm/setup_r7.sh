#!/bin/bash
# set up R7 (NEW folder, rule 8) and launch run_r7.sh + the power-off watcher
set -e
W=~/spin_work; R=~/runs_ph/R7_spin30_mach2_100k
mkdir $R; cd $R
cp ~/phantom_spin/bin/phantom .
(cd ~/nebula && ~/.local/bin/uv run -q --with sarracen --with scikit-learn python scripts/phantom_ic.py \
   $R/main100k_00000.tmp ~/bench_spin/start_00600 n=100000 radius=60 turb_mach=2 turb_seed=1) > ic.out 2>&1
cat ic.out
sed -e 's/^\( *logfile =\).*/\1 r7_01.log/' -e 's/^\( *dumpfile =\).*/\1 main100k_00000.tmp/' \
    -e 's/^\( *nfulldump =\).*/\1 1/' ~/runs_ph/R6.1_100k_ph_b/cloud.in > cloud.in
grep -q nebula_binlim cloud.in || printf '       nebula_binlim =           1\n' >> cloud.in
printf '       nebula_spin_a = 0.900\n    nebula_spin_tilt = 30.\n     nebula_spin_phi = 0.\n' >> cloud.in
cp $W/run_r7.sh $W/off_after_r7.sh .
python3 - <<PY
import json, datetime, platform, subprocess
c = lambda s: subprocess.run(s, shell=True, capture_output=True, text=True).stdout.strip()
json.dump({"name": "R7_spin30_mach2_100k",
  "purpose": "new story run: turbulent cloud (Mach 2) + spin a 0.9 tilted 30 deg (DECISIONS 2026-11-29/30)",
  "engine": "Phantom 0855f82ff5f0891b3446f6c58abee61eb5210d36 + phantom/nebula_phantom.patch (spin)",
  "patch_md5": c("md5sum $W/nebula_phantom.patch").split()[0], "phantom_binary_md5": c("md5sum phantom").split()[0],
  "nebula_git_commit": c("cd ~/nebula && git rev-parse HEAD"),
  "ic": "scripts/phantom_ic.py n=100000 radius=60 turb_mach=2 turb_seed=1 (template ~/bench_spin/start_00600)",
  "input": "cloud.in (R6.1_100k_ph_b + nebula_spin_a 0.9, tilt 30, phi 0); stages in run_r7.sh",
  "seed": "glass carving None (deterministic); turbulence seed 1", "omp_threads": 8,
  "machine": c("hostname") + ", " + platform.platform(), "start_utc": datetime.datetime.now(datetime.UTC).isoformat()},
  open("manifest.json", "w"), indent=1)
PY
nohup ./run_r7.sh > script.out 2>&1 < /dev/null &
echo $! > script.pid
nohup ./off_after_r7.sh > off.out 2>&1 < /dev/null &
echo "launched pid $(cat script.pid)"
