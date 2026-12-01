#!/bin/bash
# Tilt check before the production run (DECISIONS 2026-11-29: spin a 0.9 tilted 30 deg; Mach 2):
# 10k Phantom trials, no spin vs tilt 30, apocentre to day 110 (past the crash), R6.1_100k_ph_b
# physics, spin build ~/phantom_spin. NEW folder (rule 8).
set -e
W=~/spin_work; R=~/runs_ph/N4_tilt_trials_10k; mkdir $R
for c in tilt0 tilt30; do
  mkdir $R/$c; cd $R/$c; cp ~/phantom_spin/bin/phantom .
  (cd ~/nebula && ~/.local/bin/uv run -q --with sarracen --with scikit-learn python scripts/phantom_ic.py \
     $R/$c/base10k_00000.tmp ~/bench_spin/start_00600 n=10000 radius=60 turb_mach=2 turb_seed=1) > ic.out 2>&1
  sed -e 's/^\( *logfile =\).*/\1 trial01.log/' -e 's/^\( *dumpfile =\).*/\1 base10k_00000.tmp/' \
      -e 's/^\( *tmax =\).*/\1 449000./' -e 's/^\( *dtmax =\).*/\1 1020./' -e 's/^\( *nfulldump =\).*/\1 1/' \
      ~/runs_ph/R6.1_100k_ph_b/cloud.in > cloud.in
  if [ $c = tilt30 ]; then printf '       nebula_spin_a = 0.900\n    nebula_spin_tilt = 30.\n     nebula_spin_phi = 0.\n' >> cloud.in; fi
  python3 -c "import json,datetime,subprocess; c=lambda s: subprocess.run(s,shell=True,capture_output=True,text=True).stdout.strip(); json.dump({'name':'N4_tilt_trials_10k/$c','purpose':'spin tilt vs crash timing (DECISIONS 2026-11-29)','engine':'Phantom 0855f82 + nebula_phantom.patch (spin)','patch_md5':c('md5sum $W/nebula_phantom.patch').split()[0],'phantom_binary_md5':c('md5sum phantom').split()[0],'nebula_git_commit':c('cd ~/nebula && git rev-parse HEAD'),'ic':'scripts/phantom_ic.py n=10000 radius=60 turb_mach=2 turb_seed=1','input':'cloud.in (R6.1_100k_ph_b; tmax 449000 = day 110; dtmax 1020)','omp_threads':8,'start_utc':datetime.datetime.now(datetime.UTC).isoformat()},open('manifest.json','w'),indent=1)"
  s=$(date +%s); OMP_NUM_THREADS=8 ./phantom cloud.in > run.out 2>&1 || true
  echo "$c wall $(( $(date +%s)-s )) s dumps $(ls base10k_0* | wc -l)" | tee -a $W/tilt_results.txt
done
cd ~/nebula && ~/.local/bin/uv run -q --with sarracen --with scikit-learn --with matplotlib python -I $W/tilt_compare.py $R $W/tilt_compare.png | tee -a $W/tilt_results.txt
echo TILTDONE >> $W/tilt_results.txt
