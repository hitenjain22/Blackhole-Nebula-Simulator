#!/bin/bash
# R7: the new story run (DECISIONS 2026-11-29/30): 100k cloud, radius 60, turbulence Mach 2 (seed 1),
# spin a = 0.9 tilted 30 deg (option A: GN + Lense-Thirring + quadrupole), the story's stages:
#   S1 day 0-94.4      dumps every 2048 (0.5 day)  R6.1_100k_ph_b physics (beta 230, r_acc 4)
#   S2 day 94.4-103.9  dumps every 64 (dense, the pass and crash; as dense_P188)
#   S3 day 103.9-236   dumps every 2048
#   S4 day 236-316.3   fast cooling (beta 1), r_acc 15, orbfac 0.01, binlim 2 (as R6.6)
# Each stage restarts from the last dump (Phantom rewrites cloud.in's dumpfile at the end).
# Stops (no next stage) if a stage does not reach its end time or disk < 1 GB.
R=~/runs_ph/R7_spin30_mach2_100k
cd $R
log() { echo "[$(date -u +%FT%TZ)] $*" | tee -a $R/stages.log; }
stage() {  # name tmax dtmax beta acc orbfac binlim
  local name=$1 tmax=$2 dtmax=$3 beta=$4 acc=$5 orb=$6 bl=$7
  if [ $(df --output=avail -k ~ | tail -1) -lt 1000000 ]; then log "$name: disk < 1 GB, stopping"; return 1; fi
  sed -i -e "s/^\( *tmax =\).*/\1 $tmax/" -e "s/^\( *dtmax =\).*/\1 $dtmax/" \
         -e "s/^\( *beta_cool =\).*/\1 $beta/" -e "s/^\( *accradius1 =\).*/\1 $acc/" \
         -e "s/^\( *accradius1_hard =\).*/\1 $acc/" -e "s/^\( *orbfac =\).*/\1 $orb/" \
         -e "s/^\( *nebula_binlim =\).*/\1 $bl/" cloud.in
  log "$name: start from $(grep dumpfile cloud.in | awk '{print $3}') to t = $tmax (dtmax $dtmax, beta $beta, r_acc $acc)"
  OMP_NUM_THREADS=8 ./phantom cloud.in >> run.out 2>&1
  local st=$? last=$(ls main100k_0* | tail -1)
  local t=$(~/.local/bin/uv run -q --no-project --with sarracen --with scikit-learn python -c "import sarracen; d=sarracen.read_phantom('$last'); s=d[0] if isinstance(d,tuple) else d; print(s.params['time'])")
  log "$name: exit $st, last dump $last at t = $t"
  python3 -c "import sys; sys.exit(0 if abs($t - $tmax) < 1.0 else 1)" || { log "$name: did not reach tmax, stopping"; return 1; }
}
stage S1 385024. 2048. 230. 4. 0.005 1 && \
stage S2 423936. 64. 230. 4. 0.005 1 && \
stage S3 962560. 2048. 230. 4. 0.005 1 && \
stage S4 1290240. 2048. 1. 15. 0.01 2 && log "R7 DONE"
python3 -c "import json,datetime; m=json.load(open('manifest.json')); m['end_utc']=datetime.datetime.now(datetime.UTC).isoformat(); json.dump(m,open('manifest.json','w'),indent=1)"
log "R7 script finished"
