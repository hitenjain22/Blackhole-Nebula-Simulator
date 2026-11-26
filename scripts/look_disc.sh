# Round 8 crisp disc stills at full 1920 px (Hiten 2026-11-24: "more put together and crisp"):
# the loop shot (spin 0.9, its colours and galaxy sky) with today's particle disc ("now") vs
# the surface disc, soft and solid, at 88 s and 93 s. Run from a frozen copy:
#   zsh scripts/look_disc.sh <frozen copy dir>
F=$1
R="/Users/hitenjain/Desktop/Blackhole Nebula Simulator"
cd $F
C='[disc]\ntemperature = 0.5\nstripes = 0.5\nt_stripes = 0.1\nmode = "surface"\nfine_rings = 0.3'
PYTHONPATH=$F/src "$R/.venv/bin/python" scripts/look_variants.py 2112,2232 1920 disc1 --shot=configs/shots/full_story_loop.toml "surface_soft:${C}\ntau = 0.4" "surface_solid:${C}\ntau = 1.2"
