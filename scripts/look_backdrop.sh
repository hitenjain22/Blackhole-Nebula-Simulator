# The painted backdrop nebula (render/backdrop.py; Hiten 2026-11-27 "lets do the painted one"):
# the loop shot at 5 s (wide opening), 24 s (stream pass), 88 s (ring) and 100 s (side-on through
# the plane), 1280 px: now (no backdrop) vs backdrop at brightness 2 (default) vs 5.
# Run from a frozen copy: zsh scripts/look_backdrop.sh <frozen dir>
F=$1
R="/Users/hitenjain/Desktop/Blackhole Nebula Simulator"
cd $F
PYTHONPATH=$F/src "$R/.venv/bin/python" scripts/look_variants.py 120,575,2112,2400 1280 bd1 --strip --shot=configs/shots/full_story_loop.toml \
  "backdrop2:[stars]\nbackdrop = \"nebula\"\nbackdrop_brightness = 2.0" \
  "backdrop5:[stars]\nbackdrop = \"nebula\"\nbackdrop_brightness = 5.0"
