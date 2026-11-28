# Round bd4 (Hiten 2026-11-27 on bd3: likes the bright cloud; "will the nebula look better and
# bigger, and ... match the gas cloud a bit better in terms of color and glow from when it is
# coming out of it"): a bigger cloud (size 42, centre az 20, elev -5) and a whiter glow (knot)
# where the wake leaves it, just behind the blob's start (az 45, elev -14.5). Frames 0 / 5 /
# 12 s, 1280 px: now (bd3 cloud5) vs the big cloud with the knot at brightness 5 and 3.
# Run from a frozen copy: zsh scripts/look_backdrop3.sh <dir>
F=$1
R="/Users/hitenjain/Desktop/Blackhole Nebula Simulator"
BD='[stars]\nbackdrop_centre = [20.0, -5.0]\nbackdrop_size = 42.0\nbackdrop_aspect = 0.55\nbackdrop_trail = [[45.0, -14.5], [85.0, -24.0]]\nbackdrop_knot = 2.0\nbackdrop_knot_width = 2.5'
cd $F
PYTHONPATH=$F/src "$R/.venv/bin/python" scripts/look_variants.py 0,120,288 1280 bd4 --strip --shot=configs/shots/full_story_loop.toml \
  "big_b5:$BD\nbackdrop_brightness = 5.0" \
  "big_b3:$BD\nbackdrop_brightness = 3.0"
