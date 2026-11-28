# The connected backdrop cloud with the wake (Hiten 2026-11-27: "a giant cloud all connected,
# and the gas blob ... looks like its pulling out a chunk of it"): the body beyond the infalling
# blob (az 15, elev -8; the blob starts at az 50, elev -15.6 in the opening), the wake along the
# blob's path toward the hole (az 85, elev -24). Frames 0 / 5 / 12 / 24 / 100 s, 1280 px: now
# (no backdrop) vs brightness 3 vs 5. Run from a frozen copy: zsh scripts/look_backdrop2.sh <dir>
F=$1
R="/Users/hitenjain/Desktop/Blackhole Nebula Simulator"
BD='[stars]\nbackdrop = "nebula"\nbackdrop_centre = [15.0, -8.0]\nbackdrop_size = 30.0\nbackdrop_aspect = 0.5\nbackdrop_angle = 10.0\nbackdrop_trail = [[38.0, -13.0], [85.0, -24.0]]\nbackdrop_trail_width = 3.0'
cd $F
PYTHONPATH=$F/src "$R/.venv/bin/python" scripts/look_variants.py 0,120,288,575,2400 1280 bd3 --strip --shot=configs/shots/full_story_loop.toml \
  "cloud3:$BD\nbackdrop_brightness = 3.0" \
  "cloud5:$BD\nbackdrop_brightness = 5.0"
