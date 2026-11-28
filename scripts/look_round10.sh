# Round 10 (Hiten 2026-11-27: disc "all one thing, not too close to the hole, but not far where
# it looks wack"; "a tad bit less hazy"; end upside down zooming out). Frames 88 / 100 / 103.5 /
# 112 s at 1280 px: now (disc ends by r 32) vs the disc joined to the ring again (taper 35-50)
# with the camera fade (near_fade 25), inner edge at the ISCO (6) or at 10; then three haze cuts
# on the joined disc. Run from a frozen copy: zsh scripts/look_round10.sh <frozen dir>
F=$1
R="/Users/hitenjain/Desktop/Blackhole Nebula Simulator"
DISC='[disc]\ntemperature = 0.5\ndensity = 0.0067\nstripes = 0.15\nt_stripes = 0.03\nmode = "surface"\ntau = 1.2\nfine_rings = 0.05\ntaper = [35.0, 50.0]'
cd $F
PYTHONPATH=$F/src "$R/.venv/bin/python" scripts/look_variants.py 2112,2400,2484,2688 1280 r10 --strip --shot=configs/shots/full_story_loop.toml \
  "joined:$DISC\n[nebula]\nnear_fade = 25.0" \
  "joined_rin10:$DISC\nr_in = 10.0\n[nebula]\nnear_fade = 25.0" \
  "haze_1e-9:$DISC\n[nebula]\nnear_fade = 25.0\nhaze_cut = 1e-9" \
  "haze_1e-8:$DISC\n[nebula]\nnear_fade = 25.0\nhaze_cut = 1e-8" \
  "haze_1e-7:$DISC\n[nebula]\nnear_fade = 25.0\nhaze_cut = 1e-7"
