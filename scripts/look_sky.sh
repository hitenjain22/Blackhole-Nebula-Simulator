# Sky stills at full 1920 px (Hiten 2026-11-24): the milestone sky ("now": classic band,
# 150,000 stars) beside the galaxy band with 175,000 stars, at 10 s and 93 s (band in view in
# the milestone at 1:33). Run from a frozen copy: zsh scripts/look_sky.sh <frozen copy dir>
F=$1
R="/Users/hitenjain/Desktop/Blackhole Nebula Simulator"
cd $F
G='[stars]\nmode = "points"\nn_stars = 175000\nsize_deg = 0.016\ngamma = 0.4\nbrightness = 10.0\nband_exposure = 1.0757394861345457e-04\nband_style = "galaxy"'
PYTHONPATH=$F/src "$R/.venv/bin/python" scripts/look_variants.py 240,2232 1920 sky1 "galaxy_175k:${G}"
