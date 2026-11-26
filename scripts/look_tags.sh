# N4 colour tags carried with the gas (Hiten 2026-11-24: colours "stretching and moving
# around"): the loop shot with its space-pattern colours ("now") vs tags = 1, at 24 s (the
# stream) and 88 s (the torus). Run from a frozen copy: zsh scripts/look_tags.sh <frozen dir>
F=$1
R="/Users/hitenjain/Desktop/Blackhole Nebula Simulator"
cd $F
PYTHONPATH=$F/src "$R/.venv/bin/python" scripts/look_variants.py 575,2112 640 tags1 --strip --shot=configs/shots/full_story_loop.toml "tags_scale60:[nebula]\ntags = 1\ntag_scale = 60.0" "tags_scale25:[nebula]\ntags = 1\ntag_scale = 25.0"
