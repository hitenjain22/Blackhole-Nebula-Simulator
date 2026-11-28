# Round edge1 (Hiten 2026-11-27 ~21:00): tip1's 3rd column (pinker) chosen; the blob should come
# off the cloud's EDGE, not sit mid-arm: the wake now ends at the blob's start (in the shot);
# and its glow a tad lower until it stretches out. Versions: the knot glow at 0.75 / 0.4 (less
# white) / 0.4 plus the gas a third dimmer at first (line gain 2 -> 3 by 12 s).
# Frames 0 / 2.5 / 5 / 10 / 15 s. Run from a code folder: bash scripts/look_edge1.sh [WIDTH]
W=${1:-1280}
uv run python scripts/look_variants.py 0,60,120,240,360 $W edge1 --shot=configs/shots/full_story_loop.toml --strip \
  "glow_0.75:[stars]\nbackdrop_knot = 0.75" \
  "glow_0.4:[stars]\nbackdrop_knot = 0.4\nbackdrop_knot_white = 0.3" \
  "glow_0.4_dimblob:[stars]\nbackdrop_knot = 0.4\nbackdrop_knot_white = 0.3\n[[nebula_keys]]\nt = 0.0\nsaturation = 0.8\ndrama = 0.25\nblue = 0.0\nscatter = 0.2\nbloom = 0.04\nteal_share = 0.05\no3_teal = 1.0\ngain = 2.0\n[[nebula_keys]]\nt = 12.0\ngain = 3.0\n[[nebula_keys]]\nt = 30.0\nsaturation = 0.8\ndrama = 0.2\nblue = 0.0\nteal_share = 0.05\no3_teal = 1.0\n[[nebula_keys]]\nt = 60.0\nsaturation = 0.7\ndrama = 0.15\nblue = 0.15\nscatter = 0.15\nbloom = 0.04\npunchy = 0.0\ngain = 3.0\ndust = 0.6\nteal_share = 0.2\no3_teal = 2.0\n[[nebula_keys]]\nt = 88.0\nsaturation = 1.1\ndrama = 0.1\nblue = 0.15\nscatter = 0.0\nbloom = 0.01\npunchy = 0.35\ngain = 6.0\ndust = 0.3\n[[nebula_keys]]\nt = 104.0\nsaturation = 1.05\ndrama = 0.05\nblue = 0.45\nscatter = 0.0\nbloom = 0.01\npunchy = 0.35\n[[nebula_keys]]\nt = 112.0\nsaturation = 0.85\ndrama = 0.0\nblue = 0.95\nscatter = 0.0\nbloom = 0.01\npunchy = 0.35\n"
