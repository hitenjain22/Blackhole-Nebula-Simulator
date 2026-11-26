# Colour arc sheet (Hiten 2026-11-24): the story at 10, 24, 60, 88 and 100 s, "now" (the
# milestone's blue-white look) beside the arc. Base = round 7's D, with smaller colour patches
# (variety_scale 100: at 24 s the lower arm was one big teal block); keys: a bit more colour
# early, gradually bluer, blue-white at the end. Run from a frozen copy:
#   zsh scripts/look_arc.sh <frozen copy dir>
F=$1
R="/Users/hitenjain/Desktop/Blackhole Nebula Simulator"
cd $F
D='[nebula]\ngain = 3.0\ncontinuum_mix = 0.5\nvariety = 1.5\nvariety_scale = 100.0\nvariety_octaves = 3\nn_sat = 3e13\nrecipe = 1\nagx = 1\no3_base = 0.5\no3_teal = 2.0\nteal_share = 0.2\nscatter = 0.2\ndust = 0.6\nalbedo = 0.5\nav_max = 1.0\nbloom = 0.04\nt_fade = 3e4\nfade_power = 3.0'
K='\n[[nebula_keys]]\nt = 0.0\nsaturation = 1.15\ndrama = 0.25\nblue = 0.0\n[[nebula_keys]]\nt = 30.0\nsaturation = 1.1\ndrama = 0.2\nblue = 0.0\n[[nebula_keys]]\nt = 60.0\nsaturation = 1.0\ndrama = 0.15\nblue = 0.15\n[[nebula_keys]]\nt = 88.0\nsaturation = 0.95\ndrama = 0.1\nblue = 0.3\n[[nebula_keys]]\nt = 100.0\nsaturation = 0.9\ndrama = 0.05\nblue = 0.7\n[[nebula_keys]]\nt = 106.0\nsaturation = 0.85\ndrama = 0.0\nblue = 0.95'
# arc2: less veil late in the story (arc1 at 88 / 100 s: the thin haze's scattered light and the
# bloom fogged the whole frame): scatter and bloom keyed down after 60 s
K2='\n[[nebula_keys]]\nt = 0.0\nsaturation = 1.15\ndrama = 0.25\nblue = 0.0\nscatter = 0.2\nbloom = 0.04\n[[nebula_keys]]\nt = 30.0\nsaturation = 1.1\ndrama = 0.2\nblue = 0.0\n[[nebula_keys]]\nt = 60.0\nsaturation = 1.0\ndrama = 0.15\nblue = 0.15\nscatter = 0.15\nbloom = 0.04\n[[nebula_keys]]\nt = 88.0\nsaturation = 0.95\ndrama = 0.1\nblue = 0.3\nscatter = 0.06\nbloom = 0.025\n[[nebula_keys]]\nt = 100.0\nsaturation = 0.9\ndrama = 0.05\nblue = 0.7\nscatter = 0.03\nbloom = 0.02\n[[nebula_keys]]\nt = 106.0\nsaturation = 0.85\ndrama = 0.0\nblue = 0.95\nscatter = 0.03\nbloom = 0.02'
# arc3: arc2 plus the line glow dimmed late (the veil at 88 / 100 s is the huge thin haze
# glowing in its lines; the hot torus glows mostly as a blackbody) and a little AgX contrast
K3='\n[[nebula_keys]]\nt = 0.0\nsaturation = 1.15\ndrama = 0.25\nblue = 0.0\nscatter = 0.2\nbloom = 0.04\ngain = 3.0\npunchy = 0.0\n[[nebula_keys]]\nt = 30.0\nsaturation = 1.1\ndrama = 0.2\nblue = 0.0\n[[nebula_keys]]\nt = 60.0\nsaturation = 1.0\ndrama = 0.15\nblue = 0.15\nscatter = 0.15\nbloom = 0.04\ngain = 3.0\npunchy = 0.0\n[[nebula_keys]]\nt = 88.0\nsaturation = 0.95\ndrama = 0.1\nblue = 0.3\nscatter = 0.06\nbloom = 0.025\ngain = 1.5\npunchy = 0.3\n[[nebula_keys]]\nt = 100.0\nsaturation = 0.9\ndrama = 0.05\nblue = 0.7\nscatter = 0.03\nbloom = 0.02\ngain = 1.0\npunchy = 0.3\n[[nebula_keys]]\nt = 106.0\nsaturation = 0.85\ndrama = 0.0\nblue = 0.95\nscatter = 0.03\nbloom = 0.02\ngain = 1.0\npunchy = 0.3'
# arc4 (Hiten 2026-11-24: the early colours "look really bad and out of place ... remove a lot
# more color"): arc2 with the early saturation cut to 0.6 / 0.4, back to arc2 by 88 s
K4A='\n[[nebula_keys]]\nt = 0.0\nsaturation = 0.6\ndrama = 0.25\nblue = 0.0\nscatter = 0.2\nbloom = 0.04\n[[nebula_keys]]\nt = 30.0\nsaturation = 0.6\ndrama = 0.2\nblue = 0.0\n[[nebula_keys]]\nt = 60.0\nsaturation = 0.8\ndrama = 0.15\nblue = 0.15\nscatter = 0.15\nbloom = 0.04\n[[nebula_keys]]\nt = 88.0\nsaturation = 0.95\ndrama = 0.1\nblue = 0.3\nscatter = 0.06\nbloom = 0.025\n[[nebula_keys]]\nt = 100.0\nsaturation = 0.9\ndrama = 0.05\nblue = 0.7\nscatter = 0.03\nbloom = 0.02\n[[nebula_keys]]\nt = 106.0\nsaturation = 0.85\ndrama = 0.0\nblue = 0.95\nscatter = 0.03\nbloom = 0.02'
K4B='\n[[nebula_keys]]\nt = 0.0\nsaturation = 0.4\ndrama = 0.25\nblue = 0.0\nscatter = 0.2\nbloom = 0.04\n[[nebula_keys]]\nt = 30.0\nsaturation = 0.4\ndrama = 0.2\nblue = 0.0\n[[nebula_keys]]\nt = 60.0\nsaturation = 0.7\ndrama = 0.15\nblue = 0.15\nscatter = 0.15\nbloom = 0.04\n[[nebula_keys]]\nt = 88.0\nsaturation = 0.95\ndrama = 0.1\nblue = 0.3\nscatter = 0.06\nbloom = 0.025\n[[nebula_keys]]\nt = 100.0\nsaturation = 0.9\ndrama = 0.05\nblue = 0.7\nscatter = 0.03\nbloom = 0.02\n[[nebula_keys]]\nt = 106.0\nsaturation = 0.85\ndrama = 0.0\nblue = 0.95\nscatter = 0.03\nbloom = 0.02'
if [ "$2" = "arc4" ]; then
  PYTHONPATH=$F/src "$R/.venv/bin/python" scripts/look_variants.py 240,575,1440 640 arc4 --strip --no-now "arc2:${D}${K2}" "early_0.6:${D}${K4A}" "early_0.4:${D}${K4B}"
elif [ "$2" = "arc3" ]; then
  PYTHONPATH=$F/src "$R/.venv/bin/python" scripts/look_variants.py 2112,2400 640 arc3 --strip --no-now "arc2:${D}${K2}" "arc3_dim_haze:${D}${K3}"
elif [ "$2" = "arc2" ]; then
  PYTHONPATH=$F/src "$R/.venv/bin/python" scripts/look_variants.py 575,2112,2400 640 arc2 --strip --no-now "arc1:${D}${K}" "arc2_less_veil:${D}${K2}"
else
  PYTHONPATH=$F/src "$R/.venv/bin/python" scripts/look_variants.py 240,575,1440,2112,2400 640 arc1 --strip "arc:${D}${K}"
fi
