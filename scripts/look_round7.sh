# Round 7 sheets (A/B/C/D at 24 s and 88 s). Run from a frozen copy: zsh r7.sh <frozen dir>
F=$1
R="/Users/hitenjain/Desktop/Blackhole Nebula Simulator"
cd $F
BASE='[nebula]\ngain = 3.0\ncontinuum_mix = 0.5\nvariety = 1.5\nvariety_scale = 150.0\nvariety_octaves = 3\nn_sat = 3e13'
# A (round 5 soft_mix) used N1b's extended palette, retired 2026-11-24: its pictures stay in
# outputs/checks/looks/r7_*_A_soft_mix.png; this script now renders B, C, D only.
# A="A_soft_mix:${BASE}\nx_o3 = 0.05\nsaturation = 1.2\nt_fade = 2e5\nfade_power = 4.0\nx_o1 = 0.3\nx_ne3 = 4.0\nx_he1 = 8.0\nx_he2 = 3.0\nreflection = 0.4\ndust = 0.6"
B0="${BASE}\nrecipe = 1\nagx = 1\no3_base = 0.5\no3_teal = 2.0\nteal_share = 0.2"
B="B_locked_agx:${B0}\nt_fade = 2e5\nfade_power = 4.0"
C0="${B0}\nscatter = 0.2\ndust = 0.6\nalbedo = 0.5\nav_max = 1.0\nbloom = 0.04"
C="C_glow:${C0}\nt_fade = 2e5\nfade_power = 4.0"
D="D_hot_fade:${C0}\nt_fade = 3e4\nfade_power = 3.0\ndrama = 0.1"
PYTHONPATH=$F/src "$R/.venv/bin/python" scripts/look_variants.py 575,2112 640 r7 --no-now "$B" "$C" "$D"
