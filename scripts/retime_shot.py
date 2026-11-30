"""Write a slowed-down copy of a shot (render/retime.py; Hiten 2026-11-29: slow the camera moves
near the hole). Comments are kept; every time setting is mapped.

    uv run python scripts/retime_shot.py IN.toml OUT.toml slow=17:41:1.5 [slow=72:107:1.5 ...]

slow=A:B:K: the stretch from A to B seconds (of IN's timeline) plays K times slower. Prints the
old -> new time of each section boundary and the new length. Refuses to overwrite OUT."""

import sys
from pathlib import Path

from nebula.render.director import Shot
from nebula.render.retime import retime_toml_text, time_map

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
segs = [
    tuple(float(v) for v in a.split("=", 1)[1].split(":"))
    for a in sys.argv[3:]
    if a.startswith("slow=")
]
if dst.exists():
    raise SystemExit(f"{dst} exists: not overwriting")
dst.write_text(retime_toml_text(src.read_text(), segs))
old, new = Shot.load(src), Shot.load(dst)
for a, b, k in segs:
    print(
        f"{a:g}-{b:g} s x{k:g} -> {float(time_map(a, segs)):.2f}-{float(time_map(b, segs)):.2f} s"
    )
print(f"length {old.duration:g} s -> {new.duration:.2f} s; wrote {dst}")
