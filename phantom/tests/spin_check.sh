#!/bin/bash
# Run on a sim VM with the patched Phantom source in ~/phantom (after applying the patch).
# Writes ~/spin_check/phantom_spin_sample.npz: copy to tests/data/ (tests/sim/test_phantom_spin.py).
set -e
mkdir -p ~/spin_check && cd ~/spin_check
cp "$(cd "$(dirname "$0")" && pwd)/spin_driver.f90" .
${UV:-$HOME/.local/bin/uv} run -q --no-project --with numpy python - <<'PY'
import numpy as np
rng = np.random.default_rng(2026)
n = 400
d = rng.normal(size=(n, 3)); d /= np.linalg.norm(d, axis=1)[:, None]
r = np.exp(rng.uniform(np.log(4.0), np.log(6000.0), n))
x = d * r[:, None]
v = rng.normal(size=(n, 3)) * (0.6 / np.sqrt(r))[:, None]
np.savetxt("states.txt", np.hstack([x, v]), fmt="%.17e")
np.savez("states.npz", x=x, v=v)
PY
# the driver's own units/io modules come first, then the real (patched) extern_gnewton.f90
awk '/^program spin_driver/{exit} {print}' spin_driver.f90 > stubs.f90
awk 'f||/^program spin_driver/{f=1; print}' spin_driver.f90 > main.f90
gfortran -O2 -fdefault-real-8 -fdefault-double-8 stubs.f90 ${PH:-$HOME/phantom}/src/main/extern_gnewton.f90 main.f90 -o spin_driver
./spin_driver < states.txt > out.txt
${UV:-$HOME/.local/bin/uv} run -q --no-project --with numpy python -c "
import numpy as np; s=np.load('states.npz'); o=np.loadtxt('out.txt')
np.savez('phantom_spin_sample.npz', x=s['x'], v=s['v'], acc=o[:,0:3], a_lt=o[:,3:6], a_q=o[:,6:9], p=o[:,9:12], j_hat=o[0,12:15], torque=o[:,15:18], spin=0.9, tilt=30.0, phi=40.0)
print('wrote phantom_spin_sample.npz', o.shape)"
