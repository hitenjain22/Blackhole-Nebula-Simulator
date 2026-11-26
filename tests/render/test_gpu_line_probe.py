"""Per-sample GPU vs CPU of the shader's line formulas (rule 2), without the ray march: an extra
entry point ``probe`` added to the real LINES shader calls line_source / locked_source at given
(rho, T, g, position) and the results are compared with march.RelativisticBlackbody's
_line_source / _locked_source. Settles whether a whole-picture difference comes from the line
formulas or from the march (AI_LOG 2026-11-24 04:20: it found the GPU's inaccurate sin())."""

import numpy as np
import pytest

from nebula.physics.colour import chroma_lut
from nebula.render.colour_data import load_cmf, load_emission_tables
from nebula.render.march import LineLook, RelativisticBlackbody
from tests.helpers import check

PROBE = """
struct ProbeIn { a: vec4<f32>, b: vec4<f32>, };  // (rho, T, g, mode), (position, N4 tag)
@group(0) @binding(21) var<storage, read> probe_in: array<ProbeIn>;
@group(0) @binding(22) var<storage, read_write> probe_out: array<vec4<f32>>;

@compute @workgroup_size(64)
fn probe(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= arrayLength(&probe_in)) {
        return;
    }
    let p = probe_in[i];
    if (p.a.w > 0.5) {
        let lo = locked_source(p.a.x, p.a.y, p.a.z, p.b.xyz, p.b.w);
        probe_out[2u * i] = lo.src;
        probe_out[2u * i + 1u] = vec4<f32>(lo.xyz, lo.fade);
    } else {
        probe_out[2u * i] = line_source(p.a.x, p.a.y, p.a.z, p.b.xyz);
        probe_out[2u * i + 1u] = vec4<f32>(0.0);
    }
}
"""

LOOKS = {
    "locked": dict(
        recipe=1,
        n_sat=3e13,
        t_fade=3e4,
        fade_power=3.0,
        variety=1.2,
        variety_scale=8.0,
        variety_octaves=3,
        dust=0.8,
        albedo=0.5,
        scatter=0.2,
        drama=0.1,
    ),  # fmt: skip
    "locked_plain": dict(recipe=1, n_sat=3e13, t_fade=3e4, fade_power=3.0),
    "locked_tags": dict(
        recipe=1,
        n_sat=3e13,
        t_fade=3e4,
        fade_power=3.0,
        variety=1.2,
        variety_scale=8.0,
        variety_octaves=3,
        dust=0.8,
        albedo=0.5,
        scatter=0.2,
        tags=1,
    ),  # N4: teal weight from the gas's tag  # fmt: skip
}


def _gpu_probe(look, rho, t, g, pos, mode, tag=None):
    import wgpu

    from nebula.render.device import get_device
    from nebula.render.gpu_march import line_params_bytes, line_textures, shader_source

    device = get_device()
    code = shader_source(colour=True, lines=True) + PROBE
    module = device.create_shader_module(code=code)
    stage = {"module": module, "entry_point": "probe"}
    pipe = device.create_compute_pipeline(layout="auto", compute=stage)
    n = len(rho)
    inp = np.zeros((n, 8), np.float32)
    inp[:, 0], inp[:, 1], inp[:, 2], inp[:, 3] = rho, t, g, mode
    inp[:, 4:7] = pos
    if tag is not None:
        inp[:, 7] = tag
    usage = wgpu.BufferUsage
    buf_in = device.create_buffer_with_data(data=inp.tobytes(), usage=usage.STORAGE)
    buf_out = device.create_buffer(size=n * 32, usage=usage.STORAGE | usage.COPY_SRC)
    cmf_t, tab_t = line_textures(look)
    params = line_params_bytes(look)
    buf_p = device.create_buffer_with_data(data=params + bytes(-len(params) % 16),
                                           usage=usage.UNIFORM)  # fmt: skip
    bg = device.create_bind_group(layout=pipe.get_bind_group_layout(0), entries=[
        {"binding": 18, "resource": cmf_t.create_view()},
        {"binding": 19, "resource": tab_t.create_view()},
        {"binding": 20, "resource": {"buffer": buf_p}},
        {"binding": 21, "resource": {"buffer": buf_in}},
        {"binding": 22, "resource": {"buffer": buf_out}}])  # fmt: skip
    enc = device.create_command_encoder()
    cp = enc.begin_compute_pass()
    cp.set_pipeline(pipe)
    cp.set_bind_group(0, bg)
    cp.dispatch_workgroups(-(-n // 64), 1, 1)
    cp.end()
    device.queue.submit([enc.finish()])
    return np.frombuffer(device.queue.read_buffer(buf_out), np.float32).reshape(n, 2, 4)


def _samples(n=400, seed=24):
    """Gas states from thin haze to the dense stream (n_H ~ 1e5-1e17 cm^-3 in the runs' units),
    5,000-300,000 K, Doppler 0.7-1.3, positions where the variety patterns vary."""
    rng = np.random.default_rng(seed)
    rho = 10.0 ** rng.uniform(-18.0, -6.0, n)
    t = 10.0 ** rng.uniform(np.log10(5e3), np.log10(3e5), n)
    g = rng.uniform(0.7, 1.3, n)
    pos = rng.uniform(-40.0, 40.0, (n, 3))
    # the GPU receives float32 inputs: give the CPU exactly the same (rounded) values
    return tuple(np.asarray(v, np.float32).astype(float) for v in (rho, t, g, pos))


@pytest.mark.parametrize("name", list(LOOKS))
def test_line_formulas_gpu_vs_cpu_per_sample(name):
    lam, cmf = load_cmf()
    look = LineLook(tables=load_emission_tables(), lam=lam, cmf=cmf, **LOOKS[name])
    lt, lc = chroma_lut(1e3, 1e8, 4096, lam, cmf)
    m = RelativisticBlackbody(kappa=1.0, r_cam=1e3, log_t=lt, log_chroma=lc, opacity="thermal",
                              lines=look)  # fmt: skip
    rho, t, g, pos = _samples()
    locked = look.recipe == 1
    tag = np.asarray(np.random.default_rng(31).uniform(0, 1, len(rho)), np.float32).astype(float)
    gpu = _gpu_probe(look, rho, t, g, pos, 1.0 if locked else 0.0, tag).astype(float)
    cpu = np.zeros_like(gpu)
    for i in range(len(rho)):
        if locked:
            src, xyz, fade = m._locked_source(rho[i], t[i], g[i], pos[i],
                                              tag[i] if look.tags else None)  # fmt: skip
            cpu[i, 0], cpu[i, 1, :3], cpu[i, 1, 3] = src, xyz, fade
        else:
            cpu[i, 0] = m._line_source(rho[i], t[i], g[i], 1.0, pos[i]) / look.gain
    # each 4-vector against its own size: float32 arithmetic through exp/pow/log (~1e-6)
    size = np.maximum(np.abs(cpu[:, 0]).max(1), 1e-300)
    err = np.abs(gpu[:, 0] - cpu[:, 0]).max(1) / size
    check(f"{name}: per-sample line source GPU vs CPU ({len(rho)} samples, rel to |source|)",
          np.zeros(len(rho)), err, atol=1e-5)  # fmt: skip
    if locked:
        sx = np.maximum(np.abs(cpu[:, 1, :3]).max(1), 1e-300)
        check(f"{name}: lines' XYZ (drama colour) GPU vs CPU",
              np.zeros(len(rho)), np.abs(gpu[:, 1, :3] - cpu[:, 1, :3]).max(1) / sx,
              atol=1e-5)  # fmt: skip
        check(f"{name}: hot fade GPU vs CPU", cpu[:, 1, 3], gpu[:, 1, 3], atol=1e-6)
