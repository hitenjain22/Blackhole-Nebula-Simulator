"""GPU gas rendering along bent rays (phases/phase-08-gas-rendering.md 8.4): Python side of
shaders/gas_march.wgsl. The CPU reference it must match is render/bent_rays.py (8.6 test 7).

Textures go to the GPU as rg32float 3D textures (rho, rho (T/T_REF)^4), the same float32 values
the CPU reference samples. The log grid is required (it sets the step size away from boxes);
up to two detail boxes (finest first, as in march.sample) and optionally one sparse brick
texture (bricks.py): uploaded as an r32uint index texture of brick slots (slot + 1, 0 = empty)
over the allocated bricks' bounding range and an rg32float atlas of 9^3-texel bricks (8^3
cells plus a one-cell apron on the high side, copied from the neighbouring bricks, so the
trilinear sample at any point reads its home brick only).
"""

from dataclasses import dataclass
from functools import cache

import numpy as np
import wgpu

from nebula import units
from nebula.physics.opacity import thermal_absorption_constants
from nebula.render.bricks import BRICK, BrickTexture, pack_keys, unpack_keys
from nebula.render.camera import Camera
from nebula.render.device import TileTimings, get_device, load_shader, run_tiled, uniform_buffer
from nebula.render.kerr_rays import kerr_camera_bytes
from nebula.render.march import (
    BLEND_CELLS,
    GB_MAX,
    RHO_MIN_COLOUR,
    STEP_FRACTION,
    T_REF,
    T_STOP,
    GreyBlackbody,
    RelativisticBlackbody,
    Texture,
    _split,
)
from nebula.render.starfield import GPUSky, upload_cube

MAX_BOXES = 2
APRON = BRICK + 1  # atlas texels per brick side
MAX_TEX_3D = 2048  # wgpu default maxTextureDimension3D
SHADER = ("schw_ray.wgsl", "camera_rays.wgsl", "gas_march.wgsl")
OUT_DIAGNOSTIC = 0  # (I, T of escaped rays, captured fraction, sub-steps): tests
OUT_PICTURE = 1  # (gas I, T x star radiance RGB): frames
OUT_SKY_DIR = 2  # (sky direction of the pixel-centre ray with n_sub = 1, escaped 0/1): tests
OUT_COLOUR = 3  # Phase 9: (X, Y, Z, bolometric), (T of escaped rays, captured, sub-steps, 0)
OUT_COLOUR_PICTURE = 4  # Phase 9 frames: (X, Y, Z, bolometric), (T x star radiance RGB, 0)
OUT_SKY_DIR_T = 5  # (sky direction, gas T or -1 if captured), pixel-centre rays: point stars
COLOUR_MODES = (OUT_COLOUR, OUT_COLOUR_PICTURE)
GREY_MODES = (OUT_DIAGNOSTIC, OUT_PICTURE)  # the sky-direction modes work with both shaders


def shader_source(colour: bool, kerr: bool = False, lines: bool = False,
                  disc: bool = False, neb: bool = False,
                  neb_layers: bool = False) -> str:  # fmt: skip
    """The gas shader with one branch of each "// #if COLOUR" and "// #if KERR" block kept
    (grey or colour; non-spinning or spinning hole). Blocks may nest.

    Only the march step and (KERR) the ray geometry differ; everything else is shared text.
    The colour shader also uses bindings 11-15 (velocities, colour table), the grey one does
    not; the Kerr shader uses binding 17 (spin and camera frame, kerr_rays.kerr_camera_bytes);
    the LINES shader (Phase 14 N1, colour only) bindings 18-20 (line_textures, line_params);
    the DISC shader (round 8 surface disc, colour only) bindings 21-22 (disc_table_texture,
    disc_params_bytes); the NEB shader (the 3D backdrop nebula, colour only) bindings 23-25
    (nebula_texture, nebula_params_bytes, drag_texture); NEBL (with NEB) the nebula as the
    painting's layers (render/nebula_layers.py) instead of a baked volume.
    Each variant is compiled separately (a shader holding unused branches ran ~250x slower on
    the Iris Plus: AI_LOG 2026-11-17)."""
    flags = {"COLOUR": colour, "KERR": kerr, "LINES": lines, "DISC": disc, "NEB": neb,
             "NEBL": neb and neb_layers}
    out, stack = [], []  # stack of (flag value, in the else branch)
    for line in load_shader(*SHADER).splitlines():
        tag = line.strip()
        if tag.startswith("// #if ") and tag[7:] in flags:
            stack.append([flags[tag[7:]], False])
            continue
        if tag == "// #else" and stack:
            stack[-1][1] = True
            continue
        if tag == "// #endif" and stack:
            stack.pop()
            continue
        if all(v != e for v, e in stack):
            out.append(line)
    if stack:
        raise ValueError("unbalanced // #if block in gas_march.wgsl")
    return "\n".join(out) + "\n"


def _upload(tex: Texture | None) -> wgpu.GPUTexture:
    """rg32float 3D texture of a Texture (array [i, j, k] at texel (k, j, i)); 1 empty texel
    for None."""
    if tex is None:
        data = np.zeros((1, 1, 1, 2), np.float32)
    else:
        data = np.ascontiguousarray(np.stack([tex.rho, tex.rho_t4], axis=-1), dtype=np.float32)
    n0, n1, n2 = data.shape[:3]
    device = get_device()
    t = device.create_texture(
        size=(n2, n1, n0),
        dimension="3d",
        format=wgpu.TextureFormat.rg32float,
        usage=wgpu.TextureUsage.TEXTURE_BINDING | wgpu.TextureUsage.COPY_DST,
    )
    device.queue.write_texture(
        {"texture": t},
        data.tobytes(),
        {"bytes_per_row": n2 * 8, "rows_per_image": n1},
        (n2, n1, n0),
    )
    return t


def _upload4(data: np.ndarray | None) -> wgpu.GPUTexture:
    """rgba32float 3D texture of a (n0, n1, n2, 3 or 4) float array (a = 0 for 3); 1 zero texel
    for None (Phase 9: rho x gamma beta; zero = static gas; N4: rho x colour tag in a)."""
    if data is None:
        data = np.zeros((1, 1, 1, 3), np.float32)
    n0, n1, n2 = data.shape[:3]
    rgba = np.zeros((n0, n1, n2, 4), np.float32)
    rgba[..., : data.shape[-1]] = data  # 3 components, or 4 with the N4 colour tag
    device = get_device()
    t = device.create_texture(
        size=(n2, n1, n0),
        dimension="3d",
        format=wgpu.TextureFormat.rgba32float,
        usage=wgpu.TextureUsage.TEXTURE_BINDING | wgpu.TextureUsage.COPY_DST,
    )
    device.queue.write_texture(
        {"texture": t}, rgba.tobytes(), {"bytes_per_row": n2 * 16, "rows_per_image": n1},
        (n2, n1, n0),
    )  # fmt: skip
    return t


def _upload_u32(data: np.ndarray) -> wgpu.GPUTexture:
    """r32uint 3D texture of a (n0, n1, n2) array (element [i, j, k] at texel (k, j, i))."""
    data = np.ascontiguousarray(data, dtype=np.uint32)
    n0, n1, n2 = data.shape
    device = get_device()
    t = device.create_texture(
        size=(n2, n1, n0),
        dimension="3d",
        format=wgpu.TextureFormat.r32uint,
        usage=wgpu.TextureUsage.TEXTURE_BINDING | wgpu.TextureUsage.COPY_DST,
    )
    device.queue.write_texture(
        {"texture": t}, data.tobytes(), {"bytes_per_row": n2 * 4, "rows_per_image": n1},
        (n2, n1, n0),
    )  # fmt: skip
    return t


def brick_arrays(tex: BrickTexture, data: np.ndarray | None = None):
    """(index (n0, n1, n2) uint32 of slot + 1, origin brick (3,), atlas (A0 9, A1 9, A2 9, C)
    float32, slots per axis (A0, A1, A2)). Slot s sits at atlas brick (s // (A1 A2),
    (s // A2) % A1, s % A2). ``data`` (nb, 8, 8, 8, C): the cell fields to lay out (default
    rho, rho (T/T_REF)^4; Phase 9 also rho x gamma beta, same layout)."""
    nb = len(tex.keys)
    bi, bj, bk = unpack_keys(tex.keys)
    origin = np.array([bi.min(), bj.min(), bk.min()], np.int64)
    dims = np.array([bi.max(), bj.max(), bk.max()]) - origin + 1
    a = int(np.ceil(nb ** (1.0 / 3.0)))
    slots = np.array([int(np.ceil(nb / (a * a))), a, a])
    if dims.max() > MAX_TEX_3D or (slots * APRON).max() > MAX_TEX_3D:
        raise ValueError(
            f"brick textures too large ({dims} index, {slots * APRON} atlas): raise dx"
        )
    index = np.zeros(dims, np.uint32)
    index[bi - origin[0], bj - origin[1], bk - origin[2]] = np.arange(1, nb + 1)
    if data is None:
        data = np.stack([tex.rho, tex.rho_t4], axis=-1)  # (nb, 8, 8, 8, 2)
    nc = data.shape[-1]
    padded = np.zeros((nb, APRON, APRON, APRON, nc), np.float32)
    padded[:, :BRICK, :BRICK, :BRICK] = data
    for o0 in (0, 1):
        for o1 in (0, 1):
            for o2 in (0, 1):
                if o0 == o1 == o2 == 0:
                    continue
                key = pack_keys(bi + o0, bj + o1, bk + o2)
                at = np.clip(np.searchsorted(tex.keys, key), 0, nb - 1)
                sel = np.nonzero(tex.keys[at] == key)[0]
                dst = tuple(BRICK if o else slice(0, BRICK) for o in (o0, o1, o2))
                src = tuple(0 if o else slice(0, BRICK) for o in (o0, o1, o2))
                padded[(sel, *dst)] = data[at[sel]][(slice(None), *src)]
    grid = np.zeros((int(np.prod(slots)), APRON, APRON, APRON, nc), np.float32)
    grid[:nb] = padded
    del padded
    atlas = grid.reshape(*slots, APRON, APRON, APRON, nc).transpose(0, 3, 1, 4, 2, 5, 6)
    atlas = np.ascontiguousarray(atlas).reshape(*(slots * APRON), nc)
    return index, origin, atlas, slots


def _brick_params(bricks: BrickTexture | None, slots=None, origin=None, dims=None) -> bytes:
    f = np.zeros(4, np.float32)
    i = np.zeros(4, np.int32)
    u = np.zeros(4, np.uint32)
    a = np.zeros(4, np.uint32)
    lo = np.zeros(4, np.float32)
    hi = np.zeros(4, np.float32)
    if bricks is not None:
        f[0], f[2] = bricks.lattice.dx, 1.0
        i[:3], u[:3], a[:3] = origin, dims, slots
        lo[:3], hi[:3] = bricks.box_lo, bricks.box_hi
    return (f.tobytes() + i.tobytes() + u.tobytes() + a.tobytes() + lo.tobytes()
            + hi.tobytes())  # fmt: skip


def _box_params(tex: Texture | None) -> tuple[np.ndarray, np.ndarray]:
    f = np.zeros(8, np.float32)
    u = np.zeros(4, np.uint32)
    if tex is not None:
        b = tex.grid
        f[0:3], f[3] = b.lo, b.dx
        f[4:7], f[7] = b.centre, 0.5 * b.size
        u[0], u[1] = b.n, 1
    return f, u


def _colour_params(model) -> bytes:
    """GasParams.colour, .colour2: colour mode on/off, the colour table's ln T grid, the
    |gamma beta| cap and the smallest density treated as gas (march.GB_MAX, RHO_MIN_COLOUR), and
    for opacity = "thermal" the absorption constants (q_ff in .colour2.x, c_es in .colour2.w;
    0 = constant kappa)."""
    c = np.zeros(8, np.float32)
    if isinstance(model, RelativisticBlackbody):
        lt = np.asarray(model.log_t, float)
        c[0], c[1], c[2], c[3] = 1.0, lt[0], (lt[-1] - lt[0]) / (len(lt) - 1), len(lt)
        c[5], c[6] = GB_MAX, RHO_MIN_COLOUR
        if model.opacity == "thermal":  # physics.opacity.thermal_absorption_constants
            c_es, q_ff = thermal_absorption_constants()
            c[4], c[7] = q_ff, c_es
    return c.tobytes()


def _lut_buffer(model) -> wgpu.GPUTexture:
    """The colour table as an (entries x 1) rgba32float 2D texture (ln chroma X, Y, Z, 0 per
    entry; 2 zero entries when not in colour mode). A texture rather than a storage buffer:
    the shader's only storage-buffer input hung the Iris Plus (AI_LOG 2026-11-17)."""
    if isinstance(model, RelativisticBlackbody):
        lc = np.asarray(model.log_chroma, float)
        data = np.zeros((len(lc), 4), np.float32)
        data[:, :3] = lc
    else:
        data = np.zeros((2, 4), np.float32)
    device = get_device()
    t = device.create_texture(
        size=(len(data), 1, 1),
        dimension="2d",
        format=wgpu.TextureFormat.rgba32float,
        usage=wgpu.TextureUsage.TEXTURE_BINDING | wgpu.TextureUsage.COPY_DST,
    )
    device.queue.write_texture(
        {"texture": t}, data.tobytes(), {"bytes_per_row": len(data) * 16, "rows_per_image": 1},
        (len(data), 1, 1),
    )  # fmt: skip
    return t


def gas_params_bytes(textures, model: GreyBlackbody | RelativisticBlackbody,
                     step_fraction: float = STEP_FRACTION, brick_layout=None) -> bytes:  # fmt: skip
    """The GasParams uniform of shaders/gas_march.wgsl (``brick_layout``: (slots, origin,
    dims) of the uploaded brick textures, if any). Both models share kappa and the source
    scale; the colour model also sets the colour block (camera factor taken from the camera
    in the shader, so model.r_cam is not used here)."""
    g = textures[0].grid
    _, box_list, bricks = _split(textures)
    s_scale = units.SIGMA_SB * T_REF**4 / np.pi  # S = s_scale * rho T^4 / rho (GreyBlackbody)
    head = np.array(
        [
            g.r_min, g.r_max, g.dlnr, g.dth,
            g.dph, step_fraction, T_STOP, BLEND_CELLS,
            model.kappa, s_scale, getattr(model, "haze_cut", 0.0),
            getattr(model, "near_fade", 0.0),
        ],
        np.float32,
    )  # fmt: skip
    out = head.tobytes() + np.array([g.nr, g.nth, g.nph, 0], np.uint32).tobytes()
    boxes = list(box_list) + [None] * (MAX_BOXES - len(box_list))
    for tb in boxes:
        f, u = _box_params(tb)
        out += f.tobytes() + u.tobytes()
    out += _brick_params(bricks, *(brick_layout or (None, None, None)))
    out += _colour_params(model)
    return out


@dataclass
class GpuScene:
    """Textures and parameters uploaded once, reused for many frames/cameras.

    gpu_textures: log, box0, box1, brick index, brick atlas, then (Phase 9) the rho x gamma
    beta textures of log, box0, box1 and the bricks (dummies in grey mode); lut: colour table."""

    gpu_textures: list
    params: wgpu.GPUBuffer
    lut: wgpu.GPUTexture | None = None
    colour: bool = False
    lines: list | None = None  # Phase 14 N1: [CMF texture, line table texture, params buffer]
    disc: list | None = None  # round 8 surface disc: [table texture, params buffer]
    neb: list | None = None  # the 3D backdrop nebula: [texture, params, drag map, layers?]


def upload_scene(textures, model: GreyBlackbody | RelativisticBlackbody,
                 step_fraction: float = STEP_FRACTION) -> GpuScene:  # fmt: skip
    """Upload the textures (log grid first, then up to MAX_BOXES boxes). ``step_fraction``:
    march sub-step as a fraction of the local cell (8.4: 0.5; smaller only for test 10).
    With a RelativisticBlackbody (Phase 9) the velocity fields and colour table go up too."""
    colour = isinstance(model, RelativisticBlackbody)
    if textures[0] is None:
        raise ValueError("the log grid is required (it sets the march step away from boxes)")
    _, box_list, bricks = _split(textures)
    if len(box_list) > MAX_BOXES:
        raise ValueError(f"at most {MAX_BOXES} detail boxes")
    boxes = list(box_list) + [None] * (MAX_BOXES - len(box_list))
    gpu = [_upload(textures[0])] + [_upload(b) for b in boxes]
    layout = None
    brick_vel = None
    if bricks is not None and len(bricks.keys):
        index, origin, atlas, slots = brick_arrays(bricks)
        gpu += [_upload_u32(index), _upload_atlas(atlas)]
        layout = (slots, origin, np.array(index.shape))
        if colour and bricks.rho_gb is not None:
            brick_vel = brick_arrays(bricks, bricks.rho_gb)[2]
    else:
        bricks = None
        gpu += [_upload_u32(np.zeros((1, 1, 1))), _upload_atlas(np.zeros((1, 1, 1, 2)))]

    def vel(t):
        return t.rho_gb if (colour and t is not None and t.rho_gb is not None) else None

    gpu += [_upload4(vel(textures[0]))] + [_upload4(vel(b)) for b in boxes]
    gpu += [_upload4(brick_vel)]
    tex_for_params = [textures[0], *box_list] + ([bricks] if bricks is not None else [])
    params = gas_params_bytes(tex_for_params, model, step_fraction, layout)
    lines = None
    if colour and model.lines is not None:
        lines = [*line_textures(model.lines), uniform_buffer(line_params_bytes(model.lines))]
    disc = None
    if colour and getattr(model, "disc", None) is not None:
        disc = [disc_table_texture(model.disc), uniform_buffer(disc_params_bytes(model.disc))]
    neb = None
    if getattr(model, "nebula", None) is not None:
        if not colour:
            raise ValueError("the 3D backdrop nebula needs the colour model")
        vol, fin = model.nebula[:2]
        drag = model.nebula[2] if len(model.nebula) > 2 else None
        from nebula.render.nebula_layers import Layers

        neb = [_nebula_texture_cached(vol), uniform_buffer(nebula_params_bytes(vol, fin, drag)),
               drag_texture(drag), isinstance(vol, Layers)]  # fmt: skip
    return GpuScene(gpu, uniform_buffer(params), _lut_buffer(model), colour, lines, disc, neb)


_NEB_TEXTURE: list = []  # [(volume data array, texture)]: the last upload, reused


def _nebula_texture_cached(vol) -> wgpu.GPUTexture:
    """nebula_texture, uploaded once per volume (every frame uploads its scene; the volume is
    ~350 MB and the same for the whole shot; a turned volume shares its data array)."""
    from nebula.render.nebula_layers import Layers

    data = vol.maps if isinstance(vol, Layers) else vol.data
    if _NEB_TEXTURE and _NEB_TEXTURE[0][0] is data:
        return _NEB_TEXTURE[0][1]
    _NEB_TEXTURE.clear()  # let the previous texture go before the next upload
    t = layers_texture(vol) if isinstance(vol, Layers) else nebula_texture(vol)
    _NEB_TEXTURE.append((data, t))
    return t


def nebula_texture(vol) -> wgpu.GPUTexture:
    """Binding 23: the 3D nebula's volume (render/nebula_volume.Volume) as an rgba16float 3D
    texture, data[k, j, i] at texel (i, j, k); mip level MACRO_MIP holds its occupancy grid in
    r (levels between are unused, left zero)."""
    from nebula.render.nebula_volume import MACRO_MIP

    nr, ny, nx = vol.data.shape[:3]
    device = get_device()
    t = device.create_texture(
        size=(nx, ny, nr),
        dimension="3d",
        format=wgpu.TextureFormat.rgba16float,
        usage=wgpu.TextureUsage.TEXTURE_BINDING | wgpu.TextureUsage.COPY_DST,
        mip_level_count=MACRO_MIP + 1,
    )
    for k in range(nr):  # one depth slice per write (a single 350 MB write is avoided)
        device.queue.write_texture(
            {"texture": t, "mip_level": 0, "origin": (0, 0, k)},
            np.ascontiguousarray(vol.data[k], dtype=np.float16).tobytes(),
            {"bytes_per_row": nx * 8, "rows_per_image": ny},
            (nx, ny, 1),
        )
    mr, my, mx = vol.macro.shape
    occ = np.zeros((mr, my, mx, 4), np.float16)
    occ[..., 0] = vol.macro
    device.queue.write_texture(
        {"texture": t, "mip_level": MACRO_MIP},
        occ.tobytes(),
        {"bytes_per_row": mx * 8, "rows_per_image": my},
        (mx, my, mr),
    )
    return t


def layers_texture(lay) -> wgpu.GPUTexture:
    """Binding 23 for the painting's layers (render/nebula_layers.Layers): an rgba16float 2D
    array texture (nx, ny; one layer per sheet: 2D textures may be 8192 wide, 3D ones only
    2048), maps[k, j, i] at texel (i, j) of layer k."""
    nk, ny, nx = lay.maps.shape[:3]
    if max(nx, ny) > 8192:
        raise ValueError(f"nebula layers map {nx} x {ny} is over 8192: raise layers_texel")
    device = get_device()
    t = device.create_texture(
        size=(nx, ny, nk),
        dimension="2d",
        format=wgpu.TextureFormat.rgba16float,
        usage=wgpu.TextureUsage.TEXTURE_BINDING | wgpu.TextureUsage.COPY_DST,
    )
    for k in range(nk):
        device.queue.write_texture(
            {"texture": t, "mip_level": 0, "origin": (0, 0, k)},
            np.ascontiguousarray(lay.maps[k], dtype=np.float16).tobytes(),
            {"bytes_per_row": nx * 8, "rows_per_image": ny},
            (nx, ny, 1),
        )
    return t


def drag_texture(drag) -> wgpu.GPUTexture:
    """Binding 25: the drag map (render/nebula_drag.DragMap) as an rgba32float 3D texture,
    x0[k, j, i] at texel (i, j, k); one zero texel without one."""
    return _upload4(None if drag is None else drag.x0)


def nebula_params_bytes(vol, fin, drag=None) -> bytes:
    """Binding 24 (gas_march.wgsl NebParams): eye + scale, R's rows, lower faces + NEB_STEP,
    voxel sizes + MACRO, the finish (level, k1, k2, clarity), dims + TAIL_MAX_STEPS, then the
    drag map's lower node + spacing, its node counts + on, fade + DRAG_STEP_DIV, then (NEBL)
    the sheets' rho_k + their number, their half span H. ``vol``: a nebula_volume.Volume or nebula_layers.Layers."""
    from nebula.render.nebula_layers import Layers, rho_max
    from nebula.render.nebula_volume import DRAG_STEP_DIV, MACRO, NEB_STEP, TAIL_MAX_STEPS

    layers, layers2 = [0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]
    if isinstance(vol, Layers):  # gas_march.wgsl #if NEBL: lo, d and n hold the layers' own
        nk = vol.n_sheets
        if nk > 3:
            raise ValueError("the shader holds at most 3 nebula layers")
        nx, ny = vol.dims
        layers2 = [vol.half, 0.0, 0.0, 0.0]
        vol_lo = [*vol.lo, 0.0, vol.fine]
        vol_d = [*vol.d, rho_max(vol), vol.width]
        dims = [nx, ny, 1]
        layers = [*vol.rho, *([0.0] * (3 - nk)), float(nk)]
    else:
        vol_lo = [*vol.lo, NEB_STEP]
        vol_d = [*vol.d, float(MACRO)]
        dims = list(vol.dims)
    rows = [
        [*vol.eye, vol.scale],
        [*vol.rot[0], 0.0],
        [*vol.rot[1], 0.0],
        [*vol.rot[2], 0.0],
        vol_lo,
        vol_d,
        [fin.level, fin.k1, fin.k2, fin.clarity],
    ]
    nx, ny, nr = dims
    if drag is None:
        d_lo, d_n, d_fade = [0.0, 0.0, 0.0, 1.0], [1, 1, 1, 0], [0.0, 1.0, DRAG_STEP_DIV, 0.0]
    else:
        d_lo = [*drag.lo, drag.cell]
        d_n = [*drag.dims, 1]
        d_fade = [drag.fade_from, drag.fade_to, DRAG_STEP_DIV, 0.0]
    return (np.array(rows, np.float32).tobytes()
            + np.array([nx, ny, nr, TAIL_MAX_STEPS], np.uint32).tobytes()
            + np.array(d_lo, np.float32).tobytes() + np.array(d_n, np.uint32).tobytes()
            + np.array(d_fade, np.float32).tobytes()
            + np.array(layers, np.float32).tobytes()
            + np.array(layers2, np.float32).tobytes())  # fmt: skip


def disc_table_texture(disc) -> wgpu.GPUTexture:
    """Binding 21: the surface disc's table (inner_disc.DiscSurface), n x 1 rgba32float
    (T [K], tau_perp, 0, 0) at ln r = lnr0 + (k + 1/2) dlnr."""
    tab = np.zeros((1, len(disc.t_table), 4), np.float32)
    tab[0, :, 0], tab[0, :, 1] = disc.t_table, disc.tau_table
    return _texture_2d(tab, wgpu.TextureFormat.rgba32float)


def disc_params_bytes(disc) -> bytes:
    """Binding 22 (DiscParams in gas_march.wgsl): normal (xyz, 1), (lnr0, dlnr, n, spin),
    (steady_disc.SLAB_MAX_PATH, -, -, -)."""
    from nebula.physics.steady_disc import SLAB_MAX_PATH

    n = np.asarray(disc.normal, float) / np.linalg.norm(disc.normal)
    rows = [[*n, 1.0], [disc.lnr0, disc.dlnr, float(len(disc.t_table)), disc.spin],
            [SLAB_MAX_PATH, 0.0, 0.0, 0.0]]  # fmt: skip
    return np.asarray(rows, np.float32).tobytes()


def _texture_2d(data: np.ndarray, fmt) -> wgpu.GPUTexture:
    """A 2D float32 texture from (height, width, channels) data (1 or 4 channels)."""
    data = np.ascontiguousarray(data, np.float32)
    h, w, ch = data.shape
    device = get_device()
    usage = wgpu.TextureUsage.TEXTURE_BINDING | wgpu.TextureUsage.COPY_DST
    t = device.create_texture(size=(w, h, 1), dimension="2d", format=fmt, usage=usage)
    layout = {"bytes_per_row": w * 4 * ch, "rows_per_image": h}
    device.queue.write_texture({"texture": t}, data.tobytes(), layout, (w, h, 1))
    return t


def line_textures(lines) -> tuple:
    """(CMF texture 471 x 1 rgba32float (xbar, ybar, zbar, 0) on 360-830 nm, forbidden-line
    table texture n_n x (6 n_T) r32float, log10 eps line-major) for binding 18 and 19."""
    cmf = np.zeros((1, len(lines.lam), 4), np.float32)
    if len(lines.lam) != 471 or lines.lam[0] != 360.0 or not np.all(np.diff(lines.lam) == 1.0):
        raise ValueError("the line shader assumes the 1 nm CIE table on 360-830 nm")
    cmf[0, :, :3] = lines.cmf
    tab = np.asarray(lines.tables["log_coll"], np.float32)  # the six forbidden lines
    flat = tab.reshape(-1, tab.shape[2])[..., None]
    return (_texture_2d(cmf, wgpu.TextureFormat.rgba32float),
            _texture_2d(flat, wgpu.TextureFormat.r32float))  # fmt: skip


def line_params_bytes(lines, gas_units=None) -> bytes:
    """Binding 20 (LineParams in gas_march.wgsl): the look knobs and tags, the unit
    conversions of physics.emission_lines.line_emission_code (n_H per code density in cm^-3;
    erg cm^-3 s^-1 -> W m^-3 times the code length), the table grid, abundances, wavelengths."""
    from nebula import units
    from nebula.physics import emission_lines as el

    gu = gas_units or units.GasUnits()
    lt, ln = lines.tables["log_t"], lines.tables["log_n"]
    nh_per_rho = units.X_HYDROGEN * gu.density_to_si(1.0) / units.M_P * 1e-6
    w = list(el.LINE_WAVE_NM) + [0.0, 0.0, 0.0]
    rows = [
        [lines.gain, lines.continuum_mix, lines.x_h, lines.x_o3],
        [lines.x_ns, lines.n_cap, lines.t_fade, lines.fade_power],
        [nh_per_rho, el.ERG_CM3_TO_W_M3 * gu.bh.length_m, lt[0], lt[1] - lt[0]],
        [ln[0], ln[1] - ln[0], len(lt), len(ln)],
        [el.ABUND["O"], el.ABUND["N"], el.ABUND["S"], el.ABUND["He"]],
        w[0:4],
        w[4:8],
        w[8:12],
        [lines.variety, lines.variety_scale, lines.n_sat, float(lines.variety_octaves)],
    ]
    from nebula.render.march import noise_waves

    waves = noise_waves()
    rows += [list(v) for v in waves[0]] + [list(v) for v in waves[1]]
    from nebula.render.march import noise_waves_ext, reflection_chroma

    av = list(lines.tables["ext_a_over_av"]) + [0.0]  # fifteen lines + pad
    ew = el.EXT_LINE_WAVE_NM
    rows += [
        [lines.dust, 0.0, 0.0, 0.0],
        [ew[13], ew[14], 0.0, 0.0],
        [*reflection_chroma(), 0.0],
        av[0:4],
        av[4:8],
        av[8:12],
        av[12:16],
    ]
    rows += [list(v) for v in noise_waves_ext().reshape(-1, 4)]
    # round 7 locked recipe (march.LineLook recipe 1; LineParams.lock ... d65)
    from scipy.special import ndtri

    from nebula.render.march import D65_XYZ

    locked = lines.recipe == 1
    q_o3, q_n2, f_s2 = el.doublet_ratios(lines.tables)
    n_ref = lines.n_reference if locked and (lines.scatter > 0 or lines.dust > 0) else 1.0
    rows += [
        [
            1.0 if locked else 0.0,
            lines.o3_base,
            lines.o3_teal,
            float(ndtri(1.0 - lines.teal_share)),
        ],
        [3.0 * lines.variety, lines.n2_lo, lines.n2_hi, lines.s2_per_n2],
        [lines.he1_ratio, lines.scatter, n_ref, lines.albedo],
        [lines.av_max, lines.drama, q_o3, q_n2],
        [f_s2, 1.0 if lines.tags else 0.0, lines.neb_gain, 0.0],
        [*D65_XYZ, 0.0],
    ]
    return np.asarray(rows, np.float32).tobytes()


def _upload_atlas(atlas: np.ndarray) -> wgpu.GPUTexture:
    return _upload(Texture(None, atlas[..., 0], atlas[..., 1]))


@cache
def _black_sky() -> GPUSky:
    """A 1-texel black cube map, bound when a render has no star field."""
    return upload_cube([np.zeros((6, 1, 1, 3), np.float32)])


def render_gas(
    camera: Camera,
    scene: GpuScene,
    n_sub: int = 1,
    tile: int | None = None,
    sky: GPUSky | None = None,
    out_mode: int = OUT_DIAGNOSTIC,
    sub_map: np.ndarray | None = None,
    spin: float = 0.0,
) -> tuple[np.ndarray, TileTimings]:
    """(H, W, 4) float32 image. OUT_DIAGNOSTIC: mean I [W m^-2 sr^-1], mean T of escaped
    sub-rays, captured fraction, mean sub-steps per ray (bent_rays.render_reference layout).
    OUT_PICTURE: mean gas I, then the mean over sub-rays of T x star radiance (RGB, the cube
    map's flux units; black without ``sky``). n_sub <= 4.

    Default tile: 64 px for 1 ray per pixel, shrinking with n_sub so each dispatch traces about
    the same number of rays (measured: 64 x 64 x 4 rays up to 0.86 s on the Iris Plus with a
    busy CPU, against the 1 s watchdog limit).

    spin > 0: a spinning hole (Phase 11): Kerr rays (render/kerr_rays.py, the shader's KERR
    variant) from a static camera; the camera must be outside the ergosphere."""
    if not 1 <= n_sub <= 4:
        raise ValueError("n_sub must be 1..4")
    if (out_mode in COLOUR_MODES and not scene.colour) or (out_mode in GREY_MODES
                                                           and scene.colour):  # fmt: skip
        raise ValueError("colour output modes need a scene uploaded with a colour model")
    if tile is None:
        tile = 128  # the largest tile; run_tiled sizes each one to ~TILE_TARGET_S
    sky = sky or _black_sky()
    cam_buf = uniform_buffer(camera.uniform_bytes(n_sub, out_mode, (sky.scale, 0.0)))
    extra = [{"binding": 2, "resource": {"buffer": cam_buf}}]
    for k, t in enumerate(scene.gpu_textures[:3]):
        extra.append({"binding": 3 + k, "resource": t.create_view()})
    n_tex = 9 if scene.colour else 5  # grey shader: no velocity textures (11-14)
    for k, t in enumerate(scene.gpu_textures[3:n_tex]):
        extra.append({"binding": 9 + k, "resource": t.create_view()})  # 9-10 bricks, 11-14 vel
    if scene.colour:
        extra.append({"binding": 15, "resource": scene.lut.create_view()})
    extra.append({"binding": 6, "resource": {"buffer": scene.params}})
    extra.extend(sky.entries(7))
    k = 2 if out_mode in COLOUR_MODES else 1
    code = shader_source(scene.colour, kerr=spin > 0.0, lines=scene.lines is not None,
                         disc=scene.disc is not None, neb=scene.neb is not None,
                         neb_layers=scene.neb is not None and scene.neb[3])  # fmt: skip
    if scene.neb is not None:
        view = (scene.neb[0].create_view(dimension="2d-array") if scene.neb[3]
                else scene.neb[0].create_view())  # fmt: skip
        extra += [{"binding": 23, "resource": view},
                  {"binding": 24, "resource": {"buffer": scene.neb[1]}},
                  {"binding": 25, "resource": scene.neb[2].create_view()}]  # fmt: skip
    if scene.disc is not None:
        extra += [{"binding": 21, "resource": scene.disc[0].create_view()},
                  {"binding": 22, "resource": {"buffer": scene.disc[1]}}]  # fmt: skip
    if scene.lines is not None:
        extra += [{"binding": 18, "resource": scene.lines[0].create_view()},
                  {"binding": 19, "resource": scene.lines[1].create_view()},
                  {"binding": 20, "resource": {"buffer": scene.lines[2]}}]  # fmt: skip
    if spin > 0.0:
        kbuf = uniform_buffer(kerr_camera_bytes(np.asarray(camera.position, float), spin))
        extra.append({"binding": 17, "resource": {"buffer": kbuf}})
    none = get_device().create_buffer_with_data(data=np.zeros(1, np.uint32).tobytes(),
                                                usage=wgpu.BufferUsage.STORAGE)  # fmt: skip
    image, timings = run_tiled(code, camera.width, camera.height, tile=tile,
                               extra=[*extra, {"binding": 16, "resource": {"buffer": none}}],
                               vec4_per_pixel=k)  # fmt: skip
    if sub_map is None or not np.any(sub_map):
        return image, timings
    # photon-ring pixels (render/ring_samples.py): a second pass over only the 8 x 8 blocks
    # that hold them, starting from 1-pixel dispatches (64 rays per pixel near the photon
    # sphere: a normal tile of them ran for seconds and restarted the Mac's GPU, AI_LOG)
    sub_map = np.ascontiguousarray(sub_map, dtype=np.uint32)
    if sub_map.shape != (camera.height, camera.width):
        raise ValueError(f"sub_map shape {sub_map.shape} != {(camera.height, camera.width)}")
    buf = get_device().create_buffer_with_data(data=sub_map.tobytes(),
                                               usage=wgpu.BufferUsage.STORAGE)  # fmt: skip
    by, bx = np.nonzero(sub_map)
    blocks = sorted({(int(x) // 8 * 8, int(y) // 8 * 8) for y, x in zip(by, bx, strict=True)})
    regions = [(x, y, min(8, camera.width - x), min(8, camera.height - y)) for x, y in blocks]
    ring, t2 = run_tiled(code, camera.width, camera.height, tile=8,
                         extra=[*extra, {"binding": 16, "resource": {"buffer": buf}}],
                         vec4_per_pixel=k, regions=regions, start_area=1, min_tile=1)  # fmt: skip
    for x, y, w, h in regions:
        image[y : y + h, x : x + w] = ring[y : y + h, x : x + w]
    timings.per_tile.extend(t2.per_tile)
    return image, timings
