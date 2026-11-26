"""Every gas shader variant compiles (AI_LOG 2026-11-26: moving sin_turns into the
non-spinning ray code broke the spinning + emission-lines shader, which no test compiled)."""

import itertools

import pytest

from nebula.render.device import get_device
from nebula.render.gpu_march import shader_source
from tests.helpers import check


@pytest.mark.parametrize("kerr,lines,disc", list(itertools.product([False, True], repeat=3)))
def test_colour_variant_compiles(kerr, lines, disc):
    get_device().create_shader_module(code=shader_source(True, kerr=kerr, lines=lines, disc=disc))
    check(f"colour shader compiles (kerr={kerr}, lines={lines}, disc={disc})", True, True)


@pytest.mark.parametrize("kerr", [False, True])
def test_grey_variant_compiles(kerr):
    get_device().create_shader_module(code=shader_source(False, kerr=kerr))
    check(f"grey shader compiles (kerr={kerr})", True, True)
