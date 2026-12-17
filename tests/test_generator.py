import numpy as np
import pytest

from acrl.complexity import ComplexityNormalizer
from acrl.curriculum import InstancePool
from acrl.generator import CCPPInstanceGenerator, pairwise_iou, perlin_3d, stage_band


@pytest.fixture(scope="module")
def generator():
    # Fixed lightweight normalizer so module tests run fast and deterministically.
    norm = ComplexityNormalizer(tbc_raw_min=4.0, tbc_raw_max=64.0, shc_raw_min=0.01, shc_raw_max=0.25)
    return CCPPInstanceGenerator(size=64, h_omega=8, normalizer=norm)


def test_perlin_3d_random_phase_produces_distinct_fields():
    a = perlin_3d(np.random.default_rng(0), 6, 32, 32, phase=(0.0, 0.0, 0.0))
    b = perlin_3d(np.random.default_rng(0), 6, 32, 32, phase=(3.7, 11.2, 5.9))
    assert a.shape == b.shape
    assert not np.allclose(a, b)
    assert np.isclose(a.mean(), b.mean(), atol=0.15)  # same stationary distribution


def test_shc_scales_linearly_with_amplitude(generator):
    rng = np.random.default_rng(1)
    ws = generator.generate_base_workspace(rng)
    flow1, _ = generator.match_flow(rng, ws, shc_band=(2.0, 3.0))
    s1 = generator._shc_fn(flow1, workspace=ws)
    s2 = generator._shc_fn(flow1 * 2.5, workspace=ws)
    assert s2 == pytest.approx(2.5 * s1, rel=1e-5)


def test_match_workspace_reaches_medium_band(generator):
    rng = np.random.default_rng(2)
    ws, meta = generator.match_workspace(rng, tbc_band=(3.0, 4.0), tol=0.10, max_steps=12)
    t_val = generator.normalizer.normalize_tbc(generator._tbc_fn(ws))
    assert 3.0 <= t_val <= 4.0 or meta["tbc_rel_err"] <= 0.10
    assert ws.mean() >= generator.min_free_ratio


def test_sample_target_within_10pct_or_band(generator):
    rng = np.random.default_rng(3)
    inst = generator.sample_target(tbc_target=4.0, shc_target=5.0, rng=rng, tol=0.10)
    assert inst.workspace.shape == (64, 64)
    assert inst.flow.shape == (8, 64, 64, 2)
    assert 3.0 <= inst.tbc <= 5.0 or abs(inst.tbc - 4.0) / 4.0 <= 0.10
    assert 4.0 <= inst.shc <= 6.0 or abs(inst.shc - 5.0) / 5.0 <= 0.10
    assert inst.meta["flow_amp"] > 0


def test_within_band_diversity_across_random_seeds(generator):
    rng = np.random.default_rng(4)
    tb, sb = stage_band(4)
    insts = [generator.sample(tb, sb, rng=rng) for _ in range(4)]
    ious = pairwise_iou(insts)
    assert ious < 0.85  # topologically distinct even within the same band
    phases = {tuple(x.meta["flow_phase"]) for x in insts}
    assert len(phases) == 4


def test_instance_pool_roundtrip_preserves_meta(tmp_path, generator):
    rng = np.random.default_rng(5)
    inst = generator.sample_target(3.5, 3.5, rng=rng)
    pool = InstancePool([inst], (3.0, 4.0), (3.0, 4.0))
    path = tmp_path / "pool.npz"
    pool.save(path, generator.normalizer)
    loaded, norm = InstancePool.load(path)
    assert len(loaded) == 1
    assert np.array_equal(loaded.instances[0].workspace, inst.workspace)
    assert np.allclose(loaded.instances[0].flow, inst.flow)
    assert loaded.instances[0].meta["morph_ops"] == inst.meta["morph_ops"]
    assert norm == generator.normalizer
