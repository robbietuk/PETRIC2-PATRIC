"""Tests for benchmarking.py that need only numpy and scipy (CIL is stubbed if missing)."""
import sys
import types
from pathlib import Path

import numpy as np
import pytest

try:
    import cil.optimisation.utilities.callbacks  # noqa: F401
except ImportError:
    stub = types.ModuleType("cil.optimisation.utilities.callbacks")
    stub.Callback = type("Callback", (), {"__init__": lambda self, verbose=1: None})
    for name in ["cil", "cil.optimisation", "cil.optimisation.utilities"]:
        sys.modules.setdefault(name, types.ModuleType(name))
    sys.modules["cil.optimisation.utilities"].callbacks = stub
    sys.modules["cil.optimisation.utilities.callbacks"] = stub

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarking import DataPassLogger, PetricMetrics, passes_to_threshold  # noqa: E402


class Img:
    def __init__(self, arr):
        self.arr = np.asarray(arr, dtype=float)

    def as_array(self):
        return self.arr


def make_dataset(tmp_path):
    ref = np.full((4, 4, 4), 2.0)
    whole = np.zeros_like(ref, dtype=bool)
    whole[1:3, 1:3, 1:3] = True
    bg = np.zeros_like(ref, dtype=bool)
    bg[0] = True
    voi = np.zeros_like(ref, dtype=bool)
    voi[2, 2, 2] = True
    return types.SimpleNamespace(reference_image=Img(ref), whole_object_mask=Img(whole), background_mask=Img(bg),
                                 voi_masks={"hot": Img(voi)}, path=tmp_path / "Fake_Dataset")


class FakeAlgo:
    def __init__(self, dataset, num_subsets=4):
        self.dataset = dataset
        self.iteration = 0
        self.max_iteration = np.inf
        self.num_subsets = num_subsets
        self.x = Img(np.zeros((4, 4, 4)))

    @property
    def epoch(self):
        return self.iteration // self.num_subsets

    @property
    def data_passes(self):
        # as main.Submission after `iteration` updates: the first update of each epoch is a full
        # gradient refresh (num_subsets subset gradients), every other update one subset gradient
        full = -(-self.iteration // self.num_subsets)
        subset = self.iteration - full
        return (full * self.num_subsets + subset) / self.num_subsets


def test_metrics_zero_for_reference(tmp_path):
    ds = make_dataset(tmp_path)
    m = PetricMetrics(ds)
    assert m.keys() == ["RMSE_whole_object", "RMSE_background", "AEM_VOI_hot"]
    assert all(v == 0 for v in m(ds.reference_image).values())
    # 10% error everywhere -> RMSE/mean = 0.1
    assert m(Img(np.full((4, 4, 4), 2.2)))["RMSE_whole_object"] == pytest.approx(0.1)


def test_logger_and_passes_to_threshold(tmp_path):
    ds = make_dataset(tmp_path)
    algo = FakeAlgo(ds)
    logger = DataPassLogger(outdir=tmp_path)
    for it in range(30):
        algo.iteration = it
        # converge to the reference from iteration 12 on
        algo.x = ds.reference_image if it >= 12 else Img(np.zeros((4, 4, 4)))
        logger(algo)
    logger._file.close()
    csv_file = tmp_path / "data_passes_Fake_Dataset.csv"
    assert csv_file.is_file()
    # iteration 12 with 4 subsets: 3 full refreshes (12 subset grads) + 9 subset updates = 21/4 passes
    assert passes_to_threshold(csv_file) == pytest.approx(5.25)


def test_never_converges(tmp_path):
    ds = make_dataset(tmp_path)
    algo = FakeAlgo(ds)
    logger = DataPassLogger(outdir=tmp_path)
    for it in range(15):
        algo.iteration = it
        logger(algo)
    logger._file.close()
    assert passes_to_threshold(tmp_path / "data_passes_Fake_Dataset.csv") is None
