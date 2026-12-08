"""Machine-independent benchmarking helpers for PETRIC algorithms.

PETRIC scores wall-clock time. For research comparisons we instead count *data
passes*: the number of subset-gradient evaluations divided by the number of
subsets. One data pass costs one forward and one back projection of the whole
data set, whatever the machine.

Algorithm epochs and data passes differ. PATRIC refreshes the full SVRG gradient
at the start of every epoch, so one PATRIC epoch costs about 2 data passes.

Usage (in main.py)::

    from benchmarking import DataPassLogger
    submission_callbacks = [DataPassLogger()]

main.py only registers it when the environment variable ``PETRIC_LOG_DATA_PASSES`` is set,
because submission callbacks run inside the PETRIC timing.

An algorithm is supported if it exposes ``data_passes`` (float), ``epoch`` (int)
and ``dataset`` (the PETRIC ``Dataset``). Each run writes
``<outdir>/data_passes_<dataset>.csv`` with one row per logged iteration:
iteration, epoch, data passes, the PETRIC metrics and whether all of them are
under threshold. ``passes_to_threshold`` reads that file back.
"""
import csv
import weakref
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_erosion

from cil.optimisation.utilities import callbacks

# Same values as petric.QualityMetrics.THRESHOLD (PETRIC2 wiki)
THRESHOLD = {"AEM_VOI": 0.005, "RMSE_whole_object": 0.01, "RMSE_background": 0.01}
THRESHOLD_WINDOW = 10


def _threshold_for(tag: str) -> float:
    return THRESHOLD["AEM_VOI"] if tag.startswith("AEM_VOI_") else THRESHOLD[tag]


class PetricMetrics:
    """The PETRIC2 metrics (same formulas as petric.QualityMetrics.evaluate), without TensorBoard."""
    def __init__(self, dataset):
        self.ref = dataset.reference_image.as_array()
        self.whole = np.where(dataset.whole_object_mask.as_array())
        self.background = np.where(dataset.background_mask.as_array())
        self.vois = {name: np.where(mask.as_array()) for name, mask in sorted(dataset.voi_masks.items())}
        self.norm = self.ref[self.background].mean()

    def keys(self) -> list[str]:
        return ["RMSE_whole_object", "RMSE_background"] + [f"AEM_VOI_{name}" for name in self.vois]

    def __call__(self, image) -> dict[str, float]:
        x = image.as_array()
        out = {
            "RMSE_whole_object": np.sqrt(np.mean((self.ref[self.whole] - x[self.whole])**2)) / self.norm,
            "RMSE_background": np.sqrt(np.mean((self.ref[self.background] - x[self.background])**2)) / self.norm}
        for name, idx in self.vois.items():
            out[f"AEM_VOI_{name}"] = abs(x[idx].mean() - self.ref[idx].mean()) / self.norm
        return out


class DataPassLogger(callbacks.Callback):
    """Log data passes, epochs and PETRIC metrics to a CSV file, one file per data set.

    Parameters
    ----------
    outdir : directory for the CSV files; defaults to petric.OUTDIR
    interval : log every `interval` iterations (the last iteration is always logged)
    """
    def __init__(self, outdir=None, interval: int = 1, verbose: int = 0):
        super().__init__(verbose)
        self.outdir = outdir
        self.interval = interval
        self._algo_ref = None
        self._file = None

    def _start(self, algo):
        if self._file is not None:
            self._file.close()
        outdir = self.outdir
        if outdir is None:
            from petric import OUTDIR
            outdir = OUTDIR
        outdir = Path(outdir)
        outdir.mkdir(parents=True, exist_ok=True)
        dataset = algo.dataset
        name = Path(dataset.path).name
        self._metrics = PetricMetrics(dataset) if dataset.reference_image is not None else None
        self._file = (outdir / f"data_passes_{name}.csv").open("w", buffering=1, newline="")
        self._csv = csv.writer(self._file)
        keys = self._metrics.keys() if self._metrics else []
        self._csv.writerow(["iteration", "epoch", "data_passes", *keys, "all_under_threshold"])
        self._algo_ref = weakref.ref(algo)

    def __call__(self, algo):
        # compare identity via a weak reference: `id()` can be reused by a new algorithm
        # once the previous one is deleted (as petric.py does between data sets)
        if self._algo_ref is None or self._algo_ref() is not algo:
            self._start(algo)
        if algo.iteration % self.interval and algo.iteration != algo.max_iteration:
            return
        row = [algo.iteration, algo.epoch, f"{algo.data_passes:.4f}"]
        if self._metrics is not None:
            values = self._metrics(algo.x)
            row += [f"{v:.6g}" for v in values.values()]
            row.append(int(all(v <= _threshold_for(k) for k, v in values.items())))
        else:
            row.append("")
        self._csv.writerow(row)


def passes_to_threshold(csv_file, window: int = THRESHOLD_WINDOW) -> float | None:
    """Data passes at the first logged row from which all metrics stay under threshold for `window` rows.

    Mirrors petric.QualityMetrics.pass_index. Returns None if the run never got there.
    Log with interval=1 so that `window` rows means `window` iterations, as in PETRIC.
    """
    with open(csv_file, newline="") as f:
        rows = list(csv.DictReader(f))
    passed = np.array([r["all_under_threshold"] == "1" for r in rows])
    if passed.size < window:
        return None
    res = binary_erosion(passed, structure=np.ones(window), origin=-(window // 2))
    hits = np.where(res)[0]
    return float(rows[hits[0]]["data_passes"]) if hits.size else None
