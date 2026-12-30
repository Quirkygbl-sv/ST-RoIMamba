# Applies fold-specific EEG preprocessing.

from dataclasses import dataclass
import numpy as np
from scipy.signal import butter, filtfilt

from data.readers import PICKS20, require


@dataclass(frozen=True)
class SensorView:
    dataset: object
    picks: tuple
    bandpass: bool
    mean: float
    scale: float

    @classmethod
    def fit(cls, dataset, fold, profile="full", *, refit=False):
        require(profile in {"full", "msvtnet", "zscore"}, profile)
        openset = profile == "msvtnet" and dataset.name == "openbmi"
        require(not (profile == "msvtnet" and dataset.name == "ma2020"),
                "Ma2020 has no published MSVTNet profile. Use full or zscore.")
        picks = tuple(PICKS20 if openset else dataset.channels)
        mean, scale = 0., 1.
        if profile == "zscore" or (profile == "msvtnet" and dataset.name == "bcic2a"):
            ids = np.r_[fold.train, fold.val] if refit else fold.train
            count, total, squares = 0, 0., 0.
            for x, _ in dataset.batches(ids, unit="uV"):
                count += x.size
                total += x.sum(dtype=np.float64)
                squares += np.square(x, dtype=np.float64).sum()
            mean = total/count
            var = squares/count - mean**2
            require(np.isfinite(var) and var > 0, "zero or invalid EEG variance")
            scale = float(np.sqrt(var))
        return cls(dataset, picks, openset, mean, scale)

    def read(self, ids):
        x, y = self.dataset.read(ids, picks=self.picks, unit="uV")
        if self.bandpass:
            b, a = butter(5, [4, 30], btype="bandpass", fs=self.dataset.hz)
            x = filtfilt(b, a, x, axis=-1)
        return np.ascontiguousarray((x-self.mean)/self.scale, dtype=np.float32), y

    def batches(self, ids, batch_size=64):
        require(batch_size > 0, "batch size")
        for i in range(0, len(ids), batch_size):
            yield self.read(ids[i:i+batch_size])
