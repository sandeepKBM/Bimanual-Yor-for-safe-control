"""backends/house/ocs/measurement.py -- the measurement record and the measurement-source interface of ocs.anchored (its sources: anchored.BlobPlaneSource,
fp_source.RecordedFPSource).  SIMULATION ONLY.  anchored re-exports both names.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from world_model.v2.core.object_state import Source, WorldState


@dataclass
class Measurement:
    t: float
    p: np.ndarray                           # (3,) position in the parent frame
    r: float                                # set radius of the position [m] (calibrated or prior)
    R: np.ndarray | None = None             # (3, 3) parent-frame rotation, if the source measures it
    r_rot: float = 0.10                     # rotation bound [rad] (of R, or of the contact prior when R is None)
    source: Source = Source.PRIOR
    extra: dict = field(default_factory=dict)


class MeasurementSource:
    name = "source"
    source = Source.PRIOR

    def reset(self, view=None):
        pass

    def measure(self, view, ws: WorldState, model, t: float) -> Measurement | None:     # model: anchored.ObjectModel
        raise NotImplementedError
