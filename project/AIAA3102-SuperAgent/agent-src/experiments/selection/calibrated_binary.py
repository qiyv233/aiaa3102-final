"""Monotone binary calibration fitted on grouped, out-of-fold training scores."""
import numpy as np
from scipy.special import expit, logit

class CalibratedBinary:
    def __init__(self, estimator, slope):
        if not np.isfinite(slope) or slope <= 0:
            raise ValueError("Calibration slope must be positive and finite.")
        self.estimator = estimator
        self.slope = float(slope)
        self.classes_ = estimator.classes_
        if len(self.classes_) != 2:
            raise ValueError("Expected a binary classifier.")

    def predict_proba(self, frame):
        raw = self.estimator.predict_proba(frame)
        if self.slope == 1:
            return raw
        positive = expit(self.slope * logit(np.clip(raw[:, 1], 1e-12, 1-1e-12)))
        # Preserve the estimator's tie convention even one floating-point step from 0.5.
        positive = np.where((raw[:, 1] > .5) & (positive <= .5), np.nextafter(.5, 1.), positive)
        positive = np.where((raw[:, 1] < .5) & (positive >= .5), np.nextafter(.5, 0.), positive)
        return np.column_stack((1-positive, positive))

