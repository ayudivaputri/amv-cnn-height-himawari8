# Module: JMA-style channel rules, fixed a priori from JMA practice and not tuned on radiosondes.
#   rule : B03 is kept only if the assigned pressure is >= 700 hPa, B08 only if it is < 700 hPa, B13 always.
import numpy as np

DZ = np.round(np.arange(0.0, 2.01, 0.25), 2)


def rule(ch, p):
    if ch == "B03":
        return p >= 700.0
    if ch == "B08":
        return p < 700.0
    return np.ones(len(p), bool)
