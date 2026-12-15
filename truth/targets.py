"""Truth-side targets from the exact twin outcome Y(a') (data/queries.py). Only eval/ and scripts may import this;
features/ and detect/ must not."""
import numpy as np


def event_errors(wm, z, y_cf, T_R, T_O):
    y_cf_std = wm.to_std(z, y_cf)
    return ((T_R - y_cf_std) ** 2).sum(1), ((T_O - y_cf_std) ** 2).sum(1)
