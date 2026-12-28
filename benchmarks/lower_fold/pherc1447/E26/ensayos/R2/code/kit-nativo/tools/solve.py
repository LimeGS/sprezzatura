"""Trilinear sampling shared with the E23 reference."""

import numpy as np
from scipy.ndimage import map_coordinates


def sample(vol, p):
    return map_coordinates(
        vol,
        np.moveaxis(p[..., ::-1], -1, 0),
        order=1,
        output="d",
        mode="constant",
        cval=np.nan,
    )
