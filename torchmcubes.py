"""CPU marching-cubes compatibility layer for TripoSR on Windows.

The upstream torchmcubes extension needs a C++ compiler. This uses the
installed scikit-image implementation for surface extraction instead.
"""

import numpy as np
import torch
from skimage.measure import marching_cubes as extract_surface


def marching_cubes(volume, threshold):
    field = volume.detach().cpu().numpy().astype(np.float32, copy=False)
    vertices, faces, _, _ = extract_surface(field, level=float(threshold))
    # TripoSR's helper reverses the coordinate order returned by torchmcubes.
    vertices = np.ascontiguousarray(vertices[:, ::-1])
    # Reversing the coordinate axes changes handedness; reverse triangle
    # winding too, otherwise the exported surface has inward normals.
    faces = np.ascontiguousarray(faces[:, ::-1])
    return torch.from_numpy(vertices.copy()), torch.from_numpy(faces.astype(np.int64, copy=False))
