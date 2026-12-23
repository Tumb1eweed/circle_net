"""Load author-provided circle centers after verifying HDF5 sample alignment."""

import hashlib
import io
from pathlib import Path
import zipfile

import h5py
import numpy as np


def load_center_ground_truth(dataset, archive, h5_path):
    archive = Path(archive)
    with zipfile.ZipFile(archive) as source:
        with h5py.File(io.BytesIO(source.read("data.hdf5")), "r") as annotated:
            with h5py.File(h5_path, "r") as current:
                for key in ("data_l0", "data_l1"):
                    if not np.array_equal(current[key][:], annotated[key][:]):
                        raise ValueError(f"Center annotations do not match current {key}")
                if not np.allclose(current["data_l2"][:], annotated["data_l2"][:],
                                   rtol=0, atol=2e-7):
                    raise ValueError("Center annotations use different normals")
            centers = annotated["data_l3"][:].astype(np.float64)
            positive = (annotated["data_l0"][:, :, 3] == 1).any(axis=1)
        shapes = ("curve_3mm", "curve_10mm", "plane_3mm", "plane_10mm")
        if centers.shape != (972, 3) or not np.isfinite(centers).all():
            raise ValueError("Expected 972 finite XYZ center annotations")
        grid = np.array([[-0.8 + 0.2 * x, -0.8 + 0.2 * z]
                         for z in range(9) for x in range(9)])
        for group in range(12):
            section = slice(81 * group, 81 * (group + 1))
            valid = positive[section]
            if not np.array_equal(valid, np.arange(81) < 80):
                raise ValueError(f"Unexpected positive/negative layout in group {group}")
            if not np.allclose(centers[section][valid][:, (0, 2)], grid[valid],
                               rtol=0, atol=1e-12):
                raise ValueError(f"Unexpected center grid in group {group}")
            text = np.loadtxt(io.BytesIO(source.read(shapes[group // 3] + "_gt_center.txt")))
            if not np.allclose(centers[section], text, rtol=0, atol=5.1e-7):
                raise ValueError(f"HDF5 centers disagree with text for group {group}")
    ids = np.asarray(dataset.ids)
    if not np.array_equal(positive[ids], dataset.radius_codes.numpy() >= 0):
        raise ValueError("Dataset sample IDs do not match center annotations")
    metadata = {
        "archive": str(archive.resolve()),
        "archive_sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
        "field": "data_l3",
        "definition": "author-provided GT centers; fixed x/z grid, y is midpoint of clean GT boundary y extrema",
        "alignment": "data_l0 and data_l1 exactly equal; normals agree within 2e-7; all center text files agree within rounding",
        "negative_centers": "zero placeholders excluded using boundary/radius labels",
        "coordinate_unit": "raw HDF5 coordinate unit; millimeter conversion unconfirmed",
    }
    return centers[ids], metadata
