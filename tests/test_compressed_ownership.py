"""Concurrency contract for compressed HDF5 sparse columns."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from isocline import _windows


def test_hdf5_owns_each_direct_read(tmp_path):
    h5py = pytest.importorskip("h5py")
    from h5py._objects import phil

    class CheckedColumn:
        def __init__(self, column):
            self.column = column
            self.id = self
            self.chunks = column.chunks
            self.dtype = column.dtype

        def __len__(self):
            return len(self.column)

        def read_direct_chunk(self, offset):
            assert phil._is_owned()
            return self.column.id.read_direct_chunk(offset)

    values = np.arange(624, dtype=np.float64)
    with h5py.File(tmp_path / "data.h5", "w") as f:
        column = f.create_dataset("data", data=values, chunks=(197,), compression="gzip")
        f.flush()
        reader = _windows._Inflate(CheckedColumn(column))
        with ThreadPoolExecutor(max_workers=2) as pool:
            first = reader.plan(pool, 0, 297)()
            rest = reader.plan(pool, 297, len(column))()
        np.testing.assert_array_equal(np.concatenate((first, rest)), values)
