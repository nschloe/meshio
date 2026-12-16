import numpy as np
import pytest

import meshio

from . import helpers


@pytest.mark.parametrize(
    "mesh",
    [helpers.empty_mesh, helpers.tri_mesh],
)
@pytest.mark.parametrize(
    "binary, tol",
    [
        (False, 1.0e-15),
        # binary STL only operates in single precision
        (True, 1.0e-8),
    ],
)
def test_stl(mesh, binary, tol, tmp_path):
    def writer(*args, **kwargs):
        return meshio.stl.write(*args, binary=binary, **kwargs)

    helpers.write_read(tmp_path, writer, meshio.stl.read, mesh, tol)


def test_no_triangle_warning_lists_found_cell_types(tmp_path, monkeypatch):
    warnings = []
    monkeypatch.setattr(meshio.stl._stl, "warn", warnings.append)

    points = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 1.0, 0.0],
            [2.0, 0.0, 0.0],
            [2.0, 1.0, 0.0],
        ]
    )
    mesh = meshio.Mesh(points, [("triangle6", np.array([[0, 1, 2, 3, 4, 5]]))])
    meshio.stl.write(tmp_path / "out.stl", mesh)
    assert warnings == [
        "STL can only write triangle cells. No triangle cells found (found: triangle6)."
    ]

    warnings.clear()
    multi_mesh = meshio.Mesh(
        points,
        [
            ("triangle6", np.array([[0, 1, 2, 3, 4, 5]])),
            ("quad", np.array([[0, 1, 2, 3]])),
        ],
    )
    meshio.stl.write(tmp_path / "out_multi.stl", multi_mesh)
    assert warnings == [
        "STL can only write triangle cells. No triangle cells found "
        "(found: quad, triangle6)."
    ]

    warnings.clear()
    meshio.stl.write(tmp_path / "out_empty.stl", helpers.empty_mesh)
    assert warnings == [
        "STL can only write triangle cells. No triangle cells found (found: none)."
    ]

    warnings.clear()
    mixed_mesh = meshio.Mesh(
        points,
        [
            ("triangle", np.array([[0, 1, 2]])),
            ("quad", np.array([[0, 1, 2, 3]])),
        ],
    )
    meshio.stl.write(tmp_path / "out_mixed.stl", mixed_mesh)
    assert warnings == ["STL can only write triangle cells. Discarding quad."]

    warnings.clear()
    multi_tri_mesh = meshio.Mesh(
        points,
        [
            ("triangle", np.array([[0, 1, 2]])),
            ("triangle", np.array([[1, 2, 3]])),
        ],
    )
    meshio.stl.write(tmp_path / "out_multi_tri.stl", multi_tri_mesh)
    assert warnings == []
