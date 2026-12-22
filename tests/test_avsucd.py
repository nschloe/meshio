import numpy as np
import pytest

import meshio

from . import helpers


@pytest.mark.parametrize(
    "mesh",
    [
        helpers.empty_mesh,
        helpers.tri_mesh,
        helpers.quad_mesh,
        helpers.tri_quad_mesh,
        helpers.tet_mesh,
        helpers.hex_mesh,
        helpers.add_cell_data(
            helpers.tri_mesh,
            [("avsucd:material", (), int), ("a", (), float), ("b", (3,), float)],
        ),
        helpers.add_point_data(helpers.add_point_data(helpers.tri_mesh, 1), 3),
    ],
)
def test(mesh, tmp_path):
    helpers.write_read(tmp_path, meshio.avsucd.write, meshio.avsucd.read, mesh, 1.0e-13)


@pytest.mark.parametrize(
    "point_count,with_cells",
    [(0, False), (1, False), (1, True), (2, False), (2, True)],
)
def test_small_point_cloud_roundtrip(point_count, with_cells, tmp_path):
    points = np.arange(point_count * 3, dtype=float).reshape(-1, 3) + 0.25
    cells = (
        [("vertex", np.arange(point_count).reshape(-1, 1))]
        if with_cells and point_count
        else []
    )
    mesh = meshio.Mesh(
        points,
        cells,
        point_data={"velocity": points * 2.0, "temperature": points[:, 0]},
    )
    path = tmp_path / "points.inp"
    meshio.write(path, mesh, file_format="avsucd")
    restored = meshio.read(path, file_format="avsucd")

    assert restored.points.shape == (point_count, 3)
    np.testing.assert_allclose(restored.points, points)
    assert len(restored.cells) == len(mesh.cells)
    for actual, expected in zip(restored.cells, mesh.cells):
        assert actual.type == expected.type
        np.testing.assert_array_equal(actual.data, expected.data)
    for name, expected in mesh.point_data.items():
        np.testing.assert_array_equal(restored.point_data[name], expected)


def test_single_node_with_nonsequential_id(tmp_path):
    path = tmp_path / "single.inp"
    path.write_text(
        "1 1 3 1 0\n"
        "42 1.25 -2.5 3.75\n"
        "7 9 pt 42\n"
        "1 3\n"
        "velocity, m/s\n"
        "42 0.5 1.5 2.5\n"
        "1 1\n"
        "distance, m\n"
        "7 2.25\n"
    )
    restored = meshio.read(path, file_format="avsucd")
    np.testing.assert_array_equal(restored.points, [[1.25, -2.5, 3.75]])
    np.testing.assert_array_equal(restored.cells[0].data, [[0]])
    assert restored.cells[0].type == "vertex"
    np.testing.assert_array_equal(restored.point_data["velocity"], [[0.5, 1.5, 2.5]])
    np.testing.assert_array_equal(restored.cell_data["distance"][0], [2.25])
    np.testing.assert_array_equal(restored.cell_data["avsucd:material"][0], [9])
