import pathlib

import numpy as np
import pytest

import meshio

from . import helpers


@pytest.mark.parametrize(
    "mesh",
    [
        # helpers.empty_mesh,
        helpers.tri_mesh,
        helpers.quad_mesh,
        helpers.tri_quad_mesh,
        helpers.add_point_data(helpers.tri_mesh, 1, dtype=int),
        helpers.add_point_data(helpers.tri_mesh, 1, dtype=float),
        helpers.line_mesh,
        helpers.polygon_mesh,
        # helpers.add_cell_data(helpers.tri_mesh, [("a", (), np.float64)]),
        # helpers.add_cell_data(helpers.tri_mesh, [("a", (2,), np.float64)]),
        # helpers.add_cell_data(helpers.tri_mesh, [("a", (3,), np.float64)]),
    ],
)
@pytest.mark.parametrize("binary", [False, True])
def test_ply(mesh, binary, tmp_path):
    def writer(*args, **kwargs):
        return meshio.ply.write(*args, binary=binary, **kwargs)

    for k, c in enumerate(mesh.cells):
        mesh.cells[k] = meshio.CellBlock(c.type, c.data.astype(np.int32))

    helpers.write_read(tmp_path, writer, meshio.ply.read, mesh, 1.0e-12)


@pytest.mark.parametrize(
    "filename, ref_sum, ref_num_cells",
    [
        ("bun_zipper_res4.ply", 3.414583969116211e01, 948),
        ("tet.ply", 6, 4),
    ],
)
def test_reference_file(filename, ref_sum, ref_num_cells):
    this_dir = pathlib.Path(__file__).resolve().parent
    filename = this_dir / "meshes" / "ply" / filename

    mesh = meshio.read(filename)
    tol = 1.0e-2
    s = np.sum(mesh.points)
    assert abs(s - ref_sum) < tol * abs(ref_sum)
    assert len(mesh.get_cells_type("triangle")) == ref_num_cells


@pytest.mark.parametrize("binary", [False, True])
def test_line_mesh_uses_edge_element(binary, tmp_path):
    # #1394: line cells belong in an edge element, not in a face element
    # with count prefixes
    points = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 2.0]])
    mesh = meshio.Mesh(
        points, [("line", np.array([[0, 1], [1, 2]], dtype=np.int32))]
    )
    filename = tmp_path / "lines.ply"
    meshio.ply.write(filename, mesh, binary=binary)
    if not binary:
        text = filename.read_text()
        assert "element edge 2" in text
        assert "element face" not in text
    mesh2 = meshio.ply.read(filename)
    assert np.array_equal(mesh2.get_cells_type("line"), mesh.cells[0].data)


@pytest.mark.parametrize("binary", [False, True])
def test_mixed_line_triangle_mesh(binary, tmp_path):
    points = np.array(
        [[0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 2.0], [1.0, 0.0, 0.0]]
    )
    mesh = meshio.Mesh(
        points,
        [
            ("line", np.array([[0, 1], [1, 2]], dtype=np.int32)),
            ("triangle", np.array([[0, 1, 3]], dtype=np.int32)),
        ],
    )
    filename = tmp_path / "mixed.ply"
    meshio.ply.write(filename, mesh, binary=binary)
    if not binary:
        text = filename.read_text()
        assert "element edge 2" in text
        assert "element face 1" in text
    mesh2 = meshio.ply.read(filename)
    assert np.array_equal(mesh2.get_cells_type("line"), mesh.cells[0].data)
    assert np.array_equal(mesh2.get_cells_type("triangle"), mesh.cells[1].data)


def test_read_edge_element(tmp_path):
    # standard PLY with an edge element, as written by other tools
    filename = tmp_path / "std.ply"
    filename.write_text(
        "ply\n"
        "format ascii 1.0\n"
        "element vertex 4\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "element edge 2\n"
        "property int vertex1\n"
        "property int vertex2\n"
        "element face 1\n"
        "property list uchar int vertex_indices\n"
        "end_header\n"
        "0 0 0\n0 0 1\n0 0 2\n1 0 0\n"
        "0 1\n1 2\n"
        "3 0 1 3\n"
    )
    mesh = meshio.ply.read(filename)
    assert np.array_equal(mesh.get_cells_type("line"), [[0, 1], [1, 2]])
    assert np.array_equal(mesh.get_cells_type("triangle"), [[0, 1, 3]])


@pytest.mark.parametrize("binary", [False, True])
def test_no_cells(binary):
    import io

    vertices = np.random.random((30, 3))
    mesh = meshio.Mesh(vertices, [])
    file = io.BytesIO()
    mesh.write(file, "ply", binary=binary)
    mesh2 = meshio.read(io.BytesIO(file.getvalue()), "ply")
    assert np.array_equal(mesh.points, mesh2.points)
    assert len(mesh2.cells) == 0
