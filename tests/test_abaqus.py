import pathlib

import numpy as np
import pytest

import meshio

from . import helpers


@pytest.mark.parametrize(
    "mesh",
    [
        helpers.empty_mesh,
        helpers.tri_mesh,
        helpers.triangle6_mesh,
        helpers.quad_mesh,
        helpers.quad8_mesh,
        helpers.tri_quad_mesh,
        helpers.tet_mesh,
        helpers.tet10_mesh,
        helpers.hex_mesh,
        helpers.hex20_mesh,
    ],
)
def test(mesh, tmp_path):
    helpers.write_read(tmp_path, meshio.abaqus.write, meshio.abaqus.read, mesh, 1.0e-15)


@pytest.mark.parametrize(
    "filename, ref_sum, ref_num_cells, ref_num_cell_sets",
    [
        ("UUea.inp", 4950.0, 50, 10),
        ("nle1xf3c.inp", 32.215275528, 12, 3),
        ("element_elset.inp", 6.0, 2, 3),
        ("wInclude_main.inp", 1.5, 2, 0),
    ],
)
def test_reference_file(filename, ref_sum, ref_num_cells, ref_num_cell_sets):
    this_dir = pathlib.Path(__file__).resolve().parent
    filename = this_dir / "meshes" / "abaqus" / filename

    mesh = meshio.read(filename)

    assert np.isclose(np.sum(mesh.points), ref_sum)
    assert sum(len(cells.data) for cells in mesh.cells) == ref_num_cells
    assert len(mesh.cell_sets) == ref_num_cell_sets


@pytest.mark.parametrize(
    "etype, meshio_type",
    [
        ("CPE4", "quad"),
        ("CPE4R", "quad"),
        ("CPS4I", "quad"),
        ("CAX4", "quad"),
        ("CPE3", "triangle"),
        ("CAX3H", "triangle"),
        ("CPS8", "quad8"),
        ("CPS8R", "quad8"),
        ("CPE8R", "quad8"),
        ("CAX8", "quad8"),
        ("CPS6", "triangle6"),
        ("CAX6H", "triangle6"),
    ],
)
def test_2d_continuum_element_types(etype, meshio_type, tmp_path):
    from meshio._common import num_nodes_per_cell

    num_nodes = num_nodes_per_cell[meshio_type]
    nodes = "\n".join(
        f"{i + 1}, {float(i)}, 0.0" for i in range(num_nodes)
    )
    conn = ", ".join(str(i + 1) for i in range(num_nodes))
    filepath = tmp_path / "test.inp"
    filepath.write_text(
        f"*Node\n{nodes}\n*Element, type={etype}\n1, {conn}\n"
    )
    mesh = meshio.abaqus.read(filepath)
    assert len(mesh.cells) == 1
    assert mesh.cells[0].type == meshio_type
    assert mesh.cells[0].data.tolist() == [list(range(num_nodes))]


def test_elset(tmp_path):
    points = np.array(
        [[1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [2.0, 0.5, 0.0], [0.0, 0.5, 0.0]]
    )
    cells = [
        ("triangle", np.array([[0, 1, 2]])),
        ("triangle", np.array([[0, 1, 3]])),
    ]
    cell_sets = {
        "right": [np.array([0]), np.array([])],
        "left": [np.array([]), np.array([1])],
    }
    mesh_ref = meshio.Mesh(points, cells, cell_sets=cell_sets)

    filepath = tmp_path / "test.inp"
    meshio.abaqus.write(filepath, mesh_ref)
    mesh = meshio.abaqus.read(filepath)

    assert np.allclose(mesh_ref.points, mesh.points)

    assert len(mesh_ref.cells) == len(mesh.cells)
    for ic, cell in enumerate(mesh_ref.cells):
        assert cell.type == mesh.cells[ic].type
        assert np.allclose(cell.data, mesh.cells[ic].data)

    assert sorted(mesh_ref.cell_sets.keys()) == sorted(mesh.cell_sets.keys())
    for k, v in mesh_ref.cell_sets.items():
        for ic in range(len(mesh_ref.cells)):
            assert np.allclose(v[ic], mesh.cell_sets[k][ic])
