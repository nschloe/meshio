import copy
import pathlib
from functools import partial

import numpy as np
import pytest

import meshio

from . import helpers


def gmsh_periodic():
    mesh = copy.deepcopy(helpers.quad_mesh)
    trns = [0] * 16  # just for io testing
    mesh.gmsh_periodic = [
        [0, (3, 1), None, [[2, 0]]],
        [0, (4, 6), None, [[3, 5]]],
        [1, (2, 1), trns, [[5, 0], [4, 1], [4, 2]]],
    ]
    return mesh


@pytest.mark.parametrize(
    "mesh",
    [
        # helpers.empty_mesh,
        helpers.line_mesh,
        helpers.tri_mesh,
        helpers.triangle6_mesh,
        helpers.quad_mesh,
        helpers.quad8_mesh,
        # helpers.tri_quad_mesh,
        helpers.tet_mesh,
        helpers.tet10_mesh,
        helpers.hex_mesh,
        helpers.hex20_mesh,
        helpers.add_point_data(helpers.tri_mesh, 1),
        helpers.add_point_data(helpers.tri_mesh, 3),
        helpers.add_point_data(helpers.tri_mesh, 9),
        helpers.add_cell_data(helpers.tri_mesh, [("a", (), np.float64)]),
        helpers.add_cell_data(helpers.tri_mesh, [("a", (3,), np.float64)]),
        helpers.add_cell_data(helpers.tri_mesh, [("a", (9,), np.float64)]),
        helpers.add_field_data(helpers.tri_mesh, [1, 2], int),
        helpers.add_field_data(helpers.tet_mesh, [1, 3], int),
        helpers.add_field_data(helpers.hex_mesh, [1, 3], int),
        gmsh_periodic(),
    ],
)
@pytest.mark.parametrize("binary", [False, True])
def test_gmsh22(mesh, binary, tmp_path):
    writer = partial(meshio.gmsh.write, fmt_version="2.2", binary=binary)
    helpers.write_read(tmp_path, writer, meshio.gmsh.read, mesh, 1.0e-15)


@pytest.mark.parametrize(
    "mesh",
    [
        helpers.tri_mesh,
        helpers.triangle6_mesh,
        helpers.quad_mesh,
        helpers.quad8_mesh,
        # helpers.tri_quad_mesh,
        helpers.tet_mesh,
        helpers.tet10_mesh,
        helpers.hex_mesh,
        helpers.hex20_mesh,
        helpers.add_point_data(helpers.tri_mesh, 1),
        helpers.add_point_data(helpers.tri_mesh, 3),
        helpers.add_point_data(helpers.tri_mesh, 9),
        helpers.add_cell_data(helpers.tri_mesh, [("a", (), np.float64)]),
        helpers.add_cell_data(helpers.tri_mesh, [("a", (3,), np.float64)]),
        helpers.add_cell_data(helpers.tri_mesh, [("a", (9,), np.float64)]),
        helpers.add_field_data(helpers.tri_mesh, [1, 2], int),
        helpers.add_field_data(helpers.tet_mesh, [1, 3], int),
        helpers.add_field_data(helpers.hex_mesh, [1, 3], int),
    ],
)
@pytest.mark.parametrize("binary", [False, True])
def test_gmsh40(mesh, binary, tmp_path):
    writer = partial(meshio.gmsh.write, fmt_version="4.0", binary=binary)

    helpers.write_read(tmp_path, writer, meshio.gmsh.read, mesh, 1.0e-15)


@pytest.mark.parametrize(
    "mesh",
    [
        helpers.tri_mesh,
        helpers.triangle6_mesh,
        helpers.quad_mesh,
        helpers.quad8_mesh,
        # helpers.tri_quad_mesh,
        helpers.tet_mesh,
        helpers.tet10_mesh,
        helpers.hex_mesh,
        helpers.hex20_mesh,
        helpers.add_point_data(helpers.tri_mesh, 1),
        helpers.add_point_data(helpers.tri_mesh, 3),
        helpers.add_point_data(helpers.tri_mesh, 9),
        helpers.add_cell_data(helpers.tri_mesh, [("a", (), np.float64)]),
        helpers.add_cell_data(helpers.tri_mesh, [("a", (3,), np.float64)]),
        helpers.add_cell_data(helpers.tri_mesh, [("a", (9,), np.float64)]),
        helpers.add_field_data(helpers.tri_mesh, [1, 2], int),
        helpers.add_field_data(helpers.tet_mesh, [1, 3], int),
        helpers.add_field_data(helpers.hex_mesh, [1, 3], int),
        gmsh_periodic(),
    ],
)
@pytest.mark.parametrize("binary", [False, True])
def test_gmsh41(mesh, binary, tmp_path):
    writer = partial(meshio.gmsh.write, fmt_version="4.1", binary=binary)
    helpers.write_read(tmp_path, writer, meshio.gmsh.read, mesh, 1.0e-15)


def test_generic_io(tmp_path):
    helpers.generic_io(tmp_path / "test.msh")
    # With additional, insignificant suffix:
    helpers.generic_io(tmp_path / "test.0.msh")


@pytest.mark.parametrize(
    "filename, ref_sum, ref_num_cells",
    [("insulated-2.2.msh", 2.001762136876221, [21, 111])],
)
@pytest.mark.parametrize("binary", [False, True])
def test_reference_file(filename, ref_sum, ref_num_cells, binary, tmp_path):
    this_dir = pathlib.Path(__file__).resolve().parent
    filename = this_dir / "meshes" / "msh" / filename
    mesh = meshio.read(filename)
    tol = 1.0e-2
    s = mesh.points.sum()
    assert abs(s - ref_sum) < tol * ref_sum
    assert [c.type for c in mesh.cells] == ["line", "triangle"]
    assert [len(c.data) for c in mesh.cells] == ref_num_cells
    assert list(map(len, mesh.cell_data["gmsh:geometrical"])) == ref_num_cells
    assert list(map(len, mesh.cell_data["gmsh:physical"])) == ref_num_cells

    writer = partial(meshio.gmsh.write, fmt_version="2.2", binary=binary)
    helpers.write_read(tmp_path, writer, meshio.gmsh.read, mesh, 1.0e-15)


@pytest.mark.parametrize(
    "filename, ref_sum, ref_num_cells, ref_num_cells_in_cell_sets",
    [
        (
            "insulated-4.1.msh",
            2.001762136876221,
            {"line": 21, "triangle": 111},
            {"line": 27, "triangle": 120},
        )
    ],
    # Note that testing on number of cells in
    # cell_sets_dict will count both cells associated with physical tags, and
    # bounding entities.
)
@pytest.mark.parametrize("binary", [False, True])
def test_reference_file_with_entities(
    filename, ref_sum, ref_num_cells, ref_num_cells_in_cell_sets, binary, tmp_path
):
    this_dir = pathlib.Path(__file__).resolve().parent
    filename = this_dir / "meshes" / "msh" / filename

    mesh = meshio.read(filename)
    tol = 1.0e-2
    s = mesh.points.sum()
    assert abs(s - ref_sum) < tol * ref_sum
    assert {k: len(v) for k, v in mesh.cells_dict.items()} == ref_num_cells
    assert {
        k: len(v) for k, v in mesh.cell_data_dict["gmsh:physical"].items()
    } == ref_num_cells

    writer = partial(meshio.gmsh.write, fmt_version="4.1", binary=binary)

    num_cells = {k: 0 for k in ref_num_cells_in_cell_sets}
    for vv in mesh.cell_sets_dict.values():
        for k, v in vv.items():
            num_cells[k] += len(v)
    assert num_cells == ref_num_cells_in_cell_sets

    helpers.write_read(tmp_path, writer, meshio.gmsh.read, mesh, 1.0e-15)


def _write_msh42_entities_file(path, binary):
    c_int = np.dtype("i")
    c_size_t = np.dtype("u8")
    c_double = np.dtype("d")

    def write_vals(fh, vals, dtype):
        arr = np.asarray(vals, dtype=dtype)
        if binary:
            arr.tofile(fh)
        else:
            fh.write((" ".join(str(x) for x in arr.tolist()) + " ").encode())

    with open(path, "wb") as fh:
        fh.write(b"$MeshFormat\n")
        fh.write(f"4.2 {1 if binary else 0} 8\n".encode())
        if binary:
            np.array([1], dtype=c_int).tofile(fh)
            fh.write(b"\n")
        fh.write(b"$EndMeshFormat\n")

        fh.write(b"$PhysicalNames\n")
        fh.write(b"3\n")
        fh.write(b'1 10 "edge"\n')
        fh.write(b'2 20 "face"\n')
        fh.write(b'3 30 "vol"\n')
        fh.write(b"$EndPhysicalNames\n")

        # 5 points (4 corners + 1 embedded), 4 curves (1 with embedded point),
        # 1 surface (with embedded point and curve), 1 volume (with embedded
        # point, curve, and surface)
        fh.write(b"$Entities\n")
        write_vals(fh, [5, 4, 1, 1], c_size_t)
        if not binary:
            fh.write(b"\n")

        points_xyz = [
            (1, [0.0, 0.0, 0.0]),
            (2, [1.0, 0.0, 0.0]),
            (3, [0.0, 1.0, 0.0]),
            (4, [0.0, 0.0, 1.0]),
            (5, [0.25, 0.25, 0.25]),
        ]
        for tag, xyz in points_xyz:
            write_vals(fh, [tag], c_int)
            write_vals(fh, xyz, c_double)
            write_vals(fh, [0], c_size_t)
            if not binary:
                fh.write(b"\n")

        curves = [
            (1, [0.0, 0.0, 0.0, 1.0, 0.0, 0.0], [10], [1, -2], []),
            (2, [0.0, 0.0, 0.0, 1.0, 1.0, 0.0], [], [2, -3], [(0, 5)]),
            (3, [0.0, 0.0, 0.0, 0.0, 1.0, 0.0], [], [3, -1], []),
            (4, [0.0, 0.0, 0.0, 0.0, 0.0, 1.0], [], [1, -4], []),
        ]
        for tag, bbox, phys, bounds, embedded in curves:
            write_vals(fh, [tag], c_int)
            write_vals(fh, bbox, c_double)
            write_vals(fh, [len(phys)], c_size_t)
            if phys:
                write_vals(fh, phys, c_int)
            write_vals(fh, [len(bounds)], c_size_t)
            if bounds:
                write_vals(fh, bounds, c_int)
            write_vals(fh, [len(embedded)], c_size_t)
            if embedded:
                write_vals(fh, [x for pair in embedded for x in pair], c_int)
            if not binary:
                fh.write(b"\n")

        # Surface 1 with physical tag 20, bounding curves [1, 2, 3], and
        # embedded entities (0, 5) and (1, 4)
        write_vals(fh, [1], c_int)
        write_vals(fh, [0.0, 0.0, 0.0, 1.0, 1.0, 0.0], c_double)
        write_vals(fh, [1], c_size_t)
        write_vals(fh, [20], c_int)
        write_vals(fh, [3], c_size_t)
        write_vals(fh, [1, 2, 3], c_int)
        write_vals(fh, [2], c_size_t)
        write_vals(fh, [0, 5, 1, 4], c_int)
        if not binary:
            fh.write(b"\n")

        # Volume 1 with physical tag 30, bounding surface [1], and embedded
        # point, curve, and surface
        write_vals(fh, [1], c_int)
        write_vals(fh, [0.0, 0.0, 0.0, 1.0, 1.0, 1.0], c_double)
        write_vals(fh, [1], c_size_t)
        write_vals(fh, [30], c_int)
        write_vals(fh, [1], c_size_t)
        write_vals(fh, [1], c_int)
        write_vals(fh, [3], c_size_t)
        write_vals(fh, [0, 5, 1, 4, 2, 1], c_int)
        if not binary:
            fh.write(b"\n")

        if binary:
            fh.write(b"\n")
        fh.write(b"$EndEntities\n")

        # Nodes: 1 block with 4 corner nodes
        fh.write(b"$Nodes\n")
        write_vals(fh, [1, 4, 1, 4], c_size_t)
        if not binary:
            fh.write(b"\n")
        write_vals(fh, [3, 1, 0], c_int)
        write_vals(fh, [4], c_size_t)
        if not binary:
            fh.write(b"\n")
        write_vals(fh, [1, 2, 3, 4], c_size_t)
        if not binary:
            fh.write(b"\n")
        write_vals(
            fh,
            [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            c_double,
        )
        fh.write(b"\n$EndNodes\n")

        # Elements: 1 line on curve 1, 1 triangle on surface 1, 1 tetra on vol 1
        fh.write(b"$Elements\n")
        write_vals(fh, [3, 3, 1, 3], c_size_t)
        if not binary:
            fh.write(b"\n")
        for dim, etag, etype, elem_row in [
            (1, 1, 1, [1, 1, 2]),
            (2, 1, 2, [2, 1, 2, 3]),
            (3, 1, 4, [3, 1, 2, 3, 4]),
        ]:
            write_vals(fh, [dim, etag, etype], c_int)
            write_vals(fh, [1], c_size_t)
            if not binary:
                fh.write(b"\n")
            write_vals(fh, elem_row, c_size_t)
            if not binary:
                fh.write(b"\n")
        if binary:
            fh.write(b"\n")
        fh.write(b"$EndElements\n")

        # Optional new MSH 4.2 section ($Edges) should be skipped cleanly
        fh.write(b"$Edges\n")
        write_vals(fh, [1, 1, 1, 2], c_size_t)
        fh.write(b"\n$EndEdges\n")


@pytest.mark.parametrize("binary", [False, True])
def test_gmsh42_entities(binary, tmp_path):
    filename = tmp_path / "msh42_entities.msh"
    _write_msh42_entities_file(filename, binary=binary)

    mesh = meshio.read(filename)
    assert mesh.points.shape == (4, 3)
    assert [c.type for c in mesh.cells] == ["line", "triangle", "tetra"]
    assert np.array_equal(mesh.cells[0].data, [[0, 1]])
    assert np.array_equal(mesh.cells[1].data, [[0, 1, 2]])
    assert np.array_equal(mesh.cells[2].data, [[0, 1, 2, 3]])
    assert [a.tolist() for a in mesh.cell_data["gmsh:physical"]] == [[10], [20], [30]]
    assert [a.tolist() for a in mesh.cell_data["gmsh:geometrical"]] == [[1], [1], [1]]
    assert [a.tolist() for a in mesh.cell_sets["gmsh:bounding_entities"]] == [
        [1, -2],
        [1, 2, 3],
        [1],
    ]


@pytest.mark.parametrize("binary", [False, True])
def test_gmsh42_node_and_element_data(binary, tmp_path):
    c_int = np.dtype("i")
    c_size_t = np.dtype("u8")
    c_double = np.dtype("d")

    def write_vals(fh, vals, dtype):
        arr = np.asarray(vals, dtype=dtype)
        if binary:
            arr.tofile(fh)
        else:
            fh.write((" ".join(str(x) for x in arr.tolist()) + "\n").encode())

    filename = tmp_path / "msh42_data.msh"
    node_scalar = np.array([0.0, 0.1, 0.2, 0.0, 0.2, 0.4], dtype=c_double)
    node_vector = np.arange(18, dtype=c_double).reshape((6, 3))
    elem_scalar = np.array([1.5, 2.5], dtype=c_double)

    with open(filename, "wb") as fh:
        fh.write(b"$MeshFormat\n")
        fh.write(f"4.2 {1 if binary else 0} 8\n".encode())
        if binary:
            np.array([1], dtype=c_int).tofile(fh)
            fh.write(b"\n")
        fh.write(b"$EndMeshFormat\n")

        fh.write(b"$Nodes\n")
        write_vals(fh, [1, 6, 1, 6], c_size_t)
        write_vals(fh, [2, 1, 0], c_int)
        write_vals(fh, [6], c_size_t)
        write_vals(fh, [1, 2, 3, 4, 5, 6], c_size_t)
        write_vals(
            fh,
            [
                0.0,
                0.0,
                0.0,
                1.0,
                0.0,
                0.0,
                1.0,
                1.0,
                0.0,
                0.0,
                1.0,
                0.0,
                2.0,
                0.0,
                0.0,
                2.0,
                1.0,
                0.0,
            ],
            c_double,
        )
        if binary:
            fh.write(b"\n")
        fh.write(b"$EndNodes\n")

        fh.write(b"$Elements\n")
        write_vals(fh, [1, 2, 1, 2], c_size_t)
        write_vals(fh, [2, 1, 3], c_int)
        write_vals(fh, [2], c_size_t)
        write_vals(fh, [1, 1, 2, 3, 4, 2, 2, 5, 6, 3], c_size_t)
        if binary:
            fh.write(b"\n")
        fh.write(b"$EndElements\n")

        # Single-block scalar $NodeData (matches Gmsh 5 manual layout)
        fh.write(b'$NodeData\n1\n"scalar"\n1\n0.0\n3\n0\n1\n6\n')
        write_vals(fh, [1, 6, 1, 6], c_size_t)
        write_vals(fh, [6], c_size_t)
        write_vals(fh, [1, 2, 3, 4, 5, 6], c_size_t)
        write_vals(fh, node_scalar, c_double)
        if binary:
            fh.write(b"\n")
        fh.write(b"$EndNodeData\n")

        # Multi-block vector $NodeData with out-of-order blocks
        fh.write(b'$NodeData\n1\n"vector"\n1\n0.0\n3\n0\n3\n6\n')
        write_vals(fh, [2, 6, 1, 6], c_size_t)
        write_vals(fh, [3], c_size_t)
        write_vals(fh, [4, 5, 6], c_size_t)
        write_vals(fh, node_vector[3:].ravel(), c_double)
        write_vals(fh, [3], c_size_t)
        write_vals(fh, [1, 2, 3], c_size_t)
        write_vals(fh, node_vector[:3].ravel(), c_double)
        if binary:
            fh.write(b"\n")
        fh.write(b"$EndNodeData\n")

        # Scalar $ElementData
        fh.write(b'$ElementData\n1\n"cell_scalar"\n1\n0.0\n3\n0\n1\n2\n')
        write_vals(fh, [1, 2, 1, 2], c_size_t)
        write_vals(fh, [2], c_size_t)
        write_vals(fh, [1, 2], c_size_t)
        write_vals(fh, elem_scalar, c_double)
        if binary:
            fh.write(b"\n")
        fh.write(b"$EndElementData\n")

    mesh = meshio.read(filename)
    assert mesh.points.shape == (6, 3)
    assert len(mesh.cells) == 1 and mesh.cells[0].type == "quad"
    assert np.allclose(mesh.point_data["scalar"], node_scalar)
    assert np.allclose(mesh.point_data["vector"], node_vector)
    assert np.allclose(mesh.cell_data["cell_scalar"][0], elem_scalar)
