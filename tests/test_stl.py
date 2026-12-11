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


def test_stl_ascii_latin1_name(tmp_path):
    # ASCII STL files from older CAD tools often carry a Latin-1 solid name.
    # The name is not used, so it must not stop the numeric data from loading.
    content = (
        b"solid W\xfcrfel\n"
        b"facet normal 0 0 1\n"
        b" outer loop\n"
        b"  vertex 0 0 0\n"
        b"  vertex 1 0 0\n"
        b"  vertex 0 1 0\n"
        b" endloop\n"
        b"endfacet\n"
        b"endsolid W\xfcrfel\n"
    )
    filename = tmp_path / "latin1.stl"
    filename.write_bytes(content)

    mesh = meshio.stl.read(str(filename))

    assert len(mesh.cells[0].data) == 1
