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


def test_stl_binary_to_buffer():
    # https://github.com/nschloe/meshio/issues/1443
    import io

    buf = io.BytesIO()
    meshio.write(buf, helpers.tri_mesh, file_format="stl", binary=True)
    assert len(buf.getvalue()) == 84 + 2 * 50  # header + count + 2 triangles
