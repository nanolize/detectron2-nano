from .catalog import MeshInfo, register_meshes

DENSEPOSE_MESHES_DIR = "https://dl.fbaipublicfiles.com/densepose/meshes/"


def _mesh_info(name, texcoords_of=None):
    return MeshInfo(
        name=name,
        data=f"{name}.pkl",
        geodists=f"geodists/geodists_{name}.pkl",
        symmetry=f"symmetry/symmetry_{name}.pkl",
        texcoords=f"texcoords/texcoords_{texcoords_of or name}.pkl",
    )


MESHES = [
    _mesh_info("smpl_27554"),
    _mesh_info("chimp_5029"),
    _mesh_info("cat_5001"),
    _mesh_info("cat_7466"),
    _mesh_info("sheep_5004"),
    _mesh_info("zebra_5002"),
    # the horse mesh takes the zebra's texture coordinates
    _mesh_info("horse_5004", texcoords_of="zebra_5002"),
    _mesh_info("giraffe_5002"),
    _mesh_info("elephant_5002"),
    _mesh_info("dog_5002"),
    _mesh_info("dog_7466"),
    _mesh_info("cow_5002"),
    _mesh_info("bear_4936"),
]

register_meshes(MESHES, DENSEPOSE_MESHES_DIR)
