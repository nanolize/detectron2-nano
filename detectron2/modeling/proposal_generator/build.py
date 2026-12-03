from detectron2.utils.registry import Registry

# Entries are called as obj(cfg, input_shape) and return an nn.Module.
PROPOSAL_GENERATOR_REGISTRY = Registry("PROPOSAL_GENERATOR")

from . import rpn, rrpn  # noqa: F401,E402  (registers the generators)


def build_proposal_generator(cfg, input_shape):
    name = cfg.MODEL.PROPOSAL_GENERATOR.NAME
    if name == "PrecomputedProposals":
        return None
    return PROPOSAL_GENERATOR_REGISTRY.get(name)(cfg, input_shape)
