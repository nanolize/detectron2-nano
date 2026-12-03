# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
import torch
from torch.nn import functional as F


def squared_euclidean_distance_matrix(pts1: torch.Tensor, pts2: torch.Tensor) -> torch.Tensor:
    """For points [M, D] and [N, D], returns [M, N] with || pts1[m] - pts2[n] ||^2."""
    sqnorms = (pts1 * pts1).sum(1, keepdim=True) + (pts2 * pts2).sum(1, keepdim=True).t()
    return (torch.mm(-2 * pts1, pts2.t()) + sqnorms).contiguous()


def normalize_embeddings(embeddings: torch.Tensor, epsilon: float = 1e-6) -> torch.Tensor:
    """Scales the rows of [N, D] to unit L2 norm; norms below epsilon count as epsilon."""
    return embeddings / torch.clamp(embeddings.norm(p=None, dim=1, keepdim=True), min=epsilon)


def get_closest_vertices_mask_from_ES(
    E: torch.Tensor,
    S: torch.Tensor,
    h: int,
    w: int,
    mesh_vertex_embeddings: torch.Tensor,
    device: torch.device,
):
    """
    E [1, D, H, W] and S [1, 2, H, W] are resized to (h, w). Returns the index
    of the closest mesh vertex (0 on the background) and the foreground mask.
    """
    embeddings = F.interpolate(E, size=(h, w), mode="bilinear")[0].to(device)
    mask = F.interpolate(S, size=(h, w), mode="bilinear")[0].to(device).argmax(0) > 0
    closest_vertices = torch.zeros(mask.shape, dtype=torch.long, device=device)
    pixel_embeddings = embeddings[:, mask].t()
    if len(pixel_embeddings) == 0:
        return closest_vertices, mask
    # chunks keep the distance matrix small enough for the memory
    closest_vertices[mask] = torch.cat(
        [
            squared_euclidean_distance_matrix(chunk, mesh_vertex_embeddings).argmin(dim=1)
            for chunk in pixel_embeddings.split(10_000)
        ]
    )
    return closest_vertices, mask
