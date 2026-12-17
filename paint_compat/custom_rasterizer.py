"""PyTorch stand-in for Hunyuan3D-Paint's C++/CUDA rasterizer, so nothing has to be compiled.

Same pixel convention and outputs as multiview-engine/hy3dgen/texgen/custom_rasterizer:
face index per pixel (1-based, 0 = empty) and perspective-correct barycentrics.
"""
import torch

_EMPTY = 2 ** 62
_FACE_SPAN = 2 ** 31
_CHUNK_PIXELS = 4_000_000


def rasterize(pos, tri, resolution, clamp_depth=None, use_depth_prior=0):
    height, width = int(resolution[0]), int(resolution[1])
    clip = pos[0] if pos.dim() == 3 else pos
    tri = tri.long()
    device = clip.device
    w = clip[:, 3]
    screen = torch.stack([(clip[:, 0] / w * 0.5 + 0.5) * (width - 1) + 0.5,
                          (clip[:, 1] / w * 0.5 + 0.5) * (height - 1) + 0.5], dim=1)
    depth = clip[:, 2] / w * 0.49999 + 0.5
    corners, z = screen[tri], depth[tri]

    a, b, c = corners[:, 0], corners[:, 1], corners[:, 2]
    area = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1])
    low = corners.amin(1).floor().long()
    high = corners.amax(1).floor().long() + 1
    low = low.clamp(min=0)
    high = torch.minimum(high, torch.tensor([width - 1, height - 1], device=device))
    extent = high - low + 1
    valid = (area.abs() > 1e-12) & (extent > 0).all(1)

    buffer = torch.full((height * width,), _EMPTY, dtype=torch.int64, device=device)
    # Triangles of similar size share one pixel grid, so small ones do not pay for large ones.
    side = extent.amax(1)
    size = 2
    while True:
        picked = torch.nonzero(valid & (side <= size) & ((side > size // 2) | (size == 2))).flatten()
        if picked.numel():
            steps = torch.arange(size, device=device)
            grid = torch.stack(torch.meshgrid(steps, steps, indexing="xy"), dim=-1).reshape(-1, 2)
            for batch in picked.split(max(1, _CHUNK_PIXELS // (size * size))):
                pixels = low[batch, None, :] + grid[None]                      # (n, size*size, 2)
                inside_box = (pixels <= high[batch, None, :]).all(-1)
                point = pixels.float() + 0.5
                va, vb, vc = a[batch, None], b[batch, None], c[batch, None]
                wa = ((vb[..., 0] - point[..., 0]) * (vc[..., 1] - point[..., 1])
                      - (vc[..., 0] - point[..., 0]) * (vb[..., 1] - point[..., 1])) / area[batch, None]
                wb = ((vc[..., 0] - point[..., 0]) * (va[..., 1] - point[..., 1])
                      - (va[..., 0] - point[..., 0]) * (vc[..., 1] - point[..., 1])) / area[batch, None]
                wc = 1.0 - wa - wb
                hit = inside_box & (wa >= -1e-6) & (wb >= -1e-6) & (wc >= -1e-6)
                if not hit.any():
                    continue
                depth_here = wa * z[batch, None, 0] + wb * z[batch, None, 1] + wc * z[batch, None, 2]
                face = batch[:, None].expand_as(hit)
                token = (depth_here[hit] * (2 << 17)).long() * _FACE_SPAN + face[hit] + 1
                index = pixels[..., 1][hit] * width + pixels[..., 0][hit]
                buffer.scatter_reduce_(0, index, token, reduce="amin")
        if not bool((valid & (side > size)).any()):
            break
        size *= 2

    covered = buffer < _EMPTY
    findices = torch.where(covered, buffer % _FACE_SPAN, 0)
    barycentric = torch.zeros((height * width, 3), dtype=torch.float32, device=device)
    index = torch.nonzero(covered).flatten()
    face = findices[index] - 1
    point = torch.stack([index % width, index // width], dim=1).float() + 0.5
    va, vb, vc = a[face], b[face], c[face]
    wa = ((vb[:, 0] - point[:, 0]) * (vc[:, 1] - point[:, 1])
          - (vc[:, 0] - point[:, 0]) * (vb[:, 1] - point[:, 1])) / area[face]
    wb = ((vc[:, 0] - point[:, 0]) * (va[:, 1] - point[:, 1])
          - (va[:, 0] - point[:, 0]) * (vc[:, 1] - point[:, 1])) / area[face]
    weights = torch.stack([wa, wb, 1.0 - wa - wb], dim=1) / w[tri[face]]
    barycentric[index] = weights / weights.sum(1, keepdim=True)
    return findices.reshape(height, width).int(), barycentric.reshape(height, width, 3)


def interpolate(col, findices, barycentric, tri):
    face = findices - 1 + (findices == 0).int()
    values = col[0, tri.long()[face.long()]]
    result = (barycentric[..., None] * values).sum(-2)
    return result[None]
