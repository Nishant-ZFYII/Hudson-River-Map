#!/usr/bin/env python3
"""Surfel initialisation: turn a LiDAR point cloud into flat, oriented gaussians.

Initialising every gaussian as an isotropic sphere wastes the best thing this
project has. The cloud is a measured surface, so the local neighbourhood of a
point already gives both the plane it lies in and how coarsely it was sampled.
A sphere of radius r sitting 1 m from the camera projects to 2*f*r/d ~ 17 px of
blur; a disk of the same radius lying IN the pavement projects to a sliver.

Returns scales (log) and quats (wxyz) ready for gsplat.
"""
import numpy as np
import torch


def surfel_init(P, k=9, thin=0.12, lo=0.006, hi=0.12, dev='cuda', tree=None):
    from scipy.spatial import cKDTree
    if tree is None:
        tree = cKDTree(P)
    _, nidx = tree.query(P, k=k, workers=-1)
    N = len(P)
    scales = np.empty((N, 3), np.float32)
    quats = np.empty((N, 4), np.float32)
    Pt = torch.from_numpy(np.ascontiguousarray(P, dtype=np.float32)).to(dev)
    B = 1_000_000
    for i in range(0, N, B):
        ii = torch.from_numpy(nidx[i:i + B].astype(np.int64)).to(dev)
        nb = Pt[ii]                                   # [b,k,3]
        nb = nb - nb.mean(1, keepdim=True)
        cov = (nb.transpose(1, 2) @ nb / (k - 1)).cpu().numpy()
        # eigh on the GPU goes through cusolver's batched path, which rejects
        # batches of 3x3 on this driver. numpy on the CPU is both reliable and
        # faster here (~17 us per 1000 matrices).
        ev, evec = np.linalg.eigh(cov)                # ascending; [...,0] = normal
        sd = np.sqrt(np.clip(ev, 1e-10, None))
        r = np.clip(sd[:, 1:].mean(1, keepdims=True), lo, hi)
        s = np.concatenate([r * thin, r, r], 1)
        R = evec                                      # columns are eigenvectors
        det = np.linalg.det(R)
        R[det < 0, :, 0] *= -1
        scales[i:i + B] = np.log(s).astype(np.float32)
        quats[i:i + B] = _mat2quat(torch.from_numpy(R.astype(np.float32))).numpy()
    return scales, quats


def _mat2quat(R):
    """[B,3,3] rotation -> [B,4] quaternion in wxyz, numerically safe branchy form."""
    m00, m11, m22 = R[:, 0, 0], R[:, 1, 1], R[:, 2, 2]
    tr = m00 + m11 + m22
    q = torch.zeros(len(R), 4, device=R.device, dtype=R.dtype)
    c0 = tr > 0
    c1 = (~c0) & (m00 >= m11) & (m00 >= m22)
    c2 = (~c0) & (~c1) & (m11 >= m22)
    c3 = (~c0) & (~c1) & (~c2)
    if c0.any():
        s = torch.sqrt(tr[c0] + 1.0) * 2
        q[c0, 0] = 0.25 * s
        q[c0, 1] = (R[c0, 2, 1] - R[c0, 1, 2]) / s
        q[c0, 2] = (R[c0, 0, 2] - R[c0, 2, 0]) / s
        q[c0, 3] = (R[c0, 1, 0] - R[c0, 0, 1]) / s
    if c1.any():
        s = torch.sqrt(1.0 + m00[c1] - m11[c1] - m22[c1]) * 2
        q[c1, 0] = (R[c1, 2, 1] - R[c1, 1, 2]) / s
        q[c1, 1] = 0.25 * s
        q[c1, 2] = (R[c1, 0, 1] + R[c1, 1, 0]) / s
        q[c1, 3] = (R[c1, 0, 2] + R[c1, 2, 0]) / s
    if c2.any():
        s = torch.sqrt(1.0 + m11[c2] - m00[c2] - m22[c2]) * 2
        q[c2, 0] = (R[c2, 0, 2] - R[c2, 2, 0]) / s
        q[c2, 1] = (R[c2, 0, 1] + R[c2, 1, 0]) / s
        q[c2, 2] = 0.25 * s
        q[c2, 3] = (R[c2, 1, 2] + R[c2, 2, 1]) / s
    if c3.any():
        s = torch.sqrt(1.0 + m22[c3] - m00[c3] - m11[c3]) * 2
        q[c3, 0] = (R[c3, 1, 0] - R[c3, 0, 1]) / s
        q[c3, 1] = (R[c3, 0, 2] + R[c3, 2, 0]) / s
        q[c3, 2] = (R[c3, 1, 2] + R[c3, 2, 1]) / s
        q[c3, 3] = 0.25 * s
    return torch.nn.functional.normalize(q, dim=-1)
