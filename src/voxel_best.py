#!/usr/bin/env python3
"""Voxel accumulator with best-view colour and distinct-viewpoint voting.

Two departures from the plain averaging accumulator, both from Dimos#4779's
measurements on these same bags:

BEST-VIEW COLOUR.  Averaging every observation of a voxel blurs it, because
different passes see the same surface under different exposure, different sun
(their runs are 3.5 h apart) and with slightly different registration. Keeping
the colour of the single best observation -- nearest, and nearest the optical
axis -- avoids mixing them at all.

DISTINCT-VIEWPOINT VOTES.  Counting scans does not identify dynamic objects:
a sensor parked in one spot produces hundreds of scans from one viewpoint, so
anything parked alongside it scores as high as the ground. Counting *distinct
sensor positions* (0.5 m bins) fixes that. A robot travelling in convoy sits in
a given world voxel only while the sensor is at roughly one position, so it
never reaches the threshold; real surfaces are seen from many positions as the
sensor drives past.
"""
import numpy as np


def vkey(g):
    return ((g[:, 0] + 2**20) << 42) | ((g[:, 1] + 2**20) << 21) | (g[:, 2] + 2**20)


class BestVoteAcc:
    def __init__(self, voxel, min_votes=0, vote_voxel=0.10, flush_at=6_000_000):
        self.v = voxel
        # Votes are counted on a COARSER grid than the colour grid. Three
        # different viewpoints rarely put a return in the same 1.5 cm voxel
        # even on solid ground, so voting at the colour resolution would
        # delete real surfaces. Dimos#4779 votes at 10 cm; so do we.
        self.vv = max(vote_voxel, voxel)
        self.min_votes = int(min_votes)
        self.flush_at = flush_at
        # per-voxel state, kept sorted by key
        self.k = np.zeros(0, np.int64)
        self.sx = np.zeros((0, 3), np.float64)   # summed position (geometry still averages)
        self.n = np.zeros(0, np.int64)
        self.bc = np.zeros((0, 3), np.uint8)     # colour of the best view so far
        self.bs = np.zeros(0, np.float32)        # that view's score
        # distinct (voxel, position-bin) pairs, for voxels not yet past the bar
        self.pk = np.zeros(0, np.int64)
        self.pp = np.zeros(0, np.int32)
        self.vk = np.zeros(0, np.int64)          # voxels already at >= min_votes
        self._px, self._pc, self._ps, self._pb = [], [], [], []
        self.pending = 0

    def add(self, xyz, rgb, score, pos_bin):
        """score: higher is a better view. pos_bin: int id of the sensor position."""
        self._px.append(xyz); self._pc.append(rgb); self._ps.append(score)
        self._pb.append(np.full(len(xyz), pos_bin, np.int32))
        self.pending += len(xyz)
        if self.pending >= self.flush_at:
            self.flush()

    def flush(self):
        if not self._px:
            return
        x = np.concatenate(self._px).astype(np.float64)
        c = np.concatenate(self._pc).astype(np.uint8)
        s = np.concatenate(self._ps).astype(np.float32)
        b = np.concatenate(self._pb)
        self._px, self._pc, self._ps, self._pb, self.pending = [], [], [], [], 0
        kn = vkey(np.floor(x / self.v).astype(np.int64))

        # ---- merge geometry + best-view colour -----------------------------
        kk = np.concatenate([self.k, kn])
        xx = np.concatenate([self.sx, x])
        nn = np.concatenate([self.n, np.ones(len(x), np.int64)])
        cc = np.concatenate([self.bc, c])
        ss = np.concatenate([self.bs, s])
        o = np.lexsort((ss, kk))                 # by key, then score ascending
        kk, xx, nn, cc, ss = kk[o], xx[o], nn[o], cc[o], ss[o]
        bnd = np.r_[0, np.flatnonzero(np.diff(kk)) + 1, len(kk)]
        st = bnd[:-1]
        last = bnd[1:] - 1                       # highest score in each group
        self.k = kk[st]
        self.sx = np.add.reduceat(xx, st, axis=0)
        self.n = np.add.reduceat(nn, st)
        self.bc = cc[last]
        self.bs = ss[last]

        # ---- distinct sensor positions per voxel ---------------------------
        if self.min_votes > 1:
            kc = vkey(np.floor(x / self.vv).astype(np.int64))   # coarse vote key
            if len(self.vk):                     # drop pairs already past the bar
                keep = ~np.isin(kc, self.vk, assume_unique=False)
                kn2, b2 = kc[keep], b[keep]
            else:
                kn2, b2 = kc, b
            pk = np.concatenate([self.pk, kn2])
            pp = np.concatenate([self.pp, b2])
            o = np.lexsort((pp, pk))
            pk, pp = pk[o], pp[o]
            uniq = np.r_[True, (np.diff(pk) != 0) | (np.diff(pp) != 0)]
            pk, pp = pk[uniq], pp[uniq]
            bnd = np.r_[0, np.flatnonzero(np.diff(pk)) + 1, len(pk)]
            keys = pk[bnd[:-1]]
            cnts = np.diff(bnd)
            done = cnts >= self.min_votes
            if done.any():
                self.vk = np.union1d(self.vk, keys[done])
                drop = np.isin(pk, keys[done], assume_unique=False)
                pk, pp = pk[~drop], pp[~drop]
            self.pk, self.pp = pk, pp

    def result(self):
        self.flush()
        k, sx, n, bc = self.k, self.sx, self.n, self.bc
        if self.min_votes > 1:
            pos = sx / n[:, None]
            kc = vkey(np.floor(pos / self.vv).astype(np.int64))
            keep = np.isin(kc, self.vk, assume_unique=False)
            dropped = int((~keep).sum())
            k, sx, n, bc = k[keep], sx[keep], n[keep], bc[keep]
            self.dropped_by_votes = dropped
        else:
            self.dropped_by_votes = 0
        return (sx / n[:, None]).astype(np.float32), bc
