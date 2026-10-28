# This file is part of JBF-Stereo.
# Copyright (c) 2026, Eijiro Shibusawa <phd_kimberlite@yahoo.co.jp>
# All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice, this
#    list of conditions and the following disclaimer.
# 2. Redistributions in binary form must reproduce the above copyright notice,
#    this list of conditions and the following disclaimer in the documentation
#    and/or other materials provided with the distribution.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
# ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
# WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE LIABLE FOR
# ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
# (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
# LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND
# ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
# (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
# SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

# Stereo post-processing shared by CVF and IFM: detection of the unreliable disparities (left-right consistency,
# uniqueness, speckles, reliability) and the scanline fill of the invalid pixels. The weighted joint bilateral filter
# that refills them lives in Python/JBF.
#   Matsuo, T., Fujita, S., Fukushima, N., & Ishibashi, Y. (2015). Efficient edge-awareness propagation via
#   single-map filtering for edge-preserving stereo matching. Proc. SPIE 9393.

import math
import os

import cupy as cp

import add_path  # noqa: F401
from ccl import CCL

# disparity_type -> (CUDA type, cupy dtype)
DISPARITY_TYPES = {
    'int16': ('short', cp.int16),
    'int32': ('int', cp.int32),
}


class StereoPostParameters():
    def __init__(self):
        # The disparity map: an integer (fixed-point) map of `disparity_type`, `disparity_scale` units per pixel
        # (int32 + 1: integer labels; int16 + 16: the x16 map of the JBF). Invalid pixels are negative (-disparity_scale).
        self.disparity_type = 'int32'
        self.disparity_scale = 1
        self.lr_max_diff = 1               # left-right consistency tolerance in pixels (OpenCV disp12MaxDiff)
        self.unique_threshold = 0.0        # invalid if (2nd-lowest - lowest) aggregated cost < this; 0 = off
        self.speckle_size = 50             # connected regions smaller than this are invalid ...
        self.speckle_range = 1             # ... where neighbours differ by at most this many pixels
        self.reliability_threshold = 0.85  # invalid if the neighbourhood agreement r < this (0: off; see stereo_post.cu)
        self.reliability_radius = 5        # window radius of that agreement
        self.reliability_sigma_space = 3.0
        self.reliability_sigma_range = 10.0  # gray levels of the guide
        self.reliability_sigma_depth = 2.0 # disparity tolerance (pixels) of that agreement


class StereoPost():
    def __init__(self, param):
        self.param = param
        self.ccl = CCL()
        self.compile_module()

    def compile_module(self):
        p = self.param
        if p.disparity_type not in DISPARITY_TYPES:
            raise ValueError("disparity_type must be one of %s: %r" % (sorted(DISPARITY_TYPES), p.disparity_type))
        if p.disparity_scale < 1:
            raise ValueError("disparity_scale must be >= 1: %r" % (p.disparity_scale,))
        self.dtype = DISPARITY_TYPES[p.disparity_type][1]
        self.invalid_value = -p.disparity_scale
        fpfn = os.path.join(os.path.dirname(__file__), 'stereo_post.cu')
        with open(fpfn, 'r') as f:
            cuda_source = f.read()
        cuda_source = cuda_source.replace('STEREO_POST_DISPARITY_TYPE', DISPARITY_TYPES[p.disparity_type][0])
        cuda_source = cuda_source.replace('STEREO_POST_DISPARITY_SCALE', str(int(p.disparity_scale)))
        self.module = cp.RawModule(code=cuda_source)

    @staticmethod
    def _launch(func, shape, args, block=(16, 16)):
        h, w = shape
        func(block=block, grid=(math.ceil(w / block[0]), math.ceil(h / block[1])), args=args)

    def detect_invalid(self, disparity, best_cost, second_cost=None, guide=None):
        """Union of the left-right check, the uniqueness filter, the speckle detection and the reliability.
        disparity: (H, W) map of the parameter's type (negative = already invalid); best_cost: (H, W) float32, the
        aggregated cost at `disparity`; second_cost: (H, W) float32, needed only if unique_threshold > 0;
        guide: (H, W) uint8, needed only if reliability_threshold > 0. Returns a bool mask (H, W)."""
        p = self.param
        assert disparity.dtype == self.dtype
        h, w = disparity.shape
        key = cp.full((h, w), 0xFFFFFFFFFFFFFFFF, dtype=cp.uint64)
        self._launch(self.module.get_function('projectToRight'), (h, w), (key, disparity, best_cost, w, h))
        lr = cp.empty((h, w), cp.uint8)
        self._launch(self.module.get_function('checkLeftRight'), (h, w),
                     (lr, disparity, key, int(round(p.lr_max_diff * p.disparity_scale)), w, h))
        invalid = lr != 0
        if p.unique_threshold > 0:
            if second_cost is None:
                raise ValueError('unique_threshold > 0 needs the second-lowest cost (cost volume kept)')
            invalid = invalid | ((second_cost - best_cost) < p.unique_threshold)
        # speckles: connected regions (4-neighbour, |difference| <= speckle_range) smaller than speckle_size
        labelled = cp.where(invalid, -10000, disparity).astype(cp.int16)
        labels = self.ccl.labeling(labelled, int(round(p.speckle_range * p.disparity_scale)))
        counts = cp.bincount(labels.ravel(), minlength=labels.size)
        invalid = invalid | (counts[labels] < p.speckle_size)
        if p.reliability_threshold > 0:
            rel = cp.empty((h, w), cp.float32)
            self._launch(self.module.get_function('computeReliability'), (h, w),
                         (rel, disparity, invalid.astype(cp.uint8), cp.asarray(guide), p.reliability_radius,
                          cp.float32(p.reliability_sigma_space), cp.float32(p.reliability_sigma_range),
                          cp.float32(p.reliability_sigma_depth), w, h))
            invalid = invalid | (rel < p.reliability_threshold)
        return invalid

    def mark_invalid(self, disparity, invalid):
        """Copy of `disparity` with the invalid pixels set to the invalid value (-disparity_scale)."""
        return cp.where(invalid, self.invalid_value, disparity).astype(self.dtype)

    def fill(self, disparity):
        """Fill the invalid (negative) pixels from the nearest valid pixel left/right on the scanline (the smaller one)."""
        assert disparity.dtype == self.dtype
        filled = cp.empty_like(disparity)
        h, w = disparity.shape
        self.module.get_function('fillScanline')(
            block=(64,), grid=(math.ceil(h / 64),), args=(filled, disparity, w, h))
        return filled
