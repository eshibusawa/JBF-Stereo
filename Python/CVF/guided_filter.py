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

import math
import os

import cupy as cp

import add_path  # noqa: F401
from box_filter import BoxFilter
from texture import create_texture_object


class GuidedFilterParameters():
    def __init__(self):
        self.radius = 9
        self.eps = 1e-4


class GuidedFilter():
    """Color guided filter (He et al.), the edge-aware smoothing step of cost-volume
    filtering. Reusable on its own: `apply` filters any single-channel float32 image
    p against a 3-channel float32 guide I, independent of what p represents (a raw
    matching cost slice, a disparity map for refinement, ...). It is meant
    as a building block other GPU algorithms can sit on top of.
    """

    def __init__(self, param):
        self.radius = param.radius
        self.eps = param.eps
        self.box = BoxFilter(self.radius)
        self.compile_module()

    def compile_module(self):
        fpfn = os.path.join(os.path.dirname(__file__), 'guided_filter.cu')
        with open(fpfn, 'r') as f:
            cuda_source = f.read()
        self.module = cp.RawModule(code=cuda_source)
        self.gpu_func_coeff = self.module.get_function('computeLinearCoefficients')
        self.gpu_func_output = self.module.get_function('computeOutput')

    def set_guide(self, guide_gpu):
        """guide_gpu: (H, W, 3) float32 cupy array, channel values typically in [0, 1].

        Precomputes everything that does not depend on p, so that `apply` can be
        called repeatedly (e.g. once per disparity label in a cost volume) at the
        cost of only the p-dependent box sums and the two elementwise kernels.
        """
        assert guide_gpu.dtype == cp.float32
        assert guide_gpu.ndim == 3 and guide_gpu.shape[2] == 3
        self.height, self.width = guide_gpu.shape[:2]
        self.guide_gpu = [cp.ascontiguousarray(guide_gpu[:, :, c]) for c in range(3)]
        self.guide_tex = [create_texture_object(g) for g in self.guide_gpu]

        r = self.radius
        ones = cp.ones((self.height, self.width), dtype=cp.float32)
        self.sum_ones = self.box.apply(ones)
        self.sum_i = [self.box.apply(g) for g in self.guide_gpu]
        self.sum_ii = {}
        for a in range(3):
            for c in range(a, 3):
                self.sum_ii[(a, c)] = self.box.apply(self.guide_gpu[a] * self.guide_gpu[c])

    def apply(self, p_gpu):
        """p_gpu: (H, W) float32 cupy array (a single cost/label-cost slice). Returns q (H, W) float32."""
        assert p_gpu.dtype == cp.float32
        assert p_gpu.shape == (self.height, self.width)
        r = self.radius

        sum_p = self.box.apply(p_gpu)
        sum_ip = [self.box.apply(self.guide_gpu[c] * p_gpu) for c in range(3)]

        a0 = cp.empty((self.height, self.width), dtype=cp.float32)
        a1 = cp.empty_like(a0)
        a2 = cp.empty_like(a0)
        b = cp.empty_like(a0)

        sz_block = 16, 16
        sz_grid = math.ceil(self.width / sz_block[0]), math.ceil(self.height / sz_block[1])
        self.gpu_func_coeff(
            block=sz_block, grid=sz_grid,
            args=(
                a0, a1, a2, b,
                self.sum_ones,
                self.sum_i[0], self.sum_i[1], self.sum_i[2],
                sum_p,
                self.sum_ii[(0, 0)], self.sum_ii[(0, 1)], self.sum_ii[(0, 2)],
                self.sum_ii[(1, 1)], self.sum_ii[(1, 2)], self.sum_ii[(2, 2)],
                sum_ip[0], sum_ip[1], sum_ip[2],
                cp.float32(self.eps),
                self.width, self.height))

        sum_a0 = self.box.apply(a0)
        sum_a1 = self.box.apply(a1)
        sum_a2 = self.box.apply(a2)
        sum_b = self.box.apply(b)

        q = cp.empty((self.height, self.width), dtype=cp.float32)
        self.gpu_func_output(
            block=sz_block, grid=sz_grid,
            args=(
                q,
                self.sum_ones,
                sum_a0, sum_a1, sum_a2, sum_b,
                self.guide_tex[0], self.guide_tex[1], self.guide_tex[2],
                self.width, self.height))
        return q
