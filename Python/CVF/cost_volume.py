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
import numpy as np

import add_path  # noqa: F401
from texture import create_texture_object


class CostVolumeParameters():
    def __init__(self):
        self.thresh_border = 3.0 / 255
        self.thresh_color = 7.0 / 255
        self.thresh_grad = 2.0 / 255
        self.gamma = 0.11  # weight of the color term; (1 - gamma) weights the gradient term


class StereoImages():
    """Color (3ch, [0,1]) plus x-gradient of grayscale, as textures ready for CostVolume.

    The gradient is the central difference in x, image-border
    columns doubled (one-sided difference scaled by 2), offset by +0.5 so the
    value stays roughly in [0, 1] like the color channels.
    """

    def __init__(self, bgr_u8):
        assert bgr_u8.dtype == cp.uint8
        assert bgr_u8.ndim == 3 and bgr_u8.shape[2] == 3
        self.height, self.width = bgr_u8.shape[:2]
        color = bgr_u8.astype(cp.float32) / 255.0
        self.color = [cp.ascontiguousarray(color[:, :, c]) for c in range(3)]

        gray = (0.299 * color[:, :, 2] + 0.587 * color[:, :, 1] + 0.114 * color[:, :, 0]).astype(cp.float32)
        gx = cp.empty_like(gray)
        gx[:, 1:-1] = (gray[:, 2:] - gray[:, :-2]) * 0.5
        gx[:, 0] = (gray[:, 1] - gray[:, 0])
        gx[:, -1] = (gray[:, -1] - gray[:, -2])
        gx += 0.5
        self.grad = cp.ascontiguousarray(gx)

        self.color_tex = [create_texture_object(c) for c in self.color]
        self.grad_tex = create_texture_object(self.grad)


class CostVolume():
    """Per-disparity raw matching cost (color + x-gradient, truncated), the data term
    of cost-volume filtering. `compute_slice` returns one (H, W) cost slice; the
    caller (e.g. cvf_stereo.py) is responsible for filtering it and doing WTA/other
    label selection, so this module has no notion of "disparity range" or "winner".
    """

    def __init__(self, param):
        self.param = param
        self.compile_module()

    def compile_module(self):
        fpfn = os.path.join(os.path.dirname(__file__), 'cost_volume.cu')
        with open(fpfn, 'r') as f:
            cuda_source = f.read()
        # truncation thresholds and gamma are compile-time constants (param must not change after construction);
        # float32 round-trip so the literal is exactly what cp.float32(param) used to pass
        for name, value in (('THRESH_BORDER', self.param.thresh_border), ('THRESH_COLOR', self.param.thresh_color),
                            ('THRESH_GRAD', self.param.thresh_grad), ('GAMMA', self.param.gamma)):
            cuda_source = cuda_source.replace('COST_VOLUME_' + name, repr(float(np.float32(value))) + 'f')
        self.module = cp.RawModule(code=cuda_source)
        self.gpu_func_cost = self.module.get_function('computeStereoRawCost')
        self.gpu_func_winner = self.module.get_function('updateWinner')

    def compute_slice(self, ref, other, disparity, sign):
        """ref, other: StereoImages. sign: +1 if `other` is to the right of `ref`
        (left-reference disparity), -1 for the mirrored (right-reference) case."""
        width, height = ref.width, ref.height
        cost = cp.empty((height, width), dtype=cp.float32)
        sz_block = 16, 16
        sz_grid = math.ceil(width / sz_block[0]), math.ceil(height / sz_block[1])
        self.gpu_func_cost(
            block=sz_block, grid=sz_grid,
            args=(
                cost,
                ref.color_tex[0], ref.color_tex[1], ref.color_tex[2], ref.grad_tex,
                other.color_tex[0], other.color_tex[1], other.color_tex[2], other.grad_tex,
                disparity, sign,
                width, height))
        return cost

    def update_winner(self, best_cost, best_disparity, filtered_cost, disparity):
        height, width = best_cost.shape
        sz_block = 16, 16
        sz_grid = math.ceil(width / sz_block[0]), math.ceil(height / sz_block[1])
        self.gpu_func_winner(
            block=sz_block, grid=sz_grid,
            args=(best_cost, best_disparity, filtered_cost, disparity, width, height))
