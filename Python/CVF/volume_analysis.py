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

# Per-pixel analysis of an aggregated cost volume: winner-take-all, cost at a given disparity, second-lowest cost,
# sub-pixel offset. Reference: Matsuo, T., Fujita, S., Fukushima, N., & Ishibashi, Y. (2015). Efficient edge-awareness
# propagation via single-map filtering for edge-preserving stereo matching. Proc. SPIE 9393.

import math
import os

import cupy as cp


class VolumeAnalysis():
    def __init__(self):
        fpfn = os.path.join(os.path.dirname(__file__), 'volume_analysis.cu')
        with open(fpfn, 'r') as f:
            self.module = cp.RawModule(code=f.read())
        self.gpu_func = self.module.get_function('analyzeVolume')

    @staticmethod
    def winner(volume, min_disparity=0):
        """Winner-take-all: (H, W) int32 disparity. Ties keep the smallest disparity (argmin returns the first)."""
        return volume.argmin(axis=0).astype(cp.int32) + min_disparity

    def analyze(self, volume, disparity, min_disparity=0):
        """volume: (N, H, W) float32, label d in plane d - min_disparity. disparity: (H, W) int32 label map.
        Returns (best, second, offset), each (H, W) float32:
          best   cost at `disparity`
          second lowest cost among labels farther than 1 from it
          offset parabola vertex offset around it (0 unless `disparity` is a local minimum of the cost)"""
        n, h, w = volume.shape
        best, second, offset = (cp.empty((h, w), cp.float32) for _ in range(3))
        block = 16, 16
        self.gpu_func(block=block, grid=(math.ceil(w / block[0]), math.ceil(h / block[1])),
                      args=(best, second, offset, volume, disparity, min_disparity, n, w, h))
        return best, second, offset
