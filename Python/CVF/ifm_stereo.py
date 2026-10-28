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

# In-loop Feedback Matching (IFM), GPU reference implementation.
#   Matsuo, T., Fujita, S., Fukushima, N., & Ishibashi, Y. (2015). Efficient edge-awareness propagation via
#   single-map filtering for edge-preserving stereo matching. Proc. SPIE 9393.
#   Fujita, S., Nakamura, M., Matsuo, T., & Fukushima, N. (2016). Cost volume stereo matching by feedback of
#   refinement image. IEICE Trans. Inf. & Syst. (letter).
# See README.md for what comes from the papers and what was decided here.

import math
import os

import cupy as cp
import cv2
import numpy as np

import add_path  # noqa: F401
from box_filter import BoxFilter
from cost_volume import StereoImages, CostVolume, CostVolumeParameters
from jbf import joint_bilateral_filter, joint_bilateral_filter_parameters
from stereo_post import StereoPost, StereoPostParameters
from volume_analysis import VolumeAnalysis

DISPARITY_SCALE = 16  # the x16 fixed-point disparity map given to the JBF (JBF-Stereo convention); invalid = -16


def make_box_filters(radii):
    """{radius: BoxFilter(radius)} for the distinct radii of `radii` (a BoxFilter has one compile-time radius)."""
    return {r: BoxFilter(r) for r in sorted(set(radii))}


class IfmStereoParameters():
    def __init__(self):
        self.num_disparities = 64          # labels 0..N-1 (paper: depth levels n in {0..N-1})
        self.cost = CostVolumeParameters()
        self.cost.gamma = 0.1              # weight of the color AD; (1 - gamma) weights the Sobel AD
        self.cost.thresh_color = 0.05      # truncation of the color AD   (calibrated on "Before refinement", README.md)
        self.cost.thresh_grad = 0.01       # truncation of the Sobel AD
        self.radii = [5, 3, 1, 1, 1]       # box-filter radius per loop, last value repeats (Matsuo et al., 2015, Sec. 4)
        self.iterations = 5                # feedback loops after the initial (0-th) pass
        # feedback (Fujita et al. Eqs. (6), (7))
        self.beta = 0.5                    # weight of the matching cost in the blend
        self.tau = 5.0                     # truncation of the depth cost, in disparity levels
        # refinement
        # refinement: invalid-pixel detection (left-right check, speckles, reliability) on the x16 map
        self.post = StereoPostParameters()
        self.post.disparity_type, self.post.disparity_scale = 'int16', DISPARITY_SCALE
        self.post.lr_max_diff = 1          # OpenCV disp12MaxDiff
        self.post.unique_threshold = 0.0   # cost in [0, 1]; 0 = off (calibration did not favour it)
        self.post.speckle_size = 50
        self.post.speckle_range = 1
        self.post.reliability_threshold = 0.85
        self.post.reliability_radius = 5   # it used to share the JBF radius
        self.post.reliability_sigma_depth = 2.0
        self.jbf = joint_bilateral_filter_parameters()
        self.jbf.radius_h = self.jbf.radius_v = 9   # Fukushima's StereoBase: refinementR = 9 (window 19x19) for the weighted JBF
        self.jbf.jnf_radius_h = self.jbf.jnf_radius_v = 2   # ... and jointNearestR = 2 (window 5x5) for the JNF; jbf.use_jnf=False: JBF only
        self.jbf.sigma_space = 3
        self.jbf.range_min, self.jbf.range_max, self.jbf.sigma_range = 0, 255, 10
        self.post.reliability_sigma_space, self.post.reliability_sigma_range = self.jbf.sigma_space, self.jbf.sigma_range
        # final stage (Matsuo et al., 2015, Sec. 3.5)
        self.binary_range_radius = 2       # window radius of the binary range filter (not given in the paper)
        self.binary_range_threshold = 1.0  # |D_p - D_q| < 1 (paper)


class IfmStereo():
    def __init__(self, param):
        self.param = param
        self.cv = CostVolume(param.cost)
        self.boxes = make_box_filters(param.radii)
        self.analysis = VolumeAnalysis()
        self.post = StereoPost(param.post)
        self.jbf = joint_bilateral_filter(param.jbf)
        c = param.cost
        self.raw_scale = 1.0 / (c.gamma * c.thresh_color + (1.0 - c.gamma) * c.thresh_grad)
        self.compile_module()

    def compile_module(self):
        """The feedback constants are compile-time constants (param must not change after construction)."""
        p = self.param
        fpfn = os.path.join(os.path.dirname(__file__), 'ifm_cuda.cu')
        with open(fpfn, 'r') as f:
            cuda_source = f.read()
        for name, value in (('RAW_SCALE', self.raw_scale), ('BETA', p.beta),
                            ('INV_TAU2', 1.0 / (p.tau * p.tau)), ('TAU2', p.tau * p.tau)):
            # float32 round-trip so the literal is exactly what cp.float32(value) used to pass
            cuda_source = cuda_source.replace('IFM_' + name, repr(float(np.float32(value))) + 'f')
        self.module = cp.RawModule(code=cuda_source)

    def radius(self, it):
        r = self.param.radii
        return r[min(it, len(r) - 1)]

    @staticmethod
    def _launch(func, shape, args, block=(16, 16)):
        h, w = shape
        func(block=block, grid=(math.ceil(w / block[0]), math.ceil(h / block[1])), args=args)

    # ---- cost aggregation (box filter) -------------------------------------------------------------------------
    def aggregate(self, left, right, radius, refined=None):
        """Box-aggregated, normalized cost volume (N, H, W), optionally blended with the depth cost volume of `refined`."""
        n, h, w = self.param.num_disparities, left.height, left.width
        volume = cp.empty((n, h, w), dtype=cp.float32)
        box = self.boxes[radius]
        inv_n = 1.0 / box.apply(cp.ones((h, w), dtype=cp.float32))
        blend = self.module.get_function('blendFeedback')
        for d in range(n):
            raw = self.cv.compute_slice(left, right, d, +1)
            if refined is None:
                raw *= self.raw_scale
            else:
                self._launch(blend, (h, w), (raw, refined, d, w, h))
            cp.multiply(box.apply(raw), inv_n, out=volume[d])
        return volume

    # ---- refinement (Matsuo et al., 2015, Sec. 3.2) ---------------------------------------------------------------
    def analyze(self, volume, disparity):
        return self.analysis.analyze(volume, disparity)

    def detect_invalid(self, disparity, best_cost, second_cost, guide=None):
        """Union of the left-right check, the uniqueness filter, the speckle detection and the reliability. Returns a bool mask."""
        d16 = (disparity * DISPARITY_SCALE).astype(cp.int16)
        return self.post.detect_invalid(d16, best_cost, second_cost, guide)

    def filter_disparity(self, d16, guide_gray):
        """Weighted JBF (+ joint nearest filter) of JBF-Stereo on an int16 x16 map, negative = invalid.

        Outside the image is handled by the filter itself (jbf.border_img: 'invalid' by default, so that the image
        border is not pulled toward a disparity 0 as with JBF-Stereo's original cudaAddressModeBorder)."""
        return cp.asarray(self.jbf.apply(cp.asnumpy(d16), guide_gray))

    def refine(self, guide_gray, disparity, best_cost, second_cost):
        """Invalid detection -> weighted JBF + joint nearest filter -> scanline fill of what is still invalid."""
        invalid = self.detect_invalid(disparity, best_cost, second_cost, guide_gray)
        d16 = self.post.mark_invalid((disparity * DISPARITY_SCALE).astype(cp.int16), invalid)
        filled = self.post.fill(self.filter_disparity(d16, guide_gray))
        return filled.astype(cp.float32) / DISPARITY_SCALE, invalid

    # ---- the loop (Fig. 1 of Matsuo et al., 2015) -----------------------------------------------------------------------
    def compute_disparity(self, left_bgr_u8, right_bgr_u8):
        """left/right: (H, W, 3) uint8 numpy arrays. Returns a list with one dict per pass (0-th pass first):
        'wta' (int32 disparity before refinement), 'refined' (float32 after refinement), 'invalid' (bool mask)."""
        left, right = StereoImages(cp.asarray(left_bgr_u8)), StereoImages(cp.asarray(right_bgr_u8))
        guide = cv2.cvtColor(left_bgr_u8, cv2.COLOR_BGR2GRAY)
        passes, refined = [], None
        for it in range(self.param.iterations + 1):
            volume = self.aggregate(left, right, self.radius(it), refined)
            disparity = volume.argmin(axis=0).astype(cp.int32)
            best, second, _ = self.analyze(volume, disparity)
            refined, invalid = self.refine(guide, disparity, best, second)
            passes.append({'wta': disparity, 'refined': refined, 'invalid': invalid})
            del volume  # N x H x W (GBs for large scenes); the final stage aggregates its own
        passes[-1]['final'] = self.finalize(left, right, refined)
        return passes

    # ---- final stage (Matsuo et al., 2015, Sec. 3.5): sub-pixel interpolation once, then the binary range filter ----
    def finalize(self, left, right, refined):
        """refined: (H, W) float32 integer-valued map of the last pass. Sub-pixel offsets come from the matching cost
        volume *without* feedback, aggregated with the last radius (the Cost of Sec. 3.1)."""
        p = self.param
        h, w = refined.shape
        volume = self.aggregate(left, right, self.radius(p.iterations), None)
        centre = cp.clip(cp.rint(refined), 0, p.num_disparities - 1).astype(cp.int32)
        _, _, offset = self.analyze(volume, centre)
        subpixel = (centre.astype(cp.float32) + offset)
        return self.jbf.binary_range_filter(subpixel, p.binary_range_threshold, p.binary_range_radius)
