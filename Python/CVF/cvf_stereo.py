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

# Cost-Volume Filtering (Rhemann et al., 2011) stereo matching, GPU reference
# implementation, built from independently testable and reusable parts:
#   - CostVolume:   the stereo matching cost term (color + gradient, truncated)
#   - aggregation:   a callable that smooths one cost slice (the guided filter of guided_filter.py by default;
#                    any other, e.g. the float32 joint bilateral filter of Python/JBF: make_jbf_filter below)
#   - VolumeAnalysis (this directory): winner-take-all, best/second cost, sub-pixel offset of the aggregated volume
#   - StereoPost (this directory):  an optional post-processing callable (left-right check, fill, ...)
# cvf_stereo.py is the thinnest possible glue on top: for each disparity label, build the raw cost slice, aggregate
# it, and keep the aggregated cost volume (N, H, W); the label with the lowest aggregated cost per pixel is the
# winner (WTA). No superpixels, no randomized search -- this is the "exhaustive" CVF baseline that PMF
# speeds up by restricting the label search. It is meant as the simplest working GPU pipeline other
# label-selection strategies (coarse-to-fine, PatchMatch, ...) can be swapped into in place of the WTA.
#
# Without the volume (param.keep_volume = False) only the running minimum is kept, as in the original CVF
# implementation: it needs H x W instead of N x H x W memory, but gives neither the second-lowest cost nor the
# sub-pixel offset.
#
# Tie-breaking: a strictly lower cost is required to overwrite the current winner, so among equal costs the
# smallest disparity already visited wins.
#
# References
#   Rhemann, C., Hosni, A., Bleyer, M., Rother, C., & Gelautz, M. (2011). Fast cost-volume filtering for visual
#   correspondence and beyond. Proc. IEEE CVPR.
#   Matsuo, T., Fujita, S., Fukushima, N., & Ishibashi, Y. (2015). Efficient edge-awareness propagation via
#   single-map filtering for edge-preserving stereo matching. Proc. SPIE 9393. (sub-pixel interpolation)

import cupy as cp

import add_path  # noqa: F401
from cost_volume import StereoImages, CostVolume, CostVolumeParameters
from guided_filter import GuidedFilter, GuidedFilterParameters
from jbf import joint_bilateral_filter, joint_bilateral_filter_parameters
from stereo_post import StereoPost, StereoPostParameters
from volume_analysis import VolumeAnalysis


class CvfStereoParameters():
    def __init__(self):
        self.min_disparity = 1   # disparity labels are min_disparity..max_disparity (0 is never assigned)
        self.max_disparity = 60
        self.keep_volume = True  # keep the aggregated cost volume (N, H, W); needed for sub-pixel and the second cost
        self.subpixel = False    # sub-pixel refinement of the final disparity (parabola fit on the volume; needs keep_volume)
        self.guided_filter = GuidedFilterParameters()
        self.cost_volume = CostVolumeParameters()
        self.post = StereoPostParameters()  # used by make_post (integer labels: int32, scale 1)


def gray_u8(ref):
    """Gray guide image (H, W) uint8 of a StereoImages."""
    gray = 0.299 * ref.color[2] + 0.587 * ref.color[1] + 0.114 * ref.color[0]
    return cp.rint(gray * 255.0).astype(cp.uint8)


def make_jbf_filter(jbf_param):
    """Cost aggregation by the joint bilateral filter of Python/JBF, guided by the gray reference image.

    Returns a `make_filter` for CvfStereo. jbf_param: joint_bilateral_filter_parameters with pixel_type 'float32'
    and use_jnf False (see jbf_cost_parameters). The filter is compiled once, here."""
    if jbf_param.pixel_type != 'float32':
        raise ValueError("cost aggregation needs pixel_type 'float32' (see jbf_cost_parameters): %r" % (jbf_param.pixel_type,))
    jbf = joint_bilateral_filter(jbf_param)

    def make_filter(ref):
        jbf.set_guide(gray_u8(ref))
        return jbf.filter_gpu
    return make_filter


def jbf_cost_parameters(radius=9):
    """joint_bilateral_filter_parameters for cost aggregation (float32, no joint nearest filter). Not tuned."""
    p = joint_bilateral_filter_parameters()
    p.pixel_type, p.use_jnf = 'float32', False
    p.radius_h = p.radius_v = radius
    p.sigma_space, p.sigma_range = radius / 2.0, 10
    p.range_min, p.range_max = 0, 255
    return p


def make_post(post_param):
    """Post-processing callable for CvfStereo: invalid detection (StereoPost), then the scanline fill.

    post(disparity (H, W) int32, best_cost, second_cost or None, guide (H, W) uint8) -> (H, W) int32.
    post_param: StereoPostParameters with disparity_type 'int32' and disparity_scale 1 (the label map)."""
    if post_param.disparity_type != 'int32' or post_param.disparity_scale != 1:
        raise ValueError('make_post works on the int32 label map (disparity_type int32, disparity_scale 1)')
    sp = StereoPost(post_param)

    def post(disparity, best_cost, second_cost, guide):
        invalid = sp.detect_invalid(disparity, best_cost, second_cost, guide)
        return sp.fill(sp.mark_invalid(disparity, invalid))
    return post


class CvfStereo():
    def __init__(self, param, make_filter=None, post=None):
        """make_filter: ref (StereoImages) -> callable(cost_slice (H, W) float32) -> filtered (H, W) float32.
        It is called once per compute, so it can precompute whatever depends only on the reference image
        (the guide). Default: the color guided filter of param.guided_filter.
        post: optional callable(disparity, best_cost, second_cost, guide) -> disparity, see make_post."""
        self.param = param
        self.make_filter = make_filter if make_filter is not None else self.default_filter
        self.post = post
        self.compile_module()

    def compile_module(self):
        p = self.param
        if p.max_disparity < p.min_disparity:
            raise ValueError('max_disparity must be >= min_disparity: %r < %r' % (p.max_disparity, p.min_disparity))
        if not p.keep_volume and p.subpixel:
            raise ValueError('subpixel needs the cost volume: set keep_volume = True')
        self.cv = CostVolume(p.cost_volume)
        self.analysis = VolumeAnalysis()

    def default_filter(self, ref):
        gf = GuidedFilter(self.param.guided_filter)
        gf.set_guide(cp.stack(ref.color, axis=-1))
        return gf.apply

    def aggregate_volume(self, ref, other, sign, filt):
        """Aggregated cost volume (N, H, W) float32; label d in plane d - min_disparity."""
        p = self.param
        volume = cp.empty((p.max_disparity - p.min_disparity + 1, ref.height, ref.width), dtype=cp.float32)
        for d in range(p.min_disparity, p.max_disparity + 1):
            volume[d - p.min_disparity] = filt(self.cv.compute_slice(ref, other, d, sign))
        return volume

    def winner_running_minimum(self, ref, other, sign, filt):
        """WTA without keeping the volume: (disparity int32, best cost float32)."""
        p = self.param
        best_cost = cp.full((ref.height, ref.width), cp.inf, dtype=cp.float32)
        best_disparity = cp.zeros((ref.height, ref.width), dtype=cp.int32)
        for d in range(p.min_disparity, p.max_disparity + 1):
            filtered = filt(self.cv.compute_slice(ref, other, d, sign))
            self.cv.update_winner(best_cost, best_disparity, filtered, d)
        return best_disparity, best_cost

    def compute(self, ref_bgr_u8, other_bgr_u8, sign):
        """ref_bgr_u8, other_bgr_u8: (H, W, 3) uint8 cupy arrays. sign: +1 for a
        left-reference disparity map (correspondence at x - d), -1 for right-reference
        (x + d).
        Returns a dict of cupy arrays:
          'wta'        (H, W) int32 winner-take-all disparity in [min_disparity, max_disparity]
          'best'       (H, W) float32 aggregated cost at 'wta'
          'second'     (H, W) float32 second-lowest cost (farther than 1 label; keep_volume only)
          'volume'     (N, H, W) float32 aggregated cost (keep_volume only)
          'disparity'  (H, W) int32 'wta', or the output of `post`
          'subpixel'   (H, W) float32 'disparity' + parabola offset (param.subpixel only)"""
        p = self.param
        ref = StereoImages(ref_bgr_u8)
        other = StereoImages(other_bgr_u8)
        filt = self.make_filter(ref)

        result = {}
        if p.keep_volume:
            volume = self.aggregate_volume(ref, other, sign, filt)
            wta = self.analysis.winner(volume, p.min_disparity)
            best, second, _ = self.analysis.analyze(volume, wta, p.min_disparity)
            result.update(volume=volume, second=second)
        else:
            wta, best = self.winner_running_minimum(ref, other, sign, filt)
            second = None
        result.update(wta=wta, best=best)

        disparity = wta if self.post is None else self.post(wta, best, second, gray_u8(ref))
        result['disparity'] = disparity
        if p.subpixel:
            _, _, offset = self.analysis.analyze(result['volume'], disparity, p.min_disparity)
            result['subpixel'] = disparity.astype(cp.float32) + offset
        return result

    def compute_disparity(self, ref_bgr_u8, other_bgr_u8, sign):
        """Returns (H, W) int32 cupy array of disparity labels: the winner, or the output of `post`."""
        return self.compute(ref_bgr_u8, other_bgr_u8, sign)['disparity']
