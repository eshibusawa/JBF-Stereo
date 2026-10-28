# This file is part of JBF-Stereo.
# Copyright (c) 2022, 2026, Eijiro Shibusawa <phd_kimberlite@yahoo.co.jp>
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

import cv2
import cupy as cp

import add_path
from jbf import joint_bilateral_filter as jbf
from jbf import joint_bilateral_filter_parameters as jbf_param
from patch_match import patch_match_stereo
from elas import ELAS as elas
from elas_params import elas_params as elas_param
from tgv import TGV as tgv
from tgv_params import tgv_params as tgv_param
from cvf_stereo import CvfStereo, CvfStereoParameters
from ifm_stereo import IfmStereo, IfmStereoParameters

def jbf_demo(l, r, max_disparity):
    stereo = cv2.StereoBM_create(numDisparities=max_disparity, blockSize=7)
    disparity_block_matching = stereo.compute(l, r)

    disparity = disparity_block_matching.copy()
    cv2.filterSpeckles(disparity, -16, 32, 16)
    disparity_speckle = disparity.copy()

    p = jbf_param()
    p.radius_h = 9
    p.radius_v = 9
    p.jnf_radius_h = 9
    p.jnf_radius_v = 9
    p.border_img = 'invalid'
    p.border_guide = 'clamp'
    p.sigma_space = 9
    p.range_min = 0
    p.range_max = 255
    p.sigma_range = 10
    filter = jbf(p)
    disparity = filter.apply(disparity, l)

    return disparity_block_matching, disparity_speckle, disparity

def patch_match_demo(l, r, max_disparity):
    pm = patch_match_stereo()
    pm.max_disparity = max_disparity
    pm.min_disparity = 0
    pm.patch_width = 11
    pm.patch_height = 11
    pm.truncate_color = 50
    pm.truncate_grad = 20
    pm.weight_gamma = 20
    pm.blending_alpha = 0.8
    pm.spatial_delta = 5
    pm.enable_consistent_gradient_operator = True
    pm.compile_module()

    pm.initialize_planes(l, r)
    for _ in range(0, 5):
        pm.compute_spatial_propergation()
        pm.compute_random_search()
        pm.toggle_red_and_black()

        pm.compute_spatial_propergation()
        pm.compute_random_search()
        pm.toggle_red_and_black()

    return pm.compute_disparity().get()

def elas_demo(l, r):
    p = elas_param()
    e = elas(p)
    e.setup_module()
    e.process(l, r)

    return e.get_disparity()

def tgv_demo(l, r, max_disparity):
    p = tgv_param()
    p.max_disparity = max_disparity
    t = tgv(p)
    t.setup_module()
    t.process(l, r)

    return t.get_disparity('LASW'), t.get_disparity('TGV')

def cvf_demo(l, r, max_disparity):
    # l, r: (H, W, 3) uint8 BGR images, the disparity labels are 1..max_disparity - 1
    p = CvfStereoParameters()
    p.max_disparity = max_disparity - 1
    cvf = CvfStereo(p)

    return cp.asnumpy(cvf.compute_disparity(cp.asarray(l), cp.asarray(r), 1))

def ifm_demo(l, r, max_disparity):
    # l, r: (H, W, 3) uint8 BGR images
    p = IfmStereoParameters()
    p.num_disparities = max_disparity
    passes = IfmStereo(p).compute_disparity(l, r)

    return cp.asnumpy(passes[-1]['final'])
