# This file is part of JBF-Stereo.
# Copyright (c) 2023, 2026, Eijiro Shibusawa <phd_kimberlite@yahoo.co.jp>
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

import numpy as np
import cv2

import add_path

from stereo_demo import jbf_demo
from stereo_demo import patch_match_demo
from stereo_demo import tgv_demo
from stereo_demo import elas_demo
from stereo_demo import cvf_demo
from stereo_demo import ifm_demo

def disparity_to_turbo(disparity, min_disparity, max_disparity):
    # turbo colormap on a linear scale, black where the disparity is not positive
    scaled = np.clip((disparity - min_disparity) / (max_disparity - min_disparity), 0, 1)
    image = cv2.applyColorMap(np.rint(scaled * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    image[disparity <= 0] = 0
    return image

def write_image(path, disparity, min_disparity, max_disparity):
    cv2.imwrite(path, disparity_to_turbo(disparity, min_disparity, max_disparity))

if __name__ == '__main__':
    l = cv2.imread('../data/teddy/im2.png', cv2.IMREAD_GRAYSCALE)
    r = cv2.imread('../data/teddy/im6.png', cv2.IMREAD_GRAYSCALE)
    disparity_gt = (cv2.imread('../data/teddy/disp2.png', cv2.IMREAD_GRAYSCALE).astype(np.int16) * 4)
    numDisparities = 64
    max_disparity_visualization = numDisparities

    write_image('disparity_gt.png', disparity_gt/16, 1, max_disparity_visualization)

    print('JBF Demo')
    disparity_bm, disparity_speckle, disparity_jbf = jbf_demo(l, r, max_disparity=numDisparities)
    write_image('disparity_block_matching.png', disparity_bm/16, 1, max_disparity_visualization)
    write_image('disparity_speckle.png', disparity_speckle/16, 1, max_disparity_visualization)
    write_image('disparity_refined.png', disparity_jbf/16, 1, max_disparity_visualization)

    l_bgr = cv2.imread('../data/teddy/im2.png', cv2.IMREAD_COLOR)
    r_bgr = cv2.imread('../data/teddy/im6.png', cv2.IMREAD_COLOR)

    print('CVF Demo')
    disparity_cvf = cvf_demo(l_bgr, r_bgr, max_disparity=numDisparities)
    write_image('disparity_cvf.png', disparity_cvf, 1, max_disparity_visualization)

    print('IFM Demo')
    disparity_ifm = ifm_demo(l_bgr, r_bgr, max_disparity=numDisparities)
    write_image('disparity_ifm.png', disparity_ifm, 1, max_disparity_visualization)

    print('PatchMatch Demo')
    disparity_pm = patch_match_demo(l, r, max_disparity=numDisparities)
    write_image('disparity_pm.png', disparity_pm, 1, max_disparity_visualization)

    print('TGV Demo')
    disparity_lasw, disparity_tgv = tgv_demo(l, r, max_disparity=numDisparities)
    write_image('disparity_lasw.png', disparity_lasw, 0, max_disparity_visualization)
    write_image('disparity_tgv.png', disparity_tgv, 0, max_disparity_visualization)

    print('ELAS Demo')
    l = cv2.imread('../data/conesH/im2.png', cv2.IMREAD_GRAYSCALE)
    r = cv2.imread('../data/conesH/im6.png', cv2.IMREAD_GRAYSCALE)
    disparity_gt_l = (cv2.imread('../data/conesH/disp2.png', cv2.IMREAD_GRAYSCALE).astype(np.int16) * 8)
    write_image('disparity_conesH_gt.png', disparity_gt_l/16, 1, 128)

    disparity_elas_l, disparity_elas_r = elas_demo(l, r)
    write_image('disparity_elas_l.png', disparity_elas_l, 1/16, 128)
    write_image('disparity_elas_r.png', disparity_elas_r, 1/16, 128)
