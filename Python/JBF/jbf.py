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

import math
import os

import numpy as np
import cupy as cp

from texture import create_texture_object

# Out-of-image handling by name -> CUDA address mode (point filter, unnormalized coordinates).
#   'border': samples outside the image read 0       'clamp': samples outside read the nearest edge pixel
ADDRESS_MODES = {
    'border': cp.cuda.runtime.cudaAddressModeBorder,
    'clamp': cp.cuda.runtime.cudaAddressModeClamp,
}


# pixel_type -> (CUDA type, numpy dtype)
PIXEL_TYPES = {
    'int16': ('short', np.int16),
    'float32': ('float', np.float32),
}


class joint_bilateral_filter_parameters():
    def __init__(self):
        # the defaults refine the disparity of a block matching (cv2.StereoBM) of the Middlebury teddy (stereo_demo.jbf_demo)
        self.radius_h = 9   # window of the weighted joint bilateral filter
        self.radius_v = 9
        self.jnf_radius_h = 9   # window of the joint nearest filter (None: same as the bilateral filter);
        self.jnf_radius_v = 9   # it picks its value from this window, so a smaller one than the bilateral filter leaves holes
        self.use_jnf = True   # False: the output is the weighted joint bilateral filter value (no nearest filter)
        self.pixel_type = 'int16'   # 'int16': disparity (x16 fixed point, negative = invalid), 'float32': cost (needs use_jnf=False)
        # What lies outside the image, per texture:
        #   border_img  : 'invalid' (outside = invalid pixel: weight 0, skipped by the nearest filter),
        #                 'clamp' (nearest edge pixel) or 'border' (reads 0, a *valid* disparity 0 = JBF-Stereo's original)
        #   border_guide: 'clamp' or 'border' (reads 0)
        self.border_img = 'invalid'
        self.border_guide = 'clamp'
        self.sigma_space = 9
        self.range_min = 0
        self.range_max = 256
        self.sigma_range = 10


class joint_bilateral_filter():
    def __init__(self, param):
        self.radius_h = param.radius_h
        self.radius_v = param.radius_v
        self.jnf_radius_h = param.radius_h if param.jnf_radius_h is None else param.jnf_radius_h
        self.jnf_radius_v = param.radius_v if param.jnf_radius_v is None else param.jnf_radius_v
        if param.border_img not in ('invalid', 'clamp', 'border'):
            raise ValueError("border_img must be 'invalid', 'clamp' or 'border': %r" % (param.border_img,))
        if param.border_guide not in ADDRESS_MODES:
            raise ValueError("border_guide must be one of %s: %r" % (sorted(ADDRESS_MODES), param.border_guide))
        self.use_jnf = param.use_jnf
        self.pixel_type = param.pixel_type
        self.border_img = param.border_img
        self.border_guide = param.border_guide
        self.compute_kernel(param)
        self.compile_module()
        self.upload_kernel()

    def compute_kernel(self, param):
        r = np.arange(param.range_min, param.range_max + 1)
        d = r - param.range_min
        self.range_kernel = np.exp(-0.5 * d * d / param.sigma_range / param.sigma_range).astype(np.float32)

        r_h = np.arange(-param.radius_h, param.radius_h + 1)
        r_v = np.arange(-param.radius_v, param.radius_v + 1)
        r_vh = np.empty((2, r_v.shape[0], r_h.shape[0]), dtype=np.float32)
        r_vh[0] = r_h[np.newaxis, :]
        r_vh[1] = r_v[:, np.newaxis]
        d_vh = np.sum(r_vh * r_vh, axis = 0)
        self.spatial_kernel = np.exp(-0.5 * d_vh / param.sigma_space / param.sigma_space).astype(np.float32)

    def compile_module(self):
        if self.pixel_type not in PIXEL_TYPES:
            raise ValueError("pixel_type must be one of %s: %r" % (sorted(PIXEL_TYPES), self.pixel_type))
        if self.pixel_type == 'float32' and self.use_jnf:
            raise ValueError("pixel_type 'float32' (cost) needs use_jnf=False: the joint nearest filter selects a label")
        fpfn = os.path.join(os.path.dirname(__file__), 'jbf_cuda.cu')
        # load raw kernel
        with open(fpfn, 'r') as f:
            cuda_source = f.read()
        # window radii and the out-of-image rule are compile-time constants (the loops unroll completely)
        cuda_source = cuda_source.replace('BILATERAL_FILTER_RADIUS_H', str(self.radius_h))
        cuda_source = cuda_source.replace('BILATERAL_FILTER_RADIUS_V', str(self.radius_v))
        cuda_source = cuda_source.replace('NEAREST_FILTER_RADIUS_H', str(self.jnf_radius_h))
        cuda_source = cuda_source.replace('NEAREST_FILTER_RADIUS_V', str(self.jnf_radius_v))
        cuda_source = cuda_source.replace('BILATERAL_FILTER_PIXEL_TYPE', PIXEL_TYPES[self.pixel_type][0])
        cuda_source = cuda_source.replace('BILATERAL_FILTER_USE_NEAREST_FILTER', str(int(self.use_jnf)))
        cuda_source = cuda_source.replace('BILATERAL_FILTER_OUTSIDE_IS_INVALID', str(int(self.border_img == 'invalid')))
        cuda_source = cuda_source.replace('BILATERAL_FILTER_COEFFICIENTS_SIZE_RANGE', str(self.range_kernel.size))
        cuda_source = cuda_source.replace('BILATERAL_FILTER_COEFFICIENTS_SIZE_SPACE', str(self.spatial_kernel.size))
        self.module = cp.RawModule(code=cuda_source)
        self.jbf = self.module.get_function("applyJointBilateralFilter")

    def upload_kernel(self):
        # upload kernel coefficients
        range_kernel_gpu_ptr = self.module.get_global("g_BFRange")
        range_kernel_gpu = cp.ndarray(self.range_kernel.shape, cp.float32, range_kernel_gpu_ptr)
        range_kernel_gpu[:] = cp.array(self.range_kernel)
        spatial_kernel_gpu_ptr = self.module.get_global("g_BFSpace")
        spatial_kernel_gpu = cp.ndarray(self.spatial_kernel.shape, cp.float32, spatial_kernel_gpu_ptr)
        spatial_kernel_gpu[:] = cp.array(self.spatial_kernel)

    def set_guide(self, guide_img):
        """guide_img: (H, W) uint8 array (numpy or cupy). Keeps its texture for `filter_gpu`."""
        assert guide_img.dtype == np.uint8
        self.guide_gpu = cp.array(guide_img, dtype=cp.uint8)
        assert self.guide_gpu.flags.c_contiguous
        self.guide_texture = create_texture_object(self.guide_gpu, ADDRESS_MODES[self.border_guide])

    def filter_gpu(self, img_gpu):
        """img_gpu: (H, W) cupy array of the pixel type, same size as the guide. Returns the filtered cupy array."""
        assert img_gpu.dtype == PIXEL_TYPES[self.pixel_type][1]
        assert img_gpu.flags.c_contiguous
        assert img_gpu.shape == self.guide_gpu.shape
        img_filtered_gpu = cp.zeros(img_gpu.shape, dtype=img_gpu.dtype)
        # 'invalid' is decided in the kernel; the texture only has to stay in range there
        img_to = create_texture_object(img_gpu, ADDRESS_MODES['border' if self.border_img == 'border' else 'clamp'])

        sz_block = 16, 16
        sz_grid = math.ceil(img_gpu.shape[1] / sz_block[0]), math.ceil(img_gpu.shape[0] / sz_block[1])
        self.jbf(
            block=sz_block,
            grid=sz_grid,
            args=(img_filtered_gpu, img_to, self.guide_texture, img_gpu.shape[1], img_gpu.shape[0]))
        return img_filtered_gpu

    def apply(self, img, guide_img):
        """numpy in, numpy out (img: pixel type, guide_img: uint8)."""
        assert img.dtype == PIXEL_TYPES[self.pixel_type][1]
        self.set_guide(guide_img)
        return cp.asnumpy(self.filter_gpu(cp.array(img)))

    def binary_range_filter(self, img_gpu, threshold, radius):
        """Average of the neighbours closer than `threshold` to the center (img_gpu: (H, W) float32 cupy array)."""
        assert img_gpu.dtype == cp.float32
        height, width = img_gpu.shape
        out = cp.empty_like(img_gpu)
        sz_block = 16, 16
        sz_grid = math.ceil(width / sz_block[0]), math.ceil(height / sz_block[1])
        self.module.get_function('binaryRangeFilter')(
            block=sz_block, grid=sz_grid, args=(out, img_gpu, cp.float32(threshold), radius, width, height))
        return out
