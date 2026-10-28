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
from texture import create_texture_object


# Pixel type by name -> (CUDA type in the kernel, CuPy dtype). Input images are read through textures, which
# restricts the input to uint8 / int16 / float32. The sums and the image between the two passes are float32.
PIXEL_TYPES = {
    'uint8': ('unsigned char', cp.uint8),
    'int16': ('short', cp.int16),
    'float32': ('float', cp.float32),
}
# Output types: an integer output is the sum rounded to nearest and saturated to (min, max).
OUTPUT_TYPES = {
    'uint8': ('unsigned char', cp.uint8, 0, 255),
    'int16': ('short', cp.int16, -32768, 32767),
    'uint16': ('unsigned short', cp.uint16, 0, 65535),
    'float32': ('float', cp.float32, None, None),
}


class BoxFilter():
    """Separable box filter (unnormalized moving sum) on the GPU.

    Reusable building block: any algorithm that needs local window sums of a
    float32 image (guided filter, local mean/variance, box-filtered cost
    volumes, ...) can call `apply` directly. Out-of-image samples are treated
    as 0 (cudaAddressModeBorder), as cv::boxFilter(..., BORDER_CONSTANT).

    The radius and the pixel types of the input ('uint8', 'int16' or 'float32') and of the output ('uint8', 'int16',
    'uint16' or 'float32'; integers: rounded and saturated) are compile-time constants of the kernels, so one instance
    serves one radius and one pair of types. An
    algorithm that needs several radii (e.g. IFM, see IfmStereo.make_box_filters) holds one instance per radius.

    reduction=True: a warp computes `pixels_per_warp` consecutive output pixels by a
    warp-shuffle parallel reduction instead of one thread looping over each window
    (same result up to float summation order). pixels_per_warp in 1, 2, 4, 8, 16, 32;
    warps_per_block is the block's second dimension (block = 32 x warps_per_block).
    """

    def __init__(self, radius, reduction=False, pixels_per_warp=8, warps_per_block=4, dtype='float32',
                 out_dtype='float32'):
        self.radius = radius
        self.dtype = dtype
        self.out_dtype = out_dtype
        self.reduction = reduction
        self.pixels_per_warp = pixels_per_warp
        self.warps_per_block = warps_per_block
        self.compile_module()

    def compile_module(self):
        if self.radius < 0:
            raise ValueError('radius must be >= 0: %r' % (self.radius,))
        if self.pixels_per_warp not in (1, 2, 4, 8, 16, 32):
            raise ValueError('pixels_per_warp must be one of 1, 2, 4, 8, 16, 32: %r' % (self.pixels_per_warp,))
        if self.dtype not in PIXEL_TYPES:
            raise ValueError('dtype must be one of %s: %r' % (sorted(PIXEL_TYPES), self.dtype))
        if self.out_dtype not in OUTPUT_TYPES:
            raise ValueError('out_dtype must be one of %s: %r' % (sorted(OUTPUT_TYPES), self.out_dtype))
        fpfn = os.path.join(os.path.dirname(__file__), 'box_filter.cu')
        with open(fpfn, 'r') as f:
            cuda_source = f.read()
        cuda_source = cuda_source.replace('BOX_FILTER_RADIUS', str(self.radius))
        cuda_source = cuda_source.replace('BOX_FILTER_INPUT_TYPE', PIXEL_TYPES[self.dtype][0])
        out_type, _, out_min, out_max = OUTPUT_TYPES[self.out_dtype]
        cuda_source = cuda_source.replace('BOX_FILTER_OUTPUT_TYPE', out_type)
        cuda_source = cuda_source.replace('BOX_FILTER_OUTPUT_IS_INTEGER', str(int(out_min is not None)))
        cuda_source = cuda_source.replace('BOX_FILTER_OUTPUT_MIN', str(out_min))
        cuda_source = cuda_source.replace('BOX_FILTER_OUTPUT_MAX', str(out_max))
        cuda_source = cuda_source.replace('BOX_FILTER_PIXELS', str(self.pixels_per_warp))
        self.module = cp.RawModule(code=cuda_source)
        suffix = 'Reduction' if self.reduction else ''
        self.gpu_func_h = self.module.get_function('boxFilterHorizontal' + suffix)
        self.gpu_func_v = self.module.get_function('boxFilterVertical' + suffix)

    def launch_config(self, width, height):
        """((block, grid) of the horizontal pass, (block, grid) of the vertical pass)."""
        if self.reduction:
            w, p = self.warps_per_block, self.pixels_per_warp
            block = 32, w
            return ((block, (math.ceil(width / p), math.ceil(height / w))),
                    (block, (math.ceil(width / w), math.ceil(height / p))))
        block = 16, 16
        cfg = block, (math.ceil(width / block[0]), math.ceil(height / block[1]))
        return cfg, cfg

    def apply(self, img_gpu):
        """img_gpu: 2D cupy array of the configured pixel type. Returns the unnormalized box sum of the configured output type."""
        assert img_gpu.dtype == PIXEL_TYPES[self.dtype][1]
        assert img_gpu.ndim == 2
        assert img_gpu.flags.c_contiguous

        height, width = img_gpu.shape
        (block_h, grid_h), (block_v, grid_v) = self.launch_config(width, height)

        tex_in = create_texture_object(img_gpu)
        tmp_gpu = cp.empty(img_gpu.shape, dtype=cp.float32)
        self.gpu_func_h(block=block_h, grid=grid_h, args=(tmp_gpu, tex_in, width, height))

        tex_tmp = create_texture_object(tmp_gpu)
        out_gpu = cp.empty(img_gpu.shape, dtype=OUTPUT_TYPES[self.out_dtype][1])
        self.gpu_func_v(block=block_v, grid=grid_v, args=(out_gpu, tex_tmp, width, height))

        return out_gpu
