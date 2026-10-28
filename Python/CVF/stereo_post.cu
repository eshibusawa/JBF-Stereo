// This file is part of JBF-Stereo.
// Copyright (c) 2026, Eijiro Shibusawa <phd_kimberlite@yahoo.co.jp>
// All rights reserved.
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions are met:
//
// 1. Redistributions of source code must retain the above copyright notice, this
//    list of conditions and the following disclaimer.
// 2. Redistributions in binary form must reproduce the above copyright notice,
//    this list of conditions and the following disclaimer in the documentation
//    and/or other materials provided with the distribution.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
// ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
// WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
// DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE LIABLE FOR
// ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
// (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
// LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND
// ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
// (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
// SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

// Stereo post-processing kernels shared by CVF and IFM: left-right consistency check, reliability of a disparity,
// scanline fill of the invalid pixels.
//
// The disparity map is a fixed-point or integer map of one type, a compile-time constant substituted by
// stereo_post.py (STEREO_POST_DISPARITY_TYPE: short or int; STEREO_POST_DISPARITY_SCALE: units per pixel, 16 for the
// x16 fixed point of the JBF, 1 for integer labels). Invalid pixels are negative values (weight 0 in the JBF).
typedef STEREO_POST_DISPARITY_TYPE DisparityType;
#define DISPARITY_SCALE STEREO_POST_DISPARITY_SCALE

// disparity in whole pixels (rounded) of a map value
__device__ __forceinline__ int toPixels(DisparityType d)
{
	return (static_cast<int>(d) + DISPARITY_SCALE / 2) / DISPARITY_SCALE;
}

// Left-only left-right consistency check, as in OpenCV's StereoSGBM (disp12MaxDiff; Hirschmuller, 2008): project every
// left disparity to the right image, keep the lowest-cost projection per right pixel, then compare. atomicMin on a
// packed key (cost bits | disparity) makes the result independent of thread order. Invalid pixels do not project.
extern "C" __global__ void projectToRight(
	unsigned long long* key,
	const DisparityType* disparity,
	const float* cost,
	int width,
	int height)
{
	const int x = blockIdx.x * blockDim.x + threadIdx.x;
	const int y = blockIdx.y * blockDim.y + threadIdx.y;
	if ((x >= width) || (y >= height)) return;
	const int index = x + y * width;
	const DisparityType d = disparity[index];
	if (d < 0) return;
	const int xr = x - toPixels(d);
	if (xr < 0) return;
	// costs are non-negative, so the bit pattern of a float orders like the float
	const unsigned long long k = (static_cast<unsigned long long>(__float_as_uint(cost[index])) << 32) | static_cast<unsigned int>(d);
	atomicMin(key + y * width + xr, k);
}

// invalid[index] = 1 where the pixel is invalid, the correspondence leaves the image or the projected right
// disparity disagrees by more than maxDiff (in map units, i.e. pixels * DISPARITY_SCALE)
extern "C" __global__ void checkLeftRight(
	unsigned char* invalid,
	const DisparityType* disparity,
	const unsigned long long* key,
	int maxDiff,
	int width,
	int height)
{
	const int x = blockIdx.x * blockDim.x + threadIdx.x;
	const int y = blockIdx.y * blockDim.y + threadIdx.y;
	if ((x >= width) || (y >= height)) return;
	const int index = x + y * width;
	const DisparityType d = disparity[index];
	if (d < 0)
	{
		invalid[index] = 1;
		return;
	}
	const int xr = x - toPixels(d);
	if (xr < 0)
	{
		invalid[index] = 1;
		return;
	}
	const unsigned long long k = key[y * width + xr];
	const int dr = static_cast<int>(static_cast<unsigned int>(k & 0xffffffffull));
	invalid[index] = (abs(dr - static_cast<int>(d)) > maxDiff) ? 1 : 0;
}

// Reliability of a disparity (the idea of the weight map R in Matsuo et al. (2015), Sec. 3.2, here normalized to [0, 1]):
// the fraction (by color/spatial weight) of valid neighbours whose disparity agrees with the pixel's own,
//   r(s) = sum_q S(s,q) C(I_s,I_q) exp(-(D_s-D_q)^2 / 2 sigmaDepth^2) / sum_q S(s,q) C(I_s,I_q)   (q valid),
// with the disparity difference in pixels. A fat foreground edge has similar-colored (background) neighbours with a
// very different disparity, so its r is low. Thresholding r marks such pixels invalid, and the (unchanged) weighted
// JBF of JBF-Stereo refills them. Not the R of the paper (a design of this repository).
extern "C" __global__ void computeReliability(
	float* reliability,
	const DisparityType* disparity,
	const unsigned char* invalid,
	const unsigned char* guide,
	int radius,
	float sigmaSpace,
	float sigmaRange,
	float sigmaDepth,
	int width,
	int height)
{
	const int x = blockIdx.x * blockDim.x + threadIdx.x;
	const int y = blockIdx.y * blockDim.y + threadIdx.y;
	if ((x >= width) || (y >= height)) return;
	const int index = x + y * width;
	if (invalid[index])
	{
		reliability[index] = 0.f;
		return;
	}
	const float d0 = static_cast<float>(disparity[index]);
	const float g0 = static_cast<float>(guide[index]);
	float num = 0.f, den = 0.f;
	for (int j = -radius; j <= radius; j++)
	{
		const int yy = y + j;
		if ((yy < 0) || (yy >= height)) continue;
		for (int i = -radius; i <= radius; i++)
		{
			const int xx = x + i;
			if ((xx < 0) || (xx >= width)) continue;
			const int q = xx + yy * width;
			if (invalid[q]) continue;
			const float dg = static_cast<float>(guide[q]) - g0;
			const float dd = (static_cast<float>(disparity[q]) - d0) / DISPARITY_SCALE;
			const float w = expf(-0.5f * (i * i + j * j) / (sigmaSpace * sigmaSpace)) * expf(-0.5f * dg * dg / (sigmaRange * sigmaRange));
			den += w;
			num += w * expf(-0.5f * dd * dd / (sigmaDepth * sigmaDepth));
		}
	}
	reliability[index] = (den > 0.f) ? (num / den) : 0.f;
}

// Fill invalid (negative) pixels from the nearest valid pixel on the left and on the right of the scanline and
// keep the smaller one (background). One thread per row. A row without any valid pixel becomes 0.
extern "C" __global__ void fillScanline(
	DisparityType* output,
	const DisparityType* input,
	int width,
	int height)
{
	const int y = blockIdx.x * blockDim.x + threadIdx.x;
	if (y >= height) return;
	const DisparityType* in = input + y * width;
	DisparityType* out = output + y * width;
	const DisparityType far = (sizeof(DisparityType) == 2) ? 0x7fff : 0x7fffffff;
	DisparityType last = far;
	for (int x = 0; x < width; x++)  // left to right: nearest valid value on the left
	{
		if (in[x] >= 0) last = in[x];
		out[x] = last;
	}
	last = far;
	for (int x = width - 1; x >= 0; x--)  // right to left
	{
		if (in[x] >= 0)
		{
			last = in[x];
			out[x] = in[x];
			continue;
		}
		const DisparityType v = (last < out[x]) ? last : out[x];
		out[x] = (v == far) ? 0 : v;
	}
}
