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

// Separable box filter (moving sum), the core building block of the guided filter
// (He et al., ECCV 2010 / TPAMI 2013) used by cost-volume filtering. Out-of-image
// samples read as 0 (cudaAddressModeBorder), as cv::boxFilter(..., BORDER_CONSTANT)
// does, so that the GPU and CPU box sums agree exactly on valid (non-truncated) inputs. This kernel has no dependency on stereo/optical
// flow specifics, so it is reusable by any algorithm that needs local box sums
// (e.g. mean/variance filters, other edge-aware filters).
//
// Two passes (horizontal then vertical) turn an O(r^2) window sum into O(r) work.
// The window radius (BOX_FILTER_RADIUS) and the pixel types of the input image (BOX_FILTER_INPUT_TYPE:
// unsigned char, short or float) and of the output (BOX_FILTER_OUTPUT_TYPE) are compile-time constants,
// substituted by box_filter.py. The sums are accumulated in float and the image between the two passes is float;
// an integer output is the sum rounded to nearest and saturated to the type's range.
//
// Two implementations of each pass:
//   boxFilter{Horizontal,Vertical}           one thread per output pixel loops over the window.
//   boxFilter{Horizontal,Vertical}Reduction  one warp per BOX_FILTER_PIXELS consecutive output
//       pixels. The 32 lanes take a strided share of the samples spanning all those windows
//       (each sample is loaded once and added to every window that contains it), then the
//       per-pixel partial sums are combined by a transposed warp-shuffle reduction that
//       leaves each lane group holding one pixel's total. BOX_FILTER_PIXELS = 1, 2, 4, ..., 32.
//       Summation order differs from the loop version, so results agree to float rounding.
//       Block is (32, warps): the horizontal pass has warp ty on row blockIdx.y*warps+ty and
//       columns blockIdx.x*PIXELS..; the vertical pass has warp ty on column
//       blockIdx.x*warps+ty and rows blockIdx.y*PIXELS.. (adjacent warps share cache sectors).

#define FULL_MASK 0xffffffffu

__device__ __forceinline__ BOX_FILTER_OUTPUT_TYPE convertOutput(float v)
{
#if BOX_FILTER_OUTPUT_IS_INTEGER
	v = fminf(fmaxf(rintf(v), static_cast<float>(BOX_FILTER_OUTPUT_MIN)), static_cast<float>(BOX_FILTER_OUTPUT_MAX));
#endif
	return static_cast<BOX_FILTER_OUTPUT_TYPE>(v);
}

extern "C" __global__ void boxFilterHorizontal(
	float* output,
	cudaTextureObject_t texInput,
	int width,
	int height)
{
	const int indexX = blockIdx.x * blockDim.x + threadIdx.x;
	const int indexY = blockIdx.y * blockDim.y + threadIdx.y;
	if ((indexX >= width) || (indexY >= height))
	{
		return;
	}
	float sum = 0.f;
	#pragma unroll
	for (int i = -BOX_FILTER_RADIUS; i <= BOX_FILTER_RADIUS; i++)
	{
		sum += tex2D<BOX_FILTER_INPUT_TYPE>(texInput, indexX + i, indexY);
	}
	output[indexX + indexY * width] = sum;
}

extern "C" __global__ void boxFilterVertical(
	BOX_FILTER_OUTPUT_TYPE* output,
	cudaTextureObject_t texInput,
	int width,
	int height)
{
	const int indexX = blockIdx.x * blockDim.x + threadIdx.x;
	const int indexY = blockIdx.y * blockDim.y + threadIdx.y;
	if ((indexX >= width) || (indexY >= height))
	{
		return;
	}
	float sum = 0.f;
	#pragma unroll
	for (int j = -BOX_FILTER_RADIUS; j <= BOX_FILTER_RADIUS; j++)
	{
		sum += tex2D<float>(texInput, indexX, indexY + j);
	}
	output[indexX + indexY * width] = convertOutput(sum);
}

// Reduces v[0..BOX_FILTER_PIXELS-1] (one partial sum per pixel in every lane) over the 32 lanes.
// Afterwards lane l holds the total of pixel l / (32 / PIXELS); the lanes sharing a pixel hold the
// same value, and the first lane of each group (l % (32 / PIXELS) == 0) is the one that writes it.
__device__ __forceinline__ float transposeReduce(float* v, int lane)
{
	#pragma unroll
	for (int m = BOX_FILTER_PIXELS, off = 16; m > 1; m >>= 1, off >>= 1)
	{
		const bool upper = (lane & off) != 0;
		#pragma unroll
		for (int k = 0; k < m / 2; k++)
		{
			const float send = upper ? v[k] : v[k + m / 2];
			const float keep = upper ? v[k + m / 2] : v[k];
			v[k] = keep + __shfl_xor_sync(FULL_MASK, send, off);
		}
	}
	#pragma unroll
	for (int off = 16 / BOX_FILTER_PIXELS; off >= 1; off >>= 1)
	{
		v[0] += __shfl_xor_sync(FULL_MASK, v[0], off);
	}
	return v[0];
}

extern "C" __global__ void boxFilterHorizontalReduction(
	float* output,
	cudaTextureObject_t texInput,
	int width,
	int height)
{
	const int lane = threadIdx.x;
	const int x0 = blockIdx.x * BOX_FILTER_PIXELS;
	const int indexY = blockIdx.y * blockDim.y + threadIdx.y;
	if (indexY >= height)
	{
		return;
	}
	float v[BOX_FILTER_PIXELS];
	#pragma unroll
	for (int p = 0; p < BOX_FILTER_PIXELS; p++)
	{
		v[p] = 0.f;
	}
	for (int t = -BOX_FILTER_RADIUS + lane; t <= BOX_FILTER_RADIUS + BOX_FILTER_PIXELS - 1; t += 32)
	{
		const float s = tex2D<BOX_FILTER_INPUT_TYPE>(texInput, x0 + t, indexY);
		#pragma unroll
		for (int p = 0; p < BOX_FILTER_PIXELS; p++)
		{
			const int d = t - p;
			v[p] += ((d >= -BOX_FILTER_RADIUS) && (d <= BOX_FILTER_RADIUS)) ? s : 0.f;
		}
	}
	const float sum = transposeReduce(v, lane);
	const int lanesPerPixel = 32 / BOX_FILTER_PIXELS;
	const int indexX = x0 + lane / lanesPerPixel;
	if (((lane % lanesPerPixel) == 0) && (indexX < width))
	{
		output[indexX + indexY * width] = sum;
	}
}

extern "C" __global__ void boxFilterVerticalReduction(
	BOX_FILTER_OUTPUT_TYPE* output,
	cudaTextureObject_t texInput,
	int width,
	int height)
{
	const int lane = threadIdx.x;
	const int indexX = blockIdx.x * blockDim.y + threadIdx.y;
	const int y0 = blockIdx.y * BOX_FILTER_PIXELS;
	if (indexX >= width)
	{
		return;
	}
	float v[BOX_FILTER_PIXELS];
	#pragma unroll
	for (int p = 0; p < BOX_FILTER_PIXELS; p++)
	{
		v[p] = 0.f;
	}
	for (int t = -BOX_FILTER_RADIUS + lane; t <= BOX_FILTER_RADIUS + BOX_FILTER_PIXELS - 1; t += 32)
	{
		const float s = tex2D<float>(texInput, indexX, y0 + t);
		#pragma unroll
		for (int p = 0; p < BOX_FILTER_PIXELS; p++)
		{
			const int d = t - p;
			v[p] += ((d >= -BOX_FILTER_RADIUS) && (d <= BOX_FILTER_RADIUS)) ? s : 0.f;
		}
	}
	const float sum = transposeReduce(v, lane);
	const int lanesPerPixel = 32 / BOX_FILTER_PIXELS;
	const int indexY = y0 + lane / lanesPerPixel;
	if (((lane % lanesPerPixel) == 0) && (indexY < height))
	{
		output[indexX + indexY * width] = convertOutput(sum);
	}
}
