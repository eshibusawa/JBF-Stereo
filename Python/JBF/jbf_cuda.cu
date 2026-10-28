// This file is part of JBF-Stereo.
// Copyright (c) 2022, 2026, Eijiro Shibusawa <phd_kimberlite@yahoo.co.jp>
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

__constant__ float g_BFRange[BILATERAL_FILTER_COEFFICIENTS_SIZE_RANGE];
__constant__ float g_BFSpace[BILATERAL_FILTER_COEFFICIENTS_SIZE_SPACE];

// Replaced by jbf.py at compile time.
#define RADIUS_H BILATERAL_FILTER_RADIUS_H            // weighted joint bilateral filter
#define RADIUS_V BILATERAL_FILTER_RADIUS_V
#define JNF_RADIUS_H NEAREST_FILTER_RADIUS_H          // joint nearest filter
#define JNF_RADIUS_V NEAREST_FILTER_RADIUS_V
#define USE_JNF BILATERAL_FILTER_USE_NEAREST_FILTER             // 0: output the weighted JBF value as it is
#define OUTSIDE_IS_INVALID BILATERAL_FILTER_OUTSIDE_IS_INVALID  // 1: samples outside the image are invalid pixels
typedef BILATERAL_FILTER_PIXEL_TYPE PixelType;  // short (disparity, x16 fixed point) or float (cost); negative = invalid

// Disparity sample; negative = invalid. The texture's own address mode applies unless OUTSIDE_IS_INVALID.
__device__ __forceinline__ PixelType readImage(cudaTextureObject_t tex, int x, int y, int width, int height)
{
#if OUTSIDE_IS_INVALID
	if (x < 0 || y < 0 || x >= width || y >= height)
	{
		return -1;
	}
#endif
	return tex2D<PixelType>(tex, x, y);
}

extern "C" __global__ void applyJointBilateralFilter(
	PixelType* output,
	cudaTextureObject_t texImage,
	cudaTextureObject_t texGuide,
	int width,
	int height)
{
	const int indexX = blockIdx.x * blockDim.x + threadIdx.x;
	const int indexY = blockIdx.y * blockDim.y + threadIdx.y;

	if ((indexX >= width) || (indexY >= height))
	{
		return;
	}

	float sumVal = 0.f;
	float sumWeight = 0.f;
	unsigned char guideVal0 = tex2D<unsigned char>(texGuide, indexX, indexY);
	PixelType imageVal0 = tex2D<PixelType>(texImage, indexX, indexY);
	// Weighted Joint Bilateral Fitler
	#pragma unroll
	for (int j = -RADIUS_V; j <= RADIUS_V; j++)
	{
		#pragma unroll
		for (int i = -RADIUS_H; i <= RADIUS_H; i++)
		{
			PixelType imageVal = readImage(texImage, indexX + i, indexY + j, width, height);
			unsigned char guideVal = tex2D<unsigned char>(texGuide, indexX + i, indexY + j);
			float weightVal = (imageVal < 0) ? 0.f : 1.f;

			float w = weightVal * g_BFSpace[(j + RADIUS_V) * (2 * RADIUS_H + 1) + (i + RADIUS_H)] * g_BFRange[abs(static_cast<int>(guideVal0) - guideVal)];
			sumWeight += w;
			sumVal = fmaf(static_cast<float>(imageVal), w, sumVal);
		}
	}

	const int index = indexX + indexY * width;
	PixelType outVal = imageVal0;
	unsigned short minDiff = 1 << 15;
	if (sumWeight > 0.f)
	{
		const PixelType outVal0 = static_cast<PixelType>(sumVal/sumWeight);
#if !USE_JNF
		outVal = outVal0;
#else
		// Joint Nearest Filter
		#pragma unroll
		for (int j = -JNF_RADIUS_V; j <= JNF_RADIUS_V; j++)
		{
			#pragma unroll
			for (int i = -JNF_RADIUS_H; i <= JNF_RADIUS_H; i++)
			{
				const PixelType imageVal = readImage(texImage, indexX + i, indexY + j, width, height);
				if (imageVal < 0)
				{
					continue;
				}
				const unsigned short diff = abs(outVal0 - imageVal);  // USE_JNF is for the short type only (jbf.py)
				outVal = (diff < minDiff) ? imageVal : outVal;
				minDiff = (diff < minDiff) ? diff : minDiff;
			}
		}
#endif
	}
	output[index] = outVal;
}

// Binary range filter (Matsuo et al., 2015, Sec. 3.5, after Yang et al.): average of the neighbours whose value differs
// from the center by less than `threshold` (g(p, q) = 1 if |D_p - D_q| < threshold, else 0). Window clipped at the border.
extern "C" __global__ void binaryRangeFilter(
	float* output,
	const float* input,
	float threshold,
	int radius,
	int width,
	int height)
{
	const int x = blockIdx.x * blockDim.x + threadIdx.x;
	const int y = blockIdx.y * blockDim.y + threadIdx.y;
	if ((x >= width) || (y >= height)) return;
	const int index = x + y * width;
	const float d0 = input[index];
	float sum = 0.f;
	int count = 0;
	for (int j = -radius; j <= radius; j++)
	{
		const int yy = y + j;
		if ((yy < 0) || (yy >= height)) continue;
		for (int i = -radius; i <= radius; i++)
		{
			const int xx = x + i;
			if ((xx < 0) || (xx >= width)) continue;
			const float d = input[xx + yy * width];
			if (fabsf(d - d0) < threshold)
			{
				sum += d;
				count++;
			}
		}
	}
	output[index] = sum / count;  // count >= 1: the center always qualifies
}
