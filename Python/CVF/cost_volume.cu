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

// Raw (pre-filtering) matching cost for one disparity label of stereo cost-volume
// filtering (Rhemann et al., 2011), (the formula is in the comment below):
//   C(x, d) = gamma * min(|I_ref(x) - I_other(x - sign*d)| / 3, threshColor)
//           + (1 - gamma) * min(|Gx_ref(x) - Gx_other(x - sign*d)|, threshGrad)
// where Gx is the x-direction gradient of grayscale. Pixels whose correspondence
// falls outside the image use threshBorder in place of the (nonexistent) sample,
// for both the color and gradient terms.
//
// threshBorder / threshColor / threshGrad and the color weight gamma are compile-time constants
// substituted by cost_volume.py (COST_VOLUME_THRESH_*, COST_VOLUME_GAMMA), so they fold into the kernel.
#define threshBorder COST_VOLUME_THRESH_BORDER
#define threshColor COST_VOLUME_THRESH_COLOR
#define threshGrad COST_VOLUME_THRESH_GRAD
#define colorWeight COST_VOLUME_GAMMA

// This kernel only knows about one disparity label; computeCostVolumeSlice is
// called once per label by cvf_stereo.py, with the resulting slice fed into the
// guided filter. It has no dependency on any particular label-selection strategy
// (WTA/CVF here, but the same slice could feed a PatchMatch-style random search).

extern "C" __global__ void computeStereoRawCost(
	float* cost,
	cudaTextureObject_t texRefColor0, cudaTextureObject_t texRefColor1, cudaTextureObject_t texRefColor2,
	cudaTextureObject_t texRefGrad,
	cudaTextureObject_t texOtherColor0, cudaTextureObject_t texOtherColor1, cudaTextureObject_t texOtherColor2,
	cudaTextureObject_t texOtherGrad,
	int disparity,
	int sign,
	int width,
	int height)
{
	const int indexX = blockIdx.x * blockDim.x + threadIdx.x;
	const int indexY = blockIdx.y * blockDim.y + threadIdx.y;
	if ((indexX >= width) || (indexY >= height))
	{
		return;
	}
	const int xOther = indexX - sign * disparity;
	const bool inside = (xOther >= 0) && (xOther < width);

	const float r0 = tex2D<float>(texRefColor0, indexX, indexY);
	const float r1 = tex2D<float>(texRefColor1, indexX, indexY);
	const float r2 = tex2D<float>(texRefColor2, indexX, indexY);
	const float rg = tex2D<float>(texRefGrad, indexX, indexY);

	const float o0 = inside ? tex2D<float>(texOtherColor0, xOther, indexY) : threshBorder;
	const float o1 = inside ? tex2D<float>(texOtherColor1, xOther, indexY) : threshBorder;
	const float o2 = inside ? tex2D<float>(texOtherColor2, xOther, indexY) : threshBorder;
	const float og = inside ? tex2D<float>(texOtherGrad, xOther, indexY) : threshBorder;

	const float dc = (fabsf(o0 - r0) + fabsf(o1 - r1) + fabsf(o2 - r2)) / 3.f;
	const float dg = fabsf(og - rg);

	const int index = indexX + indexY * width;
	cost[index] = colorWeight * fminf(dc, threshColor) + (1.f - colorWeight) * fminf(dg, threshGrad);
}

// WTA update: keep the disparity whose filtered cost is the smallest seen so far
// (ties keep the earlier, i.e. smaller, disparity -- a strict `<` update).
extern "C" __global__ void updateWinner(
	float* bestCost,
	int* bestDisparity,
	const float* filteredCost,
	int disparity,
	int width,
	int height)
{
	const int indexX = blockIdx.x * blockDim.x + threadIdx.x;
	const int indexY = blockIdx.y * blockDim.y + threadIdx.y;
	if ((indexX >= width) || (indexY >= height))
	{
		return;
	}
	const int index = indexX + indexY * width;
	const float c = filteredCost[index];
	if (c < bestCost[index])
	{
		bestCost[index] = c;
		bestDisparity[index] = disparity;
	}
}
