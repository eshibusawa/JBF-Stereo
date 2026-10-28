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

// Per-pixel analysis of an aggregated cost volume (N, H, W), shared by CVF and IFM.
//
// Per pixel: the cost at the given disparity, the second-lowest cost among labels farther than 1 from it
// (uniqueness filter), and the parabola vertex offset around it (sub-pixel interpolation; Matsuo et al., 2015, Sec. 3.5).
// A label d is stored in plane d - minDisparity.
extern "C" __global__ void analyzeVolume(
	float* bestCost,
	float* secondCost,
	float* subpixelOffset,
	const float* volume,
	const int* disparity,
	int minDisparity,
	int numDisparities,
	int width,
	int height)
{
	const int x = blockIdx.x * blockDim.x + threadIdx.x;
	const int y = blockIdx.y * blockDim.y + threadIdx.y;
	if ((x >= width) || (y >= height)) return;
	const int index = x + y * width;
	const size_t plane = static_cast<size_t>(width) * height;
	const int best = disparity[index] - minDisparity;
	const float c0 = volume[best * plane + index];
	float second = 3.4e38f;
	for (int d = 0; d < numDisparities; d++)
	{
		if (abs(d - best) > 1)
		{
			second = fminf(second, volume[d * plane + index]);
		}
	}
	float offset = 0.f;
	if (best > 0 && best < numDisparities - 1)
	{
		const float cm = volume[(best - 1) * plane + index];
		const float cp = volume[(best + 1) * plane + index];
		const float denom = 2.f * (cm + cp - 2.f * c0);
		// the centre may come from a refinement, not from this volume's minimum: interpolate only at a local
		// minimum, where the vertex of the parabola lies within +-0.5
		if ((denom > 1e-12f) && (c0 <= cm) && (c0 <= cp))
		{
			offset = (cm - cp) / denom;  // d' = d - (C(d+) - C(d-)) / (2 (C(d+) + C(d-) - 2 C(d)))
		}
	}
	bestCost[index] = c0;
	secondCost[index] = second;
	subpixelOffset[index] = offset;
}
