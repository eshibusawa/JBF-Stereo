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

// Kernel specific to In-loop Feedback Matching (IFM): the depth-cost-volume feedback. The volume analysis, the
// post-processing (left-right check, reliability, fill) and the binary range filter are shared and live in
// this directory (stereo_post, volume_analysis) and Python/JBF.

// Depth-cost-volume feedback (Matsuo et al. (2015), Sec. 3.3/3.4; Fujita et al. (2016), Eqs. (6), (7)): for label d,
//   C'(p, d) = beta * C(p, d) + (1 - beta) * min((d - D'(p))^2, tau^2) / tau^2
// with the raw cost C scaled by rawScale so that both terms live in [0, 1]. In place on the raw cost slice.
// rawScale, beta, 1 / tau^2 and tau^2 are compile-time constants substituted by ifm_stereo.py (IFM_*).
#define rawScale IFM_RAW_SCALE
#define beta IFM_BETA
#define invTau2 IFM_INV_TAU2
#define tau2 IFM_TAU2

extern "C" __global__ void blendFeedback(
	float* cost,
	const float* refined,
	int d,
	int width,
	int height)
{
	const int x = blockIdx.x * blockDim.x + threadIdx.x;
	const int y = blockIdx.y * blockDim.y + threadIdx.y;
	if ((x >= width) || (y >= height)) return;
	const int index = x + y * width;
	const float diff = static_cast<float>(d) - refined[index];
	const float feedback = invTau2 * fminf(diff * diff, tau2);
	cost[index] = beta * (cost[index] * rawScale) + (1.f - beta) * feedback;
}
