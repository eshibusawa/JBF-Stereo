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

// Color guided filter (He, Sun, Tang, ECCV 2010 / TPAMI 2013), the smoothing step
// used by cost-volume filtering (Rhemann et al., 2011) to aggregate matching
// costs over a support window without blurring across edges of the guide image.
// Box sums (unnormalized) are supplied by box_filter.py/box_filter.cu; this file
// only has the elementwise math that is specific to the guided filter:
//   1. computeLinearCoefficients: per pixel, solve the 3x3 normal equations for
//      (a0, a1, a2, b) from the box-filtered first/second moments of I and p.
//   2. computeOutput: q(x) = mean_a . I(x) + mean_b(x), the box-filtered
//      coefficients evaluated at the (unfiltered) guide.
// mean_X = boxFilter(X) / N, N = boxFilter(ones) (the same formulas as cv2.ximgproc.guidedFilter).

extern "C" __global__ void computeLinearCoefficients(
	float* a0, float* a1, float* a2, float* b,
	const float* sumOnes,
	const float* sumI0, const float* sumI1, const float* sumI2,
	const float* sumP,
	const float* sumI0I0, const float* sumI0I1, const float* sumI0I2,
	const float* sumI1I1, const float* sumI1I2, const float* sumI2I2,
	const float* sumI0P, const float* sumI1P, const float* sumI2P,
	float eps,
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
	const float invN = 1.f / sumOnes[index];

	const float meanI0 = sumI0[index] * invN;
	const float meanI1 = sumI1[index] * invN;
	const float meanI2 = sumI2[index] * invN;
	const float meanP = sumP[index] * invN;

	// covariance of (I, p): cov_Ip = E[I p] - E[I] E[p]
	const float covIp0 = sumI0P[index] * invN - meanI0 * meanP;
	const float covIp1 = sumI1P[index] * invN - meanI1 * meanP;
	const float covIp2 = sumI2P[index] * invN - meanI2 * meanP;

	// covariance of I with itself (3x3 symmetric, regularized by eps on the diagonal)
	const float s00 = sumI0I0[index] * invN - meanI0 * meanI0 + eps;
	const float s01 = sumI0I1[index] * invN - meanI0 * meanI1;
	const float s02 = sumI0I2[index] * invN - meanI0 * meanI2;
	const float s11 = sumI1I1[index] * invN - meanI1 * meanI1 + eps;
	const float s12 = sumI1I2[index] * invN - meanI1 * meanI2;
	const float s22 = sumI2I2[index] * invN - meanI2 * meanI2 + eps;

	// inverse of the symmetric 3x3 matrix via cofactors
	const float c00 = s11 * s22 - s12 * s12;
	const float c01 = s02 * s12 - s01 * s22;
	const float c02 = s01 * s12 - s02 * s11;
	const float c11 = s00 * s22 - s02 * s02;
	const float c12 = s01 * s02 - s00 * s12;
	const float c22 = s00 * s11 - s01 * s01;
	const float det = s00 * c00 + s01 * c01 + s02 * c02;
	const float invDet = 1.f / det;

	const float A0 = covIp0 * c00 * invDet + covIp1 * c01 * invDet + covIp2 * c02 * invDet;
	const float A1 = covIp0 * c01 * invDet + covIp1 * c11 * invDet + covIp2 * c12 * invDet;
	const float A2 = covIp0 * c02 * invDet + covIp1 * c12 * invDet + covIp2 * c22 * invDet;
	a0[index] = A0;
	a1[index] = A1;
	a2[index] = A2;
	b[index] = meanP - A0 * meanI0 - A1 * meanI1 - A2 * meanI2;
}

extern "C" __global__ void computeOutput(
	float* q,
	const float* sumOnes,
	const float* sumA0, const float* sumA1, const float* sumA2, const float* sumB,
	cudaTextureObject_t texI0, cudaTextureObject_t texI1, cudaTextureObject_t texI2,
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
	const float invN = 1.f / sumOnes[index];
	const float meanA0 = sumA0[index] * invN;
	const float meanA1 = sumA1[index] * invN;
	const float meanA2 = sumA2[index] * invN;
	const float meanB = sumB[index] * invN;

	const float i0 = tex2D<float>(texI0, indexX, indexY);
	const float i1 = tex2D<float>(texI1, indexX, indexY);
	const float i2 = tex2D<float>(texI2, indexX, indexY);
	q[index] = meanA0 * i0 + meanA1 * i1 + meanA2 * i2 + meanB;
}
