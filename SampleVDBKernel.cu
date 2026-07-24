/* Shared Use License: This file is owned by Derivative Inc. (Derivative)
* and can only be used, and/or modified for use, in conjunction with
* Derivative's TouchDesigner software, and only if you are a licensee who has
* accepted Derivative's TouchDesigner license or assignment agreement
* (which also govern the use of this file). You may share or redistribute
* a modified version of this file provided the following conditions are met:
*
* 1. The shared file or redistribution must retain the information set out
* above and this list of conditions.
* 2. Derivative's name (Derivative Inc.) or its trademarks may not be used
* to endorse or promote products derived from this file without specific
* prior written permission from Derivative.
*/

// This file must only depend on NanoVDB (header-only, no Boost/TBB/OpenVDB),
// so the CUDA compile here stays fast and never has to see OpenVDB's heavy
// dependency chain. All OpenVDB-side work happens in SampleVDBPOP.cpp on the
// CPU; this file only ever receives plain device pointers/coordinate arrays.

#include "cuda_runtime.h"
#include "device_launch_parameters.h"

#include <nanovdb/NanoVDB.h>
#include <nanovdb/GridHandle.h>
#include <nanovdb/cuda/DeviceBuffer.h>

#include <cstring>

// nanovdb::GridHandle<nanovdb::cuda::DeviceBuffer>'s move constructor and
// assignment are only defined when compiled by nvcc (nanovdb/cuda/
// GridHandle.cuh is conditionally included under __CUDACC__), so it can
// only safely be constructed/destroyed from this file. SampleVDBPOP.cpp
// never touches the type directly - it hands over a plain host buffer
// (from a NanoVDB HostBuffer conversion, which needs no CUDA compilation)
// and gets back an opaque owning pointer it can store, pass to a kernel
// launcher, and destroy without ever naming the real type.
extern "C++"
{

void*
createDeviceGridHandle(const void* hostData, uint64_t size, int device, cudaStream_t stream)
{
	using BufferT = nanovdb::cuda::DeviceBuffer;
	BufferT buffer = BufferT::create(size, nullptr, cudaCpuDeviceId, stream);
	std::memcpy(buffer.data(), hostData, size);

	auto* handle = new nanovdb::GridHandle<BufferT>(std::move(buffer));
	handle->deviceUpload(device, (void*)stream, /*sync=*/true);
	return handle;
}

const nanovdb::NanoGrid<float>*
getDeviceGridFloat(void* opaqueHandle)
{
	auto* handle = static_cast<nanovdb::GridHandle<nanovdb::cuda::DeviceBuffer>*>(opaqueHandle);
	return handle->deviceGrid<float>();
}

const nanovdb::NanoGrid<nanovdb::Vec3f>*
getDeviceGridVec3f(void* opaqueHandle)
{
	auto* handle = static_cast<nanovdb::GridHandle<nanovdb::cuda::DeviceBuffer>*>(opaqueHandle);
	return handle->deviceGrid<nanovdb::Vec3f>();
}

void
destroyDeviceGridHandle(void* opaqueHandle)
{
	delete static_cast<nanovdb::GridHandle<nanovdb::cuda::DeviceBuffer>*>(opaqueHandle);
}

} // extern "C++"

namespace
{

int
divUp(int a, int b)
{
	return ((a % b) != 0) ? (a / b + 1) : (a / b);
}

__global__ void
computeWorldPositionsKernel(const nanovdb::Coord* coords, uint32_t numPoints,
							float3 origin, float3 axisX, float3 axisY, float3 axisZ,
							float3* outPositions)
{
	unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= numPoints)
		return;

	const nanovdb::Coord& c = coords[i];
	outPositions[i] = make_float3(
		origin.x + c.x() * axisX.x + c.y() * axisY.x + c.z() * axisZ.x,
		origin.y + c.x() * axisX.y + c.y() * axisY.y + c.z() * axisZ.y,
		origin.z + c.x() * axisX.z + c.y() * axisY.z + c.z() * axisZ.z);
}

// Each thread does exactly one lookup, so a ReadAccessor (which caches the
// path to the last-visited leaf for spatially-coherent repeated queries)
// buys nothing here - a plain tree lookup is the right tool.
//
// stride/componentOffset let this same kernel either write a plain 1-float-
// per-point attribute (stride=1, offset=0) or interleave into one component
// of a combined multi-component attribute (e.g. writing "velocity_y" into
// the middle float of every 3-float "velocity" entry: stride=3, offset=1) -
// this is how "Combine Vectors" merges separate scalar grids without an
// extra copy pass.
__global__ void
sampleScalarGridKernel(const nanovdb::NanoGrid<float>* grid, const nanovdb::Coord* coords,
						uint32_t numPoints, float* outValues, uint32_t stride, uint32_t componentOffset)
{
	unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= numPoints)
		return;

	outValues[i * stride + componentOffset] = grid->tree().getValue(coords[i]);
}

// Composes the "Color" point attribute from two already-sampled attribute
// buffers (not from a VDB grid directly): colorSrc's first 1-3 components
// become r/g/b (unused channels default to 0), alphaSrc (if given) becomes
// a. Missing sources default to black / fully opaque.
__global__ void
composeColorKernel(const float* colorSrc, uint32_t colorComponents, const float* alphaSrc,
					uint32_t numPoints, float4* outColor)
{
	unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= numPoints)
		return;

	float4 c = make_float4(0.0f, 0.0f, 0.0f, 1.0f);
	if (colorSrc)
	{
		if (colorComponents >= 1)
			c.x = colorSrc[i * colorComponents + 0];
		if (colorComponents >= 2)
			c.y = colorSrc[i * colorComponents + 1];
		if (colorComponents >= 3)
			c.z = colorSrc[i * colorComponents + 2];
	}
	if (alphaSrc)
		c.w = alphaSrc[i];

	outColor[i] = c;
}

__global__ void
sampleVec3GridKernel(const nanovdb::NanoGrid<nanovdb::Vec3f>* grid, const nanovdb::Coord* coords,
						uint32_t numPoints, float3* outValues)
{
	unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= numPoints)
		return;

	nanovdb::Vec3f v = grid->tree().getValue(coords[i]);
	outValues[i] = make_float3(v[0], v[1], v[2]);
}

__global__ void
fillIdentityIndicesKernel(uint32_t* outIndices, uint32_t numPoints)
{
	unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= numPoints)
		return;

	outIndices[i] = i;
}

} // namespace

cudaError_t
launchComputeWorldPositions(const nanovdb::Coord* coords, uint32_t numPoints,
							float3 origin, float3 axisX, float3 axisY, float3 axisZ,
							float3* outPositions, cudaStream_t stream)
{
	if (numPoints == 0)
		return cudaSuccess;

	dim3 blockSize(256, 1, 1);
	dim3 gridSize(divUp((int)numPoints, blockSize.x), 1, 1);
	computeWorldPositionsKernel<<<gridSize, blockSize, 0, stream>>>(coords, numPoints, origin, axisX, axisY, axisZ, outPositions);
	return cudaGetLastError();
}

cudaError_t
launchSampleScalarGrid(const nanovdb::NanoGrid<float>* grid, const nanovdb::Coord* coords,
						uint32_t numPoints, float* outValues, uint32_t stride, uint32_t componentOffset,
						cudaStream_t stream)
{
	if (numPoints == 0)
		return cudaSuccess;

	dim3 blockSize(256, 1, 1);
	dim3 gridSize(divUp((int)numPoints, blockSize.x), 1, 1);
	sampleScalarGridKernel<<<gridSize, blockSize, 0, stream>>>(grid, coords, numPoints, outValues, stride, componentOffset);
	return cudaGetLastError();
}

cudaError_t
launchComposeColor(const float* colorSrc, uint32_t colorComponents, const float* alphaSrc,
					uint32_t numPoints, float4* outColor, cudaStream_t stream)
{
	if (numPoints == 0)
		return cudaSuccess;

	dim3 blockSize(256, 1, 1);
	dim3 gridSize(divUp((int)numPoints, blockSize.x), 1, 1);
	composeColorKernel<<<gridSize, blockSize, 0, stream>>>(colorSrc, colorComponents, alphaSrc, numPoints, outColor);
	return cudaGetLastError();
}

cudaError_t
launchSampleVec3Grid(const nanovdb::NanoGrid<nanovdb::Vec3f>* grid, const nanovdb::Coord* coords,
						uint32_t numPoints, float3* outValues, cudaStream_t stream)
{
	if (numPoints == 0)
		return cudaSuccess;

	dim3 blockSize(256, 1, 1);
	dim3 gridSize(divUp((int)numPoints, blockSize.x), 1, 1);
	sampleVec3GridKernel<<<gridSize, blockSize, 0, stream>>>(grid, coords, numPoints, outValues);
	return cudaGetLastError();
}

cudaError_t
launchFillIdentityIndices(uint32_t* outIndices, uint32_t numPoints, cudaStream_t stream)
{
	if (numPoints == 0)
		return cudaSuccess;

	dim3 blockSize(256, 1, 1);
	dim3 gridSize(divUp((int)numPoints, blockSize.x), 1, 1);
	fillIdentityIndicesKernel<<<gridSize, blockSize, 0, stream>>>(outIndices, numPoints);
	return cudaGetLastError();
}
