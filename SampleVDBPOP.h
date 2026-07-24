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

#pragma once

#include "POP_CPlusPlusBase.h"
#include "cuda_runtime.h"

#include <nanovdb/NanoVDB.h>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

using namespace TD;

// Every source grid is narrowed on conversion to one of two NanoVDB build
// types (float or Vec3f) regardless of its original OpenVDB precision, so
// only two GPU sampling kernels are ever needed. See SampleVDBPOP.cpp.
// Source channels (one per grid actually in the .vdb file) are only ever
// Scalar or Vector3. Vector2 only ever appears on the *output* attribute
// side, as the result of "Combine Vectors" finding just two (not three) of
// a _x/_y/_z-suffixed group.
enum class VDBChannelKind
{
	Scalar,
	Vector2,
	Vector3,
};

// A snapshot of one point attribute actually written out by the last
// execute(), after "Combine Vectors" has been applied - used only to answer
// getInfoDATSize()/getInfoDATEntries().
struct VDBOutputAttribute
{
	std::string		name;
	VDBChannelKind	kind = VDBChannelKind::Scalar;
	bool			combined = false;
};

// Owns a device-resident nanovdb::GridHandle<nanovdb::cuda::DeviceBuffer>,
// but only as an opaque pointer: that type's move constructor/assignment
// are only defined when compiled by nvcc, so plain cl.exe-compiled code
// (this header is included from SampleVDBPOP.cpp, which also includes
// OpenVDB - and OpenVDB cannot be compiled by nvcc at all, see the comment
// in SampleVDBKernel.cu) must never name the real type. Created/destroyed
// via the extern functions defined in SampleVDBKernel.cu.
struct DeviceGridHandleDeleter
{
	void operator()(void* handle) const noexcept;
};
using DeviceGridHandlePtr = std::unique_ptr<void, DeviceGridHandleDeleter>;

struct VDBGridChannel
{
	std::string			name;
	VDBChannelKind		kind = VDBChannelKind::Scalar;
	DeviceGridHandlePtr	deviceHandle;
};

class SampleVDBPOP : public POP_CPlusPlusBase
{
public:
	SampleVDBPOP(const OP_NodeInfo* info, POP_Context* context);
	virtual ~SampleVDBPOP();

	virtual void		getGeneralInfo(POP_GeneralInfo*, const OP_Inputs*, void* reserved1) override;

	virtual void		execute(POP_Output*, const OP_Inputs*, void* reserved) override;

	virtual int32_t		getNumInfoCHOPChans(void* reserved) override;
	virtual void		getInfoCHOPChan(int32_t index,
										OP_InfoCHOPChan* chan,
										void* reserved) override;

	virtual bool		getInfoDATSize(OP_InfoDATSize* infoSize, void* reserved) override;
	virtual void		getInfoDATEntries(int32_t index,
											int32_t nEntries,
											OP_InfoDATEntries* entries,
											void* reserved) override;

	virtual void		getErrorString(OP_String* error, void* reserved) override;
	virtual void		getWarningString(OP_String* warning, void* reserved) override;

	virtual void		setupParameters(OP_ParameterManager* manager, void* reserved) override;
	virtual void		pulsePressed(const char* name, void* reserved) override;
	virtual void		buildDynamicMenu(const OP_Inputs* inputs, OP_BuildDynamicMenuInfo* info, void* reserved) override;

private:
	// Returns false only on a hard failure (e.g. no valid position grid).
	// An unchanged file is a no-op success, not a reload.
	bool				reloadIfNeeded(const OP_Inputs* inputs);
	bool				loadVDB(const std::string& path, const std::string& positionGridName);
	void				clearGrids();
	void				outputEmpty(POP_Output* output);

	const OP_NodeInfo*	myNodeInfo;
	POP_Context*		myContext;
	cudaStream_t		myStream;

	int32_t				myExecuteCount = 0;
	std::string			myErrorMsg;
	std::string			myWarningMsg;

	// Cache key: only re-parse/re-convert the file when one of these changes,
	// or the user presses Reload. Keeps steady-state cooks GPU-only.
	std::string			myLoadedFilePath;
	int64_t				myLoadedFileTime = 0;
	std::string			myLoadedPositionGridName;
	bool				myForceReload = true;

	std::vector<VDBGridChannel>	myGrids;
	int32_t							myPositionGridIndex = -1;

	// World-space affine transform of the position grid, reconstructed as
	// origin + i*axisX + j*axisY + k*axisZ. Computed once at load time on
	// the CPU from the grid's openvdb::math::Transform, then reused every
	// frame by a GPU kernel. Assumes a linear (non-frustum) VDB transform.
	float3				myOrigin{};
	float3				myAxisX{};
	float3				myAxisY{};
	float3				myAxisZ{};

	// Position grid metadata, for the Info CHOP only (getInfoCHOPChan).
	int32_t				myGridDimX = 0;
	int32_t				myGridDimY = 0;
	int32_t				myGridDimZ = 0;
	float3				myVoxelSize{};

	nanovdb::Coord*		myDeviceCoords = nullptr;
	size_t				myDeviceCoordsCapacity = 0;
	uint32_t			myNumPoints = 0;

	double				myLastLoadTimeMs = 0.0;

	// Snapshot of the last execute()'s output attribute list (post-combine),
	// for the Info DAT only.
	std::vector<VDBOutputAttribute>	myLastOutputAttributes;
};
