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

#include <atomic>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <vector>

using namespace TD;

// Every source grid is narrowed on conversion to one of two NanoVDB build
// types (float or Vec3f) regardless of its original OpenVDB precision, so
// only two GPU sampling kernels are ever needed. See SampleVDBPOP.cpp.
// Source channels (one per grid actually in a .vdb file) are only ever
// Scalar or Vector3. Vector2 only ever appears on the *output* attribute
// side, as the result of "Combine Vectors" finding just two (not three) of
// a _x/_y/_z-suffixed group.
enum class VDBChannelKind
{
	Scalar,
	Vector2,
	Vector3,
};

// "Full" = untouched fp32/Vec3f NanoVDB build types (original behavior).
// "Fp8"/"Fp4" = NanoVDB's native quantized scalar build types (~4x/~8x
// smaller than fp32 per voxel value, per-leaf-node adaptive quantization -
// not a naive global min/max). A native Vector3 grid under Fp8/Fp4 splits
// into 3 independent quantized scalar grids, since NanoVDB has no quantized
// vector build type - see convertVec3ToHostQuantized() in SampleVDBPOP.cpp.
// Int32/Int64/Bool/Double grids always convert as Full regardless of this
// setting - see convertGridToHost()'s comment for why.
enum class QuantizeMode
{
	Full,
	Fp8,
	Fp4,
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

// One point attribute that will actually be output: either a direct
// passthrough of a single source channel (scalar or native vector3), or a
// "Combine Vectors" result interleaving 2-3 separate scalar source channels.
// sourceIndices indexes into whatever grid list buildOutputPlan() (in
// SampleVDBPOP.cpp) was given, in x/y/z order for a combined item.
//
// Declared here (not file-local in the .cpp) so SampleVDBPOP can cache the
// last-computed plan as a member and skip recomputing it - via
// computePlanSignature()/myCachedPlan* below - on every cook of a sequence,
// since all frames of one sequence almost always share identical grid
// names/kinds and the grouping never actually changes cook to cook.
struct OutputPlanItem
{
	std::string				name;
	VDBChannelKind			kind = VDBChannelKind::Scalar;
	bool					combined = false;
	std::vector<int32_t>	sourceIndices;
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

// A device-resident coordinate buffer, freed via cudaFree. Wrapped the same
// opaque-ownership way as DeviceGridHandlePtr above so DeviceFrame (below)
// gets correct move semantics for free, with no hand-written destructor.
struct DeviceCoordsDeleter
{
	void operator()(nanovdb::Coord* p) const noexcept
	{
		if (p)
			cudaFree(p);
	}
};
using DeviceCoordsPtr = std::unique_ptr<nanovdb::Coord[], DeviceCoordsDeleter>;

// deviceHandles holds 1 entry normally (Full precision, or a native
// Vector3's single NanoVDB Vec3f grid), or 3 (Fp8/Fp4: NanoVDB has no
// quantized vector build type, so a Vector3 source gets split into 3
// independent quantized scalar grids at load time - see
// convertVec3ToHostQuantized() in SampleVDBPOP.cpp - x/y/z in that order).
// `quantizeMode` says which interpretation applies and which accessor/
// kernel pair (getDeviceGridFloat/launchSampleScalarGrid,
// getDeviceGridFp8/launchSampleScalarGridFp8, or getDeviceGridFp4/
// launchSampleScalarGridFp4) to use.
struct VDBGridChannel
{
	std::string							name;
	VDBChannelKind						kind = VDBChannelKind::Scalar;
	QuantizeMode						quantizeMode = QuantizeMode::Full;
	std::vector<DeviceGridHandlePtr>	deviceHandles;
};

// One grid, converted as far as the CPU can take it: NanoVDB HostBuffer raw
// bytes (plain byte vectors, not nanovdb::GridHandle, so this struct has no
// NanoVDB-internal special members to worry about crossing the loader-thread
// boundary). Produced by loadHostFrame(), which touches no CUDA state at
// all, so it's safe to run on a background thread. `buffers` has the same
// 1-or-3-entries meaning as VDBGridChannel::deviceHandles above.
struct HostGridChannel
{
	std::string							name;
	VDBChannelKind						kind = VDBChannelKind::Scalar;
	QuantizeMode						quantizeMode = QuantizeMode::Full;
	std::vector<std::vector<uint8_t>>	buffers;
};

// Everything needed to build one sequence frame's worth of point data,
// produced entirely on the CPU - openvdb file read, NanoVDB HostBuffer
// conversion, and active-voxel enumeration all happen here. Safe to
// construct on the background loader thread; never touches CUDA.
struct HostFrame
{
	bool			ok = false;
	std::string		error;		// hard failure (e.g. bad file) - see SampleVDBPOP::myErrorMsg
	std::string		warning;	// soft issue (e.g. unsupported grid type skipped)

	std::vector<HostGridChannel>	grids;
	int32_t							positionGridIndex = -1;
	std::vector<nanovdb::Coord>	coords;

	// World-space affine transform of the position grid, reconstructed as
	// origin + i*axisX + j*axisY + k*axisZ. Assumes a linear (non-frustum)
	// VDB transform.
	float3	origin{};
	float3	axisX{};
	float3	axisY{};
	float3	axisZ{};

	int32_t	gridDimX = 0;
	int32_t	gridDimY = 0;
	int32_t	gridDimZ = 0;
	float3	voxelSize{};
};

// The device-resident counterpart of HostFrame - what execute() actually
// samples from. One is cached per sequence frame number in
// SampleVDBPOP::myDeviceCache. All members are move-only RAII types
// (vector, unique_ptr), so this struct needs no hand-written special
// members at all: default move is correct, copy is correctly disabled.
struct DeviceFrame
{
	std::vector<VDBGridChannel>	grids;
	int32_t							positionGridIndex = -1;

	DeviceCoordsPtr		deviceCoords;
	uint32_t			numPoints = 0;

	float3	origin{};
	float3	axisX{};
	float3	axisY{};
	float3	axisZ{};
	int32_t	gridDimX = 0;
	int32_t	gridDimY = 0;
	int32_t	gridDimZ = 0;
	float3	voxelSize{};

	// Eviction bookkeeping for SampleVDBPOP::myDeviceCache's VRAM-budgeted,
	// least-recently-touched-first eviction policy.
	uint64_t	lastTouchedTick = 0;
	// Total device bytes owned by this frame (sum of every grid's NanoVDB
	// buffer plus the coordinate buffer) - set once in uploadDeviceFrame().
	uint64_t	byteSize = 0;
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
	// Returns false only on a hard failure (e.g. no file specified).
	// An unchanged file/sequence is a no-op success, not a reload.
	bool				reloadIfNeeded(const OP_Inputs* inputs);
	void				resetForNewSource();
	void				outputEmpty(POP_Output* output);

	// Resolves the sequence frame number that should be displayed this
	// cook, from the Play Mode/Play/Index parameters and the timeline,
	// then applies the Extend (Hold/Loop) behavior for out-of-range values.
	int32_t				resolveRequestedFrame(const OP_Inputs* inputs) const;

	// Takes myCacheMutex once and copies "which sequence frames are
	// device-cached" into the plain myLastCached* members below, which the
	// Info CHOP/DAT then read lock-free. TouchDesigner polls a selected
	// node's Info CHOP continuously in the UI, and with hundreds of
	// per-frame channels, locking per-channel-per-poll was enough
	// contention against the loader pool to visibly drop framerate -
	// exactly the same reason every other Info CHOP channel here already
	// only ever reads a plain snapshot member, never the mutex directly.
	void				refreshCacheStatusSnapshot();

	// Looks up (or loads, synchronously as a last resort) the DeviceFrame
	// for the given sequence frame number. Returns nullptr on hard failure.
	// When myCacheEnabled is false, bypasses myDeviceCache/myHostRelay
	// entirely and always loads fresh into myUncachedFrame.
	DeviceFrame*		getOrLoadDeviceFrame(int32_t frameNumber);

	std::string			findSequenceFramePath(int32_t frameNumber) const;

	// Caller must already hold myCacheMutex. Evicts least-recently-touched
	// frames (other than protectedFrame, which is never a candidate - the
	// frame currently being displayed must never be evicted out from under
	// the cook that's using it) until the cache's total byte size is back
	// under myCacheByteBudget. Always keeps at least one entry.
	void				evictOverBudgetLocked(int32_t protectedFrame);

	// Main-thread-only: turns a HostFrame's HostBuffer bytes into a
	// device-resident DeviceFrame (createDeviceGridHandle() + coord upload).
	bool				uploadDeviceFrame(HostFrame&& hostFrame, DeviceFrame& outFrame);

	// Starts the loader pool if caching is on and there's still something
	// left to prefetch; stops it if caching is off or every sequence frame
	// is already device-resident (nothing left to do, and idle threads
	// would only cost lock contention/CPU for no benefit).
	void				updateLoaderThreadsForCurrentState(int32_t threadCount);

	void				startLoaderThreads(int32_t threadCount);
	void				stopLoaderThreads();
	// Runs on each background thread. Takes its own copies of the sequence
	// file list/position grid name/grid mask at start time - see the
	// comment on myLoaderThreads for why nothing else is shared except the
	// caches.
	void				loaderThreadMain(std::vector<std::pair<int32_t, std::string>> sequenceFrames,
										std::string positionGridName, std::string gridMask, QuantizeMode quantizeMode);

	const OP_NodeInfo*	myNodeInfo;
	POP_Context*		myContext;
	cudaStream_t		myStream;

	int32_t				myExecuteCount = 0;
	std::string			myErrorMsg;
	std::string			myWarningMsg;

	// Identity of what's currently loaded - reload/re-detect triggers.
	std::string			myLoadedFilePath;
	int64_t				myLoadedFileTime = 0;
	std::string			myLoadedPositionGridName;
	// Comma/space-separated list of grid names/glob patterns (`*`/`?`
	// wildcards) to load; grids that don't match are skipped entirely -
	// never converted, never resident in RAM or VRAM. Empty = load
	// everything (default, backwards compatible). The position grid is
	// always loaded regardless of whether it matches, since topology needs
	// it either way.
	std::string			myLoadedGridMask;
	// "Quantize" parameter - see QuantizeMode's comment.
	QuantizeMode		myLoadedQuantizeMode = QuantizeMode::Full;
	bool				myLoadedSequenceToggle = true;
	bool				myForceReload = true;

	// Sequence file list, sorted by frame number. A non-sequence single
	// file is represented as a one-entry "sequence" numbered 0, so the
	// frame-resolution/caching code below never needs to special-case it.
	std::vector<std::pair<int32_t, std::string>>	mySequenceFrames;
	int32_t				mySequenceFirstFrame = 0;
	int32_t				mySequenceLastFrame = 0;
	bool				myIsSequence = false;

	int32_t				myLastResolvedFrame = 0;

	// Largest numPoints seen across every frame uploaded so far this
	// sequence (main-thread-only: only ever touched from uploadDeviceFrame(),
	// execute() and resetForNewSource(), all main-thread). GPU output
	// buffers in execute() are allocated to this size rather than the
	// current frame's exact point count, so that a sequence whose active
	// voxel count varies frame to frame (near-universal for sim caches)
	// requests the *same* buffer size from TouchDesigner every cook once
	// this has warmed up to the true max - letting whatever pooling
	// createBuffer() does internally actually reuse memory instead of
	// forcing a fresh CUDA allocation (and likely a device sync) every
	// single cook just because the point count moved by a few voxels.
	// POP_PointInfo::numPoints/POP_TopologyInfo::pointPrimitivesCount still
	// carry the real per-frame count, so nothing downstream ever sees or
	// reads the padding - only the backing buffers are oversized.
	uint32_t			myMaxPointsInSequence = 0;

	// "Cache" parameter, re-read every cook. When false, every frame is
	// loaded fresh each time it's needed (into myUncachedFrame below) -
	// myDeviceCache/myHostRelay/the loader pool are all bypassed entirely.
	bool				myCacheEnabled = true;
	// Single-slot holder used only when myCacheEnabled is false.
	DeviceFrame			myUncachedFrame;

	// Taken directly from the "Max Cache Size (MB)" parameter, no clamping
	// against free/total VRAM - the user is trusted not to set this above
	// their actual available VRAM. Fixed for the lifetime of one loaded
	// sequence rather than re-read every cook, same as the rest of the
	// identity/config members set alongside it in reloadIfNeeded().
	uint64_t			myCacheByteBudget = 0;

	// --- Frame caches, shared with the loader threads ---
	// myDeviceCache is only ever written by the main thread (loader threads
	// only read it, to avoid redundantly loading something already
	// device-resident); myHostRelay, myInFlightFrames and myFailedAttempts
	// are read/written by both. All are protected by myCacheMutex.
	std::mutex							myCacheMutex;
	std::map<int32_t, DeviceFrame>		myDeviceCache;
	std::map<int32_t, HostFrame>		myHostRelay;
	std::set<int32_t>					myInFlightFrames;
	// Consecutive failed *background prefetch* attempts per frame. A frame
	// that keeps failing is skipped by the loader pool once this reaches
	// the cap (see loaderThreadMain()) so one bad file can't stall
	// prefetching everything after it - it's never given up on entirely
	// though: the main thread's synchronous fallback in getOrLoadDeviceFrame()
	// always tries again when that frame is actually needed, and a fresh
	// reload clears this map outright.
	std::map<int32_t, int32_t>			myFailedAttempts;
	uint64_t							myCacheTick = 0;

	// --- Background loader thread pool ---
	// Started/stopped around every reload (see resetForNewSource()), so each
	// thread only ever runs against one fixed, immutable-for-its-lifetime
	// sequence file list and position grid name - passed in by value at
	// start time - rather than reading mutable SampleVDBPOP members
	// directly. That removes the need to guard those members with a lock.
	std::vector<std::thread>	myLoaderThreads;
	std::atomic<bool>			myLoaderShouldExit{ false };
	std::atomic<int32_t>		myLoaderTargetFrame{ 0 };

	// Cached from the currently-displayed DeviceFrame, for the Info CHOP/DAT
	// only (those callbacks don't have access to "which frame").
	uint32_t			myNumPoints = 0;
	size_t				myLastNumGrids = 0;
	int32_t				myGridDimX = 0;
	int32_t				myGridDimY = 0;
	int32_t				myGridDimZ = 0;
	float3				myVoxelSize{};
	// Position grid's full reconstructed affine transform (see loadHostFrame()
	// / DeviceFrame::origin+axisX/Y/Z) - exposed via the Info CHOP so a
	// rotated/translated source VDB's transform can be verified directly
	// against what the plugin actually read out of the file, rather than
	// inferred indirectly from worldSize (which only reflects axis lengths,
	// not direction or origin).
	float3				myOrigin{};
	float3				myAxisX{};
	float3				myAxisY{};
	float3				myAxisZ{};
	double				myLastLoadTimeMs = 0.0;
	std::vector<VDBOutputAttribute>	myLastOutputAttributes;

	// Cache-status snapshot for the Info CHOP/DAT - see refreshCacheStatusSnapshot().
	// myLastCachedFlags is parallel-indexed with mySequenceFrames.
	std::vector<bool>	myLastCachedFlags;
	size_t				myLastCachedCount = 0;
	uint64_t			myLastCacheUsedBytes = 0;
	bool				myLastFullyCached = false;

	// buildOutputPlan() (SampleVDBPOP.cpp) does string comparisons/grouping
	// over every grid name - cheap once, but wasteful to redo on every
	// single cook when the grid list is identical to last time (the
	// overwhelmingly common case for consecutive/cached frames of the same
	// sequence). Recomputed only when computePlanSignature() changes.
	std::vector<OutputPlanItem>	myCachedPlan;
	std::string					myCachedPlanSignature;
};
