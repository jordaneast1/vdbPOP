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

#include "SampleVDBPOP.h"

#include <openvdb/openvdb.h>
#include <openvdb/io/File.h>
#include <openvdb/tools/Prune.h>

// Must be defined before CreateNanoGrid.h is first included: it selects
// NanoVDB's OpenVDB-aware conversion code path (which calls the real
// openvdb::Grid API, e.g. getGridClass()) instead of a generic fallback
// that assumes a different, non-OpenVDB grid interface and fails to compile
// against real openvdb::Grid<T> types.
#define NANOVDB_USE_OPENVDB
#include <nanovdb/tools/CreateNanoGrid.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <filesystem>
#include <map>
#include <mutex>

namespace fs = std::filesystem;

// Kernel launchers and device-handle management, defined in
// SampleVDBKernel.cu. That file only depends on NanoVDB, never on OpenVDB
// (which cannot be compiled by nvcc at all - see the comment there), so
// this extern block is the only boundary between the two.
extern cudaError_t launchComputeWorldPositions(const nanovdb::Coord* coords, uint32_t numPoints,
												float3 origin, float3 axisX, float3 axisY, float3 axisZ,
												float3* outPositions, cudaStream_t stream);
extern cudaError_t launchSampleScalarGrid(const nanovdb::NanoGrid<float>* grid, const nanovdb::Coord* coords,
											uint32_t numPoints, float* outValues, uint32_t stride,
											uint32_t componentOffset, cudaStream_t stream);
extern cudaError_t launchSampleScalarGridFp8(const nanovdb::NanoGrid<nanovdb::Fp8>* grid, const nanovdb::Coord* coords,
											uint32_t numPoints, float* outValues, uint32_t stride,
											uint32_t componentOffset, cudaStream_t stream);
extern cudaError_t launchSampleScalarGridFp4(const nanovdb::NanoGrid<nanovdb::Fp4>* grid, const nanovdb::Coord* coords,
											uint32_t numPoints, float* outValues, uint32_t stride,
											uint32_t componentOffset, cudaStream_t stream);
extern cudaError_t launchSampleVec3Grid(const nanovdb::NanoGrid<nanovdb::Vec3f>* grid, const nanovdb::Coord* coords,
											uint32_t numPoints, float3* outValues, cudaStream_t stream);
extern cudaError_t launchFillIdentityIndices(uint32_t* outIndices, uint32_t numPoints, cudaStream_t stream);
extern cudaError_t launchComposeColor(const float* colorSrc, uint32_t colorComponents, const float* alphaSrc,
										uint32_t numPoints, float4* outColor, cudaStream_t stream);

extern void* createDeviceGridHandle(const void* hostData, uint64_t size, int device, cudaStream_t stream);
extern const nanovdb::NanoGrid<float>* getDeviceGridFloat(void* opaqueHandle);
extern const nanovdb::NanoGrid<nanovdb::Fp8>* getDeviceGridFp8(void* opaqueHandle);
extern const nanovdb::NanoGrid<nanovdb::Fp4>* getDeviceGridFp4(void* opaqueHandle);
extern const nanovdb::NanoGrid<nanovdb::Vec3f>* getDeviceGridVec3f(void* opaqueHandle);
extern void destroyDeviceGridHandle(void* opaqueHandle);

void
DeviceGridHandleDeleter::operator()(void* handle) const noexcept
{
	if (handle)
		destroyDeviceGridHandle(handle);
}

static void
ensureOpenVDBInitialized()
{
	static std::once_flag flag;
	std::call_once(flag, []() { openvdb::initialize(); });
}

namespace
{

// --- OpenVDB -> NanoVDB HostBuffer conversion (CPU-only, thread-safe) ------
//
// Every scalar OpenVDB type narrows to `float`, every vector type narrows to
// `nanovdb::Vec3f`, so only two GPU sampling kernels are ever needed
// regardless of the source grid's original precision. Stops at a NanoVDB
// HostBuffer (plain bytes, no CUDA involved) - the device upload happens
// later, only on the main thread, in SampleVDBPOP::uploadDeviceFrame().

// Collapses provably-redundant sparse structure (regions where every active
// value is exactly identical get merged into a single tile) before NanoVDB
// conversion - free and lossless: tol=0 (the default) means only EXACT
// matches are merged, so no value anywhere changes, only how compactly the
// unchanged values are stored. Simulation caches routinely have some of this
// (e.g. narrow-band padding, or regions a solver touched but left at
// background value), so it's applied unconditionally, not gated by a
// parameter. Works on a private tree copy - the source grid comes from a
// shared, possibly still delayed-loading openvdb::io::File read, and must
// never be mutated out from under it.
template<typename SrcGridT>
typename SrcGridT::Ptr
prunedCopy(const SrcGridT& srcGrid)
{
	typename SrcGridT::TreeType::Ptr prunedTree(new typename SrcGridT::TreeType(srcGrid.tree()));
	openvdb::tools::prune(*prunedTree);

	typename SrcGridT::Ptr result = SrcGridT::create(prunedTree);
	result->setTransform(srcGrid.transform().copy());
	result->setGridClass(srcGrid.getGridClass());
	result->setName(srcGrid.getName());
	return result;
}

template<typename SrcGridT, typename DstBuildT>
bool
convertTypedToHost(const openvdb::GridBase::ConstPtr& baseGrid, bool isPositionGrid,
					HostGridChannel& outChannel, VDBChannelKind kind, std::vector<nanovdb::Coord>* outCoords,
					QuantizeMode mode)
{
	typename SrcGridT::ConstPtr srcGrid = openvdb::gridConstPtrCast<SrcGridT>(baseGrid);
	if (!srcGrid)
		return false;
	typename SrcGridT::Ptr typedGrid = prunedCopy(*srcGrid);

	nanovdb::GridHandle<nanovdb::HostBuffer> hostHandle =
		nanovdb::tools::createNanoGrid<SrcGridT, DstBuildT, nanovdb::HostBuffer>(*typedGrid);

	const uint8_t* data = (const uint8_t*)hostHandle.data();
	outChannel.buffers.assign(1, std::vector<uint8_t>(data, data + hostHandle.bufferSize()));
	outChannel.kind = kind;
	outChannel.quantizeMode = mode;

	if (isPositionGrid && outCoords)
	{
		outCoords->reserve(outCoords->size() + typedGrid->activeVoxelCount());
		for (auto iter = typedGrid->cbeginValueOn(); iter; ++iter)
		{
			openvdb::Coord c = iter.getCoord();
			outCoords->emplace_back(c.x(), c.y(), c.z());
		}
	}
	return true;
}

// NanoVDB has no quantized build type for vector-valued trees (Vec3u8 exists
// only as PointDataGrid "blind data", not as a usable tree value type - see
// NanoVDB.h). To get a quantized native Vector3 grid, split it into 3
// independent scalar FloatGrids sharing the same transform/topology, then
// quantize each exactly like a real scalar grid (mode must be Fp8 or Fp4 -
// never called with Full). Sampled back at execute() time as 3 interleaved
// scalar reads into one packed float3 - the same "stride=3" mechanism
// "Combine Vectors" already uses for genuinely-separate _x/_y/_z source grids.
template<typename SrcGridT>
bool
convertVec3ToHostQuantized(const openvdb::GridBase::ConstPtr& baseGrid, bool isPositionGrid,
							HostGridChannel& outChannel, std::vector<nanovdb::Coord>* outCoords, QuantizeMode mode)
{
	typename SrcGridT::ConstPtr typedGrid = openvdb::gridConstPtrCast<SrcGridT>(baseGrid);
	if (!typedGrid)
		return false;

	openvdb::FloatGrid::Ptr comp[3];
	for (int a = 0; a < 3; a++)
	{
		comp[a] = openvdb::FloatGrid::create(0.0f);
		comp[a]->setTransform(typedGrid->transform().copy());
	}
	openvdb::FloatGrid::Accessor acc[3] = { comp[0]->getAccessor(), comp[1]->getAccessor(), comp[2]->getAccessor() };

	if (isPositionGrid && outCoords)
		outCoords->reserve(outCoords->size() + typedGrid->activeVoxelCount());

	for (auto iter = typedGrid->cbeginValueOn(); iter; ++iter)
	{
		openvdb::Coord c = iter.getCoord();
		auto v = iter.getValue();
		acc[0].setValue(c, (float)v.x());
		acc[1].setValue(c, (float)v.y());
		acc[2].setValue(c, (float)v.z());

		if (isPositionGrid && outCoords)
			outCoords->emplace_back(c.x(), c.y(), c.z());
	}

	outChannel.buffers.clear();
	outChannel.buffers.reserve(3);
	for (int a = 0; a < 3; a++)
	{
		// Each synthetic component grid gets its own prune pass too - setValue()
		// during the split above always realizes real leaf voxels, so any
		// locally-uniform regions (e.g. an all-zero component) need this to be
		// collapsed, same as convertTypedToHost() does for a real source grid.
		openvdb::FloatGrid::Ptr pruned = prunedCopy(*comp[a]);
		nanovdb::GridHandle<nanovdb::HostBuffer> hostHandle = (mode == QuantizeMode::Fp4)
			? nanovdb::tools::createNanoGrid<openvdb::FloatGrid, nanovdb::Fp4, nanovdb::HostBuffer>(*pruned)
			: nanovdb::tools::createNanoGrid<openvdb::FloatGrid, nanovdb::Fp8, nanovdb::HostBuffer>(*pruned);
		const uint8_t* data = (const uint8_t*)hostHandle.data();
		outChannel.buffers.emplace_back(data, data + hostHandle.bufferSize());
	}
	outChannel.kind = VDBChannelKind::Vector3;
	outChannel.quantizeMode = mode;
	return true;
}

bool
convertGridToHost(const openvdb::GridBase::ConstPtr& grid, bool isPositionGrid, QuantizeMode mode,
					HostGridChannel& outChannel, std::vector<nanovdb::Coord>* outCoords)
{
	// Int/Bool/Double grids are exempt from quantization regardless of mode.
	// Int/Bool: Fp8/Fp4 are lossy per-leaf-node compression tuned for smooth
	// continuous fields (density, velocity, temperature); label/flag/ID data
	// has no "smooth" structure for it to exploit and would just come back
	// corrupted. Double: NanoVDB's Fp4/Fp8/Fp16 leaf quantization is
	// statically asserted to require the source grid's value type to already
	// be float (CreateNanoGrid.h) - it doesn't accept double directly, and
	// double-valued grids are rare enough in practice (sim caches are almost
	// always float) that narrowing through an extra synthetic float copy
	// isn't worth the complexity right now.
	if (grid->isType<openvdb::FloatGrid>())
		return (mode == QuantizeMode::Fp4)
			? convertTypedToHost<openvdb::FloatGrid, nanovdb::Fp4>(grid, isPositionGrid, outChannel, VDBChannelKind::Scalar, outCoords, mode)
			: (mode == QuantizeMode::Fp8)
				? convertTypedToHost<openvdb::FloatGrid, nanovdb::Fp8>(grid, isPositionGrid, outChannel, VDBChannelKind::Scalar, outCoords, mode)
				: convertTypedToHost<openvdb::FloatGrid, float>(grid, isPositionGrid, outChannel, VDBChannelKind::Scalar, outCoords, QuantizeMode::Full);
	if (grid->isType<openvdb::DoubleGrid>())
		return convertTypedToHost<openvdb::DoubleGrid, float>(grid, isPositionGrid, outChannel, VDBChannelKind::Scalar, outCoords, QuantizeMode::Full);
	if (grid->isType<openvdb::Int32Grid>())
		return convertTypedToHost<openvdb::Int32Grid, float>(grid, isPositionGrid, outChannel, VDBChannelKind::Scalar, outCoords, QuantizeMode::Full);
	if (grid->isType<openvdb::Int64Grid>())
		return convertTypedToHost<openvdb::Int64Grid, float>(grid, isPositionGrid, outChannel, VDBChannelKind::Scalar, outCoords, QuantizeMode::Full);
	if (grid->isType<openvdb::BoolGrid>())
		return convertTypedToHost<openvdb::BoolGrid, float>(grid, isPositionGrid, outChannel, VDBChannelKind::Scalar, outCoords, QuantizeMode::Full);
	if (grid->isType<openvdb::Vec3fGrid>())
		return (mode != QuantizeMode::Full)
			? convertVec3ToHostQuantized<openvdb::Vec3fGrid>(grid, isPositionGrid, outChannel, outCoords, mode)
			: convertTypedToHost<openvdb::Vec3fGrid, nanovdb::Vec3f>(grid, isPositionGrid, outChannel, VDBChannelKind::Vector3, outCoords, QuantizeMode::Full);
	if (grid->isType<openvdb::Vec3dGrid>())
		return (mode != QuantizeMode::Full)
			? convertVec3ToHostQuantized<openvdb::Vec3dGrid>(grid, isPositionGrid, outChannel, outCoords, mode)
			: convertTypedToHost<openvdb::Vec3dGrid, nanovdb::Vec3f>(grid, isPositionGrid, outChannel, VDBChannelKind::Vector3, outCoords, QuantizeMode::Full);
	return false;
}

// Cheap classification (no conversion) used only to decide Scalar vs
// Vector3 for menu-building and for "Combine Vectors" grouping.
bool
classifyGridKind(const openvdb::GridBase::ConstPtr& grid, VDBChannelKind& kind)
{
	if (grid->isType<openvdb::FloatGrid>() || grid->isType<openvdb::DoubleGrid>() ||
		grid->isType<openvdb::Int32Grid>() || grid->isType<openvdb::Int64Grid>() ||
		grid->isType<openvdb::BoolGrid>())
	{
		kind = VDBChannelKind::Scalar;
		return true;
	}
	if (grid->isType<openvdb::Vec3fGrid>() || grid->isType<openvdb::Vec3dGrid>())
	{
		kind = VDBChannelKind::Vector3;
		return true;
	}
	return false;
}

// Opens just the grid headers/metadata (no NanoVDB conversion, no voxel
// data materialized under delayed loading) - cheap enough to call from
// buildDynamicMenu() on every parameter-dialog interaction.
std::vector<VDBGridChannel>
scanGridsForMenu(const std::string& path)
{
	std::vector<VDBGridChannel> result;
	ensureOpenVDBInitialized();

	try
	{
		openvdb::io::File file(path);
		file.open();
		openvdb::GridPtrVecPtr grids = file.getGrids();
		file.close();

		if (!grids)
			return result;

		result.reserve(grids->size());
		for (size_t i = 0; i < grids->size(); i++)
		{
			VDBChannelKind kind;
			if (!classifyGridKind((*grids)[i], kind))
				continue;

			VDBGridChannel channel;
			channel.name = (*grids)[i]->getName();
			if (channel.name.empty())
				channel.name = "grid" + std::to_string(i);
			channel.kind = kind;
			result.push_back(std::move(channel));
		}
	}
	catch (const std::exception&)
	{
		// Leave whatever was found; execute() surfaces a proper error if the file is bad.
	}
	return result;
}

uint32_t
numComponentsForKind(VDBChannelKind kind)
{
	switch (kind)
	{
		case VDBChannelKind::Scalar: return 1;
		case VDBChannelKind::Vector2: return 2;
		case VDBChannelKind::Vector3: return 3;
	}
	return 1;
}

std::string
toLowerAscii(const std::string& s)
{
	std::string out = s;
	for (char& c : out)
	{
		if (c >= 'A' && c <= 'Z')
			c = (char)(c - 'A' + 'a');
	}
	return out;
}

// --- Grid Mask matching (which grids actually get loaded) -----------------
//
// Classic iterative '*'/'?' glob matcher, case-insensitive. '*' matches any
// run of characters (including none), '?' matches exactly one character.
bool
globMatch(const std::string& pattern, const std::string& text)
{
	std::string pat = toLowerAscii(pattern);
	std::string txt = toLowerAscii(text);

	size_t p = 0, t = 0, starIdx = std::string::npos, matchIdx = 0;
	while (t < txt.size())
	{
		if (p < pat.size() && (pat[p] == '?' || pat[p] == txt[t]))
		{
			p++;
			t++;
		}
		else if (p < pat.size() && pat[p] == '*')
		{
			starIdx = p++;
			matchIdx = t;
		}
		else if (starIdx != std::string::npos)
		{
			p = starIdx + 1;
			t = ++matchIdx;
		}
		else
		{
			return false;
		}
	}
	while (p < pat.size() && pat[p] == '*')
		p++;
	return p == pat.size();
}

// Splits a Grid Mask parameter value on commas/whitespace/semicolons into
// individual name/glob-pattern tokens.
std::vector<std::string>
splitGridMask(const std::string& mask)
{
	std::vector<std::string> result;
	std::string current;
	for (char c : mask)
	{
		if (c == ',' || c == ' ' || c == '\t' || c == ';')
		{
			if (!current.empty())
			{
				result.push_back(current);
				current.clear();
			}
		}
		else
		{
			current += c;
		}
	}
	if (!current.empty())
		result.push_back(current);
	return result;
}

// An empty mask (no patterns at all) means "no filter, load everything" -
// the default, backwards-compatible behavior.
bool
matchesGridMask(const std::string& gridName, const std::vector<std::string>& patterns)
{
	if (patterns.empty())
		return true;
	for (const std::string& pat : patterns)
	{
		if (globMatch(pat, gridName))
			return true;
	}
	return false;
}

// OutputPlanItem is declared in SampleVDBPOP.h (SampleVDBPOP caches the
// result of buildOutputPlan() as a member - see myCachedPlan there).

// Groups scalar source channels named "<prefix>_x"/"_y"/"_z" (case
// insensitive) into combined Vector2/Vector3 output attributes named
// "<prefix>", when combineVectors is true. A prefix needs at least two of
// the three axes present to combine; a lone "<prefix>_x" with no siblings
// is left as its own scalar attribute. Everything not consumed by a
// combination passes through unchanged, in original order.
std::vector<OutputPlanItem>
buildOutputPlan(const std::vector<VDBGridChannel>& sources, bool combineVectors)
{
	std::vector<OutputPlanItem> result;
	std::vector<bool> consumed(sources.size(), false);

	if (combineVectors)
	{
		struct AxisGroup { int32_t x = -1, y = -1, z = -1; };
		std::map<std::string, AxisGroup> groups;
		std::vector<std::string> order; // first-seen order, for stable menu/attribute ordering

		for (size_t i = 0; i < sources.size(); i++)
		{
			if (sources[i].kind != VDBChannelKind::Scalar)
				continue;

			const std::string& name = sources[i].name;
			if (name.size() < 3)
				continue;

			std::string lower = toLowerAscii(name);
			char axis = 0;
			if (lower.compare(lower.size() - 2, 2, "_x") == 0)
				axis = 'x';
			else if (lower.compare(lower.size() - 2, 2, "_y") == 0)
				axis = 'y';
			else if (lower.compare(lower.size() - 2, 2, "_z") == 0)
				axis = 'z';
			else
				continue;

			std::string prefix = name.substr(0, name.size() - 2);
			if (groups.find(prefix) == groups.end())
				order.push_back(prefix);

			AxisGroup& g = groups[prefix];
			if (axis == 'x')
				g.x = (int32_t)i;
			else if (axis == 'y')
				g.y = (int32_t)i;
			else
				g.z = (int32_t)i;
		}

		for (const std::string& prefix : order)
		{
			const AxisGroup& g = groups[prefix];
			std::vector<int32_t> idx;
			if (g.x >= 0) idx.push_back(g.x);
			if (g.y >= 0) idx.push_back(g.y);
			if (g.z >= 0) idx.push_back(g.z);
			if (idx.size() < 2)
				continue;

			OutputPlanItem item;
			item.name = prefix;
			item.kind = (idx.size() == 2) ? VDBChannelKind::Vector2 : VDBChannelKind::Vector3;
			item.combined = true;
			item.sourceIndices = idx;
			result.push_back(std::move(item));

			for (int32_t k : idx)
				consumed[k] = true;
		}
	}

	for (size_t i = 0; i < sources.size(); i++)
	{
		if (consumed[i])
			continue;

		OutputPlanItem item;
		item.name = sources[i].name;
		item.kind = sources[i].kind;
		item.combined = false;
		item.sourceIndices = { (int32_t)i };
		result.push_back(std::move(item));
	}

	return result;
}

// Identifies "what buildOutputPlan() would be called with" without actually
// running it - lets SampleVDBPOP::execute() skip rebuilding the plan on
// every cook when the grid list (name + kind, in order) and Combine Vectors
// setting are identical to last time, which is true for essentially every
// cook of a sequence once the first frame has been seen.
std::string
computePlanSignature(const std::vector<VDBGridChannel>& grids, bool combineVectors)
{
	std::string sig;
	sig.reserve(grids.size() * 12 + 1);
	for (const auto& g : grids)
	{
		sig += g.name;
		sig += '\x01'; // separator unlikely to appear in a grid name
		sig += (g.kind == VDBChannelKind::Scalar) ? 'S' : (g.kind == VDBChannelKind::Vector2 ? '2' : '3');
		sig += '\x01';
	}
	sig += combineVectors ? 'C' : 'c';
	return sig;
}

// --- Sequence detection -----------------------------------------------
//
// Splits "prefix" + digit-run + "suffix" out of a filename, using the LAST
// run of digits (matches Houdini/most DCCs' $F4-style output, e.g.
// "sim.0042.vdb"). Returns false if the filename has no digit run at all -
// nothing to sequence.
bool
splitSequenceName(const std::string& filename, std::string& prefix, std::string& suffix)
{
	size_t end = filename.size();
	while (end > 0 && !std::isdigit((unsigned char)filename[end - 1]))
		end--;
	if (end == 0)
		return false;

	size_t start = end;
	while (start > 0 && std::isdigit((unsigned char)filename[start - 1]))
		start--;

	prefix = filename.substr(0, start);
	suffix = filename.substr(end);
	return true;
}

// Scans `path`'s directory for files sharing the same prefix/suffix as
// `path` around a digit run (any width), parses each digit run as a frame
// number, and returns them sorted. A single-entry (or empty) result means
// "not a sequence."
std::vector<std::pair<int32_t, std::string>>
detectSequence(const std::string& path)
{
	std::vector<std::pair<int32_t, std::string>> result;

	fs::path p(path);
	std::string filename = p.filename().string();
	std::string prefix, suffix;
	if (!splitSequenceName(filename, prefix, suffix))
		return result;

	fs::path dir = p.has_parent_path() ? p.parent_path() : fs::path(".");

	std::error_code ec;
	fs::directory_iterator dirIter(dir, ec);
	if (ec)
		return result;

	for (const auto& entry : dirIter)
	{
		std::error_code fileEc;
		if (!entry.is_regular_file(fileEc) || fileEc)
			continue;

		std::string name = entry.path().filename().string();
		if (name.size() <= prefix.size() + suffix.size())
			continue;
		if (name.compare(0, prefix.size(), prefix) != 0)
			continue;
		if (name.compare(name.size() - suffix.size(), suffix.size(), suffix) != 0)
			continue;

		std::string digits = name.substr(prefix.size(), name.size() - prefix.size() - suffix.size());
		if (digits.empty() || !std::all_of(digits.begin(), digits.end(),
											[](unsigned char c) { return std::isdigit(c) != 0; }))
			continue;

		try
		{
			int32_t frameNumber = std::stoi(digits);
			result.emplace_back(frameNumber, entry.path().string());
		}
		catch (const std::exception&)
		{
			// Digit run too long for an int32_t (absurd frame number) - skip it.
		}
	}

	std::sort(result.begin(), result.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
	return result;
}

// --- Host-side frame loading (CPU only - safe on the loader thread) -------
//
// Mirrors what the plugin used to do synchronously and only-ever-once in
// its previous single-file-only form, now stopping at a HostFrame instead
// of going all the way to the device, so it can run on the background
// loader thread as well as synchronously (cold-start / big-scrub fallback).
HostFrame
loadHostFrame(const std::string& path, const std::string& positionGridName, const std::string& gridMask, QuantizeMode quantizeMode)
{
	HostFrame result;
	std::vector<std::string> maskPatterns = splitGridMask(gridMask);

	ensureOpenVDBInitialized();

	openvdb::GridPtrVecPtr grids;
	try
	{
		openvdb::io::File file(path);
		file.open();
		grids = file.getGrids();
		file.close();
	}
	catch (const std::exception& e)
	{
		result.error = std::string("Failed to open VDB file: ") + e.what();
		return result;
	}

	if (!grids || grids->empty())
	{
		result.error = "VDB file contains no grids.";
		return result;
	}

	// Decide which grid defines point positions/topology.
	size_t posIdx = 0;
	bool foundRequested = positionGridName.empty();
	if (!positionGridName.empty())
	{
		for (size_t i = 0; i < grids->size(); i++)
		{
			if ((*grids)[i]->getName() == positionGridName)
			{
				posIdx = i;
				foundRequested = true;
				break;
			}
		}
	}
	if (!foundRequested)
		result.warning = "Position grid '" + positionGridName + "' not found, using '" + (*grids)[0]->getName() + "' instead.";

	std::vector<nanovdb::Coord> coords;
	result.grids.reserve(grids->size());

	for (size_t i = 0; i < grids->size(); i++)
	{
		openvdb::GridBase::ConstPtr grid = (*grids)[i];
		bool isPositionGrid = (i == posIdx);

		std::string gridName = grid->getName();
		if (gridName.empty())
			gridName = "grid" + std::to_string(i);

		// Grid Mask filtering: skip entirely (no conversion, no memory)
		// anything that doesn't match and isn't the position grid, which is
		// always needed for topology regardless of the mask.
		if (!isPositionGrid && !matchesGridMask(gridName, maskPatterns))
			continue;

		HostGridChannel channel;
		channel.name = gridName;

		bool converted = convertGridToHost(grid, isPositionGrid, quantizeMode, channel, isPositionGrid ? &coords : nullptr);
		if (!converted)
		{
			if (!result.warning.empty())
				result.warning += " ";
			result.warning += "Skipped grid '" + channel.name + "': unsupported type '" + grid->valueType() + "'.";
			continue;
		}

		if (isPositionGrid)
		{
			result.positionGridIndex = (int32_t)result.grids.size();

			// Reconstruct the grid's affine world transform as an origin plus
			// three basis vectors, so the GPU kernel can compute world-space
			// point positions without depending on NanoVDB's internal Map
			// representation. Assumes a linear (non-frustum) VDB transform.
			const openvdb::math::Transform& xform = grid->transform();
			openvdb::Vec3d o = xform.indexToWorld(openvdb::Vec3d(0, 0, 0));
			openvdb::Vec3d ex = xform.indexToWorld(openvdb::Vec3d(1, 0, 0)) - o;
			openvdb::Vec3d ey = xform.indexToWorld(openvdb::Vec3d(0, 1, 0)) - o;
			openvdb::Vec3d ez = xform.indexToWorld(openvdb::Vec3d(0, 0, 1)) - o;
			result.origin = make_float3((float)o.x(), (float)o.y(), (float)o.z());
			result.axisX = make_float3((float)ex.x(), (float)ex.y(), (float)ex.z());
			result.axisY = make_float3((float)ey.x(), (float)ey.y(), (float)ey.z());
			result.axisZ = make_float3((float)ez.x(), (float)ez.y(), (float)ez.z());

			openvdb::Coord dim = grid->evalActiveVoxelDim();
			result.gridDimX = dim.x();
			result.gridDimY = dim.y();
			result.gridDimZ = dim.z();

			openvdb::Vec3d vs = grid->voxelSize();
			result.voxelSize = make_float3((float)vs.x(), (float)vs.y(), (float)vs.z());
		}

		result.grids.push_back(std::move(channel));
	}

	if (result.positionGridIndex < 0)
	{
		result.error = "No supported position grid found (checked type: " + (*grids)[posIdx]->valueType() + ").";
		return result;
	}

	result.coords = std::move(coords);
	result.ok = true;
	return result;
}

} // namespace

extern "C"
{
DLLEXPORT
void
FillPOPPluginInfo(POP_PluginInfo* info)
{
	if (!info->setAPIVersion(POPCPlusPlusAPIVersion))
		return;

	info->customOPInfo.opType->setString("Samplevdb");
	info->customOPInfo.opLabel->setString("Sample VDB");
	info->customOPInfo.opIcon->setString("SVD");

	info->customOPInfo.authorName->setString("Author Name");
	info->customOPInfo.authorEmail->setString("email@email.com");

	// Pure generator: reads a .vdb file (or sequence), no upstream POP needed.
	info->customOPInfo.minInputs = 0;
	info->customOPInfo.maxInputs = 0;
}

DLLEXPORT
POP_CPlusPlusBase*
CreatePOPInstance(const OP_NodeInfo* info, POP_Context* context)
{
	return new SampleVDBPOP(info, context);
}

DLLEXPORT
void
DestroyPOPInstance(POP_CPlusPlusBase* instance, POP_Context* context)
{
	delete (SampleVDBPOP*)instance;
}

};


SampleVDBPOP::SampleVDBPOP(const OP_NodeInfo* info, POP_Context* context) :
	myNodeInfo(info), myContext(context), myStream(0)
{
	ensureOpenVDBInitialized();
	cudaStreamCreate(&myStream);
}

SampleVDBPOP::~SampleVDBPOP()
{
	// Must happen before anything else: guarantees no loader thread is
	// mid-access on myDeviceCache/myHostRelay while we tear down.
	stopLoaderThreads();

	// myDeviceCache/myHostRelay clear themselves via their destructors -
	// every DeviceFrame/HostFrame member is a vector or a unique_ptr with a
	// custom deleter, so device memory/handles are freed automatically.

	if (myStream)
		cudaStreamDestroy(myStream);
}

// Also doubles as the "Clear Cache" pulse's handler - wiping both caches is
// exactly what that button should do too. Safe to call while loader threads
// are still running (e.g. from the pulse, unlike the reload path which
// stops them first): they only ever write into myHostRelay, and a thread
// that's mid-load when this clears myHostRelay from under it will just
// harmlessly re-insert its result afterwards.
void
SampleVDBPOP::resetForNewSource()
{
	std::lock_guard<std::mutex> lock(myCacheMutex);
	myDeviceCache.clear();
	myHostRelay.clear();
	myFailedAttempts.clear();
	myCacheTick = 0;
	myMaxPointsInSequence = 0;
}

void
SampleVDBPOP::getGeneralInfo(POP_GeneralInfo* ginfo, const OP_Inputs* inputs, void* reserved1)
{
	// Force a cook every frame only when we have no other way of knowing the
	// timeline has advanced: Sequential playback reads the frame straight
	// off OP_TimeInfo, which isn't a parameter TD can track a dependency on.
	// Specify Index (the user's own expression/keyframes) and Play=off
	// (frozen) already get cooked when they need to be, so don't force it.
	const char* playModeC = inputs->getParString("Playmode");
	bool specifyIndex = playModeC && std::string(playModeC) == "Specifyindex";
	bool play = inputs->getParInt("Play") != 0;
	ginfo->cookEveryFrame = myIsSequence && !specifyIndex && play;
}

void
SampleVDBPOP::setupParameters(OP_ParameterManager* manager, void* reserved)
{
	{
		OP_StringParameter sp("File");
		sp.label = "VDB File";
		sp.page = "Sample VDB";
		manager->appendFile(sp);
	}
	{
		OP_NumericParameter np("Sequence");
		np.label = "Sequence";
		np.page = "Sample VDB";
		np.defaultValues[0] = 1.0;
		manager->appendToggle(np);
	}
	{
		OP_StringParameter sp("Positiongrid");
		sp.label = "Position Grid";
		sp.page = "Sample VDB";
		manager->appendDynamicStringMenu(sp);
	}
	{
		// Comma/space-separated grid names to load, '*'/'?' wildcards
		// allowed (e.g. "density, velocity_*"). Empty = load every grid in
		// the file (default). Grids that don't match are never converted or
		// cached at all - a file with attributes you don't actually sample
		// downstream can otherwise multiply RAM/VRAM use for no benefit.
		OP_StringParameter sp("Gridmask");
		sp.label = "Grid Mask";
		sp.page = "Sample VDB";
		manager->appendString(sp);
	}
	{
		// Float-valued grids convert to NanoVDB's native Fp8/Fp4 quantized
		// build types (~4x/~8x smaller than fp32 per voxel value); native
		// vector grids split into 3 independent quantized scalar grids,
		// since NanoVDB has no quantized vector build type. Int/Bool/Double
		// grids are always left at full precision regardless of this setting
		// - see convertGridToHost(). Lossy: trades some per-voxel precision
		// (per-leaf-node adaptive, not a naive global min/max) for VRAM.
		const char* names[] = { "Full", "Fp8", "Fp4" };
		const char* labels[] = { "Full Precision", "8-bit (Fp8)", "4-bit (Fp4)" };
		OP_StringParameter sp("Quantize");
		sp.label = "Grid Precision";
		sp.page = "Sample VDB";
		sp.defaultValue = "Full";
		manager->appendMenu(sp, 3, names, labels);
	}
	{
		OP_NumericParameter np("Reload");
		np.label = "Reload";
		np.page = "Sample VDB";
		manager->appendPulse(np);
	}
	{
		const char* names[] = { "Sequential", "Specifyindex" };
		const char* labels[] = { "Sequential", "Specify Index" };
		OP_StringParameter sp("Playmode");
		sp.label = "Play Mode";
		sp.page = "Sample VDB";
		sp.defaultValue = "Sequential";
		manager->appendMenu(sp, 2, names, labels);
	}
	{
		OP_NumericParameter np("Play");
		np.label = "Play";
		np.page = "Sample VDB";
		np.defaultValues[0] = 1.0;
		manager->appendToggle(np);
	}
	{
		OP_NumericParameter np("Index");
		np.label = "Index";
		np.page = "Sample VDB";
		manager->appendFloat(np);
	}
	{
		const char* names[] = { "Hold", "Loop" };
		const char* labels[] = { "Hold", "Loop" };
		OP_StringParameter sp("Extend");
		sp.label = "Extend";
		sp.page = "Sample VDB";
		sp.defaultValue = "Hold";
		manager->appendMenu(sp, 2, names, labels);
	}
	{
		OP_NumericParameter np("Cache");
		np.label = "Cache";
		np.page = "Sample VDB";
		np.defaultValues[0] = 1.0;
		manager->appendToggle(np);
	}
	{
		OP_NumericParameter np("Clearcache");
		np.label = "Clear Cache";
		np.page = "Sample VDB";
		manager->appendPulse(np);
	}
	{
		// Ceiling on how much VRAM the frame cache may use, taken as-is -
		// no automatic clamping against free/total VRAM. Set it below your
		// actual available VRAM; nothing here second-guesses this value.
		OP_NumericParameter np("Maxcachemb");
		np.label = "Max Cache Size (MB)";
		np.page = "Sample VDB";
		np.defaultValues[0] = 4096.0;
		manager->appendInt(np);
	}
	{
		OP_NumericParameter np("Loaderthreads");
		np.label = "Loader Threads";
		np.page = "Sample VDB";
		np.defaultValues[0] = 2.0;
		manager->appendInt(np);
	}
	{
		OP_NumericParameter np("Combinevectors");
		np.label = "Combine Vectors";
		np.page = "Sample VDB";
		np.defaultValues[0] = 1.0;
		manager->appendToggle(np);
	}
	{
		OP_StringParameter sp("Colorgrid");
		sp.label = "Visualise Grid as Color";
		sp.page = "Sample VDB";
		sp.defaultValue = "velocity";
		manager->appendDynamicStringMenu(sp);
	}
	{
		OP_StringParameter sp("Alphagrid");
		sp.label = "Visualise Grid as Alpha";
		sp.page = "Sample VDB";
		manager->appendDynamicStringMenu(sp);
	}
}

void
SampleVDBPOP::pulsePressed(const char* name, void* reserved)
{
	if (!name)
		return;

	if (std::string(name) == "Reload")
		myForceReload = true;
	else if (std::string(name) == "Clearcache")
		resetForNewSource();
}

void
SampleVDBPOP::buildDynamicMenu(const OP_Inputs* inputs, OP_BuildDynamicMenuInfo* info, void* reserved)
{
	if (!info || !info->name)
		return;

	// Whichever single file the File parameter currently resolves to is a
	// valid representative of the sequence (all frames are assumed to
	// share grid naming/topology, per the position-grid docs above), so
	// none of these menus need to know about sequence detection at all.
	const char* path = inputs->getParFilePath("File");
	if (!path || !path[0])
		return;

	std::string menuName = info->name;

	// Position Grid picks which grid's own active voxels define point
	// topology/positions, so it must list the raw physical grids in the
	// file - never "Combine Vectors" results, which don't correspond to any
	// single grid's voxel set.
	if (menuName == "Positiongrid")
	{
		ensureOpenVDBInitialized();
		try
		{
			openvdb::io::File file(path);
			file.open(/*delayLoad=*/true);
			for (auto nameIter = file.beginName(); nameIter != file.endName(); ++nameIter)
			{
				std::string gridName = nameIter.gridName();
				info->addMenuEntry(gridName.c_str(), gridName.c_str());
			}
			file.close();
		}
		catch (const std::exception&)
		{
			// Leave the menu empty; execute() surfaces a proper error if the file is bad.
		}
		return;
	}

	// Color/Alpha pick from the final *output* attribute list, i.e. after
	// Grid Mask filtering and Combine Vectors have both been applied - so
	// these menus never offer something that won't actually be loaded.
	if (menuName == "Colorgrid" || menuName == "Alphagrid")
	{
		bool combineVectors = inputs->getParInt("Combinevectors") != 0;
		const char* gridMaskC = inputs->getParString("Gridmask");
		std::vector<std::string> maskPatterns = splitGridMask(gridMaskC ? gridMaskC : "");
		const char* posGridC = inputs->getParString("Positiongrid");
		std::string posGridName = posGridC ? posGridC : "";

		std::vector<VDBGridChannel> sources = scanGridsForMenu(path);

		// Mirror loadHostFrame()'s selection: the position grid is always
		// loaded regardless of the mask (falling back to the first grid if
		// the named one isn't found), everything else must match the mask.
		bool posGridExists = false;
		if (!posGridName.empty())
		{
			for (const auto& s : sources)
			{
				if (s.name == posGridName)
				{
					posGridExists = true;
					break;
				}
			}
		}

		std::vector<VDBGridChannel> filtered;
		filtered.reserve(sources.size());
		for (size_t i = 0; i < sources.size(); i++)
		{
			bool isPositionGrid = posGridExists ? (sources[i].name == posGridName) : (i == 0);
			if (isPositionGrid || matchesGridMask(sources[i].name, maskPatterns))
				filtered.push_back(std::move(sources[i]));
		}

		std::vector<OutputPlanItem> plan = buildOutputPlan(filtered, combineVectors);

		bool scalarOnly = (menuName == "Alphagrid");
		for (const OutputPlanItem& item : plan)
		{
			if (scalarOnly && item.kind != VDBChannelKind::Scalar)
				continue;
			info->addMenuEntry(item.name.c_str(), item.name.c_str());
		}
		return;
	}
}

bool
SampleVDBPOP::reloadIfNeeded(const OP_Inputs* inputs)
{
	const char* pathC = inputs->getParFilePath("File");
	std::string path = pathC ? pathC : "";

	const char* posGridC = inputs->getParString("Positiongrid");
	std::string posGrid = posGridC ? posGridC : "";

	const char* gridMaskC = inputs->getParString("Gridmask");
	std::string gridMask = gridMaskC ? gridMaskC : "";

	const char* quantizeC = inputs->getParString("Quantize");
	std::string quantizeStr = quantizeC ? quantizeC : "Full";
	QuantizeMode quantizeMode = (quantizeStr == "Fp8") ? QuantizeMode::Fp8
		: (quantizeStr == "Fp4") ? QuantizeMode::Fp4 : QuantizeMode::Full;

	bool sequenceToggle = inputs->getParInt("Sequence") != 0;

	if (path.empty())
	{
		stopLoaderThreads();
		resetForNewSource();
		mySequenceFrames.clear();
		myIsSequence = false;
		myLoadedFilePath.clear();
		myForceReload = false;
		myErrorMsg = "No VDB file specified.";
		return false;
	}

	int64_t fileTime = 0;
	std::error_code ec;
	auto ftime = fs::last_write_time(path, ec);
	if (!ec)
		fileTime = ftime.time_since_epoch().count();

	bool needsReload = myForceReload
		|| path != myLoadedFilePath
		|| fileTime != myLoadedFileTime
		|| posGrid != myLoadedPositionGridName
		|| gridMask != myLoadedGridMask
		|| quantizeMode != myLoadedQuantizeMode
		|| sequenceToggle != myLoadedSequenceToggle;

	myForceReload = false;

	if (!needsReload)
		return true;

	// Stop the loader threads before touching the sequence file list/
	// position grid name they were given a private copy of at start time,
	// and clear both caches - they belong to whatever was loaded before.
	stopLoaderThreads();
	resetForNewSource();

	std::vector<std::pair<int32_t, std::string>> detected =
		sequenceToggle ? detectSequence(path) : std::vector<std::pair<int32_t, std::string>>{};

	myIsSequence = detected.size() >= 2;
	if (myIsSequence)
	{
		mySequenceFrames = std::move(detected);
		mySequenceFirstFrame = mySequenceFrames.front().first;
		mySequenceLastFrame = mySequenceFrames.back().first;
	}
	else
	{
		// Single-file mode: a "sequence" of exactly one frame, numbered 0,
		// so the frame-resolution/caching code is unconditional - "not a
		// sequence" is just "sequence of length 1."
		mySequenceFrames = { { 0, path } };
		mySequenceFirstFrame = 0;
		mySequenceLastFrame = 0;
	}

	myLoadedFilePath = path;
	myLoadedFileTime = fileTime;
	myLoadedPositionGridName = posGrid;
	myLoadedGridMask = gridMask;
	myLoadedQuantizeMode = quantizeMode;
	myLoadedSequenceToggle = sequenceToggle;

	// Taken directly from Max Cache Size, no clamping against free/total
	// VRAM - see setupParameters(). Fixed for the lifetime of this load
	// rather than re-read every cook, same as everything else set above.
	myCacheByteBudget = (uint64_t)std::max(1, inputs->getParInt("Maxcachemb")) * 1024ull * 1024ull;

	// Thread start/stop for the current Cache/fully-cached state happens
	// every cook instead (see updateLoaderThreadsForCurrentState(), called
	// from execute()), so it reacts to the Cache toggle changing even
	// without a reload.

	return true;
}

int32_t
SampleVDBPOP::resolveRequestedFrame(const OP_Inputs* inputs) const
{
	const char* playModeC = inputs->getParString("Playmode");
	bool specifyIndex = playModeC && std::string(playModeC) == "Specifyindex";

	int32_t requested;
	if (specifyIndex)
	{
		requested = (int32_t)std::floor(inputs->getParDouble("Index"));
	}
	else
	{
		bool play = inputs->getParInt("Play") != 0;
		if (play)
		{
			const OP_TimeInfo* ti = inputs->getTimeInfo();
			requested = (int32_t)std::floor(ti->frame);
		}
		else
		{
			// Frozen: hold whatever was resolved last, rather than tracking
			// an explicit play/pause transition.
			requested = myLastResolvedFrame;
		}
	}

	if (!myIsSequence)
		return 0;

	int32_t range = mySequenceLastFrame - mySequenceFirstFrame + 1;
	if (requested >= mySequenceFirstFrame && requested <= mySequenceLastFrame)
		return requested;

	const char* extendC = inputs->getParString("Extend");
	bool loopExtend = extendC && std::string(extendC) == "Loop";
	if (loopExtend && range > 0)
	{
		int32_t rel = (requested - mySequenceFirstFrame) % range;
		if (rel < 0)
			rel += range;
		return mySequenceFirstFrame + rel;
	}

	return std::clamp(requested, mySequenceFirstFrame, mySequenceLastFrame);
}

bool
SampleVDBPOP::uploadDeviceFrame(HostFrame&& hostFrame, DeviceFrame& outFrame)
{
	int deviceIndex = myContext->getCUDADeviceIndex(nullptr);

	outFrame.grids.clear();
	outFrame.grids.reserve(hostFrame.grids.size());
	uint64_t totalBytes = 0;
	for (auto& hg : hostFrame.grids)
	{
		VDBGridChannel channel;
		channel.name = std::move(hg.name);
		channel.kind = hg.kind;
		channel.quantizeMode = hg.quantizeMode;
		channel.deviceHandles.reserve(hg.buffers.size());
		for (auto& buf : hg.buffers)
		{
			channel.deviceHandles.emplace_back(createDeviceGridHandle(buf.data(), buf.size(), deviceIndex, myStream));
			totalBytes += buf.size();
		}
		outFrame.grids.push_back(std::move(channel));
	}

	outFrame.positionGridIndex = hostFrame.positionGridIndex;
	outFrame.origin = hostFrame.origin;
	outFrame.axisX = hostFrame.axisX;
	outFrame.axisY = hostFrame.axisY;
	outFrame.axisZ = hostFrame.axisZ;
	outFrame.gridDimX = hostFrame.gridDimX;
	outFrame.gridDimY = hostFrame.gridDimY;
	outFrame.gridDimZ = hostFrame.gridDimZ;
	outFrame.voxelSize = hostFrame.voxelSize;

	outFrame.numPoints = (uint32_t)hostFrame.coords.size();
	myMaxPointsInSequence = std::max(myMaxPointsInSequence, outFrame.numPoints);
	if (outFrame.numPoints > 0)
	{
		size_t bytes = outFrame.numPoints * sizeof(nanovdb::Coord);
		nanovdb::Coord* raw = nullptr;
		cudaMalloc(&raw, bytes);
		cudaMemcpyAsync(raw, hostFrame.coords.data(), bytes, cudaMemcpyHostToDevice, myStream);
		outFrame.deviceCoords.reset(raw);
		cudaStreamSynchronize(myStream);
		totalBytes += bytes;
	}
	else
	{
		outFrame.deviceCoords.reset();
	}

	outFrame.byteSize = totalBytes;

	return true;
}

std::string
SampleVDBPOP::findSequenceFramePath(int32_t frameNumber) const
{
	for (auto& p : mySequenceFrames)
	{
		if (p.first == frameNumber)
			return p.second;
	}
	return std::string();
}

DeviceFrame*
SampleVDBPOP::getOrLoadDeviceFrame(int32_t frameNumber)
{
	// Always prefer an already-cached frame, regardless of the Cache toggle:
	// "Cache off" means "stop growing/prefetching the cache," not "stop
	// using what's already in it."
	{
		std::lock_guard<std::mutex> lock(myCacheMutex);
		auto it = myDeviceCache.find(frameNumber);
		if (it != myDeviceCache.end())
		{
			it->second.lastTouchedTick = ++myCacheTick;
			return &it->second;
		}
	}

	if (!myCacheEnabled)
	{
		// Not cached, and we're not allowed to add to the cache - load it
		// fresh into the single scratch slot instead, without ever
		// touching myDeviceCache/myHostRelay.
		std::string path = findSequenceFramePath(frameNumber);
		if (path.empty())
			return nullptr;

		auto loadStart = std::chrono::steady_clock::now();
		HostFrame hostFrame = loadHostFrame(path, myLoadedPositionGridName, myLoadedGridMask, myLoadedQuantizeMode);
		if (!hostFrame.ok)
		{
			// One immediate retry: very transient issues (e.g. a brief
			// external file lock) can clear within milliseconds, and it
			// costs little to give a frame a second chance before the user
			// sees it come up blank.
			hostFrame = loadHostFrame(path, myLoadedPositionGridName, myLoadedGridMask, myLoadedQuantizeMode);
		}

		if (!hostFrame.warning.empty())
			myWarningMsg = hostFrame.warning;
		if (!hostFrame.ok)
		{
			if (!hostFrame.error.empty())
				myErrorMsg = hostFrame.error;
			return nullptr;
		}

		uploadDeviceFrame(std::move(hostFrame), myUncachedFrame);
		myLastLoadTimeMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - loadStart).count();
		return &myUncachedFrame;
	}

	// Not device-resident yet (already ruled out above) - this cook is
	// doing real work (relay drain and/or upload, maybe a synchronous load
	// too); time it for the Info CHOP.
	auto loadStart = std::chrono::steady_clock::now();

	// Did a loader thread already prepare a host-side copy for us?
	HostFrame hostFrame;
	bool haveHost = false;
	{
		std::lock_guard<std::mutex> lock(myCacheMutex);
		auto it = myHostRelay.find(frameNumber);
		if (it != myHostRelay.end())
		{
			hostFrame = std::move(it->second);
			myHostRelay.erase(it);
			haveHost = true;
		}
	}

	if (!haveHost)
	{
		// Cold miss (first frame, or a scrub past the prefetch window) -
		// synchronous fallback right here. A hitch, but correct; steady
		// playback never hits this once the loader threads have caught up.
		std::string path = findSequenceFramePath(frameNumber);
		if (path.empty())
			return nullptr;
		hostFrame = loadHostFrame(path, myLoadedPositionGridName, myLoadedGridMask, myLoadedQuantizeMode);
		if (!hostFrame.ok)
		{
			// One immediate retry - see the comment on the equivalent retry
			// in the Cache-disabled branch above.
			hostFrame = loadHostFrame(path, myLoadedPositionGridName, myLoadedGridMask, myLoadedQuantizeMode);
		}
	}
	// haveHost implies hostFrame.ok: the loader pool never relays a failed
	// load (see loaderThreadMain()), so there's nothing to retry here.

	if (!hostFrame.warning.empty())
		myWarningMsg = hostFrame.warning;

	if (!hostFrame.ok)
	{
		if (!hostFrame.error.empty())
			myErrorMsg = hostFrame.error;
		return nullptr;
	}

	DeviceFrame deviceFrame;
	uploadDeviceFrame(std::move(hostFrame), deviceFrame);
	deviceFrame.lastTouchedTick = ++myCacheTick;

	myLastLoadTimeMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - loadStart).count();

	std::lock_guard<std::mutex> lock(myCacheMutex);
	auto inserted = myDeviceCache.insert_or_assign(frameNumber, std::move(deviceFrame));
	evictOverBudgetLocked(frameNumber);
	return &inserted.first->second;
}

void
SampleVDBPOP::evictOverBudgetLocked(int32_t protectedFrame)
{
	uint64_t totalBytes = 0;
	for (auto& kv : myDeviceCache)
		totalBytes += kv.second.byteSize;

	// Always keep at least one frame, even if it alone exceeds the budget -
	// better to slightly overrun than to have nothing to display.
	while (myDeviceCache.size() > 1 && totalBytes > myCacheByteBudget)
	{
		auto oldest = myDeviceCache.end();
		for (auto it = myDeviceCache.begin(); it != myDeviceCache.end(); ++it)
		{
			// The frame this cook is about to display must never be
			// evicted out from under it, regardless of touch-tick bookkeeping.
			if (it->first == protectedFrame)
				continue;
			if (oldest == myDeviceCache.end() || it->second.lastTouchedTick < oldest->second.lastTouchedTick)
				oldest = it;
		}
		if (oldest == myDeviceCache.end())
			break; // everything remaining is protected
		totalBytes -= oldest->second.byteSize;
		myDeviceCache.erase(oldest);
	}
}

void
SampleVDBPOP::updateLoaderThreadsForCurrentState(int32_t threadCount)
{
	if (!myIsSequence || !myCacheEnabled)
	{
		stopLoaderThreads();
		return;
	}

	bool fullyCached;
	{
		std::lock_guard<std::mutex> lock(myCacheMutex);
		fullyCached = myDeviceCache.size() >= mySequenceFrames.size();
	}

	// Once every frame fits, there's nothing left to prefetch - stop the
	// pool so it isn't burning CPU/lock traffic for no benefit. Restarts on
	// its own (see startLoaderThreads()'s early-return-if-already-running)
	// if the cache ever drops back below full, e.g. Max Cache Size shrinks.
	if (fullyCached)
		stopLoaderThreads();
	else
		startLoaderThreads(threadCount);
}

void
SampleVDBPOP::refreshCacheStatusSnapshot()
{
	myLastCachedFlags.assign(mySequenceFrames.size(), false);
	uint64_t bytes = 0;
	size_t cachedCount = 0;

	std::lock_guard<std::mutex> lock(myCacheMutex);
	for (size_t i = 0; i < mySequenceFrames.size(); i++)
	{
		auto it = myDeviceCache.find(mySequenceFrames[i].first);
		if (it != myDeviceCache.end())
		{
			myLastCachedFlags[i] = true;
			bytes += it->second.byteSize;
			cachedCount++;
		}
	}

	myLastCachedCount = cachedCount;
	myLastCacheUsedBytes = bytes;
	myLastFullyCached = myIsSequence && !mySequenceFrames.empty() && cachedCount >= mySequenceFrames.size();
}

void
SampleVDBPOP::startLoaderThreads(int32_t threadCount)
{
	if (!myLoaderThreads.empty())
		return;

	myLoaderShouldExit = false;
	myLoaderTargetFrame = mySequenceFirstFrame;

	threadCount = std::max(1, threadCount);
	myLoaderThreads.reserve(threadCount);
	for (int32_t i = 0; i < threadCount; i++)
		myLoaderThreads.emplace_back(&SampleVDBPOP::loaderThreadMain, this, mySequenceFrames, myLoadedPositionGridName, myLoadedGridMask, myLoadedQuantizeMode);
}

void
SampleVDBPOP::stopLoaderThreads()
{
	if (myLoaderThreads.empty())
		return;

	myLoaderShouldExit = true;
	for (auto& t : myLoaderThreads)
	{
		if (t.joinable())
			t.join();
	}
	myLoaderThreads.clear();
	myInFlightFrames.clear();
}

void
SampleVDBPOP::loaderThreadMain(std::vector<std::pair<int32_t, std::string>> sequenceFrames, std::string positionGridName, std::string gridMask, QuantizeMode quantizeMode)
{
	// How far ahead of the current target to look for prefetch work. Wide
	// enough that a pool of threads all working the same window in parallel
	// can actually get ahead of realtime playback for large volumes, rather
	// than the previous single-thread/depth-3 setup (which could never win
	// that race if one frame took longer to load+convert than one cook).
	constexpr size_t kPrefetchWindow = 24;

	// A frame that fails this many background attempts in a row is skipped
	// by *this loop* (not given up on for good - see myFailedAttempts'
	// comment in the header) so a persistently-broken file can't camp at
	// the front of the scan window and block every frame behind it from
	// ever being prefetched.
	constexpr int32_t kMaxPrefetchAttempts = 3;

	while (!myLoaderShouldExit.load())
	{
		int32_t target = myLoaderTargetFrame.load();

		// Find target's position in the (sorted) sequence list, then walk
		// forward from there looking for a frame that's neither cached,
		// relayed, already claimed by another loader thread, nor
		// persistently failing - this naturally prefetches existing frames
		// even if numbering has gaps, and lets the pool divide the window
		// without duplicating work.
		size_t startIdx = 0;
		for (size_t i = 0; i < sequenceFrames.size(); i++)
		{
			startIdx = i;
			if (sequenceFrames[i].first >= target)
				break;
		}

		int32_t frameToLoad = -1;
		std::string pathToLoad;
		{
			std::lock_guard<std::mutex> lock(myCacheMutex);
			for (size_t k = 0; k < kPrefetchWindow && (startIdx + k) < sequenceFrames.size(); k++)
			{
				const auto& entry = sequenceFrames[startIdx + k];
				if (myDeviceCache.find(entry.first) != myDeviceCache.end())
					continue;
				if (myHostRelay.find(entry.first) != myHostRelay.end())
					continue;
				if (myInFlightFrames.find(entry.first) != myInFlightFrames.end())
					continue;
				auto failIt = myFailedAttempts.find(entry.first);
				if (failIt != myFailedAttempts.end() && failIt->second >= kMaxPrefetchAttempts)
					continue;

				frameToLoad = entry.first;
				pathToLoad = entry.second;
				myInFlightFrames.insert(frameToLoad);
				break;
			}
		}

		if (frameToLoad < 0)
		{
			std::this_thread::sleep_for(std::chrono::milliseconds(5));
			continue;
		}

		HostFrame hf = loadHostFrame(pathToLoad, positionGridName, gridMask, quantizeMode);

		{
			std::lock_guard<std::mutex> lock(myCacheMutex);
			myInFlightFrames.erase(frameToLoad);
			if (!myLoaderShouldExit.load())
			{
				// Never relay a failed load: an entry sitting in myHostRelay
				// means "ready to use" to both the main thread and every
				// other loader thread. A failed HostFrame parked there
				// would get popped, fail immediately (no chance to retry),
				// and never be attempted again - exactly what was causing
				// frames to silently go missing from the cache.
				if (hf.ok)
				{
					myHostRelay[frameToLoad] = std::move(hf);
					myFailedAttempts.erase(frameToLoad);
				}
				else
				{
					myFailedAttempts[frameToLoad]++;
				}
			}
		}
	}
}

void
SampleVDBPOP::outputEmpty(POP_Output* output)
{
	POP_SetBufferInfo sinfo;
	sinfo.stream = myStream;

	POP_BufferInfo posBI;
	posBI.size = 0;
	posBI.usage = POP_BufferUsage::Attribute;
	posBI.location = POP_BufferLocation::CUDA;
	posBI.stream = myStream;
	OP_SmartRef<POP_Buffer> posBuf = myContext->createBuffer(posBI, nullptr);

	POP_BufferInfo colorBI = posBI;
	OP_SmartRef<POP_Buffer> colorBuf = myContext->createBuffer(colorBI, nullptr);

	POP_BufferInfo idxBI;
	idxBI.size = 0;
	idxBI.usage = POP_BufferUsage::IndexBuffer;
	idxBI.location = POP_BufferLocation::CUDA;
	idxBI.stream = myStream;
	OP_SmartRef<POP_Buffer> idxBuf = myContext->createBuffer(idxBI, nullptr);

	POP_BufferInfo pointInfoBI;
	pointInfoBI.size = sizeof(POP_PointInfo);
	pointInfoBI.usage = POP_BufferUsage::PointInfoBuffer;
	pointInfoBI.location = POP_BufferLocation::CPU;
	OP_SmartRef<POP_Buffer> pointInfoBuf = myContext->createBuffer(pointInfoBI, nullptr);
	*(POP_PointInfo*)pointInfoBuf->getData(nullptr) = POP_PointInfo();

	POP_BufferInfo topoInfoBI;
	topoInfoBI.size = sizeof(POP_TopologyInfo);
	topoInfoBI.usage = POP_BufferUsage::TopologyInfoBuffer;
	topoInfoBI.location = POP_BufferLocation::CPU;
	OP_SmartRef<POP_Buffer> topoInfoBuf = myContext->createBuffer(topoInfoBI, nullptr);
	*(POP_TopologyInfo*)topoInfoBuf->getData(nullptr) = POP_TopologyInfo();

	POP_AttributeInfo pInfo;
	pInfo.name = "P";
	pInfo.numComponents = 3;
	pInfo.type = POP_AttributeType::Float;
	pInfo.attribClass = POP_AttributeClass::Point;
	output->setAttribute(&posBuf, pInfo, sinfo, nullptr);

	POP_AttributeInfo colorInfo;
	colorInfo.name = "Color";
	colorInfo.numComponents = 4;
	colorInfo.type = POP_AttributeType::Float;
	colorInfo.qualifier = POP_AttributeQualifier::Color;
	colorInfo.attribClass = POP_AttributeClass::Point;
	output->setAttribute(&colorBuf, colorInfo, sinfo, nullptr);

	POP_IndexBufferInfo ibInfo;
	output->setIndexBuffer(&idxBuf, ibInfo, sinfo, nullptr);

	POP_InfoBuffers infoBufs;
	infoBufs.pointInfo = pointInfoBuf;
	infoBufs.topoInfo = topoInfoBuf;
	output->setInfoBuffers(&infoBufs, sinfo, nullptr);
}

void
SampleVDBPOP::execute(POP_Output* output, const OP_Inputs* inputs, void* reserved)
{
	myExecuteCount++;
	myErrorMsg.clear();

	bool ok = reloadIfNeeded(inputs);

	if (!ok || mySequenceFrames.empty())
	{
		myLastOutputAttributes.clear();
		myLastCachedFlags.clear();
		myLastCacheUsedBytes = 0;
		myLastFullyCached = false;
		outputEmpty(output);
		return;
	}

	myCacheEnabled = inputs->getParInt("Cache") != 0;
	updateLoaderThreadsForCurrentState(inputs->getParInt("Loaderthreads"));

	int32_t resolvedFrame = resolveRequestedFrame(inputs);
	myLastResolvedFrame = resolvedFrame;

	// Snap to the nearest existing sequence entry at or before the resolved
	// frame (handles gaps in numbering by holding the last known frame).
	auto upperIt = std::upper_bound(mySequenceFrames.begin(), mySequenceFrames.end(), resolvedFrame,
									[](int32_t value, const std::pair<int32_t, std::string>& p) { return value < p.first; });
	int32_t actualFrame = (upperIt == mySequenceFrames.begin()) ? mySequenceFrames.front().first : std::prev(upperIt)->first;

	myLoaderTargetFrame = actualFrame;

	DeviceFrame* frame = getOrLoadDeviceFrame(actualFrame);
	refreshCacheStatusSnapshot();

	if (!frame || frame->positionGridIndex < 0 || frame->numPoints == 0)
	{
		myLastOutputAttributes.clear();
		outputEmpty(output);
		return;
	}

	// Snapshot a few fields for the Info CHOP/DAT, which don't have access
	// to "frame" directly.
	myNumPoints = frame->numPoints;
	myLastNumGrids = frame->grids.size();
	myGridDimX = frame->gridDimX;
	myGridDimY = frame->gridDimY;
	myGridDimZ = frame->gridDimZ;
	myVoxelSize = frame->voxelSize;
	myOrigin = frame->origin;
	myAxisX = frame->axisX;
	myAxisY = frame->axisY;
	myAxisZ = frame->axisZ;

	const uint32_t numPoints = frame->numPoints;

	// Buffers below are sized to allocPoints (the largest numPoints seen
	// anywhere in this sequence so far), not numPoints itself, so that a
	// sequence with a varying active voxel count requests the same buffer
	// size from TouchDesigner every cook once warmed up - see the comment
	// on myMaxPointsInSequence. Only POP_PointInfo/POP_TopologyInfo (and the
	// kernel launches, which only ever touch the first numPoints entries -
	// frame->deviceCoords has exactly numPoints valid entries, never more)
	// use the real numPoints; anything beyond it in the padded buffers is
	// uninitialized and never read, since those two structs are what tell
	// TouchDesigner how many points/point-primitives are actually valid.
	const uint32_t allocPoints = std::max(myMaxPointsInSequence, numPoints);

	bool combineVectors = inputs->getParInt("Combinevectors") != 0;
	const char* colorGridC = inputs->getParString("Colorgrid");
	const char* alphaGridC = inputs->getParString("Alphagrid");
	std::string colorGridName = colorGridC ? colorGridC : "";
	std::string alphaGridName = alphaGridC ? alphaGridC : "";

	// Recompute the plan only when the grid list/kinds or Combine Vectors
	// actually changed since last cook (essentially never, within one
	// sequence) - see the comment on myCachedPlan.
	std::string planSignature = computePlanSignature(frame->grids, combineVectors);
	if (planSignature != myCachedPlanSignature)
	{
		myCachedPlan = buildOutputPlan(frame->grids, combineVectors);
		myCachedPlanSignature = std::move(planSignature);
	}
	const std::vector<OutputPlanItem>& plan = myCachedPlan;

	POP_SetBufferInfo sinfo;
	sinfo.stream = myStream;

	// --- Create all buffers first; must happen before beginCUDAOperations(). ---
	POP_BufferInfo posBI;
	posBI.size = (uint64_t)allocPoints * 3 * sizeof(float);
	posBI.usage = POP_BufferUsage::Attribute;
	posBI.location = POP_BufferLocation::CUDA;
	posBI.stream = myStream;
	OP_SmartRef<POP_Buffer> posBuf = myContext->createBuffer(posBI, nullptr);

	POP_BufferInfo idxBI;
	idxBI.size = (uint64_t)allocPoints * sizeof(uint32_t);
	idxBI.usage = POP_BufferUsage::IndexBuffer;
	idxBI.location = POP_BufferLocation::CUDA;
	idxBI.stream = myStream;
	OP_SmartRef<POP_Buffer> idxBuf = myContext->createBuffer(idxBI, nullptr);

	std::vector<OP_SmartRef<POP_Buffer>> attrBufs(plan.size());
	for (size_t i = 0; i < plan.size(); i++)
	{
		uint32_t numComponents = numComponentsForKind(plan[i].kind);
		POP_BufferInfo bi;
		bi.size = (uint64_t)allocPoints * numComponents * sizeof(float);
		bi.usage = POP_BufferUsage::Attribute;
		bi.location = POP_BufferLocation::CUDA;
		bi.stream = myStream;
		attrBufs[i] = myContext->createBuffer(bi, nullptr);
	}

	// Color (rgba) is always output, even with nothing selected (black,
	// alpha 1), so downstream nodes can rely on it always being present.
	POP_BufferInfo colorBI;
	colorBI.size = (uint64_t)allocPoints * 4 * sizeof(float);
	colorBI.usage = POP_BufferUsage::Attribute;
	colorBI.location = POP_BufferLocation::CUDA;
	colorBI.stream = myStream;
	OP_SmartRef<POP_Buffer> colorBuf = myContext->createBuffer(colorBI, nullptr);

	POP_BufferInfo pointInfoBI;
	pointInfoBI.size = sizeof(POP_PointInfo);
	pointInfoBI.usage = POP_BufferUsage::PointInfoBuffer;
	pointInfoBI.location = POP_BufferLocation::CPU;
	OP_SmartRef<POP_Buffer> pointInfoBuf = myContext->createBuffer(pointInfoBI, nullptr);
	((POP_PointInfo*)pointInfoBuf->getData(nullptr))->numPoints = numPoints;

	POP_BufferInfo topoInfoBI;
	topoInfoBI.size = sizeof(POP_TopologyInfo);
	topoInfoBI.usage = POP_BufferUsage::TopologyInfoBuffer;
	topoInfoBI.location = POP_BufferLocation::CPU;
	OP_SmartRef<POP_Buffer> topoInfoBuf = myContext->createBuffer(topoInfoBI, nullptr);
	{
		POP_TopologyInfo* ti = (POP_TopologyInfo*)topoInfoBuf->getData(nullptr);
		*ti = POP_TopologyInfo();
		ti->pointPrimitivesStartIndex = 0;
		ti->pointPrimitivesCount = numPoints;
	}

	// --- GPU work ---
	myContext->beginCUDAOperations(nullptr);

	launchComputeWorldPositions(frame->deviceCoords.get(), numPoints, frame->origin, frame->axisX, frame->axisY, frame->axisZ,
								(float3*)posBuf->getData(nullptr), myStream);

	launchFillIdentityIndices((uint32_t*)idxBuf->getData(nullptr), numPoints, myStream);

	int32_t colorSourcePlanIndex = -1;
	int32_t alphaSourcePlanIndex = -1;

	for (size_t i = 0; i < plan.size(); i++)
	{
		const OutputPlanItem& item = plan[i];
		float* dst = (float*)attrBufs[i]->getData(nullptr);
		uint32_t numComponents = numComponentsForKind(item.kind);

		if (item.name == colorGridName)
			colorSourcePlanIndex = (int32_t)i;
		if (item.kind == VDBChannelKind::Scalar && item.name == alphaGridName)
			alphaSourcePlanIndex = (int32_t)i;

		if (!item.combined && item.kind == VDBChannelKind::Vector3)
		{
			VDBGridChannel& src = frame->grids[item.sourceIndices[0]];
			if (src.quantizeMode != QuantizeMode::Full)
			{
				// Split into 3 independent quantized scalar grids at load
				// time (see convertVec3ToHostQuantized()) - reassemble the
				// same way "Combine Vectors" interleaves separate scalars.
				for (uint32_t c = 0; c < 3; c++)
				{
					if (src.quantizeMode == QuantizeMode::Fp4)
						launchSampleScalarGridFp4(getDeviceGridFp4(src.deviceHandles[c].get()), frame->deviceCoords.get(), numPoints,
													dst, 3, c, myStream);
					else
						launchSampleScalarGridFp8(getDeviceGridFp8(src.deviceHandles[c].get()), frame->deviceCoords.get(), numPoints,
													dst, 3, c, myStream);
				}
			}
			else
			{
				launchSampleVec3Grid(getDeviceGridVec3f(src.deviceHandles[0].get()), frame->deviceCoords.get(), numPoints, (float3*)dst, myStream);
			}
		}
		else
		{
			// Plain scalar passthrough (one source, stride 1) and combined
			// vec2/vec3 (2-3 sources interleaved via stride=numComponents)
			// both reduce to "sample each source scalar grid into its own
			// component slot".
			for (size_t c = 0; c < item.sourceIndices.size(); c++)
			{
				VDBGridChannel& src = frame->grids[item.sourceIndices[c]];
				if (src.quantizeMode == QuantizeMode::Fp4)
					launchSampleScalarGridFp4(getDeviceGridFp4(src.deviceHandles[0].get()), frame->deviceCoords.get(), numPoints,
												dst, numComponents, (uint32_t)c, myStream);
				else if (src.quantizeMode == QuantizeMode::Fp8)
					launchSampleScalarGridFp8(getDeviceGridFp8(src.deviceHandles[0].get()), frame->deviceCoords.get(), numPoints,
												dst, numComponents, (uint32_t)c, myStream);
				else
					launchSampleScalarGrid(getDeviceGridFloat(src.deviceHandles[0].get()), frame->deviceCoords.get(), numPoints,
											dst, numComponents, (uint32_t)c, myStream);
			}
		}
	}

	const float* colorSrcPtr = (colorSourcePlanIndex >= 0) ? (const float*)attrBufs[colorSourcePlanIndex]->getData(nullptr) : nullptr;
	uint32_t colorSrcComponents = (colorSourcePlanIndex >= 0) ? numComponentsForKind(plan[colorSourcePlanIndex].kind) : 0;
	const float* alphaSrcPtr = (alphaSourcePlanIndex >= 0) ? (const float*)attrBufs[alphaSourcePlanIndex]->getData(nullptr) : nullptr;

	launchComposeColor(colorSrcPtr, colorSrcComponents, alphaSrcPtr, numPoints, (float4*)colorBuf->getData(nullptr), myStream);

	myContext->endCUDAOperations(nullptr);

	// --- Hand the results to TouchDesigner ---
	POP_AttributeInfo pInfo;
	pInfo.name = "P";
	pInfo.numComponents = 3;
	pInfo.type = POP_AttributeType::Float;
	pInfo.attribClass = POP_AttributeClass::Point;
	output->setAttribute(&posBuf, pInfo, sinfo, nullptr);

	myLastOutputAttributes.clear();
	myLastOutputAttributes.reserve(plan.size());
	for (size_t i = 0; i < plan.size(); i++)
	{
		POP_AttributeInfo ai;
		ai.name = plan[i].name.c_str();
		ai.numComponents = numComponentsForKind(plan[i].kind);
		ai.type = POP_AttributeType::Float;
		ai.attribClass = POP_AttributeClass::Point;
		output->setAttribute(&attrBufs[i], ai, sinfo, nullptr);

		myLastOutputAttributes.push_back({ plan[i].name, plan[i].kind, plan[i].combined });
	}

	POP_AttributeInfo colorInfo;
	colorInfo.name = "Color";
	colorInfo.numComponents = 4;
	colorInfo.type = POP_AttributeType::Float;
	colorInfo.qualifier = POP_AttributeQualifier::Color;
	colorInfo.attribClass = POP_AttributeClass::Point;
	output->setAttribute(&colorBuf, colorInfo, sinfo, nullptr);

	POP_IndexBufferInfo ibInfo;
	ibInfo.type = POP_IndexType::UInt32;
	output->setIndexBuffer(&idxBuf, ibInfo, sinfo, nullptr);

	POP_InfoBuffers infoBufs;
	infoBufs.pointInfo = pointInfoBuf;
	infoBufs.topoInfo = topoInfoBuf;
	output->setInfoBuffers(&infoBufs, sinfo, nullptr);
}

// Fixed diagnostic channels; sequence frames' individual "cached" flags
// (one channel each, see below) are appended after these.
constexpr int32_t kFixedInfoCHOPChanCount = 37;

int32_t
SampleVDBPOP::getNumInfoCHOPChans(void* reserved)
{
	return kFixedInfoCHOPChanCount + (int32_t)mySequenceFrames.size();
}

void
SampleVDBPOP::getInfoCHOPChan(int32_t index, OP_InfoCHOPChan* chan, void* reserved)
{
	if (index >= kFixedInfoCHOPChanCount)
	{
		// One channel per sequence frame, named after its actual frame
		// number (not array position) so it lines up with the Index
		// parameter/timeline frame directly: 1.0 if that frame is currently
		// device-resident, 0.0 otherwise. This is the closest equivalent
		// POP_CPlusPlusBase's Info CHOP API allows to "one channel with a
		// sample per frame" (it only models N named single-value channels).
		size_t seqIdx = (size_t)(index - kFixedInfoCHOPChanCount);
		if (seqIdx >= mySequenceFrames.size())
			return;

		int32_t frameNumber = mySequenceFrames[seqIdx].first;
		std::string name = "isCachedFrame" + std::to_string(frameNumber);
		chan->name->setString(name.c_str());

		// Reads the snapshot refreshed once per cook in refreshCacheStatusSnapshot()
		// - no locking here. TouchDesigner polls a selected node's Info CHOP
		// continuously, and with potentially hundreds of these channels,
		// taking myCacheMutex per-channel-per-poll was enough contention
		// against the loader pool to visibly drop framerate.
		chan->value = (seqIdx < myLastCachedFlags.size() && myLastCachedFlags[seqIdx]) ? 1.0f : 0.0f;
		return;
	}

	switch (index)
	{
		case 0:
			chan->name->setString("numPoints");
			chan->value = (float)myNumPoints;
			break;
		case 1:
			chan->name->setString("numGrids");
			chan->value = (float)myLastNumGrids;
			break;
		case 2:
			chan->name->setString("loadTimeMs");
			chan->value = (float)myLastLoadTimeMs;
			break;
		// Active voxel resolution of the position grid, i.e. its dimensions
		// in voxels along each axis.
		case 3:
			chan->name->setString("gridDimX");
			chan->value = (float)myGridDimX;
			break;
		case 4:
			chan->name->setString("gridDimY");
			chan->value = (float)myGridDimY;
			break;
		case 5:
			chan->name->setString("gridDimZ");
			chan->value = (float)myGridDimZ;
			break;
		// World-space size of one voxel along each axis.
		case 6:
			chan->name->setString("voxelSizeX");
			chan->value = myVoxelSize.x;
			break;
		case 7:
			chan->name->setString("voxelSizeY");
			chan->value = myVoxelSize.y;
			break;
		case 8:
			chan->name->setString("voxelSizeZ");
			chan->value = myVoxelSize.z;
			break;
		// World-space size of the active voxel bounding box (gridDim * voxelSize).
		case 9:
			chan->name->setString("worldSizeX");
			chan->value = (float)myGridDimX * myVoxelSize.x;
			break;
		case 10:
			chan->name->setString("worldSizeY");
			chan->value = (float)myGridDimY * myVoxelSize.y;
			break;
		case 11:
			chan->name->setString("worldSizeZ");
			chan->value = (float)myGridDimZ * myVoxelSize.z;
			break;
		case 12:
			chan->name->setString("numOutputAttributes");
			chan->value = (float)myLastOutputAttributes.size();
			break;
		case 13:
			chan->name->setString("isSequence");
			chan->value = myIsSequence ? 1.0f : 0.0f;
			break;
		case 14:
			chan->name->setString("sequenceFirstFrame");
			chan->value = (float)mySequenceFirstFrame;
			break;
		case 15:
			chan->name->setString("sequenceLastFrame");
			chan->value = (float)mySequenceLastFrame;
			break;
		case 16:
			chan->name->setString("sequenceFrameCount");
			chan->value = (float)mySequenceFrames.size();
			break;
		case 17:
			chan->name->setString("currentFrame");
			chan->value = (float)myLastResolvedFrame;
			break;
		// Both read the snapshot from refreshCacheStatusSnapshot() - see the
		// comment on the per-frame channels above for why this avoids
		// myCacheMutex entirely rather than locking per-channel.
		case 18:
			chan->name->setString("cachedFrameCount");
			chan->value = (float)myLastCachedCount;
			break;
		case 19:
			chan->name->setString("cacheUsedMB");
			chan->value = (float)(myLastCacheUsedBytes / (1024.0 * 1024.0));
			break;
		case 20:
			chan->name->setString("cacheBudgetMB");
			chan->value = (float)(myCacheByteBudget / (1024.0 * 1024.0));
			break;
		case 21:
		{
			chan->name->setString("freeVramMB");
			size_t freeBytes = 0, totalBytes = 0;
			if (cudaMemGetInfo(&freeBytes, &totalBytes) == cudaSuccess)
				chan->value = (float)(freeBytes / (1024.0 * 1024.0));
			else
				chan->value = 0.0f;
			break;
		}
		case 22:
			// Numeric equivalent of the Info DAT's "(Cache Status)" row -
			// there's no way for a plugin to write a live string into a
			// parameter in this SDK, so this and that DAT row are the two
			// actual channels available for reporting cache status. Reads
			// the snapshot, same as the other cache channels above.
			chan->name->setString("isFullyCached");
			chan->value = myLastFullyCached ? 1.0f : 0.0f;
			break;
		case 23:
			// The buffer capacity every attribute is currently allocated at
			// (see myMaxPointsInSequence) - always >= numPoints. Stops
			// changing once the sequence frame with the most active voxels
			// has been visited once, which is when output buffer sizes stop
			// varying cook to cook.
			chan->name->setString("maxPointsInSequence");
			chan->value = (float)myMaxPointsInSequence;
			break;
		// Position grid's full reconstructed affine transform - origin
		// (translation) plus the three basis vectors (rotation/scale/shear),
		// exactly as read from the VDB file and fed into the world-position
		// kernel. Compare these against the transform you expect from the
		// source app to confirm whether it's actually present in the file.
		case 24:
			chan->name->setString("originX");
			chan->value = myOrigin.x;
			break;
		case 25:
			chan->name->setString("originY");
			chan->value = myOrigin.y;
			break;
		case 26:
			chan->name->setString("originZ");
			chan->value = myOrigin.z;
			break;
		case 27:
			chan->name->setString("axisXx");
			chan->value = myAxisX.x;
			break;
		case 28:
			chan->name->setString("axisXy");
			chan->value = myAxisX.y;
			break;
		case 29:
			chan->name->setString("axisXz");
			chan->value = myAxisX.z;
			break;
		case 30:
			chan->name->setString("axisYx");
			chan->value = myAxisY.x;
			break;
		case 31:
			chan->name->setString("axisYy");
			chan->value = myAxisY.y;
			break;
		case 32:
			chan->name->setString("axisYz");
			chan->value = myAxisY.z;
			break;
		case 33:
			chan->name->setString("axisZx");
			chan->value = myAxisZ.x;
			break;
		case 34:
			chan->name->setString("axisZy");
			chan->value = myAxisZ.y;
			break;
		case 35:
			chan->name->setString("axisZz");
			chan->value = myAxisZ.z;
			break;
		case 36:
			// 0 = Full, 1 = Fp8, 2 = Fp4 - matches the "Quantize" menu order.
			chan->name->setString("quantizeMode");
			chan->value = (float)static_cast<int>(myLoadedQuantizeMode);
			break;
	}
}

bool
SampleVDBPOP::getInfoDATSize(OP_InfoDATSize* infoSize, void* reserved)
{
	// Header row + cache status row + one row per output attribute.
	infoSize->rows = (int32_t)myLastOutputAttributes.size() + 2;
	infoSize->cols = 3;
	infoSize->byColumn = false;
	return true;
}

void
SampleVDBPOP::getInfoDATEntries(int32_t index, int32_t nEntries, OP_InfoDATEntries* entries, void* reserved)
{
	if (index == 0)
	{
		entries->values[0]->setString("Attribute");
		entries->values[1]->setString("Type");
		entries->values[2]->setString("Combined");
		return;
	}

	if (index == 1)
	{
		// There's no API for a plugin to write a live value into a
		// parameter (parameters only ever flow UI -> plugin, never back),
		// so this - and the Info CHOP's isFullyCached channel - are the
		// closest thing to the requested read-only "Status" parameter.
		// Reads the snapshot from refreshCacheStatusSnapshot() rather than
		// locking myCacheMutex directly here, same reasoning as the Info
		// CHOP's cache channels.
		entries->values[0]->setString("(Cache Status)");
		if (!myCacheEnabled)
			entries->values[1]->setString("Disabled");
		else if (!myIsSequence)
			entries->values[1]->setString("N/A (single file)");
		else
			entries->values[1]->setString(myLastFullyCached ? "Fully cached" : "Caching...");
		entries->values[2]->setString("");
		return;
	}

	size_t ai = (size_t)(index - 2);
	if (ai >= myLastOutputAttributes.size())
		return;

	const VDBOutputAttribute& a = myLastOutputAttributes[ai];
	entries->values[0]->setString(a.name.c_str());

	const char* typeStr = "Scalar (float)";
	if (a.kind == VDBChannelKind::Vector2)
		typeStr = "Vector2 (float2)";
	else if (a.kind == VDBChannelKind::Vector3)
		typeStr = "Vector3 (float3)";
	entries->values[1]->setString(typeStr);

	entries->values[2]->setString(a.combined ? "Yes" : "");
}

void
SampleVDBPOP::getErrorString(OP_String* error, void* reserved)
{
	if (!myErrorMsg.empty())
		error->setString(myErrorMsg.c_str());
}

void
SampleVDBPOP::getWarningString(OP_String* warning, void* reserved)
{
	if (!myWarningMsg.empty())
		warning->setString(myWarningMsg.c_str());
}
