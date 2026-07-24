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

// Must be defined before CreateNanoGrid.h is first included: it selects
// NanoVDB's OpenVDB-aware conversion code path (which calls the real
// openvdb::Grid API, e.g. getGridClass()) instead of a generic fallback
// that assumes a different, non-OpenVDB grid interface and fails to compile
// against real openvdb::Grid<T> types.
#define NANOVDB_USE_OPENVDB
#include <nanovdb/tools/CreateNanoGrid.h>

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
extern cudaError_t launchSampleVec3Grid(const nanovdb::NanoGrid<nanovdb::Vec3f>* grid, const nanovdb::Coord* coords,
											uint32_t numPoints, float3* outValues, cudaStream_t stream);
extern cudaError_t launchFillIdentityIndices(uint32_t* outIndices, uint32_t numPoints, cudaStream_t stream);
extern cudaError_t launchComposeColor(const float* colorSrc, uint32_t colorComponents, const float* alphaSrc,
										uint32_t numPoints, float4* outColor, cudaStream_t stream);

extern void* createDeviceGridHandle(const void* hostData, uint64_t size, int device, cudaStream_t stream);
extern const nanovdb::NanoGrid<float>* getDeviceGridFloat(void* opaqueHandle);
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

// Converts one OpenVDB grid to a device-resident NanoVDB grid of build type
// DstBuildT, and (only for the position grid) collects its active voxel
// coordinates. Every scalar OpenVDB type narrows to `float`, every vector
// type narrows to `nanovdb::Vec3f`, so only two GPU kernels are ever needed
// regardless of the source grid's original precision.
template<typename SrcGridT, typename DstBuildT>
bool
convertTyped(const openvdb::GridBase::ConstPtr& baseGrid, bool isPositionGrid, int deviceIndex, cudaStream_t stream,
			VDBGridChannel& outChannel, VDBChannelKind kind, std::vector<nanovdb::Coord>* outCoords)
{
	typename SrcGridT::ConstPtr typedGrid = openvdb::gridConstPtrCast<SrcGridT>(baseGrid);
	if (!typedGrid)
		return false;

	// HostBuffer's constructors/destructor are plain, unguarded inline code
	// (unlike cuda::DeviceBuffer's), so this conversion is safe to run from
	// cl.exe-compiled code. Handing the raw bytes to createDeviceGridHandle()
	// (compiled by nvcc, in SampleVDBKernel.cu) does the actual device upload.
	nanovdb::GridHandle<nanovdb::HostBuffer> hostHandle =
		nanovdb::tools::createNanoGrid<SrcGridT, DstBuildT, nanovdb::HostBuffer>(*typedGrid);

	outChannel.deviceHandle.reset(createDeviceGridHandle(hostHandle.data(), hostHandle.bufferSize(), deviceIndex, stream));
	outChannel.kind = kind;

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

bool
convertGrid(const openvdb::GridBase::ConstPtr& grid, bool isPositionGrid, int deviceIndex, cudaStream_t stream,
			VDBGridChannel& outChannel, std::vector<nanovdb::Coord>* outCoords)
{
	if (grid->isType<openvdb::FloatGrid>())
		return convertTyped<openvdb::FloatGrid, float>(grid, isPositionGrid, deviceIndex, stream, outChannel, VDBChannelKind::Scalar, outCoords);
	if (grid->isType<openvdb::DoubleGrid>())
		return convertTyped<openvdb::DoubleGrid, float>(grid, isPositionGrid, deviceIndex, stream, outChannel, VDBChannelKind::Scalar, outCoords);
	if (grid->isType<openvdb::Int32Grid>())
		return convertTyped<openvdb::Int32Grid, float>(grid, isPositionGrid, deviceIndex, stream, outChannel, VDBChannelKind::Scalar, outCoords);
	if (grid->isType<openvdb::Int64Grid>())
		return convertTyped<openvdb::Int64Grid, float>(grid, isPositionGrid, deviceIndex, stream, outChannel, VDBChannelKind::Scalar, outCoords);
	if (grid->isType<openvdb::BoolGrid>())
		return convertTyped<openvdb::BoolGrid, float>(grid, isPositionGrid, deviceIndex, stream, outChannel, VDBChannelKind::Scalar, outCoords);
	if (grid->isType<openvdb::Vec3fGrid>())
		return convertTyped<openvdb::Vec3fGrid, nanovdb::Vec3f>(grid, isPositionGrid, deviceIndex, stream, outChannel, VDBChannelKind::Vector3, outCoords);
	if (grid->isType<openvdb::Vec3dGrid>())
		return convertTyped<openvdb::Vec3dGrid, nanovdb::Vec3f>(grid, isPositionGrid, deviceIndex, stream, outChannel, VDBChannelKind::Vector3, outCoords);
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

// One point attribute that will actually be output: either a direct
// passthrough of a single source channel (scalar or native vector3), or a
// "Combine Vectors" result interleaving 2-3 separate scalar source channels.
// sourceIndices indexes into whatever `sources` list was passed to
// buildOutputPlan(), in x/y/z order for a combined item.
struct OutputPlanItem
{
	std::string				name;
	VDBChannelKind			kind = VDBChannelKind::Scalar;
	bool					combined = false;
	std::vector<int32_t>	sourceIndices;
};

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

	// Pure generator: reads a .vdb file, no upstream POP needed.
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
	clearGrids();

	if (myDeviceCoords)
		cudaFree(myDeviceCoords);

	if (myStream)
		cudaStreamDestroy(myStream);
}

void
SampleVDBPOP::clearGrids()
{
	myGrids.clear();
	myPositionGridIndex = -1;
	myNumPoints = 0;
	myGridDimX = myGridDimY = myGridDimZ = 0;
	myVoxelSize = float3{};
}

void
SampleVDBPOP::getGeneralInfo(POP_GeneralInfo* ginfo, const OP_Inputs* inputs, void* reserved1)
{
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
		OP_StringParameter sp("Positiongrid");
		sp.label = "Position Grid";
		sp.page = "Sample VDB";
		manager->appendDynamicStringMenu(sp);
	}
	{
		OP_NumericParameter np("Reload");
		np.label = "Reload";
		np.page = "Sample VDB";
		manager->appendPulse(np);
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
	if (name && std::string(name) == "Reload")
		myForceReload = true;
}

void
SampleVDBPOP::buildDynamicMenu(const OP_Inputs* inputs, OP_BuildDynamicMenuInfo* info, void* reserved)
{
	if (!info || !info->name)
		return;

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
	// Combine Vectors has merged any _x/_y/_z groups.
	if (menuName == "Colorgrid" || menuName == "Alphagrid")
	{
		bool combineVectors = inputs->getParInt("Combinevectors") != 0;
		std::vector<VDBGridChannel> sources = scanGridsForMenu(path);
		std::vector<OutputPlanItem> plan = buildOutputPlan(sources, combineVectors);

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

	if (path.empty())
	{
		clearGrids();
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
		|| posGrid != myLoadedPositionGridName;

	myForceReload = false;

	if (!needsReload)
		return true;

	bool ok = loadVDB(path, posGrid);
	if (ok)
	{
		myLoadedFilePath = path;
		myLoadedFileTime = fileTime;
		myLoadedPositionGridName = posGrid;
	}
	return ok;
}

bool
SampleVDBPOP::loadVDB(const std::string& path, const std::string& positionGridName)
{
	using Clock = std::chrono::steady_clock;
	auto t0 = Clock::now();

	clearGrids();
	myErrorMsg.clear();
	myWarningMsg.clear();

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
		myErrorMsg = std::string("Failed to open VDB file: ") + e.what();
		return false;
	}

	if (!grids || grids->empty())
	{
		myErrorMsg = "VDB file contains no grids.";
		return false;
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
		myWarningMsg = "Position grid '" + positionGridName + "' not found, using '" + (*grids)[0]->getName() + "' instead.";

	int deviceIndex = myContext->getCUDADeviceIndex(nullptr);

	std::vector<nanovdb::Coord> coords;
	myGrids.reserve(grids->size());

	for (size_t i = 0; i < grids->size(); i++)
	{
		openvdb::GridBase::ConstPtr grid = (*grids)[i];
		bool isPositionGrid = (i == posIdx);

		VDBGridChannel channel;
		channel.name = grid->getName();
		if (channel.name.empty())
			channel.name = "grid" + std::to_string(i);

		bool converted = convertGrid(grid, isPositionGrid, deviceIndex, myStream, channel, isPositionGrid ? &coords : nullptr);
		if (!converted)
		{
			if (!myWarningMsg.empty())
				myWarningMsg += " ";
			myWarningMsg += "Skipped grid '" + channel.name + "': unsupported type '" + grid->valueType() + "'.";
			continue;
		}

		if (isPositionGrid)
		{
			myPositionGridIndex = (int32_t)myGrids.size();

			// Reconstruct the grid's affine world transform as an origin plus
			// three basis vectors, so the GPU kernel can compute world-space
			// point positions without depending on NanoVDB's internal Map
			// representation. Assumes a linear (non-frustum) VDB transform.
			const openvdb::math::Transform& xform = grid->transform();
			openvdb::Vec3d o = xform.indexToWorld(openvdb::Vec3d(0, 0, 0));
			openvdb::Vec3d ex = xform.indexToWorld(openvdb::Vec3d(1, 0, 0)) - o;
			openvdb::Vec3d ey = xform.indexToWorld(openvdb::Vec3d(0, 1, 0)) - o;
			openvdb::Vec3d ez = xform.indexToWorld(openvdb::Vec3d(0, 0, 1)) - o;
			myOrigin = make_float3((float)o.x(), (float)o.y(), (float)o.z());
			myAxisX = make_float3((float)ex.x(), (float)ex.y(), (float)ex.z());
			myAxisY = make_float3((float)ey.x(), (float)ey.y(), (float)ey.z());
			myAxisZ = make_float3((float)ez.x(), (float)ez.y(), (float)ez.z());

			openvdb::Coord dim = grid->evalActiveVoxelDim();
			myGridDimX = dim.x();
			myGridDimY = dim.y();
			myGridDimZ = dim.z();

			openvdb::Vec3d vs = grid->voxelSize();
			myVoxelSize = make_float3((float)vs.x(), (float)vs.y(), (float)vs.z());
		}

		myGrids.push_back(std::move(channel));
	}

	if (myPositionGridIndex < 0)
	{
		myErrorMsg = "No supported position grid found (checked type: " + (*grids)[posIdx]->valueType() + ").";
		clearGrids();
		return false;
	}

	myNumPoints = (uint32_t)coords.size();

	if (myNumPoints > 0)
	{
		size_t bytes = myNumPoints * sizeof(nanovdb::Coord);
		if (myDeviceCoordsCapacity < bytes)
		{
			if (myDeviceCoords)
				cudaFree(myDeviceCoords);
			cudaMalloc(&myDeviceCoords, bytes);
			myDeviceCoordsCapacity = bytes;
		}
		cudaMemcpyAsync(myDeviceCoords, coords.data(), bytes, cudaMemcpyHostToDevice, myStream);
		cudaStreamSynchronize(myStream);
	}

	auto t1 = Clock::now();
	myLastLoadTimeMs = std::chrono::duration<double, std::milli>(t1 - t0).count();

	return true;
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

	if (!ok || myGrids.empty() || myPositionGridIndex < 0 || myNumPoints == 0)
	{
		myLastOutputAttributes.clear();
		outputEmpty(output);
		return;
	}

	const uint32_t numPoints = myNumPoints;

	bool combineVectors = inputs->getParInt("Combinevectors") != 0;
	const char* colorGridC = inputs->getParString("Colorgrid");
	const char* alphaGridC = inputs->getParString("Alphagrid");
	std::string colorGridName = colorGridC ? colorGridC : "";
	std::string alphaGridName = alphaGridC ? alphaGridC : "";

	std::vector<OutputPlanItem> plan = buildOutputPlan(myGrids, combineVectors);

	POP_SetBufferInfo sinfo;
	sinfo.stream = myStream;

	// --- Create all buffers first; must happen before beginCUDAOperations(). ---
	POP_BufferInfo posBI;
	posBI.size = (uint64_t)numPoints * 3 * sizeof(float);
	posBI.usage = POP_BufferUsage::Attribute;
	posBI.location = POP_BufferLocation::CUDA;
	posBI.stream = myStream;
	OP_SmartRef<POP_Buffer> posBuf = myContext->createBuffer(posBI, nullptr);

	POP_BufferInfo idxBI;
	idxBI.size = (uint64_t)numPoints * sizeof(uint32_t);
	idxBI.usage = POP_BufferUsage::IndexBuffer;
	idxBI.location = POP_BufferLocation::CUDA;
	idxBI.stream = myStream;
	OP_SmartRef<POP_Buffer> idxBuf = myContext->createBuffer(idxBI, nullptr);

	std::vector<OP_SmartRef<POP_Buffer>> attrBufs(plan.size());
	for (size_t i = 0; i < plan.size(); i++)
	{
		uint32_t numComponents = numComponentsForKind(plan[i].kind);
		POP_BufferInfo bi;
		bi.size = (uint64_t)numPoints * numComponents * sizeof(float);
		bi.usage = POP_BufferUsage::Attribute;
		bi.location = POP_BufferLocation::CUDA;
		bi.stream = myStream;
		attrBufs[i] = myContext->createBuffer(bi, nullptr);
	}

	// Color (rgba) is always output, even with nothing selected (black,
	// alpha 1), so downstream nodes can rely on it always being present.
	POP_BufferInfo colorBI;
	colorBI.size = (uint64_t)numPoints * 4 * sizeof(float);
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

	launchComputeWorldPositions(myDeviceCoords, numPoints, myOrigin, myAxisX, myAxisY, myAxisZ,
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
			VDBGridChannel& src = myGrids[item.sourceIndices[0]];
			launchSampleVec3Grid(getDeviceGridVec3f(src.deviceHandle.get()), myDeviceCoords, numPoints, (float3*)dst, myStream);
		}
		else
		{
			// Plain scalar passthrough (one source, stride 1) and combined
			// vec2/vec3 (2-3 sources interleaved via stride=numComponents)
			// both reduce to "sample each source scalar grid into its own
			// component slot".
			for (size_t c = 0; c < item.sourceIndices.size(); c++)
			{
				VDBGridChannel& src = myGrids[item.sourceIndices[c]];
				launchSampleScalarGrid(getDeviceGridFloat(src.deviceHandle.get()), myDeviceCoords, numPoints,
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

int32_t
SampleVDBPOP::getNumInfoCHOPChans(void* reserved)
{
	return 13;
}

void
SampleVDBPOP::getInfoCHOPChan(int32_t index, OP_InfoCHOPChan* chan, void* reserved)
{
	switch (index)
	{
		case 0:
			chan->name->setString("numPoints");
			chan->value = (float)myNumPoints;
			break;
		case 1:
			chan->name->setString("numGrids");
			chan->value = (float)myGrids.size();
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
	}
}

bool
SampleVDBPOP::getInfoDATSize(OP_InfoDATSize* infoSize, void* reserved)
{
	infoSize->rows = (int32_t)myLastOutputAttributes.size() + 1;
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

	size_t ai = (size_t)(index - 1);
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
