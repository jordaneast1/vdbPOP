// Standalone helper (not part of the plugin): loads a .vdb, lists its grids,
// and converts the first FloatGrid found to a device-resident NanoVDB grid -
// exactly the path SampleVDBPOP.cpp uses - so that pipeline can be sanity
// checked without needing TouchDesigner running.
//
// Usage: vdb_load_test <path.vdb>

#include "cuda_runtime.h"

#include <openvdb/openvdb.h>
#include <openvdb/io/File.h>

// See the comment on this same #define in SampleVDBPOP.cpp: required before
// CreateNanoGrid.h is first included so it uses the real OpenVDB API.
#define NANOVDB_USE_OPENVDB
#include <nanovdb/tools/CreateNanoGrid.h>

#include <cstdint>
#include <iostream>

// Defined in SampleVDBKernel.cu (linked into this executable too): does the
// HostBuffer -> device-resident GridHandle upload. See the comment on
// createDeviceGridHandle() there for why this can't happen in this file -
// OpenVDB (included above) cannot be compiled by nvcc.
extern void* createDeviceGridHandle(const void* hostData, uint64_t size, int device, cudaStream_t stream);
extern const nanovdb::NanoGrid<float>* getDeviceGridFloat(void* opaqueHandle);
extern void destroyDeviceGridHandle(void* opaqueHandle);

int
main(int argc, char** argv)
{
	if (argc < 2)
	{
		std::cerr << "usage: vdb_load_test <path.vdb>" << std::endl;
		return 1;
	}

	openvdb::initialize();

	openvdb::GridPtrVecPtr grids;
	try
	{
		openvdb::io::File file(argv[1]);
		file.open();
		grids = file.getGrids();
		file.close();
	}
	catch (const std::exception& e)
	{
		std::cerr << "Failed to open '" << argv[1] << "': " << e.what() << std::endl;
		return 1;
	}

	std::cout << "Loaded " << grids->size() << " grid(s) from " << argv[1] << std::endl;
	for (auto& grid : *grids)
	{
		std::cout << " - " << grid->getName() << " : " << grid->valueType()
					<< ", active voxels = " << grid->activeVoxelCount() << std::endl;
	}

	bool convertedOne = false;
	for (auto& grid : *grids)
	{
		if (!grid->isType<openvdb::FloatGrid>())
			continue;

		auto typedGrid = openvdb::gridConstPtrCast<openvdb::FloatGrid>(grid);
		nanovdb::GridHandle<nanovdb::HostBuffer> hostHandle =
			nanovdb::tools::createNanoGrid<openvdb::FloatGrid, float, nanovdb::HostBuffer>(*typedGrid);

		void* deviceHandle = createDeviceGridHandle(hostHandle.data(), hostHandle.bufferSize(), 0, nullptr);
		const nanovdb::NanoGrid<float>* deviceGrid = getDeviceGridFloat(deviceHandle);

		std::cout << "Converted '" << grid->getName() << "' to NanoVDB and uploaded to device. "
					<< "deviceGrid ptr = " << (const void*)deviceGrid << std::endl;

		destroyDeviceGridHandle(deviceHandle);
		convertedOne = true;
		break;
	}

	if (!convertedOne)
	{
		std::cerr << "No FloatGrid found to test-convert." << std::endl;
		return 1;
	}

	return 0;
}
