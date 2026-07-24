// Standalone helper (not part of the plugin): writes a small test .vdb
// exercising every SampleVDBPOP feature without needing Houdini or another
// DCC on this machine:
//  - density        FloatGrid   (scalar attribute, and an Alpha candidate)
//  - velocity       Vec3fGrid   (native vector3 attribute, untouched by
//                                Combine Vectors - tests the passthrough path)
//  - force_x/_y/_z  FloatGrid x3 (Combine Vectors should merge these into a
//                                 single "force" vector3 attribute)
//  - temperature    FloatGrid   (a second scalar, so Alpha has more than one
//                                 candidate to pick between)
//
// Usage: make_test_vdb [output.vdb] [voxelSize] [radius]

#include <openvdb/openvdb.h>
#include <openvdb/tools/LevelSetSphere.h>
#include <openvdb/io/File.h>

#include <iostream>
#include <string>

int
main(int argc, char** argv)
{
	openvdb::initialize();

	std::string outPath = (argc > 1) ? argv[1] : "test.vdb";
	float voxelSize = (argc > 2) ? std::stof(argv[2]) : 0.1f;
	float radius = (argc > 3) ? std::stof(argv[3]) : 2.0f;

	openvdb::FloatGrid::Ptr density =
		openvdb::tools::createLevelSetSphere<openvdb::FloatGrid>(radius, openvdb::Vec3f(0, 0, 0), voxelSize);
	density->setName("density");
	density->setGridClass(openvdb::GRID_FOG_VOLUME);

	openvdb::Vec3fGrid::Ptr velocity = openvdb::Vec3fGrid::create(openvdb::Vec3f(0, 0, 0));
	velocity->setName("velocity");
	velocity->setTransform(density->transform().copy());
	velocity->topologyUnion(*density);

	openvdb::FloatGrid::Ptr forceX = openvdb::FloatGrid::create(0.0f);
	openvdb::FloatGrid::Ptr forceY = openvdb::FloatGrid::create(0.0f);
	openvdb::FloatGrid::Ptr forceZ = openvdb::FloatGrid::create(0.0f);
	forceX->setName("force_x");
	forceY->setName("force_y");
	forceZ->setName("force_z");
	for (auto* g : { forceX.get(), forceY.get(), forceZ.get() })
	{
		g->setTransform(density->transform().copy());
		g->topologyUnion(*density);
	}

	openvdb::FloatGrid::Ptr temperature = openvdb::FloatGrid::create(0.0f);
	temperature->setName("temperature");
	temperature->setTransform(density->transform().copy());
	temperature->topologyUnion(*density);

	auto velAcc = velocity->getAccessor();
	auto fxAcc = forceX->getAccessor();
	auto fyAcc = forceY->getAccessor();
	auto fzAcc = forceZ->getAccessor();
	auto tAcc = temperature->getAccessor();
	for (auto iter = density->cbeginValueOn(); iter; ++iter)
	{
		openvdb::Coord c = iter.getCoord();
		openvdb::Vec3d wp = density->transform().indexToWorld(c);

		// Simple swirl around the Y axis - not physically meaningful, just
		// gives every voxel a distinct, easily-sanity-checked vector value.
		openvdb::Vec3f swirl((float)-wp.z(), 0.0f, (float)wp.x());
		velAcc.setValue(c, swirl);

		// A different synthetic field split across three scalar grids, to
		// exercise Combine Vectors merging force_x/_y/_z into "force".
		openvdb::Vec3f outward = openvdb::Vec3f(wp.x(), wp.y(), wp.z()).unitSafe();
		fxAcc.setValue(c, outward.x());
		fyAcc.setValue(c, outward.y());
		fzAcc.setValue(c, outward.z());

		tAcc.setValue(c, (float)wp.length());
	}

	openvdb::GridPtrVec grids;
	grids.push_back(density);
	grids.push_back(velocity);
	grids.push_back(forceX);
	grids.push_back(forceY);
	grids.push_back(forceZ);
	grids.push_back(temperature);

	openvdb::io::File file(outPath);
	file.write(grids);
	file.close();

	std::cout << "Wrote " << outPath << " (" << density->activeVoxelCount() << " active voxels, "
				<< "voxelSize=" << voxelSize << ", radius=" << radius << ")" << std::endl;
	std::cout << "Grids: density, velocity (native vec3), force_x/force_y/force_z (combine into 'force'), temperature" << std::endl;
	return 0;
}
