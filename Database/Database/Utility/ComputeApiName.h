#pragma once

#include <string>

#include <ComputeEngine/ComputeApi.h>

namespace ktt::db
{

/** @fn std::string GetComputeApiDisplayName(ComputeApi computeApi)
 * Returns the display name of a compute API: "CUDA", "OpenCL", "Vulkan" or "C++". A kernel saved without
 * TuningSpaceInfo::kernelName is named after the compute API of its first run. The ktt-db server uses the same names.
 * @param computeApi The compute API.
 * @return The display name.
 */
std::string GetComputeApiDisplayName(ComputeApi computeApi);

} // namespace ktt::db
