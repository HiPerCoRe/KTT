#include <Database/Utility/ComputeApiName.h>

namespace ktt::db
{

std::string GetComputeApiDisplayName(const ComputeApi computeApi)
{
    switch (computeApi)
    {
    case ComputeApi::OpenCL:
        return "OpenCL";
    case ComputeApi::CUDA:
        return "CUDA";
    case ComputeApi::Vulkan:
        return "Vulkan";
    case ComputeApi::Cpp:
        return "C++";
    }

    // Reached only for a value outside the enum, which casting a stored integer to ComputeApi can produce.
    return "Unknown";
}

} // namespace ktt::db
