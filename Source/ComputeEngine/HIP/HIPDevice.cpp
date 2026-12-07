#ifdef KTT_API_HIP

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>
#include <hip/hip_runtime_api.h>
#include "HIPUtility.h"
#include "HIPDevice.h"

namespace ktt
{

//  - AMD:    major * 10000000 + minor * 100000 + patch (60140092 -> "6.1.40092")
//  - NVIDIA: major * 1000 + minor * 10 (12040 -> "12.4")
static std::string GetDriverVersion()
{
    std::string version;
    int value;
    if (hipDriverGetVersion(&value) != hipSuccess)
    {
        return version;
    }

#if defined(__HIP_PLATFORM_AMD__)
    version += std::to_string(value / 10000000) + "." + std::to_string((value / 100000) % 100) + "." + std::to_string(value % 100000);
#else
    version += std::to_string(value / 1000) + "." + std::to_string((value % 1000) / 10);
#endif

    return version;
}

HIPDevice::HIPDevice(const hipDevice_t device) :
    m_Device(device)
{}

DeviceIndex HIPDevice::GetIndex() const
{
    return static_cast<DeviceIndex>(m_Device);
}

DeviceInfo HIPDevice::GetInfo() const
{
    char name[100];
    CheckError(hipDeviceGetName(name, 100, m_Device), "hipDeviceGetName");

    DeviceInfo result(GetIndex(), name);

#if defined(__HIP_PLATFORM_AMD__)
    result.SetVendor("AMD");
#else
    result.SetVendor("NVIDIA");
#endif

    result.SetDeviceType(DeviceType::GPU);
    result.SetDriverVersion(GetDriverVersion());

    // AMD:    "GPU-<16 hex chars>" (rocminfo)
    // NVIDIA: "GPU-<uuid>" (nvidia-smi)
    hipUUID uuid;
    if (hipDeviceGetUuid(&uuid, m_Device) == hipSuccess)
    {
#if defined(__HIP_PLATFORM_AMD__)
        const std::string id(uuid.bytes, sizeof(uuid.bytes));
        result.SetDeviceIdentifier("GPU-" + id);
#else
        // from CudaDevice.cpp
        const auto* bytes = reinterpret_cast<const unsigned char*>(uuid.bytes);
        char identifier[45];
        std::snprintf(identifier, sizeof(identifier),
            "GPU-%02x%02x%02x%02x-%02x%02x-%02x%02x-%02x%02x-%02x%02x%02x%02x%02x%02x",
            bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
            bytes[8], bytes[9], bytes[10], bytes[11], bytes[12], bytes[13], bytes[14], bytes[15]);
        result.SetDeviceIdentifier(identifier);
#endif
    }

    hipDeviceProp_t properties;
    CheckError(hipGetDeviceProperties(&properties, m_Device), "hipGetDeviceProperties");

    result.SetGlobalMemorySize(static_cast<uint64_t>(properties.totalGlobalMem));
    result.SetLocalMemorySize(static_cast<uint64_t>(properties.sharedMemPerBlock));
    result.SetMaxConstantBufferSize(static_cast<uint64_t>(properties.totalConstMem));
    result.SetMaxWorkGroupSize(static_cast<uint64_t>(properties.maxThreadsPerBlock));
    result.SetMaxComputeUnits(static_cast<uint32_t>(properties.multiProcessorCount));

    result.SetCudaComputeCapabilityMajor(static_cast<uint32_t>(properties.major));
    result.SetCudaComputeCapabilityMinor(static_cast<uint32_t>(properties.minor));

    return result;
}

std::vector<hipDevice_t> HIPDevice::GetAllDevices()
{
    int count;
    CheckError(hipGetDeviceCount(&count), "hipGetDeviceCount");

    std::vector<hipDevice_t> devices(count);
    for (int i = 0; i < count; ++i)
    {
        devices[i] = i;
    }

    return devices;
}

}

#endif // KTT_API_HIP
