#ifdef KTT_API_HIP

#include "HIPEngine.h"

#include <cstdint>

#include "HIPDevice.h"
#include "HIPUtility.h"
#include "../ComputeEngine.h"
#include "Api/KttException.h"
#include "Utility/Logger/Logger.h"

namespace ktt
{

HIPEngine::HIPEngine(const DeviceIndex deviceIndex, const uint32_t queueCount) :
    ComputeEngine(GlobalSizeType::HIP),
    m_DeviceIndex(deviceIndex),
    m_DeviceInfo(0, ""),
    m_KernelCache(10),
    m_L2CacheSize(0),
    m_defaultStackSize(1024)
{
    Logger::LogDebug("Initializing HIP");
    CheckError(hipInit(0), "hipInit");

    auto devices = HIPDevice::GetAllDevices();

    if (deviceIndex >= devices.size())
    {
        throw KttException("Invalid device index: " + std::to_string(deviceIndex));
    }

    CheckError(hipSetDevice(devices[deviceIndex]), "hipSetDevice");

}

ComputeActionId HIPEngine::RunKernelAsync(const KernelComputeData& data, const QueueId queueId,
    const bool powerMeasurementAllowed, const std::optional<PreciseMeasurementParameters>& preciseParams)
{
    throw KttException("HIPEngine::RunKernelAsync is not implemented yet");

}


HIPEngine::~HIPEngine() = default;

} // namespace ktt

#endif // KTT_API_HIP
