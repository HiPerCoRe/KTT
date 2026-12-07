#pragma once

#ifdef KTT_API_HIP

#include "KttTypes.h"
#include "Api/Info/DeviceInfo.h"

namespace ktt
{

class HIPDevice
{
public:
    explicit HIPDevice(const hipDevice_t device);

    DeviceIndex GetIndex() const;
    DeviceInfo GetInfo() const;

    static std::vector<hipDevice_t> GetAllDevices();

private:
    hipDevice_t m_Device;
};

} // namespace ktt

#endif // KTT_API_HIP
