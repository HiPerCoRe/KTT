#ifdef KTT_API_HIP

#include <Api/KttException.h>
#include <string>
#include <hip/hiprtc.h>

#include "HIPUtility.h"

#include <hip/hip_runtime_api.h>

namespace ktt
{

std::string GetEnumName(const hiprtcResult value)
{
    const char* name = hiprtcGetErrorString(value);
    return name;
}

std::string GetEnumName(const hipError_t value)
{
    const char* name = hipGetErrorName(value);
    return name;
}

std::string GetErrorDescription(const hiprtcResult value)
{
    const char* name = hiprtcGetErrorString(value);
    return name;
}

std::string GetErrorDescription(const hipError_t value)
{
    const char* name = hipGetErrorString(value);
    return name;
}

void CheckError(const hiprtcResult value, const std::string& function, const std::string& info)
{
    if (value == HIPRTC_SUCCESS)
    {
        return;
    }

    std::string message = "HIP engine encountered error " + GetEnumName(value) + " in function " + function + "\n";
    message += "description: " + GetErrorDescription(value) + "\n";

    if (!info.empty())
    {
        message += "additional info: " + info;
    }

    throw KttException(message);
}

void CheckError(const hipError_t value, const std::string& function, const std::string& info)
{
    if (value == hipSuccess)
    {
        return;
    }

    std::string message = "HIP engine encountered error " + GetEnumName(value) + " in function " + function + "\n";
    message += "description: " + GetErrorDescription(value) + "\n";

    if (!info.empty())
    {
        message += "additional info: " + info;
    }

    throw KttException(message);

}

}

#endif // KTT_API_HIP