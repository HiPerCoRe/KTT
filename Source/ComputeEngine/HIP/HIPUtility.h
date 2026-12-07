#pragma once

#ifdef KTT_API_HIP

#include <string>
#include <hip/hip_runtime_api.h>
#include <hip/hiprtc.h>

namespace ktt
{

std::string GetEnumName(hiprtcResult value);
std::string GetEnumName(hipError_t value);
std::string GetErrorDescription(hiprtcResult value);
std::string GetErrorDescription(hipError_t value);
void CheckError(hiprtcResult value, const std::string& function, const std::string& info = "");
void CheckError(hipError_t value, const std::string& function, const std::string& info = "");

} // namespace ktt

#endif // KTT_API_HIP
