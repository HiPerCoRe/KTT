#ifdef KTT_API_HIP
#include <string>
#include <hip/hip_runtime_api.h>

#include "HIPUtility.h"
#include "HIPStream.h"
#include "Utility/Logger/Logger.h"

namespace ktt
{

HIPStream::HIPStream(const QueueId id) :
    m_Id(id),
    m_OwningStream(true)
{
    Logger::LogDebug("Initializing HIP stream with id " + std::to_string(id));
    CheckError(hipStreamCreate(&m_Stream), "hipStreamCreate");
}

HIPStream::HIPStream(const QueueId id, ComputeQueue stream) :
    m_Id(id),
    m_OwningStream(false)
{
    Logger::LogDebug("Initializing HIP stream with id " + std::to_string(id));
    m_Stream = static_cast<hipStream_t>(stream);
}

HIPStream::~HIPStream()
{
    Logger::LogDebug("Releasing HIP stream with id " + std::to_string(m_Id));

    if (m_OwningStream)
    {
        CheckError(hipStreamDestroy(m_Stream), "hipStreamDestroy");
    }
}

void HIPStream::Synchronize() const
{
    Logger::LogDebug("Synchronizing HIP stream with id " + std::to_string(m_Id));
    CheckError(hipStreamSynchronize(m_Stream), "hipStreamSynchronize");
}

hipStream_t HIPStream::GetStream() const
{
    return m_Stream;
}

QueueId HIPStream::GetId() const
{
    return m_Id;
}

} // namespace ktt

#endif // KTT_API_HIP
