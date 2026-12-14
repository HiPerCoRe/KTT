#pragma once

#ifdef KTT_API_HIP

#include "KttTypes.h"
#include <hip/hip_runtime.h>

namespace ktt
{

class HIPStream
{
public:
    explicit HIPStream(const QueueId id);
    explicit  HIPStream(const QueueId id, ComputeQueue stream);
    ~HIPStream();

    void Synchronize() const;

    hipStream_t GetStream() const;
    QueueId GetId() const;

private:
    QueueId m_Id;
    bool m_OwningStream;
    hipStream_t m_Stream;
};

} // namespace ktt

#endif // KTT_API_HIP
