#pragma once

#ifdef KTT_API_HIP
#include <memory>
#include <hip/hip_runtime_api.h>

#include "KttTypes.h"
#include "ComputeEngine/TransferResult.h"
#include "ComputeEngine/HIP/HIPEvent.h"

namespace ktt
{

class HIPTransferAction
{

public:
    HIPTransferAction(const TransferActionId id, const QueueId queue_id);

    void IncreaseOverhead(const Nanoseconds overhead);
    void WaitForFinish();

    TransferActionId GetId() const;
    QueueId GetQueueId() const;
    hipEvent_t GetStartEvent() const;
    hipEvent_t GetEndEvent() const;
    Nanoseconds GetDuration() const;
    Nanoseconds GetOverhead() const;
    TransferResult GenerateResult() const;

private:
    TransferActionId m_Id;
    QueueId m_QueueId;
    std::unique_ptr<HIPEvent> m_StartEvent;
    std::unique_ptr<HIPEvent> m_EndEvent;
    Nanoseconds m_Overhead;
};

} // namespace ktt

#endif // KTT_API_HIP
