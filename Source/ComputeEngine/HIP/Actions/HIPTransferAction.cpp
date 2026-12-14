#ifdef KTT_API_HIP

#include "HIPTransferAction.h"

#include "ComputeEngine/HIP/HIPEvent.h"
#include "Utility/Logger/Logger.h"

namespace ktt
{

HIPTransferAction::HIPTransferAction(const TransferActionId id, const QueueId queueId) :
    m_Id(id),
    m_QueueId(queueId),
    m_Overhead(0)
{
    Logger::LogDebug("Initializing HIP transfer action with id " + std::to_string(id));
    m_StartEvent = std::make_unique<HIPEvent>();
    m_EndEvent = std::make_unique<HIPEvent>();
}

void HIPTransferAction::IncreaseOverhead(const Nanoseconds overhead)
{
    m_Overhead += overhead;
}

void HIPTransferAction::WaitForFinish()
{
    Logger::LogDebug("Waiting for HIP transfer action with id " + std::to_string(m_Id));
    m_EndEvent->WaitForFinish();
}

TransferActionId HIPTransferAction::GetId() const
{
    return m_Id;
}

QueueId HIPTransferAction::GetQueueId() const
{
    return m_QueueId;
}

hipEvent_t HIPTransferAction::GetStartEvent() const
{
    return m_StartEvent->GetEvent();
}

hipEvent_t HIPTransferAction::GetEndEvent() const
{
    return m_EndEvent->GetEvent();
}

Nanoseconds HIPTransferAction::GetDuration() const
{
    return HIPEvent::GetDuration(*m_StartEvent, *m_EndEvent);
}

Nanoseconds HIPTransferAction::GetOverhead() const
{
    return m_Overhead;
}

TransferResult HIPTransferAction::GenerateResult() const
{
    const Nanoseconds duration = GetDuration();
    const Nanoseconds overhead = GetOverhead();
    return TransferResult(duration, overhead);
}


} // namespace ktt

#endif // KTT_API_HIP
