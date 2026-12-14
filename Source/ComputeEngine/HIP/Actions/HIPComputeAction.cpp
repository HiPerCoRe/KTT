#ifdef KTT_API_HIP

#include "HIPComputeAction.h"

#include "Utility/ErrorHandling/Assert.h"
#include "Utility/Logger/Logger.h"

namespace ktt
{
HIPComputeAction::HIPComputeAction(const ComputeActionId id, const QueueId queueId, std::shared_ptr<HIPKernel> kernel,
    const DimensionVector& globalSize, const DimensionVector& localSize) :
    m_Id(id),
    m_QueueId(queueId),
    m_Kernel(kernel),
    m_GlobalSize(globalSize),
    m_LocalSize(localSize),
    m_Overhead(0),
    m_CompilationOverhead(0)
{
    Logger::LogDebug("Initialize HIP compute action with id " + std::to_string(id)
        + " for kernel with name " + kernel->GetName());
    KttAssert(m_Kernel != nullptr, "Invalid kernel was used during HIP compute action initialization");

    m_StartEvent = std::make_unique<HIPEvent>();
    m_EndEvent = std::make_unique<HIPEvent>();
}

void HIPComputeAction::IncreaseOverhead(const Nanoseconds overhead)
{
    m_Overhead += overhead;
}

void HIPComputeAction::IncreaseCompilationOverhead(const Nanoseconds overhead)
{
    m_CompilationOverhead += overhead;
}

void HIPComputeAction::IncreasePreciseMeasurementOverhead(const Nanoseconds overhead)
{
    m_PreciseMeasurementOverhead += overhead;
}

void HIPComputeAction::SetComputeId(const KernelComputeId& id)
{
    m_ComputeId = id;
}

void HIPComputeAction::WaitForFinish()
{
    Logger::LogDebug("Waiting for HIP compute action with id " + std::to_string(m_Id));
    m_EndEvent->WaitForFinish();
}

ComputeActionId HIPComputeAction::GetId() const
{
    return m_Id;
}

QueueId HIPComputeAction::GetQueueId() const
{
    return m_QueueId;
}

HIPKernel& HIPComputeAction::GetKernel()
{
    return *m_Kernel;
}

hipEvent_t HIPComputeAction::GetStartEvent() const
{
    return m_StartEvent->GetEvent();
}

hipEvent_t HIPComputeAction::GetEndEvent() const
{
    return m_EndEvent->GetEvent();
}

Nanoseconds HIPComputeAction::GetDuration() const
{
    return HIPEvent::GetDuration(*m_StartEvent, *m_EndEvent);
}

KernelComputeId HIPComputeAction::GetComputeId() const
{
    return m_ComputeId;
}

ComputationResult HIPComputeAction::GenerateResult() const
{
    ComputationResult result(m_Kernel->GetName());
    Nanoseconds duration = GetDuration();
    // TODO overhead

    result.SetDurationData(duration, m_Overhead, m_CompilationOverhead, 0, 0);
    result.SetSizeData(m_GlobalSize, m_LocalSize);
    // TODO compilation data

    // TODO physical counters

    return result;
}

} // namespace ktt

#endif // KTT_API_HIP
