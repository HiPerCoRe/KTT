#pragma once

#ifdef KTT_API_HIP

#include "KttTypes.h"
#include "Api/Output/ComputationResult.h"
#include "ComputeEngine/HIP/HIPEvent.h"
#include "ComputeEngine/HIP/HIPKernel.h"

namespace ktt
{

class HIPComputeAction
{
public:
    HIPComputeAction(const ComputeActionId id, const QueueId queueId, std::shared_ptr<HIPKernel> kernel,
        const DimensionVector& globalSize, const DimensionVector& localSize);

    void IncreaseOverhead(const Nanoseconds overhead);
    void IncreaseCompilationOverhead(const Nanoseconds overhead);
    void IncreasePreciseMeasurementOverhead(const Nanoseconds overhead);
    void SetComputeId(const KernelComputeId& id);
    void WaitForFinish();

    ComputeActionId GetId() const;
    QueueId GetQueueId() const;
    HIPKernel& GetKernel();
    hipEvent_t GetStartEvent() const;
    hipEvent_t GetEndEvent() const;
    Nanoseconds GetDuration() const;
    KernelComputeId GetComputeId() const;
    ComputationResult GenerateResult() const;


private:
    ComputeActionId m_Id;
    QueueId m_QueueId;
    std::shared_ptr<HIPKernel> m_Kernel;
    std::unique_ptr<HIPEvent> m_StartEvent;
    std::unique_ptr<HIPEvent> m_EndEvent;
    DimensionVector m_GlobalSize;
    DimensionVector m_LocalSize;
    Nanoseconds m_Overhead;
    Nanoseconds m_CompilationOverhead;
    Nanoseconds m_PreciseMeasurementOverhead;
    KernelComputeId m_ComputeId;
};

} // namespace ktt

#endif // KTT_API_HIP
