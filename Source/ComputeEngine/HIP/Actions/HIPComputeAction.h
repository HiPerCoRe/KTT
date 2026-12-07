#pragma once

#ifdef KTT_API_HIP

#include "KttTypes.h"
#include "ComputeEngine/HIP/HIPEvent.h"
#include "ComputeEngine/HIP/HIPKernel.h"

namespace ktt
{

class HIPComputeAction
{
public:
    HIPComputeAction(const ComputeActionId id, const QueueId queueId, std::shared_ptr<HIPKernel> kernel,
        const DimensionVector& globalSize, const DimensionVector& localSize);

private:
    ComputeActionId m_Id;
    QueueId m_QueueId;
    std::shared_ptr<HIPKernel> m_Kernel;
    std::unique_ptr<HIPEvent> m_StartEvent;
    std::unique_ptr<HIPEvent> m_EndEvent;
    DimensionVector m_GlobalSize;
    DimensionVector m_LocalSize;
};

} // namespace ktt

#endif // KTT_API_HIP
