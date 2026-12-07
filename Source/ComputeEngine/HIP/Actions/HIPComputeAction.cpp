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
    m_LocalSize(localSize)
{
    Logger::LogDebug("Initialize HIP compute action with id " + std::to_string(id)
        + " for kernel with name " + kernel->GetName());
    KttAssert(m_Kernel != nullptr, "Invalid kernel was used during HIP compute action initialization");

    m_StartEvent = std::make_unique<HIPEvent>();
    m_EndEvent = std::make_unique<HIPEvent>();
}

} // namespace ktt

#endif // KTT_API_HIP
