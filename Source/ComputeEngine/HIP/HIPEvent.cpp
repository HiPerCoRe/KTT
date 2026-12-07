#ifdef KTT_API_HIP

#include "HIPEvent.h"

#include "HIPUtility.h"

namespace ktt
{
HIPEvent::HIPEvent()
{
    CheckError(hipEventCreateWithFlags(&m_Event, hipEventDefault), "hipEventCreateWithFlags");
}

HIPEvent::~HIPEvent()
{
    CheckError(hipEventDestroy(m_Event), "hipEventDestroy");
}

void HIPEvent::WaitForFinish() const
{
    CheckError(hipEventSynchronize(m_Event), "hipEventSynchronize");
}

hipEvent_t HIPEvent::GetEvent() const
{
    return m_Event;
}

Nanoseconds HIPEvent::GetDuration(const HIPEvent& start, const HIPEvent& end)
{
    float duration = 0;
    CheckError(hipEventElapsedTime(&duration, start.GetEvent(), end.GetEvent()), "hipEventElapsedTime");

    duration *= 1'000'000.0f;
    return static_cast<Nanoseconds>(duration);
}
    
} // namespace ktt

#endif // KTT_API_HIP
