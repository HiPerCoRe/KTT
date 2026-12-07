#pragma once
#ifdef KTT_API_HIP

#include <hip/hip_runtime_api.h>
#include "../../KttTypes.h"

namespace ktt
{

class HIPEvent
{
public:
    HIPEvent();
    ~HIPEvent();

    void WaitForFinish() const;
    hipEvent_t GetEvent() const;

    static Nanoseconds GetDuration(const HIPEvent& start, const HIPEvent& end);

private:
    hipEvent_t m_Event;
};

} // namespace ktt

#endif // KTT_API_HIP
