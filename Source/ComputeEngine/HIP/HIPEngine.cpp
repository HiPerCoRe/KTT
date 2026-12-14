#ifdef KTT_API_HIP

#include "HIPEngine.h"

#include <cstdint>

#include "HIPDevice.h"
#include "HIPUtility.h"
#include "../ComputeEngine.h"
#include "Actions/HIPComputeAction.h"
#include "Api/KttException.h"
#include "Utility/MeasurementUtility.h"
#include "Utility/Logger/Logger.h"
#include "Utility/StlHelpers.h"
#include "Utility/StringUtility.h"
#include "Utility/Timer/Timer.h"

namespace ktt
{

[[noreturn]] static void ThrowNotImplemented(const std::string& method)
{
    throw KttException("HIPEngine::" + method + " is not implemented yet");
}

HIPEngine::HIPEngine(const DeviceIndex deviceIndex, const uint32_t queueCount) :
    ComputeEngine(GlobalSizeType::HIP),
    m_DeviceIndex(deviceIndex),
    m_DeviceInfo(0, ""),
    m_KernelCache(10),
    m_L2CacheSize(0),
    m_defaultStackSize(1024)
{
    Logger::LogDebug("Initializing HIP");
    CheckError(hipInit(0), "hipInit");

    auto devices = HIPDevice::GetAllDevices();

    if (deviceIndex >= devices.size())
    {
        throw KttException("Invalid device index: " + std::to_string(deviceIndex));
    }

    CheckError(hipSetDevice(devices[deviceIndex]), "hipSetDevice");

    for (uint32_t i = 0; i < queueCount; ++i)
    {
        const QueueId id = m_QueueIdGenerator.GenerateId();
        m_Streams[id] = std::make_unique<HIPStream>(id);
    }

    Logger::LogDebug("Initializing default compiler options");
    SetCompilerOptions("");
    m_DeviceInfo = GetDeviceInfo(0)[m_DeviceIndex];
}

HIPEngine::HIPEngine([[maybe_unused]] const ComputeApiInitializer& initializer, [[maybe_unused]] std::vector<QueueId>& assignedQueueIds) :
    ComputeEngine(GlobalSizeType::HIP),
    m_DeviceIndex(0),
    m_DeviceInfo(0, ""),
    m_KernelCache(10),
    m_L2CacheSize(0),
    m_defaultStackSize(1024)
{
    ThrowNotImplemented("HIPEngine(ComputeApiInitializer)");
}

HIPEngine::~HIPEngine()
{
    // Kernels hold modules on the device, release them before the streams.
    m_KernelCache.Clear();
    m_Streams.clear();
}

// Kernel methods

ComputeActionId HIPEngine::RunKernelAsync(const KernelComputeData& data, const QueueId queueId,
    const bool powerMeasurementAllowed, const std::optional<PreciseMeasurementParameters>& preciseParams)
{
    if (!ContainsKey(m_Streams, queueId))
    {
        throw KttException("Invalid HIP stream index: " + std::to_string(queueId));
    }

    const uint64_t localSize = static_cast<uint64_t>(data.GetLocalSize().GetTotalSize());

    if (localSize > m_DeviceInfo.GetMaxWorkGroupSize())
    {
        throw KttException("Block size of " + std::to_string(localSize) + " exceeds current device limit",
            ExceptionReason::DeviceLimitsExceeded);
    }

    Timer timer;
    timer.Start();

    m_Configuration.SetTuningCompilerOptions(data.GetCompilerOptions());

    auto kernel = LoadKernel(data);
    std::vector<void*> arguments = GetKernelArguments(data.GetArguments());

    // TODO shared memory

    const auto& stream = *m_Streams[queueId];
    timer.Stop();

    // TODO power measurement

    auto action = kernel->Launch(stream, data.GetGlobalSize(), data.GetLocalSize(), arguments, 0); // TODO shared memory size
    if (preciseParams.has_value())
    {
        Timer preciseMeasurementTimer;
        preciseMeasurementTimer.Start();
        const auto& params = preciseParams.value();
        const auto result = MeasurementUtility::ExecuteWithStableTiming(
            [&]() -> Nanoseconds {
                auto a = kernel->Launch(stream, data.GetGlobalSize(), data.GetLocalSize(), arguments, 0); // TODO shared memory size
                a->WaitForFinish();
                return a->GetDuration();
            },
            params,
            "HIP");
/*
        action->SetDurationFromMultirun(result.duration);
        action->SetDurationStdev(result.standardDeviation);
        */
        preciseMeasurementTimer.Stop();
        // action->IncreasePreciseMeasurementOverhead(preciseMeasurementTimer.GetElapsedTime());
    }
    action->IncreaseOverhead(timer.GetElapsedTime());
    action->IncreaseCompilationOverhead(timer.GetElapsedTime());
    action->SetComputeId(data.GetUniqueIdentifier());
    const auto id = action->GetId();
    m_ComputeActions[id] = std::move(action);
    return id;
}

ComputationResult HIPEngine::WaitForComputeAction([[maybe_unused]] const ComputeActionId id)
{
    if (!ContainsKey(m_ComputeActions, id))
    {
        throw KttException("Compute action with id " + std::to_string(id) + " was not found");
    }

    auto& action = *m_ComputeActions[id];
    action.WaitForFinish();
    auto result = action.GenerateResult();

    m_ComputeActions.erase(id);

    return result;
}

void HIPEngine::ClearData([[maybe_unused]] const KernelComputeId& id)
{
    EraseIf(m_ComputeActions, [&id](const auto& pair)
    {
       return pair.second->GetComputeId() == id;
    });
}

void HIPEngine::ClearKernelData([[maybe_unused]] const std::string& kernelName)
{
    EraseIf(m_ComputeActions, [&kernelName](const auto& pair)
    {
        return StartsWith(pair.second->GetComputeId(), kernelName);
    });
}

// Profiling methods

ComputationResult HIPEngine::RunKernelWithProfiling([[maybe_unused]] const KernelComputeData& data,
    [[maybe_unused]] const QueueId queueId, [[maybe_unused]] const std::optional<PreciseMeasurementParameters>& preciseParams)
{
    ThrowNotImplemented("RunKernelWithProfiling");
}

void HIPEngine::SetProfilingCounters([[maybe_unused]] const std::vector<std::string>& counters)
{
    ThrowNotImplemented("SetProfilingCounters");
}

bool HIPEngine::IsProfilingSessionActive([[maybe_unused]] const KernelComputeId& id)
{
    ThrowNotImplemented("IsProfilingSessionActive");
}

uint64_t HIPEngine::GetRemainingProfilingRuns([[maybe_unused]] const KernelComputeId& id)
{
    ThrowNotImplemented("GetRemainingProfilingRuns");
}

bool HIPEngine::HasAccurateRemainingProfilingRuns() const
{
    ThrowNotImplemented("HasAccurateRemainingProfilingRuns");
}

bool HIPEngine::SupportsMultiInstanceProfiling() const
{
    ThrowNotImplemented("SupportsMultiInstanceProfiling");
}

bool HIPEngine::IsProfilingActive() const
{
    return m_Configuration.IsProfilingActive();
}

void HIPEngine::SetProfiling(const bool profiling)
{
    if (profiling)
    {
        throw KttException("Kernel profiling is not supported by the HIP backend yet");
    }

    m_Configuration.SetProfiling(profiling);
}

// Buffer methods

TransferActionId HIPEngine::UpdateArgument([[maybe_unused]] KernelArgument& kernelArgument, [[maybe_unused]] const QueueId queueId,
    [[maybe_unused]] const void* data, [[maybe_unused]] const size_t dataSize)
{
    ThrowNotImplemented("UpdateArgument");
}

TransferActionId HIPEngine::DownloadArgument([[maybe_unused]] const ArgumentId& id, [[maybe_unused]] const QueueId queueId,
    [[maybe_unused]] void* destination, [[maybe_unused]] const size_t dataSize)
{
    ThrowNotImplemented("DownloadArgument");
}

TransferActionId HIPEngine::CopyArgument([[maybe_unused]] const ArgumentId& destination, [[maybe_unused]] const QueueId queueId,
    [[maybe_unused]] const ArgumentId& source, [[maybe_unused]] const size_t dataSize)
{
    ThrowNotImplemented("CopyArgument");
}

TransferResult HIPEngine::WaitForTransferAction([[maybe_unused]] const TransferActionId id)
{
    ThrowNotImplemented("WaitForTransferAction");
}

void HIPEngine::ResizeArgument([[maybe_unused]] const ArgumentId& id, [[maybe_unused]] const size_t newSize,
    [[maybe_unused]] const bool preserveData)
{
    ThrowNotImplemented("ResizeArgument");
}

void HIPEngine::GetUnifiedMemoryBufferHandle([[maybe_unused]] const ArgumentId& id, [[maybe_unused]] UnifiedBufferMemory& handle)
{
    ThrowNotImplemented("GetUnifiedMemoryBufferHandle");
}

void HIPEngine::AddCustomBuffer([[maybe_unused]] KernelArgument& kernelArgument, [[maybe_unused]] ComputeBuffer buffer)
{
    ThrowNotImplemented("AddCustomBuffer");
}

void HIPEngine::ClearBuffer([[maybe_unused]] const ArgumentId& id)
{
    ThrowNotImplemented("ClearBuffer");
}

void HIPEngine::ClearBuffers()
{
    ThrowNotImplemented("ClearBuffers");
}

bool HIPEngine::HasBuffer([[maybe_unused]] const ArgumentId& id)
{
    ThrowNotImplemented("HasBuffer");
}

void HIPEngine::ZeroBuffer([[maybe_unused]] const ArgumentId& id, [[maybe_unused]] const QueueId queueId)
{
    ThrowNotImplemented("ZeroBuffer");
}

// Queue methods

QueueId HIPEngine::AddComputeQueue([[maybe_unused]] ComputeQueue queue)
{
    ThrowNotImplemented("AddComputeQueue");
}

void HIPEngine::RemoveComputeQueue([[maybe_unused]] const QueueId id)
{
    ThrowNotImplemented("RemoveComputeQueue");
}

QueueId HIPEngine::GetDefaultQueue() const
{
    return static_cast<QueueId>(0);
}

std::vector<QueueId> HIPEngine::GetAllQueues() const
{
    std::vector<QueueId> result;

    for (const auto& stream : m_Streams)
    {
        result.push_back(stream.first);
    }

    return result;
}

void HIPEngine::SynchronizeQueue(const QueueId queueId)
{
    if (!ContainsKey(m_Streams, queueId))
    {
        throw KttException("Invalid HIP stream index: " + std::to_string(queueId));
    }

    m_Streams[queueId]->Synchronize();
    ClearStreamActions(queueId);
}

void HIPEngine::SynchronizeQueues()
{
    for (auto& stream : m_Streams)
    {
        stream.second->Synchronize();
        ClearStreamActions(stream.first);
    }
}

void HIPEngine::SynchronizeDevice()
{
    CheckError(hipSetDevice(m_DeviceIndex), "hipSetDevice");
    CheckError(hipDeviceSynchronize(), "hipDeviceSynchronize");
    m_ComputeActions.clear();
    m_TransferActions.clear();
}

// Information retrieval methods

std::vector<PlatformInfo> HIPEngine::GetPlatformInfo() const
{
    int runtimeVersion;
    CheckError(hipRuntimeGetVersion(&runtimeVersion), "hipRuntimeGetVersion");

#if defined(__HIP_PLATFORM_AMD__)
    PlatformInfo info(0, "AMD HIP");
    info.SetVendor("Advanced Micro Devices, Inc.");
#else
    PlatformInfo info(0, "HIP on NVIDIA CUDA");
    info.SetVendor("NVIDIA Corporation");
#endif

    info.SetVersion(std::to_string(runtimeVersion));
    info.SetExtensions("N/A");

    return std::vector<PlatformInfo>{info};
}

std::vector<DeviceInfo> HIPEngine::GetDeviceInfo(const PlatformIndex platformIndex) const
{
    std::vector<DeviceInfo> result;

    for (const auto device : HIPDevice::GetAllDevices())
    {
        result.push_back(HIPDevice(device).GetInfo());
    }

    return result;
}

PlatformInfo HIPEngine::GetCurrentPlatformInfo() const
{
    return GetPlatformInfo()[0];
}

DeviceInfo HIPEngine::GetCurrentDeviceInfo() const
{
    return m_DeviceInfo;
}

ComputeApi HIPEngine::GetComputeApi() const
{
    return ComputeApi::HIP;
}

GlobalSizeType HIPEngine::GetGlobalSizeType() const
{
    return m_Configuration.GetGlobalSizeType();
}

// Utility methods

void HIPEngine::SetCompilerOptions(const std::string& options, [[maybe_unused]] const bool overrideDefault)
{
    // There are no default options yet: when no target is given, hiprtc compiles for the current device.
    m_Configuration.SetStaticCompilerOptions(options);
    ClearKernelCache();
}

void HIPEngine::SetGlobalSizeType(const GlobalSizeType type)
{
    m_Configuration.SetGlobalSizeType(type);
}

void HIPEngine::SetAutomaticGlobalSizeCorrection(const bool flag)
{
    m_Configuration.SetGlobalSizeCorrection(flag);
}

void HIPEngine::SetKernelCacheCapacity(const uint64_t capacity)
{
    m_KernelCache.SetMaxSize(static_cast<size_t>(capacity));
}

void HIPEngine::ClearKernelCache()
{
    m_KernelCache.Clear();
}

void HIPEngine::EnsureThreadContext()
{
    // The current HIP device is per host thread.
    CheckError(hipSetDevice(static_cast<int>(m_DeviceIndex)), "hipSetDevice");
}

void HIPEngine::SetCompiler([[maybe_unused]] const std::string& compiler)
{
    throw KttException("Setting a custom compiler is not supported for HIP backend. "
                       "HIP uses the built-in hiprtc library for kernel compilation.");
}

std::shared_ptr<HIPKernel> HIPEngine::LoadKernel(const KernelComputeData& data)
{
    const auto id = data.GetUniqueIdentifier();

    //TODO cache

    const auto symbolArguments = KernelArgument::GetArgumentsWithMemoryType(data.GetArguments(), ArgumentMemoryType::Symbol);
    auto kernel = std::make_shared<HIPKernel>(m_ComputeIdGenerator, m_Configuration, data.GetName(), data.GetSource(), data.GetTemplatedName(), symbolArguments);

    return kernel;
}

std::vector<void*> HIPEngine::GetKernelArguments(const std::vector<KernelArgument*>& arguments)
{
    std::vector<void*> result;

    for (auto* argument : arguments)
    {
        if (argument->GetMemoryType() != ArgumentMemoryType::Scalar)
        {
            // TODO
            ThrowNotImplemented("GetKernelArguments");
        }

        auto deviceArgument = argument->GetData();
        result.push_back(deviceArgument);
    }

    return result;
}

void HIPEngine::ClearStreamActions(const QueueId id)
{
    EraseIf(m_ComputeActions, [id](const auto& pair)
    {
        return pair.second->GetQueueId() == id;
    });

    EraseIf(m_TransferActions, [id](const auto& pair)
    {
        return pair.second->GetQueueId() == id;
    });
}


} // namespace ktt

#endif // KTT_API_HIP
