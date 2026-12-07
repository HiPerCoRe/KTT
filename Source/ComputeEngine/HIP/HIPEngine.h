#pragma once

#ifdef KTT_API_HIP

#include <memory>
#include <vector>

#include <Api/ComputeApiInitializer.h>
#include <Api/Configuration/PreciseMeasurementParameters.h>
#include <ComputeEngine/ComputeEngine.h>
#include <ComputeEngine/EngineConfiguration.h>
#include <Utility/IdGenerator.h>
#include <Utility/LruCache.h>

#include "HIPKernel.h"
#include "../../KttTypes.h"


namespace ktt
{
class HIPEngine : public ComputeEngine
{
public:
    explicit HIPEngine(const DeviceIndex deviceIndex, const uint32_t queueCount);
    explicit HIPEngine(const ComputeApiInitializer& initializer, std::vector<QueueId>& assignedQueueIds);
    ~HIPEngine();

    // Kernel methods
    ComputeActionId RunKernelAsync(const KernelComputeData& data, const QueueId queueId, const bool powerMeasurementAllowed = true,
        const std::optional<PreciseMeasurementParameters>& preciseParams = std::nullopt) override;
    ComputationResult WaitForComputeAction(const ComputeActionId id) = 0;
    void ClearData(const KernelComputeId& id) = 0;
    void ClearKernelData(const std::string& kernelName) = 0;

    // Profiling methods
    ComputationResult RunKernelWithProfiling(const KernelComputeData& data, const QueueId queueId,
        const std::optional<PreciseMeasurementParameters>& preciseParams = std::nullopt) = 0;
    void SetProfilingCounters(const std::vector<std::string>& counters) = 0;
    bool IsProfilingSessionActive(const KernelComputeId& id) = 0;
    uint64_t GetRemainingProfilingRuns(const KernelComputeId& id) = 0;
    bool HasAccurateRemainingProfilingRuns() const = 0;
    bool SupportsMultiInstanceProfiling() const = 0;

    bool IsProfilingActive() const = 0;
    void SetProfiling(const bool profiling) = 0;

    // Buffer methods
    TransferActionId UpdateArgument(KernelArgument& kernelArgument, const QueueId queueId, const void* data = nullptr,
        const size_t dataSize = 0) = 0;
    TransferActionId DownloadArgument(const ArgumentId& id, const QueueId queueId, void* destination,
        const size_t dataSize) = 0;
    TransferActionId CopyArgument(const ArgumentId& destination, const QueueId queueId, const ArgumentId& source,
        const size_t dataSize) = 0;
    TransferResult WaitForTransferAction(const TransferActionId id) = 0;
    void ResizeArgument(const ArgumentId& id, const size_t newSize, const bool preserveData) = 0;
    void GetUnifiedMemoryBufferHandle(const ArgumentId& id, UnifiedBufferMemory& handle) = 0;
    void AddCustomBuffer(KernelArgument& kernelArgument, ComputeBuffer buffer) = 0;
    void ClearBuffer(const ArgumentId& id) = 0;
    void ClearBuffers() = 0;
    bool HasBuffer(const ArgumentId& id) = 0;
    void ZeroBuffer(const ArgumentId& id, const QueueId queueId) = 0;

    // Queue methods
    QueueId AddComputeQueue(ComputeQueue queue) = 0;
    void RemoveComputeQueue(const QueueId id) = 0;
    QueueId GetDefaultQueue() const = 0;
    std::vector<QueueId> GetAllQueues() const = 0;
    void SynchronizeQueue(const QueueId queueId) = 0;
    void SynchronizeQueues() = 0;
    void SynchronizeDevice() = 0;

    // Information retrieval methods
    std::vector<PlatformInfo> GetPlatformInfo() const = 0;
    std::vector<DeviceInfo> GetDeviceInfo(const PlatformIndex platformIndex) const = 0;
    PlatformInfo GetCurrentPlatformInfo() const = 0;
    DeviceInfo GetCurrentDeviceInfo() const = 0;
    ComputeApi GetComputeApi() const = 0;
    GlobalSizeType GetGlobalSizeType() const = 0;

    // Utility methods
    void SetCompilerOptions(const std::string& options, const bool overrideDefault = false) = 0;
    std::string GetCompilerOptions();
    void AddCompilerOptions(const std::string& options);
    void SetGlobalSizeType(const GlobalSizeType type) = 0;
    void SetAutomaticGlobalSizeCorrection(const bool flag) = 0;
    void SetKernelCacheCapacity(const uint64_t capacity) = 0;
    void ClearKernelCache() = 0;
    void EnsureThreadContext() = 0;
    void SetCompiler(const std::string& compiler) = 0;

    // Sanitizing processor to isolate measurements (L2 cache flushing etc.)
    void Sanitize(const QueueId /*queueId*/) {}


private:
    DeviceIndex m_DeviceIndex;
    DeviceInfo m_DeviceInfo;
    LruCache<KernelComputeId, std::shared_ptr<HIPKernel>> m_KernelCache;
    size_t m_L2CacheSize;
    size_t  m_defaultStackSize;
/*
    IdGenerator<QueueId> m_QueueIdGenerator;
    IdGenerator<ComputeActionId> m_ComputeIdGenerator;
    IdGenerator<TransferActionId> m_TransferIdGenerator;

    std::unique_ptr<CudaContext> m_Context;
    std::map<QueueId, std::unique_ptr<CudaStream>> m_Streams;
    std::map<ArgumentId, std::unique_ptr<CudaBuffer>> m_Buffers;
    std::map<ComputeActionId, std::unique_ptr<CudaComputeAction>> m_ComputeActions;
    std::map<TransferActionId, std::unique_ptr<CudaTransferAction>> m_TransferActions;
*/
    std::shared_ptr<HIPKernel> LoadKernel(const KernelComputeId& kernelId);

};

} // namespace ktt
#endif // KTT_API_HIP
