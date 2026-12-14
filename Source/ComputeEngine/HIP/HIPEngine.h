#pragma once

#ifdef KTT_API_HIP

#include <map>
#include <memory>
#include <string>
#include <vector>

#include <Api/ComputeApiInitializer.h>
#include <Api/Configuration/PreciseMeasurementParameters.h>
#include <ComputeEngine/ComputeEngine.h>
#include <Utility/IdGenerator.h>
#include <Utility/LruCache.h>

#include "HIPKernel.h"
#include "HIPStream.h"
#include "../../KttTypes.h"
#include "Actions/HIPTransferAction.h"


namespace ktt
{
class HIPEngine : public ComputeEngine
{
public:
    explicit HIPEngine(const DeviceIndex deviceIndex, const uint32_t queueCount);
    explicit HIPEngine(const ComputeApiInitializer& initializer, std::vector<QueueId>& assignedQueueIds);
    ~HIPEngine() override;

    // Kernel methods
    ComputeActionId RunKernelAsync(const KernelComputeData& data, const QueueId queueId, const bool powerMeasurementAllowed = true,
        const std::optional<PreciseMeasurementParameters>& preciseParams = std::nullopt) override;
    ComputationResult WaitForComputeAction(const ComputeActionId id) override;
    void ClearData(const KernelComputeId& id) override;
    void ClearKernelData(const std::string& kernelName) override;

    // Profiling methods
    ComputationResult RunKernelWithProfiling(const KernelComputeData& data, const QueueId queueId,
        const std::optional<PreciseMeasurementParameters>& preciseParams = std::nullopt) override;
    void SetProfilingCounters(const std::vector<std::string>& counters) override;
    bool IsProfilingSessionActive(const KernelComputeId& id) override;
    uint64_t GetRemainingProfilingRuns(const KernelComputeId& id) override;
    bool HasAccurateRemainingProfilingRuns() const override;
    bool SupportsMultiInstanceProfiling() const override;

    bool IsProfilingActive() const override;
    void SetProfiling(const bool profiling) override;

    // Buffer methods
    TransferActionId UpdateArgument(KernelArgument& kernelArgument, const QueueId queueId, const void* data = nullptr,
        const size_t dataSize = 0) override;
    TransferActionId DownloadArgument(const ArgumentId& id, const QueueId queueId, void* destination,
        const size_t dataSize) override;
    TransferActionId CopyArgument(const ArgumentId& destination, const QueueId queueId, const ArgumentId& source,
        const size_t dataSize) override;
    TransferResult WaitForTransferAction(const TransferActionId id) override;
    void ResizeArgument(const ArgumentId& id, const size_t newSize, const bool preserveData) override;
    void GetUnifiedMemoryBufferHandle(const ArgumentId& id, UnifiedBufferMemory& handle) override;
    void AddCustomBuffer(KernelArgument& kernelArgument, ComputeBuffer buffer) override;
    void ClearBuffer(const ArgumentId& id) override;
    void ClearBuffers() override;
    bool HasBuffer(const ArgumentId& id) override;
    void ZeroBuffer(const ArgumentId& id, const QueueId queueId) override;

    // Queue methods
    QueueId AddComputeQueue(ComputeQueue queue) override;
    void RemoveComputeQueue(const QueueId id) override;
    QueueId GetDefaultQueue() const override;
    std::vector<QueueId> GetAllQueues() const override;
    void SynchronizeQueue(const QueueId queueId) override;
    void SynchronizeQueues() override;
    void SynchronizeDevice() override;

    // Information retrieval methods
    std::vector<PlatformInfo> GetPlatformInfo() const override;
    std::vector<DeviceInfo> GetDeviceInfo(const PlatformIndex platformIndex) const override;
    PlatformInfo GetCurrentPlatformInfo() const override;
    DeviceInfo GetCurrentDeviceInfo() const override;
    ComputeApi GetComputeApi() const override;
    GlobalSizeType GetGlobalSizeType() const override;

    // Utility methods
    // GetCompilerOptions(), AddCompilerOptions() and Sanitize() use the ComputeEngine base implementations.
    void SetCompilerOptions(const std::string& options, const bool overrideDefault = false) override;
    void SetGlobalSizeType(const GlobalSizeType type) override;
    void SetAutomaticGlobalSizeCorrection(const bool flag) override;
    void SetKernelCacheCapacity(const uint64_t capacity) override;
    void ClearKernelCache() override;
    void EnsureThreadContext() override;
    void SetCompiler(const std::string& compiler) override;

private:
    DeviceIndex m_DeviceIndex;
    DeviceInfo m_DeviceInfo;
    LruCache<KernelComputeId, std::shared_ptr<HIPKernel>> m_KernelCache;
    size_t m_L2CacheSize;
    size_t  m_defaultStackSize;

    IdGenerator<QueueId> m_QueueIdGenerator;
    IdGenerator<ComputeActionId> m_ComputeIdGenerator;
    IdGenerator<TransferActionId> m_TransferIdGenerator;

    std::map<QueueId, std::unique_ptr<HIPStream>> m_Streams;
    std::map<ComputeActionId, std::unique_ptr<HIPComputeAction>> m_ComputeActions;
    std::map<TransferActionId, std::unique_ptr<HIPTransferAction>> m_TransferActions;

/*
    std::map<ArgumentId, std::unique_ptr<HIPBuffer>> m_Buffers;
*/
    std::shared_ptr<HIPKernel> LoadKernel(const KernelComputeData& data);
    std::vector<void*> GetKernelArguments(const std::vector<KernelArgument*>& arguments);
    void ClearStreamActions(const QueueId id);

};

} // namespace ktt
#endif // KTT_API_HIP
