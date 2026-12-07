#pragma once

#ifdef KTT_API_HIP

#include <memory>
#include <vector>
#include <hip/hip_runtime.h>

#include "HIPDevice.h"
#include "HIPProgram.h"
#include "KttTypes.h"
#include "Utility/IdGenerator.h"

namespace ktt
{

class HIPComputeAction;
class HIPStream;
class EngineConfiguration;
class KernelArgument;
struct KernelCompilationData;

class HIPKernel : public std::enable_shared_from_this<HIPKernel>
{
public:
    explicit HIPKernel(IdGenerator<ComputeActionId>& generator, const EngineConfiguration& configuration, const std::string& name,
        const std::string& source, const std::string& templatedName = "", const std::vector<KernelArgument*>& symbolArguments = {});
    ~HIPKernel();

    std::unique_ptr<HIPComputeAction> Launch(const HIPStream& stream, const DimensionVector& globalSize,
        const DimensionVector& localSize, const std::vector<HIPDevice*>& arguments, const size_t sharedMemorySize);

    hipFunction_t GetKernel() const;
    hipModule_t GetModule() const;
    std::string GetName() const;

private:
    std::string m_Name;
    std::unique_ptr<HIPProgram> m_Program;
    IdGenerator<ComputeActionId> m_Generator;
    const EngineConfiguration& m_Configuration;
    hipFunction_t m_Kernel;
    hipModule_t m_Module;

    DimensionVector AdjustGlobalSize(const DimensionVector& globalSize, const DimensionVector& localSize) const;
};


}

#endif // KTT_API_HIP
