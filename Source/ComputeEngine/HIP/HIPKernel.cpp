#ifdef KTT_API_HIP

#include "HIPKernel.h"

#include "HIPStream.h"
#include "HIPUtility.h"
#include "Actions/HIPComputeAction.h"
#include "ComputeEngine/EngineConfiguration.h"
#include "Utility/ErrorHandling/Assert.h"
#include "Utility/Logger/Logger.h"

namespace ktt
{

HIPKernel::HIPKernel(IdGenerator<ComputeActionId>& generator, const EngineConfiguration& configuration, const std::string& name,
    const std::string& source, const std::string& templatedName, const std::vector<KernelArgument*>& symbolArguments) :
    m_Name(name),
    m_Generator(generator),
    m_Configuration(configuration)
{
    Logger::LogDebug("Initializing HIP kernel with name " + name);

    const auto& programName = templatedName.empty() ? name : templatedName;
    m_Program = std::make_unique<HIPProgram>(programName, source, symbolArguments);
    m_Program->Build(m_Configuration.GetCompilerOptions());

    CheckError(hipModuleLoadData(&m_Module, m_Program->GetCode().data()), "hipModuleLoadData");

    const std::string loweredName = m_Program->GetLoweredName();
    CheckError(hipModuleGetFunction(&m_Kernel, m_Module, loweredName.c_str()), "hipKernelGetFunction");

    // m_Program->InitializeSymbolData(*this);
}

std::unique_ptr<HIPComputeAction> HIPKernel::Launch(const HIPStream& stream, const DimensionVector& globalSize,
    const DimensionVector& localSize, const std::vector<HIPDevice*>& arguments, const size_t sharedMemorySize)
{
    std::vector<void*> kernelArguments;

    for (const auto argument : arguments)
    {
        kernelArguments.push_back(argument);
    }

    const DimensionVector adjustedSize = AdjustGlobalSize(globalSize, localSize);
    const auto id = m_Generator.GenerateId();
    auto action = std::make_unique<HIPComputeAction>(id, stream.GetId(), shared_from_this(), localSize, adjustedSize);
}

hipFunction_t HIPKernel::GetKernel() const
{
    return m_Kernel;
}

hipModule_t HIPKernel::GetModule() const
{
    return m_Module;
}

std::string HIPKernel::GetName() const
{
    return m_Name;
}

DimensionVector HIPKernel::AdjustGlobalSize(const DimensionVector& globalSize, const DimensionVector& localSize) const
{
    DimensionVector result = globalSize;

    if (m_Configuration.GetGlobalSizeCorrection())
    {
        if (m_Configuration.GetGlobalSizeType() == GlobalSizeType::OpenCL)
        {
            result.RoundUp(localSize);
        }
        else
        {
            Logger::LogWarning("Global size correction has no effect if global size type is not set to OpenCL");
        }
    }

    switch (m_Configuration.GetGlobalSizeType())
    {
    case GlobalSizeType::OpenCL:
        result.Divide(localSize);
        break;
    case GlobalSizeType::HIP:
    case GlobalSizeType::CUDA:
    case GlobalSizeType::Vulkan:
        // do nothing
        break;
    default:
        KttError("Unhandled global size type value");
        break;
    }

    return result;
}

}

#endif // KTT_API_HIP

