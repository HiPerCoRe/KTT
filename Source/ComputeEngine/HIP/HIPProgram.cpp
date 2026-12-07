#ifdef KTT_API_HIP
#include <string>
#include <vector>

#include "HIPProgram.h"

#include <sstream>
#include <hip/hiprtc.h>

#include "HIPKernel.h"
#include "HIPUtility.h"
#include "KernelArgument/KernelArgument.h"
#include "Utility/StringUtility.h"
#include "Utility/Logger/Logger.h"

namespace ktt
{

HIPProgram::HIPProgram(const std::string& name, const std::string& source, const std::vector<KernelArgument*>& arguments) :
    m_Name(name),
    m_Source(source),
    m_SymbolArguments(arguments)
{
    CheckError(hiprtcCreateProgram(&m_Program, source.data(), nullptr, 0, nullptr, nullptr), "hiprtcCreateProgram");
}

HIPProgram::~HIPProgram()
{
    CheckError(hiprtcDestroyProgram(&m_Program), "hiprtcDestroyProgram");
}

void HIPProgram::Build(const std::string& compilerOptions) const
{
    const std::string logCompilerOptions = compilerOptions.empty() ? "empty" : compilerOptions;
    Logger::LogDebug("Building HIP program with name " + m_Name + " and options: " + logCompilerOptions);

    CheckError(hiprtcAddNameExpression(m_Program, m_Name.c_str()), "hiprtcAddNameExpression");

    for (const auto* argument : m_SymbolArguments)
    {
        CheckError(hiprtcAddNameExpression(m_Program, argument->GetSymbolName().c_str()), "hiprtcAddNameExpression");
    }

    std::vector<std::string> individualOptions;  // necessary to store the c_str() contents
    std::vector<const char*> individualOptionsChar;  // just pointers, does not store anything

    if (!compilerOptions.empty())
    {
        std::istringstream optionStream(compilerOptions);
        std::string word;

        while (optionStream >> word)
        {
            individualOptions.push_back(word);
        }

        individualOptionsChar.reserve(individualOptions.size());

        for (const auto& option : individualOptions)
        {
            individualOptionsChar.push_back(option.c_str());
        }
    }

    const hiprtcResult result = hiprtcCompileProgram(m_Program, static_cast<int>(individualOptionsChar.size()),
        individualOptionsChar.data());
    CheckError(result, "hiprtcCompileProgram", GetBuildInfo());

    const std::string buildInfo = GetBuildInfo();
}

void HIPProgram::InitializeSymbolData(const HIPKernel kernel) const
{
    for (const auto* argument : m_SymbolArguments)
    {
        const char* symbolName;
        CheckError(hiprtcGetLoweredName(m_Program, argument->GetSymbolName().c_str(), &symbolName), "hiprtcGetLoweredName");

        hipDeviceptr_t symbolAddress;
        CheckError(hipModuleGetGlobal(&symbolAddress, nullptr, kernel.GetModule(), symbolName), "hiprtcGetGlobal");
        CheckError(hipMemcpyHtoD(symbolAddress, argument->GetData(), argument->GetDataSize()), "hipMemcpyHtoD");
    }
}


const std::string& HIPProgram::GetSource() const
{
    return m_Source;
}

std::string HIPProgram::GetLoweredName() const
{
    const char* loweredName;
    CheckError(hiprtcGetLoweredName(m_Program, m_Name.c_str(), &loweredName), "hiprtcGetLoweredName");
    return std::string(loweredName);
}

hiprtcProgram HIPProgram::GetProgram() const
{
    return m_Program;
}

// similar to GetPtxSource in CudaProgram
std::string HIPProgram::GetCode() const
{
    size_t size;
    CheckError(hiprtcGetCodeSize(m_Program, &size), "hiprtcGetCodeSize");

    std::string result(size, '\0');
    CheckError(hiprtcGetCode(m_Program, result.data()), "hiprtcGetCode");

    RemoveTrailingZero(result);
    return result;
}

std::string HIPProgram::GetBuildInfo() const
{
    size_t infoSize;
    CheckError(hiprtcGetProgramLogSize(m_Program, &infoSize), "hiprtcGetProgramLogSize");

    std::string infoString(infoSize, '\0');
    CheckError(hiprtcGetProgramLog(m_Program, infoString.data()), "hiprtcGetProgramLog");

    RemoveTrailingZero(infoString);
    return infoString;
}

}

#endif // KTT_API_HIP
