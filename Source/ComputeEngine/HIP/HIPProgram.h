#pragma once

#ifdef KTT_API_HIP

#include <string>
#include <vector>
#include <hip/hiprtc.h>

namespace ktt
{

class HIPKernel;
class KernelArgument;

class HIPProgram
{
public:
    explicit HIPProgram(const std::string& name, const std::string& source, const std::vector<KernelArgument*>& symbolArguments = {});
    ~HIPProgram();

    void Build(const std::string& compilerOptions) const;
    void InitializeSymbolData(HIPKernel& kernel) const;

    const std::string& GetSource() const;
    std::string GetLoweredName() const;
    hiprtcProgram GetProgram() const;
    std::string GetCode() const;

private:
    std::string m_Name;
    std::string m_Source;
    std::vector<KernelArgument*> m_SymbolArguments;
    hiprtcProgram m_Program;

    std::string GetBuildInfo() const;
};

}

#endif // KTT_API_HIP
