// KTT tutorial demonstrating how simulated tuning can be used to speed up
// searcher development and how it can help ensure deterministic behavior.
// Users are recommended to start with KTT Introductory guide
// at https://github.com/HiPerCoRe/KTT/blob/master/OnboardingGuide.md
// before reading the tutorial's code.

#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include <Ktt.h>

#if defined(_MSC_VER)
const std::string kernelPrefix = "";
#else
const std::string kernelPrefix = "../";
#endif

int main(int argc, char** argv)
{
    /******************************************************
        Beginning of code identical to KernelTuning
    ******************************************************/
    ktt::PlatformIndex platformIndex = 0;
    ktt::DeviceIndex deviceIndex = 0;
    std::string kernelFile = kernelPrefix + KTT_TUTORIAL_KERNEL_FILE;

    if (argc >= 2)
    {
        platformIndex = std::stoul(std::string(argv[1]));

        if (argc >= 3)
        {
            deviceIndex = std::stoul(std::string(argv[2]));

            if (argc >= 4)
            {
                kernelFile = std::string(argv[3]);
            }
        }
    }

    const size_t numberOfElements = 1024 * 1024;
    const ktt::DimensionVector ndRangeDimensions(numberOfElements);
    const ktt::DimensionVector workGroupDimensions;
    
    std::vector<float> a(numberOfElements);
    std::vector<float> b(numberOfElements);
    std::vector<float> result(numberOfElements, 0.0f);
    const float scalarValue = 3.0f;

    for (size_t i = 0; i < numberOfElements; ++i)
    {
        a[i] = static_cast<float>(i);
        b[i] = static_cast<float>(i + 1);
    }

    ktt::Tuner tuner(platformIndex, deviceIndex, ktt::ComputeApi::OpenCL);

    const ktt::KernelDefinitionId definition = tuner.AddKernelDefinitionFromFile("vectorAddition", kernelFile, ndRangeDimensions,
        workGroupDimensions);
    
    const ktt::ArgumentId aId = tuner.AddArgumentVector(a, ktt::ArgumentAccessType::ReadOnly);
    const ktt::ArgumentId bId = tuner.AddArgumentVector(b, ktt::ArgumentAccessType::ReadOnly);
    const ktt::ArgumentId resultId = tuner.AddArgumentVector(result, ktt::ArgumentAccessType::WriteOnly);
    const ktt::ArgumentId scalarId = tuner.AddArgumentScalar(scalarValue);
    tuner.SetArguments(definition, {aId, bId, resultId, scalarId});

    const ktt::KernelId kernel = tuner.CreateSimpleKernel("Addition", definition);

    tuner.SetReferenceComputation(resultId, [&a, &b, &scalarValue](void* buffer)
    {
        float* resultArray = static_cast<float*>(buffer);

        for (size_t i = 0; i < a.size(); ++i)
        {
            resultArray[i] = a[i] + b[i] + scalarValue;
        }
    });

    tuner.AddParameter(kernel, "multiply_work_group_size", std::vector<uint64_t>{32, 64, 128, 256});

    tuner.AddThreadModifier(kernel, {definition}, ktt::ModifierType::Local, ktt::ModifierDimension::X, "multiply_work_group_size",
        ktt::ModifierAction::Multiply);

    tuner.SetTimeUnit(ktt::TimeUnit::Microseconds);
    /******************************************************
        End of identical code
    ******************************************************/

    const std::filesystem::path kernelPath(kernelFile);              // Take the directory of kernel to find the results file.
    const std::vector<ktt::KernelResult> results = tuner.LoadResults(kernelPath.parent_path() / "TuningOutput", 
        ktt::OutputFormat::JSON); // Note that file extension is not needed. KTT infers it from OutputFormat.

    // SimulateTuning does not run any kernels, and instead supplies the durations loaded from prior results.
    // All configurations should be explored in these prior results (typically done by calling Tuner::Tune(...) with a deterministic
    // searcher and no stop condition and then saving the results -- the results used here were taken from a KernelTuning run).
    // This is mainly useful when developing new searchers, to observe how well it traverses the search space and
    // iterate through different versions without too much waiting.

    // It is possible to set the RNG seed for this searcher, which, together with the static dataset for simulated tuning,
    // makes sure that the searcher behaves deterministically no matter the algorithm used.
    // Seeding must be done before the configuration space is generated, for details see documentation for Searcher::SetSeed.
    // The seed is set either through the constructor or through a setter method.
    std::unique_ptr<ktt::Searcher> searcher = std::make_unique<ktt::RandomSearcher>(42);
    searcher->SetSeed(43);
    tuner.SetSearcher(kernel, std::move(searcher));
    const std::vector<ktt::KernelResult> new_results = tuner.SimulateTuning(kernel, results);

    tuner.SaveResults(new_results, "TuningOutput", ktt::OutputFormat::JSON);

    return 0;
}
