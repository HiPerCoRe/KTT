#include <cstdint>

#include <Database/Remote/Utility/Wire/KernelStats.h>

namespace ktt::db::wire
{

namespace
{

// A required count field. Throws KttException when it is negative, and a JSON exception when it is missing or not an
// integer.
size_t CountFromJson(const json &source, const char *key)
{
    const auto count = source.at(key).get<int64_t>();

    if (count < 0)
        throw KttException(std::string("\"") + key + "\" in the response is negative");

    return static_cast<size_t>(count);
}

} // namespace

KernelStats KernelStatsResponse::ToKernelStats() const
{
    KernelStats stats;
    stats.spaceCount = spaceCount;
    stats.deviceCount = deviceCount;
    stats.runCount = runCount;
    stats.resultCount = resultCount;
    stats.name = kernelName;
    stats.benchmarkName = benchmarkName;
    return stats;
}

void from_json(const json &source, KernelStatsResponse &response)
{
    response.spaceCount = CountFromJson(source, "space_count");
    response.deviceCount = CountFromJson(source, "device_count");
    response.runCount = CountFromJson(source, "run_count");
    response.resultCount = CountFromJson(source, "result_count");
    response.benchmarkName = source.at("benchmark_name").get<std::string>();
    response.kernelName = OptionalFromJson<std::string>(source, "kernel_name");
}

} // namespace ktt::db::wire
