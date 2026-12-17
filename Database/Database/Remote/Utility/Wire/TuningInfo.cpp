#include <Database/Remote/Utility/Wire/TuningInfo.h>

namespace ktt::db::wire
{

TunerInfo TunerInfo::From(const db::TunerInfo &tuner)
{
    return TunerInfo{tuner.name, tuner.version};
}

TuningSpaceInfo TuningSpaceInfo::From(const db::TuningSpaceInfo &space)
{
    TuningSpaceInfo result;
    result.kernelFingerprint = space.kernelFingerprint;
    result.parameterFingerprint = space.parameterFingerprint;
    result.spaceFingerprint = space.spaceFingerprint;
    result.kernelName = space.kernelName;
    result.benchmarkName = space.benchmarkName;
    result.spaceName = space.spaceName;
    return result;
}

TuningInfo TuningInfo::From(const db::TuningInfo &info)
{
    TuningInfo result;
    result.device = DeviceInfo::From(info.device);
    result.tuner = TunerInfo::From(info.tuner);
    result.inputData = info.inputData;
    result.spaceInfo = TuningSpaceInfo::From(info.spaceInfo);
    return result;
}

void to_json(json &target, const TunerInfo &tuner)
{
    target = json{{"name", tuner.name}, {"version", tuner.version}};
}

void to_json(json &target, const TuningSpaceInfo &space)
{
    target = json{
        {"kernel_fingerprint", FingerprintToString(space.kernelFingerprint)},
        {"parameter_fingerprint", FingerprintToString(space.parameterFingerprint)},
        {"space_fingerprint", FingerprintToString(space.spaceFingerprint)},
        {"kernel_name", OptionalToJson(space.kernelName)},
        // Null when empty: a lookup ignores the benchmark, and a save has already rejected an empty one.
        {"benchmark_name", space.benchmarkName.empty() ? json(nullptr) : json(space.benchmarkName)},
        {"space_name", OptionalToJson(space.spaceName)}};
}

void to_json(json &target, const TuningInfo &info)
{
    target = json{
        {"device", info.device},
        {"tuner", info.tuner},
        {"input_data", OptionalToJson(info.inputData)},
        {"space_info", info.spaceInfo}};
}

} // namespace ktt::db::wire
