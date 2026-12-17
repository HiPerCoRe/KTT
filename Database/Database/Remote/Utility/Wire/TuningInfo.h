#pragma once

#include <cstddef>
#include <optional>
#include <string>

#include <Api/Info/DatabaseTuningInfo.h>
#include <Database/Remote/Utility/Wire/Common.h>
#include <Database/Remote/Utility/Wire/Device.h>

namespace ktt::db::wire
{

/** @struct TunerInfo
 * The tuner that produced a run.
 */
struct TunerInfo
{
    std::string name;
    std::string version;

    /** @fn static TunerInfo From(const db::TunerInfo& tuner)
     * Copies the name and version.
     */
    static TunerInfo From(const db::TunerInfo &tuner);
};

/** @struct TuningSpaceInfo
 * The fingerprints and names of a tuning space. The fingerprints are sent as decimal strings (FingerprintToString).
 * benchmark_name is null when empty (the server requires it on a save, which ValidateTuningInfoForSave has already
 * checked, and ignores it on lookups); kernel_name and space_name are null when unset.
 */
struct TuningSpaceInfo
{
    size_t kernelFingerprint{};
    size_t parameterFingerprint{};
    size_t spaceFingerprint{};
    std::optional<std::string> kernelName;
    std::string benchmarkName;
    std::optional<std::string> spaceName;

    /** @fn static TuningSpaceInfo From(const db::TuningSpaceInfo& space)
     * Copies the fingerprints and names; the conversions described above happen in to_json.
     */
    static TuningSpaceInfo From(const db::TuningSpaceInfo &space);
};

/** @struct TuningInfo
 * What identifies a run: sent with POST /run and POST /result/best.
 */
struct TuningInfo
{
    DeviceInfo device;
    TunerInfo tuner;
    /// The run's input data configuration, sent as "input_data"; null when the run has none.
    std::optional<std::string> inputData;
    TuningSpaceInfo spaceInfo;

    /** @fn static TuningInfo From(const db::TuningInfo& info)
     * Converts each part with the From of its wire type.
     */
    static TuningInfo From(const db::TuningInfo &info);
};

void to_json(json &target, const TunerInfo &tuner);
void to_json(json &target, const TuningSpaceInfo &space);
void to_json(json &target, const TuningInfo &info);

} // namespace ktt::db::wire
