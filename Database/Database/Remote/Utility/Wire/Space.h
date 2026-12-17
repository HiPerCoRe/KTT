#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include <Database/Remote/Utility/Wire/Common.h>
#include <Database/Remote/Utility/Wire/Device.h>
#include <Database/Utility/Uuid.h>

namespace ktt::db::wire
{

/** @struct FindSpaceResponse
 * The response of GET /kernel/{kernel_fingerprint}/space.
 */
struct FindSpaceResponse
{
    /// The server's id of the space, used in the paths .../space/{id}/run and .../space/{id}/result.
    int64_t spaceId{};
};

/** @struct SpaceRun
 * A run of a space with what GetBestResults' predicates need.
 */
struct SpaceRun
{
    uuid runId{};
    DeviceInfo device;
    std::optional<std::string> inputData; ///< The value of the run's input ("input_data": string | null).
};

/** @struct SpaceRunsResponse
 * One page of GET /kernel/{kernel_fingerprint}/space/{id}/run.
 */
struct SpaceRunsResponse
{
    std::vector<SpaceRun> runs;
};

void from_json(const json &source, FindSpaceResponse &response);
void from_json(const json &source, SpaceRun &run);
void from_json(const json &source, SpaceRunsResponse &response);

} // namespace ktt::db::wire
