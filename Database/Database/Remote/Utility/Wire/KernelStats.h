#pragma once

#include <cstddef>
#include <optional>
#include <string>

#include <Database/IDatabase.h>
#include <Database/Remote/Utility/Wire/Common.h>

namespace ktt::db::wire
{

/** @struct KernelStatsResponse
 * The response of GET /kernel/{source_fingerprint}/stats (KernelStatsResponse in ktt_db.json). The names are the ones
 * in the API key's realm (the first realm in sorted order when the key sees several).
 */
struct KernelStatsResponse
{
    size_t spaceCount{};
    size_t deviceCount{};
    size_t runCount{};
    size_t resultCount{};
    std::string benchmarkName;
    std::optional<std::string> kernelName;

    /** @fn KernelStats ToKernelStats() const
     * The statistics with the kernel's and its benchmark's name.
     */
    KernelStats ToKernelStats() const;
};

void from_json(const json &source, KernelStatsResponse &response);

} // namespace ktt::db::wire
