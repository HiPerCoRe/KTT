#pragma once

#include <cstdint>
#include <vector>

#include <Api/Output/KernelResult.h>
#include <Database/Remote/Utility/Wire/Common.h>
#include <Database/Remote/Utility/Wire/TuningInfo.h>
#include <Database/Utility/Uuid.h>
#include <Output/TimeConfiguration/TimeUnit.h>

namespace ktt::db::wire
{

/** @struct BestResultsRequest
 * The body of POST /result/best.
 */
struct BestResultsRequest
{
    TuningInfo tuningInfo;
    /// Maximum number of results; RemoteDatabase checks it against the server's maximum before sending.
    uint32_t limit{};
};

/** @struct RunResultsRequest
 * The body of POST /kernel/{kernel_fingerprint}/space/{id}/result: the best results of the given runs.
 */
struct RunResultsRequest
{
    /// Sent as UUID strings.
    std::vector<uuid> runIds;
    /// Maximum number of results in total; RemoteDatabase checks it against the server's maximum before sending.
    uint32_t limit{};
};

/** @struct ResultOut
 * A result read back. The payload stays JSON until ToKernelResult, which reads it in the format and time unit of its
 * run.
 */
struct ResultOut
{
    int64_t duration{}; ///< Kernel duration in nanoseconds, what the server orders by.
    OutputFormat outputFormat{OutputFormat::JSON};
    TimeUnit timeUnit{TimeUnit::Nanoseconds};
    json result; ///< The payload, always a JSON object.

    /** @fn KernelResult ToKernelResult() const
     * Deserializes the payload with ResultSerialization::DeserializeResult in outputFormat and timeUnit.
     */
    KernelResult ToKernelResult() const;
};

/** @struct ResultList
 * The response of POST /result/best and POST .../space/{id}/result, in the server's order.
 */
struct ResultList
{
    std::vector<ResultOut> results;
};

void to_json(json &target, const BestResultsRequest &request);
void to_json(json &target, const RunResultsRequest &request);
void from_json(const json &source, ResultOut &result);
void from_json(const json &source, ResultList &list);

} // namespace ktt::db::wire
