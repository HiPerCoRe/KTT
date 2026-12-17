#pragma once
#include <KttPlatform.h>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <vector>

#include <Api/Info/DatabaseTuningInfo.h>
#include <Api/Output/KernelResult.h>
#include <Output/OutputFormat.h>

namespace ktt::db
{

/** @struct GetBestResultsQuery
 * Query for IDatabase::GetBestResults: the tuning problem, optional device and input-data predicates, and a limit.
 */
struct GetBestResultsQuery
{
    const TuningSpaceInfo &source; ///< Source and space fingerprints of the tuning problem; the names are not used.
    std::optional<std::function<bool(const DeviceInfo &)>> devicePredicate; ///< Keeps only runs on matching devices.
    std::optional<std::function<bool(const std::string &)>> inputPredicate; ///< Keeps only runs with matching input data.
    uint32_t limit{50}; ///< Maximum number of results returned.
};

/** @struct KernelStats
 * Holds aggregate statistics for a tuned kernel, together with its name and the name of its benchmark.
 */
struct KernelStats
{
    size_t spaceCount{}; ///< Number of tuning spaces for the kernel.
    size_t deviceCount{}; ///< Number of distinct device models (name, vendor and type) used with the kernel; one model seen with several drivers or compute APIs counts once.
    size_t runCount{}; ///< Total number of tuning runs for the kernel.
    size_t resultCount{}; ///< Total number of kernel results for the kernel.
    std::optional<std::string> name{}; ///< Name of the kernel: the one given when it was created, or its compute API's name (e.g. "CUDA"). std::nullopt only when the store returns none.
    std::string benchmarkName{}; ///< Name of the benchmark the kernel belongs to.
};

/** @struct SaveOptions
 * Options controlling how kernel results are serialized when saved.
 */
struct SaveOptions
{
    ktt::OutputFormat format{ktt::OutputFormat::JSON}; ///< Output format used to serialize stored results.
    int indent{2}; ///< Indentation level applied to JSON output (ignored for XML).
};

/** @class IDatabase
 * Common interface of the tuning result stores: the local SQLite Database and, when KTT is built with
 * --remote-database, the server-backed RemoteDatabase. Code that takes a const IDatabase& works with either.
 * Failures of the operations throw KttException, with two exceptions in the local Database: its constructors throw
 * std::runtime_error when the file cannot be opened or was written with an older schema version, and a stored JSON
 * result that cannot be parsed throws the exception of nlohmann::json.
 * Default arguments of virtual functions bind to the static type of the call, so every implementation uses the same
 * defaults as this interface (SaveOptions{} and a limit of 50).
 * Operations that exist on one implementation only, such as Database::SyncFrom, are not part of the interface.
 */
class KTT_API IDatabase
{
public:
    /** @fn virtual ~IDatabase()
     * Virtual destructor, so that an implementation can be destroyed through an IDatabase pointer.
     */
    virtual ~IDatabase() = default;

    /** @fn virtual void SaveResults(const TuningInfo& source, std::vector<KernelResult> results, SaveOptions options = {}) const
     * Saves the kernel results of one tuning run for the tuning problem and device described by source.
     * @param source The TuningInfo containing kernel fingerprint, space info, device info, and input data. Its
     *        spaceInfo.benchmarkName must not be empty.
     * @param results Vector of KernelResult objects containing execution data to be stored.
     * @param options Output format and JSON indentation used to serialize the results.
     */
    virtual void SaveResults(const TuningInfo &source, std::vector<KernelResult> results,
        SaveOptions options = {}) const = 0;

    /** @fn virtual std::optional<std::vector<KernelResult>> SimpleGetBestResults(const TuningInfo& source,
     * uint32_t limit = 50) const
     * Retrieves the best (fastest) stored results for the tuning problem on a matching device.
     * @param source The TuningInfo containing kernel fingerprint, space info, and device info to search for. Its
     *        spaceInfo.benchmarkName is ignored and may be empty.
     * @param limit Maximum number of results to return. Default is 50. A limit of 0 returns an empty list without
     *        looking the tuning problem up.
     * @return Results ordered by the stored kernel duration, fastest first; an empty list when the tuning problem is
     *         stored but has no result on a matching device; std::nullopt when the kernel or its tuning space is not
     *         stored, i.e. the tuning problem does not exist yet.
     */
    virtual std::optional<std::vector<KernelResult>> SimpleGetBestResults(const TuningInfo &source,
        uint32_t limit = 50) const = 0;

    /** @fn virtual std::optional<std::vector<KernelResult>> GetBestResults(const GetBestResultsQuery& query) const
     * Retrieves the best stored results of the runs selected by the query's device and input-data predicates.
     * @param query Source info, optional device and input-data predicates, and a result limit. A limit of 0 returns an
     *        empty list without looking the tuning problem up.
     * @return Results ordered by the stored kernel duration, fastest first, limited to query.limit; an empty list when
     *         the tuning problem is stored but no run passes the predicates; std::nullopt when the kernel or its tuning
     *         space is not stored, i.e. the tuning problem does not exist yet.
     */
    virtual std::optional<std::vector<KernelResult>> GetBestResults(const GetBestResultsQuery &query) const = 0;

    /** @fn virtual std::optional<KernelStats> GetStatsForKernel(size_t kernelFingerprint) const
     * Retrieves aggregate statistics for a tuned kernel, together with its name and its benchmark's name.
     * @param kernelFingerprint The kernel fingerprint identifying the kernel (TuningSpaceInfo::kernelFingerprint).
     * @return The statistics, or std::nullopt if the kernel is not found.
     */
    virtual std::optional<KernelStats> GetStatsForKernel(size_t kernelFingerprint) const = 0;
};

} // namespace ktt::db
