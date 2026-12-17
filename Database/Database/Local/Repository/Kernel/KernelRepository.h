#pragma once

#include <cstddef>
#include <optional>
#include <sqlite3.h>
#include <string>

#include <ComputeEngine/ComputeApi.h>
#include <Database/IDatabase.h>

namespace ktt::db
{

/** @struct Kernel
 * Represents a tuned kernel, identified by the fingerprint of its source code.
 */
struct Kernel
{
    std::optional<size_t> id; ///< Unique database identifier.
    size_t kernelFingerprint{}; ///< Hash fingerprint of the kernel's source code.
    std::optional<std::string> name; ///< Human-readable name, set only when the kernel is first created.
    size_t benchmarkId{}; ///< Reference to tuning_benchmark, set only when the kernel is first created.
};

/** @class KernelRepository
 * Data access layer for tuning kernels in the database.
 * Manages kernels by their kernel fingerprints, links them to benchmarks and retrieves statistics about them.
 */
class KernelRepository
{
public:
    /** @fn static std::optional<Kernel> GetKernel(sqlite3* connection, size_t kernelFingerprint)
     * Retrieves a kernel by its kernel fingerprint.
     * @param connection SQLite database connection.
     * @param kernelFingerprint The kernel fingerprint to search for.
     * @return Optional Kernel with populated id field, or std::nullopt if not found.
     * @throw KttException If the query fails.
     */
    static std::optional<Kernel> GetKernel(sqlite3* connection, size_t kernelFingerprint);

    /** @fn static Kernel CreateKernel(sqlite3* connection, const Kernel& kernel)
     * Creates a new kernel record in the database. The benchmark must exist.
     * @param connection SQLite database connection.
     * @param kernel Kernel information to insert (id field is ignored).
     * @return Kernel struct with populated id field.
     * @throw KttException If the insertion fails.
     */
    static Kernel CreateKernel(sqlite3* connection, const Kernel& kernel);

    /** @fn static Kernel GetOrCreateKernel(sqlite3* connection, size_t kernelFingerprint,
     * const std::optional<std::string>& kernelName, const std::string& benchmarkName, ComputeApi computeApi)
     * Gets the kernel with the given kernel fingerprint, or creates it if there is none. The names are applied only
     * when the kernel is created: then the benchmark is looked up by its name and created if needed, and the kernel is
     * named kernelName, or after computeApi (GetComputeApiDisplayName) when kernelName is std::nullopt. An existing
     * kernel keeps its name and benchmark, and no benchmark is created for it.
     * @param connection SQLite database connection.
     * @param kernelFingerprint The kernel fingerprint of the kernel.
     * @param kernelName Name of a new kernel; std::nullopt names it after computeApi.
     * @param benchmarkName Name of the benchmark of a new kernel.
     * @param computeApi Compute API whose display name a new kernel without kernelName gets.
     * @return Kernel struct with populated id field.
     * @throw KttException If the operation fails.
     */
    static Kernel GetOrCreateKernel(sqlite3* connection, size_t kernelFingerprint,
        const std::optional<std::string>& kernelName, const std::string& benchmarkName, ComputeApi computeApi);

    /** @fn static std::optional<KernelStats> GetStatsForKernel(sqlite3* connection, size_t kernelFingerprint)
     * Retrieves statistics for a kernel.
     * Computes counts of tuning spaces, devices, runs, and results associated with a kernel, together with its name
     * and the name of its benchmark.
     * @param connection SQLite database connection.
     * @param kernelFingerprint The kernel fingerprint of the kernel to get statistics for.
     * @return Optional KernelStats, or std::nullopt if the kernel is not found.
     * @throw KttException If the query fails.
     */
    static std::optional<KernelStats> GetStatsForKernel(sqlite3* connection, size_t kernelFingerprint);
};

} // namespace ktt::db
