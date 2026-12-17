#include <string>

#include <Database/Local/Repository/Benchmark/BenchmarkRepository.h>
#include <Database/Local/Repository/Kernel/KernelRepository.h>
#include <Database/Local/Utility/Statement.h>
#include <Database/Utility/ComputeApiName.h>

namespace ktt::db
{

Kernel KernelRepository::CreateKernel(sqlite3* connection, const Kernel& kernel)
{
    Statement statement(connection, R"(
        INSERT INTO tuning_kernel (kernel_fingerprint, name, benchmark_id)
        VALUES (?, ?, ?)
    )");

    // The fingerprint is stored as decimal text, because a size_t can exceed SQLite's signed 64-bit INTEGER.
    statement.BindText(1, std::to_string(kernel.kernelFingerprint));
    statement.BindOptionalText(2, kernel.name);
    statement.BindInt64(3, static_cast<int64_t>(kernel.benchmarkId));
    statement.Execute();

    Kernel created = kernel;
    created.id = static_cast<size_t>(sqlite3_last_insert_rowid(connection));
    return created;
}

std::optional<Kernel> KernelRepository::GetKernel(sqlite3* connection, const size_t kernelFingerprint)
{
    Statement statement(connection, R"(
        SELECT id, kernel_fingerprint, name, benchmark_id
        FROM tuning_kernel
        WHERE kernel_fingerprint = ?
        LIMIT 1
    )");

    statement.BindText(1, std::to_string(kernelFingerprint));

    if (!statement.Step())
        return std::nullopt;

    Kernel kernel;
    kernel.id = statement.GetSizeT(0);
    kernel.kernelFingerprint = static_cast<size_t>(std::stoull(statement.GetText(1)));
    kernel.name = statement.GetOptionalText(2);
    kernel.benchmarkId = statement.GetSizeT(3);
    return kernel;
}

Kernel KernelRepository::GetOrCreateKernel(sqlite3* connection, const size_t kernelFingerprint,
    const std::optional<std::string>& kernelName, const std::string& benchmarkName, const ComputeApi computeApi)
{
    if (auto existing = GetKernel(connection, kernelFingerprint))
        return *existing;

    // Only a new kernel gets the names, so no benchmark is created for a kernel that already exists.
    const auto benchmark = BenchmarkRepository::GetOrCreateBenchmark(connection, benchmarkName);

    Kernel kernel;
    kernel.kernelFingerprint = kernelFingerprint;
    kernel.name = kernelName.has_value() ? kernelName : GetComputeApiDisplayName(computeApi);
    kernel.benchmarkId = *benchmark.id;
    return CreateKernel(connection, kernel);
}

// One row of correlated subqueries over the kernel's spaces, runs and results. device_count counts distinct device
// models (device_info rows), so one model seen with several drivers or APIs counts once.
std::optional<KernelStats> KernelRepository::GetStatsForKernel(sqlite3* connection, const size_t kernelFingerprint)
{
    Statement statement(connection, R"(
        SELECT
            (SELECT COUNT(*) FROM tuning_space WHERE kernel_id = tuning_kernel.id) AS space_count,
            (SELECT COUNT(DISTINCT device.device_info_id)
                FROM tuning_run
                JOIN tuning_space ON tuning_space.id = tuning_run.space_id
                JOIN device ON device.id = tuning_run.device_id
                WHERE tuning_space.kernel_id = tuning_kernel.id) AS device_count,
            (SELECT COUNT(*)
                FROM tuning_run
                JOIN tuning_space ON tuning_space.id = tuning_run.space_id
                WHERE tuning_space.kernel_id = tuning_kernel.id) AS run_count,
            (SELECT COUNT(*)
                FROM tuning_result
                JOIN tuning_run ON tuning_run.id = tuning_result.run_id
                JOIN tuning_space ON tuning_space.id = tuning_run.space_id
                WHERE tuning_space.kernel_id = tuning_kernel.id) AS result_count,
            tuning_kernel.name AS name,
            tuning_benchmark.name AS benchmark_name
        FROM tuning_kernel
        JOIN tuning_benchmark ON tuning_benchmark.id = tuning_kernel.benchmark_id
        WHERE kernel_fingerprint = ?
        LIMIT 1
    )");

    statement.BindText(1, std::to_string(kernelFingerprint));

    if (!statement.Step())
        return std::nullopt;

    KernelStats stats{};
    stats.spaceCount = statement.GetSizeT(0);
    stats.deviceCount = statement.GetSizeT(1);
    stats.runCount = statement.GetSizeT(2);
    stats.resultCount = statement.GetSizeT(3);
    stats.name = statement.GetOptionalText(4);
    stats.benchmarkName = statement.GetText(5);
    return stats;
}

} // namespace ktt::db
