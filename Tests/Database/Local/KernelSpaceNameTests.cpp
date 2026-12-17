#include <catch.hpp>

#if defined(KTT_DATABASE)

// The benchmark, kernel and space names in the local Database. A kernel belongs to a benchmark, and its name and
// benchmark are set once, when the kernel is created; later saves and SyncFrom keep them. The file also covers the
// default kernel name (the compute API), the JSON form of KernelStats, and the refusal to open a file in the schema
// without benchmarks. Most tests use their own in-memory SQLite connection and check the rows with plain SQL.

#include <filesystem>
#include <optional>
#include <sqlite3.h>
#include <string>

#include <Database/Local/Database.h>
#include <Database/Local/Utility/JsonConverters.h>
#include <json.hpp>

#include "../DatabaseTestHelpers.h"

using namespace ktt::db::test;

namespace
{

// Opens a private in-memory SQLite connection. The Database adopts it without owning it, so the test can inspect
// the stored rows directly through the same connection.
struct InMemoryConnection
{
    sqlite3 *handle = nullptr;

    InMemoryConnection()
    {
        REQUIRE(sqlite3_open(":memory:", &handle) == SQLITE_OK);
    }

    ~InMemoryConnection()
    {
        sqlite3_close(handle);
    }
};

// Runs a query returning a single integer (e.g. a COUNT).
int64_t QueryInt(sqlite3 *connection, const std::string &sql)
{
    sqlite3_stmt *stmt = nullptr;
    sqlite3_prepare_v2(connection, sql.c_str(), -1, &stmt, nullptr);
    REQUIRE(sqlite3_step(stmt) == SQLITE_ROW);
    const int64_t value = sqlite3_column_int64(stmt, 0);
    sqlite3_finalize(stmt);
    return value;
}

// Runs a query returning a single text value, or std::nullopt when the column is NULL.
std::optional<std::string> QueryOptionalText(sqlite3 *connection, const std::string &sql)
{
    sqlite3_stmt *stmt = nullptr;
    sqlite3_prepare_v2(connection, sql.c_str(), -1, &stmt, nullptr);
    REQUIRE(sqlite3_step(stmt) == SQLITE_ROW);

    std::optional<std::string> value;
    if (sqlite3_column_type(stmt, 0) != SQLITE_NULL)
        value = reinterpret_cast<const char *>(sqlite3_column_text(stmt, 0));

    sqlite3_finalize(stmt);
    return value;
}

} // namespace

TEST_CASE("Database stores the benchmark, kernel and space name of a new run", "Database")
{
    InMemoryConnection connection;
    const ktt::db::Database db(connection.handle);

    auto tuningInfo = MakeTuningInfo();
    tuningInfo.spaceInfo.benchmarkName = "GEMM";
    tuningInfo.spaceInfo.kernelName = "My GEMM kernel";
    tuningInfo.spaceInfo.spaceName = "Default search space";

    db.SaveResults(tuningInfo, {MakeResult("simpleKernel", 64, 5 * Millisecond)});

    REQUIRE(QueryOptionalText(connection.handle, "SELECT name FROM tuning_benchmark") == "GEMM");
    REQUIRE(QueryOptionalText(connection.handle, "SELECT name FROM tuning_kernel") == "My GEMM kernel");
    REQUIRE(QueryOptionalText(connection.handle, "SELECT name FROM tuning_space") == "Default search space");
    REQUIRE(QueryInt(connection.handle,
        "SELECT COUNT(*) FROM tuning_kernel JOIN tuning_benchmark ON tuning_benchmark.id = tuning_kernel.benchmark_id "
        "WHERE tuning_benchmark.name = 'GEMM'") == 1);

    // The names are also exposed through the public statistics API.
    const auto stats = db.GetStatsForKernel(tuningInfo.spaceInfo.kernelFingerprint);
    REQUIRE(stats.has_value());
    REQUIRE(stats->name == "My GEMM kernel");
    REQUIRE(stats->benchmarkName == "GEMM");
}

TEST_CASE("Database names a kernel saved without a name after its compute API", "Database")
{
    struct Case
    {
        ktt::ComputeApi api;
        const char *name;
    };

    for (const auto &[api, name] : {Case{ktt::ComputeApi::Cpp, "C++"}, Case{ktt::ComputeApi::CUDA, "CUDA"},
             Case{ktt::ComputeApi::OpenCL, "OpenCL"}, Case{ktt::ComputeApi::Vulkan, "Vulkan"}})
    {
        INFO("expected name " << name);
        InMemoryConnection connection;
        const ktt::db::Database db(connection.handle);

        auto tuningInfo = MakeTuningInfo();
        tuningInfo.device.computeApi = api;

        // Each API needs its own device fields (see ValidateTuningInfo).
        if (api == ktt::ComputeApi::CUDA)
        {
            tuningInfo.device.cudaComputeCapabilityMajor = 8;
            tuningInfo.device.cudaComputeCapabilityMinor = 6;
        }
        else if (api == ktt::ComputeApi::OpenCL || api == ktt::ComputeApi::Vulkan)
        {
            tuningInfo.device.extensions = "";
        }

        db.SaveResults(tuningInfo, {MakeResult("simpleKernel", 64, 5 * Millisecond)});

        REQUIRE(QueryOptionalText(connection.handle, "SELECT name FROM tuning_kernel") == name);
        REQUIRE(db.GetStatsForKernel(tuningInfo.spaceInfo.kernelFingerprint).value().name == name);
        // The space name has no default.
        REQUIRE(QueryOptionalText(connection.handle, "SELECT name FROM tuning_space") == std::nullopt);
    }
}

TEST_CASE("Database keeps the original names when the kernel and space already exist", "Database")
{
    InMemoryConnection connection;
    const ktt::db::Database db(connection.handle);

    auto first = MakeTuningInfo();
    first.spaceInfo.benchmarkName = "Original benchmark";
    first.spaceInfo.kernelName = "Original kernel name";
    first.spaceInfo.spaceName = "Original space name";
    db.SaveResults(first, {MakeResult("simpleKernel", 64, 5 * Millisecond)});

    // Same fingerprints, so the existing kernel and space rows are reused. A different, faster result keeps the
    // second save meaningful. The new names must be ignored: an existing kernel/space never has its name changed.
    auto second = MakeTuningInfo();
    second.spaceInfo.benchmarkName = "Renamed benchmark";
    second.spaceInfo.kernelName = "Renamed kernel";
    second.spaceInfo.spaceName = "Renamed space";
    db.SaveResults(second, {MakeResult("simpleKernel", 128, 4 * Millisecond)});

    REQUIRE(QueryInt(connection.handle, "SELECT COUNT(*) FROM tuning_kernel") == 1);
    REQUIRE(QueryInt(connection.handle, "SELECT COUNT(*) FROM tuning_space") == 1);
    REQUIRE(QueryOptionalText(connection.handle, "SELECT name FROM tuning_kernel") == "Original kernel name");
    REQUIRE(QueryOptionalText(connection.handle, "SELECT name FROM tuning_space") == "Original space name");
}

TEST_CASE("Database ignores the benchmark name for an existing kernel", "Database")
{
    InMemoryConnection connection;
    const ktt::db::Database db(connection.handle);

    auto first = MakeTuningInfo();
    first.spaceInfo.benchmarkName = "CoulombSum3d";
    db.SaveResults(first, {MakeResult("simpleKernel", 64, 5 * Millisecond)});

    // The kernel exists, so it stays in its benchmark, and no benchmark is created for the new name.
    auto second = MakeTuningInfo();
    second.spaceInfo.benchmarkName = "Another benchmark";
    db.SaveResults(second, {MakeResult("simpleKernel", 128, 4 * Millisecond)});

    REQUIRE(QueryInt(connection.handle, "SELECT COUNT(*) FROM tuning_benchmark") == 1);
    REQUIRE(QueryOptionalText(connection.handle, "SELECT name FROM tuning_benchmark") == "CoulombSum3d");
    REQUIRE(db.GetStatsForKernel(first.spaceInfo.kernelFingerprint).value().benchmarkName == "CoulombSum3d");
    REQUIRE(db.GetStatsForKernel(first.spaceInfo.kernelFingerprint).value().runCount == 2);
}

TEST_CASE("Database groups kernels with different fingerprints under one benchmark", "Database")
{
    InMemoryConnection connection;
    const ktt::db::Database db(connection.handle);

    auto cpp = MakeTuningInfo();
    cpp.spaceInfo.benchmarkName = "CoulombSum3d";
    db.SaveResults(cpp, {MakeResult("simpleKernel", 64, 5 * Millisecond)});

    // Another version of the computation: a different kernel fingerprint, the same benchmark name.
    auto cuda = MakeTuningInfo();
    cuda.spaceInfo.kernelFingerprint = 999;
    cuda.spaceInfo.benchmarkName = "CoulombSum3d";
    cuda.device.computeApi = ktt::ComputeApi::CUDA;
    cuda.device.cudaComputeCapabilityMajor = 8;
    cuda.device.cudaComputeCapabilityMinor = 6;
    db.SaveResults(cuda, {MakeResult("simpleKernel", 64, 3 * Millisecond)});

    REQUIRE(QueryInt(connection.handle, "SELECT COUNT(*) FROM tuning_benchmark") == 1);
    REQUIRE(QueryInt(connection.handle, "SELECT COUNT(DISTINCT benchmark_id) FROM tuning_kernel") == 1);
    REQUIRE(QueryInt(connection.handle, "SELECT COUNT(*) FROM tuning_kernel") == 2);
    REQUIRE(db.GetStatsForKernel(cpp.spaceInfo.kernelFingerprint).value().name == "C++");
    REQUIRE(db.GetStatsForKernel(cuda.spaceInfo.kernelFingerprint).value().name == "CUDA");
}

TEST_CASE("Database rejects an empty benchmark name on save", "Database")
{
    InMemoryConnection connection;
    const ktt::db::Database db(connection.handle);

    auto tuningInfo = MakeTuningInfo();
    tuningInfo.spaceInfo.benchmarkName.clear();

    REQUIRE_THROWS_WITH(db.SaveResults(tuningInfo, {MakeResult("simpleKernel", 64, 5 * Millisecond)}),
        Catch::Matchers::Contains("benchmarkName"));
    REQUIRE(QueryInt(connection.handle, "SELECT COUNT(*) FROM tuning_benchmark") == 0);
    REQUIRE(QueryInt(connection.handle, "SELECT COUNT(*) FROM tuning_kernel") == 0);

    // Also when the kernel exists and the name would be ignored.
    db.SaveResults(MakeTuningInfo(), {MakeResult("simpleKernel", 64, 5 * Millisecond)});
    REQUIRE_THROWS_AS(db.SaveResults(tuningInfo, {MakeResult("simpleKernel", 64, 4 * Millisecond)}), ktt::KttException);
    REQUIRE(QueryInt(connection.handle, "SELECT COUNT(*) FROM tuning_run") == 1);
}

TEST_CASE("Database sync copies the benchmark, kernel and space names", "Database")
{
    const auto path = std::filesystem::temp_directory_path() / "ktt_database_test_sync_names.db";
    std::filesystem::remove(path);

    auto tuningInfo = MakeTuningInfo();
    tuningInfo.spaceInfo.benchmarkName = "Synced benchmark";
    tuningInfo.spaceInfo.kernelName = "Synced kernel";
    tuningInfo.spaceInfo.spaceName = "Synced space";

    {
        const ktt::db::Database other(path);
        other.SaveResults(tuningInfo, {MakeResult("simpleKernel", 64, 5 * Millisecond)});
    }

    InMemoryConnection connection;
    const ktt::db::Database db(connection.handle);
    REQUIRE(db.SyncFrom(ktt::db::Database(path)) == 1);

    const auto stats = db.GetStatsForKernel(tuningInfo.spaceInfo.kernelFingerprint);
    REQUIRE(stats.has_value());
    REQUIRE(stats->name == "Synced kernel");
    REQUIRE(stats->benchmarkName == "Synced benchmark");
    REQUIRE(QueryOptionalText(connection.handle, "SELECT name FROM tuning_benchmark") == "Synced benchmark");
    REQUIRE(QueryOptionalText(connection.handle, "SELECT name FROM tuning_space") == "Synced space");

    std::filesystem::remove(path);
}

TEST_CASE("Database sync keeps the benchmark of a kernel that already exists", "Database")
{
    const auto path = std::filesystem::temp_directory_path() / "ktt_database_test_sync_existing_kernel.db";
    std::filesystem::remove(path);

    // The other database has the kernel under another benchmark and name.
    {
        auto other = MakeTuningInfo();
        other.spaceInfo.benchmarkName = "Other benchmark";
        other.spaceInfo.kernelName = "Other name";
        const ktt::db::Database otherDb(path);
        otherDb.SaveResults(other, {MakeResult("simpleKernel", 64, 5 * Millisecond)});
    }

    InMemoryConnection connection;
    const ktt::db::Database db(connection.handle);
    auto local = MakeTuningInfo();
    local.spaceInfo.benchmarkName = "Local benchmark";
    db.SaveResults(local, {MakeResult("simpleKernel", 64, 4 * Millisecond)});

    REQUIRE(db.SyncFrom(ktt::db::Database(path)) == 1);

    const auto stats = db.GetStatsForKernel(local.spaceInfo.kernelFingerprint);
    REQUIRE(stats->runCount == 2);
    REQUIRE(stats->benchmarkName == "Local benchmark");
    REQUIRE(stats->name == "C++");
    REQUIRE(QueryInt(connection.handle, "SELECT COUNT(*) FROM tuning_benchmark") == 1);

    std::filesystem::remove(path);
}

TEST_CASE("Database refuses a file written with the schema before benchmarks", "Database")
{
    // A tuning_source table marks a file written with the schema before benchmarks, in which kernels were stored in
    // that table. The Database must refuse to open such a file, and the error names the table.
    InMemoryConnection connection;
    REQUIRE(sqlite3_exec(connection.handle, "CREATE TABLE tuning_source (id INTEGER PRIMARY KEY)", nullptr, nullptr,
        nullptr) == SQLITE_OK);

    REQUIRE_THROWS_WITH(ktt::db::Database(connection.handle), Catch::Matchers::Contains("tuning_source"));
}

TEST_CASE("KernelStats JSON carries the kernel and benchmark name", "Database")
{
    ktt::db::KernelStats stats;
    stats.spaceCount = 1;
    stats.deviceCount = 2;
    stats.runCount = 3;
    stats.resultCount = 4;
    stats.benchmarkName = "GEMM";

    SECTION("an unset name is written as null and read back as unset")
    {
        const nlohmann::json json = stats;
        REQUIRE(json.contains("name"));
        REQUIRE(json["name"].is_null());
        REQUIRE(json["benchmarkName"] == "GEMM");

        const auto parsed = json.get<ktt::db::KernelStats>();
        REQUIRE(parsed.name == std::nullopt);
        REQUIRE(parsed.benchmarkName == "GEMM");
        REQUIRE(parsed.runCount == 3);
    }

    SECTION("a set name round-trips")
    {
        stats.name = "My GEMM kernel";
        const nlohmann::json json = stats;
        REQUIRE(json["name"] == "My GEMM kernel");

        const auto parsed = json.get<ktt::db::KernelStats>();
        REQUIRE(parsed.name == "My GEMM kernel");
        REQUIRE(parsed.benchmarkName == "GEMM");
        REQUIRE(parsed.spaceCount == 1);
        REQUIRE(parsed.deviceCount == 2);
        REQUIRE(parsed.runCount == 3);
        REQUIRE(parsed.resultCount == 4);
    }

    SECTION("missing name keys read as unset")
    {
        // The name keys are optional when reading, e.g. for JSON written without the names.
        const auto json = nlohmann::json::parse(R"({"spaceCount": 1, "deviceCount": 2, "runCount": 3, "resultCount": 4})");

        ktt::db::KernelStats parsed;
        parsed.name = "stale";
        parsed.benchmarkName = "stale";
        json.get_to(parsed);
        REQUIRE(parsed.name == std::nullopt);
        REQUIRE(parsed.benchmarkName.empty());
        REQUIRE(parsed.resultCount == 4);
    }
}

#endif // KTT_DATABASE

TEST_CASE("Database lookups accept an empty benchmark name", "Database")
{
    InMemoryConnection connection;
    const ktt::db::Database db(connection.handle);
    db.SaveResults(MakeTuningInfo(), {MakeResult("fast", 64, 2 * Millisecond), MakeResult("slow", 32, 5 * Millisecond)});

    // The benchmark name is used only when a kernel is created, so a lookup ignores it, also when it is empty.
    auto lookup = MakeTuningInfo();
    lookup.spaceInfo.benchmarkName.clear();

    const auto simple = db.SimpleGetBestResults(lookup).value();
    REQUIRE(simple.size() == 2);
    REQUIRE(simple[0].GetKernelName() == "fast");

    const ktt::db::GetBestResultsQuery query{lookup.spaceInfo, std::nullopt, std::nullopt, 10};
    const auto best = db.GetBestResults(query).value();
    REQUIRE(best.size() == 2);
    REQUIRE(best[0].GetKernelName() == "fast");

    // Another benchmark name is ignored as well.
    lookup.spaceInfo.benchmarkName = "Some other benchmark";
    REQUIRE(db.SimpleGetBestResults(lookup).value().size() == 2);
    REQUIRE(QueryInt(connection.handle, "SELECT COUNT(*) FROM tuning_benchmark") == 1);
}
