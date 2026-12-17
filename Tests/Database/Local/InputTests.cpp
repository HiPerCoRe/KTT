#include <catch.hpp>

#if defined(KTT_DATABASE)

// The input data of a run (TuningInfo::inputData) in the local Database. An input is stored once per benchmark in
// tuning_input and runs refer to it. The tests also cover filtering runs by their input and how SyncFrom moves inputs
// between databases. Each database lives in its own in-memory SQLite connection, which the test reads with plain SQL.

#include <functional>
#include <optional>
#include <sqlite3.h>
#include <string>

#include <Database/Local/Database.h>

#include "../DatabaseTestHelpers.h"

using namespace ktt::db::test;

namespace
{

// A private in-memory SQLite connection that a Database adopts without owning it, so the test can read the rows.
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
    REQUIRE(sqlite3_prepare_v2(connection, sql.c_str(), -1, &stmt, nullptr) == SQLITE_OK);
    REQUIRE(sqlite3_step(stmt) == SQLITE_ROW);
    const int64_t value = sqlite3_column_int64(stmt, 0);
    sqlite3_finalize(stmt);
    return value;
}

// Runs a query returning a single text value; std::nullopt when the value is NULL.
std::optional<std::string> QueryOptionalText(sqlite3 *connection, const std::string &sql)
{
    sqlite3_stmt *stmt = nullptr;
    REQUIRE(sqlite3_prepare_v2(connection, sql.c_str(), -1, &stmt, nullptr) == SQLITE_OK);
    REQUIRE(sqlite3_step(stmt) == SQLITE_ROW);

    std::optional<std::string> value;
    if (sqlite3_column_type(stmt, 0) != SQLITE_NULL)
        value = reinterpret_cast<const char *>(sqlite3_column_text(stmt, 0));

    sqlite3_finalize(stmt);
    return value;
}

// Name of the benchmark that the input with the given value belongs to.
std::optional<std::string> BenchmarkOfInput(sqlite3 *connection, const std::string &value)
{
    return QueryOptionalText(connection, "SELECT tuning_benchmark.name FROM tuning_input JOIN tuning_benchmark "
        "ON tuning_benchmark.id = tuning_input.benchmark_id WHERE tuning_input.value = '" + value + "'");
}

// Two tuning problems that differ from MakeTuningInfo() and from each other in the kernel fingerprint and the device
// (CUDA and OpenCL). Saved under the same benchmark name, they are two kernels of one benchmark.
ktt::db::TuningInfo CudaTuningInfo()
{
    auto info = MakeTuningInfo();
    info.spaceInfo.kernelFingerprint = 444;
    info.device.name = "Test GPU";
    info.device.type = "GPU";
    info.device.computeApi = ktt::ComputeApi::CUDA;
    info.device.cudaComputeCapabilityMajor = 8;
    info.device.cudaComputeCapabilityMinor = 6;
    return info;
}

ktt::db::TuningInfo OpenClTuningInfo()
{
    auto info = MakeTuningInfo();
    info.spaceInfo.kernelFingerprint = 555;
    info.device.name = "Test GPU";
    info.device.type = "GPU";
    info.device.computeApi = ktt::ComputeApi::OpenCL;
    info.device.extensions = "cl_khr_fp64";
    return info;
}

} // namespace

TEST_CASE("Database stores the input of a run under the kernel's benchmark", "Database")
{
    InMemoryConnection connection;
    const ktt::db::Database db(connection.handle);

    auto info = MakeTuningInfo();
    info.spaceInfo.benchmarkName = "CoulombSum3d";
    info.inputData = R"({"atoms": 4096})";
    db.SaveResults(info, {MakeResult("kernel", 64, 5 * Millisecond)});

    REQUIRE(QueryInt(connection.handle, "SELECT COUNT(*) FROM tuning_input") == 1);
    REQUIRE(BenchmarkOfInput(connection.handle, R"({"atoms": 4096})") == "CoulombSum3d");
    // KTT sets no description.
    REQUIRE(QueryOptionalText(connection.handle, "SELECT description FROM tuning_input") == std::nullopt);
    REQUIRE(QueryInt(connection.handle,
        "SELECT COUNT(*) FROM tuning_run JOIN tuning_input ON tuning_input.id = tuning_run.input_id") == 1);

    // The same value again reuses the input; a run without input data references none.
    db.SaveResults(info, {MakeResult("kernel", 32, 4 * Millisecond)});
    info.inputData = std::nullopt;
    db.SaveResults(info, {MakeResult("kernel", 16, 3 * Millisecond)});

    REQUIRE(QueryInt(connection.handle, "SELECT COUNT(*) FROM tuning_input") == 1);
    REQUIRE(QueryInt(connection.handle, "SELECT COUNT(*) FROM tuning_run WHERE input_id IS NULL") == 1);
    REQUIRE(QueryInt(connection.handle, "SELECT COUNT(DISTINCT input_id) FROM tuning_run") == 1);
}

TEST_CASE("Database shares one input between the kernels of a benchmark", "Database")
{
    InMemoryConnection connection;
    const ktt::db::Database db(connection.handle);

    auto cuda = CudaTuningInfo();
    cuda.spaceInfo.benchmarkName = "CoulombSum3d";
    cuda.inputData = "atoms=4096";
    db.SaveResults(cuda, {MakeResult("cuda", 64, 2 * Millisecond)});

    auto openCl = OpenClTuningInfo();
    openCl.spaceInfo.benchmarkName = "CoulombSum3d";
    openCl.inputData = "atoms=4096";
    db.SaveResults(openCl, {MakeResult("opencl", 64, 3 * Millisecond)});

    REQUIRE(QueryInt(connection.handle, "SELECT COUNT(*) FROM tuning_kernel") == 2);
    REQUIRE(QueryInt(connection.handle, "SELECT COUNT(*) FROM tuning_input") == 1);
    REQUIRE(QueryInt(connection.handle, "SELECT COUNT(DISTINCT input_id) FROM tuning_run") == 1);

    // The same value in another benchmark is another input.
    auto other = MakeTuningInfo();
    other.spaceInfo.benchmarkName = "GEMM";
    other.inputData = "atoms=4096";
    db.SaveResults(other, {MakeResult("cpp", 64, 4 * Millisecond)});

    REQUIRE(QueryInt(connection.handle, "SELECT COUNT(*) FROM tuning_input") == 2);
    REQUIRE(QueryInt(connection.handle, "SELECT COUNT(DISTINCT benchmark_id) FROM tuning_input") == 2);
}

TEST_CASE("Database stores the input of an existing kernel under the kernel's own benchmark", "Database")
{
    InMemoryConnection connection;
    const ktt::db::Database db(connection.handle);

    auto first = MakeTuningInfo();
    first.spaceInfo.benchmarkName = "CoulombSum3d";
    first.inputData = "small";
    db.SaveResults(first, {MakeResult("kernel", 64, 5 * Millisecond)});

    // The benchmark name of the request is ignored for the existing kernel, also for its inputs.
    auto second = MakeTuningInfo();
    second.spaceInfo.benchmarkName = "Another benchmark";
    second.inputData = "large";
    db.SaveResults(second, {MakeResult("kernel", 64, 6 * Millisecond)});

    REQUIRE(QueryInt(connection.handle, "SELECT COUNT(*) FROM tuning_benchmark") == 1);
    REQUIRE(BenchmarkOfInput(connection.handle, "small") == "CoulombSum3d");
    REQUIRE(BenchmarkOfInput(connection.handle, "large") == "CoulombSum3d");
}

TEST_CASE("Database filters runs by the value of their input", "Database")
{
    const ktt::db::Database db(std::filesystem::path(":memory:"));

    auto info = MakeTuningInfo();
    info.inputData = "small";
    db.SaveResults(info, {MakeResult("kernel", 64, 5 * Millisecond)});
    info.inputData = "large";
    db.SaveResults(info, {MakeResult("kernel", 32, 4 * Millisecond)});
    info.inputData = std::nullopt;
    db.SaveResults(info, {MakeResult("kernel", 16, 3 * Millisecond)});

    const ktt::db::GetBestResultsQuery query{info.spaceInfo, std::nullopt,
        std::function<bool(const std::string &)>([](const std::string &input) { return input == "small"; }), 10};
    const auto results = db.GetBestResults(query).value();

    REQUIRE(results.size() == 1);
    REQUIRE(results[0].GetKernelDuration() == 5 * Millisecond);

    // Without an input predicate, the run without input data is included.
    REQUIRE(db.GetBestResults({info.spaceInfo, std::nullopt, std::nullopt, 10}).value().size() == 3);
}

TEST_CASE("Database sync maps the inputs to the target's benchmarks", "Database")
{
    InMemoryConnection otherConnection;
    const ktt::db::Database other(otherConnection.handle);

    auto info = MakeTuningInfo();
    info.spaceInfo.benchmarkName = "Other benchmark";
    info.inputData = "shared";
    other.SaveResults(info, {MakeResult("kernel", 64, 5 * Millisecond)});
    info.inputData = "new";
    other.SaveResults(info, {MakeResult("kernel", 32, 4 * Millisecond)});
    info.inputData = std::nullopt;
    other.SaveResults(info, {MakeResult("kernel", 16, 3 * Millisecond)});

    // Descriptions are not set by KTT, but are copied when present.
    REQUIRE(sqlite3_exec(otherConnection.handle, "UPDATE tuning_input SET description = 'from other'", nullptr,
        nullptr, nullptr) == SQLITE_OK);

    // The target has the kernel under its own benchmark, with the input "shared" described differently.
    InMemoryConnection connection;
    const ktt::db::Database db(connection.handle);
    auto local = MakeTuningInfo();
    local.spaceInfo.benchmarkName = "Local benchmark";
    local.inputData = "shared";
    db.SaveResults(local, {MakeResult("kernel", 8, 6 * Millisecond)});
    REQUIRE(sqlite3_exec(connection.handle, "UPDATE tuning_input SET description = 'local'", nullptr, nullptr,
        nullptr) == SQLITE_OK);

    REQUIRE(db.SyncFrom(other) == 3);

    // Both inputs are under the benchmark of the target's kernel; the existing one keeps its description and the new
    // one gets the copied description.
    REQUIRE(QueryInt(connection.handle, "SELECT COUNT(*) FROM tuning_benchmark") == 1);
    REQUIRE(QueryInt(connection.handle, "SELECT COUNT(*) FROM tuning_input") == 2);
    REQUIRE(BenchmarkOfInput(connection.handle, "shared") == "Local benchmark");
    REQUIRE(BenchmarkOfInput(connection.handle, "new") == "Local benchmark");
    REQUIRE(QueryOptionalText(connection.handle, "SELECT description FROM tuning_input WHERE value = 'shared'")
        == "local");
    REQUIRE(QueryOptionalText(connection.handle, "SELECT description FROM tuning_input WHERE value = 'new'")
        == "from other");
    REQUIRE(QueryInt(connection.handle, "SELECT COUNT(*) FROM tuning_run WHERE input_id IS NULL") == 1);
    REQUIRE(QueryInt(connection.handle, "SELECT COUNT(*) FROM tuning_run JOIN tuning_input "
        "ON tuning_input.id = tuning_run.input_id WHERE tuning_input.value = 'shared'") == 2);
}

TEST_CASE("Database sync creates the inputs of a new kernel under the copied benchmark", "Database")
{
    InMemoryConnection otherConnection;
    const ktt::db::Database other(otherConnection.handle);

    auto info = MakeTuningInfo();
    info.spaceInfo.benchmarkName = "CoulombSum3d";
    info.inputData = "atoms=4096";
    other.SaveResults(info, {MakeResult("kernel", 64, 5 * Millisecond)});

    InMemoryConnection connection;
    const ktt::db::Database db(connection.handle);
    REQUIRE(db.SyncFrom(other) == 1);

    REQUIRE(BenchmarkOfInput(connection.handle, "atoms=4096") == "CoulombSum3d");
    REQUIRE(QueryOptionalText(connection.handle, "SELECT description FROM tuning_input") == std::nullopt);

    const ktt::db::GetBestResultsQuery query{info.spaceInfo, std::nullopt,
        std::function<bool(const std::string &)>([](const std::string &input) { return input == "atoms=4096"; }), 10};
    REQUIRE(db.GetBestResults(query).value().size() == 1);
}

#endif // KTT_DATABASE
