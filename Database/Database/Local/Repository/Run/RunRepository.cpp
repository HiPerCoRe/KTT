#include <string>

#include <Database/Local/Repository/Device/DeviceRepository.h>
#include <Database/Local/Repository/Run/RunRepository.h>
#include <Database/Local/Utility/Statement.h>
#include <Database/Utility/TimeUnitGuard.h>
#include <Database/Utility/Uuid.h>

namespace ktt::db
{

// Device and tuner columns shared by the run SELECT statements, in the order read by ReadDeviceAndTunerColumns.
static const std::string DeviceAndTunerColumns =
    "device_info.name, device_info.vendor, device_info.type, "
    "device_api.compute_api_id, device_api.version_major, device_api.version_minor, device_api.extensions, "
    "device.driver_version, device.device_identifier, tuner.name, tuner.version";

// Joins from tuning_run to the tables of DeviceAndTunerColumns.
static const std::string DeviceAndTunerJoins =
    " JOIN device ON device.id = tuning_run.device_id"
    " JOIN device_info ON device_info.id = device.device_info_id"
    " JOIN device_api ON device_api.id = device.device_api_id"
    " JOIN tuner ON tuner.id = tuning_run.tuner_id ";

// Reads the DeviceAndTunerColumns starting at column index first.
static void ReadDeviceAndTunerColumns(const Statement& statement, const int first, DeviceInfo& deviceInfo, TunerInfo& tuner)
{
    deviceInfo.name = statement.GetText(first);
    deviceInfo.vendor = statement.GetText(first + 1);
    deviceInfo.type = statement.GetText(first + 2);
    deviceInfo.computeApi = static_cast<ComputeApi>(statement.GetInt(first + 3));

    // Placeholders stored instead of NULL (see DeviceRepository.h) are read back as unset values.
    if (const int major = statement.GetInt(first + 4); major != NoCudaComputeCapability)
        deviceInfo.cudaComputeCapabilityMajor = static_cast<uint32_t>(major);
    if (const int minor = statement.GetInt(first + 5); minor != NoCudaComputeCapability)
        deviceInfo.cudaComputeCapabilityMinor = static_cast<uint32_t>(minor);
    if (auto extensions = statement.GetText(first + 6); !extensions.empty())
        deviceInfo.extensions = std::move(extensions);

    deviceInfo.driverVersion = statement.GetText(first + 7);

    if (auto identifier = statement.GetText(first + 8); !identifier.empty())
        deviceInfo.deviceIdentifier = std::move(identifier);

    tuner.name = statement.GetText(first + 9);
    tuner.version = statement.GetText(first + 10);
}

// Binds the run's input reference, NULL for a run without input data.
static void BindInputId(Statement& statement, const int index, const std::optional<size_t>& inputId)
{
    if (inputId.has_value())
        statement.BindInt64(index, static_cast<int64_t>(*inputId));
    else
        statement.BindNull(index);
}

size_t RunRepository::CreateRun(sqlite3* connection, const Run& run)
{
    Statement statement(connection, R"(
        INSERT INTO tuning_run (guid, space_id, device_id, tuner_id, output_format_id, input_id, time_unit)
        VALUES (?, ?, ?, ?, ?, ?, ?)
    )");

    statement.BindUuid(1, UuidGenerator::GenerateUuid());
    statement.BindInt64(2, static_cast<int64_t>(run.spaceId));
    statement.BindInt64(3, static_cast<int64_t>(run.deviceId));
    statement.BindInt64(4, static_cast<int64_t>(run.tunerId));
    statement.BindInt(5, static_cast<int>(run.outputFormat));
    BindInputId(statement, 6, run.inputId);
    statement.BindText(7, TimeUnitToName(run.timeUnit));
    statement.Execute();

    return sqlite3_last_insert_rowid(connection);
}

size_t RunRepository::CreateRunWithGuid(
    sqlite3* connection, const Run& run, const uuid& guid, const std::string& createdAt
)
{
    Statement statement(connection, R"(
        INSERT INTO tuning_run (guid, space_id, device_id, tuner_id, output_format_id, input_id, created_at, time_unit)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    )");

    statement.BindUuid(1, guid);
    statement.BindInt64(2, static_cast<int64_t>(run.spaceId));
    statement.BindInt64(3, static_cast<int64_t>(run.deviceId));
    statement.BindInt64(4, static_cast<int64_t>(run.tunerId));
    statement.BindInt(5, static_cast<int>(run.outputFormat));
    BindInputId(statement, 6, run.inputId);
    statement.BindText(7, createdAt);
    statement.BindText(8, TimeUnitToName(run.timeUnit));
    statement.Execute();

    return sqlite3_last_insert_rowid(connection);
}

bool RunRepository::RunExists(sqlite3* connection, const uuid& guid)
{
    Statement statement(connection, R"(
        SELECT 1 FROM tuning_run WHERE guid = ? LIMIT 1
    )");

    statement.BindUuid(1, guid);
    return statement.Step();
}

// Everything needed to recreate a run elsewhere, ordered by row id so that pages are stable. The input is joined with
// LEFT JOIN because a run's input is optional; its value and description are then NULL.
std::vector<RunSyncRecord> RunRepository::GetRuns(sqlite3* connection, size_t offset, size_t limit)
{
    Statement statement(connection,
        "SELECT tuning_run.id, tuning_run.guid, tuning_kernel.kernel_fingerprint, tuning_kernel.name, "
        "tuning_benchmark.name, tuning_space.parameter_fingerprint, tuning_space.space_fingerprint, tuning_space.name, "
        "tuning_run.output_format_id, tuning_input.value, tuning_input.description, tuning_run.created_at, "
        "tuning_run.time_unit, " +
        DeviceAndTunerColumns +
        " FROM tuning_run"
        " JOIN tuning_space ON tuning_space.id = tuning_run.space_id"
        " JOIN tuning_kernel ON tuning_kernel.id = tuning_space.kernel_id"
        " JOIN tuning_benchmark ON tuning_benchmark.id = tuning_kernel.benchmark_id"
        " LEFT JOIN tuning_input ON tuning_input.id = tuning_run.input_id" +
        DeviceAndTunerJoins +
        "ORDER BY tuning_run.id ASC "
        "LIMIT ? OFFSET ?");

    // A limit of 0 reads every run: SQLite treats a negative LIMIT as no limit, and the offset is then dropped.
    const int64_t limitValue = limit == 0 ? -1 : static_cast<int64_t>(limit);
    const int64_t offsetValue = limit == 0 ? 0 : static_cast<int64_t>(offset);
    statement.BindInt64(1, limitValue);
    statement.BindInt64(2, offsetValue);

    std::vector<RunSyncRecord> runs;

    while (statement.Step())
    {
        RunSyncRecord row{};
        row.runId = statement.GetSizeT(0);
        row.guid = statement.GetUuid(1);
        // Fingerprints are stored as decimal text (see Schema.cpp) and parsed back into size_t.
        row.kernelFingerprint = static_cast<size_t>(std::stoull(statement.GetText(2)));
        row.kernelName = statement.GetOptionalText(3);
        row.benchmarkName = statement.GetText(4);
        row.parameterFingerprint = static_cast<size_t>(std::stoull(statement.GetText(5)));
        row.spaceFingerprint = static_cast<size_t>(std::stoull(statement.GetText(6)));
        row.spaceName = statement.GetOptionalText(7);
        row.outputFormat = static_cast<ktt::OutputFormat>(statement.GetInt(8));
        row.inputData = statement.GetOptionalText(9);
        row.inputDescription = statement.GetOptionalText(10);
        row.createdAt = statement.GetText(11);
        row.timeUnit = TimeUnitFromName(statement.GetText(12));
        ReadDeviceAndTunerColumns(statement, 13, row.deviceInfo, row.tuner);

        runs.push_back(std::move(row));
    }

    return runs;
}

// The space's runs with their device and input, ordered by row id so that pages are stable. LEFT JOIN keeps runs
// without input data.
std::vector<RunQueryResult> RunRepository::GetRunsBySpaceId(
    sqlite3* connection, size_t spaceId, size_t offset, size_t limit
)
{
    Statement statement(connection,
        "SELECT tuning_run.id, tuning_run.guid, tuning_input.value, tuning_run.output_format_id, " +
        DeviceAndTunerColumns +
        " FROM tuning_run"
        " LEFT JOIN tuning_input ON tuning_input.id = tuning_run.input_id" +
        DeviceAndTunerJoins +
        "WHERE tuning_run.space_id = ? "
        "ORDER BY tuning_run.id ASC "
        "LIMIT ? OFFSET ?");

    statement.BindInt64(1, static_cast<int64_t>(spaceId));
    // A limit of 0 reads every run: SQLite treats a negative LIMIT as no limit, and the offset is then dropped.
    const int64_t limitValue = limit == 0 ? -1 : static_cast<int64_t>(limit);
    const int64_t offsetValue = limit == 0 ? 0 : static_cast<int64_t>(offset);
    statement.BindInt64(2, limitValue);
    statement.BindInt64(3, offsetValue);

    std::vector<RunQueryResult> runs;

    while (statement.Step())
    {
        RunQueryResult row{};
        row.runId = statement.GetSizeT(0);
        row.guid = statement.GetUuid(1);
        row.inputData = statement.GetOptionalText(2);
        row.outputFormat = static_cast<ktt::OutputFormat>(statement.GetInt(3));
        ReadDeviceAndTunerColumns(statement, 4, row.deviceInfo, row.tuner);

        runs.push_back(std::move(row));
    }

    return runs;
}

} // namespace ktt::db
