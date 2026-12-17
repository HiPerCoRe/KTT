#include <string>

#include <Database/Local/Repository/Space/SpaceRepository.h>
#include <Database/Local/Utility/Statement.h>

namespace ktt::db
{

std::optional<Space> SpaceRepository::GetSpace(sqlite3* connection, Space space)
{
    Statement statement(connection, R"(
        SELECT id, kernel_id, space_fingerprint, parameter_fingerprint, name
        FROM tuning_space
        WHERE kernel_id = ? AND space_fingerprint = ? AND parameter_fingerprint = ?
        LIMIT 1
    )");

    statement.BindInt64(1, static_cast<int64_t>(space.kernelId));
    // Fingerprints are compared as decimal text, the form they are stored in (a size_t can exceed SQLite's INTEGER).
    statement.BindText(2, std::to_string(space.spaceFingerprint));
    statement.BindText(3, std::to_string(space.parameterFingerprint));

    if (!statement.Step())
        return std::nullopt;

    Space spaceResult;
    spaceResult.id = statement.GetSizeT(0);
    spaceResult.kernelId = statement.GetSizeT(1);
    spaceResult.spaceFingerprint = static_cast<size_t>(std::stoull(statement.GetText(2)));
    spaceResult.parameterFingerprint = static_cast<size_t>(std::stoull(statement.GetText(3)));
    spaceResult.name = statement.GetOptionalText(4);
    return spaceResult;
}

Space SpaceRepository::CreateSpace(sqlite3* connection, Space space)
{
    Statement statement(connection, R"(
        INSERT INTO tuning_space (kernel_id, space_fingerprint, parameter_fingerprint, name)
        VALUES (?, ?, ?, ?)
    )");

    statement.BindInt64(1, static_cast<int64_t>(space.kernelId));
    // Fingerprints are stored as decimal text, because a size_t can exceed SQLite's signed 64-bit INTEGER.
    statement.BindText(2, std::to_string(space.spaceFingerprint));
    statement.BindText(3, std::to_string(space.parameterFingerprint));
    statement.BindOptionalText(4, space.name);
    statement.Execute();

    space.id = static_cast<size_t>(sqlite3_last_insert_rowid(connection));
    return space;
}

Space SpaceRepository::GetOrCreateSpace(sqlite3* connection, Space space)
{
    if (auto existing = GetSpace(connection, space))
        return *existing;

    return CreateSpace(connection, space);
}

} // namespace ktt::db
