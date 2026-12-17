#include <Database/Local/Repository/Input/InputRepository.h>
#include <Database/Local/Utility/Statement.h>

namespace ktt::db
{

std::optional<Input> InputRepository::GetInput(sqlite3* connection, const size_t benchmarkId, const std::string& value)
{
    Statement statement(connection, R"(
        SELECT id, benchmark_id, value, description
        FROM tuning_input
        WHERE benchmark_id = ? AND value = ?
        LIMIT 1
    )");

    statement.BindInt64(1, static_cast<int64_t>(benchmarkId));
    statement.BindText(2, value);

    if (!statement.Step())
        return std::nullopt;

    return Input{statement.GetSizeT(0), statement.GetSizeT(1), statement.GetText(2), statement.GetOptionalText(3)};
}

Input InputRepository::CreateInput(sqlite3* connection, const Input& input)
{
    Statement statement(connection, R"(
        INSERT INTO tuning_input (benchmark_id, value, description)
        VALUES (?, ?, ?)
    )");

    statement.BindInt64(1, static_cast<int64_t>(input.benchmarkId));
    statement.BindText(2, input.value);
    statement.BindOptionalText(3, input.description);
    statement.Execute();

    Input created = input;
    created.id = static_cast<size_t>(sqlite3_last_insert_rowid(connection));
    return created;
}

Input InputRepository::GetOrCreateInput(sqlite3* connection, const Input& input)
{
    if (auto existing = GetInput(connection, input.benchmarkId, input.value))
        return *existing;

    return CreateInput(connection, input);
}

} // namespace ktt::db
