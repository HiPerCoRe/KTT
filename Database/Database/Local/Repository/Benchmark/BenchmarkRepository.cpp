#include <Database/Local/Repository/Benchmark/BenchmarkRepository.h>
#include <Database/Local/Utility/Statement.h>

namespace ktt::db
{

std::optional<Benchmark> BenchmarkRepository::GetBenchmark(sqlite3* connection, const std::string& name)
{
    Statement statement(connection, R"(
        SELECT id, name
        FROM tuning_benchmark
        WHERE name = ?
        LIMIT 1
    )");

    statement.BindText(1, name);

    if (!statement.Step())
        return std::nullopt;

    return Benchmark{statement.GetSizeT(0), statement.GetText(1)};
}

Benchmark BenchmarkRepository::CreateBenchmark(sqlite3* connection, const std::string& name)
{
    Statement statement(connection, R"(
        INSERT INTO tuning_benchmark (name)
        VALUES (?)
    )");

    statement.BindText(1, name);
    statement.Execute();

    return Benchmark{static_cast<size_t>(sqlite3_last_insert_rowid(connection)), name};
}

Benchmark BenchmarkRepository::GetOrCreateBenchmark(sqlite3* connection, const std::string& name)
{
    if (auto existing = GetBenchmark(connection, name))
        return *existing;

    return CreateBenchmark(connection, name);
}

} // namespace ktt::db
