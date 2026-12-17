#pragma once

#include <cstddef>
#include <optional>
#include <sqlite3.h>
#include <string>

namespace ktt::db
{

/** @struct Input
 * Represents an input of a benchmark: a user-defined value (e.g. a JSON document or an enum value) that runs of the
 * benchmark's kernels reference (TuningInfo::inputData).
 */
struct Input
{
    std::optional<size_t> id; ///< Unique database identifier.
    size_t benchmarkId{}; ///< Reference to tuning_benchmark.
    std::string value; ///< The input value, unique within the benchmark.
    std::optional<std::string> description; ///< Optional description; KTT itself never sets one.
};

/** @class InputRepository
 * Data access layer for the inputs of benchmarks in the database.
 */
class InputRepository
{
public:
    /** @fn static std::optional<Input> GetInput(sqlite3* connection, size_t benchmarkId, const std::string& value)
     * Retrieves an input of a benchmark by its value.
     * @param connection SQLite database connection.
     * @param benchmarkId Database ID of the benchmark.
     * @param value The input value, compared exactly.
     * @return Optional Input with populated id field, or std::nullopt if not found.
     * @throw KttException If the query fails.
     */
    static std::optional<Input> GetInput(sqlite3* connection, size_t benchmarkId, const std::string& value);

    /** @fn static Input CreateInput(sqlite3* connection, const Input& input)
     * Creates a new input record in the database.
     * @param connection SQLite database connection.
     * @param input Input information to insert (id field is ignored).
     * @return Input struct with populated id field.
     * @throw KttException If the insertion fails, e.g. because the benchmark already has the value.
     */
    static Input CreateInput(sqlite3* connection, const Input& input);

    /** @fn static Input GetOrCreateInput(sqlite3* connection, const Input& input)
     * Gets the input of input.benchmarkId with input.value, or creates it if there is none. The description is stored
     * only when the input is created; an existing input keeps its description.
     * @param connection SQLite database connection.
     * @param input Input information to get or create (id field is ignored).
     * @return Input struct with populated id field.
     * @throw KttException If the operation fails.
     */
    static Input GetOrCreateInput(sqlite3* connection, const Input& input);
};

} // namespace ktt::db
