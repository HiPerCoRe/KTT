#pragma once

#include <cstddef>
#include <optional>
#include <sqlite3.h>
#include <string>

namespace ktt::db
{

/** @struct Benchmark
 * Represents a benchmark: a user-named group of kernels that compute the same thing, e.g. the CUDA and the OpenCL
 * version of one computation.
 */
struct Benchmark
{
    std::optional<size_t> id; ///< Unique database identifier.
    std::string name; ///< Name of the benchmark, unique in the database.
};

/** @class BenchmarkRepository
 * Data access layer for benchmarks in the database.
 */
class BenchmarkRepository
{
public:
    /** @fn static std::optional<Benchmark> GetBenchmark(sqlite3* connection, const std::string& name)
     * Retrieves a benchmark by its name.
     * @param connection SQLite database connection.
     * @param name The benchmark name to search for, compared exactly.
     * @return Optional Benchmark with populated id field, or std::nullopt if not found.
     * @throw KttException If the query fails.
     */
    static std::optional<Benchmark> GetBenchmark(sqlite3* connection, const std::string& name);

    /** @fn static Benchmark CreateBenchmark(sqlite3* connection, const std::string& name)
     * Creates a new benchmark record in the database.
     * @param connection SQLite database connection.
     * @param name Name of the new benchmark.
     * @return Benchmark struct with populated id field.
     * @throw KttException If the insertion fails, e.g. because the name is taken.
     */
    static Benchmark CreateBenchmark(sqlite3* connection, const std::string& name);

    /** @fn static Benchmark GetOrCreateBenchmark(sqlite3* connection, const std::string& name)
     * Gets the benchmark with the given name, or creates it if there is none.
     * @param connection SQLite database connection.
     * @param name Name of the benchmark.
     * @return Benchmark struct with populated id field.
     * @throw KttException If the operation fails.
     */
    static Benchmark GetOrCreateBenchmark(sqlite3* connection, const std::string& name);
};

} // namespace ktt::db
