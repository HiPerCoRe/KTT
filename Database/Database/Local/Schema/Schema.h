#pragma once

#include <sqlite3.h>
namespace ktt::db
{

/** @class Schema
 * Manages the SQLite database schema creation and initialization.
 * Provides static methods to ensure all required database tables, indexes,
 * and constraints are created.
 */
class Schema
{
public:
    Schema() = delete;

    /** @fn static void CreateIfNotExists(sqlite3* connection)
     * Creates the database schema if it does not already exist.
     * Creates tables for compute API, device info, device API, tuner, tuning benchmark, tuning input, tuning kernel,
     * tuning space, tuning run, and tuning result. Also creates unique indexes and foreign key constraints.
     * Existing tables are left as they are: a database written with an older schema version is not migrated and
     * is not supported; it must be deleted and recreated.
     * @param connection Pointer to the SQLite connection to execute schema creation.
     * @throw std::runtime_error If schema creation fails, or the database has the schema from before benchmarks (a
     *        tuning_source table).
     */
    static void CreateIfNotExists(sqlite3* connection);
};

} // namespace ktt::db
