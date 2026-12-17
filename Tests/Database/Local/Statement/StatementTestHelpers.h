#pragma once

// Shared fixture for the unit tests of Statement, the wrapper around a prepared SQLite statement that the local
// repositories use. Only included from within the #if defined(KTT_DATABASE) guard of each test file, like
// DatabaseTestHelpers.h.

#include <sqlite3.h>

namespace ktt::db::test
{

// Private in-memory SQLite connection with a small `item` table (unique names) to run statements against. The
// connection is closed when the object goes out of scope, so every test starts from an empty table. The UNIQUE
// constraint gives the tests an easy way to make an INSERT fail.
struct StatementTestConnection
{
    sqlite3* handle = nullptr;

    StatementTestConnection()
    {
        sqlite3_open(":memory:", &handle);
        sqlite3_exec(handle, "CREATE TABLE item (id INTEGER PRIMARY KEY, name TEXT NOT NULL UNIQUE)", nullptr, nullptr,
            nullptr);
    }

    ~StatementTestConnection()
    {
        sqlite3_close(handle);
    }

    StatementTestConnection(const StatementTestConnection&) = delete;
    StatementTestConnection& operator=(const StatementTestConnection&) = delete;

    // Number of prepared statements that have not been finalized. A test expects 0 after its Statement objects are
    // gone, which shows that Statement finalizes what it prepares.
    int OpenStatements() const
    {
        int count = 0;
        for (sqlite3_stmt* statement = sqlite3_next_stmt(handle, nullptr); statement != nullptr;
             statement = sqlite3_next_stmt(handle, statement))
        {
            ++count;
        }
        return count;
    }
};

} // namespace ktt::db::test
