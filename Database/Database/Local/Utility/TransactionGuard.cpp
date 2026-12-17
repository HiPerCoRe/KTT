#include <string>

#include <Api/KttException.h>
#include <Database/Local/Utility/TransactionGuard.h>

namespace ktt::db
{

TransactionGuard::TransactionGuard(sqlite3* connection) : Connection(connection)
{
    char* errorMessage = nullptr;
    // A plain BEGIN is deferred: SQLite takes the write lock at the first write. Transactions do not nest, so a second
    // guard on a connection that is already in a transaction fails here.
    if (sqlite3_exec(Connection, "BEGIN", nullptr, nullptr, &errorMessage) != SQLITE_OK)
    {
        const std::string error = errorMessage != nullptr ? errorMessage : "unknown error";
        sqlite3_free(errorMessage);
        throw KttException("Failed to begin transaction: " + error);
    }
}

TransactionGuard::~TransactionGuard()
{
    // The result of the ROLLBACK is ignored, because a destructor must not throw.
    if (!Committed)
        sqlite3_exec(Connection, "ROLLBACK", nullptr, nullptr, nullptr);
}

void TransactionGuard::Commit()
{
    char* errorMessage = nullptr;
    if (sqlite3_exec(Connection, "COMMIT", nullptr, nullptr, &errorMessage) != SQLITE_OK)
    {
        const std::string error = errorMessage != nullptr ? errorMessage : "unknown error";
        sqlite3_free(errorMessage);
        throw KttException("Failed to commit transaction: " + error);
    }
    Committed = true;
}

} // namespace ktt::db
