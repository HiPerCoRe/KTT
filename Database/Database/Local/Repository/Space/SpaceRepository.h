#pragma once

#include <memory>
#include <optional>
#include <sqlite3.h>
#include <string>

namespace ktt::db
{

/** @struct Space
 * Represents a kernel parameter search space linked to a kernel.
 */
struct Space
{
    std::optional<size_t> id; ///< Unique database identifier.
    size_t kernelId; ///< Reference to tuning_kernel.
    size_t parameterFingerprint; ///< Hash of parameter configuration.
    size_t spaceFingerprint; ///< Hash of search space definition.
    std::optional<std::string> name; ///< Optional human-readable name, set only when the space is first created.
};

/** @class SpaceRepository
 * Data access layer for tuning search spaces in the database.
 * Manages tuning spaces that represent parameter configurations linked to kernels.
 */
class SpaceRepository
{
public:
    /** @fn static std::optional<Space> GetSpace(sqlite3* connection, Space space)
     * Retrieves a space from the database by its fingerprints and kernel.
     * @param connection SQLite database connection.
     * @param space Space to search for: only kernelId and the two fingerprints are used, id and name are ignored.
     * @return The stored space with its id and stored name, or std::nullopt if not found.
     * @throw KttException If query fails.
     */
    static std::optional<Space> GetSpace(sqlite3* connection, Space space);

    /** @fn static Space CreateSpace(sqlite3* connection, Space space)
     * Creates a new tuning space record in the database.
     * @param connection SQLite database connection.
     * @param space Space information to insert (id field should be empty).
     * @return Space struct with populated id field.
     * @throw KttException If insertion fails.
     */
    static Space CreateSpace(sqlite3* connection, Space space);

    /** @fn static Space GetOrCreateSpace(sqlite3* connection, Space space)
     * Gets or creates a tuning space record in the database.
     * Attempts to retrieve existing space by fingerprints, creates new if not found.
     * @param connection SQLite database connection.
     * @param space Space information to get or create.
     * @return Space struct with populated id field.
     * @throw KttException If operation fails.
     */
    static Space GetOrCreateSpace(sqlite3* connection, Space space);
};

} // namespace ktt::db
