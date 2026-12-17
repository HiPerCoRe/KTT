#pragma once
#include <KttPlatform.h>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

#include <Database/IDatabase.h>

struct sqlite3;

/** @namespace ktt::db
 * All classes, methods and type aliases related to KTT Database are located inside the ktt::db namespace.
 */
namespace ktt::db
{

/** @class Database
 * Manages storage and retrieval of kernel tuning results in a SQLite database.
 * Provides functionality to save execution results, query best performing configurations,
 * and retrieve statistics about tuned kernels. Implements IDatabase; SyncFrom is local only.
 */
class KTT_API Database : public IDatabase
{

public:
    /** @fn Database()
     * Constructs a Database instance with the default database location.
     * The default location is %LOCALAPPDATA%\ktt\ktt.db on Windows and $XDG_DATA_HOME/ktt/ktt.db (falling back to
     * ~/.local/share/ktt/ktt.db) elsewhere. Creates the directory structure if it doesn't exist. Opens the file as
     * Database(std::filesystem::path) does.
     * @throw KttException If the default location cannot be determined (the environment variables above are unset).
     */
    explicit Database();

    /** @fn Database(std::filesystem::path databasePath)
     * Constructs a Database instance with a custom database file path.
     * Opening the file writes to it: the file is created if it does not exist, missing tables and indexes are
     * created, and the compute API rows are inserted when missing, which needs write access even when nothing
     * changes. The file must therefore be writable, also when it is only opened as the source of SyncFrom. Files
     * written with an older schema version are not supported and must be recreated (delete the file); this includes
     * every file written before benchmarks were added, whose kernels are stored in a tuning_source table. Opening such
     * a file throws.
     * @param databasePath The filesystem path where the database should be stored.
     */
    Database(std::filesystem::path databasePath);

    /** @fn Database(sqlite3* connection)
     * Constructs a Database instance that operates on an already-open SQLite connection.
     * The connection is adopted but not owned: it stays open after this Database is destroyed and it
     * remains the caller's responsibility to close. Foreign key enforcement is enabled and the schema is
     * created if it does not already exist, so the connection is ready for use. A database written with an
     * older schema version is not supported.
     * @param connection An open SQLite connection handle. Must not be null.
     * @throw KttException If the connection is null.
     */
    explicit Database(sqlite3 *connection);

    /** @fn ~Database()
     * Destructor that closes the database connection and releases resources.
     */
    ~Database() override;

    // Disable copy
    Database(const Database &) = delete;
    Database &operator=(const Database &) = delete;

    /** @fn void SaveResults(const TuningInfo& source, std::vector<KernelResult> results, SaveOptions options = {})
     * const Saves kernel execution results for a specific kernel and tuning configuration. Stores results in the
     * database, organizing them by benchmark, kernel (identified by its fingerprint), tuning space, device, and
     * run information. Creates new records in the database schema if they don't exist. The benchmark and kernel names in
     * TuningInfo::spaceInfo are applied only when the kernel is created: the kernel is then put into the benchmark of
     * that name (created if needed) and named kernelName, or after its compute API ("CUDA", "OpenCL", "Vulkan" or "C++")
     * when kernelName is unset. An existing kernel keeps its name and benchmark, and the benchmark name given with it is
     * ignored (no benchmark is created). The space name is likewise stored only when the space is created. The
     * benchmark name must not be empty, also when the kernel exists. TuningInfo::inputData, when set, is stored as an
     * input of the kernel's benchmark (tuning_input, created without a description when the benchmark has no input
     * with that value), so the kernels of one benchmark share their inputs. The results are serialized with
     * KTT's current time unit (Tuner::SetTimeUnit), and the run stores that unit, so the results load back with the
     * same durations after the time unit has changed.
     * @param source The TuningInfo containing kernel fingerprint, space info, device info, and input data.
     * @param results Vector of KernelResult objects containing execution data to be stored.
     * @param options Output format and JSON indentation used to serialize the results.
     *                Defaults to JSON with an indentation of 2.
     * @throw KttException If source is invalid (see ValidateTuningInfoForSave), e.g. its benchmark name is empty.
     */
    void SaveResults(const TuningInfo &source, std::vector<KernelResult> results,
        SaveOptions options = {}) const override;

    /** @fn std::optional<std::vector<KernelResult>> SimpleGetBestResults(const TuningInfo& source, uint32_t limit = 50) const
     * Retrieves the best (fastest) kernel results for a given kernel and tuning configuration.
     * Queries the database for the best execution results matching the specified kernel, space and device. The names in
     * TuningInfo::spaceInfo are not used, but the TuningInfo is validated as for SaveResults. A stored run's
     * device matches when it is the same model (name, vendor and type), or, for CUDA only, when it has the same compute
     * capability major and a minor within +-1. Other compute APIs (OpenCL, Vulkan, C++) match by model only. Input data
     * is not used for filtering.
     * Each result is deserialized with the time unit stored on its run, as SaveResults describes. While a result is
     * deserialized, KTT's global time unit is switched to that unit and then restored, so this method is not
     * thread-safe with respect to other code that reads or sets the time unit.
     * @param source The TuningInfo containing kernel fingerprint, space info, and device info to search for.
     * @param limit Maximum number of results to return. Default is 50. A limit of 0 returns an empty list without
     *        looking the kernel up.
     * @return Vector of KernelResult objects sorted by the kernel duration stored at save time (tuning_result.duration,
     *         KernelResult::GetKernelDuration when the result was saved), fastest first. For JSON_T4 results the
     *         loaded GetKernelDuration is the original total duration, because that format keeps only the total.
     *         Empty when the kernel and space are stored but no run is on a matching device; std::nullopt (with an
     *         info message naming the kernel or the space) when the kernel or the space is not stored, i.e. the tuning
     *         problem does not exist yet.
     */
    std::optional<std::vector<KernelResult>> SimpleGetBestResults(const TuningInfo &source,
        uint32_t limit = 50) const override;

    /** @fn std::optional<std::vector<KernelResult>> GetBestResults(const GetBestResultsQuery& query) const
     * Retrieves the best kernel results using advanced query filters and predicates.
     * Allows complex queries with device and string (input data) predicates for fine-grained filtering.
     * Runs are paginated internally, and the best results of each page are merged by the kernel duration stored at
     * save time (tuning_result.duration), the same key SimpleGetBestResults orders by; equal durations keep the order
     * of the pages. Results are deserialized with the time unit stored on their run, with the same thread-safety caveat
     * as SimpleGetBestResults.
     * @param query A GetBestResultsQuery struct containing source info, optional device and string predicates,
     *              and a result limit.
     * @return Vector of KernelResult objects sorted by the stored kernel duration (fastest first), limited to the
     *         specified count. Empty for a limit of 0 (without a lookup) and when no run of the stored space passes
     *         the predicates; std::nullopt (with an info message) when the kernel or the space is not stored, i.e.
     *         the tuning problem does not exist yet.
     */
    std::optional<std::vector<KernelResult>> GetBestResults(const GetBestResultsQuery &query) const override;

    /** @fn std::optional<KernelStats> GetStatsForKernel(size_t kernelFingerprint) const
     * Retrieves statistical information for a given kernel.
     * Computes and returns counts of tuning spaces, devices, runs, and results associated with a kernel, together
     * with the kernel's name and the name of its benchmark.
     * @param kernelFingerprint The kernel fingerprint identifying the kernel.
     * @return Optional KernelStats containing the counts and names, or std::nullopt if the kernel is not found.
     */
    std::optional<KernelStats> GetStatsForKernel(size_t kernelFingerprint) const override;

    /** @fn size_t SyncFrom(const Database& other) const
     * Copies all tuning data from another Database into this database.
     * Every run the other database contains is copied over, together with its benchmark, kernel, tuning space, device
     * and results. The results are copied verbatim, together with the run's stored time unit. The benchmark, kernel and
     * space names are copied with them, but only applied when the kernel or space is new in this database: a kernel
     * that already exists here keeps its name and benchmark. A run's input is matched by value among the inputs of the
     * benchmark of this database's kernel, and created there, with its description, when it is missing. The other Database may
     * have been constructed from a path, an in-memory database or an existing connection. SyncFrom only reads runs
     * from it, but constructing it from a path writes to the file (it creates the schema when missing), so that file
     * must be writable (see Database(std::filesystem::path)). Runs are matched by their GUID, so runs that already
     * exist in this database are skipped; this makes the operation idempotent and safe to repeat. The copy runs inside
     * a single transaction, so a failure leaves this database unchanged.
     * @param other The Database to sync data from.
     * @return Number of runs newly added to this database.
     * @throw KttException If other is this database (or operates on the same file), or the sync fails.
     */
    size_t SyncFrom(const Database &other) const;

private:
    /// Number of runs GetBestResults and SyncFrom read per page, so a space or database with many runs is never loaded
    /// at once. It also bounds the run ids bound to one ResultRepository::ResultsByRunIds query.
    static constexpr size_t RunBatchSize = 500;

    /** @fn void OpenOrCreateDatabase() const
     * Opens an existing database connection or creates a new one if it doesn't exist.
     * Initializes the SQLite connection, enables foreign key constraints, and creates the database
     * schema if necessary.
     */
    void OpenOrCreateDatabase() const;

    /** @fn void CloseDatabase() const
     * Closes the current database connection and releases resources.
     */
    void CloseDatabase() const;

    /// The database file: the given path, ktt.db in the default data directory, or for a connection passed in, its main
    /// database file (":memory:" when it has none). Opened by OpenOrCreateDatabase and named in log messages.
    std::filesystem::path m_DatabasePath;
    /// The SQLite handle; null until OpenOrCreateDatabase succeeds. Mutable because opening and closing are const.
    mutable sqlite3 *m_Connection;
    bool m_OwnsConnection{true}; ///< Whether this instance owns Connection and must close it on destruction.
};
} // namespace ktt::db
