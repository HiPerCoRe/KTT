# Database usage example

This walks through how `ktt::db::Database` is actually used, following the
end-to-end example in
[/Examples/Database/CoulombSum3dLocal/CoulombSum3dLocal.cpp](../Examples/Database/CoulombSum3dLocal/CoulombSum3dLocal.cpp).
The kernel, data and tuning space it shares with the remote variant are in
[/Examples/Database/Common/CoulombSum3dDatabaseExample.h](../Examples/Database/Common/CoulombSum3dDatabaseExample.h).

All database interaction lives in that example's `Run()` method. The snippets
below are grouped by usage — each is an independent operation, not a required
sequence.

## Prerequisites

Build with the database option so `KTT_DATABASE` is defined and the header is
pulled in (see [README.md](README.md)):

```
premake5 gmake --database
```

## Common setup

Opening the database is needed for every operation, including
[syncing](#sync-from-another-database). Describing the tuning problem is only
needed for getting and saving results — syncing works purely on database files
and skips it.

### Open the database

Always needed. The example opens the file given with `--db`, or the default
database when the option is missing. The default constructor uses
`~/.local/share/ktt/ktt.db` on Linux (`$XDG_DATA_HOME/ktt/ktt.db` when set) and
`%LOCALAPPDATA%\ktt\ktt.db` on Windows, creating the directory and schema if
needed:

```cpp
const ktt::db::Database db = m_dbPath.empty()
    ? ktt::db::Database()
    : ktt::db::Database(m_dbPath);
```

An already-open `sqlite3` connection can also be adopted.

To store the results on a ktt-db server instead, build with `--remote-database`
and open a `RemoteDatabase`, as the remote variant
[/Examples/Database/CoulombSum3dRemote/CoulombSum3dRemote.cpp](../Examples/Database/CoulombSum3dRemote/CoulombSum3dRemote.cpp)
does. It needs an API key from the web app's settings, given by the application
or read from the file `api-key` next to the default local database. The server
is fixed at build time (`--remote-database-host`, default
`https://supercuda.fi.muni.cz:8443`, reachable only on the FI MUNI VPN). The key
decides the realms; see [README.md](README.md#remote-database). The rest of the
example works the same with it, apart from the differences listed there (for
example, `SyncFrom` is local only, and a limit above 1000 throws). The remote
variant also uses `GetStatsForKernel`, the remote-only `QueryResults` and the
source code upload.

```cpp
#include <Database/Remote/RemoteDatabase.h>

const ktt::db::RemoteDatabase db;   // reads ~/.local/share/ktt/api-key (throws if it is missing or empty)

// or, with the key from the application (keep it out of the source code):
const char* apiKey = std::getenv("KTT_DB_API_KEY");
const ktt::db::RemoteDatabase db2(apiKey != nullptr ? apiKey : "");   // throws if empty
```

Both classes implement `ktt::db::IDatabase`, so a function that takes a
`const ktt::db::IDatabase&` works with either.

### Describe the tuning problem

Needed for getting and saving results. `GetDatabaseTuningInfo` produces the
`TuningInfo` that keys those operations — it carries the kernel fingerprint,
tuning-space info and device info. Lookups do not need a benchmark name, so
the example uses it as it is:

```cpp
const auto tuningInfo = m_tuner->GetDatabaseTuningInfo(m_kernel);
```

## Get stored results

Query the fastest stored results for a tuning problem. The simple form returns
them directly (up to `limit`, default 50), fastest stored kernel duration first. Both
forms return `std::nullopt` when the kernel or its tuning space is not stored yet, so a
new tuning problem is told apart from a known one without matching results (an empty
list). It
uses results from the same device model, and on CUDA also from other models
with the same compute capability major version and a minor version at most one
apart (see [README.md](README.md#load-results-and-stats)):

```cpp
const auto simpleResults = db.SimpleGetBestResults(tuningInfo, 50);
```

For finer control, `GetBestResults` takes a `GetBestResultsQuery` with optional
device and input-data predicates. Here it restricts to CUDA devices:

```cpp
const ktt::db::GetBestResultsQuery query{
    tuningInfo.spaceInfo,
    std::function<bool(const ktt::db::DeviceInfo &)>([](const ktt::db::DeviceInfo &device) {
        return device.computeApi == ktt::ComputeApi::CUDA;
    }),
    std::nullopt, // no input-data filter
    50            // limit
};
const auto queryResults = db.GetBestResults(query);

if (!simpleResults)
{
    std::cout << "This tuning problem is not in the database yet." << std::endl;
}
else
{
    std::cout << "Loaded " << simpleResults->size() << " best result(s) from the database "
              << "(" << queryResults.value_or(std::vector<ktt::KernelResult>{}).size()
              << " via CUDA-filtered query)." << std::endl;
}
```

Loading reads the stored durations in the time unit the results were saved
with, so the loaded durations are right whatever unit `Tuner::SetTimeUnit` sets
when loading (see [README.md](README.md#time-unit)).

A retrieved `KernelResult` can be turned back into a configuration and executed
directly, avoiding a full tuning sweep when a good config is already known.
Running a configuration is a KTT operation (`Tuner::Run`), not a database one —
the database only supplies the configuration. With profiling on, one `Run` is
one profiling pass, so the example repeats it until no pass remains:

```cpp
if (simpleResults && !simpleResults->empty())
{
    const auto bestConfig = simpleResults->front().GetConfiguration();
    ktt::KernelResult bestResult;
    do
    {
        bestResult = m_tuner->Run(m_kernel, bestConfig, {});
    }
    while (bestResult.HasRemainingProfilingRuns());
    std::cout << "Re-ran best known configuration: "
              << bestResult.GetTotalDuration() << " ns" << std::endl;
}
```

## Tune and save the results

The results you save come from a tuning run. Tuning (`Tuner::Tune`) is a KTT
operation, not part of the database — `SaveResults` simply persists the results
it produced, so a tuning run must happen first. `inputData` attaches free-form
input data, stored once per benchmark and shared by its kernels (later
filterable via the `inputPredicate` in a `GetBestResultsQuery`); `SaveOptions` controls the stored serialization format
and JSON indentation. The run also stores the time unit active in KTT, which is
used to read the durations back. A save needs a benchmark name, which
`GetDatabaseTuningInfo` does not set, so the example sets it (`BenchmarkName`
is `"CoulombSum3d"`); `SaveResults` throws when it is empty. The kernel gets no
name, so the name of the compute API (`CUDA`, `OpenCL`, `Vulkan` or `C++`) is
stored for it:

```cpp
const auto results = m_tuner->Tune(m_kernel, std::move(m_stopCondition), m_preciseParams);

auto save = m_tuner->GetDatabaseTuningInfo(m_kernel);
save.spaceInfo.benchmarkName = BenchmarkName;
save.inputData = GetInputData();   // "atoms=<count>;gridSize=<width>"
db.SaveResults(save, results, {ktt::OutputFormat::JSON, 2});
```

The trailing `{ktt::OutputFormat::JSON, 2}` is the `SaveOptions`: the output
format (`JSON`, `JSON_T4` or `XML`) and the JSON indentation. These two values
are the defaults, so `db.SaveResults(save, results)` stores the same.

### Name the kernel and the tuning space

The local example sets neither name; the remote example names its tuning space.
Before saving, the kernel and the tuning space can be given a human-readable name. Both are optional and unset by default; a kernel
without a name gets the name of its compute API:

```cpp
save.spaceInfo.kernelName = "Coulomb sum 3D (CUDA)";
save.spaceInfo.spaceName = "Default search space";
```

A name, and the benchmark of a kernel, is stored only on the first save that
creates the kernel or space; a later save with the same fingerprints never
changes it. The kernel and benchmark names come back in `KernelStats::name` and
`KernelStats::benchmarkName` (see [Reading stats for a kernel](#reading-stats-for-a-kernel)).

## Sync from another database

Needs an open database.
Merges every run from another database file into the local one, with each
run's time unit. Runs are matched by GUID, so existing runs are skipped —
idempotent and safe to repeat. The other file is only read by the sync, but
opening it as a `Database` creates its schema when missing, so it must be
writable. In the example the path comes from the
`--db-sync` CLI option, and the sync only runs when that option is given:

```cpp
if (!m_dbSyncPath.empty())
{
    db.SyncFrom(ktt::db::Database(m_dbSyncPath));   // returns the number of runs newly added
}
```

## Public API reference

From [Database/Local/Database.h](Database/Local/Database.h):

| Method | Purpose |
| --- | --- |
| `Database()` | Open/create the default DB (`~/.local/share/ktt/ktt.db` on Linux, `%LOCALAPPDATA%\ktt\ktt.db` on Windows). |
| `Database(std::filesystem::path)` | Open/create a DB at a custom path. |
| `Database(sqlite3*)` | Adopt an already-open connection (not owned; caller closes it). |
| `SaveResults(tuningInfo, results, options = {})` | Persist a run's `KernelResult`s with the active time unit; `spaceInfo.benchmarkName` must not be empty. |
| `SimpleGetBestResults(tuningInfo, limit = 50)` | Fastest stored results for a tuning problem on a matching device; the benchmark name is ignored and may be empty. `std::nullopt` when the kernel or space is not stored. |
| `GetBestResults(query)` | Best results with device / input-data predicates; `std::nullopt` when the kernel or space is not stored. |
| `GetStatsForKernel(kernelFingerprint)` | Aggregate counts (spaces, devices, runs, results), the kernel name and the benchmark name; `std::nullopt` if unknown. |
| `SyncFrom(const Database&)` | Merge runs from another DB (path, in-memory or connection) by GUID; returns count added. |

`Database` implements [Database/IDatabase.h](Database/IDatabase.h), which has
`SaveResults`, `SimpleGetBestResults`, `GetBestResults` and `GetStatsForKernel`
(not `SyncFrom`). With `--remote-database`,
[Database/Remote/RemoteDatabase.h](Database/Remote/RemoteDatabase.h) adds:

| Method | Purpose |
| --- | --- |
| `RemoteDatabase(options = {})`, `RemoteDatabase(apiKey, options = {})` | Client for the ktt-db server fixed at build time (`GetHost()`); the first reads the API key from the key file (`GetDefaultApiKeyPath()`). Does not contact the server. `RemoteDatabaseOptions` sets timeouts, retries and TLS. |
| `SaveResults`, `SimpleGetBestResults`, `GetBestResults`, `GetStatsForKernel` | As for `Database`, on the server; the differences are listed in [README.md](README.md#remote-database). |
| `QueryResults(query)` | Remote only: one page of the results matching a filter over everything the API key can see, with run, device, kernel and input; see [README.md](README.md#result-query-remote-only). |
| `SaveSourceCode(kernelFingerprint, definitions)` | Upload the kernel source code for the web app (from `Tuner::GetKernelSources`); `true` if stored now, `false` if the server had it. See [README.md](README.md#kernel-source-code). |
| `MakeSourceCodeProvider(tuner, kernels)` | A `RemoteDatabaseOptions::sourceCodeProvider`, so that `SaveResults` uploads the code of these kernels when the server has none. |

### Reading stats for a kernel

Not used by the local example; the remote example prints the stats like this:

```cpp
if (const auto stats = db.GetStatsForKernel(tuningInfo.spaceInfo.kernelFingerprint))
{
    std::cout << "Server has " << stats->runCount << " run(s) with " << stats->resultCount
              << " result(s) of this kernel (" << stats->name.value_or("unnamed") << " in benchmark "
              << stats->benchmarkName << ") on " << stats->deviceCount << " device(s)." << std::endl;
}
else
{
    std::cout << "Server has no runs of this kernel yet." << std::endl;
}
```

`KernelStats` holds the counts `spaceCount`, `deviceCount` (distinct device
models), `runCount` and `resultCount`, the kernel name in `name` and the
benchmark name in `benchmarkName`. `std::nullopt` means the kernel is not stored.
