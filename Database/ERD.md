# Database ERD

Entity-relationship diagram of the SQLite schema created by `Schema::CreateIfNotExists`
(see [Database/Local/Schema/Schema.cpp](Database/Local/Schema/Schema.cpp)).

```mermaid
erDiagram
    compute_api {
        INTEGER id PK
        TEXT name UK "NOT NULL"
    }

    output_format {
        INTEGER id PK
        TEXT name UK "NOT NULL"
    }

    device_info {
        INTEGER id PK "AUTOINCREMENT"
        TEXT name "NOT NULL"
        TEXT vendor "NOT NULL"
        TEXT type "NOT NULL"
        TIMESTAMP created_at "DEFAULT CURRENT_TIMESTAMP"
    }

    device_api {
        INTEGER id PK "AUTOINCREMENT"
        INTEGER compute_api_id FK "NOT NULL"
        INTEGER version_major "NOT NULL DEFAULT -1"
        INTEGER version_minor "NOT NULL DEFAULT -1"
        TEXT extensions "NOT NULL DEFAULT ''"
    }

    device {
        INTEGER id PK "AUTOINCREMENT"
        INTEGER device_info_id FK "NOT NULL"
        INTEGER device_api_id FK "NOT NULL"
        TEXT device_identifier "NOT NULL DEFAULT ''"
        TEXT driver_version "NOT NULL DEFAULT ''"
    }

    tuner {
        INTEGER id PK "AUTOINCREMENT"
        TEXT name "NOT NULL"
        TEXT version "NOT NULL"
    }

    tuning_benchmark {
        INTEGER id PK "AUTOINCREMENT"
        TEXT name UK "NOT NULL"
        TIMESTAMP created_at "DEFAULT CURRENT_TIMESTAMP"
    }

    tuning_input {
        INTEGER id PK "AUTOINCREMENT"
        INTEGER benchmark_id FK "NOT NULL"
        TEXT value "NOT NULL"
        TEXT description "nullable"
        TIMESTAMP created_at "DEFAULT CURRENT_TIMESTAMP"
    }

    tuning_kernel {
        INTEGER id PK "AUTOINCREMENT"
        TEXT kernel_fingerprint UK "NOT NULL"
        TEXT name "nullable"
        INTEGER benchmark_id FK "NOT NULL"
        TIMESTAMP created_at "DEFAULT CURRENT_TIMESTAMP"
    }

    tuning_space {
        INTEGER id PK "AUTOINCREMENT"
        INTEGER kernel_id FK "NOT NULL"
        TEXT parameter_fingerprint "NOT NULL"
        TEXT space_fingerprint "NOT NULL"
        TEXT name "nullable"
        TIMESTAMP created_at "DEFAULT CURRENT_TIMESTAMP"
    }

    tuning_run {
        INTEGER id PK "AUTOINCREMENT"
        BLOB guid UK "NOT NULL"
        INTEGER space_id FK "NOT NULL"
        INTEGER device_id FK "NOT NULL"
        INTEGER tuner_id FK "NOT NULL"
        INTEGER output_format_id FK "NOT NULL"
        TEXT time_unit "NOT NULL CHECK"
        INTEGER input_id FK "nullable"
        TIMESTAMP created_at "DEFAULT CURRENT_TIMESTAMP"
    }

    tuning_result {
        INTEGER id PK "AUTOINCREMENT"
        INTEGER run_id FK "NOT NULL"
        INTEGER duration "NOT NULL"
        TEXT result "NOT NULL"
    }

    compute_api   ||--o{ device_api    : "compute_api_id"
    device_info   ||--o{ device        : "device_info_id"
    device_api    ||--o{ device        : "device_api_id"
    tuning_benchmark ||--o{ tuning_kernel : "benchmark_id"
    tuning_benchmark ||--o{ tuning_input  : "benchmark_id"
    tuning_kernel ||--o{ tuning_space  : "kernel_id"
    tuning_input  |o--o{ tuning_run    : "input_id"
    tuning_space  ||--o{ tuning_run    : "space_id"
    device        ||--o{ tuning_run    : "device_id"
    tuner         ||--o{ tuning_run    : "tuner_id"
    output_format ||--o{ tuning_run    : "output_format_id"
    tuning_run    ||--o{ tuning_result : "run_id"
```

## Notes

- `compute_api` and `output_format` are seeded lookup tables:
  - `compute_api`: `OpenCL` (1), `CUDA` (2), `Vulkan` (3), `Cpp` (4)
  - `output_format`: `JSON` (1), `JSON_T4` (2), `XML` (3)
- Unique constraints (beyond the marked `UK` columns):
  - `device_info` — unique on `(name, vendor, type)`
  - `device_api` — unique on `(compute_api_id, version_major, version_minor, extensions)`
  - `device` — unique on `(device_info_id, device_api_id, device_identifier, driver_version)`
  - `tuner` — unique on `(name, version)`
  - `tuning_space` — unique on `(space_fingerprint, parameter_fingerprint, kernel_id)`
  - `tuning_input` — unique on `(benchmark_id, value)`
- `device` is where a run executed: a physical device (`device_info` model + `device_identifier`) running a given
  compute API (`device_api`) and driver version. A new row appears when any of these changes (another card, a driver
  update, …). Typical comparisons, all on the one `device` row a run points to:
  - exact same environment: `tuning_run.device_id = ?`
  - same model: `device.device_info_id = ?`
  - same model, API and driver on any card: `device_info_id`, `device_api_id` and `driver_version` equal
  - same physical card on any driver: `device_info_id` and `device_identifier` equal
- `device.device_identifier` is the persistent hardware identifier of the device (the device UUID reported by the
  compute API, e.g. `GPU-<uuid>` for CUDA), from `ktt::DeviceInfo::GetDeviceIdentifier()` via
  `ktt::db::DeviceInfo::deviceIdentifier`.
- `device.driver_version` comes from `ktt::DeviceInfo::GetDriverVersion()` (NVML for CUDA, `CL_DRIVER_VERSION` for
  OpenCL, `VkPhysicalDeviceDriverProperties::driverInfo` for Vulkan 1.2+).
- No column that is part of a unique index is nullable, because SQLite treats every `NULL` as distinct in unique
  indexes and would let duplicate rows through. Unknown or not applicable values are stored as placeholders and read
  back as unset (`std::nullopt` / empty string) in `ktt::db::DeviceInfo`:
  - `device_api.version_major` / `version_minor`: `-1` for devices without a CUDA compute capability
  - `device_api.extensions`: `''` for devices without extensions (CUDA, C++)
  - `device.device_identifier`: `''` when the compute API does not expose a UUID (e.g. the C++/CPU backend)
  - `device.driver_version`: `''` when unknown or not applicable (e.g. the C++/CPU backend)
- The fingerprint columns (`kernel_fingerprint`, `parameter_fingerprint`, `space_fingerprint`) are `TEXT` holding the
  decimal value, because a `size_t` can exceed SQLite's signed 64-bit `INTEGER`.
- `tuner` records the tuner that produced a run, from `ktt::db::TuningInfo::tuner` (name is always `KTT`, version is
  `ktt::GetKttVersionString()`).
- The hierarchy is benchmark → kernel → space → run → result. A `tuning_benchmark` is a named problem (for example
  `CoulombSum3d`); its name comes from `ktt::db::TuningSpaceInfo::benchmarkName`, which a save requires (lookups ignore it). A
  `tuning_kernel` is one implementation of the benchmark, identified by its `kernel_fingerprint` (so CUDA and OpenCL
  implementations of one benchmark are two kernels under the same benchmark). The benchmark of a kernel is set only
  when the kernel is created; a later save of the same fingerprint with another benchmark name keeps the original
  benchmark.
- `tuning_kernel.name` comes from `ktt::db::TuningSpaceInfo::kernelName`. When it is unset, the name of the compute
  API of the run's device is stored (`CUDA`, `OpenCL`, `Vulkan` or `C++`). `tuning_space.name` is optional, from
  `spaceName`. A name is stored only when the row is created; a later save with the same fingerprints never changes
  it.
- `tuning_input` holds the input data values of a benchmark, from `ktt::db::TuningInfo::inputData`. The input of a
  run is created under the benchmark of the run's kernel (the benchmark the kernel already belongs to, when the kernel
  exists), so the kernels of one benchmark share the same input row for the same value. `tuning_run.input_id` is
  `NULL` when the run has no input data. KTT never sets `description`; it is copied by `SyncFrom`.
- The schema is not migrated: a database file written before benchmarks, kernels and inputs existed (it has the
  table `tuning_source`) is refused when it is opened and must be recreated. The same holds for files written before
  the name and time unit columns existed.
- `tuning_run.time_unit` is the KTT time unit (`TimeConfiguration`, set by `Tuner::SetTimeUnit`) that was active
  when the run was saved: one of `nanoseconds`, `microseconds`, `milliseconds`, `seconds` (enforced by a `CHECK`
  constraint; the same lowercase names the ktt-db server uses). The durations inside the serialized
  `tuning_result.result` texts are in this unit, and loading a result deserializes it with this unit, whatever unit
  is active at load time. `tuning_result.duration` is the kernel duration in nanoseconds, independent of the time
  unit, and orders the best results.
- A `tuning_run` is uniquely identified across databases by its `guid`, which is what
  `SyncFrom` uses to skip already-imported runs.
- `SyncFrom` copies each run together with its time unit, its `device` (including device identifier and driver
  version), `tuner`, the names of its kernel and space and the name of the kernel's benchmark (applied only when the kernel or
  space is new in the target), and its input value and description. The input is found or created under the
  benchmark of the kernel in the target; the description is copied only when the input is created.
