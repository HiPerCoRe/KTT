#pragma once

namespace ktt::db
{

struct TuningInfo;

/** @fn void ValidateTuningInfo(const TuningInfo& tuningInfo)
 * Validates a TuningInfo before it is used to query tuning results. The benchmark name is not checked: lookups ignore
 * it, so it may be empty. Use ValidateTuningInfoForSave before saving.
 * The following invariants are enforced:
 *  - No fingerprint in spaceInfo may be zero.
 *  - The tuner name and version must not be empty.
 *  - The device name and type must not be empty.
 *  - When the compute API is CUDA, both CUDA compute capability versions must be set and no extensions may be set.
 *  - When the compute API is OpenCL or Vulkan, only the extensions must be set (no CUDA compute capabilities).
 *  - When the compute API is C++, none of the extensions or CUDA compute capabilities may be set.
 * @param tuningInfo The TuningInfo to validate.
 * @throw KttException If any of the invariants above is violated.
 */
void ValidateTuningInfo(const TuningInfo &tuningInfo);

/** @fn void ValidateTuningInfoForSave(const TuningInfo& tuningInfo)
 * Validates a TuningInfo before it is used to store tuning results: every invariant of ValidateTuningInfo, and the
 * benchmark name in spaceInfo must not be empty (it is required even when the kernel already exists and the name is
 * therefore not applied).
 * @param tuningInfo The TuningInfo to validate.
 * @throw KttException If any of the invariants is violated.
 */
void ValidateTuningInfoForSave(const TuningInfo &tuningInfo);

} // namespace ktt::db
