#pragma once
#include <cstddef>
#include <set>
#include <string_view>
#include <vector>

#include <Kernel/KernelConstraint/KernelConstraint.h>
#include <Kernel/KernelDefinition.h>
#include <Kernel/KernelParameter.h>
#include <KttTypes.h>

namespace ktt
{

class FingerprintUtility
{
public:
    static std::size_t GetFingerprintOfParameters(const std::set<KernelParameter> &params);

    // The kernel fingerprint (TuningSpaceInfo::kernelFingerprint): the source of each definition is hashed and the
    // hashes are combined by GetFingerprintOfSourceHashes. The names of the definitions are not part of it.
    static std::size_t GetFingerprintOfDefinitions(const std::vector<const KernelDefinition *> &definitions);

    // The kernel fingerprint from the hashes of the sources of the definitions. The hashes are sorted and combined in
    // that order, so the fingerprint does not depend on the order of the definitions. Every hash is kept: the same
    // source twice gives another fingerprint than once. The remote database client calls it to compute the fingerprint
    // of source code it uploads, for which it has no KernelDefinition.
    static std::size_t GetFingerprintOfSourceHashes(std::vector<std::size_t> hashes);

    static std::size_t HashString(std::string_view value);
    static std::size_t HashFunction(std::size_t base, std::size_t value);

    // For each value of a parameter, its position among the values in ascending order. The space fingerprint uses the
    // rank in place of the index of the value, so that it does not depend on the order in which the values are listed.
    // Equal values keep the order in which they are listed.
    static std::vector<std::size_t> GetRanksOfValues(const std::vector<ParameterValue> &values);
};

} // namespace ktt
