#include <catch.hpp>

// The space fingerprint (ConfigurationTree::GetConfigurationFingerprint) of tuning spaces written by hand. It does not
// depend on the order in which the values of a parameter or the constraints are listed, it changes when the set of
// configurations changes, and for values listed in ascending order it equals fixed numbers. The tests build the
// configuration tree directly, without a kernel or a device. Not remote-specific: the fingerprint is KTT's, so this
// runs in every build.

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <Kernel/KernelConstraint/BasicConstraint.h>
#include <Kernel/KernelParameter.h>
#include <Kernel/KernelParameterGroup.h>
#include <KttTypes.h>
#include <TuningRunner/ConfigurationTree.h>

namespace
{

using Values = std::vector<ktt::ParameterValue>;

// The values of an unsigned integer parameter, the most common kind in the tests below.
Values Unsigned(const std::vector<uint64_t>& values)
{
    return Values(values.cbegin(), values.cend());
}

// One group of parameters and the constraints added with Constrain, which refer to parameters by their index in the
// constructor's list. The parameters are given in the order of their names, as a kernel keeps them. BuildTree
// builds the configuration tree of the group and Fingerprint returns its space fingerprint.
struct Space
{
    explicit Space(const std::vector<std::pair<std::string, Values>>& parameters)
    {
        for (const auto& parameter : parameters)
        {
            m_Parameters.push_back(std::make_unique<ktt::KernelParameter>(parameter.first, parameter.second, "", false));
        }
    }

    void Constrain(const std::vector<size_t>& parameterIndices, ktt::ConstraintFunction function)
    {
        std::vector<const ktt::KernelParameter*> parameters;

        for (const size_t index : parameterIndices)
        {
            parameters.push_back(m_Parameters[index].get());
        }

        m_Constraints.push_back(std::make_unique<ktt::BasicConstraint>(parameters, function));
    }

    ktt::ConfigurationTree BuildTree() const
    {
        std::vector<const ktt::KernelParameter*> parameters;
        std::vector<const ktt::KernelConstraint*> constraints;

        for (const auto& parameter : m_Parameters)
        {
            parameters.push_back(parameter.get());
        }

        for (const auto& constraint : m_Constraints)
        {
            constraints.push_back(constraint.get());
        }

        const ktt::KernelParameterGroup group("group", parameters, constraints);
        ktt::ConfigurationTree tree;
        tree.Build(group);
        return tree;
    }

    size_t Fingerprint() const
    {
        return BuildTree().GetConfigurationFingerprint();
    }

    std::vector<std::unique_ptr<ktt::KernelParameter>> m_Parameters;
    std::vector<std::unique_ptr<ktt::KernelConstraint>> m_Constraints;
};

// A constraint over two parameters: keeps the configurations in which the first value is smaller than the second.
bool FirstIsSmaller(const std::vector<uint64_t>& values)
{
    return values[0] < values[1];
}

} // namespace

TEST_CASE("Space fingerprint does not depend on the order of the values of a parameter", "[SpaceFingerprint]")
{
    SECTION("Without a constraint")
    {
        const Space ascending({{"A", Unsigned({8, 16, 32, 64})}, {"B", Unsigned({1, 2})}});
        const Space reversed({{"A", Unsigned({64, 32, 16, 8})}, {"B", Unsigned({2, 1})}});
        const Space mixed({{"A", Unsigned({32, 8, 64, 16})}, {"B", Unsigned({1, 2})}});

        REQUIRE(ascending.Fingerprint() == reversed.Fingerprint());
        REQUIRE(ascending.Fingerprint() == mixed.Fingerprint());
    }

    SECTION("With a constraint")
    {
        Space ascending({{"A", Unsigned({1, 2})}, {"B", Unsigned({1, 2, 3})}});
        ascending.Constrain({0, 1}, FirstIsSmaller);
        Space mixed({{"A", Unsigned({2, 1})}, {"B", Unsigned({3, 1, 2})}});
        mixed.Constrain({0, 1}, FirstIsSmaller);

        REQUIRE(ascending.BuildTree().GetConfigurationsCount() == 3);
        REQUIRE(mixed.BuildTree().GetConfigurationsCount() == 3);
        REQUIRE(ascending.Fingerprint() == mixed.Fingerprint());
    }

    SECTION("With values of other types")
    {
        const Space doubles({{"A", Values{0.5, 1.5, 2.5}}});
        const Space doublesMixed({{"A", Values{2.5, 0.5, 1.5}}});
        REQUIRE(doubles.Fingerprint() == doublesMixed.Fingerprint());

        const Space strings({{"A", Values{std::string("fast"), std::string("precise"), std::string("safe")}}});
        const Space stringsMixed({{"A", Values{std::string("safe"), std::string("fast"), std::string("precise")}}});
        REQUIRE(strings.Fingerprint() == stringsMixed.Fingerprint());

        const Space negative({{"A", Values{int64_t{-2}, int64_t{-1}, int64_t{3}}}});
        const Space negativeMixed({{"A", Values{int64_t{3}, int64_t{-2}, int64_t{-1}}}});
        REQUIRE(negative.Fingerprint() == negativeMixed.Fingerprint());
    }
}

TEST_CASE("Space fingerprint tells different tuning spaces apart", "[SpaceFingerprint]")
{
    const Space space({{"A", Unsigned({8, 16, 32})}, {"B", Unsigned({1, 2})}});

    SECTION("Another value")
    {
        const Space other({{"A", Unsigned({8, 16, 64})}, {"B", Unsigned({1, 2})}});
        REQUIRE(space.Fingerprint() != other.Fingerprint());
    }

    SECTION("One value more")
    {
        const Space other({{"A", Unsigned({8, 16, 32, 64})}, {"B", Unsigned({1, 2})}});
        REQUIRE(space.Fingerprint() != other.Fingerprint());
    }

    SECTION("A constraint that removes configurations")
    {
        Space other({{"A", Unsigned({8, 16, 32})}, {"B", Unsigned({1, 2})}});
        other.Constrain({1, 0}, FirstIsSmaller);
        REQUIRE(other.BuildTree().GetConfigurationsCount() == space.BuildTree().GetConfigurationsCount());

        Space smaller({{"A", Unsigned({1, 2})}, {"B", Unsigned({1, 2})}});
        const size_t unconstrained = smaller.Fingerprint();
        smaller.Constrain({0, 1}, FirstIsSmaller);
        REQUIRE(smaller.BuildTree().GetConfigurationsCount() == 1);
        REQUIRE(smaller.Fingerprint() != unconstrained);
    }
}

TEST_CASE("Space fingerprint does not depend on how the constraints are written", "[SpaceFingerprint]")
{
    // The levels of a tree follow the parameter names, not the order in which a constraint lists its parameters or
    // the order in which the constraints were added.
    const auto firstIsLarger = [](const std::vector<uint64_t>& values) { return values[0] > values[1]; };
    const auto bothSmall = [](const std::vector<uint64_t>& values) { return values[0] + values[1] < 5; };

    SECTION("Parameters of a constraint listed in another order")
    {
        Space ab({{"A", Unsigned({1, 2})}, {"B", Unsigned({1, 2, 3})}});
        ab.Constrain({0, 1}, FirstIsSmaller);

        Space ba({{"A", Unsigned({1, 2})}, {"B", Unsigned({1, 2, 3})}});
        ba.Constrain({1, 0}, firstIsLarger);

        REQUIRE(ab.BuildTree().GetConfigurationsCount() == ba.BuildTree().GetConfigurationsCount());
        REQUIRE(ab.Fingerprint() == ba.Fingerprint());
    }

    SECTION("Constraints over the same parameters added in another order")
    {
        Space first({{"A", Unsigned({1, 2})}, {"B", Unsigned({1, 2, 3})}});
        first.Constrain({0, 1}, FirstIsSmaller);
        first.Constrain({1, 0}, bothSmall);

        Space second({{"A", Unsigned({1, 2})}, {"B", Unsigned({1, 2, 3})}});
        second.Constrain({1, 0}, bothSmall);
        second.Constrain({0, 1}, FirstIsSmaller);

        REQUIRE(first.BuildTree().GetConfigurationsCount() == 2);
        REQUIRE(first.Fingerprint() == second.Fingerprint());
    }
}

TEST_CASE("Space fingerprint of values in ascending order is the one from before the values were ordered", "[SpaceFingerprint]")
{
    // The walk over the tree hashes the rank of each value among the values of its parameter. For values listed in
    // ascending order the rank equals the index in the list, so these numbers are also what a walk hashing the index
    // gives. Fixing them makes sure that fingerprints already stored in a database keep matching.
    const Space plain({{"A", Unsigned({8, 16, 32, 64})}, {"B", Unsigned({1, 2})}});
    REQUIRE(plain.Fingerprint() == 10958339871431978283ull);

    Space constrained({{"A", Unsigned({1, 2})}, {"B", Unsigned({1, 2, 3})}});
    constrained.Constrain({0, 1}, FirstIsSmaller);
    REQUIRE(constrained.Fingerprint() == 1012068213747268197ull);
}
