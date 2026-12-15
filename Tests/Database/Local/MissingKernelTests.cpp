#include <catch.hpp>

#if defined(KTT_DATABASE)

#include <functional>

#include <Database/Local/Database.h>

#include "../DatabaseTestHelpers.h"

using namespace ktt::db::test;

TEST_CASE("Database returns nullopt for a kernel that was never saved", "Database")
{
    const ktt::db::Database db(std::filesystem::path(":memory:"));

    REQUIRE(db.SimpleGetBestResults(MakeTuningInfo()) == std::nullopt);
    REQUIRE(db.GetBestResults({MakeTuningInfo().spaceInfo, std::nullopt, std::nullopt, 10}) == std::nullopt);
}

TEST_CASE("Database returns nullopt for a tuning space that was never saved", "Database")
{
    const ktt::db::Database db(std::filesystem::path(":memory:"));
    const auto tuningInfo = MakeTuningInfo();
    db.SaveResults(tuningInfo, {MakeResult("kernel", 64, 5 * Millisecond)});

    auto otherSpace = tuningInfo;
    otherSpace.spaceInfo.parameterFingerprint = 12345;

    REQUIRE(db.SimpleGetBestResults(otherSpace) == std::nullopt);
    REQUIRE(db.GetBestResults({otherSpace.spaceInfo, std::nullopt, std::nullopt, 10}) == std::nullopt);
}

TEST_CASE("Database returns an empty list for a stored tuning problem without matching results", "Database")
{
    const ktt::db::Database db(std::filesystem::path(":memory:"));
    const auto tuningInfo = MakeTuningInfo();
    db.SaveResults(tuningInfo, {MakeResult("kernel", 64, 5 * Millisecond)});

    const ktt::db::GetBestResultsQuery noDevice{tuningInfo.spaceInfo,
        std::function<bool(const ktt::db::DeviceInfo &)>([](const ktt::db::DeviceInfo &) { return false; }),
        std::nullopt, 10};
    const auto loaded = db.GetBestResults(noDevice);
    REQUIRE(loaded.has_value());
    REQUIRE(loaded->empty());
}

TEST_CASE("A limit of 0 gives an empty list without a lookup", "Database")
{
    const ktt::db::Database db(std::filesystem::path(":memory:"));

    const auto simple = db.SimpleGetBestResults(MakeTuningInfo(), 0);
    REQUIRE(simple.has_value());
    REQUIRE(simple->empty());

    const auto query = db.GetBestResults({MakeTuningInfo().spaceInfo, std::nullopt, std::nullopt, 0});
    REQUIRE(query.has_value());
    REQUIRE(query->empty());
}

#endif // KTT_DATABASE
