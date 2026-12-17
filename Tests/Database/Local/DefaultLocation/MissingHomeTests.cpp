#include <catch.hpp>

#if defined(KTT_DATABASE) && !defined(_MSC_VER)

// With neither XDG_DATA_HOME nor HOME set, the local Database has no default location for its file and the default
// constructor throws a KttException. Both variables are restored when the test ends.

#include <Api/KttException.h>
#include <Database/Local/Database.h>

#include "DefaultLocationTestHelpers.h"

using namespace ktt::db::test;

TEST_CASE("Database reports an error when no default location can be determined", "Database")
{
    const ScopedEnvironmentVariable xdgDataHome("XDG_DATA_HOME", std::nullopt);
    const ScopedEnvironmentVariable home("HOME", std::nullopt);

    REQUIRE_THROWS_AS(ktt::db::Database(), ktt::KttException);
}

#endif // KTT_DATABASE && !_MSC_VER
