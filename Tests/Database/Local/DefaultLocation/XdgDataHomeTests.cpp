#include <catch.hpp>

#if defined(KTT_DATABASE) && !defined(_MSC_VER)

// The default location of the local database file when XDG_DATA_HOME is set: XDG_DATA_HOME/ktt/ktt.db. The test points
// the variable at a temporary directory and removes the directory afterwards.

#include <filesystem>

#include <Database/Local/Database.h>

#include "DefaultLocationTestHelpers.h"

using namespace ktt::db::test;

TEST_CASE("Database defaults to XDG_DATA_HOME when it is set", "Database")
{
    const auto dataHome = std::filesystem::temp_directory_path() / "ktt_database_test_xdg_data_home";
    std::filesystem::remove_all(dataHome);

    {
        const ScopedEnvironmentVariable xdgDataHome("XDG_DATA_HOME", dataHome.string());
        const ktt::db::Database db;
    }

    REQUIRE(std::filesystem::exists(dataHome / "ktt" / "ktt.db"));

    std::filesystem::remove_all(dataHome);
}

#endif // KTT_DATABASE && !_MSC_VER
