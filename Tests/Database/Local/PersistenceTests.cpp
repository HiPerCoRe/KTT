#include <catch.hpp>

#if defined(KTT_DATABASE)

// The local Database keeps its results in a SQLite file: what one instance saves, a later instance opened on the same
// file reads back. The test works with a temporary file in the system temp directory and deletes it afterwards.

#include <Database/Local/Database.h>

#include "../DatabaseTestHelpers.h"

using namespace ktt::db::test;

TEST_CASE("Database persists results across reopening the file", "Database")
{
    const auto path = std::filesystem::temp_directory_path() / "ktt_database_test_persistence.db";
    std::filesystem::remove(path);

    const auto tuningInfo = MakeTuningInfo();

    {
        const ktt::db::Database db(path);
        db.SaveResults(tuningInfo, {MakeResult("simpleKernel", 64, 7 * Millisecond)});
    }

    {
        const ktt::db::Database db(path);
        const auto loaded = db.SimpleGetBestResults(tuningInfo).value();

        REQUIRE(loaded.size() == 1);
        REQUIRE(loaded[0].GetKernelDuration() == 7 * Millisecond);
    }

    std::filesystem::remove(path);
}

#endif // KTT_DATABASE
