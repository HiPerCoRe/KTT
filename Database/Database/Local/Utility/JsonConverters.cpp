#include <Database/Local/Database.h>
#include <Database/Local/Utility/JsonConverters.h>

namespace ktt::db
{

// Uses camelCase keys; a kernel without a name is written as null.
void to_json(nlohmann::json& j, const KernelStats& stats)
{
    j = nlohmann::json{
        {"spaceCount", stats.spaceCount},
        {"deviceCount", stats.deviceCount},
        {"runCount", stats.runCount},
        {"resultCount", stats.resultCount},
        {"name", stats.name ? nlohmann::json(*stats.name) : nlohmann::json(nullptr)},
        {"benchmarkName", stats.benchmarkName}
    };
}

// The four counts are required (nlohmann::json throws when one is missing). A missing or null name gives std::nullopt
// and a missing or null benchmarkName an empty string.
void from_json(const nlohmann::json& j, KernelStats& stats)
{
    j.at("spaceCount").get_to(stats.spaceCount);
    j.at("deviceCount").get_to(stats.deviceCount);
    j.at("runCount").get_to(stats.runCount);
    j.at("resultCount").get_to(stats.resultCount);

    if (const auto name = j.find("name"); name != j.end() && !name->is_null())
        stats.name = name->get<std::string>();
    else
        stats.name = std::nullopt;

    if (const auto benchmarkName = j.find("benchmarkName"); benchmarkName != j.end() && !benchmarkName->is_null())
        stats.benchmarkName = benchmarkName->get<std::string>();
    else
        stats.benchmarkName.clear();
}

} // namespace ktt::db
