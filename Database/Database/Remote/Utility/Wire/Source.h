#pragma once

#include <string>
#include <vector>

#include <Api/Info/DatabaseTuningInfo.h>
#include <Database/Remote/Utility/Wire/Common.h>

namespace ktt::db::wire
{

/** @struct SourceDefinitionIn
 * One kernel definition's source code (SourceDefinitionIn in ktt_db.json).
 */
struct SourceDefinitionIn
{
    std::string name;
    std::string source;
};

/** @struct SaveSourceCodeRequest
 * The body of PUT /kernel/{kernel_fingerprint}/code (SaveSourceCodeRequest in ktt_db.json).
 */
struct SaveSourceCodeRequest
{
    std::vector<SourceDefinitionIn> definitions;

    static SaveSourceCodeRequest From(const std::vector<SourceDefinition> &definitions);
};

void to_json(json &target, const SourceDefinitionIn &definition);
void to_json(json &target, const SaveSourceCodeRequest &request);

} // namespace ktt::db::wire
