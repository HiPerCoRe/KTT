#pragma once

#include <string>
#include <vector>

#include <Api/Info/DatabaseTuningInfo.h>
#include <Database/Remote/Utility/Wire/Common.h>

namespace ktt::db::wire
{

/** @struct SourceDefinitionIn
 * One kernel definition's source code.
 */
struct SourceDefinitionIn
{
    std::string name;
    std::string source;
};

/** @struct SaveSourceCodeRequest
 * The body of PUT /kernel/{kernel_fingerprint}/code.
 */
struct SaveSourceCodeRequest
{
    std::vector<SourceDefinitionIn> definitions;

    /** @fn static SaveSourceCodeRequest From(const std::vector<SourceDefinition>& definitions)
     * Copies each definition's name and source unchanged, in the given order.
     */
    static SaveSourceCodeRequest From(const std::vector<SourceDefinition> &definitions);
};

void to_json(json &target, const SourceDefinitionIn &definition);
void to_json(json &target, const SaveSourceCodeRequest &request);

} // namespace ktt::db::wire
