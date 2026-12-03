#include <Database/Remote/Utility/Wire/Source.h>

namespace ktt::db::wire
{

SaveSourceCodeRequest SaveSourceCodeRequest::From(const std::vector<SourceDefinition> &definitions)
{
    SaveSourceCodeRequest request;
    request.definitions.reserve(definitions.size());

    for (const auto &definition : definitions)
        request.definitions.push_back({definition.name, definition.source});

    return request;
}

void to_json(json &target, const SourceDefinitionIn &definition)
{
    target = json{{"name", definition.name}, {"source", definition.source}};
}

void to_json(json &target, const SaveSourceCodeRequest &request)
{
    target = json{{"definitions", request.definitions}};
}

} // namespace ktt::db::wire
