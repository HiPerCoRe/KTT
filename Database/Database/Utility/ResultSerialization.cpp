#include <sstream>

#include <pugixml.hpp>

#include <Api/KttException.h>
#include <Database/Utility/ResultSerialization.h>
#include <Database/Utility/ResultSerializationJsonT4.h>
#include <Database/Utility/TimeUnitGuard.h>
#include <Output/JsonConverters.h>
#include <Output/XmlConverters.h>

namespace ktt::db
{
std::string ResultSerialization::SerializeResult(const KernelResult& result, const ktt::OutputFormat format, const int indent)
{
    switch (format)
    {
    case ktt::OutputFormat::JSON_T4:
        return SerializeResultJsonT4(result, indent);
    case ktt::OutputFormat::XML:
    {
        // A document whose root is one KernelResult element, the element DeserializeResult reads back.
        pugi::xml_document document;
        AppendKernelResult(document, result);
        std::ostringstream stream;
        document.save(stream);
        return stream.str();
    }
    // Any other value is written as plain JSON.
    case ktt::OutputFormat::JSON:
    default:
        return nlohmann::json(result).dump(indent);
    }
}

KernelResult ResultSerialization::DeserializeResult(const std::string& text, const ktt::OutputFormat format)
{
    switch (format)
    {
    case ktt::OutputFormat::JSON_T4:
        return DeserializeResultJsonT4(text);
    case ktt::OutputFormat::XML:
    {
        pugi::xml_document document;
        document.load_string(text.c_str());
        return ParseKernelResult(document.child("KernelResult"));
    }
    // Any other value is read as plain JSON; malformed JSON throws nlohmann::json::parse_error.
    case ktt::OutputFormat::JSON:
    default:
        return nlohmann::json::parse(text).get<KernelResult>();
    }
}

KernelResult ResultSerialization::DeserializeResult(
    const std::string& text, const ktt::OutputFormat format, const TimeUnit timeUnit
)
{
    const TimeUnitGuard guard(timeUnit);
    return DeserializeResult(text, format);
}
} // namespace ktt::db
