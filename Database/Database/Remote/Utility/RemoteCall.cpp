#include <string>

#include <Database/Remote/Utility/RemoteCall.h>

namespace ktt::db
{

namespace
{

using json = nlohmann::json;

// Longest part of a response body quoted in an exception message.
constexpr size_t MaxQuotedBodyLength = 300;

// The text cut to MaxQuotedBodyLength bytes, with "..." appended when it was cut.
std::string Quote(const std::string &text)
{
    if (text.size() <= MaxQuotedBodyLength)
        return text;

    return text.substr(0, MaxQuotedBodyLength) + "...";
}

// Whether a parsed body is an error body of the ktt-db server API: a JSON object with a string "error".
bool IsErrorBody(const json &parsed)
{
    return parsed.is_object() && parsed.contains("error") && parsed["error"].is_string();
}

// The string "code" of a ktt-db error body, or empty when it has none.
std::string GetErrorCode(const json &errorBody)
{
    if (errorBody.contains("code") && errorBody["code"].is_string())
        return errorBody["code"].get<std::string>();

    return {};
}

// The server's explanation of an error response: the "error" (and "code") of an ApiErrorBody, or the start of the
// body when it is something else, e.g. the HTML page of a proxy.
std::string DescribeErrorBody(const std::string &body)
{
    const json parsed = json::parse(body, nullptr, false);

    if (IsErrorBody(parsed))
    {
        std::string text = parsed["error"].get<std::string>();
        const std::string code = GetErrorCode(parsed);

        if (!code.empty())
            text += " (code " + code + ")";

        return Quote(text);
    }

    if (body.empty())
        return "empty response body";

    return "response body is not a ktt-db error: " + Quote(body);
}

} // namespace

std::optional<json> CallRemote(const RemoteClient &client, const std::string &operation, const std::string_view method,
    const std::string &path, const json *body, const bool notFoundIsEmpty, long *status, std::string *notFoundCode)
{
    HttpResponse response;

    try
    {
        response = client.Send(method, path, body != nullptr ? body->dump() : std::string(), RetryPolicy::Idempotent);
    }
    catch (const KttException &error)
    {
        // No response was received (RemoteClient has made the retries it may): the message gets the operation as its
        // prefix, with the API key redacted.
        throw KttException(operation + " failed: " + client.Redact(error.what()));
    }

    // Only a 404 with a ktt-db error body means "not found"; any other 404 (e.g. from a proxy) is thrown below.
    if (response.status == 404 && notFoundIsEmpty)
    {
        const json errorBody = json::parse(response.body, nullptr, false);

        if (IsErrorBody(errorBody))
        {
            if (notFoundCode != nullptr)
                *notFoundCode = GetErrorCode(errorBody);

            return std::nullopt;
        }
    }

    const std::string request = std::string(method) + " " + path;

    if (response.status != 200 && response.status != 201)
    {
        throw KttException(operation + " failed: HTTP " + std::to_string(response.status) + " from " + request + ": "
            + DescribeErrorBody(client.Redact(response.body)));
    }

    json parsed = json::parse(response.body, nullptr, false);

    if (!parsed.is_object())
    {
        throw KttException(operation + " failed: the body of HTTP " + std::to_string(response.status) + " from "
            + request + " is not a JSON object: " + Quote(client.Redact(response.body)));
    }

    if (status != nullptr)
        *status = response.status;

    return parsed;
}

} // namespace ktt::db
