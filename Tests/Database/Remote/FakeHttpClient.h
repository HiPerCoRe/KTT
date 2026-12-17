#pragma once

// Fake HttpClient for the remote database tests (no network). Included only inside the KTT_REMOTE_DATABASE guard.
// It records every request and answers from a queue of scripted outcomes; when the queue is empty it answers with the
// fallback response. Thread-safe, like the real client.
//
// A test hands the fake to RemoteDatabase (or RemoteClient) in place of the libcurl client, queues the responses or
// transport errors the server would give, runs the code under test and then checks the recorded requests: method,
// URL, headers and body. Because every attempt is recorded, retries show up as repeated requests.

#include <deque>
#include <mutex>
#include <optional>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include <Database/Remote/Http/HttpClient.h>

namespace ktt::db::test
{

// One request as the code under test passed it to HttpClient::Send.
struct RecordedRequest
{
    std::string method;
    std::string url;
    HttpHeaders headers;
    std::string body;

    // Value of the first header with this (lower-case) name.
    std::optional<std::string> Header(const std::string &name) const
    {
        for (const auto &[key, value] : headers)
        {
            if (key == name)
                return value;
        }

        return std::nullopt;
    }
};

class FakeHttpClient : public HttpClient
{
public:
    // What one call of Send gives: an HTTP response, or a transport error that Send throws (no response received).
    using Outcome = std::variant<HttpResponse, HttpTransportError>;

    // Queues the outcome of a later request. Queued outcomes answer the requests in the order they were queued.
    void Enqueue(Outcome outcome)
    {
        std::lock_guard<std::mutex> lock(m_Mutex);
        m_Outcomes.push_back(std::move(outcome));
    }

    // Queues an HTTP response with the given status code and body.
    void EnqueueResponse(const long status, std::string body = {})
    {
        Enqueue(HttpResponse{status, std::move(body)});
    }

    // Queues a failure without a response, such as a refused connection or a timeout. `retryable` tells RemoteClient
    // whether another attempt is worth it, as the real client sets it.
    void EnqueueTransportError(const std::string &message, const bool retryable)
    {
        Enqueue(HttpTransportError(message, retryable));
    }

    // Records the request, then answers with the next queued outcome (throwing it if it is a transport error), or
    // with the fallback response when nothing is queued.
    HttpResponse Send(std::string_view method, const std::string &url, const HttpHeaders &headers,
        const std::string &body) override
    {
        std::lock_guard<std::mutex> lock(m_Mutex);
        m_Requests.push_back(RecordedRequest{std::string(method), url, headers, body});

        if (m_Outcomes.empty())
            return m_Fallback;

        Outcome outcome = std::move(m_Outcomes.front());
        m_Outcomes.pop_front();

        if (auto *error = std::get_if<HttpTransportError>(&outcome))
            throw *error;

        return std::get<HttpResponse>(outcome);
    }

    // A copy of all requests sent so far, in the order they were sent.
    std::vector<RecordedRequest> Requests() const
    {
        std::lock_guard<std::mutex> lock(m_Mutex);
        return m_Requests;
    }

private:
    mutable std::mutex m_Mutex;
    std::deque<Outcome> m_Outcomes;
    std::vector<RecordedRequest> m_Requests;
    // The answer when no outcome is queued: 200 with an empty JSON object, so requests whose response a test does not
    // care about still succeed.
    HttpResponse m_Fallback{200, "{}"};
};

} // namespace ktt::db::test
