#pragma once

// Shared fixture for the tests of the default data directory (the local database, the remote API key file) and of
// environment-dependent settings. Only included from within a !defined(_MSC_VER) guard: the tests change environment
// variables through the POSIX setenv/unsetenv API.

#include <cstdlib>
#include <optional>
#include <string>

namespace ktt::db::test
{

// Sets (or unsets) an environment variable for the lifetime of the object and restores the original value afterwards.
// A value of std::nullopt unsets the variable. Tests create one object per variable at the start of a scope, so the
// process environment is back to what it was even when a REQUIRE fails. The remote API key file tests use it too.
class ScopedEnvironmentVariable
{
public:
    ScopedEnvironmentVariable(const std::string& name, const std::optional<std::string>& value) :
        m_Name(name)
    {
        if (const char* original = std::getenv(name.c_str()); original != nullptr)
            m_Original = original;

        Apply(value);
    }

    ~ScopedEnvironmentVariable()
    {
        Apply(m_Original);
    }

    ScopedEnvironmentVariable(const ScopedEnvironmentVariable&) = delete;
    ScopedEnvironmentVariable& operator=(const ScopedEnvironmentVariable&) = delete;

private:
    std::string m_Name;
    std::optional<std::string> m_Original;

    void Apply(const std::optional<std::string>& value) const
    {
        if (value)
            setenv(m_Name.c_str(), value->c_str(), 1);
        else
            unsetenv(m_Name.c_str());
    }
};

} // namespace ktt::db::test
