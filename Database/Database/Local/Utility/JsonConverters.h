#pragma once

#include <json.hpp>

namespace ktt::db
{
struct KernelStats;

/** @fn void to_json(nlohmann::json& j, const KernelStats& stats)
 * Serializes a KernelStats struct to JSON format.
 * @param j Reference to the JSON object to populate.
 * @param stats The KernelStats struct to serialize.
 */
void to_json(nlohmann::json& j, const KernelStats& stats);

/** @fn void from_json(const nlohmann::json& j, KernelStats& stats)
 * Deserializes JSON data into a KernelStats struct.
 * @param j The JSON object to deserialize.
 * @param stats Reference to the KernelStats struct to populate.
 */
void from_json(const nlohmann::json& j, KernelStats& stats);

} // namespace ktt::db
