// The engine runtime for Inkling 2 (inkling2_loop) models.
#pragma once

#include "model/ModelFactory.hpp"

#include <memory>

namespace justfit::model {

[[nodiscard]] std::unique_ptr<RuntimeModel> createInklingRuntime(RuntimeContext context);
// Lane state and shared arena bytes of an Inkling model (allocates its arenas).
[[nodiscard]] ModelMemoryPlan plannedInklingMemory(const LoadedModel &model, kv::Format format);

} // namespace justfit::model
