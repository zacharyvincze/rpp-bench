/**
 * @file bench_affinity.hpp
 * @brief Select the CPU set for the benchmark thread.
 */
#pragma once

#include <string>

namespace rppbench {

/**
 * @brief Apply Linux affinity within the inherited CPU mask.
 * @param policy "auto", "single", "off", or a Linux CPU list.
 * @param hipOnly Whether all selected benchmarks use HIP.
 * @return Effective CPU list, "unknown" if unavailable, or "inherited" outside Linux.
 * @throws std::runtime_error If requested pinning cannot be verified.
 */
std::string configure_affinity(const std::string &policy, bool hipOnly);

} // namespace rppbench
