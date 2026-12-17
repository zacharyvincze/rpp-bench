/**
 * @file bench_affinity.cpp
 * @brief Prefer CPUs local to the selected GPU while honoring scheduler restrictions.
 */
#include "harness/bench_affinity.hpp"

#include <cerrno>
#include <charconv>
#include <cctype>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <system_error>

#ifdef __linux__
#include <sched.h>
#if RPP_BENCH_HIP
#include <hip/hip_runtime.h>
#endif
#endif

namespace rppbench {
#ifdef __linux__
namespace {

/** @brief Parse a Linux CPU list such as 0,2-4 without silently truncating ranges. */
cpu_set_t parse_list(const std::string &list) {
    cpu_set_t mask;
    CPU_ZERO(&mask);
    const char *pos = list.data();
    const char *end = pos + list.size();
    auto number = [&]() {
        unsigned cpu = 0;
        const auto parsed = std::from_chars(pos, end, cpu);
        if (parsed.ec != std::errc{} || cpu >= CPU_SETSIZE)
            throw std::invalid_argument("invalid CPU list: " + list);
        pos = parsed.ptr;
        return cpu;
    };
    while (true) {
        const unsigned first = number();
        unsigned last = first;
        if (pos != end && *pos == '-') {
            ++pos;
            last = number();
        }
        if (last < first || (pos != end && *pos != ','))
            throw std::invalid_argument("invalid CPU list: " + list);
        for (unsigned cpu = first; cpu <= last; ++cpu)
            CPU_SET(cpu, &mask);
        if (pos == end)
            return mask;
        ++pos;
    }
}

/** @brief Format the effective affinity as a canonical list of CPU ranges. */
std::string format_list(const cpu_set_t &mask) {
    std::string list;
    for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
        if (!CPU_ISSET(cpu, &mask))
            continue;
        const int first = cpu;
        while (cpu + 1 < CPU_SETSIZE && CPU_ISSET(cpu + 1, &mask))
            ++cpu;
        if (!list.empty())
            list += ',';
        list += std::to_string(first);
        if (cpu != first)
            list += "-" + std::to_string(cpu);
    }
    return list;
}

/** @brief Read locality for the active HIP device, including visibility remapping. */
std::string local_cpus() {
    std::string list;
#if RPP_BENCH_HIP
    int device = 0;
    char bus[64] = {};
    if (hipGetDevice(&device) == hipSuccess &&
        hipDeviceGetPCIBusId(bus, sizeof(bus), device) == hipSuccess) {
        for (char &c : bus)
            c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        std::ifstream file("/sys/bus/pci/devices/" + std::string(bus) + "/local_cpulist");
        std::getline(file, list);
    }
#endif
    return list;
}

} // namespace
#endif

std::string configure_affinity(const std::string &policy, bool hipOnly) {
    const bool automatic = policy == "auto";
    const bool unchanged = policy == "off" || (automatic && !hipOnly);
#ifdef __linux__
    cpu_set_t allowed;
    if (sched_getaffinity(0, sizeof(allowed), &allowed) != 0) {
        if (!automatic && !unchanged)
            throw std::system_error(errno, std::generic_category(), "sched_getaffinity");
        std::fprintf(stderr, "warning: cannot read CPU affinity, leaving it unchanged\n");
        return "unknown";
    }
    if (unchanged)
        return format_list(allowed);

    cpu_set_t target = allowed;
    if (automatic || policy == "single") {
        const auto list = local_cpus();
        cpu_set_t local;
        CPU_ZERO(&local);
        if (!list.empty()) {
            try {
                local = parse_list(list);
            } catch (const std::invalid_argument &) {
                // Unknown topology is recoverable within the inherited mask.
            }
        }
        CPU_AND(&target, &allowed, &local);
        if (!CPU_COUNT(&target)) {
            std::fprintf(stderr, "warning: no usable GPU locality, using allowed CPUs\n");
            target = allowed;
        }
        if (policy == "single") {
            for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
                if (CPU_ISSET(cpu, &target)) {
                    CPU_ZERO(&target);
                    CPU_SET(cpu, &target);
                    break;
                }
            }
        }
    } else {
        target = parse_list(policy);
        cpu_set_t overlap;
        CPU_AND(&overlap, &target, &allowed);
        if (!CPU_EQUAL(&overlap, &target))
            throw std::runtime_error("requested CPUs outside allowed mask " + format_list(allowed));
    }

    if (!CPU_EQUAL(&allowed, &target)) {
        if (sched_setaffinity(0, sizeof(target), &target) != 0) {
            if (!automatic)
                throw std::system_error(errno, std::generic_category(), "sched_setaffinity");
            std::fprintf(stderr, "warning: could not set GPU-local affinity, keeping inherited CPUs\n");
            return format_list(allowed);
        }
        if (sched_getaffinity(0, sizeof(allowed), &allowed) != 0 || !CPU_EQUAL(&allowed, &target))
            throw std::runtime_error("could not verify CPU affinity");
    }
    return format_list(allowed);
#else
    if (!automatic && !unchanged)
        throw std::runtime_error("explicit CPU affinity requires Linux");
    return "inherited";
#endif
}

} // namespace rppbench
