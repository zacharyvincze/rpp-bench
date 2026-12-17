/**
 * @file bench_cli.cpp
 * @brief Command-line argument handling for the benchmark harness.
 */
#include "cli/bench_cli.hpp"

#include <unistd.h>

#include <cctype>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <string>
#include <system_error>
#include <vector>

namespace rppbench {

std::string extract_config(int &argc, char **argv) {
    const char *kFlag = "--config";
    std::string path;
    std::vector<char *> kept;
    kept.push_back(argv[0]);
    for (int i = 1; i < argc; ++i) {
        if (std::strncmp(argv[i], "--config=", 9) == 0) {
            path = argv[i] + 9;
        } else if (std::strcmp(argv[i], kFlag) == 0 && i + 1 < argc) {
            path = argv[++i];
        } else {
            kept.push_back(argv[i]);
        }
    }
    for (size_t i = 0; i < kept.size(); ++i)
        argv[i] = kept[i];
    argc = static_cast<int>(kept.size());
    return path;
}

bool has_flag(int argc, char **argv, const char *flag) {
    for (int i = 1; i < argc; ++i)
        if (std::strcmp(argv[i], flag) == 0)
            return true;
    return false;
}

bool has_flag_named(int argc, char **argv, const char *name) {
    const size_t n = std::strlen(name);
    for (int i = 1; i < argc; ++i) {
        if (std::strncmp(argv[i], name, n) == 0 && (argv[i][n] == '\0' || argv[i][n] == '='))
            return true;
    }
    return false;
}

bool strip_flag(int &argc, char **argv, const char *flag) {
    bool found = false;
    std::vector<char *> kept{argv[0]};
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], flag) == 0) {
            found = true;
            continue;
        }
        kept.push_back(argv[i]);
    }
    for (size_t i = 0; i < kept.size(); ++i)
        argv[i] = kept[i];
    argc = static_cast<int>(kept.size());
    return found;
}

std::string extract_progress(int &argc, char **argv) {
    std::string mode;
    std::vector<char *> kept{argv[0]};
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--progress") == 0) {
            mode = "simple";
        } else if (std::strncmp(argv[i], "--progress=", 11) == 0) {
            mode = argv[i] + 11;
            if (mode.empty())
                mode = "simple";
        } else {
            kept.push_back(argv[i]);
        }
    }
    for (size_t i = 0; i < kept.size(); ++i)
        argv[i] = kept[i];
    argc = static_cast<int>(kept.size());
    return mode;
}

std::string flag_value(int argc, char **argv, const char *name) {
    const std::string prefix = std::string(name) + "=";
    std::string value;
    for (int i = 1; i < argc; ++i)
        if (std::strncmp(argv[i], prefix.c_str(), prefix.size()) == 0)
            value = argv[i] + prefix.size();
    return value;
}

namespace {

/**
 * @brief Replace characters that are awkward in file names with '-'.
 * @param s Raw name component (config stem, host name).
 * @return The sanitized component.
 */
std::string sanitize(std::string s) {
    for (char &c : s)
        if (!(std::isalnum(static_cast<unsigned char>(c)) || c == '-' || c == '.'))
            c = '-';
    return s;
}

} // namespace

std::string inject_default_output(int &argc, char **&argv, const std::string &configPath) {
    if (has_flag_named(argc, argv, "--benchmark_out") ||
        has_flag_named(argc, argv, "--benchmark_list_tests"))
        return {};

    // Extension follows the requested file format; Google Benchmark's default is json.
    const std::string format = flag_value(argc, argv, "--benchmark_out_format");
    const std::string ext = format.empty() ? "json" : (format == "console" ? "txt" : format);

    char stamp[32] = {};
    const std::time_t now = std::time(nullptr);
    std::strftime(stamp, sizeof(stamp), "%Y%m%d-%H%M%S", std::localtime(&now));
    char host[256] = {};
    if (gethostname(host, sizeof(host) - 1) != 0)
        std::strcpy(host, "unknown-host");

    const std::string stem = std::filesystem::path(configPath).stem().string();
    const std::string path = std::string(kDefaultResultsDir) + "/" + sanitize(stem) + "_" + stamp +
                             "_" + sanitize(host) + "." + ext;
    std::error_code ec;
    std::filesystem::create_directories(kDefaultResultsDir, ec);
    if (ec) {
        std::fprintf(stderr, "warning: can't create '%s' (%s); not writing a result file.\n",
                     kDefaultResultsDir, ec.message().c_str());
        return {};
    }

    // argv can't grow in place, so copy it into storage that lives for the rest
    // of the program (Google Benchmark keeps pointers into it), append, re-point.
    static std::vector<std::string> extra;
    static std::vector<char *> args;
    extra.push_back("--benchmark_out=" + path);
    if (format.empty())
        extra.emplace_back("--benchmark_out_format=json");
    args.assign(argv, argv + argc);
    for (auto &e : extra)
        args.push_back(e.data());
    argc = static_cast<int>(args.size());
    args.push_back(nullptr); // keep the argv[argc] == nullptr convention
    argv = args.data();
    return path;
}

/**
 * @brief Print detailed usage.
 *
 * Covers this harness's own flags plus a quick reference to the Google Benchmark
 * flags that are forwarded unchanged, so users don't have to cross-check
 * `--help` from a stock benchmark binary.
 * @param prog The program name (argv[0]).
 */
void print_help(const char *prog) {
    std::printf("rpp_bench - config-driven micro-benchmarks for RPP operators.\n"
                "\n"
                "USAGE:\n"
                "  %s --config=<path.json> [harness flags] [google-benchmark flags]\n"
                "  %s --list-ops\n"
                "  %s --help | -h\n"
                "\n"
                "The benchmark matrix (ops x backends x dtypes x layouts x batch x image\n"
                "sizes x per-op params) is described in the JSON config and expanded at\n"
                "runtime - exploring new cases means editing a config, not recompiling.\n"
                "\n"
                "HARNESS FLAGS:\n"
                "  --config=<path>        Sweep config to load (required to run). Two ship\n"
                "                         in config/: smoke.json (small/fast) and\n"
                "                         example.json (fuller sweep).\n"
                "  --list-ops             List the op adapters compiled in, then exit.\n"
                "  --cpu=POLICY           auto (default): GPU-local CPUs for HIP-only runs.\n"
                "                         single: first local CPU, off: inherited affinity,\n"
                "                         or a Linux CPU list such as 2,4-7.\n"
                "  --progress[=MODE]      Replace the per-benchmark result table with a\n"
                "                         live progress display on stderr. MODE is 'simple'\n"
                "                         (default: one self-updating line) or 'fancy' (a\n"
                "                         bordered TTY dashboard with a gradient bar, ETA,\n"
                "                         throughput, a timing sparkline, and a backend/dtype\n"
                "                         tally; falls back to 'simple' off a TTY). Honors the\n"
                "                         active --benchmark_filter; combine with\n"
                "                         --benchmark_out to still capture full results.\n"
                "  --no-results-file      Don't write the default result file (see RESULTS).\n"
                "  --help, -h             Show this help, then exit.\n"
                "\n"
                "The config sets defaults for per-benchmark timing: \"min_time_sec\" (wall\n"
                "time) or \"iterations\" (a fixed count - the two are mutually exclusive), and\n"
                "\"repetitions\". The matching Google Benchmark flags below override them at run\n"
                "time (--benchmark_min_time overrides both timing fields). \"warmup_iterations\"\n"
                "runs that many untimed iterations once per case first. See README.md for\n"
                "the full config format.\n"
                "\n"
                "GOOGLE BENCHMARK FLAGS (forwarded unchanged - quick reference):\n"
                "  --benchmark_filter=<regex>            Run only cases whose name matches\n"
                "                                        (substring). Prefix '-' to exclude.\n"
                "  --benchmark_list_tests={true|false}   Print matching case names, don't run.\n"
                "  --benchmark_min_time=<n>x|<n>s        Iterations (e.g. 50x) or wall time\n"
                "                                        (e.g. 0.2s) per case.\n"
                "  --benchmark_repetitions=<n>           Repeat each case n times\n"
                "                                        (-> mean/median/stddev).\n"
                "  --benchmark_report_aggregates_only={true|false}\n"
                "                                        Emit only aggregates, not each rep.\n"
                "  --benchmark_out=<file>                Write results to a file.\n"
                "  --benchmark_out_format={json|csv|console}   Format for --benchmark_out.\n"
                "  --benchmark_format={json|csv|console} Format for stdout.\n"
                "  --benchmark_time_unit={ns|us|ms|s}    Displayed time unit.\n"
                "  --benchmark_color={auto|true|false}   Colorize console output.\n"
                "  --v=<level>                           Google Benchmark verbosity.\n"
                "  (--help on a stock benchmark binary lists the complete set.)\n"
                "\n"
                "RESULTS:\n"
                "  Every run writes a JSON result file unless --benchmark_out is given:\n"
                "    results/<config-stem>_<YYYYmmdd-HHMMSS>_<host>.json\n"
                "  (--no-results-file to skip). Its \"context\" block records the run's\n"
                "  provenance: rpp-bench commit, RPP version and loaded library, ROCm/HIP\n"
                "  versions, GPU and clock policy, CPU, command line, relevant env vars,\n"
                "  and the config's path and hash. JSON result files also embed the config\n"
                "  itself under a top-level \"rpp_bench_config\" key.\n"
                "\n"
                "BENCHMARK NAME / FILTERING:\n"
                "  Names encode the combo in a fixed field order, e.g.\n"
                "    op:resize/backend:HIP/dtype:F32/layout:PKD3/batch:8/size:1920x1080/\\\n"
                "      dst:960x540/params:interpolation=BICUBIC\n"
                "  so --benchmark_filter can target any field (op:, backend:, dtype:,\n"
                "  layout:, batch:, size:, dst:, params:). Filtering also trims the\n"
                "  JSON/CSV output to the selected cases.\n"
                "\n"
                "EXAMPLES:\n"
                "  %s --config=config/smoke.json\n"
                "  %s --config=config/example.json --progress \\\n"
                "     --benchmark_out=results.json --benchmark_out_format=json\n"
                "  %s --config=config/example.json --benchmark_filter='op:resize.*dtype:F32'\n"
                "  %s --config=config/example.json --benchmark_filter='-backend:HOST'\n"
                "  %s --config=config/example.json --benchmark_list_tests\n"
                "\n"
                "Post-process results with the scripts in scripts/ (json2csv.py,\n"
                "plot.py). See README.md for details.\n",
                prog, prog, prog, prog, prog, prog, prog, prog);
}

} // namespace rppbench
