# Google Benchmark v1.9.1 computes statistics on accumulated times and
# divides by the first repetition's count. Normalize each run to that
# count before aggregating. Keep the fetched checkout untouched.
get_target_property(bench_sources benchmark SOURCES)
list(FILTER bench_sources EXCLUDE REGEX "(^|/)statistics[.]cc$")
file(READ "${benchmark_SOURCE_DIR}/src/statistics.cc" stats)
set(check "BM_CHECK_EQ(run_iterations, run.iterations);")
string(FIND "${stats}" "${check}" pos)
if(pos EQUAL -1)
    message(FATAL_ERROR "Review variable-count statistics for this Google Benchmark version")
endif()
string(REPLACE "${check}" "" stats "${stats}")
foreach(metric real cpu)
    set(t "run.${metric}_accumulated_time")
    string(REPLACE "emplace_back(${t});"
        "emplace_back(${t} * (double(run_iterations) / double(run.iterations)));"
        stats "${stats}")
endforeach()
set(generated_stats "${CMAKE_CURRENT_BINARY_DIR}/benchmark_statistics.cc")
file(CONFIGURE OUTPUT "${generated_stats}" CONTENT "${stats}" @ONLY)
set_property(TARGET benchmark PROPERTY SOURCES "${bench_sources};${generated_stats}")
set_source_files_properties("${generated_stats}" TARGET_DIRECTORY benchmark
    PROPERTIES INCLUDE_DIRECTORIES "${benchmark_SOURCE_DIR}/src")
