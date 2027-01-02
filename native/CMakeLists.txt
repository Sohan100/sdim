# The optional C++ extension sdim._native.
#
# scikit-build-core runs this file when sdim is installed from source. The extension is optional:
# when it cannot be built (no C++ compiler, no C++20 support, no Python headers or no nanobind),
# or SDIM_NO_NATIVE is set, this file builds nothing and the install still succeeds. sdim then runs
# its numba kernels, which give the same output. With SDIM_REQUIRE_NATIVE set, a missing piece is
# an error instead (the CI jobs that must ship the extension set it).
cmake_minimum_required(VERSION 3.18...3.31)

# No language yet: the C++ compiler is looked for below, so that its absence is not an error.
project(sdim_native LANGUAGES NONE)

get_filename_component(SDIM_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/.." ABSOLUTE)

# An editable install (pip install -e .) puts the checkout on sys.path with a plain .pth file, as
# flit's editable installs did, so that a copy of sdim earlier on PYTHONPATH still takes
# precedence, and builds the extension next to the sources (below). pyproject.toml gives
# scikit-build-core no packages to install in this state: it still writes its own .pth file and
# import hook, but the hook maps no module, so sdim is imported through the plain path entry.
# The file is written before the compiler is looked for, so the install works without one.
if(SKBUILD_STATE STREQUAL "editable")
  file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/_sdim_checkout.pth" "${SDIM_ROOT}\n")
  install(FILES "${CMAKE_CURRENT_BINARY_DIR}/_sdim_checkout.pth" DESTINATION .)
endif()

function(sdim_env_true name out)
  string(TOLOWER "$ENV{${name}}" value)
  if(value MATCHES "^(1|true|yes|on)$")
    set(${out} TRUE PARENT_SCOPE)
  else()
    set(${out} FALSE PARENT_SCOPE)
  endif()
endfunction()

sdim_env_true(SDIM_REQUIRE_NATIVE SDIM_REQUIRED)
sdim_env_true(SDIM_NO_NATIVE SDIM_SKIP)

function(sdim_without_extension reason)
  if(SDIM_REQUIRED)
    message(FATAL_ERROR "sdim: SDIM_REQUIRE_NATIVE is set, but sdim._native cannot be built: ${reason}")
  endif()
  message(WARNING "sdim: building without the C++ extension sdim._native (${reason}). "
                  "sdim runs its numba kernels instead, with the same output.")
endfunction()

if(SDIM_SKIP)
  sdim_without_extension("SDIM_NO_NATIVE is set")
  return()
endif()

include(CheckLanguage)
check_language(CXX)
if(NOT CMAKE_CXX_COMPILER)
  sdim_without_extension("no C++ compiler found")
  return()
endif()
enable_language(CXX)

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  add_compile_options(-fstack-protector-strong)
endif()

if(NOT "cxx_std_20" IN_LIST CMAKE_CXX_COMPILE_FEATURES)
  sdim_without_extension("the C++ compiler ${CMAKE_CXX_COMPILER} has no C++20 mode")
  return()
endif()

find_package(Python 3.11 COMPONENTS Interpreter Development.Module)
if(NOT Python_FOUND)
  sdim_without_extension("no Python development headers found")
  return()
endif()

execute_process(
  COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
  OUTPUT_STRIP_TRAILING_WHITESPACE OUTPUT_VARIABLE nanobind_ROOT RESULT_VARIABLE nanobind_found)
if(NOT nanobind_found EQUAL 0)
  sdim_without_extension("nanobind is not installed in ${Python_EXECUTABLE}")
  return()
endif()
find_package(nanobind CONFIG)
if(NOT nanobind_FOUND)
  sdim_without_extension("nanobind's CMake files were not found")
  return()
endif()

# The linker keeps the first copy of a function that several files have, so the search of the first call comes early.
set(SDIM_SOURCES src/record_search_bits.cpp src/module.cpp src/cpu.cpp src/axpy_mod.cpp src/tableau_run.cpp src/compile.cpp src/dem_walk.cpp src/dem_chain.cpp src/dem_edges.cpp
    src/frame_forward_trits.cpp
    src/frame_forward_bits.cpp
    src/frame_forward_u32.cpp
    src/frame_forward_u16.cpp
    src/frame_forward_u8.cpp
    src/frame_events.cpp src/frame_events_q.cpp src/frame_packed.cpp src/dem_build.cpp src/dem_core.cpp
    src/frame_prep.cpp src/first_call.cpp src/circuit_append.cpp src/circuit_store.cpp src/dem_fused.cpp src/dem_tables.cpp src/dem_sampler.cpp
    src/frame_fused.cpp
    src/frame_detectors.cpp
    src/frame_packed_setup.cpp
    src/frame_packed_out.cpp
    src/cache_checks.cpp
    src/observable_indices.cpp
    src/store_checks.cpp
    src/fault_checks.cpp
    src/frame_first.cpp
    src/decode_growth.cpp
    src/decode_lift.cpp
    src/dem_fast.cpp
    src/decode_match.cpp
    src/decode_match_folded.cpp
    src/decode_presolve.cpp
    src/match_reach.cpp src/tie_events.cpp
    src/decode_tables.cpp
    src/output_pool.cpp
    src/pauli_digits.cpp
    src/clifford_string.cpp
    src/matmul_mod.cpp
    src/pauli_bits.cpp
    src/pauli_string.cpp
    src/pauli_run.cpp
    src/pauli_rows.cpp
    src/pauli_store.cpp
    src/pauli_tiles.cpp
    src/symbol_digit_panel.cpp
    src/symbol_panel.cpp
    src/repeated_rows.cpp
    src/kept_frame.cpp
    src/symbol_run.cpp
    src/symbol_shots.cpp
    src/tableau_algebra.cpp
    src/state_values.cpp
    src/phase_space.cpp src/xdem_one.cpp src/xdem_read.cpp
    src/xdem_shots.cpp src/xdem_write.cpp
    src/magic_compile.cpp src/magic_shots.cpp
    src/magic_order.cpp src/magic_state.cpp
    src/text_write.cpp src/loop_text.cpp
    src/circuit_text.cpp src/stim_write.cpp
    src/text_read.cpp src/dem_text_read.cpp
    src/stim_read.cpp
    src/tableau_gates.cpp
    src/flat_ops.cpp
    src/column_shot.cpp src/core_errors.cpp src/error_explain.cpp src/circuit_places.cpp
    src/regions.cpp src/flows.cpp src/time_reverse.cpp
    src/residue_shot.cpp
    src/prime_power_frame.cpp
    src/composite_shot.cpp
    src/weyl_replay.cpp
    src/eliminate_mod.cpp
    src/reference_model.cpp
    src/frame_kernel.cpp
    src/fault_count.cpp
    src/chp_text.cpp
    src/poisson_marks.cpp
    src/poisson_rows.cpp
    src/long_rows.cpp
    src/poisson_rows_q.cpp
    src/poisson_out.cpp
    src/poisson_out_q.cpp
    src/poisson_build.cpp
    src/poisson_new.cpp
    src/poisson_rate.cpp
    src/frame_forward.cpp
    src/periods.cpp
    src/frame_small.cpp
    src/circuit_core.cpp
    src/circuit_core_calls.cpp
    src/text_shot.cpp
    src/chp_core.cpp
    src/core_of_store.cpp
    src/core_string.cpp
    src/noisy_shot.cpp
    src/kept_rows.cpp
    src/circuit_loops.cpp src/state_echelon.cpp src/store_detectors.cpp src/loop_prep.cpp
    src/feedback_rewrite.cpp
    src/record_relations.cpp src/power_relations.cpp src/record_rows.cpp src/record_shifts.cpp src/core_records.cpp src/noise_rates.cpp src/fixed_detectors.cpp src/first_row.cpp src/next_records.cpp
    src/m2d.cpp src/shot_text.cpp
    src/graphlike_split.cpp
    src/poisson_sparse.cpp src/loop_rows.cpp src/sample_decode.cpp
    src/worker_wait.cpp
    src/correlated_match.cpp
    src/flip_simulator.cpp src/poisson_fired.cpp
    src/gpu_out.cpp)
if(WIN32)
  list(APPEND SDIM_SOURCES src/environment.cpp)
endif()

# No source uses C++ modules. Without this CMake 4 and GCC 15 also build the module `std`, with the options of the
# extension, and array_args.hpp doesn't compile there.
set(CMAKE_CXX_SCAN_FOR_MODULES OFF)
set(CMAKE_CXX_MODULE_STD OFF)

# Every source loads an array argument as array_args.hpp says, so that with NumPy before 2.1 what a
# signal handler raises while it loads is not lost.
if(MSVC)
  set(SDIM_ARRAY_ARGS "/FI\"${CMAKE_CURRENT_SOURCE_DIR}/src/array_args.hpp\"")
else()
  set(SDIM_ARRAY_ARGS "-include \"${CMAKE_CURRENT_SOURCE_DIR}/src/array_args.hpp\"")
endif()

# A build that fails is retried without CMake (pyproject.toml), and for an editable install that
# retry has no .pth file, so it falls back to scikit-build-core's own import hook, which imports
# the checkout ahead of PYTHONPATH. An editable install therefore compiles the sources once on
# their own first (a static library, nothing linked), with the same header in front, and skips the
# extension if they do not compile, so that the .pth file stays. Other installs do not need the
# check: their retry is a plain pure-Python wheel.
if(SKBUILD_STATE STREQUAL "editable")
  set(sdim_check_includes "${NB_DIR}/include" "${NB_DIR}/ext/robin_map/include" ${Python_INCLUDE_DIRS})
  string(REPLACE ";" "\\;" sdim_check_includes "${sdim_check_includes}")
  list(TRANSFORM SDIM_SOURCES PREPEND "${CMAKE_CURRENT_SOURCE_DIR}/" OUTPUT_VARIABLE sdim_check_sources)
  set(CMAKE_TRY_COMPILE_TARGET_TYPE STATIC_LIBRARY)
  unset(SDIM_SOURCES_COMPILE CACHE)
  set(sdim_flags "${CMAKE_CXX_FLAGS}")
  string(APPEND CMAKE_CXX_FLAGS " ${SDIM_ARRAY_ARGS} -DSDIM_FORCES_ARRAY_ARGS")
  try_compile(SDIM_SOURCES_COMPILE "${CMAKE_CURRENT_BINARY_DIR}/source_check"
    SOURCES ${sdim_check_sources}
    CMAKE_FLAGS "-DINCLUDE_DIRECTORIES=${sdim_check_includes}" -DCMAKE_CXX_SCAN_FOR_MODULES=OFF -DCMAKE_CXX_MODULE_STD=OFF
    CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF
    OUTPUT_VARIABLE sdim_check_log)
  set(CMAKE_CXX_FLAGS "${sdim_flags}")
  unset(CMAKE_TRY_COMPILE_TARGET_TYPE)
  if(NOT SDIM_SOURCES_COMPILE)
    message(STATUS "sdim: compiler output of the source check:\n${sdim_check_log}")
    sdim_without_extension("the C++ sources do not compile with ${CMAKE_CXX_COMPILER}; the compiler output is above")
    return()
  endif()
endif()

# NOMINSIZE: optimize the kernels for speed, not for size (nanobind's default is -Os).
# MSVC: the C and C++ runtimes are linked statically (/MT), so the extension imports neither
# MSVCP140.dll, which python.org's Python does not ship, nor VCRUNTIME140*.dll. Set before
# nanobind_add_module, which creates nanobind's static library too: both must use the same
# runtime, or the link fails (LNK2038). nanobind keeps the internals of a /MT module apart from
# those of /MD modules (NB_BUILD_ABI in nanobind/nb_platform.h).
if(MSVC)
  set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
endif()
nanobind_add_module(_native NB_STATIC NOMINSIZE PROTECT_STACK ${SDIM_SOURCES})
target_compile_features(_native PRIVATE cxx_std_20)
target_compile_definitions(_native PRIVATE SDIM_FORCES_ARRAY_ARGS)
target_compile_options(_native PRIVATE "SHELL:${SDIM_ARRAY_ARGS}")
# team.hpp and run_team.hpp start threads, which an older glibc has in a library of its own.
set(THREADS_PREFER_PTHREAD_FLAG ON)
find_package(Threads REQUIRED)
target_link_libraries(_native PRIVATE Threads::Threads)
# On macOS the extension does not link libpython: ld accepts an undefined CPython symbol only when a
# -U option names it, and nanobind passes one for each name in its cmake/darwin-ld-cpython.sym. The
# CPython functions below are called by the sources but missing from that list; any other is an
# "Undefined symbols" link error on macOS alone. tests/test_native.py checks the list.
set(SDIM_DARWIN_UNDEFINED PyDict_AddWatcher PyDict_Unwatch PyDict_Watch PyFunction_GetDefaults PyFunction_GetGlobals
    PyFunction_Type PyMethod_Type PyObject_CallOneArg PyUnicode_FromKindAndData PyUnicode_New _PyByteArray_empty_string)
if(APPLE)
  foreach(sdim_sym IN LISTS SDIM_DARWIN_UNDEFINED)
    target_link_options(_native PRIVATE "LINKER:-U,_${sdim_sym}")
  endforeach()
endif()
# Every binary64 operation is rounded on its own, in all sources, as numba and Python do: no fused multiply-add.
# With one, a platform that has it (arm64, or AVX2 code) could draw other rows from the same seed.
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(_native PRIVATE -ffp-contract=off)
elseif(MSVC)
  target_compile_options(_native PRIVATE /fp:precise)
endif()
# The decoder's exact solver and tables compute in int64 as numba does, where + and * wrap around.
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  set_source_files_properties(src/decode_presolve.cpp src/decode_lift.cpp src/decode_tables.cpp PROPERTIES COMPILE_OPTIONS "-fwrapv")
endif()
# The reader of a Stim text runs up to 8 % slower when the linker moves it by 16 bytes, so that a change elsewhere changes its speed.
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
  set_source_files_properties(src/circuit_core.cpp PROPERTIES COMPILE_OPTIONS "-falign-functions=32;-falign-loops=32;-falign-jumps=32")
endif()
set_target_properties(_native PROPERTIES CXX_EXTENSIONS OFF)
# The code of a first call in one place, so that a process holds less of the extension in memory.
include("${CMAKE_CURRENT_LIST_DIR}/load_order.cmake")
# No -march: the extension targets the baseline of its architecture, and the kernels choose
# their instruction set at run time (see src/cpu.cpp).

if(SKBUILD_STATE STREQUAL "editable")
  # Next to the sources. $<1:> keeps multi-config generators (Visual Studio) from adding a
  # directory per configuration.
  set_target_properties(_native PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "$<1:${SDIM_ROOT}/sdim>"
    RUNTIME_OUTPUT_DIRECTORY "$<1:${SDIM_ROOT}/sdim>")
else()
  install(TARGETS _native LIBRARY DESTINATION sdim)
endif()
