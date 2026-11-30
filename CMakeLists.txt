cmake_minimum_required(VERSION 3.20)
project(LazyDBC LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# OMP: CPU (std::vector + OpenMP). CUDA: GPU (Thrust), needs a CUDA-aware MPI.
set(MAGMA_BACKEND "OMP" CACHE STRING "Compute backend: OMP or CUDA")
set_property(CACHE MAGMA_BACKEND PROPERTY STRINGS OMP CUDA)

# DOUBLE: squared distances are computed in double, accurate to about 1e-16 per coordinate and free of overflow.
# FLOAT: in float, for GPUs with slow FP64: consumer cards run it at 1/32 to 1/64 of the FP32 rate.
set(MAGMA_DISTANCE "DOUBLE" CACHE STRING "Type of the squared distances: DOUBLE or FLOAT")
# -march=native, as in the other codes of the benchmark collection; OFF to give the target CPU yourself, e.g.
# -DCMAKE_CXX_FLAGS=-march=znver2 for JURECA-DC, so that building on a login node is fine
option(DBSCAN_NATIVE "Compile the C++ code for the CPU it is built on (-march=native)" ON)
set_property(CACHE MAGMA_DISTANCE PROPERTY STRINGS DOUBLE FLOAT)
if(NOT MAGMA_DISTANCE MATCHES "^(DOUBLE|FLOAT)$")
  message(FATAL_ERROR "MAGMA_DISTANCE must be DOUBLE or FLOAT (got '${MAGMA_DISTANCE}')")
endif()

# Checks, after every MPI call that moves data between the ranks, that what arrived is what was sent, and stops the job
# with an error if not. It costs a pass over the data moved. ON for now; meant to be a debugging aid.
option(LAZYDBC_CHECK_TRANSFERS "Check that the data MPI delivers between the ranks is the data sent" ON)

find_package(MPI REQUIRED COMPONENTS CXX)

# Input files (magmaMPI::load_data) are magma bin, or HDF5 if CMake finds it. With a parallel
# HDF5 the ranks read their blocks collectively over MPI-IO; with a serial one each rank reads its own block.
find_package(HDF5 QUIET COMPONENTS C)
if(NOT HDF5_FOUND)
  message(STATUS "HDF5 not found: only magma bin input (.bin) is supported")
elseif(NOT HDF5_IS_PARALLEL)
  message(WARNING "HDF5 is not parallel: each rank reads its block of the input on its own")
endif()

if(MAGMA_BACKEND STREQUAL "OMP")
  find_package(OpenMP REQUIRED)
elseif(MAGMA_BACKEND STREQUAL "CUDA")
  # A100 (JURECA-DC); override with -DCMAKE_CUDA_ARCHITECTURES=<arch>
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 80)
  endif()
  enable_language(CUDA)
  set(CMAKE_CUDA_STANDARD 20)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
else()
  message(FATAL_ERROR "MAGMA_BACKEND must be OMP or CUDA (got '${MAGMA_BACKEND}')")
endif()

# Applies MPI and the selected backend to a target. In CUDA builds its sources are compiled
# by nvcc, since anything touching d_vec (thrust::device_vector) needs it.
function(magma_configure target)
  target_include_directories(${target} PRIVATE ${PROJECT_SOURCE_DIR}/src)
  target_compile_definitions(${target} PRIVATE MPI_ON)
  if(MAGMA_DISTANCE STREQUAL "FLOAT")
    target_compile_definitions(${target} PRIVATE FLOAT_DIST_ON)
  endif()
  if(LAZYDBC_CHECK_TRANSFERS)
    target_compile_definitions(${target} PRIVATE CHECKS_ON)
  endif()
  # No fused multiply-add contraction (-ffp-contract=off here, --fmad=false for CUDA below), so the CPU and
  # GPU builds compute bit-identical float results
  target_compile_options(${target} PRIVATE
    "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic;-ffp-contract=off>"
    "$<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CONFIG:Release>>:-O3>"
    "$<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CONFIG:Release>,$<BOOL:${DBSCAN_NATIVE}>>:-march=native>")
  target_link_libraries(${target} PRIVATE MPI::MPI_CXX)
  if(HDF5_FOUND)
    target_compile_definitions(${target} PRIVATE HDF5_ON)
    target_link_libraries(${target} PRIVATE HDF5::HDF5)
  endif()
  if(MAGMA_BACKEND STREQUAL "OMP")
    target_compile_definitions(${target} PRIVATE OMP_ON)
    target_link_libraries(${target} PRIVATE OpenMP::OpenMP_CXX)
  else()
    target_compile_definitions(${target} PRIVATE CUDA_ON)
    # --extended-lambda for the [=] MAGMA_FN functors passed to par, --expt-relaxed-constexpr so they
    # can call constexpr std:: functions such as std::min and std::less. Warning 20011 (a host-only
    # function called from a MAGMA_FN functor, e.g. a captured d_vec) is an error: it fails on the GPU.
    target_compile_options(${target} PRIVATE
      "$<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda;--expt-relaxed-constexpr;--diag-error=20011;--fmad=false;-Xcompiler=-ffp-contract=off>")
    get_target_property(sources ${target} SOURCES)
    set_source_files_properties(${sources} PROPERTIES LANGUAGE CUDA)
  endif()
endfunction()

add_executable(LazyDBC src/main.cpp)
magma_configure(LazyDBC)

# Tests run through MPI; on a cluster point MPIEXEC_EXECUTABLE at the launcher (e.g. srun).
enable_testing()
add_executable(test_magma tests/test_magma.cpp)
magma_configure(test_magma)
foreach(np 1 4)
  add_test(NAME magma_np${np}
           COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${np} ${MPIEXEC_PREFLAGS}
                   $<TARGET_FILE:test_magma> ${MPIEXEC_POSTFLAGS})
endforeach()

# Loading input: each rank's block of aloi-8d.bin (and of aloi-8d.h5 with HDF5) is compared with
# the values read directly from aloi-8d.bin
add_executable(test_input tests/test_input.cpp)
magma_configure(test_input)
foreach(np 1 3 4)
  add_test(NAME input_np${np}
           COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${np} ${MPIEXEC_PREFLAGS}
                   $<TARGET_FILE:test_input> ${MPIEXEC_POSTFLAGS}
                   ${PROJECT_SOURCE_DIR}/data/aloi-8d.bin ${PROJECT_SOURCE_DIR}/data/aloi-8d.h5)
endforeach()

# LazyDBC's command line: runs it on 2 ranks with the required -e and -m and the given arguments, passing if the
# output matches regex
function(add_lazydbc_test name regex)
  add_test(NAME cli_${name}
           COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2 ${MPIEXEC_PREFLAGS}
                   $<TARGET_FILE:LazyDBC> ${MPIEXEC_POSTFLAGS} -e 0.01 -m 20 ${ARGN})
  set_tests_properties(cli_${name} PROPERTIES PASS_REGULAR_EXPRESSION "${regex}")
endfunction()
set(data_dir ${PROJECT_SOURCE_DIR}/data)
file(WRITE ${PROJECT_BINARY_DIR}/bad.bin "not a magma bin file")
add_lazydbc_test(bin "110250 points with 8 dimensions" ${data_dir}/aloi-8d.bin)
add_lazydbc_test(no_input "error: no input file")
add_lazydbc_test(missing_file "error: .*missing.bin: no such file" ${data_dir}/missing.bin)
add_lazydbc_test(unknown_format "error: .*README.md: unknown input format" ${PROJECT_SOURCE_DIR}/README.md)
add_lazydbc_test(bad_bin "error: .*bad.bin: not a magma bin file" ${PROJECT_BINARY_DIR}/bad.bin)
# Labels (-o) and the report the codes of the benchmark collection end with
add_lazydbc_test(labels_bin "Total time \\(everything\\): [0-9.]+ s" -o ${PROJECT_BINARY_DIR}/labels.bin
                 ${data_dir}/aloi-8d.bin)
add_lazydbc_test(labels_format "error: .*labels.txt: unknown label file format" -o labels.txt ${data_dir}/aloi-8d.bin)
add_lazydbc_test(labels_input "error: .*aloi-8d.bin: the labels would overwrite the input" -o ${data_dir}/aloi-8d.bin
                 ${data_dir}/aloi-8d.bin)
if(HDF5_FOUND)
  file(WRITE ${PROJECT_BINARY_DIR}/bad.h5 "not an HDF5 file")
  add_lazydbc_test(h5 "110250 points with 8 dimensions" ${data_dir}/aloi-8d.h5)
  add_lazydbc_test(bad_h5 "error: .*bad.h5: cannot be opened as an HDF5 file" ${PROJECT_BINARY_DIR}/bad.h5)
  add_lazydbc_test(h5_dataset "error: .*aloi-8d.h5: data set 'missing' not found" -d missing ${data_dir}/aloi-8d.h5)
  add_lazydbc_test(labels_h5 "Total time \\(everything\\): [0-9.]+ s" -o ${PROJECT_BINARY_DIR}/labels.h5
                   ${data_dir}/aloi-8d.h5)
else()
  add_lazydbc_test(h5_disabled "error: .*aloi-8d.h5: HDF5 input needs a build with HDF5" ${data_dir}/aloi-8d.h5)
  add_lazydbc_test(labels_h5_disabled "error: .*labels.h5: HDF5 output needs a build with HDF5" -o labels.h5
                   ${data_dir}/aloi-8d.bin)
endif()

# The clustering itself: aloi-8d has 251 clusters and 42791 noise points for eps 0.00246 and minPts 10, as an exact
# DBSCAN finds them, on any number of ranks. The other two counts of the report differ from run to run.
foreach(np 1 2 4)
  add_test(NAME result_np${np}
           COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${np} ${MPIEXEC_PREFLAGS}
                   $<TARGET_FILE:LazyDBC> ${MPIEXEC_POSTFLAGS} -e 0.00246 -m 10 ${data_dir}/aloi-8d.bin)
  set_tests_properties(result_np${np} PROPERTIES ENVIRONMENT OMP_NUM_THREADS=2 PASS_REGULAR_EXPRESSION
      "clusters: 251\ncore points: [0-9]+\npoints of undetermined type: [0-9]+\nnoise points: 42791\n")
endforeach()

# The parallel algorithms (namespace par), the same test for both backends: on the CPU with several
# OpenMP thread counts, or on the GPU
add_executable(test_par tests/test_par.cpp)
magma_configure(test_par)
if(MAGMA_BACKEND STREQUAL "OMP")
  foreach(nt 1 4 16)
    add_test(NAME par_omp${nt} COMMAND test_par)
    set_tests_properties(par_omp${nt} PROPERTIES ENVIRONMENT OMP_NUM_THREADS=${nt})
  endforeach()
else()
  add_test(NAME par_cuda COMMAND test_par)
endif()
