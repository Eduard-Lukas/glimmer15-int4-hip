cmake_minimum_required(VERSION 3.20)
project(strata_glimmer15 LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
option(GLIMMER_HIP "Build HIP/gfx1100 single-GPU objects with hipcc" ON)
option(GLIMMER_CUDA "Build CUDA 13 objects without running any CUDA program" OFF)
set(HIP_ARCH "gfx1100" CACHE STRING "HIP target GPU architecture")
set(MODELS "" CACHE PATH "Root with packed-int4{,-assistant}")
set(JSON_INCLUDE "${CMAKE_CURRENT_SOURCE_DIR}/third_party")
if(GLIMMER_HIP AND GLIMMER_CUDA)
  message(FATAL_ERROR "Select exactly one backend: -DGLIMMER_HIP=ON or -DGLIMMER_CUDA=ON")
endif()
find_package(OpenSSL REQUIRED)
find_package(OpenMP REQUIRED)
add_library(glimmer_weights STATIC glimmer/weights/loader.cpp glimmer/weights/repack.cpp)
target_include_directories(glimmer_weights PUBLIC . PRIVATE ${JSON_INCLUDE})
target_link_libraries(glimmer_weights PRIVATE OpenSSL::Crypto PUBLIC OpenMP::OpenMP_CXX)
target_compile_options(glimmer_weights PRIVATE -Wall -Wextra -Wpedantic)
add_executable(check_weights tests/reference/check.cpp)
target_link_libraries(check_weights PRIVATE glimmer_weights)
target_compile_options(check_weights PRIVATE -Wall -Wextra -ffp-contract=off)
add_executable(check_layout tests/reference/layout.cpp)
target_link_libraries(check_layout PRIVATE glimmer_weights)
enable_testing()
add_library(glimmer_host STATIC runner/control.cpp runner/request.cpp)
target_include_directories(glimmer_host PUBLIC . PRIVATE ${JSON_INCLUDE})
add_executable(test_requests tests/test_requests.cpp)
target_link_libraries(test_requests PRIVATE glimmer_host)
add_test(NAME requests COMMAND test_requests)
add_test(NAME layout COMMAND check_layout)
set_tests_properties(layout PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=2;CUDA_VISIBLE_DEVICES=")
if(MODELS)
  add_test(NAME weights COMMAND check_weights ${MODELS})
  set_tests_properties(weights PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=8;CUDA_VISIBLE_DEVICES=")
endif()

if(GLIMMER_HIP)
  # ---- HIP / gfx1100 single-GPU build -------------------------------------
  find_program(HIPCC hipcc REQUIRED HINTS /opt/rocm/bin /usr/bin)
  set(GL_HIP_INCLUDES
    -I${CMAKE_CURRENT_SOURCE_DIR}/compat
    -I${CMAKE_CURRENT_SOURCE_DIR}
    -I${JSON_INCLUDE}
    -DGLIMMER_SINGLE_GPU=1)
  set(GL_HIP_FLAGS -x hip --offload-arch=${HIP_ARCH} -std=c++17 -O3 -Wno-unused-value ${GL_HIP_INCLUDES})
  set(GL_HIP_LINK_FLAGS --offload-arch=${HIP_ARCH} -std=c++17 -O3 ${GL_HIP_INCLUDES})
  file(GLOB attn_headers CONFIGURE_DEPENDS glimmer/kernels/attn*.cuh)
  file(GLOB de_headers CONFIGURE_DEPENDS glimmer/draft/*.hpp glimmer/tp/*.hpp)
  file(GLOB pp_headers CONFIGURE_DEPENDS glimmer/prefill/*.hpp)

  function(add_hip_object out src)
    add_custom_command(OUTPUT ${out}
      COMMAND ${HIPCC} ${GL_HIP_FLAGS} -c ${CMAKE_CURRENT_SOURCE_DIR}/${src} -o ${CMAKE_CURRENT_BINARY_DIR}/${out}
      DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/${src} ${ARGN}
      WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
      VERBATIM)
  endfunction()

  # runtime / host-side transport / target adapter / TP collectives (this port)
  add_hip_object(runtime.o glimmer/runtime/base.cu
    glimmer/runtime/graph.cuh glimmer/runtime/transport.cuh
    glimmer/draft/conv.cuh glimmer/weights/layout.hpp)
  add_hip_object(tp_collectives.o glimmer/tp/tp_collectives.cu
    glimmer/tp/tp.hpp glimmer/tp/norm_exchange.hpp glimmer/kernels/norm_internal.cuh
    glimmer/kernels/attn_prep.cuh glimmer/draft/dflash_engine.hpp glimmer/runtime/graph.cuh)
  add_hip_object(target_engine.o glimmer/target/target_engine.cu
    glimmer/target/target_engine.hpp glimmer/kernels/norm_internal.cuh glimmer/kernels/attn_prep.cuh)

  # kernel / prefill / draft objects
  add_hip_object(linear.o glimmer/kernels/linear.cu
    glimmer/kernels/linear_turbo.cuh glimmer/kernels/linear_narrow.cuh
    glimmer/kernels/linear_prefill.cuh glimmer/kernels/linear.cuh glimmer/weights/layout.hpp)
  add_hip_object(attn_prep.o glimmer/kernels/attn_prep.cu
    glimmer/kernels/attn_prep.cuh glimmer/kernels/attn_parallel.cuh)
  add_hip_object(attn_sm86.o glimmer/kernels/attn_sm86.cu
    ${attn_headers} glimmer/kernels/attn_prep.cuh glimmer/kernels/attn_tile.cuh glimmer/kernels/norm_internal.cuh)
  add_hip_object(norm_quant_sm86.o glimmer/kernels/norm_quant_sm86.cu
    glimmer/kernels/norm_internal.cuh glimmer/kernels/attn_prep.cuh)
  add_hip_object(attention.o glimmer/prefill/attention.cu
    ${attn_headers} glimmer/kernels/attn_prep.cuh glimmer/kernels/attn_tile.cuh
    glimmer/target/target_engine.hpp)
  add_hip_object(pp_linear.o glimmer/prefill/linear.cu
    ${pp_headers} glimmer/kernels/linear.cuh glimmer/weights/layout.hpp)
  add_hip_object(pp_transport.o glimmer/prefill/transport.cu
    glimmer/prefill/transport.hpp)
  add_hip_object(dflash_engine.o glimmer/draft/dflash_engine.cu
    ${de_headers} ${attn_headers} glimmer/kernels/linear.cuh glimmer/runtime/graph.cuh
    glimmer/draft/dflash_engine.hpp glimmer/draft/joint_kv.hpp glimmer/draft/proposal.hpp)
  add_hip_object(spec_commit.o glimmer/draft/spec_commit.cu
    ${de_headers} glimmer/draft/dflash_engine.hpp glimmer/runtime/graph.cuh)
  add_hip_object(selector_sm86.o glimmer/selector/selector_sm86.cu
    glimmer/draft/dflash_engine.hpp)

  add_custom_command(OUTPUT glimmer_probe
    COMMAND ${HIPCC} ${GL_HIP_FLAGS} ${CMAKE_CURRENT_SOURCE_DIR}/glimmer/runtime/probe.cu
      -o ${CMAKE_CURRENT_BINARY_DIR}/glimmer_probe
    DEPENDS glimmer/runtime/probe.cu
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR} VERBATIM)
  add_custom_command(OUTPUT tp_probe
    COMMAND ${HIPCC} ${GL_HIP_FLAGS} ${CMAKE_CURRENT_SOURCE_DIR}/glimmer/tp/tp_probe.cu
      -o ${CMAKE_CURRENT_BINARY_DIR}/tp_probe
    DEPENDS glimmer/tp/tp_probe.cu
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR} VERBATIM)

  add_custom_target(hip_core ALL DEPENDS runtime.o tp_collectives.o target_engine.o
    glimmer_probe tp_probe)

  set(hip_runner_objects
    runtime.o linear.o attn_prep.o attn_sm86.o norm_quant_sm86.o attention.o
    pp_linear.o pp_transport.o target_engine.o dflash_engine.o spec_commit.o
    selector_sm86.o tp_collectives.o)
  add_hip_object(runner.o runner/glimmer_runner.cu
    glimmer/target/target_engine.hpp glimmer/tp/tp.hpp glimmer/tp/norm_exchange.hpp
    glimmer/draft/proposal.hpp glimmer/kernels/linear.cuh glimmer/prefill/linear.hpp
    glimmer/prefill/transport.hpp glimmer/weights/weights.hpp
    runner/control.hpp runner/request.hpp runner/prefill_bench.cuh
    glimmer/draft/dflash_engine.hpp glimmer/runtime/graph.cuh)

    add_custom_command(OUTPUT glimmer_runner
      COMMAND ${HIPCC} ${GL_HIP_LINK_FLAGS}
        ${hip_runner_objects} runner.o
        $<TARGET_FILE:glimmer_weights> $<TARGET_FILE:glimmer_host>
        -lgomp -lcrypto -o ${CMAKE_CURRENT_BINARY_DIR}/glimmer_runner
      DEPENDS runner.o ${hip_runner_objects} glimmer_weights glimmer_host
      WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR} VERBATIM)
  add_custom_target(runner ALL DEPENDS glimmer_runner)

  # ---- HIP parity tests (ported from the sm86 CUDA suites) -----------------
  # The full fixture suites need the private sm86 reference tensors. These
  # binaries always build; the synthetic/attention/bench modes need no
  # fixtures and are registered with CTest.
  add_custom_command(OUTPUT test_block_b_linear_hip.o
    COMMAND ${HIPCC} ${GL_HIP_FLAGS} -c ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_block_b_linear.cu -o test_block_b_linear_hip.o
    DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_block_b_linear.cu
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/parity/dense_replay.cuh
            ${CMAKE_CURRENT_SOURCE_DIR}/glimmer/kernels/linear.cuh
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR} VERBATIM)
  add_custom_command(OUTPUT test_block_c_target_hip.o
    COMMAND ${HIPCC} ${GL_HIP_FLAGS} -c ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_block_c_target.cu -o test_block_c_target_hip.o
    DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_block_c_target.cu
            ${CMAKE_CURRENT_SOURCE_DIR}/tests/parity/fast_control.cuh
            ${CMAKE_CURRENT_SOURCE_DIR}/glimmer/target/target_engine.hpp
            ${CMAKE_CURRENT_SOURCE_DIR}/glimmer/runtime/graph.cuh
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR} VERBATIM)
  add_custom_command(OUTPUT test_block_de_hip.o
    COMMAND ${HIPCC} ${GL_HIP_FLAGS} -c ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_block_de.cu -o test_block_de_hip.o
    DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_block_de.cu
            ${CMAKE_CURRENT_SOURCE_DIR}/glimmer/tp/tp.hpp
            ${CMAKE_CURRENT_SOURCE_DIR}/glimmer/draft/dflash_engine.hpp
            ${CMAKE_CURRENT_SOURCE_DIR}/glimmer/runtime/graph.cuh
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR} VERBATIM)
  add_custom_command(OUTPUT test_block_b_linear_hip
    COMMAND ${HIPCC} ${GL_HIP_LINK_FLAGS} test_block_b_linear_hip.o linear.o pp_linear.o
      $<TARGET_FILE:glimmer_weights> -lgomp -lcrypto -o test_block_b_linear_hip
    DEPENDS test_block_b_linear_hip.o linear.o pp_linear.o glimmer_weights
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR} VERBATIM)
  add_custom_command(OUTPUT test_block_c_target_hip
    COMMAND ${HIPCC} ${GL_HIP_LINK_FLAGS} test_block_c_target_hip.o
      linear.o attn_prep.o attn_sm86.o norm_quant_sm86.o attention.o target_engine.o
      $<TARGET_FILE:glimmer_weights> -lgomp -lcrypto -o test_block_c_target_hip
    DEPENDS test_block_c_target_hip.o linear.o attn_prep.o attn_sm86.o norm_quant_sm86.o attention.o target_engine.o glimmer_weights
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR} VERBATIM)
  add_custom_command(OUTPUT test_block_de_hip
    COMMAND ${HIPCC} ${GL_HIP_LINK_FLAGS} test_block_de_hip.o
      runtime.o linear.o attn_prep.o attn_sm86.o norm_quant_sm86.o attention.o target_engine.o
      dflash_engine.o spec_commit.o selector_sm86.o tp_collectives.o
      $<TARGET_FILE:glimmer_weights> -lgomp -lcrypto -o test_block_de_hip
    DEPENDS test_block_de_hip.o runtime.o linear.o attn_prep.o attn_sm86.o norm_quant_sm86.o attention.o target_engine.o dflash_engine.o spec_commit.o selector_sm86.o tp_collectives.o glimmer_weights
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR} VERBATIM)
  add_custom_target(hip_tests ALL DEPENDS test_block_b_linear_hip test_block_c_target_hip test_block_de_hip)
  add_custom_target(hip_tests_build DEPENDS test_block_b_linear_hip test_block_c_target_hip test_block_de_hip)
  add_test(NAME block_b_synthetic COMMAND test_block_b_linear_hip --synthetic)
  add_test(NAME block_c_synthetic COMMAND test_block_c_target_hip --synthetic)
  add_test(NAME block_de_synthetic COMMAND test_block_de_hip --synthetic)
  add_test(NAME block_c_attention COMMAND test_block_c_target_hip --attention)
  add_test(NAME logit_gate_selftest COMMAND python3 ${CMAKE_CURRENT_SOURCE_DIR}/tests/logit_gate.py selftest)
  if(MODELS)
    set(_glimmer_model_root "${MODELS}")
  else()
    if(DEFINED ENV{GLIMMER_MODEL_ROOT})
      set(_glimmer_model_root "$ENV{GLIMMER_MODEL_ROOT}")
    else()
      set(_glimmer_model_root "$ENV{HOME}/models/Muse-Glimmer-1.5-30B-INT4")
    endif()
  endif()
  add_test(NAME block_b_model COMMAND test_block_b_linear_hip ${_glimmer_model_root} --model)
  set_tests_properties(block_b_model PROPERTIES ENVIRONMENT "HIP_VISIBLE_DEVICES=0" SKIP_RETURN_CODE 77 TIMEOUT 1800)
  set_tests_properties(block_b_synthetic block_c_synthetic block_de_synthetic block_c_attention PROPERTIES TIMEOUT 1800)
  set_tests_properties(block_c_synthetic block_de_synthetic PROPERTIES ENVIRONMENT "HIP_VISIBLE_DEVICES=0")
  set_tests_properties(block_b_synthetic block_c_attention PROPERTIES ENVIRONMENT "HIP_VISIBLE_DEVICES=0")

elseif(GLIMMER_CUDA)
  find_program(NVCC nvcc REQUIRED)
  set(CMAKE_CUDA_ARCHITECTURES 86 CACHE STRING "Target GPU")
  if(NOT CMAKE_CUDA_ARCHITECTURES STREQUAL "86")
    message(FATAL_ERROR "This backend targets sm_86")
  endif()
  execute_process(COMMAND ${NVCC} --version OUTPUT_VARIABLE version COMMAND_ERROR_IS_FATAL ANY)
  if(NOT version MATCHES "release 13[.]")
    message(FATAL_ERROR "Expected CUDA 13")
  endif()
  get_filename_component(bin ${NVCC} DIRECTORY)
  file(GLOB attn_headers CONFIGURE_DEPENDS glimmer/kernels/attn*.cuh)
  set(flags -arch=sm_86 -std=c++17 -I${bin}/../include/cccl -I${CMAKE_CURRENT_SOURCE_DIR} -Xptxas=-v)
  add_custom_command(OUTPUT runtime.o COMMAND ${NVCC} ${flags} -c ${CMAKE_CURRENT_SOURCE_DIR}/glimmer/runtime/base.cu -o runtime.o
    DEPENDS glimmer/runtime/base.cu glimmer/runtime/graph.cuh glimmer/runtime/transport.cuh glimmer/draft/conv.cuh glimmer/weights/layout.hpp)
  add_custom_command(OUTPUT glimmer_probe COMMAND ${NVCC} ${flags} -L${bin}/../lib ${CMAKE_CURRENT_SOURCE_DIR}/glimmer/runtime/probe.cu -o glimmer_probe
    DEPENDS glimmer/runtime/probe.cu)
  add_custom_target(sm86 ALL DEPENDS runtime.o glimmer_probe)

  add_custom_command(OUTPUT linear.o
    COMMAND ${NVCC} ${flags} -O3 -c ${CMAKE_CURRENT_SOURCE_DIR}/glimmer/kernels/linear.cu -o linear.o
    DEPENDS glimmer/kernels/linear.cu glimmer/kernels/linear_turbo.cuh glimmer/kernels/linear_narrow.cuh glimmer/kernels/linear_prefill.cuh glimmer/kernels/linear.cuh glimmer/weights/layout.hpp)
  add_custom_command(OUTPUT test_block_b_linear
    COMMAND ${NVCC} ${flags} -O3 -I${JSON_INCLUDE} -Xcompiler=-ffp-contract=off -L${bin}/../lib
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_block_b_linear.cu linear.o $<TARGET_FILE:glimmer_weights>
      -lgomp -lcrypto -o test_block_b_linear
    DEPENDS tests/test_block_b_linear.cu tests/parity/dense_replay.cuh glimmer/kernels/linear.cuh linear.o glimmer_weights)
  add_custom_target(block_b ALL DEPENDS test_block_b_linear)

  set(c_objects)
  foreach(unit kernels/attn_prep kernels/attn_sm86 kernels/norm_quant_sm86 prefill/attention target/target_engine)
    get_filename_component(name ${unit} NAME)
    add_custom_command(OUTPUT ${name}.o
      COMMAND ${NVCC} ${flags} -c ${CMAKE_CURRENT_SOURCE_DIR}/glimmer/${unit}.cu -o ${name}.o
      DEPENDS glimmer/${unit}.cu ${attn_headers} glimmer/kernels/attn_prep.cuh glimmer/kernels/norm_internal.cuh glimmer/target/target_engine.hpp)
    list(APPEND c_objects ${name}.o)
  endforeach()
  add_custom_command(OUTPUT test_block_c_target
    COMMAND ${NVCC} ${flags} -O3 -I${JSON_INCLUDE} -L${bin}/../lib ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_block_c_target.cu ${c_objects} -o test_block_c_target
    DEPENDS tests/test_block_c_target.cu tests/parity/fast_control.cuh ${c_objects})
  add_custom_target(block_c ALL DEPENDS test_block_c_target)

  set(de_objects)
  file(GLOB de_headers CONFIGURE_DEPENDS glimmer/draft/*.hpp glimmer/tp/*.hpp)
  foreach(src glimmer/draft/dflash_engine glimmer/draft/spec_commit glimmer/selector/selector_sm86 glimmer/tp/tp_collectives tests/test_block_de)
    get_filename_component(obj ${src} NAME)
    add_custom_command(OUTPUT ${obj}.o COMMAND ${NVCC} ${flags} -O3 -I${JSON_INCLUDE} -c ${CMAKE_CURRENT_SOURCE_DIR}/${src}.cu -o ${obj}.o DEPENDS ${src}.cu ${de_headers} ${attn_headers} glimmer/kernels/linear.cuh glimmer/runtime/graph.cuh)
    list(APPEND de_objects ${obj}.o)
  endforeach()
  add_custom_command(OUTPUT tp_probe COMMAND ${NVCC} ${flags} -L${bin}/../lib ${CMAKE_CURRENT_SOURCE_DIR}/glimmer/tp/tp_probe.cu -o tp_probe DEPENDS glimmer/tp/tp_probe.cu)
  add_custom_command(OUTPUT test_block_de COMMAND ${NVCC} ${flags} -L${bin}/../lib ${de_objects} -o test_block_de DEPENDS ${de_objects})
  add_custom_target(block_de ALL DEPENDS test_block_de tp_probe)

  set(GLIMMER_LT_ROOT "" CACHE PATH "Optional CUDA 13 cuBLASLt root for prefill comparisons")
  if(GLIMMER_LT_ROOT)
    set(lt_flags -DGLIMMER_USE_LT -I${GLIMMER_LT_ROOT}/include)
    set(lt_link -Xlinker=${GLIMMER_LT_ROOT}/lib/libcublasLt.so.13 -Xlinker=-rpath -Xlinker=${GLIMMER_LT_ROOT}/lib)
  endif()
  file(GLOB pp_headers CONFIGURE_DEPENDS glimmer/prefill/*.hpp)
  add_custom_command(OUTPUT pp_linear.o
    COMMAND ${NVCC} ${flags} ${lt_flags} -O3 -c ${CMAKE_CURRENT_SOURCE_DIR}/glimmer/prefill/linear.cu -o pp_linear.o
    DEPENDS glimmer/prefill/linear.cu ${pp_headers} glimmer/kernels/linear.cuh glimmer/weights/layout.hpp)
  add_custom_command(OUTPUT pp_transport.o
    COMMAND ${NVCC} ${flags} -O3 -c ${CMAKE_CURRENT_SOURCE_DIR}/glimmer/prefill/transport.cu -o pp_transport.o
    DEPENDS glimmer/prefill/transport.cu glimmer/prefill/transport.hpp)
  set(inference_objects ${de_objects} pp_linear.o pp_transport.o)
  list(REMOVE_ITEM inference_objects test_block_de.o)
  add_custom_command(OUTPUT glimmer_runner
    COMMAND ${NVCC} ${flags} -O3 -Xcompiler=-fopenmp -L${bin}/../lib ${CMAKE_CURRENT_SOURCE_DIR}/runner/glimmer_runner.cu
      linear.o ${c_objects} ${inference_objects} $<TARGET_FILE:glimmer_weights> $<TARGET_FILE:glimmer_host> -lgomp -lcrypto ${lt_link} -o glimmer_runner
    DEPENDS glimmer_host runner/control.hpp runner/request.hpp runner/glimmer_runner.cu runner/prefill_bench.cuh ${pp_headers} glimmer/kernels/linear.cuh glimmer/weights/weights.hpp
      ${de_headers} glimmer/target/target_engine.hpp linear.o ${c_objects} ${inference_objects} glimmer_weights)
  add_custom_target(runner ALL DEPENDS glimmer_runner tp_probe)
  add_dependencies(runner block_b block_c block_de)
endif()
