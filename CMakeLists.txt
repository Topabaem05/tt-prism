cmake_minimum_required(VERSION 3.24)

project(tt_hyrender VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

include(GNUInstallDirs)
include(CTest)

set(HYRENDER_SOURCES
    src/host/hyrender_engine.cpp
    src/host/weight_packer.cpp
    src/host/vulkan_interop.cpp
    src/host/igbuffer_producer.cpp
    src/host/noc_halo_model.cpp
)

add_library(hyrender STATIC ${HYRENDER_SOURCES})
add_library(hyrender::hyrender ALIAS hyrender)

target_include_directories(hyrender
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)

set(HYRENDER_WARN_FLAGS "")
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    set(HYRENDER_WARN_FLAGS -Wall -Wextra -Wpedantic)
    target_compile_options(hyrender PRIVATE ${HYRENDER_WARN_FLAGS} -ffp-contract=off)
endif()

add_executable(hyrender_cli tools/hyrender_cli.cpp)
target_link_libraries(hyrender_cli PRIVATE hyrender::hyrender)
target_compile_options(hyrender_cli PRIVATE ${HYRENDER_WARN_FLAGS})

add_executable(hyrender_pack_weights tools/weight_pack_cli.cpp)
target_link_libraries(hyrender_pack_weights PRIVATE hyrender::hyrender)
target_compile_options(hyrender_pack_weights PRIVATE ${HYRENDER_WARN_FLAGS})

if(BUILD_TESTING)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/sim_gates/test_g0_static_l1_layout.cpp")
        add_executable(test_g0_static_l1_layout tests/sim_gates/test_g0_static_l1_layout.cpp)
        target_link_libraries(test_g0_static_l1_layout PRIVATE hyrender::hyrender)
        target_compile_options(test_g0_static_l1_layout PRIVATE ${HYRENDER_WARN_FLAGS})
        add_test(NAME gate_g0 COMMAND test_g0_static_l1_layout)
    endif()

    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/sim_gates/test_g1_halo_deadlock.cpp")
        add_executable(test_g1_halo_deadlock tests/sim_gates/test_g1_halo_deadlock.cpp)
        target_link_libraries(test_g1_halo_deadlock PRIVATE hyrender::hyrender)
        target_compile_options(test_g1_halo_deadlock PRIVATE ${HYRENDER_WARN_FLAGS})
        add_test(NAME gate_g1 COMMAND test_g1_halo_deadlock)
    endif()

    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/sim_gates/test_g3_motion_aux_contract.cpp")
        add_executable(test_g3_motion_aux_contract tests/sim_gates/test_g3_motion_aux_contract.cpp)
        target_link_libraries(test_g3_motion_aux_contract PRIVATE hyrender::hyrender)
        target_compile_options(test_g3_motion_aux_contract PRIVATE ${HYRENDER_WARN_FLAGS})
        add_test(NAME gate_g3_motion_aux COMMAND test_g3_motion_aux_contract)
    endif()

    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/sim_gates/test_g4_full120_3d_layout.cpp")
        add_executable(test_g4_full120_3d_layout tests/sim_gates/test_g4_full120_3d_layout.cpp)
        target_link_libraries(test_g4_full120_3d_layout PRIVATE hyrender::hyrender)
        target_compile_options(test_g4_full120_3d_layout PRIVATE ${HYRENDER_WARN_FLAGS})
        add_test(NAME gate_g4_full120_3d COMMAND test_g4_full120_3d_layout)
    endif()

    find_package(Python3 COMPONENTS Interpreter)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/sim_gates/test_g2_ttsim_numerical.py" AND Python3_Interpreter_FOUND)
        set(HYRENDER_TEST_PYTHON "${Python3_EXECUTABLE}")
        if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/.venv/bin/python")
            set(HYRENDER_TEST_PYTHON "${CMAKE_CURRENT_SOURCE_DIR}/.venv/bin/python")
        endif()
        add_test(NAME gate_g2
            COMMAND "${HYRENDER_TEST_PYTHON}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/sim_gates/test_g2_ttsim_numerical.py"
                    --cli "$<TARGET_FILE:hyrender_cli>"
                    --packer "$<TARGET_FILE:hyrender_pack_weights>"
            WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
        set_tests_properties(gate_g2 PROPERTIES
            ENVIRONMENT "PYTHONPATH=${CMAKE_CURRENT_SOURCE_DIR}")
    endif()

    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/sim/multistrip_halo_model.py" AND Python3_Interpreter_FOUND)
        set(HYRENDER_MODEL_PYTHON "${Python3_EXECUTABLE}")
        if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/.venv/bin/python")
            set(HYRENDER_MODEL_PYTHON "${CMAKE_CURRENT_SOURCE_DIR}/.venv/bin/python")
        endif()
        add_test(NAME gate_multistrip_model
            COMMAND "${HYRENDER_MODEL_PYTHON}" "${CMAKE_CURRENT_SOURCE_DIR}/sim/multistrip_halo_model.py" --frames 100
            WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
    endif()

    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/sim_gates/test_frame_sampling.py" AND Python3_Interpreter_FOUND)
        set(HYRENDER_SAMPLING_PYTHON "${Python3_EXECUTABLE}")
        if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/.venv/bin/python")
            set(HYRENDER_SAMPLING_PYTHON "${CMAKE_CURRENT_SOURCE_DIR}/.venv/bin/python")
        endif()
        add_test(NAME gate_frame_sampling
            COMMAND "${HYRENDER_SAMPLING_PYTHON}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/sim_gates/test_frame_sampling.py"
            WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
    endif()

    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/sim_gates/test_parallel_shards.py" AND Python3_Interpreter_FOUND)
        set(HYRENDER_SHARD_PYTHON "${Python3_EXECUTABLE}")
        if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/.venv/bin/python")
            set(HYRENDER_SHARD_PYTHON "${CMAKE_CURRENT_SOURCE_DIR}/.venv/bin/python")
        endif()
        add_test(NAME gate_parallel_shards
            COMMAND "${HYRENDER_SHARD_PYTHON}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/sim_gates/test_parallel_shards.py"
            WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
    endif()

    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/sim_gates/test_g4_temporal_sr.py" AND Python3_Interpreter_FOUND)
        set(HYRENDER_TEMPORAL_PYTHON "${Python3_EXECUTABLE}")
        if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/.venv/bin/python")
            set(HYRENDER_TEMPORAL_PYTHON "${CMAKE_CURRENT_SOURCE_DIR}/.venv/bin/python")
        endif()
        add_test(NAME gate_g4_temporal_sr
            COMMAND "${HYRENDER_TEMPORAL_PYTHON}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/sim_gates/test_g4_temporal_sr.py"
            WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
    endif()

    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/sim_gates/test_g4_engine_temporal.cpp")
        add_executable(test_g4_engine_temporal tests/sim_gates/test_g4_engine_temporal.cpp)
        target_link_libraries(test_g4_engine_temporal PRIVATE hyrender::hyrender)
        target_compile_options(test_g4_engine_temporal PRIVATE ${HYRENDER_WARN_FLAGS} -ffp-contract=off)
        add_test(NAME gate_g4_engine_temporal COMMAND test_g4_engine_temporal)
    endif()

    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/sim_gates/test_synthetic_capture.py" AND Python3_Interpreter_FOUND)
        set(HYRENDER_CAPTURE_PYTHON "${Python3_EXECUTABLE}")
        if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/.venv/bin/python")
            set(HYRENDER_CAPTURE_PYTHON "${CMAKE_CURRENT_SOURCE_DIR}/.venv/bin/python")
        endif()
        add_test(NAME gate_synthetic_capture
            COMMAND "${HYRENDER_CAPTURE_PYTHON}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/sim_gates/test_synthetic_capture.py"
            WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
    endif()

    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/sim_gates/test_m1_full168_reference.cpp")
        add_executable(test_m1_full168_reference tests/sim_gates/test_m1_full168_reference.cpp)
        target_link_libraries(test_m1_full168_reference PRIVATE hyrender::hyrender)
        target_compile_options(test_m1_full168_reference PRIVATE ${HYRENDER_WARN_FLAGS} -ffp-contract=off)
    endif()

    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/sim_gates/test_m1_full168_parity.py" AND Python3_Interpreter_FOUND)
        set(HYRENDER_FULL168_PYTHON "${Python3_EXECUTABLE}")
        if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/.venv/bin/python")
            set(HYRENDER_FULL168_PYTHON "${CMAKE_CURRENT_SOURCE_DIR}/.venv/bin/python")
        endif()
        add_test(NAME gate_m1_full168
            COMMAND "${HYRENDER_FULL168_PYTHON}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/sim_gates/test_m1_full168_parity.py"
                    --helper "$<TARGET_FILE:test_m1_full168_reference>"
                    --weights "${CMAKE_CURRENT_SOURCE_DIR}/sim/reference_weights_full168.bfp8"
            WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
        set_tests_properties(gate_m1_full168 PROPERTIES
            ENVIRONMENT "PYTHONPATH=${CMAKE_CURRENT_SOURCE_DIR}")
    endif()
endif()

install(TARGETS hyrender hyrender_cli hyrender_pack_weights
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
)
install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})

