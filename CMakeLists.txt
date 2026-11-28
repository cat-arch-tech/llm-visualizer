# SPDX-License-Identifier: AGPL-3.0-or-later

cmake_minimum_required(VERSION 3.22)

project(modelviz
    VERSION 0.1.0
    DESCRIPTION "Local-First Cross-Platform ML Model Visualizer Core"
    LANGUAGES C CXX
)

set(CMAKE_C_STANDARD 17)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(MODELVIZ_BUILD_SHARED "Build libmodelviz as a shared library alongside static core" ON)
option(MODELVIZ_BUILD_CLI "Build modelviz-cli executable" ON)
option(MODELVIZ_BUILD_GUI "Build native GPU desktop GUI executable (modelviz-gui)" ON)
option(MODELVIZ_BUILD_TESTS "Build CTest unit and integration suite" ON)

# ---------------------------------------------------------------------------
# Vendored C99 yyjson (zero external dependencies, portable across MSVC/Clang/GCC/NDK)
# ---------------------------------------------------------------------------
add_library(yyjson STATIC
    third_party/yyjson/yyjson.c
)
target_include_directories(yyjson PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/yyjson
)
if(MSVC)
    target_compile_options(yyjson PRIVATE /W3 /utf-8)
else()
    target_compile_options(yyjson PRIVATE -Wall -Wextra -Wno-unused-parameter)
endif()

# ---------------------------------------------------------------------------
# Platform-specific backend sources (strictly isolated under core/platform/)
# ---------------------------------------------------------------------------
set(MODELVIZ_PLATFORM_SOURCES
    core/platform/file_source_stdio.cpp
    core/platform/file_source_buffer.cpp
)
set(MODELVIZ_PLATFORM_LIBS "")
set(MODELVIZ_PLATFORM_DEFS "")

if(WIN32)
    list(APPEND MODELVIZ_PLATFORM_SOURCES
        core/platform/file_source_win32.cpp
        core/platform/http_winhttp.cpp
    )
    list(APPEND MODELVIZ_PLATFORM_LIBS winhttp)
    list(APPEND MODELVIZ_PLATFORM_DEFS MV_PLATFORM_WIN32=1 NOMINMAX WIN32_LEAN_AND_MEAN)
else()
    # Portable fallback factories for non-Win32 platforms (Phase 4 adds POSIX mmap, libcurl, NSURLSession, JNI)
    list(APPEND MODELVIZ_PLATFORM_SOURCES
        core/platform/platform_portable_stub.cpp
    )
endif()

# ---------------------------------------------------------------------------
# Core C++20 Static Engine (used by shared ABI library, CLI, and unit tests)
# ---------------------------------------------------------------------------
set(MODELVIZ_CORE_SOURCES
    ${MODELVIZ_PLATFORM_SOURCES}
    core/common/dtype.cpp
    core/json/json_sanitized.cpp
    core/model/model_json.cpp
    core/formats/gguf_parser.cpp
    core/formats/safetensors_parser.cpp
    core/formats/loader.cpp
    core/hf/hf_client.cpp
    core/graph/rule_engine.cpp
    core/graph/memory_estimator.cpp
    core/graph/graph_json.cpp
    core/api/modelviz_api.cpp
)

function(modelviz_apply_strict_warnings target_name)
    if(MSVC)
        target_compile_options(${target_name} PRIVATE /W4 /WX /utf-8 /permissive- /EHsc)
    else()
        target_compile_options(${target_name} PRIVATE -Wall -Wextra -Wpedantic -Werror)
    endif()
endfunction()

add_library(modelviz_core STATIC ${MODELVIZ_CORE_SOURCES})
target_include_directories(modelviz_core
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/core
)
target_compile_definitions(modelviz_core
    PUBLIC MV_STATIC_DEFINE
    PRIVATE ${MODELVIZ_PLATFORM_DEFS}
)
target_link_libraries(modelviz_core
    PUBLIC yyjson
    PRIVATE ${MODELVIZ_PLATFORM_LIBS}
)
modelviz_apply_strict_warnings(modelviz_core)

# ---------------------------------------------------------------------------
# Shared C ABI Library (libmodelviz / modelviz.dll / libmodelviz.so / .dylib)
# ---------------------------------------------------------------------------
if(MODELVIZ_BUILD_SHARED)
    add_library(modelviz SHARED ${MODELVIZ_CORE_SOURCES})
    target_include_directories(modelviz
        PUBLIC
            ${CMAKE_CURRENT_SOURCE_DIR}/include
        PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/core
    )
    target_compile_definitions(modelviz
        PRIVATE
            MV_BUILDING_DLL
            ${MODELVIZ_PLATFORM_DEFS}
    )
    target_link_libraries(modelviz
        PRIVATE
            yyjson
            ${MODELVIZ_PLATFORM_LIBS}
    )
    set_target_properties(modelviz PROPERTIES
        C_VISIBILITY_PRESET hidden
        CXX_VISIBILITY_PRESET hidden
        VISIBILITY_INLINES_HIDDEN ON
    )
    modelviz_apply_strict_warnings(modelviz)
endif()

# ---------------------------------------------------------------------------
# CLI Executable (modelviz-cli)
# ---------------------------------------------------------------------------
if(MODELVIZ_BUILD_CLI)
    add_executable(modelviz-cli
        cli/main.cpp
    )
    if(MODELVIZ_BUILD_SHARED)
        target_link_libraries(modelviz-cli PRIVATE modelviz)
    else()
        target_link_libraries(modelviz-cli PRIVATE modelviz_core)
    endif()
    modelviz_apply_strict_warnings(modelviz-cli)
endif()

# ---------------------------------------------------------------------------
# Native GPU Desktop GUI (Dear ImGui + Win32/DirectX 11, single standalone .exe)
# ---------------------------------------------------------------------------
if(MODELVIZ_BUILD_GUI AND WIN32)
    add_library(imgui STATIC
        third_party/imgui/imgui.cpp
        third_party/imgui/imgui_draw.cpp
        third_party/imgui/imgui_tables.cpp
        third_party/imgui/imgui_widgets.cpp
        third_party/imgui/backends/imgui_impl_win32.cpp
        third_party/imgui/backends/imgui_impl_dx11.cpp
    )
    target_include_directories(imgui PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party/imgui
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party/imgui/backends
    )
    if(MSVC)
        target_compile_options(imgui PRIVATE /W3 /utf-8)
    endif()

    add_executable(modelviz-gui WIN32
        gui/ui_app.cpp
        gui/main_win32_dx11.cpp
    )
    target_link_libraries(modelviz-gui PRIVATE
        modelviz_core
        imgui
        d3d11
        dxgi
        ole32
        shell32
    )
    target_compile_definitions(modelviz-gui PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
    modelviz_apply_strict_warnings(modelviz-gui)

    # Copy external declarative rules next to modelviz-gui.exe so it runs standalone anywhere
    add_custom_command(TARGET modelviz-gui POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_directory
            ${CMAKE_CURRENT_SOURCE_DIR}/rules
            $<TARGET_FILE_DIR:modelviz-gui>/rules
    )
endif()

# ---------------------------------------------------------------------------
# CTest Unit & Integration Suite
# ---------------------------------------------------------------------------
if(MODELVIZ_BUILD_TESTS)
    enable_testing()

    add_executable(modelviz_tests
        tests/test_main.cpp
        tests/test_json_sanitizer.cpp
        tests/test_platform_sources.cpp
        tests/test_gguf_parser.cpp
        tests/test_safetensors_parser.cpp
        tests/test_hf_range_client.cpp
        tests/test_rule_engine.cpp
        tests/test_memory_estimator.cpp
    )
    target_link_libraries(modelviz_tests PRIVATE modelviz_core)
    target_compile_definitions(modelviz_tests PRIVATE
        MODELVIZ_DEFAULT_RULES_DIR="${CMAKE_CURRENT_SOURCE_DIR}/rules"
    )
    modelviz_apply_strict_warnings(modelviz_tests)

    # Also compile a strict C17 ABI smoke test in pure C to guarantee header C compatibility
    add_executable(modelviz_c_abi_test
        tests/test_c_abi.c
    )
    if(MODELVIZ_BUILD_SHARED)
        target_link_libraries(modelviz_c_abi_test PRIVATE modelviz)
    else()
        target_link_libraries(modelviz_c_abi_test PRIVATE modelviz_core)
    endif()
    if(MSVC)
        target_compile_options(modelviz_c_abi_test PRIVATE /W4 /WX /utf-8 /std:c17)
    else()
        target_compile_options(modelviz_c_abi_test PRIVATE -Wall -Wextra -Wpedantic -Werror -std=c17)
    endif()

    add_test(NAME json_sanitizer COMMAND modelviz_tests --suite=json_sanitizer)
    add_test(NAME platform_sources COMMAND modelviz_tests --suite=platform_sources)
    add_test(NAME gguf_parser COMMAND modelviz_tests --suite=gguf_parser)
    add_test(NAME safetensors_parser COMMAND modelviz_tests --suite=safetensors_parser)
    add_test(NAME hf_range_client COMMAND modelviz_tests --suite=hf_range_client)
    add_test(NAME rule_engine COMMAND modelviz_tests --suite=rule_engine)
    add_test(NAME memory_estimator COMMAND modelviz_tests --suite=memory_estimator)
    add_test(NAME c_abi_header_and_lifecycle COMMAND modelviz_c_abi_test)
endif()
