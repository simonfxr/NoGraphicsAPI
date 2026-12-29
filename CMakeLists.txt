cmake_minimum_required(VERSION 3.24)

project(NoGraphicsAPI VERSION 0.1.0 LANGUAGES CXX)

if(MINGW)
    message(FATAL_ERROR "NoGraphicsAPI does not support MinGW")
endif()
if(NOT CMAKE_SIZEOF_VOID_P EQUAL 8)
    message(FATAL_ERROR "NoGraphicsAPI requires a 64-bit target")
endif()

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

option(NOGRAPHICSAPI_BUILD_EXAMPLES "Build NoGraphicsAPI examples" OFF)
option(NOGRAPHICSAPI_BUILD_TESTS "Build NoGraphicsAPI tests" OFF)
if(APPLE)
    set(NOGRAPHICSAPI_BACKEND metal CACHE STRING "Graphics backend: vulkan, d3d12 or metal")
else()
    set(NOGRAPHICSAPI_BACKEND vulkan CACHE STRING "Graphics backend: vulkan, d3d12 or metal")
endif()
set_property(CACHE NOGRAPHICSAPI_BACKEND PROPERTY STRINGS vulkan d3d12 metal)
if(NOT NOGRAPHICSAPI_BACKEND MATCHES "^(vulkan|d3d12|metal)$")
    message(FATAL_ERROR "NOGRAPHICSAPI_BACKEND must be vulkan, d3d12 or metal, not '${NOGRAPHICSAPI_BACKEND}'")
endif()
if((NOGRAPHICSAPI_BACKEND STREQUAL "metal" AND NOT APPLE) OR (APPLE AND NOT NOGRAPHICSAPI_BACKEND STREQUAL "metal"))
    message(FATAL_ERROR "The ${NOGRAPHICSAPI_BACKEND} backend does not support ${CMAKE_SYSTEM_NAME}")
endif()
if(NOGRAPHICSAPI_BACKEND STREQUAL "d3d12" AND NOT WIN32)
    message(FATAL_ERROR "The d3d12 backend requires Windows")
endif()
if(NOGRAPHICSAPI_BACKEND STREQUAL "d3d12" AND NOGRAPHICSAPI_BUILD_EXAMPLES)
    message(FATAL_ERROR "The examples have no shaders for the d3d12 backend")
endif()

# CMake adds /EHsc to MSVC's default flags. Remove it before adding the explicit
# no-exceptions mode below so cl.exe does not report an option-override warning.
if(MSVC OR CMAKE_CXX_SIMULATE_ID STREQUAL "MSVC")
    string(REPLACE "/EHsc" "" CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS}")
endif()

function(NoGraphicsAPI_disable_exceptions target)
    if(MSVC OR CMAKE_CXX_SIMULATE_ID STREQUAL "MSVC")
        target_compile_options(${target} PRIVATE /EHs-c- /GR-)
        target_compile_definitions(${target} PRIVATE _HAS_EXCEPTIONS=0)
    elseif(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
        target_compile_options(${target} PRIVATE -fno-exceptions -fno-rtti)
    endif()
endfunction()

if(NOGRAPHICSAPI_BACKEND STREQUAL "metal")
    if(NOT CMAKE_OSX_DEPLOYMENT_TARGET)
        set(CMAKE_OSX_DEPLOYMENT_TARGET "26.0")
    elseif(CMAKE_OSX_DEPLOYMENT_TARGET VERSION_LESS "26.0")
        message(FATAL_ERROR "The Metal backend requires macOS or iOS 26 or newer")
    endif()
    enable_language(OBJCXX)
    set(CMAKE_OBJCXX_STANDARD 20)
    set(CMAKE_OBJCXX_STANDARD_REQUIRED ON)
    set(NoGraphicsAPI_backend_source src/NoGraphicsAPIMetal.mm)
    message(STATUS "Using Metal 4")
elseif(NOGRAPHICSAPI_BACKEND STREQUAL "d3d12")
    set(NoGraphicsAPI_backend_source src/NoGraphicsAPID3D12.cpp)
    message(STATUS "Using D3D12")
else()
    find_package(Vulkan 1.4.357 REQUIRED)
    set(NoGraphicsAPI_backend_source src/NoGraphicsAPI.cpp)
    message(STATUS "Using Vulkan ${Vulkan_VERSION}: ${Vulkan_LIBRARY}")
    message(STATUS "Using Vulkan headers: ${Vulkan_INCLUDE_DIR}")
endif()

add_library(NoGraphicsAPI STATIC
    include/NoGraphicsAPI/types.h
    include/NoGraphicsAPI/span.hpp
    include/NoGraphicsAPI/traits.hpp
    include/NoGraphicsAPI/bit.hpp
    include/NoGraphicsAPI/NoGraphicsAPI.hpp
    ${NoGraphicsAPI_backend_source}
)
add_library(NoGraphicsAPI::NoGraphicsAPI ALIAS NoGraphicsAPI)
set_target_properties(NoGraphicsAPI PROPERTIES EXPORT_NAME NoGraphicsAPI)

target_compile_features(NoGraphicsAPI PUBLIC cxx_std_20)
target_include_directories(NoGraphicsAPI PUBLIC
    $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)
if(NOGRAPHICSAPI_BACKEND STREQUAL "metal")
    target_link_libraries(NoGraphicsAPI PRIVATE "-framework Metal" "-framework Foundation" "-framework QuartzCore" "-framework CoreGraphics")
    target_compile_options(NoGraphicsAPI PRIVATE -fno-objc-arc)
elseif(NOGRAPHICSAPI_BACKEND STREQUAL "d3d12")
    target_link_libraries(NoGraphicsAPI PRIVATE d3d12 dxgi dxguid user32)
else()
    target_link_libraries(NoGraphicsAPI PUBLIC Vulkan::Headers PRIVATE Vulkan::Vulkan)
endif()
NoGraphicsAPI_disable_exceptions(NoGraphicsAPI)

if(MSVC)
    target_compile_options(NoGraphicsAPI PRIVATE /W4 /permissive-)
else()
    target_compile_options(NoGraphicsAPI PRIVATE
        -Wall
        -Wextra
        -Wpedantic
        -Wconversion
        -Wshadow
        -Wno-missing-field-initializers
    )
endif()

if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    target_compile_options(NoGraphicsAPI PRIVATE -Wno-missing-field-initializers)
endif()

add_subdirectory(utility)
# The shader helper builds SPIR-V and metallibs. DXIL for the D3D12 ABI comes from the application.
if(NOT NOGRAPHICSAPI_BACKEND STREQUAL "d3d12")
    include(cmake/NoGraphicsAPIShaders.cmake)
endif()

if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND (NOGRAPHICSAPI_BUILD_EXAMPLES OR NOGRAPHICSAPI_BUILD_TESTS))
    include(cmake/NoGraphicsAPILinuxWindow.cmake)
endif()

if(NOGRAPHICSAPI_BUILD_EXAMPLES)
    add_subdirectory(examples)
endif()

if(NOGRAPHICSAPI_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()

install(TARGETS
        NoGraphicsAPI
    EXPORT NoGraphicsAPITargets
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
    INCLUDES DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
)
install(DIRECTORY include/NoGraphicsAPI
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
)

configure_package_config_file(
    cmake/NoGraphicsAPIConfig.cmake.in
    ${CMAKE_CURRENT_BINARY_DIR}/NoGraphicsAPIConfig.cmake
    INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/NoGraphicsAPI
)
write_basic_package_version_file(
    ${CMAKE_CURRENT_BINARY_DIR}/NoGraphicsAPIConfigVersion.cmake
    VERSION ${PROJECT_VERSION}
    COMPATIBILITY SameMajorVersion
)

install(EXPORT NoGraphicsAPITargets
    FILE NoGraphicsAPITargets.cmake
    NAMESPACE NoGraphicsAPI::
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/NoGraphicsAPI
)
install(FILES
        ${CMAKE_CURRENT_BINARY_DIR}/NoGraphicsAPIConfig.cmake
        ${CMAKE_CURRENT_BINARY_DIR}/NoGraphicsAPIConfigVersion.cmake
        cmake/NoGraphicsAPIShaders.cmake
        tools/compile_shader.py
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/NoGraphicsAPI
)
install(FILES
        LICENSE
        THIRD_PARTY_NOTICES.md
        examples/cube/LICENSE-Apache-2.0.txt
    DESTINATION ${CMAKE_INSTALL_DOCDIR}
)

if(CMAKE_GENERATOR MATCHES "^Visual Studio" AND NOGRAPHICSAPI_BUILD_EXAMPLES)
    cmake_path(GET Vulkan_INCLUDE_DIR PARENT_PATH vulkan_sdk_dir)
    foreach(example_target IN ITEMS
            example_triangle
            example_cube
            example_deferred_renderer)
        get_target_property(example_binary_dir ${example_target} BINARY_DIR)
        set_target_properties(${example_target} PROPERTIES
            VS_DEBUGGER_WORKING_DIRECTORY "${example_binary_dir}"
            VS_DEBUGGER_ENVIRONMENT
                "VK_LAYER_PATH=${vulkan_sdk_dir}/Bin\nVK_LOADER_LAYERS_DISABLE=~implicit~")
    endforeach()

    set_property(DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
        PROPERTY VS_STARTUP_PROJECT example_triangle)
endif()
