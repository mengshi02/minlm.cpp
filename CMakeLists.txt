cmake_minimum_required(VERSION 3.16)
project(minlm VERSION 1.1.0 LANGUAGES CXX)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_CONFIGURATION_TYPES AND NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(THREADS_PREFER_PTHREAD_FLAG TRUE)
find_package(Threads REQUIRED)

function(configure_minlm_target target)
    set_target_properties(${target} PROPERTIES
        CXX_STANDARD 20
        CXX_STANDARD_REQUIRED YES
        CXX_EXTENSIONS NO
        RUNTIME_OUTPUT_DIRECTORY "$<1:${PROJECT_BINARY_DIR}/bin>"
    )
    target_link_libraries(${target} PRIVATE Threads::Threads)
    if(MSVC)
        target_compile_options(${target} PRIVATE /utf-8)
    endif()
endfunction()

add_executable(minlm minlm.cpp)
configure_minlm_target(minlm)

add_executable(minlm-verify EXCLUDE_FROM_ALL tests/verify.cpp)
configure_minlm_target(minlm-verify)

add_executable(minlm-vision-bench EXCLUDE_FROM_ALL tests/vision-bench.cpp)
configure_minlm_target(minlm-vision-bench)
