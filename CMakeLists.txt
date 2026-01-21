cmake_minimum_required(VERSION 3.16)
project(perception LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(BUILD_TESTS "Build unit tests" ON)

# ---- Logging Configuration ----
# Log levels: 0=ERROR, 1=WARN, 2=INFO, 3=DEBUG
set(LOG_LEVEL "3" CACHE STRING "Global log level (0=ERROR, 1=WARN, 2=INFO, 3=DEBUG)")
set_property(CACHE LOG_LEVEL PROPERTY STRINGS "0" "1" "2" "3")

# Map numeric level to logger.h constants
if(LOG_LEVEL EQUAL 0)
    add_compile_definitions(GLOBAL_LOG_LEVEL=LOG_LEVEL_ERROR)
elseif(LOG_LEVEL EQUAL 1)
    add_compile_definitions(GLOBAL_LOG_LEVEL=LOG_LEVEL_WARN)
elseif(LOG_LEVEL EQUAL 2)
    add_compile_definitions(GLOBAL_LOG_LEVEL=LOG_LEVEL_INFO)
elseif(LOG_LEVEL EQUAL 3)
    add_compile_definitions(GLOBAL_LOG_LEVEL=LOG_LEVEL_DEBUG)
else()
    message(WARNING "Invalid LOG_LEVEL=${LOG_LEVEL}, defaulting to INFO")
    add_compile_definitions(GLOBAL_LOG_LEVEL=LOG_LEVEL_INFO)
endif()

message(STATUS "Log level set to: ${LOG_LEVEL}")

# ---- Dependencies ----
list(APPEND CMAKE_PREFIX_PATH "${CMAKE_SOURCE_DIR}/third_party/libtorch")
find_package(Torch REQUIRED)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${TORCH_CXX_FLAGS}")

find_package(OpenCV REQUIRED)
#find_package(yaml-cpp REQUIRED)

include(FetchContent)
FetchContent_Declare(
        yaml-cpp
        GIT_REPOSITORY https://github.com/jbeder/yaml-cpp.git
        GIT_TAG yaml-cpp-0.7.0
)
set(YAML_CPP_BUILD_TESTS OFF)
set(YAML_CPP_BUILD_TOOLS OFF)
FetchContent_MakeAvailable(yaml-cpp)

# ---- Project libraries ----
add_subdirectory(core)
add_subdirectory(dataset)
add_subdirectory(utils)
add_subdirectory(pipeline)

# ---- Tests ----
if (BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()

add_executable(perception main.cpp)

target_link_libraries(perception
        PRIVATE
        pipeline
        perception_core
        perception_dataset
        perception_utils
)
