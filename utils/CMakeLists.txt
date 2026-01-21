add_library(perception_utils INTERFACE
        configLoader.h)

target_include_directories(perception_utils INTERFACE ${CMAKE_CURRENT_SOURCE_DIR})

target_link_libraries(perception_utils INTERFACE yaml-cpp::yaml-cpp)
