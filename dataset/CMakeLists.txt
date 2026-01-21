add_library(perception_dataset STATIC
        frameSource.h
        imageSource.cpp
        opencvVideoSource.cpp
)

target_include_directories(perception_dataset
        PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}
)

target_link_libraries(perception_dataset
        PUBLIC
        perception_core
        ${OpenCV_LIBS}
)
