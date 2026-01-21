add_library(perception_core STATIC
        preprocess/preprocessor.cpp
        postprocess/postProcess.cpp
        postprocess/postProcess.h
)

target_include_directories(perception_core
        PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${OpenCV_INCLUDE_DIRS}
        ${TORCH_INCLUDE_DIRS}
)

target_link_libraries(perception_core
        PUBLIC
        ${OpenCV_LIBS}
        ${TORCH_LIBRARIES}
        perception_utils
)
