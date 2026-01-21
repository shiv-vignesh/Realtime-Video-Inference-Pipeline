add_library(pipeline STATIC
    pipeline.h
    pipeline.cpp
        stage.cpp
        stage.h
        runtimeContext.cpp
        runtimeContext.h
)

target_include_directories(pipeline PUBLIC ${CMAKE_CURRENT_SOURCE_DIR} ${TORCH_LIBRARIES})

target_link_libraries(pipeline
        PUBLIC
        perception_core
        perception_dataset
        perception_utils
        ${OpenCV_LIBS}
        ${TORCH_LIBRARIES}
)