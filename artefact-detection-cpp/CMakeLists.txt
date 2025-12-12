cmake_minimum_required(VERSION 3.24)
project(artefact_detection_cpp)

set(CMAKE_CXX_STANDARD 17)

set(CMAKE_CXX_FLAGS "-Wall -Wextra")
set(CMAKE_CXX_FLAGS_DEBUG "-g")
set(CMAKE_CXX_FLAGS_RELEASE "-O3")

LIST( APPEND CMAKE_MODULE_PATH
        ${CMAKE_SOURCE_DIR}/cmake
        ${CMAKE_SOURCE_DIR}/cmake/Modules
        )

FILE( GLOB filenames "cmake/Macros/*.cmake" )
FOREACH( filename ${filenames} )
    INCLUDE( ${filename} )
ENDFOREACH()

FIND_PACKAGE( FLANN )

IF( FLANN_FOUND )
    SET( ALEPH_WITH_FLANN TRUE )

    # More recent version of FLANN require this. Maybe this should rather
    # be handled in the `FindFLANN.cmake` file.
    FIND_PACKAGE( lz4 )
ENDIF()

find_package(OpenCV REQUIRED)
set(Aleph_DIR "/usr/local/lib/cmake")
find_package(Aleph CONFIG REQUIRED)
include_directories(${Aleph_INCLUDE_DIRS} ${OpenCV_INCLUDE_DIRS})

add_executable(artefact_detection_cpp
        src/artefact_detection.cpp
        src/tools.cpp
        src/helpers.cpp)

target_link_libraries(artefact_detection_cpp ${OpenCV_LIBS} ${LZ4_LIBRARIES})
target_include_directories(artefact_detection_cpp PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)