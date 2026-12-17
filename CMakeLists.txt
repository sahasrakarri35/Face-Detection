cmake_minimum_required(VERSION 3.21)
project(face_recognition_webapp LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(OpenCV 4.8 CONFIG REQUIRED COMPONENTS core dnn objdetect imgcodecs imgproc)
find_package(Crow CONFIG REQUIRED)
find_package(nlohmann_json CONFIG REQUIRED)
find_package(GTest CONFIG REQUIRED)
find_package(ixwebsocket CONFIG REQUIRED)

# SQLite: vcpkg ships "unofficial-sqlite3"; elsewhere use CMake's FindSQLite3.
find_package(unofficial-sqlite3 CONFIG QUIET)
if(TARGET unofficial::sqlite3::sqlite3)
  set(FACECORE_SQLITE unofficial::sqlite3::sqlite3)
else()
  find_package(SQLite3 REQUIRED)
  set(FACECORE_SQLITE SQLite::SQLite3)
endif()

enable_testing()

add_subdirectory(core)
add_subdirectory(server)
add_subdirectory(tests)
