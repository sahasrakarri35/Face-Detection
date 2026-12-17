add_library(facecore STATIC
  src/version.cpp
  src/matcher.cpp
  src/protocol.cpp
  src/detector.cpp
  src/embedder.cpp
  src/sqlite_store.cpp
  src/face_engine.cpp
)
target_include_directories(facecore PUBLIC include)
target_compile_features(facecore PUBLIC cxx_std_17)
target_link_libraries(facecore
  PUBLIC ${OpenCV_LIBS} nlohmann_json::nlohmann_json
  PRIVATE ${FACECORE_SQLITE})
