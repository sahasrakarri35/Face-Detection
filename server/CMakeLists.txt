# Routes live in a library so the integration tests can link the real server.
add_library(face_server_lib STATIC routes.cpp)
target_include_directories(face_server_lib PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(face_server_lib PUBLIC facecore Crow::Crow)

add_executable(face_server main.cpp)
target_link_libraries(face_server PRIVATE face_server_lib)
