#include <cstdio>

#include "facecore/version.hpp"

int main() {
  std::printf("face_server (facecore %s)\n", facecore::version());
  return 0;
}
