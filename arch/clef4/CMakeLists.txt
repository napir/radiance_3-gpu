# Built in radiance's tree (arch/CMakeLists.txt globs arch/*/CMakeLists.txt, so this
# needs no registration anywhere); the guard also serves a standalone build against
# an installed radiance, like arch/clef's.
if(NOT COMMAND rad_add_plugin)
  cmake_minimum_required(VERSION 3.21)
  project(clef4 LANGUAGES CXX)
  find_package(radiance REQUIRED)
  rad_plugin_defaults()
endif()

rad_add_plugin(clef4 architectures SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/clef4.cpp)
