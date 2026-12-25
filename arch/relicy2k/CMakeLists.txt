if(NOT COMMAND rad_add_plugin)
  cmake_minimum_required(VERSION 3.21)
  project(relicy2k LANGUAGES CXX)
  find_package(radiance REQUIRED)
  rad_plugin_defaults()
endif()

rad_add_plugin(relicy2k architectures SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/relicy2k.cpp)
