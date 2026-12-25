cmake_minimum_required(VERSION 3.16 FATAL_ERROR)
project(shield_slab LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(Geant4 REQUIRED ui_all vis_all)
include(${Geant4_USE_FILE})

add_executable(shield_slab shield_slab.cc)
target_link_libraries(shield_slab ${Geant4_LIBRARIES})
