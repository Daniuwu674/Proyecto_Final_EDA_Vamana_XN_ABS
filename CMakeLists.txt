cmake_minimum_required(VERSION 3.28)
project(usearch_abs_bridge C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()

if(WIN32)
  file(TO_CMAKE_PATH "$ENV{USERPROFILE}/USearch" USEARCH_DEFAULT_DIR)
else()
  set(USEARCH_DEFAULT_DIR "$ENV{HOME}/USearch")
endif()
set(USEARCH_DIR "${USEARCH_DEFAULT_DIR}" CACHE PATH "Carpeta de USearch (commit 840374a)")
option(USEARCH_ALLOW_OTHER_COMMIT "Continuar aunque las cabeceras de USearch no sean las del commit 840374a" OFF)

set(RAM_INDEX_FILE "${USEARCH_DIR}/include/usearch/dense/ram_index.hpp")
set(TYPES_FILE "${USEARCH_DIR}/include/usearch/dense/types.hpp")
if(NOT EXISTS "${RAM_INDEX_FILE}")
  message(FATAL_ERROR "USEARCH_DIR no apunta a una carpeta de USearch: ${USEARCH_DIR}")
endif()

function(sha256_of_text_file path_ out_var_)
  file(READ "${path_}" content_)
  string(REPLACE "\r\n" "\n" content_ "${content_}")
  string(SHA256 hash_ "${content_}")
  set(${out_var_} "${hash_}" PARENT_SCOPE)
endfunction()

sha256_of_text_file("${RAM_INDEX_FILE}" ram_index_hash_)
sha256_of_text_file("${TYPES_FILE}" types_hash_)
set(EXPECTED_RAM_INDEX_HASH "07c7ac4c296098e17271b047e41eb2960c722c32a4e1120878a7737e2857d1ad")
set(EXPECTED_TYPES_HASH "5b2d252418c89098d89f2f28635901a181d09b0e19c181c55b80719c16dfa19f")
if(NOT ram_index_hash_ STREQUAL EXPECTED_RAM_INDEX_HASH OR NOT types_hash_ STREQUAL EXPECTED_TYPES_HASH)
  if(USEARCH_ALLOW_OTHER_COMMIT)
    message(WARNING "Las cabeceras de USearch NO son las del commit 840374a; el parche podria no corresponder.")
  else()
    message(FATAL_ERROR
      "Las cabeceras de USearch en ${USEARCH_DIR} no son las del commit 840374a, para el que esta hecho el parche.\n"
      "  ram_index.hpp: ${ram_index_hash_}\n  types.hpp:     ${types_hash_}\n"
      "Clona ese commit (git clone https://github.com/unum-cloud/USearch; git checkout 840374a) y apunta USEARCH_DIR ahi, "
      "o define -DUSEARCH_ALLOW_OTHER_COMMIT=ON bajo tu responsabilidad.")
  endif()
endif()

include(FetchContent)
function(add_sibling name_ link_target_ repository_ tag_)
  if(EXISTS "${USEARCH_DIR}/${name_}/CMakeLists.txt")
    add_subdirectory("${USEARCH_DIR}/${name_}" "${CMAKE_BINARY_DIR}/sibling_${name_}" EXCLUDE_FROM_ALL SYSTEM)
  else()
    message(STATUS "${name_}: no esta en ${USEARCH_DIR}, se descarga el commit ${tag_}")
    FetchContent_Declare(${name_} GIT_REPOSITORY ${repository_} GIT_TAG ${tag_} EXCLUDE_FROM_ALL SYSTEM)
    FetchContent_MakeAvailable(${name_})
  endif()
endfunction()

add_sibling(numkong numkong::header https://github.com/ashvardanian/NumKong 8870e51d68b11d5a713ce5d647df98d8960f542d)
add_sibling(forkunion forkunion::header https://github.com/ashvardanian/ForkUnion ce67be6511ce8cfc4b139b3e7266ec0e5edc372c)
add_sibling(stringzilla stringzilla::header https://github.com/ashvardanian/StringZilla ff22abca2e1f271f37bd8cb10174bc9dd37ed4e7)
add_sibling(smashtable smashtable::header https://github.com/ashvardanian/SmashTable 30e349dcd1e582896386d959d4a36badce061787)

find_package(Threads REQUIRED)

set(PROJECT_SOURCES
  ${CMAKE_CURRENT_SOURCE_DIR}/bridge.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/proyecto_vamana/vamana.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/proyecto_vamana/abs_search.cpp)

function(configure_bridge target_ patched_ f16_)
  add_executable(${target_} ${PROJECT_SOURCES})
  if(f16_)
    target_compile_definitions(${target_} PRIVATE BRIDGE_F16=1)
  endif()
  if(patched_)
    target_include_directories(${target_} BEFORE PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/patched_include)
  endif()
  target_include_directories(${target_} PRIVATE
    ${USEARCH_DIR}/include ${USEARCH_DIR}/c ${CMAKE_CURRENT_SOURCE_DIR}/proyecto_vamana)
  target_link_libraries(${target_} PRIVATE numkong::header forkunion::header stringzilla::header smashtable::header Threads::Threads)
  if(MSVC)
    target_compile_options(${target_} PRIVATE /O2 /permissive- /Zc:preprocessor /Zc:__cplusplus /utf-8 /bigobj /wd4068 /wd4996)
    target_compile_definitions(${target_} PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS)
  else()
    target_compile_options(${target_} PRIVATE -O2)
  endif()
endfunction()

configure_bridge(bridge_original OFF OFF)
configure_bridge(bridge_parcheado ON OFF)
configure_bridge(bridge_original_f16 OFF ON)
configure_bridge(bridge_parcheado_f16 ON ON)

add_executable(vamana_cli
  ${CMAKE_CURRENT_SOURCE_DIR}/proyecto_vamana/main.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/proyecto_vamana/sift.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/proyecto_vamana/vamana.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/proyecto_vamana/vamana_tests.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/proyecto_vamana/xn_refine.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/proyecto_vamana/xn_tests.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/proyecto_vamana/abs_search.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/proyecto_vamana/abs_tests.cpp)
set_target_properties(vamana_cli PROPERTIES OUTPUT_NAME Vamana)
target_include_directories(vamana_cli PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/proyecto_vamana)
target_link_libraries(vamana_cli PRIVATE Threads::Threads)
if(MSVC)
  target_compile_options(vamana_cli PRIVATE /O2 /utf-8 /wd4996)
  target_compile_definitions(vamana_cli PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS)
else()
  target_compile_options(vamana_cli PRIVATE -O2)
endif()