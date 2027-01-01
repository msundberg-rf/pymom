cmake_minimum_required(VERSION 3.24)
project(pymom_native LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(Python 3.12 REQUIRED COMPONENTS Interpreter Development.Module)
find_package(pybind11 CONFIG REQUIRED)
find_package(Threads REQUIRED)

# The hash of src/ (names and contents), written into the module: a test compares it with the folder,
# so that a second work copy does not test the module of another one (WP-10a Sec. 4.2 item 5).
file(GLOB sources CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/*.cpp"
                                    "${CMAKE_CURRENT_SOURCE_DIR}/src/*.hpp")
list(SORT sources)
set(listing "")
foreach(source IN LISTS sources)
    file(SHA256 "${source}" digest)
    get_filename_component(name "${source}" NAME)
    string(APPEND listing "${name}:${digest}\n")
endforeach()
string(SHA256 source_hash "${listing}")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${sources})

file(GLOB units CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/*.cpp")
# NO_EXTRAS: no link-time optimisation, so that close_gap2 stays one compiled function (far.hpp).
pybind11_add_module(pymom_native MODULE NO_EXTRAS ${units})
target_compile_definitions(pymom_native PRIVATE PYMOM_SOURCE_HASH="${source_hash}")
# No option that reorders sums or assumes finite numbers (no -ffast-math): the check for nan needs
# them absent.
target_compile_options(pymom_native PRIVATE -O3 -march=x86-64-v3 -ffp-contract=fast
                                            -fno-math-errno -fno-trapping-math -Wall -Wextra)
# The integrals (memory-layout.md S4): every product and quotient of complex numbers by its plain
# formula, no product joined with a sum, so that a node is the one of the Python driver.
set_source_files_properties(src/integral.cpp PROPERTIES COMPILE_OPTIONS
                            "-ffp-contract=off;-fcx-limited-range")
target_link_libraries(pymom_native PRIVATE Threads::Threads)

# make native-sanitize only: the products of the compressed solve as plain loops, because
# ThreadSanitizer does not see what BLAS writes (WP-10b Sec. 4.2).
option(PYMOM_PLAIN_PRODUCTS "products without BLAS" OFF)
if(PYMOM_PLAIN_PRODUCTS)
    target_compile_definitions(pymom_native PRIVATE PYMOM_PLAIN_PRODUCTS)
endif()

# make native-sanitize: -DPYMOM_SANITIZE=address,undefined or thread
set(PYMOM_SANITIZE "" CACHE STRING "argument of -fsanitize=")
if(PYMOM_SANITIZE)
    target_compile_options(pymom_native PRIVATE -fsanitize=${PYMOM_SANITIZE} -fno-omit-frame-pointer
                                                -fno-sanitize-recover=all -g)
    target_link_options(pymom_native PRIVATE -fsanitize=${PYMOM_SANITIZE})
endif()

install(TARGETS pymom_native DESTINATION .)
