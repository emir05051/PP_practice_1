# CMake generated Testfile for 
# Source directory: /workspaces/practice_1/tests/compilation
# Build directory: /workspaces/practice_1/build-tests/tests/compilation
# 
# This file includes the relevant testing commands required for 
# testing this directory and lists subdirectories to be tested as well.
add_test(test_compilation "/usr/local/bin/cmake" "-DBUILD_DIR=/workspaces/practice_1/build-tests" "-DTARGET=test_compilation" "-DCONFIG=" "-P" "/workspaces/practice_1/tests/cmake/BuildAndRun.cmake")
set_tests_properties(test_compilation PROPERTIES  LABELS "interface" RESOURCE_LOCK "dnn_build" _BACKTRACE_TRIPLES "/workspaces/practice_1/tests/compilation/CMakeLists.txt;38;add_test;/workspaces/practice_1/tests/compilation/CMakeLists.txt;0;")
