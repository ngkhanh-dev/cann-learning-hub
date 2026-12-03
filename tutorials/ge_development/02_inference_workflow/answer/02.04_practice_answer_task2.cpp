// 2.4 Comprehensive Programming Practice Reference Answer - Task 2: Four Steps of Offline Compilation
// Initialize -> BuildModel -> SaveModel -> Finalize, producing add_sample.om.
// This is a complete, ready-to-use source file (based on build_add_model.cpp from the 02.02 Hands-on Practice,
// with added artifact verification). It depends on CANN headers and GE libraries and must be compiled in an
// Ascend environment: place this file into the Sources/02.02/ project generated in 02.02 to replace
// build_add_model.cpp, then build and run with CMake; do not compile in a device-free environment without CANN.
#include "common.h"
#include "ge/ge_ir_build.h"
#include <fstream>
#include <iostream>
#include <map>
#include <string>

namespace {
bool IsNonEmptyFile(const std::string &path) {
  std::ifstream file(path, std::ios::binary | std::ios::ate);
  return file.is_open() && file.tellg() > 0;
}
std::map<ge::AscendString, ge::AscendString> GlobalOptionsWithSoc(const std::string &soc_version) {
  std::map<ge::AscendString, ge::AscendString> opts;
  if (!soc_version.empty()) {  // Specify the target chip via ge.socVersion for device-free compilation
    opts.emplace(ge::AscendString("ge.socVersion"), ge::AscendString(soc_version.c_str()));
  }
  return opts;
}
}  // namespace

int main(int argc, char **argv) {
  std::string soc_version;
  if (argc >= 3 && std::string(argv[1]) == "--soc-version") {
    soc_version = argv[2];
  }

  auto global_options = GlobalOptionsWithSoc(soc_version);
  if (ge::aclgrphBuildInitialize(global_options) != ge::GRAPH_SUCCESS) {  // Step 1: Initialize compilation environment
    std::cerr << "[Error] aclgrphBuildInitialize failed\n";
    return -1;
  }
  std::cout << "[Info] System initialized successfully\n";

  auto graph = MakeOfflineAddGraph();  // Construct the Add graph via ES
  ge::ModelBufferData model;
  std::map<ge::AscendString, ge::AscendString> build_options;
  build_options.emplace(ge::AscendString("input_format"), ge::AscendString("ND"));  // Input format for the Add graph is ND
  if (ge::aclgrphBuildModel(*graph, build_options, model) != ge::GRAPH_SUCCESS) {    // Step 2: Compile into an in-memory model
    std::cerr << "[Error] aclgrphBuildModel failed\n";
    ge::aclgrphBuildFinalize();
    return -1;
  }
  if (model.length == 0) {
    std::cerr << "[Error] Built model output is empty\n";
    ge::aclgrphBuildFinalize();
    return -1;
  }
  std::cout << "[Info] Model built successfully, model size: " << model.length << " bytes\n";

  if (ge::aclgrphSaveModel("add_sample", model) != ge::GRAPH_SUCCESS) {  // Step 3: Serialize and save as add_sample.om
    std::cerr << "[Error] aclgrphSaveModel failed\n";
    ge::aclgrphBuildFinalize();
    return -1;
  }
  if (!IsNonEmptyFile("add_sample.om")) {
    std::cerr << "[Error] add_sample.om was not written to disk or is empty\n";
    ge::aclgrphBuildFinalize();
    return -1;
  }
  std::cout << "[Info] Model saved successfully; add_sample.om has been generated in the current directory.\n";

  ge::aclgrphBuildFinalize();  // Step 4: Release compilation resources
  std::cout << "[Info] System finalized successfully\n";
  return 0;
}
