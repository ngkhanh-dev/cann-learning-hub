// 2.4 Comprehensive Programming Practice Reference Answer - Task 1: Expected Output of Add Graph (pure C++, no NPU required)
// Compile and run: g++ -std=c++17 02.04_practice_answer.cpp -o add_baseline && ./add_baseline
// For Task 2 (the four steps of offline compilation), see 02.04_practice_answer_task2.cpp in the same directory.
#include <iostream>
#include <vector>

int main() {
  const std::vector<std::vector<float>> x{{1, 2, 3}, {4, 5, 6}};
  const std::vector<std::vector<float>> y{{10, 20, 30}, {40, 50, 60}};

  std::vector<std::vector<float>> expected(x.size(), std::vector<float>(x[0].size()));
  for (size_t i = 0; i < x.size(); ++i) {
    for (size_t j = 0; j < x[i].size(); ++j) {
      expected[i][j] = x[i][j] + y[i][j];  // Add graph semantics: element-wise addition
    }
  }

  const std::vector<std::vector<float>> golden{{11, 22, 33}, {44, 55, 66}};
  std::cout << "Expected output (reference baseline):\n";
  for (const auto& row : expected) {
    for (float v : row) {
      std::cout << v << " ";
    }
    std::cout << "\n";
  }
  const bool ok = (expected == golden);
  std::cout << (ok ? "[OK] Expected output computed (reference baseline for verifying NPU inference accuracy)"
                   : "[FAIL] Result mismatch")
            << std::endl;
  return ok ? 0 : 1;
}
