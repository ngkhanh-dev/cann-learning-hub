// 1.4 Comprehensive Programming Practice Reference Answer: Simplified AscendIR Computation Graph Model (pure C++, no NPU required)
// Compile & run: g++ -std=c++17 01.04_practice_answer.cpp -o ascendir_mini && ./ascendir_mini
#include <cstdint>
#include <iostream>
#include <map>
#include <queue>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

// Corresponds to AscendIR Tensor: described by shape + dtype. A shape containing -1 indicates a dynamic dimension.
struct Tensor {
  std::string name;
  std::vector<int64_t> shape;
  std::string dtype = "float32";

  bool IsDynamic() const {
    for (int64_t d : shape) {
      if (d == -1) {
        return true;  // Any dimension equal to -1 indicates a dynamic shape
      }
    }
    return false;
  }
};

// Corresponds to AscendIR Node: op_type + data-edge inputs (upstream output tensor names).
struct Node {
  std::string name;
  std::string op_type;
  std::vector<std::string> inputs;  // Upstream output tensor names this node depends on
  bool has_output = false;
  Tensor output;                    // Output tensor produced by this node (NetOutput has no output)
};

class Graph {
 public:
  explicit Graph(std::string name) : name_(std::move(name)) {}

  Graph& Add(const Node& node) {
    nodes_.push_back(node);
    if (node.has_output) {
      by_output_[node.output.name] = nodes_.size() - 1;
    }
    return *this;
  }

  // Perform topological sort based on data-edge dependencies (Kahn's algorithm); throws if a cycle exists.
  std::vector<Node> TopologicalOrder() const {
    std::map<std::string, int> indeg;
    std::map<std::string, std::vector<std::string>> adj;
    for (const auto& n : nodes_) {
      indeg[n.name] = 0;
    }
    for (const auto& n : nodes_) {
      for (const auto& t : n.inputs) {
        auto it = by_output_.find(t);
        if (it != by_output_.end()) {  // Edge: upstream node producing t -> current node
          adj[nodes_[it->second].name].push_back(n.name);
          indeg[n.name] += 1;
        }
      }
    }
    std::map<std::string, const Node*> name2node;
    for (const auto& n : nodes_) {
      name2node[n.name] = &n;
    }
    std::queue<std::string> q;
    for (const auto& n : nodes_) {
      if (indeg[n.name] == 0) {
        q.push(n.name);
      }
    }
    std::vector<Node> order;
    while (!q.empty()) {
      const std::string cur = q.front();
      q.pop();
      order.push_back(*name2node[cur]);
      for (const auto& nxt : adj[cur]) {
        if (--indeg[nxt] == 0) {
          q.push(nxt);
        }
      }
    }
    if (order.size() != nodes_.size()) {
      throw std::runtime_error("Cycle detected in graph; topological sort failed");
    }
    return order;
  }

  bool IsDynamicGraph() const {
    for (const auto& n : nodes_) {
      if (n.has_output && n.output.IsDynamic()) {
        return true;
      }
    }
    return false;
  }

  std::vector<Node>& nodes() { return nodes_; }
  const std::string& name() const { return name_; }

 private:
  std::string name_;
  std::vector<Node> nodes_;
  std::map<std::string, size_t> by_output_;
};

// Construct a minimal graph: Data x, Data y -> Add z -> NetOutput.
// NetOutput is intentionally inserted before Add to verify that topological sort follows data edges rather than insertion order.
Graph BuildAddGraph() {
  Node x{"x", "Data", {}, true, Tensor{"x", {1, 3, 224, 224}}};
  Node y{"y", "Data", {}, true, Tensor{"y", {1, 3, 224, 224}}};
  Node z{"add", "Add", {"x", "y"}, true, Tensor{"z", {1, 3, 224, 224}}};
  Node out{"net_output", "NetOutput", {"z"}, false, Tensor{}};
  Graph g("add_graph");
  g.Add(x).Add(y).Add(out).Add(z);
  return g;
}

bool HasExpectedStructure(const std::vector<Node>& nodes) {
  if (nodes.size() != 4) {
    return false;
  }
  std::map<std::string, const Node*> by_name;
  for (const auto& node : nodes) {
    by_name[node.name] = &node;
  }
  if (by_name.size() != 4 || by_name.count("x") == 0 || by_name.count("y") == 0 ||
      by_name.count("add") == 0 || by_name.count("net_output") == 0) {
    return false;
  }
  const Node& x = *by_name["x"];
  const Node& y = *by_name["y"];
  const Node& add = *by_name["add"];
  const Node& out = *by_name["net_output"];
  return x.op_type == "Data" && x.inputs.empty() && x.has_output && x.output.name == "x" &&
         y.op_type == "Data" && y.inputs.empty() && y.has_output && y.output.name == "y" &&
         add.op_type == "Add" && add.inputs == std::vector<std::string>{"x", "y"} &&
         add.has_output && add.output.name == "z" && out.op_type == "NetOutput" &&
         out.inputs == std::vector<std::string>{"z"} && !out.has_output;
}

int main() {
  Graph g = BuildAddGraph();
  const bool structure_ok = HasExpectedStructure(g.nodes());
  const std::vector<std::string> expected_order{"x", "y", "add", "net_output"};
  const auto topo_order = g.TopologicalOrder();
  bool topology_ok = topo_order.size() == expected_order.size();
  for (size_t index = 0; topology_ok && index < expected_order.size(); ++index) {
    topology_ok = topo_order[index].name == expected_order[index];
  }
  std::cout << "Graph: " << g.name() << ", Node count: " << g.nodes().size() << "\n";
  std::cout << "Topological order:\n";
  int i = 1;
  for (const auto& n : topo_order) {
    std::cout << "  " << i++ << ". " << n.name << " (" << n.op_type << ")\n";
  }
  std::cout << "Is dynamic-shape graph: " << std::boolalpha << g.IsDynamicGraph() << "\n";

  // Change the batch dimension of x to dynamic (-1); should be detected as a dynamic graph. Look up by name to avoid relying on insertion order.
  const bool static_shape_ok = !g.IsDynamicGraph();
  bool dynamic_shape_ok = false;
  for (auto& node : g.nodes()) {
    if (node.name == "x" && node.has_output) {
      node.output.shape[0] = -1;
      dynamic_shape_ok = node.output.IsDynamic() && g.IsDynamicGraph();
      break;
    }
  }

  Graph cyclic("cyclic_graph");
  cyclic.Add(Node{"a", "Test", {"b"}, true, Tensor{"a", {1}}})
        .Add(Node{"b", "Test", {"a"}, true, Tensor{"b", {1}}});
  bool cycle_detection_ok = false;
  try {
    (void)cyclic.TopologicalOrder();
  } catch (const std::runtime_error&) {
    cycle_detection_ok = true;
  }

  const bool ok = structure_ok && topology_ok && cycle_detection_ok &&
                  static_shape_ok && dynamic_shape_ok;
  std::cout << (ok ? "\n[OK] Comprehensive practice passed: graph structure, topological sort, cycle detection, and shape checks are correct."
                   : "\n[FAIL] Please check the implementation of graph structure, topological sort, cycle detection, and shape checks.")
            << std::endl;
  return ok ? 0 : 1;
}
