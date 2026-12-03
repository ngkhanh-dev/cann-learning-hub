# Task 2 Reference Answer: llm-datadist API Call Flow Simulation and Validation

from enum import Enum, auto


class LLMRole(Enum):
    PROMPT = auto()
    DECODER = auto()


class MockLLMDataDist:
    """Mock llm-datadist"""
    def __init__(self):
        self.initialized = False
        self.linked = False
        self.finalized = False

    def init(self, options=""):
        self.initialized = True
        print("  [Mock] init() called")

    def link_clusters(self, clusters, timeout=5000):
        self.linked = True
        print(f"  [Mock] link_clusters({clusters}) called")

    def unlink_clusters(self, clusters, timeout=5000, force=True):
        self.linked = False
        print(f"  [Mock] unlink_clusters({clusters}) called")

    def finalize(self):
        self.finalized = True
        print("  [Mock] finalize() called")


class MockCacheManager:
    """Mock CacheManager"""
    def __init__(self):
        self.registered = {}
        self.allocated = {}

    def register_blocks_cache(self, cache_key, mem_ptr, size):
        self.registered[cache_key] = (mem_ptr, size)
        print(f"  [Mock] register_blocks_cache({cache_key}) called")

    def allocate_cache(self, cache_desc):
        cache_id = f"cache_{len(self.allocated)}"
        self.allocated[cache_id] = cache_desc
        print(f"  [Mock] allocate_cache() -> {cache_id}")
        return cache_id

    def unregister_cache(self, cache_key):
        if cache_key in self.registered:
            del self.registered[cache_key]
            print(f"  [Mock] unregister_cache({cache_key}) called")

    def deallocate_cache(self, cache_id):
        if cache_id in self.allocated:
            del self.allocated[cache_id]
            print(f"  [Mock] deallocate_cache({cache_id}) called")


class FlowValidator:
    """Validate whether the API call flow is correct"""
    def __init__(self):
        self.call_sequence = []

    def record(self, step_name):
        self.call_sequence.append(step_name)

    def validate_prefill_push_flow(self):
        """Validate the Prefill-side Push flow

        Correct order: init → link → register → push → unlink → unregister → finalize
        """
        expected = ["init", "link", "register", "push", "unlink", "unregister", "finalize"]
        errors = []
        for i, expected_step in enumerate(expected):
            actual = self.call_sequence[i] if i < len(self.call_sequence) else "missing"
            if actual != expected_step:
                errors.append(f"  Step {i+1}: expected '{expected_step}', got '{actual}'")
        return errors


def simulate_prefill_push_flow():
    """Simulate the complete Prefill-side Push KV Cache workflow"""
    validator = FlowValidator()
    datadist = MockLLMDataDist()
    cache_manager = MockCacheManager()
    decode_cluster = 1

    print("\n=== Prefill-Side Push Flow Simulation ===")

    # TODO-1: Initialize LLMDataDist (role: PROMPT)
    datadist.init()
    validator.record("init")

    # TODO-2: Establish cluster link
    datadist.link_clusters([decode_cluster])
    validator.record("link")

    # TODO-3: Register KV Cache memory
    cache_manager.register_blocks_cache("kv_cache_key", 0, 1073741824)
    cache_id = cache_manager.allocate_cache({"num_layers": 2})
    validator.record("register")

    # Simulate Push transfer
    validator.record("push")
    print("  [Mock] push_blocks() called — KV Cache pushed to Decode node")

    # TODO-4: Release resources (correct order: unlink → unregister → deallocate → finalize)
    datadist.unlink_clusters([decode_cluster])
    validator.record("unlink")

    cache_manager.unregister_cache("kv_cache_key")
    validator.record("unregister")

    cache_manager.deallocate_cache(cache_id)

    datadist.finalize()
    validator.record("finalize")

    # Validate flow
    errors = validator.validate_prefill_push_flow()
    if errors:
        print("\n❌ Flow validation failed:")
        for e in errors:
            print(e)
    else:
        print("\n✅ Flow validation passed! API call order is correct.")


if __name__ == "__main__":
    simulate_prefill_push_flow()
