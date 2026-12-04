# Stack-Based Expression Evaluation Lab: Reference Solutions

## Exercise 1. Complete BracketMatchLite

### Task
Check whether each closing bracket matches the opening bracket at the top of the stack.

### Approach
1. When a closing bracket arrives, check whether the stack is empty (mismatch 1).
2. Pop the opening bracket and check that the types match (mismatch 2).
3. At the end of the scan, check that the stack is empty (mismatch 3).

### Key Code
```bash
cat answer/bracket_match_answer.cpp
```

---

## Exercise 2. Implement SuffixEvalLite

### Task
Handle operators during postfix evaluation by popping two operands, evaluating the operation, and pushing the result.

### Approach
1. If token >= 0, push the operand onto the stack.
2. If token < 0, pop b, then a, compute a op b, and push the result.
3. The remaining element at the bottom of the stack is the answer.

### Key Code
```bash
cat answer/suffix_eval_answer.cpp
```

---

## Exercise 3. Verify InfixToPostfixLite

### Task
Run the benchmark and check the infix-to-postfix conversion result.

### Validation
```bash
cat answer/expected_output.txt
```

---

## Chapter Test Solutions

See [`chapter_test_answer.md`](./chapter_test_answer.md) for the multiple-choice and fill-in-the-blank answers.

---

## Implementation Notes

### Stack Storage

In an Ascend C kernel, declare the stack array as a kernel class member:

```cpp
class KernelBracketMatchLite {
private:
    char ubStack[MAX_STACK_SIZE];  // The compiler allocates this array in Local Memory.
    uint32_t top = 0;
};
```

> **Note**: In CANN 9.0 and later, use `__ubuf__` for pointer casts only.

### Passing Tiling Parameters

Derive the length handled by each core from the input shape in TilingFunc:

```cpp
uint32_t blockLength = totalLen / blockDim;
tiling->exprLength = blockLength;
```

### Generating Projects for Multiple Operators

If the JSON defines several operators, use `-op` to generate them individually:

```bash
msopgen gen -i ops.json -c ai_core-ascend910_93 -op BracketMatchLite -m 0
msopgen gen -i ops.json -c ai_core-ascend910_93 -op SuffixEvalLite -m 1
msopgen gen -i ops.json -c ai_core-ascend910_93 -op InfixToPostfixLite -m 1
```
