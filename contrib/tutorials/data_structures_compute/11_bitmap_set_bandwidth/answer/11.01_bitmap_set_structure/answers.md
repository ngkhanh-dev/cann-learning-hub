# 11.01 Exercise Solutions

1. When `U=32`, the remainder is 0 and all 32 bits of the last word are valid. The mask must therefore be `0xFFFFFFFF`.
2. `U=33` requires 2 valid words. To align each row to 32 bytes, pad the physical stride to 8 `uint32` words.
3. Bitmaps suit bounded universes and repeated batched set operations. Hash sets typically use less memory for very sparse sets over large universes.
4. Set intersection can process each word independently. Flatten a batch of bitmaps into a contiguous physical word array to partition it across cores.
