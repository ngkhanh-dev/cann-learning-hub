rm -rf build
mkdir -p build && cd build
cmake -DCMAKE_ASC_ARCHITECTURES=dav-2201 .. && make -j

# Generate test input data
python3 ../scripts/gen_data.py
# Run the compiled executable to execute the sample
./demo
# Verify the output results to confirm algorithm correctness
python3 ../scripts/verify_result.py output/output.bin output/golden.bin 