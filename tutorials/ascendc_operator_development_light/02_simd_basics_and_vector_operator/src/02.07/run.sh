rm -rf build
mkdir -p build && cd build
cmake -DCMAKE_ASC_ARCHITECTURES=dav-2201 .. && make -j

# Generate test input data
python3 ../scripts/gen_data.py --shape 7 83 --case-num 0 --dtype float
python3 ../scripts/gen_data.py --shape 1024 1024 --case-num 1 --dtype float16
python3 ../scripts/gen_data.py --shape 999 999 --case-num 2 --dtype float

# Run the compiled executable to test the sample cases
./demo

# Verify whether the output results match the golden reference to confirm algorithm correctness
python3 ../scripts/verify_result.py output/output_case0.bin output/golden_case0.bin float
python3 ../scripts/verify_result.py output/output_case1.bin output/golden_case1.bin float16
python3 ../scripts/verify_result.py output/output_case2.bin output/golden_case2.bin float