# Im2Col Unit Test

## Overview

This directory contains a basic unit test for the Im2Col (Image-to-Column) module in Gemmini.
The Im2Col module transforms image data into a column format suitable for matrix multiplication
in convolutional neural networks.

## Test File

- `Im2ColUnitTest.scala` - Basic testbench for the Im2Col module

## What the Test Does

The test performs the following:

1. **Configuration**: Creates a Gemmini config with Im2Col enabled
2. **Initialization**: Sets up a simple 4x4 input with 3x3 kernel, stride=1
3. **Request**: Sends an im2col transformation request
4. **SRAM Simulation**: Simulates scratchpad memory reads with dummy data
5. **Verification**: Monitors outputs and verifies valid responses are generated

## How to Run the Test

### Option 1: Using SBT (Recommended)

From the gemmini root directory:

```bash
cd /home/avarkey/eecs570/chipyard/generators/gemmini
sbt "testOnly gemmini.Im2ColUnitTest"
```

### Option 2: Run all tests

```bash
cd /home/avarkey/eecs570/chipyard/generators/gemmini
sbt test
```

### Option 3: Run in SBT interactive mode

```bash
cd /home/avarkey/eecs570/chipyard/generators/gemmini
sbt
```

Then in the SBT shell:
```
testOnly gemmini.Im2ColUnitTest
```

## Output

The test will:
- Generate a VCD waveform file in `test_run_dir/im2col/im2col_test.vcd`
- Print debug output showing:
  - Test configuration parameters
  - SRAM read requests and addresses
  - Valid output responses
  - Im2col operation status

## Viewing Waveforms

To view the generated waveforms:

```bash
gtkwave test_run_dir/im2col/im2col_test.vcd &
```

Or use any VCD-compatible waveform viewer.

## Test Parameters

The current test uses:
- Input dimensions: 4x4
- Kernel dimensions: 3x3
- Stride: 1
- Output columns: 2
- Channels: 1
- Block size: 16 (meshRows × tileRows)

## Customizing the Test

To modify test parameters, edit the `Im2ColTester` class in `Im2ColUnitTest.scala`:

```scala
val ocol = 2      // output columns
val krow = 3      // kernel rows
val kdim2 = 3     // kernel dimension
val icol = 4      // input columns
val irow = 4      // input rows
val stride = 1    // stride value
```

## Troubleshooting

1. **Missing dependencies**: If SBT can't find dependencies, run:
   ```bash
   sbt update
   ```

2. **Chisel compilation errors**: Ensure you're using compatible versions:
   - Scala 2.13.10
   - Chisel 3.6.0

3. **Test timeout**: If the test times out, increase the timeout value in `Im2ColTester`:
   ```scala
   val timeout = 1000  // Increase this value
   ```

4. **No valid outputs**: Check that `hasIm2Col = true` in the test configuration

## Expected Behavior

A successful test will:
- Show SRAM read requests being generated
- Display valid im2col responses
- Complete within 200 cycles
- Print "SUCCESS: Im2Col module produced valid outputs"
- Return `true` from the test

## File Structure

```
src/test/scala/gemmini/
├── Im2ColUnitTest.scala       # The Im2Col test
├── TransposerUnitTest.scala   # Example: Transposer test
├── DMACommandTrackerTest.scala # Example: DMA tracker test
└── TestUtils.scala            # Shared test utilities
```
