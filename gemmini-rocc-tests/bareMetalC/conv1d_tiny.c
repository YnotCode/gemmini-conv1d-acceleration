// See LICENSE for license details.

  #include <stdint.h>
  #include <stddef.h>
  #include <assert.h>
  #include <stdlib.h>
  #include <stdio.h>
  #ifndef BAREMETAL
  #include <sys/mman.h>
  #endif
  #include "include/gemmini_testutils.h"

  int main() {
  #ifndef BAREMETAL
      if (mlockall(MCL_CURRENT | MCL_FUTURE) != 0) {
        perror("mlockall failed");
        exit(1);
      }
  #endif

    printf("========================================\n");
    printf("1D Convolution Test with Toeplitz Mode\n");
    printf("========================================\n\n");

    gemmini_flush(0);

    // Test parameters
    int kernel_size = 3;  // 3-tap filter
    int num_outputs = DIM - kernel_size + 1;  // Valid convolution output size

    printf("Test Setup:\n");
    printf("  Kernel size: %d\n", kernel_size);
    printf("  Input size: %d\n", DIM);
    printf("  Output size: %d\n\n", num_outputs);

    // Initialize matrices
    elem_t Input[DIM][DIM] = {0};
    elem_t Kernel[DIM][DIM] = {0};
    elem_t Output[DIM][DIM] = {0};
    elem_t Expected[DIM][DIM] = {0};
    elem_t Zeros[DIM][DIM] = {0};

    // Input: Simple sequence [1, 2, 3, 4, 5, ...] in first row
    printf("Input signal: [");
    for (size_t j = 0; j < DIM; j++) {
      Input[j][0] = j + 1;
      if (j < 10 || j >= DIM - 3) {
        printf("%d", Input[j][0]);
        if (j < DIM - 1) printf(", ");
      } else if (j == 10) {
        printf("..., ");
      }
    }
    printf("]\n");

    // Kernel: [1, 1, 1] - simple moving average filter
    printf("Kernel: [");
    for (size_t i = 0; i < kernel_size; i++) {
      Kernel[i][0] = 1;
      printf("%d", Kernel[i][0]);
      if (i < kernel_size - 1) printf(", ");
    }
    printf("]\n\n");

    // Calculate expected output manually
    // For each output position i: output[i] = sum(input[i+k] * kernel[k]) for k=0..kernel_size-1
    printf("Expected output (manual calculation):\n");
    for (size_t i = 0; i < num_outputs; i++) {
      elem_t sum = 0;
      for (size_t k = 0; k < kernel_size; k++) {
        sum += Input[i + k][0] * Kernel[k][0];
      }
      Expected[i][0] = sum;
      if (i < 5) {
        printf("  Expected[%zu] = ", i);
        for (size_t k = 0; k < kernel_size; k++) {
          printf("%d", Input[i + k][0]);
          if (k < kernel_size - 1) printf(" + ");
        }
        printf(" = %d\n", sum);
      }
    }
    printf("  ...\n\n");

    // Setup scratchpad addresses
    size_t Input_sp_addr = 0;
    size_t Kernel_sp_addr = DIM;
    size_t Zeros_sp_addr = 2*DIM;
    size_t Output_sp_addr = 3*DIM;

    // Move data to scratchpad
    printf("Moving data to Gemmini scratchpad...\n");
    gemmini_config_ld(DIM * sizeof(elem_t));
    gemmini_config_st(DIM * sizeof(elem_t));
    gemmini_extended_mvin(Input, Input_sp_addr, 1, 16);
    gemmini_extended_mvin(Kernel, Kernel_sp_addr, 1, 3);
    gemmini_mvin(Zeros, Zeros_sp_addr);

    // Configure for Toeplitz mode
    printf("Configuring Gemmini with Toeplitz mode (ssm_mode=1)...\n");
    counter_reset();
    counter_configure(0, EXE_ACTIVE_CYCLE);
    counter_configure(1, EXE_FLUSH_CYCLE);
    counter_configure(2, EXE_CONTROL_Q_BLOCK_CYCLE);
    counter_configure(3, EXE_PRELOAD_HAZ_CYCLE);
    counter_configure(4, IM2COL_MEM_CYCLES);
    counter_configure(5, IM2COL_ACTIVE_CYCLES);
    counter_configure(6, IM2COL_TRANSPOSER_WAIT_CYCLE);
    counter_configure(45, 45);
    counter_configure(46, 46);
    counter_configure(47, 47);

    // Parameters: (dataflow, act, iact, krow, kcol, upad, dpad, rpad, lpad, no_bias, ssm_mode)
    // ssm_mode=1 enables Toeplitz, krow=kernel_size
    gemmini_extended3_config_ex_with_ssm_mode(WEIGHT_STATIONARY, 0, 0,
                                              kernel_size, 1, 1,
                                              0, 0, false, false);
    gemmini_fence();
    counter_snapshot_take();

    // Perform 1D convolution
    printf("Performing 1D convolution...\n");
    gemmini_preload(Kernel_sp_addr, Output_sp_addr);
    gemmini_compute_preloaded(Input_sp_addr, Zeros_sp_addr);

    // Read output back
    printf("Reading output from scratchpad...\n");
    gemmini_config_st(DIM * sizeof(elem_t));
    gemmini_mvout(Output, Output_sp_addr);
    gemmini_fence();

    // Performance counters
    uint64_t tz_mem_cycles = counter_read(45);
    uint64_t tz_active_cycles = counter_read(46);
    uint64_t tz_transposer_cycles = counter_read(47);

    printf("\n========================================\n");
    printf("Performance Counters:\n");
    printf("========================================\n");
    printf("SSM Mode Active Cycles:      %llu\n", counter_read(0)); 
    printf("a_valid:      %llu\n", counter_read(1));
    printf("toeplitz_wire:      %llu\n", counter_read(2)); 
    printf("toeplitz request sent:      %llu\n", counter_read(3));
    printf("Toeplitz Memory Cycles:      %llu\n", tz_mem_cycles);
    printf("Toeplitz Active Cycles:      %llu\n", tz_active_cycles);
    printf("Toeplitz Transposer Wait:    %llu\n", tz_transposer_cycles);

    // Verify results
    printf("\n========================================\n");
    printf("Verification:\n");
    printf("========================================\n");

    bool passed = true;
    int errors = 0;

    printf("First 10 outputs:\n");
    printf("  Index | Expected | Actual | Status\n");
    printf("  ------|----------|--------|--------\n");

    for (size_t i = 0; i < (num_outputs < 10 ? num_outputs : 10); i++) {
      char status = (Output[i][0] == Expected[i][0]) ? 'P' : 'F';
      printf("  %8d | %8d | %6d | %c\n", i, Expected[i][0], Output[i][0], status);
      if (Output[i][0] != Expected[i][0]) {
        passed = false;
        errors++;
      }
    }

    // Check all outputs
    for (size_t i = 10; i < num_outputs; i++) {
      if (Output[i][0] != Expected[i][0]) {
        if (errors < 20) {  // Only print first 20 errors
          printf("  %8d | %8d | %6d | F\n", i, Expected[i][0], Output[i][0]);
        }
        passed = false;
        errors++;
      }
    }

    if (errors > 10) {
      printf("  ... and %d more errors\n", errors - 10);
    }

    printf("\n========================================\n");
    if (passed) {
      printf("TEST PASSED!\n");
      printf("1D Convolution with Toeplitz mode is working correctly!\n");
      printf("========================================\n");
      exit(0);
    } else {
      printf("TEST FAILED!\n");
      printf("Found %d mismatches between expected and actual output\n", errors);
      printf("========================================\n");

      // Print full matrices for debugging
      printf("\nFull Input Matrix (first row):\n");
      for (size_t j = 0; j < DIM; j++) {
        printf("%4d ", Input[j][0]);
        if ((j + 1) % 16 == 0) printf("\n");
      }

      printf("\nFull Output Matrix (first column):\n");
      for (size_t i = 0; i < DIM; i++) {
        printf("%4d ", Output[i][0]);
        if ((i + 1) % 16 == 0) printf("\n");
      }
      printf("\n");

      exit(1);
    }
  }
