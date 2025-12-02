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

  printf("Flush Gemmini TLB of stale virtual address\n");
  gemmini_flush(0);

  printf("Initialize our input and output matrices in main memory\n");
  elem_t In[DIM][DIM];
  elem_t Out[DIM][DIM];

  elem_t X[DIM][DIM]; 
  uint32_t x = 0;
  for (size_t i = 0; i < DIM; i++){
    for (size_t j = 0; j < DIM; j++){
      if (j == 0 && i < 2){
        X[i][j] = 1;
      } else {
        X[i][j] = 0;
      }
      if (j == 0){
        In[i][j] = x;
        x++;
      }
      else{
        In[i][j] = 0;
      }
    }
  }

  printf("Calculate the scratchpad addresses of all our matrices\n");
  printf("  Note: The scratchpad is \"row-addressed\", where each address contains one matrix row\n");
  size_t In_sp_addr = 0;
  size_t Zeros_sp_addr = DIM;
  size_t X_sp_addr = 2*DIM;
  size_t Out_sp_addr = 3*DIM;

  printf("Move \"In\" matrix from main memory into Gemmini's scratchpad\n");
  gemmini_config_ld(DIM * sizeof(elem_t));
  gemmini_config_st(DIM * sizeof(elem_t));
  gemmini_mvin(In, In_sp_addr);

  printf("Move \"X\" matrix from main memory into Gemmini's scratchpad\n");
  gemmini_mvin(X, X_sp_addr);


  printf("Convolve \"In\" matrix with \"X\" matrix\n");
  counter_reset();
  counter_configure(0, IM2COL_MEM_CYCLES);
  counter_configure(1, IM2COL_ACTIVE_CYCLES);
  counter_configure(2, IM2COL_TRANSPOSER_WAIT_CYCLE);

  gemmini_fence();

  // Perform 1D convolution using gemmini_loop_conv_ws
  // Input: DIM elements in first column, Kernel: 2 elements [1,1]
  // Output size: DIM - 2 + 1 = DIM - 1
  gemmini_loop_conv_ws(
    1,              // batch_size
    DIM,            // in_row_dim
    1,              // in_col_dim
    1,              // in_channels
    1,              // out_channels
    DIM-1,          // out_row_dim (valid conv output)
    1,              // out_col_dim
    DIM-1,          // pool_out_row_dim (no pooling)
    1,              // pool_out_col_dim
    1,              // stride
    0,              // padding
    2,              // kernel_dim (2-tap filter)
    1,              // kernel_dilation
    1,              // pool_size
    1,              // pool_stride
    0,              // pool_padding
    1,              // batches (tiling parameter)
    DIM-1,          // porows (output rows per tile)
    1,              // pocols (output cols per tile)
    1,              // pochs (output channels per tile)
    2,              // krows (kernel rows per tile)
    1,              // kcols (kernel cols per tile)
    1,              // kchs (kernel channels per tile)
    0,              // lpad
    0,              // rpad
    0,              // upad
    0,              // dpad
    0,              // plpad
    0,              // prpad
    0,              // pupad
    0,              // pdpad
    DIM-1,          // orows (output rows)
    1,              // ocols (output cols)
    X_sp_addr,      // weights (scratchpad address)
    Out_sp_addr,    // output (scratchpad address)
    0,              // bias (NULL/0 for no bias)
    In_sp_addr,     // input (scratchpad address)
    true,           // no_bias
    true,           // no_pool
    0,              // downsample
    false,          // wrot180 (weight rotation)
    false,          // input_dilated
    0,              // activation (0 = none)
    false,          // trans_output_1203
    false,          // trans_weight_1203
    false,          // trans_weight_0132
    false,          // trans_input_3120
    0,              // max_pixels_per_row
    1,              // in_stride
    1,              // weight_stride
    1,              // out_stride
    false,          // dw (depthwise)
    0,              // a_spad_id
    0               // b_spad_id
  );

  printf("Move \"Out\" matrix from Gemmini's scratchpad into main memory\n");
  gemmini_config_st(DIM * sizeof(elem_t));
  gemmini_mvout(Out, Out_sp_addr);

  printf("Fence till Gemmini completes all memory operations\n");
  gemmini_fence();

  counter_snapshot_take();

  uint64_t mem_cycles = counter_read(0);
  uint64_t active_cycles = counter_read(1);
  uint64_t transposer_cycles = counter_read(2);
  printf("Mem Cycles: %llu\n", mem_cycles);
  printf("Active Cycles: %llu\n", active_cycles);
  printf("Transposer Cycles: %llu\n", transposer_cycles);

  printf("\"Out\" matrix:\n");
  printMatrix(Out);
  printf("\n");
  exit(0);
}


// gemmini_extended3_config_ex_with_ssm_mode(WEIGHT_STATIONARY, 0, 0, 0, 1, 0, false, false, false, false);