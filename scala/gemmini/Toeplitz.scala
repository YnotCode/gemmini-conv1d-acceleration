package gemmini

import chisel3._
import chisel3.util._
import Util._

class ToeplitzReadReq[T <: Data, U <: Data, V <: Data](config: GemminiArrayConfig[T, U, V]) extends Bundle {
  val addr = new LocalAddr(config.sp_banks, config.sp_bank_entries, config.acc_banks, config.acc_bank_entries)

  // 1D convolution parameters
  val seq_len = UInt(16.W)        // Input sequence length
  val kernel_size = UInt(4.W)     // Convolution kernel size (typically 4 for Mamba)
  val num_rows = UInt(12.W)       // Number of output rows to generate
  val channel = UInt(9.W)         // Channel dimension
  val row_turn = UInt(11.W)       // Which block of rows we're processing
  val row_left = UInt(4.W)        // Remaining rows in final block

  val toeplitz_cmd = Bool()
  val causal = Bool()             // If true, zero-pad left side (causal conv)
  val weight_double_bank = Bool()
  val weight_triple_bank = Bool()
  val start_inputting = Bool()
}

class ToeplitzReadResp[T <: Data, U <: Data, V <: Data](config: GemminiArrayConfig[T, U, V]) extends Bundle {
  val a_toeplitz = Vec(config.meshColumns * config.tileColumns, config.inputType)
  val toeplitz_end = Bool()
  val toeplitz_turn = UInt(9.W)
  val row_turn = UInt(7.W)
  val toeplitz_delay = Bool()
}

class Toeplitz[T <: Data, U <: Data, V <: Data](config: GemminiArrayConfig[T, U, V]) extends Module {
  import config._

  val block_size = meshRows * tileRows
  val max_kernel_size = 16  // Maximum kernel size supported

  val io = IO(new Bundle {
    val req = Flipped(Decoupled(new ToeplitzReadReq(config)))
    val resp = Decoupled(new ToeplitzReadResp(config))
    val sram_reads = Vec(sp_banks, new ScratchpadReadIO(sp_bank_entries, sp_width))
    val counter = new CounterEventIO()
  })

  // Registered request
  val req = Reg(new ToeplitzReadReq(config))

  // State machine
  val idle :: filling :: streaming :: done :: Nil = Enum(4)
  val state = RegInit(idle)

  // Counters and registers
  val read_addr_offset = RegInit(0.U(16.W))    // Offset from base address for reads
  val output_row_counter = RegInit(0.U(16.W))  // Which output row we're generating
  val fill_counter = RegInit(0.U(4.W))         // Count elements loaded during fill phase

  // Shift register to hold sliding window (kernel_size elements from block_size elements)
  // We need block_size registers because we output block_size elements per row
  val shift_regs = RegInit(VecInit(Seq.fill(max_kernel_size)(VecInit(Seq.fill(block_size)(0.S.asTypeOf(inputType))))))

  // Control signals
  val copy_addr = RegInit(io.req.bits.addr)
  val kernel_size_reg = RegInit(0.U(4.W))
  val num_rows_reg = RegInit(0.U(16.W))
  val channel_total = RegInit(0.U(9.W))
  val causal_reg = RegInit(false.B)
  val weight_double_bank = RegInit(false.B)
  val weight_triple_bank = RegInit(false.B)
  val row_turn_reg = RegInit(0.U(11.W))
  val row_left_reg = RegInit(0.U(4.W))

  // Output generation
  val toeplitz_data = RegInit(VecInit(Seq.fill(block_size)(0.S.asTypeOf(inputType))))
  val valid_reg = RegInit(false.B)
  val toeplitz_end = RegInit(false.B)
  val toeplitz_delay = RegInit(false.B)

  // Calculate current read position
  val current_read_addr = copy_addr + read_addr_offset
  val current_spad_bank = current_read_addr.sp_bank()
  val current_spad_row = current_read_addr.sp_row()

  // Initialize SRAM read signals
  io.sram_reads.foreach { sr =>
    sr.req.valid := false.B
    sr.req.bits := DontCare
    sr.resp.ready := true.B
  }

  // SRAM read control
  val sram_read_req = WireInit(false.B)
  io.sram_reads(current_spad_bank).req.bits.addr := current_spad_row
  io.sram_reads(current_spad_bank).req.valid := sram_read_req

  // Handle adjacent banks for potential data spanning
  when(current_spad_bank =/= (sp_banks - 1).U) {
    io.sram_reads(current_spad_bank + 1.U).req.valid := sram_read_req
  }
  when(current_spad_bank =/= 0.U) {
    io.sram_reads(current_spad_bank - 1.U).req.valid := sram_read_req
  }

  // Weight bank exclusion
  when(weight_double_bank || weight_triple_bank) {
    io.sram_reads(2.U).req.valid := false.B
  }
  when(weight_triple_bank) {
    io.sram_reads(1.U).req.valid := false.B
  }

  // Pipeline for SRAM response
  class SramRespInfo extends Bundle {
    val valid = Bool()
    val bank = UInt(log2Ceil(sp_banks).W)
    val is_filling = Bool()
    val output_row = UInt(16.W)
  }

  val sram_resp_pipe = Module(new Queue(new SramRespInfo, spad_read_delay + 2, pipe = true))
  sram_resp_pipe.io.enq.valid := sram_read_req
  sram_resp_pipe.io.enq.bits.valid := sram_read_req
  sram_resp_pipe.io.enq.bits.bank := current_spad_bank
  sram_resp_pipe.io.enq.bits.is_filling := (state === filling)
  sram_resp_pipe.io.enq.bits.output_row := output_row_counter

  // Handle SRAM response
  val resp_bank = sram_resp_pipe.io.deq.bits.bank
  val resp_is_filling = sram_resp_pipe.io.deq.bits.is_filling
  val resp_output_row = sram_resp_pipe.io.deq.bits.output_row

  // Check both internal pipeline validity AND actual SRAM response validity
  val resp_valid = sram_resp_pipe.io.deq.valid && sram_resp_pipe.io.deq.bits.valid && io.sram_reads(resp_bank).resp.valid

  // Only dequeue from pipeline when we've actually received the SRAM response
  sram_resp_pipe.io.deq.ready := resp_valid

  val sram_resp_data = io.sram_reads(resp_bank).resp.bits.data.asTypeOf(Vec(block_size, inputType))

  // Channel handling (similar to Im2Col)
  val channel_counter = RegInit(0.U(9.W))
  val active_channel = Mux(channel_counter > block_size.U, block_size.U, channel_counter)

  // Helper function to apply channel masking
  def applyChannelMask(data: Vec[T], channel: UInt): Vec[T] = {
    VecInit(data.zipWithIndex.map { case (elem, i) =>
      Mux(i.U < channel, elem, 0.U.asTypeOf(inputType))
    })
  }

  // Enable signal with edge detection (similar to Im2Col)
  val toeplitz_en = WireInit(false.B)
  when(io.req.bits.toeplitz_cmd && io.req.bits.start_inputting) {
    toeplitz_en := true.B
  }
  val toeplitz_en_d = RegNext(toeplitz_en)

  // Busy/Ready signal - excludes done state (like Im2Col excludes im2col_done)
  val busy = (state === filling) || (state === streaming) || (toeplitz_en && !toeplitz_en_d)
  io.req.ready := busy

  // State machine
  switch(state) {
    is(idle) {
      when(io.req.bits.toeplitz_cmd && io.req.bits.start_inputting) {
        // Latch request parameters
        req := io.req.bits
        copy_addr := io.req.bits.addr
        kernel_size_reg := io.req.bits.kernel_size
        num_rows_reg := io.req.bits.num_rows
        channel_total := io.req.bits.channel
        causal_reg := io.req.bits.causal
        weight_double_bank := io.req.bits.weight_double_bank
        weight_triple_bank := io.req.bits.weight_triple_bank
        row_turn_reg := io.req.bits.row_turn
        row_left_reg := io.req.bits.row_left

        // Initialize counters
        read_addr_offset := 0.U
        output_row_counter := 0.U
        fill_counter := 0.U
        channel_counter := io.req.bits.channel

        // Start filling shift register
        state := filling
        sram_read_req := true.B
      }
    }

    is(filling) {
      // Fill the shift register with first kernel_size elements
      when(resp_valid) {
        // Store data in shift register position fill_counter
        shift_regs(fill_counter) := sram_resp_data
        fill_counter := fill_counter + 1.U

        when(fill_counter === kernel_size_reg - 1.U) {
          // Shift register is full, move to streaming
          state := streaming
          output_row_counter := 0.U
          read_addr_offset := kernel_size_reg  // Next read will be for position kernel_size
        }.otherwise {
          // Continue filling
          read_addr_offset := read_addr_offset + 1.U
        }
        sram_read_req := true.B
      }.otherwise {
        sram_read_req := true.B
      }
    }

    is(streaming) {
      // Output current window and shift
      when(resp_valid) {
        // Shift register: move everything left by 1, add new data on right
        // Only shift within the active kernel_size window
        for (i <- 0 until max_kernel_size - 1) {
          when(i.U < kernel_size_reg - 1.U) {
            shift_regs(i) := shift_regs(i + 1)  // Use compile-time index i+1
          }
        }
        // Put new data at the last active position
        // Use a mux to select which position gets the new data
        for (k <- 1 until max_kernel_size) {
          when(kernel_size_reg === k.U) {
            shift_regs(k - 1) := sram_resp_data
          }
        }

        output_row_counter := output_row_counter + 1.U

        // Check if we're done - primarily use num_rows_reg
        when(output_row_counter >= num_rows_reg - 1.U) {
          // Finished all rows
          state := done
          sram_read_req := false.B
        }.otherwise {
          // Continue streaming
          read_addr_offset := read_addr_offset + 1.U
          sram_read_req := true.B
        }
      }.otherwise {
        // Keep requesting
        when(output_row_counter < num_rows_reg) {
          sram_read_req := true.B
        }
      }
    }

    is(done) {
      when(!resp_valid) {
        state := idle
      }
      sram_read_req := false.B
    }
  }

  // Output generation - capture window AFTER each shift
  // Assemble output directly from shift register, continuously
  for (i <- 0 until block_size) {
    when(i.U < kernel_size_reg) {
      toeplitz_data(i) := shift_regs(i.U)(0)  // Take first element from each position
    }.otherwise {
      toeplitz_data(i) := 0.U.asTypeOf(inputType)
    }
  }

  // Valid signal: assert after filling completes and after each shift in streaming
  val filling_done = RegNext(state === filling && fill_counter === kernel_size_reg - 1.U && resp_valid)
  val streaming_shifted = RegNext(state === streaming && resp_valid)
  valid_reg := filling_done || streaming_shifted

  // End signal
  val is_last_row = (output_row_counter >= num_rows_reg - 1.U) ||
                    (row_turn_reg === 0.U && output_row_counter >= row_left_reg - 1.U)
  when(valid_reg && is_last_row) {
    toeplitz_end := true.B
  }.elsewhen(state === idle) {
    toeplitz_end := false.B
  }

  // Delay signal for synchronization
  toeplitz_delay := io.req.valid && (state === idle || state === done) && !sram_resp_pipe.io.deq.valid

  // Calculate block_done for compatibility
  val block_done = row_turn_reg - Mux(state === done, 0.U, 1.U)

  // Output assignments
  io.resp.bits.a_toeplitz := toeplitz_data
  io.resp.valid := valid_reg
  io.resp.bits.toeplitz_end := toeplitz_end
  io.resp.bits.toeplitz_turn := kernel_size_reg  // Always report kernel_size for compatibility
  io.resp.bits.row_turn := block_done
  io.resp.bits.toeplitz_delay := toeplitz_delay

  // Counter connections
  CounterEventIO.init(io.counter)
  io.counter.connectEventSignal(CounterEvent.TOEPLITZ_ACTIVE_CYCLES, state === filling)
  io.counter.connectEventSignal(CounterEvent.TOEPLITZ_MEM_CYCLES, state === streaming)
  io.counter.connectEventSignal(CounterEvent.TOEPLITZ_TRANSPOSER_WAIT_CYCLE, (state === filling || state === streaming) && sram_read_req && !resp_valid)
}
