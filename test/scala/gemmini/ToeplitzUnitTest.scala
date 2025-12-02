package gemmini

import chisel3._
import chisel3.util._
import chiseltest._
import org.scalatest.flatspec.AnyFlatSpec
import org.scalatest.matchers.should.Matchers
import org.chipsalliance.cde.config._

class ToeplitzTest extends AnyFlatSpec with ChiselScalatestTester with Matchers {

  "Toeplitz" should "perform basic Toeplitz transformation" in {
    // 1. Setup Configuration
    val testConfig = GemminiConfigs.defaultConfig.copy(
      spad_read_delay = 1,
      meshRows = 16,
      meshColumns = 16,
      tileRows = 1,
      tileColumns = 1,
      sp_banks = 4,
      sp_capacity = CapacityInKilobytes(64),
      acc_banks = 2,
      acc_capacity = CapacityInKilobytes(16)
    )

    // 2. Initialize Module
    test(new Toeplitz(testConfig)).withAnnotations(Seq(WriteVcdAnnotation)) { c =>

      // Constants
      val timeout = 1000
      var cycles = 0
      val block_size = testConfig.meshRows * testConfig.tileRows // 16

      // Test parameters for 1D convolution
      val seq_len = 8         // Input sequence length
      val kernel_size = 4     // Convolution kernel size (typical for Mamba)
      val num_rows = 5        // Number of output rows to generate
      val channel = 1
      val row_turn = 0        // Processing first block
      val row_left = 5        // All 5 rows in this block
      val causal = false      // Non-causal convolution (no zero padding)

      println("test configuration:")
      println(s"  Block size: ${block_size}")
      println(s"  Sequence length: ${seq_len}, Kernel size: ${kernel_size}")
      println(s"  Output rows: ${num_rows}, Causal: ${causal}")

      // Initialize SRAM with known values
      // Address i contains [i*10, i*10+1, i*10+2, ..., i*10+15]
      // Using smaller multiplier to stay within signed 8-bit range (-128 to 127)
      val sramData = scala.collection.mutable.Map[Int, Seq[Int]]()
      for (addr <- 0 until 20) {  // Pre-populate enough addresses
        sramData(addr) = (0 until block_size).map(j => addr * 10 + j)
      }

      println("\nSRAM initialized with pattern: address i -> [i*10, i*10+1, ..., i*10+15]")
      println("(Using multiplier of 10 to stay within signed 8-bit range: -128 to 127)")
      println("First few SRAM entries:")
      for (addr <- 0 until block_size) {
        println(s"  Address $addr: [${sramData(addr).take(4).mkString(", ")}, ...]")
      }

      // Calculate expected Toeplitz matrix outputs
      // Each row takes element(0) from consecutive SRAM reads in a sliding window
      val expectedOutputs = scala.collection.mutable.ArrayBuffer[Seq[Int]]()
      for (row <- 0 until num_rows) {
        val rowData = (0 until block_size).map { col =>
          if (col < kernel_size) {
            // Take first element from SRAM address (row + col)
            sramData(row + col)(0)
          } else {
            0
          }
        }
        expectedOutputs += rowData
      }

      println("\nExpected Toeplitz matrix outputs:")
      for ((row, idx) <- expectedOutputs.zipWithIndex) {
        println(s"  Row $idx: [${row.take(kernel_size).mkString(", ")}, 0, 0, ...]")
      }

      // 3. Reset and Initialization
      c.clock.step(5)

      // Initialize SRAM read responses to Invalid
      c.io.sram_reads.foreach { port =>
        port.resp.valid.poke(false.B)
        port.resp.bits.data.poke(0.U)
      }

      // 4. Drive Request Signals
      c.io.req.valid.poke(true.B)
      c.io.req.bits.toeplitz_cmd.poke(true.B)
      c.io.req.bits.start_inputting.poke(true.B)
      c.io.req.bits.seq_len.poke(seq_len.U)
      c.io.req.bits.kernel_size.poke(kernel_size.U)
      c.io.req.bits.num_rows.poke(num_rows.U)
      c.io.req.bits.channel.poke(channel.U)
      c.io.req.bits.row_turn.poke(row_turn.U)
      c.io.req.bits.row_left.poke(row_left.U)
      c.io.req.bits.causal.poke(causal.B)
      c.io.req.bits.weight_double_bank.poke(false.B)
      c.io.req.bits.weight_triple_bank.poke(false.B)

      // Address fields
      c.io.req.bits.addr.is_acc_addr.poke(false.B)
      c.io.req.bits.addr.accumulate.poke(false.B)
      c.io.req.bits.addr.read_full_acc_row.poke(false.B)
      c.io.req.bits.addr.norm_cmd.poke(NormCmd.RESET)
      c.io.req.bits.addr.data.poke(0.U)
      c.io.req.bits.addr.garbage.poke(0.U)
      c.io.req.bits.addr.garbage_bit.poke(0.U)

      c.io.resp.ready.poke(true.B)

      c.clock.step(1)
      cycles += 1

      println(s"Cycle ${cycles}: Request sent")
      println(s"  io.req.ready = ${c.io.req.ready.peek().litValue}")

      // 5. Simulation Loop
      val maxCycles = 200
      var validResponses = 0
      val actualOutputs = scala.collection.mutable.ArrayBuffer[Seq[Int]]()
      var totalSramReads = 0  // Track memory accesses
      var firstResponseCycle = -1
      var lastResponseCycle = -1

      while (cycles < maxCycles && validResponses < num_rows) {
        if (cycles > timeout) throw new Exception("TIMING OUT")

        // Iterate over SRAM banks
        for (i <- 0 until testConfig.sp_banks) {
          val reqValid = c.io.sram_reads(i).req.valid.peek().litToBoolean

          if (reqValid) {
            val addr = c.io.sram_reads(i).req.bits.addr.peek().litValue.toInt
            totalSramReads += 1  // Count memory access
            println(s"Cycle ${cycles}: SRAM bank ${i} read request, addr = ${addr}")

            // Use pre-initialized SRAM data
            if (sramData.contains(addr)) {
              c.io.sram_reads(i).resp.valid.poke(true.B)

              // Construct data packet from pre-initialized SRAM
              var fullDataPacket = BigInt(0)
              val data = sramData(addr)

              print(s"  Providing data: [${data.take(4).mkString(", ")}, ...] ")
              for (j <- 0 until block_size) {
                val value = BigInt(data(j) & 0xFF)
                // Shift the byte into the correct position (8 bits per element)
                fullDataPacket = fullDataPacket | (value << (j * 8))
              }
              println()

              // Poke the reconstructed full integer
              c.io.sram_reads(i).resp.bits.data.poke(fullDataPacket.U)
            } else {
              println(s"  WARNING: Address ${addr} not in SRAM data")
              c.io.sram_reads(i).resp.valid.poke(false.B)
            }
          } else {
            c.io.sram_reads(i).resp.valid.poke(false.B)
          }
        }

        // Check Output
        if (c.io.resp.valid.peek().litToBoolean) {
          if (firstResponseCycle == -1) firstResponseCycle = cycles
          lastResponseCycle = cycles

          val toeplitz_end = c.io.resp.bits.toeplitz_end.peek().litValue
          val toeplitz_turn = c.io.resp.bits.toeplitz_turn.peek().litValue

          println(s"\nCycle ${cycles}: Valid response #${validResponses}")
          println(s"  toeplitz_end = ${toeplitz_end}")
          println(s"  toeplitz_turn = ${toeplitz_turn}")

          // Capture actual output
          val actualRow = (0 until block_size).map { k =>
            c.io.resp.bits.a_toeplitz(k).peek().litValue.toInt
          }
          actualOutputs += actualRow

          println(s"  Actual output: [${actualRow.take(kernel_size).mkString(", ")}, 0, 0, ...]")

          // Verify against expected output
          if (validResponses < expectedOutputs.length) {
            val expectedRow = expectedOutputs(validResponses)
            val matches = actualRow.zip(expectedRow).forall { case (act, exp) => act == exp }

            if (matches) {
              println(s"  ✓ Output row ${validResponses} matches expected!")
            } else {
              println(s"  ✗ Output row ${validResponses} MISMATCH!")
              println(s"     Expected: [${expectedRow.take(kernel_size).mkString(", ")}, 0, 0, ...]")
              println(s"     Actual:   [${actualRow.take(kernel_size).mkString(", ")}, 0, 0, ...]")
              // Show full comparison for first few elements
              for (k <- 0 until math.min(8, block_size)) {
                if (actualRow(k) != expectedRow(k)) {
                  println(s"     Position $k: expected ${expectedRow(k)}, got ${actualRow(k)}")
                }
              }
            }

            // Assert equality
            actualRow should equal(expectedRow)
          }

          validResponses += 1

          if (toeplitz_end == 1) {
            println("  *** Toeplitz operation ended ***")
          }
        }

        c.clock.step(1)
        cycles += 1
      }

      // 6. Performance Metrics and Verification
      val totalCycles = cycles
      val latency = if (firstResponseCycle > 0) lastResponseCycle - firstResponseCycle + 1 else 0

      println(s"\n" + "="*60)
      println("PERFORMANCE METRICS - Toeplitz")
      println("="*60)
      println(s"Total cycles: ${totalCycles}")
      println(s"First response at cycle: ${firstResponseCycle}")
      println(s"Last response at cycle: ${lastResponseCycle}")
      println(s"Latency (first to last response): ${latency} cycles")
      println(s"Total SRAM reads: ${totalSramReads}")
      println(s"Valid responses received: ${validResponses}")
      println(s"Expected responses: ${num_rows}")

      if (validResponses > 0) {
        println(s"Average cycles per output: ${totalCycles.toDouble / validResponses}")
        println(s"SRAM reads per output: ${totalSramReads.toDouble / validResponses}")
      }

      // Verify all outputs matched
      println("\nOutput Verification:")
      for (i <- 0 until num_rows) {
        val matches = actualOutputs(i).zip(expectedOutputs(i)).forall { case (act, exp) => act == exp }
        println(s"  Row $i: ${if (matches) "✓ PASS" else "✗ FAIL"} [${actualOutputs(i).take(kernel_size).mkString(", ")}, ...]")
      }

      println("="*60)

      // Assertions
      validResponses should equal(num_rows)
      actualOutputs.length should equal(num_rows)
    }
  }
}
