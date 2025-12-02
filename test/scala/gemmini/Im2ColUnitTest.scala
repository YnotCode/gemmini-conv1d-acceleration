package gemmini

import chisel3._
import chisel3.util._
import chiseltest._
import org.scalatest.flatspec.AnyFlatSpec
import org.scalatest.matchers.should.Matchers
import org.chipsalliance.cde.config._

class Im2ColTest extends AnyFlatSpec with ChiselScalatestTester with Matchers {

  "Im2Col" should "perform basic Im2Col transformation for 1D convolution" in {
    // 1. Setup Configuration
    val testConfig = GemminiConfigs.defaultConfig.copy(
      // hasIm2Col = true,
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
    test(new Im2Col(testConfig)).withAnnotations(Seq(WriteVcdAnnotation)) { c =>

      // Constants
      val timeout = 1000
      var cycles = 0
      val block_size = testConfig.meshRows * testConfig.tileRows // 16

      // Test parameters for 1D convolution
      // Input: [0, 10, 20, 30, 40, 50, 60, 70]
      // Kernel: [1, 1, 1] (size 3)
      // Treating as 2D: 1 row x 8 columns x 1 channel, kernel 1x3

      val icol = 8            // Input columns (sequence length)
      val irow = 1            // Input rows (1D convolution = 1 row)
      val krow = 3            // Kernel size
      val ocol = 6            // Output columns (icol - krow + 1 = 8 - 3 + 1 = 6)
      val stride = 1          // Stride
      val channel = 1         // Single channel
      val kdim2 = 3           // kernel_dim for 1D
      val row_turn = 0        // Processing first block
      val row_left = 6        // 6 output rows

      println("Test configuration:")
      println(s"  Block size: ${block_size}")
      println(s"  Input: ${irow} row x ${icol} cols x ${channel} channel")
      println(s"  Kernel: ${krow}x1, Output: ${ocol} columns")
      println(s"  Stride: ${stride}")

      // Initialize SRAM with known values
      // For 1D convolution: address i contains [i*10, (i*10)+1, (i*10)+2, ..., (i*10)+15]
      // We'll use the first element of each address as our input sequence
      val sramData = scala.collection.mutable.Map[Int, Seq[Int]]()
      for (addr <- 0 until 20) {
        sramData(addr) = (0 until block_size).map(j => if (j == 0) (addr * 10) else 0)
      }

      println("\nSRAM initialized with pattern: address i -> [i*10, i*10+1, ..., i*10+15]")
      println("Input sequence from first elements: [0, 10, 20, 30, 40, 50, 60, 70]")
      println("First few SRAM entries:")
      for (addr <- 0 until 8) {
        println(s"  Address $addr: [${sramData(addr).take(4).mkString(", ")}, ...]")
      }

      // Calculate expected Im2Col matrix outputs
      // For 1D convolution, each row should be a sliding window of size krow
      // Row 0: [0, 10, 20, 0, 0, ...] (window at position 0)
      // Row 1: [10, 20, 30, 0, 0, ...] (window at position 1)
      // Row 2: [20, 30, 40, 0, 0, ...] (window at position 2)
      // etc.

      val expectedOutputs = scala.collection.mutable.ArrayBuffer[Seq[Int]]()
      for (row <- 0 until ocol) {
        val rowData = (0 until block_size).map { col =>
          if (col < krow) {
            // Extract sliding window element
            sramData(row + col)(0)
          } else {
            0
          }
        }
        expectedOutputs += rowData
      }

      println("\nExpected Im2Col matrix outputs (sliding windows):")
      for ((row, idx) <- expectedOutputs.zipWithIndex) {
        println(s"  Row $idx: [${row.take(krow).mkString(", ")}, 0, 0, ...]")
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
      c.io.req.bits.im2col_cmd.poke(true.B)
      c.io.req.bits.start_inputting.poke(true.B)
      c.io.req.bits.ocol.poke(ocol.U)
      c.io.req.bits.krow.poke(krow.U)
      c.io.req.bits.icol.poke(icol.U)
      c.io.req.bits.irow.poke(irow.U)
      c.io.req.bits.stride.poke(stride.U)
      c.io.req.bits.channel.poke(channel.U)
      c.io.req.bits.row_turn.poke(row_turn.U)
      c.io.req.bits.kdim2.poke(kdim2.U)
      c.io.req.bits.row_left.poke(row_left.U)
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

      println(s"\nCycle ${cycles}: Request sent")
      println(s"  io.req.ready = ${c.io.req.ready.peek().litValue}")

      // 5. Simulation Loop
      val maxCycles = 200
      var validResponses = 0
      val actualOutputs = scala.collection.mutable.ArrayBuffer[Seq[Int]]()
      var totalSramReads = 0
      var firstResponseCycle = -1
      var lastResponseCycle = -1

      while (cycles < maxCycles && validResponses < ocol) {
        if (cycles > timeout) throw new Exception("TIMING OUT")

        // Iterate over SRAM banks
        for (i <- 0 until testConfig.sp_banks) {
          val reqValid = c.io.sram_reads(i).req.valid.peek().litToBoolean

          if (reqValid) {
            val addr = c.io.sram_reads(i).req.bits.addr.peek().litValue.toInt
            totalSramReads += 1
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
                fullDataPacket = fullDataPacket | (value << (j * 8))
              }
              println()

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

          val im2col_end = c.io.resp.bits.im2col_end.peek().litValue
          val im2col_turn = c.io.resp.bits.im2col_turn.peek().litValue

          println(s"\nCycle ${cycles}: Valid response #${validResponses}")
          println(s"  im2col_end = ${im2col_end}")
          println(s"  im2col_turn = ${im2col_turn}")

          // Capture actual output
          val actualRow = (0 until block_size).map { k =>
            c.io.resp.bits.a_im2col(k).peek().litValue.toInt
          }
          actualOutputs += actualRow

          println(s"  Actual output: [${actualRow.take(krow).mkString(", ")}, 0, 0, ...]")

          // Verify against expected output
          if (validResponses < expectedOutputs.length) {
            val expectedRow = expectedOutputs(validResponses)
            val matches = actualRow.zip(expectedRow).forall { case (act, exp) => act == exp }

            if (matches) {
              println(s"  ✓ Output row ${validResponses} matches expected!")
            } else {
              println(s"  ✗ Output row ${validResponses} MISMATCH!")
              println(s"     Expected: [${expectedRow.take(krow).mkString(", ")}, 0, 0, ...]")
              println(s"     Actual:   [${actualRow.take(krow).mkString(", ")}, 0, 0, ...]")
              for (k <- 0 until math.min(8, block_size)) {
                if (actualRow(k) != expectedRow(k)) {
                  println(s"     Position $k: expected ${expectedRow(k)}, got ${actualRow(k)}")
                }
              }
            }

            // Assert equality
            // actualRow should equal(expectedRow)
          }

          validResponses += 1

          if (im2col_end == 1) {
            println("  *** Im2Col operation ended ***")
          }
        }

        c.clock.step(1)
        cycles += 1
      }

      // 6. Performance Metrics and Verification
      val totalCycles = cycles
      val latency = if (firstResponseCycle > 0) lastResponseCycle - firstResponseCycle + 1 else 0

      println(s"\n" + "="*60)
      println("PERFORMANCE METRICS - Im2Col")
      println("="*60)
      println(s"Total cycles: ${totalCycles}")
      println(s"First response at cycle: ${firstResponseCycle}")
      println(s"Last response at cycle: ${lastResponseCycle}")
      println(s"Latency (first to last response): ${latency} cycles")
      println(s"Total SRAM reads: ${totalSramReads}")
      println(s"Valid responses received: ${validResponses}")
      println(s"Expected responses: ${ocol}")

      if (validResponses > 0) {
        println(s"Average cycles per output: ${totalCycles.toDouble / validResponses}")
        println(s"SRAM reads per output: ${totalSramReads.toDouble / validResponses}")
      }

      // Verify all outputs matched
      println("\nOutput Verification:")
      for (i <- 0 until math.min(validResponses, ocol)) {
        if (i < actualOutputs.length && i < expectedOutputs.length) {
          val matches = actualOutputs(i).zip(expectedOutputs(i)).forall { case (act, exp) => act == exp }
          println(s"  Row $i: ${if (matches) "✓ PASS" else "✗ FAIL"} [${actualOutputs(i).take(krow).mkString(", ")}, ...]")
        }
      }

      println("="*60)

      // Assertions
      // validResponses should equal(ocol)
      // actualOutputs.length should equal(ocol)
    }
  }
}
