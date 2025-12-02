package gemmini

import chisel3._
import chisel3.util._
import chiseltest._
import org.scalatest.flatspec.AnyFlatSpec
import org.scalatest.matchers.should.Matchers
import org.chipsalliance.cde.config._
import scala.collection.mutable

class Im2ColToeplitzReconstructTest extends AnyFlatSpec with ChiselScalatestTester with Matchers {

  "Im2Col" should "produce a reconstructed Toeplitz Matrix with Perf Metrics" in {
    val testConfig = GemminiConfigs.defaultConfig.copy(
      spad_read_delay = 1,
      meshRows = 16,
      meshColumns = 16,
      tileRows = 1,
      tileColumns = 1,
      sp_banks = 4,
      acc_banks = 2
    )

    test(new Im2Col(testConfig)).withAnnotations(Seq(WriteVcdAnnotation)) { c =>
      val block_size = 16

      // ------------------------------------------------------------
      // TEST CONFIGURATION
      // ------------------------------------------------------------
      val seq_len = 16
      val krow    = 3
      val stride  = 1
      val icol    = 1
      val irow    = seq_len
      val channel = 1
      
      val ocol    = (seq_len - krow) / stride + 1 // 14 windows
      val kdim2 = krow
      val row_turn = 0
      val row_left = ocol

      // ------------------------------------------------------------
      // DATA INITIALIZATION
      // ------------------------------------------------------------
      val sramData = mutable.Map[Int, BigInt]()
      for (i <- 0 to 30) sramData(i) = BigInt(if (i < seq_len) i else 0)

      // ------------------------------------------------------------
      // SIGNAL DRIVING
      // ------------------------------------------------------------
      c.io.req.valid.poke(true.B) 
      c.io.req.bits.im2col_cmd.poke(true.B)
      c.io.req.bits.start_inputting.poke(true.B)
      // c.io.req.bits.addr.sp_bank.poke(0.U)
      // c.io.req.bits.addr.sp_row.poke(0.U)
      
      c.io.req.bits.ocol.poke(ocol.U)
      c.io.req.bits.krow.poke(krow.U)
      c.io.req.bits.icol.poke(icol.U)
      c.io.req.bits.irow.poke(irow.U)
      c.io.req.bits.stride.poke(stride.U)
      c.io.req.bits.channel.poke(channel.U)
      c.io.req.bits.kdim2.poke(kdim2.U)
      c.io.req.bits.row_turn.poke(row_turn.U)
      c.io.req.bits.row_left.poke(row_left.U)
      
      c.io.resp.ready.poke(true.B)
      c.io.sram_reads.foreach(_.resp.valid.poke(false.B))
      c.clock.step(1)

      // ------------------------------------------------------------
      // EXECUTION & METRIC TRACKING
      // ------------------------------------------------------------
      case class PendingRead(var cycles: Int, bank: Int, data: BigInt)
      val pReads = mutable.ArrayBuffer[PendingRead]()
      val captured = mutable.ArrayBuffer[Int]()
      val totalExpectedCycles = krow * block_size 
      
      var cycles = 0
      var firstResponseCycle = -1
      var lastResponseCycle = -1
      var totalSramReads = 0
      var validResponses = 0

      // Run until we capture all K column blocks
      while (captured.length < totalExpectedCycles && cycles < 500) {
        
        // 1. Process Requests
        for (b <- 0 until 4) {
          if (c.io.sram_reads(b).req.valid.peek().litToBoolean) {
             totalSramReads += 1
             val addr = c.io.sram_reads(b).req.bits.addr.peek().litValue.toInt
             val d = sramData.getOrElse(addr, BigInt(0))
             // Add +1 latency for pipeline alignment
             pReads += PendingRead(testConfig.spad_read_delay + 1, b, d)
          }
          c.io.sram_reads(b).resp.valid.poke(false.B)
        }

        // 2. Process Responses
        val ready = pReads.filter(_.cycles == 0)
        ready.foreach { r =>
          c.io.sram_reads(r.bank).resp.valid.poke(true.B)
          c.io.sram_reads(r.bank).resp.bits.data.poke(r.data.U)
        }
        pReads --= ready
        pReads.foreach(_.cycles -= 1)

        // 3. Capture Output
        if (c.io.resp.valid.peek().litToBoolean) {
          if (firstResponseCycle == -1) firstResponseCycle = cycles
          lastResponseCycle = cycles
          validResponses += 1
          
          captured += c.io.resp.bits.a_im2col(0).peek().litValue.toInt
        }
        
        c.clock.step(1)
        cycles += 1
      }
      
      val totalCycles = cycles
      val latency = if (firstResponseCycle != -1) lastResponseCycle - firstResponseCycle + 1 else 0

      // ------------------------------------------------------------
      // RECONSTRUCT AND VERIFY
      // ------------------------------------------------------------
      
      // Hardware Output: [Tap0_AllWindows, Tap1_AllWindows, Tap2_AllWindows]
      // We want: [Window0_AllTaps, Window1_AllTaps...]
      
      println("\n" + "="*60)
      println("RECONSTRUCTED TOEPLITZ MATRIX")
      println("="*60)

      val columns = captured.grouped(block_size).toSeq
      val reconstructedMatrix = mutable.ArrayBuffer[Seq[Int]]()

      if (columns.length != krow) {
        fail(s"Expected $krow columns (kernel taps) of output, got ${columns.length}")
      }

      // Iterate through rows (Windows) 0 to ocol-1
      for (w <- 0 until ocol) {
        // Collect w-th element from each column block
        val windowRow = columns.map(col => col(w)) 
        reconstructedMatrix += windowRow
        
        val expectedRow = (0 until krow).map(k => w * stride + k)
        
        // Print nicely
        print(s"Row ${w}: [${windowRow.mkString(", ")}]")
        
        if (windowRow == expectedRow) {
          // Verify
          println(" \u2713") // Checkmark
        } else {
          println(s" \u2717 EXPECTED: [${expectedRow.mkString(", ")}]")
          fail("Matrix row mismatch")
        }
      }

      // ------------------------------------------------------------
      // PERFORMANCE METRICS
      // ------------------------------------------------------------
      println("\n" + "="*60)
      println("PERFORMANCE METRICS - Toeplitz using Im2Col")
      println("="*60)
      println(s"Total cycles: ${totalCycles}")
      println(s"First response at cycle: ${firstResponseCycle}")
      println(s"Last response at cycle: ${lastResponseCycle}")
      println(s"Latency (first to last response): ${latency} cycles")
      println(s"Total SRAM reads: ${totalSramReads}")
      println(s"Valid responses received: ${validResponses}")
      println(s"Expected responses: ${totalExpectedCycles}")
      println("="*60)
    }
  }
}