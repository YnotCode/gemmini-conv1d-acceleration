package gemmini

import chisel3._
import chisel3.util._
import chiseltest._
import org.scalatest.flatspec.AnyFlatSpec
import org.scalatest.matchers.should.Matchers
import org.chipsalliance.cde.config._
import scala.collection.mutable

class Im2ColToeplitzSolvedTest extends AnyFlatSpec with ChiselScalatestTester with Matchers {

  "Im2Col" should "produce Column-Major Toeplitz blocks padded to meshRows" in {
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
      // TEST CONFIG
      // ------------------------------------------------------------
      val seq_len = 16
      val krow    = 3
      val stride  = 1
      val icol    = 1
      val irow    = seq_len
      val channel = 1
      
      val ocol    = (seq_len - krow) / stride + 1 // 14
      // Hardware padding: It will run for 16 cycles (block_size) per kernel tap
      // because meshRows=16. 
      
      val kdim2 = krow
      val row_turn = 0
      val row_left = ocol

      // ------------------------------------------------------------
      // DATA INIT
      // ------------------------------------------------------------
      val sramData = mutable.Map[Int, BigInt]()
      for (i <- 0 to 30) sramData(i) = BigInt(if (i < seq_len) i else 0)

      // ------------------------------------------------------------
      // SIGNAL SETUP
      // ------------------------------------------------------------
      c.io.req.valid.poke(true.B) // Keep valid high to maintain state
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
      
      c.clock.step(1) // Latch request

      // ------------------------------------------------------------
      // EXECUTION LOOP
      // ------------------------------------------------------------
      case class PendingRead(var cycles: Int, bank: Int, data: BigInt)
      val pReads = mutable.ArrayBuffer[PendingRead]()
      val captured = mutable.ArrayBuffer[Int]()
      
      // Expected total items: krow * block_size
      val totalExpectedCycles = krow * block_size 
      
      var cycles = 0
      while (captured.length < totalExpectedCycles && cycles < 500) {
        
        // 1. Requests
        for (b <- 0 until 4) {
          if (c.io.sram_reads(b).req.valid.peek().litToBoolean) {
             val addr = c.io.sram_reads(b).req.bits.addr.peek().litValue.toInt
             val d = sramData.getOrElse(addr, BigInt(0))
             // Add +1 to latency for internal pipeline alignment
             pReads += PendingRead(testConfig.spad_read_delay + 1, b, d)
          }
          c.io.sram_reads(b).resp.valid.poke(false.B)
        }

        // 2. Responses
        val ready = pReads.filter(_.cycles == 0)
        ready.foreach { r =>
          c.io.sram_reads(r.bank).resp.valid.poke(true.B)
          c.io.sram_reads(r.bank).resp.bits.data.poke(r.data.U)
        }
        pReads --= ready
        pReads.foreach(_.cycles -= 1)

        // 3. Capture
        if (c.io.resp.valid.peek().litToBoolean) {
          captured += c.io.resp.bits.a_im2col(0).peek().litValue.toInt
        }
        
        c.clock.step(1)
        cycles += 1
      }

      println(s"Captured ${captured.length} items.")
      println(s"Raw Stream: ${captured.mkString(", ")}")

      // ------------------------------------------------------------
      // VERIFICATION (Column-Major)
      // ------------------------------------------------------------
      // The stream consists of 'krow' blocks.
      // Each block has 'block_size' elements.
      // Inside a block, the valid data is the first 'ocol' elements.
      
      val blocks = captured.grouped(block_size).toSeq
      
      if (blocks.length != krow) {
        fail(s"Expected $krow blocks of output, got ${blocks.length}")
      }
      
      for (k <- 0 until krow) {
        val block = blocks(k) // This corresponds to Kernel Tap 'k' across all windows
        
        val validPart = block.take(ocol)
        val paddingPart = block.drop(ocol)
        
        println(s"\nVerifying Kernel Tap $k (Block $k):")
        println(s"  Valid Data: ${validPart.mkString(", ")}")
        println(s"  Padding:    ${paddingPart.mkString(", ")}")
        
        // Check Padding
        if (!paddingPart.forall(_ == 0)) {
           fail(s"Block $k padding contains non-zero values: $paddingPart")
        }
        
        // Check Data: Expected = [0+k, 1+k, 2+k ... 13+k]
        val expected = (0 until ocol).map(w => w * stride + k)
        
        if (validPart != expected) {
          println(s"  MISMATCH! Expected: $expected")
          fail(s"Kernel Tap $k data incorrect.")
        } else {
          println("  ✓ MATCH")
        }
      }
      
      println("\nSUCCESS: All Kernel Taps verified in Column-Major order.")
    }
  }
}