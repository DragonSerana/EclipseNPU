// Bit-exact SystemVerilog mirror of runtime/include/eclipse_isa.h (ISA v0.3).
package eclipse_pkg;

  /* verilator lint_off UNUSEDPARAM */
  // =========================================================================
  // Memory map
  // =========================================================================
  localparam logic [31:0] UB_BASE  = 32'h1000_0000;
  localparam logic [31:0] UB_SIZE  = 32'h0008_0000;
  localparam logic [31:0] L0A_BASE = 32'h1008_0000;
  localparam logic [31:0] L0A_SIZE = 32'h0001_0000;
  localparam logic [31:0] L0B_BASE = 32'h1009_0000;
  localparam logic [31:0] L0B_SIZE = 32'h0001_0000;
  localparam logic [31:0] L0C_BASE = 32'h100A_0000;
  localparam logic [31:0] L0C_SIZE = 32'h0001_0000;

  localparam logic [31:0] DDR_ADDR        = 32'h4000_0000;
  localparam logic [31:0] DDR_SIZE        = 32'h8000_0000;
  localparam logic [31:0] DDR_CMD_BASE    = 32'h4000_0000;
  localparam logic [31:0] DDR_CMD_SIZE    = 32'h0100_0000;
  localparam logic [31:0] DDR_WEIGHT_BASE = 32'h4100_0000;
  localparam logic [31:0] DDR_WEIGHT_SIZE = 32'h3C00_0000;
  localparam logic [31:0] DDR_KV_BASE     = 32'h7D00_0000;
  localparam logic [31:0] DDR_KV_SIZE     = 32'h0300_0000;
  localparam logic [31:0] DDR_ACT_BASE    = 32'h8000_0000;
  localparam logic [31:0] DDR_ACT_SIZE    = 32'h4000_0000;
  localparam logic [31:0] DDR_ALIGN_BYTES = 32'h0000_1000;

  // Hardware geometry
  localparam int UB_NUM_BANKS   = 32;
  localparam int UB_BANK_BYTES  = 4;
  localparam int L0A_NUM_BANKS  = 16;
  localparam int L0A_BANK_BYTES = 2;
  localparam int L0B_NUM_BANKS  = 16;
  localparam int L0B_BANK_BYTES = 2;
  localparam int L0C_NUM_BANKS  = 16;
  localparam int L0C_BANK_BYTES = 4;

  localparam int DMA_ALIGN_BYTES = 16;
  localparam int DMA_BURST_BYTES = 16;
  localparam int DDR_BUS_BYTES   = 32;
  localparam int CUBE_TILE       = 16;
  localparam int NUM_BASE_REGS   = 8;
  localparam int NUM_EVENTS      = 8;
  localparam int QUEUE_DEPTH     = 4;
  localparam int INSN_BYTES      = 32;
  localparam int INSN_BITS       = 256;

  // =========================================================================
  // Enumerations
  // =========================================================================
  typedef enum logic [1:0] {
    DTYPE_FP16 = 2'd0,
    DTYPE_BF16 = 2'd1,
    DTYPE_FP32 = 2'd2,
    DTYPE_INT8 = 2'd3
  } dtype_e;

  typedef enum logic [1:0] {
    ENG_DMA  = 2'd0,
    ENG_MTE  = 2'd1,
    ENG_CUBE = 2'd2,
    ENG_VEC  = 2'd3
  } engine_id_e;

  typedef enum logic [1:0] {
    REDUCE_MAX        = 2'd0,
    REDUCE_SUM        = 2'd1,
    REDUCE_SQUARE_SUM = 2'd2,
    REDUCE_ARGMAX     = 2'd3
  } reduce_kind_e;

  typedef enum logic [7:0] {
    // Control (0x0x)
    OP_NOP             = 8'h00,
    OP_SYNC            = 8'h01,
    OP_SET_EVENT       = 8'h02,
    OP_WAIT_EVENT      = 8'h03,
    OP_HALT            = 8'h04,
    // DMA (0x1x)
    OP_DMA_LOAD        = 8'h10,
    OP_DMA_STORE       = 8'h11,
    // MTE / Fixpipe (0x2x)
    OP_MTE_LOAD        = 8'h20,
    OP_FIXPIPE_STORE   = 8'h21,
    // Cube (0x3x)
    OP_MATMUL          = 8'h30,
    // VU (0x4x)
    OP_ELEMENTWISE_ADD = 8'h40,
    OP_ELEMENTWISE_SUB = 8'h41,
    OP_ELEMENTWISE_MUL = 8'h42,
    OP_ELEMENTWISE_DIV = 8'h43,
    OP_RELU            = 8'h44,
    OP_EXP             = 8'h45,
    OP_RSQRT           = 8'h46,
    OP_RCP             = 8'h47,
    OP_REDUCE          = 8'h48,
    OP_CAST            = 8'h49
  } opcode_e;

  // =========================================================================
  // flags word bit positions (+0x04)
  // =========================================================================
  localparam int FLAGS_SRC_DTYPE_LO  = 0;
  localparam int FLAGS_SRC_DTYPE_HI  = 1;
  localparam int FLAGS_DST_DTYPE_LO  = 2;
  localparam int FLAGS_DST_DTYPE_HI  = 3;
  localparam int FLAGS_BASE_REG_LO   = 4;
  localparam int FLAGS_BASE_REG_HI   = 6;
  localparam int FLAGS_RSVD_7_BIT    = 7;
  localparam int FLAGS_OP_LO         = 8;
  localparam int FLAGS_OP_HI         = 15;
  localparam int FLAGS_RSVD_HI_LO    = 16;
  localparam int FLAGS_RSVD_HI_HI    = 31;

  localparam int FLAG_MM_ACCUMULATE      = 8;
  localparam int FLAG_MTE_TRANSPOSE_16X16 = 8;
  localparam int FLAG_FIXPIPE_BIAS_EN    = 8;
  localparam int FLAG_FIXPIPE_RELU_EN    = 9;
  localparam int FLAG_FIXPIPE_BIAS_FP32  = 10;
  localparam int FLAG_EWISE_IMM_EN       = 8;
  /* verilator lint_on UNUSEDPARAM */

  // =========================================================================
  // Little-endian 256-bit instruction packet & unpack helpers
  // =========================================================================
  typedef logic [INSN_BITS-1:0] insn_raw_t;

  typedef struct packed {
    opcode_e     opcode;
    logic [31:0] flags;
    logic [31:0] w2;
    logic [31:0] w3;
    logic [31:0] w4;
    logic [31:0] w5;
    logic [31:0] w6;
    logic [31:0] w7;
    dtype_e      src_dtype;
    dtype_e      dst_dtype;
    logic [2:0]  base_reg_id;
    logic [7:0]  op_flags;
  } decoded_insn_t;

  /* verilator lint_off UNUSEDSIGNAL */
  function automatic [31:0] insn_w0(input logic [INSN_BITS-1:0] raw);
    insn_w0 = raw[31:0];
  endfunction

  function automatic [31:0] insn_w1(input logic [INSN_BITS-1:0] raw);
    insn_w1 = raw[63:32];
  endfunction

  function automatic [31:0] insn_w2(input logic [INSN_BITS-1:0] raw);
    insn_w2 = raw[95:64];
  endfunction

  function automatic [31:0] insn_w3(input logic [INSN_BITS-1:0] raw);
    insn_w3 = raw[127:96];
  endfunction

  function automatic [31:0] insn_w4(input logic [INSN_BITS-1:0] raw);
    insn_w4 = raw[159:128];
  endfunction

  function automatic [31:0] insn_w5(input logic [INSN_BITS-1:0] raw);
    insn_w5 = raw[191:160];
  endfunction

  function automatic [31:0] insn_w6(input logic [INSN_BITS-1:0] raw);
    insn_w6 = raw[223:192];
  endfunction

  function automatic [31:0] insn_w7(input logic [INSN_BITS-1:0] raw);
    insn_w7 = raw[255:224];
  endfunction

  function automatic [31:0] insn_opcode(input logic [INSN_BITS-1:0] raw);
    insn_opcode = raw[31:0];
  endfunction

  function automatic [31:0] insn_flags(input logic [INSN_BITS-1:0] raw);
    insn_flags = raw[63:32];
  endfunction

  function automatic [1:0] insn_src_dtype(input logic [INSN_BITS-1:0] raw);
    insn_src_dtype = raw[32 + FLAGS_SRC_DTYPE_HI : 32 + FLAGS_SRC_DTYPE_LO];
  endfunction

  function automatic [1:0] insn_dst_dtype(input logic [INSN_BITS-1:0] raw);
    insn_dst_dtype = raw[32 + FLAGS_DST_DTYPE_HI : 32 + FLAGS_DST_DTYPE_LO];
  endfunction

  function automatic [2:0] insn_base_reg_id(input logic [INSN_BITS-1:0] raw);
    insn_base_reg_id = raw[32 + FLAGS_BASE_REG_HI : 32 + FLAGS_BASE_REG_LO];
  endfunction

  function automatic [15:0] insn_ewise_rows(input logic [INSN_BITS-1:0] raw);
    insn_ewise_rows = raw[175:160];
  endfunction

  function automatic [15:0] insn_ewise_cols(input logic [INSN_BITS-1:0] raw);
    insn_ewise_cols = raw[191:176];
  endfunction

  function automatic [15:0] insn_ewise_rhs_blk(input logic [INSN_BITS-1:0] raw);
    insn_ewise_rhs_blk = raw[207:192];
  endfunction

  function automatic [15:0] insn_ewise_rhs_stride(input logic [INSN_BITS-1:0] raw);
    insn_ewise_rhs_stride = raw[223:208];
  endfunction

  function automatic decoded_insn_t decode_insn(input logic [INSN_BITS-1:0] raw);
    decoded_insn_t d;
    d.opcode      = opcode_e'(raw[7:0]);
    d.flags       = raw[63:32];
    d.w2          = raw[95:64];
    d.w3          = raw[127:96];
    d.w4          = raw[159:128];
    d.w5          = raw[191:160];
    d.w6          = raw[223:192];
    d.w7          = raw[255:224];
    d.src_dtype   = dtype_e'(raw[32 + FLAGS_SRC_DTYPE_HI : 32 + FLAGS_SRC_DTYPE_LO]);
    d.dst_dtype   = dtype_e'(raw[32 + FLAGS_DST_DTYPE_HI : 32 + FLAGS_DST_DTYPE_LO]);
    d.base_reg_id = raw[32 + FLAGS_BASE_REG_HI : 32 + FLAGS_BASE_REG_LO];
    d.op_flags    = raw[32 + FLAGS_OP_HI : 32 + FLAGS_OP_LO];
    decode_insn   = d;
  endfunction
  /* verilator lint_on UNUSEDSIGNAL */

endpackage
