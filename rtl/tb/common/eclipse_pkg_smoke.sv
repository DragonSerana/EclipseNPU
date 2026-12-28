// Minimal synthesizable wrapper used by check-rtl to verify eclipse_pkg.sv with Yosys.
module eclipse_pkg_smoke (
  input  logic [255:0] raw_in,
  output logic [7:0]   opcode_out,
  output logic [1:0]   src_dtype_out,
  output logic [1:0]   dst_dtype_out,
  output logic [2:0]   base_reg_out,
  output logic [15:0]  ewise_cols_out
);
  always_comb begin
    opcode_out     = raw_in[7:0];
    src_dtype_out  = eclipse_pkg::insn_src_dtype(raw_in);
    dst_dtype_out  = eclipse_pkg::insn_dst_dtype(raw_in);
    base_reg_out   = eclipse_pkg::insn_base_reg_id(raw_in);
    ewise_cols_out = eclipse_pkg::insn_ewise_cols(raw_in);
  end
endmodule
