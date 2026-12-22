// Full adders found by Yosys become the library's full-adder cell, whose two outputs are inverted.
(* techmap_celltype = "$fa" *)
module full_adder_map (A, B, C, X, Y);
  parameter WIDTH = 1;
  input [WIDTH-1:0] A, B, C;
  output [WIDTH-1:0] X, Y;
  wire [WIDTH-1:0] XN, YN;
  genvar i;
  generate
    for (i = 0; i < WIDTH; i = i + 1)
      FAx1_ASAP7_75t_R fa (.A(A[i]), .B(B[i]), .CI(C[i]), .CON(XN[i]), .SN(YN[i]));
  endgenerate
  assign X = ~XN;
  assign Y = ~YN;
endmodule

// The full adders of `adders="cells"`: the same cell, with nothing to turn around.
module mlp_fa (input a, b, c, output cn, sn);
  FAx1_ASAP7_75t_R fa (.A(a), .B(b), .CI(c), .CON(cn), .SN(sn));
endmodule
