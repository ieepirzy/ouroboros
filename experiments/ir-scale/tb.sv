// Compares the emitted network against expected outputs from vectors.py.
module tb;
  parameter IN_BITS = 512, OUT_BITS = 170, N = 200;
  parameter string PREFIX = "out/digits";
  logic [IN_BITS-1:0] x; wire [OUT_BITS-1:0] y;
  logic [IN_BITS-1:0] xs [0:N-1]; logic [OUT_BITS-1:0] ys [0:N-1];
  mlp dut(.x(x), .y(y));
  integer i, errs = 0;
  initial begin
    $readmemh({PREFIX, ".in.hex"}, xs); $readmemh({PREFIX, ".out.hex"}, ys);
    for (i = 0; i < N; i++) begin x = xs[i]; #1; if (y !== ys[i]) errs++; end
    $display("checked %0d vectors, %0d mismatches", N, errs);
    $finish;
  end
endmodule
