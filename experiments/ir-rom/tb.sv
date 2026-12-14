module tb;
  parameter N = 100;
  logic clk = 0, rst; logic [7:0] x; wire [23:0] acc; wire [5:0] count;
  logic [7:0] xs [0:N*64-1]; logic [23:0] ys [0:N-1];
  dot64 dut(.clk(clk), .rst(rst), .x(x), .acc(acc), .count(count));
  integer v, i, errs = 0;
  task tick; begin #1 clk = 1; #1 clk = 0; end endtask
  initial begin
    $readmemh("out/x.hex", xs); $readmemh("out/y.hex", ys);
    for (v = 0; v < N; v++) begin
      rst = 1; x = 0; tick; rst = 0;
      for (i = 0; i < 64; i++) begin x = xs[v*64 + i]; tick; end
      if (acc !== ys[v]) errs++;
    end
    $display("checked %0d dot products, %0d mismatches", N, errs);
    $finish;
  end
endmodule
