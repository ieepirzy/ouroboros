module tb;
  logic clk = 0; logic [7:0] x, b; wire [7:0] y;
  neuron dut(.clk(clk), .x(x), .b(b), .y(y));
  integer i, j, errs = 0;
  initial begin
    for (i = 0; i < 256; i++) for (j = 0; j < 256; j++) begin
      x = i; b = j; #1 clk = 1; #1 clk = 0;
      if (y !== 8'((5*i + j) & 255)) errs++;
    end
    $display("checked %0d vectors, %0d mismatches", 65536, errs);
    $finish;
  end
endmodule
