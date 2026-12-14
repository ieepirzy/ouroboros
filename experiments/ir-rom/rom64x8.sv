// Simulation model of the black-box ROM. In a real flow this module is a hard macro.
module rom64x8 #(parameter string FILE = "out/weights.hex") (input [5:0] addr, output [7:0] data);
  logic [7:0] mem [0:63];
  initial $readmemh(FILE, mem);
  assign data = mem[addr];
endmodule
