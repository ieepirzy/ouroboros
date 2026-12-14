// Port-only declaration of the ROM for synthesis. A hard macro's blackbox view plays this role in a real flow.
(* blackbox *)
module rom64x8 (input [5:0] addr, output [7:0] data);
endmodule
