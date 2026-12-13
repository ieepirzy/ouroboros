module {
  hw.module @scale5(in %x : i8, out y : i8) {
    %c2_i8 = hw.constant 2 : i8
    %0 = comb.shl %x, %c2_i8 : i8
    %1 = comb.add %0, %x : i8
    hw.output %1 : i8
  }
  hw.module @neuron(in %clk : i1, in %x : i8, in %b : i8, out y : i8) {
    %_w0_y = sv.wire {hw.verilogName = "_w0_y"} : !hw.inout<i8>
    %w0.y = hw.instance "w0" @scale5(x: %x: i8) -> (y: i8) {hw.verilogName = "w0"}
    sv.assign %_w0_y, %w0.y : i8
    %0 = sv.read_inout %_w0_y : !hw.inout<i8>
    %1 = comb.add %0, %b : i8
    %acc = sv.var {hw.verilogName = "acc"} : !sv.var<i8> 
    sv.alwaysff(posedge %clk) {
      sv.passign %acc, %1 : !sv.var<i8>, i8
    }
    %2 = sv.read_inout %acc : !sv.var<i8>
    hw.output %2 : i8
  }
}

