builtin.module {
  hw.module @scale5(in %x: i8, out y: i8) {
    %0 = hw.constant 2 : i8
    %1 = comb.shl %x, %0 : i8
    %2 = comb.add %1, %x : i8
    hw.output %2 : i8
  }
  hw.module @neuron(in %clk: !seq.clock, in %x: i8, in %b: i8, out y: i8) {
    %0 = hw.instance "w0" @scale5(x: %x: i8) -> (y: i8)
    %1 = comb.add %0, %b : i8
    %2 = seq.compreg name "acc" %1, %clk : i8
    hw.output %2 : i8
  }
}
