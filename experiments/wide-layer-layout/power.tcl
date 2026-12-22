# Two steps of power.py on a placed block. export: netlist and delays, with plain names. measure: power from a VCD.
set P $::env(PLATFORM_DIR)
foreach lib [glob $P/lib/NLDM/*.lib] { read_liberty $lib }
read_db $::env(IN)
source $P/setRC.tcl
# The simulation's own period: clock pins get their activity from here, not from the VCD.
set period $::env(PERIOD_PS)
if {[llength [get_ports -quiet clk]]} {
  create_clock -name v -period $period [get_ports clk]
  set_propagated_clock [get_clocks v]
} else {
  create_clock -name v -period $period
}
set_input_delay 0 -clock v [all_inputs]
set_output_delay 0 -clock v [all_outputs]
set_load 1.0 [all_outputs]
if {$::env(STEP) eq "export"} {
  set block [ord::get_db_block]
  set k 0
  foreach inst [$block getInsts] { $inst rename "i[incr k]" }
  foreach net [$block getNets] {
    if {[$net getSigType] eq "SIGNAL" && [llength [$net getBTerms]] == 0} { $net rename "n[incr k]" }
  }
}
estimate_parasitics -placement
if {$::env(STEP) eq "export"} {
  write_verilog $::env(OUT)/gates.v
  write_sdf $::env(OUT)/gates.sdf
  write_db $::env(OUT)/gates.odb
  # report_power gives a wire's energy to the cell that drives it. Nothing drives an input, so power.py adds those.
  foreach port [all_inputs -no_clocks] { report_net -digits 4 [get_property $port full_name] }
} else {
  read_vcd -scope tb/dut $::env(VCD)
  report_activity_annotation
  report_power
}
exit
