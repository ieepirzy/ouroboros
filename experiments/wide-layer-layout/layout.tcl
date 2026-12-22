# Place and route one mapped netlist. Everything comes from the environment, set by run.py.
set P $::env(PLATFORM_DIR)
set out $::env(OUT)
set_thread_count $::env(THREADS)

read_lef $P/lef/asap7_tech_1x_201209.lef
read_lef $P/lef/asap7sc7p5t_28_R_1x_220121a.lef
foreach lib [glob $P/lib/NLDM/*.lib] { read_liberty $lib }
set ns 1000.0; # the library counts time in picoseconds
array set ::env {TAP_CELL_NAME TAPCELL_ASAP7_75t_R MACRO_ROWS_HALO_X 2 MACRO_ROWS_HALO_Y 2
  MIN_ROUTING_LAYER M2 MIN_CLK_ROUTING_LAYER M4 ROUTING_LAYER_ADJUSTMENT 0.25}

read_verilog $::env(NET)
link_design mlp
set period [expr {$::env(PERIOD_NS) * $ns}]
set clocked [expr {[llength [get_ports -quiet clk]] > 0}]
if {$clocked} {
  # Inputs come from registers like the ones inside, and outputs go to such registers: 0.055 ns from the clock to
  # the output, 0.02 ns of setup. Clock io stands for theirs. It gets the clock tree's delay once there is a tree.
  create_clock -name v -period $period [get_ports clk]
  create_clock -name io -period $period
  set_input_delay [expr {0.055 * $ns}] -clock io [all_inputs -no_clocks]
  set_output_delay [expr {0.02 * $ns}] -clock io [all_outputs]
} else {
  create_clock -name v -period $period
  set_input_delay 0 -clock v [all_inputs]
  set_output_delay 0 -clock v [all_outputs]
}
set_driving_cell -lib_cell BUFx4_ASAP7_75t_R [all_inputs]
set_load 1.0 [all_outputs]
set_dont_use {*x1p*_ASAP7* *xp*_ASAP7* SDF* ICG*}

proc report {tag} {
  # Without the sort, the first path is the worst of the first clock, not of all clocks.
  set path [lindex [find_timing_paths -path_delay max -sort_by_slack] 0]
  set delay [expr {($::period - [get_property $path slack]) / $::ns}]
  puts "RESULT ${tag}_delay_ns [format %.3f $delay]"
  puts "RESULT ${tag}_cell_um2 [format %.1f [expr {[rsz::design_area] * 1e12}]]"
}
proc core_area {} {
  set block [ord::get_db_block]
  set box [$block getCoreArea]
  set u [$block getDbUnitsPerMicron]
  return [expr {double([$box dx]) * [$box dy] / $u / $u}]
}

# Yosys puts a buffer wherever one full adder feeds the next. Placement adds back the ones that are needed.
remove_buffers
report synth
initialize_floorplan -utilization $::env(UTILIZATION) -aspect_ratio 1 -core_space 1 -site asap7sc7p5t
foreach script {make_tracks.tcl pdn/global_connect.tcl tapcell.tcl pdn/grid_strategy-M1-M2-M5-M6.tcl} {
  source $P/openRoad/$script
}
pdngen
source $P/setRC.tcl
source $P/fastroute.tcl
place_pins -hor_layers M4 -ver_layers M5
global_placement -density $::env(DENSITY) -routability_driven
estimate_parasitics -placement
repair_design
repair_tie_fanout TIELOx1_ASAP7_75t_R/L
repair_tie_fanout TIEHIx1_ASAP7_75t_R/H
detailed_placement
if {$clocked} {
  repair_clock_inverters
  clock_tree_synthesis -root_buf BUFx12f_ASAP7_75t_R -buf_list "BUFx4_ASAP7_75t_R BUFx8_ASAP7_75t_R" \
    -sink_clustering_enable -dont_use_dummy_load
  set_propagated_clock [get_clocks v]
  detailed_placement
}
estimate_parasitics -placement
if {$clocked} {
  set pins [all_registers -clock_pins]
  set sum 0.0
  foreach pin $pins { set sum [expr {$sum + [get_property $pin arrival_max_rise]}] }
  set_clock_latency [expr {$sum / [llength $pins]}] [get_clocks io]
  puts "RESULT registers [llength $pins]"
  puts "RESULT clock_tree_delay_ns [format %.3f [expr {$sum / [llength $pins] / $ns}]]"
}
repair_timing -setup -repair_tns 0; # the slowest paths only
if {$clocked} { repair_timing -hold }
detailed_placement
check_placement
puts "RESULT core_um2 [format %.1f [core_area]]"
report placed
write_db $out/placed.odb

if {$::env(STOP) eq "detailed"} { pin_access }
global_route -allow_congestion -congestion_iterations 30 -congestion_report_file $out/congestion.rpt -verbose
estimate_parasitics -global_routing
report global_routed
write_db $out/global_routed.odb
if {$::env(STOP) eq "global"} { exit }

detailed_route -output_drc $out/drc.rpt -droute_end_iter 40 -verbose 1
write_db $out/routed.odb
write_verilog $out/routed.v
define_process_corner -ext_model_index 0 X
extract_parasitics -ext_model_file $P/rcx_patterns.rules
write_spef $out/routed.spef
read_spef $out/routed.spef
report routed
exit
