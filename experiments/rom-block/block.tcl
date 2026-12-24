# Place and route one block of ROM arrays and cells. Everything comes from the environment, set by block.py.
set P $::env(PLATFORM_DIR)
set out $::env(OUT)
set macro $::env(MACRO)
set_thread_count $::env(THREADS)

read_lef $P/lef/asap7_tech_1x_201209.lef
read_lef $P/lef/asap7sc7p5t_28_R_1x_220121a.lef
read_lef $out/$macro.lef
foreach lib [glob $P/lib/NLDM/*.lib] { read_liberty $lib }
read_liberty $out/$macro.lib
set ns 1000.0; # the library counts time in picoseconds
array set ::env {TAP_CELL_NAME TAPCELL_ASAP7_75t_R MIN_ROUTING_LAYER M2 MIN_CLK_ROUTING_LAYER M4
  ROUTING_LAYER_ADJUSTMENT 0.25}

read_verilog $::env(NET)
link_design mlp
set period [expr {$::env(PERIOD_NS) * $ns}]
# A read starts when the clock rises and must be added up when it rises again. While it is low, the bit lines charge.
create_clock -name v -period $period [get_ports clk]
create_clock -name io -period $period
set_input_delay [expr {0.07 * $ns}] -clock io -clock_fall [all_inputs -no_clocks]
set_output_delay [expr {0.02 * $ns}] -clock io [all_outputs]
set_driving_cell -lib_cell BUFx4_ASAP7_75t_R [all_inputs]
set_load 1.0 [all_outputs]
set_dont_use {*x1p*_ASAP7* *xp*_ASAP7* SDF* ICG*}

proc cells_um2 {} {
  # rsz counts the arrays too
  return [expr {[rsz::design_area] * 1e12 - $::env(ARRAYS) * $::env(ARRAY_W) * $::env(ARRAY_H)}]
}
proc report {tag} {
  set path [lindex [find_timing_paths -path_delay max -sort_by_slack] 0]
  set delay [expr {($::period - [get_property $path slack]) / $::ns}]
  puts "RESULT ${tag}_period_ns [format %.3f $delay]"
  # How long after the clock the first input changes, less what registers and arrays need.
  set path [lindex [find_timing_paths -path_delay min -sort_by_slack] 0]
  set ::hold [get_property $path slack]
  puts "RESULT ${tag}_hold_slack_ps [format %.1f $::hold]"
  puts "RESULT ${tag}_cell_um2 [format %.1f [cells_um2]]"
}
proc core_area {} {
  set block [ord::get_db_block]
  set box [$block getCoreArea]
  set u [$block getDbUnitsPerMicron]
  return [expr {double([$box dx]) * [$box dy] / $u / $u}]
}

remove_buffers
report synth
# All sizes are whole steps of 54 x 270 nm.
set w $::env(ARRAY_W)
set h $::env(ARRAY_H)
set halo_x 0.27
set halo_y 0.27
set n $::env(ARRAYS)
proc up_to {step x} { return [expr {ceil(round($x / $step * 1e6) / 1e6) * $step}] }
if {$::env(BANKS)} {
# Many arrays for few cells: arrays are stacked without gaps, in pairs of columns that face each other. The cells stand
# in the channels between the two, where the outputs are, and in a band across the middle that joins the channels.
set across $::env(ACROSS)
if {$across == 0} { set across [expr {2 * max(1, round(sqrt($n * $h / $w) / 2))}] }
while {$n % $across} { incr across 2 }
set up [expr {$n / $across}]
set pairs [expr {$across / 2}]
set room [expr {[cells_um2] / $::env(UTILIZATION) * 100}]
set in_band [expr {$pairs > 1 ? $::env(BAND) / 100.0 : 0}]
set channel [up_to 0.054 [expr {$room * (1 - $in_band) / ($up * $h) / $pairs + 2 * $halo_x}]]
set behind 0.108; # between the backs of two pairs, so that their input pins do not touch
set core_w [expr {$across * $w + $pairs * ($channel + $behind)}]
set band [expr {$pairs > 1 ? [up_to 0.27 [expr {$room * $in_band / $core_w + 2 * $halo_y}]] : 0}]
set core_h [up_to 0.27 [expr {$up * $h + $band}]]
puts "RESULT band_um [format %.2f $band]"
puts "RESULT channel_um [format %.2f $channel]"
} else {
# Arrays stand on an even grid, with rows of cells in between.
set taken [expr {$n * ($w + 2 * $halo_x) * ($h + 2 * $halo_y)}]
set total [expr {$taken + [cells_um2] / $::env(UTILIZATION) * 100}]
set side [expr {sqrt($total)}]
set across $::env(ACROSS)
if {$across == 0} { set across [expr {max(1, round(sqrt($n * $h / $w)))}] }
while {$n % $across} { incr across }
set up [expr {$n / $across}]
# As square as leaves 1.9 um between neighbours.
set core_w [expr {ceil(max($side, $across * ($w + 1.9)) / 0.054) * 0.054}]
set core_h [expr {ceil($total / $core_w / 0.27) * 0.27}]
}
puts "RESULT arrays_across $across"
initialize_floorplan -die_area [list 0 0 [expr {$core_w + 2.16}] [expr {$core_h + 2.16}]] \
  -core_area [list 1.08 1.08 [expr {$core_w + 1.08}] [expr {$core_h + 1.08}]] -site asap7sc7p5t
source $P/openRoad/make_tracks.tcl
set px [expr {$core_w / $across}]
set py [expr {$core_h / $up}]
for {set i 0} {$i < $n} {incr i} {
  if {$::env(BANKS)} {
    # up one channel, left and right in turn, then the next channel
    set pair [expr {$i / (2 * $up)}]
    set right [expr {$i % 2}]
    set x [expr {1.08 + $behind / 2 + $pair * (2 * $w + $channel + $behind) + $right * ($w + $channel)}]
    set row [expr {$i % (2 * $up) / 2}]
    set y [expr {1.08 + $row * $h + (2 * $row < $up ? 0 : $band)}]
    place_inst -name rom$i -location [list $x $y] -orientation [expr {$right ? "MY" : "R0"}] -status FIRM
    continue
  }
  # snake order, so that neighbours in the list are neighbours on the chip
  set row [expr {$i / $across}]
  set col [expr {$i % $across}]
  if {$row % 2} { set col [expr {$across - 1 - $col}] }
  set x [expr {1.08 + round(($col * $px + ($px - $w) / 2) / 0.054) * 0.054}]
  set y [expr {1.08 + round(($row * $py + ($py - $h) / 2) / 0.27) * 0.27}]
  place_inst -name rom$i -location [list $x $y] -orientation R0 -status FIRM
}
source $P/openRoad/pdn/global_connect.tcl
tapcell -distance 25 -tapcell_master TAPCELL_ASAP7_75t_R -endcap_master TAPCELL_ASAP7_75t_R \
  -halo_width_x $halo_x -halo_width_y $halo_y
global_connect
set_voltage_domain -name {CORE} -power {VDD} -ground {VSS}
define_pdn_grid -name {top} -voltage_domains {CORE} -pins {M6}
add_pdn_stripe -grid {top} -layer {M1} -width {0.018} -pitch {0.54} -offset {0} -followpins
add_pdn_stripe -grid {top} -layer {M2} -width {0.018} -pitch {0.54} -offset {0} -followpins
# every array must be crossed by both lines
set m5 [expr {$w > 6 && !$::env(BANKS) ? 5.4 : 2.7}]
add_pdn_stripe -grid {top} -layer {M5} -width {0.12} -spacing {0.072} -pitch $m5 -offset {0.300}
add_pdn_stripe -grid {top} -layer {M6} -width {0.288} -spacing {0.096} -pitch {5.4} -offset {0.513}
add_pdn_connect -grid {top} -layers {M1 M2}
add_pdn_connect -grid {top} -layers {M2 M5}
add_pdn_connect -grid {top} -layers {M5 M6}
define_pdn_grid -name {arrays} -voltage_domains {CORE} -macro -halo {0.2 0.2 0.2 0.2} -default -grid_over_pg_pins
add_pdn_connect -grid {arrays} -layers {M4 M5}
pdngen
source $P/setRC.tcl
source $P/fastroute.tcl
place_pins -hor_layers M4 -ver_layers M5
if {$::env(BANKS)} {
  # Timing says at which end of the long wire the register between arrays and adders should stand.
  global_placement -density $::env(DENSITY) -routability_driven -timing_driven
} else {
  global_placement -density $::env(DENSITY) -routability_driven
}
estimate_parasitics -placement
repair_design
repair_tie_fanout TIELOx1_ASAP7_75t_R/L
repair_tie_fanout TIEHIx1_ASAP7_75t_R/H
detailed_placement
repair_clock_inverters
clock_tree_synthesis -root_buf BUFx12f_ASAP7_75t_R -buf_list "BUFx4_ASAP7_75t_R BUFx8_ASAP7_75t_R" \
  -sink_clustering_enable -dont_use_dummy_load
set_propagated_clock [get_clocks v]
detailed_placement
estimate_parasitics -placement
set pins [all_registers -clock_pins]
set sum 0.0
foreach pin $pins { set sum [expr {$sum + [get_property $pin arrival_max_rise]}] }
set_clock_latency [expr {$sum / [llength $pins]}] [get_clocks io]
puts "RESULT registers [llength $pins]"
puts "RESULT clock_tree_delay_ns [format %.3f [expr {$sum / [llength $pins] / $ns}]]"
report before_repair
report_checks -path_delay max -format full_clock_expanded -fields {slew cap net fanout}
repair_timing -setup -repair_tns 0; # the slowest paths only
repair_timing -hold
detailed_placement
check_placement
puts "RESULT core_um2 [format %.1f [core_area]]"
report placed
write_db $out/placed.odb

if {$::env(STOP) eq "detailed"} { pin_access }
global_route -allow_congestion -congestion_iterations 30 -congestion_report_file $out/congestion.rpt -verbose
estimate_parasitics -global_routing
report global_routed
report_checks -path_delay max -format full_clock_expanded
report_checks -path_delay min
# A slower clock does not help against this, and the simulation would not notice.
if {$::env(BANKS) && $hold < 0} { error "an input changes too early" }
set slew 0
foreach array [get_cells rom*] {
  set slew [expr {max($slew, [get_property [get_pins [get_property $array full_name]/ck] slew_max])}]
}
puts "RESULT array_clock_slew_ps [format %.0f $slew]"
# Both stop the run if an array or a row of cells is cut off.
check_power_grid -net VDD
check_power_grid -net VSS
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
