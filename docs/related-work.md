# Related work and what it means for ouroboros

Written 2026-12-13. This is a reading of public sources, not a survey. Each claim is marked by where it comes from: **[source]** for something a cited source states, **[derived]** for arithmetic on sourced numbers, and **[ours]** for inference or opinion. The last section is deliberately speculative.

## One axis: how many weights share one arithmetic unit

For a layer `y = Wx` where each output has fan-in `N`, every design below is the same idea with one parameter `k`, the number of weights that take turns on one arithmetic unit. **[ours]**

| Design | k | Hardware per weight | Time per layer |
|---|---|---|---|
| Per-weight arithmetic (fully spatial shift-and-add) | 1 | Its own adders, a few hundred transistors | One settling time |
| ROM fabric (Ankhdjet as built) | 64 | One transistor, plus a share of the readout | k reads per activation bit |
| Per-neuron arithmetic | N | One transistor, plus a small share | N reads per activation bit |

- Speed goes as `1/k`.
- Area per weight falls toward one transistor as `k` grows, until the readout and wiring dominate.
- Energy per token would be flat in `k` if a use always cost the same, because every active weight is used once per token either way. It does not. With `k = 1` the adders are built for the weights, so zeros cost nothing and neurons share sums. Hardware that takes turns must be ready for any weight. Laid out at 7 nm, a use costs 1.3 fJ in logic and 7.8 fJ in 64-row ROM ([experiments/rom-block](../experiments/rom-block/README.md)).

This is the spatial ↔ temporal dial in [architecture.md](architecture.md), with numbers attached. The `scale5` toy in [experiments/ir-roundtrip](../experiments/ir-roundtrip/README.md) is the `k = 1` end.

## Taalas

Commercial, closed. Acquired by AMD (definitive agreement announced August 2026). **[source: Ankhdjet paper; The Register]**

- **HC1:** Llama 3.1 8B hardwired on TSMC N6, 815 mm², about 53 billion transistors, about 17,000 tokens/s per user, about 200 W per card. **[source: press coverage]**
- **Structure:** a "mask ROM recall fabric" for weights, paired with SRAM for the KV cache and LoRA adapters. **[source: The Next Platform]**
- **Customization:** a base chip is built once, and a new model changes two metal layers. **[source: The Next Platform]**
- **Number format:** HC1 uses a custom 3-bit base type with a mix of 3-bit and 6-bit parameters. HC2 is said to move to standard 4-bit floating point, with up to 20 billion parameters per chip and a frontier-scale model spread over several cards. **[source: press coverage]**
- **Two patents, two uses of a via.** **[source: the patents]**
  - **The weight selects a finished product.** US20250123802A1, filed in September 2024. A set of multipliers "can be hardwired to multiply every possible value for the parameters of a vector by an input value": 16 of them for 4-bit weights. The products run along a mesh of wires. Each weight is a cell that "consists essentially of" one access transistor. Its gate is a word line, its source is on the bit line, and its drain is connected in the mesh to the product of its value. An accumulator or adder follows the read circuit.
  - **The weight is stored and read.** WO2025217724A1, "Mask-programmable ROM using shared connections". A one-transistor cell whose drain is connected by a via to one of several shared bitlines. It describes no arithmetic.

**Where the multiply happens.** The first patent explains what Taalas's CEO has said, that one transistor stores four bits and does the multiply. The multiplication is done once per input and possible value, and the transistor passes on the right product. Which of the two HC1 uses, or in what combination, is not public. [One outside analysis](https://yongwei.site/en/taalas-hc1-arch/) agrees on selecting products but expects the weights to be read as ordinary bits first. **[ours]**

**How they reach their density [ours]:**

- **Not by a denser cell.** One line per possible value takes more wires than one line per bit. At typical 7 nm pitches, sixteen lines at 40 nm and a transistor at 57 nm come to 0.036 µm² for 4 bits, 0.009 per bit. Our ternary cell takes 0.0043 per bit. Lines spread over several metal layers would narrow that.
- **By leaving little to do per weight.** The product is ready, so a use is one addition of a whole product. Our ROM sends every weight to the adders 8 times, once per activation bit. That is speed rather than area.
- **By sharing.** The transistors around the cells serve many weights in turn, as in any ROM design.
- **By filling a whole 815 mm² die with one model.**
- **Per bit, HC1 and our 64-row ROM are in the same range:** 0.017 to 0.034 µm² for HC1, if its weights average 6 or 3 bits, against 0.024. HC1's figure includes everything on a working chip, ours only weights and adders in a layout. If HC2 keeps the die size, 20 billion 4-bit weights would be 0.010 per bit, denser than anything we have laid out (0.014 with 256 rows).

Derived figures **[derived]**:

- Density: 8B / 815 mm² ≈ 9.8 million parameters per mm², or about 7 transistors per parameter all-in.
- Energy: 200 W / 17,000 tokens/s ≈ 12 mJ per token ≈ 1.5 pJ per weight per token. This is an upper bound on the fabric, since it is whole-card power.

## Ankhdjet

Open source (Apache-2.0), one author. Paper: [arXiv 2608.26206](https://arxiv.org/abs/2608.26206). Code: [mpai17/ankhdjet](https://github.com/mpai17/ankhdjet), read at the commit of 2026-11-05. All bullets in this section are **[source]** unless marked.

**What it is.** A compiler from a HuggingFace **ternary** checkpoint (BitNet b1.58 class) to mask programs for a fixed compute-in-ROM macro, plus SystemVerilog that instantiates a hand-written, pre-verified RTL library.

**The cell and the read.**

- One NMOS transistor per weight. The drain is connected by a via to the BL+ line (+1), the BL− line (−1), or nothing (0). On SKY130 the cell is 1.70 × 1.30 µm, 2.21 µm² per weight.
- One row is switched on per read. Every column responds in parallel. Accumulation is add, subtract or skip in ordinary synthesized logic. There are no multipliers.
- Activations are fed bit-serially: K reads per row for K-bit activations.
- The readout of record is fully digital: the bitline swings rail to rail and is sampled by a standard-cell flip-flop. An analog comparator readout exists as a variant, and its comparators take 81% of read energy in simulation.
- Layers are chained without an SRAM stage between them. Attention, norms and sampling are outside the ROM arrays. The KV cache is on-die SRAM.

**What exists.**

- Two 64 × 32 chips signed off on SKY130 with open tools, and two Tiny Tapeout vehicles submitted to the ttsky26c shuttle. No silicon is back yet; it is expected in 2027.
- All of BitNet b1.58 2B4T emitted as 128,400 macros (2.08B weights) and audited bit-for-bit against the checkpoint.
- A token-parity test: three independent implementations of the model, including one that computes in the fabric's own order, agree token for token.
- Estimators for area and throughput on SKY130, GF180 and ASAP7. The ASAP7 estimate puts the whole 2B model at 178–198 mm² and 0.36–2.5 million tokens/s. These are model estimates, not measurements, and exclude the output head.
- Read energy on SKY130 from circuit simulation: about 1.2 pJ per weight at the typical corner for the analog variant, with the digital readout about 4–5× lower. Nothing is measured.

**What it does not do.**

- Any weight format other than ternary. Multi-bit formats are explicitly out of scope for v1, though the estimator models them. Non-ternary tensors are refused, never quantized.
- A general IR. The model IR is a list of layers of five fixed kinds. There are no optimization passes and no search over mappings beyond the rows-per-bitline parameter.
- A measured comparison against a conventional SRAM-plus-multiplier design. We did not find one in the repository. **[ours]**
- Anything beyond one die.

## What is worth taking from Ankhdjet

**[ours]** throughout. Ankhdjet is one design, built for ternary models on one process. Nothing here assumes its choices are optimal, and nothing in ouroboros should depend on it. These are ideas to take, test and replace.

1. **The shape of a macro contract.** Ankhdjet draws the line between compiler and process at a hard macro with a fixed interface: wordlines in, bitline pairs out, a precharge control, and six views (GDS, LEF, Liberty, blackbox Verilog, LVS netlist, simulation image). The ROM is not expressed as memory in the IR. It is a blackbox module plus a side file. In our stack that is `hw.module.extern` and `hw.instance`, both of which xDSL already has. This removes the "xDSL has no memory ops" gap noted in [ADR 0001](adr/0001-ir-framework.md) for ROMs, whichever cell sits behind the contract.
2. **Weight storage as a pluggable backend** (`CMP-09`). Their one-transistor ternary cell is one possible backend. Others: synthesized shift-and-add logic, a multi-bit cell, a ROM cell of our own, and later stacked or analog storage. Emitting their mask format (a text grid of `+`, `-`, `0`) is a cheap way to get one dense backend early, and a cheap one to drop.
3. **A hardware-order model in the verification chain.** Their chain is PyTorch → NumPy → a model that computes in the fabric's order → RTL. The third stage localizes bugs: a mismatch is either in the maths or in the schedule, never both.
4. **Refuse rather than quantize silently.** Their measurement: re-deriving ternary values from the float master weights reproduces 98.47% of the released ones. A near twin of a model is a different model.
5. **Label estimates as estimates.** Bracketed low/mid/high values, and "calibrated estimate, not silicon" next to every such number.
6. **Their measurements as data points, not conclusions.** Digital full-swing readout beat analog comparators on SKY130. Chip area was dominated by the readout, not the cells. In their 7 nm model, shallow bitlines buy 3.7× the throughput for 11% more area. Each of these could come out differently with another cell, node or weight format.

### Their physical verification method

Worth adopting before any tapeout that contains hand-assembled layout. **[source: `docs/lvs_root_cause.md`]** for the facts, **[ours]** for the scope.

They hit three electrical shorts that design-rule checking could not flag, because a short is legal geometry:

| Short | Why nothing caught it |
|---|---|
| A +1 via stack ended on the cell edge and touched the neighbouring cell's −1 jog, shorting adjacent bitlines on every even row | Each cell was clean alone. The short only existed once cells abutted |
| A well strip overlapped transistor diffusion inside the comparator block, shorting internal nodes to the supply | Chip-level LVS treated the block as a black box |
| A tap tie painted at block level landed on an output wire, merging all 16 comparator outputs into the supply | The block was published without LVS, and the symptom was misread as a known harmless class |

The rules they drew from it:

- Every hand-assembled level (cell, row, block, macro, chip) is flat-extracted and compared against its own generated transistor-level schematic. A level that is a black box to the level above is a place for a short to hide.
- A build does not publish unless its own LVS matches.
- Every LVS mismatch is traced to a named net before it is dismissed.

**Scope.** These failures come from custom layout: abutting hand-drawn cells, programming by via placement, painting over existing geometry. A design made only of standard cells through LibreLane does not have that exposure, because the tools generate the layout and run LVS on it. So this applies to ouroboros from the moment we build or modify a custom cell or macro, and to any mask-programming pass we write, since writing vias from a weight matrix is exactly the step that produced the first short.

## Where ouroboros is different

**[ours]** throughout.

- **Weights that are not ternary.** The models people want to hardwire are mostly released in 4-bit to 16-bit formats, not ternary. Multi-bit cells and the datapath around them are open ground.
- **Arbitrary architectures.** A real IR with passes, so mixture-of-experts, sparse attention and whatever comes next are compiler work, not a rewrite.
- **The mapping search.** Choosing `k` per layer against area, speed and energy, instead of fixing it.
- **Many dies.** Partitioning a model across chips. Nobody has published this in the open.
- **A measured baseline.** Hardwired against conventional, same process, same flow.

Two consequences for the roadmap:

- **Phase I.5 first silicon overlaps with what Ankhdjet has already submitted** (a small ROM array with shared accumulation on Tiny Tapeout). Repeating it adds little. A first chip should carry something they have not built: a multi-bit cell, or hardwired and baseline side by side.
- **"First open compiler for hardwired weights" is taken.** That does not change what we are building: our own general compiler, with our own design choices, for models and scales theirs does not address.

## Choosing what to optimize for

**[ours]**, except where marked. The compiler must not assume one kind of deployment. A datacenter chip and a chip for one machine want different things from the same model:

| | Datacenter | Appliance or PC card |
|---|---|---|
| Objective | Tokens per second per mm² and per watt, across many sessions | Fit in a fixed area and power budget; cost |
| Concurrency | Many sessions, pipeline kept full | One or a few |
| Dial setting | Small `k`, more readout, more pipelining | Large `k`, least area |
| Likely limit | Power, and KV cache for every session | Area, and KV cache for one long context |

Ankhdjet's 7 nm model gives a feel for the size of the trade. Going from 512 rows per bitline to 16 raises throughput about 19× for about 1.7× the area. **[derived from `docs/results.md`]** Throughput is cheap in area once the cells and the KV cache set a floor. It is not cheap in power, which scales with tokens per second.

So the deployment is a compiler input, not a design assumption: an objective plus constraints (area, power, minimum tokens per second, number of sessions, context length). This is recorded as requirement `OPT-13`.

## The 500–1000B target

GLM-5.4 as the worked example. **[source: press coverage and the GLM-5.3 NVIDIA model card]**

- About 750B parameters, on the same base as GLM-5.3 (753B in total, about 40B active per token, 78 layers, 256 routed experts per mixture-of-experts layer with top-8 routing, sparse attention selecting 2,048 tokens per query, context up to 1,048,576 tokens).
- A "Loop Transformer": 28 of the layers are run twice per token. One outside analysis counts 106 layer steps per token.
- Multimodal (image, video and file input).
- Weights were not yet public as of 9 December 2026. GLM-5.3's are.

Looping suits hardwired silicon. The same ROM is read twice, so the model gets deeper for no extra area. It costs time and energy per token, and it means the datapath has a loop in it, which is a job for the control abstraction in [architecture.md](architecture.md). **[ours]**

Derived figures **[derived]**, all rough:

| Quantity | Value | Basis |
|---|---|---|
| Weight area at HC1 density (6 nm) | ≈ 77,000 mm², about 94 reticle-sized dies, about 1.5 wafers | 753B ÷ 9.8M per mm²; about 63 such dies per 300 mm wafer |
| Same for 1000B | ≈ 102,000 mm², about 125 dies, about 2 wafers | as above |
| Board area of a full-length, full-height PCIe card | ≈ 34,700 mm² | 312 × 111 mm |
| Weight area ÷ card area, at HC1 density | ≈ 2.2 | the two rows above |
| Energy per token, weights only | ≈ 60 mJ without the loop, ≈ 80 mJ with it | 40B active × 1.5 pJ; × 106/78 for the loop |
| Power at 100 tokens/s | ≈ 6–8 W | as above |
| KV cache at the full 1M context | ≥ 33,000 mm² of SRAM at 7 nm | Ankhdjet's 50.3 mm² for 4,096 tokens × 30 layers, scaled to 1,048,576 tokens × 78 layers at the same width; the real model is wider |

What this says **[ours]**:

- **Area is the problem; energy is not.** Only about 5% of the weights are active per token. A ROM cell that is not being read costs leakage only. A few watts for the weights is nothing for a card.
- **One card needs roughly 5× or more over HC1's all-in density.** Silicon cannot cover a whole board, so the real gap is larger than the 2.2 above. The gap is not in the cell: HC1 comes to about 0.10 µm² per parameter all-in, while Ankhdjet's 7 nm cell estimate is 0.027 µm² and about 0.008 µm² if compacted to the bare transistor pitch. Most of the area is everything around the cells. That is where to look, and it is what the first item in the next section is about.
- **Per-weight arithmetic is ruled out** at this scale by one to two orders of magnitude of area. The design has to sit at the ROM end of the dial.
- **The KV cache can be as large as the weights.** At a million tokens it does not fit as on-die SRAM. Sparse attention helps: only 2,048 tokens are read per query, so most of the cache can live in slower, denser memory. For a datacenter chip, multiply by the number of sessions.

### At 10,000 tokens per second per user

The stated speed target. It changes which constraint binds. **[derived]** for the numbers, **[ours]** for the reading.

| Quantity | Value | Basis |
|---|---|---|
| Time per layer step | ≈ 0.94 µs (HC1: ≈ 1.8 µs) | 100 µs per token ÷ 106 steps; HC1 is 59 µs ÷ 32 layers |
| Rows per accumulator that this allows | ≈ 60 at 8-bit activations, ≈ 120 at 4-bit | about three matrix products in sequence per step, one row read per 0.667 ns (the clock in Ankhdjet's 7 nm model) |
| Power for the weights at HC1's energy per use | ≈ 800 W | 54B weight uses per token × 10,000 × 1.5 pJ |
| Energy per use that fits a 375 W card | ≈ 0.7 pJ, about 2× better than HC1's whole-card figure | 375 W ÷ (54B × 10,000) |
| Average power per die, 32 dies | ≈ 25 W | 800 W ÷ 32 |

- **Power joins area as a binding constraint.** At 100 tokens/s the ROM is cold. At 10,000 it is not: every figure that relied on cold ROM (no heatsink on the back, deep stacking) has to be rechecked at about 25 W per die.
- **The speed forces shallow sharing.** About 60–120 rows per accumulator is close to what Ankhdjet built (64). That is the readout-heavy end of the dial, which makes sharing readout between idle experts more valuable, and means it has to be done with short local bitlines switched onto a shared readout, not one long bitline.
- **The speed itself is not outlandish.** It asks for about twice HC1's per-layer rate. Taalas has published a simulated multi-chip 671B configuration at about 12,000 tokens/s per user. **[source: press coverage of Taalas's launch]**
- **Power scales with speed, so one card can be both.** The same silicon run at 100 tokens/s draws about 1% of the power. Speed is a setting as well as a design choice.

## Not limited to what is possible today

**[ours]**, speculative. Each of these is a direction, not a plan.

- **Mixture-of-experts routing is address decoding.** With 8 of 256 experts active, the experts of one layer can share a readout: stack them along the bitlines and let the router pick which rows are switched on. The expensive part of a ROM fabric is the readout, and this shares one readout among many experts. If it works, area per expert approaches the bare cell.
- **Profile-guided expert placement.** Which experts fire together is a property of the model and its workload, and it is correlated. It can be measured by running the model in software and recording the routing decisions, the way a software compiler uses profile data. The compiler can then choose where each expert goes. Three goals pull in different directions: experts that fire together must not share a readout (assigning experts to readouts so that co-active ones never collide is graph colouring on the co-activation graph); experts that fire together should be spread out so their heat is; and experts that feed the same consumer should be close to it. Rare collisions can be paid for in time, by reading twice, instead of in area. We measured the first of the three on Qwen4-35B-A3B: with 16 experts per readout, placing them by this data cuts the turns per layer from 1.98 to 1.63 ([experiments/qwen4-on-a-chip](../experiments/qwen4-on-a-chip/README.md#which-experts-are-used-together)). A model of 750B is not measured.
- **Both sides of the board.** Mounting ROM dies on the back doubles the silicon on a card, from about 13,000 to about 26,000 mm² in the 16-die sketch, which cuts the density each die needs from about 6× HC1 to about 3×. A standard card leaves only about 2.7 mm behind the board, against about 35 mm in front, so the back side takes thin packages with no heatsink. That is free at low speed and a real cooling problem at 10,000 tokens/s. Back-to-back mounting of large packages also constrains their pin layouts, as it does for memory modules.
- **Stacking on the front only.** The front has the height for a heatsink, so stacked dies belong there, with single thin dies on the back. How many can be stacked is set by watts per die.
- **ROM is the one thing that stacks well in 3D.** Stacking logic is limited by heat. Idle ROM produces almost none, and a mixture-of-experts model keeps about 95% of it idle. Flash memory already stacks hundreds of layers of cells above a logic layer, and there is published work on computing matrix products inside 3D NAND for LLMs ([arXiv 2511.12860](https://arxiv.org/abs/2511.12860), [KVNAND, arXiv 2512.03608](https://arxiv.org/abs/2512.03608)). A mask-programmed 3D array would make 753B parameters a package, not a wafer.
- **More bits per transistor.** Connecting a drain to one of `n` lines stores log₂(n) bits in one transistor, which is the mechanism in the Taalas patents. It saves transistors, not wires: more lines per cell help only if they fit above the transistor on more metal layers. BitROM stores two ternary weights per transistor at 65 nm ([arXiv 2509.08542](https://arxiv.org/abs/2509.08542)). Ankhdjet found that scheme uneconomic on SKY130 but not at smaller nodes. The compiler should treat cell encoding as a parameter.
- **Wafer-scale with tolerated defects.** One model per wafer only works if a wafer with defects is still a good model. Neural networks tolerate some wrong weights. How many, and where, is exactly the fault-injection question in the reliability research track of the [roadmap](../ROADMAP.md). That track decides whether wafer-scale is viable, which makes it more central than it looked.
- **Shape the model to the hardware.** Ankhdjet only works because BitNet models were trained ternary. A model fine-tuned to tolerate a given cell, a given accumulator width and a given defect rate is a compiler input we could ask for.
- **Let the wire do the adding.** Currents on a shared line sum by themselves, which would remove the accumulators. Ankhdjet's data argues against it today: the analog readout cost more energy and area than the digital one. It is worth revisiting only if the sensing problem changes.

## Why dense layers end up as arrays

**[ours]**, reasoning and rough arithmetic, nothing built.

**What knowing the weights buys.** It removes the multiply, which becomes wiring. It does not remove the add, because the activations are not known until run time. A sum over N unknown inputs has to combine N things.

**What sharing can buy.** Adders can be shared between neurons instead of spent one per weight. For an arbitrary fixed N × N matrix the best possible is roughly N² / log N additions, by a counting argument: there are too many possible matrices for smaller circuits to cover them all. That is a factor of about 10–20 at layer widths of a few thousand. Two known constructions approach it:

- **Shared partial sums.** Precompute every sum of each small group of inputs once; each neuron selects one per group. The weights become the choice of connection.
- **Distributed arithmetic.** The dual: precompute every sum of each small group of *weights* and store it in a table; the input bits are the address. The weights become table contents.

**How wiring limits it.** Every extra input in a group doubles the number of precomputed sums, and every one of those lines has to reach every neuron that might select it. Rough numbers for a 4,096 × 4,096 layer with groups of 10 and one activation bit at a time: about 1.7 million shared wires, each crossing all 4,096 neurons. At a 60 nm wire pitch over six metal layers that is a block about 17 mm wide, and the wires take roughly three times the area of the transistors they serve. Smaller groups need far fewer wires but save almost nothing. The cost moves from transistors to metal; it does not disappear.

**The geometric floor.** A dense layer connects every input to every neuron, so it has N × M crossing points whatever is built. The smallest thing that has them is a grid of wires with one device at each crossing: 4,096² crossings at a 50 nm pitch is about 0.04 mm², or 0.0025 µm² per weight. An adder cell cannot fit in one crossing. So anything near that floor has one small device per crossing and does the summing along the wire, either one row at a time (a ROM fabric) or physically. Three quantities add by themselves along a wire or a path: current, charge and time delay.

**Scale, for orientation.** At that pitch, 750B weights is about 1,900 mm² in a single plane, and 100T weights is about 250,000 mm², or about 1,250 mm² of footprint if 200 planes can be stacked the way flash memory stacks cells. HC1's 0.10 µm² per parameter is about 40 times above this floor.

## Sources

- Ankhdjet: [arXiv 2608.26206](https://arxiv.org/abs/2608.26206); repository [mpai17/ankhdjet](https://github.com/mpai17/ankhdjet) (`README.md`, `docs/results.md`, `docs/array_architecture.md`, `docs/macro_contract.md`, `docs/lvs_root_cause.md`, `ankhdjet/frontend/ir.py`, `pdk/precisions.yaml`)
- Taalas: [The Next Platform, 2026-02-19](https://www.nextplatform.com/2026/02/19/taalas-etches-ai-models-onto-transistors-to-rocket-boost-inference/4092140); [The Register on the AMD acquisition](https://www.theregister.com/a/5284344); patents [US20250123802A1](https://patents.google.com/patent/US20250123802A1/en) (about a third of the text read word for word, the rest as a summary) and [WO2025217724A1](https://patents.google.com/patent/WO2025217724A1/en); [Zhao's analysis of HC1](https://yongwei.site/en/taalas-hc1-arch/)
- BitROM: [arXiv 2509.08542](https://arxiv.org/abs/2509.08542) (abstract only)
- 3D NAND computing for LLMs: [arXiv 2511.12860](https://arxiv.org/abs/2511.12860), [arXiv 2512.03608](https://arxiv.org/abs/2512.03608) (abstracts only)
- PCIe card clearances: [Intel NUC 12 add-in card limits](https://edc.intel.com/content/www/us/en/publications/specification-nuc12dcm-nuc12edb/add-in-card-limitations/) (34.8 mm front, 2.7 mm rear, 375 W for a dual-slot card in that system)
- GLM-5.3: [NVIDIA model card](https://build.nvidia.com/z-ai/glm-5-3/modelcard)
- GLM-5.4: [VKTR](https://www.vktr.com/ai-platforms/zais-glm54-runs-its-layers-twice-to-rival-2t-3t-parameter-models/); [AI Tools Review, 2026-12-09](https://aitoolsreview.co.uk/insights/glm-5-4) for the layer-step count and weight availability

Not done: the Ankhdjet paper was read through a summarizing tool, not page by page, and its estimator was not run. The Taalas patent, BitROM and the 3D NAND papers were not read in full.
