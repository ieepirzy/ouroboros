# Experiment: what it takes to put Qwen4-35B-A3B on one chip

Run on 2026-12-24. The target is a [milestone](../../ROADMAP.md#milestone-qwen4-35b-on-one-chip). This is its first budget: how much area, how much time, and what real usage data says about its experts.

**The area is an estimate built on layouts, not a layout.** The ROM blocks are [ours](../rom-block/README.md), laid out in ASAP7, a predictive 7 nm library. The usage data is real.

**Short answers**

- **It is 18 mm² too large, before the rest of the chip.** With every weight in 256-row ROM and 16 experts taking turns on each set of adders, weights and one conversation take 833 mm². A die the size of Taalas HC1 is 815 mm². Attention arithmetic, control, memory interface and margin are not in the 833. [Three changes](#area) would bring it to about 650.
- **Sharing adders between experts works, and decides it.** If every expert has its own, the total is 1,914 mm². Blocks with 4, 8 and 16 experts per set are now [laid out](../rom-block/README.md#several-matrices-on-one-set-of-adders). Before that, this budget said 810 mm².
- **Weights must be about two bits.** The budget uses the formats of a published version of this model that is 5.8 points below the original on average over six benchmarks. With 27 levels for the experts too, they alone would take 1,397 mm².
- **The hottest experts are not hot enough for logic.** On broad text the 8 hottest of 256 do 12 to 15% of the work. In logic they would take 186 mm².
- **Which experts are hot depends on the text.** The 64 hottest per layer on one broad text do 50% of the expert work there, and 43% on the other.

## How to run it

```sh
python usage.py          # expert usage, from usage.json
python usage.py --fetch  # read the counters again from Hugging Face, about 2 MB
python budget.py         # area, time and energy

# the two layouts in the shapes of an expert, about 3 minutes each; setup as in ../rom-block, shared blocks there too
cd ../rom-block
python block.py --rows 256 --inputs 512 --utilization 88 --period-ns 1.4 --max-layer M9
python block.py --rows 256 --inputs 2048 --utilization 88 --period-ns 1.4 --max-layer M9
```

## The model

[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B): 40 layers, each with 256 experts of which a token uses 8. Counted from the tensor list of the checkpoint:

| Part | Weights | Used by a token | Where it goes |
|---|---|---|---|
| Routed experts | 32.2 B | 1.0 B | ROM, shared adders |
| Everything else in the layers, and the output head | 2.3 B | 2.3 B | ROM, own adders |
| Token embedding | 0.5 B | one row | Memory outside the chip |
| n-gram table | 20.5 B | 16 short rows | Memory outside the chip |
| Draft head, vision encoder | 1.3 B | optional | Left out |

`budget.py` stops if its shapes do not add up to the checkpoint's 56,823,261,808 parameters.

**Weights.** [T-Qwen4](https://huggingface.co/TernaryNet/T-Qwen4-35B-A3B-GGUF) stores most expert weights as ternary, 18% of them with five levels, and the rest of the model with 27 levels. By its authors' own tests it averages 81.8 over six benchmarks, against 87.6 for the original. Five levels are two ternary digits and 27 are three, so our ternary cell can hold all of it.

## Area

A block's area per weight depends on its shape. An expert has a matrix with 2,048 inputs and one with 512, and the running totals of a neuron cost the same for both. Laid out, 256 rows, whole blocks:

| Inputs | µm² per weight | Clock |
|---|---|---|
| 512 | 0.0453 | 1.05 ns |
| 2,048 | 0.0233 | 1.39 ns |
| 2,560 (from [rom-block](../rom-block/README.md)) | 0.0217 | 1.40 ns |

So the 0.0217 of the widest block does not carry over to the whole model. A straight line, 15.1 + 1.10 × (weights read per clock) µm² per neuron outside the arrays, gives all three within 1%. The budget uses it for every matrix.

Where experts share adders, that part is divided among them, and merging their bit lines adds 0.29 + 0.27 × (experts) µm² for every weight read per clock. The two numbers are fitted to [six layouts](../rom-block/README.md#several-matrices-on-one-set-of-adders) with 4, 8 and 16 experts, and give each within 3%.

| Experts per set of adders | Experts | Everything | Left of 815 mm² | Turns per layer |
|---|---|---|---|---|
| 1 | 1,666 mm² | 1,914 mm² | −1,099 | 1 |
| 4 | 818 | 1,067 | −252 | 1.25 |
| 8 | 662 | 911 | −96 | 1.6 |
| **16** | **584** | **833** | **−18** | **2.0** |
| 32, more than we have laid out | 545 | 794 | 21 | 2.5 |

"Everything" adds 212 mm² for the weights every token uses, and 36 mm² of SRAM for one conversation of 8,192 tokens. If two of a token's 8 experts are in the same group, one waits. "Turns" is how often that happens on broad text, if which experts are chosen together is random.

What would make room, from the 833 mm²:

| Lever | Saves | Price |
|---|---|---|
| Leave the less used half of the experts outside the chip | 292 mm² | On broad text a token needs 66 to 77 of its 320 experts from there, about 50 MB. They also need hardware that can compute any expert |
| Every expert ternary, none with five levels | 82 mm² | Quality, not measured |
| Nine levels, not 27, for what every token uses | 63 mm² | Quality, not measured |
| Keep the conversation outside the chip | 36 mm² | A fast memory interface |

The last three together leave about 160 mm² for the rest of the chip.

## Which experts are used

People who quantize models publish the statistics llama.cpp collected while the model read a calibration text. They include how many tokens each expert processed, so usage can be read without running the model. Five such files, by who published them. We have not seen the texts:

| Text | Tokens | Hottest 8 | Hottest 64 | Hottest 128 | Never used, of 10,240 |
|---|---|---|---|---|---|
| unsloth | 380,928 | 12% | 50% | 76% | 0 |
| bartowski | 278,010 | 15% | 55% | 79% | 5 |
| mradermacher | 163,328 | 33% | 78% | 92% | 46 |
| zhangyubin, `corpus_all` | 163,840 | 47% | 92% | 99% | 673 |
| zhangyubin, `corpus_all_v2` | 121,344 | 25% | 75% | 92% | 190 |
| If all were equal | | 3% | 25% | 50% | |

Share of all expert uses that goes to the hottest experts of each layer. Now choose the hottest 64 on one text and use them on another:

| Chosen on | unsloth | bartowski | mradermacher | `corpus_all` | `corpus_all_v2` |
|---|---|---|---|---|---|
| unsloth | **50%** | 43% | 59% | 79% | 52% |
| bartowski | 38% | **55%** | 37% | 37% | 27% |

- **Usage is uneven everywhere, and how uneven depends on the text.** The hottest 8 do between 12 and 47% of the work.
- **A chip built for one kind of text could use this. A general one gains little.** [expert-placement](../expert-placement/README.md) came to the same conclusion with made-up usage.
- **Logic does not pay here at all.** Weights in ROM take about 1.3 mJ per token, 1.2 W at 900 tokens per second. The experts are 21% of that. The arrays also leak about 1 W at 25 °C, busy or not. Logic saves energy, and this chip is short of area.
- **The split that does pay is ROM or outside memory**, not logic or ROM. It is the first lever above.

**Which experts are used together is not in this data.** It bounds what knowing it can bring: with 16 experts per set, waiting costs 5% of the speed of one conversation. Perfect grouping could win that back, and a grouping blind to real patterns could lose more. A chip that serves many conversations at once would feel it more, because the adders of the experts become the bottleneck.

## Speed

In each layer nine matrix products wait for each other: two that mix the residual branches, attention in and out, two more that mix, the router, and the expert's two. Each takes 256 rows × 8 bits × 1.4 ns = 2.9 µs. The shared blocks of the experts have a shorter clock, 1.16 ns, which makes it 2.4 µs. The expert that every token uses runs beside them on hardware of its own.

- **About 900 tokens per second for one conversation**, counting matrix products only. T-Qwen4's authors measured 286 on an RTX PRO 6000. HC1 is reported at 17,000 on a model a quarter the size.
- **Four of the nine are the mixing matrices**, 1% of the weights. With 64 rows they cost 19 mm² more and the chip does about 1,270.
- **Feeding activations one bit at a time costs up to a factor of 8.** Taalas's patent describes a way around it, see [related-work](../../docs/related-work.md#taalas).

## Limits

- **Scale factors are an estimate**, and the least certain large number here. T-Qwen4 has one per 128 weights. We count 8 bits of ROM and one more running total per neuron for them.
- **Shared blocks hold ternary weights only.** For five and 27 levels the budget repeats them per digit. 32 experts per set continues the trend of 4 to 16.
- **Blocks are one layout each, 64 neurons**, in a library no foundry has. Matrices with 256, 4,096 and 8,192 inputs are outside what we have laid out.
- **The power assumes that a block without work has its clock off.** The blocks we laid out have no switch for that yet. If all of them ran, the registers of the expert blocks alone would take up to about 100 W.
- **Not in the area:** attention arithmetic, softmax, norms, control, wiring between blocks, input and output, spare rows, test logic.
- **Not in the time:** attention itself, moving data between blocks, reading outside memory.
- SRAM at 24.7 Mib/mm², [WikiChip's estimate](https://fuse.wikichip.org/?p=3398) for TSMC's 7 nm process. The state of linear attention at 16 bits and keys and values at 8 are assumptions.
- We do not know which version of the model, quantized or not, each usage file was collected on. In every layer of every file the counters add up to 8 experts per token, within 0.4%.
