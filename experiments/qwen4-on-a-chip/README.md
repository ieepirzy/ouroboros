# Experiment: what it takes to put Qwen4-35B-A3B on a chip

Run on 2026-12-24. The target is a [milestone](../../ROADMAP.md#milestone-qwen4-35b-at-10000-tokens-per-second). This is its first budget: how much area, how much time, and what real data says about its experts. Everything before [Two dies, and beyond](#two-dies-and-beyond) is about one die that reads activations one bit at a time.

**The area is an estimate built on layouts, not a layout.** The ROM blocks are [ours](../rom-block/README.md), laid out in ASAP7, a predictive 7 nm library. The data on experts is real.

**Short answers**

- **Two dies should reach 10,000 tokens per second for one conversation**, with blocks that read whole activations and the KV cache in HBM. More experts then cost dies, not speed: 70 B take [three](#two-dies-and-beyond), 280 B ten.
- **The weights fit, the whole chip does not yet.** With every weight in 256-row ROM and 16 experts taking turns on each set of adders, weights take 796 mm² and the state of one conversation 10. A die the size of Taalas HC1 is 815 mm². Attention arithmetic, control, memory interface and margin are not in the 806. [Three changes](#area) would bring it to about 630.
- **The KV cache is in memory chips beside the die.** The die holds what never changes, not what grows with the conversation. This saves 27 mm² and [costs](#the-conversation) 2 to 7% of the speed up to 131,072 tokens, depending on the memory.
- **Sharing adders between experts works, and decides it.** If every expert has its own, the total is 1,887 mm². Blocks with 4, 8 and 16 experts per set are now [laid out](../rom-block/README.md#several-matrices-on-one-set-of-adders).
- **Weights must be about two bits.** The budget uses the formats of a published version of this model that is 5.8 points below the original on average over six benchmarks. With 27 levels for the experts too, they alone would take 1,397 mm².
- **The hottest experts are not hot enough for logic.** On broad text the 8 hottest of 256 do 12 to 15% of the work. In logic they would take 186 mm².
- **Which experts are hot depends on the text.** The 64 hottest per layer on one broad text do 50% of the expert work there, and 43% on the other.
- **Which experts are chosen together is not random, and the chip can use that.** We ran the model and recorded its choices. If experts that are often chosen together get different adders, a layer needs 1.63 turns, not 1.98. It also holds [when the model writes](#when-the-model-writes), with 1.62. That makes [32 experts per set](#which-experts-are-used-together) affordable: 39 mm² less, 4% slower.

## How to run it

```sh
python usage.py          # expert usage, from usage.json
python usage.py --fetch  # read the counters again from Hugging Face, about 2 MB
python together.py       # which experts may share adders, from our recordings
python budget.py         # area, time and energy, one die
python scale.py          # dies for 10,000 tokens/s, and for larger models
pytest test_scale.py test_together.py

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

**Weights.** [T-Qwen4](https://huggingface.co/TernaryNet/T-Qwen4-35B-A3B-GGUF) stores most expert weights as ternary, 18% of them with five levels, and the rest of the model with 27 levels. By its authors' own tests it averages 81.8 over six benchmarks, against 87.6 for the original. Five levels are two ternary digits and 27 are three, so our ternary cell can hold all of it. They expect [transformed inputs](#better-weights), though, which we noticed later.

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
| 1 | 1,666 mm² | 1,887 mm² | −1,072 | 1 |
| 4 | 818 | 1,040 | −225 | 1.06 |
| 8 | 662 | 884 | −69 | 1.23 |
| **16** | **584** | **806** | **9** | **1.63** |
| 32, more than we have laid out | 545 | 767 | 48 | 2.22 |

"Everything" adds 212 mm² for the weights every token uses, and 10 mm² of SRAM for the [state of one conversation](#the-conversation). If two of a token's 8 experts are in the same set, one waits. "Turns" is [measured](#which-experts-are-used-together), with the best sets we found.

What would make room for the rest, from the 806 mm²:

| Lever | Saves | Price |
|---|---|---|
| Leave the less used half of the experts outside the chip | 292 mm² | A token needs 66 to 95 of its 320 experts from there, 48 to 69 MB, if the half is chosen on text [read and written](#when-the-model-writes). They also need hardware that can compute any expert |
| Every expert ternary, none with five levels | 82 mm² | Quality, not measured |
| Nine levels, not 27, for what every token uses | 63 mm² | Quality, not measured |
| 32 experts per set, not 16 | 39 mm² | 4% of the speed |

The last three together bring it to 626 mm² and leave about 190 mm² for the rest of the chip.

## The conversation

What the model has read so far is kept in two forms, and they behave differently:

| | State of linear attention | KV cache of sparse attention |
|---|---|---|
| Layers | 30 | 10 |
| Size | 31 MB, always | 10.6 KB per token, 87 MB at 8,192 tokens |
| A token | reads and rewrites all of it | searches an index, then reads the keys and values of 2,048 tokens in each layer |
| Where it goes | SRAM on the die, 10 mm² | Memory chips beside the die |

**The KV cache goes outside.** It has no fixed size, and on the die it would limit how long a conversation can be. Which 2,048 tokens a layer reads is known only at the last moment, so the layer waits for them. Without that wait the chip does 924 tokens per second:

| Conversation | KV cache | Read per token | Energy per token | 256 bits of LPDDR5X-8533 | One stack of HBM3 |
|---|---|---|---|---|---|
| 8,192 tokens | 0.09 GB | 24 MB | 0.7 mJ | 862 tokens/s | 902 tokens/s |
| 131,072 | 1.4 GB | 63 MB | 2.0 mJ | 862 | 902 |
| 1,048,576, the model's limit | 11 GB | 357 MB | 11 mJ | 766 | 902 |

**The state stays on the die.** Outside it would save 10 mm² and move 63 MB per token. That takes 2.0 mJ, more than the 1.3 mJ of all matrix products together.

These are peak bandwidths, 273 and 819 GB per second, and 3.9 pJ per bit, [NVIDIA's estimate for HBM2](https://doi.org/10.1145/3123939.3124545). The table assumes that the index of a layer is fetched while other layers work. That takes a buffer on the die, 1.3 mm² at 131,072 tokens. It is not in the budget, and neither is the memory interface.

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
- **Logic does not pay here at all.** Weights in ROM take about 1.3 mJ per token, 1.2 W at 920 tokens per second. The experts are 21% of that. The arrays also leak about 1 W at 25 °C, busy or not. Logic saves energy, and this chip is short of area.
- **The split that does pay is ROM or outside memory**, not logic or ROM. It is the first lever above.

## Which experts are used together

Published usage does not say which experts are chosen for the same token, so we ran the model and recorded it, first while it reads: 73,728 tokens, all 40 layers, 8 experts each. Six kinds of text, 12,288 tokens of each: Wikipedia in English, Finnish and Chinese, code, mathematics with solutions, and chat.

Experts that share adders should rarely be chosen together. `together.py` counts, for every two experts of a layer, how many tokens use both. Then it swaps experts between sets as long as that leaves fewer such pairs inside a set. Every expert of a layer has the same shape, so this changes what is in the ROM and nothing else.

Turns per layer, on tokens the sets were not learned from:

| Experts per set | Sets only balanced by use | Sets with few pairs | The same, on a kind of text not learned from |
|---|---|---|---|
| 4 | 1.25 | 1.06 | 1.11 |
| 8 | 1.55 | 1.23 | 1.33 |
| **16** | **1.98** | **1.63** | **1.76** |
| 32 | 2.53 | 2.22 | 2.32 |

- **Choices are far from random, and it pays to know them.** Random co-activation, which this budget assumed before, is right for sets that ignore it: 2.0 at 16 per set. Sets that use it wait a third less.
- **It holds up on new kinds of text, with some loss.** Each kind was left out once. Chinese loses most: 1.82 turns.
- **For one conversation this is 904 → 924 tokens per second**, of 955 without any waiting. At 32 per set it is 890. If the experts of a layer finish one token before the next one starts, the turns limit a chip that serves many conversations, and there the gain would be 22%.
- **There are paths.** The experts of one layer tell 3.4 of the 8 in the next layer. Guessing from overall use gets 0.8. A token also shares 3.8 of its 8 with the token before. Both help a chip that keeps some experts in outside memory.

### When the model writes

A chip would mostly compute text the model writes itself. So it also answered 36 [questions](record/questions.txt), six each about knowledge, code and mathematics, in Finnish and Chinese, and as chat. That gave 63,360 tokens, 80% of them reasoning before the answer.

Turns per layer, on tokens the sets were not learned from:

| Experts per set | Writing, sets from reading | Writing, sets from both | Reading, sets from both |
|---|---|---|---|
| 8 | 1.27 | 1.21 | 1.23 |
| **16** | **1.70** | **1.62** | **1.64** |
| 32 | 2.27 | 2.21 | 2.23 |

- **Sets learned from reading still work.** They need 1.70 turns, where sets balanced only by use need 1.99. The six kinds of questions are between 1.66 and 1.73.
- **Sets learned from both are as good as before on both.** Reading loses 0.01 turns. So the speeds here, which assume 1.63, stand if the chip is made with those.
- **Which experts are popular does change.** The half used most in reading does 74% of the work there, and 64% in writing. If that half were on the die and the rest outside, a token would need 115 experts from outside, not 85. With a half chosen on both it is 95 in reading and 73 in writing.

### The recording

[`record/record.sh`](record/record.sh) downloads the weights and texts, builds the recorder and runs it. Run again from nothing on the same machine, it gave exactly the same choices for the first 1,024 tokens of each text. The answers are drawn at random and we recorded them in several runs, so running it again gives other answers. `python together.py --trace trace.npz` then learns the sets. The whole recording is 42 MB and not in the repository. `together.npz` and `written.npz` have the sets and every 8th token that they were not learned from. [`sources.json`](record/sources.json) lists the texts and their licences.

## Speed

In each layer nine matrix products wait for each other: two that mix the residual branches, attention in and out, two more that mix, the router, and the expert's two. Each takes 256 rows × 8 bits × 1.4 ns = 2.9 µs. The shared blocks of the experts have a shorter clock, 1.16 ns, which makes it 2.4 µs. The expert that every token uses runs beside them on hardware of its own.

- **About 920 tokens per second for one conversation**, with 16 experts per set, counting matrix products only. Waiting for the KV cache takes 2 to 7% of it up to 131,072 tokens. T-Qwen4's authors measured 286 on an RTX PRO 6000. HC1 is reported at 17,000 on a model a quarter the size.
- **Four of the nine are the mixing matrices**, 1% of the weights. With 64 rows they cost 19 mm² more and the chip does about 1,310.
- **Feeding activations one bit at a time costs up to a factor of 8.** Reading them [whole](#two-dies-and-beyond) gets it back. Taalas's patent describes another way, see [related-work](../../docs/related-work.md#taalas).

## Two dies, and beyond

Added on 2026-12-24. The target is now 10,000 tokens per second for one conversation, on two dies, cut between layers 20 and 21. It rests on blocks that [read whole activations](../rom-block/README.md#whole-activations-at-once), which take a product in an eighth to a tenth of the time. `scale.py` picks the depth of the arrays for each kind of matrix so that a token takes 100 µs and the area is smallest.

**Qwen4 fits on two dies with room to spare.** One stack of HBM3 beside each die, weights and state only:

| | |
|---|---|
| Area | 1,152 mm², of the 1,430 that two dies leave after 100 mm² each for the rest |
| Time per token | 64 µs in matrix products, 26 waiting for keys and values, 10 for everything else (a guess) |
| Energy per token | 0.43 mJ in matrix products, about 4 W at full speed, and 0.65 mJ for keys and values |
| Crossing between the dies | once per token, about 16 KB |

- **One layer works at a time.** The next token depends on the last, so one conversation cannot fill the chip. Others can use the idle layers. Memory then limits all of them together to about 78,000 tokens per second with one stack per die.
- **Idle blocks must have their clock off.** Without [a switch](../rom-block/README.md#a-switch-for-the-clock) the waiting blocks would take about 1,600 W, over 300 times what the matrix products need, because most of them would go on reading their weights. With one they take 0.4 W, and leakage up to about 2 W more at 25 °C.
- **A second stack per die is worth its place, four are not.** Two make the wait for keys and values half as long, which leaves 111 mm² more. For a model of this size four gain only 27 beyond that.

**More experts cost area, not speed.** A token uses 8 of them however many there are. With only experts added to Qwen4, and at most 32 on each set of adders:

| Parameters | Dies | Weights and state | Experts per layer |
|---|---|---|---|
| 35 B | 2 | 1,152 mm² | 256 |
| 70 B | 3 | 1,837 mm² | 544 |
| 140 B | 5 | 3,161 mm² | 1,088 |
| 280 B | 10 | 6,081 mm² | 2,304 |

Two dies hold up to about 51 B this way, or 57 B with two stacks each.

**More layers and wider ones cost speed.** Published models grow in every direction. If their full attention read only 2,048 tokens, as Qwen4's does:

| Model | Tokens per second | Dies, 4 stacks each |
|---|---|---|
| Qwen3.5-122B-A10B | 10,000 | 4 |
| Qwen3.5-397B-A17B | 10,000 | 15 |
| Qwen3.8-2.4T-A95B | 5,000 | 92, one layer on each |

They do not have sparse attention, so this is about their size and not about running them. As published, the largest would read 6 GB per token in a conversation of 131,072 tokens, and stay below about 520 tokens per second.

The areas follow a line through the six blocks laid out with whole activations, which gives each of them within 3%. The block with 2,048 inputs and 16 matrices, the shape of two thirds of the expert weights, is the one it makes 2.6% too small.

What this leaves open: turns for other numbers of experts assume that sets learned for them save as much as for Qwen4, above 32 weights per read the clock is a guess, 17 and 18 experts on a set of adders are not laid out, and nor is any block wider than 2,048 inputs. `test_scale.py` checks the shapes against the checkpoint and the names of the models, the turns against a simulation, and the choice of blocks against every combination.

## Better weights

Added on 2026-12-25. Everything above is sized for the 8.9 GB file of T-Qwen4. Its makers measure 81.8 for it, an average of six benchmarks, against 87.6 for the original. The next step is weights that lose less and still fit on two dies at 10,000 tokens per second.

**A mistake first: T-Qwen4's weights would not work on this chip as they are.** They expect inputs that went through sign flips and a Walsh-Hadamard transform, in blocks of 256, 512 or 1,024. The file lists 567 tensors that need it, among them all experts, and TernaryNet's llama.cpp applies it before each product. We had read the shapes and number formats in that file and missed the list. Neither the area nor the time above includes such a transform. Weights made without one avoid the question.

**Published results.** The losses are the publishers' own, each on other benchmarks, so they compare only roughly:

| Weights | Experts | Bits per weight | Against the original |
|---|---|---|---|
| [T-Qwen4, 8.9 GB](https://huggingface.co/TernaryNet/T-Qwen4-35B-A3B-GGUF) | ternary, some with five levels | 2.1 | 81.8, not 87.6 |
| T-Qwen4, 9.8 GB | the same, more with five levels | 2.3 | 83.6, not 87.6 |
| [GSQ-RCO Q3_K_XXS](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) | mostly Q2_K, four levels | 3.0 | 77.0, not 79.4 |
| GSQ-RCO Q3_K | Q2_K and Q3_K, four and eight levels | 3.5 | 79.3, not 79.4 |
| [Ternii TR2.54-GK](https://huggingface.co/Ternii/Qwen4-35B-A3B-TR2.54-GK-GGUF) | nine levels, 27 in 22% | 3.5 in the experts | 84.5, not 85.2, without thinking |

Ternii's is the closest to what this chip computes: whole numbers of nine or 27 levels, one scale per 128 weights, no transform. It was made without retraining. Its loss is within the noise of its tests, but none of them lets the model think first. T-Qwen4's largest loss, 10 points, is on a programming benchmark with room for long answers.

**What fits.** A weight takes one ternary digit for three levels, two for nine and three for 27. T-Qwen4's five levels already need two digits, so nine cost nothing more. Area of weights and state in mm², and dies:

| Experts | Digits per weight | 1 stack per die | 2 stacks | 2 stacks, 32 experts per set |
|---|---|---|---|---|
| T-Qwen4, 8.9 GB | 1.18 | 1,152 on 2 | 1,041 on 2 | 998 on 2 |
| Half at nine levels, half ternary | 1.50 | 1,306 on 2 | 1,194 on 2 | 1,140 on 2 |
| **All at nine levels** | 2.00 | 1,549 on 3 | 1,436 on 3 | **1,362 on 2** |
| Ternii's mix | 2.22 | 1,654 on 3 | 1,541 on 3 | 1,459 on 3 |

What every token uses is counted with 27 levels in all of them. Two dies have room for 1,430 mm². The formula is up to 3% off for single blocks, which is 40 mm² here, so the close cases could go either way.

- **With 16 experts on each set of adders, all expert weights at nine levels just miss two dies**, by 6 mm², if each die has two stacks of memory. With one stack 75% of them can have nine.
- **With 32, all of them fit, and 15% can have 27.** That is close to Ternii's mix, which has 22%. Two such blocks are [laid out](../rom-block/README.md#32-matrices-on-one-set-of-adders), and are as large as the formula says, within 2%.
- **27 or 81 levels for the rest?** 81 would leave only 73% of the experts at nine, with 16 per set and two stacks. T-Qwen4's two files use the same formats for everything but the experts, and the larger one does better. So the experts seem to deserve the area.
- **The mixing matrices are the expensive part of the rest.** They are 1% of the weights, but stand in shallow arrays because four of the nine products that wait for each other are theirs. Each digit more for them alone takes 48 mm². Ternii keeps them at 8 bits, six digits, which would take a third die.

**What to measure first.** Ternii's weights with thinking on, beside the original: how far their predictions are apart on the original's own reasoning, how many answers finish, and how long they are. If they hold up, the next step is the same kind of weights in the mix that fits. This needs a GPU with about 80 GB or more. The [scripts for it](quality/README.md) are ready, and have not run on Qwen4 yet.

The areas are from `scale.py`, the losses from the publishers' pages. The levels of Ternii's file and the list of transformed tensors are from the headers of the two files, read on 2026-12-25.

## Limits

- **T-Qwen4's weights expect transformed inputs**, which nothing here provides. See [Better weights](#better-weights).
- **Scale factors are an estimate**, and the least certain large number here. T-Qwen4 has one per 128 weights. We count 8 bits of ROM and one more running total per neuron for them.
- **Shared blocks hold ternary weights only.** For five and 27 levels the budget repeats them per digit. 32 experts per set continues the trend of 4 to 16 here. For whole activations they are [laid out](../rom-block/README.md#32-matrices-on-one-set-of-adders).
- **Blocks are one layout each, 64 neurons**, in a library no foundry has. Matrices with 256, 4,096 and 8,192 inputs are outside what we have laid out.
- **The power assumes that a block without work has its clock off.** Blocks that read whole activations are laid out with [a switch](../rom-block/README.md#a-switch-for-the-clock) that does it. The one-bit blocks are not. The wires that bring the clock to every block are not counted.
- **The recorded answers are short.** They stop at 2,048 tokens, which cut off 22 of the 36, 16 of them still reasoning.
- **The recorded weights are T-Qwen4's, not the original's**, with sequences of 1,024 tokens. With another publisher's 2-bit weights 81% of the choices were the same, and sets learned from one did as well on the other. That check is not in this repository.
- **Not in the area:** attention arithmetic, softmax, norms, control, wiring between blocks, input and output, spare rows, test logic.
- **Not in the time:** attention itself, moving data between blocks, reading the n-gram table. The KV cache is only in [its own table](#the-conversation).
- SRAM at 24.7 Mib/mm², [WikiChip's estimate](https://fuse.wikichip.org/?p=3398) for TSMC's 7 nm process. The state of linear attention at 16 bits and keys and values at 8 are assumptions, not tested on the model.
- We do not know which version of the model, quantized or not, each usage file was collected on. In every layer of every file the counters add up to 8 experts per token, within 0.4%.
