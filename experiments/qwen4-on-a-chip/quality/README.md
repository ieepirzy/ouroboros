# How much do nine-level weights lose?

[Ternii's weights](https://huggingface.co/Ternii/Qwen4-35B-A3B-TR2.54-GK-GGUF) are the closest published ones to what [our Qwen4 chip](../README.md#better-weights) computes. Their makers tested them without thinking. This asks them and the original the same questions with thinking on.

**Results: none yet.** The scripts are tested on a tiny model, not on Qwen4.

- **Same program, same settings, other weights.** Ternii's weights are whole numbers times a scale per 128 weights. The 8-bit format of llama.cpp holds them exactly, so `graft.py` writes them into the 8-bit file of the original. Both run on the same unmodified llama.cpp. The n-gram table and the mixing matrices stay the original's.
- **Questions with one right answer.** `ask.py` takes the 60 of AIME 2025 and 2026, and 140 from all subjects of MMLU-Pro. It counts right answers, answers that finish within 30,000 tokens, and their length. Several rounds with other random seeds narrow the range.
- **Predictions on the same text.** `compare.cpp` lets each model read answers that the original wrote, and measures how far its predictions are from the original's. This needs far fewer tokens than counting right answers, so it can also rank mixes nobody has published.

Ternii's mix does not fit on two dies. What the chip has room for has nine levels in all expert weights and 27 in the mixing matrices. `graft.py --nine --mixers` rounds those from the original without any calibration, so it shows the worst case.

```sh
pytest                                      # needs numpy
MINUTES=30 AIME=8 MMLU=8 BENCH=1 ./run.sh   # a first look
MINUTES=240 ./run.sh                        # as many rounds as fit
```

`run.sh` needs a GPU with 96 GB, 475 GB of disk and the image `ghcr.io/ggml-org/llama.cpp:full-cuda` of build b13709.
