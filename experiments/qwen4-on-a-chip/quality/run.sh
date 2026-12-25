#!/bin/bash
# Everything on one rented machine: original and Ternii's weights answer the same questions, with thinking on, and their
# predictions are compared on the original's own answers.
#
#   MINUTES=30 AIME=8 MMLU=8 BENCH=1 ./run.sh     a first look, and how fast the machine is
#   MINUTES=240 ./run.sh                          as many rounds of 200 questions as fit
#
# Made for the image ghcr.io/ggml-org/llama.cpp:full-cuda, build b13709, and a GPU with 96 GB. No round starts that would
# not end within MINUTES. The job itself needs a timeout as well, a few minutes more: that is what limits the cost.
# Steps whose result exists are skipped.
set -euo pipefail
cd "$(dirname "$0")"

MINUTES=${MINUTES:?} AIME=${AIME:-60} MMLU=${MMLU:-140} BENCH=${BENCH:-}
AT_ONCE=${AT_ONCE:-32} MOST=${MOST:-30000} CONTEXT=${CONTEXT:-32768}
COMPARED=${COMPARED:-32} COMPARED_TOKENS=${COMPARED_TOKENS:-2048}
APP=${APP:-/app} WORK=${WORK:-/tmp/work} OUT=${OUT:-/tmp/out} WORKERS=${WORKERS:-$(nproc)}
COMMIT=4d2408eae12dd2c937c6ee5d3325f2fcbcd9b009  # of the image, for the headers
export LD_LIBRARY_PATH=$APP:${LD_LIBRARY_PATH:-} BACKENDS=$APP HF_XET_HIGH_PERFORMANCE=1
mkdir -p "$WORK" "$OUT"

say() { echo "== $((SECONDS / 60)):$(printf %02d $((SECONDS % 60))) $*"; }

get() {  # folder, repository, files
    [ -e "$WORK/$1" ] && return
    for attempt in 1 2 3; do
        hf download "$2" --include "$3" --local-dir "$WORK/$1.part" > "$WORK/$1.log" 2>&1 && break
        [ "$attempt" = 3 ] && { tail -5 "$WORK/$1.log"; return 1; }
        sleep 20
    done
    mv "$WORK/$1.part" "$WORK/$1"
    say "have $1, $(du -shL "$WORK/$1" | cut -f1)"
}

model() { find -L "$WORK/$1" -name "*.gguf" | sort | head -1; }  # llama.cpp finds the other parts itself

make_compare() {
    [ -x "$WORK/compare" ] && return
    command -v g++ > /dev/null || { apt-get update -qq; apt-get install -y -qq g++ > /dev/null; }
    local at=https://raw.githubusercontent.com/ggml-org/llama.cpp/$COMMIT
    for h in include/llama.h ggml/include/{ggml,ggml-cpu,ggml-backend,ggml-alloc,ggml-opt,gguf}.h; do
        curl -fsSL --retry 5 --create-dirs -o "$WORK/headers/$(basename $h)" "$at/$h"
    done
    g++ -std=c++17 -O3 -march=native -ffast-math -I"$WORK/headers" compare.cpp -o "$WORK/compare" \
        -L"$APP" -l:libllama.so -l:libggml.so -l:libggml-base.so -pthread
}

server= serving=
stop() { [ -z "$server" ] || { kill "$server" 2> /dev/null; wait "$server" || true; server= serving=; }; }
trap stop EXIT

serve() {  # model
    [ "$serving" != "$1" ] || return 0
    stop
    "$APP/llama-server" -m "$(model "$1")" -ngl 999 -np "$AT_ONCE" -c $((AT_ONCE * CONTEXT)) -b 2048 -ub 2048 \
        --no-context-shift --cache-ram 0 --jinja --port 8080 > "$WORK/server-$1.log" 2>&1 &
    server=$! serving=$1
    for _ in $(seq 300); do
        curl -fs http://127.0.0.1:8080/health > /dev/null && break
        kill -0 $server 2> /dev/null || { tail -30 "$WORK/server-$1.log"; return 1; }
        sleep 1
    done
}

answer() {  # model, seed
    serve "$1"
    say "$1 answers, seed $2"
    python3 ask.py answer "$WORK/questions.jsonl" "$OUT/$1.jsonl" --seed "$2" --at-once "$AT_ONCE" --most "$MOST"
}

round() {  # seed. Every other round starts with the other model, which may still be loaded.
    local start=$SECONDS first=original second=ternii
    [ $(($1 % 2)) = 1 ] || { first=ternii second=original; }
    answer $first "$1"
    answer $second "$1"
    longest=$((SECONDS - start > longest ? SECONDS - start : longest))
    say "round $1 took $(((SECONDS - start) / 60)) minutes"
    python3 ask.py report "$OUT/original.jsonl" "$OUT/ternii.jsonl" | tee "$OUT/report.txt"
}

graft() { [ -e "$WORK/$1" ] || python3 graft.py "$WORK/original" "$(model source)" "$WORK/$1" --workers "$WORKERS" "${@:2}"; }

predictions() {  # models
    stop
    python3 ask.py lines "$OUT/original.jsonl" --answers "$COMPARED" --most "$COMPARED_TOKENS" > "$OUT/lines.txt"
    "$WORK/compare" save "$(model original)" "$OUT/lines.txt" "$WORK/predictions" 2> "$WORK/save.log" \
        || { tail -5 "$WORK/save.log"; return 1; }
    for name in "$@"; do
        [ -n "$(model "$name")" ] || { say "no $name"; continue; }
        printf "%-10s " "$name"
        "$WORK/compare" check "$(model "$name")" "$OUT/lines.txt" "$WORK/predictions" "$OUT/$name.f32" \
            2> "$WORK/check-$name.log" || { echo failed; tail -5 "$WORK/check-$name.log"; }
    done | tee "$OUT/predictions.txt"
    rm "$WORK/predictions"
}

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
get original ggml-org/Qwen4-35B-A3B-GGUF "Qwen4-35B-A3B-Q8_0-*.gguf" & downloads=$!
get source Ternii/Qwen4-35B-A3B-TR2.54-GK-GGUF "*.gguf" & downloads="$downloads $!"
[ -e "$WORK/questions.jsonl" ] || python3 ask.py questions "$WORK/questions.jsonl" --aime "$AIME" --mmlu "$MMLU"
make_compare
for d in $downloads; do wait "$d"; done
graft ternii | tee "$OUT/ternii.log"
say "ready"

if [ -n "$BENCH" ]; then
    "$APP/llama-batched-bench" -m "$(model original)" -ngl 999 -c 65536 -b 2048 -ub 2048 -npp 128 -ntg 128 \
        -npl 16,32,64,128 2> "$WORK/bench.log" | grep "^|" || tail -20 "$WORK/bench.log"
fi

# Yardsticks: everyday files of about 4 and 2 bits.
get q4 ggml-org/Qwen4-35B-A3B-GGUF "Qwen4-35B-A3B-Q4_K_M-*.gguf" & yardsticks=$!
get q2 ggml-org/Qwen4-35B-A3B-GGUF "Qwen4-35B-A3B-Q2_K-*.gguf" & yardsticks="$yardsticks $!"

# The mixes that need rounding are made while the models answer.
(WORKERS=$((WORKERS / 2 + 1)); graft nine --nine; graft mixers --mixers; graft fits --nine --mixers) > "$WORK/mixes.log" 2>&1 &
mixes=$!

longest=0
round 1
for d in $yardsticks; do wait "$d" || true; done
wait $mixes || tail -5 "$WORK/mixes.log"
cp "$WORK/mixes.log" "$OUT/"
predictions ternii nine mixers fits q4 q2
seed=2
while [ $((SECONDS + longest * 11 / 10)) -lt $((MINUTES * 60)) ] && [ "$seed" -le "${ROUNDS:-99}" ]; do
    round $seed
    seed=$((seed + 1))
done
say "done"
