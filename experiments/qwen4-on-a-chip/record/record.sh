#!/bin/bash
# Record which experts Qwen4-35B-A3B chooses, for every token and layer, by running it on this machine without a GPU.
#
#   ./record.sh <work directory> [tokens per text]
#
# Downloads about 20 GB and needs about as much disk, cmake, ninja, g++ and Python with numpy. The model takes 5.3 GB of
# memory, and 8 GB more for weights it can read again from disk. 4 cores did 24 to 33 tokens per second, so the default
# of 12,288 tokens for each of the six texts takes about 45 minutes. Then the model answers questions.txt itself, which
# is slower. Writes <work directory>/trace.npz.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
tokens=${2:-12288} chunk=1024
mkdir -p "$1/raw" && cd "$1"

# Weights: ternary for most experts, the file ../budget.py takes its formats from. The n-gram table comes from another
# publisher, because 4 bits per parameter are half the download.
model=T-Qwen4-35B-A3B-8.9GB-00001-of-00002.gguf
table=Qwen4-35B-A3B-engram-IQ4_NL.gguf_file
hub=https://huggingface.co
fetch() {  # <url> <sha256>
  local file=${1##*/}
  until curl -sSL --fail -C - -o "$file" "$1" || [ $((tries += 1)) -gt 8 ]; do sleep 5; done
  echo "$2  $file" | sha256sum -c
}
tries=0
[ -f $model ] || fetch $hub/TernaryNet/T-Qwen4-35B-A3B-GGUF/resolve/2ddd011079b8c2beb3269f6e5a9dc698cf972856/$model \
  14bb9f07d171db6ae2983e81f4b262194f87594a486b5092d62fbcb2ec6a60bc
[ -f $table ] || fetch $hub/unsloth/Qwen4-35B-A3B-GGUF/resolve/3260a77d6f04ad2a5b227b1915b6a1d148140fad/engram/$table \
  da740466adc6ca45106b7bb1612a6f47be3c0079364be382c299aa001287ba2b

# Official llama.cpp cannot load these weights, so this builds the fork of their publisher. One line is changed: weights
# that -ot leaves on the CPU stay memory-mapped, not copied into another layout. It saves 4 GB of memory.
if [ ! -x bin/record ]; then
  git init -q llama && git -C llama fetch -q --depth 1 https://github.com/TernaryNet/llama.cpp \
    05390988ca02784af6a4b252f19313c97701fc9d && git -C llama checkout -q FETCH_HEAD
  line='if (overrides->buft == ggml_backend_cpu_buffer_type())'
  [ "$(grep -cF "$line" llama/src/llama-model-loader.cpp)" = 1 ]
  sed -i "s/$line/if (false)/" llama/src/llama-model-loader.cpp
  cmake -S llama -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DBUILD_SHARED_LIBS=ON \
    -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_APP=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
    -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_OPENSSL=OFF > cmake.log
  ninja -C build llama llama-common > ninja.log
  mkdir -p bin
  for program in write record; do
    g++ -O3 -march=native -std=c++17 -Illama/include -Illama/ggml/include -Illama/common -Illama/vendor \
      -o bin/$program "$here/$program.cpp" -Lbuild/bin -lllama-common -lllama -lggml -lggml-base \
      -Wl,-rpath,"$PWD/build/bin"
  done
fi

[ -d texts ] || python "$here/texts.py" texts
options=(-m $model --ple $table -ngl 0 --fit off -b 512 -ub 512 -ot 'blk\.(1[2-9]|2[0-9]|3[0-9])\..*_exps=CPU')
kinds="english code math finnish chat chinese"
for kind in $kinds; do
  bin/record "${options[@]}" -- texts/$kind.txt raw/$kind $chunk "$tokens" 2> raw/$kind.log | tee raw/$kind.out
done

# The model's own answers, sampled as its publisher recommends. write appends, so an earlier run must go first.
rm -rf written && mkdir written
bin/write "${options[@]}" -np 12 --temp 1 --top-k 20 --top-p 0.95 --min-p 0 --seed 1 \
  -- "$here/questions.txt" written/ 2048 2> written/log | tee written/out
python "$here/pack.py" raw written trace.npz $chunk $kinds
