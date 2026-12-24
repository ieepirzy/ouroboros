// Let a mixture-of-experts model answer questions, and record which experts it chooses for every token it writes.
//
//   write [llama.cpp options] -np <answers at once> -- <questions> <output prefix> <most tokens per answer>
//
// Each line of <questions> is a kind of text, a tab and a question. Every question is a fresh conversation in the chat
// format of Qwen4, with its default reasoning effort. An answer is cut off at the given length. The question itself is
// read, not written, so its choices are not kept. Several answers at once are much faster, because a token then shares
// the weights that every token uses with the others.
// Appends to <prefix><kind>.experts.u8 (tokens x layers x used), .tokens.i32, .lengths.i32 (one per answer) and .txt.
#include "arg.h"
#include "common.h"
#include "llama.h"
#include "sampling.h"
#include "trace.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

template <typename T> static void append_to(const std::string & path, const std::vector<T> & v) {
    FILE * f = fopen(path.c_str(), "ab");
    if (!f) {
        stop_with("cannot write to " + path);
    }
    append(f, v);
    fclose(f);
}

struct answer {
    std::string kind, question;
    common_sampler * sampler = nullptr;
    llama_pos at = 0;            // where the next token goes
    llama_token next = 0;        // sampled, not yet read
    std::vector<llama_token> tokens;
    std::vector<uint8_t> experts;
};

int main(int argc, char ** argv) {
    int split = 1;
    while (split < argc && strcmp(argv[split], "--") != 0) {
        split++;
    }
    if (argc - split != 4) {
        stop_with("usage: write [llama.cpp options] -- <questions> <prefix> <most tokens per answer>");
    }
    const std::string prefix = argv[split + 2];
    const size_t most = atoi(argv[split + 3]);

    std::vector<answer> waiting;  // the last one is next
    std::ifstream in(argv[split + 1]);
    for (std::string line; std::getline(in, line);) {
        const size_t tab = line.find('\t');
        if (tab == std::string::npos) {
            stop_with("no tab in: " + line);
        }
        waiting.emplace_back();
        waiting.back().kind = line.substr(0, tab);
        waiting.back().question = line.substr(tab + 1);
    }
    std::reverse(waiting.begin(), waiting.end());

    common_params params;
    common_init();
    if (!common_params_parse(split, argv, params, LLAMA_EXAMPLE_COMMON)) {
        return 1;
    }
    llama_backend_init();

    trace tr;
    params.cb_eval = on_tensor;
    params.cb_eval_user_data = &tr;
    params.warmup = false;
    params.n_ctx = params.n_parallel * (most + 1024);
    auto init = common_init_from_params(params);
    auto * model = init->model();
    auto * ctx = init->context();
    if (!model || !ctx) {
        stop_with("could not load the model");
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    set_shapes(tr, model);

    llama_batch_ext * batch = llama_batch_ext_init(ctx);
    const auto add = [&](llama_seq_id slot, llama_token token, llama_pos pos) {
        const int32_t idx = llama_batch_ext_add_token(batch, slot, token);
        llama_batch_ext_set_pos(batch, idx, &pos);
        llama_batch_ext_set_output_logits(batch, idx, true);  // see record.cpp
        return idx;
    };
    const auto read = [&]() {
        forget(tr);
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) {
            stop_with("decode failed");
        }
        llama_batch_ext_clear(batch);
    };

    std::vector<answer> slots(params.n_parallel);
    size_t written = 0;
    const auto start = std::chrono::steady_clock::now();
    while (true) {
        // Start and finish answers
        for (size_t slot = 0; slot < slots.size(); slot++) {
            auto & a = slots[slot];
            const bool full = a.tokens.size() == most;
            if (a.sampler && (full || llama_vocab_is_eog(vocab, a.next))) {
                const std::string text = common_detokenize(vocab, a.tokens, true), path = prefix + a.kind;
                const std::string shown = "### " + a.question + "\n<think>" + text + "\n\n";
                append_to(path + ".experts.u8", a.experts);
                append_to(path + ".tokens.i32", a.tokens);
                append_to(path + ".lengths.i32", std::vector<int32_t>{(int32_t) a.tokens.size()});
                append_to(path + ".txt", std::vector<char>(shown.begin(), shown.end()));
                written += a.tokens.size();
                const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
                printf("%-10s %5zu tokens, %s, %s, %.0f s, %.1f tokens/s in all\n", a.kind.c_str(), a.tokens.size(),
                       text.find("</think>") != std::string::npos ? "answered" : "still thinking",
                       full ? "cut off" : "finished", s, written / s);
                fflush(stdout);
                common_sampler_free(a.sampler);
                a = answer();
            }
            if (!a.sampler && !waiting.empty()) {
                a = waiting.back();
                waiting.pop_back();
                const auto asked = common_tokenize(vocab,
                    "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n<|im_start|>user\n" + a.question +
                    "<|im_end|>\n<|im_start|>assistant\n<think>", false, true);
                if ((int) asked.size() > std::min(params.n_batch, 1024)) {
                    stop_with("question too long: " + a.question);
                }
                llama_memory_seq_rm(llama_get_memory(ctx), slot, -1, -1);
                for (const auto token : asked) {
                    add(slot, token, a.at++);
                }
                read();
                a.sampler = common_sampler_init(model, params.sampling);  // the same seed for every question
                a.next = common_sampler_sample(a.sampler, ctx, (int) asked.size() - 1);
                common_sampler_accept(a.sampler, a.next, true);
            }
        }

        // One token for every answer that goes on
        std::vector<answer *> going;
        for (size_t slot = 0; slot < slots.size(); slot++) {
            auto & a = slots[slot];
            if (a.sampler && !llama_vocab_is_eog(vocab, a.next)) {
                add(slot, a.next, a.at++);
                a.tokens.push_back(a.next);
                going.push_back(&a);
            }
        }
        if (going.empty() && waiting.empty()) {
            break;
        }
        if (going.empty()) {
            continue;
        }
        read();
        const auto rows = chosen(tr, going.size());  // one token each, in the order they were added
        const size_t row = tr.layers * tr.used;
        for (size_t i = 0; i < going.size(); i++) {
            auto & a = *going[i];
            a.experts.insert(a.experts.end(), rows.begin() + i * row, rows.begin() + (i + 1) * row);
            a.next = common_sampler_sample(a.sampler, ctx, (int) i);
            common_sampler_accept(a.sampler, a.next, true);
        }
    }
    llama_batch_ext_free(batch);
    return 0;
}
