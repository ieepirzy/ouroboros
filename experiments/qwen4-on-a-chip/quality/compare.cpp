// How far the predictions of a model are from the original's, on answers that the original wrote.
//
//   compare save  <model.gguf> <answers> <predictions>          keep what the original predicts
//   compare check <model.gguf> <answers> <predictions> <out>    compare another model with that
//
// Each line of <answers> is the length of the question in tokens, then the tokens of question and answer. Only the
// tokens of the answer count. <predictions> takes 2 bytes for every entry of the vocabulary and token, about 0.5 MB per
// token of Qwen4. <out> gets four 32-bit floats per token: the Kullback-Leibler divergence from the original in nats,
// 1 if both think the same token the likeliest, and the negative log-likelihood of the token in the original and here.
#include "ggml-backend.h"
#include "ggml.h"
#include "llama.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

static const int BATCH = 512;

[[noreturn]] static void stop_with(const std::string & why) {
    fprintf(stderr, "%s\n", why.c_str());
    exit(1);
}

static void log_softmax(float * x, int n) {
    float top = x[0];
    for (int i = 1; i < n; i++) {
        top = x[i] > top ? x[i] : top;
    }
    double sum = 0;
    for (int i = 0; i < n; i++) {
        sum += expf(x[i] - top);
    }
    const float off = top + (float) log(sum);
    for (int i = 0; i < n; i++) {
        x[i] -= off;
    }
}

int main(int argc, char ** argv) {
    const bool save = argc == 5 && strcmp(argv[1], "save") == 0;
    if (!save && !(argc == 6 && strcmp(argv[1], "check") == 0)) {
        stop_with("usage: compare save <model> <answers> <predictions> | check <model> <answers> <predictions> <out>");
    }
    if (const char * path = getenv("BACKENDS")) {
        ggml_backend_load_all_from_path(path);
    } else {
        ggml_backend_load_all();
    }
    auto model_params = llama_model_default_params();
    model_params.n_gpu_layers = 999;
    llama_model * model = llama_model_load_from_file(argv[2], model_params);
    if (!model) {
        stop_with("could not load the model");
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);

    std::vector<std::vector<llama_token>> answers;
    std::vector<size_t> asked;
    std::ifstream in(argv[3]);
    size_t longest = 0;
    for (std::string line; std::getline(in, line);) {
        std::istringstream words(line);
        size_t question;
        words >> question;
        asked.push_back(question);
        answers.emplace_back();
        for (llama_token t; words >> t;) {
            if (t < 0 || t >= n_vocab) {
                stop_with("a token is outside the vocabulary");
            }
            answers.back().push_back(t);
        }
        if (question < 1 || question >= answers.back().size()) {
            stop_with("an answer is empty");
        }
        longest = std::max(longest, answers.back().size());
    }
    if (answers.empty()) {
        stop_with("no answers");
    }

    auto params = llama_context_default_params();
    params.n_ctx = longest + BATCH;
    params.n_batch = params.n_ubatch = BATCH;
    llama_context * ctx = llama_init_from_model(model, params);
    if (!ctx) {
        stop_with("could not make a context");
    }
    llama_batch_ext * batch = llama_batch_ext_init(ctx);
    FILE * kept = fopen(argv[4], save ? "wb" : "rb");
    FILE * out = save ? nullptr : fopen(argv[5], "wb");
    if (!kept || (!save && !out)) {
        stop_with("cannot open a file");
    }

    const int workers = std::max(1u, std::thread::hardware_concurrency());
    std::vector<ggml_fp16_t> half((size_t) BATCH * n_vocab);
    double divergence = 0, same = 0, theirs = 0, ours = 0;
    size_t tokens = 0;
    for (size_t a = 0; a < answers.size(); a++) {
        const auto & answer = answers[a];
        llama_memory_clear(llama_get_memory(ctx), true);
        for (size_t start = 0; start + 1 < answer.size(); start += BATCH) {
            const size_t end = std::min(start + BATCH, answer.size() - 1);  // nothing follows the last token
            llama_batch_ext_clear(batch);
            std::vector<int32_t> rows;
            std::vector<llama_token> next;
            for (size_t i = start; i < end; i++) {
                const int32_t idx = llama_batch_ext_add_token(batch, 0, answer[i]);
                const llama_pos pos = i;
                llama_batch_ext_set_pos(batch, idx, &pos);
                const bool counts = i + 1 >= asked[a];
                llama_batch_ext_set_output_logits(batch, idx, counts);
                if (counts) {
                    rows.push_back(idx);
                    next.push_back(answer[i + 1]);
                }
            }
            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) {
                stop_with("decode failed");
            }
            if (rows.empty()) {
                continue;
            }
            if (!save && fread(half.data(), sizeof(ggml_fp16_t) * n_vocab, rows.size(), kept) != rows.size()) {
                stop_with("too few predictions kept, or another vocabulary");
            }
            std::vector<float *> logits;
            for (const int32_t row : rows) {
                logits.push_back(llama_get_logits_ith(ctx, row));
            }
            std::vector<float> result(rows.size() * 4);
            std::vector<std::thread> threads;
            for (int w = 0; w < workers; w++) {
                threads.emplace_back([&, w]() {
                    std::vector<float> p(n_vocab);
                    for (size_t r = w; r < rows.size(); r += workers) {
                        float * q = logits[r];
                        ggml_fp16_t * keep = half.data() + r * n_vocab;
                        log_softmax(q, n_vocab);
                        if (save) {
                            ggml_fp32_to_fp16_row(q, keep, n_vocab);
                            result[4 * r + 2] = result[4 * r + 3] = -q[next[r]];
                            continue;
                        }
                        ggml_fp16_to_fp32_row(keep, p.data(), n_vocab);
                        log_softmax(p.data(), n_vocab);  // 16 bits do not add up to exactly 1
                        double sum = 0;
                        int top_p = 0, top_q = 0;
                        for (int i = 0; i < n_vocab; i++) {
                            sum += exp((double) p[i]) * ((double) p[i] - q[i]);
                            top_p = p[i] > p[top_p] ? i : top_p;
                            top_q = q[i] > q[top_q] ? i : top_q;
                        }
                        result[4 * r] = sum;
                        result[4 * r + 1] = top_p == top_q;
                        result[4 * r + 2] = -p[next[r]];
                        result[4 * r + 3] = -q[next[r]];
                    }
                });
            }
            for (auto & t : threads) {
                t.join();
            }
            if (save) {
                if (fwrite(half.data(), sizeof(ggml_fp16_t) * n_vocab, rows.size(), kept) != rows.size()) {
                    stop_with("the disk is full");
                }
            } else {
                fwrite(result.data(), sizeof(float), result.size(), out);
            }
            for (size_t r = 0; r < rows.size(); r++) {
                divergence += result[4 * r];
                same += result[4 * r + 1];
                theirs += result[4 * r + 2];
                ours += result[4 * r + 3];
            }
            tokens += rows.size();
        }
    }
    if (fclose(kept) != 0 || (out && fclose(out) != 0)) {
        stop_with("the disk is full");
    }
    if (save) {
        printf("%zu answers, %zu tokens, negative log-likelihood %.4f\n", answers.size(), tokens, ours / tokens);
    } else {
        printf("%zu answers, %zu tokens, KL %.4f, same likeliest token %.4f, negative log-likelihood %.4f, original %.4f\n",
               answers.size(), tokens, divergence / tokens, same / tokens, ours / tokens, theirs / tokens);
    }
    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    return 0;
}
