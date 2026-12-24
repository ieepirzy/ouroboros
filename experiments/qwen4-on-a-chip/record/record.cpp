// Record which experts a mixture-of-experts model chooses, for every token and layer.
//
//   record [llama.cpp options] -- <text file> <output prefix> <tokens per chunk> [max tokens]
//
// The text is tokenized and cut into chunks. Each chunk is one fresh sequence. Every token is flagged as an output,
// because llama.cpp drops the tokens without output before the experts of the last layer.
// Writes <prefix>.experts.u8 (tokens x layers x used), <prefix>.tokens.i32 and <prefix>.nll.f32 (NaN at chunk ends).
#include "arg.h"
#include "common.h"
#include "llama.h"
#include "trace.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

int main(int argc, char ** argv) {
    int split = 1;
    while (split < argc && strcmp(argv[split], "--") != 0) {
        split++;
    }
    if (argc - split < 4) {
        stop_with("usage: record [llama.cpp options] -- <text> <prefix> <tokens per chunk> [max tokens]");
    }
    const std::string text_path = argv[split + 1], prefix = argv[split + 2];
    const int chunk = atoi(argv[split + 3]);
    const int limit = argc - split > 4 ? atoi(argv[split + 4]) : std::numeric_limits<int>::max();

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
    params.n_ctx = chunk;
    auto init = common_init_from_params(params);
    auto * model = init->model();
    auto * ctx = init->context();
    if (!model || !ctx) {
        stop_with("could not load the model");
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);

    set_shapes(tr, model);

    std::ifstream in(text_path, std::ios::binary);
    std::stringstream ss;
    ss << in.rdbuf();
    const std::string text = ss.str();
    if (text.empty()) {
        stop_with("empty text");
    }
    std::vector<llama_token> tokens = common_tokenize(vocab, text, false, true);
    if ((int) tokens.size() > limit) {
        tokens.resize(limit);
    }
    tokens.resize(tokens.size() / chunk * chunk);  // whole chunks only
    printf("%s: %zu bytes, %zu tokens in chunks of %d, %d of %d experts, batch %d, ubatch %d\n", text_path.c_str(),
           text.size(), tokens.size(), chunk, tr.used, tr.experts, params.n_batch, params.n_ubatch);
    fflush(stdout);

    FILE * fe = fopen((prefix + ".experts.u8").c_str(), "wb");
    FILE * ft = fopen((prefix + ".tokens.i32").c_str(), "wb");
    FILE * fn = fopen((prefix + ".nll.f32").c_str(), "wb");
    if (!fe || !ft || !fn) {
        stop_with("cannot write to " + prefix);
    }

    llama_batch_ext * batch = llama_batch_ext_init(ctx);
    double nll_sum = 0;
    size_t nll_n = 0;
    const auto start = std::chrono::steady_clock::now();
    for (size_t c = 0; c < tokens.size(); c += chunk) {
        llama_memory_clear(llama_get_memory(ctx), true);
        forget(tr);
        std::vector<float> nll(chunk, NAN);
        for (int at = 0; at < chunk; at += params.n_batch) {
            const int n = std::min(params.n_batch, chunk - at);
            llama_batch_ext_clear(batch);
            for (int i = 0; i < n; i++) {
                const int32_t idx = llama_batch_ext_add_token(batch, 0, tokens[c + at + i]);
                const llama_pos pos = at + i;
                llama_batch_ext_set_pos(batch, idx, &pos);
                llama_batch_ext_set_output_logits(batch, idx, true);
            }
            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) {
                stop_with("decode failed");
            }
            for (int i = 0; i < n && at + i + 1 < chunk; i++) {
                const float * logits = llama_get_logits_ith(ctx, i);
                float top = logits[0];
                for (int v = 1; v < n_vocab; v++) {
                    top = std::max(top, logits[v]);
                }
                double sum = 0;
                for (int v = 0; v < n_vocab; v++) {
                    sum += expf(logits[v] - top);
                }
                nll[at + i] = (float) (std::log(sum) + top - logits[tokens[c + at + i + 1]]);
                nll_sum += nll[at + i];
                nll_n++;
            }
        }
        append(fe, chosen(tr, chunk));
        append(ft, std::vector<int32_t>(tokens.begin() + c, tokens.begin() + c + chunk));
        append(fn, nll);
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        printf("  %zu tokens, %.0f s, %.1f tokens/s, perplexity so far %.2f\n", c + chunk, s, (c + chunk) / s, std::exp(nll_sum / nll_n));
        fflush(stdout);
    }
    fclose(fe);
    fclose(ft);
    fclose(fn);
    llama_batch_ext_free(batch);
    return 0;
}
