// Record which experts a mixture-of-experts model chooses, for every token and layer.
//
//   record [llama.cpp options] -- <text file> <output prefix> <tokens per chunk> [max tokens]
//
// The text is tokenized and cut into chunks. Each chunk is one fresh sequence. Every token is flagged as an output,
// because llama.cpp drops the tokens without output before the experts of the last layer.
// Writes <prefix>.experts.u8 (tokens x layers x used), <prefix>.tokens.i32 and <prefix>.nll.f32 (NaN at chunk ends).
#include "arg.h"
#include "common.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "llama.h"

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

struct trace {
    int layers = 0, used = 0, experts = 0;
    std::vector<std::vector<int32_t>> rows;  // per layer, appended in the order the tokens are computed
};

static void stop_with(const std::string & why) {
    fprintf(stderr, "record: %s\n", why.c_str());
    exit(1);
}

static bool on_tensor(ggml_tensor * t, bool ask, void * user) {
    static const char want[] = "ffn_moe_topk-";
    char * end = t->name;
    const int il = strncmp(t->name, want, sizeof(want) - 1) == 0 ? (int) strtol(t->name + sizeof(want) - 1, &end, 10) : -1;
    if (il < 0 || *end != 0) {  // also skips "ffn_moe_topk-0 (cont)" and the like
        return !ask;            // when asking: not interested; otherwise: go on
    }
    if (ask) {
        return true;
    }
    auto & tr = *(trace *) user;
    if (il >= tr.layers || t->type != GGML_TYPE_I32 || t->ne[0] != tr.used || t->ne[2] != 1 || t->ne[3] != 1) {
        stop_with(std::string("unexpected tensor ") + t->name);
    }
    // a view into the full argsort: rows are ne[1] tokens, nb[1] bytes apart, and only the first ne[0] ids count
    auto & out = tr.rows[il];
    const size_t at = out.size();
    out.resize(at + tr.used * t->ne[1]);
    for (int64_t i = 0; i < t->ne[1]; i++) {
        ggml_backend_tensor_get(t, out.data() + at + i * tr.used, i * t->nb[1], tr.used * sizeof(int32_t));
    }
    return true;
}

template <typename T> static void append(FILE * f, const std::vector<T> & v) {
    if (fwrite(v.data(), sizeof(T), v.size(), f) != v.size() || fflush(f) != 0) {
        stop_with("write failed");
    }
}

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

    // shapes from the file's metadata, not from this program
    char value[64], arch[64];
    auto meta = [&](const std::string & key) {
        if (llama_model_meta_val_str(model, key.c_str(), value, sizeof(value)) < 0) {
            stop_with("no metadata " + key);
        }
        return atoi(value);
    };
    llama_model_meta_val_str(model, "general.architecture", arch, sizeof(arch));
    tr.experts = meta(std::string(arch) + ".expert_count");
    tr.used = meta(std::string(arch) + ".expert_used_count");
    tr.layers = 40;  // checked below: each of them must report every token
    tr.rows.resize(tr.layers);
    if (tr.experts > 256) {
        stop_with("ids do not fit in a byte");
    }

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
        for (auto & rows : tr.rows) {
            rows.clear();
        }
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
        std::vector<uint8_t> out((size_t) chunk * tr.layers * tr.used);
        for (int il = 0; il < tr.layers; il++) {
            if (tr.rows[il].size() != (size_t) chunk * tr.used) {
                stop_with("layer " + std::to_string(il) + " reported " + std::to_string(tr.rows[il].size() / tr.used) + " tokens");
            }
            for (int i = 0; i < chunk; i++) {
                for (int k = 0; k < tr.used; k++) {
                    const int32_t id = tr.rows[il][(size_t) i * tr.used + k];
                    if (id < 0 || id >= tr.experts) {
                        stop_with("expert id out of range");
                    }
                    out[((size_t) i * tr.layers + il) * tr.used + k] = (uint8_t) id;
                }
            }
        }
        append(fe, out);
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
