// What record.cpp and write.cpp share: catch the experts that llama.cpp chooses, and write them down.
#pragma once

#include "ggml-backend.h"
#include "ggml.h"
#include "llama.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

struct trace {
    int layers = 0, used = 0, experts = 0;
    std::vector<std::vector<int32_t>> rows;  // per layer, appended in the order the tokens are computed
};

static void stop_with(const std::string & why) {
    fprintf(stderr, "%s\n", why.c_str());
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

// shapes from the file's metadata, not from this program
static void set_shapes(trace & tr, const llama_model * model) {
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
    tr.layers = 40;  // checked in chosen(): each of them must report every token
    tr.rows.resize(tr.layers);
    if (tr.experts > 256) {
        stop_with("ids do not fit in a byte");
    }
}

// The choices of the last n tokens as tokens x layers x used
static std::vector<uint8_t> chosen(const trace & tr, size_t n) {
    std::vector<uint8_t> out(n * tr.layers * tr.used);
    for (int il = 0; il < tr.layers; il++) {
        if (tr.rows[il].size() != n * tr.used) {
            stop_with("layer " + std::to_string(il) + " reported " + std::to_string(tr.rows[il].size() / tr.used) + " tokens");
        }
        for (size_t i = 0; i < n; i++) {
            for (int k = 0; k < tr.used; k++) {
                const int32_t id = tr.rows[il][i * tr.used + k];
                if (id < 0 || id >= tr.experts) {
                    stop_with("expert id out of range");
                }
                out[(i * tr.layers + il) * tr.used + k] = (uint8_t) id;
            }
        }
    }
    return out;
}

static void forget(trace & tr) {
    for (auto & rows : tr.rows) {
        rows.clear();
    }
}
