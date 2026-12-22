#include "common.h"
#include "speculative.h"
#include "llama.h"
#include "llama-ext.h"
#include "policy.hpp"
#include "argmax.hpp"
#include "tiny_draft.hpp"
#include "tiny_draft_v3.hpp"
#include <charconv>
#include <optional>
#include <ggml-vulkan.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <fstream>
#include <iostream>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <vector>

extern char **environ;

static uint64_t fnv1a_bytes(const void *data, size_t len, uint64_t h=14695981039346656037ull){
    const auto *p=static_cast<const uint8_t*>(data);
    for(size_t i=0;i<len;++i){ h^=uint64_t(p[i]); h*=1099511628211ull; }
    return h;
}
static int rd_sys_int(const std::string &path){
    int v=-1; std::ifstream f(path); if(f) f>>v; return v;
}
static std::string rd_sys_str(const std::string &path){
    std::string s; std::ifstream f(path); if(f) std::getline(f, s); return s;
}
static uint64_t rd_mem_kb(const char *key){
    std::ifstream f("/proc/meminfo"); std::string k; uint64_t v=0; std::string u;
    while(f>>k>>v>>u){ if(k==key) return v; }
    return 0;
}

struct TelemetryPaths {
    std::string drm_gt;
    std::string pkg_temp;
    std::string fan_rpm;
    std::string pl1_uw = "/sys/class/powercap/intel-rapl:0/constraint_0_power_limit_uw";
    std::string pl2_uw = "/sys/class/powercap/intel-rapl:0/constraint_1_power_limit_uw";
};

static TelemetryPaths discover_telemetry(){
    TelemetryPaths tp;
    if(DIR *d = opendir("/sys/class/drm")){
        while(auto *e = readdir(d)){
            if(std::strncmp(e->d_name, "card", 4)!=0 || std::strchr(e->d_name, '-')) continue;
            std::string base = std::string("/sys/class/drm/") + e->d_name;
            if(rd_sys_str(base + "/device/vendor") == "0x8086"){
                struct stat st{};
                std::string gt = base + "/gt/gt0";
                if(stat((gt + "/rps_act_freq_mhz").c_str(), &st)==0){ tp.drm_gt = gt; break; }
            }
        }
        closedir(d);
    }
    if(DIR *d = opendir("/sys/class/hwmon")){
        while(auto *e = readdir(d)){
            if(e->d_name[0]=='.') continue;
            std::string base = std::string("/sys/class/hwmon/") + e->d_name;
            std::string name = rd_sys_str(base + "/name");
            if(name == "coretemp"){
                for(int i=1;i<=12;++i){
                    std::string lbl = rd_sys_str(base + "/temp" + std::to_string(i) + "_label");
                    if(lbl.find("Package id 0") != std::string::npos){
                        tp.pkg_temp = base + "/temp" + std::to_string(i) + "_input";
                        break;
                    }
                }
            } else if(name == "hp_ec_fan"){
                struct stat st{};
                if(stat((base + "/fan1_input").c_str(), &st)==0) tp.fan_rpm = base + "/fan1_input";
            }
        }
        closedir(d);
    }
    return tp;
}

struct TelemetrySnap {
    int pkg_c = -1, fan = -1, gt_act = -1, gt_cur = -1;
    int th_pl1 = -1, th_pl2 = -1, th_therm = -1, th_prochot = -1;
    int pl1_w = -1, pl2_w = -1;
    uint64_t mem_avail_mb = 0, swap_used_mb = 0;
};

static TelemetrySnap sample_telemetry(const TelemetryPaths &tp){
    TelemetrySnap s;
    if(!tp.pkg_temp.empty()){ int v = rd_sys_int(tp.pkg_temp); s.pkg_c = v > 1000 ? v/1000 : v; }
    if(!tp.fan_rpm.empty()) s.fan = rd_sys_int(tp.fan_rpm);
    if(!tp.drm_gt.empty()){
        s.gt_act = rd_sys_int(tp.drm_gt + "/rps_act_freq_mhz");
        s.gt_cur = rd_sys_int(tp.drm_gt + "/rps_cur_freq_mhz");
        s.th_pl1 = rd_sys_int(tp.drm_gt + "/throttle_reason_pl1");
        s.th_pl2 = rd_sys_int(tp.drm_gt + "/throttle_reason_pl2");
        s.th_therm = rd_sys_int(tp.drm_gt + "/throttle_reason_thermal");
        s.th_prochot = rd_sys_int(tp.drm_gt + "/throttle_reason_prochot");
    }
    int p1 = rd_sys_int(tp.pl1_uw); if(p1 > 0) s.pl1_w = p1 / 1000000;
    int p2 = rd_sys_int(tp.pl2_uw); if(p2 > 0) s.pl2_w = p2 / 1000000;
    s.mem_avail_mb = rd_mem_kb("MemAvailable:") / 1024;
    s.swap_used_mb = (rd_mem_kb("SwapTotal:") - rd_mem_kb("SwapFree:")) / 1024;
    return s;
}

static int32_t cpu_argmax(const float *logits, int32_t n, int &nonfinite){
    return slingshot::cpu_argmax(logits, n, nonfinite);
}
static double ms_since(std::chrono::steady_clock::time_point t0){
    return std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t0).count();
}
struct LoadProgress {
    const char *label;
    double est_bytes;
    int last_pct = -10;
    bool has_prev = false;
    bool mem_checked = false;
    bool paced_logged = false;
    float prev_progress = 0.0f;
    std::chrono::steady_clock::time_point last_mem_check{};
    std::chrono::steady_clock::time_point prev_time{};
    uint64_t mem_free_mb = 0;
};
static bool load_progress_cb(float progress, void *user_data){
    auto *st = static_cast<LoadProgress *>(user_data);
    const auto now = std::chrono::steady_clock::now();
    constexpr uint64_t kPaceMemFreeMb = 3072;
    constexpr double kMaxBytesPerSec = 600.0 * 1024.0 * 1024.0;
    constexpr double kMaxDelayMs = 500.0;
    constexpr double kMemCheckIntervalMs = 50.0;

    if(!st->mem_checked ||
       std::chrono::duration<double, std::milli>(now - st->last_mem_check).count() >= kMemCheckIntervalMs){
        st->mem_free_mb = rd_mem_kb("MemFree:") / 1024;
        st->last_mem_check = now;
        st->mem_checked = true;
    }

    if(st->has_prev && progress > st->prev_progress && st->mem_free_mb < kPaceMemFreeMb){
        const double delta = double(progress - st->prev_progress);
        const double elapsed_ms = std::chrono::duration<double, std::milli>(now - st->prev_time).count();
        const double min_ms = (delta * st->est_bytes / kMaxBytesPerSec) * 1000.0;
        if(min_ms > elapsed_ms){
            const double delay_ms = std::min(min_ms - elapsed_ms, kMaxDelayMs);
            if(!st->paced_logged){
                st->paced_logged = true;
                std::fprintf(stderr, "DF2_LOAD_PACE model=%s mem_free_mb=%llu pct=%d delay_ms=%.1f\n",
                    st->label, (unsigned long long)st->mem_free_mb,
                    std::clamp(int(progress * 100.0f), 0, 100), delay_ms);
                std::fflush(stderr);
            }
            std::this_thread::sleep_for(std::chrono::microseconds(int64_t(delay_ms * 1000.0)));
        }
    }

    if(!st->has_prev || progress > st->prev_progress){
        st->prev_progress = progress;
        st->prev_time = std::chrono::steady_clock::now();
        st->has_prev = true;
    }

    int pct = std::clamp(int(progress * 100.0f), 0, 100);
    int step = (pct / 10) * 10;
    if(step >= st->last_pct + 10 || (pct == 100 && st->last_pct < 100)){
        st->last_pct = step;
        std::fprintf(stderr, "DF2_LOAD model=%s pct=%d\n", st->label, step);
        std::fflush(stderr);
    }
    return true;
}

int main(int argc, char **argv) try {
    if(argc != 10){
        throw std::runtime_error("usage: xe_chat backend shard1 shard2 shard3 ple draft_gguf prompt_file count max_draft");
    }
    const char *backend_dir = argv[1];
    const char *files[] = {argv[2], argv[3], argv[4], argv[5]};
    const char *draft_path = argv[6];
    const char *prompt_path = argv[7];
    const int count = std::stoi(argv[8]);
    const int max_draft = std::stoi(argv[9]);

    int max_ctx = 4096;
    if(const char *cs = std::getenv("DEEP_CTX")) max_ctx = std::max(1024, std::atoi(cs));
    int chunk = 128;
    if(const char *cs = std::getenv("DEEP_CHUNK")) chunk = std::max(1, std::min(512, std::atoi(cs)));
    const bool strict = std::getenv("DEEP_STRICT") != nullptr;
    const bool token_ids = std::getenv("DEEP_TOKEN_IDS") != nullptr;
    const bool adaptive = std::getenv("SLINGSHOT_ADAPTIVE") != nullptr;
    const bool no_draft = max_draft == 0;
    const bool serial_diag = std::getenv("DEEP_SERIAL_DIAG") != nullptr;
    const char *tiny_draft_env = std::getenv("SLINGSHOT_TINY_DRAFT");
    const char *min_prob_env = std::getenv("SLINGSHOT_MIN_PROB");
    const bool use_tiny = tiny_draft_env != nullptr;
    if (use_tiny && !*tiny_draft_env)
        throw std::runtime_error("SLINGSHOT_TINY_DRAFT must be non-empty");
    if (!use_tiny && min_prob_env != nullptr)
        throw std::runtime_error("SLINGSHOT_MIN_PROB requires SLINGSHOT_TINY_DRAFT");
    float tiny_min_prob = 0.65f;
    if (use_tiny && min_prob_env != nullptr) {
        if (!*min_prob_env)
            throw std::runtime_error("SLINGSHOT_MIN_PROB must be non-empty");
        char *end = nullptr;
        const float parsed = std::strtof(min_prob_env, &end);
        if (end == min_prob_env || *end != '\0' || !std::isfinite(parsed) || parsed < 0.0f || parsed > 1.0f)
            throw std::runtime_error("SLINGSHOT_MIN_PROB must be finite and in [0, 1]");
        tiny_min_prob = parsed;
    }
    if (count < 1 || count > 22528 || max_draft < 0 || max_draft > 7 ||
        max_ctx > 22528 || chunk > 128 || !strict || std::getenv("DEEP_IGNORE_EOG") ||
        std::getenv("DEEP_TOKENS") || std::getenv("DEEP_NO_DRAFT") ||
        (adaptive && no_draft) ||
        (use_tiny && (no_draft || adaptive || serial_diag)) ||
        !std::getenv("GGML_VK_MAX_NODES_PER_SUBMIT") ||
        std::strcmp(std::getenv("GGML_VK_MAX_NODES_PER_SUBMIT"),"100"))
        throw std::runtime_error("invalid lab settings; use guarded launcher, max_draft=0 for serial");
    const bool require_gold = std::getenv("DEEP_REQUIRE_GOLD") != nullptr;
    const bool ignore_eog = std::getenv("DEEP_IGNORE_EOG") != nullptr;
    const bool trace = std::getenv("DEEP_DFLASH_TRACE") != nullptr;
    const bool stream = std::getenv("SLINGSHOT_STREAM") != nullptr;
    const bool quiet = std::getenv("DEEP_QUIET") != nullptr;
    const int n_threads = std::getenv("DEEP_THREADS") ? std::max(1, std::atoi(std::getenv("DEEP_THREADS"))) : 1;
    const int n_threads_batch = std::getenv("DEEP_THREADS_BATCH") ? std::max(1, std::atoi(std::getenv("DEEP_THREADS_BATCH"))) : 4;
    const int B_max = max_draft + 1;
    int n_rs = (no_draft && !serial_diag) ? 0 : std::max(7, max_draft);
    if(const char *rs = std::getenv("DEEP_RS_SEQ")) n_rs = std::max(0, std::atoi(rs));

    if(!no_draft && max_draft > 0){
        if(chunk < B_max) throw std::runtime_error("DEEP_CHUNK must be >= max_draft+1");
        if(n_rs < max_draft) throw std::runtime_error("DEEP_RS_SEQ must be >= max_draft");
    }

    auto tp = discover_telemetry();
    auto s0 = sample_telemetry(tp);

    std::ifstream pf(prompt_path, std::ios::binary);
    std::string text{std::istreambuf_iterator<char>(pf), {}};
    if(text.empty()) throw std::runtime_error("empty prompt");

    if(quiet){
        llama_log_set([](ggml_log_level lvl, const char *txt, void *){
            if(lvl >= GGML_LOG_LEVEL_WARN || (txt && std::strstr(txt, "opened with direct I/O"))){
                std::fputs(txt, stderr);
            }
        }, nullptr);
    }

    std::unique_ptr<slingshot::TinyDraft> tiny_draft;
    std::unique_ptr<slingshot::TinyDraftV3> tiny_draft_v3;
    double load_dft_ms = 0.0;
    if(use_tiny){
        auto t0_tiny = std::chrono::steady_clock::now();
        std::ifstream mf(tiny_draft_env, std::ios::binary);
        char magic[8] = {};
        if(!mf.read(magic, 8)) throw std::runtime_error("cannot read tiny draft magic");
        if(std::memcmp(magic, slingshot::TinyDraftV3::kMagic, 8) == 0){
            tiny_draft_v3 = std::make_unique<slingshot::TinyDraftV3>(std::string(tiny_draft_env));
        } else {
            tiny_draft = std::make_unique<slingshot::TinyDraft>(std::string(tiny_draft_env));
        }
        load_dft_ms = ms_since(t0_tiny);
    }
    const bool has_tiny = bool(tiny_draft) || bool(tiny_draft_v3);

    auto t0_load_tgt = std::chrono::steady_clock::now();
    llama_backend_init();
    ggml_backend_load_all_from_path(backend_dir);
    auto reg = ggml_backend_vk_reg();
    if(!reg || !ggml_backend_reg_dev_count(reg)) throw std::runtime_error("Vulkan unavailable");
    ggml_backend_register(reg);
    ggml_backend_dev_t devs[] = {ggml_backend_reg_dev_get(reg, 0), nullptr};
    if(!std::strstr(ggml_backend_dev_description(devs[0]), "Iris")) throw std::runtime_error("expected Iris Xe");

    LoadProgress tgt_prog{"target", 24.0 * 1024.0 * 1024.0 * 1024.0};
    tgt_prog.last_pct = 0;
    std::fprintf(stderr, "DF2_LOAD model=%s pct=0 stage=start\n", tgt_prog.label);
    std::fflush(stderr);
    auto mp = llama_model_default_params();
    mp.devices = devs;
    mp.n_gpu_layers = 99;
    mp.load_mode = LLAMA_LOAD_MODE_DIRECT_IO;
    mp.lazy_mode = LLAMA_LAZY_MODE_ON;
    mp.progress_callback = load_progress_cb;
    mp.progress_callback_user_data = &tgt_prog;
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model_tgt(
        llama_model_load_from_splits(files, 4, mp), llama_model_free);
    if(!model_tgt || llama_model_n_layer(model_tgt.get()) != 40) throw std::runtime_error("wrong target model");
    auto vocab = llama_model_get_vocab(model_tgt.get());
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);
    if(n_vocab != 248320) throw std::runtime_error("wrong vocab");
    double load_tgt_ms = ms_since(t0_load_tgt);

    // Tokenize prompt
    std::vector<llama_token> prompt;
    if(token_ids){
        const char *p = text.data(), *end = p + text.size();
        while(p < end){
            while(p < end && (*p==' '||*p=='\n'||*p=='\r'||*p=='\t'||*p==',')) ++p;
            if(p >= end) break;
            char *next = nullptr;
            long v = std::strtol(p, &next, 10);
            if(next == p || v < 0 || v >= n_vocab) throw std::runtime_error("invalid token id");
            prompt.push_back(llama_token(v));
            p = next;
        }
    } else {
        int cap = int(text.size()) + 16;
        prompt.resize(cap);
        int nt = llama_tokenize(vocab, text.data(), int32_t(text.size()), prompt.data(), cap, false, true);
        if(nt < 0){
            prompt.resize(-nt);
            nt = llama_tokenize(vocab, text.data(), int32_t(text.size()), prompt.data(), -nt, false, true);
        }
        if(nt <= 0) throw std::runtime_error("tokenize failed");
        prompt.resize(nt);
    }
    if(prompt.empty() || prompt.size() > size_t(max_ctx)) throw std::runtime_error("invalid prompt length");
    const int n_prompt = int(prompt.size());
    if(n_prompt + count + max_draft + 8 > max_ctx) throw std::runtime_error("prompt+count+reserve exceeds DEEP_CTX");
    const uint64_t prompt_hash = fnv1a_bytes(prompt.data(), prompt.size()*sizeof(llama_token));

    // Target context
    auto cp = llama_context_default_params();
    cp.n_ctx = max_ctx;
    cp.n_batch = chunk;
    cp.n_ubatch = chunk;
    cp.n_seq_max = 1;
    cp.n_rs_seq = uint32_t(n_rs);
    cp.n_threads = n_threads;
    cp.n_threads_batch = n_threads_batch;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.offload_kqv = true;
    std::unique_ptr<llama_context, decltype(&llama_free)> ctx_tgt(
        llama_init_from_model(model_tgt.get(), cp), llama_free);
    if(!ctx_tgt) throw std::runtime_error("target ctx failed");

    // Draft model & context
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model_dft(nullptr, llama_model_free);
    std::unique_ptr<llama_context, decltype(&llama_free)> ctx_dft(nullptr, llama_free);
    common_speculative_ptr spec;
    std::string tap_meta = "none";

    // Optional serial tap capture diagnostic
    if(no_draft && serial_diag){
        for(uint32_t lid : {20u, 24u, 28u, 32u, 36u}) llama_set_embeddings_layer_inp(ctx_tgt.get(), lid, true);
        if(const char *to = std::getenv("DEEP_TAP_MODE")){
            bool want_attn = (std::strcmp(to, "attn_input") == 0);
            if(!llama_set_embeddings_layer_inp_attn(ctx_tgt.get(), want_attn)) throw std::runtime_error("attn tap unsupported");
            tap_meta = want_attn ? "attn_input" : "layer_input";
        }
    }

    if(!no_draft && max_draft > 0 && !use_tiny){
        auto t0_dft = std::chrono::steady_clock::now();
        LoadProgress dft_prog{"draft", 420.0 * 1024.0 * 1024.0};
        dft_prog.last_pct = 0;
        std::fprintf(stderr, "DF2_LOAD model=%s pct=0 stage=start\n", dft_prog.label);
        std::fflush(stderr);
        auto dmp = llama_model_default_params();
        dmp.devices = devs;
        dmp.n_gpu_layers = 99;
        dmp.load_mode = LLAMA_LOAD_MODE_DIRECT_IO;
        dmp.lazy_mode = LLAMA_LAZY_MODE_ON;
        dmp.progress_callback = load_progress_cb;
        dmp.progress_callback_user_data = &dft_prog;
        model_dft.reset(llama_model_load_from_file(draft_path, dmp));
        if(!model_dft) throw std::runtime_error("failed to load draft model");
        if(!common_speculative_are_compatible(model_tgt.get(), model_dft.get())){
            throw std::runtime_error("draft model incompatible with target vocab");
        }
        {
            char buf[64] = {};
            if(llama_model_meta_val_str(model_dft.get(), "dflash.target_feature_tap", buf, sizeof(buf)) >= 0) tap_meta = buf;
            else tap_meta = "layer_input(absent)";
        }
        if(tap_meta != "attn_input") throw std::runtime_error("expected corrected attention input draft");
        auto dcp = llama_context_default_params();
        dcp.n_ctx = max_ctx;
        dcp.n_batch = chunk;
        dcp.n_ubatch = chunk;
        dcp.n_seq_max = 1;
        dcp.n_rs_seq = 0;
        dcp.n_threads = n_threads;
        dcp.n_threads_batch = n_threads_batch;
        dcp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        dcp.offload_kqv = true;
        dcp.ctx_other = ctx_tgt.get();
        ctx_dft.reset(llama_init_from_model(model_dft.get(), dcp));
        if(!ctx_dft) throw std::runtime_error("draft ctx failed");

        common_params_speculative sp;
        sp.types = { COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2 };
        sp.draft.n_max = max_draft;
        sp.draft.n_min = 0;
        sp.draft.p_min = 0.0f;
        if(const char *pm = std::getenv("DEEP_DFLASH_PMIN")) sp.draft.p_min = float(std::atof(pm));
        sp.draft.ctx_tgt = ctx_tgt.get();
        sp.draft.ctx_dft = ctx_dft.get();
        sp.draft.probabilistic = false;
        spec.reset(common_speculative_init(sp, 1));
        if(!spec) throw std::runtime_error("common_speculative_init failed");
        load_dft_ms = ms_since(t0_dft);
    }

    const char *draft_mode = use_tiny ? "tiny" : (spec ? "dflash" : "none");
    std::fprintf(stderr,
        "DF2_META n=%d count=%d max_draft=%d width=%d ctx=%d chunk=%d rs=%d no_draft=%d serial_diag=%d tap=%s "
        "t=%d tb=%d prompt_hash=%016llx load_tgt_ms=%.1f load_dft_ms=%.1f "
        "drm=%s pkg_sensor=%s pkg_c=%d fan=%d gt_act=%d gt_cur=%d pl1_w=%d pl2_w=%d th_pl1=%d th_therm=%d th_prochot=%d "
        "mem_avail_mb=%llu swap_used_mb=%llu draft_mode=%s",
        n_prompt, count, max_draft, B_max, max_ctx, chunk, n_rs, int(no_draft), int(serial_diag), tap_meta.c_str(),
        n_threads, n_threads_batch, (unsigned long long)prompt_hash, load_tgt_ms, load_dft_ms,
        tp.drm_gt.empty() ? "UNAVAIL" : tp.drm_gt.c_str(),
        tp.pkg_temp.empty() ? "UNAVAIL" : tp.pkg_temp.c_str(),
        s0.pkg_c, s0.fan, s0.gt_act, s0.gt_cur, s0.pl1_w, s0.pl2_w, s0.th_pl1, s0.th_therm, s0.th_prochot,
        (unsigned long long)s0.mem_avail_mb, (unsigned long long)s0.swap_used_mb, draft_mode);
    if(use_tiny) std::fprintf(stderr, " min_prob=%.6g", double(tiny_min_prob));
    std::fputc('\n', stderr);
    std::fputs("DF2_FLAGS", stderr);
    for(char **ep = environ; *ep; ++ep){
        if(std::strncmp(*ep,"DEEP_",5)==0 || std::strncmp(*ep,"GGML_VK_",8)==0 ||
           std::strncmp(*ep,"LLAMA_DFLASH",12)==0 ||
           std::strncmp(*ep,"SLINGSHOT_TINY_DRAFT",20)==0 ||
           std::strncmp(*ep,"SLINGSHOT_MIN_PROB",18)==0){
            std::fprintf(stderr, " %s", *ep);
        }
    }
    std::fputc('\n', stderr);

    // Optional gold tokens & strict header validation
    const char *gp = std::getenv("DEEP_GOLD");
    std::vector<llama_token> gold;
    std::string gold_stop;
    uint64_t gold_hash = 0;
    bool has_gold = false;
    if(gp && *gp){
        std::ifstream gf(gp);
        if(!gf) throw std::runtime_error(std::string("cannot open DEEP_GOLD: ") + gp);
        std::string tok;
        bool seen_hash = false;
        while(gf >> tok){
            if(tok.rfind("#hash=", 0) == 0){
                auto r = std::from_chars(tok.data()+6,tok.data()+tok.size(),gold_hash,16);
                if(seen_hash || r.ec != std::errc() || r.ptr != tok.data()+tok.size())
                    throw std::runtime_error("bad gold hash");
                seen_hash = true;
                continue;
            }
            if(tok.rfind("#stop=", 0) == 0){
                if(!gold_stop.empty() || (tok != "#stop=length" && tok != "#stop=eog"))
                    throw std::runtime_error("bad gold stop");
                gold_stop = tok.substr(6);
                continue;
            }
            char *next = nullptr;
            long v = std::strtol(tok.c_str(), &next, 10);
            if(*next != '\0' || v < 0 || v >= n_vocab) throw std::runtime_error("malformed token in DEEP_GOLD: " + tok);
            gold.push_back(llama_token(v));
        }
        if(!gf.eof() || !seen_hash || gold_stop.empty() || gold_hash != prompt_hash ||
           (gold_stop == "length" ? gold.size() != size_t(count) : gold.size() >= size_t(count)))
            throw std::runtime_error("gold header, length or prompt mismatch");
        has_gold = true;
    } else if(require_gold){
        throw std::runtime_error("DEEP_REQUIRE_GOLD set but DEEP_GOLD missing");
    }

    int nonfinite_logits = 0;
    common_batch cb_pre(ctx_tgt.get());
    double prefill_tgt_ms = 0.0, prefill_dft_ms = 0.0;
    auto prefill = [&](bool inject) {
    const bool sync_each_chunk = inject || serial_diag || bool(spec) || has_tiny;
    auto tp0 = std::chrono::steady_clock::now();
    double dft_ms_this = 0.0;
    for(int off = 0; off < n_prompt; off += chunk){
        int take = std::min(chunk, n_prompt - off);
        const bool is_last = (off + take >= n_prompt);
        cb_pre.clear();
        for(int i = 0; i < take; ++i){
            cb_pre.add(prompt[off + i], off + i, 0, off + i == n_prompt - 1);
        }
        int rc = llama_process(ctx_tgt.get(), LLAMA_PROCESS_TYPE_DECODE, cb_pre.get());
        if(rc != 0) throw std::runtime_error("target prefill failed rc=" + std::to_string(rc));
        if(sync_each_chunk || is_last){
            llama_synchronize(ctx_tgt.get());
        }
        if(inject){
            auto td0 = std::chrono::steady_clock::now();
            if(!common_speculative_process(spec.get(), cb_pre)) throw std::runtime_error("draft prefill inject failed");
            llama_synchronize(ctx_dft.get());
            dft_ms_this += ms_since(td0);
        }
    }
    const double wall_ms = ms_since(tp0);
    prefill_dft_ms += dft_ms_this;
    prefill_tgt_ms += std::max(0.0, wall_ms - dft_ms_this);
    };
    std::optional<slingshot::WidthPolicy> policy;
    const bool paired = (bool(spec) || has_tiny) && !has_gold;
    if(paired){
        // Generate an independent greedy control with identical feature taps,
        // rollback allocation, weights and dispatch. Never feed gold to draft.
        prefill(false);
        llama_tokens serial;
        std::string why = "length";
        auto first = llama_get_logits_ith(ctx_tgt.get(), -1);
        if(!first) throw std::runtime_error("missing reference logits");
        llama_token t = cpu_argmax(first,n_vocab,nonfinite_logits);
        const auto start = std::chrono::steady_clock::now();
        int steps = 0;
        for (;;) {
            if(nonfinite_logits) throw std::runtime_error("nonfinite serial control");
            if(llama_vocab_is_eog(vocab,t)){ why = "eog"; break; }
            serial.push_back(t);
            if(int(serial.size())==count) break;
            cb_pre.clear();
            cb_pre.add(t,n_prompt+steps,0,true);
            if(llama_process(ctx_tgt.get(),LLAMA_PROCESS_TYPE_DECODE,cb_pre.get()))
                throw std::runtime_error("serial control failed");
            llama_synchronize(ctx_tgt.get());
            const auto logits = llama_get_logits_ith(ctx_tgt.get(),0);
            if(!logits) throw std::runtime_error("missing serial logits");
            t=cpu_argmax(logits,n_vocab,nonfinite_logits);
            ++steps;
        }
        const double serial_ms = ms_since(start);
        const int scored=std::max(0,int(serial.size())-1);
        std::fprintf(stderr,"DF2_CONTROL visible=%zu steps=%d gen_steps=%d decode_ms=%.3f stop=%s prefill_ms=%.3f\n",
            serial.size(),steps,scored,serial_ms,why.c_str(),prefill_tgt_ms);
        if(adaptive && scored) policy.emplace(B_max,serial_ms/scored);
        gold=std::move(serial);
        gold_stop=why;
        has_gold=true;
        llama_memory_clear(llama_get_memory(ctx_tgt.get()),true);
        if(llama_memory_seq_pos_max(llama_get_memory(ctx_tgt.get()),0)>=0)
            throw std::runtime_error("serial control reset failed");
        prefill_tgt_ms=0;
    }
    auto t0_ttft = std::chrono::steady_clock::now();
    prefill(bool(spec));
    {
        const double prefill_tgt_pps = (prefill_tgt_ms > 0.0 && n_prompt > 0) ? (n_prompt * 1000.0 / prefill_tgt_ms) : 0.0;
        const double prefill_comb_ms = prefill_tgt_ms + prefill_dft_ms;
        const double prefill_comb_pps = (prefill_comb_ms > 0.0 && n_prompt > 0) ? (n_prompt * 1000.0 / prefill_comb_ms) : 0.0;
        std::fprintf(stderr, "DF2_PREFILL n=%d tgt_ms=%.1f tgt_pps=%.2f dft_ms=%.1f comb_pps=%.2f\n",
            n_prompt, prefill_tgt_ms, prefill_tgt_pps, prefill_dft_ms, prefill_comb_pps);
        std::fflush(stderr);
    }
    if(spec) common_speculative_begin(spec.get(), 0, prompt);
    float *l0 = llama_get_logits_ith(ctx_tgt.get(), -1);
    if(!l0) throw std::runtime_error("missing prefill logits");
    llama_token id_last = cpu_argmax(l0, n_vocab, nonfinite_logits);

    // Optional full prefill logits dump
    if(const char *dl = std::getenv("DEEP_DUMP_LOGITS")){
        FILE *f = std::fopen(dl, "wb");
        if(!f) throw std::runtime_error("cannot open DEEP_DUMP_LOGITS");
        std::fwrite(l0, sizeof(float), size_t(n_vocab), f);
        std::fclose(f);
    }

    auto is_stop = [&](llama_token t){
        return !ignore_eog && llama_vocab_is_eog(vocab, t);
    };

    std::vector<llama_token> history = prompt;
    std::vector<llama_token> gen;
    auto emit = [&](llama_token t){
        gen.push_back(t);
        if(!stream) return;
        char bytes[512];
        int n = llama_token_to_piece(vocab,t,bytes,sizeof(bytes),0,false);
        if(n < 0) throw std::runtime_error("oversized token piece");
        std::cout.write(bytes,n).flush();
        if(!std::cout) throw std::runtime_error("output stream failed");
    };
    gen.reserve(count);
    std::string stop_reason = "length";
    int64_t total_proposed = 0, total_evaluated = 0, total_accepted_draft = 0, total_discarded = 0;

    const char *gold_src = paired ? "paired" : (has_gold ? "external" : "none");
    auto check = [&](size_t idx, int token, const float *logits, int round, int row, int pending,
                     const llama_tokens & proposals) {
        if(nonfinite_logits) throw std::runtime_error("nonfinite target logits");
        if(!has_gold) return true;
        const int expected=idx<gold.size() ? gold[idx] : -1;
        if(is_stop(token) ? idx==gold.size() && gold_stop=="eog" : expected==token) return true;
        std::fprintf(stderr,"DF2_DIVERGENCE index=%zu round=%d row=%d pending=%d got=%d expected=%d "
            "logit=%.9g expected_logit=%.9g proposals=",idx,round,row,pending,token,expected,
            logits[token],expected>=0 ? logits[expected] : 0.f);
        for(int v:proposals) std::fprintf(stderr,"%d,",v);
        std::fputc('\n',stderr);
        std::fprintf(stderr,
            "DF2_FAIL status=FAIL reason=mismatch paired=%d gold_src=%s n=%d req=%d emitted=%zu "
            "stop=%s rounds=%d gold_first=%zu got=%d expected=%d got_eog=%d expected_stop=%s nonfinite=%d\n",
            int(paired), gold_src, n_prompt, count, gen.size(),
            stop_reason.c_str(), round < 0 ? 0 : round, idx, token, expected,
            int(is_stop(token)), gold_stop.c_str(), nonfinite_logits);
        return false;
    };
    if(!check(0,id_last,l0,-1,0,prompt.back(),{})) return 2;
    if(is_stop(id_last)){
        stop_reason = "eog";
    } else {
        emit(id_last);
    }
    const double ttft_ms = ms_since(t0_ttft);
    std::fprintf(stderr, "DF2_TIMING paired=%d gold_src=%s adaptive=%d draft_mode=%s",
        int(paired),gold_src,int(adaptive),draft_mode);
    if(use_tiny) std::fprintf(stderr, " min_prob=%.6g", double(tiny_min_prob));
    std::fprintf(stderr, " start_to_first_or_stop_ms=%.3f\n", ms_since(t0_load_tgt));
    llama_pos pos0 = n_prompt;

    double draft_ms_total = 0.0, verify_ms_total = 0.0, inject_ms_total = 0.0, argmax_ms_total = 0.0;
    int rounds = 0;
    std::vector<int> accept_per_pos(std::max(1, max_draft), 0);
    std::vector<int> reject_hist(max_draft + 1, 0);
    common_batch cb_ver(ctx_tgt.get());
    common_batch cb_inj(ctx_tgt.get());
    llama_tokens draft;
    auto t0_dec = std::chrono::steady_clock::now();
    auto log_progress = [&](){
        if(rounds > 0 && rounds % 8 == 0){
            const double elapsed_ms = ms_since(t0_dec);
            const int cur_gen_steps = gen.empty() ? 0 : int(gen.size()) - 1;
            const double cur_decode_tps = (elapsed_ms > 0.0 && cur_gen_steps > 0) ? (cur_gen_steps * 1000.0 / elapsed_ms) : 0.0;
            std::fprintf(stderr, "DF2_PROGRESS rounds=%d visible=%zu gen_steps=%d elapsed_ms=%.1f decode_tps=%.2f\n",
                rounds, gen.size(), cur_gen_steps, elapsed_ms, cur_decode_tps);
            std::fflush(stderr);
        }
    };

    while(stop_reason == "length" && int(gen.size()) < count){
        int remain = count - int(gen.size());
        const auto round_start = std::chrono::steady_clock::now();
        if(!spec && !has_tiny){
            cb_ver.clear();
            cb_ver.add(id_last, pos0, 0, true);
            auto tv0 = std::chrono::steady_clock::now();
            int rc = llama_process(ctx_tgt.get(), LLAMA_PROCESS_TYPE_DECODE, cb_ver.get());
            if(rc != 0) throw std::runtime_error("serial decode failed rc=" + std::to_string(rc));
            llama_synchronize(ctx_tgt.get());
            verify_ms_total += ms_since(tv0);
            total_evaluated += 1;
            auto ta0 = std::chrono::steady_clock::now();
            float *lt = llama_get_logits_ith(ctx_tgt.get(), 0);
            if(!lt) throw std::runtime_error("missing serial logits");
            id_last = cpu_argmax(lt, n_vocab, nonfinite_logits);
            if(!check(gen.size(),id_last,lt,rounds,0,cb_ver.tokens[0].id,{})) return 2;
            argmax_ms_total += ms_since(ta0);
            history.push_back(cb_ver.tokens[0].id);
            if(is_stop(id_last)){
                stop_reason = "eog";
            } else {
                emit(id_last);
            }
            pos0 += 1;
            rounds += 1;
            log_progress();
            continue;
        }

        // With an external reference, calibrate on four real serial emissions.
        const int requested = policy ? policy->choose(remain) : adaptive ? 1 : std::min(B_max,remain);
        const int cur_max = requested-1;
        draft.clear();
        double d_ms = 0.0, v_ms = 0.0, i_ms = 0.0, a_ms = 0.0;
        if(cur_max > 0){
            if(has_tiny){
                auto td0 = std::chrono::steady_clock::now();
                draft = tiny_draft_v3
                    ? tiny_draft_v3->propose(history, id_last, cur_max, tiny_min_prob)
                    : tiny_draft->propose(history, id_last, cur_max, tiny_min_prob);
                d_ms = ms_since(td0);
                if(int(draft.size()) > cur_max) throw std::runtime_error("draft exceeded cur_max");
                for(llama_token tok : draft){
                    if(tok < 0 || tok >= n_vocab) throw std::runtime_error("tiny draft token out of vocab");
                }
            } else {
                auto & dp = common_speculative_get_draft_params(spec.get(), 0);
                dp = {};
                dp.drafting = true;
                dp.n_max = cur_max;
                dp.pos0 = pos0;
                dp.id_last = id_last;
                dp.prompt = &history;
                dp.result = &draft;
                dp.result_q = nullptr;
                auto td0 = std::chrono::steady_clock::now();
                common_speculative_draft(spec.get());
                llama_synchronize(ctx_dft.get());
                if(!llama_memory_seq_rm(llama_get_memory(ctx_dft.get()), 0, pos0, -1)){
                    throw std::runtime_error("draft seq_rm failed");
                }
                d_ms = ms_since(td0);
                if(int(draft.size()) > cur_max) throw std::runtime_error("draft exceeded cur_max");
            }
        }
        draft_ms_total += d_ms;

        const int k = int(draft.size());
        total_proposed += k;

        cb_ver.clear();
        cb_ver.add(id_last, pos0, 0, true);
        for(int i = 0; i < k; ++i) cb_ver.add(draft[i], pos0 + 1 + i, 0, true);
        total_evaluated += (k + 1);

        auto tv0 = std::chrono::steady_clock::now();
        int rc = llama_process(ctx_tgt.get(), LLAMA_PROCESS_TYPE_DECODE, cb_ver.get());
        if(rc != 0) throw std::runtime_error("verify decode failed rc=" + std::to_string(rc));
        llama_synchronize(ctx_tgt.get());
        v_ms = ms_since(tv0);
        verify_ms_total += v_ms;

        auto ta0 = std::chrono::steady_clock::now();
        bool mismatch = false;
        const auto decision = slingshot::verify(draft,[&](int i){
            float *lt = llama_get_logits_ith(ctx_tgt.get(), i);
            if(!lt) throw std::runtime_error("missing verify logits");
            llama_token t_tok = cpu_argmax(lt, n_vocab, nonfinite_logits);
            if(!check(gen.size()+i,t_tok,lt,rounds,i,id_last,draft)){
                mismatch=true;
                return llama_token(-1);
            }
            return t_tok;
        },[&](int t){ return mismatch || is_stop(t); });
        if(mismatch) return 2;
        const int accepted=decision.accepted;
        const auto bonus=decision.bonus;
        const bool hit_stop=decision.stop;
        a_ms = ms_since(ta0);
        argmax_ms_total += a_ms;

        total_accepted_draft += accepted;
        total_discarded += (k - accepted);
        for(int i = 0; i < accepted && i < max_draft; ++i) accept_per_pos[i]++;
        if(accepted <= max_draft) reject_hist[accepted]++;

        const int n_keep = decision.keep();
        if(spec){
            cb_inj.clear();
            for(int i = 0; i < n_keep; ++i) cb_inj.add(cb_ver.tokens[i].id, pos0 + i, 0, false);
            auto ti0 = std::chrono::steady_clock::now();
            if(!common_speculative_process(spec.get(), cb_inj)) throw std::runtime_error("draft accepted inject failed");
            llama_synchronize(ctx_dft.get());
            i_ms = ms_since(ti0);
            inject_ms_total += i_ms;
            if(k) common_speculative_accept(spec.get(), 0, uint16_t(accepted));
        }

        if(accepted < k){
            if(!llama_memory_seq_rm(llama_get_memory(ctx_tgt.get()), 0, pos0 + n_keep, -1)){
                throw std::runtime_error("target seq_rm rollback failed");
            }
        }

        if(spec && llama_memory_seq_pos_max(llama_get_memory(ctx_dft.get()),0)!=pos0+n_keep-1)
            throw std::runtime_error("draft/target prefix position mismatch");
        if(llama_memory_seq_pos_max(llama_get_memory(ctx_tgt.get()),0)!=pos0+n_keep-1)
            throw std::runtime_error("draft/target prefix position mismatch");
        history.push_back(id_last);
        for(int i = 0; i < accepted; ++i){
            history.push_back(draft[i]);
            emit(draft[i]);
        }
        if(hit_stop){
            stop_reason = "eog";
        } else {
            emit(bonus);
        }

        const double round_ms=ms_since(round_start);
        if(policy) policy->observe(requested,decision.visible(),round_ms);
        else if(adaptive && rounds==3) policy.emplace(B_max,ms_since(t0_dec)/4);
        if(trace){
            std::fprintf(stderr,"DF2_WIDTH r=%d requested=%d noise_rows=%d verified=%d emitted=%d wall_ms=%.3f\n",
                rounds,requested,spec && cur_max ? requested : 0,k+1,decision.visible(),round_ms);
            std::fprintf(stderr, "DF2_ROUND r=%d pos=%d k=%d acc=%d stop=%d d_ms=%.2f v_ms=%.2f a_ms=%.2f i_ms=%.2f bonus=%d\n",
                rounds, int(pos0), k, accepted, int(hit_stop), d_ms, v_ms, a_ms, i_ms, int(bonus));
        }
        id_last = bonus;
        pos0 += n_keep;
        rounds += 1;
        log_progress();
    }
    double step_wall_ms = ms_since(t0_dec);
    auto s1 = sample_telemetry(tp);

    // Count emitted tokens after first (or 0 if stopped at pos 0)
    const int gen_steps = gen.empty() ? 0 : int(gen.size()) - 1;
    const double E = rounds > 0 ? double(gen_steps) / double(rounds) : 0.0;
    const double T = rounds > 0 ? step_wall_ms / double(rounds) : 0.0;
    const double decode_tps = (step_wall_ms > 0.0 && gen_steps > 0) ? (gen_steps * 1000.0 / step_wall_ms) : 0.0;
    const double prefill_pps = (prefill_tgt_ms > 0.0 && n_prompt > 0) ? (n_prompt * 1000.0 / prefill_tgt_ms) : 0.0;
    const double deficit_ms = T - 25.0 * E;

    const char *status = "UNTESTED";
    int gold_mis = -1, gold_first = -1;
    int exit_code = 0;
    if(has_gold){
        gold_mis = 0;
        if(gold.size() != gen.size()){
            gold_mis += int(std::llabs(int64_t(gold.size()) - int64_t(gen.size())));
            gold_first = int(std::min(gold.size(), gen.size()));
        }
        size_t cmp_n = std::min(gold.size(), gen.size());
        for(size_t i = 0; i < cmp_n; ++i){
            if(gold[i] != gen[i]){
                if(gold_first < 0 || int(i) < gold_first) gold_first = int(i);
                gold_mis++;
            }
        }
        if(!gold_stop.empty() && gold_stop != stop_reason) gold_mis++;
        if(gold_mis == 0 && nonfinite_logits == 0) status = "PASS";
        else { status = "FAIL"; exit_code = 2; }
    } else if(nonfinite_logits > 0){
        status = "FAIL"; exit_code = 2;
    }

    std::fprintf(stderr,
        "DF2_SUMMARY status=%s paired=%d gold_src=%s n=%d req=%d visible=%zu emitted=%zu gen_steps=%d stop=%s rounds=%d "
        "E=%.3f T_ms=%.2f deficit_40tps_ms=%.2f proposed=%lld evaluated=%lld accepted_draft=%lld discarded=%lld nonfinite=%d "
        "prefill_tgt_ms=%.1f prefill_dft_ms=%.1f prefill_pps=%.2f ttft_ms=%.1f "
        "draft_ms=%.1f verify_ms=%.1f argmax_ms=%.1f inject_ms=%.1f decode_ms=%.1f decode_tps=%.2f "
        "gold_mis=%d gold_first=%d pkg_c=%d fan=%d gt_act=%d gt_cur=%d th_pl1=%d th_therm=%d th_prochot=%d "
        "mem_avail_mb=%llu swap_used_mb=%llu draft_mode=%s",
        status, int(paired), gold_src, n_prompt, count, gen.size(), gen.size(), gen_steps, stop_reason.c_str(), rounds,
        E, T, deficit_ms,
        (long long)total_proposed, (long long)total_evaluated, (long long)total_accepted_draft, (long long)total_discarded, nonfinite_logits,
        prefill_tgt_ms, prefill_dft_ms, prefill_pps, ttft_ms,
        draft_ms_total, verify_ms_total, argmax_ms_total, inject_ms_total, step_wall_ms, decode_tps,
        gold_mis, gold_first, s1.pkg_c, s1.fan, s1.gt_act, s1.gt_cur, s1.th_pl1, s1.th_therm, s1.th_prochot,
        (unsigned long long)s1.mem_avail_mb, (unsigned long long)s1.swap_used_mb, draft_mode);
    if(use_tiny) std::fprintf(stderr, " min_prob=%.6g", double(tiny_min_prob));
    std::fputc('\n', stderr);

    if((spec || has_tiny) && max_draft > 0 && rounds > 0){
        std::fputs("DF2_ACCPOS", stderr);
        for(int i = 0; i < max_draft; ++i) std::fprintf(stderr, " p%d=%.3f", i+1, double(accept_per_pos[i])/rounds);
        std::fputs("\nDF2_REJHIST", stderr);
        for(int i = 0; i <= max_draft; ++i) std::fprintf(stderr, " a%d=%d", i, reject_hist[i]);
        std::fputc('\n', stderr);
    }
    if(const char *out_tok = std::getenv("DEEP_OUT_TOKS")){
        std::ofstream of(out_tok);
        if(!of) throw std::runtime_error(std::string("cannot open DEEP_OUT_TOKS: ") + out_tok);
        of << "#hash=" << std::hex << prompt_hash << std::dec << " #stop=" << stop_reason << "\n";
        for(size_t i = 0; i < gen.size(); ++i){ if(i) of << ' '; of << gen[i]; }
        of << '\n';
        of.flush();
        if(!of) throw std::runtime_error(std::string("failed writing DEEP_OUT_TOKS: ") + out_tok);
        of.close();
        if(of.fail()) throw std::runtime_error(std::string("failed closing DEEP_OUT_TOKS: ") + out_tok);
    }
    return exit_code;
} catch(const std::exception &e){
    std::fprintf(stderr, "ERROR: %s\n", e.what());
    return 1;
}
