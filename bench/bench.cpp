#include "bench.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <map>
#include <sstream>
#include <stdexcept>
#include <unistd.h>

#include "ember/generate.hpp"
#include "ember/kernels.hpp"
#include "ember/scheduler.hpp"
#include "ember/speculative.hpp"
#include "ember/threads.hpp"

namespace bench {

using Clock = std::chrono::steady_clock;
using Tokens = std::vector<std::int32_t>;

Summary summarize(std::vector<double> s) {
  if (s.empty()) throw std::invalid_argument("no samples");
  std::sort(s.begin(), s.end());
  const std::size_t n = s.size();
  return {n % 2 ? s[n / 2] : (s[n / 2 - 1] + s[n / 2]) / 2, s.front(), s.back()};
}

std::vector<Summary> interleaved(const std::vector<std::function<double()>>& fns, std::size_t rounds, std::size_t warmup) {
  if (rounds == 0) throw std::invalid_argument("rounds must be at least 1");
  for (std::size_t r = 0; r < warmup; ++r)
    for (const auto& f : fns) f();
  std::vector<std::vector<double>> samples(fns.size());
  for (std::size_t r = 0; r < rounds; ++r)
    for (std::size_t i = 0; i < fns.size(); ++i) samples[i].push_back(fns[i]());
  std::vector<Summary> out;
  for (auto& s : samples) out.push_back(summarize(s));
  return out;
}

std::vector<std::string> all_sections() { return {"kernels", "intkernels", "kvcache", "quant", "threads", "speculative", "batching", "chunking"}; }

namespace {

double ms_since(Clock::time_point t0) { return std::chrono::duration<double, std::milli>(Clock::now() - t0).count(); }

std::string fmt(const char* f, double a) { char b[64]; std::snprintf(b, sizeof b, f, a); return b; }
std::string range(const Summary& s, const char* f = "%.2f") {
  return fmt(f, s.median) + " (" + fmt(f, s.min) + " to " + fmt(f, s.max) + ")";
}

struct Ctx {
  const Config& cfg;
  Report rep;
  std::ostringstream md, pending;
  int tag = 0;
  void check(bool ok, const std::string& what) {
    if (!ok) rep.failed_checks.push_back(what);
    pending << "- " << (ok ? "passed" : "**FAILED**") << ": " << what << "\n";
  }
  void flush() {
    if (pending.str().empty()) return;
    md << "Correctness checks run alongside:\n\n" << pending.str() << "\n";
    pending.str("");
  }
  ember::Model load(const Dims& d, unsigned seed, ember::QuantOptions q = {}) {
    return write_and_load(make_file(d, make_weights(d, seed)), "bench" + std::to_string(::getpid()) + "_" + std::to_string(tag++), q);
  }
};

Tokens prompt_ids(std::size_t n, std::size_t vocab, std::size_t salt = 0) {
  Tokens v(n);
  for (std::size_t i = 0; i < n; ++i) v[i] = std::int32_t((i * 7 + 3 + salt * 11) % vocab);
  return v;
}

std::int32_t argmax_last(const ember::Tensor& logits, std::size_t vocab) {
  const float* row = logits.data() + (logits.dim(0) - 1) * vocab;
  return std::int32_t(std::max_element(row, row + vocab) - row);
}

// Greedy decoding of `n` tokens that re-runs the whole sequence for every token (no cache).
Tokens greedy_uncached(const ember::Model& m, Tokens ids, std::size_t n) {
  Tokens out;
  for (std::size_t i = 0; i < n; ++i) {
    const std::int32_t t = argmax_last(m.forward(ids), m.config().vocab);
    ids.push_back(t);
    out.push_back(t);
  }
  return out;
}

Tokens greedy_cached(const ember::Model& m, const Tokens& prompt, std::size_t n) {
  ember::Sampler s({});
  return ember::generate(m, prompt, n, s);
}

void section_kernels(Ctx& c) {
  c.md << "## Kernels: scalar against AVX2\n\nOne weight matrix (about 2.8 MB) is reused many times, so it stays in cache: this measures arithmetic throughput, not the memory traffic of a real decode step.\n\n";
  if (!ember::kernels::avx2_supported()) { c.md << "This CPU or build has no AVX2+FMA; section skipped.\n\n"; return; }
  struct Shape { const char* what; std::size_t m, n, k; };
  const std::size_t d = c.cfg.dims.dim, f = c.cfg.dims.ffn;
  const Shape shapes[] = {{"decode (1 row)", 1, f, d}, {"prefill (64 rows)", 64, f, d}};
  c.md << "| matrix multiply `[m x k] * [n x k]^T` | m, n, k | scalar GFLOP/s | AVX2 GFLOP/s | speedup |\n|---|---|---|---|---|\n";
  for (const auto& s : shapes) {
    std::vector<float> a(s.m * s.k), b(s.n * s.k), c1(s.m * s.n), c2(s.m * s.n);
    for (std::size_t i = 0; i < a.size(); ++i) a[i] = float((i * 31) % 17) / 17.0f - 0.5f;
    for (std::size_t i = 0; i < b.size(); ++i) b[i] = float((i * 13) % 19) / 19.0f - 0.5f;
    const double flops = 2.0 * double(s.m) * double(s.n) * double(s.k);
    // Repeat so one measurement lasts a few milliseconds.
    const std::size_t reps = std::max<std::size_t>(1, std::size_t(2e8 / flops));
    auto timed = [&](auto fn) { return [&, fn] {
      auto t0 = Clock::now();
      for (std::size_t r = 0; r < reps; ++r) fn(a.data(), b.data(), c1.data(), s.m, s.n, s.k);
      return flops * double(reps) / (ms_since(t0) * 1e6);  // GFLOP/s
    }; };
    const auto r = interleaved({timed(ember::kernels::scalar::matmul_nt), timed(ember::kernels::avx2::matmul_nt)}, c.cfg.rounds, 1);
    ember::kernels::scalar::matmul_nt(a.data(), b.data(), c1.data(), s.m, s.n, s.k);
    ember::kernels::avx2::matmul_nt(a.data(), b.data(), c2.data(), s.m, s.n, s.k);
    double worst = 0;
    for (std::size_t i = 0; i < c1.size(); ++i) worst = std::max(worst, double(std::fabs(c1[i] - c2[i])) / (1.0 + std::fabs(c1[i])));
    c.md << "| " << s.what << " | " << s.m << ", " << s.n << ", " << s.k << " | " << range(r[0], "%.2f") << " | " << range(r[1], "%.2f")
         << " | " << fmt("%.2f", r[1].median / r[0].median) << "x |\n";
    c.check(worst < 1e-4, std::string("AVX2 and scalar matmul agree for ") + s.what + " (worst relative difference " + fmt("%.1e", worst) + ")");
  }
  c.md << "\n";
}

void section_intkernels(Ctx& c) {
  c.md << "## Quantized kernels: float activations against int8 activations\n\n"
          "Same weight matrix as above, quantized, kept in cache. GFLOP/s counts 2*m*n*k for every column, so columns compare speed, not exactness. "
          "\"float act\" is the version 1 kernel (weights converted to float on the fly); \"int act\" quantizes the activations to int8 per group and uses integer dot products.\n\n";
  if (!ember::kernels::avx2_supported()) { c.md << "This CPU or build has no AVX2+FMA; section skipped.\n\n"; return; }
  struct Shape { const char* what; std::size_t m, n, k; };
  const std::size_t d = c.cfg.dims.dim, f = c.cfg.dims.ffn;
  const Shape shapes[] = {{"decode (1 row)", 1, f, d}, {"prefill (64 rows)", 64, f, d}};
  c.md << "| weights | rows | float act, scalar | float act, AVX2 | int act, scalar | int act, AVX2 | int vs float act (AVX2) |\n|---|---|---|---|---|---|---|\n";
  ember::set_num_threads(1);
  for (int bits : {8, 4})
    for (const auto& s : shapes) {
      std::vector<float> a(s.m * s.k), w(s.n * s.k), cf(s.m * s.n), ci(s.m * s.n);
      for (std::size_t i = 0; i < a.size(); ++i) a[i] = float((i * 31) % 17) / 17.0f - 0.5f;
      for (std::size_t i = 0; i < w.size(); ++i) w[i] = float((i * 13) % 19) / 19.0f - 0.5f;
      const auto q = ember::QMatrix::quantize(w.data(), s.n, s.k, bits, 32);
      auto qi = q;
      qi.set_int_activations(true);
      const double flops = 2.0 * double(s.m) * double(s.n) * double(s.k);
      const std::size_t reps = std::max<std::size_t>(1, std::size_t(2e8 / flops));
      auto timed = [&](const ember::QMatrix& mat, bool scalar) { return [&, scalar] {
        ember::kernels::force_scalar(scalar);
        auto t0 = Clock::now();
        for (std::size_t r = 0; r < reps; ++r) mat.matmul(a.data(), cf.data(), s.m);
        const double g = flops * double(reps) / (ms_since(t0) * 1e6);
        ember::kernels::force_scalar(false);
        return g;
      }; };
      const auto r = interleaved({timed(q, true), timed(q, false), timed(qi, true), timed(qi, false)}, c.cfg.rounds, 1);
      ember::kernels::force_scalar(true); qi.matmul(a.data(), cf.data(), s.m);
      ember::kernels::force_scalar(false); qi.matmul(a.data(), ci.data(), s.m);
      c.md << "| " << bits << "-bit | " << s.m << " | " << range(r[0], "%.2f") << " | " << range(r[1], "%.2f") << " | " << range(r[2], "%.2f")
           << " | " << range(r[3], "%.2f") << " | " << fmt("%.2f", r[3].median / r[1].median) << "x |\n";
      c.check(cf == ci, std::to_string(bits) + "-bit integer kernels: scalar and AVX2 agree exactly (" + s.what + ")");
    }
  c.md << "\n";
}

void section_kvcache(Ctx& c) {
  c.md << "## KV cache: cached against recomputing the whole sequence\n\n";
  const auto m = c.load(c.cfg.dims, 1);
  const std::size_t n = c.cfg.decode;
  c.md << "Greedy decoding of " << n << " tokens after prompts of different lengths, one thread. Milliseconds per generated token, including processing the prompt (prefill) in both columns, median (min to max) of "
       << c.cfg.rounds << " rounds.\n\n| prompt length | uncached | cached | speedup |\n|---|---|---|---|\n";
  ember::set_num_threads(1);
  for (std::size_t len : {c.cfg.prompt / 4, c.cfg.prompt}) {
    if (len == 0 || len + n > c.cfg.dims.max_seq) continue;
    const Tokens p = prompt_ids(len, c.cfg.dims.vocab);
    Tokens a, b;
    bool same_all = true;
    const auto r = interleaved({[&] { auto t = Clock::now(); a = greedy_uncached(m, p, n); return ms_since(t) / double(n); },
                                [&] { auto t = Clock::now(); b = greedy_cached(m, p, n); same_all = same_all && a == b; return ms_since(t) / double(n); }}, c.cfg.rounds, 1);
    c.md << "| " << len << " | " << range(r[0]) << " | " << range(r[1], "%.3f") << " | " << fmt("%.1f", r[0].median / r[1].median) << "x |\n";
    c.check(same_all, "cached and uncached greedy tokens are identical (prompt " + std::to_string(len) + ")");
  }
  c.md << "\n";
}

void section_quant(Ctx& c) {
  c.md << "## Quantization: memory and decode speed\n\n";
  ember::set_num_threads(1);
  std::vector<ember::Model> models;
  const ember::QuantOptions opts[] = {{0, 32, false}, {8, 32, false}, {4, 32, false}, {8, 32, true}, {4, 32, true}};
  constexpr std::size_t N = 5;
  for (const auto& o : opts) models.push_back(c.load(c.cfg.dims, 1, o));
  const Tokens p = prompt_ids(c.cfg.prompt, c.cfg.dims.vocab);
  std::vector<Tokens> out(N);
  std::vector<std::function<double()>> fns;
  for (std::size_t i = 0; i < N; ++i)
    fns.push_back([&, i] { auto t = Clock::now(); out[i] = greedy_cached(models[i], p, c.cfg.decode); return ms_since(t) / double(c.cfg.decode); });
  const auto r = interleaved(fns, c.cfg.rounds, 1);
  c.md << "Weights read per token, and decode time per token including a " << c.cfg.prompt << "-token prompt's prefill amortised over "
       << c.cfg.decode << " tokens (so it overstates decode alone). One thread. \"Agreement\" is the share of greedy tokens equal to the float32 model's on a *random* model, "
          "whose logits are near-ties, so it says little about real quality: perplexity on trained models is measured by `ember_eval` (see Quantization in the README).\n\n"
          "| weights | bytes | vs float32 | ms per token | speedup | agreement with float32 |\n|---|---|---|---|---|---|\n";
  const char* names[] = {"float32", "8-bit, group 32", "4-bit, group 32", "8-bit + int8 activations", "4-bit + int8 activations"};
  for (std::size_t i = 0; i < N; ++i) {
    std::size_t same = 0;
    for (std::size_t t = 0; t < out[0].size(); ++t) same += out[i][t] == out[0][t];
    c.md << "| " << names[i] << " | " << models[i].weight_bytes() << " | " << fmt("%.2f", double(models[i].weight_bytes()) / double(models[0].weight_bytes()))
         << "x | " << range(r[i], "%.3f") << " | " << fmt("%.2f", r[0].median / r[i].median) << "x | " << fmt("%.0f", 100.0 * double(same) / double(out[0].size())) << "% |\n";
  }
  c.check(models[2].weight_bytes() < models[1].weight_bytes() && models[1].weight_bytes() < models[0].weight_bytes(), "weight bytes fall from float32 to 8-bit to 4-bit");
  c.md << "\n";
}

void section_threads(Ctx& c) {
  if (c.cfg.threads.empty() || c.cfg.threads[0] != 1) throw std::invalid_argument("the first thread count must be 1 (it is the baseline for the speedup column)");
  c.md << "## Threads: decode and prefill scaling\n\n";
  const auto m = c.load(c.cfg.dims, 1);
  const Tokens p = prompt_ids(c.cfg.prompt, c.cfg.dims.vocab);
  std::vector<std::function<double()>> dec, pre;
  std::vector<Tokens> out(c.cfg.threads.size());
  bool out_changed = false;
  for (std::size_t i = 0; i < c.cfg.threads.size(); ++i) {
    const std::size_t th = c.cfg.threads[i];
    dec.push_back([&, i, th] { ember::set_num_threads(th); ember::KVCache kv(m.config(), p.size() + c.cfg.decode); std::int32_t t = argmax_last(m.forward(p, kv), m.config().vocab);
      Tokens o; auto t0 = Clock::now();
      for (std::size_t s = 0; s < c.cfg.decode; ++s) { t = argmax_last(m.forward(std::span<const std::int32_t>(&t, 1), kv), m.config().vocab); o.push_back(t); }
      if (out[i].empty()) out[i] = o; else if (out[i] != o) out_changed = true; return ms_since(t0) / double(c.cfg.decode); });
    pre.push_back([&, th] { ember::set_num_threads(th); ember::KVCache kv(m.config(), p.size()); auto t0 = Clock::now(); m.forward(p, kv); return ms_since(t0); });
  }
  const auto d = interleaved(dec, c.cfg.rounds, 1), f = interleaved(pre, c.cfg.rounds, 1);
  ember::set_num_threads(1);
  c.md << "Float32 weights. This machine reports " << ember::hardware_threads() << " hardware threads.\n\n| threads | decode ms per token | decode speedup | prefill ms (" << c.cfg.prompt << " tokens) | prefill speedup |\n|---|---|---|---|---|\n";
  for (std::size_t i = 0; i < c.cfg.threads.size(); ++i)
    c.md << "| " << c.cfg.threads[i] << " | " << range(d[i], "%.3f") << " | " << fmt("%.2f", d[0].median / d[i].median) << "x | " << range(f[i], "%.1f") << " | " << fmt("%.2f", f[0].median / f[i].median) << "x |\n";
  bool same = !out_changed;
  for (const auto& o : out) same = same && o == out[0];
  c.check(same, "greedy tokens are identical for every thread count");
  c.md << "\n";
}

void section_speculative(Ctx& c) {
  c.md << "## Speculative decoding\n\n";
  ember::set_num_threads(1);
  const auto target = c.load(c.cfg.dims, 1);
  // Draft 1: the target's own first layers with its embeddings and final norm (cheap, and related to the target).
  // Draft 2: a 4-bit copy of the target (related, but costs as much per step). Draft 3: an unrelated random model of the same size as draft 1 (acceptance floor).
  Dims dd = c.cfg.dims;
  dd.layers = std::min(c.cfg.draft_layers, c.cfg.dims.layers);
  auto w = make_weights(c.cfg.dims, 1);
  Weights wd;
  for (auto& [name, v] : w.w)
    if (name.rfind("layers.", 0) != 0 || std::stoul(name.substr(7)) < dd.layers) wd.w[name] = v;
  struct Draft { std::string name; ember::Model m; };
  std::vector<Draft> drafts;
  drafts.push_back({"first " + std::to_string(dd.layers) + " layers of the target", write_and_load(make_file(dd, wd), "benchd" + std::to_string(::getpid()) + "_" + std::to_string(c.tag++))});
  drafts.push_back({"4-bit copy of the target", c.load(c.cfg.dims, 1, {4, 32})});
  drafts.push_back({"unrelated random model, " + std::to_string(dd.layers) + " layers", c.load(dd, 99)});
  const Tokens p = prompt_ids(c.cfg.prompt, c.cfg.dims.vocab);
  const std::size_t n = c.cfg.decode;
  Tokens want;
  struct Row { std::string draft; std::size_t k; Summary t; double accept = 0, per_round = 0; bool same = true; };
  std::vector<Row> rows;
  std::vector<std::function<double()>> fns;
  fns.push_back([&] { auto t = Clock::now(); want = greedy_cached(target, p, n); return ms_since(t) / double(n); });
  for (auto& d : drafts)
    for (std::size_t k : c.cfg.spec_k) {
      rows.push_back({d.name, k, {}, 0, 0, true});
      const std::size_t idx = rows.size() - 1;
      fns.push_back([&, idx, k] {
        ember::SpecStats st; auto t = Clock::now();
        const Tokens got = ember::generate_speculative(target, drafts[idx / c.cfg.spec_k.size()].m, p, n, k, &st);
        const double ms = ms_since(t) / double(n);
        rows[idx].same = rows[idx].same && got == want;
        rows[idx].accept = st.acceptance_rate();
        rows[idx].per_round = st.rounds ? double(got.size()) / double(st.rounds) : 0;
        return ms; });
    }
  const auto r = interleaved(fns, c.cfg.rounds, 1);
  c.md << "Target: the benchmark model. " << n << " greedy tokens after a " << c.cfg.prompt << "-token prompt, one thread, ms per token (median, min to max). "
          "The target's weights are random, so no draft can have learned them: the first-layers draft agrees only as far as a truncated random network resembles the full one. "
          "Real acceptance rates need trained models (see Speculative decoding in the README).\n\n"
          "| draft | k | acceptance | tokens per round | ms per token | speedup |\n|---|---|---|---|---|---|\n"
          "| (none: plain decoding) | | | 1 | " << range(r[0], "%.3f") << " | 1.00x |\n";
  for (std::size_t i = 0; i < rows.size(); ++i) {
    c.md << "| " << rows[i].draft << " | " << rows[i].k << " | " << fmt("%.2f", rows[i].accept) << " | " << fmt("%.2f", rows[i].per_round) << " | " << range(r[i + 1], "%.3f")
         << " | " << fmt("%.2f", r[0].median / r[i + 1].median) << "x |\n";
    c.check(rows[i].same, "speculative output equals plain greedy output (" + rows[i].draft + ", k=" + std::to_string(rows[i].k) + ")");
  }
  c.md << "\n";
}

void section_batching(Ctx& c) {
  c.md << "## Continuous batching: many requests at once\n\n";
  ember::set_num_threads(1);
  const auto m = c.load(c.cfg.dims, 1);
  const std::size_t R = c.cfg.requests, np = c.cfg.request_prompt, nn = c.cfg.request_new;
  if (np + nn > c.cfg.dims.max_seq) throw std::invalid_argument("request prompt + new tokens must fit in max_seq");
  std::vector<Tokens> prompts, solo(R);
  for (std::size_t i = 0; i < R; ++i) prompts.push_back(prompt_ids(np, c.cfg.dims.vocab, i + 1));
  std::vector<Tokens> got(R);
  auto serve = [&](std::size_t batch) {
    ember::SchedulerConfig sc; sc.max_batch = batch; sc.max_queue = R; sc.kv_budget_bytes = std::size_t(1) << 30;
    ember::Scheduler s(m, sc);
    std::map<ember::RequestId, std::size_t> idx;
    for (std::size_t i = 0; i < R; ++i) { ember::Request rq; rq.prompt = prompts[i]; rq.max_new = nn; idx[s.submit(rq)] = i; }
    for (auto& g : got) g.clear();
    std::vector<ember::Event> ev;
    while (!s.idle()) {
      ev.clear(); s.step(ev);
      for (auto& e : ev) if (e.reason == ember::FinishReason::None) got[idx.at(e.id)].push_back(e.token);
    }
    return s.stats();
  };
  for (std::size_t i = 0; i < R; ++i) solo[i] = greedy_cached(m, prompts[i], nn);
  std::vector<std::function<double()>> fns;
  std::vector<double> mean_batch(c.cfg.batch_sizes.size());
  std::vector<bool> same(c.cfg.batch_sizes.size(), true);
  fns.push_back([&] { auto t = Clock::now(); for (std::size_t i = 0; i < R; ++i) greedy_cached(m, prompts[i], nn); return double(R * nn) / (ms_since(t) / 1e3); });
  for (std::size_t j = 0; j < c.cfg.batch_sizes.size(); ++j)
    fns.push_back([&, j] { auto t = Clock::now(); const auto st = serve(c.cfg.batch_sizes[j]); const double s = ms_since(t) / 1e3;
      mean_batch[j] = st.steps ? double(st.decode_rows) / double(st.steps) : 0;
      bool ok = true; for (std::size_t i = 0; i < R; ++i) ok = ok && got[i] == solo[i];
      same[j] = same[j] && ok; return double(st.tokens) / s; });
  const auto r = interleaved(fns, c.cfg.rounds, 1);
  c.md << R << " requests submitted at once, each a " << np << "-token prompt and " << nn << " greedy tokens, one thread. Throughput is generated tokens per second over the whole run (median, min to max); "
          "\"mean batch\" is the average number of sequences decoded per scheduler step.\n\n| serving | tokens/s | speedup | mean batch |\n|---|---|---|---|\n| one request after another (`generate`) | " << range(r[0], "%.0f") << " | 1.00x | 1 |\n";
  for (std::size_t j = 0; j < c.cfg.batch_sizes.size(); ++j) {
    c.md << "| scheduler, max batch " << c.cfg.batch_sizes[j] << " | " << range(r[j + 1], "%.0f") << " | " << fmt("%.2f", r[j + 1].median / r[0].median) << "x | " << fmt("%.1f", mean_batch[j]) << " |\n";
    c.check(same[j], "scheduler output equals each request run alone (max batch " + std::to_string(c.cfg.batch_sizes[j]) + ")");
  }
  c.md << "\n";
}

// A long prompt arrives while short requests are decoding. For each prefill chunk size: the longest and the 95th-percentile
// delay between consecutive tokens of the running requests from the moment the prompt arrives, and the long request's time to first token.
void section_chunking(Ctx& c) {
  c.md << "## Chunked prompt processing: a long prompt arriving in the middle of decoding\n\n";
  ember::set_num_threads(1);
  const auto m = c.load(c.cfg.dims, 1);
  const std::size_t R = c.cfg.runners, L = c.cfg.long_prompt, nn = c.cfg.runner_new, warm = 4;
  if (L + 2 > c.cfg.dims.max_seq || 8 + nn > c.cfg.dims.max_seq) throw std::invalid_argument("chunking prompts must fit in max_seq");
  if (nn <= warm + 2) throw std::invalid_argument("runner_new is too small");
  struct Row { double worst = 0, p95 = 0, ttft = 0, total = 0; };
  std::vector<Tokens> reference;
  std::vector<bool> same(c.cfg.chunk_sizes.size(), true);
  auto serve = [&](std::size_t chunk, std::size_t j) {
    ember::SchedulerConfig sc; sc.max_batch = R + 1; sc.max_queue = R + 1; sc.kv_budget_bytes = std::size_t(1) << 30;
    sc.prefill_chunk = chunk; sc.prefix_sharing = false;
    ember::Scheduler s(m, sc);
    std::map<ember::RequestId, std::size_t> idx;
    for (std::size_t i = 0; i < R; ++i) { ember::Request rq; rq.prompt = prompt_ids(8, c.cfg.dims.vocab, i + 1); rq.max_new = nn; idx[s.submit(rq)] = i; }
    ember::Request big; big.prompt = prompt_ids(L, c.cfg.dims.vocab, 99); big.max_new = 2;
    std::vector<Tokens> out(R + 1);
    std::vector<double> gaps;
    std::vector<ember::Event> ev;
    std::vector<double> last(R, 0);
    bool submitted = false;
    double t_submit = 0, ttft = 0;
    const auto t0 = Clock::now();
    while (!s.idle()) {
      ev.clear(); s.step(ev);
      const double now = ms_since(t0);
      for (auto& e : ev) {
        if (e.reason != ember::FinishReason::None) continue;
        const std::size_t i = idx.at(e.id);
        out[i].push_back(e.token);
        if (i < R) { if (submitted && last[i] > 0) gaps.push_back(now - last[i]); last[i] = now; }
        else if (ttft == 0) ttft = now - t_submit;
      }
      if (!submitted && out[0].size() >= warm) {  // runners are decoding: the long prompt arrives now
        submitted = true; t_submit = ms_since(t0); idx[s.submit(big)] = R;
        for (auto& l : last) l = t_submit;
      }
    }
    if (j == 0 && reference.empty()) reference = out;
    same[j] = same[j] && out == reference;
    std::sort(gaps.begin(), gaps.end());
    return Row{gaps.empty() ? 0 : gaps.back(), gaps.empty() ? 0 : gaps[std::min(gaps.size() - 1, std::size_t(0.95 * double(gaps.size())))], ttft, ms_since(t0)};
  };
  const std::size_t K = c.cfg.chunk_sizes.size();
  std::vector<std::vector<double>> worst(K), p95(K), ttft(K), total(K);
  for (std::size_t r = 0; r < c.cfg.rounds + 1; ++r)  // round 0 is a warm-up
    for (std::size_t j = 0; j < K; ++j) {
      const Row row = serve(c.cfg.chunk_sizes[j], j);
      if (r == 0) continue;
      worst[j].push_back(row.worst); p95[j].push_back(row.p95); ttft[j].push_back(row.ttft); total[j].push_back(row.total);
    }
  c.md << R << " requests (8-token prompts, " << nn << " greedy tokens) are decoding; after the first has " << warm << " tokens a " << L << "-token prompt (2 new tokens) arrives, one thread. "
          "Delay between tokens is measured for the running requests from the moment the long prompt arrives; "
          "time to first token is the long request's (median, min to max over rounds, milliseconds).\n\n"
          "| prefill chunk | worst delay between tokens | 95th percentile delay | time to first token (long prompt) | whole run |\n|---|---|---|---|---|\n";
  for (std::size_t j = 0; j < K; ++j) {
    const std::size_t ch = c.cfg.chunk_sizes[j];
    c.md << "| " << (ch == 0 ? std::string("whole prompt") : std::to_string(ch)) << " | " << range(summarize(worst[j]), "%.1f") << " | " << range(summarize(p95[j]), "%.1f")
         << " | " << range(summarize(ttft[j]), "%.1f") << " | " << range(summarize(total[j]), "%.0f") << " |\n";
    c.check(same[j], "tokens of every request are identical with prefill chunk " + (ch == 0 ? std::string("0 (whole prompt)") : std::to_string(ch)) + " and with the whole prompt in one step");
  }
  c.md << "\n";
}

}  // namespace

Report run(const Config& cfg, const std::vector<std::string>& sections) {
  struct Restore { std::size_t n = ember::num_threads(); ~Restore() { ember::set_num_threads(n); } } restore;
  Ctx c{cfg, {}, {}, {}, 0};
  const std::map<std::string, void (*)(Ctx&)> table = {{"kernels", section_kernels}, {"intkernels", section_intkernels}, {"kvcache", section_kvcache}, {"quant", section_quant},
                                                      {"threads", section_threads}, {"speculative", section_speculative}, {"batching", section_batching}, {"chunking", section_chunking}};
  for (const auto& s : sections) {
    auto it = table.find(s);
    if (it == table.end()) throw std::invalid_argument("unknown section " + s);
  }
  for (const auto& s : sections) { table.at(s)(c); c.flush(); }
  c.rep.markdown = c.md.str();
  return c.rep;
}

}  // namespace bench
