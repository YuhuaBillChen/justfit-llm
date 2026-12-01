// Inkling 2 correctness probe: runs InklingCore against a llama-perplexity
// KL-divergence base. usage: inkling-probe METALLIB GGUF KL_BASE [chunks [decode]]
#include "inkling/InklingCore.hpp"
#import <Metal/Metal.h>

#include <fstream>
#include <functional>
#include <iterator>
#include <sstream>

using namespace justfit::inkling;
using justfit::metal::MetalBackend;
using justfit::metal::MetalBuffer;
using justfit::metal::BufferStorage;

// "replay" input: the prompt's token ids on the first line, then one verify
// round per line: position, rows kept, the round's rows (anchor first).
struct ReplayRound { uint32_t pos = 0, keep = 0; std::vector<uint32_t> rows; };
static std::vector<uint32_t> readReplay(const char *path, std::vector<ReplayRound> &rounds) {
  std::ifstream in(path);
  std::string line;
  std::getline(in, line);
  std::istringstream ps(line);
  std::vector<uint32_t> prompt{std::istream_iterator<uint32_t>(ps), std::istream_iterator<uint32_t>()};
  while (std::getline(in, line)) {
    std::istringstream ls(line);
    ReplayRound r;
    if (!(ls >> r.pos >> r.keep))
      continue;
    r.rows.assign(std::istream_iterator<uint32_t>(ls), std::istream_iterator<uint32_t>());
    rounds.push_back(std::move(r));
  }
  return prompt;
}
static uint32_t replayLength(const char *path) {
  std::vector<ReplayRound> rounds;
  const auto prompt = readReplay(path, rounds);
  uint32_t end = uint32_t(prompt.size());
  for (const auto &r : rounds)
    end = std::max<uint32_t>(end, r.pos + uint32_t(r.rows.size()));
  return end + 16;
}

// These four teacher-forced positions occupy noncontiguous slots in DFS order.
static constexpr InklingTreePath kProbePath{4, {0, 1, 3, 5}};
static InklingDraftTree probeTree(std::span<const uint32_t> accepted, bool perturb, uint32_t vocab) {
  constexpr uint32_t parents[] = {0, 0, 1, 1, 3, 3, 3, 0};
  InklingDraftTree out;
  auto &tree = out.verify;
  tree = {};
  tree.rows = 8;
  tree.ancestors[0] = 1u;
  out.tokens.resize(tree.rows);
  for (uint32_t r = 0; r < tree.rows; ++r) {
    if (r) {
      const auto parent = parents[r];
      tree.parent[r] = parent;
      tree.depth[r] = tree.depth[parent] + 1;
      tree.ancestors[r] = tree.ancestors[parent] | (1u << r);
    }
    out.tokens[r] = (accepted[tree.depth[r]] + (perturb ? 7919u : 13u) * (r + 1u)) % vocab;
  }
  for (uint32_t j = 0; j < kProbePath.count; ++j)
    out.tokens[kProbePath.path[j]] = accepted[j];
  return out;
}

int main(int argc, char **argv) {
  if (argc >= 4 && std::string(argv[1]) == "pipeinfo") {
    // "pipeinfo METALLIB NAME...": per compute pipeline the thread limit the
    // compiler allows (falls as registers per thread rise) and static
    // threadgroup memory
    @autoreleasepool {
      id<MTLDevice> device = MTLCreateSystemDefaultDevice();
      NSError *error = nil;
      id<MTLLibrary> lib = [device newLibraryWithURL:[NSURL fileURLWithPath:@(argv[2])] error:&error];
      if (!lib) { std::fprintf(stderr, "metallib: %s\n", error.localizedDescription.UTF8String); return 1; }
      for (int a = 3; a < argc; ++a) {
        id<MTLFunction> fn = [lib newFunctionWithName:@(argv[a])];
        id<MTLComputePipelineState> ps = fn ? [device newComputePipelineStateWithFunction:fn error:&error] : nil;
        if (!ps) { std::printf("%s: unavailable\n", argv[a]); continue; }
        std::printf("%s: maxTotalThreadsPerThreadgroup %lu, threadExecutionWidth %lu, staticThreadgroupMemory %lu B\n", argv[a],
                    (unsigned long)ps.maxTotalThreadsPerThreadgroup, (unsigned long)ps.threadExecutionWidth,
                    (unsigned long)ps.staticThreadgroupMemoryLength);
      }
    }
    return 0;
  }
  if (argc < 4) {
    std::fprintf(stderr, "usage: %s METALLIB GGUF KL_BASE [chunks [decode]]\n", argv[0]);
    return 2;
  }
  try {
    std::ifstream in(argv[3], std::ios::binary);
    char magic[8];
    in.read(magic, 8);
    if (!in || std::memcmp(magic, "_logits_", 8) != 0)
      throw std::runtime_error("not a KL-divergence base");
    uint32_t nCtx = 0;
    int nVocab = 0, nChunk = 0;
    in.read(reinterpret_cast<char *>(&nCtx), 4);
    in.read(reinterpret_cast<char *>(&nVocab), 4);
    in.read(reinterpret_cast<char *>(&nChunk), 4);
    std::vector<int32_t> tokens(uint64_t(nCtx) * nChunk);
    in.read(reinterpret_cast<char *>(tokens.data()), tokens.size() * 4);
    const int chunks = argc > 4 ? std::min(nChunk, std::atoi(argv[4])) : nChunk;
    // "decode": prefill the first half, then one token per step (teacher forced)
    const bool decode = argc > 5 && std::string(argv[5]) == "decode";
    const bool spec = argc > 5 && std::string(argv[5]) == "spec";
    const uint32_t first = nCtx / 2;
    const uint64_t nv = 2 * ((uint64_t(nVocab) + 1) / 2) + 4;
    std::fprintf(stderr, "base: n_ctx %u vocab %d chunks %d (scoring %d)\n", nCtx, nVocab, nChunk, chunks);

    // two batches per chunk: the scored second half is the second batch
    const uint32_t batch = nCtx / 2;
    const bool prefprofInit = argc > 5 && std::string(argv[5]) == "prefprof";
    const bool fit = prefprofInit && std::getenv("INKLING_PROBE_FIT") != nullptr;
    const uint32_t maxRows = fit ? justfit::inkling::inklingPrefillRows()
                                : (prefprofInit ? std::max(batch, justfit::inkling::inklingPrefillRows()) : batch);
    MetalBackend backend(argv[1]);
    const char *draftDir = std::getenv("INKLING_DRAFT");
    const auto draftPath = draftDir ? std::filesystem::path(draftDir) : std::filesystem::path{};
    // The native DFlash2 loader uses WeightImages to own its staged weights.
    justfit::model::WeightImages draftImages(backend, "inkling-probe");
    InklingCore probe(backend, argv[2], maxRows, draftPath, &draftImages);
    const Config &cfg = probe.config();
    // the sequence's KV: engine paged storage, one layer per visit
    const char *kvEnv = std::getenv("INKLING_KV");
    const auto layout = probe.kvLayout(kvEnv && std::string(kvEnv) == "tq4" ? justfit::kv::Format::TQ4 : justfit::kv::Format::BFloat16);
    if (fit) {
      probe.allocateArenas();
      probe.fitHeap(layout.format);
      probe.printLedger(layout.format);
    }
    // "prefprof N": prefill N tokens in chunks, profile the last chunk without fit.
    const bool prefprof = argc > 5 && std::string(argv[5]) == "prefprof";
    const uint32_t profCtx = prefprof && argc > 6 ? uint32_t(std::atoi(argv[6])) : (argc > 7 && (std::string(argv[5]) == "gen" || std::string(argv[5]) == "score") ? 12288u
                             : argc > 7 && std::string(argv[5]) == "treereplay" ? uint32_t(std::atoi(argv[7]))
                             : argc > 7 && std::string(argv[5]) == "replay" ? replayLength(argv[6])
                             : argc > 8 && std::string(argv[5]) == "moeab" ? replayLength(argv[6]) + replayLength(argv[7]) : 0u);
    const uint32_t pagesNeeded = (std::max(nCtx, profCtx + 16) + justfit::kv::kPageTokens - 1) / justfit::kv::kPageTokens;
    const uint32_t extentPages = std::max(layout.extentPagesFor(pagesNeeded), layout.minimumExtentPages());
    const uint32_t pageCount = (pagesNeeded + extentPages - 1) / extentPages * extentPages;
    justfit::kv::PageStorage pages(
        backend, [](uint64_t, const std::function<void()> &op) { op(); return justfit::metal::AllocationResult{}; },
        layout, pageCount, extentPages);
    for (uint32_t e = 0; e < pageCount / extentPages; ++e)
      if (!pages.allocateExtent(e))
        throw std::runtime_error("KV extent allocation refused");
    std::vector<uint32_t> pageIds(pagesNeeded);
    for (uint32_t i = 0; i < pagesNeeded; ++i)
      pageIds[i] = i;
    MetalBuffer table = backend.allocateBuffer(pagesNeeded * sizeof(JustFitKvPage), BufferStorage::Shared, "kv-table");
    pages.writeEntries(pageIds, 0, table);
    InklingCore::Lane lane = probe.newLane(layout.format, pagesNeeded);
    std::fprintf(stderr, "kv: %u pages (%u per extent), %.2f GiB\n", pageCount, extentPages,
                 double(pageCount) * layout.bytesPerModelPage() / (1 << 30));
    if (prefprof && InklingCore::rowInjectTest()) {
      // 2.3 exactness: rows injected after the embedding norm equal the text path's
      std::vector<uint32_t> toks(profCtx);
      for (uint32_t i = 0; i < profCtx; ++i) toks[i] = tokens[i % tokens.size()];
      const uint32_t chunk = justfit::inkling::inklingPrefillRows(), W = cfg.width;
      struct Run { uint64_t hidden = 1469598103934665603ull, logits = 1469598103934665603ull; std::vector<float> rows; };
      auto run = [&](const std::vector<uint32_t> &t, uint32_t p, uint32_t n, const std::vector<float> *inject) {
        Run r;
        InklingCore::resetLane(lane);
        probe.captureEmbedded(true);
        uint32_t last = 0;
        for (uint32_t at = 0; at < profCtx; at += chunk) {
          const uint32_t m = std::min(chunk, profCtx - at);
          const uint32_t lo = std::max(p, at), hi = std::min(p + n, at + m);
          if (inject && lo < hi)
            probe.injectRows({{lo - at, hi - lo, std::vector<float>(inject->begin() + uint64_t(lo - p) * W, inject->begin() + uint64_t(hi - p) * W)}});
          probe.forward(std::vector<uint32_t>(t.begin() + at, t.begin() + at + m), at, lane, pages, table);
          r.hidden = probe.finalHiddenHash(r.hidden);
          if (lo < hi) {
            const auto rows = probe.capturedRows(lo - at, hi - lo);
            r.rows.insert(r.rows.end(), rows.begin(), rows.end());
          }
          last = m;
        }
        const std::vector<float> lg = probe.logits(last - 16, 16);
        const auto *lb = reinterpret_cast<const unsigned char *>(lg.data());
        for (size_t i = 0; i < lg.size() * 4; ++i) r.logits = (r.logits ^ lb[i]) * 1099511628211ull;
        probe.captureEmbedded(false);
        return r;
      };
      const char *spec = std::getenv("INKLING_INJECT_CASES");
      bool all = true;
      for (const char *s = spec ? spec : "0:1"; *s;) {
        const uint32_t p = uint32_t(std::strtoul(s, const_cast<char **>(&s), 10));
        if (*s == ':') ++s;
        const uint32_t n = uint32_t(std::strtoul(s, const_cast<char **>(&s), 10));
        if (*s == ',') ++s;
        const Run a = run(toks, p, n, nullptr);
        std::vector<uint32_t> placed = toks;
        std::fill(placed.begin() + p, placed.begin() + p + n, 200054u);
        const Run b = run(placed, p, n, &a.rows);
        const Run c = run(placed, p, n, nullptr);
        const bool rowsEqual = a.rows.size() == uint64_t(n) * W && b.rows.size() == a.rows.size() &&
                               std::memcmp(a.rows.data(), b.rows.data(), a.rows.size() * 4) == 0;
        const bool pass = rowsEqual && a.hidden == b.hidden && a.logits == b.logits && c.hidden != a.hidden;
        all = all && pass;
        std::printf("{\"case\":\"%u:%u\",\"rows_injected\":%zu,\"rows_bitwise_equal\":%s,"
                    "\"hidden\":[\"%016llx\",\"%016llx\",\"%016llx\"],\"logits\":[\"%016llx\",\"%016llx\",\"%016llx\"],"
                    "\"control_differs\":%s,\"pass\":%s}\n",
                    p, n, b.rows.size() / W, rowsEqual ? "true" : "false", (unsigned long long)a.hidden,
                    (unsigned long long)b.hidden, (unsigned long long)c.hidden, (unsigned long long)a.logits,
                    (unsigned long long)b.logits, (unsigned long long)c.logits, c.hidden != a.hidden ? "true" : "false",
                    pass ? "true" : "false");
        std::fflush(stdout);
      }
      std::printf("{\"all_pass\":%s}\n", all ? "true" : "false");
      return all ? 0 : 1;
    }
    if (prefprof) {
      const char *fixedEnv = std::getenv("INKLING_FIXED_ROUNDS");
      const int fixedRounds = fixedEnv ? std::atoi(fixedEnv) : 0;
      if (fixedEnv && (fixedRounds < 1 || fixedRounds > 32 || !fit || !probe.hasDraft()))
        throw std::invalid_argument("fixed rounds require a fitted native drafter and 1..32 rounds");
      std::vector<uint32_t> toks(profCtx);
      if (const char *inPath = std::getenv("INKLING_ATTR_INPUT"); inPath && *inPath) {
        std::vector<uint32_t> loaded;
        if (FILE *inf = std::fopen(inPath, "r")) {
          uint32_t v = 0;
          while (std::fscanf(inf, "%u", &v) == 1) loaded.push_back(v);
          std::fclose(inf);
        }
        if (loaded.empty())
          throw std::runtime_error(std::string("INKLING_ATTR_INPUT empty or unreadable: ") + inPath);
        if (fixedRounds && loaded.size() != profCtx)
          throw std::invalid_argument("fixed rounds require the exact prefix IDs");
        for (uint32_t i = 0; i < profCtx; ++i) toks[i] = loaded[i % loaded.size()];
      } else {
        for (uint32_t i = 0; i < profCtx; ++i) toks[i] = tokens[i % tokens.size()];
      }
      InklingCore::resetLane(lane);
      const auto t0 = std::chrono::steady_clock::now();
      const bool fast = std::getenv("INKLING_PROF_FAST") != nullptr;
      const uint32_t chunk = justfit::inkling::inklingPrefillRows();
      const uint32_t tfSteps = std::getenv("INKLING_VERIFY_TF") ? uint32_t(std::atoi(std::getenv("INKLING_VERIFY_TF"))) : 0u;
      const bool tfTree = tfSteps && std::getenv("INKLING_VERIFY_TF_TREE");
      const uint32_t tfStride = tfTree ? 4u : 8u;
      if (uint64_t(tfStride) * tfSteps >= profCtx)
        throw std::invalid_argument("teacher-forced rounds exceed the input context");
      const uint32_t pfEnd = profCtx - tfStride * tfSteps;
      const uint32_t reject = std::getenv("INKLING_HOT_REJECT") ? uint32_t(std::atoi(std::getenv("INKLING_HOT_REJECT"))) : 0u;
      const uint32_t saveAt = std::getenv("INKLING_HOT_SAVE_AT") ? uint32_t(std::atoi(std::getenv("INKLING_HOT_SAVE_AT"))) : 0u;
      std::vector<std::byte> saved;
      auto runFrom = [&](InklingCore::Lane &curLane, uint32_t from, const char *outPath) {
        const uint32_t pfStop = reject ? pfEnd - 3u : pfEnd;
        uint32_t anchor = 0;
        uint64_t anchorHash = 1469598103934665603ull;
        uint64_t all = 1469598103934665603ull;
        for (uint32_t at = fast ? (pfStop - 1) / chunk * chunk : from; at < pfStop; at += chunk) {
          const uint32_t n = std::min(chunk, pfStop - at);
          if (at + n == profCtx) {
            const auto t1 = std::chrono::steady_clock::now();
            std::printf("prefill %u tokens: %.1f s (%.1f tok/s)\n", at,
                        std::chrono::duration<double>(t1 - t0).count(), at / std::chrono::duration<double>(t1 - t0).count());
            if (!fit) probe.setProfile(true);
          }
          if (fit) std::fprintf(stderr, "HEAP_PREFILL start=%u rows=%u\n", at, n);
          probe.prefillPhase = fixedRounds || tfTree;
          probe.forward(std::vector<uint32_t>(toks.begin() + at, toks.begin() + at + n), at, curLane, pages, table);
          probe.prefillPhase = false;
          if (fixedRounds && at + n == pfStop) {
            // As in the service, select before draftAppend reuses target scratch.
            const auto logits = probe.logits(n - 1, 1);
            const auto end = logits.begin() + cfg.vocabUnpadded;
            if (!std::all_of(logits.begin(), end, [](float x) { return std::isfinite(x); }))
              throw std::runtime_error("nonfinite fixed state anchor logits");
            anchor = uint32_t(std::max_element(logits.begin(), end) - logits.begin());
            const auto *bytes = reinterpret_cast<const unsigned char *>(logits.data());
            for (uint64_t i = 0; i < uint64_t(cfg.vocabUnpadded) * sizeof(float); ++i)
              anchorHash = (anchorHash ^ bytes[i]) * 1099511628211ull;
          }
          if (std::getenv("INKLING_ATTR_HASH")) {
            all = probe.finalHiddenHash(all);
            if (at + n == pfStop) {
              std::printf("ATTR final hidden hash, all %u rows: %016llx\n", pfStop, (unsigned long long)all);
              const uint32_t h = std::min<uint32_t>(16, n);
              const std::vector<float> lg = probe.logits(n - h, h);
              uint64_t lfnv = 1469598103934665603ull;
              const auto *lb = reinterpret_cast<const unsigned char *>(lg.data());
              for (size_t i = 0; i < lg.size() * sizeof(float); ++i)
                lfnv = (lfnv ^ lb[i]) * 1099511628211ull;
              std::printf("ATTR logits hash last %u rows: %016llx\n", h, (unsigned long long)lfnv);
              std::fflush(stdout);
            }
          }
          if (probe.hasDraft())
            probe.draftAppend(curLane, pages, table, at, n);
          if (saveAt && at + n == saveAt && from == 0) {
            saved.resize(InklingCore::laneStateBytes(curLane));
            InklingCore::saveLane(curLane, saved.data());
            std::printf("hot: lane state saved at %u (%zu bytes)\n", saveAt, saved.size());
          }
        }
        if (reject) {
          std::vector<uint32_t> rows(toks.begin() + (pfEnd - 3), toks.begin() + pfEnd);
          uint64_t x = 0x9E3779B97F4A7C15ull * reject;
          for (int i = 0; i < 5; ++i) {
            x = x * 6364136223846793005ull + 1442695040888963407ull;
            rows.push_back(uint32_t((x >> 33) % uint64_t(cfg.vocabUnpadded)));
          }
          const char *rd = std::getenv("INKLING_HOT_REJECT_DUMP");
          if (rd) {
            std::printf("hot: round tokens");
            for (uint32_t t : rows) std::printf(" %u", t);
            std::printf("\n");
            probe.setVisitDump(true);
          }
          probe.forward(rows, pfEnd - 3, curLane, pages, table, true);
          InklingTreePath kept3{};
          kept3.count = 3;
          for (uint32_t i = 0; i < 3; ++i) kept3.path[i] = i;
          if (rd) {
            probe.dumpTreeState(std::string(rd) + "-pre.bin", curLane, pages, table, pfEnd - 3, kept3);
            probe.setVisitDump(false);
          }
          if (const char *lp = std::getenv("INKLING_HOT_REJECT_LOGITS")) {
            const std::vector<float> kept = probe.logits(0, 3);
            FILE *lf = std::fopen(lp, "wb");
            std::fwrite(kept.data(), 4, kept.size(), lf);
            std::fclose(lf);
          }
          probe.commitVerify(curLane, 3);
          if (rd)
            probe.dumpTreeState(std::string(rd) + "-post.bin", curLane, pages, table, pfEnd - 3, kept3);
          std::printf("hot: rejected round at %u (junk seed %u)\n", pfEnd - 3, reject);
        }
        if (fixedRounds) {
          std::vector<std::byte> state(InklingCore::laneStateBytes(curLane));
          InklingCore::saveLane(curLane, state.data());
          std::printf("FIXED pos=%u anchor=%u anchor_fnv=%016llx snapshot=%zu tree=%d fast=%d\n",
                      pfEnd, anchor, static_cast<unsigned long long>(anchorHash), state.size(), probe.usesDFlash(),
                      InklingCore::treeFastVerify());
          const auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
          const bool dispatchProfile = std::getenv("INKLING_DISPATCH_LIST") != nullptr;
          std::vector<uint32_t> initialRows, initialTarget;
          InklingTreePath initialPath{};
          for (int trial = 0; trial < fixedRounds + (dispatchProfile ? 1 : 0); ++trial) {
            InklingCore::loadLane(curLane, state.data());
            const bool measuringDispatches = trial == fixedRounds;
            if (measuringDispatches)
              probe.setProfile(true);
            const auto t0 = std::chrono::steady_clock::now();
            const auto proposal = probe.draft(curLane, pages, table, anchor, pfEnd);
            const auto t1 = std::chrono::steady_clock::now();
            InklingDraftTree tree;
            std::vector<uint32_t> rows{anchor};
            const bool dflash = probe.usesDFlash();
            if (dflash) {
              tree = buildInklingDraftTree(probe.dflashTreeScores(), anchor, 8, kInklingDFlashSoftcap);
              rows = tree.tokens;
            } else {
              rows.insert(rows.end(), proposal.begin(), proposal.end());
            }
            if (rows.size() != 8)
              throw std::runtime_error("fixed draft did not yield eight real rows");
            const auto t2 = std::chrono::steady_clock::now();
            probe.fuseArgmaxIntoNextForward(!dflash || InklingCore::treeFastVerify());
            if (dflash)
              probe.forwardTree(rows, pfEnd, curLane, pages, table, tree.verify);
            else
              probe.forward(rows, pfEnd, curLane, pages, table, true);
            const auto t3 = std::chrono::steady_clock::now();
            const auto target = probe.argmaxRows(0, 8);
            const auto t4 = std::chrono::steady_clock::now();
            InklingTreePath kept{};
            kept.count = 1;
            for (uint32_t row = 0;;) {
              uint32_t next = 0;
              for (uint32_t r = row + 1; r < rows.size() && !next; ++r)
                if ((dflash ? tree.verify.parent[r] == row : r == row + 1) && rows[r] == target[row])
                  next = r;
              if (!next)
                break;
              kept.path[kept.count++] = next;
              row = next;
            }
            const auto t5 = std::chrono::steady_clock::now();
            if (dflash)
              probe.commitTree(curLane, pages, table, pfEnd, kept, true);
            else
              probe.commitAndAppend(curLane, pages, table, pfEnd, kept.count);
            const auto t6 = std::chrono::steady_clock::now();
            if (trial == 0) {
              initialRows = rows;
              initialTarget = target;
              initialPath = kept;
            } else if (rows != initialRows || target != initialTarget || kept.count != initialPath.count ||
                       !std::equal(kept.path, kept.path + kept.count, initialPath.path)) {
              throw std::runtime_error("fixed state replay changed its draft, target or commit path");
            }
            std::printf("FIXED_ROUND trial=%d prof=%d width=8 keep=%u last_slot=%u draft=%.4f selector=%.4f "
                        "verify=%.4f argmax_wait=%.4f accept=%.4f commit=%.4f total=%.4f\n",
                        trial, measuringDispatches, kept.count, kept.path[kept.count - 1], ms(t0, t1), ms(t1, t2),
                        ms(t2, t3), ms(t3, t4), ms(t4, t5), ms(t5, t6), ms(t0, t6));
            for (uint32_t r = 0; trial == 0 && r < rows.size(); ++r)
              std::printf("FIXED_ROW row=%u id=%u target=%u parent=%u\n", r, rows[r], target[r],
                          dflash ? tree.verify.parent[r] : (r ? r - 1 : 0));
            std::fflush(stdout);
          }
          if (dispatchProfile && probe.usesDFlash() && InklingCore::treeFastVerify()) {
            // Perturb only rejected sibling tokens at the same 22K prefix.
            const uint32_t accepted[] = {anchor, toks[pfEnd - 3], toks[pfEnd - 2], toks[pfEnd - 1]};
            struct Witness { std::vector<float> firstAttention, logits; };
            const auto run = [&](bool perturb) {
              InklingCore::loadLane(curLane, state.data());
              const auto tree = probeTree(accepted, perturb, cfg.vocabUnpadded);
              probe.setVisitDump(true);
              probe.forwardTree(tree.tokens, pfEnd, curLane, pages, table, tree.verify);
              probe.setVisitDump(false);
              Witness observed;
              for (uint32_t j = 0; j < kProbePath.count; ++j) {
                const auto row = probe.visitAttention(0, kProbePath.path[j]);
                observed.firstAttention.insert(observed.firstAttention.end(), row.begin(), row.end());
              }
              observed.logits = probe.logits(0, 8);
              return observed;
            };
            const auto original = run(false), perturbed = run(true);
            const bool sameAttention = std::memcmp(original.firstAttention.data(), perturbed.firstAttention.data(),
                                                   original.firstAttention.size() * sizeof(float)) == 0;
            uint32_t logitChanges = 0;
            for (uint32_t j = 0; j < kProbePath.count; ++j) {
              const uint64_t offset = uint64_t(kProbePath.path[j]) * cfg.vocab;
              for (uint32_t v = 0; v < cfg.vocabUnpadded; ++v) {
                const float a = original.logits[offset + v], b = perturbed.logits[offset + v];
                if (!std::isfinite(a) || !std::isfinite(b))
                  throw std::runtime_error("nonfinite retained tree logits");
                logitChanges += a != b;
              }
            }
            std::printf("FIXED_MASK kept=%u changed=4 vocab=%u first_attention_identical=%d changed_logits=%u\n",
                        kProbePath.count, cfg.vocab, sameAttention, logitChanges);
            std::fflush(stdout);
            if (!sameAttention)
              throw std::runtime_error("rejected siblings changed first-visit retained attention");
          }
        }
        if (tfSteps) {
          FILE *lo = std::fopen(outPath, "wb");
          FILE *lr = std::getenv("INKLING_TF_REF") ? std::fopen(std::getenv("INKLING_TF_REF"), "rb") : nullptr;
          if (!lo || (std::getenv("INKLING_TF_REF") && !lr))
            throw std::runtime_error("tf output/reference unavailable");
          const uint32_t V = cfg.vocabUnpadded;
          std::vector<float> ref(cfg.vocab);
          for (uint32_t st = 0; st < tfSteps; ++st) {
            const uint32_t at = pfEnd + tfStride * st;
            if (tfTree) {
              const auto tree = probeTree({toks.data() + at, tfStride}, std::getenv("INKLING_TF_TREE_PERTURB") != nullptr, V);
              probe.forwardTree(tree.tokens, at, curLane, pages, table, tree.verify);
            } else {
              probe.forward(std::vector<uint32_t>(toks.begin() + at, toks.begin() + at + 8), at, curLane, pages, table);
            }
            const std::vector<float> lg = probe.logits(0, 8);
            if (tfTree)
              probe.commitTree(curLane, pages, table, at, kProbePath);
            for (uint32_t j = 0; j < tfStride; ++j) {
              const float *x = lg.data() + uint64_t(tfTree ? kProbePath.path[j] : j) * cfg.vocab;
              if (!lr) {
                if (std::fwrite(x, sizeof(float), cfg.vocab, lo) != cfg.vocab)
                  throw std::runtime_error("tf output short write");
                continue;
              }
              if (std::fread(ref.data(), 4, cfg.vocab, lr) != cfg.vocab)
                throw std::runtime_error("tf ref short");
              auto lse = [&](const float *v) {
                const double m = *std::max_element(v, v + V);
                double t = 0;
                for (uint32_t i = 0; i < V; ++i) t += std::exp(double(v[i]) - m);
                return m + std::log(t);
              };
              const double lr0 = lse(ref.data()), lx0 = lse(x);
              double kl = 0;
              uint32_t tr = 0, tx = 0;
              for (uint32_t i = 0; i < V; ++i) {
                const double a = double(ref[i]) - lr0, b = double(x[i]) - lx0;
                kl += std::exp(a) * (a - b);
                if (ref[i] > ref[tr]) tr = i;
                if (x[i] > x[tx]) tx = i;
              }
              const uint32_t pos = at + j;
              const int64_t nxt = pos + 1 < profCtx ? int64_t(toks[pos + 1]) : -1;
              std::fprintf(lo, "{\"pos\":%u,\"kl\":%.6g,\"top_ref\":%u,\"top\":%u,\"nll_ref\":%.6g,\"nll\":%.6g}\n",
                           pos, kl, tr, tx,
                           nxt >= 0 ? lr0 - double(ref[nxt]) : -1.0, nxt >= 0 ? lx0 - double(x[nxt]) : -1.0);
            }
          }
          std::fclose(lo);
          if (lr) std::fclose(lr);
          std::printf("verify TF: %u steps of 8 rows from %u, %u scored per step, tree=%d\n",
                      tfSteps, pfEnd, tfStride, tfTree);
        }
      };
      runFrom(lane, 0, std::getenv("INKLING_TF_OUT"));
      if (saveAt) {
        if (saved.empty())
          throw std::runtime_error("INKLING_HOT_SAVE_AT is not a prefill chunk end");
        InklingCore::Lane second = probe.newLane(layout.format, pagesNeeded);
        InklingCore::loadLane(second, saved.data());
        runFrom(second, saveAt, std::getenv("INKLING_TF_OUT2"));
        std::printf("hot: second lane from %u\n", saveAt);
      }
      probe.printProfile();
      if (std::getenv("INKLING_KV_CORR")) {
        // cross-pass K/V similarity of the looped global layers (11, 17) over the last 4096 positions
        const uint32_t n = std::min<uint32_t>(4096, profCtx), s0 = profCtx - n;
        const uint32_t W = cfg.kvHeads * 128;
        auto stats = [&](const std::string &what, const std::vector<float> &a, const std::vector<float> &b) {
          double num = 0, den = 0, cs = 0, best = 0;
          for (uint64_t r = 0; r < uint64_t(n) * cfg.kvHeads; ++r) {
            const float *x = a.data() + r * 128, *y = b.data() + r * 128;
            double xy = 0, xx = 0, yy = 0, dd = 0;
            for (int k = 0; k < 128; ++k) {
              xy += x[k] * y[k]; xx += x[k] * x[k]; yy += y[k] * y[k]; dd += (x[k] - y[k]) * (x[k] - y[k]);
            }
            num += dd; den += xx; cs += xy / std::sqrt(xx * yy + 1e-30);
            best += xx - xy * xy / (yy + 1e-30);
          }
          std::printf("kvcorr %-26s cos %.4f  rel.resid %.4f  rel.resid(scaled) %.4f\n", what.c_str(),
                      cs / (double(n) * cfg.kvHeads), std::sqrt(num / den), std::sqrt(best / den));
        };
        const uint32_t L11[3] = {11, 29, 41}, L17[3] = {17, 35, 47};
        for (int vflag = 0; vflag < 2; ++vflag) {
          const bool v = vflag != 0;
          std::vector<std::vector<float>> a(3), b(3);
          for (int k = 0; k < 3; ++k) {
            a[k] = probe.dumpKv(L11[k], s0, n, v);
            b[k] = probe.dumpKv(L17[k], s0, n, v);
          }
          const std::string kv = v ? "V" : "K";
          stats(kv + " L11 pass1 vs pass0", a[1], a[0]);
          stats(kv + " L11 pass2 vs pass1", a[2], a[1]);
          stats(kv + " L11 pass2 vs pass0", a[2], a[0]);
          stats(kv + " L17 pass1 vs pass0", b[1], b[0]);
          stats(kv + " L17 pass2 vs pass1", b[2], b[1]);
          stats(kv + " ref L17p0 vs L11p0", b[0], a[0]);
          std::vector<float> shifted(a[0]);
          std::rotate(shifted.begin(), shifted.begin() + W, shifted.end());
          stats(kv + " ref L11p0 next pos", shifted, a[0]);
        }
      }
      if (probe.hasDraft() && std::getenv("INKLING_PROF_DRAFT")) {
        probe.setProfile(false);
        (void)probe.draft(lane, pages, table, toks[0], profCtx);
        const auto w0 = std::chrono::steady_clock::now();
        for (int k = 0; k < 10; ++k)
          (void)probe.draft(lane, pages, table, toks[0], profCtx);
        std::printf("draft wall %.2f ms at %u\n",
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - w0).count() / 10, profCtx);
        probe.setProfile(true);
        (void)probe.draft(lane, pages, table, toks[0], profCtx);
        std::printf("draft at %u:\n", profCtx);
        probe.printProfile();
        probe.setProfile(false);
      }
      if (std::getenv("INKLING_PROF_VERIFY")) {
        // then one 8-row verify forward at this context
        probe.setProfile(false);
        const uint32_t vr = std::getenv("INKLING_PROF_ROWS") ? uint32_t(std::atoi(std::getenv("INKLING_PROF_ROWS"))) : 8u;
        std::vector<uint32_t> rows(toks.begin(), toks.begin() + vr);
        probe.forward(rows, profCtx, lane, pages, table, true);
        probe.setProfile(true);
        probe.forward(rows, profCtx, lane, pages, table, true);
        probe.setProfile(false);
        const auto w0 = std::chrono::steady_clock::now();
        for (int k = 0; k < 10; ++k)
          probe.forward(rows, profCtx, lane, pages, table, true);
        std::printf("verify wall %.2f ms\n",
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - w0).count() / 10);
        std::printf("verify 8 rows at %u:\n", profCtx);
        probe.printProfile();
        const auto vl = probe.logits(0, uint32_t(rows.size()));
        if (probe.hasDraft() && rows.size() <= 16) {
          // the greedy verify entry (argmaxRows: lm_head + GPU argmax) against the logits entry, row by row
          const auto am = probe.argmaxRows(0, uint32_t(rows.size()));
          uint32_t same = 0;
          for (uint32_t r = 0; r < rows.size(); ++r) {
            const float *row = vl.data() + uint64_t(r) * cfg.vocab;
            same += am[r] == uint32_t(std::max_element(row, row + cfg.vocabUnpadded) - row);
          }
          std::printf("argmaxRows vs logits: %u/%zu rows agree\n", same, rows.size());
        }
        std::printf("verify argmax/max:");
        for (uint32_t r = 0; r < rows.size(); ++r) {
          const float *row = vl.data() + uint64_t(r) * cfg.vocab;
          const float *m = std::max_element(row, row + cfg.vocabUnpadded);
          std::printf(" %ld/%.4f", long(m - row), *m);
        }
        std::printf("\n");
      }
      return 0;
    }
    if (argc > 5 && std::string(argv[5]) == "heapsweep") {
      // "heapsweep" (heap bound by path): the activation-heap peak of each graph
      // kind and row count, from the heap's high water restarted before it.
      // H <kind> <rows> <peak floats>
      auto peak = [&](const char *kind, uint32_t rows, const std::function<void()> &run) {
        probe.restartHeapHighWater();
        run();
        std::printf("H %s %u %llu\n", kind, rows, (unsigned long long)(probe.heapHighWaterBytes() / 4));
      };
      std::vector<uint32_t> toks(2048);
      for (uint32_t i = 0; i < toks.size(); ++i) toks[i] = uint32_t(tokens[i % tokens.size()]);
      InklingCore::resetLane(lane);
      const uint32_t prefillRows[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 31, 32, 33, 64, 100, 128, 256, 511, 512, 768, 1024};
      for (uint32_t r : prefillRows) {
        if (r > batch)
          continue;
        std::vector<uint32_t> rows(toks.begin(), toks.begin() + r);
        peak("prefill", r, [&] { probe.forward(rows, 0, lane, pages, table); });
        if (probe.hasDraft())
          peak("draftappend", r, [&] { probe.draftAppend(lane, pages, table, 0, r); });
      }
      // context for verify, draft and logits: 1024 tokens prefilled
      for (uint32_t at = 0; at < 1024; at += std::min<uint32_t>(batch, 512))
        probe.forward(std::vector<uint32_t>(toks.begin() + at, toks.begin() + at + std::min<uint32_t>(batch, 512)), at, lane, pages, table);
      for (uint32_t r = 1; r <= 16; ++r) {
        std::vector<uint32_t> rows(toks.begin() + 1024, toks.begin() + 1024 + r);
        peak("verify", r, [&] { probe.forward(rows, 1024, lane, pages, table, true); });
        peak("logits", r, [&] { (void)probe.logits(0, r); });
        if (probe.hasDraft())
          peak("argmax", r, [&] { (void)probe.argmaxRows(0, r); });
      }
      if (probe.hasDraft())
        peak("draft", 8, [&] { (void)probe.draft(lane, pages, table, toks[1024], 1024, 0.3f); });
      return 0;
    }
    if (argc > 8 && std::string(argv[5]) == "moeab") {
      // "moeab LANE_A LANE_B OUT [ROUNDS=40]" (P5 on the target chip): two lanes,
      // each with its own pages, KV, convolution state and commits, replay their
      // real verify rounds side by side. Per aligned round and visit, the grouped
      // MoE of each lane's real routes and rows runs alone (A, B) and merged (A+B),
      // GPU time of each (best of 3) and the merged rows against the separate ones.
      // Last: profiled forwards of 1..16 rows on lane A (dense / head cost by rows).
      std::vector<ReplayRound> ra, rb;
      const auto pa = readReplay(argv[6], ra), pb = readReplay(argv[7], rb);
      FILE *out = std::fopen(argv[8], "w");
      const uint32_t maxRounds = argc > 9 ? uint32_t(std::atoi(argv[9])) : 40u;
      if (!out || !probe.hasDraft())
        throw std::runtime_error("moeab needs an output file and INKLING_DRAFT");
      const uint32_t pagesA = (replayLength(argv[6]) + justfit::kv::kPageTokens - 1) / justfit::kv::kPageTokens;
      const uint32_t pagesB = pagesNeeded - pagesA;
      std::vector<uint32_t> idsB(pagesB);
      for (uint32_t i = 0; i < pagesB; ++i)
        idsB[i] = pagesA + i;
      MetalBuffer tableB = backend.allocateBuffer(pagesB * sizeof(JustFitKvPage), BufferStorage::Shared, "kv-table-b");
      pages.writeEntries(idsB, 0, tableB);
      InklingCore::Lane laneB = probe.newLane(layout.format, pagesB);
      InklingCore::resetLane(lane);
      InklingCore::resetLane(laneB);
      auto prefill = [&](const std::vector<uint32_t> &prompt, InklingCore::Lane &l, const MetalBuffer &t) {
        for (uint32_t at = 0; at < prompt.size(); at += batch)
          probe.forward(std::vector<uint32_t>(prompt.begin() + at, prompt.begin() + std::min<size_t>(prompt.size(), at + batch)),
                        at, l, pages, t);
      };
      prefill(pa, lane, table);
      prefill(pb, laneB, tableB);
      auto captured = [&](const ReplayRound &r, InklingCore::Lane &l, const MetalBuffer &t) {
        std::vector<InklingCore::MoeCapture> c;
        probe.setMoeCapture(&c);
        probe.setProfile(true);
        probe.forward(r.rows, r.pos, l, pages, t, true);
        probe.setProfile(false);
        probe.setMoeCapture(nullptr);
        probe.commitVerify(l, std::min<uint32_t>(r.keep, uint32_t(r.rows.size())));
        return c;
      };
      const uint32_t n = std::min<uint32_t>(maxRounds, uint32_t(std::min(ra.size(), rb.size())));
      for (uint32_t k = 0; k < n; ++k) {
        const auto ca = captured(ra[k], lane, table), cb = captured(rb[k], laneB, tableB);
        if (ca.size() != cb.size())
          throw std::runtime_error("lanes captured different visit counts");
        for (uint32_t v = 0; v < ca.size(); ++v) {
          if (ca[v].ip != cb[v].ip)
            throw std::runtime_error("lanes out of step");
          InklingCore::MoeCapture ab{ca[v].ip, ca[v].rows + cb[v].rows, ca[v].sel, ca[v].w, ca[v].xb};
          ab.sel.insert(ab.sel.end(), cb[v].sel.begin(), cb[v].sel.end());
          ab.w.insert(ab.w.end(), cb[v].w.begin(), cb[v].w.end());
          ab.xb.insert(ab.xb.end(), cb[v].xb.begin(), cb[v].xb.end());
          const auto [tA, yA] = probe.moeBench(ca[v], 3);
          const auto [tB, yB] = probe.moeBench(cb[v], 3);
          const auto [tAB, yAB] = probe.moeBench(ab, 3);
          double maxDiff = 0;
          uint64_t same = 0;
          for (uint64_t i = 0; i < yAB.size(); ++i) {
            const float ref = i < yA.size() ? yA[i] : yB[i - yA.size()];
            maxDiff = std::max(maxDiff, double(std::fabs(yAB[i] - ref)));
            same += std::memcmp(&yAB[i], &ref, 4) == 0;
          }
          std::fprintf(out, "M %u %u %u %u %u %.4f %.4f %.4f %.3g %llu %zu\n", k, v, ca[v].ip, ca[v].rows, cb[v].rows,
                       tA * 1e3, tB * 1e3, tAB * 1e3, maxDiff, (unsigned long long)same, yAB.size());
        }
        std::fflush(out);
      }
      const uint32_t endPos = ra[n - 1].pos + ra[n - 1].keep;
      for (uint32_t rows = 1; rows <= 16; ++rows) {
        std::vector<uint32_t> toks(pa.begin(), pa.begin() + rows);
        probe.setProfile(true);
        probe.forward(toks, endPos, lane, pages, table, true);
        (void)probe.argmaxRows(0, rows);
        probe.setProfile(false);
        for (const auto &[name, v] : probe.profileTotals())
          std::fprintf(out, "P rows %u %s %.6f %llu\n", rows, name.c_str(), v.first * 1e3, (unsigned long long)v.second);
      }
      std::fclose(out);
      std::printf("moeab: %u rounds\n", n);
      return 0;
    }
    if (argc > 7 && std::string(argv[5]) == "replay") {
      // "replay LANE.txt OUT.txt" (P5 cost screening): prefill the prompt, then
      // replay a real decode's verify rounds (forward + GPU argmax, commit of the
      // kept rows). Per round: an unprofiled wall time, and from a profiled run
      // of the same forward (no commit in between) each visit's routed experts
      // and the GPU seconds per pipeline. Last: profiled forwards of 1..16 rows
      // at the final position (cost by row count).
      std::vector<ReplayRound> rounds;
      const auto prompt = readReplay(argv[6], rounds);
      FILE *out = std::fopen(argv[7], "w");
      if (!out || !probe.hasDraft())
        throw std::runtime_error("replay needs an output file and INKLING_DRAFT");
      InklingCore::resetLane(lane);
      for (uint32_t at = 0; at < prompt.size(); at += batch)
        probe.forward(std::vector<uint32_t>(prompt.begin() + at, prompt.begin() + std::min<size_t>(prompt.size(), at + batch)),
                      at, lane, pages, table);
      std::vector<std::vector<uint32_t>> routes;
      auto profiled = [&](const std::vector<uint32_t> &rows, uint32_t pos, const char *tag, uint32_t id) {
        routes.clear();
        probe.setRouteLog(&routes);
        probe.setProfile(true);
        probe.forward(rows, pos, lane, pages, table, true);
        (void)probe.argmaxRows(0, uint32_t(rows.size()));
        probe.setProfile(false);
        probe.setRouteLog(nullptr);
        for (const auto &[name, v] : probe.profileTotals())
          std::fprintf(out, "P %s %u %s %.6f %llu\n", tag, id, name.c_str(), v.first * 1e3, (unsigned long long)v.second);
        for (uint32_t visit = 0; visit < routes.size(); ++visit) {
          std::vector<uint32_t> set = routes[visit];
          std::sort(set.begin(), set.end());
          set.erase(std::unique(set.begin(), set.end()), set.end());
          std::fprintf(out, "V %s %u %u", tag, id, visit);
          for (uint32_t e : set)
            std::fprintf(out, " %u", e);
          std::fprintf(out, "\n");
        }
      };
      // INKLING_REPLAY_NOPROF: wall times only (no profiled pass per round)
      const bool noProf = std::getenv("INKLING_REPLAY_NOPROF") != nullptr;
      for (uint32_t k = 0; k < rounds.size(); ++k) {
        const auto &r = rounds[k];
        if (!noProf)
          profiled(r.rows, r.pos, "round", k);
        const auto w0 = std::chrono::steady_clock::now();
        probe.forward(r.rows, r.pos, lane, pages, table, true);
        (void)probe.argmaxRows(0, uint32_t(r.rows.size()));
        const double wall = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - w0).count();
        probe.commitVerify(lane, std::min<uint32_t>(r.keep, uint32_t(r.rows.size())));
        std::fprintf(out, "R %u %u %zu %u %.4f\n", k, r.pos, r.rows.size(), r.keep, wall);
      }
      const uint32_t endPos = rounds.empty() ? uint32_t(prompt.size()) : rounds.back().pos + rounds.back().keep;
      for (uint32_t n = 1; n <= 16; ++n) {
        std::vector<uint32_t> rows(prompt.begin(), prompt.begin() + n);
        if (!noProf)
          profiled(rows, endPos, "rows", n);
        const auto w0 = std::chrono::steady_clock::now();
        for (int rep = 0; rep < 5; ++rep) {
          probe.forward(rows, endPos, lane, pages, table, true);
          (void)probe.argmaxRows(0, n);
        }
        std::fprintf(out, "W %u %.4f\n", n, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - w0).count() / 5);
      }
      std::fclose(out);
      std::printf("replay: %zu prompt tokens, %zu rounds\n", prompt.size(), rounds.size());
      return 0;
    }
    if (argc > 7 && std::string(argv[5]) == "gen") {
      // "gen PROMPT_IDS MAX [STOP...]": greedy single-token generation from a
      // whitespace-separated token-id file until a stop id; prints the length.
      std::ifstream pf(argv[6]);
      std::vector<uint32_t> prompt{std::istream_iterator<uint32_t>(pf), std::istream_iterator<uint32_t>()};
      const uint32_t maxNew = uint32_t(std::atoi(argv[7]));
      std::vector<uint32_t> stops;
      for (int a = 8; a < argc; ++a) stops.push_back(uint32_t(std::atoi(argv[a])));
      InklingCore::resetLane(lane);
      for (uint32_t at = 0; at < prompt.size(); at += batch)
        probe.forward(std::vector<uint32_t>(prompt.begin() + at, prompt.begin() + std::min<size_t>(prompt.size(), at + batch)),
                      at, lane, pages, table);
      auto argmax = [&](const float *l) { return uint32_t(std::max_element(l, l + cfg.vocabUnpadded) - l); };
      uint32_t next = argmax(probe.logits((uint32_t(prompt.size()) - 1) % batch, 1).data());
      std::vector<uint32_t> out;
      for (uint32_t pos = uint32_t(prompt.size()); out.size() < maxNew; ++pos) {
        out.push_back(next);
        if (std::find(stops.begin(), stops.end(), next) != stops.end()) break;
        probe.forward({next}, pos, lane, pages, table);
        next = argmax(probe.logits(0, 1).data());
      }
      std::printf("gen: %zu tokens\n", out.size());
      for (uint32_t t : out) std::printf("%u ", t);
      std::printf("\n");
      return 0;
    }
    if (argc > 7 && std::string(argv[5]) == "score") {
      // "score IDS PROMPT_LEN": teacher-forced log-probability of every token
      // after the prompt; one "position id logprob top1 top1logprob" per line.
      std::ifstream pf(argv[6]);
      std::vector<uint32_t> ids{std::istream_iterator<uint32_t>(pf), std::istream_iterator<uint32_t>()};
      const uint32_t promptLen = uint32_t(std::atoi(argv[7]));
      InklingCore::resetLane(lane);
      for (uint32_t at = 0; at + 1 < ids.size(); at += 128) {
        const uint32_t n = std::min<uint32_t>(128, uint32_t(ids.size()) - 1 - at);
        probe.forward(std::vector<uint32_t>(ids.begin() + at, ids.begin() + at + n), at, lane, pages, table);
        const auto l = probe.logits(0, n);
        for (uint32_t r = 0; r < n; ++r) {
          const uint32_t pos = at + r + 1;
          if (pos < promptLen) continue;
          const float *row = l.data() + uint64_t(r) * cfg.vocab;
          const float mx = *std::max_element(row, row + cfg.vocabUnpadded);
          double z = 0;
          for (uint32_t v = 0; v < cfg.vocabUnpadded; ++v) z += std::exp(double(row[v] - mx));
          const uint32_t top = uint32_t(std::max_element(row, row + cfg.vocabUnpadded) - row);
          std::printf("%u %u %.5f %u %.5f\n", pos, ids[pos], double(row[ids[pos]] - mx) - std::log(z), top,
                      -std::log(z));
        }
      }
      if (const float *d = probe.dumpBuffer()) {
        FILE *f = std::fopen("inkling-dump.f32", "wb");
        std::fwrite(d, 4, 64ull * cfg.width, f);
        std::fclose(f);
      }
      return 0;
    }
    if (argc > 7 && std::string(argv[5]) == "treereplay") {
      // "treereplay LIST MAXCTX": for each LIST line "IDS_FILE N", the target's
      // greedy N tokens after the prompt, then at every generated position the
      // DSpark chain, the second candidate at each depth and the greedy chain
      // under it (forced Markov parents). One JSON line per position: chain
      // match length m, chain and sibling probabilities, whether each sibling
      // is the target's token, and the chain under each sibling (probabilities,
      // match length when the sibling matched).
      constexpr uint32_t D = InklingCore::kDraftRows - 1;
      auto argmax = [&](const float *l) { return uint32_t(std::max_element(l, l + cfg.vocabUnpadded) - l); };
      std::ifstream lf(argv[6]);
      std::string idsPath;
      uint32_t N = 0, q = 0;
      while (lf >> idsPath >> N) {
        std::ifstream pf(idsPath);
        std::vector<uint32_t> prompt{std::istream_iterator<uint32_t>(pf), std::istream_iterator<uint32_t>()};
        const uint32_t P = uint32_t(prompt.size());
        if (P + N + 16 > profCtx)
          throw std::runtime_error("treereplay: prompt + N exceeds MAXCTX");
        uint32_t lastRows = 0;
        auto prefill = [&](bool drafter) {
          InklingCore::resetLane(lane);
          for (uint32_t at = 0; at < P; at += batch) {
            const uint32_t n = std::min(batch, P - at);
            probe.forward(std::vector<uint32_t>(prompt.begin() + at, prompt.begin() + at + n), at, lane, pages, table);
            if (drafter)
              probe.draftAppend(lane, pages, table, at, n);
            lastRows = n;
          }
        };
        const auto t0 = std::chrono::steady_clock::now();
        prefill(false);
        std::vector<uint32_t> g{argmax(probe.logits(lastRows - 1, 1).data())};
        for (uint32_t pos = P; g.size() < N; ++pos) {
          probe.forward({g.back()}, pos, lane, pages, table);
          g.push_back(argmax(probe.logits(0, 1).data()));
        }
        prefill(true);
        for (uint32_t i = 0; i + 1 < N; ++i) {
          const uint32_t pos = P + i;
          auto truth = [&](uint32_t step) { return i + 1 + step < N ? int64_t(g[i + 1 + step]) : -1; };
          const auto d = probe.draft(lane, pages, table, g[i], pos);
          std::array<std::vector<std::pair<uint32_t, float>>, D> top;
          for (uint32_t j = 0; j < D; ++j)
            top[j] = probe.draftTopK(j, 2);
          uint32_t m = 0;
          while (m < D && int64_t(d[m]) == truth(m))
            ++m;
          std::string line = "{\"q\":" + std::to_string(q) + ",\"i\":" + std::to_string(i) + ",\"left\":" +
                             std::to_string(N - 1 - i) + ",\"m\":" + std::to_string(m);
          auto list = [&](const char *key, auto &&f, uint32_t n) {
            line += std::string(",\"") + key + "\":[";
            for (uint32_t j = 0; j < n; ++j)
              line += (j ? "," : "") + f(j);
            line += "]";
          };
          auto num = [](float x) { char b[24]; std::snprintf(b, sizeof b, "%.5g", double(x)); return std::string(b); };
          list("p", [&](uint32_t j) { return num(top[j][0].second); }, D);
          list("s", [&](uint32_t j) { return num(top[j][1].second); }, D);
          list("sok", [&](uint32_t j) { return std::string(int64_t(top[j][1].first) == truth(j) ? "1" : "0"); }, D);
          std::string sub = ",\"sub\":[", subm = ",\"subm\":[";
          for (uint32_t j = 0; j < D; ++j) {
            std::vector<uint32_t> forced(d.begin(), d.begin() + j);
            forced.push_back(top[j][1].first);
            const auto e = probe.draft(lane, pages, table, g[i], pos, 0.0f, forced);
            sub += std::string(j ? "," : "") + "[";
            uint32_t L = 0;
            bool run = true;
            for (uint32_t k = j + 1; k < D; ++k) {
              const auto t = probe.draftTopK(k, 1);
              sub += std::string(k > j + 1 ? "," : "") + num(t[0].second);
              if (run && int64_t(e[k]) == truth(k))
                ++L;
              else
                run = false;
            }
            sub += "]";
            subm += std::string(j ? "," : "") + std::to_string(L);
          }
          line += sub + "]" + subm + "]}";
          std::printf("%s\n", line.c_str());
          probe.forward({g[i]}, pos, lane, pages, table);
          probe.draftAppend(lane, pages, table, pos, 1);
        }
        std::fflush(stdout);
        std::fprintf(stderr, "treereplay prompt %u: %u prompt tokens, %u generated, %.1f s\n", q, P, N,
                     std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        ++q;
      }
      return 0;
    }
    if (spec) {
      // Greedy generation from the first 512 tokens of chunk 0, target-only
      // and with DSpark; the two streams must agree.
      const uint32_t P = 512, N = std::getenv("INKLING_SPEC_N") ? uint32_t(std::atoi(std::getenv("INKLING_SPEC_N"))) : 256u;
      const uint32_t off = std::getenv("INKLING_SPEC_OFF") ? uint32_t(std::atoi(std::getenv("INKLING_SPEC_OFF"))) : 0u;
      std::vector<uint32_t> prompt(tokens.begin() + off, tokens.begin() + off + P);
      auto argmax = [&](const float *l) {
        return uint32_t(std::max_element(l, l + cfg.vocabUnpadded) - l);
      };
      InklingCore::resetLane(lane);
      probe.forward(prompt, 0, lane, pages, table);
      std::vector<uint32_t> plain{argmax(probe.logits(P - 1, 1).data())};
      std::vector<float> gap{0};
      auto margin = [&](const float *l) {
        float a = -INFINITY, b = -INFINITY;
        for (uint32_t v = 0; v < cfg.vocabUnpadded; ++v)
          if (l[v] > a) { b = a; a = l[v]; } else if (l[v] > b) b = l[v];
        return a - b;
      };
      auto t0 = std::chrono::steady_clock::now();
      for (uint32_t pos = P; plain.size() < N; ++pos) {
        probe.forward({plain.back()}, pos, lane, pages, table);
        const auto l = probe.logits(0, 1);
        plain.push_back(argmax(l.data()));
        gap.push_back(margin(l.data()));
      }
      const double plainS = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      InklingCore::resetLane(lane);
      probe.forward(prompt, 0, lane, pages, table);
      std::vector<uint32_t> fast{argmax(probe.logits(P - 1, 1).data())};
      probe.draftAppend(lane, pages, table, 0, P);
      uint32_t rounds = 0, acceptedTotal = 0;
      double draftS = 0, verifyS = 0;
      t0 = std::chrono::steady_clock::now();
      for (uint32_t pos = P; fast.size() < N;) {
        const uint32_t anchor = fast.back();
        const auto d0 = std::chrono::steady_clock::now();
        const auto drafts = probe.draft(lane, pages, table, anchor, pos);
        draftS += std::chrono::duration<double>(std::chrono::steady_clock::now() - d0).count();
        std::vector<uint32_t> rows{anchor};
        rows.insert(rows.end(), drafts.begin(), drafts.end());
        if (rounds == 3) {
          probe.setProfile(true);
          probe.forward(rows, pos, lane, pages, table, true);
          probe.printProfile();
          probe.setProfile(false);
        }
        const auto v0 = std::chrono::steady_clock::now();
        probe.forward(rows, pos, lane, pages, table, true);
        const auto v1 = std::chrono::steady_clock::now();
        verifyS += std::chrono::duration<double>(v1 - v0).count();
        const auto logits = probe.logits(0, InklingCore::kDraftRows);
        uint32_t keep = 1;
        uint32_t next = argmax(logits.data());
        while (keep < InklingCore::kDraftRows && next == drafts[keep - 1]) {
          fast.push_back(next);
          next = argmax(logits.data() + uint64_t(keep) * cfg.vocab);
          ++keep;
        }
        if (std::getenv("INKLING_CONF_STATS")) {
          std::fprintf(stderr, "confstat keep %u p", keep);
          const auto gp = probe.draftProbs();
          for (uint32_t j = 0; j + 1 < InklingCore::kDraftRows; ++j)
            std::fprintf(stderr, " %.4f/%.4f", probe.draftTopProb(j), gp[j]);
          std::fprintf(stderr, "\n");
        }
        if (std::getenv("INKLING_TREE_STATS") && keep < InklingCore::kDraftRows) {
          // the first mismatch is depth `keep`: the target's token there is `next`; its rank in the draft
          const auto top = probe.draftTop(keep - 1, 4);
          uint32_t rank = 9;
          for (uint32_t r = 0; r < top.size(); ++r)
            if (top[r] == next)
              rank = r + 1;
          std::fprintf(stderr, "treestat miss_depth %u rank %u\n", keep, rank);
        } else if (std::getenv("INKLING_TREE_STATS"))
          std::fprintf(stderr, "treestat full\n");
        fast.push_back(next);
        probe.commitVerify(lane, keep);
        probe.draftAppend(lane, pages, table, pos, keep);
        pos += keep;
        ++rounds;
        acceptedTotal += keep - 1;
      }
      const double fastS = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      uint32_t same = 0;
      while (same < N && same < fast.size() && fast[same] == plain[same])
        ++same;
      std::printf("spec: target-only %.1f tok/s, DSpark %.1f tok/s (%.2fx), %u rounds, mean accepted %.2f, "
                  "first divergence at %u of %u\n",
                  (N - 1) / plainS, (fast.size() - 1) / fastS, plainS / fastS * (fast.size() - 1) / (N - 1), rounds,
                  double(acceptedTotal) / rounds, same, N);
      std::printf("spec: per round draft %.1f ms, verify forward %.1f ms\n", draftS * 1e3 / rounds, verifyS * 1e3 / rounds);
      if (same < N)
        std::printf("spec: target-only top-2 logit gap at the divergence %.4f (plain %u, DSpark %u)\n", gap[same],
                    plain[same], fast[same]);
      return 0;
    }
    if (uint32_t(nVocab) != cfg.vocabUnpadded)
      throw std::runtime_error("vocabulary mismatch");
    std::vector<uint16_t> base(uint64_t(nCtx - 1 - first) * nv);
    double sumKld = 0, sumNll = 0, sumNllBase = 0;
    uint64_t count = 0, sameTop = 0;
    for (int c = 0; c < chunks; ++c) {
      in.read(reinterpret_cast<char *>(base.data()), base.size() * 2);
      if (!in)
        throw std::runtime_error("short KL base");
      std::vector<uint32_t> chunk(tokens.begin() + uint64_t(c) * nCtx,
                                  tokens.begin() + uint64_t(c + 1) * nCtx);
      if (cfg.addBos)
        chunk[0] = cfg.bos;
      InklingCore::resetLane(lane);
      double chunkKld = 0;
      uint64_t chunkCount = 0, chunkSame = 0;
      auto score = [&](const float *l, uint32_t pos) {
        const uint16_t *b = base.data() + uint64_t(pos - first) * nv;
        float maxLogit = l[0];
        int imax = 0;
        for (int v = 1; v < nVocab; ++v)
          if (l[v] > maxLogit) {
            maxLogit = l[v];
            imax = v;
          }
        double sumExp = 0;
        for (int v = 0; v < nVocab; ++v)
          sumExp += std::exp(l[v] - maxLogit);
        const float logSumExp = float(std::log(sumExp));
        const float *d = reinterpret_cast<const float *>(b);
        const float scale = d[0], minLogProb = d[1];
        const uint16_t *q = b + 4;
        const int tok = chunk[pos + 1];
        sumNll += maxLogit + logSumExp - l[tok];
        sumNllBase += -(scale * q[tok] + minLogProb);
        const float top = maxLogit + logSumExp;
        double kld = 0;
        int imaxBase = -1;
        float pMax = 0;
        for (int v = 0; v < nVocab; ++v) {
          const float pl = scale * q[v] + minLogProb;
          if (v == 0 || pl > pMax) {
            pMax = pl;
            imaxBase = v;
          }
          if (pl > -16.f)
            kld += std::exp(pl) * (pl - l[v] + top);
        }
        chunkKld += kld;
        ++chunkCount;
        chunkSame += imax == imaxBase;
      };
      const auto t0 = std::chrono::steady_clock::now();
      probe.forward(std::vector<uint32_t>(chunk.begin(), chunk.begin() + batch), 0, lane, pages, table);
      std::printf("prefill %u tokens: %.1f s\n", batch,
                  std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
      if (decode) {
        if (c == 0) {
          probe.setProfile(true);
          probe.forward({chunk[batch]}, batch, lane, pages, table);
          probe.printProfile();
          probe.setProfile(false);
          InklingCore::resetLane(lane);
          probe.forward(std::vector<uint32_t>(chunk.begin(), chunk.begin() + batch), 0, lane, pages, table);
        }
        const auto d0 = std::chrono::steady_clock::now();
        double forwardSeconds = 0;
        for (uint32_t t = batch; t < nCtx - 1; ++t) {
          const auto f0 = std::chrono::steady_clock::now();
          probe.forward({chunk[t]}, t, lane, pages, table);
          const auto logits = probe.logits(0, 1);
          forwardSeconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - f0).count();
          if (t >= first)
            score(logits.data(), t);
        }
        const double steps = nCtx - 1 - batch;
        std::printf("decode: %.0f steps, %.1f tok/s (forward+logits), %.1f tok/s with scoring\n", steps,
                    steps / forwardSeconds,
                    steps / std::chrono::duration<double>(std::chrono::steady_clock::now() - d0).count());
      } else {
        probe.forward(std::vector<uint32_t>(chunk.begin() + batch, chunk.end()), batch, lane, pages, table);
        for (uint32_t row0 = first; row0 < nCtx - 1; row0 += 64) {
          const uint32_t n = std::min<uint32_t>(64, nCtx - 1 - row0);
          const std::vector<float> logits = probe.logits(row0 - batch, n);
          for (uint32_t i = 0; i < n; ++i)
            score(logits.data() + uint64_t(i) * cfg.vocab, row0 + i);
        }
      }
      const double seconds =
          std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      sumKld += chunkKld;
      count += chunkCount;
      sameTop += chunkSame;
      std::printf("chunk %d: %s %.1f s, KL %.5f, same top %.2f%%\n", c, decode ? "decode" : "forward", seconds,
                  chunkKld / chunkCount, 100.0 * chunkSame / chunkCount);
      std::fflush(stdout);
    }
    std::printf("TOTAL: positions %llu, mean KL %.6f, same top %.3f%%, PPL %.4f, base PPL %.4f\n",
                (unsigned long long)count, sumKld / count, 100.0 * sameTop / count,
                std::exp(sumNll / count), std::exp(sumNllBase / count));
    return 0;
  } catch (const std::exception &e) {
    std::fprintf(stderr, "inkling-probe: %s\n", e.what());
    return 1;
  }
}
