// Modified for JustFit: product identity and integration.
// inkling-vision-check DIR [--sha256 FILE=HEX]... [--names]
// Binds the Inkling vision tower from the safetensors shards of DIR (headers
// only), prints the naming, tensor count, source and image bytes, and checks
// each named shard's whole-file SHA-256. Exit 0 when everything binds and
// every digest matches, 1 otherwise; the error is printed as JSON.
#include "model/InklingVisionLoader.hpp"

#include <cstdio>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

using namespace justfit::model;

int main(int argc, char **argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: %s DIR [--sha256 FILE=HEX]... [--names]\n", argv[0]);
    return 2;
  }
  std::vector<std::pair<std::string, std::string>> digests;
  bool names = false;
  for (int i = 2; i < argc; ++i) {
    if (!std::strcmp(argv[i], "--names")) names = true;
    else if (!std::strcmp(argv[i], "--sha256") && i + 1 < argc) {
      const std::string spec = argv[++i];
      const auto eq = spec.find('=');
      if (eq == std::string::npos) return 2;
      digests.emplace_back(spec.substr(0, eq), spec.substr(eq + 1));
    } else return 2;
  }
  try {
    const InklingVisionLoader loader(argv[1]);
    std::printf("{\"naming\":\"%s\",\"tensors\":%zu,\"source_bytes\":%llu,\"image_bytes\":%llu,\"layout_image_bytes\":%llu",
                loader.naming() == InklingVisionNaming::Hf ? "hf" : "transformers", loader.tensorCount(),
                (unsigned long long)loader.sourceBytes(), (unsigned long long)loader.plan().bytes,
                (unsigned long long)inklingVisionImageBytes(loader.layout()));
    bool ok = true;
    std::printf(",\"sha256\":[");
    for (size_t i = 0; i < digests.size(); ++i) {
      const std::string actual = fileSha256(std::string(argv[1]) + "/" + digests[i].first);
      const bool match = actual == digests[i].second;
      ok = ok && match;
      std::printf("%s{\"file\":\"%s\",\"expected\":\"%s\",\"actual\":\"%s\",\"match\":%s}", i ? "," : "",
                  digests[i].first.c_str(), digests[i].second.c_str(), actual.c_str(), match ? "true" : "false");
    }
    std::printf("]");
    if (names) {
      std::printf(",\"names\":[");
      const auto &sections = loader.plan().sections;
      for (size_t i = 0; i < sections.size(); ++i)
        std::printf("%s[\"%s\",\"%s\",\"%s\",%u,%u]", i ? "," : "", sections[i].mlx.c_str(),
                    sections[i].inputs.front().name.c_str(), sections[i].gguf.c_str(), sections[i].rows,
                    sections[i].columns);
      std::printf("]");
    }
    std::printf(",\"ok\":%s}\n", ok ? "true" : "false");
    return ok ? 0 : 1;
  } catch (const std::exception &error) {
    std::string message = error.what();
    for (auto &c : message)
      if (c == '"' || c == '\\') c = '\'';
    std::printf("{\"ok\":false,\"error\":\"%s\"}\n", message.c_str());
    return 1;
  }
}
