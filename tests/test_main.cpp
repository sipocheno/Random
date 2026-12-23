#include "test_common.hpp"

std::atomic<int> g_fails{0};
std::atomic<long> g_checks{0};
bool g_print = false;

int main(int argc, char **argv) {
  const std::pair<std::string_view, void (*)()> sections[] = {
      {"meta", test_meta},         {"engines", test_engines},
      {"seeds", test_seeds},       {"math", test_math},
      {"rng", test_rng},           {"ranges", test_ranges},
      {"ids", test_ids},           {"tables", test_tables},
      {"dice", test_dice},         {"noise", test_noise},
      {"geometry", test_geometry}, {"dist", test_dist},
      {"misc", test_misc},         {"global", test_global},     {"parallel", test_parallel},
      {"v12", test_v12},           {"v13", test_v13},
      {"v14", test_v14},           {"v15", test_v15},
      {"audit", test_audit},       {"hashes", test_hashes}};
  std::vector<std::string_view> wanted(argv + 1, argv + argc);
  if (std::erase(wanted, "--hashes") != 0) {
    g_print = true;
    wanted = {"hashes"};
  }
  for (auto name : wanted) {
    bool found = false;
    for (const auto &[section_name, run] : sections) {
      (void)run;
      if (section_name == name) {
        found = true;
        break;
      }
    }
    if (!found) {
      std::printf("unknown section %s\n", name.data());
      return 2;
    }
  }
  for (const auto &[name, run] : sections) {
    if (!wanted.empty() && !std::ranges::contains(wanted, name))
      continue;
    std::printf("[%s]\n", name.data());
    std::fflush(stdout);
    try {
      run();
    } catch (const std::exception &e) {
      ++g_fails;
      std::printf("  FAIL exception: %s\n", e.what());
    }
  }
  std::printf("checks=%ld fails=%d\n", g_checks.load(), g_fails.load());
  return g_fails.load() == 0 ? 0 : 1;
}
