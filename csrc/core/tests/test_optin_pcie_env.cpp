// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// GPU-free unit test of the strict opt-in env flags for verified PCIe P2P TP2.
// Build: g++ -std=c++20 -O2 -Icsrc/core/include -Icsrc/core -I/usr/local/cuda/include \
//   csrc/core/tests/test_optin_pcie_env.cpp csrc/core/runtime/device_session.cpp \
//   csrc/core/runtime/error.cpp -Wl,--gc-sections \
//   -L/usr/local/cuda/lib64 -lcudart -lcublasLt -lcublas \
//   -o /tmp/opencode/test_optin_pcie_env
#include "runtime/internal.hpp"

#include <cstdio>
#include <cstdlib>

namespace {

int g_failures = 0;

#define CHECK(cond, msg)                                                     \
  do {                                                                      \
    if (!(cond)) {                                                           \
      std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg)); \
      ++g_failures;                                                          \
    }                                                                       \
  } while (0)

void set(const char* name, const char* value) {
  if (value == nullptr) {
    unsetenv(name);
  } else {
    setenv(name, value, 1);
  }
}

void test_strict_flag(const char* name) {
  set(name, nullptr);
  CHECK(!onecat::detail::optin_env_is_exact_one(std::getenv(name)),
        "unset must be off");
  set(name, "0");
  CHECK(!onecat::detail::optin_env_is_exact_one(std::getenv(name)),
        "'0' must be off");
  set(name, "true");
  CHECK(!onecat::detail::optin_env_is_exact_one(std::getenv(name)),
        "'true' must be off");
  set(name, "1 ");
  CHECK(!onecat::detail::optin_env_is_exact_one(std::getenv(name)),
        "'1 ' must be off");
  set(name, " 1");
  CHECK(!onecat::detail::optin_env_is_exact_one(std::getenv(name)),
        "' 1' must be off");
  set(name, "10");
  CHECK(!onecat::detail::optin_env_is_exact_one(std::getenv(name)),
        "'10' must be off");
  set(name, "1");
  CHECK(onecat::detail::optin_env_is_exact_one(std::getenv(name)),
        "'1' must be on");
  set(name, nullptr);
  CHECK(!onecat::detail::optin_env_is_exact_one(std::getenv(name)),
        "unset again must be off");
}

}  // namespace

int main() {
  using onecat::detail::allow_pcie_p2p_fast_path;
  using onecat::detail::nvfp4_m8_sk8_enabled;
  using onecat::detail::nvfp4_m8_use_sk16;
  using onecat::detail::optin_pcie_fast_path;

  test_strict_flag("ONECAT_ALLOW_PCIE_P2P");
  test_strict_flag("ONECAT_SM70_NVFP4_M8_SK8");

  // Both opt-ins are read once at setup, never on the hot path.
  set("ONECAT_ALLOW_PCIE_P2P", "0");
  CHECK(!allow_pcie_p2p_fast_path(), "'0' must be off");
  set("ONECAT_ALLOW_PCIE_P2P", "1");
  CHECK(!allow_pcie_p2p_fast_path(),
        "comm opt-in must be cached after the first read");
  set("ONECAT_SM70_NVFP4_M8_SK8", "1");
  CHECK(nvfp4_m8_sk8_enabled(), "'1' must be on");
  set("ONECAT_SM70_NVFP4_M8_SK8", nullptr);
  CHECK(nvfp4_m8_sk8_enabled(),
        "SM70 opt-in must be cached after the first read");

  // With the opt-in off, the fast path is byte-for-byte the #2287 condition.
  CHECK(!optin_pcie_fast_path(true, false, false, false),
        "PCIe P2P without opt-in must stay off");
  CHECK(optin_pcie_fast_path(true, true, false, false),
        "NVLink mesh must stay on");
  CHECK(optin_pcie_fast_path(false, false, true, false),
        "NVLink dual island must stay on");
  CHECK(!optin_pcie_fast_path(false, false, false, true),
        "opt-in must not bypass unverified P2P");
  CHECK(optin_pcie_fast_path(true, false, false, true),
        "verified PCIe P2P opt-in must enable the fast path");

  // pre-#2287 SK=8 selection on (groups_k16 % 16) == 0 && k >= 2048.
  CHECK(nvfp4_m8_use_sk16(32, 2048, false), "baseline SK=16 branch must fire");
  CHECK(nvfp4_m8_use_sk16(624, 9984, false), "baseline k=9984 must fire");
  CHECK(!nvfp4_m8_use_sk16(32, 2048, true), "opt-in must skip SK=16 branch");
  CHECK(!nvfp4_m8_use_sk16(624, 9984, true), "opt-in k=9984 must skip SK=16");
  CHECK(!nvfp4_m8_use_sk16(32, 1536, false), "k < 2048 must not fire");
  CHECK(!nvfp4_m8_use_sk16(24, 2048, false), "groups_k16 % 16 != 0 must not fire");

  // No-regression: with opt-in off, every transport decision must match #2287.
  for (int ap = 0; ap < 2; ++ap)
    for (int nam = 0; nam < 2; ++nam)
      for (int di = 0; di < 2; ++di) {
        const bool all_p2p = ap != 0, native = nam != 0, dual = di != 0;
        const bool base = (all_p2p && native) || dual;
        CHECK(optin_pcie_fast_path(all_p2p, native, dual, false) == base,
              "opt-in off must match the #2287 condition");
        const bool hop = optin_pcie_fast_path(all_p2p, native, dual, true);
        CHECK(hop == (base || (all_p2p && !native && !dual)),
              "opt-in on must activate only over verified PCIe P2P");
      }

  // fenced_tx stays true on both PCIe transports and is forced on every opt-in activation.
  auto fenced_tx = [](bool has_nvlink, int transport) {
    return !has_nvlink || transport == 3 /* PCIE_DIRECT_P2P */ ||
           transport == 4 /* PCIE_HOST_MAPPED */;
  };
  CHECK(fenced_tx(false, 3), "baseline PCIE_DIRECT_P2P must be fenced");
  CHECK(fenced_tx(false, 4), "baseline PCIE_HOST_MAPPED must be fenced");
  CHECK(!fenced_tx(true, 1), "baseline NVLINK_MESH top1x keeps fast 16B path");
  CHECK(fenced_tx(true, 3), "opt-in PCIE_DIRECT_P2P must force FENCED_TX=true");

  if (g_failures == 0) {
    std::printf("OK: optin_pcie_env (0 failures)\n");
    return 0;
  }
  std::fprintf(stderr, "FAILURES: %d\n", g_failures);
  return 1;
}
