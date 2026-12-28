// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// GPU-free unit test of the strict opt-in env flags for verified PCIe P2P TP2.
// Build: g++ -std=c++20 -O2 -Icsrc/core/include -Icsrc/core -I/usr/local/cuda/include \
//   csrc/core/tests/test_optin_pcie_env.cpp csrc/core/runtime/device_session.cpp \
//   csrc/core/runtime/error.cpp -Wl,--gc-sections \
//   -L/usr/local/cuda/lib64 -lcudart -lcublasLt -lcublas \
//   -o /tmp/opencode/test_optin_pcie_env
#include "runtime/internal.hpp"

#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <string>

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

template <typename Fn>
std::string capture_stderr(Fn&& fn) {
  std::fflush(stderr);
  int fds[2];
  if (pipe(fds) != 0) {
    std::perror("pipe");
    std::exit(2);
  }
  const int saved = dup(STDERR_FILENO);
  dup2(fds[1], STDERR_FILENO);
  close(fds[1]);
  fn();
  std::fflush(stderr);
  dup2(saved, STDERR_FILENO);
  close(saved);
  std::string out;
  char buf[256];
  ssize_t n = 0;
  while ((n = read(fds[0], buf, sizeof(buf))) > 0) {
    out.append(buf, static_cast<size_t>(n));
  }
  close(fds[0]);
  return out;
}

void test_strict_flag(const char* name) {
  set(name, nullptr);
  CHECK(!onecat::detail::optin_env_is_exact_one(std::getenv(name)),
        "unset must be off");
  set(name, "");
  CHECK(!onecat::detail::optin_env_is_exact_one(std::getenv(name)),
        "empty value must be off");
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

  // Both opt-ins are read once at setup, never on the hot path, and log only
  // on that first read.
  set("ONECAT_ALLOW_PCIE_P2P", "1");
  bool pcie_on = false;
  auto pcie_log = capture_stderr([&]() { pcie_on = allow_pcie_p2p_fast_path(); });
  CHECK(pcie_on, "'1' must be on");
  CHECK(pcie_log ==
            "[1cat-comm] ONECAT_ALLOW_PCIE_P2P=1 active: PCIe P2P fast path "
            "opt-in enabled\n",
        "PCIe opt-in activation must be logged once");
  set("ONECAT_ALLOW_PCIE_P2P", "0");
  auto pcie_cached = capture_stderr([&]() {
    pcie_on = allow_pcie_p2p_fast_path();
  });
  CHECK(pcie_on, "comm opt-in must be cached after the first read");
  CHECK(pcie_cached.empty(), "cached PCIe opt-in must not log again");
  set("ONECAT_SM70_NVFP4_M8_SK8", "1 ");
  bool sk8_on = true;
  auto sk8_log = capture_stderr([&]() { sk8_on = nvfp4_m8_sk8_enabled(); });
  CHECK(!sk8_on, "'1 ' must be off");
  CHECK(sk8_log ==
            "[1cat-comm] ONECAT_SM70_NVFP4_M8_SK8 ignored: value must be "
            "exactly 1; default SK=16 selection used\n",
        "non-exact opt-in value must leave a trace");
  set("ONECAT_SM70_NVFP4_M8_SK8", "1");
  auto sk8_cached = capture_stderr([&]() { sk8_on = nvfp4_m8_sk8_enabled(); });
  CHECK(!sk8_on, "SM70 opt-in must be cached after the first read");
  CHECK(sk8_cached.empty(), "cached SM70 opt-in must not log again");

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
  CHECK(!nvfp4_m8_use_sk16(32, 2047, false),
        "k just below the 2048 threshold must not fire");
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

  // Production fenced_tx predicate: forced on both PCIe transports, including
  // when the opt-in sets has_nvlink_p2p, and off on NVLink mesh.
  using onecat::detail::top1x_requires_fenced_tx;
  struct FenceCase {
    bool has_nvlink_p2p;
    OnecatCommTransport transport;
    bool fenced;
    const char* msg;
  };
  const FenceCase kFenceCases[] = {
      {false, ONECAT_COMM_TRANSPORT_NVLINK_MESH, true,
       "no opt-in NVLINK_MESH without p2p must be fenced"},
      {false, ONECAT_COMM_TRANSPORT_PCIE_DIRECT_P2P, true,
       "no opt-in PCIE_DIRECT_P2P must be fenced"},
      {false, ONECAT_COMM_TRANSPORT_PCIE_HOST_MAPPED, true,
       "no opt-in PCIE_HOST_MAPPED must be fenced"},
      {true, ONECAT_COMM_TRANSPORT_NVLINK_MESH, false,
       "opt-in NVLINK_MESH top1x keeps fast 16B path"},
      {true, ONECAT_COMM_TRANSPORT_PCIE_DIRECT_P2P, true,
       "opt-in PCIE_DIRECT_P2P must force FENCED_TX=true"},
      {true, ONECAT_COMM_TRANSPORT_PCIE_HOST_MAPPED, true,
       "opt-in PCIE_HOST_MAPPED must force FENCED_TX=true"},
  };
  for (const auto& c : kFenceCases) {
    CHECK(top1x_requires_fenced_tx(c.has_nvlink_p2p, c.transport) == c.fenced,
          c.msg);
  }

  if (g_failures == 0) {
    std::printf("OK: optin_pcie_env (0 failures)\n");
    return 0;
  }
  std::fprintf(stderr, "FAILURES: %d\n", g_failures);
  return 1;
}
