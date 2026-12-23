#pragma once

#include <cfenv>
#include <cstdio>
#include <version>
#if defined(__SSE2__)
#include <xmmintrin.h> // the FTZ and DAZ flags
#endif
#if defined(__unix__) || defined(__APPLE__)
#include <sys/wait.h>
#include <unistd.h>
#endif
import std;
import Random;

// Define INFINITY/NAN from import std; without pulling in <cmath>/<math.h>
// (avoids GCC 16 <bits/specfun.h> vs import std; __normal_iterator mangling conflict).
#ifndef INFINITY
#define INFINITY (std::numeric_limits<float>::infinity())
#endif
#ifndef NAN
#define NAN (std::numeric_limits<float>::quiet_NaN())
#endif

#ifndef TEST_NARROW_REFERENCE
#define TEST_NARROW_REFERENCE 0
#endif

using u8 = std::uint8_t;
using u32 = std::uint32_t;
using u64 = std::uint64_t;
using i64 = std::int64_t;
using rnd::Error;
using Rng = rnd::Rng<>;

extern std::atomic<int> g_fails;
extern std::atomic<long> g_checks;
extern bool g_print;

inline void check(bool ok, int line, const char *text) {
  ++g_checks;
  if (!ok && ++g_fails <= 100)
    std::printf("  FAIL line %d: %s\n", line, text);
}
#define CHECK(...) check(static_cast<bool>(__VA_ARGS__), __LINE__, #__VA_ARGS__)

template <class T> inline bool fails_with(const T &result, Error e) {
  return !result && result.error() == e;
}

template <class E, class F> inline bool throws(F f) {
  try {
    f();
  } catch (const E &) {
    return true;
  } catch (...) {
    return false;
  }
  return false;
}

template <class A> inline bool all_nan(const A &a) {
  return std::ranges::all_of(a, [](auto v) { return v != v; });
}

constexpr u64 ones = ~u64{0};

template <u64 V> struct Const {
  using result_type = u64;
  static constexpr u64 min() { return 0; }
  static constexpr u64 max() { return ones; }
  constexpr u64 operator()() { return V; }
};

using Max = rnd::Rng<Const<ones>>;
using Zero = rnd::Rng<Const<0>>;

template <class R>
concept has_save = requires(const R &r) { r.save(); };

struct FirstThen {
  using result_type = u64;
  u64 first = 0;
  int left = 1;
  u64 calls = 0;
  rnd::SplitMix64 rest{123};
  static constexpr u64 min() { return 0; }
  static constexpr u64 max() { return ones; }
  u64 operator()() {
    ++calls;
    if (left > 0) {
      --left;
      return first;
    }
    return rest();
  }
};

struct Counting {
  using result_type = u64;
  u64 calls = 0;
  u64 budget = ones;
  rnd::SplitMix64 rest{99};
  static constexpr u64 min() { return 0; }
  static constexpr u64 max() { return ones; }
  u64 operator()() {
    if (calls >= budget)
      throw std::runtime_error{"budget"};
    ++calls;
    return rest();
  }
};

struct Moments {
  double n = 0, mean = 0, m2 = 0;
  void add(double x) {
    ++n;
    const double d = x - mean;
    mean += d / n;
    m2 += d * (x - mean);
  }
  double variance() const { return m2 / (n - 1); }
};

template <class F>
inline void moments(int line, F draw, double mean, double var, int n = 100000,
                    double tol = 0.08) {
  Moments m;
  for (int i = 0; i < n; ++i)
    m.add(static_cast<double>(draw()));
  const bool ok = std::fabs(m.mean - mean) <= 5 * std::sqrt(var / n) + 1e-12 &&
                  std::fabs(m.variance() - var) <= tol * var + 1e-12;
  if (!ok)
    std::printf("  moments: mean %g (%g), var %g (%g)\n", m.mean, mean,
                m.variance(), var);
  check(ok, line, "moments");
}
#define MOMENTS(...) moments(__LINE__, __VA_ARGS__)

inline void chi(int line, const std::vector<u64> &counts,
                const std::vector<double> &p) {
  double n = 0;
  for (u64 c : counts)
    n += static_cast<double>(c);
  double x2 = 0, df = -1;
  bool ok = counts.size() == p.size();
  for (std::size_t i = 0; ok && i < p.size(); ++i) {
    if (p[i] <= 0) {
      ok = counts[i] == 0;
      continue;
    }
    const double e = n * p[i];
    x2 += (static_cast<double>(counts[i]) - e) *
          (static_cast<double>(counts[i]) - e) / e;
    ++df;
  }
  ok = ok && x2 <= df + 5 * std::sqrt(2 * df) + 5;
  if (!ok)
    std::printf("  chi2 %g, df %g\n", x2, df);
  check(ok, line, "chi-square");
}
#define CHI(...) chi(__LINE__, __VA_ARGS__)

inline std::vector<double> flat(std::size_t n) {
  return std::vector<double>(n, 1.0 / static_cast<double>(n));
}

void test_meta();
void test_engines();
void test_seeds();
void test_math();
void test_rng();
void test_ranges();
void test_ids();
void test_tables();
void test_dice();
void test_noise();
void test_geometry();
void test_dist();
void test_misc();
void test_global();
void test_parallel();
void test_v12();
void test_v13();
void test_v14();
void test_v15();
void test_audit();
void test_hashes();
