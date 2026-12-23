// =============================================================================
//  Random.cppm - a convenient C++23 module for everything related to
//  randomness.
//
//  Requirements: a compiler with `import std;`. Tested with GCC 15.2
//  (libstdc++) and Clang 20 (libc++) on x86-64 Linux, warning-free with -Wall
//  -Wextra -Werror -Wpedantic -Wshadow -Wconversion -Wsign-conversion. MSVC (VS
//  2022 17.10+ expected) is supported in the code but NOT yet compiled. No
//  special compiler or linker flags are needed. Rng::fill(mdspan) exists only
//  if the standard library provides <mdspan>.
//
//  Quick start:
//
//      import Random;
//      import std;
//
//      int main() {
//          int  d6   = rnd::integer(1, 6);                    // [1, 6]
//          auto x    = rnd::real(0.0, 10.0);                  // [0, 10)
//          bool hit  = rnd::chance(0.25);                     // 25 %
//          auto name = rnd::choice(std::vector{"a","b","c"}); //
//          std::expected<..., rnd::Error> auto id   = rnd::uuid_v7(); //
//          std::format("{}", id) auto sum  = rnd::roll("3d6+2"); //
//          std::expected<int64, Error>
//
//          std::vector<std::string> names{"x", "y", "z"};
//          auto ref  = rnd::choice_ref(names);                //
//          reference_wrapper, no copy
//
//          std::vector v{1, 2, 3, 4, 5};
//          rnd::shuffle(v);
//          auto s = v | rnd::sampled(3);                      // range adaptor
//          (C++23)
//
//          rnd::Rng<> rng{42};                                // deterministic
//          generator int y = rng.integer(1, 100);
//
//          auto saved = rng.get_state();                      // save ...
//          (void)rng.set_state(saved);                        // ... and
//          restore (replays, saves)
//
//          std::seed_seq seq{1, 2, 3};
//          rnd::Rng<> from_seq{seq};                          // std::seed_seq
//          support
//      }
//
//  Contents:
//    * Numbers:       integers, reals, bits, strings, passwords, UUID / ULID /
//    NanoID.
//    * Ranges:        choice, shuffle, sample, permuted_index, Reservoir.
//    * Weighted:      WeightedIndex, WeightedTable, AliasTable,
//    StaticAliasTable.
//    * Statistics:    rnd::dist, Rng methods, simulate, parallel_generate.
//    * Games:         dice (exact odds), ShuffleBag, StreakChance, PityChance,
//                     MarkovChain, StreamSet, Polygon and other geometry.
//    * Noise:         Perlin, simplex, value, cellular, curl, fractal,
//    fill_noise_2d.
//    * Services:      Backoff, jump_hash, assign_bucket.
//    * Engines:       Philox4x32 (counter-based, O(1) discard) and those below.
//    * Extras:        SecureRng / secure() (system generator), hash_at, Sobol,
//    Halton.
//    * Engines:       SplitMix64, Xoshiro256StarStar (+jump), Pcg32, ChaCha8;
//    any
//                     std::uniform_random_bit_generator. The built-in engines
//                     support get_state()/set_state() and std::seed_seq.
//    * Rng<Engine>:   numbers, bool, normal/exponential distributions,
//    geometry,
//                     picking from ranges (by value or by reference), shuffle,
//                     sample, distinct (sparse Fisher-Yates), weighted choice,
//                     bytes, strings, UUID v4/v7 (rnd::uuid_v7() is monotonic),
//                     dice
//                     ("2d6+1"), enum, duration, bitset, mdspan.
//    * A global thread-safe (thread_local) generator and free-function
//    wrappers.
//    * Range adaptors: v | rnd::shuffled, v | rnd::sampled(k), v | rnd::picked.
// =============================================================================
// Reproducibility: the same seed and calls give the same bits with every
// compiler and CPU, for float and double on IEEE-754 hardware. The module uses
// its own log/exp/sin/cos (rnd::math) and forbids fused multiply-add by itself
// (see detail::mul). Check: rnd::math::bit_exact(). Exceptions: long double,
// SecureRng, entropy seeds, std:: engines' own distributions. Do not build with
// -ffast-math, /fp:fast, or Clang's -ffp-contract=fast.
//
// Parallel work: bind streams to TASKS, not threads:
//     rnd::ScopedStream stream{master_seed, task_id};   // global() is now
//     per-task
//
// File layout: platform layer, math, core types, engines, noise, UUID, weighted
// tables, dice, lazy streams, Rng, distributions, global generator, free
// functions, range adaptors, containers. OS-specific: only detail::os_random.
// =============================================================================

module;

// The operating system's generator for SecureRng: the only OS-specific code.
#include <version> // feature-test macros are not provided by `import std;`

#if defined(__linux__)
#include <errno.h>
#include <sys/random.h>
#elif defined(__APPLE__) || defined(__FreeBSD__) || defined(__OpenBSD__) ||    \
    defined(__NetBSD__)
#include <stdlib.h>
#elif defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <bcrypt.h>
#if defined(_MSC_VER)
#pragma comment(lib, "bcrypt.lib")
#endif
#endif
#if defined(_MSC_VER)
#include <intrin.h>
#endif
#if defined(__unix__) || defined(__APPLE__)
#include <pthread.h> // pthread_atfork
#include <unistd.h>  // getpid
#endif

export module Random;

import std;

#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(_MSC_VER)
#pragma fp_contract(off)
#endif

namespace rnd::detail {

using u32 = std::uint32_t;
using u64 = std::uint64_t;

// A product that is never fused with a following + or - into one FMA
// instruction: fusing changes the last bits. Clang and MSVC obey the pragma
// above. GCC does not support that pragma in modules, and
// __builtin_assoc_barrier is dropped by its auto-vectorizer, so on GCC the
// product passes through an empty asm statement: an opaque value in a
// floating-point register, which cannot be fused. It also travels with
// templates into the importing translation unit, so no -ffp-contract flag is
// needed. The price: GCC does not vectorize these products. RULE: in
// reproducible code every inexact floating-point product goes through mul().
template <std::floating_point F>
[[nodiscard]] constexpr F mul(F a, F b) noexcept {
  F product = a * b;
#if defined(__GNUC__) && !defined(__clang__)
  if constexpr (std::numeric_limits<F>::digits <= 53) {
    if (!std::is_constant_evaluated()) {
#if defined(__SSE2_MATH__)
      asm("" : "+x"(product));
#elif defined(__aarch64__)
      asm("" : "+w"(product));
#else
      asm(""
          : "+m"(product)); // every other GCC target (32-bit x86 without SSE2,
                            // ...): slower
#endif
    }
  }
#endif
  return product;
}

struct U128 {
  u64 hi;
  u64 lo;
};

// Full 64x64 -> 128-bit product. A portable version is used in constant
// evaluation.
constexpr U128 mul128(u64 a, u64 b) noexcept {
  if (!std::is_constant_evaluated()) {
#if defined(__SIZEOF_INT128__)
    __extension__ typedef unsigned __int128 u128;
    const u128 p = static_cast<u128>(a) * b;
    return {static_cast<u64>(p >> 64), static_cast<u64>(p)};
#elif defined(_MSC_VER) && defined(_M_X64)
    unsigned __int64 hi = 0;
    const unsigned __int64 lo = _umul128(a, b, &hi);
    return {static_cast<u64>(hi), static_cast<u64>(lo)};
#elif defined(_MSC_VER) && defined(_M_ARM64)
    return {static_cast<u64>(__umulh(a, b)), static_cast<u64>(a * b)};
#endif
  }
  constexpr u64 mask = 0xFFFF'FFFFull;
  const u64 a_lo = a & mask, a_hi = a >> 32;
  const u64 b_lo = b & mask, b_hi = b >> 32;
  const u64 p0 = a_lo * b_lo;
  const u64 p1 = a_lo * b_hi;
  const u64 p2 = a_hi * b_lo;
  const u64 p3 = a_hi * b_hi;
  const u64 mid = (p0 >> 32) + (p1 & mask) + (p2 & mask);
  return {p3 + (p1 >> 32) + (p2 >> 32) + (mid >> 32),
          (mid << 32) | (p0 & mask)};
}

// The same value with little-endian byte order in memory (std::byteswap is
// missing from the std module of some libstdc++ releases).
[[nodiscard]] constexpr u64 to_little_endian(u64 v) noexcept {
  static_assert(std::endian::native == std::endian::little ||
                    std::endian::native == std::endian::big,
                "mixed-endian machines are not supported");
  if constexpr (std::endian::native == std::endian::big) {
    u64 out = 0;
    for (int i = 0; i < 8; ++i, v >>= 8)
      out = (out << 8) | (v & 0xFFu);
    return out;
  } else {
    return v;
  }
}

// Fills the buffer from the operating system's generator; throws if it cannot.
inline void os_random(void *data, std::size_t size) {
  if (size == 0)
    return;
#if defined(__linux__)
  auto *out = static_cast<unsigned char *>(data);
  while (size != 0) {
    const auto got = ::getrandom(out, size, 0);
    if (got < 0) {
      if (errno == EINTR)
        continue;
      throw std::system_error{errno, std::generic_category(), "rnd: getrandom"};
    }
    if (got == 0)
      throw std::runtime_error{"rnd: getrandom returned nothing"};
    out += got;
    size -= static_cast<std::size_t>(got);
  }
#elif defined(__APPLE__) || defined(__FreeBSD__) || defined(__OpenBSD__) ||    \
    defined(__NetBSD__)
  ::arc4random_buf(data, size);
#elif defined(_WIN32)
  auto *out = static_cast<unsigned char *>(data);
  constexpr std::size_t max_chunk = 0x4000'0000u; // 1 GiB per call
  while (size != 0) {
    const std::size_t chunk = size < max_chunk ? size : max_chunk;
    const auto status =
        ::BCryptGenRandom(nullptr, out, static_cast<ULONG>(chunk),
                          BCRYPT_USE_SYSTEM_PREFERRED_RNG);
    if (status < 0)
      throw std::runtime_error{"rnd: BCryptGenRandom failed"};
    out += chunk;
    size -= chunk;
  }
#else
  (void)data;
  (void)size;
  throw std::runtime_error{"rnd: no secure random source for this platform"};
#endif
}

// Guaranteed wiping of sensitive memory (keys, CSPRNG buffers).
inline void secure_zero(void *data, std::size_t size) noexcept {
  if (size == 0)
    return;
#if defined(_WIN32)
  ::SecureZeroMemory(data, size);
#else
  volatile unsigned char *p = static_cast<volatile unsigned char *>(data);
  for (std::size_t i = 0; i < size; ++i)
    p[i] = 0;
#if defined(__GNUC__) || defined(__clang__)
  asm volatile("" : : "r"(p) : "memory");
#endif
#endif
}

// Process-wide fork counter. Plain atomic static (never thread_local) so the
// pthread_atfork child handler is async-signal-safe even in shared libraries.
inline std::atomic<u64> global_fork_epoch{0};

// Async-signal-safe spinlock for shared seed state (safe to reset inside a
// pthread_atfork child handler, unlike std::mutex::unlock()).
class ForkSafeLock {
public:
  void lock() noexcept {
    unsigned spins = 0;
    while (flag_.test_and_set(std::memory_order_acquire)) {
      while (flag_.test(std::memory_order_relaxed)) {
        if (++spins >= 64) {
          spins = 0;
          std::this_thread::yield();
        } else {
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
          __builtin_ia32_pause();
#elif defined(__aarch64__) || defined(_M_ARM64)
          asm volatile("yield");
#endif
        }
      }
    }
  }
  void unlock() noexcept { flag_.clear(std::memory_order_release); }

private:
  std::atomic_flag flag_{};
};

inline ForkSafeLock &shared_seed_mutex() noexcept {
  static ForkSafeLock mutex;
  return mutex;
}

[[nodiscard]] inline bool ensure_atfork_registered() noexcept {
#if defined(__unix__) || defined(__APPLE__)
  static const bool registered =
      ::pthread_atfork([] { shared_seed_mutex().lock(); },
                       [] { shared_seed_mutex().unlock(); },
                       [] {
                         shared_seed_mutex().unlock();
                         global_fork_epoch.fetch_add(1,
                                                     std::memory_order_relaxed);
                       }) == 0;
  return registered;
#else
  return true;
#endif
}

// Standard IEEE 802.3 CRC-32 checksum (for serialized state integrity checks).
[[nodiscard]] constexpr u32 crc32(std::string_view data) noexcept {
  u32 crc = 0xFFFF'FFFFu;
  for (const char ch : data) {
    crc ^= static_cast<unsigned char>(ch);
    for (int bit = 0; bit < 8; ++bit)
      crc = (crc >> 1) ^ ((crc & 1u) != 0 ? 0xEDB8'8320u : 0u);
  }
  return ~crc;
}

} // namespace rnd::detail

/// log, exp, sin and cos that give the same bits with every compiler and
/// standard library (fdlibm polynomials, IEEE-754 double, no fused
/// multiply-add). float is computed in double. long double is passed to the
/// standard library.
export namespace rnd::math {

/// False if the module's arithmetic is fused (e.g. Clang's -ffp-contract=fast),
/// if NaN and infinity checks are optimized away (-ffast-math,
/// -ffinite-math-only), or if the thread flushes subnormals to zero (FTZ/DAZ,
/// set by a library built with -ffast-math or by audio code): each breaks
/// bit-exact results between CPUs. Worth a start-up check.
[[nodiscard]] inline bool bit_exact() noexcept {
  volatile double input = 0x1p-30;
  const double e = input;
  const double a = 1.0 + e, b = 1.0 - e;
  if (detail::mul(a, b) - 1.0 != 0.0)
    return false; // the fused result would be -2^-60
  volatile double
      one = 1.0,
      tiny = 0x1p-54; // any rounding mode but to-nearest moves one of these
  if (one + tiny != 1.0 || one - tiny != 1.0)
    return false;
  volatile double smallest = std::numeric_limits<double>::min(),
                  subnormal = std::numeric_limits<double>::denorm_min();
  const double half =
      smallest * 0.5; // a subnormal result: 0 if results are flushed (FTZ)
  const double twice =
      subnormal + subnormal; // 0 if subnormal inputs are read as zero (DAZ)
  if (half == 0.0 || twice == 0.0)
    return false;
  volatile double nan = std::numeric_limits<double>::quiet_NaN();
  volatile double inf = std::numeric_limits<double>::infinity();
  const double n = nan, i = inf;
  return n != n &&
         !(i - i == 0.0); // NaN differs from itself; infinity is not finite
}

template <std::floating_point F> [[nodiscard]] F log(F value) noexcept {
  if constexpr (std::numeric_limits<F>::digits > 53)
    return std::log(value);
  else {
    const auto x = static_cast<double>(value);
    if (!(x > 0.0))
      return static_cast<F>(x == 0.0
                                ? -std::numeric_limits<double>::infinity()
                                : std::numeric_limits<double>::quiet_NaN());
    if (x > std::numeric_limits<double>::max())
      return static_cast<F>(x);
    int k = 0;
    double m = std::frexp(x, &k); // exact: x = m * 2^k, m in [0.5, 1)
    if (m < 0.70710678118654752440) {
      m *= 2.0;
      --k;
    }
    using detail::mul;
    const double f = m - 1.0, s = f / (2.0 + f), z = mul(s, s), w = mul(z, z);
    const double even =
        mul(w, 3.999999999940941908e-01 +
                   mul(w, 2.222219843214978396e-01 +
                              mul(w, 1.531383769920937332e-01)));
    const double odd =
        mul(z, 6.666666666666735130e-01 +
                   mul(w, 2.857142874366239149e-01 +
                              mul(w, 1.818357216161805012e-01 +
                                         mul(w, 1.479819860511658591e-01))));
    const double half = mul(mul(0.5, f), f), n = k;
    return static_cast<F>(mul(n, 6.93147180369123816490e-01) -
                          ((half - (mul(s, half + odd + even) +
                                    mul(n, 1.90821492927058770002e-10))) -
                           f));
  }
}

template <std::floating_point F> [[nodiscard]] F exp(F value) noexcept {
  if constexpr (std::numeric_limits<F>::digits > 53)
    return std::exp(value);
  else {
    const auto x = static_cast<double>(value);
    if (x != x)
      return value;
    if (x > 709.782712893383973)
      return std::numeric_limits<F>::infinity();
    if (x < -745.13321910194110842)
      return F{0};
    using detail::mul;
    const int k = static_cast<int>(mul(x, 1.44269504088896338700) +
                                   (x < 0.0 ? -0.5 : 0.5));
    const double kd = k;
    const double hi = x - mul(kd, 6.93147180369123816490e-01),
                 lo = mul(kd, 1.90821492927058770002e-10);
    const double r = hi - lo, t = mul(r, r);
    const double c =
        r -
        mul(t,
            1.66666666666666019037e-01 +
                mul(t,
                    -2.77777777770154933936e-03 +
                        mul(t,
                            6.61375632143793436117e-05 +
                                mul(t,
                                    -1.65339022054652515390e-06 +
                                        mul(t, 4.13813679705723846039e-08)))));
    const double result =
        std::ldexp(1.0 - ((lo - mul(r, c) / (2.0 - c)) - hi), k);
    // Converting a finite double beyond the range of F is undefined behavior.
    if constexpr (std::numeric_limits<F>::max_exponent <
                  std::numeric_limits<double>::max_exponent)
      if (result > static_cast<double>(std::numeric_limits<F>::max()))
        return std::numeric_limits<F>::infinity();
    return static_cast<F>(result);
  }
}

/// log(1 + x), accurate for small x.
template <std::floating_point F> [[nodiscard]] F log1p(F x) noexcept {
  const F u = F{1} + x;
  if (u == F{1})
    return x;
  if (!(u > F{0}) || u > std::numeric_limits<F>::max())
    return log(u);
  return detail::mul(log(u), x / (u - F{1}));
}

/// exp(x) - 1, accurate for small x.
template <std::floating_point F> [[nodiscard]] F expm1(F x) noexcept {
  const F u = exp(x);
  if (u == F{1})
    return x;
  const F less = u - F{1};
  // From u >= 2 on, u - 1 loses nothing, and less * x could overflow for finite
  // results.
  if (less == F{-1} || u >= F{2} || u > std::numeric_limits<F>::max())
    return less;
  return detail::mul(less, x / log(u));
}

template <std::floating_point F> [[nodiscard]] F cbrt(F x) noexcept {
  if (x == F{0} || x != x || x - x != F{0})
    return x;
  const F a = x < F{0} ? -x : x;
  F y = exp(log(a) / F{3});
  y = (F{2} * y + a / detail::mul(y, y)) / F{3}; // one Newton step
  return x < F{0} ? -y : y;
}

} // namespace rnd::math

namespace rnd::detail {

// sin(q * pi/2 + r) for |r| <= pi/4.
inline double sine_kernel(double r, int quadrant) noexcept {
  const double z = mul(r, r);
  double v = 0.0;
  if ((quadrant & 1) == 0) {
    v = r +
        mul(mul(r, z),
            -1.66666666666666324348e-01 +
                mul(z,
                    8.33333333332248946124e-03 +
                        mul(z,
                            -1.98412698298579493134e-04 +
                                mul(z,
                                    2.75573137070700676789e-06 +
                                        mul(z,
                                            -2.50507602534068634195e-08 +
                                                mul(z,
                                                    1.58969099521155010221e-10))))));
  } else {
    v = 1.0 - 0.5 * z +
        mul(mul(z, z),
            4.16666666666666019037e-02 +
                mul(z,
                    -1.38888888888741095749e-03 +
                        mul(z,
                            2.48015872894767294178e-05 +
                                mul(z,
                                    -2.75573143513906633035e-07 +
                                        mul(z,
                                            2.08757232129817482790e-09 +
                                                mul(z,
                                                    -1.13596475577881948265e-11))))));
  }
  return quadrant >= 2 ? -v : v;
}

// sin (shift 0) or cos (shift 1) of an angle; |x| < 2^20.
inline double sine(double x, int shift) noexcept {
  const auto n = static_cast<std::int64_t>(mul(x, 6.36619772367581382433e-01) +
                                           (x < 0.0 ? -0.5 : 0.5));
  const double q = static_cast<double>(n);
  // pi/2 in three parts (fdlibm: pio2_1, pio2_2, pio2_2t). The first two have
  // 33 bits, so their products with q are exact even where x almost cancels.
  const double r = ((x - mul(q, 1.57079632673412561417)) -
                    mul(q, 6.07710050630396597660e-11)) -
                   mul(q, 2.02226624879595063154e-21);
  return sine_kernel(r, static_cast<int>((n + shift) & 3));
}

// The bits of 2/pi after one zero word.
inline constexpr std::array<u64, 20> two_over_pi{
    0x0000000000000000ull, 0xA2F9836E4E441529ull, 0xFC2757D1F534DDC0ull,
    0xDB6295993C439041ull, 0xFE5163ABDEBBC561ull, 0xB7246E3A424DD2E0ull,
    0x06492EEA09D1921Cull, 0xFE1DEB1CB129A73Eull, 0xE88235F52EBB4484ull,
    0xE99C7026B45F7E41ull, 0x3991D639835339F4ull, 0x9C845F8BBDF9283Bull,
    0x1FF897FFDE05980Full, 0xEF2F118B5A0A6D1Full, 0x6D367ECF27CB09B7ull,
    0x4F463F669E5FEA2Dull, 0x7527BAC7EBE5F17Bull, 0x3D0739F78A5292EAull,
    0x6BFB5FB11F8D5D08ull, 0x56033046FC7B6BABull};

// The same for finite |x| >= 2^20: Payne-Hanek reduction in integer arithmetic.
inline double sine_large(double x, int shift) noexcept {
  const u64 raw = std::bit_cast<u64>(x);
  const u64 m = (raw & 0x000F'FFFF'FFFF'FFFFull) | 0x0010'0000'0000'0000ull;
  const int e = static_cast<int>((raw >> 52) & 0x7FF) - 1075; // |x| = m * 2^e
  const auto start = static_cast<unsigned>(e + 62); // first bit that matters
  const std::size_t word = start / 64;
  const unsigned offset = start % 64;
  const auto window = [&](std::size_t k) {
    const u64 high = two_over_pi[word + k] << offset;
    return offset == 0 ? high
                       : high | (two_over_pi[word + k + 1] >> (64 - offset));
  };
  // The low 192 bits of m * window are (|x| * 2/pi mod 4) * 2^190.
  const U128 low = mul128(m, window(2)), mid = mul128(m, window(1));
  const u64 p1 = mid.lo + low.hi;
  const u64 p2 = m * window(0) + mid.hi + (p1 < low.hi ? 1u : 0u);
  int quadrant = static_cast<int>(p2 >> 62);
  u64 hi = (p2 << 2) | (p1 >> 62), lo = (p1 << 2) | (low.lo >> 62);
  const bool below = (hi >> 63) != 0; // nearer to the next multiple of pi/2
  if (below) {
    ++quadrant;
    lo = 0 - lo;
    hi = ~hi + (lo == 0 ? 1u : 0u);
  }
  const int zeros = std::countl_zero(hi); // at most about 62 for any double
  if (zeros > 0 && zeros < 64)
    hi = (hi << zeros) | (lo >> (64 - zeros));
  double r = mul(std::ldexp(static_cast<double>(hi), -64 - zeros),
                 1.57079632679489661923);
  if (below)
    r = -r;
  const bool negative = (raw >> 63) != 0;
  if (negative) { // sin is odd, cos is even
    r = -r;
    quadrant = -quadrant;
  }
  return sine_kernel(r, (quadrant + shift) & 3);
}

} // namespace rnd::detail

export namespace rnd::math {

template <std::floating_point F> [[nodiscard]] F sin(F x) noexcept {
  if constexpr (std::numeric_limits<F>::digits > 53)
    return std::sin(x);
  else {
    if (x == F{0})
      return x; // keeps the sign of -0.0
    const auto v = static_cast<double>(x);
    if (v > -0x1p20 && v < 0x1p20)
      return static_cast<F>(detail::sine(v, 0));
    if (!(v - v == 0.0))
      return std::numeric_limits<F>::quiet_NaN();
    return static_cast<F>(detail::sine_large(v, 0));
  }
}

template <std::floating_point F> [[nodiscard]] F cos(F x) noexcept {
  if constexpr (std::numeric_limits<F>::digits > 53)
    return std::cos(x);
  else {
    const auto v = static_cast<double>(x);
    if (v > -0x1p20 && v < 0x1p20)
      return static_cast<F>(detail::sine(v, 1));
    if (!(v - v == 0.0))
      return std::numeric_limits<F>::quiet_NaN();
    return static_cast<F>(detail::sine_large(v, 1));
  }
}

/// Bit-exact acos(x) on [-1, 1] using only IEEE-754 sqrt and non-contracted
/// arithmetic (no libm divergence across glibc/musl/libc++/MSVC).
template <std::floating_point F> [[nodiscard]] F acos(F x) noexcept {
  if constexpr (std::numeric_limits<F>::digits > 53)
    return std::acos(x);
  else {
    const double v = static_cast<double>(x);
    if (!(v >= -1.0 && v <= 1.0))
      return std::numeric_limits<F>::quiet_NaN();
    if (v == 1.0)
      return F{0};
    if (v == -1.0)
      return static_cast<F>(std::numbers::pi);
    const auto atan01 = [](double t) noexcept {
      // Reduce [0, 1] -> [0, tan(pi/12)] (~0.268), then to <= ~0.132 using
      // exact identity atan(t) = pi/12 + atan((t - c)/(1 + t*c)).
      constexpr double tan_pi_6 = 0.57735026918962576451;
      constexpr double tan_pi_12 = 0.26794919243112270647;
      constexpr double sqrt3 = 1.73205080756887729353;
      constexpr double pi_6 = 0.52359877559829887308;
      constexpr double pi_12 = 0.26179938779914943654;
      double base = 0.0;
      if (t > tan_pi_6) {
        // atan(t) = pi/6 + atan((sqrt3*t - 1) / (sqrt3 + t))
        t = (detail::mul(sqrt3, t) - 1.0) / (sqrt3 + t);
        base = pi_6;
      } else if (t > tan_pi_12) {
        // atan(t) = pi/12 + atan((t - tan(pi/12)) / (1 + t*tan(pi/12)))
        t = (t - tan_pi_12) / (1.0 + detail::mul(t, tan_pi_12));
        base = pi_12;
      }
      // On [-0.268, 0.268], degree-25 odd polynomial converges to < 1 ULP.
      const double t2 = detail::mul(t, t);
      double poly = 1.0 / 25.0;
      poly = detail::mul(poly, t2) - 1.0 / 23.0;
      poly = detail::mul(poly, t2) + 1.0 / 21.0;
      poly = detail::mul(poly, t2) - 1.0 / 19.0;
      poly = detail::mul(poly, t2) + 1.0 / 17.0;
      poly = detail::mul(poly, t2) - 1.0 / 15.0;
      poly = detail::mul(poly, t2) + 1.0 / 13.0;
      poly = detail::mul(poly, t2) - 1.0 / 11.0;
      poly = detail::mul(poly, t2) + 1.0 / 9.0;
      poly = detail::mul(poly, t2) - 1.0 / 7.0;
      poly = detail::mul(poly, t2) + 1.0 / 5.0;
      poly = detail::mul(poly, t2) - 1.0 / 3.0;
      return base + (t + detail::mul(detail::mul(t, t2), poly));
    };
    if (v >= 0.0) {
      const double t = std::sqrt((1.0 - v) / (1.0 + v));
      return static_cast<F>(detail::mul(2.0, atan01(t)));
    }
    const double t = std::sqrt((1.0 + v) / (1.0 - v));
    return static_cast<F>(std::numbers::pi - detail::mul(2.0, atan01(t)));
  }
}

} // namespace rnd::math

namespace rnd::detail {

// Joins two 32-bit words into one 64-bit word.
constexpr u64 join_u32(u32 high, u32 low) noexcept {
  return (static_cast<u64>(high) << 32) | low;
}

// Draws 64 uniform random bits from any URBG with an arbitrary range [min,
// max]: floor(log2(count)) bits are taken per call and surplus values are
// rejected (nothing is rejected for ranges of the form 2^k - 1).
template <std::uniform_random_bit_generator G> constexpr u64 draw_u64(G &g) {
  static_assert(sizeof(std::invoke_result_t<G &>) <= sizeof(u64),
                "rnd: generators wider than 64 bits are not supported");
  constexpr u64 lo = static_cast<u64>(G::min());
  constexpr u64 range = static_cast<u64>(G::max()) - lo;
  if constexpr (range == std::numeric_limits<u64>::max()) {
    return static_cast<u64>(g()) - lo;
  } else {
    constexpr int bits = std::bit_width(range + 1) - 1;
    static_assert(bits > 0,
                  "rnd: the generator must produce at least 2 distinct values");
    constexpr u64 mask = (u64{1} << bits) - 1;
    u64 r = 0;
    for (int got = 0; got < 64; got += bits) {
      u64 x = 0;
      do {
        x = static_cast<u64>(g()) - lo;
      } while (x > mask);
      r = (r << bits) | x;
    }
    return r;
  }
}

// Uniform number in [0, 1) with the maximum precision the type allows.
template <std::floating_point F> constexpr F to_unit(u64 x) noexcept {
  constexpr int bits = std::min(std::numeric_limits<F>::digits, 63);
  return static_cast<F>(x >> (64 - bits)) *
         (F{1} / static_cast<F>(u64{1} << bits));
}

// Unbiased number in [0, n) - Lemire's method (almost division-free).
template <std::uniform_random_bit_generator G>
constexpr u64 bounded(G &g, u64 n) {
  auto m = mul128(draw_u64(g), n);
  if (m.lo < n) {
    const u64 threshold = (0 - n) % n;
    while (m.lo < threshold)
      m = mul128(draw_u64(g), n);
  }
  return m.hi;
}

// Creates an engine from a 64-bit seed without implicit narrowing
// (-Wconversion/-Werror). A u64 is passed as is when the engine can use all of
// it. Otherwise it is folded to 32 bits: std::mt19937 may accept a 64-bit
// argument but ignores its high half. Standard engines that are seeded with a
// number of at most 32 bits. Their result_type (uint_fast32_t) has 64 bits on
// Linux and 32 on Windows and macOS, so the seed is folded first to give the
// same sequence everywhere. Adaptors follow their base engine.
template <class E> inline constexpr bool std_seed_32 = false;
template <class U, std::size_t W, std::size_t N, std::size_t M, std::size_t R,
          U A, std::size_t Sh, U D, std::size_t S, U B, std::size_t T, U C,
          std::size_t L, U F>
inline constexpr bool std_seed_32<
    std::mersenne_twister_engine<U, W, N, M, R, A, Sh, D, S, B, T, C, L, F>> =
    W <= 32;
template <class U, U A, U C, U M>
inline constexpr bool std_seed_32<std::linear_congruential_engine<U, A, C, M>> =
    M != 0 ? M - 1 <= std::numeric_limits<u32>::max()
           : std::numeric_limits<U>::digits <= 32;
template <class U, std::size_t W, std::size_t S, std::size_t R>
inline constexpr bool std_seed_32<std::subtract_with_carry_engine<U, W, S, R>> =
    W <= 32;
template <class E, std::size_t P, std::size_t R>
inline constexpr bool std_seed_32<std::discard_block_engine<E, P, R>> =
    std_seed_32<E>;
template <class E, std::size_t W, class U>
inline constexpr bool std_seed_32<std::independent_bits_engine<E, W, U>> =
    std_seed_32<E>;
template <class E, std::size_t K>
inline constexpr bool std_seed_32<std::shuffle_order_engine<E, K>> =
    std_seed_32<E>;

// Every other engine gets all 64 bits, whatever the width of its output; the
// seed is folded only if its constructor cannot take them.
template <class E> constexpr E make_engine(u64 seed_value) {
  const auto folded = static_cast<u32>(seed_value ^ (seed_value >> 32));
  if constexpr (std_seed_32<E>)
    return E(static_cast<typename E::result_type>(folded));
  else if constexpr (requires { E{seed_value}; })
    return E{seed_value};
  else if constexpr (requires { typename E::result_type; })
    return E(static_cast<typename E::result_type>(folded));
  else
    return E(seed_value);
}

constexpr bool is_ascii(std::string_view text) noexcept {
  return std::ranges::all_of(
      text, [](char c) { return static_cast<unsigned char>(c) < 0x80; });
}

// The code points of a UTF-8 string, each as a piece of it; nullopt if it is
// not valid UTF-8. Length of the UTF-8 character that starts at text[i], or 0
// if it is not valid.
constexpr std::size_t utf8_length(std::string_view text,
                                  std::size_t i) noexcept {
  const auto lead = static_cast<unsigned char>(text[i]);
  const std::size_t length = lead < 0x80   ? 1
                             : lead < 0xC2 ? 0
                             : lead < 0xE0 ? 2
                             : lead < 0xF0 ? 3
                             : lead < 0xF5 ? 4
                                           : 0;
  if (length == 0 || length > text.size() - i)
    return 0;
  for (std::size_t k = 1; k < length; ++k)
    if ((static_cast<unsigned char>(text[i + k]) & 0xC0) != 0x80)
      return 0;
  if (length > 2) { // overlong forms, surrogates, values above U+10FFFF
    const auto second = static_cast<unsigned char>(text[i + 1]);
    if ((lead == 0xE0 && second < 0xA0) || (lead == 0xED && second > 0x9F) ||
        (lead == 0xF0 && second < 0x90) || (lead == 0xF4 && second > 0x8F))
      return 0;
  }
  return length;
}

constexpr bool is_valid_utf8(std::string_view text) noexcept {
  for (std::size_t i = 0; i < text.size();) {
    const std::size_t length = utf8_length(text, i);
    if (length == 0)
      return false;
    i += length;
  }
  return true;
}

constexpr std::optional<std::vector<std::string_view>>
utf8_split(std::string_view text) {
  std::vector<std::string_view> out;
  for (std::size_t i = 0; i < text.size();) {
    const std::size_t length = utf8_length(text, i);
    if (length == 0)
      return std::nullopt;
    out.push_back(text.substr(i, length));
    i += length;
  }
  return out;
}

// True for valid UTF-8 with at least one character longer than a byte.
constexpr bool is_multibyte(std::string_view text) noexcept { // no allocation
  return !is_ascii(text) && is_valid_utf8(text);
}

// False for NaN and infinities (std::isfinite is not constexpr everywhere yet).
template <std::floating_point F> constexpr bool is_finite(F v) noexcept {
  return v - v == F{0};
}

// ln(k!) for a non-negative integer k. std::lgamma writes a global on some
// systems.
inline double log_factorial(double k) noexcept {
  if (k < 20.0) {
    static constexpr std::array<double, 20> exact{
        0.,
        0.,
        0.69314718055994530942,
        1.79175946922805500081,
        3.17805383034794561965,
        4.78749174278204599425,
        6.57925121201010099506,
        8.52516136106541430017,
        10.60460290274525022842,
        12.80182748008146961121,
        15.10441257307551529523,
        17.50230784587388583929,
        19.98721449566188614952,
        22.55216385312342288557,
        25.19122118273868150009,
        27.89927138384089156609,
        30.67186010608067280376,
        33.50507345013688888401,
        36.39544520803305357622,
        39.33988418719949403622};
    return exact[static_cast<std::size_t>(k)]; // k is a whole number >= 0
  }
  const double inv = 1.0 / k;
  const double inv2 = mul(inv, inv);
  return mul(k, math::log(k)) - k +
         mul(0.5, math::log(mul(2.0 * std::numbers::pi, k))) +
         mul(inv, 1.0 / 12.0 - mul(inv2, 1.0 / 360.0 - mul(inv2, 1.0 / 1260.0)));
}

// log1p(x) / x and expm1(x) / x, continuous at 0 (for the Zipf sampler).
inline double log1p_over(double x) noexcept {
  return std::fabs(x) > 1e-8 ? math::log1p(x) / x : 1.0 - x / 2.0;
}
inline double expm1_over(double x) noexcept {
  return std::fabs(x) > 1e-8 ? math::expm1(x) / x : 1.0 + x / 2.0;
}

// Seed sequence that takes its words from another generator. It lets split()
// fill the whole state of a child engine instead of expanding a single 64-bit
// seed.
template <class G> struct DrawnSeedSequence {
  using result_type = u32; // required by the standard engines

  G *source;

  template <class It> constexpr void generate(It first, It last) {
    for (; first != last; ++first)
      *first = static_cast<std::iter_value_t<It>>(source->next_u32());
  }
};

// Engines keyed by a writable range of 32-bit words.
template <class E>
concept word_keyed_engine =
    requires { typename E::key_type; } &&
    std::default_initializable<typename E::key_type> &&
    std::ranges::output_range<typename E::key_type &, u32> &&
    std::same_as<std::ranges::range_value_t<typename E::key_type>, u32> &&
    std::constructible_from<E, const typename E::key_type &>;

inline constexpr std::array<double, 8> normal_a{
    {3.3871328727963666080e+0, 1.3314166789178437745e+2,
     1.9715909503065514427e+3, 1.3731693765509461125e+4,
     4.5921953931549871457e+4, 6.7265770927008700853e+4,
     3.3430575583588128105e+4, 2.5090809287301226727e+3}};
inline constexpr std::array<double, 8> normal_b{
    {1.0, 4.2313330701600911252e+1, 6.8718700749205790830e+2,
     5.3941960214247511077e+3, 2.1213794301586595867e+4,
     3.9307895800092710610e+4, 2.8729085735721942674e+4,
     5.2264952788528545610e+3}};
inline constexpr std::array<double, 8> normal_c{
    {1.42343711074968357734e+0, 4.63033784615654529590e+0,
     5.76949722146069140550e+0, 3.64784832476320460504e+0,
     1.27045825245236838258e+0, 2.41780725177450611770e-1,
     2.27238449892691845833e-2, 7.74545014278341407640e-4}};
inline constexpr std::array<double, 8> normal_d{
    {1.0, 2.05319162663775882187e+0, 1.67638483018380384940e+0,
     6.89767334985100004550e-1, 1.48103976427480074590e-1,
     1.51986665636164571966e-2, 5.47593808499534494600e-4,
     1.05075007164441684324e-9}};
inline constexpr std::array<double, 8> normal_e{
    {6.65790464350110377720e+0, 5.46378491116411436990e+0,
     1.78482653991729133580e+0, 2.96560571828504891230e-1,
     2.65321895265761230930e-2, 1.24266094738807843860e-3,
     2.71155556874348757815e-5, 2.01033439929228813265e-7}};
inline constexpr std::array<double, 8> normal_f{
    {1.0, 5.99832206555887937690e-1, 1.36929880922735805310e-1,
     1.48753612908506148525e-2, 7.86869131145613259100e-4,
     1.84631831751005468180e-5, 1.42151175831644588870e-7,
     2.04426310338993978564e-15}};

[[nodiscard]] constexpr double horner(double x,
                                      const std::array<double, 8> &c) noexcept {
  double r = c[7];
  for (std::size_t i = 7; i-- > 0;)
    r = mul(r, x) + c[i];
  return r;
}

// Central region |q| <= 0.425 (85 % of draws): only + - * /.
[[nodiscard]] constexpr double normal_central(double q) noexcept {
  const double r = 0.180625 - mul(q, q);
  return mul(q, horner(r, normal_a)) / horner(r, normal_b);
}

// Inverse CDF of the standard normal distribution for p in (0, 1): algorithm
// AS241 (M. Wichura, 1988).
[[nodiscard]] inline double inverse_normal_cdf(double p) noexcept {
  const double q = p - 0.5;
  if (std::fabs(q) <= 0.425)
    return normal_central(q);
  double r = std::sqrt(-math::log(q < 0.0 ? p : 1.0 - p));
  double x = 0.0;
  if (r <= 5.0) {
    r -= 1.6;
    x = horner(r, normal_c) / horner(r, normal_d);
  } else {
    r -= 5.0;
    x = horner(r, normal_e) / horner(r, normal_f);
  }
  return q < 0.0 ? -x : x;
}

// The midpoint of one of 2^52 cells: strictly inside (0, 1).
[[nodiscard]] constexpr double open_unit(u64 word) noexcept {
  return (static_cast<double>(word >> 12) + 0.5) * 0x1p-52;
}

// Parameter checks shared by Rng and rnd::dist.
[[nodiscard]] constexpr bool positive(double v) noexcept {
  return v > 0.0 && is_finite(v);
}
[[nodiscard]] constexpr bool valid_weight(double v) noexcept {
  return v >= 0.0 && is_finite(v);
}
// Below 1e-300 the logarithm of a gamma value is not representable.
[[nodiscard]] constexpr bool valid_shape(double v) noexcept {
  return v >= 1e-300 && is_finite(v);
}

} // namespace rnd::detail

export namespace rnd {

// ----------------------------------------------------------------- concepts --

/// Integral types up to 64 bits, except bool.
template <class T>
concept integer_type =
    std::integral<T> && !std::same_as<std::remove_cv_t<T>, bool> &&
    sizeof(T) <= sizeof(std::uint64_t); // 128-bit integers would be truncated

/// Anything with a std::seed_seq-style `generate(first, last)` member.
template <class S>
concept seed_sequence = requires(S &seq, std::array<std::uint32_t, 2> &words) {
  seq.generate(words.begin(), words.end());
};

// ------------------------------------------------------------------- errors --

enum class Error : std::uint8_t {
  empty_range,       ///< empty range / no elements
  invalid_weight,    ///< negative, NaN or infinite weight
  zero_total_weight, ///< the weights sum to zero
  size_mismatch,     ///< sizes of items and weights differ
  parse_error,       ///< the string could not be parsed
  out_of_range,      ///< a parameter is outside the allowed limits
  invalid_state,     ///< an engine state that the engine cannot work with
  invalid_alphabet,  ///< multi-byte characters where one byte per character is
                     ///< required
};

[[nodiscard]] constexpr std::string_view message(Error e) noexcept {
  switch (e) {
  case Error::empty_range:
    return "empty range";
  case Error::invalid_weight:
    return "invalid weight";
  case Error::zero_total_weight:
    return "total weight is zero";
  case Error::size_mismatch:
    return "size mismatch";
  case Error::parse_error:
    return "parse error";
  case Error::out_of_range:
    return "value out of range";
  case Error::invalid_state:
    return "invalid engine state";
  case Error::invalid_alphabet:
    return "alphabet has multi-byte characters";
  }
  return "unknown error"; // an Error is a byte: any value can arrive from
                          // outside
}

/// Engines that can export and import their internal state (replays, save
/// games, reproducible distributed runs). `set_state` rejects states the engine
/// cannot use.
template <class E>
concept serializable_engine = requires(E &engine, const E &const_engine,
                                       const typename E::state_type &state) {
  { const_engine.get_state() } -> std::same_as<typename E::state_type>;
  { engine.set_state(state) } -> std::same_as<std::expected<void, Error>>;
};

} // namespace rnd

namespace rnd::detail {

// State layouts that save(), load() and stream() can walk word by word: one
// unsigned integer or a fixed-size array of them.
// bool and the character types are "unsigned integers" to the language only.
// (cv-qualifiers do not make a difference to the language, so they are
// removed.)
template <class T>
concept unsigned_word = std::unsigned_integral<std::remove_cv_t<T>> &&
                        sizeof(std::remove_cv_t<T>) <= sizeof(std::uint64_t) &&
                        !std::same_as<std::remove_cv_t<T>, bool> &&
                        !std::same_as<std::remove_cv_t<T>, char> &&
                        !std::same_as<std::remove_cv_t<T>, wchar_t> &&
                        !std::same_as<std::remove_cv_t<T>, char8_t> &&
                        !std::same_as<std::remove_cv_t<T>, char16_t> &&
                        !std::same_as<std::remove_cv_t<T>, char32_t>;
// load() default-constructs the state and writes the words into it.
template <class S>
concept word_state = std::default_initializable<S> && !std::is_const_v<S> &&
                     (unsigned_word<S> ||
                      (std::ranges::forward_range<S> &&
                       requires { std::tuple_size<S>::value; } &&
                       unsigned_word<std::ranges::range_value_t<S>> &&
                       std::assignable_from<std::ranges::range_reference_t<S>,
                                            std::ranges::range_value_t<S>>));
template <class E>
concept word_serializable =
    serializable_engine<E> && word_state<typename E::state_type>;

// The unix time in whole milliseconds (rounded down), clamped to [0, 2^48 - 1].
// Done on the tick count: duration_cast<milliseconds> would overflow (or cast a
// huge or NaN floating-point count to an integer) for coarse and floating-point
// durations.
template <class Duration>
[[nodiscard]] std::uint64_t
clamped_milliseconds(std::chrono::sys_time<Duration> time) noexcept {
  constexpr std::uint64_t max_ms = 0xFFFF'FFFF'FFFFull;
  using Rep = typename Duration::rep;
  using Ratio = std::ratio_divide<typename Duration::period,
                                  std::milli>; // ms = ticks * num / den
  const Rep count = time.time_since_epoch().count();
  if constexpr (std::floating_point<Rep>) {
    if (!(count > Rep{0}))
      return 0; // before 1970 or NaN
    const long double ms = static_cast<long double>(count) *
                           static_cast<long double>(Ratio::num) /
                           static_cast<long double>(Ratio::den);
    return ms >= static_cast<long double>(max_ms)
               ? max_ms
               : static_cast<std::uint64_t>(ms);
  } else {
    static_assert(sizeof(Rep) <= sizeof(std::uint64_t),
                  "rnd: time points with a representation wider than 64 bits");
    if (count <= Rep{0})
      return 0;
    const auto num = static_cast<std::uint64_t>(Ratio::num),
               den = static_cast<std::uint64_t>(Ratio::den);
    const U128 product = mul128(static_cast<std::uint64_t>(count), num),
               limit = mul128(max_ms, den);
    if (product.hi > limit.hi ||
        (product.hi == limit.hi && product.lo >= limit.lo))
      return max_ms;
    if (product.hi == 0)
      return product.lo / den;
    // product < max_ms * den, so the quotient has 48 bits and product.hi < den:
    // long division
    std::uint64_t quotient = 0, rest = product.hi;
    for (int bit = 63; bit >= 0; --bit) {
      const bool carry = (rest >> 63) != 0;
      rest = (rest << 1) | ((product.lo >> bit) & 1u);
      quotient <<= 1;
      if (carry || rest >= den) {
        rest -= den;
        quotient |= 1u;
      }
    }
    return quotient;
  }
}

// The value just below hi (towards lo < hi). std::nextafter is not constexpr in
// every standard library, so constant evaluation steps the IEEE-754 bits.
template <std::floating_point F>
[[nodiscard]] constexpr F step_down(F hi, F lo) noexcept {
  if constexpr (std::numeric_limits<F>::is_iec559 &&
                (sizeof(F) == 4 || sizeof(F) == 8)) {
    if (std::is_constant_evaluated()) {
      using Bits =
          std::conditional_t<sizeof(F) == 4, std::uint32_t, std::uint64_t>;
      if (hi == F{0})
        return -std::numeric_limits<F>::denorm_min();
      const auto bits = std::bit_cast<Bits>(hi);
      return std::bit_cast<F>(
          static_cast<Bits>(hi > F{0} ? bits - 1 : bits + 1));
    }
  }
  return std::nextafter(hi, lo);
}

struct WeightSummary {
  double total;      // sum of weights divided by scale
  double scale;      // 1.0 normally, or max_weight if raw sum would overflow
  std::size_t count;
};

// Validates the weights and sums them in one pass without allocating.
// If the raw sum overflows to +inf while every weight is finite, rescales by
// the maximum weight so valid huge weights (e.g. {1e308, 1e308}) still work.
template <std::ranges::forward_range W>
[[nodiscard]] std::expected<WeightSummary, Error>
summarize_weights(W &&weights) {
  double total = 0.0;
  double max_w = 0.0;
  std::size_t count = 0;
  for (auto &&w : weights) {
    const auto x = static_cast<double>(w);
    if (!valid_weight(x))
      return std::unexpected{Error::invalid_weight};
    total += x;
    if (x > max_w)
      max_w = x;
    ++count;
  }
  if (count == 0)
    return std::unexpected{Error::empty_range};
  if (max_w == 0.0)
    return std::unexpected{Error::zero_total_weight};
  if (!std::isfinite(total)) {
    double scaled_total = 0.0;
    for (auto &&w : weights)
      scaled_total += static_cast<double>(w) / max_w;
    return WeightSummary{scaled_total, max_w, count};
  }
  return WeightSummary{total, 1.0, count};
}

} // namespace rnd::detail

export namespace rnd {

// ----------------------------------------------------------------- alphabets
// --

namespace charset {
inline constexpr std::string_view digits = "0123456789";
inline constexpr std::string_view lower = "abcdefghijklmnopqrstuvwxyz";
inline constexpr std::string_view upper = "ABCDEFGHIJKLMNOPQRSTUVWXYZ";
inline constexpr std::string_view alpha =
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ";
inline constexpr std::string_view alnum =
    "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ";
inline constexpr std::string_view hex_lower = "0123456789abcdef";
inline constexpr std::string_view hex_upper = "0123456789ABCDEF";
inline constexpr std::string_view symbols = "!#$%&()*+,-./:;<=>?@[]^_{|}~";
inline constexpr std::string_view base64url =
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
inline constexpr std::string_view crockford_base32 =
    "0123456789ABCDEFGHJKMNPQRSTVWXYZ";
inline constexpr std::string_view base58 =
    "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz";
inline constexpr std::string_view unambiguous =
    "23456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnpqrstuvwxyz";
} // namespace charset

} // namespace rnd

/// std::format("{}", rnd::Error::empty_range)
template <>
struct std::formatter<rnd::Error> : std::formatter<std::string_view> {
  template <class Context> auto format(rnd::Error e, Context &ctx) const {
    return std::formatter<std::string_view>::format(rnd::message(e), ctx);
  }
};

export namespace rnd {

// ------------------------------------------------------------------ engines --

/// SplitMix64 - a simple fast generator; used to expand seeds.
class SplitMix64 {
public:
  using result_type = std::uint64_t;
  static constexpr std::string_view name = "splitmix64"; ///< tag in Rng::save()
  using state_type = std::uint64_t;
  static constexpr result_type min() noexcept { return 0; }
  static constexpr result_type max() noexcept {
    return std::numeric_limits<result_type>::max();
  }

  constexpr explicit SplitMix64(std::uint64_t seed = 0) noexcept
      : state_{seed} {}

  template <seed_sequence S> constexpr explicit SplitMix64(S &seq) {
    std::array<std::uint32_t, 2> words{};
    seq.generate(words.begin(), words.end());
    state_ = detail::join_u32(words[0], words[1]);
  }

  constexpr result_type operator()() noexcept {
    state_ += 0x9E37'79B9'7F4A'7C15ull;
    std::uint64_t z = state_;
    z = (z ^ (z >> 30)) * 0xBF58'476D'1CE4'E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D0'49BB'1331'11EBull;
    return z ^ (z >> 31);
  }

  /// Skips n values in O(1): the state is a plain counter with a fixed step.
  constexpr void discard(std::uint64_t n) noexcept {
    state_ += n * 0x9E37'79B9'7F4A'7C15ull;
  }

  /// Exports the internal state; feeding it to set_state() resumes the exact
  /// sequence.
  [[nodiscard]] constexpr state_type get_state() const noexcept {
    return state_;
  }

  /// Imports a state. Every 64-bit value is valid for SplitMix64.
  [[nodiscard]] constexpr std::expected<void, Error>
  set_state(state_type state) noexcept {
    state_ = state;
    return {};
  }

  // Written out by hand: GCC 15 crashes on a defaulted friend imported from a
  // module.
  friend constexpr bool operator==(const SplitMix64 &a,
                                   const SplitMix64 &b) noexcept {
    return a.state_ == b.state_;
  }

private:
  std::uint64_t state_;
};

/// xoshiro256** - a fast high-quality general-purpose generator (period 2^256 -
/// 1).
class Xoshiro256StarStar {
public:
  using result_type = std::uint64_t;
  static constexpr std::string_view name =
      "xoshiro256ss"; ///< tag in Rng::save()
  using state_type = std::array<std::uint64_t, 4>;
  static constexpr result_type min() noexcept { return 0; }
  static constexpr result_type max() noexcept {
    return std::numeric_limits<result_type>::max();
  }

  constexpr explicit Xoshiro256StarStar(
      std::uint64_t seed = 0x2545'F491'4F6C'DD1Dull) noexcept {
    SplitMix64 sm{seed};
    for (auto &word : s_)
      word = sm();
    fix_zero_state();
  }

  /// Seeds all 256 bits of state from a std::seed_seq-style sequence.
  template <seed_sequence S> constexpr explicit Xoshiro256StarStar(S &seq) {
    std::array<std::uint32_t, 8> words{};
    seq.generate(words.begin(), words.end());
    for (std::size_t i = 0; i < s_.size(); ++i)
      s_[i] = detail::join_u32(words[2 * i], words[2 * i + 1]);
    fix_zero_state();
  }

  constexpr result_type operator()() noexcept {
    const std::uint64_t result = std::rotl(s_[1] * 5, 7) * 9;
    const std::uint64_t t = s_[1] << 17;
    s_[2] ^= s_[0];
    s_[3] ^= s_[1];
    s_[1] ^= s_[2];
    s_[0] ^= s_[3];
    s_[2] ^= t;
    s_[3] = std::rotl(s_[3], 45);
    return result;
  }

  /// Equivalent to 2^128 calls of operator(); for independent parallel streams.
  constexpr void jump() noexcept {
    apply_jump({0x180E'C6D3'3CFD'0ABAull, 0xD5A6'1266'F0C9'392Cull,
                0xA958'2618'E03F'C9AAull, 0x39AB'DC45'29B1'661Cull});
  }

  /// Equivalent to 2^192 calls: split into clusters with long_jump(), then give
  /// the workers inside a cluster their own streams with jump().
  constexpr void long_jump() noexcept {
    apply_jump({0x76E1'5D3E'FEFD'CBBFull, 0xC500'4E44'1C52'2FB3ull,
                0x7771'0069'854E'E241ull, 0x3910'9BB0'2ACB'E635ull});
  }

private:
  constexpr void apply_jump(const std::array<std::uint64_t, 4> &poly) noexcept {
    std::array<std::uint64_t, 4> acc{};
    for (const std::uint64_t word : poly) {
      for (int b = 0; b < 64; ++b) {
        if ((word >> b) & 1u)
          for (std::size_t i = 0; i < 4; ++i)
            acc[i] ^= s_[i];
        (*this)();
      }
    }
    s_ = acc;
  }

public:
  constexpr void discard(std::uint64_t n) noexcept {
    while (n--)
      (*this)();
  }

  /// Exports the four state words; feeding them to set_state() resumes the
  /// exact sequence.
  [[nodiscard]] constexpr state_type get_state() const noexcept { return s_; }

  /// Imports a state. The all-zero state is a fixed point of xoshiro and is
  /// rejected.
  [[nodiscard]] constexpr std::expected<void, Error>
  set_state(const state_type &state) noexcept {
    if (std::ranges::all_of(state, [](std::uint64_t w) { return w == 0; }))
      return std::unexpected{Error::invalid_state};
    s_ = state;
    return {};
  }

  // Written out by hand: GCC 15 crashes on a defaulted friend imported from a
  // module.
  friend constexpr bool operator==(const Xoshiro256StarStar &a,
                                   const Xoshiro256StarStar &b) noexcept {
    return a.s_ == b.s_;
  }

private:
  constexpr void fix_zero_state() noexcept {
    if (std::ranges::all_of(s_, [](std::uint64_t w) { return w == 0; }))
      s_[0] = 1;
  }

  std::array<std::uint64_t, 4> s_{};
};

/// PCG32 (XSH-RR) - a compact 32-bit generator with stream selection.
class Pcg32 {
public:
  using result_type = std::uint32_t;
  static constexpr std::string_view name = "pcg32"; ///< tag in Rng::save()
  using state_type = std::array<std::uint64_t, 2>;  ///< {state, increment}
  static constexpr result_type min() noexcept { return 0; }
  static constexpr result_type max() noexcept {
    return std::numeric_limits<result_type>::max();
  }

  constexpr explicit Pcg32(
      std::uint64_t seed = 0x853C'49E6'748F'EA9Bull,
      std::uint64_t stream = 0xDA3E'39CB'94B9'5BDBull) noexcept
      : state_{0}, inc_{0} {
    init(seed, stream);
  }

  /// Seeds state and stream from a std::seed_seq-style sequence.
  template <seed_sequence S>
  constexpr explicit Pcg32(S &seq) : state_{0}, inc_{0} {
    std::array<std::uint32_t, 4> words{};
    seq.generate(words.begin(), words.end());
    init(detail::join_u32(words[0], words[1]),
         detail::join_u32(words[2], words[3]));
  }

  constexpr result_type operator()() noexcept {
    const std::uint64_t old = state_;
    state_ = old * 6364136223846793005ull + inc_;
    const auto xorshifted =
        static_cast<std::uint32_t>(((old >> 18u) ^ old) >> 27u);
    const int rot = static_cast<int>(old >> 59u);
    return std::rotr(xorshifted, rot);
  }

  /// The same as `delta` calls of operator(), in O(log delta).
  constexpr void discard(std::uint64_t delta) noexcept { advance(delta); }
  constexpr void advance(std::uint64_t delta) noexcept {
    std::uint64_t multiplier = 6364136223846793005ull, increment = inc_;
    std::uint64_t total_multiplier = 1, total_increment = 0;
    for (; delta != 0; delta >>= 1) {
      if ((delta & 1u) != 0) {
        total_multiplier *= multiplier;
        total_increment = total_increment * multiplier + increment;
      }
      increment *= multiplier + 1;
      multiplier *= multiplier;
    }
    state_ = total_multiplier * state_ + total_increment;
  }

  /// Exports {state, increment}; feeding them to set_state() resumes the exact
  /// sequence.
  [[nodiscard]] constexpr state_type get_state() const noexcept {
    return {state_, inc_};
  }

  /// Imports a state. The increment must be odd, otherwise the period
  /// collapses.
  [[nodiscard]] constexpr std::expected<void, Error>
  set_state(const state_type &state) noexcept {
    if ((state[1] & 1u) == 0)
      return std::unexpected{Error::invalid_state};
    state_ = state[0];
    inc_ = state[1];
    return {};
  }

  // Written out by hand: GCC 15 crashes on a defaulted friend imported from a
  // module.
  friend constexpr bool operator==(const Pcg32 &a, const Pcg32 &b) noexcept {
    return a.state_ == b.state_ && a.inc_ == b.inc_;
  }

private:
  constexpr void init(std::uint64_t seed, std::uint64_t stream) noexcept {
    inc_ = (stream << 1) | 1u;
    (*this)();
    state_ += seed;
    (*this)();
  }

  std::uint64_t state_;
  std::uint64_t inc_;
};

/// ChaCha8 - a stream cipher used as a cryptographically strong generator.
/// Rng<ChaCha8> is the reproducible variant; for secrets use SecureRng or
/// rnd::secure(). Seeding from a 64-bit number is for reproducible tests, never
/// for secrets. No forward secrecy or fork() protection; the implementation is
/// not audited.
class ChaCha8 {
public:
  using result_type = std::uint32_t;
  static constexpr std::string_view name = "chacha8"; ///< tag in Rng::save()
  using key_type = std::array<std::uint32_t, 8>;
  using state_type = std::array<std::uint32_t, 11>; ///< {key[8], counter lo,
                                                    ///< counter hi, position}
  static constexpr result_type min() noexcept { return 0; }
  static constexpr result_type max() noexcept {
    return std::numeric_limits<result_type>::max();
  }

  constexpr explicit ChaCha8(const key_type &key) noexcept : key_{key} {}

  /// Deterministic, NOT secure.
  constexpr explicit ChaCha8(std::uint64_t seed) noexcept {
    SplitMix64 sm{seed};
    for (auto &word : key_)
      word = static_cast<std::uint32_t>(sm() >> 32);
  }

  template <seed_sequence S> constexpr explicit ChaCha8(S &seq) {
    seq.generate(key_.begin(), key_.end());
  }

  /// A full 256-bit key from the operating system's generator. Unlike
  /// entropy_seed() there is no fallback: it throws if the system cannot
  /// provide one.
  [[nodiscard]] static ChaCha8 from_entropy() {
    key_type key{};
    detail::os_random(key.data(), sizeof key);
    return ChaCha8{key};
  }

  // counter_ is the number of the block being read, or of the next one once all
  // 16 words are used. It wraps at 2^64 blocks without leaving the state space.
  constexpr result_type operator()() noexcept {
    if (position_ == block_.size()) {
      generate(counter_);
      position_ = 0;
    }
    const result_type word = block_[position_++];
    if (position_ == block_.size())
      ++counter_;
    return word;
  }

  /// The same as `n` calls of operator(), in O(1).
  constexpr void discard(std::uint64_t n) noexcept {
    if (n == 0)
      return;
    const bool buffered =
        position_ < block_.size(); // block_ holds block counter_
    const std::uint64_t total = (buffered ? position_ : 0) + n % 16;
    const std::uint64_t blocks = n / 16 + total / 16;
    counter_ += blocks;
    position_ = static_cast<std::size_t>(total % 16);
    if (position_ == 0)
      position_ = 16; // whole blocks used: counter_ is the next one
    else if (!buffered || blocks != 0)
      generate(counter_);
  }

  [[nodiscard]] constexpr state_type get_state() const noexcept {
    state_type state{};
    std::ranges::copy(key_, state.begin());
    state[8] = static_cast<std::uint32_t>(counter_);
    state[9] = static_cast<std::uint32_t>(counter_ >> 32);
    state[10] = static_cast<std::uint32_t>(position_);
    return state;
  }

  [[nodiscard]] constexpr std::expected<void, Error>
  set_state(const state_type &state) noexcept {
    // 0 would be a second spelling of "16 of the block before".
    if (state[10] == 0 || state[10] > 16)
      return std::unexpected{Error::invalid_state};
    std::copy_n(state.begin(), key_.size(), key_.begin());
    counter_ = detail::join_u32(state[9], state[8]);
    position_ = state[10];
    if (position_ < block_.size())
      generate(counter_);
    return {};
  }

  friend constexpr bool operator==(const ChaCha8 &a,
                                   const ChaCha8 &b) noexcept {
    return a.get_state() == b.get_state();
  }

private:
  constexpr void generate(std::uint64_t counter) noexcept {
    const std::array<std::uint32_t, 16> input{
        0x6170'7865u,
        0x3320'646Eu,
        0x7962'2D32u,
        0x6B20'6574u,
        key_[0],
        key_[1],
        key_[2],
        key_[3],
        key_[4],
        key_[5],
        key_[6],
        key_[7],
        static_cast<std::uint32_t>(counter),
        static_cast<std::uint32_t>(counter >> 32),
        0u,
        0u};
    auto x = input;
    const auto quarter = [&x](std::size_t a, std::size_t b, std::size_t c,
                              std::size_t d) {
      x[a] += x[b];
      x[d] = std::rotl(x[d] ^ x[a], 16);
      x[c] += x[d];
      x[b] = std::rotl(x[b] ^ x[c], 12);
      x[a] += x[b];
      x[d] = std::rotl(x[d] ^ x[a], 8);
      x[c] += x[d];
      x[b] = std::rotl(x[b] ^ x[c], 7);
    };
    for (int round = 0; round < 8; round += 2) {
      quarter(0, 4, 8, 12);
      quarter(1, 5, 9, 13);
      quarter(2, 6, 10, 14);
      quarter(3, 7, 11, 15);
      quarter(0, 5, 10, 15);
      quarter(1, 6, 11, 12);
      quarter(2, 7, 8, 13);
      quarter(3, 4, 9, 14);
    }
    for (std::size_t i = 0; i < block_.size(); ++i)
      block_[i] = x[i] + input[i];
  }

  key_type key_{};
  std::array<std::uint32_t, 16> block_{};
  std::uint64_t counter_ = 0;
  std::size_t position_ = 16;
};

static_assert(std::uniform_random_bit_generator<ChaCha8>);
static_assert(serializable_engine<ChaCha8>);
static_assert(std::uniform_random_bit_generator<SplitMix64>);
static_assert(std::uniform_random_bit_generator<Xoshiro256StarStar>);
static_assert(std::uniform_random_bit_generator<Pcg32>);
static_assert(serializable_engine<SplitMix64>);
static_assert(serializable_engine<Xoshiro256StarStar>);
static_assert(serializable_engine<Pcg32>);

/// Four xoshiro256** generators advanced together (auto-vectorized), for
/// filling large buffers. Lane i is the seeded generator after i jumps, so the
/// lanes never overlap. Output order: lane 0, 1, 2, 3, 0, ... on every
/// platform.
class Xoshiro256x4 {
public:
  using result_type = std::uint64_t;
  static constexpr std::string_view name =
      "xoshiro256x4";                               ///< tag in Rng::save()
  using state_type = std::array<std::uint64_t, 17>; ///< {words[16], used}
  static constexpr result_type min() noexcept { return 0; }
  static constexpr result_type max() noexcept {
    return std::numeric_limits<result_type>::max();
  }

  /// The words handed out from the buffer are not stored: they are the output
  /// of the step before the state, so a state is the same for equal generators
  /// and set_state() cannot be given words that no seed produces.
  [[nodiscard]] constexpr state_type get_state() const noexcept {
    auto saved = s_;
    if (used_ <
        4) // the buffer holds the output of the step that led to s_: go back
      for (std::size_t lane = 0; lane < 4; ++lane)
        unstep(saved[0][lane], saved[1][lane], saved[2][lane], saved[3][lane]);
    state_type state{};
    for (std::size_t i = 0; i < 16; ++i)
      state[i] = saved[i / 4][i % 4];
    state[16] = used_;
    return state;
  }

  [[nodiscard]] constexpr std::expected<void, Error>
  set_state(const state_type &state) noexcept {
    // Only what get_state() can return: 1..4 words used.
    if (state[16] == 0 || state[16] > 4)
      return std::unexpected{Error::invalid_state};
    for (std::size_t lane = 0; lane < 4;
         ++lane) // an all-zero lane would stay zero
      if ((state[lane] | state[4 + lane] | state[8 + lane] |
           state[12 + lane]) == 0)
        return std::unexpected{Error::invalid_state};
    for (std::size_t i = 0; i < 16; ++i)
      s_[i / 4][i % 4] = state[i];
    used_ = static_cast<std::size_t>(state[16]);
    buffer_.fill(0);
    if (used_ < 4)
      blocks(buffer_.data(), 1); // the unused words come back from the state
    return {};
  }

  friend constexpr bool operator==(const Xoshiro256x4 &a,
                                   const Xoshiro256x4 &b) noexcept {
    return a.get_state() == b.get_state();
  }

  constexpr explicit Xoshiro256x4(std::uint64_t seed = 0) noexcept
      : Xoshiro256x4(Xoshiro256StarStar{seed}) {}

  template <seed_sequence S>
  constexpr explicit Xoshiro256x4(S &seq)
      : Xoshiro256x4(Xoshiro256StarStar{seq}) {}

  constexpr result_type operator()() noexcept {
    if (used_ == 4) {
      blocks(buffer_.data(), 1);
      used_ = 0;
    }
    return buffer_[used_++];
  }

  /// The same values as out.size() calls of operator(), without the per-call
  /// overhead.
  constexpr void fill(std::span<std::uint64_t> out) noexcept {
    std::size_t i = 0;
    while (i < out.size() && used_ != 4)
      out[i++] = buffer_[used_++];
    const std::size_t whole = (out.size() - i) / 4;
    if (whole != 0)
      blocks(out.data() + i, whole);
    for (i += whole * 4; i < out.size(); ++i)
      out[i] = (*this)();
  }

  /// Skips n outputs, matching n calls to operator().
  constexpr void discard(std::uint64_t n) noexcept {
    while (n != 0 && used_ != 4) {
      ++used_;
      --n;
    }
    const std::uint64_t whole = n / 4;
    if (whole != 0) {
      std::array<std::uint64_t, 4> sink{};
      for (std::uint64_t i = 0; i < whole; ++i)
        blocks(sink.data(), 1);
    }
    const std::size_t rem = static_cast<std::size_t>(n % 4);
    if (rem != 0) {
      blocks(buffer_.data(), 1);
      used_ = rem;
    }
  }

  /// Advances each lane by 4 * 2^128 steps so the four lanes stay completely
  /// disjoint from the original generator.
  constexpr void jump() noexcept { jump_lanes(false); }

  /// Advances each lane by 2^192 steps (preserving lane independence).
  constexpr void long_jump() noexcept { jump_lanes(true); }

  /// Doubles in [0, 1), the same mapping as Rng::unit().
  constexpr void fill_unit(std::span<double> out) noexcept {
    std::array<std::uint64_t, 256> words{};
    while (!out.empty()) {
      const std::size_t n = std::min(out.size(), words.size());
      fill(std::span{words}.first(n));
      for (std::size_t i = 0; i < n; ++i)
        out[i] = detail::to_unit<double>(words[i]);
      out = out.subspan(n);
    }
  }

private:
  constexpr void jump_lanes(bool is_long) noexcept {
    auto st = get_state();
    for (std::size_t lane = 0; lane < 4; ++lane) {
      Xoshiro256StarStar eng{0};
      static_cast<void>(
          eng.set_state({st[lane], st[4 + lane], st[8 + lane], st[12 + lane]}));
      if (is_long) {
        eng.long_jump();
      } else {
        // Lanes start at 0, 1, 2, 3 * 2^128; advance each by 4 * 2^128 so
        // jumped lanes start at 4, 5, 6, 7 * 2^128 with zero overlap.
        for (int k = 0; k < 4; ++k)
          eng.jump();
      }
      const auto next = eng.get_state();
      for (std::size_t w = 0; w < 4; ++w)
        st[w * 4 + lane] = next[w];
    }
    static_cast<void>(set_state(st)); // preserves partial-block used_ offset
  }
  // The four lanes are the base generator and its three jumps: 2^128 apart.
  constexpr explicit Xoshiro256x4(Xoshiro256StarStar lane) noexcept {
    for (std::size_t i = 0; i < 4; ++i) {
      const auto words = lane.get_state();
      for (std::size_t w = 0; w < 4; ++w)
        s_[w][i] = words[w];
      if (i + 1 < 4)
        lane.jump();
    }
  }

  // Plain C++ on pairs of lanes: compilers turn it into SIMD instructions
  // (SSE2, AVX2, NEON) without intrinsics or vector extensions.
  struct Pair {
    std::uint64_t v[2];
    static constexpr Pair xored(Pair x, Pair y) noexcept {
      return {{x.v[0] ^ y.v[0], x.v[1] ^ y.v[1]}};
    }
    static constexpr Pair sum(Pair x, Pair y) noexcept {
      return {{x.v[0] + y.v[0], x.v[1] + y.v[1]}};
    }
    static constexpr Pair shifted(Pair x, int k) noexcept {
      return {{x.v[0] << k, x.v[1] << k}};
    }
    static constexpr Pair rotated(Pair x, int k) noexcept {
      return {{std::rotl(x.v[0], k), std::rotl(x.v[1], k)}};
    }
  };

  // The inverse of one xoshiro256 step (a, b, c, d are its four state words).
  static constexpr void unstep(std::uint64_t &a, std::uint64_t &b,
                               std::uint64_t &c, std::uint64_t &d) noexcept {
    const std::uint64_t d1 = std::rotr(d, 45); // d ^ b before the rotation
    const std::uint64_t y = b ^ c;             // b ^ (b << 17)
    const std::uint64_t y1 = y ^ (y << 17);    // b ^ (b << 34)
    const std::uint64_t b0 = y1 ^ (y1 << 34);  // b: the shift by 68 is gone
    const std::uint64_t a0 = a ^ d1;
    c = b ^ b0 ^ a0;
    d = d1 ^ b0;
    a = a0;
    b = b0;
  }

  constexpr void blocks(std::uint64_t *out, std::size_t count) noexcept {
    using State =
        std::array<std::array<Pair, 2>, 4>; // state word, pair of lanes
    State v{};
    if (std::is_constant_evaluated()) { // GCC cannot constant-evaluate this
                                        // bit_cast: same layout, by hand
      for (std::size_t w = 0; w < 4; ++w)
        for (std::size_t lane = 0; lane < 4; ++lane)
          v[w][lane / 2].v[lane % 2] = s_[w][lane];
    } else {
      v = std::bit_cast<State>(s_);
    }
    for (; count != 0; --count, out += 4) {
      for (std::size_t half = 0; half < 2; ++half) {
        Pair a = v[0][half], b = v[1][half], c = v[2][half], d = v[3][half];
        Pair r =
            Pair::rotated(Pair::sum(b, Pair::shifted(b, 2)), 7); // * 5, rotl 7
        r = Pair::sum(r, Pair::shifted(r, 3));                   // * 9
        out[2 * half] = r.v[0];
        out[2 * half + 1] = r.v[1];
        const Pair t = Pair::shifted(b, 17);
        c = Pair::xored(c, a);
        d = Pair::xored(d, b);
        b = Pair::xored(b, c);
        a = Pair::xored(a, d);
        c = Pair::xored(c, t);
        d = Pair::rotated(d, 45);
        v[0][half] = a;
        v[1][half] = b;
        v[2][half] = c;
        v[3][half] = d;
      }
    }
    if (std::is_constant_evaluated()) {
      for (std::size_t w = 0; w < 4; ++w)
        for (std::size_t lane = 0; lane < 4; ++lane)
          s_[w][lane] = v[w][lane / 2].v[lane % 2];
    } else {
      s_ = std::bit_cast<std::array<std::array<std::uint64_t, 4>, 4>>(v);
    }
  }

  std::array<std::array<std::uint64_t, 4>, 4> s_{}; // s_[word][lane]
  std::array<std::uint64_t, 4> buffer_{};
  std::size_t used_ = 4;
};
static_assert(std::uniform_random_bit_generator<Xoshiro256x4>);
static_assert(serializable_engine<Xoshiro256x4>);

/// Philox4x32-10 (Salmon et al., "Random123"), a counter-based engine: output
/// number n is a pure function of (seed, stream, n), so discard() and
/// set_position() are O(1), and every (seed, stream) pair is an independent
/// sequence of 2^64 values. block() is the standard function, the same as in
/// GPU libraries.
class Philox4x32 {
public:
  using result_type = std::uint64_t;
  static constexpr std::string_view name = "philox4x32"; ///< tag in Rng::save()
  using state_type = std::array<std::uint64_t, 3>; ///< {key, stream, position}
  using Words = std::array<std::uint32_t, 4>;
  static constexpr result_type min() noexcept { return 0; }
  static constexpr result_type max() noexcept {
    return std::numeric_limits<result_type>::max();
  }

  constexpr explicit Philox4x32(std::uint64_t seed = 0,
                                std::uint64_t stream = 0) noexcept
      : key_{SplitMix64{seed}()}, stream_{stream} {}

  /// Takes both the key and the stream number from the sequence.
  template <seed_sequence S> constexpr explicit Philox4x32(S &seq) {
    std::array<std::uint32_t, 4> words{};
    seq.generate(words.begin(), words.end());
    key_ = detail::join_u32(words[0], words[1]);
    stream_ = detail::join_u32(words[2], words[3]);
  }

  [[nodiscard]] static constexpr Words
  block(Words counter, std::array<std::uint32_t, 2> key) noexcept {
    for (int round = 0; round < 10; ++round) {
      const std::uint64_t first = std::uint64_t{0xD251'1F53u} * counter[0];
      const std::uint64_t second = std::uint64_t{0xCD9E'8D57u} * counter[2];
      counter = {static_cast<std::uint32_t>(second >> 32) ^ counter[1] ^ key[0],
                 static_cast<std::uint32_t>(second),
                 static_cast<std::uint32_t>(first >> 32) ^ counter[3] ^ key[1],
                 static_cast<std::uint32_t>(first)};
      key[0] += 0x9E37'79B9u;
      key[1] += 0xBB67'AE85u;
    }
    return counter;
  }

  constexpr result_type operator()() noexcept {
    const std::uint64_t index = position_++;
    if (!cached_ || (index & 1u) == 0) {
      const std::uint64_t n = index >> 1;
      words_ = block({static_cast<std::uint32_t>(n),
                      static_cast<std::uint32_t>(n >> 32),
                      static_cast<std::uint32_t>(stream_),
                      static_cast<std::uint32_t>(stream_ >> 32)},
                     {static_cast<std::uint32_t>(key_),
                      static_cast<std::uint32_t>(key_ >> 32)});
      cached_ = true;
    }
    const std::size_t at = (index & 1u) != 0 ? 2 : 0;
    return (std::uint64_t{words_[at + 1]} << 32) | words_[at];
  }

  [[nodiscard]] constexpr std::uint64_t position() const noexcept {
    return position_;
  }
  constexpr void set_position(std::uint64_t position) noexcept {
    position_ = position;
    cached_ = false;
  }
  constexpr void discard(std::uint64_t n) noexcept {
    set_position(position_ + n);
  }

  [[nodiscard]] constexpr state_type get_state() const noexcept {
    return {key_, stream_, position_};
  }
  [[nodiscard]] constexpr std::expected<void, Error>
  set_state(const state_type &state) noexcept {
    key_ = state[0];
    stream_ = state[1];
    set_position(state[2]);
    return {};
  }
  friend constexpr bool operator==(const Philox4x32 &a,
                                   const Philox4x32 &b) noexcept {
    return a.get_state() == b.get_state();
  }

private:
  std::uint64_t key_, stream_, position_ = 0;
  Words words_{};
  bool cached_ = false;
};
static_assert(std::uniform_random_bit_generator<Philox4x32>);
static_assert(serializable_engine<Philox4x32>);

/// The engine of SecureRng: every value is read from the operating system
/// (getrandom, arc4random_buf). It keeps no key and no buffer, so there is
/// nothing to leak, to repeat after a copy or move, or to share with a fork()ed
/// child. Slower than the other engines: use it for secrets only.
class SecureEngine {
public:
  using result_type = std::uint64_t;
  using secure_tag = void;
  static constexpr result_type min() noexcept { return 0; }
  static constexpr result_type max() noexcept {
    return std::numeric_limits<result_type>::max();
  }

  [[nodiscard]] static SecureEngine from_entropy() noexcept { return {}; }

  /// Throws if the system cannot provide random bytes.
  result_type operator()() {
    result_type value = 0;
    detail::os_random(&value, sizeof value);
    return value;
  }
};

static_assert(std::uniform_random_bit_generator<SecureEngine>);

/// Buffered userspace CSPRNG using 20-round ChaCha20 with fast-key-erasure
/// (forward secrecy), automatic fork() reseeding via global_fork_epoch, and
/// guaranteed key zeroization on destruction. Much faster than SecureEngine
/// for bulk secret generation while remaining safe across forks.
class ChaCha20Rng {
public:
  using result_type = std::uint64_t;
  using secure_tag = void;
  static constexpr result_type min() noexcept { return 0; }
  static constexpr result_type max() noexcept {
    return std::numeric_limits<result_type>::max();
  }

  ChaCha20Rng() { reseed(); }
  ChaCha20Rng(const ChaCha20Rng &) = delete;
  ChaCha20Rng &operator=(const ChaCha20Rng &) = delete;
  ChaCha20Rng(ChaCha20Rng &&) = delete;
  ChaCha20Rng &operator=(ChaCha20Rng &&) = delete;

  ~ChaCha20Rng() noexcept {
    detail::secure_zero(key_.data(), sizeof key_);
    detail::secure_zero(buffer_.data(), sizeof buffer_);
  }

  [[nodiscard]] static ChaCha20Rng from_entropy() { return ChaCha20Rng{}; }

  void reseed() {
    static_cast<void>(detail::ensure_atfork_registered());
    std::array<std::uint32_t, 8> fresh{};
    detail::os_random(fresh.data(), sizeof fresh);
    key_ = fresh;
    detail::secure_zero(fresh.data(), sizeof fresh);
    seen_fork_ = detail::global_fork_epoch.load(std::memory_order_relaxed);
#if defined(__unix__) || defined(__APPLE__)
    seen_pid_ = static_cast<std::int64_t>(::getpid());
#endif
    bytes_since_reseed_ = 0;
    position_ = buffer_.size();
    detail::secure_zero(buffer_.data(), sizeof buffer_);
  }

  result_type operator()() {
    if (seen_fork_ !=
            detail::global_fork_epoch.load(std::memory_order_relaxed) ||
        position_ + 2 > buffer_.size())
      refill();
    const std::size_t idx = position_;
    position_ += 2;
    const std::uint64_t lo = buffer_[idx];
    const std::uint64_t hi = buffer_[idx + 1];
    // Immediate erasure for forward secrecy: issued secrets never linger in RAM.
    detail::secure_zero(&buffer_[idx], 2 * sizeof(std::uint32_t));
    return lo | (hi << 32);
  }

  void fill_bytes(std::span<std::byte> out) {
    while (!out.empty()) {
      if (seen_fork_ !=
              detail::global_fork_epoch.load(std::memory_order_relaxed) ||
          position_ >= buffer_.size())
        refill();
      const std::size_t avail_words = buffer_.size() - position_;
      const std::size_t avail_bytes = avail_words * sizeof(std::uint32_t);
      const std::size_t take = std::min(out.size(), avail_bytes);
      auto *dst = out.data();
      std::size_t copied = 0;
      while (copied < take) {
        const std::size_t idx = position_++;
        const std::uint32_t w = buffer_[idx];
        detail::secure_zero(&buffer_[idx], sizeof(std::uint32_t));
        const auto raw = std::bit_cast<std::array<std::byte, 4>>(w);
        const std::size_t n = std::min(raw.size(), take - copied);
        std::copy_n(raw.begin(), n, dst + copied);
        copied += n;
      }
      out = out.subspan(take);
    }
  }

private:
  // Fast-key-erasure (D. J. Bernstein): generates 16 words (64 bytes). The
  // first 8 words immediately replace key_ (erasing old key for forward
  // secrecy); the remaining 8 words (32 bytes) serve as output. We run two
  // blocks per refill for 64 bytes of output.
  void refill() {
    bool need_reseed =
        seen_fork_ != detail::global_fork_epoch.load(std::memory_order_relaxed) ||
        bytes_since_reseed_ >= (1u << 20); // periodic reseed every 1 MiB
#if defined(__unix__) || defined(__APPLE__)
    if (!need_reseed && static_cast<std::int64_t>(::getpid()) != seen_pid_)
      need_reseed = true; // catches raw clone()/clone3() without fork()
#endif
    if (need_reseed)
      reseed();
    bytes_since_reseed_ += 64;
    std::array<std::uint32_t, 16> out{};
    generate_block(out, 0);
    std::copy_n(out.begin(), 8, key_.begin());
    std::copy_n(out.begin() + 8, 8, buffer_.begin());
    generate_block(out, 1);
    std::copy_n(out.begin(), 8, key_.begin());
    std::copy_n(out.begin() + 8, 8, buffer_.begin() + 8);
    detail::secure_zero(out.data(), sizeof out);
    position_ = 0;
  }

  void generate_block(std::array<std::uint32_t, 16> &out,
                      std::uint32_t counter) const noexcept {
    const std::array<std::uint32_t, 16> input{
        0x6170'7865u, 0x3320'646Eu, 0x7962'2D32u, 0x6B20'6574u,
        key_[0],      key_[1],      key_[2],      key_[3],
        key_[4],      key_[5],      key_[6],      key_[7],
        counter,      0u,           0u,           0u};
    auto x = input;
    const auto quarter = [&x](std::size_t a, std::size_t b, std::size_t c,
                              std::size_t d) {
      x[a] += x[b];
      x[d] = std::rotl(x[d] ^ x[a], 16);
      x[c] += x[d];
      x[b] = std::rotl(x[b] ^ x[c], 12);
      x[a] += x[b];
      x[d] = std::rotl(x[d] ^ x[a], 8);
      x[c] += x[d];
      x[b] = std::rotl(x[b] ^ x[c], 7);
    };
    for (int round = 0; round < 20; round += 2) {
      quarter(0, 4, 8, 12);
      quarter(1, 5, 9, 13);
      quarter(2, 6, 10, 14);
      quarter(3, 7, 11, 15);
      quarter(0, 5, 10, 15);
      quarter(1, 6, 11, 12);
      quarter(2, 7, 8, 13);
      quarter(3, 4, 9, 14);
    }
    for (std::size_t i = 0; i < 16; ++i)
      out[i] = x[i] + input[i];
  }

  std::array<std::uint32_t, 8> key_{};
  std::array<std::uint32_t, 16> buffer_{};
  std::uint64_t seen_fork_ = 0;
  std::size_t position_ = 16;
  std::size_t bytes_since_reseed_ = 0;
#if defined(__unix__) || defined(__APPLE__)
  std::int64_t seen_pid_ = 0;
#endif
};

static_assert(std::uniform_random_bit_generator<ChaCha20Rng>);

using DefaultEngine = Xoshiro256StarStar;

// -------------------------------------------------------------------- seeds --

/// Deterministic seed from a string (64-bit Wyhash-style block mixer,
/// endian-independent). Stronger avalanche and much faster than FNV-1a.
[[nodiscard]] constexpr std::uint64_t
seed_from(std::string_view text) noexcept {
  const auto read_le = [](const char *p, std::size_t n) constexpr noexcept {
    std::uint64_t v = 0;
    for (std::size_t i = 0; i < n; ++i)
      v |= static_cast<std::uint64_t>(static_cast<unsigned char>(p[i]))
           << (8 * i);
    return v;
  };
  const auto mum = [](std::uint64_t a, std::uint64_t b) constexpr noexcept {
    const auto p = detail::mul128(a, b);
    return p.lo ^ p.hi;
  };
  constexpr std::uint64_t s0 = 0xA076'1D64'78BD'642Full;
  constexpr std::uint64_t s1 = 0xE703'7ED1'A0B4'28DBull;
  constexpr std::uint64_t s2 = 0x8EBC'6AF0'9C88'C6E3ull;
  std::uint64_t seed = s0 ^ text.size();
  const char *p = text.data();
  std::size_t len = text.size();
  while (len >= 16) {
    seed = mum(read_le(p, 8) ^ s1, read_le(p + 8, 8) ^ seed);
    p += 16;
    len -= 16;
  }
  if (len >= 8) {
    seed = mum(read_le(p, 8) ^ s2, read_le(p + len - 8, 8) ^ seed);
  } else if (len > 0) {
    seed = mum(read_le(p, len) ^ s2, text.size() ^ seed);
  }
  return mum(seed ^ s1, static_cast<std::uint64_t>(text.size()) ^ s2);
}

/// Seed of an independent stream number `index` derived from `master`. It does
/// not depend on thread scheduling: rnd::Rng<> rng{rnd::stream_seed(42,
/// task_id)};
[[nodiscard]] constexpr std::uint64_t
stream_seed(std::uint64_t master, std::uint64_t index) noexcept {
  SplitMix64 mixer{master};
  return SplitMix64{mixer() ^ index}();
}

/// Non-deterministic seed: the system generator (std::random_device if that
/// fails), mixed with clocks, the thread, a stack address and a call counter.
/// NOT for secrets: with no entropy source it silently falls back to guessable
/// values.
[[nodiscard]] inline std::uint64_t entropy_seed() noexcept {
  static std::atomic<std::uint64_t> counter{0};
  std::uint64_t mix = 0;
  try {
    detail::os_random(&mix, sizeof mix); // the same source as SecureEngine
  } catch (...) {
    try {
      std::random_device device;
      const std::uint32_t high = device();
      mix = detail::join_u32(high, device());
    } catch (...) {
      // No entropy source at all: only the values below.
    }
  }
  const auto absorb = [&mix](auto value) {
    mix = stream_seed(mix, static_cast<std::uint64_t>(value));
  };
  absorb(std::chrono::steady_clock::now().time_since_epoch().count());
  absorb(std::chrono::system_clock::now().time_since_epoch().count());
  absorb(std::hash<std::thread::id>{}(std::this_thread::get_id()));
  absorb(reinterpret_cast<std::uintptr_t>(
      &mix)); // differs between processes (ASLR)
  absorb(counter.fetch_add(1, std::memory_order_relaxed));
  return mix;
}

} // namespace rnd

namespace rnd::detail {

// Largest integer not above v (usable in constant evaluation).
template <std::floating_point F>
constexpr std::int64_t floor_int(F v) noexcept {
  const auto i = static_cast<std::int64_t>(v);
  return static_cast<F>(i) > v ? i - 1 : i;
}

// False for NaN and for coordinates too large for noise.
template <std::floating_point F> constexpr bool noise_domain(F v) noexcept {
  // Below the precision of F (the fraction must keep some bits) and small
  // enough that the sum of three lattice coordinates is still exact.
  constexpr int bits = std::min({std::numeric_limits<F>::digits - 3,
                                 std::numeric_limits<F>::max_exponent - 4, 49});
  constexpr F limit = static_cast<F>(std::uint64_t{1} << bits);
  return v > -limit && v < limit;
}

// Dot product of one of 8 unit gradients with the offset.
template <std::floating_point F>
constexpr F grad2(std::size_t index, F dx, F dy) noexcept {
  constexpr F d = std::numbers::sqrt2_v<F> / 2;
  constexpr std::array<std::array<F, 2>, 8> gradients{
      {{1, 0}, {-1, 0}, {0, 1}, {0, -1}, {d, d}, {-d, d}, {d, -d}, {-d, -d}}};
  const auto &g = gradients[index];
  return mul(g[0], dx) + mul(g[1], dy);
}

// The 3D version uses the 12 cube-edge directions; index is 0..11.
template <std::floating_point F>
constexpr F grad3(std::size_t index, F dx, F dy, F dz) noexcept {
  const F a = (index & 1u) != 0 ? F{-1} : F{1};
  const F b = (index & 2u) != 0 ? F{-1} : F{1};
  switch (index >> 2) {
  case 0:
    return mul(a, dx) + mul(b, dy);
  case 1:
    return mul(a, dx) + mul(b, dz);
  default:
    return mul(a, dy) + mul(b, dz);
  }
}

// Gradient chosen by hashing the lattice point.
template <std::floating_point F>
constexpr F gradient_dot(u64 seed, std::int64_t cx, std::int64_t cy, F dx,
                         F dy) noexcept {
  const u64 h = rnd::stream_seed(rnd::stream_seed(seed, static_cast<u64>(cx)),
                                 static_cast<u64>(cy));
  return grad2(static_cast<std::size_t>(h >> 61), dx, dy);
}

template <std::floating_point F>
constexpr F gradient_dot(u64 seed, std::int64_t cx, std::int64_t cy,
                         std::int64_t cz, F dx, F dy, F dz) noexcept {
  const u64 h = rnd::stream_seed(
      rnd::stream_seed(rnd::stream_seed(seed, static_cast<u64>(cx)),
                       static_cast<u64>(cy)),
      static_cast<u64>(cz));
  return grad3(static_cast<std::size_t>(((h >> 32) * 12) >> 32), dx, dy, dz);
}

template <std::floating_point F> constexpr F fade(F t) noexcept {
  return mul(mul(mul(t, t), t), mul(t, mul(t, F{6}) - F{15}) + F{10});
}

template <std::floating_point F> constexpr F fade_deriv(F t) noexcept {
  const F t1 = t - F{1};
  const F sq = mul(t, t1);
  return mul(F{30}, mul(sq, sq));
}

template <std::floating_point F>
constexpr std::array<F, 2> grad2_vec(std::size_t index) noexcept {
  constexpr F d = std::numbers::sqrt2_v<F> / 2;
  constexpr std::array<std::array<F, 2>, 8> gradients{
      {{1, 0}, {-1, 0}, {0, 1}, {0, -1}, {d, d}, {-d, d}, {d, -d}, {-d, -d}}};
  return gradients[index];
}

template <std::floating_point F> constexpr F lerp_fast(F a, F b, F t) noexcept {
  return a + mul(b - a, t);
}

// The result of a noise function for coordinates outside its domain.
template <std::floating_point F, class... C>
constexpr F noise_invalid(C... v) noexcept {
  return ((v != v) || ...) ? std::numeric_limits<F>::quiet_NaN() : F{0};
}

// Perlin interpolation over one lattice cell; corner(i, j[, k]) is the gradient
// dot product at that corner. Shared by the hashing and the table variants.
template <std::floating_point F, class Corner>
constexpr F perlin_cell(F fx, F fy, Corner corner) noexcept {
  const F u = fade(fx);
  const F bottom = lerp_fast(corner(0, 0), corner(1, 0), u);
  const F top = lerp_fast(corner(0, 1), corner(1, 1), u);
  return std::clamp(
      mul(lerp_fast(bottom, top, fade(fy)), std::numbers::sqrt2_v<F>), F{-1},
      F{1});
}

template <std::floating_point F, class Corner>
constexpr F perlin_cell(F fx, F fy, F fz, Corner corner) noexcept {
  const F u = fade(fx), v = fade(fy);
  const F front = lerp_fast(lerp_fast(corner(0, 0, 0), corner(1, 0, 0), u),
                            lerp_fast(corner(0, 1, 0), corner(1, 1, 0), u), v);
  const F back = lerp_fast(lerp_fast(corner(0, 0, 1), corner(1, 0, 1), u),
                           lerp_fast(corner(0, 1, 1), corner(1, 1, 1), u), v);
  // The raw maximum is about 1.03635.
  return std::clamp(
      mul(lerp_fast(front, back, fade(fz)), static_cast<F>(0.964L)), F{-1},
      F{1});
}

} // namespace rnd::detail

export namespace rnd {

/// 2D Perlin gradient noise in [-1, 1]; a pure function of (x, y, seed).
/// It is 0 at integer points. A NaN coordinate gives NaN; |coordinate| beyond
/// the precision of F (2^49 for double, 2^21 for float) gives 0.
struct PerlinNoiseFn {
  template <std::floating_point F = double>
  [[nodiscard]] constexpr F operator()(F x, F y,
                                       std::uint64_t seed = 0) const noexcept {
    if (!detail::noise_domain(x) || !detail::noise_domain(y))
      return detail::noise_invalid<F>(x, y);
    const std::int64_t x0 = detail::floor_int(x), y0 = detail::floor_int(y);
    const F fx = x - static_cast<F>(x0), fy = y - static_cast<F>(y0);
    return detail::perlin_cell(fx, fy, [&](int i, int j) {
      return detail::gradient_dot(seed, x0 + i, y0 + j, fx - static_cast<F>(i),
                                  fy - static_cast<F>(j));
    });
  }
};
inline constexpr PerlinNoiseFn perlin_noise_2d{};

/// 2D simplex noise in [-1, 1]: a triangular lattice with fewer axis-aligned
/// artifacts than Perlin noise. A pure function of (x, y, seed).
struct SimplexNoiseFn {
  template <std::floating_point F = double>
  [[nodiscard]] constexpr F operator()(F x, F y,
                                       std::uint64_t seed = 0) const noexcept {
    if (!detail::noise_domain(x) || !detail::noise_domain(y))
      return (x != x || y != y) ? std::numeric_limits<F>::quiet_NaN() : F{0};
    constexpr F skew =
        static_cast<F>(0.366025403784438647L); // (sqrt(3) - 1) / 2
    constexpr F unskew =
        static_cast<F>(0.211324865405187118L); // (3 - sqrt(3)) / 6

    const F s = detail::mul(x + y, skew);
    const std::int64_t i = detail::floor_int(x + s),
                       j = detail::floor_int(y + s);
    const F t = detail::mul(static_cast<F>(i + j), unskew);
    const F x0 = x - (static_cast<F>(i) - t), y0 = y - (static_cast<F>(j) - t);

    // Which of the two triangles of the skewed cell contains the point.
    const std::int64_t i1 = x0 > y0 ? 1 : 0;
    const std::int64_t j1 = 1 - i1;

    const std::uint64_t key = stream_seed(seed, 0x51A);
    const auto corner = [key](std::int64_t cx, std::int64_t cy, F dx, F dy) {
      F falloff = F{1} / F{2} - detail::mul(dx, dx) - detail::mul(dy, dy);
      if (falloff <= F{0})
        return F{0};
      falloff = detail::mul(falloff, falloff);
      return detail::mul(detail::mul(falloff, falloff),
                         detail::gradient_dot(key, cx, cy, dx, dy));
    };
    const F sum = corner(i, j, x0, y0) +
                  corner(i + i1, j + j1, x0 - static_cast<F>(i1) + unskew,
                         y0 - static_cast<F>(j1) + unskew) +
                  corner(i + 1, j + 1, x0 - F{1} + F{2} * unskew,
                         y0 - F{1} + F{2} * unskew);
    return std::clamp(detail::mul(sum, F{99}), F{-1}, F{1});
  }
};
inline constexpr SimplexNoiseFn simplex_noise_2d{};

/// 3D Perlin noise in [-1, 1], e.g. an animated texture with z as time.
struct PerlinNoise3Fn {
  template <std::floating_point F = double>
  [[nodiscard]] constexpr F operator()(F x, F y, F z,
                                       std::uint64_t seed = 0) const noexcept {
    if (!detail::noise_domain(x) || !detail::noise_domain(y) ||
        !detail::noise_domain(z))
      return detail::noise_invalid<F>(x, y, z);
    const std::int64_t x0 = detail::floor_int(x), y0 = detail::floor_int(y),
                       z0 = detail::floor_int(z);
    const F fx = x - static_cast<F>(x0), fy = y - static_cast<F>(y0),
            fz = z - static_cast<F>(z0);
    return detail::perlin_cell(fx, fy, fz, [&](int i, int j, int k) {
      return detail::gradient_dot(
          seed, x0 + i, y0 + j, z0 + k, fx - static_cast<F>(i),
          fy - static_cast<F>(j), fz - static_cast<F>(k));
    });
  }
};
inline constexpr PerlinNoise3Fn perlin_noise_3d{};

/// 3D simplex noise in [-1, 1].
struct SimplexNoise3Fn {
  template <std::floating_point F = double>
  [[nodiscard]] constexpr F operator()(F x, F y, F z,
                                       std::uint64_t seed = 0) const noexcept {
    if (!detail::noise_domain(x) || !detail::noise_domain(y) ||
        !detail::noise_domain(z))
      return (x != x || y != y || z != z) ? std::numeric_limits<F>::quiet_NaN()
                                          : F{0};
    constexpr F skew = F{1} / F{3};
    constexpr F unskew = F{1} / F{6};

    const F s = detail::mul(x + y + z, skew);
    const std::int64_t i = detail::floor_int(x + s),
                       j = detail::floor_int(y + s),
                       k = detail::floor_int(z + s);
    const F t = detail::mul(static_cast<F>(i + j + k), unskew);
    const F x0 = x - (static_cast<F>(i) - t), y0 = y - (static_cast<F>(j) - t),
            z0 = z - (static_cast<F>(k) - t);

    // Corner at lattice offset (a, b, c); `step` is the number of the corner,
    // 0..3.
    const std::uint64_t key = stream_seed(seed, 0x51A);
    const auto corner = [&](std::int64_t a, std::int64_t b, std::int64_t c,
                            int step) {
      const F shift = detail::mul(static_cast<F>(step), unskew);
      const F dx = x0 - static_cast<F>(a) + shift;
      const F dy = y0 - static_cast<F>(b) + shift;
      const F dz = z0 - static_cast<F>(c) + shift;
      F falloff = F{1} / F{2} - detail::mul(dx, dx) - detail::mul(dy, dy) -
                  detail::mul(dz, dz);
      if (falloff <= F{0})
        return F{0};
      falloff = detail::mul(falloff, falloff);
      return detail::mul(
          detail::mul(falloff, falloff),
          detail::gradient_dot(key, i + a, j + b, k + c, dx, dy, dz));
    };

    // Ranks of the coordinates choose which of the six tetrahedra contains the
    // point.
    const int rx = static_cast<int>(x0 >= y0) + static_cast<int>(x0 >= z0);
    const int ry = static_cast<int>(y0 > x0) + static_cast<int>(y0 >= z0);
    const int rz = static_cast<int>(z0 > x0) + static_cast<int>(z0 > y0);

    const F sum = corner(0, 0, 0, 0) + corner(rx >= 2, ry >= 2, rz >= 2, 1) +
                  corner(rx >= 1, ry >= 1, rz >= 1, 2) + corner(1, 1, 1, 3);
    // The raw maximum is about 1 / 76.88.
    return std::clamp(detail::mul(sum, static_cast<F>(76.8L)), F{-1}, F{1});
  }
};
inline constexpr SimplexNoise3Fn simplex_noise_3d{};

/// Perlin noise with a permutation table: faster than perlin_noise_2d/3d for
/// large textures and chunks. Tiles with period 256 on every axis. Its values
/// differ from the hashing functions. NaN and huge coordinates behave as there.
class PerlinTable {
public:
  constexpr explicit PerlinTable(std::uint64_t seed = 0) noexcept {
    for (std::size_t i = 0; i < 256; ++i)
      perm_[i] = static_cast<std::uint8_t>(i);
    SplitMix64 mixer{seed};
    for (std::size_t i = 255; i > 0; --i)
      std::swap(perm_[i],
                perm_[static_cast<std::size_t>(detail::bounded(mixer, i + 1))]);
    for (std::size_t i = 0; i < 256; ++i)
      perm_[256 + i] = perm_[i];
  }

  template <std::floating_point F = double>
  [[nodiscard]] constexpr F noise_2d(F x, F y) const noexcept {
    if (!detail::noise_domain(x) || !detail::noise_domain(y))
      return detail::noise_invalid<F>(x, y);
    const std::int64_t x0 = detail::floor_int(x), y0 = detail::floor_int(y);
    const F fx = x - static_cast<F>(x0), fy = y - static_cast<F>(y0);
    const std::size_t xi = cell(x0), yi = cell(y0);
    return detail::perlin_cell(fx, fy, [&](std::size_t i, std::size_t j) {
      return detail::grad2(perm_[perm_[xi + i] + yi + j] & 7u,
                           fx - static_cast<F>(i), fy - static_cast<F>(j));
    });
  }

  template <std::floating_point F = double>
  [[nodiscard]] constexpr F noise_3d(F x, F y, F z) const noexcept {
    if (!detail::noise_domain(x) || !detail::noise_domain(y) ||
        !detail::noise_domain(z))
      return detail::noise_invalid<F>(x, y, z);
    const std::int64_t x0 = detail::floor_int(x), y0 = detail::floor_int(y),
                       z0 = detail::floor_int(z);
    const F fx = x - static_cast<F>(x0), fy = y - static_cast<F>(y0),
            fz = z - static_cast<F>(z0);
    const std::size_t xi = cell(x0), yi = cell(y0), zi = cell(z0);
    return detail::perlin_cell(
        fx, fy, fz, [&](std::size_t i, std::size_t j, std::size_t k) {
          const std::size_t h = perm_[perm_[perm_[xi + i] + yi + j] + zi + k];
          // 256 = 21 * 12 + 4: the four extra slots are (+-1, +-1, 0), which
          // sum to zero.
          return detail::grad3(h % 12, fx - static_cast<F>(i),
                               fy - static_cast<F>(j), fz - static_cast<F>(k));
        });
  }

  template <std::floating_point F = double>
  [[nodiscard]] constexpr F operator()(F x, F y,
                                       std::uint64_t = 0) const noexcept {
    return noise_2d(x, y);
  }
  template <std::floating_point F = double>
  [[nodiscard]] constexpr F operator()(F x, F y, F z,
                                       std::uint64_t = 0) const noexcept {
    return noise_3d(x, y, z);
  }

private:
  static constexpr std::size_t cell(std::int64_t v) noexcept {
    return static_cast<std::size_t>(static_cast<std::uint64_t>(v) & 255u);
  }
  std::array<std::uint8_t, 512> perm_{};
};

/// Fractal 3D noise over any base noise(x, y, z, seed).
/// The functor is not copied, so a stateful one keeps its changes.
template <std::floating_point F, class Noise>
  requires std::is_invocable_r_v<F, Noise &, F, F, F, std::uint64_t>
[[nodiscard]] constexpr F
fractal_noise_3d(F x, F y, F z, Noise &&noise, std::uint64_t seed = 0,
                 unsigned octaves = 4,
                 std::type_identity_t<F> persistence = F{1} / F{2},
                 std::type_identity_t<F> lacunarity = F{2}) {
  if (octaves != 0 &&
      !(detail::is_finite(persistence) && detail::is_finite(lacunarity)))
    return std::numeric_limits<F>::quiet_NaN();
  F sum = 0, amplitude = 1, norm = 0;
  for (unsigned i = 0; i < octaves; ++i) {
    if (amplitude == F{0})
      break; // the rest weighs nothing
    if (!detail::is_finite(norm + (amplitude < F{0} ? -amplitude : amplitude)))
      break; // overflow
    sum += detail::mul(amplitude,
                       std::invoke_r<F>(noise, x, y, z, stream_seed(seed, i)));
    norm += amplitude < F{0} ? -amplitude : amplitude;
    amplitude = detail::mul(amplitude, persistence);
    // An infinite coordinate stays as it is: infinity * 0 would turn it into
    // NaN.
    if (detail::is_finite(x))
      x = detail::mul(x, lacunarity);
    if (detail::is_finite(y))
      y = detail::mul(y, lacunarity);
    if (detail::is_finite(z))
      z = detail::mul(z, lacunarity);
  }
  return norm > F{0} ? sum / norm : F{0};
}

/// Fractal noise: several octaves of any base noise(x, y, seed), e.g.
/// rnd::fractal_noise_2d(x, y, rnd::simplex_noise_2d, seed, 5);
/// The result stays in [-1, 1] if the base noise does.
/// The functor is not copied, so a stateful one keeps its changes.
template <std::floating_point F, class Noise>
  requires std::is_invocable_r_v<F, Noise &, F, F, std::uint64_t>
[[nodiscard]] constexpr F
fractal_noise_2d(F x, F y, Noise &&noise, std::uint64_t seed = 0,
                 unsigned octaves = 4,
                 std::type_identity_t<F> persistence = F{1} / F{2},
                 std::type_identity_t<F> lacunarity = F{2}) {
  if (octaves != 0 &&
      !(detail::is_finite(persistence) && detail::is_finite(lacunarity)))
    return std::numeric_limits<F>::quiet_NaN();
  F sum = 0, amplitude = 1, norm = 0;
  for (unsigned i = 0; i < octaves; ++i) {
    if (amplitude == F{0})
      break; // the rest weighs nothing
    if (!detail::is_finite(norm + (amplitude < F{0} ? -amplitude : amplitude)))
      break; // overflow
    sum += detail::mul(amplitude,
                       std::invoke_r<F>(noise, x, y, stream_seed(seed, i)));
    norm += amplitude < F{0} ? -amplitude : amplitude;
    amplitude = detail::mul(amplitude, persistence);
    if (detail::is_finite(x))
      x = detail::mul(x, lacunarity);
    if (detail::is_finite(y))
      y = detail::mul(y, lacunarity);
  }
  return norm > F{0} ? sum / norm : F{0};
}

/// Domain warping: samples the noise at coordinates shifted by fractal noise,
/// which bends straight features into swirls. strength 0 gives plain noise(x,
/// y, seed).
template <std::floating_point F, class Noise = PerlinNoiseFn>
  requires std::is_invocable_r_v<F, Noise &, F, F, std::uint64_t>
[[nodiscard]] constexpr F
warped_noise_2d(F x, F y, std::type_identity_t<F> strength = F{1},
                std::uint64_t seed = 0, Noise &&noise = {}) {
  if (!detail::is_finite(strength))
    return std::numeric_limits<F>::quiet_NaN();
  if (strength == F{0})
    return std::invoke_r<F>(noise, x, y,
                            seed); // as documented, and 9 times cheaper
  const F dx = fractal_noise_2d(x, y, noise, stream_seed(seed, 101));
  const F dy =
      fractal_noise_2d(x + static_cast<F>(5.2L), y + static_cast<F>(1.3L),
                       noise, stream_seed(seed, 202));
  return std::invoke_r<F>(noise, x + detail::mul(strength, dx),
                          y + detail::mul(strength, dy), seed);
}

/// Fractal Perlin noise.
template <std::floating_point F = double>
[[nodiscard]] constexpr F
fractal_noise_2d(F x, F y, std::uint64_t seed = 0, unsigned octaves = 4,
                 std::type_identity_t<F> persistence = F{1} / F{2},
                 std::type_identity_t<F> lacunarity = F{2}) {
  return fractal_noise_2d(x, y, perlin_noise_2d, seed, octaves, persistence,
                          lacunarity);
}

/// Fractal 3D Perlin noise.
template <std::floating_point F = double>
[[nodiscard]] constexpr F
fractal_noise_3d(F x, F y, F z, std::uint64_t seed = 0, unsigned octaves = 4,
                 std::type_identity_t<F> persistence = F{1} / F{2},
                 std::type_identity_t<F> lacunarity = F{2}) {
  return fractal_noise_3d(x, y, z, perlin_noise_3d, seed, octaves, persistence,
                          lacunarity);
}

} // namespace rnd

namespace rnd::detail {

constexpr int hex_value(char c) noexcept {
  if (c >= '0' && c <= '9')
    return c - '0';
  if (c >= 'a' && c <= 'f')
    return c - 'a' + 10;
  if (c >= 'A' && c <= 'F')
    return c - 'A' + 10;
  return -1;
}

// Offset of the first hex digit of UUID byte `i` in
// "xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx". Dashes follow bytes 3, 5, 7 and 9, so
// they shift later bytes by one character each.
constexpr std::size_t uuid_hex_offset(std::size_t i) noexcept {
  return 2 * i + (i >= 4 ? 1u : 0u) + (i >= 6 ? 1u : 0u) + (i >= 8 ? 1u : 0u) +
         (i >= 10 ? 1u : 0u);
}

} // namespace rnd::detail

export namespace rnd {

// --------------------------------------------------------------------- UUID --

struct Uuid {
  std::array<std::uint8_t, 16> bytes{};

  [[nodiscard]] static constexpr Uuid nil() noexcept { return {}; }
  [[nodiscard]] static constexpr Uuid max() noexcept {
    Uuid u;
    u.bytes.fill(0xFFu);
    return u;
  }
  [[nodiscard]] constexpr bool is_nil() const noexcept {
    return *this == nil();
  }
  [[nodiscard]] constexpr bool is_max() const noexcept {
    return *this == max();
  }
  [[nodiscard]] constexpr bool is_rfc_variant() const noexcept {
    return (bytes[8] & 0xC0u) == 0x80u;
  }
  [[nodiscard]] constexpr unsigned version() const noexcept {
    return bytes[6] >> 4;
  }

  /// Writes "xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx" without allocating.
  constexpr void write(std::span<char, 36> out,
                       bool uppercase = false) const noexcept {
    const std::string_view digits =
        uppercase ? "0123456789ABCDEF" : "0123456789abcdef";
    for (std::size_t i = 0; i < bytes.size(); ++i) {
      const std::size_t at = detail::uuid_hex_offset(i);
      out[at] = digits[bytes[i] >> 4];
      out[at + 1] = digits[bytes[i] & 0x0Fu];
    }
    out[8] = out[13] = out[18] = out[23] = '-';
  }

  [[nodiscard]] constexpr std::string to_string() const {
    std::array<char, 36> text{};
    write(text);
    return std::string(text.data(), text.size());
  }

  [[nodiscard]] static constexpr std::expected<Uuid, Error>
  parse(std::string_view text) noexcept {
    if (text.size() != 36)
      return std::unexpected{Error::parse_error};
    Uuid u;
    std::size_t pos = 0;
    for (std::size_t i = 0; i < 16; ++i) {
      if (pos == 8 || pos == 13 || pos == 18 || pos == 23) {
        if (text[pos] != '-')
          return std::unexpected{Error::parse_error};
        ++pos;
      }
      const int hi = detail::hex_value(text[pos]);
      const int lo = detail::hex_value(text[pos + 1]);
      if (hi < 0 || lo < 0)
        return std::unexpected{Error::parse_error};
      u.bytes[i] = static_cast<std::uint8_t>((hi << 4) | lo);
      pos += 2;
    }
    return u;
  }

  /// Parses canonical 36-char hyphenated, braced "{...}", URN "urn:uuid:...",
  /// or compact 32-hex UUID strings (case-insensitive).
  [[nodiscard]] static constexpr std::expected<Uuid, Error>
  parse_any(std::string_view text) noexcept {
    if (text.size() == 45) {
      // Case-insensitive "urn:uuid:" prefix
      constexpr std::string_view urn = "urn:uuid:";
      for (std::size_t i = 0; i < urn.size(); ++i) {
        const char c = text[i];
        const char lower = (c >= 'A' && c <= 'Z')
                               ? static_cast<char>(c - 'A' + 'a')
                               : c;
        if (lower != urn[i])
          return std::unexpected{Error::parse_error};
      }
      return parse(text.substr(9, 36));
    }
    if (text.size() == 36)
      return parse(text);
    if (text.size() == 38 && text.front() == '{' && text.back() == '}')
      return parse(text.substr(1, 36));
    if (text.size() == 32) {
      Uuid u;
      for (std::size_t i = 0; i < 16; ++i) {
        const int hi = detail::hex_value(text[2 * i]);
        const int lo = detail::hex_value(text[2 * i + 1]);
        if (hi < 0 || lo < 0)
          return std::unexpected{Error::parse_error};
        u.bytes[i] = static_cast<std::uint8_t>((hi << 4) | lo);
      }
      return u;
    }
    return std::unexpected{Error::parse_error};
  }

  /// RFC 9562 standard namespace UUIDs for Uuid::v5().
  static constexpr Uuid ns_dns() noexcept {
    return Uuid{{0x6b, 0xa7, 0xb8, 0x10, 0x9d, 0xad, 0x11, 0xd1, 0x80, 0xb4,
                 0x00, 0xc0, 0x4f, 0xd4, 0x30, 0xc8}};
  }
  static constexpr Uuid ns_url() noexcept {
    return Uuid{{0x6b, 0xa7, 0xb8, 0x11, 0x9d, 0xad, 0x11, 0xd1, 0x80, 0xb4,
                 0x00, 0xc0, 0x4f, 0xd4, 0x30, 0xc8}};
  }
  static constexpr Uuid ns_oid() noexcept {
    return Uuid{{0x6b, 0xa7, 0xb8, 0x12, 0x9d, 0xad, 0x11, 0xd1, 0x80, 0xb4,
                 0x00, 0xc0, 0x4f, 0xd4, 0x30, 0xc8}};
  }
  static constexpr Uuid ns_x500() noexcept {
    return Uuid{{0x6b, 0xa7, 0xb8, 0x14, 0x9d, 0xad, 0x11, 0xd1, 0x80, 0xb4,
                 0x00, 0xc0, 0x4f, 0xd4, 0x30, 0xc8}};
  }

  /// Constructs a UUID from 16 raw bytes.
  [[nodiscard]] static constexpr Uuid
  from_bytes(std::span<const std::byte, 16> raw) noexcept {
    Uuid u;
    for (std::size_t i = 0; i < 16; ++i)
      u.bytes[i] = static_cast<std::uint8_t>(raw[i]);
    return u;
  }

  /// View of the 16 raw bytes in network byte order.
  [[nodiscard]] std::span<const std::byte, 16> as_bytes() const noexcept {
    return std::span<const std::byte, 16>{
        reinterpret_cast<const std::byte *>(bytes.data()), 16};
  }

  /// RFC 9562 version 8 (custom) UUID from 16 bytes, setting version 8 and RFC
  /// variant bits.
  [[nodiscard]] static constexpr Uuid
  v8(std::span<const std::byte, 16> raw) noexcept {
    Uuid u = from_bytes(raw);
    u.bytes[6] = static_cast<std::uint8_t>((u.bytes[6] & 0x0Fu) | 0x80u);
    u.bytes[8] = static_cast<std::uint8_t>((u.bytes[8] & 0x3Fu) | 0x80u);
    return u;
  }

  /// Deterministic RFC 9562 version 5 (SHA-1 name-based) UUID.
  [[nodiscard]] static constexpr Uuid v5(const Uuid &ns,
                                         std::string_view name) noexcept {
    std::array<std::uint32_t, 5> h{0x67452301u, 0xEFCDAB89u, 0x98BADCFEu,
                                   0x10325476u, 0xC3D2E1F0u};
    const std::uint64_t total_len = 16u + static_cast<std::uint64_t>(name.size());
    const std::uint64_t total_bits = total_len * 8u;
    const auto byte_at = [&](std::uint64_t idx) constexpr noexcept -> std::uint8_t {
      if (idx < 16u)
        return ns.bytes[static_cast<std::size_t>(idx)];
      if (idx < total_len)
        return static_cast<std::uint8_t>(name[static_cast<std::size_t>(idx - 16u)]);
      if (idx == total_len)
        return 0x80u;
      return 0u;
    };
    const std::uint64_t padded_len = ((total_len + 9u + 63u) / 64u) * 64u;
    for (std::uint64_t off = 0; off < padded_len; off += 64u) {
      std::array<std::uint32_t, 80> w{};
      for (std::size_t i = 0; i < 16; ++i) {
        const std::uint64_t bi = off + static_cast<std::uint64_t>(i * 4);
        const auto get = [&](std::uint64_t pos) constexpr noexcept -> std::uint32_t {
          if (pos >= padded_len - 8u) {
            const auto shift =
                static_cast<unsigned>((padded_len - 1u - pos) * 8u);
            return static_cast<std::uint32_t>((total_bits >> shift) & 0xFFu);
          }
          return byte_at(pos);
        };
        w[i] = (get(bi) << 24) | (get(bi + 1) << 16) | (get(bi + 2) << 8) |
               get(bi + 3);
      }
      for (std::size_t i = 16; i < 80; ++i)
        w[i] = std::rotl(w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16], 1);
      std::uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4];
      for (std::size_t i = 0; i < 80; ++i) {
        std::uint32_t f = 0, k = 0;
        if (i < 20) {
          f = (b & c) | ((~b) & d);
          k = 0x5A827999u;
        } else if (i < 40) {
          f = b ^ c ^ d;
          k = 0x6ED9EBA1u;
        } else if (i < 60) {
          f = (b & c) | (b & d) | (c & d);
          k = 0x8F1BBCDCu;
        } else {
          f = b ^ c ^ d;
          k = 0xCA62C1D6u;
        }
        const std::uint32_t temp = std::rotl(a, 5) + f + e + k + w[i];
        e = d;
        d = c;
        c = std::rotl(b, 30);
        b = a;
        a = temp;
      }
      h[0] += a;
      h[1] += b;
      h[2] += c;
      h[3] += d;
      h[4] += e;
    }
    Uuid u;
    for (std::size_t i = 0; i < 4; ++i) {
      const std::uint32_t word = h[i];
      u.bytes[i * 4 + 0] = static_cast<std::uint8_t>(word >> 24);
      u.bytes[i * 4 + 1] = static_cast<std::uint8_t>(word >> 16);
      u.bytes[i * 4 + 2] = static_cast<std::uint8_t>(word >> 8);
      u.bytes[i * 4 + 3] = static_cast<std::uint8_t>(word);
    }
    u.bytes[6] = static_cast<std::uint8_t>((u.bytes[6] & 0x0Fu) | 0x50u);
    u.bytes[8] = static_cast<std::uint8_t>((u.bytes[8] & 0x3Fu) | 0x80u);
    return u;
  }

  /// Creation time stored in a version 7 UUID; nullopt for other versions.
  [[nodiscard]] constexpr std::optional<
      std::chrono::sys_time<std::chrono::milliseconds>>
  timestamp() const noexcept {
    if (version() != 7 || (bytes[8] & 0xC0u) != 0x80u)
      return std::nullopt; // version 7, RFC variant
    std::int64_t ms = 0;
    for (std::size_t i = 0; i < 6; ++i)
      ms = (ms << 8) | bytes[i];
    return std::chrono::sys_time<std::chrono::milliseconds>{
        std::chrono::milliseconds{ms}};
  }

  auto operator<=>(const Uuid &) const = default;
};

/// Compile-time UUID literal; a typo is a compilation error.
///     using namespace rnd::literals;
///     constexpr auto id = "123e4567-e89b-12d3-a456-426614174000"_uuid;
inline namespace literals {
[[nodiscard]] consteval Uuid operator""_uuid(const char *text,
                                             std::size_t length) {
  const auto result = Uuid::parse(std::string_view{text, length});
  if (!result)
    throw "invalid UUID literal";
  return *result;
}
} // namespace literals

/// Builds version 7 UUIDs: 48-bit unix time in ms, a 42-bit monotonic counter
/// and 32 random bits. Values from one object are strictly increasing, even
/// within one millisecond or if the clock steps backwards (RFC 9562, method 1).
/// For that reason a time older than the previous one is NOT stored in the
/// result. To backdate historical records use rng.uuid_v7(time), which keeps no
/// state. The time is a parameter, so equal generator states and times give
/// equal results. Not thread-safe: use one object per thread.
class UuidV7Generator {
public:
  /// Any precision and any year: the time is never converted to nanoseconds.
  template <std::uniform_random_bit_generator G,
            class Duration = std::chrono::system_clock::duration>
  [[nodiscard]] Uuid operator()(G &g, std::chrono::sys_time<Duration> time =
                                          std::chrono::system_clock::now()) {
    // The top counter bit is kept clear on re-seeding, leaving 2^41 increments
    // of headroom.
    constexpr std::uint64_t counter_seed_mask = (counter_limit >> 1) - 1;

    const std::uint64_t now_ms = milliseconds_of(time);

    // The new state is built on the side and stored once every draw has
    // succeeded: a generator that throws (SecureEngine) leaves this one
    // unchanged.
    std::uint64_t next_ms = ms_, next_counter = counter_;
    if (!started_ || now_ms > next_ms) {
      next_ms = now_ms;
      next_counter = detail::draw_u64(g) & counter_seed_mask;
    } else if (++next_counter >= counter_limit) {
      // Counter exhausted inside one millisecond: borrow the next one.
      if (next_ms == max_ms)
        throw std::overflow_error{"rnd: UuidV7Generator timestamp overflow"};
      ++next_ms;
      next_counter = detail::draw_u64(g) & counter_seed_mask;
    }
    const std::uint64_t tail = detail::draw_u64(g);
    started_ = true;
    ms_ = next_ms;
    counter_ = next_counter;
    return layout(ms_, counter_, tail);
  }

  /// Call in the child of fork() on a copied generator: its next UUID starts a
  /// new millisecond with a fresh counter instead of repeating the parent's
  /// sequence.
  void after_fork() noexcept {
    if (started_)
      counter_ = counter_limit - 1; // the next increment borrows a millisecond
  }

  /// Last millisecond timestamp issued by this generator; nullopt before the
  /// first draw.
  [[nodiscard]] std::optional<std::chrono::sys_time<std::chrono::milliseconds>>
  last_timestamp() const noexcept {
    if (!started_)
      return std::nullopt;
    return std::chrono::sys_time<std::chrono::milliseconds>{
        std::chrono::milliseconds{static_cast<std::int64_t>(ms_)}};
  }

  /// One UUID with no state: all 42 counter bits are random, as nothing follows
  /// it.
  template <std::uniform_random_bit_generator G, class Duration>
  [[nodiscard]] static Uuid once(G &g, std::chrono::sys_time<Duration> time) {
    const std::uint64_t counter =
        detail::draw_u64(g) & ((std::uint64_t{1} << 42) - 1);
    const std::uint64_t tail = detail::draw_u64(g);
    return layout(milliseconds_of(time), counter, tail);
  }

private:
  static constexpr std::uint64_t counter_limit = std::uint64_t{1} << 42;
  static constexpr std::uint64_t max_ms = 0xFFFF'FFFF'FFFFull; // 48 bits

  // Times before 1970 or past the 48 bits are clamped.
  template <class Duration>
  [[nodiscard]] static std::uint64_t
  milliseconds_of(std::chrono::sys_time<Duration> time) noexcept {
    return detail::clamped_milliseconds(time);
  }

  [[nodiscard]] static Uuid layout(std::uint64_t ms, std::uint64_t c,
                                   std::uint64_t tail) {
    Uuid u;
    for (std::size_t i = 0; i < 6; ++i)
      u.bytes[i] = static_cast<std::uint8_t>(ms >> (8 * (5 - i)));
    u.bytes[6] = static_cast<std::uint8_t>(
        0x70 | ((c >> 38) & 0x0F)); // version + counter[41:38]
    u.bytes[7] = static_cast<std::uint8_t>((c >> 30) & 0xFF); // counter[37:30]
    u.bytes[8] = static_cast<std::uint8_t>(
        0x80 | ((c >> 24) & 0x3F)); // variant + counter[29:24]
    u.bytes[9] = static_cast<std::uint8_t>((c >> 16) & 0xFF); // counter[23:16]
    u.bytes[10] = static_cast<std::uint8_t>((c >> 8) & 0xFF); // counter[15:8]
    u.bytes[11] = static_cast<std::uint8_t>(c & 0xFF);        // counter[7:0]
    for (std::size_t i = 0; i < 4; ++i)
      u.bytes[12 + i] =
          static_cast<std::uint8_t>(tail >> (8 * i)); // 32 random bits
    return u;
  }

  std::uint64_t ms_ = 0;
  std::uint64_t counter_ = 0;
  bool started_ = false;
};

} // namespace rnd

/// std::format("{}", uuid). Supports optional [fill][<|>|^][width][X][B],
/// including dynamic width ({:{}}). Flags: X (uppercase), B (braces).
/// String specifiers like precision or '?' are rejected.
template <> struct std::formatter<rnd::Uuid> {
  bool uppercase = false;
  bool braces = false;
  bool dynamic_width = false;
  char fill_char = ' ';
  char align = 0;
  std::size_t width = 0;
  std::size_t width_arg = 0;

  constexpr auto parse(std::format_parse_context &ctx) {
    uppercase = braces = dynamic_width = false;
    fill_char = ' ';
    align = 0;
    width = width_arg = 0;
    auto it = ctx.begin();
    int depth = 0;
    auto end = it;
    while (end != ctx.end()) {
      if (*end == '{')
        ++depth;
      else if (*end == '}') {
        if (depth == 0)
          break;
        --depth;
      }
      ++end;
    }
    if (depth != 0)
      throw std::format_error{"unterminated UUID format specification"};
    auto flags = end;
    while (flags != it && (flags[-1] == 'X' || flags[-1] == 'B')) {
      bool &flag = *--flags == 'X' ? uppercase : braces;
      if (flag)
        throw std::format_error{"duplicate UUID format flag"};
      flag = true;
    }
    if (it != flags) {
      if ((flags - it) >= 2 &&
          (it[1] == '<' || it[1] == '>' || it[1] == '^')) {
        if (*it == '{')
          throw std::format_error{"invalid fill character for Uuid"};
        fill_char = *it++;
        align = *it++;
      } else if (*it == '<' || *it == '>' || *it == '^') {
        align = *it++;
      }
    }
    if (it != flags) {
      if (*it == '{') {
        ++it;
        if (it != flags && *it >= '0' && *it <= '9') {
          if (*it == '0' && (it + 1) != flags && it[1] >= '0' && it[1] <= '9')
            throw std::format_error{"leading zero in UUID width arg-id"};
          std::size_t id = 0;
          while (it != flags && *it >= '0' && *it <= '9') {
            const auto d = static_cast<std::size_t>(*it++ - '0');
            if (id > (std::numeric_limits<std::size_t>::max() - d) / 10)
              throw std::format_error{"UUID width arg-id overflow"};
            id = id * 10 + d;
          }
          ctx.check_arg_id(id);
          width_arg = id;
        } else {
          width_arg = ctx.next_arg_id();
        }
        if (it == flags || *it != '}')
          throw std::format_error{"unterminated dynamic width for Uuid"};
        ++it;
        dynamic_width = true;
      } else {
        if (*it < '1' || *it > '9')
          throw std::format_error{"invalid UUID format specification"};
        std::size_t w = 0;
        while (it != flags && *it >= '0' && *it <= '9') {
          const auto digit = static_cast<std::size_t>(*it++ - '0');
          if (w > (std::numeric_limits<std::size_t>::max() - digit) / 10)
            throw std::format_error{"UUID format width overflow"};
          w = w * 10 + digit;
        }
        width = w;
      }
    }
    if (it != flags)
      throw std::format_error{"invalid UUID format specification"};
    return end;
  }

  template <class Context> auto format(const rnd::Uuid &u, Context &ctx) const {
    std::array<char, 38> text{};
    text.front() = '{';
    text.back() = '}';
    u.write(std::span{text}.subspan<1, 36>(), uppercase);
    const std::string_view full{text.data(), text.size()};
    const std::string_view core = braces ? full : full.substr(1, 36);
    std::size_t w = width;
    if (dynamic_width) {
      const auto arg = ctx.arg(width_arg);
      std::visit_format_arg(
          [&](auto &&val) {
            using T = std::decay_t<decltype(val)>;
            if constexpr (std::same_as<T, int> ||
                          std::same_as<T, unsigned int> ||
                          std::same_as<T, long long> ||
                          std::same_as<T, unsigned long long>) {
              if constexpr (std::signed_integral<T>)
                if (val < 0)
                  throw std::format_error{"negative dynamic width for Uuid"};
              w = static_cast<std::size_t>(val);
            } else {
              throw std::format_error{"non-integral dynamic width for Uuid"};
            }
          },
          arg);
    }
    auto out = ctx.out();
    const std::size_t pad = w > core.size() ? w - core.size() : 0;
    const std::size_t left =
        align == '>' ? pad : (align == '^' ? pad / 2 : 0);
    const std::size_t right = pad - left;
    for (std::size_t i = 0; i < left; ++i)
      *out++ = fill_char;
    for (const char c : core)
      *out++ = c;
    for (std::size_t i = 0; i < right; ++i)
      *out++ = fill_char;
    return out;
  }
};

/// std::unordered_map<rnd::Uuid, T>
template <> struct std::hash<rnd::Uuid> {
  std::size_t operator()(const rnd::Uuid &u) const noexcept {
    const auto w = std::bit_cast<std::array<std::uint64_t, 2>>(u.bytes);
    const std::uint64_t h =
        rnd::stream_seed(w[0], w[1]); // every bit reaches every bit
    if constexpr (sizeof(std::size_t) < sizeof(std::uint64_t))
      return static_cast<std::size_t>(h ^ (h >> 32));
    else
      return static_cast<std::size_t>(h);
  }
};

export namespace rnd {

// --------------------------------------------------------------------- ULID --

/// 128-bit Universally Unique Lexicographically Sortable Identifier (ULID):
/// 48-bit big-endian Unix ms timestamp followed by 80 bits of randomness.
struct Ulid {
  std::array<std::uint8_t, 16> bytes{};

  [[nodiscard]] static constexpr Ulid nil() noexcept { return {}; }
  [[nodiscard]] static constexpr Ulid max() noexcept {
    Ulid u;
    u.bytes.fill(0xFFu);
    return u;
  }
  [[nodiscard]] constexpr bool is_nil() const noexcept {
    return *this == nil();
  }
  [[nodiscard]] constexpr bool is_max() const noexcept {
    return *this == max();
  }

  [[nodiscard]] constexpr std::chrono::sys_time<std::chrono::milliseconds>
  timestamp() const noexcept {
    std::int64_t ms = 0;
    for (std::size_t i = 0; i < 6; ++i)
      ms = (ms << 8) | bytes[i];
    return std::chrono::sys_time<std::chrono::milliseconds>{
        std::chrono::milliseconds{ms}};
  }

  /// Writes 26 Crockford base32 characters without allocating.
  constexpr void write(std::span<char, 26> out) const noexcept {
    constexpr std::string_view digits = charset::crockford_base32;
    const auto put = [&](std::size_t first, std::size_t count,
                         std::uint64_t value) {
      for (std::size_t i = count; i-- > 0; value >>= 5)
        out[first + i] = digits[static_cast<std::size_t>(value & 31u)];
    };
    std::uint64_t ts = 0;
    for (std::size_t i = 0; i < 6; ++i)
      ts = (ts << 8) | bytes[i];
    std::uint64_t rhi = 0, rlo = 0;
    for (std::size_t i = 6; i < 11; ++i)
      rhi = (rhi << 8) | bytes[i];
    for (std::size_t i = 11; i < 16; ++i)
      rlo = (rlo << 8) | bytes[i];
    put(0, 10, ts);
    put(10, 8, rhi);
    put(18, 8, rlo);
  }

  [[nodiscard]] constexpr std::string to_string() const {
    std::array<char, 26> text{};
    write(text);
    return std::string(text.data(), text.size());
  }

  [[nodiscard]] static constexpr std::expected<Ulid, Error>
  parse(std::string_view text) noexcept {
    if (text.size() != 26)
      return std::unexpected{Error::parse_error};
    const auto decode = [](char c) constexpr noexcept -> int {
      if (c >= '0' && c <= '9')
        return c - '0';
      if (c >= 'a' && c <= 'z')
        c = static_cast<char>(c - 'a' + 'A');
      // Crockford Base32 decoding aliases.
      if (c == 'O')
        return 0;
      if (c == 'I' || c == 'L')
        return 1;
      constexpr std::string_view alphabet = charset::crockford_base32;
      for (std::size_t i = 10; i < alphabet.size(); ++i)
        if (alphabet[i] == c)
          return static_cast<int>(i);
      return -1;
    };
    std::array<std::uint8_t, 26> vals{};
    for (std::size_t i = 0; i < 26; ++i) {
      const int v = decode(text[i]);
      if (v < 0)
        return std::unexpected{Error::parse_error};
      vals[i] = static_cast<std::uint8_t>(v);
    }
    if (vals[0] > 7) // top 2 bits of 130-bit encoding must be 0
      return std::unexpected{Error::out_of_range};
    Ulid u;
    std::uint64_t ts = 0;
    for (std::size_t i = 0; i < 10; ++i)
      ts = (ts << 5) | vals[i];
    std::uint64_t rhi = 0, rlo = 0;
    for (std::size_t i = 10; i < 18; ++i)
      rhi = (rhi << 5) | vals[i];
    for (std::size_t i = 18; i < 26; ++i)
      rlo = (rlo << 5) | vals[i];
    for (std::size_t i = 6; i-- > 0; ts >>= 8)
      u.bytes[i] = static_cast<std::uint8_t>(ts & 0xFFu);
    for (std::size_t i = 11; i-- > 6; rhi >>= 8)
      u.bytes[i] = static_cast<std::uint8_t>(rhi & 0xFFu);
    for (std::size_t i = 16; i-- > 11; rlo >>= 8)
      u.bytes[i] = static_cast<std::uint8_t>(rlo & 0xFFu);
    return u;
  }

  /// Constructs a ULID from 16 raw bytes.
  [[nodiscard]] static constexpr Ulid
  from_bytes(std::span<const std::byte, 16> raw) noexcept {
    Ulid u;
    for (std::size_t i = 0; i < 16; ++i)
      u.bytes[i] = static_cast<std::uint8_t>(raw[i]);
    return u;
  }

  /// View of the 16 raw bytes in big-endian lexicographic order.
  [[nodiscard]] std::span<const std::byte, 16> as_bytes() const noexcept {
    return std::span<const std::byte, 16>{
        reinterpret_cast<const std::byte *>(bytes.data()), 16};
  }

  auto operator<=>(const Ulid &) const = default;
};

inline namespace literals {
[[nodiscard]] consteval Ulid operator""_ulid(const char *text,
                                             std::size_t length) {
  const auto result = Ulid::parse(std::string_view{text, length});
  if (!result)
    throw "invalid ULID literal";
  return *result;
}
} // namespace literals

/// Monotonic ULID generator: within the same millisecond, increments the 80-bit
/// random field by 1 per the ULID specification. Throws std::overflow_error if
/// the 80-bit random field overflows inside a single millisecond.
class UlidGenerator {
public:
  template <std::uniform_random_bit_generator G,
            class Duration = std::chrono::system_clock::duration>
  [[nodiscard]] Ulid operator()(G &g, std::chrono::sys_time<Duration> time =
                                          std::chrono::system_clock::now()) {
    const std::uint64_t now_ms = detail::clamped_milliseconds(time);
    std::uint64_t next_ms = ms_;
    std::array<std::uint8_t, 10> next_rand = rand_;
    if (!started_ || force_reseed_ || now_ms > next_ms) {
      if (force_reseed_ && started_ && now_ms <= next_ms) {
        if (next_ms == 0xFFFF'FFFF'FFFFull)
          throw std::overflow_error{"rnd: UlidGenerator timestamp overflow"};
        ++next_ms;
      } else {
        next_ms = now_ms;
      }
      const std::uint64_t a = detail::draw_u64(g);
      const std::uint64_t b = detail::draw_u64(g);
      for (std::size_t i = 0; i < 8; ++i)
        next_rand[i] = static_cast<std::uint8_t>(a >> (8 * i));
      next_rand[8] = static_cast<std::uint8_t>(b);
      next_rand[9] = static_cast<std::uint8_t>(b >> 8);
    } else {
      bool carry = true;
      for (std::size_t i = 10; i-- > 0 && carry;) {
        if (next_rand[i] == 0xFFu) {
          next_rand[i] = 0;
        } else {
          ++next_rand[i];
          carry = false;
        }
      }
      if (carry)
        throw std::overflow_error{"rnd: UlidGenerator 80-bit random overflow"};
    }
    started_ = true;
    force_reseed_ = false;
    ms_ = next_ms;
    rand_ = next_rand;
    Ulid u;
    for (std::size_t i = 0; i < 6; ++i)
      u.bytes[i] = static_cast<std::uint8_t>(ms_ >> (8 * (5 - i)));
    std::ranges::copy(rand_, u.bytes.begin() + 6);
    return u;
  }

  /// Call in the child of fork() so the next ULID advances the millisecond and
  /// draws a fresh 80-bit random field instead of repeating the parent's.
  void after_fork() noexcept {
    if (started_)
      force_reseed_ = true;
  }

  /// One stateless ULID with all 80 random bits drawn from `g`.
  template <std::uniform_random_bit_generator G,
            class Duration = std::chrono::system_clock::duration>
  [[nodiscard]] static Ulid once(G &g, std::chrono::sys_time<Duration> time =
                                           std::chrono::system_clock::now()) {
    UlidGenerator gen;
    return gen(g, time);
  }

  [[nodiscard]] std::optional<std::chrono::sys_time<std::chrono::milliseconds>>
  last_timestamp() const noexcept {
    if (!started_)
      return std::nullopt;
    return std::chrono::sys_time<std::chrono::milliseconds>{
        std::chrono::milliseconds{static_cast<std::int64_t>(ms_)}};
  }

private:
  std::uint64_t ms_ = 0;
  std::array<std::uint8_t, 10> rand_{};
  bool started_ = false;
  bool force_reseed_ = false;
};

} // namespace rnd

/// std::format("{}", ulid). Supports optional [fill][<|>|^][width][x],
/// including dynamic width ({:{}}). Flag x prints lowercase Crockford base32.
template <> struct std::formatter<rnd::Ulid> {
  bool lowercase = false;
  bool dynamic_width = false;
  char fill_char = ' ';
  char align = 0;
  std::size_t width = 0;
  std::size_t width_arg = 0;

  constexpr auto parse(std::format_parse_context &ctx) {
    lowercase = dynamic_width = false;
    fill_char = ' ';
    align = 0;
    width = width_arg = 0;
    auto it = ctx.begin();
    int depth = 0;
    auto end = it;
    while (end != ctx.end()) {
      if (*end == '{')
        ++depth;
      else if (*end == '}') {
        if (depth == 0)
          break;
        --depth;
      }
      ++end;
    }
    if (depth != 0)
      throw std::format_error{"unterminated ULID format specification"};
    auto flags = end;
    if (flags != it && flags[-1] == 'x') {
      lowercase = true;
      --flags;
    }
    if (it != flags) {
      if ((flags - it) >= 2 &&
          (it[1] == '<' || it[1] == '>' || it[1] == '^')) {
        if (*it == '{')
          throw std::format_error{"invalid fill character for Ulid"};
        fill_char = *it++;
        align = *it++;
      } else if (*it == '<' || *it == '>' || *it == '^') {
        align = *it++;
      }
    }
    if (it != flags) {
      if (*it == '{') {
        ++it;
        if (it != flags && *it >= '0' && *it <= '9') {
          if (*it == '0' && (it + 1) != flags && it[1] >= '0' && it[1] <= '9')
            throw std::format_error{"leading zero in ULID width arg-id"};
          std::size_t id = 0;
          while (it != flags && *it >= '0' && *it <= '9') {
            const auto d = static_cast<std::size_t>(*it++ - '0');
            if (id > (std::numeric_limits<std::size_t>::max() - d) / 10)
              throw std::format_error{"ULID width arg-id overflow"};
            id = id * 10 + d;
          }
          ctx.check_arg_id(id);
          width_arg = id;
        } else {
          width_arg = ctx.next_arg_id();
        }
        if (it == flags || *it != '}')
          throw std::format_error{"unterminated dynamic width for Ulid"};
        ++it;
        dynamic_width = true;
      } else {
        if (*it < '1' || *it > '9')
          throw std::format_error{"invalid ULID format specification"};
        std::size_t w = 0;
        while (it != flags && *it >= '0' && *it <= '9') {
          const auto digit = static_cast<std::size_t>(*it++ - '0');
          if (w > (std::numeric_limits<std::size_t>::max() - digit) / 10)
            throw std::format_error{"ULID format width overflow"};
          w = w * 10 + digit;
        }
        width = w;
      }
    }
    if (it != flags)
      throw std::format_error{"invalid ULID format specification"};
    return end;
  }

  template <class Context> auto format(const rnd::Ulid &u, Context &ctx) const {
    std::array<char, 26> text{};
    u.write(text);
    if (lowercase)
      for (char &c : text)
        if (c >= 'A' && c <= 'Z')
          c = static_cast<char>(c - 'A' + 'a');
    const std::string_view core{text.data(), text.size()};
    std::size_t w = width;
    if (dynamic_width) {
      const auto arg = ctx.arg(width_arg);
      std::visit_format_arg(
          [&](auto &&val) {
            using T = std::decay_t<decltype(val)>;
            if constexpr (std::same_as<T, int> ||
                          std::same_as<T, unsigned int> ||
                          std::same_as<T, long long> ||
                          std::same_as<T, unsigned long long>) {
              if constexpr (std::signed_integral<T>)
                if (val < 0)
                  throw std::format_error{"negative dynamic width for Ulid"};
              w = static_cast<std::size_t>(val);
            } else {
              throw std::format_error{"non-integral dynamic width for Ulid"};
            }
          },
          arg);
    }
    auto out = ctx.out();
    const std::size_t pad = w > core.size() ? w - core.size() : 0;
    const std::size_t left =
        align == '>' ? pad : (align == '^' ? pad / 2 : 0);
    const std::size_t right = pad - left;
    for (std::size_t i = 0; i < left; ++i)
      *out++ = fill_char;
    for (const char c : core)
      *out++ = c;
    for (std::size_t i = 0; i < right; ++i)
      *out++ = fill_char;
    return out;
  }
};

template <> struct std::hash<rnd::Ulid> {
  std::size_t operator()(const rnd::Ulid &u) const noexcept {
    const auto w = std::bit_cast<std::array<std::uint64_t, 2>>(u.bytes);
    const std::uint64_t h = rnd::stream_seed(w[0], w[1]);
    if constexpr (sizeof(std::size_t) < sizeof(std::uint64_t))
      return static_cast<std::size_t>(h ^ (h >> 32));
    else
      return static_cast<std::size_t>(h);
  }
};

export namespace rnd {} // namespace rnd

namespace rnd::detail {

struct AliasColumn {
  double probability;
  std::size_t alias;
};

// Vose's method. `scaled` holds weights with mean 1; `work` is scratch of the
// same size, used as two stacks (small from the front, large from the back).
constexpr void build_alias(std::span<double> scaled,
                           std::span<std::size_t> work,
                           std::span<AliasColumn> columns,
                           std::size_t heaviest) noexcept {
  const std::size_t n = scaled.size();
  std::size_t small = 0, large = n;
  for (std::size_t i = 0; i < n; ++i) {
    columns[i] = {1.0, i};
    if (scaled[i] < 1.0)
      work[small++] = i;
    else
      work[--large] = i;
  }
  while (small != 0 && large != n) {
    const std::size_t less = work[--small];
    const std::size_t more = work[large];
    columns[less] = {scaled[less], more};
    scaled[more] -= 1.0 - scaled[less];
    if (scaled[more] < 1.0) {
      ++large;
      work[small++] = more;
    }
  }
  // Rounding leftovers keep probability 1, but a zero weight must never be
  // drawn.
  for (std::size_t k = 0; k < small; ++k)
    if (scaled[work[k]] <= 0.0)
      columns[work[k]] = {0.0, heaviest};
}

template <std::uniform_random_bit_generator G>
constexpr std::size_t draw_alias(G &g, std::span<const AliasColumn> columns) {
  // One draw: the high half of x * n is the column, the low half is the
  // fraction. The column is biased by at most n / 2^64, and the fraction has 64
  // - log2(n) useful bits: 44 for a million columns, still far finer than any
  // weight ratio you can observe (a second draw would cost every selection).
  const auto product = mul128(draw_u64(g), columns.size());
  const auto i = static_cast<std::size_t>(product.hi);
  return to_unit<double>(product.lo) < columns[i].probability
             ? i
             : columns[i].alias;
}

} // namespace rnd::detail

export namespace rnd {

/// Vose's alias method: O(n) construction, O(1) selection.
/// Prefer it to WeightedIndex when one table serves a very large number of
/// draws.
class AliasTable {
public:
  [[nodiscard]] static std::expected<AliasTable, Error>
  make(std::initializer_list<double> weights) {
    return make(std::span{weights.begin(), weights.size()});
  }

  template <std::ranges::input_range W>
    requires std::convertible_to<std::ranges::range_reference_t<W>, double>
  [[nodiscard]] static std::expected<AliasTable, Error> make(W &&weights) {
    std::vector<double> scaled;
    if constexpr (std::ranges::sized_range<W>)
      scaled.reserve(static_cast<std::size_t>(std::ranges::size(weights)));
    double total = 0.0;
    double max_w = 0.0;
    std::size_t heaviest = 0;
    for (auto &&w : weights) {
      const auto x = static_cast<double>(w);
      if (!detail::valid_weight(x))
        return std::unexpected{Error::invalid_weight};
      if (scaled.empty() || x > max_w) {
        max_w = x;
        heaviest = scaled.size();
      }
      total += x;
      scaled.push_back(x);
    }
    if (scaled.empty())
      return std::unexpected{Error::empty_range};
    if (max_w == 0.0)
      return std::unexpected{Error::zero_total_weight};
    if (!std::isfinite(total)) {
      total = 0.0;
      for (double &x : scaled) {
        x /= max_w;
        total += x;
      }
    }

    const std::size_t n = scaled.size();
    for (double &x : scaled)
      x = detail::mul(x / total, static_cast<double>(n));
    std::vector<std::size_t> work(n);
    std::vector<detail::AliasColumn> columns(n);
    detail::build_alias(scaled, work, columns, heaviest);
    return AliasTable{std::move(columns)};
  }

  [[nodiscard]] std::size_t size() const noexcept { return columns_.size(); }
  [[nodiscard]] bool empty() const noexcept { return columns_.empty(); }

  template <std::uniform_random_bit_generator G>
  [[nodiscard]] std::size_t operator()(G &g) const {
    if (columns_.empty())
      throw std::logic_error{"rnd: AliasTable is empty (moved-from)"};
    return detail::draw_alias(g, columns_);
  }

private:
  explicit AliasTable(std::vector<detail::AliasColumn> columns) noexcept
      : columns_{std::move(columns)} {}
  std::vector<detail::AliasColumn> columns_;
};

/// AliasTable of a fixed size: no heap, usable at compile time.
///     constexpr auto loot = rnd::StaticAliasTable<3>::make({70, 25,
///     5}).value();
template <std::size_t N>
  requires(N > 0)
class StaticAliasTable {
public:
  [[nodiscard]] static constexpr std::expected<StaticAliasTable, Error>
  make(const std::array<double, N> &weights) {
    double total = 0.0;
    double max_w = 0.0;
    std::size_t heaviest = 0;
    bool overflow = false;
    for (std::size_t i = 0; i < N; ++i) {
      // Written without std::isfinite, which is not constexpr everywhere yet.
      if (!(weights[i] >= 0.0 &&
            weights[i] <= std::numeric_limits<double>::max()))
        return std::unexpected{Error::invalid_weight};
      if (weights[i] > std::numeric_limits<double>::max() - total)
        overflow = true;
      else
        total += weights[i];
      if (weights[i] > max_w) {
        max_w = weights[i];
        heaviest = i;
      }
    }
    if (max_w == 0.0)
      return std::unexpected{Error::zero_total_weight};
    std::array<double, N> scaled{};
    if (overflow) {
      total = 0.0;
      for (std::size_t i = 0; i < N; ++i) {
        scaled[i] = weights[i] / max_w;
        total += scaled[i];
      }
      for (std::size_t i = 0; i < N; ++i)
        scaled[i] = detail::mul(scaled[i] / total, static_cast<double>(N));
    } else {
      for (std::size_t i = 0; i < N; ++i)
        scaled[i] = detail::mul(weights[i] / total, static_cast<double>(N));
    }
    std::array<std::size_t, N> work{};
    StaticAliasTable table;
    detail::build_alias(scaled, work, table.columns_, heaviest);
    return table;
  }

  [[nodiscard]] static constexpr std::size_t size() noexcept { return N; }

  template <std::uniform_random_bit_generator G>
  [[nodiscard]] constexpr std::size_t operator()(G &g) const {
    return detail::draw_alias(g, columns_);
  }

private:
  constexpr StaticAliasTable() = default;
  std::array<detail::AliasColumn, N> columns_{};
};

/// Weighted selection; weights may change. set() and a draw are O(log n).
/// A sum tree, so repeated updates accumulate no rounding drift.
class WeightedIndex {
public:
  [[nodiscard]] static std::expected<WeightedIndex, Error>
  make(std::initializer_list<double> weights) {
    return make(std::span{weights.begin(), weights.size()});
  }

  template <std::ranges::input_range W>
    requires std::convertible_to<std::ranges::range_reference_t<W>, double>
  [[nodiscard]] static std::expected<WeightedIndex, Error> make(W &&weights) {
    std::vector<double> values;
    if constexpr (std::ranges::sized_range<W>)
      values.reserve(static_cast<std::size_t>(std::ranges::size(weights)));
    for (auto &&w : weights) {
      values.push_back(static_cast<double>(w));
      if (!detail::valid_weight(values.back()))
        return std::unexpected{Error::invalid_weight}; // before the tree exists
    }
    if (values.empty())
      return std::unexpected{Error::empty_range};
    if (values.size() > std::numeric_limits<std::size_t>::max() / 2)
      return std::unexpected{Error::out_of_range};
    const std::size_t leaves = std::bit_ceil(values.size());
    WeightedIndex out{std::vector<double>(2 * leaves, 0.0), values.size(),
                      leaves};
    for (std::size_t i = 0; i < values.size(); ++i)
      out.tree_[out.leaves_ + i] = values[i];
    out.rebuild();
    while (!std::isfinite(out.tree_[1])) {
      // Valid finite weights whose raw sum overflows double: scale down by a
      // power of two so every ratio stays exact.
      out.scale_ = detail::mul(out.scale_, 0x1p64);
      const double inv = 1.0 / out.scale_;
      for (std::size_t i = 0; i < values.size(); ++i)
        out.tree_[out.leaves_ + i] = detail::mul(values[i], inv);
      out.rebuild();
    }
    return out; // an all-zero table is allowed: weights may be set later
  }

  // Defined outside the class on purpose: GCC 15 otherwise leaves parts of
  // std::vector<double> undefined in programs that import this module (link
  // error). Out-of-line definitions make the module's object file provide them.
  WeightedIndex(const WeightedIndex &);
  WeightedIndex(WeightedIndex &&) noexcept;
  WeightedIndex &operator=(const WeightedIndex &);
  WeightedIndex &operator=(WeightedIndex &&) noexcept;
  ~WeightedIndex();

  [[nodiscard]] std::size_t size() const noexcept { return size_; }
  [[nodiscard]] double total() const noexcept {
    return tree_.empty() ? 0.0 : detail::mul(tree_[1], scale_);
  } // empty: moved from
  [[nodiscard]] double weight(std::size_t i) const noexcept {
    return i < size_ ? detail::mul(tree_[leaves_ + i], scale_) : 0.0;
  }

  [[nodiscard]] std::expected<void, Error> set(std::size_t i,
                                               double w) noexcept {
    if (i >= size_)
      return std::unexpected{Error::out_of_range};
    if (!detail::valid_weight(w))
      return std::unexpected{Error::invalid_weight};
    // First zero slot i so any shrink in the rest of the tree triggers
    // downscaling BEFORE we divide the new weight `w` by `scale_`.
    if (scale_ > 1.0) {
      update(i, 0.0);
      if (tree_[1] == 0.0) {
        scale_ = 1.0;
      } else {
        while (scale_ > 1.0 && tree_[1] > 0.0 && tree_[1] < 0x1p-64) {
          scale_ = detail::mul(scale_, 0x1p-64);
          for (std::size_t k = 0; k < size_; ++k)
            tree_[leaves_ + k] = detail::mul(tree_[leaves_ + k], 0x1p64);
          rebuild();
        }
      }
    }
    const double scaled_w = detail::mul(w, 1.0 / scale_);
    update(i, scaled_w);
    if (tree_[1] == 0.0 && w == 0.0) {
      scale_ = 1.0;
    } else if (tree_[1] == 0.0 && w > 0.0 && scale_ > 1.0) {
      scale_ = 1.0;
      update(i, w);
    } else {
      while (!std::isfinite(tree_[1])) {
        // Rescale the whole tree down by 2^64 (exact for normal numbers).
        scale_ = detail::mul(scale_, 0x1p64);
        for (std::size_t k = 0; k < size_; ++k)
          tree_[leaves_ + k] = detail::mul(tree_[leaves_ + k], 0x1p-64);
        tree_[leaves_ + i] = detail::mul(w, 1.0 / scale_);
        rebuild();
      }
    }
    return {};
  }

  /// Error::zero_total_weight when nothing can be drawn.
  template <std::uniform_random_bit_generator G>
  [[nodiscard]] std::expected<std::size_t, Error> operator()(G &g) const {
    if (tree_.empty() || !(tree_[1] > 0.0))
      return std::unexpected{Error::zero_total_weight};
    // Subnormal targets are too coarse; scaling by a power of two is exact.
    const double norm = tree_[1] < 0x1p-900 ? 0x1p900 : 1.0;
    double target = detail::mul(detail::to_unit<double>(detail::draw_u64(g)),
                                detail::mul(tree_[1], norm));
    std::size_t node = 1;
    while (node < leaves_) {
      node *= 2;
      // Never descend into an empty subtree, whatever rounding does to
      // `target`.
      const double left = detail::mul(tree_[node], norm);
      if (target >= left && tree_[node + 1] > 0.0) {
        target -= left;
        ++node;
      }
    }
    return node - leaves_;
  }

private:
  WeightedIndex(std::vector<double> tree, std::size_t size,
                std::size_t leaves) noexcept
      : tree_{std::move(tree)}, size_{size}, leaves_{leaves} {}
  void rebuild() noexcept {
    for (std::size_t node = leaves_ - 1; node > 0; --node)
      tree_[node] = tree_[2 * node] + tree_[2 * node + 1];
  }
  void update(std::size_t i, double w) noexcept {
    std::size_t node = leaves_ + i;
    tree_[node] = w;
    for (node /= 2; node > 0; node /= 2)
      tree_[node] = tree_[2 * node] + tree_[2 * node + 1];
  }
  std::vector<double> tree_;
  std::size_t size_;
  std::size_t leaves_;
  double scale_ = 1.0;
};

WeightedIndex::WeightedIndex(const WeightedIndex &) = default;
// A moved-from index is empty (size 0, total 0), not left with a stale size.
WeightedIndex::WeightedIndex(WeightedIndex &&other) noexcept
    : tree_{std::move(other.tree_)}, size_{std::exchange(other.size_, 0)},
      leaves_{std::exchange(other.leaves_, 0)},
      scale_{std::exchange(other.scale_, 1.0)} {
  other.tree_.clear();
}
WeightedIndex &WeightedIndex::operator=(const WeightedIndex &) = default;
WeightedIndex &WeightedIndex::operator=(WeightedIndex &&other) noexcept {
  if (this != &other) {
    tree_ = std::move(other.tree_);
    size_ = std::exchange(other.size_, 0);
    leaves_ = std::exchange(other.leaves_, 0);
    scale_ = std::exchange(other.scale_, 1.0);
    other.tree_.clear();
  }
  return *this;
}
WeightedIndex::~WeightedIndex() = default;

// --------------------------------------------------------------------- dice --

/// A validated dice expression "[N]dM[!][(kh|kl)[K]][(+|-)X]". Only parse() and
/// the _dice literal create one, so rolling it cannot fail.
class DiceSpec {
public:
  [[nodiscard]] static constexpr std::expected<DiceSpec, Error>
  parse(std::string_view text) noexcept {
    std::size_t p = 0;
    const auto skip_ws = [&] {
      while (p != text.size() && (text[p] == ' ' || text[p] == '\t'))
        ++p;
    };
    // Consumes `c` (case-insensitive for letters) if it is next.
    const auto eat = [&](char c) {
      skip_ws();
      const bool letter = c >= 'a' && c <= 'z';
      if (p == text.size() ||
          (text[p] != c && !(letter && text[p] == c - 'a' + 'A')))
        return false;
      ++p;
      return true;
    };
    const auto digit_next = [&] {
      skip_ws();
      return p != text.size() && text[p] >= '0' && text[p] <= '9';
    };
    const auto read = [&](std::uint32_t &out) -> std::expected<void, Error> {
      if (!digit_next())
        return std::unexpected{Error::parse_error};
      std::uint64_t value = 0;
      while (p != text.size() && text[p] >= '0' && text[p] <= '9') {
        value = value * 10 + static_cast<std::uint64_t>(text[p++] - '0');
        if (value > std::numeric_limits<std::uint32_t>::max())
          return std::unexpected{Error::out_of_range};
      }
      out = static_cast<std::uint32_t>(value);
      return {};
    };

    DiceSpec d;
    if (digit_next()) {
      if (const auto r = read(d.count_); !r)
        return std::unexpected{r.error()};
    }
    if (!eat('d'))
      return std::unexpected{Error::parse_error};
    if (const auto r = read(d.sides_); !r)
      return std::unexpected{r.error()};

    d.exploding_ = eat('!');

    const bool keeping = eat('k');
    if (keeping) {
      // "kh" and "kl" are single tokens: no blanks inside.
      const char side = p < text.size() ? text[p] : '\0';
      if (side != 'h' && side != 'H' && side != 'l' && side != 'L')
        return std::unexpected{Error::parse_error};
      d.highest_ = side == 'h' || side == 'H';
      ++p;
      d.keep_ = 1;
      if (digit_next()) {
        if (const auto r = read(d.keep_); !r)
          return std::unexpected{r.error()};
      }
    }

    skip_ws();
    if (p != text.size()) {
      const char sign = text[p++];
      if (sign != '+' && sign != '-')
        return std::unexpected{Error::parse_error};
      std::uint32_t amount = 0;
      if (const auto r = read(amount); !r)
        return std::unexpected{r.error()};
      d.modifier_ = sign == '-' ? -std::int64_t{amount} : std::int64_t{amount};
      skip_ws();
      if (p != text.size())
        return std::unexpected{Error::parse_error};
    }
    if (d.count_ == 0 || d.sides_ == 0 || d.count_ > 1'000'000)
      return std::unexpected{Error::out_of_range};
    if (d.exploding_ && d.sides_ == 1)
      return std::unexpected{Error::out_of_range};
    if (keeping && (d.keep_ == 0 || d.keep_ > d.count_))
      return std::unexpected{Error::out_of_range};
    if (d.keep_ == d.count_) { // keeping every die: the same as no k at all
      d.keep_ = 0;
      d.highest_ = true;
    }
    return d;
  }

  [[nodiscard]] constexpr std::uint32_t count() const noexcept {
    return count_;
  }
  [[nodiscard]] constexpr std::uint32_t sides() const noexcept {
    return sides_;
  }
  [[nodiscard]] constexpr std::uint32_t keep() const noexcept {
    return keep_;
  } ///< 0: keep all
  [[nodiscard]] constexpr bool keep_highest() const noexcept {
    return highest_;
  }
  [[nodiscard]] constexpr bool exploding() const noexcept { return exploding_; }
  [[nodiscard]] constexpr std::int64_t modifier() const noexcept {
    return modifier_;
  }

  /// Canonical dice notation string (round-trips through DiceSpec::parse()).
  [[nodiscard]] std::string to_string() const {
    std::string out = std::format("{}d{}", count_, sides_);
    if (exploding_)
      out += '!';
    if (keep_ != 0)
      out += std::format("{}{}", highest_ ? "kh" : "kl", keep_);
    if (modifier_ != 0)
      out += std::format("{:+}", modifier_);
    return out;
  }

private:
  constexpr DiceSpec() = default;
  std::int64_t modifier_ = 0;
  std::uint32_t count_ = 1;
  std::uint32_t sides_ = 0;
  std::uint32_t keep_ = 0;
  bool highest_ = true;
  bool exploding_ = false;
};

/// "4d6kh3+2"_dice is parsed at compile time; a typo is a compilation error.
inline namespace literals {
[[nodiscard]] consteval DiceSpec operator""_dice(const char *text,
                                                 std::size_t length) {
  const auto result = DiceSpec::parse(std::string_view{text, length});
  if (!result)
    throw "invalid dice literal";
  return *result;
}
} // namespace literals

} // namespace rnd

/// std::format("{}", "4d6kh3+2"_dice)
template <>
struct std::formatter<rnd::DiceSpec> : std::formatter<std::string_view> {
  template <class Context>
  auto format(const rnd::DiceSpec &spec, Context &ctx) const {
    return std::formatter<std::string_view>::format(spec.to_string(), ctx);
  }
};

namespace rnd::detail {

// Open-addressing hash map (linear probing, backward-shift deletion) used by
// DistinctStream. Key 0 marks an empty bucket: a sparse Fisher-Yates shuffle
// only stores slots that lie ahead of the cursor, so slot 0 is never stored.
class SlotMap {
public:
  SlotMap() = default;
  SlotMap(const SlotMap &) = default;
  SlotMap &operator=(const SlotMap &) = default;
  // A moved-from map is empty and usable, not left with a stale size.
  SlotMap(SlotMap &&other) noexcept
      : buckets_{std::move(other.buckets_)},
        size_{std::exchange(other.size_, 0)},
        shift_{std::exchange(other.shift_, 64)} {
    other.buckets_.clear();
  }
  SlotMap &operator=(SlotMap &&other) noexcept {
    if (this != &other) {
      buckets_ = std::move(other.buckets_);
      size_ = std::exchange(other.size_, 0);
      shift_ = std::exchange(other.shift_, 64);
      other.buckets_.clear();
    }
    return *this;
  }

  // Allocates room for `count` entries at a load factor of at most 1/2.
  void reserve(std::size_t count) {
    if (count == 0)
      return;
    if (count > buckets_.max_size() / 4)
      throw std::length_error{"rnd: reserve hint is too large"};
    const std::size_t wanted =
        std::bit_ceil(std::max<std::size_t>(count * 2, 16));
    if (wanted > buckets_.size())
      rehash(wanted);
  }

  // The value stored for `key`, or `key` itself if the slot was never
  // displaced.
  [[nodiscard]] u64 get(u64 key) const noexcept {
    if (key == 0 || buckets_.empty())
      return key;
    const Bucket &bucket = buckets_[probe(key)];
    return bucket.key == key ? bucket.value : key;
  }

  // `key` must not be 0.
  void set(u64 key, u64 value) {
    if (!buckets_.empty()) { // overwriting never grows the table
      if (Bucket &found = buckets_[probe(key)]; found.key == key) {
        found.value = value;
        return;
      }
    }
    reserve(size_ + 1);
    Bucket &bucket = buckets_[probe(key)];
    if (bucket.key == 0)
      ++size_;
    bucket = {key, value};
  }

  void erase(u64 key) noexcept {
    if (key == 0 || buckets_.empty())
      return;
    std::size_t hole = probe(key);
    if (buckets_[hole].key != key)
      return;
    const std::size_t mask = buckets_.size() - 1;
    for (std::size_t i = (hole + 1) & mask; buckets_[i].key != 0;
         i = (i + 1) & mask) {
      // Move the entry back if its probe sequence passes through the hole.
      if (((i - home(buckets_[i].key)) & mask) >= ((i - hole) & mask)) {
        buckets_[hole] = buckets_[i];
        hole = i;
      }
    }
    buckets_[hole] = {};
    --size_;
  }

private:
  struct Bucket {
    u64 key = 0;
    u64 value = 0;
  };

  // Fibonacci hashing: the top bits of the product are well mixed.
  [[nodiscard]] std::size_t home(u64 key) const noexcept {
    return static_cast<std::size_t>((key * 0x9E37'79B9'7F4A'7C15ull) >> shift_);
  }

  // The bucket holding `key`, or the empty bucket where it belongs.
  [[nodiscard]] std::size_t probe(u64 key) const noexcept {
    const std::size_t mask = buckets_.size() - 1;
    std::size_t i = home(key);
    while (buckets_[i].key != 0 && buckets_[i].key != key)
      i = (i + 1) & mask;
    return i;
  }

  void rehash(std::size_t capacity) {
    std::vector<Bucket> old(capacity);
    old.swap(buckets_);
    shift_ = 64 - std::countr_zero(capacity);
    for (const Bucket &bucket : old)
      if (bucket.key != 0)
        buckets_[probe(bucket.key)] = bucket;
  }

  std::vector<Bucket> buckets_;
  std::size_t size_ = 0;
  int shift_ = 64;
};

} // namespace rnd::detail

export namespace rnd {

// ------------------------------------------------------- lazy value streams --

/// A single-pass lazy view over a "state" S that has a `value_type` and
/// `std::optional<value_type> next()` (nullopt means the end).
/// Replaces std::generator (libc++ does not implement it yet) without
/// coroutines. Values are produced on demand, so `stream | std::views::take(n)`
/// draws exactly n.
template <class S>
class GenerateView : public std::ranges::view_interface<GenerateView<S>> {
public:
  using value_type = typename S::value_type;

  class Iterator {
  public:
    using iterator_concept = std::input_iterator_tag;
    using difference_type = std::ptrdiff_t;
    using value_type = typename S::value_type;

    Iterator() = default;
    explicit Iterator(GenerateView *view) noexcept : view_{view} {}

    [[nodiscard]] const value_type &operator*() const {
      view_->fetch();
      return *view_->current_;
    }
    Iterator &operator++() {
      view_->fetch(); // an element that was never read is still consumed
      view_->fetched_ = false;
      return *this;
    }
    void operator++(int) { ++*this; }
    [[nodiscard]] friend bool operator==(const Iterator &it,
                                         std::default_sentinel_t) {
      if (!it.view_)
        return true; // a default-constructed iterator is at the end
      it.view_->fetch();
      return !it.view_->current_.has_value();
    }

  private:
    GenerateView *view_ = nullptr;
  };

  GenerateView() = default;
  explicit GenerateView(S state) : state_{std::move(state)} {}
  // Move-only: a copy would replay values (or copy a whole SlotMap) and break
  // the uniqueness of distinct_indices when the view is piped as an lvalue.
  GenerateView(const GenerateView &) = delete;
  GenerateView &operator=(const GenerateView &) = delete;
  // A moved-from view holds no value that could be read a second time.
  GenerateView(GenerateView &&other) noexcept(
      std::is_nothrow_move_constructible_v<S> &&
      std::is_nothrow_move_constructible_v<value_type>)
      : state_{std::move(other.state_)}, current_{std::move(other.current_)},
        fetched_{std::exchange(other.fetched_, false)} {
    other.current_.reset();
  }
  GenerateView &operator=(GenerateView &&other) noexcept(
      std::is_nothrow_move_assignable_v<S> &&
      std::is_nothrow_move_assignable_v<value_type> &&
      std::is_nothrow_move_constructible_v<value_type>) {
    if (this != &other) {
      state_ = std::move(other.state_);
      current_ = std::move(other.current_);
      fetched_ = std::exchange(other.fetched_, false);
      other.current_.reset();
    }
    return *this;
  }

  [[nodiscard]] Iterator begin() noexcept { return Iterator{this}; }
  [[nodiscard]] std::default_sentinel_t end() const noexcept { return {}; }

private:
  void fetch() {
    if (fetched_)
      return;
    current_ = state_.next();
    fetched_ = true;
  }

  S state_{};
  std::optional<value_type> current_;
  bool fetched_ = false;
};

/// Infinite stream of rng.integer(lo, hi).
template <class G, class T> struct IntegerStream {
  using value_type = T;
  G *rng = nullptr;
  T lo{};
  T hi{};
  IntegerStream() = default;
  IntegerStream(G *r, T l, T h) noexcept : rng{r}, lo{l}, hi{h} {}
  IntegerStream(const IntegerStream &) = default;
  IntegerStream &operator=(const IntegerStream &) = default;
  IntegerStream(IntegerStream &&o) noexcept
      : rng{std::exchange(o.rng, nullptr)}, lo{o.lo}, hi{o.hi} {}
  IntegerStream &operator=(IntegerStream &&o) noexcept {
    if (this != &o) {
      rng = std::exchange(o.rng, nullptr);
      lo = o.lo;
      hi = o.hi;
    }
    return *this;
  }
  std::optional<T> next() {
    if (!rng)
      return std::nullopt;
    return rng->integer(lo, hi);
  }
};

/// Infinite stream of rng.real(lo, hi).
template <class G, class F> struct RealStream {
  using value_type = F;
  G *rng = nullptr;
  F lo{};
  F hi{};
  RealStream() = default;
  RealStream(G *r, F l, F h) noexcept : rng{r}, lo{l}, hi{h} {}
  RealStream(const RealStream &) = default;
  RealStream &operator=(const RealStream &) = default;
  RealStream(RealStream &&o) noexcept
      : rng{std::exchange(o.rng, nullptr)}, lo{o.lo}, hi{o.hi} {}
  RealStream &operator=(RealStream &&o) noexcept {
    if (this != &o) {
      rng = std::exchange(o.rng, nullptr);
      lo = o.lo;
      hi = o.hi;
    }
    return *this;
  }
  std::optional<F> next() {
    if (!rng)
      return std::nullopt;
    return rng->real(lo, hi);
  }
};

/// Infinite stream of rng.normal(mean, stddev); one engine draw per value.
template <class G, class F> struct NormalStream {
  using value_type = F;
  G *rng = nullptr;
  F mean{};
  F stddev{};
  NormalStream() = default;
  NormalStream(G *r, F m, F s) noexcept : rng{r}, mean{m}, stddev{s} {}
  NormalStream(const NormalStream &) = default;
  NormalStream &operator=(const NormalStream &) = default;
  NormalStream(NormalStream &&o) noexcept
      : rng{std::exchange(o.rng, nullptr)}, mean{o.mean}, stddev{o.stddev} {}
  NormalStream &operator=(NormalStream &&o) noexcept {
    if (this != &o) {
      rng = std::exchange(o.rng, nullptr);
      mean = o.mean;
      stddev = o.stddev;
    }
    return *this;
  }
  std::optional<F> next() {
    if (!rng)
      return std::nullopt;
    return rng->template normal<F>(mean, stddev);
  }
};

/// Distinct indices from [0, n) - sparse Fisher-Yates, memory O(values
/// produced).
///
/// The displaced slots live in a flat open-addressing hash map, so each value
/// costs O(1) on average and there are no per-element heap allocations. With a
/// correct reserve hint the table is allocated only once.
template <class G> class DistinctStream {
public:
  using value_type = std::uint64_t;

  DistinctStream() = default;
  DistinctStream(const DistinctStream &) = default;
  DistinctStream &operator=(const DistinctStream &) = default;
  // A moved-from stream is finished: without its table it would repeat values.
  DistinctStream(DistinctStream &&other) noexcept
      : rng_{std::exchange(other.rng_, nullptr)}, last_{other.last_},
        i_{other.i_}, done_{std::exchange(other.done_, true)},
        displaced_{std::move(other.displaced_)} {}
  DistinctStream &operator=(DistinctStream &&other) noexcept {
    if (this != &other) {
      rng_ = std::exchange(other.rng_, nullptr);
      last_ = other.last_;
      i_ = other.i_;
      done_ = std::exchange(other.done_, true);
      displaced_ = std::move(other.displaced_);
    }
    return *this;
  }
  DistinctStream(G *owner, std::uint64_t bound, std::size_t reserve_hint)
      : rng_{owner}, last_{bound == 0 ? 0 : bound - 1},
        done_{owner == nullptr || bound == 0} {
    if (!done_)
      displaced_.reserve(static_cast<std::size_t>(
          std::min<std::uint64_t>(reserve_hint, bound)));
  }

  /// Distinct values from [0, last]; unlike a size, `last` can describe all
  /// 2^64 values.
  [[nodiscard]] static DistinctStream inclusive(G *owner, std::uint64_t last,
                                                std::size_t reserve_hint) {
    if (owner == nullptr)
      return {};
    DistinctStream stream;
    stream.rng_ = owner;
    stream.last_ = last;
    stream.done_ = false;
    const bool hint_too_big = reserve_hint != 0 && reserve_hint - 1 > last;
    stream.displaced_.reserve(hint_too_big ? static_cast<std::size_t>(last) + 1
                                           : reserve_hint);
    return stream;
  }

  std::optional<std::uint64_t> next() {
    if (done_)
      return std::nullopt;
    const std::uint64_t span = last_ - i_;
    const std::uint64_t j =
        i_ + (span == std::numeric_limits<std::uint64_t>::max()
                  ? detail::draw_u64(*rng_) // any URBG, Rng included
                  : detail::bounded(*rng_, span + 1));
    const std::uint64_t picked = displaced_.get(j);
    if (j != i_)
      displaced_.set(j, displaced_.get(i_));
    displaced_.erase(i_); // slot i_ is never read again
    if (i_ == last_)
      done_ = true;
    else
      ++i_;
    return picked;
  }

private:
  G *rng_ = nullptr;
  std::uint64_t last_ = 0;
  std::uint64_t i_ = 0;
  bool done_ = true;
  detail::SlotMap displaced_{};
};

} // namespace rnd

export namespace rnd {

// ---------------------------------------------------------------------- Rng --

/// The main class. Wraps any engine and is itself a URBG
/// (usable with std::shuffle, std::*_distribution, etc.).
///
/// The whole state of an Rng is the state of its engine, so
/// get_state()/set_state() are enough to snapshot and replay it exactly.
template <std::uniform_random_bit_generator Engine = DefaultEngine> class Rng {
public:
  using engine_type = Engine;
  using result_type = std::uint64_t;
  static constexpr result_type min() noexcept { return 0; }
  static constexpr result_type max() noexcept {
    return std::numeric_limits<result_type>::max();
  }

  /// True for SecureRng: no seed, no state export, no derived streams.
  static constexpr bool is_secure = requires { typename Engine::secure_tag; };

  // ---- constructors and seeding ----

  /// Seeds from system entropy.
  Rng()
    requires(std::constructible_from<Engine, std::uint64_t> &&
             !requires { Engine::from_entropy(); })
      : Rng(entropy_seed()) {}

  /// Engines such as ChaCha8 take their whole key from the system; may throw.
  Rng()
    requires requires { Engine::from_entropy(); }
      : engine_(Engine::from_entropy()) {}

  explicit constexpr Rng(std::uint64_t seed_value)
    requires std::constructible_from<Engine, std::uint64_t>
      : engine_(detail::make_engine<Engine>(seed_value)) {}

  /// Seeds from a std::seed_seq (or any type with a compatible generate()).
  template <seed_sequence S>
    requires std::constructible_from<Engine, S &>
  explicit constexpr Rng(S &seq) : engine_(seq) {}

  explicit constexpr Rng(Engine eng) noexcept(
      std::is_nothrow_move_constructible_v<Engine>)
      : engine_(std::move(eng)) {}

  constexpr void seed(std::uint64_t s)
    requires std::constructible_from<Engine, std::uint64_t>
  {
    engine_ = detail::make_engine<Engine>(s);
  }
  constexpr void seed(std::string_view s)
    requires std::constructible_from<Engine, std::uint64_t>
  {
    seed(seed_from(s));
  }
  template <seed_sequence S>
    requires std::constructible_from<Engine, S &>
  constexpr void seed(S &seq) {
    engine_ = Engine(seq);
  }

  /// Engine access; preserves the const/ref category.
  [[nodiscard]] constexpr Engine &engine() & noexcept { return engine_; }
  [[nodiscard]] constexpr const Engine &engine() const & noexcept {
    return engine_;
  }
  [[nodiscard]] constexpr Engine &&engine() && noexcept {
    return std::move(engine_);
  }
  [[nodiscard]] constexpr const Engine &&engine() const && noexcept {
    return std::move(engine_);
  }

  /// A new generator seeded from this one. Engines that accept a seed sequence
  /// or a key of 32-bit words get as many words as they ask for; others get a
  /// 64-bit seed.
  [[nodiscard]] constexpr Rng split()
    requires(
        is_secure ||
        std::constructible_from<Engine, detail::DrawnSeedSequence<Rng> &> ||
        detail::word_keyed_engine<Engine> ||
        std::constructible_from<Engine, std::uint64_t>)
  {
    if constexpr (is_secure) {
      if constexpr (std::default_initializable<Engine>)
        return Rng{}; // guaranteed copy elision for non-movable CSPRNGs
      else
        return Rng(Engine::from_entropy());
    } else {
      using Sequence = detail::DrawnSeedSequence<Rng>;
      if constexpr (std::constructible_from<Engine, Sequence &>) {
        Sequence seq{this};
        return Rng(Engine(seq));
      } else if constexpr (detail::word_keyed_engine<Engine>) {
        typename Engine::key_type key{};
        for (auto &&word : key)
          word = next_u32();
        return Rng(Engine(key));
      } else {
        return Rng(next_u64());
      }
    }
  }

  /// An independent generator for a subsystem: rng.stream("loot"). The parent
  /// is not advanced, and the result depends only on its current state and the
  /// name, so derive the streams right after seeding.
  [[nodiscard]] constexpr Rng stream(std::string_view name) const
    requires(detail::word_serializable<Engine> && !is_secure &&
             std::constructible_from<Engine, std::uint64_t>)
  {
    std::uint64_t key = seed_from(name);
    auto state = engine_.get_state();
    for_each_word(state, [&](auto word) { key = stream_seed(key, word); });
    return Rng(key);
  }

  /// A copy that has "jumped" ahead (xoshiro): non-overlapping streams for
  /// parallel tasks.
  [[nodiscard]] constexpr Rng jumped(unsigned times = 1) const
    requires requires(Engine &e) { e.jump(); }
  {
    Rng copy = *this;
    while (times--)
      copy.engine_.jump();
    return copy;
  }

  /// Like jumped(), but with long jumps (2^192 steps each).
  [[nodiscard]] constexpr Rng long_jumped(unsigned times = 1) const
    requires requires(Engine &e) { e.long_jump(); }
  {
    Rng copy = *this;
    while (times--)
      copy.engine_.long_jump();
    return copy;
  }

  // ---- state export / import ----

  /// Snapshot of the generator. Available for engines modelling
  /// serializable_engine.
  [[nodiscard]] constexpr auto get_state() const
    requires serializable_engine<Engine>
  {
    return engine_.get_state();
  }

  /// Restores a snapshot taken with get_state(); the sequence continues exactly
  /// from there. Fails with Error::invalid_state if the engine rejects the
  /// state.
  template <class E = Engine>
    requires std::same_as<E, Engine> && serializable_engine<E>
  [[nodiscard]] constexpr std::expected<void, Error>
  set_state(const typename E::state_type &state) {
    return engine_.set_state(state);
  }

  /// The state as a hex string with a CRC-32 checksum
  /// ("rnd2:<engine>:<hex>:<crc32>"). Not offered for secure generators.
  [[nodiscard]] std::string save() const
    requires(detail::word_serializable<Engine> && !is_secure)
  {
    auto state = engine_.get_state();
    std::string out = save_prefix();
    for_each_word(state, [&](auto &word) {
      out += std::format("{:0{}x}", word, 2 * sizeof(word));
    });
    const std::uint32_t sum = detail::crc32(out);
    out += std::format(":{:08x}", sum);
    return out;
  }

  /// Restores save(). Verifies format and CRC-32 checksum; on any error the
  /// generator is left unchanged.
  [[nodiscard]] std::expected<void, Error> load(std::string_view text)
    requires(detail::word_serializable<Engine> && !is_secure)
  {
    const std::string prefix = save_prefix();
    if (!text.starts_with(prefix) || text.size() < prefix.size() + 9)
      return std::unexpected{Error::parse_error};
    const std::string_view payload = text.substr(0, text.size() - 9);
    const std::string_view trailer = text.substr(text.size() - 9);
    if (trailer[0] != ':')
      return std::unexpected{Error::parse_error};
    std::uint32_t stored_crc = 0;
    for (std::size_t i = 1; i < 9; ++i) {
      const int digit = detail::hex_value(trailer[i]);
      if (digit < 0)
        return std::unexpected{Error::parse_error};
      stored_crc = (stored_crc << 4) | static_cast<std::uint32_t>(digit);
    }
    if (stored_crc != detail::crc32(payload))
      return std::unexpected{Error::invalid_state};
    text = payload;
    text.remove_prefix(prefix.size());
    typename Engine::state_type state{};
    std::size_t at = 0;
    bool ok = true;
    for_each_word(state, [&](auto &word) {
      for (std::size_t i = 0; i < 2 * sizeof(word) && ok; ++i, ++at) {
        const int digit = at < text.size() ? detail::hex_value(text[at]) : -1;
        ok = digit >= 0;
        if (ok) {
          using Word = std::remove_reference_t<decltype(word)>;
          word = static_cast<Word>((static_cast<std::uint64_t>(word) << 4) |
                                   static_cast<std::uint64_t>(digit));
        }
      }
    });
    if (!ok || at != text.size())
      return std::unexpected{Error::parse_error};
    return engine_.set_state(state);
  }

  /// Compact binary serialization: "RND2" + 4-byte engine tag + little-endian
  /// state words + 4-byte CRC-32. Not offered for secure generators.
  [[nodiscard]] std::vector<std::byte> save_bytes() const
    requires(detail::word_serializable<Engine> && !is_secure)
  {
    std::vector<std::byte> out;
    out.reserve(12 + sizeof(typename Engine::state_type));
    const auto push_u32 = [&](std::uint32_t v) {
      for (int i = 0; i < 4; ++i)
        out.push_back(static_cast<std::byte>((v >> (8 * i)) & 0xFFu));
    };
    out.push_back(std::byte{'R'});
    out.push_back(std::byte{'N'});
    out.push_back(std::byte{'D'});
    out.push_back(std::byte{'2'});
    const std::string prefix = save_prefix();
    push_u32(detail::crc32(prefix));
    auto state = engine_.get_state();
    for_each_word(state, [&](auto &word) {
      using Word = std::remove_reference_t<decltype(word)>;
      for (std::size_t i = 0; i < sizeof(Word); ++i)
        out.push_back(static_cast<std::byte>(
            (static_cast<std::uint64_t>(word) >> (8 * i)) & 0xFFu));
    });
    const std::string_view view{reinterpret_cast<const char *>(out.data()),
                                out.size()};
    push_u32(detail::crc32(view));
    return out;
  }

  /// Restores save_bytes(). Verifies magic, engine tag, size, and CRC-32; on
  /// any error the generator is left unchanged.
  [[nodiscard]] std::expected<void, Error>
  load_bytes(std::span<const std::byte> data)
    requires(detail::word_serializable<Engine> && !is_secure)
  {
    std::size_t state_bytes = 0;
    typename Engine::state_type state{};
    for_each_word(state, [&](auto &word) { state_bytes += sizeof(word); });
    if (data.size() != 12 + state_bytes)
      return std::unexpected{Error::parse_error};
    if (data[0] != std::byte{'R'} || data[1] != std::byte{'N'} ||
        data[2] != std::byte{'D'} || data[3] != std::byte{'2'})
      return std::unexpected{Error::parse_error};
    const auto read_u32 = [&](std::size_t off) noexcept -> std::uint32_t {
      std::uint32_t v = 0;
      for (int i = 0; i < 4; ++i)
        v |= static_cast<std::uint32_t>(data[off + static_cast<std::size_t>(i)])
             << (8 * i);
      return v;
    };
    const std::string_view payload{reinterpret_cast<const char *>(data.data()),
                                   data.size() - 4};
    if (read_u32(data.size() - 4) != detail::crc32(payload))
      return std::unexpected{Error::invalid_state};
    if (read_u32(4) != detail::crc32(save_prefix()))
      return std::unexpected{Error::parse_error};
    std::size_t off = 8;
    for_each_word(state, [&](auto &word) {
      using Word = std::remove_reference_t<decltype(word)>;
      std::uint64_t v = 0;
      for (std::size_t i = 0; i < sizeof(Word); ++i)
        v |= static_cast<std::uint64_t>(data[off++]) << (8 * i);
      word = static_cast<Word>(v);
    });
    return engine_.set_state(state);
  }

  friend constexpr bool operator==(const Rng &a, const Rng &b)
    requires std::equality_comparable<Engine>
  {
    return a.engine_ == b.engine_;
  }

  // ---- raw bits ----

  constexpr result_type operator()() { return next_u64(); }

  /// Fills a range from any distribution of this library or of <random>:
  ///     rng.fill(v, rnd::dist::Normal::make(0, 1).value());
  template <std::ranges::range R, class D>
    requires std::invocable<D &, Rng &> &&
             std::ranges::output_range<R, std::invoke_result_t<D &, Rng &>>
  constexpr void fill(R &&out, D &&distribution) {
    for (auto &&x : out)
      x = std::invoke(distribution, *this);
  }

  /// Draws from a distribution object or any callable taking the generator:
  /// rng(table), rng(normal) where normal = rnd::dist::Normal::make(0,
  /// 1).value().
  template <class D>
    requires std::invocable<D &, Rng &>
  constexpr decltype(auto) operator()(D &&distribution) {
    return std::invoke(distribution, *this);
  }

  /// n independent draws from the distribution.
  template <class D>
    requires std::invocable<D &, Rng &>
  [[nodiscard]] auto many(D &&distribution, std::size_t n) {
    std::vector<std::remove_cvref_t<std::invoke_result_t<D &, Rng &>>> out;
    out.reserve(n);
    for (std::size_t i = 0; i < n; ++i)
      out.push_back(std::invoke(distribution, *this));
    return out;
  }
  [[nodiscard]] constexpr std::uint64_t next_u64() {
    return detail::draw_u64(engine_);
  }
  [[nodiscard]] constexpr std::uint32_t next_u32() {
    return static_cast<std::uint32_t>(next_u64() >> 32);
  }
  /// The same as n calls of next_u64(). Uses the engine's discard() when one
  /// value takes a fixed number of engine outputs: one of 64 bits or two of 32.
  constexpr void discard(std::uint64_t n) {
    constexpr auto range =
        static_cast<std::uint64_t>(Engine::max() - Engine::min());
    constexpr bool halves = range == std::numeric_limits<std::uint32_t>::max();
    if constexpr ((halves ||
                   range == std::numeric_limits<std::uint64_t>::max()) &&
                  requires { engine_.discard(n); }) {
      engine_.discard(n);
      if constexpr (halves)
        engine_.discard(n); // not discard(2 * n): that can overflow
    } else {
      while (n--)
        (void)next_u64();
    }
  }

  // ---- integers ----

  /// Uniform integer in [lo, hi] (the bounds may be given in either order).
  template <integer_type T> [[nodiscard]] constexpr T integer(T lo, T hi) {
    if (hi < lo)
      std::swap(lo, hi);
    const std::uint64_t span =
        static_cast<std::uint64_t>(hi) - static_cast<std::uint64_t>(lo);
    const std::uint64_t offset =
        span == std::numeric_limits<std::uint64_t>::max()
            ? next_u64()
            : detail::bounded(engine_, span + 1);
    return static_cast<T>(static_cast<std::uint64_t>(lo) + offset);
  }

  /// Uniform integer in [0, n). Returns 0 for n <= 0.
  template <integer_type T> [[nodiscard]] constexpr T below(T n) {
    if (n <= T{0})
      return T{0};
    return static_cast<T>(
        detail::bounded(engine_, static_cast<std::uint64_t>(n)));
  }

  /// Any value of type T (all bits random).
  template <integer_type T> [[nodiscard]] constexpr T any() {
    return static_cast<T>(next_u64());
  }

  // ---- floating point ----

  /// [0, 1)
  template <std::floating_point F = double> [[nodiscard]] constexpr F unit() {
    return detail::to_unit<F>(next_u64());
  }

  // Invalid parameters: functions that return a plain number give NaN and draw
  // nothing; functions that return std::expected report an Error.

  /// [lo, hi); returns lo if lo == hi. NaN for a NaN or infinite bound.
  template <std::floating_point F> [[nodiscard]] constexpr F real(F lo, F hi) {
    if (!detail::is_finite(lo) || !detail::is_finite(hi))
      return std::numeric_limits<F>::quiet_NaN();
    if (hi < lo)
      std::swap(lo, hi);
    if (lo == hi)
      return lo;
    const F u = unit<F>();
    const F width = hi - lo;
    // The width of a huge range overflows to infinity; interpolate in that
    // case. Not std::lerp: its formula differs between standard libraries. The
    // width only overflows when lo < 0 < hi, so this form cannot overflow.
    const F result = width <= std::numeric_limits<F>::max()
                         ? lo + detail::mul(width, u)
                         : detail::mul(u, hi) + detail::mul(F{1} - u, lo);
    // Rounding may produce hi itself, which lies outside [lo, hi).
    if (result >= hi)
      return detail::step_down(hi, lo);
    return result;
  }

  /// Normal distribution by inversion (AS241). Every value consumes exactly one
  /// next_u64(), so normal() and normals() produce
  /// the same sequence from the same state. Computed in double precision.
  template <std::floating_point F = double>
  [[nodiscard]] F normal(F mean = 0, F stddev = 1) {
    if (!detail::is_finite(mean) || !detail::is_finite(stddev) || stddev < 0)
      return std::numeric_limits<F>::quiet_NaN();
    const double z = detail::inverse_normal_cdf(detail::open_unit(next_u64()));
    return mean + detail::mul(stddev, static_cast<F>(z));
  }

  /// Exponential distribution with parameter lambda > 0 (NaN otherwise).
  template <std::floating_point F = double>
  [[nodiscard]] F exponential(F lambda = 1) {
    if (!detail::is_finite(lambda) || !(lambda > 0))
      return std::numeric_limits<F>::quiet_NaN();
    return (F{0} - math::log(F{1} - unit<F>())) / lambda; // never -0.0
  }

  // ---- logic ----

  [[nodiscard]] constexpr bool coin() { return (next_u64() >> 63) != 0; }

  /// true with probability p.
  [[nodiscard]] constexpr bool chance(double p) {
    if (!(p > 0.0))
      return false;
    if (p >= 1.0)
      return true;
    return unit<double>() < p;
  }

  /// true with probability 1/n; never for n == 0.
  [[nodiscard]] constexpr bool one_in(std::uint64_t n) {
    return n != 0 && (n == 1 || below(n) == 0);
  }

  // ---- geometry ----

  /// A point on the unit circle.
  template <std::floating_point F = double>
  [[nodiscard]] std::array<F, 2> on_circle() {
    const F a = real<F>(0, F{2} * std::numbers::pi_v<F>);
    return {math::cos(a), math::sin(a)};
  }

  /// A point inside a disk of the given radius (uniform by area).
  template <std::floating_point F = double>
  [[nodiscard]] std::array<F, 2> in_disk(F radius = 1) {
    if (!(radius >= F{0} && detail::is_finite(radius))) {
      const F nan = std::numeric_limits<F>::quiet_NaN();
      return {nan, nan};
    }
    const F r = detail::mul(radius, std::sqrt(unit<F>()));
    const F a = real<F>(0, F{2} * std::numbers::pi_v<F>);
    return {detail::mul(r, math::cos(a)), detail::mul(r, math::sin(a))};
  }

  /// A point on the unit sphere (uniform).
  template <std::floating_point F = double>
  [[nodiscard]] std::array<F, 3> on_sphere() {
    const F z = real<F>(-1, 1);
    const F a = real<F>(0, F{2} * std::numbers::pi_v<F>);
    const F s = std::sqrt(std::max(F{0}, F{1} - detail::mul(z, z)));
    return {detail::mul(s, math::cos(a)), detail::mul(s, math::sin(a)), z};
  }

  // ---- ranges ----

  /// A random element (a copy). Error::empty_range for an empty range.
  /// O(1) for sized random-access ranges, otherwise single-pass reservoir
  /// sampling. For heavy element types prefer choice_ref(), which does not
  /// copy.
  template <std::ranges::input_range R>
  [[nodiscard]] constexpr std::expected<std::ranges::range_value_t<R>, Error>
  choice(R &&r) {
    using V = std::ranges::range_value_t<R>;
    if constexpr (std::ranges::random_access_range<R> &&
                  std::ranges::sized_range<R>) {
      const auto n = std::ranges::distance(r);
      if (n == 0)
        return std::unexpected{Error::empty_range};
      if (!fits_u64(n))
        return std::unexpected{Error::out_of_range};
      if (n == 1)
        return static_cast<V>(*std::ranges::begin(r));
      return static_cast<V>(std::ranges::begin(r)[random_offset(n)]);
    } else {
      std::optional<V> picked;
      std::uint64_t seen = 0;
      for (auto &&x : r)
        if (++seen == 1 || below(seen) == 0)
          picked.emplace(std::forward<decltype(x)>(x));
      if (!picked)
        return std::unexpected{Error::empty_range};
      return *std::move(picked);
    }
  }

  /// A reference to a random element - no copy is made.
  /// Only for sized random-access ranges whose elements are real lvalues, and
  /// only for lvalue or borrowed ranges, so the reference cannot dangle:
  ///     auto r = rng.choice_ref(names);   //
  ///     std::expected<std::reference_wrapper<std::string>, Error> if (r)
  ///     use(r->get());
  template <std::ranges::random_access_range R>
    requires std::ranges::sized_range<R> &&
             std::is_lvalue_reference_v<std::ranges::range_reference_t<R>> &&
             std::ranges::borrowed_range<R>
  [[nodiscard]] constexpr std::expected<
      std::reference_wrapper<
          std::remove_reference_t<std::ranges::range_reference_t<R>>>,
      Error>
  choice_ref(R &&r) {
    const auto n = std::ranges::distance(r);
    if (n == 0)
      return std::unexpected{Error::empty_range};
    if (!fits_u64(n))
      return std::unexpected{Error::out_of_range};
    const auto index =
        n == 1 ? std::ranges::range_difference_t<R>{0} : random_offset(n);
    return std::reference_wrapper<
        std::remove_reference_t<std::ranges::range_reference_t<R>>>{
        std::ranges::begin(r)[index]};
  }

  /// k picks with replacement (Python's random.choices).
  template <std::ranges::random_access_range R>
    requires std::ranges::sized_range<R>
  [[nodiscard]] std::expected<std::vector<std::ranges::range_value_t<R>>, Error>
  choices(R &&r, std::size_t k) {
    using V = std::ranges::range_value_t<R>;
    if (k == 0)
      return std::vector<V>{};
    const auto n = std::ranges::distance(r);
    if (n == 0)
      return std::unexpected{Error::empty_range};
    if (!fits_u64(n))
      return std::unexpected{Error::out_of_range};
    std::vector<V> out;
    out.reserve(k);
    for (std::size_t i = 0; i < k; ++i)
      out.push_back(static_cast<V>(std::ranges::begin(r)[random_offset(n)]));
    return out;
  }

  /// Fisher-Yates. Returns the end iterator (like the std::ranges algorithms).
  template <std::ranges::random_access_range R>
    requires std::ranges::borrowed_range<R> &&
             std::permutable<std::ranges::iterator_t<R>>
  constexpr std::ranges::iterator_t<R> shuffle(R &&r) {
    using D = std::ranges::range_difference_t<R>;
    auto first = std::ranges::begin(r);
    const D n = std::ranges::distance(r);
    for (D i = n - 1; i > 0; --i)
      std::ranges::iter_swap(
          first + i,
          first + static_cast<D>(below(static_cast<std::uint64_t>(i) + 1)));
    return first + n;
  }

  /// Shuffles only the first k positions: they become a uniform random sample
  /// in random order, in O(k). Returns the end of that prefix.
  template <std::ranges::random_access_range R>
    requires std::ranges::borrowed_range<R> &&
             std::permutable<std::ranges::iterator_t<R>>
  constexpr std::ranges::iterator_t<R> partial_shuffle(R &&r, std::size_t k) {
    using D = std::ranges::range_difference_t<R>;
    const auto first = std::ranges::begin(r);
    const D n = std::ranges::distance(r);
    const D count = std::cmp_less(k, n) ? static_cast<D>(k) : n;
    const D steps = n > 0 && count == n
                        ? n - 1
                        : count; // the last element has nowhere to go
    for (D i = 0; i < steps; ++i)
      std::ranges::iter_swap(
          first + i,
          first + i + static_cast<D>(below(static_cast<std::uint64_t>(n - i))));
    return first + count;
  }

  /// A random permutation of 0..n-1.
  [[nodiscard]] std::vector<std::size_t> permutation(std::size_t n) {
    auto p =
        std::views::iota(std::size_t{0}, n) | std::ranges::to<std::vector>();
    shuffle(p);
    return p;
  }

  /// k elements taken from distinct positions, in random order.
  /// O(k) via sparse Fisher-Yates for sparse random-access sized ranges,
  /// otherwise single-pass reservoir sampling.
  template <std::ranges::input_range R>
  [[nodiscard]] std::vector<std::ranges::range_value_t<R>>
  sample(R &&r, std::size_t k) {
    using V = std::ranges::range_value_t<R>;
    std::vector<V> out;
    if (k == 0)
      return out;
    if constexpr (std::ranges::random_access_range<R> &&
                  std::ranges::sized_range<R>) {
      const auto n = std::ranges::size(r);
      if (n == 0)
        return out;
      const std::size_t take =
          std::cmp_less(n, k) ? static_cast<std::size_t>(n) : k;
      if (take < n / 4 && std::cmp_less_equal(n, std::numeric_limits<std::uint64_t>::max())) {
        DistinctStream<Rng> stream{this, static_cast<std::uint64_t>(n), take};
        out.reserve(take);
        const auto first = std::ranges::begin(r);
        for (std::size_t i = 0; i < take; ++i)
          out.push_back(static_cast<V>(
              first[static_cast<std::ranges::range_difference_t<R>>(
                  *stream.next())]));
        return out;
      }
      out.reserve(take);
    } else if constexpr (std::ranges::sized_range<R>) {
      const auto n = std::ranges::size(r);
      out.reserve(std::cmp_less(n, k) ? static_cast<std::size_t>(n)
                                      : k); // not truncated on 32 bits
    }
    std::uint64_t seen = 0; // a stream can be longer than a 32-bit size_t
    for (auto &&x : r) {
      if (out.size() < k) {
        out.emplace_back(std::forward<decltype(x)>(x));
      } else if (const std::uint64_t j = below(seen + 1); j < k) {
        out[static_cast<std::size_t>(j)] = std::forward<decltype(x)>(x);
      }
      ++seen;
    }
    shuffle(out);
    return out;
  }

  /// A lazy stream of distinct indices from [0, n) (memory O(values produced)).
  /// `reserve_hint` is the number of values you expect to pull, so the internal
  /// buffer is allocated once. The Rng must outlive the view.
  [[nodiscard]] auto distinct_indices(std::uint64_t n,
                                      std::size_t reserve_hint = 0) & {
    return GenerateView<DistinctStream<Rng>>{
        DistinctStream<Rng>{this, n, reserve_hint}};
  }

  /// `count` distinct integers from [lo, hi] (random order). The full 64-bit
  /// range works too.
  template <integer_type T>
  [[nodiscard]] std::vector<T> distinct(T lo, T hi, std::size_t count) {
    if (hi < lo)
      std::swap(lo, hi);
    const auto base = static_cast<std::uint64_t>(lo);
    const std::uint64_t span = static_cast<std::uint64_t>(hi) - base;
    std::uint64_t k = count;
    if (span != std::numeric_limits<std::uint64_t>::max())
      k = std::min(k, span + 1);
    auto stream =
        DistinctStream<Rng>::inclusive(this, span, static_cast<std::size_t>(k));
    std::vector<T> out;
    out.reserve(static_cast<std::size_t>(k));
    for (std::uint64_t i = 0; i < k; ++i)
      out.push_back(static_cast<T>(base + *stream.next()));
    return out;
  }

  // ---- weighted choice ----

  /// An index chosen proportionally to the weights.
  /// For forward ranges this runs in two passes (sum, then walk) and allocates
  /// nothing. Single-pass input ranges are buffered into a WeightedIndex first.
  template <std::ranges::input_range W>
    requires std::convertible_to<std::ranges::range_reference_t<W>, double>
  [[nodiscard]] std::expected<std::size_t, Error> weighted_index(W &&weights) {
    if constexpr (std::ranges::forward_range<W>) {
      return detail::summarize_weights(weights).transform(
          [&](const detail::WeightSummary &s) {
            return pick_weighted(weights, s.total, s.scale);
          });
    } else {
      return WeightedIndex::make(std::forward<W>(weights))
          .and_then([this](const WeightedIndex &w) { return w(*this); });
    }
  }

  /// The element of `items` chosen proportionally to `weights`.
  /// Allocation-free for forward-range weights (see weighted_index).
  template <std::ranges::random_access_range I, std::ranges::input_range W>
    requires std::ranges::sized_range<I> &&
             std::convertible_to<std::ranges::range_reference_t<W>, double>
  [[nodiscard]] std::expected<std::ranges::range_value_t<I>, Error>
  weighted_choice(I &&items, W &&weights) {
    using V = std::ranges::range_value_t<I>;
    return pick_weighted_item(items, std::forward<W>(weights))
        .transform([&](std::size_t index) {
          return static_cast<V>(std::ranges::begin(
              items)[static_cast<std::ranges::range_difference_t<I>>(index)]);
        });
  }

  /// A reference to an element of `items` chosen proportionally to `weights`
  /// without copying (only for lvalue or borrowed ranges of real lvalues).
  template <std::ranges::random_access_range I, std::ranges::input_range W>
    requires std::ranges::sized_range<I> &&
             std::is_lvalue_reference_v<std::ranges::range_reference_t<I>> &&
             std::ranges::borrowed_range<I> &&
             std::convertible_to<std::ranges::range_reference_t<W>, double>
  [[nodiscard]] std::expected<
      std::reference_wrapper<
          std::remove_reference_t<std::ranges::range_reference_t<I>>>,
      Error>
  weighted_choice_ref(I &&items, W &&weights) {
    return pick_weighted_item(items, std::forward<W>(weights))
        .transform([&](std::size_t index) {
          return std::reference_wrapper<
              std::remove_reference_t<std::ranges::range_reference_t<I>>>{
              std::ranges::begin(
                  items)[static_cast<std::ranges::range_difference_t<I>>(
                  index)]};
        });
  }

  // ---- value streams and arrays ----

  /// An infinite lazy stream: for (int x : rng.integers(1, 6) |
  /// std::views::take(10)). The Rng must outlive the view. The view draws from
  /// this Rng: do not hand it to another thread (rnd::integers() views use the
  /// global() of the thread that reads them).
  template <integer_type T> [[nodiscard]] auto integers(T lo, T hi) & {
    return GenerateView<IntegerStream<Rng, T>>{
        IntegerStream<Rng, T>{this, lo, hi}};
  }

  template <std::floating_point F> [[nodiscard]] auto reals(F lo, F hi) & {
    return GenerateView<RealStream<Rng, F>>{RealStream<Rng, F>{this, lo, hi}};
  }

  /// Infinite lazy stream of normally distributed values. The Rng must outlive
  /// the view.
  template <std::floating_point F = double>
  [[nodiscard]] auto normals(F mean = 0, F stddev = 1) & {
    return GenerateView<NormalStream<Rng, F>>{
        NormalStream<Rng, F>{this, mean, stddev}};
  }

  template <integer_type T>
  [[nodiscard]] std::vector<T> integers(T lo, T hi, std::size_t n) {
    std::vector<T> out(n);
    std::ranges::generate(out, [&] { return integer(lo, hi); });
    return out;
  }

  template <std::floating_point F>
  [[nodiscard]] std::vector<F> reals(F lo, F hi, std::size_t n) {
    std::vector<F> out(n);
    if constexpr (std::same_as<Engine, Xoshiro256x4> &&
                  std::same_as<F, double>) {
      if (!std::is_constant_evaluated() && detail::is_finite(lo) &&
          detail::is_finite(hi)) {
        if (hi < lo)
          std::swap(lo, hi);
        if (lo == hi) {
          std::ranges::fill(out, lo);
          return out;
        }
        engine_.fill_unit(out);
        const double width = hi - lo;
        const bool finite_width = width <= std::numeric_limits<double>::max();
        for (double &u : out) {
          const double v = finite_width
                               ? lo + detail::mul(width, u)
                               : detail::mul(u, hi) + detail::mul(1.0 - u, lo);
          u = v >= hi ? detail::step_down(hi, lo) : v;
        }
        return out;
      }
    }
    std::ranges::generate(out, [&] { return real(lo, hi); });
    return out;
  }

#ifdef __cpp_lib_mdspan // libstdc++ 15 has no <mdspan>
  /// Fills an mdspan of any rank with values from `distribution(rng)`.
  template <class T, class Extents, class Layout, class Accessor, class D>
    requires(std::same_as<T, std::remove_cv_t<T>> &&
             std::is_assignable_v<typename Accessor::reference, T> &&
             std::invocable<D &, Rng &> &&
             std::convertible_to<std::invoke_result_t<D &, Rng &>, T>)
  constexpr void fill(std::mdspan<T, Extents, Layout, Accessor> tensor,
                      D &&distribution) {
    std::array<typename Extents::index_type, Extents::rank()> idx{};
    fill_mdspan_dim<0>(tensor, idx,
                       [&] { return static_cast<T>(std::invoke(distribution, *this)); });
  }

  /// Fills an mdspan of any rank with uniform floating-point numbers in
  /// [lo, hi). Traverses along the contiguous dimension for layout_left.
  template <std::floating_point F, class Extents, class Layout, class Accessor>
    requires(std::same_as<F, std::remove_cv_t<F>> &&
             std::is_assignable_v<typename Accessor::reference, F>)
  constexpr void fill(std::mdspan<F, Extents, Layout, Accessor> tensor,
                      std::type_identity_t<F> lo = 0,
                      std::type_identity_t<F> hi = 1) {
    std::array<typename Extents::index_type, Extents::rank()> idx{};
    fill_mdspan_dim<0>(tensor, idx, [&] { return real<F>(lo, hi); });
  }

  /// Fills an mdspan of any rank with uniform integers in [lo, hi].
  template <integer_type T, class Extents, class Layout, class Accessor>
    requires(std::same_as<T, std::remove_cv_t<T>> &&
             std::is_assignable_v<typename Accessor::reference, T>)
  constexpr void fill(std::mdspan<T, Extents, Layout, Accessor> tensor,
                      std::type_identity_t<T> lo, std::type_identity_t<T> hi) {
    std::array<typename Extents::index_type, Extents::rank()> idx{};
    fill_mdspan_dim<0>(tensor, idx, [&] { return integer<T>(lo, hi); });
  }
#endif

  /// sample() into an existing buffer: takes up to size(out) elements from
  /// distinct positions of `in`, in random order. Returns how many were
  /// written. `in` and `out` must not overlap.
  template <std::ranges::input_range R, std::ranges::random_access_range Out>
    requires std::ranges::sized_range<Out> &&
             std::ranges::borrowed_range<Out> &&
             std::same_as<std::ranges::range_value_t<R>,
                          std::ranges::range_value_t<Out>> &&
             std::ranges::output_range<Out,
                                       std::ranges::range_reference_t<R>> &&
             std::permutable<std::ranges::iterator_t<Out>>
  std::size_t sample_into(R &&in, Out &&out) {
    using D = std::ranges::range_difference_t<Out>;
    const auto k = static_cast<std::size_t>(std::ranges::size(out));
    if (k == 0)
      return 0;
    const auto first = std::ranges::begin(out);
    if constexpr (std::ranges::random_access_range<R> &&
                  std::ranges::sized_range<R>) {
      const auto raw_n = std::ranges::size(in);
      if (std::cmp_greater(raw_n, 0) &&
          std::cmp_less_equal(raw_n,
                              std::numeric_limits<std::uint64_t>::max()) &&
          std::cmp_less_equal(raw_n,
                              std::numeric_limits<std::size_t>::max())) {
        const auto n = static_cast<std::size_t>(raw_n);
        if (k < n / 4) {
          const auto in_begin = std::ranges::begin(in);
          DistinctStream<Rng> stream{this, n, k};
          for (std::size_t i = 0; i < k; ++i) {
            const auto idx = *stream.next();
            first[static_cast<D>(i)] =
                in_begin[static_cast<std::ranges::range_difference_t<R>>(idx)];
          }
          return k;
        }
      }
    }
    std::uint64_t seen = 0; // a stream can be longer than a 32-bit size_t
    for (auto &&x : in) {
      if (seen < k)
        first[static_cast<D>(seen)] = std::forward<decltype(x)>(x);
      else if (const std::uint64_t j = below(seen + 1); j < k)
        first[static_cast<D>(j)] = std::forward<decltype(x)>(x);
      ++seen;
    }
    const auto written =
        static_cast<std::size_t>(std::min<std::uint64_t>(seen, k));
    shuffle(std::ranges::subrange(first, first + static_cast<D>(written)));
    return written;
  }

  // ---- bytes, strings, identifiers ----

  /// Fills a buffer with random bytes (the result does not depend on platform
  /// endianness).
  constexpr void fill_bytes(std::span<std::byte> out) {
    if constexpr (std::same_as<Engine, SecureEngine>) {
      if (!std::is_constant_evaluated()) { // one system call for the whole
                                           // buffer
        detail::os_random(out.data(), out.size());
        return;
      }
    } else if constexpr (std::same_as<Engine, ChaCha20Rng>) {
      if (!std::is_constant_evaluated()) {
        engine_.fill_bytes(out);
        return;
      }
    } else if constexpr (std::same_as<Engine, Xoshiro256x4>) {
      if (!std::is_constant_evaluated()) {
        std::array<std::uint64_t, 64> words{};
        while (out.size() >= 8) {
          const std::size_t n = std::min(out.size() / 8, words.size());
          engine_.fill(std::span{words}.first(n));
          for (std::size_t i = 0; i < n; ++i) {
            const auto raw = std::bit_cast<std::array<std::byte, 8>>(
                detail::to_little_endian(words[i]));
            std::copy_n(raw.begin(), 8, out.data() + i * 8);
          }
          out = out.subspan(n * 8);
        }
      }
    }
    while (!out.empty()) {
      std::uint64_t w = next_u64();
      w = detail::to_little_endian(w);
      const auto raw = std::bit_cast<std::array<std::byte, 8>>(w);
      const std::size_t n = std::min(out.size(), raw.size());
      std::copy_n(raw.begin(), n, out.begin());
      out = out.subspan(n);
    }
  }

  [[nodiscard]] std::vector<std::byte> bytes(std::size_t n) {
    std::vector<std::byte> out(n);
    fill_bytes(out);
    return out;
  }

  /// Fills the whole buffer with characters of the alphabet; no allocation, no
  /// terminating zero. Error::empty_range for an empty alphabet,
  /// Error::invalid_alphabet for a UTF-8 alphabet with multi-byte characters.
  [[nodiscard]] constexpr std::expected<void, Error>
  string_into(std::span<char> out, std::string_view chars = charset::alnum) {
    if (chars.empty())
      return std::unexpected{Error::empty_range};
    if (detail::is_multibyte(chars))
      return std::unexpected{Error::invalid_alphabet};
    fill_chars(out, chars);
    return {};
  }

  /// Fills the whole buffer with random lowercase hex digits.
  constexpr void hex_into(std::span<char> out) {
    (void)string_into(out, charset::hex_lower);
  }

  /// `length` characters from the alphabet (default [0-9a-zA-Z]); empty for an
  /// empty alphabet. A valid UTF-8 alphabet ("абв") is used by code points, so
  /// the result can be longer than `length` bytes. Other non-ASCII bytes are
  /// used one by one.
  [[nodiscard]] std::string string(std::size_t length,
                                   std::string_view chars = charset::alnum) {
    std::string out;
    if (chars.empty())
      return out;
    if (!detail::is_ascii(chars)) {
      if (const auto units = detail::utf8_split(chars)) {
        const std::size_t avg_bytes =
            std::max<std::size_t>(1, (chars.size() + units->size() - 1) /
                                         units->size());
        if (length <= std::numeric_limits<std::size_t>::max() / avg_bytes)
          out.reserve(length * avg_bytes);
        else
          out.reserve(length);
        for (std::size_t i = 0; i < length; ++i)
          out += (*units)[below(units->size())];
        return out;
      }
    }
    // Not resize_and_overwrite: its callback must not throw, but an engine may.
    out.resize(length);
    (void)string_into(out, chars);
    return out;
  }

  /// A hex string made of byte_count random bytes (length 2 * byte_count).
  [[nodiscard]] std::string hex(std::size_t byte_count) {
    if (byte_count > std::numeric_limits<std::size_t>::max() / 2)
      throw std::length_error{"rnd: hex is too long"};
    return string(byte_count * 2, charset::hex_lower);
  }

  /// A random version 4 UUID.
  [[nodiscard]] Uuid uuid_v4() {
    std::array<std::uint64_t, 2> words{next_u64(), next_u64()};
    for (auto &word : words)
      word = detail::to_little_endian(word);
    Uuid u{std::bit_cast<std::array<std::uint8_t, 16>>(words)};
    u.bytes[6] = static_cast<std::uint8_t>((u.bytes[6] & 0x0F) | 0x40);
    u.bytes[8] = static_cast<std::uint8_t>((u.bytes[8] & 0x3F) | 0x80);
    return u;
  }

  /// A version 7 UUID for the given time; depends only on the engine state and
  /// `time`. For monotonic values use rnd::uuid_v7() or a UuidV7Generator.
  template <class Duration>
  [[nodiscard]] Uuid uuid_v7(std::chrono::sys_time<Duration> time) {
    return UuidV7Generator::once(*this, time);
  }

  // ---- miscellaneous ----

  /// N random bits.
  template <std::size_t N> [[nodiscard]] std::bitset<N> bits() {
    std::bitset<N> out;
    if constexpr (N <= 4096) {
      std::array<std::uint64_t, (N + 63) / 64> words{};
      for (auto &word : words)
        word = next_u64();
      for (std::size_t i = words.size(); i-- > 0;) {
        out <<= 64;
        out |= std::bitset<N>{words[i]};
      }
    } else {
      // Whole-bitset shifts are quadratic in N, so large sets are filled bit by
      // bit.
      std::uint64_t word = 0;
      for (std::size_t i = 0; i < N; ++i) {
        if (i % 64 == 0)
          word = next_u64();
        out[i] = ((word >> (i % 64)) & 1u) != 0;
      }
    }
    return out;
  }

  /// A random enum value from [lo, hi] by underlying value.
  /// Only for CONTIGUOUS enums: gaps would yield values without a named
  /// enumerator.
  template <class E>
    requires std::is_enum_v<E>
  [[nodiscard]] constexpr E contiguous_enumerator(E lo, E hi) {
    if constexpr (std::same_as<std::underlying_type_t<E>,
                               bool>) // integer() rejects bool
      return static_cast<E>(integer(static_cast<int>(std::to_underlying(lo)),
                                    static_cast<int>(std::to_underlying(hi))) !=
                            0);
    else
      return static_cast<E>(
          integer(std::to_underlying(lo), std::to_underlying(hi)));
  }

  /// One of the listed enumerators; works for sparse enums:
  /// rng.enumerator({Color::red, Color::green, Color::blue}).
  template <class E>
    requires std::is_enum_v<E>
  [[nodiscard]] constexpr std::expected<E, Error>
  enumerator(std::initializer_list<E> values) {
    return choice(values);
  }

  /// A random duration; the types are unified: rng.duration(1s, 500ms). Integer
  /// reps give [lo, hi] in either order, floating-point reps give [lo, hi) as
  /// real() does. Saturating conversion prevents signed overflow for extreme
  /// incommensurate bounds (e.g. hours::max() vs nanoseconds{0}).
  template <class R1, class P1, class R2, class P2>
    requires(
        integer_type<
            typename std::common_type_t<std::chrono::duration<R1, P1>,
                                        std::chrono::duration<R2, P2>>::rep> ||
        std::floating_point<typename std::common_type_t<
            std::chrono::duration<R1, P1>, std::chrono::duration<R2, P2>>::rep>)
  [[nodiscard]] constexpr auto duration(std::chrono::duration<R1, P1> lo,
                                        std::chrono::duration<R2, P2> hi) {
    using D = std::common_type_t<std::chrono::duration<R1, P1>,
                                 std::chrono::duration<R2, P2>>;
    const auto safe_cast = [](auto src) constexpr noexcept -> D {
      using Src = decltype(src);
      using Rep = typename D::rep;
      if constexpr (std::same_as<Src, D>) {
        return src;
      } else if constexpr (std::floating_point<Rep>) {
        using Ratio =
            std::ratio_divide<typename Src::period, typename D::period>;
        const double factor =
            static_cast<double>(Ratio::num) / static_cast<double>(Ratio::den);
        const double scaled =
            detail::mul(static_cast<double>(src.count()), factor);
        if (!detail::is_finite(scaled))
          return scaled < 0.0 ? D::min() : D::max();
        const double lo_d = static_cast<double>(std::numeric_limits<Rep>::lowest());
        const double hi_d = static_cast<double>(std::numeric_limits<Rep>::max());
        if (scaled >= hi_d)
          return D::max();
        if (scaled <= lo_d)
          return D::min();
        return D{static_cast<Rep>(scaled)};
      } else {
        using Ratio =
            std::ratio_divide<typename Src::period, typename D::period>;
        const auto c = src.count();
        if (c == 0)
          return D{0};
        // Exact 128-bit integer scaling: bit-identical across all platforms
        // (avoids 64-bit vs 80-bit long double divergence near INT64_MAX).
        const bool neg = c < 0;
        const std::uint64_t mag =
            neg ? (std::uint64_t{0} - static_cast<std::uint64_t>(c))
                : static_cast<std::uint64_t>(c);
        const std::uint64_t num =
            Ratio::num < 0
                ? (std::uint64_t{0} - static_cast<std::uint64_t>(Ratio::num))
                : static_cast<std::uint64_t>(Ratio::num);
        const std::uint64_t den = static_cast<std::uint64_t>(Ratio::den);
        const detail::U128 prod = detail::mul128(mag, num);
        const bool res_neg = neg != (Ratio::num < 0);
        // Divide (prod.hi:prod.lo) by den using exact binary shift-and-subtract
        // or saturate if quotient >= 2^64.
        if (prod.hi >= den)
          return res_neg ? D::min() : D::max();
        std::uint64_t rem = prod.hi;
        std::uint64_t q = 0;
        for (int bit = 63; bit >= 0; --bit) {
          const bool carry = (rem >> 63) != 0;
          rem = (rem << 1) | ((prod.lo >> bit) & 1u);
          if (carry || rem >= den) {
            rem -= den;
            q |= (std::uint64_t{1} << bit);
          }
        }
        if constexpr (std::signed_integral<Rep>) {
          constexpr auto hi_lim =
              static_cast<std::uint64_t>(std::numeric_limits<Rep>::max());
          constexpr auto lo_lim =
              std::uint64_t{0} -
              static_cast<std::uint64_t>(std::numeric_limits<Rep>::min());
          if (!res_neg)
            return q >= hi_lim ? D::max() : D{static_cast<Rep>(q)};
          return q >= lo_lim
                     ? D::min()
                     : D{static_cast<Rep>(std::uint64_t{0} - q)};
        } else {
          if (res_neg)
            return D::min();
          return q >= static_cast<std::uint64_t>(
                          std::numeric_limits<Rep>::max())
                     ? D::max()
                     : D{static_cast<Rep>(q)};
        }
      }
    };
    const D a = safe_cast(lo), b = safe_cast(hi);
    if constexpr (integer_type<typename D::rep>)
      return D{integer(a.count(), b.count())};
    else
      return D{real(a.count(), b.count())};
  }

  // ---- more distributions ----

  /// exp(normal(mu, sigma)).
  template <std::floating_point F = double>
  [[nodiscard]] F log_normal(F mu = 0, F sigma = 1) {
    return math::exp(normal<F>(mu, sigma));
  }

  /// Triangular distribution on [lo, hi] with the peak at `mode`.
  [[nodiscard]] std::expected<double, Error> triangular(double lo, double mode,
                                                        double hi) {
    if (!(lo <= mode && mode <= hi && std::isfinite(hi - lo)))
      return std::unexpected{Error::out_of_range};
    if (lo == hi)
      return lo;
    const double width = hi - lo;
    const double u = unit<double>();
    const double rise = (mode - lo) / width, fall = (hi - mode) / width;
    // Scaled so that width * width is never formed: it would overflow.
    // width is rounded (hi - lo can lose lo or round up), so the result is
    // clamped to [lo, hi].
    const double result =
        u < rise
            ? lo + detail::mul(width, std::sqrt(detail::mul(u, rise)))
            : hi - detail::mul(width, std::sqrt(detail::mul(1.0 - u, fall)));
    return std::clamp(result, lo, hi);
  }

  /// Number of failures before the first success; p in (0, 1]. Saturates at
  /// UINT64_MAX.
  [[nodiscard]] std::expected<std::uint64_t, Error> geometric(double p) {
    if (!(p > 0.0 && p <= 1.0))
      return std::unexpected{Error::out_of_range};
    if (p == 1.0)
      return std::uint64_t{0};
    const double v =
        std::floor(math::log(1.0 - unit<double>()) / math::log1p(-p));
    if (v >= 0x1p64)
      return std::numeric_limits<std::uint64_t>::max();
    return static_cast<std::uint64_t>(v);
  }

  /// Gamma distribution with the given shape and scale (both positive and
  /// finite).
  [[nodiscard]] std::expected<double, Error> gamma(double shape,
                                                   double scale = 1.0) {
    if (!detail::valid_shape(shape) || !detail::positive(scale))
      return std::unexpected{Error::out_of_range};
    if (shape > huge_shape)
      return detail::mul(huge_gamma_draw(shape), scale);
    return detail::mul(math::exp(log_gamma_draw(shape)), scale);
  }

  /// Beta distribution on [0, 1]; a and b positive and finite.
  [[nodiscard]] std::expected<double, Error> beta(double a, double b) {
    if (!detail::valid_shape(a) || !detail::valid_shape(b))
      return std::unexpected{Error::out_of_range};
    if (a > huge_shape &&
        b > huge_shape) { // the logarithms would lose the spread
      const double x = huge_gamma_draw(a);
      const double y = huge_gamma_draw(b);
      return 1.0 / (1.0 + y / x);
    }
    const double x = log_gamma_draw(a);
    const double y = log_gamma_draw(b);
    return 1.0 / (1.0 + math::exp(y - x));
  }

  // ---- 3D ----

  /// A point inside a ball of the given radius (uniform by volume).
  template <std::floating_point F = double>
  [[nodiscard]] std::array<F, 3> in_ball(F radius = 1) {
    if (!(radius >= F{0} && detail::is_finite(radius))) {
      const F nan = std::numeric_limits<F>::quiet_NaN();
      return {nan, nan, nan};
    }
    const F r = detail::mul(radius, math::cbrt(unit<F>()));
    const auto [x, y, z] = on_sphere<F>();
    return {detail::mul(r, x), detail::mul(r, y), detail::mul(r, z)};
  }

  /// A uniformly distributed 3D rotation as a unit quaternion {x, y, z, w}
  /// (Shoemake).
  template <std::floating_point F = double>
  [[nodiscard]] std::array<F, 4> rotation() {
    const F u = unit<F>();
    const F a = real<F>(0, F{2} * std::numbers::pi_v<F>);
    const F b = real<F>(0, F{2} * std::numbers::pi_v<F>);
    const F s = std::sqrt(F{1} - u);
    const F t = std::sqrt(u);
    return {detail::mul(s, math::sin(a)), detail::mul(s, math::cos(a)),
            detail::mul(t, math::sin(b)), detail::mul(t, math::cos(b))};
  }

  // ---- weighted sampling without replacement ----

  /// Up to k items from distinct positions; heavier items tend to come first
  /// (Efraimidis-Spirakis). Items of weight 0 are never taken.
  template <std::ranges::random_access_range I, std::ranges::input_range W>
    requires std::ranges::sized_range<I> &&
             std::convertible_to<std::ranges::range_reference_t<W>, double>
  [[nodiscard]] std::expected<std::vector<std::ranges::range_value_t<I>>, Error>
  weighted_sample(I &&items, W &&weights, std::size_t k) {
    using V = std::ranges::range_value_t<I>;
    const auto length = std::ranges::distance(items);
    if (!fits_u64(length))
      return std::unexpected{Error::out_of_range};
    const auto item_count = static_cast<std::uint64_t>(length);
    std::vector<double> values;
    if constexpr (std::ranges::sized_range<W>)
      values.reserve(static_cast<std::size_t>(std::ranges::size(weights)));
    for (auto &&w : weights) {
      const auto x = static_cast<double>(w);
      if (!detail::valid_weight(x))
        return std::unexpected{Error::invalid_weight};
      values.push_back(x);
    }
    if (values.size() != item_count)
      return std::unexpected{Error::size_mismatch};
    // Only now draw: an error leaves the generator untouched.
    // O(k) memory max-heap keeps only the k smallest Gumbel keys.
    if (k == 0)
      return std::vector<V>{};
    std::vector<std::pair<double, std::size_t>> heap;
    heap.reserve(std::min(k, values.size()));
    for (std::size_t i = 0; i < values.size(); ++i) {
      if (!(values[i] > 0.0))
        continue;
      const double key = gumbel_key(values[i]);
      if (heap.size() < k) {
        heap.emplace_back(key, i);
        std::ranges::push_heap(heap);
      } else if (key < heap.front().first) {
        std::ranges::pop_heap(heap);
        heap.back() = {key, i};
        std::ranges::push_heap(heap);
      }
    }
    std::ranges::sort_heap(heap);
    std::vector<V> out;
    out.reserve(heap.size());
    for (const auto &[_, idx] : heap)
      out.push_back(static_cast<V>(std::ranges::begin(
          items)[static_cast<std::ranges::range_difference_t<I>>(idx)]));
    return out;
  }

  // ---- passwords ----

  /// A password with at least one character of every class, uniform among all
  /// such strings over the joined alphabet (rejection sampling). 1 to 8
  /// classes. Error::out_of_range if fewer than 1 in 10^7 random strings would
  /// qualify (the rejection loop would practically never end). For real
  /// secrets: rnd::secure().password(20).
  [[nodiscard]] std::expected<std::string, Error>
  password(std::size_t length, std::span<const std::string_view> classes) {
    if (classes.empty())
      return std::unexpected{Error::empty_range};
    if (classes.size() > 8 || length < classes.size())
      return std::unexpected{Error::out_of_range};
    std::string alphabet; // every character once, even if classes overlap
    std::array<bool, 256> seen{};
    for (const std::string_view cls : classes) {
      if (cls.empty())
        return std::unexpected{Error::empty_range};
      if (detail::is_multibyte(cls))
        return std::unexpected{Error::invalid_alphabet};
      for (const char c : cls)
        if (!std::exchange(seen[static_cast<unsigned char>(c)], true))
          alphabet += c;
    }
    // Inclusion-exclusion over the sets of missing classes; draws nothing.
    double acceptance = 0.0;
    for (unsigned missing = 0; missing < (1u << classes.size()); ++missing) {
      const auto allowed = std::ranges::count_if(alphabet, [&](char c) {
        unsigned bit = 1u;
        for (const std::string_view cls : classes) {
          if ((missing & bit) != 0 && cls.contains(c))
            return false;
          bit <<= 1;
        }
        return true;
      });
      const double term =
          allowed == 0 ? 0.0
                       : math::exp(detail::mul(
                             static_cast<double>(length),
                             math::log(static_cast<double>(allowed) /
                                       static_cast<double>(alphabet.size()))));
      acceptance += std::popcount(missing) % 2 == 0 ? term : -term;
    }
    if (!(acceptance >= 1e-7))
      return std::unexpected{Error::out_of_range};
    // Byte by byte: bytes of different classes may happen to form UTF-8
    // together.
    std::string out(length, '\0');
    for (;;) {
      fill_chars(out, alphabet);
      const bool complete =
          std::ranges::all_of(classes, [&](std::string_view cls) {
            return out.find_first_of(cls) != std::string::npos;
          });
      if (complete)
        return out;
    }
  }

  [[nodiscard]] std::expected<std::string, Error> password(
      std::size_t length,
      std::initializer_list<std::string_view> classes = {
          charset::lower, charset::upper, charset::digits, charset::symbols}) {
    return password(length, std::span{classes.begin(), classes.size()});
  }

  // ---- short identifiers ----

  /// NanoID: URL-safe characters, 21 by default. For secrets use rnd::secure().
  [[nodiscard]] std::string nanoid(std::size_t length = 21) {
    return string(length, charset::base64url);
  }

  /// ULID: 26 Crockford base32 characters, 48-bit milliseconds then 80 random
  /// bits, so text order follows time. Not monotonic within one millisecond.
  /// Times before 1970 or past the 48 bits are clamped, as in uuid_v7().
  template <class Duration>
  [[nodiscard]] std::string ulid(std::chrono::sys_time<Duration> when) {
    constexpr std::string_view digits = charset::crockford_base32;
    std::string out(26, '0');
    const auto put = [&](std::size_t first, std::size_t count,
                         std::uint64_t value) {
      for (std::size_t i = count; i-- > 0; value >>= 5)
        out[first + i] = digits[static_cast<std::size_t>(value & 31u)];
    };
    put(0, 10, detail::clamped_milliseconds(when));
    put(10, 8, next_u64() >> 24);
    put(18, 8, next_u64() >> 24);
    return out;
  }
  [[nodiscard]] std::string ulid() {
    return ulid(std::chrono::system_clock::now());
  }

  // ---- Poisson ----

  /// Poisson distribution, mean in [0, 1e9]. Unlike std::poisson_distribution
  /// the algorithm does not depend on the standard library (Knuth / Hormann's
  /// PTRS).
  [[nodiscard]] std::expected<std::uint64_t, Error> poisson(double mean) {
    if (!(mean >= 0.0 && mean <= 1e9))
      return std::unexpected{Error::out_of_range};
    if (mean == 0.0)
      return std::uint64_t{0};
    if (mean < 30.0) {
      const double limit = math::exp(-mean);
      std::uint64_t k = 0;
      for (double p = unit<double>(); p > limit;
           p = detail::mul(p, unit<double>()))
        ++k;
      return k;
    }
    const double b = 0.931 + detail::mul(2.53, std::sqrt(mean));
    const double a = -0.059 + detail::mul(0.02483, b);
    const double inv_alpha = 1.1239 + 1.1328 / (b - 3.4);
    const double v_r = 0.9277 - 3.6224 / (b - 2.0);
    for (;;) {
      const double u = detail::open_unit(next_u64()) - 0.5; // never 0 or 1:
      const double v = detail::open_unit(next_u64()); // no x / 0, no log(0)
      const double us = 0.5 - std::fabs(u);
      const double k =
          std::floor(detail::mul(2.0 * a / us + b, u) + mean + 0.43);
      if (us >= 0.07 && v <= v_r)
        return static_cast<std::uint64_t>(k);
      if (k < 0.0 || (us < 0.013 && v > us))
        continue;
      if (math::log(detail::mul(v, inv_alpha) /
                    (a / detail::mul(us, us) + b)) <=
          detail::mul(k, math::log(mean)) - mean - detail::log_factorial(k))
        return static_cast<std::uint64_t>(k);
    }
  }

  // ---- binomial, Zipf, Dirichlet ----

  /// Number of successes in `trials` independent tries; trials <= 1e9, p in [0,
  /// 1].
  [[nodiscard]] std::expected<std::uint64_t, Error>
  binomial(std::uint64_t trials, double p) {
    if (trials > 1'000'000'000 || !(p >= 0.0 && p <= 1.0))
      return std::unexpected{Error::out_of_range};
    const bool flipped = p > 0.5;
    const double q = flipped ? 1.0 - p : p;
    const std::uint64_t k =
        q == 0.0 || trials == 0 ? 0 : binomial_small_p(trials, q);
    return flipped ? trials - k : k;
  }

  /// Zipf: a rank in [1, n] with probability proportional to rank^-exponent
  /// (word frequencies, popularity of items). n in [1, 2^52], exponent in (0,
  /// 100]. Rejection-inversion (Hormann, Derflinger): no tables, O(1) per
  /// value.
  [[nodiscard]] std::expected<std::uint64_t, Error>
  zipf(std::uint64_t n, double exponent = 1.0) {
    if (n == 0 || n > (std::uint64_t{1} << 52) ||
        !(exponent > 0.0 && exponent <= 100.0))
      return std::unexpected{Error::out_of_range};
    const auto h = [&](double x) {
      return math::exp(detail::mul(-exponent, math::log(x)));
    };
    const auto integral = [&](double x) {
      const double lx = math::log(x);
      return detail::mul(detail::expm1_over(detail::mul(1.0 - exponent, lx)),
                         lx);
    };
    const auto inverse = [&](double x) {
      const double t = std::max(detail::mul(x, 1.0 - exponent), -1.0);
      return math::exp(detail::mul(detail::log1p_over(t), x));
    };
    const double last = static_cast<double>(n);
    const double low = integral(1.5) - 1.0;
    const double high = integral(last + 0.5);
    const double squeeze = 2.0 - inverse(integral(2.5) - h(2.0));
    for (;;) {
      // open_unit keeps u below high, where inverse() is infinite for large
      // exponents.
      const double u =
          high + detail::mul(detail::open_unit(next_u64()), low - high);
      const double x = inverse(u);
      const double k = std::clamp(std::floor(x + 0.5), 1.0, last);
      if ((detail::is_finite(x) && k - x <= squeeze) ||
          u >= integral(k + 0.5) - h(k))
        return static_cast<std::uint64_t>(k);
    }
  }

  /// Random shares that sum to 1 (Dirichlet distribution); every alpha
  /// positive.
  template <std::ranges::input_range W>
    requires std::convertible_to<std::ranges::range_reference_t<W>, double>
  [[nodiscard]] std::expected<std::vector<double>, Error>
  dirichlet(W &&alphas) {
    std::vector<double> out;
    if constexpr (std::ranges::sized_range<W>)
      out.reserve(static_cast<std::size_t>(std::ranges::size(alphas)));
    for (auto &&a : alphas) {
      const auto x = static_cast<double>(a);
      if (!detail::valid_shape(x))
        return std::unexpected{Error::out_of_range};
      out.push_back(x);
    }
    if (out.empty())
      return std::unexpected{Error::empty_range};
    // In log space, so that tiny alphas do not turn every share into 0 / 0.
    for (double &v : out)
      v = log_gamma_draw(v);
    const double top = std::ranges::max(out);
    double total = 0.0;
    for (double &v : out) {
      v = math::exp(v - top);
      total += v;
    }
    for (double &v : out)
      v /= total;
    return out;
  }

  // ---- more counts and shares ----

  /// Failures before the r-th success (r > 0 may be fractional), p in (0, 1].
  /// Once r and p are accepted it cannot fail: a Poisson rate above 1e9 uses a
  /// skew-corrected normal approximation, and the count saturates at
  /// UINT64_MAX. Error::out_of_range also if (1 - p) / p overflows.
  [[nodiscard]] std::expected<std::uint64_t, Error>
  negative_binomial(double r, double p) {
    if (!detail::valid_shape(r) || !(p > 0.0 && p <= 1.0))
      return std::unexpected{Error::out_of_range};
    if (p == 1.0)
      return std::uint64_t{0};
    const auto rate = gamma(r, (1.0 - p) / p); // an error here draws nothing
    if (!rate)
      return std::unexpected{rate.error()};
    if (*rate <= 1e9)
      return poisson(*rate);
    constexpr auto most = std::numeric_limits<std::uint64_t>::max();
    if (!(*rate < 0x1p64))
      return most;
    const double z = normal<double>();
    const double count = std::floor(*rate + detail::mul(std::sqrt(*rate), z) +
                                    (detail::mul(z, z) - 1.0) / 6.0 + 0.5);
    return count < 0x1p64 ? static_cast<std::uint64_t>(count) : most;
  }

  /// Chi-squared with k > 0 degrees of freedom.
  [[nodiscard]] std::expected<double, Error> chi_squared(double k) {
    return gamma(k / 2.0, 2.0);
  }

  /// Student's t with nu > 0 degrees of freedom.
  [[nodiscard]] std::expected<double, Error> student_t(double nu) {
    if (!detail::valid_shape(nu / 2.0))
      return std::unexpected{Error::out_of_range};
    // In log space: for tiny nu the chi-squared value itself underflows to 0.
    const double log_chi = log_gamma_draw(nu / 2.0) + math::log(2.0);
    const double scale = math::exp(detail::mul(-0.5, log_chi - math::log(nu)));
    return detail::mul(normal<double>(), scale);
  }

  /// Fisher-Snedecor F(d1, d2) with positive degrees of freedom (computed in
  /// log space so tiny d1/d2 never yield 0 * inf = NaN).
  [[nodiscard]] std::expected<double, Error> fisher_f(double d1, double d2) {
    if (!detail::valid_shape(d1 / 2.0) || !detail::valid_shape(d2 / 2.0))
      return std::unexpected{Error::out_of_range};
    const double lx = log_gamma_draw(d1 / 2.0) - math::log(d1);
    const double ly = log_gamma_draw(d2 / 2.0) - math::log(d2);
    return math::exp(lx - ly);
  }

  /// Splits `trials` (<= 1e9) into one count per weight; the counts sum to
  /// trials.
  template <std::ranges::input_range W>
    requires std::convertible_to<std::ranges::range_reference_t<W>, double>
  [[nodiscard]] std::expected<std::vector<std::uint64_t>, Error>
  multinomial(std::uint64_t trials, W &&weights) {
    if (trials > 1'000'000'000)
      return std::unexpected{Error::out_of_range};
    std::vector<double> values;
    if constexpr (std::ranges::sized_range<W>)
      values.reserve(static_cast<std::size_t>(std::ranges::size(weights)));
    double total = 0.0;
    double max_w = 0.0;
    for (auto &&w : weights) {
      const auto x = static_cast<double>(w);
      if (!detail::valid_weight(x))
        return std::unexpected{Error::invalid_weight};
      total += x;
      if (x > max_w)
        max_w = x;
      values.push_back(x);
    }
    if (values.empty())
      return std::unexpected{Error::empty_range};
    if (max_w == 0.0)
      return std::unexpected{Error::zero_total_weight};
    // rest[i] = sum of values[i..]: summing from the back keeps tiny tails
    // exact. Near DBL_MAX scale down by max_w (or power of two) so sums cannot
    // overflow.
    if (!std::isfinite(total)) {
      for (double &v : values)
        v /= max_w;
    } else if (total > 0x1p900) {
      for (double &v : values)
        v = detail::mul(v, 0x1p-64);
    }
    std::vector<double> rest(values.size() + 1, 0.0);
    for (std::size_t i = values.size(); i-- > 0;)
      rest[i] = rest[i + 1] + values[i];
    std::vector<std::uint64_t> counts(values.size(), 0);
    for (std::size_t i = 0; i < values.size() && trials != 0; ++i) {
      if (values[i] <= 0.0)
        continue;
      const double p =
          std::min(values[i] / rest[i], 1.0); // 1 for the last positive weight
      const auto taken = binomial(trials, p);
      if (!taken)
        return std::unexpected{taken.error()};
      counts[i] = *taken;
      trials -= *taken;
    }
    return counts;
  }

  /// `parts` non-negative integers that sum to `total`, every such split
  /// equally likely (stat points, loot shares). parts in [1, 2^20], total <=
  /// 2^62.
  [[nodiscard]] std::expected<std::vector<std::uint64_t>, Error>
  composition(std::uint64_t total, std::size_t parts) {
    if (parts == 0 || parts > (1u << 20) || total > (std::uint64_t{1} << 62))
      return std::unexpected{Error::out_of_range};
    // Stars and bars: choose the places of parts - 1 bars.
    const std::uint64_t places = total + (parts - 1);
    std::vector<std::uint64_t> bars;
    if (parts > 1)
      bars = distinct<std::uint64_t>(0, places - 1, parts - 1);
    std::ranges::sort(bars);
    std::vector<std::uint64_t> out;
    out.reserve(parts);
    std::uint64_t next = 0;
    for (const std::uint64_t bar : bars) {
      out.push_back(bar - next);
      next = bar + 1;
    }
    out.push_back(places - next);
    return out;
  }

  /// A permutation of 0..n-1 that leaves no element in place (Secret Santa),
  /// uniform among all of them. Error::out_of_range for n == 1.
  [[nodiscard]] std::expected<std::vector<std::size_t>, Error>
  derangement(std::size_t n) {
    if (n == 1)
      return std::unexpected{Error::out_of_range};
    for (;;) { // about e attempts on average
      auto p = permutation(n);
      bool fixed = false;
      for (std::size_t i = 0; i < n && !fixed; ++i)
        fixed = p[i] == i;
      if (!fixed)
        return p;
    }
  }

  /// A point inside the triangle abc, uniform by area. NaN array (without
  /// drawing) if any vertex coordinate is non-finite.
  template <std::floating_point F = double>
  [[nodiscard]] std::array<F, 2>
  in_triangle(std::array<F, 2> a, std::array<F, 2> b, std::array<F, 2> c) {
    if (!detail::is_finite(a[0]) || !detail::is_finite(a[1]) ||
        !detail::is_finite(b[0]) || !detail::is_finite(b[1]) ||
        !detail::is_finite(c[0]) || !detail::is_finite(c[1])) {
      const F nan = std::numeric_limits<F>::quiet_NaN();
      return {nan, nan};
    }
    F u = unit<F>();
    F v = unit<F>();
    if (u + v > F{1}) { // fold the other half of the parallelogram back
      u = F{1} - u;
      v = F{1} - v;
    }
    const auto mix = [u, v](F pa, F pb, F pc) {
      const F to_b = pb - pa, to_c = pc - pa;
      if (detail::is_finite(to_b) && detail::is_finite(to_c))
        return pa + detail::mul(u, to_b) + detail::mul(v, to_c);
      // Opposite signs near the largest value: the edge itself overflows.
      return detail::mul(F{1} - u - v, pa) + detail::mul(u, pb) +
             detail::mul(v, pc);
    };
    return {mix(a[0], b[0], c[0]), mix(a[1], b[1], c[1])};
  }

  /// Uniform point inside an N-dimensional axis-aligned box [lo, hi) per
  /// axis. Bounds may be given in either order. NaN array if any bound is
  /// non-finite.
  template <std::floating_point F = double, std::size_t N>
  [[nodiscard]] constexpr std::array<F, N> in_box(std::array<F, N> lo,
                                                  std::array<F, N> hi) {
    std::array<F, N> out{};
    for (std::size_t i = 0; i < N; ++i)
      if (!detail::is_finite(lo[i]) || !detail::is_finite(hi[i])) {
        out.fill(std::numeric_limits<F>::quiet_NaN());
        return out;
      }
    for (std::size_t i = 0; i < N; ++i)
      out[i] = real<F>(lo[i], hi[i]);
    return out;
  }

  // ---- directions and rings ----

  /// Uniform by area between two circles, 0 <= inner <= outer.
  template <std::floating_point F = double>
  [[nodiscard]] std::array<F, 2> in_annulus(F inner, F outer) {
    if (!(inner >= F{0} && inner <= outer && detail::is_finite(outer))) {
      const F nan = std::numeric_limits<F>::quiet_NaN();
      return {nan, nan};
    }
    // Relative to outer, so that the squares neither overflow nor underflow.
    const F ratio = outer > F{0} ? inner / outer : F{0};
    const F low = detail::mul(ratio, ratio);
    const F r =
        detail::mul(outer, std::sqrt(low + detail::mul(unit<F>(), F{1} - low)));
    const auto [x, y] = on_circle<F>();
    return {detail::mul(r, x), detail::mul(r, y)};
  }

  /// A unit vector within `half_angle` radians (0..pi) of +z, uniform over the
  /// cap: bullet spread, emitters. pi/2 gives a hemisphere, pi the whole
  /// sphere.
  template <std::floating_point F = double>
  [[nodiscard]] std::array<F, 3> in_cone(F half_angle) {
    if (!(half_angle >= F{0} && half_angle <= std::numbers::pi_v<F>)) {
      const F nan = std::numeric_limits<F>::quiet_NaN();
      return {nan, nan, nan};
    }
    const F half =
        math::sin(half_angle / F{2}); // 1 - cos(a) cancels for small a
    const F drop = detail::mul(
        unit<F>(), detail::mul(F{2}, detail::mul(half, half))); // 1 - z
    const F s = std::sqrt(std::max(F{0}, detail::mul(drop, F{2} - drop)));
    const auto [x, y] = on_circle<F>();
    return {detail::mul(s, x), detail::mul(s, y), F{1} - drop};
  }

  /// Cosine-weighted direction on the hemisphere around +z (diffuse
  /// reflection).
  template <std::floating_point F = double>
  [[nodiscard]] std::array<F, 3> cosine_hemisphere() {
    const F u = unit<F>();
    const F r = std::sqrt(u);
    const auto [x, y] = on_circle<F>();
    return {detail::mul(r, x), detail::mul(r, y), std::sqrt(F{1} - u)};
  }

  /// Successes in `draws` cards taken without replacement from `population`
  /// cards of which `successes` are wanted. population <= 1e7.
  [[nodiscard]] std::expected<std::uint64_t, Error>
  hypergeometric(std::uint64_t population, std::uint64_t successes,
                 std::uint64_t draws) {
    if (population > 10'000'000 || successes > population || draws > population)
      return std::unexpected{Error::out_of_range};
    // Symmetries: take the smaller of draws and the rest, and of successes and
    // the rest; the two may be exchanged, so the loop runs over the smallest of
    // all four.
    const bool other_draws = draws > population / 2;
    const bool other_cards = successes > population / 2;
    const std::uint64_t d = other_draws ? population - draws : draws;
    const std::uint64_t w = other_cards ? population - successes : successes;
    std::uint64_t left = std::min(d, w), wanted = std::max(d, w),
                  cards = population, hits = 0;
    for (; left != 0 && wanted != cards; --left, --cards)
      if (below(cards) < wanted) {
        ++hits;
        --wanted;
      }
    hits += left; // only wanted cards remain
    if (other_cards)
      hits = d - hits;
    return other_draws ? successes - hits : hits;
  }

  // ---- evenly spread points ----

  /// Points in [0, width) x [0, height) no closer than min_distance to each
  /// other (Bridson's Poisson-disk sampling): trees, loot, stars without
  /// clumps. Error::out_of_range for non-positive sizes or more than 2^22 grid
  /// cells.
  [[nodiscard]] std::expected<std::vector<std::array<double, 2>>, Error>
  poisson_disk(double width, double height, double min_distance) {
    if (!detail::positive(width) || !detail::positive(height) ||
        !detail::positive(min_distance))
      return std::unexpected{Error::out_of_range};
    // Work in units of min_distance so radius never overflows for huge
    // min_distance and squared distances never underflow for tiny min_distance.
    const double unit_w = width / min_distance;
    const double unit_h = height / min_distance;
    constexpr double cell = 1.0 / std::numbers::sqrt2;
    const double columns_f = std::max(std::ceil(unit_w / cell), 1.0),
                 rows_f = std::max(std::ceil(unit_h / cell), 1.0);
    if (!(columns_f * rows_f <= 0x1p22))
      return std::unexpected{Error::out_of_range};
    const auto columns = static_cast<std::ptrdiff_t>(columns_f),
               rows = static_cast<std::ptrdiff_t>(rows_f);

    std::vector<std::array<double, 2>> points;
    std::vector<std::size_t> grid(static_cast<std::size_t>(columns * rows)),
        active; // grid: index + 1
    const auto column_of = [&](double x) {
      return std::min(static_cast<std::ptrdiff_t>(x / cell), columns - 1);
    };
    const auto row_of = [&](double y) {
      return std::min(static_cast<std::ptrdiff_t>(y / cell), rows - 1);
    };
    const auto add = [&](double x, double y) {
      points.push_back({x, y});
      active.push_back(points.size() - 1);
      grid[static_cast<std::size_t>(row_of(y) * columns + column_of(x))] =
          points.size();
    };
    const auto is_free = [&](double x, double y) {
      const std::ptrdiff_t cx = column_of(x), cy = row_of(y);
      for (auto j = std::max<std::ptrdiff_t>(cy - 2, 0);
           j <= std::min(cy + 2, rows - 1); ++j)
        for (auto i = std::max<std::ptrdiff_t>(cx - 2, 0);
             i <= std::min(cx + 2, columns - 1); ++i) {
          const std::size_t index =
              grid[static_cast<std::size_t>(j * columns + i)];
          if (index == 0)
            continue;
          const auto &[px, py] = points[index - 1];
          const double ex = px - x, ey = py - y;
          if (detail::mul(ex, ex) + detail::mul(ey, ey) < 1.0)
            return false;
        }
      return true;
    };

    const double first_x = real(0.0, unit_w);
    add(first_x, real(0.0, unit_h));
    while (!active.empty()) {
      const std::size_t slot = below(active.size());
      const auto [ox, oy] = points[active[slot]];
      bool placed = false;
      for (int attempt = 0; attempt < 30 && !placed; ++attempt) {
        const double radius = std::sqrt(real(1.0, 4.0));
        const auto [dx, dy] = on_circle<double>();
        const double x = ox + detail::mul(radius, dx),
                     y = oy + detail::mul(radius, dy);
        if (x >= 0.0 && x < unit_w && y >= 0.0 && y < unit_h &&
            is_free(x, y)) {
          add(x, y);
          placed = true;
        }
      }
      if (!placed) {
        active[slot] = active.back();
        active.pop_back();
      }
    }
    for (auto &pt : points) {
      pt[0] = std::min(detail::mul(pt[0], min_distance),
                       detail::step_down(width, 0.0));
      pt[1] = std::min(detail::mul(pt[1], min_distance),
                       detail::step_down(height, 0.0));
    }
    return points;
  }

  // ---- dice ----

  /// The sum of `count` rolls of a die with `sides` faces (saturates at
  /// INT64_MAX).
  [[nodiscard]] std::int64_t dice(std::uint32_t count, std::uint32_t sides) {
    if (sides == 0)
      return 0;
    if (sides == 1)
      return std::int64_t{count};
    std::int64_t sum = 0;
    for (std::uint32_t i = 0; i < count; ++i) {
      const std::int64_t face = integer<std::int64_t>(1, sides);
      if (face > std::numeric_limits<std::int64_t>::max() - sum)
        return std::numeric_limits<std::int64_t>::max();
      sum += face;
    }
    return sum;
  }

  /// Like dice(), but O(1) for more than 20 dice: a rounded normal
  /// approximation (central limit theorem). Extreme totals are not exact; use
  /// dice() where that matters.
  [[nodiscard]] std::int64_t dice_approx(std::uint32_t count,
                                         std::uint32_t sides) {
    if (count <= 20 || sides <= 1)
      return sides == 1 ? std::int64_t{count} : dice(count, sides);
    const double n = count;
    const double s = sides;
    const double value = std::round(
        normal(detail::mul(n, s + 1) / 2,
               std::sqrt(detail::mul(n, detail::mul(s, s) - 1) / 12)));
    const auto highest = static_cast<std::int64_t>(
        std::min<std::uint64_t>(std::uint64_t{count} * sides,
                                std::numeric_limits<std::int64_t>::max()));
    if (value <= n)
      return count;
    if (value >= static_cast<double>(highest))
      return highest;
    return static_cast<std::int64_t>(value);
  }

  /// Rolls dice from the notation "[N]dM[!][(kh|kl)[K]][(+|-)X]":
  ///   "3d6", "d20", "2d8+3"  - plain rolls with an optional modifier;
  ///   "4d6!"                 - exploding: a maximum is rolled again and added
  ///                            (at most 100 extra rolls per die);
  ///   "2d20kh1", "2d20kl"    - keep the K (default 1) highest / lowest dice.
  /// Spaces and tabs are allowed between tokens. Only kh/kl allocate memory.
  /// Rolls are exact by default. A plain roll (no !, kh, kl) of more than
  /// `approx_above` dice uses dice_approx(): rng.roll("1000000d6", 1000).
  [[nodiscard]] std::expected<std::int64_t, Error>
  roll(std::string_view spec,
       std::uint32_t approx_above = std::numeric_limits<std::uint32_t>::max()) {
    return DiceSpec::parse(spec).transform(
        [&](const DiceSpec &d) { return roll(d, approx_above); });
  }

  /// The same for an already parsed expression: rng.roll("4d6kh3+2"_dice).
  [[nodiscard]] std::int64_t
  roll(const DiceSpec &spec,
       std::uint32_t approx_above = std::numeric_limits<std::uint32_t>::max()) {
    const std::uint32_t count = spec.count(), sides = spec.sides(),
                        keep = spec.keep();
    const bool exploding = spec.exploding();

    const auto one_die = [&] {
      std::int64_t face = integer<std::int64_t>(1, sides);
      std::int64_t total = face;
      for (int extra = 0; exploding && face == sides && extra < 100; ++extra) {
        face = integer<std::int64_t>(1, sides);
        total += face;
      }
      return total;
    };

    if (keep == 0 && !exploding && count > approx_above)
      return dice_approx(count, sides) + spec.modifier();

    std::int64_t sum = 0;
    if (keep != 0) {
      std::vector<std::int64_t> rolls(count);
      std::ranges::generate(rolls, one_die);
      // Only the set of kept dice matters, not their order: O(count) on
      // average.
      const auto kth = rolls.begin() + static_cast<std::ptrdiff_t>(keep);
      if (spec.keep_highest())
        std::ranges::nth_element(rolls, kth, std::ranges::greater{});
      else
        std::ranges::nth_element(rolls, kth);
      for (const std::int64_t value : rolls | std::views::take(keep))
        sum += value;
    } else {
      for (std::uint32_t i = 0; i < count; ++i)
        sum += one_die();
    }
    return sum + spec.modifier();
  }

private:
  /// Logarithm of a Gamma(shape, 1) value (Marsaglia-Tsang). Working with the
  /// logarithm keeps tiny shapes from underflowing to zero.
  [[nodiscard]] double log_gamma_draw(double shape) {
    if (shape > huge_shape)
      return math::log(huge_gamma_draw(shape));
    double boost = 0.0;
    if (shape < 1.0) {
      boost = math::log(1.0 - unit<double>()) / shape;
      shape += 1.0;
    }
    const double d = shape - 1.0 / 3.0;
    const double c = 1.0 / std::sqrt(detail::mul(9.0, d));
    for (;;) {
      const double x = normal<double>();
      double v = 1.0 + detail::mul(c, x);
      if (v <= 0.0)
        continue;
      v = detail::mul(detail::mul(v, v), v);
      const double u = 1.0 - unit<double>();
      if (math::log(u) <
          detail::mul(0.5 * x, x) + detail::mul(d, 1.0 - v + math::log(v)))
        return math::log(detail::mul(d, v)) + boost;
    }
  }

  /// Above this shape Marsaglia-Tsang runs out of double precision, while the
  /// normal limit is already accurate (its skew is below 2e-5).
  static constexpr double huge_shape = 1e10;
  [[nodiscard]] double huge_gamma_draw(double shape) {
    return shape + detail::mul(std::sqrt(shape), normal<double>());
  }

  /// Calls fn for the state itself if it is one integer, else for each of its
  /// words.
  // Smallest keys win; logarithms keep every positive weight in range.
  [[nodiscard]] double gumbel_key(double weight) {
    return math::log(-math::log(detail::open_unit(next_u64()))) -
           math::log(weight);
  }

  // "rnd2:<engine>:" - format with CRC-32 checksum; mismatched version/engine
  // is refused.
  static std::string save_prefix() {
    if constexpr (requires { Engine::name; })
      return std::format("rnd2:{}:", std::string_view{Engine::name});
    else
      return "rnd2:custom:";
  }

#ifdef __cpp_lib_mdspan
  template <std::size_t Dim, class T, class Extents, class Layout,
            class Accessor, class Gen>
  static constexpr void
  fill_mdspan_dim(std::mdspan<T, Extents, Layout, Accessor> tensor,
                  std::array<typename Extents::index_type, Extents::rank()> &idx,
                  const Gen &gen) {
    if constexpr (Dim == Extents::rank()) {
      tensor[idx] = gen();
    } else {
      constexpr std::size_t axis = std::same_as<Layout, std::layout_left>
                                       ? Extents::rank() - 1 - Dim
                                       : Dim;
      for (typename Extents::index_type i = 0; i < tensor.extent(axis); ++i) {
        idx[axis] = i;
        fill_mdspan_dim<Dim + 1>(tensor, idx, gen);
      }
    }
  }
#endif

  template <class State, class Fn>
  static constexpr void for_each_word(State &state, Fn fn) {
    if constexpr (std::integral<State>)
      fn(state);
    else
      for (auto &word : state)
        fn(word);
  }

  /// binomial() for 0 < p <= 0.5: inversion for a small mean, BTRS (Hormann)
  /// above.
  [[nodiscard]] std::uint64_t binomial_small_p(std::uint64_t trials, double p) {
    const double n = static_cast<double>(trials);
    const double odds = p / (1.0 - p);
    if (detail::mul(n, p) < 15.0) {
      const double first = math::exp(detail::mul(n, math::log1p(-p)));
      for (;;) {
        double u = unit<double>();
        double mass = first;
        // The bound only guards against rounding in the far tail.
        for (std::uint64_t k = 0; k <= std::min<std::uint64_t>(trials, 200);
             ++k) {
          if (u < mass)
            return k;
          u -= mass;
          mass = detail::mul(
              mass, detail::mul(odds, static_cast<double>(trials - k)) /
                        static_cast<double>(k + 1));
        }
      }
    }
    using detail::mul;
    const double deviation = std::sqrt(mul(mul(n, p), 1.0 - p));
    const double b = 1.15 + mul(2.53, deviation);
    const double a = -0.0873 + mul(0.0248, b) + mul(0.01, p);
    const double c = mul(n, p) + 0.5;
    const double v_r = 0.92 - 4.2 / b;
    const double alpha = mul(2.83 + 5.1 / b, deviation);
    const double mode = std::floor(mul(n + 1.0, p));
    // The error of Stirling's formula for ln(k!).
    const auto tail = [](double k) {
      const double next = k + 1.0;
      if (k < 10.0)
        return detail::log_factorial(k) -
               (detail::mul(k + 0.5, math::log(next)) - next +
                detail::mul(0.5, math::log(2.0 * std::numbers::pi)));
      const double square = detail::mul(next, next);
      return (1.0 / 12.0 - (1.0 / 360.0 - 1.0 / 1260.0 / square) / square) /
             next;
    };
    for (;;) {
      const double u = detail::open_unit(next_u64()) - 0.5; // never 0 or 1:
      const double v = detail::open_unit(next_u64()); // no x / 0, no log(0)
      const double us = 0.5 - std::fabs(u);
      const double k = std::floor(mul(2.0 * a / us + b, u) + c);
      if (!(k >= 0.0 && k <= n))
        continue;
      if (us >= 0.07 && v <= v_r)
        return static_cast<std::uint64_t>(k);
      const double bound =
          mul(mode + 0.5, math::log((mode + 1.0) / mul(odds, n - mode + 1.0))) +
          mul(n + 1.0, math::log((n - mode + 1.0) / (n - k + 1.0))) +
          mul(k + 0.5, math::log(mul(odds, n - k + 1.0) / (k + 1.0))) +
          tail(mode) + tail(n - mode) - tail(k) - tail(n - k);
      if (math::log(mul(v, alpha) / (a / mul(us, us) + b)) <= bound)
        return static_cast<std::uint64_t>(k);
    }
  }

  /// string_into() without its checks: every byte of `chars` (not empty) is one
  /// symbol.
  constexpr void fill_chars(std::span<char> out, std::string_view chars) {
    const std::uint64_t n = chars.size();
    if (n == 1) {
      std::ranges::fill(out, chars.front());
      return;
    }
    if (std::has_single_bit(n)) {
      const unsigned bits = static_cast<unsigned>(std::countr_zero(n));
      const std::uint64_t mask = n - 1;
      const std::size_t per_draw = 64u / bits;
      char *it = out.data();
      for (std::size_t left = out.size(); left != 0;) {
        std::uint64_t word = next_u64();
        const std::size_t chunk = std::min(left, per_draw);
        for (std::size_t i = 0; i < chunk; ++i) {
          *it++ = chars[static_cast<std::size_t>(word & mask)];
          word >>= bits;
        }
        left -= chunk;
      }
      return;
    }
    // A uniform number in [0, n^per_draw) has per_draw independent base-n
    // digits.
    std::size_t per_draw = 1;
    std::uint64_t range = n;
    while (range <= std::numeric_limits<std::uint64_t>::max() / n) {
      range *= n;
      ++per_draw;
    }
    // Chunked loops avoid a `i % per_draw` division for every character.
    char *it = out.data();
    for (std::size_t left = out.size(); left != 0;) {
      std::uint64_t word = below(range);
      const std::size_t chunk = std::min(left, per_draw);
      for (std::size_t i = 0; i < chunk; ++i) {
        *it++ = chars[static_cast<std::size_t>(word % n)];
        word /= n;
      }
      left -= chunk;
    }
  }

  /// Whether a range length can be handled by the 64-bit bounded generator.
  template <class D> [[nodiscard]] static constexpr bool fits_u64(D n) {
    if constexpr (std::numeric_limits<D>::digits > 64)
      return n <= static_cast<D>(std::numeric_limits<std::uint64_t>::max());
    else
      return true;
  }

  /// Uniform offset in [0, n) of the same type as n; requires 0 < n and
  /// fits_u64(n).
  template <class D> [[nodiscard]] constexpr D random_offset(D n) {
    return static_cast<D>(
        detail::bounded(engine_, static_cast<std::uint64_t>(n)));
  }

  /// Shared validation and index selection for weighted_choice and
  /// weighted_choice_ref.
  template <std::ranges::random_access_range I, std::ranges::input_range W>
  [[nodiscard]] std::expected<std::size_t, Error>
  pick_weighted_item(I &&items, W &&weights) {
    const auto length = std::ranges::distance(items);
    if (!fits_u64(length))
      return std::unexpected{Error::out_of_range};
    const auto item_count = static_cast<std::uint64_t>(length);
    if constexpr (std::ranges::forward_range<W>) {
      const auto summary = detail::summarize_weights(weights);
      if (!summary) {
        if (summary.error() == Error::empty_range && item_count != 0)
          return std::unexpected{Error::size_mismatch};
        if (summary.error() == Error::zero_total_weight &&
            static_cast<std::uint64_t>(std::ranges::distance(weights)) !=
                item_count)
          return std::unexpected{Error::size_mismatch};
        return std::unexpected{summary.error()};
      }
      if (summary->count != item_count)
        return std::unexpected{Error::size_mismatch};
      return pick_weighted(weights, summary->total, summary->scale);
    } else {
      const auto index = WeightedIndex::make(std::forward<W>(weights));
      if (!index)
        return std::unexpected{index.error() == Error::empty_range &&
                                       item_count != 0
                                   ? Error::size_mismatch
                                   : index.error()};
      if (index->size() != item_count)
        return std::unexpected{Error::size_mismatch};
      return (*index)(*this);
    }
  }

  /// Picks an index proportionally to the weights using the precomputed total:
  /// draw a point in [0, total) and subtract weights until it falls inside one.
  /// Zero-weight entries are never returned, even if rounding leaves a
  /// remainder.
  template <std::ranges::forward_range W>
  [[nodiscard]] std::size_t pick_weighted(W &weights, double total,
                                          double weight_scale = 1.0) {
    const double scale = total < 0x1p-900 ? 0x1p900 : 1.0; // see WeightedIndex
    double target = detail::mul(unit<double>(), detail::mul(total, scale));
    std::size_t index = 0;
    std::size_t last_positive = 0;
    for (auto &&w : weights) {
      const auto x =
          weight_scale == 1.0 ? static_cast<double>(w)
                              : static_cast<double>(w) / weight_scale;
      if (x > 0.0) {
        const double scaled = detail::mul(x, scale);
        if (target < scaled)
          return index;
        target -= scaled;
        last_positive = index;
      }
      ++index;
    }
    return last_positive;
  }

  Engine engine_;
};

static_assert(std::uniform_random_bit_generator<Rng<>>);
static_assert(std::uniform_random_bit_generator<Rng<Pcg32>>);
static_assert(serializable_engine<DefaultEngine>);

using DefaultRng = Rng<DefaultEngine>;
/// For passwords, tokens and keys: reads the operating system's generator.
using SecureRng = Rng<SecureEngine>;

/// A thread-local SecureRng (direct OS CSPRNG syscall per draw). Drawing from
/// it THROWS if the system cannot provide random bytes; there is deliberately
/// no weaker fallback (unlike entropy_seed()).
[[nodiscard]] inline SecureRng &secure() {
  static thread_local SecureRng instance;
  return instance;
}

/// A thread-local buffered ChaCha20Rng (fast-key-erasure, fork-safe, wiped on
/// destruction). Much faster than secure() for bulk secrets/tokens.
using Csprng = Rng<ChaCha20Rng>;
[[nodiscard]] inline Csprng &csprng() {
  static thread_local Csprng instance;
  return instance;
}

/// Cryptographic hex token with at least `entropy_bits` bits of entropy
/// (rounds up to whole bytes).
[[nodiscard]] inline std::string token_hex(std::size_t entropy_bits = 256) {
  const std::size_t bytes = entropy_bits / 8 + (entropy_bits % 8 != 0 ? 1 : 0);
  return csprng().hex(bytes);
}

/// Cryptographic URL-safe base64 token with at least `entropy_bits` bits of
/// entropy (6 bits per character, rounded up).
[[nodiscard]] inline std::string
token_base64url(std::size_t entropy_bits = 128) {
  const std::size_t chars = entropy_bits / 6 + (entropy_bits % 6 != 0 ? 1 : 0);
  return csprng().string(chars, charset::base64url);
}

/// Cryptographic bytes drawn from the thread-local ChaCha20Rng CSPRNG.
[[nodiscard]] inline std::vector<std::byte> secure_bytes(std::size_t n) {
  return csprng().bytes(n);
}

/// Cryptographic password drawn from the thread-local ChaCha20Rng CSPRNG.
[[nodiscard]] inline std::expected<std::string, Error>
secure_password(std::size_t length, std::span<const std::string_view> classes) {
  return csprng().password(length, classes);
}
[[nodiscard]] inline std::expected<std::string, Error> secure_password(
    std::size_t length,
    std::initializer_list<std::string_view> classes = {
        charset::lower, charset::upper, charset::digits, charset::symbols}) {
  return csprng().password(length, classes);
}

/// Cryptographic NanoID drawn from the thread-local ChaCha20Rng CSPRNG.
[[nodiscard]] inline std::string secure_nanoid(std::size_t length = 21) {
  return csprng().nanoid(length);
}

/// Cryptographic UUID v4 drawn from the thread-local ChaCha20Rng CSPRNG.
[[nodiscard]] inline Uuid secure_uuid_v4() { return csprng().uuid_v4(); }

/// Cryptographic UUID v7 drawn from the thread-local ChaCha20Rng CSPRNG.
[[nodiscard]] inline Uuid secure_uuid_v7() {
  return UuidV7Generator::once(csprng(), std::chrono::system_clock::now());
}

/// Move-only RAII buffer for sensitive bytes/secrets; always wiped with
/// detail::secure_zero() on destruction or clear().
class SecureBuffer {
public:
  SecureBuffer() = default;
  explicit SecureBuffer(std::size_t n) : data_(n) {}
  SecureBuffer(const SecureBuffer &) = delete;
  SecureBuffer &operator=(const SecureBuffer &) = delete;
  SecureBuffer(SecureBuffer &&other) noexcept : data_{std::move(other.data_)} {}
  SecureBuffer &operator=(SecureBuffer &&other) noexcept {
    if (this != &other) {
      wipe();
      data_ = std::move(other.data_);
    }
    return *this;
  }
  ~SecureBuffer() noexcept { wipe(); }

  [[nodiscard]] static SecureBuffer random(std::size_t n) {
    SecureBuffer buf(n);
    csprng().fill_bytes(buf.span());
    return buf;
  }

  [[nodiscard]] std::span<std::byte> span() noexcept { return data_; }
  [[nodiscard]] std::span<const std::byte> span() const noexcept {
    return data_;
  }
  [[nodiscard]] std::size_t size() const noexcept { return data_.size(); }
  [[nodiscard]] bool empty() const noexcept { return data_.empty(); }
  void clear() noexcept {
    wipe();
    data_.clear();
  }

private:
  void wipe() noexcept {
    if (!data_.empty())
      detail::secure_zero(data_.data(), data_.size());
  }
  std::vector<std::byte> data_;
};

} // namespace rnd

// ----------------------------------------------------- distribution objects --

namespace rnd::detail {

template <std::uniform_random_bit_generator G> struct RefEngine {
  using result_type = typename G::result_type;
  G *g = nullptr;
  static constexpr result_type min() noexcept { return G::min(); }
  static constexpr result_type max() noexcept { return G::max(); }
  constexpr result_type operator()() { return (*g)(); }
};

template <class T> inline constexpr bool is_rnd_rng_v = false;
template <std::uniform_random_bit_generator E>
inline constexpr bool is_rnd_rng_v<Rng<E>> = true;

} // namespace rnd::detail

/// Distributions as values: parameters are checked once in make(), drawing
/// cannot fail. Use rng(d), rng.many(d, n) or d(rng). Accepts both Rng<E>&
/// (preserving internal state such as cached normals) and any
/// std::uniform_random_bit_generator. Write your own the same way.
export namespace rnd::dist {

class Uniform {
public:
  using result_type = double;
  [[nodiscard]] static std::expected<Uniform, Error> make(double lo,
                                                          double hi) {
    if (!(lo <= hi && detail::is_finite(lo) && detail::is_finite(hi)))
      return std::unexpected{Error::out_of_range};
    return Uniform{lo, hi};
  }
  template <std::uniform_random_bit_generator G>
  [[nodiscard]] double operator()(G &rng) const {
    if constexpr (detail::is_rnd_rng_v<std::remove_cvref_t<G>>)
      return rng.real(lo_, hi_);
    else {
      Rng<detail::RefEngine<G>> w{detail::RefEngine<G>{&rng}};
      return w.real(lo_, hi_);
    }
  }
  [[nodiscard]] double lo() const noexcept { return lo_; }
  [[nodiscard]] double hi() const noexcept { return hi_; }
  friend constexpr bool operator==(const Uniform &, const Uniform &) = default;

private:
  Uniform(double lo, double hi) : lo_{lo}, hi_{hi} {}
  double lo_, hi_;
};

class Normal {
public:
  using result_type = double;
  [[nodiscard]] static std::expected<Normal, Error> make(double mean = 0.0,
                                                         double stddev = 1.0) {
    if (!(stddev >= 0.0 && detail::is_finite(stddev) &&
          detail::is_finite(mean)))
      return std::unexpected{Error::out_of_range};
    return Normal{mean, stddev};
  }
  template <std::uniform_random_bit_generator G>
  [[nodiscard]] double operator()(G &rng) const {
    if constexpr (detail::is_rnd_rng_v<std::remove_cvref_t<G>>)
      return rng.normal(mean_, stddev_);
    else {
      Rng<detail::RefEngine<G>> w{detail::RefEngine<G>{&rng}};
      return w.normal(mean_, stddev_);
    }
  }
  [[nodiscard]] double mean() const noexcept { return mean_; }
  [[nodiscard]] double stddev() const noexcept { return stddev_; }
  friend constexpr bool operator==(const Normal &, const Normal &) = default;

private:
  Normal(double mean, double stddev) : mean_{mean}, stddev_{stddev} {}
  double mean_, stddev_;
};

class Exponential {
public:
  using result_type = double;
  [[nodiscard]] static std::expected<Exponential, Error>
  make(double lambda = 1.0) {
    if (!(lambda > 0.0 && detail::is_finite(lambda)))
      return std::unexpected{Error::out_of_range};
    return Exponential{lambda};
  }
  template <std::uniform_random_bit_generator G>
  [[nodiscard]] double operator()(G &rng) const {
    if constexpr (detail::is_rnd_rng_v<std::remove_cvref_t<G>>)
      return rng.exponential(lambda_);
    else {
      Rng<detail::RefEngine<G>> w{detail::RefEngine<G>{&rng}};
      return w.exponential(lambda_);
    }
  }
  [[nodiscard]] double lambda() const noexcept { return lambda_; }
  friend constexpr bool operator==(const Exponential &,
                                   const Exponential &) = default;

private:
  explicit Exponential(double lambda) : lambda_{lambda} {}
  double lambda_;
};

class Poisson {
public:
  using result_type = std::uint64_t;
  [[nodiscard]] static std::expected<Poisson, Error> make(double mean) {
    if (!(mean >= 0.0 && mean <= 1e9))
      return std::unexpected{Error::out_of_range};
    return Poisson{mean};
  }
  template <std::uniform_random_bit_generator G>
  [[nodiscard]] std::uint64_t operator()(G &rng) const {
    if constexpr (detail::is_rnd_rng_v<std::remove_cvref_t<G>>)
      return *rng.poisson(mean_);
    else {
      Rng<detail::RefEngine<G>> w{detail::RefEngine<G>{&rng}};
      return *w.poisson(mean_);
    }
  }
  [[nodiscard]] double mean() const noexcept { return mean_; }
  friend constexpr bool operator==(const Poisson &, const Poisson &) = default;

private:
  explicit Poisson(double mean) : mean_{mean} {}
  double mean_;
};

class Binomial {
public:
  using result_type = std::uint64_t;
  [[nodiscard]] static std::expected<Binomial, Error> make(std::uint64_t trials,
                                                           double p) {
    if (trials > 1'000'000'000 || !(p >= 0.0 && p <= 1.0))
      return std::unexpected{Error::out_of_range};
    return Binomial{trials, p};
  }
  template <std::uniform_random_bit_generator G>
  [[nodiscard]] std::uint64_t operator()(G &rng) const {
    if constexpr (detail::is_rnd_rng_v<std::remove_cvref_t<G>>)
      return *rng.binomial(trials_, p_);
    else {
      Rng<detail::RefEngine<G>> w{detail::RefEngine<G>{&rng}};
      return *w.binomial(trials_, p_);
    }
  }
  [[nodiscard]] std::uint64_t trials() const noexcept { return trials_; }
  [[nodiscard]] double p() const noexcept { return p_; }
  friend constexpr bool operator==(const Binomial &,
                                   const Binomial &) = default;

private:
  Binomial(std::uint64_t trials, double p) : trials_{trials}, p_{p} {}
  std::uint64_t trials_;
  double p_;
};

class Gamma {
public:
  using result_type = double;
  [[nodiscard]] static std::expected<Gamma, Error> make(double shape,
                                                        double scale = 1.0) {
    if (!detail::valid_shape(shape) || !detail::positive(scale))
      return std::unexpected{Error::out_of_range};
    return Gamma{shape, scale};
  }
  template <std::uniform_random_bit_generator G>
  [[nodiscard]] double operator()(G &rng) const {
    if constexpr (detail::is_rnd_rng_v<std::remove_cvref_t<G>>)
      return *rng.gamma(shape_, scale_);
    else {
      Rng<detail::RefEngine<G>> w{detail::RefEngine<G>{&rng}};
      return *w.gamma(shape_, scale_);
    }
  }
  [[nodiscard]] double shape() const noexcept { return shape_; }
  [[nodiscard]] double scale() const noexcept { return scale_; }
  friend constexpr bool operator==(const Gamma &, const Gamma &) = default;

private:
  Gamma(double shape, double scale) : shape_{shape}, scale_{scale} {}
  double shape_, scale_;
};

class Weibull {
public:
  using result_type = double;
  [[nodiscard]] static std::expected<Weibull, Error> make(double shape,
                                                          double scale = 1.0) {
    if (!(shape > 0.0 && detail::is_finite(shape) && scale > 0.0 &&
          detail::is_finite(scale)))
      return std::unexpected{Error::out_of_range};
    return Weibull{shape, scale};
  }
  template <std::uniform_random_bit_generator G>
  [[nodiscard]] double operator()(G &rng) const {
    const double e =
        -math::log(1.0 - detail::to_unit<double>(detail::draw_u64(rng)));
    return e > 0.0 ? detail::mul(scale_, math::exp(math::log(e) / shape_))
                   : 0.0;
  }
  [[nodiscard]] double shape() const noexcept { return shape_; }
  [[nodiscard]] double scale() const noexcept { return scale_; }
  friend constexpr bool operator==(const Weibull &, const Weibull &) = default;

private:
  Weibull(double shape, double scale) : shape_{shape}, scale_{scale} {}
  double shape_, scale_;
};

class Cauchy {
public:
  using result_type = double;
  [[nodiscard]] static std::expected<Cauchy, Error> make(double location = 0.0,
                                                         double scale = 1.0) {
    if (!(scale > 0.0 && detail::is_finite(scale) &&
          detail::is_finite(location)))
      return std::unexpected{Error::out_of_range};
    return Cauchy{location, scale};
  }
  template <std::uniform_random_bit_generator G>
  [[nodiscard]] double operator()(G &rng) const {
    // tan of a uniform angle in (-pi/2, pi/2); the cell midpoint avoids the
    // poles.
    const double u = detail::open_unit(detail::draw_u64(rng));
    const double angle = detail::mul(std::numbers::pi, u - 0.5);
    return location_ + detail::mul(scale_, math::sin(angle) / math::cos(angle));
  }
  [[nodiscard]] double location() const noexcept { return location_; }
  [[nodiscard]] double scale() const noexcept { return scale_; }
  friend constexpr bool operator==(const Cauchy &, const Cauchy &) = default;

private:
  Cauchy(double location, double scale) : location_{location}, scale_{scale} {}
  double location_, scale_;
};

class LogNormal {
public:
  using result_type = double;
  [[nodiscard]] static std::expected<LogNormal, Error>
  make(double mu = 0.0, double sigma = 1.0) {
    if (!(sigma >= 0.0 && detail::is_finite(sigma) && detail::is_finite(mu)))
      return std::unexpected{Error::out_of_range};
    return LogNormal{mu, sigma};
  }
  template <std::uniform_random_bit_generator G>
  [[nodiscard]] double operator()(G &rng) const {
    if constexpr (detail::is_rnd_rng_v<std::remove_cvref_t<G>>)
      return rng.log_normal(mu_, sigma_);
    else {
      Rng<detail::RefEngine<G>> w{detail::RefEngine<G>{&rng}};
      return w.log_normal(mu_, sigma_);
    }
  }
  [[nodiscard]] double mu() const noexcept { return mu_; }
  [[nodiscard]] double sigma() const noexcept { return sigma_; }
  friend constexpr bool operator==(const LogNormal &,
                                   const LogNormal &) = default;

private:
  LogNormal(double mu, double sigma) : mu_{mu}, sigma_{sigma} {}
  double mu_, sigma_;
};

class Beta {
public:
  using result_type = double;
  [[nodiscard]] static std::expected<Beta, Error> make(double a, double b) {
    if (!detail::valid_shape(a) || !detail::valid_shape(b))
      return std::unexpected{Error::out_of_range};
    return Beta{a, b};
  }
  template <std::uniform_random_bit_generator G>
  [[nodiscard]] double operator()(G &rng) const {
    if constexpr (detail::is_rnd_rng_v<std::remove_cvref_t<G>>)
      return *rng.beta(a_, b_);
    else {
      Rng<detail::RefEngine<G>> w{detail::RefEngine<G>{&rng}};
      return *w.beta(a_, b_);
    }
  }
  [[nodiscard]] double a() const noexcept { return a_; }
  [[nodiscard]] double b() const noexcept { return b_; }
  friend constexpr bool operator==(const Beta &, const Beta &) = default;

private:
  Beta(double a, double b) : a_{a}, b_{b} {}
  double a_, b_;
};

class Geometric {
public:
  using result_type = std::uint64_t;
  [[nodiscard]] static std::expected<Geometric, Error> make(double p) {
    if (!(p > 0.0 && p <= 1.0))
      return std::unexpected{Error::out_of_range};
    return Geometric{p};
  }
  template <std::uniform_random_bit_generator G>
  [[nodiscard]] std::uint64_t operator()(G &rng) const {
    if constexpr (detail::is_rnd_rng_v<std::remove_cvref_t<G>>)
      return *rng.geometric(p_);
    else {
      Rng<detail::RefEngine<G>> w{detail::RefEngine<G>{&rng}};
      return *w.geometric(p_);
    }
  }
  [[nodiscard]] double p() const noexcept { return p_; }
  friend constexpr bool operator==(const Geometric &,
                                   const Geometric &) = default;

private:
  explicit Geometric(double p) : p_{p} {}
  double p_;
};

class Bernoulli {
public:
  using result_type = bool;
  [[nodiscard]] static std::expected<Bernoulli, Error> make(double p = 0.5) {
    if (!(p >= 0.0 && p <= 1.0))
      return std::unexpected{Error::out_of_range};
    return Bernoulli{p};
  }
  template <std::uniform_random_bit_generator G>
  [[nodiscard]] bool operator()(G &rng) const {
    if (p_ == 0.0)
      return false;
    if (p_ == 1.0)
      return true;
    return detail::to_unit<double>(detail::draw_u64(rng)) < p_;
  }
  [[nodiscard]] double p() const noexcept { return p_; }
  friend constexpr bool operator==(const Bernoulli &,
                                   const Bernoulli &) = default;

private:
  explicit Bernoulli(double p) : p_{p} {}
  double p_;
};

template <integer_type T> class UniformInt {
public:
  using result_type = T;
  [[nodiscard]] static std::expected<UniformInt, Error> make(T lo, T hi) {
    if (hi < lo)
      return std::unexpected{Error::out_of_range};
    return UniformInt{lo, hi};
  }
  template <std::uniform_random_bit_generator G>
  [[nodiscard]] T operator()(G &rng) const {
    const std::uint64_t span =
        static_cast<std::uint64_t>(hi_) - static_cast<std::uint64_t>(lo_);
    const std::uint64_t offset =
        span == std::numeric_limits<std::uint64_t>::max()
            ? detail::draw_u64(rng)
            : detail::bounded(rng, span + 1);
    return static_cast<T>(static_cast<std::uint64_t>(lo_) + offset);
  }
  [[nodiscard]] T lo() const noexcept { return lo_; }
  [[nodiscard]] T hi() const noexcept { return hi_; }
  friend constexpr bool operator==(const UniformInt &,
                                   const UniformInt &) = default;

private:
  UniformInt(T lo, T hi) : lo_{lo}, hi_{hi} {}
  T lo_, hi_;
};

class NegativeBinomial {
public:
  using result_type = std::uint64_t;
  [[nodiscard]] static std::expected<NegativeBinomial, Error> make(double r,
                                                                   double p) {
    if (!detail::valid_shape(r) || !(p > 0.0 && p <= 1.0))
      return std::unexpected{Error::out_of_range};
    if (p < 1.0 && !detail::positive((1.0 - p) / p))
      return std::unexpected{Error::out_of_range};
    return NegativeBinomial{r, p};
  }
  template <std::uniform_random_bit_generator G>
  [[nodiscard]] std::uint64_t operator()(G &rng) const {
    if constexpr (detail::is_rnd_rng_v<std::remove_cvref_t<G>>)
      return *rng.negative_binomial(r_, p_);
    else {
      Rng<detail::RefEngine<G>> w{detail::RefEngine<G>{&rng}};
      return *w.negative_binomial(r_, p_);
    }
  }
  [[nodiscard]] double r() const noexcept { return r_; }
  [[nodiscard]] double p() const noexcept { return p_; }
  friend constexpr bool operator==(const NegativeBinomial &,
                                   const NegativeBinomial &) = default;

private:
  NegativeBinomial(double r, double p) : r_{r}, p_{p} {}
  double r_, p_;
};

class ChiSquared {
public:
  using result_type = double;
  [[nodiscard]] static std::expected<ChiSquared, Error> make(double k) {
    if (!detail::valid_shape(k / 2.0))
      return std::unexpected{Error::out_of_range};
    return ChiSquared{k};
  }
  template <std::uniform_random_bit_generator G>
  [[nodiscard]] double operator()(G &rng) const {
    if constexpr (detail::is_rnd_rng_v<std::remove_cvref_t<G>>)
      return *rng.chi_squared(k_);
    else {
      Rng<detail::RefEngine<G>> w{detail::RefEngine<G>{&rng}};
      return *w.chi_squared(k_);
    }
  }
  [[nodiscard]] double k() const noexcept { return k_; }
  friend constexpr bool operator==(const ChiSquared &,
                                   const ChiSquared &) = default;

private:
  explicit ChiSquared(double k) : k_{k} {}
  double k_;
};

class StudentT {
public:
  using result_type = double;
  [[nodiscard]] static std::expected<StudentT, Error> make(double nu) {
    if (!detail::valid_shape(nu / 2.0))
      return std::unexpected{Error::out_of_range};
    return StudentT{nu};
  }
  template <std::uniform_random_bit_generator G>
  [[nodiscard]] double operator()(G &rng) const {
    if constexpr (detail::is_rnd_rng_v<std::remove_cvref_t<G>>)
      return *rng.student_t(nu_);
    else {
      Rng<detail::RefEngine<G>> w{detail::RefEngine<G>{&rng}};
      return *w.student_t(nu_);
    }
  }
  [[nodiscard]] double nu() const noexcept { return nu_; }
  friend constexpr bool operator==(const StudentT &,
                                   const StudentT &) = default;

private:
  explicit StudentT(double nu) : nu_{nu} {}
  double nu_;
};

class Zipf {
public:
  using result_type = std::uint64_t;
  [[nodiscard]] static std::expected<Zipf, Error> make(std::uint64_t n,
                                                       double exponent = 1.0) {
    if (n == 0 || n > (std::uint64_t{1} << 52) ||
        !(exponent > 0.0 && exponent <= 100.0))
      return std::unexpected{Error::out_of_range};
    return Zipf{n, exponent};
  }
  template <std::uniform_random_bit_generator G>
  [[nodiscard]] std::uint64_t operator()(G &rng) const {
    if constexpr (detail::is_rnd_rng_v<std::remove_cvref_t<G>>)
      return *rng.zipf(n_, exponent_);
    else {
      Rng<detail::RefEngine<G>> w{detail::RefEngine<G>{&rng}};
      return *w.zipf(n_, exponent_);
    }
  }
  [[nodiscard]] std::uint64_t n() const noexcept { return n_; }
  [[nodiscard]] double exponent() const noexcept { return exponent_; }
  friend constexpr bool operator==(const Zipf &, const Zipf &) = default;

private:
  Zipf(std::uint64_t n, double exponent) : n_{n}, exponent_{exponent} {}
  std::uint64_t n_;
  double exponent_;
};

class Laplace {
public:
  using result_type = double;
  [[nodiscard]] static std::expected<Laplace, Error> make(double location = 0.0,
                                                          double scale = 1.0) {
    if (!detail::is_finite(location) || !detail::positive(scale))
      return std::unexpected{Error::out_of_range};
    return Laplace{location, scale};
  }
  template <std::uniform_random_bit_generator G>
  [[nodiscard]] double operator()(G &rng) const {
    const double u = detail::open_unit(detail::draw_u64(rng)) - 0.5;
    const double step =
        detail::mul(scale_, math::log(1.0 - 2.0 * std::fabs(u)));
    return u < 0.0 ? location_ + step : location_ - step;
  }
  [[nodiscard]] double location() const noexcept { return location_; }
  [[nodiscard]] double scale() const noexcept { return scale_; }
  friend constexpr bool operator==(const Laplace &, const Laplace &) = default;

private:
  Laplace(double location, double scale) : location_{location}, scale_{scale} {}
  double location_, scale_;
};

class Pareto {
public:
  using result_type = double;
  [[nodiscard]] static std::expected<Pareto, Error> make(double scale = 1.0,
                                                         double shape = 1.0) {
    if (!detail::positive(scale) || !detail::positive(shape))
      return std::unexpected{Error::out_of_range};
    return Pareto{scale, shape};
  }
  template <std::uniform_random_bit_generator G>
  [[nodiscard]] double operator()(G &rng) const {
    const double u = 1.0 - detail::to_unit<double>(detail::draw_u64(rng));
    return detail::mul(scale_, math::exp(-math::log(u) / shape_));
  }
  [[nodiscard]] double scale() const noexcept { return scale_; }
  [[nodiscard]] double shape() const noexcept { return shape_; }
  friend constexpr bool operator==(const Pareto &, const Pareto &) = default;

private:
  Pareto(double scale, double shape) : scale_{scale}, shape_{shape} {}
  double scale_, shape_;
};

class Rayleigh {
public:
  using result_type = double;
  [[nodiscard]] static std::expected<Rayleigh, Error> make(double scale = 1.0) {
    if (!detail::positive(scale))
      return std::unexpected{Error::out_of_range};
    return Rayleigh{scale};
  }
  template <std::uniform_random_bit_generator G>
  [[nodiscard]] double operator()(G &rng) const {
    const double u = 1.0 - detail::to_unit<double>(detail::draw_u64(rng));
    return detail::mul(scale_, std::sqrt(0.0 - 2.0 * math::log(u)));
  }
  [[nodiscard]] double scale() const noexcept { return scale_; }
  friend constexpr bool operator==(const Rayleigh &,
                                   const Rayleigh &) = default;

private:
  explicit Rayleigh(double scale) : scale_{scale} {}
  double scale_;
};

class Triangular {
public:
  using result_type = double;
  [[nodiscard]] static std::expected<Triangular, Error>
  make(double lo, double mode, double hi) {
    if (!(lo <= mode && mode <= hi && detail::is_finite(hi - lo)))
      return std::unexpected{Error::out_of_range};
    return Triangular{lo, mode, hi};
  }
  template <std::uniform_random_bit_generator G>
  [[nodiscard]] double operator()(G &rng) const {
    if constexpr (detail::is_rnd_rng_v<std::remove_cvref_t<G>>)
      return *rng.triangular(lo_, mode_, hi_);
    else {
      Rng<detail::RefEngine<G>> w{detail::RefEngine<G>{&rng}};
      return *w.triangular(lo_, mode_, hi_);
    }
  }
  [[nodiscard]] double lo() const noexcept { return lo_; }
  [[nodiscard]] double mode() const noexcept { return mode_; }
  [[nodiscard]] double hi() const noexcept { return hi_; }
  friend constexpr bool operator==(const Triangular &,
                                   const Triangular &) = default;

private:
  Triangular(double lo, double mode, double hi)
      : lo_{lo}, mode_{mode}, hi_{hi} {}
  double lo_, mode_, hi_;
};

/// Normal distribution truncated to [lo, hi] (allows -inf / +inf for
/// one-sided truncation). Uses Robert (1995) shifted-exponential / uniform
/// rejection for fast acceptance across all bounds and far tails.
class TruncatedNormal {
public:
  using result_type = double;
  [[nodiscard]] static std::expected<TruncatedNormal, Error>
  make(double mean, double stddev, double lo, double hi) {
    if (!detail::is_finite(mean) ||
        !(stddev >= 0.0 && detail::is_finite(stddev)) || !(lo <= hi) ||
        (lo == hi && !detail::is_finite(lo)))
      return std::unexpected{Error::out_of_range};
    return TruncatedNormal{mean, stddev, lo, hi};
  }
  template <std::uniform_random_bit_generator G>
  [[nodiscard]] double operator()(G &rng) const {
    if constexpr (detail::is_rnd_rng_v<std::remove_cvref_t<G>>)
      return sample(rng);
    else {
      Rng<detail::RefEngine<G>> w{detail::RefEngine<G>{&rng}};
      return sample(w);
    }
  }
  [[nodiscard]] double mean() const noexcept { return mean_; }
  [[nodiscard]] double stddev() const noexcept { return stddev_; }
  [[nodiscard]] double lo() const noexcept { return lo_; }
  [[nodiscard]] double hi() const noexcept { return hi_; }
  friend constexpr bool operator==(const TruncatedNormal &,
                                   const TruncatedNormal &) = default;

private:
  TruncatedNormal(double mean, double stddev, double lo, double hi)
      : mean_{mean}, stddev_{stddev}, lo_{lo}, hi_{hi} {}

  template <std::uniform_random_bit_generator E>
  double sample(Rng<E> &rng) const {
    if (lo_ == hi_)
      return lo_;
    if (stddev_ == 0.0)
      return std::clamp(mean_, lo_, hi_);
    const double a = (lo_ - mean_) / stddev_;
    const double b = (hi_ - mean_) / stddev_;
    if (a == std::numeric_limits<double>::infinity())
      return lo_;
    if (b == -std::numeric_limits<double>::infinity())
      return hi_;
    if (a == b)
      return lo_;
    const double z = b < 0.0 ? -sample_positive_or_central(rng, -b, -a)
                             : sample_positive_or_central(rng, a, b);
    return std::clamp(mean_ + detail::mul(stddev_, z), lo_, hi_);
  }

  template <std::uniform_random_bit_generator E>
  static double sample_positive_or_central(Rng<E> &rng, double a, double b) {
    constexpr double sqrt_2pi = 2.5066282746310002416;
    if (a <= 0.0) {
      if (b - a >= sqrt_2pi) {
        for (;;) {
          const double z = rng.normal();
          if (z >= a && z <= b)
            return z;
        }
      }
      for (;;) {
        const double z = a + detail::mul(b - a, rng.template unit<double>());
        if (rng.template unit<double>() <= math::exp(detail::mul(-0.5 * z, z)))
          return z;
      }
    }
    const double alpha =
        a > 1e8 ? a : 0.5 * (a + std::sqrt(detail::mul(a, a) + 4.0));
    if (b - a <= 1.0 / alpha) {
      for (;;) {
        const double z = a + detail::mul(b - a, rng.template unit<double>());
        if (z == a)
          return a;
        if (rng.template unit<double>() <=
            math::exp(detail::mul(-0.5 * (z - a), z + a)))
          return z;
      }
    }
    const double inv_alpha = 1.0 / alpha;
    for (;;) {
      const double e =
          detail::mul(0.0 - math::log(1.0 - rng.template unit<double>()),
                      inv_alpha);
      const double z = a + e;
      if (z > b)
        continue;
      const double diff = e - inv_alpha;
      if (rng.template unit<double>() <=
          math::exp(detail::mul(-0.5 * diff, diff)))
        return z;
    }
  }

  double mean_, stddev_, lo_, hi_;
};

/// Log-uniform (reciprocal) distribution on [lo, hi] with 0 < lo <= hi.
class LogUniform {
public:
  using result_type = double;
  [[nodiscard]] static std::expected<LogUniform, Error> make(double lo,
                                                             double hi) {
    if (!detail::positive(lo) || !detail::positive(hi) || !(lo <= hi))
      return std::unexpected{Error::out_of_range};
    return LogUniform{lo, hi};
  }
  template <std::uniform_random_bit_generator G>
  [[nodiscard]] double operator()(G &rng) const {
    if (lo_ == hi_)
      return lo_;
    const double u = detail::to_unit<double>(detail::draw_u64(rng));
    const double llo = math::log(lo_);
    const double lhi = math::log(hi_);
    return std::clamp(math::exp(llo + detail::mul(u, lhi - llo)), lo_, hi_);
  }
  [[nodiscard]] double lo() const noexcept { return lo_; }
  [[nodiscard]] double hi() const noexcept { return hi_; }
  friend constexpr bool operator==(const LogUniform &,
                                   const LogUniform &) = default;

private:
  LogUniform(double lo, double hi) : lo_{lo}, hi_{hi} {}
  double lo_, hi_;
};

/// Von Mises (circular normal) distribution on [-pi, pi) with mean direction
/// `mu` and concentration `kappa >= 0` (Best & Fisher, 1979). kappa == 0 is
/// uniform on [-pi, pi).
class VonMises {
public:
  using result_type = double;
  [[nodiscard]] static std::expected<VonMises, Error> make(double mu,
                                                           double kappa) {
    if (!detail::is_finite(mu) || !detail::valid_weight(kappa))
      return std::unexpected{Error::out_of_range};
    return VonMises{mu, kappa};
  }
  template <std::uniform_random_bit_generator G>
  [[nodiscard]] double operator()(G &rng) const {
    constexpr double pi = std::numbers::pi;
    constexpr double two_pi = 2.0 * std::numbers::pi;
    const auto wrap = [](double angle) noexcept {
      double n = std::floor((angle + pi) / two_pi);
      double r = angle - detail::mul(n, two_pi);
      if (r >= pi)
        r -= two_pi;
      if (r < -pi)
        r += two_pi;
      return r;
    };
    if (kappa_ == 0.0) {
      const double u = detail::to_unit<double>(detail::draw_u64(rng));
      return wrap(detail::mul(two_pi, u) - pi);
    }
    if (kappa_ < 1e-6) {
      // Direct rejection avoids catastrophic cancellation in Best-Fisher rho.
      for (;;) {
        const double u1 = detail::to_unit<double>(detail::draw_u64(rng));
        const double theta = detail::mul(two_pi, u1) - pi;
        const double u2 = detail::open_unit(detail::draw_u64(rng));
        if (u2 <= math::exp(detail::mul(kappa_, math::cos(theta) - 1.0)))
          return wrap(mu_ + theta);
      }
    }
    if (kappa_ > 1e12) {
      // Tight concentration: normal approximation avoids kappa^2 overflow.
      const double inv_sqrt_k = 1.0 / std::sqrt(kappa_);
      double z = 0.0;
      if constexpr (detail::is_rnd_rng_v<std::remove_cvref_t<G>>)
        z = rng.normal();
      else {
        Rng<detail::RefEngine<G>> w{detail::RefEngine<G>{&rng}};
        z = w.normal();
      }
      return wrap(mu_ + detail::mul(z, inv_sqrt_k));
    }
    const double tau =
        kappa_ > 1e8
            ? 1.0 + detail::mul(2.0, kappa_)
            : 1.0 +
                  std::sqrt(1.0 + detail::mul(4.0, detail::mul(kappa_, kappa_)));
    const double rho = (tau - std::sqrt(detail::mul(2.0, tau))) /
                       detail::mul(2.0, kappa_);
    const double r = (1.0 + detail::mul(rho, rho)) / detail::mul(2.0, rho);
    for (;;) {
      const double u1 = detail::to_unit<double>(detail::draw_u64(rng));
      const double z = math::cos(detail::mul(pi, u1));
      const double f = (1.0 + detail::mul(r, z)) / (r + z);
      const double c = detail::mul(kappa_, r - f);
      const double u2 = detail::open_unit(detail::draw_u64(rng));
      if (detail::mul(c, 2.0 - c) - u2 > 0.0 ||
          math::log(c / u2) + 1.0 - c >= 0.0) {
        const double u3 = detail::to_unit<double>(detail::draw_u64(rng));
        const double theta = math::acos(std::clamp(f, -1.0, 1.0));
        return wrap(mu_ + (u3 >= 0.5 ? theta : -theta));
      }
    }
  }
  [[nodiscard]] double mu() const noexcept { return mu_; }
  [[nodiscard]] double kappa() const noexcept { return kappa_; }
  friend constexpr bool operator==(const VonMises &,
                                   const VonMises &) = default;

private:
  static double normalize_angle(double a) noexcept {
    constexpr double two_pi = 2.0 * std::numbers::pi;
    constexpr double pi = std::numbers::pi;
    double r = std::remainder(a, two_pi);
    if (r >= pi)
      r -= two_pi;
    if (r < -pi)
      r += two_pi;
    return r;
  }
  VonMises(double mu, double kappa)
      : mu_{normalize_angle(mu)}, kappa_{kappa} {}
  double mu_, kappa_;
};

/// Weighted mixture of distributions sharing the same result type.
template <class Dist> class Mixture {
public:
  using result_type =
      std::remove_cvref_t<std::invoke_result_t<const Dist &, DefaultRng &>>;

  [[nodiscard]] static std::expected<Mixture, Error>
  make(std::vector<Dist> components, std::vector<double> weights) {
    if (components.empty())
      return std::unexpected{Error::empty_range};
    if (components.size() != weights.size())
      return std::unexpected{Error::size_mismatch};
    auto table = AliasTable::make(weights);
    if (!table)
      return std::unexpected{table.error()};
    return Mixture{std::move(components), *std::move(table)};
  }

  template <class G>
    requires std::invocable<const Dist &, G &>
  [[nodiscard]] result_type operator()(G &rng) const {
    if (components_.empty())
      throw std::logic_error{"rnd: Mixture is empty (moved-from)"};
    return std::invoke(components_[table_(rng)], rng);
  }

  [[nodiscard]] std::size_t size() const noexcept { return components_.size(); }

private:
  Mixture(std::vector<Dist> components, AliasTable table) noexcept
      : components_{std::move(components)}, table_{std::move(table)} {}
  std::vector<Dist> components_;
  AliasTable table_;
};

/// Gumbel (extreme value type I) distribution with location `mu` and scale
/// `beta > 0`.
class Gumbel {
public:
  using result_type = double;
  [[nodiscard]] static std::expected<Gumbel, Error> make(double mu = 0.0,
                                                         double beta = 1.0) {
    if (!detail::is_finite(mu) || !detail::positive(beta))
      return std::unexpected{Error::out_of_range};
    return Gumbel{mu, beta};
  }
  template <std::uniform_random_bit_generator G>
  [[nodiscard]] double operator()(G &rng) const {
    const double u = detail::open_unit(detail::draw_u64(rng));
    return mu_ - detail::mul(beta_, math::log(-math::log(u)));
  }
  [[nodiscard]] double mu() const noexcept { return mu_; }
  [[nodiscard]] double beta() const noexcept { return beta_; }
  friend constexpr bool operator==(const Gumbel &, const Gumbel &) = default;

private:
  Gumbel(double mu, double beta) : mu_{mu}, beta_{beta} {}
  double mu_, beta_;
};

/// Logistic distribution with location `mu` and scale `s > 0`.
class Logistic {
public:
  using result_type = double;
  [[nodiscard]] static std::expected<Logistic, Error> make(double mu = 0.0,
                                                           double s = 1.0) {
    if (!detail::is_finite(mu) || !detail::positive(s))
      return std::unexpected{Error::out_of_range};
    return Logistic{mu, s};
  }
  template <std::uniform_random_bit_generator G>
  [[nodiscard]] double operator()(G &rng) const {
    const double u = detail::open_unit(detail::draw_u64(rng));
    return mu_ + detail::mul(s_, math::log(u / (1.0 - u)));
  }
  [[nodiscard]] double mu() const noexcept { return mu_; }
  [[nodiscard]] double s() const noexcept { return s_; }
  friend constexpr bool operator==(const Logistic &,
                                   const Logistic &) = default;

private:
  Logistic(double mu, double s) : mu_{mu}, s_{s} {}
  double mu_, s_;
};

/// Half-normal distribution |N(0, sigma^2)| with scale `sigma >= 0`.
class HalfNormal {
public:
  using result_type = double;
  [[nodiscard]] static std::expected<HalfNormal, Error>
  make(double sigma = 1.0) {
    if (!(sigma >= 0.0 && detail::is_finite(sigma)))
      return std::unexpected{Error::out_of_range};
    return HalfNormal{sigma};
  }
  template <std::uniform_random_bit_generator G>
  [[nodiscard]] double operator()(G &rng) const {
    if (sigma_ == 0.0)
      return 0.0;
    if constexpr (detail::is_rnd_rng_v<std::remove_cvref_t<G>>)
      return std::fabs(rng.normal(0.0, sigma_));
    else {
      Rng<detail::RefEngine<G>> w{detail::RefEngine<G>{&rng}};
      return std::fabs(w.normal(0.0, sigma_));
    }
  }
  [[nodiscard]] double sigma() const noexcept { return sigma_; }
  friend constexpr bool operator==(const HalfNormal &,
                                   const HalfNormal &) = default;

private:
  explicit HalfNormal(double sigma) : sigma_{sigma} {}
  double sigma_;
};

/// Fisher-Snedecor F(d1, d2) distribution with positive degrees of freedom.
class FisherF {
public:
  using result_type = double;
  [[nodiscard]] static std::expected<FisherF, Error> make(double d1,
                                                          double d2) {
    if (!detail::valid_shape(d1 / 2.0) || !detail::valid_shape(d2 / 2.0))
      return std::unexpected{Error::out_of_range};
    return FisherF{d1, d2};
  }
  template <std::uniform_random_bit_generator G>
  [[nodiscard]] double operator()(G &rng) const {
    if constexpr (detail::is_rnd_rng_v<std::remove_cvref_t<G>>)
      return *rng.fisher_f(d1_, d2_);
    else {
      Rng<detail::RefEngine<G>> w{detail::RefEngine<G>{&rng}};
      return *w.fisher_f(d1_, d2_);
    }
  }
  [[nodiscard]] double d1() const noexcept { return d1_; }
  [[nodiscard]] double d2() const noexcept { return d2_; }
  friend constexpr bool operator==(const FisherF &, const FisherF &) = default;

private:
  FisherF(double d1, double d2) : d1_{d1}, d2_{d2} {}
  double d1_, d2_;
};

/// Categorical distribution over 0..k-1 backed by an O(1) AliasTable.
class Categorical {
public:
  using result_type = std::size_t;
  [[nodiscard]] static std::expected<Categorical, Error>
  make(std::span<const double> weights) {
    auto table = AliasTable::make(weights);
    if (!table)
      return std::unexpected{table.error()};
    return Categorical{*std::move(table)};
  }
  [[nodiscard]] static std::expected<Categorical, Error>
  make(std::initializer_list<double> weights) {
    return make(std::span{weights.begin(), weights.size()});
  }
  template <std::uniform_random_bit_generator G>
  [[nodiscard]] std::size_t operator()(G &rng) const {
    return table_(rng);
  }
  [[nodiscard]] std::size_t size() const noexcept { return table_.size(); }
  [[nodiscard]] bool empty() const noexcept { return table_.empty(); }

private:
  explicit Categorical(AliasTable table) noexcept : table_{std::move(table)} {}
  AliasTable table_;
};

/// Dirichlet distribution over the probability simplex.
class Dirichlet {
public:
  using result_type = std::vector<double>;
  [[nodiscard]] static std::expected<Dirichlet, Error>
  make(std::span<const double> alpha) {
    if (alpha.empty())
      return std::unexpected{Error::empty_range};
    for (const double a : alpha)
      if (!detail::valid_shape(a))
        return std::unexpected{Error::out_of_range};
    return Dirichlet{std::vector<double>(alpha.begin(), alpha.end())};
  }
  template <std::uniform_random_bit_generator G>
  [[nodiscard]] std::vector<double> operator()(G &rng) const {
    if constexpr (detail::is_rnd_rng_v<std::remove_cvref_t<G>>)
      return *rng.dirichlet(alpha_);
    else {
      Rng<detail::RefEngine<G>> w{detail::RefEngine<G>{&rng}};
      return *w.dirichlet(alpha_);
    }
  }
  [[nodiscard]] std::span<const double> alpha() const noexcept {
    return alpha_;
  }
  friend bool operator==(const Dirichlet &, const Dirichlet &) = default;

private:
  explicit Dirichlet(std::vector<double> alpha) : alpha_{std::move(alpha)} {}
  std::vector<double> alpha_;
};

} // namespace rnd::dist

namespace rnd::detail {

// Process-wide seed shared by all thread-local generators (see
// seed_all_threads).
struct SharedSeed {
  u64 master = 0;            // guarded by shared_seed_mutex()
  u64 next_stream = 0;       // guarded by shared_seed_mutex()
  std::atomic<u64> epoch{0}; // 0 means seed_all_threads was never called
};

inline SharedSeed &shared_seed() noexcept {
  static SharedSeed shared;
  return shared;
}

// State of the calling thread's global generator (lazily initialized so
// seed() / seed_all_threads() on a fresh thread do not call entropy_seed()).
struct ThreadState {
  std::optional<rnd::DefaultRng> rng;
  std::uint64_t seen_epoch = 0;
  std::uint64_t seen_fork =
      global_fork_epoch.load(std::memory_order_relaxed);
  std::size_t scopes =
      0; // live ScopedStream objects: they defer process-wide reseeds
  bool user_seeded = false; // a seed chosen by the program survives fork()
};

inline ThreadState &thread_state() noexcept {
  static_cast<void>(ensure_atfork_registered());
  static thread_local ThreadState state;
  return state;
}

} // namespace rnd::detail

export namespace rnd {

// ------------------------------------------------------------ global generator
// --

/// After fork() the child gets a fresh seed, unless the program chose the seed
/// itself (seed, seed_all_threads). Your own Rng objects are copied by fork()
/// as they are. A thread-local generator. It is seeded from entropy on first
/// use, unless seed_all_threads() was called. A pending process-wide seed is
/// applied by the next call of global(), so do not keep the reference across
/// seed_all_threads().
[[nodiscard]] inline DefaultRng &global() noexcept {
  auto &state = detail::thread_state();
  auto &shared = detail::shared_seed();
  if (state.scopes == 0 &&
      shared.epoch.load(std::memory_order_relaxed) != state.seen_epoch) {
    const std::scoped_lock lock{detail::shared_seed_mutex()};
    state.seen_epoch = shared.epoch.load(std::memory_order_relaxed);
    state.rng.emplace(stream_seed(shared.master, shared.next_stream++));
    state.user_seeded = true;
  }
  const std::uint64_t fork_now =
      detail::global_fork_epoch.load(std::memory_order_relaxed);
  if (state.seen_fork != fork_now && state.scopes == 0) {
    state.seen_fork = fork_now;
    if (!state.user_seeded)
      state.rng.emplace(entropy_seed());
  }
  if (!state.rng)
    state.rng.emplace(entropy_seed());
  return *state.rng;
}

/// Reseeds the generators of ALL threads. The caller gets stream 0 (or, if
/// inside a ScopedStream, the update is deferred until the scope exits); other
/// threads get subsequent streams in the order of their next use of global().
inline void seed_all_threads(std::uint64_t s) {
  auto &state = detail::thread_state(); // constructed before taking the lock
  auto &shared = detail::shared_seed();
  const std::scoped_lock lock{detail::shared_seed_mutex()};
  shared.master = s;
  if (state.scopes == 0) {
    // Stream 0 is claimed under the same lock that publishes the new seed.
    shared.next_stream = 1;
    state.rng.emplace(stream_seed(s, 0));
    state.user_seeded = true;
    state.seen_epoch = shared.epoch.fetch_add(1, std::memory_order_release) + 1;
    state.seen_fork =
        detail::global_fork_epoch.load(std::memory_order_relaxed);
  } else {
    // Inside a ScopedStream: leave the scope intact and let global() pick up
    // the new epoch once all scopes exit.
    shared.next_stream = 0;
    shared.epoch.fetch_add(1, std::memory_order_release);
  }
}

/// Makes global() (and every free function) of the current thread use the
/// stream stream_seed(master, task_id) until the end of the scope. Results then
/// depend on the task, not on the thread that runs it or the order of thread
/// creation, so they are reproducible with thread pools and job systems. Scopes
/// nest.
class [[nodiscard]] ScopedStream {
public:
  ScopedStream(std::uint64_t master, std::uint64_t task_id) noexcept
      : previous_{detail::thread_state().rng},
        previous_user_seeded_{detail::thread_state().user_seeded} {
    auto &state = detail::thread_state();
    ++state.scopes;
    state.rng.emplace(stream_seed(master, task_id));
  }
  ~ScopedStream() {
    auto &state = detail::thread_state();
    state.rng = previous_;
    state.user_seeded =
        previous_user_seeded_; // a seed() inside the scope ends with it
    --state.scopes;
  }
  ScopedStream(const ScopedStream &) = delete;
  ScopedStream &operator=(const ScopedStream &) = delete;

private:
  std::optional<DefaultRng> previous_;
  bool previous_user_seeded_;
};

} // namespace rnd

namespace rnd::detail {
// Replaces the thread's generator without claiming a stream number first
// (global() would do that after seed_all_threads and shift the streams of other
// threads).
inline void set_thread_rng(const DefaultRng &rng) noexcept {
  auto &state = thread_state();
  state.rng.emplace(rng);
  state.user_seeded = true;
  // Inside a ScopedStream the previous generator comes back, still to be
  // reseeded.
  if (state.scopes == 0) {
    state.seen_fork = global_fork_epoch.load(std::memory_order_relaxed);
    state.seen_epoch = shared_seed().epoch.load(std::memory_order_relaxed);
  }
}
} // namespace rnd::detail

export namespace rnd {

/// Reseeds the generator of the CURRENT thread only.
inline void seed(std::uint64_t s) { detail::set_thread_rng(DefaultRng(s)); }
inline void seed(std::string_view s) {
  detail::set_thread_rng(DefaultRng(seed_from(s)));
}
template <seed_sequence S> void seed(S &seq) {
  detail::set_thread_rng(DefaultRng(seq));
}

// ------------------------------------------------------ free-function wrappers
// -- All of them use global(), which is predictable: for passwords, tokens and
// keys (including strings, bytes and UUIDs used as secrets) use rnd::secure().

template <integer_type T> [[nodiscard]] T integer(T lo, T hi) {
  return global().integer(lo, hi);
}

template <integer_type T> [[nodiscard]] T below(T n) {
  return global().below(n);
}

template <std::floating_point F> [[nodiscard]] F real(F lo, F hi) {
  return global().real(lo, hi);
}

template <std::floating_point F = double> [[nodiscard]] F unit() {
  return global().unit<F>();
}

template <std::floating_point F = double>
[[nodiscard]] F normal(F mean = 0, F stddev = 1) {
  return global().normal<F>(mean, stddev);
}

} // namespace rnd

namespace rnd::detail {
struct GlobalSource { // stands for global() inside the lazy streams
  using result_type = std::uint64_t;
  static constexpr result_type min() noexcept { return 0; }
  static constexpr result_type max() noexcept {
    return std::numeric_limits<result_type>::max();
  }
  result_type operator()() const { return rnd::global().next_u64(); }
  template <integer_type T> T integer(T lo, T hi) const {
    return rnd::global().integer(lo, hi);
  }
  template <std::floating_point F> F real(F lo, F hi) const {
    return rnd::global().real(lo, hi);
  }
  template <std::floating_point F> F normal(F mean, F stddev) const {
    return rnd::global().normal<F>(mean, stddev);
  }
};
inline GlobalSource global_source; // no state
} // namespace rnd::detail

export namespace rnd {

/// Infinite streams over global(), looked up for every value, so that
/// seed_all_threads() and the reseed after fork() reach them.
template <integer_type T> [[nodiscard]] auto integers(T lo, T hi) {
  using Stream = IntegerStream<detail::GlobalSource, T>;
  return GenerateView<Stream>{Stream{&detail::global_source, lo, hi}};
}

template <std::floating_point F> [[nodiscard]] auto reals(F lo, F hi) {
  using Stream = RealStream<detail::GlobalSource, F>;
  return GenerateView<Stream>{Stream{&detail::global_source, lo, hi}};
}

/// for (double x : rnd::normals(0.0, 1.0) | std::views::take(10))
template <std::floating_point F = double>
[[nodiscard]] auto normals(F mean = 0, F stddev = 1) {
  using Stream = NormalStream<detail::GlobalSource, F>;
  return GenerateView<Stream>{Stream{&detail::global_source, mean, stddev}};
}

template <std::floating_point F = double>
[[nodiscard]] F exponential(F lambda = 1) {
  return global().exponential<F>(lambda);
}

[[nodiscard]] inline bool coin() { return global().coin(); }
[[nodiscard]] inline bool chance(double p) { return global().chance(p); }
[[nodiscard]] inline bool one_in(std::uint64_t n) { return global().one_in(n); }

template <std::ranges::input_range R> [[nodiscard]] auto choice(R &&r) {
  return global().choice(std::forward<R>(r));
}

/// Reference to a random element without copying it (lvalue or borrowed ranges
/// only).
template <std::ranges::random_access_range R>
  requires std::ranges::sized_range<R> &&
           std::is_lvalue_reference_v<std::ranges::range_reference_t<R>> &&
           std::ranges::borrowed_range<R>
[[nodiscard]] auto choice_ref(R &&r) {
  return global().choice_ref(std::forward<R>(r));
}

template <std::ranges::random_access_range R>
  requires std::ranges::borrowed_range<R> &&
           std::permutable<std::ranges::iterator_t<R>>
auto shuffle(R &&r) {
  return global().shuffle(std::forward<R>(r));
}

template <std::ranges::input_range R>
[[nodiscard]] auto sample(R &&r, std::size_t k) {
  return global().sample(std::forward<R>(r), k);
}

template <integer_type T>
[[nodiscard]] std::vector<T> distinct(T lo, T hi, std::size_t count) {
  return global().distinct(lo, hi, count);
}

[[nodiscard]] inline std::vector<std::size_t> permutation(std::size_t n) {
  return global().permutation(n);
}

template <std::ranges::random_access_range I, std::ranges::input_range W>
  requires std::ranges::sized_range<I> &&
           std::convertible_to<std::ranges::range_reference_t<W>, double>
[[nodiscard]] auto weighted_choice(I &&items, W &&weights) {
  return global().weighted_choice(std::forward<I>(items),
                                  std::forward<W>(weights));
}
template <std::ranges::random_access_range I, std::ranges::input_range W>
  requires std::ranges::sized_range<I> &&
           std::is_lvalue_reference_v<std::ranges::range_reference_t<I>> &&
           std::ranges::borrowed_range<I> &&
           std::convertible_to<std::ranges::range_reference_t<W>, double>
[[nodiscard]] auto weighted_choice_ref(I &&items, W &&weights) {
  return global().weighted_choice_ref(std::forward<I>(items),
                                      std::forward<W>(weights));
}
template <std::floating_point F = double, std::size_t N>
[[nodiscard]] std::array<F, N> in_box(std::array<F, N> lo,
                                      std::array<F, N> hi) {
  return global().in_box<F, N>(lo, hi);
}

[[nodiscard]] inline std::vector<std::byte> bytes(std::size_t n) {
  return global().bytes(n);
}
inline void fill_bytes(std::span<std::byte> out) { global().fill_bytes(out); }

[[nodiscard]] inline std::int64_t dice_approx(std::uint32_t count,
                                              std::uint32_t sides) {
  return global().dice_approx(count, sides);
}

template <std::ranges::input_range R, std::ranges::random_access_range Out>
  requires requires(DefaultRng &rng, R &&in, Out &&out) {
    rng.sample_into(std::forward<R>(in), std::forward<Out>(out));
  }
std::size_t sample_into(R &&in, Out &&out) {
  return global().sample_into(std::forward<R>(in), std::forward<Out>(out));
}

[[nodiscard]] inline std::expected<std::string, Error>
password(std::size_t length, std::span<const std::string_view> classes) {
  return csprng().password(length, classes);
}
[[nodiscard]] inline std::expected<std::string, Error> password(
    std::size_t length,
    std::initializer_list<std::string_view> classes = {
        charset::lower, charset::upper, charset::digits, charset::symbols}) {
  return csprng().password(length, classes);
}
[[nodiscard]] inline std::string
string(std::size_t length, std::string_view chars = charset::alnum) {
  return global().string(length, chars);
}

[[nodiscard]] inline std::string hex(std::size_t byte_count) {
  return global().hex(byte_count);
}
[[nodiscard]] inline std::expected<void, Error>
string_into(std::span<char> out, std::string_view chars = charset::alnum) {
  return global().string_into(out, chars);
}
inline void hex_into(std::span<char> out) { global().hex_into(out); }
[[nodiscard]] inline Uuid uuid_v4() { return global().uuid_v4(); }
/// Current time, strictly increasing within the calling thread. After fork()
/// draws fresh entropy so parent and child cannot collide even when global()
/// was explicitly seeded.
[[nodiscard]] inline Uuid uuid_v7() {
  static_cast<void>(detail::ensure_atfork_registered());
  static thread_local UuidV7Generator generator;
  static thread_local std::uint64_t seen_fork =
      detail::global_fork_epoch.load(std::memory_order_relaxed);
  static thread_local bool forked = false;
  const std::uint64_t fork_now =
      detail::global_fork_epoch.load(std::memory_order_relaxed);
  if (seen_fork != fork_now) {
    seen_fork = fork_now;
    forked = true;
    generator.after_fork();
  }
  if (forked)
    return generator(csprng());
  return generator(global());
}
template <class Duration>
[[nodiscard]] inline Uuid uuid_v7(std::chrono::sys_time<Duration> time) {
  return global().uuid_v7(time);
}
template <integer_type T> [[nodiscard]] inline T any() {
  return global().any<T>();
}
[[nodiscard]] inline auto distinct_indices(std::uint64_t n,
                                           std::size_t reserve_hint = 0) {
  return GenerateView<DistinctStream<detail::GlobalSource>>{
      DistinctStream<detail::GlobalSource>{&detail::global_source, n,
                                           reserve_hint}};
}
template <class Duration>
[[nodiscard]] inline std::string ulid(std::chrono::sys_time<Duration> time) {
  return global().ulid(time);
}
[[nodiscard]] inline Ulid ulid_monotonic() {
  static_cast<void>(detail::ensure_atfork_registered());
  static thread_local UlidGenerator generator;
  static thread_local std::uint64_t seen_fork =
      detail::global_fork_epoch.load(std::memory_order_relaxed);
  static thread_local bool forked = false;
  const std::uint64_t fork_now =
      detail::global_fork_epoch.load(std::memory_order_relaxed);
  if (seen_fork != fork_now) {
    seen_fork = fork_now;
    forked = true;
    generator.after_fork();
  }
  if (forked)
    return generator(csprng());
  return generator(global());
}

[[nodiscard]] inline std::int64_t dice(std::uint32_t count,
                                       std::uint32_t sides) {
  return global().dice(count, sides);
}
[[nodiscard]] inline std::expected<std::int64_t, Error>
roll(std::string_view spec,
     std::uint32_t approx_above = std::numeric_limits<std::uint32_t>::max()) {
  return global().roll(spec, approx_above);
}
[[nodiscard]] inline std::int64_t
roll(const DiceSpec &spec,
     std::uint32_t approx_above = std::numeric_limits<std::uint32_t>::max()) {
  return global().roll(spec, approx_above);
}

template <std::floating_point F = double>
[[nodiscard]] F log_normal(F mu = 0, F sigma = 1) {
  return global().log_normal<F>(mu, sigma);
}
[[nodiscard]] inline std::expected<double, Error>
triangular(double lo, double mode, double hi) {
  return global().triangular(lo, mode, hi);
}
[[nodiscard]] inline std::expected<std::uint64_t, Error> geometric(double p) {
  return global().geometric(p);
}
[[nodiscard]] inline std::expected<double, Error> gamma(double shape,
                                                        double scale = 1.0) {
  return global().gamma(shape, scale);
}
[[nodiscard]] inline std::expected<double, Error> beta(double a, double b) {
  return global().beta(a, b);
}

template <std::ranges::random_access_range I, std::ranges::input_range W>
  requires std::ranges::sized_range<I> &&
           std::convertible_to<std::ranges::range_reference_t<W>, double>
[[nodiscard]] auto weighted_sample(I &&items, W &&weights, std::size_t k) {
  return global().weighted_sample(std::forward<I>(items),
                                  std::forward<W>(weights), k);
}

[[nodiscard]] inline std::expected<std::uint64_t, Error> poisson(double mean) {
  return global().poisson(mean);
}
[[nodiscard]] inline std::expected<std::vector<std::array<double, 2>>, Error>
poisson_disk(double width, double height, double min_distance) {
  return global().poisson_disk(width, height, min_distance);
}
template <std::ranges::random_access_range R>
  requires std::ranges::borrowed_range<R> &&
           std::permutable<std::ranges::iterator_t<R>>
auto partial_shuffle(R &&r, std::size_t k) {
  return global().partial_shuffle(std::forward<R>(r), k);
}

[[nodiscard]] inline std::expected<std::uint64_t, Error>
negative_binomial(double r, double p) {
  return global().negative_binomial(r, p);
}
[[nodiscard]] inline std::expected<double, Error> chi_squared(double k) {
  return global().chi_squared(k);
}
[[nodiscard]] inline std::expected<double, Error> student_t(double nu) {
  return global().student_t(nu);
}
template <std::ranges::input_range W>
  requires std::convertible_to<std::ranges::range_reference_t<W>, double>
[[nodiscard]] auto multinomial(std::uint64_t trials, W &&weights) {
  return global().multinomial(trials, std::forward<W>(weights));
}
[[nodiscard]] inline std::expected<std::vector<std::uint64_t>, Error>
composition(std::uint64_t total, std::size_t parts) {
  return global().composition(total, parts);
}
[[nodiscard]] inline std::expected<std::vector<std::size_t>, Error>
derangement(std::size_t n) {
  return global().derangement(n);
}
template <std::floating_point F = double>
[[nodiscard]] std::array<F, 2>
in_triangle(std::array<F, 2> a, std::array<F, 2> b, std::array<F, 2> c) {
  return global().in_triangle<F>(a, b, c);
}
[[nodiscard]] inline std::string nanoid(std::size_t length = 21) {
  return global().nanoid(length);
}
[[nodiscard]] inline std::string ulid() { return global().ulid(); }

[[nodiscard]] inline std::expected<std::uint64_t, Error>
binomial(std::uint64_t trials, double p) {
  return global().binomial(trials, p);
}
[[nodiscard]] inline std::expected<std::uint64_t, Error>
zipf(std::uint64_t n, double exponent = 1.0) {
  return global().zipf(n, exponent);
}
template <std::ranges::input_range W>
  requires std::convertible_to<std::ranges::range_reference_t<W>, double>
[[nodiscard]] auto dirichlet(W &&alphas) {
  return global().dirichlet(std::forward<W>(alphas));
}

// ------------------------------------------------------------ random by
// address -- No state and no order of calls: the same address always gives the
// same values.

/// 64 well-mixed bits for a seed and any number of integer coordinates.
///     rnd::hash_at(world_seed, chunk_x, chunk_y)
template <integer_type... C>
  requires(sizeof...(C) > 0) // without one the seed would come back unmixed
[[nodiscard]] constexpr std::uint64_t hash_at(std::uint64_t seed,
                                              C... coords) noexcept {
  ((seed = stream_seed(seed, static_cast<std::uint64_t>(coords))), ...);
  return seed;
}

/// A whole generator for one address, with every distribution of Rng:
///     auto r = rnd::rng_at(world_seed, x, y); r.chance(0.1); r.integer(1, 6);
template <integer_type... C>
  requires(sizeof...(C) > 0)
[[nodiscard]] constexpr Rng<SplitMix64> rng_at(std::uint64_t seed,
                                               C... coords) noexcept {
  return Rng<SplitMix64>{hash_at(seed, coords...)};
}

// ------------------------------------------------------------------ more noise
// --

/// Value noise in [-1, 1]: cheaper and blockier than Perlin noise.
struct ValueNoise2Fn {
  template <std::floating_point F = double>
  [[nodiscard]] constexpr F operator()(F x, F y,
                                       std::uint64_t seed = 0) const noexcept {
    if (!detail::noise_domain(x) || !detail::noise_domain(y))
      return detail::noise_invalid<F>(x, y);
    const std::int64_t x0 = detail::floor_int(x), y0 = detail::floor_int(y);
    const F u = detail::fade(x - static_cast<F>(x0)),
            v = detail::fade(y - static_cast<F>(y0));
    const std::uint64_t key = stream_seed(seed, 0x7A1);
    const auto corner = [&](int i, int j) {
      return F{2} * detail::to_unit<F>(hash_at(key, x0 + i, y0 + j)) - F{1};
    };
    return detail::lerp_fast(detail::lerp_fast(corner(0, 0), corner(1, 0), u),
                             detail::lerp_fast(corner(0, 1), corner(1, 1), u),
                             v);
  }
};
inline constexpr ValueNoise2Fn value_noise_2d{};

/// Perlin noise that repeats every (period_x, period_y) units: seamless
/// textures and wrapping maps. Periods are >= 1; otherwise the result is NaN.
template <std::floating_point F = double>
[[nodiscard]] constexpr F tileable_noise_2d(F x, F y, std::int64_t period_x,
                                            std::int64_t period_y,
                                            std::uint64_t seed = 0) noexcept {
  if (period_x < 1 || period_y < 1)
    return std::numeric_limits<F>::quiet_NaN();
  if (!detail::noise_domain(x) || !detail::noise_domain(y))
    return detail::noise_invalid<F>(x, y);
  const std::int64_t x0 = detail::floor_int(x), y0 = detail::floor_int(y);
  const F fx = x - static_cast<F>(x0), fy = y - static_cast<F>(y0);
  const auto wrap = [](std::int64_t v, std::int64_t period) {
    const std::int64_t m = v % period;
    return m < 0 ? m + period : m;
  };
  return detail::perlin_cell(fx, fy, [&](int i, int j) {
    return detail::gradient_dot(seed, wrap(x0 + i, period_x),
                                wrap(y0 + j, period_y), fx - static_cast<F>(i),
                                fy - static_cast<F>(j));
  });
}

template <std::floating_point F> struct Cellular {
  F f1; ///< distance to the nearest feature point
  F f2; ///< distance to the second nearest; f2 - f1 draws cell borders
  std::uint64_t id; ///< identifies the nearest cell: colour, biome, region
};

/// Voronoi / cellular noise with one feature point per unit cell. Its points
/// differ from those of value noise. Invalid coordinates give NaN distances.
template <std::floating_point F = double>
[[nodiscard]] Cellular<F> cellular_noise_2d(F x, F y,
                                            std::uint64_t seed = 0) noexcept {
  if (!detail::noise_domain(x) || !detail::noise_domain(y)) {
    const F nan = std::numeric_limits<F>::quiet_NaN();
    return {nan, nan, 0};
  }
  const std::int64_t x0 = detail::floor_int(x), y0 = detail::floor_int(y);
  const F fx = x - static_cast<F>(x0), fy = y - static_cast<F>(y0);
  const std::uint64_t key = stream_seed(seed, 0xCE11);
  F best = 64, second = 64;
  std::uint64_t id = 0;
  for (int j = -2; j <= 2; ++j)
    for (int i = -2; i <= 2; ++i) {
      const std::uint64_t cell = hash_at(key, x0 + i, y0 + j);
      const F dx = static_cast<F>(i) + detail::to_unit<F>(cell) - fx;
      const F dy =
          static_cast<F>(j) + detail::to_unit<F>(stream_seed(cell, 1)) - fy;
      const F d = detail::mul(dx, dx) + detail::mul(dy, dy);
      if (d < best) {
        second = best;
        best = d;
        id = cell;
      } else if (d < second) {
        second = d;
      }
    }
  return {std::sqrt(best), std::sqrt(second), id};
}

// ------------------------------------------------------ low-discrepancy points
// -- Sample positions that cover an area more evenly than random ones.

/// Term `index` of the Halton (van der Corput) sequence in [0, 1); base >= 2.
/// Use bases 2 and 3 for 2D points.
[[nodiscard]] constexpr double halton(std::uint64_t index,
                                      std::uint32_t base) noexcept {
  if (base < 2)
    return std::numeric_limits<double>::quiet_NaN();
  double result = 0.0, digit = 1.0;
  for (; index != 0; index /= base) {
    digit /= base;
    result += detail::mul(digit, static_cast<double>(index % base));
  }
  return std::min(result, 0x1.fffffffffffffp-1);
}

/// Point `index` of the R2 sequence (M. Roberts) in [0, 1)^2, in exact fixed
/// point.
[[nodiscard]] constexpr std::array<double, 2>
r2_point(std::uint64_t index) noexcept {
  constexpr std::uint64_t half = std::uint64_t{1} << 63;
  return {detail::to_unit<double>(half + index * 0xC13F'A9A9'02A6'328Full),
          detail::to_unit<double>(half + index * 0x91E1'0DA5'C79E'7B1Dull)};
}

// ------------------------------------------------------ new free-function
// forms --

template <std::floating_point F = double>
[[nodiscard]] std::array<F, 2> in_annulus(F inner, F outer) {
  return global().in_annulus<F>(inner, outer);
}
template <std::floating_point F = double>
[[nodiscard]] std::array<F, 3> in_cone(F half_angle) {
  return global().in_cone<F>(half_angle);
}
template <std::floating_point F = double>
[[nodiscard]] std::array<F, 3> cosine_hemisphere() {
  return global().cosine_hemisphere<F>();
}
[[nodiscard]] inline std::expected<std::uint64_t, Error>
hypergeometric(std::uint64_t population, std::uint64_t successes,
               std::uint64_t draws) {
  return global().hypergeometric(population, successes, draws);
}

// ------------------------------------------- free forms of the remaining
// methods --

template <std::floating_point F = double>
[[nodiscard]] std::array<F, 2> on_circle() {
  return global().on_circle<F>();
}
template <std::floating_point F = double>
[[nodiscard]] std::array<F, 2> in_disk(F radius = 1) {
  return global().in_disk<F>(radius);
}
template <std::floating_point F = double>
[[nodiscard]] std::array<F, 3> on_sphere() {
  return global().on_sphere<F>();
}
template <std::floating_point F = double>
[[nodiscard]] std::array<F, 3> in_ball(F radius = 1) {
  return global().in_ball<F>(radius);
}
template <std::floating_point F = double>
[[nodiscard]] std::array<F, 4> rotation() {
  return global().rotation<F>();
}
template <std::ranges::random_access_range R>
  requires std::ranges::sized_range<R>
[[nodiscard]] auto choices(R &&r, std::size_t k) {
  return global().choices(std::forward<R>(r), k);
}
template <std::ranges::input_range W>
  requires std::convertible_to<std::ranges::range_reference_t<W>, double>
[[nodiscard]] auto weighted_index(W &&weights) {
  return global().weighted_index(std::forward<W>(weights));
}
template <class E>
  requires std::is_enum_v<E>
[[nodiscard]] E contiguous_enumerator(E lo, E hi) {
  return global().contiguous_enumerator(lo, hi);
}
template <class E>
  requires std::is_enum_v<E>
[[nodiscard]] std::expected<E, Error>
enumerator(std::initializer_list<E> values) {
  return global().enumerator(values);
}
template <class R1, class P1, class R2, class P2>
  requires(
      integer_type<typename std::common_type_t<
          std::chrono::duration<R1, P1>, std::chrono::duration<R2, P2>>::rep> ||
      std::floating_point<typename std::common_type_t<
          std::chrono::duration<R1, P1>, std::chrono::duration<R2, P2>>::rep>)
[[nodiscard]] auto duration(std::chrono::duration<R1, P1> lo,
                            std::chrono::duration<R2, P2> hi) {
  return global().duration(lo, hi);
}
template <std::size_t N> [[nodiscard]] std::bitset<N> bits() {
  return global().bits<N>();
}

} // namespace rnd

// ---------------------------------------------------------------- parallel
// work --

namespace rnd::detail {

// Work is split into fixed chunks, each with its own stream, so results do not
// depend on the number of threads or on scheduling.
inline constexpr std::uint64_t chunk_size = 4096;

[[nodiscard]] constexpr std::uint64_t
chunk_count(std::uint64_t items) noexcept {
  return items / chunk_size + (items % chunk_size != 0 ? 1 : 0);
}

// Calls body(chunk) for every chunk, on up to `threads` threads (0: all cores).
// The first exception thrown by body is rethrown after all threads have
// stopped.
template <class Body>
void run_chunks(std::uint64_t chunks, unsigned threads, const Body &body) {
  if (chunks == 0)
    return;
  if (threads == 0)
    threads = std::max(1u, std::thread::hardware_concurrency());
  threads = std::min(threads, 1024u);
  if (chunks <= 1 || threads == 1) {
    for (std::uint64_t chunk = 0; chunk < chunks; ++chunk)
      body(chunk);
    return;
  }
  std::atomic<std::uint64_t> next{0};
  std::atomic<bool> failed{false};
  std::exception_ptr error;
  std::mutex error_mutex;
  const auto work = [&]() noexcept {
    try {
      while (!failed.load(std::memory_order_relaxed)) {
        const std::uint64_t chunk =
            next.fetch_add(1, std::memory_order_relaxed);
        if (chunk >= chunks)
          break;
        body(chunk);
      }
    } catch (...) {
      const std::scoped_lock lock{error_mutex};
      if (!error)
        error = std::current_exception();
      failed = true;
    }
  };
  {
    std::vector<std::jthread> pool;
    const std::uint64_t extra = std::min<std::uint64_t>(threads, chunks) - 1;
    pool.reserve(static_cast<std::size_t>(extra));
    try {
      for (std::uint64_t i = 0; i < extra; ++i)
        pool.emplace_back(work);
    } catch (const std::system_error &) {
      // The system is out of threads: those already running are enough.
    } catch (...) {
      failed.store(true, std::memory_order_relaxed);
      throw;
    }
    work(); // the calling thread helps
  }
  if (error)
    std::rethrow_exception(error);
}

} // namespace rnd::detail

export namespace rnd {

/// Fills `out` with fn(rng), in parallel. The result depends only on the seed
/// and fn, never on the thread count. fn is called from several threads at
/// once, so it must be callable as const (a mutable lambda or a std::
/// distribution is rejected).
///     std::vector<double> v(10'000'000);
///     rnd::parallel_generate(v, 42, [](auto& r) { return r.normal(); });
template <std::ranges::random_access_range R, class Fn>
  requires std::ranges::sized_range<R> &&
           std::is_lvalue_reference_v<
               std::ranges::range_reference_t<R>> // not vector<bool>: bits race
           && std::invocable<const Fn &, DefaultRng &> &&
           std::assignable_from<std::ranges::range_reference_t<R>,
                                std::invoke_result_t<const Fn &, DefaultRng &>>
void parallel_generate(R &&out, std::uint64_t seed_value, const Fn &fn,
                       unsigned threads = 0) {
  const auto size = static_cast<std::uint64_t>(std::ranges::size(out));
  const auto first = std::ranges::begin(out);
  detail::run_chunks(
      detail::chunk_count(size), threads, [&](std::uint64_t chunk) {
        DefaultRng rng{stream_seed(seed_value, chunk)};
        const std::uint64_t begin = chunk * detail::chunk_size;
        const std::uint64_t end = std::min(begin + detail::chunk_size, size);
        for (std::uint64_t i = begin; i < end; ++i)
          first[static_cast<std::ranges::range_difference_t<R>>(i)] =
              std::invoke(fn, rng);
      });
}

/// Result of a Monte Carlo run.
struct Estimate {
  double mean = 0.0;
  double variance = 0.0; ///< sample variance of one trial
  double standard_error =
      0.0; ///< of the mean: about 95 % of runs fall within 2 of these
  std::uint64_t trials = 0;
};

/// Runs fn(rng) `trials` times in parallel and summarizes the results (bool
/// counts as 0 or 1, so the mean is then a probability). Reproducible on any
/// thread count. fn is called from several threads at once, so it must be
/// callable as const.
///     auto e = rnd::simulate(1'000'000, 7, [](auto& r) { return r.dice(3, 6)
///     >= 15; });
template <class Fn>
  requires std::invocable<const Fn &, DefaultRng &> &&
           std::convertible_to<std::invoke_result_t<const Fn &, DefaultRng &>,
                               double>
[[nodiscard]] Estimate simulate(std::uint64_t trials, std::uint64_t seed_value,
                                const Fn &fn, unsigned threads = 0) {
  struct Part {
    std::uint64_t count = 0;
    double mean = 0.0, m2 = 0.0;
  };
  constexpr std::uint64_t batch =
      4096; // chunks: memory does not grow with trials
  const std::uint64_t chunks = detail::chunk_count(trials);
  std::vector<Part> parts(static_cast<std::size_t>(std::min(chunks, batch)));
  Part total; // merged in chunk order, so rounding is the same on every run
  for (std::uint64_t first = 0; first < chunks; first += batch) {
    const std::uint64_t count = std::min(batch, chunks - first);
    detail::run_chunks(count, threads, [&](std::uint64_t slot) {
      const std::uint64_t chunk = first + slot;
      DefaultRng rng{stream_seed(seed_value, chunk)};
      const std::uint64_t n =
          std::min(detail::chunk_size, trials - chunk * detail::chunk_size);
      Part part; // local: neighbouring elements of parts share cache lines
      for (std::uint64_t i = 0; i < n; ++i) { // Welford's update
        const auto x = static_cast<double>(std::invoke(fn, rng));
        ++part.count;
        const double delta = x - part.mean;
        part.mean += delta / static_cast<double>(part.count);
        part.m2 += detail::mul(delta, x - part.mean);
      }
      parts[static_cast<std::size_t>(slot)] = part;
    });
    for (const Part &p :
         std::span{parts}.first(static_cast<std::size_t>(count))) {
      if (total.count == 0) {
        total = p;
        continue;
      }
      const std::uint64_t n = total.count + p.count;
      const double tc = static_cast<double>(total.count);
      const double pc = static_cast<double>(p.count);
      const double nd = static_cast<double>(n);
      const double delta = p.mean - total.mean;
      total.mean += detail::mul(delta, pc / nd);
      total.m2 += p.m2 + detail::mul(detail::mul(delta, delta),
                                     detail::mul(tc, pc) / nd);
      total.count = n;
    }
  }
  Estimate result{total.mean, 0.0, 0.0, trials};
  if (trials > 1) {
    const double nd = static_cast<double>(total.count);
    result.variance = total.m2 / static_cast<double>(total.count - 1);
    result.standard_error = std::sqrt(result.variance / nd);
  }
  return result;
}

// ------------------------------------------------------------------ stream set
// --

/// All the random streams of a game or simulation under one master seed. Each
/// name gets its own independent stream, so drawing loot never changes what the
/// AI does. save() / load() store every stream with a CRC-32 checksum for save
/// games and replays.
///     rnd::StreamSet random{world_seed};
///     random["loot"].chance(0.1);
///     random["ai"].integer(0, 3);
/// Not thread-safe.
template <std::uniform_random_bit_generator Engine = DefaultEngine>
  requires std::constructible_from<Engine, std::uint64_t>
class BasicStreamSet {
public:
  using rng_type = Rng<Engine>;
  using engine_type = Engine;

  explicit BasicStreamSet(std::uint64_t master) noexcept : master_{master} {}

  /// The stream of that name, created on first use. The reference stays valid.
  [[nodiscard]] rng_type &operator[](std::string_view name) {
    if (const auto found = streams_.find(name); found != streams_.end())
      return found->second;
    return streams_
        .emplace(std::string{name},
                 rng_type{stream_seed(master_, seed_from(name))})
        .first->second;
  }

  /// Pointer to an existing stream, or nullptr if not yet created.
  [[nodiscard]] rng_type *find(std::string_view name) noexcept {
    const auto found = streams_.find(name);
    return found == streams_.end() ? nullptr : &found->second;
  }
  [[nodiscard]] const rng_type *find(std::string_view name) const noexcept {
    const auto found = streams_.find(name);
    return found == streams_.end() ? nullptr : &found->second;
  }

  /// Reference to an existing stream, or std::out_of_range if absent.
  [[nodiscard]] rng_type &at(std::string_view name) {
    if (auto *p = find(name))
      return *p;
    throw std::out_of_range{"rnd::BasicStreamSet::at: unknown stream"};
  }
  [[nodiscard]] const rng_type &at(std::string_view name) const {
    if (const auto *p = find(name))
      return *p;
    throw std::out_of_range{"rnd::BasicStreamSet::at: unknown stream"};
  }

  [[nodiscard]] bool contains(std::string_view name) const noexcept {
    return streams_.contains(name);
  }
  bool erase(std::string_view name) noexcept {
    const auto found = streams_.find(name);
    if (found == streams_.end())
      return false;
    streams_.erase(found);
    return true;
  }

  [[nodiscard]] std::uint64_t master() const noexcept { return master_; }
  [[nodiscard]] std::size_t size() const noexcept { return streams_.size(); }
  [[nodiscard]] bool empty() const noexcept { return streams_.empty(); }
  [[nodiscard]] std::vector<std::string> names() const {
    std::vector<std::string> out;
    out.reserve(streams_.size());
    for (const auto &[name, _] : streams_)
      out.push_back(name);
    return out;
  }
  void clear() noexcept { streams_.clear(); }

  [[nodiscard]] auto begin() noexcept { return streams_.begin(); }
  [[nodiscard]] auto end() noexcept { return streams_.end(); }
  [[nodiscard]] auto begin() const noexcept { return streams_.begin(); }
  [[nodiscard]] auto end() const noexcept { return streams_.end(); }
  [[nodiscard]] auto cbegin() const noexcept { return streams_.cbegin(); }
  [[nodiscard]] auto cend() const noexcept { return streams_.cend(); }

  friend bool operator==(const BasicStreamSet &a,
                         const BasicStreamSet &b) = default;

  /// Text form: "rnd2:<master>", then ";<name length>:<name><state>" per
  /// stream, then ":<crc32>".
  [[nodiscard]] std::string save() const
    requires(detail::word_serializable<Engine> && !rng_type::is_secure)
  {
    std::string out = std::format("rnd2:{:016x}", master_);
    for (const auto &[name, rng] : streams_)
      out += std::format(";{}:{}{}", name.size(), name, rng.save());
    const std::uint32_t sum = detail::crc32(out);
    out += std::format(":{:08x}", sum);
    return out;
  }

  [[nodiscard]] static std::expected<BasicStreamSet, Error>
  load(std::string_view text, std::size_t max_streams = 1'000'000)
    requires(detail::word_serializable<Engine> && !rng_type::is_secure)
  {
    const auto fail = [] { return std::unexpected{Error::parse_error}; };
    if (!text.starts_with("rnd2:") || text.size() < 30)
      return fail();
    // Trailing ":<8 hex crc32>".
    if (text[text.size() - 9] != ':')
      return fail();
    std::uint32_t stored_crc = 0;
    for (const char c : text.substr(text.size() - 8)) {
      const int digit = detail::hex_value(c);
      if (digit < 0)
        return fail();
      stored_crc = (stored_crc << 4) | static_cast<std::uint32_t>(digit);
    }
    const std::string_view payload = text.substr(0, text.size() - 9);
    if (stored_crc != detail::crc32(payload))
      return std::unexpected{Error::invalid_state};
    text = payload;

    const std::size_t state_length =
        rng_type{std::uint64_t{0}}.save().size(); // fixed per engine
    if (text.size() < 21)
      return fail();
    std::uint64_t master = 0;
    for (const char c : text.substr(5, 16)) {
      const int digit = detail::hex_value(c);
      if (digit < 0)
        return fail();
      master = (master << 4) | static_cast<std::uint64_t>(digit);
    }
    BasicStreamSet set{master};
    text.remove_prefix(21);
    while (!text.empty()) {
      if (text.front() != ';')
        return fail();
      text.remove_prefix(1);
      std::size_t length = 0, digits = 0;
      while (digits < text.size() && text[digits] >= '0' &&
             text[digits] <= '9') {
        if (digits == 1 && length == 0)
          return fail(); // save() writes no leading zeros
        const auto digit = static_cast<std::size_t>(text[digits++] - '0');
        if (digit > text.size() || length > (text.size() - digit) / 10)
          return fail(); // before the multiplication can wrap
        length = length * 10 + digit;
      }
      if (digits == 0 || digits == text.size() || text[digits] != ':')
        return fail();
      text.remove_prefix(digits + 1);
      if (text.size() < state_length || length > text.size() - state_length)
        return fail();
      rng_type rng{std::uint64_t{0}};
      if (const auto loaded = rng.load(text.substr(length, state_length));
          !loaded)
        return std::unexpected{loaded.error()};
      if (set.streams_.size() >= max_streams)
        return std::unexpected{Error::out_of_range};
      if (!set.streams_.emplace(std::string{text.substr(0, length)}, rng)
               .second)
        return fail();
      text.remove_prefix(length + state_length);
    }
    return set;
  }

private:
  std::uint64_t master_;
  std::map<std::string, rng_type, std::less<>> streams_;
};

using StreamSet = BasicStreamSet<DefaultEngine>;

// ------------------------------------------------------------- dice
// expressions --

/// Exact probabilities of every total of a dice expression.
struct DiceOdds {
  std::int64_t lowest = 0;
  std::vector<double>
      probability; ///< probability[i] belongs to the total lowest + i

  // Moves are spelled with swap: GCC 15 fails to emit the vector's move
  // constructor for an implicit one imported from a module (link error).
  DiceOdds() = default;
  DiceOdds(std::int64_t low, std::vector<double> &&table) noexcept
      : lowest{low} {
    probability.swap(table);
  }
  DiceOdds(const DiceOdds &) = default;
  DiceOdds(DiceOdds &&other) noexcept : lowest{other.lowest} {
    probability.swap(other.probability);
  }
  DiceOdds &operator=(DiceOdds other) noexcept {
    lowest = other.lowest;
    probability.swap(other.probability);
    return *this;
  }

  /// The largest total (saturates at INT64_MAX); `lowest` for an empty table.
  [[nodiscard]] std::int64_t highest() const noexcept {
    if (probability.empty())
      return lowest;
    const auto span = static_cast<std::uint64_t>(probability.size() - 1);
    constexpr auto top = std::numeric_limits<std::int64_t>::max();
    if (span >
        static_cast<std::uint64_t>(top) - static_cast<std::uint64_t>(lowest))
      return top;
    return lowest + static_cast<std::int64_t>(span);
  }
  [[nodiscard]] double exactly(std::int64_t total) const noexcept {
    if (total < lowest)
      return 0.0;
    const auto index =
        static_cast<std::uint64_t>(total) - static_cast<std::uint64_t>(lowest);
    return index < probability.size()
               ? probability[static_cast<std::size_t>(index)]
               : 0.0;
  }
  [[nodiscard]] double at_least(std::int64_t total) const noexcept {
    std::size_t first = 0;
    if (total > lowest) {
      const auto index = static_cast<std::uint64_t>(total) -
                         static_cast<std::uint64_t>(lowest);
      if (index >= probability.size())
        return 0.0;
      first = static_cast<std::size_t>(index);
    }
    double sum = 0.0; // added from the far end: small terms first
    for (std::size_t i = probability.size(); i-- > first;)
      sum += probability[i];
    return std::min(sum, 1.0);
  }
  [[nodiscard]] double mean() const noexcept {
    double sum = 0.0;
    for (std::size_t i = 0; i < probability.size(); ++i)
      sum += detail::mul(probability[i],
                         static_cast<double>(lowest) + static_cast<double>(i));
    return sum;
  }
};

/// A sum of dice terms and constants: "2d6+1d8-1d4+3", "4d6kh3+2". Up to 32
/// terms.
class DiceExpression {
public:
  [[nodiscard]] static std::expected<DiceExpression, Error>
  parse(std::string_view text) {
    const auto trim = [](std::string_view &s) noexcept {
      while (!s.empty() && (s.front() == ' ' || s.front() == '\t'))
        s.remove_prefix(1);
      while (!s.empty() && (s.back() == ' ' || s.back() == '\t'))
        s.remove_suffix(1);
    };
    DiceExpression out;
    int sign = 1;
    trim(text);
    if (!text.empty() && (text.front() == '+' || text.front() == '-')) {
      sign = text.front() == '-' ? -1 : 1;
      text.remove_prefix(1);
      trim(text);
      if (text.empty())
        return std::unexpected{Error::parse_error};
    }
    for (std::size_t terms = 1;; ++terms) {
      if (terms > 32)
        return std::unexpected{Error::out_of_range};
      const std::size_t end = text.find_first_of("+-");
      std::string_view term = text.substr(0, end);
      trim(term);
      if (term.empty())
        return std::unexpected{Error::parse_error};
      if (term.find_first_of("dD") != std::string_view::npos) {
        const auto spec = DiceSpec::parse(term);
        if (!spec)
          return std::unexpected{spec.error()};
        out.dice_.push_back({*spec, sign});
      } else {
        std::int64_t value = 0;
        for (const char c : term) {
          if (c < '0' || c > '9')
            return std::unexpected{Error::parse_error};
          value = value * 10 + (c - '0');
          if (value > 1'000'000'000)
            return std::unexpected{Error::out_of_range};
        }
        out.constant_ += sign * value;
      }
      if (end == std::string_view::npos)
        return out;
      sign = text[end] == '-' ? -1 : 1;
      text.remove_prefix(end + 1);
    }
  }

  /// Canonical string form (round-trips through DiceExpression::parse()).
  [[nodiscard]] std::string to_string() const {
    std::string out;
    for (const auto &[spec, sign] : dice_) {
      if (out.empty()) {
        if (sign < 0)
          out += '-';
      } else {
        out += sign < 0 ? '-' : '+';
      }
      out += spec.to_string();
    }
    std::int64_t rem = constant_;
    if (out.empty() && rem == 0) {
      out += '0';
    } else {
      constexpr std::int64_t chunk_max = 1'000'000'000;
      while (rem != 0) {
        const std::int64_t part =
            rem > chunk_max ? chunk_max : (rem < -chunk_max ? -chunk_max : rem);
        if (out.empty())
          out += std::format("{}", part);
        else
          out += std::format("{:+}", part);
        rem -= part;
      }
    }
    return out;
  }

  template <std::uniform_random_bit_generator Engine>
  [[nodiscard]] std::int64_t roll(Rng<Engine> &rng) const {
    std::int64_t total = constant_;
    for (const auto &[spec, sign] : dice_) { // saturates, like Rng::dice()
      const std::int64_t delta = sign * rng.roll(spec);
      if (delta > 0 && total > std::numeric_limits<std::int64_t>::max() - delta)
        total = std::numeric_limits<std::int64_t>::max();
      else if (delta < 0 &&
               total < std::numeric_limits<std::int64_t>::min() - delta)
        total = std::numeric_limits<std::int64_t>::min();
      else
        total += delta;
    }
    return total;
  }
  [[nodiscard]] std::int64_t roll() const { return roll(global()); }

  /// Exact odds (keep-highest/lowest too). Error::out_of_range for exploding
  /// dice (use simulate()) and for expressions too large to tabulate.
  [[nodiscard]] std::expected<DiceOdds, Error> odds() const {
    constexpr std::uint64_t work_limit = 100'000'000;
    std::uint64_t width = 1, work = 0;
    std::int64_t lowest = constant_;
    for (const auto &[spec, sign] : dice_) {
      if (spec.exploding() || spec.sides() > 100'000)
        return std::unexpected{Error::out_of_range};
      if (spec.sides() ==
          1) { // a constant: shifts the total, the table is unchanged
        lowest +=
            sign * std::int64_t{spec.keep() != 0 ? spec.keep() : spec.count()};
        continue;
      }
      if (spec.keep() != 0 && spec.keep() < spec.count()) {
        const std::uint64_t n = spec.count(), k = spec.keep(),
                            faces = spec.sides();
        if (n > 1000 || k * faces > 100'000)
          return std::unexpected{Error::out_of_range};
        const std::uint64_t sums = k * (faces - 1) + 1;
        work += faces * k * n * (k * faces); // keep_table
        work += width * sums;                // convolution
        width += sums - 1;
        if (work > work_limit || width > 1'000'000)
          return std::unexpected{Error::out_of_range};
        const auto kept = static_cast<std::int64_t>(k);
        lowest += sign > 0 ? kept : -kept * std::int64_t{spec.sides()};
        continue;
      }
      for (std::uint32_t i = 0; i < spec.count(); ++i) {
        work += width * spec.sides();
        width += spec.sides() - 1;
        if (work > work_limit || width > 1'000'000)
          return std::unexpected{Error::out_of_range};
      }
      const std::int64_t count = spec.count();
      lowest += sign > 0 ? count : -count * std::int64_t{spec.sides()};
    }
    // Every die is a uniform 0..sides-1 on top of the lowest total (also when
    // subtracted: the distribution is symmetric).
    std::vector<double> table{1.0};
    for (const auto &[spec, sign] : dice_) {
      if (spec.sides() == 1)
        continue;
      if (spec.keep() != 0 && spec.keep() < spec.count()) {
        std::vector<double> term =
            keep_table(spec.count(), spec.keep(), spec.sides());
        // The table is for keep-highest; keep-lowest and subtraction mirror it.
        if (spec.keep_highest() != (sign > 0))
          std::ranges::reverse(term);
        std::vector<double> next(table.size() + term.size() - 1, 0.0);
        for (std::size_t a = 0; a < table.size(); ++a)
          for (std::size_t b = 0; b < term.size(); ++b)
            next[a + b] += detail::mul(table[a], term[b]);
        table.swap(next);
        continue;
      }
      const double share = 1.0 / spec.sides();
      for (std::uint32_t i = 0; i < spec.count(); ++i) {
        std::vector<double> next(table.size() + spec.sides() - 1, 0.0);
        for (std::size_t a = 0; a < table.size(); ++a) {
          const double p = detail::mul(table[a], share);
          for (std::uint32_t face = 0; face < spec.sides(); ++face)
            next[a + face] += p;
        }
        table = std::move(next);
      }
    }
    return std::expected<DiceOdds, Error>{std::in_place, lowest,
                                          std::move(table)};
  }

private:
  struct Term {
    DiceSpec spec;
    int sign;
  };
  DiceExpression() = default;

  // Probabilities of the sum of the `keep` highest of `count` dice, from total
  // `keep`. Faces are handed out from the top; the sum is final once `keep`
  // dice are placed.
  static std::vector<double> keep_table(std::uint32_t count, std::uint32_t keep,
                                        std::uint32_t sides) {
    const std::size_t width = std::size_t{keep} * sides + 1;
    std::vector<double> state(keep * width, 0.0), next(keep * width, 0.0),
        done(width, 0.0);
    std::vector<double> rest(std::size_t{count} + 1);
    state[0] = 1.0;
    const double share = 1.0 / sides;
    for (std::uint32_t face = sides; face > 0; --face) {
      const double lower = static_cast<double>(face - 1) / sides;
      rest[0] = 1.0; // rest[m]: m dice all show less than this face
      for (std::size_t m = 1; m <= count; ++m)
        rest[m] = detail::mul(rest[m - 1], lower);
      std::ranges::fill(next, 0.0);
      for (std::uint32_t placed = 0; placed < keep; ++placed)
        for (std::size_t sum = 0; sum < width; ++sum) {
          const double p = state[placed * width + sum];
          if (p == 0.0)
            continue;
          const std::uint32_t left = count - placed;
          double ways = 1.0; // C(left, c) / sides^c
          for (std::uint32_t c = 0; c <= left; ++c) {
            if (c != 0)
              ways = detail::mul(
                  ways,
                  detail::mul(static_cast<double>(left - c + 1) / c, share));
            if (placed + c >= keep)
              done[sum + std::size_t{keep - placed} * face] +=
                  detail::mul(p, detail::mul(ways, rest[left - c]));
            else
              next[(placed + c) * width + sum + std::size_t{c} * face] +=
                  detail::mul(p, ways);
          }
        }
      state.swap(next);
    }
    done.erase(done.begin(), done.begin() + static_cast<std::ptrdiff_t>(keep));
    return done;
  }

  std::vector<Term> dice_;
  std::int64_t constant_ = 0;
};

// ------------------------------------------------------------------- 3D noise
// -- Each kind of noise hashes the lattice with its own tag, so layers built
// from one seed are independent.

/// Value noise in [-1, 1] in three dimensions.
struct ValueNoise3Fn {
  template <std::floating_point F = double>
  [[nodiscard]] constexpr F operator()(F x, F y, F z,
                                       std::uint64_t seed = 0) const noexcept {
    if (!detail::noise_domain(x) || !detail::noise_domain(y) ||
        !detail::noise_domain(z))
      return detail::noise_invalid<F>(x, y, z);
    const std::int64_t x0 = detail::floor_int(x), y0 = detail::floor_int(y),
                       z0 = detail::floor_int(z);
    const F u = detail::fade(x - static_cast<F>(x0)),
            v = detail::fade(y - static_cast<F>(y0));
    const F w = detail::fade(z - static_cast<F>(z0));
    const std::uint64_t key = stream_seed(seed, 0x7A1);
    const auto corner = [&](int i, int j, int k) {
      return F{2} * detail::to_unit<F>(hash_at(key, x0 + i, y0 + j, z0 + k)) -
             F{1};
    };
    const auto face = [&](int k) {
      return detail::lerp_fast(
          detail::lerp_fast(corner(0, 0, k), corner(1, 0, k), u),
          detail::lerp_fast(corner(0, 1, k), corner(1, 1, k), u), v);
    };
    return detail::lerp_fast(face(0), face(1), w);
  }
};
inline constexpr ValueNoise3Fn value_noise_3d{};

/// Perlin noise that repeats every (period_x, period_y, period_z) units. With
/// time as z it gives a seamlessly looping animation. Periods are >= 1,
/// otherwise NaN.
template <std::floating_point F = double>
[[nodiscard]] constexpr F
tileable_noise_3d(F x, F y, F z, std::int64_t period_x, std::int64_t period_y,
                  std::int64_t period_z, std::uint64_t seed = 0) noexcept {
  if (period_x < 1 || period_y < 1 || period_z < 1)
    return std::numeric_limits<F>::quiet_NaN();
  if (!detail::noise_domain(x) || !detail::noise_domain(y) ||
      !detail::noise_domain(z))
    return detail::noise_invalid<F>(x, y, z);
  const std::int64_t x0 = detail::floor_int(x), y0 = detail::floor_int(y),
                     z0 = detail::floor_int(z);
  const F fx = x - static_cast<F>(x0), fy = y - static_cast<F>(y0),
          fz = z - static_cast<F>(z0);
  const auto wrap = [](std::int64_t v, std::int64_t period) {
    const std::int64_t m = v % period;
    return m < 0 ? m + period : m;
  };
  return detail::perlin_cell(fx, fy, fz, [&](int i, int j, int k) {
    return detail::gradient_dot(seed, wrap(x0 + i, period_x),
                                wrap(y0 + j, period_y), wrap(z0 + k, period_z),
                                fx - static_cast<F>(i), fy - static_cast<F>(j),
                                fz - static_cast<F>(k));
  });
}

/// Voronoi / cellular noise in three dimensions.
template <std::floating_point F = double>
[[nodiscard]] Cellular<F> cellular_noise_3d(F x, F y, F z,
                                            std::uint64_t seed = 0) noexcept {
  if (!detail::noise_domain(x) || !detail::noise_domain(y) ||
      !detail::noise_domain(z)) {
    const F nan = std::numeric_limits<F>::quiet_NaN();
    return {nan, nan, 0};
  }
  const std::int64_t x0 = detail::floor_int(x), y0 = detail::floor_int(y),
                     z0 = detail::floor_int(z);
  const F fx = x - static_cast<F>(x0), fy = y - static_cast<F>(y0),
          fz = z - static_cast<F>(z0);
  const std::uint64_t key = stream_seed(seed, 0xCE11);
  F best = 64, second = 64;
  std::uint64_t id = 0;
  for (int k = -2; k <= 2; ++k)
    for (int j = -2; j <= 2; ++j)
      for (int i = -2; i <= 2; ++i) {
        const std::uint64_t cell = hash_at(key, x0 + i, y0 + j, z0 + k);
        const F dx = static_cast<F>(i) + detail::to_unit<F>(cell) - fx;
        const F dy =
            static_cast<F>(j) + detail::to_unit<F>(stream_seed(cell, 1)) - fy;
        const F dz =
            static_cast<F>(k) + detail::to_unit<F>(stream_seed(cell, 2)) - fz;
        const F d =
            detail::mul(dx, dx) + detail::mul(dy, dy) + detail::mul(dz, dz);
        if (d < best) {
          second = best;
          best = d;
          id = cell;
        } else if (d < second) {
          second = d;
        }
      }
  return {std::sqrt(best), std::sqrt(second), id};
}

// ----------------------------------------------------------------- noise grids
// --

/// Fills a row-major grid with noise(x0 + column * step, y0 + row * step), in
/// parallel. The height is size / width. noise is called from several threads
/// and must be callable as const.
///     rnd::fill_noise_2d(map, 1024, 0.0, 0.0, 0.01,
///                        [](double x, double y) { return
///                        rnd::perlin_noise_2d(x, y, 7); });
/// Error::size_mismatch if the size is not a multiple of width.
template <std::ranges::random_access_range R, class Noise>
  requires std::ranges::sized_range<R> &&
           std::floating_point<std::ranges::range_value_t<R>> &&
           std::is_lvalue_reference_v<std::ranges::range_reference_t<R>> &&
           std::assignable_from<std::ranges::range_reference_t<R>,
                                std::ranges::range_value_t<R>> &&
           std::invocable<const Noise &, std::ranges::range_value_t<R>,
                          std::ranges::range_value_t<R>> &&
           std::convertible_to<std::invoke_result_t<
                                   const Noise &, std::ranges::range_value_t<R>,
                                   std::ranges::range_value_t<R>>,
                               std::ranges::range_value_t<R>>
[[nodiscard]] std::expected<void, Error>
fill_noise_2d(R &&out, std::size_t width, std::ranges::range_value_t<R> x0,
              std::ranges::range_value_t<R> y0,
              std::ranges::range_value_t<R> step, const Noise &noise,
              unsigned threads = 0) {
  using F = std::ranges::range_value_t<R>;
  const auto size = static_cast<std::uint64_t>(std::ranges::size(out));
  if (size == 0)
    return {};
  if (width == 0 || size % width != 0)
    return std::unexpected{Error::size_mismatch};
  const auto first = std::ranges::begin(out);
  detail::run_chunks(
      detail::chunk_count(size), threads, [&](std::uint64_t chunk) {
        const std::uint64_t begin = chunk * detail::chunk_size;
        const std::uint64_t end = std::min(begin + detail::chunk_size, size);
        std::uint64_t col = begin % width;
        std::uint64_t row = begin / width;
        for (std::uint64_t i = begin; i < end; ++i) {
          const F x = x0 + detail::mul(static_cast<F>(col), step);
          const F y = y0 + detail::mul(static_cast<F>(row), step);
          first[static_cast<std::ranges::range_difference_t<R>>(i)] =
              static_cast<F>(std::invoke(noise, x, y));
          if (++col == width) {
            col = 0;
            ++row;
          }
        }
      });
  return {};
}

// ------------------------------------------------------------ loot that
// changes --

/// Items with weights that change while the game runs; a draw is O(log n).
///     auto loot = rnd::WeightedTable<std::string>::make({{"sword", 1},
///     {"gold", 9}});
template <class T> class WeightedTable {
  static_assert(!std::same_as<T, bool>,
                "std::vector<bool> has no elements to point to");

public:
  [[nodiscard]] static std::expected<WeightedTable, Error>
  make(std::vector<std::pair<T, double>> entries) {
    std::vector<T> items;
    std::vector<double> weights;
    items.reserve(entries.size());
    weights.reserve(entries.size());
    for (auto &[item, weight] : entries) {
      items.push_back(std::move(item));
      weights.push_back(weight);
    }
    auto index = WeightedIndex::make(weights);
    if (!index)
      return std::unexpected{index.error()};
    return WeightedTable{std::move(items), *std::move(index)};
  }

  /// An item chosen by weight. Error::zero_total_weight when nothing is left.
  template <std::uniform_random_bit_generator G>
  [[nodiscard]] std::expected<const T *, Error> pick(G &g) const {
    return index_(g).transform([this](std::size_t i) { return &items_[i]; });
  }
  [[nodiscard]] std::expected<const T *, Error> pick() const {
    return pick(global());
  }

  /// Like pick(), and sets the weight of the item to 0: drawing without
  /// replacement.
  template <std::uniform_random_bit_generator G>
  [[nodiscard]] std::expected<const T *, Error> take(G &g) {
    const auto drawn = index_(g);
    if (!drawn)
      return std::unexpected{drawn.error()};
    if (const auto done = index_.set(*drawn, 0.0); !done)
      return std::unexpected{done.error()};
    return &items_[*drawn];
  }
  [[nodiscard]] std::expected<const T *, Error> take() {
    return take(global());
  }

  [[nodiscard]] std::expected<void, Error> set_weight(std::size_t i,
                                                      double w) noexcept {
    return index_.set(i, w);
  }
  [[nodiscard]] double weight(std::size_t i) const noexcept {
    return index_.weight(i);
  }
  [[nodiscard]] double total() const noexcept { return index_.total(); }
  [[nodiscard]] const T &item(std::size_t i) const { return items_.at(i); }
  [[nodiscard]] std::span<const T> items() const noexcept { return items_; }
  [[nodiscard]] std::size_t size() const noexcept { return items_.size(); }
  [[nodiscard]] bool empty() const noexcept { return items_.empty(); }

private:
  WeightedTable(std::vector<T> items, WeightedIndex index)
      : items_{std::move(items)}, index_{std::move(index)} {}
  std::vector<T> items_;
  WeightedIndex index_;
};

// ------------------------------------------------------------ points in
// polygon --

/// Uniform points inside a simple polygon (convex or not, either orientation),
/// 3 to 2048 vertices. Error::out_of_range for self-intersecting,
/// self-touching, zero-area or non-finite input.
class Polygon {
public:
  using Point = std::array<double, 2>;

  [[nodiscard]] static std::expected<Polygon, Error>
  make(std::span<const Point> vertices) {
    const auto fail = [] { return std::unexpected{Error::out_of_range}; };
    std::vector<Point> p;
    for (const Point &v : vertices) {
      if (!(v[0] >= -1e150 && v[0] <= 1e150 && v[1] >= -1e150 && v[1] <= 1e150))
        return fail();
      if (p.empty() || p.back() != v)
        p.push_back(v);
    }
    if (p.size() > 1 && p.front() == p.back())
      p.pop_back();
    const std::size_t n = p.size();
    if (n < 3 || n > 2048)
      return fail();

    // Edges may meet only at shared vertices.
    for (std::size_t i = 0; i < n; ++i) {
      const Point &a = p[i], &b = p[(i + 1) % n], &next = p[(i + 2) % n];
      if (turn(a, b, next) == 0.0 &&
          (on_segment(a, b, next) || on_segment(b, next, a)))
        return fail();
      for (std::size_t j = i + 2; j < n; ++j) {
        if (i == 0 && j == n - 1)
          continue;
        if (intersect(a, b, p[j], p[(j + 1) % n]))
          return fail();
      }
    }
    double area = 0.0;
    for (std::size_t i = 1; i + 1 < n; ++i)
      area += turn(p[0], p[i], p[i + 1]);
    if (!detail::is_finite(area) || area == 0.0)
      return fail();
    if (area < 0.0)
      std::ranges::reverse(p);

    // Ear clipping.
    std::vector<std::array<Point, 3>> triangles;
    std::vector<double> areas;
    std::size_t i = 0, misses = 0;
    while (p.size() >= 3) {
      const std::size_t m = p.size();
      i %= m;
      const Point a = p[(i + m - 1) % m], b = p[i], c = p[(i + 1) % m];
      const double twice = turn(a, b, c);
      bool clip = twice == 0.0; // a straight vertex: drop it
      if (twice > 0.0) {
        clip = std::ranges::none_of(p, [&](const Point &q) {
          return q != a && q != b && q != c && turn(a, b, q) >= 0.0 &&
                 turn(b, c, q) >= 0.0 && turn(c, a, q) >= 0.0;
        });
        if (clip) {
          triangles.push_back({a, b, c});
          areas.push_back(0.5 * twice);
        }
      }
      if (clip) {
        p.erase(p.begin() + static_cast<std::ptrdiff_t>(i));
        misses = 0;
      } else {
        ++i;
        if (++misses > m)
          return fail(); // rounding made the polygon degenerate
      }
    }
    auto index = WeightedIndex::make(areas);
    if (!index || !(index->total() > 0.0))
      return fail();
    return Polygon{std::move(triangles), *std::move(index)};
  }

  [[nodiscard]] double area() const noexcept { return index_.total(); }

  [[nodiscard]] bool empty() const noexcept { return triangles_.empty(); }

  template <std::uniform_random_bit_generator G>
  [[nodiscard]] Point operator()(G &rng) const {
    if (triangles_.empty())
      throw std::logic_error{"rnd::Polygon is empty (moved-from)"};
    const auto &t = triangles_[*index_(rng)];
    if constexpr (detail::is_rnd_rng_v<std::remove_cvref_t<G>>)
      return rng.in_triangle(t[0], t[1], t[2]);
    else {
      Rng<detail::RefEngine<G>> w{detail::RefEngine<G>{&rng}};
      return w.in_triangle(t[0], t[1], t[2]);
    }
  }

private:
  Polygon(std::vector<std::array<Point, 3>> triangles, WeightedIndex index)
      : triangles_{std::move(triangles)}, index_{std::move(index)} {}

  // Twice the signed area of abc: positive for a left turn.
  static double turn(const Point &a, const Point &b, const Point &c) noexcept {
    return detail::mul(b[0] - a[0], c[1] - a[1]) -
           detail::mul(b[1] - a[1], c[0] - a[0]);
  }
  // For c collinear with ab.
  static bool on_segment(const Point &a, const Point &b,
                         const Point &c) noexcept {
    return c[0] >= std::min(a[0], b[0]) && c[0] <= std::max(a[0], b[0]) &&
           c[1] >= std::min(a[1], b[1]) && c[1] <= std::max(a[1], b[1]);
  }
  static bool intersect(const Point &a, const Point &b, const Point &c,
                        const Point &d) noexcept {
    const double abc = turn(a, b, c), abd = turn(a, b, d), cda = turn(c, d, a),
                 cdb = turn(c, d, b);
    if (((abc > 0 && abd < 0) || (abc < 0 && abd > 0)) &&
        ((cda > 0 && cdb < 0) || (cda < 0 && cdb > 0)))
      return true;
    return (abc == 0 && on_segment(a, b, c)) ||
           (abd == 0 && on_segment(a, b, d)) ||
           (cda == 0 && on_segment(c, d, a)) ||
           (cdb == 0 && on_segment(c, d, b));
  }

  std::vector<std::array<Point, 3>> triangles_;
  WeightedIndex index_;
};

// ------------------------------------------------------------------------
// Sobol --

/// Point `index` of the 2D Sobol sequence in [0, 1)^2: every power-of-two
/// prefix is evenly stratified. A non-zero `scramble` gives another such set
/// (digital shift).
[[nodiscard]] constexpr std::array<double, 2>
sobol_point(std::uint64_t index, std::uint64_t scramble = 0) noexcept {
  std::uint64_t x = 0, y = 0;
  std::uint64_t vx = std::uint64_t{1} << 63, vy = vx;
  for (; index != 0; index >>= 1, vx >>= 1, vy ^= vy >> 1)
    if ((index & 1u) != 0) {
      x ^= vx;
      y ^= vy;
    }
  if (scramble != 0) {
    x ^= stream_seed(scramble, 0);
    y ^= stream_seed(scramble, 1);
  }
  return {detail::to_unit<double>(x), detail::to_unit<double>(y)};
}

/// Point `index` of a `dim`-dimensional Halton sequence in [0, 1)^dim (1 <= dim
/// <= 32), using the first 32 prime bases. Optional `scramble` applies a Cranley-
/// Patterson shift per dimension. Error::out_of_range unless 1 <= dim <= 32.
[[nodiscard]] inline std::expected<std::vector<double>, Error>
halton_nd(std::uint64_t index, std::size_t dim, std::uint64_t scramble = 0) {
  constexpr std::array<std::uint32_t, 32> primes{
      2,  3,  5,  7,  11, 13, 17, 19, 23, 29, 31, 37, 41, 43,  47,  53,
      59, 61, 67, 71, 73, 79, 83, 89, 97, 101, 103, 107, 109, 113, 127, 131};
  if (dim == 0 || dim > primes.size())
    return std::unexpected{Error::out_of_range};
  std::vector<double> out(dim);
  for (std::size_t d = 0; d < dim; ++d) {
    double v = halton(index, primes[d]);
    if (scramble != 0) {
      v += detail::to_unit<double>(stream_seed(scramble, d));
      if (v >= 1.0)
        v -= 1.0;
    }
    out[d] = v;
  }
  return out;
}

// ------------------------------------------------------------ more
// distributions --

namespace dist {

/// Correlated normal values with the given means and covariance matrix
/// (row-major, n * n, n <= 4096). The matrix must be symmetric positive
/// semi-definite, up to rounding: a pivot below 1e-12 of its variance counts as
/// zero (a dependent variable), and the lower triangle is the one that is used.
class MultivariateNormal {
public:
  [[nodiscard]] static std::expected<MultivariateNormal, Error>
  make(std::span<const double> mean, std::span<const double> covariance) {
    const std::size_t n = mean.size();
    if (n == 0)
      return std::unexpected{Error::empty_range};
    if (n > 4096)
      return std::unexpected{Error::out_of_range};
    if (covariance.size() != n * n)
      return std::unexpected{Error::size_mismatch};
    const auto fail = [] { return std::unexpected{Error::out_of_range}; };
    for (std::size_t i = 0; i < n; ++i)
      if (!detail::is_finite(mean[i]) || !(covariance[i * n + i] >= 0.0))
        return fail();
    const auto scale = [&](std::size_t i, std::size_t j) {
      return detail::mul(std::sqrt(covariance[i * n + i]),
                         std::sqrt(covariance[j * n + j]));
    };
    for (std::size_t i = 0; i < n; ++i)
      for (std::size_t j = 0; j < n; ++j)
        if (!detail::is_finite(covariance[i * n + j]) ||
            !(std::abs(covariance[i * n + j] - covariance[j * n + i]) <=
              detail::mul(1e-12, scale(i, j))))
          return fail();

    std::vector<double> lower(n * n, 0.0); // Cholesky factor
    for (std::size_t j = 0; j < n; ++j) {
      double d = covariance[j * n + j];
      for (std::size_t k = 0; k < j; ++k)
        d -= detail::mul(lower[j * n + k], lower[j * n + k]);
      const double tolerance = detail::mul(1e-12, covariance[j * n + j]);
      if (!(d >= -tolerance))
        return fail();
      const double pivot =
          d > tolerance ? std::sqrt(d) : 0.0; // 0: fully dependent
      lower[j * n + j] = pivot;
      for (std::size_t i = j + 1; i < n; ++i) {
        double v = covariance[i * n + j];
        for (std::size_t k = 0; k < j; ++k)
          v -= detail::mul(lower[i * n + k], lower[j * n + k]);
        if (pivot > 0.0)
          lower[i * n + j] = v / pivot;
        else if (!(std::abs(v) <= detail::mul(1e-6, scale(i, j))))
          return fail();
      }
    }
    return MultivariateNormal{std::vector<double>(mean.begin(), mean.end()),
                              std::move(lower)};
  }

  using result_type = std::vector<double>;
  [[nodiscard]] std::size_t size() const noexcept { return mean_.size(); }
  [[nodiscard]] bool empty() const noexcept { return mean_.empty(); }
  [[nodiscard]] std::span<const double> mean() const noexcept { return mean_; }
  friend bool operator==(const MultivariateNormal &,
                         const MultivariateNormal &) = default;

  /// Writes one sample without allocating. out.size() must equal size().
  template <std::uniform_random_bit_generator G>
  [[nodiscard]] std::expected<void, Error>
  sample_into(G &rng, std::span<double> out) const {
    if (mean_.empty())
      throw std::logic_error{"rnd::dist::MultivariateNormal is empty (moved-from)"};
    if constexpr (detail::is_rnd_rng_v<std::remove_cvref_t<G>>)
      return sample_into_rng(rng, out);
    else {
      Rng<detail::RefEngine<G>> w{detail::RefEngine<G>{&rng}};
      return sample_into_rng(w, out);
    }
  }

  template <std::uniform_random_bit_generator G>
  [[nodiscard]] std::vector<double> operator()(G &rng) const {
    if (mean_.empty())
      throw std::logic_error{"rnd::dist::MultivariateNormal is empty (moved-from)"};
    std::vector<double> out(size());
    static_cast<void>(sample_into(rng, out)); // the size matches
    return out;
  }

private:
  template <std::uniform_random_bit_generator E>
  [[nodiscard]] std::expected<void, Error>
  sample_into_rng(Rng<E> &rng, std::span<double> out) const {
    const std::size_t n = size();
    if (out.size() != n)
      return std::unexpected{Error::size_mismatch};
    for (double &z : out)
      z = rng.normal();
    for (std::size_t i = n; i-- > 0;) { // backwards: out[0..i] still hold z
      double v = mean_[i];
      for (std::size_t k = 0; k <= i; ++k)
        v += detail::mul(lower_[i * n + k], out[k]);
      out[i] = v;
    }
    return {};
  }
  MultivariateNormal(std::vector<double> mean, std::vector<double> lower)
      : mean_{std::move(mean)}, lower_{std::move(lower)} {}
  std::vector<double> mean_, lower_;
};

/// A distribution given by data: a histogram or a density curve. One draw per
/// value, and quantile() is monotonic, so it also maps Sobol or Halton points.
class Empirical {
public:
  /// weights[i] is the weight of [edges[i], edges[i + 1]), uniform inside.
  [[nodiscard]] static std::expected<Empirical, Error>
  histogram(std::span<const double> edges, std::span<const double> weights) {
    if (weights.empty())
      return std::unexpected{Error::empty_range};
    if (edges.size() != weights.size() + 1)
      return std::unexpected{Error::size_mismatch};
    if (!increasing(edges))
      return std::unexpected{Error::out_of_range};
    double top = 0.0;
    for (const double w : weights) {
      if (!detail::valid_weight(w))
        return std::unexpected{Error::invalid_weight};
      top = std::max(top, w);
    }
    if (top == 0.0)
      return std::unexpected{Error::zero_total_weight};
    std::vector<Segment> segments;
    double total = 0.0;
    for (std::size_t i = 0; i < weights.size(); ++i) {
      total += weights[i] / top;
      segments.push_back({edges[i], edges[i + 1], total, 0.5});
    }
    return Empirical{std::move(segments)};
  }

  /// The density is density[i] at x[i] and linear in between.
  [[nodiscard]] static std::expected<Empirical, Error>
  curve(std::span<const double> x, std::span<const double> density) {
    if (x.size() < 2)
      return std::unexpected{Error::empty_range};
    if (density.size() != x.size())
      return std::unexpected{Error::size_mismatch};
    if (!increasing(x))
      return std::unexpected{Error::out_of_range};
    double top = 0.0;
    for (const double d : density) {
      if (!detail::valid_weight(d))
        return std::unexpected{Error::invalid_weight};
      top = std::max(top, d);
    }
    if (top == 0.0)
      return std::unexpected{Error::zero_total_weight};
    double max_width = 0.0;
    for (std::size_t i = 0; i + 1 < x.size(); ++i)
      max_width = std::max(max_width, x[i + 1] - x[i]);
    std::vector<Segment> segments;
    segments.reserve(x.size() - 1);
    double total = 0.0;
    for (std::size_t i = 0; i + 1 < x.size(); ++i) {
      const double a = density[i] / top, b = density[i + 1] / top;
      const double w = (x[i + 1] - x[i]) / max_width;
      total += detail::mul(0.5 * (a + b), w);
      segments.push_back(
          {x[i], x[i + 1], total, a + b > 0.0 ? a / (a + b) : 0.5});
    }
    if (!(total > 0.0) || !detail::is_finite(total))
      return std::unexpected{Error::invalid_weight};
    return Empirical{std::move(segments)};
  }

  /// The value below which a fraction u (clamped to [0, 1]) of the mass lies.
  /// Returns NaN if the distribution is empty (moved-from).
  [[nodiscard]] double quantile(double u) const noexcept {
    if (u != u)
      return u;
    if (segments_.empty())
      return std::numeric_limits<double>::quiet_NaN();
    const double total = segments_.back().cumulative;
    const double uc = std::clamp(u, 0.0, 1.0);
    if (uc >= 1.0) {
      // Last segment with positive mass, avoiding nextafter(denorm_min, 0)==0.
      for (auto it = segments_.end(); it-- != segments_.begin();) {
        const double before =
            it == segments_.begin() ? 0.0 : std::prev(it)->cumulative;
        if (it->cumulative > before)
          return it->hi;
      }
      return segments_.back().hi;
    }
    double target = detail::mul(uc, total);
    if (target >= total) {
      for (auto it = segments_.end(); it-- != segments_.begin();) {
        const double before =
            it == segments_.begin() ? 0.0 : std::prev(it)->cumulative;
        if (it->cumulative > before)
          return it->hi;
      }
      return segments_.back().hi;
    }
    const auto it =
        std::ranges::upper_bound(segments_, target, {}, &Segment::cumulative);
    const double before =
        it == segments_.begin() ? 0.0 : std::prev(it)->cumulative;
    const double p =
        std::clamp((target - before) / (it->cumulative - before), 0.0, 1.0);
    // Inverse of the area under a density going from 2 * left to 2 * (1 -
    // left).
    const double left = it->left, slope = 1.0 - detail::mul(2.0, left);
    const double root = std::sqrt(
        std::max(0.0, detail::mul(left, left) + detail::mul(slope, p)));
    const double t = p > 0.0 ? std::min(1.0, p / (left + root)) : 0.0;
    return std::min(it->hi, it->lo + detail::mul(t, it->hi - it->lo));
  }

  template <std::uniform_random_bit_generator G>
  [[nodiscard]] double operator()(G &rng) const {
    return quantile(detail::to_unit<double>(detail::draw_u64(rng)));
  }

private:
  struct Segment {
    double lo, hi, cumulative, left;
  };
  static bool increasing(std::span<const double> v) noexcept {
    for (std::size_t i = 0; i + 1 < v.size(); ++i)
      if (!(v[i] < v[i + 1] && detail::is_finite(v[i + 1] - v[i])))
        return false;
    return true;
  }
  explicit Empirical(std::vector<Segment> segments) noexcept
      : segments_{std::move(segments)} {}
  std::vector<Segment> segments_;
};

} // namespace dist

// ------------------------------------------------------------ O(1) permutation
// --

/// Element `index` of a shuffled [0, size) without storing the shuffle: visit a
/// huge set in random order, or give out unique ids. The same seed gives the
/// same permutation. Not cryptographic. Error::out_of_range if index >= size.
[[nodiscard]] constexpr std::expected<std::uint64_t, Error>
permuted_index(std::uint64_t index, std::uint64_t size,
               std::uint64_t seed) noexcept {
  if (index >= size)
    return std::unexpected{Error::out_of_range};
  // A Feistel network permutes [0, 4^half); walk the cycle until inside [0,
  // size).
  const int half =
      std::max(1, (static_cast<int>(std::bit_width(size - 1)) + 1) / 2);
  const std::uint64_t mask = (std::uint64_t{1} << half) - 1;
  do {
    std::uint64_t left = index >> half, right = index & mask;
    for (std::uint64_t round = 0; round < 6; ++round) {
      const std::uint64_t mixed =
          left ^ (stream_seed(stream_seed(seed, round), right) & mask);
      left = right;
      right = mixed;
    }
    index = (left << half) | right;
  } while (index >= size);
  return index;
}

/// Inverse of permuted_index(): returns the original index such that
/// permuted_index(result, size, seed) == permuted. Error::out_of_range if
/// permuted >= size.
[[nodiscard]] constexpr std::expected<std::uint64_t, Error>
inverse_permuted_index(std::uint64_t permuted, std::uint64_t size,
                       std::uint64_t seed) noexcept {
  if (permuted >= size)
    return std::unexpected{Error::out_of_range};
  const int half =
      std::max(1, (static_cast<int>(std::bit_width(size - 1)) + 1) / 2);
  const std::uint64_t mask = (std::uint64_t{1} << half) - 1;
  do {
    std::uint64_t left = permuted >> half, right = permuted & mask;
    for (std::uint64_t round = 6; round-- > 0;) {
      const std::uint64_t prev_right = left;
      const std::uint64_t prev_left =
          right ^ (stream_seed(stream_seed(seed, round), prev_right) & mask);
      left = prev_left;
      right = prev_right;
    }
    permuted = (left << half) | right;
  } while (permuted >= size);
  return permuted;
}

// ------------------------------------------------------------------- reservoir
// --

/// A weighted sample of up to `capacity` items, without replacement, from a
/// stream whose length is not known in advance.
///     rnd::Reservoir<std::string> best{10};
///     for (auto& line : log) static_cast<void>(best.add(rng, line));
template <class T> class Reservoir {
  static_assert(!std::same_as<T, bool>,
                "std::vector<bool> cannot be exposed as std::span<const bool>");

public:
  explicit Reservoir(std::size_t capacity) noexcept : capacity_{capacity} {}

  /// Offers an item without copying or moving it if rejected. A zero weight is
  /// never kept. Error::invalid_weight for a negative or non-finite weight.
  template <std::uniform_random_bit_generator G, class U = T>
    requires std::constructible_from<T, U> && std::assignable_from<T &, U>
  [[nodiscard]] std::expected<void, Error> add(G &g, U &&item,
                                               double weight = 1.0) {
    if (!detail::valid_weight(weight))
      return std::unexpected{Error::invalid_weight};
    if (capacity_ == 0 || weight == 0.0)
      return {};
    const double key =
        math::log(-math::log(detail::open_unit(detail::draw_u64(g)))) -
        math::log(weight);
    // Whatever can throw (copy/move of T, allocation) comes before the heap
    // changes.
    if (items_.size() < capacity_) {
      items_.emplace_back(std::forward<U>(item));
      try {
        heap_.push_back({key, items_.size() - 1});
      } catch (...) {
        items_.pop_back();
        throw;
      }
      std::ranges::push_heap(heap_);
    } else if (key < heap_.front().first) { // replaces the worst one
      items_[heap_.front().second] = std::forward<U>(item);
      std::ranges::pop_heap(heap_);
      heap_.back().first = key;
      std::ranges::push_heap(heap_);
    }
    return {};
  }

  /// The kept items, in no particular order.
  [[nodiscard]] std::span<const T> items() const noexcept { return items_; }
  [[nodiscard]] std::size_t size() const noexcept { return items_.size(); }
  [[nodiscard]] std::size_t capacity() const noexcept { return capacity_; }
  [[nodiscard]] bool empty() const noexcept { return items_.empty(); }
  void clear() noexcept {
    heap_.clear();
    items_.clear();
  }
  /// Removes and returns the kept items without copying.
  [[nodiscard]] std::vector<T> take_items() noexcept {
    heap_.clear();
    return std::exchange(items_, {});
  }

  /// Merges another reservoir into this one, preserving exact
  /// Efraimidis-Spirakis weighted sampling probabilities (for parallel
  /// MapReduce sampling).
  void merge(const Reservoir &other)
    requires std::copy_constructible<T> && std::assignable_from<T &, const T &>
  {
    if (capacity_ == 0 || other.empty())
      return;
    for (const auto &[key, slot] : other.heap_) {
      if (items_.size() < capacity_) {
        items_.push_back(other.items_[slot]);
        try {
          heap_.push_back({key, items_.size() - 1});
        } catch (...) {
          items_.pop_back();
          throw;
        }
        std::ranges::push_heap(heap_);
      } else if (key < heap_.front().first) {
        items_[heap_.front().second] = other.items_[slot];
        std::ranges::pop_heap(heap_);
        heap_.back().first = key;
        std::ranges::push_heap(heap_);
      }
    }
  }

private:
  std::size_t capacity_;
  std::vector<std::pair<double, std::size_t>>
      heap_; // {key, slot}, worst on top
  std::vector<T> items_;
};

// ------------------------------------------------------------------------ pity
// --

/// Gacha pity: attempt n after the last success succeeds with chance `base`;
/// after attempt `soft_start` the chance grows by `step` each time; attempt
/// `hard` is certain. For example make(0.006, 73, 0.06, 90).
class PityChance {
public:
  [[nodiscard]] static std::expected<PityChance, Error>
  make(double base, std::uint32_t soft_start, double step, std::uint32_t hard) {
    if (!(base >= 0.0 && base <= 1.0 && step >= 0.0 && step <= 1.0) ||
        hard == 0 || soft_start > hard)
      return std::unexpected{Error::out_of_range};
    return PityChance{base, soft_start, step, hard};
  }

  /// The chance of the next roll().
  [[nodiscard]] double chance() const noexcept {
    const std::uint64_t attempt = std::uint64_t{failures_} + 1;
    if (attempt >= hard_)
      return 1.0;
    if (attempt <= soft_start_)
      return base_;
    return std::min(
        1.0,
        base_ + detail::mul(static_cast<double>(attempt - soft_start_), step_));
  }

  template <std::uniform_random_bit_generator G> [[nodiscard]] bool roll(G &g) {
    const bool hit = detail::to_unit<double>(detail::draw_u64(g)) < chance();
    if (hit)
      failures_ = 0;
    else if (failures_ < hard_)
      ++failures_;
    return hit;
  }
  [[nodiscard]] bool roll() { return roll(global()); }

  /// For save games.
  [[nodiscard]] std::uint32_t failures() const noexcept { return failures_; }
  void set_failures(std::uint32_t n) noexcept {
    failures_ = std::min(n, hard_);
  }

private:
  PityChance(double base, std::uint32_t soft_start, double step,
             std::uint32_t hard) noexcept
      : base_{base}, step_{step}, soft_start_{soft_start}, hard_{hard} {}
  double base_, step_;
  std::uint32_t soft_start_, hard_, failures_ = 0;
};

// ------------------------------------------------------------------ curl noise
// --

/// A divergence-free flow field (the exact analytic curl of 2D Perlin noise):
/// particles driven by it swirl without bunching up. Accurate across the full
/// noise domain (no finite-difference loss or boundary jumps). Invalid
/// coordinates give NaN or zero.
template <std::floating_point F = double>
[[nodiscard]] constexpr std::array<F, 2>
curl_noise_2d(F x, F y, std::uint64_t seed = 0) noexcept {
  if (!detail::noise_domain(x) || !detail::noise_domain(y)) {
    const F v = detail::noise_invalid<F>(x, y);
    return {v, v};
  }
  const std::int64_t x0 = detail::floor_int(x), y0 = detail::floor_int(y);
  const double fx = static_cast<double>(x) - static_cast<double>(x0);
  const double fy = static_cast<double>(y) - static_cast<double>(y0);
  const double u = detail::fade(fx), du = detail::fade_deriv(fx);
  const double v = detail::fade(fy), dv = detail::fade_deriv(fy);
  const auto corner = [&](int i, int j) noexcept {
    const std::uint64_t h =
        stream_seed(stream_seed(seed, static_cast<std::uint64_t>(x0 + i)),
                    static_cast<std::uint64_t>(y0 + j));
    const auto g = detail::grad2_vec<double>(static_cast<std::size_t>(h >> 61));
    const double dx = fx - static_cast<double>(i);
    const double dy = fy - static_cast<double>(j);
    const double dot = detail::mul(g[0], dx) + detail::mul(g[1], dy);
    return std::array<double, 3>{dot, g[0], g[1]};
  };
  const auto c00 = corner(0, 0), c10 = corner(1, 0);
  const auto c01 = corner(0, 1), c11 = corner(1, 1);
  const double bottom = detail::lerp_fast(c00[0], c10[0], u);
  const double top = detail::lerp_fast(c01[0], c11[0], u);
  const double db_dx =
      detail::lerp_fast(c00[1], c10[1], u) + detail::mul(du, c10[0] - c00[0]);
  const double dt_dx =
      detail::lerp_fast(c01[1], c11[1], u) + detail::mul(du, c11[0] - c01[0]);
  const double db_dy = detail::lerp_fast(c00[2], c10[2], u);
  const double dt_dy = detail::lerp_fast(c01[2], c11[2], u);
  const double dn_dx =
      detail::mul(detail::lerp_fast(db_dx, dt_dx, v), std::numbers::sqrt2);
  const double dn_dy =
      detail::mul(detail::lerp_fast(db_dy, dt_dy, v) + detail::mul(dv, top - bottom),
                  std::numbers::sqrt2);
  return {static_cast<F>(dn_dy), static_cast<F>(-dn_dx)};
}

// ------------------------------------------------------------- stable buckets
// --

/// Rendezvous (Highest Random Weight) consistent hashing over named nodes.
/// Unlike jump_hash(), arbitrary nodes can be added or removed while moving
/// only keys assigned to the changed node.
[[nodiscard]] inline std::expected<std::size_t, Error>
rendezvous_hash(std::uint64_t key, std::span<const std::string_view> nodes) {
  if (nodes.empty())
    return std::unexpected{Error::empty_range};
  std::size_t best = 0;
  std::uint64_t best_score = stream_seed(key, seed_from(nodes[0]));
  for (std::size_t i = 1; i < nodes.size(); ++i) {
    const std::uint64_t score = stream_seed(key, seed_from(nodes[i]));
    if (score > best_score) {
      best_score = score;
      best = i;
    }
  }
  return best;
}

/// Consistent hashing (Lamping & Veach, "jump hash"): the bucket of `key` among
/// `buckets`. Adding a bucket moves only 1/n of the keys, all of them to the
/// new one. Error::out_of_range unless 1 <= buckets < 2^31.
[[nodiscard]] constexpr std::expected<std::uint32_t, Error>
jump_hash(std::uint64_t key, std::uint32_t buckets) noexcept {
  if (buckets == 0 || buckets > 0x7FFF'FFFFu)
    return std::unexpected{Error::out_of_range};
  std::int64_t current = -1, next = 0;
  while (next < static_cast<std::int64_t>(buckets)) {
    current = next;
    key = key * 2862933555777941757ull + 1;
    next = static_cast<std::int64_t>(
        static_cast<double>(current + 1) *
        (0x1p31 / static_cast<double>((key >> 33) + 1)));
  }
  return static_cast<std::uint32_t>(current);
}

/// A/B tests and staged rollouts: the variant of one user in one experiment,
/// chosen by weight. The same on every server and every run; experiments are
/// independent.
///     auto variant = rnd::assign_bucket(user_id, "new-shop-2027",
///     {90.0, 10.0});
[[nodiscard]] inline std::expected<std::size_t, Error>
assign_bucket(std::string_view user, std::string_view experiment,
              std::span<const double> weights) {
  Rng<SplitMix64> rng{stream_seed(seed_from(experiment), seed_from(user))};
  return rng.weighted_index(weights);
}
[[nodiscard]] inline std::expected<std::size_t, Error>
assign_bucket(std::string_view user, std::string_view experiment,
              std::initializer_list<double> weights) {
  return assign_bucket(
      user, experiment,
      std::span<const double>{weights.begin(), weights.size()});
}

// ------------------------------------------------------------------- backoff
// --

/// Retry delays: exponential backoff with jitter, so that clients which failed
/// together do not retry together.
/// Full jitter: uniform in [0, min(cap, base * factor^n)].
/// Equal jitter: uniform in [limit / 2, limit].
/// Decorrelated jitter (AWS): uniform in [base, min(cap, prev * 3)].
template <class Dur = std::chrono::milliseconds>
  requires(integer_type<typename Dur::rep> ||
           std::floating_point<typename Dur::rep>)
class BasicBackoff {
public:
  using Duration = Dur;

  /// Error::out_of_range unless 0 < base <= cap (both finite) and factor >= 1.0
  /// (finite).
  [[nodiscard]] static std::expected<BasicBackoff, Error>
  make(Duration base, Duration cap, double factor = 2.0,
       std::uint32_t max_attempts = std::numeric_limits<std::uint32_t>::max()) {
    if constexpr (std::floating_point<typename Duration::rep>) {
      if (!detail::is_finite(base.count()) || !detail::is_finite(cap.count()))
        return std::unexpected{Error::out_of_range};
    }
    if (base.count() <= 0 || cap < base || !(factor >= 1.0) ||
        !detail::is_finite(factor))
      return std::unexpected{Error::out_of_range};
    return BasicBackoff{base, cap, factor, max_attempts};
  }

  /// Returns std::nullopt once max_attempts has been reached.
  template <std::uniform_random_bit_generator G>
  [[nodiscard]] std::optional<Duration> try_next(G &g) {
    if (exhausted())
      return std::nullopt;
    return next(g);
  }
  [[nodiscard]] std::optional<Duration> try_next() {
    return try_next(global());
  }

  template <std::uniform_random_bit_generator G>
  [[nodiscard]] Duration next(G &g) {
    const auto limit = current_limit();
    if (attempts_ < max_attempts_)
      ++attempts_;
    const Duration delay = draw_in(g, typename Duration::rep{0}, limit);
    last_delay_ = delay;
    return delay;
  }
  [[nodiscard]] Duration next() { return next(global()); }

  /// Equal jitter (AWS): uniform in [limit / 2, limit], preventing near-zero
  /// retry storms while still spreading clients apart.
  template <std::uniform_random_bit_generator G>
  [[nodiscard]] Duration next_equal_jitter(G &g) {
    const auto limit = current_limit();
    if (attempts_ < max_attempts_)
      ++attempts_;
    const auto half = limit / 2;
    const Duration delay = draw_in(g, half, limit);
    last_delay_ = delay;
    return delay;
  }
  [[nodiscard]] Duration next_equal_jitter() {
    return next_equal_jitter(global());
  }

  /// Decorrelated jitter (AWS): uniform in [base, min(cap, last_delay * 3)].
  template <std::uniform_random_bit_generator G>
  [[nodiscard]] Duration next_decorrelated_jitter(G &g) {
    if (attempts_ < max_attempts_)
      ++attempts_;
    const auto base = base_.count();
    const auto cap = cap_.count();
    const auto prev = last_delay_.count() > base ? last_delay_.count() : base;
    Rep upper{};
    if constexpr (std::floating_point<Rep>)
      upper = std::min(cap, static_cast<Rep>(detail::mul(
                                static_cast<double>(prev), 3.0)));
    else
      upper = prev > cap / 3 ? cap : prev * 3;
    const Duration delay = draw_in(g, base, upper);
    last_delay_ = delay;
    return delay;
  }
  [[nodiscard]] Duration next_decorrelated_jitter() {
    return next_decorrelated_jitter(global());
  }

  void reset() noexcept {
    attempts_ = 0;
    last_delay_ = base_;
  } ///< call after a success
  [[nodiscard]] std::uint32_t attempts() const noexcept { return attempts_; }
  [[nodiscard]] std::uint32_t max_attempts() const noexcept {
    return max_attempts_;
  }
  [[nodiscard]] bool exhausted() const noexcept {
    return attempts_ >= max_attempts_;
  }
  [[nodiscard]] double factor() const noexcept { return factor_; }

private:
  using Rep = typename Duration::rep;
  template <std::uniform_random_bit_generator G>
  [[nodiscard]] static Duration draw_in(G &g, Rep lo, Rep hi) {
    if constexpr (std::floating_point<Rep>) {
      if (lo == hi)
        return Duration{lo};
      const double u = detail::to_unit<double>(detail::draw_u64(g));
      return Duration{static_cast<Rep>(
          static_cast<double>(lo) +
          detail::mul(u, static_cast<double>(hi) - static_cast<double>(lo)))};
    } else {
      const std::uint64_t span =
          static_cast<std::uint64_t>(hi) - static_cast<std::uint64_t>(lo);
      const std::uint64_t off =
          span == std::numeric_limits<std::uint64_t>::max()
              ? detail::draw_u64(g)
              : detail::bounded(g, span + 1);
      return Duration{static_cast<Rep>(static_cast<std::uint64_t>(lo) + off)};
    }
  }
  // Exact binary exponentiation with detail::mul (bit-exact across platforms).
  [[nodiscard]] static double pow_u32(double base, std::uint32_t exp) noexcept {
    double result = 1.0;
    double cur = base;
    while (exp != 0) {
      if ((exp & 1u) != 0)
        result = detail::mul(result, cur);
      exp >>= 1;
      if (exp != 0) {
        cur = detail::mul(cur, cur);
        if (!detail::is_finite(cur))
          return std::numeric_limits<double>::infinity();
      }
    }
    return result;
  }
  BasicBackoff(Duration base, Duration cap, double factor,
               std::uint32_t max_attempts) noexcept
      : base_{base}, cap_{cap}, last_delay_{base}, factor_{factor},
        max_attempts_{max_attempts} {}
  [[nodiscard]] Rep current_limit() const noexcept {
    const auto cap = cap_.count();
    if constexpr (std::integral<Rep>) {
      if (factor_ == 2.0) {
        auto limit = base_.count();
        for (std::uint32_t i = 0; i < attempts_ && limit < cap; ++i)
          limit = limit > cap / 2 ? cap : limit * 2;
        return limit;
      }
    }
    const double scaled =
        detail::mul(static_cast<double>(base_.count()),
                    pow_u32(factor_, attempts_));
    if (!(scaled < static_cast<double>(cap)))
      return cap;
    if constexpr (std::floating_point<Rep>)
      return std::max(base_.count(), static_cast<Rep>(scaled));
    else
      return std::max(base_.count(), static_cast<Rep>(std::floor(scaled)));
  }
  Duration base_, cap_, last_delay_;
  double factor_;
  std::uint32_t max_attempts_;
  std::uint32_t attempts_ = 0;
};

using Backoff = BasicBackoff<std::chrono::milliseconds>;

// --------------------------------------------------------------- mesh surface
// --

/// Uniform points on the surface of a 3D triangle mesh: spawning, scattering.
class MeshSampler {
public:
  using Point = std::array<double, 3>;
  using Triangle = std::array<std::uint32_t, 3>; ///< indices into the vertices
  struct Hit {
    Point position;
    std::size_t triangle;
  };

  /// Error::out_of_range for a bad index, a non-finite vertex or zero total
  /// area.
  [[nodiscard]] static std::expected<MeshSampler, Error>
  make(std::span<const Point> vertices, std::span<const Triangle> triangles) {
    const auto fail = [] { return std::unexpected{Error::out_of_range}; };
    std::vector<std::array<Point, 3>> corners;
    std::vector<double> areas;
    corners.reserve(triangles.size());
    areas.reserve(triangles.size());
    for (const Triangle &t : triangles) {
      std::array<Point, 3> c{};
      for (std::size_t i = 0; i < 3; ++i) {
        if (t[i] >= vertices.size())
          return fail();
        c[i] = vertices[t[i]];
        for (const double v : c[i])
          if (!(v >= -1e75 && v <= 1e75))
            return fail();
      }
      Point u{}, v{};
      for (std::size_t i = 0; i < 3; ++i) {
        u[i] = c[1][i] - c[0][i];
        v[i] = c[2][i] - c[0][i];
      }
      double square = 0.0;
      for (std::size_t i = 0; i < 3; ++i) {
        const std::size_t j = (i + 1) % 3, k = (i + 2) % 3;
        const double n = detail::mul(u[j], v[k]) - detail::mul(u[k], v[j]);
        square += detail::mul(n, n);
      }
      double area = 0.5 * std::sqrt(square);
      if (square < 1e-200) { // tiny: the squares lose precision or underflow,
                             // so scale first
        double scale = 0.0;
        for (std::size_t i = 0; i < 3; ++i)
          scale = std::max({scale, std::abs(u[i]), std::abs(v[i])});
        area = 0.0;
        if (scale > 0.0) {
          double square_scaled = 0.0;
          for (std::size_t i = 0; i < 3; ++i) {
            const std::size_t j = (i + 1) % 3, k = (i + 2) % 3;
            const double n = detail::mul(u[j] / scale, v[k] / scale) -
                             detail::mul(u[k] / scale, v[j] / scale);
            square_scaled += detail::mul(n, n);
          }
          area = detail::mul(0.5 * std::sqrt(square_scaled),
                             detail::mul(scale, scale));
        }
      }
      corners.push_back(c);
      areas.push_back(area);
    }
    auto index = WeightedIndex::make(areas);
    if (!index || !(index->total() > 0.0))
      return fail();
    return MeshSampler{std::move(corners), *std::move(index)};
  }

  [[nodiscard]] double area() const noexcept { return index_.total(); }

  [[nodiscard]] bool empty() const noexcept { return corners_.empty(); }

  template <std::uniform_random_bit_generator G>
  [[nodiscard]] Hit operator()(G &rng) const {
    if (corners_.empty())
      throw std::logic_error{"rnd::MeshSampler is empty (moved-from)"};
    const std::size_t picked = *index_(rng); // the total is positive
    const auto &c = corners_[picked];
    double u = detail::to_unit<double>(detail::draw_u64(rng));
    double v = detail::to_unit<double>(detail::draw_u64(rng));
    if (u + v > 1.0) {
      u = 1.0 - u;
      v = 1.0 - v;
    }
    Hit hit{{}, picked};
    for (std::size_t i = 0; i < 3; ++i)
      hit.position[i] = c[0][i] + detail::mul(u, c[1][i] - c[0][i]) +
                        detail::mul(v, c[2][i] - c[0][i]);
    return hit;
  }

private:
  MeshSampler(std::vector<std::array<Point, 3>> corners, WeightedIndex index)
      : corners_{std::move(corners)}, index_{std::move(index)} {}
  std::vector<std::array<Point, 3>> corners_;
  WeightedIndex index_;
};

// --------------------------------------------------------------- ridged noise
// --

/// Ridged multifractal noise in [0, 1]: mountain ridges, lightning, veins.
/// Invalid coordinates give NaN or zero; octaves that leave the noise domain
/// are left out.
template <std::floating_point F = double>
[[nodiscard]] constexpr F ridged_noise_2d(F x, F y, std::uint64_t seed = 0,
                                          unsigned octaves = 4) noexcept {
  if (!detail::noise_domain(x) || !detail::noise_domain(y))
    return detail::noise_invalid<F>(x, y);
  if (octaves == 0)
    return F{0};
  F sum = 0, amplitude = 1, norm = 0;
  for (unsigned i = 0; i < std::min(octaves, 32u); ++i) {
    if (!detail::noise_domain(x) || !detail::noise_domain(y))
      break; // would count as a flat ridge
    const F n = perlin_noise_2d(x, y, stream_seed(seed, i));
    const F ridge = F{1} - (n < F{0} ? -n : n);
    sum += detail::mul(amplitude, detail::mul(ridge, ridge));
    norm += amplitude;
    amplitude /= F{2};
    x = detail::mul(x, F{2});
    y = detail::mul(y, F{2});
  }
  return sum / norm;
}

// ------------------------------------------------------- C++23 range adaptors
// --

/// auto s = v | rnd::shuffled;       // a shuffled copy using global()
/// auto s = v | rnd::shuffled(rng);  // a shuffled copy using rng
template <class G>
struct ShuffledWithFn
    : std::ranges::range_adaptor_closure<ShuffledWithFn<G>> {
  G *rng;
  explicit constexpr ShuffledWithFn(G &r) noexcept : rng{&r} {}

  template <std::ranges::input_range R>
  [[nodiscard]] auto operator()(R &&r) const {
    auto v = std::forward<R>(r) | std::ranges::to<std::vector>();
    rng->shuffle(v);
    return v;
  }
};

struct ShuffledFn : std::ranges::range_adaptor_closure<ShuffledFn> {
  template <std::ranges::input_range R>
  [[nodiscard]] auto operator()(R &&r) const {
    auto v = std::forward<R>(r) | std::ranges::to<std::vector>();
    global().shuffle(v);
    return v;
  }
  template <std::uniform_random_bit_generator E>
  [[nodiscard]] constexpr ShuffledWithFn<Rng<E>>
  operator()(Rng<E> &rng) const noexcept {
    return ShuffledWithFn<Rng<E>>{rng};
  }
};
inline constexpr ShuffledFn shuffled{};

/// auto s = v | rnd::sampled(3);       // 3 distinct elements using global()
/// auto s = v | rnd::sampled(3, rng);  // 3 distinct elements using rng
template <class G>
struct SampledWithFn : std::ranges::range_adaptor_closure<SampledWithFn<G>> {
  std::size_t count;
  G *rng;
  explicit constexpr SampledWithFn(std::size_t n, G &r) noexcept
      : count{n}, rng{&r} {}

  template <std::ranges::input_range R>
  [[nodiscard]] auto operator()(R &&r) const {
    return rng->sample(std::forward<R>(r), count);
  }
};

struct SampledFn : std::ranges::range_adaptor_closure<SampledFn> {
  std::size_t count;
  explicit constexpr SampledFn(std::size_t n) noexcept : count{n} {}

  template <std::ranges::input_range R>
  [[nodiscard]] auto operator()(R &&r) const {
    return global().sample(std::forward<R>(r), count);
  }
};
[[nodiscard]] constexpr SampledFn sampled(std::size_t count) noexcept {
  return SampledFn{count};
}
template <std::uniform_random_bit_generator E>
[[nodiscard]] constexpr SampledWithFn<Rng<E>>
sampled(std::size_t count, Rng<E> &rng) noexcept {
  return SampledWithFn<Rng<E>>{count, rng};
}

/// auto x = v | rnd::picked;       // std::expected<value, Error> via global()
/// auto x = v | rnd::picked(rng);  // std::expected<value, Error> via rng
template <class G>
struct PickedWithFn : std::ranges::range_adaptor_closure<PickedWithFn<G>> {
  G *rng;
  explicit constexpr PickedWithFn(G &r) noexcept : rng{&r} {}

  template <std::ranges::input_range R>
  [[nodiscard]] auto operator()(R &&r) const {
    return rng->choice(std::forward<R>(r));
  }
};

struct PickedFn : std::ranges::range_adaptor_closure<PickedFn> {
  template <std::ranges::input_range R>
  [[nodiscard]] auto operator()(R &&r) const {
    return global().choice(std::forward<R>(r));
  }
  template <std::uniform_random_bit_generator E>
  [[nodiscard]] constexpr PickedWithFn<Rng<E>>
  operator()(Rng<E> &rng) const noexcept {
    return PickedWithFn<Rng<E>>{rng};
  }
};
inline constexpr PickedFn picked{};

} // namespace rnd

/// std::format("{}", *rnd::DiceExpression::parse("2d6+3"))
template <>
struct std::formatter<rnd::DiceExpression> : std::formatter<std::string_view> {
  template <class Context>
  auto format(const rnd::DiceExpression &expr, Context &ctx) const {
    return std::formatter<std::string_view>::format(expr.to_string(), ctx);
  }
};

export namespace rnd {

// ------------------------------------------------- shuffle bag, Markov chain
// --

/// Deals every item exactly once in random order, then starts over (the Tetris
/// "7-bag"). With unique items the same one can appear at most twice in a row.
template <class T> class ShuffleBag {
public:
  ShuffleBag(const ShuffleBag &) = default;
  ShuffleBag &operator=(const ShuffleBag &) = default;
  ShuffleBag(ShuffleBag &&other) noexcept
      : items_{std::move(other.items_)}, order_{std::move(other.order_)},
        position_{std::exchange(other.position_, 0)} {}
  ShuffleBag &operator=(ShuffleBag &&other) noexcept {
    if (this != &other) {
      items_ = std::move(other.items_);
      order_ = std::move(other.order_);
      position_ = std::exchange(other.position_, 0);
    }
    return *this;
  }

  [[nodiscard]] static std::expected<ShuffleBag, Error>
  make(std::vector<T> items) {
    if (items.empty())
      return std::unexpected{Error::empty_range};
    return ShuffleBag{std::move(items)};
  }

  /// O(1): one step of an incremental Fisher-Yates shuffle returning a
  /// reference (also supports move-only or heavy T).
  template <std::uniform_random_bit_generator G>
  [[nodiscard]] const T &next_ref(G &g) {
    if (items_.empty())
      throw std::logic_error{"rnd::ShuffleBag is empty (moved-from)"};
    const std::size_t start = position_ == items_.size() ? 0 : position_;
    const auto j = start + static_cast<std::size_t>(
                               detail::bounded(g, items_.size() - start));
    std::swap(order_[start], order_[j]);
    position_ = start + 1;
    return items_[order_[start]];
  }
  [[nodiscard]] const T &next_ref() { return next_ref(global()); }

  /// O(1): one step of an incremental Fisher-Yates shuffle returning a copy.
  template <std::uniform_random_bit_generator G>
  [[nodiscard]] T next(G &g)
    requires std::copy_constructible<T>
  {
    if (items_.empty())
      throw std::logic_error{"rnd::ShuffleBag is empty (moved-from)"};
    // The copy of T is the last thing that can throw: the position moves after
    // it.
    const std::size_t start = position_ == items_.size() ? 0 : position_;
    const auto j = start + static_cast<std::size_t>(
                               detail::bounded(g, items_.size() - start));
    std::swap(order_[start], order_[j]);
    T dealt = items_[order_[start]];
    position_ = start + 1;
    return dealt;
  }
  [[nodiscard]] T next()
    requires std::copy_constructible<T>
  {
    return next(global());
  }

  /// Items left before the bag is refilled.
  [[nodiscard]] std::size_t remaining() const noexcept {
    return items_.size() - position_;
  }
  [[nodiscard]] std::size_t size() const noexcept { return items_.size(); }
  [[nodiscard]] bool empty() const noexcept { return items_.empty(); }
  /// Refills the bag so the next deal draws from all items again.
  void reset() noexcept { position_ = 0; }

  /// For save games: restore() on a bag made from the same items continues the
  /// deal.
  struct State {
    std::vector<std::size_t> order;
    std::size_t position = 0;
  };
  [[nodiscard]] State state() const { return {order_, position_}; }

  /// Error::invalid_state unless the order is a permutation of the items.
  [[nodiscard]] std::expected<void, Error> restore(const State &state) {
    const std::size_t n = items_.size();
    if (state.order.size() != n || state.position > n)
      return std::unexpected{Error::invalid_state};
    std::vector<bool> seen(n);
    for (const std::size_t i : state.order) {
      if (i >= n || seen[i])
        return std::unexpected{Error::invalid_state};
      seen[i] = true;
    }
    order_ = state.order;
    position_ = state.position;
    return {};
  }

private:
  explicit ShuffleBag(std::vector<T> items)
      : items_{std::move(items)}, order_(items_.size()) {
    for (std::size_t i = 0; i < order_.size(); ++i)
      order_[i] = i;
  }
  std::vector<T> items_;
  std::vector<std::size_t> order_;
  std::size_t position_ = 0;
};

/// A Markov chain over states 0..n-1. matrix[from][to] is a non-negative
/// weight; rows need not sum to 1. A row of zeros makes its state absorbing (a
/// self-loop).
class MarkovChain {
public:
  MarkovChain(const MarkovChain &) = default;
  MarkovChain &operator=(const MarkovChain &) = default;
  MarkovChain(MarkovChain &&other) noexcept
      : rows_{std::move(other.rows_)},
        state_{std::exchange(other.state_, 0)} {}
  MarkovChain &operator=(MarkovChain &&other) noexcept {
    if (this != &other) {
      rows_ = std::move(other.rows_);
      state_ = std::exchange(other.state_, 0);
    }
    return *this;
  }

  [[nodiscard]] static std::expected<MarkovChain, Error>
  make(const std::vector<std::vector<double>> &matrix, std::size_t start = 0) {
    if (matrix.empty())
      return std::unexpected{Error::empty_range};
    if (start >= matrix.size())
      return std::unexpected{Error::out_of_range};
    std::vector<AliasTable> rows;
    rows.reserve(matrix.size());
    for (const auto &row : matrix) {
      if (row.size() != matrix.size())
        return std::unexpected{Error::size_mismatch};
      auto table = AliasTable::make(row);
      if (!table && table.error() == Error::zero_total_weight) {
        std::vector<double> self_loop(matrix.size(), 0.0);
        self_loop[rows.size()] = 1.0;
        table = AliasTable::make(self_loop);
      }
      if (!table)
        return std::unexpected{table.error()};
      rows.push_back(*std::move(table));
    }
    return MarkovChain{std::move(rows), start};
  }

  [[nodiscard]] std::size_t state() const noexcept { return state_; }
  [[nodiscard]] std::size_t size() const noexcept { return rows_.size(); }
  [[nodiscard]] bool empty() const noexcept { return rows_.empty(); }

  [[nodiscard]] std::expected<void, Error>
  set_state(std::size_t state) noexcept {
    if (state >= rows_.size())
      return std::unexpected{Error::out_of_range};
    state_ = state;
    return {};
  }

  /// Moves to the next state and returns it. O(1).
  template <std::uniform_random_bit_generator G> std::size_t next(G &g) {
    if (rows_.empty())
      throw std::logic_error{"rnd::MarkovChain is empty (moved-from)"};
    return state_ = rows_[state_](g);
  }
  std::size_t next() { return next(global()); }

private:
  MarkovChain(std::vector<AliasTable> rows, std::size_t start) noexcept
      : rows_{std::move(rows)}, state_{start} {}
  std::vector<AliasTable> rows_;
  std::size_t state_ = 0;
};

/// Sparse Markov chain using adjacency lists + O(1) AliasTable per state.
/// Ideal for large graphs where most transition probabilities are zero.
class SparseMarkovChain {
public:
  using Edge = std::pair<std::size_t, double>; ///< {target_state, weight}

  SparseMarkovChain(const SparseMarkovChain &) = default;
  SparseMarkovChain &operator=(const SparseMarkovChain &) = default;
  SparseMarkovChain(SparseMarkovChain &&other) noexcept
      : rows_{std::move(other.rows_)},
        state_{std::exchange(other.state_, 0)} {}
  SparseMarkovChain &operator=(SparseMarkovChain &&other) noexcept {
    if (this != &other) {
      rows_ = std::move(other.rows_);
      state_ = std::exchange(other.state_, 0);
    }
    return *this;
  }

  [[nodiscard]] static std::expected<SparseMarkovChain, Error>
  make(const std::vector<std::vector<Edge>> &adjacency,
       std::size_t start = 0) {
    const std::size_t n = adjacency.size();
    if (n == 0)
      return std::unexpected{Error::empty_range};
    if (start >= n)
      return std::unexpected{Error::out_of_range};
    std::vector<Row> rows;
    rows.reserve(n);
    for (std::size_t from = 0; from < n; ++from) {
      std::vector<std::size_t> targets;
      std::vector<double> weights;
      targets.reserve(adjacency[from].size());
      weights.reserve(adjacency[from].size());
      for (const auto &[to, w] : adjacency[from]) {
        if (to >= n)
          return std::unexpected{Error::out_of_range};
        if (!detail::valid_weight(w))
          return std::unexpected{Error::invalid_weight};
        if (w > 0.0) {
          targets.push_back(to);
          weights.push_back(w);
        }
      }
      if (targets.empty()) {
        targets.push_back(from);
        weights.push_back(1.0);
      }
      auto table = AliasTable::make(weights);
      if (!table)
        return std::unexpected{table.error()};
      rows.push_back({std::move(targets), *std::move(table)});
    }
    return SparseMarkovChain{std::move(rows), start};
  }

  [[nodiscard]] std::size_t state() const noexcept { return state_; }
  [[nodiscard]] std::size_t size() const noexcept { return rows_.size(); }
  [[nodiscard]] bool empty() const noexcept { return rows_.empty(); }

  [[nodiscard]] std::expected<void, Error>
  set_state(std::size_t state) noexcept {
    if (state >= rows_.size())
      return std::unexpected{Error::out_of_range};
    state_ = state;
    return {};
  }

  template <std::uniform_random_bit_generator G> std::size_t next(G &g) {
    if (rows_.empty())
      throw std::logic_error{"rnd::SparseMarkovChain is empty (moved-from)"};
    const auto &row = rows_[state_];
    return state_ = row.targets[row.table(g)];
  }
  std::size_t next() { return next(global()); }

private:
  struct Row {
    std::vector<std::size_t> targets;
    AliasTable table;
  };
  SparseMarkovChain(std::vector<Row> rows, std::size_t start) noexcept
      : rows_{std::move(rows)}, state_{start} {}
  std::vector<Row> rows_;
  std::size_t state_ = 0;
};

// ------------------------------------------------- loot table, streak control
// --

/// Pseudo-random distribution (as used for critical hits in games): the chance
/// grows with every failure and resets on success. The long-run rate equals p,
/// but both lucky and unlucky streaks are much shorter than with independent
/// rolls.
class StreakChance {
public:
  /// p in [0.0001, 1].
  [[nodiscard]] static std::expected<StreakChance, Error> make(double p) {
    if (!(p >= 1e-4 && p <= 1.0))
      return std::unexpected{Error::out_of_range};
    if (p == 1.0)
      return StreakChance{1.0};
    // Analytical estimate from E[N] ≈ sqrt(pi / (2C)) - 0.5 for small p.
    const double inv = 1.0 / p + 0.5;
    const double est = (0.5 * std::numbers::pi) / detail::mul(inv, inv);
    double low = std::max(0.0, detail::mul(0.8, est));
    double high = std::min(p, detail::mul(1.25, est));
    double fl = rate(low), fh = rate(high);
    while (low > 0.0 && fl > p) {
      high = low;
      fh = fl;
      low = detail::mul(0.5, low);
      fl = rate(low);
    }
    while (high < p && fh < p) {
      low = high;
      fl = fh;
      high = std::min(p, detail::mul(1.5, high));
      fh = rate(high);
    }
    // Safeguarded secant + bisection: converges to full double precision in
    // ~5-8 iterations instead of 20-60.
    for (int i = 0; i < 60 && high - low > detail::mul(1e-15, high); ++i) {
      double next = 0.5 * (low + high);
      if (fh > fl && (i % 3) != 2) {
        const double sec =
            low + detail::mul(high - low, (p - fl) / (fh - fl));
        if (sec > low && sec < high)
          next = sec;
      }
      const double fn = rate(next);
      if (fn == p) {
        high = next;
        break;
      }
      if (fn > p) {
        high = next;
        fh = fn;
      } else {
        low = next;
        fl = fn;
      }
    }
    return StreakChance{high};
  }

  template <std::uniform_random_bit_generator G> [[nodiscard]] bool roll(G &g) {
    if (attempt_ != std::numeric_limits<std::uint32_t>::max())
      ++attempt_; // loaded saves
    const bool hit = detail::to_unit<double>(detail::draw_u64(g)) <
                     detail::mul(increment_, static_cast<double>(attempt_));
    if (hit)
      attempt_ = 0;
    return hit;
  }
  [[nodiscard]] bool roll() { return roll(global()); }

  [[nodiscard]] std::uint32_t failures() const noexcept {
    return attempt_;
  } ///< save this with the game
  void set_failures(std::uint32_t n) noexcept { attempt_ = n; }

private:
  explicit StreakChance(double increment) noexcept : increment_{increment} {}

  // The long-run success rate for a given increment: 1 / expected attempts.
  static double rate(double increment) noexcept {
    double alive = 1.0, expected = 0.0;
    for (std::uint32_t n = 1; alive > 1e-17; ++n) {
      expected +=
          alive; // E[attempts] = sum of P(still failing before attempt n)
      alive = detail::mul(
          alive,
          1.0 - std::min(1.0, detail::mul(increment, static_cast<double>(n))));
    }
    return 1.0 / expected;
  }

  double increment_;
  std::uint32_t attempt_ = 0;
};

} // namespace rnd
