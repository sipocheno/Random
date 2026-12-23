module;

#include <version>

#if defined(__linux__)
#include <errno.h>
#include <sys/mman.h>
#include <sys/random.h>
#elif defined(__APPLE__) || defined(__FreeBSD__) || defined(__OpenBSD__) ||    \
    defined(__NetBSD__)
#include <stdlib.h>
#include <sys/mman.h>
#elif defined(__wasi__) || defined(__EMSCRIPTEN__) || defined(__sun)
#include <errno.h>
#include <unistd.h>
#if defined(__sun)
#include <sys/random.h>
#endif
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
#if (defined(__unix__) || defined(__APPLE__)) && !defined(__wasi__) && \
    !defined(__EMSCRIPTEN__)
#include <pthread.h> // pthread_atfork
#include <unistd.h>  // getpid
#endif

export module Random:core;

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
#elif defined(__wasi__) || defined(__EMSCRIPTEN__) || defined(__sun)
  auto *out = static_cast<unsigned char *>(data);
  while (size != 0) {
    const std::size_t chunk = size < 256 ? size : 256;
    if (::getentropy(out, chunk) != 0) {
      if (errno == EINTR)
        continue;
      throw std::system_error{errno, std::generic_category(), "rnd: getentropy"};
    }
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

// Best-effort OS hardening for secret buffers (never fails on unprivileged
// environments / containers).
inline void harden_secret_memory(void *data, std::size_t size) noexcept {
  if (data == nullptr || size == 0)
    return;
#if defined(_WIN32)
  static_cast<void>(::VirtualLock(data, size));
#elif (defined(__unix__) || defined(__APPLE__)) && !defined(__wasi__) &&         \
    !defined(__EMSCRIPTEN__)
  static_cast<void>(::mlock(data, size));
#if defined(__linux__)
  const long ps = ::sysconf(_SC_PAGESIZE);
  if (ps > 0) {
    const auto page = static_cast<std::uintptr_t>(ps);
    const auto start = reinterpret_cast<std::uintptr_t>(data) & ~(page - 1);
    const auto end =
        (reinterpret_cast<std::uintptr_t>(data) + size + page - 1) & ~(page - 1);
    const auto len = end - start;
#if defined(MADV_DONTDUMP)
    static_cast<void>(
        ::madvise(reinterpret_cast<void *>(start), len, MADV_DONTDUMP));
#endif
#if defined(MADV_WIPEONFORK)
    static_cast<void>(
        ::madvise(reinterpret_cast<void *>(start), len, MADV_WIPEONFORK));
#endif
  }
#endif
#endif
}

inline void unharden_secret_memory(void *data, std::size_t size) noexcept {
  if (data == nullptr || size == 0)
    return;
#if defined(_WIN32)
  static_cast<void>(::VirtualUnlock(data, size));
#elif (defined(__unix__) || defined(__APPLE__)) && !defined(__wasi__) &&         \
    !defined(__EMSCRIPTEN__)
  static_cast<void>(::munlock(data, size));
#endif
}

// Process-wide fork counter. Plain atomic static (never thread_local) so the
// pthread_atfork child handler is async-signal-safe even in shared libraries.
inline std::atomic<u64> global_fork_epoch{0};

// Async-signal-safe lock for shared seed state. Uses C++20 atomic wait/notify
// after spinning briefly, and exposes unlock_after_fork() for strict
// async-signal safety in pthread_atfork child handlers.
class ForkSafeLock {
public:
  void lock() noexcept {
    unsigned spins = 0;
    while (flag_.test_and_set(std::memory_order_acquire)) {
      if (++spins >= 64) {
        flag_.wait(true, std::memory_order_relaxed);
      } else {
        while (flag_.test(std::memory_order_relaxed)) {
          if (++spins >= 64)
            break;
#if defined(_MSC_VER)
#if defined(_M_X64) || defined(_M_IX86)
          _mm_pause();
#elif defined(_M_ARM64)
          __yield();
#endif
#elif defined(__GNUC__) || defined(__clang__)
#if defined(__x86_64__) || defined(__i386__)
          __builtin_ia32_pause();
#elif defined(__aarch64__)
          asm volatile("yield");
#endif
#endif
        }
      }
    }
  }
  void unlock() noexcept {
    flag_.clear(std::memory_order_release);
    flag_.notify_one();
  }
  // Async-signal-safe unlock for pthread_atfork child handlers (no futex call).
  void unlock_after_fork() noexcept {
    flag_.clear(std::memory_order_release);
  }

private:
  std::atomic_flag flag_{};
};

inline ForkSafeLock &shared_seed_mutex() noexcept {
  static ForkSafeLock mutex;
  return mutex;
}

inline ForkSafeLock &wipe_on_fork_mutex() noexcept {
  static ForkSafeLock mutex;
  return mutex;
}

[[nodiscard]] inline std::int64_t current_pid() noexcept {
#if (defined(__unix__) || defined(__APPLE__)) && !defined(__wasi__) &&         \
    !defined(__EMSCRIPTEN__)
  return static_cast<std::int64_t>(::getpid());
#elif defined(_WIN32)
  return static_cast<std::int64_t>(::GetCurrentProcessId());
#else
  return 0;
#endif
}

#if defined(__linux__) && defined(MADV_WIPEONFORK)
// Zero-syscall fork()/clone()/clone3() detector backed by MADV_WIPEONFORK.
// Normal path is a single relaxed atomic load from L1 cache.
inline std::atomic<u64> *init_wipe_on_fork_page() noexcept {
  const long ps = ::sysconf(_SC_PAGESIZE);
  if (ps <= 0)
    return nullptr;
  const auto len = static_cast<std::size_t>(ps);
  void *mem = ::mmap(nullptr, len, PROT_READ | PROT_WRITE,
                     MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (mem == MAP_FAILED)
    return nullptr;
  if (::madvise(mem, len, MADV_WIPEONFORK) != 0) {
    ::munmap(mem, len);
    return nullptr;
  }
  auto *atom = static_cast<std::atomic<u64> *>(mem);
  atom->store(1, std::memory_order_release);
  return atom;
}

inline std::atomic<u64> *wipe_on_fork_sentinel() noexcept {
  static std::atomic<u64> *const page = init_wipe_on_fork_page();
  return page;
}

inline constexpr bool has_wipe_on_fork = true;
#else
inline constexpr bool has_wipe_on_fork = false;
#endif

[[nodiscard]] inline bool ensure_atfork_registered() noexcept {
#if (defined(__unix__) || defined(__APPLE__)) && !defined(__wasi__) && \
    !defined(__EMSCRIPTEN__)
  static const bool registered =
      ::pthread_atfork(
          [] {
            shared_seed_mutex().lock();
            wipe_on_fork_mutex().lock();
          },
          [] {
            wipe_on_fork_mutex().unlock();
            shared_seed_mutex().unlock();
          },
          [] {
            wipe_on_fork_mutex().unlock_after_fork();
            shared_seed_mutex().unlock_after_fork();
            global_fork_epoch.fetch_add(1, std::memory_order_relaxed);
          }) == 0;
  return registered;
#else
  return true;
#endif
}

// Returns a monotonically increasing fork generation counter. Uses
// MADV_WIPEONFORK on Linux (>= 4.14) to catch raw clone()/clone3() with zero
// syscalls on the hot path.
[[nodiscard]] inline u64 fork_generation() noexcept {
  static_cast<void>(ensure_atfork_registered());
#if defined(__linux__) && defined(MADV_WIPEONFORK)
  if (auto *sentinel = wipe_on_fork_sentinel();
      sentinel != nullptr &&
      sentinel->load(std::memory_order_relaxed) == 0) {
    wipe_on_fork_mutex().lock();
    if (sentinel->load(std::memory_order_relaxed) == 0) {
      global_fork_epoch.fetch_add(1, std::memory_order_release);
      sentinel->store(1, std::memory_order_release);
    }
    wipe_on_fork_mutex().unlock();
  }
#endif
  return global_fork_epoch.load(std::memory_order_acquire);
}

// Saturating signed 64-bit addition (avoids signed integer overflow UB).
[[nodiscard]] constexpr std::int64_t
saturating_add(std::int64_t a, std::int64_t b) noexcept {
  if (b > 0 && a > std::numeric_limits<std::int64_t>::max() - b)
    return std::numeric_limits<std::int64_t>::max();
  if (b < 0 && a < std::numeric_limits<std::int64_t>::min() - b)
    return std::numeric_limits<std::int64_t>::min();
  return a + b;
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
    const long double scale = static_cast<long double>(Ratio::num) /
                              static_cast<long double>(Ratio::den);
    const long double ms = static_cast<long double>(count) * scale;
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
  if (!detail::is_finite(total)) {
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


