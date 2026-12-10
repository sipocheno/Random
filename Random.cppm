// =============================================================================
//  Random.cppm - a convenient C++23 module for everything related to
//  randomness.
//
//  Requirements: a compiler with `import std;`. Tested with GCC 15.3
//  (libstdc++) and Clang 20 (libc++), warning-free with -Wall -Wextra -Werror
//  -Wpedantic -Wshadow -Wconversion. MSVC is untested. Rng::fill(mdspan) exists
//  only if the standard library provides <mdspan>.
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
//          generator int y = rng[1, 100];                               //
//          two-index operator[] (C++23)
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
//    * Also:          DynamicWeightedIndex, poisson, poisson_disk,
//    partial_shuffle,
//                     Rng::save()/load(), Uuid::timestamp().
//    * No-heap:       string_into, hex_into, StaticAliasTable, "4d6kh3"_dice.
//    * Noise tables:  PerlinTable (faster, period 256).
//    * Added:         log_normal, triangular, geometric, gamma, beta, in_ball,
//                     rotation (quaternion), weighted_sample, password.
//    * Tools:         AliasTable, ShuffleBag, MarkovChain.
//    * Extras:        SecureRng / secure() (ChaCha8), Perlin, simplex, fractal
//    noise,
//                     "..."_uuid literals, dice with kh/kl/! suffixes.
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
module;

// Feature-test macros are not provided by `import std;`.
#include <version>

export module Random;

import std;

namespace rnd::detail {

using u32 = std::uint32_t;
using u64 = std::uint64_t;

struct U128 {
  u64 hi;
  u64 lo;
};

// Full 64x64 -> 128-bit product. A portable version is used in constant
// evaluation.
constexpr U128 mul128(u64 a, u64 b) noexcept {
#ifdef __SIZEOF_INT128__
  if !consteval {
    __extension__ typedef unsigned __int128 u128;
    const u128 p = static_cast<u128>(a) * b;
    return {static_cast<u64>(p >> 64), static_cast<u64>(p)};
  }
#endif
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

#if __has_builtin(__builtin_shufflevector)
typedef std::uint32_t u32x4 __attribute__((vector_size(16)));

// ChaCha8 block function on four lanes at once; the same output as the scalar
// code.
inline void chacha8_simd(const std::array<u32, 16> &in,
                         std::array<u32, 16> &out) noexcept {
  const u32x4 a0 = {in[0], in[1], in[2], in[3]},
              b0 = {in[4], in[5], in[6], in[7]};
  const u32x4 c0 = {in[8], in[9], in[10], in[11]},
              d0 = {in[12], in[13], in[14], in[15]};
  u32x4 a = a0, b = b0, c = c0, d = d0;
  const auto quarters = [&] {
    a += b;
    d ^= a;
    d = (d << 16) | (d >> 16);
    c += d;
    b ^= c;
    b = (b << 12) | (b >> 20);
    a += b;
    d ^= a;
    d = (d << 8) | (d >> 24);
    c += d;
    b ^= c;
    b = (b << 7) | (b >> 25);
  };
  for (int round = 0; round < 8; round += 2) {
    quarters(); // columns
    b = __builtin_shufflevector(b, b, 1, 2, 3, 0);
    c = __builtin_shufflevector(c, c, 2, 3, 0, 1);
    d = __builtin_shufflevector(d, d, 3, 0, 1, 2);
    quarters(); // diagonals
    b = __builtin_shufflevector(b, b, 3, 0, 1, 2);
    c = __builtin_shufflevector(c, c, 2, 3, 0, 1);
    d = __builtin_shufflevector(d, d, 1, 2, 3, 0);
  }
  a += a0;
  b += b0;
  c += c0;
  d += d0;
  for (int i = 0; i < 4; ++i) {
    const auto at = static_cast<std::size_t>(i);
    out[at] = a[i];
    out[at + 4] = b[i];
    out[at + 8] = c[i];
    out[at + 12] = d[i];
  }
}
#endif

// Joins two 32-bit words into one 64-bit word.
constexpr u64 join_u32(u32 high, u32 low) noexcept {
  return (static_cast<u64>(high) << 32) | low;
}

// Draws 64 uniform random bits from any URBG with an arbitrary range [min,
// max]: floor(log2(count)) bits are taken per call and surplus values are
// rejected (nothing is rejected for ranges of the form 2^k - 1).
template <std::uniform_random_bit_generator G> constexpr u64 draw_u64(G &g) {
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
  [[assume(n != 0)]];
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
// argument but ignores its high half.
template <class E> constexpr E make_engine(u64 seed_value) {
  constexpr bool output_is_32_bit =
      static_cast<u64>(E::max()) <= std::numeric_limits<u32>::max();
  if constexpr (requires { typename E::result_type; }) {
    using R = typename E::result_type;
    constexpr bool seed_gets_truncated =
        output_is_32_bit && std::numeric_limits<R>::digits > 32;
    if constexpr (seed_gets_truncated || !requires { E{seed_value}; })
      return E(static_cast<R>(seed_value ^ (seed_value >> 32)));
    else
      return E{seed_value};
  } else {
    return E{seed_value};
  }
}

// Seed sequence that takes its words from another generator. It lets split()
// fill the whole state of a child engine instead of expanding a single 64-bit
// seed.
template <class G> struct DrawnSeedSequence {
  using result_type = u32; // required by the standard engines

  G *source;

  template <class It> void generate(It first, It last) {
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

// Inverse CDF of the standard normal distribution for p in (0, 1): algorithm
// AS241 (M. Wichura, 1988). The central 85 % of the range uses only + - * /.
inline double inverse_normal_cdf(double p) noexcept {
  const auto poly = [](double x, const std::array<double, 8> &c) {
    double r = c[7];
    for (std::size_t i = 7; i-- > 0;)
      r = r * x + c[i];
    return r;
  };
  const double q = p - 0.5;
  if (std::fabs(q) <= 0.425) {
    const double r = 0.180625 - q * q;
    return q *
           poly(r, {3.3871328727963666080e+0, 1.3314166789178437745e+2,
                    1.9715909503065514427e+3, 1.3731693765509461125e+4,
                    4.5921953931549871457e+4, 6.7265770927008700853e+4,
                    3.3430575583588128105e+4, 2.5090809287301226727e+3}) /
           poly(r, {1.0, 4.2313330701600911252e+1, 6.8718700749205790830e+2,
                    5.3941960214247511077e+3, 2.1213794301586595867e+4,
                    3.9307895800092710610e+4, 2.8729085735721942674e+4,
                    5.2264952788528545610e+3});
  }
  double r = std::sqrt(-std::log(q < 0.0 ? p : 1.0 - p));
  double x = 0.0;
  if (r <= 5.0) {
    r -= 1.6;
    x = poly(r, {1.42343711074968357734e+0, 4.63033784615654529590e+0,
                 5.76949722146069140550e+0, 3.64784832476320460504e+0,
                 1.27045825245236838258e+0, 2.41780725177450611770e-1,
                 2.27238449892691845833e-2, 7.74545014278341407640e-4}) /
        poly(r, {1.0, 2.05319162663775882187e+0, 1.67638483018380384940e+0,
                 6.89767334985100004550e-1, 1.48103976427480074590e-1,
                 1.51986665636164571966e-2, 5.47593808499534494600e-4,
                 1.05075007164441684324e-9});
  } else {
    r -= 5.0;
    x = poly(r, {6.65790464350110377720e+0, 5.46378491116411436990e+0,
                 1.78482653991729133580e+0, 2.96560571828504891230e-1,
                 2.65321895265761230930e-2, 1.24266094738807843860e-3,
                 2.71155556874348757815e-5, 2.01033439929228813265e-7}) /
        poly(r, {1.0, 5.99832206555887937690e-1, 1.36929880922735805310e-1,
                 1.48753612908506148525e-2, 7.86869131145613259100e-4,
                 1.84631831751005468180e-5, 1.42151175831644588870e-7,
                 2.04426310338993978564e-15});
  }
  return q < 0.0 ? -x : x;
}

} // namespace rnd::detail

export namespace rnd {

// ----------------------------------------------------------------- concepts --

/// Integral types except bool.
template <class T>
concept integer_type =
    std::integral<T> && !std::same_as<std::remove_cv_t<T>, bool>;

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
  }
  std::unreachable();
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

struct WeightSummary {
  double total;
  std::size_t count;
};

// Validates the weights and sums them in one pass without allocating.
template <std::ranges::input_range W>
[[nodiscard]] std::expected<WeightSummary, Error>
summarize_weights(W &&weights) {
  double total = 0.0;
  std::size_t count = 0;
  for (auto &&w : weights) {
    const auto x = static_cast<double>(w);
    if (!std::isfinite(x) || x < 0.0)
      return std::unexpected{Error::invalid_weight};
    total += x;
    ++count;
  }
  if (count == 0)
    return std::unexpected{Error::empty_range};
  if (!std::isfinite(total))
    return std::unexpected{Error::invalid_weight};
  if (total <= 0.0)
    return std::unexpected{Error::zero_total_weight};
  return WeightSummary{total, count};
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
  using state_type = std::uint64_t;
  static constexpr result_type min() noexcept { return 0; }
  static constexpr result_type max() noexcept {
    return std::numeric_limits<result_type>::max();
  }

  constexpr explicit SplitMix64(std::uint64_t seed = 0) noexcept
      : state_{seed} {}

  constexpr result_type operator()() noexcept {
    state_ += 0x9E37'79B9'7F4A'7C15ull;
    std::uint64_t z = state_;
    z = (z ^ (z >> 30)) * 0xBF58'476D'1CE4'E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D0'49BB'1331'11EBull;
    return z ^ (z >> 31);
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
  constexpr void discard(unsigned long long n) noexcept {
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
  using state_type = std::array<std::uint64_t, 2>; ///< {state, increment}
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
/// It is secure ONLY with a secret 256-bit key: use SecureRng{} or
/// rnd::secure(). Seeding from a 64-bit number is for reproducible tests, never
/// for secrets. No forward secrecy or fork() protection; the implementation is
/// not audited.
class ChaCha8 {
public:
  using result_type = std::uint32_t;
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

  /// A full 256-bit key from std::random_device. Unlike entropy_seed() there is
  /// no fallback: it throws if the system cannot provide entropy.
  [[nodiscard]] static ChaCha8 from_entropy() {
    std::random_device rd;
    key_type key{};
    for (auto &word : key)
      word = static_cast<std::uint32_t>(rd());
    return ChaCha8{key};
  }

  constexpr result_type operator()() noexcept {
    if (position_ == block_.size()) {
      generate(counter_++);
      position_ = 0;
    }
    return block_[position_++];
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
    if (state[10] > 16)
      return std::unexpected{Error::invalid_state};
    // A partly consumed block implies that the counter has already advanced
    // past it.
    if (state[10] < 16 && state[8] == 0 && state[9] == 0)
      return std::unexpected{Error::invalid_state};
    std::copy_n(state.begin(), key_.size(), key_.begin());
    counter_ = detail::join_u32(state[9], state[8]);
    position_ = state[10];
    if (position_ < block_.size())
      generate(counter_ - 1);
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
#if __has_builtin(__builtin_shufflevector)
    if !consteval {
      detail::chacha8_simd(input, block_);
      return;
    }
#endif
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

using DefaultEngine = Xoshiro256StarStar;

// -------------------------------------------------------------------- seeds --

/// Deterministic seed from a string (FNV-1a + SplitMix64): rng.seed("level-1").
[[nodiscard]] constexpr std::uint64_t
seed_from(std::string_view text) noexcept {
  std::uint64_t h = 0xCBF2'9CE4'8422'2325ull;
  for (const char c : text) {
    h ^= static_cast<unsigned char>(c);
    h *= 0x0000'0100'0000'01B3ull;
  }
  return SplitMix64{h}();
}

/// Seed of an independent stream number `index` derived from `master`. It does
/// not depend on thread scheduling: rnd::Rng<> rng{rnd::stream_seed(42,
/// task_id)};
[[nodiscard]] constexpr std::uint64_t
stream_seed(std::uint64_t master, std::uint64_t index) noexcept {
  SplitMix64 mixer{master};
  return SplitMix64{mixer() ^ index}();
}

/// Non-deterministic seed: random_device + time + thread + counter.
/// NOT for secrets: without random_device it silently falls back to guessable
/// values.
[[nodiscard]] inline std::uint64_t entropy_seed() {
  static std::atomic<std::uint64_t> counter{0};
  std::uint64_t mix = 0;
  try {
    std::random_device rd;
    mix = (static_cast<std::uint64_t>(rd()) << 32) |
          static_cast<std::uint64_t>(rd());
  } catch (...) {
    // No entropy source: rely on the time, thread id and counter mixed in
    // below.
  }
  mix ^= static_cast<std::uint64_t>(
      std::chrono::high_resolution_clock::now().time_since_epoch().count());
  mix ^= std::hash<std::thread::id>{}(std::this_thread::get_id()) *
         0x9E37'79B9'7F4A'7C15ull;
  mix ^= counter.fetch_add(1, std::memory_order_relaxed) *
         0xD6E8'FEB8'6659'FD93ull;
  return SplitMix64{mix}();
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
  constexpr F limit = static_cast<F>(0x1p52);
  return v > -limit && v < limit;
}

// Dot product of one of 8 unit gradients with the offset.
template <std::floating_point F>
constexpr F grad2(std::size_t index, F dx, F dy) noexcept {
  constexpr F d = std::numbers::sqrt2_v<F> / 2;
  constexpr std::array<std::array<F, 2>, 8> gradients{
      {{1, 0}, {-1, 0}, {0, 1}, {0, -1}, {d, d}, {-d, d}, {d, -d}, {-d, -d}}};
  const auto &g = gradients[index];
  return g[0] * dx + g[1] * dy;
}

// The 3D version uses the 12 cube-edge directions; index is 0..11.
template <std::floating_point F>
constexpr F grad3(std::size_t index, F dx, F dy, F dz) noexcept {
  const F a = (index & 1u) != 0 ? F{-1} : F{1};
  const F b = (index & 2u) != 0 ? F{-1} : F{1};
  switch (index >> 2) {
  case 0:
    return a * dx + b * dy;
  case 1:
    return a * dx + b * dz;
  default:
    return a * dy + b * dz;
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

} // namespace rnd::detail

export namespace rnd {

/// 2D Perlin gradient noise in [-1, 1]; a pure function of (x, y, seed).
/// It is 0 at integer points. A NaN coordinate gives NaN; |coordinate| >= 2^52
/// gives 0.
struct PerlinNoiseFn {
  template <std::floating_point F = double>
  [[nodiscard]] constexpr F operator()(F x, F y,
                                       std::uint64_t seed = 0) const noexcept {
    if (!detail::noise_domain(x) || !detail::noise_domain(y))
      return (x != x || y != y) ? std::numeric_limits<F>::quiet_NaN() : F{0};
    const std::int64_t x0 = detail::floor_int(x), y0 = detail::floor_int(y);
    const F fx = x - static_cast<F>(x0), fy = y - static_cast<F>(y0);

    const auto fade = [](F t) {
      return t * t * t * (t * (t * F{6} - F{15}) + F{10});
    };
    const auto mix = [](F a, F b, F t) { return a + (b - a) * t; };

    const F u = fade(fx);
    const F bottom =
        mix(detail::gradient_dot(seed, x0, y0, fx, fy),
            detail::gradient_dot(seed, x0 + 1, y0, fx - F{1}, fy), u);
    const F top = mix(
        detail::gradient_dot(seed, x0, y0 + 1, fx, fy - F{1}),
        detail::gradient_dot(seed, x0 + 1, y0 + 1, fx - F{1}, fy - F{1}), u);
    return std::clamp(mix(bottom, top, fade(fy)) * std::numbers::sqrt2_v<F>,
                      F{-1}, F{1});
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

    const F s = (x + y) * skew;
    const std::int64_t i = detail::floor_int(x + s),
                       j = detail::floor_int(y + s);
    const F t = static_cast<F>(i + j) * unskew;
    const F x0 = x - (static_cast<F>(i) - t), y0 = y - (static_cast<F>(j) - t);

    // Which of the two triangles of the skewed cell contains the point.
    const std::int64_t i1 = x0 > y0 ? 1 : 0;
    const std::int64_t j1 = 1 - i1;

    const auto corner = [seed](std::int64_t cx, std::int64_t cy, F dx, F dy) {
      F falloff = F{1} / F{2} - dx * dx - dy * dy;
      if (falloff <= F{0})
        return F{0};
      falloff *= falloff;
      return falloff * falloff * detail::gradient_dot(seed, cx, cy, dx, dy);
    };
    const F sum = corner(i, j, x0, y0) +
                  corner(i + i1, j + j1, x0 - static_cast<F>(i1) + unskew,
                         y0 - static_cast<F>(j1) + unskew) +
                  corner(i + 1, j + 1, x0 - F{1} + F{2} * unskew,
                         y0 - F{1} + F{2} * unskew);
    return std::clamp(sum * F{99}, F{-1}, F{1});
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
      return (x != x || y != y || z != z) ? std::numeric_limits<F>::quiet_NaN()
                                          : F{0};
    const std::int64_t x0 = detail::floor_int(x), y0 = detail::floor_int(y),
                       z0 = detail::floor_int(z);
    const F fx = x - static_cast<F>(x0), fy = y - static_cast<F>(y0),
            fz = z - static_cast<F>(z0);

    const auto fade = [](F t) {
      return t * t * t * (t * (t * F{6} - F{15}) + F{10});
    };
    const auto mix = [](F a, F b, F t) { return a + (b - a) * t; };
    const auto corner = [&](std::int64_t i, std::int64_t j, std::int64_t k) {
      return detail::gradient_dot(
          seed, x0 + i, y0 + j, z0 + k, fx - static_cast<F>(i),
          fy - static_cast<F>(j), fz - static_cast<F>(k));
    };

    const F u = fade(fx), v = fade(fy);
    const F front = mix(mix(corner(0, 0, 0), corner(1, 0, 0), u),
                        mix(corner(0, 1, 0), corner(1, 1, 0), u), v);
    const F back = mix(mix(corner(0, 0, 1), corner(1, 0, 1), u),
                       mix(corner(0, 1, 1), corner(1, 1, 1), u), v);
    // The raw maximum is about 1.03635.
    return std::clamp(mix(front, back, fade(fz)) * static_cast<F>(0.964L),
                      F{-1}, F{1});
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

    const F s = (x + y + z) * skew;
    const std::int64_t i = detail::floor_int(x + s),
                       j = detail::floor_int(y + s),
                       k = detail::floor_int(z + s);
    const F t = static_cast<F>(i + j + k) * unskew;
    const F x0 = x - (static_cast<F>(i) - t), y0 = y - (static_cast<F>(j) - t),
            z0 = z - (static_cast<F>(k) - t);

    // Corner at lattice offset (a, b, c); `step` is the number of the corner,
    // 0..3.
    const auto corner = [&](std::int64_t a, std::int64_t b, std::int64_t c,
                            int step) {
      const F shift = static_cast<F>(step) * unskew;
      const F dx = x0 - static_cast<F>(a) + shift;
      const F dy = y0 - static_cast<F>(b) + shift;
      const F dz = z0 - static_cast<F>(c) + shift;
      F falloff = F{1} / F{2} - dx * dx - dy * dy - dz * dz;
      if (falloff <= F{0})
        return F{0};
      falloff *= falloff;
      return falloff * falloff *
             detail::gradient_dot(seed, i + a, j + b, k + c, dx, dy, dz);
    };

    // Ranks of the coordinates choose which of the six tetrahedra contains the
    // point.
    const int rx = static_cast<int>(x0 >= y0) + static_cast<int>(x0 >= z0);
    const int ry = static_cast<int>(y0 > x0) + static_cast<int>(y0 >= z0);
    const int rz = static_cast<int>(z0 > x0) + static_cast<int>(z0 > y0);

    const F sum = corner(0, 0, 0, 0) + corner(rx >= 2, ry >= 2, rz >= 2, 1) +
                  corner(rx >= 1, ry >= 1, rz >= 1, 2) + corner(1, 1, 1, 3);
    // The raw maximum is about 1 / 76.88.
    return std::clamp(sum * static_cast<F>(76.8L), F{-1}, F{1});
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
      return (x != x || y != y) ? std::numeric_limits<F>::quiet_NaN() : F{0};
    const std::int64_t x0 = detail::floor_int(x), y0 = detail::floor_int(y);
    const F fx = x - static_cast<F>(x0), fy = y - static_cast<F>(y0);
    const std::size_t xi = cell(x0), yi = cell(y0);
    const auto corner = [&](std::size_t i, std::size_t j) {
      return detail::grad2(perm_[perm_[xi + i] + yi + j] & 7u,
                           fx - static_cast<F>(i), fy - static_cast<F>(j));
    };
    const F u = fade(fx);
    const F bottom = mix(corner(0, 0), corner(1, 0), u);
    const F top = mix(corner(0, 1), corner(1, 1), u);
    return std::clamp(mix(bottom, top, fade(fy)) * std::numbers::sqrt2_v<F>,
                      F{-1}, F{1});
  }

  template <std::floating_point F = double>
  [[nodiscard]] constexpr F noise_3d(F x, F y, F z) const noexcept {
    if (!detail::noise_domain(x) || !detail::noise_domain(y) ||
        !detail::noise_domain(z))
      return (x != x || y != y || z != z) ? std::numeric_limits<F>::quiet_NaN()
                                          : F{0};
    const std::int64_t x0 = detail::floor_int(x), y0 = detail::floor_int(y),
                       z0 = detail::floor_int(z);
    const F fx = x - static_cast<F>(x0), fy = y - static_cast<F>(y0),
            fz = z - static_cast<F>(z0);
    const std::size_t xi = cell(x0), yi = cell(y0), zi = cell(z0);
    const auto corner = [&](std::size_t i, std::size_t j, std::size_t k) {
      const std::size_t h = perm_[perm_[perm_[xi + i] + yi + j] + zi + k];
      return detail::grad3(h % 12, fx - static_cast<F>(i),
                           fy - static_cast<F>(j), fz - static_cast<F>(k));
    };
    const F u = fade(fx), v = fade(fy);
    const F front = mix(mix(corner(0, 0, 0), corner(1, 0, 0), u),
                        mix(corner(0, 1, 0), corner(1, 1, 0), u), v);
    const F back = mix(mix(corner(0, 0, 1), corner(1, 0, 1), u),
                       mix(corner(0, 1, 1), corner(1, 1, 1), u), v);
    return std::clamp(mix(front, back, fade(fz)) * static_cast<F>(0.964L),
                      F{-1}, F{1});
  }

private:
  static constexpr std::size_t cell(std::int64_t v) noexcept {
    return static_cast<std::size_t>(static_cast<std::uint64_t>(v) & 255u);
  }
  template <class F> static constexpr F fade(F t) noexcept {
    return t * t * t * (t * (t * F{6} - F{15}) + F{10});
  }
  template <class F> static constexpr F mix(F a, F b, F t) noexcept {
    return a + (b - a) * t;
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
  F sum = 0, amplitude = 1, norm = 0;
  for (unsigned i = 0; i < octaves; ++i) {
    sum += amplitude * std::invoke_r<F>(noise, x, y, z, stream_seed(seed, i));
    norm += amplitude < F{0} ? -amplitude : amplitude;
    amplitude *= persistence;
    x *= lacunarity;
    y *= lacunarity;
    z *= lacunarity;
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
  F sum = 0, amplitude = 1, norm = 0;
  for (unsigned i = 0; i < octaves; ++i) {
    sum += amplitude * std::invoke_r<F>(noise, x, y, stream_seed(seed, i));
    norm += amplitude < F{0} ? -amplitude : amplitude;
    amplitude *= persistence;
    x *= lacunarity;
    y *= lacunarity;
  }
  return norm > F{0} ? sum / norm : F{0};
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
  [[nodiscard]] constexpr bool is_nil() const noexcept {
    return *this == nil();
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
  parse(std::string_view text) {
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

  /// Creation time stored in a version 7 UUID; nullopt for other versions.
  [[nodiscard]] constexpr std::optional<
      std::chrono::sys_time<std::chrono::milliseconds>>
  timestamp() const noexcept {
    if (version() != 7)
      return std::nullopt;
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
  template <std::uniform_random_bit_generator G>
  [[nodiscard]] Uuid operator()(G &g,
                                std::chrono::system_clock::time_point time =
                                    std::chrono::system_clock::now()) {
    constexpr std::uint64_t counter_limit = std::uint64_t{1} << 42;
    // The top counter bit is kept clear on re-seeding, leaving 2^41 increments
    // of headroom.
    constexpr std::uint64_t counter_seed_mask = (counter_limit >> 1) - 1;

    const auto since_epoch =
        std::chrono::duration_cast<std::chrono::milliseconds>(
            time.time_since_epoch())
            .count();
    const auto now_ms = since_epoch < 0
                            ? std::uint64_t{0}
                            : static_cast<std::uint64_t>(since_epoch);

    if (!started_ || now_ms > ms_) {
      started_ = true;
      ms_ = now_ms;
      counter_ = detail::draw_u64(g) & counter_seed_mask;
    } else if (++counter_ >= counter_limit) {
      // Counter exhausted inside one millisecond: borrow the next one.
      ++ms_;
      counter_ = detail::draw_u64(g) & counter_seed_mask;
    }

    const std::uint64_t c = counter_;
    const std::uint64_t tail = detail::draw_u64(g);
    Uuid u;
    for (std::size_t i = 0; i < 6; ++i)
      u.bytes[i] = static_cast<std::uint8_t>(ms_ >> (8 * (5 - i)));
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

private:
  std::uint64_t ms_ = 0;
  std::uint64_t counter_ = 0;
  bool started_ = false;
};

} // namespace rnd

/// std::format("{}", uuid). Optional flags come first: X - uppercase, B -
/// braces. The usual string options may follow them: "{:X}", "{:XB}", "{:B>40}"
/// (B is a fill here).
template <>
struct std::formatter<rnd::Uuid> : std::formatter<std::string_view> {
  bool uppercase = false;
  bool braces = false;

  constexpr auto parse(std::format_parse_context &ctx) {
    auto it = ctx.begin();
    // A letter followed by an alignment character is a fill character, not a
    // flag.
    const auto is_flag = [&](char c) {
      if (it == ctx.end() || *it != c)
        return false;
      const auto next = it + 1;
      return next == ctx.end() ||
             (*next != '<' && *next != '>' && *next != '^');
    };
    for (;; ++it) {
      if (is_flag('X'))
        uppercase = true;
      else if (is_flag('B'))
        braces = true;
      else
        break;
    }
    ctx.advance_to(it);
    return std::formatter<std::string_view>::parse(ctx);
  }

  template <class Context> auto format(const rnd::Uuid &u, Context &ctx) const {
    std::array<char, 38> text{};
    text.front() = '{';
    text.back() = '}';
    u.write(std::span{text}.subspan<1, 36>(), uppercase);
    const std::string_view full{text.data(), text.size()};
    return std::formatter<std::string_view>::format(
        braces ? full : full.substr(1, 36), ctx);
  }
};

/// std::unordered_map<rnd::Uuid, T>
template <> struct std::hash<rnd::Uuid> {
  std::size_t operator()(const rnd::Uuid &u) const noexcept {
    const auto w = std::bit_cast<std::array<std::uint64_t, 2>>(u.bytes);
    return static_cast<std::size_t>(w[0] ^ (w[1] * 0x9E37'79B9'7F4A'7C15ull));
  }
};

export namespace rnd {

/// Precomputed cumulative weights: O(n) construction, O(log n) selection.
/// Use it when many draws are made from the same weights; for a single draw
/// Rng::weighted_index / Rng::weighted_choice need no allocation at all.
/// Works with any std::uniform_random_bit_generator.
class WeightedIndex {
public:
  template <std::ranges::input_range W>
    requires std::convertible_to<std::ranges::range_reference_t<W>, double>
  [[nodiscard]] static std::expected<WeightedIndex, Error> make(W &&weights) {
    std::vector<double> cumulative;
    if constexpr (std::ranges::sized_range<W>)
      cumulative.reserve(static_cast<std::size_t>(std::ranges::size(weights)));
    double total = 0.0;
    for (auto &&w : weights) {
      const auto x = static_cast<double>(w);
      if (!std::isfinite(x) || x < 0.0)
        return std::unexpected{Error::invalid_weight};
      total += x;
      cumulative.push_back(total);
    }
    if (cumulative.empty())
      return std::unexpected{Error::empty_range};
    if (!std::isfinite(total))
      return std::unexpected{Error::invalid_weight};
    if (total <= 0.0)
      return std::unexpected{Error::zero_total_weight};
    return WeightedIndex{std::move(cumulative)};
  }

  [[nodiscard]] std::size_t size() const noexcept { return cumulative_.size(); }
  [[nodiscard]] double total() const noexcept { return cumulative_.back(); }

  template <std::uniform_random_bit_generator G>
  [[nodiscard]] std::size_t operator()(G &g) const {
    double target = detail::to_unit<double>(detail::draw_u64(g)) * total();
    // Rounding may produce total() itself, which could select a trailing zero
    // weight.
    if (target >= total())
      target = std::nextafter(total(), 0.0);
    const auto it = std::ranges::upper_bound(cumulative_, target);
    return std::min<std::size_t>(
        static_cast<std::size_t>(it - cumulative_.begin()),
        cumulative_.size() - 1);
  }

private:
  explicit WeightedIndex(std::vector<double> cumulative) noexcept
      : cumulative_{std::move(cumulative)} {}
  std::vector<double> cumulative_;
};

} // namespace rnd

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
  // fraction. The bias is at most n / 2^64.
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
  template <std::ranges::input_range W>
    requires std::convertible_to<std::ranges::range_reference_t<W>, double>
  [[nodiscard]] static std::expected<AliasTable, Error> make(W &&weights) {
    std::vector<double> scaled;
    for (auto &&w : weights)
      scaled.push_back(static_cast<double>(w));
    const auto summary = detail::summarize_weights(scaled);
    if (!summary)
      return std::unexpected{summary.error()};

    const std::size_t n = scaled.size();
    const auto heaviest = static_cast<std::size_t>(
        std::ranges::max_element(scaled) - scaled.begin());
    for (double &x : scaled)
      x = x / summary->total * static_cast<double>(n);
    std::vector<std::size_t> work(n);
    std::vector<detail::AliasColumn> columns(n);
    detail::build_alias(scaled, work, columns, heaviest);
    return AliasTable{std::move(columns)};
  }

  [[nodiscard]] std::size_t size() const noexcept { return columns_.size(); }

  template <std::uniform_random_bit_generator G>
  [[nodiscard]] std::size_t operator()(G &g) const {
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
    std::size_t heaviest = 0;
    for (std::size_t i = 0; i < N; ++i) {
      // Written without std::isfinite, which is not constexpr everywhere yet.
      if (!(weights[i] >= 0.0 &&
            weights[i] <= std::numeric_limits<double>::max()))
        return std::unexpected{Error::invalid_weight};
      if (weights[i] > std::numeric_limits<double>::max() - total)
        return std::unexpected{Error::invalid_weight};
      total += weights[i];
      if (weights[i] > weights[heaviest])
        heaviest = i;
    }
    if (total <= 0.0)
      return std::unexpected{Error::zero_total_weight};
    std::array<double, N> scaled{};
    for (std::size_t i = 0; i < N; ++i)
      scaled[i] = weights[i] / total * static_cast<double>(N);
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

/// Weighted selection with weights that change: set() and a draw are O(log n).
/// A sum tree, so repeated updates accumulate no rounding drift.
class DynamicWeightedIndex {
public:
  template <std::ranges::input_range W>
    requires std::convertible_to<std::ranges::range_reference_t<W>, double>
  [[nodiscard]] static std::expected<DynamicWeightedIndex, Error>
  make(W &&weights) {
    std::vector<double> values;
    for (auto &&w : weights)
      values.push_back(static_cast<double>(w));
    if (values.empty())
      return std::unexpected{Error::empty_range};
    DynamicWeightedIndex out;
    out.size_ = values.size();
    out.leaves_ = std::bit_ceil(values.size());
    out.tree_.assign(2 * out.leaves_, 0.0);
    for (std::size_t i = 0; i < values.size(); ++i) {
      if (!(values[i] >= 0.0 && std::isfinite(values[i])))
        return std::unexpected{Error::invalid_weight};
      out.tree_[out.leaves_ + i] = values[i];
    }
    for (std::size_t node = out.leaves_ - 1; node > 0; --node)
      out.tree_[node] = out.tree_[2 * node] + out.tree_[2 * node + 1];
    if (!std::isfinite(out.total()))
      return std::unexpected{Error::invalid_weight};
    return out; // an all-zero table is allowed: weights may be set later
  }

  [[nodiscard]] std::size_t size() const noexcept { return size_; }
  [[nodiscard]] double total() const noexcept { return tree_[1]; }
  [[nodiscard]] double weight(std::size_t i) const noexcept {
    return i < size_ ? tree_[leaves_ + i] : 0.0;
  }

  [[nodiscard]] std::expected<void, Error> set(std::size_t i,
                                               double w) noexcept {
    if (i >= size_)
      return std::unexpected{Error::out_of_range};
    if (!(w >= 0.0 && std::isfinite(w)))
      return std::unexpected{Error::invalid_weight};
    const double old = tree_[leaves_ + i];
    update(i, w);
    if (!std::isfinite(total())) {
      update(i, old);
      return std::unexpected{Error::invalid_weight};
    }
    return {};
  }

  /// Error::zero_total_weight when nothing can be drawn.
  template <std::uniform_random_bit_generator G>
  [[nodiscard]] std::expected<std::size_t, Error> operator()(G &g) const {
    if (!(total() > 0.0))
      return std::unexpected{Error::zero_total_weight};
    double target = detail::to_unit<double>(detail::draw_u64(g)) * total();
    std::size_t node = 1;
    while (node < leaves_) {
      node *= 2;
      // Never descend into an empty subtree, whatever rounding does to
      // `target`.
      if (target >= tree_[node] && tree_[node + 1] > 0.0)
        target -= tree_[node++];
    }
    return node - leaves_;
  }

private:
  DynamicWeightedIndex() = default;
  void update(std::size_t i, double w) noexcept {
    std::size_t node = leaves_ + i;
    tree_[node] = w;
    for (node /= 2; node > 0; node /= 2)
      tree_[node] = tree_[2 * node] + tree_[2 * node + 1];
  }
  std::vector<double> tree_;
  std::size_t size_ = 0;
  std::size_t leaves_ = 0;
};

// --------------------------------------------------------------------- dice --

/// A validated dice expression "[N]dM[!][(kh|kl)[K]][(+|-)X]". Only parse() and
/// the _dice literal create one, so rolling it cannot fail.
class DiceSpec {
public:
  [[nodiscard]] static constexpr std::expected<DiceSpec, Error>
  parse(std::string_view text) {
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
      d.highest_ = eat('h');
      if (!d.highest_ && !eat('l'))
        return std::unexpected{Error::parse_error};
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

namespace rnd::detail {

// Open-addressing hash map (linear probing, backward-shift deletion) used by
// DistinctStream. Key 0 marks an empty bucket: a sparse Fisher-Yates shuffle
// only stores slots that lie ahead of the cursor, so slot 0 is never stored.
class SlotMap {
public:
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
      it.view_->fetch();
      return !it.view_->current_.has_value();
    }

  private:
    GenerateView *view_ = nullptr;
  };

  GenerateView() = default;
  explicit GenerateView(S state) : state_{std::move(state)} {}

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
  DistinctStream(G *owner, std::uint64_t bound, std::size_t reserve_hint)
      : rng_{owner}, last_{bound == 0 ? 0 : bound - 1}, done_{bound == 0} {
    displaced_.reserve(
        static_cast<std::size_t>(std::min<std::uint64_t>(reserve_hint, bound)));
  }

  /// Distinct values from [0, last]; unlike a size, `last` can describe all
  /// 2^64 values.
  [[nodiscard]] static DistinctStream inclusive(G *owner, std::uint64_t last,
                                                std::size_t reserve_hint) {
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
                  ? rng_->next_u64()
                  : rng_->below(span + 1));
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

  /// Entropy-keyed engines (ChaCha8) hold a secret: copying one would silently
  /// repeat its output, so such an Rng is move-only. Write `auto& r =
  /// rnd::secure();`.
  static constexpr bool is_secure = requires { Engine::from_entropy(); };

  Rng(const Rng &)
    requires(!is_secure)
  = default;
  Rng &operator=(const Rng &)
    requires(!is_secure)
  = default;
  Rng(Rng &&) = default;
  Rng &operator=(Rng &&) = default;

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
  explicit Rng(S &seq) : engine_(seq) {}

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
  void seed(S &seq) {
    engine_ = Engine(seq);
  }

  /// Engine access (deducing this: preserves the const/ref category).
  [[nodiscard]] constexpr auto &&engine(this auto &&self) noexcept {
    return std::forward<decltype(self)>(self).engine_;
  }

  /// A new generator seeded from this one. Engines that accept a seed sequence
  /// or a key of 32-bit words get as many words as they ask for; others get a
  /// 64-bit seed.
  [[nodiscard]] Rng split()
    requires std::constructible_from<Engine, std::uint64_t>
  {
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

  /// A copy that has "jumped" ahead (xoshiro): non-overlapping streams for
  /// parallel tasks.
  [[nodiscard]] constexpr Rng jumped(this Rng self, unsigned times = 1)
    requires requires(Engine &e) { e.jump(); }
  {
    while (times--)
      self.engine_.jump();
    return self;
  }

  /// Like jumped(), but with long jumps (2^192 steps each).
  [[nodiscard]] constexpr Rng long_jumped(this Rng self, unsigned times = 1)
    requires requires(Engine &e) { e.long_jump(); }
  {
    while (times--)
      self.engine_.long_jump();
    return self;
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
  [[nodiscard]] constexpr std::expected<void, Error>
  set_state(const auto &state)
    requires serializable_engine<Engine>
  {
    return engine_.set_state(state);
  }

  /// The state as a hex string, for save files. Not offered for secure
  /// generators.
  [[nodiscard]] std::string save() const
    requires(serializable_engine<Engine> && !is_secure)
  {
    auto state = engine_.get_state();
    std::string out;
    for_each_word(state, [&](auto &word) {
      out += std::format("{:0{}x}", word, 2 * sizeof(word));
    });
    return out;
  }

  /// Restores save(). On any error the generator is left unchanged.
  [[nodiscard]] std::expected<void, Error> load(std::string_view text)
    requires(serializable_engine<Engine> && !is_secure)
  {
    typename Engine::state_type state{};
    std::size_t at = 0;
    bool ok = true;
    for_each_word(state, [&](auto &word) {
      for (std::size_t i = 0; i < 2 * sizeof(word) && ok; ++i, ++at) {
        const int digit = at < text.size() ? detail::hex_value(text[at]) : -1;
        ok = digit >= 0;
        if (ok)
          word = static_cast<std::remove_reference_t<decltype(word)>>(
              (word << 4) | static_cast<unsigned>(digit));
      }
    });
    if (!ok || at != text.size())
      return std::unexpected{Error::parse_error};
    return engine_.set_state(state);
  }

  friend constexpr bool operator==(const Rng &a, const Rng &b)
    requires std::equality_comparable<Engine>
  {
    return a.engine_ == b.engine_;
  }

  // ---- raw bits ----

  constexpr result_type operator()() { return next_u64(); }
  [[nodiscard]] constexpr std::uint64_t next_u64() {
    return detail::draw_u64(engine_);
  }
  [[nodiscard]] constexpr std::uint32_t next_u32() {
    return static_cast<std::uint32_t>(next_u64() >> 32);
  }
  constexpr void discard(std::size_t n) {
    while (n--)
      (void)next_u64();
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

  /// Syntactic sugar (C++23 multidimensional subscript): rng[1, 6],
  /// rng[0.0, 1.0].
  template <integer_type T> [[nodiscard]] constexpr T operator[](T lo, T hi) {
    return integer(lo, hi);
  }
  template <std::floating_point F>
  [[nodiscard]] constexpr F operator[](F lo, F hi) {
    return real(lo, hi);
  }

  // ---- floating point ----

  /// [0, 1)
  template <std::floating_point F = double> [[nodiscard]] constexpr F unit() {
    return detail::to_unit<F>(next_u64());
  }

  /// [lo, hi); returns lo if lo == hi.
  template <std::floating_point F> [[nodiscard]] constexpr F real(F lo, F hi) {
    if (hi < lo)
      std::swap(lo, hi);
    if (lo == hi)
      return lo;
    const F u = unit<F>();
    const F width = hi - lo;
    // The width of a huge range overflows to infinity; interpolate in that
    // case.
    const F result = width <= std::numeric_limits<F>::max()
                         ? lo + width * u
                         : std::lerp(lo, hi, u);
    // Rounding may produce hi itself, which lies outside [lo, hi).
    if (result >= hi)
      return std::nextafter(hi, lo);
    return result;
  }

  /// Normal distribution by inversion (AS241). Every value consumes exactly one
  /// next_u64(), so normal(), normal_pair(), fill_normals() and normals()
  /// produce the same sequence from the same state. Computed in double
  /// precision.
  template <std::floating_point F = double>
  [[nodiscard]] F normal(F mean = 0, F stddev = 1) {
    // The midpoint of one of 2^52 cells: strictly inside (0, 1).
    const double p = (static_cast<double>(next_u64() >> 12) + 0.5) * 0x1p-52;
    return mean + stddev * static_cast<F>(detail::inverse_normal_cdf(p));
  }

  /// The same as two calls of normal().
  template <std::floating_point F = double>
  [[nodiscard]] std::array<F, 2> normal_pair(F mean = 0, F stddev = 1) {
    const F first = normal<F>(mean, stddev);
    return {first, normal<F>(mean, stddev)};
  }

  /// Fills an existing buffer with normal values; no allocation.
  template <std::floating_point F, std::ranges::output_range<F> R>
    requires std::same_as<std::ranges::range_value_t<R>, F>
  void fill_normals(R &&out, F mean, F stddev) {
    for (auto &&x : out)
      x = normal<F>(mean, stddev);
  }

  /// Exponential distribution with parameter lambda.
  template <std::floating_point F = double>
  [[nodiscard]] F exponential(F lambda = 1) {
    return -std::log(F{1} - unit<F>()) / lambda;
  }

  /// Any distribution from <random>:
  /// rng.draw(std::poisson_distribution<>{4.0}).
  template <class Distribution>
    requires std::invocable<Distribution, Rng &>
  [[nodiscard]] decltype(auto) draw(Distribution &&dist) {
    return std::forward<Distribution>(dist)(*this);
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

  /// true with probability 1/n.
  [[nodiscard]] constexpr bool one_in(std::uint64_t n) {
    return n <= 1 || below(n) == 0;
  }

  // ---- geometry ----

  /// A point on the unit circle.
  template <std::floating_point F = double>
  [[nodiscard]] std::array<F, 2> on_circle() {
    const F a = real<F>(0, F{2} * std::numbers::pi_v<F>);
    return {std::cos(a), std::sin(a)};
  }

  /// A point inside a disk of the given radius (uniform by area).
  template <std::floating_point F = double>
  [[nodiscard]] std::array<F, 2> in_disk(F radius = 1) {
    const F r = radius * std::sqrt(unit<F>());
    const F a = real<F>(0, F{2} * std::numbers::pi_v<F>);
    return {r * std::cos(a), r * std::sin(a)};
  }

  /// A point on the unit sphere (uniform).
  template <std::floating_point F = double>
  [[nodiscard]] std::array<F, 3> on_sphere() {
    const F z = real<F>(-1, 1);
    const F a = real<F>(0, F{2} * std::numbers::pi_v<F>);
    const F s = std::sqrt(std::max(F{0}, F{1} - z * z));
    return {s * std::cos(a), s * std::sin(a), z};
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
      return static_cast<V>(std::ranges::begin(r)[random_offset(n)]);
    } else {
      std::optional<V> picked;
      std::uint64_t seen = 0;
      for (auto &&x : r)
        if (below(++seen) == 0)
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
    return std::reference_wrapper<
        std::remove_reference_t<std::ranges::range_reference_t<R>>>{
        std::ranges::begin(r)[random_offset(n)]};
  }

  /// Like choice, but with a fallback value for an empty range.
  template <std::ranges::input_range R>
  [[nodiscard]] constexpr std::ranges::range_value_t<R>
  choice_or(R &&r, std::ranges::range_value_t<R> fallback) {
    return choice(std::forward<R>(r)).value_or(std::move(fallback));
  }

  /// An iterator to a random element (borrowed ranges only, so it cannot
  /// dangle).
  template <std::ranges::forward_range R>
    requires std::ranges::borrowed_range<R>
  [[nodiscard]] constexpr std::expected<std::ranges::iterator_t<R>, Error>
  choice_iter(R &&r) {
    const auto n = std::ranges::distance(
        r); // range_difference_t<R>, may be wider than size_t
    if (n == 0)
      return std::unexpected{Error::empty_range};
    if (!fits_u64(n))
      return std::unexpected{Error::out_of_range};
    return std::ranges::next(std::ranges::begin(r), random_offset(n));
  }

  /// k picks with replacement (Python's random.choices).
  template <std::ranges::random_access_range R>
    requires std::ranges::sized_range<R>
  [[nodiscard]] std::expected<std::vector<std::ranges::range_value_t<R>>, Error>
  choices(R &&r, std::size_t k) {
    using V = std::ranges::range_value_t<R>;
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
    for (D i = 0; i < count; ++i)
      std::ranges::iter_swap(
          first + i,
          first + i + static_cast<D>(below(static_cast<std::uint64_t>(n - i))));
    return first + count;
  }

  /// A random permutation of 0..n-1.
  [[nodiscard]] std::vector<std::size_t> permutation(std::size_t n) {
    auto p = std::views::iota(0uz, n) | std::ranges::to<std::vector>();
    shuffle(p);
    return p;
  }

  /// k elements taken from distinct positions, in random order (single-pass
  /// reservoir sampling). If k exceeds the size, all elements are returned.
  template <std::ranges::input_range R>
  [[nodiscard]] std::vector<std::ranges::range_value_t<R>>
  sample(R &&r, std::size_t k) {
    using V = std::ranges::range_value_t<R>;
    std::vector<V> out;
    if (k == 0)
      return out;
    if constexpr (std::ranges::sized_range<R>)
      out.reserve(std::min<std::size_t>(
          k, static_cast<std::size_t>(std::ranges::size(r))));
    std::size_t seen = 0;
    for (auto &&x : r) {
      if (out.size() < k) {
        out.emplace_back(std::forward<decltype(x)>(x));
      } else if (const std::size_t j = below(seen + 1); j < k) {
        out[j] = std::forward<decltype(x)>(x);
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
                                      std::size_t reserve_hint = 0) {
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
    using Stream = DistinctStream<Rng>;
    return GenerateView<Stream>{
               Stream::inclusive(this, span, static_cast<std::size_t>(k))} |
           std::views::take(static_cast<std::ptrdiff_t>(k)) |
           std::views::transform(
               [base](std::uint64_t i) { return static_cast<T>(base + i); }) |
           std::ranges::to<std::vector>();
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
            return pick_weighted(weights, s.total);
          });
    } else {
      return WeightedIndex::make(std::forward<W>(weights))
          .transform([this](const WeightedIndex &w) { return w(*this); });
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
    const auto item_count = static_cast<std::size_t>(std::ranges::size(items));
    const auto at = [&](std::size_t index) {
      return static_cast<V>(std::ranges::begin(
          items)[static_cast<std::ranges::range_difference_t<I>>(index)]);
    };
    if constexpr (std::ranges::forward_range<W>) {
      const auto summary = detail::summarize_weights(weights);
      if (!summary)
        return std::unexpected{summary.error()};
      if (summary->count != item_count)
        return std::unexpected{Error::size_mismatch};
      return at(pick_weighted(weights, summary->total));
    } else {
      return WeightedIndex::make(std::forward<W>(weights))
          .and_then([&](const WeightedIndex &w) -> std::expected<V, Error> {
            if (w.size() != item_count)
              return std::unexpected{Error::size_mismatch};
            return at(w(*this));
          });
    }
  }

  // ---- value streams and arrays ----

  /// An infinite lazy stream: for (int x : rng.integers(1, 6) |
  /// std::views::take(10)). The Rng must outlive the view.
  template <integer_type T> [[nodiscard]] auto integers(T lo, T hi) {
    return GenerateView<IntegerStream<Rng, T>>{
        IntegerStream<Rng, T>{this, lo, hi}};
  }

  template <std::floating_point F> [[nodiscard]] auto reals(F lo, F hi) {
    return GenerateView<RealStream<Rng, F>>{RealStream<Rng, F>{this, lo, hi}};
  }

  /// Infinite lazy stream of normally distributed values. The Rng must outlive
  /// the view.
  template <std::floating_point F = double>
  [[nodiscard]] auto normals(F mean = 0, F stddev = 1) {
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
    std::ranges::generate(out, [&] { return real(lo, hi); });
    return out;
  }

#ifdef __cpp_lib_mdspan // libstdc++ 15 has no <mdspan>
  /// Fills a 2D mdspan with random numbers from [lo, hi).
  template <std::floating_point F, class Extents, class Layout, class Accessor>
    requires(Extents::rank() == 2)
  constexpr void fill(std::mdspan<F, Extents, Layout, Accessor> matrix,
                      std::type_identity_t<F> lo = 0,
                      std::type_identity_t<F> hi = 1) {
    using index_type = typename Extents::index_type;
    // The inner loop runs over the contiguous dimension to stay cache-friendly.
    if constexpr (std::same_as<Layout, std::layout_left>) {
      for (index_type j = 0; j < matrix.extent(1); ++j)
        for (index_type i = 0; i < matrix.extent(0); ++i)
          matrix[i, j] = real<F>(lo, hi); // C++23: multidimensional operator[]
    } else {
      for (index_type i = 0; i < matrix.extent(0); ++i)
        for (index_type j = 0; j < matrix.extent(1); ++j)
          matrix[i, j] = real<F>(lo, hi);
    }
  }
#endif

  /// Fills an existing buffer with integers from [lo, hi]; no allocation.
  template <integer_type T, std::ranges::output_range<T> R>
    requires std::same_as<std::ranges::range_value_t<R>, T>
  constexpr void fill_integers(R &&out, T lo, T hi) {
    for (auto &&x : out)
      x = integer(lo, hi);
  }

  /// Fills an existing buffer with reals from [lo, hi); no allocation.
  template <std::floating_point F, std::ranges::output_range<F> R>
    requires std::same_as<std::ranges::range_value_t<R>, F>
  constexpr void fill_reals(R &&out, F lo, F hi) {
    for (auto &&x : out)
      x = real(lo, hi);
  }

  /// sample() into an existing buffer: takes up to size(out) elements from
  /// distinct positions of `in`, in random order. Returns how many were
  /// written. `in` and `out` must not overlap.
  template <std::ranges::input_range R, std::ranges::random_access_range Out>
    requires std::ranges::sized_range<Out> &&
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
    std::size_t seen = 0;
    for (auto &&x : in) {
      if (seen < k)
        first[static_cast<D>(seen)] = std::forward<decltype(x)>(x);
      else if (const std::size_t j = below(seen + 1); j < k)
        first[static_cast<D>(j)] = std::forward<decltype(x)>(x);
      ++seen;
    }
    const std::size_t written = std::min(seen, k);
    shuffle(std::ranges::subrange(first, first + static_cast<D>(written)));
    return written;
  }

  // ---- bytes, strings, identifiers ----

  /// Fills a buffer with random bytes (the result does not depend on platform
  /// endianness).
  constexpr void fill_bytes(std::span<std::byte> out) {
    while (!out.empty()) {
      std::uint64_t w = next_u64();
      if constexpr (std::endian::native == std::endian::big)
        w = std::byteswap(w);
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
  /// terminating zero. Error::empty_range for an empty alphabet.
  [[nodiscard]] constexpr std::expected<void, Error>
  string_into(std::span<char> out, std::string_view chars = charset::alnum) {
    if (chars.empty())
      return std::unexpected{Error::empty_range};
    const std::uint64_t n = chars.size();
    if (n == 1) {
      std::ranges::fill(out, chars.front());
      return {};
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
    return {};
  }

  /// Fills the whole buffer with random lowercase hex digits.
  constexpr void hex_into(std::span<char> out) {
    (void)string_into(out, charset::hex_lower);
  }

  /// A string of characters from the alphabet (default [0-9a-zA-Z]). Empty for
  /// an empty alphabet.
  [[nodiscard]] std::string string(std::size_t length,
                                   std::string_view chars = charset::alnum) {
    std::string out;
    if (chars.empty())
      return out;
    // The callback receives exactly `length`, not the capacity of the string.
    out.resize_and_overwrite(length, [&](char *buf, std::size_t count) {
      (void)string_into({buf, count}, chars);
      return count;
    });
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
    if constexpr (std::endian::native == std::endian::big)
      for (auto &word : words)
        word = std::byteswap(word);
    Uuid u{std::bit_cast<std::array<std::uint8_t, 16>>(words)};
    u.bytes[6] = static_cast<std::uint8_t>((u.bytes[6] & 0x0F) | 0x40);
    u.bytes[8] = static_cast<std::uint8_t>((u.bytes[8] & 0x3F) | 0x80);
    return u;
  }

  /// A version 7 UUID for the given time; depends only on the engine state and
  /// `time`. For monotonic values use rnd::uuid_v7() or a UuidV7Generator.
  [[nodiscard]] Uuid uuid_v7(std::chrono::system_clock::time_point time) {
    return UuidV7Generator{}(*this, time);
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

  /// A random duration from [lo, hi]; the types are unified: rng.duration(1s,
  /// 500ms).
  template <class R1, class P1, class R2, class P2>
  [[nodiscard]] auto duration(std::chrono::duration<R1, P1> lo,
                              std::chrono::duration<R2, P2> hi) {
    using D = std::common_type_t<std::chrono::duration<R1, P1>,
                                 std::chrono::duration<R2, P2>>;
    const D a = lo, b = hi;
    if constexpr (integer_type<typename D::rep>)
      return D{integer(a.count(), b.count())};
    else
      return D{real(a.count(), b.count())};
  }

  // ---- more distributions ----

  /// exp(normal(mu, sigma)).
  template <std::floating_point F = double>
  [[nodiscard]] F log_normal(F mu = 0, F sigma = 1) {
    return std::exp(normal<F>(mu, sigma));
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
    if (u < (mode - lo) / width)
      return lo + std::sqrt(u * width * (mode - lo));
    return hi - std::sqrt((1.0 - u) * width * (hi - mode));
  }

  /// Number of failures before the first success; p in (0, 1]. Saturates at
  /// UINT64_MAX.
  [[nodiscard]] std::expected<std::uint64_t, Error> geometric(double p) {
    if (!(p > 0.0 && p <= 1.0))
      return std::unexpected{Error::out_of_range};
    if (p == 1.0)
      return std::uint64_t{0};
    const double v =
        std::floor(std::log(1.0 - unit<double>()) / std::log1p(-p));
    if (v >= 0x1p64)
      return std::numeric_limits<std::uint64_t>::max();
    return static_cast<std::uint64_t>(v);
  }

  /// Gamma distribution with the given shape and scale (both positive and
  /// finite).
  [[nodiscard]] std::expected<double, Error> gamma(double shape,
                                                   double scale = 1.0) {
    if (!positive(shape) || !positive(scale))
      return std::unexpected{Error::out_of_range};
    return std::exp(log_gamma_draw(shape)) * scale;
  }

  /// Beta distribution on [0, 1]; a and b positive and finite.
  [[nodiscard]] std::expected<double, Error> beta(double a, double b) {
    if (!positive(a) || !positive(b))
      return std::unexpected{Error::out_of_range};
    const double x = log_gamma_draw(a);
    const double y = log_gamma_draw(b);
    return 1.0 / (1.0 + std::exp(y - x));
  }

  // ---- 3D ----

  /// A point inside a ball of the given radius (uniform by volume).
  template <std::floating_point F = double>
  [[nodiscard]] std::array<F, 3> in_ball(F radius = 1) {
    const F r = radius * std::cbrt(unit<F>());
    const auto [x, y, z] = on_sphere<F>();
    return {r * x, r * y, r * z};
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
    return {s * std::sin(a), s * std::cos(a), t * std::sin(b), t * std::cos(b)};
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
    const auto item_count = static_cast<std::size_t>(std::ranges::size(items));
    std::vector<std::pair<double, std::size_t>> keys;
    std::size_t index = 0;
    for (auto &&w : weights) {
      const auto x = static_cast<double>(w);
      if (!std::isfinite(x) || x < 0.0)
        return std::unexpected{Error::invalid_weight};
      if (x > 0.0)
        keys.emplace_back(std::log(1.0 - unit<double>()) / x, index);
      ++index;
    }
    if (index != item_count)
      return std::unexpected{Error::size_mismatch};
    const std::size_t take = std::min(k, keys.size());
    std::ranges::partial_sort(keys,
                              keys.begin() + static_cast<std::ptrdiff_t>(take),
                              std::ranges::greater{});
    std::vector<V> out;
    out.reserve(take);
    for (std::size_t i = 0; i < take; ++i)
      out.push_back(static_cast<V>(std::ranges::begin(
          items)[static_cast<std::ranges::range_difference_t<I>>(
          keys[i].second)]));
    return out;
  }

  // ---- passwords ----

  /// A password with at least one character of every class, uniform among all
  /// such strings over the joined alphabet (rejection sampling). 1 to 8
  /// classes. For real secrets: rnd::secure().password(20).
  [[nodiscard]] std::expected<std::string, Error> password(
      std::size_t length,
      std::initializer_list<std::string_view> classes = {
          charset::lower, charset::upper, charset::digits, charset::symbols}) {
    if (classes.size() == 0)
      return std::unexpected{Error::empty_range};
    if (classes.size() > 8 || length < classes.size())
      return std::unexpected{Error::out_of_range};
    std::string alphabet;
    for (const std::string_view cls : classes) {
      if (cls.empty())
        return std::unexpected{Error::empty_range};
      alphabet += cls;
    }
    for (;;) {
      std::string out = string(length, alphabet);
      const bool complete =
          std::ranges::all_of(classes, [&](std::string_view cls) {
            return out.find_first_of(cls) != std::string::npos;
          });
      if (complete)
        return out;
    }
  }

  // ---- Poisson ----

  /// Poisson distribution, mean in [0, 1e9]. Unlike std::poisson_distribution
  /// the algorithm does not depend on the standard library (Knuth / Hormann's
  /// PTRS).
  [[nodiscard]] std::expected<std::uint64_t, Error> poisson(double mean) {
    if (!(mean >= 0.0 && mean <= 1e9))
      return std::unexpected{Error::out_of_range};
    if (mean < 30.0) {
      const double limit = std::exp(-mean);
      std::uint64_t k = 0;
      for (double p = unit<double>(); p > limit; p *= unit<double>())
        ++k;
      return k;
    }
    const double b = 0.931 + 2.53 * std::sqrt(mean);
    const double a = -0.059 + 0.02483 * b;
    const double inv_alpha = 1.1239 + 1.1328 / (b - 3.4);
    const double v_r = 0.9277 - 3.6224 / (b - 2.0);
    // Own ln(k!): std::lgamma writes a global variable on some systems.
    const auto log_factorial = [](double k) {
      if (k < 10.0) {
        double sum = 0.0;
        for (double i = 2.0; i <= k; i += 1.0)
          sum += std::log(i);
        return sum;
      }
      return k * std::log(k) - k + 0.5 * std::log(2.0 * std::numbers::pi * k) +
             1.0 / (12.0 * k) - 1.0 / (360.0 * k * k * k);
    };
    for (;;) {
      const double u = unit<double>() - 0.5;
      const double v = unit<double>();
      const double us = 0.5 - std::fabs(u);
      const double k = std::floor((2.0 * a / us + b) * u + mean + 0.43);
      if (us >= 0.07 && v <= v_r)
        return static_cast<std::uint64_t>(k);
      if (k < 0.0 || (us < 0.013 && v > us))
        continue;
      if (std::log(v * inv_alpha / (a / (us * us) + b)) <=
          k * std::log(mean) - mean - log_factorial(k))
        return static_cast<std::uint64_t>(k);
    }
  }

  // ---- evenly spread points ----

  /// Points in [0, width) x [0, height) no closer than min_distance to each
  /// other (Bridson's Poisson-disk sampling): trees, loot, stars without
  /// clumps. Error::out_of_range for non-positive sizes or more than 2^22 grid
  /// cells.
  [[nodiscard]] std::expected<std::vector<std::array<double, 2>>, Error>
  poisson_disk(double width, double height, double min_distance) {
    if (!positive(width) || !positive(height) || !positive(min_distance))
      return std::unexpected{Error::out_of_range};
    const double cell = min_distance / std::numbers::sqrt2;
    const double columns_f = std::ceil(width / cell),
                 rows_f = std::ceil(height / cell);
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
          if ((px - x) * (px - x) + (py - y) * (py - y) <
              min_distance * min_distance)
            return false;
        }
      return true;
    };

    const double first_x = real(0.0, width);
    add(first_x, real(0.0, height));
    while (!active.empty()) {
      const std::size_t slot = below(active.size());
      const auto [ox, oy] = points[active[slot]];
      bool placed = false;
      for (int attempt = 0; attempt < 30 && !placed; ++attempt) {
        const double radius = min_distance * std::sqrt(real(1.0, 4.0));
        const auto [dx, dy] = on_circle<double>();
        const double x = ox + radius * dx, y = oy + radius * dy;
        if (x >= 0.0 && x < width && y >= 0.0 && y < height && is_free(x, y)) {
          add(x, y);
          placed = true;
        }
      }
      if (!placed) {
        active[slot] = active.back();
        active.pop_back();
      }
    }
    return points;
  }

  // ---- dice ----

  /// The sum of `count` rolls of a die with `sides` faces (saturates at
  /// INT64_MAX).
  [[nodiscard]] std::int64_t dice(std::uint32_t count, std::uint32_t sides) {
    if (sides == 0)
      return 0;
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
  /// approximation (central limit theorem). Extreme totals are not exact, and
  /// results may differ between math libraries; use dice() where that matters.
  [[nodiscard]] std::int64_t dice_approx(std::uint32_t count,
                                         std::uint32_t sides) {
    if (count <= 20 || sides <= 1)
      return sides == 1 ? std::int64_t{count} : dice(count, sides);
    const double n = count;
    const double s = sides;
    const double value =
        std::round(normal(n * (s + 1) / 2, std::sqrt(n * (s * s - 1) / 12)));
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
    double boost = 0.0;
    if (shape < 1.0) {
      boost = std::log(1.0 - unit<double>()) / shape;
      shape += 1.0;
    }
    const double d = shape - 1.0 / 3.0;
    const double c = 1.0 / std::sqrt(9.0 * d);
    for (;;) {
      const double x = normal<double>();
      double v = 1.0 + c * x;
      if (v <= 0.0)
        continue;
      v = v * v * v;
      const double u = 1.0 - unit<double>();
      if (std::log(u) < 0.5 * x * x + d * (1.0 - v + std::log(v)))
        return std::log(d * v) + boost;
    }
  }

  /// Calls fn for the state itself if it is one integer, else for each of its
  /// words.
  template <class State, class Fn>
  static void for_each_word(State &state, Fn fn) {
    if constexpr (std::integral<State>)
      fn(state);
    else
      for (auto &word : state)
        fn(word);
  }

  [[nodiscard]] static bool positive(double v) noexcept {
    return v > 0.0 && std::isfinite(v);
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

  /// Picks an index proportionally to the weights using the precomputed total:
  /// draw a point in [0, total) and subtract weights until it falls inside one.
  /// Zero-weight entries are never returned, even if rounding leaves a
  /// remainder.
  template <std::ranges::forward_range W>
  [[nodiscard]] std::size_t pick_weighted(W &weights, double total) {
    double target = unit<double>() * total;
    std::size_t index = 0;
    std::size_t last_positive = 0;
    for (auto &&w : weights) {
      const auto x = static_cast<double>(w);
      if (x > 0.0) {
        if (target < x)
          return index;
        target -= x;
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
/// For passwords, tokens and keys. SecureRng{} takes a 256-bit key from the
/// system.
using SecureRng = Rng<ChaCha8>;

/// A thread-local SecureRng. The first call in each thread reads a 256-bit key
/// from std::random_device and THROWS if the system cannot provide it; there is
/// deliberately no weaker fallback (unlike entropy_seed()).
/// auto token = rnd::secure().string(32, rnd::charset::base64url);
[[nodiscard]] inline SecureRng &secure() {
  static thread_local SecureRng instance;
  return instance;
}

} // namespace rnd

namespace rnd::detail {

// Process-wide seed shared by all thread-local generators (see
// seed_all_threads).
struct SharedSeed {
  std::mutex mutex;
  u64 master = 0;            // guarded by mutex
  u64 next_stream = 0;       // guarded by mutex
  std::atomic<u64> epoch{0}; // 0 means seed_all_threads was never called
};

inline SharedSeed &shared_seed() noexcept {
  static SharedSeed shared;
  return shared;
}

// State of the calling thread's global generator.
struct ThreadState {
  rnd::DefaultRng rng;
  std::uint64_t seen_epoch = 0;
};

inline ThreadState &thread_state() noexcept {
  static thread_local ThreadState state;
  return state;
}

} // namespace rnd::detail

export namespace rnd {

// ------------------------------------------------------------ global generator
// --

/// A thread-local generator. It is seeded from entropy on first use, unless
/// seed_all_threads() was called. A pending process-wide seed is applied by the
/// next call of global(), so do not keep the reference across
/// seed_all_threads().
[[nodiscard]] inline DefaultRng &global() noexcept {
  auto &state = detail::thread_state();
  auto &shared = detail::shared_seed();
  // Relaxed is enough: the seed itself is read under the mutex, and a caller
  // that synchronized with seed_all_threads() is guaranteed to see the new
  // epoch.
  if (shared.epoch.load(std::memory_order_relaxed) != state.seen_epoch) {
    const std::scoped_lock lock{shared.mutex};
    state.seen_epoch = shared.epoch.load(std::memory_order_relaxed);
    state.rng = DefaultRng(stream_seed(shared.master, shared.next_stream++));
  }
  return state.rng;
}

/// Reseeds the generators of ALL threads. The caller gets stream 0; other
/// threads get streams 1, 2, ... in the order of their next use of global().
/// Call it while no other thread is drawing numbers. If that order depends on
/// scheduling, results are not reproducible per task: use
/// Rng{stream_seed(master, task_id)} instead.
inline void seed_all_threads(std::uint64_t s) {
  auto &state = detail::thread_state(); // constructed before taking the lock
  auto &shared = detail::shared_seed();
  const std::scoped_lock lock{shared.mutex};
  shared.master = s;
  // Stream 0 is claimed under the same lock that publishes the new seed.
  shared.next_stream = 1;
  state.rng = DefaultRng(stream_seed(s, 0));
  state.seen_epoch = shared.epoch.fetch_add(1, std::memory_order_release) + 1;
}

/// Reseeds the generator of the CURRENT thread only.
inline void seed(std::uint64_t s) { global() = DefaultRng(s); }
inline void seed(std::string_view s) { global() = DefaultRng(seed_from(s)); }
template <seed_sequence S> void seed(S &seq) { global() = DefaultRng(seq); }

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

template <std::floating_point F = double>
[[nodiscard]] std::array<F, 2> normal_pair(F mean = 0, F stddev = 1) {
  return global().normal_pair<F>(mean, stddev);
}

template <std::floating_point F, std::ranges::output_range<F> R>
  requires std::same_as<std::ranges::range_value_t<R>, F>
void fill_normals(R &&out, F mean, F stddev) {
  global().fill_normals(std::forward<R>(out), mean, stddev);
}

/// Infinite streams over the CURRENT thread's generator; do not pass them to
/// other threads.
template <integer_type T> [[nodiscard]] auto integers(T lo, T hi) {
  return global().integers(lo, hi);
}

template <std::floating_point F> [[nodiscard]] auto reals(F lo, F hi) {
  return global().reals(lo, hi);
}

/// for (double x : rnd::normals(0.0, 1.0) | std::views::take(10))
template <std::floating_point F = double>
[[nodiscard]] auto normals(F mean = 0, F stddev = 1) {
  return global().normals<F>(mean, stddev);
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

template <class I, class W>
[[nodiscard]] auto weighted_choice(I &&items, W &&weights) {
  return global().weighted_choice(std::forward<I>(items),
                                  std::forward<W>(weights));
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
/// Current time, strictly increasing within the calling thread.
[[nodiscard]] inline Uuid uuid_v7() {
  static thread_local UuidV7Generator generator;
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

template <class I, class W>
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

// ------------------------------------------------------- C++23 range adaptors
// --

/// auto s = v | rnd::shuffled;   // a shuffled copy
struct ShuffledFn : std::ranges::range_adaptor_closure<ShuffledFn> {
  template <std::ranges::input_range R>
  [[nodiscard]] auto operator()(R &&r) const {
    auto v = std::forward<R>(r) | std::ranges::to<std::vector>();
    global().shuffle(v);
    return v;
  }
};
inline constexpr ShuffledFn shuffled{};

/// auto s = v | rnd::sampled(3);  // 3 elements from distinct positions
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

/// v | rnd::fill_integers(1, 6);   // fills v in place
template <integer_type T>
struct FillIntegersFn : std::ranges::range_adaptor_closure<FillIntegersFn<T>> {
  T lo;
  T hi;
  constexpr FillIntegersFn(T low, T high) noexcept : lo{low}, hi{high} {}

  template <std::ranges::output_range<T> R>
    requires std::same_as<std::ranges::range_value_t<R>, T>
  void operator()(R &&r) const {
    global().fill_integers(std::forward<R>(r), lo, hi);
  }
};
template <integer_type T>
[[nodiscard]] constexpr FillIntegersFn<T> fill_integers(T lo, T hi) noexcept {
  return {lo, hi};
}

/// v | rnd::fill_reals(0.0, 1.0);  // fills v in place
template <std::floating_point F>
struct FillRealsFn : std::ranges::range_adaptor_closure<FillRealsFn<F>> {
  F lo;
  F hi;
  constexpr FillRealsFn(F low, F high) noexcept : lo{low}, hi{high} {}

  template <std::ranges::output_range<F> R>
    requires std::same_as<std::ranges::range_value_t<R>, F>
  void operator()(R &&r) const {
    global().fill_reals(std::forward<R>(r), lo, hi);
  }
};
template <std::floating_point F>
[[nodiscard]] constexpr FillRealsFn<F> fill_reals(F lo, F hi) noexcept {
  return {lo, hi};
}

/// auto x = v | rnd::picked;      // std::expected<value, Error>
struct PickedFn : std::ranges::range_adaptor_closure<PickedFn> {
  template <std::ranges::input_range R>
  [[nodiscard]] auto operator()(R &&r) const {
    return global().choice(std::forward<R>(r));
  }
};
inline constexpr PickedFn picked{};

} // namespace rnd

export namespace rnd {

// ------------------------------------------------- shuffle bag, Markov chain
// --

/// Deals every item exactly once in random order, then starts over (the Tetris
/// "7-bag"). With unique items the same one can appear at most twice in a row.
template <std::copy_constructible T>
  requires std::swappable<T>
class ShuffleBag {
public:
  [[nodiscard]] static std::expected<ShuffleBag, Error>
  make(std::vector<T> items) {
    if (items.empty())
      return std::unexpected{Error::empty_range};
    return ShuffleBag{std::move(items)};
  }

  /// O(1): one step of an incremental Fisher-Yates shuffle.
  template <std::uniform_random_bit_generator G> [[nodiscard]] T next(G &g) {
    if (position_ == items_.size())
      position_ = 0;
    const auto j =
        position_ +
        static_cast<std::size_t>(detail::bounded(g, items_.size() - position_));
    std::ranges::swap(items_[position_], items_[j]);
    return items_[position_++];
  }
  [[nodiscard]] T next() { return next(global()); }

  /// Items left before the bag is refilled.
  [[nodiscard]] std::size_t remaining() const noexcept {
    return items_.size() - position_;
  }

private:
  explicit ShuffleBag(std::vector<T> items) noexcept(
      std::is_nothrow_move_constructible_v<std::vector<T>>)
      : items_{std::move(items)} {}
  std::vector<T> items_;
  std::size_t position_ = 0;
};

/// A Markov chain over states 0..n-1. matrix[from][to] is a non-negative
/// weight; rows need not sum to 1. A row of zeros makes its state absorbing (a
/// self-loop).
class MarkovChain {
public:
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

  [[nodiscard]] std::expected<void, Error>
  set_state(std::size_t state) noexcept {
    if (state >= rows_.size())
      return std::unexpected{Error::out_of_range};
    state_ = state;
    return {};
  }

  /// Moves to the next state and returns it. O(1).
  template <std::uniform_random_bit_generator G> std::size_t next(G &g) {
    return state_ = rows_[state_](g);
  }
  std::size_t next() { return next(global()); }

private:
  MarkovChain(std::vector<AliasTable> rows, std::size_t start) noexcept
      : rows_{std::move(rows)}, state_{start} {}
  std::vector<AliasTable> rows_;
  std::size_t state_;
};

} // namespace rnd
