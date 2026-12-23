module;

#if defined(_WIN32)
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

export module Random:engines;

import std;
import :core;

#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(_MSC_VER)
#pragma fp_contract(off)
#endif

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
    // Clear previous secrets immediately so an os_random() failure cannot leave
    // stale key/buffer material behind.
    detail::secure_zero(key_.data(), sizeof key_);
    detail::secure_zero(buffer_.data(), sizeof buffer_);
    position_ = buffer_.size();
    bytes_since_reseed_ = 0;
    std::array<std::uint32_t, 8> fresh{};
    detail::os_random(fresh.data(), sizeof fresh);
    key_ = fresh;
    detail::secure_zero(fresh.data(), sizeof fresh);
    seen_fork_ = detail::global_fork_epoch.load(std::memory_order_relaxed);
#if (defined(__unix__) || defined(__APPLE__)) && !defined(__wasi__) && \
    !defined(__EMSCRIPTEN__)
    seen_pid_ = static_cast<std::int64_t>(::getpid());
#endif
  }

  result_type operator()() {
    if (needs_reseed() || position_ + 2 > buffer_.size())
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
      if (needs_reseed() || position_ >= buffer_.size())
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
  [[nodiscard]] bool needs_reseed() const noexcept {
    if (seen_fork_ != detail::global_fork_epoch.load(std::memory_order_relaxed))
      return true;
#if (defined(__unix__) || defined(__APPLE__)) && !defined(__wasi__) && \
    !defined(__EMSCRIPTEN__)
    if (static_cast<std::int64_t>(::getpid()) != seen_pid_)
      return true; // catches raw clone()/clone3() without fork()
#endif
    return false;
  }

  // Fast-key-erasure (D. J. Bernstein): generates 16 words (64 bytes). The
  // first 8 words immediately replace key_ (erasing old key for forward
  // secrecy); the remaining 8 words (32 bytes) serve as output. We run two
  // blocks per refill for 64 bytes of output.
  void refill() {
    if (needs_reseed() || bytes_since_reseed_ >= (1u << 20))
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
    std::array<std::uint32_t, 16> input{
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
    // Wipe sensitive stack state for forward secrecy.
    detail::secure_zero(x.data(), sizeof x);
    detail::secure_zero(input.data(), sizeof input);
  }

  std::array<std::uint32_t, 8> key_{};
  std::array<std::uint32_t, 16> buffer_{};
  std::uint64_t seen_fork_ = 0;
  std::size_t position_ = 16;
  std::size_t bytes_since_reseed_ = 0;
#if (defined(__unix__) || defined(__APPLE__)) && !defined(__wasi__) && \
    !defined(__EMSCRIPTEN__)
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


export namespace rnd {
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


} // namespace rnd
