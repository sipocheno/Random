
module;

#include <version>

export module Random:rng;

import std;
import :core;
import :engines;
import :noise;
import :ids;
import :tables;
import :dice;
import :streams;

#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(_MSC_VER)
#pragma fp_contract(off)
#endif

export namespace rnd {

/// Detailed result of rolling a DiceSpec (individual dice, kept/dropped mask,
/// explosion counts, natural max/1 detection, and success count).
struct RollDetail {
  struct Die {
    std::int64_t value = 0; ///< total value for this die (including explosions)
    std::vector<std::int64_t> chain; ///< individual rolls (length > 1 if exploded/rerolled)
    bool kept = true;
    bool exploded = false;
    bool rerolled = false;
  };
  std::int64_t total = 0;
  std::int64_t modifier = 0;
  std::int64_t successes = 0;
  std::vector<Die> dice;
  bool natural_max = false;
  bool natural_one = false;
};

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
      std::optional<V> chosen;
      std::uint64_t seen = 0;
      for (auto &&x : r)
        if (++seen == 1 || below(seen) == 0)
          chosen.emplace(std::forward<decltype(x)>(x));
      if (!chosen)
        return std::unexpected{Error::empty_range};
      return *std::move(chosen);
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
  /// range works too. Uses dense iota + partial_shuffle when count > span / 8
  /// and span fits comfortably in memory (<= 2^24).
  template <integer_type T>
  [[nodiscard]] std::vector<T> distinct(T lo, T hi, std::size_t count) {
    if (hi < lo)
      std::swap(lo, hi);
    const auto base = static_cast<std::uint64_t>(lo);
    const std::uint64_t span = static_cast<std::uint64_t>(hi) - base;
    std::uint64_t k = count;
    if (span != std::numeric_limits<std::uint64_t>::max())
      k = std::min(k, span + 1);
    if (span <= (std::uint64_t{1} << 24) && k > span / 8) {
      const auto total = static_cast<std::size_t>(span + 1);
      std::vector<T> pool(total);
      for (std::size_t i = 0; i < total; ++i)
        pool[i] = static_cast<T>(base + i);
      partial_shuffle(pool, static_cast<std::size_t>(k));
      pool.resize(static_cast<std::size_t>(k));
      return pool;
    }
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
      if (detail::is_finite(lo) && detail::is_finite(hi)) {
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

  // ---- batch API ----

  /// Fills `out` with raw 64-bit outputs (fast path for Xoshiro256x4 /
  /// Philox4x32 / Philox4x64).
  constexpr void fill_u64(std::span<std::uint64_t> out) {
    if constexpr (std::same_as<Engine, Xoshiro256x4> ||
                  std::same_as<Engine, Philox4x32> ||
                  std::same_as<Engine, Philox4x64>) {
      engine_.fill(out);
    } else {
      for (std::uint64_t &w : out)
        w = next_u64();
    }
  }

  /// Fills `out` with uniform floating-point values in [0, 1).
  template <std::floating_point F> constexpr void fill_unit(std::span<F> out) {
    if constexpr (std::same_as<Engine, Xoshiro256x4> &&
                  std::same_as<F, double>) {
      engine_.fill_unit(out);
    } else {
      for (F &v : out)
        v = unit<F>();
    }
  }

  /// Fills `out` with uniform floating-point values in [lo, hi).
  template <std::floating_point F>
  constexpr void fill_uniform(std::span<F> out, F lo, F hi) {
    if (!detail::is_finite(lo) || !detail::is_finite(hi)) {
      std::ranges::fill(out, std::numeric_limits<F>::quiet_NaN());
      return;
    }
    if (hi < lo)
      std::swap(lo, hi);
    if (lo == hi) {
      std::ranges::fill(out, lo);
      return;
    }
    if constexpr (std::same_as<Engine, Xoshiro256x4> &&
                  std::same_as<F, double>) {
      engine_.fill_unit(out);
      const double width = hi - lo;
      const bool finite_width = width <= std::numeric_limits<double>::max();
      for (double &u : out) {
        const double v = finite_width
                             ? lo + detail::mul(width, u)
                             : detail::mul(u, hi) + detail::mul(1.0 - u, lo);
        u = v >= hi ? detail::step_down(hi, lo) : v;
      }
      return;
    }
    for (F &v : out)
      v = real<F>(lo, hi);
  }

  /// Fills `out` with normal(mean, stddev) values (AS241, bit-identical to
  /// calling normal() in a loop).
  template <std::floating_point F>
  void fill_normal(std::span<F> out, F mean = 0, F stddev = 1) {
    if (!detail::is_finite(mean) || !detail::is_finite(stddev) || stddev < 0) {
      std::ranges::fill(out, std::numeric_limits<F>::quiet_NaN());
      return;
    }
    for (F &v : out)
      v = normal<F>(mean, stddev);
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

  /// A random version 4 UUID (uses a single fill_bytes() call on SecureEngine).
  [[nodiscard]] Uuid uuid_v4() {
    Uuid u;
    fill_bytes(std::span<std::byte, 16>{
        reinterpret_cast<std::byte *>(u.bytes.data()), 16});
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
        if (src.count() != src.count())
          return D{std::numeric_limits<Rep>::quiet_NaN()};
        using Ratio =
            std::ratio_divide<typename Src::period, typename D::period>;
        if constexpr (std::numeric_limits<Rep>::digits > 53) {
          const long double factor = static_cast<long double>(Ratio::num) /
                                     static_cast<long double>(Ratio::den);
          const long double scaled =
              static_cast<long double>(src.count()) * factor;
          if (!(scaled == scaled))
            return D{std::numeric_limits<Rep>::quiet_NaN()};
          if (scaled >=
              static_cast<long double>(std::numeric_limits<Rep>::max()))
            return D::max();
          if (scaled <=
              static_cast<long double>(std::numeric_limits<Rep>::lowest()))
            return D::min();
          return D{static_cast<Rep>(scaled)};
        } else {
          const double factor = static_cast<double>(Ratio::num) /
                                static_cast<double>(Ratio::den);
          const double scaled =
              detail::mul(static_cast<double>(src.count()), factor);
          if (scaled != scaled)
            return D{std::numeric_limits<Rep>::quiet_NaN()};
          if (!detail::is_finite(scaled))
            return scaled < 0.0 ? D::min() : D::max();
          const double lo_d =
              static_cast<double>(std::numeric_limits<Rep>::lowest());
          const double hi_d =
              static_cast<double>(std::numeric_limits<Rep>::max());
          if (scaled >= hi_d)
            return D::max();
          if (scaled <= lo_d)
            return D::min();
          return D{static_cast<Rep>(scaled)};
        }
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
    if (!(lo <= mode && mode <= hi && detail::is_finite(hi - lo)))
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

  /// ULID: 128-bit sortable identifier (48-bit Unix ms + 80 random bits).
  /// Use .to_string() for the 26-char Crockford base32 text representation.
  /// Times before 1970 or past the 48 bits are clamped, as in uuid_v7().
  template <class Duration>
  [[nodiscard]] Ulid ulid(std::chrono::sys_time<Duration> when) {
    return UlidGenerator::once(*this, when);
  }
  [[nodiscard]] Ulid ulid() { return ulid(std::chrono::system_clock::now()); }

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
    if (!detail::is_finite(total)) {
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
    if (!bars.empty())
      std::sort(bars.data(), bars.data() + bars.size());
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
    for (std::uint32_t i = 0; i < count; ++i)
      sum = detail::saturating_add(sum, integer<std::int64_t>(1, sides));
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

  /// Detailed roll returning every die's raw/chain values, kept/dropped status,
  /// explosion/reroll flags, natural max/1 detection, and success count.
  [[nodiscard]] RollDetail roll_detailed(const DiceSpec &spec) {
    const std::uint32_t count = spec.count(), sides = spec.sides(),
                        keep = spec.keep();
    const bool exploding = spec.exploding(), fudge = spec.fudge();
    const bool reroll = spec.reroll(), reroll_once = spec.reroll_once();
    const std::uint32_t reroll_max = spec.reroll_max();
    const std::uint32_t max_exp = spec.max_explosions();

    RollDetail detail;
    detail.modifier = spec.modifier();
    detail.dice.reserve(count);

    const auto roll_face = [&]() -> std::int64_t {
      return fudge ? integer<std::int64_t>(-1, 1)
                   : integer<std::int64_t>(1, sides);
    };

    for (std::uint32_t i = 0; i < count; ++i) {
      RollDetail::Die die;
      std::int64_t face = roll_face();
      die.chain.push_back(face);
      if (reroll && face <= static_cast<std::int64_t>(reroll_max)) {
        die.rerolled = true;
        if (reroll_once) {
          face = roll_face();
          die.chain.push_back(face);
        } else {
          for (int r = 0;
               r < 100 && face <= static_cast<std::int64_t>(reroll_max); ++r) {
            face = roll_face();
            die.chain.push_back(face);
          }
        }
      }
      std::int64_t total = face;
      if (exploding && face == static_cast<std::int64_t>(sides)) {
        die.exploded = true;
        for (std::uint32_t extra = 0;
             face == static_cast<std::int64_t>(sides) && extra < max_exp;
             ++extra) {
          face = roll_face();
          die.chain.push_back(face);
          total = detail::saturating_add(total, face);
        }
      }
      die.value = total;
      detail.dice.push_back(std::move(die));
    }

    if (keep != 0) {
      std::vector<std::size_t> order(count);
      for (std::size_t i = 0; i < count; ++i)
        order[i] = i;
      const auto kth = order.begin() + static_cast<std::ptrdiff_t>(keep);
      const auto cmp = [&](std::size_t a, std::size_t b) {
        return spec.keep_highest() ? detail.dice[a].value > detail.dice[b].value
                                   : detail.dice[a].value < detail.dice[b].value;
      };
      std::ranges::nth_element(order, kth, cmp);
      for (std::size_t i = keep; i < count; ++i)
        detail.dice[order[i]].kept = false;
    }

    std::int64_t sum = 0;
    std::int64_t successes = 0;
    bool all_max = !detail.dice.empty();
    bool all_one = !detail.dice.empty();
    const std::int64_t max_face = fudge ? 1 : static_cast<std::int64_t>(sides);
    const std::int64_t min_face = fudge ? -1 : 1;
    for (const auto &die : detail.dice) {
      if (!die.kept)
        continue;
      sum = detail::saturating_add(sum, die.value);
      if (spec.count_successes() && die.value >= spec.success_threshold())
        ++successes;
      const std::int64_t first_face = die.chain.back();
      if (first_face != max_face)
        all_max = false;
      if (first_face != min_face)
        all_one = false;
    }
    detail.successes = successes;
    detail.natural_max = all_max;
    detail.natural_one = all_one;
    detail.total = detail::saturating_add(
        spec.count_successes() ? successes : sum, spec.modifier());
    return detail;
  }

  /// The same for an already parsed expression: rng.roll("4d6kh3+2"_dice).
  [[nodiscard]] std::int64_t
  roll(const DiceSpec &spec,
       std::uint32_t approx_above = std::numeric_limits<std::uint32_t>::max()) {
    const std::uint32_t count = spec.count(), sides = spec.sides(),
                        keep = spec.keep();
    const bool exploding = spec.exploding(), fudge = spec.fudge();
    const bool reroll = spec.reroll(), reroll_once = spec.reroll_once();
    const std::uint32_t reroll_max = spec.reroll_max();
    const std::uint32_t max_exp = spec.max_explosions();
    const bool count_succ = spec.count_successes();

    const auto roll_face = [&]() -> std::int64_t {
      return fudge ? integer<std::int64_t>(-1, 1)
                   : integer<std::int64_t>(1, sides);
    };

    const auto one_die = [&] {
      std::int64_t face = roll_face();
      if (reroll && face <= static_cast<std::int64_t>(reroll_max)) {
        if (reroll_once) {
          face = roll_face();
        } else {
          for (int r = 0;
               r < 100 && face <= static_cast<std::int64_t>(reroll_max); ++r)
            face = roll_face();
        }
      }
      std::int64_t total = face;
      for (std::uint32_t extra = 0;
           exploding && face == static_cast<std::int64_t>(sides) &&
           extra < max_exp;
           ++extra) {
        face = roll_face();
        total = detail::saturating_add(total, face);
      }
      return total;
    };

    if (keep == 0 && !exploding && !fudge && !reroll && !count_succ &&
        count > approx_above)
      return detail::saturating_add(dice_approx(count, sides), spec.modifier());

    std::int64_t sum = 0;
    if (keep != 0) {
      std::vector<std::int64_t> rolls(count);
      std::ranges::generate(rolls, one_die);
      const auto kth = rolls.begin() + static_cast<std::ptrdiff_t>(keep);
      if (spec.keep_highest())
        std::ranges::nth_element(rolls, kth, std::ranges::greater{});
      else
        std::ranges::nth_element(rolls, kth);
      for (const std::int64_t value : rolls | std::views::take(keep))
        sum = detail::saturating_add(
            sum, count_succ ? (value >= spec.success_threshold() ? 1 : 0)
                            : value);
    } else {
      for (std::uint32_t i = 0; i < count; ++i) {
        const std::int64_t value = one_die();
        sum = detail::saturating_add(
            sum, count_succ ? (value >= spec.success_threshold() ? 1 : 0)
                            : value);
      }
    }
    return detail::saturating_add(sum, spec.modifier());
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
// Non-inline so the thread_local Csprng (non-trivial destructor) is emitted
// once in Random.Rng.cppm's object file; avoids MSVC 19.44 LNK2019 on
// C++-mangled __tlregdtor in importing translation units.
[[nodiscard]] Csprng &csprng() {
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
/// detail::secure_zero() on destruction or clear(), with best-effort OS memory
/// locking (mlock/VirtualLock) and MADV_DONTDUMP/MADV_WIPEONFORK on Linux.
class SecureBuffer {
public:
  SecureBuffer() = default;
  explicit SecureBuffer(std::size_t n) : data_(n) {
    if (!data_.empty())
      detail::harden_secret_memory(data_.data(), data_.size());
  }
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
  [[nodiscard]] std::byte *data() noexcept { return data_.data(); }
  [[nodiscard]] const std::byte *data() const noexcept { return data_.data(); }
  [[nodiscard]] auto begin() noexcept { return data_.begin(); }
  [[nodiscard]] auto end() noexcept { return data_.end(); }
  [[nodiscard]] auto begin() const noexcept { return data_.begin(); }
  [[nodiscard]] auto end() const noexcept { return data_.end(); }
  [[nodiscard]] std::byte &operator[](std::size_t i) noexcept {
    return data_[i];
  }
  [[nodiscard]] const std::byte &operator[](std::size_t i) const noexcept {
    return data_[i];
  }
  [[nodiscard]] std::size_t size() const noexcept { return data_.size(); }
  [[nodiscard]] bool empty() const noexcept { return data_.empty(); }
  void clear() noexcept {
    wipe();
    data_.clear();
  }

private:
  void wipe() noexcept {
    if (!data_.empty()) {
      detail::secure_zero(data_.data(), data_.size());
      detail::unharden_secret_memory(data_.data(), data_.size());
    }
  }
  std::vector<std::byte> data_;
};

} // namespace rnd

export namespace rnd::crypto {

/// Constant-time equality comparison for secrets, tags, and tokens.
[[nodiscard]] inline bool
constant_time_equal(std::span<const std::byte> a,
                    std::span<const std::byte> b) noexcept {
  if (a.size() != b.size())
    return false;
  unsigned char diff = 0;
  for (std::size_t i = 0; i < a.size(); ++i)
    diff |= static_cast<unsigned char>(a[i] ^ b[i]);
  return diff == 0;
}

[[nodiscard]] inline std::vector<std::byte> bytes(std::size_t n) {
  return secure_bytes(n);
}
[[nodiscard]] inline std::expected<std::string, Error>
password(std::size_t length, std::span<const std::string_view> classes) {
  return secure_password(length, classes);
}
[[nodiscard]] inline std::expected<std::string, Error> password(
    std::size_t length,
    std::initializer_list<std::string_view> classes = {
        charset::lower, charset::upper, charset::digits, charset::symbols}) {
  return secure_password(length, classes);
}
[[nodiscard]] inline std::string nanoid(std::size_t length = 21) {
  return secure_nanoid(length);
}
[[nodiscard]] inline Uuid uuid_v4() { return secure_uuid_v4(); }
[[nodiscard]] inline Uuid uuid_v7() { return secure_uuid_v7(); }
[[nodiscard]] inline std::string token_hex(std::size_t entropy_bits = 256) {
  return rnd::token_hex(entropy_bits);
}
[[nodiscard]] inline std::string
token_base64url(std::size_t entropy_bits = 128) {
  return rnd::token_base64url(entropy_bits);
}

} // namespace rnd::crypto

export namespace rnd {

} // namespace rnd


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


export namespace rnd {
/// A whole generator for one address, with every distribution of Rng:
///     auto r = rnd::rng_at(world_seed, x, y); r.chance(0.1); r.integer(1, 6);
template <integer_type... C>
  requires(sizeof...(C) > 0)
[[nodiscard]] constexpr Rng<SplitMix64> rng_at(std::uint64_t seed,
                                               C... coords) noexcept {
  return Rng<SplitMix64>{hash_at(seed, coords...)};
}


} // namespace rnd
