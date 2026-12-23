
export module Random:global;

import std;
import :core;
import :engines;
import :noise;
import :ids;
import :tables;
import :dice;
import :streams;
import :rng;
import :distributions;

#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(_MSC_VER)
#pragma fp_contract(off)
#endif

namespace rnd::detail {

// Process-wide seed shared by all thread-local generators (see
// seed_all_threads).
struct SharedSeed {
  u64 master = 0;            // guarded by shared_seed_mutex()
  u64 next_stream = 0;       // guarded by shared_seed_mutex()
  std::atomic<u64> epoch{0}; // 0 means seed_all_threads was never called
};

// Non-inline so every caller (and ScopedStream) shares one SharedSeed /
// thread_local ThreadState inside Random.Global.cppm's object file (avoids
// MSVC 19.44 splitting inline module thread_local slots across TUs).
SharedSeed &shared_seed() noexcept {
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
  std::uint64_t seeded_at_fork = 0;
  std::size_t scopes =
      0; // live ScopedStream objects: they defer process-wide reseeds
  bool user_seeded = false; // a seed chosen by the program survives fork()
};

ThreadState &thread_state() noexcept {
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
[[nodiscard]] DefaultRng &global() noexcept {
  auto &state = detail::thread_state();
  auto &shared = detail::shared_seed();
  if (state.scopes == 0 &&
      shared.epoch.load(std::memory_order_relaxed) != state.seen_epoch) {
    const std::scoped_lock lock{detail::shared_seed_mutex()};
    state.seen_epoch = shared.epoch.load(std::memory_order_relaxed);
    state.rng.emplace(stream_seed(shared.master, shared.next_stream++));
    state.user_seeded = true;
  }
  const std::uint64_t fork_now = detail::fork_generation();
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
void seed_all_threads(std::uint64_t s) {
  auto &state = detail::thread_state(); // constructed before taking the lock
  auto &shared = detail::shared_seed();
  const std::uint64_t fork_now = detail::fork_generation();
  const std::scoped_lock lock{detail::shared_seed_mutex()};
  shared.master = s;
  if (state.scopes == 0) {
    // Stream 0 is claimed under the same lock that publishes the new seed.
    shared.next_stream = 1;
    state.rng.emplace(stream_seed(s, 0));
    state.user_seeded = true;
    state.seen_epoch = shared.epoch.fetch_add(1, std::memory_order_release) + 1;
    state.seen_fork = fork_now;
    state.seeded_at_fork = fork_now;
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
  ScopedStream(std::uint64_t master, std::uint64_t task_id) noexcept;
  ~ScopedStream();
  ScopedStream(const ScopedStream &) = delete;
  ScopedStream &operator=(const ScopedStream &) = delete;

private:
  std::optional<DefaultRng> previous_;
  bool previous_user_seeded_;
};

ScopedStream::ScopedStream(std::uint64_t master, std::uint64_t task_id) noexcept
    : previous_{detail::thread_state().rng},
      previous_user_seeded_{detail::thread_state().user_seeded} {
  auto &state = detail::thread_state();
  ++state.scopes;
  state.rng.emplace(stream_seed(master, task_id));
}

ScopedStream::~ScopedStream() {
  auto &state = detail::thread_state();
  state.rng = previous_;
  state.user_seeded =
      previous_user_seeded_; // a seed() inside the scope ends with it
  --state.scopes;
}

} // namespace rnd

namespace rnd::detail {
// Replaces the thread's generator without claiming a stream number first
// (global() would do that after seed_all_threads and shift the streams of other
// threads).
void set_thread_rng(const DefaultRng &rng) noexcept {
  auto &state = thread_state();
  state.rng.emplace(rng);
  state.user_seeded = true;
  // Inside a ScopedStream the previous generator comes back, still to be
  // reseeded.
  if (state.scopes == 0) {
    state.seen_fork = fork_generation();
    state.seeded_at_fork = state.seen_fork;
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

template <integer_type T>
[[nodiscard]] std::vector<T> integers(T lo, T hi, std::size_t n) {
  return global().integers(lo, hi, n);
}

template <std::floating_point F>
[[nodiscard]] std::vector<F> reals(F lo, F hi, std::size_t n) {
  return global().reals(lo, hi, n);
}

template <class D>
  requires std::invocable<D &, DefaultRng &>
[[nodiscard]] auto many(D &&distribution, std::size_t n) {
  return global().many(std::forward<D>(distribution), n);
}

template <std::ranges::range R, class D>
  requires std::invocable<D &, DefaultRng &> &&
           std::ranges::output_range<R, std::invoke_result_t<D &, DefaultRng &>>
void fill(R &&out, D &&distribution) {
  global().fill(std::forward<R>(out), std::forward<D>(distribution));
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
[[nodiscard]] inline std::expected<double, Error> fisher_f(double d1,
                                                           double d2) {
  return global().fisher_f(d1, d2);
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

/// Cryptographically strong password (delegates to rnd::crypto::password(),
/// backed by the fork-safe ChaCha20Rng CSPRNG rather than global()).
[[nodiscard]] inline std::expected<std::string, Error>
password(std::size_t length, std::span<const std::string_view> classes) {
  return crypto::password(length, classes);
}
[[nodiscard]] inline std::expected<std::string, Error> password(
    std::size_t length,
    std::initializer_list<std::string_view> classes = {
        charset::lower, charset::upper, charset::digits, charset::symbols}) {
  return crypto::password(length, classes);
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
} // namespace rnd

export namespace rnd::crypto {
/// Cryptographic monotonic UUID v7 drawn from the fork-safe ChaCha20Rng
/// CSPRNG. Guarantees parent/child uniqueness after fork().
[[nodiscard]] Uuid uuid_v7_monotonic() {
  static thread_local UuidV7Generator generator;
  static thread_local std::uint64_t seen_fork = detail::fork_generation();
  const std::uint64_t fork_now = detail::fork_generation();
  if (seen_fork != fork_now) {
    seen_fork = fork_now;
    generator.after_fork();
  }
  return generator(csprng());
}

/// Cryptographic monotonic ULID drawn from the fork-safe ChaCha20Rng CSPRNG.
/// Guarantees parent/child uniqueness after fork().
[[nodiscard]] Ulid ulid_monotonic() {
  static thread_local UlidGenerator generator;
  static thread_local std::uint64_t seen_fork = detail::fork_generation();
  const std::uint64_t fork_now = detail::fork_generation();
  if (seen_fork != fork_now) {
    seen_fork = fork_now;
    generator.after_fork();
  }
  return generator(csprng());
}
} // namespace rnd::crypto

export namespace rnd {

/// Current time, strictly increasing within the calling thread. After fork()
/// draws fresh entropy unless the child explicitly re-seeded global().
/// For cryptographic uniqueness across fork(), use
/// rnd::crypto::uuid_v7_monotonic().
[[nodiscard]] Uuid uuid_v7() {
  static thread_local UuidV7Generator generator;
  static thread_local std::uint64_t seen_fork = detail::fork_generation();
  static thread_local bool forked = false;
  const std::uint64_t fork_now = detail::fork_generation();
  if (seen_fork != fork_now) {
    seen_fork = fork_now;
    forked = true;
    generator.after_fork();
  }
  const auto &ts = detail::thread_state();
  const bool reseeded_this_fork = ts.user_seeded && ts.seeded_at_fork == fork_now;
  if ((forked || fork_now != 0) && !reseeded_this_fork)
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
[[nodiscard]] inline Ulid ulid(std::chrono::sys_time<Duration> time) {
  return global().ulid(time);
}
/// Current time, strictly increasing ULID within the calling thread. After
/// fork() draws fresh entropy unless the child explicitly re-seeded global().
/// For cryptographic uniqueness across fork(), use
/// rnd::crypto::ulid_monotonic().
[[nodiscard]] Ulid ulid_monotonic() {
  static thread_local UlidGenerator generator;
  static thread_local std::uint64_t seen_fork = detail::fork_generation();
  static thread_local bool forked = false;
  const std::uint64_t fork_now = detail::fork_generation();
  if (seen_fork != fork_now) {
    seen_fork = fork_now;
    forked = true;
    generator.after_fork();
  }
  const auto &ts = detail::thread_state();
  const bool reseeded_this_fork = ts.user_seeded && ts.seeded_at_fork == fork_now;
  if ((forked || fork_now != 0) && !reseeded_this_fork)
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
[[nodiscard]] inline Ulid ulid() { return global().ulid(); }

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


export namespace rnd {
// ------------------------------------------------------- C++23 range adaptors
// --

/// auto s = v | rnd::shuffled;       // a shuffled copy using global()
/// auto s = v | rnd::shuffled(rng);  // a shuffled copy using any URBG / Rng
template <class G>
struct ShuffledWithFn
    : std::ranges::range_adaptor_closure<ShuffledWithFn<G>> {
  G *rng;
  explicit constexpr ShuffledWithFn(G &r) noexcept : rng{&r} {}

  template <std::ranges::input_range R>
  [[nodiscard]] auto operator()(R &&r) const {
    auto v = std::forward<R>(r) | std::ranges::to<std::vector>();
    if constexpr (detail::is_rnd_rng_v<std::remove_cvref_t<G>>) {
      rng->shuffle(v);
    } else {
      Rng<detail::RefEngine<G>> w{detail::RefEngine<G>{rng}};
      w.shuffle(v);
    }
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
  template <std::uniform_random_bit_generator G>
  [[nodiscard]] constexpr ShuffledWithFn<G>
  operator()(G &rng) const noexcept {
    return ShuffledWithFn<G>{rng};
  }
};
inline constexpr ShuffledFn shuffled{};

/// auto s = v | rnd::sampled(3);       // 3 distinct elements using global()
/// auto s = v | rnd::sampled(3, rng);  // 3 distinct elements using any URBG
template <class G>
struct SampledWithFn : std::ranges::range_adaptor_closure<SampledWithFn<G>> {
  std::size_t count;
  G *rng;
  explicit constexpr SampledWithFn(std::size_t n, G &r) noexcept
      : count{n}, rng{&r} {}

  template <std::ranges::input_range R>
  [[nodiscard]] auto operator()(R &&r) const {
    if constexpr (detail::is_rnd_rng_v<std::remove_cvref_t<G>>) {
      return rng->sample(std::forward<R>(r), count);
    } else {
      Rng<detail::RefEngine<G>> w{detail::RefEngine<G>{rng}};
      return w.sample(std::forward<R>(r), count);
    }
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
template <std::uniform_random_bit_generator G>
[[nodiscard]] constexpr SampledWithFn<G> sampled(std::size_t count,
                                                 G &rng) noexcept {
  return SampledWithFn<G>{count, rng};
}

/// auto x = v | rnd::picked;       // std::expected<value, Error> via global()
/// auto x = v | rnd::picked(rng);  // std::expected<value, Error> via any URBG
template <class G>
struct PickedWithFn : std::ranges::range_adaptor_closure<PickedWithFn<G>> {
  G *rng;
  explicit constexpr PickedWithFn(G &r) noexcept : rng{&r} {}

  template <std::ranges::input_range R>
  [[nodiscard]] auto operator()(R &&r) const {
    if constexpr (detail::is_rnd_rng_v<std::remove_cvref_t<G>>) {
      return rng->choice(std::forward<R>(r));
    } else {
      Rng<detail::RefEngine<G>> w{detail::RefEngine<G>{rng}};
      return w.choice(std::forward<R>(r));
    }
  }
};

struct PickedFn : std::ranges::range_adaptor_closure<PickedFn> {
  template <std::ranges::input_range R>
  [[nodiscard]] auto operator()(R &&r) const {
    return global().choice(std::forward<R>(r));
  }
  template <std::uniform_random_bit_generator G>
  [[nodiscard]] constexpr PickedWithFn<G> operator()(G &rng) const noexcept {
    return PickedWithFn<G>{rng};
  }
};
inline constexpr PickedFn picked{};

} // namespace rnd


