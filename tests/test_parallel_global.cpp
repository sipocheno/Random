#include "test_common.hpp"
using namespace rnd::literals;

// ==================================================== global and parallel ==
template <class F> static void same_as_method(int line, F both) {
  rnd::seed(u64{77});
  Rng m{u64{77}};
  bool ok = true;
  for (int i = 0; i < 3; ++i)
    ok = ok && both(m);
  ok = ok && rnd::global() == m;
  check(ok, line, "free function differs from the method");
}
#define SAME(free, method)                                                     \
  same_as_method(__LINE__, [](Rng &m) { return (free) == (method); })

#if defined(__unix__) || defined(__APPLE__)
static u64 forked_value() { // next global() value as seen by a forked child
  int fd[2];
  u64 value = 0;
  if (pipe(fd) != 0)
    return value;
  std::fflush(stdout);
  const pid_t pid = fork();
  if (pid == 0) {
    const u64 x = rnd::global().next_u64();
    const bool sent =
        write(fd[1], &x, sizeof x) == static_cast<ssize_t>(sizeof x);
    _exit(sent ? 0 : 1);
  }
  close(fd[1]);
  CHECK(read(fd[0], &value, sizeof value) ==
        static_cast<ssize_t>(sizeof value));
  close(fd[0]);
  waitpid(pid, nullptr, 0);
  return value;
}
#endif

template <class D, class G> constexpr bool draws = std::invocable<D &, G &>;
#define ANY_URBG(D)                                                            \
  static_assert(draws<D, Rng> && draws<D, rnd::SecureRng> &&                   \
                draws<D, rnd::Csprng> && draws<D, std::mt19937_64> &&          \
                draws<D, std::mt19937> && !draws<D, int>)
ANY_URBG(rnd::dist::Uniform);
ANY_URBG(rnd::dist::Normal);
ANY_URBG(rnd::dist::Exponential);
ANY_URBG(rnd::dist::Poisson);
ANY_URBG(rnd::dist::Binomial);
ANY_URBG(rnd::dist::Gamma);
ANY_URBG(rnd::dist::LogNormal);
ANY_URBG(rnd::dist::Beta);
ANY_URBG(rnd::dist::Geometric);
ANY_URBG(rnd::dist::NegativeBinomial);
ANY_URBG(rnd::dist::ChiSquared);
ANY_URBG(rnd::dist::StudentT);
ANY_URBG(rnd::dist::Zipf);
ANY_URBG(rnd::dist::Triangular);
ANY_URBG(rnd::dist::TruncatedNormal);
ANY_URBG(rnd::dist::MultivariateNormal);
ANY_URBG(rnd::dist::LogUniform);
ANY_URBG(rnd::dist::VonMises);
ANY_URBG(rnd::dist::Mixture<rnd::dist::Normal>);
ANY_URBG(rnd::dist::Weibull);
ANY_URBG(rnd::dist::Cauchy);
ANY_URBG(rnd::dist::Bernoulli);
ANY_URBG(rnd::dist::UniformInt<int>);
ANY_URBG(rnd::dist::Laplace);
ANY_URBG(rnd::dist::Pareto);
ANY_URBG(rnd::dist::Rayleigh);
ANY_URBG(rnd::dist::Empirical);
template <class T>
concept free_dirichlet = requires(T t) { rnd::dirichlet(t); };
template <class T>
concept free_multinomial = requires(T t) { rnd::multinomial(1u, t); };
template <class T, class W>
concept free_choice = requires(T t, W w) { rnd::weighted_choice(t, w); };
template <class T, class W>
concept free_sample = requires(T t, W w) { rnd::weighted_sample(t, w, 1u); };
using Doubles = std::vector<double>;
static_assert(free_dirichlet<Doubles> && free_multinomial<Doubles> &&
              free_choice<Doubles, Doubles> && free_sample<Doubles, Doubles>);
static_assert(!free_dirichlet<int> && !free_multinomial<int> &&
              !free_choice<int, int> && !free_sample<int, int>);
static_assert(!free_choice<std::list<int>, Doubles> &&
              !free_sample<Doubles, std::vector<std::string>>);

#if defined(__unix__) || defined(__APPLE__)
static void test_review_6_fork() {
  using std::thread;
  thread([] { // seed() inside a scope must not mark the outer, entropy-seeded
              // generator
    {
      const rnd::ScopedStream scope{1, 1};
      rnd::seed(u64{5});
    }
    Rng copy = rnd::global();
    CHECK(forked_value() != copy.next_u64());
  })
      .join();
  thread([] { // fork, then seed() inside a scope: the outer generator is still
              // reseeded
    (void)rnd::coin();
    int fd[2];
    CHECK(pipe(fd) == 0);
    Rng copy = rnd::global();
    std::fflush(stdout);
    const pid_t pid = fork();
    if (pid == 0) {
      {
        const rnd::ScopedStream scope{1, 1};
        rnd::seed(u64{5});
      }
      const u64 x = rnd::global().next_u64();
      _exit(write(fd[1], &x, sizeof x) == static_cast<ssize_t>(sizeof x) ? 0
                                                                         : 1);
    }
    close(fd[1]);
    u64 child = 0;
    CHECK(read(fd[0], &child, sizeof child) ==
          static_cast<ssize_t>(sizeof child));
    close(fd[0]);
    waitpid(pid, nullptr, 0);
    CHECK(child != copy.next_u64());
  })
      .join();
  thread([] { // a lazy stream is reseeded after fork like global() itself
    auto stream = rnd::integers(u64{0}, ones);
    auto it = stream.begin();
    (void)*it;
    int fd[2];
    CHECK(pipe(fd) == 0);
    std::fflush(stdout);
    const pid_t pid = fork();
    if (pid == 0) {
      ++it;
      const u64 x = *it;
      _exit(write(fd[1], &x, sizeof x) == static_cast<ssize_t>(sizeof x) ? 0
                                                                         : 1);
    }
    close(fd[1]);
    u64 child = 0;
    CHECK(read(fd[0], &child, sizeof child) ==
          static_cast<ssize_t>(sizeof child));
    close(fd[0]);
    waitpid(pid, nullptr, 0);
    ++it;
    CHECK(child != *it);
  })
      .join();
  thread([] { // uuid_v7 after fork does not repeat the parent's counter, and
              // stays monotonic
    for (int i = 0; i < 50; ++i) {
      const auto before = rnd::uuid_v7();
      int fd[2];
      CHECK(pipe(fd) == 0);
      std::fflush(stdout);
      const pid_t pid = fork();
      if (pid == 0) {
        const auto u = rnd::uuid_v7();
        _exit(write(fd[1], u.bytes.data(), 16) == 16 ? 0 : 1);
      }
      close(fd[1]);
      rnd::Uuid child;
      CHECK(read(fd[0], child.bytes.data(), 16) == 16);
      close(fd[0]);
      waitpid(pid, nullptr, 0);
      const auto parent = rnd::uuid_v7();
      CHECK(before < child && before < parent);
      CHECK(!std::equal(child.bytes.begin(), child.bytes.begin() + 12,
                        parent.bytes.begin()));
    }
  })
      .join();
  { // fork while other threads hold the seed mutex: the child must not deadlock
    std::atomic<bool> stop{false};
    std::vector<thread> busy;
    for (int i = 0; i < 3; ++i)
      busy.emplace_back([&] {
        while (!stop)
          rnd::seed_all_threads(1);
      });
    int hung = 0;
    std::fflush(stdout);
    for (int i = 0; i < 300 && hung == 0; ++i) {
      const pid_t pid = fork();
      if (pid == 0) {
        alarm(5);
        rnd::seed_all_threads(2);
        _exit(0);
      }
      int status = 0;
      waitpid(pid, &status, 0);
      hung += WIFSIGNALED(status);
    }
    stop = true;
    for (auto &t : busy)
      t.join();
    CHECK(hung == 0);
  }
}
#endif

static void test_review_6() {
  { // a lazy stream follows a process-wide reseed made by another thread
    auto stream = rnd::integers(0, 1'000'000);
    auto reals = rnd::reals(0.0, 1.0);
    auto normals = rnd::normals(0.0, 1.0);
    auto i = stream.begin();
    (void)*i;
    std::thread([] { rnd::seed_all_threads(77); }).join();
    Rng probe =
        rnd::global(); // applies the seed; the stream must continue from here
    ++i;
    CHECK(*i == probe.integer(0, 1'000'000));
    CHECK(*reals.begin() == probe.real(0.0, 1.0) &&
          *normals.begin() == probe.normal(0.0, 1.0));
  }
  { // a copied generator told about fork() moves on to the next millisecond
    rnd::UuidV7Generator gen;
    Rng r{u64{6}};
    gen.after_fork(); // nothing generated yet
    const std::chrono::sys_time<std::chrono::milliseconds> t{
        std::chrono::milliseconds{5000}};
    const auto a = gen(r, t);
    gen.after_fork();
    const auto b = gen(r, t);
    CHECK(a < b && a.timestamp() == t &&
          b.timestamp() == t + std::chrono::milliseconds{1});
  }
  { // Weibull, Cauchy and Empirical accept any generator
    std::mt19937_64 g{1};
    CHECK((*rnd::dist::Weibull::make(2))(g) >= 0 &&
          std::isfinite((*rnd::dist::Cauchy::make())(g)));
  }
}

void test_global() {
#if defined(__unix__) || defined(__APPLE__)
  // An entropy-seeded generator is reseeded in the child. This must precede
  // seed_all_threads.
  std::thread([] {
    Rng copy = rnd::global();
    CHECK(forked_value() != copy.next_u64());
  }).join();
  test_review_6_fork();
#endif
  test_review_6(); // calls seed_all_threads: must come after the entropy cases
  static const std::vector<int> v{1, 2, 3, 4, 5};
  static const std::vector<double> w{1, 2, 3, 4, 5};
  SAME(rnd::integer(1, 9), m.integer(1, 9));
  SAME(rnd::below(9), m.below(9));
  SAME(rnd::real(1.0, 2.0), m.real(1.0, 2.0));
  SAME(rnd::unit(), m.unit());
  SAME(rnd::unit<float>(), m.unit<float>());
  SAME(rnd::normal(), m.normal());
  SAME(rnd::exponential(2.0), m.exponential(2.0));
  SAME(rnd::coin(), m.coin());
  SAME(rnd::chance(0.3), m.chance(0.3));
  SAME(rnd::one_in(3), m.one_in(3));
  SAME(*rnd::choice(v), *m.choice(v));
  SAME(rnd::choice_ref(v)->get(), m.choice_ref(v)->get());
  SAME(*rnd::choices(v, 4), *m.choices(v, 4));
  SAME(rnd::sample(v, 3), m.sample(v, 3));
  SAME(rnd::distinct(1, 100, 5), m.distinct(1, 100, 5));
  SAME(rnd::permutation(6), m.permutation(6));
  SAME(*rnd::weighted_choice(v, w), *m.weighted_choice(v, w));
  SAME(*rnd::weighted_index(w), *m.weighted_index(w));
  SAME(*rnd::weighted_sample(v, w, 3), *m.weighted_sample(v, w, 3));
  SAME(rnd::bytes(11), m.bytes(11));
  SAME(rnd::string(9), m.string(9));
  SAME(rnd::string(9, "ab"), m.string(9, "ab"));
  SAME(rnd::hex(5), m.hex(5));
  SAME(rnd::nanoid(), m.nanoid());
  SAME(rnd::ulid().to_string().substr(10), m.ulid().to_string().substr(10));
  SAME(rnd::uuid_v4(), m.uuid_v4());
  SAME(rnd::dice(3, 6), m.dice(3, 6));
  SAME(rnd::dice_approx(50, 6), m.dice_approx(50, 6));
  SAME(*rnd::roll("3d6kh2"), *m.roll("3d6kh2"));
  SAME(rnd::roll("3d6!"_dice), m.roll("3d6!"_dice));
  SAME(rnd::log_normal(), m.log_normal());
  SAME(*rnd::triangular(0, 1, 2), *m.triangular(0, 1, 2));
  SAME(*rnd::geometric(0.2), *m.geometric(0.2));
  SAME(*rnd::gamma(2.0), *m.gamma(2.0));
  SAME(*rnd::beta(2, 3), *m.beta(2, 3));
  SAME(*rnd::poisson(50), *m.poisson(50));
  SAME(*rnd::binomial(100, 0.3), *m.binomial(100, 0.3));
  SAME(*rnd::zipf(100), *m.zipf(100));
  SAME(*rnd::dirichlet(w), *m.dirichlet(w));
  SAME(*rnd::negative_binomial(2, 0.5), *m.negative_binomial(2, 0.5));
  SAME(*rnd::chi_squared(3), *m.chi_squared(3));
  SAME(*rnd::student_t(3), *m.student_t(3));
  SAME(*rnd::multinomial(100, w), *m.multinomial(100, w));
  SAME(*rnd::composition(10, 4), *m.composition(10, 4));
  SAME(*rnd::derangement(5), *m.derangement(5));
  SAME(*rnd::hypergeometric(50, 10, 20), *m.hypergeometric(50, 10, 20));
  SAME(*rnd::poisson_disk(5, 5, 1), *m.poisson_disk(5, 5, 1));
  SAME((rnd::in_triangle<double>({0, 0}, {1, 0}, {0, 1})),
       (m.in_triangle<double>({0, 0}, {1, 0}, {0, 1})));
  SAME(rnd::in_annulus(1.0, 2.0), m.in_annulus(1.0, 2.0));
  SAME(rnd::in_cone(1.0), m.in_cone(1.0));
  SAME(rnd::cosine_hemisphere(), m.cosine_hemisphere());
  SAME(rnd::on_circle(), m.on_circle());
  SAME(rnd::in_disk(), m.in_disk());
  SAME(rnd::on_sphere(), m.on_sphere());
  SAME(rnd::in_ball(), m.in_ball());
  SAME(rnd::rotation(), m.rotation());
  enum class C { a, b, c };
  same_as_method(__LINE__, [](Rng &m) {
    return rnd::contiguous_enumerator(C::a, C::c) ==
           m.contiguous_enumerator(C::a, C::c);
  });
  same_as_method(__LINE__, [](Rng &m) {
    return *rnd::enumerator({C::a, C::c}) == *m.enumerator({C::a, C::c});
  });
  SAME(rnd::duration(std::chrono::seconds{1}, std::chrono::seconds{90}),
       m.duration(std::chrono::seconds{1}, std::chrono::seconds{90}));
  SAME(rnd::bits<130>(), m.bits<130>());
  {
    rnd::seed(u64{77});
    Rng m{u64{77}};
    for (int x : rnd::integers(1, 6) | std::views::take(5))
      CHECK(x == m.integer(1, 6));
    for (double x : rnd::reals(0.0, 1.0) | std::views::take(5))
      CHECK(x == m.real(0.0, 1.0));
    for (double x : rnd::normals(0.0, 1.0) | std::views::take(5))
      CHECK(x == m.normal(0.0, 1.0));
    std::vector<int> a = v, b = v;
    rnd::shuffle(a);
    m.shuffle(b);
    CHECK(a == b);
    rnd::partial_shuffle(a, 2);
    m.partial_shuffle(b, 2);
    CHECK(a == b);
    std::array<int, 3> x{}, y{};
    CHECK(rnd::sample_into(v, x) == 3 && m.sample_into(v, y) == 3 && x == y);
    std::array<std::byte, 13> p{}, q{};
    rnd::fill_bytes(p);
    m.fill_bytes(q);
    CHECK(p == q);
    std::array<char, 13> s{}, t{};
    CHECK(rnd::string_into(s).has_value() && m.string_into(t).has_value() &&
          s == t);
    rnd::hex_into(s);
    m.hex_into(t);
    CHECK(s == t && rnd::global() == m);
    // range adaptors
    CHECK((v | rnd::shuffled) == [&] {
      auto c = v;
      m.shuffle(c);
      return c;
    }());
    CHECK((v | rnd::sampled(3)) == m.sample(v, 3));
    CHECK(*(v | rnd::picked) == *m.choice(v));
    CHECK(!(std::vector<int>{} | rnd::picked));
    auto once = std::views::iota(0, 10) | rnd::shuffled;
    std::ranges::sort(once);
    CHECK(once == std::vector<int>(std::from_range, std::views::iota(0, 10)));
  }
  { // seeding
    rnd::seed("abc");
    CHECK(rnd::global() == Rng{rnd::seed_from("abc")});
    std::seed_seq q{1, 2};
    rnd::seed(q);
    CHECK(rnd::global() == Rng{q});
    const auto a = rnd::uuid_v7(), b = rnd::uuid_v7();
    CHECK(a < b && a.version() == 7 && a.timestamp().has_value());
  }
  { // ScopedStream nests and restores
    rnd::seed(u64{5});
    const Rng outer = rnd::global();
    {
      const rnd::ScopedStream one{9, 1};
      CHECK(rnd::global() == Rng{rnd::stream_seed(9, 1)});
      (void)rnd::coin();
      const Rng mid = rnd::global();
      {
        const rnd::ScopedStream two{9, 2};
        CHECK(rnd::global() == Rng{rnd::stream_seed(9, 2)});
      }
      CHECK(rnd::global() == mid);
    }
    CHECK(rnd::global() == outer);
  }
  { // seed_all_threads
    rnd::seed_all_threads(31);
    CHECK(rnd::global() == Rng{rnd::stream_seed(31, 0)});
    for (u64 i = 1; i <= 3; ++i) {
      std::thread([i] {
        CHECK(rnd::global() == Rng{rnd::stream_seed(31, i)});
      }).join();
    }
    std::thread([] {
      rnd::seed(u64{8}); // own seed: claims no stream number
      CHECK(rnd::global() == Rng{u64{8}});
    }).join();
    std::thread([] {
      CHECK(rnd::global() == Rng{rnd::stream_seed(31, 4)});
    }).join();
  }
  { // threads are independent by default
    u64 a = 0, b = 0;
    std::thread([&] { a = rnd::global().next_u64(); }).join();
    std::thread([&] { b = rnd::global().next_u64(); }).join();
    CHECK(a != b);
  }
#if defined(__unix__) || defined(__APPLE__)
  { // fork: a program-seeded generator is inherited as it is
    rnd::seed(u64{4});
    CHECK(forked_value() == Rng{u64{4}}.next_u64());
    std::thread([] { // stream handed out by seed_all_threads: inherited too
      Rng copy = rnd::global();
      CHECK(forked_value() == copy.next_u64());
    })
        .join();
  }
#endif
}

void test_parallel() {
  std::vector<double> a(20001), b(20001);
  const auto fn = [](Rng &r) { return r.normal(); };
  rnd::parallel_generate(a, 42, fn, 1);
  for (unsigned threads : {0u, 2u, 8u}) {
    rnd::parallel_generate(b, 42, fn, threads);
    CHECK(a == b);
  }
  for (std::size_t chunk : {0u, 1u, 4u}) {
    Rng r{rnd::stream_seed(42, chunk)};
    CHECK(a[chunk * 4096] == r.normal());
  }
  std::vector<double> none;
  rnd::parallel_generate(none, 1, fn);
  CHECK(throws<std::runtime_error>([&] {
    rnd::parallel_generate(
        a, 1, [](Rng &) -> double { throw std::runtime_error{"x"}; }, 4);
  }));
  const auto hit = [](Rng &r) { return r.dice(3, 6) >= 15; };
  const rnd::Estimate e = rnd::simulate(200000, 7, hit, 1);
  for (unsigned threads : {0u, 3u, 8u}) {
    const auto f = rnd::simulate(200000, 7, hit, threads);
    CHECK(f.mean == e.mean && f.variance == e.variance &&
          f.standard_error == e.standard_error);
  }
  const double p = 20.0 / 216;
  CHECK(e.trials == 200000 &&
        std::fabs(e.mean - p) < 5 * std::sqrt(p * (1 - p) / 200000));
  CHECK(std::fabs(e.variance - p * (1 - p)) < 0.005 &&
        std::fabs(e.standard_error - std::sqrt(e.variance / 200000)) < 1e-12);
  const auto zero = rnd::simulate(0, 1, hit),
             one = rnd::simulate(1, 1, [](Rng &) { return 3.0; });
  CHECK(zero.trials == 0 && zero.mean == 0 && one.mean == 3 &&
        one.variance == 0 && one.standard_error == 0);
  CHECK(throws<std::runtime_error>([&] {
    (void)rnd::simulate(10000, 1,
                        [](Rng &) -> double { throw std::runtime_error{"x"}; });
  }));
}

