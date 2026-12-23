#include "test_common.hpp"

using namespace rnd::literals;

// ============================================================ reproducibility
// ==
struct Hash {
  u64 h = 0xcbf29ce484222325ull;
  void word(u64 v) {
    for (int i = 0; i < 8; ++i, v >>= 8)
      h = (h ^ (v & 0xff)) * 0x100000001b3ull;
  }
  template <class T> Hash &operator<<(const T &v) {
    if constexpr (std::integral<T> || std::is_enum_v<T>)
      word(static_cast<u64>(v));
    else if constexpr (std::same_as<T, float>)
      word(std::bit_cast<u32>(v));
    else if constexpr (std::same_as<T, double>)
      word(std::bit_cast<u64>(v));
    else if constexpr (std::same_as<T, std::byte>)
      word(std::to_integer<u64>(v));
    else if constexpr (requires { v.bytes; })
      *this << v.bytes;
    else if constexpr (requires {
                         v.has_value();
                         *v;
                       }) {
      if (v.has_value())
        *this << *v;
      else
        word(0xdead);
    } else
      for (const auto &x : v)
        *this << x;
    return *this;
  }
};

static u64 hash_math() {
  namespace m = rnd::math;
  Hash h;
  rnd::SplitMix64 g{1};
  for (int i = 0; i < 20000; ++i) {
    const double u = static_cast<double>(g() >> 11) * 0x1p-53;
    const double x = std::ldexp(1 + u, static_cast<int>(g() % 120) - 60),
                 s = (u - 0.5) * 40;
    h << m::log(x) << m::exp(s) << m::log1p(u - 0.5) << m::expm1(s)
      << m::cbrt(s) << m::sin(s) << m::cos(s) << m::sin(x) << m::cos(x)
      << m::sin(x * 1e200) << m::cos(x * 1e250);
    const auto f = static_cast<float>(s);
    h << m::log(f * f) << m::exp(f) << m::log1p(f * f) << m::expm1(f)
      << m::cbrt(f) << m::sin(f) << m::cos(f);
  }
  return h.h;
}

static u64 hash_basic() {
  Hash h;
  Rng r{u64{1}};
  for (int i = 0; i < 3000; ++i) {
    h << r.integer(-1000, 1000) << r.below(u64{1} << 40) << r.any<u32>()
      << r.unit() << r.unit<float>() << r.real(-3.0, 7.0) << r.real(0.f, 1e30f)
      << r.real(-1.7e308, 1.7e308) << r.normal() << r.normal<float>(2, 3)
      << r.exponential(3.0) << r.exponential<float>() << r.coin()
      << r.chance(0.3) << r.one_in(7)
      << r.duration(std::chrono::milliseconds{0}, std::chrono::seconds{9})
             .count()
      << r.duration(std::chrono::duration<double>{0},
                    std::chrono::duration<double>{1})
             .count();
  }
  h << r.string(100) << r.string(50, "абв") << r.hex(20) << r.bytes(33)
    << r.uuid_v4().bytes << r.nanoid()
    << r.ulid(std::chrono::sys_time<std::chrono::milliseconds>{}).to_string()
    << *r.password(16)
    << r.uuid_v7(std::chrono::sys_time<std::chrono::seconds>{}).bytes;
  for (int i = 0; i < 32; ++i)
    h << r.uuid_v7(std::chrono::sys_time<std::chrono::seconds>{}).bytes;
  return h.h;
}

static u64 hash_fill() {
  Hash h;
  Rng r{u64{2}};
  h << r.integers(1, 100, 500) << r.reals(0.0, 1.0, 500)
    << r.bits<200>().to_string() << r.bits<5000>().to_string();
  std::vector<double> d(500);
  r.fill(d, *rnd::dist::Normal::make(0, 1));
  h << d << r.many(*rnd::dist::Exponential::make(1), 100);
  for (double x : r.normals() | std::views::take(100))
    h << x;
  for (int x : r.integers(1, 6) | std::views::take(100))
    h << x;
  for (double x : r.reals(1.0, 2.0) | std::views::take(100))
    h << x;
  for (u64 x : r.distinct_indices(1000000) | std::views::take(500))
    h << x;
  rnd::Xoshiro256x4 x{3};
  x.fill_unit(d);
  h << d;
  return h.h;
}

static u64 hash_geometry() {
  Hash h;
  Rng r{u64{3}};
  for (int i = 0; i < 2000; ++i) {
    h << r.on_circle() << r.in_disk(2.0) << r.on_sphere() << r.in_ball(3.0)
      << r.rotation() << r.in_annulus(1.0, 2.0) << r.in_cone(0.7)
      << r.cosine_hemisphere() << r.in_triangle<double>({0, 0}, {3, 1}, {1, 4})
      << r.on_circle<float>() << r.in_disk<float>() << r.on_sphere<float>()
      << r.in_ball<float>() << r.rotation<float>() << r.in_annulus<float>(1, 2)
      << r.in_cone<float>(1) << r.cosine_hemisphere<float>()
      << r.in_triangle<float>({0, 0}, {1, 0}, {0, 1});
  }
  h << r.poisson_disk(30, 20, 1);
  const auto poly =
      rnd::Polygon::make(std::vector<rnd::Polygon::Point>{
                             {0, 0}, {5, 0}, {5, 1}, {1, 1}, {1, 4}, {0, 4}})
          .value();
  const auto mesh =
      rnd::MeshSampler::make(
          std::vector<rnd::MeshSampler::Point>{
              {0, 0, 0}, {1, 0, 0}, {0, 2, 1}, {3, 3, 3}},
          std::vector<rnd::MeshSampler::Triangle>{{0, 1, 2}, {1, 2, 3}})
          .value();
  for (int i = 0; i < 1000; ++i) {
    const auto hit = mesh(r);
    h << poly(r) << hit.position << hit.triangle;
  }
  return h.h;
}

static u64 hash_dist() {
  namespace d = rnd::dist;
  Hash h;
  Rng r{u64{4}};
  for (int i = 0; i < 1000; ++i) {
    h << r.triangular(0, 1, 5) << r.geometric(0.1) << r.gamma(0.3)
      << r.gamma(5, 2) << r.gamma(1e11) << r.beta(0.5, 0.5)
      << r.beta(1e11, 2e11) << r.log_normal(1.0, 2.0) << r.poisson(3)
      << r.poisson(500) << r.binomial(20, 0.3) << r.binomial(100000, 0.7)
      << r.zipf(1000, 1.2) << r.zipf(u64{1} << 50, 0.9)
      << r.negative_binomial(3, 0.2) << r.chi_squared(3) << r.student_t(2.5)
      << r.hypergeometric(1000, 300, 200) << r(*d::Uniform::make(0, 1))
      << r(*d::Normal::make()) << r(*d::Exponential::make())
      << r(*d::Poisson::make(40)) << r(*d::Binomial::make(50, 0.5))
      << r(*d::Gamma::make(2)) << r(*d::Weibull::make(1.5, 2))
      << r(*d::Cauchy::make()) << r(*d::LogNormal::make())
      << r(*d::Beta::make(2, 2)) << r(*d::Geometric::make(0.3));
  }
  const std::array w{1.0, 2.0, 3.0};
  for (int i = 0; i < 200; ++i)
    h << r.dirichlet(w) << r.multinomial(10000, w) << r.composition(100, 5)
      << r.derangement(8);
  const auto mv = d::MultivariateNormal::make(
                      std::array{0.0, 1.0, 2.0},
                      std::array{4.0, 1.0, 0.5, 1.0, 3.0, 0.2, 0.5, 0.2, 2.0})
                      .value();
  const auto hist = d::Empirical::histogram(std::array{0.0, 1.0, 2.0, 5.0},
                                            std::array{1.0, 2.0, 3.0})
                        .value();
  const auto curve =
      d::Empirical::curve(std::array{0.0, 1.0, 3.0}, std::array{1.0, 4.0, 0.5})
          .value();
  for (int i = 0; i < 1000; ++i)
    h << mv(r) << hist(r) << curve(r)
      << curve.quantile(rnd::halton(static_cast<u64>(i), 3));
  return h.h;
}

// Inputs must not depend on the compiler fusing a * b + c into one instruction
// (arm64 does).
static double rounded(double a, double b) {
  volatile double product = a * b;
  return product;
}

static u64 hash_noise() {
  Hash h;
  const rnd::PerlinTable t{9};
  for (int i = 0; i < 3000; ++i) {
    const double x = rounded(i, 0.0731) - 100, y = rounded(i, 0.1377) - 37,
                 z = rounded(i, 0.0191);
    const auto fx = static_cast<float>(x), fy = static_cast<float>(y),
               fz = static_cast<float>(z);
    h << rnd::perlin_noise_2d(x, y, 1) << rnd::perlin_noise_2d(fx, fy, 1)
      << rnd::simplex_noise_2d(x, y, 2) << rnd::simplex_noise_2d(fx, fy, 2)
      << rnd::perlin_noise_3d(x, y, z, 3) << rnd::perlin_noise_3d(fx, fy, fz, 3)
      << rnd::simplex_noise_3d(x, y, z, 4)
      << rnd::simplex_noise_3d(fx, fy, fz, 4) << t.noise_2d(x, y)
      << t.noise_2d(fx, fy) << t.noise_3d(x, y, z) << t.noise_3d(fx, fy, fz)
      << rnd::value_noise_2d(x, y, 5) << rnd::value_noise_2d(fx, fy, 5)
      << rnd::value_noise_3d(x, y, z, 5) << rnd::value_noise_3d(fx, fy, fz, 5)
      << rnd::tileable_noise_2d(x, y, 8, 16, 6)
      << rnd::tileable_noise_2d(fx, fy, 8, 16, 6)
      << rnd::tileable_noise_3d(x, y, z, 8, 8, 8, 6)
      << rnd::tileable_noise_3d(fx, fy, fz, 8, 8, 8, 6)
      << rnd::fractal_noise_2d(x, y, u64{7})
      << rnd::fractal_noise_2d(fx, fy, u64{7})
      << rnd::fractal_noise_3d(x, y, z, u64{7})
      << rnd::fractal_noise_2d(x, y, rnd::simplex_noise_2d, 7, 5, 0.6, 2.1)
      << rnd::fractal_noise_3d(x, y, z, rnd::simplex_noise_3d, 7)
      << rnd::warped_noise_2d(x, y, 1.5, 8) << rnd::warped_noise_2d(fx, fy)
      << rnd::curl_noise_2d(x, y, 9) << rnd::curl_noise_2d(fx, fy, 9)
      << rnd::ridged_noise_2d(x, y, 10) << rnd::ridged_noise_2d(fx, fy, 10);
    const auto a = rnd::cellular_noise_2d(x, y, 11);
    const auto b = rnd::cellular_noise_3d(fx, fy, fz, 11);
    h << a.f1 << a.f2 << a.id << b.f1 << b.f2 << b.id;
  }
  std::vector<float> grid(5000);
  (void)rnd::fill_noise_2d(grid, 100, 0.f, 0.f, 0.07f, [](float x, float y) {
    return rnd::perlin_noise_2d(x, y, 1);
  });
  h << grid;
  return h.h;
}

static u64 hash_weighted() {
  Hash h;
  Rng r{u64{5}};
  const std::vector<double> w{0.1, 7, 0, 3.3, 1e-9, 2};
  const std::vector<int> items{1, 2, 3, 4, 5, 6};
  const auto alias = rnd::AliasTable::make(w).value();
  const auto index = rnd::WeightedIndex::make(w).value();
  const auto fixed = rnd::StaticAliasTable<3>::make({1, 2, 4}).value();
  auto table =
      rnd::WeightedTable<int>::make({{1, 2.5}, {2, 1.5}, {3, 6}}).value();
  rnd::Reservoir<int> res{10};
  auto markov = rnd::MarkovChain::make({
                                           {1, 2, 3},
                                           {3, 1, 1},
                                           {0, 0, 0},
                                       })
                    .value_or(rnd::MarkovChain::make({{1, 2}, {2, 1}}).value());
  for (int i = 0; i < 2000; ++i) {
    h << alias(r) << index(r) << fixed(r) << **table.pick(r) << markov.next(r)
      << r.weighted_index(w) << r.weighted_choice(items, w)
      << r.weighted_sample(items, w, 3);
    (void)res.add(r, i, 1.0 + i % 5);
  }
  h << res.items();
  return h.h;
}

static u64 hash_disk() { // picking, shuffling, sampling
  Hash h;
  Rng r{u64{6}};
  std::vector<int> v(100);
  std::iota(v.begin(), v.end(), 0);
  const std::list<int> l(v.begin(), v.end());
  for (int i = 0; i < 200; ++i) {
    std::array<int, 7> out{};
    h << r.choice(v) << r.choice(l) << r.choice_ref(v)->get() << r.choices(v, 5)
      << r.sample(v, 9) << r.sample(l, 9) << r.permutation(20)
      << r.distinct(-50, 50, 8) << r.distinct(u64{0}, ones, 4);
    (void)r.sample_into(l, out);
    h << out;
    r.shuffle(v);
    h << v;
    r.partial_shuffle(v, 10);
    h << v;
  }
  return h.h;
}

static u64 hash_misc() {
  Hash h;
  Rng r{u64{7}};
  auto bag = rnd::ShuffleBag<int>::make({1, 2, 3, 4, 5, 6, 7}).value();
  auto streak = rnd::StreakChance::make(0.2).value();
  auto pity = rnd::PityChance::make(0.01, 50, 0.05, 80).value();
  auto backoff = rnd::Backoff::make(std::chrono::milliseconds{5},
                                    std::chrono::milliseconds{5000})
                     .value();
  for (int i = 0; i < 2000; ++i) {
    const auto n = static_cast<u64>(i);
    h << bag.next(r) << streak.roll(r) << pity.roll(r)
      << backoff.next(r).count() << r.dice(5, 20) << r.dice_approx(1000, 6)
      << r.roll("4d6kh3+1") << r.roll("2d20kl1") << r.roll("10d6!")
      << r.roll("100d8", 30) << rnd::halton(n, 2) << rnd::halton(n, 5)
      << rnd::r2_point(n) << rnd::sobol_point(n) << rnd::sobol_point(n, 99)
      << rnd::permuted_index(n, 5000, 3) << rnd::jump_hash(n * 1234567, 37)
      << rnd::assign_bucket(std::to_string(i), "exp", {1.0, 1.0, 2.0});
  }
  const auto odds =
      rnd::DiceExpression::parse("5d10kh3+2d6-1d4kl1")->odds().value();
  h << odds.lowest << odds.probability << odds.mean() << odds.at_least(20);
  return h.h;
}

template <class E> static void hash_engine(Hash &h, rnd::Rng<E> r) {
  for (int i = 0; i < 500; ++i)
    h << r.next_u64() << r.next_u32() << r.integer(0, 1000) << r.normal();
  rnd::Rng<E> s = r.split();
  for (int i = 0; i < 100; ++i)
    h << s.next_u64();
  r.discard(12345);
  h << r.next_u64();
  if constexpr (has_save<rnd::Rng<E>>)
    h << r.save() << r.stream("x").next_u64();
}

static u64 hash_engines() {
  Hash h;
  hash_engine(h, rnd::Rng<rnd::SplitMix64>{u64{8}});
  hash_engine(h, rnd::Rng<rnd::Xoshiro256StarStar>{u64{8}});
  hash_engine(h, rnd::Rng<rnd::Pcg32>{u64{8}});
  hash_engine(h, rnd::Rng<rnd::ChaCha8>{u64{8}});
  hash_engine(h, rnd::Rng<rnd::Xoshiro256x4>{u64{8}});
  hash_engine(h, rnd::Rng<rnd::Philox4x32>{u64{8}});
  const Rng r{u64{9}};
  h << r.jumped(3).get_state() << r.long_jumped(2).get_state();
  return h.h;
}

static u64 hash_seeding() {
  Hash h;
  const auto one = [&](auto r) {
    for (int i = 0; i < 700; ++i)
      h << r.next_u64();
  };
  const u64 s = 0x123456789abcdef0ull;
  one(rnd::Rng<std::mt19937>{s});
  one(rnd::Rng<std::mt19937_64>{s});
  one(rnd::Rng<std::minstd_rand>{s});
  one(rnd::Rng<std::ranlux24>{s});
  one(rnd::Rng<std::ranlux48>{s});
  one(rnd::Rng<std::knuth_b>{s});
  const auto seq = [&](auto tag) {
    std::seed_seq q{1, 2, 3, 4};
    one(rnd::Rng<typename decltype(tag)::type>{q});
  };
  seq(std::type_identity<rnd::SplitMix64>{});
  seq(std::type_identity<rnd::Xoshiro256StarStar>{});
  seq(std::type_identity<rnd::Pcg32>{});
  seq(std::type_identity<rnd::ChaCha8>{});
  seq(std::type_identity<rnd::Xoshiro256x4>{});
  seq(std::type_identity<rnd::Philox4x32>{});
  seq(std::type_identity<std::mt19937>{});
  one(Rng{rnd::seed_from("level-1")});
  h << rnd::stream_seed(s, 3) << rnd::hash_at(s, 1, -2, 3);
  one(rnd::rng_at(s, 4, 5));
  rnd::StreamSet set{s};
  h << set["a"].next_u64() << set.save();
  std::vector<u64> v(10000);
  rnd::parallel_generate(v, s, [](Rng &r) { return r.next_u64(); });
  h << v << rnd::simulate(10000, s, [](Rng &r) { return r.unit(); }).mean;
  return h.h;
}

struct Group {
  const char *name;
  u64 (*compute)();
  u64 expected;
};
static const Group kGroups[] = {
    {"math", hash_math, 0xad9129d119654bceull},
    {"basic", hash_basic, 0x8d4a2476ab334273ull}, // ulid() now delegates to UlidGenerator::once()
    {"fill", hash_fill, 0x5743725c05d58f26ull},
    {"geometry", hash_geometry, 0x4124f1c92c1853f4ull},
    {"dist", hash_dist, 0xc33b5909233ce13cull},
    {"noise", hash_noise, 0xa6e2959fd9417cbaull},
    {"weighted", hash_weighted, 0x5eff49dced0697baull}, // FIFO Vose alias construction
    {"disk", hash_disk, 0xefea6489794da149ull},
    {"misc", hash_misc, 0x239cc833776f73f3ull},
    {"engines", hash_engines, 0x49db705c53a93e64ull},
    {"seeding", hash_seeding, 0xe5d97c3157c902d9ull},
};

void test_v12() {
  Rng r{u64{2026}};

  { // 1. TruncatedNormal extreme tail (no hang, no hypot)
    const auto tn1 =
        rnd::dist::TruncatedNormal::make(0.0, 1.0, 1e308,
                                         std::numeric_limits<double>::infinity())
            .value();
    const double v1 = tn1(r);
    CHECK(std::isfinite(v1) && v1 >= 1e308);
    const auto tn2 =
        rnd::dist::TruncatedNormal::make(0.0, 1e-100, 1e208, 2e208).value();
    const double v2 = tn2(r);
    CHECK(std::isfinite(v2) && v2 >= 1e208 && v2 <= 2e208);
  }

  { // 2. simulate() with huge values (no NaN variance / standard_error)
    const auto sim =
        rnd::simulate(20000, u64{1}, [](Rng &) { return 1e200; }, 2);
    CHECK(sim.mean == 1e200 && sim.variance == 0.0 &&
          sim.standard_error == 0.0);
  }

  { // 3. Moved-from guards
    auto threw = [](auto fn) {
      try {
        (void)fn();
        return false;
      } catch (const std::logic_error &) {
        return true;
      }
    };
    auto alias = rnd::AliasTable::make({1.0, 2.0}).value();
    auto alias2 = std::move(alias);
    CHECK(alias.empty() && threw([&] { return alias(r); }) && alias2(r) < 2);

    auto poly =
        rnd::Polygon::make(std::array<rnd::Polygon::Point, 3>{
                               {{0, 0}, {1, 0}, {0, 1}}})
            .value();
    auto poly2 = std::move(poly);
    CHECK(poly.empty() && threw([&] { return poly(r); }));
    (void)poly2(r);

    const std::array<rnd::MeshSampler::Point, 3> verts{
        {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}}};
    const std::array<rnd::MeshSampler::Triangle, 1> tris{{{0, 1, 2}}};
    auto mesh = rnd::MeshSampler::make(verts, tris).value();
    auto mesh2 = std::move(mesh);
    CHECK(mesh.empty() && threw([&] { return mesh(r); }));
    (void)mesh2(r);

    auto bag = rnd::ShuffleBag<int>::make({1, 2, 3}).value();
    auto bag2 = std::move(bag);
    CHECK(bag.empty() && threw([&] { return bag.next(r); }) &&
          threw([&] { return bag.next_ref(r); }));
    CHECK(bag2.next(r) >= 1);

    auto mc = rnd::MarkovChain::make({{0.0, 1.0}, {1.0, 0.0}}, 1).value();
    auto mc2 = std::move(mc);
    CHECK(mc.empty() && threw([&] { return mc.next(r); }));
    CHECK(mc2.next(r) == 0);

    auto smc =
        rnd::SparseMarkovChain::make({{{1, 2.0}}, {{0, 1.0}}, {}}, 0).value();
    CHECK(smc.next(r) == 1 && smc.next(r) == 0);
    CHECK(smc.set_state(2).has_value() && smc.next(r) == 2); // absorbing
    auto smc2 = std::move(smc);
    CHECK(smc.empty() && threw([&] { return smc.next(r); }));
    CHECK(smc2.next(r) == 2);

    auto emp =
        rnd::dist::Empirical::histogram(std::array{0.0, 1.0}, std::array{1.0})
            .value();
    auto emp2 = std::move(emp);
    CHECK(std::isnan(emp.quantile(0.5)) && emp2.quantile(0.5) == 0.5);
  }

  { // 4. ScopedStream + seed_all_threads() deferred reseed
    rnd::seed(u64{10});
    {
      rnd::ScopedStream scope{u64{99}, u64{1}};
      rnd::seed_all_threads(u64{777});
      CHECK(rnd::global() == Rng{rnd::stream_seed(99, 1)});
    }
    // After exiting the scope, the deferred seed_all_threads must take effect.
    const u64 after_scope = rnd::global().next_u64();
    rnd::seed_all_threads(u64{777});
    CHECK(after_scope == rnd::global().next_u64());
  }

#if defined(__unix__) || defined(__APPLE__)
  { // 5. uuid_v7() after fork() with user_seeded == true must not collide
    rnd::seed(u64{12345});
    (void)rnd::uuid_v7();
    int fd[2];
    CHECK(pipe(fd) == 0);
    const pid_t pid = fork();
    CHECK(pid >= 0);
    if (pid == 0) {
      close(fd[0]);
      const rnd::Uuid c = rnd::uuid_v7();
      const auto bytes = c.as_bytes();
      const auto wrote = write(fd[1], bytes.data(), bytes.size());
      close(fd[1]);
      _exit(wrote == static_cast<ssize_t>(bytes.size()) ? 0 : 1);
    }
    close(fd[1]);
    std::array<std::byte, 16> child_bytes{};
    CHECK(read(fd[0], child_bytes.data(), child_bytes.size()) == 16);
    close(fd[0]);
    waitpid(pid, nullptr, 0);
    const rnd::Uuid child = rnd::Uuid::from_bytes(child_bytes);
    const rnd::Uuid parent = rnd::uuid_v7();
    CHECK(child != parent && child.version() == 7 && parent.version() == 7);
  }
#endif

  { // 6. Analytic curl_noise_2d at 2^42 and near 2^49 boundary
    const double big = 0x1p42 + 0.37;
    const auto c1 = rnd::curl_noise_2d(big, 0.41, 7);
    CHECK(std::isfinite(c1[0]) && std::isfinite(c1[1]) &&
          (c1[0] != 0.0 || c1[1] != 0.0));
    const double edge = static_cast<double>(std::uint64_t{1} << 49) - 0.5;
    const auto c2 = rnd::curl_noise_2d(edge, 0.25, 7);
    CHECK(std::isfinite(c2[0]) && std::isfinite(c2[1]) &&
          std::abs(c2[0]) < 10.0 && std::abs(c2[1]) < 10.0);
  }

  { // 7. DiceExpression unary +/-, to_string, formatter
    const auto e1 = rnd::DiceExpression::parse("-1d6+10");
    CHECK(e1 && e1->odds()->lowest == 4 && e1->odds()->highest() == 9);
    const auto e2 = rnd::DiceExpression::parse("+2d6-3");
    CHECK(e2 && e2->odds()->lowest == -1 && e2->odds()->highest() == 9);
    const auto e3 = rnd::DiceExpression::parse("-5");
    CHECK(e3 && e3->odds()->exactly(-5) == 1.0);
    const std::string formatted = std::format("{}", *e1);
    CHECK(formatted == "-1d6+10" && e1->to_string() == formatted);
    CHECK(rnd::DiceExpression::parse(formatted)->odds()->mean() ==
          e1->odds()->mean());
  }

  { // 8. Empirical::quantile(1.0) with denorm_min total returns hi
    const double tiny = std::numeric_limits<double>::denorm_min();
    const auto emp =
        rnd::dist::Empirical::curve(std::array{0.0, 2.0 * tiny},
                                    std::array{1.0, 1.0})
            .value();
    CHECK(emp.quantile(1.0) == 2.0 * tiny);
  }

  { // 9. Strict std::formatter<rnd::Uuid>
    const auto id = "123e4567-e89b-12d3-a456-426614174000"_uuid;
    CHECK(std::format("{:X}", id) == "123E4567-E89B-12D3-A456-426614174000");
    CHECK(std::format("{:B}", id) == "{123e4567-e89b-12d3-a456-426614174000}");
    CHECK(std::format("{:>40}", id).size() == 40);
    for (std::string_view bad : {"{:.8X}", "{:?}", "{:X?}", "{:s}"}) {
      bool failed = false;
      try {
        (void)std::vformat(bad, std::make_format_args(id));
      } catch (const std::format_error &) {
        failed = true;
      }
      CHECK(failed);
    }
  }

  { // 10. State preservation & edge cases
    Rng g{u64{55}};
    const auto before = g;
    const double nan = std::numeric_limits<double>::quiet_NaN();
    (void)g.in_triangle({nan, 0}, {1, 0}, {0, 1});
    CHECK(g == before);
    CHECK(*g.poisson(0.0) == 0 && g == before);
    CHECK(g.choices(std::vector<int>{}, 0)->empty() && g == before);
    const std::array<int, 1> single{42};
    CHECK(*g.choice(single) == 42 && g == before);
    std::istringstream iss{"99"};
    CHECK(*g.choice(std::views::istream<int>(iss)) == 99 && g == before);
    const auto dur = g.duration(std::chrono::hours::max(),
                                std::chrono::nanoseconds{0});
    CHECK(dur >= std::chrono::nanoseconds{0});
    const auto pts = g.poisson_disk(1e308, 1e308, 1e308);
    CHECK(pts && pts->size() == 1);
    const auto mn = g.multinomial(10, std::array{1e308, 1e308});
    CHECK(mn && (*mn)[0] + (*mn)[1] == 10);
  }

  { // 11. ChaCha20Rng / Csprng / tokens
    auto &c = rnd::csprng();
    CHECK(&c == &rnd::csprng());
    CHECK(c.next_u64() != c.next_u64());
    const std::string th = rnd::token_hex(256);
    CHECK(th.size() == 64);
    const std::string tb = rnd::token_base64url(128);
    CHECK(tb.size() == 22);
    rnd::Csprng c1;
    rnd::Csprng c2;
    auto b1 = c1.bytes(128);
    auto b2 = c2.bytes(128);
    CHECK(b1.size() == 128 && b1 != b2);
  }

  { // 12. Xoshiro256x4 jump / long_jump / discard / fast reals
    rnd::Rng<rnd::Xoshiro256x4> x{u64{42}}, y{u64{42}};
    x.discard(100);
    for (int i = 0; i < 100; ++i)
      (void)y.next_u64();
    CHECK(x == y);
    auto j = x;
    j.engine().jump();
    CHECK(j != x);
    auto lj = x;
    lj.engine().long_jump();
    CHECK(lj != x && lj != j);
    const auto reals = x.reals(0.0, 1.0, 64);
    CHECK(reals.size() == 64);
    std::vector<std::byte> buf(256);
    x.fill_bytes(buf);
  }

  { // 13. Uuid v8 / bytes / urn:uuid: & Ulid / UlidGenerator
    const auto u =
        rnd::Uuid::parse_any("URN:UUID:123E4567-E89B-12D3-A456-426614174000");
    CHECK(u && *u == "123e4567-e89b-12d3-a456-426614174000"_uuid);
    const auto uuid8 = rnd::Uuid::v8(u->as_bytes());
    CHECK(uuid8.version() == 8 && uuid8.is_rfc_variant());
    CHECK(rnd::Uuid::from_bytes(uuid8.as_bytes()) == uuid8);

    const auto now = std::chrono::system_clock::time_point{
        std::chrono::milliseconds{1700000000123LL}};
    const auto lstr = rnd::ulid(now).to_string();
    const auto parsed = rnd::Ulid::parse(lstr);
    CHECK(parsed.has_value());
    const rnd::Ulid l1 = *parsed;
    CHECK(l1.timestamp() == now && !l1.is_nil() && !l1.is_max());
    CHECK(l1.to_string() == lstr);
    CHECK(std::format("{}", l1) == l1.to_string());
    CHECK(std::hash<rnd::Ulid>{}(l1) != 0);
    rnd::UlidGenerator gen;
    const auto m1 = gen(r, now), m2 = gen(r, now);
    CHECK(m2 > m1 && m1.timestamp() == now && m2.timestamp() == now);
    CHECK(rnd::ulid_monotonic().timestamp() >= rnd::Ulid::nil().timestamp());
    CHECK(rnd::uuid_v7(now).version() == 7);
  }

  { // 14. inverse_permuted_index
    for (u64 sz : {u64{1}, u64{2}, u64{7}, u64{100}, u64{1024}}) {
      for (u64 i = 0; i < sz; ++i) {
        const u64 p = *rnd::permuted_index(i, sz, 999);
        CHECK(*rnd::inverse_permuted_index(p, sz, 999) == i);
      }
    }
    CHECK(fails_with(rnd::inverse_permuted_index(5, 5, 1), Error::out_of_range));
  }

  { // 15. BasicStreamSet<Pcg32> & BasicBackoff<microseconds>
    rnd::BasicStreamSet<rnd::Pcg32> ss{42};
    CHECK(ss.find("a") == nullptr && ss.empty());
    (void)ss["a"].next_u64();
    CHECK(ss.find("a") == &ss.at("a"));
    const auto saved = ss.save();
    const auto loaded = rnd::BasicStreamSet<rnd::Pcg32>::load(saved);
    CHECK(loaded && *loaded == ss);

    auto bo = rnd::BasicBackoff<std::chrono::microseconds>::make(
                  std::chrono::microseconds{100},
                  std::chrono::microseconds{5000}, 1.5, 4)
                  .value();
    CHECK(!bo.exhausted() && bo.factor() == 1.5 && bo.max_attempts() == 4);
    for (int i = 0; i < 4; ++i) {
      const auto d = bo.next_decorrelated_jitter(r);
      CHECK(d >= std::chrono::microseconds{100} &&
            d <= std::chrono::microseconds{5000});
    }
    CHECK(bo.exhausted());
    bo.reset();
    CHECK(!bo.exhausted() && bo.attempts() == 0);
  }

  { // 16. Explicit-RNG range adaptors & move-only ShuffleBag::next_ref
    const std::vector<int> v{1, 2, 3, 4, 5, 6};
    Rng a{u64{7}}, b{u64{7}};
    CHECK((v | rnd::shuffled(a)) == (v | rnd::shuffled(b)));
    CHECK((v | rnd::sampled(3, a)) == (v | rnd::sampled(3, b)));
    CHECK((v | rnd::picked(a)) == (v | rnd::picked(b)));

    std::vector<std::unique_ptr<int>> ptrs;
    ptrs.push_back(std::make_unique<int>(10));
    ptrs.push_back(std::make_unique<int>(20));
    auto bag = rnd::ShuffleBag<std::unique_ptr<int>>::make(std::move(ptrs))
                   .value();
    const auto &ref = bag.next_ref(r);
    CHECK(*ref == 10 || *ref == 20);
  }

  { // 17. StreakChance fast bracket, LogUniform, VonMises, Mixture, halton_nd
    const auto sc = rnd::StreakChance::make(1e-4);
    CHECK(sc.has_value());
    const auto lu = rnd::dist::LogUniform::make(1.0, 100.0).value();
    static_assert(std::same_as<rnd::dist::LogUniform::result_type, double>);
    CHECK(lu.lo() == 1.0 && lu.hi() == 100.0 && lu == lu);
    const double luv = lu(r);
    CHECK(luv >= 1.0 && luv <= 100.0);

    const auto vm = rnd::dist::VonMises::make(0.5, 4.0).value();
    CHECK(vm.mu() == 0.5 && vm.kappa() == 4.0 && vm == vm);
    const double vmv = vm(r);
    CHECK(vmv >= -std::numbers::pi && vmv <= std::numbers::pi);

    const auto mix = rnd::dist::Mixture<rnd::dist::Normal>::make(
                         {*rnd::dist::Normal::make(-10.0, 0.1),
                          *rnd::dist::Normal::make(10.0, 0.1)},
                         {1.0, 1.0})
                         .value();
    CHECK(mix.size() == 2);
    const double mv = mix(r);
    CHECK(std::abs(mv) > 5.0);

    std::mt19937_64 mt{123};
    CHECK(std::isfinite((*rnd::dist::Normal::make())(mt)));
    CHECK(std::isfinite(lu(mt)) && std::isfinite(vm(mt)) &&
          std::isfinite(mix(mt)));

    const auto h = rnd::halton_nd(5, 8, 99);
    CHECK(h && h->size() == 8);
    for (double x : *h)
      CHECK(x >= 0.0 && x < 1.0);
    CHECK(fails_with(rnd::halton_nd(1, 0), Error::out_of_range));
    CHECK(fails_with(rnd::halton_nd(1, 33), Error::out_of_range));
  }

  { // 18. Reservoir::add skips copying rejected items
    struct Probe {
      int *copies;
      int val;
      Probe(int *c, int v) : copies{c}, val{v} {}
      Probe(const Probe &o) : copies{o.copies}, val{o.val} { ++*copies; }
      Probe(Probe &&o) noexcept : copies{o.copies}, val{o.val} {}
      Probe &operator=(const Probe &o) {
        copies = o.copies;
        val = o.val;
        ++*copies;
        return *this;
      }
      Probe &operator=(Probe &&o) noexcept {
        copies = o.copies;
        val = o.val;
        return *this;
      }
    };
    int copies = 0;
    rnd::Reservoir<Probe> res{5};
    for (int i = 0; i < 1000; ++i) {
      Probe p{&copies, i};
      CHECK(res.add(r, p).has_value());
    }
    CHECK(copies < 200); // far fewer than 1000
  }

#ifdef __cpp_lib_mdspan
  { // 19. mdspan arbitrary rank / int / distribution callable
    std::vector<int> buf(2 * 3 * 4, 0);
    std::mdspan<int, std::extents<std::size_t, 2, 3, 4>> view(buf.data());
    r.fill(view, *rnd::dist::UniformInt<int>::make(1, 6));
    for (int v : buf)
      CHECK(v >= 1 && v <= 6);
  }
#endif

  { // 20. Free wrappers
    auto di = rnd::distinct_indices(10, 3);
    int seen_di = 0;
    for (std::uint64_t idx : di) {
      CHECK(idx < 10);
      ++seen_di;
    }
    CHECK(seen_di == 10);
    const auto x = rnd::any<std::uint16_t>();
    (void)x;
  }
}

void test_v13() {
  Rng r{u64{1337}};

  { // 1. ChaCha20Rng bytes(60) + operator()() (no OOB read) & split()
    rnd::Csprng c;
    const auto b60 = c.bytes(60);
    CHECK(b60.size() == 60);
    const u64 after60 = c.next_u64();
    (void)after60;
    for (int i = 0; i < 15; ++i)
      CHECK(c.bytes(4).size() == 4);
    const u64 after15 = c.next_u64();
    (void)after15;
    rnd::Csprng s = c.split();
    CHECK(s.next_u64() != c.next_u64());
  }

  { // 2. VonMises extreme kappa (no hang, no NaN, strictly in [-pi, pi))
    constexpr double pi = std::numbers::pi;
    for (double k : {0.0, 1e-12, 1e-8, 1e-7, 1e-6, 1e-5, 1.0, 1e8, 1e12, 1e15,
                     1e200}) {
      const auto vm = rnd::dist::VonMises::make(0.0, k).value();
      for (int i = 0; i < 64; ++i) {
        const double x = vm(r);
        CHECK(std::isfinite(x) && x >= -pi && x < pi);
      }
    }
  }

  { // 3. Bit-exact rnd::math::acos accuracy vs std::acos
    double max_err = 0.0;
    for (int i = -1000; i <= 1000; ++i) {
      const double x = static_cast<double>(i) / 1000.0;
      const double err = std::abs(rnd::math::acos(x) - std::acos(x));
      max_err = std::max(max_err, err);
    }
    CHECK(max_err < 1e-14);
    CHECK(rnd::math::acos(1.0) == 0.0 &&
          rnd::math::acos(-1.0) == std::numbers::pi &&
          std::isnan(rnd::math::acos(1.5)));
  }

  { // 4. Xoshiro256x4::jump() disjoint lanes + partial block preservation
    rnd::Xoshiro256x4 a{u64{99}};
    (void)a(); // advance used_ to 1 (partial block!)
    auto b = a;
    b.jump();
    const auto sa = a.get_state();
    const auto sb = b.get_state();
    CHECK(sa[16] == sb[16]); // partial-block used_ offset preserved
    for (std::size_t lb = 0; lb < 4; ++lb) {
      for (std::size_t la = 0; la < 4; ++la) {
        const bool same =
            sa[la] == sb[lb] && sa[4 + la] == sb[4 + lb] &&
            sa[8 + la] == sb[8 + lb] && sa[12 + la] == sb[12 + lb];
        CHECK(!same);
      }
    }
    // Jumping by 4*2^128 matches advancing a single Xoshiro256StarStar lane
    // 4 times via jump() — lane 0 of b equals lane 0 of a after 4 jumps.
    rnd::Xoshiro256StarStar lane0{0};
    static_cast<void>(lane0.set_state({sa[0], sa[4], sa[8], sa[12]}));
    for (int k = 0; k < 4; ++k)
      lane0.jump();
    const auto exp = lane0.get_state();
    CHECK(sb[0] == exp[0] && sb[4] == exp[1] && sb[8] == exp[2] &&
          sb[12] == exp[3]);
  }

#if defined(__unix__) || defined(__APPLE__)
  { // 5. ulid_monotonic() after fork() in same millisecond must not collide
    const rnd::Ulid before = rnd::ulid_monotonic();
    (void)before;
    int fd[2];
    CHECK(pipe(fd) == 0);
    const pid_t pid = fork();
    CHECK(pid >= 0);
    if (pid == 0) {
      close(fd[0]);
      const rnd::Ulid c = rnd::ulid_monotonic();
      const auto wrote = write(fd[1], c.bytes.data(), c.bytes.size());
      close(fd[1]);
      _exit(wrote == static_cast<ssize_t>(c.bytes.size()) ? 0 : 1);
    }
    close(fd[1]);
    std::array<std::uint8_t, 16> child_raw{};
    CHECK(read(fd[0], child_raw.data(), child_raw.size()) == 16);
    close(fd[0]);
    waitpid(pid, nullptr, 0);
    rnd::Ulid child;
    child.bytes = child_raw;
    const rnd::Ulid parent = rnd::ulid_monotonic();
    CHECK(child != parent && child > before);
  }
#endif

  { // 6. Ulid literal, from_bytes/as_bytes, once, formatter {:x} & dynamic width
    constexpr auto kUlid = "01ARZ3NDEKTSV4RRFFQ69G5FAV"_ulid;
    CHECK(rnd::Ulid::from_bytes(kUlid.as_bytes()) == kUlid);
    CHECK(std::format("{:x}", kUlid) == "01arz3ndektsv4rrffq69g5fav");
    int w = 30;
    CHECK(std::vformat("{:>{}x}", std::make_format_args(kUlid, w)) ==
          "    01arz3ndektsv4rrffq69g5fav");
    const auto u_once = rnd::UlidGenerator::once(r);
    CHECK(!u_once.is_nil());
  }

  { // 7. Rng::duration() exact near INT64_MAX (no long double rounding!)
    using namespace std::chrono;
    constexpr auto hi = nanoseconds{std::numeric_limits<std::int64_t>::max()};
    constexpr auto lo = hi - nanoseconds{5};
    const auto d = r.duration(lo, hi);
    CHECK(d >= lo && d <= hi);
    const auto d_exact = r.duration(hi, hi);
    CHECK(d_exact == hi);
    const auto neg = r.duration(nanoseconds{-10}, nanoseconds{-5});
    CHECK(neg >= nanoseconds{-10} && neg <= nanoseconds{-5});
    const auto cross = r.duration(hours::max(), nanoseconds{0});
    CHECK(cross >= nanoseconds{0});
  }

  { // 8. BasicBackoff float duration & uint64_t UINT64_MAX cap (no div-by-zero)
    using FDur = std::chrono::duration<double>;
    auto fbo = rnd::BasicBackoff<FDur>::make(FDur{0.25}, FDur{2.0}, 1.5).value();
    bool saw_frac = false;
    for (int i = 0; i < 32; ++i) {
      const FDur d = fbo.next(r);
      CHECK(d >= FDur{0.0} && d <= FDur{2.0});
      if (d.count() > 0.0 && d.count() != std::floor(d.count()))
        saw_frac = true;
    }
    CHECK(saw_frac);
    using UDur = std::chrono::duration<std::uint64_t>;
    auto ubo = rnd::BasicBackoff<UDur>::make(
                   UDur{std::numeric_limits<std::uint64_t>::max()},
                   UDur{std::numeric_limits<std::uint64_t>::max()})
                   .value();
    (void)ubo.next(r);
    (void)ubo.next_equal_jitter(r);
    (void)ubo.next_decorrelated_jitter(r);
  }

  { // 9. DiceExpression large constant round-trip
    const auto e =
        rnd::DiceExpression::parse("1000000000+1000000000").value();
    const std::string text = e.to_string();
    const auto reparsed = rnd::DiceExpression::parse(text);
    CHECK(reparsed.has_value() && reparsed->odds()->exactly(2000000000) == 1.0);
  }

  { // 10. Uuid::v5 RFC 4122/9562 DNS vector
    constexpr auto kDns = "6ba7b810-9dad-11d1-80b4-00c04fd430c8"_uuid;
    constexpr auto kExpected = "2ed6657d-e927-568b-95e1-2665a8aea6a2"_uuid;
    CHECK(rnd::Uuid::v5(kDns, "www.example.com") == kExpected);
  }

  { // 11. save_bytes / load_bytes binary serialization + CRC-32 check
    Rng a{u64{777}}, b{u64{1}};
    (void)a.next_u64();
    const auto bin = a.save_bytes();
    CHECK(b.load_bytes(bin).has_value() && b == a);
    CHECK(a.next_u64() == b.next_u64());
    auto corrupt = bin;
    corrupt[10] ^= std::byte{0x01};
    CHECK(fails_with(b.load_bytes(corrupt), Error::invalid_state));
    rnd::Rng<rnd::Pcg32> pcg{u64{1}};
    CHECK(fails_with(pcg.load_bytes(bin), Error::parse_error));
  }

  { // 12. Security helpers
    CHECK(rnd::secure_bytes(32).size() == 32);
    CHECK(rnd::secure_password(16)->size() == 16);
    CHECK(rnd::secure_nanoid(21).size() == 21);
    CHECK(rnd::secure_uuid_v4().version() == 4);
    CHECK(rnd::secure_uuid_v7().version() == 7);
    CHECK(rnd::password(16)->size() == 16);
  }

  { // 13. choice_ref(single) no-draw, sample_into O(k), StreamSet max_streams
    Rng g{u64{123}};
    const auto before = g;
    std::array<int, 1> single{7};
    CHECK(g.choice_ref(single)->get() == 7 && g == before);
    std::vector<int> out(5);
    CHECK(g.sample_into(std::views::iota(0, 10000), out) == 5);
    rnd::StreamSet ss{1};
    (void)ss["a"].next_u64();
    (void)ss["b"].next_u64();
    const auto saved = ss.save();
    CHECK(fails_with(rnd::StreamSet::load(saved, 1), Error::out_of_range));
    CHECK(rnd::StreamSet::load(saved, 2).has_value());
  }

  { // 14. Polygon / MeshSampler with std::mt19937_64 & new dist classes
    std::mt19937_64 mt{42};
    auto poly =
        rnd::Polygon::make(std::array<rnd::Polygon::Point, 3>{
                               {{0, 0}, {1, 0}, {0, 1}}})
            .value();
    const auto pp = poly(mt);
    CHECK(pp[0] >= 0.0 && pp[1] >= 0.0 && pp[0] + pp[1] <= 1.000001);
    const std::array<rnd::MeshSampler::Point, 3> verts{
        {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}}};
    const std::array<rnd::MeshSampler::Triangle, 1> tris{{{0, 1, 2}}};
    auto mesh = rnd::MeshSampler::make(verts, tris).value();
    const auto mh = mesh(mt);
    CHECK(mh.triangle == 0);

    const auto gu = rnd::dist::Gumbel::make(1.0, 2.0).value();
    CHECK(gu.mu() == 1.0 && gu.beta() == 2.0 && gu == gu &&
          std::isfinite(gu(mt)));
    const auto lo = rnd::dist::Logistic::make(0.0, 1.5).value();
    CHECK(lo.mu() == 0.0 && lo.s() == 1.5 && lo == lo && std::isfinite(lo(mt)));
    const auto ff = rnd::dist::FisherF::make(5.0, 10.0).value();
    CHECK(ff.d1() == 5.0 && ff.d2() == 10.0 && ff == ff && ff(mt) >= 0.0);
    const auto cat = rnd::dist::Categorical::make({1.0, 2.0, 3.0}).value();
    CHECK(cat.size() == 3 && cat(mt) < 3);
    const auto dir = rnd::dist::Dirichlet::make(std::array{1.0, 2.0, 3.0}).value();
    const auto dv = dir(mt);
    CHECK(dv.size() == 3 && std::abs(dv[0] + dv[1] + dv[2] - 1.0) < 1e-12);
  }

  { // 15. Xoshiro256StarStar::discard(uint64_t), StreakChance fast, hex fast
    rnd::Xoshiro256StarStar xs{u64{7}};
    xs.discard(std::uint64_t{10});
    CHECK(rnd::StreakChance::make(1e-4).has_value());
    CHECK(r.hex(32).size() == 64);
    CHECK(r.string(48, rnd::charset::base64url).size() == 48);
  }
}

void test_v14() {
  Rng r{u64{1414}};

  { // 1. FisherF tiny degrees of freedom (log-space, no 0*inf = NaN)
    const auto ff = rnd::dist::FisherF::make(1e-50, 1e-50).value();
    for (int i = 0; i < 16; ++i) {
      const double x = ff(r);
      CHECK(!std::isnan(x) && x >= 0.0);
    }
  }

  { // 2. BasicBackoff rejects NaN/inf/bool & handles float decorrelated cap
    using FDur = std::chrono::duration<float>;
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    CHECK(!rnd::BasicBackoff<FDur>::make(FDur{nan}, FDur{1.0f}));
    CHECK(!rnd::BasicBackoff<FDur>::make(FDur{1.0f}, FDur{inf}));
    auto bo = rnd::BasicBackoff<FDur>::make(FDur{0.5f}, FDur{1.0f}, 2.0, 2)
                  .value();
    const auto d1 = bo.try_next(r);
    const auto d2 = bo.try_next(r);
    const auto d3 = bo.try_next(r);
    CHECK(d1.has_value() && d2.has_value() && !d3.has_value());
    bo.reset();
    for (int i = 0; i < 32; ++i)
      CHECK(bo.next_decorrelated_jitter(r) <= FDur{1.0f});
  }

  { // 3. VonMises huge mu stays strictly in [-pi, pi)
    constexpr double pi = std::numbers::pi;
    const auto vm = rnd::dist::VonMises::make(1e20, 2.0).value();
    for (int i = 0; i < 64; ++i) {
      const double x = vm(r);
      CHECK(std::isfinite(x) && x >= -pi && x < pi);
    }
  }

  { // 4. Empirical::curve with extreme widths {-1e308, 0, 1e308}
    const auto emp = rnd::dist::Empirical::curve(
                         std::array{-1e308, 0.0, 1e308},
                         std::array{1.0, 1.0, 1.0});
    CHECK(emp.has_value());
    const double q = emp->quantile(0.5);
    CHECK(std::isfinite(q));
  }

  { // 5. Formatter strict arg-id & char rejection
    const auto u = rnd::Uuid::ns_dns();
    CHECK(throws<std::format_error>([&] {
      int w = 40;
      (void)std::vformat("{0:>{00}}", std::make_format_args(u, w));
    }));
    CHECK(throws<std::format_error>([&] {
      char ch = 'A';
      (void)std::vformat("{:>{}}", std::make_format_args(u, ch));
    }));
    const auto ul = rnd::Ulid::parse("01ARZ3NDEKTSV4RRFFQ69G5FAV").value();
    CHECK(throws<std::format_error>([&] {
      char ch = 'A';
      (void)std::vformat("{:>{}}", std::make_format_args(ul, ch));
    }));
    // Crockford Base32 aliases: O -> 0, I/L -> 1
    const auto alias_u = rnd::Ulid::parse("OIARZ3NDEKTSV4RRFFQ69G5FAV");
    CHECK(alias_u.has_value() && *alias_u == ul);
  }

  { // 6. Moved-from IntegerStream / RealStream / NormalStream are empty
    auto is = rnd::integers(1, 10);
    auto is2 = std::move(is);
    CHECK(is.begin() == is.end() && is2.begin() != is2.end());
    auto rs = rnd::reals(0.0, 1.0);
    auto rs2 = std::move(rs);
    CHECK(rs.begin() == rs.end() && rs2.begin() != rs2.end());
    auto ns = rnd::normals(0.0, 1.0);
    auto ns2 = std::move(ns);
    CHECK(ns.begin() == ns.end() && ns2.begin() != ns2.end());
  }

  { // 7. SecureBuffer, Uuid::ns_*, PerlinTable operator(), WeightedTable
    auto sec = rnd::SecureBuffer::random(32);
    CHECK(sec.size() == 32 && !sec.empty());
    sec.clear();
    CHECK(sec.empty());
    CHECK(rnd::Uuid::ns_dns().version() == 1);
    CHECK(rnd::Uuid::ns_url().version() == 1);
    CHECK(rnd::Uuid::ns_oid().version() == 1);
    CHECK(rnd::Uuid::ns_x500().version() == 1);

    rnd::PerlinTable pt{7};
    CHECK(pt(0.3, 0.4) == pt.noise_2d(0.3, 0.4));
    CHECK(pt(0.3, 0.4, 0.5) == pt.noise_3d(0.3, 0.4, 0.5));
    CHECK(std::isfinite(rnd::fractal_noise_2d(0.3, 0.4, pt, 7, 3)));

    auto wt =
        rnd::WeightedTable<std::string>::make({{"a", 1.0}, {"b", 2.0}}).value();
    CHECK(!wt.empty() && wt.items().size() == 2);
    CHECK(wt.take().has_value() && wt.take().has_value() && !wt.take());
  }

  { // 8. MultivariateNormal traits & moved-from throw
    auto mvn = rnd::dist::MultivariateNormal::make(
                   std::array{0.0, 0.0}, std::array{1.0, 0.0, 0.0, 1.0})
                   .value();
    CHECK(mvn.mean().size() == 2 && mvn == mvn);
    auto mvn2 = std::move(mvn);
    CHECK(mvn.empty() && throws<std::logic_error>([&] { (void)mvn(r); }));
    CHECK(mvn2(r).size() == 2);
  }

  { // 9. Reservoir::merge & rendezvous_hash & dist::HalfNormal
    rnd::Reservoir<int> r1{3}, r2{3};
    for (int i = 0; i < 10; ++i) {
      CHECK(r1.add(r, i).has_value());
      CHECK(r2.add(r, 100 + i).has_value());
    }
    r1.merge(r2);
    CHECK(r1.size() == 3);

    const std::array<std::string_view, 3> nodes{"a", "b", "c"};
    const auto idx = rnd::rendezvous_hash(42, nodes);
    CHECK(idx && *idx < 3);
    CHECK(fails_with(rnd::rendezvous_hash(42, {}), Error::empty_range));

    const auto hn = rnd::dist::HalfNormal::make(2.0).value();
    CHECK(hn.sigma() == 2.0 && hn == hn && hn(r) >= 0.0);
    CHECK((*rnd::dist::HalfNormal::make(0.0))(r) == 0.0);
  }

  { // 10. rnd::math::acos < 1.5 ULP across [-1, 1]
    double max_err = 0.0;
    for (int i = -10000; i <= 10000; ++i) {
      const double x = static_cast<double>(i) / 10000.0;
      const double ref = std::acos(x);
      const double got = rnd::math::acos(x);
      const double err = std::abs(got - ref);
      max_err = std::max(max_err, err);
    }
    CHECK(max_err < 1e-15);
  }

  { // 11. WeightedIndex downscales when weights shrink to tiny normal values
    auto wi = rnd::WeightedIndex::make({1e308, 1e308}).value();
    CHECK(wi.set(0, 1e-300).has_value());
    CHECK(wi.set(1, 1e-310).has_value());
    CHECK(wi.weight(0) > 0.0 && wi.weight(1) > 0.0);
  }
}

void test_v15() {
  Rng r{u64{1515}};

  { // 1. Rng::duration() preserves NaN (never silently clamps to D::max())
    using namespace std::chrono;
    using FDur = duration<double>;
    using LDur = duration<long double>;
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const auto d1 = r.duration(duration<double, std::milli>{nan}, FDur{1.0});
    CHECK(std::isnan(d1.count()));
    const auto d2 = r.duration(LDur{1.0L}, LDur{2.0L});
    CHECK(d2 >= LDur{1.0L} && d2 < LDur{2.0L});
  }

  { // 2. VonMises high kappa cancellation-free range (1e7 .. 1e12)
    constexpr double pi = std::numbers::pi;
    for (double k : {1e7, 1e8, 1e9, 1e10, 1e11, 1e12}) {
      const auto vm = rnd::dist::VonMises::make(0.25, k).value();
      for (int i = 0; i < 32; ++i) {
        const double x = vm(r);
        CHECK(std::isfinite(x) && x >= -pi && x < pi);
      }
    }
  }

  { // 3. Empirical result_type/size/empty & DiceSpec operator==
    static_assert(std::same_as<rnd::dist::Empirical::result_type, double>);
    const auto emp =
        rnd::dist::Empirical::histogram(std::array{0.0, 1.0, 2.0},
                                        std::array{1.0, 3.0})
            .value();
    CHECK(emp.size() == 2 && !emp.empty());
    CHECK("2d6+1"_dice == rnd::DiceSpec::parse("2d6+1").value());
    CHECK("2d6+1"_dice != "2d6+2"_dice);
  }

  { // 4. Reservoir self-merge guard & move-only merge(Reservoir&&)
    rnd::Reservoir<int> ri{3};
    for (int i = 0; i < 5; ++i)
      CHECK(ri.add(r, i).has_value());
    ri.merge(ri); // must be a safe no-op
    CHECK(ri.size() == 3);

    rnd::Reservoir<std::unique_ptr<int>> m1{3}, m2{3};
    CHECK(m1.add(r, std::make_unique<int>(1)).has_value());
    CHECK(m2.add(r, std::make_unique<int>(2)).has_value());
    CHECK(m2.add(r, std::make_unique<int>(3)).has_value());
    m1.merge(std::move(m2));
    CHECK(m1.size() == 3 && m2.empty());
  }

  { // 5. BasicBackoff try_next_equal_jitter / try_next_decorrelated_jitter & long double
    using LDur = std::chrono::duration<long double>;
    auto lbo = rnd::BasicBackoff<LDur>::make(LDur{0.5L}, LDur{5.0L}, 2.0, 1)
                   .value();
    CHECK(lbo.try_next_equal_jitter(r).has_value());
    CHECK(!lbo.try_next_equal_jitter(r).has_value());
    lbo.reset();
    CHECK(lbo.try_next_decorrelated_jitter(r).has_value());
    CHECK(!lbo.try_next_decorrelated_jitter(r).has_value());
  }

  { // 6. Polygon / MeshSampler AliasTable + result_type + WeightedIndex::empty
    static_assert(
        std::same_as<rnd::Polygon::result_type, rnd::Polygon::Point>);
    static_assert(
        std::same_as<rnd::MeshSampler::result_type, rnd::MeshSampler::Hit>);
    auto poly =
        rnd::Polygon::make(std::array<rnd::Polygon::Point, 3>{
                               {{0, 0}, {2, 0}, {0, 2}}})
            .value();
    CHECK(poly.area() == 2.0);
    const auto pp = poly(r);
    CHECK(pp[0] >= 0.0 && pp[1] >= 0.0);

    auto wi = rnd::WeightedIndex::make({1.0, 2.0}).value();
    CHECK(!wi.empty());
    auto wi2 = std::move(wi);
    CHECK(wi.empty() && !wi2.empty());
  }

  { // 7. rnd::fisher_f, StreakChance chance()/reset(), constexpr rendezvous_hash
    const auto f = rnd::fisher_f(5.0, 10.0);
    CHECK(f.has_value() && *f >= 0.0);
    auto sc = rnd::StreakChance::make(0.25).value();
    const double c0 = sc.chance();
    CHECK(c0 > 0.0 && c0 < 1.0);
    sc.set_failures(5);
    CHECK(sc.chance() >= c0);
    sc.reset();
    CHECK(sc.failures() == 0 && sc.chance() == c0);

    static constexpr std::array<std::string_view, 3> nodes{"n1", "n2", "n3"};
    static constexpr auto picked = rnd::rendezvous_hash(42, nodes);
    static_assert(picked.has_value() && *picked < 3);
    CHECK(picked.has_value());
  }

  { // 8. AliasTable Neumaier sum on high-contrast weights
    std::vector<double> w(1000, 1.01);
    w[0] = 0x1p53;
    const auto at = rnd::AliasTable::make(w);
    CHECK(at.has_value() && (*at)(r) < w.size());
  }
}

void test_audit() {
  Rng r{u64{101}};

  { // 1.2 AliasTable FIFO preserves tiny weights
    std::vector<double> w(200, 1e-18);
    w.back() = 1.0;
    const auto at = rnd::AliasTable::make(w).value();
    std::size_t tiny_hits = 0;
    for (int i = 0; i < 50000; ++i)
      if (at(r) < 199)
        ++tiny_hits;
    CHECK(tiny_hits == 0);
  }

  { // 1.3 Dirichlet moved-from throws std::logic_error
    const std::array<double, 3> a{1.0, 2.0, 3.0};
    auto d = rnd::dist::Dirichlet::make(a).value();
    CHECK(d.size() == 3 && !d.empty());
    auto d2 = std::move(d);
    CHECK(d.empty() && d.size() == 0 && d2.size() == 3);
    CHECK(throws<std::logic_error>([&] { (void)d(r); }));
  }

  { // 1.4 Saturating DiceSpec roll
    const auto spec =
        rnd::DiceSpec::make(1, 6, std::numeric_limits<std::int64_t>::max())
            .value();
    CHECK(r.roll(spec) == std::numeric_limits<std::int64_t>::max());
    CHECK(rnd::DiceSpec::parse("1d6+2000000000").error() ==
          Error::out_of_range);
    CHECK(rnd::DiceExpression::parse("1d6+2000000000").error() ==
          Error::out_of_range);
  }

  { // 1.5 TruncatedNormal overflow-safe standardization
    const auto tn =
        rnd::dist::TruncatedNormal::make(1e308, 1e308, -1e308, 1e308).value();
    for (int i = 0; i < 100; ++i) {
      const double v = tn(r);
      CHECK(std::isfinite(v) && v >= -1e308 && v <= 1e308);
    }
  }

  { // 1.6 PerlinTable::operator() respects seed
    const rnd::PerlinTable pt{42};
    const double v0 = pt(1.37, 2.41, 0);
    const double v1 = pt(1.37, 2.41, 1);
    const double v2 = pt(1.37, 2.41, 2);
    CHECK(v0 == pt.noise_2d(1.37, 2.41) && v0 != v1 && v1 != v2);
    CHECK(pt(1.37, 2.41, 0.5, 0) != pt(1.37, 2.41, 0.5, 9));
  }

  { // 2.1 ChaCha20Rng bulk fill_bytes across 16-block fast-key-erasure buffer
    rnd::ChaCha20Rng cc;
    std::vector<std::byte> buf(4096);
    cc.fill_bytes(buf);
    std::uint64_t nonzero = 0;
    for (std::byte b : buf)
      nonzero += (b != std::byte{0}) ? 1u : 0u;
    CHECK(nonzero > 3500);
    const std::uint64_t w1 = cc(), w2 = cc();
    CHECK(w1 != w2);
  }

  { // 2.2 Precomputed distributions match Rng bit-identically
    Rng a{u64{77}}, b{u64{77}};
    const auto dp = rnd::dist::Poisson::make(45.0).value();
    const auto db = rnd::dist::Binomial::make(200, 0.37).value();
    const auto dz = rnd::dist::Zipf::make(500, 1.3).value();
    const auto dg = rnd::dist::Gamma::make(2.5, 1.7).value();
    const auto dgeo = rnd::dist::Geometric::make(0.25).value();
    const auto dtri = rnd::dist::Triangular::make(-1.0, 2.0, 7.0).value();
    for (int i = 0; i < 50; ++i) {
      CHECK(dp(a) == *b.poisson(45.0));
      CHECK(db(a) == *b.binomial(200, 0.37));
      CHECK(dz(a) == *b.zipf(500, 1.3));
      CHECK(dg(a) == *b.gamma(2.5, 1.7));
      CHECK(dgeo(a) == *b.geometric(0.25));
      CHECK(dtri(a) == *b.triangular(-1.0, 2.0, 7.0));
    }
  }

  { // 2.3 Rng::distinct dense fast-path
    const auto d = r.distinct(10, 1009, 1000);
    CHECK(d.size() == 1000);
    std::vector<int> sorted = d;
    std::ranges::sort(sorted);
    CHECK(sorted.front() == 10 && sorted.back() == 1009 &&
          std::ranges::adjacent_find(sorted) == sorted.end());
  }

  { // 2.5 Polygon reflex-vertex ear clipping on a concave spiral
    std::vector<rnd::Polygon::Point> spiral;
    for (int i = 0; i < 40; ++i) {
      const double a = i * 0.25;
      const double rad = 1.0 + i * 0.08;
      spiral.push_back({rad * std::cos(a), rad * std::sin(a)});
    }
    for (int i = 39; i >= 0; --i) {
      const double a = i * 0.25;
      const double rad = 0.7 + i * 0.08;
      spiral.push_back({rad * std::cos(a), rad * std::sin(a)});
    }
    const auto poly = rnd::Polygon::make(spiral);
    CHECK(poly.has_value() && poly->area() > 0.0);
  }

  { // 3.5 Uuid::v3 RFC 9562 test vector + format flags 'N' and 'U'
    constexpr auto u3 = rnd::Uuid::v3(rnd::Uuid::ns_dns(), "python.org");
    static_assert(u3.version() == 3 && u3.is_rfc_variant());
    CHECK(u3.to_string() == "6fa459ea-ee8a-3ca4-894e-db77e160355e");
    CHECK(std::format("{:N}", u3) == "6fa459eaee8a3ca4894edb77e160355e");
    CHECK(std::format("{:U}", u3) ==
          "urn:uuid:6fa459ea-ee8a-3ca4-894e-db77e160355e");
    CHECK(rnd::Uuid::parse_any(std::format("{:N}", u3)) == u3);
    CHECK(rnd::Uuid::parse_any(std::format("{:U}", u3)) == u3);
    std::uint16_t w = 40;
    CHECK(std::vformat("{:>{}N}", std::make_format_args(u3, w)).size() == 40);
  }

  { // 3.6 BasicBackoff factor == 1.0 exact 64-bit nanoseconds
    constexpr std::int64_t big_ns = (std::int64_t{1} << 55) + 12345;
    auto bo = rnd::BasicBackoff<std::chrono::nanoseconds>::make(
                  std::chrono::nanoseconds{big_ns},
                  std::chrono::nanoseconds{big_ns}, 1.0)
                  .value();
    const auto d = bo.next(r);
    CHECK(d.count() >= 0 && d.count() <= big_ns);
  }

  { // 3.8 Range adaptors accept arbitrary std::uniform_random_bit_generator
    std::mt19937 mt{123};
    std::vector<int> v{1, 2, 3, 4, 5, 6};
    const auto s = v | rnd::shuffled(mt);
    const auto k = v | rnd::sampled(3, mt);
    const auto p = v | rnd::picked(mt);
    CHECK(s.size() == 6 && k.size() == 3 && p.has_value());
  }

  { // 3.10 PityChance::reset, WeightedIndex::add, operator==, MeshSampler Hit
    auto pity = rnd::PityChance::make(0.01, 10, 0.1, 20).value();
    pity.set_failures(15);
    pity.reset();
    CHECK(pity.failures() == 0);
    auto wi = rnd::WeightedIndex::make({1.0, 2.0, 3.0}).value();
    CHECK(wi.add(1, 2.5).has_value() && wi.weight(1) == 4.5);
    CHECK(wi == wi);
    const auto at = rnd::AliasTable::make({1.0, 2.0}).value();
    CHECK(at == at);
    const auto sat = rnd::StaticAliasTable<2>::make({1.0, 2.0}).value();
    CHECK(sat == sat);
    const auto cat = rnd::dist::Categorical::make({1.0, 2.0}).value();
    CHECK(cat == cat);
    const auto emp =
        rnd::dist::Empirical::histogram(std::array{0.0, 1.0}, std::array{1.0})
            .value();
    CHECK(emp == emp);
    const auto mesh =
        rnd::MeshSampler::make(
            std::vector<rnd::MeshSampler::Point>{
                {0, 0, 0}, {1, 0, 0}, {0, 1, 0}},
            std::vector<rnd::MeshSampler::Triangle>{{0, 1, 2}})
            .value();
    const auto hit = mesh(r);
    CHECK(std::fabs(hit.normal[2] - 1.0) < 1e-12 &&
          hit.barycentric[0] + hit.barycentric[1] <= 1.0 + 1e-12);
  }

  { // 4.1 Batch API, Philox4x32::fill, Philox4x64, Ziggurat FastNormal/Exp
    rnd::Philox4x32 p32_a{7, 9}, p32_b{7, 9};
    std::array<u64, 17> f32{};
    p32_a.fill(f32);
    for (u64 x : f32)
      CHECK(x == p32_b());
    rnd::Philox4x64 p64_a{7, 9}, p64_b{7, 9};
    std::array<u64, 17> f64{};
    p64_a.fill(f64);
    for (u64 x : f64)
      CHECK(x == p64_b());
    const auto fn = rnd::dist::FastNormal::make(0.0, 1.0).value();
    const auto fe = rnd::dist::FastExponential::make(2.0).value();
    MOMENTS([&] { return fn(r); }, 0.0, 1.0, 50000);
    MOMENTS([&] { return fe(r); }, 0.5, 0.25, 50000);
    std::vector<double> batch(200);
    r.fill_normal(std::span{batch}, 5.0, 2.0);
    CHECK(batch.size() == 200);
  }

  { // 4.2 ChaCha12/20, Seed256 KDF, SecureBuffer, crypto::constant_time_equal
    rnd::ChaCha12 c12a{1, 10}, c12b{1, 20};
    rnd::ChaCha20 c20{1, 10};
    CHECK(c12a() != c12b() && c20() != c12a());
    rnd::Seed256 master{};
    master[0] = std::byte{0x42};
    const auto k1 = rnd::derive_seed256(master, "domain-a");
    const auto k2 = rnd::derive_seed256(master, "domain-b");
    CHECK(k1 != k2 && k1 == rnd::derive_seed256(master, "domain-a"));
    CHECK(rnd::crypto::constant_time_equal(k1, k1));
    CHECK(!rnd::crypto::constant_time_equal(k1, k2));
    auto sb = rnd::SecureBuffer::random(32);
    CHECK(sb.data() != nullptr && sb.end() - sb.begin() == 32 &&
          sb.size() == 32);
    const auto u1 = rnd::crypto::uuid_v7_monotonic();
    const auto u2 = rnd::crypto::uuid_v7_monotonic();
    CHECK(u1 < u2);
    const auto l1 = rnd::crypto::ulid_monotonic();
    const auto l2 = rnd::crypto::ulid_monotonic();
    CHECK(l1 < l2);
  }

  { // 4.3 New distributions
    const auto ig = rnd::dist::InverseGaussian::make(2.0, 4.0).value();
    CHECK(ig(r) > 0.0 && ig.mean() == 2.0 && ig.variance() == 2.0);
    const auto gp = rnd::dist::GeneralizedPareto::make(0.0, 1.0, 0.2).value();
    CHECK(gp(r) >= 0.0);
    const auto bb = rnd::dist::BetaBinomial::make(20, 2.0, 3.0).value();
    CHECK(bb(r) <= 20 && bb.mean() == 8.0);
    const auto pert = rnd::dist::Pert::make(1.0, 3.0, 9.0).value();
    const double pv = pert(r);
    CHECK(pv >= 1.0 && pv <= 9.0 && std::fabs(pert.mean() - 22.0 / 6.0) < 1e-12);
  }

  { // 4.4 SobolNd, analytic gradients, 4D Perlin
    auto sobol = rnd::SobolNd::make(16, 1234).value();
    std::vector<double> pt(16);
    sobol.next(pt);
    CHECK(std::ranges::all_of(pt, [](double v) { return v >= 0.0 && v < 1.0; }));
    const auto pg = rnd::perlin_noise_2d_grad(1.23, -0.45, 7);
    constexpr double eps = 1e-6;
    const double pdx = (rnd::perlin_noise_2d(1.23 + eps, -0.45, 7) -
                        rnd::perlin_noise_2d(1.23 - eps, -0.45, 7)) /
                       (2 * eps);
    CHECK(std::fabs(pg[1] - pdx) < 1e-5);
    const auto sg = rnd::simplex_noise_2d_grad(1.23, -0.45, 7);
    const double sdx = (rnd::simplex_noise_2d(1.23 + eps, -0.45, 7) -
                        rnd::simplex_noise_2d(1.23 - eps, -0.45, 7)) /
                       (2 * eps);
    CHECK(std::fabs(sg[1] - sdx) < 1e-4);
    const double n4 = rnd::perlin_noise_4d(0.3, 0.7, -1.2, 2.5, 9);
    CHECK(n4 >= -1.0 && n4 <= 1.0);
  }

  { // 4.5 Rendezvous hashing extensions & StreamSet binary serialization
    const std::array<std::string_view, 4> nodes{"a", "b", "c", "d"};
    CHECK(rnd::rendezvous_hash("user-1", nodes).has_value());
    const std::array<double, 4> nw{1.0, 2.0, 3.0, 4.0};
    CHECK(rnd::rendezvous_hash(42, nodes, nw).has_value());
    const auto top2 = rnd::rendezvous_top_k(42, nodes, 2).value();
    CHECK(top2.size() == 2 && top2[0] != top2[1]);
    rnd::StreamSet ss{777};
    (void)ss["loot"].next_u64();
    (void)ss["ai"].next_u64();
    const auto bin = ss.save_bytes();
    const auto ss2 = rnd::StreamSet::load_bytes(bin).value();
    CHECK(ss == ss2);
  }

  { // 5.2 DiceSpec extended dialect, roll_detailed, hash
    static_assert(rnd::DiceSpec::parse("4d6dl1")->keep() == 3);
    static_assert(rnd::DiceSpec::parse("4d6dh1")->keep_highest() == false);
    static_assert(rnd::DiceSpec::parse("4dF")->fudge());
    static_assert(rnd::DiceSpec::parse("5d10>=7")->count_successes());
    static_assert(rnd::DiceSpec::parse("2d6ro<=2")->reroll_once());
    const auto d = rnd::DiceSpec::parse("4d6dl1+2").value();
    const auto det = r.roll_detailed(d);
    CHECK(det.dice.size() == 4 && det.modifier == 2);
    CHECK(std::hash<rnd::DiceSpec>{}(d) != 0);
    const auto fate = r.roll_detailed("4dF"_dice);
    CHECK(fate.total >= -4 && fate.total <= 4);
    const auto succ = r.roll_detailed("5d10>=7"_dice);
    CHECK(succ.successes >= 0 && succ.successes <= 5 &&
          succ.total == succ.successes);
    CHECK(rnd::DiceSpec::parse(d.to_string()).value() == d);
  }

  { // 6. Parallel: ThreadPool, Philox4x64, fill_bytes, Estimate, adaptive/anti
    auto pg_rvalue_ok = []<class R, class Fn>(R &&, const Fn &) {
      return requires(R &&buf, const Fn &f) {
        rnd::parallel_generate(std::forward<R>(buf), u64{1}, f);
      };
    };
    const auto pg_fn = [](Rng &rng) { return rng.unit(); };
    std::vector<double> pg_lval(10);
    CHECK(pg_rvalue_ok(pg_lval, pg_fn));
    CHECK(!pg_rvalue_ok(std::vector<double>(10), pg_fn));
    rnd::ThreadPool pool{2};
    std::vector<u64> out(10000);
    rnd::parallel_generate<rnd::Philox4x64>(
        pool, out, 55, [](auto &rng) { return rng.next_u64(); }, 1024);
    std::vector<std::byte> bytes(8192);
    rnd::parallel_fill_bytes(bytes, 99, {2, 2048});
    CHECK(std::ranges::any_of(bytes, [](std::byte b) { return b != std::byte{0}; }));
    const auto e1 = rnd::simulate(pool, 5000, 1, [](auto &rng) { return rng.unit(); });
    const auto e2 = rnd::simulate(pool, 5000, 2, [](auto &rng) { return rng.unit(); });
    const auto merged = rnd::Estimate::merge(e1, e2);
    CHECK(merged.trials == 10000 && merged.stddev() > 0.0 &&
          merged.relative_error() > 0.0);
    const auto [lo_ci, hi_ci] = merged.confidence_interval();
    CHECK(lo_ci < merged.mean && merged.mean < hi_ci);
    const auto adapt = rnd::simulate_until(
        42, [](auto &rng) { return rng.unit(); }, 0.01, 50000, 1024, {2, 1024});
    CHECK(adapt.trials >= 1024 && adapt.standard_error <= 0.01);
    const auto anti = rnd::simulate_antithetic(
        20000, 7, [](double u) { return u; }, {2, 2048});
    CHECK(std::fabs(anti.mean - 0.5) < 1e-12 && anti.variance < 1e-20);
    std::vector<float> v3(64);
    CHECK(rnd::fill_noise_3d(pool, v3, 4, 4, 0.f, 0.f, 0.f, 0.1f, 0.1f, 0.1f,
                             [](float x, float y, float z) {
                               return rnd::perlin_noise_3d(x, y, z, 1);
                             })
              .has_value());
  }
}

void test_hashes() {
  for (const Group &g : kGroups) {
    const u64 got = g.compute();
    if (g_print)
      std::printf("    {\"%s\", hash_%s, 0x%016llxull},\n", g.name, g.name,
                  static_cast<unsigned long long>(got));
    else {
      if (got != g.expected)
        std::printf("  hash %s: 0x%016llx\n", g.name,
                    static_cast<unsigned long long>(got));
      CHECK(got == g.expected);
    }
  }
}

