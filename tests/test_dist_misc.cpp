#include "test_common.hpp"

// ====================================================================== dist
// ==
void test_dist() {
  namespace d = rnd::dist;
  Rng r{u64{15}};
  const double inf = INFINITY, nan = NAN;
  MOMENTS([&] { return r(*d::Uniform::make(1, 3)); }, 2, 1.0 / 3);
  MOMENTS([&] { return r(*d::Normal::make(1, 2)); }, 1, 4);
  MOMENTS([&] { return r(*d::Exponential::make(4)); }, 0.25, 0.0625);
  MOMENTS([&] { return r(*d::Poisson::make(7)); }, 7, 7);
  MOMENTS([&] { return r(*d::Binomial::make(20, 0.4)); }, 8, 4.8);
  MOMENTS([&] { return r(*d::Gamma::make(2, 3)); }, 6, 18);
  MOMENTS([&] { return r(*d::Weibull::make(2, 1)); },
          std::sqrt(std::numbers::pi) / 2, 1 - std::numbers::pi / 4);
  MOMENTS([&] { return r(*d::LogNormal::make(0, 0.25)); }, std::exp(0.03125),
          (std::exp(0.0625) - 1) * std::exp(0.0625));
  MOMENTS([&] { return r(*d::Beta::make(1, 1)); }, 0.5, 1.0 / 12);
  MOMENTS([&] { return r(*d::Geometric::make(0.5)); }, 1, 2, 100000, 0.15);
  MOMENTS([&] { return (*d::Bernoulli::make(0.3))(r); }, 0.3, 0.21);
  MOMENTS([&] { return (*d::UniformInt<int>::make(-2, 4))(r); }, 1.0, 4.0);
  MOMENTS([&] { return r(*d::NegativeBinomial::make(2.5, 0.4)); }, 3.75, 9.375,
          100000, 0.15);
  MOMENTS([&] { return r(*d::ChiSquared::make(4.0)); }, 4.0, 8.0);
  MOMENTS([&] { return r(*d::StudentT::make(10.0)); }, 0.0, 1.25, 100000, 0.15);
  MOMENTS([&] { return (*d::Laplace::make(3.0, 2.0))(r); }, 3.0, 8.0);
  MOMENTS([&] { return (*d::Pareto::make(2.0, 4.0))(r); }, 8.0 / 3.0,
          16.0 / 18.0, 100000, 0.15);
  MOMENTS([&] { return (*d::Rayleigh::make(2.0))(r); },
          2.0 * std::sqrt(std::numbers::pi / 2.0),
          4.0 * (2.0 - std::numbers::pi / 2.0));
  MOMENTS([&] { return r(*d::Triangular::make(0.0, 1.0, 4.0)); }, 5.0 / 3.0,
          13.0 / 18.0);
  { // TruncatedNormal: central, half-normal, narrow, far tails, edge cases
    const double phi0 = 1.0 / std::sqrt(2.0 * std::numbers::pi);
    const double hn_mean = 2.0 * phi0;
    const double hn_var = 1.0 - hn_mean * hn_mean;
    MOMENTS([&] { return r(*d::TruncatedNormal::make(0.0, 1.0, 0.0, inf)); },
            hn_mean, hn_var);
    MOMENTS([&] { return r(*d::TruncatedNormal::make(0.0, 1.0, -inf, 0.0)); },
            -hn_mean, hn_var);
    MOMENTS([&] { return r(*d::TruncatedNormal::make(2.0, 3.0, -inf, inf)); },
            2.0, 9.0);
    // Narrow central interval [0, 0.1]
    {
      const auto tn = d::TruncatedNormal::make(0.0, 1.0, 0.0, 0.1).value();
      for (int i = 0; i < 5000; ++i) {
        const double v = r(tn);
        CHECK(v >= 0.0 && v <= 0.1);
      }
    }
    // Far positive tail [5, +inf) and tight positive interval [5, 5.01]
    {
      const auto far_pos = d::TruncatedNormal::make(0.0, 1.0, 5.0, inf).value();
      const auto far_neg =
          d::TruncatedNormal::make(0.0, 1.0, -inf, -5.0).value();
      const auto tight = d::TruncatedNormal::make(0.0, 1.0, 5.0, 5.01).value();
      for (int i = 0; i < 2000; ++i) {
        const double a = r(far_pos), b = r(far_neg), c = r(tight);
        CHECK(a >= 5.0 && std::isfinite(a));
        CHECK(b <= -5.0 && std::isfinite(b));
        CHECK(c >= 5.0 && c <= 5.01);
      }
    }
    // Point mass and extreme overflow bounds
    CHECK(r(*d::TruncatedNormal::make(0.0, 1.0, 3.0, 3.0)) == 3.0);
    CHECK(r(*d::TruncatedNormal::make(0.0, 1e-308, 1e308, 1.5e308)) == 1e308);
    CHECK(!d::Triangular::make(2.0, 1.0, 3.0) &&
          !d::Triangular::make(-1.7e308, 0.0, 1.7e308));
    CHECK(!d::TruncatedNormal::make(nan, 1.0, 0.0, 1.0) &&
          !d::TruncatedNormal::make(0.0, -1.0, 0.0, 1.0) &&
          !d::TruncatedNormal::make(0.0, 1.0, 2.0, 1.0) &&
          !d::TruncatedNormal::make(0.0, 1.0, inf, inf) &&
          !d::TruncatedNormal::make(0.0, 1.0, nan, 1.0));
    CHECK(r(*d::TruncatedNormal::make(0.5, 0.0, 0.0, 1.0)) == 0.5 &&
          r(*d::TruncatedNormal::make(5.0, 0.0, 0.0, 1.0)) == 1.0 &&
          r(*d::TruncatedNormal::make(-5.0, 0.0, 0.0, 1.0)) == 0.0);
  }
  {
    const auto z = d::Zipf::make(20, 1.5).value();
    std::vector<u64> zc(20);
    std::vector<double> zp(20);
    double zsum = 0;
    for (std::size_t i = 0; i < 20; ++i) {
      zp[i] = std::pow(static_cast<double>(i + 1), -1.5);
      zsum += zp[i];
    }
    for (double &p : zp)
      p /= zsum;
    for (int i = 0; i < 60000; ++i)
      ++zc[static_cast<std::size_t>(r(z) - 1)];
    CHI(zc, zp);
    CHECK(!d::Bernoulli::make(-0.1) && !d::Bernoulli::make(1.1) &&
          !d::Bernoulli::make(nan));
    CHECK((*d::Bernoulli::make(0.0))(r) == false &&
          (*d::Bernoulli::make(1.0))(r) == true);
    CHECK(!d::UniformInt<int>::make(5, 4));
    {
      using L = std::numeric_limits<i64>;
      const auto full = d::UniformInt<i64>::make(L::min(), L::max()).value();
      Zero z0{Const<0>{}};
      Max mx{Const<ones>{}};
      CHECK(full(z0) == L::min() && full(mx) == L::max());
      std::mt19937_64 g{7};
      const i64 v = (*d::UniformInt<i64>::make(-10, 10))(g);
      CHECK(v >= -10 && v <= 10);
    }
    CHECK(!d::NegativeBinomial::make(0.0, 0.5) &&
          !d::NegativeBinomial::make(1.0, 0.0) &&
          !d::NegativeBinomial::make(1.0, 1e-320) &&
          !d::NegativeBinomial::make(1.0, 1.1));
    CHECK(!d::ChiSquared::make(0.0) && !d::ChiSquared::make(-1.0) &&
          !d::ChiSquared::make(nan));
    CHECK(!d::StudentT::make(0.0) && !d::StudentT::make(1e-300) &&
          !d::StudentT::make(inf));
    CHECK(!d::Zipf::make(0) && !d::Zipf::make((u64{1} << 52) + 1) &&
          !d::Zipf::make(5, 0.0) && !d::Zipf::make(5, 101.0));
    CHECK(!d::Laplace::make(nan, 1.0) && !d::Laplace::make(0.0, 0.0) &&
          !d::Laplace::make(0.0, -1.0));
    CHECK(!d::Pareto::make(0.0, 1.0) && !d::Pareto::make(1.0, 0.0) &&
          !d::Pareto::make(inf, 1.0));
    CHECK(!d::Rayleigh::make(0.0) && !d::Rayleigh::make(-1.0) &&
          !d::Rayleigh::make(nan));
    std::mt19937_64 g{11};
    CHECK(std::isfinite((*d::Laplace::make())(g)));
    CHECK((*d::Pareto::make(3.0, 2.0))(g) >= 3.0);
    CHECK((*d::Rayleigh::make(1.0))(g) >= 0.0);
    Zero z0{Const<0>{}};
    CHECK((*d::Rayleigh::make(2.0))(z0) == 0.0 &&
          !std::signbit((*d::Rayleigh::make(2.0))(z0)));
    CHECK((*d::Pareto::make(2.5, 3.0))(z0) == 2.5);
  }
  { // Cauchy by quartiles
    const auto c = *d::Cauchy::make(5, 2);
    std::vector<u64> q(4);
    for (int i = 0; i < 40000; ++i) {
      const double x = c(r);
      ++q[x < 3 ? 0u : x < 5 ? 1u : x < 7 ? 2u : 3u];
    }
    CHI(q, flat(4));
    Max top{Const<ones>{}};
    Zero bottom{Const<0>{}};
    CHECK(std::isfinite(c(top)) && std::isfinite(c(bottom)));
    CHECK(std::isfinite(d::Weibull::make(0.5)->operator()(bottom)));
  }
  for (double bad : {inf, -inf, nan}) {
    CHECK(!d::Uniform::make(bad, 1) && !d::Uniform::make(0, bad) &&
          !d::Normal::make(bad) && !d::Normal::make(0, bad));
    CHECK(!d::Exponential::make(bad) && !d::Poisson::make(bad) &&
          !d::Binomial::make(1, bad) && !d::Gamma::make(bad));
    CHECK(!d::Gamma::make(1, bad) && !d::Weibull::make(bad) &&
          !d::Weibull::make(1, bad) && !d::Cauchy::make(bad));
    CHECK(!d::Cauchy::make(0, bad) && !d::LogNormal::make(bad) &&
          !d::LogNormal::make(0, bad));
    CHECK(!d::Beta::make(bad, 1) && !d::Beta::make(1, bad) &&
          !d::Geometric::make(bad));
  }
  CHECK(!d::Uniform::make(2, 1) && !d::Normal::make(0, -1) &&
        !d::Exponential::make(0) && !d::Poisson::make(2e9));
  CHECK(!d::Binomial::make(2'000'000'000, 0.5) && !d::Gamma::make(0) &&
        !d::Weibull::make(0) && !d::Cauchy::make(0, 0));
  CHECK(!d::LogNormal::make(0, -1) && !d::Beta::make(0, 1) &&
        !d::Geometric::make(0));
  CHECK(fails_with(d::Uniform::make(2, 1), Error::out_of_range));
  { // defaults
    Rng a{u64{1}}, b = a;
    CHECK((*d::Normal::make())(a) == b.normal() &&
          (*d::Exponential::make())(a) == b.exponential());
  }
  { // multivariate normal
    using M = d::MultivariateNormal;
    const std::array mean{1.0, -2.0};
    const std::array cov{4.0, 1.2, 1.2, 1.0};
    const auto m = M::make(mean, cov).value();
    CHECK(m.size() == 2);
    Moments x, y;
    double cross = 0;
    for (int i = 0; i < 100000; ++i) {
      const auto v = m(r);
      x.add(v[0]);
      y.add(v[1]);
      cross += (v[0] - 1) * (v[1] + 2);
    }
    CHECK(std::fabs(x.mean - 1) < 0.04 && std::fabs(y.mean + 2) < 0.02 &&
          std::fabs(x.variance() - 4) < 0.15);
    CHECK(std::fabs(y.variance() - 1) < 0.04 &&
          std::fabs(cross / 100000 - 1.2) < 0.05);
    std::array<double, 3> wrong{};
    Rng a{u64{1}};
    const auto before = a;
    CHECK(fails_with(m.sample_into(a, wrong), Error::size_mismatch) &&
          a == before);
    std::array<double, 2> out{};
    Rng b = a;
    CHECK(m.sample_into(a, out).has_value() && std::ranges::equal(out, m(b)));
    const std::array same{1.0, 1.0, 1.0, 1.0}; // rank 1
    const auto v = M::make(mean, same).value()(r);
    CHECK(std::fabs((v[0] - 1) - (v[1] + 2)) < 1e-6);
    CHECK(fails_with(M::make({}, {}), Error::empty_range) &&
          fails_with(M::make(mean, mean), Error::size_mismatch));
    CHECK(fails_with(M::make(mean, std::array{1.0, 0.5, 0.4, 1.0}),
                     Error::out_of_range));
    CHECK(fails_with(M::make(mean, std::array{1.0, 2.0, 2.0, 1.0}),
                     Error::out_of_range));
    CHECK(fails_with(M::make(mean, std::array{-1.0, 0.0, 0.0, 1.0}),
                     Error::out_of_range));
    CHECK(fails_with(M::make(mean, std::array{0.0, 1.0, 1.0, 1.0}),
                     Error::out_of_range));
    CHECK(fails_with(M::make(std::array{nan, 0.0}, cov), Error::out_of_range));
  }
  { // empirical
    using E = d::Empirical;
    const std::array edges{0.0, 1.0, 3.0, 4.0};
    const std::array weights{1.0, 0.0, 3.0};
    const auto h = E::histogram(edges, weights).value();
    CHECK(h.quantile(0) == 0 && h.quantile(0.125) == 0.5 &&
          h.quantile(0.625) == 3.5 && h.quantile(1) <= 4);
    CHECK(h.quantile(-5) == 0 && h.quantile(5) > 3.999 &&
          std::isnan(h.quantile(nan)) && h.quantile(0.25) == 3);
    std::vector<u64> c(2);
    for (int i = 0; i < 40000; ++i) {
      const double x = h(r);
      CHECK((x >= 0 && x <= 1) || (x >= 3 && x <= 4));
      ++c[x >= 3];
    }
    CHI(c, {0.25, 0.75});
    const auto tri =
        E::curve(std::array{0.0, 1.0}, std::array{0.0, 1.0}).value();
    CHECK(std::fabs(tri.quantile(0.25) - 0.5) < 1e-12 &&
          std::fabs(tri.quantile(0.81) - 0.9) < 1e-12);
    MOMENTS([&] { return tri(r); }, 2.0 / 3, 1.0 / 18);
    CHECK(fails_with(E::histogram(edges, {}), Error::empty_range) &&
          fails_with(E::histogram(edges, edges), Error::size_mismatch));
    CHECK(fails_with(E::histogram(std::array{1.0, 0.0}, std::array{1.0}),
                     Error::out_of_range));
    CHECK(fails_with(E::histogram(std::array{0.0, 1.0}, std::array{-1.0}),
                     Error::invalid_weight));
    CHECK(fails_with(E::histogram(std::array{0.0, 1.0}, std::array{0.0}),
                     Error::zero_total_weight));
    CHECK(fails_with(E::curve(std::array{0.0}, std::array{1.0}),
                     Error::empty_range));
    CHECK(fails_with(E::curve(edges, weights), Error::size_mismatch));
    CHECK(fails_with(E::curve(std::array{0.0, 0.0}, std::array{1.0, 1.0}),
                     Error::out_of_range));
    CHECK(fails_with(E::curve(std::array{0.0, 1.0}, std::array{nan, 1.0}),
                     Error::invalid_weight));
    CHECK(fails_with(E::curve(std::array{0.0, 1.0}, std::array{0.0, 0.0}),
                     Error::zero_total_weight));
  }
}

// ====================================================================== misc
// ==
static_assert(rnd::halton(1, 2) == 0.5 && rnd::halton(3, 2) == 0.75 &&
              rnd::halton(5, 10) == 0.5);
static_assert(rnd::sobol_point(0)[0] == 0 && rnd::sobol_point(1)[1] == 0.5 &&
              rnd::r2_point(0)[0] == 0.5);
static_assert(rnd::permuted_index(0, 1, 9).value() == 0);
static_assert(rnd::jump_hash(123, 1).value() == 0 && !rnd::jump_hash(1, 0));
static_assert(rnd::hash_at(1, 2, 3) ==
              rnd::stream_seed(rnd::stream_seed(1, 2), 3));
static_assert([] {
  auto r = rnd::rng_at(1, 2);
  return r.integer(1, 6);
}() >= 1);

void test_misc() {
  Rng r{u64{16}};
  { // hash_at, rng_at
    CHECK(rnd::hash_at(5, -1) == rnd::stream_seed(5, ones) &&
          rnd::hash_at(5, 1, 2) != rnd::hash_at(5, 2, 1));
    CHECK(rnd::rng_at(5, 1, 2) ==
          rnd::Rng<rnd::SplitMix64>{rnd::hash_at(5, 1, 2)});
  }
  { // low discrepancy
    CHECK(std::isnan(rnd::halton(1, 1)) && rnd::halton(0, 2) == 0 &&
          rnd::halton(ones, 2) < 1);
    CHECK(std::fabs(rnd::halton(5, 3) - 7.0 / 9) < 1e-15);
    for (u64 scramble :
         {0u, 77u}) { // every (2^a x 2^(8-a)) box of 256 points holds one point
      for (int a = 0; a <= 8; ++a) {
        std::set<std::pair<int, int>> boxes;
        for (u64 i = 0; i < 256; ++i) {
          const auto p = rnd::sobol_point(i, scramble);
          boxes.insert({static_cast<int>(p[0] * (1 << a)),
                        static_cast<int>(p[1] * (1 << (8 - a)))});
        }
        CHECK(boxes.size() == 256);
      }
    }
    for (u64 i : {u64{1}, u64{1000}, ones}) {
      const auto p = rnd::r2_point(i);
      CHECK(p[0] >= 0 && p[0] < 1 && p[1] >= 0 && p[1] < 1);
    }
  }
  { // permuted_index
    for (u64 size : {1u, 2u, 3u, 7u, 64u, 1000u}) {
      std::set<u64> seen;
      for (u64 i = 0; i < size; ++i)
        seen.insert(*rnd::permuted_index(i, size, 4));
      CHECK(seen.size() == size && *seen.rbegin() == size - 1);
    }
    CHECK(*rnd::permuted_index(5, ones, 1) < ones);
    CHECK(fails_with(rnd::permuted_index(5, 5, 1), Error::out_of_range) &&
          !rnd::permuted_index(0, 0, 1));
  }
  { // Reservoir
    std::vector<u64> c(4);
    for (int round = 0; round < 30000; ++round) {
      rnd::Reservoir<int> res{1};
      for (int i = 0; i < 4; ++i)
        CHECK(res.add(r, i, i + 1.0).has_value());
      ++c[static_cast<std::size_t>(res.items()[0])];
    }
    CHI(c, {0.1, 0.2, 0.3, 0.4});
    rnd::Reservoir<std::string> res{3};
    CHECK(res.add(r, "zero", 0.0).has_value() && res.size() == 0);
    CHECK(fails_with(res.add(r, "x", -1.0), Error::invalid_weight) &&
          fails_with(res.add(r, "x", NAN * 1.0), Error::invalid_weight));
    for (auto s : {"a", "b", "c", "d", "e"})
      CHECK(res.add(r, s).has_value());
    CHECK(
        res.size() == 3 &&
        std::set<std::string>(res.items().begin(), res.items().end()).size() ==
            3);
    rnd::Reservoir<int> none{0};
    CHECK(none.add(r, 1).has_value() && none.items().empty() &&
          none.capacity() == 0 && none.empty());
    CHECK(res.capacity() == 3 && !res.empty());
    const auto taken = res.take_items();
    CHECK(taken.size() == 3 && res.empty() && res.size() == 0);
    CHECK(res.add(r, "after").has_value() && res.size() == 1);
    res.clear();
    CHECK(res.empty() && res.size() == 0 && res.capacity() == 3);
  }
  { // PityChance
    auto p = rnd::PityChance::make(0.1, 3, 0.2, 7).value();
    const std::array expected{0.1, 0.1, 0.1, 0.3, 0.5, 0.7, 1.0};
    for (u32 n = 0; n < 7; ++n) {
      p.set_failures(n);
      CHECK(std::fabs(p.chance() - expected[n]) < 1e-12 && p.failures() == n);
    }
    p.set_failures(100);
    CHECK(p.failures() == 7 && p.chance() == 1 && p.roll(r) &&
          p.failures() == 0);
    Max top{Const<ones>{}};
    for (u32 n = 1; n < 7; ++n)
      CHECK(!p.roll(top) && p.failures() == n);
    CHECK(p.roll(top));
    (void)p.roll();
    for (auto bad : {rnd::PityChance::make(-0.1, 0, 0, 1),
                     rnd::PityChance::make(0.1, 0, 2, 1),
                     rnd::PityChance::make(0.1, 0, 0, 0),
                     rnd::PityChance::make(0.1, 2, 0, 1),
                     rnd::PityChance::make(NAN, 0, 0, 1)})
      CHECK(fails_with(bad, Error::out_of_range));
  }
  { // StreakChance: long-run rate equals p
    for (double p : {0.05, 0.25, 0.7, 1.0}) {
      auto s = rnd::StreakChance::make(p).value();
      int hits = 0;
      for (int i = 0; i < 100000; ++i)
        hits += s.roll(r);
      CHECK(std::fabs(hits / 1e5 - p) < 0.008);
    }
    auto s = rnd::StreakChance::make(0.0001).value();
    s.set_failures(0xffffffffu);
    CHECK(s.roll(r) && s.failures() == 0);
    (void)s.roll();
    CHECK(!rnd::StreakChance::make(0.00009) && !rnd::StreakChance::make(1.1) &&
          !rnd::StreakChance::make(NAN));
  }
  { // jump_hash, assign_bucket
    std::vector<u64> c(10);
    for (u64 key = 0; key < 20000; ++key) {
      const u32 a = *rnd::jump_hash(key * 7919, 10),
                b = *rnd::jump_hash(key * 7919, 11);
      CHECK(a < 10 && (b == a || b == 10));
      ++c[a];
    }
    CHI(c, flat(10));
    CHECK(*rnd::jump_hash(1, 0x7fffffffu) < 0x7fffffffu &&
          fails_with(rnd::jump_hash(1, 0x80000000u), Error::out_of_range));
    std::vector<u64> v(2);
    for (int i = 0; i < 20000; ++i) {
      const auto user = std::to_string(i);
      const auto x = *rnd::assign_bucket(user, "shop", {90.0, 10.0});
      CHECK(x == *rnd::assign_bucket(user, "shop", std::array{90.0, 10.0}));
      ++v[x];
    }
    CHI(v, {0.9, 0.1});
    CHECK(fails_with(rnd::assign_bucket("u", "e", {0.0}),
                     Error::zero_total_weight));
  }
  { // Backoff
    using ms = std::chrono::milliseconds;
    auto b = rnd::Backoff::make(ms{100}, ms{1000}).value();
    Max top{Const<ones>{}};
    for (i64 limit : {100, 200, 400, 800, 1000, 1000})
      CHECK(b.next(top) == ms{limit});
    CHECK(b.attempts() == 6);
    b.reset();
    CHECK(b.attempts() == 0 && b.next(top) == ms{100} && b.next() <= ms{200});
    CHECK(!rnd::Backoff::make(ms{0}, ms{1}) &&
          !rnd::Backoff::make(ms{2}, ms{1}));
    auto huge = rnd::Backoff::make(ms{1}, ms::max()).value();
    for (int i = 0; i < 100; ++i)
      CHECK(huge.next(r).count() >= 0);
    auto eq = rnd::Backoff::make(ms{100}, ms{1000}).value();
    for (i64 limit : {100, 200, 400, 800, 1000, 1000}) {
      const auto d = eq.next_equal_jitter(r);
      CHECK(d >= ms{limit / 2} && d <= ms{limit});
    }
    eq.reset();
    for (i64 limit : {100, 200, 400, 800, 1000, 1000})
      CHECK(eq.next_equal_jitter(top) == ms{limit});
    CHECK(eq.next_equal_jitter() >= ms{500});
  }
  { // ShuffleBag
    auto bag = rnd::ShuffleBag<int>::make({1, 2, 3, 4, 5}).value();
    for (int round = 0; round < 50; ++round) {
      std::set<int> seen;
      for (int i = 0; i < 5; ++i)
        seen.insert(bag.next(r));
      CHECK(seen.size() == 5 && bag.remaining() == 0);
    }
    (void)bag.next(r);
    const auto saved = bag.state();
    auto other = rnd::ShuffleBag<int>::make({1, 2, 3, 4, 5}).value();
    CHECK(other.restore(saved).has_value() && other.remaining() == 4);
    Rng a{u64{3}}, b = a;
    for (int i = 0; i < 20; ++i)
      CHECK(bag.next(a) == other.next(b));
    for (auto s : {rnd::ShuffleBag<int>::State{{0, 1}, 0},
                   {{0, 1, 2, 3, 3}, 0},
                   {{0, 1, 2, 3, 5}, 0},
                   {{0, 1, 2, 3, 4}, 6}})
      CHECK(fails_with(other.restore(s), Error::invalid_state));
    CHECK(fails_with(rnd::ShuffleBag<int>::make({}), Error::empty_range));
    CHECK(bag.size() == 5);
    bag.reset();
    CHECK(bag.remaining() == 5);
    const int v = bag.next();
    CHECK(v >= 1 && v <= 5);
  }
  { // MarkovChain
    auto m = rnd::MarkovChain::make({{1, 3}, {2, 2}}).value();
    std::vector<u64> from0(2), from1(2);
    for (int i = 0; i < 60000; ++i) {
      const std::size_t at = m.state(), to = m.next(r);
      CHECK(to == m.state());
      ++(at ? from1 : from0)[to];
    }
    CHI(from0, {0.25, 0.75});
    CHI(from1, {0.5, 0.5});
    auto sink = rnd::MarkovChain::make({{0, 1}, {0, 0}}).value();
    CHECK(sink.next(r) == 1 && sink.next(r) == 1 && sink.next() == 1);
    CHECK(sink.set_state(0).has_value() && sink.state() == 0 &&
          fails_with(sink.set_state(2), Error::out_of_range));
    CHECK(rnd::MarkovChain::make({{1}}, 0)->state() == 0);
    CHECK(sink.size() == 2);
    CHECK(fails_with(rnd::MarkovChain::make({}), Error::empty_range));
    CHECK(fails_with(rnd::MarkovChain::make({{1}}, 1), Error::out_of_range));
    CHECK(fails_with(rnd::MarkovChain::make({{1, 1}}), Error::size_mismatch));
    CHECK(fails_with(rnd::MarkovChain::make({{-1}}), Error::invalid_weight));
  }
  { // StreamSet
    rnd::StreamSet s{42};
    CHECK(s.master() == 42 && s.size() == 0);
    auto &loot = s["loot"];
    CHECK(loot == Rng{rnd::stream_seed(42, rnd::seed_from("loot"))});
    (void)loot.next_u64();
    (void)s["ai;1:2"].next_u64();
    (void)s[""];
    CHECK(&loot == &s["loot"] && s.size() == 3);
    CHECK(s.contains("loot") && !s.contains("missing") && s.size() == 3);
    const std::string text = s.save();
    auto t = rnd::StreamSet::load(text);
    CHECK(t && t->master() == 42 && t->size() == 3 && (*t)["loot"] == loot &&
          (*t)["ai;1:2"] == s["ai;1:2"]);
    CHECK(t->save() == text);
    CHECK(t->erase("loot") && !t->erase("loot") && !t->contains("loot") &&
          t->size() == 2);
    CHECK(t->names() == (std::vector<std::string>{"", "ai;1:2"}));
    CHECK(t->save() != text);
    t->clear();
    CHECK(t->size() == 0 && t->names().empty());
    CHECK(rnd::StreamSet::load(rnd::StreamSet{7}.save())->master() == 7);
    for (std::string bad :
         {std::string{}, std::string{"rnd2:"}, text.substr(0, text.size() - 1),
          text + ";", text + "x", "rnd1" + text.substr(4),
          std::string{"rnd2:000000000000000g:00000000"}, text + text.substr(21),
          text.substr(0, 21) + ";999:a", text.substr(0, 21) + ";:",
          text.substr(0, 21) + ";9", text.substr(0, 21) + ";9:"})
      CHECK(!rnd::StreamSet::load(bad));
    {
      std::string corrupt = text;
      corrupt[10] = (corrupt[10] == '0') ? '1' : '0';
      CHECK(fails_with(rnd::StreamSet::load(corrupt), Error::invalid_state));
    }
  }
}

