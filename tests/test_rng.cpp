#include "test_common.hpp"

// ====================================================================== rng ==
// Engine keyed only by 32-bit words (no 64-bit seed).
struct KeyEngine {
  using result_type = u32;
  using key_type = std::array<u32, 4>;
  key_type key{};
  u32 n = 0;
  explicit KeyEngine(const key_type &k) : key{k} {}
  static constexpr u32 min() { return 0; }
  static constexpr u32 max() { return 0xffffffffu; }
  u32 operator()() {
    const u32 v = key[n % 4] + n;
    ++n;
    return v;
  }
};
template <class S>
struct StateEngine { // serializable, with an arbitrary state type
  using result_type = u64;
  using state_type = S;
  S state{};
  static constexpr u64 min() { return 0; }
  static constexpr u64 max() { return ones; }
  u64 operator()() { return 0; }
  S get_state() const { return state; }
  std::expected<void, Error> set_state(const S &s) {
    state = s;
    return {};
  }
};
template <class R>
concept has_load = requires(R &r) { r.load(""); };
static_assert(has_save<Rng> && has_load<Rng> &&
              has_save<rnd::Rng<StateEngine<u32>>>);
static_assert(!has_save<rnd::Rng<StateEngine<bool>>> &&
              !has_load<rnd::Rng<StateEngine<bool>>>);
static_assert(!has_save<rnd::Rng<StateEngine<std::array<char32_t, 2>>>>);
static_assert(!has_save<rnd::Rng<StateEngine<int>>> &&
              !has_save<rnd::Rng<StateEngine<std::array<i64, 2>>>>);
static_assert(!has_save<rnd::SecureRng> && !has_save<rnd::Rng<std::mt19937>>);
template <class R>
concept has_stream = requires(const R &r) { r.stream("x"); };
template <class R>
concept has_jumped = requires(const R &r) {
  r.jumped();
  r.long_jumped();
};
static_assert(has_stream<Rng> && !has_stream<rnd::SecureRng> &&
              !has_stream<rnd::Rng<std::mt19937>>);
static_assert(has_jumped<Rng> && !has_jumped<rnd::Rng<rnd::Pcg32>>);

// constexpr
using Max = rnd::Rng<Const<ones>>;
using Zero = rnd::Rng<Const<0>>;
static_assert([] {
  Max r{Const<ones>{}};
  return r.real(1.0, 2.0);
}() == 0x1.fffffffffffffp0);
static_assert([] {
  Max r{Const<ones>{}};
  return r.real(-1.0f, 0.0f);
}() < 0.0f);
static_assert([] {
  Max r{Const<ones>{}};
  return r.unit();
}() == 0x1.fffffffffffffp-1);
static_assert([] {
  Max r{Const<ones>{}};
  return r.integer(-5, 5);
}() == 5);
static_assert([] {
  Zero r{Const<0>{}};
  return r.integer(-8, 7);
}() == -8);
static_assert([] {
  Rng r{u64{3}};
  return r.integer(1, 6);
}() >= 1);
static_assert([] {
  Rng r{u64{3}};
  std::array<int, 5> a{1, 2, 3, 4, 5};
  r.shuffle(a);
  std::array<char, 9> s{};
  std::array<std::byte, 9> b{};
  r.hex_into(s);
  r.fill_bytes(b);
  r.discard(5);
  return a[0] + a[1] + a[2] + a[3] + a[4] == 15 && r.string_into(s).has_value();
}());

template <class E> static void discard_equals_calls(E engine) {
  for (u64 lead : {0u, 1u, 3u})
    for (u64 n : {0u, 1u, 2u, 3u, 4u, 5u, 7u, 16u, 17u, 100u, 1001u}) {
      rnd::Rng<E> a{engine}, b{engine};
      for (u64 i = 0; i < lead; ++i) {
        (void)a.next_u64();
        (void)b.next_u64();
      }
      a.discard(n);
      for (u64 i = 0; i < n; ++i)
        (void)b.next_u64();
      CHECK(a.next_u64() == b.next_u64() && a.next_u64() == b.next_u64());
    }
}

void test_rng() {
  discard_equals_calls(rnd::SplitMix64{1});
  discard_equals_calls(rnd::Xoshiro256StarStar{1});
  discard_equals_calls(rnd::Pcg32{1});
  discard_equals_calls(rnd::ChaCha8{u64{1}});
  discard_equals_calls(rnd::Xoshiro256x4{1});
  discard_equals_calls(rnd::Philox4x32{1});
  discard_equals_calls(std::mt19937{1});
  discard_equals_calls(std::mt19937_64{1});
  discard_equals_calls(std::minstd_rand{1});
  discard_equals_calls(std::minstd_rand0{1});
  discard_equals_calls(std::ranlux24_base{1});
  discard_equals_calls(std::ranlux48_base{1});
  discard_equals_calls(std::ranlux24{1});
  discard_equals_calls(std::ranlux48{1});
  discard_equals_calls(std::knuth_b{1});

  // ---- words from engines of different widths
  {
    rnd::Pcg32 e{5};
    const u64 hi = e(), lo = e();
    rnd::Rng<rnd::Pcg32> r{rnd::Pcg32{5}};
    CHECK(r.next_u64() == ((hi << 32) | lo));
    Rng a{u64{9}}, b = a;
    CHECK(a.next_u32() == static_cast<u32>(b.next_u64() >> 32));
    CHECK(a() == b.next_u64());
    CHECK(std::move(a).engine() == b.engine() &&
          std::as_const(b).engine() == b.engine());
    CHECK(Rng::min() == 0 && Rng::max() == ones);
  }
  Rng r{u64{2024}};
  // ---- integers
  for (int i = 0; i < 2000; ++i) {
    const int v = r.integer(5, -5), w = r.below(7);
    CHECK(v >= -5 && v <= 5 && w >= 0 && w < 7);
  }
  CHECK(r.integer(3, 3) == 3 && r.below(0) == 0 && r.below(-4) == 0 &&
        r.below(1u) == 0u);
  {
    using L = std::numeric_limits<i64>;
    Rng a{u64{1}}, b = a;
    CHECK(a.integer(L::min(), L::max()) ==
          static_cast<i64>(b.next_u64() + static_cast<u64>(L::min())));
    CHECK(a.integer(u64{0}, ones) == b.next_u64());
    CHECK(a.any<u8>() == static_cast<u8>(b.next_u64()));
    CHECK(a.any<i64>() == static_cast<i64>(b.next_u64()));
    const auto c = a.integer(char{0}, char{9});
    CHECK(c >= 0 && c <= 9);
  }
  {
    std::vector<u64> c(6), d(1000);
    for (int i = 0; i < 60000; ++i)
      ++c[static_cast<std::size_t>(r.integer(0, 5))];
    CHI(c, flat(6));
    for (int i = 0; i < 100000; ++i)
      ++d[static_cast<std::size_t>(r.below(1000))];
    CHI(d, flat(1000));
  }
  // ---- reals
  CHECK(r.real(2.0, 2.0) == 2.0);
  for (int i = 0; i < 1000; ++i) {
    const double v = r.real(3.0, -1.0), u = r.unit();
    const float f = r.unit<float>(), h = r.real(-3e38f, 3e38f);
    CHECK(v >= -1 && v < 3 && u >= 0 && u < 1 && f >= 0 && f < 1 &&
          std::isfinite(h));
    const double wide = r.real(-1.7e308, 1.7e308);
    CHECK(std::isfinite(wide));
  }
  {
    const double inf = INFINITY, nan = NAN;
    Rng a{u64{4}};
    const auto before = a;
    CHECK(std::isnan(a.real(nan, 1.0)) && std::isnan(a.real(0.0, inf)) &&
          std::isnan(a.real(-inf, 0.0)));
    CHECK(std::isnan(a.normal(nan)) && std::isnan(a.normal(0.0, -1.0)) &&
          std::isnan(a.normal(0.0, inf)));
    CHECK(std::isnan(a.exponential(0.0)) && std::isnan(a.exponential(-1.0)) &&
          std::isnan(a.exponential(inf)));
    CHECK(std::isnan(a.log_normal(nan)));
    CHECK(!a.chance(0) && !a.chance(-1) && !a.chance(nan) && a.chance(1) &&
          a.chance(2) && !a.one_in(0) && a.one_in(1));
    CHECK(a == before);
    Max top{Const<ones>{}};
    Zero bottom{Const<0>{}};
    CHECK(top.unit() < 1 && bottom.unit() == 0 && top.coin() && !bottom.coin());
    CHECK(top.real(0.0, 1e-320) < 1e-320 && top.real(-1.0, 0.0) < 0);
    CHECK(std::isfinite(top.normal()) && std::isfinite(bottom.normal()) &&
          top.normal() > 8 && bottom.normal() < -8);
    CHECK(std::isfinite(top.exponential()) && bottom.exponential() == 0 &&
          !std::signbit(bottom.exponential()));
  }
  // ---- logic
  {
    std::vector<u64> c(2), p(2), o(2);
    for (int i = 0; i < 100000; ++i) {
      ++c[r.coin()];
      ++p[r.chance(0.2)];
      ++o[r.one_in(5)];
    }
    CHI(c, flat(2));
    CHI(p, {0.8, 0.2});
    CHI(o, {0.8, 0.2});
  }
  // ---- continuous distributions
  MOMENTS([&] { return r.unit(); }, 0.5, 1.0 / 12);
  MOMENTS([&] { return r.real(2.0, 8.0); }, 5, 3);
  MOMENTS([&] { return r.normal(3.0, 2.0); }, 3, 4);
  MOMENTS([&] { return r.normal<float>(); }, 0, 1);
  MOMENTS([&] { return r.exponential(2.0); }, 0.5, 0.25);
  MOMENTS([&] { return r.log_normal(0.0, 0.5); }, std::exp(0.125),
          (std::exp(0.25) - 1) * std::exp(0.25), 100000, 0.15);
  MOMENTS([&] { return *r.triangular(0, 1, 4); }, 5.0 / 3,
          (0 + 16 + 1 - 0 - 0 - 4) / 18.0);
  MOMENTS([&] { return *r.gamma(3, 2); }, 6, 12);
  MOMENTS([&] { return *r.gamma(0.5, 1); }, 0.5, 0.5, 100000, 0.15);
  MOMENTS([&] { return *r.gamma(1e12, 1); }, 1e12, 1e12);
  MOMENTS([&] { return *r.beta(2, 3); }, 0.4, 0.04);
  MOMENTS([&] { return *r.beta(1e11, 1e11); }, 0.5, 0.25 / (2e11 + 1));
  MOMENTS([&] { return *r.chi_squared(4); }, 4, 8);
  MOMENTS([&] { return *r.student_t(10); }, 0, 1.25, 100000, 0.15);
  CHECK(*r.triangular(2, 2, 2) == 2);
  {
    Rng a{u64{4}};
    const double inf = INFINITY, nan = NAN;
    CHECK(fails_with(a.triangular(1, 0, 2), Error::out_of_range) &&
          fails_with(a.triangular(0, 3, 2), Error::out_of_range));
    CHECK(fails_with(a.triangular(-1.7e308, 0, 1.7e308), Error::out_of_range));
    for (double bad : {0.0, -1.0, inf, nan}) {
      CHECK(fails_with(a.gamma(bad), Error::out_of_range) &&
            fails_with(a.gamma(1, bad), Error::out_of_range));
      CHECK(fails_with(a.beta(bad, 1), Error::out_of_range) &&
            fails_with(a.beta(1, bad), Error::out_of_range));
      CHECK(fails_with(a.chi_squared(bad), Error::out_of_range) &&
            fails_with(a.student_t(bad), Error::out_of_range));
      CHECK(fails_with(a.negative_binomial(bad, 0.5), Error::out_of_range));
    }
    CHECK(fails_with(a.geometric(0), Error::out_of_range) &&
          fails_with(a.geometric(1.5), Error::out_of_range));
    CHECK(fails_with(a.poisson(-1), Error::out_of_range) &&
          fails_with(a.poisson(2e9), Error::out_of_range) &&
          fails_with(a.poisson(nan), Error::out_of_range));
    CHECK(fails_with(a.binomial(1'000'000'001, 0.5), Error::out_of_range) &&
          fails_with(a.binomial(1, 1.1), Error::out_of_range) &&
          fails_with(a.binomial(1, nan), Error::out_of_range));
    CHECK(fails_with(a.zipf(0), Error::out_of_range) &&
          fails_with(a.zipf((u64{1} << 52) + 1), Error::out_of_range) &&
          fails_with(a.zipf(5, 0), Error::out_of_range) &&
          fails_with(a.zipf(5, 101), Error::out_of_range));
    CHECK(*a.geometric(1) == 0 && *a.poisson(0) <= 0 &&
          *a.binomial(0, 0.5) == 0 && *a.binomial(7, 0) == 0 &&
          *a.binomial(7, 1) == 7 && *a.negative_binomial(3, 1) == 0);
  }
  { // tiny shapes and tiny nu
    for (int i = 0; i < 3000; ++i) {
      const double g = *r.gamma(1e-300), b = *r.beta(1e-300, 1e-300),
                   t = *r.student_t(0.001);
      CHECK(g >= 0 && std::isfinite(g) && b >= 0 && b <= 1 && !std::isnan(t));
    }
  }
  // ---- counts
  for (double mean : {0.5, 4.0, 29.9, 30.0, 1000.0, 1e9})
    MOMENTS([&] { return *r.poisson(mean); }, mean, mean, 50000);
  for (auto [n, p] : {std::pair<u64, double>{10, 0.3},
                      {100, 0.9},
                      {1000, 0.5},
                      {1'000'000'000, 0.25},
                      {50, 0.001}})
    MOMENTS([&] { return *r.binomial(n, p); }, static_cast<double>(n) * p,
            static_cast<double>(n) * p * (1 - p), 50000,
            p == 0.001 ? 0.15 : 0.08);
  MOMENTS([&] { return *r.geometric(0.25); }, 3, 12, 100000, 0.15);
  MOMENTS([&] { return *r.negative_binomial(2.5, 0.4); }, 3.75, 9.375, 100000,
          0.15);
  for (int n : {10, 200}) { // exact binomial pmf in both algorithms
    const double p = 0.3;
    std::vector<double> pmf(static_cast<std::size_t>(n) + 1);
    for (int k = 0; k <= n; ++k)
      pmf[static_cast<std::size_t>(k)] =
          std::exp(std::lgamma(n + 1.0) - std::lgamma(k + 1.0) -
                   std::lgamma(n - k + 1.0) + k * std::log(p) +
                   (n - k) * std::log1p(-p));
    std::vector<u64> c(pmf.size());
    for (int i = 0; i < 100000; ++i)
      ++c[*r.binomial(static_cast<u64>(n), p)];
    std::vector<u64> cc(1);
    std::vector<double> pp(1);
    for (std::size_t k = 0; k < pmf.size(); ++k) { // pool the thin tails
      cc.back() += c[k];
      pp.back() += pmf[k];
      if (pp.back() > 1e-3) {
        cc.push_back(0);
        pp.push_back(0);
      }
    }
    cc[cc.size() - 2] += cc.back();
    pp[pp.size() - 2] += pp.back();
    cc.pop_back();
    pp.pop_back();
    CHI(cc, pp);
  }
  for (double mean :
       {0.0, 5.0, 100.0, 1e9}) { // u = v = 0 must not give absurd tails
    rnd::Rng<FirstThen> a{FirstThen{0, 2}};
    CHECK(static_cast<double>(*a.poisson(mean)) <=
          mean + 20 * std::sqrt(mean) + 1);
  }
  for (u64 n : {10u, 1000u, 1'000'000'000u}) {
    rnd::Rng<FirstThen> a{FirstThen{0, 2}};
    const auto k = static_cast<double>(*a.binomial(n, 0.5));
    CHECK(std::fabs(k - static_cast<double>(n) / 2) <=
          20 * std::sqrt(static_cast<double>(n) / 4) + 1);
  }
  // ---- Zipf
  for (double s : {0.5, 1.0, 2.5}) {
    std::vector<double> p(20);
    for (std::size_t k = 0; k < p.size(); ++k)
      p[k] = std::pow(static_cast<double>(k + 1), -s);
    const double total = std::reduce(p.begin(), p.end());
    for (double &v : p)
      v /= total;
    std::vector<u64> c(20);
    for (int i = 0; i < 100000; ++i) {
      const u64 k = *r.zipf(20, s);
      CHECK(k >= 1 && k <= 20);
      ++c[std::min<u64>(k - 1, 19)];
    }
    CHI(c, p);
  }
  CHECK(*r.zipf(1) == 1);
  for (double s : {10.0, 100.0})
    for (u64 n : {u64{5}, u64{1} << 52}) {
      rnd::Rng<FirstThen> a{FirstThen{0, 1}};
      const u64 k = *a.zipf(n, s);
      CHECK(k >= 1 && k <= n && a.engine().calls < 100);
    }
  // ---- shares
  {
    const std::array alphas{1.0, 2.0, 3.0};
    std::array<Moments, 3> mm;
    for (int i = 0; i < 30000; ++i) {
      const auto v = *r.dirichlet(alphas);
      CHECK(std::fabs(v[0] + v[1] + v[2] - 1) < 1e-12);
      for (std::size_t k = 0; k < 3; ++k)
        mm[k].add(v[k]);
    }
    for (std::size_t k = 0; k < 3; ++k)
      CHECK(std::fabs(mm[k].mean - alphas[k] / 6) < 0.01);
    const auto tiny = *r.dirichlet(std::array{1e-300, 1e-300});
    CHECK(std::fabs(tiny[0] + tiny[1] - 1) < 1e-12);
    CHECK(fails_with(r.dirichlet(std::vector<double>{}), Error::empty_range));
    CHECK(fails_with(r.dirichlet(std::array{1.0, 0.0}), Error::out_of_range));

    const auto counts = *r.multinomial(100000, std::array{1.0, 0.0, 3.0, 0.0});
    CHECK(counts.size() == 4 && counts[1] == 0 && counts[3] == 0 &&
          counts[0] + counts[2] == 100000);
    CHECK(std::fabs(static_cast<double>(counts[0]) - 25000) < 700);
    CHECK(fails_with(r.multinomial(1'000'000'001, std::array{1.0}),
                     Error::out_of_range));
    CHECK(fails_with(r.multinomial(5, std::vector<double>{}),
                     Error::empty_range));
    CHECK(fails_with(r.multinomial(5, std::array{0.0}),
                     Error::zero_total_weight));
    CHECK(
        fails_with(r.multinomial(5, std::array{-1.0}), Error::invalid_weight));
    CHECK(*r.multinomial(0, std::array{1.0, 1.0}) == std::vector<u64>{0, 0});
  }
  { // composition: all C(5, 2) = 10 splits of 3 into 3 parts are equally likely
    std::map<std::vector<u64>, u64> seen;
    for (int i = 0; i < 50000; ++i)
      ++seen[*r.composition(3, 3)];
    CHECK(seen.size() == 10);
    std::vector<u64> c;
    for (const auto &[key, n] : seen) {
      CHECK(key[0] + key[1] + key[2] == 3);
      c.push_back(n);
    }
    CHI(c, flat(10));
    CHECK(*r.composition(7, 1) == std::vector<u64>{7} &&
          *r.composition(0, 3) == std::vector<u64>{0, 0, 0});
    const auto big = *r.composition(u64{1} << 62, 4);
    CHECK(big.size() == 4 && big[0] + big[1] + big[2] + big[3] == u64{1} << 62);
    CHECK(
        fails_with(r.composition(1, 0), Error::out_of_range) &&
        fails_with(r.composition(1, (1u << 20) + 1), Error::out_of_range) &&
        fails_with(r.composition((u64{1} << 62) + 1, 2), Error::out_of_range));
  }
  { // derangement: the 9 derangements of 4
    std::map<std::vector<std::size_t>, u64> seen;
    for (int i = 0; i < 45000; ++i)
      ++seen[*r.derangement(4)];
    CHECK(seen.size() == 9);
    std::vector<u64> c;
    for (const auto &[p, n] : seen) {
      for (std::size_t i = 0; i < 4; ++i)
        CHECK(p[i] != i);
      c.push_back(n);
    }
    CHI(c, flat(9));
    CHECK(r.derangement(0)->empty() &&
          fails_with(r.derangement(1), Error::out_of_range));
  }
  { // hypergeometric against the exact law, in every branch of its symmetries
    const auto choose = [](u64 n, u64 k) {
      double v = 1;
      for (u64 i = 1; i <= k; ++i)
        v = v * static_cast<double>(n - k + i) / static_cast<double>(i);
      return v;
    };
    for (u64 s : {0u, 2u, 3u, 5u, 7u, 10u, 11u})
      for (u64 d : {0u, 2u, 4u, 5u, 8u, 9u, 11u}) {
        const u64 N = 11;
        std::vector<double> p(d + 1, 0.0);
        for (u64 k = 0; k <= d; ++k)
          if (k <= s && d - k <= N - s)
            p[k] = choose(s, k) * choose(N - s, d - k) / choose(N, d);
        std::vector<u64> c(d + 1);
        for (int i = 0; i < 20000; ++i) {
          const u64 k = *r.hypergeometric(N, s, d);
          CHECK(k <= d);
          ++c[std::min(k, d)];
        }
        if (std::ranges::count_if(p, [](double v) { return v > 0; }) > 1)
          CHI(c, p);
        else
          CHECK(c[static_cast<std::size_t>(std::ranges::max_element(p) -
                                           p.begin())] == 20000);
      }
    CHECK(fails_with(r.hypergeometric(10'000'001, 1, 1), Error::out_of_range) &&
          fails_with(r.hypergeometric(5, 6, 1), Error::out_of_range) &&
          fails_with(r.hypergeometric(5, 1, 6), Error::out_of_range));
    CHECK(*r.hypergeometric(0, 0, 0) == 0);
  }
}

// =================================================================== ranges ==
template <class G>
concept takes_temporary = requires(G &g) { g.choice_ref(std::vector<int>{1}); };

struct SeqOnly { // constructible from a seed sequence only
  using result_type = u32;
  u32 s = 1;
  SeqOnly() = default;
  template <class Q>
    requires requires(Q &q, u32 *p) { q.generate(p, p); }
  explicit SeqOnly(Q &q) {
    q.generate(&s, &s + 1);
  }
  static constexpr u32 min() { return 0; }
  static constexpr u32 max() { return ~0u; }
  u32 operator()() { return s++; }
};
template <class G>
concept splittable = requires(G &g) { g.split(); };
template <class G>
concept sets_foreign_state =
    requires(G &g) { g.template set_state<rnd::SplitMix64>(0); };
static_assert(splittable<rnd::Rng<SeqOnly>>);
static_assert(!sets_foreign_state<rnd::Rng<std::mt19937>> &&
              !sets_foreign_state<Rng>);

enum class Flag : bool { off, on };
template <class D>
concept has_duration = requires(Rng &g, D d) { g.duration(d, d); };
template <class D>
concept has_free_duration = requires(D d) { rnd::duration(d, d); };
static_assert(has_duration<std::chrono::seconds> &&
              has_free_duration<std::chrono::seconds>);
static_assert(!has_duration<std::chrono::duration<bool>> &&
              !has_free_duration<std::chrono::duration<bool>>);
static_assert([] {
  Rng r{u64{3}};
  return r.duration(std::chrono::seconds{4}, std::chrono::seconds{4});
}() == std::chrono::seconds{4});
#ifdef __cpp_lib_mdspan
template <class M>
concept fillable = requires(Rng &g, M m) { g.fill(m); };
using Extents2 = std::dextents<std::size_t, 2>;
static_assert(fillable<std::mdspan<double, Extents2>>);
static_assert(!fillable<std::mdspan<const double, Extents2>> &&
              !fillable<std::mdspan<volatile double, Extents2>>);
#endif

static void test_review_5a() {
  Rng r{u64{51}};
  { // bool-backed enum
    std::set<Flag> seen;
    for (int i = 0; i < 100; ++i)
      seen.insert(r.contiguous_enumerator(Flag::off, Flag::on));
    CHECK(seen.size() == 2 &&
          r.contiguous_enumerator(Flag::on, Flag::on) == Flag::on);
    CHECK(rnd::contiguous_enumerator(Flag::off, Flag::off) == Flag::off);
  }
  { // stateless uuid_v7: every one of the 74 random bits takes both values
    std::array<u8, 16> ones_seen{}, zeros_seen{};
    for (int i = 0; i < 2000; ++i) {
      const auto u =
          r.uuid_v7(std::chrono::sys_time<std::chrono::milliseconds>{});
      for (std::size_t k = 0; k < 16; ++k) {
        ones_seen[k] |= u.bytes[k];
        zeros_seen[k] |= static_cast<u8>(~u.bytes[k]);
      }
    }
    CHECK(ones_seen[6] == 0x7F && zeros_seen[6] == 0x8F &&
          ones_seen[8] == 0xBF && zeros_seen[8] == 0x7F);
    for (std::size_t k : {7u, 9u, 10u, 11u, 12u, 13u, 14u, 15u})
      CHECK(ones_seen[k] == 0xFF && zeros_seen[k] == 0xFF);
    rnd::Rng<Counting> g{Counting{}};
    (void)g.uuid_v7(std::chrono::sys_time<std::chrono::seconds>{});
    CHECK(g.engine().calls == 2);
  }
  { // weighted_choice: the same error for single-pass and multi-pass weights
    const std::array items{1, 2};
    for (std::string text : {"", "0 0", "0 0 0", "1", "1 1 1", "1 -1 1",
                             "1e308 1e308", "1e308 1e308 1"}) {
      std::istringstream a{text}, b{text};
      std::vector<double> w;
      for (double x; a >> x;)
        w.push_back(x);
      const auto multi = r.weighted_choice(items, w);
      const auto single =
          r.weighted_choice(items, std::views::istream<double>(b));
      CHECK(multi.has_value() == single.has_value() &&
            (multi || multi.error() == single.error()));
    }
    CHECK(fails_with(r.weighted_choice(items, std::array{0.0, 0.0, 0.0}),
                     Error::size_mismatch));
  }
#ifdef __cpp_lib_ranges_cartesian_product
  { // ranges longer than 2^64: rejected, not truncated (274177 * 67280421310721
    // = 2^64 + 1)
    const auto wide = std::views::cartesian_product(
        std::views::iota(u64{0}, u64{274177}),
        std::views::iota(u64{0}, u64{67280421310721}));
    const std::array one{1.0};
    CHECK(fails_with(r.choice(wide), Error::out_of_range) &&
          fails_with(r.choices(wide, 1), Error::out_of_range));
    CHECK(fails_with(r.weighted_choice(wide, one), Error::out_of_range));
    CHECK(fails_with(r.weighted_sample(wide, one, 1), Error::out_of_range));
  }
#endif
#ifdef __cpp_lib_mdspan
  for (int left = 0; left < 2;
       ++left) { // same memory contents for both layouts
    std::array<double, 6> x{};
    Rng a{u64{9}}, b = a;
    if (left)
      a.fill(std::mdspan<double, Extents2, std::layout_left>{x.data(), 2, 3});
    else
      a.fill(std::mdspan<double, Extents2>{x.data(), 2, 3});
    for (double v : x)
      CHECK(v == b.real(0.0, 1.0));
  }
#endif
}

static void test_review_5b() {
  Rng r{u64{52}};
  { // password: non-ASCII bytes that join into UTF-8 are still separate symbols
    std::map<char, u64> seen;
    for (int i = 0; i < 3000; ++i) {
      const auto p = *r.password(4, {"\xC3", "\xA9", "a"});
      CHECK(p.size() == 4 && p.contains('\xC3') && p.contains('\xA9') &&
            p.contains('a'));
      for (char c : p)
        ++seen[c];
    }
    CHECK(seen.size() == 3);
    std::vector<u64> c;
    for (auto [key, n] : seen)
      c.push_back(n);
    CHI(c, flat(c.size()));
  }
  { // multinomial: weights whose backward sum overflows
    const double top = std::numeric_limits<double>::max();
    const std::vector<double> w{top, 0x1p969, 0x1p969, 0x1p969};
    CHECK(*r.multinomial(1000, w) == std::vector<u64>{1000, 0, 0, 0});
    const auto even = *r.multinomial(100000, std::array{0x1p1022, 0x1p1022});
    CHECK(even[0] + even[1] == 100000 &&
          std::fabs(static_cast<double>(even[0]) - 50000) < 800);
  }
  { // in_cone keeps its shape at small angles
    const auto narrow = [&](auto angle) {
      using F = decltype(angle);
      Moments m;
      for (int i = 0; i < 20000; ++i) {
        const auto d = r.in_cone<F>(angle);
        const double t =
            std::hypot(static_cast<double>(d[0]), static_cast<double>(d[1])) /
            static_cast<double>(angle);
        CHECK(t <= 1.001);
        m.add(t *
              t); // uniform on a small cap: (theta / half_angle)^2 is uniform
      }
      CHECK(std::fabs(m.mean - 0.5) < 0.02 &&
            std::fabs(m.variance() - 1.0 / 12) < 0.005);
    };
    narrow(1e-4f);
    narrow(1e-9);
  }
  { // in_triangle: finite vertices whose edges overflow
    const double big = 1e308;
    Moments x, y;
    for (int i = 0; i < 20000; ++i) {
      const auto p = r.in_triangle<double>({-big, 0}, {big, 0}, {0, big});
      CHECK(std::isfinite(p[0]) && p[1] >= 0 &&
            std::fabs(p[0]) / big + p[1] / big <= 1 + 1e-12);
      x.add(p[0] / big);
      y.add(p[1] / big);
      const auto f = r.in_triangle<float>({-3e38f, -3e38f}, {3e38f, -3e38f},
                                          {-3e38f, 3e38f});
      CHECK(std::isfinite(f[0]) && std::isfinite(f[1]));
    }
    CHECK(std::fabs(x.mean) < 0.02 && std::fabs(y.mean - 1.0 / 3) < 0.01);
  }
  { // negative_binomial cannot fail once the arguments are accepted
    MOMENTS([&] { return *r.negative_binomial(1e9, 0.5); }, 1e9, 2e9, 20000);
    MOMENTS(
        [&] {
          return static_cast<double>(*r.negative_binomial(1e12, 0.5)) - 1e12;
        },
        0, 2e12, 20000);
    CHECK(*r.negative_binomial(1e300, 0.5) == ones);
    const auto before = r;
    CHECK(fails_with(r.negative_binomial(1, 1e-320), Error::out_of_range) &&
          r == before);
  }
}

void test_ranges() {
  test_review_5a();
  test_review_5b();
  Rng r{u64{7}};
  const std::vector<int> v{10, 20, 30, 40, 50};
  std::vector<int> w = v;
  const std::list<int> l(v.begin(), v.end());
  const std::vector<int> none;
  {
    std::vector<u64> a(5), b(5), c(5);
    for (int i = 0; i < 50000; ++i) {
      ++a[static_cast<std::size_t>(*r.choice(v) / 10 - 1)];
      ++b[static_cast<std::size_t>(*r.choice(l) / 10 - 1)];
      ++c[static_cast<std::size_t>(r.choice_ref(w)->get() / 10 - 1)];
    }
    CHI(a, flat(5));
    CHI(b, flat(5));
    CHI(c, flat(5));
    CHECK(fails_with(r.choice(none), Error::empty_range) &&
          fails_with(r.choice(std::list<int>{}), Error::empty_range));
    CHECK(fails_with(r.choice_ref(none), Error::empty_range));
    r.choice_ref(w)->get() = 99;
    CHECK(std::ranges::count(w, 99) == 1);
    static_assert(!takes_temporary<Rng>);
    CHECK(*r.choice(std::vector<bool>{true}) == true);
    std::istringstream in{"5 5 5"};
    CHECK(*r.choice(std::views::istream<int>(in)) == 5);
    const auto many = *r.choices(v, 100);
    CHECK(many.size() == 100 && std::ranges::all_of(many, [&](int x) {
            return std::ranges::contains(v, x);
          }));
    CHECK(r.choices(v, 0)->empty() &&
          fails_with(r.choices(none, 3), Error::empty_range));
  }
  { // shuffle and permutation: all 24 orders
    std::map<std::array<int, 4>, u64> a, b;
    std::map<std::vector<std::size_t>, u64> c;
    for (int i = 0; i < 48000; ++i) {
      std::array x{0, 1, 2, 3}, y{0, 1, 2, 3};
      CHECK(r.shuffle(x) == x.end());
      CHECK(r.partial_shuffle(y, 9) == y.end());
      ++a[x];
      ++b[y];
      ++c[r.permutation(4)];
    }
    for (const auto *m : {&a, &b}) {
      std::vector<u64> n;
      for (const auto &[k, q] : *m)
        n.push_back(q);
      CHECK(n.size() == 24);
      CHI(n, flat(n.size()));
    }
    CHECK(c.size() == 24);
    CHECK(r.permutation(0).empty());
    std::vector<int> e;
    r.shuffle(e);
    CHECK(r.partial_shuffle(e, 3) == e.end());
  }
  { // partial_shuffle draws one number per step, none for the last element
    for (std::size_t k : {0u, 1u, 3u, 4u, 5u, 100u}) {
      rnd::Rng<Counting> g{Counting{}};
      std::array x{1, 2, 3, 4, 5};
      CHECK(g.partial_shuffle(x, k) ==
            x.begin() +
                static_cast<std::ptrdiff_t>(std::min<std::size_t>(k, 5)));
      CHECK(g.engine().calls == std::min<std::size_t>(k, 4));
    }
    std::vector<u64> c(5);
    for (int i = 0; i < 50000; ++i) {
      std::array x{0, 1, 2, 3, 4};
      r.partial_shuffle(x, 2);
      CHECK(x[0] != x[1]);
      ++c[static_cast<std::size_t>(x[0])];
    }
    CHI(c, flat(5));
  }
  { // sample / sample_into
    std::vector<u64> a(5), b(5);
    for (int i = 0; i < 30000; ++i) {
      const auto s = r.sample(v, 2);
      CHECK(s.size() == 2 && s[0] != s[1]);
      for (int x : s)
        ++a[static_cast<std::size_t>(x / 10 - 1)];
      std::array<int, 2> out{};
      CHECK(r.sample_into(l, out) == 2 && out[0] != out[1]);
      for (int x : out)
        ++b[static_cast<std::size_t>(x / 10 - 1)];
    }
    CHI(a, flat(5));
    CHI(b, flat(5));
    auto all = r.sample(v, 100);
    std::ranges::sort(all);
    CHECK(all == v && r.sample(v, 0).empty() && r.sample(none, 3).empty());
    std::array<int, 8> big{};
    CHECK(r.sample_into(v, big) == 5);
    std::ranges::sort(big);
    CHECK(big == std::array<int, 8>{0, 0, 0, 10, 20, 30, 40, 50});
    std::array<int, 0> zero{};
    CHECK(r.sample_into(v, zero) == 0);
  }
  { // distinct, distinct_indices, DistinctStream
    for (int i = 0; i < 300; ++i) {
      auto d = r.distinct(9, -9, 10);
      std::ranges::sort(d);
      CHECK(d.size() == 10 && std::ranges::adjacent_find(d) == d.end() &&
            d.front() >= -9 && d.back() <= 9);
    }
    auto all = r.distinct(u8{0}, u8{255}, 1000);
    std::ranges::sort(all);
    CHECK(all.size() == 256 && std::ranges::adjacent_find(all) == all.end());
    const auto full = r.distinct(u64{0}, ones, 100);
    CHECK(std::set<u64>(full.begin(), full.end()).size() == 100);
    CHECK(r.distinct(3, 3, 5) == std::vector<int>{3} &&
          r.distinct(1, 5, 0).empty());
    std::vector<u64> first(7);
    for (int i = 0; i < 35000; ++i)
      ++first[static_cast<std::size_t>(r.distinct(0, 6, 3)[1])];
    CHI(first, flat(7));

    for (std::size_t hint : {0u, 1u, 1000u, 100000u}) {
      std::vector<u64> got;
      for (u64 x : r.distinct_indices(1000, hint))
        got.push_back(x);
      std::ranges::sort(got);
      CHECK(got.size() == 1000 && got.back() == 999 &&
            std::ranges::adjacent_find(got) == got.end());
    }
    CHECK(std::ranges::distance(r.distinct_indices(0)) == 0);
    std::set<u64> huge;
    for (u64 x : r.distinct_indices(ones) | std::views::take(1000))
      huge.insert(x);
    CHECK(huge.size() == 1000);

    auto view = r.distinct_indices(10);
    using View = decltype(view);
    static_assert(!std::is_copy_constructible_v<View> &&
                  !std::is_copy_assignable_v<View>);
    static_assert(std::ranges::input_range<View> && std::ranges::view<View>);
    std::set<u64> got{*view.begin()};
    auto it = view.begin();
    ++it;
    got.insert(*it);
    ++it;
    View moved = std::move(view);
    CHECK(std::ranges::distance(view) == 0);
    for (u64 x : moved)
      got.insert(x);
    CHECK(got.size() == 10);
    View other = r.distinct_indices(5);
    other = r.distinct_indices(3);
    CHECK(std::ranges::distance(other) == 3);

    std::mt19937_64 m64{1};
    std::mt19937 m32{1};
    const auto drain = [](auto engine) {
      rnd::DistinctStream<decltype(engine)> stream{&engine, 5, 5};
      std::set<u64> q;
      while (auto x = stream.next())
        q.insert(*x);
      return q;
    };
    const std::set<u64> five{0, 1, 2, 3, 4};
    CHECK(drain(m64) == five && drain(std::minstd_rand{1}) == five &&
          drain(std::ranlux48{1}) == five);
    auto wide = rnd::DistinctStream<std::mt19937>::inclusive(&m32, ones, 4);
    auto x0 = wide.next(), x1 = wide.next();
    CHECK(x0 && x1 && *x0 != *x1);
    auto taken = std::move(wide);
    CHECK(!wide.next() && taken.next());
    wide = std::move(taken);
    CHECK(!taken.next() && wide.next());
    CHECK(!rnd::DistinctStream<std::mt19937>{}.next());
    CHECK(!(rnd::DistinctStream<std::mt19937>{nullptr, 5, 0}.next()));
    CHECK(
        !(rnd::DistinctStream<std::mt19937>::inclusive(nullptr, 5, 0).next()));
  }
  { // value streams
    Rng a{u64{8}}, b = a;
    int n = 0;
    for (int x : a.integers(1, 6) | std::views::take(10)) {
      CHECK(x == b.integer(1, 6));
      ++n;
    }
    for (double x : a.reals(0.0, 2.0) | std::views::take(10)) {
      CHECK(x == b.real(0.0, 2.0));
      ++n;
    }
    for (double x : a.normals() | std::views::take(10)) {
      CHECK(x == b.normal());
      ++n;
    }
    for (float x : a.normals(1.0f, 2.0f) | std::views::take(10)) {
      CHECK(x == b.normal(1.0f, 2.0f));
      ++n;
    }
    CHECK(n == 40 && a == b); // take(n) draws exactly n
    CHECK(a.integers(1, 6, 20) ==
          std::vector<int>(std::from_range,
                           b.integers(1, 6) | std::views::take(20)));
    CHECK(a.reals(0.0, 1.0, 20) ==
          std::vector<double>(std::from_range,
                              b.reals(0.0, 1.0) | std::views::take(20)));
    auto s = a.integers(1, 6);
    auto i = s.begin();
    const int first = *i;
    CHECK(*i == first); // reading twice does not draw twice
    auto moved = std::move(s);
    CHECK(*moved.begin() >= 1);
    CHECK(!(rnd::IntegerStream<Rng, int>{}.next()) &&
          !(rnd::RealStream<Rng, double>{}.next()) &&
          !(rnd::NormalStream<Rng, double>{}.next()));
    rnd::GenerateView<rnd::IntegerStream<Rng, int>> empty;
    CHECK(empty.begin() == empty.end());
    CHECK(decltype(empty)::Iterator{} == std::default_sentinel);
  }
  { // weighted
    const std::array weights{1.0, 0.0, 3.0, 6.0};
    const std::vector<char> items{'a', 'b', 'c', 'd'};
    const std::list<double> fw(weights.begin(), weights.end());
    std::vector<u64> a(4), b(4), c(4), d(4);
    for (int i = 0; i < 40000; ++i) {
      ++a[*r.weighted_index(weights)];
      std::istringstream in{"1 0 3 6"}, in2{"1 0 3 6"};
      ++b[*r.weighted_index(std::views::istream<double>(in))];
      ++c[static_cast<std::size_t>(*r.weighted_choice(items, fw) - 'a')];
      ++d[static_cast<std::size_t>(
          *r.weighted_choice(items, std::views::istream<double>(in2)) - 'a')];
    }
    const std::vector<double> p{0.1, 0, 0.3, 0.6};
    CHI(a, p);
    CHI(b, p);
    CHI(c, p);
    CHI(d, p);
    Max top{Const<ones>{}};
    Zero bottom{Const<0>{}};
    CHECK(*top.weighted_index(std::array{1.0, 1.0, 0.0}) == 1 &&
          *bottom.weighted_index(std::array{0.0, 1.0}) == 1);
    const double tiny = 5e-324;
    CHECK(*top.weighted_index(std::array{tiny, tiny, 0.0}) == 1 &&
          *bottom.weighted_index(std::array{0.0, tiny}) == 1);
    Rng g{u64{1}};
    const auto before = g;
    CHECK(fails_with(g.weighted_index(std::vector<double>{}),
                     Error::empty_range));
    CHECK(fails_with(g.weighted_index(std::array{0.0, 0.0}),
                     Error::zero_total_weight));
    CHECK(fails_with(g.weighted_index(std::array{1.0, -1.0}),
                     Error::invalid_weight));
    CHECK(fails_with(g.weighted_index(std::array{1.0, NAN * 1.0}),
                     Error::invalid_weight));
    CHECK(fails_with(g.weighted_choice(items, std::array{1.0}),
                     Error::size_mismatch));
    CHECK(fails_with(g.weighted_sample(items, std::array{1.0}, 1),
                     Error::size_mismatch));
    CHECK(
        fails_with(g.weighted_sample(items, std::array{1.0, 1.0, -1.0, 1.0}, 1),
                   Error::invalid_weight));
    CHECK(g.weighted_sample(items, weights, 0)->empty() && g == before);
    const auto big_w = g.weighted_index(std::array{1e308, 1e308});
    CHECK(big_w.has_value() && *big_w < 2);
    {
      std::vector<int> mutable_items{10, 20, 30};
      const auto ref = r.weighted_choice_ref(mutable_items, std::array{0.0, 1.0, 0.0});
      CHECK(ref.has_value() && &ref->get() == &mutable_items[1]);
      ref->get() = 200;
      CHECK(mutable_items[1] == 200);
      CHECK(rnd::weighted_choice_ref(mutable_items, std::array{0.0, 0.0, 1.0})
                ->get() == 30);
      CHECK(fails_with(
          r.weighted_choice_ref(mutable_items, std::array{1.0}),
          Error::size_mismatch));
      CHECK(fails_with(
          r.weighted_choice_ref(mutable_items, std::array{0.0, 0.0, 0.0}),
          Error::zero_total_weight));
    }
    std::vector<u64> first(4);
    for (int i = 0; i < 40000; ++i) {
      const auto s = *r.weighted_sample(items, weights, 2);
      CHECK(s.size() == 2 && s[0] != s[1] && s[0] != 'b' && s[1] != 'b');
      ++first[static_cast<std::size_t>(s[0] - 'a')];
    }
    CHI(first, p);
    CHECK(r.weighted_sample(items, weights, 9)->size() == 3);
  }
  { // fill, many, operator()(distribution)
    const auto die = [](Rng &g) { return g.integer(1, 6); };
    Rng a{u64{3}}, b = a;
    std::array<int, 16> x{};
    a.fill(x, die);
    const auto y = b.many(die, 16);
    CHECK(std::ranges::equal(x, y) && a == b && a(die) == die(b));
    CHECK(a.many(die, 0).empty());
  }
  { // enum, duration, bits, rng conveniences
    enum class C : u8 { a = 2, b, c, d };
    enum class S { x = -5, y = 100 };
    std::set<C> seen;
    for (int i = 0; i < 200; ++i)
      seen.insert(r.contiguous_enumerator(C::b, C::d));
    CHECK(seen == std::set<C>{C::b, C::c, C::d});
    std::set<S> sparse;
    for (int i = 0; i < 100; ++i)
      sparse.insert(*r.enumerator({S::x, S::y}));
    CHECK(sparse.size() == 2 &&
          fails_with(r.enumerator(std::initializer_list<S>{}),
                     Error::empty_range));
    using namespace std::chrono_literals;
    for (int i = 0; i < 100; ++i) {
      const auto d = r.duration(1s, 500ms);
      static_assert(std::same_as<decltype(d), const std::chrono::milliseconds>);
      CHECK(d >= 500ms && d <= 1s);
      const auto f = r.duration(std::chrono::duration<double>{1}, 2s);
      CHECK(f.count() >= 1 && f.count() < 2);
    }
    Rng a{u64{3}}, b = a;
    const auto s = a.bits<70>();
    const u64 w0 = b.next_u64(), w1 = b.next_u64();
    for (std::size_t i = 0; i < 64; ++i)
      CHECK(s[i] == ((w0 >> i) & 1));
    for (std::size_t i = 0; i < 6; ++i)
      CHECK(s[64 + i] == ((w1 >> i) & 1));
    CHECK(a == b && a.bits<0>().size() == 0 && a == b);
    const auto big = a.bits<5000>();
    const u64 f0 = b.next_u64();
    for (std::size_t i = 0; i < 64; ++i)
      CHECK(big[i] == ((f0 >> i) & 1));
    CHECK(std::abs(static_cast<int>(big.count()) - 2500) < 180);
  }
  { // split, stream, jumped
    Rng a{u64{10}}, b = a;
    Rng c = a.split(), d = b.split();
    CHECK(c == d && a == b && !(c == a));
    auto words = b;
    // 256-bit engines take all their words from the parent
    const Rng child = a.split();
    std::array<u64, 4> expect{};
    for (auto &e : expect) {
      const u64 hi = words.next_u32();
      e = (hi << 32) | words.next_u32();
    }
    words = b;
    Rng again = b.split();
    CHECK(child == again);
    CHECK(again.engine().get_state() == expect);

    rnd::Rng<rnd::SplitMix64> s{u64{1}};
    rnd::Rng<rnd::ChaCha8> ch{u64{1}};
    rnd::Rng<std::mt19937> mt{u64{1}};
    rnd::Rng<rnd::Pcg32> pc{u64{1}};
    CHECK(!(s.split() == s) && !(ch.split() == ch) && !(mt.split() == mt) &&
          !(pc.split() == pc));
    rnd::Rng<rnd::Philox4x32> ph{u64{1}}, ph2 = ph;
    const auto kid = ph.split();
    const u64 k0 = ph2.next_u32(), k1 = ph2.next_u32(), k2 = ph2.next_u32(),
              k3 = ph2.next_u32();
    CHECK(kid.engine().get_state() ==
          std::array<u64, 3>{(k0 << 32) | k1, (k2 << 32) | k3, 0});
    rnd::Rng<KeyEngine> k{KeyEngine{{1, 2, 3, 4}}}, k_copy = k;
    const auto kk = k.split();
    for (u32 word : kk.engine().key)
      CHECK(word == k_copy.next_u32());
    Rng sm{rnd::Xoshiro256StarStar{0}};
    const auto before = sm;
    CHECK(sm.stream("loot") == sm.stream("loot") &&
          !(sm.stream("loot") == sm.stream("ai")) && sm == before);
    Rng j = sm, lj = sm;
    j.engine().jump();
    j.engine().jump();
    lj.engine().long_jump();
    CHECK(sm.jumped(2) == j && sm.jumped(0) == sm && sm.long_jumped() == lj &&
          !(sm.jumped() == sm));
  }
  { // state, save, load
    const auto trip = [](auto g, std::string_view tag) {
      (void)g.next_u64();
      const std::string text = g.save();
      CHECK(text.starts_with(tag));
      auto h = g;
      for (int i = 0; i < 9; ++i)
        (void)h.next_u64();
      const auto moved = h;
      const auto refuses = [&](std::string bad) {
        const auto res = h.load(bad);
        return !res && h == moved;
      };
      CHECK(refuses("") && refuses(text.substr(0, text.size() - 1)) &&
            refuses(text + "0"));
      std::string broken = text;
      broken.back() = 'g';
      CHECK(refuses(broken));
      broken = text;
      broken[0] = 'x';
      CHECK(refuses(broken));
      // Flipping a byte in the payload must fail CRC-32 with invalid_state.
      broken = text;
      const std::size_t mid = tag.size();
      broken[mid] = (broken[mid] == '0') ? '1' : '0';
      CHECK(fails_with(h.load(broken), Error::invalid_state) && h != g);
      CHECK(h.load(text).has_value() && h == g);
      CHECK(g.next_u64() == h.next_u64());
      const auto state = g.get_state();
      const u64 next = g.next_u64();
      CHECK(g.set_state(state).has_value() && g.next_u64() == next);
    };
    trip(rnd::Rng<rnd::SplitMix64>{u64{1}}, "rnd2:splitmix64:");
    trip(Rng{u64{1}}, "rnd2:xoshiro256ss:");
    trip(rnd::Rng<rnd::Pcg32>{u64{1}}, "rnd2:pcg32:");
    trip(rnd::Rng<rnd::ChaCha8>{u64{1}}, "rnd2:chacha8:");
    trip(rnd::Rng<rnd::Xoshiro256x4>{u64{1}}, "rnd2:xoshiro256x4:");
    trip(rnd::Rng<rnd::Philox4x32>{u64{1}}, "rnd2:philox4x32:");
    CHECK(!Rng{u64{1}}.load(rnd::Rng<rnd::SplitMix64>{u64{1}}.save()));
    CHECK(rnd::Rng<rnd::SplitMix64>{u64{255}}.save().starts_with(
        "rnd2:splitmix64:00000000000000ff:"));
    Rng a{u64{1}};
    const auto before = a;
    {
      auto zero_rng = Rng{u64{1}};
      const std::string saved = zero_rng.save();
      // Valid save with bad CRC-32 fails invalid_state, leaves `a` untouched.
      std::string bad_crc = saved;
      bad_crc.back() = (bad_crc.back() == '0') ? '1' : '0';
      CHECK(fails_with(a.load(bad_crc), Error::invalid_state) && a == before);
    }
    CHECK(a.set_state({1, 2, 3, 4}).has_value());
    CHECK(fails_with(a.set_state({0, 0, 0, 0}), Error::invalid_state));
    CHECK(a.get_state() == std::array<u64, 4>{1, 2, 3, 4});
    rnd::Rng<StateEngine<u32>> c{StateEngine<u32>{0xabc}};
    CHECK(c.save().starts_with("rnd2:custom:00000abc:") &&
          c.load(c.save()) && c.get_state() == 0xabcu);
    rnd::Rng<StateEngine<u8>> c8{StateEngine<u8>{0xab}};
    CHECK(c8.save().starts_with("rnd2:custom:ab:") && c8.load(c8.save()) &&
          c8.get_state() == 0xabu);
    rnd::Rng<StateEngine<std::array<std::uint16_t, 2>>> c16{
        StateEngine<std::array<std::uint16_t, 2>>{{0x1234, 0x000a}}};
    CHECK(c16.save().starts_with("rnd2:custom:1234000a:") &&
          c16.load(c16.save()) &&
          c16.get_state() == (std::array<std::uint16_t, 2>{0x1234, 0x000a}));
  }
  { // secure
    auto &s = rnd::secure();
    CHECK(&s == &rnd::secure() && s.bytes(0).empty());
    const auto a = s.bytes(65536);
    std::vector<u64> c(256);
    for (std::byte x : a)
      ++c[static_cast<u8>(x)];
    CHI(c, flat(256));
    s.fill_bytes({});
    CHECK(s.next_u64() != s.next_u64() && s.password(20)->size() == 20 &&
          s.string(10).size() == 10);
    rnd::SecureRng t = s.split();
    CHECK(t.next_u64() != s.next_u64() && s.uuid_v4().version() == 4);
  }
}

// ============================================================ strings, ids ==
using namespace rnd::literals;
constexpr auto kId = "123e4567-e89b-12d3-a456-426614174000"_uuid;
static_assert(kId.version() == 1 && !kId.is_nil() &&
              rnd::Uuid::nil().is_nil() && !kId.timestamp());
static_assert(rnd::Uuid::parse("x").error() == Error::parse_error);
static_assert("017f22e2-79b0-7cc3-98c4-dc0c0c07398f"_uuid.timestamp()
                  ->time_since_epoch()
                  .count() == 1645557742000);

void test_ids() {
  Rng r{u64{5}};
  for (std::size_t len : {0u, 1u, 10u, 11u, 1000u}) {
    const auto s = r.string(len, "abc");
    CHECK(s.size() == len && s.find_first_not_of("abc") == std::string::npos);
    CHECK(r.string(len).size() == len && r.nanoid(len).size() == len &&
          r.hex(len).size() == 2 * len);
  }
  CHECK(r.string(5, "").empty() && r.string(4, "z") == "zzzz" &&
        r.nanoid().size() == 21);
  {
    std::vector<u64> c(7);
    for (char ch : r.string(70000, "abcdefg"))
      ++c[static_cast<std::size_t>(ch - 'a')];
    CHI(c, flat(7));
    const std::string u = r.string(100, "аб€");
    CHECK(u.size() >= 200 && u.size() <= 300);
    const std::string raw = r.string(50, "\xff\xfe"); // not UTF-8: bytes
    CHECK(raw.size() == 50 &&
          raw.find_first_not_of("\xff\xfe") == std::string::npos);
    CHECK(throws<std::length_error>([&] { (void)r.hex(ones); }));
    const auto before = r;
    std::array<char, 8> buf{};
    CHECK(fails_with(r.string_into(buf, ""), Error::empty_range));
    CHECK(fails_with(r.string_into(buf, "аб"), Error::invalid_alphabet));
    CHECK(r.string_into(buf, "q").has_value() &&
          std::string_view(buf.data(), 8) == "qqqqqqqq" && r == before);
    r.hex_into(buf);
    CHECK(
        std::string_view(buf.data(), 8).find_first_not_of("0123456789abcdef") ==
        std::string_view::npos);
  }
  { // bytes are the little-endian bytes of next_u64
    Rng a{u64{6}}, b = a;
    const auto x = a.bytes(20);
    for (std::size_t i = 0, k = 0; k < 3; ++k) {
      const u64 w = b.next_u64();
      for (int j = 0; j < 8 && i < 20; ++j, ++i)
        CHECK(x[i] == static_cast<std::byte>(w >> (8 * j)));
    }
    CHECK(a == b);
  }
  { // passwords
    const auto before = r;
    CHECK(fails_with(r.password(4, {}), Error::empty_range) &&
          fails_with(r.password(3), Error::out_of_range));
    CHECK(
        fails_with(r.password(9, {"a", "b", "c", "d", "e", "f", "g", "h", "i"}),
                   Error::out_of_range));
    CHECK(fails_with(r.password(2, {"a", ""}), Error::empty_range));
    CHECK(fails_with(r.password(2, {"a", "аб"}), Error::invalid_alphabet));
    CHECK(fails_with(r.password(8, {std::string_view{rnd::charset::alnum}, "~",
                                    "!", "@", "#", "$", "%", "^"}),
                     Error::out_of_range));
    CHECK(r == before);
    const std::vector<std::string_view> dyn_classes{"abc", "123"};
    const auto dyn_pw = r.password(6, dyn_classes);
    CHECK(dyn_pw && dyn_pw->size() == 6 &&
          dyn_pw->find_first_of("abc") != std::string::npos &&
          dyn_pw->find_first_of("123") != std::string::npos);
    CHECK(rnd::password(12)->size() == 12 &&
          rnd::password(6, dyn_classes)->size() == 6);
    for (int i = 0; i < 200; ++i) {
      const auto p = *r.password(4);
      CHECK(p.size() == 4);
      for (auto cls : {rnd::charset::lower, rnd::charset::upper,
                       rnd::charset::digits, rnd::charset::symbols})
        CHECK(p.find_first_of(cls) != std::string::npos);
    }
    std::map<std::string, u64>
        seen; // overlapping classes: 7 strings, equally likely
    for (int i = 0; i < 35000; ++i)
      ++seen[*r.password(2, {"ab", "bc"})];
    std::vector<u64> c;
    for (auto &[k, n] : seen)
      c.push_back(n);
    CHECK(seen.size() == 7 && !seen.contains("aa") && !seen.contains("cc"));
    CHI(c, flat(c.size()));
  }
  { // UUID text
    CHECK(kId.version() == 1 && kId.is_rfc_variant() && !kId.is_nil() &&
          !kId.is_max() && rnd::Uuid::max().is_max() &&
          !rnd::Uuid::max().is_nil() && !rnd::Uuid::max().is_rfc_variant() &&
          rnd::Uuid::max().to_string() ==
              "ffffffff-ffff-ffff-ffff-ffffffffffff");
    CHECK(kId.to_string() == "123e4567-e89b-12d3-a456-426614174000");
    std::array<char, 36> out{};
    kId.write(out, true);
    CHECK(std::string_view(out.data(), 36) ==
          "123E4567-E89B-12D3-A456-426614174000");
    CHECK(rnd::Uuid::parse("123E4567-E89B-12D3-A456-426614174000") == kId);
    CHECK(rnd::Uuid::parse_any("123e4567-e89b-12d3-a456-426614174000") == kId);
    CHECK(rnd::Uuid::parse_any("{123E4567-e89b-12d3-a456-426614174000}") ==
          kId);
    CHECK(rnd::Uuid::parse_any("123e4567e89b12d3a456426614174000") == kId);
    CHECK(rnd::Uuid::parse_any("123E4567E89B12D3A456426614174000") == kId);
    for (std::string_view bad :
         {"", "{123e4567-e89b-12d3-a456-426614174000",
          "123e4567-e89b-12d3-a456-426614174000}",
          "123e4567e89b12d3a45642661417400",
          "g23e4567e89b12d3a456426614174000"})
      CHECK(fails_with(rnd::Uuid::parse_any(bad), Error::parse_error));
    for (std::string_view bad : {"", "123e4567-e89b-12d3-a456-42661417400",
                                 "123e4567-e89b-12d3-a456-4266141740000",
                                 "123e4567+e89b-12d3-a456-426614174000",
                                 "g23e4567-e89b-12d3-a456-426614174000"})
      CHECK(fails_with(rnd::Uuid::parse(bad), Error::parse_error));
    const auto u = "abcdefab-cdef-abcd-efab-cdefabcdefab"_uuid;
    const std::string low = u.to_string();
    std::string up = low;
    for (char &c : up)
      c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
    CHECK(std::format("{}", u) == low);
    CHECK(std::format("{:X}", u) == up);
    CHECK(std::format("{:B}", u) == "{" + low + "}");
    CHECK(std::format("{:XB}", u) == "{" + up + "}");
    CHECK(std::format("{:BX}", u) == "{" + up + "}");
    CHECK(std::format("{:>40X}", u) == "    " + up);
    CHECK(std::format("{:>40B}", u) == "  {" + low + "}");
    CHECK(std::format("{:*^42B}", u) == "**{" + low + "}**");
    CHECK(std::format("{:X>40}", u) == "XXXX" + low);
    CHECK(std::format("{0:X} {0}", u) == up + " " + low); // flags are reset
    for (std::string_view bad : {"{:XX}", "{:BB}", "{:XBX}", "{:q}"}) {
      CHECK(throws<std::format_error>(
          [&] { (void)std::vformat(bad, std::make_format_args(u)); }));
    }
    {
      int w = 40;
      CHECK(std::vformat("{:>{}}", std::make_format_args(u, w)) ==
            "    " + low);
      CHECK(std::vformat("{:>{}X}", std::make_format_args(u, w)) ==
            "    " + up);
      CHECK(std::vformat("{0:*^{1}B}", std::make_format_args(u, w)) ==
            "*{" + low + "}*");
    }
    CHECK(rnd::Uuid::nil() < u && u != kId &&
          std::hash<rnd::Uuid>{}(u) != std::hash<rnd::Uuid>{}(kId));
    std::unordered_set<rnd::Uuid> set{u, kId, u};
    CHECK(set.size() == 2);
  }
  { // v4, v7, ULID
    for (int i = 0; i < 100; ++i) {
      const auto u = r.uuid_v4();
      CHECK(u.version() == 4 && (u.bytes[8] & 0xC0) == 0x80 && !u.timestamp());
    }
    using namespace std::chrono;
    const sys_days d2500{year{2500} / 1 / 1};
    const i64 ms2500 =
        duration_cast<milliseconds>(d2500.time_since_epoch()).count();
    const auto stamp = [&](auto time) {
      return r.uuid_v7(time).timestamp()->time_since_epoch().count();
    };
    CHECK(stamp(d2500) == ms2500);
    CHECK(stamp(sys_time<seconds>{d2500}) == ms2500);
    CHECK(stamp(sys_time<microseconds>{d2500}) == ms2500);
    CHECK(stamp(sys_time<nanoseconds>{nanoseconds{1'234'567'891}}) == 1234);
    constexpr i64 top = 0xFFFF'FFFF'FFFF;
    CHECK(stamp(sys_time<seconds>{seconds{i64{1} << 40}}) == top);
    CHECK(stamp(sys_time<seconds>{seconds{-5}}) == 0);
    CHECK(r.ulid(sys_time<milliseconds>{}).to_string().starts_with("0000000000"));
    CHECK(r.ulid(sys_time<seconds>{seconds{-5}}).to_string().starts_with("0000000000"));
    CHECK(r.ulid(sys_time<seconds>{seconds{i64{1} << 40}})
              .to_string().starts_with("7ZZZZZZZZZ"));
    CHECK(r.ulid(sys_time<milliseconds>{milliseconds{32}})
              .to_string().starts_with("0000000010"));
    const auto a = r.ulid(d2500), b = r.ulid(d2500 + days{1}), now = r.ulid();
    const auto a_str = a.to_string();
    CHECK(a_str.size() == 26 && a < b && now < a);
    CHECK(a_str.find_first_not_of("0123456789ABCDEFGHJKMNPQRSTVWXYZ") ==
          std::string::npos);

    rnd::UuidV7Generator gen;
    CHECK(!gen.last_timestamp().has_value());
    const sys_time<milliseconds> t{milliseconds{1'000'000}};
    rnd::Uuid prev = gen(r, t);
    CHECK(gen.last_timestamp() == t);
    for (int i = 0; i < 1000; ++i) {
      const auto next =
          gen(r, t - milliseconds{i % 3}); // the clock may step back
      CHECK(prev < next && next.version() == 7 && next.timestamp() == t);
      prev = next;
    }
    const auto later = gen(r, t + milliseconds{5});
    CHECK(prev < later && later.timestamp() == t + milliseconds{5});
    // a throwing generator leaves the state unchanged
    for (u64 budget : {0u, 1u}) {
      rnd::UuidV7Generator g1;
      Counting ok{};
      const auto first = g1(ok, t);
      auto g2 = g1;
      Counting bad{};
      bad.budget = budget;
      CHECK(throws<std::runtime_error>(
          [&] { (void)g1(bad, t + milliseconds{9}); }));
      Counting x{}, y{};
      const auto n1 = g1(x, t), n2 = g2(y, t);
      CHECK(n1 == n2 && first < n1 && n1.timestamp() == t);
    }
    Const<ones> full;
    rnd::UuidV7Generator edge;
    CHECK(edge(full, sys_time<milliseconds>{milliseconds{top}})
              .timestamp()
              ->time_since_epoch()
              .count() == top);
  }
}

// =================================================================== tables ==
constexpr auto kLoot = rnd::StaticAliasTable<3>::make({70, 25, 5}).value();
static_assert(kLoot.size() == 3);
static_assert([] {
  Const<0> g;
  return rnd::StaticAliasTable<2>::make({0, 1}).value()(g);
}() == 1);
static_assert(rnd::StaticAliasTable<2>::make({0, 0}).error() ==
              Error::zero_total_weight);
static_assert(rnd::StaticAliasTable<2>::make({-1, 2}).error() ==
              Error::invalid_weight);
static_assert(rnd::StaticAliasTable<2>::make({1.7e308, 1.7e308}).has_value());

void test_tables() {
  Rng r{u64{12}};
  const std::vector<double> w{5, 0, 1, 4, 0, 10, 2};
  std::vector<double> p = w;
  for (double &x : p)
    x /= 22;
  {
    const auto alias = rnd::AliasTable::make(w).value();
    const auto index = rnd::WeightedIndex::make(w).value();
    const auto fixed =
        rnd::StaticAliasTable<7>::make({5, 0, 1, 4, 0, 10, 2}).value();
    std::vector<u64> a(7), b(7), c(7);
    for (int i = 0; i < 100000; ++i) {
      ++a[alias(r)];
      ++b[*index(r)];
      ++c[fixed(r)];
    }
    CHI(a, p);
    CHI(b, p);
    CHI(c, p);
    Rng x{u64{2}}, y = x;
    for (int i = 0; i < 100; ++i)
      CHECK(alias(x) == fixed(y));
    CHECK(alias.size() == 7 && index.size() == 7 && index.total() == 22 &&
          index.weight(5) == 10 && index.weight(7) == 0);
    CHECK(rnd::AliasTable::make({1.0, 2.0})->size() == 2 &&
          rnd::WeightedIndex::make({1.0, 2.0})->size() == 2);
    // Fail-fast validation on single-pass input ranges
    {
      std::istringstream bad_alias{"-1 999"};
      CHECK(fails_with(
          rnd::AliasTable::make(std::views::istream<double>(bad_alias)),
          Error::invalid_weight));
      std::string leftover;
      CHECK((bad_alias >> leftover) && leftover == "999");

      std::istringstream bad_dir{"0 999"};
      CHECK(fails_with(r.dirichlet(std::views::istream<double>(bad_dir)),
                       Error::out_of_range));
      CHECK((bad_dir >> leftover) && leftover == "999");

      std::istringstream bad_mult{"-1 999"};
      CHECK(fails_with(r.multinomial(5, std::views::istream<double>(bad_mult)),
                       Error::invalid_weight));
      CHECK((bad_mult >> leftover) && leftover == "999");
    }
    std::list<int> ints{1, 2};
    CHECK(rnd::AliasTable::make(ints) && rnd::WeightedIndex::make(ints));
  }
  CHECK(fails_with(rnd::AliasTable::make(std::vector<double>{}),
                   Error::empty_range));
  CHECK(
      fails_with(rnd::AliasTable::make({0.0, 0.0}), Error::zero_total_weight));
  CHECK(fails_with(rnd::AliasTable::make({1.0, -1.0}), Error::invalid_weight));
  CHECK(fails_with(rnd::AliasTable::make({1.0, INFINITY * 1.0}),
                   Error::invalid_weight));
  {
    const auto big_alias = rnd::AliasTable::make({1e308, 1e308});
    CHECK(big_alias.has_value() && (*big_alias)(r) < 2);
  }
  CHECK(fails_with(rnd::WeightedIndex::make(std::vector<double>{}),
                   Error::empty_range));
  CHECK(
      fails_with(rnd::WeightedIndex::make({1.0, -1.0}), Error::invalid_weight));
  CHECK(
      fails_with(rnd::WeightedIndex::make({NAN * 1.0}), Error::invalid_weight));
  {
    auto big_idx = rnd::WeightedIndex::make({1e308, 1e308});
    CHECK(big_idx.has_value() && (*big_idx)(r).value() < 2);
    CHECK(big_idx->total() == 1e308 + 1e308 || std::isinf(big_idx->total()));
  }
  {
    auto idx = rnd::WeightedIndex::make({0.0, 0.0, 0.0}).value();
    CHECK(fails_with(idx(r), Error::zero_total_weight));
    CHECK(idx.set(2, 3).has_value() && *idx(r) == 2 && idx.total() == 3);
    CHECK(fails_with(idx.set(3, 1), Error::out_of_range) &&
          fails_with(idx.set(0, -1), Error::invalid_weight));
    CHECK(idx.set(0, 1e308).has_value());
    CHECK(idx.set(1, 1e308).has_value() && idx.weight(1) == 1e308 &&
          idx.weight(0) == 1e308);
    CHECK(idx.set(1, 0).has_value());
    CHECK(idx.set(0, 0).has_value() && idx.set(2, 0).has_value() &&
          idx.total() == 0);
    CHECK(idx.set(0, 5e-324).has_value() && idx.set(1, 5e-324).has_value());
    Max top{Const<ones>{}};
    CHECK(*idx(top) == 1);

    auto full = rnd::WeightedIndex::make({1.0, 2.0}).value();
    auto copy = full;
    auto moved = std::move(full);
    CHECK(full.size() == 0 && full.total() == 0 && full.weight(0) == 0);
    CHECK(fails_with(full(r), Error::zero_total_weight) &&
          fails_with(full.set(0, 1), Error::out_of_range));
    CHECK(moved.size() == 2 && copy.total() == 3);
    full = std::move(moved);
    CHECK(moved.size() == 0 && moved.total() == 0 && full.total() == 3);
    moved = copy;
    CHECK(moved.total() == 3);
  }
  {
    auto t = rnd::WeightedTable<std::string>::make(
                 {{"sword", 1}, {"gold", 9}, {"none", 0}})
                 .value();
    CHECK(t.size() == 3 && t.total() == 10 && t.item(1) == "gold" &&
          t.weight(1) == 9);
    CHECK(throws<std::out_of_range>([&] { (void)t.item(3); }));
    std::vector<u64> c(3);
    for (int i = 0; i < 30000; ++i)
      ++c[static_cast<std::size_t>(*t.pick(r) - &t.item(0))];
    CHI(c, {0.1, 0.9, 0.0});
    CHECK(t.pick().has_value());
    const auto *a = *t.take(r);
    const auto *b = *t.take(r);
    CHECK(a != b && *a != "none" && *b != "none");
    CHECK(fails_with(t.take(r), Error::zero_total_weight) &&
          fails_with(t.pick(r), Error::zero_total_weight));
    CHECK(t.set_weight(2, 1).has_value() && **t.pick(r) == "none");
    CHECK(fails_with(t.set_weight(3, 1), Error::out_of_range));
    CHECK(fails_with(rnd::WeightedTable<int>::make({}), Error::empty_range));
  }
}

