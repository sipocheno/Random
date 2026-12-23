#include "test_common.hpp"
using namespace rnd::literals;
constexpr auto kLoot = rnd::StaticAliasTable<3>::make({70, 25, 5}).value();

// ===================================================================== dice ==
static_assert("4d6kh3+2"_dice.count() == 4 && "4d6kh3+2"_dice.keep() == 3 &&
              "4d6kh3+2"_dice.modifier() == 2);
static_assert("4d6kl4"_dice.keep() == 0 && "4d6kl4"_dice.keep_highest());
static_assert("d20"_dice.count() == 1 && "d20"_dice.sides() == 20 &&
              "3d6!-1"_dice.exploding() && "3d6!-1"_dice.modifier() == -1);
static_assert(rnd::DiceSpec::parse("4d6 k h 3").error() == Error::parse_error);
static_assert(rnd::DiceSpec::parse("2d20k\tl1").error() == Error::parse_error);

// ---- review 7
// ------------------------------------------------------------------
template <class F>
constexpr bool pg_accepts =
    requires(std::vector<double> &v, F f) { rnd::parallel_generate(v, 1, f); };
template <class F>
constexpr bool sim_accepts = requires(F f) { rnd::simulate(10, 1, f); };
template <class V, class F>
constexpr bool fill_accepts =
    requires(V &v, F f) { rnd::fill_noise_2d(v, 2, 0.0, 0.0, 1.0, f); };

static void test_review_7() {
  { // 45: the functor is shared by every thread, so it must be callable as
    // const
    const auto ok = [](Rng &r) { return r.normal(); };
    const auto mut = [n = 0](Rng &) mutable { return double(++n); };
    CHECK(pg_accepts<decltype(ok)> && !pg_accepts<decltype(mut)> &&
          !pg_accepts<std::normal_distribution<double>>);
    CHECK(sim_accepts<decltype(ok)> && !sim_accepts<decltype(mut)> &&
          !sim_accepts<std::normal_distribution<double>>);
    const auto noise = [](double x, double y) { return x + y; };
    const auto noise_mut = [n = 0.0](double x, double) mutable {
      return x + (n += 1);
    };
    CHECK(fill_accepts<std::vector<double>, decltype(noise)> &&
          !fill_accepts<std::vector<double>, decltype(noise_mut)>);
    CHECK(!fill_accepts<const std::vector<double>, decltype(noise)> &&
          !fill_accepts<std::vector<double>, int>);
    CHECK(!fill_accepts<std::vector<double>, double (*)(double)>);
  }
  { // 47: DiceOdds built by hand does not overflow
    constexpr i64 lo = std::numeric_limits<i64>::min(),
                  hi = std::numeric_limits<i64>::max();
    rnd::DiceOdds e;
    CHECK(e.highest() == 0 && e.exactly(0) == 0 && e.at_least(0) == 0 &&
          e.at_least(lo) == 0 && e.mean() == 0);
    e.lowest = lo;
    CHECK(e.highest() == lo && e.exactly(lo) == 0 && e.at_least(lo) == 0 &&
          e.at_least(hi) == 0);
    rnd::DiceOdds a{lo, std::vector<double>{1.0}};
    CHECK(a.highest() == lo && a.exactly(lo) == 1 && a.exactly(lo + 1) == 0 &&
          a.exactly(hi) == 0);
    CHECK(a.at_least(lo) == 1 && a.at_least(lo + 1) == 0 &&
          a.at_least(hi) == 0);
    rnd::DiceOdds b{hi, std::vector<double>{0.25, 0.75}};
    CHECK(b.highest() == hi && b.exactly(hi) == 0.25 && b.exactly(lo) == 0);
    rnd::DiceOdds c{hi - 1, std::vector<double>{0.25, 0.75}};
    CHECK(c.highest() == hi && c.exactly(hi) == 0.75 &&
          c.at_least(hi) == 0.75 && c.at_least(lo) == 1);
  }
  { // 48: one-sided dice are constants and cost nothing
    const auto odds = [](std::string_view text) {
      return rnd::DiceExpression::parse(text).value().odds();
    };
    const auto a = odds("1000000d1");
    CHECK(a && a->lowest == 1'000'000 &&
          a->probability == std::vector<double>{1.0});
    const auto b = odds("1d100+500001d1");
    CHECK(b && b->lowest == 500'002 && b->probability.size() == 100 &&
          b->exactly(500'002) == 0.01);
    const auto c = odds("500d1kh499");
    CHECK(c && c->lowest == 499 && c->probability.size() == 1);
    const auto d = odds("1d6-4d1+3");
    CHECK(d && d->lowest == 0 && d->highest() == 5 && d->exactly(-1) == 0 &&
          std::fabs(d->exactly(0) - 1.0 / 6) < 1e-15);
    // The same limit for plain and keep terms: the order of the terms does not
    // decide.
    const auto x = odds("600d4kh79+1d2"), y = odds("1d2+600d4kh79");
    CHECK(x && y && x->lowest == y->lowest &&
          x->probability.size() == y->probability.size());
    CHECK(x && y && std::fabs(x->mean() - y->mean()) < 1e-9);
  }
  { // 49: the total saturates like Rng::dice()
    rnd::Rng<Const<ones>> r{Const<ones>{}};
    std::string up = "1000000d4294967295!", down = "0";
    for (int i = 1; i < 22; ++i)
      up += "+1000000d4294967295!";
    for (int i = 0; i < 22; ++i)
      down += "-1000000d4294967295!";
    CHECK(rnd::DiceExpression::parse(up).value().roll(r) ==
          std::numeric_limits<i64>::max());
    CHECK(rnd::DiceExpression::parse(down).value().roll(r) ==
          std::numeric_limits<i64>::min());
  }
  { // 50: StreamSet::load takes only the canonical length
    rnd::StreamSet s{42};
    (void)s["abc"].next_u64();
    const std::string text = s.save();
    const auto at = text.find(";3:abc");
    CHECK(at != std::string::npos && rnd::StreamSet::load(text));
    for (const char *length : {"03", "0003", "00"}) {
      std::string bad = text;
      bad.replace(at + 1, 1, length);
      CHECK(!rnd::StreamSet::load(bad));
    }
    std::string huge = text;
    huge.replace(at + 1, 1, std::string(40, '9'));
    CHECK(!rnd::StreamSet::load(huge));
  }
}

// ---- review 8
// ------------------------------------------------------------------
struct Flaky { // throws from every copy, move and assignment while armed
  int v;
  static inline bool armed = false;
  Flaky(int x) : v{x} {}
  Flaky(const Flaky &o) : v{o.v} {
    if (armed)
      throw std::runtime_error{"copy"};
  }
  Flaky(Flaky &&o) : v{o.v} {
    if (armed)
      throw std::runtime_error{"move"};
  }
  Flaky &operator=(const Flaky &o) {
    if (armed)
      throw std::runtime_error{"assign"};
    v = o.v;
    return *this;
  }
  Flaky &operator=(Flaky &&o) {
    if (armed)
      throw std::runtime_error{"assign"};
    v = o.v;
    return *this;
  }
};
struct ConstItem {
  const int v;
};

static std::set<int> flaky_values(const rnd::Reservoir<Flaky> &res) {
  std::set<int> out;
  for (const Flaky &f : res.items())
    out.insert(f.v);
  return out;
}

static void test_review_8() {
  { // 51: too many variables is out_of_range even if the sizes agree
    const std::vector<double> mean(4097, 0.0), cov(4097ull * 4097ull, 0.0);
    CHECK(fails_with(rnd::dist::MultivariateNormal::make(mean, cov),
                     Error::out_of_range));
  }
  { // 52: a throwing item leaves the reservoir as it was (weights far apart:
    // the keys are ordered)
    Rng g{u64{5}};
    const auto flaky_add = [&](rnd::Reservoir<Flaky> &res, int v,
                               double weight) {
      Flaky::armed = true;
      const bool threw = throws<std::runtime_error>(
          [&] { (void)res.add(g, Flaky{v}, weight); });
      Flaky::armed = false;
      return threw;
    };
    { // while filling: a failed add must not leave an entry for an item that is
      // not there
      rnd::Reservoir<Flaky> res{3};
      CHECK(flaky_add(res, 9, 1e-300) && res.size() == 0);
      for (const auto &[v, w] :
           {std::pair{1, 1.0}, {2, 1e-100}, {3, 1e-200}, {5, 1e300}})
        (void)res.add(g, Flaky{v}, w);
      CHECK(flaky_values(res) ==
            std::set<int>({1, 2, 5})); // the worst of 1, 2, 3 is replaced
    }
    { // when full: a failed replacement keeps the order of the heap
      rnd::Reservoir<Flaky> res{3};
      for (const auto &[v, w] : {std::pair{1, 1e-200}, {2, 1e-100}, {3, 1.0}})
        (void)res.add(g, Flaky{v}, w);
      CHECK(flaky_add(res, 4, 1e300) &&
            flaky_values(res) == std::set<int>({1, 2, 3}));
      (void)res.add(g, Flaky{5}, 1e300);
      CHECK(flaky_values(res) == std::set<int>({2, 3, 5}));
    }
  }
  { // 53: coordinates outside the noise domain of F (float: 2^21), also before
    // the cast to double
    const auto zero = std::array<float, 2>{0.f, 0.f};
    CHECK(rnd::curl_noise_2d(1e7f, 0.3f) == zero &&
          rnd::curl_noise_2d(0.3f, -1e7f) == zero &&
          rnd::perlin_noise_2d(1e7f, 0.3f) == 0);
    // const auto big = rnd::curl_noise_2d(1e400L, 0.3L);
    // CHECK(big[0] == 0 && big[1] == 0);
    CHECK(std::isnan(
        rnd::curl_noise_2d(0.3f, std::numeric_limits<float>::quiet_NaN())[1]));
    const auto inside = rnd::curl_noise_2d(100.3f, 0.3f);
    CHECK(inside[0] != 0 || inside[1] != 0);
  }
  { // 54: invalid coordinates are not a ridge; octaves outside the domain are
    // left out
    const double inf = std::numeric_limits<double>::infinity();
    CHECK(rnd::ridged_noise_2d(inf, 0.0) == 0 &&
          rnd::ridged_noise_2d(0.0, -1e300) == 0);
    CHECK(std::isnan(
        rnd::ridged_noise_2d(std::numeric_limits<double>::quiet_NaN(), 0.0)));
    const float a = rnd::ridged_noise_2d(
        1e6f, 0.3f, 1, 2); // octave 2 is at 2e6, octave 3 beyond 2^21
    CHECK(a > 0 && a < 1 && rnd::ridged_noise_2d(1e6f, 0.3f, 1, 3) == a &&
          rnd::ridged_noise_2d(1e6f, 0.3f, 1, 32) == a);
  }
  { // 55: a mesh far below 1e-77 has an area (the squares of the cross product
    // underflow)
    for (const double side : {1e-80, 1e-82, 1e-100}) {
      const auto mesh = rnd::MeshSampler::make(
          std::vector<rnd::MeshSampler::Point>{
              {0, 0, 0}, {side, 0, 0}, {0, side, 0}},
          std::vector<rnd::MeshSampler::Triangle>{{0, 1, 2}});
      CHECK(mesh && std::fabs(mesh->area() / (0.5 * side * side) - 1) < 1e-12);
      if (!mesh)
        continue;
      Rng a{u64{1}};
      const auto hit = (*mesh)(a);
      CHECK(hit.triangle == 0 && hit.position[0] >= 0 && hit.position[1] >= 0 &&
            hit.position[0] + hit.position[1] <= side * (1 + 1e-12));
    }
  }
  { // 56: a bag of items that cannot be swapped; a throwing copy does not lose
    // an item
    auto fixed =
        rnd::ShuffleBag<ConstItem>::make({ConstItem{1}, ConstItem{2}}).value();
    Rng r{u64{3}};
    const int first = fixed.next(r).v, second = fixed.next(r).v;
    CHECK(first + second == 3 && fixed.remaining() == 0);

    std::vector<Flaky> items;
    for (const int v : {1, 2, 3})
      items.emplace_back(v);
    auto bag = rnd::ShuffleBag<Flaky>::make(std::move(items)).value();
    Flaky::armed = true;
    const bool threw = throws<std::runtime_error>([&] { (void)bag.next(r); });
    Flaky::armed = false;
    CHECK(threw && bag.remaining() == 3);
    std::set<int> dealt;
    for (int i = 0; i < 3; ++i)
      dealt.insert(bag.next(r).v);
    CHECK(dealt == std::set<int>({1, 2, 3}));
  }
}

// ---- review, block 1
// ---------------------------------------------------------
struct WordEngine { // a minimal engine with a given state type
  using result_type = u64;
  static constexpr u64 min() { return 0; }
  static constexpr u64 max() { return ones; }
  u64 operator()() { return 4; }
};
template <class State> struct StatefulEngine : WordEngine {
  using state_type = State;
  State get_state() const { return {}; }
  std::expected<void, Error> set_state(const State &) { return {}; }
};
template <class E>
constexpr bool can_save = requires(rnd::Rng<E> &r) {
  r.save();
  r.load(std::string_view{});
};

static void test_review_b1() {
  { // 1.1: bit_exact() notices flushed subnormals
    CHECK(rnd::math::bit_exact());
#if defined(__SSE2__)
    const unsigned old = _mm_getcsr();
    for (const unsigned flags : {0x8000u, 0x0040u}) { // FTZ, DAZ
      _mm_setcsr(old | flags);
      const bool exact = rnd::math::bit_exact();
      _mm_setcsr(old);
      CHECK(!exact);
    }
    CHECK(rnd::math::bit_exact());
#endif
  }
  { // 1.4: a word state must be writable and default-constructible
    CHECK(can_save<StatefulEngine<u64>> &&
          can_save<StatefulEngine<std::array<u32, 4>>>);
    CHECK(!can_save<StatefulEngine<const u64>> &&
          !can_save<StatefulEngine<std::array<const u64, 2>>>);
    CHECK(!can_save<StatefulEngine<bool>> &&
          !can_save<StatefulEngine<const bool>> &&
          !can_save<StatefulEngine<char8_t>>);
    CHECK(!can_save<StatefulEngine<const char32_t>> &&
          !can_save<StatefulEngine<std::array<char16_t, 2>>>);
  }
}

// ---- review, block 3
// ---------------------------------------------------------
static void test_review_b3() {
  using namespace std::chrono;
  { // 3.1: any duration type is clamped to [1970, 2^48 ms) without overflowing
    Rng r{u64{1}};
    constexpr i64 top = 0xFFFF'FFFF'FFFF;
    const auto v7 = [&](auto time) {
      return r.uuid_v7(time).timestamp()->time_since_epoch().count();
    };
    const auto ulid = [&](auto time) { return r.ulid(time).to_string().substr(0, 10); };
    CHECK(v7(sys_time<seconds>{seconds::max()}) == top &&
          ulid(sys_time<seconds>{seconds::max()}) == "7ZZZZZZZZZ");
    CHECK(v7(sys_time<seconds>{seconds::min()}) == 0 &&
          ulid(sys_time<seconds>{seconds::min()}) == "0000000000");
    CHECK(v7(sys_time<years>{years{300'000'000}}) == top &&
          ulid(sys_time<years>{years{300'000'000}}) == "7ZZZZZZZZZ");
    using Big = duration<u64, std::milli>;
    CHECK(v7(sys_time<Big>{Big{u64{1} << 63}}) == top &&
          ulid(sys_time<Big>{Big{ones}}) == "7ZZZZZZZZZ");
    using Fp = duration<double>;
    const double inf = std::numeric_limits<double>::infinity();
    CHECK(v7(sys_time<Fp>{Fp{1e30}}) == top &&
          v7(sys_time<Fp>{Fp{inf}}) == top &&
          ulid(sys_time<Fp>{Fp{1e30}}) == "7ZZZZZZZZZ");
    CHECK(v7(sys_time<Fp>{Fp{-1e30}}) == 0 && v7(sys_time<Fp>{Fp{-inf}}) == 0 &&
          ulid(sys_time<Fp>{Fp{-1e30}}) == "0000000000");
    CHECK(v7(sys_time<Fp>{Fp{std::numeric_limits<double>::quiet_NaN()}}) == 0);
    CHECK(v7(sys_time<Fp>{Fp{1700000000.5}}) == 1'700'000'000'500);
    // rounded down, also for ticks that are not whole milliseconds
    CHECK(v7(sys_time<microseconds>{microseconds{1999}}) == 1 &&
          v7(sys_time<microseconds>{microseconds{-1}}) == 0);
    CHECK(v7(sys_time<nanoseconds>{nanoseconds{1'234'567'890}}) == 1234 &&
          ulid(sys_time<nanoseconds>{nanoseconds{32'000'000}}) == "0000000010");
    CHECK(v7(sys_time<duration<i64, std::ratio<1, 3>>>{
              duration<i64, std::ratio<1, 3>>{10}}) == 3333);
    CHECK(v7(sys_time<duration<i64, std::ratio<1, 3>>>{
              duration<i64, std::ratio<1, 3>>{i64{1} << 62}}) == top);
    // the product ticks * num needs more than 64 bits, the quotient does not
    using Odd = duration<u64, std::ratio<7, 3'000'000'000'000'000>>;
    CHECK(v7(sys_time<Odd>{Odd{ones}}) == 43'042'402);
    CHECK(v7(sys_time<Odd>{Odd{u64{3'000'000'000'000} / 7 * 7 + 6}}) == 7);
  }
  { // 3.2: an infinite coordinate is not turned into NaN by lacunarity 0
    const double inf = std::numeric_limits<double>::infinity();
    const auto perlin3 = [](double a, double b, double c, u64 s) {
      return rnd::perlin_noise_3d(a, b, c, s);
    };
    for (const double bad : {inf, -inf}) {
      CHECK(rnd::fractal_noise_2d(bad, 0.5, 0, 4, 0.5, 0.0) == 0 &&
            rnd::fractal_noise_2d(0.5, bad, 0, 4, 0.5, 0.0) == 0);
      CHECK(rnd::fractal_noise_3d(bad, 0.5, 0.5, perlin3, 0, 4, 0.5, 0.0) == 0);
      CHECK(rnd::fractal_noise_3d(0.5, 0.5, bad, perlin3, 0, 4, 0.5, 0.0) == 0);
    }
    const double nan = std::numeric_limits<double>::quiet_NaN();
    CHECK(std::isnan(rnd::fractal_noise_2d(nan, 0.5, 0, 4, 0.5, 0.0)) &&
          std::isnan(rnd::fractal_noise_2d(0.5, nan, 0, 4)));
  }
}

// ---- review, block 4
// ---------------------------------------------------------
constexpr int block4_draw() {
  Rng r{u64{3}};
  return static_cast<int>(r(kLoot));
}
constexpr bool block4_derive() {
  Rng r{u64{3}};
  auto a = r.split();
  auto b = r.stream("x");
  return a.next_u64() != b.next_u64();
}
static_assert(block4_draw() >= 0 &&
              block4_derive()); // 4.2: rng(table), split() and stream() in
                                // constant evaluation

static void test_review_b4() {
  { // 4.3: weights missing for some items is a size mismatch, for one pass and
    // many alike
    Rng r{u64{1}};
    const std::array items{1, 2};
    const std::vector<double> none, one{1.0};
    std::istringstream in{""}, in1{"1"};
    CHECK(fails_with(r.weighted_choice(items, none), Error::size_mismatch));
    CHECK(fails_with(r.weighted_choice(items, std::views::istream<double>(in)),
                     Error::size_mismatch));
    CHECK(fails_with(r.weighted_sample(items, none, 1), Error::size_mismatch));
    CHECK(fails_with(r.weighted_choice(items, one), Error::size_mismatch));
    CHECK(fails_with(r.weighted_choice(items, std::views::istream<double>(in1)),
                     Error::size_mismatch));
    const std::vector<int> nothing;
    CHECK(fails_with(r.weighted_choice(nothing, one), Error::size_mismatch));
    CHECK(fails_with(r.weighted_choice(nothing, none), Error::empty_range));
    CHECK(
        fails_with(r.weighted_choice(nothing, std::views::istream<double>(in)),
                   Error::empty_range));
  }
  { // 4.1: the reservoir counter is 64 bits; random-access sample uses O(k)
    // fast path while sample_into uses reservoir sampling
    Rng a{u64{9}}, b{u64{9}};
    const auto s = a.sample(std::views::iota(0, 100), 7);
    std::vector<int> into(7);
    const std::size_t written = b.sample_into(std::views::iota(0, 100), into);
    CHECK(s.size() == 7 && written == 7);
    auto sorted_s = s;
    std::ranges::sort(sorted_s);
    CHECK(std::ranges::adjacent_find(sorted_s) == sorted_s.end() &&
          sorted_s.front() >= 0 && sorted_s.back() < 100);
    auto sorted_i = into;
    std::ranges::sort(sorted_i);
    CHECK(std::ranges::adjacent_find(sorted_i) == sorted_i.end() &&
          sorted_i.front() >= 0 && sorted_i.back() < 100);
    // For a non-random-access range, sample and sample_into still match.
    auto make_in = [] {
      return std::istringstream{"0 1 2 3 4 5 6 7 8 9 10 11 12 13 14"};
    };
    auto in1 = make_in(), in2 = make_in();
    Rng c{u64{11}}, d{u64{11}};
    const auto si = c.sample(std::views::istream<int>(in1), 5);
    std::vector<int> ii(5);
    CHECK(d.sample_into(std::views::istream<int>(in2), ii) == 5 && si == ii);
    CHECK(a.sample(std::views::iota(0, 3), 10).size() == 3 &&
          a.sample(std::views::iota(0, 3), 0).empty());
  }
}

// ---- review, block 5
// ---------------------------------------------------------
static void test_review_b5() {
  { // 5.2: triangular() stays in [lo, hi] when hi - lo is rounded (draws 0 and
    // the largest value)
    Zero low{Const<0>{}};
    Max high{Const<ones>{}};
    struct Case {
      double lo, mode, hi;
    };
    for (const Case c :
         {Case{1.0, 1.0, 1e20}, Case{1e-20, 1e-20, 1.0},
          Case{-0x1.8p-53, -0x1.8p-53, 1.0}, Case{0, 0, 1}, Case{0, 1, 1},
          Case{-1e20, 1.0, 1.0}, Case{-1.0, 1e20, 1e20}}) {
      const double a = *low.triangular(c.lo, c.mode, c.hi),
                   b = *high.triangular(c.lo, c.mode, c.hi);
      CHECK(a >= c.lo && a <= c.hi && b >= c.lo && b <= c.hi);
    }
    CHECK(*low.triangular(1.0, 1.0, 1e20) == 1.0 &&
          *low.triangular(1e-20, 1e-20, 1.0) == 1e-20);
  }
}

void test_dice() {
  for (auto ok :
       {"2 d 6", " 2d6 + 3 ", "D6", "2D20KH1", "2d20kl", "\t4d6!kh3-2"})
    CHECK(rnd::DiceSpec::parse(ok).has_value());
  for (auto bad : {"", "d", "2d", "6", "2d6+", "2d6x", "2d6*2", "4d6 k h 3",
                   "2d20k\tl1", "2d6k3", "-1d6", "2d6+3 4"})
    CHECK(fails_with(rnd::DiceSpec::parse(bad), Error::parse_error));
  for (auto bad : {"0d6", "2d0", "1000001d6", "2d1!", "2d6kh0", "2d6kh3",
                   "99999999999d6", "d6+99999999999"})
    CHECK(fails_with(rnd::DiceSpec::parse(bad), Error::out_of_range));
  CHECK(rnd::DiceSpec::parse("2d20kl")->keep() == 1 &&
        !rnd::DiceSpec::parse("2d20kl")->keep_highest());
  for (std::string_view text :
       {"3d6", "d20", "4d6!kh3+2", "2d20kl-5", "10d8+0", "4d6kh4"}) {
    const auto spec = rnd::DiceSpec::parse(text).value();
    const auto formatted = std::format("{}", spec);
    CHECK(formatted == spec.to_string());
    const auto reparsed = rnd::DiceSpec::parse(formatted).value();
    CHECK(reparsed.count() == spec.count() &&
          reparsed.sides() == spec.sides() &&
          reparsed.keep() == spec.keep() &&
          reparsed.keep_highest() == spec.keep_highest() &&
          reparsed.exploding() == spec.exploding() &&
          reparsed.modifier() == spec.modifier());
  }

  Rng r{u64{13}};
  {
    rnd::Rng<Counting> g{Counting{}};
    CHECK(g.dice(7, 1) == 7 && g.dice(7, 0) == 0 && g.dice(0, 6) == 0 &&
          g.dice_approx(100, 1) == 100);
    CHECK(g.engine().calls == 0);
    Max top{Const<ones>{}};
    CHECK(top.dice(3, 0xffffffffu) == 3 * i64{0xffffffff});
  }
  MOMENTS([&] { return r.dice(3, 6); }, 10.5, 3 * 35.0 / 12);
  MOMENTS([&] { return r.dice_approx(100, 6); }, 350, 100 * 35.0 / 12);
  CHECK(r.dice_approx(1'000'000, 6) > 3'400'000);
  for (int i = 0; i < 2000; ++i) {
    const i64 a = r.dice_approx(21, 2), b = *r.roll("4d6!"),
              c = r.roll("2d6+3"_dice);
    CHECK(a >= 21 && a <= 42 && b >= 4 && b <= 4 * 6 * 101 && c >= 5 &&
          c <= 15);
  }
  {
    Rng a{u64{1}}, b = a, c = a;
    CHECK(*a.roll("5d6") == b.dice(5, 6) && a == b);
    CHECK(*a.roll("100d6+1", 10) == b.dice_approx(100, 6) + 1 && a == b);
    CHECK(fails_with(c.roll("junk"), Error::parse_error) && c == Rng{u64{1}});
    Max top{Const<ones>{}};
    CHECK(*top.roll("2d6!") == 2 * 101 * 6);
  }
  // exact odds against brute force
  for (auto [text, n, keep, high, sides, mod] :
       {std::tuple{"3d6", 3, 3, true, 6, 0},
        {"4d6kh3+2", 4, 3, true, 6, 2},
        {"4d6kl1-1", 4, 1, false, 6, -1},
        {"5d4kl3", 5, 3, false, 4, 0},
        {"2d20kh1", 2, 1, true, 20, 0}}) {
    std::map<i64, double> exact;
    const int total = static_cast<int>(std::pow(sides, n));
    for (int code = 0; code < total; ++code) {
      std::vector<int> d;
      for (int i = 0, c = code; i < n; ++i, c /= sides)
        d.push_back(c % sides + 1);
      std::ranges::sort(d);
      if (high)
        std::ranges::reverse(d);
      exact[std::accumulate(d.begin(), d.begin() + keep, i64{mod})] +=
          1.0 / total;
    }
    const auto e = rnd::DiceExpression::parse(text).value();
    const auto odds = e.odds().value();
    CHECK(odds.lowest == exact.begin()->first &&
          odds.highest() == exact.rbegin()->first);
    double mean = 0, tail = 0;
    for (auto it = exact.rbegin(); it != exact.rend(); ++it) {
      tail += it->second;
      mean += static_cast<double>(it->first) * it->second;
      CHECK(std::fabs(odds.exactly(it->first) - it->second) < 1e-12);
      CHECK(std::fabs(odds.at_least(it->first) - tail) < 1e-12);
    }
    CHECK(std::fabs(odds.mean() - mean) < 1e-9);
    CHECK(odds.exactly(odds.lowest - 1) == 0 &&
          odds.exactly(odds.highest() + 1) == 0);
    CHECK(odds.at_least(odds.lowest - 100) > 1 - 1e-12 &&
          odds.at_least(odds.highest() + 1) == 0);
    std::vector<u64> c(odds.probability.size());
    for (int i = 0; i < 50000; ++i)
      ++c[static_cast<std::size_t>(e.roll(r) - odds.lowest)];
    CHI(c, odds.probability);
  }
  {
    const auto e =
        rnd::DiceExpression::parse("2d6 + 1d8 - 1d4 + 3 - 1").value();
    const auto o = e.odds().value();
    CHECK(o.lowest == 1 && o.highest() == 21 &&
          std::fabs(o.mean() - (7 + 4.5 - 2.5 + 2)) < 1e-9);
    rnd::DiceOdds a = o, b = std::move(a), c;
    c = b;
    CHECK(c.lowest == 1 && c.probability == o.probability);
    rnd::seed(u64{1});
    const i64 v = e.roll();
    CHECK(v >= 1 && v <= 21);
    CHECK(rnd::DiceExpression::parse("5")->odds()->exactly(5) == 1);
    for (auto bad : {"", "+", "-", "2d6+", "2x", "1d6++1"})
      CHECK(!rnd::DiceExpression::parse(bad));
    CHECK(fails_with(rnd::DiceExpression::parse("1000000001"),
                     Error::out_of_range));
    std::string long_text = "1";
    for (int i = 0; i < 31; ++i)
      long_text += "+1";
    CHECK(rnd::DiceExpression::parse(long_text).has_value());
    CHECK(fails_with(rnd::DiceExpression::parse(long_text + "+1"),
                     Error::out_of_range));
    for (auto big : {"2d6!", "1d100001", "1000000d6", "1001d6kh2"})
      CHECK(fails_with(rnd::DiceExpression::parse(big)->odds(),
                       Error::out_of_range));
  }
  test_review_7();
  test_review_8();
  test_review_b1();
  test_review_b3();
  test_review_b4();
  test_review_b5();
}

