#include <version>
import std;
import Random;

using namespace rnd::literals;

static int failures = 0;

// An "engine" that always returns the same word, to probe single quantiles.
struct Fixed {
  using result_type = std::uint64_t;
  static constexpr result_type min() { return 0; }
  static constexpr result_type max() { return ~result_type{0}; }
  std::uint64_t value = 0;
  result_type operator()() { return value; }
};
static void check(bool ok, std::string_view what) {
  if (!ok) {
    ++failures;
    std::println("FAIL: {}", what);
  }
}

int main() {
  // Reported bug 1: string() must return exactly `length` characters.
  rnd::Rng<> rng{42};
  for (std::size_t n = 0; n < 200; ++n)
    check(rng.string(n).size() == n, "string length");

  // Reported bug 2: specializations are visible to importers.
  const auto id = rng.uuid_v4();
  check(std::format("{}", id).size() == 36 &&
            std::format("{:XB}", id).size() == 38,
        "uuid format");
  check(std::format("{}", rnd::Error::empty_range) == "empty range",
        "error format");
  check(std::unordered_set<rnd::Uuid>{id}.contains(id), "uuid hash");

  // 3: all normal APIs produce one sequence and leave the same state.
  rnd::Rng<> a{7}, b{7}, c{7}, d{7};
  std::array<double, 3> single{a.normal(), a.normal(), a.normal()}, filled{};
  b.fill_normals(filled, 0.0, 1.0);
  std::vector<double> streamed;
  for (double x : c.normals() | std::views::take(3))
    streamed.push_back(x);
  const auto pair = d.normal_pair();
  check(single == filled && std::ranges::equal(single, streamed),
        "normal sequences");
  check(pair[0] == single[0] && pair[1] == single[1], "normal_pair");
  check(a == b && a == c, "normal state");

  // 4: the caller of seed_all_threads gets stream 0 while others are drawing.
  for (std::uint64_t round = 0; round < 200; ++round) {
    std::atomic<bool> stop{false};
    std::jthread other{[&] {
      while (!stop)
        (void)rnd::coin();
    }};
    rnd::seed_all_threads(round);
    const bool same = rnd::global() == rnd::Rng<>{rnd::stream_seed(round, 0)};
    stop = true;
    check(same, "stream 0");
  }

  // normal() against reference quantiles from Python's statistics.NormalDist.
  for (const auto &[word, expected] :
       std::initializer_list<std::pair<std::uint64_t, double>>{
           {0ull, -8.209536151601386},
           {1048576ull, -7.423681509652283},
           {1152921504606846976ull, -1.5341205443525452},
           {4611686018427387904ull, -0.6744897501960814},
           {13835058055282163712ull, 0.6744897501960821},
           {18446744073709551615ull, 8.209536151601386},
           {505679007744ull, -5.434904370634175}}) {
    rnd::Rng<Fixed> fixed{Fixed{word}};
    check(std::abs(fixed.normal() - expected) < 1e-12, "normal quantile");
  }

  // Statistics of the distributions.
  constexpr int N = 400'000;
  const auto moments = [](auto draw) {
    double s = 0, q = 0;
    for (int i = 0; i < N; ++i) {
      const double x = draw();
      s += x;
      q += x * x;
    }
    return std::pair{s / N, q / N - (s / N) * (s / N)};
  };
  const auto near = [&](auto m, double mean, double var,
                        std::string_view name) {
    check(std::abs(m.first - mean) < 0.03 * (1 + std::abs(mean)) &&
              std::abs(m.second - var) < 0.04 * (1 + var),
          name);
  };
  near(moments([&] { return rng.normal(); }), 0, 1, "normal");
  near(moments([&] { return rng.gamma(0.5, 2).value(); }), 1, 2, "gamma<1");
  near(moments([&] { return rng.gamma(4, 1).value(); }), 4, 4, "gamma>1");
  near(moments([&] { return rng.beta(2, 3).value(); }), 0.4, 0.04, "beta");
  near(moments([&] { return rng.triangular(0, 1, 5).value(); }), 2, 21.0 / 18,
       "triangular");
  near(
      moments([&] { return static_cast<double>(rng.geometric(0.25).value()); }),
      3, 12, "geometric");
  near(moments([&] { return std::log(rng.log_normal(1.0, 0.5)); }), 1, 0.25,
       "log_normal");
  for (int i = 0; i < 1000; ++i) {
    const double tiny = rng.beta(1e-4, 1e-4).value();
    check(tiny >= 0 && tiny <= 1, "beta tiny shapes");
    const auto [x, y, z] = rng.in_ball(2.0);
    check(x * x + y * y + z * z <= 4.0 + 1e-9, "in_ball");
    const auto q = rng.rotation();
    check(std::abs(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3] - 1) <
              1e-9,
          "rotation");
    const auto p = rng.password(4).value();
    check(p.find_first_of(rnd::charset::lower) != p.npos &&
              p.find_first_of(rnd::charset::upper) != p.npos &&
              p.find_first_of(rnd::charset::digits) != p.npos &&
              p.find_first_of(rnd::charset::symbols) != p.npos,
          "password classes");
  }
  check(!rng.gamma(0).has_value() && !rng.geometric(0).has_value() &&
            !rng.password(3).has_value() &&
            !rng.triangular(2, 1, 3).has_value(),
        "invalid parameters");

  const std::vector items{'a', 'b', 'c'};
  const std::vector weights{1.0, 0.0, 3.0};
  int c_first = 0;
  for (int i = 0; i < 20'000; ++i) {
    const auto s = rng.weighted_sample(items, weights, 3).value();
    check(s.size() == 2 && !std::ranges::contains(s, 'b'),
          "weighted_sample zero weight");
    c_first += s[0] == 'c';
  }
  check(std::abs(c_first / 20'000.0 - 0.75) < 0.02,
        "weighted_sample frequency");
  check(rnd::secure().password(20).has_value() && rnd::beta(1, 1).has_value(),
        "free functions");

  // Parts moved between partitions still work.
  check(rnd::roll("4d6kh3+1").has_value(), "roll");
  check(rng.distinct(1, 10, 10).size() == 10, "distinct");
  auto bag = rnd::ShuffleBag<int>::make({1, 2, 3}).value();
  check(bag.next() + bag.next() + bag.next() == 6, "bag");
  auto chain = rnd::MarkovChain::make({{0, 1}, {1, 0}}).value();
  check(chain.next() == 1, "markov");
  check(std::abs(rnd::fractal_noise_2d(0.3, 0.7, std::uint64_t{1})) <= 1.0,
        "noise");
  check((std::views::iota(0, 10) | rnd::sampled(3)).size() == 3, "adaptor");
  static_assert(rnd::seed_from("x") != 0);

  // Dice literal: parsed at compile time, same results as the string form.
  constexpr auto spec = "4d6kh3+2"_dice;
  static_assert(spec.count() == 4 && spec.sides() == 6 && spec.keep() == 3 &&
                spec.modifier() == 2);
  rnd::Rng<> r1{5}, r2{5};
  for (int i = 0; i < 100; ++i)
    check(r1.roll(spec) == r2.roll("4d6kh3+2").value(), "dice literal");
  check(r1.roll("d").error() == rnd::Error::parse_error, "dice parse error");
  check(r1.roll("99999999999d6").error() == rnd::Error::out_of_range,
        "dice overflow");

  // Allocation-free strings.
  rnd::Rng<> s1{6}, s2{6};
  std::array<char, 40> buffer{};
  s1.hex_into(buffer);
  check(std::string_view{buffer.data(), buffer.size()} == s2.hex(20),
        "hex_into");
  check(!s1.string_into(buffer, "").has_value(), "string_into empty alphabet");
  static_assert([] {
    rnd::Rng<> g{1};
    std::array<char, 8> out{};
    g.hex_into(out);
    return out[7] != 0;
  }());

  // StaticAliasTable matches AliasTable draw for draw.
  constexpr auto fixed_table =
      rnd::StaticAliasTable<5>::make({70, 25, 0, 4, 1}).value();
  const auto heap_table =
      rnd::AliasTable::make(std::array{70.0, 25.0, 0.0, 4.0, 1.0}).value();
  rnd::Rng<> t1{8}, t2{8};
  for (int i = 0; i < 100'000; ++i) {
    const auto x = fixed_table(t1);
    check(x == heap_table(t2) && x != 2, "static alias table");
  }
  check(!rnd::StaticAliasTable<2>::make({0, 0}).has_value(),
        "static alias zero");

  // ChaCha8: the run-time SIMD path equals the compile-time scalar path.
  static constexpr auto reference = [] {
    rnd::ChaCha8 engine{std::uint64_t{123}};
    std::array<std::uint32_t, 64> words{};
    for (auto &w : words)
      w = engine();
    return words;
  }();
  rnd::ChaCha8 engine{std::uint64_t{123}};
  for (const auto expected : reference)
    check(engine() == expected, "chacha8 simd");

  // Noise: NaN propagates; the table version is bounded and tiles with period
  // 256.
  const double nan = std::numeric_limits<double>::quiet_NaN();
  check(std::isnan(rnd::perlin_noise_2d(nan, 1.0)) &&
            std::isnan(rnd::simplex_noise_3d(1.0, nan, 1.0)),
        "nan noise");
  check(rnd::perlin_noise_2d(0x1p60, 0.5) == 0.0, "huge noise");
  constexpr rnd::PerlinTable table{9};
  for (int i = 0; i < 10'000; ++i) {
    const double x = i * 0.0625 - 300, y = i * 0.03125, z = 0.5;
    const double v = table.noise_2d(x, y), w = table.noise_3d(x, y, z);
    check(std::abs(v) <= 1 && std::abs(w) <= 1, "table range");
    check(v == table.noise_2d(x + 256, y) && w == table.noise_3d(x, y + 256, z),
          "table period");
  }

#ifdef __cpp_lib_mdspan
  std::array<double, 12> cells{};
  rng.fill(std::mdspan<double, std::extents<std::size_t, 3, 4>>{cells.data()},
           1.0, 2.0);
  check(std::ranges::all_of(cells, [](double v) { return v >= 1 && v < 2; }),
        "mdspan");
#endif

  // SecureRng is move-only; ordinary generators stay copyable.
  static_assert(!std::is_copy_constructible_v<rnd::SecureRng> &&
                !std::is_copy_assignable_v<rnd::SecureRng>);
  static_assert(std::movable<rnd::SecureRng> && std::copyable<rnd::Rng<>>);
  rnd::SecureRng parent;
  auto child = parent.split();
  check(child.string(32) != parent.string(32), "secure split");

  // save()/load() for every built-in non-secure engine.
  const auto round_trip = [](auto g, std::string_view name) {
    (void)g.next_u64();
    const std::string saved = g.save();
    const auto expected = g.next_u64();
    decltype(g) other{std::uint64_t{999}};
    check(other.load(saved).has_value() && other.next_u64() == expected, name);
    const auto before = other;
    check(!other.load("zz").has_value() &&
              !other.load(saved + "0").has_value() && other == before,
          name);
  };
  round_trip(rnd::Rng<>{1}, "save xoshiro");
  round_trip(rnd::Rng<rnd::Pcg32>{1}, "save pcg");
  round_trip(rnd::Rng<rnd::SplitMix64>{1}, "save splitmix");

  // UUID v7 time.
  const std::chrono::sys_time<std::chrono::milliseconds> when{
      std::chrono::milliseconds{1'700'000'000'123}};
  check(rng.uuid_v7(when).timestamp() == when && !rng.uuid_v4().timestamp(),
        "uuid timestamp");

  // Dynamic weights.
  auto dyn =
      rnd::DynamicWeightedIndex::make(std::array{1.0, 0.0, 3.0, 0.0, 0.0})
          .value();
  const auto frequencies = [&] {
    std::array<double, 5> f{};
    for (int i = 0; i < 100'000; ++i)
      f[dyn(rng).value()] += 1e-5;
    return f;
  };
  auto f = frequencies();
  check(std::abs(f[0] - 0.25) < 0.01 && std::abs(f[2] - 0.75) < 0.01 &&
            f[1] == 0 && f[3] == 0,
        "dynamic");
  check(dyn.set(2, 0).has_value() && dyn.set(4, 1).has_value(), "dynamic set");
  f = frequencies();
  check(std::abs(f[0] - 0.5) < 0.01 && std::abs(f[4] - 0.5) < 0.01 && f[2] == 0,
        "dynamic updated");
  check(dyn.set(0, 0).has_value() && dyn.set(4, 0).has_value() &&
            !dyn(rng).has_value(),
        "dynamic empty");
  check(!dyn.set(9, 1).has_value() && !dyn.set(0, -1).has_value(),
        "dynamic errors");

  // Poisson: mean and variance on both algorithms and at the switch point.
  for (const double mean : {0.5, 4.0, 29.9, 30.0, 200.0, 1e6})
    near(
        moments([&] { return static_cast<double>(rng.poisson(mean).value()); }),
        mean, mean, "poisson");
  check(rng.poisson(0).value() == 0 && !rng.poisson(-1).has_value(),
        "poisson edge");

  // Poisson disk: bounds and minimum distance.
  const auto points = rng.poisson_disk(50, 30, 2).value();
  check(points.size() > 200, "disk density");
  for (std::size_t i = 0; i < points.size(); ++i) {
    check(points[i][0] >= 0 && points[i][0] < 50 && points[i][1] >= 0 &&
              points[i][1] < 30,
          "disk bounds");
    for (std::size_t j = i + 1; j < points.size(); ++j)
      check(std::hypot(points[i][0] - points[j][0],
                       points[i][1] - points[j][1]) >= 2 - 1e-9,
            "disk distance");
  }
  check(!rng.poisson_disk(1e9, 1e9, 1).has_value() &&
            !rng.poisson_disk(1, 1, 0).has_value(),
        "disk errors");

  // Partial shuffle: every element is equally likely to lead.
  std::array<int, 5> lead{};
  for (int i = 0; i < 50'000; ++i) {
    std::array<int, 5> v{0, 1, 2, 3, 4};
    check(rng.partial_shuffle(v, 2) == v.begin() + 2, "partial end");
    ++lead[static_cast<std::size_t>(v[0])];
  }
  check(std::ranges::all_of(lead,
                            [](int n) { return std::abs(n - 10'000) < 500; }),
        "partial uniform");
  std::vector<int> few{1, 2};
  check(rnd::partial_shuffle(few, 10) == few.end(), "partial large k");

  std::println("{}", failures == 0 ? "all tests passed" : "some tests failed");
  return failures == 0 ? 0 : 1;
}
