// test.cpp - reference behaviour of the module `Random`.
//   ./app            all sections
//   ./app math ...   only the named sections
//   ./app --hashes   print the current reproducibility hashes
#include <cfenv>
#include <cmath>
#include <cstdio>
#if defined(__SSE2__)
#include <xmmintrin.h> // the FTZ and DAZ flags
#endif
#if defined(__unix__) || defined(__APPLE__)
#include <sys/wait.h>
#include <unistd.h>
#endif
import std;
import Random;

#ifndef TEST_NARROW_REFERENCE // 1: check the math as on a platform without a
                              // wider long double
#define TEST_NARROW_REFERENCE 0
#endif

using u8 = std::uint8_t;
using u32 = std::uint32_t;
using u64 = std::uint64_t;
using i64 = std::int64_t;
using rnd::Error;
using Rng = rnd::Rng<>;

static std::atomic<int> g_fails{0};
static std::atomic<long> g_checks{0};

static void check(bool ok, int line, const char *text) {
  ++g_checks;
  if (!ok && ++g_fails <= 100)
    std::printf("  FAIL line %d: %s\n", line, text);
}
#define CHECK(...) check(static_cast<bool>(__VA_ARGS__), __LINE__, #__VA_ARGS__)

template <class T> static bool fails_with(const T &result, Error e) {
  return !result && result.error() == e;
}

template <class E, class F> static bool throws(F f) {
  try {
    f();
  } catch (const E &) {
    return true;
  } catch (...) {
    return false;
  }
  return false;
}

template <class A> static bool all_nan(const A &a) {
  return std::ranges::all_of(a, [](auto v) { return v != v; });
}

// ------------------------------------------------------------- scripted URBGs
// --
constexpr u64 ones = ~u64{0};

template <u64 V> struct Const {
  using result_type = u64;
  static constexpr u64 min() { return 0; }
  static constexpr u64 max() { return ones; }
  constexpr u64 operator()() { return V; }
};

// `left` copies of `first`, then SplitMix64: extreme words without endless
// rejection loops.
struct FirstThen {
  using result_type = u64;
  u64 first = 0;
  int left = 1;
  u64 calls = 0;
  rnd::SplitMix64 rest{123};
  static constexpr u64 min() { return 0; }
  static constexpr u64 max() { return ones; }
  u64 operator()() {
    ++calls;
    if (left > 0) {
      --left;
      return first;
    }
    return rest();
  }
};

// Counts outputs; throws once `budget` is used up.
struct Counting {
  using result_type = u64;
  u64 calls = 0;
  u64 budget = ones;
  rnd::SplitMix64 rest{99};
  static constexpr u64 min() { return 0; }
  static constexpr u64 max() { return ones; }
  u64 operator()() {
    if (calls >= budget)
      throw std::runtime_error{"budget"};
    ++calls;
    return rest();
  }
};

// ----------------------------------------------------------------- statistics
// --
struct Moments {
  double n = 0, mean = 0, m2 = 0;
  void add(double x) {
    ++n;
    const double d = x - mean;
    mean += d / n;
    m2 += d * (x - mean);
  }
  double variance() const { return m2 / (n - 1); }
};

// Mean within 5 sigma of the exact one, variance within `tol` (relative).
template <class F>
static void moments(int line, F draw, double mean, double var, int n = 100000,
                    double tol = 0.08) {
  Moments m;
  for (int i = 0; i < n; ++i)
    m.add(static_cast<double>(draw()));
  const bool ok = std::fabs(m.mean - mean) <= 5 * std::sqrt(var / n) + 1e-12 &&
                  std::fabs(m.variance() - var) <= tol * var + 1e-12;
  if (!ok)
    std::printf("  moments: mean %g (%g), var %g (%g)\n", m.mean, mean,
                m.variance(), var);
  check(ok, line, "moments");
}
#define MOMENTS(...) moments(__LINE__, __VA_ARGS__)

// Pearson chi-square against exact probabilities; limit = df + 5 * sqrt(2 df)
// + 5.
static void chi(int line, const std::vector<u64> &counts,
                const std::vector<double> &p) {
  double n = 0;
  for (u64 c : counts)
    n += static_cast<double>(c);
  double x2 = 0, df = -1;
  bool ok = counts.size() == p.size();
  for (std::size_t i = 0; ok && i < p.size(); ++i) {
    if (p[i] <= 0) {
      ok = counts[i] == 0;
      continue;
    }
    const double e = n * p[i];
    x2 += (static_cast<double>(counts[i]) - e) *
          (static_cast<double>(counts[i]) - e) / e;
    ++df;
  }
  ok = ok && x2 <= df + 5 * std::sqrt(2 * df) + 5;
  if (!ok)
    std::printf("  chi2 %g, df %g\n", x2, df);
  check(ok, line, "chi-square");
}
#define CHI(...) chi(__LINE__, __VA_ARGS__)

static std::vector<double> flat(std::size_t n) {
  return std::vector<double>(n, 1.0 / static_cast<double>(n));
}

// ============================================================= meta, errors ==
static_assert(rnd::integer_type<int> && rnd::integer_type<char> &&
              rnd::integer_type<u64>);
static_assert(!rnd::integer_type<bool> && !rnd::integer_type<const bool> &&
              !rnd::integer_type<double>);
static_assert(rnd::seed_sequence<std::seed_seq> && !rnd::seed_sequence<int>);
static_assert(rnd::serializable_engine<rnd::SplitMix64> &&
              rnd::serializable_engine<rnd::Xoshiro256StarStar>);
static_assert(rnd::serializable_engine<rnd::Pcg32> &&
              rnd::serializable_engine<rnd::ChaCha8>);
static_assert(rnd::serializable_engine<rnd::Xoshiro256x4> &&
              rnd::serializable_engine<rnd::Philox4x32>);
static_assert(!rnd::serializable_engine<rnd::SecureEngine> &&
              !rnd::serializable_engine<std::mt19937>);
static_assert(std::uniform_random_bit_generator<Rng> &&
              std::uniform_random_bit_generator<rnd::SecureRng>);
static_assert(std::same_as<rnd::DefaultEngine, rnd::Xoshiro256StarStar>);
static_assert(std::same_as<rnd::DefaultRng, Rng> &&
              std::same_as<Rng::engine_type, rnd::DefaultEngine>);
static_assert(!Rng::is_secure && rnd::SecureRng::is_secure);
static_assert(rnd::message(Error::empty_range) == "empty range");

static void test_meta() {
  const std::pair<Error, std::string_view> all[] = {
      {Error::empty_range, "empty range"},
      {Error::invalid_weight, "invalid weight"},
      {Error::zero_total_weight, "total weight is zero"},
      {Error::size_mismatch, "size mismatch"},
      {Error::parse_error, "parse error"},
      {Error::out_of_range, "value out of range"},
      {Error::invalid_state, "invalid engine state"},
      {Error::invalid_alphabet, "alphabet has multi-byte characters"}};
  for (auto [e, text] : all) {
    CHECK(rnd::message(e) == text);
    CHECK(std::format("{}", e) == text);
  }
  CHECK(rnd::message(static_cast<Error>(200)) == "unknown error");
  CHECK(std::format("[{:>13}]", Error::parse_error) == "[  parse error]");

  namespace cs = rnd::charset;
  CHECK(cs::digits.size() == 10 && cs::lower.size() == 26 &&
        cs::upper.size() == 26);
  CHECK(cs::alpha.size() == 52 && cs::alnum.size() == 62 &&
        cs::symbols.size() == 28);
  CHECK(cs::hex_lower == "0123456789abcdef" &&
        cs::hex_upper == "0123456789ABCDEF");
  CHECK(cs::base64url.size() == 64);
  CHECK(cs::crockford_base32.size() == 32 && cs::base58.size() == 58 &&
        cs::unambiguous.size() == 56);
  CHECK(cs::base58.find_first_of("0OIl") == std::string_view::npos);
  CHECK(cs::unambiguous.find_first_of("01OIl o") == std::string_view::npos);
  for (std::string_view s :
       {cs::digits, cs::lower, cs::upper, cs::alpha, cs::alnum, cs::symbols,
        cs::base64url, cs::crockford_base32, cs::base58, cs::unambiguous})
    CHECK(std::set<char>(s.begin(), s.end()).size() == s.size());
}

// ================================================================== engines ==
constexpr u64 splitmix_first() {
  rnd::SplitMix64 e{1477776061723855037ull};
  return e();
}
static_assert(splitmix_first() == 1985237415132408290ull);
static_assert(rnd::Philox4x32::block({0, 0, 0, 0}, {0, 0}) ==
              rnd::Philox4x32::Words{0x6627e8d5, 0xe169c58d, 0xbc57ac4c,
                                     0x9b00dbd8});
static_assert(rnd::Pcg32{42, 54}.get_state()[1] == 109);

template <class E, std::size_t N>
static bool produces(E e,
                     const std::array<typename E::result_type, N> &expected) {
  for (auto v : expected)
    if (e() != v)
      return false;
  return true;
}

// get_state / set_state / ==, and the continuation from a restored state.
template <class E> static void state_round_trip(E e) {
  for (int skip : {0, 1, 2, 3, 4, 5, 15, 16, 17, 33}) {
    E a = e;
    for (int i = 0; i < skip; ++i)
      (void)a();
    E b{};
    CHECK(b.set_state(a.get_state()).has_value());
    CHECK(a == b);
    for (int i = 0; i < 40; ++i)
      CHECK(a() == b());
  }
}

struct FixedSeq { // hands out 1, 2, 3, ...
  using result_type = u32;
  template <class It> void generate(It a, It b) {
    for (u32 v = 1; a != b; ++a, ++v)
      *a = v;
  }
};

static void test_engines() {
  // Published vectors: splitmix64.c, xoshiro256starstar.c, pcg_basic.c,
  // Random123.
  CHECK(produces(
      rnd::SplitMix64{1477776061723855037ull},
      std::array<u64, 10>{1985237415132408290ull, 2979275885539914483ull,
                          13511426838097143398ull, 8488337342461049707ull,
                          15141737807933549159ull, 17093170987380407015ull,
                          16389528042912955399ull, 13177319091862933652ull,
                          10841969400225389492ull, 17094824097954834098ull}));
  {
    rnd::Xoshiro256StarStar x;
    CHECK(x.set_state({1, 2, 3, 4}).has_value());
    CHECK(produces(x, std::array<u64, 10>{
                          11520ull, 0ull, 1509978240ull, 1215971899390074240ull,
                          1216172134540287360ull, 607988272756665600ull,
                          16172922978634559625ull, 8476171486693032832ull,
                          10595114339597558777ull, 2904607092377533576ull}));
  }
  CHECK(produces(rnd::Pcg32{42, 54},
                 std::array<u32, 6>{0xa15c02b7, 0x7b47f409, 0xba1d3330,
                                    0x83d2f293, 0xbfa4784b, 0xcbed606e}));
  CHECK(produces(rnd::Pcg32{},
                 std::array<u32, 6>{0x1bbeb4f2, 0xe82e89e9, 0x681cfdeb,
                                    0xe00fa2ec, 0xb1e1a434, 0xbe56068d}));
  CHECK(produces(rnd::Pcg32{0xfedcba9876543210ull, ones},
                 std::array<u32, 6>{0x5b3f35cf, 0xddbdc5e5, 0x6d8b32dd,
                                    0x64b2e64a, 0x4965b0d7, 0x88c47265}));
  CHECK(rnd::Philox4x32::block(
            {ones & 0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff},
            {0xffffffff, 0xffffffff}) ==
        rnd::Philox4x32::Words{0x408f276d, 0x41c83b0e, 0xa20bc7c6, 0x6d5451fd});
  CHECK(rnd::Philox4x32::block({0x243f6a88, 0x85a308d3, 0x13198a2e, 0x03707344},
                               {0xa4093822, 0x299f31d0}) ==
        rnd::Philox4x32::Words{0xd16cfe09, 0x94fdcceb, 0x5001e420, 0x24126ea1});

  // ChaCha8 against an independent Python implementation (itself checked with
  // `cryptography`).
  const rnd::ChaCha8::key_type key{0x03020100, 0x07060504, 0x0b0a0908,
                                   0x0f0e0d0c, 0x13121110, 0x17161514,
                                   0x1b1a1918, 0x1f1e1d1c};
  CHECK(produces(rnd::ChaCha8{key},
                 std::array<u32, 32>{
                     0x8fb21540, 0x6aab126e, 0x7b66e8d9, 0x3312c531, 0x27178ff7,
                     0x4fd9b290, 0xd72e6b32, 0xcbbebcff, 0x36ad9eff, 0x3bce895f,
                     0xbc55406f, 0xfd909d75, 0x271d838f, 0x93dfb0c7, 0x82edb9b3,
                     0xd656a238, 0x0f6e1a76, 0x59b8b2c8, 0xaef3a9f5, 0x99750a17,
                     0xce23b0b0, 0x9b65d779, 0x3779ee32, 0x8972723e, 0x89f22f71,
                     0x1f640ff3, 0xf82f82cd, 0xd8ff56e6, 0xf8915672, 0x33b4a739,
                     0x5310b6a5, 0xe0ae9bd9}));
  {
    rnd::ChaCha8 c{key};
    rnd::ChaCha8::state_type s{};
    std::ranges::copy(key, s.begin());
    s[8] = 5;
    s[9] = 1;
    s[10] = 16; // 16: next comes block counter (1 << 32) + 5
    CHECK(c.set_state(s).has_value());
    CHECK(produces(c, std::array<u32, 16>{
                          0x7fcf9538, 0xb6106cd8, 0xa168d8a9, 0x480f328d,
                          0xdc58eaa1, 0x5d28a5c4, 0x1ed26b50, 0x03d83a02,
                          0x6d737318, 0x77eaa316, 0xb439e064, 0x913b3bfc,
                          0xc029f4c0, 0xeb5eeb50, 0xaa779dd8, 0x64e9f4bd}));
  }
  CHECK(produces(
      rnd::ChaCha8{u64{42}},
      std::array<u32, 4>{0xa7318cd1, 0x58735298, 0x33161f62, 0x766ebb8a}));

  // Jumps against the transition matrix raised to 2^128 and 2^192.
  {
    rnd::Xoshiro256StarStar a, b;
    CHECK(a.set_state({1, 2, 3, 4}).has_value() &&
          b.set_state({1, 2, 3, 4}).has_value());
    a.jump();
    b.long_jump();
    CHECK(a.get_state() ==
          std::array<u64, 4>{0x8c7a153956b5f3d1ull, 0x701f1a713401d85eull,
                             0x6527f66a65469085ull, 0x8386b786c4408050ull});
    CHECK(b.get_state() ==
          std::array<u64, 4>{0x096a8eb71295a400ull, 0xdbf84991e50f4516ull,
                             0x534ee745810d2a0eull, 0x31655ca1a2215bf1ull});
  }

  state_round_trip(rnd::SplitMix64{5});
  state_round_trip(rnd::Xoshiro256StarStar{5});
  state_round_trip(rnd::Pcg32{5});
  state_round_trip(rnd::Xoshiro256x4{5});
  state_round_trip(rnd::Philox4x32{5, 6});
  {
    rnd::ChaCha8 base{u64{5}};
    for (int skip : {0, 1, 15, 16, 17, 33}) {
      rnd::ChaCha8 a = base, b{u64{0}};
      for (int i = 0; i < skip; ++i)
        (void)a();
      CHECK(b.set_state(a.get_state()).has_value() && a == b);
      for (int i = 0; i < 40; ++i)
        CHECK(a() == b());
    }
    for (u32 bad : {0u, 17u, 0xffffffffu}) {
      auto s = base.get_state();
      s[10] = bad;
      rnd::ChaCha8 c = base;
      CHECK(fails_with(c.set_state(s), Error::invalid_state) && c == base);
    }
    for (u64 at = 0; at <= 33; ++at)
      for (u64 n = 0; n <= 50; ++n) {
        rnd::ChaCha8 a = base;
        for (u64 i = 0; i < at; ++i)
          (void)a();
        rnd::ChaCha8 b = a;
        a.discard(n);
        for (u64 i = 0; i < n; ++i)
          (void)b();
        CHECK(a == b && a() == b());
      }
    rnd::ChaCha8 far{u64{5}};
    far.discard(ones);
    far.discard(1);
    CHECK(far.get_state()[10] >= 1 && far.get_state()[10] <= 16);
    auto a = rnd::ChaCha8::from_entropy(), b = rnd::ChaCha8::from_entropy();
    CHECK(!(a == b));
  }
  {
    rnd::Xoshiro256StarStar x{7};
    const auto before = x;
    CHECK(fails_with(x.set_state({0, 0, 0, 0}), Error::invalid_state) &&
          x == before);
    rnd::Pcg32 p{7};
    const auto pb = p;
    CHECK(fails_with(p.set_state({1, 2}), Error::invalid_state) && p == pb);
    CHECK(p.set_state({0, 1}).has_value());
    rnd::SplitMix64 s{7};
    CHECK(s.set_state(0).has_value() && s == rnd::SplitMix64{});
    CHECK(!(rnd::Xoshiro256StarStar{1} == rnd::Xoshiro256StarStar{2}));
    CHECK(rnd::Xoshiro256StarStar{} ==
          rnd::Xoshiro256StarStar{0x2545F4914F6CDD1Dull});

    rnd::Pcg32 q{7}, r{7};
    q.advance(1000);
    for (int i = 0; i < 1000; ++i)
      (void)r();
    CHECK(q == r);
    q.advance(ones); // one step back
    q();
    CHECK(q == r);
  }
  { // Xoshiro256x4: lanes, fill and the states it accepts
    rnd::Xoshiro256StarStar base{17};
    rnd::Xoshiro256x4 x{17};
    std::array<rnd::Xoshiro256StarStar, 4> lanes{base, base, base, base};
    for (std::size_t i = 0; i < 4; ++i)
      for (std::size_t j = 0; j < i; ++j)
        lanes[i].jump();
    for (int round = 0; round < 8; ++round)
      for (auto &lane : lanes)
        CHECK(x() == lane());

    for (std::size_t lead = 0; lead < 5; ++lead)
      for (std::size_t n : {0u, 1u, 2u, 3u, 4u, 5u, 7u, 8u, 9u, 1000u}) {
        rnd::Xoshiro256x4 a{3}, b{3};
        for (std::size_t i = 0; i < lead; ++i) {
          (void)a();
          (void)b();
        }
        std::vector<u64> out(n);
        a.fill(out);
        for (u64 v : out)
          CHECK(v == b());
        CHECK(a == b && a() == b());
      }
    rnd::Xoshiro256x4 a{4}, b{4};
    std::vector<double> d(1001);
    a.fill_unit(d);
    for (double v : d)
      CHECK(v == static_cast<double>(b() >> 11) * 0x1p-53);
    CHECK(a == b);

    rnd::Xoshiro256x4 y{5};
    (void)y();
    const auto good = y.get_state();
    const auto rejects = [&](auto edit) {
      auto s = good;
      edit(s);
      rnd::Xoshiro256x4 z = y;
      return fails_with(z.set_state(s), Error::invalid_state) && z == y;
    };
    CHECK(rejects([](auto &s) { s[16] = 0; }));
    CHECK(rejects([](auto &s) { s[16] = 5; }));
    CHECK(rejects([](auto &s) { s[2] = s[6] = s[10] = s[14] = 0; }));
    // 2.1: the state is the same for every way to reach it, and nothing else is
    // a state: the words not yet handed out come from the 16 state words, they
    // are not stored.
    CHECK(good.size() == 17);
    for (std::size_t lead = 0; lead < 9; ++lead) {
      rnd::Xoshiro256x4 g{6}, h{0};
      for (std::size_t i = 0; i < lead; ++i)
        (void)g();
      CHECK(h.set_state(g.get_state()) && h == g &&
            h.get_state() == g.get_state());
      for (int i = 0; i < 9; ++i)
        CHECK(g() == h());
    }
    rnd::Xoshiro256x4 w{7};
    std::array<u64, 5> outputs{};
    for (auto &v : outputs)
      v = w();
    rnd::Xoshiro256x4 v{7};
    (void)v(); // one of the four words of the first block is used
    auto forged = v.get_state();
    forged[16] = 2; // claims two used: the state is that of the generator after
                    // two calls
    CHECK(v.set_state(forged) && v() == outputs[2]);
  }
  { // 2.2: constant evaluation, the same values as the lanes
    static_assert([] {
      rnd::Xoshiro256x4 x{7};
      std::array<rnd::Xoshiro256StarStar, 4> lanes{
          rnd::Xoshiro256StarStar{7}, rnd::Xoshiro256StarStar{7},
          rnd::Xoshiro256StarStar{7}, rnd::Xoshiro256StarStar{7}};
      for (std::size_t i = 0; i < 4; ++i)
        for (std::size_t j = 0; j < i; ++j)
          lanes[i].jump();
      bool same = true;
      for (int round = 0; round < 3; ++round)
        for (auto &lane : lanes)
          same = same && x() == lane();
      (void)x();
      rnd::Xoshiro256x4 y{0};
      same = same && y.set_state(x.get_state()).has_value() && y == x &&
             y() == x();
      std::array<std::uint64_t, 10> out{};
      x.fill(out);
      return same && out[9] != 0;
    }());
  }
  { // Philox4x32: counter based
    rnd::Philox4x32 a{11, 3}, b{11, 3}, c{11, 4};
    std::vector<u64> seq(20);
    for (auto &v : seq)
      v = a();
    CHECK(a.position() == 20);
    for (std::size_t at : {19u, 0u, 7u, 8u, 1u}) {
      b.set_position(at);
      CHECK(b() == seq[at]);
    }
    CHECK(c() != seq[0]);
    rnd::Philox4x32 d{11, 3};
    d.discard(13);
    CHECK(d() == seq[13]);
    const auto words = rnd::Philox4x32::block(
        {0, 0, 3, 0}, {static_cast<u32>(rnd::SplitMix64{11}()),
                       static_cast<u32>(rnd::SplitMix64{11}() >> 32)});
    CHECK(seq[0] == ((u64{words[1]} << 32) | words[0]) &&
          seq[1] == ((u64{words[3]} << 32) | words[2]));
    FixedSeq fixed;
    CHECK(rnd::Philox4x32{fixed}.get_state() ==
          std::array<u64, 3>{0x100000002ull, 0x300000004ull, 0});
  }
  { // seed sequences fill the documented words
    FixedSeq f;
    CHECK(rnd::SplitMix64{f}.get_state() == 0x100000002ull);
    CHECK(rnd::Xoshiro256StarStar{f}.get_state() ==
          std::array<u64, 4>{0x100000002ull, 0x300000004ull, 0x500000006ull,
                             0x700000008ull});
    CHECK(rnd::Pcg32{f} == rnd::Pcg32{0x100000002ull, 0x300000004ull});
    CHECK(rnd::ChaCha8{f} ==
          rnd::ChaCha8{rnd::ChaCha8::key_type{1, 2, 3, 4, 5, 6, 7, 8}});
    std::seed_seq s1{1, 2, 3}, s2{1, 2, 3};
    CHECK(rnd::Xoshiro256x4{s1} == rnd::Xoshiro256x4{s1});
    CHECK(Rng{s1} == Rng{s2});
  }
  { // SplitMix64::discard is O(1)
    rnd::SplitMix64 a{1}, b{1};
    a.discard(1000);
    for (int i = 0; i < 1000; ++i)
      (void)b();
    CHECK(a == b);
    a.discard(ones);
    a.discard(1);
    CHECK(a == b);
  }
  {
    rnd::SecureEngine e = rnd::SecureEngine::from_entropy();
    CHECK(e() != e());
  }
}

// ==================================================================== seeds ==
static_assert(rnd::seed_from("") != rnd::seed_from("a"));
static_assert(rnd::stream_seed(1, 2) != rnd::stream_seed(2, 1));

template <class E> static void folded_seed() {
  for (u64 s : {u64{0}, u64{5}, u64{0x123456789abcdef0ull}, ones}) {
    const auto f = static_cast<u32>(s ^ (s >> 32));
    CHECK(rnd::Rng<E>{s}.engine() ==
          E(static_cast<typename E::result_type>(f)));
    rnd::Rng<E> r{u64{1}};
    r.seed(s);
    CHECK(r == rnd::Rng<E>{s});
  }
}

static void test_seeds() {
  // seed_from() is a 64-bit Wyhash-style mixer passed through SplitMix64.
  CHECK(rnd::seed_from("level-1") != rnd::seed_from("level-2"));
  CHECK(rnd::seed_from("") != rnd::seed_from(std::string_view{"\0", 1}));
  CHECK(rnd::seed_from("level-1") == rnd::seed_from(std::string{"level-1"}));
  rnd::SplitMix64 m{42};
  CHECK(rnd::stream_seed(42, 7) == rnd::SplitMix64{m() ^ 7}());

  for (u64 s : {u64{5}, u64{5} | (u64{1} << 40), ones}) {
    CHECK(rnd::Rng<rnd::Pcg32>{s} == rnd::Rng<rnd::Pcg32>{rnd::Pcg32{s}});
    CHECK(rnd::Rng<rnd::ChaCha8>{s}.engine() == rnd::ChaCha8{s});
    CHECK(Rng{s}.engine() == rnd::Xoshiro256StarStar{s});
  }
  CHECK(!(rnd::Rng<rnd::Pcg32>{u64{5}} ==
          rnd::Rng<rnd::Pcg32>{u64{5} | (u64{1} << 40)}));
  CHECK(!(rnd::Rng<rnd::ChaCha8>{u64{5}} ==
          rnd::Rng<rnd::ChaCha8>{u64{5} | (u64{1} << 40)}));

  folded_seed<std::mt19937>();
  folded_seed<std::minstd_rand>();
  folded_seed<std::minstd_rand0>();
  folded_seed<std::ranlux24_base>();
  folded_seed<std::ranlux24>();
  folded_seed<std::knuth_b>();
  // 64-bit and 48-bit engines take the whole seed.
  for (u64 x : {u64{5}, ones - 3}) {
    CHECK(rnd::Rng<std::mt19937_64>{x}.engine() == std::mt19937_64{x});
    CHECK(rnd::Rng<std::ranlux48>{x}.engine() == std::ranlux48{x});
  }
  CHECK(!(rnd::Rng<std::ranlux48>{u64{5}} ==
          rnd::Rng<std::ranlux48>{u64{5} | (u64{1} << 40)}));

  std::set<u64> seen;
  for (int i = 0; i < 1000; ++i)
    seen.insert(rnd::entropy_seed());
  CHECK(seen.size() == 1000);
  CHECK(!(Rng{} == Rng{}));
  CHECK(!(rnd::Rng<std::mt19937>{}.next_u64() ==
          rnd::Rng<std::mt19937>{}.next_u64()));
  CHECK(!(rnd::Rng<rnd::ChaCha8>{} == rnd::Rng<rnd::ChaCha8>{}));

  Rng a{u64{1}}, b{u64{1}};
  a.seed("abc");
  b.seed(rnd::seed_from("abc"));
  CHECK(a == b);
  std::seed_seq q{4, 5};
  a.seed(q);
  CHECK(a == Rng{q});
}

// ===================================================================== math ==
// Where long double is no wider than double (arm64 macOS, MSVC) the libm
// reference has its own error, so the bounds get some slack. The `math` hash
// still pins the exact results.
constexpr bool wide_reference =
    std::numeric_limits<long double>::digits > 53 && !TEST_NARROW_REFERENCE;
using Ref = std::conditional_t<wide_reference, long double, double>;

static double ulps(double value, long double ref) {
  const double r = static_cast<double>(ref);
  const double step = std::nextafter(std::fabs(r), INFINITY) - std::fabs(r);
  return static_cast<double>(std::fabs(static_cast<long double>(value) - ref)) /
         step;
}

static void test_math() {
  namespace m = rnd::math;
  const double inf = std::numeric_limits<double>::infinity(),
               nan = std::numeric_limits<double>::quiet_NaN();
  CHECK(m::bit_exact());
  for (int mode : {FE_UPWARD, FE_DOWNWARD, FE_TOWARDZERO}) {
    std::fesetround(mode);
    const bool exact = m::bit_exact();
    std::fesetround(FE_TONEAREST);
    CHECK(!exact);
  }

  CHECK(m::log(1.0) == 0.0 && m::log(0.0) == -inf && m::log(-0.0) == -inf &&
        std::isnan(m::log(-1.0)));
  CHECK(m::log(inf) == inf && std::isnan(m::log(nan)) &&
        std::isnan(m::log(-inf)));
  CHECK(m::exp(0.0) == 1.0 && m::exp(710.0) == inf && m::exp(-746.0) == 0.0 &&
        m::exp(-inf) == 0.0);
  CHECK(m::exp(inf) == inf && std::isnan(m::exp(nan)));
  CHECK(m::exp(100.0f) == std::numeric_limits<float>::infinity() &&
        m::exp(0.0f) == 1.0f);
  CHECK(m::log1p(0.0) == 0.0 && std::signbit(m::log1p(-0.0)) &&
        m::log1p(-1.0) == -inf);
  CHECK(std::isnan(m::log1p(-2.0)) && m::log1p(inf) == inf &&
        m::log1p(1e-300) == 1e-300);
  CHECK(m::expm1(0.0) == 0.0 && std::signbit(m::expm1(-0.0)) &&
        m::expm1(-inf) == -1.0 && m::expm1(inf) == inf);
  CHECK(std::isfinite(m::expm1(709.0)) && m::expm1(1e-300) == 1e-300);
  CHECK(m::cbrt(0.0) == 0.0 && std::signbit(m::cbrt(-0.0)) &&
        m::cbrt(inf) == inf && m::cbrt(-inf) == -inf);
  CHECK(std::isnan(m::cbrt(nan)));
  CHECK(std::fabs(m::cbrt(27.0) - 3.0) < 1e-14 &&
        std::fabs(m::cbrt(-8.0) + 2.0) < 1e-14);
  CHECK(m::sin(0.0) == 0.0 && std::signbit(m::sin(-0.0)) &&
        std::signbit(m::sin(-0.0f)) && m::cos(0.0) == 1.0);
  CHECK(std::isnan(m::sin(inf)) && std::isnan(m::cos(-inf)) &&
        std::isnan(m::sin(nan)) && std::isnan(m::cos(nan)));
  CHECK(m::sin(1.0L) == std::sin(1.0L) && m::log(2.0L) == std::log(2.0L));

  rnd::SplitMix64 g{1};
  double worst_log = 0, worst_exp = 0, worst_l1 = 0, worst_e1 = 0, worst_cb = 0,
         worst_trig = 0, worst_big = 0, worst_near = 0;
  for (int i = 0; i < 200000; ++i) {
    const double u = static_cast<double>(g() >> 11) * 0x1p-53;
    const double x = std::ldexp(1.0 + u, static_cast<int>(g() % 2000) - 1000);
    worst_log =
        std::max(worst_log, ulps(m::log(x), std::log(static_cast<Ref>(x))));
    const double e = (u - 0.5) * 1400.0;
    worst_exp =
        std::max(worst_exp, ulps(m::exp(e), std::exp(static_cast<Ref>(e))));
    const double s = (u - 0.5) * 1.9;
    worst_l1 =
        std::max(worst_l1, ulps(m::log1p(s), std::log1p(static_cast<Ref>(s))));
    worst_e1 =
        std::max(worst_e1, ulps(m::expm1(s), std::expm1(static_cast<Ref>(s))));
    worst_cb =
        std::max(worst_cb, ulps(m::cbrt(x), std::cbrt(static_cast<Ref>(x))));
    const double t = (u - 0.5) * 2000.0;
    worst_trig =
        std::max({worst_trig, ulps(m::sin(t), std::sin(static_cast<Ref>(t))),
                  ulps(m::cos(t), std::cos(static_cast<Ref>(t)))});
    worst_big =
        std::max({worst_big, ulps(m::sin(x), std::sin(static_cast<Ref>(x))),
                  ulps(m::cos(-x), std::cos(static_cast<Ref>(-x)))});
  }
  // Every multiple of pi/2 below 2^20, with its neighbours.
  for (int k = 1;; ++k) {
    const double x =
        static_cast<double>(k * 1.57079632679489661923132169163975144L);
    if (!(x < 0x1p20))
      break;
    for (double v : {std::nextafter(x, 0.0), x, std::nextafter(x, inf)})
      worst_near =
          std::max({worst_near, ulps(m::sin(v), std::sin(static_cast<Ref>(v))),
                    ulps(m::cos(v), std::cos(static_cast<Ref>(v)))});
  }
  std::printf("  max ulp: log %.2f exp %.2f log1p %.2f expm1 %.2f cbrt %.2f "
              "sin/cos %.2f near k*pi/2 %.2f large %.2f\n",
              worst_log, worst_exp, worst_l1, worst_e1, worst_cb, worst_trig,
              worst_near, worst_big);
  const double slack =
      wide_reference ? 0.0 : 2.5; // then libm itself is off by up to a few ulp
  CHECK(worst_log <= 1.5 + slack);
  CHECK(worst_exp <= 1.5 + slack);
  CHECK(worst_l1 <= 4 + slack);
  CHECK(worst_e1 <= 4 + slack);
  CHECK(worst_cb <= 2 + slack);
  CHECK(worst_near <= 1.5 + slack);
  CHECK(worst_trig <= 1.6 + slack);
  CHECK(worst_big <= 2.3 + slack);
}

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
concept has_save = requires(const R &r) { r.save(); };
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

static void test_rng() {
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

static void test_ranges() {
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

static void test_ids() {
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
    CHECK(r.ulid(sys_time<milliseconds>{}).starts_with("0000000000"));
    CHECK(r.ulid(sys_time<seconds>{seconds{-5}}).starts_with("0000000000"));
    CHECK(r.ulid(sys_time<seconds>{seconds{i64{1} << 40}})
              .starts_with("7ZZZZZZZZZ"));
    CHECK(r.ulid(sys_time<milliseconds>{milliseconds{32}})
              .starts_with("0000000010"));
    const auto a = r.ulid(d2500), b = r.ulid(d2500 + days{1}), now = r.ulid();
    CHECK(a.size() == 26 && a < b && now < a);
    CHECK(a.find_first_not_of("0123456789ABCDEFGHJKMNPQRSTVWXYZ") ==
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

static void test_tables() {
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
      for (const auto [v, w] :
           {std::pair{1, 1.0}, {2, 1e-100}, {3, 1e-200}, {5, 1e300}})
        (void)res.add(g, Flaky{v}, w);
      CHECK(flaky_values(res) ==
            std::set<int>({1, 2, 5})); // the worst of 1, 2, 3 is replaced
    }
    { // when full: a failed replacement keeps the order of the heap
      rnd::Reservoir<Flaky> res{3};
      for (const auto [v, w] : {std::pair{1, 1e-200}, {2, 1e-100}, {3, 1.0}})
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
    const auto ulid = [&](auto time) { return r.ulid(time).substr(0, 10); };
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

static void test_dice() {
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

// ==================================================================== noise ==
static_assert(rnd::perlin_noise_2d(3.0, -4.0, 9) == 0.0);
static_assert(rnd::perlin_noise_2d(0.3, 0.7, 9) != 0.0);
static_assert(rnd::PerlinTable{1}.noise_2d(2.0, 5.0) == 0.0);
static_assert(rnd::tileable_noise_2d(0.25, 0.5, 4, 4) ==
              rnd::tileable_noise_2d(4.25, -3.5, 4, 4));
static_assert(rnd::fractal_noise_2d(0.3, 0.4, u64{1}, 0u) == 0.0);

// value, invalid input, range, purity and continuity of one 3D noise function
template <class F, class Fn>
static void noise_contract(int line, Fn f, F lo = -1) {
  const F nan = std::numeric_limits<F>::quiet_NaN(),
          inf = std::numeric_limits<F>::infinity();
  const F huge = std::numeric_limits<F>::max();
  bool ok = std::isnan(f(nan, F{0}, F{0})) && std::isnan(f(F{0}, nan, F{0}));
  for (F big : {inf, -inf, huge, -huge})
    ok = ok && f(big, F{0}, F{0}) == 0 && f(F{0}, big, F{0}) == 0;
  rnd::SplitMix64 g{7};
  F seen_lo = 1, seen_hi = -1;
  for (int i = 0; i < 4000; ++i) {
    const F x = static_cast<F>(static_cast<double>(g() % 100000) / 997.0 - 50);
    const F y = static_cast<F>(static_cast<double>(g() % 100000) / 991.0 - 50);
    const F z = static_cast<F>(static_cast<double>(g() % 100000) / 983.0 - 50);
    const F v = f(x, y, z);
    ok = ok && v >= lo && v <= 1 && v == f(x, y, z) &&
         std::fabs(f(x + F(0.001), y, z) - v) < F(0.05);
    seen_lo = std::min(seen_lo, v);
    seen_hi = std::max(seen_hi, v);
  }
  check(ok && seen_hi - seen_lo > F(0.5), line, "noise contract");
}
#define NOISE(F, ...)                                                          \
  noise_contract<F>(__LINE__, [](F x, F y, F z) {                              \
    (void)z;                                                                   \
    return static_cast<F>(__VA_ARGS__);                                        \
  })

static void test_noise() {
  NOISE(double, rnd::perlin_noise_2d(x, y, 1));
  NOISE(float, rnd::perlin_noise_2d(x, y, 1));
  NOISE(double, rnd::simplex_noise_2d(x, y, 1));
  NOISE(float, rnd::simplex_noise_2d(x, y, 1));
  NOISE(double, rnd::perlin_noise_3d(x, y, z, 1));
  NOISE(float, rnd::perlin_noise_3d(x, y, z, 1));
  NOISE(double, rnd::simplex_noise_3d(x, y, z, 1));
  NOISE(double, rnd::value_noise_2d(x, y, 1));
  NOISE(double, rnd::value_noise_3d(x, y, z, 1));
  NOISE(double, rnd::tileable_noise_2d(x, y, 7, 9, 1));
  NOISE(double, rnd::tileable_noise_3d(x, y, z, 7, 9, 11, 1));
  NOISE(double, rnd::PerlinTable{1}.noise_2d(x, y));
  NOISE(double, rnd::PerlinTable{1}.noise_3d(x, y, z));
  NOISE(double, rnd::fractal_noise_2d(x, y, u64{1}, 2u));
  NOISE(double, rnd::fractal_noise_3d(x, y, z, u64{1}, 2u));
  NOISE(double, rnd::warped_noise_2d(x, y, 0.3, 1));
  const double inf = INFINITY, nan = NAN;
  CHECK(std::isnan(rnd::perlin_noise_3d(0.0, 0.0, nan)) &&
        rnd::perlin_noise_3d(0.0, 0.0, inf) == 0);
  CHECK(std::isnan(rnd::simplex_noise_3d(0.0, 0.0, nan)) &&
        rnd::simplex_noise_3d(0.0, 0.0, inf) == 0);
  CHECK(rnd::perlin_noise_2d(0x1p49, 0.5) == 0 &&
        rnd::perlin_noise_2d(0x1p21f, 0.5f) == 0);
  CHECK(rnd::perlin_noise_2d(0.3, 0.7, 1) != rnd::perlin_noise_2d(0.3, 0.7, 2));
  for (int i = -20; i <= 20; ++i) {
    CHECK(rnd::perlin_noise_3d(i * 1.0, i * 2.0, i * 3.0, 4) == 0);
    const double x = i * 0.37, y = i * 0.73, z = i * 0.19;
    CHECK(std::fabs(rnd::tileable_noise_2d(x, y, 5, 3, 2) -
                    rnd::tileable_noise_2d(x + 5, y - 6, 5, 3, 2)) < 1e-9);
    CHECK(std::fabs(rnd::tileable_noise_3d(x, y, z, 5, 3, 2, 2) -
                    rnd::tileable_noise_3d(x - 5, y + 3, z + 4, 5, 3, 2, 2)) <
          1e-9);
    const rnd::PerlinTable t{3};
    CHECK(std::fabs(t.noise_2d(x, y) - t.noise_2d(x + 256, y - 512)) < 1e-9);
    CHECK(std::fabs(t.noise_3d(x, y, z) -
                    t.noise_3d(x - 256, y + 256, z + 256)) < 1e-9);
  }
  CHECK(std::isnan(rnd::tileable_noise_2d(0.0, 0.0, 0, 1)) &&
        std::isnan(rnd::tileable_noise_2d(0.0, 0.0, 1, -1)));
  CHECK(std::isnan(rnd::tileable_noise_3d(0.0, 0.0, 0.0, 1, 1, 0)));
  { // the 3D table gradients average to zero over a whole period
    const rnd::PerlinTable t{5};
    double sum = 0;
    for (int i = 0; i < 256; ++i)
      for (int j = 0; j < 256; ++j)
        for (int k = 0; k < 256; ++k)
          sum += t.noise_3d(i + 0.3, j + 0.6, k + 0.8);
    CHECK(std::fabs(sum / 0x1p24) < 1e-9);
  }
  { // fractal: non-finite parameters, stateful functors, overflow
    for (double bad : {inf, -inf, nan})
      for (unsigned oct : {1u, 4u}) {
        CHECK(std::isnan(rnd::fractal_noise_2d(0.3, 0.4, u64{1}, oct, bad)));
        CHECK(
            std::isnan(rnd::fractal_noise_2d(0.3, 0.4, u64{1}, oct, 0.5, bad)));
        CHECK(
            std::isnan(rnd::fractal_noise_3d(0.3, 0.4, 0.5, u64{1}, oct, bad)));
        CHECK(std::isnan(
            rnd::fractal_noise_3d(0.3, 0.4, 0.5, u64{1}, oct, 0.5, bad)));
        CHECK(std::isnan(rnd::fractal_noise_2d(0.3, 0.4, rnd::simplex_noise_2d,
                                               1, oct, bad)));
      }
    CHECK(std::isnan(rnd::warped_noise_2d(0.3, 0.4, nan)) &&
          std::isnan(rnd::warped_noise_2d(0.3, 0.4, inf)));
    struct Count {
      int calls = 0;
      double operator()(double, double, u64) {
        ++calls;
        return 0.5;
      }
      double operator()(double, double, double, u64) {
        ++calls;
        return 0.25;
      }
    } c;
    CHECK(rnd::warped_noise_2d(0.3, 0.4, 0.0, 1, c) == 0.5 && c.calls == 1);
    CHECK(rnd::warped_noise_2d(0.3, 0.4, 1.0, 1, c) == 0.5 && c.calls == 10);
    CHECK(rnd::fractal_noise_2d(0.3, 0.4, c, 1, 3) == 0.5 && c.calls == 13);
    CHECK(rnd::fractal_noise_3d(0.3, 0.4, 0.5, c, 1, 3) == 0.25 &&
          c.calls == 16);
    CHECK(rnd::fractal_noise_2d(0.3, 0.4, c, 1, 5, 0.0) == 0.5 &&
          c.calls == 17);
    CHECK(rnd::fractal_noise_2d(0.3, 0.4, c, 1, 0) == 0 && c.calls == 17);
    CHECK(std::isfinite(rnd::fractal_noise_2d(0.3, 0.4, u64{1}, 100u, 1e300)));
    CHECK(rnd::fractal_noise_2d(0.3, 0.4, u64{1}, 1u) ==
          rnd::perlin_noise_2d(0.3, 0.4, rnd::stream_seed(1, 0)));
    CHECK(rnd::warped_noise_2d(0.3, 0.4, 0.0, 5) ==
          rnd::perlin_noise_2d(0.3, 0.4, 5));
  }
  { // cellular, curl, ridged
    for (int i = 0; i < 2000; ++i) {
      const double x = i * 0.137 - 100, y = i * 0.291 - 200, z = i * 0.053;
      const auto a = rnd::cellular_noise_2d(x, y, 1);
      const auto b = rnd::cellular_noise_3d(x, y, z, 1);
      CHECK(a.f1 >= 0 && a.f1 <= a.f2 && a.f1 <= std::sqrt(2.0) && b.f1 >= 0 &&
            b.f1 <= b.f2 && b.f1 <= std::sqrt(3.0));
      CHECK(a.id == rnd::cellular_noise_2d(x, y, 1).id);
      const double n = rnd::ridged_noise_2d(x, y, 1);
      CHECK(n >= 0 && n <= 1);
    }
    for (double bad : {nan, inf}) {
      const rnd::Cellular<double> a = rnd::cellular_noise_2d(bad, 0.0);
      CHECK(std::isnan(a.f1) && std::isnan(a.f2) && a.id == 0 &&
            std::isnan(rnd::cellular_noise_3d(0.0, 0.0, bad).f1));
    }
    for (int i = 0; i < 500; ++i) { // divergence free
      const double x = i * 0.137 + 0.05, y = i * 0.291 + 0.05, h = 1e-3;
      const double div = (rnd::curl_noise_2d(x + h, y, 1)[0] -
                          rnd::curl_noise_2d(x - h, y, 1)[0] +
                          rnd::curl_noise_2d(x, y + h, 1)[1] -
                          rnd::curl_noise_2d(x, y - h, 1)[1]) /
                         (2 * h);
      CHECK(std::fabs(div) < 0.05);
    }
    CHECK(std::isnan(rnd::curl_noise_2d(nan, 0.0)[0]) &&
          rnd::curl_noise_2d(inf, 0.0)[0] == 0);
    CHECK(rnd::ridged_noise_2d(0.3, 0.4, 1, 0) == 0.0);
    CHECK(rnd::ridged_noise_2d(0.3, 0.4, 1, 1000) ==
          rnd::ridged_noise_2d(0.3, 0.4, 1, 32));
  }
  { // grids
    const auto f = [](double x, double y) { return x * 1000 + y; };
    std::vector<double> a(12000), b(12000);
    CHECK(rnd::fill_noise_2d(a, 100, 1.0, 2.0, 0.5, f, 1).has_value());
    CHECK(rnd::fill_noise_2d(b, 100, 1.0, 2.0, 0.5, f, 8).has_value() &&
          a == b);
    CHECK(a[0] == 1002 && a[1] == 1502 && a[100] == 1002.5 &&
          a[11999] == f(1 + 99 * 0.5, 2 + 119 * 0.5));
    CHECK(fails_with(rnd::fill_noise_2d(a, 0, 0.0, 0.0, 1.0, f),
                     Error::size_mismatch));
    CHECK(fails_with(rnd::fill_noise_2d(a, 7, 0.0, 0.0, 1.0, f),
                     Error::size_mismatch));
    std::vector<float> e;
    CHECK(rnd::fill_noise_2d(e, 0, 0.f, 0.f, 1.f, [](float x, float) {
            return x;
          }).has_value());
  }
}

// ================================================================= geometry ==
template <std::size_t N> static double norm(const std::array<double, N> &a) {
  double s = 0;
  for (double v : a)
    s += v * v;
  return std::sqrt(s);
}

static void test_geometry() {
  Rng r{u64{14}};
  const double pi = std::numbers::pi;
  Moments cx, disk, ball, sz, ann, cone, cosz;
  std::array<Moments, 4> quat;
  for (int i = 0; i < 100000; ++i) {
    const auto c = r.on_circle();
    CHECK(std::fabs(norm(c) - 1) < 1e-12);
    cx.add(c[0]);
    const auto d = r.in_disk(2.0);
    CHECK(norm(d) <= 2 + 1e-12);
    disk.add(norm(d) * norm(d));
    const auto s = r.on_sphere();
    CHECK(std::fabs(norm(s) - 1) < 1e-12);
    sz.add(s[2]);
    const auto b = r.in_ball(2.0);
    CHECK(norm(b) <= 2 + 1e-12);
    ball.add(norm(b) * norm(b) * norm(b));
    const auto q = r.rotation();
    CHECK(std::fabs(norm(q) - 1) < 1e-12);
    for (std::size_t k = 0; k < 4; ++k)
      quat[k].add(q[k] * q[k]);
    const auto a = r.in_annulus(1.0, 2.0);
    CHECK(norm(a) >= 1 - 1e-12 && norm(a) <= 2 + 1e-12);
    ann.add(norm(a) * norm(a));
    const auto k = r.in_cone(pi / 3);
    CHECK(std::fabs(norm(k) - 1) < 1e-9 && k[2] >= 0.5 - 1e-12);
    cone.add(k[2]);
    const auto h = r.cosine_hemisphere();
    CHECK(std::fabs(norm(h) - 1) < 1e-12 && h[2] >= 0);
    cosz.add(h[2]);
  }
  const auto near = [](const Moments &m, double mean) {
    return std::fabs(m.mean - mean) <= 5 * std::sqrt(m.variance() / m.n);
  };
  CHECK(near(cx, 0) && near(disk, 2) && near(sz, 0) && near(ball, 4) &&
        near(ann, 2.5) && near(cone, 0.75) && near(cosz, 2.0 / 3));
  for (const auto &m : quat)
    CHECK(near(m, 0.25));
  CHECK(std::fabs(norm(r.in_cone(0.0)) - 1) < 1e-12 && r.in_cone(0.0)[2] == 1);
  CHECK(norm(r.in_disk(0.0)) == 0 && norm(r.in_ball(0.0)) == 0 &&
        norm(r.in_annulus(0.0, 0.0)) == 0);
  for (double big : {1e200, 1e-200}) {
    const auto a = r.in_annulus(big / 2, big);
    const double len = std::hypot(a[0], a[1]);
    CHECK(len >= big * 0.4999999 && len <= big * 1.0000001);
  }
  {
    Rng a{u64{1}};
    const auto before = a;
    for (double bad :
         {-1.0, static_cast<double>(NAN), static_cast<double>(INFINITY)}) {
      CHECK(all_nan(a.in_disk(bad)) && all_nan(a.in_ball(bad)) &&
            all_nan(a.in_annulus(0.0, bad)));
      CHECK(all_nan(a.in_cone(bad == -1.0 ? -0.1 : bad)));
    }
    CHECK(all_nan(a.in_annulus(2.0, 1.0)) && all_nan(a.in_annulus(-1.0, 1.0)) &&
          all_nan(a.in_cone(3.2)));
    CHECK(a == before);
    const auto f = a.on_circle<float>();
    CHECK(std::fabs(f[0] * f[0] + f[1] * f[1] - 1) < 1e-5f);
  }
  { // triangle
    Moments x, y;
    for (int i = 0; i < 50000; ++i) {
      const auto t = r.in_triangle<double>({0, 0}, {3, 0}, {0, 3});
      CHECK(t[0] >= 0 && t[1] >= 0 && t[0] + t[1] <= 3 + 1e-12);
      x.add(t[0]);
      y.add(t[1]);
    }
    CHECK(near(x, 1) && near(y, 1));
  }
  { // box
    Moments bx, by, bz;
    for (int i = 0; i < 20000; ++i) {
      const auto p = r.in_box<double, 3>({2.0, -1.0, 10.0}, {0.0, 3.0, 10.0});
      CHECK(p[0] >= 0.0 && p[0] < 2.0 && p[1] >= -1.0 && p[1] < 3.0 &&
            p[2] == 10.0);
      bx.add(p[0]);
      by.add(p[1]);
      bz.add(p[2]);
    }
    CHECK(near(bx, 1.0) && near(by, 1.0) && bz.mean == 10.0);
    Rng a{u64{42}}, before = a;
    CHECK(all_nan(a.in_box<double, 2>({0.0, 0.0}, {NAN, 1.0})) &&
          all_nan(a.in_box<double, 2>({-INFINITY, 0.0}, {1.0, 1.0})) &&
          a == before);
    const auto fb = rnd::in_box<double, 2>({0.0, 0.0}, {1.0, 2.0});
    CHECK(fb[0] >= 0.0 && fb[0] < 1.0 && fb[1] >= 0.0 && fb[1] < 2.0);
  }
  { // Poisson disk
    const auto pts = r.poisson_disk(20, 10, 1).value();
    CHECK(pts.size() > 100 && pts.size() < 260);
    double closest = 1e9;
    for (std::size_t i = 0; i < pts.size(); ++i) {
      CHECK(pts[i][0] >= 0 && pts[i][0] < 20 && pts[i][1] >= 0 &&
            pts[i][1] < 10);
      for (std::size_t j = 0; j < i; ++j)
        closest = std::min(
            closest, std::hypot(pts[i][0] - pts[j][0], pts[i][1] - pts[j][1]));
    }
    CHECK(closest >= 1 - 1e-12);
    CHECK(r.poisson_disk(1, 1, 100)->size() == 1);
    const auto before = r;
    for (double bad :
         {0.0, -1.0, static_cast<double>(NAN), static_cast<double>(INFINITY)})
      CHECK(!r.poisson_disk(bad, 1, 1) && !r.poisson_disk(1, bad, 1) &&
            !r.poisson_disk(1, 1, bad));
    CHECK(fails_with(r.poisson_disk(1e6, 1e6, 1), Error::out_of_range) &&
          r == before);
  }
  { // Polygon: an L shape, both orientations
    using P = rnd::Polygon::Point;
    std::vector<P> l{{0, 0}, {2, 0}, {2, 1}, {1, 1}, {1, 2}, {0, 2}};
    for (int turn = 0; turn < 2; ++turn) {
      const auto poly = rnd::Polygon::make(l).value();
      CHECK(std::fabs(poly.area() - 3) < 1e-12);
      std::vector<u64> c(3);
      for (int i = 0; i < 30000; ++i) {
        const P p = poly(r);
        CHECK(p[0] >= 0 && p[1] >= 0 && p[0] <= 2 && p[1] <= 2 &&
              !(p[0] > 1 && p[1] > 1));
        ++c[p[0] > 1 ? 0u : (p[1] > 1 ? 1u : 2u)];
      }
      CHI(c, flat(3));
      std::ranges::reverse(l);
    }
    const auto bad = [](std::vector<P> v) {
      return fails_with(rnd::Polygon::make(v), Error::out_of_range);
    };
    CHECK(bad({}) && bad({{0, 0}, {1, 1}}) && bad({{0, 0}, {1, 1}, {2, 2}}));
    CHECK(bad({{0, 0}, {1, 1}, {1, 0}, {0, 1}}));
    CHECK(bad({{0, 0}, {NAN * 1.0, 0}, {0, 1}}) &&
          bad({{0, 0}, {1e151, 0}, {0, 1}}));
    CHECK(bad({{0, 0}, {2, 0}, {1, 1}, {2, 2}, {0, 2}, {1, 1}}));
    CHECK(rnd::Polygon::make(
              std::vector<P>{{0, 0}, {0, 0}, {1, 0}, {2, 0}, {0, 2}, {0, 0}})
              .has_value());
  }
  { // mesh
    using M = rnd::MeshSampler;
    const std::vector<M::Point> v{{0, 0, 0}, {1, 0, 0}, {0, 1, 0},
                                  {0, 0, 3}, {1, 0, 3}, {0, 3, 3}};
    const std::vector<M::Triangle> t{{0, 1, 2}, {3, 4, 5}};
    const auto mesh = M::make(v, t).value();
    CHECK(std::fabs(mesh.area() - 2) < 1e-12);
    std::vector<u64> c(2);
    for (int i = 0; i < 30000; ++i) {
      const M::Hit h = mesh(r);
      CHECK(h.position[2] == (h.triangle == 0 ? 0 : 3) && h.position[0] >= 0 &&
            h.position[1] >= 0);
      ++c[h.triangle];
    }
    CHI(c, {0.25, 0.75});
    CHECK(!M::make(v, std::vector<M::Triangle>{}) &&
          !M::make(v, std::vector<M::Triangle>{{0, 1, 6}}) &&
          !M::make(v, std::vector<M::Triangle>{{0, 0, 1}}));
    auto nan_v = v;
    nan_v[0][0] = NAN;
    CHECK(!M::make(nan_v, t));
  }
}

// ====================================================================== dist
// ==
static void test_dist() {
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

static void test_misc() {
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

static void test_global() {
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
  SAME(rnd::ulid().substr(10), m.ulid().substr(10));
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

static void test_parallel() {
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
    << r.ulid(std::chrono::sys_time<std::chrono::milliseconds>{})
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
    {"basic", hash_basic, 0x5edc7dc3da75d531ull},
    {"fill", hash_fill, 0x5743725c05d58f26ull},
    {"geometry", hash_geometry, 0x79256b565144cc8cull},
    {"dist", hash_dist, 0xc33b5909233ce13cull},
    {"noise", hash_noise, 0xa6e2959fd9417cbaull},
    {"weighted", hash_weighted, 0x35c27b8a64c2143aull},
    {"disk", hash_disk, 0xefea6489794da149ull},
    {"misc", hash_misc, 0x239cc833776f73f3ull},
    {"engines", hash_engines, 0x49db705c53a93e64ull},
    {"seeding", hash_seeding, 0xe5d97c3157c902d9ull},
};

static void test_v12() {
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
      static_cast<void>(write(fd[1], bytes.data(), bytes.size()));
      close(fd[1]);
      _exit(0);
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
    const auto u8 = rnd::Uuid::v8(u->as_bytes());
    CHECK(u8.version() == 8 && u8.is_rfc_variant());
    CHECK(rnd::Uuid::from_bytes(u8.as_bytes()) == u8);

    const auto now = std::chrono::system_clock::time_point{
        std::chrono::milliseconds{1700000000123LL}};
    const auto lstr = rnd::ulid(now);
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

  { // 19. mdspan arbitrary rank / int / distribution callable
    std::vector<int> buf(2 * 3 * 4, 0);
    std::mdspan<int, std::extents<std::size_t, 2, 3, 4>> view(buf.data());
    r.fill(view, *rnd::dist::UniformInt<int>::make(1, 6));
    for (int v : buf)
      CHECK(v >= 1 && v <= 6);
  }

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

static void test_v13() {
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
      static_cast<void>(write(fd[1], c.bytes.data(), c.bytes.size()));
      close(fd[1]);
      _exit(0);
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

static void test_v14() {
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

static bool g_print = false;
static void test_hashes() {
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

int main(int argc, char **argv) {
  const std::pair<std::string_view, void (*)()> sections[] = {
      {"meta", test_meta},         {"engines", test_engines},
      {"seeds", test_seeds},       {"math", test_math},
      {"rng", test_rng},           {"ranges", test_ranges},
      {"ids", test_ids},           {"tables", test_tables},
      {"dice", test_dice},         {"noise", test_noise},
      {"geometry", test_geometry}, {"dist", test_dist},
      {"misc", test_misc},         {"global", test_global},     {"parallel", test_parallel},
      {"v12", test_v12},           {"v13", test_v13},
      {"v14", test_v14},           {"hashes", test_hashes}};
  std::vector<std::string_view> wanted(argv + 1, argv + argc);
  if (std::erase(wanted, "--hashes") != 0) {
    g_print = true;
    wanted = {"hashes"};
  }
  for (auto name : wanted)
    if (!std::ranges::contains(sections | std::views::keys, name)) {
      std::printf("unknown section %s\n", name.data());
      return 2;
    }
  for (const auto &[name, run] : sections) {
    if (!wanted.empty() && !std::ranges::contains(wanted, name))
      continue;
    std::printf("[%s]\n", name.data());
    std::fflush(stdout);
    try {
      run();
    } catch (const std::exception &e) {
      ++g_fails;
      std::printf("  FAIL exception: %s\n", e.what());
    }
  }
  std::printf("checks=%ld fails=%d\n", g_checks.load(), g_fails.load());
  return g_fails.load() == 0 ? 0 : 1;
}
