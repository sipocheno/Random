#include "test_common.hpp"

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

void test_meta() {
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

void test_engines() {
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

void test_seeds() {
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

void test_math() {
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

