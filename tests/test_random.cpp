// Reproducibility test: build with your compiler (e.g. MSVC) and compare the
// output. Expected:
//   math       78ad9c6fdd687593
//   basic      a0845f5bdb05daf1
//   fill       465395efe713a088
//   geometry   740f4360645c9a72
//   dist       ef5695ecaa01ed86
//   dist2      4673aeef36b0d6d2
//   noise      a2e4dfbf8a20f648
//   weighted   c8b41566b886caf3
//   disk       1bf8a93f792e473c
//   misc       bece2205ba4480ad
//   engines    92f78accb5045650
#include <cstdio>
#include <string.h>
import std;
import Random;
using u64 = std::uint64_t;
struct H {
  u64 h = 1469598103934665603ull;
  void w(u64 x) {
    h = (h ^ x) * 1099511628211ull;
    h ^= h >> 29;
  }
  void d(double x) {
    u64 b;
    ::memcpy(&b, &x, 8);
    w(b);
  }
  void f(float x) {
    std::uint32_t b;
    ::memcpy(&b, &x, 4);
    w(b);
  }
  void s(std::string_view v) {
    for (char c : v)
      w(static_cast<unsigned char>(c));
  }
  template <class A> void a(const A &v) {
    for (auto x : v)
      d(x);
  }
  template <class A> void af(const A &v) {
    for (auto x : v)
      f(x);
  }
  void out(const char *n) {
    std::printf("%-10s %016llx\n", n, (unsigned long long)h);
    h = 1469598103934665603ull;
  }
};
int main() {
  H h;
  rnd::Rng<> r{12345};
  for (int i = 0; i < 200000; ++i) {
    double x = r.real(-700.0, 700.0), p = r.real(1e-9, 50.0);
    h.d(rnd::math::exp(x));
    h.d(rnd::math::log(p));
    h.d(rnd::math::sin(x));
    h.d(rnd::math::cos(x));
    h.d(rnd::math::log1p(p / 100));
    h.d(rnd::math::expm1(p / 100));
    h.d(rnd::math::cbrt(x));
    h.f(rnd::math::log(float(p)));
    h.f(rnd::math::expm1(float(p / 99)));
    h.f(rnd::math::cbrt(float(x)));
    h.f(rnd::math::log1p(float(p / 99)));
  }
  h.out("math");
  for (int i = 0; i < 100000; ++i) {
    h.d(r.real(-3.0, 7.0));
    h.f(r.real(-3.0f, 7.0f));
    h.d(r.real(-1.7e308, 1.7e308));
    h.d(r.normal(1.5, 2.5));
    h.f(r.normal(1.5f, 2.5f));
    h.d(r.exponential(1.7));
    h.f(r.exponential(1.7f));
    h.d(r.log_normal(0.1, 0.7));
    h.f(r.log_normal(0.1f, 0.7f));
    h.w(r.chance(0.3));
    h.w(static_cast<u64>(r.integer(-9, 99)));
  }
  h.out("basic");
  {
    std::vector<double> v(10007);
    r.fill_normals(v, 0.3, 1.9);
    h.a(v);
    std::vector<float> g(1001);
    r.fill_normals(g, 0.3f, 1.9f);
    h.af(g);
    h.w(r.next_u64());
    h.out("fill");
  }
  for (int i = 0; i < 20000; ++i) {
    h.a(r.on_circle());
    h.a(r.in_disk(3.0));
    h.a(r.on_sphere());
    h.a(r.in_ball(2.0));
    h.a(r.rotation());
    h.af(r.on_circle<float>());
    h.af(r.in_disk(3.f));
    h.af(r.on_sphere<float>());
    h.af(r.in_ball(2.f));
    h.af(r.rotation<float>());
  }
  h.out("geometry");
  for (int i = 0; i < 20000; ++i) {
    h.d(*r.triangular(-1, 0.3, 5));
    h.w(*r.geometric(0.01));
    h.d(*r.gamma(0.3, 2));
    h.d(*r.gamma(7.5, 2));
    h.d(*r.beta(2, 3));
    h.w(*r.poisson(3.5));
    h.w(*r.poisson(250.0));
    h.w(*r.binomial(20, 0.4));
    h.w(*r.binomial(100000, 0.37));
    h.w(*r.zipf(1000, 1.3));
    h.w(*r.zipf(1u << 30, 1.0));
    h.a(*r.dirichlet(std::array{0.5, 1.0, 3.0}));
    h.w(static_cast<u64>(r.dice_approx(1000, 6)));
    h.w(static_cast<u64>(*r.roll("4d6kh3+2")));
    h.w(static_cast<u64>(*r.roll("5d6!")));
  }
  h.out("dist");
  {
    auto u = rnd::dist::Weibull::make(1.5, 2).value();
    auto c = rnd::dist::Cauchy::make(1, 2).value();
    for (int i = 0; i < 50000; ++i) {
      h.d(u(r));
      h.d(c(r));
    }
    h.out("dist2");
  }
  for (int i = 0; i < 30000; ++i) {
    double x = r.real(-99.0, 99.0), y = r.real(-99.0, 99.0),
           z = r.real(-99.0, 99.0);
    float X = float(x), Y = float(y), Z = float(z);
    h.d(rnd::perlin_noise_2d(x, y, 7));
    h.d(rnd::perlin_noise_3d(x, y, z, 7));
    h.d(rnd::simplex_noise_2d(x, y, 7));
    h.d(rnd::simplex_noise_3d(x, y, z, 7));
    h.d(rnd::worley_noise_2d(x, y, 7));
    h.f(rnd::perlin_noise_2d(X, Y, 7));
    h.f(rnd::perlin_noise_3d(X, Y, Z, 7));
    h.f(rnd::simplex_noise_2d(X, Y, 7));
    h.f(rnd::simplex_noise_3d(X, Y, Z, 7));
    h.f(rnd::worley_noise_2d(X, Y, 7));
    static const rnd::PerlinTable t{5};
    h.d(t.noise_2d(x, y));
    h.d(t.noise_3d(x, y, z));
    h.f(t.noise_2d(X, Y));
    h.f(t.noise_3d(X, Y, Z));
    h.d(rnd::fractal_noise_2d(x, y, 9));
    h.f(rnd::fractal_noise_2d(X, Y, 9));
    h.d(rnd::fractal_noise_3d(x, y, z, rnd::simplex_noise_3d, 3));
    h.d(rnd::warped_noise_2d(x, y, 1.3, 4));
    h.f(rnd::warped_noise_2d(X, Y, 1.3f, 4));
  }
  h.out("noise");
  {
    std::vector<double> w{0.1, 0, 3.3, 0.7, 1e-3, 9};
    auto a = rnd::AliasTable::make(w).value();
    auto b = rnd::WeightedIndex::make(w).value();
    auto d = rnd::DynamicWeightedIndex::make(w).value();
    constexpr auto s = rnd::StaticAliasTable<3>::make({70, 25, 5}).value();
    for (int i = 0; i < 50000; ++i) {
      h.w(a(r));
      h.w(b(r));
      h.w(*d(r));
      h.w(s(r));
      h.w(*r.weighted_index(w));
    }
    {
      for (auto x : *r.weighted_sample(std::array{1, 2, 3, 4, 5, 6}, w, 4))
        h.w(static_cast<u64>(x));
    }
    h.out("weighted");
  }
  {
    auto p = r.poisson_disk(100, 70, 1.3).value();
    for (auto &q : p)
      h.a(q);
    h.out("disk");
  }
  {
    for (int i = 0; i < 200; ++i) {
      h.s(r.string(37));
      h.s(r.string(9, "абв"));
      h.s(*r.password(12));
      h.s(r.nanoid());
      h.s(r.hex(11));
      h.s(r.uuid_v4().to_string());
      h.s(r.ulid(std::chrono::sys_time<std::chrono::milliseconds>{
          std::chrono::milliseconds{123456}}));
      for (auto b : r.bytes(13))
        h.w((unsigned)b);
      std::vector<int> v{1, 2, 3, 4, 5, 6, 7};
      r.shuffle(v);
      for (int x : v)
        h.w(static_cast<u64>(x));
      for (auto x : r.sample(v, 3))
        h.w(static_cast<u64>(x));
      for (auto x : r.distinct(-50, 50, 9))
        h.w(static_cast<u64>(x));
      h.w(r.bits<100>().count());
    }
    h.s(r.save());
    h.out("misc");
  }
  {
    rnd::Rng<rnd::Pcg32> p{1};
    rnd::Rng<rnd::ChaCha8> c{2};
    rnd::Rng<rnd::Xoshiro256x4> q{3};
    rnd::Rng<rnd::SplitMix64> m{4};
    rnd::Rng<std::mt19937> t{5};
    for (int i = 0; i < 10000; ++i) {
      h.w(p.next_u64());
      h.w(c.next_u64());
      h.w(q.next_u64());
      h.w(m.next_u64());
      h.w(t.next_u64());
    }
    auto cs = c.split();
    h.w(cs());
    auto st = r.stream("loot");
    h.w(st());
    h.w(r.jumped()());
    h.w(r.split()());
    rnd::Xoshiro256x4 x{9};
    std::vector<u64> v(1003);
    x.fill(v);
    for (auto e : v)
      h.w(e);
    std::vector<double> d(777);
    x.fill_unit(d);
    h.a(d);
    h.out("engines");
  }
}
