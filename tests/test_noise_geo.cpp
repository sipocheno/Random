#include "test_common.hpp"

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

void test_noise() {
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

void test_geometry() {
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

