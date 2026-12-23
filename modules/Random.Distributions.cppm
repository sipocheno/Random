
export module Random:distributions;

import std;
import :core;
import :tables;
import :rng;

#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(_MSC_VER)
#pragma fp_contract(off)
#endif

export namespace rnd::detail {

// Exact Stirling error term for ln(k!) used by Binomial BTRS.
inline double stirling_tail(double k) noexcept {
  const double next = k + 1.0;
  if (k < 10.0)
    return log_factorial(k) -
           (mul(k + 0.5, math::log(next)) - next +
            mul(0.5, math::log(2.0 * std::numbers::pi)));
  const double square = mul(next, next);
  return (1.0 / 12.0 - (1.0 / 360.0 - 1.0 / 1260.0 / square) / square) / next;
}

// Precomputed Marsaglia-Tsang Gamma(shape, 1) log-space sampler (exact match
// with Rng::log_gamma_draw()).
struct CachedLogGamma {
  double shape = 1.0;
  double d = 0.0;
  double c = 0.0;
  bool boost_needed = false;
  bool is_huge = false;

  explicit CachedLogGamma(double s) noexcept : shape{s} {
    if (s > 1e10) {
      is_huge = true;
      return;
    }
    double eff = s;
    if (s < 1.0) {
      boost_needed = true;
      eff += 1.0;
    }
    d = eff - 1.0 / 3.0;
    c = 1.0 / std::sqrt(mul(9.0, d));
  }

  template <std::uniform_random_bit_generator G>
  [[nodiscard]] double draw_huge(G &g) const {
    const double z = inverse_normal_cdf(open_unit(draw_u64(g)));
    return shape + mul(std::sqrt(shape), z);
  }

  template <std::uniform_random_bit_generator G>
  [[nodiscard]] double draw_log(G &g) const {
    if (is_huge)
      return math::log(draw_huge(g));
    const double boost =
        boost_needed ? math::log(1.0 - to_unit<double>(draw_u64(g))) / shape
                     : 0.0;
    for (;;) {
      const double x = inverse_normal_cdf(open_unit(draw_u64(g)));
      double v = 1.0 + mul(c, x);
      if (v <= 0.0)
        continue;
      v = mul(mul(v, v), v);
      const double u = 1.0 - to_unit<double>(draw_u64(g));
      if (math::log(u) <
          mul(0.5 * x, x) + mul(d, 1.0 - v + math::log(v)))
        return math::log(mul(d, v)) + boost;
    }
  }
};

// Bit-exact 256-level Ziggurat tables computed once using rnd::math (no libm
// divergence between platforms).
struct ZigguratTables {
  std::array<double, 256> kx{}; // x[i]; i=0 is bottom virtual width v/f(r)
  std::array<double, 257> ky{}; // y[i] = f(x[i]), ky[256] = 1.0
  std::array<double, 256> kr{}; // kx[i+1] / kx[i] (for i=0..254)
  double r_tail = 0.0;

  std::array<double, 256> ex{}; // x[i]; i=0 is bottom virtual width v/f(r)
  std::array<double, 257> ey{}; // y[i] = exp(-x[i]), ey[256] = 1.0
  std::array<double, 256> er{}; // ex[i+1] / ex[i] (for i=0..254)
  double e_tail = 0.0;

  ZigguratTables() noexcept {
    // Canonical Marsaglia-Tsang Ziggurat (N = 256):
    //   strip 0       = bottom rectangle [0, r] x [0, f(r)] + tail x > r
    //   strip 1..254  = rectangle [0, x[i]] x [y[i], y[i+1]]
    //   strip 255     = top cap [0, x[255]] x [y[255], 1]
    constexpr double r_norm = 3.6541528853610088;
    constexpr double v_norm = 0.00492867323399;
    r_tail = r_norm;
    ky[0] = 0.0;
    ky[1] = math::exp(mul(-0.5 * r_norm, r_norm));
    kx[1] = r_norm;
    kx[0] = v_norm / ky[1];
    for (std::size_t i = 2; i < 256; ++i) {
      ky[i] = ky[i - 1] + v_norm / kx[i - 1];
      kx[i] = std::sqrt(mul(-2.0, math::log(ky[i])));
    }
    ky[256] = 1.0;
    for (std::size_t i = 0; i < 255; ++i)
      kr[i] = kx[i + 1] / kx[i];
    kr[255] = 0.0;

    constexpr double r_exp = 7.69711747013104972;
    constexpr double v_exp = 0.0039496598225815571993;
    e_tail = r_exp;
    ey[0] = 0.0;
    ey[1] = math::exp(-r_exp);
    ex[1] = r_exp;
    ex[0] = v_exp / ey[1];
    for (std::size_t i = 2; i < 256; ++i) {
      ey[i] = ey[i - 1] + v_exp / ex[i - 1];
      ex[i] = -math::log(ey[i]);
    }
    ey[256] = 1.0;
    for (std::size_t i = 0; i < 255; ++i)
      er[i] = ex[i + 1] / ex[i];
    er[255] = 0.0;
  }
};

inline const ZigguratTables &ziggurat_tables() noexcept {
  static const ZigguratTables tables;
  return tables;
}

} // namespace rnd::detail

export namespace rnd::dist {

class Uniform {
public:
  using result_type = double;
  [[nodiscard]] static std::expected<Uniform, Error> make(double lo,
                                                          double hi) {
    if (!(lo <= hi && detail::is_finite(lo) && detail::is_finite(hi)))
      return std::unexpected{Error::out_of_range};
    return Uniform{lo, hi};
  }
  template <std::uniform_random_bit_generator G>
  [[nodiscard]] double operator()(G &rng) const {
    if constexpr (detail::is_rnd_rng_v<std::remove_cvref_t<G>>)
      return rng.real(lo_, hi_);
    else {
      Rng<detail::RefEngine<G>> w{detail::RefEngine<G>{&rng}};
      return w.real(lo_, hi_);
    }
  }
  [[nodiscard]] double lo() const noexcept { return lo_; }
  [[nodiscard]] double hi() const noexcept { return hi_; }
  [[nodiscard]] double mean() const noexcept { return 0.5 * (lo_ + hi_); }
  [[nodiscard]] double variance() const noexcept {
    const double d = hi_ - lo_;
    return detail::mul(d, d) / 12.0;
  }
  friend constexpr bool operator==(const Uniform &a,
                                   const Uniform &b) noexcept {
    return a.lo_ == b.lo_ && a.hi_ == b.hi_;
  }

private:
  Uniform(double lo, double hi) : lo_{lo}, hi_{hi} {}
  double lo_, hi_;
};

class Normal {
public:
  using result_type = double;
  [[nodiscard]] static std::expected<Normal, Error> make(double mean = 0.0,
                                                         double stddev = 1.0) {
    if (!(stddev >= 0.0 && detail::is_finite(stddev) &&
          detail::is_finite(mean)))
      return std::unexpected{Error::out_of_range};
    return Normal{mean, stddev};
  }
  template <std::uniform_random_bit_generator G>
  [[nodiscard]] double operator()(G &rng) const {
    if constexpr (detail::is_rnd_rng_v<std::remove_cvref_t<G>>)
      return rng.normal(mean_, stddev_);
    else {
      Rng<detail::RefEngine<G>> w{detail::RefEngine<G>{&rng}};
      return w.normal(mean_, stddev_);
    }
  }
  [[nodiscard]] double mean() const noexcept { return mean_; }
  [[nodiscard]] double stddev() const noexcept { return stddev_; }
  [[nodiscard]] double variance() const noexcept {
    return detail::mul(stddev_, stddev_);
  }
  friend constexpr bool operator==(const Normal &a, const Normal &b) noexcept {
    return a.mean_ == b.mean_ && a.stddev_ == b.stddev_;
  }

private:
  Normal(double mean, double stddev) : mean_{mean}, stddev_{stddev} {}
  double mean_, stddev_;
};

class Exponential {
public:
  using result_type = double;
  [[nodiscard]] static std::expected<Exponential, Error>
  make(double lambda = 1.0) {
    if (!(lambda > 0.0 && detail::is_finite(lambda)))
      return std::unexpected{Error::out_of_range};
    return Exponential{lambda};
  }
  template <std::uniform_random_bit_generator G>
  [[nodiscard]] double operator()(G &rng) const {
    if constexpr (detail::is_rnd_rng_v<std::remove_cvref_t<G>>)
      return rng.exponential(lambda_);
    else {
      Rng<detail::RefEngine<G>> w{detail::RefEngine<G>{&rng}};
      return w.exponential(lambda_);
    }
  }
  [[nodiscard]] double lambda() const noexcept { return lambda_; }
  [[nodiscard]] double mean() const noexcept { return 1.0 / lambda_; }
  [[nodiscard]] double variance() const noexcept {
    return 1.0 / detail::mul(lambda_, lambda_);
  }
  [[nodiscard]] double pdf(double x) const noexcept {
    return x < 0.0 ? 0.0 : detail::mul(lambda_, math::exp(detail::mul(-lambda_, x)));
  }
  [[nodiscard]] double cdf(double x) const noexcept {
    return x < 0.0 ? 0.0 : -math::expm1(detail::mul(-lambda_, x));
  }
  friend constexpr bool operator==(const Exponential &a,
                                   const Exponential &b) noexcept {
    return a.lambda_ == b.lambda_;
  }

private:
  explicit Exponential(double lambda) : lambda_{lambda} {}
  double lambda_;
};

class Poisson {
public:
  using result_type = std::uint64_t;
  [[nodiscard]] static std::expected<Poisson, Error> make(double mean) {
    if (!(mean >= 0.0 && mean <= 1e9))
      return std::unexpected{Error::out_of_range};
    return Poisson{mean};
  }
  template <std::uniform_random_bit_generator G>
  [[nodiscard]] std::uint64_t operator()(G &rng) const {
    if (mean_ == 0.0)
      return 0;
    if (mean_ < 30.0) {
      std::uint64_t k = 0;
      for (double p = detail::to_unit<double>(detail::draw_u64(rng));
           p > limit_;
           p = detail::mul(p, detail::to_unit<double>(detail::draw_u64(rng))))
        ++k;
      return k;
    }
    for (;;) {
      const double u = detail::open_unit(detail::draw_u64(rng)) - 0.5;
      const double v = detail::open_unit(detail::draw_u64(rng));
      const double us = 0.5 - std::fabs(u);
      const double k =
          std::floor(detail::mul(2.0 * a_ / us + b_, u) + mean_ + 0.43);
      if (us >= 0.07 && v <= v_r_)
        return static_cast<std::uint64_t>(k);
      if (k < 0.0 || (us < 0.013 && v > us))
        continue;
      if (math::log(detail::mul(v, inv_alpha_) /
                    (a_ / detail::mul(us, us) + b_)) <=
          detail::mul(k, log_mean_) - mean_ - detail::log_factorial(k))
        return static_cast<std::uint64_t>(k);
    }
  }
  [[nodiscard]] double mean() const noexcept { return mean_; }
  [[nodiscard]] double variance() const noexcept { return mean_; }
  friend constexpr bool operator==(const Poisson &a,
                                   const Poisson &b) noexcept {
    return a.mean_ == b.mean_;
  }

private:
  explicit Poisson(double mean) noexcept : mean_{mean} {
    if (mean == 0.0)
      return;
    if (mean < 30.0) {
      limit_ = math::exp(-mean);
    } else {
      b_ = 0.931 + detail::mul(2.53, std::sqrt(mean));
      a_ = -0.059 + detail::mul(0.02483, b_);
      inv_alpha_ = 1.1239 + 1.1328 / (b_ - 3.4);
      v_r_ = 0.9277 - 3.6224 / (b_ - 2.0);
      log_mean_ = math::log(mean);
    }
  }
  double mean_ = 0.0;
  double limit_ = 0.0;
  double b_ = 0.0, a_ = 0.0, inv_alpha_ = 0.0, v_r_ = 0.0, log_mean_ = 0.0;
};

class Binomial {
public:
  using result_type = std::uint64_t;
  [[nodiscard]] static std::expected<Binomial, Error> make(std::uint64_t trials,
                                                           double p) {
    if (trials > 1'000'000'000 || !(p >= 0.0 && p <= 1.0))
      return std::unexpected{Error::out_of_range};
    return Binomial{trials, p};
  }
  template <std::uniform_random_bit_generator G>
  [[nodiscard]] std::uint64_t operator()(G &rng) const {
    if (q_ == 0.0 || trials_ == 0)
      return flipped_ ? trials_ : 0;
    const double n = static_cast<double>(trials_);
    std::uint64_t k = 0;
    if (small_mean_) {
      for (;;) {
        double u = detail::to_unit<double>(detail::draw_u64(rng));
        double mass = first_;
        bool found = false;
        for (std::uint64_t i = 0; i <= std::min<std::uint64_t>(trials_, 200);
             ++i) {
          if (u < mass) {
            k = i;
            found = true;
            break;
          }
          u -= mass;
          mass = detail::mul(
              mass, detail::mul(odds_, static_cast<double>(trials_ - i)) /
                        static_cast<double>(i + 1));
        }
        if (found)
          break;
      }
    } else {
      using detail::mul;
      for (;;) {
        const double u = detail::open_unit(detail::draw_u64(rng)) - 0.5;
        const double v = detail::open_unit(detail::draw_u64(rng));
        const double us = 0.5 - std::fabs(u);
        const double kf = std::floor(mul(2.0 * a_ / us + b_, u) + c_);
        if (!(kf >= 0.0 && kf <= n))
          continue;
        if (us >= 0.07 && v <= v_r_) {
          k = static_cast<std::uint64_t>(kf);
          break;
        }
        const double bound =
            mode_log_term_ +
            mul(n + 1.0, math::log((n - mode_ + 1.0) / (n - kf + 1.0))) +
            mul(kf + 0.5, math::log(mul(odds_, n - kf + 1.0) / (kf + 1.0))) +
            tail_sum_ - detail::stirling_tail(kf) -
            detail::stirling_tail(n - kf);
        if (math::log(mul(v, alpha_) / (a_ / mul(us, us) + b_)) <= bound) {
          k = static_cast<std::uint64_t>(kf);
          break;
        }
      }
    }
    return flipped_ ? trials_ - k : k;
  }
  [[nodiscard]] std::uint64_t trials() const noexcept { return trials_; }
  [[nodiscard]] double p() const noexcept { return p_; }
  [[nodiscard]] double mean() const noexcept {
    return detail::mul(static_cast<double>(trials_), p_);
  }
  [[nodiscard]] double variance() const noexcept {
    return detail::mul(detail::mul(static_cast<double>(trials_), p_), 1.0 - p_);
  }
  friend constexpr bool operator==(const Binomial &a,
                                   const Binomial &b) noexcept {
    return a.trials_ == b.trials_ && a.p_ == b.p_;
  }

private:
  Binomial(std::uint64_t trials, double p) noexcept
      : trials_{trials}, p_{p}, flipped_{p > 0.5}, q_{p > 0.5 ? 1.0 - p : p} {
    if (q_ == 0.0 || trials == 0)
      return;
    using detail::mul;
    const double n = static_cast<double>(trials);
    odds_ = q_ / (1.0 - q_);
    small_mean_ = mul(n, q_) < 15.0;
    if (small_mean_) {
      first_ = math::exp(mul(n, math::log1p(-q_)));
    } else {
      const double deviation = std::sqrt(mul(mul(n, q_), 1.0 - q_));
      b_ = 1.15 + mul(2.53, deviation);
      a_ = -0.0873 + mul(0.0248, b_) + mul(0.01, q_);
      c_ = mul(n, q_) + 0.5;
      v_r_ = 0.92 - 4.2 / b_;
      alpha_ = mul(2.83 + 5.1 / b_, deviation);
      mode_ = std::floor(mul(n + 1.0, q_));
      mode_log_term_ = mul(
          mode_ + 0.5, math::log((mode_ + 1.0) / mul(odds_, n - mode_ + 1.0)));
      tail_sum_ = detail::stirling_tail(mode_) +
                  detail::stirling_tail(n - mode_);
    }
  }
  std::uint64_t trials_ = 0;
  double p_ = 0.0;
  bool flipped_ = false;
  bool small_mean_ = true;
  double q_ = 0.0, odds_ = 0.0, first_ = 0.0;
  double b_ = 0.0, a_ = 0.0, c_ = 0.0, v_r_ = 0.0, alpha_ = 0.0;
  double mode_ = 0.0, mode_log_term_ = 0.0, tail_sum_ = 0.0;
};

class Gamma {
public:
  using result_type = double;
  [[nodiscard]] static std::expected<Gamma, Error> make(double shape,
                                                        double scale = 1.0) {
    if (!detail::valid_shape(shape) || !detail::positive(scale))
      return std::unexpected{Error::out_of_range};
    return Gamma{shape, scale};
  }
  template <std::uniform_random_bit_generator G>
  [[nodiscard]] double operator()(G &rng) const {
    if (cached_.is_huge)
      return detail::mul(cached_.draw_huge(rng), scale_);
    return detail::mul(math::exp(cached_.draw_log(rng)), scale_);
  }
  [[nodiscard]] double shape() const noexcept { return shape_; }
  [[nodiscard]] double scale() const noexcept { return scale_; }
  [[nodiscard]] double mean() const noexcept {
    return detail::mul(shape_, scale_);
  }
  [[nodiscard]] double variance() const noexcept {
    return detail::mul(detail::mul(shape_, scale_), scale_);
  }
  friend constexpr bool operator==(const Gamma &a, const Gamma &b) noexcept {
    return a.shape_ == b.shape_ && a.scale_ == b.scale_;
  }

private:
  Gamma(double shape, double scale) noexcept
      : shape_{shape}, scale_{scale}, cached_{shape} {}
  double shape_, scale_;
  detail::CachedLogGamma cached_;
};

class Weibull {
public:
  using result_type = double;
  [[nodiscard]] static std::expected<Weibull, Error> make(double shape,
                                                          double scale = 1.0) {
    if (!(shape > 0.0 && detail::is_finite(shape) && scale > 0.0 &&
          detail::is_finite(scale)))
      return std::unexpected{Error::out_of_range};
    return Weibull{shape, scale};
  }
  template <std::uniform_random_bit_generator G>
  [[nodiscard]] double operator()(G &rng) const {
    const double e =
        -math::log(1.0 - detail::to_unit<double>(detail::draw_u64(rng)));
    return e > 0.0 ? detail::mul(scale_, math::exp(math::log(e) / shape_))
                   : 0.0;
  }
  [[nodiscard]] double shape() const noexcept { return shape_; }
  [[nodiscard]] double scale() const noexcept { return scale_; }
  friend constexpr bool operator==(const Weibull &a,
                                   const Weibull &b) noexcept {
    return a.shape_ == b.shape_ && a.scale_ == b.scale_;
  }

private:
  Weibull(double shape, double scale) : shape_{shape}, scale_{scale} {}
  double shape_, scale_;
};

class Cauchy {
public:
  using result_type = double;
  [[nodiscard]] static std::expected<Cauchy, Error> make(double location = 0.0,
                                                         double scale = 1.0) {
    if (!(scale > 0.0 && detail::is_finite(scale) &&
          detail::is_finite(location)))
      return std::unexpected{Error::out_of_range};
    return Cauchy{location, scale};
  }
  template <std::uniform_random_bit_generator G>
  [[nodiscard]] double operator()(G &rng) const {
    // tan of a uniform angle in (-pi/2, pi/2); the cell midpoint avoids the
    // poles.
    const double u = detail::open_unit(detail::draw_u64(rng));
    const double angle = detail::mul(std::numbers::pi, u - 0.5);
    return location_ + detail::mul(scale_, math::sin(angle) / math::cos(angle));
  }
  [[nodiscard]] double location() const noexcept { return location_; }
  [[nodiscard]] double scale() const noexcept { return scale_; }
  friend constexpr bool operator==(const Cauchy &a, const Cauchy &b) noexcept {
    return a.location_ == b.location_ && a.scale_ == b.scale_;
  }

private:
  Cauchy(double location, double scale) : location_{location}, scale_{scale} {}
  double location_, scale_;
};

class LogNormal {
public:
  using result_type = double;
  [[nodiscard]] static std::expected<LogNormal, Error>
  make(double mu = 0.0, double sigma = 1.0) {
    if (!(sigma >= 0.0 && detail::is_finite(sigma) && detail::is_finite(mu)))
      return std::unexpected{Error::out_of_range};
    return LogNormal{mu, sigma};
  }
  template <std::uniform_random_bit_generator G>
  [[nodiscard]] double operator()(G &rng) const {
    if constexpr (detail::is_rnd_rng_v<std::remove_cvref_t<G>>)
      return rng.log_normal(mu_, sigma_);
    else {
      Rng<detail::RefEngine<G>> w{detail::RefEngine<G>{&rng}};
      return w.log_normal(mu_, sigma_);
    }
  }
  [[nodiscard]] double mu() const noexcept { return mu_; }
  [[nodiscard]] double sigma() const noexcept { return sigma_; }
  friend constexpr bool operator==(const LogNormal &a,
                                   const LogNormal &b) noexcept {
    return a.mu_ == b.mu_ && a.sigma_ == b.sigma_;
  }

private:
  LogNormal(double mu, double sigma) : mu_{mu}, sigma_{sigma} {}
  double mu_, sigma_;
};

class Beta {
public:
  using result_type = double;
  [[nodiscard]] static std::expected<Beta, Error> make(double a, double b) {
    if (!detail::valid_shape(a) || !detail::valid_shape(b))
      return std::unexpected{Error::out_of_range};
    return Beta{a, b};
  }
  template <std::uniform_random_bit_generator G>
  [[nodiscard]] double operator()(G &rng) const {
    if constexpr (detail::is_rnd_rng_v<std::remove_cvref_t<G>>)
      return *rng.beta(a_, b_);
    else {
      Rng<detail::RefEngine<G>> w{detail::RefEngine<G>{&rng}};
      return *w.beta(a_, b_);
    }
  }
  [[nodiscard]] double a() const noexcept { return a_; }
  [[nodiscard]] double b() const noexcept { return b_; }
  [[nodiscard]] double mean() const noexcept { return a_ / (a_ + b_); }
  [[nodiscard]] double variance() const noexcept {
    const double s = a_ + b_;
    return detail::mul(a_, b_) / detail::mul(detail::mul(s, s), s + 1.0);
  }
  friend constexpr bool operator==(const Beta &a, const Beta &b) noexcept {
    return a.a_ == b.a_ && a.b_ == b.b_;
  }

private:
  Beta(double a, double b) : a_{a}, b_{b} {}
  double a_, b_;
};

class Geometric {
public:
  using result_type = std::uint64_t;
  [[nodiscard]] static std::expected<Geometric, Error> make(double p) {
    if (!(p > 0.0 && p <= 1.0))
      return std::unexpected{Error::out_of_range};
    return Geometric{p};
  }
  template <std::uniform_random_bit_generator G>
  [[nodiscard]] std::uint64_t operator()(G &rng) const {
    if (p_ == 1.0)
      return 0;
    const double v = std::floor(
        math::log(1.0 - detail::to_unit<double>(detail::draw_u64(rng))) *
        inv_log1p_neg_p_);
    if (v >= 0x1p64)
      return std::numeric_limits<std::uint64_t>::max();
    return static_cast<std::uint64_t>(v);
  }
  [[nodiscard]] double p() const noexcept { return p_; }
  [[nodiscard]] double mean() const noexcept { return (1.0 - p_) / p_; }
  [[nodiscard]] double variance() const noexcept {
    return (1.0 - p_) / detail::mul(p_, p_);
  }
  friend constexpr bool operator==(const Geometric &a,
                                   const Geometric &b) noexcept {
    return a.p_ == b.p_;
  }

private:
  explicit Geometric(double p) noexcept
      : p_{p}, inv_log1p_neg_p_{p == 1.0 ? 0.0 : 1.0 / math::log1p(-p)} {}
  double p_;
  double inv_log1p_neg_p_;
};

class Bernoulli {
public:
  using result_type = bool;
  [[nodiscard]] static std::expected<Bernoulli, Error> make(double p = 0.5) {
    if (!(p >= 0.0 && p <= 1.0))
      return std::unexpected{Error::out_of_range};
    return Bernoulli{p};
  }
  template <std::uniform_random_bit_generator G>
  [[nodiscard]] bool operator()(G &rng) const {
    if (p_ == 0.0)
      return false;
    if (p_ == 1.0)
      return true;
    return detail::to_unit<double>(detail::draw_u64(rng)) < p_;
  }
  [[nodiscard]] double p() const noexcept { return p_; }
  [[nodiscard]] double mean() const noexcept { return p_; }
  [[nodiscard]] double variance() const noexcept {
    return detail::mul(p_, 1.0 - p_);
  }
  friend constexpr bool operator==(const Bernoulli &a,
                                   const Bernoulli &b) noexcept {
    return a.p_ == b.p_;
  }

private:
  explicit Bernoulli(double p) : p_{p} {}
  double p_;
};

template <integer_type T> class UniformInt {
public:
  using result_type = T;
  [[nodiscard]] static std::expected<UniformInt, Error> make(T lo, T hi) {
    if (hi < lo)
      return std::unexpected{Error::out_of_range};
    return UniformInt{lo, hi};
  }
  template <std::uniform_random_bit_generator G>
  [[nodiscard]] T operator()(G &rng) const {
    const std::uint64_t span =
        static_cast<std::uint64_t>(hi_) - static_cast<std::uint64_t>(lo_);
    const std::uint64_t offset =
        span == std::numeric_limits<std::uint64_t>::max()
            ? detail::draw_u64(rng)
            : detail::bounded(rng, span + 1);
    return static_cast<T>(static_cast<std::uint64_t>(lo_) + offset);
  }
  [[nodiscard]] T lo() const noexcept { return lo_; }
  [[nodiscard]] T hi() const noexcept { return hi_; }
  friend constexpr bool operator==(const UniformInt &a,
                                   const UniformInt &b) noexcept {
    return a.lo_ == b.lo_ && a.hi_ == b.hi_;
  }

private:
  UniformInt(T lo, T hi) : lo_{lo}, hi_{hi} {}
  T lo_, hi_;
};

class NegativeBinomial {
public:
  using result_type = std::uint64_t;
  [[nodiscard]] static std::expected<NegativeBinomial, Error> make(double r,
                                                                   double p) {
    if (!detail::valid_shape(r) || !(p > 0.0 && p <= 1.0))
      return std::unexpected{Error::out_of_range};
    if (p < 1.0 && !detail::positive((1.0 - p) / p))
      return std::unexpected{Error::out_of_range};
    return NegativeBinomial{r, p};
  }
  template <std::uniform_random_bit_generator G>
  [[nodiscard]] std::uint64_t operator()(G &rng) const {
    if constexpr (detail::is_rnd_rng_v<std::remove_cvref_t<G>>)
      return *rng.negative_binomial(r_, p_);
    else {
      Rng<detail::RefEngine<G>> w{detail::RefEngine<G>{&rng}};
      return *w.negative_binomial(r_, p_);
    }
  }
  [[nodiscard]] double r() const noexcept { return r_; }
  [[nodiscard]] double p() const noexcept { return p_; }
  friend constexpr bool operator==(const NegativeBinomial &a,
                                   const NegativeBinomial &b) noexcept {
    return a.r_ == b.r_ && a.p_ == b.p_;
  }

private:
  NegativeBinomial(double r, double p) : r_{r}, p_{p} {}
  double r_, p_;
};

class ChiSquared {
public:
  using result_type = double;
  [[nodiscard]] static std::expected<ChiSquared, Error> make(double k) {
    if (!detail::valid_shape(k / 2.0))
      return std::unexpected{Error::out_of_range};
    return ChiSquared{k};
  }
  template <std::uniform_random_bit_generator G>
  [[nodiscard]] double operator()(G &rng) const {
    if constexpr (detail::is_rnd_rng_v<std::remove_cvref_t<G>>)
      return *rng.chi_squared(k_);
    else {
      Rng<detail::RefEngine<G>> w{detail::RefEngine<G>{&rng}};
      return *w.chi_squared(k_);
    }
  }
  [[nodiscard]] double k() const noexcept { return k_; }
  friend constexpr bool operator==(const ChiSquared &a,
                                   const ChiSquared &b) noexcept {
    return a.k_ == b.k_;
  }

private:
  explicit ChiSquared(double k) : k_{k} {}
  double k_;
};

class StudentT {
public:
  using result_type = double;
  [[nodiscard]] static std::expected<StudentT, Error> make(double nu) {
    if (!detail::valid_shape(nu / 2.0))
      return std::unexpected{Error::out_of_range};
    return StudentT{nu};
  }
  template <std::uniform_random_bit_generator G>
  [[nodiscard]] double operator()(G &rng) const {
    if constexpr (detail::is_rnd_rng_v<std::remove_cvref_t<G>>)
      return *rng.student_t(nu_);
    else {
      Rng<detail::RefEngine<G>> w{detail::RefEngine<G>{&rng}};
      return *w.student_t(nu_);
    }
  }
  [[nodiscard]] double nu() const noexcept { return nu_; }
  friend constexpr bool operator==(const StudentT &a,
                                   const StudentT &b) noexcept {
    return a.nu_ == b.nu_;
  }

private:
  explicit StudentT(double nu) : nu_{nu} {}
  double nu_;
};

class Zipf {
public:
  using result_type = std::uint64_t;
  [[nodiscard]] static std::expected<Zipf, Error> make(std::uint64_t n,
                                                       double exponent = 1.0) {
    if (n == 0 || n > (std::uint64_t{1} << 52) ||
        !(exponent > 0.0 && exponent <= 100.0))
      return std::unexpected{Error::out_of_range};
    return Zipf{n, exponent};
  }
  template <std::uniform_random_bit_generator G>
  [[nodiscard]] std::uint64_t operator()(G &rng) const {
    for (;;) {
      const double u =
          high_ + detail::mul(detail::open_unit(detail::draw_u64(rng)),
                              low_ - high_);
      const double x = inverse(u);
      const double k = std::clamp(std::floor(x + 0.5), 1.0, last_);
      if ((detail::is_finite(x) && k - x <= squeeze_) ||
          u >= integral(k + 0.5) - h(k))
        return static_cast<std::uint64_t>(k);
    }
  }
  [[nodiscard]] std::uint64_t n() const noexcept { return n_; }
  [[nodiscard]] double exponent() const noexcept { return exponent_; }
  friend constexpr bool operator==(const Zipf &a, const Zipf &b) noexcept {
    return a.n_ == b.n_ && a.exponent_ == b.exponent_;
  }

private:
  double h(double x) const noexcept {
    return math::exp(detail::mul(-exponent_, math::log(x)));
  }
  double integral(double x) const noexcept {
    const double lx = math::log(x);
    return detail::mul(detail::expm1_over(detail::mul(one_minus_exp_, lx)), lx);
  }
  double inverse(double x) const noexcept {
    const double t = std::max(detail::mul(x, one_minus_exp_), -1.0);
    return math::exp(detail::mul(detail::log1p_over(t), x));
  }
  Zipf(std::uint64_t n, double exponent) noexcept
      : n_{n}, exponent_{exponent}, last_{static_cast<double>(n)},
        one_minus_exp_{1.0 - exponent} {
    low_ = integral(1.5) - 1.0;
    high_ = integral(last_ + 0.5);
    squeeze_ = 2.0 - inverse(integral(2.5) - h(2.0));
  }
  std::uint64_t n_;
  double exponent_, last_, one_minus_exp_, low_, high_, squeeze_;
};

class Laplace {
public:
  using result_type = double;
  [[nodiscard]] static std::expected<Laplace, Error> make(double location = 0.0,
                                                          double scale = 1.0) {
    if (!detail::is_finite(location) || !detail::positive(scale))
      return std::unexpected{Error::out_of_range};
    return Laplace{location, scale};
  }
  template <std::uniform_random_bit_generator G>
  [[nodiscard]] double operator()(G &rng) const {
    const double u = detail::open_unit(detail::draw_u64(rng)) - 0.5;
    const double step =
        detail::mul(scale_, math::log(1.0 - 2.0 * std::fabs(u)));
    return u < 0.0 ? location_ + step : location_ - step;
  }
  [[nodiscard]] double location() const noexcept { return location_; }
  [[nodiscard]] double scale() const noexcept { return scale_; }
  friend constexpr bool operator==(const Laplace &a,
                                   const Laplace &b) noexcept {
    return a.location_ == b.location_ && a.scale_ == b.scale_;
  }

private:
  Laplace(double location, double scale) : location_{location}, scale_{scale} {}
  double location_, scale_;
};

class Pareto {
public:
  using result_type = double;
  [[nodiscard]] static std::expected<Pareto, Error> make(double scale = 1.0,
                                                         double shape = 1.0) {
    if (!detail::positive(scale) || !detail::positive(shape))
      return std::unexpected{Error::out_of_range};
    return Pareto{scale, shape};
  }
  template <std::uniform_random_bit_generator G>
  [[nodiscard]] double operator()(G &rng) const {
    const double u = 1.0 - detail::to_unit<double>(detail::draw_u64(rng));
    return detail::mul(scale_, math::exp(-math::log(u) / shape_));
  }
  [[nodiscard]] double scale() const noexcept { return scale_; }
  [[nodiscard]] double shape() const noexcept { return shape_; }
  friend constexpr bool operator==(const Pareto &a, const Pareto &b) noexcept {
    return a.scale_ == b.scale_ && a.shape_ == b.shape_;
  }

private:
  Pareto(double scale, double shape) : scale_{scale}, shape_{shape} {}
  double scale_, shape_;
};

class Rayleigh {
public:
  using result_type = double;
  [[nodiscard]] static std::expected<Rayleigh, Error> make(double scale = 1.0) {
    if (!detail::positive(scale))
      return std::unexpected{Error::out_of_range};
    return Rayleigh{scale};
  }
  template <std::uniform_random_bit_generator G>
  [[nodiscard]] double operator()(G &rng) const {
    const double u = 1.0 - detail::to_unit<double>(detail::draw_u64(rng));
    return detail::mul(scale_, std::sqrt(0.0 - 2.0 * math::log(u)));
  }
  [[nodiscard]] double scale() const noexcept { return scale_; }
  friend constexpr bool operator==(const Rayleigh &a,
                                   const Rayleigh &b) noexcept {
    return a.scale_ == b.scale_;
  }

private:
  explicit Rayleigh(double scale) : scale_{scale} {}
  double scale_;
};

class Triangular {
public:
  using result_type = double;
  [[nodiscard]] static std::expected<Triangular, Error>
  make(double lo, double mode, double hi) {
    if (!(lo <= mode && mode <= hi && detail::is_finite(hi - lo)))
      return std::unexpected{Error::out_of_range};
    return Triangular{lo, mode, hi};
  }
  template <std::uniform_random_bit_generator G>
  [[nodiscard]] double operator()(G &rng) const {
    if (lo_ == hi_)
      return lo_;
    const double u = detail::to_unit<double>(detail::draw_u64(rng));
    const double result =
        u < rise_
            ? lo_ + detail::mul(width_, std::sqrt(detail::mul(u, rise_)))
            : hi_ - detail::mul(width_, std::sqrt(detail::mul(1.0 - u, fall_)));
    return std::clamp(result, lo_, hi_);
  }
  [[nodiscard]] double lo() const noexcept { return lo_; }
  [[nodiscard]] double mode() const noexcept { return mode_; }
  [[nodiscard]] double hi() const noexcept { return hi_; }
  [[nodiscard]] double mean() const noexcept { return (lo_ + mode_ + hi_) / 3.0; }
  friend constexpr bool operator==(const Triangular &a,
                                   const Triangular &b) noexcept {
    return a.lo_ == b.lo_ && a.mode_ == b.mode_ && a.hi_ == b.hi_;
  }

private:
  Triangular(double lo, double mode, double hi) noexcept
      : lo_{lo}, mode_{mode}, hi_{hi}, width_{hi - lo},
        rise_{lo == hi ? 0.0 : (mode - lo) / (hi - lo)},
        fall_{lo == hi ? 0.0 : (hi - mode) / (hi - lo)} {}
  double lo_, mode_, hi_, width_, rise_, fall_;
};

/// Normal distribution truncated to [lo, hi] (allows -inf / +inf for
/// one-sided truncation). Uses Robert (1995) shifted-exponential / uniform
/// rejection with precomputed bounds and overflow-safe standardization.
class TruncatedNormal {
public:
  using result_type = double;
  [[nodiscard]] static std::expected<TruncatedNormal, Error>
  make(double mean, double stddev, double lo, double hi) {
    if (!detail::is_finite(mean) ||
        !(stddev >= 0.0 && detail::is_finite(stddev)) || !(lo <= hi) ||
        (lo == hi && !detail::is_finite(lo)))
      return std::unexpected{Error::out_of_range};
    return TruncatedNormal{mean, stddev, lo, hi};
  }
  template <std::uniform_random_bit_generator G>
  [[nodiscard]] double operator()(G &rng) const {
    if (lo_ == hi_)
      return lo_;
    if (stddev_ == 0.0)
      return std::clamp(mean_, lo_, hi_);
    if (a_ == std::numeric_limits<double>::infinity())
      return lo_;
    if (b_ == -std::numeric_limits<double>::infinity())
      return hi_;
    if (a_ == b_)
      return lo_;
    const double z =
        b_ < 0.0 ? -sample_positive_or_central(rng, -b_, -a_, inv_alpha_)
                 : sample_positive_or_central(rng, a_, b_, inv_alpha_);
    return std::clamp(mean_ + detail::mul(stddev_, z), lo_, hi_);
  }
  [[nodiscard]] double mean() const noexcept { return mean_; }
  [[nodiscard]] double stddev() const noexcept { return stddev_; }
  [[nodiscard]] double lo() const noexcept { return lo_; }
  [[nodiscard]] double hi() const noexcept { return hi_; }
  friend constexpr bool operator==(const TruncatedNormal &x,
                                   const TruncatedNormal &y) noexcept {
    return x.mean_ == y.mean_ && x.stddev_ == y.stddev_ && x.lo_ == y.lo_ &&
           x.hi_ == y.hi_;
  }

private:
  static double standardize(double bound, double mean, double stddev) noexcept {
    const double diff = bound - mean;
    if (!detail::is_finite(diff) && detail::is_finite(bound))
      return bound / stddev - mean / stddev;
    return diff / stddev;
  }

  TruncatedNormal(double mean, double stddev, double lo, double hi) noexcept
      : mean_{mean}, stddev_{stddev}, lo_{lo}, hi_{hi} {
    if (lo == hi || stddev == 0.0)
      return;
    a_ = standardize(lo, mean, stddev);
    b_ = standardize(hi, mean, stddev);
    const double eff_a = b_ < 0.0 ? -b_ : a_;
    if (eff_a > 0.0) {
      alpha_ = eff_a > 1e8 ? eff_a
                           : 0.5 * (eff_a +
                                    std::sqrt(detail::mul(eff_a, eff_a) + 4.0));
      inv_alpha_ = 1.0 / alpha_;
    }
  }

  template <std::uniform_random_bit_generator G>
  static double sample_positive_or_central(G &rng, double a, double b,
                                           double inv_alpha) {
    constexpr double sqrt_2pi = 2.5066282746310002416;
    if (a <= 0.0) {
      if (b - a >= sqrt_2pi) {
        for (;;) {
          const double z =
              detail::inverse_normal_cdf(detail::open_unit(detail::draw_u64(rng)));
          if (z >= a && z <= b)
            return z;
        }
      }
      for (;;) {
        const double z =
            a + detail::mul(b - a, detail::to_unit<double>(detail::draw_u64(rng)));
        if (detail::to_unit<double>(detail::draw_u64(rng)) <
            math::exp(detail::mul(-0.5 * z, z)))
          return z;
      }
    }
    if (b - a <= inv_alpha) {
      for (;;) {
        const double z =
            a + detail::mul(b - a, detail::to_unit<double>(detail::draw_u64(rng)));
        if (z == a)
          return a;
        if (detail::to_unit<double>(detail::draw_u64(rng)) <
            math::exp(detail::mul(-0.5 * (z - a), z + a)))
          return z;
      }
    }
    for (;;) {
      const double e = detail::mul(
          0.0 - math::log(1.0 - detail::to_unit<double>(detail::draw_u64(rng))),
          inv_alpha);
      const double z = a + e;
      if (z > b)
        continue;
      const double diff = e - inv_alpha;
      if (detail::to_unit<double>(detail::draw_u64(rng)) <
          math::exp(detail::mul(-0.5 * diff, diff)))
        return z;
    }
  }

  double mean_, stddev_, lo_, hi_;
  double a_ = 0.0, b_ = 0.0, alpha_ = 0.0, inv_alpha_ = 0.0;
};

/// Log-uniform (reciprocal) distribution on [lo, hi] with 0 < lo <= hi.
class LogUniform {
public:
  using result_type = double;
  [[nodiscard]] static std::expected<LogUniform, Error> make(double lo,
                                                             double hi) {
    if (!detail::positive(lo) || !detail::positive(hi) || !(lo <= hi))
      return std::unexpected{Error::out_of_range};
    return LogUniform{lo, hi};
  }
  template <std::uniform_random_bit_generator G>
  [[nodiscard]] double operator()(G &rng) const {
    if (lo_ == hi_)
      return lo_;
    const double u = detail::to_unit<double>(detail::draw_u64(rng));
    return std::clamp(math::exp(log_lo_ + detail::mul(u, log_span_)), lo_, hi_);
  }
  [[nodiscard]] double lo() const noexcept { return lo_; }
  [[nodiscard]] double hi() const noexcept { return hi_; }
  friend constexpr bool operator==(const LogUniform &a,
                                   const LogUniform &b) noexcept {
    return a.lo_ == b.lo_ && a.hi_ == b.hi_;
  }

private:
  LogUniform(double lo, double hi) noexcept
      : lo_{lo}, hi_{hi}, log_lo_{math::log(lo)},
        log_span_{math::log(hi) - math::log(lo)} {}
  double lo_, hi_, log_lo_, log_span_;
};

/// Von Mises (circular normal) distribution on [-pi, pi) with mean direction
/// `mu` and concentration `kappa >= 0` (Best & Fisher, 1979). kappa == 0 is
/// uniform on [-pi, pi).
class VonMises {
public:
  using result_type = double;
  [[nodiscard]] static std::expected<VonMises, Error> make(double mu,
                                                           double kappa) {
    if (!detail::is_finite(mu) || !detail::valid_weight(kappa))
      return std::unexpected{Error::out_of_range};
    return VonMises{mu, kappa};
  }
  template <std::uniform_random_bit_generator G>
  [[nodiscard]] double operator()(G &rng) const {
    constexpr double pi = std::numbers::pi;
    constexpr double two_pi = 2.0 * std::numbers::pi;
    const auto wrap = [](double angle) noexcept {
      double n = std::floor((angle + pi) / two_pi);
      double r = angle - detail::mul(n, two_pi);
      if (r >= pi)
        r -= two_pi;
      if (r < -pi)
        r += two_pi;
      return r;
    };
    if (kappa_ == 0.0) {
      const double u = detail::to_unit<double>(detail::draw_u64(rng));
      return wrap(detail::mul(two_pi, u) - pi);
    }
    if (kappa_ < 1e-6) {
      for (;;) {
        const double u1 = detail::to_unit<double>(detail::draw_u64(rng));
        const double theta = detail::mul(two_pi, u1) - pi;
        const double u2 = detail::open_unit(detail::draw_u64(rng));
        if (u2 <= math::exp(detail::mul(kappa_, math::cos(theta) - 1.0)))
          return wrap(mu_ + theta);
      }
    }
    if (kappa_ > 1e12) {
      const double z =
          detail::inverse_normal_cdf(detail::open_unit(detail::draw_u64(rng)));
      return wrap(mu_ + detail::mul(z, inv_sqrt_k_));
    }
    for (;;) {
      const double u1 = detail::to_unit<double>(detail::draw_u64(rng));
      const double z = math::cos(detail::mul(pi, u1));
      const double f = (1.0 + detail::mul(r_, z)) / (r_ + z);
      const double c = detail::mul(kappa_, r2_minus_1_ / (r_ + z));
      const double u2 = detail::open_unit(detail::draw_u64(rng));
      if (detail::mul(c, 2.0 - c) - u2 > 0.0 ||
          math::log(c / u2) + 1.0 - c >= 0.0) {
        const double u3 = detail::to_unit<double>(detail::draw_u64(rng));
        const double theta = math::acos(std::clamp(f, -1.0, 1.0));
        return wrap(mu_ + (u3 >= 0.5 ? theta : -theta));
      }
    }
  }
  [[nodiscard]] double mu() const noexcept { return mu_; }
  [[nodiscard]] double kappa() const noexcept { return kappa_; }
  friend constexpr bool operator==(const VonMises &a,
                                   const VonMises &b) noexcept {
    return a.mu_ == b.mu_ && a.kappa_ == b.kappa_;
  }

private:
  static double normalize_angle(double a) noexcept {
    constexpr double two_pi = 2.0 * std::numbers::pi;
    constexpr double pi = std::numbers::pi;
    double r = std::remainder(a, two_pi);
    if (r >= pi)
      r -= two_pi;
    if (r < -pi)
      r += two_pi;
    return r;
  }
  VonMises(double mu, double kappa) noexcept
      : mu_{normalize_angle(mu)}, kappa_{kappa} {
    if (kappa > 1e12) {
      inv_sqrt_k_ = 1.0 / std::sqrt(kappa);
    } else if (kappa >= 1e-6) {
      double rho = 0.0, delta = 0.0;
      if (kappa > 1e8) {
        const double tau = 1.0 + detail::mul(2.0, kappa);
        delta = (std::sqrt(detail::mul(2.0, tau)) - 1.0) /
                detail::mul(2.0, kappa);
        rho = 1.0 - delta;
      } else {
        const double tau =
            1.0 + std::sqrt(1.0 + detail::mul(4.0, detail::mul(kappa, kappa)));
        rho = (tau - std::sqrt(detail::mul(2.0, tau))) /
              detail::mul(2.0, kappa);
        delta = 1.0 - rho;
      }
      const double r_minus_1 = detail::mul(delta, delta) / detail::mul(2.0, rho);
      r_ = 1.0 + r_minus_1;
      r2_minus_1_ = detail::mul(r_minus_1, 2.0 + r_minus_1);
    }
  }
  double mu_, kappa_;
  double inv_sqrt_k_ = 0.0, r_ = 0.0, r2_minus_1_ = 0.0;
};

/// Weighted mixture of distributions sharing the same result type.
template <class Dist> class Mixture {
public:
  using result_type =
      std::remove_cvref_t<std::invoke_result_t<const Dist &, DefaultRng &>>;

  [[nodiscard]] static std::expected<Mixture, Error>
  make(std::vector<Dist> components, std::vector<double> weights) {
    if (components.empty())
      return std::unexpected{Error::empty_range};
    if (components.size() != weights.size())
      return std::unexpected{Error::size_mismatch};
    auto table = AliasTable::make(weights);
    if (!table)
      return std::unexpected{table.error()};
    return Mixture{std::move(components), *std::move(table)};
  }

  template <class G>
    requires std::invocable<const Dist &, G &>
  [[nodiscard]] result_type operator()(G &rng) const {
    if (components_.empty())
      throw std::logic_error{"rnd: Mixture is empty (moved-from)"};
    return std::invoke(components_[table_(rng)], rng);
  }

  [[nodiscard]] std::size_t size() const noexcept { return components_.size(); }

private:
  Mixture(std::vector<Dist> components, AliasTable table) noexcept
      : components_{std::move(components)}, table_{std::move(table)} {}
  std::vector<Dist> components_;
  AliasTable table_;
};

/// Gumbel (extreme value type I) distribution with location `mu` and scale
/// `beta > 0`.
class Gumbel {
public:
  using result_type = double;
  [[nodiscard]] static std::expected<Gumbel, Error> make(double mu = 0.0,
                                                         double beta = 1.0) {
    if (!detail::is_finite(mu) || !detail::positive(beta))
      return std::unexpected{Error::out_of_range};
    return Gumbel{mu, beta};
  }
  template <std::uniform_random_bit_generator G>
  [[nodiscard]] double operator()(G &rng) const {
    const double u = detail::open_unit(detail::draw_u64(rng));
    return mu_ - detail::mul(beta_, math::log(-math::log(u)));
  }
  [[nodiscard]] double mu() const noexcept { return mu_; }
  [[nodiscard]] double beta() const noexcept { return beta_; }
  friend constexpr bool operator==(const Gumbel &a, const Gumbel &b) noexcept {
    return a.mu_ == b.mu_ && a.beta_ == b.beta_;
  }

private:
  Gumbel(double mu, double beta) : mu_{mu}, beta_{beta} {}
  double mu_, beta_;
};

/// Logistic distribution with location `mu` and scale `s > 0`.
class Logistic {
public:
  using result_type = double;
  [[nodiscard]] static std::expected<Logistic, Error> make(double mu = 0.0,
                                                           double s = 1.0) {
    if (!detail::is_finite(mu) || !detail::positive(s))
      return std::unexpected{Error::out_of_range};
    return Logistic{mu, s};
  }
  template <std::uniform_random_bit_generator G>
  [[nodiscard]] double operator()(G &rng) const {
    const double u = detail::open_unit(detail::draw_u64(rng));
    return mu_ + detail::mul(s_, math::log(u / (1.0 - u)));
  }
  [[nodiscard]] double mu() const noexcept { return mu_; }
  [[nodiscard]] double s() const noexcept { return s_; }
  friend constexpr bool operator==(const Logistic &a,
                                   const Logistic &b) noexcept {
    return a.mu_ == b.mu_ && a.s_ == b.s_;
  }

private:
  Logistic(double mu, double s) : mu_{mu}, s_{s} {}
  double mu_, s_;
};

/// Half-normal distribution |N(0, sigma^2)| with scale `sigma >= 0`.
class HalfNormal {
public:
  using result_type = double;
  [[nodiscard]] static std::expected<HalfNormal, Error>
  make(double sigma = 1.0) {
    if (!(sigma >= 0.0 && detail::is_finite(sigma)))
      return std::unexpected{Error::out_of_range};
    return HalfNormal{sigma};
  }
  template <std::uniform_random_bit_generator G>
  [[nodiscard]] double operator()(G &rng) const {
    if (sigma_ == 0.0)
      return 0.0;
    if constexpr (detail::is_rnd_rng_v<std::remove_cvref_t<G>>)
      return std::fabs(rng.normal(0.0, sigma_));
    else {
      Rng<detail::RefEngine<G>> w{detail::RefEngine<G>{&rng}};
      return std::fabs(w.normal(0.0, sigma_));
    }
  }
  [[nodiscard]] double sigma() const noexcept { return sigma_; }
  friend constexpr bool operator==(const HalfNormal &a,
                                   const HalfNormal &b) noexcept {
    return a.sigma_ == b.sigma_;
  }

private:
  explicit HalfNormal(double sigma) : sigma_{sigma} {}
  double sigma_;
};

/// Fisher-Snedecor F(d1, d2) distribution with positive degrees of freedom.
class FisherF {
public:
  using result_type = double;
  [[nodiscard]] static std::expected<FisherF, Error> make(double d1,
                                                          double d2) {
    if (!detail::valid_shape(d1 / 2.0) || !detail::valid_shape(d2 / 2.0))
      return std::unexpected{Error::out_of_range};
    return FisherF{d1, d2};
  }
  template <std::uniform_random_bit_generator G>
  [[nodiscard]] double operator()(G &rng) const {
    if constexpr (detail::is_rnd_rng_v<std::remove_cvref_t<G>>)
      return *rng.fisher_f(d1_, d2_);
    else {
      Rng<detail::RefEngine<G>> w{detail::RefEngine<G>{&rng}};
      return *w.fisher_f(d1_, d2_);
    }
  }
  [[nodiscard]] double d1() const noexcept { return d1_; }
  [[nodiscard]] double d2() const noexcept { return d2_; }
  friend constexpr bool operator==(const FisherF &a,
                                   const FisherF &b) noexcept {
    return a.d1_ == b.d1_ && a.d2_ == b.d2_;
  }

private:
  FisherF(double d1, double d2) : d1_{d1}, d2_{d2} {}
  double d1_, d2_;
};

/// Categorical distribution over 0..k-1 backed by an O(1) AliasTable.
class Categorical {
public:
  using result_type = std::size_t;
  template <std::ranges::input_range W>
    requires std::convertible_to<std::ranges::range_reference_t<W>, double>
  [[nodiscard]] static std::expected<Categorical, Error> make(W &&weights) {
    auto table = AliasTable::make(std::forward<W>(weights));
    if (!table)
      return std::unexpected{table.error()};
    return Categorical{*std::move(table)};
  }
  [[nodiscard]] static std::expected<Categorical, Error>
  make(std::span<const double> weights) {
    auto table = AliasTable::make(weights);
    if (!table)
      return std::unexpected{table.error()};
    return Categorical{*std::move(table)};
  }
  [[nodiscard]] static std::expected<Categorical, Error>
  make(std::initializer_list<double> weights) {
    return make(std::span{weights.begin(), weights.size()});
  }
  template <std::uniform_random_bit_generator G>
  [[nodiscard]] std::size_t operator()(G &rng) const {
    return table_(rng);
  }
  [[nodiscard]] std::size_t size() const noexcept { return table_.size(); }
  [[nodiscard]] bool empty() const noexcept { return table_.empty(); }
  friend bool operator==(const Categorical &a, const Categorical &b) noexcept {
    return a.table_ == b.table_;
  }

private:
  explicit Categorical(AliasTable table) noexcept : table_{std::move(table)} {}
  AliasTable table_;
};

/// Dirichlet distribution over the probability simplex.
class Dirichlet {
public:
  using result_type = std::vector<double>;
  [[nodiscard]] static std::expected<Dirichlet, Error>
  make(std::span<const double> alpha) {
    if (alpha.empty())
      return std::unexpected{Error::empty_range};
    for (const double a : alpha)
      if (!detail::valid_shape(a))
        return std::unexpected{Error::out_of_range};
    return Dirichlet{std::vector<double>(alpha.begin(), alpha.end())};
  }
  template <std::uniform_random_bit_generator G>
  [[nodiscard]] std::vector<double> operator()(G &rng) const {
    if (alpha_.empty())
      throw std::logic_error{"rnd::dist::Dirichlet is empty (moved-from)"};
    if constexpr (detail::is_rnd_rng_v<std::remove_cvref_t<G>>)
      return *rng.dirichlet(alpha_);
    else {
      Rng<detail::RefEngine<G>> w{detail::RefEngine<G>{&rng}};
      return *w.dirichlet(alpha_);
    }
  }
  [[nodiscard]] std::size_t size() const noexcept { return alpha_.size(); }
  [[nodiscard]] bool empty() const noexcept { return alpha_.empty(); }
  [[nodiscard]] std::span<const double> alpha() const noexcept {
    return alpha_;
  }
  friend bool operator==(const Dirichlet &a, const Dirichlet &b) noexcept {
    return a.alpha_ == b.alpha_;
  }

private:
  explicit Dirichlet(std::vector<double> alpha) : alpha_{std::move(alpha)} {}
  std::vector<double> alpha_;
};


// ------------------------------------------------------------ more
// distributions --

/// Correlated normal values with the given means and covariance matrix
/// (row-major, n * n, n <= 4096). The matrix must be symmetric positive
/// semi-definite, up to rounding: a pivot below 1e-12 of its variance counts as
/// zero (a dependent variable), and the lower triangle is the one that is used.
class MultivariateNormal {
public:
  [[nodiscard]] static std::expected<MultivariateNormal, Error>
  make(std::span<const double> mean, std::span<const double> covariance) {
    const std::size_t n = mean.size();
    if (n == 0)
      return std::unexpected{Error::empty_range};
    if (n > 4096)
      return std::unexpected{Error::out_of_range};
    if (covariance.size() != n * n)
      return std::unexpected{Error::size_mismatch};
    const auto fail = [] { return std::unexpected{Error::out_of_range}; };
    std::vector<double> diag_sqrt(n);
    for (std::size_t i = 0; i < n; ++i) {
      if (!detail::is_finite(mean[i]) || !(covariance[i * n + i] >= 0.0) ||
          !detail::is_finite(covariance[i * n + i]))
        return fail();
      diag_sqrt[i] = std::sqrt(covariance[i * n + i]);
    }
    const auto scale = [&](std::size_t i, std::size_t j) noexcept {
      return detail::mul(diag_sqrt[i], diag_sqrt[j]);
    };
    for (std::size_t i = 0; i < n; ++i)
      for (std::size_t j = i + 1; j < n; ++j)
        if (!detail::is_finite(covariance[i * n + j]) ||
            !detail::is_finite(covariance[j * n + i]) ||
            !(std::abs(covariance[i * n + j] - covariance[j * n + i]) <=
              detail::mul(1e-12, scale(i, j))))
          return fail();

    std::vector<double> lower(n * n, 0.0); // Cholesky factor
    for (std::size_t j = 0; j < n; ++j) {
      double d = covariance[j * n + j];
      for (std::size_t k = 0; k < j; ++k)
        d -= detail::mul(lower[j * n + k], lower[j * n + k]);
      const double tolerance = detail::mul(1e-12, covariance[j * n + j]);
      if (!(d >= -tolerance))
        return fail();
      const double pivot =
          d > tolerance ? std::sqrt(d) : 0.0; // 0: fully dependent
      lower[j * n + j] = pivot;
      for (std::size_t i = j + 1; i < n; ++i) {
        double v = covariance[i * n + j];
        for (std::size_t k = 0; k < j; ++k)
          v -= detail::mul(lower[i * n + k], lower[j * n + k]);
        if (pivot > 0.0)
          lower[i * n + j] = v / pivot;
        else if (!(std::abs(v) <= detail::mul(1e-6, scale(i, j))))
          return fail();
      }
    }
    return MultivariateNormal{std::vector<double>(mean.begin(), mean.end()),
                              std::move(lower)};
  }

  using result_type = std::vector<double>;
  [[nodiscard]] std::size_t size() const noexcept { return mean_.size(); }
  [[nodiscard]] bool empty() const noexcept { return mean_.empty(); }
  [[nodiscard]] std::span<const double> mean() const noexcept { return mean_; }
  friend bool operator==(const MultivariateNormal &a,
                         const MultivariateNormal &b) noexcept {
    return a.mean_ == b.mean_ && a.lower_ == b.lower_;
  }

  /// Writes one sample without allocating. out.size() must equal size().
  template <std::uniform_random_bit_generator G>
  [[nodiscard]] std::expected<void, Error>
  sample_into(G &rng, std::span<double> out) const {
    if (mean_.empty())
      throw std::logic_error{"rnd::dist::MultivariateNormal is empty (moved-from)"};
    if constexpr (detail::is_rnd_rng_v<std::remove_cvref_t<G>>)
      return sample_into_rng(rng, out);
    else {
      Rng<detail::RefEngine<G>> w{detail::RefEngine<G>{&rng}};
      return sample_into_rng(w, out);
    }
  }

  template <std::uniform_random_bit_generator G>
  [[nodiscard]] std::vector<double> operator()(G &rng) const {
    if (mean_.empty())
      throw std::logic_error{"rnd::dist::MultivariateNormal is empty (moved-from)"};
    std::vector<double> out(size());
    static_cast<void>(sample_into(rng, out)); // the size matches
    return out;
  }

private:
  template <std::uniform_random_bit_generator E>
  [[nodiscard]] std::expected<void, Error>
  sample_into_rng(Rng<E> &rng, std::span<double> out) const {
    const std::size_t n = size();
    if (out.size() != n)
      return std::unexpected{Error::size_mismatch};
    for (double &z : out)
      z = rng.normal();
    for (std::size_t i = n; i-- > 0;) { // backwards: out[0..i] still hold z
      double v = mean_[i];
      for (std::size_t k = 0; k <= i; ++k)
        v += detail::mul(lower_[i * n + k], out[k]);
      out[i] = v;
    }
    return {};
  }
  MultivariateNormal(std::vector<double> mean, std::vector<double> lower)
      : mean_{std::move(mean)}, lower_{std::move(lower)} {}
  std::vector<double> mean_, lower_;
};

/// A distribution given by data: a histogram or a density curve. One draw per
/// value, and quantile() is monotonic, so it also maps Sobol or Halton points.
class Empirical {
public:
  using result_type = double;

  /// weights[i] is the weight of [edges[i], edges[i + 1]), uniform inside.
  [[nodiscard]] static std::expected<Empirical, Error>
  histogram(std::span<const double> edges, std::span<const double> weights) {
    if (weights.empty())
      return std::unexpected{Error::empty_range};
    if (edges.size() != weights.size() + 1)
      return std::unexpected{Error::size_mismatch};
    if (!increasing(edges))
      return std::unexpected{Error::out_of_range};
    double top = 0.0;
    for (const double w : weights) {
      if (!detail::valid_weight(w))
        return std::unexpected{Error::invalid_weight};
      top = std::max(top, w);
    }
    if (top == 0.0)
      return std::unexpected{Error::zero_total_weight};
    std::vector<Segment> segments;
    segments.reserve(weights.size());
    double total = 0.0;
    for (std::size_t i = 0; i < weights.size(); ++i) {
      total += weights[i] / top;
      segments.push_back({edges[i], edges[i + 1], total, 0.5});
    }
    return Empirical{std::move(segments)};
  }

  [[nodiscard]] std::size_t size() const noexcept { return segments_.size(); }
  [[nodiscard]] bool empty() const noexcept { return segments_.empty(); }

  /// The density is density[i] at x[i] and linear in between.
  [[nodiscard]] static std::expected<Empirical, Error>
  curve(std::span<const double> x, std::span<const double> density) {
    if (x.size() < 2)
      return std::unexpected{Error::empty_range};
    if (density.size() != x.size())
      return std::unexpected{Error::size_mismatch};
    if (!increasing(x))
      return std::unexpected{Error::out_of_range};
    double top = 0.0;
    for (const double d : density) {
      if (!detail::valid_weight(d))
        return std::unexpected{Error::invalid_weight};
      top = std::max(top, d);
    }
    if (top == 0.0)
      return std::unexpected{Error::zero_total_weight};
    double max_width = 0.0;
    for (std::size_t i = 0; i + 1 < x.size(); ++i)
      max_width = std::max(max_width, x[i + 1] - x[i]);
    std::vector<Segment> segments;
    segments.reserve(x.size() - 1);
    double total = 0.0;
    for (std::size_t i = 0; i + 1 < x.size(); ++i) {
      const double a = density[i] / top, b = density[i + 1] / top;
      const double w = (x[i + 1] - x[i]) / max_width;
      total += detail::mul(0.5 * (a + b), w);
      segments.push_back(
          {x[i], x[i + 1], total, a + b > 0.0 ? a / (a + b) : 0.5});
    }
    if (!(total > 0.0) || !detail::is_finite(total))
      return std::unexpected{Error::invalid_weight};
    return Empirical{std::move(segments)};
  }

  /// The value below which a fraction u (clamped to [0, 1]) of the mass lies.
  /// Returns NaN if the distribution is empty (moved-from).
  [[nodiscard]] double quantile(double u) const noexcept {
    if (u != u)
      return u;
    if (segments_.empty())
      return std::numeric_limits<double>::quiet_NaN();
    const double total = segments_.back().cumulative;
    const double uc = std::clamp(u, 0.0, 1.0);
    if (uc >= 1.0) {
      // Last segment with positive mass, avoiding nextafter(denorm_min, 0)==0.
      for (auto it = segments_.end(); it-- != segments_.begin();) {
        const double before =
            it == segments_.begin() ? 0.0 : std::prev(it)->cumulative;
        if (it->cumulative > before)
          return it->hi;
      }
      return segments_.back().hi;
    }
    double target = detail::mul(uc, total);
    if (target >= total) {
      for (auto it = segments_.end(); it-- != segments_.begin();) {
        const double before =
            it == segments_.begin() ? 0.0 : std::prev(it)->cumulative;
        if (it->cumulative > before)
          return it->hi;
      }
      return segments_.back().hi;
    }
    const auto it =
        std::ranges::upper_bound(segments_, target, {}, &Segment::cumulative);
    const double before =
        it == segments_.begin() ? 0.0 : std::prev(it)->cumulative;
    const double p =
        std::clamp((target - before) / (it->cumulative - before), 0.0, 1.0);
    // Inverse of the area under a density going from 2 * left to 2 * (1 -
    // left).
    const double left = it->left, slope = 1.0 - detail::mul(2.0, left);
    const double root = std::sqrt(
        std::max(0.0, detail::mul(left, left) + detail::mul(slope, p)));
    const double t = p > 0.0 ? std::min(1.0, p / (left + root)) : 0.0;
    return std::min(it->hi, it->lo + detail::mul(t, it->hi - it->lo));
  }

  template <std::uniform_random_bit_generator G>
  [[nodiscard]] double operator()(G &rng) const {
    return quantile(detail::to_unit<double>(detail::draw_u64(rng)));
  }

  friend bool operator==(const Empirical &a, const Empirical &b) noexcept {
    if (a.segments_.size() != b.segments_.size())
      return false;
    for (std::size_t i = 0; i < a.segments_.size(); ++i)
      if (a.segments_[i].lo != b.segments_[i].lo ||
          a.segments_[i].hi != b.segments_[i].hi ||
          a.segments_[i].cumulative != b.segments_[i].cumulative ||
          a.segments_[i].left != b.segments_[i].left)
        return false;
    return true;
  }

private:
  struct Segment {
    double lo, hi, cumulative, left;
  };
  static bool increasing(std::span<const double> v) noexcept {
    for (std::size_t i = 0; i + 1 < v.size(); ++i)
      if (!(v[i] < v[i + 1] && detail::is_finite(v[i + 1] - v[i])))
        return false;
    return true;
  }
  explicit Empirical(std::vector<Segment> segments) noexcept
      : segments_{std::move(segments)} {}
  std::vector<Segment> segments_;
};

// -------------------------------------------------- Ziggurat & production --

/// Fast Ziggurat normal distribution (256 levels, bit-exact rnd::math, no
/// libm dependency). Faster than AS241 inversion for high-throughput loops.
class FastNormal {
public:
  using result_type = double;
  [[nodiscard]] static std::expected<FastNormal, Error>
  make(double mean = 0.0, double stddev = 1.0) {
    if (!(stddev >= 0.0 && detail::is_finite(stddev) &&
          detail::is_finite(mean)))
      return std::unexpected{Error::out_of_range};
    return FastNormal{mean, stddev};
  }
  template <std::uniform_random_bit_generator G>
  [[nodiscard]] double operator()(G &rng) const {
    if (stddev_ == 0.0)
      return mean_;
    const auto &t = detail::ziggurat_tables();
    for (;;) {
      const std::uint64_t bits = detail::draw_u64(rng);
      const std::size_t i = static_cast<std::size_t>(bits & 255u);
      const bool neg = ((bits >> 8) & 1u) != 0;
      const double u = static_cast<double>(bits >> 11) * 0x1p-53; // [0, 1)
      const double x = detail::mul(u, t.kx[i]);
      if (u < t.kr[i])
        return mean_ + detail::mul(stddev_, neg ? -x : x);
      if (i == 0) {
        double tx = 0.0, ty = 0.0;
        do {
          tx = math::log(detail::open_unit(detail::draw_u64(rng))) / t.r_tail;
          ty = math::log(detail::open_unit(detail::draw_u64(rng)));
        } while (detail::mul(-2.0, ty) < detail::mul(tx, tx));
        const double z = t.r_tail - tx;
        return mean_ + detail::mul(stddev_, neg ? -z : z);
      }
      const double v = detail::to_unit<double>(detail::draw_u64(rng));
      const double y = t.ky[i] + detail::mul(v, t.ky[i + 1] - t.ky[i]);
      if (y < math::exp(detail::mul(-0.5 * x, x)))
        return mean_ + detail::mul(stddev_, neg ? -x : x);
    }
  }
  [[nodiscard]] double mean() const noexcept { return mean_; }
  [[nodiscard]] double stddev() const noexcept { return stddev_; }
  [[nodiscard]] double variance() const noexcept {
    return detail::mul(stddev_, stddev_);
  }
  friend constexpr bool operator==(const FastNormal &a,
                                   const FastNormal &b) noexcept {
    return a.mean_ == b.mean_ && a.stddev_ == b.stddev_;
  }

private:
  FastNormal(double mean, double stddev) noexcept
      : mean_{mean}, stddev_{stddev} {}
  double mean_, stddev_;
};

/// Fast Ziggurat exponential distribution (256 levels, bit-exact rnd::math).
class FastExponential {
public:
  using result_type = double;
  [[nodiscard]] static std::expected<FastExponential, Error>
  make(double lambda = 1.0) {
    if (!detail::positive(lambda))
      return std::unexpected{Error::out_of_range};
    return FastExponential{lambda};
  }
  template <std::uniform_random_bit_generator G>
  [[nodiscard]] double operator()(G &rng) const {
    const auto &t = detail::ziggurat_tables();
    for (;;) {
      const std::uint64_t bits = detail::draw_u64(rng);
      const std::size_t i = static_cast<std::size_t>(bits & 255u);
      const double u = static_cast<double>(bits >> 11) * 0x1p-53;
      const double x = detail::mul(u, t.ex[i]);
      if (u < t.er[i])
        return x * inv_lambda_;
      if (i == 0) {
        const double z =
            t.e_tail - math::log(detail::open_unit(detail::draw_u64(rng)));
        return z * inv_lambda_;
      }
      const double v = detail::to_unit<double>(detail::draw_u64(rng));
      const double y = t.ey[i] + detail::mul(v, t.ey[i + 1] - t.ey[i]);
      if (y < math::exp(-x))
        return x * inv_lambda_;
    }
  }
  [[nodiscard]] double lambda() const noexcept { return lambda_; }
  [[nodiscard]] double mean() const noexcept { return inv_lambda_; }
  [[nodiscard]] double variance() const noexcept {
    return detail::mul(inv_lambda_, inv_lambda_);
  }
  friend constexpr bool operator==(const FastExponential &a,
                                   const FastExponential &b) noexcept {
    return a.lambda_ == b.lambda_;
  }

private:
  explicit FastExponential(double lambda) noexcept
      : lambda_{lambda}, inv_lambda_{1.0 / lambda} {}
  double lambda_, inv_lambda_;
};

/// Alias for UniformInt matching scientific naming conventions.
template <integer_type T = std::int64_t> using DiscreteUniform = UniformInt<T>;

/// Inverse Gaussian (Wald) distribution with mean `mu > 0` and shape
/// `lambda > 0` (Michael, Schucany & Haas, 1976).
class InverseGaussian {
public:
  using result_type = double;
  [[nodiscard]] static std::expected<InverseGaussian, Error>
  make(double mu, double lambda) {
    if (!detail::positive(mu) || !detail::positive(lambda))
      return std::unexpected{Error::out_of_range};
    return InverseGaussian{mu, lambda};
  }
  template <std::uniform_random_bit_generator G>
  [[nodiscard]] double operator()(G &rng) const {
    const double z =
        detail::inverse_normal_cdf(detail::open_unit(detail::draw_u64(rng)));
    const double y = detail::mul(z, z);
    const double mu_y = detail::mul(mu_, y);
    const double disc =
        std::sqrt(detail::mul(4.0 * mu_, lambda_) * y + detail::mul(mu_y, mu_y));
    const double x = mu_ + detail::mul(mu_ / (2.0 * lambda_), mu_y - disc);
    const double u = detail::to_unit<double>(detail::draw_u64(rng));
    return u <= mu_ / (mu_ + x) ? x : detail::mul(mu_, mu_) / x;
  }
  [[nodiscard]] double mean() const noexcept { return mu_; }
  [[nodiscard]] double lambda() const noexcept { return lambda_; }
  [[nodiscard]] double variance() const noexcept {
    return detail::mul(detail::mul(mu_, mu_), mu_) / lambda_;
  }
  friend constexpr bool operator==(const InverseGaussian &a,
                                   const InverseGaussian &b) noexcept {
    return a.mu_ == b.mu_ && a.lambda_ == b.lambda_;
  }

private:
  InverseGaussian(double mu, double lambda) noexcept
      : mu_{mu}, lambda_{lambda} {}
  double mu_, lambda_;
};

/// Generalized Pareto distribution (location `mu`, scale `sigma > 0`, shape
/// `xi`). Used in extreme-value theory and tail risk modeling.
class GeneralizedPareto {
public:
  using result_type = double;
  [[nodiscard]] static std::expected<GeneralizedPareto, Error>
  make(double mu, double sigma, double xi) {
    if (!detail::is_finite(mu) || !detail::positive(sigma) ||
        !detail::is_finite(xi))
      return std::unexpected{Error::out_of_range};
    return GeneralizedPareto{mu, sigma, xi};
  }
  template <std::uniform_random_bit_generator G>
  [[nodiscard]] double operator()(G &rng) const {
    const double u = detail::open_unit(detail::draw_u64(rng));
    if (xi_ == 0.0)
      return mu_ - detail::mul(sigma_, math::log(u));
    return mu_ + detail::mul(sigma_ / xi_, math::expm1(detail::mul(-xi_, math::log(u))));
  }
  [[nodiscard]] double mu() const noexcept { return mu_; }
  [[nodiscard]] double sigma() const noexcept { return sigma_; }
  [[nodiscard]] double xi() const noexcept { return xi_; }
  friend constexpr bool operator==(const GeneralizedPareto &a,
                                   const GeneralizedPareto &b) noexcept {
    return a.mu_ == b.mu_ && a.sigma_ == b.sigma_ && a.xi_ == b.xi_;
  }

private:
  GeneralizedPareto(double mu, double sigma, double xi) noexcept
      : mu_{mu}, sigma_{sigma}, xi_{xi} {}
  double mu_, sigma_, xi_;
};

/// Beta-Binomial compound distribution: draws p ~ Beta(alpha, beta), then
/// k ~ Binomial(trials, p).
class BetaBinomial {
public:
  using result_type = std::uint64_t;
  [[nodiscard]] static std::expected<BetaBinomial, Error>
  make(std::uint64_t trials, double alpha, double beta) {
    if (trials > 1'000'000'000 || !detail::valid_shape(alpha) ||
        !detail::valid_shape(beta))
      return std::unexpected{Error::out_of_range};
    return BetaBinomial{trials, alpha, beta};
  }
  template <std::uniform_random_bit_generator G>
  [[nodiscard]] std::uint64_t operator()(G &rng) const {
    const double x = ga_.draw_log(rng);
    const double y = gb_.draw_log(rng);
    const double p = 1.0 / (1.0 + math::exp(y - x));
    return Binomial::make(trials_, std::clamp(p, 0.0, 1.0)).value()(rng);
  }
  [[nodiscard]] std::uint64_t trials() const noexcept { return trials_; }
  [[nodiscard]] double alpha() const noexcept { return alpha_; }
  [[nodiscard]] double beta() const noexcept { return beta_; }
  [[nodiscard]] double mean() const noexcept {
    return detail::mul(static_cast<double>(trials_), alpha_ / (alpha_ + beta_));
  }
  friend constexpr bool operator==(const BetaBinomial &a,
                                   const BetaBinomial &b) noexcept {
    return a.trials_ == b.trials_ && a.alpha_ == b.alpha_ && a.beta_ == b.beta_;
  }

private:
  BetaBinomial(std::uint64_t trials, double alpha, double beta) noexcept
      : trials_{trials}, alpha_{alpha}, beta_{beta}, ga_{alpha}, gb_{beta} {}
  std::uint64_t trials_;
  double alpha_, beta_;
  detail::CachedLogGamma ga_, gb_;
};

/// PERT (modified Beta) distribution on [lo, hi] with most-likely value `mode`
/// and shape parameter `lambda` (default 4.0). Widely used in risk & project
/// estimation.
class Pert {
public:
  using result_type = double;
  [[nodiscard]] static std::expected<Pert, Error>
  make(double lo, double mode, double hi, double lambda = 4.0) {
    if (!(lo <= mode && mode <= hi && detail::is_finite(hi - lo)) ||
        !detail::positive(lambda))
      return std::unexpected{Error::out_of_range};
    return Pert{lo, mode, hi, lambda};
  }
  template <std::uniform_random_bit_generator G>
  [[nodiscard]] double operator()(G &rng) const {
    if (lo_ == hi_)
      return lo_;
    const double x = ga_.draw_log(rng);
    const double y = gb_.draw_log(rng);
    const double u = 1.0 / (1.0 + math::exp(y - x));
    return std::clamp(lo_ + detail::mul(u, hi_ - lo_), lo_, hi_);
  }
  [[nodiscard]] double lo() const noexcept { return lo_; }
  [[nodiscard]] double mode() const noexcept { return mode_; }
  [[nodiscard]] double hi() const noexcept { return hi_; }
  [[nodiscard]] double lambda() const noexcept { return lambda_; }
  [[nodiscard]] double mean() const noexcept {
    return (lo_ + detail::mul(lambda_, mode_) + hi_) / (lambda_ + 2.0);
  }
  friend constexpr bool operator==(const Pert &a, const Pert &b) noexcept {
    return a.lo_ == b.lo_ && a.mode_ == b.mode_ && a.hi_ == b.hi_ &&
           a.lambda_ == b.lambda_;
  }

private:
  Pert(double lo, double mode, double hi, double lambda) noexcept
      : lo_{lo}, mode_{mode}, hi_{hi}, lambda_{lambda},
        ga_{lo == hi ? 1.0 : 1.0 + detail::mul(lambda, (mode - lo) / (hi - lo))},
        gb_{lo == hi ? 1.0 : 1.0 + detail::mul(lambda, (hi - mode) / (hi - lo))} {}
  double lo_, mode_, hi_, lambda_;
  detail::CachedLogGamma ga_, gb_;
};

/// Antithetic variate pair generator: returns {f(u), f(1 - u)} for u in (0, 1)
/// to reduce variance in Monte Carlo simulations.
template <std::uniform_random_bit_generator G, class MapFn>
[[nodiscard]] inline auto antithetic_pair(G &rng, const MapFn &map) {
  const double u = detail::open_unit(detail::draw_u64(rng));
  return std::pair{map(u), map(1.0 - u)};
}

} // namespace rnd::dist
