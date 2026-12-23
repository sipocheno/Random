
export module Random:noise;

import std;
import :core;
import :engines;

#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(_MSC_VER)
#pragma fp_contract(off)
#endif

namespace rnd::detail {

// Largest integer not above v (usable in constant evaluation).
template <std::floating_point F>
constexpr std::int64_t floor_int(F v) noexcept {
  const auto i = static_cast<std::int64_t>(v);
  return static_cast<F>(i) > v ? i - 1 : i;
}

// False for NaN and for coordinates too large for noise.
template <std::floating_point F> constexpr bool noise_domain(F v) noexcept {
  // Below the precision of F (the fraction must keep some bits) and small
  // enough that the sum of three lattice coordinates is still exact.
  constexpr int bits = std::min({std::numeric_limits<F>::digits - 3,
                                 std::numeric_limits<F>::max_exponent - 4, 49});
  constexpr F limit = static_cast<F>(std::uint64_t{1} << bits);
  return v > -limit && v < limit;
}

// Dot product of one of 8 unit gradients with the offset.
template <std::floating_point F>
constexpr F grad2(std::size_t index, F dx, F dy) noexcept {
  constexpr F d = std::numbers::sqrt2_v<F> / 2;
  constexpr std::array<std::array<F, 2>, 8> gradients{
      {{1, 0}, {-1, 0}, {0, 1}, {0, -1}, {d, d}, {-d, d}, {d, -d}, {-d, -d}}};
  const auto &g = gradients[index];
  return mul(g[0], dx) + mul(g[1], dy);
}

// The 3D version uses the 12 cube-edge directions; index is 0..11.
template <std::floating_point F>
constexpr F grad3(std::size_t index, F dx, F dy, F dz) noexcept {
  const F a = (index & 1u) != 0 ? F{-1} : F{1};
  const F b = (index & 2u) != 0 ? F{-1} : F{1};
  switch (index >> 2) {
  case 0:
    return mul(a, dx) + mul(b, dy);
  case 1:
    return mul(a, dx) + mul(b, dz);
  default:
    return mul(a, dy) + mul(b, dz);
  }
}

// Gradient chosen by hashing the lattice point.
template <std::floating_point F>
constexpr F gradient_dot(u64 seed, std::int64_t cx, std::int64_t cy, F dx,
                         F dy) noexcept {
  const u64 h = rnd::stream_seed(rnd::stream_seed(seed, static_cast<u64>(cx)),
                                 static_cast<u64>(cy));
  return grad2(static_cast<std::size_t>(h >> 61), dx, dy);
}

template <std::floating_point F>
constexpr F gradient_dot(u64 seed, std::int64_t cx, std::int64_t cy,
                         std::int64_t cz, F dx, F dy, F dz) noexcept {
  const u64 h = rnd::stream_seed(
      rnd::stream_seed(rnd::stream_seed(seed, static_cast<u64>(cx)),
                       static_cast<u64>(cy)),
      static_cast<u64>(cz));
  return grad3(static_cast<std::size_t>(((h >> 32) * 12) >> 32), dx, dy, dz);
}

template <std::floating_point F> constexpr F fade(F t) noexcept {
  return mul(mul(mul(t, t), t), mul(t, mul(t, F{6}) - F{15}) + F{10});
}

template <std::floating_point F> constexpr F fade_deriv(F t) noexcept {
  const F t1 = t - F{1};
  const F sq = mul(t, t1);
  return mul(F{30}, mul(sq, sq));
}

template <std::floating_point F>
constexpr std::array<F, 2> grad2_vec(std::size_t index) noexcept {
  constexpr F d = std::numbers::sqrt2_v<F> / 2;
  constexpr std::array<std::array<F, 2>, 8> gradients{
      {{1, 0}, {-1, 0}, {0, 1}, {0, -1}, {d, d}, {-d, d}, {d, -d}, {-d, -d}}};
  return gradients[index];
}

template <std::floating_point F> constexpr F lerp_fast(F a, F b, F t) noexcept {
  return a + mul(b - a, t);
}

// The result of a noise function for coordinates outside its domain.
template <std::floating_point F, class... C>
constexpr F noise_invalid(C... v) noexcept {
  return ((v != v) || ...) ? std::numeric_limits<F>::quiet_NaN() : F{0};
}

// Perlin interpolation over one lattice cell; corner(i, j[, k]) is the gradient
// dot product at that corner. Shared by the hashing and the table variants.
template <std::floating_point F, class Corner>
constexpr F perlin_cell(F fx, F fy, Corner corner) noexcept {
  const F u = fade(fx);
  const F bottom = lerp_fast(corner(0, 0), corner(1, 0), u);
  const F top = lerp_fast(corner(0, 1), corner(1, 1), u);
  return std::clamp(
      mul(lerp_fast(bottom, top, fade(fy)), std::numbers::sqrt2_v<F>), F{-1},
      F{1});
}

template <std::floating_point F, class Corner>
constexpr F perlin_cell(F fx, F fy, F fz, Corner corner) noexcept {
  const F u = fade(fx), v = fade(fy);
  const F front = lerp_fast(lerp_fast(corner(0, 0, 0), corner(1, 0, 0), u),
                            lerp_fast(corner(0, 1, 0), corner(1, 1, 0), u), v);
  const F back = lerp_fast(lerp_fast(corner(0, 0, 1), corner(1, 0, 1), u),
                           lerp_fast(corner(0, 1, 1), corner(1, 1, 1), u), v);
  // The raw maximum is about 1.03635.
  return std::clamp(
      mul(lerp_fast(front, back, fade(fz)), static_cast<F>(0.964L)), F{-1},
      F{1});
}

} // namespace rnd::detail

export namespace rnd {

/// 2D Perlin gradient noise in [-1, 1]; a pure function of (x, y, seed).
/// It is 0 at integer points. A NaN coordinate gives NaN; |coordinate| beyond
/// the precision of F (2^49 for double, 2^21 for float) gives 0.
struct PerlinNoiseFn {
  template <std::floating_point F = double>
  [[nodiscard]] constexpr F operator()(F x, F y,
                                       std::uint64_t seed = 0) const noexcept {
    if (!detail::noise_domain(x) || !detail::noise_domain(y))
      return detail::noise_invalid<F>(x, y);
    const std::int64_t x0 = detail::floor_int(x), y0 = detail::floor_int(y);
    const F fx = x - static_cast<F>(x0), fy = y - static_cast<F>(y0);
    return detail::perlin_cell(fx, fy, [&](int i, int j) {
      return detail::gradient_dot(seed, x0 + i, y0 + j, fx - static_cast<F>(i),
                                  fy - static_cast<F>(j));
    });
  }
};
inline constexpr PerlinNoiseFn perlin_noise_2d{};

/// 2D simplex noise in [-1, 1]: a triangular lattice with fewer axis-aligned
/// artifacts than Perlin noise. A pure function of (x, y, seed).
struct SimplexNoiseFn {
  template <std::floating_point F = double>
  [[nodiscard]] constexpr F operator()(F x, F y,
                                       std::uint64_t seed = 0) const noexcept {
    if (!detail::noise_domain(x) || !detail::noise_domain(y))
      return (x != x || y != y) ? std::numeric_limits<F>::quiet_NaN() : F{0};
    constexpr F skew =
        static_cast<F>(0.366025403784438647L); // (sqrt(3) - 1) / 2
    constexpr F unskew =
        static_cast<F>(0.211324865405187118L); // (3 - sqrt(3)) / 6

    const F s = detail::mul(x + y, skew);
    const std::int64_t i = detail::floor_int(x + s),
                       j = detail::floor_int(y + s);
    const F t = detail::mul(static_cast<F>(i + j), unskew);
    const F x0 = x - (static_cast<F>(i) - t), y0 = y - (static_cast<F>(j) - t);

    // Which of the two triangles of the skewed cell contains the point.
    const std::int64_t i1 = x0 > y0 ? 1 : 0;
    const std::int64_t j1 = 1 - i1;

    const std::uint64_t key = stream_seed(seed, 0x51A);
    const auto corner = [key](std::int64_t cx, std::int64_t cy, F dx, F dy) {
      F falloff = F{1} / F{2} - detail::mul(dx, dx) - detail::mul(dy, dy);
      if (falloff <= F{0})
        return F{0};
      falloff = detail::mul(falloff, falloff);
      return detail::mul(detail::mul(falloff, falloff),
                         detail::gradient_dot(key, cx, cy, dx, dy));
    };
    const F sum = corner(i, j, x0, y0) +
                  corner(i + i1, j + j1, x0 - static_cast<F>(i1) + unskew,
                         y0 - static_cast<F>(j1) + unskew) +
                  corner(i + 1, j + 1, x0 - F{1} + F{2} * unskew,
                         y0 - F{1} + F{2} * unskew);
    return std::clamp(detail::mul(sum, F{99}), F{-1}, F{1});
  }
};
inline constexpr SimplexNoiseFn simplex_noise_2d{};

/// 3D Perlin noise in [-1, 1], e.g. an animated texture with z as time.
struct PerlinNoise3Fn {
  template <std::floating_point F = double>
  [[nodiscard]] constexpr F operator()(F x, F y, F z,
                                       std::uint64_t seed = 0) const noexcept {
    if (!detail::noise_domain(x) || !detail::noise_domain(y) ||
        !detail::noise_domain(z))
      return detail::noise_invalid<F>(x, y, z);
    const std::int64_t x0 = detail::floor_int(x), y0 = detail::floor_int(y),
                       z0 = detail::floor_int(z);
    const F fx = x - static_cast<F>(x0), fy = y - static_cast<F>(y0),
            fz = z - static_cast<F>(z0);
    return detail::perlin_cell(fx, fy, fz, [&](int i, int j, int k) {
      return detail::gradient_dot(
          seed, x0 + i, y0 + j, z0 + k, fx - static_cast<F>(i),
          fy - static_cast<F>(j), fz - static_cast<F>(k));
    });
  }
};
inline constexpr PerlinNoise3Fn perlin_noise_3d{};

/// 3D simplex noise in [-1, 1].
struct SimplexNoise3Fn {
  template <std::floating_point F = double>
  [[nodiscard]] constexpr F operator()(F x, F y, F z,
                                       std::uint64_t seed = 0) const noexcept {
    if (!detail::noise_domain(x) || !detail::noise_domain(y) ||
        !detail::noise_domain(z))
      return (x != x || y != y || z != z) ? std::numeric_limits<F>::quiet_NaN()
                                          : F{0};
    constexpr F skew = F{1} / F{3};
    constexpr F unskew = F{1} / F{6};

    const F s = detail::mul(x + y + z, skew);
    const std::int64_t i = detail::floor_int(x + s),
                       j = detail::floor_int(y + s),
                       k = detail::floor_int(z + s);
    const F t = detail::mul(static_cast<F>(i + j + k), unskew);
    const F x0 = x - (static_cast<F>(i) - t), y0 = y - (static_cast<F>(j) - t),
            z0 = z - (static_cast<F>(k) - t);

    // Corner at lattice offset (a, b, c); `step` is the number of the corner,
    // 0..3.
    const std::uint64_t key = stream_seed(seed, 0x51A);
    const auto corner = [&](std::int64_t a, std::int64_t b, std::int64_t c,
                            int step) {
      const F shift = detail::mul(static_cast<F>(step), unskew);
      const F dx = x0 - static_cast<F>(a) + shift;
      const F dy = y0 - static_cast<F>(b) + shift;
      const F dz = z0 - static_cast<F>(c) + shift;
      F falloff = F{1} / F{2} - detail::mul(dx, dx) - detail::mul(dy, dy) -
                  detail::mul(dz, dz);
      if (falloff <= F{0})
        return F{0};
      falloff = detail::mul(falloff, falloff);
      return detail::mul(
          detail::mul(falloff, falloff),
          detail::gradient_dot(key, i + a, j + b, k + c, dx, dy, dz));
    };

    // Ranks of the coordinates choose which of the six tetrahedra contains the
    // point.
    const int rx = static_cast<int>(x0 >= y0) + static_cast<int>(x0 >= z0);
    const int ry = static_cast<int>(y0 > x0) + static_cast<int>(y0 >= z0);
    const int rz = static_cast<int>(z0 > x0) + static_cast<int>(z0 > y0);

    const F sum = corner(0, 0, 0, 0) + corner(rx >= 2, ry >= 2, rz >= 2, 1) +
                  corner(rx >= 1, ry >= 1, rz >= 1, 2) + corner(1, 1, 1, 3);
    // The raw maximum is about 1 / 76.88.
    return std::clamp(detail::mul(sum, static_cast<F>(76.8L)), F{-1}, F{1});
  }
};
inline constexpr SimplexNoise3Fn simplex_noise_3d{};

/// Perlin noise with a permutation table: faster than perlin_noise_2d/3d for
/// large textures and chunks. Tiles with period 256 on every axis. Its values
/// differ from the hashing functions. NaN and huge coordinates behave as there.
class PerlinTable {
public:
  constexpr explicit PerlinTable(std::uint64_t seed = 0) noexcept {
    for (std::size_t i = 0; i < 256; ++i)
      perm_[i] = static_cast<std::uint8_t>(i);
    SplitMix64 mixer{seed};
    for (std::size_t i = 255; i > 0; --i)
      std::swap(perm_[i],
                perm_[static_cast<std::size_t>(detail::bounded(mixer, i + 1))]);
    for (std::size_t i = 0; i < 256; ++i)
      perm_[256 + i] = perm_[i];
  }

  template <std::floating_point F = double>
  [[nodiscard]] constexpr F noise_2d(F x, F y,
                                     std::uint64_t seed = 0) const noexcept {
    if (!detail::noise_domain(x) || !detail::noise_domain(y))
      return detail::noise_invalid<F>(x, y);
    const std::int64_t x0 = detail::floor_int(x), y0 = detail::floor_int(y);
    const F fx = x - static_cast<F>(x0), fy = y - static_cast<F>(y0);
    std::size_t ox = 0, oy = 0;
    if (seed != 0) {
      const std::uint64_t s = stream_seed(seed, 0x9E37'79B9ull);
      ox = static_cast<std::size_t>(s & 255u);
      oy = static_cast<std::size_t>((s >> 8) & 255u);
    }
    const std::size_t xi = cell(x0 + static_cast<std::int64_t>(ox)),
                      yi = cell(y0 + static_cast<std::int64_t>(oy));
    return detail::perlin_cell(fx, fy, [&](std::size_t i, std::size_t j) {
      return detail::grad2(perm_[perm_[xi + i] + yi + j] & 7u,
                           fx - static_cast<F>(i), fy - static_cast<F>(j));
    });
  }

  template <std::floating_point F = double>
  [[nodiscard]] constexpr F noise_3d(F x, F y, F z,
                                     std::uint64_t seed = 0) const noexcept {
    if (!detail::noise_domain(x) || !detail::noise_domain(y) ||
        !detail::noise_domain(z))
      return detail::noise_invalid<F>(x, y, z);
    const std::int64_t x0 = detail::floor_int(x), y0 = detail::floor_int(y),
                       z0 = detail::floor_int(z);
    const F fx = x - static_cast<F>(x0), fy = y - static_cast<F>(y0),
            fz = z - static_cast<F>(z0);
    std::size_t ox = 0, oy = 0, oz = 0;
    if (seed != 0) {
      const std::uint64_t s = stream_seed(seed, 0x9E37'79B9ull);
      ox = static_cast<std::size_t>(s & 255u);
      oy = static_cast<std::size_t>((s >> 8) & 255u);
      oz = static_cast<std::size_t>((s >> 16) & 255u);
    }
    const std::size_t xi = cell(x0 + static_cast<std::int64_t>(ox)),
                      yi = cell(y0 + static_cast<std::int64_t>(oy)),
                      zi = cell(z0 + static_cast<std::int64_t>(oz));
    return detail::perlin_cell(
        fx, fy, fz, [&](std::size_t i, std::size_t j, std::size_t k) {
          const std::size_t h = perm_[perm_[perm_[xi + i] + yi + j] + zi + k];
          // 256 = 21 * 12 + 4: the four extra slots are (+-1, +-1, 0), which
          // sum to zero.
          return detail::grad3(h % 12, fx - static_cast<F>(i),
                               fy - static_cast<F>(j), fz - static_cast<F>(k));
        });
  }

  template <std::floating_point F = double>
  [[nodiscard]] constexpr F operator()(F x, F y,
                                       std::uint64_t seed = 0) const noexcept {
    return noise_2d(x, y, seed);
  }
  template <std::floating_point F = double>
  [[nodiscard]] constexpr F operator()(F x, F y, F z,
                                       std::uint64_t seed = 0) const noexcept {
    return noise_3d(x, y, z, seed);
  }

private:
  static constexpr std::size_t cell(std::int64_t v) noexcept {
    return static_cast<std::size_t>(static_cast<std::uint64_t>(v) & 255u);
  }
  std::array<std::uint8_t, 512> perm_{};
};

/// Fractal 3D noise over any base noise(x, y, z, seed).
/// The functor is not copied, so a stateful one keeps its changes.
template <std::floating_point F, class Noise>
  requires std::is_invocable_r_v<F, Noise &, F, F, F, std::uint64_t>
[[nodiscard]] constexpr F
fractal_noise_3d(F x, F y, F z, Noise &&noise, std::uint64_t seed = 0,
                 unsigned octaves = 4,
                 std::type_identity_t<F> persistence = F{1} / F{2},
                 std::type_identity_t<F> lacunarity = F{2}) {
  if (!detail::noise_domain(x) || !detail::noise_domain(y) ||
      !detail::noise_domain(z))
    return detail::noise_invalid<F>(x, y, z);
  if (octaves != 0 &&
      !(detail::is_finite(persistence) && detail::is_finite(lacunarity)))
    return std::numeric_limits<F>::quiet_NaN();
  if (octaves == 0)
    return F{0};
  F sum = 0, amplitude = 1, norm = 0;
  for (unsigned i = 0; i < octaves; ++i) {
    if (amplitude == F{0})
      break; // the rest weighs nothing
    if (!detail::is_finite(norm + (amplitude < F{0} ? -amplitude : amplitude)))
      break; // overflow
    sum += detail::mul(amplitude,
                       std::invoke_r<F>(noise, x, y, z, stream_seed(seed, i)));
    norm += amplitude < F{0} ? -amplitude : amplitude;
    amplitude = detail::mul(amplitude, persistence);
    // An infinite coordinate stays as it is: infinity * 0 would turn it into
    // NaN.
    if (detail::is_finite(x))
      x = detail::mul(x, lacunarity);
    if (detail::is_finite(y))
      y = detail::mul(y, lacunarity);
    if (detail::is_finite(z))
      z = detail::mul(z, lacunarity);
  }
  return norm > F{0} ? sum / norm : F{0};
}

/// Fractal noise: several octaves of any base noise(x, y, seed), e.g.
/// rnd::fractal_noise_2d(x, y, rnd::simplex_noise_2d, seed, 5);
/// The result stays in [-1, 1] if the base noise does.
/// The functor is not copied, so a stateful one keeps its changes.
template <std::floating_point F, class Noise>
  requires std::is_invocable_r_v<F, Noise &, F, F, std::uint64_t>
[[nodiscard]] constexpr F
fractal_noise_2d(F x, F y, Noise &&noise, std::uint64_t seed = 0,
                 unsigned octaves = 4,
                 std::type_identity_t<F> persistence = F{1} / F{2},
                 std::type_identity_t<F> lacunarity = F{2}) {
  if (!detail::noise_domain(x) || !detail::noise_domain(y))
    return detail::noise_invalid<F>(x, y);
  if (octaves != 0 &&
      !(detail::is_finite(persistence) && detail::is_finite(lacunarity)))
    return std::numeric_limits<F>::quiet_NaN();
  if (octaves == 0)
    return F{0};
  F sum = 0, amplitude = 1, norm = 0;
  for (unsigned i = 0; i < octaves; ++i) {
    if (amplitude == F{0})
      break; // the rest weighs nothing
    if (!detail::is_finite(norm + (amplitude < F{0} ? -amplitude : amplitude)))
      break; // overflow
    sum += detail::mul(amplitude,
                       std::invoke_r<F>(noise, x, y, stream_seed(seed, i)));
    norm += amplitude < F{0} ? -amplitude : amplitude;
    amplitude = detail::mul(amplitude, persistence);
    if (detail::is_finite(x))
      x = detail::mul(x, lacunarity);
    if (detail::is_finite(y))
      y = detail::mul(y, lacunarity);
  }
  return norm > F{0} ? sum / norm : F{0};
}

/// Domain warping: samples the noise at coordinates shifted by fractal noise,
/// which bends straight features into swirls. strength 0 gives plain noise(x,
/// y, seed).
template <std::floating_point F, class Noise = PerlinNoiseFn>
  requires std::is_invocable_r_v<F, Noise &, F, F, std::uint64_t>
[[nodiscard]] constexpr F
warped_noise_2d(F x, F y, std::type_identity_t<F> strength = F{1},
                std::uint64_t seed = 0, Noise &&noise = {},
                unsigned octaves = 4,
                std::type_identity_t<F> persistence = F{1} / F{2},
                std::type_identity_t<F> lacunarity = F{2}) {
  if (!detail::is_finite(strength))
    return std::numeric_limits<F>::quiet_NaN();
  if (strength == F{0})
    return std::invoke_r<F>(noise, x, y,
                            seed); // as documented, and 9 times cheaper
  const F dx = fractal_noise_2d(x, y, noise, stream_seed(seed, 101), octaves,
                                persistence, lacunarity);
  const F dy =
      fractal_noise_2d(x + static_cast<F>(5.2L), y + static_cast<F>(1.3L),
                       noise, stream_seed(seed, 202), octaves, persistence,
                       lacunarity);
  return std::invoke_r<F>(noise, x + detail::mul(strength, dx),
                          y + detail::mul(strength, dy), seed);
}

/// Fractal Perlin noise.
template <std::floating_point F = double>
[[nodiscard]] constexpr F
fractal_noise_2d(F x, F y, std::uint64_t seed = 0, unsigned octaves = 4,
                 std::type_identity_t<F> persistence = F{1} / F{2},
                 std::type_identity_t<F> lacunarity = F{2}) {
  return fractal_noise_2d(x, y, perlin_noise_2d, seed, octaves, persistence,
                          lacunarity);
}

/// Fractal 3D Perlin noise.
template <std::floating_point F = double>
[[nodiscard]] constexpr F
fractal_noise_3d(F x, F y, F z, std::uint64_t seed = 0, unsigned octaves = 4,
                 std::type_identity_t<F> persistence = F{1} / F{2},
                 std::type_identity_t<F> lacunarity = F{2}) {
  return fractal_noise_3d(x, y, z, perlin_noise_3d, seed, octaves, persistence,
                          lacunarity);
}

} // namespace rnd


export namespace rnd {
// ------------------------------------------------------------------ more noise
// --

/// Value noise in [-1, 1]: cheaper and blockier than Perlin noise.
struct ValueNoise2Fn {
  template <std::floating_point F = double>
  [[nodiscard]] constexpr F operator()(F x, F y,
                                       std::uint64_t seed = 0) const noexcept {
    if (!detail::noise_domain(x) || !detail::noise_domain(y))
      return detail::noise_invalid<F>(x, y);
    const std::int64_t x0 = detail::floor_int(x), y0 = detail::floor_int(y);
    const F u = detail::fade(x - static_cast<F>(x0)),
            v = detail::fade(y - static_cast<F>(y0));
    const std::uint64_t key = stream_seed(seed, 0x7A1);
    const auto corner = [&](int i, int j) {
      return F{2} * detail::to_unit<F>(hash_at(key, x0 + i, y0 + j)) - F{1};
    };
    return detail::lerp_fast(detail::lerp_fast(corner(0, 0), corner(1, 0), u),
                             detail::lerp_fast(corner(0, 1), corner(1, 1), u),
                             v);
  }
};
inline constexpr ValueNoise2Fn value_noise_2d{};

/// Perlin noise that repeats every (period_x, period_y) units: seamless
/// textures and wrapping maps. Periods are >= 1; otherwise the result is NaN.
template <std::floating_point F = double>
[[nodiscard]] constexpr F tileable_noise_2d(F x, F y, std::int64_t period_x,
                                            std::int64_t period_y,
                                            std::uint64_t seed = 0) noexcept {
  if (period_x < 1 || period_y < 1)
    return std::numeric_limits<F>::quiet_NaN();
  if (!detail::noise_domain(x) || !detail::noise_domain(y))
    return detail::noise_invalid<F>(x, y);
  const std::int64_t x0 = detail::floor_int(x), y0 = detail::floor_int(y);
  const F fx = x - static_cast<F>(x0), fy = y - static_cast<F>(y0);
  const auto wrap = [](std::int64_t v, std::int64_t period) {
    const std::int64_t m = v % period;
    return m < 0 ? m + period : m;
  };
  return detail::perlin_cell(fx, fy, [&](int i, int j) {
    return detail::gradient_dot(seed, wrap(x0 + i, period_x),
                                wrap(y0 + j, period_y), fx - static_cast<F>(i),
                                fy - static_cast<F>(j));
  });
}

template <std::floating_point F> struct Cellular {
  F f1; ///< distance to the nearest feature point
  F f2; ///< distance to the second nearest; f2 - f1 draws cell borders
  std::uint64_t id; ///< identifies the nearest cell: colour, biome, region
};

/// Voronoi / cellular noise with one feature point per unit cell. Its points
/// differ from those of value noise. Invalid coordinates give NaN distances.
template <std::floating_point F = double>
[[nodiscard]] Cellular<F> cellular_noise_2d(F x, F y,
                                            std::uint64_t seed = 0) noexcept {
  if (!detail::noise_domain(x) || !detail::noise_domain(y)) {
    const F nan = std::numeric_limits<F>::quiet_NaN();
    return {nan, nan, 0};
  }
  const std::int64_t x0 = detail::floor_int(x), y0 = detail::floor_int(y);
  const F fx = x - static_cast<F>(x0), fy = y - static_cast<F>(y0);
  const std::uint64_t key = stream_seed(seed, 0xCE11);
  F best = 64, second = 64;
  std::uint64_t id = 0;
  for (int j = -2; j <= 2; ++j)
    for (int i = -2; i <= 2; ++i) {
      const std::uint64_t cell = hash_at(key, x0 + i, y0 + j);
      const F dx = static_cast<F>(i) + detail::to_unit<F>(cell) - fx;
      const F dy =
          static_cast<F>(j) + detail::to_unit<F>(stream_seed(cell, 1)) - fy;
      const F d = detail::mul(dx, dx) + detail::mul(dy, dy);
      if (d < best) {
        second = best;
        best = d;
        id = cell;
      } else if (d < second) {
        second = d;
      }
    }
  return {std::sqrt(best), std::sqrt(second), id};
}

// ------------------------------------------------------ low-discrepancy points
// -- Sample positions that cover an area more evenly than random ones.

/// Term `index` of the Halton (van der Corput) sequence in [0, 1); base >= 2.
/// Use bases 2 and 3 for 2D points.
[[nodiscard]] constexpr double halton(std::uint64_t index,
                                      std::uint32_t base) noexcept {
  if (base < 2)
    return std::numeric_limits<double>::quiet_NaN();
  double result = 0.0, digit = 1.0;
  for (; index != 0; index /= base) {
    digit /= base;
    result += detail::mul(digit, static_cast<double>(index % base));
  }
  return std::min(result, 0x1.fffffffffffffp-1);
}

/// Point `index` of the R2 sequence (M. Roberts) in [0, 1)^2, in exact fixed
/// point.
[[nodiscard]] constexpr std::array<double, 2>
r2_point(std::uint64_t index) noexcept {
  constexpr std::uint64_t half = std::uint64_t{1} << 63;
  return {detail::to_unit<double>(half + index * 0xC13F'A9A9'02A6'328Full),
          detail::to_unit<double>(half + index * 0x91E1'0DA5'C79E'7B1Dull)};
}


// ------------------------------------------------------------------- 3D noise
// -- Each kind of noise hashes the lattice with its own tag, so layers built
// from one seed are independent.

/// Value noise in [-1, 1] in three dimensions.
struct ValueNoise3Fn {
  template <std::floating_point F = double>
  [[nodiscard]] constexpr F operator()(F x, F y, F z,
                                       std::uint64_t seed = 0) const noexcept {
    if (!detail::noise_domain(x) || !detail::noise_domain(y) ||
        !detail::noise_domain(z))
      return detail::noise_invalid<F>(x, y, z);
    const std::int64_t x0 = detail::floor_int(x), y0 = detail::floor_int(y),
                       z0 = detail::floor_int(z);
    const F u = detail::fade(x - static_cast<F>(x0)),
            v = detail::fade(y - static_cast<F>(y0));
    const F w = detail::fade(z - static_cast<F>(z0));
    const std::uint64_t key = stream_seed(seed, 0x7A1);
    const auto corner = [&](int i, int j, int k) {
      return F{2} * detail::to_unit<F>(hash_at(key, x0 + i, y0 + j, z0 + k)) -
             F{1};
    };
    const auto face = [&](int k) {
      return detail::lerp_fast(
          detail::lerp_fast(corner(0, 0, k), corner(1, 0, k), u),
          detail::lerp_fast(corner(0, 1, k), corner(1, 1, k), u), v);
    };
    return detail::lerp_fast(face(0), face(1), w);
  }
};
inline constexpr ValueNoise3Fn value_noise_3d{};

/// Perlin noise that repeats every (period_x, period_y, period_z) units. With
/// time as z it gives a seamlessly looping animation. Periods are >= 1,
/// otherwise NaN.
template <std::floating_point F = double>
[[nodiscard]] constexpr F
tileable_noise_3d(F x, F y, F z, std::int64_t period_x, std::int64_t period_y,
                  std::int64_t period_z, std::uint64_t seed = 0) noexcept {
  if (period_x < 1 || period_y < 1 || period_z < 1)
    return std::numeric_limits<F>::quiet_NaN();
  if (!detail::noise_domain(x) || !detail::noise_domain(y) ||
      !detail::noise_domain(z))
    return detail::noise_invalid<F>(x, y, z);
  const std::int64_t x0 = detail::floor_int(x), y0 = detail::floor_int(y),
                     z0 = detail::floor_int(z);
  const F fx = x - static_cast<F>(x0), fy = y - static_cast<F>(y0),
          fz = z - static_cast<F>(z0);
  const auto wrap = [](std::int64_t v, std::int64_t period) {
    const std::int64_t m = v % period;
    return m < 0 ? m + period : m;
  };
  return detail::perlin_cell(fx, fy, fz, [&](int i, int j, int k) {
    return detail::gradient_dot(seed, wrap(x0 + i, period_x),
                                wrap(y0 + j, period_y), wrap(z0 + k, period_z),
                                fx - static_cast<F>(i), fy - static_cast<F>(j),
                                fz - static_cast<F>(k));
  });
}

/// Voronoi / cellular noise in three dimensions.
template <std::floating_point F = double>
[[nodiscard]] Cellular<F> cellular_noise_3d(F x, F y, F z,
                                            std::uint64_t seed = 0) noexcept {
  if (!detail::noise_domain(x) || !detail::noise_domain(y) ||
      !detail::noise_domain(z)) {
    const F nan = std::numeric_limits<F>::quiet_NaN();
    return {nan, nan, 0};
  }
  const std::int64_t x0 = detail::floor_int(x), y0 = detail::floor_int(y),
                     z0 = detail::floor_int(z);
  const F fx = x - static_cast<F>(x0), fy = y - static_cast<F>(y0),
          fz = z - static_cast<F>(z0);
  const std::uint64_t key = stream_seed(seed, 0xCE11);
  F best = 64, second = 64;
  std::uint64_t id = 0;
  const auto visit = [&](int i, int j, int k) noexcept {
    const std::uint64_t cell = hash_at(key, x0 + i, y0 + j, z0 + k);
    const F dx = static_cast<F>(i) + detail::to_unit<F>(cell) - fx;
    const F dy =
        static_cast<F>(j) + detail::to_unit<F>(stream_seed(cell, 1)) - fy;
    const F dz =
        static_cast<F>(k) + detail::to_unit<F>(stream_seed(cell, 2)) - fz;
    const F d =
        detail::mul(dx, dx) + detail::mul(dy, dy) + detail::mul(dz, dz);
    if (d < best) {
      second = best;
      best = d;
      id = cell;
    } else if (d < second) {
      second = d;
    }
  };
  // Inner 3x3x3 cube first so `second` is tight before scanning the outer shell.
  for (int k = -1; k <= 1; ++k)
    for (int j = -1; j <= 1; ++j)
      for (int i = -1; i <= 1; ++i)
        visit(i, j, k);
  const auto axis_min = [](int c, F f) constexpr noexcept -> F {
    const F lo = static_cast<F>(c);
    const F hi = lo + F{1};
    if (f < lo)
      return lo - f;
    if (f > hi)
      return f - hi;
    return F{0};
  };
  // Outer shell: skip any cell whose AABB is already >= second away.
  for (int k = -2; k <= 2; ++k) {
    const F mz = axis_min(k, fz);
    const F mz2 = detail::mul(mz, mz);
    if (mz2 >= second)
      continue;
    for (int j = -2; j <= 2; ++j) {
      const F my = axis_min(j, fy);
      const F myz2 = detail::mul(my, my) + mz2;
      if (myz2 >= second)
        continue;
      for (int i = -2; i <= 2; ++i) {
        if (i >= -1 && i <= 1 && j >= -1 && j <= 1 && k >= -1 && k <= 1)
          continue;
        const F mx = axis_min(i, fx);
        if (detail::mul(mx, mx) + myz2 >= second)
          continue;
        visit(i, j, k);
      }
    }
  }
  return {std::sqrt(best), std::sqrt(second), id};
}


// ------------------------------------------------------------------------
// Sobol --

/// Point `index` of the 2D Sobol sequence in [0, 1)^2: every power-of-two
/// prefix is evenly stratified. A non-zero `scramble` gives another such set
/// (digital shift).
[[nodiscard]] constexpr std::array<double, 2>
sobol_point(std::uint64_t index, std::uint64_t scramble = 0) noexcept {
  std::uint64_t x = 0, y = 0;
  std::uint64_t vx = std::uint64_t{1} << 63, vy = vx;
  for (; index != 0; index >>= 1, vx >>= 1, vy ^= vy >> 1)
    if ((index & 1u) != 0) {
      x ^= vx;
      y ^= vy;
    }
  if (scramble != 0) {
    x ^= stream_seed(scramble, 0);
    y ^= stream_seed(scramble, 1);
  }
  return {detail::to_unit<double>(x), detail::to_unit<double>(y)};
}

/// Point `index` of a `dim`-dimensional Halton sequence in [0, 1)^dim (1 <= dim
/// <= 32), using the first 32 prime bases. Optional `scramble` applies a Cranley-
/// Patterson shift per dimension. Error::out_of_range unless 1 <= dim <= 32.
[[nodiscard]] inline std::expected<std::vector<double>, Error>
halton_nd(std::uint64_t index, std::size_t dim, std::uint64_t scramble = 0) {
  constexpr std::array<std::uint32_t, 32> primes{
      2,  3,  5,  7,  11, 13, 17, 19, 23, 29, 31, 37, 41, 43,  47,  53,
      59, 61, 67, 71, 73, 79, 83, 89, 97, 101, 103, 107, 109, 113, 127, 131};
  if (dim == 0 || dim > primes.size())
    return std::unexpected{Error::out_of_range};
  std::vector<double> out(dim);
  for (std::size_t d = 0; d < dim; ++d) {
    double v = halton(index, primes[d]);
    if (scramble != 0) {
      v += detail::to_unit<double>(stream_seed(scramble, d));
      if (v >= 1.0)
        v -= 1.0;
    }
    out[d] = v;
  }
  return out;
}


// ------------------------------------------------------------------ curl noise
// --

/// A divergence-free flow field (the exact analytic curl of 2D Perlin noise):
/// particles driven by it swirl without bunching up. Accurate across the full
/// noise domain (no finite-difference loss or boundary jumps). Invalid
/// coordinates give NaN or zero.
template <std::floating_point F = double>
[[nodiscard]] constexpr std::array<F, 2>
curl_noise_2d(F x, F y, std::uint64_t seed = 0) noexcept {
  if (!detail::noise_domain(x) || !detail::noise_domain(y)) {
    const F v = detail::noise_invalid<F>(x, y);
    return {v, v};
  }
  const std::int64_t x0 = detail::floor_int(x), y0 = detail::floor_int(y);
  const double fx = static_cast<double>(x) - static_cast<double>(x0);
  const double fy = static_cast<double>(y) - static_cast<double>(y0);
  const double u = detail::fade(fx), du = detail::fade_deriv(fx);
  const double v = detail::fade(fy), dv = detail::fade_deriv(fy);
  const auto corner = [&](int i, int j) noexcept {
    const std::uint64_t h =
        stream_seed(stream_seed(seed, static_cast<std::uint64_t>(x0 + i)),
                    static_cast<std::uint64_t>(y0 + j));
    const auto g = detail::grad2_vec<double>(static_cast<std::size_t>(h >> 61));
    const double dx = fx - static_cast<double>(i);
    const double dy = fy - static_cast<double>(j);
    const double dot = detail::mul(g[0], dx) + detail::mul(g[1], dy);
    return std::array<double, 3>{dot, g[0], g[1]};
  };
  const auto c00 = corner(0, 0), c10 = corner(1, 0);
  const auto c01 = corner(0, 1), c11 = corner(1, 1);
  const double bottom = detail::lerp_fast(c00[0], c10[0], u);
  const double top = detail::lerp_fast(c01[0], c11[0], u);
  const double db_dx =
      detail::lerp_fast(c00[1], c10[1], u) + detail::mul(du, c10[0] - c00[0]);
  const double dt_dx =
      detail::lerp_fast(c01[1], c11[1], u) + detail::mul(du, c11[0] - c01[0]);
  const double db_dy = detail::lerp_fast(c00[2], c10[2], u);
  const double dt_dy = detail::lerp_fast(c01[2], c11[2], u);
  const double dn_dx =
      detail::mul(detail::lerp_fast(db_dx, dt_dx, v), std::numbers::sqrt2);
  const double dn_dy =
      detail::mul(detail::lerp_fast(db_dy, dt_dy, v) + detail::mul(dv, top - bottom),
                  std::numbers::sqrt2);
  return {static_cast<F>(dn_dy), static_cast<F>(-dn_dx)};
}


// --------------------------------------------------------------- ridged noise
// --

/// Ridged multifractal noise in [0, 1]: mountain ridges, lightning, veins.
/// Invalid coordinates give NaN or zero; octaves that leave the noise domain
/// are left out.
template <std::floating_point F = double>
[[nodiscard]] constexpr F ridged_noise_2d(F x, F y, std::uint64_t seed = 0,
                                          unsigned octaves = 4) noexcept {
  if (!detail::noise_domain(x) || !detail::noise_domain(y))
    return detail::noise_invalid<F>(x, y);
  if (octaves == 0)
    return F{0};
  F sum = 0, amplitude = 1, norm = 0;
  for (unsigned i = 0; i < std::min(octaves, 32u); ++i) {
    if (!detail::noise_domain(x) || !detail::noise_domain(y))
      break; // would count as a flat ridge
    const F n = perlin_noise_2d(x, y, stream_seed(seed, i));
    const F ridge = F{1} - (n < F{0} ? -n : n);
    sum += detail::mul(amplitude, detail::mul(ridge, ridge));
    norm += amplitude;
    amplitude /= F{2};
    x = detail::mul(x, F{2});
    y = detail::mul(y, F{2});
  }
  return sum / norm;
}

// ------------------------------------------------ analytical gradients & 4D --

/// 2D Perlin noise with exact analytical gradient: {value, d/dx, d/dy}.
template <std::floating_point F = double>
[[nodiscard]] constexpr std::array<F, 3>
perlin_noise_2d_grad(F x, F y, std::uint64_t seed = 0) noexcept {
  if (!detail::noise_domain(x) || !detail::noise_domain(y)) {
    const F v = detail::noise_invalid<F>(x, y);
    return {v, v, v};
  }
  const std::int64_t x0 = detail::floor_int(x), y0 = detail::floor_int(y);
  const double fx = static_cast<double>(x) - static_cast<double>(x0);
  const double fy = static_cast<double>(y) - static_cast<double>(y0);
  const double u = detail::fade(fx), du = detail::fade_deriv(fx);
  const double v = detail::fade(fy), dv = detail::fade_deriv(fy);
  const auto corner = [&](int i, int j) noexcept {
    const std::uint64_t h =
        stream_seed(stream_seed(seed, static_cast<std::uint64_t>(x0 + i)),
                    static_cast<std::uint64_t>(y0 + j));
    const auto g = detail::grad2_vec<double>(static_cast<std::size_t>(h >> 61));
    const double dx = fx - static_cast<double>(i);
    const double dy = fy - static_cast<double>(j);
    const double dot = detail::mul(g[0], dx) + detail::mul(g[1], dy);
    return std::array<double, 3>{dot, g[0], g[1]};
  };
  const auto c00 = corner(0, 0), c10 = corner(1, 0);
  const auto c01 = corner(0, 1), c11 = corner(1, 1);
  const double bottom = detail::lerp_fast(c00[0], c10[0], u);
  const double top = detail::lerp_fast(c01[0], c11[0], u);
  const double val =
      detail::mul(detail::lerp_fast(bottom, top, v), std::numbers::sqrt2);
  const double db_dx =
      detail::lerp_fast(c00[1], c10[1], u) + detail::mul(du, c10[0] - c00[0]);
  const double dt_dx =
      detail::lerp_fast(c01[1], c11[1], u) + detail::mul(du, c11[0] - c01[0]);
  const double db_dy = detail::lerp_fast(c00[2], c10[2], u);
  const double dt_dy = detail::lerp_fast(c01[2], c11[2], u);
  const double dn_dx =
      detail::mul(detail::lerp_fast(db_dx, dt_dx, v), std::numbers::sqrt2);
  const double dn_dy = detail::mul(
      detail::lerp_fast(db_dy, dt_dy, v) + detail::mul(dv, top - bottom),
      std::numbers::sqrt2);
  return {static_cast<F>(std::clamp(val, -1.0, 1.0)), static_cast<F>(dn_dx),
          static_cast<F>(dn_dy)};
}

/// 2D simplex noise with exact analytical gradient: {value, d/dx, d/dy}.
template <std::floating_point F = double>
[[nodiscard]] constexpr std::array<F, 3>
simplex_noise_2d_grad(F x, F y, std::uint64_t seed = 0) noexcept {
  if (!detail::noise_domain(x) || !detail::noise_domain(y)) {
    const F v = detail::noise_invalid<F>(x, y);
    return {v, v, v};
  }
  constexpr double skew = 0.366025403784438647;
  constexpr double unskew = 0.211324865405187118;
  const double xd = static_cast<double>(x), yd = static_cast<double>(y);
  const double s = detail::mul(xd + yd, skew);
  const std::int64_t i = detail::floor_int(xd + s),
                     j = detail::floor_int(yd + s);
  const double t = detail::mul(static_cast<double>(i + j), unskew);
  const double x0 = xd - (static_cast<double>(i) - t);
  const double y0 = yd - (static_cast<double>(j) - t);
  const std::int64_t i1 = x0 > y0 ? 1 : 0;
  const std::int64_t j1 = 1 - i1;
  const std::uint64_t key = stream_seed(seed, 0x51A);
  double val = 0.0, dval_dx = 0.0, dval_dy = 0.0;
  const auto add_corner = [&](std::int64_t cx, std::int64_t cy, double dx,
                              double dy) noexcept {
    const double f = 0.5 - detail::mul(dx, dx) - detail::mul(dy, dy);
    if (f <= 0.0)
      return;
    const std::uint64_t h =
        stream_seed(stream_seed(key, static_cast<std::uint64_t>(cx)),
                    static_cast<std::uint64_t>(cy));
    const auto g = detail::grad2_vec<double>(static_cast<std::size_t>(h >> 61));
    const double f2 = detail::mul(f, f);
    const double f3 = detail::mul(f2, f);
    const double f4 = detail::mul(f2, f2);
    const double dot = detail::mul(g[0], dx) + detail::mul(g[1], dy);
    val += detail::mul(f4, dot);
    const double k = detail::mul(-8.0, detail::mul(f3, dot));
    dval_dx += detail::mul(k, dx) + detail::mul(f4, g[0]);
    dval_dy += detail::mul(k, dy) + detail::mul(f4, g[1]);
  };
  add_corner(i, j, x0, y0);
  add_corner(i + i1, j + j1, x0 - static_cast<double>(i1) + unskew,
             y0 - static_cast<double>(j1) + unskew);
  add_corner(i + 1, j + 1, x0 - 1.0 + 2.0 * unskew, y0 - 1.0 + 2.0 * unskew);
  return {static_cast<F>(std::clamp(detail::mul(val, 99.0), -1.0, 1.0)),
          static_cast<F>(detail::mul(dval_dx, 99.0)),
          static_cast<F>(detail::mul(dval_dy, 99.0))};
}

/// 4D Perlin gradient noise in [-1, 1] (ideal for seamlessly looping 3D
/// animations or 2D toroidal textures).
struct PerlinNoise4Fn {
  template <std::floating_point F = double>
  [[nodiscard]] constexpr F operator()(F x, F y, F z, F w,
                                       std::uint64_t seed = 0) const noexcept {
    if (!detail::noise_domain(x) || !detail::noise_domain(y) ||
        !detail::noise_domain(z) || !detail::noise_domain(w))
      return detail::noise_invalid<F>(x, y, z, w);
    const std::int64_t x0 = detail::floor_int(x), y0 = detail::floor_int(y),
                       z0 = detail::floor_int(z), w0 = detail::floor_int(w);
    const F fx = x - static_cast<F>(x0), fy = y - static_cast<F>(y0),
            fz = z - static_cast<F>(z0), fw = w - static_cast<F>(w0);
    const F u = detail::fade(fx), v = detail::fade(fy), s = detail::fade(fz),
            t = detail::fade(fw);
    const auto grad4 = [&](int i, int j, int k, int l) noexcept -> F {
      const std::uint64_t h = stream_seed(
          stream_seed(
              stream_seed(stream_seed(seed, static_cast<std::uint64_t>(x0 + i)),
                          static_cast<std::uint64_t>(y0 + j)),
              static_cast<std::uint64_t>(z0 + k)),
          static_cast<std::uint64_t>(w0 + l));
      // 32 4D cube-face-edge directions (one coordinate 0, others +-1).
      const std::size_t idx = static_cast<std::size_t>(h >> 59);
      const F dx = fx - static_cast<F>(i), dy = fy - static_cast<F>(j),
              dz = fz - static_cast<F>(k), dw = fw - static_cast<F>(l);
      const F a = (idx & 1u) != 0 ? F{-1} : F{1};
      const F b = (idx & 2u) != 0 ? F{-1} : F{1};
      const F c = (idx & 4u) != 0 ? F{-1} : F{1};
      switch (idx >> 3) {
      case 0:
        return detail::mul(a, dy) + detail::mul(b, dz) + detail::mul(c, dw);
      case 1:
        return detail::mul(a, dx) + detail::mul(b, dz) + detail::mul(c, dw);
      case 2:
        return detail::mul(a, dx) + detail::mul(b, dy) + detail::mul(c, dw);
      default:
        return detail::mul(a, dx) + detail::mul(b, dy) + detail::mul(c, dz);
      }
    };
    const auto cube = [&](int l) noexcept -> F {
      const F front = detail::lerp_fast(
          detail::lerp_fast(grad4(0, 0, 0, l), grad4(1, 0, 0, l), u),
          detail::lerp_fast(grad4(0, 1, 0, l), grad4(1, 1, 0, l), u), v);
      const F back = detail::lerp_fast(
          detail::lerp_fast(grad4(0, 0, 1, l), grad4(1, 0, 1, l), u),
          detail::lerp_fast(grad4(0, 1, 1, l), grad4(1, 1, 1, l), u), v);
      return detail::lerp_fast(front, back, s);
    };
    return std::clamp(
        detail::mul(detail::lerp_fast(cube(0), cube(1), t),
                    static_cast<F>(0.88L)),
        F{-1}, F{1});
  }
};
inline constexpr PerlinNoise4Fn perlin_noise_4d{};

// -------------------------------------------------- multidimensional Sobol --

/// High-dimensional Sobol sequence generator (up to 32 dimensions) using
/// Joe & Kuo primitive polynomials and initial direction numbers, Gray-code
/// stepping (1 XOR per dimension), and optional Laine-Karras Owen scrambling.
class SobolNd {
public:
  static constexpr std::size_t max_dim = 32;

  [[nodiscard]] static std::expected<SobolNd, Error>
  make(std::size_t dim, std::uint64_t scramble_seed = 0) {
    if (dim == 0 || dim > max_dim)
      return std::unexpected{Error::out_of_range};
    SobolNd s;
    s.dim_ = dim;
    s.scramble_ = scramble_seed;
    s.state_.assign(dim, 0);
    s.dirs_.resize(dim * 32);
    for (std::size_t b = 0; b < 32; ++b)
      s.dirs_[b] = std::uint32_t{1} << (31 - b);
    struct Poly {
      unsigned deg;
      std::uint32_t a;
      std::array<std::uint32_t, 8> m;
    };
    static constexpr std::array<Poly, 31> polys{{
        {1, 0, {1}},
        {2, 1, {1, 3}},
        {3, 1, {1, 3, 1}},
        {3, 2, {1, 1, 1}},
        {4, 1, {1, 1, 3, 3}},
        {4, 4, {1, 3, 5, 13}},
        {5, 2, {1, 1, 5, 5, 17}},
        {5, 4, {1, 1, 5, 5, 5}},
        {5, 7, {1, 1, 7, 11, 19}},
        {5, 11, {1, 1, 5, 1, 1}},
        {5, 13, {1, 1, 1, 3, 11}},
        {5, 14, {1, 3, 5, 5, 31}},
        {6, 1, {1, 3, 3, 9, 7, 49}},
        {6, 13, {1, 1, 1, 15, 21, 21}},
        {6, 16, {1, 3, 1, 13, 27, 49}},
        {6, 19, {1, 1, 1, 15, 7, 5}},
        {6, 22, {1, 3, 1, 15, 13, 25}},
        {6, 25, {1, 1, 5, 5, 19, 61}},
        {7, 1, {1, 3, 7, 11, 23, 15, 103}},
        {7, 4, {1, 3, 7, 13, 13, 15, 69}},
        {7, 7, {1, 1, 3, 13, 7, 35, 63}},
        {7, 8, {1, 3, 5, 9, 1, 25, 53}},
        {7, 14, {1, 3, 1, 13, 9, 35, 107}},
        {7, 19, {1, 3, 1, 5, 27, 61, 31}},
        {7, 21, {1, 1, 5, 11, 19, 41, 61}},
        {7, 28, {1, 3, 5, 3, 3, 13, 69}},
        {7, 31, {1, 1, 7, 13, 1, 19, 1}},
        {7, 32, {1, 3, 7, 5, 13, 19, 59}},
        {7, 37, {1, 1, 3, 9, 25, 29, 41}},
        {7, 41, {1, 3, 5, 13, 23, 1, 55}},
        {7, 42, {1, 3, 7, 3, 13, 59, 17}},
    }};
    for (std::size_t d = 1; d < dim; ++d) {
      const auto &p = polys[d - 1];
      std::uint32_t *v = &s.dirs_[d * 32];
      for (std::size_t i = 0; i < p.deg; ++i)
        v[i] = p.m[i] << (31 - i);
      for (std::size_t i = p.deg; i < 32; ++i) {
        std::uint32_t val = v[i - p.deg] ^ (v[i - p.deg] >> p.deg);
        for (unsigned k = 1; k < p.deg; ++k)
          if (((p.a >> (p.deg - 1 - k)) & 1u) != 0)
            val ^= v[i - k];
        v[i] = val;
      }
    }
    return s;
  }

  [[nodiscard]] std::size_t dim() const noexcept { return dim_; }
  [[nodiscard]] std::uint32_t index() const noexcept { return index_; }

  void reset() noexcept {
    index_ = 0;
    std::ranges::fill(state_, 0u);
  }

  /// Writes the next point in [0, 1)^dim into `out` (O(dim): 1 XOR per axis).
  void next(std::span<double> out) {
    if (out.size() != dim_)
      throw std::invalid_argument{"rnd::SobolNd::next: wrong dimension"};
    if (index_ == 0) {
      for (std::size_t d = 0; d < dim_; ++d)
        out[d] = to_double(0u, d);
    } else {
      const unsigned c = static_cast<unsigned>(std::countr_zero(index_));
      for (std::size_t d = 0; d < dim_; ++d) {
        state_[d] ^= dirs_[d * 32 + c];
        out[d] = to_double(state_[d], d);
      }
    }
    ++index_;
  }

  [[nodiscard]] std::vector<double> next() {
    std::vector<double> out(dim_);
    next(out);
    return out;
  }

private:
  static constexpr std::uint32_t laine_karras(std::uint32_t x,
                                              std::uint32_t seed) noexcept {
    auto rev32 = [](std::uint32_t v) constexpr noexcept {
      v = ((v >> 1) & 0x55555555u) | ((v & 0x55555555u) << 1);
      v = ((v >> 2) & 0x33333333u) | ((v & 0x33333333u) << 2);
      v = ((v >> 4) & 0x0f0f0f0fu) | ((v & 0x0f0f0f0fu) << 4);
      v = ((v >> 8) & 0x00ff00ffu) | ((v & 0x00ff00ffu) << 8);
      return (v >> 16) | (v << 16);
    };
    x = rev32(x);
    x += seed;
    x ^= x * 0x6c50b47cu;
    x ^= x * 0xb82f1e52u;
    x ^= x * 0xc7afe638u;
    x ^= x * 0x8d22f6e6u;
    return rev32(x);
  }

  [[nodiscard]] double to_double(std::uint32_t v,
                                 std::size_t d) const noexcept {
    if (scramble_ != 0)
      v = laine_karras(
          v, static_cast<std::uint32_t>(stream_seed(scramble_, d) >> 32));
    return static_cast<double>(v) * 0x1p-32;
  }

  std::size_t dim_ = 0;
  std::uint64_t scramble_ = 0;
  std::uint32_t index_ = 0;
  std::vector<std::uint32_t> state_;
  std::vector<std::uint32_t> dirs_;
};


} // namespace rnd
