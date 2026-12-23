
export module Random:parallel;

import std;
import :core;
import :engines;
import :noise;
import :rng;
import :global;

#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(_MSC_VER)
#pragma fp_contract(off)
#endif

namespace rnd::detail {

// Work is split into fixed chunks, each with its own stream, so results do not
// depend on the number of threads or on scheduling.
inline constexpr std::uint64_t chunk_size = 4096;

[[nodiscard]] constexpr std::uint64_t
chunk_count(std::uint64_t items) noexcept {
  return items / chunk_size + (items % chunk_size != 0 ? 1 : 0);
}

// Calls body(chunk) for every chunk, on up to `threads` threads (0: all cores).
// The first exception thrown by body is rethrown after all threads have
// stopped.
template <class Body>
void run_chunks(std::uint64_t chunks, unsigned threads, const Body &body) {
  if (chunks == 0)
    return;
  if (threads == 0)
    threads = std::max(1u, std::thread::hardware_concurrency());
  threads = std::min(threads, 1024u);
  if (chunks <= 1 || threads == 1) {
    for (std::uint64_t chunk = 0; chunk < chunks; ++chunk)
      body(chunk);
    return;
  }
  std::atomic<std::uint64_t> next{0};
  std::atomic<bool> failed{false};
  std::exception_ptr error;
  std::mutex error_mutex;
  const auto work = [&]() noexcept {
    try {
      while (!failed.load(std::memory_order_relaxed)) {
        const std::uint64_t chunk =
            next.fetch_add(1, std::memory_order_relaxed);
        if (chunk >= chunks)
          break;
        body(chunk);
      }
    } catch (...) {
      const std::scoped_lock lock{error_mutex};
      if (!error)
        error = std::current_exception();
      failed = true;
    }
  };
  {
    std::vector<std::jthread> pool;
    const std::uint64_t extra = std::min<std::uint64_t>(threads, chunks) - 1;
    pool.reserve(static_cast<std::size_t>(extra));
    try {
      for (std::uint64_t i = 0; i < extra; ++i)
        pool.emplace_back(work);
    } catch (const std::system_error &) {
      // The system is out of threads: those already running are enough.
    } catch (...) {
      failed.store(true, std::memory_order_relaxed);
      throw;
    }
    work(); // the calling thread helps
  }
  if (error)
    std::rethrow_exception(error);
}

} // namespace rnd::detail

export namespace rnd {

/// Fills `out` with fn(rng), in parallel. The result depends only on the seed
/// and fn, never on the thread count. fn is called from several threads at
/// once, so it must be callable as const (a mutable lambda or a std::
/// distribution is rejected).
///     std::vector<double> v(10'000'000);
///     rnd::parallel_generate(v, 42, [](auto& r) { return r.normal(); });
template <std::ranges::random_access_range R, class Fn>
  requires std::ranges::sized_range<R> &&
           std::is_lvalue_reference_v<
               std::ranges::range_reference_t<R>> // not vector<bool>: bits race
           && std::invocable<const Fn &, DefaultRng &> &&
           std::assignable_from<std::ranges::range_reference_t<R>,
                                std::invoke_result_t<const Fn &, DefaultRng &>>
void parallel_generate(R &&out, std::uint64_t seed_value, const Fn &fn,
                       unsigned threads = 0) {
  const auto size = static_cast<std::uint64_t>(std::ranges::size(out));
  const auto first = std::ranges::begin(out);
  detail::run_chunks(
      detail::chunk_count(size), threads, [&](std::uint64_t chunk) {
        DefaultRng rng{stream_seed(seed_value, chunk)};
        const std::uint64_t begin = chunk * detail::chunk_size;
        const std::uint64_t end = std::min(begin + detail::chunk_size, size);
        for (std::uint64_t i = begin; i < end; ++i)
          first[static_cast<std::ranges::range_difference_t<R>>(i)] =
              std::invoke(fn, rng);
      });
}

/// Result of a Monte Carlo run.
struct Estimate {
  double mean = 0.0;
  double variance = 0.0; ///< sample variance of one trial
  double standard_error =
      0.0; ///< of the mean: about 95 % of runs fall within 2 of these
  std::uint64_t trials = 0;
};

/// Runs fn(rng) `trials` times in parallel and summarizes the results (bool
/// counts as 0 or 1, so the mean is then a probability). Reproducible on any
/// thread count. fn is called from several threads at once, so it must be
/// callable as const.
///     auto e = rnd::simulate(1'000'000, 7, [](auto& r) { return r.dice(3, 6)
///     >= 15; });
template <class Fn>
  requires std::invocable<const Fn &, DefaultRng &> &&
           std::convertible_to<std::invoke_result_t<const Fn &, DefaultRng &>,
                               double>
[[nodiscard]] Estimate simulate(std::uint64_t trials, std::uint64_t seed_value,
                                const Fn &fn, unsigned threads = 0) {
  struct Part {
    std::uint64_t count = 0;
    double mean = 0.0, m2 = 0.0;
  };
  constexpr std::uint64_t batch =
      4096; // chunks: memory does not grow with trials
  const std::uint64_t chunks = detail::chunk_count(trials);
  std::vector<Part> parts(static_cast<std::size_t>(std::min(chunks, batch)));
  Part total; // merged in chunk order, so rounding is the same on every run
  for (std::uint64_t first = 0; first < chunks; first += batch) {
    const std::uint64_t count = std::min(batch, chunks - first);
    detail::run_chunks(count, threads, [&](std::uint64_t slot) {
      const std::uint64_t chunk = first + slot;
      DefaultRng rng{stream_seed(seed_value, chunk)};
      const std::uint64_t n =
          std::min(detail::chunk_size, trials - chunk * detail::chunk_size);
      Part part; // local: neighbouring elements of parts share cache lines
      for (std::uint64_t i = 0; i < n; ++i) { // Welford's update
        const auto x = static_cast<double>(std::invoke(fn, rng));
        ++part.count;
        const double delta = x - part.mean;
        part.mean += delta / static_cast<double>(part.count);
        part.m2 += detail::mul(delta, x - part.mean);
      }
      parts[static_cast<std::size_t>(slot)] = part;
    });
    for (const Part &p :
         std::span{parts}.first(static_cast<std::size_t>(count))) {
      if (total.count == 0) {
        total = p;
        continue;
      }
      const std::uint64_t n = total.count + p.count;
      const double tc = static_cast<double>(total.count);
      const double pc = static_cast<double>(p.count);
      const double nd = static_cast<double>(n);
      const double delta = p.mean - total.mean;
      total.mean += detail::mul(delta, pc / nd);
      total.m2 += p.m2 + detail::mul(detail::mul(delta, delta),
                                     detail::mul(tc, pc) / nd);
      total.count = n;
    }
  }
  Estimate result{total.mean, 0.0, 0.0, trials};
  if (trials > 1) {
    const double nd = static_cast<double>(total.count);
    result.variance = total.m2 / static_cast<double>(total.count - 1);
    result.standard_error = std::sqrt(result.variance / nd);
  }
  return result;
}


// ----------------------------------------------------------------- noise grids
// --

/// Fills a row-major grid with noise(x0 + column * step, y0 + row * step), in
/// parallel. The height is size / width. noise is called from several threads
/// and must be callable as const.
///     rnd::fill_noise_2d(map, 1024, 0.0, 0.0, 0.01,
///                        [](double x, double y) { return
///                        rnd::perlin_noise_2d(x, y, 7); });
/// Error::size_mismatch if the size is not a multiple of width.
template <std::ranges::random_access_range R, class Noise>
  requires std::ranges::sized_range<R> &&
           std::floating_point<std::ranges::range_value_t<R>> &&
           std::is_lvalue_reference_v<std::ranges::range_reference_t<R>> &&
           std::assignable_from<std::ranges::range_reference_t<R>,
                                std::ranges::range_value_t<R>> &&
           std::invocable<const Noise &, std::ranges::range_value_t<R>,
                          std::ranges::range_value_t<R>> &&
           std::convertible_to<std::invoke_result_t<
                                   const Noise &, std::ranges::range_value_t<R>,
                                   std::ranges::range_value_t<R>>,
                               std::ranges::range_value_t<R>>
[[nodiscard]] std::expected<void, Error>
fill_noise_2d(R &&out, std::size_t width, std::ranges::range_value_t<R> x0,
              std::ranges::range_value_t<R> y0,
              std::ranges::range_value_t<R> step, const Noise &noise,
              unsigned threads = 0) {
  using F = std::ranges::range_value_t<R>;
  const auto size = static_cast<std::uint64_t>(std::ranges::size(out));
  if (size == 0)
    return {};
  if (width == 0 || size % width != 0)
    return std::unexpected{Error::size_mismatch};
  const auto first = std::ranges::begin(out);
  detail::run_chunks(
      detail::chunk_count(size), threads, [&](std::uint64_t chunk) {
        const std::uint64_t begin = chunk * detail::chunk_size;
        const std::uint64_t end = std::min(begin + detail::chunk_size, size);
        std::uint64_t col = begin % width;
        std::uint64_t row = begin / width;
        for (std::uint64_t i = begin; i < end; ++i) {
          const F x = x0 + detail::mul(static_cast<F>(col), step);
          const F y = y0 + detail::mul(static_cast<F>(row), step);
          first[static_cast<std::ranges::range_difference_t<R>>(i)] =
              static_cast<F>(std::invoke(noise, x, y));
          if (++col == width) {
            col = 0;
            ++row;
          }
        }
      });
  return {};
}


} // namespace rnd
