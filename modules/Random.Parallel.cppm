
module;

#include <version>

export module Random:parallel;

import std;
import :core;
import :engines;
import :rng;

#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(_MSC_VER)
#pragma fp_contract(off)
#endif

export namespace rnd {

/// Execution settings for parallel algorithms.
struct ParallelOptions {
  unsigned threads = 0;           ///< 0 = hardware_concurrency()
  std::uint64_t chunk_size = 4096; ///< items per independent stream chunk
};

/// Explicit, non-singleton thread pool (safe with POSIX fork() when destroyed
/// before forking, or never created as a global static).
class ThreadPool {
public:
  explicit ThreadPool(unsigned threads = 0) {
    if (threads == 0)
      threads = std::max(1u, std::thread::hardware_concurrency());
    threads = std::min(threads, 1024u);
    if (threads <= 1)
      return;
    workers_.reserve(threads - 1);
    for (unsigned i = 0; i < threads - 1; ++i)
      workers_.emplace_back(&ThreadPool::worker_loop, this);
  }

  ~ThreadPool() {
    {
      const std::scoped_lock lock{mutex_};
      stopping_ = true;
    }
    cv_.notify_all();
    workers_.clear();
  }

  ThreadPool(const ThreadPool &) = delete;
  ThreadPool &operator=(const ThreadPool &) = delete;
  ThreadPool(ThreadPool &&) = delete;
  ThreadPool &operator=(ThreadPool &&) = delete;

  [[nodiscard]] unsigned thread_count() const noexcept {
    return static_cast<unsigned>(workers_.size() + 1);
  }

  /// Runs `body(chunk)` for chunk in [0, chunks), using this pool's workers
  /// plus the calling thread. Propagates the first thrown exception.
  template <class Body>
  void run_chunks(std::uint64_t chunks, const Body &body) {
    if (chunks == 0)
      return;
    if (chunks <= 1 || workers_.empty()) {
      for (std::uint64_t chunk = 0; chunk < chunks; ++chunk)
        body(chunk);
      return;
    }
    Job job;
    job.chunks = chunks;
    job.fn = &ThreadPool::invoke_chunk<Body>;
    job.ctx = const_cast<Body *>(&body);
    {
      const std::scoped_lock lock{mutex_};
      active_ = &job;
      ++generation_;
    }
    cv_.notify_all();
    execute_job(job);
    {
      std::unique_lock lock{mutex_};
      done_cv_.wait(lock, [&] { return job.finished_workers == workers_.size(); });
      active_ = nullptr;
    }
    if (job.error)
      std::rethrow_exception(job.error);
  }

private:
  template <class Body>
  static void invoke_chunk(void *ctx, std::uint64_t chunk) {
    (*static_cast<const Body *>(ctx))(chunk);
  }

#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4324) // structure padded due to alignas(64)
#endif
  struct Job {
    std::uint64_t chunks = 0;
    void (*fn)(void *, std::uint64_t) = nullptr;
    void *ctx = nullptr;
    alignas(64) std::atomic<std::uint64_t> next{0};
    alignas(64) std::atomic<bool> failed{false};
    std::size_t finished_workers = 0;
    std::exception_ptr error;
    std::mutex error_mutex;
  };
#if defined(_MSC_VER)
#pragma warning(pop)
#endif

  void execute_job(Job &job) noexcept {
    try {
      while (!job.failed.load(std::memory_order_relaxed)) {
        const std::uint64_t chunk =
            job.next.fetch_add(1, std::memory_order_relaxed);
        if (chunk >= job.chunks)
          break;
        job.fn(job.ctx, chunk);
      }
    } catch (...) {
      const std::scoped_lock lock{job.error_mutex};
      if (!job.error)
        job.error = std::current_exception();
      job.failed.store(true, std::memory_order_relaxed);
    }
  }

  void worker_loop() noexcept {
    std::uint64_t seen_gen = 0;
    for (;;) {
      Job *job = nullptr;
      {
        std::unique_lock lock{mutex_};
        cv_.wait(lock, [&] { return stopping_ || generation_ != seen_gen; });
        if (stopping_)
          return;
        seen_gen = generation_;
        job = active_;
      }
      if (job) {
        execute_job(*job);
        const std::scoped_lock lock{mutex_};
        if (++job->finished_workers == workers_.size())
          done_cv_.notify_one();
      }
    }
  }

  std::mutex mutex_;
  std::condition_variable cv_;
  std::condition_variable done_cv_;
  Job *active_ = nullptr;
  std::uint64_t generation_ = 0;
  bool stopping_ = false;
  std::vector<std::jthread> workers_;
};

} // namespace rnd

namespace rnd::detail {

inline constexpr std::uint64_t default_chunk_size = 4096;

[[nodiscard]] constexpr std::uint64_t
chunk_count(std::uint64_t items,
            std::uint64_t chunk_size = default_chunk_size) noexcept {
  if (chunk_size == 0)
    chunk_size = default_chunk_size;
  return items / chunk_size + (items % chunk_size != 0 ? 1 : 0);
}

#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4324) // structure padded due to alignas(64)
#endif
struct alignas(64) CacheAlignedCounter {
  std::atomic<std::uint64_t> value{0};
};
struct alignas(64) CacheAlignedFlag {
  std::atomic<bool> value{false};
};
#if defined(_MSC_VER)
#pragma warning(pop)
#endif

// Calls body(chunk) for every chunk, on up to `threads` threads (0: all cores).
// Uses separate cache lines for `next` and `failed` to avoid false sharing.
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
  CacheAlignedCounter next_line;
  CacheAlignedFlag fail_line;
  std::exception_ptr error;
  std::mutex error_mutex;
  const auto work = [&]() noexcept {
    try {
      while (!fail_line.value.load(std::memory_order_relaxed)) {
        const std::uint64_t chunk =
            next_line.value.fetch_add(1, std::memory_order_relaxed);
        if (chunk >= chunks)
          break;
        body(chunk);
      }
    } catch (...) {
      const std::scoped_lock lock{error_mutex};
      if (!error)
        error = std::current_exception();
      fail_line.value.store(true, std::memory_order_relaxed);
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
      fail_line.value.store(true, std::memory_order_relaxed);
      throw;
    }
    work();
  }
  if (error)
    std::rethrow_exception(error);
}

} // namespace rnd::detail

export namespace rnd::detail {

struct WelfordPart {
  std::uint64_t count = 0;
  double mean = 0.0;
  double m2 = 0.0;
  double min = std::numeric_limits<double>::infinity();
  double max = -std::numeric_limits<double>::infinity();

  void push(double x) noexcept {
    ++count;
    if (x < min)
      min = x;
    if (x > max)
      max = x;
    const double delta = x - mean;
    mean += delta / static_cast<double>(count);
    m2 += mul(delta, x - mean);
  }

  void merge(const WelfordPart &p) noexcept {
    if (p.count == 0)
      return;
    if (count == 0) {
      *this = p;
      return;
    }
    if (p.min < min)
      min = p.min;
    if (p.max > max)
      max = p.max;
    const std::uint64_t n = count + p.count;
    const double tc = static_cast<double>(count);
    const double pc = static_cast<double>(p.count);
    const double nd = static_cast<double>(n);
    const double delta = p.mean - mean;
    mean += mul(delta, pc / nd);
    m2 += p.m2 + mul(mul(delta, delta), mul(tc, pc) / nd);
    count = n;
  }
};

} // namespace rnd::detail

export namespace rnd {

/// Fills `out` with fn(rng), in parallel, using an explicit ThreadPool.
/// Requires a borrowed_range so rvalue containers are rejected at compile time.
template <class Engine = DefaultEngine, std::ranges::random_access_range R,
          class Fn>
  requires std::ranges::sized_range<R> && std::ranges::borrowed_range<R> &&
           std::is_lvalue_reference_v<std::ranges::range_reference_t<R>> &&
           std::invocable<const Fn &, Rng<Engine> &> &&
           std::assignable_from<std::ranges::range_reference_t<R>,
                                std::invoke_result_t<const Fn &, Rng<Engine> &>>
void parallel_generate(ThreadPool &pool, R &&out, std::uint64_t seed_value,
                       const Fn &fn,
                       std::uint64_t chunk_size = detail::default_chunk_size) {
  if (chunk_size == 0)
    chunk_size = detail::default_chunk_size;
  const auto size = static_cast<std::uint64_t>(std::ranges::size(out));
  const auto first = std::ranges::begin(out);
  pool.run_chunks(
      detail::chunk_count(size, chunk_size), [&](std::uint64_t chunk) {
        Rng<Engine> rng{stream_seed(seed_value, chunk)};
        const std::uint64_t begin = chunk * chunk_size;
        const std::uint64_t end = std::min(begin + chunk_size, size);
        for (std::uint64_t i = begin; i < end; ++i)
          first[static_cast<std::ranges::range_difference_t<R>>(i)] =
              std::invoke(fn, rng);
      });
}

/// Fills `out` with fn(rng), in parallel. The result depends only on the seed
/// and fn, never on the thread count.
template <class Engine = DefaultEngine, std::ranges::random_access_range R,
          class Fn>
  requires std::ranges::sized_range<R> && std::ranges::borrowed_range<R> &&
           std::is_lvalue_reference_v<std::ranges::range_reference_t<R>> &&
           std::invocable<const Fn &, Rng<Engine> &> &&
           std::assignable_from<std::ranges::range_reference_t<R>,
                                std::invoke_result_t<const Fn &, Rng<Engine> &>>
void parallel_generate(R &&out, std::uint64_t seed_value, const Fn &fn,
                       unsigned threads = 0,
                       std::uint64_t chunk_size = detail::default_chunk_size) {
  if (chunk_size == 0)
    chunk_size = detail::default_chunk_size;
  const auto size = static_cast<std::uint64_t>(std::ranges::size(out));
  const auto first = std::ranges::begin(out);
  detail::run_chunks(detail::chunk_count(size, chunk_size), threads,
                     [&](std::uint64_t chunk) {
                       Rng<Engine> rng{stream_seed(seed_value, chunk)};
                       const std::uint64_t begin = chunk * chunk_size;
                       const std::uint64_t end =
                           std::min(begin + chunk_size, size);
                       for (std::uint64_t i = begin; i < end; ++i)
                         first[static_cast<std::ranges::range_difference_t<R>>(
                             i)] = std::invoke(fn, rng);
                     });
}

template <class Engine = DefaultEngine, std::ranges::random_access_range R,
          class Fn>
  requires std::ranges::sized_range<R> && std::ranges::borrowed_range<R> &&
           std::is_lvalue_reference_v<std::ranges::range_reference_t<R>> &&
           std::invocable<const Fn &, Rng<Engine> &> &&
           std::assignable_from<std::ranges::range_reference_t<R>,
                                std::invoke_result_t<const Fn &, Rng<Engine> &>>
void parallel_generate(R &&out, std::uint64_t seed_value, const Fn &fn,
                       ParallelOptions opts) {
  parallel_generate<Engine>(std::forward<R>(out), seed_value, fn, opts.threads,
                            opts.chunk_size);
}

/// High-speed deterministic parallel buffer fill using Xoshiro256x4.
inline void parallel_fill_bytes(std::span<std::byte> out,
                                std::uint64_t seed_value,
                                ParallelOptions opts = {}) {
  const std::uint64_t chunk_size =
      opts.chunk_size == 0 ? 65536 : opts.chunk_size;
  const auto size = static_cast<std::uint64_t>(out.size());
  detail::run_chunks(detail::chunk_count(size, chunk_size), opts.threads,
                     [&](std::uint64_t chunk) {
                       Rng<Xoshiro256x4> rng{stream_seed(seed_value, chunk)};
                       const std::uint64_t begin = chunk * chunk_size;
                       const std::uint64_t len =
                           std::min(chunk_size, size - begin);
                       rng.fill_bytes(out.subspan(
                           static_cast<std::size_t>(begin),
                           static_cast<std::size_t>(len)));
                     });
}

/// Result of a Monte Carlo run.
struct Estimate {
  double mean = 0.0;
  double variance = 0.0;       ///< sample variance of one trial
  double standard_error = 0.0; ///< of the mean
  std::uint64_t trials = 0;
  double min = 0.0;
  double max = 0.0;

  [[nodiscard]] double stddev() const noexcept {
    return std::sqrt(std::max(0.0, variance));
  }

  /// Symmetric Wald confidence interval [mean - z*SE, mean + z*SE].
  [[nodiscard]] std::pair<double, double>
  confidence_interval(double z = 1.959963984540054) const noexcept {
    const double half = detail::mul(z, standard_error);
    return {mean - half, mean + half};
  }

  /// Relative standard error SE / |mean| (infinity when mean == 0).
  [[nodiscard]] double relative_error() const noexcept {
    const double abs_m = std::fabs(mean);
    return abs_m > 0.0 ? standard_error / abs_m
                       : std::numeric_limits<double>::infinity();
  }

  /// Combines two independent Estimates (e.g. from different cluster nodes).
  [[nodiscard]] static Estimate merge(const Estimate &a,
                                      const Estimate &b) noexcept {
    if (a.trials == 0)
      return b;
    if (b.trials == 0)
      return a;
    detail::WelfordPart wa{a.trials, a.mean,
                           a.trials > 1 ? detail::mul(
                                              a.variance,
                                              static_cast<double>(a.trials - 1))
                                        : 0.0,
                           a.min, a.max};
    detail::WelfordPart wb{b.trials, b.mean,
                           b.trials > 1 ? detail::mul(
                                              b.variance,
                                              static_cast<double>(b.trials - 1))
                                        : 0.0,
                           b.min, b.max};
    wa.merge(wb);
    Estimate out;
    out.mean = wa.mean;
    out.trials = wa.count;
    out.min = wa.min;
    out.max = wa.max;
    if (wa.count > 1) {
      out.variance = std::max(0.0, wa.m2 / static_cast<double>(wa.count - 1));
      out.standard_error =
          std::sqrt(out.variance / static_cast<double>(wa.count));
    }
    return out;
  }
};

/// Runs fn(rng) `trials` times on an explicit ThreadPool, reusing its workers
/// across all batches. Reproducible regardless of thread count.
template <class Engine = DefaultEngine, class Fn>
  requires std::invocable<const Fn &, Rng<Engine> &> &&
           std::convertible_to<std::invoke_result_t<const Fn &, Rng<Engine> &>,
                               double>
[[nodiscard]] Estimate simulate(ThreadPool &pool, std::uint64_t trials,
                                std::uint64_t seed_value, const Fn &fn,
                                std::uint64_t chunk_size =
                                    detail::default_chunk_size) {
  if (chunk_size == 0)
    chunk_size = detail::default_chunk_size;
  constexpr std::uint64_t batch = 4096;
  const std::uint64_t chunks = detail::chunk_count(trials, chunk_size);
  std::vector<detail::WelfordPart> parts(
      static_cast<std::size_t>(std::min(chunks, batch)));
  detail::WelfordPart total;
  for (std::uint64_t first = 0; first < chunks; first += batch) {
    const std::uint64_t count = std::min(batch, chunks - first);
    pool.run_chunks(count, [&](std::uint64_t slot) {
      const std::uint64_t chunk = first + slot;
      Rng<Engine> rng{stream_seed(seed_value, chunk)};
      const std::uint64_t n = std::min(chunk_size, trials - chunk * chunk_size);
      detail::WelfordPart part;
      for (std::uint64_t i = 0; i < n; ++i)
        part.push(static_cast<double>(std::invoke(fn, rng)));
      parts[static_cast<std::size_t>(slot)] = part;
    });
    for (const auto &p :
         std::span{parts}.first(static_cast<std::size_t>(count)))
      total.merge(p);
  }
  Estimate result;
  result.mean = total.mean;
  result.trials = trials;
  if (trials > 0) {
    result.min = total.min;
    result.max = total.max;
  }
  if (trials > 1) {
    const double nd = static_cast<double>(total.count);
    result.variance =
        std::max(0.0, total.m2 / static_cast<double>(total.count - 1));
    result.standard_error = std::sqrt(result.variance / nd);
  }
  return result;
}

/// Runs fn(rng) `trials` times in parallel, creating the worker pool once for
/// all batches (reproducible on any thread count).
template <class Engine = DefaultEngine, class Fn>
  requires std::invocable<const Fn &, Rng<Engine> &> &&
           std::convertible_to<std::invoke_result_t<const Fn &, Rng<Engine> &>,
                               double>
[[nodiscard]] Estimate simulate(std::uint64_t trials, std::uint64_t seed_value,
                                const Fn &fn, unsigned threads = 0,
                                std::uint64_t chunk_size =
                                    detail::default_chunk_size) {
  ThreadPool pool{threads};
  return simulate<Engine>(pool, trials, seed_value, fn, chunk_size);
}

template <class Engine = DefaultEngine, class Fn>
  requires std::invocable<const Fn &, Rng<Engine> &> &&
           std::convertible_to<std::invoke_result_t<const Fn &, Rng<Engine> &>,
                               double>
[[nodiscard]] Estimate simulate(std::uint64_t trials, std::uint64_t seed_value,
                                const Fn &fn, ParallelOptions opts) {
  return simulate<Engine>(trials, seed_value, fn, opts.threads,
                          opts.chunk_size);
}

/// Adaptive Monte Carlo: runs deterministic batches until standard_error <=
/// target_se (after at least `min_trials`) or `max_trials` is reached.
template <class Engine = DefaultEngine, class Fn>
  requires std::invocable<const Fn &, Rng<Engine> &> &&
           std::convertible_to<std::invoke_result_t<const Fn &, Rng<Engine> &>,
                               double>
[[nodiscard]] Estimate
simulate_until(std::uint64_t seed_value, const Fn &fn, double target_se,
               std::uint64_t max_trials,
               std::uint64_t min_trials = 4096,
               ParallelOptions opts = {}) {
  const std::uint64_t chunk_size =
      opts.chunk_size == 0 ? detail::default_chunk_size : opts.chunk_size;
  ThreadPool pool{opts.threads};
  Estimate acc;
  std::uint64_t next_chunk = 0;
  std::uint64_t done = 0;
  std::uint64_t batch_chunks = 8;
  while (done < max_trials) {
    const std::uint64_t rem = max_trials - done;
    const std::uint64_t rem_chunks = detail::chunk_count(rem, chunk_size);
    const std::uint64_t run = std::min(batch_chunks, rem_chunks);
    std::vector<detail::WelfordPart> parts(static_cast<std::size_t>(run));
    pool.run_chunks(run, [&](std::uint64_t slot) {
      const std::uint64_t chunk = next_chunk + slot;
      Rng<Engine> rng{stream_seed(seed_value, chunk)};
      const std::uint64_t n = std::min(chunk_size, rem - slot * chunk_size);
      detail::WelfordPart part;
      for (std::uint64_t i = 0; i < n; ++i)
        part.push(static_cast<double>(std::invoke(fn, rng)));
      parts[static_cast<std::size_t>(slot)] = part;
    });
    detail::WelfordPart batch_total;
    for (const auto &p : parts)
      batch_total.merge(p);
    Estimate batch_est;
    batch_est.mean = batch_total.mean;
    batch_est.trials = batch_total.count;
    batch_est.min = batch_total.min;
    batch_est.max = batch_total.max;
    if (batch_total.count > 1) {
      batch_est.variance = std::max(
          0.0, batch_total.m2 / static_cast<double>(batch_total.count - 1));
      batch_est.standard_error =
          std::sqrt(batch_est.variance / static_cast<double>(batch_total.count));
    }
    acc = Estimate::merge(acc, batch_est);
    done += batch_total.count;
    next_chunk += run;
    if (done >= min_trials && acc.trials > 1 && acc.standard_error <= target_se)
      break;
    batch_chunks = std::min<std::uint64_t>(batch_chunks * 2, 4096);
  }
  return acc;
}

/// Variance-reduced Monte Carlo using antithetic variates: fn(u) and fn(1 - u)
/// averaged per pair for u in (0, 1).
template <class Engine = DefaultEngine, class Fn>
  requires std::invocable<const Fn &, double> &&
           std::convertible_to<std::invoke_result_t<const Fn &, double>, double>
[[nodiscard]] Estimate simulate_antithetic(std::uint64_t pairs,
                                           std::uint64_t seed_value,
                                           const Fn &fn,
                                           ParallelOptions opts = {}) {
  return simulate<Engine>(
      pairs, seed_value,
      [&](Rng<Engine> &rng) {
        const double u = detail::open_unit(rng.next_u64());
        return 0.5 * (static_cast<double>(std::invoke(fn, u)) +
                      static_cast<double>(std::invoke(fn, 1.0 - u)));
      },
      opts);
}

// ---------------------------------------------------------------- noise grids --

/// Fills a row-major 2D grid with noise(x0 + col * step_x, y0 + row * step_y).
template <std::ranges::random_access_range R, class Noise>
  requires std::ranges::sized_range<R> && std::ranges::borrowed_range<R> &&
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
fill_noise_2d(ThreadPool &pool, R &&out, std::size_t width,
              std::ranges::range_value_t<R> x0,
              std::ranges::range_value_t<R> y0,
              std::ranges::range_value_t<R> step_x,
              std::ranges::range_value_t<R> step_y, const Noise &noise,
              std::uint64_t chunk_size = detail::default_chunk_size) {
  using F = std::ranges::range_value_t<R>;
  const auto size = static_cast<std::uint64_t>(std::ranges::size(out));
  if (size == 0)
    return {};
  if (width == 0 || size % width != 0)
    return std::unexpected{Error::size_mismatch};
  const auto first = std::ranges::begin(out);
  pool.run_chunks(
      detail::chunk_count(size, chunk_size), [&](std::uint64_t chunk) {
        const std::uint64_t begin = chunk * chunk_size;
        const std::uint64_t end = std::min(begin + chunk_size, size);
        std::uint64_t col = begin % width;
        std::uint64_t row = begin / width;
        for (std::uint64_t i = begin; i < end; ++i) {
          const F x = x0 + detail::mul(static_cast<F>(col), step_x);
          const F y = y0 + detail::mul(static_cast<F>(row), step_y);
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

template <std::ranges::random_access_range R, class Noise>
  requires std::ranges::sized_range<R> && std::ranges::borrowed_range<R> &&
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
              std::ranges::range_value_t<R> step_x,
              std::ranges::range_value_t<R> step_y, const Noise &noise,
              unsigned threads = 0,
              std::uint64_t chunk_size = detail::default_chunk_size) {
  ThreadPool pool{threads};
  return fill_noise_2d(pool, std::forward<R>(out), width, x0, y0, step_x,
                       step_y, noise, chunk_size);
}

template <std::ranges::random_access_range R, class Noise>
  requires std::ranges::sized_range<R> && std::ranges::borrowed_range<R> &&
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
  return fill_noise_2d(std::forward<R>(out), width, x0, y0, step, step, noise,
                       threads);
}

/// Fills a 3D voxel grid (x fastest, then y, then z) with
/// noise(x0 + x * step_x, y0 + y * step_y, z0 + z * step_z).
template <std::ranges::random_access_range R, class Noise>
  requires std::ranges::sized_range<R> && std::ranges::borrowed_range<R> &&
           std::floating_point<std::ranges::range_value_t<R>> &&
           std::is_lvalue_reference_v<std::ranges::range_reference_t<R>> &&
           std::assignable_from<std::ranges::range_reference_t<R>,
                                std::ranges::range_value_t<R>> &&
           std::invocable<const Noise &, std::ranges::range_value_t<R>,
                          std::ranges::range_value_t<R>,
                          std::ranges::range_value_t<R>> &&
           std::convertible_to<
               std::invoke_result_t<const Noise &, std::ranges::range_value_t<R>,
                                    std::ranges::range_value_t<R>,
                                    std::ranges::range_value_t<R>>,
               std::ranges::range_value_t<R>>
[[nodiscard]] std::expected<void, Error>
fill_noise_3d(ThreadPool &pool, R &&out, std::size_t width, std::size_t height,
              std::ranges::range_value_t<R> x0,
              std::ranges::range_value_t<R> y0,
              std::ranges::range_value_t<R> z0,
              std::ranges::range_value_t<R> step_x,
              std::ranges::range_value_t<R> step_y,
              std::ranges::range_value_t<R> step_z, const Noise &noise,
              std::uint64_t chunk_size = detail::default_chunk_size) {
  using F = std::ranges::range_value_t<R>;
  const auto size = static_cast<std::uint64_t>(std::ranges::size(out));
  if (size == 0)
    return {};
  if (width == 0 || height == 0 ||
      width > std::numeric_limits<std::size_t>::max() / height)
    return std::unexpected{Error::size_mismatch};
  const std::size_t slice = width * height;
  if (size % slice != 0)
    return std::unexpected{Error::size_mismatch};
  const auto first = std::ranges::begin(out);
  pool.run_chunks(
      detail::chunk_count(size, chunk_size), [&](std::uint64_t chunk) {
        const std::uint64_t begin = chunk * chunk_size;
        const std::uint64_t end = std::min(begin + chunk_size, size);
        std::uint64_t rem = begin % slice;
        std::uint64_t z = begin / slice;
        std::uint64_t y = rem / width;
        std::uint64_t x = rem % width;
        for (std::uint64_t i = begin; i < end; ++i) {
          const F px = x0 + detail::mul(static_cast<F>(x), step_x);
          const F py = y0 + detail::mul(static_cast<F>(y), step_y);
          const F pz = z0 + detail::mul(static_cast<F>(z), step_z);
          first[static_cast<std::ranges::range_difference_t<R>>(i)] =
              static_cast<F>(std::invoke(noise, px, py, pz));
          if (++x == width) {
            x = 0;
            if (++y == height) {
              y = 0;
              ++z;
            }
          }
        }
      });
  return {};
}

template <std::ranges::random_access_range R, class Noise>
  requires std::ranges::sized_range<R> && std::ranges::borrowed_range<R> &&
           std::floating_point<std::ranges::range_value_t<R>> &&
           std::is_lvalue_reference_v<std::ranges::range_reference_t<R>> &&
           std::assignable_from<std::ranges::range_reference_t<R>,
                                std::ranges::range_value_t<R>> &&
           std::invocable<const Noise &, std::ranges::range_value_t<R>,
                          std::ranges::range_value_t<R>,
                          std::ranges::range_value_t<R>> &&
           std::convertible_to<
               std::invoke_result_t<const Noise &, std::ranges::range_value_t<R>,
                                    std::ranges::range_value_t<R>,
                                    std::ranges::range_value_t<R>>,
               std::ranges::range_value_t<R>>
[[nodiscard]] std::expected<void, Error>
fill_noise_3d(R &&out, std::size_t width, std::size_t height,
              std::ranges::range_value_t<R> x0,
              std::ranges::range_value_t<R> y0,
              std::ranges::range_value_t<R> z0,
              std::ranges::range_value_t<R> step_x,
              std::ranges::range_value_t<R> step_y,
              std::ranges::range_value_t<R> step_z, const Noise &noise,
              unsigned threads = 0,
              std::uint64_t chunk_size = detail::default_chunk_size) {
  ThreadPool pool{threads};
  return fill_noise_3d(pool, std::forward<R>(out), width, height, x0, y0, z0,
                       step_x, step_y, step_z, noise, chunk_size);
}

#ifdef __cpp_lib_mdspan
template <std::floating_point F, class Extents, class Layout, class Accessor,
          class Noise>
  requires(Extents::rank() == 2) && std::invocable<const Noise &, F, F> &&
          std::convertible_to<std::invoke_result_t<const Noise &, F, F>, F>
void fill_noise_2d(std::mdspan<F, Extents, Layout, Accessor> grid, F x0, F y0,
                   F step_x, F step_y, const Noise &noise,
                   ParallelOptions opts = {}) {
  const auto rows = static_cast<std::uint64_t>(grid.extent(0));
  const auto cols = static_cast<std::uint64_t>(grid.extent(1));
  detail::run_chunks(rows, opts.threads, [&](std::uint64_t r) {
    const F y = y0 + detail::mul(static_cast<F>(r), step_y);
    for (std::uint64_t c = 0; c < cols; ++c) {
      const F x = x0 + detail::mul(static_cast<F>(c), step_x);
      grid[static_cast<typename Extents::index_type>(r),
           static_cast<typename Extents::index_type>(c)] =
          static_cast<F>(std::invoke(noise, x, y));
    }
  });
}

template <std::floating_point F, class Extents, class Layout, class Accessor,
          class Noise>
  requires(Extents::rank() == 3) && std::invocable<const Noise &, F, F, F> &&
          std::convertible_to<std::invoke_result_t<const Noise &, F, F, F>, F>
void fill_noise_3d(std::mdspan<F, Extents, Layout, Accessor> grid, F x0, F y0,
                   F z0, F step_x, F step_y, F step_z, const Noise &noise,
                   ParallelOptions opts = {}) {
  const auto depth = static_cast<std::uint64_t>(grid.extent(0));
  const auto rows = static_cast<std::uint64_t>(grid.extent(1));
  const auto cols = static_cast<std::uint64_t>(grid.extent(2));
  detail::run_chunks(depth, opts.threads, [&](std::uint64_t z) {
    const F pz = z0 + detail::mul(static_cast<F>(z), step_z);
    for (std::uint64_t y = 0; y < rows; ++y) {
      const F py = y0 + detail::mul(static_cast<F>(y), step_y);
      for (std::uint64_t x = 0; x < cols; ++x) {
        const F px = x0 + detail::mul(static_cast<F>(x), step_x);
        grid[static_cast<typename Extents::index_type>(z),
             static_cast<typename Extents::index_type>(y),
             static_cast<typename Extents::index_type>(x)] =
            static_cast<F>(std::invoke(noise, px, py, pz));
      }
    }
  });
}
#endif

} // namespace rnd
