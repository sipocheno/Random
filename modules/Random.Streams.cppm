
export module Random:streams;

import std;
import :core;

#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(_MSC_VER)
#pragma fp_contract(off)
#endif

namespace rnd::detail {

// Open-addressing hash map (linear probing, backward-shift deletion) used by
// DistinctStream. Key 0 marks an empty bucket: a sparse Fisher-Yates shuffle
// only stores slots that lie ahead of the cursor, so slot 0 is never stored.
class SlotMap {
public:
  SlotMap() = default;
  SlotMap(const SlotMap &) = default;
  SlotMap &operator=(const SlotMap &) = default;
  // A moved-from map is empty and usable, not left with a stale size.
  SlotMap(SlotMap &&other) noexcept
      : buckets_{std::move(other.buckets_)},
        size_{std::exchange(other.size_, 0)},
        shift_{std::exchange(other.shift_, 64)} {
    other.buckets_.clear();
  }
  SlotMap &operator=(SlotMap &&other) noexcept {
    if (this != &other) {
      buckets_ = std::move(other.buckets_);
      size_ = std::exchange(other.size_, 0);
      shift_ = std::exchange(other.shift_, 64);
      other.buckets_.clear();
    }
    return *this;
  }

  // Allocates room for `count` entries at a load factor of at most 1/2.
  void reserve(std::size_t count) {
    if (count == 0)
      return;
    if (count > buckets_.max_size() / 4)
      throw std::length_error{"rnd: reserve hint is too large"};
    const std::size_t wanted =
        std::bit_ceil(std::max<std::size_t>(count * 2, 16));
    if (wanted > buckets_.size())
      rehash(wanted);
  }

  // The value stored for `key`, or `key` itself if the slot was never
  // displaced.
  [[nodiscard]] u64 get(u64 key) const noexcept {
    if (key == 0 || buckets_.empty())
      return key;
    const Bucket &bucket = buckets_[probe(key)];
    return bucket.key == key ? bucket.value : key;
  }

  // `key` must not be 0.
  void set(u64 key, u64 value) {
    if (!buckets_.empty()) { // overwriting never grows the table
      if (Bucket &found = buckets_[probe(key)]; found.key == key) {
        found.value = value;
        return;
      }
    }
    reserve(size_ + 1);
    Bucket &bucket = buckets_[probe(key)];
    if (bucket.key == 0)
      ++size_;
    bucket = {key, value};
  }

  void erase(u64 key) noexcept {
    if (key == 0 || buckets_.empty())
      return;
    std::size_t hole = probe(key);
    if (buckets_[hole].key != key)
      return;
    const std::size_t mask = buckets_.size() - 1;
    for (std::size_t i = (hole + 1) & mask; buckets_[i].key != 0;
         i = (i + 1) & mask) {
      // Move the entry back if its probe sequence passes through the hole.
      if (((i - home(buckets_[i].key)) & mask) >= ((i - hole) & mask)) {
        buckets_[hole] = buckets_[i];
        hole = i;
      }
    }
    buckets_[hole] = {};
    --size_;
  }

private:
  struct Bucket {
    u64 key = 0;
    u64 value = 0;
  };

  // Fibonacci hashing: the top bits of the product are well mixed.
  [[nodiscard]] std::size_t home(u64 key) const noexcept {
    return static_cast<std::size_t>((key * 0x9E37'79B9'7F4A'7C15ull) >> shift_);
  }

  // The bucket holding `key`, or the empty bucket where it belongs.
  [[nodiscard]] std::size_t probe(u64 key) const noexcept {
    const std::size_t mask = buckets_.size() - 1;
    std::size_t i = home(key);
    while (buckets_[i].key != 0 && buckets_[i].key != key)
      i = (i + 1) & mask;
    return i;
  }

  void rehash(std::size_t capacity) {
    std::vector<Bucket> old(capacity);
    old.swap(buckets_);
    shift_ = 64 - std::countr_zero(capacity);
    for (const Bucket &bucket : old)
      if (bucket.key != 0)
        buckets_[probe(bucket.key)] = bucket;
  }

  std::vector<Bucket> buckets_;
  std::size_t size_ = 0;
  int shift_ = 64;
};

} // namespace rnd::detail

export namespace rnd {

// ------------------------------------------------------- lazy value streams --

/// A single-pass lazy view over a "state" S that has a `value_type` and
/// `std::optional<value_type> next()` (nullopt means the end).
/// Replaces std::generator (libc++ does not implement it yet) without
/// coroutines. Values are produced on demand, so `stream | std::views::take(n)`
/// draws exactly n.
template <class S>
class GenerateView : public std::ranges::view_interface<GenerateView<S>> {
public:
  using value_type = typename S::value_type;

  class Iterator {
  public:
    using iterator_concept = std::input_iterator_tag;
    using difference_type = std::ptrdiff_t;
    using value_type = typename S::value_type;

    Iterator() = default;
    explicit Iterator(GenerateView *view) noexcept : view_{view} {}

    [[nodiscard]] const value_type &operator*() const {
      view_->fetch();
      return *view_->current_;
    }
    Iterator &operator++() {
      view_->fetch(); // an element that was never read is still consumed
      view_->fetched_ = false;
      return *this;
    }
    void operator++(int) { ++*this; }
    [[nodiscard]] friend bool operator==(const Iterator &it,
                                         std::default_sentinel_t) {
      if (!it.view_)
        return true; // a default-constructed iterator is at the end
      it.view_->fetch();
      return !it.view_->current_.has_value();
    }

  private:
    GenerateView *view_ = nullptr;
  };

  GenerateView() = default;
  explicit GenerateView(S state) : state_{std::move(state)} {}
  // Move-only: a copy would replay values (or copy a whole SlotMap) and break
  // the uniqueness of distinct_indices when the view is piped as an lvalue.
  GenerateView(const GenerateView &) = delete;
  GenerateView &operator=(const GenerateView &) = delete;
  // A moved-from view holds no value that could be read a second time.
  GenerateView(GenerateView &&other) noexcept(
      std::is_nothrow_move_constructible_v<S> &&
      std::is_nothrow_move_constructible_v<value_type>)
      : state_{std::move(other.state_)}, current_{std::move(other.current_)},
        fetched_{std::exchange(other.fetched_, false)} {
    other.current_.reset();
  }
  GenerateView &operator=(GenerateView &&other) noexcept(
      std::is_nothrow_move_assignable_v<S> &&
      std::is_nothrow_move_assignable_v<value_type> &&
      std::is_nothrow_move_constructible_v<value_type>) {
    if (this != &other) {
      state_ = std::move(other.state_);
      current_ = std::move(other.current_);
      fetched_ = std::exchange(other.fetched_, false);
      other.current_.reset();
    }
    return *this;
  }

  [[nodiscard]] Iterator begin() noexcept { return Iterator{this}; }
  [[nodiscard]] std::default_sentinel_t end() const noexcept { return {}; }

private:
  void fetch() {
    if (fetched_)
      return;
    current_ = state_.next();
    fetched_ = true;
  }

  S state_{};
  std::optional<value_type> current_;
  bool fetched_ = false;
};

/// Infinite stream of rng.integer(lo, hi).
template <class G, class T> struct IntegerStream {
  using value_type = T;
  G *rng = nullptr;
  T lo{};
  T hi{};
  IntegerStream() = default;
  IntegerStream(G *r, T l, T h) noexcept : rng{r}, lo{l}, hi{h} {}
  IntegerStream(const IntegerStream &) = default;
  IntegerStream &operator=(const IntegerStream &) = default;
  IntegerStream(IntegerStream &&o) noexcept
      : rng{std::exchange(o.rng, nullptr)}, lo{o.lo}, hi{o.hi} {}
  IntegerStream &operator=(IntegerStream &&o) noexcept {
    if (this != &o) {
      rng = std::exchange(o.rng, nullptr);
      lo = o.lo;
      hi = o.hi;
    }
    return *this;
  }
  std::optional<T> next() {
    if (!rng)
      return std::nullopt;
    return rng->integer(lo, hi);
  }
};

/// Infinite stream of rng.real(lo, hi).
template <class G, class F> struct RealStream {
  using value_type = F;
  G *rng = nullptr;
  F lo{};
  F hi{};
  RealStream() = default;
  RealStream(G *r, F l, F h) noexcept : rng{r}, lo{l}, hi{h} {}
  RealStream(const RealStream &) = default;
  RealStream &operator=(const RealStream &) = default;
  RealStream(RealStream &&o) noexcept
      : rng{std::exchange(o.rng, nullptr)}, lo{o.lo}, hi{o.hi} {}
  RealStream &operator=(RealStream &&o) noexcept {
    if (this != &o) {
      rng = std::exchange(o.rng, nullptr);
      lo = o.lo;
      hi = o.hi;
    }
    return *this;
  }
  std::optional<F> next() {
    if (!rng)
      return std::nullopt;
    return rng->real(lo, hi);
  }
};

/// Infinite stream of rng.normal(mean, stddev); one engine draw per value.
template <class G, class F> struct NormalStream {
  using value_type = F;
  G *rng = nullptr;
  F mean{};
  F stddev{};
  NormalStream() = default;
  NormalStream(G *r, F m, F s) noexcept : rng{r}, mean{m}, stddev{s} {}
  NormalStream(const NormalStream &) = default;
  NormalStream &operator=(const NormalStream &) = default;
  NormalStream(NormalStream &&o) noexcept
      : rng{std::exchange(o.rng, nullptr)}, mean{o.mean}, stddev{o.stddev} {}
  NormalStream &operator=(NormalStream &&o) noexcept {
    if (this != &o) {
      rng = std::exchange(o.rng, nullptr);
      mean = o.mean;
      stddev = o.stddev;
    }
    return *this;
  }
  std::optional<F> next() {
    if (!rng)
      return std::nullopt;
    return rng->template normal<F>(mean, stddev);
  }
};

/// Distinct indices from [0, n) - sparse Fisher-Yates, memory O(values
/// produced).
///
/// The displaced slots live in a flat open-addressing hash map, so each value
/// costs O(1) on average and there are no per-element heap allocations. With a
/// correct reserve hint the table is allocated only once.
template <class G> class DistinctStream {
public:
  using value_type = std::uint64_t;

  DistinctStream() = default;
  DistinctStream(const DistinctStream &) = default;
  DistinctStream &operator=(const DistinctStream &) = default;
  // A moved-from stream is finished: without its table it would repeat values.
  DistinctStream(DistinctStream &&other) noexcept
      : rng_{std::exchange(other.rng_, nullptr)}, last_{other.last_},
        i_{other.i_}, done_{std::exchange(other.done_, true)},
        displaced_{std::move(other.displaced_)} {}
  DistinctStream &operator=(DistinctStream &&other) noexcept {
    if (this != &other) {
      rng_ = std::exchange(other.rng_, nullptr);
      last_ = other.last_;
      i_ = other.i_;
      done_ = std::exchange(other.done_, true);
      displaced_ = std::move(other.displaced_);
    }
    return *this;
  }
  DistinctStream(G *owner, std::uint64_t bound, std::size_t reserve_hint)
      : rng_{owner}, last_{bound == 0 ? 0 : bound - 1},
        done_{owner == nullptr || bound == 0} {
    if (!done_) {
      // Sparse Fisher-Yates holds at most min(i, bound - 1 - i) <= bound / 2
      // displaced slots at any point.
      const std::uint64_t cap = std::max<std::uint64_t>(1, bound / 2);
      displaced_.reserve(static_cast<std::size_t>(
          std::min<std::uint64_t>(reserve_hint, cap)));
    }
  }

  /// Distinct values from [0, last]; unlike a size, `last` can describe all
  /// 2^64 values.
  [[nodiscard]] static DistinctStream inclusive(G *owner, std::uint64_t last,
                                                std::size_t reserve_hint) {
    if (owner == nullptr)
      return {};
    DistinctStream stream;
    stream.rng_ = owner;
    stream.last_ = last;
    stream.done_ = false;
    const std::uint64_t cap = std::max<std::uint64_t>(
        1, last == std::numeric_limits<std::uint64_t>::max()
               ? (std::uint64_t{1} << 63)
               : (last + 1) / 2);
    stream.displaced_.reserve(
        static_cast<std::size_t>(std::min<std::uint64_t>(reserve_hint, cap)));
    return stream;
  }

  std::optional<std::uint64_t> next() {
    if (done_)
      return std::nullopt;
    const std::uint64_t span = last_ - i_;
    const std::uint64_t j =
        i_ + (span == std::numeric_limits<std::uint64_t>::max()
                  ? detail::draw_u64(*rng_) // any URBG, Rng included
                  : detail::bounded(*rng_, span + 1));
    const std::uint64_t picked = displaced_.get(j);
    if (j != i_)
      displaced_.set(j, displaced_.get(i_));
    displaced_.erase(i_); // slot i_ is never read again
    if (i_ == last_)
      done_ = true;
    else
      ++i_;
    return picked;
  }

private:
  G *rng_ = nullptr;
  std::uint64_t last_ = 0;
  std::uint64_t i_ = 0;
  bool done_ = true;
  detail::SlotMap displaced_{};
};

} // namespace rnd


