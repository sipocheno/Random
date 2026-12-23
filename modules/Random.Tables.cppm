
export module Random:tables;

import std;
import :core;

#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(_MSC_VER)
#pragma fp_contract(off)
#endif

namespace rnd::detail {

struct AliasColumn {
  double probability;
  std::size_t alias;
};

// Vose's method. `scaled` holds weights with mean 1; `work` is scratch of the
// same size: [small_head, small_tail) is a FIFO queue of small columns, and
// [large, n) is the stack of large columns. Because small_tail starts equal to
// large and both advance together when a column moves from large to small,
// small_tail == large <= n always holds with zero collision.
constexpr void build_alias(std::span<double> scaled,
                           std::span<std::size_t> work,
                           std::span<AliasColumn> columns,
                           std::size_t heaviest) noexcept {
  const std::size_t n = scaled.size();
  std::size_t small_head = 0, small_tail = 0, large = n;
  for (std::size_t i = 0; i < n; ++i) {
    columns[i] = {1.0, i};
    if (scaled[i] < 1.0)
      work[small_tail++] = i;
    else
      work[--large] = i;
  }
  while (small_head < small_tail && large < n) {
    const std::size_t less = work[small_head++];
    const std::size_t more = work[large];
    columns[less] = {scaled[less], more};
    scaled[more] -= 1.0 - scaled[less];
    if (scaled[more] < 1.0) {
      ++large;
      work[small_tail++] = more;
    }
  }
  // If rounding leaves small columns without a large partner, preserve their
  // clamped weight instead of leaving the initial probability 1.0.
  for (std::size_t k = small_head; k < small_tail; ++k)
    columns[work[k]] = {std::clamp(scaled[work[k]], 0.0, 1.0), heaviest};
}

template <std::uniform_random_bit_generator G>
constexpr std::size_t draw_alias(G &g, std::span<const AliasColumn> columns) {
  // One draw: the high half of x * n is the column, the low half is the
  // fraction. The column is biased by at most n / 2^64, and the fraction has 64
  // - log2(n) useful bits: 44 for a million columns, still far finer than any
  // weight ratio you can observe (a second draw would cost every selection).
  const auto product = mul128(draw_u64(g), columns.size());
  const auto i = static_cast<std::size_t>(product.hi);
  return to_unit<double>(product.lo) < columns[i].probability
             ? i
             : columns[i].alias;
}

} // namespace rnd::detail

export namespace rnd {

/// Vose's alias method: O(n) construction, O(1) selection.
/// Prefer it to WeightedIndex when one table serves a very large number of
/// draws.
class AliasTable {
public:
  [[nodiscard]] static std::expected<AliasTable, Error>
  make(std::initializer_list<double> weights) {
    return make(std::span{weights.begin(), weights.size()});
  }

  template <std::ranges::input_range W>
    requires std::convertible_to<std::ranges::range_reference_t<W>, double>
  [[nodiscard]] static std::expected<AliasTable, Error> make(W &&weights) {
    std::vector<double> scaled;
    if constexpr (std::ranges::sized_range<W>)
      scaled.reserve(static_cast<std::size_t>(std::ranges::size(weights)));
    double total = 0.0;
    double comp = 0.0; // Neumaier compensation
    double max_w = 0.0;
    std::size_t heaviest = 0;
    for (auto &&w : weights) {
      const auto x = static_cast<double>(w);
      if (!detail::valid_weight(x))
        return std::unexpected{Error::invalid_weight};
      if (scaled.empty() || x > max_w) {
        max_w = x;
        heaviest = scaled.size();
      }
      const double t = total + x;
      comp += std::fabs(total) >= std::fabs(x) ? (total - t) + x
                                               : (x - t) + total;
      total = t;
      scaled.push_back(x);
    }
    total += comp;
    if (scaled.empty())
      return std::unexpected{Error::empty_range};
    if (max_w == 0.0)
      return std::unexpected{Error::zero_total_weight};
    if (!detail::is_finite(total)) {
      total = 0.0;
      comp = 0.0;
      for (double &x : scaled) {
        x /= max_w;
        const double t = total + x;
        comp += std::fabs(total) >= std::fabs(x) ? (total - t) + x
                                                 : (x - t) + total;
        total = t;
      }
      total += comp;
    }

    const std::size_t n = scaled.size();
    for (double &x : scaled)
      x = detail::mul(x / total, static_cast<double>(n));
    std::vector<std::size_t> work(n);
    std::vector<detail::AliasColumn> columns(n);
    detail::build_alias(scaled, work, columns, heaviest);
    return AliasTable{std::move(columns)};
  }

  [[nodiscard]] std::size_t size() const noexcept { return columns_.size(); }
  [[nodiscard]] bool empty() const noexcept { return columns_.empty(); }

  friend bool operator==(const AliasTable &a, const AliasTable &b) noexcept {
    if (a.columns_.size() != b.columns_.size())
      return false;
    for (std::size_t i = 0; i < a.columns_.size(); ++i)
      if (a.columns_[i].probability != b.columns_[i].probability ||
          a.columns_[i].alias != b.columns_[i].alias)
        return false;
    return true;
  }

  template <std::uniform_random_bit_generator G>
  [[nodiscard]] std::size_t operator()(G &g) const {
    if (columns_.empty())
      throw std::logic_error{"rnd: AliasTable is empty (moved-from)"};
    return detail::draw_alias(g, columns_);
  }

private:
  explicit AliasTable(std::vector<detail::AliasColumn> columns) noexcept
      : columns_{std::move(columns)} {}
  std::vector<detail::AliasColumn> columns_;
};

/// AliasTable of a fixed size: no heap, usable at compile time.
///     constexpr auto loot = rnd::StaticAliasTable<3>::make({70, 25,
///     5}).value();
template <std::size_t N>
  requires(N > 0)
class StaticAliasTable {
public:
  [[nodiscard]] static constexpr std::expected<StaticAliasTable, Error>
  make(const std::array<double, N> &weights) {
    double total = 0.0;
    double max_w = 0.0;
    std::size_t heaviest = 0;
    bool overflow = false;
    for (std::size_t i = 0; i < N; ++i) {
      // Written without std::isfinite, which is not constexpr everywhere yet.
      if (!(weights[i] >= 0.0 &&
            weights[i] <= std::numeric_limits<double>::max()))
        return std::unexpected{Error::invalid_weight};
      if (weights[i] > std::numeric_limits<double>::max() - total)
        overflow = true;
      else
        total += weights[i];
      if (weights[i] > max_w) {
        max_w = weights[i];
        heaviest = i;
      }
    }
    if (max_w == 0.0)
      return std::unexpected{Error::zero_total_weight};
    std::array<double, N> scaled{};
    if (overflow) {
      total = 0.0;
      for (std::size_t i = 0; i < N; ++i) {
        scaled[i] = weights[i] / max_w;
        total += scaled[i];
      }
      for (std::size_t i = 0; i < N; ++i)
        scaled[i] = detail::mul(scaled[i] / total, static_cast<double>(N));
    } else {
      for (std::size_t i = 0; i < N; ++i)
        scaled[i] = detail::mul(weights[i] / total, static_cast<double>(N));
    }
    std::array<std::size_t, N> work{};
    StaticAliasTable table;
    detail::build_alias(scaled, work, table.columns_, heaviest);
    return table;
  }

  [[nodiscard]] static constexpr std::size_t size() noexcept { return N; }

  friend constexpr bool operator==(const StaticAliasTable &a,
                                   const StaticAliasTable &b) noexcept {
    for (std::size_t i = 0; i < N; ++i)
      if (a.columns_[i].probability != b.columns_[i].probability ||
          a.columns_[i].alias != b.columns_[i].alias)
        return false;
    return true;
  }

  template <std::uniform_random_bit_generator G>
  [[nodiscard]] constexpr std::size_t operator()(G &g) const {
    return detail::draw_alias(g, columns_);
  }

#if defined(_MSC_VER)
  // Work around MSVC C2248 on private defaulted ctor inside imported constexpr
  // StaticAliasTable::make().
  constexpr StaticAliasTable() = default;
private:
#else
private:
  constexpr StaticAliasTable() = default;
#endif
  std::array<detail::AliasColumn, N> columns_{};
};

/// Weighted selection; weights may change. set() and a draw are O(log n).
/// A sum tree, so repeated updates accumulate no rounding drift.
class WeightedIndex {
public:
  [[nodiscard]] static std::expected<WeightedIndex, Error>
  make(std::initializer_list<double> weights) {
    return make(std::span{weights.begin(), weights.size()});
  }

  template <std::ranges::input_range W>
    requires std::convertible_to<std::ranges::range_reference_t<W>, double>
  [[nodiscard]] static std::expected<WeightedIndex, Error> make(W &&weights) {
    std::vector<double> values;
    if constexpr (std::ranges::sized_range<W>)
      values.reserve(static_cast<std::size_t>(std::ranges::size(weights)));
    for (auto &&w : weights) {
      values.push_back(static_cast<double>(w));
      if (!detail::valid_weight(values.back()))
        return std::unexpected{Error::invalid_weight}; // before the tree exists
    }
    if (values.empty())
      return std::unexpected{Error::empty_range};
    if (values.size() > std::numeric_limits<std::size_t>::max() / 4)
      return std::unexpected{Error::out_of_range};
    const std::size_t leaves = std::bit_ceil(values.size());
    WeightedIndex out{std::vector<double>(2 * leaves, 0.0), values.size(),
                      leaves};
    for (std::size_t i = 0; i < values.size(); ++i)
      out.tree_[out.leaves_ + i] = values[i];
    out.rebuild();
    while (!detail::is_finite(out.tree_[1])) {
      // Valid finite weights whose raw sum overflows double: scale down by a
      // power of two so every ratio stays exact.
      out.scale_ = detail::mul(out.scale_, 0x1p64);
      const double inv = 1.0 / out.scale_;
      for (std::size_t i = 0; i < values.size(); ++i)
        out.tree_[out.leaves_ + i] = detail::mul(values[i], inv);
      out.rebuild();
    }
    return out; // an all-zero table is allowed: weights may be set later
  }

  // Defined outside the class on purpose: GCC 15 otherwise leaves parts of
  // std::vector<double> undefined in programs that import this module (link
  // error). Out-of-line definitions make the module's object file provide them.
  WeightedIndex(const WeightedIndex &);
  WeightedIndex(WeightedIndex &&) noexcept;
  WeightedIndex &operator=(const WeightedIndex &);
  WeightedIndex &operator=(WeightedIndex &&) noexcept;
  ~WeightedIndex();

  [[nodiscard]] std::size_t size() const noexcept { return size_; }
  [[nodiscard]] bool empty() const noexcept { return size_ == 0; }
  [[nodiscard]] double total() const noexcept {
    return tree_.empty() ? 0.0 : detail::mul(tree_[1], scale_);
  } // empty: moved from
  [[nodiscard]] double weight(std::size_t i) const noexcept {
    return i < size_ ? detail::mul(tree_[leaves_ + i], scale_) : 0.0;
  }

  [[nodiscard]] std::expected<void, Error> set(std::size_t i,
                                               double w) noexcept {
    if (i >= size_)
      return std::unexpected{Error::out_of_range};
    if (!detail::valid_weight(w))
      return std::unexpected{Error::invalid_weight};
    // First zero slot i so any shrink in the rest of the tree triggers
    // downscaling BEFORE we divide the new weight `w` by `scale_`.
    if (scale_ > 1.0) {
      update(i, 0.0);
      if (tree_[1] == 0.0) {
        scale_ = 1.0;
      } else {
        while (scale_ > 1.0 && tree_[1] > 0.0 && tree_[1] < 0x1p-64) {
          scale_ = detail::mul(scale_, 0x1p-64);
          for (std::size_t k = 0; k < size_; ++k)
            tree_[leaves_ + k] = detail::mul(tree_[leaves_ + k], 0x1p64);
          rebuild();
        }
      }
    }
    const double scaled_w = detail::mul(w, 1.0 / scale_);
    update(i, scaled_w);
    if (tree_[1] == 0.0 && w == 0.0) {
      scale_ = 1.0;
    } else if (tree_[1] == 0.0 && w > 0.0 && scale_ > 1.0) {
      scale_ = 1.0;
      update(i, w);
    } else {
      while (!detail::is_finite(tree_[1])) {
        // Rescale the whole tree down by 2^64 (exact for normal numbers).
        scale_ = detail::mul(scale_, 0x1p64);
        for (std::size_t k = 0; k < size_; ++k)
          tree_[leaves_ + k] = detail::mul(tree_[leaves_ + k], 0x1p-64);
        tree_[leaves_ + i] = detail::mul(w, 1.0 / scale_);
        rebuild();
      }
    }
    return {};
  }

  /// Incrementally adds `delta` to weight `i` (the resulting weight must remain
  /// valid: non-negative and finite).
  [[nodiscard]] std::expected<void, Error> add(std::size_t i,
                                               double delta) noexcept {
    if (i >= size_)
      return std::unexpected{Error::out_of_range};
    if (!detail::is_finite(delta))
      return std::unexpected{Error::invalid_weight};
    const double cur = weight(i);
    const double next = cur + delta;
    if (!detail::valid_weight(next))
      return std::unexpected{Error::invalid_weight};
    return set(i, next);
  }

  friend bool operator==(const WeightedIndex &a,
                         const WeightedIndex &b) noexcept {
    return a.size_ == b.size_ && a.leaves_ == b.leaves_ &&
           a.scale_ == b.scale_ && a.tree_ == b.tree_;
  }

  /// Error::zero_total_weight when nothing can be drawn.
  template <std::uniform_random_bit_generator G>
  [[nodiscard]] std::expected<std::size_t, Error> operator()(G &g) const {
    if (tree_.empty() || !(tree_[1] > 0.0))
      return std::unexpected{Error::zero_total_weight};
    // Subnormal targets are too coarse; scaling by a power of two is exact.
    const double norm = tree_[1] < 0x1p-900 ? 0x1p900 : 1.0;
    double target = detail::mul(detail::to_unit<double>(detail::draw_u64(g)),
                                detail::mul(tree_[1], norm));
    std::size_t node = 1;
    while (node < leaves_) {
      node *= 2;
      // Never descend into an empty subtree, whatever rounding does to
      // `target`.
      const double left = detail::mul(tree_[node], norm);
      if (target >= left && tree_[node + 1] > 0.0) {
        target -= left;
        ++node;
      }
    }
    return node - leaves_;
  }

private:
  WeightedIndex(std::vector<double> tree, std::size_t size,
                std::size_t leaves) noexcept
      : tree_{std::move(tree)}, size_{size}, leaves_{leaves} {}
  void rebuild() noexcept {
    for (std::size_t node = leaves_ - 1; node > 0; --node)
      tree_[node] = tree_[2 * node] + tree_[2 * node + 1];
  }
  void update(std::size_t i, double w) noexcept {
    std::size_t node = leaves_ + i;
    tree_[node] = w;
    for (node /= 2; node > 0; node /= 2)
      tree_[node] = tree_[2 * node] + tree_[2 * node + 1];
  }
  std::vector<double> tree_;
  std::size_t size_;
  std::size_t leaves_;
  double scale_ = 1.0;
};

// Explicit out-of-line bodies (not `= default`): GCC 15 needs out-of-line
// definitions for std::vector<double>, and MSVC 19.44 emits duplicate LNK2005
// symbols for out-of-line `= default` in a module interface unit.
WeightedIndex::WeightedIndex(const WeightedIndex &other)
    : tree_{other.tree_}, size_{other.size_}, leaves_{other.leaves_},
      scale_{other.scale_} {}
// A moved-from index is empty (size 0, total 0), not left with a stale size.
WeightedIndex::WeightedIndex(WeightedIndex &&other) noexcept
    : tree_{std::move(other.tree_)}, size_{std::exchange(other.size_, 0)},
      leaves_{std::exchange(other.leaves_, 0)},
      scale_{std::exchange(other.scale_, 1.0)} {
  other.tree_.clear();
}
WeightedIndex &WeightedIndex::operator=(const WeightedIndex &other) {
  if (this != &other) {
    tree_ = other.tree_;
    size_ = other.size_;
    leaves_ = other.leaves_;
    scale_ = other.scale_;
  }
  return *this;
}
WeightedIndex &WeightedIndex::operator=(WeightedIndex &&other) noexcept {
  if (this != &other) {
    tree_ = std::move(other.tree_);
    size_ = std::exchange(other.size_, 0);
    leaves_ = std::exchange(other.leaves_, 0);
    scale_ = std::exchange(other.scale_, 1.0);
    other.tree_.clear();
  }
  return *this;
}
WeightedIndex::~WeightedIndex() {}


} // namespace rnd
