
export module Random:tools;

import std;
import :core;
import :engines;
import :noise;
import :tables;
import :dice;
import :rng;
import :global;

#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(_MSC_VER)
#pragma fp_contract(off)
#endif

export namespace rnd {
// ------------------------------------------------------------------ stream set
// --

/// All the random streams of a game or simulation under one master seed. Each
/// name gets its own independent stream, so drawing loot never changes what the
/// AI does. save() / load() store every stream with a CRC-32 checksum for save
/// games and replays.
///     rnd::StreamSet random{world_seed};
///     random["loot"].chance(0.1);
///     random["ai"].integer(0, 3);
/// Not thread-safe.
template <std::uniform_random_bit_generator Engine = DefaultEngine>
  requires std::constructible_from<Engine, std::uint64_t>
class BasicStreamSet {
public:
  using rng_type = Rng<Engine>;
  using engine_type = Engine;

  explicit BasicStreamSet(std::uint64_t master) noexcept : master_{master} {}

  /// The stream of that name, created on first use. The reference stays valid.
  [[nodiscard]] rng_type &operator[](std::string_view name) {
    if (const auto found = streams_.find(name); found != streams_.end())
      return found->second;
    return streams_
        .emplace(std::string{name},
                 rng_type{stream_seed(master_, seed_from(name))})
        .first->second;
  }

  /// Pointer to an existing stream, or nullptr if not yet created.
  [[nodiscard]] rng_type *find(std::string_view name) noexcept {
    const auto found = streams_.find(name);
    return found == streams_.end() ? nullptr : &found->second;
  }
  [[nodiscard]] const rng_type *find(std::string_view name) const noexcept {
    const auto found = streams_.find(name);
    return found == streams_.end() ? nullptr : &found->second;
  }

  /// Reference to an existing stream, or std::out_of_range if absent.
  [[nodiscard]] rng_type &at(std::string_view name) {
    if (auto *p = find(name))
      return *p;
    throw std::out_of_range{"rnd::BasicStreamSet::at: unknown stream"};
  }
  [[nodiscard]] const rng_type &at(std::string_view name) const {
    if (const auto *p = find(name))
      return *p;
    throw std::out_of_range{"rnd::BasicStreamSet::at: unknown stream"};
  }

  [[nodiscard]] bool contains(std::string_view name) const noexcept {
    return streams_.contains(name);
  }
  bool erase(std::string_view name) noexcept {
    const auto found = streams_.find(name);
    if (found == streams_.end())
      return false;
    streams_.erase(found);
    return true;
  }

  [[nodiscard]] std::uint64_t master() const noexcept { return master_; }
  [[nodiscard]] std::size_t size() const noexcept { return streams_.size(); }
  [[nodiscard]] bool empty() const noexcept { return streams_.empty(); }
  [[nodiscard]] std::vector<std::string> names() const {
    std::vector<std::string> out;
    out.reserve(streams_.size());
    for (const auto &[name, _] : streams_)
      out.push_back(name);
    return out;
  }
  void clear() noexcept { streams_.clear(); }

  [[nodiscard]] auto begin() noexcept { return streams_.begin(); }
  [[nodiscard]] auto end() noexcept { return streams_.end(); }
  [[nodiscard]] auto begin() const noexcept { return streams_.begin(); }
  [[nodiscard]] auto end() const noexcept { return streams_.end(); }
  [[nodiscard]] auto cbegin() const noexcept { return streams_.cbegin(); }
  [[nodiscard]] auto cend() const noexcept { return streams_.cend(); }

  friend bool operator==(const BasicStreamSet &a, const BasicStreamSet &b)
    requires std::equality_comparable<Engine>
  {
    return a.master_ == b.master_ && a.streams_ == b.streams_;
  }

  /// Compact binary serialization: "RNS2" + master(8) + count(4) +
  /// [name_len(4) + name + rng.save_bytes()]... + crc32(4).
  [[nodiscard]] std::vector<std::byte> save_bytes() const
    requires(detail::word_serializable<Engine> && !rng_type::is_secure)
  {
    std::vector<std::byte> out;
    const auto push_u32 = [&](std::uint32_t v) {
      for (int i = 0; i < 4; ++i)
        out.push_back(static_cast<std::byte>((v >> (8 * i)) & 0xFFu));
    };
    const auto push_u64 = [&](std::uint64_t v) {
      for (int i = 0; i < 8; ++i)
        out.push_back(static_cast<std::byte>((v >> (8 * i)) & 0xFFu));
    };
    out.push_back(std::byte{'R'});
    out.push_back(std::byte{'N'});
    out.push_back(std::byte{'S'});
    out.push_back(std::byte{'2'});
    push_u64(master_);
    push_u32(static_cast<std::uint32_t>(streams_.size()));
    for (const auto &[name, rng] : streams_) {
      push_u32(static_cast<std::uint32_t>(name.size()));
      for (const char ch : name)
        out.push_back(static_cast<std::byte>(ch));
      const auto state = rng.save_bytes();
      out.insert(out.end(), state.begin(), state.end());
    }
    const std::string_view view{reinterpret_cast<const char *>(out.data()),
                                out.size()};
    push_u32(detail::crc32(view));
    return out;
  }

  /// Restores save_bytes(). Verifies magic, CRC-32, bounds, and engine tag.
  [[nodiscard]] static std::expected<BasicStreamSet, Error>
  load_bytes(std::span<const std::byte> data,
             std::size_t max_streams = 1'000'000)
    requires(detail::word_serializable<Engine> && !rng_type::is_secure)
  {
    const auto fail = [] { return std::unexpected{Error::parse_error}; };
    if (data.size() < 20)
      return fail();
    if (data[0] != std::byte{'R'} || data[1] != std::byte{'N'} ||
        data[2] != std::byte{'S'} || data[3] != std::byte{'2'})
      return fail();
    const auto read_u32 = [&](std::size_t off) noexcept -> std::uint32_t {
      std::uint32_t v = 0;
      for (int i = 0; i < 4; ++i)
        v |= static_cast<std::uint32_t>(data[off + static_cast<std::size_t>(i)])
             << (8 * i);
      return v;
    };
    const auto read_u64 = [&](std::size_t off) noexcept -> std::uint64_t {
      std::uint64_t v = 0;
      for (int i = 0; i < 8; ++i)
        v |= static_cast<std::uint64_t>(data[off + static_cast<std::size_t>(i)])
             << (8 * i);
      return v;
    };
    const std::string_view payload{reinterpret_cast<const char *>(data.data()),
                                   data.size() - 4};
    if (read_u32(data.size() - 4) != detail::crc32(payload))
      return std::unexpected{Error::invalid_state};
    const std::uint64_t master = read_u64(4);
    const std::uint32_t count = read_u32(12);
    if (count > max_streams)
      return std::unexpected{Error::out_of_range};
    const std::size_t state_size = rng_type{std::uint64_t{0}}.save_bytes().size();
    BasicStreamSet set{master};
    std::size_t off = 16;
    const std::size_t end = data.size() - 4;
    for (std::uint32_t i = 0; i < count; ++i) {
      if (end - off < 4)
        return fail();
      const std::uint32_t name_len = read_u32(off);
      off += 4;
      if (end - off < state_size || name_len > end - off - state_size)
        return fail();
      std::string name(reinterpret_cast<const char *>(data.data() + off),
                       name_len);
      off += name_len;
      rng_type rng{std::uint64_t{0}};
      if (const auto loaded = rng.load_bytes(data.subspan(off, state_size));
          !loaded)
        return std::unexpected{loaded.error()};
      off += state_size;
      if (!set.streams_.emplace(std::move(name), std::move(rng)).second)
        return fail();
    }
    if (off != end)
      return fail();
    return set;
  }

  /// Text form: "rnd2:<master>", then ";<name length>:<name><state>" per
  /// stream, then ":<crc32>".
  [[nodiscard]] std::string save() const
    requires(detail::word_serializable<Engine> && !rng_type::is_secure)
  {
    std::string out = std::format("rnd2:{:016x}", master_);
    for (const auto &[name, rng] : streams_)
      out += std::format(";{}:{}{}", name.size(), name, rng.save());
    const std::uint32_t sum = detail::crc32(out);
    out += std::format(":{:08x}", sum);
    return out;
  }

  [[nodiscard]] static std::expected<BasicStreamSet, Error>
  load(std::string_view text, std::size_t max_streams = 1'000'000)
    requires(detail::word_serializable<Engine> && !rng_type::is_secure)
  {
    const auto fail = [] { return std::unexpected{Error::parse_error}; };
    if (!text.starts_with("rnd2:") || text.size() < 30)
      return fail();
    // Trailing ":<8 hex crc32>".
    if (text[text.size() - 9] != ':')
      return fail();
    std::uint32_t stored_crc = 0;
    for (const char c : text.substr(text.size() - 8)) {
      const int digit = detail::hex_value(c);
      if (digit < 0)
        return fail();
      stored_crc = (stored_crc << 4) | static_cast<std::uint32_t>(digit);
    }
    const std::string_view payload = text.substr(0, text.size() - 9);
    if (stored_crc != detail::crc32(payload))
      return std::unexpected{Error::invalid_state};
    text = payload;

    const std::size_t state_length =
        rng_type{std::uint64_t{0}}.save().size(); // fixed per engine
    if (text.size() < 21)
      return fail();
    std::uint64_t master = 0;
    for (const char c : text.substr(5, 16)) {
      const int digit = detail::hex_value(c);
      if (digit < 0)
        return fail();
      master = (master << 4) | static_cast<std::uint64_t>(digit);
    }
    BasicStreamSet set{master};
    text.remove_prefix(21);
    while (!text.empty()) {
      if (text.front() != ';')
        return fail();
      text.remove_prefix(1);
      std::size_t length = 0, digits = 0;
      while (digits < text.size() && text[digits] >= '0' &&
             text[digits] <= '9') {
        if (digits == 1 && length == 0)
          return fail(); // save() writes no leading zeros
        const auto digit = static_cast<std::size_t>(text[digits++] - '0');
        if (digit > text.size() || length > (text.size() - digit) / 10)
          return fail(); // before the multiplication can wrap
        length = length * 10 + digit;
      }
      if (digits == 0 || digits == text.size() || text[digits] != ':')
        return fail();
      text.remove_prefix(digits + 1);
      if (text.size() < state_length || length > text.size() - state_length)
        return fail();
      rng_type rng{std::uint64_t{0}};
      if (const auto loaded = rng.load(text.substr(length, state_length));
          !loaded)
        return std::unexpected{loaded.error()};
      if (set.streams_.size() >= max_streams)
        return std::unexpected{Error::out_of_range};
      if (!set.streams_.emplace(std::string{text.substr(0, length)}, rng)
               .second)
        return fail();
      text.remove_prefix(length + state_length);
    }
    return set;
  }

private:
  std::uint64_t master_;
  std::map<std::string, rng_type, std::less<>> streams_;
};

using StreamSet = BasicStreamSet<DefaultEngine>;

// ------------------------------------------------------------- dice
// expressions --

/// Exact probabilities of every total of a dice expression.
struct DiceOdds {
  std::int64_t lowest = 0;
  std::vector<double>
      probability; ///< probability[i] belongs to the total lowest + i

  // Moves are spelled with swap: GCC 15 fails to emit the vector's move
  // constructor for an implicit one imported from a module (link error).
  DiceOdds() = default;
  DiceOdds(std::int64_t low, std::vector<double> &&table) noexcept
      : lowest{low} {
    probability.swap(table);
  }
  DiceOdds(const DiceOdds &) = default;
  DiceOdds(DiceOdds &&other) noexcept : lowest{other.lowest} {
    probability.swap(other.probability);
  }
  DiceOdds &operator=(DiceOdds other) noexcept {
    lowest = other.lowest;
    probability.swap(other.probability);
    return *this;
  }

  /// The largest total (saturates at INT64_MAX); `lowest` for an empty table.
  [[nodiscard]] std::int64_t highest() const noexcept {
    if (probability.empty())
      return lowest;
    const auto span = static_cast<std::uint64_t>(probability.size() - 1);
    constexpr auto top = std::numeric_limits<std::int64_t>::max();
    if (span >
        static_cast<std::uint64_t>(top) - static_cast<std::uint64_t>(lowest))
      return top;
    return lowest + static_cast<std::int64_t>(span);
  }
  [[nodiscard]] double exactly(std::int64_t total) const noexcept {
    if (total < lowest)
      return 0.0;
    const auto index =
        static_cast<std::uint64_t>(total) - static_cast<std::uint64_t>(lowest);
    return index < probability.size()
               ? probability[static_cast<std::size_t>(index)]
               : 0.0;
  }
  [[nodiscard]] double at_least(std::int64_t total) const noexcept {
    std::size_t first = 0;
    if (total > lowest) {
      const auto index = static_cast<std::uint64_t>(total) -
                         static_cast<std::uint64_t>(lowest);
      if (index >= probability.size())
        return 0.0;
      first = static_cast<std::size_t>(index);
    }
    double sum = 0.0; // added from the far end: small terms first
    for (std::size_t i = probability.size(); i-- > first;)
      sum += probability[i];
    return std::min(sum, 1.0);
  }
  [[nodiscard]] double mean() const noexcept {
    double sum = 0.0;
    for (std::size_t i = 0; i < probability.size(); ++i)
      sum += detail::mul(probability[i],
                         static_cast<double>(lowest) + static_cast<double>(i));
    return sum;
  }
};

/// A sum of dice terms and constants: "2d6+1d8-1d4+3", "4d6kh3+2". Up to 32
/// terms.
class DiceExpression {
public:
  [[nodiscard]] static std::expected<DiceExpression, Error>
  parse(std::string_view text) {
    const auto trim = [](std::string_view &s) noexcept {
      while (!s.empty() && (s.front() == ' ' || s.front() == '\t'))
        s.remove_prefix(1);
      while (!s.empty() && (s.back() == ' ' || s.back() == '\t'))
        s.remove_suffix(1);
    };
    DiceExpression out;
    int sign = 1;
    trim(text);
    if (!text.empty() && (text.front() == '+' || text.front() == '-')) {
      sign = text.front() == '-' ? -1 : 1;
      text.remove_prefix(1);
      trim(text);
      if (text.empty())
        return std::unexpected{Error::parse_error};
    }
    for (std::size_t terms = 1;; ++terms) {
      if (terms > 32)
        return std::unexpected{Error::out_of_range};
      const std::size_t end = text.find_first_of("+-");
      std::string_view term = text.substr(0, end);
      trim(term);
      if (term.empty())
        return std::unexpected{Error::parse_error};
      if (term.find_first_of("dD") != std::string_view::npos) {
        const auto spec = DiceSpec::parse(term);
        if (!spec)
          return std::unexpected{spec.error()};
        out.dice_.push_back({*spec, sign});
      } else {
        std::int64_t value = 0;
        for (const char c : term) {
          if (c < '0' || c > '9')
            return std::unexpected{Error::parse_error};
          value = value * 10 + (c - '0');
          if (value > DiceSpec::max_modifier)
            return std::unexpected{Error::out_of_range};
        }
        out.constant_ += sign * value;
      }
      if (end == std::string_view::npos)
        return out;
      sign = text[end] == '-' ? -1 : 1;
      text.remove_prefix(end + 1);
    }
  }

  /// Canonical string form (round-trips through DiceExpression::parse()).
  [[nodiscard]] std::string to_string() const {
    std::string out;
    for (const auto &[spec, sign] : dice_) {
      if (out.empty()) {
        if (sign < 0)
          out += '-';
      } else {
        out += sign < 0 ? '-' : '+';
      }
      out += spec.to_string();
    }
    std::int64_t rem = constant_;
    if (out.empty() && rem == 0) {
      out += '0';
    } else {
      constexpr std::int64_t chunk_max = DiceSpec::max_modifier;
      while (rem != 0) {
        const std::int64_t part =
            rem > chunk_max ? chunk_max : (rem < -chunk_max ? -chunk_max : rem);
        if (out.empty())
          out += std::format("{}", part);
        else
          out += std::format("{:+}", part);
        rem -= part;
      }
    }
    return out;
  }

  template <std::uniform_random_bit_generator Engine>
  [[nodiscard]] std::int64_t roll(Rng<Engine> &rng) const {
    std::int64_t total = constant_;
    for (const auto &[spec, sign] : dice_) {
      const std::int64_t raw = rng.roll(spec);
      const std::int64_t delta =
          sign < 0 ? (raw == std::numeric_limits<std::int64_t>::min()
                          ? std::numeric_limits<std::int64_t>::max()
                          : -raw)
                   : raw;
      total = detail::saturating_add(total, delta);
    }
    return total;
  }
  [[nodiscard]] std::int64_t roll() const { return roll(global()); }

  /// Exact odds (keep-highest/lowest too). Error::out_of_range for exploding
  /// dice (use simulate()) and for expressions too large to tabulate.
  [[nodiscard]] std::expected<DiceOdds, Error> odds() const {
    constexpr std::uint64_t work_limit = 100'000'000;
    std::uint64_t width = 1, work = 0;
    std::int64_t lowest = constant_;
    for (const auto &[spec, sign] : dice_) {
      if (spec.exploding() || spec.sides() > 100'000)
        return std::unexpected{Error::out_of_range};
      if (spec.sides() ==
          1) { // a constant: shifts the total, the table is unchanged
        lowest +=
            sign * std::int64_t{spec.keep() != 0 ? spec.keep() : spec.count()};
        continue;
      }
      if (spec.keep() != 0 && spec.keep() < spec.count()) {
        const std::uint64_t n = spec.count(), k = spec.keep(),
                            faces = spec.sides();
        if (n > 1000 || k * faces > 100'000)
          return std::unexpected{Error::out_of_range};
        const std::uint64_t sums = k * (faces - 1) + 1;
        work += faces * k * n * (k * faces); // keep_table
        work += width * sums;                // convolution
        width += sums - 1;
        if (work > work_limit || width > 1'000'000)
          return std::unexpected{Error::out_of_range};
        const auto kept = static_cast<std::int64_t>(k);
        lowest += sign > 0 ? kept : -kept * std::int64_t{spec.sides()};
        continue;
      }
      for (std::uint32_t i = 0; i < spec.count(); ++i) {
        work += width * spec.sides();
        width += spec.sides() - 1;
        if (work > work_limit || width > 1'000'000)
          return std::unexpected{Error::out_of_range};
      }
      const std::int64_t count = spec.count();
      lowest += sign > 0 ? count : -count * std::int64_t{spec.sides()};
    }
    // Every die is a uniform 0..sides-1 on top of the lowest total (also when
    // subtracted: the distribution is symmetric).
    std::vector<double> table{1.0};
    for (const auto &[spec, sign] : dice_) {
      if (spec.sides() == 1)
        continue;
      if (spec.keep() != 0 && spec.keep() < spec.count()) {
        std::vector<double> term =
            keep_table(spec.count(), spec.keep(), spec.sides());
        // The table is for keep-highest; keep-lowest and subtraction mirror it.
        if (spec.keep_highest() != (sign > 0))
          std::ranges::reverse(term);
        std::vector<double> next(table.size() + term.size() - 1, 0.0);
        for (std::size_t a = 0; a < table.size(); ++a)
          for (std::size_t b = 0; b < term.size(); ++b)
            next[a + b] += detail::mul(table[a], term[b]);
        table.swap(next);
        continue;
      }
      const double share = 1.0 / spec.sides();
      for (std::uint32_t i = 0; i < spec.count(); ++i) {
        std::vector<double> next(table.size() + spec.sides() - 1, 0.0);
        for (std::size_t a = 0; a < table.size(); ++a) {
          const double p = detail::mul(table[a], share);
          for (std::uint32_t face = 0; face < spec.sides(); ++face)
            next[a + face] += p;
        }
        table = std::move(next);
      }
    }
    return std::expected<DiceOdds, Error>{std::in_place, lowest,
                                          std::move(table)};
  }

private:
  struct Term {
    DiceSpec spec;
    int sign;
  };
  DiceExpression() = default;

  // Probabilities of the sum of the `keep` highest of `count` dice, from total
  // `keep`. Faces are handed out from the top; the sum is final once `keep`
  // dice are placed.
  static std::vector<double> keep_table(std::uint32_t count, std::uint32_t keep,
                                        std::uint32_t sides) {
    const std::size_t width = std::size_t{keep} * sides + 1;
    std::vector<double> state(keep * width, 0.0), next(keep * width, 0.0),
        done(width, 0.0);
    std::vector<double> rest(std::size_t{count} + 1);
    state[0] = 1.0;
    const double share = 1.0 / sides;
    for (std::uint32_t face = sides; face > 0; --face) {
      const double lower = static_cast<double>(face - 1) / sides;
      rest[0] = 1.0; // rest[m]: m dice all show less than this face
      for (std::size_t m = 1; m <= count; ++m)
        rest[m] = detail::mul(rest[m - 1], lower);
      std::ranges::fill(next, 0.0);
      for (std::uint32_t placed = 0; placed < keep; ++placed)
        for (std::size_t sum = 0; sum < width; ++sum) {
          const double p = state[placed * width + sum];
          if (p == 0.0)
            continue;
          const std::uint32_t left = count - placed;
          double ways = 1.0; // C(left, c) / sides^c
          for (std::uint32_t c = 0; c <= left; ++c) {
            if (c != 0)
              ways = detail::mul(
                  ways,
                  detail::mul(static_cast<double>(left - c + 1) / c, share));
            if (placed + c >= keep)
              done[sum + std::size_t{keep - placed} * face] +=
                  detail::mul(p, detail::mul(ways, rest[left - c]));
            else
              next[(placed + c) * width + sum + std::size_t{c} * face] +=
                  detail::mul(p, ways);
          }
        }
      state.swap(next);
    }
    done.erase(done.begin(), done.begin() + static_cast<std::ptrdiff_t>(keep));
    return done;
  }

  std::vector<Term> dice_;
  std::int64_t constant_ = 0;
};


// ------------------------------------------------------------ loot that
// changes --

/// Items with weights that change while the game runs; a draw is O(log n).
///     auto loot = rnd::WeightedTable<std::string>::make({{"sword", 1},
///     {"gold", 9}});
template <class T> class WeightedTable {
  static_assert(!std::same_as<T, bool>,
                "std::vector<bool> has no elements to point to");

public:
  [[nodiscard]] static std::expected<WeightedTable, Error>
  make(std::vector<std::pair<T, double>> entries) {
    std::vector<T> items;
    std::vector<double> weights;
    items.reserve(entries.size());
    weights.reserve(entries.size());
    for (auto &[item, weight] : entries) {
      items.push_back(std::move(item));
      weights.push_back(weight);
    }
    auto index = WeightedIndex::make(weights);
    if (!index)
      return std::unexpected{index.error()};
    return WeightedTable{std::move(items), *std::move(index)};
  }

  /// An item chosen by weight. Error::zero_total_weight when nothing is left.
  template <std::uniform_random_bit_generator G>
  [[nodiscard]] std::expected<const T *, Error> pick(G &g) const {
    return index_(g).transform([this](std::size_t i) { return &items_[i]; });
  }
  [[nodiscard]] std::expected<const T *, Error> pick() const {
    return pick(global());
  }

  /// Like pick(), and sets the weight of the item to 0: drawing without
  /// replacement.
  template <std::uniform_random_bit_generator G>
  [[nodiscard]] std::expected<const T *, Error> take(G &g) {
    const auto drawn = index_(g);
    if (!drawn)
      return std::unexpected{drawn.error()};
    if (const auto done = index_.set(*drawn, 0.0); !done)
      return std::unexpected{done.error()};
    return &items_[*drawn];
  }
  [[nodiscard]] std::expected<const T *, Error> take() {
    return take(global());
  }

  [[nodiscard]] std::expected<void, Error> set_weight(std::size_t i,
                                                      double w) noexcept {
    return index_.set(i, w);
  }
  [[nodiscard]] double weight(std::size_t i) const noexcept {
    return index_.weight(i);
  }
  [[nodiscard]] double total() const noexcept { return index_.total(); }
  [[nodiscard]] const T &item(std::size_t i) const { return items_.at(i); }
  [[nodiscard]] std::span<const T> items() const noexcept { return items_; }
  [[nodiscard]] std::size_t size() const noexcept { return items_.size(); }
  [[nodiscard]] bool empty() const noexcept { return items_.empty(); }

private:
  WeightedTable(std::vector<T> items, WeightedIndex index)
      : items_{std::move(items)}, index_{std::move(index)} {}
  std::vector<T> items_;
  WeightedIndex index_;
};

// ------------------------------------------------------------ points in
// polygon --

/// Uniform points inside a simple polygon (convex or not, either orientation),
/// 3 to 2048 vertices. Error::out_of_range for self-intersecting,
/// self-touching, zero-area or non-finite input.
class Polygon {
public:
  using Point = std::array<double, 2>;

  [[nodiscard]] static std::expected<Polygon, Error>
  make(std::span<const Point> vertices) {
    const auto fail = [] { return std::unexpected{Error::out_of_range}; };
    std::vector<Point> p;
    for (const Point &v : vertices) {
      if (!(v[0] >= -1e150 && v[0] <= 1e150 && v[1] >= -1e150 && v[1] <= 1e150))
        return fail();
      if (p.empty() || p.back() != v)
        p.push_back(v);
    }
    if (p.size() > 1 && p.front() == p.back())
      p.pop_back();
    const std::size_t n = p.size();
    if (n < 3 || n > 2048)
      return fail();

    // Edges may meet only at shared vertices.
    for (std::size_t i = 0; i < n; ++i) {
      const Point &a = p[i], &b = p[(i + 1) % n], &next = p[(i + 2) % n];
      if (turn(a, b, next) == 0.0 &&
          (on_segment(a, b, next) || on_segment(b, next, a)))
        return fail();
      for (std::size_t j = i + 2; j < n; ++j) {
        if (i == 0 && j == n - 1)
          continue;
        if (intersect(a, b, p[j], p[(j + 1) % n]))
          return fail();
      }
    }
    double area = 0.0;
    for (std::size_t i = 1; i + 1 < n; ++i)
      area += turn(p[0], p[i], p[i + 1]);
    if (!detail::is_finite(area) || area == 0.0)
      return fail();
    if (area < 0.0)
      std::ranges::reverse(p);

    // Ear clipping using a circular doubly-linked index list and testing only
    // reflex vertices (turn <= 0) for point-in-triangle checks.
    std::vector<std::size_t> prev(n), next(n);
    std::vector<bool> alive(n, true), is_reflex(n, false);
    std::vector<std::size_t> reflex;
    reflex.reserve(n);
    for (std::size_t idx = 0; idx < n; ++idx) {
      prev[idx] = (idx + n - 1) % n;
      next[idx] = (idx + 1) % n;
    }
    const auto update_reflex = [&](std::size_t idx) {
      const bool r = turn(p[prev[idx]], p[idx], p[next[idx]]) <= 0.0;
      if (r && !is_reflex[idx]) {
        is_reflex[idx] = true;
        reflex.push_back(idx);
      } else if (!r) {
        is_reflex[idx] = false;
      }
    };
    for (std::size_t idx = 0; idx < n; ++idx)
      update_reflex(idx);

    std::vector<std::array<Point, 3>> triangles;
    std::vector<double> areas;
    triangles.reserve(n - 2);
    areas.reserve(n - 2);
    std::size_t cur = 0, remaining = n, misses = 0;
    while (remaining >= 3) {
      const std::size_t pi = prev[cur], ni = next[cur];
      const Point &a = p[pi], &b = p[cur], &c = p[ni];
      const double twice = turn(a, b, c);
      bool clip = twice == 0.0; // a straight vertex: drop it
      if (twice > 0.0) {
        clip = true;
        for (std::size_t ri = 0; ri < reflex.size();) {
          const std::size_t q_idx = reflex[ri];
          if (!alive[q_idx] || !is_reflex[q_idx]) {
            reflex[ri] = reflex.back();
            reflex.pop_back();
            continue;
          }
          if (q_idx != pi && q_idx != cur && q_idx != ni) {
            const Point &q = p[q_idx];
            if (q != a && q != b && q != c && turn(a, b, q) >= 0.0 &&
                turn(b, c, q) >= 0.0 && turn(c, a, q) >= 0.0) {
              clip = false;
              break;
            }
          }
          ++ri;
        }
        if (clip) {
          triangles.push_back({a, b, c});
          areas.push_back(0.5 * twice);
        }
      }
      if (clip) {
        alive[cur] = false;
        is_reflex[cur] = false;
        next[pi] = ni;
        prev[ni] = pi;
        --remaining;
        if (remaining >= 3) {
          update_reflex(pi);
          update_reflex(ni);
        }
        cur = ni;
        misses = 0;
      } else {
        cur = ni;
        if (++misses > remaining)
          return fail(); // rounding made the polygon degenerate
      }
    }
    auto table = AliasTable::make(areas);
    double total_area = 0.0;
    for (const double a : areas)
      total_area += a;
    if (!table || !(total_area > 0.0) || !detail::is_finite(total_area))
      return fail();
    return Polygon{std::move(triangles), *std::move(table), total_area};
  }

  using result_type = Point;
  [[nodiscard]] double area() const noexcept { return area_; }

  [[nodiscard]] bool empty() const noexcept { return triangles_.empty(); }

  template <std::uniform_random_bit_generator G>
  [[nodiscard]] Point operator()(G &rng) const {
    if (triangles_.empty())
      throw std::logic_error{"rnd::Polygon is empty (moved-from)"};
    const auto &t = triangles_[table_(rng)];
    if constexpr (detail::is_rnd_rng_v<std::remove_cvref_t<G>>)
      return rng.in_triangle(t[0], t[1], t[2]);
    else {
      Rng<detail::RefEngine<G>> w{detail::RefEngine<G>{&rng}};
      return w.in_triangle(t[0], t[1], t[2]);
    }
  }

private:
  Polygon(std::vector<std::array<Point, 3>> triangles, AliasTable table,
          double area)
      : triangles_{std::move(triangles)}, table_{std::move(table)},
        area_{area} {}

  // Twice the signed area of abc: positive for a left turn.
  static double turn(const Point &a, const Point &b, const Point &c) noexcept {
    return detail::mul(b[0] - a[0], c[1] - a[1]) -
           detail::mul(b[1] - a[1], c[0] - a[0]);
  }
  // For c collinear with ab.
  static bool on_segment(const Point &a, const Point &b,
                         const Point &c) noexcept {
    return c[0] >= std::min(a[0], b[0]) && c[0] <= std::max(a[0], b[0]) &&
           c[1] >= std::min(a[1], b[1]) && c[1] <= std::max(a[1], b[1]);
  }
  static bool intersect(const Point &a, const Point &b, const Point &c,
                        const Point &d) noexcept {
    const double abc = turn(a, b, c), abd = turn(a, b, d), cda = turn(c, d, a),
                 cdb = turn(c, d, b);
    if (((abc > 0 && abd < 0) || (abc < 0 && abd > 0)) &&
        ((cda > 0 && cdb < 0) || (cda < 0 && cdb > 0)))
      return true;
    return (abc == 0 && on_segment(a, b, c)) ||
           (abd == 0 && on_segment(a, b, d)) ||
           (cda == 0 && on_segment(c, d, a)) ||
           (cdb == 0 && on_segment(c, d, b));
  }

  std::vector<std::array<Point, 3>> triangles_;
  AliasTable table_;
  double area_ = 0.0;
};


// ------------------------------------------------------------ O(1) permutation
// --

/// Element `index` of a shuffled [0, size) without storing the shuffle: visit a
/// huge set in random order, or give out unique ids. The same seed gives the
/// same permutation. Not cryptographic. Error::out_of_range if index >= size.
[[nodiscard]] constexpr std::expected<std::uint64_t, Error>
permuted_index(std::uint64_t index, std::uint64_t size,
               std::uint64_t seed) noexcept {
  if (index >= size)
    return std::unexpected{Error::out_of_range};
  // A Feistel network permutes [0, 4^half); walk the cycle until inside [0,
  // size).
  const int half =
      std::max(1, (static_cast<int>(std::bit_width(size - 1)) + 1) / 2);
  const std::uint64_t mask = (std::uint64_t{1} << half) - 1;
  std::array<std::uint64_t, 6> keys{};
  for (std::uint64_t round = 0; round < 6; ++round)
    keys[round] = stream_seed(seed, round);
  do {
    std::uint64_t left = index >> half, right = index & mask;
    for (std::uint64_t round = 0; round < 6; ++round) {
      const std::uint64_t mixed =
          left ^ (stream_seed(keys[round], right) & mask);
      left = right;
      right = mixed;
    }
    index = (left << half) | right;
  } while (index >= size);
  return index;
}

/// Inverse of permuted_index(): returns the original index such that
/// permuted_index(result, size, seed) == permuted. Error::out_of_range if
/// permuted >= size.
[[nodiscard]] constexpr std::expected<std::uint64_t, Error>
inverse_permuted_index(std::uint64_t permuted, std::uint64_t size,
                       std::uint64_t seed) noexcept {
  if (permuted >= size)
    return std::unexpected{Error::out_of_range};
  const int half =
      std::max(1, (static_cast<int>(std::bit_width(size - 1)) + 1) / 2);
  const std::uint64_t mask = (std::uint64_t{1} << half) - 1;
  std::array<std::uint64_t, 6> keys{};
  for (std::uint64_t round = 0; round < 6; ++round)
    keys[round] = stream_seed(seed, round);
  do {
    std::uint64_t left = permuted >> half, right = permuted & mask;
    for (std::uint64_t round = 6; round-- > 0;) {
      const std::uint64_t prev_right = left;
      const std::uint64_t prev_left =
          right ^ (stream_seed(keys[round], prev_right) & mask);
      left = prev_left;
      right = prev_right;
    }
    permuted = (left << half) | right;
  } while (permuted >= size);
  return permuted;
}

// ------------------------------------------------------------------- reservoir
// --

/// A weighted sample of up to `capacity` items, without replacement, from a
/// stream whose length is not known in advance.
///     rnd::Reservoir<std::string> best{10};
///     for (auto& line : log) static_cast<void>(best.add(rng, line));
template <class T> class Reservoir {
  static_assert(!std::same_as<T, bool>,
                "std::vector<bool> cannot be exposed as std::span<const bool>");

public:
  explicit Reservoir(std::size_t capacity) noexcept : capacity_{capacity} {}

  /// Offers an item without copying or moving it if rejected. A zero weight is
  /// never kept. Error::invalid_weight for a negative or non-finite weight.
  template <std::uniform_random_bit_generator G, class U = T>
    requires std::constructible_from<T, U> && std::assignable_from<T &, U>
  [[nodiscard]] std::expected<void, Error> add(G &g, U &&item,
                                               double weight = 1.0) {
    if (!detail::valid_weight(weight))
      return std::unexpected{Error::invalid_weight};
    if (capacity_ == 0 || weight == 0.0)
      return {};
    const double key =
        math::log(-math::log(detail::open_unit(detail::draw_u64(g)))) -
        math::log(weight);
    // Whatever can throw (copy/move of T, allocation) comes before the heap
    // changes.
    if (items_.size() < capacity_) {
      items_.emplace_back(std::forward<U>(item));
      try {
        heap_.push_back({key, items_.size() - 1});
      } catch (...) {
        items_.pop_back();
        throw;
      }
      std::ranges::push_heap(heap_);
    } else if (key < heap_.front().first) { // replaces the worst one
      items_[heap_.front().second] = std::forward<U>(item);
      std::ranges::pop_heap(heap_);
      heap_.back().first = key;
      std::ranges::push_heap(heap_);
    }
    return {};
  }

  /// The kept items, in no particular order.
  [[nodiscard]] std::span<const T> items() const noexcept { return items_; }
  [[nodiscard]] std::size_t size() const noexcept { return items_.size(); }
  [[nodiscard]] std::size_t capacity() const noexcept { return capacity_; }
  [[nodiscard]] bool empty() const noexcept { return items_.empty(); }
  void clear() noexcept {
    heap_.clear();
    items_.clear();
  }
  /// Removes and returns the kept items without copying.
  [[nodiscard]] std::vector<T> take_items() noexcept {
    heap_.clear();
    return std::exchange(items_, {});
  }

  /// Merges another reservoir into this one, preserving exact
  /// Efraimidis-Spirakis weighted sampling probabilities (for parallel
  /// MapReduce sampling).
  void merge(const Reservoir &other)
    requires std::copy_constructible<T> && std::assignable_from<T &, const T &>
  {
    if (this == &other || capacity_ == 0 || other.empty())
      return;
    for (const auto &[key, slot] : other.heap_) {
      if (items_.size() < capacity_) {
        items_.push_back(other.items_[slot]);
        try {
          heap_.push_back({key, items_.size() - 1});
        } catch (...) {
          items_.pop_back();
          throw;
        }
        std::ranges::push_heap(heap_);
      } else if (key < heap_.front().first) {
        items_[heap_.front().second] = other.items_[slot];
        std::ranges::pop_heap(heap_);
        heap_.back().first = key;
        std::ranges::push_heap(heap_);
      }
    }
  }

  /// Move-merge for move-only or heavy T.
  void merge(Reservoir &&other) {
    if (this == &other || capacity_ == 0 || other.empty())
      return;
    for (const auto &[key, slot] : other.heap_) {
      if (items_.size() < capacity_) {
        items_.push_back(std::move(other.items_[slot]));
        try {
          heap_.push_back({key, items_.size() - 1});
        } catch (...) {
          items_.pop_back();
          throw;
        }
        std::ranges::push_heap(heap_);
      } else if (key < heap_.front().first) {
        items_[heap_.front().second] = std::move(other.items_[slot]);
        std::ranges::pop_heap(heap_);
        heap_.back().first = key;
        std::ranges::push_heap(heap_);
      }
    }
    other.clear();
  }

private:
  std::size_t capacity_;
  std::vector<std::pair<double, std::size_t>>
      heap_; // {key, slot}, worst on top
  std::vector<T> items_;
};

// ------------------------------------------------------------------------ pity
// --

/// Gacha pity: attempt n after the last success succeeds with chance `base`;
/// after attempt `soft_start` the chance grows by `step` each time; attempt
/// `hard` is certain. For example make(0.006, 73, 0.06, 90).
class PityChance {
public:
  [[nodiscard]] static std::expected<PityChance, Error>
  make(double base, std::uint32_t soft_start, double step, std::uint32_t hard) {
    if (!(base >= 0.0 && base <= 1.0 && step >= 0.0 && step <= 1.0) ||
        hard == 0 || soft_start > hard)
      return std::unexpected{Error::out_of_range};
    return PityChance{base, soft_start, step, hard};
  }

  /// The chance of the next roll().
  [[nodiscard]] double chance() const noexcept {
    const std::uint64_t attempt = std::uint64_t{failures_} + 1;
    if (attempt >= hard_)
      return 1.0;
    if (attempt <= soft_start_)
      return base_;
    return std::min(
        1.0,
        base_ + detail::mul(static_cast<double>(attempt - soft_start_), step_));
  }

  template <std::uniform_random_bit_generator G> [[nodiscard]] bool roll(G &g) {
    const bool hit = detail::to_unit<double>(detail::draw_u64(g)) < chance();
    if (hit)
      failures_ = 0;
    else if (failures_ < hard_)
      ++failures_;
    return hit;
  }
  [[nodiscard]] bool roll() { return roll(global()); }

  /// For save games.
  [[nodiscard]] std::uint32_t failures() const noexcept { return failures_; }
  void set_failures(std::uint32_t n) noexcept {
    failures_ = std::min(n, hard_);
  }
  void reset() noexcept { failures_ = 0; }

private:
  PityChance(double base, std::uint32_t soft_start, double step,
             std::uint32_t hard) noexcept
      : base_{base}, step_{step}, soft_start_{soft_start}, hard_{hard} {}
  double base_, step_;
  std::uint32_t soft_start_, hard_, failures_ = 0;
};


// ------------------------------------------------------------- stable buckets
// --

/// Rendezvous (Highest Random Weight) consistent hashing over named nodes.
/// Unlike jump_hash(), arbitrary nodes can be added or removed while moving
/// only keys assigned to the changed node.
[[nodiscard]] constexpr std::expected<std::size_t, Error>
rendezvous_hash(std::uint64_t key,
                std::span<const std::string_view> nodes) noexcept {
  if (nodes.empty())
    return std::unexpected{Error::empty_range};
  std::size_t best = 0;
  std::uint64_t best_score = stream_seed(key, seed_from(nodes[0]));
  for (std::size_t i = 1; i < nodes.size(); ++i) {
    const std::uint64_t score = stream_seed(key, seed_from(nodes[i]));
    if (score > best_score) {
      best_score = score;
      best = i;
    }
  }
  return best;
}

/// String-key overload of rendezvous_hash().
[[nodiscard]] constexpr std::expected<std::size_t, Error>
rendezvous_hash(std::string_view key,
                std::span<const std::string_view> nodes) noexcept {
  return rendezvous_hash(seed_from(key), nodes);
}

/// Weighted rendezvous hashing (higher weight gets proportionally more keys).
[[nodiscard]] inline std::expected<std::size_t, Error>
rendezvous_hash(std::uint64_t key, std::span<const std::string_view> nodes,
                std::span<const double> weights) noexcept {
  if (nodes.empty())
    return std::unexpected{Error::empty_range};
  if (nodes.size() != weights.size())
    return std::unexpected{Error::size_mismatch};
  std::size_t best = 0;
  bool found = false;
  double best_score = -std::numeric_limits<double>::infinity();
  for (std::size_t i = 0; i < nodes.size(); ++i) {
    if (!detail::valid_weight(weights[i]))
      return std::unexpected{Error::invalid_weight};
    if (weights[i] == 0.0)
      continue;
    const double u = detail::open_unit(stream_seed(key, seed_from(nodes[i])));
    const double score = weights[i] / (0.0 - math::log(u));
    if (!found || score > best_score) {
      found = true;
      best_score = score;
      best = i;
    }
  }
  if (!found)
    return std::unexpected{Error::zero_total_weight};
  return best;
}

/// Returns up to `k` distinct node indices with the highest rendezvous scores
/// (for choosing K replicas without replacement).
[[nodiscard]] inline std::expected<std::vector<std::size_t>, Error>
rendezvous_top_k(std::uint64_t key, std::span<const std::string_view> nodes,
                 std::size_t k) {
  if (nodes.empty())
    return std::unexpected{Error::empty_range};
  const std::size_t take = std::min(k, nodes.size());
  std::vector<std::pair<std::uint64_t, std::size_t>> scored;
  scored.reserve(nodes.size());
  for (std::size_t i = 0; i < nodes.size(); ++i)
    scored.emplace_back(stream_seed(key, seed_from(nodes[i])), i);
  std::ranges::partial_sort(scored, scored.begin() + static_cast<std::ptrdiff_t>(take),
                            [](const auto &a, const auto &b) {
                              return a.first != b.first ? a.first > b.first
                                                        : a.second < b.second;
                            });
  std::vector<std::size_t> out;
  out.reserve(take);
  for (std::size_t i = 0; i < take; ++i)
    out.push_back(scored[i].second);
  return out;
}

/// Consistent hashing (Lamping & Veach, "jump hash"): the bucket of `key` among
/// `buckets`. Adding a bucket moves only 1/n of the keys, all of them to the
/// new one. Error::out_of_range unless 1 <= buckets < 2^31.
[[nodiscard]] constexpr std::expected<std::uint32_t, Error>
jump_hash(std::uint64_t key, std::uint32_t buckets) noexcept {
  if (buckets == 0 || buckets > 0x7FFF'FFFFu)
    return std::unexpected{Error::out_of_range};
  std::int64_t current = -1, next = 0;
  while (next < static_cast<std::int64_t>(buckets)) {
    current = next;
    key = key * 2862933555777941757ull + 1;
    next = static_cast<std::int64_t>(
        static_cast<double>(current + 1) *
        (0x1p31 / static_cast<double>((key >> 33) + 1)));
  }
  return static_cast<std::uint32_t>(current);
}

/// A/B tests and staged rollouts: the variant of one user in one experiment,
/// chosen by weight. The same on every server and every run; experiments are
/// independent.
///     auto variant = rnd::assign_bucket(user_id, "new-shop-2027",
///     {90.0, 10.0});
[[nodiscard]] inline std::expected<std::size_t, Error>
assign_bucket(std::string_view user, std::string_view experiment,
              std::span<const double> weights) {
  Rng<SplitMix64> rng{stream_seed(seed_from(experiment), seed_from(user))};
  return rng.weighted_index(weights);
}
[[nodiscard]] inline std::expected<std::size_t, Error>
assign_bucket(std::string_view user, std::string_view experiment,
              std::initializer_list<double> weights) {
  return assign_bucket(
      user, experiment,
      std::span<const double>{weights.begin(), weights.size()});
}

// ------------------------------------------------------------------- backoff
// --

/// Retry delays: exponential backoff with jitter, so that clients which failed
/// together do not retry together.
/// Full jitter: uniform in [0, min(cap, base * factor^n)].
/// Equal jitter: uniform in [limit / 2, limit].
/// Decorrelated jitter (AWS): uniform in [base, min(cap, prev * 3)].
template <class Dur = std::chrono::milliseconds>
  requires(integer_type<typename Dur::rep> ||
           std::floating_point<typename Dur::rep>)
class BasicBackoff {
public:
  using Duration = Dur;

  /// Error::out_of_range unless 0 < base <= cap (both finite) and factor >= 1.0
  /// (finite).
  [[nodiscard]] static std::expected<BasicBackoff, Error>
  make(Duration base, Duration cap, double factor = 2.0,
       std::uint32_t max_attempts = std::numeric_limits<std::uint32_t>::max()) {
    if constexpr (std::floating_point<typename Duration::rep>) {
      if (!detail::is_finite(base.count()) || !detail::is_finite(cap.count()))
        return std::unexpected{Error::out_of_range};
    }
    if (base.count() <= 0 || cap < base || !(factor >= 1.0) ||
        !detail::is_finite(factor))
      return std::unexpected{Error::out_of_range};
    return BasicBackoff{base, cap, factor, max_attempts};
  }

  /// Returns std::nullopt once max_attempts has been reached.
  template <std::uniform_random_bit_generator G>
  [[nodiscard]] std::optional<Duration> try_next(G &g) {
    if (exhausted())
      return std::nullopt;
    return next(g);
  }
  [[nodiscard]] std::optional<Duration> try_next() {
    return try_next(global());
  }

  template <std::uniform_random_bit_generator G>
  [[nodiscard]] Duration next(G &g) {
    const auto limit = current_limit();
    if (attempts_ < max_attempts_)
      ++attempts_;
    const Duration delay = draw_in(g, typename Duration::rep{0}, limit);
    last_delay_ = delay;
    return delay;
  }
  [[nodiscard]] Duration next() { return next(global()); }

  /// Equal jitter (AWS): uniform in [limit / 2, limit], preventing near-zero
  /// retry storms while still spreading clients apart.
  template <std::uniform_random_bit_generator G>
  [[nodiscard]] Duration next_equal_jitter(G &g) {
    const auto limit = current_limit();
    if (attempts_ < max_attempts_)
      ++attempts_;
    const auto half = limit / 2;
    const Duration delay = draw_in(g, half, limit);
    last_delay_ = delay;
    return delay;
  }
  [[nodiscard]] Duration next_equal_jitter() {
    return next_equal_jitter(global());
  }

  /// Equal-jitter variant returning std::nullopt once exhausted().
  template <std::uniform_random_bit_generator G>
  [[nodiscard]] std::optional<Duration> try_next_equal_jitter(G &g) {
    if (exhausted())
      return std::nullopt;
    return next_equal_jitter(g);
  }
  [[nodiscard]] std::optional<Duration> try_next_equal_jitter() {
    return try_next_equal_jitter(global());
  }

  /// Decorrelated-jitter variant returning std::nullopt once exhausted().
  template <std::uniform_random_bit_generator G>
  [[nodiscard]] std::optional<Duration> try_next_decorrelated_jitter(G &g) {
    if (exhausted())
      return std::nullopt;
    return next_decorrelated_jitter(g);
  }
  [[nodiscard]] std::optional<Duration> try_next_decorrelated_jitter() {
    return try_next_decorrelated_jitter(global());
  }

  /// Decorrelated jitter (AWS): uniform in [base, min(cap, last_delay * 3)].
  template <std::uniform_random_bit_generator G>
  [[nodiscard]] Duration next_decorrelated_jitter(G &g) {
    if (attempts_ < max_attempts_)
      ++attempts_;
    const auto base = base_.count();
    const auto cap = cap_.count();
    const auto prev = last_delay_.count() > base ? last_delay_.count() : base;
    Rep upper{};
    if constexpr (std::same_as<Rep, long double>)
      upper = std::min(cap, prev * 3.0L);
    else if constexpr (std::floating_point<Rep>)
      upper = std::min(cap, static_cast<Rep>(detail::mul(
                                static_cast<double>(prev), 3.0)));
    else
      upper = prev > cap / 3 ? cap : prev * 3;
    const Duration delay = draw_in(g, base, upper);
    last_delay_ = delay;
    return delay;
  }
  [[nodiscard]] Duration next_decorrelated_jitter() {
    return next_decorrelated_jitter(global());
  }

  void reset() noexcept {
    attempts_ = 0;
    last_delay_ = base_;
  } ///< call after a success
  [[nodiscard]] std::uint32_t attempts() const noexcept { return attempts_; }
  [[nodiscard]] std::uint32_t max_attempts() const noexcept {
    return max_attempts_;
  }
  [[nodiscard]] bool exhausted() const noexcept {
    return attempts_ >= max_attempts_;
  }
  [[nodiscard]] double factor() const noexcept { return factor_; }

private:
  using Rep = typename Duration::rep;
  template <std::uniform_random_bit_generator G>
  [[nodiscard]] static Duration draw_in(G &g, Rep lo, Rep hi) {
    if constexpr (std::same_as<Rep, long double>) {
      if (lo == hi)
        return Duration{lo};
      const long double u = detail::to_unit<long double>(detail::draw_u64(g));
      const long double r = lo + u * (hi - lo);
      return Duration{r >= hi ? std::nextafter(hi, lo) : r};
    } else if constexpr (std::floating_point<Rep>) {
      if (lo == hi)
        return Duration{lo};
      const double u = detail::to_unit<double>(detail::draw_u64(g));
      const double r =
          static_cast<double>(lo) +
          detail::mul(u, static_cast<double>(hi) - static_cast<double>(lo));
      const auto out = static_cast<Rep>(r);
      return Duration{out >= hi ? std::nextafter(hi, lo) : out};
    } else {
      const std::uint64_t span =
          static_cast<std::uint64_t>(hi) - static_cast<std::uint64_t>(lo);
      const std::uint64_t off =
          span == std::numeric_limits<std::uint64_t>::max()
              ? detail::draw_u64(g)
              : detail::bounded(g, span + 1);
      return Duration{static_cast<Rep>(static_cast<std::uint64_t>(lo) + off)};
    }
  }
  // Exact binary exponentiation with detail::mul (bit-exact across platforms).
  [[nodiscard]] static double pow_u32(double base, std::uint32_t exp) noexcept {
    double result = 1.0;
    double cur = base;
    while (exp != 0) {
      if ((exp & 1u) != 0)
        result = detail::mul(result, cur);
      exp >>= 1;
      if (exp != 0) {
        cur = detail::mul(cur, cur);
        if (!detail::is_finite(cur))
          return std::numeric_limits<double>::infinity();
      }
    }
    return result;
  }
  BasicBackoff(Duration base, Duration cap, double factor,
               std::uint32_t max_attempts) noexcept
      : base_{base}, cap_{cap}, last_delay_{base}, factor_{factor},
        max_attempts_{max_attempts} {}
  [[nodiscard]] Rep current_limit() const noexcept {
    if (attempts_ == 0 || factor_ == 1.0)
      return base_.count();
    const auto cap = cap_.count();
    if constexpr (std::integral<Rep>) {
      if (factor_ == 2.0) {
        auto limit = base_.count();
        for (std::uint32_t i = 0; i < attempts_ && limit < cap; ++i)
          limit = limit > cap / 2 ? cap : limit * 2;
        return limit;
      }
    }
    const double scaled =
        detail::mul(static_cast<double>(base_.count()),
                    pow_u32(factor_, attempts_));
    if (!(scaled < static_cast<double>(cap)))
      return cap;
    if constexpr (std::floating_point<Rep>)
      return std::max(base_.count(), static_cast<Rep>(scaled));
    else
      return std::max(base_.count(), static_cast<Rep>(std::floor(scaled)));
  }
  Duration base_, cap_, last_delay_;
  double factor_;
  std::uint32_t max_attempts_;
  std::uint32_t attempts_ = 0;
};

using Backoff = BasicBackoff<std::chrono::milliseconds>;

// --------------------------------------------------------------- mesh surface
// --

/// Uniform points on the surface of a 3D triangle mesh: spawning, scattering.
class MeshSampler {
public:
  using Point = std::array<double, 3>;
  using Triangle = std::array<std::uint32_t, 3>; ///< indices into the vertices
  struct Hit {
    Point position;
    std::size_t triangle;
    std::array<double, 2> barycentric{}; ///< (u, v); w = 1 - u - v
    Point normal{};                      ///< unit face normal
  };

  /// Error::out_of_range for a bad index, a non-finite vertex or zero total
  /// area.
  [[nodiscard]] static std::expected<MeshSampler, Error>
  make(std::span<const Point> vertices, std::span<const Triangle> triangles) {
    const auto fail = [] { return std::unexpected{Error::out_of_range}; };
    std::vector<std::array<Point, 3>> corners;
    std::vector<Point> normals;
    std::vector<double> areas;
    corners.reserve(triangles.size());
    normals.reserve(triangles.size());
    areas.reserve(triangles.size());
    for (const Triangle &t : triangles) {
      std::array<Point, 3> c{};
      for (std::size_t i = 0; i < 3; ++i) {
        if (t[i] >= vertices.size())
          return fail();
        c[i] = vertices[t[i]];
        for (const double v : c[i])
          if (!(v >= -1e75 && v <= 1e75))
            return fail();
      }
      Point u{}, v{};
      for (std::size_t i = 0; i < 3; ++i) {
        u[i] = c[1][i] - c[0][i];
        v[i] = c[2][i] - c[0][i];
      }
      Point cross{};
      double square = 0.0;
      for (std::size_t i = 0; i < 3; ++i) {
        const std::size_t j = (i + 1) % 3, k = (i + 2) % 3;
        cross[i] = detail::mul(u[j], v[k]) - detail::mul(u[k], v[j]);
        square += detail::mul(cross[i], cross[i]);
      }
      double len = std::sqrt(square);
      double area = 0.5 * len;
      Point unit_normal{};
      if (square < 1e-200) { // tiny: the squares lose precision or underflow,
                             // so scale first
        double scale = 0.0;
        for (std::size_t i = 0; i < 3; ++i)
          scale = std::max({scale, std::abs(u[i]), std::abs(v[i])});
        area = 0.0;
        if (scale > 0.0) {
          Point cs{};
          double square_scaled = 0.0;
          for (std::size_t i = 0; i < 3; ++i) {
            const std::size_t j = (i + 1) % 3, k = (i + 2) % 3;
            cs[i] = detail::mul(u[j] / scale, v[k] / scale) -
                    detail::mul(u[k] / scale, v[j] / scale);
            square_scaled += detail::mul(cs[i], cs[i]);
          }
          const double len_scaled = std::sqrt(square_scaled);
          area = detail::mul(0.5 * len_scaled, detail::mul(scale, scale));
          if (len_scaled > 0.0)
            for (std::size_t i = 0; i < 3; ++i)
              unit_normal[i] = cs[i] / len_scaled;
        }
      } else if (len > 0.0) {
        for (std::size_t i = 0; i < 3; ++i)
          unit_normal[i] = cross[i] / len;
      }
      corners.push_back(c);
      normals.push_back(unit_normal);
      areas.push_back(area);
    }
    auto table = AliasTable::make(areas);
    double total_area = 0.0;
    for (const double a : areas)
      total_area += a;
    if (!table || !(total_area > 0.0) || !detail::is_finite(total_area))
      return fail();
    return MeshSampler{std::move(corners), std::move(normals), *std::move(table),
                       total_area};
  }

  using result_type = Hit;
  [[nodiscard]] double area() const noexcept { return area_; }

  [[nodiscard]] bool empty() const noexcept { return corners_.empty(); }

  template <std::uniform_random_bit_generator G>
  [[nodiscard]] Hit operator()(G &rng) const {
    if (corners_.empty())
      throw std::logic_error{"rnd::MeshSampler is empty (moved-from)"};
    const std::size_t tri = table_(rng); // the total is positive
    const auto &c = corners_[tri];
    double u = detail::to_unit<double>(detail::draw_u64(rng));
    double v = detail::to_unit<double>(detail::draw_u64(rng));
    if (u + v > 1.0) {
      u = 1.0 - u;
      v = 1.0 - v;
    }
    Hit hit{{}, tri, {u, v}, normals_[tri]};
    for (std::size_t i = 0; i < 3; ++i)
      hit.position[i] = c[0][i] + detail::mul(u, c[1][i] - c[0][i]) +
                        detail::mul(v, c[2][i] - c[0][i]);
    return hit;
  }

private:
  MeshSampler(std::vector<std::array<Point, 3>> corners,
              std::vector<Point> normals, AliasTable table, double area)
      : corners_{std::move(corners)}, normals_{std::move(normals)},
        table_{std::move(table)}, area_{area} {}
  std::vector<std::array<Point, 3>> corners_;
  std::vector<Point> normals_;
  AliasTable table_;
  double area_ = 0.0;
};


} // namespace rnd
/// std::format("{}", *rnd::DiceExpression::parse("2d6+3"))
template <>
struct std::formatter<rnd::DiceExpression> : std::formatter<std::string_view> {
  template <class Context>
  auto format(const rnd::DiceExpression &expr, Context &ctx) const {
    return std::formatter<std::string_view>::format(expr.to_string(), ctx);
  }
};

export namespace rnd {

// ------------------------------------------------- shuffle bag, Markov chain
// --

/// Deals every item exactly once in random order, then starts over (the Tetris
/// "7-bag"). With unique items the same one can appear at most twice in a row.
template <class T> class ShuffleBag {
public:
  ShuffleBag(const ShuffleBag &) = default;
  ShuffleBag &operator=(const ShuffleBag &) = default;
  ShuffleBag(ShuffleBag &&other) noexcept
      : items_{std::move(other.items_)}, order_{std::move(other.order_)},
        position_{std::exchange(other.position_, 0)} {}
  ShuffleBag &operator=(ShuffleBag &&other) noexcept {
    if (this != &other) {
      items_ = std::move(other.items_);
      order_ = std::move(other.order_);
      position_ = std::exchange(other.position_, 0);
    }
    return *this;
  }

  [[nodiscard]] static std::expected<ShuffleBag, Error>
  make(std::vector<T> items) {
    if (items.empty())
      return std::unexpected{Error::empty_range};
    return ShuffleBag{std::move(items)};
  }

  /// O(1): one step of an incremental Fisher-Yates shuffle returning a
  /// reference (also supports move-only or heavy T).
  template <std::uniform_random_bit_generator G>
  [[nodiscard]] const T &next_ref(G &g) {
    if (items_.empty())
      throw std::logic_error{"rnd::ShuffleBag is empty (moved-from)"};
    const std::size_t start = position_ == items_.size() ? 0 : position_;
    const auto j = start + static_cast<std::size_t>(
                               detail::bounded(g, items_.size() - start));
    std::swap(order_[start], order_[j]);
    position_ = start + 1;
    return items_[order_[start]];
  }
  [[nodiscard]] const T &next_ref() { return next_ref(global()); }

  /// O(1): one step of an incremental Fisher-Yates shuffle returning a copy.
  template <std::uniform_random_bit_generator G>
  [[nodiscard]] T next(G &g)
    requires std::copy_constructible<T>
  {
    if (items_.empty())
      throw std::logic_error{"rnd::ShuffleBag is empty (moved-from)"};
    // The copy of T is the last thing that can throw: the position moves after
    // it.
    const std::size_t start = position_ == items_.size() ? 0 : position_;
    const auto j = start + static_cast<std::size_t>(
                               detail::bounded(g, items_.size() - start));
    std::swap(order_[start], order_[j]);
    T dealt = items_[order_[start]];
    position_ = start + 1;
    return dealt;
  }
  [[nodiscard]] T next()
    requires std::copy_constructible<T>
  {
    return next(global());
  }

  /// Items left before the bag is refilled.
  [[nodiscard]] std::size_t remaining() const noexcept {
    return items_.size() - position_;
  }
  [[nodiscard]] std::size_t size() const noexcept { return items_.size(); }
  [[nodiscard]] bool empty() const noexcept { return items_.empty(); }
  /// Refills the bag so the next deal draws from all items again.
  void reset() noexcept { position_ = 0; }

  /// For save games: restore() on a bag made from the same items continues the
  /// deal.
  struct State {
    std::vector<std::size_t> order;
    std::size_t position = 0;
  };
  [[nodiscard]] State state() const { return {order_, position_}; }

  /// Error::invalid_state unless the order is a permutation of the items.
  [[nodiscard]] std::expected<void, Error> restore(const State &state) {
    const std::size_t n = items_.size();
    if (state.order.size() != n || state.position > n)
      return std::unexpected{Error::invalid_state};
    std::vector<bool> seen(n);
    for (const std::size_t i : state.order) {
      if (i >= n || seen[i])
        return std::unexpected{Error::invalid_state};
      seen[i] = true;
    }
    order_ = state.order;
    position_ = state.position;
    return {};
  }

private:
  explicit ShuffleBag(std::vector<T> items)
      : items_{std::move(items)}, order_(items_.size()) {
    for (std::size_t i = 0; i < order_.size(); ++i)
      order_[i] = i;
  }
  std::vector<T> items_;
  std::vector<std::size_t> order_;
  std::size_t position_ = 0;
};

/// A Markov chain over states 0..n-1. matrix[from][to] is a non-negative
/// weight; rows need not sum to 1. A row of zeros makes its state absorbing (a
/// self-loop).
class MarkovChain {
public:
  MarkovChain(const MarkovChain &) = default;
  MarkovChain &operator=(const MarkovChain &) = default;
  MarkovChain(MarkovChain &&other) noexcept
      : rows_{std::move(other.rows_)},
        state_{std::exchange(other.state_, 0)} {}
  MarkovChain &operator=(MarkovChain &&other) noexcept {
    if (this != &other) {
      rows_ = std::move(other.rows_);
      state_ = std::exchange(other.state_, 0);
    }
    return *this;
  }

  [[nodiscard]] static std::expected<MarkovChain, Error>
  make(const std::vector<std::vector<double>> &matrix, std::size_t start = 0) {
    if (matrix.empty())
      return std::unexpected{Error::empty_range};
    if (start >= matrix.size())
      return std::unexpected{Error::out_of_range};
    std::vector<AliasTable> rows;
    rows.reserve(matrix.size());
    for (const auto &row : matrix) {
      if (row.size() != matrix.size())
        return std::unexpected{Error::size_mismatch};
      auto table = AliasTable::make(row);
      if (!table && table.error() == Error::zero_total_weight) {
        std::vector<double> self_loop(matrix.size(), 0.0);
        self_loop[rows.size()] = 1.0;
        table = AliasTable::make(self_loop);
      }
      if (!table)
        return std::unexpected{table.error()};
      rows.push_back(*std::move(table));
    }
    return MarkovChain{std::move(rows), start};
  }

  [[nodiscard]] std::size_t state() const noexcept { return state_; }
  [[nodiscard]] std::size_t size() const noexcept { return rows_.size(); }
  [[nodiscard]] bool empty() const noexcept { return rows_.empty(); }

  [[nodiscard]] std::expected<void, Error>
  set_state(std::size_t state) noexcept {
    if (state >= rows_.size())
      return std::unexpected{Error::out_of_range};
    state_ = state;
    return {};
  }

  /// Moves to the next state and returns it. O(1).
  template <std::uniform_random_bit_generator G> std::size_t next(G &g) {
    if (rows_.empty())
      throw std::logic_error{"rnd::MarkovChain is empty (moved-from)"};
    return state_ = rows_[state_](g);
  }
  std::size_t next() { return next(global()); }

private:
  MarkovChain(std::vector<AliasTable> rows, std::size_t start) noexcept
      : rows_{std::move(rows)}, state_{start} {}
  std::vector<AliasTable> rows_;
  std::size_t state_ = 0;
};

/// Sparse Markov chain using adjacency lists + O(1) AliasTable per state.
/// Ideal for large graphs where most transition probabilities are zero.
class SparseMarkovChain {
public:
  using Edge = std::pair<std::size_t, double>; ///< {target_state, weight}

  SparseMarkovChain(const SparseMarkovChain &) = default;
  SparseMarkovChain &operator=(const SparseMarkovChain &) = default;
  SparseMarkovChain(SparseMarkovChain &&other) noexcept
      : rows_{std::move(other.rows_)},
        state_{std::exchange(other.state_, 0)} {}
  SparseMarkovChain &operator=(SparseMarkovChain &&other) noexcept {
    if (this != &other) {
      rows_ = std::move(other.rows_);
      state_ = std::exchange(other.state_, 0);
    }
    return *this;
  }

  [[nodiscard]] static std::expected<SparseMarkovChain, Error>
  make(const std::vector<std::vector<Edge>> &adjacency,
       std::size_t start = 0) {
    const std::size_t n = adjacency.size();
    if (n == 0)
      return std::unexpected{Error::empty_range};
    if (start >= n)
      return std::unexpected{Error::out_of_range};
    std::vector<Row> rows;
    rows.reserve(n);
    for (std::size_t from = 0; from < n; ++from) {
      std::vector<std::size_t> targets;
      std::vector<double> weights;
      targets.reserve(adjacency[from].size());
      weights.reserve(adjacency[from].size());
      for (const auto &[to, w] : adjacency[from]) {
        if (to >= n)
          return std::unexpected{Error::out_of_range};
        if (!detail::valid_weight(w))
          return std::unexpected{Error::invalid_weight};
        if (w > 0.0) {
          targets.push_back(to);
          weights.push_back(w);
        }
      }
      if (targets.empty()) {
        targets.push_back(from);
        weights.push_back(1.0);
      }
      auto table = AliasTable::make(weights);
      if (!table)
        return std::unexpected{table.error()};
      rows.push_back({std::move(targets), *std::move(table)});
    }
    return SparseMarkovChain{std::move(rows), start};
  }

  [[nodiscard]] std::size_t state() const noexcept { return state_; }
  [[nodiscard]] std::size_t size() const noexcept { return rows_.size(); }
  [[nodiscard]] bool empty() const noexcept { return rows_.empty(); }

  [[nodiscard]] std::expected<void, Error>
  set_state(std::size_t state) noexcept {
    if (state >= rows_.size())
      return std::unexpected{Error::out_of_range};
    state_ = state;
    return {};
  }

  template <std::uniform_random_bit_generator G> std::size_t next(G &g) {
    if (rows_.empty())
      throw std::logic_error{"rnd::SparseMarkovChain is empty (moved-from)"};
    const auto &row = rows_[state_];
    return state_ = row.targets[row.table(g)];
  }
  std::size_t next() { return next(global()); }

private:
  struct Row {
    std::vector<std::size_t> targets;
    AliasTable table;
  };
  SparseMarkovChain(std::vector<Row> rows, std::size_t start) noexcept
      : rows_{std::move(rows)}, state_{start} {}
  std::vector<Row> rows_;
  std::size_t state_ = 0;
};

// ------------------------------------------------- loot table, streak control
// --

/// Pseudo-random distribution (as used for critical hits in games): the chance
/// grows with every failure and resets on success. The long-run rate equals p,
/// but both lucky and unlucky streaks are much shorter than with independent
/// rolls.
class StreakChance {
public:
  /// p in [0.0001, 1].
  [[nodiscard]] static std::expected<StreakChance, Error> make(double p) {
    if (!(p >= 1e-4 && p <= 1.0))
      return std::unexpected{Error::out_of_range};
    if (p == 1.0)
      return StreakChance{1.0};
    // Analytical estimate from E[N] ≈ sqrt(pi / (2C)) - 0.5 for small p.
    const double inv = 1.0 / p + 0.5;
    const double est = (0.5 * std::numbers::pi) / detail::mul(inv, inv);
    double low = std::max(0.0, detail::mul(0.8, est));
    double high = std::min(p, detail::mul(1.25, est));
    double fl = rate(low), fh = rate(high);
    while (low > 0.0 && fl > p) {
      high = low;
      fh = fl;
      low = detail::mul(0.5, low);
      fl = rate(low);
    }
    while (high < p && fh < p) {
      low = high;
      fl = fh;
      high = std::min(p, detail::mul(1.5, high));
      fh = rate(high);
    }
    // Safeguarded secant + bisection: converges to full double precision in
    // ~5-8 iterations instead of 20-60.
    for (int i = 0; i < 60 && high - low > detail::mul(1e-15, high); ++i) {
      double next = 0.5 * (low + high);
      if (fh > fl && (i % 3) != 2) {
        const double sec =
            low + detail::mul(high - low, (p - fl) / (fh - fl));
        if (sec > low && sec < high)
          next = sec;
      }
      const double fn = rate(next);
      if (fn == p) {
        high = next;
        break;
      }
      if (fn > p) {
        high = next;
        fh = fn;
      } else {
        low = next;
        fl = fn;
      }
    }
    return StreakChance{high};
  }

  template <std::uniform_random_bit_generator G> [[nodiscard]] bool roll(G &g) {
    if (attempt_ != std::numeric_limits<std::uint32_t>::max())
      ++attempt_; // loaded saves
    const bool hit = detail::to_unit<double>(detail::draw_u64(g)) <
                     detail::mul(increment_, static_cast<double>(attempt_));
    if (hit)
      attempt_ = 0;
    return hit;
  }
  [[nodiscard]] bool roll() { return roll(global()); }

  /// Probability that the next roll() succeeds.
  [[nodiscard]] double chance() const noexcept {
    const std::uint64_t next_attempt =
        attempt_ == std::numeric_limits<std::uint32_t>::max()
            ? attempt_
            : std::uint64_t{attempt_} + 1;
    return std::min(1.0,
                    detail::mul(increment_, static_cast<double>(next_attempt)));
  }
  void reset() noexcept { attempt_ = 0; }

  [[nodiscard]] std::uint32_t failures() const noexcept {
    return attempt_;
  } ///< save this with the game
  void set_failures(std::uint32_t n) noexcept { attempt_ = n; }

private:
  explicit StreakChance(double increment) noexcept : increment_{increment} {}

  // The long-run success rate for a given increment: 1 / expected attempts.
  static double rate(double increment) noexcept {
    double alive = 1.0, expected = 0.0;
    for (std::uint32_t n = 1; alive > 1e-17; ++n) {
      expected +=
          alive; // E[attempts] = sum of P(still failing before attempt n)
      alive = detail::mul(
          alive,
          1.0 - std::min(1.0, detail::mul(increment, static_cast<double>(n))));
    }
    return 1.0 / expected;
  }

  double increment_;
  std::uint32_t attempt_ = 0;
};

} // namespace rnd

