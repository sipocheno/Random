
export module Random:dice;

import std;
import :core;

#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(_MSC_VER)
#pragma fp_contract(off)
#endif

export namespace rnd {
// --------------------------------------------------------------------- dice --

/// A validated dice expression:
///   "[N]d(M|F)[!][(kh|kl|dh|dl)[K]][(r|ro)[<=X]][>=T][(+|-)X]"
/// Supports programmatic creation via make(), compile-time parsing via parse()
/// and ""_dice, Fudge/Fate dice (dF), drop highest/lowest (dh/dl), reroll
/// (r/ro), and success counting (>=T).
class DiceSpec {
public:
  static constexpr std::uint32_t max_count = 1'000'000;
  static constexpr std::int64_t max_modifier = 1'000'000'000;
  static constexpr std::uint32_t default_max_explosions = 100;

  /// Programmatic constructor with the same invariants as parse().
  [[nodiscard]] static constexpr std::expected<DiceSpec, Error>
  make(std::uint32_t count, std::uint32_t sides, std::int64_t modifier = 0,
       std::uint32_t keep = 0, bool keep_highest = true, bool exploding = false,
       std::uint32_t max_explosions = default_max_explosions,
       bool fudge = false, bool reroll = false, bool reroll_once = false,
       std::uint32_t reroll_max = 0, bool count_successes = false,
       std::int64_t success_threshold = 0) noexcept {
    if (count == 0 || count > max_count)
      return std::unexpected{Error::out_of_range};
    if (fudge) {
      sides = 3;
      if (exploding || reroll)
        return std::unexpected{Error::out_of_range};
    } else if (sides == 0) {
      return std::unexpected{Error::out_of_range};
    }
    if (exploding && sides == 1)
      return std::unexpected{Error::out_of_range};
    if (keep > count)
      return std::unexpected{Error::out_of_range};
    if (keep == count) {
      keep = 0;
      keep_highest = true;
    }
    if (reroll && (reroll_max == 0 || reroll_max >= sides))
      return std::unexpected{Error::out_of_range};
    if (count_successes && exploding) {
      // Allowed: exploding dice can still count successes.
    }
    DiceSpec d;
    d.modifier_ = modifier;
    d.count_ = count;
    d.sides_ = sides;
    d.keep_ = keep;
    d.highest_ = keep_highest;
    d.exploding_ = exploding;
    d.max_explosions_ = max_explosions;
    d.fudge_ = fudge;
    d.reroll_ = reroll;
    d.reroll_once_ = reroll_once;
    d.reroll_max_ = reroll ? reroll_max : 0;
    d.count_successes_ = count_successes;
    d.success_threshold_ = count_successes ? success_threshold : 0;
    return d;
  }

  [[nodiscard]] static constexpr std::expected<DiceSpec, Error>
  parse(std::string_view text) noexcept {
    std::size_t p = 0;
    const auto skip_ws = [&] {
      while (p != text.size() && (text[p] == ' ' || text[p] == '\t'))
        ++p;
    };
    const auto eat = [&](char c) {
      skip_ws();
      const bool letter = c >= 'a' && c <= 'z';
      if (p == text.size() ||
          (text[p] != c && !(letter && text[p] == c - 'a' + 'A')))
        return false;
      ++p;
      return true;
    };
    const auto digit_next = [&] {
      skip_ws();
      return p != text.size() && text[p] >= '0' && text[p] <= '9';
    };
    const auto read = [&](std::uint32_t &out) -> std::expected<void, Error> {
      if (!digit_next())
        return std::unexpected{Error::parse_error};
      std::uint64_t value = 0;
      while (p != text.size() && text[p] >= '0' && text[p] <= '9') {
        value = value * 10 + static_cast<std::uint64_t>(text[p++] - '0');
        if (value > std::numeric_limits<std::uint32_t>::max())
          return std::unexpected{Error::out_of_range};
      }
      out = static_cast<std::uint32_t>(value);
      return {};
    };

    DiceSpec d;
    if (digit_next()) {
      if (const auto r = read(d.count_); !r)
        return std::unexpected{r.error()};
    }
    if (!eat('d'))
      return std::unexpected{Error::parse_error};
    if (eat('f')) {
      d.fudge_ = true;
      d.sides_ = 3;
    } else if (const auto r = read(d.sides_); !r) {
      return std::unexpected{r.error()};
    }

    d.exploding_ = eat('!');

    // Reroll: r[<=X], r<X, rX, ro[<=X], ro<X, roX
    if (eat('r')) {
      d.reroll_ = true;
      if (p < text.size() && (text[p] == 'o' || text[p] == 'O')) {
        d.reroll_once_ = true;
        ++p;
      }
      d.reroll_max_ = 1;
      skip_ws();
      if (p < text.size() && text[p] == '<') {
        ++p;
        bool inclusive = false;
        if (p < text.size() && text[p] == '=') {
          inclusive = true;
          ++p;
        }
        std::uint32_t val = 0;
        if (const auto r = read(val); !r)
          return std::unexpected{r.error()};
        if (inclusive) {
          d.reroll_max_ = val;
        } else {
          if (val <= 1)
            return std::unexpected{Error::out_of_range};
          d.reroll_max_ = val - 1;
        }
      } else if (digit_next()) {
        if (const auto r = read(d.reroll_max_); !r)
          return std::unexpected{r.error()};
      }
    }

    // Keep (kh/kl) or Drop (dh/dl)
    bool keeping = false;
    bool dropping = false;
    std::uint32_t drop_count = 0;
    bool drop_highest = false;
    if (eat('k')) {
      keeping = true;
      const char side = p < text.size() ? text[p] : '\0';
      if (side != 'h' && side != 'H' && side != 'l' && side != 'L')
        return std::unexpected{Error::parse_error};
      d.highest_ = side == 'h' || side == 'H';
      ++p;
      d.keep_ = 1;
      if (digit_next()) {
        if (const auto r = read(d.keep_); !r)
          return std::unexpected{r.error()};
      }
    } else if (eat('d')) {
      dropping = true;
      const char side = p < text.size() ? text[p] : '\0';
      if (side != 'h' && side != 'H' && side != 'l' && side != 'L')
        return std::unexpected{Error::parse_error};
      drop_highest = side == 'h' || side == 'H';
      ++p;
      drop_count = 1;
      if (digit_next()) {
        if (const auto r = read(drop_count); !r)
          return std::unexpected{r.error()};
      }
    }

    // Success counting: >=T or >T
    skip_ws();
    if (p < text.size() && text[p] == '>') {
      ++p;
      bool inclusive = false;
      if (p < text.size() && text[p] == '=') {
        inclusive = true;
        ++p;
      }
      std::uint32_t val = 0;
      if (const auto r = read(val); !r)
        return std::unexpected{r.error()};
      d.count_successes_ = true;
      d.success_threshold_ =
          inclusive ? std::int64_t{val} : std::int64_t{val} + 1;
    }

    skip_ws();
    if (p != text.size()) {
      const char sign = text[p++];
      if (sign != '+' && sign != '-')
        return std::unexpected{Error::parse_error};
      std::uint32_t amount = 0;
      if (const auto r = read(amount); !r)
        return std::unexpected{r.error()};
      if (std::int64_t{amount} > max_modifier)
        return std::unexpected{Error::out_of_range};
      d.modifier_ = sign == '-' ? -std::int64_t{amount} : std::int64_t{amount};
      skip_ws();
      if (p != text.size())
        return std::unexpected{Error::parse_error};
    }

    if (d.count_ == 0 || d.sides_ == 0 || d.count_ > max_count)
      return std::unexpected{Error::out_of_range};
    if (d.fudge_ && (d.exploding_ || d.reroll_))
      return std::unexpected{Error::out_of_range};
    if (d.exploding_ && d.sides_ == 1)
      return std::unexpected{Error::out_of_range};
    if (d.reroll_ && (d.reroll_max_ == 0 || d.reroll_max_ >= d.sides_))
      return std::unexpected{Error::out_of_range};
    if (keeping && (d.keep_ == 0 || d.keep_ > d.count_))
      return std::unexpected{Error::out_of_range};
    if (dropping) {
      if (drop_count == 0 || drop_count >= d.count_)
        return std::unexpected{Error::out_of_range};
      d.keep_ = d.count_ - drop_count;
      d.highest_ = !drop_highest;
    }
    if (d.keep_ == d.count_) {
      d.keep_ = 0;
      d.highest_ = true;
    }
    return d;
  }

  [[nodiscard]] constexpr std::uint32_t count() const noexcept {
    return count_;
  }
  [[nodiscard]] constexpr std::uint32_t sides() const noexcept {
    return sides_;
  }
  [[nodiscard]] constexpr std::uint32_t keep() const noexcept {
    return keep_;
  } ///< 0: keep all
  [[nodiscard]] constexpr bool keep_highest() const noexcept {
    return highest_;
  }
  [[nodiscard]] constexpr bool exploding() const noexcept { return exploding_; }
  [[nodiscard]] constexpr std::uint32_t max_explosions() const noexcept {
    return max_explosions_;
  }
  [[nodiscard]] constexpr bool fudge() const noexcept { return fudge_; }
  [[nodiscard]] constexpr bool reroll() const noexcept { return reroll_; }
  [[nodiscard]] constexpr bool reroll_once() const noexcept {
    return reroll_once_;
  }
  [[nodiscard]] constexpr std::uint32_t reroll_max() const noexcept {
    return reroll_max_;
  }
  [[nodiscard]] constexpr bool count_successes() const noexcept {
    return count_successes_;
  }
  [[nodiscard]] constexpr std::int64_t success_threshold() const noexcept {
    return success_threshold_;
  }
  [[nodiscard]] constexpr std::int64_t modifier() const noexcept {
    return modifier_;
  }

  /// Writes canonical dice notation into `out` without heap allocation.
  /// Returns the number of characters written, or 0 if `out` is too small.
  [[nodiscard]] constexpr std::size_t write(std::span<char> out) const noexcept {
    std::size_t pos = 0;
    const auto put_char = [&](char c) constexpr noexcept -> bool {
      if (pos >= out.size())
        return false;
      out[pos++] = c;
      return true;
    };
    const auto put_u64 = [&](std::uint64_t v) constexpr noexcept -> bool {
      char buf[20]{};
      std::size_t n = 0;
      do {
        buf[n++] = static_cast<char>('0' + (v % 10));
        v /= 10;
      } while (v != 0);
      while (n > 0)
        if (!put_char(buf[--n]))
          return false;
      return true;
    };
    if (!put_u64(count_) || !put_char('d'))
      return 0;
    if (fudge_) {
      if (!put_char('F'))
        return 0;
    } else if (!put_u64(sides_)) {
      return 0;
    }
    if (exploding_ && !put_char('!'))
      return 0;
    if (reroll_) {
      if (!put_char('r'))
        return 0;
      if (reroll_once_ && !put_char('o'))
        return 0;
      if (reroll_max_ > 1) {
        if (!put_char('<') || !put_char('=') || !put_u64(reroll_max_))
          return 0;
      }
    }
    if (keep_ != 0) {
      if (!put_char('k') || !put_char(highest_ ? 'h' : 'l') || !put_u64(keep_))
        return 0;
    }
    if (count_successes_) {
      if (!put_char('>') || !put_char('='))
        return 0;
      if (success_threshold_ < 0) {
        if (!put_char('-') ||
            !put_u64(std::uint64_t{0} -
                     static_cast<std::uint64_t>(success_threshold_)))
          return 0;
      } else if (!put_u64(static_cast<std::uint64_t>(success_threshold_))) {
        return 0;
      }
    }
    if (modifier_ != 0) {
      if (modifier_ < 0) {
        if (!put_char('-') ||
            !put_u64(std::uint64_t{0} - static_cast<std::uint64_t>(modifier_)))
          return 0;
      } else {
        if (!put_char('+') || !put_u64(static_cast<std::uint64_t>(modifier_)))
          return 0;
      }
    }
    return pos;
  }

  /// Canonical dice notation string (constexpr, round-trips through parse()).
  [[nodiscard]] constexpr std::string to_string() const {
    std::array<char, 128> buf{};
    const std::size_t n = write(buf);
    return std::string(buf.data(), n);
  }

  friend constexpr bool operator==(const DiceSpec &a,
                                   const DiceSpec &b) noexcept {
    return a.modifier_ == b.modifier_ && a.count_ == b.count_ &&
           a.sides_ == b.sides_ && a.keep_ == b.keep_ &&
           a.highest_ == b.highest_ && a.exploding_ == b.exploding_ &&
           a.max_explosions_ == b.max_explosions_ && a.fudge_ == b.fudge_ &&
           a.reroll_ == b.reroll_ && a.reroll_once_ == b.reroll_once_ &&
           a.reroll_max_ == b.reroll_max_ &&
           a.count_successes_ == b.count_successes_ &&
           a.success_threshold_ == b.success_threshold_;
  }

#if defined(_MSC_VER)
  // Work around MSVC C2248 on private defaulted ctor inside imported constexpr
  // DiceSpec::parse() / make().
  constexpr DiceSpec() = default;
private:
#else
private:
  constexpr DiceSpec() = default;
#endif
  std::int64_t modifier_ = 0;
  std::int64_t success_threshold_ = 0;
  std::uint32_t count_ = 1;
  std::uint32_t sides_ = 0;
  std::uint32_t keep_ = 0;
  std::uint32_t max_explosions_ = default_max_explosions;
  std::uint32_t reroll_max_ = 0;
  bool highest_ = true;
  bool exploding_ = false;
  bool fudge_ = false;
  bool reroll_ = false;
  bool reroll_once_ = false;
  bool count_successes_ = false;
};

/// "4d6kh3+2"_dice is parsed at compile time; a typo is a compilation error.
inline namespace literals {
[[nodiscard]] consteval DiceSpec operator""_dice(const char *text,
                                                 std::size_t length) {
  const auto result = DiceSpec::parse(std::string_view{text, length});
  if (!result)
    throw "invalid dice literal";
  return *result;
}
} // namespace literals

} // namespace rnd

/// std::format("{}", "4d6kh3+2"_dice) (zero heap allocation)
template <>
struct std::formatter<rnd::DiceSpec> : std::formatter<std::string_view> {
  template <class Context>
  auto format(const rnd::DiceSpec &spec, Context &ctx) const {
    std::array<char, 128> buf{};
    const std::size_t n = spec.write(buf);
    return std::formatter<std::string_view>::format(
        std::string_view{buf.data(), n}, ctx);
  }
};

/// std::unordered_map<rnd::DiceSpec, T>
template <> struct std::hash<rnd::DiceSpec> {
  constexpr std::size_t operator()(const rnd::DiceSpec &d) const noexcept {
    auto mix = [](std::uint64_t h, std::uint64_t v) constexpr noexcept {
      h ^= v + 0x9E37'79B9'7F4A'7C15ull + (h << 6) + (h >> 2);
      return h;
    };
    std::uint64_t h = mix(0, d.count());
    h = mix(h, d.sides());
    h = mix(h, d.keep());
    h = mix(h, static_cast<std::uint64_t>(d.modifier()));
    h = mix(h, d.max_explosions());
    h = mix(h, d.reroll_max());
    h = mix(h, static_cast<std::uint64_t>(d.success_threshold()));
    const std::uint64_t flags =
        (d.keep_highest() ? 1u : 0u) | (d.exploding() ? 2u : 0u) |
        (d.fudge() ? 4u : 0u) | (d.reroll() ? 8u : 0u) |
        (d.reroll_once() ? 16u : 0u) | (d.count_successes() ? 32u : 0u);
    h = mix(h, flags);
    if constexpr (sizeof(std::size_t) < sizeof(std::uint64_t))
      return static_cast<std::size_t>(h ^ (h >> 32));
    else
      return static_cast<std::size_t>(h);
  }
};


