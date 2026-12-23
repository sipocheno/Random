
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

/// A validated dice expression "[N]dM[!][(kh|kl)[K]][(+|-)X]". Only parse() and
/// the _dice literal create one, so rolling it cannot fail.
class DiceSpec {
public:
  [[nodiscard]] static constexpr std::expected<DiceSpec, Error>
  parse(std::string_view text) noexcept {
    std::size_t p = 0;
    const auto skip_ws = [&] {
      while (p != text.size() && (text[p] == ' ' || text[p] == '\t'))
        ++p;
    };
    // Consumes `c` (case-insensitive for letters) if it is next.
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
    if (const auto r = read(d.sides_); !r)
      return std::unexpected{r.error()};

    d.exploding_ = eat('!');

    const bool keeping = eat('k');
    if (keeping) {
      // "kh" and "kl" are single tokens: no blanks inside.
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
    }

    skip_ws();
    if (p != text.size()) {
      const char sign = text[p++];
      if (sign != '+' && sign != '-')
        return std::unexpected{Error::parse_error};
      std::uint32_t amount = 0;
      if (const auto r = read(amount); !r)
        return std::unexpected{r.error()};
      d.modifier_ = sign == '-' ? -std::int64_t{amount} : std::int64_t{amount};
      skip_ws();
      if (p != text.size())
        return std::unexpected{Error::parse_error};
    }
    if (d.count_ == 0 || d.sides_ == 0 || d.count_ > 1'000'000)
      return std::unexpected{Error::out_of_range};
    if (d.exploding_ && d.sides_ == 1)
      return std::unexpected{Error::out_of_range};
    if (keeping && (d.keep_ == 0 || d.keep_ > d.count_))
      return std::unexpected{Error::out_of_range};
    if (d.keep_ == d.count_) { // keeping every die: the same as no k at all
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
  [[nodiscard]] constexpr std::int64_t modifier() const noexcept {
    return modifier_;
  }

  /// Canonical dice notation string (round-trips through DiceSpec::parse()).
  [[nodiscard]] std::string to_string() const {
    std::string out = std::format("{}d{}", count_, sides_);
    if (exploding_)
      out += '!';
    if (keep_ != 0)
      out += std::format("{}{}", highest_ ? "kh" : "kl", keep_);
    if (modifier_ != 0)
      out += std::format("{:+}", modifier_);
    return out;
  }

  friend constexpr bool operator==(const DiceSpec &a,
                                   const DiceSpec &b) noexcept {
    return a.modifier_ == b.modifier_ && a.count_ == b.count_ &&
           a.sides_ == b.sides_ && a.keep_ == b.keep_ &&
           a.highest_ == b.highest_ && a.exploding_ == b.exploding_;
  }

private:
  constexpr DiceSpec() = default;
  std::int64_t modifier_ = 0;
  std::uint32_t count_ = 1;
  std::uint32_t sides_ = 0;
  std::uint32_t keep_ = 0;
  bool highest_ = true;
  bool exploding_ = false;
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

/// std::format("{}", "4d6kh3+2"_dice)
template <>
struct std::formatter<rnd::DiceSpec> : std::formatter<std::string_view> {
  template <class Context>
  auto format(const rnd::DiceSpec &spec, Context &ctx) const {
    return std::formatter<std::string_view>::format(spec.to_string(), ctx);
  }
};


