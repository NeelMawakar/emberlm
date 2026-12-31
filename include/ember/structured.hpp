#pragma once
// Structured output: make every finished reply valid JSON for a schema.
//
// Pipeline: JSON Schema subset -> NFA over bytes (Thompson construction) -> DFA built lazily by the subset
// construction (Aho, Sethi, Ullman, "Compilers", ch. 3) -> per-state list of the vocabulary tokens whose bytes
// keep the automaton alive, found by walking a trie of the token bytes (the idea of Willard and Louf,
// "Efficient Guided Generation for Large Language Models", 2023, written here from the description) ->
// logits of every other token are set to -infinity before sampling.
//
// Supported schema keywords: type (object, array, string, integer, number, boolean, null), properties,
// required, additionalProperties (false only), items, minItems, maxItems, minLength, maxLength, enum, const,
// anyOf, and the annotations title, description and $schema. Anything else is rejected with a SchemaError,
// never silently ignored. Replies are compact JSON (no whitespace); properties come in the order the schema
// lists them, and properties not in the schema are never produced. The token list of every automaton state is cached
// and the cache has no size limit (about one entry per vocabulary token per state; long bounded strings mean many states). Strings may hold any valid UTF-8 and every
// JSON escape. minLength and maxLength count code points (an escape counts as one).

#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "ember/model.hpp"
#include "ember/sampler.hpp"

namespace ember {

struct SchemaError : std::invalid_argument { using std::invalid_argument::invalid_argument; };

// A parsed JSON value. Numbers keep their text, so nothing is lost to floating point.
struct JsonValue {
  enum class Type { Null, Bool, Number, String, Array, Object } type = Type::Null;
  bool boolean = false;
  std::string text;  // the number's text, or the string's decoded UTF-8 bytes
  std::vector<JsonValue> items;
  std::vector<std::pair<std::string, JsonValue>> members;  // in file order
  const JsonValue* find(std::string_view key) const;
};

// Strict RFC 8259 parser (nesting below 64 deep, no trailing text, duplicate property names refused). Throws std::invalid_argument.
JsonValue parse_json(std::string_view text);
std::string to_json(const JsonValue& v);  // compact form

// Compiled schema: a deterministic automaton over bytes, built on demand. Not thread-safe.
class Grammar {
 public:
  // Throws SchemaError for invalid JSON, unsupported keywords, bad bounds or a grammar over `max_nfa_states`.
  static Grammar from_schema(std::string_view schema_json, std::size_t max_nfa_states = 200000);
  Grammar(Grammar&&) noexcept;
  Grammar& operator=(Grammar&&) noexcept;
  ~Grammar();

  int start();                       // the state before any byte
  int step(int state, std::uint8_t byte);  // next state, or -1 if the byte can not continue any valid reply
  bool accepting(int state);         // the bytes so far are a complete valid reply
  bool complete(int state);          // accepting and nothing more can follow
  std::size_t min_to_accept(int state);  // fewest further bytes that make the reply valid
  std::size_t dfa_states() const;    // states built so far
  std::size_t nfa_states() const;

 private:
  struct Impl;
  explicit Grammar(std::unique_ptr<Impl> p);
  std::unique_ptr<Impl> impl_;
};

struct AllowedToken { std::int32_t token; int next_state; };

// For each automaton state, the tokens that may come next. `vocab[i]` holds the bytes of token i; `eos` (or -1)
// and tokens with empty bytes are never listed (eos is handled by the generator: allowed when accepting).
class TokenMasker {
 public:
  TokenMasker(Grammar& grammar, std::vector<std::string> vocab, std::int32_t eos = -1, bool cache = true);
  // Valid until the next call. Tokens are in increasing byte-trie order, not id order.
  const std::vector<AllowedToken>& allowed(int state);
  // The state after the token's bytes; throws std::logic_error if the grammar does not allow them.
  int advance(int state, std::int32_t token);
  Grammar& grammar() { return *g_; }
  std::int32_t eos() const { return eos_; }
  std::size_t vocab_size() const { return vocab_size_; }
  // True when every byte has a single-byte token, so a reply can always be finished one byte per token
  // and the generator can promise validity within a token budget.
  bool has_all_bytes() const { return all_bytes_; }
  std::size_t trie_nodes() const { return nodes_.size(); }
  struct Stats { std::size_t cache_hits = 0, cache_misses = 0, nodes_visited = 0; };
  const Stats& stats() const { return stats_; }

 private:
  struct Node { std::vector<std::pair<std::uint8_t, int>> next; std::vector<std::int32_t> tokens; };
  void walk(int node, int state, std::vector<AllowedToken>& out);
  Grammar* g_;
  std::int32_t eos_;
  std::size_t vocab_size_;
  bool cache_, all_bytes_ = false;
  std::vector<std::string> vocab_;
  std::vector<Node> nodes_;
  std::vector<std::unique_ptr<std::vector<AllowedToken>>> by_state_;
  std::vector<AllowedToken> scratch_;
  Stats stats_;
};

struct StructuredStats {
  std::size_t steps = 0;
  double mask_seconds = 0;     // building the allowed list and the masked logits
  double forward_seconds = 0;  // the model
};

struct StructuredResult {
  std::vector<std::int32_t> tokens;  // generated tokens, without the end token
  bool complete = false;             // the bytes form a complete valid reply
};

// Like generate(), but each token is chosen among those the grammar allows. If the masker has every single-byte
// token, tokens are only allowed while the reply can still be finished in the tokens that remain, so the result
// is complete whenever generation was not stopped by `on_token`. Throws std::invalid_argument (unless max_new is 0) if even the shortest
// valid reply does not fit in the tokens available (min(max_new, room left in the context)), or for the same bad
// arguments as generate(); std::logic_error if no token is allowed (only when the guarantee does not apply).
StructuredResult generate_structured(const Model& model, std::span<const std::int32_t> prompt, std::size_t max_new,
                                     Sampler& sampler, TokenMasker& masker,
                                     const std::function<bool(std::int32_t)>& on_token = nullptr,
                                     StructuredStats* stats = nullptr);

}  // namespace ember
