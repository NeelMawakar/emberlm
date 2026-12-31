#include <catch2/catch_test_macros.hpp>
#include <algorithm>
#include <cmath>
#include <random>
#include <set>

#include "ember/generate.hpp"
#include "ember/structured.hpp"
#include "ember/tokenizer.hpp"
#include "random_model.hpp"

using namespace ember;

namespace {

// ---- an independent checker: does this JSON value fit this schema? (written without the grammar)
std::size_t code_points(const std::string& s) {
  std::size_t n = 0;
  for (unsigned char c : s) n += (c & 0xC0) != 0x80;
  return n;
}

bool fits(const JsonValue& sc, const JsonValue& v) {
  using T = JsonValue::Type;
  if (const JsonValue* a = sc.find("anyOf")) {
    for (const auto& s : a->items) if (fits(s, v)) return true;
    return false;
  }
  if (const JsonValue* c = sc.find("const")) return to_json(*c) == to_json(v);
  if (const JsonValue* e = sc.find("enum")) {
    for (const auto& x : e->items) if (to_json(x) == to_json(v)) return true;
    return false;
  }
  const std::string t = sc.find("type")->text;
  auto num = [&](bool integer) {
    if (v.type != T::Number) return false;
    return !integer || v.text.find_first_of(".eE") == std::string::npos;
  };
  if (t == "null") return v.type == T::Null;
  if (t == "boolean") return v.type == T::Bool;
  if (t == "integer") return num(true);
  if (t == "number") return num(false);
  if (t == "string") {
    if (v.type != T::String) return false;
    const std::size_t n = code_points(v.text);
    if (const JsonValue* m = sc.find("minLength")) if (n < std::stoul(m->text)) return false;
    if (const JsonValue* m = sc.find("maxLength")) if (n > std::stoul(m->text)) return false;
    return true;
  }
  if (t == "array") {
    if (v.type != T::Array) return false;
    if (const JsonValue* m = sc.find("minItems")) if (v.items.size() < std::stoul(m->text)) return false;
    if (const JsonValue* m = sc.find("maxItems")) if (v.items.size() > std::stoul(m->text)) return false;
    for (const auto& x : v.items) if (!fits(*sc.find("items"), x)) return false;
    return true;
  }
  if (t == "object") {
    if (v.type != T::Object) return false;
    std::vector<std::pair<std::string, const JsonValue*>> props;
    if (const JsonValue* p = sc.find("properties")) for (const auto& m : p->members) props.emplace_back(m.first, &m.second);
    std::set<std::string> req;
    if (const JsonValue* r = sc.find("required")) for (const auto& x : r->items) req.insert(x.text);
    std::size_t at = 0;  // members must come in the schema's order
    std::set<std::string> seen;
    for (const auto& [k, val] : v.members) {
      while (at < props.size() && props[at].first != k) ++at;
      if (at == props.size() || !seen.insert(k).second) return false;
      if (!fits(*props[at].second, val)) return false;
      ++at;
    }
    for (const auto& r : req) if (!seen.count(r)) return false;
    return true;
  }
  return false;
}

bool valid_utf8(const std::string& s) {
  std::size_t i = 0;
  while (i < s.size()) {
    const unsigned char c = static_cast<unsigned char>(s[i]);
    const int n = c < 0x80 ? 0 : (c >= 0xC2 && c <= 0xDF) ? 1 : (c >= 0xE0 && c <= 0xEF) ? 2 : (c >= 0xF0 && c <= 0xF4) ? 3 : -1;
    if (n < 0 || i + std::size_t(n) >= s.size() + (n == 0 ? 1 : 0)) return false;
    std::uint32_t cp = n == 0 ? c : n == 1 ? (c & 0x1Fu) : n == 2 ? (c & 0x0Fu) : (c & 0x07u);
    for (int k = 1; k <= n; ++k) {
      const unsigned char d = static_cast<unsigned char>(s[i + std::size_t(k)]);
      if ((d & 0xC0) != 0x80) return false;
      cp = (cp << 6) | (d & 0x3Fu);
    }
    if ((n == 2 && cp < 0x800) || (n == 3 && (cp < 0x10000 || cp > 0x10FFFF)) || (cp >= 0xD800 && cp <= 0xDFFF)) return false;
    i += std::size_t(n) + 1;
  }
  return true;
}

// The full oracle: valid UTF-8, no whitespace outside strings, parses, and fits the schema.
bool oracle(const JsonValue& schema, const std::string& text) {
  if (!valid_utf8(text)) return false;
  bool in = false, esc = false;
  for (char c : text) {
    if (in) { if (esc) esc = false; else if (c == '\\') esc = true; else if (c == '"') in = false; }
    else if (c == '"') in = true;
    else if (c == ' ' || c == '\n' || c == '\t' || c == '\r') return false;
  }
  JsonValue v;
  try { v = parse_json(text); } catch (const std::invalid_argument&) { return false; }
  return fits(schema, v);
}

bool accepts(Grammar& g, const std::string& text) {
  int s = g.start();
  for (unsigned char b : text) { s = g.step(s, b); if (s < 0) return false; }
  return g.accepting(s);
}

// ---- a random valid value for a schema, rendered with random escapes
std::string render(const JsonValue& sc, std::mt19937& r) {
  auto pick = [&](std::size_t n) { return std::size_t(r() % n); };
  if (const JsonValue* a = sc.find("anyOf")) return render(a->items[pick(a->items.size())], r);
  if (const JsonValue* c = sc.find("const")) return to_json(*c);
  if (const JsonValue* e = sc.find("enum")) return to_json(e->items[pick(e->items.size())]);
  const std::string t = sc.find("type")->text;
  if (t == "null") return "null";
  if (t == "boolean") return pick(2) ? "true" : "false";
  if (t == "integer" || t == "number") {
    std::string s = pick(3) == 0 ? "-" : "";
    s += pick(4) == 0 ? "0" : std::to_string(1 + pick(9)) + std::to_string(pick(1000));
    if (t == "number" && pick(2)) s += "." + std::to_string(pick(100)) + (pick(2) ? "0" : "");
    if (t == "number" && pick(3) == 0) s += std::string(pick(2) ? "e" : "E") + (pick(2) ? "+" : "-") + std::to_string(pick(30));
    return s;
  }
  if (t == "string") {
    std::size_t lo = 0, hi = 6;
    if (const JsonValue* m = sc.find("minLength")) lo = std::stoul(m->text);
    if (const JsonValue* m = sc.find("maxLength")) hi = std::stoul(m->text);
    const std::size_t n = lo + pick(hi - lo + 1);
    static const char* chars[] = {"a", "Z", " ", "~", "\\n", "\\\"", "\\\\", "\\/", "\\u00e9", "\xC3\xA9", "\xE2\x82\xAC", "\xF0\x9F\x98\x80", "\\ud83d\\ude00"};
    std::string s = "\"";
    for (std::size_t k = 0; k < n; ++k) s += chars[pick(13)];
    return s + "\"";
  }
  if (t == "array") {
    std::size_t lo = 0, hi = 4;
    if (const JsonValue* m = sc.find("minItems")) lo = std::stoul(m->text);
    if (const JsonValue* m = sc.find("maxItems")) hi = std::stoul(m->text);
    const std::size_t n = lo + pick(hi - lo + 1);
    std::string s = "[";
    for (std::size_t k = 0; k < n; ++k) s += (k ? "," : "") + render(*sc.find("items"), r);
    return s + "]";
  }
  std::string s = "{";
  bool first = true;
  std::set<std::string> req;
  if (const JsonValue* rq = sc.find("required")) for (const auto& x : rq->items) req.insert(x.text);
  if (const JsonValue* p = sc.find("properties"))
    for (const auto& m : p->members) {
      if (!req.count(m.first) && pick(2)) continue;
      s += (first ? "" : ",") + to_json(JsonValue{JsonValue::Type::String, false, m.first, {}, {}}) + ":" + render(m.second, r);
      first = false;
    }
  return s + "}";
}

const char* kSchemas[] = {
    R"({"type":"integer"})",
    R"({"type":"number"})",
    R"({"type":"boolean"})",
    R"({"type":"null"})",
    R"({"type":"string"})",
    R"({"type":"string","minLength":2,"maxLength":4})",
    R"({"enum":["red","green",3,null,{"a":[1,2]}]})",
    R"({"const":"x\"y"})",
    R"({"type":"array","items":{"type":"integer"}})",
    R"({"type":"array","items":{"type":"boolean"},"minItems":2,"maxItems":3})",
    R"({"type":"array","items":{"type":"null"},"maxItems":0})",
    R"({"type":"object"})",
    R"({"type":"object","properties":{"id":{"type":"integer"},"name":{"type":"string","maxLength":5},"tags":{"type":"array","items":{"enum":["a","b"]},"maxItems":2},"ok":{"type":"boolean"}},"required":["id","name"]})",
    R"({"type":"object","properties":{"a":{"type":"integer"},"b":{"type":"integer"},"c":{"type":"integer"}}})",
    R"({"anyOf":[{"type":"integer"},{"type":"string","maxLength":2},{"type":"object","properties":{"k":{"type":"null"}},"required":["k"]}]})",
};

JsonValue schema_of(const char* s) { return parse_json(s); }

}  // namespace

TEST_CASE("the JSON parser accepts exactly RFC 8259 values") {
  for (const char* ok : {"0", "-0", "1.5e+10", "\"\\u00e9\\ud83d\\ude00\"", "[]", "{}", " [1, {\"a\" : null}] ", "true", "\"\\/\""})
    CHECK_NOTHROW(parse_json(ok));
  for (const char* bad : {"", "01", "1.", ".5", "+1", "-", "1e", "\"a", "\"\\x\"", "\"\\ud800\"", "\"\\udc00\"", "\"\\ud800\\u0041\"",
                          "[1,]", "{\"a\":1,}", "{a:1}", "[1 2]", "tru", "nul", "1 2", "\"\t\"", "'a'", "[", "{\"a\"}"})
    CHECK_THROWS_AS(parse_json(bad), std::invalid_argument);
  CHECK_THROWS_AS(parse_json(std::string(70, '[') + std::string(70, ']')), std::invalid_argument);  // too deep
  CHECK_THROWS_AS(parse_json(std::string(65, '[') + std::string(65, ']')), std::invalid_argument);
  CHECK_NOTHROW(parse_json(std::string(63, '[') + std::string(63, ']')));
  CHECK_NOTHROW(parse_json(std::string(60, '[') + std::string(60, ']')));
  const auto v = parse_json("\"\\u00e9\\ud83d\\ude00\"");
  CHECK(v.text == "\xC3\xA9\xF0\x9F\x98\x80");
  CHECK(to_json(parse_json(" {\"a\" : [1 , 2.50 ,\"x\\ny\"]} ")) == "{\"a\":[1,2.50,\"x\\ny\"]}");
}

TEST_CASE("schemas outside the subset are rejected, not ignored") {
  for (const char* bad : {R"({"type":"string","pattern":"a+"})", R"({"$ref":"#/x"})", R"({"oneOf":[{"type":"null"}]})", R"({"type":"integer","minimum":0})",
                          R"({"type":"object","additionalProperties":true})", R"({"type":["string","null"]})", R"({"type":"array"})",
                          R"({"type":"string","minLength":3,"maxLength":2})", R"({"type":"array","items":{"type":"null"},"minItems":3,"maxItems":2})",
                          R"({"type":"object","properties":{"a":{"type":"null"}},"required":["b"]})", R"({"type":"integer","properties":{}})",
                          R"({"type":"string","enum":[1]})", R"({"enum":[]})", R"({"anyOf":[]})", R"({"type":"wat"})", R"({})", R"([])",
                          R"({"type":"string","minLength":-1})", R"({"type":"string","maxLength":1.5})", R"({"type":"integer","const":"a"})",
                          R"({"enum":[1],"const":1})", "not json", R"({"enum":["a"],"minLength":5})", R"({"anyOf":[{"type":"null"}],"minItems":3})",
                          R"({"type":"string","type":"null"})"})
    CHECK_THROWS_AS(Grammar::from_schema(bad), SchemaError);
  CHECK_NOTHROW(Grammar::from_schema(R"({"type":"object","title":"t","description":"d","$schema":"x","additionalProperties":false})"));
  // a huge bound is refused rather than allocating without limit
  CHECK_THROWS_AS(Grammar::from_schema(R"({"type":"array","items":{"type":"string","maxLength":1000},"maxItems":1000})"), SchemaError);
  CHECK_THROWS_AS(Grammar::from_schema(R"({"type":"integer"})", 5), SchemaError);
}

TEST_CASE("the grammar accepts what the schema allows and nothing else (hand-picked cases)") {
  auto yes = [](const char* schema, std::initializer_list<const char*> ok, std::initializer_list<const char*> no) {
    auto g = Grammar::from_schema(schema);
    for (auto s : ok) { INFO(schema << " should accept " << s); CHECK(accepts(g, s)); }
    for (auto s : no) { INFO(schema << " should reject " << s); CHECK_FALSE(accepts(g, s)); }
  };
  yes(R"({"type":"integer"})", {"0", "-0", "7", "-12", "1234567890123"}, {"", "-", "01", "1.0", "1e3", "+1", " 1", "1 ", "a"});
  yes(R"({"type":"number"})", {"0", "-1.5", "2e10", "2E-3", "0.25e+7"}, {"1.", ".5", "1e", "1e+", "--1", "00"});
  yes(R"({"type":"boolean"})", {"true", "false"}, {"True", "tru", "truee", "null"});
  yes(R"({"type":"string"})", {"\"\"", "\"abc\"", "\"\\n\\u00e9\"", "\"\xC3\xA9\"", "\"\xF0\x9F\x98\x80\"", "\"\\ud83d\\ude00\""},
      {"\"", "\"a", "\"\n\"", "\"\\x\"", "\"\\ud800\"", "\"\\udc00\"", "\"\\ud83d\\u0041\"", "\"\xC0\x80\"", "\"\xED\xA0\x80\"", "\"\xF4\x90\x80\x80\"", "\"\xC3\"", "'a'"});
  yes(R"({"type":"string","minLength":2,"maxLength":3})", {"\"ab\"", "\"abc\"", "\"\\n\\n\"", "\"\xC3\xA9\xC3\xA9\""}, {"\"\"", "\"a\"", "\"abcd\""});
  yes(R"({"enum":["a",1,null]})", {"\"a\"", "1", "null"}, {"\"b\"", "2", "11", "nul"});
  yes(R"({"type":"array","items":{"type":"integer"},"minItems":1,"maxItems":2})", {"[1]", "[1,2]", "[-3,0]"}, {"[]", "[1,2,3]", "[1,]", "[,1]", "[1, 2]", "[1"});
  yes(R"({"type":"array","items":{"type":"integer"}})", {"[]", "[1]", "[1,2,3,4,5,6,7,8,9,10,11]"}, {"[,]", "[1,,2]"});
  yes(R"({"type":"object","properties":{"a":{"type":"integer"},"b":{"type":"boolean"}},"required":["a"]})",
      {"{\"a\":1}", "{\"a\":1,\"b\":true}"}, {"{}", "{\"b\":true}", "{\"b\":true,\"a\":1}", "{\"a\":1,}", "{\"a\":1,\"b\":true,\"c\":1}", "{\"a\":1 }", "{\"a\": 1}", "{\"a\":1,\"a\":1}"});
  yes(R"({"type":"object","properties":{"a":{"type":"integer"},"b":{"type":"integer"},"c":{"type":"integer"}}})",
      {"{}", "{\"a\":1}", "{\"b\":1}", "{\"c\":1}", "{\"a\":1,\"c\":2}", "{\"b\":1,\"c\":2}", "{\"a\":1,\"b\":2,\"c\":3}"}, {"{,}", "{,\"a\":1}", "{\"c\":1,\"a\":1}", "{\"a\":1,\"a\":2}"});
  yes(R"({"anyOf":[{"type":"integer"},{"type":"null"}]})", {"3", "null"}, {"\"3\"", "nul"});
  yes(R"({"type":"object"})", {"{}"}, {"{\"a\":1}"});
}

TEST_CASE("the grammar agrees with an independent checker on valid and damaged text") {
  std::mt19937 r(7);
  for (const char* text : kSchemas) {
    INFO(text);
    const JsonValue schema = schema_of(text);
    Grammar g = Grammar::from_schema(text);
    for (int it = 0; it < 150; ++it) {
      const std::string good = render(schema, r);
      REQUIRE(oracle(schema, good));  // the generator and the checker agree with each other
      REQUIRE(accepts(g, good));
      for (int k = 0; k < 6; ++k) {  // damage one byte in a random way; the two judges must still agree
        std::string bad = good;
        const std::size_t at = r() % (bad.size() + 1);
        switch (r() % 4) {
          case 0: if (at < bad.size()) bad.erase(at, 1); break;
          case 1: bad.insert(at, 1, "{}[],:\"\\ 0-.e+tfnu9a\xC3\x80"[r() % 22]); break;
          case 2: if (at < bad.size()) bad[at] = char(r()); break;
          default: bad.resize(at); break;
        }
        INFO("text " << bad);
        CHECK(accepts(g, bad) == oracle(schema, bad));
      }
    }
  }
}

TEST_CASE("min_to_accept is the length of the shortest completion") {
  for (const char* text : kSchemas) {
    INFO(text);
    Grammar g = Grammar::from_schema(text);
    // breadth-first search over the automaton for the shortest accepted byte string
    std::vector<int> frontier{g.start()};
    std::set<int> seen{g.start()};
    std::size_t depth = 0;
    std::size_t found = std::size_t(-1);
    while (found == std::size_t(-1) && !frontier.empty() && depth < 200) {
      for (int s : frontier) if (g.accepting(s)) found = depth;
      if (found != std::size_t(-1)) break;
      std::vector<int> nxt;
      for (int s : frontier)
        for (int b = 0; b < 256; ++b) { const int t = g.step(s, std::uint8_t(b)); if (t >= 0 && seen.insert(t).second) nxt.push_back(t); }
      frontier = nxt;
      ++depth;
    }
    CHECK(g.min_to_accept(g.start()) == found);
    // and it goes down by at most one with each byte, to zero exactly at accepting states
    for (int s : seen) { CHECK((g.min_to_accept(s) == 0) == g.accepting(s)); }
  }
  Grammar o = Grammar::from_schema(R"({"type":"object","properties":{"a":{"type":"integer"}},"required":["a"]})");
  CHECK(o.min_to_accept(o.start()) == 7);  // {"a":0}
}

namespace {
// A byte tokenizer plus merges that make tokens span JSON structure.
Tokenizer json_tokenizer() {
  std::vector<Tokenizer::Merge> m;
  auto add = [&](std::uint32_t a, std::uint32_t b) { m.emplace_back(a, b); return std::uint32_t(255 + m.size()); };
  add('"', ':');                      // 256 ":
  add(',', '"');                      // 257 ,"
  const auto tr = add('t', 'r');      // 258
  const auto tru = add(tr, 'u');      // 259
  add(tru, 'e');                      // 260 true
  const auto nu = add('n', 'u');      // 261
  const auto nul = add(nu, 'l');      // 262
  add(nul, 'l');                      // 263 null
  add('{', '"');                      // 264
  add('"', '}');                      // 265
  add('1', '0');                      // 266
  add('"', ',');                      // 267
  add('a', 'b');                      // 268
  add('\\', 'u');                     // 269
  add(0xC3, 0xA9);                    // 270 e-acute
  return Tokenizer::from_merges(m);
}

std::vector<std::string> vocab_of(const Tokenizer& t, bool with_eos) {
  std::vector<std::string> v;
  for (std::size_t i = 0; i < t.vocab_size(); ++i) v.push_back(t.token_bytes(std::int32_t(i)));
  if (with_eos) v.push_back("");
  return v;
}

Model model_for(std::size_t vocab, unsigned seed) {
  Dims d;
  d.vocab = vocab;
  d.max_seq = 160;
  return write_and_load(make_file(d, make_weights(d, seed)), "structured" + std::to_string(seed));
}
}  // namespace

TEST_CASE("the token list for a state is exactly the tokens whose bytes the automaton accepts") {
  const Tokenizer tok = json_tokenizer();
  const auto vocab = vocab_of(tok, true);
  std::mt19937 r(3);
  for (const char* text : kSchemas) {
    INFO(text);
    const JsonValue schema = schema_of(text);
    Grammar g = Grammar::from_schema(text);
    Grammar g2 = Grammar::from_schema(text);
    TokenMasker cached(g, vocab, std::int32_t(vocab.size() - 1), true);
    TokenMasker plain(g2, vocab, std::int32_t(vocab.size() - 1), false);
    CHECK(cached.has_all_bytes());
    for (int it = 0; it < 12; ++it) {
      // walk a prefix of a valid reply, so the states are the interesting ones
      const std::string full = render(schema, r);
      const std::string prefix = full.substr(0, r() % (full.size() + 1));
      int s = g.start(), s2 = g2.start();
      for (unsigned char b : prefix) { s = g.step(s, b); s2 = g2.step(s2, b); }
      REQUIRE(s >= 0);
      std::set<std::int32_t> want;
      for (std::size_t id = 0; id + 1 < vocab.size(); ++id) {  // the last id is the end token
        int t = s;
        for (unsigned char b : vocab[id]) { t = g.step(t, b); if (t < 0) break; }
        if (t >= 0) want.insert(std::int32_t(id));
      }
      std::set<std::int32_t> got, got_plain;
      for (const auto& a : cached.allowed(s)) {
        CHECK(got.insert(a.token).second);  // no duplicates
        CHECK(a.next_state == cached.advance(s, a.token));
      }
      for (const auto& a : plain.allowed(s2)) got_plain.insert(a.token);
      CHECK(got == want);
      CHECK(got_plain == want);
    }
    CHECK(cached.stats().cache_misses > 0);
  }
}

TEST_CASE("the cache answers repeated states without walking the trie again") {
  const Tokenizer tok = json_tokenizer();
  Grammar g = Grammar::from_schema(R"({"type":"array","items":{"type":"integer"}})");
  TokenMasker m(g, vocab_of(tok, false));
  const int s = g.step(g.start(), '[');
  const auto first = m.allowed(s);
  const auto visited = m.stats().nodes_visited;
  CHECK(visited > 0);
  CHECK(m.allowed(s).size() == first.size());
  CHECK(m.stats().nodes_visited == visited);
  CHECK(m.stats().cache_hits == 1);
  // the walk prunes: far fewer trie nodes than the whole trie when few tokens fit
  CHECK(visited < m.trie_nodes());
}

namespace {
bool is_valid_reply(const JsonValue& schema, const Tokenizer& tok, const std::vector<std::int32_t>& ids) {
  std::string text;
  for (auto id : ids) text += tok.token_bytes(id);
  return oracle(schema, text);
}
}  // namespace

TEST_CASE("every finished reply is valid, for random models, sampling settings and token budgets") {
  const Tokenizer tok = json_tokenizer();
  for (bool with_eos : {false, true}) {
    const auto vocab = vocab_of(tok, with_eos);
    const std::int32_t eos = with_eos ? std::int32_t(vocab.size() - 1) : -1;
    const Model model = model_for(vocab.size(), 11);
    std::size_t runs = 0;
    for (const char* text : kSchemas) {
      INFO(text);
      const JsonValue schema = schema_of(text);
      Grammar g = Grammar::from_schema(text);
      TokenMasker masker(g, vocab, eos);
      const std::size_t shortest = g.min_to_accept(g.start());
      for (unsigned seed = 0; seed < 12; ++seed) {
        SamplerConfig sc;
        sc.temperature = seed % 3 == 0 ? 0.0f : (seed % 3 == 1 ? 1.0f : 3.0f);  // 3.0: nearly uniform, many odd choices
        sc.top_p = seed % 2 ? 0.9f : 1.0f;
        sc.seed = seed;
        Sampler sampler(sc);
        const std::vector<std::int32_t> prompt = {std::int32_t(seed % 5 + 1), 7, 9};
        const std::size_t budget = shortest + (seed % 4) * 5 + (seed % 5 == 0 ? 0 : 20);  // some runs have no slack at all
        const auto res = generate_structured(model, prompt, budget, sampler, masker);
        ++runs;
        INFO("seed " << seed << " budget " << budget << " eos " << with_eos);
        CHECK(res.tokens.size() <= budget);
        CHECK(res.complete);
        CHECK(is_valid_reply(schema, tok, res.tokens));
        for (auto t : res.tokens) CHECK(t != eos);
      }
    }
    CHECK(runs == 12 * (sizeof(kSchemas) / sizeof(kSchemas[0])));
  }
}

TEST_CASE("greedy structured output is the model's own best allowed token at every step") {
  const Tokenizer tok = json_tokenizer();
  const auto vocab = vocab_of(tok, true);
  const std::int32_t eos = std::int32_t(vocab.size() - 1);
  const Model model = model_for(vocab.size(), 21);
  const char* text = R"({"type":"object","properties":{"id":{"type":"integer"},"ok":{"type":"boolean"}},"required":["id","ok"]})";
  Grammar g = Grammar::from_schema(text);
  TokenMasker masker(g, vocab, eos);
  Sampler sampler(SamplerConfig{});
  const std::vector<std::int32_t> prompt = {3, 4, 5};
  const auto res = generate_structured(model, prompt, 150, sampler, masker);
  REQUIRE(res.complete);
  // replay with no cache: at each position the chosen token must be the argmax over allowed tokens
  std::vector<std::int32_t> seq = prompt;
  int state = g.start();
  const std::size_t V = model.config().vocab;
  for (auto chosen : res.tokens) {
    const auto logits = model.forward(seq);
    const float* row = logits.data() + (seq.size() - 1) * V;
    std::set<std::int32_t> ok;
    for (const auto& a : masker.allowed(state)) ok.insert(a.token);
    if (g.accepting(state)) ok.insert(eos);
    std::int32_t best = -1;
    for (auto t : ok) if (best < 0 || row[t] > row[best]) best = t;
    CHECK(chosen == best);
    seq.push_back(chosen);
    state = masker.advance(state, chosen);
  }
}

TEST_CASE("budget and argument errors") {
  const Tokenizer tok = json_tokenizer();
  const auto vocab = vocab_of(tok, false);
  const Model model = model_for(vocab.size(), 5);
  Grammar g = Grammar::from_schema(R"({"type":"object","properties":{"a":{"type":"integer"}},"required":["a"]})");
  TokenMasker masker(g, vocab);
  Sampler s(SamplerConfig{});
  const std::vector<std::int32_t> prompt = {1, 2};
  CHECK_THROWS_AS(generate_structured(model, prompt, 6, s, masker), std::invalid_argument);  // needs 7 bytes
  CHECK(generate_structured(model, prompt, 7, s, masker).complete);
  CHECK_THROWS_AS(generate_structured(model, {}, 10, s, masker), std::invalid_argument);
  const std::vector<std::int32_t> bad = {-1};
  CHECK_THROWS_AS(generate_structured(model, bad, 10, s, masker), std::invalid_argument);
  // a masker built for another vocabulary
  TokenMasker other(g, std::vector<std::string>(vocab.begin(), vocab.begin() + 260));
  CHECK_THROWS_AS(generate_structured(model, prompt, 10, s, other), std::invalid_argument);
  // the context is the limit, not max_new: room is max_seq - prompt + 1 = 160 - 2 + 1
  Grammar big = Grammar::from_schema(R"({"type":"array","items":{"type":"integer"},"minItems":100})");
  TokenMasker bm(big, vocab);
  CHECK_THROWS_AS(generate_structured(model, prompt, 100000, s, bm), std::invalid_argument);  // 199 bytes needed, 159 fit
  // stopping early through on_token leaves an incomplete reply and says so
  std::size_t n = 0;
  const auto cut = generate_structured(model, prompt, 100, s, masker, [&](std::int32_t) { return ++n < 3; });
  CHECK(cut.tokens.size() == 3);
  CHECK_FALSE(cut.complete);
}

TEST_CASE("without every single-byte token the budget guarantee is not claimed") {
  std::vector<std::string> v;
  for (int b = 0; b < 256; ++b) if (b != 'a') v.push_back(std::string(1, char(b)));  // no token for 'a'
  Grammar g = Grammar::from_schema(R"({"type":"string"})");
  TokenMasker m(g, v);
  CHECK_FALSE(m.has_all_bytes());
  const Model model = model_for(v.size(), 9);
  Sampler s(SamplerConfig{});
  const std::vector<std::int32_t> prompt = {1, 2};
  // the shortest reply is two quotes; with one token allowed, the guarantee does not apply, so nothing is refused up front
  const auto res = generate_structured(model, prompt, 1, s, m);
  CHECK(res.tokens.size() == 1);
  CHECK_FALSE(res.complete);
}
