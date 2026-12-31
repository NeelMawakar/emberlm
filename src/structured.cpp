#include "ember/structured.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstring>
#include <deque>
#include <limits>
#include <set>

namespace ember {

// ---------------------------------------------------------------- JSON

const JsonValue* JsonValue::find(std::string_view key) const {
  for (const auto& m : members)
    if (m.first == key) return &m.second;
  return nullptr;
}

namespace {

constexpr int kMaxDepth = 64;

struct Parser {
  std::string_view s;
  std::size_t i = 0;

  [[noreturn]] void fail(const std::string& why) const {
    throw std::invalid_argument("invalid JSON at byte " + std::to_string(i) + ": " + why);
  }
  void ws() { while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r')) ++i; }
  bool eat(char c) { if (i < s.size() && s[i] == c) { ++i; return true; } return false; }
  void literal(std::string_view w) {
    if (s.substr(i, w.size()) != w) fail("bad literal");
    i += w.size();
  }
  static void utf8(std::string& out, std::uint32_t cp) {
    if (cp < 0x80) out += char(cp);
    else if (cp < 0x800) { out += char(0xC0 | (cp >> 6)); out += char(0x80 | (cp & 63)); }
    else if (cp < 0x10000) { out += char(0xE0 | (cp >> 12)); out += char(0x80 | ((cp >> 6) & 63)); out += char(0x80 | (cp & 63)); }
    else { out += char(0xF0 | (cp >> 18)); out += char(0x80 | ((cp >> 12) & 63)); out += char(0x80 | ((cp >> 6) & 63)); out += char(0x80 | (cp & 63)); }
  }
  std::uint32_t hex4() {
    if (i + 4 > s.size()) fail("short \\u escape");
    std::uint32_t v = 0;
    for (int k = 0; k < 4; ++k) {
      const char c = s[i++];
      v <<= 4;
      if (c >= '0' && c <= '9') v |= std::uint32_t(c - '0');
      else if (c >= 'a' && c <= 'f') v |= std::uint32_t(c - 'a' + 10);
      else if (c >= 'A' && c <= 'F') v |= std::uint32_t(c - 'A' + 10);
      else fail("bad hex digit");
    }
    return v;
  }
  std::string string() {
    std::string out;
    while (true) {
      if (i >= s.size()) fail("unterminated string");
      const unsigned char c = static_cast<unsigned char>(s[i++]);
      if (c == '"') return out;
      if (c < 0x20) fail("control character in string");
      if (c != '\\') { out += char(c); continue; }
      if (i >= s.size()) fail("unterminated escape");
      const char e = s[i++];
      switch (e) {
        case '"': case '\\': case '/': out += e; break;
        case 'b': out += '\b'; break;
        case 'f': out += '\f'; break;
        case 'n': out += '\n'; break;
        case 'r': out += '\r'; break;
        case 't': out += '\t'; break;
        case 'u': {
          std::uint32_t cp = hex4();
          if (cp >= 0xD800 && cp < 0xDC00) {
            if (!(i + 1 < s.size() && s[i] == '\\' && s[i + 1] == 'u')) fail("lone surrogate");
            i += 2;
            const std::uint32_t lo = hex4();
            if (lo < 0xDC00 || lo > 0xDFFF) fail("lone surrogate");
            cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
          } else if (cp >= 0xDC00 && cp <= 0xDFFF) {
            fail("lone surrogate");
          }
          utf8(out, cp);
          break;
        }
        default: fail("bad escape");
      }
    }
  }
  std::string number() {
    const std::size_t b = i;
    eat('-');
    if (eat('0')) {
    } else if (i < s.size() && s[i] >= '1' && s[i] <= '9') {
      while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i]))) ++i;
    } else fail("bad number");
    if (eat('.')) {
      const std::size_t d = i;
      while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i]))) ++i;
      if (i == d) fail("bad number");
    }
    if (i < s.size() && (s[i] == 'e' || s[i] == 'E')) {
      ++i;
      if (i < s.size() && (s[i] == '+' || s[i] == '-')) ++i;
      const std::size_t d = i;
      while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i]))) ++i;
      if (i == d) fail("bad number");
    }
    return std::string(s.substr(b, i - b));
  }
  JsonValue value(int depth) {
    if (depth >= kMaxDepth) fail("nesting too deep");
    ws();
    if (i >= s.size()) fail("unexpected end");
    JsonValue v;
    const char c = s[i];
    if (c == '{') {
      ++i;
      v.type = JsonValue::Type::Object;
      ws();
      if (eat('}')) return v;
      while (true) {
        ws();
        if (!eat('"')) fail("expected a property name");
        std::string k = string();
        ws();
        if (!eat(':')) fail("expected ':'");
        JsonValue m = value(depth + 1);
        if (v.find(k)) fail("duplicate property name");
        v.members.emplace_back(std::move(k), std::move(m));
        ws();
        if (eat(',')) continue;
        if (eat('}')) return v;
        fail("expected ',' or '}'");
      }
    }
    if (c == '[') {
      ++i;
      v.type = JsonValue::Type::Array;
      ws();
      if (eat(']')) return v;
      while (true) {
        v.items.push_back(value(depth + 1));
        ws();
        if (eat(',')) continue;
        if (eat(']')) return v;
        fail("expected ',' or ']'");
      }
    }
    if (c == '"') { ++i; v.type = JsonValue::Type::String; v.text = string(); return v; }
    if (c == 't') { literal("true"); v.type = JsonValue::Type::Bool; v.boolean = true; return v; }
    if (c == 'f') { literal("false"); v.type = JsonValue::Type::Bool; return v; }
    if (c == 'n') { literal("null"); return v; }
    v.type = JsonValue::Type::Number;
    v.text = number();
    return v;
  }
};

void write_string(std::string& out, const std::string& s) {
  static const char* hex = "0123456789abcdef";
  out += '"';
  for (unsigned char c : s) {
    if (c == '"') out += "\\\"";
    else if (c == '\\') out += "\\\\";
    else if (c == '\n') out += "\\n";
    else if (c == '\r') out += "\\r";
    else if (c == '\t') out += "\\t";
    else if (c == '\b') out += "\\b";
    else if (c == '\f') out += "\\f";
    else if (c < 0x20) { out += "\\u00"; out += hex[c >> 4]; out += hex[c & 15]; }
    else out += char(c);
  }
  out += '"';
}

void write(std::string& out, const JsonValue& v) {
  switch (v.type) {
    case JsonValue::Type::Null: out += "null"; break;
    case JsonValue::Type::Bool: out += v.boolean ? "true" : "false"; break;
    case JsonValue::Type::Number: out += v.text; break;
    case JsonValue::Type::String: write_string(out, v.text); break;
    case JsonValue::Type::Array:
      out += '[';
      for (std::size_t k = 0; k < v.items.size(); ++k) { if (k) out += ','; write(out, v.items[k]); }
      out += ']';
      break;
    case JsonValue::Type::Object:
      out += '{';
      for (std::size_t k = 0; k < v.members.size(); ++k) {
        if (k) out += ',';
        write_string(out, v.members[k].first);
        out += ':';
        write(out, v.members[k].second);
      }
      out += '}';
      break;
  }
}

}  // namespace

JsonValue parse_json(std::string_view text) {
  Parser p{text};
  JsonValue v = p.value(0);
  p.ws();
  if (p.i != text.size()) p.fail("text after the value");
  return v;
}

std::string to_json(const JsonValue& v) {
  std::string out;
  write(out, v);
  return out;
}

// ---------------------------------------------------------------- Grammar

namespace {
constexpr std::uint32_t kInf = std::numeric_limits<std::uint32_t>::max();
struct Frag { int in, out; };
}  // namespace

struct Grammar::Impl {
  struct Edge { std::uint8_t lo, hi; int to; };
  struct NState { std::vector<int> eps; std::vector<Edge> edges; };

  std::vector<NState> nfa;
  std::size_t max_states = 0;
  int nstart = 0, naccept = 0;
  std::vector<std::uint32_t> dist;  // fewest bytes from each NFA state to the accepting one

  // lazily built DFA
  std::vector<std::vector<int>> sets;
  std::map<std::vector<int>, int> ids;
  std::vector<std::int32_t> trans;  // sets.size() * 256; -2 not computed yet, -1 dead
  std::vector<std::uint8_t> acc, comp;
  std::vector<std::uint32_t> mind;
  std::vector<std::uint32_t> mark;
  std::uint32_t stamp = 0;

  // ---- NFA construction
  int ns() {
    if (nfa.size() >= max_states) throw SchemaError("schema compiles to too large a grammar (limit " + std::to_string(max_states) + " states)");
    nfa.emplace_back();
    return int(nfa.size()) - 1;
  }
  void eps(int a, int b) { nfa[std::size_t(a)].eps.push_back(b); }
  Frag range(std::uint8_t lo, std::uint8_t hi) {
    const int a = ns(), b = ns();
    nfa[std::size_t(a)].edges.push_back({lo, hi, b});
    return {a, b};
  }
  Frag empty() { const int a = ns(); return {a, a}; }
  Frag seq(const std::vector<Frag>& parts) {
    if (parts.empty()) return empty();
    for (std::size_t k = 0; k + 1 < parts.size(); ++k) eps(parts[k].out, parts[k + 1].in);
    return {parts.front().in, parts.back().out};
  }
  Frag lit(std::string_view s) {
    std::vector<Frag> p;
    for (unsigned char c : s) p.push_back(range(c, c));
    return seq(p);
  }
  Frag alt(const std::vector<Frag>& parts) {
    const int a = ns(), b = ns();
    for (const auto& f : parts) { eps(a, f.in); eps(f.out, b); }
    return {a, b};
  }
  Frag star(const std::function<Frag()>& make) {
    const int a = ns(), b = ns();
    const Frag f = make();
    eps(a, f.in); eps(f.out, f.in); eps(f.out, b); eps(a, b);
    return {a, b};
  }
  Frag opt(const Frag& f) {
    const int a = ns(), b = ns();
    eps(a, f.in); eps(f.out, b); eps(a, b);
    return {a, b};
  }
  // between `lo` and `hi` copies (hi < 0: no upper limit); linear in hi
  Frag repeat(const std::function<Frag()>& make, std::size_t lo, long hi) {
    std::vector<Frag> parts;
    for (std::size_t k = 0; k < lo; ++k) parts.push_back(make());
    if (hi < 0) {
      parts.push_back(star(make));
    } else if (std::size_t(hi) > lo) {
      const int first = ns(), fin = ns();
      int cur = first;
      for (std::size_t k = lo; k < std::size_t(hi); ++k) {
        const Frag f = make();
        eps(cur, f.in);
        eps(cur, fin);
        cur = f.out;
      }
      eps(cur, fin);
      parts.push_back({first, fin});
    }
    return seq(parts);
  }

  // ---- JSON pieces
  Frag digits_plus() {
    return seq({range('0', '9'), star([&] { return range('0', '9'); })});
  }
  Frag integer() {
    return seq({opt(lit("-")), alt({lit("0"), seq({range('1', '9'), star([&] { return range('0', '9'); })})})});
  }
  Frag number() {
    const Frag frac = opt(seq({lit("."), digits_plus()}));
    const Frag exp = opt(seq({alt({lit("e"), lit("E")}), opt(alt({lit("+"), lit("-")})), digits_plus()}));
    return seq({integer(), frac, exp});
  }
  // One element of a JSON string: a valid UTF-8 character (RFC 3629) or an escape.
  Frag string_char() {
    auto cont = [&] { return range(0x80, 0xBF); };
    std::vector<Frag> a;
    a.push_back(range(0x20, 0x21));
    a.push_back(range(0x23, 0x5B));
    a.push_back(range(0x5D, 0x7F));
    a.push_back(seq({range(0xC2, 0xDF), cont()}));
    a.push_back(seq({range(0xE0, 0xE0), range(0xA0, 0xBF), cont()}));
    a.push_back(seq({range(0xE1, 0xEC), cont(), cont()}));
    a.push_back(seq({range(0xED, 0xED), range(0x80, 0x9F), cont()}));
    a.push_back(seq({range(0xEE, 0xEF), cont(), cont()}));
    a.push_back(seq({range(0xF0, 0xF0), range(0x90, 0xBF), cont(), cont()}));
    a.push_back(seq({range(0xF1, 0xF3), cont(), cont(), cont()}));
    a.push_back(seq({range(0xF4, 0xF4), range(0x80, 0x8F), cont(), cont()}));
    auto hex = [&] { return alt({range('0', '9'), range('a', 'f'), range('A', 'F')}); };
    auto d = [&] { return alt({range('d', 'd'), range('D', 'D')}); };
    // \uXXXX, with surrogates only in valid pairs: a high surrogate (D800-DBFF) must be followed by a low one (DC00-DFFF)
    const Frag plain = alt({seq({alt({range('0', '9'), range('a', 'c'), range('A', 'C')}), hex(), hex(), hex()}),
                            seq({d(), range('0', '7'), hex(), hex()}),
                            seq({alt({range('e', 'f'), range('E', 'F')}), hex(), hex(), hex()})});
    const Frag pair = seq({d(), alt({range('8', '9'), range('a', 'b'), range('A', 'B')}), hex(), hex(), lit("\\u"), d(),
                           alt({range('c', 'f'), range('C', 'F')}), hex(), hex()});
    a.push_back(seq({lit("\\"), alt({range('"', '"'), range('\\', '\\'), range('/', '/'), range('b', 'b'), range('f', 'f'),
                                     range('n', 'n'), range('r', 'r'), range('t', 't'), seq({lit("u"), alt({plain, pair})})})}));
    return alt(a);
  }
  Frag literal(const JsonValue& v) { return lit(to_json(v)); }

  static std::size_t count_of(const JsonValue& schema, const char* key, std::size_t dflt, bool& present) {
    const JsonValue* v = schema.find(key);
    present = v != nullptr;
    if (!v) return dflt;
    if (v->type != JsonValue::Type::Number || v->text.find_first_not_of("0123456789") != std::string::npos || v->text.size() > 6)
      throw SchemaError(std::string(key) + " must be a small non-negative integer");
    return std::stoul(v->text);
  }

  static bool is_integer_text(const std::string& t) { return t.find_first_of(".eE") == std::string::npos; }
  static const char* type_of(const JsonValue& v) {
    switch (v.type) {
      case JsonValue::Type::Null: return "null";
      case JsonValue::Type::Bool: return "boolean";
      case JsonValue::Type::Number: return is_integer_text(v.text) ? "integer" : "number";
      case JsonValue::Type::String: return "string";
      case JsonValue::Type::Array: return "array";
      case JsonValue::Type::Object: return "object";
    }
    return "";
  }
  static bool matches_type(const JsonValue& v, const std::string& t) {
    const std::string have = type_of(v);
    return have == t || (t == "number" && have == "integer");
  }

  Frag compile(const JsonValue& sc, int depth) {
    if (depth > kMaxDepth) throw SchemaError("schema nested too deeply");
    if (sc.type != JsonValue::Type::Object) throw SchemaError("a schema must be a JSON object");
    static const std::set<std::string> known = {"type", "properties", "required", "additionalProperties", "items", "minItems", "maxItems",
                                                "minLength", "maxLength", "enum", "const", "anyOf", "title", "description", "$schema"};
    for (const auto& m : sc.members)
      if (!known.count(m.first)) throw SchemaError("unsupported schema keyword \"" + m.first + "\"");
    if (const JsonValue* ap = sc.find("additionalProperties"))
      if (!(ap->type == JsonValue::Type::Bool && !ap->boolean)) throw SchemaError("additionalProperties must be false when present");

    const JsonValue* type = sc.find("type");
    const JsonValue* en = sc.find("enum");
    const JsonValue* cn = sc.find("const");
    const JsonValue* any = sc.find("anyOf");
    if (type && type->type != JsonValue::Type::String) throw SchemaError("type must be a single type name");
    if (int(en != nullptr) + int(cn != nullptr) + int(any != nullptr) > 1) throw SchemaError("use only one of enum, const and anyOf");
    if (any && type) throw SchemaError("type next to anyOf is not supported");
    if (any || cn || en) {
      for (const auto& m : sc.members)
        if (m.first != "title" && m.first != "description" && m.first != "$schema" && m.first != "enum" && m.first != "const" &&
            m.first != "anyOf" && !(m.first == "type" && !any))
          throw SchemaError("keyword \"" + m.first + "\" can not be combined with enum, const or anyOf");
    }
    if (any) {
      if (any->type != JsonValue::Type::Array || any->items.empty()) throw SchemaError("anyOf must be a non-empty array");
      std::vector<Frag> alts;
      for (const auto& s : any->items) alts.push_back(compile(s, depth + 1));
      return alt(alts);
    }
    auto literal_ok = [&](const JsonValue& v) {
      if (type && !matches_type(v, type->text)) throw SchemaError("a " + std::string(type_of(v)) + " value is not of type " + type->text);
    };
    if (cn) { literal_ok(*cn); return literal(*cn); }
    if (en) {
      if (en->type != JsonValue::Type::Array || en->items.empty()) throw SchemaError("enum must be a non-empty array");
      std::vector<Frag> alts;
      for (const auto& v : en->items) { literal_ok(v); alts.push_back(literal(v)); }
      return alt(alts);
    }
    if (!type) throw SchemaError("a schema needs type, enum, const or anyOf");
    const std::string& t = type->text;
    auto only = [&](std::initializer_list<const char*> keys) {
      for (const char* k : keys)
        if (sc.find(k)) throw SchemaError(std::string("keyword ") + k + " does not apply to type " + t);
    };
    if (t == "null") { only({"properties", "required", "items", "minItems", "maxItems", "minLength", "maxLength", "additionalProperties"}); return lit("null"); }
    if (t == "boolean") { only({"properties", "required", "items", "minItems", "maxItems", "minLength", "maxLength", "additionalProperties"}); return alt({lit("true"), lit("false")}); }
    if (t == "integer") { only({"properties", "required", "items", "minItems", "maxItems", "minLength", "maxLength", "additionalProperties"}); return integer(); }
    if (t == "number") { only({"properties", "required", "items", "minItems", "maxItems", "minLength", "maxLength", "additionalProperties"}); return number(); }
    if (t == "string") {
      only({"properties", "required", "items", "minItems", "maxItems", "additionalProperties"});
      bool p1, p2;
      const std::size_t lo = count_of(sc, "minLength", 0, p1);
      const std::size_t hi = count_of(sc, "maxLength", 0, p2);
      if (p2 && hi < lo) throw SchemaError("maxLength is below minLength");
      Frag body = repeat([&] { return string_char(); }, lo, p2 ? long(hi) : -1);
      return seq({lit("\""), body, lit("\"")});
    }
    if (t == "array") {
      only({"properties", "required", "minLength", "maxLength", "additionalProperties"});
      const JsonValue* items = sc.find("items");
      if (!items) throw SchemaError("an array schema needs items");
      bool p1, p2;
      const std::size_t lo = count_of(sc, "minItems", 0, p1);
      const std::size_t hi = count_of(sc, "maxItems", 0, p2);
      if (p2 && hi < lo) throw SchemaError("maxItems is below minItems");
      auto item = [&] { return compile(*items, depth + 1); };
      if (p2 && hi == 0) return lit("[]");
      // item (, item){lo-1 .. hi-1}, or nothing at all when lo == 0
      auto more = [&] { return seq({lit(","), item()}); };
      Frag list = seq({item(), repeat(more, lo > 0 ? lo - 1 : 0, p2 ? long(hi) - 1 : -1)});
      Frag body = lo == 0 ? opt(list) : list;
      return seq({lit("["), body, lit("]")});
    }
    if (t == "object") {
      only({"items", "minItems", "maxItems", "minLength", "maxLength"});
      std::vector<std::pair<std::string, const JsonValue*>> props;
      if (const JsonValue* p = sc.find("properties")) {
        if (p->type != JsonValue::Type::Object) throw SchemaError("properties must be an object");
        for (const auto& m : p->members) props.emplace_back(m.first, &m.second);
      }
      std::set<std::string> required;
      if (const JsonValue* r = sc.find("required")) {
        if (r->type != JsonValue::Type::Array) throw SchemaError("required must be an array");
        for (const auto& v : r->items) {
          if (v.type != JsonValue::Type::String) throw SchemaError("required must list property names");
          bool found = false;
          for (const auto& pr : props) found |= pr.first == v.text;
          if (!found) throw SchemaError("required property \"" + v.text + "\" is not in properties");
          required.insert(v.text);
        }
      }
      {
        std::set<std::string> seen;
        for (const auto& pr : props)
          if (!seen.insert(pr.first).second) throw SchemaError("duplicate property \"" + pr.first + "\"");
      }
      const Frag open = lit("{"), close = lit("}");
      const int closing = ns();  // reached after the last property
      std::map<std::pair<std::size_t, bool>, int> memo;
      std::function<int(std::size_t, bool)> node = [&](std::size_t k, bool first) -> int {
        if (k == props.size()) return closing;
        auto it = memo.find({k, first});
        if (it != memo.end()) return it->second;
        const int s = ns();
        memo[{k, first}] = s;
        std::string key = first ? "" : ",";
        std::string name;
        write_string(name, props[k].first);
        key += name + ":";
        const Frag f = seq({lit(key), compile(*props[k].second, depth + 1)});
        eps(s, f.in);
        eps(f.out, node(k + 1, false));
        if (!required.count(props[k].first)) eps(s, node(k + 1, first));
        return s;
      };
      eps(open.out, node(0, true));
      eps(closing, close.in);
      return {open.in, close.out};
    }
    throw SchemaError("unsupported type \"" + t + "\"");
  }

  // ---- DFA
  void compute_dist() {
    // reverse breadth-first search from the accepting state: epsilon edges cost 0, byte edges cost 1 (0-1 BFS)
    std::vector<std::vector<std::pair<int, int>>> rev(nfa.size());
    for (std::size_t a = 0; a < nfa.size(); ++a) {
      for (int b : nfa[a].eps) rev[std::size_t(b)].push_back({int(a), 0});
      for (const auto& e : nfa[a].edges) rev[std::size_t(e.to)].push_back({int(a), 1});
    }
    dist.assign(nfa.size(), kInf);
    std::deque<int> q;
    dist[std::size_t(naccept)] = 0;
    q.push_back(naccept);
    while (!q.empty()) {
      const int u = q.front();
      q.pop_front();
      for (auto [v, w] : rev[std::size_t(u)]) {
        const std::uint32_t nd = dist[std::size_t(u)] + std::uint32_t(w);
        if (nd < dist[std::size_t(v)]) {
          dist[std::size_t(v)] = nd;
          if (w == 0) q.push_front(v); else q.push_back(v);
        }
      }
    }
  }
  void close_over(std::vector<int>& set) {
    ++stamp;
    std::vector<int> stack;
    for (int s : set) { mark[std::size_t(s)] = stamp; stack.push_back(s); }
    set.clear();
    while (!stack.empty()) {
      const int u = stack.back();
      stack.pop_back();
      set.push_back(u);
      for (int v : nfa[std::size_t(u)].eps)
        if (mark[std::size_t(v)] != stamp) { mark[std::size_t(v)] = stamp; stack.push_back(v); }
    }
    std::sort(set.begin(), set.end());
  }
  int intern(std::vector<int>&& set) {
    auto it = ids.find(set);
    if (it != ids.end()) return it->second;
    const int id = int(sets.size());
    bool a = false, c = true;
    std::uint32_t m = kInf;
    for (int s : set) {
      if (s == naccept) a = true;
      if (!nfa[std::size_t(s)].edges.empty()) c = false;
      m = std::min(m, dist[std::size_t(s)]);
    }
    acc.push_back(a);
    comp.push_back(a && c);
    mind.push_back(m);
    ids.emplace(set, id);
    sets.push_back(std::move(set));
    trans.resize(sets.size() * 256, -2);
    return id;
  }
};

Grammar::Grammar(std::unique_ptr<Impl> p) : impl_(std::move(p)) {}
Grammar::Grammar(Grammar&&) noexcept = default;
Grammar& Grammar::operator=(Grammar&&) noexcept = default;
Grammar::~Grammar() = default;

Grammar Grammar::from_schema(std::string_view schema_json, std::size_t max_nfa_states) {
  JsonValue schema;
  try {
    schema = parse_json(schema_json);
  } catch (const std::invalid_argument& e) {
    throw SchemaError(std::string("the schema is not valid JSON: ") + e.what());
  }
  auto impl = std::make_unique<Impl>();
  impl->max_states = max_nfa_states;
  const Frag f = impl->compile(schema, 0);
  impl->nstart = f.in;
  impl->naccept = f.out;
  impl->compute_dist();
  impl->mark.assign(impl->nfa.size(), 0);
  if (impl->dist[std::size_t(impl->nstart)] == kInf) throw SchemaError("the schema accepts no value");
  return Grammar(std::move(impl));
}

int Grammar::start() {
  if (impl_->sets.empty()) {
    std::vector<int> s{impl_->nstart};
    impl_->close_over(s);
    impl_->intern(std::move(s));
  }
  return 0;
}

int Grammar::step(int state, std::uint8_t byte) {
  Impl& g = *impl_;
  if (state < 0 || std::size_t(state) >= g.sets.size()) throw std::invalid_argument("bad grammar state");
  std::int32_t& slot = g.trans[std::size_t(state) * 256 + byte];
  if (slot != -2) return slot;
  std::vector<int> next;
  for (int s : g.sets[std::size_t(state)])
    for (const auto& e : g.nfa[std::size_t(s)].edges)
      if (e.lo <= byte && byte <= e.hi) next.push_back(e.to);
  int result = -1;
  if (!next.empty()) {
    g.close_over(next);
    result = g.intern(std::move(next));  // may grow `trans`, so `slot` is not used after this
  }
  g.trans[std::size_t(state) * 256 + byte] = result;
  return result;
}

bool Grammar::accepting(int s) { return impl_->acc.at(std::size_t(s)) != 0; }
bool Grammar::complete(int s) { return impl_->comp.at(std::size_t(s)) != 0; }
std::size_t Grammar::min_to_accept(int s) {
  const std::uint32_t m = impl_->mind.at(std::size_t(s));
  return m == kInf ? std::numeric_limits<std::size_t>::max() : m;
}
std::size_t Grammar::dfa_states() const { return impl_->sets.size(); }
std::size_t Grammar::nfa_states() const { return impl_->nfa.size(); }

// ---------------------------------------------------------------- TokenMasker

TokenMasker::TokenMasker(Grammar& grammar, std::vector<std::string> vocab, std::int32_t eos, bool cache)
    : g_(&grammar), eos_(eos), vocab_size_(vocab.size()), cache_(cache) {
  nodes_.emplace_back();
  bool have[256] = {};
  vocab_ = vocab;
  for (std::size_t id = 0; id < vocab.size(); ++id) {
    if (std::int64_t(id) == eos || vocab[id].empty()) continue;
    if (vocab[id].size() > 4096) throw std::invalid_argument("a token longer than 4096 bytes is not supported");
    if (vocab[id].size() == 1) have[static_cast<unsigned char>(vocab[id][0])] = true;
    int cur = 0;
    for (unsigned char b : vocab[id]) {
      auto& next = nodes_[std::size_t(cur)].next;
      auto it = std::find_if(next.begin(), next.end(), [&](const auto& p) { return p.first == b; });
      if (it == next.end()) {
        nodes_.emplace_back();
        const int n = int(nodes_.size()) - 1;
        nodes_[std::size_t(cur)].next.emplace_back(b, n);  // `next` may have moved with the push above
        cur = n;
      } else {
        cur = it->second;
      }
    }
    nodes_[std::size_t(cur)].tokens.push_back(std::int32_t(id));
  }
  all_bytes_ = std::all_of(std::begin(have), std::end(have), [](bool b) { return b; });
}

void TokenMasker::walk(int node, int state, std::vector<AllowedToken>& out) {
  for (const auto& [b, child] : nodes_[std::size_t(node)].next) {
    ++stats_.nodes_visited;
    const int ns = g_->step(state, b);
    if (ns < 0) continue;
    for (std::int32_t t : nodes_[std::size_t(child)].tokens) out.push_back({t, ns});
    walk(child, ns, out);
  }
}

const std::vector<AllowedToken>& TokenMasker::allowed(int state) {
  if (cache_) {
    if (by_state_.size() <= std::size_t(state)) by_state_.resize(std::size_t(state) + 1);
    if (by_state_[std::size_t(state)]) { ++stats_.cache_hits; return *by_state_[std::size_t(state)]; }
    ++stats_.cache_misses;
    auto v = std::make_unique<std::vector<AllowedToken>>();
    walk(0, state, *v);
    by_state_[std::size_t(state)] = std::move(v);
    return *by_state_[std::size_t(state)];
  }
  ++stats_.cache_misses;
  scratch_.clear();
  walk(0, state, scratch_);
  return scratch_;
}

int TokenMasker::advance(int state, std::int32_t token) {
  if (token < 0 || std::size_t(token) >= vocab_.size()) throw std::invalid_argument("token id out of range");
  for (unsigned char b : vocab_[std::size_t(token)]) {
    state = g_->step(state, b);
    if (state < 0) throw std::logic_error("token does not fit the grammar");
  }
  return state;
}

// ---------------------------------------------------------------- generation

StructuredResult generate_structured(const Model& model, std::span<const std::int32_t> prompt, std::size_t max_new, Sampler& sampler,
                                     TokenMasker& masker, const std::function<bool(std::int32_t)>& on_token, StructuredStats* stats) {
  using Clock = std::chrono::steady_clock;
  const Config& cfg = model.config();
  if (prompt.empty() || prompt.size() > cfg.max_seq) throw std::invalid_argument("prompt length must be in 1..max_seq");
  for (auto id : prompt)
    if (id < 0 || static_cast<std::size_t>(id) >= cfg.vocab) throw std::invalid_argument("token id out of range");
  if (masker.vocab_size() != cfg.vocab) throw std::invalid_argument("the masker's vocabulary and the model's differ in size");
  Grammar& g = masker.grammar();
  KVCache kv(cfg);
  StructuredResult res;
  int state = g.start();
  if (max_new == 0) { res.complete = g.accepting(state); return res; }
  const std::size_t room = cfg.max_seq - prompt.size() + 1;  // tokens that can be produced before the cache is full
  const std::size_t limit = std::min(max_new, room);
  const bool guaranteed = masker.has_all_bytes();
  if (guaranteed && g.min_to_accept(state) > limit)
    throw std::invalid_argument("the shortest valid reply needs " + std::to_string(g.min_to_accept(state)) + " tokens but only " +
                                std::to_string(limit) + " are available");
  const float neg_inf = -std::numeric_limits<float>::infinity();
  std::vector<float> masked(cfg.vocab);

  auto t0 = Clock::now();
  Tensor logits = model.forward(prompt, kv);
  if (stats) stats->forward_seconds += std::chrono::duration<double>(Clock::now() - t0).count();
  while (true) {
    t0 = Clock::now();
    const float* row = logits.data() + (logits.dim(0) - 1) * cfg.vocab;
    std::fill(masked.begin(), masked.end(), neg_inf);
    const std::size_t remaining = limit - res.tokens.size() - 1;  // tokens that may follow this one
    bool any = false;
    for (const AllowedToken& a : masker.allowed(state)) {
      if (guaranteed && g.min_to_accept(a.next_state) > remaining) continue;
      masked[std::size_t(a.token)] = row[a.token];
      any = true;
    }
    if (g.accepting(state) && masker.eos() >= 0 && std::size_t(masker.eos()) < cfg.vocab) {
      masked[std::size_t(masker.eos())] = row[masker.eos()];
      any = true;
    }
    if (!any) {
      if (g.accepting(state)) break;
      throw std::logic_error("no token continues the reply");
    }
    if (stats) { stats->mask_seconds += std::chrono::duration<double>(Clock::now() - t0).count(); ++stats->steps; }
    const std::int32_t tok = sampler.sample(masked);
    if (tok == masker.eos()) break;
    res.tokens.push_back(tok);
    state = masker.advance(state, tok);
    if ((on_token && !on_token(tok)) || res.tokens.size() >= limit || g.complete(state)) break;
    t0 = Clock::now();
    const std::int32_t one[1] = {tok};
    logits = model.forward(one, kv);
    if (stats) stats->forward_seconds += std::chrono::duration<double>(Clock::now() - t0).count();
  }
  res.complete = g.accepting(state);
  return res;
}

}  // namespace ember
