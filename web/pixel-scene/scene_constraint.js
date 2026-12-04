// scene_constraint.js -- vocab- and grammar-constrained decoding for the SPEC v3 scene-graph format.
// Mirror of experiments/scene_graph/constrained.py (keep in sync). ES module, zero dependencies, runs in the browser worker and in Node.
//
// A character-level state machine over the grammar is walked jointly with a trie of the tokenizer's token strings, so every token
// (merged / multi-token spellings included, e.g. " aqu" + "arium") is allowed iff all its characters keep the machine alive.
// Masks are computed lazily per machine state and cached; the token tables are built once per tokenizer (see buildTables).
//
//   const tables = buildTables({ tokenizerJson, vocabWords });          // tokenizerJson = parsed tokenizer.json of the bundle
//   const proc = new SceneConstraint(tables, promptLength);             // one per generate() call; callable (input_ids, logits)
//   await model.generate({ ...inputs, do_sample: false, logits_processor: [proc] });
//   // or: const { text } = await generateConstrained(model, tokenizer, messages, tables, { maxNewTokens })
//
// v4 also has a word-level lookahead decoder (generateLookahead, mirror of constrained_v4.generate): when the greedy token would start a caption/layer word
// that is still an incomplete vocab prefix (shack|le, lot|ion), a width<=4 beam over whole-word completions picks the vocab word the model scores highest
// (sum token logprob + logP(word ends)) instead of committing to the first token. General rule, no word lists. v3 decoding is unchanged.
//
// Two grammars, selected by `buildTables({..., spec})` / `new Tables(..., spec)` (planner.json field "spec"): 'v3' (default, unchanged) and 'v4'.
//   v4 = v3 plus: `obj ... [<size>] ~<anim>` (anim REQUIRED, one of ANIMS), `layer far: <words> ~<shape>` (shape REQUIRED on far, forbidden on
//   every other role), relation set RELATIONS_V4 (no right_of / in_front_of, adds `faces`, obj -> obj only), `rel X on far` via the declared far role.
//
// Grammar (v3): first line `setting: <1-3 words> | time: <closed set> | weather: <closed set>` or the single line `none`;
//   `layer <unused role>: <1-3 vocab words>` (before the first obj); `obj <id>: <1-5 vocab words>[ x2..x9] [<size>]` (id [a-z][a-z0-9_]{0,11}, unique,
//   not a relation word / none / declared layer role; <= 8 objs); `rel <declared id> <relation> <declared id | layer role (on/in/above/under/near)>`
//   with no self / duplicate rels, only after objs; EOS only after >= 1 complete obj line (or after `none`; v4 also after >= 1 layer line: landscape-only scene).

export const TIMES = ['day', 'night', 'dawn', 'dusk'];
export const WEATHERS = ['clear', 'rain', 'snow', 'fog', 'storm'];
export const ROLES = ['sky', 'far', 'water', 'ground', 'wall', 'floor'];
export const RELATIONS = ['on', 'in', 'hang', 'under', 'above', 'next_to', 'left_of', 'right_of', 'behind', 'in_front_of', 'near', 'hold', 'ride'];
export const SIZES = ['tiny', 'small', 'medium', 'large', 'huge'];
export const ANIMS = ['none', 'breathe', 'sway', 'bob', 'flicker', 'patrol'];
export const SHAPES = ['jagged', 'rolling', 'blocky', 'spiky', 'flat'];
export const RELATIONS_V4 = ['on', 'in', 'hang', 'under', 'above', 'next_to', 'left_of', 'behind', 'near', 'hold', 'ride', 'faces'];
export const isV4Spec = (s) => /^\s*(spec\s*)?v4\b/i.test(String(s ?? ''));
const LAYER_REL_SET = new Set(['on', 'in', 'above', 'under', 'near']);
const MAX_OBJS = 8, CAP_MAX = 5, LAY_MAX = 3, SET_MAX_WORDS = 3, ID_MAX = 12;
const LETTERS = new Set('abcdefghijklmnopqrstuvwxyz');
const IDREST = new Set('abcdefghijklmnopqrstuvwxyz0123456789_');
const SETREST = new Set("abcdefghijklmnopqrstuvwxyz'-");
const DIGITS29 = new Set('23456789');
const LIT = { hdr_time: '| time: ', hdr_wea: ' | weather: ', cnt: ' [', colon: ': ', layer_colon: ': ', tilde: ' ~' };
const REL_SET = new Set([...RELATIONS, 'faces']);   // ids may not be named like any relation word (v3 or v4)

function bytesToUnicode() {
  const bs = [];
  for (let i = 33; i <= 126; i++) bs.push(i);
  for (let i = 161; i <= 172; i++) bs.push(i);
  for (let i = 174; i <= 255; i++) bs.push(i);
  const cs = bs.slice();
  let n = 0;
  for (let b = 0; b < 256; b++) if (!bs.includes(b)) { bs.push(b); cs.push(256 + n); n++; }
  const m = new Map();
  bs.forEach((b, i) => m.set(b, String.fromCharCode(cs[i])));
  return m;
}

const keyOf = (st) => st.map((x) => (Array.isArray(x) ? x.join('/') : String(x))).join('|');

export class Tables {
  constructor(tokenStrings, vocabWords, eosId, spec = 'v3') {
    this.v4 = isV4Spec(spec);
    this.relations = this.v4 ? RELATIONS_V4 : RELATIONS;
    this.eos = eosId;
    this.nVocab = tokenStrings.length;
    this.tokstr = tokenStrings;
    this.tk = [new Map()]; this.tt = [-1];
    for (let i = 0; i < tokenStrings.length; i++) {
      const s = tokenStrings[i];
      if (!s) continue;
      let n = 0;
      for (const ch of s) {
        let nxt = this.tk[n].get(ch);
        if (nxt === undefined) { nxt = this.tk.length; this.tk.push(new Map()); this.tt.push(-1); this.tk[n].set(ch, nxt); }
        n = nxt;
      }
      this.tt[n] = i;
    }
    this.wk = [new Map()]; this.wt = [false];
    for (const w of vocabWords) {
      let n = 0;
      for (const ch of w) {
        let nxt = this.wk[n].get(ch);
        if (nxt === undefined) { nxt = this.wk.length; this.wk.push(new Map()); this.wt.push(false); this.wk[n].set(ch, nxt); }
        n = nxt;
      }
      this.wt[n] = true;
    }
    this.ctxs = [{ ids: [], roles: [], rels: new Set() }];
    this.ctxIdx = new Map([[this._ctxKey([], [], new Set()), 0]]);
    this.cache = new Map();
    this.masks = new Map();
    this.INIT = ['START', '', 0];
  }

  _ctxKey(ids, roles, rels) { return `${ids.join(',')};${roles.join(',')};${[...rels].sort().join(',')}`; }
  ctx(ids, roles, rels) {
    const k = this._ctxKey(ids, roles, rels);
    let i = this.ctxIdx.get(k);
    if (i === undefined) { i = this.ctxs.length; this.ctxs.push({ ids, roles, rels }); this.ctxIdx.set(k, i); }
    return i;
  }
  _targets(c, subj, rel) {
    const { ids, roles, rels } = this.ctxs[c];
    const t = ids.filter((x) => x !== subj && !rels.has(`${subj}/${rel}/${x}`));   // `faces` has no layer targets (not in LAYER_REL_SET)
    if (LAYER_REL_SET.has(rel)) for (const x of roles) if (!rels.has(`${subj}/${rel}/${x}`)) t.push(x);
    return t;
  }
  _relOpts(c, subj) {
    const key = `r|${c}|${subj}`;
    if (!this.cache.has(key)) this.cache.set(key, this.relations.filter((r) => this._targets(c, subj, r).length));
    return this.cache.get(key);
  }
  _subjOpts(c) {
    const key = `s|${c}`;
    if (!this.cache.has(key)) this.cache.set(key, this.ctxs[c].ids.filter((s) => this._relOpts(c, s).length));
    return this.cache.get(key);
  }
  kwOpts(c) {
    const { ids, roles, rels } = this.ctxs[c];
    const o = [];
    if (!ids.length && roles.length < ROLES.length) o.push('layer ');
    if (!rels.size && ids.length < MAX_OBJS) o.push('obj ');
    if (this._subjOpts(c).length) o.push('rel ');
    return o;
  }
  clOpts(kind, aux, c) {
    switch (kind) {
      case 'time': return TIMES;
      case 'weather': return WEATHERS;
      case 'size': return SIZES;
      case 'anim': return ANIMS;
      case 'shape': return SHAPES;
      case 'role': return ROLES.filter((r) => !this.ctxs[c].roles.includes(r));
      case 'subj': return this._subjOpts(c);
      case 'rel': return this._relOpts(c, aux);
      case 'tgt': return this._targets(c, aux[0], aux[1]);
      case 'kw': return this.kwOpts(c);
      default: throw new Error('bad kind ' + kind);
    }
  }
  idOk(s, c) {
    const { ids, roles } = this.ctxs[c];
    return !ids.includes(s) && !roles.includes(s) && !REL_SET.has(s) && s !== 'none';
  }

  // ----------------------------------------------------------------------------- the character machine (returns a new state array or null)
  step(st, ch) {
    const m = st[0];
    if (m === 'START') {
      const np = st[1] + ch;
      if (np === 'setting: ') return ['SETW', 0, 0, 0];
      if (np === 'none') return ['NONE', 0];
      if ('setting: '.startsWith(np) || 'none'.startsWith(np)) return ['START', np, 0];
      return null;
    }
    if (m === 'NONE') return null;
    if (m === 'SETW') {
      const nw = st[1];   // no word-length cap (keeps the number of distinct states small)
      if (nw >= 1 && SETREST.has(ch)) return st;
      if (nw === 0 && LETTERS.has(ch)) return ['SETW', 1, 1, 0];
      if (ch === ' ' && nw >= 1) return ['SETSP', nw, 0];
      return null;
    }
    if (m === 'SETSP') {
      const nw = st[1];
      if (LETTERS.has(ch) && nw < SET_MAX_WORDS) return ['SETW', nw + 1, 1, 0];
      if (ch === '|') return ['LIT', 'hdr_time', 1, 0];
      return null;
    }
    if (m === 'LIT') {
      const name = st[1], c = st[3];
      let pos = st[2];
      const s = LIT[name];
      if (ch !== s[pos]) return null;
      pos++;
      return pos === s.length ? this._afterLit(name, c) : ['LIT', name, pos, c];
    }
    if (m === 'CL') {
      const kind = st[1], prefix = st[2], aux = st[3], c = st[4];
      const opts = this.clOpts(kind, aux, c);
      const np = prefix + ch;
      if (kind === 'kw') {
        if (opts.includes(np)) {
          if (np === 'layer ') return ['CL', 'role', '', null, c];
          if (np === 'obj ') return ['ID', '', c];
          return ['CL', 'subj', '', null, c];
        }
        return opts.some((o) => o.startsWith(np)) ? ['CL', 'kw', np, null, c] : null;
      }
      if (opts.includes(prefix)) {
        const f = this._follow(kind, prefix, aux, c, ch);
        if (f) return f;
      }
      return opts.some((o) => o.startsWith(np)) ? ['CL', kind, np, aux, c] : null;
    }
    if (m === 'ID') {
      const p = st[1], c = st[2];
      if (ch === ':' && p && (this.idOk(p, c) || p.length >= ID_MAX)) {
        const { ids, roles, rels } = this.ctxs[c];
        return ['LIT', 'colon', 1, this.ctx([...ids, p], roles, rels)];
      }
      if (p.length < ID_MAX && (p ? IDREST : LETTERS).has(ch)) return ['ID', p + ch, c];
      return null;
    }
    if (m === 'W') {
      const kind = st[1], nw = st[2], node = st[3], xc = st[4], c = st[5];
      const M = kind === 'cap' ? CAP_MAX : LAY_MAX;   // 'lay' and 'layf' (far layer, v4) share the word limit
      if (node === -1) {
        const kid = this.wk[0].get(ch);
        if (kid !== undefined && nw < M) return ['W', kind, nw, kid, kind === 'cap' && nw >= 1 && ch === 'x', c];
        if (kind === 'cap' && nw >= 1) {
          if (ch === 'x') return ['W', kind, nw, -2, true, c];
          if (ch === '[') return ['CL', 'size', '', null, c];
        }
        if (kind === 'layf' && nw >= 1 && ch === '~') return ['CL', 'shape', '', null, c];   // v4: far layer: words, then "~shape"
        return null;
      }
      if (node >= 0) {
        const kid = this.wk[node].get(ch);
        if (kid !== undefined) return ['W', kind, nw, kid, false, c];
      }
      if (xc && DIGITS29.has(ch)) return ['LIT', 'cnt', 0, c];
      if (node >= 0 && this.wt[node]) {
        if (ch === ' ' && ((kind === 'cap' && nw + 1 <= M) || (kind === 'lay' && nw + 1 < M) || (kind === 'layf' && nw + 1 <= M))) return ['W', kind, nw + 1, -1, false, c];
        if (ch === '\n' && kind === 'lay') return ['CL', 'kw', '', null, c];
      }
      return null;
    }
    if (m === 'OBJEND') return ch === '\n' ? ['CL', 'kw', '', null, st[1]] : null;
    throw new Error('bad mode ' + m);
  }

  _afterLit(name, c) {
    if (name === 'hdr_time') return ['CL', 'time', '', null, 0];
    if (name === 'hdr_wea') return ['CL', 'weather', '', null, 0];
    if (name === 'cnt') return ['CL', 'size', '', null, c];
    if (name === 'colon') return ['W', 'cap', 0, -1, false, c];
    if (name === 'layer_colon') {
      const roles = this.ctxs[c].roles;
      return ['W', this.v4 && roles[roles.length - 1] === 'far' ? 'layf' : 'lay', 0, -1, false, c];
    }
    if (name === 'tilde') return ['CL', 'anim', '', null, c];
    throw new Error('bad literal ' + name);
  }

  _follow(kind, prefix, aux, c, ch) {
    if (kind === 'time') return ch === ' ' ? ['LIT', 'hdr_wea', 1, 0] : null;
    if (kind === 'weather') return ch === '\n' ? ['CL', 'kw', '', null, 0] : null;
    if (kind === 'size') return ch === ']' ? (this.v4 ? ['LIT', 'tilde', 0, c] : ['OBJEND', c]) : null;
    if (kind === 'anim' || kind === 'shape') return ch === '\n' ? ['CL', 'kw', '', null, c] : null;
    if (kind === 'role') {
      if (ch !== ':') return null;
      const { ids, roles, rels } = this.ctxs[c];
      return ['LIT', 'layer_colon', 1, this.ctx(ids, [...roles, prefix], rels)];
    }
    if (kind === 'subj') return ch === ' ' ? ['CL', 'rel', '', prefix, c] : null;
    if (kind === 'rel') return ch === ' ' ? ['CL', 'tgt', '', [aux, prefix], c] : null;
    if (kind === 'tgt') {
      if (ch !== '\n') return null;
      const { ids, roles, rels } = this.ctxs[c];
      return ['CL', 'kw', '', null, this.ctx(ids, roles, new Set([...rels, `${aux[0]}/${aux[1]}/${prefix}`]))];
    }
    return null;
  }

  eosOk(st) {
    const m = st[0];
    if (m === 'NONE' || m === 'OBJEND') return true;
    if (m === 'W') return this.v4 && st[1] === 'lay' && st[3] >= 0 && this.wt[st[3]];   // v4: landscape-only scene may end right after the last (complete) layer word
    if (m === 'CL') {
      const kind = st[1], prefix = st[2], aux = st[3], c = st[4];
      if (kind === 'kw') return prefix === '' && (this.ctxs[c].ids.length >= 1 || (this.v4 && this.ctxs[c].roles.length >= 1));   // v4: a landscape-only scene (>= 1 layer, 0 objs) is legal
      if (kind === 'tgt') return this.clOpts(kind, aux, c).includes(prefix);
      if (kind === 'anim' || kind === 'shape') return this.clOpts(kind, aux, c).includes(prefix);   // v4: EOS right after the last obj's anim word
    }
    return false;
  }

  maskKey(st) {
    const m = st[0];
    if (m === 'W') return keyOf(st.slice(0, 5));
    if (m === 'LIT') {
      if (this.v4 && st[1] === 'layer_colon') return keyOf([...st.slice(0, 3), this.ctxs[st[3]].roles.at(-1) === 'far']);   // next W kind (lay / layf) depends on the role just declared
      return keyOf(['hdr_time', 'hdr_wea', 'cnt', 'colon', 'layer_colon'].includes(st[1]) ? st.slice(0, 3) : st);
    }
    if (m === 'CL') return keyOf(['time', 'weather', 'size'].includes(st[1]) ? st.slice(0, 4) : st);
    return keyOf(st);
  }

  /** Int32Array of allowed token ids (EOS included when legal) */
  allowed(st) {
    const key = this.maskKey(st);
    let a = this.masks.get(key);
    if (a) return a;
    const out = [];
    const { tk, tt } = this;
    const nodes = [0], states = [st];   // parallel stacks (no per-node tuple allocation)
    while (nodes.length) {
      const n = nodes.pop(), s = states.pop();
      for (const [ch, child] of tk[n]) {
        const ns = this.step(s, ch);
        if (ns === null) continue;
        if (tt[child] >= 0) out.push(tt[child]);
        if (tk[child].size) { nodes.push(child); states.push(ns); }
      }
    }
    if (this.eosOk(st)) out.push(this.eos);
    a = Int32Array.from(out);
    this.masks.set(key, a);
    return a;
  }

  advance(st, tok) {
    if (tok === this.eos) return st;
    const s = this.tokstr[tok];
    if (!s) return null;
    for (const ch of s) { st = this.step(st, ch); if (st === null) return null; }
    return st;
  }

  // ----------------------------------------------------------------------------- word-level helpers (lookahead, v4)
  /** number of caption/layer words with at least one character in state `st` (null when `st` is not inside a word line) */
  static wordsStarted(st) {
    if (st[0] === 'W') return st[2] + (st[3] !== -1 ? 1 : 0);
    if (st[0] === 'LIT' && (st[1] === 'colon' || st[1] === 'layer_colon')) return 0;
    return null;
  }
  /** post state if token `tok` (allowed in `st`) starts a new caption/layer word (its first letter lands in a vocab-trie node), else null */
  beginsWord(st, tok) {
    const w0 = Tables.wordsStarted(st);
    if (w0 === null) return null;
    const ns = this.advance(st, tok);
    if (ns === null || ns[0] !== 'W' || ns[3] < 0 || Tables.wordsStarted(ns) <= w0) return null;
    return ns;
  }
  /** `st` is inside a word whose characters so far are NOT a complete vocab word (and not the count marker `x`) */
  isIncompletePrefix(st) { return st[0] === 'W' && st[3] >= 0 && !this.wt[st[3]] && !st[4]; }
  isCompleteWord(st) { return st[0] === 'W' && st[3] >= 0 && this.wt[st[3]]; }
  /** for a state inside a word: [tokens that continue the SAME word, tokens that end it incl. EOS] (cached) */
  splitAllowed(st) {
    const key = this.maskKey(st);
    this._split = this._split || new Map();
    let r = this._split.get(key);
    if (!r) {
      const ws = Tables.wordsStarted(st);
      const cont = [], end = [];
      for (const t of this.allowed(st)) {
        const ns = t === this.eos ? null : this.advance(st, t);
        if (ns !== null && ns[0] === 'W' && ns[3] >= 0 && Tables.wordsStarted(ns) === ws) cont.push(t); else end.push(t);
      }
      r = [Int32Array.from(cont), Int32Array.from(end)];
      this._split.set(key, r);
    }
    return r;
  }
}

/** Build the token tables from a parsed tokenizer.json (byte-level BPE) and the vocab word list. Do this once per worker. */
export function buildTables({ tokenizerJson, vocabWords, eosToken = '<|im_end|>', spec = 'v3' }) {
  const vocab = tokenizerJson.model.vocab;   // token -> id
  const added = new Set(tokenizerJson.added_tokens.map((t) => t.content));
  const u2b = new Map();
  for (const [b, c] of bytesToUnicode()) u2b.set(c, b);
  let n = 0;
  for (const i of Object.values(vocab)) n = Math.max(n, i + 1);
  for (const t of tokenizerJson.added_tokens) n = Math.max(n, t.id + 1);
  const strs = new Array(n).fill(null);
  const dec = new TextDecoder('utf-8', { fatal: true });
  for (const [tok, i] of Object.entries(vocab)) {
    if (added.has(tok)) continue;
    const bytes = [];
    let bad = false;
    for (const c of tok) { const b = u2b.get(c); if (b === undefined) { bad = true; break; } bytes.push(b); }
    if (bad) continue;
    let s;
    try { s = dec.decode(Uint8Array.from(bytes)); } catch { continue; }
    let okc = true;
    for (const c of s) if (!(c === '\n' || (c >= ' ' && c <= '~'))) { okc = false; break; }
    if (okc) strs[i] = s;
  }
  const eos = tokenizerJson.added_tokens.find((t) => t.content === eosToken).id;
  return new Tables(strs, [...vocabWords], eos, spec);
}

/** transformers.js LogitsProcessor-compatible callable (batch size 1, greedy). One per generate() call. */
export class SceneConstraint {
  constructor(tables, promptLen) {
    this.t = tables; this.state = tables.INIT; this.n = promptLen; this.deadEnds = 0; this.steps = 0; this.maskMs = 0;
  }
  // transformers.js calls processors as functions; this object is made callable by wrapping (see asProcessor)
  _call(inputIds, logits) {
    const t0 = (typeof performance !== 'undefined' ? performance.now() : Date.now());
    const ids0 = inputIds[0];
    while (ids0.length > this.n) {
      const tok = Number(ids0[this.n]);
      this.n++;
      const ns = this.t.advance(this.state, tok);
      if (ns !== null) this.state = ns;
    }
    this.steps++;
    const allowed = this.t.allowed(this.state);
    if (!allowed.length) { this.deadEnds++; return logits; }
    const d = logits.data;
    const neg = (d instanceof Uint16Array) ? 0xFC00 : -Infinity;   // fp16 logits come back as raw halves
    const keep = new d.constructor(allowed.length);
    for (let k = 0; k < allowed.length; k++) keep[k] = d[allowed[k]];
    d.fill(neg);
    for (let k = 0; k < allowed.length; k++) d[allowed[k]] = keep[k];
    this.maskMs += (typeof performance !== 'undefined' ? performance.now() : Date.now()) - t0;
    return logits;
  }
}

/** Make a plain function (what transformers.js' Callable machinery needs) out of a SceneConstraint. */
export function asProcessor(sc) {
  const f = (inputIds, logits) => sc._call(inputIds, logits);
  f.sc = sc;
  return f;
}

/**
 * Greedy constrained generation with a transformers.js causal LM + tokenizer.
 * messages: chat messages. Returns { text, nTokens, deadEnds, maskMs }.
 */
export async function generateConstrained(model, tokenizer, messages, tables, { maxNewTokens = 300, constrain = true, lookahead = false, width = 4 } = {}) {
  if (lookahead && constrain && tables.v4) return generateLookahead(model, tokenizer, messages, tables, { maxNewTokens, width });
  const inputs = tokenizer.apply_chat_template(messages, { add_generation_prompt: true, return_dict: true });
  const promptLen = inputs.input_ids.dims[1];
  const sc = new SceneConstraint(tables, promptLen);
  const out = await model.generate({
    ...inputs, max_new_tokens: maxNewTokens, do_sample: false,
    ...(constrain ? { logits_processor: [asProcessor(sc)] } : {}),
  });
  const ids = out.tolist()[0].slice(promptLen).map(Number);
  const text = tokenizer.decode(ids, { skip_special_tokens: true }).trim();
  return { text, ids, nTokens: ids.length, deadEnds: sc.deadEnds, maskMs: sc.maskMs };
}


// ================================================================================================ lookahead decoder (v4; mirror of constrained_v4.generate)
/** Wraps a transformers.js causal LM: committed tokens live in a KV cache; hypotheses are evaluated by feeding their tokens on top of the committed cache
 *  and discarding the result (ORT never mutates its inputs, so there is nothing to crop back). */
class Runner {
  constructor(model, Tensor) { this.model = model; this.Tensor = Tensor; this.past = null; this.len = 0; this.forwards = 0; }
  /** run `ids` (array of token ids) on top of the committed cache; returns the logits (Float32Array) of the last position. keep=true commits. */
  async feed(ids, keep) {
    const n = ids.length, T = this.Tensor;
    const input_ids = new T('int64', BigInt64Array.from(ids, (x) => BigInt(x)), [1, n]);
    const attention_mask = new T('int64', new BigInt64Array(this.len + n).fill(1n), [1, this.len + n]);
    const out = await this.model.forward({ input_ids, attention_mask, past_key_values: this.past });
    this.forwards++;
    const V = out.logits.dims.at(-1), L = out.logits.dims.at(-2), d = out.logits.data;
    if (!(d instanceof Float32Array)) throw new Error('lookahead needs fp32 logits');
    const last = d.slice((L - 1) * V, L * V);
    if (keep) { this.past = this.model.getPastKeyValues(out, this.past); this.len += n; }
    return last;
  }
}

function logSumExp(l, ids) {   // log sum_i exp(l[ids[i]])
  let m = -Infinity;
  for (let i = 0; i < ids.length; i++) if (l[ids[i]] > m) m = l[ids[i]];
  if (m === -Infinity) return -Infinity;
  let s = 0;
  for (let i = 0; i < ids.length; i++) s += Math.exp(l[ids[i]] - m);
  return m + Math.log(s);
}
function logZ(l) { let m = -Infinity; for (let i = 0; i < l.length; i++) if (l[i] > m) m = l[i]; let s = 0; for (let i = 0; i < l.length; i++) s += Math.exp(l[i] - m); return m + Math.log(s); }
function topK(l, ids, k) {   // indices (token ids) of the k largest l[id], descending
  const a = Array.from(ids);
  a.sort((x, y) => l[y] - l[x]);
  return a.slice(0, k);
}

function toks2state(tables, state, toks) { let st = state; for (const t of toks) st = tables.advance(st, t); return st; }

/** beam over whole-word completions starting at `state`; resolves to { toks, score } of the best complete vocab word, or null */
async function wordBeam(tables, run, state, logits, width, maxLen = 8) {
  const z0 = logZ(logits);
  const firsts = [];
  for (const t of tables.allowed(state)) if (t !== tables.eos && tables.beginsWord(state, t) !== null) firsts.push(t);
  let hyps = topK(logits, firsts, width).map((t) => ({ lp: logits[t] - z0, toks: [t], st: tables.advance(state, t) }));
  let best = null;
  for (let step = 0; step < maxLen; step++) {
    const nxt = [];
    for (const h of hyps) {
      const l = await run.feed(h.toks, false);
      const z = logZ(l);
      const [cont, end] = tables.splitAllowed(h.st);
      if (tables.isCompleteWord(h.st) && end.length) {
        const score = h.lp + logSumExp(l, end) - z;   // P(word) * P(it ends here)
        if (best === null || score > best.score) best = { toks: h.toks, score };
      }
      if (cont.length) for (const t of topK(l, cont, Math.min(width, cont.length))) nxt.push({ lp: h.lp + l[t] - z, toks: [...h.toks, t] });
    }
    if (!nxt.length) break;
    nxt.sort((x, y) => y.lp - x.lp);
    hyps = nxt.slice(0, width).map((h) => ({ ...h, st: toks2state(tables, state, h.toks) }));
  }
  return best;
}

/**
 * Greedy constrained decoding with the word-completion lookahead (v4 grammar). Same interface / result as generateConstrained plus
 * { beams, firstTokChanged, forwards }. Runs its own loop with a KV cache (model.forward), so it does not use a logits processor.
 */
export async function generateLookahead(model, tokenizer, messages, tables, { maxNewTokens = 300, width = 4 } = {}) {
  const inputs = tokenizer.apply_chat_template(messages, { add_generation_prompt: true, return_dict: true });
  const promptIds = Array.from(inputs.input_ids.data, Number);
  const run = new Runner(model, inputs.input_ids.constructor);
  const now = () => (typeof performance !== 'undefined' ? performance.now() : Date.now());
  let state = tables.INIT, maskMs = 0, deadEnds = 0, beams = 0, firstTokChanged = 0, forceEnd = false;
  const gen = [];
  let logits = await run.feed(promptIds, true);
  while (gen.length < maxNewTokens) {
    const t0 = now();
    let ids = tables.allowed(state);
    if (forceEnd) { const e = tables.splitAllowed(state)[1]; if (e.length) ids = e; forceEnd = false; }
    if (!ids.length) { deadEnds++; break; }
    let t = ids[0];
    for (let k = 1; k < ids.length; k++) if (logits[ids[k]] > logits[t]) t = ids[k];
    maskMs += now() - t0;
    if (t === tables.eos) break;
    let toks = [t];
    const ps = tables.beginsWord(state, t);
    if (ps !== null && tables.isIncompletePrefix(ps)) {
      beams++;
      const r = await wordBeam(tables, run, state, logits, width);
      if (r !== null) { if (r.toks[0] !== t) firstTokChanged++; toks = r.toks; forceEnd = true; }
    }
    state = toks2state(tables, state, toks);
    gen.push(...toks);
    logits = await run.feed(toks, true);
  }
  const text = tokenizer.decode(gen, { skip_special_tokens: true }).trim();
  return { text, ids: gen, nTokens: gen.length, deadEnds, maskMs, beams, firstTokChanged, forwards: run.forwards };
}
