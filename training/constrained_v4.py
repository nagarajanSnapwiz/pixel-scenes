"""Vocab- and grammar-constrained decoding for the SPEC v4 scene-graph format (token-level logit masking) + word-level lookahead.

New file (constrained.py, the v3 module, is untouched). Same character-machine x token-trie design as constrained.py; additions:
  * obj lines end with ` ~<anim>`   (anim in none|breathe|sway|bob|flicker|patrol)
  * `layer far: <words> ~<shape>`    (shape in jagged|rolling|blocky|spiky|flat; REQUIRED on far, impossible on other roles)
  * relation set v4: on in hang under above next_to left_of behind near hold ride faces  (`faces` obj->obj only; layer targets incl. `far`
    only with on/in/above/under/near)
  * a scene may have 0 obj lines when it has >= 1 layer line (landscape-only): EOS is legal after any complete layer line (v4 only)
  * fmt="v3" builds the old v3 grammar (no ~anim / ~shape, old relation set) so the lookahead can be measured on the v3 model
  * PREFIX-TRAP FIX (general, no word lists): `generate()` is a small greedy decoder with a KV cache that, whenever the greedy token would START a
    caption/layer word that is still an incomplete vocab prefix (shack|le, lot|ion, mandal|a -> mandolin), runs a width<=4 beam over
    *whole-word completions* from the word start and picks the vocab word with the highest  sum(token logprob) + logP(word ends)  under the
    model, instead of committing to the first token and being forced into whatever longer word shares that prefix.

PUBLIC API
    from constrained_v4 import build_tables, make_logits_processor, generate, Tables
    tables = build_tables("path/to/model_dir_or_tokenizer.json", fmt="v4")      # once per tokenizer
    # (a) lookahead decoder (recommended; HF causal LM, batch 1, greedy):
    new_ids, info = generate(model, input_ids, tables, width=4, lookahead=True)    # input_ids: (1, L) tensor; info = counters
    # (b) plain token masking only (no lookahead), HF generate():
    proc = make_logits_processor(tables, prompt_len)
    model.generate(**enc, do_sample=False, eos_token_id=tables.eos, logits_processor=LogitsProcessorList([proc]))
    # (c) any other runtime: tables.allowed(state), tables.advance(state, tok), tables.INIT, tables.eos_ok(state)
Not ported to JS (scene_constraint.js mirrors the v3 token-masking only).
"""
import json
import numpy as np
import torch
from transformers import LogitsProcessor
from validate import TIMES, WEATHERS, ROLES, SIZES, MAX_OBJS, CAP_MAX_WORDS, LAYER_MAX_WORDS, SETTING_MAX_WORDS, RELATIONS as RELATIONS_V3
from validate import LAYER_RELATIONS
from validate_v4 import ANIMS, SHAPES, RELATIONS as RELATIONS_V4, LEGACY_RELATIONS

ID_MAX = 12
LAYER_REL_SET = frozenset(LAYER_RELATIONS)
LETTERS = frozenset("abcdefghijklmnopqrstuvwxyz")
IDREST = frozenset("abcdefghijklmnopqrstuvwxyz0123456789_")
SETREST = frozenset("abcdefghijklmnopqrstuvwxyz'-")
DIGITS29 = frozenset("23456789")
LIT = {"hdr_time": "| time: ", "hdr_wea": " | weather: ", "cnt": " [", "colon": ": ", "layer_colon": ": ", "obj_tilde": " ~"}
CTXFREE_CL = ("time", "weather", "size", "anim", "shape")


def bytes_to_unicode():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b); cs.append(256 + n); n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


class Tables:
    """Token strings, token trie, vocab-word trie and the (lazy) mask cache. Build once."""

    def __init__(self, token_strings, vocab_words, eos_id, fmt="v4"):
        assert fmt in ("v3", "v4")
        self.fmt = fmt
        self.v4 = fmt == "v4"
        self.rels_all = RELATIONS_V4 if self.v4 else RELATIONS_V3
        self.bad_ids = frozenset(RELATIONS_V4) | frozenset(RELATIONS_V3) | frozenset(LEGACY_RELATIONS) | {"none"}
        self.eos = eos_id
        self.n_vocab = len(token_strings)
        self.tk = [{}]; self.tt = [-1]
        for i, s in enumerate(token_strings):
            if not s:
                continue
            n = 0
            for ch in s:
                nxt = self.tk[n].get(ch)
                if nxt is None:
                    nxt = len(self.tk); self.tk.append({}); self.tt.append(-1); self.tk[n][ch] = nxt
                n = nxt
            self.tt[n] = i
        self.tokstr = token_strings
        for s in token_strings:
            if s and "\n" in s:
                assert s.split("\n")[-1].strip() == "" or s.split("\n", 1)[1] == "", repr(s)
        self.wk = [{}]; self.wt = [False]
        for w in vocab_words:
            n = 0
            for ch in w:
                nxt = self.wk[n].get(ch)
                if nxt is None:
                    nxt = len(self.wk); self.wk.append({}); self.wt.append(False); self.wk[n][ch] = nxt
                n = nxt
            self.wt[n] = True
        self.ctxs = [((), (), frozenset())]
        self.ctx_idx = {self.ctxs[0]: 0}
        self._ctx_cache = {}
        self.masks = {}
        self._split = {}

    @staticmethod
    def build(tokenizer_json, vocab_words, eos_token="<|im_end|>", fmt="v4"):
        tj = json.load(open(tokenizer_json))
        vocab = tj["model"]["vocab"]
        added = {t["content"] for t in tj["added_tokens"]}
        u2b = {v: k for k, v in bytes_to_unicode().items()}
        n = max(vocab.values()) + 1
        for t in tj["added_tokens"]:
            n = max(n, t["id"] + 1)
        strs = [None] * n
        for tok, i in vocab.items():
            if tok in added:
                continue
            try:
                s = bytes(u2b[c] for c in tok).decode("utf-8")
            except (KeyError, UnicodeDecodeError):
                continue
            if all(c == "\n" or " " <= c <= "~" for c in s):
                strs[i] = s
        eos = next(t["id"] for t in tj["added_tokens"] if t["content"] == eos_token)
        return Tables(strs, list(vocab_words), eos, fmt)

    # ---------------------------------------------------------------- contexts
    def ctx(self, ids, roles, rels):
        k = (tuple(ids), tuple(roles), frozenset(rels))
        i = self.ctx_idx.get(k)
        if i is None:
            i = len(self.ctxs); self.ctxs.append(k); self.ctx_idx[k] = i
        return i

    def _targets(self, c, subj, rel):
        ids, roles, rels = self.ctxs[c]
        t = [x for x in ids if x != subj and (subj, rel, x) not in rels]
        if rel in LAYER_REL_SET:        # `faces` (v4) is not in LAYER_REL_SET: obj -> obj only
            t += [x for x in roles if (subj, rel, x) not in rels]
        return t

    def _rel_opts(self, c, subj):
        key = ("r", c, subj)
        if key not in self._ctx_cache:
            self._ctx_cache[key] = [r for r in self.rels_all if self._targets(c, subj, r)]
        return self._ctx_cache[key]

    def _subj_opts(self, c):
        key = ("s", c)
        if key not in self._ctx_cache:
            self._ctx_cache[key] = [s for s in self.ctxs[c][0] if self._rel_opts(c, s)]
        return self._ctx_cache[key]

    def kw_opts(self, c):
        ids, roles, rels = self.ctxs[c]
        o = []
        if not ids and len(roles) < len(ROLES):
            o.append("layer ")
        if not rels and len(ids) < MAX_OBJS:
            o.append("obj ")
        if self._subj_opts(c):
            o.append("rel ")
        return o

    def cl_opts(self, kind, aux, c):
        ids, roles, rels = self.ctxs[c]
        if kind == "time": return TIMES
        if kind == "weather": return WEATHERS
        if kind == "size": return SIZES
        if kind == "anim": return ANIMS
        if kind == "shape": return SHAPES
        if kind == "role": return [r for r in ROLES if r not in roles]
        if kind == "subj": return self._subj_opts(c)
        if kind == "rel": return self._rel_opts(c, aux)
        if kind == "tgt": return self._targets(c, aux[0], aux[1])
        if kind == "kw": return self.kw_opts(c)
        raise KeyError(kind)

    def id_ok(self, s, c):
        ids, roles, rels = self.ctxs[c]
        return s not in ids and s not in roles and s not in self.bad_ids

    # ---------------------------------------------------------------- the character machine
    # modes: START NONE SETW SETSP LIT CL ID W OBJEND
    INIT = ("START", "", 0)

    def step(self, st, ch):
        m = st[0]
        if m == "START":
            np_ = st[1] + ch
            if np_ == "setting: ":
                return ("SETW", 0, 0, 0)
            if np_ == "none":
                return ("NONE", 0)
            if "setting: ".startswith(np_) or "none".startswith(np_):
                return ("START", np_, 0)
            return None
        if m == "NONE":
            return None
        if m == "SETW":
            nw = st[1]
            if nw >= 1 and ch in SETREST:
                return st
            if nw == 0 and ch in LETTERS:
                return ("SETW", 1, 1, 0)
            if ch == " " and nw >= 1:
                return ("SETSP", nw, 0)
            return None
        if m == "SETSP":
            nw = st[1]
            if ch in LETTERS and nw < SETTING_MAX_WORDS:
                return ("SETW", nw + 1, 1, 0)
            if ch == "|":
                return ("LIT", "hdr_time", 1, 0)
            return None
        if m == "LIT":
            name, pos, c = st[1], st[2], st[3]
            s = LIT[name]
            if ch != s[pos]:
                return None
            pos += 1
            return self._after_lit(name, c) if pos == len(s) else ("LIT", name, pos, c)
        if m == "CL":
            kind, prefix, aux, c = st[1], st[2], st[3], st[4]
            opts = self.cl_opts(kind, aux, c)
            np_ = prefix + ch
            if kind == "kw":
                if np_ in opts:
                    if np_ == "layer ": return ("CL", "role", "", None, c)
                    if np_ == "obj ": return ("ID", "", c)
                    return ("CL", "subj", "", None, c)
                return ("CL", "kw", np_, None, c) if any(o.startswith(np_) for o in opts) else None
            if prefix in opts:
                f = self._follow(kind, prefix, aux, c, ch)
                if f is not None:
                    return f
            return ("CL", kind, np_, aux, c) if any(o.startswith(np_) for o in opts) else None
        if m == "ID":
            p, c = st[1], st[2]
            if ch == ":" and p and (self.id_ok(p, c) or len(p) >= ID_MAX):
                ids, roles, rels = self.ctxs[c]
                return ("LIT", "colon", 1, self.ctx(ids + (p,), roles, rels))
            if len(p) < ID_MAX and ch in (IDREST if p else LETTERS):
                return ("ID", p + ch, c)
            return None
        if m == "W":                          # (W, kind, nw (words completed/started before this one), node (-1 start, -2 lone x), xc, ctx)
            kind, nw, node, xc, c = st[1], st[2], st[3], st[4], st[5]   # kind: cap | lay | layfar (v4 far layer: ~shape required)
            M = CAP_MAX_WORDS if kind == "cap" else LAYER_MAX_WORDS
            if node == -1:
                if ch in self.wk[0] and nw < M:
                    return ("W", kind, nw, self.wk[0][ch], kind == "cap" and nw >= 1 and ch == "x", c)
                if kind == "cap" and nw >= 1:
                    if ch == "x":
                        return ("W", kind, nw, -2, True, c)
                    if ch == "[":
                        return ("CL", "size", "", None, c)
                if kind == "layfar" and nw >= 1 and ch == "~":
                    return ("CL", "shape", "", None, c)
                return None
            if node >= 0 and ch in self.wk[node]:
                return ("W", kind, nw, self.wk[node][ch], False, c)
            if xc and ch in DIGITS29:
                return ("LIT", "cnt", 0, c)
            if node >= 0 and self.wt[node]:
                if ch == " " and ((kind == "cap" and nw + 1 <= M) or (kind == "lay" and nw + 1 < M) or (kind == "layfar" and nw + 1 <= M)):
                    return ("W", kind, nw + 1, -1, False, c)
                if ch == "\n" and kind == "lay":
                    return ("CL", "kw", "", None, c)
            return None
        if m == "OBJEND":                     # v3 only
            return ("CL", "kw", "", None, st[1]) if ch == "\n" else None
        raise KeyError(m)

    def _after_lit(self, name, c):
        if name == "hdr_time": return ("CL", "time", "", None, 0)
        if name == "hdr_wea": return ("CL", "weather", "", None, 0)
        if name == "cnt": return ("CL", "size", "", None, c)
        if name == "colon": return ("W", "cap", 0, -1, False, c)
        if name == "layer_colon":
            role = self.ctxs[c][1][-1]
            return ("W", "layfar" if (self.v4 and role == "far") else "lay", 0, -1, False, c)
        if name == "obj_tilde": return ("CL", "anim", "", None, c)
        raise KeyError(name)

    def _follow(self, kind, prefix, aux, c, ch):
        """state after the closed-set value `prefix` and the first char of the follow literal, else None"""
        if kind == "time": return ("LIT", "hdr_wea", 1, 0) if ch == " " else None
        if kind == "weather": return ("CL", "kw", "", None, 0) if ch == "\n" else None
        if kind == "size":
            if ch != "]":
                return None
            return ("LIT", "obj_tilde", 0, c) if self.v4 else ("OBJEND", c)
        if kind == "anim" or kind == "shape": return ("CL", "kw", "", None, c) if ch == "\n" else None
        if kind == "role":
            if ch != ":":
                return None
            ids, roles, rels = self.ctxs[c]
            return ("LIT", "layer_colon", 1, self.ctx(ids, roles + (prefix,), rels))
        if kind == "subj": return ("CL", "rel", "", prefix, c) if ch == " " else None
        if kind == "rel": return ("CL", "tgt", "", (aux, prefix), c) if ch == " " else None
        if kind == "tgt":
            if ch != "\n":
                return None
            ids, roles, rels = self.ctxs[c]
            return ("CL", "kw", "", None, self.ctx(ids, roles, rels | {(aux[0], aux[1], prefix)}))
        return None

    def eos_ok(self, st):
        """EOS legality. v4: a landscape-only scene (>= 1 layer line, 0 objs) may end right after a layer line (after its newline, its
        complete shape, or its complete last words); v3 and v4 both allow EOS after >= 1 obj line / a rel line / `none`."""
        m = st[0]
        if m == "NONE" or m == "OBJEND":
            return True
        if m == "W":
            return self.v4 and st[1] == "lay" and st[3] >= 0 and self.wt[st[3]]
        if m == "CL":
            kind, prefix, aux, c = st[1], st[2], st[3], st[4]
            if kind == "kw":
                ids, roles, _ = self.ctxs[c]
                return prefix == "" and (len(ids) >= 1 or (self.v4 and len(roles) >= 1))
            if kind == "tgt" or kind == "anim":
                return prefix in self.cl_opts(kind, aux, c)
            if kind == "shape":
                return self.v4 and prefix in SHAPES
        return False

    def mask_key(self, st):
        m = st[0]
        if m in ("START", "NONE", "SETW", "SETSP"):
            return st
        if m == "W":
            return st[:5]
        if m == "LIT":
            if st[1] == "layer_colon":       # the next W kind (lay / layfar) depends on the role just declared
                return st[:3] + (self.ctxs[st[3]][1][-1] == "far",)
            return st[:3]
        if m == "CL":
            return st[:4] if st[1] in CTXFREE_CL else st
        return st

    def allowed(self, st):
        """sorted np.int64 array of allowed token ids (EOS included when legal)"""
        key = self.mask_key(st)
        a = self.masks.get(key)
        if a is not None:
            return a
        out = []
        stack = [(0, st)]
        tk, tt, step = self.tk, self.tt, self.step
        while stack:
            n, s = stack.pop()
            for ch, child in tk[n].items():
                ns = step(s, ch)
                if ns is None:
                    continue
                if tt[child] >= 0:
                    out.append(tt[child])
                if tk[child]:
                    stack.append((child, ns))
        if self.eos_ok(st):
            out.append(self.eos)
        a = np.array(sorted(out), dtype=np.int64)
        self.masks[key] = a
        return a

    def advance(self, st, tok):
        """state after emitting token id `tok` (None if illegal)"""
        if tok == self.eos:
            return st
        s = self.tokstr[tok] if tok < len(self.tokstr) else None
        if s is None:
            return None
        for ch in s:
            st = self.step(st, ch)
            if st is None:
                return None
        return st

    # ---------------------------------------------------------------- word-level helpers (lookahead)
    @staticmethod
    def words_started(st):
        """number of caption/layer words that have at least one character in state `st` (None if `st` is not inside a word line)"""
        if st[0] == "W":
            return st[2] + (1 if st[3] != -1 else 0)
        if st[0] == "LIT" and st[1] in ("colon", "layer_colon"):
            return 0
        return None

    def begins_word(self, st, tok):
        """-> post state if token `tok` (allowed in `st`) starts a new caption/layer word (its first letter lands in a vocab-trie node), else None"""
        w0 = self.words_started(st)
        if w0 is None:
            return None
        ns = self.advance(st, tok)
        if ns is None or ns[0] != "W" or ns[3] < 0 or self.words_started(ns) <= w0:
            return None
        return ns

    def is_incomplete_prefix(self, st):
        """st is inside a word whose characters so far are NOT a complete vocab word (and not the count marker `x`)"""
        return st[0] == "W" and st[3] >= 0 and not self.wt[st[3]] and not st[4]

    def split_allowed(self, st):
        """for a state inside a word: (tokens that continue the SAME word, tokens that end it incl. EOS), cached"""
        key = self.mask_key(st)
        r = self._split.get(key)
        if r is None:
            ws = self.words_started(st)
            cont, end = [], []
            for t in self.allowed(st):
                t = int(t)
                ns = None if t == self.eos else self.advance(st, t)
                if ns is not None and ns[0] == "W" and ns[3] >= 0 and self.words_started(ns) == ws:
                    cont.append(t)
                else:
                    end.append(t)
            r = (np.array(cont, dtype=np.int64), np.array(end, dtype=np.int64))
            self._split[key] = r
        return r

    def is_complete_word(self, st):
        return st[0] == "W" and st[3] >= 0 and self.wt[st[3]]


class SceneConstraint(LogitsProcessor):
    """Greedy / batch-1 logits processor (token masking only, no lookahead). Create one per generate() call."""

    def __init__(self, tables, prompt_len):
        self.t = tables
        self.state = Tables.INIT
        self.n = prompt_len
        self.dead_ends = 0
        self.steps = 0

    def __call__(self, input_ids, scores):
        assert input_ids.shape[0] == 1, "batch size 1 only"
        while input_ids.shape[1] > self.n:
            tok = int(input_ids[0, self.n])
            self.n += 1
            ns = self.t.advance(self.state, tok)
            if ns is not None:
                self.state = ns
        self.steps += 1
        ids = self.t.allowed(self.state)
        if len(ids) == 0:
            self.dead_ends += 1
            return scores
        ids = torch.from_numpy(ids)
        out = torch.full_like(scores, float("-inf"))
        out[:, ids] = scores[:, ids]
        return out


# ------------------------------------------------------------------------------------------------ lookahead decoder
class _Runner:
    """thin wrapper over an HF causal LM + one shared DynamicCache; hypotheses are evaluated by feeding their tokens on top of the committed
    cache and cropping back, so no cache copies are made"""

    def __init__(self, model, input_ids):
        from transformers import DynamicCache
        self.model = model
        self.cache = DynamicCache()
        self.len = 0
        self.logits = self.feed(input_ids, keep=True)

    def feed(self, ids, keep):
        if not torch.is_tensor(ids):
            ids = torch.tensor([ids], dtype=torch.long)
        out = self.model(input_ids=ids, past_key_values=self.cache, use_cache=True)
        if keep:
            self.len += ids.shape[1]
        else:
            self.cache.crop(-ids.shape[1])          # transformers >= 5: negative = number of trailing tokens to drop
        return out.logits[0, -1].float()


def _word_beam(tables, run, state, logits, width, maxlen=8):
    """beam over whole-word completions starting at `state`; returns (token list of the best complete vocab word, its score) or None"""
    lp0 = torch.log_softmax(logits, -1)
    firsts = [(float(lp0[t]), [t]) for t in map(int, tables.allowed(state)) if t != tables.eos and tables.begins_word(state, t) is not None]
    firsts.sort(key=lambda x: -x[0])
    hyps = [(lp, toks, tables.advance(state, toks[0])) for lp, toks in firsts[:width]]
    best = None
    for _ in range(maxlen):
        nxt = []
        for lp, toks, st in hyps:
            lph = torch.log_softmax(run.feed(toks, keep=False), -1)
            cont, end = tables.split_allowed(st)
            if tables.is_complete_word(st) and len(end):
                score = lp + float(torch.logsumexp(lph[torch.from_numpy(end)], 0))    # P(word) * P(it ends here)
                if best is None or score > best[1]:
                    best = (toks, score)
            if len(cont):
                c = torch.from_numpy(cont)
                top = torch.topk(lph[c], min(width, len(cont)))
                for v, i in zip(top.values.tolist(), top.indices.tolist()):
                    nxt.append((lp + v, toks + [int(cont[i])], None))
        if not nxt:
            break
        nxt.sort(key=lambda x: -x[0])
        hyps = []
        for lp, toks, _ in nxt[:width]:
            st = tables.advance(state, toks[0])
            for t in toks[1:]:
                st = tables.advance(st, t)
            hyps.append((lp, toks, st))
    return best


@torch.no_grad()
def generate(model, input_ids, tables, width=4, max_new=300, lookahead=True):
    """greedy constrained decoding for a batch-1 HF causal LM with the word-completion lookahead. -> (new token ids, info dict)
    info: tokens, beams (lookahead runs), first_tok_changed (runs whose word starts with a different token than plain greedy), dead_ends"""
    assert input_ids.shape[0] == 1
    run = _Runner(model, input_ids)
    state, gen = Tables.INIT, []
    info = {"beams": 0, "first_tok_changed": 0, "dead_ends": 0}
    force_end = False
    while len(gen) < max_new:
        logits = run.logits
        ids = tables.allowed(state)
        if force_end:
            e = tables.split_allowed(state)[1]
            ids = e if len(e) else ids
            force_end = False
        if len(ids) == 0:
            info["dead_ends"] += 1
            break
        idt = torch.from_numpy(ids)
        t = int(ids[int(torch.argmax(logits[idt]))])
        if t == tables.eos:
            break
        toks = [t]
        if lookahead and width > 1:
            ps = tables.begins_word(state, t)
            if ps is not None and tables.is_incomplete_prefix(ps):
                info["beams"] += 1
                r = _word_beam(tables, run, state, logits, width)
                if r is not None:
                    info["first_tok_changed"] += r[0][0] != t
                    toks = r[0]
                    force_end = True
        for x in toks:
            state = tables.advance(state, x)
        gen += toks
        run.logits = run.feed(toks, keep=True)
    info["tokens"] = len(gen)
    return gen, info


def build_tables(tokenizer, vocab_words=None, eos_token="<|im_end|>", fmt="v4"):
    """tokenizer: model dir containing tokenizer.json, or the tokenizer.json path. vocab_words: allowed caption/layer words (default mini-pixel-art vocab)."""
    import os
    from validate import load_vocab
    path = os.path.join(tokenizer, "tokenizer.json") if os.path.isdir(tokenizer) else tokenizer
    return Tables.build(path, sorted(vocab_words if vocab_words is not None else load_vocab()), eos_token, fmt)


def make_logits_processor(tables, prompt_len):
    return SceneConstraint(tables, prompt_len)
