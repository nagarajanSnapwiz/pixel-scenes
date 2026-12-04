"""Vocab- and grammar-constrained decoding for the SPEC v3 scene-graph format (token-level logit masking).

A character-level state machine over the grammar is walked jointly with a trie of the tokenizer's token strings, so every
token (including merged / multi-token spellings such as ' aqu' + 'arium') is allowed iff all its characters keep the machine alive.
Masks are computed lazily per machine state and cached; the token tables are built once per tokenizer.

Mirror of webapp/pixel-scene/scene_constraint.js -- keep the two in sync.

PUBLIC API (stable)
    from constrained import build_tables, make_logits_processor, SceneConstraint, Tables
    tables = build_tables("path/to/model_dir_or_tokenizer.json")   # once per tokenizer (~0.4 s); vocab defaults to validate.load_vocab()
    proc = make_logits_processor(tables, prompt_len)               # one per generate() call; prompt_len = input_ids.shape[1]
    model.generate(**enc, do_sample=False, eos_token_id=tables.eos,
                   logits_processor=LogitsProcessorList([proc]))   # batch size 1, greedy only
  Lower level: tables.allowed(state) -> np.int64 array of legal token ids; tables.advance(state, token_id) -> new state (None if illegal);
  tables.INIT is the start state; tables.eos_ok(state). Use these to build a mask function for any other runtime (ONNX, MLX, llama.cpp ...).
  The tokenizer must be a byte-level BPE tokenizer.json (SmolLM2 / GPT-2 style) containing the <|im_end|> added token (EOS).
  Masks are cached inside `tables`; reuse one Tables object across items for speed (cold ~290 ms/item, warm ~57 ms/item on 135M greedy).

Grammar enforced:
  first line  `setting: <1-3 words> | time: <closed set> | weather: <closed set>`   or the single line `none`
  `layer <unused role>: <1-3 vocab words>`   (only before the first obj)
  `obj <id>: <1-5 vocab words>[ x2..x9] [<size>]`   id = [a-z][a-z0-9_]{0,11}, unique, not a relation word / `none` / declared layer role; <= 8 objs
  `rel <declared id> <relation> <declared id | declared layer role (on/in/above/under/near only)>`   no duplicate / self rels, only after objs
  EOS only after >= 1 complete obj line (or after `none`).
Dead ends are avoided by construction; if a mask is ever empty the logits are left untouched and `dead_ends` is incremented.
"""
import json
import numpy as np
import torch
from transformers import LogitsProcessor
from validate import TIMES, WEATHERS, ROLES, RELATIONS, SIZES, MAX_OBJS, LAYER_RELATIONS, CAP_MAX_WORDS, LAYER_MAX_WORDS, SETTING_MAX_WORDS

ID_MAX = 12
LAYER_REL_SET = frozenset(LAYER_RELATIONS)
LETTERS = frozenset("abcdefghijklmnopqrstuvwxyz")
IDREST = frozenset("abcdefghijklmnopqrstuvwxyz0123456789_")
SETREST = frozenset("abcdefghijklmnopqrstuvwxyz'-")
DIGITS29 = frozenset("23456789")
KEYWORDS = ("layer ", "obj ", "rel ")
LIT = {"hdr_time": "| time: ", "hdr_wea": " | weather: ", "cnt": " [", "colon": ": ", "layer_colon": ": "}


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

    def __init__(self, token_strings, vocab_words, eos_id):
        self.eos = eos_id
        self.n_vocab = len(token_strings)
        # token trie (token strings are plain ASCII, newline allowed; others are never legal)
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
        # ctx-free masks (word states) assume no token continues with non-space chars after a '\n'
        for s in token_strings:
            if s and "\n" in s:
                assert s.split("\n")[-1].strip() == "" or s.split("\n", 1)[1] == "", repr(s)
        # vocab-word trie
        self.wk = [{}]; self.wt = [False]
        for w in vocab_words:
            n = 0
            for ch in w:
                nxt = self.wk[n].get(ch)
                if nxt is None:
                    nxt = len(self.wk); self.wk.append({}); self.wt.append(False); self.wk[n][ch] = nxt
                n = nxt
            self.wt[n] = True
        # contexts (interned): (ids, roles, rels)
        self.ctxs = [((), (), frozenset())]
        self.ctx_idx = {self.ctxs[0]: 0}
        self._ctx_cache = {}
        self.masks = {}

    @staticmethod
    def build(tokenizer_json, vocab_words, eos_token="<|im_end|>"):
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
        return Tables(strs, list(vocab_words), eos)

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
        if rel in LAYER_REL_SET:
            t += [x for x in roles if (subj, rel, x) not in rels]
        return t

    def _rel_opts(self, c, subj):
        key = ("r", c, subj)
        if key not in self._ctx_cache:
            self._ctx_cache[key] = [r for r in RELATIONS if self._targets(c, subj, r)]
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
        if kind == "role": return [r for r in ROLES if r not in roles]
        if kind == "subj": return self._subj_opts(c)
        if kind == "rel": return self._rel_opts(c, aux)
        if kind == "tgt": return self._targets(c, aux[0], aux[1])
        if kind == "kw": return self.kw_opts(c)
        raise KeyError(kind)

    def id_ok(self, s, c):
        ids, roles, rels = self.ctxs[c]
        return s not in ids and s not in roles and s not in RELATIONS and s != "none"

    # ---------------------------------------------------------------- the character machine
    # states are tuples; see module docstring. mode strings: START NONE SETW SETSP LIT CL ID W OBJEND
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
        if m == "SETW":                       # (SETW, nw (words started), 0/1, ctx)
            nw = st[1]                        # no word-length cap (keeps the number of distinct states small)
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
            # a complete option followed by the follow-literal's first char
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
        if m == "W":                          # (W, kind, nw, node (-1 = word start, -2 = lone x), xc, ctx)
            kind, nw, node, xc, c = st[1], st[2], st[3], st[4], st[5]
            M = CAP_MAX_WORDS if kind == "cap" else LAYER_MAX_WORDS
            if node == -1:
                if ch in self.wk[0] and nw < M:
                    return ("W", kind, nw, self.wk[0][ch], kind == "cap" and nw >= 1 and ch == "x", c)
                if kind == "cap" and nw >= 1:
                    if ch == "x":
                        return ("W", kind, nw, -2, True, c)
                    if ch == "[":
                        return ("CL", "size", "", None, c)
                return None
            if node >= 0 and ch in self.wk[node]:
                return ("W", kind, nw, self.wk[node][ch], False, c)
            if xc and ch in DIGITS29:
                return ("LIT", "cnt", 0, c)
            if node >= 0 and self.wt[node]:
                if ch == " " and ((kind == "cap" and nw + 1 <= M) or (kind == "lay" and nw + 1 < M)):
                    return ("W", kind, nw + 1, -1, False, c)
                if ch == "\n" and kind == "lay":
                    return ("CL", "kw", "", None, c)
            return None
        if m == "OBJEND":
            return ("CL", "kw", "", None, st[1]) if ch == "\n" else None
        raise KeyError(m)

    def _after_lit(self, name, c):
        if name == "hdr_time": return ("CL", "time", "", None, 0)
        if name == "hdr_wea": return ("CL", "weather", "", None, 0)
        if name == "cnt": return ("CL", "size", "", None, c)
        if name == "colon": return ("W", "cap", 0, -1, False, c)           # after an obj id
        if name == "layer_colon": return ("W", "lay", 0, -1, False, c)
        raise KeyError(name)

    def _follow(self, kind, prefix, aux, c, ch):
        """state after the closed-set value `prefix` and the first char of the follow literal, else None"""
        if kind == "time": return ("LIT", "hdr_wea", 1, 0) if ch == " " else None
        if kind == "weather": return ("CL", "kw", "", None, 0) if ch == "\n" else None
        if kind == "size": return ("OBJEND", c) if ch == "]" else None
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
        m = st[0]
        if m == "NONE" or m == "OBJEND":
            return True
        if m == "CL":
            kind, prefix, aux, c = st[1], st[2], st[3], st[4]
            if kind == "kw":
                return prefix == "" and len(self.ctxs[c][0]) >= 1
            if kind == "tgt":
                return prefix in self.cl_opts(kind, aux, c)
        return False

    def mask_key(self, st):
        m = st[0]
        if m in ("START", "NONE", "SETW", "SETSP"):
            return st
        if m == "W":
            return st[:5]
        if m == "LIT":
            return st[:3]
        if m == "CL":
            return st[:4] if st[1] in ("time", "weather", "size") else st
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


class SceneConstraint(LogitsProcessor):
    """Greedy / batch-1 logits processor. Create one per generate() call."""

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


def build_tables(tokenizer, vocab_words=None, eos_token="<|im_end|>"):
    """tokenizer: a model dir containing tokenizer.json, or the tokenizer.json path. vocab_words: iterable of allowed caption/layer words
    (default: the mini-pixel-art vocab via validate.load_vocab())."""
    import os
    from validate import load_vocab
    path = os.path.join(tokenizer, "tokenizer.json") if os.path.isdir(tokenizer) else tokenizer
    return Tables.build(path, sorted(vocab_words if vocab_words is not None else load_vocab()), eos_token)


def make_logits_processor(tables, prompt_len):
    return SceneConstraint(tables, prompt_len)
