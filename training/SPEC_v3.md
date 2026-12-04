# Scene-graph format (SmolLM2 planner output) — v3

The planner reads a free-text description and writes this compact, line-based format.
It never writes coordinates, sizes, hex colours or seeds — a deterministic compiler does that.

## Grammar
```
setting: <words> | time: <day|night|dawn|dusk> | weather: <clear|rain|snow|fog|storm>
layer <role>: <words>          # 0+ lines, back to front. role ∈ sky, far, water, ground, wall, floor
obj <id>: <caption>[ x<N>] [<size>]   # 1+ lines. id unique. xN = count (2..9). size REQUIRED, in brackets
rel <id> <relation> <id|layer-role>   # 0+ lines
```
Or, if nothing drawable is described (abstract concept, text/logo/UI request, only a named person with no depictable content):
```
none
```

## Rules
- **Size** (v3, required on every obj): real-world size class of ONE instance, in brackets:
  `[tiny]` hand-held or smaller (cup, potion, cat, crab, bird, flower, sword) ·
  `[small]` up to person height (person, knight, dog, chest, plant, chair, lamp) ·
  `[medium]` furniture / vehicle / tree (sofa, table, car, sailboat, palm tree, horse) ·
  `[large]` building or big vehicle (house, ship, truck, bus, big tree) ·
  `[huge]` landmark scale (castle, tower, skyscraper, giant, dragon if described as huge).
  Judge from the text: adjectives like "giant cat" or "tiny house" change the class. Count does not.
- **Captions**: 1–5 words, short noun phrase in the style of mini-pixel-art training captions
  (`red potion bottle`, `side-view knight with sword`, `orange cat`). Optional leading view word:
  `front-view`, `side-view`, `top-down`, `three-quarter-view`. **Every caption word must be in
  `data/caption_corpora/raw/mini-pixel-art/vocab.json`.**
- **Out-of-vocab subjects** (proper names, brands, franchises, rare nouns) are mapped to the nearest depictable
  in-vocab description (`Pikachu` → `yellow creature`, `Eiffel Tower` → `tall metal tower`).
- **Layer words** must also be in vocab (the compiler renders a sprite of them to pick band colours).
  `setting` is 1–3 plain lowercase words, need not be in vocab, and may be `none` if unstated; `time` defaults `day`,
  `weather` defaults `clear` — only change them if the text says or clearly implies it.
- Style/medium words (realistic, 4k, watercolor, poster, by <artist>) are dropped.
- **Relations** (closed set): `on, in, hang, under, above, next_to, left_of, right_of, behind, in_front_of, near, hold, ride`.
  Only emit relations stated or clearly implied by the text. The subject must be an obj id; the target is an obj id
  or a declared layer role (`rel man in water`, `rel cat on floor`, `rel bird above sky`) — use a layer target to say
  which backdrop surface an object stands on / floats in, and only `on, in, above, under, near` with layer targets.
- **Backdrop vs object**: large surfaces (sky, sea, lake, grass, field, floor, wall, road, sand, snow) are layers, never
  also objs. A distinct bounded thing on them (a rock, a boat, a cliff edge) is an obj.
- **Worn / carried-on-body items** (clothes, hats, armour, glasses) go into the wearer's caption
  (`man in red shorts`, `knight with helmet`), not separate objs. Held items may be separate objs with `hold`.
- **Mixed requests**: if a prompt asks for a logo/sticker/poster/patch but names a drawable subject, label the subject;
  output `none` only when nothing depictable remains.
- The view word counts toward the 5-word caption limit. ids: lowercase `[a-z][a-z0-9_]{0,11}`, unique.
  Each layer role at most once; layer text 1–3 words. A backdrop-only scene must still have ≥1 obj.
- Objects ordered roughly by importance in the text. Max 8 obj lines.
- Layers only for backdrop surfaces that the text states or that the setting clearly implies (beach → sky, water, ground).

## Example
Input: `two cats sleeping on a red couch next to a lamp in a cozy living room at night`
```
setting: living room | time: night | weather: clear
layer wall: wall
layer floor: wooden floor
obj cats: orange cat x2 [tiny]
obj couch: red sofa [medium]
obj lamp: floor lamp [small]
rel cats on couch
rel lamp next_to couch
```
