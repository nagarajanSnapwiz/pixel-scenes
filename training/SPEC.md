# Scene-graph format (SmolLM2 planner output) — v4

(v3 is archived in `SPEC_v3.md`. v4 adds per-object animation, a shape on the far layer, a `faces` relation, `X on far`,
and a canonical direction for left/right and front/behind. Everything else is unchanged from v3.)

The planner reads a free-text description and writes this compact, line-based format.
It never writes coordinates, sizes in pixels, hex colours or seeds — a deterministic compiler does that.

## Grammar
```
setting: <words> | time: <day|night|dawn|dusk> | weather: <clear|rain|snow|fog|storm>
layer <role>: <words>[ ~<shape>]                 # 0+ lines, back to front. role ∈ sky, far, water, ground, wall, floor
                                                 # ~shape REQUIRED on `far`, FORBIDDEN on every other role
obj <id>: <caption>[ x<N>] [<size>] ~<anim>      # 0+ lines (0 only for landscape-only scenes with >=1 layer). id unique. xN = count (2..9). size REQUIRED. anim REQUIRED
rel <id> <relation> <id|layer-role>              # 0+ lines
surround <role>: <caption>[, <caption>]{0,2}     # OPTIONAL extension, 0-4 lines after the rels (see "Surroundings" below). role ∈ far, ceiling, ground, fore
```
Or, if nothing drawable is described (abstract concept, text/logo/UI request, only a named person with no depictable content):
```
none
```

## Rules
- **Size** (required on every obj): real-world size class of ONE instance, in brackets:
  `[tiny]` hand-held or smaller (cup, potion, cat, crab, bird, flower, sword) ·
  `[small]` up to person height (person, knight, dog, chest, plant, chair, lamp) ·
  `[medium]` furniture / vehicle / tree (sofa, table, car, sailboat, palm tree, horse) ·
  `[large]` building or big vehicle (house, ship, truck, bus, big tree) ·
  `[huge]` landmark scale (castle, tower, skyscraper, giant, dragon if described as huge).
  Judge from the text: adjectives like "giant cat" or "tiny house" change the class. Count does not.
- **Animation `~anim`** (required on every obj, after the size): one of `none, breathe, sway, bob, flicker, patrol`.
  Decide from the NOUN (what it physically is) and the prompt's VERBS (what it is doing):
  - living creature (person, animal, monster, robot-character) idle / sitting / standing / sleeping / unspecified → `breathe`
  - living creature that is moving (walking, running, scuttling, flying, swimming, pacing, patrolling, marching, riding off) → `patrol`
  - plants and flexible/hanging things (tree, bush, flower, grass tuft, flag, banner, vine, anything with `rel hang`) → `sway`
  - floating vessels and floaters on water (boat, ship, raft, buoy, a duck/swan afloat) → `bob`
  - light and fire sources (campfire, torch, lamp, candle, lantern, fire, glowing/burning things, neon sign) → `flicker`
  - rigid / inanimate things (chest, rock, sofa, table, house, car, sword, potion, statue) → `none`.
    A statue / painting / toy / model of a living thing is `none` ("statue of a cat" → none); a real sleeping animal is still alive → `breathe`.
  - An object's anim is its own intrinsic motion only; a `none` chest on a `bob` ship still rides the ship (the engine handles that).
- **Far layer** (`layer far: <words> ~<shape>`): the distant horizon band seen BEYOND the ground / water (mountains, hills, dunes, skyline,
  treeline, distant shore). Emit it when the text states OR clearly implies such a backdrop ("in the distance", "on the horizon", a desert /
  city / mountain setting seen outdoors). NOT for: the subject itself ("a sketch of a skyscraper" → obj), close-ups, sports fields or other
  ground surfaces (→ `ground`), a building right next to the subject (→ obj), indoor scenes, a vague "in the background" of a room / portrait /
  street close-up, or things already listed as objs (nearby trees are objs; far only if they are a distant mass). Never also an obj.
  `shape` ∈
  `jagged` (mountains, peaks, cliffs) · `rolling` (hills, dunes, waves of land) · `blocky` (city skyline, buildings, ruins) ·
  `spiky` (forest, treeline, pines) · `flat` (distant shore, plain, low island, horizon line).
- **"X in the distance / on the horizon / far away"** → the thing X is an obj and `rel X on far` (layer targets allowed: on, in, above, under, near).
  This requires a `layer far:` line; if the text names no backdrop type use the best-fitting terrain or `flat`. Only emit `rel X on/near/above far` when the text places X in the distance / on the horizon, not for incidental items.
- **Relations** (closed set): `on, in, hang, under, above, next_to, left_of, behind, near, hold, ride, faces`.
  - `rel A on B` reads "A is on B". `hold` carrying/holding, `ride` riding, `near` vague proximity (beside/by/around/with), `in` inside/contained.
  - `faces` (obj → obj ONLY): `rel knight faces dragon` when stated or clearly implied (facing, looking at, confronting, talking to, fighting face to face).
  - **Canonical direction**: `right_of` and `in_front_of` do NOT exist in v4 training labels. `a right_of b` is written `rel b left_of a`;
    `a in_front_of b` is written `rel b behind a`. A deterministic post-step (`canonical_direction`) rewrites labeller output this way
    (`in_front_of` with a layer-role target is dropped); `validate --v4` rejects the two old names.
  - Only emit relations stated or clearly implied by the text. The subject is an obj id; the target is an obj id or a declared layer role
    (`rel man in water`, `rel cat on floor`, `rel bird above sky`, `rel castle on far`); only `on, in, above, under, near` with layer targets.
- **Captions**: 1–5 words, short noun phrase in the style of mini-pixel-art training captions
  (`red potion bottle`, `side-view knight with sword`, `orange cat`). Optional leading view word:
  `front-view`, `side-view`, `top-down`, `three-quarter-view` (counts toward the 5 words). **Every caption word must be in
  `data/caption_corpora/raw/mini-pixel-art/vocab.json`.**
- **Out-of-vocab subjects** (proper names, brands, franchises, rare nouns) are mapped to the nearest depictable
  in-vocab description (`Pikachu` → `yellow creature`, `Eiffel Tower` → `tall metal tower`).
- **Layer words** must also be in vocab (the compiler renders a sprite of them to pick band colours); the `~shape` token is not vocab-checked.
  A declared `ground` / `floor` / `wall` layer of a hard material (`stone floor`, `crystal rock`, `cobblestone road`, `stone wall`) is
  also *textured* with that sprite (`scene_floor.js`: packed into a seamless tile, drawn in perspective on the ground plane), so name
  the material the surface is made of. Liquids, soft surfaces (grass, sand, snow, dirt, carpet) and wood keep the procedural band.
  `setting` is 1–3 plain lowercase words, need not be in vocab, and may be `none` if unstated; `time` defaults `day`,
  `weather` defaults `clear` — only change them if the text says or clearly implies it.
- Style/medium words (realistic, 4k, watercolor, poster, by <artist>) are dropped.
- **Backdrop vs object**: large surfaces (sky, sea, lake, grass, field, floor, wall, road, sand, snow) are layers, never
  also objs. A distinct bounded thing on them (a rock, a boat, a cliff edge) is an obj.
- **Worn / carried-on-body items** (clothes, hats, armour, glasses) go into the wearer's caption
  (`man in red shorts`, `knight with helmet`), not separate objs. Held items may be separate objs with `hold`.
- **Mixed requests**: if a prompt asks for a logo/sticker/poster/patch but names a drawable subject, label the subject;
  output `none` only when nothing depictable remains.
- ids: lowercase `[a-z][a-z0-9_]{0,11}`, unique. Each layer role at most once; layer text 1–3 words.
  **Landscape-only scenes**: v4 allows 0 objs when there is ≥1 layer ("a wide desert with dunes" → setting + layers only). Never invent objs to fill it; `none` only when nothing drawable at all. Objects ordered roughly by importance in the text. Max 8 obj lines.
- Layers only for backdrop surfaces that the text states or that the setting clearly implies (beach → sky, water, ground).

## Surroundings (optional extension: `surround` lines)
Not in the v4 training labels; the compiler accepts them so a later planner / story model can choose the scene's environment sprites.
```
surround <role>: <caption>[, <caption>]{0,2}
```
- `role` ∈ `far` (small, hazy instances along the horizon; indoors along the back wall) · `ceiling` (hanging from the top edge: caves,
  mines, tunnels, dungeons, interiors; upright sprites are drawn upside down, lamps / lanterns / chandeliers hang on a cord) ·
  `ground` (scattered on the ground plane at several depths, y-sorted with the objects) · `fore` (occasional big dark instances cut
  by the bottom edge). This is the same line as in `SPEC_v5.md`, where the planner learns to write it.
- 1–3 captions per line, comma-separated; each caption 1–4 words, every word in the sprite vocab (same rule as obj captions). They are
  generic, repeatable environment pieces, not the scene's subjects: `crystal rock`, `pine tree`, `bush`, `cactus`, `bookshelf`, `coral`.
- Each role at most once per scene; a scene may have none. The parser accepts them anywhere; the repair step writes them after the
  `rel` lines in the order far, ceiling, ground, fore.
- **If a scene has ANY surround line, the model decides**: the compiler adds no other roles (a scene with only `surround ground:` gets no
  ceiling). Only a scene with no surround line at all gets the compiler's keyword rules (setting + layer words -> biome -> captions,
  `scene_surround.js`), which always emit all of ground / far / fore, plus ceiling for enclosed places.
- Repair: captions lowercased, out-of-vocab words dropped, the last 4 words kept, at most 3 captions; a line with an unknown role, no
  colon, no usable caption, or a role already given is dropped (like any other unrecognised line).
```
setting: mine | time: day | weather: clear
layer ground: rock
obj astronaut: astronaut [small] ~patrol
surround far: crystal rock
surround ceiling: crystal cluster
surround ground: crystal rock, crystal cluster
surround fore: crystal cluster
```

## Example
Input: `a camel walking past a cactus and a campfire, a treasure chest in the sand, desert at dusk with dunes in the distance`
```
setting: desert | time: dusk | weather: clear
layer sky: orange sky
layer far: sand dune ~rolling
layer ground: sand
obj camel: camel [medium] ~patrol
obj cactus: green cactus [small] ~sway
obj fire: campfire [small] ~flicker
obj chest: wooden treasure chest [small] ~none
rel camel near cactus
rel fire next_to chest
rel chest on ground
```
Input: `a knight facing a dragon, a castle on the horizon`
```
setting: none | time: day | weather: clear
layer sky: sky
layer far: hill ~rolling
layer ground: grass
obj knight: side-view knight with sword [small] ~breathe
obj dragon: red dragon [large] ~breathe
obj castle: castle [huge] ~none
rel knight faces dragon
rel castle on far
```
Input: `a wide desert at dawn with tall dunes stretching to the horizon`  (landscape only: 0 objs)
```
setting: desert | time: dawn | weather: clear
layer sky: sky
layer far: sand dune ~rolling
layer ground: sand
```
