# Scene-graph format v5: surroundings, stories and beats

v5 extends [SPEC.md](SPEC.md) (v4). **Every v4 line keeps its v4 syntax and rules unchanged** (`setting`, `layer`, `obj`, `rel`, `none`,
sizes, `~anim`, `~shape`, captions, vocabulary, canonical direction). v5 adds three line types (`surround`, `beat`, `scene`), lets one
output hold several scenes, and accepts a second kind of input: a multi-sentence story.

One model reads either
- a **scene prompt** (a short picture description, as in v4). Output: one scene = v4 lines + `surround` lines. No beats.
- a **story** (2 to 7 narrative sentences, events told in order). Output: one or more scenes, each = v4 lines + `surround` + `beat` lines.

Parser / validator: `training/validate_v5.py` (wraps `validate.py --v4` per scene).

## Grammar
```
<scene>   := setting-line layer* obj* rel* surround* beat*            (v4 order, then the two new line types)
<output>  := none | <scene> ( "scene" <scene> )*                       (`scene` alone on a line separates scenes; not before the first)

surround <role>: <caption>[, <caption>]{0,2}                 role ∈ far, ceiling, ground, fore   (written in that order)
beat <who>: <motion>[ <patient>][ <rel> <target>] "<verb>" s<N>[ &][ "<text>"]
     who, patient, target := <id>[,<id>]*                      (obj ids of the SAME scene, comma-joined, no spaces)
```

## Surround lines
Decorative sprites the renderer scatters around the scene to make the place read as that place. They are not characters, never
targets of rels or beats, and never duplicate an obj.

| role | what goes there | examples |
|---|---|---|
| `far` | repeated backdrop sprites in the distance (outdoors) or along the back wall (indoors) | `pine tree, wooden house`; `bookshelf, window` |
| `ceiling` | things hanging from / fixed to the top of an **enclosed** space | `stalactite`; `ceiling lamp, wooden beam`; `pipe` |
| `ground` | small things scattered on the ground / floor plane | `grass tuft, pebble`; `seashell, starfish`; `toy block` |
| `fore` | foreground framing sprites close to the camera | `fern, bush`; `reed`; `coral, seaweed`; `wooden crate` |

- 1 to 3 captions per line, comma + space separated, each **1 to 4 words**, lowercase, **every word in the sprite vocab**
  (`mini-pixel-art/vocab.json`, the same check as obj captions), no counts, no view words, no duplicates within a line.
  The sprite model accepts at most 12 caption tokens; 4 words keeps every surround caption far inside that.
- Each role at most once per scene; 0 to 4 surround lines. Zero lines is allowed and is right for `none`, for `setting: none`
  close-ups / single objects / portraits, and for scenes where nothing would be added.
- `ceiling` is the model's call: emit it only for enclosed or roofed spaces (rooms, halls, caves, tunnels, mines, factories, stations,
  ship / train interiors, tents). Never outdoors, never in open water, never in space.
- Captions describe things that plausibly fill the place (open vocabulary: anything the sprite model can draw), not things the text
  says are absent. A caption must not repeat an obj caption of the same scene; a `layer far` band can be complemented by `surround far`
  sprites (band `mountain ~jagged` + sprites `pine tree`).
- Placement: after the rel lines, before the beat lines (the parser is order-tolerant for these two line types; labels are written
  canonically).

## Stories, scenes and actors
- A story output has one scene per **place**: start a new scene (a `scene` line, then a full setting line) when the action moves to a
  different place, or the time of day jumps at the same place ("That night ..."). Most stories are one scene; max 4 scenes.
- Each scene is complete on its own: its own setting, layers, objs, rels, surround and beats.
- **obj ids are actor ids.** Every character (person, animal, robot, creature, vehicle that acts) and every thing a beat refers to is an
  obj in that scene. A character keeps the **same id in every scene** and is re-declared (obj line) in each scene where it appears.
  Named characters use the name as id and a vocab caption: "Rosie the hedgehog" → `obj rosie: hedgehog [tiny] ~breathe`.
  A group that acts together is one obj with a count (`obj ducks: duck x4 [tiny] ~breathe`); members acting separately are separate objs.
- `~anim` on story objs is the **idle** animation (v4 classes by noun: creatures `breathe`, plants `sway`, fire `flicker`, floating
  vessels `bob`, rigid things `none`). `~patrol` is never used in stories: motion comes from beats.
- Max 8 obj lines per scene (v4 rule); 0 to 12 beats per scene.

## Beat lines
```
beat fox: sneak toward rabbit "creep" s0
beat rabbit: hop flee fox "hop away" s1
beat fox: run chase rabbit "chase" s1 &
beat owl: say at fox "ask" s2 "who goes there?"
beat bear: carry honey to cave "carry" s3
beat rosie: give apple to tom "hand" s4
```
Fields, in order:
1. **who**: obj ids of the true agent(s), comma-joined (`fox,rabbit` when both do it).
2. **motion**: exactly one primitive from the motion set below (pixel-scenes owned; `other` when nothing fits).
3. **patient** (optional): obj id(s) directly handled by the action. Only with `carry give push pull throw eat work touch fight other`.
4. **rel target** (optional): one relation from the rel set and its target obj id(s).
5. **"verb"**: the story's own verb, lemmatised, lowercase, 1 to 3 words incl. a particle (`"creep"`, `"run off"`, `"pick up"`,
   `"scurry"`). For speech: the speech verb (`"say"`, `"ask"`, `"whisper"`, `"shout"`, `"bark"`).
6. **s<N>**: 0-based index of the story sentence the action is told in (indexing below), counted across the whole story (not per scene).
7. **&** (optional sync flag): the beat starts together with the previous beat ("as", "while", "at the same time", one clause with
   two simultaneous actors, a speech tag over an action). Without it a beat starts after the previous one finishes.
8. **"text"** (optional, only for `say` / `think`): the spoken / thought words, lowercase, at most 8 words (shorten longer lines),
   no double quotes inside. Animal sounds and speech without quoted content get no text.

Beats are listed in the order the events happen (normally the narration order). The renderer plays them in list order.

### Motion primitives (43)
Locomotion: `stand walk run sneak hop jump fly swim climb roll drive float fall enter exit`
Posture / state: `sit lie sleep crouch rear alert wait hide`
Attention: `look turn`
Interaction: `eat carry give push pull throw touch fight work`
Expression: `dance say think emote`
Magic / change: `appear vanish grow shrink`
Fallback: `other`

Mapping notes (the verb keeps the nuance, the primitive is what the renderer can animate):
walk = stroll, wander, march, trot, waddle, go, come, return · run = dash, gallop, race, sprint, scurry, rush, hurry · sneak = creep, crawl,
tiptoe, slink, stalk · hop = bounce, skip, frolic, play (romp) · jump = leap, pounce, dive (into) · fly = soar, glide, flutter, swoop ·
swim = paddle, dive (under water) · drive = ride, cycle, sail, steer, skate, ski (actor moves with a vehicle / mount / board; a vehicle
that moves by itself also `drive`) · float = drift, bob, hover · fall = tumble, slip, trip, collapse · roll = roll, spin, tumble along ·
sit / lie / sleep / crouch (duck, kneel, bow) · rear = rear up, stand on hind legs · alert = freeze, perk up, wake up, startle, listen ·
wait = stay, pause, linger · hide = hide, take cover · look = look, watch, peek, sniff, search, notice · turn = turn around, face ·
eat = eat, drink, graze, nibble, bite (food) · carry = carry, hold, pick up, grab, catch, take, bring, collect · give = give, hand, offer,
share · push / pull = push, shove, nudge / pull, drag, tug · throw = throw, toss, drop, kick (an object) · touch = hug, kiss, pat, pet,
nuzzle, tickle, poke, high-five · fight = fight, attack, wrestle, hit, bite (a creature) · work = build, cook, dig, read, write, paint,
fix, clean, plant, sew, type, play (an instrument) · dance = dance, twirl, spin around · say = say, ask, shout, whisper, sing, call,
bark, roar, hoot, meow · think = think, wonder, imagine, dream, remember · emote = laugh, cry, smile, cheer, wave, nod, gasp, shiver,
sigh, clap, frown · appear / vanish = appear, pop up, materialise / disappear, fade · grow / shrink = magic size change ·
enter / exit = come in / into the scene, arrive / leave the scene, go out of view.

Changes to the starting list (38 → 43), each because frequent story verbs otherwise had no honest primitive:
`throw` (an object leaves the actor without a recipient: not give, not push), `touch` (brief contact with a target: hug, pat, nuzzle;
very common in children's stories), `work` (in-place busy action on a thing: cook, build, dig, read, paint, play piano; people and
robot stories are full of these), `emote` (visible feeling with no locomotion: laugh, cry, wave, cheer), `other` (required fallback).
Nothing was removed: `rear` stays for compatibility with the animal-rigs pose set.

### Rel set (9)
`chase` pursue a target that moves away · `follow` go after / behind a leader · `flee` escape from a threat (target = the threat) ·
`toward` approach without necessarily reaching · `away` move away from a target (no threat) · `to` go to / into / behind a destination
and arrive (also give ... to, bring ... to) · `at` directed at a target without travelling (look at, bark at, throw at, say to, wave at) ·
`with` together with a companion (walk with, dance with, play with) · `on` onto / on top of / riding (jump onto the log, climb the tree,
sit on the bench, ride the horse).
Targets are obj ids of the same scene. Places that matter as a goal ("ran into the cave") are declared as objs; a destination outside
the scene (left for home, ran off) is not a target: use `exit`.

### What gets a beat
- One beat per visible action of a character, including actions in "and"-chains, subordinate clauses ("as the fox crept closer"),
  participles ("..., wagging its tail") and speech tags.
- **Negated or hypothetical actions get no beat**: "did not run", "never jumped", "wanted to fly", "hoped / planned / decided to",
  "could / would / should / might", "if ...", imperatives inside dialogue ("Run!"), questions about actions. A clearly visible attempt
  does get a beat ("tried to climb the tree" → `climb`). Aspect verbs are transparent ("began to run", "kept running" → `run`;
  "stopped running" → `stand`).
- **Passive voice keeps the true agent**: "the mouse was chased by the cat" → `beat cat: run chase mouse "chase" s0`. An agentless
  passive whose agent is clear from context uses that agent; if the agent is no obj (wind, waves) the patient gets the motion it
  undergoes ("the boat was carried by the waves" → `beat boat: float "carry" sN`); otherwise no beat.
- Pronouns, epithets and synonyms resolve to the obj id they refer to ("the little hedgehog", "she", "the prickly one" → `rosie`).
- States are not beats ("was hungry", "lived in a den", "loved apples"), except postures and visible feelings ("sat", "was sleeping",
  "smiled").
- **Unknown motion**: if no primitive fits, `other` with the verb kept (`beat robot: other "juggle" s2`), so the renderer can flag it.

## Sentence index rule
Sentences are split (deterministically, `v5_common.split_sentences`) after `.`, `!` or `?` (plus any closing quote / bracket) when
followed by whitespace and then an uppercase letter, digit or opening quote, never after `Mr. Mrs. Ms. Dr. St. Prof. Mt.`, and never
between a quotation ending in `.` `!` `?` and its speech tag (a speech verb from `v5_common.SPEECH_VERBS` within the next 5 words).
So `"Who goes there?" asked the owl.` and `"Hey, that's mine!" Rosie shouted.` are one sentence each; `"Run!" The fox ran.` is two.
`s<N>` counts from 0 over the whole story. A JS port for the renderer needs only these three rules.

## Validation (validate_v5.py)
Per scene: the v4 lines must pass `validate(version=4)` (same as v4 labels). Then: surround role / count / caption length / vocab /
duplicate checks; beat syntax, motion ∈ set, rel ∈ set, patient only with the listed motions, every id declared as an obj in the same
scene, `s<N>` within the story's sentence count (when known), non-decreasing sentence index is NOT required (flashbacks), text only on
say / think, `&` not on the first beat of a scene, no `~patrol` in stories. A scene prompt output must have no beats and no `scene` line.

## Examples
Scene prompt: `a candle-lit wizard's study with a cat sleeping on a pile of books`
```
setting: wizard study | time: night | weather: clear
layer wall: stone wall
layer floor: wooden floor
obj cat: black cat [tiny] ~breathe
obj books: book x4 [tiny] ~none
obj candle: candle [tiny] ~flicker
rel cat on books
surround far: bookshelf, potion bottle
surround ceiling: wooden beam, hanging lantern
surround ground: scroll
```
One-scene story: `Rosie the hedgehog crept toward the shiny apple. A crow swooped down and grabbed it first. "Hey, that's mine!" Rosie
shouted. The crow did not listen and flew off.`
```
setting: orchard | time: day | weather: clear
layer sky: sky
layer ground: grass
obj rosie: hedgehog [tiny] ~breathe
obj crow: black crow [tiny] ~breathe
obj apple: shiny red apple [tiny] ~none
surround far: apple tree
surround ground: grass tuft, fallen leaf
beat rosie: sneak toward apple "creep" s0
beat crow: fly to apple "swoop down" s1
beat crow: carry apple "grab" s1
beat rosie: say at crow "shout" s2 "hey, that's mine!"
beat crow: fly "fly off" s3
```
(`did not listen` → no beat.)

Two-scene story: `Captain Mo steered his little boat across the bay. A seal swam beside him. At the lighthouse, Mo climbed the
stairs while the seal waited below. He waved at the seal from the top.`
```
setting: bay | time: day | weather: clear
layer sky: sky
layer water: sea
obj mo: sailor [small] ~breathe
obj boat: small boat [medium] ~bob
obj seal: gray seal [small] ~breathe
rel mo in boat
rel boat on water
surround far: island, lighthouse
surround fore: buoy
beat mo: drive on boat "steer" s0
beat seal: swim with mo "swim" s1
scene
setting: lighthouse | time: day | weather: clear
layer sky: sky
layer ground: rock
obj mo: sailor [small] ~breathe
obj seal: gray seal [small] ~breathe
obj house: lighthouse [huge] ~none
surround far: rock
surround ground: seaweed, seashell
beat mo: climb on house "climb" s2
beat seal: wait "wait" s2 &
beat mo: emote at seal "wave" s3
```
