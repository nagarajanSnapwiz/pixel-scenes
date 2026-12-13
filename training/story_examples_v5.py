"""Hand-written SPEC v5 story examples for the story labeller prompt (every one passes validate_v5 kind=story; checked at import by
label_story_v5.check_examples)."""

STORY_EXAMPLES = [
    # passive-free basics, dialogue, negation, names
    ('Rosie the hedgehog crept toward the shiny apple. A crow swooped down and grabbed it first. "Hey, that\'s mine!" Rosie shouted. '
     'The crow did not listen and flew off.',
     """setting: orchard | time: day | weather: clear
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
beat crow: fly "fly off" s3"""),
    # group vs member, agent that is no obj (wind), modal + "could not" -> no beat, carry
    ("Three ducklings waddled behind their mother to the lake. The smallest one was pushed into the water by a gust of wind. "
     "It wanted to climb back out, but it could not. Mother Duck swam over and carried it to the shore on her back.",
     """setting: lake | time: day | weather: clear
layer sky: sky
layer water: lake
layer ground: grass
obj mother: duck [tiny] ~breathe
obj ducklings: duckling x2 [tiny] ~breathe
obj small: small duckling [tiny] ~breathe
surround far: willow tree
surround ground: grass tuft, flower
surround fore: reed
beat ducklings,small: walk follow mother "waddle" s0
beat small: fall "push" s1
beat mother: swim toward small "swim over" s3
beat mother: carry small "carry" s3"""),
    # present tense, odd verb -> work, simultaneous (&), think with text, give, animal sound
    ("In the busy workshop, a little robot polishes a brass teapot. As it works, a gray cat jumps onto the table. "
     "The robot wonders what the cat wants. It hands the cat a fish, and the cat purrs happily.",
     """setting: workshop | time: day | weather: clear
layer wall: wooden wall
layer floor: wooden floor
obj robot: little robot [small] ~breathe
obj cat: gray cat [tiny] ~breathe
obj teapot: brass teapot [tiny] ~none
obj table: wooden table [medium] ~none
obj fish: fish [tiny] ~none
rel teapot on table
surround far: shelf, toolbox
surround ceiling: wooden beam, pipe
surround ground: gear, wrench
beat robot: work teapot "polish" s0
beat cat: jump on table "jump" s1 &
beat robot: think "wonder" s2 "what does the cat want?"
beat robot: give fish to cat "hand" s3
beat cat: say "purr" s3"""),
    # joint actors, modal (no beat), state (no beat), "did not stop until they reached" -> reach happens
    ("Maya and her grandpa walked along the snowy path. She wanted to build a snowman, but he was too tired. "
     "They did not stop until they reached the cabin. Grandpa opened the door, and Maya ran inside.",
     """setting: snowy forest | time: day | weather: snow
layer sky: gray sky
layer far: pine tree ~spiky
layer ground: snow
obj maya: girl [small] ~breathe
obj grandpa: old man [small] ~breathe
obj cabin: wooden cabin [large] ~none
surround far: snowy pine tree
surround ground: footprint, stump
beat maya,grandpa: walk "walk" s0
beat maya,grandpa: walk to cabin "reach" s2
beat grandpa: work "open" s3
beat maya: run to cabin "run inside" s3"""),
    # passive with agent, chase / flee, pronoun chain, vehicle as actor
    ("The mouse was chased across the kitchen by a hungry cat. It squeezed under the fridge and hid there. "
     "The cat waited by the fridge for a long time. Finally it gave up and walked away.",
     """setting: kitchen | time: day | weather: clear
layer wall: kitchen wall
layer floor: tile floor
obj mouse: gray mouse [tiny] ~breathe
obj cat: hungry cat [tiny] ~breathe
obj fridge: fridge [medium] ~none
surround far: kitchen cabinet, window
surround ceiling: ceiling lamp
surround ground: crumb
beat cat: run chase mouse "chase" s0
beat mouse: hide to fridge "squeeze under" s1
beat cat: wait at fridge "wait" s2
beat cat: walk away fridge "walk away" s3"""),
    # three scenes (place changes), vehicle actor, group, odd verb -> other, ids persist
    ("A red fire truck raced down the city street and stopped at the bread shop. Inside, a firefighter sprayed water on the flames "
     "while the baker hid behind the counter. Later, back at the fire station, the whole crew juggled donuts to celebrate.",
     """setting: city street | time: day | weather: clear
layer sky: sky
layer far: city building ~blocky
layer ground: road
obj truck: red fire truck [large] ~none
obj shop: bread shop [large] ~none
surround far: street lamp, tree
surround ground: manhole
beat truck: drive to shop "race" s0
beat truck: stand at shop "stop" s0
scene
setting: bread shop | time: day | weather: clear
layer wall: brick wall
layer floor: tile floor
obj fighter: firefighter [small] ~breathe
obj baker: baker [small] ~breathe
obj fire: fire [small] ~flicker
obj counter: counter [medium] ~none
surround far: bread shelf, oven
surround ceiling: ceiling lamp
beat fighter: work fire "spray" s1
beat baker: hide to counter "hide" s1 &
scene
setting: fire station | time: day | weather: clear
layer wall: brick wall
layer floor: concrete floor
obj crew: firefighter x4 [small] ~breathe
obj donuts: donut x5 [tiny] ~none
surround far: fire truck, ladder
surround ceiling: ceiling lamp
beat crew: other donuts "juggle" s2"""),
    # two scenes, same ids, climb on, sync, emote at
    ("Captain Mo steered his little boat across the bay. A seal swam beside him. At the lighthouse, Mo climbed the stairs while the "
     "seal waited below. He waved at the seal from the top.",
     """setting: bay | time: day | weather: clear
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
beat mo: emote at seal "wave" s3"""),
]
