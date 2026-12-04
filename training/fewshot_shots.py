SYSTEM = "Convert the scene description into a scene graph."
INSTR = " Add a `layer far:` line for any distant backdrop the text mentions."
SHOTS = [
 ("a lone camel walking across the desert with tall dunes behind it",
  "setting: desert | time: day | weather: clear\nlayer sky: sky\nlayer far: sand dune\nlayer ground: sand\nobj camel: brown camel [medium]\nrel camel on ground"),
 ("a man sitting on a bench looking at the city skyline at night",
  "setting: city | time: night | weather: clear\nlayer sky: night sky\nlayer far: city building\nobj man: man [small]\nobj bench: wooden bench [medium]\nrel man on bench"),
 ("a girl holding a red umbrella in the rain",
  "setting: street | time: day | weather: rain\nobj girl: girl [small]\nobj umbrella: red umbrella [small]\nrel girl hold umbrella"),
]
def sys_b():
    s = SYSTEM + "\n\nExamples:"
    for u, a in SHOTS:
        s += f"\n\nInput: {u}\nOutput:\n{a}"
    return s
def msgs(cond, text):
    if cond == "a": return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}]
    if cond == "b": return [{"role": "system", "content": sys_b()}, {"role": "user", "content": text}]
    if cond == "c":
        m = [{"role": "system", "content": SYSTEM}]
        for u, a in SHOTS: m += [{"role": "user", "content": u}, {"role": "assistant", "content": a}]
        return m + [{"role": "user", "content": text}]
    if cond == "d": return [{"role": "system", "content": SYSTEM + INSTR}, {"role": "user", "content": text}]
