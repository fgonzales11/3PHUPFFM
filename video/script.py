# Narration. (id, voice, caption text, spoken text or None, pause after in seconds)
A, B = 'af_heart', 'am_michael'
U = 'three-phase U P F F M'
LINES = [
 # --- cold open
 ('o1', A, "When we picture the power grid, we picture this. Tall towers, long spans, bulk power crossing a continent.", None, .7),
 ('o2', A, "But that isn't the part that reaches your house.", None, .9),
 ('o3', A, "That last stretch is the distribution feeder. Wooden poles, neighborhood transformers, rooftop solar. And it behaves very differently.", None, .7),
 ('t1', A, "This is 3PHUPFFM: a foundation model for unbalanced three-phase power flow.", f"This is {U}: a foundation model for unbalanced, three-phase power flow.", 1.6),
 # --- why
 ('w1', A, "On the big transmission lines, the three phases carry nearly equal load. So engineers can often study one phase, and assume the other two match.", None, .5),
 ('w2', A, "A feeder doesn't allow that shortcut. One street hangs off phase A. The next, off phase B. And rooftop solar pushes power back on some phases, but not on others.", "A feeder doesn't allow that shortcut. One street hangs off phase A. The next, off phase B. And rooftop solar pushes power back on some phases, but not on others.", .5),
 ('w3', A, "So every conductor has to be solved, with the phases coupled together. That calculation is called unbalanced power flow. And planners run it again and again: for every hour, every load level, every new connection.", None, .6),
 ('w4', A, "In May 2026, Microsoft Research introduced GridSFM: a single model, trained across many transmission grids, that can adapt to new ones.", "In May twenty twenty-six, Microsoft Research introduced Grid S F M: a single model, trained across many transmission grids, that can adapt to new ones.", .4),
 ('w5', A, "3PHUPFFM takes that recipe to the other side of the substation.", f"{U} takes that recipe to the other side of the substation.", 1.2),
 # --- how it was made
 ('b0', B, "So how was it built? In four steps.", None, .5),
 ('b1', B, "Step one: feeders. Lots of them. The corpus holds more than five thousand distribution feeders, and about a fifth are held back, so the model can be tested on networks it has never seen.", None, .4),
 ('b2', B, "Version 0.4 adds one thousand and twenty synthetic feeders, for thirty-one primary voltage systems around the world, at both 50 and 60 hertz.", "Version zero point four adds one thousand and twenty synthetic feeders, for thirty-one primary voltage systems around the world, at both fifty and sixty hertz.", .4),
 ('b3', B, "An exact solver labels every case. Ordinary operating points, and cases loaded past the limit on purpose, so the model also learns what failure looks like.", None, .7),
 ('b4', B, "Step two: turn the feeder into a graph. A single bus isn't one point here. Phase A, phase B, phase C, and the neutral each get a node of their own.", "Step two: turn the feeder into a graph. A single bus isn't one point here. Phase A, phase B, phase C, and the neutral each get a node of their own.", .4),
 ('b5', B, "The edges come straight from the network's admittance matrix. So the coupling between phases, and through every transformer, is part of what the model sees.", None, .7),
 ('b6', B, "Step three: give it a head start. Two quick solver iterations produce a rough answer, and the network learns only the correction.", None, .4),
 ('b7', B, "Eight blocks compute that correction. Attention looks across the whole feeder. Message passing follows the wires. All together, just 2.4 million parameters.", "Eight blocks compute that correction. Attention looks across the whole feeder. Message passing follows the wires. All together, just two point four million parameters.", .4),
 ('b8', B, "Out come the voltage on every conductor, and the probability that the power flow converges at all.", None, .7),
 ('b9', B, "Step four: train. The model is graded against the solver's answers, and against Kirchhoff's current law. If the currents at a node don't add up, it pays a penalty.", "Step four: train. The model is graded against the solver's answers, and against Kirkoff's current law. If the currents at a node don't add up, it pays a penalty.", .4),
 ('b10', B, "The version 0.3 run took under five hours, on a single Apple M5 Pro.", "The version zero point three run took under five hours, on a single Apple M five Pro.", 1.2),
 # --- how well it works
 ('r1', B, "So does one set of weights carry over to feeders it has never seen?", None, .4),
 ('r2', B, "On 119 SMART-DS feeders that played no part in training, the average voltage error was 34 millionths of per unit. On a 120-volt outlet, that's about four thousandths of a volt.", "On one hundred and nineteen Smart D S feeders that played no part in training, the average voltage error was thirty-four millionths of per unit. On a one hundred and twenty volt outlet, that's about four thousandths of a volt.", .6),
 ('r3', B, "It has limits. The largest, most heavily loaded feeders are still hard. And on feeders this size, a well-tuned exact solver is still faster.", None, .5),
 ('r4', B, "What you get is one model for every feeder, high accuracy for the same number of solver steps, and an early warning when a case won't solve.", None, 1.2),
 # --- how to use it
 ('u0', A, "Here's how to use it. Everything on screen from here is real model output.", None, .7),
 ('u1', A, "First, predict. Install the package, load the weights from Hugging Face, and point the model at a feeder.", None, .4),
 ('u2', A, "One call returns the voltage on every phase. This network has 1,308 buses, and the prediction lands within one ten-thousandth of per unit of the exact solution, on average.", "One call returns the voltage on every phase. This network has thirteen hundred and eight buses, and the prediction lands within one ten-thousandth of per unit of the exact solution, on average.", 1.0),
 ('u3', A, "Second, stress it. Scale up the load, and watch the voltage sag.", None, .5),
 ('u4', A, "At three and a half times the saved load, the convergence probability drops below one half. The exact solver fails at that same step.", None, .4),
 ('u5', A, "That makes it a useful screen. Near the limit the predicted voltages do drift, so send the close calls to the solver.", None, 1.0),
 ('u6', A, "Third, let the controls act. Voltage regulators step their taps. A capacitor bank switches in. And the lowest voltage on the feeder rises, from 0.975 to 0.991.", "Third, let the controls act. Voltage regulators step their taps. A capacitor bank switches in. And the lowest voltage on the feeder rises, from point nine seven five, to point nine nine one.", .4),
 ('u7', A, "The settled taps and switches match the exact control loop.", None, 1.0),
 ('u8', A, "Fourth, run a whole day. Step the load and the solar through twenty-four hours, and the evening peak appears as a voltage dip at the far end of the feeder.", None, 1.2),
 ('u9', A, "And fifth, bring your own network. The converter reads OpenDSS, CYME, PowerFactory, MATPOWER, and PSS/E files, and checks each one with an exact solve before it saves anything.", "And fifth, bring your own network. The converter reads Open D S S, sime, Power Factory, mat power, and P S S E files, and checks each one with an exact solve before it saves anything.", 1.2),
 # --- close
 ('c1', A, "The code, the weights, the notebooks, and the synthetic feeders are all open, under the MIT license.", "The code, the weights, the notebooks, and the synthetic feeders are all open, under the M I T license.", .4),
 ('c2', A, "Try the demo in your browser, or open the getting-started notebook and build a feeder from scratch.", None, .7),
 ('c3', A, "The tall towers have their foundation model. Now the street outside has one, too.", None, 4.5),
]
