# Simulate the laws, learn the system: why physical AI should train itself

*Working draft, 27 Sep 2026. Numbers from LeRealityNet (see `../notes/evidence.md`). Sections
marked [E1], [E2] or [E3] wait on the experiments in `../experiments/plan.md`.*

## Abstract

Physical AI is increasingly trained on synthetic data, and complex installations are increasingly
served by digital twins. We argue that synthetic data and real data teach different things, and
that the difference follows from the physics itself.

The laws of motion are universal, few in parameters and well understood. They can be simulated
exactly, one at a time, in whatever setup suits training best, and a model trained this way
learns them in a form that transfers. A complex system is different: its behaviour comes from
interactions that nobody fully writes down, and a designed digital twin loses fidelity as the
system grows. Its errors are systematic, so a model trained on the twin inherits them, and a runtime
that trusts it is confidently wrong. For that part, the physical system is the better teacher: it is
consistent with itself by construction, and a model running a predict-observe-compare-correct loop
already produces its own training signal.

On a small open testbed that forecasts objects on a conveyor from fused stereo point clouds, we
find the first half of this picture in real data. A model trained only in simulation has the best
typical forecast and the best transfer to another day. A simulator missing the dominant physics
trains a model worse than no model. Unlabelled real recordings teach the particular session within
a few hundred steps and nothing that transfers. Synthetic validation predicts real performance only
when it is cut to the deployment's objects.

We then test the second half in a controlled setting, where a richer simulator plays reality and a
designed simplification plays the twin, and measure where self-training overtakes the twin as
complexity grows [E1]. We conclude that an ideal physical AI model trains itself: it learns the
laws from simulation, keeps them anchored, and learns its system from its own observations in a
small, separate part [E2, E3].

## 1. Introduction

A physical AI system has to know two kinds of things. It has to know the laws: things fall, roll,
slide, bounce and stop, in ways that are the same on every conveyor, in every warehouse. And it has
to know its system: this belt's speed and its surges, this operator's habit of pushing fruit back,
this rail's worn spot. The first kind is universal and compact. The second is particular, sprawling,
and changes over time.

The field's two main sources of training data map onto these two kinds unevenly. Simulation is
excellent at the laws. We understand them well, they have few parameters, and we can generate them
one at a time, with exact labels, in any quantity and any configuration we choose. Real data is
expensive and unlabelled, but it is the only source that contains the system as it actually is.

The prevailing strategy for complex installations is to extend simulation to the whole system: to
build a digital twin. We argue that this strategy fails in a predictable way. A twin is a designed
artefact. Its fidelity to the laws it models can be high, but its fidelity to the system is limited
by what its designers modelled, and that limit tightens as the system grows. The resulting errors
are systematic. More twin data does not average them out; it teaches them.

The alternative is already present in how physical AI runs. A model that tracks the world in a loop
predicts what it will see, observes, compares and corrects. The comparison is a training signal
that needs no labels. A model that learns from it learns its system from the system.

This paper makes that argument precise and tests it.

1. We state the position as a set of testable claims (sections 2-6).
2. We report evidence from a real deployment on a small, open testbed (LeRealityNet): 41 models
   trained on simulation, on unlabelled real recordings, or on both, evaluated on held-out real
   recordings.
3. We test the complex-system claims in a controlled study with ground truth, where we can dial the
   system's complexity and the twin's fidelity [E1].
4. We give a recipe for structured self-training and test which parts of a model should learn from
   its own observations [E2, E3].

## 2. Two kinds of physical knowledge

*(To write: the laws against the system; why the first has few parameters and the second many;
examples from the conveyor. The boundary is a design choice, and we make it explicit.)*

## 3. Synthetic data for the laws

On LeRealityNet, the process model forecasts a fruit's centre 0.5 s ahead from the loop's state.
The real test set is 8 held-out recordings of one session; another session gives a transfer check.

A model trained only in simulation (v3) has a median error of 38-42 mm on the real test, and 26-40
mm on another day. Every arm that trains on real recordings does worse on at least one of these:

- trained on real recordings only: 36-44 mm, and 50-71 mm on another day;
- fine-tuned on real after simulation: 49-50 mm, and 47-65 mm;
- co-trained on both from scratch: 43-55 mm, and 49-122 mm.

The simulation-trained model learned something the real recordings of one session do not contain:
laws that hold on another day.

Breadth matters. Training only on the deployment's scenes (spheres between rails) gives 43-45 mm.
A quarter of the synthetic trajectories gives 41-56 mm, and a sixteenth 46-50 mm. Neither synthetic
benchmark sees the loss.

Validation is the opposite case. Over 25 models never trained on real data, the standard synthetic
benchmark ranks models only weakly the way the real test does (Spearman +0.48). A benchmark cut to
the deployment's objects ranks them well (+0.83); spheres alone give +0.74. Hence **validate
narrow, train broad.**

## 4. The limits of synthetic data: complexity and the digital twin

The same architecture trained on an older simulator, without rolling or guide rails, scores 57-69
mm on the real test: worse than constant velocity, which learns nothing (51.5 mm). A simulator
missing the dominant physics does not just fail to help; it teaches the wrong dynamics.

*(To write: the argument that twin fidelity falls with complexity: design cost, identification
needs system data anyway, errors are systematic. Then [E1]: the crossover as complexity grows,
with ground truth, and the runtime consequence, a miscalibrated surprise signal.)*

## 5. The system as its own teacher

A model trained on five unlabelled real recordings, and nothing else, matches the simulation
model's median on the same session (36-40 mm) and beats its tail (p90 112-124 against 139-151 mm).
It reaches its best within 250-750 training steps, and eleven recordings do no better than five.
The system taught it quickly and without labels.

What it learned is the session. It knows almost no physics (73-103 mm on the synthetic
benchmark), and it transfers worse to another day. Every unstructured way of adding real data to a
simulation-trained model has the same signature: better tail, worse median, worse transfer, and
worse still with more weight on the real data.

*(To write: the loop as a self-supervised learner, and [E1]'s crossover from the self-training
side.)*

## 6. Structured self-training

The only adaptation to real data that helped in LeRealityNet was the smallest: tuning the filter's
process-noise scale on real recordings, one number. It gave the best median (38 mm) and turned a
loss against constant velocity on another day into a win (26 against 29 mm). It changed how much
the model trusts its own predictions on this system and left the laws alone.

*(To write: the principle, laws anchored and system learned in a small separate part; the design
space; [E2] which part; [E3] continual across sessions.)*

## 7. Limits and open questions

*(To write.)*

## 8. Conclusion

*(To write.)*
