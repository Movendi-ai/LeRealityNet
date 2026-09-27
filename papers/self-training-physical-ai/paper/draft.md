# Simulate the laws, learn the system: why physical AI should train itself

*Working draft, 27 Sep 2026. Numbers from LeRealityNet (see `../notes/evidence.md`). Sections
marked [E1], [E2] or [E3] wait on the experiments in `../experiments/plan.md`.*

*Citations are keys into `refs.md`.*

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
excellent at the laws, and training on it, widened by randomization, is how much of robotics now
crosses the reality gap [Tobin2017, Peng2018, NVIDIA2025]. We understand them well, they have few parameters, and we can generate them
one at a time, with exact labels, in any quantity and any configuration we choose. Real data is
expensive and unlabelled, but it is the only source that contains the system as it actually is.

The prevailing strategy for complex installations is to extend simulation to the whole system: to
build a digital twin [Grieves2017]. We argue that this strategy fails in a predictable way. A twin is a designed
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

![Figure 1](figures/fig1_schematic.png)

*Figure 1 (schematic, not data). Forecast error on the real system against the part of the system
a twin does not model. A model trained on the twin (blue) knows the laws exactly and inherits the
twin's bias, which grows with what the twin leaves out and does not shrink with more twin data. A
model self-trained on the system (orange) has no such bias, but learns the laws and the system from
few observations, and its variance falls as observations accumulate (dashed), moving the crossover
c\* toward simpler systems. A structured model (purple) takes the laws from simulation and learns
only a small system part from the system, and is below both. Section 4 argues the twin's curve,
section 5 the self-trained one, section 6 the structured one; E1 measures them (section 4.3).*

## 2. Two kinds of physical knowledge

We call a piece of physical knowledge a **law** if its form holds across installations, with a
few parameters whose values a model can infer on the fly, and part of the **system** if it does
not. The definition is operational: whether a model has learned laws or a system can be tested by
moving it to another installation, or to the same one on another day.

On a conveyor, the laws are gravity, contact and restitution, Coulomb friction, rolling without
slipping, and the guide rails as walls. In our simulator they take a handful of scalars per
object-surface pair (gravity, friction, restitution, rolling resistance, the belt's speed) plus the
geometry. Their values differ from one installation to the next, and our models are never told
them: they infer them from the last half second of motion. Three properties make them the right material for simulation:

- **They are understood.** Each has a textbook model, long validated.
- **They are separable.** Each can be simulated alone, in isolation from the others, and combined.
  A training set can give each law the coverage it needs: every friction value, every bounce
  angle, far more rolling than a real belt would ever show.
- **They are compact.** A few parameters span the whole family, so randomizing them covers every
  installation the model will meet. People appear to carry such a simulator of them, run with
  noisy parameters, for their own intuitive physics [Battaglia2013].

The system is everything else. A belt surges when its motor is loaded and stalls when a crate
catches. A spill leaves a sticky patch in one place, wear a slippery one in another. A batch of
fruit is out of round, so each rolls with its own wobble. An operator pushes fruit back into the
channel at a rhythm that is that operator's own. None of it is universal, all of it is specific, and much of it
changes over weeks. Its description is not a few scalars but functions of position, of time and of
people.

The boundary between the two is a design choice. We draw it where the physics is understood and
invariant, and we test where we drew it by the transfer test above.

A useful way to write this down: the acceleration a model must predict is
`a = f_L(s; θ_L) + f_S(s, t; θ_S)`. Here `f_L` is the laws, with few parameters `θ_L`, and `f_S` is
the system, with many parameters `θ_S` that are specific to the installation and drift in time.
Every data source is a statement about which part of `f` it can teach.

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
the deployment's objects ranks them well (+0.83); spheres alone give +0.74. The measure is Kadian
et al.'s sim-to-real correlation, applied here to learned dynamics [Kadian2020]. Hence **validate
narrow, train broad.**

## 4. The limits of synthetic data: complexity and the digital twin

The same architecture trained on an older simulator, without rolling or guide rails, scores 57-69
mm on the real test: worse than constant velocity, which learns nothing (51.5 mm). A simulator
missing the dominant physics does not just fail to help; it teaches the wrong dynamics.

### 4.1 Why a twin's fidelity falls with complexity

A digital twin is a simulator of `f_L` plus a designed approximation `f̂_S` of the system part. A
model trained on it, with as much twin data as it wants, converges to the twin's dynamics. On the
real system its error has a floor set, roughly, by what the twin got wrong:
`error_twin ≳ ‖f_S − f̂_S‖`. Three things make that floor rise with the system's complexity.

- **Design effort scales with the parts, and it is finite.** Each interacting part, and each pair
  of parts that interact, is a model someone must write. A system of K parts has up to K² couplings.
  The share that gets modelled falls as K grows, unless the design effort grows faster than the
  system.
- **Every modelled part needs identification, which needs data from the system.** The friction of
  a worn patch, the operator's timing, the motor's surge curve are not in any textbook. Measuring
  them requires the very observations of the system that a twin was meant to replace.
- **The errors are systematic.** A missing effect is missing in every trajectory the twin
  generates. More twin data does not average it out; it teaches it.

Validating a twin against the system it stands for is itself recognized as an open problem
[Hua2022]. Randomizing the twin's parameters widens what it covers [Tobin2017, Peng2018], but only
along the axes its designers wrote down; it cannot randomize an effect that is not in the model.
The reality gap was first described as exactly this: a simulator's missing detail, which noise can
mask but not supply [Jakobi1995].

The floor is a bias. It does not shrink with data, so the twin-trained model's error stays flat in
the amount of synthetic data and grows with the unmodelled part of the system.

### 4.2 The runtime cost: confidently wrong

A model that learned from a twin also learned the twin's uncertainty. On the real system its
predictions are wrong more often than it says, and a runtime that trusts its surprise signal (the
filter's normalized innovation, the basis of every anomaly flag) is miscalibrated in the dangerous
direction.

We see this already. Tuned on real recordings, the simulation-trained model wants its own
process noise scaled 4 times higher (a noise scale of 8, against 2 in simulation): on the real
system it was overconfident by that much. In the controlled study, the noise scale the twin-trained
model needs grows with the unmodelled part, from 8 at strength 0 to 64 at strength 1 and above
(E1's twin arm, preliminary).

### 4.3 Measuring the crossover [E1]

*(Results pending.)* A richer simulator plays reality (lrn.reality), with the twin (world v1,
randomized) blind to four families of effects: belt surges and stalls, friction patches,
out-of-round objects, and an operator's hand. A single strength parameter scales them from 0 (the
twin is exact) to 1.5. The twin-trained model's ground-truth error rises smoothly with strength
(15-17 mm at 0, 46-49 mm at 1.5, on held-out trajectories of the systems it is tested on). The question is where, if anywhere, a model self-trained on
reality's observations overtakes it.

## 5. The system as its own teacher

A model trained on five unlabelled real recordings, and nothing else, matches the simulation
model's median on the same session (36-40 mm) and beats its tail (p90 112-124 against 139-151 mm).
It reaches its best within 250-750 training steps, and eleven recordings do no better than five.
The system taught it quickly and without labels.

What it learned is the session. It knows almost no physics (73-103 mm on the synthetic
benchmark), and it transfers worse to another day. Every unstructured way of adding real data to a
simulation-trained model has the same signature: better tail, worse median, worse transfer, and
worse still with more weight on the real data.

### 5.1 The loop is already a learner

A tracking loop predicts where an object will be, observes where it is, and corrects. The
difference between the two, the innovation, is scored under the loop's own predicted distribution.
That score is a training signal that needs no labels, arrives with every frame, and is produced by
the system itself. Training on it is what we call self-training. It is the same loop the model
runs at deployment, so what it optimizes is what the deployment needs, on the data the deployment
sees.

The observation it learns from is consistent with the system by construction: nobody designed it.
Its failures are of another kind than the twin's. They come from variance, not bias.

Learning a process model through the filter it runs in has precedents [Haarnoja2016,
Revach2022], as does learning physics from a robot's own interaction [Agrawal2016] and updating a
model on unlabelled data at deployment through a self-supervised task [Sun2020]. What the loop adds
is that the self-supervised task is the deployment's own: forecasting the next observation.

### 5.2 Why unstructured self-training learns the session

A model that self-trains from scratch must learn `f_L` and `f_S` from the same few observations,
and it has no way to tell them apart. With little data, the cheapest explanation of what it sees is
the session's own regularities: this belt's speed, how often a hand appears. That is what our
real-only models learned within a few hundred steps, and it is why they transfer worse.

Fine-tuning a simulation-trained model on the same data has a milder form of the same problem. The
objective does not know which of the model's weights hold laws, so it trades some of the laws for
the session. Two more obstacles appear on real data:

- **Identifiability.** Without ground truth, a slow drift of the measured centre and a slow change
  in the motion look the same. On the real rig the centroid is steady frame to frame (0.8 mm) but
  wanders over seconds (4 mm over 2 s); a self-supervised objective can explain that wander as
  motion.
- **The objective rewards the tail.** The likelihood of the observations improves most by widening
  the predicted uncertainty where the session is erratic. Every real-data arm improved the p90 and
  none the median.

### 5.3 The crossover from the self-training side [E1]

*(Results pending: the self-trained arm's error against strength, on the system it trained on and
on new systems, against the twin's and the oracle's.)*

## 6. Structured self-training

The only adaptation to real data that helped in LeRealityNet was the smallest: tuning the filter's
process-noise scale on real recordings, one number. It gave the best median (38 mm) and turned a
loss against constant velocity on another day into a win (26 against 29 mm). It changed how much
the model trusts its own predictions on this system and left the laws alone.

### 6.1 The principle

Put each kind of knowledge where its data source is strong:

- **The laws `f_L` come from simulation, and stay anchored.** Unlimited, labelled, broad data
  gives them with no variance and, if the simulator is right about them, no bias.
- **The system `f_S` is learned from the system, in a separate and small part.** Real
  observations are unbiased about the system, and a small part needs little of them.
- **The boundary is enforced by the architecture, not left to the optimizer.** An unstructured
  objective cannot tell laws from session; the structure has to.

Hybrid models that keep known physics and learn only its remainder already exist
[Ajay2018, Zeng2020, Yin2021, Heiden2021, Rackauckas2020]. APHYNITY [Yin2021] makes the physical
part explain as much as it can before the network takes the rest, which is the principle above
stated as an objective. What this paper adds is where the remainder is learned from: the system
itself, online, without labels.

In the terms of section 4.1: the structured model inherits the twin's zero variance on `f_L` and
the self-trained model's zero bias on `f_S`. Its remaining error is the variance of estimating a
small `f_S` from the observations available, which falls as the system keeps running.

### 6.2 The design space [E2]

From smallest to largest, the parts a model might be allowed to learn about its system:

1. **Its noise scales:** how much to trust its own predictions and its sensor, on this system.
   This is the adaptation that worked in LeRealityNet. Adapting only a small set of parameters at
   deployment is also what makes test-time adaptation stable in vision [Wang2021].
2. **Its measurement model:** the sensor's bias and drift on this rig.
3. **A system latent:** a few numbers inferred online and carried in the loop's state, such as the
   belt's current speed or the patch map.
4. **A residual head** on the frozen physics, fed by the system latent.
5. **All weights, anchored** to the simulation-trained ones (a quadratic or Fisher-weighted
   penalty [Kirkpatrick2017]).
6. **All weights, free.** This is what hurt in LeRealityNet.

The prediction is that the best choice is small and structured (1-4), and that the free arm is the
worst on transfer. E2 measures which.

### 6.3 A self-training model lives through sessions [E3]

A deployed model sees one session after another. It should get better at its system without
forgetting the laws and without fitting the latest session. Two safeguards follow from the
analysis:

- **The laws' anchor never moves with real data.** Forgetting is measured on the synthetic physics
  benchmark, which is the one thing a synthetic benchmark is good for.
- **Learn from what is surprising, but not from what is anomalous.** An innovation far outside the
  predicted distribution (a hand, a collision) is a signal to flag, and at most a slow update to the
  system part, never a gradient on the laws.

## 7. Related work

- **Crossing the reality gap.** Domain randomization [Tobin2017] and dynamics randomization
  [Peng2018] train on a widened simulator so that reality looks like one more draw. They assume the
  simulator's parameters span reality; our argument is that for the system part of a complex
  installation they do not, and cannot be made to by randomization alone.
- **Does simulation predict reality?** Kadian et al. [Kadian2020] measured the sim-to-real
  correlation of navigation agents and made the simulator more predictive by tuning it. We measure
  it for learned dynamics and find what makes a synthetic benchmark predictive: the deployment's
  objects, far more than its sensor.
- **Digital twins.** Twins were proposed to anticipate the emergent behaviour of complex systems
  [Grieves2017]; their validation is an open problem [Hua2022, NASEM2024]. We add a learning view:
  a twin used as training data transmits its errors as bias.
- **Learned simulators and world models.** Interaction networks [Battaglia2016], graph network
  simulators [SanchezGonzalez2020] and world models [Ha2018, Hafner2020, Bardes2024, NVIDIA2025]
  learn dynamics from simulation or from video. They do not separate the laws from the system, and
  that is the separation we argue a deployed model needs.
- **Hybrid physics.** Residual physics [Zeng2020], simulators augmented with learned components
  [Ajay2018, Heiden2021], APHYNITY [Yin2021] and universal differential equations
  [Rackauckas2020] anchor known physics and learn the remainder, usually offline from labelled data.
  We learn the remainder from the system's own observations, online.
- **Adaptation at deployment.** Test-time training [Sun2020] and Tent [Wang2021] adapt a model on
  unlabelled test data; continual learning guards against forgetting [Kirkpatrick2017]. The loop
  gives physical AI a natural self-supervised task, and the laws-system split says which part may
  adapt.

## 8. Limits and open questions

- **One task, one rig, one training session.** The real evidence comes from 24 recordings of one
  day, and the other-session check is a single track. The 243 recordings of 16-23 September would
  turn that check into a day-split test set.
- **The controlled study's reality is itself designed.** E1 replaces the real system by a richer
  simulator, so it is a twin of a kind. What it shows is the mechanism (a bias that grows with the
  unmodelled part, against a variance that falls with data), and it lets us dial the gap. It cannot
  show where real systems sit on that axis; only real complex systems can.
- **No ground truth on real data.** The real score is against the next observation, so it includes
  measurement drift, and separating the two needs a tracked marker or a second sensor.
- **Small models.** The process models have about 45k parameters. Whether large world models
  trained on video [Bardes2024, NVIDIA2025] blur the laws-system boundary, or learn it implicitly,
  is open.
- **Where the boundary sits is our choice.** We drew it where physics is textbook and invariant.
  A system whose "laws" are themselves poorly understood (deformable, granular or fluid materials)
  moves the boundary, and with it the case for simulation.
- **Safety.** A self-training system changes after deployment. It needs a record of what it
  learned, a way to roll back, and a surprise signal it does not train away.

## 9. Conclusion

Synthetic data is the right teacher for what is universal: the laws have few parameters, are well
understood, and can be simulated one at a time in the setup that suits training best. It is the
wrong teacher for what is particular, because a designed twin's errors are systematic and grow with
the system. The particular is best learned from the system itself, through the loop the model
already runs, and kept in a small part the laws are protected from.

Validate narrow, train broad, anchor the laws, and let the system teach the rest: an ideal physical
AI model trains itself.
